# SPDX-License-Identifier: MIT
"""Recurrent-depth loop adapter for DeepSeek-V4.1 (`sushi-dsv41-loop-v1`).

A looped model runs a span of the ratio-1 consumer layers more than once:

    prelude 0..core_start-1  ->  core x passes  ->  coda  ->  head

Every later pass restarts from the prelude's output and reads the previous pass
only through a `WorkspaceEntry`, per hyper-connection stream:

    x = a + tanh(gs) * (rms_match(rms_norm(s), a) - a) + gm * (concat[rms_norm(s), rms_norm(a)] @ A @ B)

`gs, gm` are zero-initialised, so at init the entry returns the anchor bitwise and
the model is the base model. The adapter also carries rank-16 LoRA on eight sites
of the adapted layers (attention: wq_a, wkv, wq_b, wo_a.g0..g7, wo_b; shared
expert: w1, w2, w3). Core LoRA is active only on passes >= 1; coda LoRA only when
the depth is > 1. `LoopCD-Hidden` optionally pushes the last pass further from an
earlier one at inference.

Enable it with `DSV41_LOOP_DIR=<adapter dir>` (a directory with loop.json,
entry.safetensors, core/ and coda/), `DSV41_LOOP_DEPTH` (default: loop.json's
trained passes), and `DSV41_LOOP_CD_OMEGA` / `DSV41_LOOP_CD_REF`.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx

ENTRY_EPS = 1e-6
LORA_SCALE = 2.0
CORE_DEFAULT = (24, 36)
CODA_DEFAULT = (36, 40)


@dataclass(frozen=True)
class LoopSpec:
    core_start: int = CORE_DEFAULT[0]
    core_end: int = CORE_DEFAULT[1]
    coda: tuple = CODA_DEFAULT
    passes: int = 2
    entry_rank: int = 128
    lora_rank: int = 16
    scale: float = LORA_SCALE

    @property
    def core(self):
        return tuple(range(self.core_start, self.core_end))

    def split(self):
        return (tuple(range(self.core_start)), self.core, tuple(self.coda))


class State:
    """Per-visit LoRA gate, plus the inference knobs."""

    part = "off"          # "off" | "core" | "coda"
    active = False        # True once a looped model is configured
    depth = 2
    cd_omega = 0.0
    cd_ref = "prev"
    scale = LORA_SCALE


class LoopLinear:
    """A projection plus its rank-r delta, active only while LoRA.part matches."""

    def __init__(self, orig, ab, part):
        object.__setattr__(self, "_orig", orig)
        object.__setattr__(self, "_ab", ab)
        object.__setattr__(self, "_part", part)

    def __call__(self, x, *args, **kwargs):
        y = self._orig(x, *args, **kwargs)
        if LORA.part != self._part:
            return y
        return y + lora_delta(x, self._ab, y.dtype, LORA.scale)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_orig"), name)


def attach_shared(expert, shexp):
    """Wrap a shared expert's w1/w3/w2 so their deltas ride the projection call."""
    for site in ("w1", "w2", "w3"):
        if site not in shexp:
            continue
        module = getattr(expert, site)
        if type(module).__name__ == "LoopLinear":
            module = module._orig
        setattr(expert, site, LoopLinear(module, shexp[site], "core"))


LORA = State()


def read_spec(path):
    raw = json.loads((Path(path) / "loop.json").read_text())
    core = raw.get("core", list(CORE_DEFAULT))
    coda = raw.get("coda", list(CODA_DEFAULT))
    return LoopSpec(
        core_start=int(core[0]),
        core_end=int(core[1]),
        coda=tuple(int(x) for x in coda),
        passes=int(raw.get("passes", 2)),
        entry_rank=int(raw.get("entry_rank", 128)),
        lora_rank=int(raw.get("lora_rank", 16)),
        scale=float(raw.get("lora_scale", LORA_SCALE)),
    )


def load_adapter(path):
    """Entry tensors and per-layer LoRA dicts from one adapter directory."""
    path = Path(path)
    raw_entry = mx.load(str(path / "entry.safetensors"))
    entry = {
        f"p{i}": {k: raw_entry[f"entry.p{i}.{k}"] for k in ("gs", "gm", "a", "b")}
        for i in (1, 2)
        if f"entry.p{i}.gs" in raw_entry
    }
    layers = {}
    for part in ("core", "coda"):
        f = path / part / "adapter.safetensors"
        if not f.exists():
            continue
        raw = mx.load(str(f))
        for key, value in raw.items():
            parts = key.split(".")
            layer, kind = int(parts[1]), parts[-1]
            if parts[2] == "attn":
                site = parts[4]
                if site == "wo_a":
                    slot = layers.setdefault(layer, {}).setdefault("attn", {}).setdefault(
                        "wo_a", {}).setdefault(int(parts[5][1:]), {})
                else:
                    slot = layers.setdefault(layer, {}).setdefault("attn", {}).setdefault(
                        site, {})
            else:
                slot = layers.setdefault(layer, {}).setdefault("shexp", {}).setdefault(
                    parts[4], {})
            slot[kind] = value
    out = {}
    for layer, d in layers.items():
        attn, shexp = {}, {}
        for site, v in d.get("attn", {}).items():
            if site == "wo_a":
                groups = sorted(v)
                attn[site] = (mx.stack([v[g]["lora_a"] for g in groups]),
                              mx.stack([v[g]["lora_b"] for g in groups]))
            else:
                attn[site] = (v["lora_a"], v["lora_b"])
        for site, v in d.get("shexp", {}).items():
            shexp[site] = (v["lora_a"], v["lora_b"])
        out[layer] = {"attn": attn, "shexp": shexp}
    return entry, out


def configure(model):
    """Read the environment and attach the adapter to a fresh LanguageModel."""
    path = os.environ.get("DSV41_LOOP_DIR")
    if not path:
        return None
    spec = read_spec(path)
    entry, layers = load_adapter(path)
    depth = int(os.environ.get("DSV41_LOOP_DEPTH") or spec.passes)
    LORA.depth = max(1, depth)
    LORA.cd_omega = float(os.environ.get("DSV41_LOOP_CD_OMEGA") or 0.0)
    LORA.cd_ref = os.environ.get("DSV41_LOOP_CD_REF") or "prev"
    LORA.scale = spec.scale
    LORA.active = True
    for layer, d in layers.items():
        block = model.layers[layer]
        block.attn.__dict__["_loop_lora"] = d["attn"]
        attach_shared(block.ffn.shared_experts, d["shexp"])
    return {"spec": spec, "entry": entry, "layers": layers}


# ---------------------------------------------------------------- entry / loopcd
def _rms(x):
    return mx.sqrt(mx.mean(x * x, axis=-1, keepdims=True) + ENTRY_EPS)


def entry_apply(anchor, s, e):
    """WorkspaceEntry per hyper-connection stream. anchor, s: [B, T, hc, D]."""
    outs = []
    for r in range(anchor.shape[2]):
        a = anchor[:, :, r, :].astype(mx.float32)
        sf = s[:, :, r, :].astype(mx.float32)
        ns, na = sf / _rms(sf), a / _rms(a)
        s_hat = ns * (_rms(a) / _rms(ns))
        delta = (mx.concatenate([ns, na], axis=-1) @ e["a"]) @ e["b"]
        outs.append(
            (a + mx.tanh(e["gs"][r]) * (s_hat - a) + e["gm"][r] * delta).astype(
                anchor.dtype
            )
        )
    return mx.stack(outs, axis=2)


def entry_is_zero(e):
    return not (bool(mx.any(e["gs"] != 0).item()) or bool(mx.any(e["gm"] != 0).item()))


def loop_cd(final, ref, omega):
    """LoopCD-Hidden: push the last pass omega further from a reference pass."""
    outs = []
    for r in range(final.shape[2]):
        mf = final[:, :, r, :].astype(mx.float32)
        rf = ref[:, :, r, :].astype(mx.float32)
        pushed = mf + float(omega) * (mf - rf)
        outs.append((pushed * (_rms(mf) / _rms(pushed))).astype(final.dtype))
    return mx.stack(outs, axis=2)


def lora_delta(x, ab, dtype, scale=LORA_SCALE):
    a, b = ab
    return (scale * ((x.astype(mx.float32) @ a) @ b)).astype(dtype)


def entry_for(spec, entry, visit_pass):
    """The entry a feedback pass uses; passes beyond the trained ones reuse the last."""
    slot = min(int(visit_pass), spec.passes - 1)
    return entry[f"p{slot}"]
