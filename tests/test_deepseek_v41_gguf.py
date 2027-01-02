"""Synthetic packed GGUF checks; no model downloads or gguf dependency."""

import json
import struct
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten

from omlx.custom_kernels.nax import is_nax_available
from omlx.gguf import GgufError
from omlx.patches.deepseek_v41 import decode_fused as df
from omlx.patches.deepseek_v41.gguf import (
    _LAYER,
    _ROOT,
    backbone_tensors,
    prepare,
    read_header,
)
from omlx.patches.deepseek_v41.gguf_quant import (
    FORMATS,
    GGUFProjection,
    dequantize,
    row_bytes,
)
from omlx.patches.deepseek_v41.head import GGUFHead, head_logits, project_logits
from omlx.utils.model_loading import cast_bf16_params_to_fp16

# Recorded independently with llama.cpp CPU dequantization and NumPy dot.
# Each seed exercises every block's grid/sign/scale bytes, two expert choices,
# two blocks per row and tail output rows. No upstream checkout is needed.
_EXPECTED = {
    8: [[1.1008341, -34.3133774, 29.1364708], [-5.4555197, -11.1512699, -2.8665476]],
    10: [[-3.2740026, 0.9873986, 3.904026], [-9.4498959, 1.3240428, -0.8963728]],
    11: [[-9.346023, -9.934576, 12.803335], [5.645996, -4.3506904, -11.5786]],
    13: [
        [-90.5944824, -260.4677429, -1.8368226],
        [126.7198334, 22.7707634, 159.5210266],
    ],
    14: [
        [-742.0026855, 144.9895782, -18.4693451],
        [290.0865479, -188.8960266, 354.407074],
    ],
    16: [[-17.837059, 3.6467731, 0.0851333], [6.784008, 1.6515222, -11.0491123]],
    17: [[6.7956161, -0.8044491, -0.6864071], [17.9276123, 9.4605827, -16.1722946]],
    18: [[28.2220955, 49.6144447, 1.2364564], [32.4849396, 48.3264542, 26.399353]],
    19: [[0.9451886, 1.4143728, 0.4916597], [0.6244406, -0.0008309, 0.2853332]],
    21: [[2.5878944, 20.45953, 56.571457], [22.785629, -42.006622, -29.829567]],
    22: [[4.7803683, 11.6624737, -5.4103909], [-0.5960388, -6.1177526, 11.5483284]],
    39: [[-27.314114, 91.025528, 47.9016], [39.825958, -1.7631798, 95.927216]],
}


_SCALE_OFFSET = {10: 80, 11: 108, 14: 208}


def packed(qtype, shape, seed):
    block, size, _ = FORMATS[qtype]
    rng = np.random.default_rng(seed)
    data = rng.integers(0, 256, (*shape[:-1], shape[-1] // block, size), np.uint8)
    if qtype == 39:
        data[..., 0] = 127
    else:
        offset = _SCALE_OFFSET.get(qtype, 0)
        data[..., offset : offset + 2] = np.array([0.01], "<f2").view(np.uint8)
    if qtype in (10, 13):
        offset = 82 if qtype == 10 else 2
        data[..., offset : offset + 2] = np.array([0.003], "<f2").view(np.uint8)
    return data.reshape(*shape[:-1], -1), rng


@pytest.mark.parametrize("qtype", FORMATS)
def test_packed_projection_matches_cpu_golden(qtype):
    data, rng = packed(qtype, (2, 3, 512), 4100 + qtype)
    x = rng.normal(size=(2, 512)).astype(np.float32)
    p = GGUFProjection(mx.array(data), qtype=qtype, input_dims=512)
    y = p(mx.array(x[:, None]), mx.array([1, 0]))
    np.testing.assert_allclose(y[:, 0], _EXPECTED[qtype], atol=2e-4, rtol=2e-5)
    dense = dequantize(p.weight, qtype, (2, 3, 512), mx.float32)
    decoded_dot = np.einsum("rk,rnk->rn", x, np.asarray(dense)[[1, 0]])
    np.testing.assert_allclose(decoded_dot, _EXPECTED[qtype], atol=2e-4, rtol=2e-5)
    # Gather broadcasting (decode) and already sorted rows (prefill) agree.
    ids = mx.array([[1, 0], [0, 1]])
    broadcast = p(mx.array(x[:, None, None]), ids)
    selected = mx.repeat(mx.array(x), 2, axis=0)[:, None]
    sorted_rows = p(selected, ids.reshape(-1), sorted_indices=True)
    np.testing.assert_array_equal(broadcast.reshape(4, 1, 3), sorted_rows)
    shared = GGUFProjection(p.weight[0], qtype=qtype, input_dims=512)
    bf16 = mx.array(x).astype(mx.bfloat16)
    np.testing.assert_array_equal(
        shared(bf16).astype(mx.float32),
        shared(bf16, sorted_indices=True).astype(mx.float32),
    )
    np.testing.assert_allclose(
        shared(bf16).astype(mx.float32),
        (bf16.astype(mx.float32) @ dense[0].T).astype(mx.bfloat16).astype(mx.float32),
        atol=0.01,
        rtol=0.01,
    )
    assert p.weight.nbytes == data.nbytes


def string(value):
    data = value.encode()
    return struct.pack("<Q", len(data)) + data


def part(path, number, count, total, tensors, config):
    meta = {
        "general.architecture": "deepseek41",
        "split.no": number,
        "split.count": count,
        "split.tensors.count": total,
        "deepseek41.block_count": config.n_layers,
        "deepseek41.embedding_length": config.dim,
        "deepseek41.expert_count": config.n_routed_experts,
        "deepseek41.attention.head_count": config.n_heads,
        "deepseek41.expert_feed_forward_length": config.moe_inter_dim,
    }
    if number:
        # Real split GGUFs put model/tokenizer metadata only in part zero.
        meta = {key: value for key, value in meta.items() if key.startswith("split.")}
    data = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta)))
    for key, value in meta.items():
        data += string(key) + struct.pack("<I", 8 if isinstance(value, str) else 4)
        data += string(value) if isinstance(value, str) else struct.pack("<I", value)
    payload = bytearray()
    for name, shape, qtype, value in tensors:
        payload += bytes(-len(payload) % 32)
        data += string(name) + struct.pack("<I", len(shape))
        data += struct.pack("<" + "Q" * len(shape), *reversed(shape))
        data += struct.pack("<IQ", qtype, len(payload))
        payload += value
    data += bytes(-len(data) % 32) + payload
    file = path / f"synthetic-{number + 1:05}-of-{count:05}.gguf"
    file.write_bytes(data)
    return file


@pytest.mark.parametrize(
    "preserve_mtp,atomic,head_qtype,expert_qtype",
    [
        (False, False, 14, 22),
        (True, False, 14, 22),
        (True, True, 14, 11),
        (True, True, 13, 21),
        (True, True, 14, 39),
    ],
)
def test_load_without_engram_shard_retains_original_engram(
    tmp_path, monkeypatch, preserve_mtp, atomic, head_qtype, expert_qtype
):
    from test_deepseek_v41 import write_checkpoint

    from omlx.patches import mlx_lm_mtp
    from omlx.patches.deepseek_v41.loading import load
    from omlx.utils.model_loading import lightning_mtp_supported

    source, reference = write_checkpoint(
        tmp_path,
        vision=True,
        dim=256,
        moe_inter_dim=256,
        n_layers=1,
        compress_ratios=(0, 0),
        preserve_mtp=True,
        n_mtp_layers=1,
        dspark_block_size=3,
        dspark_noise_token_id=2,
        dspark_target_layer_ids=(0,),
        dspark_n_routed_experts=2,
        dspark_n_activated_experts=1,
        dspark_markov_rank=32,
        kv_source_layers=(),
        index_source_layers=(),
        candidate_source_layer=-1,
        candidate_topk_blocks=0,
        candidate_block_size=0,
        engram_layer_ids=(0,),
        engram_num_embeddings=(72,),
        engram_vocab_size=5,
        engram_max_ngram_size=4,
        engram_n_heads=2,
        engram_head_dim=32,
        engram_compressed_vocab_size=64,
    )
    before = (source / "model.safetensors").read_bytes()
    folder, dest = tmp_path / "UD-IQ2_XXS", tmp_path / "mlx"
    # This must work before the GGUF download starts.
    prepare(folder, source, dest)
    spec = json.loads((dest / "config.json").read_text())["omlx_deepseek_v41"]
    assert spec["engram_tables"]["language_model.layers.0.engram.embed"][
        "weight_file"
    ] == str(source / "model.safetensors")
    with pytest.raises(FileNotFoundError, match="No GGUF parts"):
        backbone_tensors(folder, reference.config)
    folder.mkdir()
    inverse = {v: k for k, v in _ROOT.items()}
    inverse_layer = {v: k for k, v in _LAYER.items()}
    wo_a_name = "language_model.layers.0.attn.wo_a.weight"
    wo_a_shape = reference.language_model.layers[0].attn.wo_a.weight.shape
    head_name = "language_model.head.weight"
    head_shape = reference.language_model.head.weight.shape
    tensors, expected_packed, expected_hc = [], {}, {}
    for name, value in tree_flatten(reference.parameters()):
        if (
            not name.startswith("language_model.")
            or name.startswith("language_model.mtp.")
            or ".engram.embed." in name
            or name.endswith(".engram.k_weight")
        ):
            continue
        original = name.removeprefix("language_model.")
        if original.startswith("layers."):
            _, layer, rest = original.split(".", 2)
            ggname = f"blk.{layer}." + inverse_layer[rest]
        else:
            ggname = inverse[original]
        qtype = 0
        raw = np.asarray(value.astype(mx.float32))
        if ".experts.w" in name:
            qtype = (
                expert_qtype
                if atomic
                else {"w1": 16, "w2": expert_qtype, "w3": 19}[name.split(".")[-2]]
            )
            raw, _ = packed(qtype, value.shape, len(tensors))
            expected_packed[name] = raw
        elif atomic and name.endswith((".hc_attn_fn", ".hc_ffn_fn")):
            qtype = 8
            raw, _ = packed(qtype, value.shape, len(tensors))
            expected_hc[name] = raw
        elif name == wo_a_name:
            qtype = 8
            wo_a_raw, _ = packed(qtype, value.shape, len(tensors))
            raw = wo_a_raw
        elif name == head_name:
            qtype = head_qtype
            head_raw, _ = packed(qtype, value.shape, len(tensors))
            raw = head_raw
        elif ggname == "token_embd.weight":
            qtype = 8
            raw, _ = packed(qtype, value.shape, len(tensors))
            expected_packed[name] = raw
        tensors.append((ggname, value.shape, qtype, raw.tobytes()))
    count = len(tensors) + 1
    parts = 4 if atomic else 3
    part(folder, 0, parts, count, [], reference.config)
    if atomic:
        part(folder, 1, parts, count, tensors[:1], reference.config)
    weights = part(
        folder, 3 if atomic else 1, parts, count,
        tensors[1:] if atomic else tensors, reference.config,
    )
    assert len(backbone_tensors(folder, reference.config)) == len(tensors)
    from omlx.model_discovery import _register_model, estimate_model_size
    from omlx.patches.deepseek_v41.residency import deepseek_v41_residency_estimate

    estimate = deepseek_v41_residency_estimate(dest)
    extra_bytes = sum(
        v.nbytes
        for k, v in tree_flatten(reference.parameters())
        if k.startswith(("vision.", "aligner.", "image_", "language_model.mtp."))
    )
    table_bytes = reference.language_model.layers[0].engram.embed.weight.nbytes
    expected_bytes = sum(len(t[3]) for t in tensors) + extra_bytes + table_bytes
    expected_bytes += sum(
        v.nbytes - expected_hc[k].nbytes
        for k, v in tree_flatten(reference.parameters()) if k in expected_hc
    )
    expected_bytes += 2 * (np.prod(wo_a_shape) + np.prod(head_shape))
    if not is_nax_available():
        expected_bytes -= wo_a_raw.nbytes + head_raw.nbytes
    assert estimate.resident_bytes == int(expected_bytes * 1.05)
    assert estimate.engram_bytes == table_bytes
    assert estimate_model_size(dest) == estimate.resident_bytes
    registered = {}
    _register_model(registered, dest, "packed-iq2")
    assert registered["packed-iq2"].engine_type == "vlm"
    assert registered["packed-iq2"].estimated_size == estimate.resident_bytes
    assert lightning_mtp_supported(dest)
    monkeypatch.setattr(mlx_lm_mtp, "_MTP_ACTIVE", preserve_mtp)
    # The engine relies on the construction flag, without a preserve_mtp override.
    model, _ = load(dest, pack_head=True)
    try:
        actual = dict(tree_flatten(model.parameters()))
        for name, raw in expected_hc.items():
            value = actual[name]
            assert value.dtype == mx.float32
            np.testing.assert_array_equal(
                value, dequantize(mx.array(raw), 8, value.shape, mx.float32)
            )
        for name, raw in expected_packed.items():
            np.testing.assert_array_equal(actual[name], raw)
        embed = model.language_model.embed
        shape = reference.language_model.embed.weight.shape
        tokens = mx.array([[shape[0] - 1, 0, 3], [3, 0, 3]])
        expected = dequantize(embed.weight, 8, shape)[tokens]
        np.testing.assert_array_equal(
            embed(tokens).view(mx.uint16), expected.view(mx.uint16)
        )
        assert embed(tokens[:, :0]).shape == (2, 0, shape[1])
        wo_a = model.language_model.layers[0].attn.wo_a
        if is_nax_available():
            np.testing.assert_array_equal(wo_a.weight, wo_a_raw)
        expected_wo_a = dequantize(mx.array(wo_a_raw), 8, wo_a_shape)
        dense_wo_a = getattr(wo_a, "_dense", wo_a.weight)
        assert mx.array_equal(dense_wo_a.view(mx.uint16), expected_wo_a.view(mx.uint16)).item()
        head = model.language_model.head
        expected_head = dequantize(mx.array(head_raw), head_qtype, head_shape)
        np.testing.assert_array_equal(
            head.weight.view(mx.uint16), expected_head.view(mx.uint16)
        )
        if is_nax_available():
            assert isinstance(head, GGUFHead)
            assert head._packed_head[0] == head_qtype
            np.testing.assert_array_equal(head._packed_head[1], head_raw)
        table = model.language_model.layers[0].engram.embed
        ids = mx.array([0, 3, 71])
        np.testing.assert_array_equal(
            table(ids).astype(mx.float32),
            reference.language_model.layers[0]
            .engram.embed(ids)
            .astype(mx.bfloat16)
            .astype(mx.float32),
        )
        y = model(mx.array([[3, 4, 3]]))
        assert y.shape == (1, 3, 64) and bool(mx.all(mx.isfinite(y)))
        assert ("mtp" in model.language_model) == preserve_mtp
        assert model.language_model._omlx_dspark_decode_enabled == preserve_mtp
        if preserve_mtp:
            for name, value in tree_flatten(reference.parameters()):
                if name.startswith(
                    ("vision.", "aligner.", "image_", "language_model.mtp.")
                ):
                    np.testing.assert_array_equal(actual[name], value)
        cast_bf16_params_to_fp16(model)
        np.testing.assert_array_equal(
            embed(tokens).view(mx.uint16), expected.astype(mx.float16).view(mx.uint16)
        )
    finally:
        model.close()
        reference.close()
    assert (source / "model.safetensors").read_bytes() == before
    # Present Engram part is ignored, with no payload read.
    final = part(
        folder,
        2,
        parts,
        count,
        [("per_layer_token_embd.weight", (144, 32), 13, b"")],
        reference.config,
    )
    assert len(backbone_tensors(folder, reference.config)) == len(tensors)
    assert deepseek_v41_residency_estimate(dest) == estimate
    # Neither a missing backbone part nor a truncated tensor is excused.
    saved = weights.read_bytes()
    weights.unlink()
    with pytest.raises(GgufError, match="Missing required GGUF backbone"):
        backbone_tensors(folder, reference.config)
    weights.write_bytes(saved[:-1])
    with pytest.raises(GgufError, match="Truncated or overlapping"):
        read_header(weights)
    final.unlink()


def test_packed_row_validation():
    with pytest.raises(ValueError, match="not divisible"):
        row_bytes(255, 16)
    with pytest.raises(ValueError, match="row length"):
        GGUFProjection(mx.zeros((2, 65), mx.uint8), qtype=16, input_dims=256)


@pytest.mark.parametrize("qtype", FORMATS)
def test_packed_matrix_and_gather_tails(qtype):
    raw, rng = packed(qtype, (4, 11, 512), 6500 + qtype)
    p = GGUFProjection(mx.array(raw), qtype=qtype, input_dims=512)
    dense = dequantize(p.weight, qtype, (4, 11, 512), mx.float32)
    ids = np.repeat(np.arange(4, dtype=np.int32), [5, 17, 0, 45])
    x = rng.normal(size=(len(ids), 512)).astype(np.float32)
    actual = p(mx.array(x[:, None]), mx.array(ids), sorted_indices=True)[:, 0]
    expected = np.einsum("rk,rnk->rn", x, np.asarray(dense)[ids])
    np.testing.assert_allclose(actual, expected, atol=1e-3, rtol=1e-4)
    shared = GGUFProjection(p.weight[0], qtype=qtype, input_dims=512)
    np.testing.assert_allclose(
        shared(mx.array(x[:33])), x[:33] @ np.asarray(dense[0]).T, atol=1e-3, rtol=1e-4
    )
    np.testing.assert_allclose(
        shared(mx.array(x)), x @ np.asarray(dense[0]).T, atol=1e-3, rtol=1e-4
    )


@pytest.mark.skipif(not is_nax_available(), reason="Requires NAX tensor units")
@pytest.mark.parametrize("qtype", FORMATS)
@pytest.mark.parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16])
@pytest.mark.parametrize("counts", [(3, 0, 67, 61), (3, 0, 131, 129)])
def test_packed_nax_gather_matches_float64_dot(
    qtype, dtype, counts, width=None, n=35, activation_scale=1.0
):
    from omlx.patches.deepseek_v41.gguf_quant import prefill_plan

    # Q8 has a half K tile; all formats have N/route tails and an empty expert.
    width = width or (544 if qtype == 8 else 512)
    raw, rng = packed(qtype, (4, n, width), 9100 + qtype)
    block, size, _ = FORMATS[qtype]
    blocks = raw.reshape(4, n, width // block, size)
    if qtype == 39:
        blocks[..., 0] = rng.choice(
            np.array([118, 125, 130, 134], np.uint8), blocks.shape[:-1]
        )
    else:
        offset = _SCALE_OFFSET.get(qtype, 0)
        scales = rng.choice(
            np.array([0, -0.007, 0.01, 2**-24], "<f2"), blocks.shape[:-1]
        )
        blocks[..., offset : offset + 2] = scales[..., None].view(np.uint8)
    p = GGUFProjection(mx.array(raw), qtype=qtype, input_dims=width)
    ids = np.repeat(np.arange(4, dtype=np.int32), counts)
    # A strided input also checks the caller's contiguous gather contract.
    x = mx.array(rng.normal(size=(len(ids), width * 2)).astype(np.float32))[:, ::2]
    x = (x.astype(dtype) * activation_scale).astype(dtype)[:, None]
    plan = prefill_plan(x, mx.array(ids), p.num_experts)
    assert plan[2] == (
        64 if len(ids) >= 32 * p.num_experts else 32 if len(ids) >= 128 else 8
    )
    actual = p(x, mx.array(ids), sorted_indices=True, block_plan=plan)
    dense = np.asarray(dequantize(p.weight, qtype, (4, n, width), mx.float32)).astype(
        np.float64
    )
    inp = np.asarray(x.astype(mx.float32))[:, 0].astype(np.float64)
    reference = np.einsum("rk,rnk->rn", inp, dense[ids])
    magnitude = np.einsum("rk,rnk->rn", abs(inp), abs(dense[ids]))
    # Factoring the original group scale changes FP32 summation order only.
    # Bound that error plus the final output cast, including FP16 subnormals.
    eps = {mx.float32: 2**-23, mx.float16: 2**-10, mx.bfloat16: 2**-7}[dtype]
    tolerance = 8 * 2**-23 * magnitude + 0.5 * eps * abs(reference)
    if dtype == mx.float16:
        tolerance += 2**-25
    assert actual.dtype == dtype and actual.shape == (len(ids), 1, n)
    error = abs(np.asarray(actual.astype(mx.float32))[:, 0] - reference)
    assert np.all(error <= tolerance), np.max(error / tolerance)
    np.testing.assert_array_equal(p.weight, raw)


@pytest.mark.skipif(not is_nax_available(), reason="Requires NAX tensor units")
@pytest.mark.parametrize(
    "qtype,width", [(11, 2304), (16, 5120), (21, 2304), (22, 2304), (39, 2304)]
)
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_packed_nax_register_wide_and_swizzled_tails(qtype, width, dtype):
    # Fifteen route tiles cross the eight-tile group, with M/N tails and
    # an odd block count (two-byte, rather than four-byte, row alignment).
    test_packed_nax_gather_matches_float64_dot(
        qtype, dtype, (3, 0, 387, 385), width=width, n=137
    )


@pytest.mark.skipif(not is_nax_available(), reason="Requires NAX tensor units")
@pytest.mark.parametrize("qtype", [21, 39])
def test_packed_nax_32_row_tiles_match_float64_dot(qtype):
    from omlx.patches.deepseek_v41.gguf_quant import prefill_plan

    width = 512
    raw, rng = packed(qtype, (8, 35, width), 12300 + qtype)
    block, size, _ = FORMATS[qtype]
    blocks = raw.reshape(8, 35, width // block, size)
    if qtype == 39:
        blocks[..., 0] = rng.choice(
            np.array([118, 125, 130, 134], np.uint8), blocks.shape[:-1]
        )
    else:
        offset = _SCALE_OFFSET.get(qtype, 0)
        scales = rng.choice(
            np.array([0, -0.007, 0.01, 2**-24], "<f2"), blocks.shape[:-1]
        )
        blocks[..., offset : offset + 2] = scales[..., None].view(np.uint8)
    p = GGUFProjection(mx.array(raw), qtype=qtype, input_dims=width)
    ids = mx.array(np.repeat(np.arange(8, dtype=np.int32), 25))
    x = mx.array(rng.normal(size=(len(ids), width)).astype(np.float32)).astype(
        mx.bfloat16
    )[:, None]
    plan = prefill_plan(x, ids, p.num_experts)
    assert plan[2] == 32
    actual = p(x, ids, sorted_indices=True, block_plan=plan)
    dense = np.asarray(dequantize(p.weight, qtype, (8, 35, width), mx.float32)).astype(
        np.float64
    )
    inp = np.asarray(x.astype(mx.float32))[:, 0].astype(np.float64)
    reference = np.einsum("rk,rnk->rn", inp, dense[np.asarray(ids)])
    magnitude = np.einsum("rk,rnk->rn", abs(inp), abs(dense[np.asarray(ids)]))
    tolerance = 8 * 2**-23 * magnitude + 0.5 * 2**-7 * abs(reference)
    error = abs(np.asarray(actual.astype(mx.float32))[:, 0].astype(np.float64) - reference)
    assert np.all(error <= tolerance), np.max(error / tolerance)


@pytest.mark.skipif(not is_nax_available(), reason="Requires NAX tensor units")
@pytest.mark.parametrize("activation_scale", [2.0**-80, 2.0**80])
def test_packed_nax_register_preserves_bfloat16_range(activation_scale):
    test_packed_nax_gather_matches_float64_dot(
        16, mx.bfloat16, (3, 0, 387, 385), n=137, activation_scale=activation_scale
    )


@pytest.mark.skipif(not is_nax_available(), reason="Requires NAX tensor units")
@pytest.mark.parametrize("qtype", FORMATS)
@pytest.mark.parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16])
@pytest.mark.parametrize("shape", [(64,), (3, 43)])
def test_packed_nax_dense_without_weight_materialization(
    qtype, dtype, shape, monkeypatch
):
    from omlx.patches.deepseek_v41 import gguf_quant as q

    width = 544 if qtype == 8 else 512
    raw, rng = packed(qtype, (35, width), 11200 + qtype)
    block, size, _ = FORMATS[qtype]
    blocks = raw.reshape(35, width // block, size)
    if qtype == 39:
        blocks[..., 0] = rng.choice(
            np.array([118, 125, 130, 134], np.uint8), blocks.shape[:-1]
        )
    else:
        offset = _SCALE_OFFSET.get(qtype, 0)
        scales = rng.choice(
            np.array([0, -0.007, 0.01, 2**-24], "<f2"), blocks.shape[:-1]
        )
        blocks[..., offset : offset + 2] = scales[..., None].view(np.uint8)
    p = GGUFProjection(mx.array(raw), qtype=qtype, input_dims=width)
    dense = np.asarray(dequantize(p.weight, qtype, (35, width), mx.float32)).astype(
        np.float64
    )
    x = mx.array(rng.normal(size=(*shape, width * 2)).astype(np.float32))[..., ::2]
    x = x.astype(dtype)
    inp = np.asarray(x.astype(mx.float32)).astype(np.float64)
    reference = inp @ dense.T
    magnitude = abs(inp) @ abs(dense.T)
    monkeypatch.setattr(
        q, "dequantize", lambda *a: pytest.fail("Dense weights must stay packed")
    )
    actual = p(x)
    eps = {mx.float32: 2**-23, mx.float16: 2**-10, mx.bfloat16: 2**-7}[dtype]
    tolerance = 8 * 2**-23 * magnitude + 0.5 * eps * abs(reference) + 2**-25
    assert actual.dtype == dtype and actual.shape == (*shape, 35)
    error = abs(np.asarray(actual.astype(mx.float32)) - reference)
    assert np.all(error <= tolerance), np.max(error / tolerance)
    np.testing.assert_array_equal(p.weight, raw)


def test_gguf_prefill_plan_uses_occupancy_and_non_nax_fallback(monkeypatch):
    from omlx.patches.deepseek_v41 import gguf_quant as q

    x = mx.zeros((1, 1, 256), mx.bfloat16)
    # Real CED tail: 128 tokens, top-6 routing, 384 experts: below 32 routes
    # per expert, but enough routes for the 32-row tile.
    assert q.prefill_plan(x, mx.zeros((128 * 6,), mx.int32), 384)[2] == 32
    assert q.prefill_plan(x, mx.zeros((64,), mx.int32), 384)[2] == 8
    monkeypatch.setattr(q, "is_nax_available", lambda: False)
    assert q.prefill_plan(x, mx.zeros((8192 * 6,), mx.int32), 384)[2] == 8
    raw, rng = packed(16, (4, 11, 256), 7311)
    p = GGUFProjection(mx.array(raw), qtype=16, input_dims=256)
    ids = mx.array(np.repeat(np.arange(4), [5, 17, 0, 45]).astype(np.int32))
    inp = mx.array(rng.normal(size=(67, 1, 256)).astype(np.float32))
    # A non-NAX machine must never compile the MPP header/kernel.
    monkeypatch.setattr(
        q, "_nax_kernel", lambda *a: pytest.fail("Unexpected NAX dispatch")
    )
    actual = p(inp, ids, sorted_indices=True)
    dense = np.asarray(dequantize(p.weight, 16, (4, 11, 256), mx.float32))
    expected = np.einsum("rk,rnk->rn", np.asarray(inp)[:, 0], dense[np.asarray(ids)])
    np.testing.assert_allclose(actual[:, 0], expected, atol=1e-3, rtol=1e-4)
    shared = GGUFProjection(p.weight[0], qtype=16, input_dims=256)
    np.testing.assert_allclose(
        shared(inp), np.asarray(inp) @ dense[0].T, atol=1e-3, rtol=1e-4
    )


def test_gguf_fused_query_norm_keeps_unquantized_input():
    from test_deepseek_v41_fused_decode import build

    from omlx.patches.deepseek_v41.decode_fused import attn_mid_nb

    model = build(
        n_layers=1,
        compress_ratios=(0,),
        kv_source_layers=(),
        index_source_layers=(),
        candidate_source_layer=-1,
    )
    att, c = model.layers[0].attn, model._config
    mx.random.seed(141)
    qa = mx.random.normal((4, c.q_lora_rank)).astype(mx.bfloat16)
    kv = mx.random.normal((4, c.head_dim)).astype(mx.bfloat16)
    cos = mx.ones((4, c.rope_head_dim // 2))
    sin = mx.zeros_like(cos)
    qr, plain, packed = attn_mid_nb(att, qa, kv, cos, sin, c, quantize_query=False)
    _, rounded, quantized_kv = attn_mid_nb(att, qa, kv, cos, sin, c)
    np.testing.assert_array_equal(plain, qr.astype(mx.float32))
    assert not bool(mx.array_equal(plain, rounded).item())
    np.testing.assert_array_equal(packed, quantized_kv)


def gguf_module(module, qtype, seed):
    shape = (
        *module.weight.shape[:-1],
        getattr(module, "input_dims", module.weight.shape[-1]),
    )
    raw, _ = packed(qtype, shape, seed)
    blocks = raw.reshape(*shape[:-1], shape[-1] // FORMATS[qtype][0], FORMATS[qtype][1])
    if qtype == 39:
        blocks[..., 0] = 118
    elif qtype == 21:
        blocks[..., 0:2] = np.array([0.00005], "<f2").view(np.uint8)
    else:
        offset = _SCALE_OFFSET.get(qtype, 0)
        blocks[..., offset : offset + 2] = np.array([0.0002], "<f2").view(np.uint8)
    if qtype in (10, 13):
        offset = 82 if qtype == 10 else 2
        blocks[..., offset : offset + 2] = np.array([0.00003], "<f2").view(np.uint8)
    return GGUFProjection(mx.array(raw), qtype=qtype, input_dims=shape[-1])


@pytest.mark.parametrize(
    "formats",
    [
        (19, 19, 10, 8),
        (16, 16, 17, 8),
        (22, 22, 18, 13),
        (17, 17, 11, 13),
        (11, 11, 11, 8),
        (16, 16, 21, 8),
        (16, 16, 39, 8),
    ],
)
@pytest.mark.parametrize("rows", [1, 6, 16])
def test_gguf_fused_moe_keeps_unquantized_activations(formats, rows):
    from test_deepseek_v41 import tiny

    from omlx.patches.deepseek_v41 import decode_moe as dm
    from omlx.patches.deepseek_v41.language import MoE

    c = tiny(dim=1024, moe_inter_dim=768, swiglu_limit=10)
    moe = MoE(c)
    for n, qt in zip(("w1", "w3", "w2"), formats[:3]):
        setattr(moe.experts, n, gguf_module(getattr(moe.experts, n), qt, 92 + qt))
        setattr(
            moe.shared_experts,
            n,
            gguf_module(getattr(moe.shared_experts, n), formats[3], 71 + qt),
        )
    mx.random.seed(21)
    moe.gate.weight = mx.random.normal(moe.gate.weight.shape) * 0.05
    moe.gate.bias = mx.array([0.01, -0.02, 0.03, -0.04])
    x = mx.random.normal((rows, c.dim)).astype(mx.bfloat16)
    assert dm.supported(moe, x[:1], c)
    expected = moe(x[None], None)[0]
    actual, ids, weights = dm.fused_decode_moe_nb(moe, x, c)
    np.testing.assert_allclose(
        actual.astype(mx.float32), expected.astype(mx.float32), atol=2e-4, rtol=0.015
    )
    wanted_ids, wanted_weights = moe.gate(x, None)
    np.testing.assert_array_equal(ids, wanted_ids)
    np.testing.assert_allclose(weights, wanted_weights, atol=1e-6, rtol=1e-5)
    individual = mx.concatenate(
        [dm.fused_decode_moe_nb(moe, x[r : r + 1], c)[0] for r in range(rows)]
    )
    exact = dm.fused_decode_moe_nb(moe, x, c, mma=False)[0]
    np.testing.assert_array_equal(
        exact.astype(mx.float32), individual.astype(mx.float32)
    )
    np.testing.assert_allclose(
        actual.astype(mx.float32), exact.astype(mx.float32), atol=2e-4, rtol=0.015
    )
    for mma, reference in [(None, actual), (False, exact)]:
        out, routed, idx, w = dm.decode_moe_parts(moe, x, c, mma=mma, reuse_routes=True)
        reused = dm.whole_output(out, routed), idx, w
        for value, wanted in zip(reused, (reference, ids, weights)):
            np.testing.assert_array_equal(
                value.astype(mx.float32), wanted.astype(mx.float32)
            )


@pytest.mark.skipif(not is_nax_available(), reason="Requires NAX tensor units")
@pytest.mark.parametrize("shared_qtype", [8, 13])
@pytest.mark.parametrize("rows, parts", [(6, 2), (16, 4)])
def test_gguf_shared_nax_matches_across_verify_widths(shared_qtype, rows, parts):
    from test_deepseek_v41 import tiny

    from omlx.patches.deepseek_v41 import decode_moe as dm
    from omlx.patches.deepseek_v41.language import MoE

    c = tiny(
        dim=5120, moe_inter_dim=2304, n_routed_experts=8, n_activated_experts=6,
        swiglu_limit=10,
    )
    mx.random.seed(86)
    moe = MoE(c)
    for name, qt in zip(("w1", "w3", "w2"), (16, 16, 22)):
        setattr(moe.experts, name, gguf_module(getattr(moe.experts, name), qt, 92 + qt))
        setattr(
            moe.shared_experts,
            name,
            gguf_module(getattr(moe.shared_experts, name), shared_qtype, 71 + qt),
        )
    x = mx.random.normal((rows, c.dim)).astype(mx.bfloat16)
    out, routed, ids, weights = dm.decode_moe_parts(moe, x, c, reuse_routes=True)
    assert routed is not None and routed.shape == (rows, 6, c.dim)
    out = dm.whole_output(out, routed)
    _, stock_ids, stock_weights = dm.fused_decode_moe_nb(moe, x, c, mma=False)
    np.testing.assert_array_equal(ids, stock_ids)
    np.testing.assert_array_equal(weights, stock_weights)
    narrow = mx.concatenate(
        [dm.fused_decode_moe_nb(moe, part, c)[0] for part in mx.split(x, parts)]
    )
    np.testing.assert_array_equal(out.view(mx.uint16), narrow.view(mx.uint16))
    single = dm.fused_decode_moe_nb(moe, x[:1], c, mma=True)[0]
    np.testing.assert_array_equal(out[:1].view(mx.uint16), single.view(mx.uint16))


@pytest.mark.skipif(not is_nax_available(), reason="Requires NAX tensor units")
@pytest.mark.parametrize("wkv_qtype,wgate_qtype", [(8, 8), (13, 13), (14, 14), (8, 13)])
def test_gguf_nax_compressor_and_indexer_projections(wkv_qtype, wgate_qtype):
    from dataclasses import replace
    from test_deepseek_v41_fused_decode import config

    from omlx.patches.deepseek_v41.language import Compressor, Indexer

    c = replace(config(), dim=512, head_dim=512, index_n_heads=32)
    rng = np.random.default_rng(57)
    x = mx.array(rng.normal(size=(1, 4, c.dim)).astype(np.float32)).astype(mx.bfloat16)

    for ratio in (1, 2):
        comp = Compressor(c, ratio)
        comp.wkv = gguf_module(comp.wkv, wkv_qtype, 310 + ratio + wkv_qtype)
        if ratio > 1:
            comp.wgate = gguf_module(comp.wgate, wgate_qtype, 410 + ratio + wgate_qtype)
        proj = df._compress_proj_nax(comp, x)
        assert proj is not None
        if ratio == 1:
            ref = comp.wkv(x)
            mx.eval(proj[0], ref)
            np.testing.assert_allclose(
                np.asarray(proj[0].astype(mx.float32)),
                np.asarray(ref.astype(mx.float32)),
                rtol=2e-2,
                atol=1e-2,
            )
        else:
            ref_kv = comp.wkv(x.astype(mx.float32))
            ref_gate = comp.wgate(x.astype(mx.float32))
            mx.eval(proj[0], proj[1], ref_kv, ref_gate)
            for actual, expected in ((proj[0], ref_kv), (proj[1], ref_gate)):
                np.testing.assert_allclose(
                    np.asarray(actual.astype(mx.float32)),
                    np.asarray(expected.astype(mx.float32)),
                    rtol=2e-2,
                    atol=1e-2,
                )

    idx = Indexer(replace(c, kv_source_layers=(0,)), 0)
    idx.wq_b = gguf_module(idx.wq_b, wkv_qtype, 510 + wkv_qtype)
    idx.weights_proj = gguf_module(idx.weights_proj, wkv_qtype, 610 + wkv_qtype)
    idx.wk = gguf_module(idx.wk, wkv_qtype, 710 + wkv_qtype)
    qr = mx.array(rng.normal(size=(1, 4, c.q_lora_rank)).astype(np.float32)).astype(mx.bfloat16)
    positions = [5, 6, 7, 8]
    q, w = df._index_queries(idx, x, qr, positions)
    for r, position in enumerate(positions):
        alone_q, alone_w = df._index_queries(
            idx, x[:, r : r + 1], qr[:, r : r + 1], [position]
        )
        assert mx.array_equal(q[:, r : r + 1], alone_q).item()
        assert mx.array_equal(w[:, r : r + 1], alone_w).item()

    latent = mx.array(
        rng.normal(size=(1, 4, c.head_dim)).astype(np.float32)
    ).astype(mx.bfloat16)
    got = df.tensor_unit_rows(idx.wk, latent)
    assert got is not None
    expected = idx.wk(latent)
    mx.eval(got, expected)
    np.testing.assert_allclose(
        np.asarray(got.astype(mx.float32)),
        np.asarray(expected.astype(mx.float32)),
        rtol=2e-2,
        atol=1e-2,
    )


@pytest.mark.parametrize("rows", [4, 6, 16])
@pytest.mark.parametrize("pattern", ["distinct", "same", "mixed"])
def test_gguf_route_pairs_preserve_every_original_slot(rows, pattern):
    from omlx.patches.deepseek_v41 import decode_moe as dm

    topk, ne = 6, rows * 6
    wanted_ids = np.array(
        [
            np.arange(topk) + topk * (b if pattern == "distinct" else b // 3)
            if pattern != "same"
            else np.arange(topk)
            for b in range(rows)
        ],
        dtype=np.int32,
    )
    scores = np.full((rows, ne), 0.001, np.float32)
    ranked = np.arange(topk, 0, -1, dtype=np.float32)
    scores[np.arange(rows)[:, None], wanted_ids] = ranked
    groups, ids, weights = dm._gguf_route_plan_kernel()(
        inputs=[mx.array(scores), mx.zeros(ne), mx.array([1.25])],
        template=[("NB", rows), ("NE", ne), ("TOPK", topk)],
        grid=(rows * 32, 1, 1),
        threadgroup=(rows * 32, 1, 1),
        output_shapes=[(rows * topk * 3,), (rows * topk,), (rows * topk,)],
        output_dtypes=[mx.uint32, mx.int32, mx.float32],
    )
    flat = wanted_ids.reshape(-1)
    wanted = np.full((len(flat), 3), np.iinfo(np.uint32).max, np.uint32)
    wanted[:, 0] = flat
    for expert in np.unique(flat):
        slots = np.flatnonzero(flat == expert)
        for i in range(0, len(slots), 2):
            wanted[slots[i], 1] = slots[i]
            if i + 1 < len(slots):
                wanted[slots[i], 2] = slots[i + 1]
    np.testing.assert_array_equal(np.asarray(groups).reshape(-1, 3), wanted)
    np.testing.assert_array_equal(np.asarray(ids).reshape(rows, topk), wanted_ids)
    np.testing.assert_allclose(
        np.asarray(weights).reshape(rows, topk),
        np.broadcast_to(ranked / ranked.sum() * 1.25, (rows, topk)),
        rtol=1e-7,
    )


@pytest.mark.parametrize("inter", [768, 800])
def test_gguf_fused_moe_rejects_incompatible_shared_input_and_k_split(inter):
    from test_deepseek_v41 import tiny

    from omlx.patches.deepseek_v41 import decode_moe as dm
    from omlx.patches.deepseek_v41.language import MoE

    c = tiny(dim=1024, moe_inter_dim=inter)
    moe = MoE(c)
    for n in ("w1", "w3", "w2"):
        setattr(moe.experts, n, gguf_module(getattr(moe.experts, n), 8, 10))
    x = mx.zeros((1, c.dim), mx.bfloat16)
    assert not dm.supported(moe, x, c)
    for n in ("w1", "w3", "w2"):
        setattr(
            moe.shared_experts, n, gguf_module(getattr(moe.shared_experts, n), 8, 11)
        )
    assert dm.supported(moe, x, c) == (inter % 64 == 0)


@pytest.mark.parametrize(
    "batch,rows,wo_a_format",
    [(1, 1, "gguf"), (1, 6, "gguf"), (2, 6, "gguf"), (1, 6, "mxfp8"), (1, 6, "f32")],
)
@pytest.mark.parametrize("ratio", [0, 2])
@pytest.mark.parametrize("exact", [False, True])
def test_gguf_fused_block_and_mtp_verify_match_unfused(
    monkeypatch, batch, rows, wo_a_format, ratio, exact
):
    from test_deepseek_v41_fused_decode import build

    from omlx.patches.deepseek_v41 import decode_fused

    model = build(
        n_layers=1,
        compress_ratios=(ratio,),
        kv_source_layers=(0,) if ratio else (),
        index_source_layers=(0,) if ratio else (),
        candidate_source_layer=-1,
    )
    c, blk = model._config, model.layers[0]
    object.__setattr__(blk, "_omlx_verify_exact", exact)
    for n in ("wq_a", "wkv", "wq_b", "wo_b"):
        setattr(blk.attn, n, gguf_module(getattr(blk.attn, n), 8, 11))
    wo_a = blk.attn.wo_a.weight
    if wo_a_format == "mxfp8":
        assert decode_fused._woa_mxfp8(blk.attn) is not None
    elif wo_a_format == "f32":
        blk.attn.wo_a.weight = wo_a.astype(mx.float32)
    else:
        raw, _ = packed(8, wo_a.shape, 107)
        blk.attn.wo_a = GGUFProjection(mx.array(raw), qtype=8, input_dims=wo_a.shape[-1], dense=True)
    for n, qt in zip(("w1", "w3", "w2"), (19, 16, 22)):
        setattr(
            blk.ffn.experts, n, gguf_module(getattr(blk.ffn.experts, n), qt, 71 + qt)
        )
        setattr(
            blk.ffn.shared_experts,
            n,
            gguf_module(getattr(blk.ffn.shared_experts, n), 8, 77 + qt),
        )
    assert decode_fused.supported(blk, c)
    expected_caches = [model.make_cache()[0] for _ in range(batch)]
    actual_caches = [model.make_cache()[0] for _ in range(batch)]
    mx.random.seed(91)
    h = mx.random.normal((batch, rows, c.hc_mult, c.dim)).astype(mx.bfloat16)
    pre = mx.ones((batch, rows, c.hc_mult), mx.float32)
    with monkeypatch.context() as patch:
        patch.setattr(decode_fused, "supported", lambda *args: False)
        expected = [
            blk(h[b : b + 1], pre[b : b + 1], expected_caches[b], {}, 0, None)
            for b in range(batch)
        ]
        expected_h = mx.concatenate([v[0] for v in expected])
        expected_pre = mx.concatenate([v[1] for v in expected])
        mx.eval(expected_h, expected_pre)
    actual_h, actual_pre = decode_fused.decode_block_verify_nb(
        blk, h, pre, actual_caches, [{} for _ in range(batch)], [0] * batch, c
    )
    np.testing.assert_allclose(
        actual_h.astype(mx.float32), expected_h.astype(mx.float32), atol=0.02, rtol=0.01
    )
    np.testing.assert_allclose(actual_pre, expected_pre, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("ratio", [0, 2])
@pytest.mark.parametrize("exact", [False, True])
def test_gguf_batched_decode_matches_single_requests(monkeypatch, ratio, exact):
    """A GGUF decode batch with full windows takes the request-batched indexer and
    split attention, and every request keeps the logits it decodes alone."""
    from test_deepseek_v41_fused_decode import build

    from omlx.patches.deepseek_v41 import decode_fused
    from omlx.patches.deepseek_v41.cache import DeepseekV41Cache

    model = build(
        n_layers=1,
        compress_ratios=(ratio,),
        kv_source_layers=(0,) if ratio else (),
        index_source_layers=(0,) if ratio else (),
        candidate_source_layer=-1,
    )
    c, blk = model._config, model.layers[0]
    object.__setattr__(blk, "_omlx_verify_exact", exact)
    for n in ("wq_a", "wkv", "wq_b", "wo_b"):
        setattr(blk.attn, n, gguf_module(getattr(blk.attn, n), 8, 11))
    for n, qt in zip(("w1", "w3", "w2"), (19, 16, 22)):
        setattr(
            blk.ffn.experts, n, gguf_module(getattr(blk.ffn.experts, n), qt, 71 + qt)
        )
        setattr(
            blk.ffn.shared_experts,
            n,
            gguf_module(getattr(blk.ffn.shared_experts, n), 8, 77 + qt),
        )
    assert decode_fused.supported(blk, c)

    real = decode_fused.batched_attention
    batched = []

    def counted(*args, **kwargs):
        out = real(*args, **kwargs)
        batched.append(out is not None)
        return out

    monkeypatch.setattr(decode_fused, "batched_attention", counted)
    batch = 3
    rng = np.random.default_rng(23)
    prompts = [rng.integers(3, 60, c.window_size + 4).tolist() for _ in range(batch)]
    singles, rows = [], []
    for prompt in prompts:
        for target in (singles, rows):
            cache = model.make_cache()
            mx.eval(model(mx.array([prompt[:-1]]), cache=cache))
            target.append(cache)
    merged = [
        DeepseekV41Cache.merge([rows[r][i] for r in range(batch)])
        for i in range(len(rows[0]))
    ]
    for item in merged:
        item.prepare(lengths=[4] * batch)
    tokens = [prompt[-1] for prompt in prompts]
    expected = [
        np.asarray(model(mx.array([[t]]), cache=cache)[0, -1].astype(mx.float32))
        for t, cache in zip(tokens, singles)
    ]
    got = np.asarray(
        model(mx.array([[t] for t in tokens]), cache=merged)[:, -1].astype(mx.float32)
    )
    for r in range(batch):
        np.testing.assert_allclose(
            got[r], expected[r], rtol=0, atol=1e-6 * np.abs(expected[r]).max()
        )
    assert batched == [True]


@pytest.mark.parametrize("ratio", [0, 2])
@pytest.mark.parametrize("exact", [False, True])
@pytest.mark.parametrize(("rows", "n_heads"), [(3, 8), (6, 32)])
def test_gguf_batched_verify_matches_single_requests(monkeypatch, ratio, exact, rows, n_heads):
    """Full-window GGUF verify blocks from several requests share one split attention
    and still match each request's own verify block."""
    from test_deepseek_v41_fused_decode import build

    from omlx.patches.deepseek_v41 import decode_fused

    model = build(
        n_layers=1,
        n_heads=n_heads,
        compress_ratios=(ratio,),
        kv_source_layers=(0,) if ratio else (),
        index_source_layers=(0,) if ratio else (),
        candidate_source_layer=-1,
    )
    c, blk = model._config, model.layers[0]
    object.__setattr__(blk, "_omlx_verify_exact", exact)
    for n in ("wq_a", "wkv", "wq_b", "wo_b"):
        setattr(blk.attn, n, gguf_module(getattr(blk.attn, n), 8, 11))
    for n, qt in zip(("w1", "w3", "w2"), (19, 16, 22)):
        setattr(
            blk.ffn.experts, n, gguf_module(getattr(blk.ffn.experts, n), qt, 71 + qt)
        )
        setattr(
            blk.ffn.shared_experts,
            n,
            gguf_module(getattr(blk.ffn.shared_experts, n), 8, 77 + qt),
        )
    assert decode_fused.supported(blk, c)

    batch = 2
    singles, batched_caches = [], []
    for prompt in ([3, 4, 5, 6, 7, 8], [9, 10, 11, 12, 13, 14, 15]):
        for target in (singles, batched_caches):
            cache = model.make_cache()
            mx.eval(model(mx.array([prompt]), cache=cache))
            target.append(cache[0])
    starts = [cache.size() for cache in singles]
    assert min(starts) >= c.window_size
    mx.random.seed(91)
    h = mx.random.normal((batch, rows, c.hc_mult, c.dim)).astype(mx.bfloat16)
    pre = mx.ones((batch, rows, c.hc_mult), mx.float32)
    expected = [
        decode_fused.decode_block_verify(
            blk, h[b : b + 1], pre[b : b + 1], singles[b], {}, starts[b], c
        )
        for b in range(batch)
    ]
    expected_h = mx.concatenate([v[0] for v in expected])
    expected_pre = mx.concatenate([v[1] for v in expected])
    mx.eval(expected_h, expected_pre)

    real = decode_fused.window_attention_bq
    shapes = []

    def counted(*args, **kwargs):
        shapes.append(args[1].shape[0])
        return real(*args, **kwargs)

    monkeypatch.setattr(decode_fused, "window_attention_bq", counted)
    actual_h, actual_pre = decode_fused.decode_block_verify_nb(
        blk, h, pre, batched_caches, [{} for _ in range(batch)], starts, c
    )
    np.testing.assert_array_equal(actual_h.astype(mx.float32), expected_h.astype(mx.float32))
    np.testing.assert_array_equal(actual_pre, expected_pre)
    assert shapes == [batch * rows]


@pytest.mark.parametrize("qtype", [8, 14])
def test_gguf_verify_projection_reuses_weights_without_changing_rows(qtype):
    raw, rng = packed(qtype, (8192, 512), 381 + qtype)
    p = GGUFProjection(mx.array(raw), qtype=qtype, input_dims=512)
    x = mx.array(rng.normal(size=(6, 512)).astype(np.float32)).astype(mx.bfloat16)
    expected = mx.concatenate([p(x[r : r + 1]) for r in range(6)])
    np.testing.assert_array_equal(p(x).astype(mx.float32), expected.astype(mx.float32))


@pytest.mark.parametrize("qtype", FORMATS)
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32])
def test_gguf_attention_matrix_precision_and_row_consistency(qtype, dtype, monkeypatch):
    from types import SimpleNamespace

    from omlx.patches.deepseek_v41 import decode_fused as df

    used = []
    original = df.DL.kernel

    def tracked(name, formats=()):
        used.append(name)
        return original(name, formats)

    monkeypatch.setattr(df.DL, "kernel", tracked)
    # Q8's odd group count also checks the K-split fallback to one SIMD group.
    width = 544 if qtype == 8 else 512
    raw, rng = packed(qtype, (16, width), 1981 + qtype)
    a = GGUFProjection(mx.array(raw), qtype=qtype, input_dims=width)
    other, _ = packed(8, (8, width), 2111 + qtype)
    b = GGUFProjection(mx.array(other), qtype=8, input_dims=width)
    x = mx.array(rng.normal(size=(16, width)).astype(np.float32)).astype(dtype)
    inp = np.asarray(x.astype(mx.float32)).astype(np.float64)
    dense = [
        np.asarray(
            dequantize(p.weight, p.qtype, (p.output_dims, width), mx.float32)
        ).astype(np.float64)
        for p in (a, b)
    ]
    single = [df.gemv_fp8_nb(x[i : i + 1], a, b, mma=True) for i in range(16)]
    c = SimpleNamespace(n_heads=2, head_dim=8, rope_head_dim=4, q_lora_rank=width)
    att = SimpleNamespace(wq_b=a)
    angle = mx.arange(32, dtype=mx.float32).reshape(16, 2) * 0.03
    cos, sin = mx.cos(angle), mx.sin(angle)
    rope_single = mx.concatenate(
        [
            df.wqb_rope_nb(att, x[i : i + 1], cos[i : i + 1], sin[i : i + 1], c, True)
            for i in range(16)
        ]
    )
    for rows in (1, 2, 5, 6, 9, 16):
        actual = df.gemv_fp8_nb(x[:rows], a, b, mma=True)
        for j, values in enumerate(actual):
            reference = inp[:rows] @ dense[j].T
            magnitude = abs(inp[:rows]) @ abs(dense[j].T)
            tolerance = 8 * 2**-23 * magnitude + 0.5 * 2**-7 * abs(reference)
            assert np.all(
                abs(np.asarray(values.astype(mx.float32)) - reference) <= tolerance
            )
            np.testing.assert_array_equal(
                values.astype(mx.float32),
                mx.concatenate([v[j] for v in single[:rows]]).astype(mx.float32),
            )
        np.testing.assert_array_equal(
            df.wqb_rope_nb(att, x[:rows], cos[:rows], sin[:rows], c, True).astype(
                mx.float32
            ),
            rope_single[:rows].astype(mx.float32),
        )
    assert set(used) == {"gemv_fp8_mma", "wqb_rope_mma"}


@pytest.mark.skipif(not is_nax_available(), reason="Requires NAX tensor units")
@pytest.mark.parametrize("qtype", [8, 13, 14])
def test_gguf_paired_norm_sums(qtype):
    pair = [
        GGUFProjection(mx.array(packed(qtype, (n, 512), n)[0]), qtype=qtype, input_dims=512)
        for n in (64, 32)
    ]
    x = mx.random.normal((6, 512), dtype=mx.bfloat16, key=mx.random.key(42))
    a, b, sa, sb = df.DN.gemv_pair_nax(x, *pair, sums=True)
    for proj, y, sums in zip(pair, (a, b), (sa, sb)):
        single, _ = df.DN.gemv_pair_nax(x, proj)
        assert mx.array_equal(y, single).item()
        expected = mx.sum(single.astype(mx.float32).reshape(6, -1, 32) ** 2, axis=-1)
        np.testing.assert_allclose(sums, expected, rtol=1e-6)


@pytest.mark.skipif(not is_nax_available(), reason="Requires NAX tensor units")
@pytest.mark.parametrize("qtype", [8, 13, 14])
def test_gguf_attention_pair_nax_precision_and_row_consistency(qtype, monkeypatch):
    from omlx.patches.deepseek_v41 import decode_fused as df

    width = 512
    block, size, _ = FORMATS[qtype]
    scale_offset = 208 if qtype == 14 else 0
    projections = []
    for rows in (64, 32):
        raw, rng = packed(qtype, (rows, width), rows)
        blocks = raw.reshape(rows, width // block, size)
        scales = rng.uniform(0.001, 0.02, blocks.shape[:2]).astype("<f2")
        blocks[..., scale_offset : scale_offset + 2] = scales[..., None].view(np.uint8)
        projections.append(GGUFProjection(mx.array(raw), qtype=qtype, input_dims=width))
    x = mx.array(rng.normal(size=(16, width)), dtype=mx.bfloat16)
    monkeypatch.setattr(
        df.DL, "kernel", lambda *args: pytest.fail("Expected the packed NAX kernel")
    )
    wide = df.gemv_fp8_nb(x, *projections, mma=True)
    for rows in (1, 6):
        narrow = df.gemv_fp8_nb(x[-rows:], *projections, mma=True)
        for full, tail in zip(wide, narrow):
            assert mx.array_equal(full[-rows:], tail).item()
    inputs = np.asarray(x.astype(mx.float32), dtype=np.float64)
    for projection, full in zip(projections, wide):
        shape = (projection.output_dims, width)
        weights = np.asarray(
            dequantize(projection.weight, qtype, shape, mx.float32), dtype=np.float64
        )
        reference = inputs @ weights.T
        tolerance = width * 2**-23 * (abs(inputs) @ abs(weights).T) + 2**-8 * abs(reference)
        assert np.all(abs(np.asarray(full.astype(mx.float32)) - reference) <= tolerance)


@pytest.mark.skipif(not is_nax_available(), reason="Requires NAX tensor units")
@pytest.mark.parametrize("qtype", [8, 13, 14])
def test_gguf_single_attention_nax_precision_and_row_consistency(qtype, monkeypatch):
    width = 1280 if qtype == 14 else 512
    raw, rng = packed(qtype, (64, width), 117)
    projection = GGUFProjection(mx.array(raw), qtype=qtype, input_dims=width)
    att = SimpleNamespace(wq_b=projection)
    c = SimpleNamespace(n_heads=2, head_dim=32, rope_head_dim=8, q_lora_rank=width)
    x = mx.array(rng.normal(size=(16, width)), dtype=mx.bfloat16)
    cos, sin = mx.zeros((16, 4)), mx.ones((16, 4))
    monkeypatch.setattr(
        df.DL, "kernel", lambda *args: pytest.fail("Expected the packed NAX kernel")
    )

    wide, unused = df.gemv_fp8_nb(x, projection, mma=True)
    assert unused is None
    inputs = np.asarray(x.astype(mx.float32), dtype=np.float64)
    weights = np.asarray(
        dequantize(projection.weight, qtype, (64, width), mx.float32), dtype=np.float64
    )
    reference = inputs @ weights.T
    tolerance = width * 2**-23 * (abs(inputs) @ abs(weights).T) + 2**-8 * abs(reference)
    assert np.all(abs(np.asarray(wide.astype(mx.float32)) - reference) <= tolerance)

    q = df.wqb_rope_nb(att, x, cos, sin, c, True)
    heads = wide.reshape(16, 2, 32)
    tail = heads[..., -8:].reshape(16, 2, 4, 2)
    rotated = mx.stack((-tail[..., 1], tail[..., 0]), axis=-1).reshape(16, 2, 8)
    expected = mx.concatenate((heads[..., :-8], rotated), axis=-1).reshape(16, 64)
    assert mx.array_equal(q, expected).item()
    for rows in (1, 6, 9):
        out, _ = df.gemv_fp8_nb(x[-rows:], projection, mma=True)
        query = df.wqb_rope_nb(att, x[-rows:], cos[-rows:], sin[-rows:], c, True)
        assert mx.array_equal(out.view(mx.uint16), wide[-rows:].view(mx.uint16)).item()
        assert mx.array_equal(query.view(mx.uint16), q[-rows:].view(mx.uint16)).item()


def test_gguf_mtp_generation_matches_greedy(monkeypatch):
    from mlx_lm.generate import BatchGenerator
    from test_deepseek_v41_fused_decode import build

    from omlx.patches.mlx_lm_mtp import batch_generator

    batch_generator.apply()
    model = build(
        preserve_mtp=True,
        n_mtp_layers=3,
        dspark_block_size=3,
        dspark_noise_token_id=2,
        dspark_target_layer_ids=(2, 3, 4),
        dspark_n_routed_experts=2,
        dspark_n_activated_experts=1,
        dspark_markov_rank=32,
        compress_ratios=(0, 2, 2, 1, 1, 0, 0, 0),
    )
    for i, blk in enumerate(model.layers):
        for n in ("wq_a", "wkv", "wq_b", "wo_b"):
            setattr(blk.attn, n, gguf_module(getattr(blk.attn, n), 8, 11 + i))
        for n, qt in zip(("w1", "w3", "w2"), (19, 16, 22)):
            setattr(
                blk.ffn.experts,
                n,
                gguf_module(getattr(blk.ffn.experts, n), qt, 71 + i + qt),
            )
            setattr(
                blk.ffn.shared_experts,
                n,
                gguf_module(getattr(blk.ffn.shared_experts, n), 8, 77 + i + qt),
            )
    prompt, wanted, cache = [3, 4, 5, 6, 7, 8, 9], [], model.make_cache()
    ids = mx.array([prompt])
    for _ in range(8):
        logits = model(ids, cache=cache)
        token = int(mx.argmax(logits[0, -1]).item())
        wanted.append(token)
        ids = mx.array([[token]])
    model.configure_mtp(True, 3)
    calls = []
    original = type(model).dspark_forward

    def tracked(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(type(model), "dspark_forward", tracked)
    generator = BatchGenerator(
        model,
        max_tokens=8,
        prefill_step_size=32,
        sampler=lambda logits: mx.argmax(logits, -1),
    )
    result = []
    try:
        generator.insert([prompt])
        for _ in range(64):
            _, responses = generator.next()
            result.extend(r.token for r in responses)
            if len(result) == 8:
                break
    finally:
        generator.close()
    assert calls, "Exercise actual DSpark proposal execution"
    assert result == wanted


def test_gguf_dense_copy_stays_out_of_parameters_and_matches_packed():
    from mlx.utils import tree_flatten

    from omlx.patches.deepseek_v41.gguf import dual_weight

    raw, _ = packed(8, (32, 512), 20500)
    dense = GGUFProjection(mx.array(raw), qtype=8, input_dims=512, dense=True)
    assert [name for name, _ in tree_flatten(dense.parameters())] == ["weight"]
    assert getattr(dense, "_dense", None) is not None
    x = mx.random.normal((64, 512), key=mx.random.key(7)).astype(mx.bfloat16)
    actual = dense(x)
    packed_out = GGUFProjection(mx.array(raw), qtype=8, input_dims=512)(x)
    mx.eval(actual, packed_out)
    # The copy rounds the Q8 values to BF16; the packed decode keeps them exact.
    a = np.asarray(actual.astype(mx.float32))
    p = np.asarray(packed_out.astype(mx.float32))
    assert np.abs(a - p).max() <= 0.01 * np.abs(p).max()
    with pytest.raises(ValueError, match="rank two"):
        GGUFProjection(
            mx.zeros((2, 32, row_bytes(512, 8)), mx.uint8),
            qtype=8,
            input_dims=512,
            dense=True,
        )
    for name in (
        "language_model.layers.0.attn.wq_a.weight",
        "language_model.layers.0.attn.wkv.weight",
        "language_model.layers.0.attn.wq_b.weight",
        "language_model.layers.0.attn.wo_b.weight",
        "language_model.layers.0.ffn.shared_experts.w1.weight",
        "language_model.layers.0.ffn.shared_experts.w3.weight",
        "language_model.layers.0.ffn.shared_experts.w2.weight",
    ):
        assert dual_weight(name)
    assert not dual_weight("language_model.layers.0.ffn.experts.w1.weight")
    assert not dual_weight("language_model.layers.0.attn.wo_a.weight")
    assert dual_weight("language_model.layers.0.attn.wo_a.weight", 13, nax=True)


@pytest.mark.skipif(not is_nax_available(), reason="Requires NAX tensor units")
@pytest.mark.parametrize("qtype", (13, 14))
def test_gguf_packed_head_matches_stock_logits(qtype):
    shape = (4096, 1280)
    raw, rng = packed(qtype, shape, 20504)
    projection = GGUFHead(mx.array(raw), qtype, shape)
    x = mx.array(rng.standard_normal((1, 17, shape[1]), dtype=np.float32), mx.bfloat16)
    for rows in (1, 6, 16, 17):
        actual = head_logits(projection, x[:, :rows])
        expected = project_logits(x[:, :rows], projection.weight)
        np.testing.assert_array_equal(actual.view(mx.uint32), expected.view(mx.uint32))


@pytest.mark.skipif(not is_nax_available(), reason="Requires NAX tensor units")
@pytest.mark.parametrize("qtype", (8, 13))
def test_gguf_grouped_wo_a_preserves_bf16_coefficients_and_row_order(qtype):
    raw, rng = packed(qtype, (64, 512), 20503)
    weight = GGUFProjection(mx.array(raw), qtype=qtype, input_dims=512, dense=True)
    x = mx.array(rng.integers(-2, 3, size=(17, 2, 512)), dtype=mx.bfloat16)
    w = np.asarray(weight._dense.astype(mx.float32), dtype=np.float64).reshape(2, 32, 512)
    inputs = np.asarray(x.astype(mx.float32), dtype=np.float64)
    result = np.einsum("bgd,grd->bgr", inputs[:16], w).reshape(16, 64)
    expected = mx.array(result, dtype=mx.bfloat16)
    for rows in (1, 6, 7, 9, 16):
        actual = df.DN.gguf_wo_a_nax(x[:rows], weight)
        np.testing.assert_array_equal(
            actual.view(mx.uint16), expected[:rows].view(mx.uint16)
        )
    assert df.DN.gguf_wo_a_nax(x, weight) is None


def test_gguf_swiglu_fusion_matches_the_fp32_reference():
    from omlx.patches.deepseek_v41.activation import swiglu_activation

    gate = mx.random.normal((513, 1, 96), key=mx.random.key(8)).astype(mx.bfloat16)
    up = mx.random.normal((513, 1, 96), key=mx.random.key(9)).astype(mx.bfloat16)
    weights = mx.random.uniform(0, 1, (513,), key=mx.random.key(10))
    for limit in (0.0, 10.0):
        g, u = gate.astype(mx.float32), up.astype(mx.float32)
        if limit:
            g, u = mx.minimum(g, limit), mx.clip(u, -limit, limit)
        expected = ((nn.silu(g) * u) * weights[..., None, None]).astype(mx.bfloat16)
        actual = swiglu_activation(gate, up, weights, mx.bfloat16, limit)
        np.testing.assert_array_equal(
            actual.astype(mx.float32), expected.astype(mx.float32)
        )
    unweighted = swiglu_activation(gate, up, None, mx.bfloat16, 10.0)
    g, u = mx.minimum(gate.astype(mx.float32), 10.0), mx.clip(
        up.astype(mx.float32), -10.0, 10.0
    )
    np.testing.assert_array_equal(
        unweighted.astype(mx.float32),
        (nn.silu(g) * u).astype(mx.bfloat16).astype(mx.float32),
    )


def test_gguf_expert_prefill_routes_through_the_fused_swiglu(monkeypatch):
    from test_deepseek_v41 import tiny

    from omlx.patches.deepseek_v41 import language

    c = tiny(
        dim=256,
        moe_inter_dim=256,
        n_routed_experts=16,
        n_activated_experts=6,
        swiglu_limit=10,
    )
    expert = language.Expert(c, True)
    for name, qtype in (("w1", 16), ("w3", 19), ("w2", 17)):
        raw, _ = packed(qtype, (16, 256, 256), 21000 + qtype)
        setattr(
            expert, name, GGUFProjection(mx.array(raw), qtype=qtype, input_dims=256)
        )
    ids = mx.array(np.repeat(np.arange(4, dtype=np.int32), (3, 0, 40, 39)))
    weights = mx.linspace(0, 1, ids.size).astype(mx.float32)
    x = mx.random.normal((ids.size, 1, 256), key=mx.random.key(11)).astype(mx.bfloat16)
    expected = expert(x, ids, weights, sorted_indices=True)
    calls = []
    original = language.swiglu_activation

    def spy(gate, up, route_weights, dtype, limit):
        result = original(gate, up, route_weights, dtype, limit)
        calls.append(result)
        return result

    monkeypatch.setattr(language, "swiglu_activation", spy)
    actual = expert(x, ids, weights, sorted_indices=True)
    mx.eval(actual, expected)
    assert len(calls) == 1
    np.testing.assert_array_equal(
        np.asarray(actual.astype(mx.float32)), np.asarray(expected.astype(mx.float32))
    )
