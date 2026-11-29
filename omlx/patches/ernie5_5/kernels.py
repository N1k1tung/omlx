# SPDX-License-Identifier: Apache-2.0

import math
import struct
from functools import cache

import mlx.core as mx

from ..fp4_expert_rows import Activation
from ..mlx_vlm_glm5_next_compat.decode_kernels import moe_router_logits

_ROW_BLOCK = 8

_HEADER = r"""
template <typename U>
inline U ernie_sigmoid(U x) {
  auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
  return (x < 0) ? y : 1 - y;
}
"""

# Invariant: a row's sums never depend on the other rows of its block.
# - Each mix dot and the sum of squares: 32 lanes split each of SLICES equal slices.
# - The finish kernel adds the slice partials in slice order.
_HC_PARTS_SOURCE = r"""
  constexpr int K = HC * D;
  constexpr int SLICE = K / SLICES;
  constexpr int PER = SLICE / 32;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const int slice = int(threadgroup_position_in_grid.x);
  int nrows = 1;
  for (int i = 0; i < x_ndim - 2; i++) {
    nrows *= x_shape[i];
  }
  const int r0 = int(threadgroup_position_in_grid.y) * RB;
  const int rows = min(RB, nrows - r0);
  const int k0 = slice * SLICE + int(lane) * PER;
  for (int m = int(sg); m <= MIX; m += NSG) {
    for (int r = 0; r < rows; r++) {
      const device T* xr = x + size_t(r0 + r) * K + k0;
      float acc = 0;
      if (m < MIX) {
        const device W* f = fn + size_t(m) * K + k0;
        for (int i = 0; i < PER; i++) {
          acc += static_cast<float>(f[i]) * static_cast<float>(xr[i]);
        }
      } else {
        for (int i = 0; i < PER; i++) {
          const float v = static_cast<float>(xr[i]);
          acc += v * v;
        }
      }
      acc = simd_sum(acc);
      if (lane == 0) {
        parts[(size_t(r0 + r) * (MIX + 1) + m) * SLICES + slice] = acc;
      }
    }
  }
"""

_HC_PRE_SOURCE = r"""
  constexpr int K = HC * D;
  const uint lid = thread_position_in_threadgroup.x;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const int row = int(threadgroup_position_in_grid.y);
  const float rms_eps = consts[0];
  const float hc_eps = consts[1];
  threadgroup float total[MIX + 1];
  threadgroup float pre[HC];
  threadgroup float partial[32];
  threadgroup float inv;
  if (int(lid) <= MIX) {
    const device float* p = parts + (size_t(row) * (MIX + 1) + lid) * SLICES;
    float t = p[0];
    for (int s = 1; s < SLICES; s++) {
      t += p[s];
    }
    total[lid] = t;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (int(lid) < MIX) {
    const float denom = metal::precise::sqrt(total[MIX] / float(K)) + rms_eps;
    const float m = total[lid] / denom;
    mixes[size_t(row) * MIX + lid] = m;
    if (int(lid) < HC) {
      pre[lid] = ernie_sigmoid(m * scale[0] + base[lid]) + hc_eps;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const device T* xr = x + size_t(row) * K;
  device T* out = normed + size_t(row) * D;
  float acc = 0;
  for (int d = int(lid); d < D; d += 1024) {
    float c = pre[0] * static_cast<float>(xr[d]);
    for (int s = 1; s < HC; s++) {
      c += pre[s] * static_cast<float>(xr[s * D + d]);
    }
    const T rounded = static_cast<T>(c);
    out[d] = rounded;
    const float v = static_cast<float>(rounded);
    acc += v * v;
  }
  acc = simd_sum(acc);
  if (lane == 0) {
    partial[sg] = acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    const float sum = simd_sum(partial[lane]);
    if (lane == 0) {
      inv = metal::precise::rsqrt(sum / float(D) + rms_eps);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int d = int(lid); d < D; d += 1024) {
    out[d] = norm_weight[d] * static_cast<T>(static_cast<float>(out[d]) * inv);
  }
"""

_HC_EXPAND_SOURCE = r"""
  const uint lid = thread_position_in_threadgroup.x;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const int row = int(threadgroup_position_in_grid.y);
  const float hc_eps = consts[1];
  threadgroup float post[4];
  threadgroup float comb[16];
  if (sg == 0) {
    const device float* m = mixes + size_t(row) * MIX;
    const bool active = lane < 4;
    const int i = min(int(lane), 3);
    const float post_v = 2 * ernie_sigmoid(m[4 + i] * scale[1] + base[4 + i]);
    float4 c;
    for (int jj = 0; jj < 4; jj++) {
      c[jj] = m[8 + i * 4 + jj] * scale[2] + base[8 + i * 4 + jj];
    }
    const float top = metal::max(metal::max(c.x, c.y), metal::max(c.z, c.w));
    float4 e = metal::precise::exp(c - top);
    c = e / (e.x + e.y + e.z + e.w) + hc_eps;
    c = active ? c : float4(0);
    float4 cols = float4(simd_sum(c.x), simd_sum(c.y), simd_sum(c.z), simd_sum(c.w));
    c = c / (cols + hc_eps);
    for (int it = 1; it < ITERS; it++) {
      c = c / ((c.x + c.y + c.z + c.w) + hc_eps);
      cols = float4(simd_sum(c.x), simd_sum(c.y), simd_sum(c.z), simd_sum(c.w));
      c = c / (cols + hc_eps);
    }
    if (active) {
      post[i] = post_v;
      for (int jj = 0; jj < 4; jj++) {
        comb[i * 4 + jj] = c[jj];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int d = (int(threadgroup_position_in_grid.x) * 256 + int(lid)) * 4;
  if (d >= D) {
    return;
  }
  const device T* xr = x + size_t(row) * HC * D;
  const device T* yr = y + size_t(row) * D;
  device T* outr = out + size_t(row) * HC * D;
  for (int t = 0; t < 4; t++) {
    const float yv = static_cast<float>(yr[d + t]);
    float res[4];
    for (int s = 0; s < 4; s++) {
      res[s] = static_cast<float>(xr[s * D + d + t]);
    }
    for (int i = 0; i < 4; i++) {
      float acc = comb[i] * res[0];
      for (int s = 1; s < 4; s++) {
        acc += comb[s * 4 + i] * res[s];
      }
      outr[i * D + d + t] = static_cast<T>(post[i] * yv + acc);
    }
  }
"""

# mlx: argpartition returns the top-k by a stable sort, ties to the lower id.
_SELECT_SOURCE = r"""
  threadgroup float biased[E];
  threadgroup float picked[TOPK];
  const uint row = threadgroup_position_in_grid.x;
  const uint e = thread_position_in_threadgroup.x;
  float score = s0[size_t(row) * E + e];
  score += s1[size_t(row) * E + e];
  const float b = score + bias[e];
  biased[e] = b;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint rank = 0;
  for (uint o = 0; o < E; o++) {
    const float v = biased[o];
    rank += (v > b || (v == b && o < e)) ? 1 : 0;
  }
  if (rank < TOPK) {
    inds[size_t(row) * TOPK + rank] = e;
    picked[rank] = score;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (rank < TOPK) {
    float w = score;
    if (NORM) {
      float total = picked[0];
      for (int k = 1; k < TOPK; k++) {
        total += picked[k];
      }
      w = w / metal::max(total, 1e-20f);
    }
    weights[size_t(row) * TOPK + rank] = w * routed_scale[e];
  }
"""

_VHA_SOURCE = r"""
  const int d = int(thread_position_in_grid.x);
  const int r = int(thread_position_in_grid.y);
  const int part = int(thread_position_in_grid.z);
  const int length = o_shape[2];
  const int rows = o_shape[0] * length;
  const int b = r / length;
  const device T* src = o + (size_t(b) * H * length + (r - b * length)) * D + d;
  float v[H];
  for (int g = 0; g < H; g++) {
    v[g] = static_cast<float>(src[size_t(g) * length * D]);
  }
  for (int i = 0; i < H / PARTS; i++) {
    const int h = part * (H / PARTS) + i;
    float acc = 0;
    for (int g = 0; g < H; g++) {
      acc += static_cast<float>(mix[h * H + g]) * v[g];
    }
    const int group = h / HPG;
    out[(size_t(group) * rows + r) * (HPG * D) + (h - group * HPG) * D + d] =
        static_cast<T>(acc);
  }
"""

SITU = Activation(
    name="ernie_situ",
    source=r"""
                    const float gv = float(T(g));
                    const float uv = float(T(u));
                    const float ga = (situ[0] * metal::precise::tanh(gv / situ[0])) * fp4_sigmoid(gv);
                    const float ua = situ[1] * metal::precise::tanh(uv / situ[1]);
                    act[out] = T(ga * ua);""",
    inputs=("situ",),
)


# A decode or verify block carries each sublayer's last expand into the next
# sublayer's projection: one launch rebuilds the stream and projects the next
# mixes, one launch runs the sinkhorn, collapse and layer norm. The composed
# path needs three launches per boundary (parts, pre, expand).
_HC_MAX_ROWS = 8
_HALF = (mx.bfloat16, mx.float16)


def _bits(value):
    return struct.unpack("<i", struct.pack("<f", float(value)))[0]


def _hc_available():
    return mx.metal.is_available() and mx.default_device() == mx.gpu


_HC_PROJECT_SOURCE = r"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint group = threadgroup_position_in_grid.x;
    const uint row = group / MIX;
    const uint m = group % MIX;
    constexpr uint D4 = D / 4;
    constexpr uint N4 = HC * D4;
    using T4 = vec<T, 4>;
    const device float4* f4 = (const device float4*)(fn + size_t(m) * HC * D);
    const device T4* r4 = (const device T4*)(res + size_t(row) * HC * D);
    EXPAND_SETUP
    float acc = 0;
    float sq = 0;
    for (uint c = tid; c < N4; c += TG) {
        EXPAND_VALUE
        acc += dot(f4[c], v);
        sq += dot(v, v);
    }
    acc = simd_sum(acc);
    sq = simd_sum(sq);
    threadgroup float part_acc[32];
    threadgroup float part_sq[32];
    if (lane == 0) {
        part_acc[sg] = acc;
        part_sq[sg] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float a = 0;
        float q = 0;
        for (uint i = 0; i < TG / 32; ++i) {
            a += part_acc[i];
            q += part_sq[i];
        }
        const float eps = as_type<float>(uint(EPS_BITS));
        mixes[row * MIX + m] = a / (metal::precise::sqrt(q / float(HC * D)) + eps);
    }
"""

_EXPAND_SETUP = r"""
    const device T4* h4 = (const device T4*)(h + size_t(row) * D);
    device T4* o4 = (device T4*)(stream + size_t(row) * HC * D);
"""

_EXPAND_VALUE = r"""
        const uint s = c / D4;
        const uint d = c % D4;
        float4 e = float4(r4[d]) * comb[row * HC * HC + s];
        for (uint t = 1; t < HC; ++t) {
            e += float4(r4[t * D4 + d]) * comb[(row * HC + t) * HC + s];
        }
        e += float4(h4[d]) * post[row * HC + s];
        const T4 stored = T4(e);
        if (m == 0) {
            o4[c] = stored;
        }
        const float4 v = float4(stored);
"""

# The same expand arithmetic without the projection, for a block whose next
# mixes are not wanted (a tap capture or the last layer). Keeping the fma
# order identical to ``hc_expand_project`` keeps decode and verify bit-equal.
_HC_EXPAND_STREAM_SOURCE = r"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint row = threadgroup_position_in_grid.y;
    constexpr uint D4 = D / 4;
    constexpr uint N4 = HC * D4;
    using T4 = vec<T, 4>;
    const device T4* r4 = (const device T4*)(residual + size_t(row) * HC * D);
    const device T4* h4 = (const device T4*)(h + size_t(row) * D);
    device T4* o4 = (device T4*)(out + size_t(row) * HC * D);
    for (uint c = tid; c < N4; c += TG) {
        const uint s = c / D4;
        const uint d = c % D4;
        float4 e = float4(r4[d]) * comb[row * HC * HC + s];
        for (uint t = 1; t < HC; ++t) {
            e += float4(r4[t * D4 + d]) * comb[(row * HC + t) * HC + s];
        }
        e += float4(h4[d]) * post[row * HC + s];
        o4[c] = T4(e);
    }
"""

# One threadgroup per row. Simdgroup 0 runs the sinkhorn iterations, then
# every thread collapses its share of the streams, rounds it to T, and the
# row is RMS-normalized with the layer norm's weight.
_HC_COLLAPSE_NORM_SOURCE = r"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint row = threadgroup_position_in_grid.x;

    constexpr int MIX = (2 + HC) * HC;
    constexpr int BASE_OFF = 2 * HC;
    constexpr float EPS = EPS_INT * 1e-9;

    const device float* mix = mixes + row * MIX;
    device float* post_out = post + row * HC;
    device float* comb_out = comb + row * HC * HC;

    threadgroup float pre_shared[HC];

    if (sg == 0) {
        const float pre_scale = scale[0];
        const float post_scale = scale[1];
        const float comb_scale = scale[2];

        const float active = (lane < (uint)HC) ? 1.0f : 0.0f;
        const uint llane = metal::min(lane, (uint)(HC - 1));

        float pre_z = mix[llane] * pre_scale + base[llane];
        float post_z = mix[HC + llane] * post_scale + base[HC + llane];
        float pre_v = 1.0f / (1.0f + metal::fast::exp(-pre_z)) + EPS;
        float post_v = 2.0f / (1.0f + metal::fast::exp(-post_z));

        if (lane < (uint)HC) {
            pre_shared[lane] = pre_v;
            post_out[lane] = post_v;
        }

        float4 v = (*(const device float4*)(mix + BASE_OFF + llane * HC) * comb_scale
                    + *(const device float4*)(base + BASE_OFF + llane * HC))
                   * active;
        float row_max = metal::max(metal::max(v.x, v.y), metal::max(v.z, v.w));
        float4 e = metal::fast::exp(v - row_max) * active;
        float4 r = e * (1.0f / (e.x + e.y + e.z + e.w + EPS)) + EPS * active;

        float4 col_inv = 1.0f / (float4(simd_sum(r.x), simd_sum(r.y),
                                        simd_sum(r.z), simd_sum(r.w)) + EPS);
        r *= col_inv;
        for (int iter = 1; iter < ITERS; ++iter) {
            r *= (1.0f / (r.x + r.y + r.z + r.w + EPS)) * active;
            col_inv = 1.0f / (float4(simd_sum(r.x), simd_sum(r.y),
                                     simd_sum(r.z), simd_sum(r.w)) + EPS);
            r *= col_inv;
        }
        if (lane < (uint)HC) {
            *(device float4*)(comb_out + lane * HC) = r;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float p0 = pre_shared[0];
    const float p1 = pre_shared[1];
    const float p2 = pre_shared[2];
    const float p3 = pre_shared[3];

    using T4 = vec<T, 4>;
    using W4 = vec<W, 4>;
    constexpr uint D4 = D / 4;
    const device T4* x0 = (const device T4*)(x + size_t(row) * HC * D);
    const device T4* x1 = x0 + D4;
    const device T4* x2 = x1 + D4;
    const device T4* x3 = x2 + D4;
    const device W4* w4 = (const device W4*)weight;
    device T4* o4 = (device T4*)(out + size_t(row) * D);

    float4 kept[CHUNKS];
    float acc = 0;
    uint n = 0;
    for (uint d = tid; d < D4; d += TG, ++n) {
        const float4 value = fma(float4(p0), float4(x0[d]),
                             fma(float4(p1), float4(x1[d]),
                             fma(float4(p2), float4(x2[d]), float4(p3) * float4(x3[d]))));
        const float4 stored = float4(T4(value));
        kept[n] = stored;
        acc += dot(stored, stored);
    }
    acc = simd_sum(acc);
    threadgroup float partial[32];
    threadgroup float inv_rms[1];
    if (lane == 0) {
        partial[sg] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0;
        for (uint i = 0; i < TG / 32; ++i) {
            total += partial[i];
        }
        inv_rms[0] = metal::precise::rsqrt(
            total / float(D) + as_type<float>(uint(NORM_EPS_BITS)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = inv_rms[0];
    n = 0;
    for (uint d = tid; d < D4; d += TG, ++n) {
        o4[d] = T4(float4(w4[d]) * float4(T4(kept[n] * inv)));
    }
"""


def _hc_project_threads(values):
    return 32 * max(1, min(8, (values // 4 + 31) // 32))


def _hc_shapes_ok(x, fn):
    if x.ndim != 4 or fn.ndim != 2:
        return False
    batch, length, hc, width = x.shape
    return (
        _hc_available()
        and x.dtype in _HALF
        and fn.dtype == mx.float32
        and width % 4 == 0
        and fn.shape[1] == hc * width
        and 1 <= batch * length <= _HC_MAX_ROWS
    )


@cache
def _hc_boundary_project_kernel(expand):
    source = _HC_PROJECT_SOURCE.replace(
        "EXPAND_SETUP", _EXPAND_SETUP if expand else ""
    ).replace(
        "EXPAND_VALUE",
        _EXPAND_VALUE if expand else "const float4 v = float4(r4[c]);",
    )
    return mx.fast.metal_kernel(
        name=(
            "ernie_hc_boundary_expand_project"
            if expand
            else "ernie_hc_boundary_project"
        ),
        input_names=["res", "fn", "h", "post", "comb"] if expand else ["res", "fn"],
        output_names=["mixes", "stream"] if expand else ["mixes"],
        source=source,
    )


@cache
def _hc_collapse_norm_kernel():
    return mx.fast.metal_kernel(
        name="ernie_hc_boundary_collapse_norm",
        input_names=["x", "mixes", "scale", "base", "weight"],
        output_names=["out", "post", "comb"],
        source=_HC_COLLAPSE_NORM_SOURCE,
    )


def hc_project(x, fn, norm_eps):
    """Normalized hyper-connection mixes of ``x`` (B, L, HC, D)."""
    if not _hc_shapes_ok(x, fn):
        return None
    batch, length, hc, width = x.shape
    mix = fn.shape[0]
    threads = _hc_project_threads(hc * width)
    return _hc_boundary_project_kernel(False)(
        inputs=[x, fn],
        template=[
            ("T", x.dtype),
            ("HC", hc),
            ("D", width),
            ("MIX", mix),
            ("TG", threads),
            ("EPS_BITS", _bits(norm_eps)),
        ],
        grid=(batch * length * mix * threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(batch, length, mix)],
        output_dtypes=[mx.float32],
    )[0]


def hc_expand_project(h, residual, post, comb, fn, norm_eps):
    """Expand a sublayer output into the stream and project the next mixes.

    Returns ``(stream, mixes)``.
    """
    if not _hc_shapes_ok(residual, fn) or h.dtype != residual.dtype:
        return None
    batch, length, hc, width = residual.shape
    if (
        h.shape != (batch, length, width)
        or post.shape != (batch, length, hc)
        or comb.shape != (batch, length, hc, hc)
        or post.dtype != mx.float32
        or comb.dtype != mx.float32
    ):
        return None
    mix = fn.shape[0]
    threads = _hc_project_threads(hc * width)
    mixes, stream = _hc_boundary_project_kernel(True)(
        inputs=[residual, fn, h, post, comb],
        template=[
            ("T", residual.dtype),
            ("HC", hc),
            ("D", width),
            ("MIX", mix),
            ("TG", threads),
            ("EPS_BITS", _bits(norm_eps)),
        ],
        grid=(batch * length * mix * threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(batch, length, mix), (batch, length, hc, width)],
        output_dtypes=[mx.float32, residual.dtype],
    )
    return stream, mixes


@cache
def _hc_expand_stream_kernel():
    return mx.fast.metal_kernel(
        name="ernie_hc_boundary_expand_stream",
        input_names=["residual", "h", "post", "comb"],
        output_names=["out"],
        source=_HC_EXPAND_STREAM_SOURCE,
    )


def hc_expand_stream(h, residual, post, comb):
    """Expand a sublayer output into the stream without projecting it."""
    if residual.ndim != 4 or not _hc_available() or h.dtype != residual.dtype:
        return None
    batch, length, hc, width = residual.shape
    if (
        residual.dtype not in _HALF
        or width % 4
        or not 1 <= batch * length <= _HC_MAX_ROWS
        or h.shape != (batch, length, width)
        or post.shape != (batch, length, hc)
        or comb.shape != (batch, length, hc, hc)
        or post.dtype != mx.float32
        or comb.dtype != mx.float32
    ):
        return None
    threads = _hc_project_threads(hc * width)
    return _hc_expand_stream_kernel()(
        inputs=[residual, h, post, comb],
        template=[
            ("T", residual.dtype),
            ("HC", hc),
            ("D", width),
            ("TG", threads),
        ],
        grid=(threads, batch * length, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[residual.shape],
        output_dtypes=[residual.dtype],
    )[0]


def hc_collapse_norm(x, mixes, scale, base, weight, iters, eps, norm_eps):
    """Sinkhorn, collapse and layer norm for ``x`` (B, L, 4, D)."""
    if x.ndim != 4 or not _hc_available():
        return None
    batch, length, hc, width = x.shape
    if (
        hc != 4
        or x.dtype not in _HALF
        or width % 4
        or not 1 <= batch * length <= _HC_MAX_ROWS
        or mixes.shape != (batch, length, (2 + hc) * hc)
        or mixes.dtype != mx.float32
        or scale.dtype != mx.float32
        or base.dtype != mx.float32
        or weight.shape != (width,)
        or weight.dtype not in (*_HALF, mx.float32)
    ):
        return None
    threads = 32 * max(1, min(32, (width // 4 + 31) // 32))
    chunks = (width // 4 + threads - 1) // threads
    return _hc_collapse_norm_kernel()(
        inputs=[x, mixes, scale, base, weight],
        template=[
            ("T", x.dtype),
            ("W", weight.dtype),
            ("HC", hc),
            ("D", width),
            ("ITERS", int(iters)),
            ("EPS_INT", round(eps / 1e-9)),
            ("NORM_EPS_BITS", _bits(norm_eps)),
            ("TG", threads),
            ("CHUNKS", chunks),
        ],
        grid=(batch * length * threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[
            (batch, length, width),
            (batch, length, hc),
            (batch, length, hc, hc),
        ],
        output_dtypes=[x.dtype, mx.float32, mx.float32],
    )


@cache
def _hc_parts_kernel():
    return mx.fast.metal_kernel(
        name="ernie_hc_parts",
        input_names=["x", "fn"],
        output_names=["parts"],
        source=_HC_PARTS_SOURCE,
    )


@cache
def _hc_pre_kernel():
    return mx.fast.metal_kernel(
        name="ernie_hc_pre",
        input_names=["parts", "x", "scale", "base", "norm_weight", "consts"],
        output_names=["normed", "mixes"],
        header=_HEADER,
        source=_HC_PRE_SOURCE,
    )


@cache
def _hc_expand_kernel():
    return mx.fast.metal_kernel(
        name="ernie_hc_expand",
        input_names=["mixes", "y", "x", "scale", "base", "consts"],
        output_names=["out"],
        header=_HEADER,
        source=_HC_EXPAND_SOURCE,
    )


@cache
def _select_kernel():
    return mx.fast.metal_kernel(
        name="ernie_router_select",
        input_names=["s0", "s1", "bias", "routed_scale"],
        output_names=["inds", "weights"],
        source=_SELECT_SOURCE,
    )


@cache
def _vha_kernel():
    return mx.fast.metal_kernel(
        name="ernie_vha",
        input_names=["o", "mix"],
        output_names=["out"],
        source=_VHA_SOURCE,
    )


def vha(o, mix, groups):
    batch, heads, length, width = o.shape
    rows = batch * length
    parts = 1 if rows > _ROW_BLOCK else math.gcd(_ROW_BLOCK, heads)
    return _vha_kernel()(
        inputs=[o, mix],
        template=[
            ("T", o.dtype),
            ("H", heads),
            ("D", width),
            ("HPG", heads // groups),
            ("PARTS", parts),
        ],
        grid=(width, rows, parts),
        threadgroup=(min(width, 256), 1, 1),
        output_shapes=[(groups, rows, heads // groups * width)],
        output_dtypes=[o.dtype],
    )[0]


def hc_pre(x, fn, scale, base, norm_weight, consts):
    *lead, hc, width = x.shape
    rows = x.size // (hc * width)
    mix = fn.shape[0]
    slices = math.gcd(hc * width // 32, 32)
    block = _ROW_BLOCK if rows > _ROW_BLOCK else 1
    parts = _hc_parts_kernel()(
        inputs=[x, fn],
        template=[
            ("T", x.dtype),
            ("W", fn.dtype),
            ("HC", hc),
            ("D", width),
            ("MIX", mix),
            ("SLICES", slices),
            ("RB", block),
            ("NSG", 8),
        ],
        grid=(256 * slices, -(-rows // block), 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, mix + 1, slices)],
        output_dtypes=[mx.float32],
    )[0]
    return _hc_pre_kernel()(
        inputs=[parts, x, scale, base, norm_weight, consts],
        template=[
            ("T", x.dtype),
            ("HC", hc),
            ("D", width),
            ("MIX", mix),
            ("SLICES", slices),
        ],
        grid=(1024, rows, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(*lead, width), (*lead, mix)],
        output_dtypes=[x.dtype, mx.float32],
    )


def hc_expand(mixes, y, x, scale, base, consts, iters):
    *lead, hc, width = x.shape
    rows = x.size // (hc * width)
    return _hc_expand_kernel()(
        inputs=[mixes, y, x, scale, base, consts],
        template=[
            ("T", x.dtype),
            ("HC", hc),
            ("D", width),
            ("MIX", mixes.shape[-1]),
            ("ITERS", iters),
        ],
        grid=(256 * -(-width // 1024), rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )[0]


@cache
def _zeros(size):
    return mx.zeros((size,), dtype=mx.float32)


def route(x, weight, weight_1, bias, routed_scale, top_k, normalize):
    experts = weight.shape[0]
    first = moe_router_logits(x, weight, _zeros(experts))
    if first is None:
        return None
    second = moe_router_logits(x, weight_1, _zeros(experts))
    rows = x.shape[0]
    return _select_kernel()(
        inputs=[first[0], second[0], bias, routed_scale],
        template=[("E", experts), ("TOPK", top_k), ("NORM", int(normalize))],
        grid=(experts * rows, 1, 1),
        threadgroup=(experts, 1, 1),
        output_shapes=[(rows, top_k), (rows, top_k)],
        output_dtypes=[mx.uint32, mx.float32],
    )
