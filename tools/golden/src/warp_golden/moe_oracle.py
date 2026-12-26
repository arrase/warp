"""Clean-room pure-NumPy FP64/FP32 Mixture-of-Experts routing, packing, and layer oracles."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import ml_dtypes
import numpy as np

from warp_golden.package import GoldenError, write_package
from warp_golden.quant_oracle import (
    DEFAULT_RMS_NORM_EPS,
    MATRIX_NDIM,
    NVFP4_GROUP_SIZE,
    dequantize_nvfp4_planes,
    gemm_f64,
    nvfp4_scale_bytes,
    quantize_act_nvfp4_g16,
    rmsnorm,
    swiglu_f64,
)

DEFAULT_MOE_REPO_ID = "warp/moe-oracle"
DEFAULT_MOE_REVISION = "v0.3-s1"
DEFAULT_MOE_SEED = 20260420

WARP_ALIGN_4K = 4096
WARP_PLANE_ALIGN = 256
INT4_GROUP_SIZE = 32
INT4_SCALE_TILE_N = 64
INT4_MAX_F16_SCALE = 65504.0
NVFP4_MIN_N = 128
NVFP4_GLOBAL_SCALES_PER_EXPERT = 3
F32_BYTES = 4
F16_BYTES = 2
GELU_TANH_COEFF = 0.044715
GELU_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)


@dataclass(frozen=True, slots=True)
class MoeBlobLayout:
    """Pure-Python mirror of C++ MoeExpertBlobLayout in src/internal/warp/moe_layout.hpp."""

    codec: str
    activation: str
    router_policy: str
    num_layers: int
    num_experts: int
    top_k: int
    hidden_size: int
    intermediate_size: int
    norm_topk_prob: bool
    gate_codes_offset: int
    gate_codes_bytes: int
    up_codes_offset: int
    up_codes_bytes: int
    gate_up_codes_bytes: int
    gate_scales_offset: int
    gate_scales_bytes: int
    up_scales_offset: int
    up_scales_bytes: int
    gate_up_scales_bytes: int
    down_codes_offset: int
    down_codes_bytes: int
    down_scales_offset: int
    down_scales_bytes: int
    payload_bytes: int
    tail_pad_bytes: int
    blob_stride_bytes: int
    total_experts_bytes: int
    experts_scales_bytes: int
    scales_dtype: str
    scale_layout: str
    codes_layout: str
    group_size: int


@dataclass(frozen=True, slots=True)
class PackedInt4Expert:
    """Packed INT4_SYM_G32 expert blob and constituent SoA planes."""

    layout: MoeBlobLayout
    blob: np.ndarray
    gate_codes: np.ndarray
    up_codes: np.ndarray
    down_codes: np.ndarray
    gate_scales: np.ndarray
    up_scales: np.ndarray
    down_scales: np.ndarray


@dataclass(frozen=True, slots=True)
class PackedNvfp4Expert:
    """Packed NVFP4_PLANES expert blob, SoA planes, and distinct {s_gate, s_up, s_down} scales."""

    layout: MoeBlobLayout
    blob: np.ndarray
    gate_codes: np.ndarray
    up_codes: np.ndarray
    down_codes: np.ndarray
    gate_scales: np.ndarray
    up_scales: np.ndarray
    down_scales: np.ndarray
    global_scales: tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class MoeLayerReference:
    """Clean-room FP32 hybrid MoE reference outputs for GPU, CPU, and combined totals."""

    y_gpu: np.ndarray
    y_cpu: np.ndarray
    y_total: np.ndarray


def _round_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def compute_moe_blob_layout(  # noqa: PLR0913
    codec: str,
    activation: str,
    router_policy: str,
    *,
    num_layers: int,
    num_experts: int,
    top_k: int,
    hidden_size: int,
    intermediate_size: int,
    norm_topk_prob: bool = True,
) -> MoeBlobLayout:
    """Compute canonical per-expert SoA byte layout matching src/internal/warp/moe_layout.hpp."""
    if num_layers <= 0 or num_experts <= 0 or top_k <= 0 or top_k > num_experts:
        raise GoldenError("MoE layout requires num_layers > 0, num_experts > 0, and 1 <= top_k <= num_experts")
    if hidden_size <= 0 or intermediate_size <= 0:
        raise GoldenError("MoE layout requires positive hidden_size and intermediate_size")
    if activation not in ("geglu", "swiglu"):
        raise GoldenError(f"unsupported MoE activation: {activation!r}")
    if router_policy not in ("pre_norm_scaled_softmax", "softmax_topk"):
        raise GoldenError(f"unsupported MoE router_policy: {router_policy!r}")

    if codec == "INT4_SYM_G32":
        if (hidden_size % INT4_SCALE_TILE_N) != 0 or (intermediate_size % INT4_SCALE_TILE_N) != 0:
            raise GoldenError("INT4_SYM_G32 MoE layout requires hidden_size % 64 == 0 and intermediate_size % 64 == 0")
        gate_codes_bytes = intermediate_size * (hidden_size // 2)
        gate_scales_bytes = intermediate_size * (hidden_size // INT4_GROUP_SIZE) * F16_BYTES
        down_codes_bytes = hidden_size * (intermediate_size // 2)
        down_scales_bytes = hidden_size * (intermediate_size // INT4_GROUP_SIZE) * F16_BYTES
        scales_dtype = "F16"
        scale_layout = "tile_n64_k32"
        codes_layout = "row_k_lo_hi"
        group_size = INT4_GROUP_SIZE
        experts_scales_bytes = 0
    elif codec == "NVFP4_PLANES":
        if (hidden_size % NVFP4_MIN_N) != 0 or (intermediate_size % NVFP4_MIN_N) != 0:
            raise GoldenError(
                "NVFP4_PLANES MoE layout requires hidden_size % 128 == 0 and intermediate_size % 128 == 0"
            )
        gate_codes_bytes = intermediate_size * (hidden_size // 2)
        gate_scales_bytes = nvfp4_scale_bytes(intermediate_size, hidden_size)
        down_codes_bytes = hidden_size * (intermediate_size // 2)
        down_scales_bytes = nvfp4_scale_bytes(hidden_size, intermediate_size)
        scales_dtype = "UE4M3"
        scale_layout = "tiled_128x4"
        codes_layout = "row_k_lo_hi"
        group_size = NVFP4_GROUP_SIZE
        experts_scales_bytes = num_layers * num_experts * NVFP4_GLOBAL_SCALES_PER_EXPERT * F32_BYTES
    else:
        raise GoldenError(f"unsupported MoE codec: {codec!r}")

    up_codes_offset = gate_codes_bytes
    gate_up_codes_bytes = gate_codes_bytes * 2
    gate_scales_offset = gate_up_codes_bytes
    up_scales_offset = gate_scales_offset + gate_scales_bytes
    gate_up_scales_bytes = gate_scales_bytes * 2
    down_codes_offset = gate_scales_offset + gate_up_scales_bytes
    down_scales_offset = down_codes_offset + down_codes_bytes
    payload_bytes = down_scales_offset + down_scales_bytes
    blob_stride_bytes = _round_up(payload_bytes, WARP_ALIGN_4K)
    tail_pad_bytes = blob_stride_bytes - payload_bytes
    total_experts_bytes = num_layers * num_experts * blob_stride_bytes

    return MoeBlobLayout(
        codec=codec,
        activation=activation,
        router_policy=router_policy,
        num_layers=num_layers,
        num_experts=num_experts,
        top_k=top_k,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        norm_topk_prob=norm_topk_prob,
        gate_codes_offset=0,
        gate_codes_bytes=gate_codes_bytes,
        up_codes_offset=up_codes_offset,
        up_codes_bytes=gate_codes_bytes,
        gate_up_codes_bytes=gate_up_codes_bytes,
        gate_scales_offset=gate_scales_offset,
        gate_scales_bytes=gate_scales_bytes,
        up_scales_offset=up_scales_offset,
        up_scales_bytes=gate_scales_bytes,
        gate_up_scales_bytes=gate_up_scales_bytes,
        down_codes_offset=down_codes_offset,
        down_codes_bytes=down_codes_bytes,
        down_scales_offset=down_scales_offset,
        down_scales_bytes=down_scales_bytes,
        payload_bytes=payload_bytes,
        tail_pad_bytes=tail_pad_bytes,
        blob_stride_bytes=blob_stride_bytes,
        total_experts_bytes=total_experts_bytes,
        experts_scales_bytes=experts_scales_bytes,
        scales_dtype=scales_dtype,
        scale_layout=scale_layout,
        codes_layout=codes_layout,
        group_size=group_size,
    )


def gelu_pytorch_tanh_f64(x: np.ndarray) -> np.ndarray:
    """Compute exact FP64 gelu_pytorch_tanh: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))."""
    x_f64 = np.ascontiguousarray(x, dtype=np.float64)
    if not bool(np.isfinite(x_f64).all()):
        raise GoldenError("gelu_pytorch_tanh_f64 input must be finite")
    inner = GELU_SQRT_2_OVER_PI * (x_f64 + GELU_TANH_COEFF * (x_f64 * x_f64 * x_f64))
    return np.ascontiguousarray(0.5 * x_f64 * (1.0 + np.tanh(inner)), dtype=np.float64)


def geglu_f64(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Compute exact FP64 GeGLU: gelu_pytorch_tanh(gate) * up."""
    g = np.ascontiguousarray(gate, dtype=np.float64)
    u = np.ascontiguousarray(up, dtype=np.float64)
    if g.shape != u.shape:
        raise GoldenError(f"GeGLU shape mismatch: gate={list(g.shape)} up={list(u.shape)}")
    if not bool(np.isfinite(g).all()) or not bool(np.isfinite(u).all()):
        raise GoldenError("GeGLU inputs must be finite")
    return np.ascontiguousarray(gelu_pytorch_tanh_f64(g) * u, dtype=np.float64)


def _validated_2d_finite(arr: np.ndarray, label: str) -> np.ndarray:
    x = np.ascontiguousarray(arr)
    if x.ndim != MATRIX_NDIM or x.shape[0] == 0 or x.shape[1] == 0:
        raise GoldenError(f"{label} must be a non-empty 2D matrix, got shape {list(x.shape)}")
    if not bool(np.isfinite(x.astype(np.float64)).all()):
        raise GoldenError(f"{label} contains non-finite values")
    return x


def _validated_1d_finite(arr: np.ndarray, expected_len: int, label: str) -> np.ndarray:
    x = np.ascontiguousarray(arr, dtype=np.float32)
    if x.ndim != 1 or x.shape[0] != expected_len:
        raise GoldenError(f"{label} must have shape [{expected_len}], got {list(x.shape)}")
    if not bool(np.isfinite(x).all()):
        raise GoldenError(f"{label} contains non-finite values")
    return x


def _softmax_f64(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_v = np.exp(shifted)
    return np.ascontiguousarray(exp_v / np.sum(exp_v, axis=-1, keepdims=True), dtype=np.float64)


def _select_topk_descending(probs_f64: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
    num_tokens = probs_f64.shape[0]
    indices = np.empty((num_tokens, top_k), dtype=np.int32)
    values = np.empty((num_tokens, top_k), dtype=np.float64)
    for row in range(num_tokens):
        order = np.argsort(-probs_f64[row], kind="stable")[:top_k]
        indices[row] = order.astype(np.int32)
        values[row] = probs_f64[row, order]
    return indices, values


def route_prenorm_scaled_softmax(  # noqa: PLR0913, PLR0917
    residual_bf16: np.ndarray,
    router_proj_bf16: np.ndarray,
    router_scale_f32: np.ndarray,
    per_expert_scale_f32: np.ndarray,
    top_k: int,
    eps: float = DEFAULT_RMS_NORM_EPS,
) -> tuple[np.ndarray, np.ndarray]:
    """Unweighted RMSNorm -> * router_scale * rsqrt(H) -> FP32 softmax -> top-k renorm -> * per_expert_scale."""
    res_bf16 = _validated_2d_finite(np.asarray(residual_bf16, dtype=ml_dtypes.bfloat16), "residual_bf16")
    proj_bf16 = _validated_2d_finite(np.asarray(router_proj_bf16, dtype=ml_dtypes.bfloat16), "router_proj_bf16")
    _, hidden_size = res_bf16.shape
    num_experts, proj_h = proj_bf16.shape
    if proj_h != hidden_size:
        raise GoldenError(f"router_proj_bf16 width ({proj_h}) != residual_bf16 width ({hidden_size})")
    if top_k <= 0 or top_k > num_experts:
        raise GoldenError(f"top_k ({top_k}) must be in [1, {num_experts}]")

    r_scale = _validated_1d_finite(router_scale_f32, hidden_size, "router_scale_f32")
    e_scale = _validated_1d_finite(per_expert_scale_f32, num_experts, "per_expert_scale_f32")

    normed_f64 = rmsnorm(res_bf16.astype(np.float64), None, eps=eps)
    scaled_f32 = (normed_f64 * r_scale.astype(np.float64) * (1.0 / math.sqrt(float(hidden_size)))).astype(np.float32)
    logits_f32 = gemm_f64(scaled_f32.astype(np.float64), proj_bf16.astype(np.float64)).astype(np.float32)
    probs_f64 = _softmax_f64(logits_f32.astype(np.float64))

    topk_indices, topk_probs = _select_topk_descending(probs_f64, top_k)
    topk_norm = topk_probs / np.sum(topk_probs, axis=-1, keepdims=True)
    topk_weights = (topk_norm * e_scale.astype(np.float64)[topk_indices]).astype(np.float32)
    return topk_indices, np.ascontiguousarray(topk_weights, dtype=np.float32)


def route_softmax_topk(
    hidden_bf16: np.ndarray,
    router_proj_bf16: np.ndarray,
    top_k: int,
    *,
    norm_topk_prob: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Route via FP32 matmul -> FP32 softmax over all experts -> top-k -> optional renormalization."""
    x_bf16 = _validated_2d_finite(np.asarray(hidden_bf16, dtype=ml_dtypes.bfloat16), "hidden_bf16")
    proj_bf16 = _validated_2d_finite(np.asarray(router_proj_bf16, dtype=ml_dtypes.bfloat16), "router_proj_bf16")
    _, hidden_size = x_bf16.shape
    num_experts, proj_h = proj_bf16.shape
    if proj_h != hidden_size:
        raise GoldenError(f"router_proj_bf16 width ({proj_h}) != hidden_bf16 width ({hidden_size})")
    if top_k <= 0 or top_k > num_experts:
        raise GoldenError(f"top_k ({top_k}) must be in [1, {num_experts}]")

    logits_f32 = gemm_f64(x_bf16.astype(np.float64), proj_bf16.astype(np.float64)).astype(np.float32)
    probs_f64 = _softmax_f64(logits_f32.astype(np.float64))

    topk_indices, topk_probs = _select_topk_descending(probs_f64, top_k)
    if norm_topk_prob:
        topk_probs = topk_probs / np.sum(topk_probs, axis=-1, keepdims=True)
    return topk_indices, np.ascontiguousarray(topk_probs, dtype=np.float32)


def quantize_int4_sym_g32(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize [N, K] matrix into INT4_SYM_G32 row_k_lo_hi codes and tile_n64_k32 F16 scales."""
    w_src = _validated_2d_finite(weights, "weights")
    n_dim, k_dim = w_src.shape
    if (n_dim % INT4_SCALE_TILE_N) != 0 or (k_dim % INT4_GROUP_SIZE) != 0:
        raise GoldenError(f"INT4_SYM_G32 requires N % 64 == 0 and K % 32 == 0, got ({n_dim}, {k_dim})")

    w_f32 = w_src.astype(np.float32)
    k_groups = k_dim // INT4_GROUP_SIZE
    grouped = w_f32.reshape(n_dim, k_groups, INT4_GROUP_SIZE).astype(np.float64)
    w_min = np.min(grouped, axis=-1)
    w_max = np.max(grouped, axis=-1)
    d0 = np.maximum(-w_min / 8.0, w_max / 7.0)
    nonzero = d0 > 0.0

    safe_d0 = np.where(nonzero, d0, 1.0)
    scaled = grouped / safe_d0[:, :, None]
    rounded = np.trunc(scaled + np.copysign(0.5, scaled))
    q_int = np.where(nonzero[:, :, None], np.clip(rounded, -8.0, 7.0), 0.0).astype(np.int32)

    sum_wq = np.sum(grouped * q_int.astype(np.float64), axis=-1)
    sum_qq = np.sum(q_int * q_int, axis=-1)
    safe_qq = np.where(sum_qq > 0, sum_qq, 1)
    d_ls = np.where(nonzero, np.where(sum_qq > 0, sum_wq / safe_qq, d0), 0.0)
    if bool((~np.isfinite(d_ls) | (d_ls > INT4_MAX_F16_SCALE)).any()):
        raise GoldenError("INT4_SYM_G32 F16 scale overflow (> 65504.0)")

    scales_f16 = d_ls.astype(np.float32).astype(np.float16)
    scales_u16_logical = scales_f16.view(np.uint16)
    scales_tiled = np.ascontiguousarray(
        scales_u16_logical.reshape(n_dim // INT4_SCALE_TILE_N, INT4_SCALE_TILE_N, k_groups)
        .transpose(0, 2, 1)
        .reshape(-1),
        dtype=np.uint16,
    )

    nibbles = (q_int + 8).astype(np.uint8).reshape(n_dim, k_dim)
    codes_u8 = np.ascontiguousarray(nibbles[:, 0::2] | (nibbles[:, 1::2] << np.uint8(4)), dtype=np.uint8)
    return codes_u8, scales_tiled


def dequantize_int4_sym_g32(codes_u8: np.ndarray, scales_u16: np.ndarray, n: int, k: int) -> np.ndarray:
    """Dequantize INT4_SYM_G32 codes [N, K/2] + tile_n64_k32 F16 scales to FP64 [N, K]."""
    if n <= 0 or k <= 0 or (n % INT4_SCALE_TILE_N) != 0 or (k % INT4_GROUP_SIZE) != 0:
        raise GoldenError(f"invalid INT4_SYM_G32 shape ({n}, {k})")
    k_groups = k // INT4_GROUP_SIZE
    codes = np.ascontiguousarray(codes_u8, dtype=np.uint8).reshape(n, k // 2)
    scales_flat = np.ascontiguousarray(scales_u16, dtype=np.uint16).reshape(-1)
    if scales_flat.size != n * k_groups:
        raise GoldenError(f"INT4_SYM_G32 scales count {scales_flat.size} != expected {n * k_groups}")

    scales_logical = (
        scales_flat.reshape(n // INT4_SCALE_TILE_N, k_groups, INT4_SCALE_TILE_N).transpose(0, 2, 1).reshape(n, k_groups)
    )
    scales_f64 = scales_logical.view(np.float16).astype(np.float64)

    lo = (codes & np.uint8(0x0F)).astype(np.int32) - 8
    hi = ((codes >> np.uint8(4)) & np.uint8(0x0F)).astype(np.int32) - 8
    q = np.empty((n, k), dtype=np.int32)
    q[:, 0::2] = lo
    q[:, 1::2] = hi
    return np.ascontiguousarray(
        (q.reshape(n, k_groups, INT4_GROUP_SIZE).astype(np.float64) * scales_f64[:, :, None]).reshape(n, k),
        dtype=np.float64,
    )


def _validate_expert_weight_shapes(gate_w: np.ndarray, up_w: np.ndarray, down_w: np.ndarray) -> tuple[int, int]:
    g = _validated_2d_finite(gate_w, "gate_w")
    u = _validated_2d_finite(up_w, "up_w")
    d = _validated_2d_finite(down_w, "down_w")
    inter, hidden = g.shape
    if u.shape != (inter, hidden):
        raise GoldenError(f"up_w shape {list(u.shape)} != gate_w shape {list(g.shape)}")
    if d.shape != (hidden, inter):
        raise GoldenError(f"down_w shape {list(d.shape)} != expected [{hidden}, {inter}]")
    return hidden, inter


def _assemble_expert_blob(
    layout: MoeBlobLayout,
    segments: tuple[tuple[int, int, bytes], ...],
) -> np.ndarray:
    blob = np.zeros(layout.blob_stride_bytes, dtype=np.uint8)
    for offset, expected_len, data in segments:
        if len(data) != expected_len:
            raise GoldenError(f"segment at offset {offset} length {len(data)} != expected {expected_len}")
        blob[offset : offset + expected_len] = np.frombuffer(data, dtype=np.uint8)
    return blob


def pack_int4_sym_g32_expert(gate_w: np.ndarray, up_w: np.ndarray, down_w: np.ndarray) -> PackedInt4Expert:
    """Pack one INT4_SYM_G32 expert into the exact MoeExpertBlobLayout byte sequence."""
    hidden, inter = _validate_expert_weight_shapes(gate_w, up_w, down_w)
    layout = compute_moe_blob_layout(
        "INT4_SYM_G32",
        "geglu",
        "pre_norm_scaled_softmax",
        num_layers=1,
        num_experts=1,
        top_k=1,
        hidden_size=hidden,
        intermediate_size=inter,
    )
    gate_codes, gate_scales = quantize_int4_sym_g32(gate_w)
    up_codes, up_scales = quantize_int4_sym_g32(up_w)
    down_codes, down_scales = quantize_int4_sym_g32(down_w)

    blob = _assemble_expert_blob(
        layout,
        (
            (layout.gate_codes_offset, layout.gate_codes_bytes, gate_codes.tobytes()),
            (layout.up_codes_offset, layout.up_codes_bytes, up_codes.tobytes()),
            (layout.gate_scales_offset, layout.gate_scales_bytes, gate_scales.astype("<u2").tobytes()),
            (layout.up_scales_offset, layout.up_scales_bytes, up_scales.astype("<u2").tobytes()),
            (layout.down_codes_offset, layout.down_codes_bytes, down_codes.tobytes()),
            (layout.down_scales_offset, layout.down_scales_bytes, down_scales.astype("<u2").tobytes()),
        ),
    )
    return PackedInt4Expert(
        layout=layout,
        blob=blob,
        gate_codes=gate_codes,
        up_codes=up_codes,
        down_codes=down_codes,
        gate_scales=gate_scales,
        up_scales=up_scales,
        down_scales=down_scales,
    )


def pack_nvfp4_planes_expert(gate_w: np.ndarray, up_w: np.ndarray, down_w: np.ndarray) -> PackedNvfp4Expert:
    """Pack one NVFP4_PLANES expert into MoeExpertBlobLayout with distinct {s_gate, s_up, s_down}."""
    hidden, inter = _validate_expert_weight_shapes(gate_w, up_w, down_w)
    layout = compute_moe_blob_layout(
        "NVFP4_PLANES",
        "swiglu",
        "softmax_topk",
        num_layers=1,
        num_experts=1,
        top_k=1,
        hidden_size=hidden,
        intermediate_size=inter,
    )
    gate_codes, gate_scales, s_gate, _ = quantize_act_nvfp4_g16(np.asarray(gate_w, dtype=ml_dtypes.bfloat16))
    up_codes, up_scales, s_up, _ = quantize_act_nvfp4_g16(np.asarray(up_w, dtype=ml_dtypes.bfloat16))
    down_codes, down_scales, s_down, _ = quantize_act_nvfp4_g16(np.asarray(down_w, dtype=ml_dtypes.bfloat16))

    blob = _assemble_expert_blob(
        layout,
        (
            (layout.gate_codes_offset, layout.gate_codes_bytes, gate_codes.tobytes()),
            (layout.up_codes_offset, layout.up_codes_bytes, up_codes.tobytes()),
            (layout.gate_scales_offset, layout.gate_scales_bytes, gate_scales.tobytes()),
            (layout.up_scales_offset, layout.up_scales_bytes, up_scales.tobytes()),
            (layout.down_codes_offset, layout.down_codes_bytes, down_codes.tobytes()),
            (layout.down_scales_offset, layout.down_scales_bytes, down_scales.tobytes()),
        ),
    )
    return PackedNvfp4Expert(
        layout=layout,
        blob=blob,
        gate_codes=gate_codes,
        up_codes=up_codes,
        down_codes=down_codes,
        gate_scales=gate_scales,
        up_scales=up_scales,
        down_scales=down_scales,
        global_scales=(s_gate, s_up, s_down),
    )


def _dequantize_packed_expert(
    blob: np.ndarray,
    layout: MoeBlobLayout,
    global_scales: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if layout.tail_pad_bytes > 0 and bool(np.any(blob[layout.payload_bytes :] != 0)):
        raise GoldenError("packed expert blob has non-zero tail padding")

    gate_codes = blob[layout.gate_codes_offset : layout.gate_codes_offset + layout.gate_codes_bytes]
    up_codes = blob[layout.up_codes_offset : layout.up_codes_offset + layout.up_codes_bytes]
    gate_scales = blob[layout.gate_scales_offset : layout.gate_scales_offset + layout.gate_scales_bytes]
    up_scales = blob[layout.up_scales_offset : layout.up_scales_offset + layout.up_scales_bytes]
    down_codes = blob[layout.down_codes_offset : layout.down_codes_offset + layout.down_codes_bytes]
    down_scales = blob[layout.down_scales_offset : layout.down_scales_offset + layout.down_scales_bytes]

    inter = layout.intermediate_size
    hidden = layout.hidden_size
    if layout.codec == "INT4_SYM_G32":
        gate_w = dequantize_int4_sym_g32(gate_codes, np.frombuffer(gate_scales.tobytes(), dtype="<u2"), inter, hidden)
        up_w = dequantize_int4_sym_g32(up_codes, np.frombuffer(up_scales.tobytes(), dtype="<u2"), inter, hidden)
        down_w = dequantize_int4_sym_g32(down_codes, np.frombuffer(down_scales.tobytes(), dtype="<u2"), hidden, inter)
        return gate_w, up_w, down_w

    if global_scales is None:
        raise GoldenError("NVFP4_PLANES reference requires expert_global_scales [E, 3]")
    s_gate, s_up, s_down = float(global_scales[0]), float(global_scales[1]), float(global_scales[2])
    gate_w = dequantize_nvfp4_planes(gate_codes, gate_scales, s_gate, inter, hidden)
    up_w = dequantize_nvfp4_planes(up_codes, up_scales, s_up, inter, hidden)
    down_w = dequantize_nvfp4_planes(down_codes, down_scales, s_down, hidden, inter)
    return gate_w, up_w, down_w


def _validate_global_scales_and_mask(
    layout: MoeBlobLayout,
    expert_global_scales: np.ndarray | None,
    resident_mask: np.ndarray | None,
) -> tuple[np.ndarray | None, np.ndarray]:
    scales: np.ndarray | None = None
    if layout.codec == "NVFP4_PLANES":
        if expert_global_scales is None:
            raise GoldenError("expert_global_scales is required for NVFP4_PLANES")
        scales = np.ascontiguousarray(expert_global_scales, dtype=np.float32)
        if scales.shape != (layout.num_experts, NVFP4_GLOBAL_SCALES_PER_EXPERT):
            raise GoldenError(f"expert_global_scales must have shape [{layout.num_experts}, 3]")
        if not bool(np.isfinite(scales).all()) or bool((scales <= 0.0).any()):
            raise GoldenError("expert_global_scales must be finite and positive")
    elif expert_global_scales is not None:
        raise GoldenError("expert_global_scales must be None for INT4_SYM_G32")

    if resident_mask is None:
        return scales, np.ones(layout.num_experts, dtype=bool)
    mask = np.ascontiguousarray(resident_mask, dtype=bool)
    if mask.shape != (layout.num_experts,):
        raise GoldenError(f"resident_mask must have shape [{layout.num_experts}]")
    return scales, mask


def _validate_routing_and_blobs(
    x_bf16: np.ndarray,
    topk_indices: np.ndarray,
    topk_weights: np.ndarray,
    expert_blobs: np.ndarray,
    layout: MoeBlobLayout,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_arr = _validated_2d_finite(np.asarray(x_bf16, dtype=ml_dtypes.bfloat16), "x_bf16")
    num_tokens, hidden = x_arr.shape
    if hidden != layout.hidden_size:
        raise GoldenError(f"x_bf16 hidden_size ({hidden}) != layout.hidden_size ({layout.hidden_size})")

    idx = np.ascontiguousarray(topk_indices, dtype=np.int32)
    wts = np.ascontiguousarray(topk_weights, dtype=np.float32)
    if idx.shape != (num_tokens, layout.top_k) or wts.shape != (num_tokens, layout.top_k):
        raise GoldenError("topk_indices and topk_weights must have shape [M, top_k]")
    if bool((idx < 0).any()) or bool((idx >= layout.num_experts).any()):
        raise GoldenError("topk_indices contains out-of-range expert index")
    if not bool(np.isfinite(wts).all()):
        raise GoldenError("topk_weights contains non-finite values")

    blobs = np.ascontiguousarray(expert_blobs, dtype=np.uint8)
    if blobs.shape != (layout.num_experts, layout.blob_stride_bytes):
        raise GoldenError(
            f"expert_blobs shape {list(blobs.shape)} != expected [{layout.num_experts}, {layout.blob_stride_bytes}]"
        )
    return x_arr, idx, wts, blobs


def moe_layer_reference_f64(  # noqa: PLR0913
    x_bf16: np.ndarray,
    topk_indices: np.ndarray,
    topk_weights: np.ndarray,
    expert_blobs: np.ndarray,
    layout: MoeBlobLayout,
    *,
    expert_global_scales: np.ndarray | None = None,
    resident_mask: np.ndarray | None = None,
) -> MoeLayerReference:
    """Compute clean-room FP64 MoE layer reference split into GPU resident, CPU cold, and total FP32 outputs."""
    x_arr, idx, wts, blobs = _validate_routing_and_blobs(x_bf16, topk_indices, topk_weights, expert_blobs, layout)
    scales, mask = _validate_global_scales_and_mask(layout, expert_global_scales, resident_mask)
    num_tokens, hidden = x_arr.shape
    x_f64 = x_arr.astype(np.float64)
    act_fn = geglu_f64 if layout.activation == "geglu" else swiglu_f64

    dequant_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for expert_id in np.unique(idx).tolist():
        e_scales = scales[expert_id] if scales is not None else None
        dequant_cache[expert_id] = _dequantize_packed_expert(blobs[expert_id], layout, e_scales)

    acc_gpu = np.zeros((num_tokens, hidden), dtype=np.float64)
    acc_cpu = np.zeros((num_tokens, hidden), dtype=np.float64)
    acc_total = np.zeros((num_tokens, hidden), dtype=np.float64)

    for tok in range(num_tokens):
        x_row = x_f64[tok : tok + 1]
        for slot in range(layout.top_k):
            expert_id = int(idx[tok, slot])
            weight = float(wts[tok, slot])
            gate_w, up_w, down_w = dequant_cache[expert_id]
            gate_out = gemm_f64(x_row, gate_w)
            up_out = gemm_f64(x_row, up_w)
            act_out = act_fn(gate_out, up_out)
            contrib = weight * gemm_f64(act_out, down_w)[0]
            acc_total[tok] += contrib
            if mask[expert_id]:
                acc_gpu[tok] += contrib
            else:
                acc_cpu[tok] += contrib

    return MoeLayerReference(
        y_gpu=np.ascontiguousarray(acc_gpu, dtype=np.float32),
        y_cpu=np.ascontiguousarray(acc_cpu, dtype=np.float32),
        y_total=np.ascontiguousarray(acc_total, dtype=np.float32),
    )


def _build_hybrid_resident_mask(topk_indices: np.ndarray, num_experts: int) -> np.ndarray:
    """Build deterministic resident mask with token 0 fully cold (0-hot) and the first disjoint token fully hot.

    Every expert routed for token 0 is marked cold (False). If any later token's top-k set is disjoint from
    token 0, all experts in the first such row are marked hot (True), guaranteeing full-hot coverage alongside
    token 0's 0-hot row; otherwise remaining non-cold experts span mixed/hot residency.
    """
    mask = np.zeros(num_experts, dtype=bool)
    cold_experts = set(topk_indices[0].tolist())
    hot_experts: set[int] = set()
    for row in topk_indices[1:]:
        candidates = set(row.tolist())
        if candidates.isdisjoint(cold_experts):
            hot_experts = candidates
            break
    if not hot_experts and topk_indices.shape[0] > 1:
        hot_experts = set(topk_indices[1].tolist()) - cold_experts
    for e in range(num_experts):
        if e not in cold_experts and (e in hot_experts or (e % 2 == 0)):
            mask[e] = True
    return mask


def _build_int4_geglu_fixture(rng: np.random.Generator) -> dict[str, np.ndarray]:
    num_tokens, num_experts, top_k, hidden, inter = 8, 16, 4, 128, 64
    layout = compute_moe_blob_layout(
        "INT4_SYM_G32",
        "geglu",
        "pre_norm_scaled_softmax",
        num_layers=1,
        num_experts=num_experts,
        top_k=top_k,
        hidden_size=hidden,
        intermediate_size=inter,
    )
    residual_bf16 = np.ascontiguousarray(rng.normal(0.0, 1.2, size=(num_tokens, hidden)), dtype=ml_dtypes.bfloat16)
    x_bf16 = np.ascontiguousarray(rng.normal(0.0, 0.8, size=(num_tokens, hidden)), dtype=ml_dtypes.bfloat16)
    router_proj_bf16 = np.ascontiguousarray(rng.normal(0.0, 0.4, size=(num_experts, hidden)), dtype=ml_dtypes.bfloat16)
    router_scale_f32 = np.ascontiguousarray(rng.uniform(0.75, 1.35, size=(hidden,)), dtype=np.float32)
    per_expert_scale_f32 = np.ascontiguousarray(rng.uniform(0.6, 1.4, size=(num_experts,)), dtype=np.float32)

    topk_indices, topk_weights = route_prenorm_scaled_softmax(
        residual_bf16,
        router_proj_bf16,
        router_scale_f32,
        per_expert_scale_f32,
        top_k,
    )

    blobs = np.empty((num_experts, layout.blob_stride_bytes), dtype=np.uint8)
    for e in range(num_experts):
        gate_w = rng.normal(0.0, 0.15, size=(inter, hidden)).astype(ml_dtypes.bfloat16)
        up_w = rng.normal(0.0, 0.15, size=(inter, hidden)).astype(ml_dtypes.bfloat16)
        down_w = rng.normal(0.0, 0.15, size=(hidden, inter)).astype(ml_dtypes.bfloat16)
        blobs[e] = pack_int4_sym_g32_expert(gate_w, up_w, down_w).blob

    resident_mask = _build_hybrid_resident_mask(topk_indices, num_experts)
    ref = moe_layer_reference_f64(
        x_bf16,
        topk_indices,
        topk_weights,
        blobs,
        layout,
        resident_mask=resident_mask,
    )
    return {
        "int4_geglu.residual_bf16": residual_bf16,
        "int4_geglu.x_bf16": x_bf16,
        "int4_geglu.router_proj_bf16": router_proj_bf16,
        "int4_geglu.router_scale_f32": router_scale_f32,
        "int4_geglu.per_expert_scale_f32": per_expert_scale_f32,
        "int4_geglu.topk_indices_i32": topk_indices,
        "int4_geglu.topk_weights_f32": topk_weights,
        "int4_geglu.expert_blobs_u8": blobs,
        "int4_geglu.resident_mask_u8": resident_mask.astype(np.uint8),
        "int4_geglu.y_gpu_f32": ref.y_gpu,
        "int4_geglu.y_cpu_f32": ref.y_cpu,
        "int4_geglu.y_total_f32": ref.y_total,
    }


def _build_nvfp4_swiglu_fixture(rng: np.random.Generator) -> dict[str, np.ndarray]:
    num_tokens, num_experts, top_k, hidden, inter = 8, 16, 4, 256, 256
    layout = compute_moe_blob_layout(
        "NVFP4_PLANES",
        "swiglu",
        "softmax_topk",
        num_layers=1,
        num_experts=num_experts,
        top_k=top_k,
        hidden_size=hidden,
        intermediate_size=inter,
    )
    x_bf16 = np.ascontiguousarray(rng.normal(0.0, 0.75, size=(num_tokens, hidden)), dtype=ml_dtypes.bfloat16)
    router_proj_bf16 = np.ascontiguousarray(rng.normal(0.0, 0.35, size=(num_experts, hidden)), dtype=ml_dtypes.bfloat16)
    topk_indices, topk_weights = route_softmax_topk(x_bf16, router_proj_bf16, top_k, norm_topk_prob=True)

    blobs = np.empty((num_experts, layout.blob_stride_bytes), dtype=np.uint8)
    global_scales = np.empty((num_experts, NVFP4_GLOBAL_SCALES_PER_EXPERT), dtype=np.float32)
    for e in range(num_experts):
        # Deliberately distinct weight amplitudes so s_gate != s_up != s_down for every expert.
        gate_w = rng.normal(0.0, 0.12, size=(inter, hidden)).astype(ml_dtypes.bfloat16)
        up_w = rng.normal(0.0, 0.36, size=(inter, hidden)).astype(ml_dtypes.bfloat16)
        down_w = rng.normal(0.0, 0.65, size=(hidden, inter)).astype(ml_dtypes.bfloat16)
        packed = pack_nvfp4_planes_expert(gate_w, up_w, down_w)
        blobs[e] = packed.blob
        global_scales[e] = np.array(packed.global_scales, dtype=np.float32)

    resident_mask = _build_hybrid_resident_mask(topk_indices, num_experts)
    ref = moe_layer_reference_f64(
        x_bf16,
        topk_indices,
        topk_weights,
        blobs,
        layout,
        expert_global_scales=global_scales,
        resident_mask=resident_mask,
    )
    return {
        "nvfp4_swiglu.x_bf16": x_bf16,
        "nvfp4_swiglu.router_proj_bf16": router_proj_bf16,
        "nvfp4_swiglu.topk_indices_i32": topk_indices,
        "nvfp4_swiglu.topk_weights_f32": topk_weights,
        "nvfp4_swiglu.expert_blobs_u8": blobs,
        "nvfp4_swiglu.expert_global_scales_f32": global_scales,
        "nvfp4_swiglu.resident_mask_u8": resident_mask.astype(np.uint8),
        "nvfp4_swiglu.y_gpu_f32": ref.y_gpu,
        "nvfp4_swiglu.y_cpu_f32": ref.y_cpu,
        "nvfp4_swiglu.y_total_f32": ref.y_total,
    }


def _build_full_geometry_router_fixtures(rng: np.random.Generator) -> dict[str, np.ndarray]:
    m_tokens = 4
    # Geometry A: 128 experts x H=2816, top-8, PreNormScaledSoftmax.
    res_a = np.ascontiguousarray(rng.normal(0.0, 1.0, size=(m_tokens, 2816)), dtype=ml_dtypes.bfloat16)
    proj_a = np.ascontiguousarray(rng.normal(0.0, 0.25, size=(128, 2816)), dtype=ml_dtypes.bfloat16)
    r_scale_a = np.ascontiguousarray(rng.uniform(0.8, 1.2, size=(2816,)), dtype=np.float32)
    e_scale_a = np.ascontiguousarray(rng.uniform(0.5, 1.5, size=(128,)), dtype=np.float32)
    idx_a, wts_a = route_prenorm_scaled_softmax(res_a, proj_a, r_scale_a, e_scale_a, top_k=8)

    # Geometry B: 256 experts x H=2048, top-8, SoftmaxTopK (norm_topk_prob=True & False).
    x_b = np.ascontiguousarray(rng.normal(0.0, 1.0, size=(m_tokens, 2048)), dtype=ml_dtypes.bfloat16)
    proj_b = np.ascontiguousarray(rng.normal(0.0, 0.25, size=(256, 2048)), dtype=ml_dtypes.bfloat16)
    idx_b, wts_b_norm = route_softmax_topk(x_b, proj_b, top_k=8, norm_topk_prob=True)
    _, wts_b_raw = route_softmax_topk(x_b, proj_b, top_k=8, norm_topk_prob=False)

    return {
        "router_prenorm_128x2816.residual_bf16": res_a,
        "router_prenorm_128x2816.router_proj_bf16": proj_a,
        "router_prenorm_128x2816.router_scale_f32": r_scale_a,
        "router_prenorm_128x2816.per_expert_scale_f32": e_scale_a,
        "router_prenorm_128x2816.topk_indices_i32": idx_a,
        "router_prenorm_128x2816.topk_weights_f32": wts_a,
        "router_softmax_256x2048.hidden_bf16": x_b,
        "router_softmax_256x2048.router_proj_bf16": proj_b,
        "router_softmax_256x2048.topk_indices_i32": idx_b,
        "router_softmax_256x2048.topk_weights_norm_f32": wts_b_norm,
        "router_softmax_256x2048.topk_weights_raw_f32": wts_b_raw,
    }


def generate_moe_ref_package(
    output_dir: Path,
    seed: int = DEFAULT_MOE_SEED,
    *,
    repo_id: str = DEFAULT_MOE_REPO_ID,
    revision: str = DEFAULT_MOE_REVISION,
) -> dict[str, Any]:
    """Generate a verified GoldenPackage containing clean-room Phase 14 MoE reference oracles."""
    rng = np.random.default_rng(seed)
    tensors: dict[str, np.ndarray] = {}
    tensors.update(_build_int4_geglu_fixture(rng))
    tensors.update(_build_nvfp4_swiglu_fixture(rng))
    tensors.update(_build_full_geometry_router_fixtures(rng))
    return write_package(output_dir, tensors, repo_id=repo_id, revision=revision)
