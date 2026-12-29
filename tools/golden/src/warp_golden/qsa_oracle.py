"""Clean-room pure-NumPy FP64/FP32 QSA sparse attention, M-RoPE, and FWHT-256 oracles for Warp."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import ml_dtypes
import numpy as np

from warp_golden.package import GoldenError, write_package
from warp_golden.quant_oracle import (
    E2M1_MAX_FINITE,
    E4M3_MAX_FINITE,
    NVFP4_GROUP_SIZE,
    UE4M3_MAX_CODE,
    UE4M3_MIN_POS,
    e2m1_lut_f64,
    e4m3_lut_f64,
    f32_to_e2m1_rn_satfinite,
    f32_to_e4m3_rn_satfinite,
    rmsnorm,
)

DEFAULT_QSA_REPO_ID = "warp/qsa-oracle"
DEFAULT_QSA_REVISION = "v1.0-s1"
DEFAULT_QSA_SEED = 20260421

QSA_HIDDEN_SIZE = 2048
QSA_NUM_ATTENTION_HEADS = 16
QSA_NUM_KV_HEADS = 2
QSA_HEAD_DIM = 256
QSA_PARTIAL_ROTARY_FACTOR = 0.25
QSA_ROTARY_DIM = 64
QSA_MROPE_SECTION: tuple[int, int, int] = (11, 11, 10)
QSA_ROPE_THETA = 10_000_000.0
QSA_RMS_NORM_EPS = 1e-6

QSA_INDEXER_N_HEADS = 4
QSA_INDEXER_KV_HEADS = 1
QSA_INDEXER_HEAD_DIM = 128
QSA_INDEXER_BUDGET = 2048
QSA_INDEXER_COMPRESS_RATIO = 4
QSA_MAX_SELECTED_KEYS = QSA_INDEXER_BUDGET + QSA_INDEXER_COMPRESS_RATIO - 1

QSA_INT8_MAX = 127.0
QSA_INT8_GROUP_SIZE = 32
QSA_INT8_FP16_MAX_FINITE = 65504.0
MROPE_GRID_DIMS = 3
MATRIX_NDIM = 2
HEAD_TENSOR_NDIM = 3

KvQuantMode = Literal["exact", "int8", "nvfp4_fwht256"]

_E2M1_LUT_F64 = e2m1_lut_f64()
_UE4M3_LUT_F64 = e4m3_lut_f64()[: UE4M3_MAX_CODE + 1].copy()
_UE4M3_LUT_F32 = _UE4M3_LUT_F64.astype(np.float32)


@dataclass(frozen=True, slots=True)
class QsaConfig:
    """Architecture and numerical configuration for Qwen4-Exp QSA attention."""

    hidden_size: int = QSA_HIDDEN_SIZE
    num_attention_heads: int = QSA_NUM_ATTENTION_HEADS
    num_kv_heads: int = QSA_NUM_KV_HEADS
    head_dim: int = QSA_HEAD_DIM
    partial_rotary_factor: float = QSA_PARTIAL_ROTARY_FACTOR
    mrope_section: tuple[int, int, int] = QSA_MROPE_SECTION
    rope_theta: float = QSA_ROPE_THETA
    rms_norm_eps: float = QSA_RMS_NORM_EPS
    indexer_n_heads: int = QSA_INDEXER_N_HEADS
    indexer_kv_heads: int = QSA_INDEXER_KV_HEADS
    indexer_head_dim: int = QSA_INDEXER_HEAD_DIM
    indexer_budget: int = QSA_INDEXER_BUDGET
    indexer_compress_ratio: int = QSA_INDEXER_COMPRESS_RATIO

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def group_budget(self) -> int:
        return self.indexer_budget // self.indexer_compress_ratio

    @property
    def max_selected_keys(self) -> int:
        return self.indexer_budget + self.indexer_compress_ratio - 1

    @property
    def attn_scale(self) -> float:
        return 1.0 / math.sqrt(float(self.head_dim))

    @property
    def indexer_scale(self) -> float:
        return 1.0 / math.sqrt(float(self.indexer_head_dim))


DEFAULT_QSA_CONFIG = QsaConfig()


@dataclass(frozen=True, slots=True)
class QsaIndexerWeights:
    """Weights for Qwen4ExpTextQSAIndexer."""

    index_qk_proj_w: np.ndarray
    q_norm_w: np.ndarray
    k_norm_w: np.ndarray


@dataclass(frozen=True, slots=True)
class QsaAttentionWeights:
    """Weights for Qwen4ExpTextAttention including its embedded QSA indexer."""

    q_proj_w: np.ndarray
    k_proj_w: np.ndarray
    v_proj_w: np.ndarray
    o_proj_w: np.ndarray
    q_norm_w: np.ndarray
    k_norm_w: np.ndarray
    indexer: QsaIndexerWeights


@dataclass(frozen=True, slots=True)
class QsaIndexerState:
    """Immutable snapshot of compressed Indexer K blocks and incomplete 0..(R-1) compression tail."""

    compressed_k_f64: np.ndarray
    tail_k_f64: np.ndarray
    tail_cos_f64: np.ndarray
    tail_sin_f64: np.ndarray
    past_len: int
    group_size: int

    @classmethod
    def empty(
        cls,
        indexer_head_dim: int = QSA_INDEXER_HEAD_DIM,
        rotary_dim: int = QSA_ROTARY_DIM,
        group_size: int = QSA_INDEXER_COMPRESS_RATIO,
    ) -> QsaIndexerState:
        return cls(
            compressed_k_f64=np.zeros((0, indexer_head_dim), dtype=np.float64),
            tail_k_f64=np.zeros((0, indexer_head_dim), dtype=np.float64),
            tail_cos_f64=np.zeros((0, rotary_dim), dtype=np.float64),
            tail_sin_f64=np.zeros((0, rotary_dim), dtype=np.float64),
            past_len=0,
            group_size=group_size,
        )


@dataclass(frozen=True, slots=True)
class QsaIndexerStepResult:
    """Outputs of a single QSA Indexer step."""

    topk_indices_i32: np.ndarray
    scores_f64: np.ndarray
    q_prepped_f64: np.ndarray
    new_compressed_k_f64: np.ndarray
    next_state: QsaIndexerState


@dataclass(frozen=True, slots=True)
class QsaKvState:
    """Immutable snapshot of accumulated KV cache and QSA Indexer state."""

    k_f64: np.ndarray
    v_f64: np.ndarray
    indexer_state: QsaIndexerState

    @classmethod
    def empty(cls, config: QsaConfig = DEFAULT_QSA_CONFIG) -> QsaKvState:
        return cls(
            k_f64=np.zeros((0, config.num_kv_heads, config.head_dim), dtype=np.float64),
            v_f64=np.zeros((0, config.num_kv_heads, config.head_dim), dtype=np.float64),
            indexer_state=QsaIndexerState.empty(
                config.indexer_head_dim,
                config.rotary_dim,
                config.indexer_compress_ratio,
            ),
        )


@dataclass(frozen=True, slots=True)
class Int8KvQuantized:
    """Symmetric group-quantized INT8 KV payload with IEEE-754 FP16 scales (group-32 default)."""

    codes_i8: np.ndarray
    scales_f16: np.ndarray
    group_size: int

    @property
    def codes_u8(self) -> np.ndarray:
        return np.ascontiguousarray(self.codes_i8.view(np.uint8), dtype=np.uint8)


@dataclass(frozen=True, slots=True)
class Nvfp4FwhtKvQuantized:
    """FWHT-256 rotated two-level NVFP4 KV payload (E2M1 nibbles + UE4M3 <= 0x7E + FP32 global scale)."""

    codes_u8: np.ndarray
    scales_u8: np.ndarray
    global_scales_f32: np.ndarray


@dataclass(frozen=True, slots=True)
class QsaAttentionStepResult:
    """Outputs of an end-to-end QSA sparse attention step."""

    topk_indices_i32: np.ndarray
    indexer_scores_f64: np.ndarray
    q_prepped_f64: np.ndarray
    k_prepped_f64: np.ndarray
    o_pre_gate_f64: np.ndarray
    o_gated_f64: np.ndarray
    o_proj_f64: np.ndarray
    next_kv_state: QsaKvState


def _to_f64_finite(arr: np.ndarray, name: str) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=np.float64)
    if not bool(np.isfinite(out).all()):
        raise GoldenError(f"{name} contains non-finite values")
    return out


def _to_bf16(arr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=ml_dtypes.bfloat16)


def _sigmoid_f64(x: np.ndarray) -> np.ndarray:
    pos = x >= 0.0
    exp_neg = np.exp(np.where(pos, -x, 0.0))
    exp_pos = np.exp(np.where(pos, 0.0, x))
    return np.asarray(np.where(pos, 1.0 / (1.0 + exp_neg), exp_pos / (1.0 + exp_pos)), dtype=np.float64)


def _validate_qsa_config(config: QsaConfig) -> None:
    if config.num_attention_heads <= 0 or config.num_kv_heads <= 0:
        raise GoldenError("num_attention_heads and num_kv_heads must be positive")
    if (config.num_attention_heads % config.num_kv_heads) != 0:
        raise GoldenError("num_attention_heads must be divisible by num_kv_heads")
    if config.indexer_kv_heads != 1:
        raise GoldenError(f"QSA requires indexer_kv_heads == 1, got {config.indexer_kv_heads}")
    if config.indexer_budget <= 0 or config.indexer_compress_ratio <= 0:
        raise GoldenError("indexer_budget and indexer_compress_ratio must be positive")
    if (config.indexer_budget % config.indexer_compress_ratio) != 0:
        raise GoldenError("indexer_budget must be divisible by indexer_compress_ratio")
    if config.rotary_dim <= 0 or (config.rotary_dim % 2) != 0 or config.rotary_dim > config.indexer_head_dim:
        raise GoldenError(f"invalid rotary_dim={config.rotary_dim} for indexer_head_dim={config.indexer_head_dim}")
    if sum(config.mrope_section) != config.rotary_dim // 2:
        raise GoldenError(
            f"sum(mrope_section)={sum(config.mrope_section)} != rotary_dim // 2 ({config.rotary_dim // 2})"
        )


def rmsnorm_one_plus_w(
    x: np.ndarray,
    weight: np.ndarray,
    *,
    eps: float = QSA_RMS_NORM_EPS,
) -> np.ndarray:
    """Compute exact FP64 (1 + w) RMSNorm matching Qwen4ExpTextRMSNorm."""
    return rmsnorm(x, weight, eps=eps, weight_offset=1.0)


def _normalize_position_ids_3d(position_ids: np.ndarray) -> np.ndarray:
    pos = np.asarray(position_ids)
    if not np.issubdtype(pos.dtype, np.integer):
        raise GoldenError(f"position_ids must be an integer array, got dtype {pos.dtype}")
    if pos.ndim == 1:
        if pos.size == 0:
            raise GoldenError("position_ids must be non-empty")
        return np.broadcast_to(pos[None, :], (MROPE_GRID_DIMS, pos.size)).astype(np.int64, copy=True)
    if pos.ndim == MATRIX_NDIM and pos.shape[0] == MROPE_GRID_DIMS and pos.shape[1] > 0:
        return np.ascontiguousarray(pos, dtype=np.int64)
    raise GoldenError(f"position_ids must have shape [T] or [3, T], got {list(pos.shape)}")


def compute_mrope_cos_sin_f64(
    position_ids: np.ndarray,
    *,
    head_dim: int = QSA_HEAD_DIM,
    partial_rotary_factor: float = QSA_PARTIAL_ROTARY_FACTOR,
    mrope_section: tuple[int, int, int] = QSA_MROPE_SECTION,
    rope_theta: float = QSA_ROPE_THETA,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 3D interleaved M-RoPE (cos, sin) of full-dim shape [T, rotary_dim] ([T, 64]) in FP64.

    NeoX half-dim convention: the interleaved (T, H, W) frequencies produce unique half-dim tables
    `cos_half, sin_half` of shape `[T, rotary_dim // 2]` (`[T, 32]`, matching GPU `QsaTailStateLayout`
    and pair-rotation kernels). This function concatenates `[half, half]` into full-dim `[T, 64]`
    (`cos[:, :32] == cos[:, 32:]`) to match HuggingFace `Qwen4ExpTextRotaryEmbedding`.
    """
    rotary_dim = int(head_dim * partial_rotary_factor)
    half_dim = rotary_dim // 2
    if rotary_dim <= 0 or (rotary_dim % 2) != 0 or rotary_dim > head_dim:
        raise GoldenError(f"invalid rotary_dim={rotary_dim} for head_dim={head_dim}")
    if len(mrope_section) != MROPE_GRID_DIMS or sum(mrope_section) != half_dim:
        raise GoldenError(f"mrope_section {mrope_section} must have 3 entries summing to {half_dim}")
    if not math.isfinite(rope_theta) or rope_theta <= 0.0:
        raise GoldenError(f"rope_theta must be positive finite, got {rope_theta!r}")

    pos_3d = _normalize_position_ids_3d(position_ids)
    exponents = np.arange(0, rotary_dim, 2, dtype=np.float64) / float(rotary_dim)
    inv_freq = 1.0 / np.power(float(rope_theta), exponents)

    freqs = pos_3d[:, :, None].astype(np.float64) * inv_freq[None, None, :]
    cos_raw = np.cos(freqs)
    sin_raw = np.sin(freqs)

    cos_thw = cos_raw[0].copy()
    sin_thw = sin_raw[0].copy()
    for dim_idx, offset in ((1, 1), (2, 2)):
        length = mrope_section[dim_idx] * MROPE_GRID_DIMS
        idx = slice(offset, length, MROPE_GRID_DIMS)
        cos_thw[:, idx] = cos_raw[dim_idx, :, idx]
        sin_thw[:, idx] = sin_raw[dim_idx, :, idx]

    cos_full = np.ascontiguousarray(np.concatenate([cos_thw, cos_thw], axis=-1), dtype=np.float64)
    sin_full = np.ascontiguousarray(np.concatenate([sin_thw, sin_thw], axis=-1), dtype=np.float64)
    return cos_full, sin_full


def _rotate_half_f64(x: np.ndarray) -> np.ndarray:
    half = x.shape[-1] // 2
    return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def apply_mrope_f64(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Apply NeoX partial M-RoPE on [..., :rotary_dim] using full-dim [T, rotary_dim] ([T, 64]) cos/sin.

    Accepts full-dim `[T, 64]` where `[..., :32] == [..., 32:]` (matching `compute_mrope_cos_sin_f64`);
    elements `[..., rotary_dim:]` remain unrotated.
    """
    x_f64 = _to_f64_finite(x, "x")
    cos_f64 = _to_f64_finite(cos, "cos")
    sin_f64 = _to_f64_finite(sin, "sin")
    if cos_f64.shape != sin_f64.shape or cos_f64.ndim != MATRIX_NDIM:
        raise GoldenError(f"cos {cos_f64.shape} and sin {sin_f64.shape} must be matching 2D [T, R] arrays")
    seq_len, rotary_dim = cos_f64.shape
    if x_f64.ndim not in (MATRIX_NDIM, HEAD_TENSOR_NDIM) or x_f64.shape[0] != seq_len:
        raise GoldenError(f"x shape {x_f64.shape} incompatible with cos shape {cos_f64.shape}")
    if rotary_dim == 0 or (rotary_dim % 2) != 0 or rotary_dim > x_f64.shape[-1]:
        raise GoldenError(f"rotary_dim {rotary_dim} incompatible with head_dim {x_f64.shape[-1]}")

    cos_b = cos_f64[:, None, :] if x_f64.ndim == HEAD_TENSOR_NDIM else cos_f64
    sin_b = sin_f64[:, None, :] if x_f64.ndim == HEAD_TENSOR_NDIM else sin_f64
    x_rope = x_f64[..., :rotary_dim]
    x_nope = x_f64[..., rotary_dim:]
    rotated = (x_rope * cos_b) + (_rotate_half_f64(x_rope) * sin_b)
    return np.ascontiguousarray(np.concatenate([rotated, x_nope], axis=-1), dtype=np.float64)


def hadamard_matrix_f64(size: int = QSA_HEAD_DIM) -> np.ndarray:
    """Construct the exact normalized orthogonal symmetric Sylvester Hadamard matrix H_n / sqrt(n)."""
    if size <= 0 or (size & (size - 1)) != 0:
        raise GoldenError(f"Hadamard size must be a positive power of two, got {size}")
    mat = np.array([[1.0]], dtype=np.float64)
    while mat.shape[0] < size:
        top = np.concatenate([mat, mat], axis=1)
        bot = np.concatenate([mat, -mat], axis=1)
        mat = np.concatenate([top, bot], axis=0)
    return np.ascontiguousarray(mat / math.sqrt(float(size)), dtype=np.float64)


def fwht_f64(x: np.ndarray) -> np.ndarray:
    """Apply exact normalized Fast Walsh-Hadamard Transform (H_D / sqrt(D)) along the last axis."""
    x_f64 = _to_f64_finite(x, "x")
    if x_f64.ndim == 0:
        raise GoldenError("fwht_f64 requires at least a 1D array")
    dim = x_f64.shape[-1]
    if dim <= 0 or (dim & (dim - 1)) != 0:
        raise GoldenError(f"fwht_f64 last dimension must be a positive power of two, got {dim}")

    out = x_f64.copy()
    stride = 1
    while stride < dim:
        reshaped = out.reshape(*out.shape[:-1], dim // (2 * stride), 2, stride)
        left = reshaped[..., 0, :].copy()
        right = reshaped[..., 1, :]
        reshaped[..., 0, :] = left + right
        reshaped[..., 1, :] = left - right
        stride *= 2
    return np.ascontiguousarray(out / math.sqrt(float(dim)), dtype=np.float64)


def quantize_kv_int8(x: np.ndarray, *, group_size: int = QSA_INT8_GROUP_SIZE) -> Int8KvQuantized:
    """Quantize KV vectors along the last axis to symmetric INT8 [-127, 127] with FP16 group scales.

    Uses IEEE-754 FP16 scales (`np.float16` / `torch.float16` / CUDA `__half`), round-tripped before
    scaling so codes match the GPU INT8 KV cache (`group_size=32`) bit-for-bit.
    """
    x_f64 = _to_f64_finite(x, "x")
    if x_f64.ndim == 0 or group_size <= 0 or (x_f64.shape[-1] % group_size) != 0:
        raise GoldenError(f"invalid INT8 KV shape {list(x_f64.shape)} for group_size={group_size}")

    num_groups = x_f64.shape[-1] // group_size
    grouped = x_f64.reshape(*x_f64.shape[:-1], num_groups, group_size)
    amax = np.max(np.abs(grouped), axis=-1)
    clamped = np.clip(amax / QSA_INT8_MAX, 0.0, QSA_INT8_FP16_MAX_FINITE)
    scales_f16 = np.where(amax > 0.0, clamped, 0.0).astype(np.float16)
    nonzero = scales_f16 > np.float16(0.0)
    safe_scales = np.where(nonzero, scales_f16.astype(np.float64), 1.0)
    scaled = np.where(nonzero[..., None], grouped / safe_scales[..., None], 0.0)
    q = np.clip(np.rint(scaled), -int(QSA_INT8_MAX), int(QSA_INT8_MAX)).astype(np.int8)
    return Int8KvQuantized(
        codes_i8=np.ascontiguousarray(q.reshape(x_f64.shape)),
        scales_f16=np.ascontiguousarray(scales_f16, dtype=np.float16),
        group_size=group_size,
    )


def dequantize_kv_int8(quantized: Int8KvQuantized) -> np.ndarray:
    """Dequantize symmetric group-quantized INT8 KV payload (with FP16 scales) back to FP64."""
    codes = np.ascontiguousarray(quantized.codes_i8, dtype=np.int8)
    scales_f16 = np.ascontiguousarray(quantized.scales_f16, dtype=np.float16)
    scales = _to_f64_finite(scales_f16, "scales_f16")
    group_size = quantized.group_size
    if group_size <= 0 or (codes.shape[-1] % group_size) != 0:
        raise GoldenError(f"invalid INT8 codes shape {list(codes.shape)} for group_size={group_size}")
    expected_scale_shape = (*codes.shape[:-1], codes.shape[-1] // group_size)
    if scales.shape != expected_scale_shape:
        raise GoldenError(f"scales shape {list(scales.shape)} != expected {list(expected_scale_shape)}")
    grouped = codes.reshape(*expected_scale_shape, group_size).astype(np.float64)
    return np.ascontiguousarray((grouped * scales[..., None]).reshape(codes.shape), dtype=np.float64)


def quantize_kv_nvfp4_fwht256(x: np.ndarray) -> Nvfp4FwhtKvQuantized:
    """Rotate KV vectors via FWHT-256 and quantize to block-16 NVFP4 (E2M1 + UE4M3 <= 0x7E + global scale)."""
    x_f64 = _to_f64_finite(x, "x")
    if x_f64.ndim == 0 or x_f64.shape[-1] != QSA_HEAD_DIM:
        raise GoldenError(f"NVFP4+FWHT256 KV requires last dim == {QSA_HEAD_DIM}, got {list(x_f64.shape)}")

    x_rot_f32 = fwht_f64(x_f64).astype(np.float32)
    leading = x_rot_f32.shape[:-1]
    num_groups = QSA_HEAD_DIM // NVFP4_GROUP_SIZE

    vec_amax = np.max(np.abs(x_rot_f32), axis=-1, keepdims=True)
    denom = np.float32(E4M3_MAX_FINITE * E2M1_MAX_FINITE)
    global_scales = np.where(vec_amax > np.float32(0.0), vec_amax / denom, np.float32(1.0)).astype(np.float32)

    grouped = x_rot_f32.reshape(*leading, num_groups, NVFP4_GROUP_SIZE)
    group_amax = np.max(np.abs(grouped), axis=-1)
    nonzero = group_amax > np.float32(0.0)

    raw_scale = group_amax / (np.float32(E2M1_MAX_FINITE) * global_scales)
    clamped = np.clip(raw_scale, np.float32(UE4M3_MIN_POS), np.float32(E4M3_MAX_FINITE))
    scales_u8 = np.where(nonzero, f32_to_e4m3_rn_satfinite(clamped), np.uint8(0)).astype(np.uint8)

    block_scale_f32 = _UE4M3_LUT_F32[scales_u8]
    safe_block = np.where(nonzero, block_scale_f32, np.float32(1.0))
    scaled = grouped / (safe_block[..., None] * global_scales[..., None])
    nibbles = np.where(nonzero[..., None], f32_to_e2m1_rn_satfinite(scaled), np.uint8(0)).reshape(
        *leading, QSA_HEAD_DIM
    )
    codes_u8 = np.ascontiguousarray(nibbles[..., 0::2] | (nibbles[..., 1::2] << np.uint8(4)), dtype=np.uint8)
    return Nvfp4FwhtKvQuantized(
        codes_u8=codes_u8,
        scales_u8=np.ascontiguousarray(scales_u8),
        global_scales_f32=np.ascontiguousarray(global_scales),
    )


def dequantize_kv_nvfp4_fwht256(
    quantized: Nvfp4FwhtKvQuantized,
    *,
    inverse_fwht: bool = False,
) -> np.ndarray:
    """Dequantize NVFP4+FWHT256 KV payload in Hadamard domain (or spatial domain when inverse_fwht=True)."""
    codes = np.ascontiguousarray(quantized.codes_u8, dtype=np.uint8)
    scales = np.ascontiguousarray(quantized.scales_u8, dtype=np.uint8)
    global_scales = _to_f64_finite(quantized.global_scales_f32, "global_scales_f32")

    if codes.shape[-1] != QSA_HEAD_DIM // 2:
        raise GoldenError(f"NVFP4 codes last dim must be {QSA_HEAD_DIM // 2}, got {codes.shape[-1]}")
    leading = codes.shape[:-1]
    num_groups = QSA_HEAD_DIM // NVFP4_GROUP_SIZE
    if scales.shape != (*leading, num_groups):
        raise GoldenError(f"scales_u8 shape {list(scales.shape)} != expected {[*leading, num_groups]}")
    if global_scales.shape != (*leading, 1) or bool((global_scales <= 0.0).any()):
        raise GoldenError("global_scales_f32 must be positive with shape [..., 1]")
    if bool((scales > np.uint8(UE4M3_MAX_CODE)).any()):
        raise GoldenError(f"illegal UE4M3 scale byte 0x{int(np.max(scales)):02X} > 0x7E")

    nibbles = np.empty((*leading, QSA_HEAD_DIM), dtype=np.uint8)
    nibbles[..., 0::2] = codes & np.uint8(0x0F)
    nibbles[..., 1::2] = (codes >> np.uint8(4)) & np.uint8(0x0F)

    vals = _E2M1_LUT_F64[nibbles].reshape(*leading, num_groups, NVFP4_GROUP_SIZE)
    block_scales = _UE4M3_LUT_F64[scales]
    hadamard_out = np.ascontiguousarray(
        (vals * block_scales[..., None] * global_scales[..., None]).reshape(*leading, QSA_HEAD_DIM),
        dtype=np.float64,
    )
    return fwht_f64(hadamard_out) if inverse_fwht else hadamard_out


def _select_qsa_topk_and_tail(
    scores_f64: np.ndarray,
    *,
    past_len: int,
    config: QsaConfig,
) -> np.ndarray:
    """Select deterministic topk complete blocks (tie-break: lowest index) + 0..(R-1) incomplete tail."""
    seq_len, total_groups = scores_f64.shape
    group_size = config.indexer_compress_ratio
    group_budget = config.group_budget
    budget = config.indexer_budget
    tail_slots = group_size - 1
    out = np.full((seq_len, budget + tail_slots), -1, dtype=np.int32)

    for q_idx in range(seq_len):
        q_count = past_len + q_idx + 1
        complete_groups = q_count // group_size
        k_take = min(group_budget, complete_groups, total_groups)
        if k_take > 0:
            row_scores = scores_f64[q_idx, :complete_groups]
            order = np.argsort(-row_scores, kind="stable")[:k_take]
            for slot_idx, grp_id in enumerate(order):
                if math.isfinite(float(row_scores[int(grp_id)])):
                    base = int(grp_id) * group_size
                    out[q_idx, slot_idx * group_size : (slot_idx + 1) * group_size] = np.arange(
                        base, base + group_size, dtype=np.int32
                    )

        tail_base = complete_groups * group_size
        for offset in range(tail_slots):
            cand = tail_base + offset
            if cand < q_count:
                out[q_idx, budget + offset] = np.int32(cand)
    return out


def _compute_compressed_k_and_tail(
    k_raw: np.ndarray,
    cos_sin: tuple[np.ndarray, np.ndarray],
    cur_state: QsaIndexerState,
    weights: QsaIndexerWeights,
    config: QsaConfig,
) -> tuple[np.ndarray, QsaIndexerState]:
    cos_f64, sin_f64 = cos_sin
    group_size = config.indexer_compress_ratio
    win_k = np.concatenate([cur_state.tail_k_f64, k_raw], axis=0)
    win_cos = np.concatenate([cur_state.tail_cos_f64, cos_f64], axis=0)
    win_sin = np.concatenate([cur_state.tail_sin_f64, sin_f64], axis=0)

    num_new_groups = win_k.shape[0] // group_size
    consumed = num_new_groups * group_size
    if num_new_groups > 0:
        grouped_k = win_k[:consumed].reshape(num_new_groups, group_size, config.indexer_head_dim)
        # FP32 accumulation mean-pool -> (1+w) k_layernorm -> group-start M-RoPE.
        mean_k = np.mean(grouped_k.astype(np.float32), axis=1, dtype=np.float32).astype(np.float64)
        k_normed = rmsnorm_one_plus_w(mean_k, weights.k_norm_w, eps=config.rms_norm_eps)
        new_compressed_k = apply_mrope_f64(k_normed, win_cos[:consumed:group_size], win_sin[:consumed:group_size])
        all_compressed_k = np.ascontiguousarray(
            np.concatenate([cur_state.compressed_k_f64, new_compressed_k], axis=0), dtype=np.float64
        )
    else:
        new_compressed_k = np.zeros((0, config.indexer_head_dim), dtype=np.float64)
        all_compressed_k = cur_state.compressed_k_f64.copy()

    next_state = QsaIndexerState(
        compressed_k_f64=all_compressed_k,
        tail_k_f64=np.ascontiguousarray(win_k[consumed:], dtype=np.float64),
        tail_cos_f64=np.ascontiguousarray(win_cos[consumed:], dtype=np.float64),
        tail_sin_f64=np.ascontiguousarray(win_sin[consumed:], dtype=np.float64),
        past_len=cur_state.past_len + k_raw.shape[0],
        group_size=group_size,
    )
    return new_compressed_k, next_state


def _score_indexer_blocks(
    q_prepped: np.ndarray,
    all_compressed_k: np.ndarray,
    past_len: int,
    config: QsaConfig,
) -> np.ndarray:
    seq_len = q_prepped.shape[0]
    if all_compressed_k.shape[0] == 0:
        return np.zeros((seq_len, 0), dtype=np.float64)
    # Strict FP32 dot product + ReLU BEFORE summing across indexer heads.
    dots_f32 = np.matmul(q_prepped.astype(np.float32), all_compressed_k.astype(np.float32).T)
    relu_sum_f32 = np.sum(np.maximum(dots_f32, np.float32(0.0)), axis=1, dtype=np.float32)
    scores_f64 = relu_sum_f32.astype(np.float64) * config.indexer_scale
    for q_idx in range(seq_len):
        complete_groups = (past_len + q_idx + 1) // config.indexer_compress_ratio
        scores_f64[q_idx, complete_groups:] = -np.inf
    return np.ascontiguousarray(scores_f64, dtype=np.float64)


def qsa_indexer_step_ref(  # noqa: PLR0913
    hidden_states: np.ndarray,
    cos: np.ndarray,
    sin: np.ndarray,
    weights: QsaIndexerWeights,
    *,
    config: QsaConfig = DEFAULT_QSA_CONFIG,
    state: QsaIndexerState | None = None,
) -> QsaIndexerStepResult:
    """Run one causal step of the FP32-accumulation QSA Indexer with group-4 compression and 0..3 tail."""
    _validate_qsa_config(config)
    h_f64 = _to_f64_finite(hidden_states, "hidden_states")
    cos_f64 = _to_f64_finite(cos, "cos")
    sin_f64 = _to_f64_finite(sin, "sin")
    if h_f64.ndim != MATRIX_NDIM or h_f64.shape[0] == 0 or h_f64.shape[1] != config.hidden_size:
        raise GoldenError(f"hidden_states must have shape [T, {config.hidden_size}], got {list(h_f64.shape)}")
    seq_len = h_f64.shape[0]
    if cos_f64.shape != (seq_len, config.rotary_dim) or sin_f64.shape != (seq_len, config.rotary_dim):
        raise GoldenError(f"cos/sin must have shape [{seq_len}, {config.rotary_dim}]")

    cur_state = (
        QsaIndexerState.empty(config.indexer_head_dim, config.rotary_dim, config.indexer_compress_ratio)
        if state is None
        else state
    )
    if cur_state.tail_k_f64.shape[0] != (cur_state.past_len % config.indexer_compress_ratio):
        raise GoldenError("indexer state tail length does not match past_len % compress_ratio")

    qk_w = _to_f64_finite(weights.index_qk_proj_w, "index_qk_proj_w")
    q_dim = config.indexer_n_heads * config.indexer_head_dim
    k_dim = config.indexer_head_dim
    if qk_w.shape != (q_dim + k_dim, config.hidden_size):
        raise GoldenError(
            f"index_qk_proj_w shape {list(qk_w.shape)} != expected [{q_dim + k_dim}, {config.hidden_size}]"
        )

    qk = h_f64 @ qk_w.T
    q_raw = qk[:, :q_dim].reshape(seq_len, config.indexer_n_heads, config.indexer_head_dim)
    k_raw = qk[:, q_dim:]

    q_prepped = apply_mrope_f64(rmsnorm_one_plus_w(q_raw, weights.q_norm_w, eps=config.rms_norm_eps), cos_f64, sin_f64)
    new_compressed_k, next_state = _compute_compressed_k_and_tail(k_raw, (cos_f64, sin_f64), cur_state, weights, config)
    scores_f64 = _score_indexer_blocks(q_prepped, next_state.compressed_k_f64, cur_state.past_len, config)
    topk_indices = _select_qsa_topk_and_tail(scores_f64, past_len=cur_state.past_len, config=config)
    return QsaIndexerStepResult(
        topk_indices_i32=topk_indices,
        scores_f64=scores_f64,
        q_prepped_f64=q_prepped,
        new_compressed_k_f64=new_compressed_k,
        next_state=next_state,
    )


def qsa_indexer_rollback(  # noqa: PLR0913
    state_before: QsaIndexerState,
    verify_hidden_states: np.ndarray,
    verify_cos: np.ndarray,
    verify_sin: np.ndarray,
    weights: QsaIndexerWeights,
    *,
    accept_len: int,
    config: QsaConfig = DEFAULT_QSA_CONFIG,
) -> QsaIndexerState:
    """Transactionally commit only the first accept_len tokens (0..NT) into state_before."""
    nt = verify_hidden_states.shape[0]
    if accept_len < 0 or accept_len > nt:
        raise GoldenError(f"accept_len ({accept_len}) must lie in [0, {nt}]")
    if accept_len == 0:
        return state_before
    step = qsa_indexer_step_ref(
        verify_hidden_states[:accept_len],
        verify_cos[:accept_len],
        verify_sin[:accept_len],
        weights,
        config=config,
        state=state_before,
    )
    return step.next_state


def _softmax_1d_f64(logits: np.ndarray) -> np.ndarray:
    shifted = logits - float(np.max(logits))
    exp_v = np.exp(shifted)
    return np.asarray(exp_v / float(np.sum(exp_v)), dtype=np.float64)


def _prepare_sparse_qkv(
    q_f64: np.ndarray,
    k_f64: np.ndarray,
    v_f64: np.ndarray,
    kv_mode: KvQuantMode,
    int8_group_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    if kv_mode == "exact":
        return q_f64, k_f64, v_f64, False
    if kv_mode == "int8":
        k_eff = dequantize_kv_int8(quantize_kv_int8(k_f64, group_size=int8_group_size))
        v_eff = dequantize_kv_int8(quantize_kv_int8(v_f64, group_size=int8_group_size))
        return q_f64, k_eff, v_eff, False
    if kv_mode == "nvfp4_fwht256":
        # Rotate Q into Hadamard domain; attend over rotated K/V; 1 inverse FWHT on final O per head.
        k_eff = dequantize_kv_nvfp4_fwht256(quantize_kv_nvfp4_fwht256(k_f64), inverse_fwht=False)
        v_eff = dequantize_kv_nvfp4_fwht256(quantize_kv_nvfp4_fwht256(v_f64), inverse_fwht=False)
        return fwht_f64(q_f64), k_eff, v_eff, True
    raise GoldenError(f"unsupported kv_mode: {kv_mode!r}")


def _validate_sparse_attn_shapes(
    q_f64: np.ndarray,
    k_f64: np.ndarray,
    v_f64: np.ndarray,
    gate_f64: np.ndarray,
    indices: np.ndarray,
) -> None:
    if q_f64.ndim != HEAD_TENSOR_NDIM or k_f64.ndim != HEAD_TENSOR_NDIM or v_f64.ndim != HEAD_TENSOR_NDIM:
        raise GoldenError("q, k_cache, v_cache must be 3D [T, H, D] arrays")
    q_len, num_heads, head_dim = q_f64.shape
    _, num_kv_heads, kv_dim = k_f64.shape
    if v_f64.shape != k_f64.shape or kv_dim != head_dim or (num_heads % num_kv_heads) != 0:
        raise GoldenError("incompatible Q/K/V shapes for GQA")
    if gate_f64.shape != q_f64.shape:
        raise GoldenError(f"gate shape {list(gate_f64.shape)} != q shape {list(q_f64.shape)}")
    if indices.ndim != MATRIX_NDIM or indices.shape[0] != q_len:
        raise GoldenError(f"topk_indices_i32 must have shape [{q_len}, K_sel], got {list(indices.shape)}")


def qsa_sparse_attention_core_ref(  # noqa: PLR0913
    q: np.ndarray,
    k_cache: np.ndarray,
    v_cache: np.ndarray,
    gate: np.ndarray,
    topk_indices_i32: np.ndarray,
    *,
    kv_mode: KvQuantMode = "exact",
    int8_group_size: int = QSA_INT8_GROUP_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute sparse GQA over selected topk_indices (-1 padded) and apply o * sigmoid(gate)."""
    q_f64 = _to_f64_finite(q, "q")
    k_f64 = _to_f64_finite(k_cache, "k_cache")
    v_f64 = _to_f64_finite(v_cache, "v_cache")
    gate_f64 = _to_f64_finite(gate, "gate")
    indices = np.ascontiguousarray(topk_indices_i32, dtype=np.int32)
    _validate_sparse_attn_shapes(q_f64, k_f64, v_f64, gate_f64, indices)

    q_len, num_heads, head_dim = q_f64.shape
    kv_len, num_kv_heads, _ = k_f64.shape
    q_eff, k_eff, v_eff, apply_inv_fwht_on_o = _prepare_sparse_qkv(q_f64, k_f64, v_f64, kv_mode, int8_group_size)

    kv_groups = num_heads // num_kv_heads
    scale = 1.0 / math.sqrt(float(head_dim))
    o_pre_gate = np.zeros((q_len, num_heads, head_dim), dtype=np.float64)

    for q_idx in range(q_len):
        sel = indices[q_idx, indices[q_idx] >= 0]
        if sel.size == 0:
            continue
        if int(np.max(sel)) >= kv_len:
            raise GoldenError(f"topk index {int(np.max(sel))} out of bounds for kv_len={kv_len}")
        for h_idx in range(num_heads):
            kv_h = h_idx // kv_groups
            logits = (k_eff[sel, kv_h] @ q_eff[q_idx, h_idx]) * scale
            o_vec = _softmax_1d_f64(logits) @ v_eff[sel, kv_h]
            o_pre_gate[q_idx, h_idx] = fwht_f64(o_vec) if apply_inv_fwht_on_o else o_vec

    o_gated = np.ascontiguousarray(o_pre_gate * _sigmoid_f64(gate_f64), dtype=np.float64)
    return np.ascontiguousarray(o_pre_gate, dtype=np.float64), o_gated


def qsa_attention_step_ref(  # noqa: PLR0913
    hidden_states: np.ndarray,
    position_ids: np.ndarray,
    weights: QsaAttentionWeights,
    *,
    config: QsaConfig = DEFAULT_QSA_CONFIG,
    kv_state: QsaKvState | None = None,
    kv_mode: KvQuantMode = "exact",
    int8_group_size: int = QSA_INT8_GROUP_SIZE,
) -> QsaAttentionStepResult:
    """Run an end-to-end QSA attention step (M-RoPE, Q/K norm, Indexer, sparse GQA, o*sigmoid(gate), o_proj)."""
    _validate_qsa_config(config)
    h_f64 = _to_f64_finite(hidden_states, "hidden_states")
    seq_len = h_f64.shape[0]
    cur_kv = QsaKvState.empty(config) if kv_state is None else kv_state

    cos, sin = compute_mrope_cos_sin_f64(
        position_ids,
        head_dim=config.head_dim,
        partial_rotary_factor=config.partial_rotary_factor,
        mrope_section=config.mrope_section,
        rope_theta=config.rope_theta,
    )

    qg_flat = h_f64 @ _to_f64_finite(weights.q_proj_w, "q_proj_w").T
    qg = qg_flat.reshape(seq_len, config.num_attention_heads, 2 * config.head_dim)
    q_raw = qg[:, :, : config.head_dim]
    gate = qg[:, :, config.head_dim :]

    k_raw = (h_f64 @ _to_f64_finite(weights.k_proj_w, "k_proj_w").T).reshape(
        seq_len, config.num_kv_heads, config.head_dim
    )
    v_new = (h_f64 @ _to_f64_finite(weights.v_proj_w, "v_proj_w").T).reshape(
        seq_len, config.num_kv_heads, config.head_dim
    )

    q_normed = rmsnorm_one_plus_w(q_raw, weights.q_norm_w, eps=config.rms_norm_eps)
    k_normed = rmsnorm_one_plus_w(k_raw, weights.k_norm_w, eps=config.rms_norm_eps)
    q_prepped = apply_mrope_f64(q_normed, cos, sin)
    k_prepped = apply_mrope_f64(k_normed, cos, sin)

    k_all = np.ascontiguousarray(np.concatenate([cur_kv.k_f64, k_prepped], axis=0), dtype=np.float64)
    v_all = np.ascontiguousarray(np.concatenate([cur_kv.v_f64, v_new], axis=0), dtype=np.float64)

    idx_res = qsa_indexer_step_ref(
        h_f64,
        cos,
        sin,
        weights.indexer,
        config=config,
        state=cur_kv.indexer_state,
    )
    o_pre_gate, o_gated = qsa_sparse_attention_core_ref(
        q_prepped,
        k_all,
        v_all,
        gate,
        idx_res.topk_indices_i32,
        kv_mode=kv_mode,
        int8_group_size=int8_group_size,
    )
    o_proj_f64 = np.ascontiguousarray(
        o_gated.reshape(seq_len, config.num_attention_heads * config.head_dim)
        @ _to_f64_finite(weights.o_proj_w, "o_proj_w").T,
        dtype=np.float64,
    )
    next_kv = QsaKvState(k_f64=k_all, v_f64=v_all, indexer_state=idx_res.next_state)
    return QsaAttentionStepResult(
        topk_indices_i32=idx_res.topk_indices_i32,
        indexer_scores_f64=idx_res.scores_f64,
        q_prepped_f64=q_prepped,
        k_prepped_f64=k_prepped,
        o_pre_gate_f64=o_pre_gate,
        o_gated_f64=o_gated,
        o_proj_f64=o_proj_f64,
        next_kv_state=next_kv,
    )


def qsa_kv_rollback(  # noqa: PLR0913
    state_before: QsaKvState,
    verify_hidden_states: np.ndarray,
    verify_position_ids: np.ndarray,
    weights: QsaAttentionWeights,
    *,
    accept_len: int,
    config: QsaConfig = DEFAULT_QSA_CONFIG,
) -> QsaKvState:
    """Transactionally commit only accept_len tokens (0..NT) into state_before, rolling back KV & Indexer."""
    nt = verify_hidden_states.shape[0]
    if accept_len < 0 or accept_len > nt:
        raise GoldenError(f"accept_len ({accept_len}) must lie in [0, {nt}]")
    if accept_len == 0:
        return state_before
    pos_3d = _normalize_position_ids_3d(verify_position_ids)
    step = qsa_attention_step_ref(
        verify_hidden_states[:accept_len],
        pos_3d[:, :accept_len],
        weights,
        config=config,
        kv_state=state_before,
        kv_mode="exact",
    )
    return step.next_kv_state


def _sample_qsa_weights(rng: np.random.Generator, config: QsaConfig) -> QsaAttentionWeights:
    h = config.hidden_size
    q_dim = config.num_attention_heads * config.head_dim
    kv_dim = config.num_kv_heads * config.head_dim
    idx_dim = (config.indexer_n_heads + config.indexer_kv_heads) * config.indexer_head_dim
    scale = 1.0 / math.sqrt(float(h))
    return QsaAttentionWeights(
        q_proj_w=_to_bf16(rng.normal(0.0, scale, size=(2 * q_dim, h))),
        k_proj_w=_to_bf16(rng.normal(0.0, scale, size=(kv_dim, h))),
        v_proj_w=_to_bf16(rng.normal(0.0, scale, size=(kv_dim, h))),
        o_proj_w=_to_bf16(rng.normal(0.0, 1.0 / math.sqrt(float(q_dim)), size=(h, q_dim))),
        q_norm_w=_to_bf16(rng.uniform(-0.3, 0.4, size=(config.head_dim,))),
        k_norm_w=_to_bf16(rng.uniform(-0.3, 0.4, size=(config.head_dim,))),
        indexer=QsaIndexerWeights(
            index_qk_proj_w=_to_bf16(rng.normal(0.0, scale, size=(idx_dim, h))),
            q_norm_w=_to_bf16(rng.uniform(-0.3, 0.4, size=(config.indexer_head_dim,))),
            k_norm_w=_to_bf16(rng.uniform(-0.3, 0.4, size=(config.indexer_head_dim,))),
        ),
    )


def _build_mrope_and_fwht_fixtures(rng: np.random.Generator) -> dict[str, np.ndarray]:
    # 3D multimodal (T, H, W) positions mixing text and vision grid coordinates.
    pos_3d = np.array(
        [
            [0, 1, 2, 2, 2, 2, 5, 6, 7, 8, 9, 10],
            [0, 1, 2, 2, 3, 3, 5, 6, 7, 8, 9, 10],
            [0, 1, 2, 3, 2, 3, 5, 6, 7, 8, 9, 10],
        ],
        dtype=np.int32,
    )
    cos, sin = compute_mrope_cos_sin_f64(pos_3d)
    x_q = _to_bf16(rng.normal(0.0, 1.0, size=(pos_3d.shape[1], QSA_NUM_ATTENTION_HEADS, QSA_HEAD_DIM)))
    x_rot = apply_mrope_f64(x_q, cos, sin)

    fwht_in = _to_bf16(rng.normal(0.0, 1.5, size=(8, QSA_HEAD_DIM)))
    fwht_out = fwht_f64(fwht_in)
    kv_sample = _to_bf16(rng.normal(0.0, 1.2, size=(12, QSA_NUM_KV_HEADS, QSA_HEAD_DIM)))
    int8_q = quantize_kv_int8(kv_sample, group_size=QSA_INT8_GROUP_SIZE)
    nvfp4_q = quantize_kv_nvfp4_fwht256(kv_sample)

    # Export both full-dim [T, 64] (HF layout: [half, half]) and unique NeoX half-dim [T, 32]
    # (GPU pair-rotation and QsaTailStateLayout convention) so GPU tests match unambiguously.
    half_rotary = QSA_ROTARY_DIM // 2
    return {
        "mrope_3d.position_ids_i32": pos_3d,
        "mrope_3d.cos_f32": np.ascontiguousarray(cos, dtype=np.float32),
        "mrope_3d.sin_f32": np.ascontiguousarray(sin, dtype=np.float32),
        "mrope_3d.cos_half_f32": np.ascontiguousarray(cos[:, :half_rotary], dtype=np.float32),
        "mrope_3d.sin_half_f32": np.ascontiguousarray(sin[:, :half_rotary], dtype=np.float32),
        "mrope_3d.x_bf16": x_q,
        "mrope_3d.x_rotated_f32": np.ascontiguousarray(x_rot, dtype=np.float32),
        "fwht256.in_bf16": fwht_in,
        "fwht256.out_f32": np.ascontiguousarray(fwht_out, dtype=np.float32),
        "kv_quant.sample_bf16": kv_sample,
        "kv_quant.int8_codes_u8": int8_q.codes_u8,
        "kv_quant.int8_scales_f16": int8_q.scales_f16,
        "kv_quant.int8_dequant_f32": np.ascontiguousarray(dequantize_kv_int8(int8_q), dtype=np.float32),
        "kv_quant.nvfp4_codes_u8": nvfp4_q.codes_u8,
        "kv_quant.nvfp4_scales_u8": nvfp4_q.scales_u8,
        "kv_quant.nvfp4_global_scales_f32": nvfp4_q.global_scales_f32,
        "kv_quant.nvfp4_dequant_hadamard_f32": np.ascontiguousarray(
            dequantize_kv_nvfp4_fwht256(nvfp4_q, inverse_fwht=False), dtype=np.float32
        ),
        "kv_quant.nvfp4_dequant_spatial_f32": np.ascontiguousarray(
            dequantize_kv_nvfp4_fwht256(nvfp4_q, inverse_fwht=True), dtype=np.float32
        ),
    }


def _build_qsa_verify_rollback_fixture(rng: np.random.Generator) -> dict[str, np.ndarray]:
    # Compact hidden_size with real 16Q/2KV hd=256 and 4Q/1K hd=128 indexer (budget=16 -> topk_4 + 3 tail = 19).
    cfg = QsaConfig(hidden_size=256, indexer_budget=16)
    weights = _sample_qsa_weights(rng, cfg)
    prefill_len = 21  # 5 complete groups + 1 tail token
    verify_nt = 8  # positions 21..28, crossing group boundaries at 23->24 and 27->28
    accept_len = 5  # commit positions 21..25 (6 complete groups + 2 tail), rollback 26..28
    next_nt = 3  # positions 26..28 with new tokens

    total_h = _to_bf16(rng.normal(0.0, 0.9, size=(prefill_len + verify_nt + next_nt, cfg.hidden_size)))
    h_prefill = total_h[:prefill_len]
    h_verify = total_h[prefill_len : prefill_len + verify_nt]
    h_next = total_h[prefill_len + verify_nt :]

    pos_prefill = np.arange(prefill_len, dtype=np.int32)
    pos_verify = np.arange(prefill_len, prefill_len + verify_nt, dtype=np.int32)
    pos_next = np.arange(prefill_len + accept_len, prefill_len + accept_len + next_nt, dtype=np.int32)

    prefill_exact = qsa_attention_step_ref(h_prefill, pos_prefill, weights, config=cfg, kv_mode="exact")
    verify_exact = qsa_attention_step_ref(
        h_verify, pos_verify, weights, config=cfg, kv_state=prefill_exact.next_kv_state, kv_mode="exact"
    )
    verify_int8 = qsa_attention_step_ref(
        h_verify, pos_verify, weights, config=cfg, kv_state=prefill_exact.next_kv_state, kv_mode="int8"
    )
    verify_nvfp4 = qsa_attention_step_ref(
        h_verify, pos_verify, weights, config=cfg, kv_state=prefill_exact.next_kv_state, kv_mode="nvfp4_fwht256"
    )
    rolled_kv = qsa_kv_rollback(
        prefill_exact.next_kv_state, h_verify, pos_verify, weights, accept_len=accept_len, config=cfg
    )
    next_exact = qsa_attention_step_ref(h_next, pos_next, weights, config=cfg, kv_state=rolled_kv, kv_mode="exact")

    prefix = "qsa_verify_rollback"
    return {
        f"{prefix}.h_prefill_bf16": h_prefill,
        f"{prefix}.h_verify_bf16": h_verify,
        f"{prefix}.h_next_bf16": h_next,
        f"{prefix}.pos_prefill_i32": pos_prefill,
        f"{prefix}.pos_verify_i32": pos_verify,
        f"{prefix}.pos_next_i32": pos_next,
        f"{prefix}.accept_len_i32": np.array([accept_len], dtype=np.int32),
        f"{prefix}.q_proj_w_bf16": weights.q_proj_w,
        f"{prefix}.k_proj_w_bf16": weights.k_proj_w,
        f"{prefix}.v_proj_w_bf16": weights.v_proj_w,
        f"{prefix}.o_proj_w_bf16": weights.o_proj_w,
        f"{prefix}.q_norm_w_bf16": weights.q_norm_w,
        f"{prefix}.k_norm_w_bf16": weights.k_norm_w,
        f"{prefix}.idx_qk_proj_w_bf16": weights.indexer.index_qk_proj_w,
        f"{prefix}.idx_q_norm_w_bf16": weights.indexer.q_norm_w,
        f"{prefix}.idx_k_norm_w_bf16": weights.indexer.k_norm_w,
        f"{prefix}.prefill_topk_i32": prefill_exact.topk_indices_i32,
        f"{prefix}.prefill_o_gated_f32": np.ascontiguousarray(prefill_exact.o_gated_f64, dtype=np.float32),
        f"{prefix}.prefill_o_proj_f32": np.ascontiguousarray(prefill_exact.o_proj_f64, dtype=np.float32),
        f"{prefix}.verify_topk_i32": verify_exact.topk_indices_i32,
        f"{prefix}.verify_o_pre_gate_f32": np.ascontiguousarray(verify_exact.o_pre_gate_f64, dtype=np.float32),
        f"{prefix}.verify_o_gated_exact_f32": np.ascontiguousarray(verify_exact.o_gated_f64, dtype=np.float32),
        f"{prefix}.verify_o_gated_int8_f32": np.ascontiguousarray(verify_int8.o_gated_f64, dtype=np.float32),
        f"{prefix}.verify_o_gated_nvfp4_f32": np.ascontiguousarray(verify_nvfp4.o_gated_f64, dtype=np.float32),
        f"{prefix}.verify_o_proj_exact_f32": np.ascontiguousarray(verify_exact.o_proj_f64, dtype=np.float32),
        f"{prefix}.rolled_compressed_k_f32": np.ascontiguousarray(
            rolled_kv.indexer_state.compressed_k_f64, dtype=np.float32
        ),
        f"{prefix}.rolled_tail_k_f32": np.ascontiguousarray(rolled_kv.indexer_state.tail_k_f64, dtype=np.float32),
        f"{prefix}.next_topk_i32": next_exact.topk_indices_i32,
        f"{prefix}.next_o_gated_exact_f32": np.ascontiguousarray(next_exact.o_gated_f64, dtype=np.float32),
        f"{prefix}.next_o_proj_exact_f32": np.ascontiguousarray(next_exact.o_proj_f64, dtype=np.float32),
    }


def generate_qsa_ref_package(
    output_dir: Path,
    *,
    seed: int = DEFAULT_QSA_SEED,
    repo_id: str = DEFAULT_QSA_REPO_ID,
    revision: str = DEFAULT_QSA_REVISION,
) -> dict[str, Any]:
    """Generate a verified GoldenPackage containing clean-room Phase 21 QSA oracles."""
    rng = np.random.default_rng(seed)
    tensors: dict[str, np.ndarray] = {}
    tensors.update(_build_mrope_and_fwht_fixtures(rng))
    tensors.update(_build_qsa_verify_rollback_fixture(rng))
    return write_package(output_dir, tensors, repo_id=repo_id, revision=revision)
