"""Clean-room pure-NumPy PLE (SplitMix64 n-gram, IQ4_NL_ROW, signed-sqrt gate, dilated Conv1d) oracles."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import ml_dtypes
import numpy as np

from warp_golden.hc_oracle import grouped_rmsnorm_one_plus_w_f64
from warp_golden.package import GoldenError, write_package

DEFAULT_PLE_REPO_ID = "warp/ple-oracle"
DEFAULT_PLE_REVISION = "v1.0-s1"
DEFAULT_PLE_SEED = 20260423

PLE_LAYER_IDS: tuple[int, ...] = (2,)
PLE_HIDDEN_SIZE = 2048
PLE_HC_COUNT = 4
PLE_EMBED_DIM = 2048
PLE_CONV_KERNEL_SIZE = 4
PLE_NGRAM_SIZE = 3
PLE_CONTEXT_LEN = PLE_NGRAM_SIZE - 1
PLE_CONV_DILATION = PLE_NGRAM_SIZE
PLE_SHORT_CONV_STATE_LEN = (PLE_CONV_KERNEL_SIZE - 1) * PLE_CONV_DILATION
PLE_HEADS_PER_NGRAM = 8
PLE_NGRAM_HEADS = (PLE_NGRAM_SIZE - 1) * PLE_HEADS_PER_NGRAM
PLE_HEAD_DIM_PER_NGRAM = PLE_EMBED_DIM // PLE_NGRAM_HEADS
PLE_UNIGRAM_VOCAB_SIZE = 248320
PLE_NGRAM_VOCAB_SIZE_BASE = 10_000_000
PLE_VOCAB_DIVISOR = 512
PLE_HASH_SEED = 1234
PLE_EOS_TOKEN_ID = 248044
PLE_EXPECTED_PADDED_VOCAB_SIZE = 160_003_584
PLE_RMS_NORM_EPS = 1e-6
PLE_SIGNED_SQRT_EPS = 1e-6

SPLITMIX_MASK64 = (1 << 64) - 1
SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
SPLITMIX_M1 = 0xBF58476D1CE4E5B9
SPLITMIX_M2 = 0x94D049BB133111EB
SPLITMIX_PRIME_1 = 10007
INT64_MAX = (1 << 63) - 1

KVALUES_IQ4NL: tuple[int, ...] = (
    -127,
    -104,
    -83,
    -65,
    -49,
    -35,
    -22,
    -10,
    1,
    13,
    25,
    38,
    53,
    69,
    89,
    113,
)
_KVALUES_IQ4NL_F64 = np.array(KVALUES_IQ4NL, dtype=np.float64)
_KVALUES_IQ4NL_F32 = np.array(KVALUES_IQ4NL, dtype=np.float32)

# Exact llama.cpp block_iq4_nl layout: 2 B little-endian signed FP16 scale d followed by 16 B split-16 nibbles qs[16].
IQ4_NL_BLOCK_SIZE = 32
IQ4_NL_HALF_BLOCK = IQ4_NL_BLOCK_SIZE // 2
IQ4_NL_SCALE_BYTES = 2
IQ4_NL_NIBBLE_BYTES = 16
IQ4_NL_BLOCK_BYTES = IQ4_NL_SCALE_BYTES + IQ4_NL_NIBBLE_BYTES
IQ4_NL_ROW_DIM = PLE_HEAD_DIM_PER_NGRAM
IQ4_NL_BLOCKS_PER_ROW = IQ4_NL_ROW_DIM // IQ4_NL_BLOCK_SIZE
IQ4_NL_ROW_BYTES = IQ4_NL_BLOCKS_PER_ROW * IQ4_NL_BLOCK_BYTES
FP16_MAX_FINITE = 65504.0
MATRIX_NDIM = 2


@dataclass(frozen=True, slots=True)
class PleConfig:
    """Architecture and hashing configuration for Qwen4-Exp Per-Layer Embedding (PLE)."""

    hidden_size: int = PLE_HIDDEN_SIZE
    hc_count: int = PLE_HC_COUNT
    ple_embed_dim: int = PLE_EMBED_DIM
    ple_conv_kernel_size: int = PLE_CONV_KERNEL_SIZE
    ngram_size: int = PLE_NGRAM_SIZE
    heads_per_ngram: int = PLE_HEADS_PER_NGRAM
    unigram_vocab_size: int = PLE_UNIGRAM_VOCAB_SIZE
    ngram_vocab_size_base: int = PLE_NGRAM_VOCAB_SIZE_BASE
    make_ngram_vocab_size_divisible_by: int = PLE_VOCAB_DIVISOR
    seed: int = PLE_HASH_SEED
    eos_token_id: int = PLE_EOS_TOKEN_ID
    rms_norm_eps: float = PLE_RMS_NORM_EPS
    signed_sqrt_eps: float = PLE_SIGNED_SQRT_EPS

    @property
    def context_len(self) -> int:
        return self.ngram_size - 1

    @property
    def ngram_heads(self) -> int:
        return (self.ngram_size - 1) * self.heads_per_ngram

    @property
    def head_dim_per_ngram(self) -> int:
        return self.ple_embed_dim // self.ngram_heads

    @property
    def conv_dilation(self) -> int:
        return self.ngram_size

    @property
    def short_conv_state_len(self) -> int:
        return (self.ple_conv_kernel_size - 1) * self.conv_dilation


DEFAULT_PLE_CONFIG = PleConfig()


@dataclass(frozen=True, slots=True)
class PleHashParams:
    """Deterministic SplitMix64 multipliers and prime head table layout for one PLE layer."""

    multipliers_i64: np.ndarray
    head_vocab_sizes_i64: np.ndarray
    head_offsets_i64: np.ndarray
    total_vocab_size: int
    padded_vocab_size: int


@dataclass(frozen=True, slots=True)
class PleWeights:
    """Projection, grouped RMSNorm, and dilated Conv1d weights for Qwen4ExpTextPLELayer."""

    key_proj_w: np.ndarray
    value_proj_w: np.ndarray
    norm_key_w: np.ndarray
    norm_query_w: np.ndarray
    norm_conv_w: np.ndarray
    conv_w: np.ndarray


@dataclass(frozen=True, slots=True)
class PleState:
    """Immutable recurrent state for one PLE slot (2-token n-gram history + 9-token dilated conv state)."""

    token_context_i64: np.ndarray
    conv_state_f64: np.ndarray

    @classmethod
    def empty(cls, config: PleConfig = DEFAULT_PLE_CONFIG) -> PleState:
        hc_hidden = config.hc_count * config.hidden_size
        return cls(
            token_context_i64=np.full((config.context_len,), config.eos_token_id, dtype=np.int64),
            conv_state_f64=np.zeros((hc_hidden, config.short_conv_state_len), dtype=np.float64),
        )


@dataclass(frozen=True, slots=True)
class PleLayerStepResult:
    """Intermediate and final outputs of a single PLELayer step."""

    ngram_ids_i64: np.ndarray
    gate_pre_sigmoid_f64: np.ndarray
    gated_value_f64: np.ndarray
    conv_out_f64: np.ndarray
    output_f64: np.ndarray
    output_f32: np.ndarray
    output_bf16: np.ndarray
    next_state: PleState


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


def _silu_f64(x: np.ndarray) -> np.ndarray:
    return np.asarray(x * _sigmoid_f64(x), dtype=np.float64)


def splitmix64(value: int) -> int:
    """Exact unsigned 64-bit SplitMix64 mixing function matching Qwen4ExpTextNGramEmbedding."""
    x = (value + SPLITMIX_GAMMA) & SPLITMIX_MASK64
    x = ((x ^ (x >> 30)) * SPLITMIX_M1) & SPLITMIX_MASK64
    x = ((x ^ (x >> 27)) * SPLITMIX_M2) & SPLITMIX_MASK64
    return (x ^ (x >> 31)) & SPLITMIX_MASK64


def is_prime(value: int) -> bool:
    """Deterministic trial-division primality test matching upstream _is_prime."""
    if value < 2:  # noqa: PLR2004
        return False
    if (value % 2) == 0:
        return value == 2  # noqa: PLR2004
    return all(value % divisor != 0 for divisor in range(3, math.isqrt(value) + 1, 2))


def find_nth_prime_after(start: int, count: int) -> int:
    """Return the count-th prime strictly greater than start."""
    if count <= 0:
        raise GoldenError(f"count must be positive, got {count}")
    prime = start
    for _ in range(count):
        prime += 1
        while not is_prime(prime):
            prime += 1
    return prime


def build_layer_multipliers(
    unigram_vocab_size: int = PLE_UNIGRAM_VOCAB_SIZE,
    ngram_size: int = PLE_NGRAM_SIZE,
    ple_layer_index: int = 0,
    seed: int = PLE_HASH_SEED,
) -> np.ndarray:
    """Compute odd int64 SplitMix64 multipliers matching Qwen4ExpTextNGramEmbedding._build_layer_multipliers."""
    if unigram_vocab_size <= 0 or ngram_size < 2 or ple_layer_index < 0:  # noqa: PLR2004
        raise GoldenError("invalid PLE multiplier parameters")
    multiplier_max = INT64_MAX // unigram_vocab_size
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + SPLITMIX_PRIME_1 * ple_layer_index
    multipliers = [
        2 * (splitmix64((base_seed + SPLITMIX_GAMMA * (index + 1)) & SPLITMIX_MASK64) % half_bound) + 1
        for index in range(ngram_size)
    ]
    return np.array(multipliers, dtype=np.int64)


def build_ple_hash_params(
    config: PleConfig = DEFAULT_PLE_CONFIG,
    *,
    ple_layer_index: int = 0,
) -> PleHashParams:
    """Build exact prime head vocab sizes, offsets, padded table size, and SplitMix64 multipliers."""
    if config.ngram_size < 2 or config.heads_per_ngram <= 0:  # noqa: PLR2004
        raise GoldenError("ngram_size must be >= 2 and heads_per_ngram must be positive")
    if config.make_ngram_vocab_size_divisible_by <= 0:
        raise GoldenError("make_ngram_vocab_size_divisible_by must be positive")
    if (config.ple_embed_dim % config.ngram_heads) != 0:
        raise GoldenError(f"ple_embed_dim ({config.ple_embed_dim}) not divisible by ngram_heads ({config.ngram_heads})")

    sizes: list[int] = []
    offsets: list[int] = []
    total = 0
    for head_idx in range(config.ngram_heads):
        global_head_idx = ple_layer_index * config.ngram_heads + head_idx
        size = find_nth_prime_after(config.ngram_vocab_size_base - 1, global_head_idx + 1)
        sizes.append(size)
        offsets.append(total)
        total += size

    divisor = config.make_ngram_vocab_size_divisible_by
    padded = math.ceil(total / divisor) * divisor
    multipliers = build_layer_multipliers(
        config.unigram_vocab_size,
        config.ngram_size,
        ple_layer_index,
        config.seed,
    )
    return PleHashParams(
        multipliers_i64=multipliers,
        head_vocab_sizes_i64=np.array(sizes, dtype=np.int64),
        head_offsets_i64=np.array(offsets, dtype=np.int64),
        total_vocab_size=total,
        padded_vocab_size=padded,
    )


def shift_right_ignore_eos(token_ids: np.ndarray, shift: int, eos_token_id: int) -> np.ndarray:
    """Shift token_ids right by shift positions, masking across EOS boundaries with eos_token_id."""
    if shift < 0:
        raise GoldenError(f"shift must be non-negative, got {shift}")
    ids = np.asarray(token_ids, dtype=np.int64)
    if ids.ndim not in (1, MATRIX_NDIM) or ids.size == 0:
        raise GoldenError(f"token_ids must be non-empty 1D or 2D array, got shape {list(ids.shape)}")
    if shift == 0:
        return np.ascontiguousarray(ids.copy(), dtype=np.int64)

    was_1d = ids.ndim == 1
    ids_2d = ids[None, :] if was_1d else ids
    batch_size, seq_len = ids_2d.shape
    positions = np.arange(seq_len, dtype=np.int64)
    eos_positions = np.where(ids_2d == eos_token_id, positions[None, :], -1)
    prev_eos_inclusive = np.maximum.accumulate(eos_positions, axis=1)
    prev_eos = np.concatenate([np.full((batch_size, 1), -1, dtype=np.int64), prev_eos_inclusive[:, :-1]], axis=1)
    segment_start = prev_eos + 1
    pos_in_segment = positions[None, :] - segment_start

    source_positions = positions - shift
    gather_positions = np.maximum(source_positions, 0)
    shifted = ids_2d[:, gather_positions]
    valid = (pos_in_segment >= shift) & (source_positions[None, :] >= 0)
    out = np.where(valid, shifted, np.int64(eos_token_id))
    return np.ascontiguousarray(out[0] if was_1d else out, dtype=np.int64)


def compute_ngram_ids(
    input_ids: np.ndarray,
    *,
    params: PleHashParams,
    config: PleConfig = DEFAULT_PLE_CONFIG,
    prev_context: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute [T, ngram_heads] global PLE row IDs and updated [context_len] token context."""
    ids = np.ascontiguousarray(input_ids, dtype=np.int64)
    if ids.ndim != 1 or ids.size == 0:
        raise GoldenError(f"input_ids must be a non-empty 1D integer array, got shape {list(ids.shape)}")
    if bool((ids < 0).any()):
        raise GoldenError("input_ids must be non-negative")

    context_len = config.context_len
    if prev_context is None:
        ctx = np.full((context_len,), config.eos_token_id, dtype=np.int64)
    else:
        ctx = np.ascontiguousarray(prev_context, dtype=np.int64)
        if ctx.shape != (context_len,):
            raise GoldenError(f"prev_context must have shape [{context_len}], got {list(ctx.shape)}")

    history = np.concatenate([ctx, ids], axis=0)
    shifted = [shift_right_ignore_eos(history, s, config.eos_token_id) for s in range(config.ngram_size)]

    blocks: list[np.ndarray] = []
    for ngram in range(2, config.ngram_size + 1):
        start_head = (ngram - 2) * config.heads_per_ngram
        end_head = start_head + config.heads_per_ngram
        mixed = shifted[0] * params.multipliers_i64[0]
        for pos in range(1, ngram):
            mixed = np.bitwise_xor(mixed, shifted[pos] * params.multipliers_i64[pos])
        head_sizes = params.head_vocab_sizes_i64[start_head:end_head]
        head_offsets = params.head_offsets_i64[start_head:end_head]
        blocks.append((mixed[:, None] % head_sizes[None, :]) + head_offsets[None, :])

    ngram_ids = np.ascontiguousarray(np.concatenate(blocks, axis=-1)[-ids.size :], dtype=np.int64)
    next_context = np.ascontiguousarray(history[-context_len:], dtype=np.int64)
    return ngram_ids, next_context


def rollback_ngram_context(
    prev_context: np.ndarray,
    verify_input_ids: np.ndarray,
    accept_len: int,
    *,
    config: PleConfig = DEFAULT_PLE_CONFIG,
) -> np.ndarray:
    """Commit only accept_len tokens (0..NT) into prev_context, rolling back rejected draft tokens."""
    ids = np.ascontiguousarray(verify_input_ids, dtype=np.int64)
    if ids.ndim != 1 or accept_len < 0 or accept_len > ids.size:
        raise GoldenError(f"invalid accept_len={accept_len} for verify_input_ids shape {list(ids.shape)}")
    ctx = np.ascontiguousarray(prev_context, dtype=np.int64)
    if ctx.shape != (config.context_len,):
        raise GoldenError(f"prev_context must have shape [{config.context_len}], got {list(ctx.shape)}")
    history = np.concatenate([ctx, ids[:accept_len]], axis=0)
    return np.ascontiguousarray(history[-config.context_len :], dtype=np.int64)


def _best_index_iq4_nl(scaled_vals: np.ndarray) -> np.ndarray:
    """Exact llama.cpp best_index_int8(16, kvalues_iq4nl, x) mapping with upper-index tie break."""
    vals = np.asarray(scaled_vals, dtype=np.float64)
    idx = np.searchsorted(_KVALUES_IQ4NL_F64, vals, side="right")
    idx = np.clip(idx, 1, len(KVALUES_IQ4NL) - 1)
    left = _KVALUES_IQ4NL_F64[idx - 1]
    right = _KVALUES_IQ4NL_F64[idx]
    pick_left = (vals - left) < (right - vals)
    chosen = np.where(pick_left, idx - 1, idx)
    chosen = np.where(vals <= _KVALUES_IQ4NL_F64[0], 0, chosen)
    chosen = np.where(vals >= _KVALUES_IQ4NL_F64[-1], len(KVALUES_IQ4NL) - 1, chosen)
    return np.asarray(chosen, dtype=np.uint8)


def _quantize_iq4_nl_block(block_f64: np.ndarray, refine_steps: int) -> bytes:
    abs_block = np.abs(block_f64)
    max_idx = int(np.argmax(abs_block))
    max_val = float(block_f64[max_idx])
    if abs(max_val) == 0.0:
        return bytes(IQ4_NL_BLOCK_BYTES)

    # Signed scale initialization puts the dominant extreme directly on kvalues_iq4nl[0] = -127.
    scale = max_val / float(KVALUES_IQ4NL[0])
    for _ in range(refine_steps):
        if scale == 0.0:
            break
        q_idx = _best_index_iq4_nl(block_f64 / scale)
        grid_vals = _KVALUES_IQ4NL_F64[q_idx]
        sum_l2 = float(np.dot(grid_vals, grid_vals))
        if sum_l2 == 0.0:
            break
        scale = float(np.dot(block_f64, grid_vals)) / sum_l2

    clamped = max(-FP16_MAX_FINITE, min(FP16_MAX_FINITE, scale))
    d_f16 = np.float16(clamped)
    d_val = float(d_f16)
    if d_val == 0.0 or not math.isfinite(d_val):
        return bytes(IQ4_NL_BLOCK_BYTES)

    final_idx = _best_index_iq4_nl(block_f64 / d_val)
    qs = np.ascontiguousarray(
        final_idx[:IQ4_NL_HALF_BLOCK] | (final_idx[IQ4_NL_HALF_BLOCK:] << np.uint8(4)),
        dtype=np.uint8,
    )
    return np.asarray(d_f16, dtype="<f2").tobytes() + qs.tobytes()


def quantize_row_iq4_nl_ref(rows: np.ndarray, *, refine_steps: int = 2) -> np.ndarray:
    """Quantize [K] or [N, K] (K % 32 == 0) rows to llama.cpp block_iq4_nl bytes (72 B/row for K=128)."""
    if refine_steps < 0:
        raise GoldenError(f"refine_steps must be non-negative, got {refine_steps}")
    arr = _to_f64_finite(rows, "rows")
    if arr.ndim not in (1, MATRIX_NDIM) or arr.size == 0 or (arr.shape[-1] % IQ4_NL_BLOCK_SIZE) != 0:
        raise GoldenError(f"rows must be 1D or 2D with last dim multiple of {IQ4_NL_BLOCK_SIZE}, got {list(arr.shape)}")

    was_1d = arr.ndim == 1
    rows_2d = arr[None, :] if was_1d else arr
    num_rows, row_dim = rows_2d.shape
    num_blocks = row_dim // IQ4_NL_BLOCK_SIZE
    out = np.empty((num_rows, num_blocks * IQ4_NL_BLOCK_BYTES), dtype=np.uint8)

    for row_idx in range(num_rows):
        row = rows_2d[row_idx]
        for blk_idx in range(num_blocks):
            blk = row[blk_idx * IQ4_NL_BLOCK_SIZE : (blk_idx + 1) * IQ4_NL_BLOCK_SIZE]
            packed = _quantize_iq4_nl_block(blk, refine_steps)
            start = blk_idx * IQ4_NL_BLOCK_BYTES
            out[row_idx, start : start + IQ4_NL_BLOCK_BYTES] = np.frombuffer(packed, dtype=np.uint8)
    return np.ascontiguousarray(out[0] if was_1d else out, dtype=np.uint8)


def dequantize_row_iq4_nl_ref(packed_u8: np.ndarray, *, row_dim: int = IQ4_NL_ROW_DIM) -> np.ndarray:
    """Dequantize llama.cpp block_iq4_nl bytes (72 B/row for row_dim=128) back to FP64."""
    if row_dim <= 0 or (row_dim % IQ4_NL_BLOCK_SIZE) != 0:
        raise GoldenError(f"row_dim must be a positive multiple of {IQ4_NL_BLOCK_SIZE}, got {row_dim}")
    packed = np.ascontiguousarray(packed_u8, dtype=np.uint8)
    num_blocks = row_dim // IQ4_NL_BLOCK_SIZE
    expected_bytes = num_blocks * IQ4_NL_BLOCK_BYTES
    if packed.ndim == 0 or packed.shape[-1] != expected_bytes:
        raise GoldenError(f"packed_u8 last dim must be {expected_bytes}, got {list(packed.shape)}")

    leading = packed.shape[:-1]
    blocks = packed.reshape(-1, num_blocks, IQ4_NL_BLOCK_BYTES)
    scales_raw = np.ascontiguousarray(blocks[:, :, :IQ4_NL_SCALE_BYTES])
    scales_f16 = scales_raw.view("<f2").reshape(-1, num_blocks)
    scales_f64 = scales_f16.astype(np.float64)
    if not bool(np.isfinite(scales_f64).all()):
        raise GoldenError("IQ4_NL_ROW contains non-finite FP16 scale (NaN or Inf)")

    qs = blocks[:, :, IQ4_NL_SCALE_BYTES:]
    lo = _KVALUES_IQ4NL_F64[qs & np.uint8(0x0F)]
    hi = _KVALUES_IQ4NL_F64[(qs >> np.uint8(4)) & np.uint8(0x0F)]
    vals = np.concatenate([lo, hi], axis=-1)
    out = (vals * scales_f64[:, :, None]).reshape(*leading, row_dim)
    return np.ascontiguousarray(out, dtype=np.float64)


def signed_sqrt_cross_gate_f64(
    key_normed: np.ndarray,
    query_normed: np.ndarray,
    *,
    eps: float = PLE_SIGNED_SQRT_EPS,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute FP32-precision signed-sqrt cross-gate: g = (k·q)/sqrt(E), g_ss = sqrt(max(|g|, eps))*sign(g), sigmoid."""
    k_f32 = _to_f64_finite(key_normed, "key_normed").astype(np.float32)
    q_f32 = _to_f64_finite(query_normed, "query_normed").astype(np.float32)
    if k_f32.shape != q_f32.shape or k_f32.ndim < MATRIX_NDIM:
        raise GoldenError(f"key_normed {list(k_f32.shape)} and query_normed {list(q_f32.shape)} must match")
    if not math.isfinite(eps) or eps <= 0.0:
        raise GoldenError(f"eps must be positive finite, got {eps!r}")

    hidden_size = k_f32.shape[-1]
    raw_gate = np.sum(k_f32 * q_f32, axis=-1, keepdims=True, dtype=np.float32) / np.float32(
        math.sqrt(float(hidden_size))
    )
    clamped_abs = np.maximum(np.abs(raw_gate), np.float32(eps))
    signed_sqrt = np.sqrt(clamped_abs, dtype=np.float32) * np.sign(raw_gate)
    signed_sqrt_f64 = np.ascontiguousarray(signed_sqrt, dtype=np.float64)
    return signed_sqrt_f64, np.ascontiguousarray(_sigmoid_f64(signed_sqrt_f64), dtype=np.float64)


def dilated_causal_conv1d_silu_ref(
    x: np.ndarray,
    weight: np.ndarray,
    *,
    dilation: int = PLE_CONV_DILATION,
    initial_state: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact dilated causal depthwise Conv1d(k, dilation, silu) with (k-1)*dilation recurrent state."""
    x_f64 = _to_f64_finite(x, "x")
    w_f64 = _to_f64_finite(weight, "weight")
    if x_f64.ndim != MATRIX_NDIM or x_f64.shape[0] == 0 or x_f64.shape[1] == 0:
        raise GoldenError(f"x must be non-empty 2D [T, C], got {list(x_f64.shape)}")
    seq_len, channels = x_f64.shape
    if w_f64.ndim != MATRIX_NDIM or w_f64.shape[0] != channels or w_f64.shape[1] < 1:
        raise GoldenError(f"weight must have shape [{channels}, K], got {list(w_f64.shape)}")
    if dilation <= 0:
        raise GoldenError(f"dilation must be positive, got {dilation}")

    kernel_size = w_f64.shape[1]
    state_len = (kernel_size - 1) * dilation
    if initial_state is None:
        init_f64 = np.zeros((channels, state_len), dtype=np.float64)
    else:
        init_f64 = _to_f64_finite(initial_state, "initial_state")
        if init_f64.shape != (channels, state_len):
            raise GoldenError(f"initial_state shape {list(init_f64.shape)} != expected [{channels}, {state_len}]")

    buf = np.concatenate([init_f64.T, x_f64], axis=0)
    acc = np.zeros((seq_len, channels), dtype=np.float64)
    for tap in range(kernel_size):
        offset = tap * dilation
        acc += buf[offset : offset + seq_len] * w_f64[:, tap][None, :]
    out = np.ascontiguousarray(_silu_f64(acc), dtype=np.float64)
    next_state = np.ascontiguousarray(buf[-state_len:].T, dtype=np.float64) if state_len > 0 else init_f64.copy()
    return out, next_state


def rollback_conv_state(
    initial_state: np.ndarray,
    verify_conv_in: np.ndarray,
    accept_len: int,
) -> np.ndarray:
    """Commit only accept_len rows (0..NT) into a dilated conv state, rolling back rejected rows."""
    init_f64 = _to_f64_finite(initial_state, "initial_state")
    x_f64 = _to_f64_finite(verify_conv_in, "verify_conv_in")
    if accept_len < 0 or accept_len > x_f64.shape[0]:
        raise GoldenError(f"accept_len ({accept_len}) must lie in [0, {x_f64.shape[0]}]")
    state_len = init_f64.shape[1]
    buf = np.concatenate([init_f64.T, x_f64[:accept_len]], axis=0)
    return np.ascontiguousarray(buf[-state_len:].T, dtype=np.float64)


def ple_layer_step_ref(  # noqa: PLR0913
    hidden_states: np.ndarray,
    input_ids: np.ndarray,
    embeddings: np.ndarray,
    weights: PleWeights,
    *,
    params: PleHashParams,
    config: PleConfig = DEFAULT_PLE_CONFIG,
    state: PleState | None = None,
) -> PleLayerStepResult:
    """Run full clean-room Qwen4ExpTextPLELayer step with persistent n-gram & 9-token conv state."""
    cur_state = PleState.empty(config) if state is None else state
    hc_hidden = config.hc_count * config.hidden_size
    h_f64 = _to_f64_finite(hidden_states, "hidden_states")
    emb_f64 = _to_f64_finite(embeddings, "embeddings")
    if h_f64.ndim != MATRIX_NDIM or h_f64.shape[1] != hc_hidden:
        raise GoldenError(f"hidden_states must have shape [T, {hc_hidden}], got {list(h_f64.shape)}")
    seq_len = h_f64.shape[0]
    if emb_f64.shape != (seq_len, config.ple_embed_dim):
        raise GoldenError(f"embeddings shape {list(emb_f64.shape)} != expected [{seq_len}, {config.ple_embed_dim}]")

    ngram_ids, next_ctx = compute_ngram_ids(
        input_ids,
        params=params,
        config=config,
        prev_context=cur_state.token_context_i64,
    )

    key_proj_out = emb_f64 @ _to_f64_finite(weights.key_proj_w, "key_proj_w").T
    value = emb_f64 @ _to_f64_finite(weights.value_proj_w, "value_proj_w").T
    key_normed = grouped_rmsnorm_one_plus_w_f64(
        key_proj_out, weights.norm_key_w, config.hidden_size, eps=config.rms_norm_eps
    ).reshape(seq_len, config.hc_count, config.hidden_size)
    query_normed = grouped_rmsnorm_one_plus_w_f64(
        h_f64, weights.norm_query_w, config.hidden_size, eps=config.rms_norm_eps
    ).reshape(seq_len, config.hc_count, config.hidden_size)

    gate_pre_sig, gate_sig = signed_sqrt_cross_gate_f64(key_normed, query_normed, eps=config.signed_sqrt_eps)
    gated_value = (gate_sig * value[:, None, :]).reshape(seq_len, hc_hidden)
    gated_value_normed = grouped_rmsnorm_one_plus_w_f64(
        gated_value, weights.norm_conv_w, config.hidden_size, eps=config.rms_norm_eps
    )
    conv_out, next_conv_state = dilated_causal_conv1d_silu_ref(
        gated_value_normed,
        weights.conv_w,
        dilation=config.conv_dilation,
        initial_state=cur_state.conv_state_f64,
    )
    output_f64 = np.ascontiguousarray(gated_value + conv_out, dtype=np.float64)
    return PleLayerStepResult(
        ngram_ids_i64=ngram_ids,
        gate_pre_sigmoid_f64=gate_pre_sig,
        gated_value_f64=np.ascontiguousarray(gated_value, dtype=np.float64),
        conv_out_f64=conv_out,
        output_f64=output_f64,
        output_f32=np.ascontiguousarray(output_f64, dtype=np.float32),
        output_bf16=_to_bf16(output_f64),
        next_state=PleState(token_context_i64=next_ctx, conv_state_f64=next_conv_state),
    )


def ple_state_rollback(  # noqa: PLR0913
    state_before: PleState,
    verify_hidden_states: np.ndarray,
    verify_input_ids: np.ndarray,
    verify_embeddings: np.ndarray,
    weights: PleWeights,
    *,
    accept_len: int,
    params: PleHashParams,
    config: PleConfig = DEFAULT_PLE_CONFIG,
) -> PleState:
    """Transactionally commit accept_len tokens (0..NT) into state_before for both n-gram and 9-token conv state."""
    nt = verify_hidden_states.shape[0]
    if accept_len < 0 or accept_len > nt:
        raise GoldenError(f"accept_len ({accept_len}) must lie in [0, {nt}]")
    if accept_len == 0:
        return state_before
    step = ple_layer_step_ref(
        verify_hidden_states[:accept_len],
        verify_input_ids[:accept_len],
        verify_embeddings[:accept_len],
        weights,
        params=params,
        config=config,
        state=state_before,
    )
    return step.next_state


def _sample_ple_weights(rng: np.random.Generator, config: PleConfig) -> PleWeights:
    hc_hidden = config.hc_count * config.hidden_size
    scale = 1.0 / math.sqrt(float(config.ple_embed_dim))
    return PleWeights(
        key_proj_w=_to_bf16(rng.normal(0.0, scale, size=(hc_hidden, config.ple_embed_dim))),
        value_proj_w=_to_bf16(rng.normal(0.0, scale, size=(config.hidden_size, config.ple_embed_dim))),
        norm_key_w=_to_bf16(rng.uniform(-0.3, 0.4, size=(hc_hidden,))),
        norm_query_w=_to_bf16(rng.uniform(-0.3, 0.4, size=(hc_hidden,))),
        norm_conv_w=_to_bf16(rng.uniform(-0.3, 0.4, size=(hc_hidden,))),
        conv_w=_to_bf16(rng.normal(0.0, 0.35, size=(hc_hidden, config.ple_conv_kernel_size))),
    )


def _build_hash_and_iq4_fixtures(rng: np.random.Generator) -> dict[str, np.ndarray]:
    params = build_ple_hash_params(DEFAULT_PLE_CONFIG, ple_layer_index=0)
    if params.padded_vocab_size != PLE_EXPECTED_PADDED_VOCAB_SIZE:
        raise GoldenError(
            f"unexpected Qwen4-35B-A3B PLE padded vocab size: {params.padded_vocab_size} != "
            f"{PLE_EXPECTED_PADDED_VOCAB_SIZE}"
        )

    # Sequence exercising start-of-sequence EOS padding, mid-sequence EOS reset, and consecutive EOS.
    seq_tokens = np.array(
        [101, 202, 303, PLE_EOS_TOKEN_ID, 404, 505, PLE_EOS_TOKEN_ID, PLE_EOS_TOKEN_ID, 606, 707, 808],
        dtype=np.int64,
    )
    ngram_ids, next_ctx = compute_ngram_ids(seq_tokens, params=params, config=DEFAULT_PLE_CONFIG)
    mult_bytes = np.ascontiguousarray(params.multipliers_i64.astype("<i8").view(np.uint8).reshape(-1, 8))

    # IQ4_NL_ROW fixture: random rows + exact positive/negative grid rows + all-zero row.
    iq4_rows = rng.normal(0.0, 0.4, size=(8, IQ4_NL_ROW_DIM)).astype(np.float32)
    iq4_rows[0, :] = 0.0
    exact_idx_pos = rng.integers(0, len(KVALUES_IQ4NL), size=(IQ4_NL_ROW_DIM,))
    exact_idx_pos[0::IQ4_NL_BLOCK_SIZE] = 0
    iq4_rows[1, :] = (_KVALUES_IQ4NL_F32[exact_idx_pos] * np.float32(0.03125)).astype(np.float32)
    exact_idx_neg = rng.integers(0, len(KVALUES_IQ4NL), size=(IQ4_NL_ROW_DIM,))
    exact_idx_neg[0::IQ4_NL_BLOCK_SIZE] = 0
    iq4_rows[2, :] = (_KVALUES_IQ4NL_F32[exact_idx_neg] * np.float32(-0.0625)).astype(np.float32)

    iq4_packed = quantize_row_iq4_nl_ref(iq4_rows, refine_steps=2)
    iq4_deq = dequantize_row_iq4_nl_ref(iq4_packed, row_dim=IQ4_NL_ROW_DIM)

    return {
        "ple_hash_qwen4.multipliers_le_u8": mult_bytes,
        "ple_hash_qwen4.head_vocab_sizes_i32": params.head_vocab_sizes_i64.astype(np.int32),
        "ple_hash_qwen4.head_offsets_i32": params.head_offsets_i64.astype(np.int32),
        "ple_hash_qwen4.padded_vocab_size_i32": np.array([params.padded_vocab_size], dtype=np.int32),
        "ple_hash_qwen4.input_ids_i32": seq_tokens.astype(np.int32),
        "ple_hash_qwen4.ngram_ids_i32": ngram_ids.astype(np.int32),
        "ple_hash_qwen4.next_context_i32": next_ctx.astype(np.int32),
        "iq4_nl_row.input_f32": np.ascontiguousarray(iq4_rows, dtype=np.float32),
        "iq4_nl_row.packed_u8": iq4_packed,
        "iq4_nl_row.dequant_f32": np.ascontiguousarray(iq4_deq, dtype=np.float32),
        "iq4_nl_row.kvalues_i32": np.array(KVALUES_IQ4NL, dtype=np.int32),
    }


def _build_ple_verify_rollback_fixture(rng: np.random.Generator) -> dict[str, np.ndarray]:
    # Compact hidden_size with real hc_count=4, ngram_size=3, conv_k=4, dilation=3, short_conv_state_len=9,
    # and head_dim_per_ngram == IQ4_NL_ROW_DIM == 128 (4 heads * 128 = 512) matching C++ validate_ple_config().
    cfg = PleConfig(hidden_size=128, ple_embed_dim=512, heads_per_ngram=2)
    params = build_ple_hash_params(cfg, ple_layer_index=0)
    weights = _sample_ple_weights(rng, cfg)
    hc_hidden = cfg.hc_count * cfg.hidden_size

    prefill_len = 11  # > short_conv_state_len=9 so all 4 dilated taps are active
    verify_nt = 8
    accept_len = 5
    next_nt = 3
    total_len = prefill_len + verify_nt + next_nt

    token_ids = np.array(
        [
            10,
            20,
            30,
            cfg.eos_token_id,
            40,
            50,
            60,
            70,
            80,
            90,
            100,
            110,
            120,
            130,
            140,
            150,
            160,
            170,
            180,
            190,
            200,
            210,
        ],
        dtype=np.int64,
    )
    h_all = _to_bf16(rng.normal(0.0, 0.85, size=(total_len, hc_hidden)))
    # Simulate IQ4_NL_ROW-quantized per-head rows [total_len * 4, 72] -> dequantized [total_len, 512].
    raw_emb_rows = rng.normal(0.0, 0.5, size=(total_len * cfg.ngram_heads, IQ4_NL_ROW_DIM)).astype(np.float32)
    packed_emb = quantize_row_iq4_nl_ref(raw_emb_rows, refine_steps=2)
    deq_rows = dequantize_row_iq4_nl_ref(packed_emb, row_dim=IQ4_NL_ROW_DIM)
    deq_emb = _to_bf16(deq_rows.reshape(total_len, cfg.ple_embed_dim))

    pre_res = ple_layer_step_ref(
        h_all[:prefill_len], token_ids[:prefill_len], deq_emb[:prefill_len], weights, params=params, config=cfg
    )
    ver_res = ple_layer_step_ref(
        h_all[prefill_len : prefill_len + verify_nt],
        token_ids[prefill_len : prefill_len + verify_nt],
        deq_emb[prefill_len : prefill_len + verify_nt],
        weights,
        params=params,
        config=cfg,
        state=pre_res.next_state,
    )
    rolled_state = ple_state_rollback(
        pre_res.next_state,
        h_all[prefill_len : prefill_len + verify_nt],
        token_ids[prefill_len : prefill_len + verify_nt],
        deq_emb[prefill_len : prefill_len + verify_nt],
        weights,
        accept_len=accept_len,
        params=params,
        config=cfg,
    )
    next_res = ple_layer_step_ref(
        h_all[prefill_len + verify_nt :],
        token_ids[prefill_len + verify_nt :],
        deq_emb[prefill_len + verify_nt :],
        weights,
        params=params,
        config=cfg,
        state=rolled_state,
    )

    prefix = "ple_verify_rollback"
    return {
        f"{prefix}.token_ids_i32": token_ids.astype(np.int32),
        f"{prefix}.h_all_bf16": h_all,
        f"{prefix}.emb_packed_u8": packed_emb,
        f"{prefix}.emb_deq_bf16": deq_emb,
        f"{prefix}.accept_len_i32": np.array([accept_len], dtype=np.int32),
        f"{prefix}.key_proj_w_bf16": weights.key_proj_w,
        f"{prefix}.value_proj_w_bf16": weights.value_proj_w,
        f"{prefix}.norm_key_w_bf16": weights.norm_key_w,
        f"{prefix}.norm_query_w_bf16": weights.norm_query_w,
        f"{prefix}.norm_conv_w_bf16": weights.norm_conv_w,
        f"{prefix}.conv_w_bf16": weights.conv_w,
        f"{prefix}.prefill_out_f32": pre_res.output_f32,
        f"{prefix}.verify_out_f32": ver_res.output_f32,
        f"{prefix}.rolled_token_ctx_i32": rolled_state.token_context_i64.astype(np.int32),
        f"{prefix}.rolled_conv_state_f32": np.ascontiguousarray(rolled_state.conv_state_f64, dtype=np.float32),
        f"{prefix}.next_out_f32": next_res.output_f32,
    }


def generate_ple_ref_package(
    output_dir: Path,
    *,
    seed: int = DEFAULT_PLE_SEED,
    repo_id: str = DEFAULT_PLE_REPO_ID,
    revision: str = DEFAULT_PLE_REVISION,
) -> dict[str, Any]:
    """Generate a verified GoldenPackage containing clean-room Phase 21 PLE oracles."""
    rng = np.random.default_rng(seed)
    tensors: dict[str, np.ndarray] = {}
    tensors.update(_build_hash_and_iq4_fixtures(rng))
    tensors.update(_build_ple_verify_rollback_fixture(rng))
    return write_package(output_dir, tensors, repo_id=repo_id, revision=revision)
