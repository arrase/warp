"""Clean-room pure-NumPy FP64/FP32 GDN and non-paged gated FA2 oracles for Warp."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import ml_dtypes
import numpy as np

from warp_golden.package import GoldenError, write_package
from warp_golden.quant_oracle import rmsnorm

DEFAULT_GDN_REPO_ID = "warp/gdn-nonpaged-attn-oracle"
DEFAULT_GDN_REVISION = "v0.2-s2"
DEFAULT_GDN_SEED = 20260411

GDN_N_K_HEADS = 16
GDN_N_V_HEADS = 32
GDN_HEAD_DIM = 128
GDN_CONV_KERNEL = 4
GDN_CONV_HISTORY = GDN_CONV_KERNEL - 1
GDN_KEY_DIM = GDN_N_K_HEADS * GDN_HEAD_DIM
GDN_VALUE_DIM = GDN_N_V_HEADS * GDN_HEAD_DIM
GDN_CONV_DIM = 2 * GDN_KEY_DIM + GDN_VALUE_DIM

ATTN_N_HEAD = 16
ATTN_N_KV = 4
ATTN_HEAD_DIM = 256
ATTN_ROTARY_DIM = 64
ATTN_ROPE_THETA = 1e7
ATTN_SCALE = 1.0 / math.sqrt(float(ATTN_HEAD_DIM))
DEFAULT_EPS = 1e-6

STATE_SEGMENT = -1
MATRIX_NDIM = 2
HEAD_TENSOR_NDIM = 3
MIN_CU_SEQLENS_LEN = 2

GateKind = Literal["silu", "sigmoid"]


@dataclass(frozen=True, slots=True)
class GdnLayerConfig:
    """Architecture and numerical configuration for a single GDN layer reference."""

    n_k_heads: int = GDN_N_K_HEADS
    n_v_heads: int = GDN_N_V_HEADS
    head_k_dim: int = GDN_HEAD_DIM
    head_v_dim: int = GDN_HEAD_DIM
    gate_kind: GateKind = "silu"
    eps: float = DEFAULT_EPS


@dataclass(frozen=True, slots=True)
class GdnLayerWeights:
    """Layer weights for a single GDN layer reference."""

    conv_w: np.ndarray
    a_log: np.ndarray
    dt_bias: np.ndarray
    norm_w: np.ndarray


@dataclass(frozen=True, slots=True)
class NonPagedFa2Config:
    """Numerical and RoPE configuration for non-paged gated FA2 reference."""

    attn_scale: float = ATTN_SCALE
    rope_theta: float = ATTN_ROPE_THETA
    rotary_dim: int = ATTN_ROTARY_DIM
    eps: float = DEFAULT_EPS


DEFAULT_GDN_LAYER_CONFIG = GdnLayerConfig()
DEFAULT_NONPAGED_FA2_CONFIG = NonPagedFa2Config()


@dataclass(frozen=True, slots=True)
class GdnLayerRefResult:
    """Intermediate and final reference tensors from a single GDN layer."""

    conv_out_f64: np.ndarray
    g_f64: np.ndarray
    beta_f64: np.ndarray
    core_out_f64: np.ndarray
    out_f64: np.ndarray
    out_f32: np.ndarray
    out_bf16: np.ndarray
    final_state_f64: np.ndarray
    final_state_f32: np.ndarray
    final_conv_f64: np.ndarray
    final_conv_f32: np.ndarray


@dataclass(frozen=True, slots=True)
class GatedFa2RefResult:
    """Prepped Q/K and pre-/post-gate attention outputs from non-paged gated FA2."""

    q_prepped_f64: np.ndarray
    k_prepped_f64: np.ndarray
    gate_f64: np.ndarray
    o_pre_gate_f64: np.ndarray
    o_gated_f64: np.ndarray


def _to_bf16(arr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=ml_dtypes.bfloat16)


def _to_f64_finite(arr: np.ndarray, name: str) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=np.float64)
    if not bool(np.isfinite(out).all()):
        raise GoldenError(f"{name} contains non-finite values")
    return out


def _sigmoid_f64(x: np.ndarray) -> np.ndarray:
    pos = x >= 0.0
    exp_neg = np.exp(np.where(pos, -x, 0.0))
    exp_pos = np.exp(np.where(pos, 0.0, x))
    return np.asarray(np.where(pos, 1.0 / (1.0 + exp_neg), exp_pos / (1.0 + exp_pos)), dtype=np.float64)


def _silu_f64(x: np.ndarray) -> np.ndarray:
    return np.asarray(x * _sigmoid_f64(x), dtype=np.float64)


def _validate_cu_seqlens(
    cu_seqlens: np.ndarray | Sequence[int] | None,
    total_tokens: int,
    *,
    allow_empty_seq: bool = False,
    name: str = "cu_seqlens",
) -> np.ndarray:
    if cu_seqlens is None:
        return np.array([0, total_tokens], dtype=np.int32)
    arr = np.asarray(cu_seqlens)
    if arr.ndim != 1 or arr.size < MIN_CU_SEQLENS_LEN or not np.issubdtype(arr.dtype, np.integer):
        raise GoldenError(f"{name} must be a 1D integer sequence of length >= {MIN_CU_SEQLENS_LEN}")
    cu = np.ascontiguousarray(arr, dtype=np.int64)
    if int(cu[0]) != 0 or int(cu[-1]) != total_tokens:
        raise GoldenError(f"{name} must start at 0 and end at {total_tokens}, got [{cu[0]}, ..., {cu[-1]}]")
    diffs = np.diff(cu)
    bad = bool((diffs < 0).any()) if allow_empty_seq else bool((diffs <= 0).any())
    if bad:
        raise GoldenError(f"{name} must be monotonically increasing")
    return cu.astype(np.int32)


def _validate_unit_segments(unit_segments: Sequence[Sequence[int]]) -> tuple[tuple[int, ...], ...]:
    if not unit_segments:
        raise GoldenError("isolated_segments must contain at least one unit")
    validated: list[tuple[int, ...]] = []
    for unit in unit_segments:
        if not unit:
            raise GoldenError("each isolated unit must contain at least a state segment")
        segs = tuple(int(s) for s in unit)
        if any(s <= 0 for s in segs):
            raise GoldenError(f"all isolated segment lengths must be positive, got {segs}")
        validated.append(segs)
    return tuple(validated)


def _fill_block_internal_prev(prev: np.ndarray, start: int, length: int) -> None:
    for shift in range(1, GDN_CONV_KERNEL):
        if length > shift:
            prev[shift - 1, start + shift : start + length] = np.arange(start, start + length - shift, dtype=np.int32)


def _fill_question_tail_prev(prev: np.ndarray, state_start: int, state_len: int, block_start: int, q_len: int) -> None:
    for shift in range(1, GDN_CONV_KERNEL):
        for offset in range(min(q_len, shift)):
            back = state_len + offset - shift
            if back >= 0:
                prev[shift - 1, block_start + offset] = state_start + back


def build_isolated_prev_idx(unit_segments: Sequence[Sequence[int]]) -> np.ndarray:
    """Build [3, T] int32 conv4 predecessor indices for isolated-question units (-1 = zero)."""
    units = _validate_unit_segments(unit_segments)
    total = sum(sum(u) for u in units)
    prev = np.full((GDN_CONV_HISTORY, total), -1, dtype=np.int32)
    cursor = 0
    for unit in units:
        state_len = unit[0]
        _fill_block_internal_prev(prev, cursor, state_len)
        block_start = cursor + state_len
        for q_len in unit[1:]:
            _fill_block_internal_prev(prev, block_start, q_len)
            _fill_question_tail_prev(prev, cursor, state_len, block_start, q_len)
            block_start += q_len
        cursor += sum(unit)
    return prev


def build_isolated_positions(unit_segments: Sequence[Sequence[int]]) -> np.ndarray:
    """Build [T] int32 positions where every question block restarts after its unit's state."""
    units = _validate_unit_segments(unit_segments)
    chunks: list[np.ndarray] = []
    for unit in units:
        state_len = unit[0]
        chunks.append(np.arange(state_len, dtype=np.int32))
        chunks.extend(np.arange(state_len, state_len + q_len, dtype=np.int32) for q_len in unit[1:])
    return np.ascontiguousarray(np.concatenate(chunks), dtype=np.int32)


def _conv4_with_prev_idx(
    qkv_f64: np.ndarray,
    w_f64: np.ndarray,
    prev_idx: np.ndarray,
    cu: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    total_tokens, channels = qkv_f64.shape
    prev = np.asarray(prev_idx)
    if prev.shape != (GDN_CONV_HISTORY, total_tokens) or not np.issubdtype(prev.dtype, np.integer):
        raise GoldenError(f"prev_idx must have integer shape ({GDN_CONV_HISTORY}, {total_tokens}), got {prev.shape}")
    if bool((prev < -1).any()) or bool((prev >= total_tokens).any()):
        raise GoldenError(f"prev_idx entries must lie in [-1, {total_tokens - 1}]")

    acc = qkv_f64 * w_f64[:, GDN_CONV_KERNEL - 1]
    for shift in range(1, GDN_CONV_KERNEL):
        idx = prev[shift - 1]
        valid = idx >= 0
        safe_idx = np.where(valid, idx, 0)
        tapped = np.where(valid[:, None], qkv_f64[safe_idx], 0.0)
        acc = acc + tapped * w_f64[:, GDN_CONV_KERNEL - 1 - shift]

    num_seqs = int(cu.size) - 1
    final_conv = np.zeros((num_seqs, channels, GDN_CONV_HISTORY), dtype=np.float64)
    for seq_idx in range(num_seqs):
        last = int(cu[seq_idx + 1]) - 1
        final_conv[seq_idx, :, 2] = qkv_f64[last]
        p1 = int(prev[0, last])
        if p1 >= 0:
            final_conv[seq_idx, :, 1] = qkv_f64[p1]
        p2 = int(prev[1, last])
        if p2 >= 0:
            final_conv[seq_idx, :, 0] = qkv_f64[p2]
    return np.ascontiguousarray(_silu_f64(acc)), final_conv


def conv4_silu_ref(
    qkv: np.ndarray,
    weight: np.ndarray,
    cu_seqlens: np.ndarray | Sequence[int] | None = None,
    prev_idx: np.ndarray | None = None,
    initial_conv: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact FP64 causal depthwise conv4 (no bias) + SiLU and 3-tap final conv history."""
    qkv_f64 = _to_f64_finite(qkv, "qkv")
    w_f64 = _to_f64_finite(weight, "weight")
    if qkv_f64.ndim != MATRIX_NDIM or qkv_f64.shape[0] == 0 or qkv_f64.shape[1] == 0:
        raise GoldenError(f"qkv must be non-empty 2D [T, C], got {qkv_f64.shape}")
    total_tokens, channels = qkv_f64.shape
    if w_f64.shape != (channels, GDN_CONV_KERNEL):
        raise GoldenError(f"weight shape {w_f64.shape} must match ({channels}, {GDN_CONV_KERNEL})")

    cu = _validate_cu_seqlens(cu_seqlens, total_tokens)
    num_seqs = int(cu.size) - 1

    if prev_idx is not None:
        if initial_conv is not None:
            raise GoldenError("prev_idx and initial_conv are mutually exclusive")
        return _conv4_with_prev_idx(qkv_f64, w_f64, prev_idx, cu)

    if initial_conv is None:
        init_f64 = np.zeros((num_seqs, channels, GDN_CONV_HISTORY), dtype=np.float64)
    else:
        init_f64 = _to_f64_finite(initial_conv, "initial_conv")
        if init_f64.shape != (num_seqs, channels, GDN_CONV_HISTORY):
            raise GoldenError(
                f"initial_conv shape {init_f64.shape} must match ({num_seqs}, {channels}, {GDN_CONV_HISTORY})"
            )

    conv_out = np.empty_like(qkv_f64)
    final_conv = np.empty((num_seqs, channels, GDN_CONV_HISTORY), dtype=np.float64)
    for seq_idx in range(num_seqs):
        start, end = int(cu[seq_idx]), int(cu[seq_idx + 1])
        seg = qkv_f64[start:end]
        buf = np.concatenate([init_f64[seq_idx].T, seg], axis=0)
        seg_len = end - start
        acc = (
            buf[0:seg_len] * w_f64[:, 0]
            + buf[1 : seg_len + 1] * w_f64[:, 1]
            + buf[2 : seg_len + 2] * w_f64[:, 2]
            + buf[3 : seg_len + 3] * w_f64[:, 3]
        )
        conv_out[start:end] = _silu_f64(acc)
        final_conv[seq_idx] = buf[-GDN_CONV_HISTORY:].T
    return np.ascontiguousarray(conv_out), np.ascontiguousarray(final_conv)


def gdn_gates_ref(
    a: np.ndarray,
    b: np.ndarray,
    a_log: np.ndarray,
    dt_bias: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact FP64 GDN decay g = -exp(A_log) * softplus(a + dt_bias) and beta = sigmoid(b)."""
    a_f64 = _to_f64_finite(a, "a")
    b_f64 = _to_f64_finite(b, "b")
    a_log_f64 = _to_f64_finite(a_log, "a_log")
    dt_bias_f64 = _to_f64_finite(dt_bias, "dt_bias")
    if a_f64.ndim < 1 or a_f64.shape != b_f64.shape:
        raise GoldenError(f"a and b must have identical non-scalar shapes, got {a_f64.shape} vs {b_f64.shape}")
    n_v_heads = a_f64.shape[-1]
    if a_log_f64.shape != (n_v_heads,) or dt_bias_f64.shape != (n_v_heads,):
        raise GoldenError(f"a_log {a_log_f64.shape} and dt_bias {dt_bias_f64.shape} must match ({n_v_heads},)")

    softplus = np.logaddexp(0.0, a_f64 + dt_bias_f64)
    g = -np.exp(a_log_f64) * softplus
    beta = _sigmoid_f64(b_f64)
    return np.ascontiguousarray(g, dtype=np.float64), np.ascontiguousarray(beta, dtype=np.float64)


def _l2_norm_f64(x: np.ndarray, eps: float) -> np.ndarray:
    inv_norm = 1.0 / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + eps)
    return np.asarray(x * inv_norm, dtype=np.float64)


def _validate_recurrence_inputs(  # noqa: PLR0913
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    g: np.ndarray,
    beta: np.ndarray,
    *,
    n_k_heads: int,
    n_v_heads: int,
    eps: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if n_k_heads <= 0 or n_v_heads <= 0 or (n_v_heads % n_k_heads) != 0:
        raise GoldenError(f"invalid GDN head counts n_k_heads={n_k_heads}, n_v_heads={n_v_heads}")
    if not math.isfinite(eps) or eps <= 0.0:
        raise GoldenError(f"eps must be positive finite, got {eps!r}")

    q_f64 = _to_f64_finite(q, "q")
    k_f64 = _to_f64_finite(k, "k")
    v_f64 = _to_f64_finite(v, "v")
    g_f64 = _to_f64_finite(g, "g")
    beta_f64 = _to_f64_finite(beta, "beta")

    if q_f64.ndim != HEAD_TENSOR_NDIM or k_f64.shape != q_f64.shape or v_f64.ndim != HEAD_TENSOR_NDIM:
        raise GoldenError(
            f"q, k, v must be 3D tensors with q.shape == k.shape, got {q_f64.shape}, {k_f64.shape}, {v_f64.shape}"
        )
    total_tokens, q_heads, _ = q_f64.shape
    v_tokens, v_heads, _ = v_f64.shape
    if total_tokens == 0 or total_tokens != v_tokens or q_heads != n_k_heads or v_heads != n_v_heads:
        raise GoldenError(
            f"shape mismatch: q={q_f64.shape}, v={v_f64.shape} for n_k_heads={n_k_heads}, n_v_heads={n_v_heads}"
        )
    if g_f64.shape != (total_tokens, n_v_heads) or beta_f64.shape != (total_tokens, n_v_heads):
        raise GoldenError(f"g {g_f64.shape} and beta {beta_f64.shape} must match ({total_tokens}, {n_v_heads})")
    return q_f64, k_f64, v_f64, g_f64, beta_f64


def gdn_recurrence_ref(  # noqa: PLR0913
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    g: np.ndarray,
    beta: np.ndarray,
    *,
    n_k_heads: int,
    n_v_heads: int,
    cu_seqlens: np.ndarray | Sequence[int] | None = None,
    initial_state: np.ndarray | None = None,
    eps: float = DEFAULT_EPS,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact FP64 step-by-step GDN recurrence with canonical HF k_head = v_head // (HV // HK)."""
    q_f64, k_f64, v_f64, g_f64, beta_f64 = _validate_recurrence_inputs(
        q, k, v, g, beta, n_k_heads=n_k_heads, n_v_heads=n_v_heads, eps=eps
    )
    total_tokens, _, head_k_dim = q_f64.shape
    head_v_dim = int(v_f64.shape[2])

    cu = _validate_cu_seqlens(cu_seqlens, total_tokens)
    num_seqs = int(cu.size) - 1

    if initial_state is None:
        init_state = np.zeros((num_seqs, n_v_heads, head_k_dim, head_v_dim), dtype=np.float64)
    else:
        init_state = _to_f64_finite(initial_state, "initial_state")
        expected_state_shape = (num_seqs, n_v_heads, head_k_dim, head_v_dim)
        if init_state.shape != expected_state_shape:
            raise GoldenError(f"initial_state shape {init_state.shape} must match {expected_state_shape}")

    group_size = n_v_heads // n_k_heads
    q_norm = _l2_norm_f64(q_f64, eps) * (float(head_k_dim) ** -0.5)
    k_norm = _l2_norm_f64(k_f64, eps)
    q_rep = np.repeat(q_norm, group_size, axis=1)
    k_rep = np.repeat(k_norm, group_size, axis=1)

    out = np.empty((total_tokens, n_v_heads, head_v_dim), dtype=np.float64)
    final_state = np.empty((num_seqs, n_v_heads, head_k_dim, head_v_dim), dtype=np.float64)
    for seq_idx in range(num_seqs):
        state = init_state[seq_idx].copy()
        for t in range(int(cu[seq_idx]), int(cu[seq_idx + 1])):
            state *= np.exp(g_f64[t])[:, None, None]
            k_t = k_rep[t]
            kv_mem = (k_t[:, None, :] @ state)[:, 0, :]
            delta = (v_f64[t] - kv_mem) * beta_f64[t][:, None]
            state += k_t[:, :, None] * delta[:, None, :]
            out[t] = (q_rep[t][:, None, :] @ state)[:, 0, :]
        final_state[seq_idx] = state
    return np.ascontiguousarray(out), np.ascontiguousarray(final_state)


def rmsnorm_gated_ref(
    o: np.ndarray,
    z: np.ndarray,
    gamma: np.ndarray,
    gate_kind: GateKind,
    eps: float = DEFAULT_EPS,
) -> np.ndarray:
    """Compute exact FP64 Qwen3_5RMSNormGated: rmsnorm(o, eps) * gamma * act(z) (direct * gamma)."""
    if gate_kind not in ("silu", "sigmoid"):
        raise GoldenError(f"unsupported gate_kind {gate_kind!r}: expected 'silu' or 'sigmoid'")
    o_f64 = _to_f64_finite(o, "o")
    z_f64 = _to_f64_finite(z, "z")
    gamma_f64 = _to_f64_finite(gamma, "gamma")
    if o_f64.shape != z_f64.shape:
        raise GoldenError(f"o shape {o_f64.shape} must match z shape {z_f64.shape}")
    normed = rmsnorm(o_f64, gamma_f64, eps=eps, weight_offset=0.0)
    gate = _silu_f64(z_f64) if gate_kind == "silu" else _sigmoid_f64(z_f64)
    return np.ascontiguousarray(normed * gate, dtype=np.float64)


def _run_isolated_gdn_recurrence(  # noqa: PLR0913
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    g: np.ndarray,
    beta: np.ndarray,
    *,
    units: tuple[tuple[int, ...], ...],
    n_k_heads: int,
    n_v_heads: int,
    eps: float,
) -> tuple[np.ndarray, np.ndarray]:
    state_indices: list[int] = []
    block_indices: list[int] = []
    state_cu = [0]
    block_cu = [0]
    block_unit_ids: list[int] = []

    cursor = 0
    for unit_id, unit in enumerate(units):
        state_len = unit[0]
        state_indices.extend(range(cursor, cursor + state_len))
        state_cu.append(len(state_indices))
        block_start = cursor + state_len
        for q_len in unit[1:]:
            block_indices.extend(range(block_start, block_start + q_len))
            block_cu.append(len(block_indices))
            block_unit_ids.append(unit_id)
            block_start += q_len
        cursor += sum(unit)

    s_idx = np.array(state_indices, dtype=np.int64)
    core_out = np.empty_like(v, dtype=np.float64)
    o_state, state_final = gdn_recurrence_ref(
        q[s_idx],
        k[s_idx],
        v[s_idx],
        g[s_idx],
        beta[s_idx],
        n_k_heads=n_k_heads,
        n_v_heads=n_v_heads,
        cu_seqlens=state_cu,
        eps=eps,
    )
    core_out[s_idx] = o_state

    if block_indices:
        b_idx = np.array(block_indices, dtype=np.int64)
        o_blocks, _ = gdn_recurrence_ref(
            q[b_idx],
            k[b_idx],
            v[b_idx],
            g[b_idx],
            beta[b_idx],
            n_k_heads=n_k_heads,
            n_v_heads=n_v_heads,
            cu_seqlens=block_cu,
            initial_state=state_final[np.array(block_unit_ids, dtype=np.int64)],
            eps=eps,
        )
        core_out[b_idx] = o_blocks
    return core_out, state_final


def gdn_layer_ref(  # noqa: PLR0913
    qkv: np.ndarray,
    z: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    weights: GdnLayerWeights,
    *,
    config: GdnLayerConfig = DEFAULT_GDN_LAYER_CONFIG,
    cu_seqlens: np.ndarray | Sequence[int] | None = None,
    prev_idx: np.ndarray | None = None,
    initial_state: np.ndarray | None = None,
    initial_conv: np.ndarray | None = None,
    isolated_segments: Sequence[Sequence[int]] | None = None,
) -> GdnLayerRefResult:
    """Run full clean-room FP64 GDN layer (conv4+SiLU, gates, recurrence, RMSNormGated)."""
    n_k_heads = config.n_k_heads
    n_v_heads = config.n_v_heads
    head_k_dim = config.head_k_dim
    head_v_dim = config.head_v_dim
    key_dim = n_k_heads * head_k_dim
    value_dim = n_v_heads * head_v_dim
    conv_dim = 2 * key_dim + value_dim

    qkv_f64 = _to_f64_finite(qkv, "qkv")
    if qkv_f64.ndim != MATRIX_NDIM or qkv_f64.shape[1] != conv_dim:
        raise GoldenError(f"qkv shape {qkv_f64.shape} must match [T, {conv_dim}]")
    total_tokens = int(qkv_f64.shape[0])

    z_f64 = _to_f64_finite(z, "z")
    if z_f64.shape == (total_tokens, value_dim):
        z_f64 = z_f64.reshape(total_tokens, n_v_heads, head_v_dim)
    if z_f64.shape != (total_tokens, n_v_heads, head_v_dim):
        raise GoldenError(f"z shape {z_f64.shape} must match ({total_tokens}, {n_v_heads}, {head_v_dim})")

    g_f64, beta_f64 = gdn_gates_ref(a, b, weights.a_log, weights.dt_bias)

    if isolated_segments is not None:
        if cu_seqlens is not None or initial_state is not None or initial_conv is not None:
            raise GoldenError("isolated_segments cannot be combined with cu_seqlens, initial_state, or initial_conv")
        units = _validate_unit_segments(isolated_segments)
        if sum(sum(u) for u in units) != total_tokens:
            raise GoldenError("isolated_segments total length does not match qkv token count")
        eff_prev = build_isolated_prev_idx(units) if prev_idx is None else prev_idx
        conv_out_f64, _ = conv4_silu_ref(qkv_f64, weights.conv_w, prev_idx=eff_prev)
        q_part = conv_out_f64[:, :key_dim].reshape(total_tokens, n_k_heads, head_k_dim)
        k_part = conv_out_f64[:, key_dim : 2 * key_dim].reshape(total_tokens, n_k_heads, head_k_dim)
        v_part = conv_out_f64[:, 2 * key_dim :].reshape(total_tokens, n_v_heads, head_v_dim)
        core_out_f64, final_state_f64 = _run_isolated_gdn_recurrence(
            q_part,
            k_part,
            v_part,
            g_f64,
            beta_f64,
            units=units,
            n_k_heads=n_k_heads,
            n_v_heads=n_v_heads,
            eps=config.eps,
        )
        final_conv_f64 = np.zeros((len(units), conv_dim, GDN_CONV_HISTORY), dtype=np.float64)
        cursor = 0
        for unit_id, unit in enumerate(units):
            state_seg = qkv_f64[cursor : cursor + unit[0]]
            padded = np.concatenate([np.zeros((GDN_CONV_HISTORY, conv_dim), dtype=np.float64), state_seg], axis=0)
            final_conv_f64[unit_id] = padded[-GDN_CONV_HISTORY:].T
            cursor += sum(unit)
    else:
        conv_out_f64, final_conv_f64 = conv4_silu_ref(
            qkv_f64, weights.conv_w, cu_seqlens=cu_seqlens, prev_idx=prev_idx, initial_conv=initial_conv
        )
        q_part = conv_out_f64[:, :key_dim].reshape(total_tokens, n_k_heads, head_k_dim)
        k_part = conv_out_f64[:, key_dim : 2 * key_dim].reshape(total_tokens, n_k_heads, head_k_dim)
        v_part = conv_out_f64[:, 2 * key_dim :].reshape(total_tokens, n_v_heads, head_v_dim)
        core_out_f64, final_state_f64 = gdn_recurrence_ref(
            q_part,
            k_part,
            v_part,
            g_f64,
            beta_f64,
            n_k_heads=n_k_heads,
            n_v_heads=n_v_heads,
            cu_seqlens=cu_seqlens,
            initial_state=initial_state,
            eps=config.eps,
        )

    out_f64 = rmsnorm_gated_ref(core_out_f64, z_f64, weights.norm_w, gate_kind=config.gate_kind, eps=config.eps)
    return GdnLayerRefResult(
        conv_out_f64=conv_out_f64,
        g_f64=g_f64,
        beta_f64=beta_f64,
        core_out_f64=core_out_f64,
        out_f64=out_f64,
        out_f32=np.ascontiguousarray(out_f64, dtype=np.float32),
        out_bf16=_to_bf16(out_f64),
        final_state_f64=final_state_f64,
        final_state_f32=np.ascontiguousarray(final_state_f64, dtype=np.float32),
        final_conv_f64=final_conv_f64,
        final_conv_f32=np.ascontiguousarray(final_conv_f64, dtype=np.float32),
    )


def apply_partial_rope_f64(
    x: np.ndarray,
    positions: np.ndarray | Sequence[int],
    *,
    rotary_dim: int = ATTN_ROTARY_DIM,
    rope_theta: float = ATTN_ROPE_THETA,
) -> np.ndarray:
    """Apply exact FP64 partial NeoX RoPE on [:rotary_dim], pairing (j, j + rotary_dim // 2)."""
    x_f64 = _to_f64_finite(x, "x")
    if x_f64.ndim != HEAD_TENSOR_NDIM:
        raise GoldenError(f"apply_partial_rope_f64 expects 3D [T, H, HD], got {x_f64.shape}")
    head_dim = int(x_f64.shape[2])
    if rotary_dim <= 0 or rotary_dim > head_dim or (rotary_dim % 2) != 0:
        raise GoldenError(f"rotary_dim ({rotary_dim}) must be even and in (0, {head_dim}]")
    if not math.isfinite(rope_theta) or rope_theta <= 0.0:
        raise GoldenError(f"rope_theta must be positive finite, got {rope_theta!r}")

    pos_f64 = _to_f64_finite(np.asarray(positions), "positions")
    if pos_f64.ndim != 1 or pos_f64.shape[0] != x_f64.shape[0]:
        raise GoldenError(f"positions shape {pos_f64.shape} must match ({x_f64.shape[0]},)")

    half = rotary_dim // 2
    inv_freq = 1.0 / (float(rope_theta) ** (np.arange(0, rotary_dim, 2, dtype=np.float64) / float(rotary_dim)))
    angles = np.outer(pos_f64, inv_freq)
    cos = np.cos(angles)[:, None, :]
    sin = np.sin(angles)[:, None, :]

    out = x_f64.copy()
    x1 = out[:, :, :half].copy()
    x2 = out[:, :, half:rotary_dim].copy()
    out[:, :, :half] = x1 * cos - x2 * sin
    out[:, :, half:rotary_dim] = x2 * cos + x1 * sin
    return np.ascontiguousarray(out)


def _gqa_attention_block_f64(
    q_blk: np.ndarray,
    k_blk: np.ndarray,
    v_blk: np.ndarray,
    *,
    attn_scale: float,
    allowed_mask: np.ndarray | None,
) -> np.ndarray:
    q_len, n_head, head_dim = q_blk.shape
    k_len, n_kv, _ = k_blk.shape
    group_size = n_head // n_kv
    out = np.empty((q_len, n_head, head_dim), dtype=np.float64)
    for kv_h in range(n_kv):
        h_start = kv_h * group_size
        h_end = h_start + group_size
        q_group = np.transpose(q_blk[:, h_start:h_end, :], (1, 0, 2)).reshape(group_size * q_len, head_dim)
        scores = (q_group @ k_blk[:, kv_h, :].T).reshape(group_size, q_len, k_len) * attn_scale
        if allowed_mask is not None:
            scores = np.where(allowed_mask[None, :, :], scores, -np.inf)
        row_max = np.max(scores, axis=-1, keepdims=True)
        shifted = scores - row_max
        if allowed_mask is not None:
            shifted = np.where(allowed_mask[None, :, :], shifted, -np.inf)
        exp_scores = np.exp(shifted)
        probs = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
        ctx = (probs.reshape(group_size * q_len, k_len) @ v_blk[:, kv_h, :]).reshape(group_size, q_len, head_dim)
        out[:, h_start:h_end, :] = np.transpose(ctx, (1, 0, 2))
    return out


def _reshape_kv_tensor(arr: np.ndarray, head_dim: int, label: str) -> np.ndarray:
    arr_f64 = _to_f64_finite(arr, label)
    if arr_f64.ndim == MATRIX_NDIM:
        if arr_f64.shape[1] == 0 or (arr_f64.shape[1] % head_dim) != 0:
            raise GoldenError(f"{label} width {arr_f64.shape[1]} not divisible by head_dim {head_dim}")
        return arr_f64.reshape(arr_f64.shape[0], arr_f64.shape[1] // head_dim, head_dim)
    if arr_f64.ndim == HEAD_TENSOR_NDIM and arr_f64.shape[2] == head_dim:
        return arr_f64
    raise GoldenError(f"{label} shape {arr_f64.shape} incompatible with head_dim={head_dim}")


def _resolve_q_positions(
    positions: np.ndarray,
    t_q: int,
    t_k: int,
    q_positions: np.ndarray | Sequence[int] | None,
    q_row_offsets: np.ndarray | Sequence[int] | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    k_pos = np.asarray(positions, dtype=np.int64)
    if k_pos.ndim != 1 or k_pos.shape[0] != t_k:
        raise GoldenError(f"positions shape {k_pos.shape} must match ({t_k},)")
    offsets: np.ndarray | None = None
    if q_row_offsets is not None:
        offsets = np.asarray(q_row_offsets, dtype=np.int64)
        if offsets.ndim != 1 or offsets.shape[0] != t_q:
            raise GoldenError(f"q_row_offsets shape {offsets.shape} must match ({t_q},)")
        if bool((offsets < 0).any()) or bool((offsets >= t_k).any()):
            raise GoldenError(f"q_row_offsets entries must lie in [0, {t_k - 1}]")
    if q_positions is not None:
        q_pos = np.asarray(q_positions, dtype=np.int64)
        if q_pos.ndim != 1 or q_pos.shape[0] != t_q:
            raise GoldenError(f"q_positions shape {q_pos.shape} must match ({t_q},)")
        return q_pos, offsets
    if offsets is not None:
        return k_pos[offsets], offsets
    if t_q != t_k:
        raise GoldenError("q_positions or q_row_offsets is required when T_q != T_k")
    return k_pos, None


def _resolve_unit_q_segments(  # noqa: PLR0913
    k_segs: np.ndarray,
    *,
    k_start: int,
    k_end: int,
    q_start: int,
    q_end: int,
    offsets: np.ndarray | None,
    unit_id: int,
) -> np.ndarray:
    if offsets is None:
        if (q_end - q_start) != (k_end - k_start):
            raise GoldenError("q_row_offsets is required when isolated_segments has cu_q != cu_k")
        return k_segs
    unit_offsets = offsets[q_start:q_end]
    if bool((unit_offsets < k_start).any()) or bool((unit_offsets >= k_end).any()):
        raise GoldenError(f"q_row_offsets for unit {unit_id} outside [{k_start}, {k_end})")
    return np.asarray(k_segs[unit_offsets - k_start], dtype=np.int32)


def _compute_isolated_fa2_f64(  # noqa: PLR0913
    q_prepped: np.ndarray,
    k_prepped: np.ndarray,
    v_f64: np.ndarray,
    *,
    cu_q_arr: np.ndarray,
    cu_k_arr: np.ndarray,
    units: tuple[tuple[int, ...], ...],
    offsets: np.ndarray | None,
    attn_scale: float,
) -> np.ndarray:
    expected_cu_k = np.concatenate([np.array([0], dtype=np.int32), np.cumsum([sum(u) for u in units], dtype=np.int32)])
    if not np.array_equal(cu_k_arr, expected_cu_k):
        raise GoldenError(f"cu_k {cu_k_arr.tolist()} does not match isolated_segments cumsum {expected_cu_k.tolist()}")

    t_q, n_head, head_dim = q_prepped.shape
    o_pre_gate = np.empty((t_q, n_head, head_dim), dtype=np.float64)
    for unit_id, unit in enumerate(units):
        q_start, q_end = int(cu_q_arr[unit_id]), int(cu_q_arr[unit_id + 1])
        k_start, k_end = int(cu_k_arr[unit_id]), int(cu_k_arr[unit_id + 1])
        if q_start == q_end:
            continue
        k_segs = np.concatenate(
            [
                np.full(unit[0], STATE_SEGMENT, dtype=np.int32),
                *(np.full(q_len, q_idx, dtype=np.int32) for q_idx, q_len in enumerate(unit[1:])),
            ]
        )
        q_segs = _resolve_unit_q_segments(
            k_segs,
            k_start=k_start,
            k_end=k_end,
            q_start=q_start,
            q_end=q_end,
            offsets=offsets,
            unit_id=unit_id,
        )
        allowed = (
            (k_segs[None, :] == STATE_SEGMENT)
            | (q_segs[:, None] == k_segs[None, :])
            | (q_segs[:, None] == STATE_SEGMENT)
        )
        o_pre_gate[q_start:q_end] = _gqa_attention_block_f64(
            q_prepped[q_start:q_end],
            k_prepped[k_start:k_end],
            v_f64[k_start:k_end],
            attn_scale=attn_scale,
            allowed_mask=allowed,
        )
    return o_pre_gate


def _compute_bidir_fa2_f64(  # noqa: PLR0913
    q_prepped: np.ndarray,
    k_prepped: np.ndarray,
    v_f64: np.ndarray,
    *,
    cu_q_arr: np.ndarray,
    cu_k_arr: np.ndarray,
    attn_scale: float,
) -> np.ndarray:
    t_q, n_head, head_dim = q_prepped.shape
    o_pre_gate = np.empty((t_q, n_head, head_dim), dtype=np.float64)
    for seq_idx in range(int(cu_k_arr.size) - 1):
        q_start, q_end = int(cu_q_arr[seq_idx]), int(cu_q_arr[seq_idx + 1])
        k_start, k_end = int(cu_k_arr[seq_idx]), int(cu_k_arr[seq_idx + 1])
        if q_start == q_end:
            continue
        o_pre_gate[q_start:q_end] = _gqa_attention_block_f64(
            q_prepped[q_start:q_end],
            k_prepped[k_start:k_end],
            v_f64[k_start:k_end],
            attn_scale=attn_scale,
            allowed_mask=None,
        )
    return o_pre_gate


def _validate_nonpaged_fa2_inputs(  # noqa: PLR0913
    q_proj: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    q_norm_w: np.ndarray,
    k_norm_w: np.ndarray,
    cu_q: np.ndarray | Sequence[int],
    cu_k: np.ndarray | Sequence[int],
    attn_scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    if not math.isfinite(attn_scale) or attn_scale <= 0.0:
        raise GoldenError(f"attn_scale must be positive finite, got {attn_scale!r}")

    q_norm_f64 = _to_f64_finite(q_norm_w, "q_norm_w")
    k_norm_f64 = _to_f64_finite(k_norm_w, "k_norm_w")
    if q_norm_f64.ndim != 1 or q_norm_f64.shape != k_norm_f64.shape or q_norm_f64.size == 0:
        raise GoldenError(f"q_norm_w {q_norm_f64.shape} and k_norm_w {k_norm_f64.shape} must be matching non-empty 1D")
    head_dim = int(q_norm_f64.shape[0])

    q_proj_f64 = _to_f64_finite(q_proj, "q_proj")
    if q_proj_f64.ndim != MATRIX_NDIM or q_proj_f64.shape[0] == 0 or (q_proj_f64.shape[1] % (2 * head_dim)) != 0:
        raise GoldenError(f"q_proj shape {q_proj_f64.shape} must be [T_q, n_head * 2 * {head_dim}]")
    t_q = int(q_proj_f64.shape[0])
    n_head = int(q_proj_f64.shape[1]) // (2 * head_dim)

    k_f64 = _reshape_kv_tensor(k, head_dim, "k")
    v_f64 = _reshape_kv_tensor(v, head_dim, "v")
    if k_f64.shape != v_f64.shape or k_f64.shape[0] == 0:
        raise GoldenError(f"k shape {k_f64.shape} must match non-empty v shape {v_f64.shape}")
    t_k, n_kv, _ = k_f64.shape
    if n_kv == 0 or (n_head % n_kv) != 0:
        raise GoldenError(f"n_head ({n_head}) must be divisible by n_kv ({n_kv})")

    cu_q_arr = _validate_cu_seqlens(cu_q, t_q, allow_empty_seq=True, name="cu_q")
    cu_k_arr = _validate_cu_seqlens(cu_k, t_k, name="cu_k")
    if cu_q_arr.size != cu_k_arr.size:
        raise GoldenError(f"cu_q length ({cu_q_arr.size}) must match cu_k length ({cu_k_arr.size})")
    return q_proj_f64, k_f64, v_f64, q_norm_f64, k_norm_f64, cu_q_arr, cu_k_arr, n_head


def nonpaged_gated_fa2_ref(  # noqa: PLR0913, PLR0917
    q_proj: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    q_norm_w: np.ndarray,
    k_norm_w: np.ndarray,
    positions: np.ndarray | Sequence[int],
    cu_q: np.ndarray | Sequence[int],
    cu_k: np.ndarray | Sequence[int],
    *,
    isolated_segments: Sequence[Sequence[int]] | None = None,
    q_positions: np.ndarray | Sequence[int] | None = None,
    q_row_offsets: np.ndarray | Sequence[int] | None = None,
    config: NonPagedFa2Config = DEFAULT_NONPAGED_FA2_CONFIG,
) -> GatedFa2RefResult:
    """Compute exact FP64 Qwen3_5Attention prep + non-paged bidirectional/isolated FA2 + o*sigmoid(gate)."""
    q_proj_f64, k_f64, v_f64, q_norm_f64, k_norm_f64, cu_q_arr, cu_k_arr, n_head = _validate_nonpaged_fa2_inputs(
        q_proj,
        k,
        v,
        q_norm_w=q_norm_w,
        k_norm_w=k_norm_w,
        cu_q=cu_q,
        cu_k=cu_k,
        attn_scale=config.attn_scale,
    )
    t_q = int(q_proj_f64.shape[0])
    t_k, _, head_dim = k_f64.shape

    q_pos, offsets = _resolve_q_positions(np.asarray(positions), t_q, t_k, q_positions, q_row_offsets)

    q_and_gate = q_proj_f64.reshape(t_q, n_head, 2, head_dim)
    q_raw = q_and_gate[:, :, 0, :]
    gate = q_and_gate[:, :, 1, :]

    q_normed = rmsnorm(q_raw, q_norm_f64, eps=config.eps, weight_offset=1.0)
    k_normed = rmsnorm(k_f64, k_norm_f64, eps=config.eps, weight_offset=1.0)
    q_prepped = apply_partial_rope_f64(q_normed, q_pos, rotary_dim=config.rotary_dim, rope_theta=config.rope_theta)
    k_prepped = apply_partial_rope_f64(k_normed, positions, rotary_dim=config.rotary_dim, rope_theta=config.rope_theta)

    if isolated_segments is not None:
        units = _validate_unit_segments(isolated_segments)
        o_pre_gate = _compute_isolated_fa2_f64(
            q_prepped,
            k_prepped,
            v_f64,
            cu_q_arr=cu_q_arr,
            cu_k_arr=cu_k_arr,
            units=units,
            offsets=offsets,
            attn_scale=config.attn_scale,
        )
    else:
        o_pre_gate = _compute_bidir_fa2_f64(
            q_prepped,
            k_prepped,
            v_f64,
            cu_q_arr=cu_q_arr,
            cu_k_arr=cu_k_arr,
            attn_scale=config.attn_scale,
        )

    o_gated = np.ascontiguousarray(o_pre_gate * _sigmoid_f64(gate), dtype=np.float64)
    return GatedFa2RefResult(
        q_prepped_f64=np.ascontiguousarray(q_prepped),
        k_prepped_f64=np.ascontiguousarray(k_prepped),
        gate_f64=np.ascontiguousarray(gate),
        o_pre_gate_f64=np.ascontiguousarray(o_pre_gate),
        o_gated_f64=o_gated,
    )


def _sample_asymmetric_gdn_inputs(
    rng: np.random.Generator,
    total_tokens: int,
) -> dict[str, np.ndarray]:
    """Sample BF16/F32 GDN inputs with strong per-head asymmetry to catch mapping and norm bugs."""
    k_head_scales = np.linspace(0.55, 1.85, GDN_N_K_HEADS, dtype=np.float64)
    k_head_bias = np.sin(np.arange(GDN_N_K_HEADS, dtype=np.float64)[:, None] * 1.3 + np.arange(GDN_HEAD_DIM) * 0.17)
    v_head_scales = np.linspace(0.6, 1.9, GDN_N_V_HEADS, dtype=np.float64) * np.where(
        np.arange(GDN_N_V_HEADS) % 2 == 0, 1.0, -0.85
    )

    q_raw = rng.normal(0.0, 0.7, size=(total_tokens, GDN_N_K_HEADS, GDN_HEAD_DIM))
    k_raw = rng.normal(0.0, 0.7, size=(total_tokens, GDN_N_K_HEADS, GDN_HEAD_DIM))
    q_raw = q_raw * k_head_scales[None, :, None] + 0.65 * k_head_bias[None, :, :]
    k_raw = k_raw * k_head_scales[None, ::-1, None] - 0.55 * k_head_bias[None, :, :]

    v_raw = rng.normal(0.0, 0.8, size=(total_tokens, GDN_N_V_HEADS, GDN_HEAD_DIM)) * v_head_scales[None, :, None]
    qkv = np.concatenate(
        [
            q_raw.reshape(total_tokens, GDN_KEY_DIM),
            k_raw.reshape(total_tokens, GDN_KEY_DIM),
            v_raw.reshape(total_tokens, GDN_VALUE_DIM),
        ],
        axis=-1,
    )

    z = rng.normal(0.0, 1.4, size=(total_tokens, GDN_N_V_HEADS, GDN_HEAD_DIM))
    a = rng.normal(-0.5, 1.0, size=(total_tokens, GDN_N_V_HEADS))
    b = rng.normal(0.0, 1.2, size=(total_tokens, GDN_N_V_HEADS))
    conv_w = rng.normal(0.0, 0.45, size=(GDN_CONV_DIM, GDN_CONV_KERNEL))
    conv_w[:, GDN_CONV_KERNEL - 1] += 0.6
    a_log = np.linspace(-3.2, -0.4, GDN_N_V_HEADS, dtype=np.float32) + rng.normal(0.0, 0.15, size=GDN_N_V_HEADS).astype(
        np.float32
    )
    dt_bias = np.linspace(-2.5, 3.5, GDN_N_V_HEADS, dtype=np.float32)
    norm_w = rng.uniform(0.35, 1.45, size=(GDN_HEAD_DIM,))

    return {
        "qkv": _to_bf16(qkv),
        "z": _to_bf16(z),
        "a": _to_bf16(a),
        "b": _to_bf16(b),
        "conv_w": _to_bf16(conv_w),
        "a_log": np.ascontiguousarray(a_log, dtype=np.float32),
        "dt_bias": np.ascontiguousarray(dt_bias, dtype=np.float32),
        "norm_w": _to_bf16(norm_w),
    }


def _weights_from_inputs(inp: dict[str, np.ndarray]) -> GdnLayerWeights:
    return GdnLayerWeights(
        conv_w=inp["conv_w"],
        a_log=inp["a_log"],
        dt_bias=inp["dt_bias"],
        norm_w=inp["norm_w"],
    )


def _build_gdn_seq_fixture(
    rng: np.random.Generator,
    prefix: str,
    total_tokens: int,
    gate_kind: GateKind,
) -> dict[str, np.ndarray]:
    inp = _sample_asymmetric_gdn_inputs(rng, total_tokens)
    res = gdn_layer_ref(
        inp["qkv"],
        inp["z"],
        inp["a"],
        inp["b"],
        _weights_from_inputs(inp),
        config=GdnLayerConfig(gate_kind=gate_kind),
    )
    return {
        f"{prefix}.qkv": inp["qkv"],
        f"{prefix}.z": inp["z"],
        f"{prefix}.a": inp["a"],
        f"{prefix}.b": inp["b"],
        f"{prefix}.conv_w": inp["conv_w"],
        f"{prefix}.a_log": inp["a_log"],
        f"{prefix}.dt_bias": inp["dt_bias"],
        f"{prefix}.norm_w": inp["norm_w"],
        f"{prefix}.conv_out_ref": np.ascontiguousarray(res.conv_out_f64, dtype=np.float32),
        f"{prefix}.g_ref": np.ascontiguousarray(res.g_f64, dtype=np.float32),
        f"{prefix}.beta_ref": np.ascontiguousarray(res.beta_f64, dtype=np.float32),
        f"{prefix}.core_out_ref": np.ascontiguousarray(res.core_out_f64, dtype=np.float32),
        f"{prefix}.out_ref_f32": res.out_f32,
        f"{prefix}.out_ref_bf16": res.out_bf16,
        f"{prefix}.final_state_ref": res.final_state_f32,
        f"{prefix}.final_conv_ref": res.final_conv_f32,
    }


def _build_gdn_varlen_fixture(rng: np.random.Generator) -> dict[str, np.ndarray]:
    lengths = (19, 37, 13)
    cu = np.array([0, 19, 56, 69], dtype=np.int32)
    inp = _sample_asymmetric_gdn_inputs(rng, sum(lengths))
    res = gdn_layer_ref(
        inp["qkv"],
        inp["z"],
        inp["a"],
        inp["b"],
        _weights_from_inputs(inp),
        cu_seqlens=cu,
    )
    prefix = "gdn_varlen_sep"
    return {
        f"{prefix}.qkv": inp["qkv"],
        f"{prefix}.z": inp["z"],
        f"{prefix}.a": inp["a"],
        f"{prefix}.b": inp["b"],
        f"{prefix}.conv_w": inp["conv_w"],
        f"{prefix}.a_log": inp["a_log"],
        f"{prefix}.dt_bias": inp["dt_bias"],
        f"{prefix}.norm_w": inp["norm_w"],
        f"{prefix}.cu_seqlens": cu,
        f"{prefix}.conv_out_ref": np.ascontiguousarray(res.conv_out_f64, dtype=np.float32),
        f"{prefix}.out_ref_f32": res.out_f32,
        f"{prefix}.out_ref_bf16": res.out_bf16,
        f"{prefix}.final_state_ref": res.final_state_f32,
        f"{prefix}.final_conv_ref": res.final_conv_f32,
    }


def _build_gdn_isolated_fixture(rng: np.random.Generator) -> dict[str, np.ndarray]:
    segments = (23, 11, 17, 9)
    units = (segments,)
    prev_idx = build_isolated_prev_idx(units)
    inp = _sample_asymmetric_gdn_inputs(rng, sum(segments))
    res = gdn_layer_ref(
        inp["qkv"],
        inp["z"],
        inp["a"],
        inp["b"],
        _weights_from_inputs(inp),
        prev_idx=prev_idx,
        isolated_segments=units,
    )
    prefix = "gdn_isolated_fork"
    return {
        f"{prefix}.qkv": inp["qkv"],
        f"{prefix}.z": inp["z"],
        f"{prefix}.a": inp["a"],
        f"{prefix}.b": inp["b"],
        f"{prefix}.conv_w": inp["conv_w"],
        f"{prefix}.a_log": inp["a_log"],
        f"{prefix}.dt_bias": inp["dt_bias"],
        f"{prefix}.norm_w": inp["norm_w"],
        f"{prefix}.segments": np.array(segments, dtype=np.int32),
        f"{prefix}.prev_idx": prev_idx,
        f"{prefix}.conv_out_ref": np.ascontiguousarray(res.conv_out_f64, dtype=np.float32),
        f"{prefix}.out_ref_f32": res.out_f32,
        f"{prefix}.out_ref_bf16": res.out_bf16,
        f"{prefix}.state_final_ref": res.final_state_f32,
        f"{prefix}.state_conv_ref": res.final_conv_f32,
    }


def _build_gdn_decode_replay_fixture(rng: np.random.Generator) -> dict[str, np.ndarray]:
    k_cand = 8
    accept_partial = 5
    inp = _sample_asymmetric_gdn_inputs(rng, k_cand + 1)
    init_state = np.ascontiguousarray(
        rng.normal(0.0, 0.15, size=(1, GDN_N_V_HEADS, GDN_HEAD_DIM, GDN_HEAD_DIM)), dtype=np.float32
    )
    init_conv = np.ascontiguousarray(rng.normal(0.0, 0.5, size=(1, GDN_CONV_DIM, GDN_CONV_HISTORY)), dtype=np.float32)

    weights = _weights_from_inputs(inp)
    cand_res = gdn_layer_ref(
        inp["qkv"][:k_cand],
        inp["z"][:k_cand],
        inp["a"][:k_cand],
        inp["b"][:k_cand],
        weights,
        initial_state=init_state,
        initial_conv=init_conv,
    )
    accept5_res = gdn_layer_ref(
        inp["qkv"][:accept_partial],
        inp["z"][:accept_partial],
        inp["a"][:accept_partial],
        inp["b"][:accept_partial],
        weights,
        initial_state=init_state,
        initial_conv=init_conv,
    )
    accept5_next = gdn_layer_ref(
        inp["qkv"][k_cand:],
        inp["z"][k_cand:],
        inp["a"][k_cand:],
        inp["b"][k_cand:],
        weights,
        initial_state=accept5_res.final_state_f64,
        initial_conv=accept5_res.final_conv_f64,
    )
    accept8_next = gdn_layer_ref(
        inp["qkv"][k_cand:],
        inp["z"][k_cand:],
        inp["a"][k_cand:],
        inp["b"][k_cand:],
        weights,
        initial_state=cand_res.final_state_f64,
        initial_conv=cand_res.final_conv_f64,
    )

    prefix = "gdn_decode_replay"
    return {
        f"{prefix}.init_state": init_state[0],
        f"{prefix}.init_conv": init_conv[0],
        f"{prefix}.cand_qkv": np.ascontiguousarray(inp["qkv"][:k_cand]),
        f"{prefix}.cand_z": np.ascontiguousarray(inp["z"][:k_cand]),
        f"{prefix}.cand_a": np.ascontiguousarray(inp["a"][:k_cand]),
        f"{prefix}.cand_b": np.ascontiguousarray(inp["b"][:k_cand]),
        f"{prefix}.next_qkv": np.ascontiguousarray(inp["qkv"][k_cand:]),
        f"{prefix}.next_z": np.ascontiguousarray(inp["z"][k_cand:]),
        f"{prefix}.next_a": np.ascontiguousarray(inp["a"][k_cand:]),
        f"{prefix}.next_b": np.ascontiguousarray(inp["b"][k_cand:]),
        f"{prefix}.conv_w": inp["conv_w"],
        f"{prefix}.a_log": inp["a_log"],
        f"{prefix}.dt_bias": inp["dt_bias"],
        f"{prefix}.norm_w": inp["norm_w"],
        f"{prefix}.cand_out_ref_f32": cand_res.out_f32,
        f"{prefix}.cand_out_ref_bf16": cand_res.out_bf16,
        f"{prefix}.accept5_state_ref": accept5_res.final_state_f32[0],
        f"{prefix}.accept5_conv_ref": accept5_res.final_conv_f32[0],
        f"{prefix}.accept5_next_out_ref_f32": accept5_next.out_f32,
        f"{prefix}.accept5_next_conv_ref": accept5_next.final_conv_f32[0],
        f"{prefix}.accept8_state_ref": cand_res.final_state_f32[0],
        f"{prefix}.accept8_conv_ref": cand_res.final_conv_f32[0],
        f"{prefix}.accept8_next_out_ref_f32": accept8_next.out_f32,
        f"{prefix}.accept8_next_conv_ref": accept8_next.final_conv_f32[0],
    }


def _sample_asymmetric_attn_inputs(
    rng: np.random.Generator,
    total_tokens: int,
) -> dict[str, np.ndarray]:
    """Sample BF16 gated-attention inputs with per-head asymmetry and zero-centered norm weights."""
    q_scales = np.linspace(0.6, 1.8, ATTN_N_HEAD, dtype=np.float64)
    kv_scales = np.linspace(0.7, 1.6, ATTN_N_KV, dtype=np.float64)

    q_part = rng.normal(0.0, 0.85, size=(total_tokens, ATTN_N_HEAD, ATTN_HEAD_DIM)) * q_scales[None, :, None]
    gate_part = rng.normal(0.0, 1.8, size=(total_tokens, ATTN_N_HEAD, ATTN_HEAD_DIM))
    q_proj = np.stack([q_part, gate_part], axis=2).reshape(total_tokens, ATTN_N_HEAD * 2 * ATTN_HEAD_DIM)

    k = rng.normal(0.0, 0.85, size=(total_tokens, ATTN_N_KV, ATTN_HEAD_DIM)) * kv_scales[None, :, None]
    v = rng.normal(0.0, 0.75, size=(total_tokens, ATTN_N_KV, ATTN_HEAD_DIM)) * kv_scales[None, ::-1, None]
    q_norm_w = rng.uniform(-0.6, 0.8, size=(ATTN_HEAD_DIM,))
    k_norm_w = rng.uniform(-0.6, 0.8, size=(ATTN_HEAD_DIM,))
    return {
        "q_proj": _to_bf16(q_proj),
        "k": _to_bf16(k),
        "v": _to_bf16(v),
        "q_norm_w": _to_bf16(q_norm_w),
        "k_norm_w": _to_bf16(k_norm_w),
    }


def _build_attn_bidir_fixture(rng: np.random.Generator) -> dict[str, np.ndarray]:
    lengths = (21, 35, 17)
    cu = np.array([0, 21, 56, 73], dtype=np.int32)
    prune_cu_q = np.array([0, 1, 2, 3], dtype=np.int32)
    prune_offsets = np.array([20, 55, 72], dtype=np.int32)
    positions = np.concatenate([np.arange(n, dtype=np.int32) for n in lengths])

    inp = _sample_asymmetric_attn_inputs(rng, sum(lengths))
    full_res = nonpaged_gated_fa2_ref(
        inp["q_proj"],
        inp["k"],
        inp["v"],
        inp["q_norm_w"],
        inp["k_norm_w"],
        positions,
        cu,
        cu,
    )
    prune_res = nonpaged_gated_fa2_ref(
        np.ascontiguousarray(inp["q_proj"][prune_offsets]),
        inp["k"],
        inp["v"],
        inp["q_norm_w"],
        inp["k_norm_w"],
        positions,
        prune_cu_q,
        cu,
        q_row_offsets=prune_offsets,
    )

    prefix = "attn_bidir_varlen"
    return {
        f"{prefix}.q_proj": inp["q_proj"],
        f"{prefix}.k": inp["k"],
        f"{prefix}.v": inp["v"],
        f"{prefix}.q_norm_w": inp["q_norm_w"],
        f"{prefix}.k_norm_w": inp["k_norm_w"],
        f"{prefix}.positions": positions,
        f"{prefix}.cu_seqlens": cu,
        f"{prefix}.prune_cu_q": prune_cu_q,
        f"{prefix}.prune_q_row_offsets": prune_offsets,
        f"{prefix}.q_prepped_ref": np.ascontiguousarray(full_res.q_prepped_f64, dtype=np.float32),
        f"{prefix}.k_prepped_ref": np.ascontiguousarray(full_res.k_prepped_f64, dtype=np.float32),
        f"{prefix}.o_pre_gate_ref": np.ascontiguousarray(full_res.o_pre_gate_f64, dtype=np.float32),
        f"{prefix}.o_gated_ref": np.ascontiguousarray(full_res.o_gated_f64, dtype=np.float32),
        f"{prefix}.o_prune_last_ref": np.ascontiguousarray(prune_res.o_gated_f64, dtype=np.float32),
    }


def _build_attn_isolated_fixture(rng: np.random.Generator) -> dict[str, np.ndarray]:
    unit0 = (25, 11, 13)
    unit1 = (19, 9, 15, 7)
    units = (unit0, unit1)
    cu_units = np.array([0, sum(unit0), sum(unit0) + sum(unit1)], dtype=np.int32)
    positions = build_isolated_positions(units)
    prune_cu_q = np.array([0, 2, 5], dtype=np.int32)
    prune_offsets = np.array([35, 48, 76, 91, 98], dtype=np.int32)

    inp = _sample_asymmetric_attn_inputs(rng, int(cu_units[-1]))
    full_res = nonpaged_gated_fa2_ref(
        inp["q_proj"],
        inp["k"],
        inp["v"],
        inp["q_norm_w"],
        inp["k_norm_w"],
        positions,
        cu_units,
        cu_units,
        isolated_segments=units,
    )
    prune_res = nonpaged_gated_fa2_ref(
        np.ascontiguousarray(inp["q_proj"][prune_offsets]),
        inp["k"],
        inp["v"],
        inp["q_norm_w"],
        inp["k_norm_w"],
        positions,
        prune_cu_q,
        cu_units,
        isolated_segments=units,
        q_row_offsets=prune_offsets,
    )

    prefix = "attn_isolated"
    return {
        f"{prefix}.q_proj": inp["q_proj"],
        f"{prefix}.k": inp["k"],
        f"{prefix}.v": inp["v"],
        f"{prefix}.q_norm_w": inp["q_norm_w"],
        f"{prefix}.k_norm_w": inp["k_norm_w"],
        f"{prefix}.positions": positions,
        f"{prefix}.cu_units": cu_units,
        f"{prefix}.unit0_segments": np.array(unit0, dtype=np.int32),
        f"{prefix}.unit1_segments": np.array(unit1, dtype=np.int32),
        f"{prefix}.prune_cu_q": prune_cu_q,
        f"{prefix}.prune_q_row_offsets": prune_offsets,
        f"{prefix}.q_prepped_ref": np.ascontiguousarray(full_res.q_prepped_f64, dtype=np.float32),
        f"{prefix}.k_prepped_ref": np.ascontiguousarray(full_res.k_prepped_f64, dtype=np.float32),
        f"{prefix}.o_pre_gate_ref": np.ascontiguousarray(full_res.o_pre_gate_f64, dtype=np.float32),
        f"{prefix}.o_gated_ref": np.ascontiguousarray(full_res.o_gated_f64, dtype=np.float32),
        f"{prefix}.o_prune_last_ref": np.ascontiguousarray(prune_res.o_gated_f64, dtype=np.float32),
    }


def generate_gdn_ref_package(
    output_dir: Path,
    *,
    seed: int = DEFAULT_GDN_SEED,
    repo_id: str = DEFAULT_GDN_REPO_ID,
    revision: str = DEFAULT_GDN_REVISION,
) -> dict[str, Any]:
    """Generate a verified GoldenPackage containing clean-room Phase 11 GDN and gated FA2 oracles."""
    rng = np.random.default_rng(seed)
    tensors: dict[str, np.ndarray] = {}
    tensors.update(_build_gdn_seq_fixture(rng, "gdn_silu_seq", 73, "silu"))
    tensors.update(_build_gdn_seq_fixture(rng, "gdn_sigmoid_seq", 67, "sigmoid"))
    tensors.update(_build_gdn_varlen_fixture(rng))
    tensors.update(_build_gdn_isolated_fixture(rng))
    tensors.update(_build_gdn_decode_replay_fixture(rng))
    tensors.update(_build_attn_bidir_fixture(rng))
    tensors.update(_build_attn_isolated_fixture(rng))
    return write_package(output_dir, tensors, repo_id=repo_id, revision=revision)
