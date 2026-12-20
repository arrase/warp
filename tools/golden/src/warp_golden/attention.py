"""Pure-NumPy FP64/FP32 attention golden oracle and package generator."""

from __future__ import annotations

import json
import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import ml_dtypes  # Registers NumPy's bfloat16 dtype needed by safetensors.numpy.
import numpy as np
from safetensors import SafetensorError, safe_open

from warp_golden.package import (
    MODEL_PREFIX,
    TENSORS_FILENAME,
    GoldenError,
    write_package,
)

DEFAULT_ATTN_REPO_ID = "warp/attention-oracle"
DEFAULT_ATTN_REVISION = "v0.1-s4"
DEFAULT_RMS_NORM_EPS = 1e-6

GEMMA4_NUM_HEADS = 16
GEMMA4_SWA_KV_HEADS = 8
GEMMA4_SWA_HEAD_DIM = 256
GEMMA4_SWA_ROTARY_PAIRS = 128
GEMMA4_SWA_WINDOW = 1024
GEMMA4_SLIDING_ROPE_THETA = 10000.0

GEMMA4_GLOBAL_12B_KV_HEADS = 1
GEMMA4_GLOBAL_26B_KV_HEADS = 2
GEMMA4_GLOBAL_HEAD_DIM = 512
GEMMA4_GLOBAL_ROTARY_PAIRS = 64
GEMMA4_FULL_ROPE_THETA = 1000000.0

GEMMA4_REAL_SWA_LAYER = 0
GEMMA4_REAL_GLOBAL_LAYERS: tuple[int, ...] = (5, 47)

MATRIX_NDIM = 2
HEAD_TENSOR_NDIM = 3

WARP_MAGIC = b"WARPFILE"
WARP_VERSION = 1
WARP_HEADER_SIZE = 65536
WARP_MAX_SECTIONS = 511
WARP_MAX_INDEX_BYTES = 64 * 1024 * 1024
WARP_FILE_HEADER_STRUCT = struct.Struct("<8sIIQIIQ32s56s")
WARP_SECTION_ENTRY_STRUCT = struct.Struct("<48sQQQII32s16s")
WARP_CODEC_TO_DTYPE: dict[str, np.dtype[Any]] = {
    "BF16": np.dtype(ml_dtypes.bfloat16),
    "F16": np.dtype(np.float16),
    "F32": np.dtype(np.float32),
}


@dataclass(frozen=True, slots=True)
class _CausalFixtureSpec:
    prefix: str
    q_len: int
    kv_len: int
    q_offset: int
    n_head: int
    n_kv: int
    head_dim: int
    attn_scale: float
    window_size: int
    k_std: float


@dataclass(frozen=True, slots=True)
class _KeqVFixtureSpec:
    prefix: str
    seq_len: int
    n_head: int
    n_kv: int
    head_dim: int
    rotary_pairs: int
    rope_theta: float
    attn_scale: float


_SYNTHETIC_CAUSAL_SPECS: tuple[_CausalFixtureSpec, ...] = (
    _CausalFixtureSpec(
        prefix="syn_hd64_causal",
        q_len=96,
        kv_len=96,
        q_offset=0,
        n_head=8,
        n_kv=2,
        head_dim=64,
        attn_scale=1.0 / math.sqrt(64.0),
        window_size=0,
        k_std=1.0,
    ),
    _CausalFixtureSpec(
        prefix="syn_hd128_causal",
        q_len=113,
        kv_len=113,
        q_offset=0,
        n_head=8,
        n_kv=4,
        head_dim=128,
        attn_scale=1.0 / math.sqrt(128.0),
        window_size=0,
        k_std=1.0,
    ),
    _CausalFixtureSpec(
        prefix="syn_hd256_swa",
        q_len=1152,
        kv_len=1152,
        q_offset=0,
        n_head=GEMMA4_NUM_HEADS,
        n_kv=GEMMA4_SWA_KV_HEADS,
        head_dim=GEMMA4_SWA_HEAD_DIM,
        attn_scale=1.0,
        window_size=GEMMA4_SWA_WINDOW,
        k_std=1.0 / math.sqrt(float(GEMMA4_SWA_HEAD_DIM)),
    ),
    _CausalFixtureSpec(
        prefix="syn_hd256_swa_chunked",
        q_len=96,
        kv_len=1176,
        q_offset=1080,
        n_head=GEMMA4_NUM_HEADS,
        n_kv=GEMMA4_SWA_KV_HEADS,
        head_dim=GEMMA4_SWA_HEAD_DIM,
        attn_scale=1.0,
        window_size=GEMMA4_SWA_WINDOW,
        k_std=1.0 / math.sqrt(float(GEMMA4_SWA_HEAD_DIM)),
    ),
    _CausalFixtureSpec(
        prefix="syn_hd512_nokv_eq",
        q_len=65,
        kv_len=65,
        q_offset=0,
        n_head=4,
        n_kv=1,
        head_dim=GEMMA4_GLOBAL_HEAD_DIM,
        attn_scale=1.0,
        window_size=0,
        k_std=1.0 / math.sqrt(float(GEMMA4_GLOBAL_HEAD_DIM)),
    ),
)

_KEQV_K_NORM_LOW = 0.02
_KEQV_K_NORM_HIGH = 0.06
_EXTREME_SEQ_LEN = 64
_EXTREME_NOISE_STD = 200.0
_EXTREME_NEG_LOGIT = 12000.0
_EXTREME_POS_PEAK = 22000.0

_SYNTHETIC_KEQV_SPECS: tuple[_KeqVFixtureSpec, ...] = (
    _KeqVFixtureSpec(
        prefix="syn_hd512_keqv_12b",
        seq_len=129,
        n_head=GEMMA4_NUM_HEADS,
        n_kv=GEMMA4_GLOBAL_12B_KV_HEADS,
        head_dim=GEMMA4_GLOBAL_HEAD_DIM,
        rotary_pairs=GEMMA4_GLOBAL_ROTARY_PAIRS,
        rope_theta=GEMMA4_FULL_ROPE_THETA,
        attn_scale=1.0,
    ),
    _KeqVFixtureSpec(
        prefix="syn_hd512_keqv_26b",
        seq_len=129,
        n_head=GEMMA4_NUM_HEADS,
        n_kv=GEMMA4_GLOBAL_26B_KV_HEADS,
        head_dim=GEMMA4_GLOBAL_HEAD_DIM,
        rotary_pairs=GEMMA4_GLOBAL_ROTARY_PAIRS,
        rope_theta=GEMMA4_FULL_ROPE_THETA,
        attn_scale=1.0,
    ),
)


def _validate_positive_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0.0:
        raise GoldenError(f"{name} must be a positive finite number, got {value!r}")
    return float(value)


def _validate_non_negative_int(value: int, name: str) -> int:
    if type(value) is not int or value < 0:
        raise GoldenError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def _validate_positive_int(value: int, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise GoldenError(f"{name} must be a positive integer, got {value!r}")
    return value


def _to_bf16(arr: np.ndarray) -> np.ndarray:
    return np.asarray(arr, dtype=ml_dtypes.bfloat16)


def rms_norm_f64(
    x: np.ndarray,
    weight: np.ndarray | None,
    eps: float = DEFAULT_RMS_NORM_EPS,
) -> np.ndarray:
    """Compute exact FP64 RMSNorm (direct * weight when weighted, unweighted v_norm when None)."""
    eps_f64 = _validate_positive_float(eps, "eps")
    x_f64 = np.asarray(x, dtype=np.float64)
    if x_f64.ndim < 1 or x_f64.shape[-1] == 0:
        raise GoldenError(f"rms_norm_f64 input must have ndim >= 1 and non-zero last dim, got {x_f64.shape}")

    mean_sq = np.mean(x_f64 * x_f64, axis=-1, keepdims=True)
    inv_rms = 1.0 / np.sqrt(mean_sq + eps_f64)
    normed = x_f64 * inv_rms
    if weight is not None:
        w_f64 = np.asarray(weight, dtype=np.float64)
        if w_f64.ndim != 1 or w_f64.shape[0] != x_f64.shape[-1]:
            raise GoldenError(f"rms_norm_f64 weight shape {w_f64.shape} incompatible with last dim {x_f64.shape[-1]}")
        normed = normed * w_f64
    return np.asarray(normed, dtype=np.float64)


def apply_rope_neox_f64(
    x: np.ndarray,
    positions: np.ndarray | Sequence[int],
    *,
    head_dim: int,
    rotary_pairs: int,
    rope_theta: float,
) -> np.ndarray:
    """Apply exact FP64 NeoX rotate_half RoPE/p-RoPE leaving unrotated channels bit-identical."""
    hd = _validate_positive_int(head_dim, "head_dim")
    if hd % 2 != 0:
        raise GoldenError(f"head_dim must be even, got {hd}")
    rp = _validate_non_negative_int(rotary_pairs, "rotary_pairs")
    half_dim = hd // 2
    if rp > half_dim:
        raise GoldenError(f"rotary_pairs ({rp}) exceeds head_dim // 2 ({half_dim})")
    theta = _validate_positive_float(rope_theta, "rope_theta")

    out = np.array(x, dtype=np.float64, copy=True)
    if out.ndim != HEAD_TENSOR_NDIM or out.shape[2] != hd:
        raise GoldenError(f"apply_rope_neox_f64 expects shape [seq, n_heads, {hd}], got {out.shape}")

    pos_f64 = np.asarray(positions, dtype=np.float64)
    if pos_f64.ndim != 1 or pos_f64.shape[0] != out.shape[0]:
        raise GoldenError(f"positions shape {pos_f64.shape} must match seq_len ({out.shape[0]},)")
    if not bool(np.isfinite(pos_f64).all()):
        raise GoldenError("positions must contain only finite values")

    if rp == 0:
        return out

    freq_idx = np.arange(rp, dtype=np.float64)
    inv_freq = theta ** (-2.0 * freq_idx / float(hd))
    angles = np.outer(pos_f64, inv_freq)
    cos = np.cos(angles)[:, None, :]
    sin = np.sin(angles)[:, None, :]

    x1 = out[:, :, :rp].copy()
    x2 = out[:, :, half_dim : half_dim + rp].copy()
    out[:, :, :rp] = x1 * cos - x2 * sin
    out[:, :, half_dim : half_dim + rp] = x2 * cos + x1 * sin
    return out


def _validate_attention_inputs(  # noqa: PLR0913
    q_f64: np.ndarray,
    k_f64: np.ndarray,
    v_f64: np.ndarray,
    *,
    attn_scale: float,
    q_offset: int,
    window_size: int,
) -> tuple[float, int, int]:
    scale = _validate_positive_float(attn_scale, "attn_scale")
    offset = _validate_non_negative_int(q_offset, "q_offset")
    window = _validate_non_negative_int(window_size, "window_size")

    if q_f64.ndim != HEAD_TENSOR_NDIM or k_f64.ndim != HEAD_TENSOR_NDIM or v_f64.ndim != HEAD_TENSOR_NDIM:
        raise GoldenError(f"q, k, v must be 3D [seq, heads, head_dim], got {q_f64.shape}, {k_f64.shape}, {v_f64.shape}")
    if k_f64.shape != v_f64.shape:
        raise GoldenError(f"k shape {k_f64.shape} must match v shape {v_f64.shape}")
    q_len, n_head, head_dim = q_f64.shape
    kv_len, n_kv, k_head_dim = k_f64.shape
    if min(q_len, n_head, head_dim, kv_len, n_kv) <= 0:
        raise GoldenError(f"q, k, v dimensions must be positive, got {q_f64.shape} and {k_f64.shape}")
    if head_dim != k_head_dim:
        raise GoldenError(f"q head_dim ({head_dim}) must match k head_dim ({k_head_dim})")
    if n_head % n_kv != 0:
        raise GoldenError(f"n_head ({n_head}) must be divisible by n_kv ({n_kv})")
    if kv_len < offset + q_len:
        raise GoldenError(f"kv_len ({kv_len}) must be >= q_offset + q_len ({offset + q_len})")
    return scale, offset, window


def attention_ref_f64(  # noqa: PLR0913
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    attn_scale: float = 1.0,
    q_offset: int = 0,
    window_size: int = 0,
) -> np.ndarray:
    """Compute exact FP64 causal / SWA GQA attention with numerically stable softmax."""
    q_f64 = np.asarray(q, dtype=np.float64)
    k_f64 = np.asarray(k, dtype=np.float64)
    v_f64 = np.asarray(v, dtype=np.float64)
    scale, offset, window = _validate_attention_inputs(
        q_f64,
        k_f64,
        v_f64,
        attn_scale=attn_scale,
        q_offset=q_offset,
        window_size=window_size,
    )

    q_len, n_head, head_dim = q_f64.shape
    kv_len, n_kv, _ = k_f64.shape
    group_size = n_head // n_kv

    q_pos = np.arange(offset, offset + q_len, dtype=np.int64)[:, None]
    k_pos = np.arange(kv_len, dtype=np.int64)[None, :]
    mask = k_pos <= q_pos
    if window > 0:
        mask &= (q_pos - k_pos) < window

    out = np.empty((q_len, n_head, head_dim), dtype=np.float64)
    for kv_h in range(n_kv):
        h_start = kv_h * group_size
        h_end = h_start + group_size
        q_group = np.transpose(q_f64[:, h_start:h_end, :], (1, 0, 2)).reshape(group_size * q_len, head_dim)
        scores = (q_group @ k_f64[:, kv_h, :].T).reshape(group_size, q_len, kv_len) * scale
        masked = np.where(mask[None, :, :], scores, -np.inf)
        row_max = np.max(masked, axis=-1, keepdims=True)
        shifted = np.where(mask[None, :, :], scores - row_max, -np.inf)
        exp_scores = np.exp(shifted)
        probs = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
        ctx = (probs.reshape(group_size * q_len, kv_len) @ v_f64[:, kv_h, :]).reshape(group_size, q_len, head_dim)
        out[:, h_start:h_end, :] = np.transpose(ctx, (1, 0, 2))
    return out


def attention_k_eq_v_ref_f64(  # noqa: PLR0913
    q: np.ndarray,
    v_cached: np.ndarray,
    k_norm_w: np.ndarray,
    *,
    kv_positions: np.ndarray | Sequence[int],
    rotary_pairs: int,
    rope_theta: float,
    attn_scale: float = 1.0,
    q_offset: int = 0,
) -> np.ndarray:
    """Compute exact FP64 k_eq_v attention deriving K = RoPE(V_cached * k_norm_w)."""
    v_f64 = np.asarray(v_cached, dtype=np.float64)
    if v_f64.ndim != HEAD_TENSOR_NDIM:
        raise GoldenError(f"v_cached must be 3D [kv_len, n_kv, head_dim], got {v_f64.shape}")
    head_dim = int(v_f64.shape[2])

    w_f64 = np.asarray(k_norm_w, dtype=np.float64)
    if w_f64.ndim != 1 or w_f64.shape[0] != head_dim:
        raise GoldenError(f"k_norm_w shape {w_f64.shape} must match head_dim ({head_dim},)")

    k_rot = apply_rope_neox_f64(
        v_f64 * w_f64,
        kv_positions,
        head_dim=head_dim,
        rotary_pairs=rotary_pairs,
        rope_theta=rope_theta,
    )
    return attention_ref_f64(q, k_rot, v_f64, attn_scale=attn_scale, q_offset=q_offset, window_size=0)


def _read_warp_sections(handle: BinaryIO, warp_path: Path) -> dict[str, tuple[int, int]]:
    actual_file_size = warp_path.stat().st_size
    header_bytes = handle.read(WARP_FILE_HEADER_STRUCT.size)
    if len(header_bytes) != WARP_FILE_HEADER_STRUCT.size:
        raise GoldenError(f"{warp_path}: truncated .warp header")

    magic, version, _, _, section_count, _, file_size, _, _ = WARP_FILE_HEADER_STRUCT.unpack(header_bytes)
    if magic != WARP_MAGIC or version != WARP_VERSION or not (1 <= section_count <= WARP_MAX_SECTIONS):
        raise GoldenError(f"{warp_path}: invalid .warp v1 header")
    if actual_file_size < WARP_HEADER_SIZE or file_size != actual_file_size:
        raise GoldenError(f"{warp_path}: invalid .warp file size ({actual_file_size} vs header {file_size})")

    table_size = section_count * WARP_SECTION_ENTRY_STRUCT.size
    table_bytes = handle.read(table_size)
    if len(table_bytes) != table_size:
        raise GoldenError(f"{warp_path}: truncated .warp section table")

    sections: dict[str, tuple[int, int]] = {}
    for raw_name, offset, size, _, _, _, _, _ in WARP_SECTION_ENTRY_STRUCT.iter_unpack(table_bytes):
        name = raw_name.split(b"\x00", 1)[0].decode("utf-8", errors="replace")
        if offset < WARP_HEADER_SIZE or size == 0 or offset + size > actual_file_size:
            raise GoldenError(f"{warp_path}: section '{name}' range [{offset}, {offset + size}) out of bounds")
        sections[name] = (int(offset), int(size))
    return sections


def _parse_warp_tensor_index(
    handle: BinaryIO,
    sections: dict[str, tuple[int, int]],
    warp_path: Path,
) -> dict[str, dict[str, Any]]:
    index_range = sections.get("tensors.index")
    if index_range is None:
        raise GoldenError(f"{warp_path}: missing 'tensors.index' section")
    offset, size = index_range
    if size > WARP_MAX_INDEX_BYTES:
        raise GoldenError(f"{warp_path}: tensors.index section too large ({size} bytes)")

    handle.seek(offset)
    raw = handle.read(size)
    if len(raw) != size:
        raise GoldenError(f"{warp_path}: truncated 'tensors.index' section")
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GoldenError(f"{warp_path}: failed to parse 'tensors.index': {exc}") from exc

    raw_tensors = doc.get("tensors") if isinstance(doc, dict) else None
    if not isinstance(raw_tensors, list) or not raw_tensors:
        raise GoldenError(f"{warp_path}: 'tensors.index' must contain a non-empty 'tensors' list")

    by_name: dict[str, dict[str, Any]] = {}
    for entry in raw_tensors:
        if isinstance(entry, dict) and isinstance(entry.get("name"), str):
            by_name[entry["name"]] = entry
    return by_name


def _read_single_warp_tensor(
    handle: BinaryIO,
    desc: dict[str, Any],
    sections: dict[str, tuple[int, int]],
    warp_path: Path,
) -> np.ndarray:
    name = str(desc["name"])
    section_name = desc.get("section")
    if not isinstance(section_name, str) or section_name not in sections:
        raise GoldenError(f"{warp_path}: tensor '{name}' references missing section {section_name!r}")

    codec = desc.get("codec")
    if not isinstance(codec, str) or codec not in WARP_CODEC_TO_DTYPE:
        raise GoldenError(f"{warp_path}: tensor '{name}' has unsupported codec {codec!r}")
    dtype = WARP_CODEC_TO_DTYPE[codec]

    shape = desc.get("shape")
    if not isinstance(shape, list) or not shape or any(type(d) is not int or d <= 0 for d in shape):
        raise GoldenError(f"{warp_path}: tensor '{name}' has invalid shape {shape!r}")

    data_offset = desc.get("data_offset")
    data_size = desc.get("data_size")
    if type(data_offset) is not int or type(data_size) is not int or data_offset < 0 or data_size <= 0:
        raise GoldenError(f"{warp_path}: tensor '{name}' has invalid data_offset/data_size")

    expected_bytes = math.prod(shape) * dtype.itemsize
    if data_size != expected_bytes:
        raise GoldenError(f"{warp_path}: tensor '{name}' data_size ({data_size}) != expected ({expected_bytes})")

    sec_offset, sec_size = sections[section_name]
    if data_offset + data_size > sec_size:
        raise GoldenError(f"{warp_path}: tensor '{name}' exceeds section '{section_name}' bounds")

    handle.seek(sec_offset + data_offset)
    payload = handle.read(data_size)
    if len(payload) != data_size:
        raise GoldenError(f"{warp_path}: truncated payload for tensor '{name}'")

    arr = np.frombuffer(payload, dtype=dtype).reshape(tuple(shape)).copy()
    if not bool(np.isfinite(arr).all()):
        raise GoldenError(f"{warp_path}: tensor '{name}' contains non-finite values")
    return arr


def _read_warp_tensors(warp_path: Path, tensor_names: Sequence[str]) -> dict[str, np.ndarray]:
    if not warp_path.is_file():
        raise GoldenError(f"missing .warp file: {warp_path}")
    with warp_path.open("rb") as handle:
        sections = _read_warp_sections(handle, warp_path)
        by_name = _parse_warp_tensor_index(handle, sections, warp_path)
        loaded: dict[str, np.ndarray] = {}
        for name in tensor_names:
            desc = by_name.get(name)
            if desc is None:
                raise GoldenError(f"{warp_path}: missing tensor '{name}' in tensors.index")
            loaded[name] = _read_single_warp_tensor(handle, desc, sections, warp_path)
        return loaded


def _build_causal_fixture(rng: np.random.Generator, spec: _CausalFixtureSpec) -> dict[str, np.ndarray]:
    q_bf16 = _to_bf16(rng.normal(0.0, 1.0, size=(spec.q_len, spec.n_head, spec.head_dim)))
    k_bf16 = _to_bf16(rng.normal(0.0, spec.k_std, size=(spec.kv_len, spec.n_kv, spec.head_dim)))
    v_bf16 = _to_bf16(rng.normal(0.0, 0.5, size=(spec.kv_len, spec.n_kv, spec.head_dim)))
    o_ref = attention_ref_f64(
        q_bf16,
        k_bf16,
        v_bf16,
        attn_scale=spec.attn_scale,
        q_offset=spec.q_offset,
        window_size=spec.window_size,
    ).astype(np.float32)
    return {
        f"{spec.prefix}.q": q_bf16,
        f"{spec.prefix}.k": k_bf16,
        f"{spec.prefix}.v": v_bf16,
        f"{spec.prefix}.o_ref": o_ref,
    }


def _build_keqv_fixture(rng: np.random.Generator, spec: _KeqVFixtureSpec) -> dict[str, np.ndarray]:
    q_bf16 = _to_bf16(rng.normal(0.0, 1.0, size=(spec.seq_len, spec.n_head, spec.head_dim)))
    v_raw = rng.uniform(-1.0, 1.0, size=(spec.seq_len, spec.n_kv, spec.head_dim))
    v_bf16 = _to_bf16(rms_norm_f64(v_raw, None))
    k_norm_bf16 = _to_bf16(rng.uniform(_KEQV_K_NORM_LOW, _KEQV_K_NORM_HIGH, size=(spec.head_dim,)))
    positions = np.arange(spec.seq_len, dtype=np.int64)
    o_ref = attention_k_eq_v_ref_f64(
        q_bf16,
        v_bf16,
        k_norm_bf16,
        kv_positions=positions,
        rotary_pairs=spec.rotary_pairs,
        rope_theta=spec.rope_theta,
        attn_scale=spec.attn_scale,
        q_offset=0,
    ).astype(np.float32)
    return {
        f"{spec.prefix}.q": q_bf16,
        f"{spec.prefix}.v": v_bf16,
        f"{spec.prefix}.k_norm": k_norm_bf16,
        f"{spec.prefix}.o_ref": o_ref,
    }


def _build_extreme_keqv_fixture(rng: np.random.Generator) -> dict[str, np.ndarray]:
    seq = _EXTREME_SEQ_LEN
    n_head = GEMMA4_NUM_HEADS
    n_kv = GEMMA4_GLOBAL_12B_KV_HEADS
    hd = GEMMA4_GLOBAL_HEAD_DIM
    positions = np.arange(seq, dtype=np.int64)

    v_bf16 = _to_bf16(rng.normal(0.0, 1.0, size=(seq, n_kv, hd)))
    k_norm_bf16 = _to_bf16(rng.uniform(0.5, 1.5, size=(hd,)))
    k_f64 = apply_rope_neox_f64(
        v_bf16.astype(np.float64) * k_norm_bf16.astype(np.float64),
        positions,
        head_dim=hd,
        rotary_pairs=GEMMA4_GLOBAL_ROTARY_PAIRS,
        rope_theta=GEMMA4_FULL_ROPE_THETA,
    )

    # Row 0 has an all-negative logit (~ -1.2e4) to catch m=0 softmax init bugs; rows 1..seq-1
    # span <= -1e4 to >= +2e4 with a well-separated pseudo-random causal peak for BF16 stability.
    q_f64 = rng.normal(0.0, _EXTREME_NOISE_STD, size=(seq, n_head, hd))
    k0 = k_f64[0, 0]
    q_f64[0, :] = -(_EXTREME_NEG_LOGIT / float(np.dot(k0, k0))) * k0
    for t in range(1, seq):
        for h in range(n_head):
            target = (t * 7 + h * 3) % (t + 1)
            k_vec = k_f64[target, 0]
            q_f64[t, h] += (_EXTREME_POS_PEAK / float(np.dot(k_vec, k_vec))) * k_vec

    q_bf16 = _to_bf16(q_f64)
    o_ref = attention_k_eq_v_ref_f64(
        q_bf16,
        v_bf16,
        k_norm_bf16,
        kv_positions=positions,
        rotary_pairs=GEMMA4_GLOBAL_ROTARY_PAIRS,
        rope_theta=GEMMA4_FULL_ROPE_THETA,
        attn_scale=1.0,
        q_offset=0,
    ).astype(np.float32)
    return {
        "syn_hd512_extreme.q": q_bf16,
        "syn_hd512_extreme.v": v_bf16,
        "syn_hd512_extreme.k_norm": k_norm_bf16,
        "syn_hd512_extreme.o_ref": o_ref,
    }


def _build_synthetic_attention_tensors(seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    tensors: dict[str, np.ndarray] = {}
    for causal_spec in _SYNTHETIC_CAUSAL_SPECS:
        tensors.update(_build_causal_fixture(rng, causal_spec))
    for keqv_spec in _SYNTHETIC_KEQV_SPECS:
        tensors.update(_build_keqv_fixture(rng, keqv_spec))
    tensors.update(_build_extreme_keqv_fixture(rng))
    return tensors


def _validate_norm_weight(arr: np.ndarray, name: str, expected_dim: int) -> np.ndarray:
    if arr.shape != (expected_dim,):
        raise GoldenError(f"norm weight '{name}' shape {arr.shape} != expected ({expected_dim},)")
    return _to_bf16(arr)


def _validate_projection_matrix(arr: np.ndarray, name: str, expected_width: int) -> np.ndarray:
    if arr.ndim != MATRIX_NDIM or arr.shape[0] <= 0 or arr.shape[1] != expected_width:
        raise GoldenError(f"activation tensor '{name}' shape {arr.shape} incompatible with width {expected_width}")
    return arr


def _prep_real_swa_f64(
    qkv: np.ndarray,
    q_norm_w: np.ndarray,
    k_norm_w: np.ndarray,
    positions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    seq_len = int(qkv.shape[0])
    q_width = GEMMA4_NUM_HEADS * GEMMA4_SWA_HEAD_DIM
    kv_width = GEMMA4_SWA_KV_HEADS * GEMMA4_SWA_HEAD_DIM

    q_raw = qkv[:, :q_width].reshape(seq_len, GEMMA4_NUM_HEADS, GEMMA4_SWA_HEAD_DIM)
    k_raw = qkv[:, q_width : q_width + kv_width].reshape(seq_len, GEMMA4_SWA_KV_HEADS, GEMMA4_SWA_HEAD_DIM)
    v_raw = qkv[:, q_width + kv_width :].reshape(seq_len, GEMMA4_SWA_KV_HEADS, GEMMA4_SWA_HEAD_DIM)

    q_f64 = apply_rope_neox_f64(
        rms_norm_f64(q_raw, q_norm_w, DEFAULT_RMS_NORM_EPS),
        positions,
        head_dim=GEMMA4_SWA_HEAD_DIM,
        rotary_pairs=GEMMA4_SWA_ROTARY_PAIRS,
        rope_theta=GEMMA4_SLIDING_ROPE_THETA,
    )
    k_f64 = apply_rope_neox_f64(
        rms_norm_f64(k_raw, k_norm_w, DEFAULT_RMS_NORM_EPS),
        positions,
        head_dim=GEMMA4_SWA_HEAD_DIM,
        rotary_pairs=GEMMA4_SWA_ROTARY_PAIRS,
        rope_theta=GEMMA4_SLIDING_ROPE_THETA,
    )
    v_f64 = rms_norm_f64(v_raw, None, DEFAULT_RMS_NORM_EPS)
    return q_f64, k_f64, v_f64


def _build_real_swa_layer_tensors(
    qkv_ref: np.ndarray,
    q_norm_w: np.ndarray,
    k_norm_w: np.ndarray,
) -> dict[str, np.ndarray]:
    q_width = GEMMA4_NUM_HEADS * GEMMA4_SWA_HEAD_DIM
    kv_width = GEMMA4_SWA_KV_HEADS * GEMMA4_SWA_HEAD_DIM
    _validate_projection_matrix(qkv_ref, f"layers.{GEMMA4_REAL_SWA_LAYER}.qkv_ref", q_width + 2 * kv_width)
    positions = np.arange(int(qkv_ref.shape[0]), dtype=np.int64)

    q_f64, k_f64, v_f64 = _prep_real_swa_f64(qkv_ref, q_norm_w, k_norm_w, positions)
    o_ref_f32 = attention_ref_f64(
        q_f64,
        k_f64,
        v_f64,
        attn_scale=1.0,
        q_offset=0,
        window_size=GEMMA4_SWA_WINDOW,
    ).astype(np.float32)

    qkv_bf16 = _to_bf16(qkv_ref)
    q_bf16_f64, k_bf16_f64, v_bf16_f64 = _prep_real_swa_f64(qkv_bf16, q_norm_w, k_norm_w, positions)
    q_bf16 = _to_bf16(q_bf16_f64)
    k_bf16 = _to_bf16(k_bf16_f64)
    v_bf16 = _to_bf16(v_bf16_f64)
    o_ref_bf16in_f32 = attention_ref_f64(
        q_bf16,
        k_bf16,
        v_bf16,
        attn_scale=1.0,
        q_offset=0,
        window_size=GEMMA4_SWA_WINDOW,
    ).astype(np.float32)

    prefix = f"l{GEMMA4_REAL_SWA_LAYER}"
    return {
        f"{prefix}.qkv_bf16": qkv_bf16,
        f"{prefix}.q_norm": q_norm_w,
        f"{prefix}.k_norm": k_norm_w,
        f"{prefix}.q_bf16": q_bf16,
        f"{prefix}.k_bf16": k_bf16,
        f"{prefix}.v_bf16": v_bf16,
        f"{prefix}.o_ref_f32": o_ref_f32,
        f"{prefix}.o_ref_bf16in_f32": o_ref_bf16in_f32,
    }


def _prep_real_global_f64(
    qk: np.ndarray,
    q_norm_w: np.ndarray,
    positions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    seq_len = int(qk.shape[0])
    q_width = GEMMA4_NUM_HEADS * GEMMA4_GLOBAL_HEAD_DIM

    q_raw = qk[:, :q_width].reshape(seq_len, GEMMA4_NUM_HEADS, GEMMA4_GLOBAL_HEAD_DIM)
    kv_raw = qk[:, q_width:].reshape(seq_len, GEMMA4_GLOBAL_12B_KV_HEADS, GEMMA4_GLOBAL_HEAD_DIM)

    q_f64 = apply_rope_neox_f64(
        rms_norm_f64(q_raw, q_norm_w, DEFAULT_RMS_NORM_EPS),
        positions,
        head_dim=GEMMA4_GLOBAL_HEAD_DIM,
        rotary_pairs=GEMMA4_GLOBAL_ROTARY_PAIRS,
        rope_theta=GEMMA4_FULL_ROPE_THETA,
    )
    v_f64 = rms_norm_f64(kv_raw, None, DEFAULT_RMS_NORM_EPS)
    return q_f64, v_f64


def _build_real_global_layer_tensors(
    layer_idx: int,
    qk_ref: np.ndarray,
    q_norm_w: np.ndarray,
    k_norm_w: np.ndarray,
) -> dict[str, np.ndarray]:
    q_width = GEMMA4_NUM_HEADS * GEMMA4_GLOBAL_HEAD_DIM
    kv_width = GEMMA4_GLOBAL_12B_KV_HEADS * GEMMA4_GLOBAL_HEAD_DIM
    _validate_projection_matrix(qk_ref, f"layers.{layer_idx}.qk_ref", q_width + kv_width)
    positions = np.arange(int(qk_ref.shape[0]), dtype=np.int64)

    q_f64, v_f64 = _prep_real_global_f64(qk_ref, q_norm_w, positions)
    o_ref_f32 = attention_k_eq_v_ref_f64(
        q_f64,
        v_f64,
        k_norm_w,
        kv_positions=positions,
        rotary_pairs=GEMMA4_GLOBAL_ROTARY_PAIRS,
        rope_theta=GEMMA4_FULL_ROPE_THETA,
        attn_scale=1.0,
        q_offset=0,
    ).astype(np.float32)

    qk_bf16 = _to_bf16(qk_ref)
    q_bf16_f64, v_bf16_f64 = _prep_real_global_f64(qk_bf16, q_norm_w, positions)
    q_bf16 = _to_bf16(q_bf16_f64)
    v_bf16 = _to_bf16(v_bf16_f64)
    o_ref_bf16in_f32 = attention_k_eq_v_ref_f64(
        q_bf16,
        v_bf16,
        k_norm_w,
        kv_positions=positions,
        rotary_pairs=GEMMA4_GLOBAL_ROTARY_PAIRS,
        rope_theta=GEMMA4_FULL_ROPE_THETA,
        attn_scale=1.0,
        q_offset=0,
    ).astype(np.float32)

    prefix = f"l{layer_idx}"
    return {
        f"{prefix}.qk_bf16": qk_bf16,
        f"{prefix}.q_norm": q_norm_w,
        f"{prefix}.k_norm": k_norm_w,
        f"{prefix}.q_bf16": q_bf16,
        f"{prefix}.v_bf16": v_bf16,
        f"{prefix}.o_ref_f32": o_ref_f32,
        f"{prefix}.o_ref_bf16in_f32": o_ref_bf16in_f32,
    }


def _build_real_gemma4_tensors(acts_dir: Path, warp_file: Path) -> dict[str, np.ndarray]:
    acts_tensors_path = acts_dir / TENSORS_FILENAME
    if not acts_tensors_path.is_file():
        raise GoldenError(f"missing activation safetensors file: {acts_tensors_path}")

    real_layers = (GEMMA4_REAL_SWA_LAYER, *GEMMA4_REAL_GLOBAL_LAYERS)
    norm_names = [
        f"{MODEL_PREFIX}.layers.{layer_idx}.self_attn.{suffix}.weight"
        for layer_idx in real_layers
        for suffix in ("q_norm", "k_norm")
    ]
    warp_weights = _read_warp_tensors(warp_file, norm_names)

    required_acts = (
        f"layers.{GEMMA4_REAL_SWA_LAYER}.qkv_ref",
        *(f"layers.{layer_idx}.qk_ref" for layer_idx in GEMMA4_REAL_GLOBAL_LAYERS),
    )
    loaded_acts: dict[str, np.ndarray] = {}
    try:
        with safe_open(str(acts_tensors_path), framework="numpy") as reader:
            available = set(reader.keys())
            for act_name in required_acts:
                if act_name not in available:
                    raise GoldenError(f"missing tensor '{act_name}' in {acts_tensors_path}")
                loaded_acts[act_name] = reader.get_tensor(act_name)
    except SafetensorError as exc:
        raise GoldenError(f"invalid safetensors file '{acts_tensors_path}': {exc}") from exc

    tensors: dict[str, np.ndarray] = {}
    l0_q_norm = _validate_norm_weight(
        warp_weights[f"{MODEL_PREFIX}.layers.{GEMMA4_REAL_SWA_LAYER}.self_attn.q_norm.weight"],
        f"layers.{GEMMA4_REAL_SWA_LAYER}.self_attn.q_norm.weight",
        GEMMA4_SWA_HEAD_DIM,
    )
    l0_k_norm = _validate_norm_weight(
        warp_weights[f"{MODEL_PREFIX}.layers.{GEMMA4_REAL_SWA_LAYER}.self_attn.k_norm.weight"],
        f"layers.{GEMMA4_REAL_SWA_LAYER}.self_attn.k_norm.weight",
        GEMMA4_SWA_HEAD_DIM,
    )
    tensors.update(
        _build_real_swa_layer_tensors(
            loaded_acts[f"layers.{GEMMA4_REAL_SWA_LAYER}.qkv_ref"],
            l0_q_norm,
            l0_k_norm,
        )
    )

    for layer_idx in GEMMA4_REAL_GLOBAL_LAYERS:
        q_norm = _validate_norm_weight(
            warp_weights[f"{MODEL_PREFIX}.layers.{layer_idx}.self_attn.q_norm.weight"],
            f"layers.{layer_idx}.self_attn.q_norm.weight",
            GEMMA4_GLOBAL_HEAD_DIM,
        )
        k_norm = _validate_norm_weight(
            warp_weights[f"{MODEL_PREFIX}.layers.{layer_idx}.self_attn.k_norm.weight"],
            f"layers.{layer_idx}.self_attn.k_norm.weight",
            GEMMA4_GLOBAL_HEAD_DIM,
        )
        tensors.update(
            _build_real_global_layer_tensors(
                layer_idx,
                loaded_acts[f"layers.{layer_idx}.qk_ref"],
                q_norm,
                k_norm,
            )
        )
    return tensors


def generate_attention_package(  # noqa: PLR0913
    output_dir: Path,
    *,
    acts_dir: Path | None = None,
    warp_file: Path | None = None,
    seed: int = 42,
    repo_id: str = DEFAULT_ATTN_REPO_ID,
    revision: str = DEFAULT_ATTN_REVISION,
) -> dict[str, Any]:
    """Generate a GoldenPackage of synthetic and optional real Gemma 4 attention oracles."""
    if (acts_dir is None) != (warp_file is None):
        raise GoldenError("acts_dir and warp_file must either both be provided or both be omitted")

    tensors = _build_synthetic_attention_tensors(seed)
    if acts_dir is not None and warp_file is not None:
        tensors.update(_build_real_gemma4_tensors(acts_dir.resolve(), warp_file.resolve()))
    return write_package(output_dir, tensors, repo_id=repo_id, revision=revision)
