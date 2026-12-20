"""Tests for pure-NumPy FP64/FP32 attention golden oracles and generate-attn CLI."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any

import ml_dtypes
import numpy as np
import pytest
from safetensors import safe_open
from safetensors.numpy import save_file

from warp_golden.attention import (
    GEMMA4_FULL_ROPE_THETA,
    GEMMA4_GLOBAL_12B_KV_HEADS,
    GEMMA4_GLOBAL_HEAD_DIM,
    GEMMA4_GLOBAL_ROTARY_PAIRS,
    GEMMA4_NUM_HEADS,
    GEMMA4_SLIDING_ROPE_THETA,
    GEMMA4_SWA_HEAD_DIM,
    GEMMA4_SWA_KV_HEADS,
    GEMMA4_SWA_ROTARY_PAIRS,
    GEMMA4_SWA_WINDOW,
    WARP_FILE_HEADER_STRUCT,
    WARP_HEADER_SIZE,
    WARP_MAGIC,
    WARP_SECTION_ENTRY_STRUCT,
    WARP_VERSION,
    _read_warp_tensors,
    apply_rope_neox_f64,
    attention_k_eq_v_ref_f64,
    attention_ref_f64,
    generate_attention_package,
    rms_norm_f64,
)
from warp_golden.cli import run_cli
from warp_golden.package import MODEL_PREFIX, TENSORS_FILENAME, GoldenError, verify_package

_ALIGN_4K = 4096
_ALIGN_256 = 256


def _round_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _load_package_tensors(pkg_dir: Path) -> dict[str, np.ndarray]:
    with safe_open(str(pkg_dir / TENSORS_FILENAME), framework="numpy") as reader:
        names = list(reader.keys())
        return {name: reader.get_tensor(name) for name in names}


def _write_minimal_warp_file(warp_path: Path, tensors: dict[str, np.ndarray]) -> None:
    """Build a minimal structurally valid .warp v1 file containing tensors.index and dense."""
    dense_buf = bytearray()
    index_entries: list[dict[str, Any]] = []
    for name in sorted(tensors):
        arr = np.ascontiguousarray(tensors[name])
        if arr.dtype == np.dtype(ml_dtypes.bfloat16):
            codec = "BF16"
        elif arr.dtype == np.dtype(np.float16):
            codec = "F16"
        elif arr.dtype == np.dtype(np.float32):
            codec = "F32"
        else:
            raise AssertionError(f"unsupported test dtype {arr.dtype}")

        offset = _round_up(len(dense_buf), _ALIGN_256)
        dense_buf.extend(b"\x00" * (offset - len(dense_buf)))
        raw = arr.tobytes()
        dense_buf.extend(raw)
        index_entries.append(
            {
                "name": name,
                "section": "dense",
                "codec": codec,
                "shape": [int(d) for d in arr.shape],
                "data_offset": offset,
                "data_size": len(raw),
            }
        )

    index_bytes = json.dumps({"schema_version": 1, "tensors": index_entries}).encode("utf-8")
    index_offset = WARP_HEADER_SIZE
    index_stored = _round_up(len(index_bytes), _ALIGN_4K)
    dense_offset = index_offset + index_stored
    dense_stored = _round_up(len(dense_buf), _ALIGN_4K)
    total_size = dense_offset + dense_stored

    header = bytearray(WARP_HEADER_SIZE)
    WARP_FILE_HEADER_STRUCT.pack_into(
        header,
        0,
        WARP_MAGIC,
        WARP_VERSION,
        1,
        0,
        2,
        0,
        total_size,
        b"\x00" * 32,
        b"\x00" * 56,
    )
    sections = [
        (b"tensors.index", index_offset, len(index_bytes), index_stored, _ALIGN_4K),
        (b"dense", dense_offset, len(dense_buf), dense_stored, _ALIGN_4K),
    ]
    for idx, (sec_name, sec_off, sec_size, sec_stored, sec_align) in enumerate(sections):
        WARP_SECTION_ENTRY_STRUCT.pack_into(
            header,
            128 + idx * 128,
            sec_name.ljust(48, b"\x00"),
            sec_off,
            sec_size,
            sec_stored,
            sec_align,
            0,
            b"\x00" * 32,
            b"\x00" * 16,
        )

    with warp_path.open("wb") as fh:
        fh.write(header)
        fh.write(index_bytes)
        fh.write(b"\x00" * (index_stored - len(index_bytes)))
        fh.write(dense_buf)
        fh.write(b"\x00" * (dense_stored - len(dense_buf)))


def _scalar_attention_oracle(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    attn_scale: float,
    q_offset: int,
    window_size: int,
) -> np.ndarray:
    """Independent loop-based FP64 oracle for small shapes."""
    qf = q.astype(np.float64)
    kf = k.astype(np.float64)
    vf = v.astype(np.float64)
    q_len, n_head, head_dim = qf.shape
    kv_len, n_kv, _ = kf.shape
    group_size = n_head // n_kv
    out = np.zeros((q_len, n_head, head_dim), dtype=np.float64)

    for qi in range(q_len):
        q_pos = q_offset + qi
        k_lo = 0 if window_size == 0 else max(0, q_pos - window_size + 1)
        k_hi = min(kv_len, q_pos + 1)
        for h in range(n_head):
            kv_h = h // group_size
            logits = np.array(
                [float(np.dot(qf[qi, h], kf[ki, kv_h])) * attn_scale for ki in range(k_lo, k_hi)],
                dtype=np.float64,
            )
            logits -= float(np.max(logits))
            weights = np.exp(logits)
            weights /= float(np.sum(weights))
            out[qi, h] = weights @ vf[k_lo:k_hi, kv_h]
    return out


def test_rms_norm_f64_weighted_and_unweighted() -> None:
    x = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float64)
    w = np.array([2.0, 0.5], dtype=np.float64)
    eps = 1e-6

    weighted = rms_norm_f64(x, w, eps=eps)
    inv_rms0 = 1.0 / math.sqrt((9.0 + 16.0) / 2.0 + eps)
    expected0 = np.array([3.0 * inv_rms0 * 2.0, 4.0 * inv_rms0 * 0.5], dtype=np.float64)
    assert np.allclose(weighted[0], expected0, rtol=1e-14, atol=1e-15)
    assert np.array_equal(weighted[1], np.array([0.0, 0.0], dtype=np.float64))

    rng = np.random.default_rng(7)
    x_bf16 = rng.normal(0.0, 3.0, size=(5, 4, 64)).astype(ml_dtypes.bfloat16)
    unweighted = rms_norm_f64(x_bf16, None, eps=eps)
    assert unweighted.dtype == np.float64
    rms = np.sqrt(np.mean(unweighted * unweighted, axis=-1))
    assert np.allclose(rms, 1.0, atol=1e-5)


def test_apply_rope_neox_f64_exactness_norm_preservation_and_unrotated_channels() -> None:
    # Exact basis-vector check catches any in-place slice aliasing bug.
    basis = np.zeros((2, 1, 4), dtype=np.float64)
    basis[1, 0, 0] = 1.0
    rot_basis = apply_rope_neox_f64(basis, np.array([0, 1]), head_dim=4, rotary_pairs=2, rope_theta=10000.0)
    expected = np.array([math.cos(1.0), 0.0, math.sin(1.0), 0.0], dtype=np.float64)
    assert np.allclose(rot_basis[1, 0], expected, rtol=1e-15, atol=1e-15)

    # Gemma 4 p-RoPE 1/4: head_dim=512, rotary_pairs=64 leaves [64:256] and [320:512] bit-identical.
    rng = np.random.default_rng(13)
    x = rng.normal(0.0, 1.0, size=(6, 3, 512)).astype(np.float64)
    positions = np.array([0, 1080, 1081, 4096, 17, 250000], dtype=np.int64)
    rotated = apply_rope_neox_f64(x, positions, head_dim=512, rotary_pairs=64, rope_theta=1_000_000.0)

    assert np.array_equal(rotated[0], x[0])
    assert np.array_equal(rotated[:, :, 64:256], x[:, :, 64:256])
    assert np.array_equal(rotated[:, :, 320:512], x[:, :, 320:512])
    assert not np.array_equal(rotated[1:, :, :64], x[1:, :, :64])
    assert not np.array_equal(rotated[1:, :, 256:320], x[1:, :, 256:320])
    assert np.allclose(np.linalg.norm(rotated, axis=-1), np.linalg.norm(x, axis=-1), rtol=1e-12, atol=1e-12)

    # rotary_pairs=0 leaves all channels bit-identical even at non-zero positions.
    unrotated = apply_rope_neox_f64(x, positions, head_dim=512, rotary_pairs=0, rope_theta=1_000_000.0)
    assert np.array_equal(unrotated, x)


def test_attention_ref_f64_matches_scalar_oracle_and_mask_invariants() -> None:
    rng = np.random.default_rng(29)
    q = rng.normal(0.0, 1.0, size=(5, 8, 32)).astype(ml_dtypes.bfloat16)
    k = rng.normal(0.0, 1.0, size=(10, 2, 32)).astype(ml_dtypes.bfloat16)
    v = rng.normal(0.0, 0.5, size=(10, 2, 32)).astype(ml_dtypes.bfloat16)

    scale = 1.0 / math.sqrt(32.0)
    got = attention_ref_f64(q, k, v, attn_scale=scale, q_offset=3, window_size=4)
    expected = _scalar_attention_oracle(q, k, v, attn_scale=scale, q_offset=3, window_size=4)
    assert np.allclose(got, expected, rtol=1e-13, atol=1e-14)

    # Causal invariance: mutating future keys (k_pos >= q_offset + q_len = 8) leaves all outputs bit-identical.
    k_future = k.copy()
    v_future = v.copy()
    k_future[8:] = np.asarray(9.5, dtype=ml_dtypes.bfloat16)
    v_future[8:] = np.asarray(-7.5, dtype=ml_dtypes.bfloat16)
    assert np.array_equal(got, attention_ref_f64(q, k_future, v_future, attn_scale=scale, q_offset=3, window_size=4))

    # SWA invariance: for last query qi=4 (q_pos=7, W=4), active keys are [4..7], so mutating k_pos <= 3 is invisible.
    k_old = k.copy()
    v_old = v.copy()
    k_old[:4] = np.asarray(-6.0, dtype=ml_dtypes.bfloat16)
    v_old[:4] = np.asarray(6.0, dtype=ml_dtypes.bfloat16)
    got_old = attention_ref_f64(q, k_old, v_old, attn_scale=scale, q_offset=3, window_size=4)
    assert np.array_equal(got[4], got_old[4])

    # Positive control: mutating an in-window key (k_pos=4 for q_pos=7, W=4) MUST change qi=4 output.
    v_in_win = v.copy()
    v_in_win[4] = np.asarray(4.0, dtype=ml_dtypes.bfloat16)
    got_in_win = attention_ref_f64(q, k, v_in_win, attn_scale=scale, q_offset=3, window_size=4)
    assert not np.array_equal(got[4], got_in_win[4])

    # Chunked prefill equivalence against full prefill.
    q_full = rng.normal(0.0, 1.0, size=(12, 8, 32)).astype(ml_dtypes.bfloat16)
    k_full = rng.normal(0.0, 1.0, size=(12, 2, 32)).astype(ml_dtypes.bfloat16)
    v_full = rng.normal(0.0, 0.5, size=(12, 2, 32)).astype(ml_dtypes.bfloat16)
    full_out = attention_ref_f64(q_full, k_full, v_full, attn_scale=scale, q_offset=0, window_size=5)
    chunk_out = attention_ref_f64(q_full[7:], k_full, v_full, attn_scale=scale, q_offset=7, window_size=5)
    assert np.array_equal(full_out[7:], chunk_out)


@pytest.mark.parametrize(("n_kv", "q_offset"), [(1, 0), (2, 0), (1, 9)])
def test_attention_k_eq_v_ref_f64_matches_materialized_k(n_kv: int, q_offset: int) -> None:
    rng = np.random.default_rng(100 + n_kv + q_offset)
    q_len = 7
    kv_len = q_offset + q_len
    hd = 64
    q = rng.normal(0.0, 1.0, size=(q_len, 16, hd)).astype(ml_dtypes.bfloat16)
    v = rms_norm_f64(rng.normal(0.0, 1.0, size=(kv_len, n_kv, hd)), None).astype(ml_dtypes.bfloat16)
    k_norm = rng.uniform(0.05, 0.25, size=(hd,)).astype(ml_dtypes.bfloat16)
    kv_pos = np.arange(kv_len, dtype=np.int64)

    got = attention_k_eq_v_ref_f64(
        q,
        v,
        k_norm,
        kv_positions=kv_pos,
        rotary_pairs=8,
        rope_theta=1_000_000.0,
        attn_scale=1.0,
        q_offset=q_offset,
    )
    k_mat = apply_rope_neox_f64(
        v.astype(np.float64) * k_norm.astype(np.float64),
        kv_pos,
        head_dim=hd,
        rotary_pairs=8,
        rope_theta=1_000_000.0,
    )
    expected = attention_ref_f64(q, k_mat, v, attn_scale=1.0, q_offset=q_offset, window_size=0)
    assert np.array_equal(got, expected)


def _assert_real_layer_oracles(
    full_tensors: dict[str, np.ndarray],
    l0_qkv: np.ndarray,
    l5_qk: np.ndarray,
    warp_norms: dict[str, np.ndarray],
    seq: int,
) -> None:
    pos = np.arange(seq, dtype=np.int64)
    l0_qn = warp_norms[f"{MODEL_PREFIX}.layers.0.self_attn.q_norm.weight"]
    l0_kn = warp_norms[f"{MODEL_PREFIX}.layers.0.self_attn.k_norm.weight"]
    l5_qn = warp_norms[f"{MODEL_PREFIX}.layers.5.self_attn.q_norm.weight"]
    l5_kn = warp_norms[f"{MODEL_PREFIX}.layers.5.self_attn.k_norm.weight"]

    l0_q_exp = apply_rope_neox_f64(
        rms_norm_f64(l0_qkv[:, :4096].reshape(seq, GEMMA4_NUM_HEADS, GEMMA4_SWA_HEAD_DIM), l0_qn),
        pos,
        head_dim=GEMMA4_SWA_HEAD_DIM,
        rotary_pairs=GEMMA4_SWA_ROTARY_PAIRS,
        rope_theta=GEMMA4_SLIDING_ROPE_THETA,
    )
    l0_k_exp = apply_rope_neox_f64(
        rms_norm_f64(l0_qkv[:, 4096:6144].reshape(seq, GEMMA4_SWA_KV_HEADS, GEMMA4_SWA_HEAD_DIM), l0_kn),
        pos,
        head_dim=GEMMA4_SWA_HEAD_DIM,
        rotary_pairs=GEMMA4_SWA_ROTARY_PAIRS,
        rope_theta=GEMMA4_SLIDING_ROPE_THETA,
    )
    l0_v_exp = rms_norm_f64(l0_qkv[:, 6144:].reshape(seq, GEMMA4_SWA_KV_HEADS, GEMMA4_SWA_HEAD_DIM), None)
    l0_o_exp = attention_ref_f64(l0_q_exp, l0_k_exp, l0_v_exp, attn_scale=1.0, window_size=GEMMA4_SWA_WINDOW).astype(
        np.float32
    )
    assert np.array_equal(full_tensors["l0.o_ref_f32"], l0_o_exp)

    l0_qkv_bf16 = full_tensors["l0.qkv_bf16"]
    l0_q_from_bf16 = apply_rope_neox_f64(
        rms_norm_f64(l0_qkv_bf16[:, :4096].reshape(seq, GEMMA4_NUM_HEADS, GEMMA4_SWA_HEAD_DIM), l0_qn),
        pos,
        head_dim=GEMMA4_SWA_HEAD_DIM,
        rotary_pairs=GEMMA4_SWA_ROTARY_PAIRS,
        rope_theta=GEMMA4_SLIDING_ROPE_THETA,
    ).astype(ml_dtypes.bfloat16)
    l0_k_from_bf16 = apply_rope_neox_f64(
        rms_norm_f64(l0_qkv_bf16[:, 4096:6144].reshape(seq, GEMMA4_SWA_KV_HEADS, GEMMA4_SWA_HEAD_DIM), l0_kn),
        pos,
        head_dim=GEMMA4_SWA_HEAD_DIM,
        rotary_pairs=GEMMA4_SWA_ROTARY_PAIRS,
        rope_theta=GEMMA4_SLIDING_ROPE_THETA,
    ).astype(ml_dtypes.bfloat16)
    l0_v_from_bf16 = rms_norm_f64(
        l0_qkv_bf16[:, 6144:].reshape(seq, GEMMA4_SWA_KV_HEADS, GEMMA4_SWA_HEAD_DIM),
        None,
    ).astype(ml_dtypes.bfloat16)
    l0_o_bf16in_exp = attention_ref_f64(
        l0_q_from_bf16,
        l0_k_from_bf16,
        l0_v_from_bf16,
        attn_scale=1.0,
        window_size=GEMMA4_SWA_WINDOW,
    ).astype(np.float32)
    assert np.array_equal(full_tensors["l0.q_bf16"], l0_q_from_bf16)
    assert np.array_equal(full_tensors["l0.k_bf16"], l0_k_from_bf16)
    assert np.array_equal(full_tensors["l0.v_bf16"], l0_v_from_bf16)
    assert np.array_equal(full_tensors["l0.o_ref_bf16in_f32"], l0_o_bf16in_exp)
    assert not np.array_equal(full_tensors["l0.q_bf16"], l0_q_exp.astype(ml_dtypes.bfloat16))
    assert not np.array_equal(full_tensors["l0.v_bf16"], l0_v_exp.astype(ml_dtypes.bfloat16))
    l0_o_from_f32_prepped = attention_ref_f64(
        l0_q_exp.astype(ml_dtypes.bfloat16),
        l0_k_exp.astype(ml_dtypes.bfloat16),
        l0_v_exp.astype(ml_dtypes.bfloat16),
        attn_scale=1.0,
        window_size=GEMMA4_SWA_WINDOW,
    ).astype(np.float32)
    assert not np.array_equal(full_tensors["l0.o_ref_bf16in_f32"], l0_o_from_f32_prepped)

    l5_q_exp = apply_rope_neox_f64(
        rms_norm_f64(l5_qk[:, :8192].reshape(seq, GEMMA4_NUM_HEADS, GEMMA4_GLOBAL_HEAD_DIM), l5_qn),
        pos,
        head_dim=GEMMA4_GLOBAL_HEAD_DIM,
        rotary_pairs=GEMMA4_GLOBAL_ROTARY_PAIRS,
        rope_theta=GEMMA4_FULL_ROPE_THETA,
    )
    l5_v_exp = rms_norm_f64(l5_qk[:, 8192:].reshape(seq, GEMMA4_GLOBAL_12B_KV_HEADS, GEMMA4_GLOBAL_HEAD_DIM), None)
    l5_o_exp = attention_k_eq_v_ref_f64(
        l5_q_exp,
        l5_v_exp,
        l5_kn,
        kv_positions=pos,
        rotary_pairs=GEMMA4_GLOBAL_ROTARY_PAIRS,
        rope_theta=GEMMA4_FULL_ROPE_THETA,
    ).astype(np.float32)
    assert np.array_equal(full_tensors["l5.o_ref_f32"], l5_o_exp)

    l5_qk_bf16 = full_tensors["l5.qk_bf16"]
    l5_q_from_bf16 = apply_rope_neox_f64(
        rms_norm_f64(l5_qk_bf16[:, :8192].reshape(seq, GEMMA4_NUM_HEADS, GEMMA4_GLOBAL_HEAD_DIM), l5_qn),
        pos,
        head_dim=GEMMA4_GLOBAL_HEAD_DIM,
        rotary_pairs=GEMMA4_GLOBAL_ROTARY_PAIRS,
        rope_theta=GEMMA4_FULL_ROPE_THETA,
    ).astype(ml_dtypes.bfloat16)
    l5_v_from_bf16 = rms_norm_f64(
        l5_qk_bf16[:, 8192:].reshape(seq, GEMMA4_GLOBAL_12B_KV_HEADS, GEMMA4_GLOBAL_HEAD_DIM),
        None,
    ).astype(ml_dtypes.bfloat16)
    l5_o_bf16in_exp = attention_k_eq_v_ref_f64(
        l5_q_from_bf16,
        l5_v_from_bf16,
        l5_kn,
        kv_positions=pos,
        rotary_pairs=GEMMA4_GLOBAL_ROTARY_PAIRS,
        rope_theta=GEMMA4_FULL_ROPE_THETA,
    ).astype(np.float32)
    assert np.array_equal(full_tensors["l5.q_bf16"], l5_q_from_bf16)
    assert np.array_equal(full_tensors["l5.v_bf16"], l5_v_from_bf16)
    assert np.array_equal(full_tensors["l5.o_ref_bf16in_f32"], l5_o_bf16in_exp)
    assert not np.array_equal(full_tensors["l5.q_bf16"], l5_q_exp.astype(ml_dtypes.bfloat16))
    assert not np.array_equal(full_tensors["l5.v_bf16"], l5_v_exp.astype(ml_dtypes.bfloat16))
    l5_o_from_f32_prepped = attention_k_eq_v_ref_f64(
        l5_q_exp.astype(ml_dtypes.bfloat16),
        l5_v_exp.astype(ml_dtypes.bfloat16),
        l5_kn,
        kv_positions=pos,
        rotary_pairs=GEMMA4_GLOBAL_ROTARY_PAIRS,
        rope_theta=GEMMA4_FULL_ROPE_THETA,
    ).astype(np.float32)
    assert not np.array_equal(full_tensors["l5.o_ref_bf16in_f32"], l5_o_from_f32_prepped)

    for layer_prefix in ("l0", "l5", "l47"):
        ref_f32 = full_tensors[f"{layer_prefix}.o_ref_f32"].astype(np.float64)
        bf16in_f32 = full_tensors[f"{layer_prefix}.o_ref_bf16in_f32"].astype(np.float64)
        rel_l2 = float(np.linalg.norm(ref_f32 - bf16in_f32) / np.linalg.norm(ref_f32))
        assert rel_l2 < 0.01


def _assert_extreme_fixture_logits(syn_tensors: dict[str, np.ndarray]) -> None:
    ext_q = syn_tensors["syn_hd512_extreme.q"].astype(np.float64)
    ext_v = syn_tensors["syn_hd512_extreme.v"].astype(np.float64)
    ext_kn = syn_tensors["syn_hd512_extreme.k_norm"].astype(np.float64)
    ext_k = apply_rope_neox_f64(
        ext_v * ext_kn,
        np.arange(64),
        head_dim=GEMMA4_GLOBAL_HEAD_DIM,
        rotary_pairs=GEMMA4_GLOBAL_ROTARY_PAIRS,
        rope_theta=GEMMA4_FULL_ROPE_THETA,
    )
    ext_scores = np.einsum("qhd,kd->hqk", ext_q, ext_k[:, 0, :])
    causal_mask = np.arange(64)[None, :] <= np.arange(64)[:, None]
    valid_scores = ext_scores[:, causal_mask]
    assert float(np.max(ext_scores[:, 0, 0])) <= -1e4
    assert float(np.min(valid_scores)) <= -1e4
    assert float(np.max(valid_scores)) >= 1e4


def test_generate_attention_package_synthetic_and_minimal_warp_roundtrip(tmp_path: Path) -> None:
    syn_dir = tmp_path / "syn_pkg"
    syn_manifest = generate_attention_package(syn_dir, seed=42)
    assert verify_package(syn_dir) == syn_manifest

    expected_syn_specs: dict[str, tuple[str, list[int]]] = {
        "syn_hd64_causal.q": ("BF16", [96, 8, 64]),
        "syn_hd64_causal.k": ("BF16", [96, 2, 64]),
        "syn_hd64_causal.v": ("BF16", [96, 2, 64]),
        "syn_hd64_causal.o_ref": ("F32", [96, 8, 64]),
        "syn_hd128_causal.q": ("BF16", [113, 8, 128]),
        "syn_hd128_causal.k": ("BF16", [113, 4, 128]),
        "syn_hd128_causal.v": ("BF16", [113, 4, 128]),
        "syn_hd128_causal.o_ref": ("F32", [113, 8, 128]),
        "syn_hd256_swa.q": ("BF16", [1152, 16, 256]),
        "syn_hd256_swa.k": ("BF16", [1152, 8, 256]),
        "syn_hd256_swa.v": ("BF16", [1152, 8, 256]),
        "syn_hd256_swa.o_ref": ("F32", [1152, 16, 256]),
        "syn_hd256_swa_chunked.q": ("BF16", [96, 16, 256]),
        "syn_hd256_swa_chunked.k": ("BF16", [1176, 8, 256]),
        "syn_hd256_swa_chunked.v": ("BF16", [1176, 8, 256]),
        "syn_hd256_swa_chunked.o_ref": ("F32", [96, 16, 256]),
        "syn_hd512_keqv_12b.q": ("BF16", [129, 16, 512]),
        "syn_hd512_keqv_12b.v": ("BF16", [129, 1, 512]),
        "syn_hd512_keqv_12b.k_norm": ("BF16", [512]),
        "syn_hd512_keqv_12b.o_ref": ("F32", [129, 16, 512]),
        "syn_hd512_keqv_26b.q": ("BF16", [129, 16, 512]),
        "syn_hd512_keqv_26b.v": ("BF16", [129, 2, 512]),
        "syn_hd512_keqv_26b.k_norm": ("BF16", [512]),
        "syn_hd512_keqv_26b.o_ref": ("F32", [129, 16, 512]),
        "syn_hd512_nokv_eq.q": ("BF16", [65, 4, 512]),
        "syn_hd512_nokv_eq.k": ("BF16", [65, 1, 512]),
        "syn_hd512_nokv_eq.v": ("BF16", [65, 1, 512]),
        "syn_hd512_nokv_eq.o_ref": ("F32", [65, 4, 512]),
        "syn_hd512_extreme.q": ("BF16", [64, 16, 512]),
        "syn_hd512_extreme.v": ("BF16", [64, 1, 512]),
        "syn_hd512_extreme.k_norm": ("BF16", [512]),
        "syn_hd512_extreme.o_ref": ("F32", [64, 16, 512]),
    }
    actual_syn_specs = {e["name"]: (e["dtype"], e["shape"]) for e in syn_manifest["tensors"]}
    assert actual_syn_specs == expected_syn_specs

    syn_tensors = _load_package_tensors(syn_dir)
    for name, arr in syn_tensors.items():
        assert np.isfinite(arr).all(), f"{name} contains non-finite values"
        assert float(np.max(np.abs(arr.astype(np.float32)))) > 0.0, f"{name} is all zeros"

    _assert_extreme_fixture_logits(syn_tensors)

    # Build minimal synthetic .warp + acts_dir covering Layers 0, 5, 47 and invoke via CLI.
    rng = np.random.default_rng(77)
    seq = 4
    acts_dir = tmp_path / "acts"
    acts_dir.mkdir()
    l0_qkv = rng.normal(0.0, 2.0, size=(seq, 8192)).astype(np.float32)
    l5_qk = rng.normal(0.0, 2.0, size=(seq, 8704)).astype(np.float32)
    l47_qk = rng.normal(0.0, 2.0, size=(seq, 8704)).astype(np.float32)
    save_file(
        {
            "layers.0.qkv_ref": l0_qkv,
            "layers.5.qk_ref": l5_qk,
            "layers.47.qk_ref": l47_qk,
        },
        str(acts_dir / TENSORS_FILENAME),
    )

    warp_file = tmp_path / "mini.warp"
    warp_norms: dict[str, np.ndarray] = {
        f"{MODEL_PREFIX}.layers.0.self_attn.q_norm.weight": rng.uniform(0.8, 1.2, size=(256,)).astype(
            ml_dtypes.bfloat16
        ),
        f"{MODEL_PREFIX}.layers.0.self_attn.k_norm.weight": rng.uniform(0.08, 0.16, size=(256,)).astype(
            ml_dtypes.bfloat16
        ),
        f"{MODEL_PREFIX}.layers.5.self_attn.q_norm.weight": rng.uniform(0.8, 1.2, size=(512,)).astype(
            ml_dtypes.bfloat16
        ),
        f"{MODEL_PREFIX}.layers.5.self_attn.k_norm.weight": rng.uniform(0.04, 0.09, size=(512,)).astype(
            ml_dtypes.bfloat16
        ),
        f"{MODEL_PREFIX}.layers.47.self_attn.q_norm.weight": rng.uniform(0.8, 1.2, size=(512,)).astype(
            ml_dtypes.bfloat16
        ),
        f"{MODEL_PREFIX}.layers.47.self_attn.k_norm.weight": rng.uniform(0.04, 0.09, size=(512,)).astype(
            ml_dtypes.bfloat16
        ),
    }
    _write_minimal_warp_file(warp_file, warp_norms)

    full_dir = tmp_path / "full_pkg"
    rc = run_cli(
        [
            "generate-attn",
            "--output",
            str(full_dir),
            "--seed",
            "42",
            "--acts-dir",
            str(acts_dir),
            "--warp-file",
            str(warp_file),
            "--repo-id",
            "warp/attn-test",
            "--revision",
            "rev-attn",
        ]
    )
    assert rc == 0
    assert run_cli(["verify", str(full_dir)]) == 0

    full_manifest = verify_package(full_dir)
    assert full_manifest["repo_id"] == "warp/attn-test"
    assert full_manifest["revision"] == "rev-attn"
    assert len(full_manifest["tensors"]) == 54

    full_tensors = _load_package_tensors(full_dir)
    # Synthetic fixtures must be bit-identical regardless of whether real layers are attached.
    for name, syn_arr in syn_tensors.items():
        assert np.array_equal(full_tensors[name], syn_arr)

    expected_real_specs: dict[str, tuple[str, list[int]]] = {
        "l0.qkv_bf16": ("BF16", [seq, 8192]),
        "l0.q_norm": ("BF16", [256]),
        "l0.k_norm": ("BF16", [256]),
        "l0.q_bf16": ("BF16", [seq, 16, 256]),
        "l0.k_bf16": ("BF16", [seq, 8, 256]),
        "l0.v_bf16": ("BF16", [seq, 8, 256]),
        "l0.o_ref_f32": ("F32", [seq, 16, 256]),
        "l0.o_ref_bf16in_f32": ("F32", [seq, 16, 256]),
        "l5.qk_bf16": ("BF16", [seq, 8704]),
        "l5.q_norm": ("BF16", [512]),
        "l5.k_norm": ("BF16", [512]),
        "l5.q_bf16": ("BF16", [seq, 16, 512]),
        "l5.v_bf16": ("BF16", [seq, 1, 512]),
        "l5.o_ref_f32": ("F32", [seq, 16, 512]),
        "l5.o_ref_bf16in_f32": ("F32", [seq, 16, 512]),
        "l47.qk_bf16": ("BF16", [seq, 8704]),
        "l47.q_norm": ("BF16", [512]),
        "l47.k_norm": ("BF16", [512]),
        "l47.q_bf16": ("BF16", [seq, 16, 512]),
        "l47.v_bf16": ("BF16", [seq, 1, 512]),
        "l47.o_ref_f32": ("F32", [seq, 16, 512]),
        "l47.o_ref_bf16in_f32": ("F32", [seq, 16, 512]),
    }
    actual_full_specs = {e["name"]: (e["dtype"], e["shape"]) for e in full_manifest["tensors"]}
    for name, spec in expected_real_specs.items():
        assert actual_full_specs[name] == spec

    _assert_real_layer_oracles(full_tensors, l0_qkv, l5_qk, warp_norms, seq)


def test_attention_negative_validations_and_warp_parser_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Missing --output without WARP_GOLDEN_DIR.
    monkeypatch.delenv("WARP_GOLDEN_DIR", raising=False)
    assert run_cli(["generate-attn"]) == 1

    # Half-specified --acts-dir or --warp-file must fail cleanly.
    out_dir = tmp_path / "neg_out"
    assert run_cli(["generate-attn", "--output", str(out_dir), "--acts-dir", str(tmp_path)]) == 1
    assert run_cli(["generate-attn", "--output", str(out_dir), "--warp-file", str(tmp_path / "x.warp")]) == 1

    # Math precondition validations.
    x = np.ones((4, 2, 16), dtype=np.float64)
    with pytest.raises(GoldenError, match="eps"):
        rms_norm_f64(x, None, eps=0.0)
    with pytest.raises(GoldenError, match="weight shape"):
        rms_norm_f64(x, np.ones((8,), dtype=np.float64))
    with pytest.raises(GoldenError, match="even"):
        apply_rope_neox_f64(np.ones((4, 2, 15)), np.arange(4), head_dim=15, rotary_pairs=4, rope_theta=1e4)
    with pytest.raises(GoldenError, match="rotary_pairs"):
        apply_rope_neox_f64(x, np.arange(4), head_dim=16, rotary_pairs=9, rope_theta=1e4)
    with pytest.raises(GoldenError, match="positions"):
        apply_rope_neox_f64(x, np.arange(3), head_dim=16, rotary_pairs=4, rope_theta=1e4)

    q = np.ones((4, 6, 16), dtype=np.float64)
    k = np.ones((4, 4, 16), dtype=np.float64)
    with pytest.raises(GoldenError, match="divisible"):
        attention_ref_f64(q, k, k)
    with pytest.raises(GoldenError, match="kv_len"):
        attention_ref_f64(np.ones((4, 4, 16)), k, k, q_offset=1)
    with pytest.raises(GoldenError, match="window_size"):
        attention_ref_f64(np.ones((4, 4, 16)), k, k, window_size=-1)
    with pytest.raises(GoldenError, match="attn_scale"):
        attention_ref_f64(np.ones((4, 4, 16)), k, k, attn_scale=0.0)

    # Corrupt .warp magic and missing tensor rejection.
    bad_warp = tmp_path / "bad.warp"
    bad_warp.write_bytes(b"NOTWARP!" + b"\x00" * (WARP_HEADER_SIZE - 8))
    with pytest.raises(GoldenError, match=r"invalid \.warp v1 header"):
        _read_warp_tensors(bad_warp, ["foo"])

    good_warp = tmp_path / "good.warp"
    _write_minimal_warp_file(good_warp, {"existing": np.ones((8,), dtype=ml_dtypes.bfloat16)})
    with pytest.raises(GoldenError, match="missing tensor"):
        _read_warp_tensors(good_warp, ["missing"])

    # Corrupt stored file_size in header.
    raw = bytearray(good_warp.read_bytes())
    struct.pack_into("<Q", raw, 32, len(raw) + 4096)
    size_bad_warp = tmp_path / "size_bad.warp"
    size_bad_warp.write_bytes(raw)
    with pytest.raises(GoldenError, match="file size"):
        _read_warp_tensors(size_bad_warp, ["existing"])
