"""Tests for pure-NumPy FP64/FP32 GDN and non-paged gated FA2 oracles."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import ml_dtypes
import numpy as np
import pytest
from safetensors import safe_open

from warp_golden.gdn_oracle import (
    ATTN_HEAD_DIM,
    ATTN_N_HEAD,
    ATTN_N_KV,
    GDN_CONV_DIM,
    GDN_CONV_HISTORY,
    GDN_HEAD_DIM,
    GDN_N_K_HEADS,
    GDN_N_V_HEADS,
    apply_partial_rope_f64,
    build_isolated_positions,
    build_isolated_prev_idx,
    conv4_silu_ref,
    gdn_gates_ref,
    gdn_layer_ref,
    gdn_recurrence_ref,
    generate_gdn_ref_package,
    nonpaged_gated_fa2_ref,
    rmsnorm_gated_ref,
)
from warp_golden.package import TENSORS_FILENAME, GoldenError, verify_package
from warp_golden.quant_oracle import rmsnorm


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64).reshape(-1)
    b64 = np.asarray(b, dtype=np.float64).reshape(-1)
    return float(np.linalg.norm(a64 - b64) / np.linalg.norm(b64))


def test_conv4_silu_single_varlen_initial_and_prev_idx() -> None:
    rng = np.random.default_rng(101)
    t_len, channels = 11, 16
    qkv = rng.normal(0.0, 1.0, size=(t_len, channels))
    weight = rng.normal(0.0, 0.5, size=(channels, 4))

    out, final_conv = conv4_silu_ref(qkv, weight)
    assert out.shape == (t_len, channels)
    assert final_conv.shape == (1, channels, 3)

    # Scalar reference verification.
    expected = np.zeros_like(qkv)
    for t in range(t_len):
        acc = np.zeros(channels, dtype=np.float64)
        for k in range(4):
            src = t - (3 - k)
            if src >= 0:
                acc += qkv[src] * weight[:, k]
        expected[t] = acc / (1.0 + np.exp(-acc))
    assert np.allclose(out, expected, rtol=0.0, atol=1e-13)
    assert np.array_equal(final_conv[0], qkv[-3:].T)

    # Streaming continuation via initial_conv (including 1-token and 2-token steps).
    o_head, c_head = conv4_silu_ref(qkv[:5], weight)
    o_mid1, c_mid1 = conv4_silu_ref(qkv[5:6], weight, initial_conv=c_head)
    o_mid2, c_mid2 = conv4_silu_ref(qkv[6:8], weight, initial_conv=c_mid1)
    o_tail, c_tail = conv4_silu_ref(qkv[8:], weight, initial_conv=c_mid2)
    assert np.allclose(np.vstack([o_head, o_mid1, o_mid2, o_tail]), out, rtol=0.0, atol=1e-13)
    assert np.array_equal(c_tail, final_conv)

    # Varlen cu_seqlens resets taps across sequence boundaries.
    cu = np.array([0, 4, 11], dtype=np.int32)
    o_var, c_var = conv4_silu_ref(qkv, weight, cu_seqlens=cu)
    o_s0, c_s0 = conv4_silu_ref(qkv[:4], weight)
    o_s1, c_s1 = conv4_silu_ref(qkv[4:], weight)
    assert np.array_equal(o_var[:4], o_s0)
    assert np.array_equal(o_var[4:], o_s1)
    assert np.array_equal(c_var[0], c_s0[0])
    assert np.array_equal(c_var[1], c_s1[0])


def test_conv4_silu_isolated_prev_idx() -> None:
    rng = np.random.default_rng(102)
    channels = 16
    weight = rng.normal(0.0, 0.5, size=(channels, 4))

    # Isolated prev_idx matches standalone [STATE, Q_j], including short state/question lengths (< 3).
    units = ((2, 1, 4), (5, 2, 5))
    total = sum(sum(u) for u in units)
    qkv_iso = rng.normal(0.0, 1.0, size=(total, channels))
    prev_idx = build_isolated_prev_idx(units)
    o_iso, c_iso = conv4_silu_ref(qkv_iso, weight, prev_idx=prev_idx)
    assert c_iso.shape == (1, channels, 3)

    # Unit 0: state=2, q0=1, q1=4.
    o_u0_q0, _ = conv4_silu_ref(qkv_iso[0:3], weight)
    o_u0_q1, _ = conv4_silu_ref(np.vstack([qkv_iso[0:2], qkv_iso[3:7]]), weight)
    assert np.allclose(o_iso[0:3], o_u0_q0, rtol=0.0, atol=1e-14)
    assert np.allclose(o_iso[3:7], o_u0_q1[2:], rtol=0.0, atol=1e-14)

    # Unit 1: state=5, q0=2, q1=5 (offset 7).
    o_u1_q0, _ = conv4_silu_ref(qkv_iso[7:14], weight)
    o_u1_q1, c_u1_q1 = conv4_silu_ref(np.vstack([qkv_iso[7:12], qkv_iso[14:19]]), weight)
    assert np.allclose(o_iso[7:14], o_u1_q0, rtol=0.0, atol=1e-14)
    assert np.allclose(o_iso[14:19], o_u1_q1[5:], rtol=0.0, atol=1e-14)
    assert np.array_equal(c_iso[0], c_u1_q1[0])

    # prev_idx with multi-segment cu_seqlens exercises p1 < 0 / p2 < 0 final_conv extraction.
    o_prev_cu, c_prev_cu = conv4_silu_ref(qkv_iso[:3], weight, cu_seqlens=[0, 1, 2, 3], prev_idx=prev_idx[:, :3])
    assert o_prev_cu.shape == (3, channels)
    assert np.all(c_prev_cu[0, :, :2] == 0.0)
    assert np.array_equal(c_prev_cu[0, :, 2], qkv_iso[0])
    assert np.all(c_prev_cu[1, :, 0] == 0.0)
    assert np.array_equal(c_prev_cu[1, :, 1], qkv_iso[0])
    assert np.array_equal(c_prev_cu[1, :, 2], qkv_iso[1])


def test_conv4_validation_errors() -> None:
    qkv = np.ones((4, 8), dtype=np.float64)
    weight = np.ones((8, 4), dtype=np.float64)
    prev = np.full((3, 4), -1, dtype=np.int32)
    init_c = np.zeros((1, 8, 3), dtype=np.float64)

    with pytest.raises(GoldenError, match="non-finite"):
        conv4_silu_ref(np.array([[np.nan, 1.0]]), np.ones((2, 4)))
    with pytest.raises(GoldenError, match="non-empty 2D"):
        conv4_silu_ref(np.ones((4,)), weight)
    with pytest.raises(GoldenError, match="weight shape"):
        conv4_silu_ref(qkv, np.ones((8, 3)))
    with pytest.raises(GoldenError, match="mutually exclusive"):
        conv4_silu_ref(qkv, weight, prev_idx=prev, initial_conv=init_c)
    with pytest.raises(GoldenError, match="prev_idx must have integer shape"):
        conv4_silu_ref(qkv, weight, prev_idx=np.zeros((2, 4), dtype=np.int32))
    with pytest.raises(GoldenError, match="prev_idx entries"):
        conv4_silu_ref(qkv, weight, prev_idx=np.array([[-2, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.int32))
    with pytest.raises(GoldenError, match="prev_idx entries"):
        conv4_silu_ref(qkv, weight, prev_idx=np.array([[4, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.int32))
    with pytest.raises(GoldenError, match="initial_conv shape"):
        conv4_silu_ref(qkv, weight, initial_conv=np.zeros((2, 8, 3)))
    with pytest.raises(GoldenError, match="1D integer sequence"):
        conv4_silu_ref(qkv, weight, cu_seqlens=np.array([0.0, 4.0]))
    with pytest.raises(GoldenError, match="start at 0 and end at 4"):
        conv4_silu_ref(qkv, weight, cu_seqlens=[0, 3])
    with pytest.raises(GoldenError, match="monotonically increasing"):
        conv4_silu_ref(qkv, weight, cu_seqlens=[0, 2, 2, 4])


def test_gdn_gates_ref_exact_and_extreme_values() -> None:
    a = np.array([[-1000.0, 0.0, 2.0, 1000.0]], dtype=np.float64)
    b = np.array([[-1000.0, 0.0, 2.0, 1000.0]], dtype=np.float64)
    a_log = np.array([-2.0, 0.0, 0.5, -1.0], dtype=np.float64)
    dt_bias = np.array([0.0, 0.0, -0.5, 0.0], dtype=np.float64)

    g, beta = gdn_gates_ref(a, b, a_log, dt_bias)
    assert np.isfinite(g).all()
    assert np.isfinite(beta).all()
    assert np.all(g <= 0.0)
    assert np.all((beta >= 0.0) & (beta <= 1.0))
    assert g[0, 0] == pytest.approx(0.0)
    assert g[0, 1] == pytest.approx(-np.log(2.0))
    assert g[0, 2] == pytest.approx(-np.exp(0.5) * np.log1p(np.exp(1.5)))
    assert g[0, 3] == pytest.approx(-np.exp(-1.0) * 1000.0)
    assert beta[0, 0] == pytest.approx(0.0)
    assert beta[0, 1] == pytest.approx(0.5)
    assert beta[0, 3] == pytest.approx(1.0)

    with pytest.raises(GoldenError, match="identical non-scalar"):
        gdn_gates_ref(np.ones((2, 4)), np.ones((2, 3)), a_log, dt_bias)
    with pytest.raises(GoldenError, match="must match"):
        gdn_gates_ref(a, b, np.ones((3,)), dt_bias)


def test_gdn_recurrence_canonical_head_mapping_causality_and_extreme_decay() -> None:
    rng = np.random.default_rng(202)
    t_len, hk, hv, dk, dv = 17, 4, 8, 16, 16
    k_scales = np.linspace(0.5, 2.0, hk)[None, :, None]
    k_bias = np.sin(np.arange(hk)[:, None] * 1.5 + np.arange(dk) * 0.2)[None, :, :]
    q = rng.normal(0.0, 0.8, size=(t_len, hk, dk)) * k_scales + k_bias
    k = rng.normal(0.0, 0.8, size=(t_len, hk, dk)) * k_scales[:, ::-1, :] - 0.7 * k_bias
    v = rng.normal(0.0, 0.8, size=(t_len, hv, dv))
    g = -rng.uniform(0.05, 0.5, size=(t_len, hv))
    beta = rng.uniform(0.1, 0.9, size=(t_len, hv))

    o, final_s = gdn_recurrence_ref(q, k, v, g, beta, n_k_heads=hk, n_v_heads=hv)
    assert o.shape == (t_len, hv, dv)
    assert final_s.shape == (1, hv, dk, dv)

    # Verify canonical HF mapping (k_head = v_head // 2) vs wrong modulo mapping (v_head % hk).
    q_mod = np.concatenate([q, q], axis=1)
    k_mod = np.concatenate([k, k], axis=1)
    o_mod, _ = gdn_recurrence_ref(q_mod, k_mod, v, g, beta, n_k_heads=hv, n_v_heads=hv)
    assert _rel_l2(o_mod, o) > 0.5

    # Strict causality: mutating future tokens leaves all earlier outputs bit-exact.
    v_mut = v.copy()
    v_mut[9:] += 50.0
    o_mut, _ = gdn_recurrence_ref(q, k, v_mut, g, beta, n_k_heads=hk, n_v_heads=hv)
    assert np.array_equal(o_mut[:9], o[:9])
    assert not np.array_equal(o_mut[9:], o[9:])

    # Chunk continuation via initial_state matches full run.
    o1, s1 = gdn_recurrence_ref(q[:7], k[:7], v[:7], g[:7], beta[:7], n_k_heads=hk, n_v_heads=hv)
    o2, s2 = gdn_recurrence_ref(q[7:], k[7:], v[7:], g[7:], beta[7:], n_k_heads=hk, n_v_heads=hv, initial_state=s1)
    assert np.allclose(np.vstack([o1, o2]), o, rtol=0.0, atol=1e-13)
    assert np.allclose(s2, final_s, rtol=0.0, atol=1e-13)

    # Extreme negative decay g = -50.0 and beta = 1.0: zero NaN/Inf.
    g_ext = np.full((t_len, hv), -50.0, dtype=np.float64)
    beta_ext = np.ones((t_len, hv), dtype=np.float64)
    o_ext, s_ext = gdn_recurrence_ref(q, k, v, g_ext, beta_ext, n_k_heads=hk, n_v_heads=hv)
    assert np.isfinite(o_ext).all()
    assert np.isfinite(s_ext).all()

    # Error validation.
    with pytest.raises(GoldenError, match="invalid GDN head counts"):
        gdn_recurrence_ref(q, k, v, g, beta, n_k_heads=3, n_v_heads=8)
    with pytest.raises(GoldenError, match="eps must be positive"):
        gdn_recurrence_ref(q, k, v, g, beta, n_k_heads=hk, n_v_heads=hv, eps=0.0)
    with pytest.raises(GoldenError, match="3D tensors"):
        gdn_recurrence_ref(q.reshape(t_len, -1), k, v, g, beta, n_k_heads=hk, n_v_heads=hv)
    with pytest.raises(GoldenError, match="shape mismatch"):
        gdn_recurrence_ref(q, k, v[:5], g, beta, n_k_heads=hk, n_v_heads=hv)
    with pytest.raises(GoldenError, match="must match"):
        gdn_recurrence_ref(q, k, v, g[:, :4], beta, n_k_heads=hk, n_v_heads=hv)
    with pytest.raises(GoldenError, match="initial_state shape"):
        gdn_recurrence_ref(q, k, v, g, beta, n_k_heads=hk, n_v_heads=hv, initial_state=np.zeros((2, hv, dk, dv)))


def test_gdn_recurrence_varlen_with_initial_state() -> None:
    rng = np.random.default_rng(203)
    hk, hv, dk, dv = 4, 8, 16, 16
    lengths = (5, 8, 4)
    total = sum(lengths)
    cu = np.array([0, 5, 13, 17], dtype=np.int32)

    q = rng.normal(0.0, 0.8, size=(total, hk, dk))
    k = rng.normal(0.0, 0.8, size=(total, hk, dk))
    v = rng.normal(0.0, 0.8, size=(total, hv, dv))
    g = -rng.uniform(0.05, 0.5, size=(total, hv))
    beta = rng.uniform(0.1, 0.9, size=(total, hv))
    init_states = rng.normal(0.0, 0.3, size=(len(lengths), hv, dk, dv))

    o_var, s_var = gdn_recurrence_ref(
        q, k, v, g, beta, n_k_heads=hk, n_v_heads=hv, cu_seqlens=cu, initial_state=init_states
    )
    o_zero, _ = gdn_recurrence_ref(q, k, v, g, beta, n_k_heads=hk, n_v_heads=hv, cu_seqlens=cu)
    assert o_var.shape == (total, hv, dv)
    assert s_var.shape == (len(lengths), hv, dk, dv)
    assert _rel_l2(o_var, o_zero) > 0.1

    for seq_idx in range(len(lengths)):
        start, end = int(cu[seq_idx]), int(cu[seq_idx + 1])
        o_solo, s_solo = gdn_recurrence_ref(
            q[start:end],
            k[start:end],
            v[start:end],
            g[start:end],
            beta[start:end],
            n_k_heads=hk,
            n_v_heads=hv,
            initial_state=init_states[seq_idx : seq_idx + 1],
        )
        assert np.allclose(o_var[start:end], o_solo, rtol=0.0, atol=1e-13)
        assert np.allclose(s_var[seq_idx], s_solo[0], rtol=0.0, atol=1e-13)


def test_rmsnorm_gated_silu_vs_sigmoid_and_direct_gamma() -> None:
    rng = np.random.default_rng(303)
    o = rng.normal(0.0, 1.5, size=(6, 8, 32))
    z = rng.normal(0.0, 2.0, size=(6, 8, 32))
    z[0, 0, 0] = -1000.0
    z[0, 0, 1] = 1000.0
    gamma = rng.uniform(0.4, 1.5, size=(32,))

    y_silu = rmsnorm_gated_ref(o, z, gamma, "silu")
    y_sig = rmsnorm_gated_ref(o, z, gamma, "sigmoid")
    assert np.isfinite(y_silu).all()
    assert np.isfinite(y_sig).all()
    assert _rel_l2(y_silu, y_sig) > 0.5

    # Direct * gamma vs wrong (1 + gamma) must diverge massively.
    wrong_one_plus = rmsnorm(o, gamma, eps=1e-6, weight_offset=1.0) * (z / (1.0 + np.exp(-np.clip(z, -50, 50))))
    assert _rel_l2(wrong_one_plus, y_silu) > 0.8

    # Exact spot-check.
    norm_o = o / np.sqrt(np.mean(o * o, axis=-1, keepdims=True) + 1e-6)
    expected_sig = norm_o * gamma * (1.0 / (1.0 + np.exp(-np.clip(z, -500, 500))))
    assert np.allclose(y_sig, expected_sig, rtol=0.0, atol=1e-13)

    with pytest.raises(GoldenError, match="unsupported gate_kind"):
        rmsnorm_gated_ref(o, z, gamma, "gelu")  # type: ignore[arg-type]
    with pytest.raises(GoldenError, match="must match z shape"):
        rmsnorm_gated_ref(o, z[:, :4, :], gamma, "silu")


def test_gdn_layer_ref_varlen_isolated_and_errors() -> None:
    rng = np.random.default_rng(404)
    hk, hv, hd = 2, 4, 8
    conv_dim = 2 * hk * hd + hv * hd
    segments = (7, 4, 5)
    total = sum(segments)

    qkv = rng.normal(0.0, 0.7, size=(total, conv_dim))
    z_3d = rng.normal(0.0, 1.2, size=(total, hv, hd))
    z_2d = z_3d.reshape(total, hv * hd)
    a = rng.normal(0.0, 0.8, size=(total, hv))
    b = rng.normal(0.0, 0.8, size=(total, hv))
    conv_w = rng.normal(0.0, 0.4, size=(conv_dim, 4))
    a_log = rng.uniform(-2.0, 0.0, size=(hv,))
    dt_bias = rng.uniform(-1.0, 2.0, size=(hv,))
    norm_w = rng.uniform(0.5, 1.5, size=(hd,))

    # 2D and 3D z produce identical outputs.
    res_3d = gdn_layer_ref(
        qkv, z_3d, a, b, conv_w, a_log, dt_bias, norm_w, n_k_heads=hk, n_v_heads=hv, head_k_dim=hd, head_v_dim=hd
    )
    res_2d = gdn_layer_ref(
        qkv, z_2d, a, b, conv_w, a_log, dt_bias, norm_w, n_k_heads=hk, n_v_heads=hv, head_k_dim=hd, head_v_dim=hd
    )
    assert np.array_equal(res_3d.out_f64, res_2d.out_f64)

    # Isolated fork: each question block matches standalone [STATE, Q_j], and mutating Q_1 leaves STATE/Q_0 exact.
    iso = gdn_layer_ref(
        qkv,
        z_3d,
        a,
        b,
        conv_w,
        a_log,
        dt_bias,
        norm_w,
        n_k_heads=hk,
        n_v_heads=hv,
        head_k_dim=hd,
        head_v_dim=hd,
        isolated_segments=(segments,),
    )
    solo_q0 = gdn_layer_ref(
        qkv[:11],
        z_3d[:11],
        a[:11],
        b[:11],
        conv_w,
        a_log,
        dt_bias,
        norm_w,
        n_k_heads=hk,
        n_v_heads=hv,
        head_k_dim=hd,
        head_v_dim=hd,
    )
    q1_idx = np.r_[0:7, 11:16]
    solo_q1 = gdn_layer_ref(
        qkv[q1_idx],
        z_3d[q1_idx],
        a[q1_idx],
        b[q1_idx],
        conv_w,
        a_log,
        dt_bias,
        norm_w,
        n_k_heads=hk,
        n_v_heads=hv,
        head_k_dim=hd,
        head_v_dim=hd,
    )
    assert np.allclose(iso.out_f64[:11], solo_q0.out_f64, rtol=0.0, atol=1e-13)
    assert np.allclose(iso.out_f64[11:], solo_q1.out_f64[7:], rtol=0.0, atol=1e-13)

    qkv_mut = qkv.copy()
    qkv_mut[11:] += 20.0
    iso_mut = gdn_layer_ref(
        qkv_mut,
        z_3d,
        a,
        b,
        conv_w,
        a_log,
        dt_bias,
        norm_w,
        n_k_heads=hk,
        n_v_heads=hv,
        head_k_dim=hd,
        head_v_dim=hd,
        isolated_segments=(segments,),
    )
    assert np.array_equal(iso_mut.out_f64[:11], iso.out_f64[:11])
    assert not np.array_equal(iso_mut.out_f64[11:], iso.out_f64[11:])

    # State-only isolated unit (zero question blocks) also works.
    state_only = gdn_layer_ref(
        qkv[:7],
        z_3d[:7],
        a[:7],
        b[:7],
        conv_w,
        a_log,
        dt_bias,
        norm_w,
        n_k_heads=hk,
        n_v_heads=hv,
        head_k_dim=hd,
        head_v_dim=hd,
        isolated_segments=((7,),),
    )
    assert np.allclose(state_only.out_f64, solo_q0.out_f64[:7], rtol=0.0, atol=1e-13)

    # Error checks.
    with pytest.raises(GoldenError, match="qkv shape"):
        gdn_layer_ref(
            qkv[:, :-1],
            z_3d,
            a,
            b,
            conv_w,
            a_log,
            dt_bias,
            norm_w,
            n_k_heads=hk,
            n_v_heads=hv,
            head_k_dim=hd,
            head_v_dim=hd,
        )
    with pytest.raises(GoldenError, match="z shape"):
        gdn_layer_ref(
            qkv,
            z_3d[:, :2, :],
            a,
            b,
            conv_w,
            a_log,
            dt_bias,
            norm_w,
            n_k_heads=hk,
            n_v_heads=hv,
            head_k_dim=hd,
            head_v_dim=hd,
        )
    with pytest.raises(GoldenError, match="cannot be combined"):
        gdn_layer_ref(
            qkv,
            z_3d,
            a,
            b,
            conv_w,
            a_log,
            dt_bias,
            norm_w,
            n_k_heads=hk,
            n_v_heads=hv,
            head_k_dim=hd,
            head_v_dim=hd,
            cu_seqlens=[0, total],
            isolated_segments=(segments,),
        )
    with pytest.raises(GoldenError, match="total length"):
        gdn_layer_ref(
            qkv,
            z_3d,
            a,
            b,
            conv_w,
            a_log,
            dt_bias,
            norm_w,
            n_k_heads=hk,
            n_v_heads=hv,
            head_k_dim=hd,
            head_v_dim=hd,
            isolated_segments=((5, 5),),
        )
    with pytest.raises(GoldenError, match="at least one unit"):
        build_isolated_prev_idx([])
    with pytest.raises(GoldenError, match="at least a state"):
        build_isolated_prev_idx([()])
    with pytest.raises(GoldenError, match="positive"):
        build_isolated_prev_idx([(4, 0)])


def test_apply_partial_rope_f64_exact_freq_and_signs() -> None:
    rng = np.random.default_rng(504)
    x = rng.normal(0.0, 1.0, size=(5, 2, 16))
    pos = np.array([0, 3, 7, 3, 12], dtype=np.int32)
    rot = apply_partial_rope_f64(x, pos, rotary_dim=8, rope_theta=10000.0)
    assert np.array_equal(rot[0], x[0])
    assert np.array_equal(rot[:, :, 8:], x[:, :, 8:])
    assert not np.array_equal(rot[1:, :, :8], x[1:, :, :8])

    # Exact scalar partial-RoPE check: inv_freq = 1 / theta**(2j / rotary_dim) and (j, j + rotary_dim // 2) signs.
    half = 4
    expected_rot = x.copy()
    wrong_denom = x.copy()
    wrong_sign = x.copy()
    for t_idx, p in enumerate(pos.tolist()):
        for j in range(half):
            angle = float(p) / (10000.0 ** (2.0 * j / 8.0))
            c, s = np.cos(angle), np.sin(angle)
            x1, x2 = x[t_idx, :, j], x[t_idx, :, j + half]
            expected_rot[t_idx, :, j] = x1 * c - x2 * s
            expected_rot[t_idx, :, j + half] = x2 * c + x1 * s

            wrong_sign[t_idx, :, j] = x1 * c + x2 * s
            wrong_sign[t_idx, :, j + half] = x2 * c - x1 * s

            angle_hd = float(p) / (10000.0 ** (2.0 * j / 16.0))
            c_hd, s_hd = np.cos(angle_hd), np.sin(angle_hd)
            wrong_denom[t_idx, :, j] = x1 * c_hd - x2 * s_hd
            wrong_denom[t_idx, :, j + half] = x2 * c_hd + x1 * s_hd

    assert np.allclose(rot, expected_rot, rtol=0.0, atol=1e-13)
    assert _rel_l2(wrong_denom, rot) > 0.1
    assert _rel_l2(wrong_sign, rot) > 0.1


def test_partial_rope_and_nonpaged_gated_fa2_invariants() -> None:
    rng = np.random.default_rng(505)
    # Bidirectional varlen & isolated_questions exact mask invariants.
    n_head, n_kv, hd = 4, 2, 16
    units = ((5, 3, 4), (4, 3))
    total = sum(sum(u) for u in units)
    q_proj = rng.normal(0.0, 0.8, size=(total, n_head * 2 * hd))
    k = rng.normal(0.0, 0.8, size=(total, n_kv, hd))
    v = rng.normal(0.0, 0.8, size=(total, n_kv, hd))
    q_nw = rng.uniform(-0.5, 0.7, size=(hd,))
    k_nw = rng.uniform(-0.5, 0.7, size=(hd,))
    cu_units = np.array([0, 12, 19], dtype=np.int32)
    iso_pos = build_isolated_positions(units)

    # 2D k/v input matches 3D k/v input bit-for-bit.
    bidir_3d = nonpaged_gated_fa2_ref(q_proj, k, v, q_nw, k_nw, iso_pos, cu_units, cu_units, rotary_dim=8)
    bidir_2d = nonpaged_gated_fa2_ref(
        q_proj, k.reshape(total, -1), v.reshape(total, -1), q_nw, k_nw, iso_pos, cu_units, cu_units, rotary_dim=8
    )
    assert np.array_equal(bidir_3d.o_gated_f64, bidir_2d.o_gated_f64)

    # Non-causal within sequence 0, isolated across sequences 0 and 1.
    v_mut_future = v.copy()
    v_mut_future[11] += 25.0
    bidir_future = nonpaged_gated_fa2_ref(
        q_proj, k, v_mut_future, q_nw, k_nw, iso_pos, cu_units, cu_units, rotary_dim=8
    )
    assert not np.array_equal(bidir_future.o_gated_f64[0], bidir_3d.o_gated_f64[0])
    assert np.array_equal(bidir_future.o_gated_f64[12:], bidir_3d.o_gated_f64[12:])

    # Asymmetric prune_last (including empty query sequence cu_q=[0, 0, 1]).
    sel_bidir = np.array([15], dtype=np.int32)
    prune_bidir = nonpaged_gated_fa2_ref(
        q_proj[sel_bidir], k, v, q_nw, k_nw, iso_pos, [0, 0, 1], cu_units, q_positions=iso_pos[sel_bidir], rotary_dim=8
    )
    assert np.allclose(prune_bidir.o_gated_f64, bidir_3d.o_gated_f64[sel_bidir], rtol=0.0, atol=1e-13)

    # Isolated questions mask: allowed = (key == STATE) | (query == key) | (query == STATE).
    iso_res = nonpaged_gated_fa2_ref(
        q_proj, k, v, q_nw, k_nw, iso_pos, cu_units, cu_units, isolated_segments=units, rotary_dim=8
    )
    # Mutating Q_1 ([8:12]) leaves Q_0 ([5:8]) and unit 1 ([12:19]) bit-exact, AND changes STATE ([0:5]).
    v_mut_q1 = v.copy()
    v_mut_q1[9] += 30.0
    iso_mut_q1 = nonpaged_gated_fa2_ref(
        q_proj, k, v_mut_q1, q_nw, k_nw, iso_pos, cu_units, cu_units, isolated_segments=units, rotary_dim=8
    )
    assert np.array_equal(iso_mut_q1.o_gated_f64[5:8], iso_res.o_gated_f64[5:8])
    assert np.array_equal(iso_mut_q1.o_gated_f64[12:], iso_res.o_gated_f64[12:])
    assert not np.array_equal(iso_mut_q1.o_gated_f64[:5], iso_res.o_gated_f64[:5])

    # Mutating STATE ([0:5]) changes Q_0 and Q_1; mutating future token inside Q_0 changes earlier Q_0.
    v_mut_state = v.copy()
    v_mut_state[2] += 30.0
    iso_mut_state = nonpaged_gated_fa2_ref(
        q_proj, k, v_mut_state, q_nw, k_nw, iso_pos, cu_units, cu_units, isolated_segments=units, rotary_dim=8
    )
    assert not np.array_equal(iso_mut_state.o_gated_f64[5:8], iso_res.o_gated_f64[5:8])
    assert not np.array_equal(iso_mut_state.o_gated_f64[8:12], iso_res.o_gated_f64[8:12])

    v_mut_q0_end = v.copy()
    v_mut_q0_end[7] += 30.0
    iso_mut_q0 = nonpaged_gated_fa2_ref(
        q_proj, k, v_mut_q0_end, q_nw, k_nw, iso_pos, cu_units, cu_units, isolated_segments=units, rotary_dim=8
    )
    assert not np.array_equal(iso_mut_q0.o_gated_f64[5], iso_res.o_gated_f64[5])
    assert np.array_equal(iso_mut_q0.o_gated_f64[8:12], iso_res.o_gated_f64[8:12])

    # Isolated prune_last with marker-only queries + empty unit 1 query slice.
    sel_iso = np.array([7, 11], dtype=np.int32)
    iso_prune = nonpaged_gated_fa2_ref(
        q_proj[sel_iso],
        k,
        v,
        q_nw,
        k_nw,
        iso_pos,
        [0, 2, 2],
        cu_units,
        isolated_segments=units,
        q_row_offsets=sel_iso,
        rotary_dim=8,
    )
    assert np.allclose(iso_prune.o_gated_f64, iso_res.o_gated_f64[sel_iso], rtol=0.0, atol=1e-13)


def test_partial_rope_and_fa2_validation_errors() -> None:
    x = np.ones((4, 2, 16), dtype=np.float64)
    pos = np.arange(4, dtype=np.int32)
    with pytest.raises(GoldenError, match="3D"):
        apply_partial_rope_f64(np.ones((4, 16)), pos, rotary_dim=8)
    with pytest.raises(GoldenError, match="rotary_dim"):
        apply_partial_rope_f64(x, pos, rotary_dim=7)
    with pytest.raises(GoldenError, match="rope_theta"):
        apply_partial_rope_f64(x, pos, rotary_dim=8, rope_theta=0.0)
    with pytest.raises(GoldenError, match="positions shape"):
        apply_partial_rope_f64(x, np.arange(3), rotary_dim=8)

    q_proj = np.ones((4, 4 * 2 * 16), dtype=np.float64)
    k = np.ones((4, 2, 16), dtype=np.float64)
    v = np.ones((4, 2, 16), dtype=np.float64)
    nw = np.zeros((16,), dtype=np.float64)
    cu = np.array([0, 4], dtype=np.int32)

    with pytest.raises(GoldenError, match="attn_scale"):
        nonpaged_gated_fa2_ref(q_proj, k, v, nw, nw, pos, cu, cu, attn_scale=0.0, rotary_dim=8)
    with pytest.raises(GoldenError, match="matching non-empty 1D"):
        nonpaged_gated_fa2_ref(q_proj, k, v, nw, np.zeros((8,)), pos, cu, cu, rotary_dim=8)
    with pytest.raises(GoldenError, match="q_proj shape"):
        nonpaged_gated_fa2_ref(np.ones((4, 15)), k, v, nw, nw, pos, cu, cu, rotary_dim=8)
    with pytest.raises(GoldenError, match="not divisible"):
        nonpaged_gated_fa2_ref(q_proj, np.ones((4, 15)), v, nw, nw, pos, cu, cu, rotary_dim=8)
    with pytest.raises(GoldenError, match="incompatible"):
        nonpaged_gated_fa2_ref(q_proj, np.ones((4,)), v, nw, nw, pos, cu, cu, rotary_dim=8)
    with pytest.raises(GoldenError, match="must match non-empty v"):
        nonpaged_gated_fa2_ref(q_proj, k, np.ones((3, 2, 16)), nw, nw, pos, cu, cu, rotary_dim=8)
    with pytest.raises(GoldenError, match="divisible by n_kv"):
        nonpaged_gated_fa2_ref(q_proj, np.ones((4, 3, 16)), np.ones((4, 3, 16)), nw, nw, pos, cu, cu, rotary_dim=8)
    with pytest.raises(GoldenError, match="cu_q length"):
        nonpaged_gated_fa2_ref(q_proj, k, v, nw, nw, pos, [0, 2, 4], cu, rotary_dim=8)
    with pytest.raises(GoldenError, match="positions shape"):
        nonpaged_gated_fa2_ref(q_proj, k, v, nw, nw, [0, 1], cu, cu, rotary_dim=8)
    with pytest.raises(GoldenError, match="q_positions or q_row_offsets"):
        nonpaged_gated_fa2_ref(q_proj[:2], k, v, nw, nw, pos, [0, 2], cu, rotary_dim=8)
    with pytest.raises(GoldenError, match="q_positions shape"):
        nonpaged_gated_fa2_ref(q_proj[:2], k, v, nw, nw, pos, [0, 2], cu, q_positions=[0], rotary_dim=8)
    with pytest.raises(GoldenError, match="q_row_offsets shape"):
        nonpaged_gated_fa2_ref(q_proj[:2], k, v, nw, nw, pos, [0, 2], cu, q_row_offsets=[0], rotary_dim=8)
    with pytest.raises(GoldenError, match="q_row_offsets entries"):
        nonpaged_gated_fa2_ref(q_proj[:2], k, v, nw, nw, pos, [0, 2], cu, q_row_offsets=[0, 9], rotary_dim=8)
    with pytest.raises(GoldenError, match="isolated_segments cumsum"):
        nonpaged_gated_fa2_ref(q_proj, k, v, nw, nw, pos, cu, cu, isolated_segments=((2, 1),), rotary_dim=8)
    with pytest.raises(GoldenError, match="q_row_offsets is required"):
        nonpaged_gated_fa2_ref(
            q_proj[:2], k, v, nw, nw, pos, [0, 2], cu, isolated_segments=((2, 2),), q_positions=[0, 1], rotary_dim=8
        )
    with pytest.raises(GoldenError, match="outside"):
        nonpaged_gated_fa2_ref(
            q_proj[:2],
            k,
            v,
            nw,
            nw,
            pos,
            [0, 1, 2],
            [0, 2, 4],
            isolated_segments=((2,), (2,)),
            q_row_offsets=[3, 2],
            rotary_dim=8,
        )


def _assert_decode_replay_invariants(reader: Any) -> None:
    init_state = reader.get_tensor("gdn_decode_replay.init_state")[None]
    init_conv = reader.get_tensor("gdn_decode_replay.init_conv")[None]
    cand_qkv = reader.get_tensor("gdn_decode_replay.cand_qkv")
    cand_z = reader.get_tensor("gdn_decode_replay.cand_z")
    cand_a = reader.get_tensor("gdn_decode_replay.cand_a")
    cand_b = reader.get_tensor("gdn_decode_replay.cand_b")
    next_qkv = reader.get_tensor("gdn_decode_replay.next_qkv")
    next_z = reader.get_tensor("gdn_decode_replay.next_z")
    next_a = reader.get_tensor("gdn_decode_replay.next_a")
    next_b = reader.get_tensor("gdn_decode_replay.next_b")
    conv_w = reader.get_tensor("gdn_decode_replay.conv_w")
    a_log = reader.get_tensor("gdn_decode_replay.a_log")
    dt_bias = reader.get_tensor("gdn_decode_replay.dt_bias")
    norm_w = reader.get_tensor("gdn_decode_replay.norm_w")
    cand_out_ref = reader.get_tensor("gdn_decode_replay.cand_out_ref_f32")

    for accept_k in (5, 8):
        joined = gdn_layer_ref(
            np.concatenate([cand_qkv[:accept_k], next_qkv], axis=0),
            np.concatenate([cand_z[:accept_k], next_z], axis=0),
            np.concatenate([cand_a[:accept_k], next_a], axis=0),
            np.concatenate([cand_b[:accept_k], next_b], axis=0),
            conv_w,
            a_log,
            dt_bias,
            norm_w,
            gate_kind="silu",
            initial_state=init_state,
            initial_conv=init_conv,
        )
        resumed = gdn_layer_ref(
            next_qkv,
            next_z,
            next_a,
            next_b,
            conv_w,
            a_log,
            dt_bias,
            norm_w,
            gate_kind="silu",
            initial_state=reader.get_tensor(f"gdn_decode_replay.accept{accept_k}_state_ref")[None],
            initial_conv=reader.get_tensor(f"gdn_decode_replay.accept{accept_k}_conv_ref")[None],
        )
        next_out_ref = reader.get_tensor(f"gdn_decode_replay.accept{accept_k}_next_out_ref_f32")
        next_conv_ref = reader.get_tensor(f"gdn_decode_replay.accept{accept_k}_next_conv_ref")
        assert np.allclose(joined.out_f32[:accept_k], cand_out_ref[:accept_k], atol=1e-6)
        assert np.allclose(joined.out_f32[accept_k:], next_out_ref, atol=1e-6)
        assert np.allclose(joined.final_conv_f32[0], next_conv_ref, atol=1e-6)
        assert np.allclose(resumed.out_f32, next_out_ref, atol=1e-5)
        assert np.allclose(resumed.final_conv_f32[0], next_conv_ref, atol=1e-6)

    assert (
        _rel_l2(
            reader.get_tensor("gdn_decode_replay.accept5_next_out_ref_f32"),
            reader.get_tensor("gdn_decode_replay.accept8_next_out_ref_f32"),
        )
        > 0.1
    )


def _assert_gdn_silu_mutation_guards(reader: Any, silu_out: np.ndarray) -> None:
    conv_out = reader.get_tensor("gdn_silu_seq.conv_out_ref").astype(np.float64)
    key_dim = GDN_N_K_HEADS * GDN_HEAD_DIM
    q_part = conv_out[:, :key_dim].reshape(73, GDN_N_K_HEADS, GDN_HEAD_DIM)
    k_part = conv_out[:, key_dim : 2 * key_dim].reshape(73, GDN_N_K_HEADS, GDN_HEAD_DIM)
    v_part = conv_out[:, 2 * key_dim :].reshape(73, GDN_N_V_HEADS, GDN_HEAD_DIM)
    g_ref = reader.get_tensor("gdn_silu_seq.g_ref").astype(np.float64)
    beta_ref = reader.get_tensor("gdn_silu_seq.beta_ref").astype(np.float64)
    core_ref = reader.get_tensor("gdn_silu_seq.core_out_ref").astype(np.float64)
    core_mod, _ = gdn_recurrence_ref(
        np.concatenate([q_part, q_part], axis=1),
        np.concatenate([k_part, k_part], axis=1),
        v_part,
        g_ref,
        beta_ref,
        n_k_heads=GDN_N_V_HEADS,
        n_v_heads=GDN_N_V_HEADS,
    )
    assert _rel_l2(core_mod, core_ref) > 0.5

    z_silu = reader.get_tensor("gdn_silu_seq.z").astype(np.float64)
    norm_w = reader.get_tensor("gdn_silu_seq.norm_w").astype(np.float64)
    direct_norm = rmsnorm_gated_ref(core_ref, z_silu, norm_w, "silu")
    assert _rel_l2(direct_norm, silu_out) < 1e-6
    wrong_one_plus = rmsnorm(core_ref, norm_w, eps=1e-6, weight_offset=1.0) * (z_silu / (1.0 + np.exp(-z_silu)))
    assert _rel_l2(wrong_one_plus, silu_out) > 0.5


def test_generate_gdn_ref_package_contents_and_asymmetry_guards(tmp_path: Path) -> None:
    pkg_dir = tmp_path / "phase11_gdn_ref"
    manifest = generate_gdn_ref_package(pkg_dir)
    assert verify_package(pkg_dir) == manifest

    with safe_open(str(pkg_dir / TENSORS_FILENAME), framework="numpy") as reader:
        names = set(reader.keys())
        for required in (
            "gdn_silu_seq.out_ref_f32",
            "gdn_silu_seq.out_ref_bf16",
            "gdn_silu_seq.final_state_ref",
            "gdn_sigmoid_seq.out_ref_f32",
            "gdn_varlen_sep.final_state_ref",
            "gdn_isolated_fork.prev_idx",
            "gdn_isolated_fork.state_final_ref",
            "gdn_decode_replay.accept5_state_ref",
            "gdn_decode_replay.accept8_state_ref",
            "attn_bidir_varlen.q_prepped_ref",
            "attn_bidir_varlen.o_prune_last_ref",
            "attn_isolated.q_prepped_ref",
            "attn_isolated.k_prepped_ref",
            "attn_isolated.o_gated_ref",
            "attn_isolated.o_prune_last_ref",
        ):
            assert required in names

        # Check key shapes and dtypes.
        silu_out = reader.get_tensor("gdn_silu_seq.out_ref_f32")
        assert silu_out.shape == (73, GDN_N_V_HEADS, GDN_HEAD_DIM)
        assert reader.get_tensor("gdn_silu_seq.out_ref_bf16").dtype == np.dtype(ml_dtypes.bfloat16)
        assert reader.get_tensor("gdn_varlen_sep.final_state_ref").shape == (
            3,
            GDN_N_V_HEADS,
            GDN_HEAD_DIM,
            GDN_HEAD_DIM,
        )
        assert reader.get_tensor("gdn_isolated_fork.prev_idx").shape == (GDN_CONV_HISTORY, 60)
        assert reader.get_tensor("gdn_decode_replay.init_conv").shape == (GDN_CONV_DIM, GDN_CONV_HISTORY)
        assert reader.get_tensor("attn_bidir_varlen.q_prepped_ref").shape == (73, ATTN_N_HEAD, ATTN_HEAD_DIM)
        assert reader.get_tensor("attn_bidir_varlen.k_prepped_ref").shape == (73, ATTN_N_KV, ATTN_HEAD_DIM)
        assert reader.get_tensor("attn_isolated.q_prepped_ref").shape == (99, ATTN_N_HEAD, ATTN_HEAD_DIM)
        assert reader.get_tensor("attn_isolated.k_prepped_ref").shape == (99, ATTN_N_KV, ATTN_HEAD_DIM)

        _assert_decode_replay_invariants(reader)

        # Verify prune_last matches sliced full gated attention output.
        bidir_full = reader.get_tensor("attn_bidir_varlen.o_gated_ref")
        bidir_off = reader.get_tensor("attn_bidir_varlen.prune_q_row_offsets")
        assert np.allclose(reader.get_tensor("attn_bidir_varlen.o_prune_last_ref"), bidir_full[bidir_off], atol=1e-6)

        iso_full = reader.get_tensor("attn_isolated.o_gated_ref")
        iso_off = reader.get_tensor("attn_isolated.prune_q_row_offsets")
        assert np.allclose(reader.get_tensor("attn_isolated.o_prune_last_ref"), iso_full[iso_off], atol=1e-6)

        # Asymmetric head & (1+w) mutation guards on gdn_silu_seq: both bugs must explode.
        _assert_gdn_silu_mutation_guards(reader, silu_out)
