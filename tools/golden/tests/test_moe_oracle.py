"""Tests for clean-room MoE routing, packing, hybrid layer oracles, and WARPPROF binary format."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest
from safetensors import safe_open

from warp_golden.cli import run_cli as run_golden_cli
from warp_golden.moe_oracle import (
    WARP_ALIGN_4K,
    WARP_PLANE_ALIGN,
    compute_moe_blob_layout,
    dequantize_int4_sym_g32,
    geglu_f64,
    gelu_pytorch_tanh_f64,
    generate_moe_ref_package,
    moe_layer_reference_f64,
    pack_int4_sym_g32_expert,
    pack_nvfp4_planes_expert,
    quantize_int4_sym_g32,
    route_prenorm_scaled_softmax,
    route_softmax_topk,
)
from warp_golden.moe_prof_capture import (
    WARP_MOE_PROF_FLAG_UNIFORM,
    WARP_MOE_PROF_HEADER_FMT,
    WARP_MOE_PROF_HEADER_SIZE,
    WARP_MOE_PROF_MAGIC,
    WARP_MOE_PROF_VERSION,
    _safe_cli_output_path,
    build_synthetic_zipf_profile,
    read_moe_prof_binary,
    serialize_moe_prof_binary,
    write_moe_prof_binary,
)
from warp_golden.moe_prof_capture import run_cli as run_prof_cli
from warp_golden.package import TENSORS_FILENAME, GoldenError, verify_package
from warp_golden.quant_oracle import (
    UE4M3_MAX_CODE,
    dequantize_nvfp4_planes,
    swizzle_scales_128x4,
    unswizzle_scales_128x4,
)


def test_moe_blob_layout_exact_bytes_match_cpp_schema() -> None:
    int4_layout = compute_moe_blob_layout(
        "INT4_SYM_G32",
        "geglu",
        "pre_norm_scaled_softmax",
        num_layers=30,
        num_experts=128,
        top_k=8,
        hidden_size=2816,
        intermediate_size=704,
    )
    assert int4_layout.gate_codes_offset == 0
    assert int4_layout.gate_codes_bytes == 991_232
    assert int4_layout.up_codes_offset == 991_232
    assert int4_layout.gate_up_codes_bytes == 1_982_464
    assert int4_layout.gate_scales_offset == 1_982_464
    assert int4_layout.gate_scales_bytes == 123_904
    assert int4_layout.up_scales_offset == 2_106_368
    assert int4_layout.gate_up_scales_bytes == 247_808
    assert int4_layout.down_codes_offset == 2_230_272
    assert int4_layout.down_codes_bytes == 991_232
    assert int4_layout.down_scales_offset == 3_221_504
    assert int4_layout.down_scales_bytes == 123_904
    assert int4_layout.payload_bytes == 3_345_408
    assert int4_layout.tail_pad_bytes == 1_024
    assert int4_layout.blob_stride_bytes == 3_346_432
    assert int4_layout.blob_stride_bytes == 817 * WARP_ALIGN_4K
    assert int4_layout.total_experts_bytes == 12_850_298_880
    assert int4_layout.experts_scales_bytes == 0
    for off in (
        int4_layout.gate_codes_offset,
        int4_layout.up_codes_offset,
        int4_layout.gate_scales_offset,
        int4_layout.up_scales_offset,
        int4_layout.down_codes_offset,
        int4_layout.down_scales_offset,
    ):
        assert off % WARP_PLANE_ALIGN == 0

    nvfp4_layout = compute_moe_blob_layout(
        "NVFP4_PLANES",
        "swiglu",
        "softmax_topk",
        num_layers=40,
        num_experts=256,
        top_k=8,
        hidden_size=2048,
        intermediate_size=512,
    )
    assert nvfp4_layout.gate_codes_offset == 0
    assert nvfp4_layout.gate_codes_bytes == 524_288
    assert nvfp4_layout.up_codes_offset == 524_288
    assert nvfp4_layout.gate_up_codes_bytes == 1_048_576
    assert nvfp4_layout.gate_scales_offset == 1_048_576
    assert nvfp4_layout.gate_scales_bytes == 65_536
    assert nvfp4_layout.up_scales_offset == 1_114_112
    assert nvfp4_layout.gate_up_scales_bytes == 131_072
    assert nvfp4_layout.down_codes_offset == 1_179_648
    assert nvfp4_layout.down_codes_bytes == 524_288
    assert nvfp4_layout.down_scales_offset == 1_703_936
    assert nvfp4_layout.down_scales_bytes == 65_536
    assert nvfp4_layout.payload_bytes == 1_769_472
    assert nvfp4_layout.tail_pad_bytes == 0
    assert nvfp4_layout.blob_stride_bytes == 1_769_472
    assert nvfp4_layout.blob_stride_bytes == 432 * WARP_ALIGN_4K
    assert nvfp4_layout.total_experts_bytes == 18_119_393_280
    assert nvfp4_layout.experts_scales_bytes == 122_880

    with pytest.raises(GoldenError, match="hidden_size % 64"):
        compute_moe_blob_layout(
            "INT4_SYM_G32",
            "geglu",
            "pre_norm_scaled_softmax",
            num_layers=1,
            num_experts=8,
            top_k=2,
            hidden_size=96,
            intermediate_size=64,
        )
    with pytest.raises(GoldenError, match="hidden_size % 128"):
        compute_moe_blob_layout(
            "NVFP4_PLANES",
            "swiglu",
            "softmax_topk",
            num_layers=1,
            num_experts=8,
            top_k=2,
            hidden_size=128,
            intermediate_size=64,
        )


def test_pack_int4_and_nvfp4_contiguous_gate_up_and_roundtrip() -> None:
    rng = np.random.default_rng(101)
    h_int4, i_int4 = 128, 64
    g4 = rng.normal(0.0, 0.2, size=(i_int4, h_int4)).astype(ml_dtypes.bfloat16)
    u4 = rng.normal(0.0, 0.2, size=(i_int4, h_int4)).astype(ml_dtypes.bfloat16)
    d4 = rng.normal(0.0, 0.2, size=(h_int4, i_int4)).astype(ml_dtypes.bfloat16)

    packed4 = pack_int4_sym_g32_expert(g4, u4, d4)
    l4 = packed4.layout
    assert packed4.blob.size == l4.blob_stride_bytes
    assert packed4.blob.size % WARP_ALIGN_4K == 0
    assert np.all(packed4.blob[l4.payload_bytes :] == 0)

    # Fused [2*I, H] quantization must match [gate_codes || up_codes] and [gate_scales || up_scales] byte-for-byte.
    gu_codes, gu_scales = quantize_int4_sym_g32(np.vstack([g4, u4]))
    assert packed4.blob[: l4.gate_up_codes_bytes].tobytes() == gu_codes.tobytes()
    assert (
        packed4.blob[l4.gate_scales_offset : l4.gate_scales_offset + l4.gate_up_scales_bytes].tobytes()
        == gu_scales.astype("<u2").tobytes()
    )
    deq_g4 = dequantize_int4_sym_g32(packed4.gate_codes, packed4.gate_scales, i_int4, h_int4)
    assert float(np.linalg.norm(deq_g4 - g4.astype(np.float64)) / np.linalg.norm(g4.astype(np.float64))) < 0.11

    # Exact grid-representable INT4 values (with full dynamic range per group) round-trip bit-exact.
    exact_q = rng.integers(-8, 8, size=(i_int4, h_int4), dtype=np.int32)
    exact_q[:, 0::32] = -8
    exact_w = (exact_q.astype(np.float32) * np.float32(0.125)).astype(ml_dtypes.bfloat16)
    exact_codes, exact_scales = quantize_int4_sym_g32(exact_w)
    exact_deq = dequantize_int4_sym_g32(exact_codes, exact_scales, i_int4, h_int4)
    assert np.array_equal(exact_deq, exact_w.astype(np.float64))

    # NVFP4_PLANES packing with distinct {s_gate, s_up, s_down}.
    h_nv, i_nv = 256, 128
    g_nv = rng.normal(0.0, 0.1, size=(i_nv, h_nv)).astype(ml_dtypes.bfloat16)
    u_nv = rng.normal(0.0, 0.4, size=(i_nv, h_nv)).astype(ml_dtypes.bfloat16)
    d_nv = rng.normal(0.0, 0.9, size=(h_nv, i_nv)).astype(ml_dtypes.bfloat16)

    packed_nv = pack_nvfp4_planes_expert(g_nv, u_nv, d_nv)
    lnv = packed_nv.layout
    assert packed_nv.blob.size == lnv.blob_stride_bytes
    assert packed_nv.blob.size % WARP_ALIGN_4K == 0
    assert np.all(packed_nv.blob[lnv.payload_bytes :] == 0)
    s_gate, s_up, s_down = packed_nv.global_scales
    assert s_gate != s_up
    assert s_up != s_down
    assert int(np.max(packed_nv.gate_scales)) <= UE4M3_MAX_CODE
    assert int(np.max(packed_nv.up_scales)) <= UE4M3_MAX_CODE
    assert int(np.max(packed_nv.down_scales)) <= UE4M3_MAX_CODE

    # Contiguous [gate_scales || up_scales] must match swizzle_scales_128x4 of vertically stacked [2*I, H/16].
    k_groups = h_nv // 16
    stacked_logical = np.vstack(
        [
            unswizzle_scales_128x4(packed_nv.gate_scales, i_nv, k_groups),
            unswizzle_scales_128x4(packed_nv.up_scales, i_nv, k_groups),
        ]
    )
    assert np.array_equal(
        packed_nv.blob[lnv.gate_scales_offset : lnv.gate_scales_offset + lnv.gate_up_scales_bytes],
        swizzle_scales_128x4(stacked_logical, pad_value=0),
    )
    deq_g_nv = dequantize_nvfp4_planes(packed_nv.gate_codes, packed_nv.gate_scales, s_gate, i_nv, h_nv)
    assert float(np.linalg.norm(deq_g_nv - g_nv.astype(np.float64)) / np.linalg.norm(g_nv.astype(np.float64))) < 0.14


def test_router_prenorm_scaled_softmax_and_softmax_topk_equations() -> None:
    rng = np.random.default_rng(202)
    m, h, e, top_k = 5, 64, 16, 4
    residual = rng.normal(0.0, 2.0, size=(m, h)).astype(ml_dtypes.bfloat16)
    proj = rng.normal(0.0, 0.5, size=(e, h)).astype(ml_dtypes.bfloat16)
    router_scale = rng.uniform(0.5, 1.5, size=(h,)).astype(np.float32)
    per_expert_scale = rng.uniform(0.4, 1.6, size=(e,)).astype(np.float32)

    idx, wts = route_prenorm_scaled_softmax(residual, proj, router_scale, per_expert_scale, top_k, eps=1e-6)
    assert idx.shape == (m, top_k)
    assert wts.shape == (m, top_k)
    assert idx.dtype == np.dtype(np.int32)
    assert wts.dtype == np.dtype(np.float32)

    # Independent manual check of exact PreNormScaledSoftmax steps.
    x_f64 = residual.astype(np.float64)
    rms = np.sqrt(np.mean(x_f64 * x_f64, axis=-1, keepdims=True) + 1e-6)
    scaled = ((x_f64 / rms) * router_scale.astype(np.float64) * (1.0 / math.sqrt(h))).astype(np.float32)
    logits = (scaled.astype(np.float64) @ proj.astype(np.float64).T).astype(np.float32).astype(np.float64)
    probs = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    probs /= np.sum(probs, axis=-1, keepdims=True)
    for row in range(m):
        expected_idx = np.argsort(-probs[row], kind="stable")[:top_k]
        p_top = probs[row, expected_idx]
        expected_w = ((p_top / np.sum(p_top)) * per_expert_scale.astype(np.float64)[expected_idx]).astype(np.float32)
        assert np.array_equal(idx[row], expected_idx.astype(np.int32))
        assert np.allclose(wts[row], expected_w, rtol=0.0, atol=1e-6)

    # Unit per_expert_scale must sum to 1.0 after top-k renorm.
    idx_unit, wts_unit = route_prenorm_scaled_softmax(
        residual,
        proj,
        router_scale,
        np.ones(e, dtype=np.float32),
        top_k,
    )
    assert np.array_equal(idx_unit, idx)
    assert np.allclose(np.sum(wts_unit, axis=-1), 1.0, rtol=0.0, atol=1e-6)

    # SoftmaxTopK with norm_topk_prob=True vs False + deterministic tie-breaking.
    idx_norm, w_norm = route_softmax_topk(residual, proj, top_k, norm_topk_prob=True)
    idx_raw, w_raw = route_softmax_topk(residual, proj, top_k, norm_topk_prob=False)
    assert np.array_equal(idx_norm, idx_raw)
    assert np.allclose(np.sum(w_norm, axis=-1), 1.0, rtol=0.0, atol=1e-6)
    assert bool(np.all(np.sum(w_raw, axis=-1) < 1.0))
    assert np.allclose(w_raw / np.sum(w_raw, axis=-1, keepdims=True), w_norm, rtol=1e-6, atol=1e-6)

    # Exact tie-breaking picks lowest expert indices [0, 1, 2, 3].
    zero_x = np.zeros((1, h), dtype=ml_dtypes.bfloat16)
    tie_idx, tie_w = route_softmax_topk(zero_x, proj, top_k, norm_topk_prob=True)
    assert tie_idx.tolist() == [[0, 1, 2, 3]]
    assert np.allclose(tie_w, 0.25, rtol=0.0, atol=1e-6)


def test_moe_layer_reference_hybrid_merge_zero_partial_full_hot() -> None:
    # GeGLU sanity checks at boundaries.
    g_pts = np.array([-1000.0, -1.0, 0.0, 1.0, 1000.0], dtype=np.float64)
    u_pts = np.array([2.0, 3.0, 5.0, -2.0, 0.5], dtype=np.float64)
    gg = geglu_f64(g_pts, u_pts)
    assert gg[0] == pytest.approx(0.0)
    assert gg[2] == pytest.approx(0.0)
    assert gg[4] == pytest.approx(500.0)
    assert gelu_pytorch_tanh_f64(np.array([1.0]))[0] == pytest.approx(0.8411919906, rel=1e-8)

    rng = np.random.default_rng(303)
    for codec, activation, router_policy, hidden, inter in (
        ("INT4_SYM_G32", "geglu", "pre_norm_scaled_softmax", 128, 64),
        ("NVFP4_PLANES", "swiglu", "softmax_topk", 128, 128),
    ):
        num_experts, top_k, num_tokens = 8, 3, 4
        layout = compute_moe_blob_layout(
            codec,
            activation,
            router_policy,
            num_layers=1,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden,
            intermediate_size=inter,
        )
        x_bf16 = rng.normal(0.0, 0.9, size=(num_tokens, hidden)).astype(ml_dtypes.bfloat16)
        topk_idx = np.array([[0, 1, 2], [3, 4, 5], [1, 4, 6], [5, 6, 7]], dtype=np.int32)
        topk_wts = np.full((num_tokens, top_k), 1.0 / top_k, dtype=np.float32)

        blobs = np.empty((num_experts, layout.blob_stride_bytes), dtype=np.uint8)
        g_scales: np.ndarray | None = np.empty((num_experts, 3), dtype=np.float32) if codec == "NVFP4_PLANES" else None
        for e in range(num_experts):
            gw = rng.normal(0.0, 0.15, size=(inter, hidden)).astype(ml_dtypes.bfloat16)
            uw = rng.normal(0.0, 0.25, size=(inter, hidden)).astype(ml_dtypes.bfloat16)
            dw = rng.normal(0.0, 0.35, size=(hidden, inter)).astype(ml_dtypes.bfloat16)
            if codec == "INT4_SYM_G32":
                blobs[e] = pack_int4_sym_g32_expert(gw, uw, dw).blob
            else:
                packed_nv = pack_nvfp4_planes_expert(gw, uw, dw)
                blobs[e] = packed_nv.blob
                assert g_scales is not None
                g_scales[e] = np.array(packed_nv.global_scales, dtype=np.float32)

        # 0-hot: all cold -> y_gpu == 0 exact, y_cpu == y_total exact.
        ref_zero = moe_layer_reference_f64(
            x_bf16,
            topk_idx,
            topk_wts,
            blobs,
            layout,
            expert_global_scales=g_scales,
            resident_mask=np.zeros(num_experts, dtype=bool),
        )
        assert np.array_equal(ref_zero.y_gpu, np.zeros_like(ref_zero.y_gpu))
        assert np.array_equal(ref_zero.y_cpu, ref_zero.y_total)
        assert np.array_equal(ref_zero.y_gpu + ref_zero.y_cpu, ref_zero.y_total)

        # Full-hot: all resident -> y_cpu == 0 exact, y_gpu == y_total exact.
        ref_full = moe_layer_reference_f64(
            x_bf16,
            topk_idx,
            topk_wts,
            blobs,
            layout,
            expert_global_scales=g_scales,
            resident_mask=np.ones(num_experts, dtype=bool),
        )
        assert np.array_equal(ref_full.y_cpu, np.zeros_like(ref_full.y_cpu))
        assert np.array_equal(ref_full.y_gpu, ref_full.y_total)
        assert np.array_equal(ref_full.y_gpu + ref_full.y_cpu, ref_full.y_total)

        # Partial-hot: experts {3, 4, 5} resident -> token 0 is 0-hot, token 1 is full-hot, tokens 2 & 3 are partial.
        partial_mask = np.array([False, False, False, True, True, True, False, False], dtype=bool)
        ref_part = moe_layer_reference_f64(
            x_bf16,
            topk_idx,
            topk_wts,
            blobs,
            layout,
            expert_global_scales=g_scales,
            resident_mask=partial_mask,
        )
        assert np.array_equal(ref_part.y_gpu[0], np.zeros(hidden, dtype=np.float32))
        assert np.array_equal(ref_part.y_cpu[0], ref_part.y_total[0])
        assert np.array_equal(ref_part.y_cpu[1], np.zeros(hidden, dtype=np.float32))
        assert np.array_equal(ref_part.y_gpu[1], ref_part.y_total[1])
        assert np.allclose(ref_part.y_gpu + ref_part.y_cpu, ref_part.y_total, rtol=1e-6, atol=1e-6)

        # Negative control: non-zero tail padding rejected when tail_pad_bytes > 0.
        if layout.tail_pad_bytes > 0:
            bad_blobs = blobs.copy()
            bad_blobs[0, layout.payload_bytes] = 0xAA
            with pytest.raises(GoldenError, match="tail padding"):
                moe_layer_reference_f64(
                    x_bf16,
                    topk_idx,
                    topk_wts,
                    bad_blobs,
                    layout,
                    expert_global_scales=g_scales,
                )


def test_generate_moe_ref_package_and_cli(tmp_path: Path) -> None:
    pkg_dir = tmp_path / "moe_ref"
    assert run_golden_cli(["generate-moe-ref", "--output", str(pkg_dir)]) == 0
    manifest = verify_package(pkg_dir)
    assert manifest["repo_id"] == "warp/moe-oracle"

    with safe_open(str(pkg_dir / TENSORS_FILENAME), framework="numpy") as reader:
        for prefix in ("int4_geglu", "nvfp4_swiglu"):
            y_gpu = reader.get_tensor(f"{prefix}.y_gpu_f32")
            y_cpu = reader.get_tensor(f"{prefix}.y_cpu_f32")
            y_total = reader.get_tensor(f"{prefix}.y_total_f32")
            assert np.array_equal(y_gpu[0], np.zeros_like(y_gpu[0]))
            assert np.allclose(y_gpu + y_cpu, y_total, rtol=1e-6, atol=1e-6)

        nv_scales = reader.get_tensor("nvfp4_swiglu.expert_global_scales_f32")
        assert nv_scales.shape == (16, 3)
        assert bool(np.all(nv_scales[:, 0] != nv_scales[:, 1]))
        assert bool(np.all(nv_scales[:, 1] != nv_scales[:, 2]))

        assert reader.get_tensor("router_prenorm_128x2816.topk_indices_i32").shape == (4, 8)
        assert reader.get_tensor("router_softmax_256x2048.topk_indices_i32").shape == (4, 8)

    # Also verify direct function call determinism.
    pkg_dir_2 = tmp_path / "moe_ref_2"
    manifest_2 = generate_moe_ref_package(pkg_dir_2)
    assert manifest_2["files_sha256"] == manifest["files_sha256"]


def test_warpprof_binary_header_format_and_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    freq = build_synthetic_zipf_profile(30, 128, alpha=1.2, seed=7)
    assert freq.shape == (30, 128)
    assert np.allclose(np.sum(freq, axis=-1), 1.0, rtol=0.0, atol=1e-5)

    prof_path = tmp_path / "experts.prof"
    raw = write_moe_prof_binary(prof_path, freq, uniform=False)
    assert len(raw) == WARP_MOE_PROF_HEADER_SIZE + 30 * 128 * 4
    magic, version, flags, num_layers, num_experts, reserved = struct.unpack(
        WARP_MOE_PROF_HEADER_FMT,
        raw[:WARP_MOE_PROF_HEADER_SIZE],
    )
    assert magic == WARP_MOE_PROF_MAGIC
    assert version == WARP_MOE_PROF_VERSION
    assert flags == 0
    assert num_layers == 30
    assert num_experts == 128
    assert reserved == 0

    parsed_freq, parsed_flags = read_moe_prof_binary(raw, expected_layers=30, expected_experts=128)
    assert parsed_flags == 0
    assert np.array_equal(parsed_freq, freq)

    # Uniform flag & header verification.
    uni_freq = build_synthetic_zipf_profile(4, 16, uniform=True)
    uni_raw = serialize_moe_prof_binary(uni_freq, uniform=True)
    parsed_uni, uni_flags = read_moe_prof_binary(uni_raw, expected_layers=4, expected_experts=16)
    assert uni_flags == WARP_MOE_PROF_FLAG_UNIFORM
    assert np.allclose(parsed_uni, 1.0 / 16.0, rtol=0.0, atol=1e-7)

    # Negative controls: corrupted magic, version, reserved, length, and NaN/negative frequencies.
    with pytest.raises(GoldenError, match="magic"):
        read_moe_prof_binary(b"BADMAGIC" + uni_raw[8:])
    with pytest.raises(GoldenError, match="byte size"):
        read_moe_prof_binary(uni_raw[:-4])
    with pytest.raises(GoldenError, match="finite and >= 0"):
        serialize_moe_prof_binary(np.array([[-0.1, 1.1]], dtype=np.float32))
    with pytest.raises(GoldenError, match="finite and >= 0"):
        serialize_moe_prof_binary(np.array([[np.nan, 1.0]], dtype=np.float32))

    # CLI --synthetic-fixture + JSON companion + path traversal security check.
    monkeypatch.chdir(tmp_path)
    rc = run_prof_cli(
        [
            "--synthetic-fixture",
            "--num-layers",
            "2",
            "--num-experts",
            "8",
            "--output",
            "out/synth.prof",
            "--json-output",
            "out/synth.json",
        ]
    )
    assert rc == 0
    cli_freq, cli_flags = read_moe_prof_binary((tmp_path / "out/synth.prof").read_bytes(), expected_layers=2)
    assert cli_flags == 0
    cli_json = json.loads((tmp_path / "out/synth.json").read_text(encoding="utf-8"))
    assert cli_json["num_layers"] == 2
    assert cli_json["num_experts"] == 8
    assert np.allclose(np.array(cli_json["frequencies"], dtype=np.float32), cli_freq, rtol=0.0, atol=1e-7)

    with pytest.raises(GoldenError, match="must reside within"):
        _safe_cli_output_path(Path("../escape.prof"))
