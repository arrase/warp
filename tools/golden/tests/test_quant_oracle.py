"""Tests for pure-NumPy FP64/FP32 quantization and elementwise oracles."""

from __future__ import annotations

from pathlib import Path

import ml_dtypes
import numpy as np
import pytest
from safetensors import safe_open

from warp_golden.package import TENSORS_FILENAME, GoldenError, verify_package
from warp_golden.quant_oracle import (
    BF16_POS_QNAN,
    E2M1_NUM_CODES,
    E4M3_MAX_FINITE,
    E4M3_NEG_NAN,
    E4M3_NUM_CODES,
    E4M3_POS_NAN,
    PPLX_HIDDEN_SIZE,
    PPLX_INTERMEDIATE_SIZE,
    STUDENT_T_ROWS,
    UE4M3_MAX_CODE,
    UE4M3_MIN_POS,
    UE4M3_UNIT_CODE,
    _f32_div_by_product,
    dequantize_fp8,
    dequantize_nvfp4_planes,
    e2m1_all16_bf16_u16,
    e2m1_lut_f64,
    e4m3_all256_bf16_u16,
    e4m3_lut_f64,
    f32_to_e2m1_rn_satfinite,
    f32_to_e4m3_rn_satfinite,
    gemm_f64,
    gemm_fp8_f64,
    gemm_nvfp4_f64,
    generate_quant_ref_package,
    nvfp4_scale_bytes,
    nvfp4_scale_index,
    quantize_act_fp8,
    quantize_act_nvfp4_g16,
    rmsnorm,
    swiglu_bf16,
    swiglu_f64,
    swizzle_scales_128x4,
    unswizzle_scales_128x4,
)


def test_e2m1_and_e4m3_luts_and_narrow_bf16_exhaustive() -> None:
    e2_lut = e2m1_lut_f64()
    assert e2_lut.shape == (E2M1_NUM_CODES,)
    expected_pos = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)
    assert np.array_equal(e2_lut[:8], expected_pos)
    assert np.array_equal(e2_lut[8:], -expected_pos)
    assert not bool(np.signbit(e2_lut[0]))
    assert bool(np.signbit(e2_lut[8]))

    e2_u16 = e2m1_all16_bf16_u16()
    assert e2_u16.dtype == np.dtype(np.uint16)
    assert e2_u16[0] == 0x0000
    assert e2_u16[8] == 0x8000
    assert e2_u16[2] == 0x3F80
    assert e2_u16[7] == 0x40C0
    assert e2_u16[15] == 0xC0C0
    e2_ml = np.arange(16, dtype=np.uint8).view(ml_dtypes.float4_e2m1fn)
    e2_ml_u16 = e2_ml.astype(np.float16).astype(np.float32).astype(ml_dtypes.bfloat16).view(np.uint16)
    assert np.array_equal(e2_u16, e2_ml_u16)

    e4_lut = e4m3_lut_f64()
    assert e4_lut.shape == (E4M3_NUM_CODES,)
    assert e4_lut[0x00] == 0.0
    assert not bool(np.signbit(e4_lut[0x00]))
    assert e4_lut[0x80] == 0.0
    assert bool(np.signbit(e4_lut[0x80]))
    assert e4_lut[0x01] == UE4M3_MIN_POS
    assert e4_lut[0x07] == 7.0 * UE4M3_MIN_POS
    assert e4_lut[0x08] == 2.0**-6
    assert e4_lut[UE4M3_UNIT_CODE] == 1.0
    assert e4_lut[UE4M3_MAX_CODE] == E4M3_MAX_FINITE
    assert e4_lut[0xFE] == -E4M3_MAX_FINITE
    assert np.isnan(e4_lut[E4M3_POS_NAN])
    assert np.isnan(e4_lut[E4M3_NEG_NAN])

    e4_u16 = e4m3_all256_bf16_u16()
    assert e4_u16.dtype == np.dtype(np.uint16)
    assert e4_u16[0x00] == 0x0000
    assert e4_u16[0x80] == 0x8000
    assert e4_u16[0x01] == 0x3B00
    assert e4_u16[UE4M3_UNIT_CODE] == 0x3F80
    assert e4_u16[UE4M3_MAX_CODE] == 0x43E0
    assert e4_u16[E4M3_POS_NAN] == BF16_POS_QNAN
    assert e4_u16[E4M3_NEG_NAN] == BF16_POS_QNAN

    e4_ml = np.arange(256, dtype=np.uint8).view(ml_dtypes.float8_e4m3fn)
    ml_bf16_u16 = e4_ml.astype(np.float16).astype(np.float32).astype(ml_dtypes.bfloat16).view(np.uint16)
    finite_codes = [c for c in range(E4M3_NUM_CODES) if c not in (E4M3_POS_NAN, E4M3_NEG_NAN)]
    assert np.array_equal(e4_u16[finite_codes], ml_bf16_u16[finite_codes])


def test_f32_to_e4m3_and_e2m1_rne_satfinite_edge_cases() -> None:
    # Exhaustively match ml_dtypes on all 65,280 finite BF16 values (with satfinite clip at +-448).
    all_bf16 = np.arange(65536, dtype=np.uint16).view(ml_dtypes.bfloat16)
    finite_f32 = all_bf16[np.isfinite(all_bf16)].astype(np.float32)

    got_e4 = f32_to_e4m3_rn_satfinite(finite_f32)
    ref_e4 = np.clip(finite_f32, np.float32(-448.0), np.float32(448.0)).astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    assert np.array_equal(got_e4, ref_e4)

    # Verify -0.0 preservation and overflow saturation (never NaN 0x7F/0xFF).
    next_sub = np.nextafter(np.float32(2.0**-10), np.float32(1.0))
    special = np.array([0.0, -0.0, 2.0**-10, next_sub, 448.0, 500.0, -1e9], dtype=np.float32)
    got_special = f32_to_e4m3_rn_satfinite(special)
    assert got_special.tolist() == [0x00, 0x80, 0x00, 0x01, 0x7E, 0x7E, 0xFE]

    # Exact E2M1 tie-to-even midpoints, -0.0, and saturation.
    e2_pts = np.array(
        [0.0, -0.0, 0.25, 0.251, 0.749, 0.75, 1.25, 1.251, 1.75, 2.5, 2.501, 3.5, 5.0, 5.001, 100.0, -5.0, -5.001],
        dtype=np.float32,
    )
    got_e2 = f32_to_e2m1_rn_satfinite(e2_pts)
    ref_e2 = e2_pts.astype(ml_dtypes.float4_e2m1fn).view(np.uint8)
    assert np.array_equal(got_e2, ref_e2)

    with pytest.raises(GoldenError, match="NaN"):
        f32_to_e4m3_rn_satfinite(np.array([np.nan], dtype=np.float32))
    with pytest.raises(GoldenError, match="NaN"):
        f32_to_e2m1_rn_satfinite(np.array([np.nan], dtype=np.float32))


def test_swizzle_128x4_bijection_and_scalar_index_parity() -> None:
    rng = np.random.default_rng(77)
    for rows, k in [(1, 16), (5, 32), (17, 64), (128, 64), (133, 80), (260, 128)]:
        k_groups = k // 16
        logical = rng.integers(1, UE4M3_MAX_CODE + 1, size=(rows, k_groups), dtype=np.uint8)
        swizzled = swizzle_scales_128x4(logical, pad_value=0)
        assert swizzled.size == nvfp4_scale_bytes(rows, k)

        # Verify every logical (r, kg) lands at the exact scalar nvfp4_scale_index offset and is unique.
        seen_offsets: set[int] = set()
        for r in range(rows):
            for kg in range(k_groups):
                off = nvfp4_scale_index(r, kg, k)
                assert off not in seen_offsets
                seen_offsets.add(off)
                assert swizzled[off] == logical[r, kg]

        # Every padded cell outside logical [rows, k_groups] MUST be 0x00.
        for off in range(swizzled.size):
            if off not in seen_offsets:
                assert swizzled[off] == 0x00

        recovered = unswizzle_scales_128x4(swizzled, rows, k_groups)
        assert np.array_equal(recovered, logical)


def test_quantize_act_fp8_edge_cases_and_dequant() -> None:
    zeros = np.zeros((4, 32), dtype=ml_dtypes.bfloat16)
    z_codes, z_scale = quantize_act_fp8(zeros)
    assert z_scale == 1.0
    assert np.all(z_codes == 0)

    # When amax == 0.0, BF16 -0.0 (0x8000) must map to E4M3 -0.0 (0x80), matching act_fp8.cu.
    signed_zero_bits = np.array([[0x0000, 0x8000, 0x8000, 0x0000]], dtype=np.uint16)
    signed_zeros = signed_zero_bits.view(ml_dtypes.bfloat16)
    sz_codes, sz_scale = quantize_act_fp8(signed_zeros)
    assert sz_scale == 1.0
    assert sz_codes.tolist() == [[0x00, 0x80, 0x80, 0x00]]

    x = np.array([[0.0, 224.0, -448.0, 112.0], [1.0, -2.0, 3.0, -4.0]], dtype=ml_dtypes.bfloat16)
    codes, scale = quantize_act_fp8(x)
    assert scale == pytest.approx(1.0)
    assert codes[0, 2] == 0xFE
    deq = dequantize_fp8(codes, scale)
    assert np.allclose(deq, x.astype(np.float64), rtol=0.0, atol=1e-6)

    # Verify exact single-rounding FP32 division (matches __fdiv_rn in act_fp8.cu, not FP64 double rounding).
    rng = np.random.default_rng(42)
    rand_x = rng.normal(0.0, 7.0, size=(16, 64)).astype(ml_dtypes.bfloat16)
    rand_codes, rand_scale = quantize_act_fp8(rand_x)
    x32 = rand_x.astype(np.float32)
    expected_scale = np.divide(np.float32(np.max(np.abs(x32))), np.float32(E4M3_MAX_FINITE), dtype=np.float32)
    expected_codes = f32_to_e4m3_rn_satfinite(np.divide(x32, expected_scale, dtype=np.float32))
    assert rand_scale == float(expected_scale)
    assert np.array_equal(rand_codes, expected_codes)

    # Red control: NaN FP8 codes are rejected.
    with pytest.raises(GoldenError, match="NaN byte"):
        dequantize_fp8(np.array([[0x00, 0x7F]], dtype=np.uint8), 1.0)
    with pytest.raises(GoldenError, match="NaN byte"):
        dequantize_fp8(np.array([[0x00, 0xFF]], dtype=np.uint8), 1.0)


def test_quantize_act_nvfp4_g16_boundaries_and_overflow_clamp() -> None:
    # 5 rows (non-128 multiple) x 64 cols (4 k-groups) with fixed_global_scale=1.0, weight_global_scale=2.5.
    x = np.zeros((5, 64), dtype=np.float32)
    x[0, 0:16] = 0.0  # identically-zero block -> 0x00
    x[0, 16:32] = 1e-6  # tiny non-zero block (< 6 * 2^-9) -> saturates to subnormal floor 0x01 (NEVER 0x00)
    x[0, 32:48] = 6.0 * 3.0 * UE4M3_MIN_POS  # subnormal 3 * 2^-9 -> 0x03
    x[0, 48:64] = 6.0  # unit scale -> 0x38
    x[1, 0:16] = 10000.0  # overflowing finite block (> 6 * 448) -> saturates to 0x7E (NEVER 0x7F or 0x00!)
    x[1, 16:32] = 6.0 * E4M3_MAX_FINITE  # exact max scale 448.0 -> 0x7E
    x[2:, :] = 1.5

    x_bf16 = x.astype(ml_dtypes.bfloat16)
    codes, scales, gs, alpha = quantize_act_nvfp4_g16(x_bf16, weight_global_scale=2.5, fixed_global_scale=1.0)
    assert codes.shape == (5, 32)
    assert scales.shape == (512,)
    assert gs == 1.0
    assert alpha == pytest.approx(2.5)
    assert int(np.max(scales)) <= UE4M3_MAX_CODE

    logical = unswizzle_scales_128x4(scales, 5, 4)
    assert logical[0, 0] == 0x00
    assert logical[0, 1] == 0x01
    assert logical[0, 2] == 0x03
    assert logical[0, 3] == UE4M3_UNIT_CODE
    assert logical[1, 0] == UE4M3_MAX_CODE
    assert logical[1, 1] == UE4M3_MAX_CODE
    # Zero block codes must all be 0x00.
    assert np.all(codes[0, 0:8] == 0x00)
    # Overflowing block elements saturate to +6.0 (nibble 0x7 -> packed byte 0x77).
    assert np.all(codes[1, 0:8] == 0x77)

    # Verify M-split invariance under fixed global scale.
    c_top, s_top, _, _ = quantize_act_nvfp4_g16(x_bf16[:2], weight_global_scale=2.5, fixed_global_scale=1.0)
    c_bot, s_bot, _, _ = quantize_act_nvfp4_g16(x_bf16[2:], weight_global_scale=2.5, fixed_global_scale=1.0)
    assert np.array_equal(np.vstack([c_top, c_bot]), codes)
    assert np.array_equal(
        np.vstack([unswizzle_scales_128x4(s_top, 2, 4), unswizzle_scales_128x4(s_bot, 3, 4)]),
        logical,
    )

    # Dynamic global scale on all-zero matrix (including BF16 -0.0) yields global_scale=1.0 and all-zero scales/codes.
    neg_zeros = np.full((3, 32), 0x8000, dtype=np.uint16).view(ml_dtypes.bfloat16)
    zc, zs, zgs, zalpha = quantize_act_nvfp4_g16(neg_zeros, weight_global_scale=0.5)
    assert zgs == 1.0
    assert zalpha == 0.5
    assert np.all(zc == 0)
    assert np.all(zs == 0)

    # Red control: dequantize_nvfp4_planes rejects illegal UE4M3 scale > 0x7E (0x7F and 0x80).
    for bad_scale in (0x7F, 0x80, 0xFF):
        bad_scales = scales.copy()
        bad_scales[0] = np.uint8(bad_scale)
        with pytest.raises(GoldenError, match="illegal UE4M3"):
            dequantize_nvfp4_planes(codes, bad_scales, gs, 5, 64)


def test_quantize_act_nvfp4_g16_fp32_parity_and_two_step_fallback() -> None:
    # Exact FP32 arithmetic parity with act_nvfp4_g16.cu (diverges from FP64 intermediate math):
    # 1) denom_f32 = 6.0f * global_scale_f32 rounds in FP32: group 1 scale must be 0x7B (FP64 gives 0x7A).
    fp32_scale_x = np.zeros((1, 32), dtype=np.float32)
    fp32_scale_x[0, 0] = 9.75
    fp32_scale_x[0, 16] = 7.3125
    _, fp32_s, _, _ = quantize_act_nvfp4_g16(fp32_scale_x.astype(ml_dtypes.bfloat16))
    assert unswizzle_scales_128x4(fp32_s, 1, 2).tolist() == [[0x7E, 0x7B]]

    # 2) total_scale_f32 = block_scale_f32 * global_scale_f32 rounds in FP32:
    # element 2.046875 in group 1 must quantize to nibble 0x3 (FP64 gives 0x4).
    fp32_code_x = np.zeros((1, 32), dtype=np.float32)
    fp32_code_x[0, 0] = 8.1875
    fp32_code_x[0, 16] = 6.875
    fp32_code_x[0, 17] = 2.046875
    fp32_c, fp32_cs, _, _ = quantize_act_nvfp4_g16(fp32_code_x.astype(ml_dtypes.bfloat16))
    assert unswizzle_scales_128x4(fp32_cs, 1, 2).tolist() == [[0x7E, 0x7C]]
    assert (fp32_c[0, 8] >> 4) == 0x3

    # 3) Two-step FP32 fallback when denom_f32 = 6.0f * global_scale_f32 overflows FP32.
    huge_gs = float(np.float32(1.0e38))
    huge_x = np.full((1, 16), 3.0e38, dtype=np.float32).astype(ml_dtypes.bfloat16)
    huge_c, huge_s, _, _ = quantize_act_nvfp4_g16(huge_x, weight_global_scale=1.0, fixed_global_scale=huge_gs)
    assert unswizzle_scales_128x4(huge_s, 1, 1)[0, 0] == 0x30  # (3e38 / 6) / 1e38 = 0.5
    assert np.all(huge_c == 0x77)  # (3e38 / 0.5) / 1e38 = 6.0 -> nibble 0x7

    # 4) Mixed direct vs two-step FP32 division (overflow and underflow of scale_a * scale_b).
    mixed_num = np.array([[1.0e38], [1.0e38], [1.0e-42]], dtype=np.float32)
    mixed_a = np.array([[0.5], [10.0], [2.0**-9]], dtype=np.float32)
    mixed_out = _f32_div_by_product(mixed_num, mixed_a, np.float32(1.0e38))
    assert mixed_out[0, 0] == np.divide(np.float32(1.0e38), np.float32(0.5e38), dtype=np.float32)
    assert mixed_out[1, 0] == np.divide(
        np.divide(np.float32(1.0e38), np.float32(10.0), dtype=np.float32),
        np.float32(1.0e38),
        dtype=np.float32,
    )
    underflow_out = _f32_div_by_product(
        np.array([[1.0e-42], [1.0e-42]], dtype=np.float32),
        np.array([[2.0**-9], [448.0]], dtype=np.float32),
        np.float32(1.0e-43),
    )
    assert np.isfinite(underflow_out).all()
    assert underflow_out[0, 0] == np.divide(
        np.divide(np.float32(1.0e-42), np.float32(2.0**-9), dtype=np.float32),
        np.float32(1.0e-43),
        dtype=np.float32,
    )


def test_two_level_gemm_swiglu_and_rmsnorm_oracles() -> None:
    rng = np.random.default_rng(123)
    m, n, k = 9, 32, 64
    a_bf16 = rng.normal(0.0, 1.0, size=(m, k)).astype(ml_dtypes.bfloat16)
    b_bf16 = rng.normal(0.0, 0.5, size=(n, k)).astype(ml_dtypes.bfloat16)

    b_codes, b_scales, b_gs, _ = quantize_act_nvfp4_g16(b_bf16)
    a_codes, a_scales, a_gs, _ = quantize_act_nvfp4_g16(a_bf16, weight_global_scale=b_gs)
    nv_gemm = gemm_nvfp4_f64(a_codes, a_scales, a_gs, b_codes, b_scales, b_gs, m, n, k)
    a_deq = dequantize_nvfp4_planes(a_codes, a_scales, a_gs, m, k)
    b_deq = dequantize_nvfp4_planes(b_codes, b_scales, b_gs, n, k)
    assert np.array_equal(nv_gemm, gemm_f64(a_deq, b_deq))

    a_fp8, a_s = quantize_act_fp8(a_bf16)
    b_fp8, b_s = quantize_act_fp8(b_bf16)
    fp8_gemm = gemm_fp8_f64(a_fp8, a_s, b_fp8, b_s)
    assert np.array_equal(fp8_gemm, gemm_f64(dequantize_fp8(a_fp8, a_s), dequantize_fp8(b_fp8, b_s)))
    bf16_gemm = gemm_f64(a_bf16.astype(np.float64), b_bf16.astype(np.float64))
    fp8_rel_l2 = float(np.linalg.norm(fp8_gemm - bf16_gemm) / np.linalg.norm(bf16_gemm))
    assert fp8_rel_l2 < 0.04

    # SwiGLU exactness including extreme negative gate (-1000.0 must not overflow exp).
    gate = np.array([-1000.0, -2.0, 0.0, 2.0, 50.0], dtype=np.float64)
    up = np.array([3.0, 1.5, 4.0, -2.0, 0.5], dtype=np.float64)
    sw = swiglu_f64(gate, up)
    assert np.isfinite(sw).all()
    assert sw[0] == pytest.approx(0.0)
    assert sw[2] == 0.0
    assert sw[3] == pytest.approx((2.0 / (1.0 + np.exp(-2.0))) * (-2.0))
    assert sw[4] == pytest.approx(25.0)
    sw_bf = swiglu_bf16(gate.astype(ml_dtypes.bfloat16), up.astype(ml_dtypes.bfloat16))
    assert sw_bf.dtype == np.dtype(ml_dtypes.bfloat16)

    # RMSNorm with weight_offset=0.0 vs Qwen3_5RMSNorm weight_offset=1.0.
    x = np.array([[3.0, 4.0]], dtype=np.float64)
    w = np.array([0.25, -0.5], dtype=np.float64)
    rms = np.sqrt(12.5 + 1e-6)
    out_gemma = rmsnorm(x, w, eps=1e-6, weight_offset=0.0)
    out_qwen = rmsnorm(x, w, eps=1e-6, weight_offset=1.0)
    assert np.allclose(out_gemma, (x / rms) * w, rtol=0.0, atol=1e-14)
    assert np.allclose(out_qwen, (x / rms) * (1.0 + w), rtol=0.0, atol=1e-14)
    assert np.allclose(rmsnorm(x, None, eps=1e-6), x / rms, rtol=0.0, atol=1e-14)


def test_generate_quant_ref_package_contents_and_verification(tmp_path: Path) -> None:
    pkg_dir = tmp_path / "quant_ref"
    manifest = generate_quant_ref_package(pkg_dir)
    assert verify_package(pkg_dir) == manifest

    with safe_open(str(pkg_dir / TENSORS_FILENAME), framework="numpy") as reader:
        scales = reader.get_tensor("act_nvfp4.boundary_scales_u8")
        assert scales.dtype == np.dtype(np.uint8)
        assert int(np.max(scales)) <= UE4M3_MAX_CODE
        logical = unswizzle_scales_128x4(scales, 5, 4)
        assert logical[0, 0] == 0x00
        assert logical[0, 1] == 0x01
        assert logical[0, 3] == UE4M3_UNIT_CODE
        assert logical[1, 0] == UE4M3_MAX_CODE

        st_hidden = reader.get_tensor("student_t_nu3.hidden_2560_bf16")
        st_inter = reader.get_tensor("student_t_nu3.intermediate_9216_bf16")
        assert st_hidden.shape == (STUDENT_T_ROWS, PPLX_HIDDEN_SIZE)
        assert st_inter.shape == (STUDENT_T_ROWS, PPLX_INTERMEDIATE_SIZE)
        assert np.isfinite(st_hidden).all()
        assert np.isfinite(st_inter).all()
