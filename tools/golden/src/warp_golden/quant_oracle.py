"""Clean-room pure-NumPy FP64/FP32 quantization and elementwise oracles for Warp."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import ml_dtypes
import numpy as np

from warp_golden.package import GoldenError, write_package

DEFAULT_QUANT_REPO_ID = "warp/quant-oracle"
DEFAULT_QUANT_REVISION = "v0.2-s1"
DEFAULT_QUANT_SEED = 20260410

E2M1_NUM_CODES = 16
E4M3_NUM_CODES = 256
E4M3_NAN_EXP = 0xF
E4M3_NAN_MANT = 0x7
E4M3_POS_NAN = 0x7F
E4M3_NEG_NAN = 0xFF
E4M3_MAX_FINITE = 448.0
E2M1_MAX_FINITE = 6.0
UE4M3_MIN_POS = 2.0**-9
UE4M3_MAX_CODE = 0x7E
UE4M3_UNIT_CODE = 0x38
NVFP4_GROUP_SIZE = 16
SCALE_TILE_ROWS = 128
SCALE_TILE_COLS = 4
SCALE_SUB_ROWS = 32
SCALE_ROW_STRIDE = 16
SCALE_TILE_BYTES = SCALE_TILE_ROWS * SCALE_TILE_COLS

BF16_POS_QNAN = 0x7FC0
F32_EXP_SHIFT = 23
F32_SIGN_MASK = 0x80000000
F32_ABS_MASK = 0x7FFFFFFF
F32_E4M3_SAT_BITS = 0x43E00000
F32_E4M3_MIN_NORMAL_BITS = 0x3C800000
F32_E4M3_MIN_SUB_MID_BITS = 0x3A800000
F32_E4M3_EXP_BIAS_DIFF = 120 << 23
F32_E4M3_ROUND_HALF = 0x7FFFF
F32_E4M3_MANT_SHIFT = 20
F32_E4M3_SUB_SHIFT_BASE = 141
F32_IMPLICIT_ONE = 1 << 23
F32_MANT_MASK = 0x7FFFFF

STUDENT_T_DF = 3.0
STUDENT_T_CLAMP = 65000.0
STUDENT_T_ROWS = 64
PPLX_HIDDEN_SIZE = 2560
PPLX_INTERMEDIATE_SIZE = 9216
MATRIX_NDIM = 2
DEFAULT_RMS_NORM_EPS = 1e-6


def e2m1_lut_f64() -> np.ndarray:
    """Return exact FP64 values for all 16 FP4 E2M1 codes (preserving -0.0 at index 8)."""
    lut = np.empty(E2M1_NUM_CODES, dtype=np.float64)
    for code in range(E2M1_NUM_CODES):
        sign = -1.0 if (code & 0x8) else 1.0
        exp = (code >> 1) & 0x3
        mant = code & 0x1
        mag = (mant * 0.5) if exp == 0 else ((1.0 + mant * 0.5) * float(2 ** (exp - 1)))
        lut[code] = np.copysign(mag, sign)
    return lut


def e4m3_lut_f64() -> np.ndarray:
    """Return exact FP64 values for all 256 FP8 E4M3FN codes (NaN at 0x7F/0xFF, -0.0 at 0x80)."""
    lut = np.empty(E4M3_NUM_CODES, dtype=np.float64)
    for code in range(E4M3_NUM_CODES):
        sign = -1.0 if (code & 0x80) else 1.0
        exp = (code >> 3) & 0xF
        mant = code & 0x7
        if exp == E4M3_NAN_EXP and mant == E4M3_NAN_MANT:
            lut[code] = np.nan
        elif exp == 0:
            lut[code] = np.copysign(mant * (2.0**-9), sign)
        else:
            lut[code] = np.copysign((1.0 + mant / 8.0) * float(2 ** (exp - 7)), sign)
    return lut


def e2m1_all16_bf16_u16() -> np.ndarray:
    """Return bit-exact BF16 uint16 codes for all 16 E2M1 values via IEEE/PTX f16 -> f32 -> bf16."""
    f16 = e2m1_lut_f64().astype(np.float16)
    f32 = f16.astype(np.float32)
    bf16 = f32.astype(ml_dtypes.bfloat16)
    return np.array(bf16.view(np.uint16), dtype=np.uint16, copy=True)


def e4m3_all256_bf16_u16() -> np.ndarray:
    """Return bit-exact BF16 uint16 codes for all 256 E4M3FN values via f16 -> f32 -> bf16."""
    lut = e4m3_lut_f64()
    finite_safe = np.where(np.isnan(lut), 0.0, lut)
    out = np.array(
        finite_safe.astype(np.float16).astype(np.float32).astype(ml_dtypes.bfloat16).view(np.uint16),
        dtype=np.uint16,
        copy=True,
    )
    out[E4M3_POS_NAN] = np.uint16(BF16_POS_QNAN)
    out[E4M3_NEG_NAN] = np.uint16(BF16_POS_QNAN)
    return out


_E2M1_LUT_F64 = e2m1_lut_f64()
_E4M3_LUT_F64 = e4m3_lut_f64()
_UE4M3_LUT_F64 = _E4M3_LUT_F64[: UE4M3_MAX_CODE + 1].copy()
_UE4M3_LUT_F32 = _UE4M3_LUT_F64.astype(np.float32)


def f32_to_e4m3_rn_satfinite(values: np.ndarray) -> np.ndarray:
    """Encode finite FP32 values to E4M3FN bytes matching PTX cvt.rn.satfinite.e4m3x2.f32."""
    x32 = np.ascontiguousarray(values, dtype=np.float32)
    if bool(np.isnan(x32).any()):
        raise GoldenError("f32_to_e4m3_rn_satfinite input contains NaN")

    bits = x32.view(np.uint32)
    sign = ((bits >> np.uint32(24)) & np.uint32(0x80)).astype(np.uint8)
    abs_bits = bits & np.uint32(F32_ABS_MASK)
    mag = np.zeros(x32.shape, dtype=np.uint8)

    sat = abs_bits >= np.uint32(F32_E4M3_SAT_BITS)
    mag[sat] = np.uint8(UE4M3_MAX_CODE)

    norm = (~sat) & (abs_bits >= np.uint32(F32_E4M3_MIN_NORMAL_BITS))
    base = abs_bits[norm] - np.uint32(F32_E4M3_EXP_BIAS_DIFF)
    rounded_norm = (
        base + np.uint32(F32_E4M3_ROUND_HALF) + ((base >> np.uint32(F32_E4M3_MANT_SHIFT)) & np.uint32(1))
    ) >> np.uint32(F32_E4M3_MANT_SHIFT)
    mag[norm] = rounded_norm.astype(np.uint8)

    sub = (~sat) & (~norm) & (abs_bits > np.uint32(F32_E4M3_MIN_SUB_MID_BITS))
    ab_sub = abs_bits[sub]
    exp_f32 = ab_sub >> np.uint32(F32_EXP_SHIFT)
    sig = np.uint32(F32_IMPLICIT_ONE) | (ab_sub & np.uint32(F32_MANT_MASK))
    shift = np.uint32(F32_E4M3_SUB_SHIFT_BASE) - exp_f32
    quot = sig >> shift
    half = np.uint32(1) << (shift - np.uint32(1))
    rem = sig & ((np.uint32(1) << shift) - np.uint32(1))
    inc = (rem > half) | ((rem == half) & ((quot & np.uint32(1)) != np.uint32(0)))
    mag[sub] = (quot + inc.astype(np.uint32)).astype(np.uint8)

    return np.asarray(sign | mag, dtype=np.uint8)


def f32_to_e2m1_rn_satfinite(values: np.ndarray) -> np.ndarray:
    """Encode FP32 values to E2M1FN 4-bit codes (in uint8 0..15) matching PTX cvt.rn.satfinite.e2m1x2.f32."""
    x32 = np.ascontiguousarray(values, dtype=np.float32)
    if bool(np.isnan(x32).any()):
        raise GoldenError("f32_to_e2m1_rn_satfinite input contains NaN")

    bits = x32.view(np.uint32)
    sign = ((bits >> np.uint32(28)) & np.uint32(0x8)).astype(np.uint8)
    ax = np.abs(x32)
    # Exact RNE tie-to-even boundaries for magnitudes [0, 0.5, 1, 1.5, 2, 3, 4, 6]:
    # ties at 0.25->0, 0.75->2, 1.25->2, 1.75->4, 2.5->4, 3.5->6, 5.0->6.
    mag = np.zeros(x32.shape, dtype=np.uint8)
    mag = np.where(ax > np.float32(0.25), np.uint8(1), mag)
    mag = np.where(ax >= np.float32(0.75), np.uint8(2), mag)
    mag = np.where(ax > np.float32(1.25), np.uint8(3), mag)
    mag = np.where(ax >= np.float32(1.75), np.uint8(4), mag)
    mag = np.where(ax > np.float32(2.5), np.uint8(5), mag)
    mag = np.where(ax >= np.float32(3.5), np.uint8(6), mag)
    mag = np.where(ax > np.float32(5.0), np.uint8(7), mag)
    return np.asarray(sign | mag, dtype=np.uint8)


def nvfp4_scale_bytes(rows: int, k: int) -> int:
    """Return total byte length of a 128x4 SfKMajorAtom UE4M3 scale buffer for [rows, k]."""
    if rows <= 0 or k <= 0 or (k % NVFP4_GROUP_SIZE) != 0:
        raise GoldenError(f"invalid NVFP4 shape ({rows}, {k}): rows > 0 and k > 0 multiple of {NVFP4_GROUP_SIZE}")
    padded_rows = ((rows + SCALE_TILE_ROWS - 1) // SCALE_TILE_ROWS) * SCALE_TILE_ROWS
    k_groups = k // NVFP4_GROUP_SIZE
    padded_k_groups = ((k_groups + SCALE_TILE_COLS - 1) // SCALE_TILE_COLS) * SCALE_TILE_COLS
    return padded_rows * padded_k_groups


def nvfp4_scale_index(row: int, k_group: int, k: int) -> int:
    """Return flat byte offset in a 128x4 SfKMajorAtom buffer for logical (row, k_group)."""
    if row < 0 or k_group < 0 or k <= 0 or (k % NVFP4_GROUP_SIZE) != 0:
        raise GoldenError(f"invalid NVFP4 scale index ({row}, {k_group}) for k={k}")
    k_groups = k // NVFP4_GROUP_SIZE
    if k_group >= k_groups:
        raise GoldenError(f"k_group {k_group} out of bounds for k={k} ({k_groups} groups)")
    k_tiles = (k_groups + SCALE_TILE_COLS - 1) // SCALE_TILE_COLS
    tile_idx = (row // SCALE_TILE_ROWS) * k_tiles + (k_group // SCALE_TILE_COLS)
    in_tile_row = row % SCALE_TILE_ROWS
    in_tile_off = (
        (in_tile_row % SCALE_SUB_ROWS) * SCALE_ROW_STRIDE
        + (in_tile_row // SCALE_SUB_ROWS) * SCALE_TILE_COLS
        + (k_group % SCALE_TILE_COLS)
    )
    return tile_idx * SCALE_TILE_BYTES + in_tile_off


def swizzle_scales_128x4(logical_scales_u8: np.ndarray, *, pad_value: int = 0) -> np.ndarray:
    """Swizzle [rows, k_groups] uint8 scales into flat 128x4 SfKMajorAtom layout."""
    scales = np.ascontiguousarray(logical_scales_u8, dtype=np.uint8)
    if scales.ndim != MATRIX_NDIM or scales.shape[0] == 0 or scales.shape[1] == 0:
        raise GoldenError(f"logical_scales_u8 must be non-empty 2D, got shape {list(scales.shape)}")
    rows, k_groups = scales.shape
    row_tiles = (rows + SCALE_TILE_ROWS - 1) // SCALE_TILE_ROWS
    k_tiles = (k_groups + SCALE_TILE_COLS - 1) // SCALE_TILE_COLS
    padded = np.full((row_tiles * SCALE_TILE_ROWS, k_tiles * SCALE_TILE_COLS), pad_value, dtype=np.uint8)
    padded[:rows, :k_groups] = scales
    tiled = padded.reshape(row_tiles, SCALE_TILE_COLS, SCALE_SUB_ROWS, k_tiles, SCALE_TILE_COLS)
    return np.ascontiguousarray(tiled.transpose(0, 3, 2, 1, 4).reshape(-1))


def unswizzle_scales_128x4(swizzled_u8: np.ndarray, rows: int, k_groups: int) -> np.ndarray:
    """Unswizzle a flat 128x4 SfKMajorAtom buffer back to logical [rows, k_groups] uint8 scales."""
    if rows <= 0 or k_groups <= 0:
        raise GoldenError(f"rows and k_groups must be positive, got ({rows}, {k_groups})")
    row_tiles = (rows + SCALE_TILE_ROWS - 1) // SCALE_TILE_ROWS
    k_tiles = (k_groups + SCALE_TILE_COLS - 1) // SCALE_TILE_COLS
    expected_bytes = row_tiles * k_tiles * SCALE_TILE_BYTES
    flat = np.ascontiguousarray(swizzled_u8, dtype=np.uint8).reshape(-1)
    if flat.size != expected_bytes:
        raise GoldenError(f"swizzled scale buffer length {flat.size} != expected {expected_bytes}")
    tiled = flat.reshape(row_tiles, k_tiles, SCALE_SUB_ROWS, SCALE_TILE_COLS, SCALE_TILE_COLS)
    padded = tiled.transpose(0, 3, 2, 1, 4).reshape(row_tiles * SCALE_TILE_ROWS, k_tiles * SCALE_TILE_COLS)
    return np.ascontiguousarray(padded[:rows, :k_groups])


def _validated_bf16_matrix(x_bf16: np.ndarray, label: str) -> np.ndarray:
    arr = np.ascontiguousarray(x_bf16, dtype=ml_dtypes.bfloat16)
    if arr.ndim != MATRIX_NDIM or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise GoldenError(f"{label} must be a non-empty 2D matrix, got shape {list(arr.shape)}")
    x32 = arr.astype(np.float32)
    if not bool(np.isfinite(x32).all()):
        raise GoldenError(f"{label} contains non-finite values (NaN or Inf)")
    return x32


def _f32_div_by_product(
    num: np.ndarray,
    scale_a: np.ndarray | np.float32,
    scale_b: np.float32,
) -> np.ndarray:
    """Compute FP32 num / (scale_a * scale_b), falling back to (num / scale_a) / scale_b on under/overflow."""
    with np.errstate(over="ignore", under="ignore"):
        prod = np.multiply(scale_a, scale_b, dtype=np.float32)
        direct = (prod > np.float32(0.0)) & np.isfinite(prod)
        if bool(np.all(direct)):
            return np.asarray(np.divide(num, prod, dtype=np.float32), dtype=np.float32)
        if not bool(np.any(direct)):
            return np.asarray(
                np.divide(np.divide(num, scale_a, dtype=np.float32), scale_b, dtype=np.float32),
                dtype=np.float32,
            )
        safe_prod = np.where(direct, prod, np.float32(1.0))
        direct_div = np.divide(num, safe_prod, dtype=np.float32)
        two_step_div = np.divide(np.divide(num, scale_a, dtype=np.float32), scale_b, dtype=np.float32)
        return np.asarray(np.where(direct, direct_div, two_step_div), dtype=np.float32)


def quantize_act_fp8(x_bf16: np.ndarray) -> tuple[np.ndarray, float]:
    """Quantize BF16 [M, K] activations to per-tensor FP8 E4M3FN (RNE satfinite)."""
    x32 = _validated_bf16_matrix(x_bf16, "x_bf16")
    amax_f32 = np.float32(np.max(np.abs(x32)))
    scale_f32 = (
        np.float32(1.0)
        if amax_f32 <= np.float32(0.0)
        else np.float32(np.divide(amax_f32, np.float32(E4M3_MAX_FINITE), dtype=np.float32))
    )
    scaled_f32 = np.divide(x32, scale_f32, dtype=np.float32)
    codes_u8 = f32_to_e4m3_rn_satfinite(scaled_f32)
    return codes_u8, float(scale_f32)


def quantize_act_nvfp4_g16(
    x_bf16: np.ndarray,
    weight_global_scale: float = 1.0,
    fixed_global_scale: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Quantize BF16 [M, K] activations to NVFP4 (row_k_lo_hi codes + 128x4 UE4M3 <= 0x7E scales)."""
    x32 = _validated_bf16_matrix(x_bf16, "x_bf16")
    rows, k_dim = x32.shape
    if (k_dim % NVFP4_GROUP_SIZE) != 0:
        raise GoldenError(f"NVFP4 K dimension ({k_dim}) must be a multiple of {NVFP4_GROUP_SIZE}")
    if not np.isfinite(weight_global_scale) or weight_global_scale <= 0.0:
        raise GoldenError(f"weight_global_scale must be finite and > 0, got {weight_global_scale!r}")
    if not np.isfinite(fixed_global_scale) or fixed_global_scale < 0.0:
        raise GoldenError(f"fixed_global_scale must be finite and >= 0, got {fixed_global_scale!r}")

    amax_f32 = np.float32(np.max(np.abs(x32)))
    if fixed_global_scale > 0.0:
        global_scale_f32 = np.float32(fixed_global_scale)
    elif amax_f32 <= np.float32(0.0):
        global_scale_f32 = np.float32(1.0)
    else:
        global_scale_f32 = np.float32(
            np.divide(amax_f32, np.float32(E4M3_MAX_FINITE * E2M1_MAX_FINITE), dtype=np.float32)
        )

    alpha_f32 = np.float32(np.multiply(np.float32(weight_global_scale), global_scale_f32, dtype=np.float32))
    k_groups = k_dim // NVFP4_GROUP_SIZE
    grouped_f32 = x32.reshape(rows, k_groups, NVFP4_GROUP_SIZE)
    group_amax_f32 = np.max(np.abs(grouped_f32), axis=-1)
    nonzero_mask = group_amax_f32 > np.float32(0.0)

    # Mandatory invariant: non-zero block scales saturate in FP32 to [2^-9, 448.0] -> UE4M3 [0x01, 0x7E].
    # Identically-zero blocks strictly get 0x00.
    raw_block_scale = _f32_div_by_product(group_amax_f32, np.float32(E2M1_MAX_FINITE), global_scale_f32)
    clamped_scale_f32 = np.clip(raw_block_scale, np.float32(UE4M3_MIN_POS), np.float32(E4M3_MAX_FINITE))
    logical_scales = np.where(nonzero_mask, f32_to_e4m3_rn_satfinite(clamped_scale_f32), np.uint8(0))

    block_scale_f32 = _UE4M3_LUT_F32[logical_scales]
    safe_block_scale_f32 = np.where(nonzero_mask, block_scale_f32, np.float32(1.0))
    scaled_f32 = _f32_div_by_product(grouped_f32, safe_block_scale_f32[:, :, None], global_scale_f32)
    nibbles = np.where(nonzero_mask[:, :, None], f32_to_e2m1_rn_satfinite(scaled_f32), np.uint8(0))
    nibbles_2d = nibbles.reshape(rows, k_dim)
    codes_u8 = np.ascontiguousarray(nibbles_2d[:, 0::2] | (nibbles_2d[:, 1::2] << np.uint8(4)), dtype=np.uint8)
    scales_u8 = swizzle_scales_128x4(logical_scales, pad_value=0)
    return codes_u8, scales_u8, float(global_scale_f32), float(alpha_f32)


def dequantize_nvfp4_planes(
    codes_u8: np.ndarray,
    scales_u8: np.ndarray,
    global_scale: float,
    m: int,
    k: int,
) -> np.ndarray:
    """Dequantize NVFP4 planes (row_k_lo_hi codes + 128x4 UE4M3 scales + global_scale) to FP64 [m, k]."""
    if m <= 0 or k <= 0 or (k % NVFP4_GROUP_SIZE) != 0:
        raise GoldenError(f"invalid NVFP4 shape ({m}, {k})")
    if not np.isfinite(global_scale) or global_scale <= 0.0:
        raise GoldenError(f"global_scale must be finite and > 0, got {global_scale!r}")

    codes = np.ascontiguousarray(codes_u8, dtype=np.uint8)
    if codes.shape == (m * (k // 2),):
        codes = codes.reshape(m, k // 2)
    if codes.shape != (m, k // 2):
        raise GoldenError(f"codes_u8 shape {list(codes.shape)} != expected [{m}, {k // 2}]")

    scales_flat = np.ascontiguousarray(scales_u8, dtype=np.uint8).reshape(-1)
    if bool((scales_flat > np.uint8(UE4M3_MAX_CODE)).any()):
        bad_val = int(np.max(scales_flat))
        raise GoldenError(f"illegal UE4M3 scale byte 0x{bad_val:02X} > 0x7E")

    k_groups = k // NVFP4_GROUP_SIZE
    logical_scales = unswizzle_scales_128x4(scales_flat, m, k_groups)

    lo = codes & np.uint8(0x0F)
    hi = (codes >> np.uint8(4)) & np.uint8(0x0F)
    nibbles = np.empty((m, k), dtype=np.uint8)
    nibbles[:, 0::2] = lo
    nibbles[:, 1::2] = hi

    vals_f64 = _E2M1_LUT_F64[nibbles].reshape(m, k_groups, NVFP4_GROUP_SIZE)
    scales_f64 = _UE4M3_LUT_F64[logical_scales]
    return np.ascontiguousarray((vals_f64 * scales_f64[:, :, None] * float(global_scale)).reshape(m, k))


def dequantize_fp8(codes_u8: np.ndarray, global_scale: float) -> np.ndarray:
    """Dequantize E4M3FN byte array with scalar global_scale to FP64."""
    if not np.isfinite(global_scale) or global_scale <= 0.0:
        raise GoldenError(f"global_scale must be finite and > 0, got {global_scale!r}")
    codes = np.ascontiguousarray(codes_u8, dtype=np.uint8)
    if bool(((codes == np.uint8(E4M3_POS_NAN)) | (codes == np.uint8(E4M3_NEG_NAN))).any()):
        raise GoldenError("FP8 codes contain NaN byte (0x7F or 0xFF)")
    return np.ascontiguousarray(_E4M3_LUT_F64[codes] * float(global_scale), dtype=np.float64)


def gemm_f64(a_f64: np.ndarray, b_f64: np.ndarray) -> np.ndarray:
    """Compute exact FP64 GEMM A @ B^T for A [M, K] and B [N, K]."""
    a = np.ascontiguousarray(a_f64, dtype=np.float64)
    b = np.ascontiguousarray(b_f64, dtype=np.float64)
    if a.ndim != MATRIX_NDIM or b.ndim != MATRIX_NDIM or a.shape[1] != b.shape[1]:
        raise GoldenError(f"incompatible GEMM shapes A={list(a.shape)} B={list(b.shape)}")
    return np.ascontiguousarray(np.matmul(a, b.T), dtype=np.float64)


def gemm_nvfp4_f64(  # noqa: PLR0913, PLR0917
    a_codes_u8: np.ndarray,
    a_scales_u8: np.ndarray,
    a_global_scale: float,
    b_codes_u8: np.ndarray,
    b_scales_u8: np.ndarray,
    b_global_scale: float,
    m: int,
    n: int,
    k: int,
) -> np.ndarray:
    """Compute exact FP64 two-level NVFP4 GEMM dequant(A) @ dequant(B)^T."""
    a_f64 = dequantize_nvfp4_planes(a_codes_u8, a_scales_u8, a_global_scale, m, k)
    b_f64 = dequantize_nvfp4_planes(b_codes_u8, b_scales_u8, b_global_scale, n, k)
    return gemm_f64(a_f64, b_f64)


def gemm_fp8_f64(
    a_codes_u8: np.ndarray,
    a_scale: float,
    b_codes_u8: np.ndarray,
    b_scale: float,
) -> np.ndarray:
    """Compute exact FP64 per-tensor FP8 GEMM dequant(A) @ dequant(B)^T."""
    a_f64 = dequantize_fp8(a_codes_u8, a_scale)
    b_f64 = dequantize_fp8(b_codes_u8, b_scale)
    return gemm_f64(a_f64, b_f64)


def swiglu_f64(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Compute overflow-free FP64 SwiGLU: silu(gate) * up."""
    g = np.ascontiguousarray(gate, dtype=np.float64)
    u = np.ascontiguousarray(up, dtype=np.float64)
    if g.shape != u.shape:
        raise GoldenError(f"SwiGLU shape mismatch: gate={list(g.shape)} up={list(u.shape)}")
    if not bool(np.isfinite(g).all()) or not bool(np.isfinite(u).all()):
        raise GoldenError("SwiGLU inputs must be finite")
    pos = g >= 0.0
    exp_neg = np.exp(np.where(pos, -g, 0.0))
    exp_pos = np.exp(np.where(pos, 0.0, g))
    sigmoid = np.where(pos, 1.0 / (1.0 + exp_neg), exp_pos / (1.0 + exp_pos))
    return np.ascontiguousarray((g * sigmoid) * u, dtype=np.float64)


def swiglu_bf16(gate_bf16: np.ndarray, up_bf16: np.ndarray) -> np.ndarray:
    """Compute FP64 SwiGLU over BF16 inputs and round result to BF16."""
    g_bf16 = np.ascontiguousarray(gate_bf16, dtype=ml_dtypes.bfloat16)
    u_bf16 = np.ascontiguousarray(up_bf16, dtype=ml_dtypes.bfloat16)
    res_f64 = swiglu_f64(g_bf16.astype(np.float64), u_bf16.astype(np.float64))
    return np.ascontiguousarray(res_f64, dtype=ml_dtypes.bfloat16)


def rmsnorm(
    x: np.ndarray,
    w: np.ndarray | None,
    eps: float = DEFAULT_RMS_NORM_EPS,
    weight_offset: float = 0.0,
) -> np.ndarray:
    """Compute exact FP64 RMSNorm: (x / sqrt(mean(x^2) + eps)) * (weight_offset + w)."""
    x_f64 = np.ascontiguousarray(x, dtype=np.float64)
    if x_f64.ndim == 0 or x_f64.shape[-1] == 0:
        raise GoldenError(f"RMSNorm input must have non-empty last dimension, got shape {list(x_f64.shape)}")
    if not bool(np.isfinite(x_f64).all()):
        raise GoldenError("RMSNorm input contains non-finite values")
    if not np.isfinite(eps) or eps < 0.0:
        raise GoldenError(f"RMSNorm eps must be finite and >= 0, got {eps!r}")
    if not np.isfinite(weight_offset):
        raise GoldenError(f"RMSNorm weight_offset must be finite, got {weight_offset!r}")

    mean_sq = np.mean(x_f64 * x_f64, axis=-1, keepdims=True)
    inv_rms = 1.0 / np.sqrt(mean_sq + float(eps))
    out = x_f64 * inv_rms
    if w is not None:
        w_f64 = np.ascontiguousarray(w, dtype=np.float64)
        if w_f64.ndim != 1 or w_f64.shape[0] != x_f64.shape[-1]:
            raise GoldenError(f"RMSNorm weight shape {list(w_f64.shape)} incompatible with width {x_f64.shape[-1]}")
        if not bool(np.isfinite(w_f64).all()):
            raise GoldenError("RMSNorm weight contains non-finite values")
        out = out * (float(weight_offset) + w_f64)
    return np.ascontiguousarray(out, dtype=np.float64)


def _build_nvfp4_boundary_matrix(rng: np.random.Generator) -> np.ndarray:
    """Build [5, 64] BF16 fixture exercising zero, 2^-9 floor, subnormal, unit, tie, and 0x7E overflow."""
    mat = np.zeros((5, 64), dtype=np.float32)
    # Row 0: zero block, tiny 2^-9 floor block, subnormal 3*2^-9 block, unit 1.0 block.
    mat[0, 0:16] = 0.0
    mat[0, 16:32] = np.linspace(-1e-6, 1e-6, 16, dtype=np.float32)
    mat[0, 32:48] = np.linspace(-6.0 * 3.0 * UE4M3_MIN_POS, 6.0 * 3.0 * UE4M3_MIN_POS, 16, dtype=np.float32)
    mat[0, 48:64] = np.linspace(-6.0, 6.0, 16, dtype=np.float32)

    # Row 1: overflowing finite block (must saturate to 0x7E, never 0x00), exact 448*6 boundary,
    # exact E2M1 tie-to-even midpoints, and mixed negative values.
    max_nvfp4_val = E4M3_MAX_FINITE * E2M1_MAX_FINITE
    mat[1, 0:16] = np.linspace(-6000.0, 6000.0, 16, dtype=np.float32)
    mat[1, 16:32] = np.linspace(-max_nvfp4_val, max_nvfp4_val, 16, dtype=np.float32)
    mat[1, 32:48] = np.array(
        [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, -6.0],
        dtype=np.float32,
    )
    mat[1, 48:64] = rng.normal(0.0, 12.0, size=16).astype(np.float32)

    # Rows 2..4: deterministic normal and heavy-tailed draws (non-128 M tests 0x00 row padding).
    mat[2:, :] = np.clip(rng.standard_t(STUDENT_T_DF, size=(3, 64)) * 2.0, -500.0, 500.0).astype(np.float32)
    return np.ascontiguousarray(mat, dtype=ml_dtypes.bfloat16)


def _build_fp8_boundary_matrix(rng: np.random.Generator) -> np.ndarray:
    """Build [4, 64] BF16 fixture exercising zero row, subnormal values, and large magnitudes."""
    mat = np.zeros((4, 64), dtype=np.float32)
    mat[0, :] = 0.0
    mat[1, :] = np.linspace(-0.01, 0.01, 64, dtype=np.float32)
    mat[2, :] = np.linspace(-512.0, 512.0, 64, dtype=np.float32)
    mat[3, :] = rng.normal(0.0, 25.0, size=64).astype(np.float32)
    return np.ascontiguousarray(mat, dtype=ml_dtypes.bfloat16)


def _build_student_t_bf16(rng: np.random.Generator, rows: int, cols: int) -> np.ndarray:
    samples = rng.standard_t(STUDENT_T_DF, size=(rows, cols))
    return np.ascontiguousarray(np.clip(samples, -STUDENT_T_CLAMP, STUDENT_T_CLAMP), dtype=ml_dtypes.bfloat16)


def _build_gemm_fixtures(rng: np.random.Generator) -> dict[str, np.ndarray]:
    m, n, k = 17, 128, 128
    a_bf16 = np.ascontiguousarray(rng.normal(0.0, 1.5, size=(m, k)), dtype=ml_dtypes.bfloat16)
    b_bf16 = np.ascontiguousarray(rng.normal(0.0, 0.25, size=(n, k)), dtype=ml_dtypes.bfloat16)
    out_bf16_f64 = gemm_f64(a_bf16.astype(np.float64), b_bf16.astype(np.float64))

    b_nv_codes, b_nv_scales, b_nv_gs, _ = quantize_act_nvfp4_g16(b_bf16)
    a_nv_codes, a_nv_scales, a_nv_gs, nv_alpha = quantize_act_nvfp4_g16(a_bf16, weight_global_scale=b_nv_gs)
    nv_out_f64 = gemm_nvfp4_f64(a_nv_codes, a_nv_scales, a_nv_gs, b_nv_codes, b_nv_scales, b_nv_gs, m, n, k)

    a_fp8_codes, a_fp8_scale = quantize_act_fp8(a_bf16)
    b_fp8_codes, b_fp8_scale = quantize_act_fp8(b_bf16)
    fp8_out_f64 = gemm_fp8_f64(a_fp8_codes, a_fp8_scale, b_fp8_codes, b_fp8_scale)

    return {
        "gemm_nvfp4.a_bf16": a_bf16,
        "gemm_nvfp4.b_bf16": b_bf16,
        "gemm_nvfp4.a_codes_u8": a_nv_codes,
        "gemm_nvfp4.a_scales_u8": a_nv_scales,
        "gemm_nvfp4.a_global_scale_f32": np.array([a_nv_gs], dtype=np.float32),
        "gemm_nvfp4.b_codes_u8": b_nv_codes,
        "gemm_nvfp4.b_scales_u8": b_nv_scales,
        "gemm_nvfp4.b_global_scale_f32": np.array([b_nv_gs], dtype=np.float32),
        "gemm_nvfp4.alpha_f32": np.array([nv_alpha], dtype=np.float32),
        "gemm_nvfp4.out_dequant_f64": nv_out_f64,
        "gemm_nvfp4.out_bf16_f64": out_bf16_f64,
        "gemm_fp8.a_bf16": a_bf16,
        "gemm_fp8.b_bf16": b_bf16,
        "gemm_fp8.a_codes_u8": a_fp8_codes,
        "gemm_fp8.a_scale_f32": np.array([a_fp8_scale], dtype=np.float32),
        "gemm_fp8.b_codes_u8": b_fp8_codes,
        "gemm_fp8.b_scale_f32": np.array([b_fp8_scale], dtype=np.float32),
        "gemm_fp8.out_dequant_f64": fp8_out_f64,
        "gemm_fp8.out_bf16_f64": out_bf16_f64,
    }


def _build_elementwise_fixtures(rng: np.random.Generator) -> dict[str, np.ndarray]:
    gate_bf16 = np.ascontiguousarray(rng.normal(0.0, 3.0, size=(16, 256)), dtype=ml_dtypes.bfloat16)
    up_bf16 = np.ascontiguousarray(rng.normal(0.0, 1.5, size=(16, 256)), dtype=ml_dtypes.bfloat16)
    swiglu_ref_f64 = swiglu_f64(gate_bf16.astype(np.float64), up_bf16.astype(np.float64))
    swiglu_ref_bf16 = swiglu_bf16(gate_bf16, up_bf16)

    rms_x_bf16 = np.ascontiguousarray(rng.normal(0.0, 2.0, size=(16, 256)), dtype=ml_dtypes.bfloat16)
    rms_w_bf16 = np.ascontiguousarray(rng.normal(0.0, 0.25, size=(256,)), dtype=ml_dtypes.bfloat16)
    rms_ref_f64 = rmsnorm(
        rms_x_bf16.astype(np.float64),
        rms_w_bf16.astype(np.float64),
        eps=DEFAULT_RMS_NORM_EPS,
        weight_offset=1.0,
    )
    rms_ref_bf16 = np.ascontiguousarray(rms_ref_f64, dtype=ml_dtypes.bfloat16)

    return {
        "swiglu.gate_bf16": gate_bf16,
        "swiglu.up_bf16": up_bf16,
        "swiglu.out_f64": swiglu_ref_f64,
        "swiglu.out_bf16": swiglu_ref_bf16,
        "rmsnorm_qwen3_5.x_bf16": rms_x_bf16,
        "rmsnorm_qwen3_5.weight_bf16": rms_w_bf16,
        "rmsnorm_qwen3_5.eps_f32": np.array([DEFAULT_RMS_NORM_EPS], dtype=np.float32),
        "rmsnorm_qwen3_5.weight_offset_f32": np.array([1.0], dtype=np.float32),
        "rmsnorm_qwen3_5.out_f64": rms_ref_f64,
        "rmsnorm_qwen3_5.out_bf16": rms_ref_bf16,
    }


def generate_quant_ref_package(
    output_dir: Path,
    seed: int = DEFAULT_QUANT_SEED,
    *,
    repo_id: str = DEFAULT_QUANT_REPO_ID,
    revision: str = DEFAULT_QUANT_REVISION,
) -> dict[str, Any]:
    """Generate a verified GoldenPackage containing clean-room Phase 10 quantization oracles."""
    rng = np.random.default_rng(seed)

    finite_e4m3_codes = np.array(
        [code for code in range(E4M3_NUM_CODES) if code not in (E4M3_POS_NAN, E4M3_NEG_NAN)],
        dtype=np.uint8,
    )

    fp8_x = _build_fp8_boundary_matrix(rng)
    fp8_codes, fp8_scale = quantize_act_fp8(fp8_x)
    fp8_zero_x = np.zeros((4, 64), dtype=ml_dtypes.bfloat16)
    fp8_zero_codes, fp8_zero_scale = quantize_act_fp8(fp8_zero_x)

    nv_bound_x = _build_nvfp4_boundary_matrix(rng)
    nv_bound_w_gs = 1.25
    nv_bound_fixed_gs = 1.0
    nv_bound_codes, nv_bound_scales, nv_bound_gs, nv_bound_alpha = quantize_act_nvfp4_g16(
        nv_bound_x,
        weight_global_scale=nv_bound_w_gs,
        fixed_global_scale=nv_bound_fixed_gs,
    )

    nv_dyn_x = np.ascontiguousarray(rng.normal(0.0, 2.5, size=(5, 32)), dtype=ml_dtypes.bfloat16)
    nv_dyn_w_gs = 0.75
    nv_dyn_codes, nv_dyn_scales, nv_dyn_gs, nv_dyn_alpha = quantize_act_nvfp4_g16(
        nv_dyn_x,
        weight_global_scale=nv_dyn_w_gs,
    )

    tensors: dict[str, np.ndarray] = {
        "narrow_bf16.e2m1_all16_bf16_u16": e2m1_all16_bf16_u16().astype(np.int32),
        "narrow_bf16.e4m3_all256_bf16_u16": e4m3_all256_bf16_u16().astype(np.int32),
        "narrow_bf16.e2m1_lut_f64": e2m1_lut_f64(),
        "narrow_bf16.e4m3_finite_codes_u8": finite_e4m3_codes,
        "narrow_bf16.e4m3_finite_lut_f64": _E4M3_LUT_F64[finite_e4m3_codes],
        "act_fp8.boundary_x_bf16": fp8_x,
        "act_fp8.boundary_codes_u8": fp8_codes,
        "act_fp8.boundary_scale_f32": np.array([fp8_scale], dtype=np.float32),
        "act_fp8.zero_x_bf16": fp8_zero_x,
        "act_fp8.zero_codes_u8": fp8_zero_codes,
        "act_fp8.zero_scale_f32": np.array([fp8_zero_scale], dtype=np.float32),
        "act_nvfp4.boundary_x_bf16": nv_bound_x,
        "act_nvfp4.boundary_fixed_global_scale_f32": np.array([nv_bound_fixed_gs], dtype=np.float32),
        "act_nvfp4.boundary_weight_global_scale_f32": np.array([nv_bound_w_gs], dtype=np.float32),
        "act_nvfp4.boundary_codes_u8": nv_bound_codes,
        "act_nvfp4.boundary_scales_u8": nv_bound_scales,
        "act_nvfp4.boundary_global_scale_f32": np.array([nv_bound_gs], dtype=np.float32),
        "act_nvfp4.boundary_alpha_f32": np.array([nv_bound_alpha], dtype=np.float32),
        "act_nvfp4.dynamic_x_bf16": nv_dyn_x,
        "act_nvfp4.dynamic_weight_global_scale_f32": np.array([nv_dyn_w_gs], dtype=np.float32),
        "act_nvfp4.dynamic_codes_u8": nv_dyn_codes,
        "act_nvfp4.dynamic_scales_u8": nv_dyn_scales,
        "act_nvfp4.dynamic_global_scale_f32": np.array([nv_dyn_gs], dtype=np.float32),
        "act_nvfp4.dynamic_alpha_f32": np.array([nv_dyn_alpha], dtype=np.float32),
        "student_t_nu3.hidden_2560_bf16": _build_student_t_bf16(rng, STUDENT_T_ROWS, PPLX_HIDDEN_SIZE),
        "student_t_nu3.intermediate_9216_bf16": _build_student_t_bf16(rng, STUDENT_T_ROWS, PPLX_INTERMEDIATE_SIZE),
    }
    tensors.update(_build_gemm_fixtures(rng))
    tensors.update(_build_elementwise_fixtures(rng))
    return write_package(output_dir, tensors, repo_id=repo_id, revision=revision)
