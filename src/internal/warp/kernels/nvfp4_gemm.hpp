#pragma once

#include "warp.h"
#include "warp/kernels/elementwise.hpp"

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(WARP_KERNELS_CUDA_API)
#include <cuda_bf16.h>
#include <cuda_runtime_api.h>
#endif

namespace warp::kernels {

inline constexpr int64_t kNvfp4GemmRowAlign = 128LL;
inline constexpr int64_t kNvfp4GemmKAlign = 64LL;
inline constexpr int64_t kNvfp4ActKAlign = 32LL;
inline constexpr size_t kNvfp4ScratchAlignBytes = 256U;
inline constexpr int64_t kDefaultNvfp4MSwitch = 17LL;

inline constexpr int64_t kFp8GemmRowAlign = 64LL;
inline constexpr int64_t kFp8GemmKAlign = 16LL;
inline constexpr size_t kFp8ScratchAlignBytes = 256U;
inline constexpr size_t kWindowGemmBaseAlignBytes = 16U;
inline constexpr int64_t kDefaultFp8MSwitch = 33LL;

enum class Nvfp4GemmRegime : uint8_t {
    DecodeW4A16 = 0U,
    PrefillW4A4 = 1U,
};

struct Nvfp4GemmCalibration {
    int sm_count = 0;
    int64_t m_switch = kDefaultNvfp4MSwitch;
};

enum class Fp8GemmRegime : uint8_t {
    DecodeW8A16 = 0U,
    PrefillW8A8 = 1U,
};

struct Fp8GemmCalibration {
    int sm_count = 0;
    int64_t m_switch = kDefaultFp8MSwitch;
};

struct Nvfp4ActScratchLayout {
    size_t codes_offset = 0U;
    size_t scales_offset = 0U;
    size_t amax_scratch_offset = 0U;
    size_t global_scale_offset = 0U;
    size_t alpha_offset = 0U;
    size_t total_bytes = 0U;
};

// Returns default NVFP4_PLANES dispatch calibration for the given GPU SM count.
[[nodiscard]] Nvfp4GemmCalibration default_nvfp4_gemm_calibration(int sm_count) noexcept;

// Selects DecodeW4A16 (m < cal.m_switch) vs PrefillW4A4 (m >= cal.m_switch).
[[nodiscard]] Nvfp4GemmRegime select_nvfp4_gemm_regime(const Nvfp4GemmCalibration& cal, int64_t m,
                                                       int64_t n, int64_t k) noexcept;

// Deterministic split-K factor for NVFP4 W4A16 decode keyed strictly by (n, k, sm_count) — never m.
[[nodiscard]] int choose_nvfp4_w4a16_split_k(int64_t n, int64_t k, int sm_count) noexcept;

// Scratch bytes needed by NVFP4 W4A16 split-K decode (0 when split-K == 1; 256 B-aligned FP32
// partials otherwise).
[[nodiscard]] size_t nvfp4_w4a16_scratch_bytes(int64_t m, int64_t n, int64_t k,
                                               int sm_count) noexcept;

// Returns default FP8 dispatch calibration for the given GPU SM count.
[[nodiscard]] Fp8GemmCalibration default_fp8_gemm_calibration(int sm_count) noexcept;

// Selects DecodeW8A16 (m < cal.m_switch) vs PrefillW8A8 (m >= cal.m_switch).
[[nodiscard]] Fp8GemmRegime select_fp8_gemm_regime(const Fp8GemmCalibration& cal, int64_t m,
                                                   int64_t n, int64_t k) noexcept;

// Deterministic split-K factor for FP8 W8A16 decode keyed strictly by (n, k, sm_count) — never m.
[[nodiscard]] int choose_fp8_w8a16_split_k(int64_t n, int64_t k, int sm_count) noexcept;

// Scratch bytes needed by FP8 W8A16 split-K decode (0 when split-K == 1; 256 B-aligned FP32
// partials otherwise).
[[nodiscard]] size_t fp8_w8a16_scratch_bytes(int64_t m, int64_t n, int64_t k,
                                             int sm_count) noexcept;

// Computes 256 B-aligned scratch slices for dynamic act_nvfp4_g16_bf16 outputs (E2M1 codes,
// 128x4 UE4M3 scales, 2-pass amax scratch, device global_scale, and device alpha).
[[nodiscard]] Nvfp4ActScratchLayout nvfp4_act_scratch_layout(int64_t m, int64_t k) noexcept;

#if defined(__CUDACC__) || defined(WARP_KERNELS_CUDA_API)

// Pre-configures dynamic shared memory attributes (> 48 KiB) for every NVFP4 W4A16 window GEMM
// instantiation reachable for 1 <= m <= max_m, ensuring CUDA Graph capture safety.
[[nodiscard]] warp_status_t nvfp4_w4a16_window_prepare(int64_t max_m) noexcept;

// Narrow-window NVFP4_PLANES W4A16 Swap-AB m16n8k16 BF16 MMA GEMM:
//   Y[m, n] (BF16) = x[m, k] * dequant(w_codes[n, k/2], w_scales_ue4m3, w_global_scale)^T.
// Layout contracts:
//   - x              : [m, k] row-major BF16, 16 B aligned
//   - w_codes        : [n, k/2] uint8_t in row_k_lo_hi E2M1 layout, 16 B aligned
//   - w_scales_ue4m3 : 128x4 SfKMajorAtom UE4M3 scales (<= 0x7E), 16 B aligned
//   - w_global_scale : finite positive FP32 per-tensor scale
//   - out_bf16       : [m, n] row-major BF16, 2 B aligned
//   - scratch        : required only when nvfp4_w4a16_scratch_bytes(m, n, k, sm_count) > 0, 16 B
//                      aligned, uninitialized-safe (no cudaMemset required; CUDA Graph safe).
// Constraints: m > 0, n > 0 with n % 128 == 0, k > 0 with k % 64 == 0, sm_count > 0.
[[nodiscard]] warp_status_t
nvfp4_w4a16_window_gemm_bf16(const __nv_bfloat16* x, const uint8_t* w_codes,
                             const uint8_t* w_scales_ue4m3, float w_global_scale,
                             __nv_bfloat16* out_bf16, int64_t m, int64_t n, int64_t k, int sm_count,
                             void* scratch, size_t scratch_bytes, cudaStream_t stream) noexcept;

// Pre-configures dynamic shared memory attributes (> 48 KiB) for every FP8 W8A16 window GEMM
// instantiation reachable for 1 <= m <= max_m, ensuring CUDA Graph capture safety.
[[nodiscard]] warp_status_t fp8_w8a16_window_prepare(int64_t max_m) noexcept;

// Narrow-window FP8 W8A16 Swap-AB m16n8k16 BF16 MMA GEMM:
//   Y[m, n] (BF16) = x[m, k] * (e4m3(w_codes_e4m3[n, k]) * w_global_scale)^T.
// Layout contracts:
//   - x              : [m, k] row-major BF16, 16 B aligned
//   - w_codes_e4m3   : [n, k] row-major E4M3 bytes, 16 B aligned
//   - w_global_scale : finite positive FP32 per-tensor scale
//   - out_bf16       : [m, n] row-major BF16, 2 B aligned
//   - scratch        : required only when fp8_w8a16_scratch_bytes(m, n, k, sm_count) > 0, 16 B
//                      aligned, uninitialized-safe (no cudaMemset required; CUDA Graph safe).
// Constraints: m > 0, n > 0 with n % 64 == 0, k > 0 with k % 16 == 0, sm_count > 0.
[[nodiscard]] warp_status_t
fp8_w8a16_window_gemm_bf16(const __nv_bfloat16* x, const uint8_t* w_codes_e4m3,
                           float w_global_scale, __nv_bfloat16* out_bf16, int64_t m, int64_t n,
                           int64_t k, int sm_count, void* scratch, size_t scratch_bytes,
                           cudaStream_t stream) noexcept;

// Fused RMSNorm(BF16, weight + weight_offset) + per-tensor FP8 E4M3 activation quantization.
// Dynamic mode (fixed_scale == 0.0f) uses zero-atomic amax reduction requiring scratch != nullptr
// with scratch_bytes >= kActAmaxScratchBytes (4 B aligned); static mode (fixed_scale > 0.0f)
// runs in 1 pass and allows scratch == nullptr.
[[nodiscard]] warp_status_t
rmsnorm_act_fp8_bf16(const __nv_bfloat16* x, const void* weight, WarpElemDType weight_dtype,
                     uint8_t* codes_e4m3_out, float* scale_out, int64_t rows, int64_t k_dim,
                     float eps, void* scratch, size_t scratch_bytes, cudaStream_t stream,
                     float weight_offset = 0.0F, float fixed_scale = 0.0F) noexcept;

// Fused RMSNorm(FP32, weight + weight_offset) + per-tensor FP8 E4M3 activation quantization.
[[nodiscard]] warp_status_t rmsnorm_act_fp8_f32(const float* x, const void* weight,
                                                WarpElemDType weight_dtype, uint8_t* codes_e4m3_out,
                                                float* scale_out, int64_t rows, int64_t k_dim,
                                                float eps, void* scratch, size_t scratch_bytes,
                                                cudaStream_t stream, float weight_offset = 0.0F,
                                                float fixed_scale = 0.0F) noexcept;

// Fused RMSNorm(BF16, weight + weight_offset) + G16 NVFP4 activation quantization.
// Writes [rows, k_dim/2] row_k_lo_hi E2M1 codes, 128x4 swizzled UE4M3 scales (<= 0x7E, 0x00
// padded), and optional device global_scale_out / alpha_out = weight_global_scale * s_global_A.
[[nodiscard]] warp_status_t rmsnorm_act_nvfp4_g16_bf16(
    const __nv_bfloat16* x, const void* weight, WarpElemDType weight_dtype, uint8_t* codes_e2m1_out,
    uint8_t* scales_ue4m3_out, float* global_scale_out, float* alpha_out, float weight_global_scale,
    int64_t rows, int64_t k_dim, float eps, void* scratch, size_t scratch_bytes,
    cudaStream_t stream, float weight_offset = 0.0F, float fixed_global_scale = 0.0F) noexcept;

// Fused RMSNorm(FP32, weight + weight_offset) + G16 NVFP4 activation quantization.
[[nodiscard]] warp_status_t rmsnorm_act_nvfp4_g16_f32(
    const float* x, const void* weight, WarpElemDType weight_dtype, uint8_t* codes_e2m1_out,
    uint8_t* scales_ue4m3_out, float* global_scale_out, float* alpha_out, float weight_global_scale,
    int64_t rows, int64_t k_dim, float eps, void* scratch, size_t scratch_bytes,
    cudaStream_t stream, float weight_offset = 0.0F, float fixed_global_scale = 0.0F) noexcept;

// Fused in-place pre-norm residual add (x_residual += branch_out) + RMSNorm + FP8 E4M3 quant.
// Updates x_residual in-place during Pass 1 (or single pass when fixed_scale > 0.0f) and emits
// codes_e4m3_out and scale_out matching residual_add + rmsnorm_act_fp8.
[[nodiscard]] warp_status_t residual_add_rmsnorm_act_fp8_bf16(
    __nv_bfloat16* x_residual, const __nv_bfloat16* branch_out, const void* norm_w,
    WarpElemDType w_dtype, uint8_t* codes_e4m3_out, float* scale_out, int64_t rows, int hidden_dim,
    float eps, void* scratch, size_t scratch_bytes, cudaStream_t stream, float weight_offset = 0.0F,
    float fixed_scale = 0.0F) noexcept;

[[nodiscard]] warp_status_t
residual_add_rmsnorm_act_fp8_f32(float* x_residual, const __nv_bfloat16* branch_out,
                                 const void* norm_w, WarpElemDType w_dtype, uint8_t* codes_e4m3_out,
                                 float* scale_out, int64_t rows, int hidden_dim, float eps,
                                 void* scratch, size_t scratch_bytes, cudaStream_t stream,
                                 float weight_offset = 0.0F, float fixed_scale = 0.0F) noexcept;

// Fused in-place pre-norm residual add (x_residual += branch_out) + RMSNorm + NVFP4 G16 quant.
// Updates x_residual in-place and writes [rows, hidden_dim/2] E2M1 codes, 128x4 swizzled UE4M3
// scales (<= 0x7E, 0x00 padded), and optional device global_scale_out / alpha_out.
[[nodiscard]] warp_status_t residual_add_rmsnorm_act_nvfp4_g16_bf16(
    __nv_bfloat16* x_residual, const __nv_bfloat16* branch_out, const void* norm_w,
    WarpElemDType w_dtype, uint8_t* codes_e2m1_out, uint8_t* scales_ue4m3_out,
    float* global_scale_out, float* alpha_out, float weight_global_scale, int64_t rows,
    int hidden_dim, float eps, void* scratch, size_t scratch_bytes, cudaStream_t stream,
    float weight_offset = 0.0F, float fixed_global_scale = 0.0F) noexcept;

[[nodiscard]] warp_status_t residual_add_rmsnorm_act_nvfp4_g16_f32(
    float* x_residual, const __nv_bfloat16* branch_out, const void* norm_w, WarpElemDType w_dtype,
    uint8_t* codes_e2m1_out, uint8_t* scales_ue4m3_out, float* global_scale_out, float* alpha_out,
    float weight_global_scale, int64_t rows, int hidden_dim, float eps, void* scratch,
    size_t scratch_bytes, cudaStream_t stream, float weight_offset = 0.0F,
    float fixed_global_scale = 0.0F) noexcept;

#endif

} // namespace warp::kernels
