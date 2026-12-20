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

inline constexpr int64_t kInt4GemmRowAlign = 64LL;
inline constexpr int64_t kInt4GemmKAlign = 32LL;
inline constexpr size_t kTmaBaseAlignBytes = 128U;
inline constexpr size_t kW4A16BaseAlignBytes = 16U;
inline constexpr size_t kInt4ScratchAlignBytes = 256U;
// Gate F calibrated crossover on RTX 5060 Ti (sm_120): W4A16 TC=1 wins across calibrated dense
// projection shapes at M <= 16 (-15.7% to -16.9% full-layer latency); W4A8 TMA wins starting at
// M = 17 (-12.5% to -63%).
inline constexpr int64_t kDefaultInt4MSwitch = 17LL;
// Full-rate BF16 Blackwell workstation SKUs (e.g. RTX PRO, INT8/BF16 ratio ~2.0x) keep W4A16
// ahead up to M <= 32; W4A8 TMA wins starting at M = 33.
inline constexpr int64_t kFullRateBf16Int4MSwitch = 33LL;

enum class Int4GemmRegime : uint8_t {
    DecodeW4A16 = 0U,
    PrefillW4A8 = 1U,
};

struct Int4GemmCalibration {
    int sm_count = 0;
    int64_t m_switch = kDefaultInt4MSwitch;
};

struct W4A8ScratchLayout {
    size_t codes_offset = 0U;
    size_t scales_offset = 0U;
    size_t total_bytes = 0U;
};

// Returns SKU-calibrated INT4_SYM_G32 dispatch parameters (reused by Phase 14 MoE).
[[nodiscard]] Int4GemmCalibration default_int4_gemm_calibration(int sm_count) noexcept;

// Returns per-SKU roofline-calibrated INT4_SYM_G32 dispatch parameters (reusable by Phase 14 MoE).
// Half-rate BF16 SKUs (INT8/BF16 >= 3.0, e.g. GeForce 4.0x) select kDefaultInt4MSwitch (17);
// full-rate BF16 Blackwell workstation SKUs (INT8/BF16 < 3.0, e.g. RTX PRO ~2.0x) select
// kFullRateBf16Int4MSwitch (33).
[[nodiscard]] Int4GemmCalibration
calibrate_int4_gemm_from_roofline(int sm_count, double bf16_tflops, double int8_tops) noexcept;

// Selects DecodeW4A16 (m < cal.m_switch) vs PrefillW4A8 (m >= cal.m_switch).
[[nodiscard]] Int4GemmRegime select_int4_gemm_regime(const Int4GemmCalibration& cal, int64_t m,
                                                     int64_t n, int64_t k) noexcept;

// Deterministic split-K factor for W4A16 decode keyed strictly by (n, k, sm_count) — never m.
[[nodiscard]] int choose_w4a16_split_k(int64_t n, int64_t k, int sm_count) noexcept;

// Computes 256 B-aligned scratch slices for act_q8_g32 codes and scales feeding W4A8 prefill.
[[nodiscard]] W4A8ScratchLayout w4a8_scratch_layout(int64_t m, int64_t k) noexcept;

// Scratch bytes needed by w4a16_decode_gemm_bf16 (0 when split-K == 1; 256 B-aligned FP32 partials
// otherwise).
[[nodiscard]] size_t w4a16_decode_scratch_bytes(int64_t m, int64_t n, int64_t k,
                                                int sm_count) noexcept;

// Scratch bytes needed by int4_sym_g32_gemm_bf16 for the selected regime (zero hot-path mallocs).
[[nodiscard]] size_t int4_gemm_scratch_bytes(const Int4GemmCalibration& cal, int64_t m, int64_t n,
                                             int64_t k) noexcept;

#if defined(__CUDACC__) || defined(WARP_KERNELS_CUDA_API)

// Prefill W4A8 2D-TMA GEMM: Y[m, n] (BF16) = dequant(act_q8[m, k]) * dequant(w_int4[n, k])^T.
// Layout contracts:
//   - act_codes  : [m, k] int8_t in G32 even/odd layout ([0..15] even k, [16..31] odd k), 128 B
//   - act_scales : [m, k/32] float per-group scales, 128 B aligned
//   - w_codes    : [n, k/2] uint8_t in row_k_lo_hi excess-8 layout (nib = q + 8), 128 B aligned
//   - w_scales   : [n/64, k/32, 64] FP16 (uint16_t) in tile_n64_k32 layout, 128 B aligned
//   - out_bf16   : [m, n] row-major BF16, 4 B aligned
// Constraints: m > 0, n > 0 with n % 64 == 0, k > 0 with k % 32 == 0.
[[nodiscard]] warp_status_t w4a8_tma_gemm_bf16(const int8_t* act_codes, const float* act_scales,
                                               const uint8_t* w_codes, const uint16_t* w_scales,
                                               __nv_bfloat16* out_bf16, int64_t m, int64_t n,
                                               int64_t k, cudaStream_t stream) noexcept;

// Pre-configures dynamic shared memory attributes (> 48 KiB) for every W4A16 decode kernel
// instantiation reachable for 1 <= m <= max_m, ensuring CUDA Graph capture safety for M >= 15.
[[nodiscard]] warp_status_t w4a16_decode_prepare(int64_t max_m) noexcept;

// Decode W4A16 Swap-AB m16n8k16 BF16 MMA window_gemm: Y[m, n] = x[m, k] * dequant(w_int4[n, k])^T.
// Layout contracts:
//   - x          : [m, k] row-major BF16, 16 B aligned
//   - w_codes    : [n, k/2] uint8_t in row_k_lo_hi excess-8 layout (nib = q + 8), 16 B aligned
//   - w_scales   : [n/64, k/32, 64] FP16 (uint16_t) in tile_n64_k32 layout, 16 B aligned
//   - out_bf16   : [m, n] row-major BF16, 2 B aligned
//   - scratch    : required only when w4a16_decode_scratch_bytes(m, n, k, sm_count) > 0, 16 B
//                  aligned, uninitialized-safe (no cudaMemset required; CUDA Graph replay-safe).
// Constraints: m > 0, n > 0 with n % 64 == 0, k > 0 with k % 32 == 0, sm_count > 0.
[[nodiscard]] warp_status_t
w4a16_decode_gemm_bf16(const __nv_bfloat16* x, const uint8_t* w_codes, const uint16_t* w_scales,
                       __nv_bfloat16* out_bf16, int64_t m, int64_t n, int64_t k, int sm_count,
                       void* scratch, size_t scratch_bytes, cudaStream_t stream) noexcept;

// Unified INT4_SYM_G32 GEMM dispatcher: routes m < cal.m_switch to W4A16 decode and
// m >= cal.m_switch to act_q8_g32_bf16 + w4a8_tma_gemm_bf16 using caller-provided scratch.
[[nodiscard]] warp_status_t int4_sym_g32_gemm_bf16(const __nv_bfloat16* x, const uint8_t* w_codes,
                                                   const uint16_t* w_scales, __nv_bfloat16* y,
                                                   int64_t m, int64_t n, int64_t k,
                                                   const Int4GemmCalibration& cal, void* scratch,
                                                   size_t scratch_bytes,
                                                   cudaStream_t stream) noexcept;

// Fused Gate D(b): [rows, 2*ffn_dim] BF16 -> exact cancellation-free GeGLU -> G32 even/odd Q8.
// Constraints: rows > 0, ffn_dim > 0 with ffn_dim % 32 == 0.
[[nodiscard]] warp_status_t geglu_q8_g32_bf16(const __nv_bfloat16* gate_up, int8_t* codes_out,
                                              float* scales_out, int64_t rows, int64_t ffn_dim,
                                              cudaStream_t stream) noexcept;

// Fused Gate D(c): [rows, hidden_dim] FP32 residual + direct (* w) BF16 weight -> G32 even/odd Q8.
// Constraints: rows > 0, hidden_dim > 0 with hidden_dim % 32 == 0, eps >= 0 finite;
// if weight != nullptr, weight_dtype must be WarpElemDType::BF16.
[[nodiscard]] warp_status_t rmsnorm_q8_g32_f32(const float* x, const void* weight,
                                               WarpElemDType weight_dtype, int8_t* codes_out,
                                               float* scales_out, int64_t rows, int64_t hidden_dim,
                                               float eps, cudaStream_t stream) noexcept;

#endif

} // namespace warp::kernels
