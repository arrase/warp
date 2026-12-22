#pragma once

#include "warp.h"

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(WARP_KERNELS_CUDA_API)
#include <cuda_bf16.h>
#include <cuda_runtime_api.h>
#endif

namespace warp::kernels {

#if defined(__CUDACC__) || defined(WARP_KERNELS_CUDA_API)

// Pre-configures dynamic shared memory attributes for all gate_up + SwiGLU kernel schedules on
// the active device for CUDA Graph capture safety.
[[nodiscard]] warp_status_t nvfp4_gate_up_swiglu_prepare() noexcept;

// Custom sm_120a-real TMA + OMMA.SF fused gate_up GEMM with register-epilogue SwiGLU emitting
// [rows, ffn_dim] row-major BF16 (Gate B dynamic-scale winner).
// Layout contracts:
//   - a_codes                : [rows, k_dim/2] row_k_lo_hi E2M1 codes, 256 B aligned
//   - a_scales_ue4m3         : 128x4 swizzled UE4M3 scales for [rows, k_dim/16], 256 B aligned
//   - w_gate_up_codes        : [2*ffn_dim, k_dim/2] row_k_lo_hi E2M1 ([gate; up]), 256 B aligned
//   - w_gate_up_scales_ue4m3 : 128x4 swizzled UE4M3 scales for [2*ffn_dim, k_dim/16], 256 B aligned
//   - alpha_dev              : device FP32 scalar s_global_W * s_global_A, 4 B aligned
//   - out_bf16               : [rows, ffn_dim] row-major BF16, 4 B aligned
// Constraints: rows > 0, ffn_dim > 0 with ffn_dim % 128 == 0, k_dim > 0 with k_dim % 64 == 0.
[[nodiscard]] warp_status_t
nvfp4_gate_up_swiglu_bf16(const uint8_t* a_codes, const uint8_t* a_scales_ue4m3,
                          const uint8_t* w_gate_up_codes, const uint8_t* w_gate_up_scales_ue4m3,
                          const float* alpha_dev, __nv_bfloat16* out_bf16, int64_t rows,
                          int64_t ffn_dim, int64_t k_dim, cudaStream_t stream) noexcept;

// Static-scale NVFP4 epilogue variant (Gate B static-scale winner) — same TMA + OMMA.SF fused
// gate_up + SwiGLU mainloop, quantizing SwiGLU outputs directly in registers with
// fixed_global_scale > 0.0f into [rows, ffn_dim/2] E2M1 codes and 128x4 swizzled UE4M3 scales
// (0x00 padded for zero blocks and M-tail rows), optionally writing
// *out_global_scale = fixed_global_scale and
// *out_alpha = down_weight_global_scale * fixed_global_scale on device.
// Constraints: same input contracts as nvfp4_gate_up_swiglu_bf16; out_codes_e2m1 and
// out_scales_ue4m3 256 B aligned; fixed_global_scale > 0.0f finite.
[[nodiscard]] warp_status_t
nvfp4_gate_up_swiglu_nvfp4(const uint8_t* a_codes, const uint8_t* a_scales_ue4m3,
                           const uint8_t* w_gate_up_codes, const uint8_t* w_gate_up_scales_ue4m3,
                           const float* alpha_dev, uint8_t* out_codes_e2m1,
                           uint8_t* out_scales_ue4m3, float* out_global_scale, float* out_alpha,
                           float down_weight_global_scale, float fixed_global_scale, int64_t rows,
                           int64_t ffn_dim, int64_t k_dim, cudaStream_t stream) noexcept;

#endif

} // namespace warp::kernels
