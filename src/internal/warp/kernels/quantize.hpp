#pragma once

#include "warp.h"

#include <cstddef>
#include <cstdint>
#include <limits>

#if defined(__CUDACC__) || defined(WARP_KERNELS_CUDA_API)
#include <cuda_bf16.h>
#include <cuda_runtime_api.h>
#endif

namespace warp::kernels {

inline constexpr int64_t kQuantGroupSize = 32LL;
inline constexpr uint64_t kMxfp8ScaleTileRows = 128ULL;
inline constexpr uint64_t kMxfp8ScaleTileCols = 4ULL;
inline constexpr uint8_t kMxfp8ScaleUnit = 0x7FU;

inline constexpr int64_t kNvfp4GroupSize = 16LL;
inline constexpr uint64_t kNvfp4ScaleTileRows = 128ULL;
inline constexpr uint64_t kNvfp4ScaleTileCols = 4ULL;
inline constexpr uint8_t kNvfp4ScaleUnit = 0x38U; // UE4M3 1.0
inline constexpr uint8_t kNvfp4ScaleMax = 0x7EU;  // UE4M3 448.0 (max legal; 0x7F/0x80+ forbidden)
inline constexpr uint8_t kNvfp4ScalePad = 0x00U;  // UE4M3 0.0 (zero blocks and 128x4 padding)
inline constexpr size_t kActAmaxScratchBytes = 1024U; // 256 float CTA partial amaxes

[[nodiscard]] constexpr size_t mxfp8_scale_buffer_bytes(int64_t rows, int64_t k_dim) noexcept {
    if (rows <= 0LL || k_dim <= 0LL || (k_dim % kQuantGroupSize) != 0LL) {
        return 0U;
    }
    const auto u_rows = static_cast<uint64_t>(rows);
    const uint64_t k_groups = static_cast<uint64_t>(k_dim) / static_cast<uint64_t>(kQuantGroupSize);
    constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
    if (u_rows > (kMaxU64 - (kMxfp8ScaleTileRows - 1ULL)) ||
        k_groups > (kMaxU64 - (kMxfp8ScaleTileCols - 1ULL))) {
        return 0U;
    }
    const uint64_t padded_rows =
        ((u_rows + kMxfp8ScaleTileRows - 1ULL) / kMxfp8ScaleTileRows) * kMxfp8ScaleTileRows;
    const uint64_t padded_k_groups =
        ((k_groups + kMxfp8ScaleTileCols - 1ULL) / kMxfp8ScaleTileCols) * kMxfp8ScaleTileCols;
    if (padded_rows > (kMaxU64 / padded_k_groups)) {
        return 0U;
    }
    return static_cast<size_t>(padded_rows * padded_k_groups);
}

[[nodiscard]] constexpr size_t nvfp4_scale_buffer_bytes(int64_t rows, int64_t k_dim) noexcept {
    if (rows <= 0LL || k_dim <= 0LL || (k_dim % kNvfp4GroupSize) != 0LL) {
        return 0U;
    }
    const auto u_rows = static_cast<uint64_t>(rows);
    const uint64_t k_groups = static_cast<uint64_t>(k_dim) / static_cast<uint64_t>(kNvfp4GroupSize);
    constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
    if (u_rows > (kMaxU64 - (kNvfp4ScaleTileRows - 1ULL)) ||
        k_groups > (kMaxU64 - (kNvfp4ScaleTileCols - 1ULL))) {
        return 0U;
    }
    const uint64_t padded_rows =
        ((u_rows + kNvfp4ScaleTileRows - 1ULL) / kNvfp4ScaleTileRows) * kNvfp4ScaleTileRows;
    const uint64_t padded_k_groups =
        ((k_groups + kNvfp4ScaleTileCols - 1ULL) / kNvfp4ScaleTileCols) * kNvfp4ScaleTileCols;
    if (padded_rows > (kMaxU64 / padded_k_groups)) {
        return 0U;
    }
    return static_cast<size_t>(padded_rows * padded_k_groups);
}

[[nodiscard]] constexpr size_t nvfp4_codes_buffer_bytes(int64_t rows, int64_t k_dim) noexcept {
    if (rows <= 0LL || k_dim <= 0LL || (k_dim % kNvfp4GroupSize) != 0LL) {
        return 0U;
    }
    const auto u_rows = static_cast<uint64_t>(rows);
    const uint64_t row_bytes = static_cast<uint64_t>(k_dim) / 2ULL;
    constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
    if (u_rows > (kMaxU64 / row_bytes)) {
        return 0U;
    }
    return static_cast<size_t>(u_rows * row_bytes);
}

#if defined(__CUDACC__) || defined(WARP_KERNELS_CUDA_API)

// Quantizes [rows, k_dim] BF16 activations per G32 group to symmetric int8 (d = amax / 127.0f).
// Each 32-byte group stores the 16 even-k codes in bytes [0..15] and 16 odd-k codes in [16..31].
[[nodiscard]] warp_status_t act_q8_g32_bf16(const __nv_bfloat16* x, int8_t* codes_out,
                                            float* scales_out, int32_t* q_sums_out, int64_t rows,
                                            int64_t k_dim, cudaStream_t stream) noexcept;

// Quantizes [rows, k_dim] BF16 activations to row-major E4M3 codes and 128x4 swizzled UE8M0
// per-32 scales over mxfp8_scale_buffer_bytes(rows, k_dim) bytes, filling padded cells with 0x7F.
[[nodiscard]] warp_status_t act_mxfp8_g32_bf16(const __nv_bfloat16* x, uint8_t* codes_e4m3_out,
                                               uint8_t* scales_ue8m0_out, int64_t rows,
                                               int64_t k_dim, cudaStream_t stream) noexcept;

// Quantizes [rows, k_dim] BF16 activations per-tensor to row-major E4M3 codes and device FP32
// scale *scale_out = (fixed_scale > 0) ? fixed_scale : ((amax == 0) ? 1.0f : amax / 448.0f).
// Dynamic mode (fixed_scale == 0.0f) uses zero-memset, zero-atomic 2-pass amax reduction requiring
// scratch != nullptr with scratch_bytes >= kActAmaxScratchBytes (4 B aligned).
// Static mode (fixed_scale > 0.0f) runs in 1 pass and allows scratch == nullptr.
[[nodiscard]] warp_status_t act_fp8_bf16(const __nv_bfloat16* x, uint8_t* codes_e4m3_out,
                                         float* scale_out, int64_t rows, int64_t k_dim,
                                         void* scratch, size_t scratch_bytes, cudaStream_t stream,
                                         float fixed_scale = 0.0F) noexcept;

// Quantizes [rows, k_dim] BF16 activations to K-contiguous row_k_lo_hi E2M1 codes [rows, k_dim/2]
// and 128x4 swizzled UE4M3 block-16 scales over nvfp4_scale_buffer_bytes(rows, k_dim) bytes.
// Zero blocks and all K-tail/M-tail padded cells are written as 0x00; non-zero block scales are
// saturated in FP32 to [2^-9, 448.0] -> UE4M3 in [0x01, 0x7E] (never 0x00, 0x7F, or >= 0x80).
// Computes s_global_A = (fixed_global_scale > 0) ? fixed_global_scale
//                                                : ((amax == 0) ? 1.0f : amax / (448.0f * 6.0f)),
// optionally writing *global_scale_out = s_global_A and
// *alpha_out = weight_global_scale * s_global_A on device.
// Requires: rows > 0, k_dim > 0, k_dim % 32 == 0, x 16 B aligned, codes_e2m1_out and
// scales_ue4m3_out 256 B aligned, and (when fixed_global_scale == 0.0f) scratch 16 B aligned with
// scratch_bytes >= kActAmaxScratchBytes.
[[nodiscard]] warp_status_t act_nvfp4_g16_bf16(const __nv_bfloat16* x, uint8_t* codes_e2m1_out,
                                               uint8_t* scales_ue4m3_out, float* global_scale_out,
                                               float* alpha_out, float weight_global_scale,
                                               int64_t rows, int64_t k_dim, void* scratch,
                                               size_t scratch_bytes, cudaStream_t stream,
                                               float fixed_global_scale = 0.0F) noexcept;

#endif

} // namespace warp::kernels
