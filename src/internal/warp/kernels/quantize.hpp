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

#endif

} // namespace warp::kernels
