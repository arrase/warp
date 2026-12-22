#include "warp/kernels/quantize.hpp"

#include "warp/kernels/narrow_bf16.cuh"
#include "warp/kernels/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace warp::kernels {
namespace {

inline constexpr int kBlockThreads = 256;
inline constexpr int kWarpSize = 32;
inline constexpr int kWarpsPerBlock = kBlockThreads / kWarpSize;
inline constexpr uint64_t kGroupsPerBlock = 128ULL; // 2 threads per G16 group
inline constexpr uint64_t kMaxAmaxBlocks = 256ULL;
inline constexpr uint64_t kMaxGridBlocks = 65535ULL;
inline constexpr int64_t kNvfp4KAlign = 32LL;
inline constexpr size_t kNvfp4OutputAlignBytes = 256U;
inline constexpr float kFp8E4M3Max = 448.0F;
inline constexpr float kFp4E2M1Max = 6.0F;
inline constexpr float kUe4m3MinSubnormal = 0x1p-9F;

static_assert(kMaxAmaxBlocks * sizeof(float) == kActAmaxScratchBytes);

struct Float8 {
    float4 lo;
    float4 hi;
};

[[nodiscard]] bool is_aligned(const void* ptr, size_t align) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & (align - 1U)) == 0U;
}

__device__ __forceinline__ float2 bf16x2_bits_to_f32x2(uint32_t bits) noexcept {
    __nv_bfloat162 pair;
    memcpy(&pair, &bits, sizeof(pair));
    return __bfloat1622float2(pair);
}

__device__ __forceinline__ Float8 load_bf16x8(const __nv_bfloat16* ptr) noexcept {
    const uint4 raw = *reinterpret_cast<const uint4*>(ptr);
    const float2 p0 = bf16x2_bits_to_f32x2(raw.x);
    const float2 p1 = bf16x2_bits_to_f32x2(raw.y);
    const float2 p2 = bf16x2_bits_to_f32x2(raw.z);
    const float2 p3 = bf16x2_bits_to_f32x2(raw.w);
    return {make_float4(p0.x, p0.y, p1.x, p1.y), make_float4(p2.x, p2.y, p3.x, p3.y)};
}

__device__ __forceinline__ float max_abs_float8(Float8 v) noexcept {
    return fmaxf(fmaxf(fmaxf(fabsf(v.lo.x), fabsf(v.lo.y)), fmaxf(fabsf(v.lo.z), fabsf(v.lo.w))),
                 fmaxf(fmaxf(fabsf(v.hi.x), fabsf(v.hi.y)), fmaxf(fabsf(v.hi.z), fabsf(v.hi.w))));
}

__device__ __forceinline__ float warp_max(float v) noexcept {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFU, v, offset));
    }
    return v;
}

__device__ __forceinline__ float block_max(float v) noexcept {
    __shared__ float warp_maxes[kWarpsPerBlock];
    v = warp_max(v);
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int warp = static_cast<int>(threadIdx.x >> 5U);
    if (lane == 0) {
        warp_maxes[warp] = v;
    }
    __syncthreads();

    if (threadIdx.x == 0U) {
        float total = 0.0F;
#pragma unroll
        for (int i = 0; i < kWarpsPerBlock; ++i) {
            total = fmaxf(total, warp_maxes[i]);
        }
        warp_maxes[0] = total;
    }
    __syncthreads();
    return warp_maxes[0];
}

__device__ __forceinline__ uint16_t f32x2_to_e4m3x2(float v0, float v1) noexcept {
    uint16_t packed = 0U;
    // PTX cvt.rn.satfinite.e4m3x2.f32 d, a, b writes b into d[7:0] and a into d[15:8].
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(packed) : "f"(v1), "f"(v0));
    return packed;
}

__device__ __forceinline__ float scale_div_nvfp4(float v, float s_blk, float s_global,
                                                 float total_scale) noexcept {
    if (total_scale > 0.0F && isfinite(total_scale)) {
        return __fdiv_rn(v, total_scale);
    }
    return __fdiv_rn(__fdiv_rn(v, s_blk), s_global);
}

__device__ __forceinline__ size_t nvfp4_scale_offset(uint64_t row, uint64_t kg,
                                                     uint64_t k_tiles) noexcept {
    const uint64_t tile_idx = ((row >> 7U) * k_tiles) + (kg >> 2U);
    const uint64_t in_tile_row = row & 127ULL;
    const uint64_t in_tile_off =
        ((in_tile_row & 31ULL) << 4U) + ((in_tile_row >> 5U) << 2U) + (kg & 3ULL);
    return static_cast<size_t>((tile_idx << 9U) + in_tile_off);
}

__global__ void __launch_bounds__(kBlockThreads)
    act_nvfp4_amax_kernel(const __nv_bfloat16* x, float* scratch_f32, uint64_t n_vecs) {
    pdl_wait();

    float local_max = 0.0F;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(kBlockThreads);
    for (uint64_t idx = (static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(kBlockThreads)) +
                        static_cast<uint64_t>(threadIdx.x);
         idx < n_vecs; idx += stride) {
        const Float8 v = load_bf16x8(x + (static_cast<size_t>(idx) * 8U));
        local_max = fmaxf(local_max, max_abs_float8(v));
    }

    const float cta_max = block_max(local_max);
    if (threadIdx.x == 0U) {
        scratch_f32[blockIdx.x] = cta_max;
    }

    pdl_launch_dependents();
}

template <bool kDynamic>
__global__ void __launch_bounds__(kBlockThreads)
    act_nvfp4_g16_bf16_kernel(const __nv_bfloat16* x, const float* scratch_f32,
                              uint8_t* codes_e2m1_out, uint8_t* scales_ue4m3_out,
                              float* global_scale_out, float* alpha_out, float weight_global_scale,
                              uint64_t rows, uint64_t k_groups, uint64_t k_tiles,
                              uint32_t amax_blocks, uint32_t quant_blocks, uint32_t pad_blocks,
                              float fixed_global_scale) {
    pdl_wait();

    if (blockIdx.x < quant_blocks) {
        float s_global_a = fixed_global_scale;
        if constexpr (kDynamic) {
            const float partial = (threadIdx.x < amax_blocks) ? scratch_f32[threadIdx.x] : 0.0F;
            const float amax = block_max(partial);
            s_global_a = (amax == 0.0F) ? 1.0F : __fdiv_rn(amax, kFp8E4M3Max * kFp4E2M1Max);
        }

        if (blockIdx.x == 0U && threadIdx.x == 0U) {
            if (global_scale_out != nullptr) {
                *global_scale_out = s_global_a;
            }
            if (alpha_out != nullptr) {
                *alpha_out = weight_global_scale * s_global_a;
            }
        }

        const int sub_lane = static_cast<int>(threadIdx.x & 1U);
        const uint64_t total_groups = rows * k_groups;
        const uint64_t start_group =
            (static_cast<uint64_t>(blockIdx.x) * kGroupsPerBlock) + (threadIdx.x >> 1U);
        const uint64_t group_stride = static_cast<uint64_t>(quant_blocks) * kGroupsPerBlock;
        const uint64_t padded_groups =
            ((total_groups + kGroupsPerBlock - 1ULL) / kGroupsPerBlock) * kGroupsPerBlock;

        for (uint64_t g = start_group; g < padded_groups; g += group_stride) {
            const bool active = g < total_groups;
            Float8 v{};
            if (active) {
                const size_t base =
                    (static_cast<size_t>(g) * 16U) + (static_cast<size_t>(sub_lane) * 8U);
                v = load_bf16x8(x + base);
            }

            float group_amax = max_abs_float8(v);
            group_amax = fmaxf(group_amax, __shfl_xor_sync(0xFFFFFFFFU, group_amax, 1));

            if (active) {
                uint8_t scale_byte = kNvfp4ScalePad;
                uint32_t packed_word = 0U;
                if (group_amax > 0.0F) {
                    const float denom = kFp4E2M1Max * s_global_a;
                    const float raw_s =
                        (denom > 0.0F && isfinite(denom))
                            ? __fdiv_rn(group_amax, denom)
                            : __fdiv_rn(__fdiv_rn(group_amax, kFp4E2M1Max), s_global_a);
                    const float s_sat = fminf(fmaxf(raw_s, kUe4m3MinSubnormal), kFp8E4M3Max);
                    scale_byte = static_cast<uint8_t>(f32x2_to_e4m3x2(s_sat, 0.0F) & 0xFFU);
                    const float s_blk = ue4m3_to_f32(scale_byte);
                    const float total_scale = s_blk * s_global_a;

                    const uint8_t b0 =
                        f32x2_to_e2m1x2(scale_div_nvfp4(v.lo.x, s_blk, s_global_a, total_scale),
                                        scale_div_nvfp4(v.lo.y, s_blk, s_global_a, total_scale));
                    const uint8_t b1 =
                        f32x2_to_e2m1x2(scale_div_nvfp4(v.lo.z, s_blk, s_global_a, total_scale),
                                        scale_div_nvfp4(v.lo.w, s_blk, s_global_a, total_scale));
                    const uint8_t b2 =
                        f32x2_to_e2m1x2(scale_div_nvfp4(v.hi.x, s_blk, s_global_a, total_scale),
                                        scale_div_nvfp4(v.hi.y, s_blk, s_global_a, total_scale));
                    const uint8_t b3 =
                        f32x2_to_e2m1x2(scale_div_nvfp4(v.hi.z, s_blk, s_global_a, total_scale),
                                        scale_div_nvfp4(v.hi.w, s_blk, s_global_a, total_scale));
                    packed_word = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8U) |
                                  (static_cast<uint32_t>(b2) << 16U) |
                                  (static_cast<uint32_t>(b3) << 24U);
                }

                const size_t code_off =
                    (static_cast<size_t>(g) * 8U) + (static_cast<size_t>(sub_lane) * 4U);
                *reinterpret_cast<uint32_t*>(codes_e2m1_out + code_off) = packed_word;

                if (sub_lane == 0) {
                    const uint64_t row = g / k_groups;
                    const uint64_t kg = g - (row * k_groups);
                    const size_t scale_off = nvfp4_scale_offset(row, kg, k_tiles);
                    scales_ue4m3_out[scale_off] = scale_byte;
                    if (kg + 1ULL == k_groups) {
                        const uint32_t tail_cols = static_cast<uint32_t>(3ULL - (kg & 3ULL));
                        for (uint32_t c = 1U; c <= tail_cols; ++c) {
                            scales_ue4m3_out[scale_off + c] = kNvfp4ScalePad;
                        }
                    }
                }
            }
        }
    } else {
        const uint64_t pad_block = static_cast<uint64_t>(blockIdx.x - quant_blocks);
        const uint64_t pad_stride =
            static_cast<uint64_t>(pad_blocks) * static_cast<uint64_t>(kBlockThreads);
        const uint64_t last_row_tile = (rows - 1ULL) >> 7U;
        const uint64_t pad_rows = ((last_row_tile + 1ULL) << 7U) - rows;
        const uint64_t pad_words = pad_rows * k_tiles;

        for (uint64_t idx = (pad_block * static_cast<uint64_t>(kBlockThreads)) +
                            static_cast<uint64_t>(threadIdx.x);
             idx < pad_words; idx += pad_stride) {
            const uint64_t k_tile = idx / pad_rows;
            const uint64_t r_off = idx - (k_tile * pad_rows);
            const uint64_t in_tile_row = (rows + r_off) & 127ULL;
            const size_t tile_base =
                static_cast<size_t>(((last_row_tile * k_tiles) + k_tile) << 9U);
            const size_t in_tile_off =
                static_cast<size_t>(((in_tile_row & 31ULL) << 4U) + ((in_tile_row >> 5U) << 2U));
            *reinterpret_cast<uint32_t*>(scales_ue4m3_out + tile_base + in_tile_off) = 0U;
        }
    }

    pdl_launch_dependents();
}

} // namespace

warp_status_t act_nvfp4_g16_bf16(const __nv_bfloat16* x, uint8_t* codes_e2m1_out,
                                 uint8_t* scales_ue4m3_out, float* global_scale_out,
                                 float* alpha_out, float weight_global_scale, int64_t rows,
                                 int64_t k_dim, void* scratch, size_t scratch_bytes,
                                 cudaStream_t stream, float fixed_global_scale) noexcept {
    constexpr int64_t kMaxDim = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    if (x == nullptr || codes_e2m1_out == nullptr || scales_ue4m3_out == nullptr || rows <= 0LL ||
        k_dim <= 0LL || (k_dim % kNvfp4KAlign) != 0LL || rows > kMaxDim || k_dim > kMaxDim ||
        !is_aligned(x, 16U) || !is_aligned(codes_e2m1_out, kNvfp4OutputAlignBytes) ||
        !is_aligned(scales_ue4m3_out, kNvfp4OutputAlignBytes) ||
        (global_scale_out != nullptr && !is_aligned(global_scale_out, sizeof(float))) ||
        (alpha_out != nullptr && !is_aligned(alpha_out, sizeof(float))) ||
        !std::isfinite(fixed_global_scale) || fixed_global_scale < 0.0F ||
        !std::isfinite(weight_global_scale) ||
        (alpha_out != nullptr ? (weight_global_scale <= 0.0F) : (weight_global_scale < 0.0F))) {
        return WARP_ERR_INVALID_ARG;
    }

    const bool dynamic = (fixed_global_scale == 0.0F);
    if (dynamic &&
        (scratch == nullptr || scratch_bytes < kActAmaxScratchBytes || !is_aligned(scratch, 16U))) {
        return WARP_ERR_INVALID_ARG;
    }

    const uint64_t u_rows = static_cast<uint64_t>(rows);
    const uint64_t u_k = static_cast<uint64_t>(k_dim);
    const uint64_t k_groups = u_k / static_cast<uint64_t>(kNvfp4GroupSize);
    const uint64_t k_tiles = (k_groups + kNvfp4ScaleTileCols - 1ULL) / kNvfp4ScaleTileCols;
    const uint64_t total_groups = u_rows * k_groups;
    const uint64_t padded_rows =
        ((u_rows + kNvfp4ScaleTileRows - 1ULL) / kNvfp4ScaleTileRows) * kNvfp4ScaleTileRows;
    const uint64_t pad_words = (padded_rows - u_rows) * k_tiles;

    const auto quant_blocks = static_cast<uint32_t>(std::min<uint64_t>(
        kMaxGridBlocks, (total_groups + kGroupsPerBlock - 1ULL) / kGroupsPerBlock));
    const auto pad_blocks =
        (pad_words == 0ULL)
            ? 0U
            : static_cast<uint32_t>(std::min<uint64_t>(
                  kMaxGridBlocks, (pad_words + static_cast<uint64_t>(kBlockThreads) - 1ULL) /
                                      static_cast<uint64_t>(kBlockThreads)));
    const dim3 quant_grid(quant_blocks + pad_blocks);
    const dim3 block(kBlockThreads);

    if (dynamic) {
        const uint64_t n_vecs = (u_rows * u_k) >> 3U;
        const auto amax_blocks = static_cast<uint32_t>(std::min<uint64_t>(
            kMaxAmaxBlocks, (n_vecs + static_cast<uint64_t>(kBlockThreads) - 1ULL) /
                                static_cast<uint64_t>(kBlockThreads)));
        auto* scratch_f32 = static_cast<float*>(scratch);
        const warp_status_t amax_st = launch_pdl(act_nvfp4_amax_kernel, dim3(amax_blocks), block,
                                                 0U, stream, x, scratch_f32, n_vecs);
        if (amax_st != WARP_OK) {
            return amax_st;
        }
        return launch_pdl(act_nvfp4_g16_bf16_kernel<true>, quant_grid, block, 0U, stream, x,
                          scratch_f32, codes_e2m1_out, scales_ue4m3_out, global_scale_out,
                          alpha_out, weight_global_scale, u_rows, k_groups, k_tiles, amax_blocks,
                          quant_blocks, pad_blocks, 0.0F);
    }

    return launch_pdl(act_nvfp4_g16_bf16_kernel<false>, quant_grid, block, 0U, stream, x, nullptr,
                      codes_e2m1_out, scales_ue4m3_out, global_scale_out, alpha_out,
                      weight_global_scale, u_rows, k_groups, k_tiles, 0U, quant_blocks, pad_blocks,
                      fixed_global_scale);
}

} // namespace warp::kernels
