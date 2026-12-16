#include "warp/kernels/quantize.hpp"

#include "warp/kernels/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>

namespace warp::kernels {
namespace {

inline constexpr int kBlockThreads = 256;
inline constexpr uint64_t kGroupsPerBlock = 64ULL; // 4 threads per G32 group
inline constexpr uint64_t kMaxGridBlocks = 65535ULL;
inline constexpr uint32_t kMxfp8ScalePadWord = 0x7F7F7F7FU;

struct Float8 {
    float4 lo;
    float4 hi;
};

[[nodiscard]] bool is_aligned_16(const void* ptr) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & 15U) == 0U;
}

[[nodiscard]] bool is_aligned_8(const void* ptr) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & 7U) == 0U;
}

[[nodiscard]] bool is_aligned_4(const void* ptr) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & 3U) == 0U;
}

__device__ __forceinline__ float2 bf16x2_bits_to_f32x2(uint32_t bits) noexcept {
    __nv_bfloat162 pair;
    memcpy(&pair, &bits, sizeof(pair));
    return __bfloat1622float2(pair);
}

template <bool kVec>
__device__ __forceinline__ Float8 load_bf16x8(const __nv_bfloat16* ptr) noexcept {
    if constexpr (kVec) {
        const uint4 raw = *reinterpret_cast<const uint4*>(ptr);
        const float2 p0 = bf16x2_bits_to_f32x2(raw.x);
        const float2 p1 = bf16x2_bits_to_f32x2(raw.y);
        const float2 p2 = bf16x2_bits_to_f32x2(raw.z);
        const float2 p3 = bf16x2_bits_to_f32x2(raw.w);
        return {make_float4(p0.x, p0.y, p1.x, p1.y), make_float4(p2.x, p2.y, p3.x, p3.y)};
    }
    return {make_float4(__bfloat162float(ptr[0]), __bfloat162float(ptr[1]),
                        __bfloat162float(ptr[2]), __bfloat162float(ptr[3])),
            make_float4(__bfloat162float(ptr[4]), __bfloat162float(ptr[5]),
                        __bfloat162float(ptr[6]), __bfloat162float(ptr[7]))};
}

__device__ __forceinline__ uint8_t compute_mxfp8_scale_ue8m0(float amax) noexcept {
    if (amax == 0.0F) {
        return kMxfp8ScaleUnit;
    }
    const uint32_t u = __float_as_uint(amax);
    const uint32_t exp_bits = (u >> 23U) & 0xFFU;
    if (exp_bits == 0U) {
        return 0U;
    }
    const uint32_t mant = u & 0x7FFFFFU;
    const int32_t exp_unbiased = static_cast<int32_t>(exp_bits) - 127;
    const int32_t e = (mant <= 0x600000U) ? (exp_unbiased - 8) : (exp_unbiased - 7);
    const int32_t biased = max(0, min(254, e + 127));
    return static_cast<uint8_t>(biased);
}

__device__ __forceinline__ uint16_t f32x2_to_e4m3x2(float v0, float v1) noexcept {
    uint16_t packed = 0U;
    // PTX cvt.rn.satfinite.e4m3x2.f32 d, a, b writes b into d[7:0] and a into d[15:8].
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(packed) : "f"(v1), "f"(v0));
    return packed;
}

__device__ __forceinline__ uint2 quantize_e4m3x8(Float8 v, float amax,
                                                 uint8_t scale_ue8m0) noexcept {
    if (amax == 0.0F) {
        return make_uint2(0U, 0U);
    }
    // compute_mxfp8_scale_ue8m0 produces biased <= 248 for all FP32/BF16 values, so 254 - biased
    // is always a normal positive power-of-two FP32 exponent in [6, 254].
    const float inv_scale = __uint_as_float((254U - static_cast<uint32_t>(scale_ue8m0)) << 23U);

    const uint16_t p0 = f32x2_to_e4m3x2(v.lo.x * inv_scale, v.lo.y * inv_scale);
    const uint16_t p1 = f32x2_to_e4m3x2(v.lo.z * inv_scale, v.lo.w * inv_scale);
    const uint16_t p2 = f32x2_to_e4m3x2(v.hi.x * inv_scale, v.hi.y * inv_scale);
    const uint16_t p3 = f32x2_to_e4m3x2(v.hi.z * inv_scale, v.hi.w * inv_scale);
    return make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16U),
                      static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16U));
}

template <bool kVec>
__device__ __forceinline__ void store_u8x8(uint8_t* dst, uint2 words) noexcept {
    if constexpr (kVec) {
        *reinterpret_cast<uint2*>(dst) = words;
        return;
    }
    dst[0] = static_cast<uint8_t>(words.x & 0xFFU);
    dst[1] = static_cast<uint8_t>((words.x >> 8U) & 0xFFU);
    dst[2] = static_cast<uint8_t>((words.x >> 16U) & 0xFFU);
    dst[3] = static_cast<uint8_t>((words.x >> 24U) & 0xFFU);
    dst[4] = static_cast<uint8_t>(words.y & 0xFFU);
    dst[5] = static_cast<uint8_t>((words.y >> 8U) & 0xFFU);
    dst[6] = static_cast<uint8_t>((words.y >> 16U) & 0xFFU);
    dst[7] = static_cast<uint8_t>((words.y >> 24U) & 0xFFU);
}

template <bool kVec>
__device__ __forceinline__ void store_u32(uint8_t* dst, uint32_t word) noexcept {
    if constexpr (kVec) {
        *reinterpret_cast<uint32_t*>(dst) = word;
        return;
    }
    dst[0] = static_cast<uint8_t>(word & 0xFFU);
    dst[1] = static_cast<uint8_t>((word >> 8U) & 0xFFU);
    dst[2] = static_cast<uint8_t>((word >> 16U) & 0xFFU);
    dst[3] = static_cast<uint8_t>((word >> 24U) & 0xFFU);
}

__device__ __forceinline__ size_t mxfp8_scale_offset(uint64_t row, uint64_t kg,
                                                     uint64_t k_tiles) noexcept {
    const uint64_t tile_idx = ((row >> 7U) * k_tiles) + (kg >> 2U);
    const uint64_t in_tile_row = row & 127ULL;
    const uint64_t in_tile_off =
        ((in_tile_row & 31ULL) << 4U) + ((in_tile_row >> 5U) << 2U) + (kg & 3ULL);
    return static_cast<size_t>((tile_idx << 9U) + in_tile_off);
}

template <bool kVec>
__global__ void __launch_bounds__(kBlockThreads)
    act_mxfp8_g32_bf16_kernel(const __nv_bfloat16* x, uint8_t* codes_e4m3_out,
                              uint8_t* scales_ue8m0_out, uint64_t rows, uint64_t k_groups,
                              uint64_t k_tiles, uint32_t quant_blocks, uint32_t pad_blocks) {
    pdl_wait();

    if (blockIdx.x < quant_blocks) {
        const int sub_lane = static_cast<int>(threadIdx.x & 3U);
        const uint64_t total_groups = rows * k_groups;
        const uint64_t start_group =
            (static_cast<uint64_t>(blockIdx.x) * kGroupsPerBlock) + (threadIdx.x >> 2U);
        const uint64_t group_stride = static_cast<uint64_t>(quant_blocks) * kGroupsPerBlock;
        const uint64_t padded_groups =
            ((total_groups + kGroupsPerBlock - 1ULL) / kGroupsPerBlock) * kGroupsPerBlock;

        for (uint64_t g = start_group; g < padded_groups; g += group_stride) {
            const bool active = g < total_groups;
            Float8 v{};
            if (active) {
                const size_t base =
                    (static_cast<size_t>(g) * 32U) + (static_cast<size_t>(sub_lane) * 8U);
                v = load_bf16x8<kVec>(x + base);
            }

            float amax = fmaxf(
                fmaxf(fmaxf(fabsf(v.lo.x), fabsf(v.lo.y)), fmaxf(fabsf(v.lo.z), fabsf(v.lo.w))),
                fmaxf(fmaxf(fabsf(v.hi.x), fabsf(v.hi.y)), fmaxf(fabsf(v.hi.z), fabsf(v.hi.w))));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 2));

            if (active) {
                const uint8_t scale_ue8m0 = compute_mxfp8_scale_ue8m0(amax);
                const uint2 packed = quantize_e4m3x8(v, amax, scale_ue8m0);
                const size_t out_off =
                    (static_cast<size_t>(g) * 32U) + (static_cast<size_t>(sub_lane) * 8U);
                store_u8x8<kVec>(codes_e4m3_out + out_off, packed);

                if (sub_lane == 0) {
                    const uint64_t row = g / k_groups;
                    const uint64_t kg = g - (row * k_groups);
                    const size_t scale_off = mxfp8_scale_offset(row, kg, k_tiles);
                    scales_ue8m0_out[scale_off] = scale_ue8m0;
                    if (kg + 1ULL == k_groups) {
                        const uint32_t tail_cols = static_cast<uint32_t>(3ULL - (kg & 3ULL));
                        for (uint32_t c = 1U; c <= tail_cols; ++c) {
                            scales_ue8m0_out[scale_off + c] = kMxfp8ScaleUnit;
                        }
                    }
                }
            }
        }
    } else {
        const uint64_t pad_block = static_cast<uint64_t>(blockIdx.x - quant_blocks);
        const uint64_t pad_stride = static_cast<uint64_t>(pad_blocks) * kBlockThreads;
        const uint64_t last_row_tile = (rows - 1ULL) >> 7U;
        const uint64_t pad_rows = ((last_row_tile + 1ULL) << 7U) - rows;
        const uint64_t pad_words = pad_rows * k_tiles;

        for (uint64_t idx = (pad_block * kBlockThreads) + threadIdx.x; idx < pad_words;
             idx += pad_stride) {
            const uint64_t k_tile = idx / pad_rows;
            const uint64_t r_off = idx - (k_tile * pad_rows);
            const uint64_t in_tile_row = (rows + r_off) & 127ULL;
            const size_t tile_base =
                static_cast<size_t>(((last_row_tile * k_tiles) + k_tile) << 9U);
            const size_t in_tile_off =
                static_cast<size_t>(((in_tile_row & 31ULL) << 4U) + ((in_tile_row >> 5U) << 2U));
            store_u32<kVec>(scales_ue8m0_out + tile_base + in_tile_off, kMxfp8ScalePadWord);
        }
    }

    pdl_launch_dependents();
}

} // namespace

warp_status_t act_mxfp8_g32_bf16(const __nv_bfloat16* x, uint8_t* codes_e4m3_out,
                                 uint8_t* scales_ue8m0_out, int64_t rows, int64_t k_dim,
                                 cudaStream_t stream) noexcept {
    constexpr int64_t kMaxDim = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    if (x == nullptr || codes_e4m3_out == nullptr || scales_ue8m0_out == nullptr || rows <= 0LL ||
        k_dim <= 0LL || (k_dim % kQuantGroupSize) != 0LL || rows > kMaxDim || k_dim > kMaxDim) {
        return WARP_ERR_INVALID_ARG;
    }

    const uint64_t u_rows = static_cast<uint64_t>(rows);
    const uint64_t k_groups = static_cast<uint64_t>(k_dim) / static_cast<uint64_t>(kQuantGroupSize);
    const uint64_t k_tiles = (k_groups + kMxfp8ScaleTileCols - 1ULL) / kMxfp8ScaleTileCols;
    const uint64_t total_groups = u_rows * k_groups;
    const uint64_t padded_rows =
        ((u_rows + kMxfp8ScaleTileRows - 1ULL) / kMxfp8ScaleTileRows) * kMxfp8ScaleTileRows;
    const uint64_t pad_words = (padded_rows - u_rows) * k_tiles;

    const auto quant_blocks = static_cast<uint32_t>(std::min<uint64_t>(
        kMaxGridBlocks, (total_groups + kGroupsPerBlock - 1ULL) / kGroupsPerBlock));
    const auto pad_blocks =
        (pad_words == 0ULL)
            ? 0U
            : static_cast<uint32_t>(std::min<uint64_t>(
                  kMaxGridBlocks, (pad_words + static_cast<uint64_t>(kBlockThreads) - 1ULL) /
                                      static_cast<uint64_t>(kBlockThreads)));

    const dim3 grid(quant_blocks + pad_blocks);
    const dim3 block(kBlockThreads);

    if (is_aligned_16(x) && is_aligned_8(codes_e4m3_out) && is_aligned_4(scales_ue8m0_out)) {
        return launch_pdl(act_mxfp8_g32_bf16_kernel<true>, grid, block, 0U, stream, x,
                          codes_e4m3_out, scales_ue8m0_out, u_rows, k_groups, k_tiles, quant_blocks,
                          pad_blocks);
    }
    return launch_pdl(act_mxfp8_g32_bf16_kernel<false>, grid, block, 0U, stream, x, codes_e4m3_out,
                      scales_ue8m0_out, u_rows, k_groups, k_tiles, quant_blocks, pad_blocks);
}

} // namespace warp::kernels
