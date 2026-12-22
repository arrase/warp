#include "warp/kernels/quantize.hpp"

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
inline constexpr uint64_t kMaxAmaxBlocks = 256ULL;
inline constexpr uint64_t kMaxGridBlocks = 65535ULL;
inline constexpr float kFp8E4M3Max = 448.0F;

static_assert(kMaxAmaxBlocks * sizeof(float) == kActAmaxScratchBytes);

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

__device__ __forceinline__ Float8 load_bf16x8_vec(const __nv_bfloat16* ptr) noexcept {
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

template <bool kVec>
__global__ void __launch_bounds__(kBlockThreads)
    act_fp8_amax_kernel(const __nv_bfloat16* x, float* scratch_f32, uint64_t n_items) {
    pdl_wait();

    float local_max = 0.0F;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(kBlockThreads);
    for (uint64_t idx = (static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(kBlockThreads)) +
                        static_cast<uint64_t>(threadIdx.x);
         idx < n_items; idx += stride) {
        if constexpr (kVec) {
            const Float8 v = load_bf16x8_vec(x + (static_cast<size_t>(idx) * 8U));
            local_max = fmaxf(local_max, max_abs_float8(v));
        } else {
            local_max = fmaxf(local_max, fabsf(__bfloat162float(x[idx])));
        }
    }

    const float cta_max = block_max(local_max);
    if (threadIdx.x == 0U) {
        scratch_f32[blockIdx.x] = cta_max;
    }

    pdl_launch_dependents();
}

template <bool kVec, bool kDynamic>
__global__ void __launch_bounds__(kBlockThreads)
    act_fp8_quant_kernel(const __nv_bfloat16* x, const float* scratch_f32, uint8_t* codes_e4m3_out,
                         float* scale_out, uint64_t n_items, uint32_t amax_blocks,
                         float fixed_scale) {
    pdl_wait();

    float s_a = fixed_scale;
    if constexpr (kDynamic) {
        const float partial = (threadIdx.x < amax_blocks) ? scratch_f32[threadIdx.x] : 0.0F;
        const float amax = block_max(partial);
        s_a = (amax == 0.0F) ? 1.0F : __fdiv_rn(amax, kFp8E4M3Max);
    }

    if (blockIdx.x == 0U && threadIdx.x == 0U) {
        *scale_out = s_a;
    }

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(kBlockThreads);
    for (uint64_t idx = (static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(kBlockThreads)) +
                        static_cast<uint64_t>(threadIdx.x);
         idx < n_items; idx += stride) {
        if constexpr (kVec) {
            const size_t base = static_cast<size_t>(idx) * 8U;
            const Float8 v = load_bf16x8_vec(x + base);
            const uint16_t p0 = f32x2_to_e4m3x2(__fdiv_rn(v.lo.x, s_a), __fdiv_rn(v.lo.y, s_a));
            const uint16_t p1 = f32x2_to_e4m3x2(__fdiv_rn(v.lo.z, s_a), __fdiv_rn(v.lo.w, s_a));
            const uint16_t p2 = f32x2_to_e4m3x2(__fdiv_rn(v.hi.x, s_a), __fdiv_rn(v.hi.y, s_a));
            const uint16_t p3 = f32x2_to_e4m3x2(__fdiv_rn(v.hi.z, s_a), __fdiv_rn(v.hi.w, s_a));
            *reinterpret_cast<uint2*>(codes_e4m3_out + base) =
                make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16U),
                           static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16U));
        } else {
            const float q = __fdiv_rn(__bfloat162float(x[idx]), s_a);
            codes_e4m3_out[idx] = static_cast<uint8_t>(f32x2_to_e4m3x2(q, 0.0F) & 0xFFU);
        }
    }

    pdl_launch_dependents();
}

} // namespace

warp_status_t act_fp8_bf16(const __nv_bfloat16* x, uint8_t* codes_e4m3_out, float* scale_out,
                           int64_t rows, int64_t k_dim, void* scratch, size_t scratch_bytes,
                           cudaStream_t stream, float fixed_scale) noexcept {
    constexpr int64_t kMaxDim = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    if (x == nullptr || codes_e4m3_out == nullptr || scale_out == nullptr || rows <= 0LL ||
        k_dim <= 0LL || rows > kMaxDim || k_dim > kMaxDim || !is_aligned_4(scale_out) ||
        !std::isfinite(fixed_scale) || fixed_scale < 0.0F) {
        return WARP_ERR_INVALID_ARG;
    }

    const bool dynamic = (fixed_scale == 0.0F);
    if (dynamic &&
        (scratch == nullptr || scratch_bytes < kActAmaxScratchBytes || !is_aligned_4(scratch))) {
        return WARP_ERR_INVALID_ARG;
    }

    const uint64_t total_elems = static_cast<uint64_t>(rows) * static_cast<uint64_t>(k_dim);
    const bool vec_ok =
        ((total_elems & 7ULL) == 0ULL) && is_aligned_16(x) && is_aligned_8(codes_e4m3_out);
    const uint64_t n_items = vec_ok ? (total_elems >> 3U) : total_elems;
    const uint64_t total_ctas = (n_items + static_cast<uint64_t>(kBlockThreads) - 1ULL) /
                                static_cast<uint64_t>(kBlockThreads);
    const auto amax_blocks = static_cast<uint32_t>(std::min<uint64_t>(kMaxAmaxBlocks, total_ctas));
    const auto quant_blocks = static_cast<uint32_t>(std::min<uint64_t>(kMaxGridBlocks, total_ctas));
    const dim3 block(kBlockThreads);

    auto* scratch_f32 = static_cast<float*>(scratch);
    if (dynamic) {
        const warp_status_t amax_st =
            vec_ok ? launch_pdl(act_fp8_amax_kernel<true>, dim3(amax_blocks), block, 0U, stream, x,
                                scratch_f32, n_items)
                   : launch_pdl(act_fp8_amax_kernel<false>, dim3(amax_blocks), block, 0U, stream, x,
                                scratch_f32, n_items);
        if (amax_st != WARP_OK) {
            return amax_st;
        }
        return vec_ok ? launch_pdl(act_fp8_quant_kernel<true, true>, dim3(quant_blocks), block, 0U,
                                   stream, x, scratch_f32, codes_e4m3_out, scale_out, n_items,
                                   amax_blocks, 0.0F)
                      : launch_pdl(act_fp8_quant_kernel<false, true>, dim3(quant_blocks), block, 0U,
                                   stream, x, scratch_f32, codes_e4m3_out, scale_out, n_items,
                                   amax_blocks, 0.0F);
    }

    return vec_ok
               ? launch_pdl(act_fp8_quant_kernel<true, false>, dim3(quant_blocks), block, 0U,
                            stream, x, nullptr, codes_e4m3_out, scale_out, n_items, 0U, fixed_scale)
               : launch_pdl(act_fp8_quant_kernel<false, false>, dim3(quant_blocks), block, 0U,
                            stream, x, nullptr, codes_e4m3_out, scale_out, n_items, 0U,
                            fixed_scale);
}

} // namespace warp::kernels
