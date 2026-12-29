#pragma once

#include "warp/kernels/pdl.cuh"
#include "warp/ple/ple.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace warp::ple::detail {

inline constexpr int kPleWarpSize = 32;
inline constexpr int kPleDequantThreads = 256;
inline constexpr int kPleNormThreads = 256;
inline constexpr int kPleConvThreads = 256;
inline constexpr int kPleCachedMaxHidden = 2048;
inline constexpr float kPleSignedSqrtEps = 1.0e-6F;

[[nodiscard]] inline bool is_aligned_bytes(const void* ptr, size_t align) noexcept {
    return ptr != nullptr && (reinterpret_cast<uintptr_t>(ptr) & (align - 1U)) == 0U;
}

[[nodiscard]] inline warp_status_t cuda_err_to_status(cudaError_t err) noexcept {
    if (err == cudaSuccess) {
        return WARP_OK;
    }
    if (err == cudaErrorMemoryAllocation) {
        return WARP_ERR_OUT_OF_MEMORY;
    }
    return (err == cudaErrorInvalidValue) ? WARP_ERR_INVALID_ARG : WARP_ERR_CUDA;
}

__device__ __forceinline__ float2 bf16x2_bits_to_f32x2(uint32_t bits) noexcept {
    __nv_bfloat162 pair;
    memcpy(&pair, &bits, sizeof(pair));
    return __bfloat1622float2(pair);
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_bits(float a, float b) noexcept {
    const __nv_bfloat162 pair = __floats2bfloat162_rn(a, b);
    uint32_t bits = 0U;
    memcpy(&bits, &pair, sizeof(bits));
    return bits;
}

__device__ __forceinline__ float sum_sq_f4(float4 v) noexcept {
    return fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
}

__device__ __forceinline__ float dot_f4(float4 a, float4 b) noexcept {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

__device__ __forceinline__ void unpack_bf16_u4_to_f4x2(uint4 v, float4& lo, float4& hi) noexcept {
    const float2 p0 = bf16x2_bits_to_f32x2(v.x);
    const float2 p1 = bf16x2_bits_to_f32x2(v.y);
    const float2 p2 = bf16x2_bits_to_f32x2(v.z);
    const float2 p3 = bf16x2_bits_to_f32x2(v.w);
    lo = make_float4(p0.x, p0.y, p1.x, p1.y);
    hi = make_float4(p2.x, p2.y, p3.x, p3.y);
}

__device__ __forceinline__ uint4 pack_f4x2_to_bf16_u4(float4 lo, float4 hi) noexcept {
    return make_uint4(f32x2_to_bf16x2_bits(lo.x, lo.y), f32x2_to_bf16x2_bits(lo.z, lo.w),
                      f32x2_to_bf16x2_bits(hi.x, hi.y), f32x2_to_bf16x2_bits(hi.z, hi.w));
}

__device__ __forceinline__ float warp_sum_f32(float v) noexcept {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFU, v, offset);
    }
    return v;
}

template <int kThreads> __device__ __forceinline__ float block_sum_f32(float v) noexcept {
    constexpr int kWarps = kThreads / kPleWarpSize;
    __shared__ float sm_warp[kWarps];

    v = warp_sum_f32(v);
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int warp = static_cast<int>(threadIdx.x >> 5U);
    if (lane == 0) {
        sm_warp[warp] = v;
    }
    __syncthreads();

    if (threadIdx.x == 0U) {
        float total = 0.0F;
#pragma unroll
        for (int i = 0; i < kWarps; ++i) {
            total += sm_warp[i];
        }
        sm_warp[0] = total;
    }
    __syncthreads();
    const float result = sm_warp[0];
    __syncthreads();
    return result;
}

template <int kThreads>
__device__ __forceinline__ void block_sum_pair_f32(float v0, float v1, float& out0,
                                                   float& out1) noexcept {
    constexpr int kWarps = kThreads / kPleWarpSize;
    __shared__ float sm_warp0[kWarps];
    __shared__ float sm_warp1[kWarps];

    v0 = warp_sum_f32(v0);
    v1 = warp_sum_f32(v1);
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int warp = static_cast<int>(threadIdx.x >> 5U);
    if (lane == 0) {
        sm_warp0[warp] = v0;
        sm_warp1[warp] = v1;
    }
    __syncthreads();

    if (threadIdx.x == 0U) {
        float t0 = 0.0F;
        float t1 = 0.0F;
#pragma unroll
        for (int i = 0; i < kWarps; ++i) {
            t0 += sm_warp0[i];
            t1 += sm_warp1[i];
        }
        sm_warp0[0] = t0;
        sm_warp1[0] = t1;
    }
    __syncthreads();
    out0 = sm_warp0[0];
    out1 = sm_warp1[0];
    __syncthreads();
}

__device__ __forceinline__ float signed_sqrt_gate_sigmoid_f32(float dot_sum,
                                                              int32_t hidden_size) noexcept {
    const float s = dot_sum / sqrtf(static_cast<float>(hidden_size));
    const float sign_s = (s > 0.0F) ? 1.0F : ((s < 0.0F) ? -1.0F : 0.0F);
    const float g = sqrtf(fmaxf(fabsf(s), kPleSignedSqrtEps)) * sign_s;
    return 1.0F / (1.0F + expf(-g));
}

__device__ __forceinline__ float silu_f32(float x) noexcept {
    return x / (1.0F + expf(-x));
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* ptr) noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t val = 0U;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
#else
    return *reinterpret_cast<const volatile uint32_t*>(ptr);
#endif
}

[[nodiscard]] warp_status_t ple_dequant_prepare() noexcept;
[[nodiscard]] warp_status_t ple_sync_prepare() noexcept;

} // namespace warp::ple::detail
