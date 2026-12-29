#pragma once

#include "warp/hc/hc_types.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace warp::hc::detail {

inline constexpr int kBlockThreads = 256;
inline constexpr int kWarpSize = 32;
inline constexpr int kSmallMBlockThreads = 128;
inline constexpr int kSmallMWarps = kSmallMBlockThreads / kWarpSize;
inline constexpr int kMixUpChunkR = 512;
inline constexpr int64_t kMaxGridBlocks = 65535LL;
inline constexpr uint32_t kMaxCachedHidden = 2048U;

[[nodiscard]] inline bool is_aligned(const void* ptr, size_t align) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & (align - 1U)) == 0U;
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

__device__ __forceinline__ float2 e4m3x2_to_f32x2(uint16_t packed) noexcept {
    float f0 = 0.0F;
    float f1 = 0.0F;
    asm("{ .reg .b32 h2;\n"
        "  .reg .b16 h0, h1;\n"
        "  cvt.rn.f16x2.e4m3x2 h2, %2;\n"
        "  mov.b32 {h0, h1}, h2;\n"
        "  cvt.f32.f16 %0, h0;\n"
        "  cvt.f32.f16 %1, h1; }\n"
        : "=f"(f0), "=f"(f1)
        : "h"(packed));
    return make_float2(f0, f1);
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t byte) noexcept {
    return e4m3x2_to_f32x2(static_cast<uint16_t>(byte)).x;
}

__device__ __forceinline__ float sigmoid_f32(float x) noexcept {
    if (x >= 0.0F) {
        return 1.0F / (1.0F + expf(-x));
    }
    const float e = expf(x);
    return e / (1.0F + e);
}

__device__ __forceinline__ float silu_f32(float x) noexcept {
    return x * sigmoid_f32(x);
}

__device__ __forceinline__ float warp_sum(float v) noexcept {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFU, v, offset);
    }
    return v;
}

template <int kThreads> __device__ __forceinline__ float block_sum(float v) noexcept {
    constexpr int kWarps = kThreads / kWarpSize;
    __shared__ float warp_sums[kWarps];

    v = warp_sum(v);
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int warp = static_cast<int>(threadIdx.x >> 5U);
    if (lane == 0) {
        warp_sums[warp] = v;
    }
    __syncthreads();

    if (threadIdx.x == 0U) {
        float total = 0.0F;
#pragma unroll
        for (int i = 0; i < kWarps; ++i) {
            total += warp_sums[i];
        }
        warp_sums[0] = total;
    }
    __syncthreads();
    const float result = warp_sums[0];
    __syncthreads();
    return result;
}

__device__ __forceinline__ float sum_sq_f4(float4 v) noexcept {
    return fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
}

__device__ __forceinline__ void unpack_bf16_u4(uint4 raw, float4& lo, float4& hi) noexcept {
    const float2 p0 = bf16x2_bits_to_f32x2(raw.x);
    const float2 p1 = bf16x2_bits_to_f32x2(raw.y);
    const float2 p2 = bf16x2_bits_to_f32x2(raw.z);
    const float2 p3 = bf16x2_bits_to_f32x2(raw.w);
    lo = make_float4(p0.x, p0.y, p1.x, p1.y);
    hi = make_float4(p2.x, p2.y, p3.x, p3.y);
}

__device__ __forceinline__ uint4 pack_f4x2_to_bf16_u4(float4 lo, float4 hi) noexcept {
    return make_uint4(f32x2_to_bf16x2_bits(lo.x, lo.y), f32x2_to_bf16x2_bits(lo.z, lo.w),
                      f32x2_to_bf16x2_bits(hi.x, hi.y), f32x2_to_bf16x2_bits(hi.z, hi.w));
}

__device__ __forceinline__ void unpack_e4m3_u2(uint2 raw, float4& lo, float4& hi) noexcept {
    const float2 p0 = e4m3x2_to_f32x2(static_cast<uint16_t>(raw.x));
    const float2 p1 = e4m3x2_to_f32x2(static_cast<uint16_t>(raw.x >> 16U));
    const float2 p2 = e4m3x2_to_f32x2(static_cast<uint16_t>(raw.y));
    const float2 p3 = e4m3x2_to_f32x2(static_cast<uint16_t>(raw.y >> 16U));
    lo = make_float4(p0.x, p0.y, p1.x, p1.y);
    hi = make_float4(p2.x, p2.y, p3.x, p3.y);
}

__device__ __forceinline__ float dot8_f4(float4 a_lo, float4 a_hi, float4 b_lo,
                                         float4 b_hi) noexcept {
    return fmaf(
        a_lo.x, b_lo.x,
        fmaf(a_lo.y, b_lo.y,
             fmaf(a_lo.z, b_lo.z,
                  fmaf(a_lo.w, b_lo.w,
                       fmaf(a_hi.x, b_hi.x,
                            fmaf(a_hi.y, b_hi.y, fmaf(a_hi.z, b_hi.z, a_hi.w * b_hi.w)))))));
}

__device__ __forceinline__ uint64_t compute_tap_row(uint64_t token_idx, uint32_t tap_write_pos,
                                                    uint32_t tap_lane_capacity) noexcept {
    const uint64_t abs_pos = static_cast<uint64_t>(tap_write_pos) + token_idx;
    return (tap_lane_capacity > 0U) ? (abs_pos % static_cast<uint64_t>(tap_lane_capacity))
                                    : abs_pos;
}

} // namespace warp::hc::detail
