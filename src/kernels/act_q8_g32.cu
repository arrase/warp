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
inline constexpr int64_t kGroupsPerBlock = 64LL; // 4 threads per G32 group
inline constexpr int64_t kMaxGridBlocks = 65535LL;

struct Float8 {
    float4 lo;
    float4 hi;
};

[[nodiscard]] bool is_aligned_16(const void* ptr) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & 15U) == 0U;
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

__device__ __forceinline__ int32_t quantize_q8_elem(float v, float d) noexcept {
    if (d == 0.0F) {
        return 0;
    }
    const int32_t q = __float2int_rn(__fdiv_rn(v, d));
    return max(-127, min(127, q));
}

__device__ __forceinline__ uint32_t pack_i8x4(int32_t a, int32_t b, int32_t c, int32_t d) noexcept {
    return (static_cast<uint32_t>(a) & 0xFFU) | ((static_cast<uint32_t>(b) & 0xFFU) << 8U) |
           ((static_cast<uint32_t>(c) & 0xFFU) << 16U) |
           ((static_cast<uint32_t>(d) & 0xFFU) << 24U);
}

template <bool kVec>
__device__ __forceinline__ void store_i8x4(int8_t* dst, uint32_t word) noexcept {
    if constexpr (kVec) {
        *reinterpret_cast<uint32_t*>(dst) = word;
        return;
    }
    dst[0] = static_cast<int8_t>(word & 0xFFU);
    dst[1] = static_cast<int8_t>((word >> 8U) & 0xFFU);
    dst[2] = static_cast<int8_t>((word >> 16U) & 0xFFU);
    dst[3] = static_cast<int8_t>((word >> 24U) & 0xFFU);
}

template <bool kVec>
__global__ void __launch_bounds__(kBlockThreads)
    act_q8_g32_bf16_kernel(const __nv_bfloat16* x, int8_t* codes_out, float* scales_out,
                           int32_t* q_sums_out, int64_t total_groups) {
    pdl_wait();

    const int sub_lane = static_cast<int>(threadIdx.x & 3U);
    const int64_t start_group = (static_cast<int64_t>(blockIdx.x) * kGroupsPerBlock) +
                                static_cast<int64_t>(threadIdx.x >> 2U);
    const int64_t group_stride = static_cast<int64_t>(gridDim.x) * kGroupsPerBlock;
    const int64_t padded_groups =
        ((total_groups + kGroupsPerBlock - 1LL) / kGroupsPerBlock) * kGroupsPerBlock;

    for (int64_t g = start_group; g < padded_groups; g += group_stride) {
        const bool active = g < total_groups;
        Float8 v{};
        if (active) {
            const size_t base =
                (static_cast<size_t>(g) * 32U) + (static_cast<size_t>(sub_lane) * 8U);
            v = load_bf16x8<kVec>(x + base);
        }

        float amax =
            fmaxf(fmaxf(fmaxf(fabsf(v.lo.x), fabsf(v.lo.y)), fmaxf(fabsf(v.lo.z), fabsf(v.lo.w))),
                  fmaxf(fmaxf(fabsf(v.hi.x), fabsf(v.hi.y)), fmaxf(fabsf(v.hi.z), fabsf(v.hi.w))));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 2));

        const float d = __fdiv_rn(amax, 127.0F);
        const int32_t q0 = quantize_q8_elem(v.lo.x, d);
        const int32_t q1 = quantize_q8_elem(v.lo.y, d);
        const int32_t q2 = quantize_q8_elem(v.lo.z, d);
        const int32_t q3 = quantize_q8_elem(v.lo.w, d);
        const int32_t q4 = quantize_q8_elem(v.hi.x, d);
        const int32_t q5 = quantize_q8_elem(v.hi.y, d);
        const int32_t q6 = quantize_q8_elem(v.hi.z, d);
        const int32_t q7 = quantize_q8_elem(v.hi.w, d);

        if (active) {
            const uint32_t even_word = pack_i8x4(q0, q2, q4, q6);
            const uint32_t odd_word = pack_i8x4(q1, q3, q5, q7);
            int8_t* group_codes = codes_out + (static_cast<size_t>(g) * 32U);
            const size_t lane_off = static_cast<size_t>(sub_lane) * 4U;
            store_i8x4<kVec>(group_codes + lane_off, even_word);
            store_i8x4<kVec>(group_codes + 16U + lane_off, odd_word);
            if (sub_lane == 0) {
                scales_out[g] = d;
            }
        }

        if (q_sums_out != nullptr) {
            int32_t q_sum = q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7;
            q_sum += __shfl_xor_sync(0xFFFFFFFFU, q_sum, 1);
            q_sum += __shfl_xor_sync(0xFFFFFFFFU, q_sum, 2);
            if (active && sub_lane == 0) {
                q_sums_out[g] = q_sum;
            }
        }
    }

    pdl_launch_dependents();
}

} // namespace

warp_status_t act_q8_g32_bf16(const __nv_bfloat16* x, int8_t* codes_out, float* scales_out,
                              int32_t* q_sums_out, int64_t rows, int64_t k_dim,
                              cudaStream_t stream) noexcept {
    constexpr int64_t kMaxDim = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    if (x == nullptr || codes_out == nullptr || scales_out == nullptr || rows <= 0LL ||
        k_dim <= 0LL || (k_dim % kQuantGroupSize) != 0LL || rows > kMaxDim || k_dim > kMaxDim) {
        return WARP_ERR_INVALID_ARG;
    }

    const int64_t k_groups = k_dim / kQuantGroupSize;
    const int64_t total_groups = rows * k_groups;
    const int64_t blocks =
        std::min<int64_t>(kMaxGridBlocks, (total_groups + kGroupsPerBlock - 1LL) / kGroupsPerBlock);
    const dim3 grid(static_cast<uint32_t>(blocks));
    const dim3 block(kBlockThreads);

    if (is_aligned_16(x) && is_aligned_4(codes_out)) {
        return launch_pdl(act_q8_g32_bf16_kernel<true>, grid, block, 0U, stream, x, codes_out,
                          scales_out, q_sums_out, total_groups);
    }
    return launch_pdl(act_q8_g32_bf16_kernel<false>, grid, block, 0U, stream, x, codes_out,
                      scales_out, q_sums_out, total_groups);
}

} // namespace warp::kernels
