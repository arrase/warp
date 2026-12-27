#include "warp/kernels/elementwise.hpp"

#include "warp/kernels/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace warp::kernels {
namespace {

inline constexpr int kBlockThreads = 256;
inline constexpr int kWarpSize = 32;
inline constexpr int kCachedMaxHidden = 4096;
inline constexpr int kMaxCachedChunks = 2; // 2 * 8 elements * 256 threads = 4096
inline constexpr int64_t kMaxGridRows = static_cast<int64_t>(std::numeric_limits<int32_t>::max());

[[nodiscard]] bool is_aligned(const void* ptr, size_t align) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & (align - 1U)) == 0U;
}

[[nodiscard]] bool is_aligned_16(const void* ptr) noexcept {
    return is_aligned(ptr, 16U);
}

[[nodiscard]] bool is_valid_elem_dtype(WarpElemDType dtype) noexcept {
    return dtype == WarpElemDType::BF16 || dtype == WarpElemDType::F32 ||
           dtype == WarpElemDType::F16;
}

[[nodiscard]] size_t elem_align_bytes(WarpElemDType dtype) noexcept {
    if (dtype == WarpElemDType::F32) {
        return alignof(float);
    }
    if (dtype == WarpElemDType::F16) {
        return alignof(__half);
    }
    return alignof(__nv_bfloat16);
}

__device__ __forceinline__ float2 bf16x2_bits_to_f32x2(uint32_t bits) noexcept {
    __nv_bfloat162 pair;
    memcpy(&pair, &bits, sizeof(pair));
    return __bfloat1622float2(pair);
}

__device__ __forceinline__ float2 f16x2_bits_to_f32x2(uint32_t bits) noexcept {
    __half2 pair;
    memcpy(&pair, &bits, sizeof(pair));
    return __half22float2(pair);
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_bits(float a, float b) noexcept {
    const __nv_bfloat162 pair = __floats2bfloat162_rn(a, b);
    uint32_t bits = 0U;
    memcpy(&bits, &pair, sizeof(bits));
    return bits;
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

template <int kThreads> __device__ __forceinline__ float2 block_sum2(float v1, float v2) noexcept {
    constexpr int kWarps = kThreads / kWarpSize;
    __shared__ float warp_sums_1[kWarps];
    __shared__ float warp_sums_2[kWarps];

    v1 = warp_sum(v1);
    v2 = warp_sum(v2);
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int warp = static_cast<int>(threadIdx.x >> 5U);
    if (lane == 0) {
        warp_sums_1[warp] = v1;
        warp_sums_2[warp] = v2;
    }
    __syncthreads();

    if (threadIdx.x == 0U) {
        float t1 = 0.0F;
        float t2 = 0.0F;
#pragma unroll
        for (int i = 0; i < kWarps; ++i) {
            t1 += warp_sums_1[i];
            t2 += warp_sums_2[i];
        }
        warp_sums_1[0] = t1;
        warp_sums_2[0] = t2;
    }
    __syncthreads();
    const float2 result = make_float2(warp_sums_1[0], warp_sums_2[0]);
    __syncthreads();
    return result;
}

__device__ __forceinline__ float sum_sq_f4(float4 v) noexcept {
    return fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
}

__device__ __forceinline__ float sum_sq_bf16_u4(uint4 v) noexcept {
    const float2 p0 = bf16x2_bits_to_f32x2(v.x);
    const float2 p1 = bf16x2_bits_to_f32x2(v.y);
    const float2 p2 = bf16x2_bits_to_f32x2(v.z);
    const float2 p3 = bf16x2_bits_to_f32x2(v.w);
    return fmaf(
        p0.x, p0.x,
        fmaf(p0.y, p0.y,
             fmaf(p1.x, p1.x,
                  fmaf(p1.y, p1.y,
                       fmaf(p2.x, p2.x, fmaf(p2.y, p2.y, fmaf(p3.x, p3.x, p3.y * p3.y)))))));
}

__device__ __forceinline__ float safe_inv_rms(float total_ss, int hidden_dim, float eps) noexcept {
    const float mean_sq = (total_ss / static_cast<float>(hidden_dim)) + eps;
    return (mean_sq > 0.0F && isfinite(mean_sq)) ? (1.0F / sqrtf(mean_sq)) : 0.0F;
}

__device__ __forceinline__ float apply_weight_offset(float w, float weight_offset) noexcept {
    return (weight_offset == 0.0F) ? w : (w + weight_offset);
}

__device__ __forceinline__ float load_elem_f32(const void* ptr, WarpElemDType dtype,
                                               int64_t idx) noexcept {
    if (dtype == WarpElemDType::BF16) {
        return __bfloat162float(static_cast<const __nv_bfloat16*>(ptr)[idx]);
    }
    if (dtype == WarpElemDType::F32) {
        return static_cast<const float*>(ptr)[idx];
    }
    return __half2float(static_cast<const __half*>(ptr)[idx]);
}

__device__ __forceinline__ void load_elem_vec8(const void* ptr, WarpElemDType dtype,
                                               int64_t vec_idx, float4& lo, float4& hi) noexcept {
    if (dtype == WarpElemDType::BF16) {
        const uint4 v = reinterpret_cast<const uint4*>(ptr)[vec_idx];
        const float2 p0 = bf16x2_bits_to_f32x2(v.x);
        const float2 p1 = bf16x2_bits_to_f32x2(v.y);
        const float2 p2 = bf16x2_bits_to_f32x2(v.z);
        const float2 p3 = bf16x2_bits_to_f32x2(v.w);
        lo = make_float4(p0.x, p0.y, p1.x, p1.y);
        hi = make_float4(p2.x, p2.y, p3.x, p3.y);
    } else if (dtype == WarpElemDType::F32) {
        const auto* f4 = reinterpret_cast<const float4*>(ptr);
        lo = f4[vec_idx * 2LL];
        hi = f4[(vec_idx * 2LL) + 1LL];
    } else {
        const uint4 v = reinterpret_cast<const uint4*>(ptr)[vec_idx];
        const float2 p0 = f16x2_bits_to_f32x2(v.x);
        const float2 p1 = f16x2_bits_to_f32x2(v.y);
        const float2 p2 = f16x2_bits_to_f32x2(v.z);
        const float2 p3 = f16x2_bits_to_f32x2(v.w);
        lo = make_float4(p0.x, p0.y, p1.x, p1.y);
        hi = make_float4(p2.x, p2.y, p3.x, p3.y);
    }
}

__device__ __forceinline__ uint4 scale_and_pack_f4x2(float4 lo, float4 hi, float scale,
                                                     const void* w_ptr, WarpElemDType w_dtype,
                                                     int64_t vec_idx,
                                                     float weight_offset) noexcept {
    float4 w_lo{};
    float4 w_hi{};
    load_elem_vec8(w_ptr, w_dtype, vec_idx, w_lo, w_hi);

    const float a0 = (lo.x * scale) * apply_weight_offset(w_lo.x, weight_offset);
    const float a1 = (lo.y * scale) * apply_weight_offset(w_lo.y, weight_offset);
    const float a2 = (lo.z * scale) * apply_weight_offset(w_lo.z, weight_offset);
    const float a3 = (lo.w * scale) * apply_weight_offset(w_lo.w, weight_offset);
    const float a4 = (hi.x * scale) * apply_weight_offset(w_hi.x, weight_offset);
    const float a5 = (hi.y * scale) * apply_weight_offset(w_hi.y, weight_offset);
    const float a6 = (hi.z * scale) * apply_weight_offset(w_hi.z, weight_offset);
    const float a7 = (hi.w * scale) * apply_weight_offset(w_hi.w, weight_offset);
    return make_uint4(f32x2_to_bf16x2_bits(a0, a1), f32x2_to_bf16x2_bits(a2, a3),
                      f32x2_to_bf16x2_bits(a4, a5), f32x2_to_bf16x2_bits(a6, a7));
}

__device__ __forceinline__ void compute_branch_sum_vec8(uint4 h1_v, uint4 h2_v, float inv_rms_1,
                                                        float inv_rms_2, const void* w1_ptr,
                                                        WarpElemDType w1_dtype, const void* w2_ptr,
                                                        WarpElemDType w2_dtype, int64_t vec_idx,
                                                        float4& s_lo, float4& s_hi) noexcept {
    const float2 a0 = bf16x2_bits_to_f32x2(h1_v.x);
    const float2 a1 = bf16x2_bits_to_f32x2(h1_v.y);
    const float2 a2 = bf16x2_bits_to_f32x2(h1_v.z);
    const float2 a3 = bf16x2_bits_to_f32x2(h1_v.w);

    const float2 b0 = bf16x2_bits_to_f32x2(h2_v.x);
    const float2 b1 = bf16x2_bits_to_f32x2(h2_v.y);
    const float2 b2 = bf16x2_bits_to_f32x2(h2_v.z);
    const float2 b3 = bf16x2_bits_to_f32x2(h2_v.w);

    float4 w1_lo{};
    float4 w1_hi{};
    float4 w2_lo{};
    float4 w2_hi{};
    load_elem_vec8(w1_ptr, w1_dtype, vec_idx, w1_lo, w1_hi);
    load_elem_vec8(w2_ptr, w2_dtype, vec_idx, w2_lo, w2_hi);

    s_lo = make_float4(((a0.x * inv_rms_1) * w1_lo.x) + ((b0.x * inv_rms_2) * w2_lo.x),
                       ((a0.y * inv_rms_1) * w1_lo.y) + ((b0.y * inv_rms_2) * w2_lo.y),
                       ((a1.x * inv_rms_1) * w1_lo.z) + ((b1.x * inv_rms_2) * w2_lo.z),
                       ((a1.y * inv_rms_1) * w1_lo.w) + ((b1.y * inv_rms_2) * w2_lo.w));
    s_hi = make_float4(((a2.x * inv_rms_1) * w1_hi.x) + ((b2.x * inv_rms_2) * w2_hi.x),
                       ((a2.y * inv_rms_1) * w1_hi.y) + ((b2.y * inv_rms_2) * w2_hi.y),
                       ((a3.x * inv_rms_1) * w1_hi.z) + ((b3.x * inv_rms_2) * w2_hi.z),
                       ((a3.y * inv_rms_1) * w1_hi.w) + ((b3.y * inv_rms_2) * w2_hi.w));
}

__device__ __forceinline__ void
apply_post_residual_scale_vec8(float4& x_lo, float4& x_hi, float4 s_lo, float4 s_hi,
                               float inv_rms_post, const void* w_post_ptr,
                               WarpElemDType w_post_dtype, int64_t vec_idx, float sc) noexcept {
    float4 wp_lo{};
    float4 wp_hi{};
    load_elem_vec8(w_post_ptr, w_post_dtype, vec_idx, wp_lo, wp_hi);

    x_lo.x = (x_lo.x + ((s_lo.x * inv_rms_post) * wp_lo.x)) * sc;
    x_lo.y = (x_lo.y + ((s_lo.y * inv_rms_post) * wp_lo.y)) * sc;
    x_lo.z = (x_lo.z + ((s_lo.z * inv_rms_post) * wp_lo.z)) * sc;
    x_lo.w = (x_lo.w + ((s_lo.w * inv_rms_post) * wp_lo.w)) * sc;

    x_hi.x = (x_hi.x + ((s_hi.x * inv_rms_post) * wp_hi.x)) * sc;
    x_hi.y = (x_hi.y + ((s_hi.y * inv_rms_post) * wp_hi.y)) * sc;
    x_hi.z = (x_hi.z + ((s_hi.z * inv_rms_post) * wp_hi.z)) * sc;
    x_hi.w = (x_hi.w + ((s_hi.w * inv_rms_post) * wp_hi.w)) * sc;
}

// =========================================================================
// 1. Fused Parallel-FFN Entry: 1 FP32 Residual Read -> 3 BF16 Outputs
// =========================================================================

__global__ void __launch_bounds__(kBlockThreads)
    parallel_ffn_inputs_f32_cached_kernel(ParallelFfnInputsF32Params p) {
    pdl_wait();
    pdl_launch_dependents();

    const auto row = static_cast<size_t>(blockIdx.x);
    const size_t row_off = row * static_cast<size_t>(p.hidden_dim);
    const int n_vecs = p.hidden_dim / 8;
    const auto* x_f4 = reinterpret_cast<const float4*>(p.x_residual_f32 + row_off);
    auto* out1_u4 = reinterpret_cast<uint4*>(p.out_pre_ffw_1 + row_off);
    auto* out2_u4 = reinterpret_cast<uint4*>(p.out_pre_ffw_2 + row_off);
    auto* out_r_u4 = reinterpret_cast<uint4*>(p.out_router_bf16 + row_off);

    float4 lo[kMaxCachedChunks];
    float4 hi[kMaxCachedChunks];
    float ss = 0.0F;

#pragma unroll
    for (int c = 0; c < kMaxCachedChunks; ++c) {
        const int idx = (c * kBlockThreads) + static_cast<int>(threadIdx.x);
        if (idx < n_vecs) {
            lo[c] = x_f4[idx * 2];
            hi[c] = x_f4[(idx * 2) + 1];
            ss += sum_sq_f4(lo[c]) + sum_sq_f4(hi[c]);
        }
    }

    const float total_ss = block_sum<kBlockThreads>(ss);
    const float inv_rms = safe_inv_rms(total_ss, p.hidden_dim, p.eps);
    const float router_scale = inv_rms * (1.0F / sqrtf(static_cast<float>(p.hidden_dim)));

#pragma unroll
    for (int c = 0; c < kMaxCachedChunks; ++c) {
        const int idx = (c * kBlockThreads) + static_cast<int>(threadIdx.x);
        if (idx < n_vecs) {
            out1_u4[idx] = scale_and_pack_f4x2(lo[c], hi[c], inv_rms, p.w_pre_ffw_1,
                                               p.w_pre_ffw_1_dtype, idx, p.weight_offset);
            out2_u4[idx] = scale_and_pack_f4x2(lo[c], hi[c], inv_rms, p.w_pre_ffw_2,
                                               p.w_pre_ffw_2_dtype, idx, p.weight_offset);
            out_r_u4[idx] = scale_and_pack_f4x2(lo[c], hi[c], router_scale, p.w_router_scale,
                                                p.w_router_scale_dtype, idx, 0.0F);
        }
    }
}

__global__ void __launch_bounds__(kBlockThreads)
    parallel_ffn_inputs_f32_vec_kernel(ParallelFfnInputsF32Params p) {
    pdl_wait();
    pdl_launch_dependents();

    const auto row = static_cast<size_t>(blockIdx.x);
    const size_t row_off = row * static_cast<size_t>(p.hidden_dim);
    const int64_t n_vecs = static_cast<int64_t>(p.hidden_dim) / 8LL;
    const auto* x_f4 = reinterpret_cast<const float4*>(p.x_residual_f32 + row_off);
    auto* out1_u4 = reinterpret_cast<uint4*>(p.out_pre_ffw_1 + row_off);
    auto* out2_u4 = reinterpret_cast<uint4*>(p.out_pre_ffw_2 + row_off);
    auto* out_r_u4 = reinterpret_cast<uint4*>(p.out_router_bf16 + row_off);

    float ss = 0.0F;
    for (int64_t idx = static_cast<int64_t>(threadIdx.x); idx < n_vecs; idx += kBlockThreads) {
        ss += sum_sq_f4(x_f4[idx * 2LL]) + sum_sq_f4(x_f4[(idx * 2LL) + 1LL]);
    }

    const float total_ss = block_sum<kBlockThreads>(ss);
    const float inv_rms = safe_inv_rms(total_ss, p.hidden_dim, p.eps);
    const float router_scale = inv_rms * (1.0F / sqrtf(static_cast<float>(p.hidden_dim)));

    for (int64_t idx = static_cast<int64_t>(threadIdx.x); idx < n_vecs; idx += kBlockThreads) {
        const float4 lo = x_f4[idx * 2LL];
        const float4 hi = x_f4[(idx * 2LL) + 1LL];
        out1_u4[idx] = scale_and_pack_f4x2(lo, hi, inv_rms, p.w_pre_ffw_1, p.w_pre_ffw_1_dtype, idx,
                                           p.weight_offset);
        out2_u4[idx] = scale_and_pack_f4x2(lo, hi, inv_rms, p.w_pre_ffw_2, p.w_pre_ffw_2_dtype, idx,
                                           p.weight_offset);
        out_r_u4[idx] = scale_and_pack_f4x2(lo, hi, router_scale, p.w_router_scale,
                                            p.w_router_scale_dtype, idx, 0.0F);
    }
}

__global__ void __launch_bounds__(kBlockThreads)
    parallel_ffn_inputs_f32_scalar_kernel(ParallelFfnInputsF32Params p) {
    pdl_wait();
    pdl_launch_dependents();

    const auto row = static_cast<size_t>(blockIdx.x);
    const size_t row_off = row * static_cast<size_t>(p.hidden_dim);
    const float* x_row = p.x_residual_f32 + row_off;
    __nv_bfloat16* out1_row = p.out_pre_ffw_1 + row_off;
    __nv_bfloat16* out2_row = p.out_pre_ffw_2 + row_off;
    __nv_bfloat16* out_r_row = p.out_router_bf16 + row_off;

    const auto hd_i64 = static_cast<int64_t>(p.hidden_dim);
    float ss = 0.0F;
    for (int64_t i = static_cast<int64_t>(threadIdx.x); i < hd_i64; i += kBlockThreads) {
        const float v = x_row[i];
        ss = fmaf(v, v, ss);
    }

    const float total_ss = block_sum<kBlockThreads>(ss);
    const float inv_rms = safe_inv_rms(total_ss, p.hidden_dim, p.eps);
    const float router_scale = inv_rms * (1.0F / sqrtf(static_cast<float>(p.hidden_dim)));

    for (int64_t i = static_cast<int64_t>(threadIdx.x); i < hd_i64; i += kBlockThreads) {
        const float x = x_row[i];
        const float w1 = apply_weight_offset(load_elem_f32(p.w_pre_ffw_1, p.w_pre_ffw_1_dtype, i),
                                             p.weight_offset);
        const float w2 = apply_weight_offset(load_elem_f32(p.w_pre_ffw_2, p.w_pre_ffw_2_dtype, i),
                                             p.weight_offset);
        const float wr = load_elem_f32(p.w_router_scale, p.w_router_scale_dtype, i);
        out1_row[i] = __float2bfloat16_rn((x * inv_rms) * w1);
        out2_row[i] = __float2bfloat16_rn((x * inv_rms) * w2);
        out_r_row[i] = __float2bfloat16_rn((x * router_scale) * wr);
    }
}

// =========================================================================
// 2. Fused Parallel-FFN Exit: Merge + Post-FFW Norm + Residual + Scale + Optional Next Norm
// =========================================================================

template <bool kHasNext>
__global__ void __launch_bounds__(kBlockThreads)
    parallel_ffn_merge_cached_kernel(ParallelFfnMergeParams p) {
    pdl_wait();
    pdl_launch_dependents();

    const auto row = static_cast<size_t>(blockIdx.x);
    const size_t row_off = row * static_cast<size_t>(p.hidden_dim);
    const int n_vecs = p.hidden_dim / 8;
    auto* x_f4 = reinterpret_cast<float4*>(p.x_residual_f32 + row_off);
    const auto* h1_u4 = reinterpret_cast<const uint4*>(p.h_branch_1 + row_off);
    const auto* h2_u4 = reinterpret_cast<const uint4*>(p.h_branch_2 + row_off);

    uint4 h1_cache[kMaxCachedChunks];
    uint4 h2_cache[kMaxCachedChunks];
    float ss1 = 0.0F;
    float ss2 = 0.0F;
#pragma unroll
    for (int c = 0; c < kMaxCachedChunks; ++c) {
        const int idx = (c * kBlockThreads) + static_cast<int>(threadIdx.x);
        if (idx < n_vecs) {
            h1_cache[c] = h1_u4[idx];
            h2_cache[c] = h2_u4[idx];
            ss1 += sum_sq_bf16_u4(h1_cache[c]);
            ss2 += sum_sq_bf16_u4(h2_cache[c]);
        }
    }

    const float2 total_ss12 = block_sum2<kBlockThreads>(ss1, ss2);
    const float inv_rms_1 = safe_inv_rms(total_ss12.x, p.hidden_dim, p.eps);
    const float inv_rms_2 = safe_inv_rms(total_ss12.y, p.hidden_dim, p.eps);

    float4 s_lo[kMaxCachedChunks];
    float4 s_hi[kMaxCachedChunks];
    float ss_post = 0.0F;
#pragma unroll
    for (int c = 0; c < kMaxCachedChunks; ++c) {
        const int idx = (c * kBlockThreads) + static_cast<int>(threadIdx.x);
        if (idx < n_vecs) {
            compute_branch_sum_vec8(h1_cache[c], h2_cache[c], inv_rms_1, inv_rms_2, p.w_post_1,
                                    p.w_post_1_dtype, p.w_post_2, p.w_post_2_dtype, idx, s_lo[c],
                                    s_hi[c]);
            ss_post += sum_sq_f4(s_lo[c]) + sum_sq_f4(s_hi[c]);
        }
    }

    const float inv_rms_post = safe_inv_rms(block_sum<kBlockThreads>(ss_post), p.hidden_dim, p.eps);
    const float sc = load_elem_f32(p.layer_scalar, p.layer_scalar_dtype, 0LL);

    [[maybe_unused]] float ss_next = 0.0F;
#pragma unroll
    for (int c = 0; c < kMaxCachedChunks; ++c) {
        const int idx = (c * kBlockThreads) + static_cast<int>(threadIdx.x);
        if (idx < n_vecs) {
            float4 x_lo = x_f4[idx * 2];
            float4 x_hi = x_f4[(idx * 2) + 1];
            apply_post_residual_scale_vec8(x_lo, x_hi, s_lo[c], s_hi[c], inv_rms_post, p.w_post_ffw,
                                           p.w_post_ffw_dtype, idx, sc);
            x_f4[idx * 2] = x_lo;
            x_f4[(idx * 2) + 1] = x_hi;
            if constexpr (kHasNext) {
                s_lo[c] = x_lo;
                s_hi[c] = x_hi;
                ss_next += sum_sq_f4(x_lo) + sum_sq_f4(x_hi);
            }
        }
    }

    if constexpr (kHasNext) {
        const float inv_rms_next =
            safe_inv_rms(block_sum<kBlockThreads>(ss_next), p.hidden_dim, p.eps);
        auto* out_u4 = reinterpret_cast<uint4*>(p.next_out + row_off);
#pragma unroll
        for (int c = 0; c < kMaxCachedChunks; ++c) {
            const int idx = (c * kBlockThreads) + static_cast<int>(threadIdx.x);
            if (idx < n_vecs) {
                out_u4[idx] = scale_and_pack_f4x2(s_lo[c], s_hi[c], inv_rms_next, p.next_input_w,
                                                  p.next_input_w_dtype, idx, 0.0F);
            }
        }
    }
}

template <bool kHasNext>
__global__ void __launch_bounds__(kBlockThreads)
    parallel_ffn_merge_vec_kernel(ParallelFfnMergeParams p) {
    pdl_wait();
    pdl_launch_dependents();

    const auto row = static_cast<size_t>(blockIdx.x);
    const size_t row_off = row * static_cast<size_t>(p.hidden_dim);
    const int64_t n_vecs = static_cast<int64_t>(p.hidden_dim) / 8LL;
    auto* x_f4 = reinterpret_cast<float4*>(p.x_residual_f32 + row_off);
    const auto* h1_u4 = reinterpret_cast<const uint4*>(p.h_branch_1 + row_off);
    const auto* h2_u4 = reinterpret_cast<const uint4*>(p.h_branch_2 + row_off);

    float ss1 = 0.0F;
    float ss2 = 0.0F;
    for (int64_t idx = static_cast<int64_t>(threadIdx.x); idx < n_vecs; idx += kBlockThreads) {
        ss1 += sum_sq_bf16_u4(h1_u4[idx]);
        ss2 += sum_sq_bf16_u4(h2_u4[idx]);
    }

    const float2 total_ss12 = block_sum2<kBlockThreads>(ss1, ss2);
    const float inv_rms_1 = safe_inv_rms(total_ss12.x, p.hidden_dim, p.eps);
    const float inv_rms_2 = safe_inv_rms(total_ss12.y, p.hidden_dim, p.eps);

    float ss_post = 0.0F;
    for (int64_t idx = static_cast<int64_t>(threadIdx.x); idx < n_vecs; idx += kBlockThreads) {
        float4 s_lo{};
        float4 s_hi{};
        compute_branch_sum_vec8(h1_u4[idx], h2_u4[idx], inv_rms_1, inv_rms_2, p.w_post_1,
                                p.w_post_1_dtype, p.w_post_2, p.w_post_2_dtype, idx, s_lo, s_hi);
        ss_post += sum_sq_f4(s_lo) + sum_sq_f4(s_hi);
    }

    const float inv_rms_post = safe_inv_rms(block_sum<kBlockThreads>(ss_post), p.hidden_dim, p.eps);
    const float sc = load_elem_f32(p.layer_scalar, p.layer_scalar_dtype, 0LL);

    [[maybe_unused]] float ss_next = 0.0F;
    for (int64_t idx = static_cast<int64_t>(threadIdx.x); idx < n_vecs; idx += kBlockThreads) {
        float4 s_lo{};
        float4 s_hi{};
        compute_branch_sum_vec8(h1_u4[idx], h2_u4[idx], inv_rms_1, inv_rms_2, p.w_post_1,
                                p.w_post_1_dtype, p.w_post_2, p.w_post_2_dtype, idx, s_lo, s_hi);
        float4 x_lo = x_f4[idx * 2LL];
        float4 x_hi = x_f4[(idx * 2LL) + 1LL];
        apply_post_residual_scale_vec8(x_lo, x_hi, s_lo, s_hi, inv_rms_post, p.w_post_ffw,
                                       p.w_post_ffw_dtype, idx, sc);
        x_f4[idx * 2LL] = x_lo;
        x_f4[(idx * 2LL) + 1LL] = x_hi;
        if constexpr (kHasNext) {
            ss_next += sum_sq_f4(x_lo) + sum_sq_f4(x_hi);
        }
    }

    if constexpr (kHasNext) {
        const float inv_rms_next =
            safe_inv_rms(block_sum<kBlockThreads>(ss_next), p.hidden_dim, p.eps);
        auto* out_u4 = reinterpret_cast<uint4*>(p.next_out + row_off);
        for (int64_t idx = static_cast<int64_t>(threadIdx.x); idx < n_vecs; idx += kBlockThreads) {
            out_u4[idx] =
                scale_and_pack_f4x2(x_f4[idx * 2LL], x_f4[(idx * 2LL) + 1LL], inv_rms_next,
                                    p.next_input_w, p.next_input_w_dtype, idx, 0.0F);
        }
    }
}

template <bool kHasNext>
__global__ void __launch_bounds__(kBlockThreads)
    parallel_ffn_merge_scalar_kernel(ParallelFfnMergeParams p) {
    pdl_wait();
    pdl_launch_dependents();

    const auto row = static_cast<size_t>(blockIdx.x);
    const size_t row_off = row * static_cast<size_t>(p.hidden_dim);
    float* x_row = p.x_residual_f32 + row_off;
    const __nv_bfloat16* h1_row = p.h_branch_1 + row_off;
    const __nv_bfloat16* h2_row = p.h_branch_2 + row_off;
    const auto hd_i64 = static_cast<int64_t>(p.hidden_dim);

    float ss1 = 0.0F;
    float ss2 = 0.0F;
    for (int64_t i = static_cast<int64_t>(threadIdx.x); i < hd_i64; i += kBlockThreads) {
        const float a = __bfloat162float(h1_row[i]);
        const float b = __bfloat162float(h2_row[i]);
        ss1 = fmaf(a, a, ss1);
        ss2 = fmaf(b, b, ss2);
    }

    const float2 total_ss12 = block_sum2<kBlockThreads>(ss1, ss2);
    const float inv_rms_1 = safe_inv_rms(total_ss12.x, p.hidden_dim, p.eps);
    const float inv_rms_2 = safe_inv_rms(total_ss12.y, p.hidden_dim, p.eps);

    float ss_post = 0.0F;
    for (int64_t i = static_cast<int64_t>(threadIdx.x); i < hd_i64; i += kBlockThreads) {
        const float n1 = (__bfloat162float(h1_row[i]) * inv_rms_1) *
                         load_elem_f32(p.w_post_1, p.w_post_1_dtype, i);
        const float n2 = (__bfloat162float(h2_row[i]) * inv_rms_2) *
                         load_elem_f32(p.w_post_2, p.w_post_2_dtype, i);
        const float s = n1 + n2;
        ss_post = fmaf(s, s, ss_post);
    }

    const float inv_rms_post = safe_inv_rms(block_sum<kBlockThreads>(ss_post), p.hidden_dim, p.eps);
    const float sc = load_elem_f32(p.layer_scalar, p.layer_scalar_dtype, 0LL);

    [[maybe_unused]] float ss_next = 0.0F;
    for (int64_t i = static_cast<int64_t>(threadIdx.x); i < hd_i64; i += kBlockThreads) {
        const float n1 = (__bfloat162float(h1_row[i]) * inv_rms_1) *
                         load_elem_f32(p.w_post_1, p.w_post_1_dtype, i);
        const float n2 = (__bfloat162float(h2_row[i]) * inv_rms_2) *
                         load_elem_f32(p.w_post_2, p.w_post_2_dtype, i);
        const float wp = load_elem_f32(p.w_post_ffw, p.w_post_ffw_dtype, i);
        const float v = (x_row[i] + (((n1 + n2) * inv_rms_post) * wp)) * sc;
        x_row[i] = v;
        if constexpr (kHasNext) {
            ss_next = fmaf(v, v, ss_next);
        }
    }

    if constexpr (kHasNext) {
        const float inv_rms_next =
            safe_inv_rms(block_sum<kBlockThreads>(ss_next), p.hidden_dim, p.eps);
        __nv_bfloat16* out_row = p.next_out + row_off;
        for (int64_t i = static_cast<int64_t>(threadIdx.x); i < hd_i64; i += kBlockThreads) {
            const float nw = load_elem_f32(p.next_input_w, p.next_input_w_dtype, i);
            out_row[i] = __float2bfloat16_rn((x_row[i] * inv_rms_next) * nw);
        }
    }
}

template <bool kHasNext>
[[nodiscard]] warp_status_t dispatch_parallel_ffn_merge(const ParallelFfnMergeParams& params,
                                                        bool vec_ok, cudaStream_t stream) noexcept {
    const dim3 grid(static_cast<uint32_t>(params.rows));
    const dim3 block(kBlockThreads);
    if (vec_ok && params.hidden_dim <= kCachedMaxHidden) {
        return launch_pdl(parallel_ffn_merge_cached_kernel<kHasNext>, grid, block, 0U, stream,
                          params);
    }
    if (vec_ok) {
        return launch_pdl(parallel_ffn_merge_vec_kernel<kHasNext>, grid, block, 0U, stream, params);
    }
    return launch_pdl(parallel_ffn_merge_scalar_kernel<kHasNext>, grid, block, 0U, stream, params);
}

} // namespace

warp_status_t parallel_ffn_inputs_f32(const ParallelFfnInputsF32Params& params,
                                      cudaStream_t stream) noexcept {
    if (params.x_residual_f32 == nullptr || params.w_pre_ffw_1 == nullptr ||
        params.w_pre_ffw_2 == nullptr || params.w_router_scale == nullptr ||
        params.out_pre_ffw_1 == nullptr || params.out_pre_ffw_2 == nullptr ||
        params.out_router_bf16 == nullptr || params.rows <= 0LL || params.rows > kMaxGridRows ||
        params.hidden_dim <= 0 || !std::isfinite(params.eps) || params.eps < 0.0F ||
        !std::isfinite(params.weight_offset) || !is_valid_elem_dtype(params.w_pre_ffw_1_dtype) ||
        !is_valid_elem_dtype(params.w_pre_ffw_2_dtype) ||
        !is_valid_elem_dtype(params.w_router_scale_dtype) ||
        !is_aligned(params.x_residual_f32, alignof(float)) ||
        !is_aligned(params.w_pre_ffw_1, elem_align_bytes(params.w_pre_ffw_1_dtype)) ||
        !is_aligned(params.w_pre_ffw_2, elem_align_bytes(params.w_pre_ffw_2_dtype)) ||
        !is_aligned(params.w_router_scale, elem_align_bytes(params.w_router_scale_dtype)) ||
        !is_aligned(params.out_pre_ffw_1, alignof(__nv_bfloat16)) ||
        !is_aligned(params.out_pre_ffw_2, alignof(__nv_bfloat16)) ||
        !is_aligned(params.out_router_bf16, alignof(__nv_bfloat16))) {
        return WARP_ERR_INVALID_ARG;
    }

    const dim3 grid(static_cast<uint32_t>(params.rows));
    const dim3 block(kBlockThreads);
    const bool vec_ok =
        ((params.hidden_dim % 8) == 0) && is_aligned_16(params.x_residual_f32) &&
        is_aligned_16(params.w_pre_ffw_1) && is_aligned_16(params.w_pre_ffw_2) &&
        is_aligned_16(params.w_router_scale) && is_aligned_16(params.out_pre_ffw_1) &&
        is_aligned_16(params.out_pre_ffw_2) && is_aligned_16(params.out_router_bf16);

    if (vec_ok && params.hidden_dim <= kCachedMaxHidden) {
        return launch_pdl(parallel_ffn_inputs_f32_cached_kernel, grid, block, 0U, stream, params);
    }
    if (vec_ok) {
        return launch_pdl(parallel_ffn_inputs_f32_vec_kernel, grid, block, 0U, stream, params);
    }
    return launch_pdl(parallel_ffn_inputs_f32_scalar_kernel, grid, block, 0U, stream, params);
}

warp_status_t parallel_ffn_merge_residual_scale_next_norm(const ParallelFfnMergeParams& params,
                                                          cudaStream_t stream) noexcept {
    const bool has_next = (params.next_input_w != nullptr || params.next_out != nullptr);
    if (params.x_residual_f32 == nullptr || params.h_branch_1 == nullptr ||
        params.h_branch_2 == nullptr || params.w_post_1 == nullptr || params.w_post_2 == nullptr ||
        params.w_post_ffw == nullptr || params.layer_scalar == nullptr || params.rows <= 0LL ||
        params.rows > kMaxGridRows || params.hidden_dim <= 0 || !std::isfinite(params.eps) ||
        params.eps < 0.0F || !is_valid_elem_dtype(params.w_post_1_dtype) ||
        !is_valid_elem_dtype(params.w_post_2_dtype) ||
        !is_valid_elem_dtype(params.w_post_ffw_dtype) ||
        !is_valid_elem_dtype(params.layer_scalar_dtype) ||
        !is_aligned(params.x_residual_f32, alignof(float)) ||
        !is_aligned(params.h_branch_1, alignof(__nv_bfloat16)) ||
        !is_aligned(params.h_branch_2, alignof(__nv_bfloat16)) ||
        !is_aligned(params.w_post_1, elem_align_bytes(params.w_post_1_dtype)) ||
        !is_aligned(params.w_post_2, elem_align_bytes(params.w_post_2_dtype)) ||
        !is_aligned(params.w_post_ffw, elem_align_bytes(params.w_post_ffw_dtype)) ||
        !is_aligned(params.layer_scalar, elem_align_bytes(params.layer_scalar_dtype))) {
        return WARP_ERR_INVALID_ARG;
    }
    if (has_next) {
        if (params.next_input_w == nullptr || params.next_out == nullptr ||
            !is_valid_elem_dtype(params.next_input_w_dtype) ||
            !is_aligned(params.next_input_w, elem_align_bytes(params.next_input_w_dtype)) ||
            !is_aligned(params.next_out, alignof(__nv_bfloat16))) {
            return WARP_ERR_INVALID_ARG;
        }
    }

    const bool vec_ok =
        ((params.hidden_dim % 8) == 0) && is_aligned_16(params.x_residual_f32) &&
        is_aligned_16(params.h_branch_1) && is_aligned_16(params.h_branch_2) &&
        is_aligned_16(params.w_post_1) && is_aligned_16(params.w_post_2) &&
        is_aligned_16(params.w_post_ffw) &&
        (!has_next || (is_aligned_16(params.next_input_w) && is_aligned_16(params.next_out)));

    if (has_next) {
        return dispatch_parallel_ffn_merge<true>(params, vec_ok, stream);
    }
    return dispatch_parallel_ffn_merge<false>(params, vec_ok, stream);
}

} // namespace warp::kernels
