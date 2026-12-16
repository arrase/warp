#include "warp/kernels/gemma4_primitives.hpp"

#include "warp/kernels/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace warp::kernels {
namespace {

inline constexpr int kBlockThreads = 256;
inline constexpr int kWarpSize = 32;
inline constexpr int kCachedMaxHidden = 4096;
inline constexpr int kMaxCachedChunks = 2;

[[nodiscard]] bool is_aligned_16(const void* ptr) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & 15U) == 0U;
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

template <int kThreads> __device__ __forceinline__ float block_sum(float v) noexcept {
    constexpr int kWarps = kThreads / kWarpSize;
    __shared__ float warp_sums[kWarps];

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFU, v, offset);
    }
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

__device__ __forceinline__ float sum_sq_f4(float4 v) noexcept {
    return fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
}

template <bool kHasScalar>
__device__ __forceinline__ void apply_res_update_u4(float4& x_lo, float4& x_hi, uint4 bv, uint4 wv,
                                                    float inv_rms, float sc) noexcept {
    const float2 b0 = bf16x2_bits_to_f32x2(bv.x);
    const float2 b1 = bf16x2_bits_to_f32x2(bv.y);
    const float2 b2 = bf16x2_bits_to_f32x2(bv.z);
    const float2 b3 = bf16x2_bits_to_f32x2(bv.w);

    const float2 w0 = bf16x2_bits_to_f32x2(wv.x);
    const float2 w1 = bf16x2_bits_to_f32x2(wv.y);
    const float2 w2 = bf16x2_bits_to_f32x2(wv.z);
    const float2 w3 = bf16x2_bits_to_f32x2(wv.w);

    x_lo.x += (b0.x * inv_rms) * w0.x;
    x_lo.y += (b0.y * inv_rms) * w0.y;
    x_lo.z += (b1.x * inv_rms) * w1.x;
    x_lo.w += (b1.y * inv_rms) * w1.y;
    x_hi.x += (b2.x * inv_rms) * w2.x;
    x_hi.y += (b2.y * inv_rms) * w2.y;
    x_hi.z += (b3.x * inv_rms) * w3.x;
    x_hi.w += (b3.y * inv_rms) * w3.y;

    if constexpr (kHasScalar) {
        x_lo.x *= sc;
        x_lo.y *= sc;
        x_lo.z *= sc;
        x_lo.w *= sc;
        x_hi.x *= sc;
        x_hi.y *= sc;
        x_hi.z *= sc;
        x_hi.w *= sc;
    }
}

__device__ __forceinline__ uint4 norm_pack_next_u4(float4 lo, float4 hi, uint4 nw,
                                                   float inv_rms) noexcept {
    const float2 w0 = bf16x2_bits_to_f32x2(nw.x);
    const float2 w1 = bf16x2_bits_to_f32x2(nw.y);
    const float2 w2 = bf16x2_bits_to_f32x2(nw.z);
    const float2 w3 = bf16x2_bits_to_f32x2(nw.w);
    return make_uint4(f32x2_to_bf16x2_bits((lo.x * inv_rms) * w0.x, (lo.y * inv_rms) * w0.y),
                      f32x2_to_bf16x2_bits((lo.z * inv_rms) * w1.x, (lo.w * inv_rms) * w1.y),
                      f32x2_to_bf16x2_bits((hi.x * inv_rms) * w2.x, (hi.y * inv_rms) * w2.y),
                      f32x2_to_bf16x2_bits((hi.z * inv_rms) * w3.x, (hi.w * inv_rms) * w3.y));
}

template <bool kHasScalar>
__global__ void __launch_bounds__(kBlockThreads)
    residual_add_rmsnorm_cached_kernel(float* x_residual, const __nv_bfloat16* branch_out,
                                       const __nv_bfloat16* post_norm_w,
                                       const __nv_bfloat16* layer_scalar, int hidden_dim,
                                       float eps) {
    pdl_wait();
    pdl_launch_dependents();

    const auto row = static_cast<size_t>(blockIdx.x);
    const int n_vecs = hidden_dim / 8;
    const size_t row_off = row * static_cast<size_t>(hidden_dim);
    auto* x_f4 = reinterpret_cast<float4*>(x_residual + row_off);
    const auto* b_u4 = reinterpret_cast<const uint4*>(branch_out + row_off);
    const auto* w_u4 = reinterpret_cast<const uint4*>(post_norm_w);

    uint4 b_cache[kMaxCachedChunks];
    float ss = 0.0F;
#pragma unroll
    for (int c = 0; c < kMaxCachedChunks; ++c) {
        const int idx = (c * kBlockThreads) + static_cast<int>(threadIdx.x);
        if (idx < n_vecs) {
            b_cache[c] = b_u4[idx];
            ss += sum_sq_bf16_u4(b_cache[c]);
        }
    }

    const float total_ss = block_sum<kBlockThreads>(ss);
    const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(hidden_dim)) + eps);
    const float sc = kHasScalar ? __bfloat162float(layer_scalar[0]) : 1.0F;

#pragma unroll
    for (int c = 0; c < kMaxCachedChunks; ++c) {
        const int idx = (c * kBlockThreads) + static_cast<int>(threadIdx.x);
        if (idx < n_vecs) {
            float4 x_lo = x_f4[idx * 2];
            float4 x_hi = x_f4[(idx * 2) + 1];
            apply_res_update_u4<kHasScalar>(x_lo, x_hi, b_cache[c], w_u4[idx], inv_rms, sc);
            x_f4[idx * 2] = x_lo;
            x_f4[(idx * 2) + 1] = x_hi;
        }
    }
}

template <bool kHasScalar>
__global__ void __launch_bounds__(kBlockThreads)
    residual_add_rmsnorm_vec_kernel(float* x_residual, const __nv_bfloat16* branch_out,
                                    const __nv_bfloat16* post_norm_w,
                                    const __nv_bfloat16* layer_scalar, int hidden_dim, float eps) {
    pdl_wait();
    pdl_launch_dependents();

    const auto row = static_cast<size_t>(blockIdx.x);
    const int n_vecs = hidden_dim / 8;
    const size_t row_off = row * static_cast<size_t>(hidden_dim);
    auto* x_f4 = reinterpret_cast<float4*>(x_residual + row_off);
    const auto* b_u4 = reinterpret_cast<const uint4*>(branch_out + row_off);
    const auto* w_u4 = reinterpret_cast<const uint4*>(post_norm_w);

    float ss = 0.0F;
    for (int idx = static_cast<int>(threadIdx.x); idx < n_vecs; idx += kBlockThreads) {
        ss += sum_sq_bf16_u4(b_u4[idx]);
    }

    const float total_ss = block_sum<kBlockThreads>(ss);
    const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(hidden_dim)) + eps);
    const float sc = kHasScalar ? __bfloat162float(layer_scalar[0]) : 1.0F;

    for (int idx = static_cast<int>(threadIdx.x); idx < n_vecs; idx += kBlockThreads) {
        float4 x_lo = x_f4[idx * 2];
        float4 x_hi = x_f4[(idx * 2) + 1];
        apply_res_update_u4<kHasScalar>(x_lo, x_hi, b_u4[idx], w_u4[idx], inv_rms, sc);
        x_f4[idx * 2] = x_lo;
        x_f4[(idx * 2) + 1] = x_hi;
    }
}

template <bool kHasScalar>
__global__ void __launch_bounds__(kBlockThreads)
    residual_add_rmsnorm_scalar_kernel(float* x_residual, const __nv_bfloat16* branch_out,
                                       const __nv_bfloat16* post_norm_w,
                                       const __nv_bfloat16* layer_scalar, int hidden_dim,
                                       float eps) {
    pdl_wait();
    pdl_launch_dependents();

    const auto row = static_cast<size_t>(blockIdx.x);
    const size_t row_off = row * static_cast<size_t>(hidden_dim);
    float* x_row = x_residual + row_off;
    const __nv_bfloat16* b_row = branch_out + row_off;

    float ss = 0.0F;
    for (int i = static_cast<int>(threadIdx.x); i < hidden_dim; i += kBlockThreads) {
        const float b = __bfloat162float(b_row[i]);
        ss = fmaf(b, b, ss);
    }

    const float total_ss = block_sum<kBlockThreads>(ss);
    const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(hidden_dim)) + eps);
    const float sc = kHasScalar ? __bfloat162float(layer_scalar[0]) : 1.0F;

    for (int i = static_cast<int>(threadIdx.x); i < hidden_dim; i += kBlockThreads) {
        const float b = __bfloat162float(b_row[i]);
        const float w = __bfloat162float(post_norm_w[i]);
        float v = x_row[i] + ((b * inv_rms) * w);
        if constexpr (kHasScalar) {
            v *= sc;
        }
        x_row[i] = v;
    }
}

__global__ void __launch_bounds__(kBlockThreads) residual_add_rmsnorm_scale_next_cached_kernel(
    float* x_residual, const __nv_bfloat16* mlp_out, const __nv_bfloat16* post_norm_w,
    const __nv_bfloat16* layer_scalar, const __nv_bfloat16* next_input_w, __nv_bfloat16* next_out,
    int hidden_dim, float eps) {
    pdl_wait();
    pdl_launch_dependents();

    const auto row = static_cast<size_t>(blockIdx.x);
    const int n_vecs = hidden_dim / 8;
    const size_t row_off = row * static_cast<size_t>(hidden_dim);
    auto* x_f4 = reinterpret_cast<float4*>(x_residual + row_off);
    const auto* m_u4 = reinterpret_cast<const uint4*>(mlp_out + row_off);
    const auto* pw_u4 = reinterpret_cast<const uint4*>(post_norm_w);
    const auto* nw_u4 = reinterpret_cast<const uint4*>(next_input_w);
    auto* out_u4 = reinterpret_cast<uint4*>(next_out + row_off);

    uint4 m_cache[kMaxCachedChunks];
    float ss_mlp = 0.0F;
#pragma unroll
    for (int c = 0; c < kMaxCachedChunks; ++c) {
        const int idx = (c * kBlockThreads) + static_cast<int>(threadIdx.x);
        if (idx < n_vecs) {
            m_cache[c] = m_u4[idx];
            ss_mlp += sum_sq_bf16_u4(m_cache[c]);
        }
    }

    const float inv_rms_mlp =
        1.0F / sqrtf((block_sum<kBlockThreads>(ss_mlp) / static_cast<float>(hidden_dim)) + eps);
    const float sc = __bfloat162float(layer_scalar[0]);

    float4 v_lo[kMaxCachedChunks];
    float4 v_hi[kMaxCachedChunks];
    float ss_next = 0.0F;
#pragma unroll
    for (int c = 0; c < kMaxCachedChunks; ++c) {
        const int idx = (c * kBlockThreads) + static_cast<int>(threadIdx.x);
        if (idx < n_vecs) {
            v_lo[c] = x_f4[idx * 2];
            v_hi[c] = x_f4[(idx * 2) + 1];
            apply_res_update_u4<true>(v_lo[c], v_hi[c], m_cache[c], pw_u4[idx], inv_rms_mlp, sc);
            x_f4[idx * 2] = v_lo[c];
            x_f4[(idx * 2) + 1] = v_hi[c];
            ss_next += sum_sq_f4(v_lo[c]) + sum_sq_f4(v_hi[c]);
        }
    }

    const float inv_rms_next =
        1.0F / sqrtf((block_sum<kBlockThreads>(ss_next) / static_cast<float>(hidden_dim)) + eps);

#pragma unroll
    for (int c = 0; c < kMaxCachedChunks; ++c) {
        const int idx = (c * kBlockThreads) + static_cast<int>(threadIdx.x);
        if (idx < n_vecs) {
            out_u4[idx] = norm_pack_next_u4(v_lo[c], v_hi[c], nw_u4[idx], inv_rms_next);
        }
    }
}

__global__ void __launch_bounds__(kBlockThreads) residual_add_rmsnorm_scale_next_scalar_kernel(
    float* x_residual, const __nv_bfloat16* mlp_out, const __nv_bfloat16* post_norm_w,
    const __nv_bfloat16* layer_scalar, const __nv_bfloat16* next_input_w, __nv_bfloat16* next_out,
    int hidden_dim, float eps) {
    pdl_wait();
    pdl_launch_dependents();

    const auto row = static_cast<size_t>(blockIdx.x);
    const size_t row_off = row * static_cast<size_t>(hidden_dim);
    float* x_row = x_residual + row_off;
    const __nv_bfloat16* m_row = mlp_out + row_off;
    __nv_bfloat16* out_row = next_out + row_off;

    float ss_mlp = 0.0F;
    for (int i = static_cast<int>(threadIdx.x); i < hidden_dim; i += kBlockThreads) {
        const float m = __bfloat162float(m_row[i]);
        ss_mlp = fmaf(m, m, ss_mlp);
    }

    const float inv_rms_mlp =
        1.0F / sqrtf((block_sum<kBlockThreads>(ss_mlp) / static_cast<float>(hidden_dim)) + eps);
    const float sc = __bfloat162float(layer_scalar[0]);

    float ss_next = 0.0F;
    for (int i = static_cast<int>(threadIdx.x); i < hidden_dim; i += kBlockThreads) {
        const float m = __bfloat162float(m_row[i]);
        const float pw = __bfloat162float(post_norm_w[i]);
        const float v = (x_row[i] + ((m * inv_rms_mlp) * pw)) * sc;
        x_row[i] = v;
        ss_next = fmaf(v, v, ss_next);
    }

    const float inv_rms_next =
        1.0F / sqrtf((block_sum<kBlockThreads>(ss_next) / static_cast<float>(hidden_dim)) + eps);

    for (int i = static_cast<int>(threadIdx.x); i < hidden_dim; i += kBlockThreads) {
        const float nw = __bfloat162float(next_input_w[i]);
        out_row[i] = __float2bfloat16_rn((x_row[i] * inv_rms_next) * nw);
    }
}

template <bool kHasScalar>
warp_status_t dispatch_residual_add_rmsnorm(float* x_residual, const __nv_bfloat16* branch_out,
                                            const void* post_norm_w, WarpElemDType w_dtype,
                                            const void* layer_scalar, WarpElemDType scalar_dtype,
                                            int64_t rows, int hidden_dim, float eps,
                                            cudaStream_t stream) noexcept {
    if (x_residual == nullptr || branch_out == nullptr || post_norm_w == nullptr ||
        w_dtype != WarpElemDType::BF16 || rows <= 0LL ||
        rows > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) || hidden_dim <= 0 ||
        !std::isfinite(eps) || eps < 0.0F) {
        return WARP_ERR_INVALID_ARG;
    }
    if constexpr (kHasScalar) {
        if (layer_scalar == nullptr || scalar_dtype != WarpElemDType::BF16) {
            return WARP_ERR_INVALID_ARG;
        }
    }

    const auto* w_bf16 = static_cast<const __nv_bfloat16*>(post_norm_w);
    const auto* sc_bf16 = kHasScalar ? static_cast<const __nv_bfloat16*>(layer_scalar) : nullptr;
    const dim3 grid(static_cast<uint32_t>(rows));
    const dim3 block(kBlockThreads);
    const bool vec_ok = ((hidden_dim % 8) == 0) && is_aligned_16(x_residual) &&
                        is_aligned_16(branch_out) && is_aligned_16(w_bf16);

    if (vec_ok && hidden_dim <= kCachedMaxHidden) {
        return launch_pdl(residual_add_rmsnorm_cached_kernel<kHasScalar>, grid, block, 0U, stream,
                          x_residual, branch_out, w_bf16, sc_bf16, hidden_dim, eps);
    }
    if (vec_ok) {
        return launch_pdl(residual_add_rmsnorm_vec_kernel<kHasScalar>, grid, block, 0U, stream,
                          x_residual, branch_out, w_bf16, sc_bf16, hidden_dim, eps);
    }
    return launch_pdl(residual_add_rmsnorm_scalar_kernel<kHasScalar>, grid, block, 0U, stream,
                      x_residual, branch_out, w_bf16, sc_bf16, hidden_dim, eps);
}

} // namespace

warp_status_t residual_add_rmsnorm(float* x_residual, const __nv_bfloat16* branch_out,
                                   const void* post_norm_w, WarpElemDType w_dtype, int64_t rows,
                                   int hidden_dim, float eps, cudaStream_t stream) noexcept {
    return dispatch_residual_add_rmsnorm<false>(x_residual, branch_out, post_norm_w, w_dtype,
                                                nullptr, WarpElemDType::BF16, rows, hidden_dim, eps,
                                                stream);
}

warp_status_t residual_add_rmsnorm_scale(float* x_residual, const __nv_bfloat16* mlp_out,
                                         const void* post_norm_w, WarpElemDType w_dtype,
                                         const void* layer_scalar, WarpElemDType scalar_dtype,
                                         int64_t rows, int hidden_dim, float eps,
                                         cudaStream_t stream) noexcept {
    return dispatch_residual_add_rmsnorm<true>(x_residual, mlp_out, post_norm_w, w_dtype,
                                               layer_scalar, scalar_dtype, rows, hidden_dim, eps,
                                               stream);
}

warp_status_t residual_add_rmsnorm_scale_next_norm(
    float* x_residual, const __nv_bfloat16* mlp_out, const void* post_norm_w, WarpElemDType w_dtype,
    const void* layer_scalar, WarpElemDType scalar_dtype, const void* next_input_w,
    WarpElemDType next_w_dtype, __nv_bfloat16* next_out, int64_t rows, int hidden_dim, float eps,
    cudaStream_t stream) noexcept {
    if (x_residual == nullptr || mlp_out == nullptr || post_norm_w == nullptr ||
        w_dtype != WarpElemDType::BF16 || layer_scalar == nullptr ||
        scalar_dtype != WarpElemDType::BF16 || next_input_w == nullptr ||
        next_w_dtype != WarpElemDType::BF16 || next_out == nullptr || rows <= 0LL ||
        rows > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) || hidden_dim <= 0 ||
        !std::isfinite(eps) || eps < 0.0F) {
        return WARP_ERR_INVALID_ARG;
    }

    const auto* pw_bf16 = static_cast<const __nv_bfloat16*>(post_norm_w);
    const auto* sc_bf16 = static_cast<const __nv_bfloat16*>(layer_scalar);
    const auto* nw_bf16 = static_cast<const __nv_bfloat16*>(next_input_w);
    const dim3 grid(static_cast<uint32_t>(rows));
    const dim3 block(kBlockThreads);
    const bool vec_ok = ((hidden_dim % 8) == 0) && hidden_dim <= kCachedMaxHidden &&
                        is_aligned_16(x_residual) && is_aligned_16(mlp_out) &&
                        is_aligned_16(pw_bf16) && is_aligned_16(nw_bf16) && is_aligned_16(next_out);

    if (vec_ok) {
        return launch_pdl(residual_add_rmsnorm_scale_next_cached_kernel, grid, block, 0U, stream,
                          x_residual, mlp_out, pw_bf16, sc_bf16, nw_bf16, next_out, hidden_dim,
                          eps);
    }
    return launch_pdl(residual_add_rmsnorm_scale_next_scalar_kernel, grid, block, 0U, stream,
                      x_residual, mlp_out, pw_bf16, sc_bf16, nw_bf16, next_out, hidden_dim, eps);
}

} // namespace warp::kernels
