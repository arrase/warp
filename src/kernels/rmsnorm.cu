#include "warp/kernels/elementwise.hpp"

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
inline constexpr int kWarpsPerSmallBlock = 4;
inline constexpr int kSmallBlockThreads = kWarpSize * kWarpsPerSmallBlock;
inline constexpr int kCachedMaxHidden = 4096;
inline constexpr int kMaxCachedChunks = 2; // 2 * 8 elements * 256 threads = 4096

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

__device__ __forceinline__ float apply_weight_offset(float w, float weight_offset) noexcept {
    return (weight_offset == 0.0F) ? w : (w + weight_offset);
}

__device__ __forceinline__ uint4 norm_scale_pack_f4x2(float4 lo, float4 hi, float inv_rms,
                                                      const uint4* w_vec, int idx,
                                                      float weight_offset) noexcept {
    float a0 = lo.x * inv_rms;
    float a1 = lo.y * inv_rms;
    float a2 = lo.z * inv_rms;
    float a3 = lo.w * inv_rms;
    float a4 = hi.x * inv_rms;
    float a5 = hi.y * inv_rms;
    float a6 = hi.z * inv_rms;
    float a7 = hi.w * inv_rms;

    if (w_vec != nullptr) {
        const uint4 w = w_vec[idx];
        const float2 w0 = bf16x2_bits_to_f32x2(w.x);
        const float2 w1 = bf16x2_bits_to_f32x2(w.y);
        const float2 w2 = bf16x2_bits_to_f32x2(w.z);
        const float2 w3 = bf16x2_bits_to_f32x2(w.w);
        a0 *= apply_weight_offset(w0.x, weight_offset);
        a1 *= apply_weight_offset(w0.y, weight_offset);
        a2 *= apply_weight_offset(w1.x, weight_offset);
        a3 *= apply_weight_offset(w1.y, weight_offset);
        a4 *= apply_weight_offset(w2.x, weight_offset);
        a5 *= apply_weight_offset(w2.y, weight_offset);
        a6 *= apply_weight_offset(w3.x, weight_offset);
        a7 *= apply_weight_offset(w3.y, weight_offset);
    }

    return make_uint4(f32x2_to_bf16x2_bits(a0, a1), f32x2_to_bf16x2_bits(a2, a3),
                      f32x2_to_bf16x2_bits(a4, a5), f32x2_to_bf16x2_bits(a6, a7));
}

__device__ __forceinline__ uint4 norm_scale_pack_bf16_u4(uint4 xv, float inv_rms,
                                                         const uint4* w_vec, int idx,
                                                         float weight_offset) noexcept {
    const float2 x0 = bf16x2_bits_to_f32x2(xv.x);
    const float2 x1 = bf16x2_bits_to_f32x2(xv.y);
    const float2 x2 = bf16x2_bits_to_f32x2(xv.z);
    const float2 x3 = bf16x2_bits_to_f32x2(xv.w);
    return norm_scale_pack_f4x2(make_float4(x0.x, x0.y, x1.x, x1.y),
                                make_float4(x2.x, x2.y, x3.x, x3.y), inv_rms, w_vec, idx,
                                weight_offset);
}

__global__ void __launch_bounds__(kBlockThreads)
    rmsnorm_f32_to_bf16_cached_kernel(const float* x, const __nv_bfloat16* weight,
                                      __nv_bfloat16* out, int hidden_dim, float eps,
                                      float weight_offset) {
    pdl_wait();
    pdl_launch_dependents();

    const auto row = static_cast<size_t>(blockIdx.x);
    const int n_vecs = hidden_dim / 8;
    const auto* x_f4 = reinterpret_cast<const float4*>(x + (row * static_cast<size_t>(hidden_dim)));
    const auto* w_u4 = reinterpret_cast<const uint4*>(weight);
    auto* out_u4 = reinterpret_cast<uint4*>(out + (row * static_cast<size_t>(hidden_dim)));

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
    const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(hidden_dim)) + eps);

#pragma unroll
    for (int c = 0; c < kMaxCachedChunks; ++c) {
        const int idx = (c * kBlockThreads) + static_cast<int>(threadIdx.x);
        if (idx < n_vecs) {
            out_u4[idx] = norm_scale_pack_f4x2(lo[c], hi[c], inv_rms, w_u4, idx, weight_offset);
        }
    }
}

__global__ void __launch_bounds__(kBlockThreads)
    rmsnorm_f32_to_bf16_vec_kernel(const float* x, const __nv_bfloat16* weight, __nv_bfloat16* out,
                                   int hidden_dim, float eps, float weight_offset) {
    pdl_wait();
    pdl_launch_dependents();

    const auto row = static_cast<size_t>(blockIdx.x);
    const int64_t n_vecs = static_cast<int64_t>(hidden_dim) / 8LL;
    const auto* x_f4 = reinterpret_cast<const float4*>(x + (row * static_cast<size_t>(hidden_dim)));
    const auto* w_u4 = reinterpret_cast<const uint4*>(weight);
    auto* out_u4 = reinterpret_cast<uint4*>(out + (row * static_cast<size_t>(hidden_dim)));

    float ss = 0.0F;
    for (int64_t idx = static_cast<int64_t>(threadIdx.x); idx < n_vecs; idx += kBlockThreads) {
        ss += sum_sq_f4(x_f4[idx * 2LL]) + sum_sq_f4(x_f4[(idx * 2LL) + 1LL]);
    }

    const float total_ss = block_sum<kBlockThreads>(ss);
    const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(hidden_dim)) + eps);

    for (int64_t idx = static_cast<int64_t>(threadIdx.x); idx < n_vecs; idx += kBlockThreads) {
        out_u4[idx] = norm_scale_pack_f4x2(x_f4[idx * 2LL], x_f4[(idx * 2LL) + 1LL], inv_rms, w_u4,
                                           static_cast<int>(idx), weight_offset);
    }
}

__global__ void __launch_bounds__(kBlockThreads)
    rmsnorm_f32_to_bf16_scalar_kernel(const float* x, const __nv_bfloat16* weight,
                                      __nv_bfloat16* out, int hidden_dim, float eps,
                                      float weight_offset) {
    pdl_wait();
    pdl_launch_dependents();

    const auto row = static_cast<size_t>(blockIdx.x);
    const float* x_row = x + (row * static_cast<size_t>(hidden_dim));
    __nv_bfloat16* out_row = out + (row * static_cast<size_t>(hidden_dim));

    const auto hd_i64 = static_cast<int64_t>(hidden_dim);
    float ss = 0.0F;
    for (int64_t i = static_cast<int64_t>(threadIdx.x); i < hd_i64; i += kBlockThreads) {
        const float v = x_row[i];
        ss = fmaf(v, v, ss);
    }

    const float total_ss = block_sum<kBlockThreads>(ss);
    const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(hidden_dim)) + eps);

    for (int64_t i = static_cast<int64_t>(threadIdx.x); i < hd_i64; i += kBlockThreads) {
        float v = x_row[i] * inv_rms;
        if (weight != nullptr) {
            v *= apply_weight_offset(__bfloat162float(weight[i]), weight_offset);
        }
        out_row[i] = __float2bfloat16_rn(v);
    }
}

template <bool kStrided>
__device__ __forceinline__ void compute_bf16_offsets(int64_t flat_idx, int n_heads, int hidden_dim,
                                                     int64_t in_row_stride, int64_t out_row_stride,
                                                     size_t& x_off, size_t& out_off) noexcept {
    if constexpr (kStrided) {
        const int64_t row = flat_idx / static_cast<int64_t>(n_heads);
        const int64_t head = flat_idx - (row * static_cast<int64_t>(n_heads));
        const size_t head_off = static_cast<size_t>(head) * static_cast<size_t>(hidden_dim);
        x_off = (static_cast<size_t>(row) * static_cast<size_t>(in_row_stride)) + head_off;
        out_off = (static_cast<size_t>(row) * static_cast<size_t>(out_row_stride)) + head_off;
    } else {
        const size_t off = static_cast<size_t>(flat_idx) * static_cast<size_t>(hidden_dim);
        x_off = off;
        out_off = off;
    }
}

template <bool kStrided>
__global__ void __launch_bounds__(kSmallBlockThreads)
    rmsnorm_bf16_to_bf16_warp_kernel(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                                     __nv_bfloat16* out, int64_t total_rows, int n_heads,
                                     int hidden_dim, int64_t in_row_stride, int64_t out_row_stride,
                                     float eps, float weight_offset) {
    pdl_wait();
    pdl_launch_dependents();

    const int warp = static_cast<int>(threadIdx.x >> 5U);
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int64_t flat_idx = (static_cast<int64_t>(blockIdx.x) * kWarpsPerSmallBlock) + warp;
    if (flat_idx >= total_rows) {
        return;
    }

    size_t x_off = 0U;
    size_t out_off = 0U;
    compute_bf16_offsets<kStrided>(flat_idx, n_heads, hidden_dim, in_row_stride, out_row_stride,
                                   x_off, out_off);

    const int n_vecs = hidden_dim / 8;
    const auto* x_u4 = reinterpret_cast<const uint4*>(x + x_off);
    const auto* w_u4 = reinterpret_cast<const uint4*>(weight);
    auto* out_u4 = reinterpret_cast<uint4*>(out + out_off);

    uint4 cache[kMaxCachedChunks];
    float ss = 0.0F;
#pragma unroll
    for (int c = 0; c < kMaxCachedChunks; ++c) {
        const int idx = (c * kWarpSize) + lane;
        if (idx < n_vecs) {
            cache[c] = x_u4[idx];
            ss += sum_sq_bf16_u4(cache[c]);
        }
    }

    const float total_ss = warp_sum(ss);
    const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(hidden_dim)) + eps);

#pragma unroll
    for (int c = 0; c < kMaxCachedChunks; ++c) {
        const int idx = (c * kWarpSize) + lane;
        if (idx < n_vecs) {
            out_u4[idx] = norm_scale_pack_bf16_u4(cache[c], inv_rms, w_u4, idx, weight_offset);
        }
    }
}

template <bool kStrided>
__global__ void __launch_bounds__(kBlockThreads)
    rmsnorm_bf16_to_bf16_cached_kernel(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                                       __nv_bfloat16* out, int n_heads, int hidden_dim,
                                       int64_t in_row_stride, int64_t out_row_stride, float eps,
                                       float weight_offset) {
    pdl_wait();
    pdl_launch_dependents();

    size_t x_off = 0U;
    size_t out_off = 0U;
    compute_bf16_offsets<kStrided>(static_cast<int64_t>(blockIdx.x), n_heads, hidden_dim,
                                   in_row_stride, out_row_stride, x_off, out_off);

    const int n_vecs = hidden_dim / 8;
    const auto* x_u4 = reinterpret_cast<const uint4*>(x + x_off);
    const auto* w_u4 = reinterpret_cast<const uint4*>(weight);
    auto* out_u4 = reinterpret_cast<uint4*>(out + out_off);

    uint4 cache[kMaxCachedChunks];
    float ss = 0.0F;
#pragma unroll
    for (int c = 0; c < kMaxCachedChunks; ++c) {
        const int idx = (c * kBlockThreads) + static_cast<int>(threadIdx.x);
        if (idx < n_vecs) {
            cache[c] = x_u4[idx];
            ss += sum_sq_bf16_u4(cache[c]);
        }
    }

    const float total_ss = block_sum<kBlockThreads>(ss);
    const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(hidden_dim)) + eps);

#pragma unroll
    for (int c = 0; c < kMaxCachedChunks; ++c) {
        const int idx = (c * kBlockThreads) + static_cast<int>(threadIdx.x);
        if (idx < n_vecs) {
            out_u4[idx] = norm_scale_pack_bf16_u4(cache[c], inv_rms, w_u4, idx, weight_offset);
        }
    }
}

template <bool kStrided>
__global__ void __launch_bounds__(kBlockThreads)
    rmsnorm_bf16_to_bf16_vec_kernel(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                                    __nv_bfloat16* out, int n_heads, int hidden_dim,
                                    int64_t in_row_stride, int64_t out_row_stride, float eps,
                                    float weight_offset) {
    pdl_wait();
    pdl_launch_dependents();

    size_t x_off = 0U;
    size_t out_off = 0U;
    compute_bf16_offsets<kStrided>(static_cast<int64_t>(blockIdx.x), n_heads, hidden_dim,
                                   in_row_stride, out_row_stride, x_off, out_off);

    const int64_t n_vecs = static_cast<int64_t>(hidden_dim) / 8LL;
    const auto* x_u4 = reinterpret_cast<const uint4*>(x + x_off);
    const auto* w_u4 = reinterpret_cast<const uint4*>(weight);
    auto* out_u4 = reinterpret_cast<uint4*>(out + out_off);

    float ss = 0.0F;
    for (int64_t idx = static_cast<int64_t>(threadIdx.x); idx < n_vecs; idx += kBlockThreads) {
        ss += sum_sq_bf16_u4(x_u4[idx]);
    }

    const float total_ss = block_sum<kBlockThreads>(ss);
    const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(hidden_dim)) + eps);

    for (int64_t idx = static_cast<int64_t>(threadIdx.x); idx < n_vecs; idx += kBlockThreads) {
        out_u4[idx] =
            norm_scale_pack_bf16_u4(x_u4[idx], inv_rms, w_u4, static_cast<int>(idx), weight_offset);
    }
}

template <bool kStrided>
__global__ void __launch_bounds__(kBlockThreads)
    rmsnorm_bf16_to_bf16_scalar_kernel(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                                       __nv_bfloat16* out, int n_heads, int hidden_dim,
                                       int64_t in_row_stride, int64_t out_row_stride, float eps,
                                       float weight_offset) {
    pdl_wait();
    pdl_launch_dependents();

    size_t x_off = 0U;
    size_t out_off = 0U;
    compute_bf16_offsets<kStrided>(static_cast<int64_t>(blockIdx.x), n_heads, hidden_dim,
                                   in_row_stride, out_row_stride, x_off, out_off);

    const __nv_bfloat16* x_row = x + x_off;
    __nv_bfloat16* out_row = out + out_off;
    const auto hd_i64 = static_cast<int64_t>(hidden_dim);

    float ss = 0.0F;
    for (int64_t i = static_cast<int64_t>(threadIdx.x); i < hd_i64; i += kBlockThreads) {
        const float v = __bfloat162float(x_row[i]);
        ss = fmaf(v, v, ss);
    }

    const float total_ss = block_sum<kBlockThreads>(ss);
    const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(hidden_dim)) + eps);

    for (int64_t i = static_cast<int64_t>(threadIdx.x); i < hd_i64; i += kBlockThreads) {
        float v = __bfloat162float(x_row[i]) * inv_rms;
        if (weight != nullptr) {
            v *= apply_weight_offset(__bfloat162float(weight[i]), weight_offset);
        }
        out_row[i] = __float2bfloat16_rn(v);
    }
}

template <bool kStrided>
[[nodiscard]] warp_status_t
dispatch_rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w_bf16, __nv_bfloat16* out,
                      int64_t total_rows, int n_heads, int hidden_dim, int64_t in_row_stride,
                      int64_t out_row_stride, float eps, float weight_offset, bool vec_ok,
                      cudaStream_t stream) noexcept {
    if (vec_ok && hidden_dim <= 512) {
        const int64_t num_blocks = ((total_rows - 1LL) / kWarpsPerSmallBlock) + 1LL;
        return launch_pdl(rmsnorm_bf16_to_bf16_warp_kernel<kStrided>,
                          dim3(static_cast<uint32_t>(num_blocks)), dim3(kSmallBlockThreads), 0U,
                          stream, x, w_bf16, out, total_rows, n_heads, hidden_dim, in_row_stride,
                          out_row_stride, eps, weight_offset);
    }

    const dim3 grid(static_cast<uint32_t>(total_rows));
    const dim3 block(kBlockThreads);
    if (vec_ok && hidden_dim <= kCachedMaxHidden) {
        return launch_pdl(rmsnorm_bf16_to_bf16_cached_kernel<kStrided>, grid, block, 0U, stream, x,
                          w_bf16, out, n_heads, hidden_dim, in_row_stride, out_row_stride, eps,
                          weight_offset);
    }
    if (vec_ok) {
        return launch_pdl(rmsnorm_bf16_to_bf16_vec_kernel<kStrided>, grid, block, 0U, stream, x,
                          w_bf16, out, n_heads, hidden_dim, in_row_stride, out_row_stride, eps,
                          weight_offset);
    }
    return launch_pdl(rmsnorm_bf16_to_bf16_scalar_kernel<kStrided>, grid, block, 0U, stream, x,
                      w_bf16, out, n_heads, hidden_dim, in_row_stride, out_row_stride, eps,
                      weight_offset);
}

} // namespace

warp_status_t rmsnorm_f32_to_bf16(const float* x, const void* weight, WarpElemDType weight_dtype,
                                  __nv_bfloat16* out, int64_t rows, int hidden_dim, float eps,
                                  cudaStream_t stream, float weight_offset) noexcept {
    if (x == nullptr || out == nullptr || rows <= 0LL ||
        rows > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) || hidden_dim <= 0 ||
        !std::isfinite(eps) || eps < 0.0F || !std::isfinite(weight_offset)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (weight != nullptr && weight_dtype != WarpElemDType::BF16) {
        return WARP_ERR_INVALID_ARG;
    }

    const auto* w_bf16 = static_cast<const __nv_bfloat16*>(weight);
    const dim3 grid(static_cast<uint32_t>(rows));
    const dim3 block(kBlockThreads);
    const bool vec_ok = ((hidden_dim % 8) == 0) && is_aligned_16(x) && is_aligned_16(out) &&
                        (w_bf16 == nullptr || is_aligned_16(w_bf16));

    if (vec_ok && hidden_dim <= kCachedMaxHidden) {
        return launch_pdl(rmsnorm_f32_to_bf16_cached_kernel, grid, block, 0U, stream, x, w_bf16,
                          out, hidden_dim, eps, weight_offset);
    }
    if (vec_ok) {
        return launch_pdl(rmsnorm_f32_to_bf16_vec_kernel, grid, block, 0U, stream, x, w_bf16, out,
                          hidden_dim, eps, weight_offset);
    }
    return launch_pdl(rmsnorm_f32_to_bf16_scalar_kernel, grid, block, 0U, stream, x, w_bf16, out,
                      hidden_dim, eps, weight_offset);
}

warp_status_t rmsnorm_bf16_to_bf16(const __nv_bfloat16* x, const void* weight,
                                   WarpElemDType weight_dtype, bool with_scale, __nv_bfloat16* out,
                                   int64_t rows, int hidden_dim, float eps, cudaStream_t stream,
                                   float weight_offset) noexcept {
    if (x == nullptr || out == nullptr || rows <= 0LL ||
        rows > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) || hidden_dim <= 0 ||
        !std::isfinite(eps) || eps < 0.0F || !std::isfinite(weight_offset)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (with_scale && (weight == nullptr || weight_dtype != WarpElemDType::BF16)) {
        return WARP_ERR_INVALID_ARG;
    }

    const auto* w_bf16 = with_scale ? static_cast<const __nv_bfloat16*>(weight) : nullptr;
    const bool vec_ok = ((hidden_dim % 8) == 0) && is_aligned_16(x) && is_aligned_16(out) &&
                        (w_bf16 == nullptr || is_aligned_16(w_bf16));

    return dispatch_rmsnorm_bf16<false>(x, w_bf16, out, rows, 1, hidden_dim, hidden_dim, hidden_dim,
                                        eps, weight_offset, vec_ok, stream);
}

warp_status_t rmsnorm_heads_bf16_to_bf16(const __nv_bfloat16* x, const void* weight,
                                         WarpElemDType weight_dtype, bool with_scale,
                                         __nv_bfloat16* out, int64_t rows, int n_heads,
                                         int head_dim, int64_t in_row_stride,
                                         int64_t out_row_stride, float eps, cudaStream_t stream,
                                         float weight_offset) noexcept {
    constexpr int64_t kMaxGridRows = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    if (x == nullptr || out == nullptr || rows <= 0LL || n_heads <= 0 || head_dim <= 0 ||
        rows > (kMaxGridRows / static_cast<int64_t>(n_heads)) || !std::isfinite(eps) ||
        eps < 0.0F || !std::isfinite(weight_offset)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (with_scale && (weight == nullptr || weight_dtype != WarpElemDType::BF16)) {
        return WARP_ERR_INVALID_ARG;
    }

    const int64_t min_row_stride = static_cast<int64_t>(n_heads) * static_cast<int64_t>(head_dim);
    if (in_row_stride < min_row_stride || out_row_stride < min_row_stride) {
        return WARP_ERR_INVALID_ARG;
    }

    const int64_t total_heads = rows * static_cast<int64_t>(n_heads);
    if (in_row_stride == min_row_stride && out_row_stride == min_row_stride) {
        return rmsnorm_bf16_to_bf16(x, weight, weight_dtype, with_scale, out, total_heads, head_dim,
                                    eps, stream, weight_offset);
    }

    const auto* w_bf16 = with_scale ? static_cast<const __nv_bfloat16*>(weight) : nullptr;
    const bool vec_ok = ((head_dim % 8) == 0) && ((in_row_stride % 8LL) == 0LL) &&
                        ((out_row_stride % 8LL) == 0LL) && is_aligned_16(x) && is_aligned_16(out) &&
                        (w_bf16 == nullptr || is_aligned_16(w_bf16));

    return dispatch_rmsnorm_bf16<true>(x, w_bf16, out, total_heads, n_heads, head_dim,
                                       in_row_stride, out_row_stride, eps, weight_offset, vec_ok,
                                       stream);
}

} // namespace warp::kernels
