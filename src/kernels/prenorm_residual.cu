#include "warp/kernels/elementwise.hpp"

#include "warp/kernels/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

namespace warp::kernels {
namespace {

inline constexpr int kBlockThreads = 256;
inline constexpr int kDualProjThreads = 128;
inline constexpr int kWarpSize = 32;
inline constexpr int kCachedMaxHidden = 4096;
inline constexpr int kMaxCachedChunks = 2; // 2 * 8 elements * 256 threads = 4096
inline constexpr uint32_t kMaxGridY = 65535U;
inline constexpr uint64_t kMaxGridBlocks = 65535ULL;
inline constexpr int64_t kMaxGridRows = static_cast<int64_t>(std::numeric_limits<int32_t>::max());

inline constexpr int kMmaSmallMTile = 16;
inline constexpr int kMmaSmallNTileAb = 8;
inline constexpr int kMmaLargeMTile = 32;
inline constexpr int kMmaLargeNTileAb = 32;
inline constexpr int kMmaKChunk = 64;
inline constexpr int kMmaStages = 3;
inline constexpr int64_t kMmaSmallMinRows = 16LL;
inline constexpr int64_t kMmaLargeMinRows = 512LL;

struct Float8 {
    float4 lo;
    float4 hi;
};

[[nodiscard]] bool is_aligned(const void* ptr, size_t align) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & (align - 1U)) == 0U;
}

[[nodiscard]] bool is_aligned_16(const void* ptr) noexcept {
    return is_aligned(ptr, 16U);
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

__device__ __forceinline__ __nv_bfloat16 bf16_zero() noexcept {
    __nv_bfloat16_raw raw{};
    raw.x = 0U;
    return __nv_bfloat16(raw);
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

__device__ __forceinline__ float sum_sq_f8(Float8 v) noexcept {
    return sum_sq_f4(v.lo) + sum_sq_f4(v.hi);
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

__device__ __forceinline__ uint32_t add_bf16x2_bits(uint32_t x_bits, uint32_t b_bits) noexcept {
    const float2 xf = bf16x2_bits_to_f32x2(x_bits);
    const float2 bf = bf16x2_bits_to_f32x2(b_bits);
    return f32x2_to_bf16x2_bits(xf.x + bf.x, xf.y + bf.y);
}

__device__ __forceinline__ uint4 add_bf16_u4(uint4 xv, uint4 bv) noexcept {
    return make_uint4(add_bf16x2_bits(xv.x, bv.x), add_bf16x2_bits(xv.y, bv.y),
                      add_bf16x2_bits(xv.z, bv.z), add_bf16x2_bits(xv.w, bv.w));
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

template <typename ResT>
using ResCacheT = std::conditional_t<sizeof(ResT) == sizeof(__nv_bfloat16), uint4, Float8>;

template <typename ResT>
__device__ __forceinline__ ResCacheT<ResT>
add_and_store_res8(ResT* x_row, const __nv_bfloat16* b_row, int idx) noexcept {
    const uint4 bv = reinterpret_cast<const uint4*>(b_row)[idx];
    if constexpr (sizeof(ResT) == sizeof(__nv_bfloat16)) {
        auto* x_u4 = reinterpret_cast<uint4*>(x_row);
        const uint4 updated = add_bf16_u4(x_u4[idx], bv);
        x_u4[idx] = updated;
        return updated;
    } else {
        auto* x_f4 = reinterpret_cast<float4*>(x_row);
        float4 lo = x_f4[idx * 2];
        const float2 b0 = bf16x2_bits_to_f32x2(bv.x);
        const float2 b1 = bf16x2_bits_to_f32x2(bv.y);
        lo.x += b0.x;
        lo.y += b0.y;
        lo.z += b1.x;
        lo.w += b1.y;
        x_f4[idx * 2] = lo;

        float4 hi = x_f4[(idx * 2) + 1];
        const float2 b2 = bf16x2_bits_to_f32x2(bv.z);
        const float2 b3 = bf16x2_bits_to_f32x2(bv.w);
        hi.x += b2.x;
        hi.y += b2.y;
        hi.z += b3.x;
        hi.w += b3.y;
        x_f4[(idx * 2) + 1] = hi;
        return {lo, hi};
    }
}

template <typename ResT>
__device__ __forceinline__ ResCacheT<ResT> load_res8(const ResT* x_row, int idx) noexcept {
    if constexpr (sizeof(ResT) == sizeof(__nv_bfloat16)) {
        return reinterpret_cast<const uint4*>(x_row)[idx];
    } else {
        const auto* x_f4 = reinterpret_cast<const float4*>(x_row);
        return {x_f4[idx * 2], x_f4[(idx * 2) + 1]};
    }
}

template <typename ResT> __device__ __forceinline__ float sum_sq_res8(ResCacheT<ResT> v) noexcept {
    if constexpr (sizeof(ResT) == sizeof(__nv_bfloat16)) {
        return sum_sq_bf16_u4(v);
    } else {
        return sum_sq_f8(v);
    }
}

template <typename ResT>
__device__ __forceinline__ uint4 norm_pack_res8(ResCacheT<ResT> v, float inv_rms,
                                                const uint4* w_vec, int idx,
                                                float weight_offset) noexcept {
    if constexpr (sizeof(ResT) == sizeof(__nv_bfloat16)) {
        return norm_scale_pack_bf16_u4(v, inv_rms, w_vec, idx, weight_offset);
    } else {
        return norm_scale_pack_f4x2(v.lo, v.hi, inv_rms, w_vec, idx, weight_offset);
    }
}

__device__ __forceinline__ void cp_async_ca16(void* smem, const void* gmem) noexcept {
    const auto s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem) : "memory");
}

__device__ __forceinline__ void cp_async_cg16(void* smem, const void* gmem) noexcept {
    const auto s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem) : "memory");
}

__device__ __forceinline__ void cp_commit() noexcept {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int kWaitGroups> __device__ __forceinline__ void cp_wait() noexcept {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(kWaitGroups) : "memory");
}

__device__ __forceinline__ void mma_m16n8k16_bf16(float (&d)[4], uint32_t a0, uint32_t a1,
                                                  uint32_t a2, uint32_t a3, uint32_t b0,
                                                  uint32_t b1, const float (&c)[4]) noexcept {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c[0]), "f"(c[1]),
                   "f"(c[2]), "f"(c[3]));
}

__device__ __forceinline__ float dot_bf16_u4(uint4 a, uint4 b) noexcept {
    const float2 a0 = bf16x2_bits_to_f32x2(a.x);
    const float2 b0 = bf16x2_bits_to_f32x2(b.x);
    const float2 a1 = bf16x2_bits_to_f32x2(a.y);
    const float2 b1 = bf16x2_bits_to_f32x2(b.y);
    const float2 a2 = bf16x2_bits_to_f32x2(a.z);
    const float2 b2 = bf16x2_bits_to_f32x2(b.z);
    const float2 a3 = bf16x2_bits_to_f32x2(a.w);
    const float2 b3 = bf16x2_bits_to_f32x2(b.w);
    return fmaf(
        a0.x, b0.x,
        fmaf(a0.y, b0.y,
             fmaf(a1.x, b1.x,
                  fmaf(a1.y, b1.y,
                       fmaf(a2.x, b2.x, fmaf(a2.y, b2.y, fmaf(a3.x, b3.x, a3.y * b3.y)))))));
}

// =========================================================================
// 1. Unscaled Row Gather (BF16 / FP32)
// =========================================================================

template <typename ElemT, typename VecT, int kVecElems>
__global__ void __launch_bounds__(kBlockThreads)
    gather_rows_vec_kernel(const ElemT* src, const int32_t* indices, ElemT* dst, int hidden_dim,
                           int64_t src_rows) {
    pdl_wait();

    const auto out_row = static_cast<size_t>(blockIdx.x);
    const auto hd = static_cast<size_t>(hidden_dim);
    const int64_t n_vecs = static_cast<int64_t>(hidden_dim) / kVecElems;
    const int32_t src_idx = indices[out_row];
    auto* dst_vec = reinterpret_cast<VecT*>(dst + (out_row * hd));
    const int64_t stride = static_cast<int64_t>(gridDim.y) * kBlockThreads;

    if (src_idx < 0 || static_cast<int64_t>(src_idx) >= src_rows) {
        const VecT zero{};
        for (int64_t idx = (static_cast<int64_t>(blockIdx.y) * kBlockThreads) + threadIdx.x;
             idx < n_vecs; idx += stride) {
            dst_vec[idx] = zero;
        }
    } else {
        const auto* src_vec =
            reinterpret_cast<const VecT*>(src + (static_cast<size_t>(src_idx) * hd));
        for (int64_t idx = (static_cast<int64_t>(blockIdx.y) * kBlockThreads) + threadIdx.x;
             idx < n_vecs; idx += stride) {
            dst_vec[idx] = src_vec[idx];
        }
    }

    pdl_launch_dependents();
}

template <typename ElemT> __device__ __forceinline__ ElemT elem_zero() noexcept {
    if constexpr (sizeof(ElemT) == sizeof(__nv_bfloat16)) {
        return bf16_zero();
    } else {
        return 0.0F;
    }
}

template <typename ResT>
__device__ __forceinline__ float load_res1(const ResT* x_row, int idx) noexcept {
    if constexpr (sizeof(ResT) == sizeof(__nv_bfloat16)) {
        return __bfloat162float(x_row[idx]);
    } else {
        return x_row[idx];
    }
}

template <typename ElemT>
__global__ void __launch_bounds__(kBlockThreads)
    gather_rows_scalar_kernel(const ElemT* src, const int32_t* indices, ElemT* dst, int hidden_dim,
                              int64_t src_rows) {
    pdl_wait();

    const auto out_row = static_cast<size_t>(blockIdx.x);
    const auto hd = static_cast<size_t>(hidden_dim);
    const auto hd_i64 = static_cast<int64_t>(hidden_dim);
    const int32_t src_idx = indices[out_row];
    ElemT* dst_row = dst + (out_row * hd);
    const int64_t stride = static_cast<int64_t>(gridDim.y) * kBlockThreads;

    if (src_idx < 0 || static_cast<int64_t>(src_idx) >= src_rows) {
        const ElemT zero = elem_zero<ElemT>();
        for (int64_t i = (static_cast<int64_t>(blockIdx.y) * kBlockThreads) + threadIdx.x;
             i < hd_i64; i += stride) {
            dst_row[i] = zero;
        }
    } else {
        const ElemT* src_row = src + (static_cast<size_t>(src_idx) * hd);
        for (int64_t i = (static_cast<int64_t>(blockIdx.y) * kBlockThreads) + threadIdx.x;
             i < hd_i64; i += stride) {
            dst_row[i] = src_row[i];
        }
    }

    pdl_launch_dependents();
}

template <typename ElemT, typename VecT, int kVecElems>
[[nodiscard]] warp_status_t dispatch_gather_rows(const ElemT* src, const int32_t* indices,
                                                 ElemT* dst, int64_t num_indices, int hidden_dim,
                                                 int64_t src_rows, cudaStream_t stream) noexcept {
    if (src == nullptr || indices == nullptr || dst == nullptr || num_indices <= 0LL ||
        num_indices > kMaxGridRows || hidden_dim <= 0 || src_rows <= 0LL ||
        !is_aligned(src, alignof(ElemT)) || !is_aligned(dst, alignof(ElemT)) ||
        !is_aligned(indices, alignof(int32_t))) {
        return WARP_ERR_INVALID_ARG;
    }

    const auto hd_i64 = static_cast<int64_t>(hidden_dim);
    const bool vec_ok = ((hidden_dim % kVecElems) == 0) && is_aligned_16(src) && is_aligned_16(dst);
    if (vec_ok) {
        const int64_t n_vecs = hd_i64 / kVecElems;
        const int64_t num_blocks_y = ((n_vecs - 1LL) / kBlockThreads) + 1LL;
        const auto blocks_y =
            static_cast<uint32_t>(std::min<int64_t>(static_cast<int64_t>(kMaxGridY), num_blocks_y));
        const dim3 grid(static_cast<uint32_t>(num_indices), blocks_y);
        return launch_pdl(gather_rows_vec_kernel<ElemT, VecT, kVecElems>, grid, dim3(kBlockThreads),
                          0U, stream, src, indices, dst, hidden_dim, src_rows);
    }

    const int64_t num_blocks_y = ((hd_i64 - 1LL) / kBlockThreads) + 1LL;
    const auto blocks_y =
        static_cast<uint32_t>(std::min<int64_t>(static_cast<int64_t>(kMaxGridY), num_blocks_y));
    const dim3 grid(static_cast<uint32_t>(num_indices), blocks_y);
    return launch_pdl(gather_rows_scalar_kernel<ElemT>, grid, dim3(kBlockThreads), 0U, stream, src,
                      indices, dst, hidden_dim, src_rows);
}

// =========================================================================
// 2. Plain In-Place Pre-Norm Residual Add (BF16 / FP32)
// =========================================================================

template <typename ResT>
__global__ void __launch_bounds__(kBlockThreads)
    residual_add_vec_kernel(ResT* x_residual, const __nv_bfloat16* branch_out, uint64_t n_vecs) {
    pdl_wait();

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(kBlockThreads);
    const auto* b_u4 = reinterpret_cast<const uint4*>(branch_out);

    for (uint64_t idx = (static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(kBlockThreads)) +
                        static_cast<uint64_t>(threadIdx.x);
         idx < n_vecs; idx += stride) {
        const uint4 bv = b_u4[idx];
        if constexpr (sizeof(ResT) == sizeof(__nv_bfloat16)) {
            auto* x_u4 = reinterpret_cast<uint4*>(x_residual);
            x_u4[idx] = add_bf16_u4(x_u4[idx], bv);
        } else {
            auto* x_f4 = reinterpret_cast<float4*>(x_residual);
            float4 lo = x_f4[idx * 2ULL];
            const float2 b0 = bf16x2_bits_to_f32x2(bv.x);
            const float2 b1 = bf16x2_bits_to_f32x2(bv.y);
            lo.x += b0.x;
            lo.y += b0.y;
            lo.z += b1.x;
            lo.w += b1.y;
            x_f4[idx * 2ULL] = lo;

            float4 hi = x_f4[(idx * 2ULL) + 1ULL];
            const float2 b2 = bf16x2_bits_to_f32x2(bv.z);
            const float2 b3 = bf16x2_bits_to_f32x2(bv.w);
            hi.x += b2.x;
            hi.y += b2.y;
            hi.z += b3.x;
            hi.w += b3.y;
            x_f4[(idx * 2ULL) + 1ULL] = hi;
        }
    }

    pdl_launch_dependents();
}

template <typename ResT>
__global__ void __launch_bounds__(kBlockThreads)
    residual_add_scalar_kernel(ResT* x_residual, const __nv_bfloat16* branch_out, uint64_t total) {
    pdl_wait();

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(kBlockThreads);
    for (uint64_t i = (static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(kBlockThreads)) +
                      static_cast<uint64_t>(threadIdx.x);
         i < total; i += stride) {
        const float b = __bfloat162float(branch_out[i]);
        if constexpr (sizeof(ResT) == sizeof(__nv_bfloat16)) {
            x_residual[i] = __float2bfloat16_rn(__bfloat162float(x_residual[i]) + b);
        } else {
            x_residual[i] += b;
        }
    }

    pdl_launch_dependents();
}

template <typename ResT>
[[nodiscard]] warp_status_t dispatch_residual_add(ResT* x_residual, const __nv_bfloat16* branch_out,
                                                  int64_t rows, int hidden_dim,
                                                  cudaStream_t stream) noexcept {
    if (x_residual == nullptr || branch_out == nullptr || rows <= 0LL || rows > kMaxGridRows ||
        hidden_dim <= 0 || !is_aligned(x_residual, alignof(ResT)) ||
        !is_aligned(branch_out, alignof(__nv_bfloat16))) {
        return WARP_ERR_INVALID_ARG;
    }

    const uint64_t total = static_cast<uint64_t>(rows) * static_cast<uint64_t>(hidden_dim);
    const bool vec_ok =
        ((total % 8ULL) == 0ULL) && is_aligned_16(x_residual) && is_aligned_16(branch_out);
    if (vec_ok) {
        const uint64_t n_vecs = total / 8ULL;
        const auto blocks = static_cast<uint32_t>(std::min<uint64_t>(
            kMaxGridBlocks, (n_vecs + static_cast<uint64_t>(kBlockThreads) - 1ULL) /
                                static_cast<uint64_t>(kBlockThreads)));
        return launch_pdl(residual_add_vec_kernel<ResT>, dim3(blocks), dim3(kBlockThreads), 0U,
                          stream, x_residual, branch_out, n_vecs);
    }

    const auto blocks = static_cast<uint32_t>(
        std::min<uint64_t>(kMaxGridBlocks, (total + static_cast<uint64_t>(kBlockThreads) - 1ULL) /
                                               static_cast<uint64_t>(kBlockThreads)));
    return launch_pdl(residual_add_scalar_kernel<ResT>, dim3(blocks), dim3(kBlockThreads), 0U,
                      stream, x_residual, branch_out, total);
}

// =========================================================================
// 3. Fused Pre-Norm Residual Add + RMSNorm (BF16 / FP32 residual)
// =========================================================================

template <typename ResT>
__global__ void __launch_bounds__(kBlockThreads)
    residual_add_prenorm_cached_kernel(ResT* x_residual, const __nv_bfloat16* branch_out,
                                       const __nv_bfloat16* next_norm_w, __nv_bfloat16* next_out,
                                       int hidden_dim, float eps, float weight_offset) {
    pdl_wait();

    const auto row = static_cast<size_t>(blockIdx.x);
    const size_t row_off = row * static_cast<size_t>(hidden_dim);
    const int n_vecs = hidden_dim / 8;
    ResT* x_row = x_residual + row_off;
    const __nv_bfloat16* b_row = branch_out + row_off;
    const auto* w_u4 = reinterpret_cast<const uint4*>(next_norm_w);
    auto* out_u4 = reinterpret_cast<uint4*>(next_out + row_off);

    ResCacheT<ResT> cache[kMaxCachedChunks];
    float ss = 0.0F;
#pragma unroll
    for (int c = 0; c < kMaxCachedChunks; ++c) {
        const int idx = (c * kBlockThreads) + static_cast<int>(threadIdx.x);
        if (idx < n_vecs) {
            cache[c] = add_and_store_res8(x_row, b_row, idx);
            ss += sum_sq_res8<ResT>(cache[c]);
        }
    }

    const float total_ss = block_sum<kBlockThreads>(ss);
    const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(hidden_dim)) + eps);

#pragma unroll
    for (int c = 0; c < kMaxCachedChunks; ++c) {
        const int idx = (c * kBlockThreads) + static_cast<int>(threadIdx.x);
        if (idx < n_vecs) {
            out_u4[idx] = norm_pack_res8<ResT>(cache[c], inv_rms, w_u4, idx, weight_offset);
        }
    }

    pdl_launch_dependents();
}

template <typename ResT>
__global__ void __launch_bounds__(kBlockThreads)
    residual_add_prenorm_vec_kernel(ResT* x_residual, const __nv_bfloat16* branch_out,
                                    const __nv_bfloat16* next_norm_w, __nv_bfloat16* next_out,
                                    int hidden_dim, float eps, float weight_offset) {
    pdl_wait();

    const auto row = static_cast<size_t>(blockIdx.x);
    const size_t row_off = row * static_cast<size_t>(hidden_dim);
    const int n_vecs = hidden_dim / 8;
    ResT* x_row = x_residual + row_off;
    const __nv_bfloat16* b_row = branch_out + row_off;
    const auto* w_u4 = reinterpret_cast<const uint4*>(next_norm_w);
    auto* out_u4 = reinterpret_cast<uint4*>(next_out + row_off);

    float ss = 0.0F;
    for (int idx = static_cast<int>(threadIdx.x); idx < n_vecs; idx += kBlockThreads) {
        const ResCacheT<ResT> updated = add_and_store_res8(x_row, b_row, idx);
        ss += sum_sq_res8<ResT>(updated);
    }

    const float total_ss = block_sum<kBlockThreads>(ss);
    const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(hidden_dim)) + eps);

    for (int idx = static_cast<int>(threadIdx.x); idx < n_vecs; idx += kBlockThreads) {
        out_u4[idx] =
            norm_pack_res8<ResT>(load_res8(x_row, idx), inv_rms, w_u4, idx, weight_offset);
    }

    pdl_launch_dependents();
}

template <typename ResT>
__global__ void __launch_bounds__(kBlockThreads)
    residual_add_prenorm_scalar_kernel(ResT* x_residual, const __nv_bfloat16* branch_out,
                                       const __nv_bfloat16* next_norm_w, __nv_bfloat16* next_out,
                                       int hidden_dim, float eps, float weight_offset) {
    pdl_wait();

    const auto row = static_cast<size_t>(blockIdx.x);
    const size_t row_off = row * static_cast<size_t>(hidden_dim);
    ResT* x_row = x_residual + row_off;
    const __nv_bfloat16* b_row = branch_out + row_off;
    __nv_bfloat16* out_row = next_out + row_off;

    float ss = 0.0F;
    for (int i = static_cast<int>(threadIdx.x); i < hidden_dim; i += kBlockThreads) {
        const float b = __bfloat162float(b_row[i]);
        float h = 0.0F;
        if constexpr (sizeof(ResT) == sizeof(__nv_bfloat16)) {
            const __nv_bfloat16 q = __float2bfloat16_rn(__bfloat162float(x_row[i]) + b);
            x_row[i] = q;
            h = __bfloat162float(q);
        } else {
            h = x_row[i] + b;
            x_row[i] = h;
        }
        ss = fmaf(h, h, ss);
    }

    const float total_ss = block_sum<kBlockThreads>(ss);
    const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(hidden_dim)) + eps);

    for (int i = static_cast<int>(threadIdx.x); i < hidden_dim; i += kBlockThreads) {
        float v = load_res1(x_row, i) * inv_rms;
        if (next_norm_w != nullptr) {
            v *= apply_weight_offset(__bfloat162float(next_norm_w[i]), weight_offset);
        }
        out_row[i] = __float2bfloat16_rn(v);
    }

    pdl_launch_dependents();
}

template <typename ResT>
[[nodiscard]] warp_status_t
dispatch_residual_add_prenorm(ResT* x_residual, const __nv_bfloat16* branch_out,
                              const void* next_norm_w, WarpElemDType w_dtype,
                              __nv_bfloat16* next_out, int64_t rows, int hidden_dim, float eps,
                              cudaStream_t stream, float weight_offset) noexcept {
    if (x_residual == nullptr || branch_out == nullptr || next_out == nullptr || rows <= 0LL ||
        rows > kMaxGridRows || hidden_dim <= 0 || !std::isfinite(eps) || eps < 0.0F ||
        !std::isfinite(weight_offset) || !is_aligned(x_residual, alignof(ResT)) ||
        !is_aligned(branch_out, alignof(__nv_bfloat16)) ||
        !is_aligned(next_out, alignof(__nv_bfloat16))) {
        return WARP_ERR_INVALID_ARG;
    }
    if (next_norm_w != nullptr &&
        (w_dtype != WarpElemDType::BF16 || !is_aligned(next_norm_w, alignof(__nv_bfloat16)))) {
        return WARP_ERR_INVALID_ARG;
    }

    const auto* w_bf16 = static_cast<const __nv_bfloat16*>(next_norm_w);
    const dim3 grid(static_cast<uint32_t>(rows));
    const dim3 block(kBlockThreads);
    const bool vec_ok = ((hidden_dim % 8) == 0) && is_aligned_16(x_residual) &&
                        is_aligned_16(branch_out) && is_aligned_16(next_out) &&
                        (w_bf16 == nullptr || is_aligned_16(w_bf16));

    if (vec_ok && hidden_dim <= kCachedMaxHidden) {
        return launch_pdl(residual_add_prenorm_cached_kernel<ResT>, grid, block, 0U, stream,
                          x_residual, branch_out, w_bf16, next_out, hidden_dim, eps, weight_offset);
    }
    if (vec_ok) {
        return launch_pdl(residual_add_prenorm_vec_kernel<ResT>, grid, block, 0U, stream,
                          x_residual, branch_out, w_bf16, next_out, hidden_dim, eps, weight_offset);
    }
    return launch_pdl(residual_add_prenorm_scalar_kernel<ResT>, grid, block, 0U, stream, x_residual,
                      branch_out, w_bf16, next_out, hidden_dim, eps, weight_offset);
}

// =========================================================================
// 4. Fused Narrow-Output BF16 Dual Projection with Split Contiguous Outputs
// =========================================================================

// Regime 1 (16 <= rows < 512): M=16, N_ab=8 (16 total N: 8 of w_a + 8 of w_b), K_chunk=64,
// 4 warps cooperating along K (zero sync inside K-step, 12 KiB static SMEM, bank-conflict-free
// XOR swizzle, deterministic 4-warp SMEM reduction).
__global__ void __launch_bounds__(kDualProjThreads, 4)
    bf16_dual_proj_mma_small_kernel(const __nv_bfloat16* x, const __nv_bfloat16* w_a,
                                    const __nv_bfloat16* w_b, __nv_bfloat16* out_a,
                                    __nv_bfloat16* out_b, int64_t rows, int out_dim, int k_dim) {
    pdl_wait();

    constexpr int kChunksPerRow = kMmaKChunk / 8; // 8 chunks of 16 B (8 BF16)
    constexpr int kABytes = kMmaSmallMTile * kMmaKChunk * 2;
    constexpr int kBBytes = kMmaSmallNTileAb * kMmaKChunk * 2;
    constexpr int kStageBytes = kABytes + (2 * kBBytes); // 4096 B per stage
    constexpr int kRedBytes = 4 * 2 * kMmaSmallMTile * kMmaSmallNTileAb * 4;
    static_assert((kMmaStages * kStageBytes) >= kRedBytes);

    alignas(16) __shared__ uint8_t smem[kMmaStages * kStageBytes];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int c = lane & 3;

    const int64_t m_base = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(kMmaSmallMTile);
    const int n_tiles = ((out_dim - 1) / kMmaSmallNTileAb) + 1;
    const int n_steps = ((k_dim - 1) / kMmaKChunk) + 1;

    const int a_r = tid >> 3;
    const int a_q = tid & 7;
    const int a_qs = a_q ^ ((a_r & 3) << 1);
    const int a_off_bytes = ((a_r * kChunksPerRow) + a_qs) * 16;

    const int b_sel = tid >> 6; // 0 -> w_a (threads 0..63), 1 -> w_b (threads 64..127)
    const int b_p = tid & 63;
    const int b_r = b_p >> 3;
    const int b_q = b_p & 7;
    const int b_qs = b_q ^ ((b_r & 3) << 1);
    const int b_off_bytes = kABytes + (b_sel * kBBytes) + (((b_r * kChunksPerRow) + b_qs) * 16);

    const int q_load = (warp * 2) + (c >> 1);
    const int half_off = (c & 1) * 8;
    const int qs_load = q_load ^ ((g & 3) << 1);
    const int a_lds0 = (((g * kChunksPerRow) + qs_load) * 16) + half_off;
    const int a_lds1 = ((((g + 8) * kChunksPerRow) + qs_load) * 16) + half_off;
    const int ba_lds = kABytes + (((g * kChunksPerRow) + qs_load) * 16) + half_off;
    const int bb_lds = kABytes + kBBytes + (((g * kChunksPerRow) + qs_load) * 16) + half_off;

    for (int n_tile = static_cast<int>(blockIdx.y); n_tile < n_tiles;
         n_tile += static_cast<int>(gridDim.y)) {
        const int n_base = n_tile * kMmaSmallNTileAb;
        const __nv_bfloat16* w_src = (b_sel == 0) ? w_a : w_b;

        auto issue_stage = [&](int s_idx, int st) {
            uint8_t* st_ptr = smem + (st * kStageBytes);
            const int k_base = s_idx * kMmaKChunk;

            const int a_k = k_base + (a_q * 8);
            const int64_t a_row = m_base + static_cast<int64_t>(a_r);
            if (a_row < rows && a_k < k_dim) {
                cp_async_ca16(st_ptr + a_off_bytes,
                              x + (static_cast<size_t>(a_row) * static_cast<size_t>(k_dim)) +
                                  static_cast<size_t>(a_k));
            } else {
                *reinterpret_cast<uint4*>(st_ptr + a_off_bytes) = make_uint4(0U, 0U, 0U, 0U);
            }

            const int b_k = k_base + (b_q * 8);
            const int b_row = n_base + b_r;
            if (b_row < out_dim && b_k < k_dim) {
                cp_async_cg16(st_ptr + b_off_bytes,
                              w_src + (static_cast<size_t>(b_row) * static_cast<size_t>(k_dim)) +
                                  static_cast<size_t>(b_k));
            } else {
                *reinterpret_cast<uint4*>(st_ptr + b_off_bytes) = make_uint4(0U, 0U, 0U, 0U);
            }

            cp_commit();
        };

#pragma unroll
        for (int s = 0; s < kMmaStages - 1; ++s) {
            if (s < n_steps) {
                issue_stage(s, s);
            } else {
                cp_commit();
            }
        }

        float acc_a[4] = {0.0F, 0.0F, 0.0F, 0.0F};
        float acc_b[4] = {0.0F, 0.0F, 0.0F, 0.0F};

        for (int s_idx = 0; s_idx < n_steps; ++s_idx) {
            const int next_s = s_idx + kMmaStages - 1;
            if (next_s < n_steps) {
                issue_stage(next_s, next_s % kMmaStages);
            } else {
                cp_commit();
            }
            cp_wait<kMmaStages - 1>();
            __syncthreads();

            const uint8_t* st_ptr = smem + ((s_idx % kMmaStages) * kStageBytes);
            const uint2 a0 = *reinterpret_cast<const uint2*>(st_ptr + a_lds0);
            const uint2 a1 = *reinterpret_cast<const uint2*>(st_ptr + a_lds1);
            const uint2 ba = *reinterpret_cast<const uint2*>(st_ptr + ba_lds);
            const uint2 bb = *reinterpret_cast<const uint2*>(st_ptr + bb_lds);

            mma_m16n8k16_bf16(acc_a, a0.x, a1.x, a0.y, a1.y, ba.x, ba.y, acc_a);
            mma_m16n8k16_bf16(acc_b, a0.x, a1.x, a0.y, a1.y, bb.x, bb.y, acc_b);
            __syncthreads();
        }
        cp_wait<0>();

        auto* red = reinterpret_cast<float*>(smem);
        const int warp_off = warp * 256;
        const int r0_off = (g * 8) + (c * 2);
        const int r1_off = ((g + 8) * 8) + (c * 2);
        red[warp_off + r0_off] = acc_a[0];
        red[warp_off + r0_off + 1] = acc_a[1];
        red[warp_off + r1_off] = acc_a[2];
        red[warp_off + r1_off + 1] = acc_a[3];
        red[warp_off + 128 + r0_off] = acc_b[0];
        red[warp_off + 128 + r0_off + 1] = acc_b[1];
        red[warp_off + 128 + r1_off] = acc_b[2];
        red[warp_off + 128 + r1_off + 1] = acc_b[3];
        __syncthreads();

        const int out_r = tid >> 3;
        const int out_c = tid & 7;
        const int64_t m_global = m_base + static_cast<int64_t>(out_r);
        const int n_global = n_base + out_c;
        if (m_global < rows && n_global < out_dim) {
            const float sum_a = ((red[tid] + red[256 + tid]) + red[512 + tid]) + red[768 + tid];
            const float sum_b = ((red[128 + tid] + red[256 + 128 + tid]) + red[512 + 128 + tid]) +
                                red[768 + 128 + tid];
            const size_t out_off = (static_cast<size_t>(m_global) * static_cast<size_t>(out_dim)) +
                                   static_cast<size_t>(n_global);
            out_a[out_off] = __float2bfloat16_rn(sum_a);
            out_b[out_off] = __float2bfloat16_rn(sum_b);
        }
        __syncthreads();
    }

    pdl_launch_dependents();
}

// Regime 2 (rows >= 512): M=32, N_ab=32 (64 total N: 32 of w_a + 32 of w_b), K_chunk=64,
// 4 warps partitioned across N (reads x once per 32+32 output cols, 36 KiB static SMEM, zero
// epilogue reduction).
__global__ void __launch_bounds__(kDualProjThreads, 2)
    bf16_dual_proj_mma_large_kernel(const __nv_bfloat16* x, const __nv_bfloat16* w_a,
                                    const __nv_bfloat16* w_b, __nv_bfloat16* out_a,
                                    __nv_bfloat16* out_b, int64_t rows, int out_dim, int k_dim) {
    pdl_wait();

    constexpr int kChunksPerRow = kMmaKChunk / 8; // 8 chunks of 16 B
    constexpr int kABytes = kMmaLargeMTile * kMmaKChunk * 2;
    constexpr int kBBytes = kMmaLargeNTileAb * kMmaKChunk * 2;
    constexpr int kStageBytes = kABytes + (2 * kBBytes); // 12288 B per stage

    alignas(16) __shared__ uint8_t smem[kMmaStages * kStageBytes];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int c = lane & 3;

    const int64_t m_base = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(kMmaLargeMTile);
    const int n_tiles = ((out_dim - 1) / kMmaLargeNTileAb) + 1;
    const int n_steps = ((k_dim - 1) / kMmaKChunk) + 1;
    const int half_off = (c & 1) * 8;
    const int b_row_local = (warp * 8) + g;

    for (int n_tile = static_cast<int>(blockIdx.y); n_tile < n_tiles;
         n_tile += static_cast<int>(gridDim.y)) {
        const int n_base = n_tile * kMmaLargeNTileAb;

        auto issue_stage = [&](int s_idx, int st) {
            uint8_t* st_ptr = smem + (st * kStageBytes);
            const int k_base = s_idx * kMmaKChunk;

#pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                const int p = (iter * kDualProjThreads) + tid;
                const int r = p >> 3;
                const int q = p & 7;
                const int qs = q ^ ((r & 3) << 1);
                const int k_off = k_base + (q * 8);
                const int tile_off = ((r * kChunksPerRow) + qs) * 16;

                const int64_t a_row = m_base + static_cast<int64_t>(r);
                if (a_row < rows && k_off < k_dim) {
                    cp_async_ca16(st_ptr + tile_off,
                                  x + (static_cast<size_t>(a_row) * static_cast<size_t>(k_dim)) +
                                      static_cast<size_t>(k_off));
                } else {
                    *reinterpret_cast<uint4*>(st_ptr + tile_off) = make_uint4(0U, 0U, 0U, 0U);
                }

                const int b_row = n_base + r;
                if (b_row < out_dim && k_off < k_dim) {
                    const size_t w_off = (static_cast<size_t>(b_row) * static_cast<size_t>(k_dim)) +
                                         static_cast<size_t>(k_off);
                    cp_async_cg16(st_ptr + kABytes + tile_off, w_a + w_off);
                    cp_async_cg16(st_ptr + kABytes + kBBytes + tile_off, w_b + w_off);
                } else {
                    *reinterpret_cast<uint4*>(st_ptr + kABytes + tile_off) =
                        make_uint4(0U, 0U, 0U, 0U);
                    *reinterpret_cast<uint4*>(st_ptr + kABytes + kBBytes + tile_off) =
                        make_uint4(0U, 0U, 0U, 0U);
                }
            }
            cp_commit();
        };

#pragma unroll
        for (int s = 0; s < kMmaStages - 1; ++s) {
            if (s < n_steps) {
                issue_stage(s, s);
            } else {
                cp_commit();
            }
        }

        float acc_a[2][4] = {{0.0F, 0.0F, 0.0F, 0.0F}, {0.0F, 0.0F, 0.0F, 0.0F}};
        float acc_b[2][4] = {{0.0F, 0.0F, 0.0F, 0.0F}, {0.0F, 0.0F, 0.0F, 0.0F}};

        for (int s_idx = 0; s_idx < n_steps; ++s_idx) {
            const int next_s = s_idx + kMmaStages - 1;
            if (next_s < n_steps) {
                issue_stage(next_s, next_s % kMmaStages);
            } else {
                cp_commit();
            }
            cp_wait<kMmaStages - 1>();
            __syncthreads();

            const uint8_t* st_ptr = smem + ((s_idx % kMmaStages) * kStageBytes);
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int q_load = (ks * 2) + (c >> 1);
                const int qs_load = q_load ^ ((g & 3) << 1);
                const int q_off = (qs_load * 16) + half_off;

                const uint2 a00 =
                    *reinterpret_cast<const uint2*>(st_ptr + (g * kChunksPerRow * 16) + q_off);
                const uint2 a01 = *reinterpret_cast<const uint2*>(
                    st_ptr + ((g + 8) * kChunksPerRow * 16) + q_off);
                const uint2 a10 = *reinterpret_cast<const uint2*>(
                    st_ptr + ((g + 16) * kChunksPerRow * 16) + q_off);
                const uint2 a11 = *reinterpret_cast<const uint2*>(
                    st_ptr + ((g + 24) * kChunksPerRow * 16) + q_off);
                const uint2 ba = *reinterpret_cast<const uint2*>(
                    st_ptr + kABytes + (b_row_local * kChunksPerRow * 16) + q_off);
                const uint2 bb = *reinterpret_cast<const uint2*>(
                    st_ptr + kABytes + kBBytes + (b_row_local * kChunksPerRow * 16) + q_off);

                mma_m16n8k16_bf16(acc_a[0], a00.x, a01.x, a00.y, a01.y, ba.x, ba.y, acc_a[0]);
                mma_m16n8k16_bf16(acc_a[1], a10.x, a11.x, a10.y, a11.y, ba.x, ba.y, acc_a[1]);
                mma_m16n8k16_bf16(acc_b[0], a00.x, a01.x, a00.y, a01.y, bb.x, bb.y, acc_b[0]);
                mma_m16n8k16_bf16(acc_b[1], a10.x, a11.x, a10.y, a11.y, bb.x, bb.y, acc_b[1]);
            }
            __syncthreads();
        }
        cp_wait<0>();

        const int n0 = n_base + (warp * 8) + (c * 2);
        const int n1 = n0 + 1;
#pragma unroll
        for (int ms = 0; ms < 2; ++ms) {
            const int64_t m0 = m_base + static_cast<int64_t>((ms * 16) + g);
            const int64_t m1 = m0 + 8LL;
            if (m0 < rows) {
                const size_t row_off = static_cast<size_t>(m0) * static_cast<size_t>(out_dim);
                if (n0 < out_dim) {
                    out_a[row_off + static_cast<size_t>(n0)] = __float2bfloat16_rn(acc_a[ms][0]);
                    out_b[row_off + static_cast<size_t>(n0)] = __float2bfloat16_rn(acc_b[ms][0]);
                }
                if (n1 < out_dim) {
                    out_a[row_off + static_cast<size_t>(n1)] = __float2bfloat16_rn(acc_a[ms][1]);
                    out_b[row_off + static_cast<size_t>(n1)] = __float2bfloat16_rn(acc_b[ms][1]);
                }
            }
            if (m1 < rows) {
                const size_t row_off = static_cast<size_t>(m1) * static_cast<size_t>(out_dim);
                if (n0 < out_dim) {
                    out_a[row_off + static_cast<size_t>(n0)] = __float2bfloat16_rn(acc_a[ms][2]);
                    out_b[row_off + static_cast<size_t>(n0)] = __float2bfloat16_rn(acc_b[ms][2]);
                }
                if (n1 < out_dim) {
                    out_a[row_off + static_cast<size_t>(n1)] = __float2bfloat16_rn(acc_a[ms][3]);
                    out_b[row_off + static_cast<size_t>(n1)] = __float2bfloat16_rn(acc_b[ms][3]);
                }
            }
        }
        __syncthreads();
    }

    pdl_launch_dependents();
}

// Tiny-M / non-16-aligned K vectorized dual-projection kernel (reads x[row, :] once per (row, col)
// across both w_a[col, :] and w_b[col, :]).
__global__ void __launch_bounds__(kDualProjThreads)
    bf16_dual_proj_vec_kernel(const __nv_bfloat16* x, const __nv_bfloat16* w_a,
                              const __nv_bfloat16* w_b, __nv_bfloat16* out_a, __nv_bfloat16* out_b,
                              int out_dim, int k_dim) {
    pdl_wait();

    const auto row = static_cast<size_t>(blockIdx.x);
    const int n_vecs = k_dim / 8;
    const auto* x_u4 = reinterpret_cast<const uint4*>(x + (row * static_cast<size_t>(k_dim)));

    for (int col = static_cast<int>(blockIdx.y); col < out_dim;
         col += static_cast<int>(gridDim.y)) {
        const size_t w_off = static_cast<size_t>(col) * static_cast<size_t>(k_dim);
        const auto* wa_u4 = reinterpret_cast<const uint4*>(w_a + w_off);
        const auto* wb_u4 = reinterpret_cast<const uint4*>(w_b + w_off);

        float acc_a = 0.0F;
        float acc_b = 0.0F;
        for (int idx = static_cast<int>(threadIdx.x); idx < n_vecs; idx += kDualProjThreads) {
            const uint4 xv = x_u4[idx];
            acc_a += dot_bf16_u4(xv, wa_u4[idx]);
            acc_b += dot_bf16_u4(xv, wb_u4[idx]);
        }

        const float total_a = block_sum<kDualProjThreads>(acc_a);
        const float total_b = block_sum<kDualProjThreads>(acc_b);
        if (threadIdx.x == 0U) {
            const size_t out_off = (row * static_cast<size_t>(out_dim)) + static_cast<size_t>(col);
            out_a[out_off] = __float2bfloat16_rn(total_a);
            out_b[out_off] = __float2bfloat16_rn(total_b);
        }
    }

    pdl_launch_dependents();
}

__global__ void __launch_bounds__(kDualProjThreads)
    bf16_dual_proj_scalar_kernel(const __nv_bfloat16* x, const __nv_bfloat16* w_a,
                                 const __nv_bfloat16* w_b, __nv_bfloat16* out_a,
                                 __nv_bfloat16* out_b, int out_dim, int k_dim) {
    pdl_wait();

    const auto row = static_cast<size_t>(blockIdx.x);
    const __nv_bfloat16* x_row = x + (row * static_cast<size_t>(k_dim));

    for (int col = static_cast<int>(blockIdx.y); col < out_dim;
         col += static_cast<int>(gridDim.y)) {
        const size_t w_off = static_cast<size_t>(col) * static_cast<size_t>(k_dim);
        const __nv_bfloat16* wa_row = w_a + w_off;
        const __nv_bfloat16* wb_row = w_b + w_off;

        float acc_a = 0.0F;
        float acc_b = 0.0F;
        for (int k = static_cast<int>(threadIdx.x); k < k_dim; k += kDualProjThreads) {
            const float xv = __bfloat162float(x_row[k]);
            acc_a = fmaf(xv, __bfloat162float(wa_row[k]), acc_a);
            acc_b = fmaf(xv, __bfloat162float(wb_row[k]), acc_b);
        }

        const float total_a = block_sum<kDualProjThreads>(acc_a);
        const float total_b = block_sum<kDualProjThreads>(acc_b);
        if (threadIdx.x == 0U) {
            const size_t out_off = (row * static_cast<size_t>(out_dim)) + static_cast<size_t>(col);
            out_a[out_off] = __float2bfloat16_rn(total_a);
            out_b[out_off] = __float2bfloat16_rn(total_b);
        }
    }

    pdl_launch_dependents();
}

} // namespace

warp_status_t gather_rows_bf16(const __nv_bfloat16* src, const int32_t* indices, __nv_bfloat16* dst,
                               int64_t num_indices, int hidden_dim, int64_t src_rows,
                               cudaStream_t stream) noexcept {
    return dispatch_gather_rows<__nv_bfloat16, uint4, 8>(src, indices, dst, num_indices, hidden_dim,
                                                         src_rows, stream);
}

warp_status_t gather_rows_f32(const float* src, const int32_t* indices, float* dst,
                              int64_t num_indices, int hidden_dim, int64_t src_rows,
                              cudaStream_t stream) noexcept {
    return dispatch_gather_rows<float, float4, 4>(src, indices, dst, num_indices, hidden_dim,
                                                  src_rows, stream);
}

warp_status_t residual_add_bf16(__nv_bfloat16* x_residual, const __nv_bfloat16* branch_out,
                                int64_t rows, int hidden_dim, cudaStream_t stream) noexcept {
    return dispatch_residual_add(x_residual, branch_out, rows, hidden_dim, stream);
}

warp_status_t residual_add_f32_bf16(float* x_residual, const __nv_bfloat16* branch_out,
                                    int64_t rows, int hidden_dim, cudaStream_t stream) noexcept {
    return dispatch_residual_add(x_residual, branch_out, rows, hidden_dim, stream);
}

warp_status_t residual_add_prenorm_bf16(__nv_bfloat16* x_residual, const __nv_bfloat16* branch_out,
                                        const void* next_norm_w, WarpElemDType w_dtype,
                                        __nv_bfloat16* next_out, int64_t rows, int hidden_dim,
                                        float eps, cudaStream_t stream,
                                        float weight_offset) noexcept {
    return dispatch_residual_add_prenorm(x_residual, branch_out, next_norm_w, w_dtype, next_out,
                                         rows, hidden_dim, eps, stream, weight_offset);
}

warp_status_t residual_add_prenorm_f32(float* x_residual, const __nv_bfloat16* branch_out,
                                       const void* next_norm_w, WarpElemDType w_dtype,
                                       __nv_bfloat16* next_out, int64_t rows, int hidden_dim,
                                       float eps, cudaStream_t stream,
                                       float weight_offset) noexcept {
    return dispatch_residual_add_prenorm(x_residual, branch_out, next_norm_w, w_dtype, next_out,
                                         rows, hidden_dim, eps, stream, weight_offset);
}

warp_status_t bf16_dual_proj_split_out(const __nv_bfloat16* x, const __nv_bfloat16* w_a,
                                       const __nv_bfloat16* w_b, __nv_bfloat16* out_a,
                                       __nv_bfloat16* out_b, int64_t rows, int out_dim, int k_dim,
                                       cudaStream_t stream) noexcept {
    if (x == nullptr || w_a == nullptr || w_b == nullptr || out_a == nullptr || out_b == nullptr ||
        rows <= 0LL || rows > kMaxGridRows || out_dim <= 0 || k_dim <= 0 ||
        !is_aligned(x, alignof(__nv_bfloat16)) || !is_aligned(w_a, alignof(__nv_bfloat16)) ||
        !is_aligned(w_b, alignof(__nv_bfloat16)) || !is_aligned(out_a, alignof(__nv_bfloat16)) ||
        !is_aligned(out_b, alignof(__nv_bfloat16))) {
        return WARP_ERR_INVALID_ARG;
    }

    const bool aligned_inputs = is_aligned_16(x) && is_aligned_16(w_a) && is_aligned_16(w_b);
    if (aligned_inputs && (k_dim % 16) == 0 && rows >= kMmaLargeMinRows) {
        const auto m_tiles = static_cast<uint32_t>((rows + kMmaLargeMTile - 1LL) / kMmaLargeMTile);
        const int n_tiles = ((out_dim - 1) / kMmaLargeNTileAb) + 1;
        const auto grid_y =
            static_cast<uint32_t>(std::min<int>(static_cast<int>(kMaxGridY), n_tiles));
        return launch_pdl(bf16_dual_proj_mma_large_kernel, dim3(m_tiles, grid_y),
                          dim3(kDualProjThreads), 0U, stream, x, w_a, w_b, out_a, out_b, rows,
                          out_dim, k_dim);
    }

    if (aligned_inputs && (k_dim % 16) == 0 && rows >= kMmaSmallMinRows) {
        const auto m_tiles = static_cast<uint32_t>((rows + kMmaSmallMTile - 1LL) / kMmaSmallMTile);
        const int n_tiles = ((out_dim - 1) / kMmaSmallNTileAb) + 1;
        const auto grid_y =
            static_cast<uint32_t>(std::min<int>(static_cast<int>(kMaxGridY), n_tiles));
        return launch_pdl(bf16_dual_proj_mma_small_kernel, dim3(m_tiles, grid_y),
                          dim3(kDualProjThreads), 0U, stream, x, w_a, w_b, out_a, out_b, rows,
                          out_dim, k_dim);
    }

    const auto grid_y = static_cast<uint32_t>(std::min<int>(static_cast<int>(kMaxGridY), out_dim));
    const dim3 grid(static_cast<uint32_t>(rows), grid_y);
    if (aligned_inputs && (k_dim % 8) == 0) {
        return launch_pdl(bf16_dual_proj_vec_kernel, grid, dim3(kDualProjThreads), 0U, stream, x,
                          w_a, w_b, out_a, out_b, out_dim, k_dim);
    }

    return launch_pdl(bf16_dual_proj_scalar_kernel, grid, dim3(kDualProjThreads), 0U, stream, x,
                      w_a, w_b, out_a, out_b, out_dim, k_dim);
}

} // namespace warp::kernels
