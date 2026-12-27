#include "warp/kernels/moe_gemm.hpp"

#include "warp/kernels/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

namespace warp::kernels {
namespace {

inline constexpr int kWarpSize = 32;
inline constexpr int kPrenormThreads = 256;
inline constexpr int kCachedMaxHidden = 4096;
inline constexpr int kMaxCachedChunks = 2; // 2 * 8 elements * 256 threads = 4096
inline constexpr int kTopkWarpsPerBlock = 4;
inline constexpr int kTopkBlockThreads = kWarpSize * kTopkWarpsPerBlock;
inline constexpr int kMaxItemsPerLane = kMoeMaxExperts / kWarpSize; // 256 / 32 = 8
inline constexpr int64_t kMaxGridRows = static_cast<int64_t>(std::numeric_limits<int32_t>::max());

static_assert((kMoeMaxExperts % kWarpSize) == 0);
static_assert(kMoeMaxTopK <= kWarpSize);

[[nodiscard]] bool is_aligned(const void* ptr, size_t align) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & (align - 1U)) == 0U;
}

[[nodiscard]] bool is_aligned_16(const void* ptr) noexcept {
    return is_aligned(ptr, 16U);
}

[[nodiscard]] bool is_valid_scale_dtype(MoeScaleDtype dtype) noexcept {
    return dtype == MoeScaleDtype::BF16 || dtype == MoeScaleDtype::F32;
}

[[nodiscard]] bool is_valid_router_policy(MoeRouterPolicy policy) noexcept {
    return policy == MoeRouterPolicy::PreNormScaledSoftmax ||
           policy == MoeRouterPolicy::SoftmaxTopK;
}

[[nodiscard]] size_t scale_align_bytes(MoeScaleDtype dtype) noexcept {
    return (dtype == MoeScaleDtype::BF16) ? alignof(__nv_bfloat16) : alignof(float);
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

__device__ __forceinline__ float warp_max(float v) noexcept {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFU, v, offset));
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

struct Float8 {
    float4 lo;
    float4 hi;
};

template <typename InputT>
using PrenormCacheT = std::conditional_t<std::is_same_v<InputT, __nv_bfloat16>, uint4, Float8>;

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

template <typename InputT>
__device__ __forceinline__ PrenormCacheT<InputT> load_prenorm_vec8(const InputT* row,
                                                                   int64_t vec_idx) noexcept {
    if constexpr (std::is_same_v<InputT, __nv_bfloat16>) {
        return reinterpret_cast<const uint4*>(row)[vec_idx];
    } else {
        const auto* f4 = reinterpret_cast<const float4*>(row);
        return {f4[vec_idx * 2LL], f4[(vec_idx * 2LL) + 1LL]};
    }
}

template <typename InputT>
__device__ __forceinline__ float sum_sq_prenorm_vec8(PrenormCacheT<InputT> v) noexcept {
    if constexpr (std::is_same_v<InputT, __nv_bfloat16>) {
        return sum_sq_bf16_u4(v);
    } else {
        return sum_sq_f4(v.lo) + sum_sq_f4(v.hi);
    }
}

template <typename InputT>
__device__ __forceinline__ float load_input_scalar_f32(const InputT* row, int64_t idx) noexcept {
    if constexpr (std::is_same_v<InputT, __nv_bfloat16>) {
        return __bfloat162float(row[idx]);
    } else {
        return row[idx];
    }
}

__device__ __forceinline__ float prenorm_combined_scale(float total_ss, int hidden_size,
                                                        float eps) noexcept {
    const float h_f = static_cast<float>(hidden_size);
    const float mean_sq = (total_ss / h_f) + eps;
    return (mean_sq > 0.0F && isfinite(mean_sq)) ? ((1.0F / sqrtf(mean_sq)) * (1.0F / sqrtf(h_f)))
                                                 : 0.0F;
}

__device__ __forceinline__ float load_scale_elem(const void* scale_ptr, MoeScaleDtype dtype,
                                                 int64_t idx) noexcept {
    if (dtype == MoeScaleDtype::BF16) {
        return __bfloat162float(static_cast<const __nv_bfloat16*>(scale_ptr)[idx]);
    }
    return static_cast<const float*>(scale_ptr)[idx];
}

template <MoeScaleDtype kScaleDtype>
__device__ __forceinline__ void load_scale_vec8(const void* scale_ptr, int64_t vec_idx,
                                                float4& s_lo, float4& s_hi) noexcept {
    if constexpr (kScaleDtype == MoeScaleDtype::BF16) {
        const uint4 sv = reinterpret_cast<const uint4*>(scale_ptr)[vec_idx];
        const float2 p0 = bf16x2_bits_to_f32x2(sv.x);
        const float2 p1 = bf16x2_bits_to_f32x2(sv.y);
        const float2 p2 = bf16x2_bits_to_f32x2(sv.z);
        const float2 p3 = bf16x2_bits_to_f32x2(sv.w);
        s_lo = make_float4(p0.x, p0.y, p1.x, p1.y);
        s_hi = make_float4(p2.x, p2.y, p3.x, p3.y);
    } else {
        const auto* sf4 = reinterpret_cast<const float4*>(scale_ptr);
        s_lo = sf4[vec_idx * 2LL];
        s_hi = sf4[(vec_idx * 2LL) + 1LL];
    }
}

template <MoeScaleDtype kScaleDtype>
__device__ __forceinline__ uint4 prenorm_scale_pack_f8(Float8 xv, float combined_scale,
                                                       const void* router_scale,
                                                       int64_t vec_idx) noexcept {
    float4 s_lo{};
    float4 s_hi{};
    load_scale_vec8<kScaleDtype>(router_scale, vec_idx, s_lo, s_hi);

    const float a0 = (xv.lo.x * combined_scale) * s_lo.x;
    const float a1 = (xv.lo.y * combined_scale) * s_lo.y;
    const float a2 = (xv.lo.z * combined_scale) * s_lo.z;
    const float a3 = (xv.lo.w * combined_scale) * s_lo.w;
    const float a4 = (xv.hi.x * combined_scale) * s_hi.x;
    const float a5 = (xv.hi.y * combined_scale) * s_hi.y;
    const float a6 = (xv.hi.z * combined_scale) * s_hi.z;
    const float a7 = (xv.hi.w * combined_scale) * s_hi.w;
    return make_uint4(f32x2_to_bf16x2_bits(a0, a1), f32x2_to_bf16x2_bits(a2, a3),
                      f32x2_to_bf16x2_bits(a4, a5), f32x2_to_bf16x2_bits(a6, a7));
}

template <typename InputT, MoeScaleDtype kScaleDtype>
__device__ __forceinline__ uint4 prenorm_scale_pack_vec8(PrenormCacheT<InputT> xv,
                                                         float combined_scale,
                                                         const void* router_scale,
                                                         int64_t vec_idx) noexcept {
    if constexpr (std::is_same_v<InputT, __nv_bfloat16>) {
        const float2 x0 = bf16x2_bits_to_f32x2(xv.x);
        const float2 x1 = bf16x2_bits_to_f32x2(xv.y);
        const float2 x2 = bf16x2_bits_to_f32x2(xv.z);
        const float2 x3 = bf16x2_bits_to_f32x2(xv.w);
        return prenorm_scale_pack_f8<kScaleDtype>(
            {make_float4(x0.x, x0.y, x1.x, x1.y), make_float4(x2.x, x2.y, x3.x, x3.y)},
            combined_scale, router_scale, vec_idx);
    } else {
        return prenorm_scale_pack_f8<kScaleDtype>(xv, combined_scale, router_scale, vec_idx);
    }
}

template <typename LogitT>
__device__ __forceinline__ float load_logit_f32(const LogitT* row, int e) noexcept {
    if constexpr (sizeof(LogitT) == sizeof(__nv_bfloat16)) {
        return __bfloat162float(row[e]);
    } else {
        return row[e];
    }
}

// Warp-level FP32 softmax over all num_experts <= 256 followed by deterministic top-K selection
// (lowest expert_id tie-break), optional renormalization, and optional per_expert_scale multiply.
template <typename LogitT>
__device__ __forceinline__ void
warp_topk_softmax_epilogue(const LogitT* logits_row, const void* per_expert_scale_opt,
                           MoeScaleDtype per_expert_scale_dtype, int32_t* topk_indices_row,
                           float* topk_weights_row, int num_experts, int top_k,
                           bool renorm) noexcept {
    const int lane = static_cast<int>(threadIdx.x & 31U);
    float vals[kMaxItemsPerLane];
    float local_max = -FLT_MAX;

#pragma unroll
    for (int j = 0; j < kMaxItemsPerLane; ++j) {
        const int e = lane + (j * kWarpSize);
        if (e < num_experts) {
            const float v = load_logit_f32(logits_row, e);
            vals[j] = v;
            local_max = fmaxf(local_max, v);
        } else {
            vals[j] = -FLT_MAX;
        }
    }

    const float row_max = warp_max(local_max);
    float local_sum = 0.0F;
#pragma unroll
    for (int j = 0; j < kMaxItemsPerLane; ++j) {
        const int e = lane + (j * kWarpSize);
        if (e < num_experts) {
            const float ex = expf(vals[j] - row_max);
            vals[j] = ex;
            local_sum += ex;
        } else {
            vals[j] = 0.0F;
        }
    }

    const float sum_exp = warp_sum(local_sum);
    const float inv_sum = (sum_exp > 0.0F && isfinite(sum_exp)) ? (1.0F / sum_exp) : 0.0F;
#pragma unroll
    for (int j = 0; j < kMaxItemsPerLane; ++j) {
        const int e = lane + (j * kWarpSize);
        if (e < num_experts) {
            const float p = vals[j] * inv_sum;
            vals[j] = (p >= 0.0F && isfinite(p)) ? p : 0.0F;
        } else {
            vals[j] = -2.0F;
        }
    }

    int my_sel_id = 0;
    float my_sel_prob = 0.0F;
    for (int k = 0; k < top_k; ++k) {
        float best_v = -2.0F;
        int best_id = kMoeMaxExperts;
#pragma unroll
        for (int j = 0; j < kMaxItemsPerLane; ++j) {
            const int e = lane + (j * kWarpSize);
            if (vals[j] > best_v) {
                best_v = vals[j];
                best_id = e;
            }
        }

#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other_v = __shfl_xor_sync(0xFFFFFFFFU, best_v, offset);
            const int other_id = __shfl_xor_sync(0xFFFFFFFFU, best_id, offset);
            if (other_v > best_v || (other_v == best_v && other_id < best_id)) {
                best_v = other_v;
                best_id = other_id;
            }
        }

        if (lane == k) {
            my_sel_id = best_id;
            my_sel_prob = best_v;
        }

#pragma unroll
        for (int j = 0; j < kMaxItemsPerLane; ++j) {
            const int e = lane + (j * kWarpSize);
            if (e == best_id) {
                vals[j] = -2.0F;
            }
        }
    }

    const float topk_sum = warp_sum((lane < top_k) ? my_sel_prob : 0.0F);
    if (lane < top_k) {
        float w = my_sel_prob;
        if (renorm) {
            w = (topk_sum > 0.0F && isfinite(topk_sum)) ? (w / topk_sum)
                                                        : (1.0F / static_cast<float>(top_k));
        }
        if (per_expert_scale_opt != nullptr) {
            w *= load_scale_elem(per_expert_scale_opt, per_expert_scale_dtype, my_sel_id);
        }
        topk_indices_row[lane] = my_sel_id;
        topk_weights_row[lane] = w;
    }
}

// =========================================================================
// 1. Pre-norm + router_scale + rsqrt(H) -> BF16 (BF16 or FP32 residual)
// =========================================================================

template <typename InputT, MoeScaleDtype kScaleDtype>
__global__ void __launch_bounds__(kPrenormThreads)
    moe_router_prenorm_scale_cached_kernel(const InputT* residual, const void* router_scale,
                                           __nv_bfloat16* out_normed_bf16, int hidden_size,
                                           float eps) {
    pdl_wait();

    const auto row = static_cast<size_t>(blockIdx.x);
    const size_t row_off = row * static_cast<size_t>(hidden_size);
    const int n_vecs = hidden_size / 8;
    const InputT* x_row = residual + row_off;
    auto* out_u4 = reinterpret_cast<uint4*>(out_normed_bf16 + row_off);

    PrenormCacheT<InputT> cache[kMaxCachedChunks];
    float ss = 0.0F;
#pragma unroll
    for (int c = 0; c < kMaxCachedChunks; ++c) {
        const int idx = (c * kPrenormThreads) + static_cast<int>(threadIdx.x);
        if (idx < n_vecs) {
            cache[c] = load_prenorm_vec8(x_row, idx);
            ss += sum_sq_prenorm_vec8<InputT>(cache[c]);
        }
    }

    const float total_ss = block_sum<kPrenormThreads>(ss);
    const float combined_scale = prenorm_combined_scale(total_ss, hidden_size, eps);

#pragma unroll
    for (int c = 0; c < kMaxCachedChunks; ++c) {
        const int idx = (c * kPrenormThreads) + static_cast<int>(threadIdx.x);
        if (idx < n_vecs) {
            out_u4[idx] = prenorm_scale_pack_vec8<InputT, kScaleDtype>(cache[c], combined_scale,
                                                                       router_scale, idx);
        }
    }

    pdl_launch_dependents();
}

template <typename InputT, MoeScaleDtype kScaleDtype>
__global__ void __launch_bounds__(kPrenormThreads)
    moe_router_prenorm_scale_vec_kernel(const InputT* residual, const void* router_scale,
                                        __nv_bfloat16* out_normed_bf16, int hidden_size,
                                        float eps) {
    pdl_wait();

    const auto row = static_cast<size_t>(blockIdx.x);
    const size_t row_off = row * static_cast<size_t>(hidden_size);
    const int64_t n_vecs = static_cast<int64_t>(hidden_size) / 8LL;
    const InputT* x_row = residual + row_off;
    auto* out_u4 = reinterpret_cast<uint4*>(out_normed_bf16 + row_off);

    float ss = 0.0F;
    for (int64_t idx = static_cast<int64_t>(threadIdx.x); idx < n_vecs; idx += kPrenormThreads) {
        ss += sum_sq_prenorm_vec8<InputT>(load_prenorm_vec8(x_row, idx));
    }

    const float total_ss = block_sum<kPrenormThreads>(ss);
    const float combined_scale = prenorm_combined_scale(total_ss, hidden_size, eps);

    for (int64_t idx = static_cast<int64_t>(threadIdx.x); idx < n_vecs; idx += kPrenormThreads) {
        out_u4[idx] = prenorm_scale_pack_vec8<InputT, kScaleDtype>(
            load_prenorm_vec8(x_row, idx), combined_scale, router_scale, idx);
    }

    pdl_launch_dependents();
}

template <typename InputT, MoeScaleDtype kScaleDtype>
__global__ void __launch_bounds__(kPrenormThreads)
    moe_router_prenorm_scale_scalar_kernel(const InputT* residual, const void* router_scale,
                                           __nv_bfloat16* out_normed_bf16, int hidden_size,
                                           float eps) {
    pdl_wait();

    const auto row = static_cast<size_t>(blockIdx.x);
    const size_t row_off = row * static_cast<size_t>(hidden_size);
    const InputT* x_row = residual + row_off;
    __nv_bfloat16* out_row = out_normed_bf16 + row_off;

    const auto hidden_i64 = static_cast<int64_t>(hidden_size);
    float ss = 0.0F;
    for (int64_t i = static_cast<int64_t>(threadIdx.x); i < hidden_i64; i += kPrenormThreads) {
        const float v = load_input_scalar_f32(x_row, i);
        ss = fmaf(v, v, ss);
    }

    const float total_ss = block_sum<kPrenormThreads>(ss);
    const float combined_scale = prenorm_combined_scale(total_ss, hidden_size, eps);

    for (int64_t i = static_cast<int64_t>(threadIdx.x); i < hidden_i64; i += kPrenormThreads) {
        const float s = load_scale_elem(router_scale, kScaleDtype, i);
        const float v = (load_input_scalar_f32(x_row, i) * combined_scale) * s;
        out_row[i] = __float2bfloat16_rn(v);
    }

    pdl_launch_dependents();
}

template <typename InputT, MoeScaleDtype kScaleDtype>
[[nodiscard]] warp_status_t dispatch_prenorm_scale(const InputT* residual, const void* router_scale,
                                                   __nv_bfloat16* out_normed_bf16, int64_t m,
                                                   int hidden_size, float eps, bool vec_ok,
                                                   cudaStream_t stream) noexcept {
    const dim3 grid(static_cast<uint32_t>(m));
    const dim3 block(kPrenormThreads);
    if (vec_ok && hidden_size <= kCachedMaxHidden) {
        return launch_pdl(moe_router_prenorm_scale_cached_kernel<InputT, kScaleDtype>, grid, block,
                          0U, stream, residual, router_scale, out_normed_bf16, hidden_size, eps);
    }
    if (vec_ok) {
        return launch_pdl(moe_router_prenorm_scale_vec_kernel<InputT, kScaleDtype>, grid, block, 0U,
                          stream, residual, router_scale, out_normed_bf16, hidden_size, eps);
    }
    return launch_pdl(moe_router_prenorm_scale_scalar_kernel<InputT, kScaleDtype>, grid, block, 0U,
                      stream, residual, router_scale, out_normed_bf16, hidden_size, eps);
}

template <typename InputT>
[[nodiscard]] warp_status_t
dispatch_prenorm_scale_entry(const InputT* residual, const void* router_scale,
                             MoeScaleDtype router_scale_dtype, __nv_bfloat16* out_normed_bf16,
                             int64_t m, int64_t hidden_size, float eps,
                             cudaStream_t stream) noexcept {
    if (residual == nullptr || router_scale == nullptr || out_normed_bf16 == nullptr || m <= 0LL ||
        m > kMaxGridRows || hidden_size <= 0LL ||
        hidden_size > static_cast<int64_t>(std::numeric_limits<int>::max()) ||
        !is_valid_scale_dtype(router_scale_dtype) || !std::isfinite(eps) || eps < 0.0F ||
        !is_aligned(residual, alignof(InputT)) ||
        !is_aligned(out_normed_bf16, alignof(__nv_bfloat16)) ||
        !is_aligned(router_scale, scale_align_bytes(router_scale_dtype))) {
        return WARP_ERR_INVALID_ARG;
    }

    const int h = static_cast<int>(hidden_size);
    const bool vec_ok = ((h % 8) == 0) && is_aligned_16(residual) &&
                        is_aligned_16(out_normed_bf16) && is_aligned_16(router_scale);
    if (router_scale_dtype == MoeScaleDtype::BF16) {
        return dispatch_prenorm_scale<InputT, MoeScaleDtype::BF16>(
            residual, router_scale, out_normed_bf16, m, h, eps, vec_ok, stream);
    }
    return dispatch_prenorm_scale<InputT, MoeScaleDtype::F32>(
        residual, router_scale, out_normed_bf16, m, h, eps, vec_ok, stream);
}

// =========================================================================
// 2. Full-expert FP32 Softmax + Deterministic Top-K + Renorm + Expert Scale
// =========================================================================

template <typename LogitT>
__global__ void __launch_bounds__(kTopkBlockThreads)
    moe_router_topk_softmax_kernel(const LogitT* logits, const void* per_expert_scale_opt,
                                   MoeScaleDtype per_expert_scale_dtype, int32_t* topk_indices_out,
                                   float* topk_weights_out, int64_t m, int num_experts, int top_k,
                                   bool renorm) {
    pdl_wait();

    const int warp = static_cast<int>(threadIdx.x >> 5U);
    const int64_t row = (static_cast<int64_t>(blockIdx.x) * kTopkWarpsPerBlock) + warp;
    if (row < m) {
        const size_t in_off = static_cast<size_t>(row) * static_cast<size_t>(num_experts);
        const size_t out_off = static_cast<size_t>(row) * static_cast<size_t>(top_k);
        warp_topk_softmax_epilogue(logits + in_off, per_expert_scale_opt, per_expert_scale_dtype,
                                   topk_indices_out + out_off, topk_weights_out + out_off,
                                   num_experts, top_k, renorm);
    }

    pdl_launch_dependents();
}

template <typename LogitT>
[[nodiscard]] warp_status_t
dispatch_topk_softmax(const LogitT* logits, const void* per_expert_scale_opt,
                      MoeScaleDtype per_expert_scale_dtype, int32_t* topk_indices_out,
                      float* topk_weights_out, int64_t m, int32_t num_experts, int32_t top_k,
                      MoeRouterPolicy policy, bool norm_topk_prob, cudaStream_t stream) noexcept {
    if (logits == nullptr || topk_indices_out == nullptr || topk_weights_out == nullptr ||
        m <= 0LL || m > kMaxGridRows || num_experts <= 0 || num_experts > kMoeMaxExperts ||
        top_k <= 0 || top_k > num_experts || top_k > kMoeMaxTopK ||
        !is_valid_router_policy(policy) || !is_aligned(logits, alignof(LogitT)) ||
        !is_aligned(topk_indices_out, alignof(int32_t)) ||
        !is_aligned(topk_weights_out, alignof(float))) {
        return WARP_ERR_INVALID_ARG;
    }
    if (per_expert_scale_opt != nullptr &&
        (!is_valid_scale_dtype(per_expert_scale_dtype) ||
         !is_aligned(per_expert_scale_opt, scale_align_bytes(per_expert_scale_dtype)))) {
        return WARP_ERR_INVALID_ARG;
    }

    const bool renorm = (policy == MoeRouterPolicy::PreNormScaledSoftmax) || norm_topk_prob;
    const int64_t num_blocks = ((m - 1LL) / kTopkWarpsPerBlock) + 1LL;
    return launch_pdl(moe_router_topk_softmax_kernel<LogitT>,
                      dim3(static_cast<uint32_t>(num_blocks)), dim3(kTopkBlockThreads), 0U, stream,
                      logits, per_expert_scale_opt, per_expert_scale_dtype, topk_indices_out,
                      topk_weights_out, m, static_cast<int>(num_experts), static_cast<int>(top_k),
                      renorm);
}

} // namespace

warp_status_t moe_router_prenorm_scale_bf16(const __nv_bfloat16* residual_bf16,
                                            const void* router_scale,
                                            MoeScaleDtype router_scale_dtype,
                                            __nv_bfloat16* out_normed_bf16, int64_t m,
                                            int64_t hidden_size, float eps,
                                            cudaStream_t stream) noexcept {
    return dispatch_prenorm_scale_entry(residual_bf16, router_scale, router_scale_dtype,
                                        out_normed_bf16, m, hidden_size, eps, stream);
}

warp_status_t moe_router_prenorm_scale_f32(const float* x_f32, const void* router_scale,
                                           MoeScaleDtype scale_dtype, __nv_bfloat16* out_bf16,
                                           int64_t m, int32_t hidden_size, float eps,
                                           cudaStream_t stream) noexcept {
    return dispatch_prenorm_scale_entry(x_f32, router_scale, scale_dtype, out_bf16, m,
                                        static_cast<int64_t>(hidden_size), eps, stream);
}

warp_status_t moe_router_topk_softmax_f32(const __nv_bfloat16* logits_bf16,
                                          const void* per_expert_scale_opt,
                                          MoeScaleDtype per_expert_scale_dtype,
                                          int32_t* topk_indices_out, float* topk_weights_out,
                                          int64_t m, int32_t num_experts, int32_t top_k,
                                          MoeRouterPolicy policy, bool norm_topk_prob,
                                          cudaStream_t stream) noexcept {
    return dispatch_topk_softmax(logits_bf16, per_expert_scale_opt, per_expert_scale_dtype,
                                 topk_indices_out, topk_weights_out, m, num_experts, top_k, policy,
                                 norm_topk_prob, stream);
}

warp_status_t moe_router_topk_softmax_f32(const float* logits_f32, const void* per_expert_scale_opt,
                                          MoeScaleDtype per_expert_scale_dtype,
                                          int32_t* topk_indices_out, float* topk_weights_out,
                                          int64_t m, int32_t num_experts, int32_t top_k,
                                          MoeRouterPolicy policy, bool norm_topk_prob,
                                          cudaStream_t stream) noexcept {
    return dispatch_topk_softmax(logits_f32, per_expert_scale_opt, per_expert_scale_dtype,
                                 topk_indices_out, topk_weights_out, m, num_experts, top_k, policy,
                                 norm_topk_prob, stream);
}

} // namespace warp::kernels
