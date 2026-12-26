#include "warp/kernels/moe_gemm.hpp"

#include "warp/checked_math.hpp"
#include "warp/kernels/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

namespace warp::kernels {
namespace {

inline constexpr int kBlockThreads = 256;
inline constexpr uint32_t kMaxGridY = 65535U;
inline constexpr int64_t kMaxGrid1D = 65535LL;

[[nodiscard]] bool is_aligned(const void* ptr, size_t align) noexcept {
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

__device__ __forceinline__ bool is_expert_resident(int32_t e, int num_experts,
                                                   const int32_t* d_expert_slot,
                                                   const void* const* d_expert_ptrs) noexcept {
    if (e < 0 || e >= num_experts) {
        return false;
    }
    return (d_expert_ptrs != nullptr) ? (d_expert_ptrs[e] != nullptr)
                                      : ((d_expert_slot == nullptr) || (d_expert_slot[e] >= 0));
}

template <typename SrcT, typename DstT>
__global__ void __launch_bounds__(kBlockThreads)
    moe_weighted_finalize_scalar_kernel(const SrcT* slot_outputs, const int32_t* topk_indices,
                                        const float* topk_weights, const int32_t* d_expert_slot,
                                        const void* const* d_expert_ptrs, DstT* out,
                                        int hidden_size, int num_experts, int top_k) {
    pdl_wait();

    __shared__ uint8_t s_hot[kMoeMaxTopK];
    __shared__ float s_w[kMoeMaxTopK];

    const int tok = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const size_t pair_base = static_cast<size_t>(tok) * static_cast<size_t>(top_k);

    if (tid < top_k) {
        const int32_t e = topk_indices[pair_base + static_cast<size_t>(tid)];
        const bool hot = is_expert_resident(e, num_experts, d_expert_slot, d_expert_ptrs);
        s_hot[tid] = hot ? 1U : 0U;
        s_w[tid] = hot ? topk_weights[pair_base + static_cast<size_t>(tid)] : 0.0F;
    }
    __syncthreads();

    const auto h_size = static_cast<size_t>(hidden_size);
    const int64_t stride = static_cast<int64_t>(gridDim.y) * kBlockThreads;
    const auto h_i64 = static_cast<int64_t>(hidden_size);
    DstT* out_row = out + (static_cast<size_t>(tok) * h_size);

    for (int64_t col = (static_cast<int64_t>(blockIdx.y) * kBlockThreads) + tid; col < h_i64;
         col += stride) {
        float acc = 0.0F;
        for (int k = 0; k < top_k; ++k) {
            if (s_hot[k] != 0U) {
                const SrcT raw = slot_outputs[((pair_base + static_cast<size_t>(k)) * h_size) +
                                              static_cast<size_t>(col)];
                float val = 0.0F;
                if constexpr (std::is_same_v<SrcT, __nv_bfloat16>) {
                    val = __bfloat162float(raw);
                } else {
                    val = raw;
                }
                acc = fmaf(s_w[k], val, acc);
            }
        }
        if constexpr (std::is_same_v<DstT, __nv_bfloat16>) {
            out_row[col] = __float2bfloat16_rn(acc);
        } else {
            out_row[col] = acc;
        }
    }

    pdl_launch_dependents();
}

template <typename DstT>
__global__ void __launch_bounds__(kBlockThreads)
    moe_weighted_finalize_bf16_vec8_kernel(const __nv_bfloat16* slot_outputs,
                                           const int32_t* topk_indices, const float* topk_weights,
                                           const int32_t* d_expert_slot,
                                           const void* const* d_expert_ptrs, DstT* out,
                                           int hidden_size, int num_experts, int top_k) {
    pdl_wait();

    __shared__ uint8_t s_hot[kMoeMaxTopK];
    __shared__ float s_w[kMoeMaxTopK];

    const int tok = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const size_t pair_base = static_cast<size_t>(tok) * static_cast<size_t>(top_k);

    if (tid < top_k) {
        const int32_t e = topk_indices[pair_base + static_cast<size_t>(tid)];
        const bool hot = is_expert_resident(e, num_experts, d_expert_slot, d_expert_ptrs);
        s_hot[tid] = hot ? 1U : 0U;
        s_w[tid] = hot ? topk_weights[pair_base + static_cast<size_t>(tid)] : 0.0F;
    }
    __syncthreads();

    const int64_t n_vecs = static_cast<int64_t>(hidden_size) / 8LL;
    const auto row_vecs = static_cast<size_t>(n_vecs);
    const auto* src_u4 = reinterpret_cast<const uint4*>(slot_outputs);
    const int64_t stride = static_cast<int64_t>(gridDim.y) * kBlockThreads;

    for (int64_t v = (static_cast<int64_t>(blockIdx.y) * kBlockThreads) + tid; v < n_vecs;
         v += stride) {
        float a0 = 0.0F;
        float a1 = 0.0F;
        float a2 = 0.0F;
        float a3 = 0.0F;
        float a4 = 0.0F;
        float a5 = 0.0F;
        float a6 = 0.0F;
        float a7 = 0.0F;

        for (int k = 0; k < top_k; ++k) {
            if (s_hot[k] != 0U) {
                const float w = s_w[k];
                const uint4 raw = src_u4[((pair_base + static_cast<size_t>(k)) * row_vecs) +
                                         static_cast<size_t>(v)];
                const float2 p0 = bf16x2_bits_to_f32x2(raw.x);
                const float2 p1 = bf16x2_bits_to_f32x2(raw.y);
                const float2 p2 = bf16x2_bits_to_f32x2(raw.z);
                const float2 p3 = bf16x2_bits_to_f32x2(raw.w);
                a0 = fmaf(w, p0.x, a0);
                a1 = fmaf(w, p0.y, a1);
                a2 = fmaf(w, p1.x, a2);
                a3 = fmaf(w, p1.y, a3);
                a4 = fmaf(w, p2.x, a4);
                a5 = fmaf(w, p2.y, a5);
                a6 = fmaf(w, p3.x, a6);
                a7 = fmaf(w, p3.y, a7);
            }
        }

        if constexpr (std::is_same_v<DstT, __nv_bfloat16>) {
            auto* dst_u4 = reinterpret_cast<uint4*>(out);
            dst_u4[(static_cast<size_t>(tok) * row_vecs) + static_cast<size_t>(v)] =
                make_uint4(f32x2_to_bf16x2_bits(a0, a1), f32x2_to_bf16x2_bits(a2, a3),
                           f32x2_to_bf16x2_bits(a4, a5), f32x2_to_bf16x2_bits(a6, a7));
        } else {
            auto* dst_f4 = reinterpret_cast<float4*>(out);
            const size_t base =
                ((static_cast<size_t>(tok) * row_vecs) + static_cast<size_t>(v)) * 2U;
            dst_f4[base] = make_float4(a0, a1, a2, a3);
            dst_f4[base + 1U] = make_float4(a4, a5, a6, a7);
        }
    }

    pdl_launch_dependents();
}

template <typename DstT>
__global__ void __launch_bounds__(kBlockThreads)
    moe_weighted_finalize_f32_vec4_kernel(const float* slot_outputs, const int32_t* topk_indices,
                                          const float* topk_weights, const int32_t* d_expert_slot,
                                          const void* const* d_expert_ptrs, DstT* out,
                                          int hidden_size, int num_experts, int top_k) {
    pdl_wait();

    __shared__ uint8_t s_hot[kMoeMaxTopK];
    __shared__ float s_w[kMoeMaxTopK];

    const int tok = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const size_t pair_base = static_cast<size_t>(tok) * static_cast<size_t>(top_k);

    if (tid < top_k) {
        const int32_t e = topk_indices[pair_base + static_cast<size_t>(tid)];
        const bool hot = is_expert_resident(e, num_experts, d_expert_slot, d_expert_ptrs);
        s_hot[tid] = hot ? 1U : 0U;
        s_w[tid] = hot ? topk_weights[pair_base + static_cast<size_t>(tid)] : 0.0F;
    }
    __syncthreads();

    const int64_t n_vecs = static_cast<int64_t>(hidden_size) / 4LL;
    const auto row_vecs = static_cast<size_t>(n_vecs);
    const auto* src_f4 = reinterpret_cast<const float4*>(slot_outputs);
    const int64_t stride = static_cast<int64_t>(gridDim.y) * kBlockThreads;

    for (int64_t v = (static_cast<int64_t>(blockIdx.y) * kBlockThreads) + tid; v < n_vecs;
         v += stride) {
        float a0 = 0.0F;
        float a1 = 0.0F;
        float a2 = 0.0F;
        float a3 = 0.0F;

        for (int k = 0; k < top_k; ++k) {
            if (s_hot[k] != 0U) {
                const float w = s_w[k];
                const float4 raw = src_f4[((pair_base + static_cast<size_t>(k)) * row_vecs) +
                                          static_cast<size_t>(v)];
                a0 = fmaf(w, raw.x, a0);
                a1 = fmaf(w, raw.y, a1);
                a2 = fmaf(w, raw.z, a2);
                a3 = fmaf(w, raw.w, a3);
            }
        }

        if constexpr (std::is_same_v<DstT, __nv_bfloat16>) {
            auto* dst_u2 = reinterpret_cast<uint2*>(out);
            dst_u2[(static_cast<size_t>(tok) * row_vecs) + static_cast<size_t>(v)] =
                make_uint2(f32x2_to_bf16x2_bits(a0, a1), f32x2_to_bf16x2_bits(a2, a3));
        } else {
            auto* dst_f4 = reinterpret_cast<float4*>(out);
            dst_f4[(static_cast<size_t>(tok) * row_vecs) + static_cast<size_t>(v)] =
                make_float4(a0, a1, a2, a3);
        }
    }

    pdl_launch_dependents();
}

__global__ void __launch_bounds__(kBlockThreads)
    moe_merge_gpu_cpu_f32_to_bf16_vec4_kernel(const float* y_gpu_f32, const float* y_cpu_f32,
                                              __nv_bfloat16* out_bf16, int64_t n_vecs) {
    pdl_wait();

    const auto* gpu_f4 = reinterpret_cast<const float4*>(y_gpu_f32);
    const auto* cpu_f4 = reinterpret_cast<const float4*>(y_cpu_f32);
    auto* out_u2 = reinterpret_cast<uint2*>(out_bf16);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kBlockThreads;

    for (int64_t idx = (static_cast<int64_t>(blockIdx.x) * kBlockThreads) + threadIdx.x;
         idx < n_vecs; idx += stride) {
        const float4 g = gpu_f4[idx];
        const float4 c = cpu_f4[idx];
        out_u2[idx] = make_uint2(f32x2_to_bf16x2_bits(g.x + c.x, g.y + c.y),
                                 f32x2_to_bf16x2_bits(g.z + c.z, g.w + c.w));
    }

    pdl_launch_dependents();
}

__global__ void __launch_bounds__(kBlockThreads)
    moe_merge_gpu_cpu_f32_to_bf16_scalar_kernel(const float* y_gpu_f32, const float* y_cpu_f32,
                                                __nv_bfloat16* out_bf16, int64_t total_elems) {
    pdl_wait();

    const int64_t stride = static_cast<int64_t>(gridDim.x) * kBlockThreads;
    for (int64_t idx = (static_cast<int64_t>(blockIdx.x) * kBlockThreads) + threadIdx.x;
         idx < total_elems; idx += stride) {
        out_bf16[idx] = __float2bfloat16_rn(y_gpu_f32[idx] + y_cpu_f32[idx]);
    }

    pdl_launch_dependents();
}

template <typename SrcT, typename DstT>
[[nodiscard]] warp_status_t
dispatch_finalize(const SrcT* slot_outputs, const int32_t* topk_indices, const float* topk_weights,
                  const int32_t* d_expert_slot, const void* const* d_expert_ptrs, DstT* out,
                  int64_t m, int64_t hidden_size, int32_t num_experts, int32_t top_k,
                  cudaStream_t stream) noexcept {
    constexpr int64_t kMaxI32 = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    if (slot_outputs == nullptr || topk_indices == nullptr || topk_weights == nullptr ||
        out == nullptr || m <= 0LL || m > kMaxI32 || hidden_size <= 0LL || hidden_size > kMaxI32 ||
        num_experts <= 0 || num_experts > kMoeMaxExperts || top_k <= 0 || top_k > num_experts ||
        top_k > kMoeMaxTopK || (m * static_cast<int64_t>(top_k)) > kMaxI32) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!is_aligned(slot_outputs, alignof(SrcT)) || !is_aligned(topk_indices, alignof(int32_t)) ||
        !is_aligned(topk_weights, alignof(float)) || !is_aligned(out, alignof(DstT))) {
        return WARP_ERR_INVALID_ARG;
    }
    if (d_expert_slot != nullptr && !is_aligned(d_expert_slot, alignof(int32_t))) {
        return WARP_ERR_INVALID_ARG;
    }
    if (d_expert_ptrs != nullptr && !is_aligned(d_expert_ptrs, alignof(const void*))) {
        return WARP_ERR_INVALID_ARG;
    }

    if constexpr (std::is_same_v<SrcT, __nv_bfloat16>) {
        if ((hidden_size % 8LL) == 0LL && is_aligned(slot_outputs, 16U) && is_aligned(out, 16U)) {
            const int64_t n_vecs = hidden_size / 8LL;
            const int64_t by = ((n_vecs - 1LL) / kBlockThreads) + 1LL;
            const dim3 grid(static_cast<uint32_t>(m),
                            static_cast<uint32_t>(std::min<int64_t>(by, kMaxGridY)));
            return launch_pdl(moe_weighted_finalize_bf16_vec8_kernel<DstT>, grid,
                              dim3(kBlockThreads), 0U, stream, slot_outputs, topk_indices,
                              topk_weights, d_expert_slot, d_expert_ptrs, out,
                              static_cast<int>(hidden_size), static_cast<int>(num_experts),
                              static_cast<int>(top_k));
        }
    } else {
        const size_t dst_vec_align = std::is_same_v<DstT, float> ? 16U : 8U;
        if ((hidden_size % 4LL) == 0LL && is_aligned(slot_outputs, 16U) &&
            is_aligned(out, dst_vec_align)) {
            const int64_t n_vecs = hidden_size / 4LL;
            const int64_t by = ((n_vecs - 1LL) / kBlockThreads) + 1LL;
            const dim3 grid(static_cast<uint32_t>(m),
                            static_cast<uint32_t>(std::min<int64_t>(by, kMaxGridY)));
            return launch_pdl(moe_weighted_finalize_f32_vec4_kernel<DstT>, grid,
                              dim3(kBlockThreads), 0U, stream, slot_outputs, topk_indices,
                              topk_weights, d_expert_slot, d_expert_ptrs, out,
                              static_cast<int>(hidden_size), static_cast<int>(num_experts),
                              static_cast<int>(top_k));
        }
    }

    const int64_t by = ((hidden_size - 1LL) / kBlockThreads) + 1LL;
    const dim3 grid(static_cast<uint32_t>(m),
                    static_cast<uint32_t>(std::min<int64_t>(by, kMaxGridY)));
    return launch_pdl(moe_weighted_finalize_scalar_kernel<SrcT, DstT>, grid, dim3(kBlockThreads),
                      0U, stream, slot_outputs, topk_indices, topk_weights, d_expert_slot,
                      d_expert_ptrs, out, static_cast<int>(hidden_size),
                      static_cast<int>(num_experts), static_cast<int>(top_k));
}

} // namespace

warp_status_t moe_weighted_finalize_f32(const __nv_bfloat16* slot_outputs_bf16,
                                        const int32_t* topk_indices, const float* topk_weights,
                                        const int32_t* d_expert_slot,
                                        const void* const* d_expert_ptrs, float* out_f32, int64_t m,
                                        int64_t hidden_size, int32_t num_experts, int32_t top_k,
                                        cudaStream_t stream) noexcept {
    return dispatch_finalize<__nv_bfloat16, float>(slot_outputs_bf16, topk_indices, topk_weights,
                                                   d_expert_slot, d_expert_ptrs, out_f32, m,
                                                   hidden_size, num_experts, top_k, stream);
}

warp_status_t moe_weighted_finalize_f32(const float* slot_outputs_f32, const int32_t* topk_indices,
                                        const float* topk_weights, const int32_t* d_expert_slot,
                                        const void* const* d_expert_ptrs, float* out_f32, int64_t m,
                                        int64_t hidden_size, int32_t num_experts, int32_t top_k,
                                        cudaStream_t stream) noexcept {
    return dispatch_finalize<float, float>(slot_outputs_f32, topk_indices, topk_weights,
                                           d_expert_slot, d_expert_ptrs, out_f32, m, hidden_size,
                                           num_experts, top_k, stream);
}

warp_status_t moe_weighted_finalize_bf16(const __nv_bfloat16* slot_outputs_bf16,
                                         const int32_t* topk_indices, const float* topk_weights,
                                         const int32_t* d_expert_slot,
                                         const void* const* d_expert_ptrs, __nv_bfloat16* out_bf16,
                                         int64_t m, int64_t hidden_size, int32_t num_experts,
                                         int32_t top_k, cudaStream_t stream) noexcept {
    return dispatch_finalize<__nv_bfloat16, __nv_bfloat16>(
        slot_outputs_bf16, topk_indices, topk_weights, d_expert_slot, d_expert_ptrs, out_bf16, m,
        hidden_size, num_experts, top_k, stream);
}

warp_status_t moe_weighted_finalize_bf16(const float* slot_outputs_f32, const int32_t* topk_indices,
                                         const float* topk_weights, const int32_t* d_expert_slot,
                                         const void* const* d_expert_ptrs, __nv_bfloat16* out_bf16,
                                         int64_t m, int64_t hidden_size, int32_t num_experts,
                                         int32_t top_k, cudaStream_t stream) noexcept {
    return dispatch_finalize<float, __nv_bfloat16>(slot_outputs_f32, topk_indices, topk_weights,
                                                   d_expert_slot, d_expert_ptrs, out_bf16, m,
                                                   hidden_size, num_experts, top_k, stream);
}

warp_status_t moe_merge_gpu_cpu_f32_to_bf16(const float* y_gpu_f32, const float* y_cpu_f32,
                                            __nv_bfloat16* out_bf16, int64_t m, int64_t hidden_size,
                                            cudaStream_t stream) noexcept {
    if (y_gpu_f32 == nullptr || y_cpu_f32 == nullptr || out_bf16 == nullptr || m <= 0LL ||
        hidden_size <= 0LL || !is_aligned(y_gpu_f32, alignof(float)) ||
        !is_aligned(y_cpu_f32, alignof(float)) || !is_aligned(out_bf16, alignof(__nv_bfloat16))) {
        return WARP_ERR_INVALID_ARG;
    }

    size_t total_elems_u = 0U;
    if (!warp::checked_mul(static_cast<size_t>(m), static_cast<size_t>(hidden_size),
                           total_elems_u) ||
        total_elems_u > static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
        return WARP_ERR_INVALID_ARG;
    }
    const auto total_elems = static_cast<int64_t>(total_elems_u);

    if ((total_elems % 4LL) == 0LL && is_aligned(y_gpu_f32, 16U) && is_aligned(y_cpu_f32, 16U) &&
        is_aligned(out_bf16, 8U)) {
        const int64_t n_vecs = total_elems / 4LL;
        const int64_t blocks =
            std::min<int64_t>(kMaxGrid1D, ((n_vecs - 1LL) / kBlockThreads) + 1LL);
        return launch_pdl(moe_merge_gpu_cpu_f32_to_bf16_vec4_kernel,
                          dim3(static_cast<uint32_t>(blocks)), dim3(kBlockThreads), 0U, stream,
                          y_gpu_f32, y_cpu_f32, out_bf16, n_vecs);
    }

    const int64_t blocks =
        std::min<int64_t>(kMaxGrid1D, ((total_elems - 1LL) / kBlockThreads) + 1LL);
    return launch_pdl(moe_merge_gpu_cpu_f32_to_bf16_scalar_kernel,
                      dim3(static_cast<uint32_t>(blocks)), dim3(kBlockThreads), 0U, stream,
                      y_gpu_f32, y_cpu_f32, out_bf16, total_elems);
}

} // namespace warp::kernels
