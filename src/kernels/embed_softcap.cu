#include "warp/kernels/gemma4_primitives.hpp"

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
inline constexpr uint32_t kMaxGridY = 65535U;
inline constexpr int64_t kMaxSoftcapBlocks = 1024LL;

[[nodiscard]] bool is_aligned_16(const void* ptr) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & 15U) == 0U;
}

__device__ __forceinline__ float2 bf16x2_bits_to_f32x2(uint32_t bits) noexcept {
    __nv_bfloat162 pair;
    memcpy(&pair, &bits, sizeof(pair));
    return __bfloat1622float2(pair);
}

__global__ void __launch_bounds__(kBlockThreads)
    embed_gather_bf16_to_f32_vec_kernel(const __nv_bfloat16* table, const int32_t* token_ids,
                                        float* out_residual, int hidden_dim, int64_t vocab_size,
                                        float scale) {
    pdl_wait();
    pdl_launch_dependents();

    const auto row = static_cast<size_t>(blockIdx.x);
    const auto hd = static_cast<size_t>(hidden_dim);
    const int64_t n_vecs = static_cast<int64_t>(hidden_dim) / 8LL;
    const int32_t tok = token_ids[row];
    auto* out_f4 = reinterpret_cast<float4*>(out_residual + (row * hd));
    const int64_t stride = static_cast<int64_t>(gridDim.y) * kBlockThreads;

    if (tok < 0 || static_cast<int64_t>(tok) >= vocab_size) {
        const float4 zero = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        for (int64_t idx = (static_cast<int64_t>(blockIdx.y) * kBlockThreads) + threadIdx.x;
             idx < n_vecs; idx += stride) {
            out_f4[idx * 2LL] = zero;
            out_f4[(idx * 2LL) + 1LL] = zero;
        }
        return;
    }

    const auto* src_u4 = reinterpret_cast<const uint4*>(table + (static_cast<size_t>(tok) * hd));
    for (int64_t idx = (static_cast<int64_t>(blockIdx.y) * kBlockThreads) + threadIdx.x;
         idx < n_vecs; idx += stride) {
        const uint4 raw = src_u4[idx];
        const float2 p0 = bf16x2_bits_to_f32x2(raw.x);
        const float2 p1 = bf16x2_bits_to_f32x2(raw.y);
        const float2 p2 = bf16x2_bits_to_f32x2(raw.z);
        const float2 p3 = bf16x2_bits_to_f32x2(raw.w);
        out_f4[idx * 2LL] = make_float4(p0.x * scale, p0.y * scale, p1.x * scale, p1.y * scale);
        out_f4[(idx * 2LL) + 1LL] =
            make_float4(p2.x * scale, p2.y * scale, p3.x * scale, p3.y * scale);
    }
}

__global__ void __launch_bounds__(kBlockThreads)
    embed_gather_bf16_to_f32_scalar_kernel(const __nv_bfloat16* table, const int32_t* token_ids,
                                           float* out_residual, int hidden_dim, int64_t vocab_size,
                                           float scale) {
    pdl_wait();
    pdl_launch_dependents();

    const auto row = static_cast<size_t>(blockIdx.x);
    const auto hd = static_cast<size_t>(hidden_dim);
    const auto hd_i64 = static_cast<int64_t>(hidden_dim);
    const int32_t tok = token_ids[row];
    float* out_row = out_residual + (row * hd);
    const int64_t stride = static_cast<int64_t>(gridDim.y) * kBlockThreads;

    if (tok < 0 || static_cast<int64_t>(tok) >= vocab_size) {
        for (int64_t i = (static_cast<int64_t>(blockIdx.y) * kBlockThreads) + threadIdx.x;
             i < hd_i64; i += stride) {
            out_row[i] = 0.0F;
        }
        return;
    }

    const __nv_bfloat16* src_row = table + (static_cast<size_t>(tok) * hd);
    for (int64_t i = (static_cast<int64_t>(blockIdx.y) * kBlockThreads) + threadIdx.x; i < hd_i64;
         i += stride) {
        out_row[i] = __bfloat162float(src_row[i]) * scale;
    }
}

__global__ void __launch_bounds__(kBlockThreads)
    logit_softcap_f32_vec_kernel(float* logits, int64_t count, float cap) {
    pdl_wait();
    pdl_launch_dependents();

    const int64_t vec_count = count / 4LL;
    auto* logits_f4 = reinterpret_cast<float4*>(logits);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kBlockThreads;
    const int64_t tid = (static_cast<int64_t>(blockIdx.x) * kBlockThreads) + threadIdx.x;

    for (int64_t i = tid; i < vec_count; i += stride) {
        float4 v = logits_f4[i];
        v.x = cap * tanhf(v.x / cap);
        v.y = cap * tanhf(v.y / cap);
        v.z = cap * tanhf(v.z / cap);
        v.w = cap * tanhf(v.w / cap);
        logits_f4[i] = v;
    }

    const int64_t tail_base = vec_count * 4LL;
    if (tid < (count - tail_base)) {
        const int64_t idx = tail_base + tid;
        logits[idx] = cap * tanhf(logits[idx] / cap);
    }
}

__global__ void __launch_bounds__(kBlockThreads)
    logit_softcap_f32_scalar_kernel(float* logits, int64_t count, float cap) {
    pdl_wait();
    pdl_launch_dependents();

    const int64_t stride = static_cast<int64_t>(gridDim.x) * kBlockThreads;
    const int64_t tid = (static_cast<int64_t>(blockIdx.x) * kBlockThreads) + threadIdx.x;

    for (int64_t i = tid; i < count; i += stride) {
        logits[i] = cap * tanhf(logits[i] / cap);
    }
}

} // namespace

warp_status_t embed_gather_bf16_to_f32(const __nv_bfloat16* table, const int32_t* token_ids,
                                       float* out_residual, int64_t rows, int hidden_dim,
                                       int64_t vocab_size, float scale,
                                       cudaStream_t stream) noexcept {
    if (table == nullptr || token_ids == nullptr || out_residual == nullptr || rows <= 0LL ||
        rows > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) || hidden_dim <= 0 ||
        vocab_size <= 0LL || !std::isfinite(scale)) {
        return WARP_ERR_INVALID_ARG;
    }

    const auto hd_i64 = static_cast<int64_t>(hidden_dim);
    const bool vec_ok =
        ((hidden_dim % 8) == 0) && is_aligned_16(table) && is_aligned_16(out_residual);
    if (vec_ok) {
        const int64_t n_vecs = hd_i64 / 8LL;
        const int64_t num_blocks_y = ((n_vecs - 1LL) / kBlockThreads) + 1LL;
        const auto blocks_y =
            static_cast<uint32_t>(std::min<int64_t>(static_cast<int64_t>(kMaxGridY), num_blocks_y));
        const dim3 grid(static_cast<uint32_t>(rows), blocks_y);
        return launch_pdl(embed_gather_bf16_to_f32_vec_kernel, grid, dim3(kBlockThreads), 0U,
                          stream, table, token_ids, out_residual, hidden_dim, vocab_size, scale);
    }

    const int64_t num_blocks_y = ((hd_i64 - 1LL) / kBlockThreads) + 1LL;
    const auto blocks_y =
        static_cast<uint32_t>(std::min<int64_t>(static_cast<int64_t>(kMaxGridY), num_blocks_y));
    const dim3 grid(static_cast<uint32_t>(rows), blocks_y);
    return launch_pdl(embed_gather_bf16_to_f32_scalar_kernel, grid, dim3(kBlockThreads), 0U, stream,
                      table, token_ids, out_residual, hidden_dim, vocab_size, scale);
}

warp_status_t logit_softcap_f32(float* logits, int64_t count, float cap,
                                cudaStream_t stream) noexcept {
    if (logits == nullptr || count <= 0LL || !std::isfinite(cap) || cap <= 0.0F) {
        return WARP_ERR_INVALID_ARG;
    }

    if (is_aligned_16(logits)) {
        const int64_t work = ((count - 1LL) / 4LL) + 1LL;
        const int64_t blocks =
            std::min<int64_t>(kMaxSoftcapBlocks, ((work - 1LL) / kBlockThreads) + 1LL);
        return launch_pdl(logit_softcap_f32_vec_kernel, dim3(static_cast<uint32_t>(blocks)),
                          dim3(kBlockThreads), 0U, stream, logits, count, cap);
    }

    const int64_t blocks =
        std::min<int64_t>(kMaxSoftcapBlocks, ((count - 1LL) / kBlockThreads) + 1LL);
    return launch_pdl(logit_softcap_f32_scalar_kernel, dim3(static_cast<uint32_t>(blocks)),
                      dim3(kBlockThreads), 0U, stream, logits, count, cap);
}

} // namespace warp::kernels
