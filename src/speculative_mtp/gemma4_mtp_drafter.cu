#include "gemma4_mtp_drafter.hpp"

#include "warp/attn/attn.hpp"
#include "warp/checked_math.hpp"
#include "warp/kernels/elementwise.hpp"
#include "warp/kernels/int4_gemm.hpp"
#include "warp/kernels/pdl.cuh"
#include "warp/kernels/quantize.hpp"
#include "warp/pdl_state.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <limits>
#include <memory>
#include <new>
#include <utility>
#include <vector>

namespace warp::speculative::mtp {
namespace {

inline constexpr size_t kWorkspaceAlign = 256U;
inline constexpr size_t kPrivateCublasLtWorkspaceBytes = 4ULL * kMiB;
inline constexpr int kElemBlockThreads = 256;
inline constexpr int kArgmaxBlocks = 64;
inline constexpr int kArgmaxStage1Threads = 256;
inline constexpr int kArgmaxStage2Threads = 64;
inline constexpr int kArgmaxWarps = kArgmaxStage1Threads / 32;
inline constexpr int kSoftmaxBlocks = 64;
inline constexpr int kSoftmaxStage1Threads = 256;
inline constexpr int kSoftmaxStage2Threads = 256;
inline constexpr int kSoftmaxWarps = kSoftmaxStage1Threads / 32;
inline constexpr uint32_t kMtpDraftPhiloxSaltBase = 0x4D545044U;

struct alignas(8) ArgmaxPair {
    float val;
    int32_t id;
};
static_assert(sizeof(ArgmaxPair) == 8U);

struct alignas(16) SoftmaxChunkPartial {
    float max_val;
    int32_t argmax_id;
    float sum_exp;
    int32_t chunk_start;
    int32_t chunk_end;
    int32_t pad0;
    int32_t pad1;
    int32_t pad2;
};
static_assert(sizeof(SoftmaxChunkPartial) == 32U);

[[nodiscard]] warp_status_t cuda_to_warp(cudaError_t err) noexcept {
    if (err == cudaSuccess) {
        return WARP_OK;
    }
    if (err == cudaErrorMemoryAllocation) {
        return WARP_ERR_OUT_OF_MEMORY;
    }
    return (err == cudaErrorInvalidValue) ? WARP_ERR_INVALID_ARG : WARP_ERR_CUDA;
}

[[nodiscard]] bool is_aligned_16(const void* ptr) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & 15U) == 0U;
}

__device__ __forceinline__ float2 bf16x2_bits_to_f32x2(uint32_t bits) noexcept {
    __nv_bfloat162 pair;
    memcpy(&pair, &bits, sizeof(pair));
    return __bfloat1622float2(pair);
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_bits(float a, float b) noexcept {
    const __nv_bfloat162 pair = __float22bfloat162_rn(make_float2(a, b));
    uint32_t bits = 0U;
    memcpy(&bits, &pair, sizeof(bits));
    return bits;
}

__device__ __forceinline__ bool is_better_argmax(float val_a, int32_t id_a, float val_b,
                                                 int32_t id_b) noexcept {
    if (id_a < 0) {
        return false;
    }
    if (id_b < 0) {
        return true;
    }
    return (val_a > val_b) || (val_a == val_b && id_a < id_b);
}

__device__ __forceinline__ void warp_reduce_argmax(float& val, int32_t& id) noexcept {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_val = __shfl_xor_sync(0xFFFFFFFFU, val, offset);
        const int32_t other_id = __shfl_xor_sync(0xFFFFFFFFU, id, offset);
        if (is_better_argmax(other_val, other_id, val, id)) {
            val = other_val;
            id = other_id;
        }
    }
}

__device__ __forceinline__ void mtp_online_softmax_update(float v, int32_t id, float& max_val,
                                                          int32_t& argmax_id,
                                                          float& sum_exp) noexcept {
    if (!isfinite(v)) {
        return;
    }
    if (argmax_id < 0 || v > max_val) {
        if (argmax_id >= 0) {
            sum_exp = fmaf(sum_exp, expf(max_val - v), 1.0F);
        } else {
            sum_exp = 1.0F;
        }
        max_val = v;
        argmax_id = id;
    } else {
        if (v == max_val && id < argmax_id) {
            argmax_id = id;
        }
        sum_exp += expf(v - max_val);
    }
}

__device__ __forceinline__ float warp_sum_f32_deterministic(float v) noexcept {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFU, v, offset);
    }
    return v;
}

__device__ __forceinline__ double warp_sum_f64_deterministic(double v) noexcept {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const int lo = __shfl_down_sync(0xFFFFFFFFU, __double2loint(v), offset);
        const int hi = __shfl_down_sync(0xFFFFFFFFU, __double2hiint(v), offset);
        v += __hiloint2double(hi, lo);
    }
    return v;
}

__device__ __forceinline__ double warp_inclusive_scan_f64(double v) noexcept {
    const uint32_t lane = threadIdx.x & 31U;
#pragma unroll
    for (uint32_t offset = 1U; offset < 32U; offset <<= 1U) {
        const int lo = __shfl_up_sync(0xFFFFFFFFU, __double2loint(v), offset);
        const int hi = __shfl_up_sync(0xFFFFFFFFU, __double2hiint(v), offset);
        if (lane >= offset) {
            v += __hiloint2double(hi, lo);
        }
    }
    return v;
}

__device__ __forceinline__ int32_t warp_max_i32(int32_t v) noexcept {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const int32_t other = __shfl_down_sync(0xFFFFFFFFU, v, offset);
        if (other > v) {
            v = other;
        }
    }
    return v;
}

__device__ __forceinline__ uint2 mtp_philox4x32_10_pair(uint64_t seed, uint64_t step_idx,
                                                        uint32_t salt) noexcept {
    constexpr uint32_t kM0 = 0xD2511F53U;
    constexpr uint32_t kM1 = 0xCD9E8D57U;
    constexpr uint32_t kW0 = 0x9E3779B9U;
    constexpr uint32_t kW1 = 0xBB67AE85U;

    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32U);
    uint32_t c0 = static_cast<uint32_t>(step_idx);
    uint32_t c1 = static_cast<uint32_t>(step_idx >> 32U);
    uint32_t c2 = salt;
    uint32_t c3 = 0U;

#pragma unroll
    for (int round = 0; round < 10; ++round) {
        const uint32_t hi0 = __umulhi(kM0, c0);
        const uint32_t lo0 = kM0 * c0;
        const uint32_t hi1 = __umulhi(kM1, c2);
        const uint32_t lo1 = kM1 * c2;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += kW0;
        k1 += kW1;
    }
    return make_uint2(c0, c1);
}

// Builds [1, 2 * backbone_hidden] BF16 = concat([bf16(embed_scale * embed[tok]), d_h_in]).
// Block 0 fills channels [0 : E), Block 1 copies d_h_in into [E : 2*E).
__global__ void __launch_bounds__(kElemBlockThreads)
    mtp_embed_concat_bf16_vec_kernel(const __nv_bfloat16* embed_table, const int32_t* d_token_id,
                                     const __nv_bfloat16* d_h_in, __nv_bfloat16* d_concat_out,
                                     int backbone_hidden, int64_t vocab_size, float embed_scale) {
    kernels::pdl_wait();

    const int n_vecs = backbone_hidden / 8;
    const auto e_u = static_cast<size_t>(backbone_hidden);

    if (blockIdx.x == 0U) {
        const int32_t tok = d_token_id[0];
        auto* dst_u4 = reinterpret_cast<uint4*>(d_concat_out);
        if (tok < 0 || static_cast<int64_t>(tok) >= vocab_size) {
            const uint4 zero = make_uint4(0U, 0U, 0U, 0U);
            for (int i = static_cast<int>(threadIdx.x); i < n_vecs; i += kElemBlockThreads) {
                dst_u4[i] = zero;
            }
        } else {
            const auto* src_u4 =
                reinterpret_cast<const uint4*>(embed_table + (static_cast<size_t>(tok) * e_u));
            for (int i = static_cast<int>(threadIdx.x); i < n_vecs; i += kElemBlockThreads) {
                const uint4 raw = src_u4[i];
                const float2 p0 = bf16x2_bits_to_f32x2(raw.x);
                const float2 p1 = bf16x2_bits_to_f32x2(raw.y);
                const float2 p2 = bf16x2_bits_to_f32x2(raw.z);
                const float2 p3 = bf16x2_bits_to_f32x2(raw.w);
                uint4 out{};
                out.x = f32x2_to_bf16x2_bits(p0.x * embed_scale, p0.y * embed_scale);
                out.y = f32x2_to_bf16x2_bits(p1.x * embed_scale, p1.y * embed_scale);
                out.z = f32x2_to_bf16x2_bits(p2.x * embed_scale, p2.y * embed_scale);
                out.w = f32x2_to_bf16x2_bits(p3.x * embed_scale, p3.y * embed_scale);
                dst_u4[i] = out;
            }
        }
    } else {
        const auto* h_u4 = reinterpret_cast<const uint4*>(d_h_in);
        auto* dst_u4 = reinterpret_cast<uint4*>(d_concat_out + e_u);
        for (int i = static_cast<int>(threadIdx.x); i < n_vecs; i += kElemBlockThreads) {
            dst_u4[i] = h_u4[i];
        }
    }

    kernels::pdl_launch_dependents();
}

__global__ void __launch_bounds__(kElemBlockThreads)
    mtp_embed_concat_bf16_scalar_kernel(const __nv_bfloat16* embed_table, const int32_t* d_token_id,
                                        const __nv_bfloat16* d_h_in, __nv_bfloat16* d_concat_out,
                                        int backbone_hidden, int64_t vocab_size,
                                        float embed_scale) {
    kernels::pdl_wait();

    const auto e_u = static_cast<size_t>(backbone_hidden);
    if (blockIdx.x == 0U) {
        const int32_t tok = d_token_id[0];
        if (tok < 0 || static_cast<int64_t>(tok) >= vocab_size) {
            const __nv_bfloat16 zero = __float2bfloat16_rn(0.0F);
            for (int i = static_cast<int>(threadIdx.x); i < backbone_hidden;
                 i += kElemBlockThreads) {
                d_concat_out[i] = zero;
            }
        } else {
            const __nv_bfloat16* src = embed_table + (static_cast<size_t>(tok) * e_u);
            for (int i = static_cast<int>(threadIdx.x); i < backbone_hidden;
                 i += kElemBlockThreads) {
                d_concat_out[i] = __float2bfloat16_rn(__bfloat162float(src[i]) * embed_scale);
            }
        }
    } else {
        __nv_bfloat16* dst = d_concat_out + e_u;
        for (int i = static_cast<int>(threadIdx.x); i < backbone_hidden; i += kElemBlockThreads) {
            dst[i] = d_h_in[i];
        }
    }

    kernels::pdl_launch_dependents();
}

__global__ void __launch_bounds__(kElemBlockThreads)
    mtp_bf16_to_f32_vec_kernel(const __nv_bfloat16* src, float* dst, int count) {
    kernels::pdl_wait();

    const int n_vecs = count / 8;
    const auto* src_u4 = reinterpret_cast<const uint4*>(src);
    auto* dst_f4 = reinterpret_cast<float4*>(dst);
    for (int i = static_cast<int>(threadIdx.x); i < n_vecs; i += kElemBlockThreads) {
        const uint4 raw = src_u4[i];
        const float2 p0 = bf16x2_bits_to_f32x2(raw.x);
        const float2 p1 = bf16x2_bits_to_f32x2(raw.y);
        const float2 p2 = bf16x2_bits_to_f32x2(raw.z);
        const float2 p3 = bf16x2_bits_to_f32x2(raw.w);
        dst_f4[i * 2] = make_float4(p0.x, p0.y, p1.x, p1.y);
        dst_f4[(i * 2) + 1] = make_float4(p2.x, p2.y, p3.x, p3.y);
    }

    kernels::pdl_launch_dependents();
}

__global__ void __launch_bounds__(kArgmaxStage1Threads)
    mtp_argmax_stage1_kernel(const float* logits, int vocab_size, ArgmaxPair* partials) {
    kernels::pdl_wait();

    const int tid = static_cast<int>(threadIdx.x);
    const int global_tid = (static_cast<int>(blockIdx.x) * kArgmaxStage1Threads) + tid;
    const int stride = static_cast<int>(gridDim.x) * kArgmaxStage1Threads;

    float best_val = -INFINITY;
    int32_t best_id = -1;

    const int vec_count = vocab_size / 4;
    const auto* logits_f4 = reinterpret_cast<const float4*>(logits);
    for (int v = global_tid; v < vec_count; v += stride) {
        const float4 quad = logits_f4[v];
        const int32_t base_id = v * 4;
        if (!isnan(quad.x) && is_better_argmax(quad.x, base_id, best_val, best_id)) {
            best_val = quad.x;
            best_id = base_id;
        }
        if (!isnan(quad.y) && is_better_argmax(quad.y, base_id + 1, best_val, best_id)) {
            best_val = quad.y;
            best_id = base_id + 1;
        }
        if (!isnan(quad.z) && is_better_argmax(quad.z, base_id + 2, best_val, best_id)) {
            best_val = quad.z;
            best_id = base_id + 2;
        }
        if (!isnan(quad.w) && is_better_argmax(quad.w, base_id + 3, best_val, best_id)) {
            best_val = quad.w;
            best_id = base_id + 3;
        }
    }

    const int tail_base = vec_count * 4;
    if (blockIdx.x == 0U && (tail_base + tid) < vocab_size) {
        const int32_t id = tail_base + tid;
        const float val = logits[id];
        if (!isnan(val) && is_better_argmax(val, id, best_val, best_id)) {
            best_val = val;
            best_id = id;
        }
    }

    warp_reduce_argmax(best_val, best_id);

    __shared__ float s_val[kArgmaxWarps];
    __shared__ int32_t s_id[kArgmaxWarps];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        s_val[warp] = best_val;
        s_id[warp] = best_id;
    }
    __syncthreads();

    if (warp == 0) {
        float w_val = (lane < kArgmaxWarps) ? s_val[lane] : -INFINITY;
        int32_t w_id = (lane < kArgmaxWarps) ? s_id[lane] : -1;
        warp_reduce_argmax(w_val, w_id);
        if (lane == 0) {
            partials[blockIdx.x] = ArgmaxPair{.val = w_val, .id = w_id};
        }
    }

    kernels::pdl_launch_dependents();
}

__global__ void __launch_bounds__(kArgmaxStage2Threads)
    mtp_argmax_stage2_kernel(const ArgmaxPair* partials, int num_partials,
                             int32_t* d_draft_tokens_out, int step_idx, int32_t* d_cur_token) {
    kernels::pdl_wait();

    const int tid = static_cast<int>(threadIdx.x);
    float best_val = -INFINITY;
    int32_t best_id = -1;
    if (tid < num_partials) {
        const ArgmaxPair p = partials[tid];
        best_val = p.val;
        best_id = p.id;
    }

    warp_reduce_argmax(best_val, best_id);

    __shared__ float s_val[2];
    __shared__ int32_t s_id[2];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        s_val[warp] = best_val;
        s_id[warp] = best_id;
    }
    __syncthreads();

    if (tid == 0) {
        float win_val = s_val[0];
        int32_t win_id = s_id[0];
        if (is_better_argmax(s_val[1], s_id[1], win_val, win_id)) {
            win_id = s_id[1];
        }
        const int32_t final_tok = (win_id >= 0) ? win_id : 0;
        d_draft_tokens_out[step_idx] = final_tok;
        d_cur_token[0] = final_tok;
    }

    kernels::pdl_launch_dependents();
}

__global__ void __launch_bounds__(kSoftmaxStage1Threads)
    mtp_softmax_sample_stage1_kernel(const float* logits, int vocab_size,
                                     const float* d_temperature, SoftmaxChunkPartial* partials) {
    kernels::pdl_wait();

    const int chunk_id = static_cast<int>(blockIdx.x);
    const int total_f4 = vocab_size / 4;
    const int f4_per_chunk = (total_f4 + kSoftmaxBlocks - 1) / kSoftmaxBlocks;
    const int elems_per_chunk = (f4_per_chunk > 0) ? (f4_per_chunk * 4) : 4;
    const int chunk_start =
        (chunk_id * elems_per_chunk < vocab_size) ? (chunk_id * elems_per_chunk) : vocab_size;
    const int next_start = (chunk_id + 1) * elems_per_chunk;
    const int chunk_end =
        (chunk_id == kSoftmaxBlocks - 1 || next_start > vocab_size) ? vocab_size : next_start;

    const float inv_t = 1.0F / d_temperature[0];
    const int chunk_len = chunk_end - chunk_start;
    const bool vec4_ok =
        (chunk_len >= 4) && ((reinterpret_cast<uintptr_t>(logits + chunk_start) & 15U) == 0U);

    float local_max = -INFINITY;
    int32_t local_argmax = -1;
    float local_sum_exp = 0.0F;

    int scalar_start = chunk_start;
    if (vec4_ok) {
        const int n_vec = chunk_len / 4;
        scalar_start = chunk_start + (n_vec * 4);
        const auto* chunk_f4 = reinterpret_cast<const float4*>(logits + chunk_start);
        for (int v = static_cast<int>(threadIdx.x); v < n_vec; v += kSoftmaxStage1Threads) {
            const int32_t id0 = chunk_start + (v * 4);
            const float4 raw = chunk_f4[v];
            mtp_online_softmax_update(raw.x * inv_t, id0, local_max, local_argmax, local_sum_exp);
            mtp_online_softmax_update(raw.y * inv_t, id0 + 1, local_max, local_argmax,
                                      local_sum_exp);
            mtp_online_softmax_update(raw.z * inv_t, id0 + 2, local_max, local_argmax,
                                      local_sum_exp);
            mtp_online_softmax_update(raw.w * inv_t, id0 + 3, local_max, local_argmax,
                                      local_sum_exp);
        }
    }
    for (int id = scalar_start + static_cast<int>(threadIdx.x); id < chunk_end;
         id += kSoftmaxStage1Threads) {
        mtp_online_softmax_update(logits[id] * inv_t, id, local_max, local_argmax, local_sum_exp);
    }

    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int warp = static_cast<int>(threadIdx.x >> 5U);

    float w_max = local_max;
    int32_t w_argmax = local_argmax;
    warp_reduce_argmax(w_max, w_argmax);
    const float scaled_sum =
        (local_argmax >= 0 && w_argmax >= 0) ? (local_sum_exp * expf(local_max - w_max)) : 0.0F;
    const float w_sum = warp_sum_f32_deterministic(scaled_sum);

    __shared__ float smem_w_max[kSoftmaxWarps];
    __shared__ int32_t smem_w_id[kSoftmaxWarps];
    __shared__ float smem_w_sum[kSoftmaxWarps];
    if (lane == 0) {
        smem_w_max[warp] = w_max;
        smem_w_id[warp] = w_argmax;
        smem_w_sum[warp] = w_sum;
    }
    __syncthreads();

    if (threadIdx.x == 0U) {
        float c_max = -INFINITY;
        int32_t c_argmax = -1;
#pragma unroll
        for (int w = 0; w < kSoftmaxWarps; ++w) {
            if (is_better_argmax(smem_w_max[w], smem_w_id[w], c_max, c_argmax)) {
                c_max = smem_w_max[w];
                c_argmax = smem_w_id[w];
            }
        }
        float c_sum = 0.0F;
        if (c_argmax >= 0) {
#pragma unroll
            for (int w = 0; w < kSoftmaxWarps; ++w) {
                if (smem_w_id[w] >= 0) {
                    c_sum += smem_w_sum[w] * expf(smem_w_max[w] - c_max);
                }
            }
        }
        partials[chunk_id] = SoftmaxChunkPartial{
            .max_val = c_max,
            .argmax_id = c_argmax,
            .sum_exp = c_sum,
            .chunk_start = chunk_start,
            .chunk_end = chunk_end,
            .pad0 = 0,
            .pad1 = 0,
            .pad2 = 0,
        };
    }

    kernels::pdl_launch_dependents();
}

__global__ void __launch_bounds__(kSoftmaxStage2Threads)
    mtp_softmax_sample_stage2_kernel(const float* logits, const SoftmaxChunkPartial* partials,
                                     const uint64_t* d_seed, const uint64_t* d_step_idx,
                                     const float* d_temperature, int32_t* d_draft_tokens_out,
                                     int draft_step, int32_t* d_cur_token) {
    kernels::pdl_wait();

    __shared__ float smem_max[kSoftmaxBlocks];
    __shared__ int32_t smem_argmax[kSoftmaxBlocks];
    __shared__ float smem_sum[kSoftmaxBlocks];
    __shared__ int32_t smem_start[kSoftmaxBlocks];
    __shared__ int32_t smem_end[kSoftmaxBlocks];
    __shared__ double smem_mass[kSoftmaxBlocks];

    __shared__ double smem_warp_f64[kSoftmaxWarps];
    __shared__ int32_t smem_warp_i32[kSoftmaxWarps];
    __shared__ uint32_t smem_warp_cross[kSoftmaxWarps];

    __shared__ double smem_win_max;
    __shared__ double smem_u_chunk;
    __shared__ double smem_win_target;
    __shared__ double smem_block_f64;
    __shared__ int32_t smem_win_start;
    __shared__ int32_t smem_win_end;
    __shared__ int32_t smem_sampled_id;
    __shared__ int32_t smem_found;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < kSoftmaxBlocks) {
        const SoftmaxChunkPartial& p = partials[tid];
        smem_max[tid] = p.max_val;
        smem_argmax[tid] = p.argmax_id;
        smem_sum[tid] = p.sum_exp;
        smem_start[tid] = p.chunk_start;
        smem_end[tid] = p.chunk_end;
    }
    __syncthreads();

    if (tid == 0) {
        float g_max = -INFINITY;
        int32_t g_argmax = -1;
        for (int c = 0; c < kSoftmaxBlocks; ++c) {
            if (is_better_argmax(smem_max[c], smem_argmax[c], g_max, g_argmax)) {
                g_max = smem_max[c];
                g_argmax = smem_argmax[c];
            }
        }

        double total_mass = 0.0;
        if (g_argmax >= 0) {
            const double g_max_f64 = static_cast<double>(g_max);
            for (int c = 0; c < kSoftmaxBlocks; ++c) {
                double m = 0.0;
                if (smem_argmax[c] >= 0 && smem_sum[c] > 0.0F) {
                    m = static_cast<double>(smem_sum[c]) *
                        exp(static_cast<double>(smem_max[c]) - g_max_f64);
                }
                smem_mass[c] = m;
                total_mass += m;
            }
        }

        smem_win_start = 0;
        smem_win_end = 0;
        smem_win_max = 0.0;
        smem_u_chunk = 0.0;
        smem_sampled_id = (g_argmax >= 0) ? g_argmax : 0;
        smem_found = 0;

        if (g_argmax >= 0 && total_mass > 0.0) {
            const uint2 rng =
                mtp_philox4x32_10_pair(d_seed[0], d_step_idx[0],
                                       kMtpDraftPhiloxSaltBase + static_cast<uint32_t>(draft_step));
            const uint64_t r53 =
                (static_cast<uint64_t>(rng.x) << 21U) | static_cast<uint64_t>(rng.y >> 11U);
            const double u = static_cast<double>(r53) * (1.0 / 9007199254740992.0);
            const double target = u * total_mass;

            int win_chunk = -1;
            double prefix = 0.0;
            for (int c = 0; c < kSoftmaxBlocks; ++c) {
                if (smem_mass[c] > 0.0) {
                    win_chunk = c;
                    if (prefix + smem_mass[c] > target) {
                        break;
                    }
                    prefix += smem_mass[c];
                }
            }
            if (win_chunk >= 0 && smem_mass[win_chunk] > 0.0) {
                double u_chunk = (target - prefix) / smem_mass[win_chunk];
                if (u_chunk < 0.0) {
                    u_chunk = 0.0;
                } else if (u_chunk >= 1.0) {
                    u_chunk = 0.9999999999999999;
                }
                smem_win_start = smem_start[win_chunk];
                smem_win_end = smem_end[win_chunk];
                smem_win_max = static_cast<double>(smem_max[win_chunk]);
                smem_u_chunk = u_chunk;
                smem_sampled_id = smem_argmax[win_chunk];
            }
        }
    }
    __syncthreads();

    const int win_start = smem_win_start;
    const int win_end = smem_win_end;
    if (win_start < win_end) {
        const double inv_t_f64 = 1.0 / static_cast<double>(d_temperature[0]);
        const double win_max_f64 = smem_win_max;
        const uint32_t lane = threadIdx.x & 31U;
        const int warp = static_cast<int>(threadIdx.x >> 5U);

        // Pass A: exact FP64 sum over the single winning chunk (<= 4096 floats in L2).
        double local_sum = 0.0;
        int32_t local_last_id = -1;
        for (int id = win_start + tid; id < win_end; id += kSoftmaxStage2Threads) {
            const float raw = logits[id];
            if (isfinite(raw)) {
                const double w = exp((static_cast<double>(raw) * inv_t_f64) - win_max_f64);
                if (w > 0.0) {
                    local_sum += w;
                    local_last_id = id;
                }
            }
        }
        const double w_sum = warp_sum_f64_deterministic(local_sum);
        const int32_t w_last_id = warp_max_i32(local_last_id);
        if (lane == 0U) {
            smem_warp_f64[warp] = w_sum;
            smem_warp_i32[warp] = w_last_id;
        }
        __syncthreads();

        if (tid == 0) {
            double total_win = 0.0;
            int32_t last_valid = smem_sampled_id;
#pragma unroll
            for (int w = 0; w < kSoftmaxWarps; ++w) {
                total_win += smem_warp_f64[w];
                if (smem_warp_i32[w] > last_valid) {
                    last_valid = smem_warp_i32[w];
                }
            }
            smem_win_target = smem_u_chunk * total_win;
            smem_sampled_id = last_valid;
        }
        __syncthreads();

        // Pass B: deterministic inclusive scan inside winning chunk to select exact draw.
        const double win_target = smem_win_target;
        double running = 0.0;
        for (int base = win_start; base < win_end; base += kSoftmaxStage2Threads) {
            const int id = base + tid;
            double w = 0.0;
            if (id < win_end) {
                const float raw = logits[id];
                if (isfinite(raw)) {
                    w = exp((static_cast<double>(raw) * inv_t_f64) - win_max_f64);
                }
            }

            const double warp_inc = warp_inclusive_scan_f64(w);
            if (lane == 31U) {
                smem_warp_f64[warp] = warp_inc;
            }
            __syncthreads();

            if (tid == 0) {
                double acc = 0.0;
#pragma unroll
                for (int w_idx = 0; w_idx < kSoftmaxWarps; ++w_idx) {
                    const double cur = smem_warp_f64[w_idx];
                    smem_warp_f64[w_idx] = acc;
                    acc += cur;
                }
                smem_block_f64 = acc;
            }
            __syncthreads();

            const double block_total = smem_block_f64;
            if (running + block_total > win_target) {
                const double block_inc = warp_inc + smem_warp_f64[warp];
                const bool crossed = (w > 0.0) && (running + block_inc > win_target);
                const uint32_t cross_mask = __ballot_sync(0xFFFFFFFFU, crossed);
                if (lane == 0U) {
                    smem_warp_cross[warp] = cross_mask;
                }
                __syncthreads();
                if (tid == 0) {
#pragma unroll
                    for (int w_idx = 0; w_idx < kSoftmaxWarps; ++w_idx) {
                        if (smem_warp_cross[w_idx] != 0U) {
                            const int first_lane = __ffs(smem_warp_cross[w_idx]) - 1;
                            smem_sampled_id = base + (w_idx * 32) + first_lane;
                            smem_found = 1;
                            break;
                        }
                    }
                }
                __syncthreads();
                if (smem_found != 0) {
                    break;
                }
            }
            running += block_total;
            __syncthreads();
        }
    }

    if (tid == 0) {
        const int32_t final_tok = smem_sampled_id;
        d_draft_tokens_out[draft_step] = final_tok;
        d_cur_token[0] = final_tok;
    }

    kernels::pdl_launch_dependents();
}

[[nodiscard]] warp_status_t
launch_mtp_embed_concat(const __nv_bfloat16* embed_table, const int32_t* d_token_id,
                        const __nv_bfloat16* d_h_in, __nv_bfloat16* d_concat_out,
                        int backbone_hidden, int64_t vocab_size, float embed_scale,
                        cudaStream_t stream) noexcept {
    if (((backbone_hidden % 8) == 0) && is_aligned_16(embed_table) && is_aligned_16(d_h_in) &&
        is_aligned_16(d_concat_out)) {
        return kernels::launch_pdl(mtp_embed_concat_bf16_vec_kernel, dim3(2U),
                                   dim3(kElemBlockThreads), 0U, stream, embed_table, d_token_id,
                                   d_h_in, d_concat_out, backbone_hidden, vocab_size, embed_scale);
    }
    return kernels::launch_pdl(mtp_embed_concat_bf16_scalar_kernel, dim3(2U),
                               dim3(kElemBlockThreads), 0U, stream, embed_table, d_token_id, d_h_in,
                               d_concat_out, backbone_hidden, vocab_size, embed_scale);
}

[[nodiscard]] warp_status_t launch_mtp_argmax(const float* logits, int vocab_size,
                                              void* argmax_scratch, int32_t* d_draft_tokens_out,
                                              int step_idx, int32_t* d_cur_token,
                                              cudaStream_t stream) noexcept {
    auto* partials = static_cast<ArgmaxPair*>(argmax_scratch);
    if (const warp_status_t st = kernels::launch_pdl(mtp_argmax_stage1_kernel, dim3(kArgmaxBlocks),
                                                     dim3(kArgmaxStage1Threads), 0U, stream, logits,
                                                     vocab_size, partials);
        st != WARP_OK) {
        return st;
    }
    return kernels::launch_pdl(mtp_argmax_stage2_kernel, dim3(1U), dim3(kArgmaxStage2Threads), 0U,
                               stream, partials, kArgmaxBlocks, d_draft_tokens_out, step_idx,
                               d_cur_token);
}

[[nodiscard]] warp_status_t
launch_mtp_softmax_sample(const float* logits, int vocab_size, const uint64_t* d_seed,
                          const uint64_t* d_step_idx, const float* d_temperature,
                          void* softmax_scratch, int32_t* d_draft_tokens_out, int draft_step,
                          int32_t* d_cur_token, cudaStream_t stream) noexcept {
    auto* partials = static_cast<SoftmaxChunkPartial*>(softmax_scratch);
    if (const warp_status_t st = kernels::launch_pdl(
            mtp_softmax_sample_stage1_kernel, dim3(kSoftmaxBlocks), dim3(kSoftmaxStage1Threads), 0U,
            stream, logits, vocab_size, d_temperature, partials);
        st != WARP_OK) {
        return st;
    }
    return kernels::launch_pdl(
        mtp_softmax_sample_stage2_kernel, dim3(1U), dim3(kSoftmaxStage2Threads), 0U, stream, logits,
        partials, d_seed, d_step_idx, d_temperature, d_draft_tokens_out, draft_step, d_cur_token);
}

[[nodiscard]] warp_status_t mtp_linear_bf16(const __nv_bfloat16* x, const MtpLinearWeight& w,
                                            __nv_bfloat16* out, int sm_count, void* scratch,
                                            size_t scratch_bytes, cudaStream_t stream) noexcept {
    return kernels::w4a16_decode_gemm_bf16(x, w.codes, w.scales, out, 1LL, w.n, w.k, sm_count,
                                           scratch, scratch_bytes, stream);
}

[[nodiscard]] size_t mtp_linear_scratch_bytes(const MtpLinearWeight& w, int sm_count) noexcept {
    return kernels::w4a16_decode_scratch_bytes(1LL, w.n, w.k, sm_count);
}

struct StreamSyncOnError {
    cudaStream_t stream = nullptr;
    bool armed = false;

    explicit StreamSyncOnError(cudaStream_t s) noexcept : stream(s) {}
    ~StreamSyncOnError() noexcept {
        if (armed) {
            (void)cudaStreamSynchronize(stream);
        }
    }

    StreamSyncOnError(const StreamSyncOnError&) = delete;
    StreamSyncOnError& operator=(const StreamSyncOnError&) = delete;
    StreamSyncOnError(StreamSyncOnError&&) = delete;
    StreamSyncOnError& operator=(StreamSyncOnError&&) = delete;
};

[[nodiscard]] bool validate_target_views(const scheduler::TargetFrozenKvViews& views,
                                         const MtpConfig& cfg, bool has_swa, bool has_global,
                                         bool global_k_eq_v) noexcept {
    if (views.d_embed_table == nullptr || views.vocab_size != cfg.vocab_size ||
        views.hidden_size != cfg.backbone_hidden_size || !std::isfinite(views.embed_scale) ||
        views.embed_scale <= 0.0F) {
        return false;
    }
    if (has_swa &&
        (views.swa_rope_tab.head_dim != cfg.head_dim || views.swa_rope_tab.lo == nullptr ||
         views.swa_rope_tab.hi == nullptr || views.swa_rope_tab.max_positions <= 0LL)) {
        return false;
    }
    if (has_global) {
        if (views.global_rope_tab.head_dim != cfg.global_head_dim ||
            views.global_rope_tab.lo == nullptr || views.global_rope_tab.hi == nullptr ||
            views.global_rope_tab.max_positions <= 0LL) {
            return false;
        }
        if (global_k_eq_v && views.d_last_global_k_norm_w == nullptr) {
            return false;
        }
    }
    return true;
}

} // namespace

Gemma4MtpDrafter::~Gemma4MtpDrafter() noexcept {
    invalidate_graphs();
    release_runtime_resources();
}

Result<std::unique_ptr<Gemma4MtpDrafter>> Gemma4MtpDrafter::create(const Gemma4MtpOptions& opts) {
    if (opts.warp_file == nullptr || opts.reservoir == nullptr || opts.quiescer == nullptr ||
        opts.cublaslt == nullptr || opts.sm_count <= 0 || opts.max_context_tokens <= 0) {
        return Result<std::unique_ptr<Gemma4MtpDrafter>>::failure(
            "Gemma4MtpOptions missing required runtime pointers or valid geometry");
    }

    auto weights_res = Gemma4MtpWeights::create(*opts.warp_file, *opts.reservoir, *opts.quiescer,
                                                opts.target_views.hidden_size,
                                                opts.target_views.vocab_size, opts.start_enabled);
    if (!weights_res.ok()) {
        return Result<std::unique_ptr<Gemma4MtpDrafter>>::failure(std::move(weights_res.error));
    }

    auto out = std::make_unique<Gemma4MtpDrafter>(PrivateTag{});
    out->weights_ = std::move(*weights_res.value);
    out->quiescer_ = opts.quiescer;
    out->cublaslt_ = opts.cublaslt;
    out->shared_cublaslt_pipeline_ = opts.cublaslt_pipeline;
    out->swa_kv_arena_ = opts.swa_kv_arena;
    out->global_kv_arena_ = opts.global_kv_arena;
    out->swa_attn_cfg_ = opts.swa_attn_cfg;
    out->global_attn_cfg_ = opts.global_attn_cfg;
    out->target_views_ = opts.target_views;
    out->sm_count_ = opts.sm_count;
    out->requested_max_context_tokens_ = opts.max_context_tokens;

    const MtpConfig& cfg = out->weights_->config();
    for (const bool is_global : cfg.layer_is_global) {
        if (is_global) {
            out->has_global_layers_ = true;
        } else {
            out->has_swa_layers_ = true;
        }
    }

    if ((out->has_swa_layers_ && out->swa_kv_arena_ == nullptr) ||
        (out->has_global_layers_ && out->global_kv_arena_ == nullptr)) {
        return Result<std::unique_ptr<Gemma4MtpDrafter>>::failure(
            "Gemma4MtpOptions missing required target KvArena pointer");
    }
    if (!validate_target_views(out->target_views_, cfg, out->has_swa_layers_,
                               out->has_global_layers_, out->global_attn_cfg_.k_eq_v)) {
        return Result<std::unique_ptr<Gemma4MtpDrafter>>::failure(
            "Gemma4MtpOptions::target_views incompatible with drafter/mtp config");
    }

    if (const warp_status_t cap_st = out->compute_kv_capacities(); cap_st != WARP_OK) {
        return Result<std::unique_ptr<Gemma4MtpDrafter>>::failure(
            std::format("invalid MTP KV/attention geometry (status={})", static_cast<int>(cap_st)));
    }

    out->lm_head_key_ = CublasLtAlgoKey{
        .precision = CublasLtPrecision::MXFP8,
        .n = static_cast<uint64_t>(cfg.vocab_size),
        .k = static_cast<uint64_t>(cfg.hidden_size),
        .regime = CublasLtRegime::Decode,
        .output_dtype = CublasLtOutputDtype::FP32,
        .output_layout = CublasLtOutputLayout::RowMajor,
    };

    if (opts.start_enabled) {
        if (const warp_status_t ws_st = out->alloc_runtime_resources(); ws_st != WARP_OK) {
            (void)out->weights_->set_mapped(false);
            return Result<std::unique_ptr<Gemma4MtpDrafter>>::failure(std::format(
                "failed to allocate MTP runtime workspace (status={})", static_cast<int>(ws_st)));
        }
        if (const warp_status_t prep_st = out->ensure_kernels_prepared(nullptr);
            prep_st != WARP_OK) {
            out->release_runtime_resources();
            (void)out->weights_->set_mapped(false);
            return Result<std::unique_ptr<Gemma4MtpDrafter>>::failure(std::format(
                "failed to prepare MTP kernels/cuBLASLt (status={})", static_cast<int>(prep_st)));
        }
    }

    return Result<std::unique_ptr<Gemma4MtpDrafter>>::success(std::move(out));
}

bool Gemma4MtpDrafter::is_ready() const noexcept {
    return weights_ != nullptr && weights_->is_mapped() && workspace_.data() != nullptr &&
           active_cublaslt_pipeline_ != nullptr && active_cublaslt_pipeline_->valid();
}

uint64_t Gemma4MtpDrafter::vram_bytes() const noexcept {
    return (weights_ != nullptr) ? weights_->vram_bytes() : 0ULL;
}

VirtualArena* Gemma4MtpDrafter::weight_arena() noexcept {
    return (weights_ != nullptr) ? weights_->arena() : nullptr;
}

void Gemma4MtpDrafter::invalidate_graphs() noexcept {
    // Eager-only MTP drafter holds no captured CUDA graphs.
}

warp_status_t Gemma4MtpDrafter::compute_kv_capacities() noexcept {
    const MtpConfig& cfg = weights_->config();
    int64_t eff_max = static_cast<int64_t>(requested_max_context_tokens_);

    if (has_swa_layers_) {
        if (swa_attn_cfg_.n_head != cfg.num_attention_heads ||
            swa_attn_cfg_.n_kv != cfg.num_key_value_heads ||
            swa_attn_cfg_.head_dim != cfg.head_dim ||
            swa_attn_cfg_.window_size != cfg.sliding_window) {
            return WARP_ERR_INVALID_ARG;
        }
        if (const warp_status_t st = attn::compute_kv_block_geometry(swa_attn_cfg_, swa_geom_);
            st != WARP_OK) {
            return st;
        }
        eff_max = std::min(eff_max, target_views_.swa_rope_tab.max_positions);
    }

    if (has_global_layers_) {
        if (global_attn_cfg_.n_head != cfg.num_attention_heads ||
            global_attn_cfg_.n_kv != cfg.num_global_key_value_heads ||
            global_attn_cfg_.head_dim != cfg.global_head_dim) {
            return WARP_ERR_INVALID_ARG;
        }
        if (const warp_status_t st =
                attn::compute_kv_block_geometry(global_attn_cfg_, global_geom_);
            st != WARP_OK) {
            return st;
        }
        eff_max = std::min(eff_max, target_views_.global_rope_tab.max_positions);
    }

    if (eff_max <= 0LL || eff_max > static_cast<int64_t>(std::numeric_limits<int>::max())) {
        return WARP_ERR_INVALID_ARG;
    }
    effective_max_kv_len_ = static_cast<int>(eff_max);

    if (has_swa_layers_) {
        const int swa_span = (swa_attn_cfg_.ring_capacity_tokens > 0)
                                 ? swa_attn_cfg_.ring_capacity_tokens
                                 : effective_max_kv_len_;
        max_swa_blocks_cap_ = (swa_span + swa_geom_.block_tokens - 1) / swa_geom_.block_tokens;
    } else {
        max_swa_blocks_cap_ = 0;
    }

    if (has_global_layers_) {
        max_global_blocks_cap_ =
            (effective_max_kv_len_ + global_geom_.block_tokens - 1) / global_geom_.block_tokens;
    } else {
        max_global_blocks_cap_ = 0;
    }

    return WARP_OK;
}

warp_status_t Gemma4MtpDrafter::alloc_runtime_resources() noexcept {
    release_runtime_resources();

    try {
        if (shared_cublaslt_pipeline_ != nullptr) {
            if (!shared_cublaslt_pipeline_->valid()) {
                return WARP_ERR_INVALID_ARG;
            }
            active_cublaslt_pipeline_ = shared_cublaslt_pipeline_;
        } else {
            auto ws_res = CudaDeviceArena::allocate(kPrivateCublasLtWorkspaceBytes);
            if (!ws_res.ok()) {
                return WARP_ERR_OUT_OF_MEMORY;
            }
            own_cublaslt_workspace_ = std::move(*ws_res.value);
            if (const warp_status_t st = own_cublaslt_pipeline_.init(
                    CublasLtSession::shared(),
                    static_cast<std::byte*>(own_cublaslt_workspace_.data()),
                    own_cublaslt_workspace_.size());
                st != WARP_OK) {
                own_cublaslt_workspace_ = CudaDeviceArena{};
                return st;
            }
            active_cublaslt_pipeline_ = &own_cublaslt_pipeline_;
        }

        const MtpConfig& cfg = weights_->config();
        const auto h = static_cast<size_t>(cfg.hidden_size);
        const auto e = static_cast<size_t>(cfg.backbone_hidden_size);
        const auto ffn = static_cast<size_t>(cfg.intermediate_size);
        const size_t max_q_cols = static_cast<size_t>(cfg.num_attention_heads) *
                                  static_cast<size_t>(std::max(cfg.head_dim, cfg.global_head_dim));
        const size_t swa_table_entries =
            static_cast<size_t>(max_swa_blocks_cap_) *
            static_cast<size_t>(std::max(1, swa_geom_.block_ids_per_logical_block));
        const size_t global_table_entries =
            static_cast<size_t>(max_global_blocks_cap_) *
            static_cast<size_t>(std::max(1, global_geom_.block_ids_per_logical_block));

        d_gemm_split_scratch_bytes_ =
            std::max(mtp_linear_scratch_bytes(weights_->pre_projection(), sm_count_),
                     mtp_linear_scratch_bytes(weights_->post_projection(), sm_count_));
        for (const MtpLayerWeights& lw : weights_->layers()) {
            d_gemm_split_scratch_bytes_ = std::max({
                d_gemm_split_scratch_bytes_,
                mtp_linear_scratch_bytes(lw.q_proj, sm_count_),
                mtp_linear_scratch_bytes(lw.o_proj, sm_count_),
                mtp_linear_scratch_bytes(lw.gate_up_proj, sm_count_),
                mtp_linear_scratch_bytes(lw.down_proj, sm_count_),
            });
        }

        size_t swa_split_bytes = 0U;
        if (has_swa_layers_) {
            const int swa_active =
                attn::compute_active_kv_len(effective_max_kv_len_, swa_attn_cfg_.window_size);
            swa_split_bytes =
                attn::attn_decode_scratch_bytes(1, cfg.num_attention_heads, cfg.head_dim,
                                                swa_active, cfg.num_key_value_heads, sm_count_);
        }
        size_t global_split_bytes = 0U;
        if (has_global_layers_) {
            const int global_active =
                attn::compute_active_kv_len(effective_max_kv_len_, global_attn_cfg_.window_size);
            global_split_bytes = attn::attn_decode_scratch_bytes(
                1, cfg.num_attention_heads, cfg.global_head_dim, global_active,
                cfg.num_global_key_value_heads, sm_count_);
        }
        d_attn_split_scratch_bytes_ = std::max(swa_split_bytes, global_split_bytes);

        const size_t mxfp8_scale_bytes = kernels::mxfp8_scale_buffer_bytes(1LL, cfg.hidden_size);
        const size_t argmax_bytes =
            std::max(static_cast<size_t>(kArgmaxBlocks) * sizeof(ArgmaxPair),
                     static_cast<size_t>(kSoftmaxBlocks) * sizeof(SoftmaxChunkPartial));
        const size_t logits_row_bytes = static_cast<size_t>(cfg.vocab_size) * sizeof(float);

        size_t cursor = 0U;
        auto push_off = [&](size_t bytes, size_t& out_off) noexcept -> bool {
            if (!checked_align_up_pow2(cursor, kWorkspaceAlign, out_off)) {
                return false;
            }
            return checked_add(out_off, std::max<size_t>(1U, bytes), cursor);
        };

        size_t off_in_anchor = 0U;
        size_t off_in_pos = 0U;
        size_t off_in_kv = 0U;
        size_t off_cur_tok = 0U;
        size_t off_out_toks = 0U;
        size_t off_in_sample_state = 0U;
        size_t off_in_xnorm = 0U;
        size_t off_in_swa_tbl = 0U;
        size_t off_in_global_tbl = 0U;
        size_t off_concat = 0U;
        size_t off_pre_out = 0U;
        size_t off_res = 0U;
        size_t off_norm = 0U;
        size_t off_q = 0U;
        size_t off_q_rot = 0U;
        size_t off_attn_out = 0U;
        size_t off_o_out = 0U;
        size_t off_gate_up = 0U;
        size_t off_geglu = 0U;
        size_t off_post_proj = 0U;
        size_t off_mxfp8_codes = 0U;
        size_t off_mxfp8_scales = 0U;
        size_t off_gemm_scratch = 0U;
        size_t off_attn_scratch = 0U;
        size_t off_argmax = 0U;
        size_t off_logits_row = 0U;
        size_t total_bytes = 0U;

        const bool ok =
            push_off(sizeof(int32_t), off_in_anchor) && push_off(sizeof(int32_t), off_in_pos) &&
            push_off(sizeof(int32_t), off_in_kv) && push_off(sizeof(int32_t), off_cur_tok) &&
            push_off(static_cast<size_t>(kMaxSpecDraftTokens) * sizeof(int32_t), off_out_toks) &&
            push_off(sizeof(MtpDraftSampleState), off_in_sample_state) &&
            push_off(e * sizeof(__nv_bfloat16), off_in_xnorm) &&
            push_off(std::max<size_t>(1U, swa_table_entries) * sizeof(uint32_t), off_in_swa_tbl) &&
            push_off(std::max<size_t>(1U, global_table_entries) * sizeof(uint32_t),
                     off_in_global_tbl) &&
            push_off(2U * e * sizeof(__nv_bfloat16), off_concat) &&
            push_off(h * sizeof(__nv_bfloat16), off_pre_out) &&
            push_off(h * sizeof(float), off_res) && push_off(h * sizeof(__nv_bfloat16), off_norm) &&
            push_off(max_q_cols * sizeof(__nv_bfloat16), off_q) &&
            push_off(max_q_cols * sizeof(__nv_bfloat16), off_q_rot) &&
            push_off(max_q_cols * sizeof(__nv_bfloat16), off_attn_out) &&
            push_off(h * sizeof(__nv_bfloat16), off_o_out) &&
            push_off(2U * ffn * sizeof(__nv_bfloat16), off_gate_up) &&
            push_off(ffn * sizeof(__nv_bfloat16), off_geglu) &&
            push_off(e * sizeof(__nv_bfloat16), off_post_proj) &&
            push_off(h * sizeof(uint8_t), off_mxfp8_codes) &&
            push_off(mxfp8_scale_bytes, off_mxfp8_scales) &&
            push_off(std::max<size_t>(1U, d_gemm_split_scratch_bytes_), off_gemm_scratch) &&
            push_off(std::max<size_t>(1U, d_attn_split_scratch_bytes_), off_attn_scratch) &&
            push_off(argmax_bytes, off_argmax) && push_off(logits_row_bytes, off_logits_row) &&
            checked_align_up_pow2(cursor, kWorkspaceAlign, total_bytes);
        if (!ok) {
            release_runtime_resources();
            return WARP_ERR_INVALID_ARG;
        }

        auto arena_res = CudaDeviceArena::allocate(total_bytes);
        if (!arena_res.ok()) {
            release_runtime_resources();
            return WARP_ERR_OUT_OF_MEMORY;
        }
        workspace_ = std::move(*arena_res.value);
        auto* base = static_cast<std::byte*>(workspace_.data());

        d_in_anchor_token_ = reinterpret_cast<int32_t*>(base + off_in_anchor);
        d_in_position_ = reinterpret_cast<int32_t*>(base + off_in_pos);
        d_in_kv_len_ = reinterpret_cast<int32_t*>(base + off_in_kv);
        d_cur_token_ = reinterpret_cast<int32_t*>(base + off_cur_tok);
        d_out_draft_tokens_ = reinterpret_cast<int32_t*>(base + off_out_toks);
        d_in_sample_state_ = reinterpret_cast<MtpDraftSampleState*>(base + off_in_sample_state);
        d_in_target_x_norm_ = reinterpret_cast<__nv_bfloat16*>(base + off_in_xnorm);
        d_in_swa_block_table_ = reinterpret_cast<uint32_t*>(base + off_in_swa_tbl);
        d_in_global_block_table_ = reinterpret_cast<uint32_t*>(base + off_in_global_tbl);
        d_concat_bf16_ = reinterpret_cast<__nv_bfloat16*>(base + off_concat);
        d_pre_out_bf16_ = reinterpret_cast<__nv_bfloat16*>(base + off_pre_out);
        d_residual_f32_ = reinterpret_cast<float*>(base + off_res);
        d_norm_bf16_ = reinterpret_cast<__nv_bfloat16*>(base + off_norm);
        d_q_bf16_ = reinterpret_cast<__nv_bfloat16*>(base + off_q);
        d_q_rot_bf16_ = reinterpret_cast<__nv_bfloat16*>(base + off_q_rot);
        d_attn_out_bf16_ = reinterpret_cast<__nv_bfloat16*>(base + off_attn_out);
        d_o_out_bf16_ = reinterpret_cast<__nv_bfloat16*>(base + off_o_out);
        d_gate_up_bf16_ = reinterpret_cast<__nv_bfloat16*>(base + off_gate_up);
        d_geglu_bf16_ = reinterpret_cast<__nv_bfloat16*>(base + off_geglu);
        d_post_proj_bf16_ = reinterpret_cast<__nv_bfloat16*>(base + off_post_proj);
        d_mxfp8_codes_ = reinterpret_cast<uint8_t*>(base + off_mxfp8_codes);
        d_mxfp8_scales_ = reinterpret_cast<uint8_t*>(base + off_mxfp8_scales);
        d_gemm_split_scratch_ = (d_gemm_split_scratch_bytes_ > 0U)
                                    ? static_cast<void*>(base + off_gemm_scratch)
                                    : nullptr;
        d_attn_split_scratch_ = (d_attn_split_scratch_bytes_ > 0U)
                                    ? static_cast<void*>(base + off_attn_scratch)
                                    : nullptr;
        d_argmax_scratch_ = static_cast<void*>(base + off_argmax);
        d_logits_row_f32_ = reinterpret_cast<float*>(base + off_logits_row);

        // Initialize block table staging with guard_block_id so tail entries are never garbage.
        if (has_swa_layers_ && swa_table_entries > 0U) {
            std::vector<uint32_t> guard_init(swa_table_entries, swa_kv_arena_->guard_block_id());
            if (const cudaError_t err =
                    cudaMemcpy(d_in_swa_block_table_, guard_init.data(),
                               guard_init.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
                err != cudaSuccess) {
                release_runtime_resources();
                return cuda_to_warp(err);
            }
        }
        if (has_global_layers_ && global_table_entries > 0U) {
            std::vector<uint32_t> guard_init(global_table_entries,
                                             global_kv_arena_->guard_block_id());
            if (const cudaError_t err =
                    cudaMemcpy(d_in_global_block_table_, guard_init.data(),
                               guard_init.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
                err != cudaSuccess) {
                release_runtime_resources();
                return cuda_to_warp(err);
            }
        }
        // cuBLASLt MXFP8 TMA epilogue stores are untracked by compute-sanitizer initcheck;
        // initialize logits output storage once at allocation time (zero hot-path cost).
        if (const cudaError_t err = cudaMemset(d_logits_row_f32_, 0, logits_row_bytes);
            err != cudaSuccess) {
            release_runtime_resources();
            return cuda_to_warp(err);
        }
        host_sample_state_ = MtpDraftSampleState{
            .seed = 0ULL,
            .step_idx = 0ULL,
            .temperature = 1.0F,
            .pad0 = 0U,
            .pad1 = 0ULL,
        };
        if (const cudaError_t err = cudaMemcpy(d_in_sample_state_, &host_sample_state_,
                                               sizeof(MtpDraftSampleState), cudaMemcpyHostToDevice);
            err != cudaSuccess) {
            release_runtime_resources();
            return cuda_to_warp(err);
        }
        if (const cudaError_t err = cudaStreamSynchronize(nullptr); err != cudaSuccess) {
            release_runtime_resources();
            return cuda_to_warp(err);
        }

        return WARP_OK;
    } catch (const std::bad_alloc&) {
        release_runtime_resources();
        return WARP_ERR_OUT_OF_MEMORY;
    } catch (...) {
        release_runtime_resources();
        return WARP_ERR_INTERNAL;
    }
}

void Gemma4MtpDrafter::release_runtime_resources() noexcept {
    workspace_ = CudaDeviceArena{};
    draft_logits_arena_ = CudaDeviceArena{};
    own_cublaslt_pipeline_.reset();
    own_cublaslt_workspace_ = CudaDeviceArena{};
    active_cublaslt_pipeline_ = nullptr;

    d_in_anchor_token_ = nullptr;
    d_in_position_ = nullptr;
    d_in_kv_len_ = nullptr;
    d_cur_token_ = nullptr;
    d_out_draft_tokens_ = nullptr;
    d_in_sample_state_ = nullptr;
    d_in_target_x_norm_ = nullptr;
    d_in_swa_block_table_ = nullptr;
    d_in_global_block_table_ = nullptr;
    d_concat_bf16_ = nullptr;
    d_pre_out_bf16_ = nullptr;
    d_residual_f32_ = nullptr;
    d_norm_bf16_ = nullptr;
    d_q_bf16_ = nullptr;
    d_q_rot_bf16_ = nullptr;
    d_attn_out_bf16_ = nullptr;
    d_o_out_bf16_ = nullptr;
    d_gate_up_bf16_ = nullptr;
    d_geglu_bf16_ = nullptr;
    d_post_proj_bf16_ = nullptr;
    d_mxfp8_codes_ = nullptr;
    d_mxfp8_scales_ = nullptr;
    d_gemm_split_scratch_ = nullptr;
    d_gemm_split_scratch_bytes_ = 0U;
    d_attn_split_scratch_ = nullptr;
    d_attn_split_scratch_bytes_ = 0U;
    d_argmax_scratch_ = nullptr;
    d_logits_row_f32_ = nullptr;
    d_draft_logits_f32_ = nullptr;
    kernels_prepared_ = false;
}

warp_status_t Gemma4MtpDrafter::ensure_draft_logits_buffer() noexcept {
    if (d_draft_logits_f32_ != nullptr) {
        return WARP_OK;
    }
    try {
        const size_t bytes = static_cast<size_t>(kMaxSpecDraftTokens) *
                             static_cast<size_t>(weights_->config().vocab_size) * sizeof(float);
        auto res = CudaDeviceArena::allocate(bytes);
        if (!res.ok()) {
            return WARP_ERR_OUT_OF_MEMORY;
        }
        draft_logits_arena_ = std::move(*res.value);
        d_draft_logits_f32_ = static_cast<float*>(draft_logits_arena_.data());
        if (const cudaError_t err = cudaMemset(d_draft_logits_f32_, 0, bytes); err != cudaSuccess) {
            draft_logits_arena_ = CudaDeviceArena{};
            d_draft_logits_f32_ = nullptr;
            return cuda_to_warp(err);
        }
        if (const cudaError_t err = cudaStreamSynchronize(nullptr); err != cudaSuccess) {
            draft_logits_arena_ = CudaDeviceArena{};
            d_draft_logits_f32_ = nullptr;
            return cuda_to_warp(err);
        }
        return WARP_OK;
    } catch (const std::bad_alloc&) {
        return WARP_ERR_OUT_OF_MEMORY;
    } catch (...) {
        return WARP_ERR_INTERNAL;
    }
}

warp_status_t Gemma4MtpDrafter::ensure_kernels_prepared(cudaStream_t stream) noexcept {
    if (!is_ready()) {
        return WARP_ERR_BUSY;
    }
    if (kernels_prepared_) {
        return WARP_OK;
    }

    if (has_swa_layers_) {
        if (const warp_status_t st = attn::attn_prepare(swa_attn_cfg_); st != WARP_OK) {
            return st;
        }
    }
    if (has_global_layers_) {
        if (const warp_status_t st = attn::attn_prepare(global_attn_cfg_); st != WARP_OK) {
            return st;
        }
    }

    if (const warp_status_t st = kernels::w4a16_decode_prepare(1LL); st != WARP_OK) {
        return st;
    }

    try {
        const MtpMxfp8Weight& lm = weights_->lm_head();
        const CublasLtPrepareSpec spec{
            .key = lm_head_key_,
            .weight_sample = lm.codes,
            .weight_scale_sample = lm.scales,
        };
        if (const warp_status_t st =
                cublaslt_->prepare_one(*active_cublaslt_pipeline_, spec, stream);
            st != WARP_OK) {
            return st;
        }
        if (const cudaError_t sync_err = cudaStreamSynchronize(stream); sync_err != cudaSuccess) {
            return cuda_to_warp(sync_err);
        }
    } catch (const std::bad_alloc&) {
        return WARP_ERR_OUT_OF_MEMORY;
    } catch (...) {
        return WARP_ERR_INTERNAL;
    }

    kernels_prepared_ = true;
    return WARP_OK;
}

warp_status_t Gemma4MtpDrafter::set_enabled(bool enabled) noexcept {
    if (weights_ == nullptr || quiescer_ == nullptr) {
        return WARP_ERR_INTERNAL;
    }
    if (enabled == is_ready()) {
        return WARP_OK;
    }

    if (!enabled) {
        // Quiesce all registered GPU streams before tearing down graphs, workspace, and VMM pages.
        const warp_status_t q_st = quiescer_->quiesce_and_run([]() noexcept { return WARP_OK; });
        if (q_st != WARP_OK) {
            return q_st;
        }
        invalidate_graphs();
        release_runtime_resources();
        return weights_->set_mapped(false);
    }

    if (const warp_status_t map_st = weights_->set_mapped(true); map_st != WARP_OK) {
        return map_st;
    }
    if (const warp_status_t ws_st = alloc_runtime_resources(); ws_st != WARP_OK) {
        (void)weights_->set_mapped(false);
        return ws_st;
    }
    if (const warp_status_t prep_st = ensure_kernels_prepared(nullptr); prep_st != WARP_OK) {
        release_runtime_resources();
        (void)weights_->set_mapped(false);
        return prep_st;
    }
    return WARP_OK;
}

warp_status_t Gemma4MtpDrafter::update_target_context(
    const scheduler::TargetFrozenKvViews& target_views, const attn::AttnLayerConfig& swa_attn_cfg,
    const attn::AttnLayerConfig& global_attn_cfg, int max_context_tokens) noexcept {
    if (max_context_tokens <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!validate_target_views(target_views, weights_->config(), has_swa_layers_,
                               has_global_layers_, global_attn_cfg.k_eq_v)) {
        return WARP_ERR_INVALID_ARG;
    }

    if (quiescer_ != nullptr) {
        const warp_status_t q_st = quiescer_->quiesce_and_run([]() noexcept { return WARP_OK; });
        if (q_st != WARP_OK) {
            return q_st;
        }
    }

    const scheduler::TargetFrozenKvViews prev_views = target_views_;
    const attn::AttnLayerConfig prev_swa_cfg = swa_attn_cfg_;
    const attn::AttnLayerConfig prev_global_cfg = global_attn_cfg_;
    const int prev_req_ctx = requested_max_context_tokens_;
    const bool was_enabled = is_ready();

    invalidate_graphs();

    target_views_ = target_views;
    swa_attn_cfg_ = swa_attn_cfg;
    global_attn_cfg_ = global_attn_cfg;
    requested_max_context_tokens_ = max_context_tokens;

    if (const warp_status_t cap_st = compute_kv_capacities(); cap_st != WARP_OK) {
        target_views_ = prev_views;
        swa_attn_cfg_ = prev_swa_cfg;
        global_attn_cfg_ = prev_global_cfg;
        requested_max_context_tokens_ = prev_req_ctx;
        (void)compute_kv_capacities();
        return cap_st;
    }

    kernels_prepared_ = false;
    if (was_enabled) {
        if (const warp_status_t ws_st = alloc_runtime_resources(); ws_st != WARP_OK) {
            target_views_ = prev_views;
            swa_attn_cfg_ = prev_swa_cfg;
            global_attn_cfg_ = prev_global_cfg;
            requested_max_context_tokens_ = prev_req_ctx;
            (void)compute_kv_capacities();
            (void)alloc_runtime_resources();
            return ws_st;
        }
        if (const warp_status_t prep_st = ensure_kernels_prepared(nullptr); prep_st != WARP_OK) {
            return prep_st;
        }
    }
    return WARP_OK;
}

warp_status_t Gemma4MtpDrafter::prepare_for_capture(int max_kv_len, cudaStream_t stream) {
    if (!is_ready()) {
        return WARP_ERR_BUSY;
    }
    if (max_kv_len <= 0 || max_kv_len > effective_max_kv_len_) {
        return WARP_ERR_INVALID_ARG;
    }
    return ensure_kernels_prepared(stream);
}

warp_status_t Gemma4MtpDrafter::stage_request_inputs(const NeuralDraftRequest& request,
                                                     cudaStream_t stream) noexcept {
    const MtpConfig& cfg = weights_->config();

    if (request.d_anchor_token_id != nullptr) {
        if (const cudaError_t err =
                cudaMemcpyAsync(d_in_anchor_token_, request.d_anchor_token_id, sizeof(int32_t),
                                cudaMemcpyDeviceToDevice, stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
    } else {
        host_scalars_.anchor_token = request.anchor_token_id;
        if (const cudaError_t err =
                cudaMemcpyAsync(d_in_anchor_token_, &host_scalars_.anchor_token, sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
    }

    if (request.d_positions != nullptr) {
        if (const cudaError_t err =
                cudaMemcpyAsync(d_in_position_, request.d_positions, sizeof(int32_t),
                                cudaMemcpyDeviceToDevice, stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
    } else {
        host_scalars_.position = request.anchor_position;
        if (const cudaError_t err =
                cudaMemcpyAsync(d_in_position_, &host_scalars_.position, sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
    }

    if (request.d_kv_lens != nullptr) {
        if (const cudaError_t err = cudaMemcpyAsync(
                d_in_kv_len_, request.d_kv_lens, sizeof(int32_t), cudaMemcpyDeviceToDevice, stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
    } else {
        host_scalars_.kv_len = request.kv_len_before;
        if (const cudaError_t err =
                cudaMemcpyAsync(d_in_kv_len_, &host_scalars_.kv_len, sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
    }

    const size_t x_norm_bytes =
        static_cast<size_t>(cfg.backbone_hidden_size) * sizeof(__nv_bfloat16);
    if (const cudaError_t err = cudaMemcpyAsync(d_in_target_x_norm_, request.d_target_x_norm,
                                                x_norm_bytes, cudaMemcpyDeviceToDevice, stream);
        err != cudaSuccess) {
        return cuda_to_warp(err);
    }

    if (has_swa_layers_) {
        const size_t entries_per_seq =
            static_cast<size_t>(request.kv.max_swa_blocks_per_seq) *
            static_cast<size_t>(std::max(1, swa_geom_.block_ids_per_logical_block));
        const uint32_t* src =
            request.kv.d_swa_block_table + (static_cast<size_t>(request.seq_id) * entries_per_seq);
        if (const cudaError_t err =
                cudaMemcpyAsync(d_in_swa_block_table_, src, entries_per_seq * sizeof(uint32_t),
                                cudaMemcpyDeviceToDevice, stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
    }

    if (has_global_layers_) {
        const size_t entries_per_seq =
            static_cast<size_t>(request.kv.max_global_blocks_per_seq) *
            static_cast<size_t>(std::max(1, global_geom_.block_ids_per_logical_block));
        const uint32_t* src = request.kv.d_global_block_table +
                              (static_cast<size_t>(request.seq_id) * entries_per_seq);
        if (const cudaError_t err =
                cudaMemcpyAsync(d_in_global_block_table_, src, entries_per_seq * sizeof(uint32_t),
                                cudaMemcpyDeviceToDevice, stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
    }

    if (request.output_draft_probs && request.temperature > 0.0F) {
        host_sample_state_ = MtpDraftSampleState{
            .seed = request.seed,
            .step_idx = request.step_idx,
            .temperature = request.temperature,
            .pad0 = 0U,
            .pad1 = 0ULL,
        };
        if (const cudaError_t err =
                cudaMemcpyAsync(d_in_sample_state_, &host_sample_state_,
                                sizeof(MtpDraftSampleState), cudaMemcpyHostToDevice, stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
    }

    return WARP_OK;
}

warp_status_t Gemma4MtpDrafter::run_draft_loop_body(int draft_len, bool output_draft_probs,
                                                    bool stochastic, cudaStream_t stream) noexcept {
    const MtpConfig& cfg = weights_->config();
    const auto& layers = weights_->layers();
    const auto* embed_table = reinterpret_cast<const __nv_bfloat16*>(target_views_.d_embed_table);
    const auto* global_k_norm =
        reinterpret_cast<const __nv_bfloat16*>(target_views_.d_last_global_k_norm_w);

    const attn::AttnKvTableDeviceView swa_kv_view =
        has_swa_layers_
            ? attn::AttnKvTableDeviceView{
                  .kv_base_va = reinterpret_cast<void*>(swa_kv_arena_->base_va()),
                  .d_block_tables = d_in_swa_block_table_,
                  .max_logical_blocks_per_seq = max_swa_blocks_cap_,
                  .guard_block_id = swa_kv_arena_->guard_block_id(),
              }
            : attn::AttnKvTableDeviceView{};
    const attn::AttnKvTableDeviceView global_kv_view =
        has_global_layers_
            ? attn::AttnKvTableDeviceView{
                  .kv_base_va = reinterpret_cast<void*>(global_kv_arena_->base_va()),
                  .d_block_tables = d_in_global_block_table_,
                  .max_logical_blocks_per_seq = max_global_blocks_cap_,
                  .guard_block_id = global_kv_arena_->guard_block_id(),
              }
            : attn::AttnKvTableDeviceView{};

    const PdlScope pdl_scope;

    for (int step = 0; step < draft_len; ++step) {
        const int32_t* step_tok_ptr = (step == 0) ? d_in_anchor_token_ : d_cur_token_;
        const __nv_bfloat16* step_h_ptr = (step == 0) ? d_in_target_x_norm_ : d_post_proj_bf16_;

        if (const warp_status_t st = launch_mtp_embed_concat(
                embed_table, step_tok_ptr, step_h_ptr, d_concat_bf16_, cfg.backbone_hidden_size,
                static_cast<int64_t>(cfg.vocab_size), target_views_.embed_scale, stream);
            st != WARP_OK) {
            return st;
        }

        if (const warp_status_t st = mtp_linear_bf16(
                d_concat_bf16_, weights_->pre_projection(), d_pre_out_bf16_, sm_count_,
                d_gemm_split_scratch_, d_gemm_split_scratch_bytes_, stream);
            st != WARP_OK) {
            return st;
        }

        if (const warp_status_t st =
                kernels::launch_pdl(mtp_bf16_to_f32_vec_kernel, dim3(1U), dim3(kElemBlockThreads),
                                    0U, stream, d_pre_out_bf16_, d_residual_f32_, cfg.hidden_size);
            st != WARP_OK) {
            return st;
        }

        if (trace_hooks_ != nullptr && trace_hooks_->on_pre_proj != nullptr) {
            if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
                return cuda_to_warp(err);
            }
            trace_hooks_->on_pre_proj(step, d_residual_f32_, cfg.hidden_size);
        }

        if (const warp_status_t st = kernels::rmsnorm_f32_to_bf16(
                d_residual_f32_, layers[0].input_layernorm_w, layers[0].input_layernorm_dtype,
                d_norm_bf16_, 1LL, cfg.hidden_size, cfg.rms_norm_eps, stream);
            st != WARP_OK) {
            return st;
        }

        for (int l = 0; l < cfg.num_layers; ++l) {
            const MtpLayerWeights& lw = layers[static_cast<size_t>(l)];
            const attn::AttnLayerConfig& attn_cfg = lw.is_global ? global_attn_cfg_ : swa_attn_cfg_;
            const kernels::RopeTab& rope_tab =
                lw.is_global ? target_views_.global_rope_tab : target_views_.swa_rope_tab;
            const attn::AttnKvTableDeviceView& kv_view =
                lw.is_global ? global_kv_view : swa_kv_view;

            if (const warp_status_t st =
                    mtp_linear_bf16(d_norm_bf16_, lw.q_proj, d_q_bf16_, sm_count_,
                                    d_gemm_split_scratch_, d_gemm_split_scratch_bytes_, stream);
                st != WARP_OK) {
                return st;
            }

            const attn::AttnPrepQOnlyParams q_prep{
                .q_src = d_q_bf16_,
                .q_in_row_stride = 0LL,
                .q_out = d_q_rot_bf16_,
                .q_norm_w = lw.q_norm_w,
                .eps = cfg.rms_norm_eps,
                .weight_offset = 0.0F,
                .rope_tab = rope_tab,
                .total_rows = 1,
                .d_positions = d_in_position_,
                .n_head = cfg.num_attention_heads,
                .head_dim = lw.head_dim,
            };
            if (const warp_status_t st = attn::attn_prep_q_only_bf16(q_prep, stream);
                st != WARP_OK) {
                return st;
            }

            const attn::AttnDecodeParams decode_params{
                .q = d_q_rot_bf16_,
                .out = d_attn_out_bf16_,
                .total_rows = 1,
                .d_row_to_seq = nullptr,
                .d_positions = d_in_position_,
                .d_kv_lens = d_in_kv_len_,
                .max_kv_len = effective_max_kv_len_,
                .k_norm_w = (lw.is_global && attn_cfg.k_eq_v) ? global_k_norm : nullptr,
                .rope_tab = rope_tab,
                .kv_table = kv_view,
                .cfg = attn_cfg,
                .sm_count = sm_count_,
                .min_kv_per_split = attn::kAttnMinKvPerSplit,
                .scratch = d_attn_split_scratch_,
                .scratch_bytes = d_attn_split_scratch_bytes_,
            };
            if (const warp_status_t st = attn::attn_decode_paged_bf16(decode_params, stream);
                st != WARP_OK) {
                return st;
            }

            if (const warp_status_t st =
                    mtp_linear_bf16(d_attn_out_bf16_, lw.o_proj, d_o_out_bf16_, sm_count_,
                                    d_gemm_split_scratch_, d_gemm_split_scratch_bytes_, stream);
                st != WARP_OK) {
                return st;
            }

            if (const warp_status_t st = kernels::residual_add_rmsnorm(
                    d_residual_f32_, d_o_out_bf16_, lw.post_attn_norm_w, lw.post_attn_norm_dtype,
                    1LL, cfg.hidden_size, cfg.rms_norm_eps, stream);
                st != WARP_OK) {
                return st;
            }

            if (const warp_status_t st = kernels::rmsnorm_f32_to_bf16(
                    d_residual_f32_, lw.pre_ffw_norm_w, lw.pre_ffw_norm_dtype, d_norm_bf16_, 1LL,
                    cfg.hidden_size, cfg.rms_norm_eps, stream);
                st != WARP_OK) {
                return st;
            }

            if (const warp_status_t st =
                    mtp_linear_bf16(d_norm_bf16_, lw.gate_up_proj, d_gate_up_bf16_, sm_count_,
                                    d_gemm_split_scratch_, d_gemm_split_scratch_bytes_, stream);
                st != WARP_OK) {
                return st;
            }

            if (const warp_status_t st = kernels::geglu_bf16(d_gate_up_bf16_, d_geglu_bf16_, 1LL,
                                                             cfg.intermediate_size, stream);
                st != WARP_OK) {
                return st;
            }

            if (const warp_status_t st =
                    mtp_linear_bf16(d_geglu_bf16_, lw.down_proj, d_o_out_bf16_, sm_count_,
                                    d_gemm_split_scratch_, d_gemm_split_scratch_bytes_, stream);
                st != WARP_OK) {
                return st;
            }

            const bool has_next_layer = (l + 1) < cfg.num_layers;
            const void* next_norm_w = has_next_layer
                                          ? layers[static_cast<size_t>(l + 1)].input_layernorm_w
                                          : weights_->final_norm_w();
            const kernels::WarpElemDType next_norm_dtype =
                has_next_layer ? layers[static_cast<size_t>(l + 1)].input_layernorm_dtype
                               : weights_->final_norm_dtype();

            if (const warp_status_t st = kernels::residual_add_rmsnorm_scale_next_norm(
                    d_residual_f32_, d_o_out_bf16_, lw.post_ffw_norm_w, lw.post_ffw_norm_dtype,
                    lw.layer_scalar, lw.layer_scalar_dtype, next_norm_w, next_norm_dtype,
                    d_norm_bf16_, 1LL, cfg.hidden_size, cfg.rms_norm_eps, stream);
                st != WARP_OK) {
                return st;
            }

            if (trace_hooks_ != nullptr && trace_hooks_->on_layer_out != nullptr) {
                if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
                    return cuda_to_warp(err);
                }
                trace_hooks_->on_layer_out(step, l, d_residual_f32_, cfg.hidden_size);
            }
        }

        if (trace_hooks_ != nullptr && trace_hooks_->on_final_norm != nullptr) {
            if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
                return cuda_to_warp(err);
            }
            trace_hooks_->on_final_norm(step, reinterpret_cast<const uint16_t*>(d_norm_bf16_),
                                        cfg.hidden_size);
        }

        const bool need_post_proj =
            ((step + 1) < draft_len) ||
            (trace_hooks_ != nullptr && trace_hooks_->on_post_proj != nullptr);
        if (need_post_proj) {
            if (const warp_status_t st = mtp_linear_bf16(
                    d_norm_bf16_, weights_->post_projection(), d_post_proj_bf16_, sm_count_,
                    d_gemm_split_scratch_, d_gemm_split_scratch_bytes_, stream);
                st != WARP_OK) {
                return st;
            }
            if (trace_hooks_ != nullptr && trace_hooks_->on_post_proj != nullptr) {
                if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
                    return cuda_to_warp(err);
                }
                trace_hooks_->on_post_proj(step,
                                           reinterpret_cast<const uint16_t*>(d_post_proj_bf16_),
                                           cfg.backbone_hidden_size);
            }
        }

        if (const warp_status_t st = kernels::act_mxfp8_g32_bf16(
                d_norm_bf16_, d_mxfp8_codes_, d_mxfp8_scales_, 1LL, cfg.hidden_size, stream);
            st != WARP_OK) {
            return st;
        }

        float* step_logits =
            output_draft_probs ? (d_draft_logits_f32_ +
                                  (static_cast<size_t>(step) * static_cast<size_t>(cfg.vocab_size)))
                               : d_logits_row_f32_;

        const MtpMxfp8Weight& lm = weights_->lm_head();
        const CublasLtOperands ops{
            .m = 1ULL,
            .weight = lm.codes,
            .activation = reinterpret_cast<const std::byte*>(d_mxfp8_codes_),
            .output = reinterpret_cast<std::byte*>(step_logits),
            .residual = nullptr,
            .weight_scales = lm.scales,
            .activation_scales = reinterpret_cast<const std::byte*>(d_mxfp8_scales_),
            .alpha = 1.0F,
            .beta = 0.0F,
        };
        if (const warp_status_t st =
                cublaslt_->execute(*active_cublaslt_pipeline_, lm_head_key_, ops, stream);
            st != WARP_OK) {
            return st;
        }

        if (cfg.final_logit_softcapping > 0.0F) {
            if (const warp_status_t st =
                    kernels::logit_softcap_f32(step_logits, static_cast<int64_t>(cfg.vocab_size),
                                               cfg.final_logit_softcapping, stream);
                st != WARP_OK) {
                return st;
            }
        }

        if (stochastic) {
            if (const warp_status_t st = launch_mtp_softmax_sample(
                    step_logits, cfg.vocab_size, &d_in_sample_state_->seed,
                    &d_in_sample_state_->step_idx, &d_in_sample_state_->temperature,
                    d_argmax_scratch_, d_out_draft_tokens_, step, d_cur_token_, stream);
                st != WARP_OK) {
                return st;
            }
        } else {
            if (const warp_status_t st =
                    launch_mtp_argmax(step_logits, cfg.vocab_size, d_argmax_scratch_,
                                      d_out_draft_tokens_, step, d_cur_token_, stream);
                st != WARP_OK) {
                return st;
            }
        }
    }

    return WARP_OK;
}

warp_status_t Gemma4MtpDrafter::draft_tokens(const NeuralDraftRequest& request,
                                             NeuralDraftResult& out, cudaStream_t stream) {
    out = NeuralDraftResult{};
    if (!is_ready()) {
        return WARP_ERR_BUSY;
    }

    const MtpConfig& cfg = weights_->config();
    if (request.draft_len <= 0 || request.draft_len > kMaxSpecDraftTokens || request.seq_id < 0 ||
        request.d_target_x_norm == nullptr || !std::isfinite(request.temperature) ||
        request.temperature < 0.0F) {
        return WARP_ERR_INVALID_ARG;
    }
    if (request.d_anchor_token_id == nullptr &&
        (request.anchor_token_id < 0 || request.anchor_token_id >= cfg.vocab_size)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (request.d_positions == nullptr &&
        (request.anchor_position < 0 || request.anchor_position >= effective_max_kv_len_)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (request.d_kv_lens == nullptr &&
        (request.kv_len_before <= 0 || request.kv_len_before > effective_max_kv_len_)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (has_swa_layers_ &&
        (request.kv.d_swa_block_table == nullptr || request.kv.max_swa_blocks_per_seq <= 0 ||
         request.kv.max_swa_blocks_per_seq > max_swa_blocks_cap_)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (has_global_layers_ &&
        (request.kv.d_global_block_table == nullptr || request.kv.max_global_blocks_per_seq <= 0 ||
         request.kv.max_global_blocks_per_seq > max_global_blocks_cap_)) {
        return WARP_ERR_INVALID_ARG;
    }

    if (const warp_status_t prep_st = ensure_kernels_prepared(stream); prep_st != WARP_OK) {
        return prep_st;
    }
    if (request.output_draft_probs) {
        if (const warp_status_t buf_st = ensure_draft_logits_buffer(); buf_st != WARP_OK) {
            return buf_st;
        }
    }

    const auto t0 = std::chrono::steady_clock::now();
    StreamSyncOnError sync_guard(stream);

    if (const warp_status_t stg_st = stage_request_inputs(request, stream); stg_st != WARP_OK) {
        return stg_st;
    }
    sync_guard.armed = true;

    const bool stochastic = request.output_draft_probs && (request.temperature > 0.0F);
    if (const warp_status_t body_st =
            run_draft_loop_body(request.draft_len, request.output_draft_probs, stochastic, stream);
        body_st != WARP_OK) {
        return body_st;
    }

    const size_t tok_bytes = static_cast<size_t>(request.draft_len) * sizeof(int32_t);
    if (request.d_draft_tokens_out != nullptr) {
        if (const cudaError_t err = cudaMemcpyAsync(request.d_draft_tokens_out, d_out_draft_tokens_,
                                                    tok_bytes, cudaMemcpyDeviceToDevice, stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
    }
    if (request.output_draft_probs && request.d_draft_logits_out != nullptr &&
        request.d_draft_logits_out != d_draft_logits_f32_) {
        const size_t logits_bytes = static_cast<size_t>(request.draft_len) *
                                    static_cast<size_t>(cfg.vocab_size) * sizeof(float);
        if (const cudaError_t err = cudaMemcpyAsync(request.d_draft_logits_out, d_draft_logits_f32_,
                                                    logits_bytes, cudaMemcpyDeviceToDevice, stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
    }
    if (const cudaError_t err = cudaMemcpyAsync(host_draft_tokens_.data(), d_out_draft_tokens_,
                                                tok_bytes, cudaMemcpyDeviceToHost, stream);
        err != cudaSuccess) {
        return cuda_to_warp(err);
    }
    if (const cudaError_t sync_err = cudaStreamSynchronize(stream); sync_err != cudaSuccess) {
        return cuda_to_warp(sync_err);
    }
    sync_guard.armed = false;

    const auto t1 = std::chrono::steady_clock::now();
    const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();

    out.proposal.draft_len = request.draft_len;
    out.proposal.source = DraftSource::Neural;
    out.proposal.has_draft_probs = request.output_draft_probs;
    for (int k = 0; k < request.draft_len; ++k) {
        out.proposal.token_ids[static_cast<size_t>(k)] = host_draft_tokens_[static_cast<size_t>(k)];
    }
    out.d_draft_logits = request.output_draft_probs
                             ? ((request.d_draft_logits_out != nullptr) ? request.d_draft_logits_out
                                                                        : d_draft_logits_f32_)
                             : nullptr;
    out.drafter_time_us = (elapsed_us > 0) ? static_cast<uint64_t>(elapsed_us) : 0ULL;
    out.used_cuda_graph = false;
    return WARP_OK;
}

warp_status_t Gemma4MtpDrafter::draft_batch(std::span<const NeuralDraftRequest> requests,
                                            std::span<NeuralDraftResult> outs,
                                            cudaStream_t stream) {
    if (requests.size() != outs.size()) {
        return WARP_ERR_INVALID_ARG;
    }
    size_t prob_requests = 0U;
    for (const NeuralDraftRequest& req : requests) {
        if (req.output_draft_probs) {
            ++prob_requests;
        }
    }
    if (prob_requests > 1U) {
        for (size_t i = 0U; i < requests.size(); ++i) {
            if (!requests[i].output_draft_probs) {
                continue;
            }
            if (requests[i].d_draft_logits_out == nullptr ||
                requests[i].d_draft_logits_out == d_draft_logits_f32_) {
                return WARP_ERR_INVALID_ARG;
            }
            for (size_t j = i + 1U; j < requests.size(); ++j) {
                if (requests[j].output_draft_probs &&
                    requests[j].d_draft_logits_out == requests[i].d_draft_logits_out) {
                    return WARP_ERR_INVALID_ARG;
                }
            }
        }
    }
    return NeuralDrafter::draft_batch(requests, outs, stream);
}

} // namespace warp::speculative::mtp
