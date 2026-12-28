#include "usm_conformer/usm_conformer.hpp"

#include "warp/kernels/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace warp::encoders::usm_conformer::detail {
namespace {

inline constexpr int kAttnThreads = 128;
inline constexpr int kAttnWarps = 4;
inline constexpr int kChunkSize = 12;
inline constexpr int kMaxPastHorizon = 12;
inline constexpr int kContextSize = 24;
inline constexpr int kNumHeads = 8;
inline constexpr int kHeadDim = 128;
inline constexpr int kHiddenSize = kNumHeads * kHeadDim;

__device__ __forceinline__ float clamp_preserve_nan(float x, float lo, float hi) noexcept {
    if (x < lo) {
        return lo;
    }
    if (x > hi) {
        return hi;
    }
    return x;
}

__device__ __forceinline__ float softplus_f32(float x) noexcept {
    return (x > 20.0F) ? x : log1pf(expf(x));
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

// Causal-left 12x24 local relative attention kernel (Gate B1):
//   - Grid: (num_attn_blocks, 8 heads), Block: 128 threads (4 warps).
//   - Static SMEM: 28,224 B (27.56 KiB <= 48 KiB default, 0 B local stack).
//   - Direct Q_scaled . (K_scaled + R[12 - dist]) in registers/SMEM: zero HBM _rel_shift,
//     FP32 softplus(per_dim_scale), q_scale = rsqrt(128)/ln(2), k_scale = ln(1+e)/ln(2)
//     applied strictly to K (never to R), tanh softcap = 50.0, -1e9 masking outside
//     [0 <= k < clip_len && 0 <= q - k < 12], FP32 softmax, P @ V -> BF16.
template <bool kFuseClamps>
__global__ void __launch_bounds__(kAttnThreads) conformer_local_attn_12x24_bf16_kernel(
    const __nv_bfloat16* d_q, const __nv_bfloat16* d_k, const __nv_bfloat16* d_v,
    const __nv_bfloat16* d_rel_k, const __nv_bfloat16* d_per_dim_scale,
    const __nv_bfloat16* q_out_min, const __nv_bfloat16* q_out_max, const __nv_bfloat16* k_out_min,
    const __nv_bfloat16* k_out_max, const __nv_bfloat16* v_out_min, const __nv_bfloat16* v_out_max,
    const __nv_bfloat16* post_in_min, const __nv_bfloat16* post_in_max,
    const AudioAttnBlockDesc* d_blocks, __nv_bfloat16* d_out, float logit_cap,
    float invalid_logits_val) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    __shared__ float s_q[kChunkSize][kHeadDim];
    __shared__ float s_k[kContextSize][kHeadDim];
    __shared__ __nv_bfloat16 s_v[kContextSize][kHeadDim];
    __shared__ __nv_bfloat16 s_r[kChunkSize][kHeadDim];
    __shared__ float s_p[kChunkSize][kChunkSize];

    const AudioAttnBlockDesc blk = d_blocks[blockIdx.x];
    const int head = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    const size_t head_col_base = static_cast<size_t>(head) * kHeadDim;

    float q_lo = 0.0F;
    float q_hi = 0.0F;
    float k_lo = 0.0F;
    float k_hi = 0.0F;
    float v_lo = 0.0F;
    float v_hi = 0.0F;
    float post_lo = 0.0F;
    float post_hi = 0.0F;
    if constexpr (kFuseClamps) {
        q_lo = __bfloat162float(*q_out_min);
        q_hi = __bfloat162float(*q_out_max);
        k_lo = __bfloat162float(*k_out_min);
        k_hi = __bfloat162float(*k_out_max);
        v_lo = __bfloat162float(*v_out_min);
        v_hi = __bfloat162float(*v_out_max);
        post_lo = __bfloat162float(*post_in_min);
        post_hi = __bfloat162float(*post_in_max);
    }

    const float inv_ln2 = 1.0F / logf(2.0F);
    const float q_scale = rsqrtf(static_cast<float>(kHeadDim)) * inv_ln2;
    const float k_scale = logf(1.0F + expf(1.0F)) * inv_ln2;
    const float q_factor = q_scale * softplus_f32(__bfloat162float(d_per_dim_scale[d]));

    // Phase 1: Coalesced load of Q (scaled), K (scaled), V, and R[12 - dist] into SMEM.
#pragma unroll
    for (int ql = 0; ql < kChunkSize; ++ql) {
        const int q_local = blk.q_start + ql;
        float qv = 0.0F;
        if (q_local < blk.clip_len) {
            const size_t row = static_cast<size_t>(blk.clip_offset + q_local);
            qv = __bfloat162float(d_q[(row * kHiddenSize) + head_col_base + d]);
            if constexpr (kFuseClamps) {
                qv = clamp_preserve_nan(qv, q_lo, q_hi);
            }
            qv *= q_factor;
        }
        s_q[ql][d] = qv;
    }

    const __nv_bfloat16 zero_bf16 = __float2bfloat16_rn(0.0F);
#pragma unroll
    for (int c = 0; c < kContextSize; ++c) {
        const int k_local = blk.q_start - kMaxPastHorizon + c;
        if (k_local >= 0 && k_local < blk.clip_len) {
            const size_t row = static_cast<size_t>(blk.clip_offset + k_local);
            const size_t idx = (row * kHiddenSize) + head_col_base + d;
            float kv = __bfloat162float(d_k[idx]);
            float vv = __bfloat162float(d_v[idx]);
            if constexpr (kFuseClamps) {
                kv = clamp_preserve_nan(kv, k_lo, k_hi);
                vv = clamp_preserve_nan(vv, v_lo, v_hi);
            }
            s_k[c][d] = kv * k_scale;
            s_v[c][d] = __float2bfloat16_rn(vv);
        } else {
            s_k[c][d] = 0.0F;
            s_v[c][d] = zero_bf16;
        }
    }

    // R[12 - dist] for dist in [0, 11] (note: k_scale is NEVER applied to R).
#pragma unroll
    for (int dist = 0; dist < kChunkSize; ++dist) {
        const size_t r_row = static_cast<size_t>(kMaxPastHorizon - dist);
        s_r[dist][d] = d_rel_k[(r_row * kHiddenSize) + head_col_base + d];
    }
    __syncthreads();

    // Phase 2: 4 warps compute 12 queries (3 queries/warp): Q.(K + R) -> tanh softcap -> softmax.
    const int warp = d >> 5;
    const int lane = d & 31;
    const float inv_softcap = 1.0F / logit_cap;

    for (int ql = warp; ql < kChunkSize; ql += kAttnWarps) {
        const int q_local = blk.q_start + ql;
        if (q_local < blk.clip_len) {
            float my_score = invalid_logits_val;
            for (int dist = 0; dist < kChunkSize; ++dist) {
                float sc = invalid_logits_val;
                if ((q_local - dist) >= 0) {
                    const int c = kMaxPastHorizon + ql - dist;
                    float acc = 0.0F;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int dd = lane + (i * 32);
                        acc = fmaf(s_q[ql][dd], s_k[c][dd] + __bfloat162float(s_r[dist][dd]), acc);
                    }
                    const float dot = warp_sum(acc);
                    sc = tanhf(dot * inv_softcap) * logit_cap;
                }
                if (lane == dist) {
                    my_score = sc;
                }
            }

            // Softmax over causal window dist in [0, 11] (all out-of-window slots are -1e9 -> 0.0).
            const float s_val = (lane < kChunkSize) ? my_score : -FLT_MAX;
            const float m = warp_max(s_val);
            const float e = (lane < kChunkSize) ? expf(my_score - m) : 0.0F;
            const float denom = warp_sum(e);
            if (lane < kChunkSize) {
                s_p[ql][lane] = e / denom;
            }
        } else if (lane < kChunkSize) {
            s_p[ql][lane] = 0.0F;
        }
    }
    __syncthreads();

    // Phase 3: Coalesced P @ V + fused post.input_min/max clamp + BF16 store.
#pragma unroll
    for (int ql = 0; ql < kChunkSize; ++ql) {
        const int q_local = blk.q_start + ql;
        if (q_local < blk.clip_len) {
            float acc = 0.0F;
#pragma unroll
            for (int dist = 0; dist < kChunkSize; ++dist) {
                const int c = kMaxPastHorizon + ql - dist;
                acc = fmaf(s_p[ql][dist], __bfloat162float(s_v[c][d]), acc);
            }
            float out_v = __bfloat162float(__float2bfloat16_rn(acc));
            if constexpr (kFuseClamps) {
                out_v = clamp_preserve_nan(out_v, post_lo, post_hi);
            }
            const size_t row = static_cast<size_t>(blk.clip_offset + q_local);
            d_out[(row * kHiddenSize) + head_col_base + d] = __float2bfloat16_rn(out_v);
        }
    }
}

} // namespace

warp_status_t launch_conformer_local_attn_12x24_bf16(
    const __nv_bfloat16* d_q, const __nv_bfloat16* d_k, const __nv_bfloat16* d_v,
    const __nv_bfloat16* d_rel_k, const __nv_bfloat16* d_per_dim_scale,
    const __nv_bfloat16* q_out_min, const __nv_bfloat16* q_out_max, const __nv_bfloat16* k_out_min,
    const __nv_bfloat16* k_out_max, const __nv_bfloat16* v_out_min, const __nv_bfloat16* v_out_max,
    const __nv_bfloat16* post_in_min, const __nv_bfloat16* post_in_max,
    const AudioAttnBlockDesc* d_blocks, int num_blocks, __nv_bfloat16* d_out, float logit_cap,
    float invalid_logits_val, bool fuse_clamps, cudaStream_t stream) noexcept {
    if (d_q == nullptr || d_k == nullptr || d_v == nullptr || d_rel_k == nullptr ||
        d_per_dim_scale == nullptr || d_blocks == nullptr || d_out == nullptr || num_blocks <= 0 ||
        logit_cap <= 0.0F) {
        return WARP_ERR_INVALID_ARG;
    }
    if (fuse_clamps && (q_out_min == nullptr || q_out_max == nullptr || k_out_min == nullptr ||
                        k_out_max == nullptr || v_out_min == nullptr || v_out_max == nullptr ||
                        post_in_min == nullptr || post_in_max == nullptr)) {
        return WARP_ERR_INVALID_ARG;
    }

    const dim3 grid(static_cast<uint32_t>(num_blocks), kNumHeads);
    const dim3 block(kAttnThreads);
    if (fuse_clamps) {
        return warp::kernels::launch_pdl(
            conformer_local_attn_12x24_bf16_kernel<true>, grid, block, 0U, stream, d_q, d_k, d_v,
            d_rel_k, d_per_dim_scale, q_out_min, q_out_max, k_out_min, k_out_max, v_out_min,
            v_out_max, post_in_min, post_in_max, d_blocks, d_out, logit_cap, invalid_logits_val);
    }
    return warp::kernels::launch_pdl(
        conformer_local_attn_12x24_bf16_kernel<false>, grid, block, 0U, stream, d_q, d_k, d_v,
        d_rel_k, d_per_dim_scale, q_out_min, q_out_max, k_out_min, k_out_max, v_out_min, v_out_max,
        post_in_min, post_in_max, d_blocks, d_out, logit_cap, invalid_logits_val);
}

} // namespace warp::encoders::usm_conformer::detail
