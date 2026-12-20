#include "attn_internal.cuh"
#include "attn_kv_access.cuh"
#include "attn_mma_primitives.cuh"
#include "attn_softmax.cuh"
#include "warp/attn/attn.hpp"
#include "warp/kernels/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace warp::attn {
namespace {

inline constexpr int kMaxGridY = 65535;
inline constexpr int kDecodeThreads = 256;
inline constexpr int kDecodeUnroll = 2;

__device__ __forceinline__ uint4 load_u4_l1no(const void* ptr) noexcept {
#if defined(__CUDA_ARCH__)
    uint4 v{};
    asm volatile("ld.global.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr)
                 : "memory");
    return v;
#else
    (void)ptr;
    return make_uint4(0U, 0U, 0U, 0U);
#endif
}

__device__ __forceinline__ void unpack_u4_f32(uint4 v, float out[8]) noexcept {
    const float2 a = unpack_bf16x2_to_f32(v.x);
    const float2 b = unpack_bf16x2_to_f32(v.y);
    const float2 c = unpack_bf16x2_to_f32(v.z);
    const float2 d = unpack_bf16x2_to_f32(v.w);
    out[0] = a.x;
    out[1] = a.y;
    out[2] = b.x;
    out[3] = b.y;
    out[4] = c.x;
    out[5] = c.y;
    out[6] = d.x;
    out[7] = d.y;
}

__device__ __forceinline__ float dot8_pack_f32(uint4 qv, const float k[8]) noexcept {
    const float2 q0 = unpack_bf16x2_to_f32(qv.x);
    const float2 q1 = unpack_bf16x2_to_f32(qv.y);
    const float2 q2 = unpack_bf16x2_to_f32(qv.z);
    const float2 q3 = unpack_bf16x2_to_f32(qv.w);
    float acc = fmaf(q0.x, k[0], q0.y * k[1]);
    acc = fmaf(q1.x, k[2], acc);
    acc = fmaf(q1.y, k[3], acc);
    acc = fmaf(q2.x, k[4], acc);
    acc = fmaf(q2.y, k[5], acc);
    acc = fmaf(q3.x, k[6], acc);
    acc = fmaf(q3.y, k[7], acc);
    return acc;
}

template <int kWidth>
__device__ __forceinline__ float subwarp_reduce_sum(float v, uint32_t mask) noexcept {
    static_assert(kWidth == 8 || kWidth == 16 || kWidth == 32);
    if constexpr (kWidth >= 32) {
        v += __shfl_xor_sync(mask, v, 16);
    }
    if constexpr (kWidth >= 16) {
        v += __shfl_xor_sync(mask, v, 8);
    }
    v += __shfl_xor_sync(mask, v, 4);
    v += __shfl_xor_sync(mask, v, 2);
    v += __shfl_xor_sync(mask, v, 1);
    return v;
}

template <int kWidth>
__device__ __forceinline__ float subwarp_reduce_max(float v, uint32_t mask) noexcept {
    static_assert(kWidth == 8 || kWidth == 16 || kWidth == 32);
    if constexpr (kWidth >= 32) {
        v = fmaxf(v, __shfl_xor_sync(mask, v, 16));
    }
    if constexpr (kWidth >= 16) {
        v = fmaxf(v, __shfl_xor_sync(mask, v, 8));
    }
    v = fmaxf(v, __shfl_xor_sync(mask, v, 4));
    v = fmaxf(v, __shfl_xor_sync(mask, v, 2));
    v = fmaxf(v, __shfl_xor_sync(mask, v, 1));
    return v;
}

template <int kWidth> __device__ __forceinline__ uint32_t subwarp_mask(int lane) noexcept {
    if constexpr (kWidth == 32) {
        (void)lane;
        return 0xFFFFFFFFU;
    } else {
        const int shift = lane & ~(kWidth - 1);
        return ((1U << kWidth) - 1U) << shift;
    }
}

// Unified vectorized uint4 SIMT warp-cooperative paged decode kernel for HD in {64, 128, 256}.
// Single deterministic design across all NT = 1..8 and B >= 1 (Gate F winner):
// - Zero dynamic SMEM; 1 lane = 8 BF16 (1 uint4), so kLanesPerVec = HD/8 lanes stream 1 full K/V
//   head in a single coalesced 128-bit LDG (L1::no_allocate) with zero inner-loop __syncthreads().
// - ROW-FAST grid dim3(total_rows, n_kv * g_blocks, max_splits) maximizes L2 reuse across NT > 1.
// - Strict ascending worker reduction (0..kWorkers-1) + ascending split-KV combine guarantees
//   bit-exact B/NT invariance.
template <int kHeadDim, int kGChunk, bool kSplitKv>
__global__ void __launch_bounds__(kDecodeThreads,
                                  (kHeadDim == 256 && kGChunk <= 2) ? 4 : ((kGChunk <= 2) ? 3 : 2))
    fa2_decode_kernel(const __nv_bfloat16* q, __nv_bfloat16* out, float* partial_o,
                      float* partial_lse, const int32_t* d_row_to_seq, const int32_t* d_positions,
                      const int32_t* d_kv_lens, int n_head, int group_size, int g_blocks,
                      int window_size, float attn_scale, int sm_count, int min_kv_per_split,
                      int max_splits, KvDeviceView kv) {
    warp::kernels::pdl_wait();

    static_assert(kHeadDim == 64 || kHeadDim == 128 || kHeadDim == 256);
    static_assert(kGChunk == 1 || kGChunk == 2 || kGChunk == 4);

    constexpr int kLanesPerVec = kHeadDim / 8;
    constexpr int kWorkers = kDecodeThreads / kLanesPerVec;
    constexpr int kStep = kWorkers * kDecodeUnroll;

    const int row = static_cast<int>(blockIdx.x);
    const int kv_g_idx = static_cast<int>(blockIdx.y);
    const int split_idx = static_cast<int>(blockIdx.z);
    int kv_head = kv_g_idx;
    int g_valid = kGChunk;
    int base_head = kv_head * kGChunk;
    if constexpr (kGChunk > 2) {
        kv_head = kv_g_idx / g_blocks;
        const int g_block = kv_g_idx - (kv_head * g_blocks);
        const int g_start = g_block * kGChunk;
        g_valid = ((group_size - g_start) < kGChunk) ? (group_size - g_start) : kGChunk;
        base_head = (kv_head * group_size) + g_start;
    } else {
        (void)group_size;
        (void)g_blocks;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int worker_id = tid / kLanesPerVec;
    const int vec_lane = tid & (kLanesPerVec - 1);
    const int d_off = vec_lane * 8;
    const uint32_t vec_mask = subwarp_mask<kLanesPerVec>(lane);

    const int seq_id = (d_row_to_seq != nullptr) ? d_row_to_seq[row] : 0;
    const int32_t q_pos = d_positions[row];
    const int32_t kv_len = (d_kv_lens != nullptr) ? d_kv_lens[row] : (q_pos + 1);

    int k_start = 0;
    int k_end = 0;
    compute_decode_row_kv_range(q_pos, kv_len, window_size, k_start, k_end);
    const int active_kv = k_end - k_start;

    int split_start = k_start;
    int split_end = k_end;
    if constexpr (kSplitKv) {
        int row_splits =
            choose_attn_split_kv_device(active_kv, kv.n_kv, sm_count, min_kv_per_split);
        if (row_splits > max_splits) {
            row_splits = max_splits;
        }
        if (split_idx >= row_splits) {
            warp::kernels::pdl_launch_dependents();
            return;
        }
        split_kv_bounds_for_split(k_start, k_end, split_idx, row_splits, split_start, split_end);
    }

    // CTA-uniform empty-split fast path before any __syncthreads().
    if (split_start >= split_end) {
        if constexpr (kSplitKv) {
            if (tid < g_valid) {
                partial_lse[split_kv_lse_index(row, base_head + tid, split_idx, n_head,
                                               max_splits)] = kAttnNegInf;
            }
            const int total_pairs = g_valid * (kHeadDim / 2);
            for (int idx = tid; idx < total_pairs; idx += kDecodeThreads) {
                const int g = idx / (kHeadDim / 2);
                const int p = idx - (g * (kHeadDim / 2));
                float* const dst = partial_o + split_kv_o_offset(row, base_head + g, split_idx,
                                                                 n_head, max_splits, kHeadDim);
                reinterpret_cast<float2*>(dst)[p] = make_float2(0.0F, 0.0F);
            }
        } else {
            const uint4 zero_u4 = make_uint4(0U, 0U, 0U, 0U);
            constexpr int kVecsPerHead = kHeadDim / 8;
            const int total_vecs = g_valid * kVecsPerHead;
            for (int idx = tid; idx < total_vecs; idx += kDecodeThreads) {
                const int g = idx / kVecsPerHead;
                const int v = idx - (g * kVecsPerHead);
                const size_t out_off = (((static_cast<size_t>(row) * static_cast<size_t>(n_head)) +
                                         static_cast<size_t>(base_head + g)) *
                                        static_cast<size_t>(kHeadDim)) +
                                       static_cast<size_t>(v * 8);
                *reinterpret_cast<uint4*>(out + out_off) = zero_u4;
            }
        }
        warp::kernels::pdl_launch_dependents();
        return;
    }

    uint4 qv[kGChunk];
    const size_t q_base_off = (((static_cast<size_t>(row) * static_cast<size_t>(n_head)) +
                                static_cast<size_t>(base_head)) *
                               static_cast<size_t>(kHeadDim)) +
                              static_cast<size_t>(d_off);
#pragma unroll
    for (int g = 0; g < kGChunk; ++g) {
        if (g < g_valid) {
            qv[g] = *reinterpret_cast<const uint4*>(
                q + q_base_off + (static_cast<size_t>(g) * static_cast<size_t>(kHeadDim)));
        } else {
            qv[g] = make_uint4(0U, 0U, 0U, 0U);
        }
    }

    float o[kGChunk][8];
    float m[kGChunk];
    float l[kGChunk];
#pragma unroll
    for (int g = 0; g < kGChunk; ++g) {
        m[g] = kAttnNegInf;
        l[g] = 0.0F;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            o[g][i] = 0.0F;
        }
    }

    const float scale_log2 = attn_scale * kAttnLog2E;
    const size_t tok_stride = kv.tok_stride_elems;
    const int ring_cap = kv.ring_capacity_tokens;
    int t_base = split_start;

    const bool fast_ring_ok =
        (kv.block_tokens_shift >= 0) &&
        ((ring_cap == 0)
             ? (((split_end - 1) >> kv.block_tokens_shift) < kv.max_logical_blocks_per_seq)
             : ((ring_cap >= kStep) && ((ring_cap & kv.block_tokens_mask) == 0) &&
                ((ring_cap >> kv.block_tokens_shift) <= kv.max_logical_blocks_per_seq)));
    if (seq_id >= 0 && kv.kv_layout == KvStorageLayout::UnifiedKV &&
        kv.block_tokens >= kDecodeUnroll && fast_ring_ok) {
        const size_t seq_off =
            static_cast<size_t>(seq_id) * static_cast<size_t>(kv.max_logical_blocks_per_seq);
        const int ring_blks =
            (ring_cap > 0) ? (ring_cap >> kv.block_tokens_shift) : kv.max_logical_blocks_per_seq;
        int w_rpos = split_start + (worker_id * kDecodeUnroll);
        if (ring_cap > 0) {
            w_rpos %= ring_cap;
        }

        for (; (t_base + kStep) <= split_end; t_base += kStep) {
            const int blk0 = w_rpos >> kv.block_tokens_shift;
            const int tok0 = w_rpos & kv.block_tokens_mask;
            uint4 kv_k[kDecodeUnroll];
            uint4 kv_v[kDecodeUnroll];
            if ((tok0 + kDecodeUnroll) <= kv.block_tokens) {
                const uint32_t raw = kv.d_block_tables[seq_off + static_cast<size_t>(blk0)];
                if (raw < kv.guard_block_id) {
                    const __nv_bfloat16* const kb = kv_k_head_ptr(kv, raw, tok0, kv_head) + d_off;
                    const __nv_bfloat16* const vb = kv_v_head_ptr(kv, raw, tok0, kv_head) + d_off;
                    kv_k[0] = load_u4_l1no(kb);
                    kv_v[0] = load_u4_l1no(vb);
                    kv_k[1] = load_u4_l1no(kb + tok_stride);
                    kv_v[1] = load_u4_l1no(vb + tok_stride);
                } else {
                    kv_k[0] = make_uint4(0U, 0U, 0U, 0U);
                    kv_v[0] = make_uint4(0U, 0U, 0U, 0U);
                    kv_k[1] = make_uint4(0U, 0U, 0U, 0U);
                    kv_v[1] = make_uint4(0U, 0U, 0U, 0U);
                }
            } else {
                const int blk1 =
                    (ring_cap > 0) ? (((blk0 + 1) < ring_blks) ? (blk0 + 1) : 0) : (blk0 + 1);
                const uint32_t r0 = kv.d_block_tables[seq_off + static_cast<size_t>(blk0)];
                const uint32_t r1 = kv.d_block_tables[seq_off + static_cast<size_t>(blk1)];
                if (r0 < kv.guard_block_id) {
                    kv_k[0] = load_u4_l1no(kv_k_head_ptr(kv, r0, tok0, kv_head) + d_off);
                    kv_v[0] = load_u4_l1no(kv_v_head_ptr(kv, r0, tok0, kv_head) + d_off);
                } else {
                    kv_k[0] = make_uint4(0U, 0U, 0U, 0U);
                    kv_v[0] = make_uint4(0U, 0U, 0U, 0U);
                }
                if (r1 < kv.guard_block_id) {
                    kv_k[1] = load_u4_l1no(kv_k_head_ptr(kv, r1, 0, kv_head) + d_off);
                    kv_v[1] = load_u4_l1no(kv_v_head_ptr(kv, r1, 0, kv_head) + d_off);
                } else {
                    kv_k[1] = make_uint4(0U, 0U, 0U, 0U);
                    kv_v[1] = make_uint4(0U, 0U, 0U, 0U);
                }
            }

            w_rpos += kStep;
            if (ring_cap > 0 && w_rpos >= ring_cap) {
                w_rpos -= ring_cap;
            }

            float s[kGChunk][kDecodeUnroll];
            float kf[8];
            unpack_u4_f32(kv_k[0], kf);
#pragma unroll
            for (int g = 0; g < kGChunk; ++g) {
                s[g][0] = subwarp_reduce_sum<kLanesPerVec>(dot8_pack_f32(qv[g], kf) * scale_log2,
                                                           vec_mask);
            }
            unpack_u4_f32(kv_k[1], kf);
#pragma unroll
            for (int g = 0; g < kGChunk; ++g) {
                s[g][1] = subwarp_reduce_sum<kLanesPerVec>(dot8_pack_f32(qv[g], kf) * scale_log2,
                                                           vec_mask);
            }

#pragma unroll
            for (int g = 0; g < kGChunk; ++g) {
                const float mt = fmaxf(s[g][0], s[g][1]);
                if (mt > m[g]) {
                    const float alpha = (m[g] > kAttnNegInf) ? exp2f(m[g] - mt) : 0.0F;
                    m[g] = mt;
                    l[g] *= alpha;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        o[g][i] *= alpha;
                    }
                }
            }

#pragma unroll
            for (int u = 0; u < kDecodeUnroll; ++u) {
                float vf[8];
                unpack_u4_f32(kv_v[u], vf);
#pragma unroll
                for (int g = 0; g < kGChunk; ++g) {
                    const float p = safe_exp2_sub(s[g][u], m[g]);
                    l[g] += p;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        o[g][i] = fmaf(p, vf[i], o[g][i]);
                    }
                }
            }
        }
    }

    // General tail / SplitKV / non-pow2 / small-ring loop.
    // Loop bound is CTA-uniform so all subwarps within each warp converge cleanly.
#pragma unroll 1
    for (int t = t_base; t < split_end; t += kWorkers) {
        const int pos = t + worker_id;
        if (pos < split_end) {
            uint32_t k_blk = kv.guard_block_id;
            uint32_t v_blk = kv.guard_block_id;
            int tok_in_blk = 0;
            kv_block_ids_for_pos(kv, seq_id, pos, k_blk, v_blk, tok_in_blk);

            const uint4 kk =
                (k_blk < kv.guard_block_id)
                    ? load_u4_l1no(kv_k_head_ptr(kv, k_blk, tok_in_blk, kv_head) + d_off)
                    : make_uint4(0U, 0U, 0U, 0U);
            const uint4 vv =
                (v_blk < kv.guard_block_id)
                    ? load_u4_l1no(kv_v_head_ptr(kv, v_blk, tok_in_blk, kv_head) + d_off)
                    : make_uint4(0U, 0U, 0U, 0U);

            float kf[8];
            float vf[8];
            unpack_u4_f32(kk, kf);
            unpack_u4_f32(vv, vf);

#pragma unroll
            for (int g = 0; g < kGChunk; ++g) {
                const float s_val = subwarp_reduce_sum<kLanesPerVec>(
                    dot8_pack_f32(qv[g], kf) * scale_log2, vec_mask);
                const float m_new = fmaxf(m[g], s_val);
                const float alpha = safe_exp2_sub(m[g], m_new);
                const float p = safe_exp2_sub(s_val, m_new);
                m[g] = m_new;
                l[g] = fmaf(l[g], alpha, p);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    o[g][i] = fmaf(o[g][i], alpha, p * vf[i]);
                }
            }
        }
    }

    warp::kernels::pdl_launch_dependents();

    alignas(16) __shared__ float s_o[kGChunk][kWorkers][kHeadDim];
    __shared__ float s_m[kGChunk][kWorkers];
    __shared__ float s_l[kGChunk][kWorkers];

#pragma unroll
    for (int g = 0; g < kGChunk; ++g) {
        if (vec_lane == 0) {
            s_m[g][worker_id] = m[g];
            s_l[g][worker_id] = l[g];
        }
        *reinterpret_cast<float4*>(&s_o[g][worker_id][d_off]) =
            make_float4(o[g][0], o[g][1], o[g][2], o[g][3]);
        *reinterpret_cast<float4*>(&s_o[g][worker_id][d_off + 4]) =
            make_float4(o[g][4], o[g][5], o[g][6], o[g][7]);
    }
    __syncthreads();

    // Warp-parallel epilogue merge across workers 0..kWorkers-1 in strict ascending order.
    // Every (kHeadDim, kGChunk) combination assigns a multiple-of-32 threads per head so all
    // participating warps execute __shfl_xor_sync(0xFFFFFFFFU, ...) uniformly.
    constexpr int kThreadsPerHead =
        ((kDecodeThreads / kGChunk) < kHeadDim) ? (kDecodeThreads / kGChunk) : kHeadDim;
    constexpr int kElemsPerThread = kHeadDim / kThreadsPerHead;
    constexpr int kActiveThreads = kGChunk * kThreadsPerHead;
    static_assert((kThreadsPerHead % 32) == 0);
    static_assert(kElemsPerThread == 1 || kElemsPerThread == 2 || kElemsPerThread == 4);

    if (tid < kActiveThreads) {
        const int g = tid / kThreadsPerHead;
        const int local_t = tid - (g * kThreadsPerHead);
        if (g < g_valid) {
            const int sub_lane = lane & (kWorkers - 1);
            const int base_sub = lane & ~(kWorkers - 1);
            const uint32_t red_mask = subwarp_mask<kWorkers>(lane);
            const float wm = s_m[g][sub_lane];
            const float wl = s_l[g][sub_lane];
            const float m_max = subwarp_reduce_max<kWorkers>(wm, red_mask);
            const float w_raw = (wl > 0.0F) ? (safe_exp2_sub(wm, m_max) * wl) : 0.0F;
            const float l_tot = subwarp_reduce_sum<kWorkers>(w_raw, red_mask);
            const float inv_l = safe_inv_l(l_tot);
            const float w_scale = (wl > 0.0F) ? (safe_exp2_sub(wm, m_max) * inv_l) : 0.0F;

            const int head = base_head + g;
            if constexpr (kSplitKv) {
                if (local_t == 0) {
                    partial_lse[split_kv_lse_index(row, head, split_idx, n_head, max_splits)] =
                        safe_lse_from_log2(m_max, l_tot);
                }
                float* const dst = partial_o + split_kv_o_offset(row, head, split_idx, n_head,
                                                                 max_splits, kHeadDim);
                if constexpr (kElemsPerThread == 1) {
                    const int d = local_t;
                    float acc = 0.0F;
#pragma unroll
                    for (int w = 0; w < kWorkers; ++w) {
                        const float ww = __shfl_sync(0xFFFFFFFFU, w_scale, base_sub + w);
                        acc = fmaf(ww, s_o[g][w][d], acc);
                    }
                    dst[d] = acc;
                } else if constexpr (kElemsPerThread == 2) {
                    const int d = local_t * 2;
                    float2 acc = make_float2(0.0F, 0.0F);
#pragma unroll
                    for (int w = 0; w < kWorkers; ++w) {
                        const float ww = __shfl_sync(0xFFFFFFFFU, w_scale, base_sub + w);
                        const float2 ov = *reinterpret_cast<const float2*>(&s_o[g][w][d]);
                        acc.x = fmaf(ww, ov.x, acc.x);
                        acc.y = fmaf(ww, ov.y, acc.y);
                    }
                    *reinterpret_cast<float2*>(dst + d) = acc;
                } else {
                    const int d = local_t * 4;
                    float4 acc = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
#pragma unroll
                    for (int w = 0; w < kWorkers; ++w) {
                        const float ww = __shfl_sync(0xFFFFFFFFU, w_scale, base_sub + w);
                        const float4 ov = *reinterpret_cast<const float4*>(&s_o[g][w][d]);
                        acc.x = fmaf(ww, ov.x, acc.x);
                        acc.y = fmaf(ww, ov.y, acc.y);
                        acc.z = fmaf(ww, ov.z, acc.z);
                        acc.w = fmaf(ww, ov.w, acc.w);
                    }
                    *reinterpret_cast<float4*>(dst + d) = acc;
                }
            } else {
                const size_t out_off = ((static_cast<size_t>(row) * static_cast<size_t>(n_head)) +
                                        static_cast<size_t>(head)) *
                                       static_cast<size_t>(kHeadDim);
                __nv_bfloat16* const dst = out + out_off;
                if constexpr (kElemsPerThread == 1) {
                    const int d = local_t;
                    float acc = 0.0F;
#pragma unroll
                    for (int w = 0; w < kWorkers; ++w) {
                        const float ww = __shfl_sync(0xFFFFFFFFU, w_scale, base_sub + w);
                        acc = fmaf(ww, s_o[g][w][d], acc);
                    }
                    dst[d] = __float2bfloat16_rn(acc);
                } else if constexpr (kElemsPerThread == 2) {
                    const int d = local_t * 2;
                    float2 acc = make_float2(0.0F, 0.0F);
#pragma unroll
                    for (int w = 0; w < kWorkers; ++w) {
                        const float ww = __shfl_sync(0xFFFFFFFFU, w_scale, base_sub + w);
                        const float2 ov = *reinterpret_cast<const float2*>(&s_o[g][w][d]);
                        acc.x = fmaf(ww, ov.x, acc.x);
                        acc.y = fmaf(ww, ov.y, acc.y);
                    }
                    *reinterpret_cast<uint32_t*>(dst + d) = pack_bf16x2_from_f32(acc.x, acc.y);
                } else {
                    const int d = local_t * 4;
                    float4 acc = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
#pragma unroll
                    for (int w = 0; w < kWorkers; ++w) {
                        const float ww = __shfl_sync(0xFFFFFFFFU, w_scale, base_sub + w);
                        const float4 ov = *reinterpret_cast<const float4*>(&s_o[g][w][d]);
                        acc.x = fmaf(ww, ov.x, acc.x);
                        acc.y = fmaf(ww, ov.y, acc.y);
                        acc.z = fmaf(ww, ov.z, acc.z);
                        acc.w = fmaf(ww, ov.w, acc.w);
                    }
                    *reinterpret_cast<uint2*>(dst + d) = make_uint2(
                        pack_bf16x2_from_f32(acc.x, acc.y), pack_bf16x2_from_f32(acc.z, acc.w));
                }
            }
        }
    }
}

template <int kHeadDim, int kGChunk>
[[nodiscard]] warp_status_t dispatch_fa2_decode_chunk(const AttnDecodeParams& params,
                                                      const AttnSplitKvPlan& plan,
                                                      const KvDeviceView& kv, int group_size,
                                                      int g_blocks, cudaStream_t stream) noexcept {
    const int max_splits = plan.num_splits;
    const dim3 grid(static_cast<uint32_t>(params.total_rows),
                    static_cast<uint32_t>(params.cfg.n_kv * g_blocks),
                    static_cast<uint32_t>(max_splits));
    const dim3 block(static_cast<uint32_t>(kDecodeThreads));

    if (max_splits <= 1) {
        return warp::kernels::launch_pdl(
            fa2_decode_kernel<kHeadDim, kGChunk, false>, grid, block, 0U, stream, params.q,
            params.out, nullptr, nullptr, params.d_row_to_seq, params.d_positions, params.d_kv_lens,
            params.cfg.n_head, group_size, g_blocks, params.cfg.window_size, params.cfg.attn_scale,
            params.sm_count, params.min_kv_per_split, max_splits, kv);
    }

    auto* const scratch_bytes = static_cast<uint8_t*>(params.scratch);
    auto* const partial_o = reinterpret_cast<float*>(scratch_bytes + plan.partial_o_offset);
    auto* const partial_lse = reinterpret_cast<float*>(scratch_bytes + plan.partial_lse_offset);

    if (const warp_status_t st = warp::kernels::launch_pdl(
            fa2_decode_kernel<kHeadDim, kGChunk, true>, grid, block, 0U, stream, params.q,
            params.out, partial_o, partial_lse, params.d_row_to_seq, params.d_positions,
            params.d_kv_lens, params.cfg.n_head, group_size, g_blocks, params.cfg.window_size,
            params.cfg.attn_scale, params.sm_count, params.min_kv_per_split, max_splits, kv);
        st != WARP_OK) {
        return st;
    }

    return launch_attn_split_kv_combine(
        partial_o, partial_lse, params.out, params.d_positions, params.d_kv_lens, params.total_rows,
        params.cfg.n_head, params.cfg.n_kv, params.cfg.head_dim, params.cfg.window_size,
        params.sm_count, params.min_kv_per_split, max_splits, stream);
}

template <int kHeadDim>
[[nodiscard]] warp_status_t
dispatch_fa2_decode_hd(const AttnDecodeParams& params, const AttnSplitKvPlan& plan,
                       const KvDeviceView& kv, cudaStream_t stream) noexcept {
    const int group_size = params.cfg.n_head / params.cfg.n_kv;
    if (group_size == 1) {
        return dispatch_fa2_decode_chunk<kHeadDim, 1>(params, plan, kv, group_size, 1, stream);
    }
    if (group_size == 2) {
        return dispatch_fa2_decode_chunk<kHeadDim, 2>(params, plan, kv, group_size, 1, stream);
    }
    const int g_blocks = (group_size + 3) / 4;
    if ((params.cfg.n_kv * g_blocks) > kMaxGridY) {
        return WARP_ERR_INVALID_ARG;
    }
    return dispatch_fa2_decode_chunk<kHeadDim, 4>(params, plan, kv, group_size, g_blocks, stream);
}

} // namespace

warp_status_t prepare_fa2_decode_kernels(const AttnLayerConfig& cfg) noexcept {
    if (cfg.k_eq_v || cfg.kv_layout == KvStorageLayout::VOnly) {
        return WARP_ERR_INVALID_ARG;
    }
    if (cfg.head_dim != 64 && cfg.head_dim != 128 && cfg.head_dim != 256) {
        return WARP_ERR_INVALID_ARG;
    }
    return WARP_OK;
}

warp_status_t launch_fa2_decode(const AttnDecodeParams& params, const KvBlockGeometry& geom,
                                const AttnSplitKvPlan& plan, cudaStream_t stream) noexcept {
    if (params.cfg.k_eq_v || params.cfg.kv_layout == KvStorageLayout::VOnly ||
        params.cfg.n_kv > kMaxGridY || params.total_rows <= 0 || plan.num_splits <= 0) {
        return WARP_ERR_INVALID_ARG;
    }

    const KvDeviceView kv = make_kv_device_view(params.kv_table, params.cfg, geom);
    switch (params.cfg.head_dim) {
    case 64:
        return dispatch_fa2_decode_hd<64>(params, plan, kv, stream);
    case 128:
        return dispatch_fa2_decode_hd<128>(params, plan, kv, stream);
    case 256:
        return dispatch_fa2_decode_hd<256>(params, plan, kv, stream);
    default:
        return WARP_ERR_INVALID_ARG;
    }
}

} // namespace warp::attn
