#include "dflash2_kernels.hpp"

#include "attn_mma_primitives.cuh"
#include "attn_softmax.cuh"
#include "warp/checked_math.hpp"
#include "warp/kernels/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace warp::speculative_dflash2 {
namespace {

using warp::attn::cp_async_cg_16;
using warp::attn::cp_async_commit;
using warp::attn::cp_async_wait_all;
using warp::attn::cp_async_wait_group;
using warp::attn::kAttnLog2E;
using warp::attn::kAttnNegInf;
using warp::attn::ldmatrix_x4;
using warp::attn::ldmatrix_x4_trans;
using warp::attn::mma_m16n8k16_bf16;
using warp::attn::pack_bf16x2_from_f32;
using warp::attn::safe_exp2_sub;
using warp::attn::smem_padded_stride_bf16;
using warp::attn::warp_reduce_max_4;
using warp::attn::warp_reduce_sum_4;

inline constexpr int kHeadDim = static_cast<int>(kDflash2AttnHeadDim);
inline constexpr int kChunk = static_cast<int>(kDflash2AttnChunkSize);
inline constexpr int kSplitThreads = 128;
inline constexpr int kSplitWarps = kSplitThreads / 32;
inline constexpr int kTileRows = kSplitWarps * 16; // 64 (8 block tokens x 8 GQA heads in 1 CTA)
inline constexpr int kStride = smem_padded_stride_bf16(kHeadDim); // 136 BF16
inline constexpr int kKvElems = kChunk * kStride;                 // 4352 BF16
inline constexpr int kDBlocks = kHeadDim / 16;                    // 8
inline constexpr int kOBlocks = kHeadDim / 8;                     // 16
inline constexpr int kNBlocks = kChunk / 8;                       // 4
inline constexpr int kKHalves = kChunk / 16;                      // 2
inline constexpr int kVecsPerRow = kHeadDim / 8;                  // 16
inline constexpr int kRowsPerStep = kSplitThreads / kVecsPerRow;  // 8
inline constexpr int kPartialStride = static_cast<int>(kDflash2AttnPartialStrideFloats);
inline constexpr uint32_t kMaxGridY = 65535U;

static_assert(kTileRows * kStride <= 4 * kKvElems);
static_assert(static_cast<size_t>(4 * kKvElems) * sizeof(__nv_bfloat16) == 34816U);

[[nodiscard]] bool is_aligned_16(const void* ptr) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & 15U) == 0U;
}

template <bool kIsCausal>
__global__ void __launch_bounds__(kSplitThreads, 2)
    dflash2_ring_window_attn_split_kernel(const __nv_bfloat16* q, const __nv_bfloat16* ring_k,
                                          const __nv_bfloat16* ring_v,
                                          const Dflash2GpuSlotMeta* d_meta, float* partial_scratch,
                                          int64_t ring_slot_stride_elems, uint32_t block_size,
                                          uint32_t num_heads, uint32_t num_kv_heads,
                                          uint32_t group_size, uint32_t num_m_tiles,
                                          uint32_t sliding_window, uint32_t ring_cap,
                                          uint32_t num_splits, float attn_scale) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    const uint32_t split_idx = blockIdx.x;
    const uint32_t kv_head = blockIdx.y / num_m_tiles;
    const uint32_t m_tile = blockIdx.y - (kv_head * num_m_tiles);
    const uint32_t slot = blockIdx.z;

    const Dflash2GpuSlotMeta meta = d_meta[slot];
    const int64_t pos0 = static_cast<int64_t>(meta.pos0);
    const int64_t min_pos = static_cast<int64_t>(meta.min_pos);
    const int64_t hi_max = pos0 + static_cast<int64_t>(block_size);
    const int64_t win_i64 = static_cast<int64_t>(sliding_window);
    const int64_t global_lo_raw = pos0 - win_i64 + 1LL;
    const int64_t global_lo = (min_pos > global_lo_raw) ? min_pos : global_lo_raw;
    if (pos0 < 0LL || min_pos < 0LL || global_lo >= hi_max) {
        return;
    }

    const int64_t base_chunk = global_lo / static_cast<int64_t>(kChunk);
    const int64_t end_chunk =
        (hi_max + static_cast<int64_t>(kChunk) - 1LL) / static_cast<int64_t>(kChunk);
    const int64_t total_chunks = end_chunk - base_chunk;
    if (static_cast<int64_t>(split_idx) >= total_chunks) {
        return;
    }

    __shared__ __align__(16) __nv_bfloat16 smem_bf16[4 * kKvElems];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tid_in_group = lane & 3;
    const int r_tid = tid >> 4;
    const int c_vec = tid & 15;

    const uint32_t m_total = block_size * group_size;
    const uint32_t m0 = m_tile * static_cast<uint32_t>(kTileRows);

#pragma unroll
    for (int r = r_tid; r < kTileRows; r += kRowsPerStep) {
        const uint32_t m = m0 + static_cast<uint32_t>(r);
        __nv_bfloat16* const dst = smem_bf16 + (r * kStride) + (c_vec * 8);
        if (m < m_total) {
            const uint32_t t = m / group_size;
            const uint32_t q_head = (kv_head * group_size) + (m - (t * group_size));
            const size_t q_off =
                ((((static_cast<size_t>(slot) * static_cast<size_t>(block_size)) + t) *
                  static_cast<size_t>(num_heads)) +
                 q_head) *
                    static_cast<size_t>(kHeadDim) +
                static_cast<size_t>(c_vec * 8);
            cp_async_cg_16(dst, q + q_off, 16);
        } else {
            cp_async_cg_16(dst, q, 0);
        }
    }
    cp_async_commit();
    cp_async_wait_all();
    __syncthreads();

    uint32_t q_frag[kDBlocks][4];
    {
        const int q_ld_row = (warp * 16) + (lane & 15);
        const int q_ld_col = (lane >> 4) * 8;
#pragma unroll
        for (int db = 0; db < kDBlocks; ++db) {
            ldmatrix_x4(q_frag[db][0], q_frag[db][1], q_frag[db][2], q_frag[db][3],
                        smem_bf16 + (q_ld_row * kStride) + (db * 16) + q_ld_col);
        }
    }
    __syncthreads();

    const uint32_t m_a = m0 + static_cast<uint32_t>((warp * 16) + group);
    const uint32_t m_b = m_a + 8U;
    const uint32_t t_a = (m_a < m_total) ? (m_a / group_size) : 0U;
    const uint32_t t_b = (m_b < m_total) ? (m_b / group_size) : 0U;

    const int64_t row_hi_a =
        (m_a < m_total) ? (kIsCausal ? (pos0 + static_cast<int64_t>(t_a) + 1LL) : hi_max) : 0LL;
    const int64_t row_lo_a_raw =
        pos0 + (kIsCausal ? static_cast<int64_t>(t_a) : 0LL) - win_i64 + 1LL;
    const int64_t row_lo_a =
        (m_a < m_total) ? ((min_pos > row_lo_a_raw) ? min_pos : row_lo_a_raw) : 1LL;

    const int64_t row_hi_b =
        (m_b < m_total) ? (kIsCausal ? (pos0 + static_cast<int64_t>(t_b) + 1LL) : hi_max) : 0LL;
    const int64_t row_lo_b_raw =
        pos0 + (kIsCausal ? static_cast<int64_t>(t_b) : 0LL) - win_i64 + 1LL;
    const int64_t row_lo_b =
        (m_b < m_total) ? ((min_pos > row_lo_b_raw) ? min_pos : row_lo_b_raw) : 1LL;

    __nv_bfloat16* const s_k_base = smem_bf16;
    __nv_bfloat16* const s_v_base = smem_bf16 + (2 * kKvElems);
    const __nv_bfloat16* const k_slot =
        ring_k + (static_cast<int64_t>(slot) * ring_slot_stride_elems);
    const __nv_bfloat16* const v_slot =
        ring_v + (static_cast<int64_t>(slot) * ring_slot_stride_elems);
    const auto ring_cap_i64 = static_cast<int64_t>(ring_cap);

    auto load_kv_chunk = [&](int buf, int64_t chunk_idx) {
        const int64_t c0 = (base_chunk + chunk_idx) * static_cast<int64_t>(kChunk);
        const int64_t cell0 = c0 % ring_cap_i64;
        __nv_bfloat16* const sk = s_k_base + (buf * kKvElems);
        __nv_bfloat16* const sv = s_v_base + (buf * kKvElems);
#pragma unroll
        for (int r = r_tid; r < kChunk; r += kRowsPerStep) {
            const int64_t k_pos = c0 + static_cast<int64_t>(r);
            __nv_bfloat16* const dst_k = sk + (r * kStride) + (c_vec * 8);
            __nv_bfloat16* const dst_v = sv + (r * kStride) + (c_vec * 8);
            if (k_pos >= global_lo && k_pos < hi_max) {
                int64_t ce = cell0 + static_cast<int64_t>(r);
                if (ce >= ring_cap_i64) {
                    ce -= ring_cap_i64;
                }
                const size_t src_off =
                    (((static_cast<size_t>(ce) * static_cast<size_t>(num_kv_heads)) + kv_head) *
                     static_cast<size_t>(kHeadDim)) +
                    static_cast<size_t>(c_vec * 8);
                cp_async_cg_16(dst_k, k_slot + src_off, 16);
                cp_async_cg_16(dst_v, v_slot + src_off, 16);
            } else {
                cp_async_cg_16(dst_k, k_slot, 0);
                cp_async_cg_16(dst_v, v_slot, 0);
            }
        }
    };

    const int k_ld_row_off = ((lane >> 4) * 8) + (lane & 7);
    const int k_ld_col_off = ((lane >> 3) & 1) * 8;
    const int v_ld_row_off = lane & 15;
    const int v_ld_col_off = (lane >> 4) * 8;
    const float scale_log2 = attn_scale * kAttnLog2E;

    float o_acc[kOBlocks][4];
#pragma unroll
    for (int ob = 0; ob < kOBlocks; ++ob) {
        o_acc[ob][0] = 0.0F;
        o_acc[ob][1] = 0.0F;
        o_acc[ob][2] = 0.0F;
        o_acc[ob][3] = 0.0F;
    }
    float m_run0 = kAttnNegInf;
    float m_run1 = kAttnNegInf;
    float l_run0 = 0.0F;
    float l_run1 = 0.0F;

    int cur = 0;
    load_kv_chunk(0, static_cast<int64_t>(split_idx));
    cp_async_commit();

    for (int64_t chunk = static_cast<int64_t>(split_idx); chunk < total_chunks;
         chunk += static_cast<int64_t>(num_splits), cur ^= 1) {
        const int64_t next_chunk = chunk + static_cast<int64_t>(num_splits);
        const bool has_next = next_chunk < total_chunks;
        if (has_next) {
            load_kv_chunk(cur ^ 1, next_chunk);
            cp_async_commit();
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();

        float s_acc[kNBlocks][4];
#pragma unroll
        for (int n = 0; n < kNBlocks; ++n) {
            s_acc[n][0] = 0.0F;
            s_acc[n][1] = 0.0F;
            s_acc[n][2] = 0.0F;
            s_acc[n][3] = 0.0F;
        }

        const __nv_bfloat16* const s_k_cur = s_k_base + (cur * kKvElems);
#pragma unroll
        for (int db = 0; db < kDBlocks; ++db) {
            const uint32_t q0 = q_frag[db][0];
            const uint32_t q1 = q_frag[db][1];
            const uint32_t q2 = q_frag[db][2];
            const uint32_t q3 = q_frag[db][3];
#pragma unroll
            for (int kh = 0; kh < kKHalves; ++kh) {
                uint32_t k0 = 0U;
                uint32_t k1 = 0U;
                uint32_t k2 = 0U;
                uint32_t k3 = 0U;
                ldmatrix_x4(k0, k1, k2, k3,
                            s_k_cur + (((kh * 16) + k_ld_row_off) * kStride) + (db * 16) +
                                k_ld_col_off);
                const int n0 = kh * 2;
                const int n1 = n0 + 1;
                mma_m16n8k16_bf16(s_acc[n0][0], s_acc[n0][1], s_acc[n0][2], s_acc[n0][3], q0, q1,
                                  q2, q3, k0, k1, s_acc[n0][0], s_acc[n0][1], s_acc[n0][2],
                                  s_acc[n0][3]);
                mma_m16n8k16_bf16(s_acc[n1][0], s_acc[n1][1], s_acc[n1][2], s_acc[n1][3], q0, q1,
                                  q2, q3, k2, k3, s_acc[n1][0], s_acc[n1][1], s_acc[n1][2],
                                  s_acc[n1][3]);
            }
        }

        const int64_t c0 = (base_chunk + chunk) * static_cast<int64_t>(kChunk);
        const int64_t k_base = c0 + static_cast<int64_t>(2 * tid_in_group);
#pragma unroll
        for (int n = 0; n < kNBlocks; ++n) {
            const int64_t kp0 = k_base + static_cast<int64_t>(n * 8);
            const int64_t kp1 = kp0 + 1LL;
            s_acc[n][0] =
                (kp0 >= row_lo_a && kp0 < row_hi_a) ? (s_acc[n][0] * scale_log2) : kAttnNegInf;
            s_acc[n][1] =
                (kp1 >= row_lo_a && kp1 < row_hi_a) ? (s_acc[n][1] * scale_log2) : kAttnNegInf;
            s_acc[n][2] =
                (kp0 >= row_lo_b && kp0 < row_hi_b) ? (s_acc[n][2] * scale_log2) : kAttnNegInf;
            s_acc[n][3] =
                (kp1 >= row_lo_b && kp1 < row_hi_b) ? (s_acc[n][3] * scale_log2) : kAttnNegInf;
        }

        float m0_tile = kAttnNegInf;
        float m1_tile = kAttnNegInf;
#pragma unroll
        for (int n = 0; n < kNBlocks; ++n) {
            m0_tile = fmaxf(m0_tile, fmaxf(s_acc[n][0], s_acc[n][1]));
            m1_tile = fmaxf(m1_tile, fmaxf(s_acc[n][2], s_acc[n][3]));
        }
        m0_tile = warp_reduce_max_4(m0_tile);
        m1_tile = warp_reduce_max_4(m1_tile);

        const float m0_new = fmaxf(m_run0, m0_tile);
        const float m1_new = fmaxf(m_run1, m1_tile);
        const float alpha0 = safe_exp2_sub(m_run0, m0_new);
        const float alpha1 = safe_exp2_sub(m_run1, m1_new);
        m_run0 = m0_new;
        m_run1 = m1_new;
        l_run0 *= alpha0;
        l_run1 *= alpha1;

        if (!__all_sync(0xFFFFFFFFU, alpha0 == 1.0F && alpha1 == 1.0F)) {
#pragma unroll
            for (int ob = 0; ob < kOBlocks; ++ob) {
                o_acc[ob][0] *= alpha0;
                o_acc[ob][1] *= alpha0;
                o_acc[ob][2] *= alpha1;
                o_acc[ob][3] *= alpha1;
            }
        }

        float l0_tile = 0.0F;
        float l1_tile = 0.0F;
        uint32_t p_frag[kKHalves][4];
#pragma unroll
        for (int kh = 0; kh < kKHalves; ++kh) {
            const int n0 = kh * 2;
            const int n1 = n0 + 1;
            const float p00 = safe_exp2_sub(s_acc[n0][0], m_run0);
            const float p01 = safe_exp2_sub(s_acc[n0][1], m_run0);
            const float p10 = safe_exp2_sub(s_acc[n0][2], m_run1);
            const float p11 = safe_exp2_sub(s_acc[n0][3], m_run1);
            const float p02 = safe_exp2_sub(s_acc[n1][0], m_run0);
            const float p03 = safe_exp2_sub(s_acc[n1][1], m_run0);
            const float p12 = safe_exp2_sub(s_acc[n1][2], m_run1);
            const float p13 = safe_exp2_sub(s_acc[n1][3], m_run1);
            l0_tile += (p00 + p01) + (p02 + p03);
            l1_tile += (p10 + p11) + (p12 + p13);
            p_frag[kh][0] = pack_bf16x2_from_f32(p00, p01);
            p_frag[kh][1] = pack_bf16x2_from_f32(p10, p11);
            p_frag[kh][2] = pack_bf16x2_from_f32(p02, p03);
            p_frag[kh][3] = pack_bf16x2_from_f32(p12, p13);
        }
        l_run0 += warp_reduce_sum_4(l0_tile);
        l_run1 += warp_reduce_sum_4(l1_tile);

        const __nv_bfloat16* const s_v_cur = s_v_base + (cur * kKvElems);
#pragma unroll
        for (int kh = 0; kh < kKHalves; ++kh) {
            const int v_row = (kh * 16) + v_ld_row_off;
#pragma unroll
            for (int db = 0; db < kDBlocks; ++db) {
                uint32_t v0 = 0U;
                uint32_t v1 = 0U;
                uint32_t v2 = 0U;
                uint32_t v3 = 0U;
                ldmatrix_x4_trans(v0, v1, v2, v3,
                                  s_v_cur + (v_row * kStride) + (db * 16) + v_ld_col_off);
                const int o0 = db * 2;
                const int o1 = o0 + 1;
                mma_m16n8k16_bf16(o_acc[o0][0], o_acc[o0][1], o_acc[o0][2], o_acc[o0][3],
                                  p_frag[kh][0], p_frag[kh][1], p_frag[kh][2], p_frag[kh][3], v0,
                                  v1, o_acc[o0][0], o_acc[o0][1], o_acc[o0][2], o_acc[o0][3]);
                mma_m16n8k16_bf16(o_acc[o1][0], o_acc[o1][1], o_acc[o1][2], o_acc[o1][3],
                                  p_frag[kh][0], p_frag[kh][1], p_frag[kh][2], p_frag[kh][3], v2,
                                  v3, o_acc[o1][0], o_acc[o1][1], o_acc[o1][2], o_acc[o1][3]);
            }
        }

        if (has_next) {
            __syncthreads();
        }
    }

    auto store_partial_row = [&]<int kHalfRow>(uint32_t m_idx, uint32_t t_idx, float m_val,
                                               float l_val) {
        if (m_idx >= m_total) {
            return;
        }
        const uint32_t q_head = (kv_head * group_size) + (m_idx - (t_idx * group_size));
        const size_t global_row = (static_cast<size_t>(slot) * static_cast<size_t>(block_size)) +
                                  static_cast<size_t>(t_idx);
        const size_t part_base = (((global_row * static_cast<size_t>(num_heads)) + q_head) *
                                      static_cast<size_t>(num_splits) +
                                  split_idx) *
                                 static_cast<size_t>(kPartialStride);
        float* const dst = partial_scratch + part_base;
        if (tid_in_group == 0) {
            dst[0] = m_val;
            dst[1] = l_val;
        }
        auto* const dst_f2 = reinterpret_cast<float2*>(dst + 4);
#pragma unroll
        for (int ob = 0; ob < kOBlocks; ++ob) {
            const int col_f2 = (ob * 4) + tid_in_group;
            dst_f2[col_f2] = make_float2(o_acc[ob][2 * kHalfRow], o_acc[ob][(2 * kHalfRow) + 1]);
        }
    };

    store_partial_row.template operator()<0>(m_a, t_a, m_run0, l_run0);
    store_partial_row.template operator()<1>(m_b, t_b, m_run1, l_run1);
}

__global__ void __launch_bounds__(kHeadDim)
    dflash2_ring_window_attn_merge_kernel(const float* partial_scratch,
                                          const Dflash2GpuSlotMeta* d_meta, __nv_bfloat16* out,
                                          uint32_t block_size, uint32_t num_heads,
                                          uint32_t sliding_window, uint32_t num_splits) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    const uint32_t h = blockIdx.x;
    const uint32_t global_row = blockIdx.y;
    const uint32_t d = threadIdx.x;
    const uint32_t slot = global_row / block_size;

    const Dflash2GpuSlotMeta meta = d_meta[slot];
    const int64_t pos0 = static_cast<int64_t>(meta.pos0);
    const int64_t min_pos = static_cast<int64_t>(meta.min_pos);
    const int64_t hi_max = pos0 + static_cast<int64_t>(block_size);
    const int64_t global_lo_raw = pos0 - static_cast<int64_t>(sliding_window) + 1LL;
    const int64_t global_lo = (min_pos > global_lo_raw) ? min_pos : global_lo_raw;

    const size_t out_idx =
        (((static_cast<size_t>(global_row) * static_cast<size_t>(num_heads)) + h) *
         static_cast<size_t>(kHeadDim)) +
        d;

    if (pos0 < 0LL || min_pos < 0LL || global_lo >= hi_max) {
        out[out_idx] = __float2bfloat16_rn(0.0F);
        return;
    }

    const int64_t base_chunk = global_lo / static_cast<int64_t>(kChunk);
    const int64_t end_chunk =
        (hi_max + static_cast<int64_t>(kChunk) - 1LL) / static_cast<int64_t>(kChunk);
    const int64_t total_chunks = end_chunk - base_chunk;
    const auto num_splits_i64 = static_cast<int64_t>(num_splits);
    const uint32_t used_splits =
        (total_chunks <= 0LL)
            ? 0U
            : static_cast<uint32_t>((num_splits_i64 < total_chunks) ? num_splits_i64
                                                                    : total_chunks);

    if (used_splits == 0U) {
        out[out_idx] = __float2bfloat16_rn(0.0F);
        return;
    }

    const float* const row_part =
        partial_scratch +
        ((((static_cast<size_t>(global_row) * static_cast<size_t>(num_heads)) + h) *
          static_cast<size_t>(num_splits)) *
         static_cast<size_t>(kPartialStride));

    float m_max = kAttnNegInf;
    for (uint32_t b = 0U; b < used_splits; ++b) {
        const float* const pb = row_part + (static_cast<size_t>(b) * kPartialStride);
        if (pb[1] > 0.0F) {
            m_max = fmaxf(m_max, pb[0]);
        }
    }

    float l_sum = 0.0F;
    float o_sum = 0.0F;
    if (m_max > kAttnNegInf) {
        for (uint32_t b = 0U; b < used_splits; ++b) {
            const float* const pb = row_part + (static_cast<size_t>(b) * kPartialStride);
            const float lb = pb[1];
            const float mb = pb[0];
            if (lb > 0.0F && mb > kAttnNegInf) {
                const float w = exp2f(mb - m_max);
                l_sum = fmaf(lb, w, l_sum);
                o_sum = fmaf(pb[4U + d], w, o_sum);
            }
        }
    }

    const float val = (l_sum > 0.0F) ? (o_sum / l_sum) : 0.0F;
    out[out_idx] = __float2bfloat16_rn(val);
}

} // namespace

uint32_t dflash2_ring_attn_num_splits(uint32_t sliding_window, uint32_t block_size,
                                      uint32_t num_slots, uint32_t num_kv_heads,
                                      uint32_t sm_count) noexcept {
    if (sliding_window == 0U || block_size == 0U || num_slots == 0U || num_kv_heads == 0U) {
        return 0U;
    }
    const uint64_t span = static_cast<uint64_t>(sliding_window) + static_cast<uint64_t>(block_size);
    const uint64_t max_chunks = ((span + static_cast<uint64_t>(kDflash2AttnChunkSize) - 1ULL) /
                                 static_cast<uint64_t>(kDflash2AttnChunkSize)) +
                                1ULL;
    const uint64_t cap_splits =
        std::min<uint64_t>(max_chunks, static_cast<uint64_t>(kDflash2AttnMaxSplits));

    const uint64_t base_ctas =
        static_cast<uint64_t>(num_slots) * static_cast<uint64_t>(num_kv_heads);
    const uint64_t target_waves =
        (sm_count > 0U) ? (static_cast<uint64_t>(sm_count) * 2ULL) : 64ULL;
    const uint64_t target_splits = std::max<uint64_t>(1ULL, target_waves / base_ctas);
    return static_cast<uint32_t>(std::min<uint64_t>(cap_splits, target_splits));
}

size_t dflash2_ring_attn_scratch_bytes(uint32_t num_slots, uint32_t block_size, uint32_t num_heads,
                                       uint32_t head_dim, uint32_t num_splits) noexcept {
    if (num_slots == 0U || block_size == 0U || num_heads == 0U || head_dim != kDflash2AttnHeadDim ||
        num_splits == 0U) {
        return 0U;
    }
    uint64_t rows = 0ULL;
    uint64_t row_heads = 0ULL;
    uint64_t slots = 0ULL;
    uint64_t floats = 0ULL;
    uint64_t bytes = 0ULL;
    if (!checked_mul(static_cast<uint64_t>(num_slots), static_cast<uint64_t>(block_size), rows) ||
        !checked_mul(rows, static_cast<uint64_t>(num_heads), row_heads) ||
        !checked_mul(row_heads, static_cast<uint64_t>(num_splits), slots) ||
        !checked_mul(slots, static_cast<uint64_t>(kDflash2AttnPartialStrideFloats), floats) ||
        !checked_mul(floats, static_cast<uint64_t>(sizeof(float)), bytes)) {
        return 0U;
    }
    return static_cast<size_t>(bytes);
}

warp_status_t dflash2_ring_window_attn_bf16(const Dflash2RingAttnParams& params,
                                            cudaStream_t stream) noexcept {
    if (params.q == nullptr || params.ring_k == nullptr || params.ring_v == nullptr ||
        params.d_meta == nullptr || params.partial_scratch == nullptr || params.out == nullptr ||
        params.num_slots == 0U || params.num_slots > kMaxGridY || params.block_size == 0U ||
        params.num_heads == 0U || params.num_kv_heads == 0U ||
        (params.num_heads % params.num_kv_heads) != 0U || params.head_dim != kDflash2AttnHeadDim ||
        params.sliding_window == 0U || params.ring_cap < kDflash2AttnChunkSize ||
        params.num_splits == 0U || params.num_splits > kDflash2AttnMaxSplits ||
        !std::isfinite(params.attn_scale) || params.attn_scale <= 0.0F) {
        return WARP_ERR_INVALID_ARG;
    }

    if (!is_aligned_16(params.q) || !is_aligned_16(params.ring_k) ||
        !is_aligned_16(params.ring_v) || !is_aligned_16(params.partial_scratch)) {
        return WARP_ERR_INVALID_ARG;
    }

    const int64_t min_ring_stride = static_cast<int64_t>(params.ring_cap) *
                                    static_cast<int64_t>(params.num_kv_heads) *
                                    static_cast<int64_t>(kHeadDim);
    const int64_t ring_stride =
        (params.ring_slot_stride_elems == 0LL) ? min_ring_stride : params.ring_slot_stride_elems;
    if (ring_stride < min_ring_stride || (ring_stride % 8LL) != 0LL) {
        return WARP_ERR_INVALID_ARG;
    }

    const uint32_t group_size = params.num_heads / params.num_kv_heads;
    const uint64_t m_total =
        static_cast<uint64_t>(params.block_size) * static_cast<uint64_t>(group_size);
    const uint64_t num_m_tiles =
        (m_total + static_cast<uint64_t>(kTileRows) - 1ULL) / static_cast<uint64_t>(kTileRows);
    const uint64_t grid_y = static_cast<uint64_t>(params.num_kv_heads) * num_m_tiles;
    const uint64_t total_rows =
        static_cast<uint64_t>(params.num_slots) * static_cast<uint64_t>(params.block_size);
    if (num_m_tiles == 0ULL || grid_y > kMaxGridY || total_rows > kMaxGridY ||
        params.num_heads > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
        return WARP_ERR_INVALID_ARG;
    }

    const dim3 split_grid(params.num_splits, static_cast<uint32_t>(grid_y), params.num_slots);
    const dim3 split_block(static_cast<uint32_t>(kSplitThreads));
    const warp_status_t split_st =
        params.is_causal
            ? warp::kernels::launch_pdl(
                  dflash2_ring_window_attn_split_kernel<true>, split_grid, split_block, 0U, stream,
                  params.q, params.ring_k, params.ring_v, params.d_meta, params.partial_scratch,
                  ring_stride, params.block_size, params.num_heads, params.num_kv_heads, group_size,
                  static_cast<uint32_t>(num_m_tiles), params.sliding_window, params.ring_cap,
                  params.num_splits, params.attn_scale)
            : warp::kernels::launch_pdl(
                  dflash2_ring_window_attn_split_kernel<false>, split_grid, split_block, 0U, stream,
                  params.q, params.ring_k, params.ring_v, params.d_meta, params.partial_scratch,
                  ring_stride, params.block_size, params.num_heads, params.num_kv_heads, group_size,
                  static_cast<uint32_t>(num_m_tiles), params.sliding_window, params.ring_cap,
                  params.num_splits, params.attn_scale);
    if (split_st != WARP_OK) {
        return split_st;
    }

    const dim3 merge_grid(params.num_heads, static_cast<uint32_t>(total_rows));
    const dim3 merge_block(static_cast<uint32_t>(kHeadDim));
    return warp::kernels::launch_pdl(dflash2_ring_window_attn_merge_kernel, merge_grid, merge_block,
                                     0U, stream, params.partial_scratch, params.d_meta, params.out,
                                     params.block_size, params.num_heads, params.sliding_window,
                                     params.num_splits);
}

} // namespace warp::speculative_dflash2
