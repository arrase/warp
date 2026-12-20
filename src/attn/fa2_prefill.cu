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

[[nodiscard]] warp_status_t prepare_fa2_decode_kernels(const AttnLayerConfig& cfg) noexcept;

namespace {

inline constexpr int kMaxGridY = 65535;
inline constexpr int kPrefillBc = 32;
inline constexpr size_t kStaticSmemReserve = 1024U;

// Empirically selected (Gate D on RTX 5060 Ti sm_120) per-HD tiling:
//   HD=64:  RG=4 (Br=64),  DS=1 (128 th), Bc=32, 2K+2V -> 18.4 KiB, 4 CTAs/SM (16 warps/SM)
//   HD=128: RG=8 (Br=128), DS=1 (256 th), Bc=32, 2K+2V -> 34.8 KiB, 1 CTA/SM  ( 8 warps/SM)
//   HD=256: RG=4 (Br=64),  DS=2 (256 th), Bc=32, 2K+2V -> 84.0 KiB, 1 CTA/SM  ( 8 warps/SM, Q in regs)
template <int kHeadDim> inline constexpr int kPrefillRg = (kHeadDim == 128) ? 8 : 4;
template <int kHeadDim> inline constexpr int kPrefillDs = (kHeadDim == 256) ? 2 : 1;
template <int kHeadDim> inline constexpr int kPrefillMinCtas = (kHeadDim == 64) ? 4 : 1;
template <int kHeadDim> inline constexpr bool kPrefillPipeLd = (kHeadDim == 128);

template <int kHeadDim> struct Fa2PrefillLayout {
    static_assert((kHeadDim > 0) && ((kHeadDim % 16) == 0));
    static constexpr int kRg = kPrefillRg<kHeadDim>;
    static constexpr int kDs = kPrefillDs<kHeadDim>;
    static constexpr int kBr = kRg * 16;
    static constexpr int kThreads = kRg * kDs * 32;
    static constexpr int kStride = smem_padded_stride_bf16(kHeadDim);
    static constexpr int kWarpDim = kHeadDim / kDs;
    static constexpr int kWarpDBlocks = kWarpDim / 16;
    static constexpr int kWarpOBlocks = kWarpDim / 8;
    static constexpr int kNBlocks = kPrefillBc / 8;
    static constexpr int kKHalves = kPrefillBc / 16;
    static constexpr int kKvElems = kPrefillBc * kStride;

    static constexpr size_t kQBytes =
        static_cast<size_t>(kBr) * static_cast<size_t>(kStride) * sizeof(__nv_bfloat16);
    static constexpr size_t kKvBytes = static_cast<size_t>(4 * kKvElems) * sizeof(__nv_bfloat16);
    static constexpr size_t kSxF2PerWarp = static_cast<size_t>(kNBlocks * 2) * 32U;
    static constexpr size_t kSxBytes =
        (kDs > 1) ? (static_cast<size_t>(kRg * kDs) * kSxF2PerWarp * sizeof(float2)) : 0U;
    static constexpr size_t kLoopBytes = kKvBytes + kSxBytes;
    static constexpr size_t kTotalBytes = (kLoopBytes > kQBytes) ? kLoopBytes : kQBytes;

    static_assert((kTotalBytes + kStaticSmemReserve) <= warp::kernels::kMaxDynamicSmemBytes);
    static_assert((kKvBytes % 16U) == 0U);
};

static_assert(Fa2PrefillLayout<64>::kTotalBytes == 18432U);
static_assert(Fa2PrefillLayout<128>::kTotalBytes == 34816U);
static_assert(Fa2PrefillLayout<256>::kTotalBytes == 83968U);

template <int kHeadDim>
__device__ __forceinline__ void load_q_tile_cp_async(__nv_bfloat16* s_q, const __nv_bfloat16* q,
                                                     int q_tile_start, int q_len, int n_head,
                                                     int q_head, int tid) noexcept {
    using L = Fa2PrefillLayout<kHeadDim>;
    constexpr int kVecsPerRow = kHeadDim / 8;
    constexpr int kRowsPerStep = L::kThreads / kVecsPerRow;
    static_assert((L::kThreads % kVecsPerRow) == 0);

    const int r_tid = tid / kVecsPerRow;
    const int c_vec = tid - (r_tid * kVecsPerRow);
    const size_t row_stride = static_cast<size_t>(n_head) * static_cast<size_t>(kHeadDim);
    const size_t head_off = (static_cast<size_t>(q_head) * static_cast<size_t>(kHeadDim)) +
                            static_cast<size_t>(c_vec * 8);

#pragma unroll
    for (int r = r_tid; r < L::kBr; r += kRowsPerStep) {
        const int q_row = q_tile_start + r;
        __nv_bfloat16* const dst = s_q + (r * L::kStride) + (c_vec * 8);
        if (q_row < q_len) {
            cp_async_cg_16(dst, q + (static_cast<size_t>(q_row) * row_stride) + head_off, 16);
        } else {
            cp_async_cg_16(dst, q, 0);
        }
    }
}

template <int kHeadDim>
__device__ __forceinline__ void
load_kv_pair_cp_async(__nv_bfloat16* s_k, __nv_bfloat16* s_v, const KvDeviceView& kv, int seq_id,
                      int kv_head, int tile_k_start, int k_end, int tid) noexcept {
    using L = Fa2PrefillLayout<kHeadDim>;
    constexpr int kVecsPerRow = kHeadDim / 8;
    constexpr int kRowsPerStep = L::kThreads / kVecsPerRow;
    static_assert((L::kThreads % kVecsPerRow) == 0);

    const int r_tid = tid / kVecsPerRow;
    const int c_vec = tid - (r_tid * kVecsPerRow);
    const int ring_cap = kv.ring_capacity_tokens;

    // Fast path: power-of-2 block_tokens and (no ring OR ring_cap >= Bc so at most 1 wrap).
    // Keeps the unrolled inner loop free of software div/mod and extra reconvergence branches.
    if (seq_id >= 0 && kv.block_tokens_shift >= 0 && (ring_cap == 0 || ring_cap >= kPrefillBc)) {
        const int shift = kv.block_tokens_shift;
        const int mask = kv.block_tokens_mask;
        const size_t seq_off =
            static_cast<size_t>(seq_id) * static_cast<size_t>(kv.max_logical_blocks_per_seq);
        const bool is_unified = (kv.kv_layout == KvStorageLayout::UnifiedKV);
        const int ring_base = (ring_cap > 0) ? (tile_k_start % ring_cap) : tile_k_start;

#pragma unroll
        for (int r = r_tid; r < kPrefillBc; r += kRowsPerStep) {
            const int k_pos = tile_k_start + r;
            const int dst_off = (r * L::kStride) + (c_vec * 8);
            const void* k_src = kv.base_va;
            const void* v_src = kv.base_va;
            int k_bytes = 0;
            int v_bytes = 0;
            if (k_pos < k_end) {
                int32_t ring_pos = ring_base + r;
                if (ring_cap > 0 && ring_pos >= ring_cap) {
                    ring_pos -= ring_cap;
                }
                const int32_t logical_blk = ring_pos >> shift;
                const int tok_in_blk = ring_pos & mask;
                if (logical_blk >= 0 && logical_blk < kv.max_logical_blocks_per_seq) {
                    const size_t entry = seq_off + static_cast<size_t>(logical_blk);
                    uint32_t k_blk = kv.guard_block_id;
                    uint32_t v_blk = kv.guard_block_id;
                    if (is_unified) {
                        const uint32_t raw = kv.d_block_tables[entry];
                        k_blk = raw;
                        v_blk = raw;
                    } else {
                        k_blk = kv.d_block_tables[entry * 2U];
                        v_blk = kv.d_block_tables[(entry * 2U) + 1U];
                    }
                    if (k_blk < kv.guard_block_id) {
                        k_src = kv_k_head_ptr(kv, k_blk, tok_in_blk, kv_head) + (c_vec * 8);
                        k_bytes = 16;
                    }
                    if (v_blk < kv.guard_block_id) {
                        v_src = kv_v_head_ptr(kv, v_blk, tok_in_blk, kv_head) + (c_vec * 8);
                        v_bytes = 16;
                    }
                }
            }
            cp_async_cg_16(s_k + dst_off, k_src, k_bytes);
            cp_async_cg_16(s_v + dst_off, v_src, v_bytes);
        }
        return;
    }

    // Generic fallback (non-power-of-2 block_tokens or tiny synthetic ring_cap < Bc).
#pragma unroll 1
    for (int r = r_tid; r < kPrefillBc; r += kRowsPerStep) {
        const int k_pos = tile_k_start + r;
        const int dst_off = (r * L::kStride) + (c_vec * 8);
        const void* k_src = kv.base_va;
        const void* v_src = kv.base_va;
        int k_bytes = 0;
        int v_bytes = 0;
        if (k_pos < k_end) {
            uint32_t k_blk = kv.guard_block_id;
            uint32_t v_blk = kv.guard_block_id;
            int tok_in_blk = 0;
            kv_block_ids_for_pos(kv, seq_id, k_pos, k_blk, v_blk, tok_in_blk);
            if (k_blk < kv.guard_block_id) {
                k_src = kv_k_head_ptr(kv, k_blk, tok_in_blk, kv_head) + (c_vec * 8);
                k_bytes = 16;
            }
            if (v_blk < kv.guard_block_id) {
                v_src = kv_v_head_ptr(kv, v_blk, tok_in_blk, kv_head) + (c_vec * 8);
                v_bytes = 16;
            }
        }
        cp_async_cg_16(s_k + dst_off, k_src, k_bytes);
        cp_async_cg_16(s_v + dst_off, v_src, v_bytes);
    }
}

template <int kHeadDim, typename MaskPolicy>
__global__ void __launch_bounds__(Fa2PrefillLayout<kHeadDim>::kThreads, kPrefillMinCtas<kHeadDim>)
    fa2_prefill_kernel(const __nv_bfloat16* q, __nv_bfloat16* out, int q_len, int q_offset,
                       int kv_len, int seq_id, int n_head, int group_size, int window_size,
                       float attn_scale, KvDeviceView kv) {
    using L = Fa2PrefillLayout<kHeadDim>;
    constexpr bool kPipeLd = kPrefillPipeLd<kHeadDim>;

    warp::kernels::pdl_wait();

    // Reverse q_block so long causal blocks launch first, reducing wave-tail imbalance.
    const int q_block = static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x);
    const int q_tile_start = q_block * L::kBr;
    const int q_head = static_cast<int>(blockIdx.y);
    const int kv_head = q_head / group_size;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int rg = (L::kDs == 1) ? warp_id : (warp_id / L::kDs);
    const int ds = (L::kDs == 1) ? 0 : (warp_id % L::kDs);
    const int group = lane >> 2;
    const int tid_in_group = lane & 3;
    const int d_warp_base = ds * L::kWarpDim;

    const int q_tile_rows = ((q_len - q_tile_start) < L::kBr) ? (q_len - q_tile_start) : L::kBr;
    const int q_min = q_offset + q_tile_start;
    const int q_max = q_min + q_tile_rows - 1;

    int k_start = 0;
    int k_end = 0;
    MaskPolicy::compute_kv_tile_bounds(q_min, q_max, kv_len, window_size, k_start, k_end);

    extern __shared__ __align__(16) uint8_t smem_raw[];
    auto* const smem_bf16 = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* const s_k_base = smem_bf16;
    __nv_bfloat16* const s_v_base = smem_bf16 + (2 * L::kKvElems);
    auto* const s_sx_f2 = reinterpret_cast<float2*>(smem_raw + L::kKvBytes);

    float o_acc[L::kWarpOBlocks][4];
#pragma unroll
    for (int ob = 0; ob < L::kWarpOBlocks; ++ob) {
        o_acc[ob][0] = 0.0F;
        o_acc[ob][1] = 0.0F;
        o_acc[ob][2] = 0.0F;
        o_acc[ob][3] = 0.0F;
    }
    float m0 = kAttnNegInf;
    float m1 = kAttnNegInf;
    float l0 = 0.0F;
    float l1 = 0.0F;

    if (k_start < k_end) {
        load_q_tile_cp_async<kHeadDim>(smem_bf16, q, q_tile_start, q_len, n_head, q_head, tid);
        cp_async_commit();
        cp_async_wait_all();
        __syncthreads();

        uint32_t q_frag[L::kWarpDBlocks][4];
        {
            const int q_ld_row = (rg * 16) + (lane & 15);
            const int q_ld_col = d_warp_base + ((lane >> 4) * 8);
#pragma unroll
            for (int db = 0; db < L::kWarpDBlocks; ++db) {
                ldmatrix_x4(q_frag[db][0], q_frag[db][1], q_frag[db][2], q_frag[db][3],
                            smem_bf16 + (q_ld_row * L::kStride) + (db * 16) + q_ld_col);
            }
        }
        __syncthreads();

        const int q_pos0 = q_offset + q_tile_start + (rg * 16) + group;
        const int q_pos1 = q_pos0 + 8;
        const float scale_log2 = attn_scale * kAttnLog2E;

        load_kv_pair_cp_async<kHeadDim>(s_k_base, s_v_base, kv, seq_id, kv_head, k_start, k_end,
                                        tid);
        cp_async_commit();

        const int k_ld_row_off = ((lane >> 4) * 8) + (lane & 7);
        const int k_ld_col_off = d_warp_base + (((lane >> 3) & 1) * 8);
        const int v_ld_row_off = lane & 15;
        const int v_ld_col_off = d_warp_base + ((lane >> 4) * 8);

        for (int tile_k_start = k_start, cur = 0; tile_k_start < k_end;
             tile_k_start += kPrefillBc, cur ^= 1) {
            const int nxt = cur ^ 1;
            const int next_k_start = tile_k_start + kPrefillBc;

            if (next_k_start < k_end) {
                load_kv_pair_cp_async<kHeadDim>(s_k_base + (nxt * L::kKvElems),
                                                s_v_base + (nxt * L::kKvElems), kv, seq_id, kv_head,
                                                next_k_start, k_end, tid);
                cp_async_commit();
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_group<0>();
            }
            __syncthreads();

            float s_acc[L::kNBlocks][4];
#pragma unroll
            for (int n = 0; n < L::kNBlocks; ++n) {
                s_acc[n][0] = 0.0F;
                s_acc[n][1] = 0.0F;
                s_acc[n][2] = 0.0F;
                s_acc[n][3] = 0.0F;
            }

            const __nv_bfloat16* const s_k_cur = s_k_base + (cur * L::kKvElems);
#pragma unroll
            for (int db = 0; db < L::kWarpDBlocks; ++db) {
                const uint32_t q0 = q_frag[db][0];
                const uint32_t q1 = q_frag[db][1];
                const uint32_t q2 = q_frag[db][2];
                const uint32_t q3 = q_frag[db][3];

                if constexpr (kPipeLd) {
                    uint32_t c0 = 0U;
                    uint32_t c1 = 0U;
                    uint32_t c2 = 0U;
                    uint32_t c3 = 0U;
                    ldmatrix_x4(c0, c1, c2, c3,
                                s_k_cur + (k_ld_row_off * L::kStride) + (db * 16) + k_ld_col_off);
#pragma unroll
                    for (int kh = 0; kh < L::kKHalves; ++kh) {
                        uint32_t n0 = 0U;
                        uint32_t n1 = 0U;
                        uint32_t n2 = 0U;
                        uint32_t n3 = 0U;
                        if ((kh + 1) < L::kKHalves) {
                            ldmatrix_x4(n0, n1, n2, n3,
                                        s_k_cur + ((((kh + 1) * 16) + k_ld_row_off) * L::kStride) +
                                            (db * 16) + k_ld_col_off);
                        }
                        const int nb0 = kh * 2;
                        const int nb1 = nb0 + 1;
                        mma_m16n8k16_bf16(s_acc[nb0][0], s_acc[nb0][1], s_acc[nb0][2],
                                          s_acc[nb0][3], q0, q1, q2, q3, c0, c1, s_acc[nb0][0],
                                          s_acc[nb0][1], s_acc[nb0][2], s_acc[nb0][3]);
                        mma_m16n8k16_bf16(s_acc[nb1][0], s_acc[nb1][1], s_acc[nb1][2],
                                          s_acc[nb1][3], q0, q1, q2, q3, c2, c3, s_acc[nb1][0],
                                          s_acc[nb1][1], s_acc[nb1][2], s_acc[nb1][3]);
                        if ((kh + 1) < L::kKHalves) {
                            c0 = n0;
                            c1 = n1;
                            c2 = n2;
                            c3 = n3;
                        }
                    }
                } else {
#pragma unroll
                    for (int kh = 0; kh < L::kKHalves; ++kh) {
                        uint32_t k0 = 0U;
                        uint32_t k1 = 0U;
                        uint32_t k2 = 0U;
                        uint32_t k3 = 0U;
                        ldmatrix_x4(k0, k1, k2, k3,
                                    s_k_cur + (((kh * 16) + k_ld_row_off) * L::kStride) +
                                        (db * 16) + k_ld_col_off);
                        const int n0 = kh * 2;
                        const int n1 = n0 + 1;
                        mma_m16n8k16_bf16(s_acc[n0][0], s_acc[n0][1], s_acc[n0][2], s_acc[n0][3],
                                          q0, q1, q2, q3, k0, k1, s_acc[n0][0], s_acc[n0][1],
                                          s_acc[n0][2], s_acc[n0][3]);
                        mma_m16n8k16_bf16(s_acc[n1][0], s_acc[n1][1], s_acc[n1][2], s_acc[n1][3],
                                          q0, q1, q2, q3, k2, k3, s_acc[n1][0], s_acc[n1][1],
                                          s_acc[n1][2], s_acc[n1][3]);
                    }
                }
            }

            if constexpr (L::kDs == 2) {
                const size_t my_base = static_cast<size_t>((rg * 2) + ds) * L::kSxF2PerWarp;
                const size_t oth_base = static_cast<size_t>((rg * 2) + (ds ^ 1)) * L::kSxF2PerWarp;
#pragma unroll
                for (int n = 0; n < L::kNBlocks; ++n) {
                    s_sx_f2[my_base + ((n * 2) * 32) + lane] =
                        make_float2(s_acc[n][0], s_acc[n][1]);
                    s_sx_f2[my_base + (((n * 2) + 1) * 32) + lane] =
                        make_float2(s_acc[n][2], s_acc[n][3]);
                }
                bar_sync(rg + 1, 64);
#pragma unroll
                for (int n = 0; n < L::kNBlocks; ++n) {
                    const float2 o0 = s_sx_f2[oth_base + ((n * 2) * 32) + lane];
                    const float2 o1 = s_sx_f2[oth_base + (((n * 2) + 1) * 32) + lane];
                    s_acc[n][0] += o0.x;
                    s_acc[n][1] += o0.y;
                    s_acc[n][2] += o1.x;
                    s_acc[n][3] += o1.y;
                }
            }

#pragma unroll
            for (int n = 0; n < L::kNBlocks; ++n) {
                s_acc[n][0] *= scale_log2;
                s_acc[n][1] *= scale_log2;
                s_acc[n][2] *= scale_log2;
                s_acc[n][3] *= scale_log2;
            }

            if ((next_k_start > k_end) ||
                !MaskPolicy::is_tile_fully_unmasked(q_min, q_max, tile_k_start, next_k_start,
                                                    window_size)) {
                const int k_base = tile_k_start + (2 * tid_in_group);
#pragma unroll
                for (int n = 0; n < L::kNBlocks; ++n) {
                    const int k0_pos = k_base + (n * 8);
                    const int k1_pos = k0_pos + 1;
                    if (k0_pos >= k_end || !MaskPolicy::is_valid(q_pos0, k0_pos, window_size)) {
                        s_acc[n][0] = kAttnNegInf;
                    }
                    if (k1_pos >= k_end || !MaskPolicy::is_valid(q_pos0, k1_pos, window_size)) {
                        s_acc[n][1] = kAttnNegInf;
                    }
                    if (k0_pos >= k_end || !MaskPolicy::is_valid(q_pos1, k0_pos, window_size)) {
                        s_acc[n][2] = kAttnNegInf;
                    }
                    if (k1_pos >= k_end || !MaskPolicy::is_valid(q_pos1, k1_pos, window_size)) {
                        s_acc[n][3] = kAttnNegInf;
                    }
                }
            }

            float m0_tile = kAttnNegInf;
            float m1_tile = kAttnNegInf;
#pragma unroll
            for (int n = 0; n < L::kNBlocks; ++n) {
                m0_tile = fmaxf(m0_tile, fmaxf(s_acc[n][0], s_acc[n][1]));
                m1_tile = fmaxf(m1_tile, fmaxf(s_acc[n][2], s_acc[n][3]));
            }
            m0_tile = warp_reduce_max_4(m0_tile);
            m1_tile = warp_reduce_max_4(m1_tile);

            const float m0_new = fmaxf(m0, m0_tile);
            const float m1_new = fmaxf(m1, m1_tile);
            const float alpha0 = safe_exp2_sub(m0, m0_new);
            const float alpha1 = safe_exp2_sub(m1, m1_new);
            m0 = m0_new;
            m1 = m1_new;
            l0 *= alpha0;
            l1 *= alpha1;

            if (!__all_sync(0xFFFFFFFFU, alpha0 == 1.0F && alpha1 == 1.0F)) {
#pragma unroll
                for (int ob = 0; ob < L::kWarpOBlocks; ++ob) {
                    o_acc[ob][0] *= alpha0;
                    o_acc[ob][1] *= alpha0;
                    o_acc[ob][2] *= alpha1;
                    o_acc[ob][3] *= alpha1;
                }
            }

            float l0_tile = 0.0F;
            float l1_tile = 0.0F;
            uint32_t p_frag[L::kKHalves][4];
#pragma unroll
            for (int kh = 0; kh < L::kKHalves; ++kh) {
                const int n0 = kh * 2;
                const int n1 = n0 + 1;
                const float p00 = safe_exp2_sub(s_acc[n0][0], m0);
                const float p01 = safe_exp2_sub(s_acc[n0][1], m0);
                const float p10 = safe_exp2_sub(s_acc[n0][2], m1);
                const float p11 = safe_exp2_sub(s_acc[n0][3], m1);
                const float p02 = safe_exp2_sub(s_acc[n1][0], m0);
                const float p03 = safe_exp2_sub(s_acc[n1][1], m0);
                const float p12 = safe_exp2_sub(s_acc[n1][2], m1);
                const float p13 = safe_exp2_sub(s_acc[n1][3], m1);
                l0_tile += (p00 + p01) + (p02 + p03);
                l1_tile += (p10 + p11) + (p12 + p13);
                p_frag[kh][0] = pack_bf16x2_from_f32(p00, p01);
                p_frag[kh][1] = pack_bf16x2_from_f32(p10, p11);
                p_frag[kh][2] = pack_bf16x2_from_f32(p02, p03);
                p_frag[kh][3] = pack_bf16x2_from_f32(p12, p13);
            }
            l0 += warp_reduce_sum_4(l0_tile);
            l1 += warp_reduce_sum_4(l1_tile);

            const __nv_bfloat16* const s_v_cur = s_v_base + (cur * L::kKvElems);
#pragma unroll
            for (int kh = 0; kh < L::kKHalves; ++kh) {
                const int v_row = (kh * 16) + v_ld_row_off;
                if constexpr (kPipeLd) {
                    uint32_t c0 = 0U;
                    uint32_t c1 = 0U;
                    uint32_t c2 = 0U;
                    uint32_t c3 = 0U;
                    ldmatrix_x4_trans(c0, c1, c2, c3,
                                      s_v_cur + (v_row * L::kStride) + v_ld_col_off);
#pragma unroll
                    for (int db = 0; db < L::kWarpDBlocks; ++db) {
                        uint32_t n0 = 0U;
                        uint32_t n1 = 0U;
                        uint32_t n2 = 0U;
                        uint32_t n3 = 0U;
                        if ((db + 1) < L::kWarpDBlocks) {
                            ldmatrix_x4_trans(n0, n1, n2, n3,
                                              s_v_cur + (v_row * L::kStride) + ((db + 1) * 16) +
                                                  v_ld_col_off);
                        }
                        const int o0 = db * 2;
                        const int o1 = o0 + 1;
                        mma_m16n8k16_bf16(o_acc[o0][0], o_acc[o0][1], o_acc[o0][2], o_acc[o0][3],
                                          p_frag[kh][0], p_frag[kh][1], p_frag[kh][2],
                                          p_frag[kh][3], c0, c1, o_acc[o0][0], o_acc[o0][1],
                                          o_acc[o0][2], o_acc[o0][3]);
                        mma_m16n8k16_bf16(o_acc[o1][0], o_acc[o1][1], o_acc[o1][2], o_acc[o1][3],
                                          p_frag[kh][0], p_frag[kh][1], p_frag[kh][2],
                                          p_frag[kh][3], c2, c3, o_acc[o1][0], o_acc[o1][1],
                                          o_acc[o1][2], o_acc[o1][3]);
                        if ((db + 1) < L::kWarpDBlocks) {
                            c0 = n0;
                            c1 = n1;
                            c2 = n2;
                            c3 = n3;
                        }
                    }
                } else {
#pragma unroll
                    for (int db = 0; db < L::kWarpDBlocks; ++db) {
                        uint32_t v0 = 0U;
                        uint32_t v1 = 0U;
                        uint32_t v2 = 0U;
                        uint32_t v3 = 0U;
                        ldmatrix_x4_trans(v0, v1, v2, v3,
                                          s_v_cur + (v_row * L::kStride) + (db * 16) +
                                              v_ld_col_off);
                        const int o0 = db * 2;
                        const int o1 = o0 + 1;
                        mma_m16n8k16_bf16(o_acc[o0][0], o_acc[o0][1], o_acc[o0][2], o_acc[o0][3],
                                          p_frag[kh][0], p_frag[kh][1], p_frag[kh][2],
                                          p_frag[kh][3], v0, v1, o_acc[o0][0], o_acc[o0][1],
                                          o_acc[o0][2], o_acc[o0][3]);
                        mma_m16n8k16_bf16(o_acc[o1][0], o_acc[o1][1], o_acc[o1][2], o_acc[o1][3],
                                          p_frag[kh][0], p_frag[kh][1], p_frag[kh][2],
                                          p_frag[kh][3], v2, v3, o_acc[o1][0], o_acc[o1][1],
                                          o_acc[o1][2], o_acc[o1][3]);
                    }
                }
            }

            if (next_k_start < k_end) {
                __syncthreads();
            }
        }
    }

    __syncthreads();
    const float inv_l0 = safe_inv_l(l0);
    const float inv_l1 = safe_inv_l(l1);
    const int s_row0 = (rg * 16) + group;
    const int s_row1 = s_row0 + 8;
    auto* const s_out_u32 = reinterpret_cast<uint32_t*>(smem_bf16);
    constexpr int kStrideU32 = L::kStride / 2;
    const int col_base_u32 = (d_warp_base / 2) + tid_in_group;

#pragma unroll
    for (int ob = 0; ob < L::kWarpOBlocks; ++ob) {
        const int col_u32 = col_base_u32 + (ob * 4);
        s_out_u32[(s_row0 * kStrideU32) + col_u32] =
            pack_bf16x2_from_f32(o_acc[ob][0] * inv_l0, o_acc[ob][1] * inv_l0);
        s_out_u32[(s_row1 * kStrideU32) + col_u32] =
            pack_bf16x2_from_f32(o_acc[ob][2] * inv_l1, o_acc[ob][3] * inv_l1);
    }
    __syncthreads();

    constexpr int kVecsPerRow = kHeadDim / 8;
    constexpr int kRowsPerStep = L::kThreads / kVecsPerRow;
    const int r_tid = tid / kVecsPerRow;
    const int c_vec = tid - (r_tid * kVecsPerRow);
    const size_t row_stride = static_cast<size_t>(n_head) * static_cast<size_t>(kHeadDim);
    const size_t head_off = (static_cast<size_t>(q_head) * static_cast<size_t>(kHeadDim)) +
                            static_cast<size_t>(c_vec * 8);
#pragma unroll
    for (int r = r_tid; r < L::kBr; r += kRowsPerStep) {
        const int q_row = q_tile_start + r;
        if (q_row < q_len) {
            const auto val =
                *reinterpret_cast<const uint4*>(smem_bf16 + (r * L::kStride) + (c_vec * 8));
            *reinterpret_cast<uint4*>(out + (static_cast<size_t>(q_row) * row_stride) + head_off) =
                val;
        }
    }

    warp::kernels::pdl_launch_dependents();
}

template <int kHeadDim>
[[nodiscard]] warp_status_t prepare_fa2_prefill_hd(bool sliding_window) noexcept {
    constexpr size_t kSmem = Fa2PrefillLayout<kHeadDim>::kTotalBytes;
    if (sliding_window) {
        return warp::kernels::prepare_dynamic_smem(fa2_prefill_kernel<kHeadDim, SlidingWindowMask>,
                                                   kSmem);
    }
    return warp::kernels::prepare_dynamic_smem(fa2_prefill_kernel<kHeadDim, CausalMask>, kSmem);
}

template <int kHeadDim>
[[nodiscard]] warp_status_t dispatch_fa2_prefill_hd(const AttnPrefillParams& params,
                                                    const KvDeviceView& kv,
                                                    cudaStream_t stream) noexcept {
    using L = Fa2PrefillLayout<kHeadDim>;
    const int q_tiles = (params.q_len + L::kBr - 1) / L::kBr;
    const dim3 grid(static_cast<uint32_t>(q_tiles), static_cast<uint32_t>(params.cfg.n_head));
    const dim3 block(static_cast<uint32_t>(L::kThreads));
    const int group_size = params.cfg.n_head / params.cfg.n_kv;

    if (params.cfg.window_size > 0) {
        return warp::kernels::launch_pdl(
            fa2_prefill_kernel<kHeadDim, SlidingWindowMask>, grid, block, L::kTotalBytes, stream,
            params.q, params.out, params.q_len, params.q_offset, params.kv_len, params.seq_id,
            params.cfg.n_head, group_size, params.cfg.window_size, params.cfg.attn_scale, kv);
    }
    return warp::kernels::launch_pdl(
        fa2_prefill_kernel<kHeadDim, CausalMask>, grid, block, L::kTotalBytes, stream, params.q,
        params.out, params.q_len, params.q_offset, params.kv_len, params.seq_id, params.cfg.n_head,
        group_size, params.cfg.window_size, params.cfg.attn_scale, kv);
}

} // namespace

warp_status_t prepare_fa2_kernels(const AttnLayerConfig& cfg) noexcept {
    if (cfg.k_eq_v || cfg.kv_layout == KvStorageLayout::VOnly) {
        return WARP_ERR_INVALID_ARG;
    }

    const bool swa = cfg.window_size > 0;
    warp_status_t st = WARP_ERR_INVALID_ARG;
    switch (cfg.head_dim) {
    case 64:
        st = prepare_fa2_prefill_hd<64>(swa);
        break;
    case 128:
        st = prepare_fa2_prefill_hd<128>(swa);
        break;
    case 256:
        st = prepare_fa2_prefill_hd<256>(swa);
        break;
    default:
        return WARP_ERR_INVALID_ARG;
    }
    if (st != WARP_OK) {
        return st;
    }
    return prepare_fa2_decode_kernels(cfg);
}

warp_status_t launch_fa2_prefill(const AttnPrefillParams& params, const KvBlockGeometry& geom,
                                 cudaStream_t stream) noexcept {
    if (params.cfg.k_eq_v || params.cfg.kv_layout == KvStorageLayout::VOnly ||
        params.cfg.n_head > kMaxGridY) {
        return WARP_ERR_INVALID_ARG;
    }

    const KvDeviceView kv = make_kv_device_view(params.kv_table, params.cfg, geom);
    switch (params.cfg.head_dim) {
    case 64:
        return dispatch_fa2_prefill_hd<64>(params, kv, stream);
    case 128:
        return dispatch_fa2_prefill_hd<128>(params, kv, stream);
    case 256:
        return dispatch_fa2_prefill_hd<256>(params, kv, stream);
    default:
        return WARP_ERR_INVALID_ARG;
    }
}

} // namespace warp::attn
