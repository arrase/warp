#include "attn_internal.cuh"
#include "attn_kv_access.cuh"
#include "attn_mma_primitives.cuh"
#include "attn_softmax.cuh"
#include "attn_split_d_primitives.cuh"
#include "warp/attn/attn.hpp"
#include "warp/kernels/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace warp::attn {
namespace {

inline constexpr int kPrefillRg = 4;
inline constexpr int kPrefillBr = kPrefillRg * 16;
inline constexpr int kPrefillThreads = kPrefillRg * kSplitDDs * 32;
inline constexpr int kPrefillWarps = kPrefillThreads / 32;

template <typename MaskPolicy, bool kEqV, bool kFoldQ>
__global__ void __launch_bounds__(kPrefillThreads, 1)
    split_d_hd512_prefill_kernel(const __nv_bfloat16* q, __nv_bfloat16* out, int q_len,
                                 int q_offset, int kv_len, int seq_id, int n_head, int gqa_group,
                                 int window_size, float attn_scale, const __nv_bfloat16* k_norm_w,
                                 warp::kernels::RopeTab rope_tab, KvDeviceView kv) {
    constexpr int kVStages = kFoldQ ? 3 : 2;
    using Layout = SplitDSmemLayout<kPrefillRg, kEqV, kFoldQ, kVStages>;

    warp::kernels::pdl_wait();

    extern __shared__ uint4 smem_raw[];
    auto* smem = reinterpret_cast<uint8_t*>(smem_raw);

    // Reverse q_block order so long causal blocks launch first, reducing tail-wave imbalance.
    const int q_block = static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x);
    const int q_head = static_cast<int>(blockIdx.y);
    const int kv_head = q_head / gqa_group;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int rg = warp_id >> 2;
    const int ds = warp_id & 3;
    const int group = lane >> 2;
    const int sub = lane & 3;

    const int q_row_base = q_block * kPrefillBr;
    const int q_row_last =
        ((q_row_base + kPrefillBr - 1) < q_len) ? (q_row_base + kPrefillBr - 1) : (q_len - 1);
    const int q_min = q_offset + q_row_base;
    const int q_max = q_offset + q_row_last;

    int k_start = 0;
    int k_end = 0;
    MaskPolicy::compute_kv_tile_bounds(q_min, q_max, kv_len, window_size, k_start, k_end);
    const int num_tiles = (k_end > k_start) ? ((k_end - k_start + kSplitDBc - 1) / kSplitDBc) : 0;

    float o_acc[kSplitDOTiles][4];
#pragma unroll
    for (int t = 0; t < kSplitDOTiles; ++t) {
        o_acc[t][0] = 0.0F;
        o_acc[t][1] = 0.0F;
        o_acc[t][2] = 0.0F;
        o_acc[t][3] = 0.0F;
    }
    float m0 = kAttnNegInf;
    float m1 = kAttnNegInf;
    float l0 = 0.0F;
    float l1 = 0.0F;

    if (num_tiles > 0) {
        __nv_bfloat16* const qt = Layout::qt_base(smem);
        constexpr int kVecsPerRow = kSplitDHeadDim / 8;
        constexpr int kQRowStep = kPrefillThreads / kVecsPerRow;
        const int vec = tid & (kVecsPerRow - 1);
        const int row_base = tid >> 6;
        const int d_off = vec * 8;
        const size_t q_row_stride =
            static_cast<size_t>(n_head) * static_cast<size_t>(kSplitDHeadDim);
        const size_t q_head_off = static_cast<size_t>(q_head) * static_cast<size_t>(kSplitDHeadDim);

#pragma unroll
        for (int r = row_base; r < kPrefillBr; r += kQRowStep) {
            const int q_row = q_row_base + r;
            const bool valid = (q_row < q_len);
            const void* src =
                valid ? static_cast<const void*>(q + (static_cast<size_t>(q_row) * q_row_stride) +
                                                 q_head_off + d_off)
                      : static_cast<const void*>(q);
            cp_async_cg_16(qt + (r * kSplitDLd) + d_off, src, valid ? 16 : 0);
        }
        cp_async_commit();
        cp_async_wait_all();
        __syncthreads();

        if constexpr (kFoldQ) {
            split_d_fold_unrotated_knorm_into_q<kPrefillThreads, kPrefillBr>(
                qt, Layout::kn_rot(smem), k_norm_w, tid);
            __syncthreads();
        }

        uint32_t q_reg[kSplitDQChunks][4];
        split_d_load_q_regs(qt, rg, ds, lane, q_reg);
        __syncthreads();

        // Prologue KV prefetches.
        split_d_prefetch_kv_tile<kPrefillThreads, kEqV>(Layout::vt_stage(smem, 0),
                                                        Layout::kt_stage(smem, 0), kv, seq_id,
                                                        kv_head, k_start, k_end, tid);
        if constexpr (kVStages == 3) {
            if (num_tiles > 1) {
                split_d_prefetch_kv_tile<kPrefillThreads, kEqV>(
                    Layout::vt_stage(smem, 1), Layout::kt_stage(smem, 1), kv, seq_id, kv_head,
                    k_start + kSplitDBc, k_end, tid);
            }
        }

        const int q_pos0 = q_offset + q_row_base + (rg * 16) + group;
        const int q_pos1 = q_pos0 + 8;
        const float scale_log2 = attn_scale * kAttnLog2E;
        float2* const s_sx_rg = Layout::sx_rg(smem, rg);

        for (int tile = 0; tile < num_tiles; ++tile) {
            const int k_tile_start = k_start + (tile * kSplitDBc);
            const int k_tile_end = k_tile_start + kSplitDBc;
            const bool has_next = (tile + 1) < num_tiles;
            const int cur = (kVStages == 3) ? (tile % 3) : (tile & 1);

            if constexpr (kVStages == 3) {
                if (has_next) {
                    cp_async_wait_group<1>();
                } else {
                    cp_async_wait_group<0>();
                }
                __syncthreads();
                if ((tile + 2) < num_tiles) {
                    const int pf_stage = (tile + 2) % 3;
                    split_d_prefetch_kv_tile<kPrefillThreads, kEqV>(
                        Layout::vt_stage(smem, pf_stage), Layout::kt_stage(smem, pf_stage), kv,
                        seq_id, kv_head, k_tile_start + (2 * kSplitDBc), k_end, tid);
                }
            } else {
                const int nxt = cur ^ 1;
                if (has_next) {
                    split_d_prefetch_kv_tile<kPrefillThreads, kEqV>(
                        Layout::vt_stage(smem, nxt), Layout::kt_stage(smem, nxt), kv, seq_id,
                        kv_head, k_tile_start + kSplitDBc, k_end, tid);
                    cp_async_wait_group<1>();
                } else {
                    cp_async_wait_group<0>();
                }
                __syncthreads();
            }

            __nv_bfloat16* const v_cur = Layout::vt_stage(smem, cur);
            __nv_bfloat16* const k_cur = Layout::kt_stage(smem, cur);

            if constexpr (kFoldQ) {
                split_d_derive_krot_smem_norm<kPrefillWarps>(v_cur, k_cur, Layout::kn_rot(smem),
                                                             rope_tab, k_tile_start, k_end, warp_id,
                                                             lane);
                __syncthreads();
            } else if constexpr (kEqV) {
                split_d_derive_k_from_v_smem<kPrefillRg>(v_cur, k_cur, k_norm_w, rope_tab,
                                                         k_tile_start, k_end, tid);
                __syncthreads();
            }

            float s[8];
            split_d_qk_reduce<kFoldQ, kFoldQ>(s_sx_rg, k_cur, v_cur, q_reg, rg, ds, lane, s);

            const bool unmasked = (k_tile_end <= k_end) &&
                                  MaskPolicy::is_tile_fully_unmasked(q_min, q_max, k_tile_start,
                                                                     k_tile_end, window_size);
            if (unmasked) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    s[i] *= scale_log2;
                }
            } else {
                const int k0 = k_tile_start + (2 * sub);
                const int k1 = k0 + 1;
                const int k2 = k0 + 8;
                const int k3 = k0 + 9;

                s[0] = (k0 < k_end && MaskPolicy::is_valid(q_pos0, k0, window_size))
                           ? (s[0] * scale_log2)
                           : kAttnNegInf;
                s[1] = (k1 < k_end && MaskPolicy::is_valid(q_pos0, k1, window_size))
                           ? (s[1] * scale_log2)
                           : kAttnNegInf;
                s[2] = (k0 < k_end && MaskPolicy::is_valid(q_pos1, k0, window_size))
                           ? (s[2] * scale_log2)
                           : kAttnNegInf;
                s[3] = (k1 < k_end && MaskPolicy::is_valid(q_pos1, k1, window_size))
                           ? (s[3] * scale_log2)
                           : kAttnNegInf;
                s[4] = (k2 < k_end && MaskPolicy::is_valid(q_pos0, k2, window_size))
                           ? (s[4] * scale_log2)
                           : kAttnNegInf;
                s[5] = (k3 < k_end && MaskPolicy::is_valid(q_pos0, k3, window_size))
                           ? (s[5] * scale_log2)
                           : kAttnNegInf;
                s[6] = (k2 < k_end && MaskPolicy::is_valid(q_pos1, k2, window_size))
                           ? (s[6] * scale_log2)
                           : kAttnNegInf;
                s[7] = (k3 < k_end && MaskPolicy::is_valid(q_pos1, k3, window_size))
                           ? (s[7] * scale_log2)
                           : kAttnNegInf;
            }

            split_d_softmax_and_pv<kFoldQ>(v_cur, ds, lane, s, m0, m1, l0, l1, o_acc);

            if constexpr (kVStages != 3) {
                if (has_next) {
                    __syncthreads();
                }
            }
        }
    }

    // Coalesced BF16 SMEM epilogue: reuse dynamic SMEM (66.5 KiB) for 16 B uint4 stores.
    __syncthreads();
    const float inv_l0 = safe_inv_l(l0);
    const float inv_l1 = safe_inv_l(l1);
    __nv_bfloat16* const s_out = Layout::qt_base(smem);
    auto* const s_out_u32 = reinterpret_cast<uint32_t*>(s_out);
    constexpr int kStrideU32 = kSplitDLd / 2;
    const int s_row0 = (rg * 16) + group;
    const int s_row1 = s_row0 + 8;
    const int col_base_u32 = (ds * (kSplitDSliceDim / 2)) + sub;

#pragma unroll
    for (int t = 0; t < kSplitDOTiles; ++t) {
        s_out_u32[(s_row0 * kStrideU32) + col_base_u32 + (t * 4)] =
            pack_bf16x2_from_f32(o_acc[t][0] * inv_l0, o_acc[t][1] * inv_l0);
        s_out_u32[(s_row1 * kStrideU32) + col_base_u32 + (t * 4)] =
            pack_bf16x2_from_f32(o_acc[t][2] * inv_l1, o_acc[t][3] * inv_l1);
    }
    __syncthreads();

    constexpr int kVecsPerRow = kSplitDHeadDim / 8;
    constexpr int kOutRowStep = kPrefillThreads / kVecsPerRow;
    const int vec = tid & (kVecsPerRow - 1);
    const int row_base = tid >> 6;
    const int d_off = vec * 8;
    const size_t row_stride = static_cast<size_t>(n_head) * static_cast<size_t>(kSplitDHeadDim);
    const size_t head_off = static_cast<size_t>(q_head) * static_cast<size_t>(kSplitDHeadDim);

#pragma unroll
    for (int r = row_base; r < kPrefillBr; r += kOutRowStep) {
        const int q_row = q_row_base + r;
        if (q_row < q_len) {
            const auto val = *reinterpret_cast<const uint4*>(s_out + (r * kSplitDLd) + d_off);
            *reinterpret_cast<uint4*>(out + (static_cast<size_t>(q_row) * row_stride) + head_off +
                                      d_off) = val;
        }
    }

    warp::kernels::pdl_launch_dependents();
}

template <typename MaskPolicy, bool kEqV, bool kFoldQ>
[[nodiscard]] warp_status_t dispatch_prefill(const AttnPrefillParams& params,
                                             const KvDeviceView& kv, cudaStream_t stream) noexcept {
    constexpr int kVStages = kFoldQ ? 3 : 2;
    constexpr size_t kSmemBytes = SplitDSmemLayout<kPrefillRg, kEqV, kFoldQ, kVStages>::kTotalBytes;
    const int q_blocks = (params.q_len + kPrefillBr - 1) / kPrefillBr;
    const int gqa_group = params.cfg.n_head / params.cfg.n_kv;
    const dim3 grid(static_cast<uint32_t>(q_blocks), static_cast<uint32_t>(params.cfg.n_head));

    return warp::kernels::launch_pdl(
        split_d_hd512_prefill_kernel<MaskPolicy, kEqV, kFoldQ>, grid, dim3(kPrefillThreads),
        kSmemBytes, stream, params.q, params.out, params.q_len, params.q_offset, params.kv_len,
        params.seq_id, params.cfg.n_head, gqa_group, params.cfg.window_size, params.cfg.attn_scale,
        params.k_norm_w, params.rope_tab, kv);
}

template <typename MaskPolicy> [[nodiscard]] warp_status_t prepare_keqv_prefill_pair() noexcept {
    constexpr size_t kSmemFold = SplitDSmemLayout<kPrefillRg, true, true, 3>::kTotalBytes;
    constexpr size_t kSmemFull = SplitDSmemLayout<kPrefillRg, true, false, 2>::kTotalBytes;
    if (const warp_status_t st = warp::kernels::prepare_dynamic_smem(
            split_d_hd512_prefill_kernel<MaskPolicy, true, true>, kSmemFold);
        st != WARP_OK) {
        return st;
    }
    return warp::kernels::prepare_dynamic_smem(
        split_d_hd512_prefill_kernel<MaskPolicy, true, false>, kSmemFull);
}

} // namespace

warp_status_t prepare_split_d_hd512_prefill_kernels(const AttnLayerConfig& cfg) noexcept {
    if (cfg.head_dim != kSplitDHeadDim) {
        return WARP_ERR_INVALID_ARG;
    }
    if (cfg.k_eq_v) {
        if (cfg.window_size > 0) {
            return prepare_keqv_prefill_pair<SlidingWindowMask>();
        }
        return prepare_keqv_prefill_pair<CausalMask>();
    }
    constexpr size_t kSmem = SplitDSmemLayout<kPrefillRg, false, false, 2>::kTotalBytes;
    if (cfg.window_size > 0) {
        return warp::kernels::prepare_dynamic_smem(
            split_d_hd512_prefill_kernel<SlidingWindowMask, false, false>, kSmem);
    }
    return warp::kernels::prepare_dynamic_smem(
        split_d_hd512_prefill_kernel<CausalMask, false, false>, kSmem);
}

warp_status_t prepare_split_d_hd512_kernels(const AttnLayerConfig& cfg) noexcept {
    if (cfg.head_dim != kSplitDHeadDim) {
        return WARP_ERR_INVALID_ARG;
    }
    if (const warp_status_t st = prepare_split_d_hd512_prefill_kernels(cfg); st != WARP_OK) {
        return st;
    }
    return prepare_split_d_hd512_decode_kernels(cfg);
}

warp_status_t launch_split_d_hd512_prefill(const AttnPrefillParams& params,
                                           const KvBlockGeometry& geom,
                                           cudaStream_t stream) noexcept {
    if (params.cfg.head_dim != kSplitDHeadDim || params.cfg.n_head <= 0 ||
        params.cfg.n_head > kSplitDMaxGridY || params.cfg.n_kv <= 0 || params.q_len <= 0) {
        return WARP_ERR_INVALID_ARG;
    }

    const KvDeviceView kv = make_kv_device_view(params.kv_table, params.cfg, geom);
    if (params.cfg.k_eq_v) {
        const bool fold_q = (params.rope_tab.rotary_pairs <= kSplitDKrotMaxPairs);
        if (params.cfg.window_size > 0) {
            return fold_q ? dispatch_prefill<SlidingWindowMask, true, true>(params, kv, stream)
                          : dispatch_prefill<SlidingWindowMask, true, false>(params, kv, stream);
        }
        return fold_q ? dispatch_prefill<CausalMask, true, true>(params, kv, stream)
                      : dispatch_prefill<CausalMask, true, false>(params, kv, stream);
    }
    if (params.cfg.window_size > 0) {
        return dispatch_prefill<SlidingWindowMask, false, false>(params, kv, stream);
    }
    return dispatch_prefill<CausalMask, false, false>(params, kv, stream);
}

} // namespace warp::attn
