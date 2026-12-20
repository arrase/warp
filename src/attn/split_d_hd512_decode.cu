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

inline constexpr int kDecodeRg = 1;
inline constexpr int kDecodeBr = kDecodeRg * 16;
inline constexpr int kDecodeThreads = kDecodeRg * kSplitDDs * 32;
inline constexpr int kDecodeWarps = kDecodeThreads / 32;

template <bool kEqV, bool kFoldQ, bool kSplitKv>
__global__ void __launch_bounds__(kDecodeThreads, kFoldQ ? 3 : 1)
    split_d_hd512_decode_kernel(const __nv_bfloat16* q, __nv_bfloat16* out, float* partial_o,
                                float* partial_lse, const int32_t* d_row_to_seq,
                                const int32_t* d_positions, const int32_t* d_kv_lens, int n_head,
                                int gqa_group, int window_size, float attn_scale,
                                const __nv_bfloat16* k_norm_w, warp::kernels::RopeTab rope_tab,
                                KvDeviceView kv, int sm_count, int min_kv_per_split,
                                int max_splits) {
    constexpr int kVStages = kFoldQ ? 1 : 2;
    using Layout = SplitDSmemLayout<kDecodeRg, kEqV, kFoldQ, kVStages>;

    warp::kernels::pdl_wait();

    const int row = static_cast<int>(blockIdx.x);
    const int kv_head = static_cast<int>(blockIdx.y);
    const int split_idx = static_cast<int>(blockIdx.z);

    const int32_t q_pos = d_positions[row];
    const int32_t kv_len = (d_kv_lens != nullptr) ? d_kv_lens[row] : (q_pos + 1);
    const int seq_id = (d_row_to_seq != nullptr) ? d_row_to_seq[row] : 0;

    int row_k_start = 0;
    int row_k_end = 0;
    compute_decode_row_kv_range(q_pos, kv_len, window_size, row_k_start, row_k_end);

    int k_start = row_k_start;
    int k_end = row_k_end;
    if constexpr (kSplitKv) {
        int row_splits = choose_attn_split_kv_device(row_k_end - row_k_start, kv.n_kv, sm_count,
                                                     min_kv_per_split);
        if (row_splits > max_splits) {
            row_splits = max_splits;
        }
        // CTA-uniform early exit before any __syncthreads() or bar_sync().
        if (split_idx >= row_splits) {
            warp::kernels::pdl_launch_dependents();
            return;
        }
        split_kv_bounds_for_split(row_k_start, row_k_end, split_idx, row_splits, k_start, k_end);
    }

    extern __shared__ uint4 smem_raw[];
    auto* smem = reinterpret_cast<uint8_t*>(smem_raw);

    const int tid = static_cast<int>(threadIdx.x);
    const int ds = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int sub = lane & 3;
    const int q_head_base = kv_head * gqa_group;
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
        // Pack all G = n_head / n_kv Q heads sharing kv_head into the 16 rows of RG = 1.
        __nv_bfloat16* const qt = Layout::qt_base(smem);
        constexpr int kVecsPerRow = kSplitDHeadDim / 8;
        constexpr int kQRowStep = kDecodeThreads / kVecsPerRow;
        const int vec = tid & (kVecsPerRow - 1);
        const int row_base = tid >> 6;
        const int d_off = vec * 8;
        const size_t q_row_base_off = ((static_cast<size_t>(row) * static_cast<size_t>(n_head)) +
                                       static_cast<size_t>(q_head_base)) *
                                      static_cast<size_t>(kSplitDHeadDim);

#pragma unroll
        for (int r = row_base; r < kDecodeBr; r += kQRowStep) {
            const bool valid = (r < gqa_group);
            const void* src =
                valid ? static_cast<const void*>(
                            q + q_row_base_off +
                            (static_cast<size_t>(r) * static_cast<size_t>(kSplitDHeadDim)) + d_off)
                      : static_cast<const void*>(q);
            cp_async_cg_16(qt + (r * kSplitDLd) + d_off, src, valid ? 16 : 0);
        }
        cp_async_commit();
        cp_async_wait_all();
        __syncthreads();

        if constexpr (kFoldQ) {
            split_d_fold_unrotated_knorm_into_q<kDecodeThreads, kDecodeBr>(qt, Layout::kn_rot(smem),
                                                                           k_norm_w, tid);
            __syncthreads();
        }

        uint32_t q_reg[kSplitDQChunks][4];
        split_d_load_q_regs(qt, 0, ds, lane, q_reg);
        __syncthreads();

        const float scale_log2 = attn_scale * kAttnLog2E;
        float2* const s_sx_rg = Layout::sx_rg(smem, 0);

        if constexpr (kFoldQ) {
            __nv_bfloat16* const v_cur = Layout::vt_stage(smem, 0);
            __nv_bfloat16* const k_cur = Layout::kt_stage(smem, 0);
            const __nv_bfloat16* const s_kn = Layout::kn_rot(smem);

            for (int tile = 0; tile < num_tiles; ++tile) {
                const int k_tile_start = k_start + (tile * kSplitDBc);
                const int k_tile_end = k_tile_start + kSplitDBc;

                split_d_load_v_tile_ldg256_ev1(v_cur, kv, seq_id, kv_head, k_tile_start, k_end,
                                               tid);
                __syncthreads();

                split_d_derive_krot_smem_norm<kDecodeWarps>(v_cur, k_cur, s_kn, rope_tab,
                                                            k_tile_start, k_end, ds, lane);
                __syncthreads();

                float s[8];
                split_d_qk_reduce<true, false>(s_sx_rg, k_cur, v_cur, q_reg, 0, ds, lane, s);

                if (k_tile_end <= k_end) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        s[i] *= scale_log2;
                    }
                } else {
                    const int k0 = k_tile_start + (2 * sub);
                    const int k1 = k0 + 1;
                    const int k2 = k0 + 8;
                    const int k3 = k0 + 9;
                    const bool v0 = (k0 < k_end);
                    const bool v1 = (k1 < k_end);
                    const bool v2 = (k2 < k_end);
                    const bool v3 = (k3 < k_end);

                    s[0] = v0 ? (s[0] * scale_log2) : kAttnNegInf;
                    s[1] = v1 ? (s[1] * scale_log2) : kAttnNegInf;
                    s[2] = v0 ? (s[2] * scale_log2) : kAttnNegInf;
                    s[3] = v1 ? (s[3] * scale_log2) : kAttnNegInf;
                    s[4] = v2 ? (s[4] * scale_log2) : kAttnNegInf;
                    s[5] = v3 ? (s[5] * scale_log2) : kAttnNegInf;
                    s[6] = v2 ? (s[6] * scale_log2) : kAttnNegInf;
                    s[7] = v3 ? (s[7] * scale_log2) : kAttnNegInf;
                }

                split_d_softmax_and_pv<false>(v_cur, ds, lane, s, m0, m1, l0, l1, o_acc);

                if ((tile + 1) < num_tiles) {
                    __syncthreads();
                }
            }
        } else {
            split_d_prefetch_kv_tile<kDecodeThreads, kEqV>(Layout::vt_stage(smem, 0),
                                                           Layout::kt_stage(smem, 0), kv, seq_id,
                                                           kv_head, k_start, k_end, tid);

            for (int tile = 0; tile < num_tiles; ++tile) {
                const int cur = tile & 1;
                const int nxt = cur ^ 1;
                const int k_tile_start = k_start + (tile * kSplitDBc);
                const int k_tile_end = k_tile_start + kSplitDBc;
                const bool has_next = (tile + 1) < num_tiles;

                if (has_next) {
                    split_d_prefetch_kv_tile<kDecodeThreads, kEqV>(
                        Layout::vt_stage(smem, nxt), Layout::kt_stage(smem, nxt), kv, seq_id,
                        kv_head, k_tile_start + kSplitDBc, k_end, tid);
                    cp_async_wait_group<1>();
                } else {
                    cp_async_wait_group<0>();
                }
                __syncthreads();

                __nv_bfloat16* const v_cur = Layout::vt_stage(smem, cur);
                __nv_bfloat16* const k_cur = Layout::kt_stage(smem, cur);

                if constexpr (kEqV) {
                    split_d_derive_k_from_v_smem<kDecodeRg>(v_cur, k_cur, k_norm_w, rope_tab,
                                                            k_tile_start, k_end, tid);
                    __syncthreads();
                }

                float s[8];
                split_d_qk_reduce<false, false>(s_sx_rg, k_cur, v_cur, q_reg, 0, ds, lane, s);

                if (k_tile_end <= k_end) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        s[i] *= scale_log2;
                    }
                } else {
                    const int k0 = k_tile_start + (2 * sub);
                    const int k1 = k0 + 1;
                    const int k2 = k0 + 8;
                    const int k3 = k0 + 9;
                    const bool v0 = (k0 < k_end);
                    const bool v1 = (k1 < k_end);
                    const bool v2 = (k2 < k_end);
                    const bool v3 = (k3 < k_end);

                    s[0] = v0 ? (s[0] * scale_log2) : kAttnNegInf;
                    s[1] = v1 ? (s[1] * scale_log2) : kAttnNegInf;
                    s[2] = v0 ? (s[2] * scale_log2) : kAttnNegInf;
                    s[3] = v1 ? (s[3] * scale_log2) : kAttnNegInf;
                    s[4] = v2 ? (s[4] * scale_log2) : kAttnNegInf;
                    s[5] = v3 ? (s[5] * scale_log2) : kAttnNegInf;
                    s[6] = v2 ? (s[6] * scale_log2) : kAttnNegInf;
                    s[7] = v3 ? (s[7] * scale_log2) : kAttnNegInf;
                }

                split_d_softmax_and_pv<false>(v_cur, ds, lane, s, m0, m1, l0, l1, o_acc);

                if (has_next) {
                    __syncthreads();
                }
            }
        }
    }

    warp::kernels::pdl_launch_dependents();

    const float inv_l0 = safe_inv_l(l0);
    const float inv_l1 = safe_inv_l(l1);
    const int d_base = (ds * kSplitDSliceDim) + (2 * sub);
    const int head0 = q_head_base + group;
    const int head1 = head0 + 8;

    if constexpr (kSplitKv) {
        if (group < gqa_group) {
            float* dst = partial_o + split_kv_o_offset(row, head0, split_idx, n_head, max_splits,
                                                       kSplitDHeadDim);
#pragma unroll
            for (int t = 0; t < kSplitDOTiles; ++t) {
                *reinterpret_cast<float2*>(dst + d_base + (t * 8)) =
                    make_float2(o_acc[t][0] * inv_l0, o_acc[t][1] * inv_l0);
            }
            if (ds == 0 && sub == 0) {
                partial_lse[split_kv_lse_index(row, head0, split_idx, n_head, max_splits)] =
                    safe_lse_from_log2(m0, l0);
            }
        }
        if ((group + 8) < gqa_group) {
            float* dst = partial_o + split_kv_o_offset(row, head1, split_idx, n_head, max_splits,
                                                       kSplitDHeadDim);
#pragma unroll
            for (int t = 0; t < kSplitDOTiles; ++t) {
                *reinterpret_cast<float2*>(dst + d_base + (t * 8)) =
                    make_float2(o_acc[t][2] * inv_l1, o_acc[t][3] * inv_l1);
            }
            if (ds == 0 && sub == 0) {
                partial_lse[split_kv_lse_index(row, head1, split_idx, n_head, max_splits)] =
                    safe_lse_from_log2(m1, l1);
            }
        }
    } else {
        const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(n_head);
        if (group < gqa_group) {
            __nv_bfloat16* dst = out + ((row_off + static_cast<size_t>(head0)) *
                                        static_cast<size_t>(kSplitDHeadDim));
#pragma unroll
            for (int t = 0; t < kSplitDOTiles; ++t) {
                *reinterpret_cast<uint32_t*>(dst + d_base + (t * 8)) =
                    pack_bf16x2_from_f32(o_acc[t][0] * inv_l0, o_acc[t][1] * inv_l0);
            }
        }
        if ((group + 8) < gqa_group) {
            __nv_bfloat16* dst = out + ((row_off + static_cast<size_t>(head1)) *
                                        static_cast<size_t>(kSplitDHeadDim));
#pragma unroll
            for (int t = 0; t < kSplitDOTiles; ++t) {
                *reinterpret_cast<uint32_t*>(dst + d_base + (t * 8)) =
                    pack_bf16x2_from_f32(o_acc[t][2] * inv_l1, o_acc[t][3] * inv_l1);
            }
        }
    }
}

template <bool kEqV, bool kFoldQ>
[[nodiscard]] warp_status_t dispatch_decode(const AttnDecodeParams& params, const KvDeviceView& kv,
                                            const AttnSplitKvPlan& plan,
                                            cudaStream_t stream) noexcept {
    constexpr int kVStages = kFoldQ ? 1 : 2;
    constexpr size_t kSmemBytes = SplitDSmemLayout<kDecodeRg, kEqV, kFoldQ, kVStages>::kTotalBytes;
    const int gqa_group = params.cfg.n_head / params.cfg.n_kv;
    const int max_splits = plan.num_splits;
    const dim3 grid(static_cast<uint32_t>(params.total_rows),
                    static_cast<uint32_t>(params.cfg.n_kv), static_cast<uint32_t>(max_splits));

    if (max_splits <= 1) {
        return warp::kernels::launch_pdl(
            split_d_hd512_decode_kernel<kEqV, kFoldQ, false>, grid, dim3(kDecodeThreads),
            kSmemBytes, stream, params.q, params.out, static_cast<float*>(nullptr),
            static_cast<float*>(nullptr), params.d_row_to_seq, params.d_positions, params.d_kv_lens,
            params.cfg.n_head, gqa_group, params.cfg.window_size, params.cfg.attn_scale,
            params.k_norm_w, params.rope_tab, kv, params.sm_count, params.min_kv_per_split,
            max_splits);
    }

    auto* scratch_u8 = static_cast<uint8_t*>(params.scratch);
    auto* partial_o = reinterpret_cast<float*>(scratch_u8 + plan.partial_o_offset);
    auto* partial_lse = reinterpret_cast<float*>(scratch_u8 + plan.partial_lse_offset);

    if (const warp_status_t st = warp::kernels::launch_pdl(
            split_d_hd512_decode_kernel<kEqV, kFoldQ, true>, grid, dim3(kDecodeThreads), kSmemBytes,
            stream, params.q, params.out, partial_o, partial_lse, params.d_row_to_seq,
            params.d_positions, params.d_kv_lens, params.cfg.n_head, gqa_group,
            params.cfg.window_size, params.cfg.attn_scale, params.k_norm_w, params.rope_tab, kv,
            params.sm_count, params.min_kv_per_split, max_splits);
        st != WARP_OK) {
        return st;
    }

    return launch_attn_split_kv_combine(
        partial_o, partial_lse, params.out, params.d_positions, params.d_kv_lens, params.total_rows,
        params.cfg.n_head, params.cfg.n_kv, params.cfg.head_dim, params.cfg.window_size,
        params.sm_count, params.min_kv_per_split, max_splits, stream);
}

template <bool kEqV, bool kFoldQ> [[nodiscard]] warp_status_t prepare_decode_pair() noexcept {
    constexpr int kVStages = kFoldQ ? 1 : 2;
    constexpr size_t kSmem = SplitDSmemLayout<kDecodeRg, kEqV, kFoldQ, kVStages>::kTotalBytes;
    if (const warp_status_t st = warp::kernels::prepare_dynamic_smem(
            split_d_hd512_decode_kernel<kEqV, kFoldQ, false>, kSmem);
        st != WARP_OK) {
        return st;
    }
    return warp::kernels::prepare_dynamic_smem(split_d_hd512_decode_kernel<kEqV, kFoldQ, true>,
                                               kSmem);
}

} // namespace

warp_status_t prepare_split_d_hd512_decode_kernels(const AttnLayerConfig& cfg) noexcept {
    if (cfg.head_dim != kSplitDHeadDim) {
        return WARP_ERR_INVALID_ARG;
    }
    if (cfg.k_eq_v) {
        if (const warp_status_t st = prepare_decode_pair<true, true>(); st != WARP_OK) {
            return st;
        }
        return prepare_decode_pair<true, false>();
    }
    return prepare_decode_pair<false, false>();
}

warp_status_t launch_split_d_hd512_decode(const AttnDecodeParams& params,
                                          const KvBlockGeometry& geom, const AttnSplitKvPlan& plan,
                                          cudaStream_t stream) noexcept {
    if (params.cfg.head_dim != kSplitDHeadDim || params.cfg.n_head <= 0 || params.cfg.n_kv <= 0 ||
        params.cfg.n_kv > kSplitDMaxGridY || params.total_rows <= 0 ||
        params.total_rows > kSplitDMaxGridY || plan.num_splits <= 0) {
        return WARP_ERR_INVALID_ARG;
    }

    const KvDeviceView kv = make_kv_device_view(params.kv_table, params.cfg, geom);
    if (params.cfg.k_eq_v) {
        if (params.rope_tab.rotary_pairs <= kSplitDKrotMaxPairs) {
            return dispatch_decode<true, true>(params, kv, plan, stream);
        }
        return dispatch_decode<true, false>(params, kv, plan, stream);
    }
    return dispatch_decode<false, false>(params, kv, plan, stream);
}

} // namespace warp::attn
