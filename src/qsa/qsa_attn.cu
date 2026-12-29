#include "qsa_internal.cuh"
#include "warp/kernels/pdl.cuh"
#include "warp/qsa/qsa.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace warp::qsa {
namespace {

inline constexpr int kHeadDim256 = 256;
inline constexpr int kReduceThreads = 128;
inline constexpr int kReduceWarps = kReduceThreads / detail::kWarpSize; // 4 warps

__device__ __forceinline__ void unpack_int8_u2_f32(uint2 raw, float scale, float out[8]) noexcept {
    out[0] = static_cast<float>(static_cast<int8_t>(raw.x & 0xFFU)) * scale;
    out[1] = static_cast<float>(static_cast<int8_t>((raw.x >> 8U) & 0xFFU)) * scale;
    out[2] = static_cast<float>(static_cast<int8_t>((raw.x >> 16U) & 0xFFU)) * scale;
    out[3] = static_cast<float>(static_cast<int8_t>((raw.x >> 24U) & 0xFFU)) * scale;
    out[4] = static_cast<float>(static_cast<int8_t>(raw.y & 0xFFU)) * scale;
    out[5] = static_cast<float>(static_cast<int8_t>((raw.y >> 8U) & 0xFFU)) * scale;
    out[6] = static_cast<float>(static_cast<int8_t>((raw.y >> 16U) & 0xFFU)) * scale;
    out[7] = static_cast<float>(static_cast<int8_t>((raw.y >> 24U) & 0xFFU)) * scale;
}

template <bool kSplitKv>
__global__ void __launch_bounds__(detail::kAttnThreads)
    qsa_sparse_attn_int8_kernel(const __nv_bfloat16* q, const __nv_bfloat16* gate,
                                int64_t gate_row_stride, bool gate_interleaved_q_proj,
                                const int32_t* selected_indices, const int32_t* selected_counts,
                                __nv_bfloat16* out, float* partial_o, float* partial_lse,
                                const int32_t* d_row_to_seq, uint32_t num_q_heads,
                                uint32_t num_kv_heads, uint32_t g_blocks, uint32_t max_selected,
                                float attn_scale, uint32_t sm_count, uint32_t min_kv_per_split,
                                uint32_t max_splits, QsaKvTableDeviceView kv_table,
                                QsaKvBlockGeometry geom) {
    warp::kernels::pdl_wait();

    __shared__ float s_o[detail::kAttnWorkers][kHeadDim256];
    __shared__ float s_m[detail::kAttnWorkers];
    __shared__ float s_l[detail::kAttnWorkers];

    const uint32_t row = static_cast<uint32_t>(blockIdx.x);
    const uint32_t kv_g_idx = static_cast<uint32_t>(blockIdx.y);
    const uint32_t split_idx = static_cast<uint32_t>(blockIdx.z);

    const uint32_t group_size = num_q_heads / num_kv_heads;
    const uint32_t kv_head = kv_g_idx / g_blocks;
    const uint32_t g_block = kv_g_idx - (kv_head * g_blocks);
    const uint32_t g_start = g_block * static_cast<uint32_t>(detail::kAttnGChunk);
    const uint32_t rem_g = group_size - g_start;
    const int g_valid = static_cast<int>(
        (rem_g < static_cast<uint32_t>(detail::kAttnGChunk)) ? rem_g : detail::kAttnGChunk);
    const uint32_t base_head = (kv_head * group_size) + g_start;

    const int tid = static_cast<int>(threadIdx.x);
    const int worker = tid >> 5;
    const int lane = tid & 31;
    const int d_off = lane * 8;

    const int seq_idx = (d_row_to_seq != nullptr) ? d_row_to_seq[row] : 0;
    const int32_t raw_count = selected_counts[row];
    const uint32_t count = (raw_count > 0) ? static_cast<uint32_t>(raw_count) : 0U;

    uint32_t split_start = 0U;
    uint32_t split_end = count;
    if constexpr (kSplitKv) {
        uint32_t row_splits =
            detail::choose_qsa_split_kv_device(count, num_kv_heads, sm_count, min_kv_per_split);
        if (row_splits > max_splits) {
            row_splits = max_splits;
        }
        if (split_idx >= row_splits) {
            warp::kernels::pdl_launch_dependents();
            return;
        }
        detail::split_kv_bounds(count, split_idx, row_splits, split_start, split_end);
    }

    if (split_start >= split_end) {
        warp::kernels::pdl_launch_dependents();
        if (worker == 0) {
            for (int g = 0; g < g_valid; ++g) {
                const uint32_t head = base_head + static_cast<uint32_t>(g);
                if constexpr (kSplitKv) {
                    const size_t lse_idx =
                        (((static_cast<size_t>(row) * num_q_heads) + head) * max_splits) +
                        split_idx;
                    if (lane == 0) {
                        partial_lse[lse_idx] = -INFINITY;
                    }
                    float* const dst =
                        partial_o + (lse_idx * static_cast<size_t>(kHeadDim256)) + d_off;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        dst[i] = 0.0F;
                    }
                } else {
                    float zeros[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
                    const size_t out_off =
                        (((static_cast<size_t>(row) * num_q_heads) + head) * kHeadDim256) + d_off;
                    detail::store_f32x8_bf16(out + out_off, zeros);
                }
            }
        }
        return;
    }

    float qv[detail::kAttnGChunk][8];
    float o[detail::kAttnGChunk][8];
    float m[detail::kAttnGChunk];
    float l[detail::kAttnGChunk];
#pragma unroll
    for (int g = 0; g < detail::kAttnGChunk; ++g) {
        m[g] = -INFINITY;
        l[g] = 0.0F;
        if (g < g_valid) {
            const size_t q_off =
                (((static_cast<size_t>(row) * num_q_heads) + (base_head + g)) * kHeadDim256) +
                d_off;
            detail::load_bf16x8_f32(q + q_off, qv[g]);
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                qv[g][i] = 0.0F;
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            o[g][i] = 0.0F;
        }
    }

    const int32_t* const row_sel =
        selected_indices + (static_cast<size_t>(row) * static_cast<size_t>(max_selected));
    const float scale_log2 = attn_scale * detail::kLog2E;
    const uint32_t kv_code_off_head =
        (kv_head * static_cast<uint32_t>(kHeadDim256)) + static_cast<uint32_t>(d_off);
    const uint32_t kv_scale_idx = (kv_head * 8U) + static_cast<uint32_t>(lane >> 2);

    for (uint32_t idx = split_start + static_cast<uint32_t>(worker); idx < split_end;
         idx += static_cast<uint32_t>(detail::kAttnWorkers)) {
        const int32_t tok_pos = row_sel[idx];
        if (tok_pos < 0) {
            continue;
        }
        const uint32_t u_pos = static_cast<uint32_t>(tok_pos);
        const uint32_t logical_blk = u_pos / geom.tokens_per_kv_block;
        const uint32_t tok_in_blk = u_pos - (logical_blk * geom.tokens_per_kv_block);
        const uint8_t* const blk =
            detail::kv_sub_block_const_ptr(kv_table, geom.sub_block_bytes, seq_idx, logical_blk);

        const uint2 k_raw = *reinterpret_cast<const uint2*>(
            blk + geom.k_codes_offset + (tok_in_blk * geom.k_code_bytes_per_token) +
            kv_code_off_head);
        const float k_scale = __half2float(reinterpret_cast<const __half*>(
            blk + geom.k_scales_offset +
            (tok_in_blk * geom.k_scale_bytes_per_token))[kv_scale_idx]);
        float k_f[8];
        unpack_int8_u2_f32(k_raw, k_scale, k_f);

        float p_val[detail::kAttnGChunk];
#pragma unroll
        for (int g = 0; g < detail::kAttnGChunk; ++g) {
            if (g < g_valid) {
                const float dot = detail::warp_sum(detail::dot8_f32(qv[g], k_f));
                const float score = dot * scale_log2;
                const float m_new = fmaxf(m[g], score);
                const float alpha = (m[g] == -INFINITY) ? 0.0F : exp2f(m[g] - m_new);
                const float p = exp2f(score - m_new);
                l[g] = fmaf(l[g], alpha, p);
                m[g] = m_new;
                p_val[g] = p;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    o[g][i] *= alpha;
                }
            } else {
                p_val[g] = 0.0F;
            }
        }

        const uint2 v_raw = *reinterpret_cast<const uint2*>(
            blk + geom.v_codes_offset + (tok_in_blk * geom.k_code_bytes_per_token) +
            kv_code_off_head);
        const float v_scale = __half2float(reinterpret_cast<const __half*>(
            blk + geom.v_scales_offset +
            (tok_in_blk * geom.k_scale_bytes_per_token))[kv_scale_idx]);
        float v_f[8];
        unpack_int8_u2_f32(v_raw, v_scale, v_f);

#pragma unroll
        for (int g = 0; g < detail::kAttnGChunk; ++g) {
            if (g < g_valid) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    o[g][i] = fmaf(p_val[g], v_f[i], o[g][i]);
                }
            }
        }
    }

    for (int g = 0; g < g_valid; ++g) {
        if (lane == 0) {
            s_m[worker] = m[g];
            s_l[worker] = l[g];
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_o[worker][d_off + i] = o[g][i];
        }
        __syncthreads();

        if (worker == 0) {
            float m_tot = -INFINITY;
#pragma unroll
            for (int w = 0; w < detail::kAttnWorkers; ++w) {
                m_tot = fmaxf(m_tot, s_m[w]);
            }

            float acc[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
            float l_tot = 0.0F;
            if (m_tot > -INFINITY) {
#pragma unroll
                for (int w = 0; w < detail::kAttnWorkers; ++w) {
                    const float lw = s_l[w];
                    if (lw > 0.0F) {
                        const float sw = exp2f(s_m[w] - m_tot);
                        l_tot = fmaf(lw, sw, l_tot);
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            acc[i] = fmaf(s_o[w][d_off + i], sw, acc[i]);
                        }
                    }
                }
            }

            const float inv_l = (l_tot > 0.0F) ? __fdiv_rn(1.0F, l_tot) : 0.0F;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[i] *= inv_l;
            }

            const uint32_t head = base_head + static_cast<uint32_t>(g);
            if constexpr (kSplitKv) {
                if (g == g_valid - 1) {
                    warp::kernels::pdl_launch_dependents();
                }
                const size_t lse_idx =
                    (((static_cast<size_t>(row) * num_q_heads) + head) * max_splits) + split_idx;
                if (lane == 0) {
                    partial_lse[lse_idx] = (l_tot > 0.0F) ? (m_tot + log2f(l_tot)) : -INFINITY;
                }
                float* const dst = partial_o + (lse_idx * static_cast<size_t>(kHeadDim256)) + d_off;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dst[i] = acc[i];
                }
            } else {
                const size_t gate_head_off =
                    gate_interleaved_q_proj
                        ? ((static_cast<size_t>(head) * 2U * kHeadDim256) + kHeadDim256)
                        : (static_cast<size_t>(head) * kHeadDim256);
                const __nv_bfloat16* const g_ptr =
                    gate + (static_cast<size_t>(row) * static_cast<size_t>(gate_row_stride)) +
                    gate_head_off + d_off;
                float gv[8];
                detail::load_bf16x8_f32(g_ptr, gv);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[i] *= detail::sigmoid_f32(gv[i]);
                }
                if (g == g_valid - 1) {
                    warp::kernels::pdl_launch_dependents();
                }
                const size_t out_off =
                    (((static_cast<size_t>(row) * num_q_heads) + head) * kHeadDim256) + d_off;
                detail::store_f32x8_bf16(out + out_off, acc);
            }
        }
        __syncthreads();
    }
}

// Fixed ascending-order FP32 split-KV combine (zero float atomicAdd) + O(1) inverse warp-shuffle
// FWHT256 (for NVFP4) + fused o * sigmoid(gate) epilogue.
template <bool kIsNvfp4>
__global__ void __launch_bounds__(kReduceThreads)
    qsa_attn_split_kv_reduce_kernel(const float* partial_o, const float* partial_lse,
                                    const __nv_bfloat16* gate, int64_t gate_row_stride,
                                    bool gate_interleaved_q_proj, const int32_t* selected_counts,
                                    __nv_bfloat16* out, uint32_t total_rows, uint32_t num_q_heads,
                                    uint32_t num_kv_heads, uint32_t sm_count,
                                    uint32_t min_kv_per_split, uint32_t max_splits) {
    warp::kernels::pdl_wait();

    const uint32_t warp = threadIdx.x >> 5U;
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const size_t flat = (static_cast<size_t>(blockIdx.x) * kReduceWarps) + warp;
    const size_t total_heads = static_cast<size_t>(total_rows) * num_q_heads;
    if (flat >= total_heads) {
        warp::kernels::pdl_launch_dependents();
        return;
    }

    const uint32_t row = static_cast<uint32_t>(flat / num_q_heads);
    const uint32_t head = static_cast<uint32_t>(flat - (static_cast<size_t>(row) * num_q_heads));
    const int d_off = lane * 8;

    const int32_t raw_count = selected_counts[row];
    const uint32_t count = (raw_count > 0) ? static_cast<uint32_t>(raw_count) : 0U;
    uint32_t row_splits =
        detail::choose_qsa_split_kv_device(count, num_kv_heads, sm_count, min_kv_per_split);
    if (row_splits > max_splits) {
        row_splits = max_splits;
    }

    const size_t base_lse = flat * max_splits;
    float acc[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};

    if (row_splits == 1U) {
        const float* const src = partial_o + (base_lse * static_cast<size_t>(kHeadDim256)) + d_off;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = src[i];
        }
    } else {
        float m_global = -INFINITY;
        for (uint32_t s = 0U; s < row_splits; ++s) {
            m_global = fmaxf(m_global, partial_lse[base_lse + s]);
        }

        float l_sum = 0.0F;
        if (m_global > -INFINITY) {
            for (uint32_t s = 0U; s < row_splits; ++s) {
                const float lse_s = partial_lse[base_lse + s];
                if (lse_s > -INFINITY) {
                    const float ws = exp2f(lse_s - m_global);
                    l_sum += ws;
                    const float* const src =
                        partial_o + ((base_lse + s) * static_cast<size_t>(kHeadDim256)) + d_off;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[i] = fmaf(src[i], ws, acc[i]);
                    }
                }
            }
        }
        const float inv_l = (l_sum > 0.0F) ? __fdiv_rn(1.0F, l_sum) : 0.0F;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] *= inv_l;
        }
    }

    if constexpr (kIsNvfp4) {
        detail::fwht256_warp_shuffle(acc, lane);
    }

    const size_t gate_head_off =
        gate_interleaved_q_proj ? ((static_cast<size_t>(head) * 2U * kHeadDim256) + kHeadDim256)
                                : (static_cast<size_t>(head) * kHeadDim256);
    const __nv_bfloat16* const g_ptr =
        gate + (static_cast<size_t>(row) * static_cast<size_t>(gate_row_stride)) + gate_head_off +
        d_off;
    float gv[8];
    detail::load_bf16x8_f32(g_ptr, gv);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] *= detail::sigmoid_f32(gv[i]);
    }

    warp::kernels::pdl_launch_dependents();
    detail::store_f32x8_bf16(out + (flat * kHeadDim256) + d_off, acc);
}

template <bool kIsNvfp4>
[[nodiscard]] warp_status_t launch_split_reduce(const QsaAttnParams& params,
                                                const QsaScratchPlan& plan, int64_t eff_gate_stride,
                                                const float* partial_o, const float* partial_lse,
                                                cudaStream_t stream) noexcept {
    const uint32_t rows = static_cast<uint32_t>(params.total_rows);
    const size_t total_heads = static_cast<size_t>(rows) * params.cfg.num_q_heads;
    const size_t blocks = (total_heads + kReduceWarps - 1U) / kReduceWarps;
    return warp::kernels::launch_pdl(
        qsa_attn_split_kv_reduce_kernel<kIsNvfp4>, dim3(static_cast<uint32_t>(blocks)),
        dim3(kReduceThreads), 0U, stream, partial_o, partial_lse, params.gate, eff_gate_stride,
        params.gate_interleaved_q_proj, params.selected_counts, params.out, rows,
        params.cfg.num_q_heads, params.cfg.num_kv_heads, static_cast<uint32_t>(params.sm_count),
        params.min_kv_per_split, plan.num_splits);
}

} // namespace

warp_status_t qsa_prepare(const QsaConfig& cfg) noexcept {
    if (validate_qsa_config(cfg) != WARP_OK) {
        return WARP_ERR_INVALID_ARG;
    }
    if (cfg.head_dim != static_cast<uint32_t>(kHeadDim256)) {
        return WARP_ERR_INVALID_ARG;
    }
    const uint32_t k_groups = cfg.indexer_budget / cfg.indexer_compress_ratio;
    if (detail::next_pow2_u32(k_groups) > 2048U) {
        return WARP_ERR_INVALID_ARG;
    }
    // All QSA kernels stay strictly <= 32 KiB SMEM (well under 48 KiB default limit).
    return WARP_OK;
}

warp_status_t qsa_sparse_attn(const QsaAttnParams& params, cudaStream_t stream) noexcept {
    QsaKvBlockGeometry geom{};
    if (compute_qsa_kv_block_geometry(params.cfg, geom) != WARP_OK) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.cfg.head_dim != static_cast<uint32_t>(kHeadDim256)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.q == nullptr || params.gate == nullptr || params.selected_indices == nullptr ||
        params.selected_counts == nullptr || params.out == nullptr || params.total_rows <= 0 ||
        params.max_kv_len <= 0 || params.sm_count <= 0 || params.min_kv_per_split == 0U ||
        !detail::is_valid_kv_table(params.kv_table)) {
        return WARP_ERR_INVALID_ARG;
    }

    const int64_t min_gate_stride = (params.gate_interleaved_q_proj ? 2LL : 1LL) *
                                    static_cast<int64_t>(params.cfg.num_q_heads) *
                                    static_cast<int64_t>(kHeadDim256);
    if (params.gate_row_stride < 0LL ||
        (params.gate_row_stride > 0LL && params.gate_row_stride < min_gate_stride)) {
        return WARP_ERR_INVALID_ARG;
    }
    const int64_t eff_gate_stride =
        (params.gate_row_stride == 0LL) ? min_gate_stride : params.gate_row_stride;

    QsaScratchPlan plan{};
    if (plan_qsa_scratch(params.cfg, static_cast<uint32_t>(params.total_rows),
                         static_cast<uint32_t>(params.max_kv_len),
                         static_cast<uint32_t>(params.sm_count), plan, kQsaDefaultIndexerQTile,
                         params.min_kv_per_split) != WARP_OK) {
        return WARP_ERR_INVALID_ARG;
    }

    float* partial_o = nullptr;
    float* partial_lse = nullptr;
    const bool use_split_kv = (plan.num_splits > 1U);
    if (use_split_kv) {
        const size_t min_phase2_scratch =
            plan.stage_union_offset + plan.partial_o_bytes + plan.partial_lse_bytes;
        if (params.scratch == nullptr || params.scratch_bytes < min_phase2_scratch ||
            !detail::is_aligned(params.scratch, kQsaScratchAlignBytes)) {
            return WARP_ERR_INVALID_ARG;
        }
        auto* const base = static_cast<uint8_t*>(params.scratch);
        partial_o = reinterpret_cast<float*>(base + plan.partial_o_offset);
        partial_lse = reinterpret_cast<float*>(base + plan.partial_lse_offset);
    }

    if (params.cfg.kv_codec == QsaKvCodec::Int8) {
        const uint32_t group_size = params.cfg.num_q_heads / params.cfg.num_kv_heads;
        const uint32_t g_blocks =
            (group_size + static_cast<uint32_t>(detail::kAttnGChunk) - 1U) / detail::kAttnGChunk;
        const dim3 attn_grid(static_cast<uint32_t>(params.total_rows),
                             params.cfg.num_kv_heads * g_blocks,
                             use_split_kv ? plan.num_splits : 1U);
        if (use_split_kv) {
            const warp_status_t st = warp::kernels::launch_pdl(
                qsa_sparse_attn_int8_kernel<true>, attn_grid, dim3(detail::kAttnThreads), 0U,
                stream, params.q, params.gate, eff_gate_stride, params.gate_interleaved_q_proj,
                params.selected_indices, params.selected_counts, params.out, partial_o, partial_lse,
                params.d_row_to_seq, params.cfg.num_q_heads, params.cfg.num_kv_heads, g_blocks,
                plan.max_selected_tokens, params.cfg.attn_scale,
                static_cast<uint32_t>(params.sm_count), params.min_kv_per_split, plan.num_splits,
                params.kv_table, geom);
            if (st != WARP_OK) {
                return st;
            }
            return launch_split_reduce<false>(params, plan, eff_gate_stride, partial_o, partial_lse,
                                              stream);
        }
        return warp::kernels::launch_pdl(
            qsa_sparse_attn_int8_kernel<false>, attn_grid, dim3(detail::kAttnThreads), 0U, stream,
            params.q, params.gate, eff_gate_stride, params.gate_interleaved_q_proj,
            params.selected_indices, params.selected_counts, params.out, nullptr, nullptr,
            params.d_row_to_seq, params.cfg.num_q_heads, params.cfg.num_kv_heads, g_blocks,
            plan.max_selected_tokens, params.cfg.attn_scale, static_cast<uint32_t>(params.sm_count),
            params.min_kv_per_split, 1U, params.kv_table, geom);
    }

    // NVFP4+FWHT256 path: locked to sm_120a hardware unpack (libwarp_qsa_sm120a.a).
    const warp_status_t st = detail::qsa_launch_sparse_attn_sm120a(
        params, geom, plan, eff_gate_stride, partial_o, partial_lse, stream);
    if (st != WARP_OK) {
        return st;
    }

    if (use_split_kv) {
        return launch_split_reduce<true>(params, plan, eff_gate_stride, partial_o, partial_lse,
                                         stream);
    }
    return WARP_OK;
}

} // namespace warp::qsa
