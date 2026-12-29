#include "qsa_internal.cuh"
#include "warp/kernels/pdl.cuh"
#include "warp/qsa/qsa.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace warp::qsa {
namespace {

inline constexpr int kUpdateThreads = 128;
inline constexpr int kScoreThreads = 256;
inline constexpr int kScoreWarps = kScoreThreads / detail::kWarpSize; // 8 warps
inline constexpr int kRollbackThreads = 128;
inline constexpr uint32_t kMaxScoreGroupBlocks = 256U;
inline constexpr uint32_t kMaxUpdateGroupCtas = 32U;

__device__ __forceinline__ void store_tail_entry(float* dst_entry, const __nv_bfloat16* k_row,
                                                 const float* cos_row, const float* sin_row,
                                                 uint32_t idx_hd, uint32_t half_rot, uint32_t tid,
                                                 uint32_t stride) noexcept {
    for (uint32_t d = tid; d < idx_hd; d += stride) {
        dst_entry[d] = __bfloat162float(k_row[d]);
    }
    for (uint32_t j = tid; j < half_rot; j += stride) {
        dst_entry[idx_hd + j] = cos_row[j];
        dst_entry[idx_hd + half_rot + j] = sin_row[j];
    }
}

__device__ __forceinline__ void copy_tail_entry(float* dst_entry, const float* src_entry,
                                                uint32_t entry_floats, uint32_t tid,
                                                uint32_t stride) noexcept {
    for (uint32_t i = tid; i < entry_floats; i += stride) {
        dst_entry[i] = src_entry[i];
    }
}

__global__ void __launch_bounds__(kUpdateThreads) qsa_indexer_update_tail_and_k_kernel(
    const __nv_bfloat16* k_in, int64_t k_row_stride, const __nv_bfloat16* k_norm_w,
    const float* cos, const float* sin, const int32_t* d_cu_seqlens, const int32_t* d_row_to_seq,
    const int32_t* d_positions, const int32_t* d_slot_ids, void* d_tail_states,
    QsaTailStateLayout tail_layout, int total_rows, uint32_t idx_hd, uint32_t rotary_dim,
    uint32_t compress_ratio, float rms_norm_eps, uint32_t max_spec_steps, bool speculative_verify,
    QsaKvTableDeviceView kv_table, QsaKvBlockGeometry geom) {
    warp::kernels::pdl_wait();

    extern __shared__ float s_k[]; // [idx_hd] FP32

    const uint32_t seq_idx = static_cast<uint32_t>(blockIdx.x);
    const uint32_t group_cta = static_cast<uint32_t>(blockIdx.y);
    const uint32_t group_cta_stride = static_cast<uint32_t>(gridDim.y);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);

    const int row_start = (d_cu_seqlens != nullptr) ? d_cu_seqlens[seq_idx] : 0;
    const int row_end = (d_cu_seqlens != nullptr) ? d_cu_seqlens[seq_idx + 1U] : total_rows;
    const int seq_len = row_end - row_start;
    if (seq_len <= 0) {
        warp::kernels::pdl_launch_dependents();
        return;
    }

    const int kv_seq_idx =
        (d_row_to_seq != nullptr) ? d_row_to_seq[row_start] : static_cast<int>(seq_idx);

    const uint32_t first_pos = static_cast<uint32_t>(d_positions[row_start]);
    const uint32_t base_group = first_pos / compress_ratio;
    const uint32_t init_tail = first_pos - (base_group * compress_ratio);
    const uint32_t total_window = init_tail + static_cast<uint32_t>(seq_len);
    const uint32_t num_new_groups = total_window / compress_ratio;
    const uint32_t consumed = num_new_groups * compress_ratio;
    const uint32_t final_tail = total_window - consumed;
    const uint32_t half_rot = rotary_dim / 2U;

    const int slot = (d_slot_ids != nullptr) ? d_slot_ids[seq_idx] : static_cast<int>(seq_idx);
    auto* const slot_bytes = static_cast<uint8_t*>(d_tail_states) +
                             (static_cast<size_t>(slot) * tail_layout.bytes_per_slot_layer);
    auto* const hdr = reinterpret_cast<uint32_t*>(slot_bytes + tail_layout.header_offset);
    auto* const live_tail = reinterpret_cast<float*>(slot_bytes + tail_layout.live_tail_offset);
    auto* const staging =
        reinterpret_cast<float*>(slot_bytes + tail_layout.rollback_staging_offset);

    const float inv_r = 1.0F / static_cast<float>(compress_ratio);
    const float inv_hd = 1.0F / static_cast<float>(idx_hd);

    // Process newly completed groups. CTA (seq, 0) handles local_g == 0 (the ONLY group that may
    // read live_tail) BEFORE mutating live_tail or staging; CTAs b >= 1 read strictly from k_in.
    for (uint32_t local_g = group_cta; local_g < num_new_groups; local_g += group_cta_stride) {
        const uint32_t w_start = local_g * compress_ratio;

        float ss = 0.0F;
        for (uint32_t d = tid; d < idx_hd; d += kUpdateThreads) {
            float sum_k = 0.0F;
            for (uint32_t t = 0U; t < compress_ratio; ++t) {
                const uint32_t w_idx = w_start + t;
                if (w_idx < init_tail) {
                    sum_k +=
                        live_tail[(static_cast<size_t>(w_idx) * tail_layout.token_entry_floats) +
                                  d];
                } else {
                    const size_t r = static_cast<size_t>(row_start) + (w_idx - init_tail);
                    sum_k += __bfloat162float(k_in[(r * static_cast<size_t>(k_row_stride)) + d]);
                }
            }
            // FP32 mean -> cast to BF16 -> (1 + w) k_layernorm.
            const float mean_bf16 = __bfloat162float(__float2bfloat16_rn(sum_k * inv_r));
            s_k[d] = mean_bf16;
            ss = fmaf(mean_bf16, mean_bf16, ss);
        }

        const float total_ss = detail::block_sum<kUpdateThreads>(ss);
        const float inv_rms = 1.0F / sqrtf((total_ss * inv_hd) + rms_norm_eps);

        for (uint32_t d = tid; d < idx_hd; d += kUpdateThreads) {
            const float w_val = 1.0F + __bfloat162float(k_norm_w[d]);
            s_k[d] = s_k[d] * inv_rms * w_val;
        }
        __syncthreads();

        // Group-start (cos, sin) for NeoX partial M-RoPE.
        const float* grp_cos = nullptr;
        const float* grp_sin = nullptr;
        if (w_start < init_tail) {
            const float* const tail_entry =
                live_tail + (static_cast<size_t>(w_start) * tail_layout.token_entry_floats);
            grp_cos = tail_entry + idx_hd;
            grp_sin = tail_entry + idx_hd + half_rot;
        } else {
            const size_t r_start = static_cast<size_t>(row_start) + (w_start - init_tail);
            grp_cos = cos + (r_start * half_rot);
            grp_sin = sin + (r_start * half_rot);
        }

        const uint32_t global_g = base_group + local_g;
        const uint32_t logical_blk = global_g / geom.groups_per_kv_block;
        const uint32_t grp_in_blk = global_g - (logical_blk * geom.groups_per_kv_block);
        uint8_t* const blk_ptr =
            detail::kv_sub_block_ptr(kv_table, geom.sub_block_bytes, kv_seq_idx, logical_blk);

        // Apply partial M-RoPE into registers & write BF16 compressed Indexer K to unified VA_KV.
        auto* const dst = reinterpret_cast<__nv_bfloat16*>(
            blk_ptr + geom.indexer_k_offset +
            (static_cast<size_t>(grp_in_blk) * geom.indexer_k_bytes_per_group));
        for (uint32_t d = tid; d < idx_hd; d += kUpdateThreads) {
            float val = s_k[d];
            if (d < half_rot) {
                val = fmaf(s_k[d], grp_cos[d], -(s_k[d + half_rot] * grp_sin[d]));
            } else if (d < rotary_dim) {
                const uint32_t j = d - half_rot;
                val = fmaf(s_k[d], grp_cos[j], s_k[j] * grp_sin[j]);
            }
            dst[d] = __float2bfloat16_rn(val);
        }
        __syncthreads();
    }

    // Tail and rollback staging update (strictly on group_cta == 0 after local_g == 0 completed).
    if (group_cta == 0U) {
        if (speculative_verify) {
            const uint32_t nt = (static_cast<uint32_t>(seq_len) <= max_spec_steps)
                                    ? static_cast<uint32_t>(seq_len)
                                    : max_spec_steps;
            // Non-mutating snapshot: copy live_tail[0..init_tail) + incoming [0..nt) into staging.
            for (uint32_t t = 0U; t < init_tail; ++t) {
                copy_tail_entry(staging + (static_cast<size_t>(t) * tail_layout.token_entry_floats),
                                live_tail +
                                    (static_cast<size_t>(t) * tail_layout.token_entry_floats),
                                tail_layout.token_entry_floats, tid, kUpdateThreads);
            }
            for (uint32_t t = 0U; t < nt; ++t) {
                const size_t r = static_cast<size_t>(row_start) + t;
                store_tail_entry(
                    staging + (static_cast<size_t>(init_tail + t) * tail_layout.token_entry_floats),
                    k_in + (r * static_cast<size_t>(k_row_stride)), cos + (r * half_rot),
                    sin + (r * half_rot), idx_hd, half_rot, tid, kUpdateThreads);
            }
            __syncthreads();
            warp::kernels::pdl_launch_dependents();
            if (tid == 0U) {
                hdr[1] = first_pos;
                hdr[2] = init_tail;
                hdr[3] = nt;
            }
        } else {
            if (num_new_groups == 0U) {
                // Append incoming tokens directly after existing live_tail[0..init_tail).
                for (uint32_t t = 0U; t < static_cast<uint32_t>(seq_len); ++t) {
                    const size_t r = static_cast<size_t>(row_start) + t;
                    store_tail_entry(live_tail + (static_cast<size_t>(init_tail + t) *
                                                  tail_layout.token_entry_floats),
                                     k_in + (r * static_cast<size_t>(k_row_stride)),
                                     cos + (r * half_rot), sin + (r * half_rot), idx_hd, half_rot,
                                     tid, kUpdateThreads);
                }
            } else {
                // consumed >= compress_ratio > init_tail, so all final_tail tokens come from k_in.
                for (uint32_t t = 0U; t < final_tail; ++t) {
                    const size_t r = static_cast<size_t>(row_start) + ((consumed + t) - init_tail);
                    store_tail_entry(
                        live_tail + (static_cast<size_t>(t) * tail_layout.token_entry_floats),
                        k_in + (r * static_cast<size_t>(k_row_stride)), cos + (r * half_rot),
                        sin + (r * half_rot), idx_hd, half_rot, tid, kUpdateThreads);
                }
            }
            __syncthreads();
            warp::kernels::pdl_launch_dependents();
            if (tid == 0U) {
                hdr[0] = final_tail;
                hdr[1] = first_pos + static_cast<uint32_t>(seq_len);
                hdr[2] = 0U;
                hdr[3] = 0U;
            }
        }
    } else {
        warp::kernels::pdl_launch_dependents();
    }
}

__global__ void __launch_bounds__(kScoreThreads)
    qsa_indexer_score_kernel(const __nv_bfloat16* q_in, int64_t q_row_stride,
                             const __nv_bfloat16* q_norm_w, const float* cos, const float* sin,
                             const int32_t* d_row_to_seq, const int32_t* d_positions,
                             const int32_t* d_kv_lens, float* scores_out, int tile_row_offset,
                             uint32_t max_groups, uint32_t idx_q_heads, uint32_t idx_hd,
                             uint32_t rotary_dim, uint32_t compress_ratio, float rms_norm_eps,
                             QsaKvTableDeviceView kv_table, QsaKvBlockGeometry geom) {
    warp::kernels::pdl_wait();

    extern __shared__ float s_q[]; // [idx_q_heads, idx_hd] FP32

    const uint32_t local_r = static_cast<uint32_t>(blockIdx.x);
    const uint32_t row = static_cast<uint32_t>(tile_row_offset) + local_r;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t warp = tid >> 5U;
    const uint32_t lane = tid & 31U;

    const int seq_idx = (d_row_to_seq != nullptr) ? d_row_to_seq[row] : 0;
    const int32_t q_pos = d_positions[row];
    const int32_t raw_kv_len = (d_kv_lens != nullptr)
                                   ? ((d_kv_lens[row] < (q_pos + 1)) ? d_kv_lens[row] : (q_pos + 1))
                                   : (q_pos + 1);
    const uint32_t eff_kv_len = (raw_kv_len > 0) ? static_cast<uint32_t>(raw_kv_len) : 0U;
    uint32_t complete_groups = eff_kv_len / compress_ratio;
    if (complete_groups > max_groups) {
        complete_groups = max_groups;
    }

    const uint32_t half_rot = rotary_dim / 2U;
    const float inv_hd = 1.0F / static_cast<float>(idx_hd);

    // Prepare Q[row, 0..idx_q_heads-1, 0..idx_hd-1] into SMEM: (1 + w) q_layernorm + M-RoPE.
    const __nv_bfloat16* const q_row =
        q_in + (static_cast<size_t>(row) * static_cast<size_t>(q_row_stride));
    const float* const row_cos = cos + (static_cast<size_t>(row) * half_rot);
    const float* const row_sin = sin + (static_cast<size_t>(row) * half_rot);

    for (uint32_t h = warp; h < idx_q_heads; h += kScoreWarps) {
        const __nv_bfloat16* const q_head = q_row + (static_cast<size_t>(h) * idx_hd);
        float* const sq_head = s_q + (static_cast<size_t>(h) * idx_hd);
        float ss = 0.0F;
        for (uint32_t d = lane; d < idx_hd; d += detail::kWarpSize) {
            const float x = __bfloat162float(q_head[d]);
            sq_head[d] = x;
            ss = fmaf(x, x, ss);
        }
        const float total_ss = detail::warp_sum(ss);
        const float inv_rms = 1.0F / sqrtf((total_ss * inv_hd) + rms_norm_eps);
        for (uint32_t d = lane; d < idx_hd; d += detail::kWarpSize) {
            sq_head[d] = sq_head[d] * inv_rms * (1.0F + __bfloat162float(q_norm_w[d]));
        }
        __syncwarp();
        for (uint32_t j = lane; j < half_rot; j += detail::kWarpSize) {
            const float x0 = sq_head[j];
            const float x1 = sq_head[j + half_rot];
            const float c = row_cos[j];
            const float s = row_sin[j];
            sq_head[j] = fmaf(x0, c, -(x1 * s));
            sq_head[j + half_rot] = fmaf(x1, c, x0 * s);
        }
    }
    __syncthreads();

    float* const scores_row = scores_out + (static_cast<size_t>(local_r) * max_groups);
    const float inv_sqrt_hd = rsqrtf(static_cast<float>(idx_hd));

    const uint32_t g_start = (static_cast<uint32_t>(blockIdx.y) * kScoreWarps) + warp;
    const uint32_t g_stride = static_cast<uint32_t>(gridDim.y) * kScoreWarps;

    // Warp-per-group FP32 dot product + ReLU BEFORE summing across indexer heads.
    for (uint32_t g = g_start; g < max_groups; g += g_stride) {
        if (g >= complete_groups) {
            if (lane == 0U) {
                scores_row[g] = -INFINITY;
            }
            continue;
        }

        const uint32_t logical_blk = g / geom.groups_per_kv_block;
        const uint32_t grp_in_blk = g - (logical_blk * geom.groups_per_kv_block);
        const uint8_t* const blk =
            detail::kv_sub_block_const_ptr(kv_table, geom.sub_block_bytes, seq_idx, logical_blk);

        // Fast path for standard 4Q x 128D (each lane loads 4 BF16 elements -> 32 * 4 = 128).
        if (idx_q_heads == 4U && idx_hd == 128U) {
            const uint32_t d4 = lane * 4U;
            const auto* const k_ptr = reinterpret_cast<const __nv_bfloat16*>(
                blk + geom.indexer_k_offset +
                (static_cast<size_t>(grp_in_blk) * geom.indexer_k_bytes_per_group));
            const uint2 raw = *reinterpret_cast<const uint2*>(k_ptr + d4);
            const float2 p0 = detail::bf16x2_bits_to_f32x2(raw.x);
            const float2 p1 = detail::bf16x2_bits_to_f32x2(raw.y);
            const float kv0 = p0.x;
            const float kv1 = p0.y;
            const float kv2 = p1.x;
            const float kv3 = p1.y;

            const float4 q0 = *reinterpret_cast<const float4*>(s_q + d4);
            const float4 q1 = *reinterpret_cast<const float4*>(s_q + 128U + d4);
            const float4 q2 = *reinterpret_cast<const float4*>(s_q + 256U + d4);
            const float4 q3 = *reinterpret_cast<const float4*>(s_q + 384U + d4);

            const float d0 =
                detail::warp_sum(fmaf(q0.x, kv0, fmaf(q0.y, kv1, fmaf(q0.z, kv2, q0.w * kv3))));
            const float d1 =
                detail::warp_sum(fmaf(q1.x, kv0, fmaf(q1.y, kv1, fmaf(q1.z, kv2, q1.w * kv3))));
            const float d2 =
                detail::warp_sum(fmaf(q2.x, kv0, fmaf(q2.y, kv1, fmaf(q2.z, kv2, q2.w * kv3))));
            const float d3 =
                detail::warp_sum(fmaf(q3.x, kv0, fmaf(q3.y, kv1, fmaf(q3.z, kv2, q3.w * kv3))));

            if (lane == 0U) {
                const float relu_sum =
                    fmaxf(0.0F, d0) + fmaxf(0.0F, d1) + fmaxf(0.0F, d2) + fmaxf(0.0F, d3);
                scores_row[g] = relu_sum * inv_sqrt_hd;
            }
        } else {
            const auto* const k_ptr = reinterpret_cast<const __nv_bfloat16*>(
                blk + geom.indexer_k_offset +
                (static_cast<size_t>(grp_in_blk) * geom.indexer_k_bytes_per_group));
            float total_relu = 0.0F;
            for (uint32_t h = 0U; h < idx_q_heads; ++h) {
                const float* const sq_head = s_q + (static_cast<size_t>(h) * idx_hd);
                float dot = 0.0F;
                for (uint32_t d = lane; d < idx_hd; d += detail::kWarpSize) {
                    dot = fmaf(sq_head[d], __bfloat162float(k_ptr[d]), dot);
                }
                dot = detail::warp_sum(dot);
                total_relu += fmaxf(0.0F, dot);
            }
            if (lane == 0U) {
                scores_row[g] = total_relu * inv_sqrt_hd;
            }
        }
    }

    warp::kernels::pdl_launch_dependents();
}

__global__ void __launch_bounds__(kRollbackThreads)
    qsa_rollback_slot_kernel(void* d_tail_states, const int32_t* d_slot_ids,
                             const int32_t* d_accept_counts, QsaTailStateLayout tail_layout,
                             uint32_t compress_ratio, uint32_t max_spec_steps) {
    warp::kernels::pdl_wait();

    const uint32_t b = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const int slot = (d_slot_ids != nullptr) ? d_slot_ids[b] : static_cast<int>(b);

    auto* const slot_bytes = static_cast<uint8_t*>(d_tail_states) +
                             (static_cast<size_t>(slot) * tail_layout.bytes_per_slot_layer);
    auto* const hdr = reinterpret_cast<uint32_t*>(slot_bytes + tail_layout.header_offset);
    auto* const live_tail = reinterpret_cast<float*>(slot_bytes + tail_layout.live_tail_offset);
    const auto* const staging =
        reinterpret_cast<const float*>(slot_bytes + tail_layout.rollback_staging_offset);

    const uint32_t past_kv_len = hdr[1];
    const uint32_t init_tail = hdr[2];
    const uint32_t staged_nt = hdr[3];
    if (staged_nt == 0U) {
        warp::kernels::pdl_launch_dependents();
        return;
    }
    const int32_t raw_accept = d_accept_counts[b];
    const uint32_t cap_nt = (staged_nt <= max_spec_steps) ? staged_nt : max_spec_steps;
    uint32_t accept = (raw_accept > 0) ? static_cast<uint32_t>(raw_accept) : 0U;
    if (accept > cap_nt) {
        accept = cap_nt;
    }

    const uint32_t committed_kv_len = past_kv_len + accept;
    const uint32_t committed_tail = committed_kv_len % compress_ratio;
    const uint32_t staging_start = (init_tail + accept) - committed_tail;

    const uint32_t total_floats = committed_tail * tail_layout.token_entry_floats;
    const float* const src =
        staging + (static_cast<size_t>(staging_start) * tail_layout.token_entry_floats);
    for (uint32_t i = tid; i < total_floats; i += kRollbackThreads) {
        live_tail[i] = src[i];
    }
    __syncthreads();

    warp::kernels::pdl_launch_dependents();
    if (tid == 0U) {
        hdr[0] = committed_tail;
        hdr[1] = committed_kv_len;
        hdr[2] = 0U;
        hdr[3] = 0U;
    }
}

[[nodiscard]] warp_status_t launch_indexer_update(const QsaIndexerParams& params,
                                                  const QsaKvBlockGeometry& geom,
                                                  const QsaTailStateLayout& tail_layout,
                                                  int64_t eff_k_stride,
                                                  cudaStream_t stream) noexcept {
    const uint32_t group_ctas =
        (params.total_rows <= 8)
            ? 1U
            : std::min<uint32_t>(kMaxUpdateGroupCtas, (static_cast<uint32_t>(params.total_rows) /
                                                       params.cfg.indexer_compress_ratio) +
                                                          1U);
    const size_t smem_bytes = static_cast<size_t>(params.cfg.indexer_head_dim) * sizeof(float);
    return warp::kernels::launch_pdl(
        qsa_indexer_update_tail_and_k_kernel, dim3(params.num_seqs, group_ctas),
        dim3(kUpdateThreads), smem_bytes, stream, params.k_in, eff_k_stride, params.k_norm_w,
        params.cos, params.sin, params.d_cu_seqlens, params.d_row_to_seq, params.d_positions,
        params.d_slot_ids, params.d_tail_states, tail_layout, params.total_rows,
        params.cfg.indexer_head_dim, params.cfg.rotary_dim, params.cfg.indexer_compress_ratio,
        params.cfg.rms_norm_eps, params.max_spec_steps, params.speculative_verify, params.kv_table,
        geom);
}

[[nodiscard]] warp_status_t
launch_indexer_score(const QsaIndexerParams& params, const QsaKvBlockGeometry& geom,
                     int64_t eff_q_stride, float* scores_buf, int tile_row_offset, int tile_rows,
                     uint32_t max_groups, cudaStream_t stream) noexcept {
    const uint32_t g_blocks = std::min<uint32_t>(
        kMaxScoreGroupBlocks, (max_groups + static_cast<uint32_t>(kScoreWarps) - 1U) /
                                  static_cast<uint32_t>(kScoreWarps));
    const size_t smem_bytes = static_cast<size_t>(params.cfg.indexer_q_heads) *
                              static_cast<size_t>(params.cfg.indexer_head_dim) * sizeof(float);
    return warp::kernels::launch_pdl(
        qsa_indexer_score_kernel, dim3(static_cast<uint32_t>(tile_rows), g_blocks),
        dim3(kScoreThreads), smem_bytes, stream, params.q_in, eff_q_stride, params.q_norm_w,
        params.cos, params.sin, params.d_row_to_seq, params.d_positions, params.d_kv_lens,
        scores_buf, tile_row_offset, max_groups, params.cfg.indexer_q_heads,
        params.cfg.indexer_head_dim, params.cfg.rotary_dim, params.cfg.indexer_compress_ratio,
        params.cfg.rms_norm_eps, params.kv_table, geom);
}

} // namespace

warp_status_t qsa_indexer_update_and_topk(const QsaIndexerParams& params,
                                          cudaStream_t stream) noexcept {
    QsaKvBlockGeometry geom{};
    if (compute_qsa_kv_block_geometry(params.cfg, geom) != WARP_OK) {
        return WARP_ERR_INVALID_ARG;
    }
    QsaTailStateLayout tail_layout{};
    if (compute_qsa_tail_state_layout(params.cfg, tail_layout, params.max_spec_steps) != WARP_OK) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.q_in == nullptr || params.k_in == nullptr || params.q_norm_w == nullptr ||
        params.k_norm_w == nullptr || params.cos == nullptr || params.sin == nullptr ||
        params.d_positions == nullptr || params.d_tail_states == nullptr ||
        params.selected_indices_out == nullptr || params.selected_counts_out == nullptr ||
        params.total_rows <= 0 || params.max_kv_len <= 0 || params.num_seqs == 0U ||
        params.q_tile == 0U || !detail::is_valid_kv_table(params.kv_table)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.num_seqs > 1U && params.d_cu_seqlens == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.speculative_verify && params.num_seqs == 1U &&
        static_cast<uint32_t>(params.total_rows) > params.max_spec_steps) {
        return WARP_ERR_INVALID_ARG;
    }

    const int64_t min_q_stride = static_cast<int64_t>(params.cfg.indexer_q_heads) *
                                 static_cast<int64_t>(params.cfg.indexer_head_dim);
    const int64_t min_k_stride = static_cast<int64_t>(params.cfg.indexer_kv_heads) *
                                 static_cast<int64_t>(params.cfg.indexer_head_dim);
    if (params.q_row_stride < 0LL ||
        (params.q_row_stride > 0LL && params.q_row_stride < min_q_stride) ||
        params.k_row_stride < 0LL ||
        (params.k_row_stride > 0LL && params.k_row_stride < min_k_stride)) {
        return WARP_ERR_INVALID_ARG;
    }
    const int64_t eff_q_stride = (params.q_row_stride == 0LL) ? min_q_stride : params.q_row_stride;
    const int64_t eff_k_stride = (params.k_row_stride == 0LL) ? min_k_stride : params.k_row_stride;

    QsaScratchPlan plan{};
    if (plan_qsa_scratch(params.cfg, static_cast<uint32_t>(params.total_rows),
                         static_cast<uint32_t>(params.max_kv_len), 1U, plan,
                         params.q_tile) != WARP_OK) {
        return WARP_ERR_INVALID_ARG;
    }

    const size_t min_phase1_scratch =
        plan.stage_union_offset + plan.indexer_scores_bytes + plan.topk_scratch_bytes;
    if (plan.max_groups > 0U) {
        if (params.scratch == nullptr || params.scratch_bytes < min_phase1_scratch ||
            !detail::is_aligned(params.scratch, kQsaScratchAlignBytes)) {
            return WARP_ERR_INVALID_ARG;
        }
    }

    const uint32_t k_groups = params.cfg.indexer_budget / params.cfg.indexer_compress_ratio;
    if (detail::next_pow2_u32(k_groups) > 2048U) {
        return WARP_ERR_INVALID_ARG;
    }

    // 1. Update per-slot tail/staging and write newly completed BF16 compressed Indexer K groups.
    warp_status_t st = launch_indexer_update(params, geom, tail_layout, eff_k_stride, stream);
    if (st != WARP_OK) {
        return st;
    }

    // 2. Tail-only fast path when max_kv_len < compress_ratio (zero complete groups possible).
    if (plan.max_groups == 0U) {
        return detail::qsa_launch_topk_tail_only(
            params.d_positions, params.d_kv_lens, params.selected_indices_out,
            params.selected_counts_out, params.total_rows, params.cfg.indexer_compress_ratio,
            plan.max_selected_tokens, stream);
    }

    // 3. Bounded-tile FP32 scoring + RadixThreshold deterministic topk_512 selection.
    auto* const scratch_base = static_cast<uint8_t*>(params.scratch);
    auto* const scores_buf = reinterpret_cast<float*>(scratch_base + plan.indexer_scores_offset);
    void* const topk_scratch = scratch_base + plan.topk_scratch_offset;

    const int q_tile_i = static_cast<int>(plan.indexer_q_tile);
    const int topk_tile_i = static_cast<int>(plan.topk_q_tile);

    for (int tile_start = 0; tile_start < params.total_rows; tile_start += q_tile_i) {
        const int tile_rows = std::min(params.total_rows - tile_start, q_tile_i);

        st = launch_indexer_score(params, geom, eff_q_stride, scores_buf, tile_start, tile_rows,
                                  plan.max_groups, stream);
        if (st != WARP_OK) {
            return st;
        }

        for (int sub_off = 0; sub_off < tile_rows; sub_off += topk_tile_i) {
            const int sub_rows = std::min(tile_rows - sub_off, topk_tile_i);
            const float* const sub_scores =
                scores_buf + (static_cast<size_t>(sub_off) * plan.max_groups);
            st = detail::qsa_launch_topk_tile(
                sub_scores, params.d_positions, params.d_kv_lens, topk_scratch,
                plan.topk_row_stride_bytes, params.selected_indices_out, params.selected_counts_out,
                tile_start + sub_off, sub_rows, plan.max_groups, k_groups,
                params.cfg.indexer_compress_ratio, plan.max_selected_tokens, stream);
            if (st != WARP_OK) {
                return st;
            }
        }
    }

    return WARP_OK;
}

warp_status_t qsa_rollback_slot(const QsaRollbackParams& params, cudaStream_t stream) noexcept {
    QsaTailStateLayout tail_layout{};
    if (compute_qsa_tail_state_layout(params.cfg, tail_layout, params.max_spec_steps) != WARP_OK) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.d_tail_states == nullptr || params.d_accept_counts == nullptr ||
        params.batch_size <= 0) {
        return WARP_ERR_INVALID_ARG;
    }

    return warp::kernels::launch_pdl(qsa_rollback_slot_kernel,
                                     dim3(static_cast<uint32_t>(params.batch_size)),
                                     dim3(kRollbackThreads), 0U, stream, params.d_tail_states,
                                     params.d_slot_ids, params.d_accept_counts, tail_layout,
                                     params.cfg.indexer_compress_ratio, params.max_spec_steps);
}

} // namespace warp::qsa
