#include "qsa_internal.cuh"
#include "warp/kernels/narrow_bf16.cuh"
#include "warp/kernels/pdl.cuh"
#include "warp/qsa/qsa.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__CUDA_ARCH__) &&                                                                      \
    (!defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || __CUDA_ARCH_FAMILY_SPECIFIC__ < 1200)
#error "qsa_sm120a.cu requires real sm_120a device compilation (CUDA_ARCHITECTURES 120a-real)"
#endif

namespace warp::qsa::detail {
namespace {

// Unpacks 8 consecutive E2M1 nibbles packed in `word` (byte[b] = nib(2b) | (nib(2b+1)<<4)) via
// sm_120a hardware `cvt.rn.f16x2.e2m1x2` and multiplies each by `scale`.
__device__ __forceinline__ void unpack_nvfp4_word_sm120a_f32(uint32_t word, float scale,
                                                             float out[8]) noexcept {
    uint32_t u0 = 0U;
    uint32_t u1 = 0U;
    uint32_t u2 = 0U;
    uint32_t u3 = 0U;
    warp::kernels::unpack_e2m1x8_bf16x2(word, u0, u1, u2, u3);
    const float2 p0 = bf16x2_bits_to_f32x2(u0);
    const float2 p1 = bf16x2_bits_to_f32x2(u1);
    const float2 p2 = bf16x2_bits_to_f32x2(u2);
    const float2 p3 = bf16x2_bits_to_f32x2(u3);
    out[0] = p0.x * scale;
    out[1] = p0.y * scale;
    out[2] = p1.x * scale;
    out[3] = p1.y * scale;
    out[4] = p2.x * scale;
    out[5] = p2.y * scale;
    out[6] = p3.x * scale;
    out[7] = p3.y * scale;
}

template <bool kSplitKv>
__device__ __forceinline__ void qsa_sparse_attn_nvfp4_body(
    const __nv_bfloat16* q, const __nv_bfloat16* gate, int64_t gate_row_stride,
    bool gate_interleaved_q_proj, const int32_t* selected_indices, const int32_t* selected_counts,
    __nv_bfloat16* out, float* partial_o, float* partial_lse, const int32_t* d_row_to_seq,
    uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t g_blocks, uint32_t max_selected,
    float attn_scale, uint32_t sm_count, uint32_t min_kv_per_split, uint32_t max_splits,
    QsaKvTableDeviceView kv_table, QsaKvBlockGeometry geom) noexcept {
    constexpr int kHeadDim = 256;
    __shared__ float s_o[kAttnWorkers][kHeadDim];
    __shared__ float s_m[kAttnWorkers];
    __shared__ float s_l[kAttnWorkers];

    const uint32_t row = static_cast<uint32_t>(blockIdx.x);
    const uint32_t kv_g_idx = static_cast<uint32_t>(blockIdx.y);
    const uint32_t split_idx = static_cast<uint32_t>(blockIdx.z);

    const uint32_t group_size = num_q_heads / num_kv_heads;
    const uint32_t kv_head = kv_g_idx / g_blocks;
    const uint32_t g_block = kv_g_idx - (kv_head * g_blocks);
    const uint32_t g_start = g_block * static_cast<uint32_t>(kAttnGChunk);
    const uint32_t rem_g = group_size - g_start;
    const int g_valid =
        static_cast<int>((rem_g < static_cast<uint32_t>(kAttnGChunk)) ? rem_g : kAttnGChunk);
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
            choose_qsa_split_kv_device(count, num_kv_heads, sm_count, min_kv_per_split);
        if (row_splits > max_splits) {
            row_splits = max_splits;
        }
        if (split_idx >= row_splits) {
            warp::kernels::pdl_launch_dependents();
            return;
        }
        split_kv_bounds(count, split_idx, row_splits, split_start, split_end);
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
                        partial_o + (lse_idx * static_cast<size_t>(kHeadDim)) + d_off;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        dst[i] = 0.0F;
                    }
                } else {
                    float zeros[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
                    const size_t out_off =
                        (((static_cast<size_t>(row) * num_q_heads) + head) * kHeadDim) + d_off;
                    store_f32x8_bf16(out + out_off, zeros);
                }
            }
        }
        return;
    }

    float qv[kAttnGChunk][8];
    float o[kAttnGChunk][8];
    float m[kAttnGChunk];
    float l[kAttnGChunk];
#pragma unroll
    for (int g = 0; g < kAttnGChunk; ++g) {
        m[g] = -INFINITY;
        l[g] = 0.0F;
        if (g < g_valid) {
            const size_t q_off =
                (((static_cast<size_t>(row) * num_q_heads) + (base_head + g)) * kHeadDim) + d_off;
            load_bf16x8_f32(q + q_off, qv[g]);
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
    const float scale_log2 = attn_scale * kLog2E;
    const uint32_t kv_code_off_head = (kv_head * 128U) + static_cast<uint32_t>(lane * 4);
    const uint32_t kv_scale_off_head = (kv_head * 16U) + static_cast<uint32_t>(lane >> 1);
    const uint32_t kv_global_off_head = kv_head * static_cast<uint32_t>(sizeof(float));

    for (uint32_t idx = split_start + static_cast<uint32_t>(worker); idx < split_end;
         idx += static_cast<uint32_t>(kAttnWorkers)) {
        const int32_t tok_pos = row_sel[idx];
        if (tok_pos < 0) {
            continue;
        }
        const uint32_t u_pos = static_cast<uint32_t>(tok_pos);
        const uint32_t logical_block = u_pos / geom.tokens_per_kv_block;
        const uint32_t tok_in_block = u_pos - (logical_block * geom.tokens_per_kv_block);
        const uint8_t* const blk =
            kv_sub_block_const_ptr(kv_table, geom.sub_block_bytes, seq_idx, logical_block);

        const uint32_t k_word = *reinterpret_cast<const uint32_t*>(
            blk + geom.k_codes_offset + (tok_in_block * geom.k_code_bytes_per_token) +
            kv_code_off_head);
        const uint8_t k_s_u8 =
            blk[geom.k_scales_offset + (tok_in_block * geom.k_scale_bytes_per_token) +
                kv_scale_off_head];
        const float k_g_s = *reinterpret_cast<const float*>(
            blk + geom.k_global_scales_offset +
            (tok_in_block * geom.k_global_scale_bytes_per_token) + kv_global_off_head);
        const float k_scale = ue4m3_to_f32(k_s_u8) * k_g_s;

        float k_f[8];
        unpack_nvfp4_word_sm120a_f32(k_word, k_scale, k_f);

        float p_val[kAttnGChunk];
#pragma unroll
        for (int g = 0; g < kAttnGChunk; ++g) {
            if (g < g_valid) {
                const float dot = warp_sum(dot8_f32(qv[g], k_f));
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

        const uint32_t v_word = *reinterpret_cast<const uint32_t*>(
            blk + geom.v_codes_offset + (tok_in_block * geom.k_code_bytes_per_token) +
            kv_code_off_head);
        const uint8_t v_s_u8 =
            blk[geom.v_scales_offset + (tok_in_block * geom.k_scale_bytes_per_token) +
                kv_scale_off_head];
        const float v_g_s = *reinterpret_cast<const float*>(
            blk + geom.v_global_scales_offset +
            (tok_in_block * geom.k_global_scale_bytes_per_token) + kv_global_off_head);
        const float v_scale = ue4m3_to_f32(v_s_u8) * v_g_s;

        float v_f[8];
        unpack_nvfp4_word_sm120a_f32(v_word, v_scale, v_f);

#pragma unroll
        for (int g = 0; g < kAttnGChunk; ++g) {
            if (g < g_valid) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    o[g][i] = fmaf(p_val[g], v_f[i], o[g][i]);
                }
            }
        }
    }

    // Strict ascending worker reduction (w = 0..7) one Q head at a time (8.5 KiB SMEM).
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
            for (int w = 0; w < kAttnWorkers; ++w) {
                m_tot = fmaxf(m_tot, s_m[w]);
            }

            float acc[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
            float l_tot = 0.0F;
            if (m_tot > -INFINITY) {
#pragma unroll
                for (int w = 0; w < kAttnWorkers; ++w) {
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
                float* const dst = partial_o + (lse_idx * static_cast<size_t>(kHeadDim)) + d_off;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dst[i] = acc[i];
                }
            } else {
                fwht256_warp_shuffle(acc, lane);
                const size_t gate_head_off =
                    gate_interleaved_q_proj
                        ? ((static_cast<size_t>(head) * 2U * kHeadDim) + kHeadDim)
                        : (static_cast<size_t>(head) * kHeadDim);
                const __nv_bfloat16* const g_ptr =
                    gate + (static_cast<size_t>(row) * static_cast<size_t>(gate_row_stride)) +
                    gate_head_off + d_off;
                float gv[8];
                load_bf16x8_f32(g_ptr, gv);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[i] *= sigmoid_f32(gv[i]);
                }
                if (g == g_valid - 1) {
                    warp::kernels::pdl_launch_dependents();
                }
                const size_t out_off =
                    (((static_cast<size_t>(row) * num_q_heads) + head) * kHeadDim) + d_off;
                store_f32x8_bf16(out + out_off, acc);
            }
        }
        __syncthreads();
    }
}

template <bool kSplitKv>
__global__ void __launch_bounds__(kAttnThreads)
    qsa_sparse_attn_sm120a_kernel(const __nv_bfloat16* q, const __nv_bfloat16* gate,
                                  int64_t gate_row_stride, bool gate_interleaved_q_proj,
                                  const int32_t* selected_indices, const int32_t* selected_counts,
                                  __nv_bfloat16* out, float* partial_o, float* partial_lse,
                                  const int32_t* d_row_to_seq, uint32_t num_q_heads,
                                  uint32_t num_kv_heads, uint32_t g_blocks, uint32_t max_selected,
                                  float attn_scale, uint32_t sm_count, uint32_t min_kv_per_split,
                                  uint32_t max_splits, QsaKvTableDeviceView kv_table,
                                  QsaKvBlockGeometry geom) {
    warp::kernels::pdl_wait();

    qsa_sparse_attn_nvfp4_body<kSplitKv>(
        q, gate, gate_row_stride, gate_interleaved_q_proj, selected_indices, selected_counts, out,
        partial_o, partial_lse, d_row_to_seq, num_q_heads, num_kv_heads, g_blocks, max_selected,
        attn_scale, sm_count, min_kv_per_split, max_splits, kv_table, geom);
}

template <bool kSplitKv>
[[nodiscard]] warp_status_t launch_typed(const QsaAttnParams& params,
                                         const QsaKvBlockGeometry& geom, const QsaScratchPlan& plan,
                                         int64_t eff_gate_stride, float* partial_o,
                                         float* partial_lse, cudaStream_t stream) noexcept {
    const uint32_t group_size = params.cfg.num_q_heads / params.cfg.num_kv_heads;
    const uint32_t g_blocks = (group_size + static_cast<uint32_t>(kAttnGChunk) - 1U) / kAttnGChunk;
    const dim3 grid(static_cast<uint32_t>(params.total_rows), params.cfg.num_kv_heads * g_blocks,
                    kSplitKv ? plan.num_splits : 1U);
    return warp::kernels::launch_pdl(
        qsa_sparse_attn_sm120a_kernel<kSplitKv>, grid, dim3(kAttnThreads), 0U, stream, params.q,
        params.gate, eff_gate_stride, params.gate_interleaved_q_proj, params.selected_indices,
        params.selected_counts, params.out, partial_o, partial_lse, params.d_row_to_seq,
        params.cfg.num_q_heads, params.cfg.num_kv_heads, g_blocks, plan.max_selected_tokens,
        params.cfg.attn_scale, static_cast<uint32_t>(params.sm_count), params.min_kv_per_split,
        plan.num_splits, params.kv_table, geom);
}

} // namespace

warp_status_t qsa_launch_sparse_attn_sm120a(const QsaAttnParams& params,
                                            const QsaKvBlockGeometry& geom,
                                            const QsaScratchPlan& plan, int64_t eff_gate_stride,
                                            float* partial_o, float* partial_lse,
                                            cudaStream_t stream) noexcept {
    if (plan.num_splits > 1U) {
        return launch_typed<true>(params, geom, plan, eff_gate_stride, partial_o, partial_lse,
                                  stream);
    }
    return launch_typed<false>(params, geom, plan, eff_gate_stride, nullptr, nullptr, stream);
}

} // namespace warp::qsa::detail
