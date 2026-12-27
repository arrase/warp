#include "attn_internal.cuh"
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
inline constexpr int kCombineThreads = 32;

// 1-warp zero-__syncthreads() split-KV combine kernel.
// Preserves exact ascending split accumulation order (0..row_splits-1) and skips zero-weight
// splits so poisoned NaN partial_o slots from empty splits cannot contaminate the output.
// - kUseFloat4 == false: float2 per lane (64 elems/CTA -> 4/2/1 CTAs per head for HD=256/128/64).
// - kUseFloat4 == true:  float4 per lane (128 elems/CTA -> 4 CTAs per head for HD=512).
// - kSmallSplits == true (max_splits <= 32): register-only warp shuffle, 0 B SMEM.
template <bool kUseFloat4, bool kSmallSplits>
__global__ void __launch_bounds__(kCombineThreads)
    attn_split_kv_combine_kernel(const float* partial_o, const float* partial_lse,
                                 __nv_bfloat16* out, const int32_t* d_positions,
                                 const int32_t* d_kv_lens, int n_head, int n_kv, int head_dim,
                                 int window_size, int sm_count, int min_kv_per_split,
                                 int max_splits) {
    warp::kernels::pdl_wait();

    const int row = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const int d_tile = static_cast<int>(blockIdx.z);
    const int lane = static_cast<int>(threadIdx.x);

    const int32_t q_pos = d_positions[row];
    const int32_t kv_len = (d_kv_lens != nullptr) ? d_kv_lens[row] : (q_pos + 1);
    int k_start = 0;
    int k_end = 0;
    compute_decode_row_kv_range(q_pos, kv_len, window_size, k_start, k_end);
    int row_splits = choose_attn_split_kv_device(k_end - k_start, n_kv, sm_count, min_kv_per_split);
    if (row_splits > max_splits) {
        row_splits = max_splits;
    }

    const size_t row_head =
        (static_cast<size_t>(row) * static_cast<size_t>(n_head)) + static_cast<size_t>(head);
    const size_t base_slot = row_head * static_cast<size_t>(max_splits);
    const float* const lse_row = partial_lse + base_slot;
    const float* const o_base = partial_o + (base_slot * static_cast<size_t>(head_dim));
    __nv_bfloat16* const out_row = out + (row_head * static_cast<size_t>(head_dim));

    float reg_w = 0.0F;
    float inv_sum_exp = 0.0F;

    if constexpr (kSmallSplits) {
        const float my_lse = (lane < row_splits) ? lse_row[lane] : kAttnNegInf;
        const float max_lse = warp_reduce_max_32(my_lse);
        const float my_w = (lane < row_splits) ? safe_exp_sub(my_lse, max_lse) : 0.0F;
        const float sum_exp = warp_reduce_sum_32(my_w);
        inv_sum_exp = safe_inv_l(sum_exp);
        reg_w = my_w * inv_sum_exp;

        if constexpr (kUseFloat4) {
            const int total_f4 = head_dim / 4;
            const int v = (d_tile * 32) + lane;
            const bool in_bounds = (v < total_f4);
            const auto* const o_f4 = reinterpret_cast<const float4*>(o_base);
            auto* const out_u2 = reinterpret_cast<uint2*>(out_row);
            const auto stride_f4 = static_cast<size_t>(total_f4);

            if (row_splits == 1 && inv_sum_exp > 0.0F) {
                if (in_bounds) {
                    const float4 x = o_f4[v];
                    out_u2[v] =
                        make_uint2(pack_bf16x2_from_f32(x.x, x.y), pack_bf16x2_from_f32(x.z, x.w));
                }
            } else if (inv_sum_exp > 0.0F) {
                float a0 = 0.0F;
                float a1 = 0.0F;
                float a2 = 0.0F;
                float a3 = 0.0F;
                int s = 0;
                for (; (s + 3) < row_splits; s += 4) {
                    const float w0 = __shfl_sync(0xFFFFFFFFU, reg_w, s);
                    const float w1 = __shfl_sync(0xFFFFFFFFU, reg_w, s + 1);
                    const float w2 = __shfl_sync(0xFFFFFFFFU, reg_w, s + 2);
                    const float w3 = __shfl_sync(0xFFFFFFFFU, reg_w, s + 3);
                    if (in_bounds) {
                        const float4 x0 = o_f4[(static_cast<size_t>(s) * stride_f4) + v];
                        const float4 x1 = o_f4[(static_cast<size_t>(s + 1) * stride_f4) + v];
                        const float4 x2 = o_f4[(static_cast<size_t>(s + 2) * stride_f4) + v];
                        const float4 x3 = o_f4[(static_cast<size_t>(s + 3) * stride_f4) + v];
                        if (w0 > 0.0F) {
                            a0 = fmaf(w0, x0.x, a0);
                            a1 = fmaf(w0, x0.y, a1);
                            a2 = fmaf(w0, x0.z, a2);
                            a3 = fmaf(w0, x0.w, a3);
                        }
                        if (w1 > 0.0F) {
                            a0 = fmaf(w1, x1.x, a0);
                            a1 = fmaf(w1, x1.y, a1);
                            a2 = fmaf(w1, x1.z, a2);
                            a3 = fmaf(w1, x1.w, a3);
                        }
                        if (w2 > 0.0F) {
                            a0 = fmaf(w2, x2.x, a0);
                            a1 = fmaf(w2, x2.y, a1);
                            a2 = fmaf(w2, x2.z, a2);
                            a3 = fmaf(w2, x2.w, a3);
                        }
                        if (w3 > 0.0F) {
                            a0 = fmaf(w3, x3.x, a0);
                            a1 = fmaf(w3, x3.y, a1);
                            a2 = fmaf(w3, x3.z, a2);
                            a3 = fmaf(w3, x3.w, a3);
                        }
                    }
                }
                for (; s < row_splits; ++s) {
                    const float w = __shfl_sync(0xFFFFFFFFU, reg_w, s);
                    if (w > 0.0F && in_bounds) {
                        const float4 x = o_f4[(static_cast<size_t>(s) * stride_f4) + v];
                        a0 = fmaf(w, x.x, a0);
                        a1 = fmaf(w, x.y, a1);
                        a2 = fmaf(w, x.z, a2);
                        a3 = fmaf(w, x.w, a3);
                    }
                }
                if (in_bounds) {
                    out_u2[v] =
                        make_uint2(pack_bf16x2_from_f32(a0, a1), pack_bf16x2_from_f32(a2, a3));
                }
            } else if (in_bounds) {
                const uint32_t z = pack_bf16x2_from_f32(0.0F, 0.0F);
                out_u2[v] = make_uint2(z, z);
            }
        } else {
            const int total_f2 = head_dim / 2;
            const int v = (d_tile * 32) + lane;
            const bool in_bounds = (v < total_f2);
            const auto* const o_f2 = reinterpret_cast<const float2*>(o_base);
            auto* const out_u32 = reinterpret_cast<uint32_t*>(out_row);
            const auto stride_f2 = static_cast<size_t>(total_f2);

            if (row_splits == 1 && inv_sum_exp > 0.0F) {
                if (in_bounds) {
                    const float2 x = o_f2[v];
                    out_u32[v] = pack_bf16x2_from_f32(x.x, x.y);
                }
            } else if (inv_sum_exp > 0.0F) {
                float a0 = 0.0F;
                float a1 = 0.0F;
                int s = 0;
                for (; (s + 3) < row_splits; s += 4) {
                    const float w0 = __shfl_sync(0xFFFFFFFFU, reg_w, s);
                    const float w1 = __shfl_sync(0xFFFFFFFFU, reg_w, s + 1);
                    const float w2 = __shfl_sync(0xFFFFFFFFU, reg_w, s + 2);
                    const float w3 = __shfl_sync(0xFFFFFFFFU, reg_w, s + 3);
                    if (in_bounds) {
                        const float2 x0 = o_f2[(static_cast<size_t>(s) * stride_f2) + v];
                        const float2 x1 = o_f2[(static_cast<size_t>(s + 1) * stride_f2) + v];
                        const float2 x2 = o_f2[(static_cast<size_t>(s + 2) * stride_f2) + v];
                        const float2 x3 = o_f2[(static_cast<size_t>(s + 3) * stride_f2) + v];
                        if (w0 > 0.0F) {
                            a0 = fmaf(w0, x0.x, a0);
                            a1 = fmaf(w0, x0.y, a1);
                        }
                        if (w1 > 0.0F) {
                            a0 = fmaf(w1, x1.x, a0);
                            a1 = fmaf(w1, x1.y, a1);
                        }
                        if (w2 > 0.0F) {
                            a0 = fmaf(w2, x2.x, a0);
                            a1 = fmaf(w2, x2.y, a1);
                        }
                        if (w3 > 0.0F) {
                            a0 = fmaf(w3, x3.x, a0);
                            a1 = fmaf(w3, x3.y, a1);
                        }
                    }
                }
                for (; s < row_splits; ++s) {
                    const float w = __shfl_sync(0xFFFFFFFFU, reg_w, s);
                    if (w > 0.0F && in_bounds) {
                        const float2 x = o_f2[(static_cast<size_t>(s) * stride_f2) + v];
                        a0 = fmaf(w, x.x, a0);
                        a1 = fmaf(w, x.y, a1);
                    }
                }
                if (in_bounds) {
                    out_u32[v] = pack_bf16x2_from_f32(a0, a1);
                }
            } else if (in_bounds) {
                out_u32[v] = pack_bf16x2_from_f32(0.0F, 0.0F);
            }
        }
        warp::kernels::pdl_launch_dependents();
        return;
    }

    (void)reg_w;
    __shared__ float s_weights[kAttnMaxSplitsCap];
    float local_max = kAttnNegInf;
    for (int s = lane; s < row_splits; s += 32) {
        local_max = fmaxf(local_max, lse_row[s]);
    }
    const float max_lse = warp_reduce_max_32(local_max);

    float local_sum = 0.0F;
    for (int s = lane; s < row_splits; s += 32) {
        const float w = safe_exp_sub(lse_row[s], max_lse);
        s_weights[s] = w;
        local_sum += w;
    }
    const float sum_exp = warp_reduce_sum_32(local_sum);
    inv_sum_exp = safe_inv_l(sum_exp);
    __syncwarp();

    if constexpr (kUseFloat4) {
        const int total_f4 = head_dim / 4;
        const int v = (d_tile * 32) + lane;
        const bool in_bounds = (v < total_f4);
        const auto* const o_f4 = reinterpret_cast<const float4*>(o_base);
        auto* const out_u2 = reinterpret_cast<uint2*>(out_row);
        const auto stride_f4 = static_cast<size_t>(total_f4);

        if (row_splits == 1 && inv_sum_exp > 0.0F) {
            if (in_bounds) {
                const float4 x = o_f4[v];
                out_u2[v] =
                    make_uint2(pack_bf16x2_from_f32(x.x, x.y), pack_bf16x2_from_f32(x.z, x.w));
            }
        } else if (inv_sum_exp > 0.0F) {
            float a0 = 0.0F;
            float a1 = 0.0F;
            float a2 = 0.0F;
            float a3 = 0.0F;
            int s = 0;
            for (; (s + 3) < row_splits; s += 4) {
                const float w0 = s_weights[s];
                const float w1 = s_weights[s + 1];
                const float w2 = s_weights[s + 2];
                const float w3 = s_weights[s + 3];
                if (in_bounds) {
                    const float4 x0 = o_f4[(static_cast<size_t>(s) * stride_f4) + v];
                    const float4 x1 = o_f4[(static_cast<size_t>(s + 1) * stride_f4) + v];
                    const float4 x2 = o_f4[(static_cast<size_t>(s + 2) * stride_f4) + v];
                    const float4 x3 = o_f4[(static_cast<size_t>(s + 3) * stride_f4) + v];
                    if (w0 > 0.0F) {
                        a0 = fmaf(w0, x0.x, a0);
                        a1 = fmaf(w0, x0.y, a1);
                        a2 = fmaf(w0, x0.z, a2);
                        a3 = fmaf(w0, x0.w, a3);
                    }
                    if (w1 > 0.0F) {
                        a0 = fmaf(w1, x1.x, a0);
                        a1 = fmaf(w1, x1.y, a1);
                        a2 = fmaf(w1, x1.z, a2);
                        a3 = fmaf(w1, x1.w, a3);
                    }
                    if (w2 > 0.0F) {
                        a0 = fmaf(w2, x2.x, a0);
                        a1 = fmaf(w2, x2.y, a1);
                        a2 = fmaf(w2, x2.z, a2);
                        a3 = fmaf(w2, x2.w, a3);
                    }
                    if (w3 > 0.0F) {
                        a0 = fmaf(w3, x3.x, a0);
                        a1 = fmaf(w3, x3.y, a1);
                        a2 = fmaf(w3, x3.z, a2);
                        a3 = fmaf(w3, x3.w, a3);
                    }
                }
            }
            for (; s < row_splits; ++s) {
                const float w = s_weights[s];
                if (w > 0.0F && in_bounds) {
                    const float4 x = o_f4[(static_cast<size_t>(s) * stride_f4) + v];
                    a0 = fmaf(w, x.x, a0);
                    a1 = fmaf(w, x.y, a1);
                    a2 = fmaf(w, x.z, a2);
                    a3 = fmaf(w, x.w, a3);
                }
            }
            if (in_bounds) {
                out_u2[v] = make_uint2(pack_bf16x2_from_f32(a0 * inv_sum_exp, a1 * inv_sum_exp),
                                       pack_bf16x2_from_f32(a2 * inv_sum_exp, a3 * inv_sum_exp));
            }
        } else if (in_bounds) {
            const uint32_t z = pack_bf16x2_from_f32(0.0F, 0.0F);
            out_u2[v] = make_uint2(z, z);
        }
    } else {
        const int total_f2 = head_dim / 2;
        const int v = (d_tile * 32) + lane;
        const bool in_bounds = (v < total_f2);
        const auto* const o_f2 = reinterpret_cast<const float2*>(o_base);
        auto* const out_u32 = reinterpret_cast<uint32_t*>(out_row);
        const auto stride_f2 = static_cast<size_t>(total_f2);

        if (row_splits == 1 && inv_sum_exp > 0.0F) {
            if (in_bounds) {
                const float2 x = o_f2[v];
                out_u32[v] = pack_bf16x2_from_f32(x.x, x.y);
            }
        } else if (inv_sum_exp > 0.0F) {
            float a0 = 0.0F;
            float a1 = 0.0F;
            int s = 0;
            for (; (s + 3) < row_splits; s += 4) {
                const float w0 = s_weights[s];
                const float w1 = s_weights[s + 1];
                const float w2 = s_weights[s + 2];
                const float w3 = s_weights[s + 3];
                if (in_bounds) {
                    const float2 x0 = o_f2[(static_cast<size_t>(s) * stride_f2) + v];
                    const float2 x1 = o_f2[(static_cast<size_t>(s + 1) * stride_f2) + v];
                    const float2 x2 = o_f2[(static_cast<size_t>(s + 2) * stride_f2) + v];
                    const float2 x3 = o_f2[(static_cast<size_t>(s + 3) * stride_f2) + v];
                    if (w0 > 0.0F) {
                        a0 = fmaf(w0, x0.x, a0);
                        a1 = fmaf(w0, x0.y, a1);
                    }
                    if (w1 > 0.0F) {
                        a0 = fmaf(w1, x1.x, a0);
                        a1 = fmaf(w1, x1.y, a1);
                    }
                    if (w2 > 0.0F) {
                        a0 = fmaf(w2, x2.x, a0);
                        a1 = fmaf(w2, x2.y, a1);
                    }
                    if (w3 > 0.0F) {
                        a0 = fmaf(w3, x3.x, a0);
                        a1 = fmaf(w3, x3.y, a1);
                    }
                }
            }
            for (; s < row_splits; ++s) {
                const float w = s_weights[s];
                if (w > 0.0F && in_bounds) {
                    const float2 x = o_f2[(static_cast<size_t>(s) * stride_f2) + v];
                    a0 = fmaf(w, x.x, a0);
                    a1 = fmaf(w, x.y, a1);
                }
            }
            if (in_bounds) {
                out_u32[v] = pack_bf16x2_from_f32(a0 * inv_sum_exp, a1 * inv_sum_exp);
            }
        } else if (in_bounds) {
            out_u32[v] = pack_bf16x2_from_f32(0.0F, 0.0F);
        }
    }

    warp::kernels::pdl_launch_dependents();
}

} // namespace

warp_status_t launch_attn_split_kv_combine(const float* partial_o, const float* partial_lse,
                                           __nv_bfloat16* out, const int32_t* d_positions,
                                           const int32_t* d_kv_lens, int total_rows, int n_head,
                                           int n_kv, int head_dim, int window_size, int sm_count,
                                           int min_kv_per_split, int max_splits,
                                           cudaStream_t stream) noexcept {
    if (partial_o == nullptr || partial_lse == nullptr || out == nullptr ||
        d_positions == nullptr || total_rows <= 0 || n_head <= 0 || n_head > kMaxGridY ||
        n_kv <= 0 || head_dim <= 0 || (head_dim % 4) != 0 || window_size < 0 || sm_count <= 0 ||
        min_kv_per_split <= 0 || max_splits <= 0 || max_splits > kAttnMaxSplitsCap) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!is_aligned(partial_o, 16U) || !is_aligned(partial_lse, alignof(float)) ||
        !is_aligned(out, 8U) || !is_aligned(d_positions, alignof(int32_t)) ||
        (d_kv_lens != nullptr && !is_aligned(d_kv_lens, alignof(int32_t)))) {
        return WARP_ERR_INVALID_ARG;
    }

    const bool small_splits = (max_splits <= 32);
    if (head_dim >= kAttnSplitDHeadDim) {
        const auto d_tiles = static_cast<uint32_t>(((head_dim / 4) + 31) / 32);
        const dim3 grid(static_cast<uint32_t>(total_rows), static_cast<uint32_t>(n_head), d_tiles);
        if (small_splits) {
            return warp::kernels::launch_pdl(attn_split_kv_combine_kernel<true, true>, grid,
                                             dim3(static_cast<uint32_t>(kCombineThreads)), 0U,
                                             stream, partial_o, partial_lse, out, d_positions,
                                             d_kv_lens, n_head, n_kv, head_dim, window_size,
                                             sm_count, min_kv_per_split, max_splits);
        }
        return warp::kernels::launch_pdl(attn_split_kv_combine_kernel<true, false>, grid,
                                         dim3(static_cast<uint32_t>(kCombineThreads)), 0U, stream,
                                         partial_o, partial_lse, out, d_positions, d_kv_lens,
                                         n_head, n_kv, head_dim, window_size, sm_count,
                                         min_kv_per_split, max_splits);
    }

    const auto d_tiles = static_cast<uint32_t>(((head_dim / 2) + 31) / 32);
    const dim3 grid(static_cast<uint32_t>(total_rows), static_cast<uint32_t>(n_head), d_tiles);
    if (small_splits) {
        return warp::kernels::launch_pdl(attn_split_kv_combine_kernel<false, true>, grid,
                                         dim3(static_cast<uint32_t>(kCombineThreads)), 0U, stream,
                                         partial_o, partial_lse, out, d_positions, d_kv_lens,
                                         n_head, n_kv, head_dim, window_size, sm_count,
                                         min_kv_per_split, max_splits);
    }
    return warp::kernels::launch_pdl(attn_split_kv_combine_kernel<false, false>, grid,
                                     dim3(static_cast<uint32_t>(kCombineThreads)), 0U, stream,
                                     partial_o, partial_lse, out, d_positions, d_kv_lens, n_head,
                                     n_kv, head_dim, window_size, sm_count, min_kv_per_split,
                                     max_splits);
}

warp_status_t attn_prepare(const AttnLayerConfig& cfg) noexcept {
    if (validate_attn_layer_config(cfg) != WARP_OK ||
        !is_supported_phase06_head_dim(cfg.head_dim)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (cfg.head_dim == kAttnSplitDHeadDim) {
        return prepare_split_d_hd512_kernels(cfg);
    }
    return prepare_fa2_kernels(cfg);
}

warp_status_t attn_prefill_paged_bf16(const AttnPrefillParams& params,
                                      cudaStream_t stream) noexcept {
    KvBlockGeometry geom{};
    if (compute_kv_block_geometry(params.cfg, geom) != WARP_OK ||
        !is_supported_phase06_head_dim(params.cfg.head_dim)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.q == nullptr || params.out == nullptr || !is_aligned(params.q, 16U) ||
        !is_aligned(params.out, 16U) || params.q_len <= 0 || params.q_offset < 0 ||
        params.seq_id < 0 || !is_valid_kv_table(params.kv_table)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.num_bidir_spans < 0 ||
        (params.num_bidir_spans > 0 && params.d_bidir_spans == nullptr) ||
        (params.d_bidir_spans != nullptr &&
         !is_aligned(params.d_bidir_spans, alignof(AttnBidirSpan)))) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.num_bidir_spans > 0 &&
        (params.cfg.window_size <= 0 || params.cfg.head_dim != 256 || params.cfg.k_eq_v)) {
        return WARP_ERR_INVALID_ARG;
    }

    const int64_t required_kv_len =
        static_cast<int64_t>(params.q_offset) + static_cast<int64_t>(params.q_len);
    if (static_cast<int64_t>(params.kv_len) < required_kv_len) {
        return WARP_ERR_INVALID_ARG;
    }

    if (params.cfg.ring_capacity_tokens > 0) {
        const int64_t min_ring =
            static_cast<int64_t>(params.cfg.window_size - 1) + static_cast<int64_t>(params.q_len);
        if (params.q_len > params.cfg.max_chunk_tokens ||
            static_cast<int64_t>(params.cfg.ring_capacity_tokens) < min_ring) {
            return WARP_ERR_INVALID_ARG;
        }
    }

    if (params.cfg.k_eq_v) {
        if (params.k_norm_w == nullptr || !is_aligned(params.k_norm_w, alignof(__nv_bfloat16)) ||
            !is_valid_rope_tab(params.rope_tab, params.cfg.head_dim)) {
            return WARP_ERR_INVALID_ARG;
        }
        if (params.rope_tab.rotary_pairs > 0 &&
            static_cast<int64_t>(params.kv_len) > params.rope_tab.max_positions) {
            return WARP_ERR_INVALID_ARG;
        }
    }

    if (params.cfg.head_dim == kAttnSplitDHeadDim) {
        return launch_split_d_hd512_prefill(params, geom, stream);
    }
    return launch_fa2_prefill(params, geom, stream);
}

warp_status_t attn_decode_paged_bf16(const AttnDecodeParams& params, cudaStream_t stream) noexcept {
    KvBlockGeometry geom{};
    if (compute_kv_block_geometry(params.cfg, geom) != WARP_OK ||
        !is_supported_phase06_head_dim(params.cfg.head_dim)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.q == nullptr || params.out == nullptr || params.d_positions == nullptr ||
        params.total_rows <= 0 || params.max_kv_len <= 0 || params.sm_count <= 0 ||
        params.min_kv_per_split <= 0 || !is_valid_kv_table(params.kv_table)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!is_aligned(params.q, 16U) || !is_aligned(params.out, 16U) ||
        !is_aligned(params.d_positions, alignof(int32_t)) ||
        (params.d_row_to_seq != nullptr && !is_aligned(params.d_row_to_seq, alignof(int32_t))) ||
        (params.d_kv_lens != nullptr && !is_aligned(params.d_kv_lens, alignof(int32_t)))) {
        return WARP_ERR_INVALID_ARG;
    }

    if (params.cfg.k_eq_v) {
        if (params.k_norm_w == nullptr || !is_aligned(params.k_norm_w, alignof(__nv_bfloat16)) ||
            !is_valid_rope_tab(params.rope_tab, params.cfg.head_dim)) {
            return WARP_ERR_INVALID_ARG;
        }
        if (params.rope_tab.rotary_pairs > 0 &&
            static_cast<int64_t>(params.max_kv_len) > params.rope_tab.max_positions) {
            return WARP_ERR_INVALID_ARG;
        }
    }

    const AttnSplitKvPlan plan = make_decode_split_kv_plan(params);
    if (plan.num_splits <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    if (plan.total_scratch_bytes > 0U) {
        if (params.scratch == nullptr || params.scratch_bytes < plan.total_scratch_bytes ||
            !is_aligned(params.scratch, 16U)) {
            return WARP_ERR_INVALID_ARG;
        }
    }

    if (params.cfg.head_dim == kAttnSplitDHeadDim) {
        return launch_split_d_hd512_decode(params, geom, plan, stream);
    }
    return launch_fa2_decode(params, geom, plan, stream);
}

} // namespace warp::attn
