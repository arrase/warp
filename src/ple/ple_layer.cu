#include "ple_internal.cuh"

#include "warp/checked_math.hpp"
#include "warp/kernels/quantize.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

namespace warp::ple {
namespace {

using detail::block_sum_f32;
using detail::block_sum_pair_f32;
using detail::cuda_err_to_status;
using detail::dot_f4;
using detail::is_aligned_bytes;
using detail::kPleCachedMaxHidden;
using detail::kPleConvThreads;
using detail::kPleNormThreads;
using detail::pack_f4x2_to_bf16_u4;
using detail::signed_sqrt_gate_sigmoid_f32;
using detail::silu_f32;
using detail::sum_sq_f4;
using detail::unpack_bf16_u4_to_f4x2;

// ============================================================================
// Fused Kernels (T <= kPleFusedMaxTokens): norm_key + norm_query + FP32
// signed-sqrt gate + gated_value + norm_conv in one multi-warp pass per
// (token, stream).
// ============================================================================

__device__ __forceinline__ void apply_one_plus_w_f4x2(float4& lo, float4& hi, float inv_rms,
                                                      uint4 w_bits) noexcept {
    float4 w_lo;
    float4 w_hi;
    unpack_bf16_u4_to_f4x2(w_bits, w_lo, w_hi);
    lo.x = lo.x * inv_rms * (1.0F + w_lo.x);
    lo.y = lo.y * inv_rms * (1.0F + w_lo.y);
    lo.z = lo.z * inv_rms * (1.0F + w_lo.z);
    lo.w = lo.w * inv_rms * (1.0F + w_lo.w);
    hi.x = hi.x * inv_rms * (1.0F + w_hi.x);
    hi.y = hi.y * inv_rms * (1.0F + w_hi.y);
    hi.z = hi.z * inv_rms * (1.0F + w_hi.z);
    hi.w = hi.w * inv_rms * (1.0F + w_hi.w);
}

__global__ void __launch_bounds__(kPleNormThreads) ple_fused_norm_gate_cached_kernel(
    const __nv_bfloat16* key_proj, const __nv_bfloat16* hidden_states,
    const __nv_bfloat16* value_proj, const __nv_bfloat16* norm_key_w,
    const __nv_bfloat16* norm_query_w, const __nv_bfloat16* norm_conv_w, const uint8_t* d_conv_mask,
    __nv_bfloat16* gated_value_out, __nv_bfloat16* conv_in_out, int32_t hc_count,
    int32_t hidden_size, float eps) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    const auto t = static_cast<size_t>(blockIdx.x);
    const auto s = static_cast<size_t>(blockIdx.y);
    const auto e = static_cast<size_t>(hidden_size);
    const size_t stream_off = ((t * static_cast<size_t>(hc_count)) + s) * e;
    const size_t w_off = s * e;
    const size_t val_off = t * e;

    const int vec_idx = static_cast<int>(threadIdx.x);
    const int n_vecs = hidden_size / 8;
    const bool active = vec_idx < n_vecs;

    if (d_conv_mask != nullptr && d_conv_mask[t] == 0U) {
        if (active) {
            const uint4 zero4 = make_uint4(0U, 0U, 0U, 0U);
            reinterpret_cast<uint4*>(gated_value_out + stream_off)[vec_idx] = zero4;
            reinterpret_cast<uint4*>(conv_in_out + stream_off)[vec_idx] = zero4;
        }
        return;
    }

    float4 k_lo = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    float4 k_hi = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    float4 q_lo = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    float4 q_hi = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    float ss_k = 0.0F;
    float ss_q = 0.0F;

    if (active) {
        const auto* const key_u4 = reinterpret_cast<const uint4*>(key_proj + stream_off);
        const auto* const query_u4 = reinterpret_cast<const uint4*>(hidden_states + stream_off);
        unpack_bf16_u4_to_f4x2(key_u4[vec_idx], k_lo, k_hi);
        unpack_bf16_u4_to_f4x2(query_u4[vec_idx], q_lo, q_hi);
        ss_k = sum_sq_f4(k_lo) + sum_sq_f4(k_hi);
        ss_q = sum_sq_f4(q_lo) + sum_sq_f4(q_hi);
    }

    float total_ss_k = 0.0F;
    float total_ss_q = 0.0F;
    block_sum_pair_f32<kPleNormThreads>(ss_k, ss_q, total_ss_k, total_ss_q);

    const float inv_e = 1.0F / static_cast<float>(hidden_size);
    const float inv_rms_k = 1.0F / sqrtf((total_ss_k * inv_e) + eps);
    const float inv_rms_q = 1.0F / sqrtf((total_ss_q * inv_e) + eps);

    float dot = 0.0F;
    if (active) {
        const auto* const wk_u4 = reinterpret_cast<const uint4*>(norm_key_w + w_off);
        const auto* const wq_u4 = reinterpret_cast<const uint4*>(norm_query_w + w_off);
        apply_one_plus_w_f4x2(k_lo, k_hi, inv_rms_k, wk_u4[vec_idx]);
        apply_one_plus_w_f4x2(q_lo, q_hi, inv_rms_q, wq_u4[vec_idx]);
        dot = dot_f4(k_lo, q_lo) + dot_f4(k_hi, q_hi);
    }

    const float total_dot = block_sum_f32<kPleNormThreads>(dot);
    const float gate_sig = signed_sqrt_gate_sigmoid_f32(total_dot, hidden_size);

    float4 gv_lo = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    float4 gv_hi = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    float ss_gv = 0.0F;
    if (active) {
        const auto* const v_u4 = reinterpret_cast<const uint4*>(value_proj + val_off);
        unpack_bf16_u4_to_f4x2(v_u4[vec_idx], gv_lo, gv_hi);
        gv_lo.x *= gate_sig;
        gv_lo.y *= gate_sig;
        gv_lo.z *= gate_sig;
        gv_lo.w *= gate_sig;
        gv_hi.x *= gate_sig;
        gv_hi.y *= gate_sig;
        gv_hi.z *= gate_sig;
        gv_hi.w *= gate_sig;

        auto* const gv_out_u4 = reinterpret_cast<uint4*>(gated_value_out + stream_off);
        gv_out_u4[vec_idx] = pack_f4x2_to_bf16_u4(gv_lo, gv_hi);
        ss_gv = sum_sq_f4(gv_lo) + sum_sq_f4(gv_hi);
    }

    const float total_ss_gv = block_sum_f32<kPleNormThreads>(ss_gv);
    const float inv_rms_conv = 1.0F / sqrtf((total_ss_gv * inv_e) + eps);

    if (active) {
        auto* const conv_out_u4 = reinterpret_cast<uint4*>(conv_in_out + stream_off);
        const auto* const wc_u4 = reinterpret_cast<const uint4*>(norm_conv_w + w_off);
        apply_one_plus_w_f4x2(gv_lo, gv_hi, inv_rms_conv, wc_u4[vec_idx]);
        conv_out_u4[vec_idx] = pack_f4x2_to_bf16_u4(gv_lo, gv_hi);
    }
}

__global__ void __launch_bounds__(kPleNormThreads) ple_fused_norm_gate_general_kernel(
    const __nv_bfloat16* key_proj, const __nv_bfloat16* hidden_states,
    const __nv_bfloat16* value_proj, const __nv_bfloat16* norm_key_w,
    const __nv_bfloat16* norm_query_w, const __nv_bfloat16* norm_conv_w, const uint8_t* d_conv_mask,
    __nv_bfloat16* gated_value_out, __nv_bfloat16* conv_in_out, int32_t hc_count,
    int32_t hidden_size, float eps) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    const auto t = static_cast<size_t>(blockIdx.x);
    const auto s = static_cast<size_t>(blockIdx.y);
    const auto e = static_cast<size_t>(hidden_size);
    const size_t stream_off = ((t * static_cast<size_t>(hc_count)) + s) * e;
    const size_t w_off = s * e;
    const size_t val_off = t * e;

    const __nv_bfloat16* const k_row = key_proj + stream_off;
    const __nv_bfloat16* const q_row = hidden_states + stream_off;
    const __nv_bfloat16* const v_row = value_proj + val_off;
    const __nv_bfloat16* const wk_row = norm_key_w + w_off;
    const __nv_bfloat16* const wq_row = norm_query_w + w_off;
    const __nv_bfloat16* const wc_row = norm_conv_w + w_off;
    __nv_bfloat16* const gv_row = gated_value_out + stream_off;
    __nv_bfloat16* const ci_row = conv_in_out + stream_off;

    if (d_conv_mask != nullptr && d_conv_mask[t] == 0U) {
        for (int32_t d = static_cast<int32_t>(threadIdx.x); d < hidden_size; d += kPleNormThreads) {
            gv_row[d] = __float2bfloat16_rn(0.0F);
            ci_row[d] = __float2bfloat16_rn(0.0F);
        }
        return;
    }

    float ss_k = 0.0F;
    float ss_q = 0.0F;
    for (int32_t d = static_cast<int32_t>(threadIdx.x); d < hidden_size; d += kPleNormThreads) {
        const float kv = __bfloat162float(k_row[d]);
        const float qv = __bfloat162float(q_row[d]);
        ss_k = fmaf(kv, kv, ss_k);
        ss_q = fmaf(qv, qv, ss_q);
    }

    float total_ss_k = 0.0F;
    float total_ss_q = 0.0F;
    block_sum_pair_f32<kPleNormThreads>(ss_k, ss_q, total_ss_k, total_ss_q);

    const float inv_e = 1.0F / static_cast<float>(hidden_size);
    const float inv_rms_k = 1.0F / sqrtf((total_ss_k * inv_e) + eps);
    const float inv_rms_q = 1.0F / sqrtf((total_ss_q * inv_e) + eps);

    float dot = 0.0F;
    for (int32_t d = static_cast<int32_t>(threadIdx.x); d < hidden_size; d += kPleNormThreads) {
        const float kn =
            __bfloat162float(k_row[d]) * inv_rms_k * (1.0F + __bfloat162float(wk_row[d]));
        const float qn =
            __bfloat162float(q_row[d]) * inv_rms_q * (1.0F + __bfloat162float(wq_row[d]));
        dot = fmaf(kn, qn, dot);
    }

    const float total_dot = block_sum_f32<kPleNormThreads>(dot);
    const float gate_sig = signed_sqrt_gate_sigmoid_f32(total_dot, hidden_size);

    float ss_gv = 0.0F;
    for (int32_t d = static_cast<int32_t>(threadIdx.x); d < hidden_size; d += kPleNormThreads) {
        const float gv = gate_sig * __bfloat162float(v_row[d]);
        gv_row[d] = __float2bfloat16_rn(gv);
        ss_gv = fmaf(gv, gv, ss_gv);
    }

    const float total_ss_gv = block_sum_f32<kPleNormThreads>(ss_gv);
    const float inv_rms_conv = 1.0F / sqrtf((total_ss_gv * inv_e) + eps);

    for (int32_t d = static_cast<int32_t>(threadIdx.x); d < hidden_size; d += kPleNormThreads) {
        const float gv = gate_sig * __bfloat162float(v_row[d]);
        ci_row[d] = __float2bfloat16_rn(gv * inv_rms_conv * (1.0F + __bfloat162float(wc_row[d])));
    }
}

// ============================================================================
// Split Kernels (T > kPleFusedMaxTokens): standalone grouped (1+w) RMSNorm,
// signed-sqrt gate, and residual addition chained under PdlScope.
// ============================================================================

__global__ void __launch_bounds__(kPleNormThreads)
    ple_split_grouped_rmsnorm_kernel(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                                     const uint8_t* d_conv_mask, __nv_bfloat16* out,
                                     int32_t hc_count, int32_t hidden_size, float eps) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    const auto t = static_cast<size_t>(blockIdx.x);
    const auto s = static_cast<size_t>(blockIdx.y);
    const auto e = static_cast<size_t>(hidden_size);
    const size_t stream_off = ((t * static_cast<size_t>(hc_count)) + s) * e;
    const size_t w_off = s * e;

    const __nv_bfloat16* const x_row = x + stream_off;
    const __nv_bfloat16* const w_row = weight + w_off;
    __nv_bfloat16* const out_row = out + stream_off;

    if (d_conv_mask != nullptr && d_conv_mask[t] == 0U) {
        for (int32_t d = static_cast<int32_t>(threadIdx.x); d < hidden_size; d += kPleNormThreads) {
            out_row[d] = __float2bfloat16_rn(0.0F);
        }
        return;
    }

    float ss = 0.0F;
    for (int32_t d = static_cast<int32_t>(threadIdx.x); d < hidden_size; d += kPleNormThreads) {
        const float v = __bfloat162float(x_row[d]);
        ss = fmaf(v, v, ss);
    }

    const float total_ss = block_sum_f32<kPleNormThreads>(ss);
    const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(hidden_size)) + eps);

    for (int32_t d = static_cast<int32_t>(threadIdx.x); d < hidden_size; d += kPleNormThreads) {
        const float v = __bfloat162float(x_row[d]);
        out_row[d] = __float2bfloat16_rn(v * inv_rms * (1.0F + __bfloat162float(w_row[d])));
    }
}

__global__ void __launch_bounds__(kPleNormThreads)
    ple_split_cross_gate_kernel(const __nv_bfloat16* key_normed, const __nv_bfloat16* query_normed,
                                const __nv_bfloat16* value_proj, const uint8_t* d_conv_mask,
                                __nv_bfloat16* gated_value_out, int32_t hc_count,
                                int32_t hidden_size) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    const auto t = static_cast<size_t>(blockIdx.x);
    const auto s = static_cast<size_t>(blockIdx.y);
    const auto e = static_cast<size_t>(hidden_size);
    const size_t stream_off = ((t * static_cast<size_t>(hc_count)) + s) * e;
    const size_t val_off = t * e;

    const __nv_bfloat16* const k_row = key_normed + stream_off;
    const __nv_bfloat16* const q_row = query_normed + stream_off;
    const __nv_bfloat16* const v_row = value_proj + val_off;
    __nv_bfloat16* const gv_row = gated_value_out + stream_off;

    if (d_conv_mask != nullptr && d_conv_mask[t] == 0U) {
        for (int32_t d = static_cast<int32_t>(threadIdx.x); d < hidden_size; d += kPleNormThreads) {
            gv_row[d] = __float2bfloat16_rn(0.0F);
        }
        return;
    }

    float dot = 0.0F;
    for (int32_t d = static_cast<int32_t>(threadIdx.x); d < hidden_size; d += kPleNormThreads) {
        dot = fmaf(__bfloat162float(k_row[d]), __bfloat162float(q_row[d]), dot);
    }

    const float total_dot = block_sum_f32<kPleNormThreads>(dot);
    const float gate_sig = signed_sqrt_gate_sigmoid_f32(total_dot, hidden_size);

    for (int32_t d = static_cast<int32_t>(threadIdx.x); d < hidden_size; d += kPleNormThreads) {
        gv_row[d] = __float2bfloat16_rn(gate_sig * __bfloat162float(v_row[d]));
    }
}

__global__ void __launch_bounds__(kPleConvThreads)
    ple_split_residual_add_kernel(const __nv_bfloat16* hidden_states,
                                  const __nv_bfloat16* gated_value, const __nv_bfloat16* conv_out,
                                  __nv_bfloat16* hidden_out, size_t total_elems,
                                  bool residual_add) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    const size_t idx = (static_cast<size_t>(blockIdx.x) * static_cast<size_t>(kPleConvThreads)) +
                       static_cast<size_t>(threadIdx.x);
    if (idx >= total_elems) {
        return;
    }
    float sum = __bfloat162float(gated_value[idx]) + __bfloat162float(conv_out[idx]);
    if (residual_add) {
        sum += __bfloat162float(hidden_states[idx]);
    }
    hidden_out[idx] = __float2bfloat16_rn(sum);
}

// ============================================================================
// Dilated Causal Depthwise Conv1d + SiLU (+ Fused Residual Add) & Rollback
// ============================================================================

template <bool kFuseResidual>
__global__ void __launch_bounds__(kPleConvThreads)
    ple_dilated_conv1d_k4d3_kernel(const __nv_bfloat16* conv_in, const __nv_bfloat16* conv1d_w,
                                   const __nv_bfloat16* gated_value,
                                   const __nv_bfloat16* hidden_states, __nv_bfloat16* hidden_out,
                                   __nv_bfloat16* const* d_conv_state_ptrs,
                                   __nv_bfloat16* const* d_conv_stage_ptrs,
                                   const int32_t* d_cu_seqlens, int32_t batch_size, int32_t seq_len,
                                   int32_t total_tokens, int32_t channels, bool mutate_conv_state,
                                   bool residual_add) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    const int32_t ch =
        (static_cast<int32_t>(blockIdx.x) * kPleConvThreads) + static_cast<int32_t>(threadIdx.x);
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    if (ch >= channels || b >= batch_size) {
        return;
    }

    const int32_t seq_start = (d_cu_seqlens != nullptr) ? d_cu_seqlens[b] : (b * seq_len);
    const int32_t seq_end = (d_cu_seqlens != nullptr) ? d_cu_seqlens[b + 1] : (seq_start + seq_len);
    const int32_t seg_len = seq_end - seq_start;
    if (seg_len <= 0 || seq_start < 0 || seq_end > total_tokens) {
        return;
    }

    __nv_bfloat16* const state_ptr =
        (d_conv_state_ptrs != nullptr) ? d_conv_state_ptrs[b] : nullptr;
    __nv_bfloat16* const stage_ptr =
        (!mutate_conv_state && d_conv_stage_ptrs != nullptr) ? d_conv_stage_ptrs[b] : nullptr;
    const auto ch_u = static_cast<size_t>(ch);
    const auto h_u = static_cast<size_t>(channels);

    const __nv_bfloat16* const w_row = conv1d_w + (ch_u * 4U);
    const float w0 = __bfloat162float(w_row[0]);
    const float w1 = __bfloat162float(w_row[1]);
    const float w2 = __bfloat162float(w_row[2]);
    const float w3 = __bfloat162float(w_row[3]);

    float h0 = 0.0F;
    float h1 = 0.0F;
    float h2 = 0.0F;
    float h3 = 0.0F;
    float h4 = 0.0F;
    float h5 = 0.0F;
    float h6 = 0.0F;
    float h7 = 0.0F;
    float h8 = 0.0F;
    __nv_bfloat16* const s_row = (state_ptr != nullptr) ? (state_ptr + (ch_u * 9U)) : nullptr;
    if (s_row != nullptr) {
        h0 = __bfloat162float(s_row[0]);
        h1 = __bfloat162float(s_row[1]);
        h2 = __bfloat162float(s_row[2]);
        h3 = __bfloat162float(s_row[3]);
        h4 = __bfloat162float(s_row[4]);
        h5 = __bfloat162float(s_row[5]);
        h6 = __bfloat162float(s_row[6]);
        h7 = __bfloat162float(s_row[7]);
        h8 = __bfloat162float(s_row[8]);
    }

    for (int32_t local_t = 0; local_t < seg_len; ++local_t) {
        const size_t tok_idx = (static_cast<size_t>(seq_start + local_t) * h_u) + ch_u;
        const __nv_bfloat16 x_bf16 = conv_in[tok_idx];
        const float x = __bfloat162float(x_bf16);
        const float acc = fmaf(h0, w0, fmaf(h3, w1, fmaf(h6, w2, x * w3)));
        const float c_out = silu_f32(acc);

        if constexpr (kFuseResidual) {
            float sum = __bfloat162float(gated_value[tok_idx]) + c_out;
            if (residual_add) {
                sum += __bfloat162float(hidden_states[tok_idx]);
            }
            hidden_out[tok_idx] = __float2bfloat16_rn(sum);
        } else {
            hidden_out[tok_idx] = __float2bfloat16_rn(c_out);
        }

        if (stage_ptr != nullptr && local_t < static_cast<int32_t>(kPleMaxSpecWindow)) {
            stage_ptr[(static_cast<size_t>(local_t) * h_u) + ch_u] = x_bf16;
        }

        h0 = h1;
        h1 = h2;
        h2 = h3;
        h3 = h4;
        h4 = h5;
        h5 = h6;
        h6 = h7;
        h7 = h8;
        h8 = x;
    }

    if (mutate_conv_state && s_row != nullptr) {
        s_row[0] = __float2bfloat16_rn(h0);
        s_row[1] = __float2bfloat16_rn(h1);
        s_row[2] = __float2bfloat16_rn(h2);
        s_row[3] = __float2bfloat16_rn(h3);
        s_row[4] = __float2bfloat16_rn(h4);
        s_row[5] = __float2bfloat16_rn(h5);
        s_row[6] = __float2bfloat16_rn(h6);
        s_row[7] = __float2bfloat16_rn(h7);
        s_row[8] = __float2bfloat16_rn(h8);
    }
}

template <bool kFuseResidual>
__global__ void __launch_bounds__(kPleConvThreads)
    ple_dilated_conv1d_general_kernel(const __nv_bfloat16* conv_in, const __nv_bfloat16* conv1d_w,
                                      const __nv_bfloat16* gated_value,
                                      const __nv_bfloat16* hidden_states, __nv_bfloat16* hidden_out,
                                      __nv_bfloat16* const* d_conv_state_ptrs,
                                      __nv_bfloat16* const* d_conv_stage_ptrs,
                                      const int32_t* d_cu_seqlens, int32_t batch_size,
                                      int32_t seq_len, int32_t total_tokens, int32_t channels,
                                      int32_t kernel_size, int32_t dilation, bool mutate_conv_state,
                                      bool residual_add) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    const int32_t ch =
        (static_cast<int32_t>(blockIdx.x) * kPleConvThreads) + static_cast<int32_t>(threadIdx.x);
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    if (ch >= channels || b >= batch_size) {
        return;
    }

    const int32_t seq_start = (d_cu_seqlens != nullptr) ? d_cu_seqlens[b] : (b * seq_len);
    const int32_t seq_end = (d_cu_seqlens != nullptr) ? d_cu_seqlens[b + 1] : (seq_start + seq_len);
    const int32_t seg_len = seq_end - seq_start;
    if (seg_len <= 0 || seq_start < 0 || seq_end > total_tokens) {
        return;
    }

    __nv_bfloat16* const state_ptr =
        (d_conv_state_ptrs != nullptr) ? d_conv_state_ptrs[b] : nullptr;
    __nv_bfloat16* const stage_ptr =
        (!mutate_conv_state && d_conv_stage_ptrs != nullptr) ? d_conv_stage_ptrs[b] : nullptr;
    const auto ch_u = static_cast<size_t>(ch);
    const auto h_u = static_cast<size_t>(channels);
    const int32_t state_len = (kernel_size - 1) * dilation;
    __nv_bfloat16* const s_row = (state_ptr != nullptr && state_len > 0)
                                     ? (state_ptr + (ch_u * static_cast<size_t>(state_len)))
                                     : nullptr;

    for (int32_t local_t = 0; local_t < seg_len; ++local_t) {
        float acc = 0.0F;
        for (int32_t tap = 0; tap < kernel_size; ++tap) {
            const int32_t buf_idx = (tap * dilation) + local_t;
            float v = 0.0F;
            if (buf_idx < state_len) {
                if (s_row != nullptr) {
                    v = __bfloat162float(s_row[buf_idx]);
                }
            } else {
                const int32_t src_t = seq_start + (buf_idx - state_len);
                v = __bfloat162float(conv_in[(static_cast<size_t>(src_t) * h_u) + ch_u]);
            }
            acc =
                fmaf(v, __bfloat162float(conv1d_w[(ch_u * static_cast<size_t>(kernel_size)) + tap]),
                     acc);
        }

        const float c_out = silu_f32(acc);
        const size_t tok_idx = (static_cast<size_t>(seq_start + local_t) * h_u) + ch_u;
        if constexpr (kFuseResidual) {
            float sum = __bfloat162float(gated_value[tok_idx]) + c_out;
            if (residual_add) {
                sum += __bfloat162float(hidden_states[tok_idx]);
            }
            hidden_out[tok_idx] = __float2bfloat16_rn(sum);
        } else {
            hidden_out[tok_idx] = __float2bfloat16_rn(c_out);
        }

        if (stage_ptr != nullptr && local_t < static_cast<int32_t>(kPleMaxSpecWindow)) {
            stage_ptr[(static_cast<size_t>(local_t) * h_u) + ch_u] = conv_in[tok_idx];
        }
    }

    if (mutate_conv_state && s_row != nullptr) {
        for (int32_t k = 0; k < state_len; ++k) {
            const int32_t src = seg_len + k;
            if (src < state_len) {
                s_row[k] = s_row[src];
            } else {
                const int32_t src_t = seq_start + (src - state_len);
                s_row[k] = conv_in[(static_cast<size_t>(src_t) * h_u) + ch_u];
            }
        }
    }
}

template <bool kFuseResidual>
[[nodiscard]] warp_status_t launch_ple_dilated_conv1d(
    dim3 conv_grid, dim3 conv_block, const __nv_bfloat16* conv_in, const __nv_bfloat16* conv1d_w,
    const __nv_bfloat16* gated_value, const __nv_bfloat16* hidden_states, __nv_bfloat16* hidden_out,
    __nv_bfloat16* const* d_conv_state_ptrs, __nv_bfloat16* const* d_conv_stage_ptrs,
    const int32_t* d_cu_seqlens, int32_t batch_size, int32_t seq_len, int32_t total_tokens,
    int32_t channels, int32_t kernel_size, int32_t dilation, bool mutate_conv_state,
    bool residual_add, cudaStream_t stream) noexcept {
    if (kernel_size == 4 && dilation == 3) {
        return warp::kernels::launch_pdl(ple_dilated_conv1d_k4d3_kernel<kFuseResidual>, conv_grid,
                                         conv_block, 0U, stream, conv_in, conv1d_w, gated_value,
                                         hidden_states, hidden_out, d_conv_state_ptrs,
                                         d_conv_stage_ptrs, d_cu_seqlens, batch_size, seq_len,
                                         total_tokens, channels, mutate_conv_state, residual_add);
    }
    return warp::kernels::launch_pdl(
        ple_dilated_conv1d_general_kernel<kFuseResidual>, conv_grid, conv_block, 0U, stream,
        conv_in, conv1d_w, gated_value, hidden_states, hidden_out, d_conv_state_ptrs,
        d_conv_stage_ptrs, d_cu_seqlens, batch_size, seq_len, total_tokens, channels, kernel_size,
        dilation, mutate_conv_state, residual_add);
}

__global__ void __launch_bounds__(kPleConvThreads)
    ple_conv_commit_rollback_kernel(__nv_bfloat16* d_conv_state,
                                    const __nv_bfloat16* d_staged_inputs, const int32_t* d_slot_ids,
                                    const int32_t* d_accept_counts, int32_t batch_size,
                                    int32_t max_slots, int32_t max_spec_steps, int32_t channels,
                                    int32_t state_len) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    const int32_t ch =
        (static_cast<int32_t>(blockIdx.x) * kPleConvThreads) + static_cast<int32_t>(threadIdx.x);
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    if (ch >= channels || b >= batch_size) {
        return;
    }

    const int32_t slot = (d_slot_ids != nullptr) ? d_slot_ids[b] : b;
    if (slot < 0 || slot >= max_slots) {
        return;
    }

    int32_t n_keep = d_accept_counts[b];
    if (n_keep <= 0) {
        return;
    }
    if (n_keep > max_spec_steps) {
        n_keep = max_spec_steps;
    }

    const auto slot_u = static_cast<size_t>(slot);
    const auto h_u = static_cast<size_t>(channels);
    const auto ch_u = static_cast<size_t>(ch);
    const auto state_u = static_cast<size_t>(state_len);
    const auto spec_u = static_cast<size_t>(max_spec_steps);

    __nv_bfloat16* const s_row = d_conv_state + (((slot_u * h_u) + ch_u) * state_u);
    const __nv_bfloat16* const slot_staged = d_staged_inputs + (slot_u * spec_u * h_u);

    for (int32_t k = 0; k < state_len; ++k) {
        const int32_t src = n_keep + k;
        if (src < state_len) {
            s_row[k] = s_row[src];
        } else {
            const int32_t step = src - state_len;
            s_row[k] = slot_staged[(static_cast<size_t>(step) * h_u) + ch_u];
        }
    }
}

// ============================================================================
// Host Dispatch Helpers
// ============================================================================

[[nodiscard]] CublasLtAlgoKey resolve_proj_key(const CublasLtExecutor& executor,
                                               const CublasLtPipelineState& pipeline,
                                               CublasLtPrecision precision, uint64_t n, uint64_t k,
                                               int32_t total_tokens) noexcept {
    CublasLtAlgoKey key{
        .precision = precision,
        .n = n,
        .k = k,
        .regime = (total_tokens <= static_cast<int32_t>(kPleMaxSpecWindow))
                      ? CublasLtRegime::Decode
                      : CublasLtRegime::Prefill,
        .output_dtype = CublasLtOutputDtype::BF16,
        .output_layout = CublasLtOutputLayout::RowMajor,
        .pointer_mode = CublasLtPointerMode::Host,
        .sm_count_target = pipeline.sm_count_target(),
    };
    if (!executor.cache().contains(key)) {
        CublasLtAlgoKey alt = key;
        alt.regime = (key.regime == CublasLtRegime::Decode) ? CublasLtRegime::Prefill
                                                            : CublasLtRegime::Decode;
        if (executor.cache().contains(alt)) {
            key = alt;
        }
    }
    return key;
}

[[nodiscard]] warp_status_t run_ple_projections(const PleLayerParams& params,
                                                const PleScratchPlan& plan, std::byte* scratch_base,
                                                const __nv_bfloat16*& out_key_ptr,
                                                const __nv_bfloat16*& out_val_ptr,
                                                cudaStream_t stream) noexcept {
    const bool need_key = (params.d_key_proj_out == nullptr);
    const bool need_val = (params.d_value_proj_out == nullptr);
    out_key_ptr = params.d_key_proj_out;
    out_val_ptr = params.d_value_proj_out;

    if (!need_key && !need_val) {
        return WARP_OK;
    }

    if (params.cublas_executor == nullptr || params.cublas_pipeline == nullptr ||
        !params.cublas_pipeline->valid()) {
        return WARP_ERR_INVALID_ARG;
    }

    const CublasLtPrecision prec = params.weights.proj_precision;
    if (prec != CublasLtPrecision::BF16 && prec != CublasLtPrecision::FP8 &&
        prec != CublasLtPrecision::MXFP8) {
        return WARP_ERR_INVALID_ARG;
    }

    const bool need_dequant = (params.d_ple_embeddings == nullptr);
    uint64_t dequant_rows = 0ULL;
    const __nv_bfloat16* emb_ptr = params.d_ple_embeddings;
    if (need_dequant) {
        if (params.d_packed_rows == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }
        dequant_rows = static_cast<uint64_t>(params.total_tokens) *
                       static_cast<uint64_t>(ple_ngram_heads(params.cfg));
        if (dequant_rows == 0ULL ||
            dequant_rows > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
            return WARP_ERR_INVALID_ARG;
        }
        emb_ptr = reinterpret_cast<const __nv_bfloat16*>(scratch_base + plan.ple_embeddings_offset);
    }

    const auto rows_i64 = static_cast<int64_t>(params.total_tokens);
    const auto k_u64 = static_cast<uint64_t>(params.cfg.ple_embed_dim);
    const auto hc_hidden_u64 =
        static_cast<uint64_t>(params.cfg.hc_count) * static_cast<uint64_t>(params.cfg.hidden_size);
    const auto hidden_u64 = static_cast<uint64_t>(params.cfg.hidden_size);

    const std::byte* act_ptr = reinterpret_cast<const std::byte*>(emb_ptr);
    const std::byte* act_scales = nullptr;
    size_t quant_codes_off = 0U;
    size_t quant_scales_off = 0U;
    size_t fp8_amax_off = 0U;

    // Validate activation quantization scratch bounds before any GPU launch.
    if (prec == CublasLtPrecision::FP8 || prec == CublasLtPrecision::MXFP8) {
        if (!is_aligned_bytes(emb_ptr, 16U)) {
            return WARP_ERR_INVALID_ARG;
        }
        size_t cursor = plan.query_normed_offset;
        size_t codes_raw = 0U;
        size_t codes_aligned = 0U;
        if (!checked_mul(static_cast<size_t>(params.total_tokens),
                         static_cast<size_t>(params.cfg.ple_embed_dim), codes_raw) ||
            !checked_align_up_pow2(codes_raw, kPleScratchAlignBytes, codes_aligned)) {
            return WARP_ERR_INVALID_ARG;
        }
        quant_codes_off = cursor;
        if (!checked_add(cursor, codes_aligned, cursor)) {
            return WARP_ERR_INVALID_ARG;
        }
        quant_scales_off = cursor;

        if (prec == CublasLtPrecision::FP8) {
            size_t end_off = 0U;
            if (!checked_add(cursor, kPleScratchAlignBytes, fp8_amax_off) ||
                !checked_add(fp8_amax_off, warp::kernels::kActAmaxScratchBytes, end_off) ||
                end_off > params.scratch_bytes) {
                return WARP_ERR_INVALID_ARG;
            }
        } else {
            const size_t scales_raw =
                warp::kernels::mxfp8_scale_buffer_bytes(rows_i64, static_cast<int64_t>(k_u64));
            size_t scales_aligned = 0U;
            size_t end_off = 0U;
            if (scales_raw == 0U ||
                !checked_align_up_pow2(scales_raw, kPleScratchAlignBytes, scales_aligned) ||
                !checked_add(cursor, scales_aligned, end_off) || end_off > params.scratch_bytes) {
                return WARP_ERR_INVALID_ARG;
            }
        }
        act_ptr = scratch_base + quant_codes_off;
        act_scales = scratch_base + quant_scales_off;
    }

    // Validate both key_proj and value_proj weights, scales, cached algos, and cuBLASLt operand
    // preconditions up front BEFORE launching dequant, quantization, or key_proj onto stream.
    struct PreparedProj {
        CublasLtAlgoKey key{};
        CublasLtOperands ops{};
    };
    const auto prepare_one_proj = [&](uint64_t n, const __nv_bfloat16* w_bf16, const void* w_q,
                                      const void* w_scale, std::byte* out_bytes,
                                      PreparedProj& out_proj) noexcept -> warp_status_t {
        const std::byte* w_ptr = (prec == CublasLtPrecision::BF16)
                                     ? reinterpret_cast<const std::byte*>(w_bf16)
                                     : static_cast<const std::byte*>(w_q);
        const std::byte* ws_ptr =
            (prec == CublasLtPrecision::BF16) ? nullptr : static_cast<const std::byte*>(w_scale);
        if (w_ptr == nullptr || (prec == CublasLtPrecision::MXFP8 && ws_ptr == nullptr)) {
            return WARP_ERR_INVALID_ARG;
        }
        const CublasLtAlgoKey key = resolve_proj_key(
            *params.cublas_executor, *params.cublas_pipeline, prec, n, k_u64, params.total_tokens);
        const std::optional<CublasLtAlgoEntry> entry = params.cublas_executor->cache().find(key);
        if (!entry.has_value()) {
            return WARP_ERR_INVALID_ARG;
        }
        const CublasLtOperands ops{
            .m = static_cast<uint64_t>(params.total_tokens),
            .weight = w_ptr,
            .activation = act_ptr,
            .output = out_bytes,
            .residual = nullptr,
            .weight_scales = ws_ptr,
            .activation_scales = act_scales,
            .alpha = 1.0F,
            .beta = 0.0F,
        };
        if (const warp_status_t val_st = validate_cublaslt_operands(
                key, ops, params.cublas_pipeline->workspace(),
                params.cublas_pipeline->workspace_bytes(), entry->required_workspace_bytes);
            val_st != WARP_OK) {
            return val_st;
        }
        out_proj.key = key;
        out_proj.ops = ops;
        return WARP_OK;
    };

    PreparedProj key_proj{};
    std::byte* const key_out = scratch_base + plan.key_proj_offset;
    if (need_key) {
        if (const warp_status_t st = prepare_one_proj(
                hc_hidden_u64, params.weights.key_proj_bf16, params.weights.key_proj_q,
                params.weights.key_proj_scale, key_out, key_proj);
            st != WARP_OK) {
            return st;
        }
    }

    PreparedProj val_proj{};
    std::byte* const val_out = scratch_base + plan.value_proj_offset;
    if (need_val) {
        if (const warp_status_t st = prepare_one_proj(
                hidden_u64, params.weights.value_proj_bf16, params.weights.value_proj_q,
                params.weights.value_proj_scale, val_out, val_proj);
            st != WARP_OK) {
            return st;
        }
    }

    if (need_dequant) {
        auto* const deq_dst =
            reinterpret_cast<__nv_bfloat16*>(scratch_base + plan.ple_embeddings_offset);
        if (const warp_status_t deq_st = ple_dequant_iq4_nl_row(
                PleDequantParams{
                    .d_packed_rows = params.d_packed_rows,
                    .d_out_bf16 = deq_dst,
                    .num_rows = static_cast<uint32_t>(dequant_rows),
                },
                stream);
            deq_st != WARP_OK) {
            return deq_st;
        }
    }

    if (prec == CublasLtPrecision::FP8) {
        auto* const d_codes = reinterpret_cast<uint8_t*>(scratch_base + quant_codes_off);
        auto* const d_scale = reinterpret_cast<float*>(scratch_base + quant_scales_off);
        void* const d_amax = scratch_base + fp8_amax_off;
        if (const warp_status_t q_st = warp::kernels::act_fp8_bf16(
                emb_ptr, d_codes, d_scale, rows_i64, static_cast<int64_t>(k_u64), d_amax,
                warp::kernels::kActAmaxScratchBytes, stream);
            q_st != WARP_OK) {
            return q_st;
        }
    } else if (prec == CublasLtPrecision::MXFP8) {
        auto* const d_codes = reinterpret_cast<uint8_t*>(scratch_base + quant_codes_off);
        auto* const d_scales = reinterpret_cast<uint8_t*>(scratch_base + quant_scales_off);
        if (const warp_status_t q_st = warp::kernels::act_mxfp8_g32_bf16(
                emb_ptr, d_codes, d_scales, rows_i64, static_cast<int64_t>(k_u64), stream);
            q_st != WARP_OK) {
            return q_st;
        }
    }

    if (need_key) {
        if (const warp_status_t st = params.cublas_executor->execute(
                *params.cublas_pipeline, key_proj.key, key_proj.ops, stream);
            st != WARP_OK) {
            return st;
        }
        out_key_ptr = reinterpret_cast<const __nv_bfloat16*>(key_out);
    }

    if (need_val) {
        if (const warp_status_t st = params.cublas_executor->execute(
                *params.cublas_pipeline, val_proj.key, val_proj.ops, stream);
            st != WARP_OK) {
            return st;
        }
        out_val_ptr = reinterpret_cast<const __nv_bfloat16*>(val_out);
    }

    return WARP_OK;
}

[[nodiscard]] warp_status_t dispatch_ple_body(const PleLayerParams& params,
                                              const PleScratchPlan& plan, std::byte* scratch_base,
                                              const __nv_bfloat16* key_ptr,
                                              const __nv_bfloat16* val_ptr,
                                              cudaStream_t stream) noexcept {
    const __nv_bfloat16* const hidden_in = params.d_hidden_states;
    __nv_bfloat16* const hidden_out = params.d_hidden_out;
    auto* const gated_val =
        reinterpret_cast<__nv_bfloat16*>(scratch_base + plan.gated_value_offset);
    auto* const conv_in = reinterpret_cast<__nv_bfloat16*>(scratch_base + plan.conv_in_offset);

    const auto hc_count = static_cast<int32_t>(params.cfg.hc_count);
    const auto hidden_size = static_cast<int32_t>(params.cfg.hidden_size);
    const auto channels = static_cast<int32_t>(params.cfg.hc_count * params.cfg.hidden_size);
    const auto kernel_size = static_cast<int32_t>(params.cfg.ple_conv_kernel_size);
    const auto dilation = static_cast<int32_t>(params.cfg.ngram_size);

    const dim3 norm_grid(static_cast<uint32_t>(params.total_tokens), params.cfg.hc_count);
    const dim3 norm_block(static_cast<uint32_t>(kPleNormThreads));
    const auto ch_blocks =
        static_cast<uint32_t>((channels + kPleConvThreads - 1) / kPleConvThreads);
    const dim3 conv_grid(ch_blocks, static_cast<uint32_t>(params.batch_size));
    const dim3 conv_block(static_cast<uint32_t>(kPleConvThreads));

    if (params.total_tokens <= kPleFusedMaxTokens) {
        const bool cached_ok = (hidden_size <= kPleCachedMaxHidden) && ((hidden_size % 8) == 0) &&
                               is_aligned_bytes(key_ptr, 16U) && is_aligned_bytes(hidden_in, 16U) &&
                               is_aligned_bytes(val_ptr, 16U) &&
                               is_aligned_bytes(params.weights.norm_key_w, 16U) &&
                               is_aligned_bytes(params.weights.norm_query_w, 16U) &&
                               is_aligned_bytes(params.weights.norm_conv_w, 16U) &&
                               is_aligned_bytes(gated_val, 16U) && is_aligned_bytes(conv_in, 16U);

        const warp_status_t ng_st =
            cached_ok
                ? warp::kernels::launch_pdl(
                      ple_fused_norm_gate_cached_kernel, norm_grid, norm_block, 0U, stream, key_ptr,
                      hidden_in, val_ptr, params.weights.norm_key_w, params.weights.norm_query_w,
                      params.weights.norm_conv_w, params.d_conv_mask, gated_val, conv_in, hc_count,
                      hidden_size, params.cfg.rms_norm_eps)
                : warp::kernels::launch_pdl(
                      ple_fused_norm_gate_general_kernel, norm_grid, norm_block, 0U, stream,
                      key_ptr, hidden_in, val_ptr, params.weights.norm_key_w,
                      params.weights.norm_query_w, params.weights.norm_conv_w, params.d_conv_mask,
                      gated_val, conv_in, hc_count, hidden_size, params.cfg.rms_norm_eps);
        if (ng_st != WARP_OK) {
            return ng_st;
        }

        return launch_ple_dilated_conv1d<true>(
            conv_grid, conv_block, conv_in, params.weights.conv1d_w, gated_val, hidden_in,
            hidden_out, params.d_conv_state_ptrs, params.d_conv_stage_ptrs, params.d_cu_seqlens,
            params.batch_size, params.seq_len, params.total_tokens, channels, kernel_size, dilation,
            params.mutate_conv_state, params.residual_add, stream);
    }

    // Split path (T > kPleFusedMaxTokens): standalone kernels chained under PdlScope.
    auto* const key_normed = reinterpret_cast<__nv_bfloat16*>(scratch_base + plan.key_proj_offset);
    auto* const query_normed =
        reinterpret_cast<__nv_bfloat16*>(scratch_base + plan.query_normed_offset);

    if (const warp_status_t st = warp::kernels::launch_pdl(
            ple_split_grouped_rmsnorm_kernel, norm_grid, norm_block, 0U, stream, key_ptr,
            params.weights.norm_key_w, static_cast<const uint8_t*>(nullptr), key_normed, hc_count,
            hidden_size, params.cfg.rms_norm_eps);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = warp::kernels::launch_pdl(
            ple_split_grouped_rmsnorm_kernel, norm_grid, norm_block, 0U, stream, hidden_in,
            params.weights.norm_query_w, static_cast<const uint8_t*>(nullptr), query_normed,
            hc_count, hidden_size, params.cfg.rms_norm_eps);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = warp::kernels::launch_pdl(
            ple_split_cross_gate_kernel, norm_grid, norm_block, 0U, stream, key_normed,
            query_normed, val_ptr, params.d_conv_mask, gated_val, hc_count, hidden_size);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = warp::kernels::launch_pdl(
            ple_split_grouped_rmsnorm_kernel, norm_grid, norm_block, 0U, stream, gated_val,
            params.weights.norm_conv_w, params.d_conv_mask, conv_in, hc_count, hidden_size,
            params.cfg.rms_norm_eps);
        st != WARP_OK) {
        return st;
    }

    // query_normed is no longer live after cross_gate; reuse its slice for standalone conv_out.
    __nv_bfloat16* const conv_out = query_normed;
    if (const warp_status_t st = launch_ple_dilated_conv1d<false>(
            conv_grid, conv_block, conv_in, params.weights.conv1d_w, nullptr, nullptr, conv_out,
            params.d_conv_state_ptrs, params.d_conv_stage_ptrs, params.d_cu_seqlens,
            params.batch_size, params.seq_len, params.total_tokens, channels, kernel_size, dilation,
            params.mutate_conv_state, false, stream);
        st != WARP_OK) {
        return st;
    }

    const size_t total_elems =
        static_cast<size_t>(params.total_tokens) * static_cast<size_t>(channels);
    const uint64_t add_blocks = (total_elems + static_cast<size_t>(kPleConvThreads) - 1U) /
                                static_cast<size_t>(kPleConvThreads);
    if (add_blocks == 0ULL ||
        add_blocks > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return WARP_ERR_INVALID_ARG;
    }
    return warp::kernels::launch_pdl(
        ple_split_residual_add_kernel, dim3(static_cast<uint32_t>(add_blocks)), conv_block, 0U,
        stream, hidden_in, gated_val, conv_out, hidden_out, total_elems, params.residual_add);
}

} // namespace

warp_status_t ple_prepare(const PleConfig& cfg) noexcept {
    if (const warp_status_t st = validate_ple_config(cfg); st != WARP_OK) {
        return st;
    }
    if (const warp_status_t deq_st = detail::ple_dequant_prepare(); deq_st != WARP_OK) {
        return deq_st;
    }
    // Pre-load all PLE layer kernels so CUDA lazy module loading never triggers an implicit
    // context sync behind an in-flight pre-layers.1 sync poll.
    const void* const kLayerKernels[] = {
        reinterpret_cast<const void*>(ple_fused_norm_gate_cached_kernel),
        reinterpret_cast<const void*>(ple_fused_norm_gate_general_kernel),
        reinterpret_cast<const void*>(ple_split_grouped_rmsnorm_kernel),
        reinterpret_cast<const void*>(ple_split_cross_gate_kernel),
        reinterpret_cast<const void*>(ple_split_residual_add_kernel),
        reinterpret_cast<const void*>(ple_dilated_conv1d_k4d3_kernel<true>),
        reinterpret_cast<const void*>(ple_dilated_conv1d_k4d3_kernel<false>),
        reinterpret_cast<const void*>(ple_dilated_conv1d_general_kernel<true>),
        reinterpret_cast<const void*>(ple_dilated_conv1d_general_kernel<false>),
        reinterpret_cast<const void*>(ple_conv_commit_rollback_kernel),
    };
    for (const void* fn : kLayerKernels) {
        cudaFuncAttributes attr{};
        if (const cudaError_t err = cudaFuncGetAttributes(&attr, fn); err != cudaSuccess) {
            return cuda_err_to_status(err);
        }
    }
    return detail::ple_sync_prepare();
}

warp_status_t ple_layer_forward(const PleLayerParams& params, cudaStream_t stream) noexcept {
    if (validate_ple_config(params.cfg) != WARP_OK) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.d_hidden_states == nullptr || params.d_hidden_out == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.batch_size <= 0 || params.total_tokens <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.d_cu_seqlens == nullptr) {
        if (params.seq_len <= 0 ||
            (static_cast<int64_t>(params.batch_size) * static_cast<int64_t>(params.seq_len)) !=
                static_cast<int64_t>(params.total_tokens)) {
            return WARP_ERR_INVALID_ARG;
        }
        if (!params.mutate_conv_state && params.d_conv_stage_ptrs != nullptr &&
            params.seq_len > static_cast<int32_t>(kPleMaxSpecWindow)) {
            return WARP_ERR_INVALID_ARG;
        }
    }
    if (params.weights.norm_key_w == nullptr || params.weights.norm_query_w == nullptr ||
        params.weights.norm_conv_w == nullptr || params.weights.conv1d_w == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }

    uint64_t channels_u64 = 0ULL;
    if (!checked_mul(static_cast<uint64_t>(params.cfg.hc_count),
                     static_cast<uint64_t>(params.cfg.hidden_size), channels_u64) ||
        channels_u64 > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return WARP_ERR_INVALID_ARG;
    }

    PleScratchPlan plan{};
    if (const warp_status_t plan_st =
            compute_ple_scratch_plan(params.cfg, static_cast<uint32_t>(params.total_tokens), plan);
        plan_st != WARP_OK) {
        return plan_st;
    }
    if (params.d_scratch == nullptr || params.scratch_bytes < plan.total_bytes ||
        !is_aligned_bytes(params.d_scratch, kPleScratchAlignBytes)) {
        return WARP_ERR_INVALID_ARG;
    }

    auto* const scratch_base = static_cast<std::byte*>(params.d_scratch);
    const __nv_bfloat16* key_ptr = nullptr;
    const __nv_bfloat16* val_ptr = nullptr;
    if (const warp_status_t proj_st =
            run_ple_projections(params, plan, scratch_base, key_ptr, val_ptr, stream);
        proj_st != WARP_OK) {
        return proj_st;
    }

    return dispatch_ple_body(params, plan, scratch_base, key_ptr, val_ptr, stream);
}

warp_status_t ple_conv_snapshot(const __nv_bfloat16* d_slot_conv_state, __nv_bfloat16* dst_snapshot,
                                const PleConfig& cfg, cudaStream_t stream) noexcept {
    if (d_slot_conv_state == nullptr || dst_snapshot == nullptr ||
        validate_ple_config(cfg) != WARP_OK) {
        return WARP_ERR_INVALID_ARG;
    }
    const uint64_t slot_bytes = compute_ple_conv_state_bytes(cfg, 1U);
    if (slot_bytes == 0ULL) {
        return WARP_ERR_INVALID_ARG;
    }
    const cudaError_t err =
        cudaMemcpyAsync(dst_snapshot, d_slot_conv_state, static_cast<size_t>(slot_bytes),
                        cudaMemcpyDefault, stream);
    if (err != cudaSuccess) {
        return cuda_err_to_status(err);
    }
    warp::pdl_mark_plain_boundary();
    return WARP_OK;
}

warp_status_t ple_conv_restore(const __nv_bfloat16* src_snapshot, __nv_bfloat16* d_slot_conv_state,
                               const PleConfig& cfg, cudaStream_t stream) noexcept {
    if (src_snapshot == nullptr || d_slot_conv_state == nullptr ||
        validate_ple_config(cfg) != WARP_OK) {
        return WARP_ERR_INVALID_ARG;
    }
    const uint64_t slot_bytes = compute_ple_conv_state_bytes(cfg, 1U);
    if (slot_bytes == 0ULL) {
        return WARP_ERR_INVALID_ARG;
    }
    const cudaError_t err =
        cudaMemcpyAsync(d_slot_conv_state, src_snapshot, static_cast<size_t>(slot_bytes),
                        cudaMemcpyDefault, stream);
    if (err != cudaSuccess) {
        return cuda_err_to_status(err);
    }
    warp::pdl_mark_plain_boundary();
    return WARP_OK;
}

warp_status_t ple_conv_commit_or_rollback(const PleConvRollbackParams& params,
                                          cudaStream_t stream) noexcept {
    if (validate_ple_config(params.cfg) != WARP_OK) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.d_conv_state == nullptr || params.d_staged_inputs == nullptr ||
        params.d_accept_counts == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.batch_size <= 0 || params.max_slots <= 0 || params.batch_size > params.max_slots ||
        params.max_spec_steps <= 0 ||
        params.max_spec_steps > static_cast<int32_t>(kPleMaxSpecWindow)) {
        return WARP_ERR_INVALID_ARG;
    }

    uint64_t channels_u64 = 0ULL;
    if (!checked_mul(static_cast<uint64_t>(params.cfg.hc_count),
                     static_cast<uint64_t>(params.cfg.hidden_size), channels_u64) ||
        channels_u64 > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return WARP_ERR_INVALID_ARG;
    }

    const uint32_t state_len = short_conv_state_len(params.cfg);
    if (state_len == 0U) {
        return WARP_OK;
    }

    const auto channels = static_cast<int32_t>(channels_u64);
    const auto ch_blocks =
        static_cast<uint32_t>((channels + kPleConvThreads - 1) / kPleConvThreads);
    const dim3 grid(ch_blocks, static_cast<uint32_t>(params.batch_size));
    const dim3 block(static_cast<uint32_t>(kPleConvThreads));

    return warp::kernels::launch_pdl(
        ple_conv_commit_rollback_kernel, grid, block, 0U, stream, params.d_conv_state,
        params.d_staged_inputs, params.d_slot_ids, params.d_accept_counts, params.batch_size,
        params.max_slots, params.max_spec_steps, channels, static_cast<int32_t>(state_len));
}

} // namespace warp::ple
