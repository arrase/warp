#include "usm_conformer/usm_conformer.hpp"

#include "warp/kernels/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace warp::encoders::usm_conformer::detail {
namespace {

inline constexpr int kBlockThreads128 = 128;
inline constexpr int kBlockThreads256 = 256;
inline constexpr int kWarpsPerBlock128 = 4;
inline constexpr uint32_t kMaxGridX = 65535U;
inline constexpr int kSscpFreqIn = 128;
inline constexpr int kSscpFreq1 = 64;
inline constexpr int kSscpFreq2 = 32;
inline constexpr int kSscpC0 = 128;
inline constexpr int kSscpC1 = 32;
inline constexpr int kHiddenSize = 1024;
inline constexpr int kLconvKernel = 5;

[[nodiscard]] bool is_aligned_16(const void* ptr) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & 15U) == 0U;
}

__device__ __forceinline__ float clamp_preserve_nan(float x, float lo, float hi) noexcept {
    if (x < lo) {
        return lo;
    }
    if (x > hi) {
        return hi;
    }
    return x;
}

__device__ __forceinline__ float silu_f32(float x) noexcept {
    return x / (1.0F + expf(-x));
}

__device__ __forceinline__ float2 bf16x2_bits_to_f32x2(uint32_t bits) noexcept {
    __nv_bfloat162 pair;
    memcpy(&pair, &bits, sizeof(pair));
    return __bfloat1622float2(pair);
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_bits(float a, float b) noexcept {
    const __nv_bfloat162 pair = __floats2bfloat162_rn(a, b);
    uint32_t bits = 0U;
    memcpy(&bits, &pair, sizeof(bits));
    return bits;
}

__device__ __forceinline__ float dot_bf16x8(uint4 a, uint4 b) noexcept {
    const float2 a0 = bf16x2_bits_to_f32x2(a.x);
    const float2 b0 = bf16x2_bits_to_f32x2(b.x);
    const float2 a1 = bf16x2_bits_to_f32x2(a.y);
    const float2 b1 = bf16x2_bits_to_f32x2(b.y);
    const float2 a2 = bf16x2_bits_to_f32x2(a.z);
    const float2 b2 = bf16x2_bits_to_f32x2(b.z);
    const float2 a3 = bf16x2_bits_to_f32x2(a.w);
    const float2 b3 = bf16x2_bits_to_f32x2(b.w);
    float s = fmaf(a0.x, b0.x, a0.y * b0.y);
    s = fmaf(a1.x, b1.x, fmaf(a1.y, b1.y, s));
    s = fmaf(a2.x, b2.x, fmaf(a2.y, b2.y, s));
    return fmaf(a3.x, b3.x, fmaf(a3.y, b3.y, s));
}

__device__ __forceinline__ uint32_t clamp_silu_clamp_pair(uint32_t bits, float in_lo, float in_hi,
                                                          float out_lo, float out_hi) noexcept {
    const float2 v = bf16x2_bits_to_f32x2(bits);
    const float x0 = clamp_preserve_nan(v.x, in_lo, in_hi);
    const float x1 = clamp_preserve_nan(v.y, in_lo, in_hi);
    const float s0 = __bfloat162float(__float2bfloat16_rn(silu_f32(x0)));
    const float s1 = __bfloat162float(__float2bfloat16_rn(silu_f32(x1)));
    return f32x2_to_bf16x2_bits(clamp_preserve_nan(s0, out_lo, out_hi),
                                clamp_preserve_nan(s1, out_lo, out_hi));
}

__device__ __forceinline__ float warp_sum(float v) noexcept {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFU, v, offset);
    }
    return v;
}

__device__ __forceinline__ float block_sum_128(float v) noexcept {
    __shared__ float warp_sums[kWarpsPerBlock128];

    v = warp_sum(v);
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int warp = static_cast<int>(threadIdx.x >> 5U);
    if (lane == 0) {
        warp_sums[warp] = v;
    }
    __syncthreads();

    if (threadIdx.x == 0U) {
        warp_sums[0] = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
    }
    __syncthreads();
    const float total = warp_sums[0];
    __syncthreads();
    return total;
}

// 1. SSCP Stage 0: f32->bf16 + Conv2d(1 -> 128, k=3x3, s=2x2, p=1) + FP32 LayerNorm(128) + ReLU.
//    Output layout: NHWC [total_t1, 64, 128] BF16.
__global__ void __launch_bounds__(kBlockThreads128)
    conformer_sscp_layer0_bf16_kernel(const float* d_mel_f32, const AudioClipDesc* d_clips,
                                      int num_clips, const __nv_bfloat16* d_conv0_w,
                                      const __nv_bfloat16* d_norm0_w, __nv_bfloat16* d_out_nhwc,
                                      float eps) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    __shared__ float s_patch[9];

    const int t1_global = static_cast<int>(blockIdx.x);
    const int f1 = static_cast<int>(blockIdx.y);
    const int oc = static_cast<int>(threadIdx.x);

    int clip_idx = 0;
    for (int i = 0; i < num_clips; ++i) {
        if (t1_global < (d_clips[i].t1_offset + d_clips[i].t1_frames)) {
            clip_idx = i;
            break;
        }
    }
    const AudioClipDesc clip = d_clips[clip_idx];
    const int t1_local = t1_global - clip.t1_offset;

    if (oc < 9) {
        const int ky = oc / 3;
        const int kx = oc - (ky * 3);
        const int in_t = (t1_local * 2) - 1 + ky;
        const int in_f = (f1 * 2) - 1 + kx;
        float val = 0.0F;
        if (in_t >= 0 && in_t < clip.mel_frames && in_f >= 0 && in_f < kSscpFreqIn) {
            const size_t src_idx =
                (static_cast<size_t>(clip.mel_offset + in_t) * kSscpFreqIn) + in_f;
            val = __bfloat162float(__float2bfloat16_rn(d_mel_f32[src_idx]));
        }
        s_patch[oc] = val;
    }
    __syncthreads();

    const __nv_bfloat16* const w_row = d_conv0_w + (static_cast<size_t>(oc) * 9U);
    float acc = 0.0F;
#pragma unroll
    for (int k = 0; k < 9; ++k) {
        acc = fmaf(s_patch[k], __bfloat162float(w_row[k]), acc);
    }

    const float v = __bfloat162float(__float2bfloat16_rn(acc));
    const float mean = block_sum_128(v) * (1.0F / static_cast<float>(kSscpC0));
    const float diff = v - mean;
    const float var = block_sum_128(diff * diff) * (1.0F / static_cast<float>(kSscpC0));
    const float inv_std = 1.0F / sqrtf(var + eps);
    const float normed =
        __bfloat162float(__float2bfloat16_rn((diff * inv_std) * __bfloat162float(d_norm0_w[oc])));
    const size_t dst_idx =
        (((static_cast<size_t>(t1_global) * kSscpFreq1) + static_cast<size_t>(f1)) * kSscpC0) +
        static_cast<size_t>(oc);
    d_out_nhwc[dst_idx] = __float2bfloat16_rn((normed > 0.0F) ? normed : 0.0F);
}

// 2. SSCP Stage 1: Conv2d(128 -> 32, k=3x3, s=2x2, p=1) + FP32 LayerNorm(32) + ReLU.
//    Writes directly into NHWC [total_t2, 32, 32] == [total_t2, 1024] row-major BF16.
__global__ void __launch_bounds__(kBlockThreads128)
    conformer_sscp_layer1_bf16_kernel(const __nv_bfloat16* d_l0_nhwc, const AudioClipDesc* d_clips,
                                      int num_clips, const __nv_bfloat16* d_conv1_w,
                                      const __nv_bfloat16* d_norm1_w, __nv_bfloat16* d_out_flat,
                                      float eps) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    alignas(16) __shared__ __nv_bfloat16 s_in[kSscpC0 * 9];
    __shared__ float s_out[kSscpC1];

    const int t2_global = static_cast<int>(blockIdx.x);
    const int f2 = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);

    int clip_idx = 0;
    for (int i = 0; i < num_clips; ++i) {
        if (t2_global < (d_clips[i].t2_offset + d_clips[i].t2_frames)) {
            clip_idx = i;
            break;
        }
    }
    const AudioClipDesc clip = d_clips[clip_idx];
    const int t2_local = t2_global - clip.t2_offset;

    // Coalesced load of the 3x3 spatial patch into s_in[ic * 9 + k] matching conv1_w[oc, ic, k].
    const __nv_bfloat16 zero_bf16 = __float2bfloat16_rn(0.0F);
#pragma unroll
    for (int k = 0; k < 9; ++k) {
        const int ky = k / 3;
        const int kx = k - (ky * 3);
        const int in_t = (t2_local * 2) - 1 + ky;
        const int in_f = (f2 * 2) - 1 + kx;
        __nv_bfloat16 v = zero_bf16;
        if (in_t >= 0 && in_t < clip.t1_frames && in_f >= 0 && in_f < kSscpFreq1) {
            const size_t src_idx =
                (((static_cast<size_t>(clip.t1_offset + in_t) * kSscpFreq1) + in_f) * kSscpC0) +
                static_cast<size_t>(tid);
            v = d_l0_nhwc[src_idx];
        }
        s_in[(tid * 9) + k] = v;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const auto* const in_u4 = reinterpret_cast<const uint4*>(s_in);
    constexpr int kVecsPerOc = (kSscpC0 * 9) / 8; // 144 uint4s = 1152 BF16s

    for (int oc = warp; oc < kSscpC1; oc += kWarpsPerBlock128) {
        const auto* const w_u4 =
            reinterpret_cast<const uint4*>(d_conv1_w + (static_cast<size_t>(oc) * kSscpC0 * 9U));
        float acc = 0.0F;
        for (int j = lane; j < kVecsPerOc; j += 32) {
            acc += dot_bf16x8(w_u4[j], in_u4[j]);
        }
        const float total = warp_sum(acc);
        if (lane == 0) {
            s_out[oc] = __bfloat162float(__float2bfloat16_rn(total));
        }
    }
    __syncthreads();

    if (tid < kSscpC1) {
        const float v = s_out[tid];
        const float mean = warp_sum(v) * (1.0F / static_cast<float>(kSscpC1));
        const float diff = v - mean;
        const float var = warp_sum(diff * diff) * (1.0F / static_cast<float>(kSscpC1));
        const float inv_std = 1.0F / sqrtf(var + eps);
        const float normed = __bfloat162float(
            __float2bfloat16_rn((diff * inv_std) * __bfloat162float(d_norm1_w[tid])));
        const size_t dst_idx =
            (((static_cast<size_t>(t2_global) * kSscpFreq2) + static_cast<size_t>(f2)) * kSscpC1) +
            static_cast<size_t>(tid);
        d_out_flat[dst_idx] = __float2bfloat16_rn((normed > 0.0F) ? normed : 0.0F);
    }
}

// 3. Optional grad-clip + RMSNorm + optional ClippableLinear input clamp.
template <bool kClipGrad, bool kClampOut>
__global__ void __launch_bounds__(kBlockThreads128)
    conformer_clip_rmsnorm_clamp_bf16_kernel(const __nv_bfloat16* src, const __nv_bfloat16* norm_w,
                                             const __nv_bfloat16* clamp_min,
                                             const __nv_bfloat16* clamp_max, __nv_bfloat16* dst,
                                             int dim, float grad_clip, float eps) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    extern __shared__ float s_buf[];

    const auto row = static_cast<size_t>(blockIdx.x);
    const auto d = static_cast<size_t>(dim);
    const __nv_bfloat16* const s_row = src + (row * d);
    __nv_bfloat16* const d_row = dst + (row * d);

    float lo = 0.0F;
    float hi = 0.0F;
    if constexpr (kClampOut) {
        lo = __bfloat162float(*clamp_min);
        hi = __bfloat162float(*clamp_max);
    }

    float ss = 0.0F;
    for (int c = static_cast<int>(threadIdx.x); c < dim; c += kBlockThreads128) {
        float v = __bfloat162float(s_row[c]);
        if constexpr (kClipGrad) {
            v = clamp_preserve_nan(v, -grad_clip, grad_clip);
        }
        s_buf[c] = v;
        ss = fmaf(v, v, ss);
    }

    const float total_ss = block_sum_128(ss);
    const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(dim)) + eps);

    for (int c = static_cast<int>(threadIdx.x); c < dim; c += kBlockThreads128) {
        float out_v = __bfloat162float(
            __float2bfloat16_rn((s_buf[c] * inv_rms) * __bfloat162float(norm_w[c])));
        if constexpr (kClampOut) {
            out_v = clamp_preserve_nan(out_v, lo, hi);
        }
        d_row[c] = __float2bfloat16_rn(out_v);
    }
}

// 4. Grad-clip + norm_pre_attn RMSNorm + 3-way fused Q/K/V ClippableLinear input clamps.
__global__ void __launch_bounds__(kBlockThreads128) conformer_clip_rmsnorm_clamp3_bf16_kernel(
    const __nv_bfloat16* src, const __nv_bfloat16* norm_w, const __nv_bfloat16* q_min,
    const __nv_bfloat16* q_max, const __nv_bfloat16* k_min, const __nv_bfloat16* k_max,
    const __nv_bfloat16* v_min, const __nv_bfloat16* v_max, __nv_bfloat16* dst_q,
    __nv_bfloat16* dst_k, __nv_bfloat16* dst_v, int dim, float grad_clip, float eps) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    extern __shared__ float s_buf[];

    const auto row = static_cast<size_t>(blockIdx.x);
    const auto d = static_cast<size_t>(dim);
    const __nv_bfloat16* const s_row = src + (row * d);
    __nv_bfloat16* const dq_row = dst_q + (row * d);
    __nv_bfloat16* const dk_row = dst_k + (row * d);
    __nv_bfloat16* const dv_row = dst_v + (row * d);

    const float q_lo = __bfloat162float(*q_min);
    const float q_hi = __bfloat162float(*q_max);
    const float k_lo = __bfloat162float(*k_min);
    const float k_hi = __bfloat162float(*k_max);
    const float v_lo = __bfloat162float(*v_min);
    const float v_hi = __bfloat162float(*v_max);

    float ss = 0.0F;
    for (int c = static_cast<int>(threadIdx.x); c < dim; c += kBlockThreads128) {
        const float v = clamp_preserve_nan(__bfloat162float(s_row[c]), -grad_clip, grad_clip);
        s_buf[c] = v;
        ss = fmaf(v, v, ss);
    }

    const float total_ss = block_sum_128(ss);
    const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(dim)) + eps);

    for (int c = static_cast<int>(threadIdx.x); c < dim; c += kBlockThreads128) {
        const float n = __bfloat162float(
            __float2bfloat16_rn((s_buf[c] * inv_rms) * __bfloat162float(norm_w[c])));
        dq_row[c] = __float2bfloat16_rn(clamp_preserve_nan(n, q_lo, q_hi));
        dk_row[c] = __float2bfloat16_rn(clamp_preserve_nan(n, k_lo, k_hi));
        dv_row[c] = __float2bfloat16_rn(clamp_preserve_nan(n, v_lo, v_hi));
    }
}

// 5. Fused ffw_layer_1 output clamp -> SiLU -> ffw_layer_2 input clamp (vectorized & scalar).
__global__ void __launch_bounds__(kBlockThreads256) conformer_clamp_silu_clamp_bf16_vec_kernel(
    const __nv_bfloat16* src, const __nv_bfloat16* in_clamp_min, const __nv_bfloat16* in_clamp_max,
    const __nv_bfloat16* out_clamp_min, const __nv_bfloat16* out_clamp_max, __nv_bfloat16* dst,
    size_t total_vecs) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    const float in_lo = __bfloat162float(*in_clamp_min);
    const float in_hi = __bfloat162float(*in_clamp_max);
    const float out_lo = __bfloat162float(*out_clamp_min);
    const float out_hi = __bfloat162float(*out_clamp_max);

    const auto* const src_u4 = reinterpret_cast<const uint4*>(src);
    auto* const dst_u4 = reinterpret_cast<uint4*>(dst);
    const size_t stride = static_cast<size_t>(gridDim.x) * kBlockThreads256;
    for (size_t idx = (static_cast<size_t>(blockIdx.x) * kBlockThreads256) + threadIdx.x;
         idx < total_vecs; idx += stride) {
        const uint4 v = src_u4[idx];
        dst_u4[idx] = make_uint4(clamp_silu_clamp_pair(v.x, in_lo, in_hi, out_lo, out_hi),
                                 clamp_silu_clamp_pair(v.y, in_lo, in_hi, out_lo, out_hi),
                                 clamp_silu_clamp_pair(v.z, in_lo, in_hi, out_lo, out_hi),
                                 clamp_silu_clamp_pair(v.w, in_lo, in_hi, out_lo, out_hi));
    }
}

__global__ void __launch_bounds__(kBlockThreads256) conformer_clamp_silu_clamp_bf16_scalar_kernel(
    const __nv_bfloat16* src, const __nv_bfloat16* in_clamp_min, const __nv_bfloat16* in_clamp_max,
    const __nv_bfloat16* out_clamp_min, const __nv_bfloat16* out_clamp_max, __nv_bfloat16* dst,
    size_t count) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    const float in_lo = __bfloat162float(*in_clamp_min);
    const float in_hi = __bfloat162float(*in_clamp_max);
    const float out_lo = __bfloat162float(*out_clamp_min);
    const float out_hi = __bfloat162float(*out_clamp_max);

    const size_t stride = static_cast<size_t>(gridDim.x) * kBlockThreads256;
    for (size_t idx = (static_cast<size_t>(blockIdx.x) * kBlockThreads256) + threadIdx.x;
         idx < count; idx += stride) {
        const float x = clamp_preserve_nan(__bfloat162float(src[idx]), in_lo, in_hi);
        const float s = __bfloat162float(__float2bfloat16_rn(silu_f32(x)));
        dst[idx] = __float2bfloat16_rn(clamp_preserve_nan(s, out_lo, out_hi));
    }
}

// 6. Fused branch output clamp -> grad-clip -> post RMSNorm -> * res_weight + residual ->
//    optional fused grad-clip + norm_out (for end of Conformer layer after feed_forward2).
template <bool kFuseNormOut>
__global__ void __launch_bounds__(kBlockThreads128)
    conformer_clamp_post_norm_res_bf16_kernel(__nv_bfloat16* d_h, const __nv_bfloat16* branch_out,
                                              const __nv_bfloat16* branch_min,
                                              const __nv_bfloat16* branch_max,
                                              const __nv_bfloat16* post_norm_w,
                                              const __nv_bfloat16* norm_out_w, int dim,
                                              float res_weight, float grad_clip, float eps) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    extern __shared__ float s_buf[];

    const auto row = static_cast<size_t>(blockIdx.x);
    const auto d = static_cast<size_t>(dim);
    __nv_bfloat16* const h_row = d_h + (row * d);
    const __nv_bfloat16* const b_row = branch_out + (row * d);

    const float b_lo = __bfloat162float(*branch_min);
    const float b_hi = __bfloat162float(*branch_max);

    float ss_b = 0.0F;
    for (int c = static_cast<int>(threadIdx.x); c < dim; c += kBlockThreads128) {
        float v = clamp_preserve_nan(__bfloat162float(b_row[c]), b_lo, b_hi);
        v = clamp_preserve_nan(v, -grad_clip, grad_clip);
        s_buf[c] = v;
        ss_b = fmaf(v, v, ss_b);
    }

    const float total_ss_b = block_sum_128(ss_b);
    const float inv_rms_b = 1.0F / sqrtf((total_ss_b / static_cast<float>(dim)) + eps);

    float ss_out = 0.0F;
    for (int c = static_cast<int>(threadIdx.x); c < dim; c += kBlockThreads128) {
        const float p = __bfloat162float(
            __float2bfloat16_rn((s_buf[c] * inv_rms_b) * __bfloat162float(post_norm_w[c])));
        const float p_scaled = __bfloat162float(__float2bfloat16_rn(p * res_weight));
        const __nv_bfloat16 h_bf = __float2bfloat16_rn(__bfloat162float(h_row[c]) + p_scaled);
        if constexpr (kFuseNormOut) {
            const float h_clipped =
                clamp_preserve_nan(__bfloat162float(h_bf), -grad_clip, grad_clip);
            s_buf[c] = h_clipped;
            ss_out = fmaf(h_clipped, h_clipped, ss_out);
        } else {
            h_row[c] = h_bf;
        }
    }

    if constexpr (kFuseNormOut) {
        const float total_ss_out = block_sum_128(ss_out);
        const float inv_rms_out = 1.0F / sqrtf((total_ss_out / static_cast<float>(dim)) + eps);
        for (int c = static_cast<int>(threadIdx.x); c < dim; c += kBlockThreads128) {
            h_row[c] =
                __float2bfloat16_rn((s_buf[c] * inv_rms_out) * __bfloat162float(norm_out_w[c]));
        }
    }
}

// 7. Gate B4 fused LConv1D: linear_start output clamp -> GLU(dim=-1) -> causal depthwise
//    Conv1d(k=5, groups=1024, left_pad=4, clip-bounded) -> grad-clip -> conv_norm(RMSNorm) ->
//    SiLU -> linear_end input clamp.
__global__ void __launch_bounds__(kBlockThreads128) conformer_lconv1d_fused_bf16_kernel(
    const __nv_bfloat16* linear_start_out, const __nv_bfloat16* start_out_min,
    const __nv_bfloat16* start_out_max, const __nv_bfloat16* dw_conv_w,
    const __nv_bfloat16* conv_norm_w, const __nv_bfloat16* end_in_min,
    const __nv_bfloat16* end_in_max, const int32_t* d_token_clip_start, __nv_bfloat16* dst,
    float grad_clip, float eps) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    __shared__ float s_buf[kHiddenSize];

    const int row = static_cast<int>(blockIdx.x);
    const int clip_start = d_token_clip_start[row];
    const int local_t = row - clip_start;

    const float s_lo = __bfloat162float(*start_out_min);
    const float s_hi = __bfloat162float(*start_out_max);
    const float e_lo = __bfloat162float(*end_in_min);
    const float e_hi = __bfloat162float(*end_in_max);

    constexpr size_t kStartStride = static_cast<size_t>(kHiddenSize) * 2U;

    float ss = 0.0F;
    for (int c = static_cast<int>(threadIdx.x); c < kHiddenSize; c += kBlockThreads128) {
        const __nv_bfloat16* const w_c = dw_conv_w + (static_cast<size_t>(c) * kLconvKernel);
        float acc = 0.0F;
#pragma unroll
        for (int k = 0; k < kLconvKernel; ++k) {
            const int src_local = local_t - (kLconvKernel - 1) + k;
            if (src_local >= 0) {
                const size_t src_row_off =
                    static_cast<size_t>(clip_start + src_local) * kStartStride;
                const float a = clamp_preserve_nan(
                    __bfloat162float(linear_start_out[src_row_off + static_cast<size_t>(c)]), s_lo,
                    s_hi);
                const float b = clamp_preserve_nan(
                    __bfloat162float(linear_start_out[src_row_off + static_cast<size_t>(c) +
                                                      static_cast<size_t>(kHiddenSize)]),
                    s_lo, s_hi);
                const float glu_v = __bfloat162float(__float2bfloat16_rn(a / (1.0F + expf(-b))));
                acc = fmaf(glu_v, __bfloat162float(w_c[k]), acc);
            }
        }
        const float conv_v =
            clamp_preserve_nan(__bfloat162float(__float2bfloat16_rn(acc)), -grad_clip, grad_clip);
        s_buf[c] = conv_v;
        ss = fmaf(conv_v, conv_v, ss);
    }

    const float total_ss = block_sum_128(ss);
    const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(kHiddenSize)) + eps);

    __nv_bfloat16* const out_row = dst + (static_cast<size_t>(row) * kHiddenSize);
    for (int c = static_cast<int>(threadIdx.x); c < kHiddenSize; c += kBlockThreads128) {
        const float normed = __bfloat162float(
            __float2bfloat16_rn((s_buf[c] * inv_rms) * __bfloat162float(conv_norm_w[c])));
        const float act = __bfloat162float(__float2bfloat16_rn(silu_f32(normed)));
        out_row[c] = __float2bfloat16_rn(clamp_preserve_nan(act, e_lo, e_hi));
    }
}

// 8. Fused linear_end output clamp + residual add into d_h + grad-clip + ff2 pre_layer_norm +
//    ff2 ffw_layer_1 input clamp.
__global__ void __launch_bounds__(kBlockThreads128) conformer_clamp_res_norm_clamp_bf16_kernel(
    __nv_bfloat16* d_h, const __nv_bfloat16* branch_out, const __nv_bfloat16* branch_min,
    const __nv_bfloat16* branch_max, const __nv_bfloat16* next_norm_w,
    const __nv_bfloat16* next_in_min, const __nv_bfloat16* next_in_max, __nv_bfloat16* dst_norm,
    int dim, float grad_clip, float eps) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    extern __shared__ float s_buf[];

    const auto row = static_cast<size_t>(blockIdx.x);
    const auto d = static_cast<size_t>(dim);
    __nv_bfloat16* const h_row = d_h + (row * d);
    const __nv_bfloat16* const b_row = branch_out + (row * d);
    __nv_bfloat16* const n_row = dst_norm + (row * d);

    const float b_lo = __bfloat162float(*branch_min);
    const float b_hi = __bfloat162float(*branch_max);
    const float n_lo = __bfloat162float(*next_in_min);
    const float n_hi = __bfloat162float(*next_in_max);

    float ss = 0.0F;
    for (int c = static_cast<int>(threadIdx.x); c < dim; c += kBlockThreads128) {
        const float b_v = clamp_preserve_nan(__bfloat162float(b_row[c]), b_lo, b_hi);
        const __nv_bfloat16 h_bf = __float2bfloat16_rn(__bfloat162float(h_row[c]) + b_v);
        h_row[c] = h_bf;
        const float h_clipped = clamp_preserve_nan(__bfloat162float(h_bf), -grad_clip, grad_clip);
        s_buf[c] = h_clipped;
        ss = fmaf(h_clipped, h_clipped, ss);
    }

    const float total_ss = block_sum_128(ss);
    const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(dim)) + eps);

    for (int c = static_cast<int>(threadIdx.x); c < dim; c += kBlockThreads128) {
        const float normed = __bfloat162float(
            __float2bfloat16_rn((s_buf[c] * inv_rms) * __bfloat162float(next_norm_w[c])));
        n_row[c] = __float2bfloat16_rn(clamp_preserve_nan(normed, n_lo, n_hi));
    }
}

// 9. Stage 3 bridge: output_proj bias add + unweighted RMSNorm(1536, eps).
template <bool kWritePreNorm>
__global__ void __launch_bounds__(kBlockThreads128)
    conformer_bias_rmsnorm_bf16_kernel(__nv_bfloat16* d_out_proj, const __nv_bfloat16* d_bias,
                                       __nv_bfloat16* d_out_normed, int dim, float eps) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    extern __shared__ float s_buf[];

    const auto row = static_cast<size_t>(blockIdx.x);
    const auto d = static_cast<size_t>(dim);
    __nv_bfloat16* const p_row = d_out_proj + (row * d);
    __nv_bfloat16* const n_row = d_out_normed + (row * d);

    float ss = 0.0F;
    for (int c = static_cast<int>(threadIdx.x); c < dim; c += kBlockThreads128) {
        const __nv_bfloat16 biased_bf =
            __float2bfloat16_rn(__bfloat162float(p_row[c]) + __bfloat162float(d_bias[c]));
        if constexpr (kWritePreNorm) {
            p_row[c] = biased_bf;
        }
        const float v = __bfloat162float(biased_bf);
        s_buf[c] = v;
        ss = fmaf(v, v, ss);
    }

    const float total_ss = block_sum_128(ss);
    const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(dim)) + eps);

    for (int c = static_cast<int>(threadIdx.x); c < dim; c += kBlockThreads128) {
        n_row[c] = __float2bfloat16_rn(s_buf[c] * inv_rms);
    }
}

// 10. Standalone BF16 clamp (trace hooks + Gate B2 bit-exact parity verification).
__global__ void __launch_bounds__(kBlockThreads256)
    conformer_clamp_bf16_kernel(const __nv_bfloat16* src, const __nv_bfloat16* clamp_min,
                                const __nv_bfloat16* clamp_max, __nv_bfloat16* dst, size_t count) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    const float lo = __bfloat162float(*clamp_min);
    const float hi = __bfloat162float(*clamp_max);

    const size_t stride = static_cast<size_t>(gridDim.x) * kBlockThreads256;
    for (size_t idx = (static_cast<size_t>(blockIdx.x) * kBlockThreads256) + threadIdx.x;
         idx < count; idx += stride) {
        dst[idx] = __float2bfloat16_rn(clamp_preserve_nan(__bfloat162float(src[idx]), lo, hi));
    }
}

} // namespace

warp_status_t launch_conformer_sscp_layer0_bf16(const float* d_mel_f32,
                                                const AudioClipDesc* d_clips, int num_clips,
                                                int total_t1, const __nv_bfloat16* d_conv0_w,
                                                const __nv_bfloat16* d_norm0_w,
                                                __nv_bfloat16* d_out_nhwc, float eps,
                                                cudaStream_t stream) noexcept {
    if (d_mel_f32 == nullptr || d_clips == nullptr || d_conv0_w == nullptr ||
        d_norm0_w == nullptr || d_out_nhwc == nullptr || num_clips <= 0 || total_t1 <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    return warp::kernels::launch_pdl(conformer_sscp_layer0_bf16_kernel,
                                     dim3(static_cast<uint32_t>(total_t1), kSscpFreq1),
                                     dim3(kBlockThreads128), 0U, stream, d_mel_f32, d_clips,
                                     num_clips, d_conv0_w, d_norm0_w, d_out_nhwc, eps);
}

warp_status_t launch_conformer_sscp_layer1_bf16(const __nv_bfloat16* d_l0_nhwc,
                                                const AudioClipDesc* d_clips, int num_clips,
                                                int total_t2, const __nv_bfloat16* d_conv1_w,
                                                const __nv_bfloat16* d_norm1_w,
                                                __nv_bfloat16* d_out_flat, float eps,
                                                cudaStream_t stream) noexcept {
    if (d_l0_nhwc == nullptr || d_clips == nullptr || d_conv1_w == nullptr ||
        d_norm1_w == nullptr || d_out_flat == nullptr || num_clips <= 0 || total_t2 <= 0 ||
        !is_aligned_16(d_conv1_w)) {
        return WARP_ERR_INVALID_ARG;
    }
    return warp::kernels::launch_pdl(conformer_sscp_layer1_bf16_kernel,
                                     dim3(static_cast<uint32_t>(total_t2), kSscpFreq2),
                                     dim3(kBlockThreads128), 0U, stream, d_l0_nhwc, d_clips,
                                     num_clips, d_conv1_w, d_norm1_w, d_out_flat, eps);
}

warp_status_t launch_conformer_clip_rmsnorm_clamp_bf16(
    const __nv_bfloat16* src, const __nv_bfloat16* norm_w, const __nv_bfloat16* clamp_min,
    const __nv_bfloat16* clamp_max, __nv_bfloat16* dst, int rows, int dim, float grad_clip,
    float eps, bool clip_grad, bool clamp_out, cudaStream_t stream) noexcept {
    if (src == nullptr || norm_w == nullptr || dst == nullptr || rows <= 0 || dim <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    if (clamp_out && (clamp_min == nullptr || clamp_max == nullptr)) {
        return WARP_ERR_INVALID_ARG;
    }

    const size_t smem = static_cast<size_t>(dim) * sizeof(float);
    const dim3 grid(static_cast<uint32_t>(rows));
    const dim3 block(kBlockThreads128);
    if (clip_grad && clamp_out) {
        return warp::kernels::launch_pdl(conformer_clip_rmsnorm_clamp_bf16_kernel<true, true>, grid,
                                         block, smem, stream, src, norm_w, clamp_min, clamp_max,
                                         dst, dim, grad_clip, eps);
    }
    if (clip_grad && !clamp_out) {
        return warp::kernels::launch_pdl(conformer_clip_rmsnorm_clamp_bf16_kernel<true, false>,
                                         grid, block, smem, stream, src, norm_w, clamp_min,
                                         clamp_max, dst, dim, grad_clip, eps);
    }
    if (!clip_grad && clamp_out) {
        return warp::kernels::launch_pdl(conformer_clip_rmsnorm_clamp_bf16_kernel<false, true>,
                                         grid, block, smem, stream, src, norm_w, clamp_min,
                                         clamp_max, dst, dim, grad_clip, eps);
    }
    return warp::kernels::launch_pdl(conformer_clip_rmsnorm_clamp_bf16_kernel<false, false>, grid,
                                     block, smem, stream, src, norm_w, clamp_min, clamp_max, dst,
                                     dim, grad_clip, eps);
}

warp_status_t launch_conformer_clip_rmsnorm_clamp3_bf16(
    const __nv_bfloat16* src, const __nv_bfloat16* norm_w, const __nv_bfloat16* q_min,
    const __nv_bfloat16* q_max, const __nv_bfloat16* k_min, const __nv_bfloat16* k_max,
    const __nv_bfloat16* v_min, const __nv_bfloat16* v_max, __nv_bfloat16* dst_q,
    __nv_bfloat16* dst_k, __nv_bfloat16* dst_v, int rows, int dim, float grad_clip, float eps,
    cudaStream_t stream) noexcept {
    if (src == nullptr || norm_w == nullptr || q_min == nullptr || q_max == nullptr ||
        k_min == nullptr || k_max == nullptr || v_min == nullptr || v_max == nullptr ||
        dst_q == nullptr || dst_k == nullptr || dst_v == nullptr || rows <= 0 || dim <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    const size_t smem = static_cast<size_t>(dim) * sizeof(float);
    return warp::kernels::launch_pdl(conformer_clip_rmsnorm_clamp3_bf16_kernel,
                                     dim3(static_cast<uint32_t>(rows)), dim3(kBlockThreads128),
                                     smem, stream, src, norm_w, q_min, q_max, k_min, k_max, v_min,
                                     v_max, dst_q, dst_k, dst_v, dim, grad_clip, eps);
}

warp_status_t launch_conformer_clamp_silu_clamp_bf16(
    const __nv_bfloat16* src, const __nv_bfloat16* in_clamp_min, const __nv_bfloat16* in_clamp_max,
    const __nv_bfloat16* out_clamp_min, const __nv_bfloat16* out_clamp_max, __nv_bfloat16* dst,
    int rows, int cols, cudaStream_t stream) noexcept {
    if (src == nullptr || in_clamp_min == nullptr || in_clamp_max == nullptr ||
        out_clamp_min == nullptr || out_clamp_max == nullptr || dst == nullptr || rows <= 0 ||
        cols <= 0) {
        return WARP_ERR_INVALID_ARG;
    }

    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    if ((total % 8U) == 0U && is_aligned_16(src) && is_aligned_16(dst)) {
        const size_t total_vecs = total / 8U;
        const auto blocks = static_cast<uint32_t>(
            std::min<size_t>(kMaxGridX, (total_vecs + kBlockThreads256 - 1U) / kBlockThreads256));
        return warp::kernels::launch_pdl(
            conformer_clamp_silu_clamp_bf16_vec_kernel, dim3(blocks), dim3(kBlockThreads256), 0U,
            stream, src, in_clamp_min, in_clamp_max, out_clamp_min, out_clamp_max, dst, total_vecs);
    }

    const auto blocks = static_cast<uint32_t>(
        std::min<size_t>(kMaxGridX, (total + kBlockThreads256 - 1U) / kBlockThreads256));
    return warp::kernels::launch_pdl(conformer_clamp_silu_clamp_bf16_scalar_kernel, dim3(blocks),
                                     dim3(kBlockThreads256), 0U, stream, src, in_clamp_min,
                                     in_clamp_max, out_clamp_min, out_clamp_max, dst, total);
}

warp_status_t launch_conformer_clamp_post_norm_res_bf16(
    __nv_bfloat16* d_h, const __nv_bfloat16* branch_out, const __nv_bfloat16* branch_min,
    const __nv_bfloat16* branch_max, const __nv_bfloat16* post_norm_w,
    const __nv_bfloat16* norm_out_w, int rows, int dim, float res_weight, float grad_clip,
    float eps, bool fuse_norm_out, cudaStream_t stream) noexcept {
    if (d_h == nullptr || branch_out == nullptr || branch_min == nullptr || branch_max == nullptr ||
        post_norm_w == nullptr || rows <= 0 || dim <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    if (fuse_norm_out && norm_out_w == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }

    const size_t smem = static_cast<size_t>(dim) * sizeof(float);
    const dim3 grid(static_cast<uint32_t>(rows));
    const dim3 block(kBlockThreads128);
    if (fuse_norm_out) {
        return warp::kernels::launch_pdl(conformer_clamp_post_norm_res_bf16_kernel<true>, grid,
                                         block, smem, stream, d_h, branch_out, branch_min,
                                         branch_max, post_norm_w, norm_out_w, dim, res_weight,
                                         grad_clip, eps);
    }
    return warp::kernels::launch_pdl(conformer_clamp_post_norm_res_bf16_kernel<false>, grid, block,
                                     smem, stream, d_h, branch_out, branch_min, branch_max,
                                     post_norm_w, norm_out_w, dim, res_weight, grad_clip, eps);
}

warp_status_t launch_conformer_lconv1d_fused_bf16(
    const __nv_bfloat16* linear_start_out, const __nv_bfloat16* start_out_min,
    const __nv_bfloat16* start_out_max, const __nv_bfloat16* dw_conv_w,
    const __nv_bfloat16* conv_norm_w, const __nv_bfloat16* end_in_min,
    const __nv_bfloat16* end_in_max, const int32_t* d_token_clip_start, __nv_bfloat16* dst,
    int total_tokens, float grad_clip, float eps, cudaStream_t stream) noexcept {
    if (linear_start_out == nullptr || start_out_min == nullptr || start_out_max == nullptr ||
        dw_conv_w == nullptr || conv_norm_w == nullptr || end_in_min == nullptr ||
        end_in_max == nullptr || d_token_clip_start == nullptr || dst == nullptr ||
        total_tokens <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    return warp::kernels::launch_pdl(
        conformer_lconv1d_fused_bf16_kernel, dim3(static_cast<uint32_t>(total_tokens)),
        dim3(kBlockThreads128), 0U, stream, linear_start_out, start_out_min, start_out_max,
        dw_conv_w, conv_norm_w, end_in_min, end_in_max, d_token_clip_start, dst, grad_clip, eps);
}

warp_status_t launch_conformer_clamp_res_norm_clamp_bf16(
    __nv_bfloat16* d_h, const __nv_bfloat16* branch_out, const __nv_bfloat16* branch_min,
    const __nv_bfloat16* branch_max, const __nv_bfloat16* next_norm_w,
    const __nv_bfloat16* next_in_min, const __nv_bfloat16* next_in_max, __nv_bfloat16* dst_norm,
    int rows, int dim, float grad_clip, float eps, cudaStream_t stream) noexcept {
    if (d_h == nullptr || branch_out == nullptr || branch_min == nullptr || branch_max == nullptr ||
        next_norm_w == nullptr || next_in_min == nullptr || next_in_max == nullptr ||
        dst_norm == nullptr || rows <= 0 || dim <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    const size_t smem = static_cast<size_t>(dim) * sizeof(float);
    return warp::kernels::launch_pdl(
        conformer_clamp_res_norm_clamp_bf16_kernel, dim3(static_cast<uint32_t>(rows)),
        dim3(kBlockThreads128), smem, stream, d_h, branch_out, branch_min, branch_max, next_norm_w,
        next_in_min, next_in_max, dst_norm, dim, grad_clip, eps);
}

warp_status_t launch_conformer_bias_rmsnorm_bf16(__nv_bfloat16* d_out_proj,
                                                 const __nv_bfloat16* d_bias,
                                                 __nv_bfloat16* d_out_normed, int rows, int dim,
                                                 float eps, bool write_pre_norm,
                                                 cudaStream_t stream) noexcept {
    if (d_out_proj == nullptr || d_bias == nullptr || d_out_normed == nullptr || rows <= 0 ||
        dim <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    const size_t smem = static_cast<size_t>(dim) * sizeof(float);
    const dim3 grid(static_cast<uint32_t>(rows));
    const dim3 block(kBlockThreads128);
    if (write_pre_norm) {
        return warp::kernels::launch_pdl(conformer_bias_rmsnorm_bf16_kernel<true>, grid, block,
                                         smem, stream, d_out_proj, d_bias, d_out_normed, dim, eps);
    }
    return warp::kernels::launch_pdl(conformer_bias_rmsnorm_bf16_kernel<false>, grid, block, smem,
                                     stream, d_out_proj, d_bias, d_out_normed, dim, eps);
}

warp_status_t launch_conformer_clamp_bf16(const __nv_bfloat16* src, const __nv_bfloat16* clamp_min,
                                          const __nv_bfloat16* clamp_max, __nv_bfloat16* dst,
                                          size_t count, cudaStream_t stream) noexcept {
    if (src == nullptr || clamp_min == nullptr || clamp_max == nullptr || dst == nullptr ||
        count == 0U) {
        return WARP_ERR_INVALID_ARG;
    }
    const auto blocks = static_cast<uint32_t>(
        std::min<size_t>(kMaxGridX, (count + kBlockThreads256 - 1U) / kBlockThreads256));
    return warp::kernels::launch_pdl(conformer_clamp_bf16_kernel, dim3(blocks),
                                     dim3(kBlockThreads256), 0U, stream, src, clamp_min, clamp_max,
                                     dst, count);
}

} // namespace warp::encoders::usm_conformer::detail
