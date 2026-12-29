#include "unified_embedder/unified_embedder.hpp"

#include "warp/kernels/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace warp::encoders::unified_embedder::detail {
namespace {

inline constexpr int kThreads128 = 128;
inline constexpr int kThreads160 = 160;
inline constexpr int kThreads256 = 256;
inline constexpr int kWarps4 = 4;
inline constexpr int kWarps5 = 5;
inline constexpr int kWarps8 = 8;
inline constexpr int kAudioFastSamplesPerToken = 640;
inline constexpr float kInv255 = 1.0F / 255.0F;

[[nodiscard]] bool is_aligned_4(const void* ptr) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & 3U) == 0U;
}

[[nodiscard]] bool is_aligned_16(const void* ptr) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & 15U) == 0U;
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

__device__ __forceinline__ uint32_t load_bf16x2_u32(const __nv_bfloat16* ptr,
                                                    int pair_idx) noexcept {
    return reinterpret_cast<const uint32_t*>(ptr)[pair_idx];
}

__device__ __forceinline__ void store_bf16x2_u32(__nv_bfloat16* ptr, int pair_idx,
                                                 uint32_t bits) noexcept {
    reinterpret_cast<uint32_t*>(ptr)[pair_idx] = bits;
}

__device__ __forceinline__ float warp_sum(float v) noexcept {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFU, v, offset);
    }
    return v;
}

template <int kWarps> __device__ __forceinline__ float block_sum(float v) noexcept {
    __shared__ float warp_sums[kWarps];
    __shared__ float block_total;

    v = warp_sum(v);
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int warp = static_cast<int>(threadIdx.x >> 5U);
    if (lane == 0) {
        warp_sums[warp] = v;
    }
    __syncthreads();

    if (warp == 0) {
        float acc = (lane < kWarps) ? warp_sums[lane] : 0.0F;
        acc = warp_sum(acc);
        if (lane == 0) {
            block_total = acc;
        }
    }
    __syncthreads();
    const float total = block_total;
    __syncthreads();
    return total;
}

__device__ __forceinline__ void resolve_image_token(int token, const UnifiedImageDesc* d_imgs,
                                                    int num_images, int single_width,
                                                    int single_grid_w, uint64_t& out_rgb_off,
                                                    int& out_img_w, int& out_bx,
                                                    int& out_by) noexcept {
    if (d_imgs == nullptr || num_images == 1) {
        out_rgb_off = 0ULL;
        out_img_w = single_width;
        out_by = token / single_grid_w;
        out_bx = token - (out_by * single_grid_w);
        return;
    }

    int img_idx = num_images - 1;
    for (int i = 0; i < num_images; ++i) {
        const int end_tok = d_imgs[i].token_offset + (d_imgs[i].grid_w * d_imgs[i].grid_h);
        if (token < end_tok) {
            img_idx = i;
            break;
        }
    }
    const UnifiedImageDesc img = d_imgs[img_idx];
    const int local_tok = token - img.token_offset;
    out_rgb_off = img.rgb8_byte_offset;
    out_img_w = img.width;
    out_by = local_tok / img.grid_w;
    out_bx = local_tok - (out_by * img.grid_w);
}

__device__ __forceinline__ void resolve_audio_token(int token, const UnifiedAudioClipDesc* d_clips,
                                                    int num_clips, uint64_t single_num_samples,
                                                    uint64_t& out_pcm_off,
                                                    uint64_t& out_num_samples,
                                                    uint64_t& out_local_tok) noexcept {
    if (d_clips == nullptr || num_clips == 1) {
        out_pcm_off = 0ULL;
        out_num_samples = single_num_samples;
        out_local_tok = static_cast<uint64_t>(token);
        return;
    }

    int clip_idx = num_clips - 1;
    for (int i = 0; i < num_clips; ++i) {
        const int end_tok = d_clips[i].token_offset + d_clips[i].num_tokens;
        if (token < end_tok) {
            clip_idx = i;
            break;
        }
    }
    const UnifiedAudioClipDesc clip = d_clips[clip_idx];
    out_pcm_off = clip.pcm_float_offset;
    out_num_samples = clip.num_samples;
    out_local_tok = static_cast<uint64_t>(token - clip.token_offset);
}

__device__ __forceinline__ float unpack_u32_rgb_to_bf16x2_and_sum(uint32_t word,
                                                                  uint32_t* dst_u32) noexcept {
    const uint32_t b0 = word & 0xFFU;
    const uint32_t b1 = (word >> 8U) & 0xFFU;
    const uint32_t b2 = (word >> 16U) & 0xFFU;
    const uint32_t b3 = (word >> 24U) & 0xFFU;
    const uint32_t p0 =
        f32x2_to_bf16x2_bits(static_cast<float>(b0) * kInv255, static_cast<float>(b1) * kInv255);
    const uint32_t p1 =
        f32x2_to_bf16x2_bits(static_cast<float>(b2) * kInv255, static_cast<float>(b3) * kInv255);
    dst_u32[0] = p0;
    dst_u32[1] = p1;
    const float2 f0 = bf16x2_bits_to_f32x2(p0);
    const float2 f1 = bf16x2_bits_to_f32x2(p1);
    return (f0.x + f0.y) + (f1.x + f1.y);
}

__device__ __forceinline__ void unpack_u32_rgb_to_bf16x2(uint32_t word,
                                                         uint32_t* dst_u32) noexcept {
    const uint32_t b0 = word & 0xFFU;
    const uint32_t b1 = (word >> 8U) & 0xFFU;
    const uint32_t b2 = (word >> 16U) & 0xFFU;
    const uint32_t b3 = (word >> 24U) & 0xFFU;
    dst_u32[0] =
        f32x2_to_bf16x2_bits(static_cast<float>(b0) * kInv255, static_cast<float>(b1) * kInv255);
    dst_u32[1] =
        f32x2_to_bf16x2_bits(static_cast<float>(b2) * kInv255, static_cast<float>(b3) * kInv255);
}

// -----------------------------------------------------------------------------
// Locked Production Fast-Path Kernels (all prefixed `unified_`)
// -----------------------------------------------------------------------------

// Gate A (A1) winner: fused 48x48x3 HWC raster gather -> direct [0, 1] BF16 -> two-pass FP32 LN1.
template <bool kVec16>
__global__ void __launch_bounds__(kThreads256)
    unified_vision_gather_ln1_bf16_kernel(const uint8_t* __restrict__ d_rgb8,
                                          const UnifiedImageDesc* __restrict__ d_imgs,
                                          int num_images, int single_width, int single_grid_w,
                                          int patch_side, const __nv_bfloat16* __restrict__ ln1_w,
                                          const __nv_bfloat16* __restrict__ ln1_b,
                                          __nv_bfloat16* __restrict__ d_out, float ln_eps) {
    warp::kernels::pdl_wait();

    extern __shared__ uint4 s_smem[];
    auto* const s_bf16 = reinterpret_cast<__nv_bfloat16*>(s_smem);
    auto* const s_u32 = reinterpret_cast<uint32_t*>(s_smem);

    const int token = static_cast<int>(blockIdx.x);
    uint64_t rgb_off = 0ULL;
    int img_w = 0;
    int bx = 0;
    int by = 0;
    resolve_image_token(token, d_imgs, num_images, single_width, single_grid_w, rgb_off, img_w, bx,
                        by);

    const int row_bytes = patch_side * 3;
    const int patch_dim = patch_side * row_bytes;
    const auto img_row_bytes = static_cast<size_t>(img_w) * 3U;
    const auto patch_col_bytes = static_cast<size_t>(bx) * static_cast<size_t>(row_bytes);

    float sum = 0.0F;
    if constexpr (kVec16) {
        const int row_vecs = row_bytes / 16;
        const int total_vecs = patch_side * row_vecs;
        for (int v = static_cast<int>(threadIdx.x); v < total_vecs; v += kThreads256) {
            const int dy = v / row_vecs;
            const int vx = v - (dy * row_vecs);
            const size_t src_off = rgb_off +
                                   (static_cast<size_t>((by * patch_side) + dy) * img_row_bytes) +
                                   patch_col_bytes + (static_cast<size_t>(vx) * 16U);
            const uint4 raw = *reinterpret_cast<const uint4*>(d_rgb8 + src_off);
            uint32_t* const dst = s_u32 + (v * 8);
            sum += unpack_u32_rgb_to_bf16x2_and_sum(raw.x, dst);
            sum += unpack_u32_rgb_to_bf16x2_and_sum(raw.y, dst + 2);
            sum += unpack_u32_rgb_to_bf16x2_and_sum(raw.z, dst + 4);
            sum += unpack_u32_rgb_to_bf16x2_and_sum(raw.w, dst + 6);
        }
    } else {
        for (int idx = static_cast<int>(threadIdx.x); idx < patch_dim; idx += kThreads256) {
            const int dy = idx / row_bytes;
            const int rx = idx - (dy * row_bytes);
            const size_t src_off = rgb_off +
                                   (static_cast<size_t>((by * patch_side) + dy) * img_row_bytes) +
                                   patch_col_bytes + static_cast<size_t>(rx);
            const __nv_bfloat16 bf =
                __float2bfloat16_rn(static_cast<float>(d_rgb8[src_off]) * kInv255);
            s_bf16[idx] = bf;
            sum += __bfloat162float(bf);
        }
    }

    const float inv_dim = 1.0F / static_cast<float>(patch_dim);
    const float mean = block_sum<kWarps8>(sum) * inv_dim;

    __nv_bfloat16* const out_row = d_out + (static_cast<size_t>(token) * patch_dim);
    if constexpr (kVec16) {
        const int half_dim = patch_dim / 2;
        float var_sum = 0.0F;
        for (int c = static_cast<int>(threadIdx.x); c < half_dim; c += kThreads256) {
            const float2 x = bf16x2_bits_to_f32x2(s_u32[c]);
            const float dx = x.x - mean;
            const float dy = x.y - mean;
            var_sum = fmaf(dx, dx, fmaf(dy, dy, var_sum));
        }
        const float inv_std = 1.0F / sqrtf((block_sum<kWarps8>(var_sum) * inv_dim) + ln_eps);
        for (int c = static_cast<int>(threadIdx.x); c < half_dim; c += kThreads256) {
            const float2 x = bf16x2_bits_to_f32x2(s_u32[c]);
            const float2 w = bf16x2_bits_to_f32x2(load_bf16x2_u32(ln1_w, c));
            const float2 b = bf16x2_bits_to_f32x2(load_bf16x2_u32(ln1_b, c));
            const float o0 = fmaf((x.x - mean) * inv_std, w.x, b.x);
            const float o1 = fmaf((x.y - mean) * inv_std, w.y, b.y);
            store_bf16x2_u32(out_row, c, f32x2_to_bf16x2_bits(o0, o1));
        }
    } else {
        float var_sum = 0.0F;
        for (int idx = static_cast<int>(threadIdx.x); idx < patch_dim; idx += kThreads256) {
            const float d = __bfloat162float(s_bf16[idx]) - mean;
            var_sum = fmaf(d, d, var_sum);
        }
        const float inv_std = 1.0F / sqrtf((block_sum<kWarps8>(var_sum) * inv_dim) + ln_eps);
        for (int idx = static_cast<int>(threadIdx.x); idx < patch_dim; idx += kThreads256) {
            const float x = __bfloat162float(s_bf16[idx]);
            const float w = __bfloat162float(ln1_w[idx]);
            const float b = __bfloat162float(ln1_b[idx]);
            out_row[idx] = __float2bfloat16_rn(fmaf((x - mean) * inv_std, w, b));
        }
    }

    warp::kernels::pdl_launch_dependents();
}

// Gate A (A3 + A6 BF16) winner: single fused bias + two-pass LN2 + factorized Pos2D[x,0]+Pos2D[y,1]
// + two-pass LN3 + unweighted RMSNorm(embed_dim, rms_eps) with exact BF16 inter-stage rounding.
__global__ void __launch_bounds__(kThreads256) unified_vision_post_dense_fused_kernel(
    const __nv_bfloat16* __restrict__ d_dense_out, const __nv_bfloat16* __restrict__ dense_bias,
    const __nv_bfloat16* __restrict__ ln2_w, const __nv_bfloat16* __restrict__ ln2_b,
    const __nv_bfloat16* __restrict__ pos_emb, const __nv_bfloat16* __restrict__ pos_norm_w,
    const __nv_bfloat16* __restrict__ pos_norm_b, const UnifiedImageDesc* __restrict__ d_imgs,
    int num_images, int single_grid_w, __nv_bfloat16* __restrict__ d_out, int embed_dim,
    float ln_eps, float rms_eps) {
    warp::kernels::pdl_wait();

    extern __shared__ uint4 s_smem[];
    auto* const s_u32 = reinterpret_cast<uint32_t*>(s_smem);

    const int token = static_cast<int>(blockIdx.x);
    uint64_t unused_rgb = 0ULL;
    int unused_w = 0;
    int bx = 0;
    int by = 0;
    resolve_image_token(token, d_imgs, num_images, 0, single_grid_w, unused_rgb, unused_w, bx, by);

    const auto row = static_cast<size_t>(token);
    const auto e = static_cast<size_t>(embed_dim);
    const int half_dim = embed_dim / 2;
    const float inv_dim = 1.0F / static_cast<float>(embed_dim);

    // Stage 1: dense_out (BF16) + dense_bias -> BF16, accumulate mean for LN2.
    const __nv_bfloat16* const dense_row = d_dense_out + (row * e);
    float sum1 = 0.0F;
    for (int c = static_cast<int>(threadIdx.x); c < half_dim; c += kThreads256) {
        const float2 d = bf16x2_bits_to_f32x2(load_bf16x2_u32(dense_row, c));
        const float2 b = bf16x2_bits_to_f32x2(load_bf16x2_u32(dense_bias, c));
        const uint32_t after_dense = f32x2_to_bf16x2_bits(d.x + b.x, d.y + b.y);
        s_u32[c] = after_dense;
        const float2 x = bf16x2_bits_to_f32x2(after_dense);
        sum1 += x.x + x.y;
    }

    const float mean1 = block_sum<kWarps8>(sum1) * inv_dim;

    // Stage 2: LN2 two-pass centered variance (mandatory for +-75k-96k activations).
    float var1 = 0.0F;
    for (int c = static_cast<int>(threadIdx.x); c < half_dim; c += kThreads256) {
        const float2 x = bf16x2_bits_to_f32x2(s_u32[c]);
        const float dx = x.x - mean1;
        const float dy = x.y - mean1;
        var1 = fmaf(dx, dx, fmaf(dy, dy, var1));
    }
    const float inv_std1 = 1.0F / sqrtf((block_sum<kWarps8>(var1) * inv_dim) + ln_eps);

    // Stage 3: LN2 affine -> BF16 + (pos_emb[bx, 0, :] + pos_emb[by, 1, :]) -> BF16, mean for LN3.
    const __nv_bfloat16* const pos_x_row = pos_emb + ((static_cast<size_t>(bx) * 2U) * e);
    const __nv_bfloat16* const pos_y_row = pos_emb + (((static_cast<size_t>(by) * 2U) + 1U) * e);
    float sum2 = 0.0F;
    for (int c = static_cast<int>(threadIdx.x); c < half_dim; c += kThreads256) {
        const float2 x = bf16x2_bits_to_f32x2(s_u32[c]);
        const float2 w2 = bf16x2_bits_to_f32x2(load_bf16x2_u32(ln2_w, c));
        const float2 b2 = bf16x2_bits_to_f32x2(load_bf16x2_u32(ln2_b, c));
        const float2 ln2_val =
            bf16x2_bits_to_f32x2(f32x2_to_bf16x2_bits(fmaf((x.x - mean1) * inv_std1, w2.x, b2.x),
                                                      fmaf((x.y - mean1) * inv_std1, w2.y, b2.y)));
        const float2 px = bf16x2_bits_to_f32x2(load_bf16x2_u32(pos_x_row, c));
        const float2 py = bf16x2_bits_to_f32x2(load_bf16x2_u32(pos_y_row, c));
        const float2 pos_val = bf16x2_bits_to_f32x2(f32x2_to_bf16x2_bits(px.x + py.x, px.y + py.y));
        const uint32_t after_pos =
            f32x2_to_bf16x2_bits(ln2_val.x + pos_val.x, ln2_val.y + pos_val.y);
        s_u32[c] = after_pos;
        const float2 ap = bf16x2_bits_to_f32x2(after_pos);
        sum2 += ap.x + ap.y;
    }

    const float mean2 = block_sum<kWarps8>(sum2) * inv_dim;

    // Stage 4: LN3 (pos_norm) two-pass centered variance.
    float var2 = 0.0F;
    for (int c = static_cast<int>(threadIdx.x); c < half_dim; c += kThreads256) {
        const float2 x = bf16x2_bits_to_f32x2(s_u32[c]);
        const float dx = x.x - mean2;
        const float dy = x.y - mean2;
        var2 = fmaf(dx, dx, fmaf(dy, dy, var2));
    }
    const float inv_std2 = 1.0F / sqrtf((block_sum<kWarps8>(var2) * inv_dim) + ln_eps);

    // Stage 5: LN3 affine -> BF16, accumulate mean-square for unweighted RMSNorm.
    float ss = 0.0F;
    for (int c = static_cast<int>(threadIdx.x); c < half_dim; c += kThreads256) {
        const float2 x = bf16x2_bits_to_f32x2(s_u32[c]);
        const float2 w3 = bf16x2_bits_to_f32x2(load_bf16x2_u32(pos_norm_w, c));
        const float2 b3 = bf16x2_bits_to_f32x2(load_bf16x2_u32(pos_norm_b, c));
        const uint32_t ln3_bits = f32x2_to_bf16x2_bits(fmaf((x.x - mean2) * inv_std2, w3.x, b3.x),
                                                       fmaf((x.y - mean2) * inv_std2, w3.y, b3.y));
        s_u32[c] = ln3_bits;
        const float2 v = bf16x2_bits_to_f32x2(ln3_bits);
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, ss));
    }

    const float inv_rms = 1.0F / sqrtf((block_sum<kWarps8>(ss) * inv_dim) + rms_eps);

    // Stage 6: unweighted RMSNorm output -> d_out.
    __nv_bfloat16* const out_row = d_out + (row * e);
    for (int c = static_cast<int>(threadIdx.x); c < half_dim; c += kThreads256) {
        const float2 v = bf16x2_bits_to_f32x2(s_u32[c]);
        store_bf16x2_u32(out_row, c, f32x2_to_bf16x2_bits(v.x * inv_rms, v.y * inv_rms));
    }

    warp::kernels::pdl_launch_dependents();
}

// Gate B (B1) winner: single fused f32 -> bf16 + tail zero-pad + RMSNorm_unweighted(640, eps=1e-6).
// 160 threads (5 warps) = 1 float4 (4 samples) per thread, 0 dynamic SMEM, 0 local stack.
__global__ void __launch_bounds__(kThreads160)
    unified_audio_frame_rmsnorm_640_bf16_kernel(const float* __restrict__ d_pcm,
                                                const UnifiedAudioClipDesc* __restrict__ d_clips,
                                                int num_clips, uint64_t single_num_samples,
                                                __nv_bfloat16* __restrict__ d_out, float rms_eps) {
    warp::kernels::pdl_wait();

    const int token = static_cast<int>(blockIdx.x);
    uint64_t pcm_off = 0ULL;
    uint64_t num_samples = 0ULL;
    uint64_t local_tok = 0ULL;
    resolve_audio_token(token, d_clips, num_clips, single_num_samples, pcm_off, num_samples,
                        local_tok);

    const float* const clip_pcm = d_pcm + pcm_off;
    const uint64_t frame_base = local_tok * static_cast<uint64_t>(kAudioFastSamplesPerToken);
    const uint64_t elem_base = frame_base + (static_cast<uint64_t>(threadIdx.x) * 4ULL);

    uint32_t u0 = 0U;
    uint32_t u1 = 0U;
    if ((frame_base + static_cast<uint64_t>(kAudioFastSamplesPerToken)) <= num_samples) {
        const float4 raw = *reinterpret_cast<const float4*>(clip_pcm + elem_base);
        u0 = f32x2_to_bf16x2_bits(raw.x, raw.y);
        u1 = f32x2_to_bf16x2_bits(raw.z, raw.w);
    } else {
        const float s0 = (elem_base < num_samples) ? clip_pcm[elem_base] : 0.0F;
        const float s1 = ((elem_base + 1ULL) < num_samples) ? clip_pcm[elem_base + 1ULL] : 0.0F;
        const float s2 = ((elem_base + 2ULL) < num_samples) ? clip_pcm[elem_base + 2ULL] : 0.0F;
        const float s3 = ((elem_base + 3ULL) < num_samples) ? clip_pcm[elem_base + 3ULL] : 0.0F;
        u0 = f32x2_to_bf16x2_bits(s0, s1);
        u1 = f32x2_to_bf16x2_bits(s2, s3);
    }

    const float2 f0 = bf16x2_bits_to_f32x2(u0);
    const float2 f1 = bf16x2_bits_to_f32x2(u1);
    const float ss = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, f1.y * f1.y)));
    const float total_ss = block_sum<kWarps5>(ss);
    const float inv_rms =
        1.0F / sqrtf((total_ss / static_cast<float>(kAudioFastSamplesPerToken)) + rms_eps);

    const uint32_t out0 = f32x2_to_bf16x2_bits(f0.x * inv_rms, f0.y * inv_rms);
    const uint32_t out1 = f32x2_to_bf16x2_bits(f1.x * inv_rms, f1.y * inv_rms);
    __nv_bfloat16* const dst_row =
        d_out + (static_cast<size_t>(token) * static_cast<size_t>(kAudioFastSamplesPerToken));
    reinterpret_cast<uint2*>(dst_row)[threadIdx.x] = make_uint2(out0, out1);

    warp::kernels::pdl_launch_dependents();
}

__global__ void __launch_bounds__(kThreads128) unified_audio_frame_rmsnorm_generic_bf16_kernel(
    const float* __restrict__ d_pcm, const UnifiedAudioClipDesc* __restrict__ d_clips,
    int num_clips, uint64_t single_num_samples, __nv_bfloat16* __restrict__ d_out,
    int samples_per_token, float rms_eps) {
    warp::kernels::pdl_wait();

    extern __shared__ uint4 s_smem[];
    auto* const s_bf16 = reinterpret_cast<__nv_bfloat16*>(s_smem);

    const int token = static_cast<int>(blockIdx.x);
    uint64_t pcm_off = 0ULL;
    uint64_t num_samples = 0ULL;
    uint64_t local_tok = 0ULL;
    resolve_audio_token(token, d_clips, num_clips, single_num_samples, pcm_off, num_samples,
                        local_tok);

    const float* const clip_pcm = d_pcm + pcm_off;
    const uint64_t frame_base = local_tok * static_cast<uint64_t>(samples_per_token);

    float ss = 0.0F;
    for (int c = static_cast<int>(threadIdx.x); c < samples_per_token; c += kThreads128) {
        const uint64_t idx = frame_base + static_cast<uint64_t>(c);
        const float raw = (idx < num_samples) ? clip_pcm[idx] : 0.0F;
        const __nv_bfloat16 bf = __float2bfloat16_rn(raw);
        s_bf16[c] = bf;
        const float v = __bfloat162float(bf);
        ss = fmaf(v, v, ss);
    }

    const float inv_rms =
        1.0F / sqrtf((block_sum<kWarps4>(ss) / static_cast<float>(samples_per_token)) + rms_eps);
    __nv_bfloat16* const dst_row =
        d_out + (static_cast<size_t>(token) * static_cast<size_t>(samples_per_token));
    for (int c = static_cast<int>(threadIdx.x); c < samples_per_token; c += kThreads128) {
        dst_row[c] = __float2bfloat16_rn(__bfloat162float(s_bf16[c]) * inv_rms);
    }

    warp::kernels::pdl_launch_dependents();
}

// -----------------------------------------------------------------------------
// Bisectable Golden-Trace Kernels (invoked only when trace hooks are attached)
// -----------------------------------------------------------------------------

template <bool kVec16>
__global__ void __launch_bounds__(kThreads256)
    unified_vision_gather_bf16_kernel(const uint8_t* __restrict__ d_rgb8,
                                      const UnifiedImageDesc* __restrict__ d_imgs, int num_images,
                                      int single_width, int single_grid_w, int patch_side,
                                      __nv_bfloat16* __restrict__ d_patches_bf16) {
    warp::kernels::pdl_wait();

    const int token = static_cast<int>(blockIdx.x);
    uint64_t rgb_off = 0ULL;
    int img_w = 0;
    int bx = 0;
    int by = 0;
    resolve_image_token(token, d_imgs, num_images, single_width, single_grid_w, rgb_off, img_w, bx,
                        by);

    const int row_bytes = patch_side * 3;
    const int patch_dim = patch_side * row_bytes;
    const auto img_row_bytes = static_cast<size_t>(img_w) * 3U;
    const auto patch_col_bytes = static_cast<size_t>(bx) * static_cast<size_t>(row_bytes);
    __nv_bfloat16* const dst_row = d_patches_bf16 + (static_cast<size_t>(token) * patch_dim);

    if constexpr (kVec16) {
        auto* const dst_u32 = reinterpret_cast<uint32_t*>(dst_row);
        const int row_vecs = row_bytes / 16;
        const int total_vecs = patch_side * row_vecs;
        for (int v = static_cast<int>(threadIdx.x); v < total_vecs; v += kThreads256) {
            const int dy = v / row_vecs;
            const int vx = v - (dy * row_vecs);
            const size_t src_off = rgb_off +
                                   (static_cast<size_t>((by * patch_side) + dy) * img_row_bytes) +
                                   patch_col_bytes + (static_cast<size_t>(vx) * 16U);
            const uint4 raw = *reinterpret_cast<const uint4*>(d_rgb8 + src_off);
            uint32_t* const out = dst_u32 + (v * 8);
            unpack_u32_rgb_to_bf16x2(raw.x, out);
            unpack_u32_rgb_to_bf16x2(raw.y, out + 2);
            unpack_u32_rgb_to_bf16x2(raw.z, out + 4);
            unpack_u32_rgb_to_bf16x2(raw.w, out + 6);
        }
    } else {
        for (int idx = static_cast<int>(threadIdx.x); idx < patch_dim; idx += kThreads256) {
            const int dy = idx / row_bytes;
            const int rx = idx - (dy * row_bytes);
            const size_t src_off = rgb_off +
                                   (static_cast<size_t>((by * patch_side) + dy) * img_row_bytes) +
                                   patch_col_bytes + static_cast<size_t>(rx);
            dst_row[idx] = __float2bfloat16_rn(static_cast<float>(d_rgb8[src_off]) * kInv255);
        }
    }

    warp::kernels::pdl_launch_dependents();
}

__global__ void __launch_bounds__(kThreads256)
    unified_layernorm_bf16_kernel(const __nv_bfloat16* __restrict__ src,
                                  const __nv_bfloat16* __restrict__ weight,
                                  const __nv_bfloat16* __restrict__ bias,
                                  __nv_bfloat16* __restrict__ dst, int dim, float eps) {
    warp::kernels::pdl_wait();

    extern __shared__ uint4 s_smem[];
    auto* const s_u32 = reinterpret_cast<uint32_t*>(s_smem);

    const auto row = static_cast<size_t>(blockIdx.x);
    const __nv_bfloat16* const s_row = src + (row * static_cast<size_t>(dim));
    __nv_bfloat16* const d_row = dst + (row * static_cast<size_t>(dim));
    const int half_dim = dim / 2;

    float sum = 0.0F;
    for (int c = static_cast<int>(threadIdx.x); c < half_dim; c += kThreads256) {
        const uint32_t bits = load_bf16x2_u32(s_row, c);
        s_u32[c] = bits;
        const float2 x = bf16x2_bits_to_f32x2(bits);
        sum += x.x + x.y;
    }

    const float inv_dim = 1.0F / static_cast<float>(dim);
    const float mean = block_sum<kWarps8>(sum) * inv_dim;

    float var_sum = 0.0F;
    for (int c = static_cast<int>(threadIdx.x); c < half_dim; c += kThreads256) {
        const float2 x = bf16x2_bits_to_f32x2(s_u32[c]);
        const float dx = x.x - mean;
        const float dy = x.y - mean;
        var_sum = fmaf(dx, dx, fmaf(dy, dy, var_sum));
    }

    const float inv_std = 1.0F / sqrtf((block_sum<kWarps8>(var_sum) * inv_dim) + eps);
    for (int c = static_cast<int>(threadIdx.x); c < half_dim; c += kThreads256) {
        const float2 x = bf16x2_bits_to_f32x2(s_u32[c]);
        const float2 w = bf16x2_bits_to_f32x2(load_bf16x2_u32(weight, c));
        const float2 b = bf16x2_bits_to_f32x2(load_bf16x2_u32(bias, c));
        const float o0 = fmaf((x.x - mean) * inv_std, w.x, b.x);
        const float o1 = fmaf((x.y - mean) * inv_std, w.y, b.y);
        store_bf16x2_u32(d_row, c, f32x2_to_bf16x2_bits(o0, o1));
    }

    warp::kernels::pdl_launch_dependents();
}

__global__ void __launch_bounds__(kThreads256)
    unified_add_bias_bf16_kernel(const __nv_bfloat16* __restrict__ d_src,
                                 const __nv_bfloat16* __restrict__ bias,
                                 __nv_bfloat16* __restrict__ d_out, int dim) {
    warp::kernels::pdl_wait();

    const auto row = static_cast<size_t>(blockIdx.x);
    const auto d = static_cast<size_t>(dim);
    const int half_dim = dim / 2;
    const __nv_bfloat16* const src_row = d_src + (row * d);
    __nv_bfloat16* const out_row = d_out + (row * d);

    for (int c = static_cast<int>(threadIdx.x); c < half_dim; c += kThreads256) {
        const float2 x = bf16x2_bits_to_f32x2(load_bf16x2_u32(src_row, c));
        const float2 b = bf16x2_bits_to_f32x2(load_bf16x2_u32(bias, c));
        store_bf16x2_u32(out_row, c, f32x2_to_bf16x2_bits(x.x + b.x, x.y + b.y));
    }

    warp::kernels::pdl_launch_dependents();
}

__global__ void __launch_bounds__(kThreads256)
    unified_add_pos2d_bf16_kernel(const __nv_bfloat16* __restrict__ src,
                                  const __nv_bfloat16* __restrict__ pos_emb,
                                  const UnifiedImageDesc* __restrict__ d_imgs, int num_images,
                                  int single_grid_w, __nv_bfloat16* __restrict__ dst,
                                  int embed_dim) {
    warp::kernels::pdl_wait();

    const int token = static_cast<int>(blockIdx.x);
    uint64_t unused_rgb = 0ULL;
    int unused_w = 0;
    int bx = 0;
    int by = 0;
    resolve_image_token(token, d_imgs, num_images, 0, single_grid_w, unused_rgb, unused_w, bx, by);

    const auto row = static_cast<size_t>(token);
    const auto e = static_cast<size_t>(embed_dim);
    const int half_dim = embed_dim / 2;
    const __nv_bfloat16* const s_row = src + (row * e);
    const __nv_bfloat16* const pos_x_row = pos_emb + ((static_cast<size_t>(bx) * 2U) * e);
    const __nv_bfloat16* const pos_y_row = pos_emb + (((static_cast<size_t>(by) * 2U) + 1U) * e);
    __nv_bfloat16* const d_row = dst + (row * e);

    for (int c = static_cast<int>(threadIdx.x); c < half_dim; c += kThreads256) {
        const float2 x = bf16x2_bits_to_f32x2(load_bf16x2_u32(s_row, c));
        const float2 px = bf16x2_bits_to_f32x2(load_bf16x2_u32(pos_x_row, c));
        const float2 py = bf16x2_bits_to_f32x2(load_bf16x2_u32(pos_y_row, c));
        const float2 pos_val = bf16x2_bits_to_f32x2(f32x2_to_bf16x2_bits(px.x + py.x, px.y + py.y));
        store_bf16x2_u32(d_row, c, f32x2_to_bf16x2_bits(x.x + pos_val.x, x.y + pos_val.y));
    }

    warp::kernels::pdl_launch_dependents();
}

__global__ void __launch_bounds__(kThreads256)
    unified_rmsnorm_unweighted_bf16_kernel(const __nv_bfloat16* __restrict__ src,
                                           __nv_bfloat16* __restrict__ dst, int dim, float eps) {
    warp::kernels::pdl_wait();

    extern __shared__ uint4 s_smem[];
    auto* const s_u32 = reinterpret_cast<uint32_t*>(s_smem);

    const auto row = static_cast<size_t>(blockIdx.x);
    const __nv_bfloat16* const s_row = src + (row * static_cast<size_t>(dim));
    __nv_bfloat16* const d_row = dst + (row * static_cast<size_t>(dim));
    const int half_dim = dim / 2;

    float ss = 0.0F;
    for (int c = static_cast<int>(threadIdx.x); c < half_dim; c += kThreads256) {
        const uint32_t bits = load_bf16x2_u32(s_row, c);
        s_u32[c] = bits;
        const float2 x = bf16x2_bits_to_f32x2(bits);
        ss = fmaf(x.x, x.x, fmaf(x.y, x.y, ss));
    }

    const float inv_rms = 1.0F / sqrtf((block_sum<kWarps8>(ss) / static_cast<float>(dim)) + eps);
    for (int c = static_cast<int>(threadIdx.x); c < half_dim; c += kThreads256) {
        const float2 x = bf16x2_bits_to_f32x2(s_u32[c]);
        store_bf16x2_u32(d_row, c, f32x2_to_bf16x2_bits(x.x * inv_rms, x.y * inv_rms));
    }

    warp::kernels::pdl_launch_dependents();
}

} // namespace

warp_status_t launch_unified_vision_gather_ln1_bf16(
    const uint8_t* d_rgb8, const UnifiedImageDesc* d_imgs, int num_images, int single_width,
    int single_grid_w, int patch_side, const __nv_bfloat16* ln1_w, const __nv_bfloat16* ln1_b,
    __nv_bfloat16* d_out, int total_tokens, float ln_eps, cudaStream_t stream) noexcept {
    if (d_rgb8 == nullptr || ln1_w == nullptr || ln1_b == nullptr || d_out == nullptr ||
        num_images <= 0 || patch_side <= 0 || total_tokens <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    if (num_images > 1 && d_imgs == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    if (num_images == 1 && (single_width <= 0 || single_grid_w <= 0)) {
        return WARP_ERR_INVALID_ARG;
    }

    const int patch_dim = patch_side * patch_side * 3;
    const size_t smem = static_cast<size_t>(patch_dim) * sizeof(__nv_bfloat16);
    const dim3 grid(static_cast<uint32_t>(total_tokens));
    const dim3 block(kThreads256);

    const bool vec16_ok = (((patch_side * 3) % 16) == 0) && is_aligned_16(d_rgb8) &&
                          is_aligned_4(ln1_w) && is_aligned_4(ln1_b) && is_aligned_4(d_out);
    if (vec16_ok) {
        return warp::kernels::launch_pdl(unified_vision_gather_ln1_bf16_kernel<true>, grid, block,
                                         smem, stream, d_rgb8, d_imgs, num_images, single_width,
                                         single_grid_w, patch_side, ln1_w, ln1_b, d_out, ln_eps);
    }
    return warp::kernels::launch_pdl(unified_vision_gather_ln1_bf16_kernel<false>, grid, block,
                                     smem, stream, d_rgb8, d_imgs, num_images, single_width,
                                     single_grid_w, patch_side, ln1_w, ln1_b, d_out, ln_eps);
}

warp_status_t launch_unified_vision_post_dense_fused(
    const __nv_bfloat16* d_dense_out, const __nv_bfloat16* dense_bias, const __nv_bfloat16* ln2_w,
    const __nv_bfloat16* ln2_b, const __nv_bfloat16* pos_emb, const __nv_bfloat16* pos_norm_w,
    const __nv_bfloat16* pos_norm_b, const UnifiedImageDesc* d_imgs, int num_images,
    int single_grid_w, __nv_bfloat16* d_out, int total_tokens, int embed_dim, float ln_eps,
    float rms_eps, cudaStream_t stream) noexcept {
    if (d_dense_out == nullptr || dense_bias == nullptr || ln2_w == nullptr || ln2_b == nullptr ||
        pos_emb == nullptr || pos_norm_w == nullptr || pos_norm_b == nullptr || d_out == nullptr ||
        num_images <= 0 || total_tokens <= 0 || embed_dim <= 0 || (embed_dim % 2) != 0 ||
        !is_aligned_4(d_dense_out) || !is_aligned_4(dense_bias) || !is_aligned_4(ln2_w) ||
        !is_aligned_4(ln2_b) || !is_aligned_4(pos_emb) || !is_aligned_4(pos_norm_w) ||
        !is_aligned_4(pos_norm_b) || !is_aligned_4(d_out)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (num_images > 1 && d_imgs == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    if (num_images == 1 && single_grid_w <= 0) {
        return WARP_ERR_INVALID_ARG;
    }

    const size_t smem = static_cast<size_t>(embed_dim) * sizeof(__nv_bfloat16);
    return warp::kernels::launch_pdl(
        unified_vision_post_dense_fused_kernel, dim3(static_cast<uint32_t>(total_tokens)),
        dim3(kThreads256), smem, stream, d_dense_out, dense_bias, ln2_w, ln2_b, pos_emb, pos_norm_w,
        pos_norm_b, d_imgs, num_images, single_grid_w, d_out, embed_dim, ln_eps, rms_eps);
}

warp_status_t launch_unified_audio_frame_rmsnorm_bf16(const float* d_pcm,
                                                      const UnifiedAudioClipDesc* d_clips,
                                                      int num_clips, uint64_t single_num_samples,
                                                      __nv_bfloat16* d_out, int total_tokens,
                                                      int samples_per_token, float rms_eps,
                                                      cudaStream_t stream) noexcept {
    if (d_pcm == nullptr || d_out == nullptr || num_clips <= 0 || total_tokens <= 0 ||
        samples_per_token <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    if (num_clips > 1 && d_clips == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    if (num_clips == 1 && single_num_samples == 0ULL) {
        return WARP_ERR_INVALID_ARG;
    }

    const dim3 grid(static_cast<uint32_t>(total_tokens));
    if (samples_per_token == kAudioFastSamplesPerToken && is_aligned_16(d_pcm) &&
        is_aligned_16(d_out)) {
        return warp::kernels::launch_pdl(unified_audio_frame_rmsnorm_640_bf16_kernel, grid,
                                         dim3(kThreads160), 0U, stream, d_pcm, d_clips, num_clips,
                                         single_num_samples, d_out, rms_eps);
    }

    const size_t smem = static_cast<size_t>(samples_per_token) * sizeof(__nv_bfloat16);
    return warp::kernels::launch_pdl(unified_audio_frame_rmsnorm_generic_bf16_kernel, grid,
                                     dim3(kThreads128), smem, stream, d_pcm, d_clips, num_clips,
                                     single_num_samples, d_out, samples_per_token, rms_eps);
}

warp_status_t launch_unified_vision_gather_bf16(const uint8_t* d_rgb8,
                                                const UnifiedImageDesc* d_imgs, int num_images,
                                                int single_width, int single_grid_w, int patch_side,
                                                __nv_bfloat16* d_patches_bf16, int total_tokens,
                                                cudaStream_t stream) noexcept {
    if (d_rgb8 == nullptr || d_patches_bf16 == nullptr || num_images <= 0 || patch_side <= 0 ||
        total_tokens <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    if (num_images > 1 && d_imgs == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    if (num_images == 1 && (single_width <= 0 || single_grid_w <= 0)) {
        return WARP_ERR_INVALID_ARG;
    }

    const dim3 grid(static_cast<uint32_t>(total_tokens));
    const dim3 block(kThreads256);
    const bool vec16_ok =
        (((patch_side * 3) % 16) == 0) && is_aligned_16(d_rgb8) && is_aligned_4(d_patches_bf16);
    if (vec16_ok) {
        return warp::kernels::launch_pdl(unified_vision_gather_bf16_kernel<true>, grid, block, 0U,
                                         stream, d_rgb8, d_imgs, num_images, single_width,
                                         single_grid_w, patch_side, d_patches_bf16);
    }
    return warp::kernels::launch_pdl(unified_vision_gather_bf16_kernel<false>, grid, block, 0U,
                                     stream, d_rgb8, d_imgs, num_images, single_width,
                                     single_grid_w, patch_side, d_patches_bf16);
}

warp_status_t launch_unified_layernorm_bf16(const __nv_bfloat16* src, const __nv_bfloat16* weight,
                                            const __nv_bfloat16* bias, __nv_bfloat16* dst, int rows,
                                            int dim, float eps, cudaStream_t stream) noexcept {
    if (src == nullptr || weight == nullptr || bias == nullptr || dst == nullptr || rows <= 0 ||
        dim <= 0 || (dim % 2) != 0 || !is_aligned_4(src) || !is_aligned_4(weight) ||
        !is_aligned_4(bias) || !is_aligned_4(dst)) {
        return WARP_ERR_INVALID_ARG;
    }
    const size_t smem = static_cast<size_t>(dim) * sizeof(__nv_bfloat16);
    return warp::kernels::launch_pdl(unified_layernorm_bf16_kernel,
                                     dim3(static_cast<uint32_t>(rows)), dim3(kThreads256), smem,
                                     stream, src, weight, bias, dst, dim, eps);
}

warp_status_t launch_unified_add_bias_bf16(const __nv_bfloat16* d_src, const __nv_bfloat16* bias,
                                           __nv_bfloat16* d_out, int rows, int dim,
                                           cudaStream_t stream) noexcept {
    if (d_src == nullptr || bias == nullptr || d_out == nullptr || rows <= 0 || dim <= 0 ||
        (dim % 2) != 0 || !is_aligned_4(d_src) || !is_aligned_4(bias) || !is_aligned_4(d_out)) {
        return WARP_ERR_INVALID_ARG;
    }
    return warp::kernels::launch_pdl(unified_add_bias_bf16_kernel,
                                     dim3(static_cast<uint32_t>(rows)), dim3(kThreads256), 0U,
                                     stream, d_src, bias, d_out, dim);
}

warp_status_t launch_unified_add_pos2d_bf16(const __nv_bfloat16* src, const __nv_bfloat16* pos_emb,
                                            const UnifiedImageDesc* d_imgs, int num_images,
                                            int single_grid_w, __nv_bfloat16* dst, int total_tokens,
                                            int embed_dim, cudaStream_t stream) noexcept {
    if (src == nullptr || pos_emb == nullptr || dst == nullptr || num_images <= 0 ||
        total_tokens <= 0 || embed_dim <= 0 || (embed_dim % 2) != 0 || !is_aligned_4(src) ||
        !is_aligned_4(pos_emb) || !is_aligned_4(dst)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (num_images > 1 && d_imgs == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    if (num_images == 1 && single_grid_w <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    return warp::kernels::launch_pdl(
        unified_add_pos2d_bf16_kernel, dim3(static_cast<uint32_t>(total_tokens)), dim3(kThreads256),
        0U, stream, src, pos_emb, d_imgs, num_images, single_grid_w, dst, embed_dim);
}

warp_status_t launch_unified_rmsnorm_unweighted_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst,
                                                     int rows, int dim, float eps,
                                                     cudaStream_t stream) noexcept {
    if (src == nullptr || dst == nullptr || rows <= 0 || dim <= 0 || (dim % 2) != 0 ||
        !is_aligned_4(src) || !is_aligned_4(dst)) {
        return WARP_ERR_INVALID_ARG;
    }
    const size_t smem = static_cast<size_t>(dim) * sizeof(__nv_bfloat16);
    return warp::kernels::launch_pdl(unified_rmsnorm_unweighted_bf16_kernel,
                                     dim3(static_cast<uint32_t>(rows)), dim3(kThreads256), smem,
                                     stream, src, dst, dim, eps);
}

} // namespace warp::encoders::unified_embedder::detail
