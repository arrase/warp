#include "qwen_vit/qwen_vit.hpp"

#include "warp/kernels/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace warp::encoders::qwen_vit {
namespace {

inline constexpr int kBlockThreads128 = 128;
inline constexpr int kBlockThreads256 = 256;
inline constexpr int kWarpsPerBlock128 = 4;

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

__device__ __forceinline__ float gelu_pytorch_tanh(float g) noexcept {
    constexpr float kSqrt2OverPi = 0.7978845608028654F;
    constexpr float kCubicCoeff = 0.044715F;
    const float inner = kSqrt2OverPi * fmaf(kCubicCoeff * (g * g), g, g);
    if (inner < 0.0F) {
        return g / (1.0F + expf(-2.0F * inner));
    }
    return 0.5F * g * (1.0F + tanhf(inner));
}

__device__ __forceinline__ float gelu_exact_erf(float x) noexcept {
    constexpr float kInvSqrt2 = 0.7071067811865475244F;
    return 0.5F * x * (1.0F + erff(x * kInvSqrt2));
}

__device__ __forceinline__ int find_image_idx(const detail::QwenImagePatchDesc* d_imgs,
                                              int num_images, int p_global) noexcept {
    int lo = 0;
    int hi = num_images - 1;
    while (lo < hi) {
        const int mid = lo + ((hi - lo) >> 1);
        const int end_p = d_imgs[mid].patch_offset + (d_imgs[mid].grid_w * d_imgs[mid].grid_h);
        if (p_global < end_p) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    return lo;
}

__device__ __forceinline__ void decode_merge_block_rc(int local_p, int grid_w, int merge_size,
                                                      int& out_py, int& out_px) noexcept {
    const int blocks_w = grid_w / merge_size;
    const int merge_unit = merge_size * merge_size;
    const int in_col = local_p % merge_size;
    const int in_row = (local_p / merge_size) % merge_size;
    const int block_col = (local_p / merge_unit) % blocks_w;
    const int block_row = local_p / (merge_unit * blocks_w);
    out_py = (block_row * merge_size) + in_row;
    out_px = (block_col * merge_size) + in_col;
}

// 0. Static-image Conv3d -> Conv2d temporal weight fold: [out, 3, T, P, P] -> HWC [out, P*P*3].
__global__ void __launch_bounds__(kBlockThreads256)
    qwen_fold_patch_embed_weight_bf16_kernel(const __nv_bfloat16* src_conv3d,
                                             __nv_bfloat16* dst_folded_hwc, int hidden_size,
                                             int temporal_patch_size, int patch_size) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    const int64_t p = static_cast<int64_t>(patch_size);
    const int64_t t_dim = static_cast<int64_t>(temporal_patch_size);
    const int64_t row_elems = p * p * 3LL;
    const int64_t total = static_cast<int64_t>(hidden_size) * row_elems;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(kBlockThreads256);

    for (int64_t idx = (static_cast<int64_t>(blockIdx.x) * kBlockThreads256) +
                       static_cast<int64_t>(threadIdx.x);
         idx < total; idx += stride) {
        const int64_t o = idx / row_elems;
        const int64_t rem = idx - (o * row_elems);
        const int64_t c = rem % 3LL;
        const int64_t pix = rem / 3LL;
        const int64_t dy = pix / p;
        const int64_t dx = pix - (dy * p);

        float acc = 0.0F;
        for (int64_t t = 0LL; t < t_dim; ++t) {
            const int64_t src_idx = ((((((o * 3LL) + c) * t_dim) + t) * p) + dy) * p + dx;
            acc += __bfloat162float(src_conv3d[src_idx]);
        }
        dst_folded_hwc[idx] = __float2bfloat16_rn(acc);
    }
}

// 1. Direct RGB8 -> 2x2 merge-block patch gather + (v - 127.5) / 127.5 BF16 scaling
//    into folded temporal HWC layout [row_count, P*P*3] (768 elems/patch).
__global__ void __launch_bounds__(kBlockThreads256)
    qwen_patch_rows_k(const uint8_t* d_rgb8, const detail::QwenImagePatchDesc* d_imgs,
                      int num_images, int patch_size, int merge_size, int row_start,
                      __nv_bfloat16* d_patches_bf16) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    const int p_local = static_cast<int>(blockIdx.x);
    const int p_global = row_start + p_local;
    const int img_idx = find_image_idx(d_imgs, num_images, p_global);
    const detail::QwenImagePatchDesc img = d_imgs[img_idx];

    int py = 0;
    int px = 0;
    decode_merge_block_rc(p_global - img.patch_offset, img.grid_w, merge_size, py, px);

    const int patch_elems = patch_size * patch_size * 3;
    __nv_bfloat16* const dst =
        d_patches_bf16 + (static_cast<int64_t>(p_local) * static_cast<int64_t>(patch_elems));

    for (int idx = static_cast<int>(threadIdx.x); idx < patch_elems; idx += kBlockThreads256) {
        const int c = idx % 3;
        const int pix = idx / 3;
        const int dy = pix / patch_size;
        const int dx = pix - (dy * patch_size);
        const int img_y = (py * patch_size) + dy;
        const int img_x = (px * patch_size) + dx;
        const int64_t src_off =
            static_cast<int64_t>(img.rgb8_byte_offset) +
            (((static_cast<int64_t>(img_y) * static_cast<int64_t>(img.width)) + img_x) * 3LL) +
            static_cast<int64_t>(c);
        const float scaled = (static_cast<float>(d_rgb8[src_off]) - 127.5F) / 127.5F;
        dst[idx] = __float2bfloat16_rn(scaled);
    }
}

// 2. On-the-fly FP32 bilinear (align_corners=True) interpolation of 48x48 pos_embed + optional
//    fused patch_embed.proj.bias add.
template <bool kAddBias>
__global__ void __launch_bounds__(kBlockThreads128)
    qwen_add_bias_pos_embed_bilinear_bf16_kernel(
        const __nv_bfloat16* src, const __nv_bfloat16* proj_bias, const __nv_bfloat16* pos_embed,
        const detail::QwenImagePatchDesc* d_imgs, int num_images, int merge_size, int pos_grid_side,
        int row_start, int hidden_size, __nv_bfloat16* dst) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    const int p_local = static_cast<int>(blockIdx.x);
    const int p_global = row_start + p_local;
    const int img_idx = find_image_idx(d_imgs, num_images, p_global);
    const detail::QwenImagePatchDesc img = d_imgs[img_idx];

    int py = 0;
    int px = 0;
    decode_merge_block_rc(p_global - img.patch_offset, img.grid_w, merge_size, py, px);

    const float denom_h = static_cast<float>((img.grid_h > 1) ? (img.grid_h - 1) : 1);
    const float denom_w = static_cast<float>((img.grid_w > 1) ? (img.grid_w - 1) : 1);
    const float side_m1 = static_cast<float>(pos_grid_side - 1);

    const float src_h = (static_cast<float>(py) * side_m1) / denom_h;
    const float fl_h = floorf(src_h);
    const int fl_hi = static_cast<int>(fl_h);
    const int h0 = max(0, min(pos_grid_side - 1, fl_hi));
    const int h1 = max(0, min(pos_grid_side - 1, fl_hi + 1));
    const float wh0 = fmaxf(1.0F - fabsf(src_h - fl_h), 0.0F);
    const float wh1 = fmaxf(1.0F - fabsf(src_h - (fl_h + 1.0F)), 0.0F);

    const float src_w = (static_cast<float>(px) * side_m1) / denom_w;
    const float fl_w = floorf(src_w);
    const int fl_wi = static_cast<int>(fl_w);
    const int w0 = max(0, min(pos_grid_side - 1, fl_wi));
    const int w1 = max(0, min(pos_grid_side - 1, fl_wi + 1));
    const float ww0 = fmaxf(1.0F - fabsf(src_w - fl_w), 0.0F);
    const float ww1 = fmaxf(1.0F - fabsf(src_w - (fl_w + 1.0F)), 0.0F);

    const float c00 = wh0 * ww0;
    const float c01 = wh0 * ww1;
    const float c10 = wh1 * ww0;
    const float c11 = wh1 * ww1;

    const auto e64 = static_cast<int64_t>(hidden_size);
    const auto side64 = static_cast<int64_t>(pos_grid_side);
    const __nv_bfloat16* const r00 =
        pos_embed + (((static_cast<int64_t>(h0) * side64) + static_cast<int64_t>(w0)) * e64);
    const __nv_bfloat16* const r01 =
        pos_embed + (((static_cast<int64_t>(h0) * side64) + static_cast<int64_t>(w1)) * e64);
    const __nv_bfloat16* const r10 =
        pos_embed + (((static_cast<int64_t>(h1) * side64) + static_cast<int64_t>(w0)) * e64);
    const __nv_bfloat16* const r11 =
        pos_embed + (((static_cast<int64_t>(h1) * side64) + static_cast<int64_t>(w1)) * e64);

    const __nv_bfloat16* const s_row = src + (static_cast<int64_t>(p_local) * e64);
    __nv_bfloat16* const d_row = dst + (static_cast<int64_t>(p_local) * e64);

    for (int c = static_cast<int>(threadIdx.x); c < hidden_size; c += kBlockThreads128) {
        float pe = __bfloat162float(s_row[c]);
        if constexpr (kAddBias) {
            pe = __bfloat162float(__float2bfloat16_rn(pe + __bfloat162float(proj_bias[c])));
        } else {
            (void)proj_bias;
        }
        const float pos_f32 =
            fmaf(__bfloat162float(r00[c]), c00,
                 fmaf(__bfloat162float(r01[c]), c01,
                      fmaf(__bfloat162float(r10[c]), c10, __bfloat162float(r11[c]) * c11)));
        const float pos_bf = __bfloat162float(__float2bfloat16_rn(pos_f32));
        d_row[c] = __float2bfloat16_rn(pe + pos_bf);
    }
}

// 3. In-place row-wise bias add (BF16).
__global__ void __launch_bounds__(kBlockThreads256)
    qwen_bias_add_bf16_kernel(__nv_bfloat16* data, const __nv_bfloat16* bias, int cols) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    __nv_bfloat16* const d_row = data + (row * static_cast<int64_t>(cols));
    for (int c = static_cast<int>(threadIdx.x); c < cols; c += kBlockThreads256) {
        d_row[c] = __float2bfloat16_rn(__bfloat162float(d_row[c]) + __bfloat162float(bias[c]));
    }
}

// 4. Two-pass FP32 biased LayerNorm(dim, weight, bias, eps).
__global__ void __launch_bounds__(kBlockThreads128)
    qwen_layernorm_bf16_kernel(const __nv_bfloat16* src, const __nv_bfloat16* weight,
                               const __nv_bfloat16* bias, __nv_bfloat16* dst, int dim, float eps) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    extern __shared__ float s_buf[];

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const auto d64 = static_cast<int64_t>(dim);
    const __nv_bfloat16* const s_row = src + (row * d64);
    __nv_bfloat16* const d_row = dst + (row * d64);

    float sum = 0.0F;
    for (int c = static_cast<int>(threadIdx.x); c < dim; c += kBlockThreads128) {
        const float v = __bfloat162float(s_row[c]);
        s_buf[c] = v;
        sum += v;
    }
    const float mean = block_sum_128(sum) / static_cast<float>(dim);

    float var_sum = 0.0F;
    for (int c = static_cast<int>(threadIdx.x); c < dim; c += kBlockThreads128) {
        const float diff = s_buf[c] - mean;
        s_buf[c] = diff;
        var_sum = fmaf(diff, diff, var_sum);
    }
    const float inv_std = 1.0F / sqrtf((block_sum_128(var_sum) / static_cast<float>(dim)) + eps);

    for (int c = static_cast<int>(threadIdx.x); c < dim; c += kBlockThreads128) {
        const float y = fmaf(s_buf[c] * inv_std, __bfloat162float(weight[c]),
                             __bfloat162float(bias[c]));
        d_row[c] = __float2bfloat16_rn(y);
    }
}

// 5. Fused QKV bias + full-head NeoX 2D-RoPE (Q, K only; NO QK/V-norm) + zero-pad to DP.
//    Pairs [0..17] <-> [36..53] with py (row) and [18..35] <-> [54..71] with px (col).
template <int kHeadDim, int kPaddedHeadDim>
__global__ void __launch_bounds__(kBlockThreads128)
    qwen_qkv_bias_rope2d_pad_bf16_kernel(const __nv_bfloat16* qkv_src,
                                         const __nv_bfloat16* qkv_bias, const int32_t* d_pos_rc,
                                         const float2* d_rope_cos_sin, __nv_bfloat16* q_out,
                                         __nv_bfloat16* k_out, __nv_bfloat16* v_out, int64_t rows,
                                         int n_heads) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    constexpr int kSpatialDim = kHeadDim / 2;  // 36
    constexpr int kHalfSpatial = kHeadDim / 4; // 18

    const int warp = static_cast<int>(threadIdx.x >> 5U);
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int64_t flat =
        (static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(kWarpsPerBlock128)) + warp;
    const int64_t per_kind = rows * static_cast<int64_t>(n_heads);
    if (flat >= (3LL * per_kind)) {
        return;
    }

    const int which = static_cast<int>(flat / per_kind);
    const int64_t rem = flat - (static_cast<int64_t>(which) * per_kind);
    const int64_t row = rem / static_cast<int64_t>(n_heads);
    const int64_t head = rem - (row * static_cast<int64_t>(n_heads));
    const int64_t embed = static_cast<int64_t>(n_heads) * static_cast<int64_t>(kHeadDim);
    const int64_t kind_head_off =
        (static_cast<int64_t>(which) * embed) + (head * static_cast<int64_t>(kHeadDim));

    const __nv_bfloat16* const src = qkv_src + (row * 3LL * embed) + kind_head_off;
    __nv_bfloat16* const dst_base = (which == 0) ? q_out : ((which == 1) ? k_out : v_out);
    __nv_bfloat16* const dst = dst_base + (((row * static_cast<int64_t>(n_heads)) + head) *
                                           static_cast<int64_t>(kPaddedHeadDim));

    if (lane < kHalfSpatial) {
        const __nv_bfloat16* const b = qkv_bias + kind_head_off;
        const float h0 = __bfloat162float(src[lane]) + __bfloat162float(b[lane]);
        const float w0 =
            __bfloat162float(src[lane + kHalfSpatial]) + __bfloat162float(b[lane + kHalfSpatial]);
        const float h1 =
            __bfloat162float(src[kSpatialDim + lane]) + __bfloat162float(b[kSpatialDim + lane]);
        const float w1 = __bfloat162float(src[kSpatialDim + lane + kHalfSpatial]) +
                         __bfloat162float(b[kSpatialDim + lane + kHalfSpatial]);

        if (which < 2) {
            const int py = d_pos_rc[row * 2LL];
            const int px = d_pos_rc[(row * 2LL) + 1LL];
            const float2 cs_h = d_rope_cos_sin[(static_cast<int64_t>(py) * kHalfSpatial) + lane];
            const float2 cs_w = d_rope_cos_sin[(static_cast<int64_t>(px) * kHalfSpatial) + lane];

            dst[lane] = __float2bfloat16_rn(fmaf(h0, cs_h.x, -(h1 * cs_h.y)));
            dst[lane + kHalfSpatial] = __float2bfloat16_rn(fmaf(w0, cs_w.x, -(w1 * cs_w.y)));
            dst[kSpatialDim + lane] = __float2bfloat16_rn(fmaf(h1, cs_h.x, h0 * cs_h.y));
            dst[kSpatialDim + lane + kHalfSpatial] =
                __float2bfloat16_rn(fmaf(w1, cs_w.x, w0 * cs_w.y));
        } else {
            dst[lane] = __float2bfloat16_rn(h0);
            dst[lane + kHalfSpatial] = __float2bfloat16_rn(w0);
            dst[kSpatialDim + lane] = __float2bfloat16_rn(h1);
            dst[kSpatialDim + lane + kHalfSpatial] = __float2bfloat16_rn(w1);
        }
    }

    if constexpr (kPaddedHeadDim > kHeadDim) {
        if (lane < (kPaddedHeadDim - kHeadDim)) {
            dst[kHeadDim + lane] = __float2bfloat16_rn(0.0F);
        }
    }
}

// 6. Fused proj.bias + residual -> write d_h -> two-pass FP32 biased LayerNorm(norm2).
__global__ void __launch_bounds__(kBlockThreads128)
    qwen_bias_res_layernorm_bf16_kernel(__nv_bfloat16* d_h, const __nv_bfloat16* branch_out,
                                        const __nv_bfloat16* branch_bias,
                                        const __nv_bfloat16* norm_w, const __nv_bfloat16* norm_b,
                                        __nv_bfloat16* d_norm_out, int hidden_size, float eps) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    extern __shared__ float s_buf[];

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const auto e64 = static_cast<int64_t>(hidden_size);
    __nv_bfloat16* const h_row = d_h + (row * e64);
    const __nv_bfloat16* const b_row = branch_out + (row * e64);
    __nv_bfloat16* const n_row = d_norm_out + (row * e64);

    float sum = 0.0F;
    for (int c = static_cast<int>(threadIdx.x); c < hidden_size; c += kBlockThreads128) {
        const float pb = __bfloat162float(
            __float2bfloat16_rn(__bfloat162float(b_row[c]) + __bfloat162float(branch_bias[c])));
        const __nv_bfloat16 h_bf = __float2bfloat16_rn(__bfloat162float(h_row[c]) + pb);
        h_row[c] = h_bf;
        const float hv = __bfloat162float(h_bf);
        s_buf[c] = hv;
        sum += hv;
    }
    const float mean = block_sum_128(sum) / static_cast<float>(hidden_size);

    float var_sum = 0.0F;
    for (int c = static_cast<int>(threadIdx.x); c < hidden_size; c += kBlockThreads128) {
        const float diff = s_buf[c] - mean;
        s_buf[c] = diff;
        var_sum = fmaf(diff, diff, var_sum);
    }
    const float inv_std =
        1.0F / sqrtf((block_sum_128(var_sum) / static_cast<float>(hidden_size)) + eps);

    for (int c = static_cast<int>(threadIdx.x); c < hidden_size; c += kBlockThreads128) {
        const float y = fmaf(s_buf[c] * inv_std, __bfloat162float(norm_w[c]),
                             __bfloat162float(norm_b[c]));
        n_row[c] = __float2bfloat16_rn(y);
    }
}

// 7. Fused bias + residual add into d_h in-place.
__global__ void __launch_bounds__(kBlockThreads256)
    qwen_bias_res_bf16_kernel(__nv_bfloat16* d_h, const __nv_bfloat16* branch_out,
                              const __nv_bfloat16* branch_bias, int hidden_size) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const auto e64 = static_cast<int64_t>(hidden_size);
    __nv_bfloat16* const h_row = d_h + (row * e64);
    const __nv_bfloat16* const b_row = branch_out + (row * e64);

    for (int c = static_cast<int>(threadIdx.x); c < hidden_size; c += kBlockThreads256) {
        const float bv = __bfloat162float(
            __float2bfloat16_rn(__bfloat162float(b_row[c]) + __bfloat162float(branch_bias[c])));
        h_row[c] = __float2bfloat16_rn(__bfloat162float(h_row[c]) + bv);
    }
}

// 8. In-place bias + gelu_pytorch_tanh (vectorized uint4 fast path + scalar fallback).
__device__ __forceinline__ uint32_t gelu_tanh_pair(uint32_t x_bits, uint32_t b_bits) noexcept {
    float2 x = bf16x2_bits_to_f32x2(x_bits);
    const float2 b = bf16x2_bits_to_f32x2(b_bits);
    x.x = __bfloat162float(__float2bfloat16_rn(x.x + b.x));
    x.y = __bfloat162float(__float2bfloat16_rn(x.y + b.y));
    return f32x2_to_bf16x2_bits(gelu_pytorch_tanh(x.x), gelu_pytorch_tanh(x.y));
}

__global__ void __launch_bounds__(kBlockThreads256)
    qwen_bias_gelu_tanh_bf16_vec_kernel(__nv_bfloat16* data, const __nv_bfloat16* bias, int cols) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int n_vecs = cols / 8;
    auto* const d_u4 = reinterpret_cast<uint4*>(data + (row * static_cast<int64_t>(cols)));
    const auto* const b_u4 = reinterpret_cast<const uint4*>(bias);

    for (int i = static_cast<int>(threadIdx.x); i < n_vecs; i += kBlockThreads256) {
        const uint4 xv = d_u4[i];
        const uint4 bv = b_u4[i];
        d_u4[i] = make_uint4(gelu_tanh_pair(xv.x, bv.x), gelu_tanh_pair(xv.y, bv.y),
                             gelu_tanh_pair(xv.z, bv.z), gelu_tanh_pair(xv.w, bv.w));
    }
}

__global__ void __launch_bounds__(kBlockThreads256)
    qwen_bias_gelu_tanh_bf16_scalar_kernel(__nv_bfloat16* data, const __nv_bfloat16* bias,
                                           int cols) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    __nv_bfloat16* const d_row = data + (row * static_cast<int64_t>(cols));

    for (int c = static_cast<int>(threadIdx.x); c < cols; c += kBlockThreads256) {
        const float x = __bfloat162float(
            __float2bfloat16_rn(__bfloat162float(d_row[c]) + __bfloat162float(bias[c])));
        d_row[c] = __float2bfloat16_rn(gelu_pytorch_tanh(x));
    }
}

// 9. PatchMerger bias + exact nn.GELU() (erff) into strided 2-chunk dst.
__device__ __forceinline__ uint32_t gelu_erf_pair(uint32_t x_bits, uint32_t b_bits) noexcept {
    float2 x = bf16x2_bits_to_f32x2(x_bits);
    const float2 b = bf16x2_bits_to_f32x2(b_bits);
    x.x = __bfloat162float(__float2bfloat16_rn(x.x + b.x));
    x.y = __bfloat162float(__float2bfloat16_rn(x.y + b.y));
    return f32x2_to_bf16x2_bits(gelu_exact_erf(x.x), gelu_exact_erf(x.y));
}

__global__ void __launch_bounds__(kBlockThreads256)
    qwen_merger_bias_gelu_erf_bf16_vec_kernel(const __nv_bfloat16* src, const __nv_bfloat16* bias,
                                              __nv_bfloat16* dst, int src_cols, int dst_row_stride,
                                              int dst_col_offset) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int n_vecs = src_cols / 8;
    const auto* const s_u4 =
        reinterpret_cast<const uint4*>(src + (row * static_cast<int64_t>(src_cols)));
    const auto* const b_u4 = reinterpret_cast<const uint4*>(bias);
    auto* const d_u4 = reinterpret_cast<uint4*>(dst + (row * static_cast<int64_t>(dst_row_stride)) +
                                                static_cast<int64_t>(dst_col_offset));

    for (int i = static_cast<int>(threadIdx.x); i < n_vecs; i += kBlockThreads256) {
        const uint4 xv = s_u4[i];
        const uint4 bv = b_u4[i];
        d_u4[i] = make_uint4(gelu_erf_pair(xv.x, bv.x), gelu_erf_pair(xv.y, bv.y),
                             gelu_erf_pair(xv.z, bv.z), gelu_erf_pair(xv.w, bv.w));
    }
}

__global__ void __launch_bounds__(kBlockThreads256)
    qwen_merger_bias_gelu_erf_bf16_scalar_kernel(const __nv_bfloat16* src,
                                                 const __nv_bfloat16* bias, __nv_bfloat16* dst,
                                                 int src_cols, int dst_row_stride,
                                                 int dst_col_offset) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const __nv_bfloat16* const s_row = src + (row * static_cast<int64_t>(src_cols));
    __nv_bfloat16* const d_row =
        dst + (row * static_cast<int64_t>(dst_row_stride)) + static_cast<int64_t>(dst_col_offset);

    for (int c = static_cast<int>(threadIdx.x); c < src_cols; c += kBlockThreads256) {
        const float x = __bfloat162float(
            __float2bfloat16_rn(__bfloat162float(s_row[c]) + __bfloat162float(bias[c])));
        d_row[c] = __float2bfloat16_rn(gelu_exact_erf(x));
    }
}

} // namespace

warp_status_t fold_qwen_patch_embed_weight_host(uint32_t hidden_size, uint32_t temporal_patch_size,
                                                uint32_t patch_size,
                                                const __nv_bfloat16* src_conv3d,
                                                __nv_bfloat16* dst_folded_hwc) noexcept {
    if (src_conv3d == nullptr || dst_folded_hwc == nullptr || hidden_size == 0U ||
        temporal_patch_size == 0U || patch_size == 0U) {
        return WARP_ERR_INVALID_ARG;
    }
    const auto h = static_cast<int64_t>(hidden_size);
    const auto t_dim = static_cast<int64_t>(temporal_patch_size);
    const auto p = static_cast<int64_t>(patch_size);

    for (int64_t o = 0LL; o < h; ++o) {
        for (int64_t dy = 0LL; dy < p; ++dy) {
            for (int64_t dx = 0LL; dx < p; ++dx) {
                for (int64_t c = 0LL; c < 3LL; ++c) {
                    float acc = 0.0F;
                    for (int64_t t = 0LL; t < t_dim; ++t) {
                        const int64_t src_idx =
                            ((((((o * 3LL) + c) * t_dim) + t) * p) + dy) * p + dx;
                        acc += __bfloat162float(src_conv3d[src_idx]);
                    }
                    const int64_t dst_idx = (((((o * p) + dy) * p) + dx) * 3LL) + c;
                    dst_folded_hwc[dst_idx] = __float2bfloat16_rn(acc);
                }
            }
        }
    }
    return WARP_OK;
}

warp_status_t fold_qwen_patch_embed_weight_gpu(uint32_t hidden_size, uint32_t temporal_patch_size,
                                               uint32_t patch_size,
                                               const __nv_bfloat16* d_src_conv3d,
                                               __nv_bfloat16* d_dst_folded_hwc,
                                               cudaStream_t stream) noexcept {
    if (d_src_conv3d == nullptr || d_dst_folded_hwc == nullptr || hidden_size == 0U ||
        temporal_patch_size == 0U || patch_size == 0U) {
        return WARP_ERR_INVALID_ARG;
    }
    const int64_t total = static_cast<int64_t>(hidden_size) * static_cast<int64_t>(patch_size) *
                          static_cast<int64_t>(patch_size) * 3LL;
    const auto blocks = static_cast<uint32_t>(
        std::min<int64_t>(65535LL, (total + kBlockThreads256 - 1LL) / kBlockThreads256));
    return warp::kernels::launch_pdl(qwen_fold_patch_embed_weight_bf16_kernel, dim3(blocks),
                                     dim3(kBlockThreads256), 0U, stream, d_src_conv3d,
                                     d_dst_folded_hwc, static_cast<int>(hidden_size),
                                     static_cast<int>(temporal_patch_size),
                                     static_cast<int>(patch_size));
}

namespace detail {

warp_status_t launch_qwen_patch_rows_bf16(const uint8_t* d_rgb8, const QwenImagePatchDesc* d_imgs,
                                          int num_images, int patch_size, int merge_size,
                                          int row_start, int row_count,
                                          __nv_bfloat16* d_patches_bf16,
                                          cudaStream_t stream) noexcept {
    if (d_rgb8 == nullptr || d_imgs == nullptr || d_patches_bf16 == nullptr || num_images <= 0 ||
        patch_size <= 0 || merge_size <= 0 || row_start < 0 || row_count <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    return warp::kernels::launch_pdl(qwen_patch_rows_k, dim3(static_cast<uint32_t>(row_count)),
                                     dim3(kBlockThreads256), 0U, stream, d_rgb8, d_imgs, num_images,
                                     patch_size, merge_size, row_start, d_patches_bf16);
}

warp_status_t launch_qwen_add_bias_pos_embed_bilinear_bf16(
    const __nv_bfloat16* src, const __nv_bfloat16* proj_bias, const __nv_bfloat16* pos_embed,
    const QwenImagePatchDesc* d_imgs, int num_images, int merge_size, int pos_grid_side,
    int row_start, int row_count, int hidden_size, bool add_bias, __nv_bfloat16* dst,
    cudaStream_t stream) noexcept {
    if (src == nullptr || pos_embed == nullptr || d_imgs == nullptr || dst == nullptr ||
        num_images <= 0 || merge_size <= 0 || pos_grid_side <= 0 || row_start < 0 ||
        row_count <= 0 || hidden_size <= 0 || (add_bias && proj_bias == nullptr)) {
        return WARP_ERR_INVALID_ARG;
    }
    const dim3 grid(static_cast<uint32_t>(row_count));
    const dim3 block(kBlockThreads128);
    if (add_bias) {
        return warp::kernels::launch_pdl(qwen_add_bias_pos_embed_bilinear_bf16_kernel<true>, grid,
                                         block, 0U, stream, src, proj_bias, pos_embed, d_imgs,
                                         num_images, merge_size, pos_grid_side, row_start,
                                         hidden_size, dst);
    }
    return warp::kernels::launch_pdl(qwen_add_bias_pos_embed_bilinear_bf16_kernel<false>, grid,
                                     block, 0U, stream, src, proj_bias, pos_embed, d_imgs,
                                     num_images, merge_size, pos_grid_side, row_start, hidden_size,
                                     dst);
}

warp_status_t launch_qwen_bias_add_bf16(__nv_bfloat16* data, const __nv_bfloat16* bias, int64_t rows,
                                        int cols, cudaStream_t stream) noexcept {
    if (data == nullptr || bias == nullptr || rows <= 0LL || cols <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    return warp::kernels::launch_pdl(qwen_bias_add_bf16_kernel, dim3(static_cast<uint32_t>(rows)),
                                     dim3(kBlockThreads256), 0U, stream, data, bias, cols);
}

warp_status_t launch_qwen_layernorm_bf16(const __nv_bfloat16* src, const __nv_bfloat16* weight,
                                         const __nv_bfloat16* bias, __nv_bfloat16* dst,
                                         int64_t rows, int dim, float eps,
                                         cudaStream_t stream) noexcept {
    if (src == nullptr || weight == nullptr || bias == nullptr || dst == nullptr || rows <= 0LL ||
        dim <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    const size_t smem = static_cast<size_t>(dim) * sizeof(float);
    return warp::kernels::launch_pdl(qwen_layernorm_bf16_kernel, dim3(static_cast<uint32_t>(rows)),
                                     dim3(kBlockThreads128), smem, stream, src, weight, bias, dst,
                                     dim, eps);
}

warp_status_t launch_qwen_qkv_bias_rope2d_pad_bf16(
    const __nv_bfloat16* qkv_src, const __nv_bfloat16* qkv_bias, const int32_t* d_pos_rc,
    const float2* d_rope_cos_sin, __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out,
    int64_t rows, int n_heads, int head_dim, int padded_head_dim, cudaStream_t stream) noexcept {
    if (qkv_src == nullptr || qkv_bias == nullptr || d_pos_rc == nullptr ||
        d_rope_cos_sin == nullptr || q_out == nullptr || k_out == nullptr || v_out == nullptr ||
        rows <= 0LL || n_heads <= 0) {
        return WARP_ERR_INVALID_ARG;
    }

    const int64_t total_warps = 3LL * rows * static_cast<int64_t>(n_heads);
    const int64_t blocks = (total_warps + kWarpsPerBlock128 - 1LL) / kWarpsPerBlock128;
    const dim3 grid(static_cast<uint32_t>(blocks));
    const dim3 block(kBlockThreads128);

    if (head_dim == 72 && padded_head_dim == 80) {
        return warp::kernels::launch_pdl(qwen_qkv_bias_rope2d_pad_bf16_kernel<72, 80>, grid, block,
                                         0U, stream, qkv_src, qkv_bias, d_pos_rc, d_rope_cos_sin,
                                         q_out, k_out, v_out, rows, n_heads);
    }
    return WARP_ERR_INVALID_ARG;
}

warp_status_t launch_qwen_bias_res_layernorm_bf16(
    __nv_bfloat16* d_h, const __nv_bfloat16* branch_out, const __nv_bfloat16* branch_bias,
    const __nv_bfloat16* norm_w, const __nv_bfloat16* norm_b, __nv_bfloat16* d_norm_out,
    int64_t rows, int hidden_size, float eps, cudaStream_t stream) noexcept {
    if (d_h == nullptr || branch_out == nullptr || branch_bias == nullptr || norm_w == nullptr ||
        norm_b == nullptr || d_norm_out == nullptr || rows <= 0LL || hidden_size <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    const size_t smem = static_cast<size_t>(hidden_size) * sizeof(float);
    return warp::kernels::launch_pdl(qwen_bias_res_layernorm_bf16_kernel,
                                     dim3(static_cast<uint32_t>(rows)), dim3(kBlockThreads128),
                                     smem, stream, d_h, branch_out, branch_bias, norm_w, norm_b,
                                     d_norm_out, hidden_size, eps);
}

warp_status_t launch_qwen_bias_res_bf16(__nv_bfloat16* d_h, const __nv_bfloat16* branch_out,
                                        const __nv_bfloat16* branch_bias, int64_t rows,
                                        int hidden_size, cudaStream_t stream) noexcept {
    if (d_h == nullptr || branch_out == nullptr || branch_bias == nullptr || rows <= 0LL ||
        hidden_size <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    return warp::kernels::launch_pdl(qwen_bias_res_bf16_kernel, dim3(static_cast<uint32_t>(rows)),
                                     dim3(kBlockThreads256), 0U, stream, d_h, branch_out,
                                     branch_bias, hidden_size);
}

warp_status_t launch_qwen_bias_gelu_tanh_bf16(__nv_bfloat16* data, const __nv_bfloat16* bias,
                                              int64_t rows, int cols,
                                              cudaStream_t stream) noexcept {
    if (data == nullptr || bias == nullptr || rows <= 0LL || cols <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    const dim3 grid(static_cast<uint32_t>(rows));
    const dim3 block(kBlockThreads256);
    if (((cols % 8) == 0) && is_aligned_16(data) && is_aligned_16(bias)) {
        return warp::kernels::launch_pdl(qwen_bias_gelu_tanh_bf16_vec_kernel, grid, block, 0U,
                                         stream, data, bias, cols);
    }
    return warp::kernels::launch_pdl(qwen_bias_gelu_tanh_bf16_scalar_kernel, grid, block, 0U,
                                     stream, data, bias, cols);
}

warp_status_t launch_qwen_merger_bias_gelu_erf_bf16(const __nv_bfloat16* src,
                                                    const __nv_bfloat16* bias, __nv_bfloat16* dst,
                                                    int64_t rows, int src_cols, int dst_row_stride,
                                                    int dst_col_offset,
                                                    cudaStream_t stream) noexcept {
    if (src == nullptr || bias == nullptr || dst == nullptr || rows <= 0LL || src_cols <= 0 ||
        dst_row_stride < src_cols || dst_col_offset < 0 ||
        (dst_col_offset + src_cols) > dst_row_stride) {
        return WARP_ERR_INVALID_ARG;
    }
    const dim3 grid(static_cast<uint32_t>(rows));
    const dim3 block(kBlockThreads256);
    if (((src_cols % 8) == 0) && ((dst_row_stride % 8) == 0) && ((dst_col_offset % 8) == 0) &&
        is_aligned_16(src) && is_aligned_16(dst) && is_aligned_16(bias)) {
        return warp::kernels::launch_pdl(qwen_merger_bias_gelu_erf_bf16_vec_kernel, grid, block, 0U,
                                         stream, src, bias, dst, src_cols, dst_row_stride,
                                         dst_col_offset);
    }
    return warp::kernels::launch_pdl(qwen_merger_bias_gelu_erf_bf16_scalar_kernel, grid, block, 0U,
                                     stream, src, bias, dst, src_cols, dst_row_stride,
                                     dst_col_offset);
}

} // namespace detail
} // namespace warp::encoders::qwen_vit
