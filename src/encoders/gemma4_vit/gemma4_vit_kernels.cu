#include "gemma4_vit/gemma4_vit.hpp"

#include "warp/kernels/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace warp::encoders::gemma4_vit::detail {
namespace {

inline constexpr int kBlockThreads128 = 128;
inline constexpr int kBlockThreads256 = 256;
inline constexpr int kWarpsPerBlock128 = 4;
inline constexpr uint32_t kMaxGridY = 65535U;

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

__device__ __forceinline__ uint32_t geglu_pair(uint32_t g_bits, uint32_t u_bits) noexcept {
    const float2 g = bf16x2_bits_to_f32x2(g_bits);
    const float2 u = bf16x2_bits_to_f32x2(u_bits);
    return f32x2_to_bf16x2_bits(gelu_pytorch_tanh(g.x) * u.x, gelu_pytorch_tanh(g.y) * u.y);
}

// 1. Direct channels-last (dy, dx, RGB) patch gather + [-1, 1] BF16 scaling from IMAGE_RGB8.
__global__ void __launch_bounds__(kBlockThreads256)
    vit_patch_embed_prep_bf16_kernel(const uint8_t* d_rgb8, const VisionImagePatchDesc* d_imgs,
                                     int num_images, int patch_size, int row_start,
                                     __nv_bfloat16* d_patches_bf16) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    const int p_local = static_cast<int>(blockIdx.x);
    const int p_global = row_start + p_local;

    int img_idx = 0;
    for (int i = 0; i < num_images; ++i) {
        const int end_p = d_imgs[i].patch_offset + (d_imgs[i].patch_w * d_imgs[i].patch_h);
        if (p_global < end_p) {
            img_idx = i;
            break;
        }
    }
    const VisionImagePatchDesc img = d_imgs[img_idx];
    const int local_p = p_global - img.patch_offset;
    const int py = local_p / img.patch_w;
    const int px = local_p - (py * img.patch_w);

    const int patch_elems = patch_size * patch_size * 3;
    __nv_bfloat16* dst = d_patches_bf16 + (static_cast<size_t>(p_local) * patch_elems);

    for (int idx = static_cast<int>(threadIdx.x); idx < patch_elems; idx += kBlockThreads256) {
        const int c = idx % 3;
        const int pix = idx / 3;
        const int dy = pix / patch_size;
        const int dx = pix - (dy * patch_size);
        const int img_y = (py * patch_size) + dy;
        const int img_x = (px * patch_size) + dx;
        const size_t src_off =
            img.rgb8_byte_offset +
            (((static_cast<size_t>(img_y) * static_cast<size_t>(img.width)) + img_x) * 3U) +
            static_cast<size_t>(c);
        const float scaled = 2.0F * ((static_cast<float>(d_rgb8[src_off]) / 255.0F) - 0.5F);
        dst[idx] = __float2bfloat16_rn(scaled);
    }
}

// 2. Factorized additive 2D position embedding (BF16 residual) + optional fused L0 input_layernorm.
template <bool kFuseNextNorm>
__global__ void __launch_bounds__(kBlockThreads128)
    vit_add_pos2d_bf16_kernel(const __nv_bfloat16* proj_out, const __nv_bfloat16* pos_emb_x,
                              const __nv_bfloat16* pos_emb_y, const int32_t* d_pos_xy,
                              const __nv_bfloat16* next_norm_w, __nv_bfloat16* d_h,
                              __nv_bfloat16* d_h_norm, int embed_dim, float eps) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    extern __shared__ float s_buf[];

    const auto row = static_cast<size_t>(blockIdx.x);
    const auto e = static_cast<size_t>(embed_dim);
    const int pos_x = d_pos_xy[row * 2U];
    const int pos_y = d_pos_xy[(row * 2U) + 1U];

    const __nv_bfloat16* p_row = proj_out + (row * e);
    const __nv_bfloat16* x_row = pos_emb_x + (static_cast<size_t>(pos_x) * e);
    const __nv_bfloat16* y_row = pos_emb_y + (static_cast<size_t>(pos_y) * e);
    __nv_bfloat16* h_row = d_h + (row * e);

    float ss = 0.0F;
    for (int c = static_cast<int>(threadIdx.x); c < embed_dim; c += kBlockThreads128) {
        const float pos = __bfloat162float(
            __float2bfloat16_rn(__bfloat162float(x_row[c]) + __bfloat162float(y_row[c])));
        const __nv_bfloat16 h_bf = __float2bfloat16_rn(__bfloat162float(p_row[c]) + pos);
        h_row[c] = h_bf;
        if constexpr (kFuseNextNorm) {
            const float h_val = __bfloat162float(h_bf);
            s_buf[c] = h_val;
            ss = fmaf(h_val, h_val, ss);
        }
    }

    if constexpr (kFuseNextNorm) {
        const float total_ss = block_sum_128(ss);
        const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(embed_dim)) + eps);
        __nv_bfloat16* n_row = d_h_norm + (row * e);
        for (int c = static_cast<int>(threadIdx.x); c < embed_dim; c += kBlockThreads128) {
            n_row[c] = __float2bfloat16_rn((s_buf[c] * inv_rms) * __bfloat162float(next_norm_w[c]));
        }
    }
}

// 3. Fused Q/K/V exact-D RMSNorm + split-half axial 2D-RoPE (Q, K) + exact 0.0 lane padding.
//    Reads fused [rows, 3 * E] qkv_src; 1 warp per (row, head, kind), 0 SMEM, 0 stack.
template <int kHeadDim, int kPaddedHeadDim>
__global__ void __launch_bounds__(kBlockThreads128)
    vit_qkv_norm_rope2d_pad_kernel(const __nv_bfloat16* qkv_src, const __nv_bfloat16* q_norm_w,
                                   const __nv_bfloat16* k_norm_w, const int32_t* d_pos_xy,
                                   const float2* d_rope_cos_sin, __nv_bfloat16* q_out,
                                   __nv_bfloat16* k_out, __nv_bfloat16* v_out, int rows,
                                   int n_heads, float eps) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    constexpr int kSpatialDim = kHeadDim / 2;
    constexpr int kHalfSpatial = kHeadDim / 4;

    const int warp = static_cast<int>(threadIdx.x >> 5U);
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int64_t flat =
        (static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(kWarpsPerBlock128)) + warp;
    const int64_t per_kind = static_cast<int64_t>(rows) * static_cast<int64_t>(n_heads);
    if (flat >= (3LL * per_kind)) {
        return;
    }

    const int which = static_cast<int>(flat / per_kind);
    const int64_t rem = flat - (static_cast<int64_t>(which) * per_kind);
    const auto row = static_cast<size_t>(rem / static_cast<int64_t>(n_heads));
    const auto head = static_cast<size_t>(rem - (static_cast<int64_t>(row) * n_heads));
    const size_t embed = static_cast<size_t>(n_heads) * kHeadDim;

    const __nv_bfloat16* const src =
        qkv_src + (row * 3U * embed) + (static_cast<size_t>(which) * embed) + (head * kHeadDim);
    __nv_bfloat16* const dst_base = (which == 0) ? q_out : ((which == 1) ? k_out : v_out);
    __nv_bfloat16* const dst =
        dst_base + (((row * static_cast<size_t>(n_heads)) + head) * kPaddedHeadDim);

    float x0 = 0.0F;
    float x1 = 0.0F;
    float y0 = 0.0F;
    float y1 = 0.0F;
    float ss = 0.0F;

    if (lane < kHalfSpatial) {
        x0 = __bfloat162float(src[lane]);
        x1 = __bfloat162float(src[lane + kHalfSpatial]);
        y0 = __bfloat162float(src[kSpatialDim + lane]);
        y1 = __bfloat162float(src[kSpatialDim + lane + kHalfSpatial]);
        ss = fmaf(x0, x0, fmaf(x1, x1, fmaf(y0, y0, y1 * y1)));
    }

    const float total_ss = warp_sum(ss);
    const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(kHeadDim)) + eps);

    if (lane < kHalfSpatial) {
        if (which < 2) {
            const __nv_bfloat16* const w = (which == 0) ? q_norm_w : k_norm_w;
            x0 = (x0 * inv_rms) * __bfloat162float(w[lane]);
            x1 = (x1 * inv_rms) * __bfloat162float(w[lane + kHalfSpatial]);
            y0 = (y0 * inv_rms) * __bfloat162float(w[kSpatialDim + lane]);
            y1 = (y1 * inv_rms) * __bfloat162float(w[kSpatialDim + lane + kHalfSpatial]);

            const int pos_x = d_pos_xy[row * 2U];
            const int pos_y = d_pos_xy[(row * 2U) + 1U];
            const float2 cs_x = d_rope_cos_sin[(static_cast<size_t>(pos_x) * kHalfSpatial) + lane];
            const float2 cs_y = d_rope_cos_sin[(static_cast<size_t>(pos_y) * kHalfSpatial) + lane];

            dst[lane] = __float2bfloat16_rn(fmaf(x0, cs_x.x, -(x1 * cs_x.y)));
            dst[lane + kHalfSpatial] = __float2bfloat16_rn(fmaf(x1, cs_x.x, x0 * cs_x.y));
            dst[kSpatialDim + lane] = __float2bfloat16_rn(fmaf(y0, cs_y.x, -(y1 * cs_y.y)));
            dst[kSpatialDim + lane + kHalfSpatial] =
                __float2bfloat16_rn(fmaf(y1, cs_y.x, y0 * cs_y.y));
        } else {
            dst[lane] = __float2bfloat16_rn(x0 * inv_rms);
            dst[lane + kHalfSpatial] = __float2bfloat16_rn(x1 * inv_rms);
            dst[kSpatialDim + lane] = __float2bfloat16_rn(y0 * inv_rms);
            dst[kSpatialDim + lane + kHalfSpatial] = __float2bfloat16_rn(y1 * inv_rms);
        }
    }

    if constexpr (kPaddedHeadDim > kHeadDim) {
        if (lane < (kPaddedHeadDim - kHeadDim)) {
            dst[kHeadDim + lane] = __float2bfloat16_rn(0.0F);
        }
    }
}

// 4. Direct-scale or unweighted RMSNorm (BF16 -> BF16; used for EncoderRegion L_i input norm and
//    bisectable golden-trace unweighted tail norm).
__global__ void __launch_bounds__(kBlockThreads128)
    vit_rmsnorm_bf16_kernel(const __nv_bfloat16* src, const __nv_bfloat16* weight,
                            __nv_bfloat16* dst, int dim, float eps) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    extern __shared__ float s_buf[];

    const auto row = static_cast<size_t>(blockIdx.x);
    const __nv_bfloat16* s_row = src + (row * static_cast<size_t>(dim));
    __nv_bfloat16* d_row = dst + (row * static_cast<size_t>(dim));

    float ss = 0.0F;
    for (int c = static_cast<int>(threadIdx.x); c < dim; c += kBlockThreads128) {
        const float v = __bfloat162float(s_row[c]);
        s_buf[c] = v;
        ss = fmaf(v, v, ss);
    }

    const float total_ss = block_sum_128(ss);
    const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(dim)) + eps);

    if (weight != nullptr) {
        for (int c = static_cast<int>(threadIdx.x); c < dim; c += kBlockThreads128) {
            d_row[c] = __float2bfloat16_rn((s_buf[c] * inv_rms) * __bfloat162float(weight[c]));
        }
    } else {
        for (int c = static_cast<int>(threadIdx.x); c < dim; c += kBlockThreads128) {
            d_row[c] = __float2bfloat16_rn(s_buf[c] * inv_rms);
        }
    }
}

// 5. Post-branch RMSNorm + BF16 residual add + optional fused next RMSNorm.
template <bool kFuseNextNorm>
__global__ void __launch_bounds__(kBlockThreads128)
    vit_post_norm_res_bf16_kernel(__nv_bfloat16* d_h, const __nv_bfloat16* branch_out,
                                  const __nv_bfloat16* post_norm_w,
                                  const __nv_bfloat16* next_norm_w, __nv_bfloat16* d_h_norm,
                                  int embed_dim, float eps) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    extern __shared__ float s_buf[];

    const auto row = static_cast<size_t>(blockIdx.x);
    const auto e = static_cast<size_t>(embed_dim);
    __nv_bfloat16* h_row = d_h + (row * e);
    const __nv_bfloat16* b_row = branch_out + (row * e);

    float ss_b = 0.0F;
    for (int c = static_cast<int>(threadIdx.x); c < embed_dim; c += kBlockThreads128) {
        const float v = __bfloat162float(b_row[c]);
        s_buf[c] = v;
        ss_b = fmaf(v, v, ss_b);
    }

    const float total_ss_b = block_sum_128(ss_b);
    const float inv_rms_b = 1.0F / sqrtf((total_ss_b / static_cast<float>(embed_dim)) + eps);

    float ss_next = 0.0F;
    for (int c = static_cast<int>(threadIdx.x); c < embed_dim; c += kBlockThreads128) {
        const float b_norm = __bfloat162float(
            __float2bfloat16_rn((s_buf[c] * inv_rms_b) * __bfloat162float(post_norm_w[c])));
        const __nv_bfloat16 h_bf = __float2bfloat16_rn(__bfloat162float(h_row[c]) + b_norm);
        h_row[c] = h_bf;
        if constexpr (kFuseNextNorm) {
            const float h_val = __bfloat162float(h_bf);
            s_buf[c] = h_val;
            ss_next = fmaf(h_val, h_val, ss_next);
        }
    }

    if constexpr (kFuseNextNorm) {
        const float total_ss_n = block_sum_128(ss_next);
        const float inv_rms_n = 1.0F / sqrtf((total_ss_n / static_cast<float>(embed_dim)) + eps);
        __nv_bfloat16* n_row = d_h_norm + (row * e);
        for (int c = static_cast<int>(threadIdx.x); c < embed_dim; c += kBlockThreads128) {
            n_row[c] =
                __float2bfloat16_rn((s_buf[c] * inv_rms_n) * __bfloat162float(next_norm_w[c]));
        }
    }
}

// 6. GeGLU (gelu_pytorch_tanh(gate) * up) on fused [M, 2 * FFN] gate_up output.
__global__ void __launch_bounds__(kBlockThreads256)
    vit_geglu_bf16_vec_kernel(const __nv_bfloat16* gate_up, __nv_bfloat16* out, int ffn_dim) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    const auto row = static_cast<size_t>(blockIdx.x);
    const auto ffn = static_cast<size_t>(ffn_dim);
    const int64_t n_vecs = static_cast<int64_t>(ffn_dim) / 8LL;
    const __nv_bfloat16* const row_base = gate_up + (row * 2U * ffn);
    const auto* g_u4 = reinterpret_cast<const uint4*>(row_base);
    const auto* u_u4 = reinterpret_cast<const uint4*>(row_base + ffn);
    auto* o_u4 = reinterpret_cast<uint4*>(out + (row * ffn));

    const int64_t stride = static_cast<int64_t>(gridDim.y) * kBlockThreads256;
    for (int64_t idx = (static_cast<int64_t>(blockIdx.y) * kBlockThreads256) + threadIdx.x;
         idx < n_vecs; idx += stride) {
        const uint4 gv = g_u4[idx];
        const uint4 uv = u_u4[idx];
        o_u4[idx] = make_uint4(geglu_pair(gv.x, uv.x), geglu_pair(gv.y, uv.y),
                               geglu_pair(gv.z, uv.z), geglu_pair(gv.w, uv.w));
    }
}

__global__ void __launch_bounds__(kBlockThreads256)
    vit_geglu_bf16_scalar_kernel(const __nv_bfloat16* gate_up, __nv_bfloat16* out, int ffn_dim) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    const auto row = static_cast<size_t>(blockIdx.x);
    const auto ffn = static_cast<size_t>(ffn_dim);
    const __nv_bfloat16* const g_row = gate_up + (row * 2U * ffn);
    const __nv_bfloat16* const u_row = g_row + ffn;
    __nv_bfloat16* o_row = out + (row * ffn);

    const int64_t stride = static_cast<int64_t>(gridDim.y) * kBlockThreads256;
    for (int64_t i = (static_cast<int64_t>(blockIdx.y) * kBlockThreads256) + threadIdx.x;
         i < static_cast<int64_t>(ffn_dim); i += stride) {
        const float g = __bfloat162float(g_row[i]);
        const float u = __bfloat162float(u_row[i]);
        o_row[i] = __float2bfloat16_rn(gelu_pytorch_tanh(g) * u);
    }
}

// 7a. Fused FP32 3x3 spatial avg pool -> bf16->f32 * sqrt(E) -> FP32 standardize -> bf16 ->
//     unweighted RMSNorm(E, eps) -> BF16.
template <bool kStandardize>
__global__ void __launch_bounds__(kBlockThreads128)
    vit_pool_scale_std_rmsnorm_kernel(const __nv_bfloat16* d_h,
                                      const VisionSoftTokenDesc* d_soft_descs,
                                      const __nv_bfloat16* std_bias, const __nv_bfloat16* std_scale,
                                      __nv_bfloat16* d_pool_normed, int embed_dim, int pool_k,
                                      float eps) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    extern __shared__ float s_buf[];

    const auto s = static_cast<size_t>(blockIdx.x);
    const VisionSoftTokenDesc desc = d_soft_descs[s];
    const auto e = static_cast<size_t>(embed_dim);
    const float inv_k2 = 1.0F / static_cast<float>(pool_k * pool_k);
    const float root_e = sqrtf(static_cast<float>(embed_dim));

    float ss = 0.0F;
    for (int c = static_cast<int>(threadIdx.x); c < embed_dim; c += kBlockThreads128) {
        float acc = 0.0F;
        for (int dy = 0; dy < pool_k; ++dy) {
            const int py = (desc.oy * pool_k) + dy;
            const int row_base = desc.patch_base + (py * desc.patch_w) + (desc.ox * pool_k);
            for (int dx = 0; dx < pool_k; ++dx) {
                const size_t p_idx = static_cast<size_t>(row_base + dx);
                acc += __bfloat162float(d_h[(p_idx * e) + static_cast<size_t>(c)]);
            }
        }
        // Matches HF Gemma4VisionPooler: _avg_pool_by_positions casts to BF16, then forward
        // casts back to FP32 and scales by sqrt(E).
        float pooled = __bfloat162float(__float2bfloat16_rn(acc * inv_k2)) * root_e;
        if constexpr (kStandardize) {
            pooled = (pooled - __bfloat162float(std_bias[c])) * __bfloat162float(std_scale[c]);
        }
        const float vis_val = __bfloat162float(__float2bfloat16_rn(pooled));
        s_buf[c] = vis_val;
        ss = fmaf(vis_val, vis_val, ss);
    }

    const float total_ss = block_sum_128(ss);
    const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(embed_dim)) + eps);
    __nv_bfloat16* out_row = d_pool_normed + (s * e);
    for (int c = static_cast<int>(threadIdx.x); c < embed_dim; c += kBlockThreads128) {
        out_row[c] = __float2bfloat16_rn(s_buf[c] * inv_rms);
    }
}

// 7b. Split FP32 3x3 pool + sqrt(E) scale (used only when golden trace hooks inspect pooler_out).
__global__ void __launch_bounds__(kBlockThreads128)
    vit_pool_scale_f32_kernel(const __nv_bfloat16* d_h, const VisionSoftTokenDesc* d_soft_descs,
                              float* d_pooler_f32, int embed_dim, int pool_k) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    const auto s = static_cast<size_t>(blockIdx.x);
    const VisionSoftTokenDesc desc = d_soft_descs[s];
    const auto e = static_cast<size_t>(embed_dim);
    const float inv_k2 = 1.0F / static_cast<float>(pool_k * pool_k);
    const float root_e = sqrtf(static_cast<float>(embed_dim));
    float* out_row = d_pooler_f32 + (s * e);

    for (int c = static_cast<int>(threadIdx.x); c < embed_dim; c += kBlockThreads128) {
        float acc = 0.0F;
        for (int dy = 0; dy < pool_k; ++dy) {
            const int py = (desc.oy * pool_k) + dy;
            const int row_base = desc.patch_base + (py * desc.patch_w) + (desc.ox * pool_k);
            for (int dx = 0; dx < pool_k; ++dx) {
                const size_t p_idx = static_cast<size_t>(row_base + dx);
                acc += __bfloat162float(d_h[(p_idx * e) + static_cast<size_t>(c)]);
            }
        }
        out_row[c] = __bfloat162float(__float2bfloat16_rn(acc * inv_k2)) * root_e;
    }
}

// 7c. Split FP32 standardize -> BF16 (used only when golden trace hooks inspect vision_out).
template <bool kStandardize>
__global__ void __launch_bounds__(kBlockThreads128)
    vit_standardize_f32_to_bf16_kernel(const float* d_pooler_f32, const __nv_bfloat16* std_bias,
                                       const __nv_bfloat16* std_scale, __nv_bfloat16* d_vision_bf16,
                                       int embed_dim) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    const auto s = static_cast<size_t>(blockIdx.x);
    const auto e = static_cast<size_t>(embed_dim);
    const float* in_row = d_pooler_f32 + (s * e);
    __nv_bfloat16* out_row = d_vision_bf16 + (s * e);

    for (int c = static_cast<int>(threadIdx.x); c < embed_dim; c += kBlockThreads128) {
        float v = in_row[c];
        if constexpr (kStandardize) {
            v = (v - __bfloat162float(std_bias[c])) * __bfloat162float(std_scale[c]);
        }
        out_row[c] = __float2bfloat16_rn(v);
    }
}

} // namespace

warp_status_t launch_vit_patch_embed_prep_bf16(const uint8_t* d_rgb8,
                                               const VisionImagePatchDesc* d_imgs, int num_images,
                                               int patch_size, int row_start, int row_count,
                                               __nv_bfloat16* d_patches_bf16,
                                               cudaStream_t stream) noexcept {
    if (d_rgb8 == nullptr || d_imgs == nullptr || d_patches_bf16 == nullptr || num_images <= 0 ||
        patch_size <= 0 || row_start < 0 || row_count <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    return warp::kernels::launch_pdl(vit_patch_embed_prep_bf16_kernel,
                                     dim3(static_cast<uint32_t>(row_count)), dim3(kBlockThreads256),
                                     0U, stream, d_rgb8, d_imgs, num_images, patch_size, row_start,
                                     d_patches_bf16);
}

warp_status_t launch_vit_add_pos2d_bf16(const __nv_bfloat16* proj_out,
                                        const __nv_bfloat16* pos_emb_x,
                                        const __nv_bfloat16* pos_emb_y, const int32_t* d_pos_xy,
                                        const __nv_bfloat16* next_norm_w, __nv_bfloat16* d_h,
                                        __nv_bfloat16* d_h_norm, int rows, int embed_dim, float eps,
                                        bool fuse_next_norm, cudaStream_t stream) noexcept {
    if (proj_out == nullptr || pos_emb_x == nullptr || pos_emb_y == nullptr ||
        d_pos_xy == nullptr || d_h == nullptr || rows <= 0 || embed_dim <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    if (fuse_next_norm && (next_norm_w == nullptr || d_h_norm == nullptr)) {
        return WARP_ERR_INVALID_ARG;
    }

    const size_t smem = fuse_next_norm ? (static_cast<size_t>(embed_dim) * sizeof(float)) : 0U;
    const dim3 grid(static_cast<uint32_t>(rows));
    const dim3 block(kBlockThreads128);
    if (fuse_next_norm) {
        return warp::kernels::launch_pdl(vit_add_pos2d_bf16_kernel<true>, grid, block, smem, stream,
                                         proj_out, pos_emb_x, pos_emb_y, d_pos_xy, next_norm_w, d_h,
                                         d_h_norm, embed_dim, eps);
    }
    return warp::kernels::launch_pdl(vit_add_pos2d_bf16_kernel<false>, grid, block, 0U, stream,
                                     proj_out, pos_emb_x, pos_emb_y, d_pos_xy, next_norm_w, d_h,
                                     d_h_norm, embed_dim, eps);
}

warp_status_t launch_vit_qkv_norm_rope2d_pad_bf16(
    const __nv_bfloat16* qkv_src, const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    const int32_t* d_pos_xy, const float2* d_rope_cos_sin, __nv_bfloat16* q_out,
    __nv_bfloat16* k_out, __nv_bfloat16* v_out, int rows, int n_heads, int head_dim,
    int padded_head_dim, float eps, cudaStream_t stream) noexcept {
    if (qkv_src == nullptr || q_norm_w == nullptr || k_norm_w == nullptr || d_pos_xy == nullptr ||
        d_rope_cos_sin == nullptr || q_out == nullptr || k_out == nullptr || v_out == nullptr ||
        rows <= 0 || n_heads <= 0) {
        return WARP_ERR_INVALID_ARG;
    }

    const int64_t total_warps = 3LL * static_cast<int64_t>(rows) * static_cast<int64_t>(n_heads);
    const int64_t blocks = (total_warps + kWarpsPerBlock128 - 1LL) / kWarpsPerBlock128;
    const dim3 grid(static_cast<uint32_t>(blocks));
    const dim3 block(kBlockThreads128);

    if (head_dim == 72 && padded_head_dim == 80) {
        return warp::kernels::launch_pdl(vit_qkv_norm_rope2d_pad_kernel<72, 80>, grid, block, 0U,
                                         stream, qkv_src, q_norm_w, k_norm_w, d_pos_xy,
                                         d_rope_cos_sin, q_out, k_out, v_out, rows, n_heads, eps);
    }
    if (head_dim == 64 && padded_head_dim == 64) {
        return warp::kernels::launch_pdl(vit_qkv_norm_rope2d_pad_kernel<64, 64>, grid, block, 0U,
                                         stream, qkv_src, q_norm_w, k_norm_w, d_pos_xy,
                                         d_rope_cos_sin, q_out, k_out, v_out, rows, n_heads, eps);
    }
    return WARP_ERR_INVALID_ARG;
}

warp_status_t launch_vit_rmsnorm_bf16(const __nv_bfloat16* src, const __nv_bfloat16* weight,
                                      __nv_bfloat16* dst, int rows, int dim, float eps,
                                      cudaStream_t stream) noexcept {
    if (src == nullptr || dst == nullptr || rows <= 0 || dim <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    const size_t smem = static_cast<size_t>(dim) * sizeof(float);
    return warp::kernels::launch_pdl(vit_rmsnorm_bf16_kernel, dim3(static_cast<uint32_t>(rows)),
                                     dim3(kBlockThreads128), smem, stream, src, weight, dst, dim,
                                     eps);
}

warp_status_t launch_vit_post_norm_res_bf16(__nv_bfloat16* d_h, const __nv_bfloat16* branch_out,
                                            const __nv_bfloat16* post_norm_w,
                                            const __nv_bfloat16* next_norm_w,
                                            __nv_bfloat16* d_h_norm, int rows, int embed_dim,
                                            float eps, bool fuse_next_norm,
                                            cudaStream_t stream) noexcept {
    if (d_h == nullptr || branch_out == nullptr || post_norm_w == nullptr || rows <= 0 ||
        embed_dim <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    if (fuse_next_norm && (next_norm_w == nullptr || d_h_norm == nullptr)) {
        return WARP_ERR_INVALID_ARG;
    }

    const size_t smem = static_cast<size_t>(embed_dim) * sizeof(float);
    const dim3 grid(static_cast<uint32_t>(rows));
    const dim3 block(kBlockThreads128);
    if (fuse_next_norm) {
        return warp::kernels::launch_pdl(vit_post_norm_res_bf16_kernel<true>, grid, block, smem,
                                         stream, d_h, branch_out, post_norm_w, next_norm_w,
                                         d_h_norm, embed_dim, eps);
    }
    return warp::kernels::launch_pdl(vit_post_norm_res_bf16_kernel<false>, grid, block, smem,
                                     stream, d_h, branch_out, post_norm_w, next_norm_w, d_h_norm,
                                     embed_dim, eps);
}

warp_status_t launch_vit_geglu_bf16(const __nv_bfloat16* gate_up, __nv_bfloat16* out, int rows,
                                    int ffn_dim, cudaStream_t stream) noexcept {
    if (gate_up == nullptr || out == nullptr || rows <= 0 || ffn_dim <= 0) {
        return WARP_ERR_INVALID_ARG;
    }

    const bool vec_ok = ((ffn_dim % 8) == 0) && is_aligned_16(gate_up) && is_aligned_16(out);
    if (vec_ok) {
        const int64_t n_vecs = static_cast<int64_t>(ffn_dim) / 8LL;
        const int64_t blocks_y =
            std::min<int64_t>(kMaxGridY, ((n_vecs - 1LL) / kBlockThreads256) + 1LL);
        return warp::kernels::launch_pdl(
            vit_geglu_bf16_vec_kernel,
            dim3(static_cast<uint32_t>(rows), static_cast<uint32_t>(blocks_y)),
            dim3(kBlockThreads256), 0U, stream, gate_up, out, ffn_dim);
    }

    const int64_t blocks_y = std::min<int64_t>(
        kMaxGridY, ((static_cast<int64_t>(ffn_dim) - 1LL) / kBlockThreads256) + 1LL);
    return warp::kernels::launch_pdl(
        vit_geglu_bf16_scalar_kernel,
        dim3(static_cast<uint32_t>(rows), static_cast<uint32_t>(blocks_y)), dim3(kBlockThreads256),
        0U, stream, gate_up, out, ffn_dim);
}

warp_status_t launch_vit_pool_scale_std_rmsnorm_bf16(
    const __nv_bfloat16* d_h, const VisionSoftTokenDesc* d_soft_descs,
    const __nv_bfloat16* std_bias, const __nv_bfloat16* std_scale, __nv_bfloat16* d_pool_normed,
    int total_soft_tokens, int embed_dim, int pooling_kernel_size, float eps, bool standardize,
    cudaStream_t stream) noexcept {
    if (d_h == nullptr || d_soft_descs == nullptr || d_pool_normed == nullptr ||
        total_soft_tokens <= 0 || embed_dim <= 0 || pooling_kernel_size <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    if (standardize && (std_bias == nullptr || std_scale == nullptr)) {
        return WARP_ERR_INVALID_ARG;
    }

    const size_t smem = static_cast<size_t>(embed_dim) * sizeof(float);
    const dim3 grid(static_cast<uint32_t>(total_soft_tokens));
    const dim3 block(kBlockThreads128);
    if (standardize) {
        return warp::kernels::launch_pdl(vit_pool_scale_std_rmsnorm_kernel<true>, grid, block, smem,
                                         stream, d_h, d_soft_descs, std_bias, std_scale,
                                         d_pool_normed, embed_dim, pooling_kernel_size, eps);
    }
    return warp::kernels::launch_pdl(vit_pool_scale_std_rmsnorm_kernel<false>, grid, block, smem,
                                     stream, d_h, d_soft_descs, std_bias, std_scale, d_pool_normed,
                                     embed_dim, pooling_kernel_size, eps);
}

warp_status_t launch_vit_pool_scale_f32(const __nv_bfloat16* d_h,
                                        const VisionSoftTokenDesc* d_soft_descs,
                                        float* d_pooler_f32, int total_soft_tokens, int embed_dim,
                                        int pooling_kernel_size, cudaStream_t stream) noexcept {
    if (d_h == nullptr || d_soft_descs == nullptr || d_pooler_f32 == nullptr ||
        total_soft_tokens <= 0 || embed_dim <= 0 || pooling_kernel_size <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    return warp::kernels::launch_pdl(vit_pool_scale_f32_kernel,
                                     dim3(static_cast<uint32_t>(total_soft_tokens)),
                                     dim3(kBlockThreads128), 0U, stream, d_h, d_soft_descs,
                                     d_pooler_f32, embed_dim, pooling_kernel_size);
}

warp_status_t launch_vit_standardize_f32_to_bf16(const float* d_pooler_f32,
                                                 const __nv_bfloat16* std_bias,
                                                 const __nv_bfloat16* std_scale,
                                                 __nv_bfloat16* d_vision_bf16,
                                                 int total_soft_tokens, int embed_dim,
                                                 bool standardize, cudaStream_t stream) noexcept {
    if (d_pooler_f32 == nullptr || d_vision_bf16 == nullptr || total_soft_tokens <= 0 ||
        embed_dim <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    if (standardize && (std_bias == nullptr || std_scale == nullptr)) {
        return WARP_ERR_INVALID_ARG;
    }
    const dim3 grid(static_cast<uint32_t>(total_soft_tokens));
    const dim3 block(kBlockThreads128);
    if (standardize) {
        return warp::kernels::launch_pdl(vit_standardize_f32_to_bf16_kernel<true>, grid, block, 0U,
                                         stream, d_pooler_f32, std_bias, std_scale, d_vision_bf16,
                                         embed_dim);
    }
    return warp::kernels::launch_pdl(vit_standardize_f32_to_bf16_kernel<false>, grid, block, 0U,
                                     stream, d_pooler_f32, std_bias, std_scale, d_vision_bf16,
                                     embed_dim);
}

} // namespace warp::encoders::gemma4_vit::detail
