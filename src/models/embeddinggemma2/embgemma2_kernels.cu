#include "embgemma2_runner.hpp"

#include "warp/kernels/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace warp::models::embeddinggemma2 {
namespace {

inline constexpr int kHidden512 = 512;
inline constexpr int kFfn2048 = 2048;
inline constexpr int kThreads512 = 64; // 2 warps x 32 lanes x 8 BF16/lane = 512
inline constexpr int kThreads256 = 256;
inline constexpr uint64_t kMaxAmaxBlocks = 256ULL;
inline constexpr uint64_t kMaxGridBlocks = 65535ULL;
inline constexpr uint64_t kMxfp8GroupsPerBlock = 64ULL; // 256 threads / 4 threads per G32 group
inline constexpr uint8_t kMxfp8ScaleUnit = 0x7FU;
inline constexpr uint32_t kMxfp8ScalePadWord = 0x7F7F7F7FU;
inline constexpr float kFp8E4M3Max = 448.0F;
inline constexpr float kL2NormEps = 1.0e-12F;

[[nodiscard]] bool is_aligned_16(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & 15U) == 0U;
}

[[nodiscard]] bool is_aligned_8(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & 7U) == 0U;
}

[[nodiscard]] bool is_aligned_4(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & 3U) == 0U;
}

__device__ __forceinline__ float2 unpack_bf16x2(uint32_t bits) noexcept {
    __nv_bfloat162 pair;
    memcpy(&pair, &bits, sizeof(pair));
    return __bfloat1622float2(pair);
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) noexcept {
    const __nv_bfloat162 pair = __floats2bfloat162_rn(a, b);
    uint32_t bits = 0U;
    memcpy(&bits, &pair, sizeof(bits));
    return bits;
}

__device__ __forceinline__ void unpack_u4_to_f32x8(uint4 raw, float out[8]) noexcept {
    const float2 p0 = unpack_bf16x2(raw.x);
    const float2 p1 = unpack_bf16x2(raw.y);
    const float2 p2 = unpack_bf16x2(raw.z);
    const float2 p3 = unpack_bf16x2(raw.w);
    out[0] = p0.x;
    out[1] = p0.y;
    out[2] = p1.x;
    out[3] = p1.y;
    out[4] = p2.x;
    out[5] = p2.y;
    out[6] = p3.x;
    out[7] = p3.y;
}

__device__ __forceinline__ uint4 pack_f32x8_to_u4(const float v[8]) noexcept {
    return make_uint4(pack_bf16x2(v[0], v[1]), pack_bf16x2(v[2], v[3]), pack_bf16x2(v[4], v[5]),
                      pack_bf16x2(v[6], v[7]));
}

__device__ __forceinline__ float warp_reduce_sum(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFU, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFU, v, off));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum_2warps(float v, float warp_sums[2]) noexcept {
    v = warp_reduce_sum(v);
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int warp = static_cast<int>(threadIdx.x >> 5U);
    if (lane == 0) {
        warp_sums[warp] = v;
    }
    __syncthreads();
    return warp_sums[0] + warp_sums[1];
}

__device__ __forceinline__ float block_reduce_sum_8warps(float v, float warp_sums[8]) noexcept {
    v = warp_reduce_sum(v);
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int warp = static_cast<int>(threadIdx.x >> 5U);
    if (lane == 0) {
        warp_sums[warp] = v;
    }
    __syncthreads();
    float total = 0.0F;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        total += warp_sums[w];
    }
    return total;
}

__device__ __forceinline__ float block_reduce_max_8warps(float v, float warp_maxes[8]) noexcept {
    v = warp_reduce_max(v);
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int warp = static_cast<int>(threadIdx.x >> 5U);
    if (lane == 0) {
        warp_maxes[warp] = v;
    }
    __syncthreads();
    float total = 0.0F;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        total = fmaxf(total, warp_maxes[w]);
    }
    return total;
}

__device__ __forceinline__ float gelu_tanh_f32(float x) noexcept {
    constexpr float kSqrt2OverPi = 0.7978845608028654F;
    constexpr float kCoeff = 0.044715F;
    const float inner = kSqrt2OverPi * fmaf(kCoeff * x * x, x, x);
    return 0.5F * x * (1.0F + tanhf(inner));
}

__device__ __forceinline__ float round_bf16_f32(float x) noexcept {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ uint16_t f32x2_to_e4m3x2(float v0, float v1) noexcept {
    uint16_t packed = 0U;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(packed) : "f"(v1), "f"(v0));
    return packed;
}

__device__ __forceinline__ uint8_t compute_mxfp8_scale_ue8m0(float amax) noexcept {
    if (amax == 0.0F) {
        return kMxfp8ScaleUnit;
    }
    const uint32_t u = __float_as_uint(amax);
    const uint32_t exp_bits = (u >> 23U) & 0xFFU;
    if (exp_bits == 0U) {
        return 0U;
    }
    const uint32_t mant = u & 0x7FFFFFU;
    const int32_t exp_unbiased = static_cast<int32_t>(exp_bits) - 127;
    const int32_t e = (mant <= 0x600000U) ? (exp_unbiased - 8) : (exp_unbiased - 7);
    const int32_t biased = max(0, min(254, e + 127));
    return static_cast<uint8_t>(biased);
}

__device__ __forceinline__ size_t mxfp8_scale_offset(uint64_t row, uint64_t kg,
                                                     uint64_t k_tiles) noexcept {
    const uint64_t tile_idx = ((row >> 7U) * k_tiles) + (kg >> 2U);
    const uint64_t in_tile_row = row & 127ULL;
    const uint64_t in_tile_off =
        ((in_tile_row & 31ULL) << 4U) + ((in_tile_row >> 5U) << 2U) + (kg & 3ULL);
    return static_cast<size_t>((tile_idx << 9U) + in_tile_off);
}

// 1. Gather word embeddings and multiply by embed_scale (22.625f); tok < 0 writes exact 0.0f.
__global__ void __launch_bounds__(kThreads512)
    embgemma2_embed_gather_scale_bf16_kernel(const __nv_bfloat16* embed_table,
                                             const int32_t* d_tokens, __nv_bfloat16* d_out,
                                             int total_tokens, int vocab_size, float embed_scale) {
    warp::kernels::pdl_wait();

    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (row < total_tokens) {
        const int32_t tok = d_tokens[row];
        auto* const dst = reinterpret_cast<uint4*>(d_out + (static_cast<size_t>(row) * kHidden512));
        if (tok < 0 || tok >= vocab_size) {
            dst[tid] = make_uint4(0U, 0U, 0U, 0U);
        } else {
            const auto* const src = reinterpret_cast<const uint4*>(
                embed_table + (static_cast<size_t>(tok) * kHidden512));
            float v[8];
            unpack_u4_to_f32x8(src[tid], v);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                v[i] *= embed_scale;
            }
            dst[tid] = pack_f32x8_to_u4(v);
        }
    }

    warp::kernels::pdl_launch_dependents();
}

// 2. Scatter UNSCALED vision or audio soft embeddings into inputs_embeds.
__global__ void __launch_bounds__(kThreads512)
    embgemma2_scatter_media_bf16_kernel(const __nv_bfloat16* d_media_src,
                                        const int32_t* d_dst_indices,
                                        __nv_bfloat16* d_inputs_embeds, int num_media_tokens) {
    warp::kernels::pdl_wait();

    const int idx = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (idx < num_media_tokens) {
        const int32_t dst_row = d_dst_indices[idx];
        const auto* const src =
            reinterpret_cast<const uint4*>(d_media_src + (static_cast<size_t>(idx) * kHidden512));
        auto* const dst =
            reinterpret_cast<uint4*>(d_inputs_embeds + (static_cast<size_t>(dst_row) * kHidden512));
        dst[tid] = src[tid];
    }

    warp::kernels::pdl_launch_dependents();
}

// 3. Projection-only PLE: * (512^-0.5) in BF16 -> FP32 RMSNorm (direct *w) -> optional transpose
// from token-major [T, 24, 512] to layer-major [24, T, 512].
template <bool kTransposeToLayerMajor>
__global__ void __launch_bounds__(kThreads512)
    embgemma2_ple_scale_rmsnorm_bf16_kernel(const __nv_bfloat16* d_ple_raw,
                                            const __nv_bfloat16* d_norm_w, __nv_bfloat16* d_ple_out,
                                            int total_tokens, int num_layers, float ple_scale,
                                            float eps) {
    warp::kernels::pdl_wait();

    __shared__ float warp_sums[2];
    const int flat = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int total_rows = total_tokens * num_layers;

    if (flat < total_rows) {
        const auto* const src =
            reinterpret_cast<const uint4*>(d_ple_raw + (static_cast<size_t>(flat) * kHidden512));
        const auto* const w_vec = reinterpret_cast<const uint4*>(d_norm_w);

        float x[8];
        float w[8];
        unpack_u4_to_f32x8(src[tid], x);
        unpack_u4_to_f32x8(w_vec[tid], w);

        float ss = 0.0F;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            x[i] = round_bf16_f32(x[i] * ple_scale);
            ss = fmaf(x[i], x[i], ss);
        }
        const float total_ss = block_reduce_sum_2warps(ss, warp_sums);
        const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(kHidden512)) + eps);

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            x[i] = (x[i] * inv_rms) * w[i];
        }

        size_t dst_row = static_cast<size_t>(flat);
        if constexpr (kTransposeToLayerMajor) {
            const int tok = flat / num_layers;
            const int layer = flat - (tok * num_layers);
            dst_row = (static_cast<size_t>(layer) * static_cast<size_t>(total_tokens)) +
                      static_cast<size_t>(tok);
        }
        auto* const dst = reinterpret_cast<uint4*>(d_ple_out + (dst_row * kHidden512));
        dst[tid] = pack_f32x8_to_u4(x);
    }

    warp::kernels::pdl_launch_dependents();
}

// 4. Direct (*w) FP32 RMSNorm over H=512 BF16 -> BF16.
__global__ void __launch_bounds__(kThreads512)
    embgemma2_rmsnorm_bf16_kernel(const __nv_bfloat16* d_src, const __nv_bfloat16* d_norm_w,
                                  __nv_bfloat16* d_dst, int rows, float eps) {
    warp::kernels::pdl_wait();

    __shared__ float warp_sums[2];
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    if (row < rows) {
        const auto* const src =
            reinterpret_cast<const uint4*>(d_src + (static_cast<size_t>(row) * kHidden512));
        const auto* const w_vec = reinterpret_cast<const uint4*>(d_norm_w);

        float x[8];
        float w[8];
        unpack_u4_to_f32x8(src[tid], x);
        unpack_u4_to_f32x8(w_vec[tid], w);

        float ss = 0.0F;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            ss = fmaf(x[i], x[i], ss);
        }
        const float total_ss = block_reduce_sum_2warps(ss, warp_sums);
        const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(kHidden512)) + eps);

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            x[i] = (x[i] * inv_rms) * w[i];
        }
        auto* const dst = reinterpret_cast<uint4*>(d_dst + (static_cast<size_t>(row) * kHidden512));
        dst[tid] = pack_f32x8_to_u4(x);
    }

    warp::kernels::pdl_launch_dependents();
}

// 5. Fused post_norm(branch) + residual add into d_h + optional pre_norm(d_h).
template <bool kFuseNext>
__global__ void __launch_bounds__(kThreads512)
    embgemma2_post_norm_res_prenorm_bf16_kernel(__nv_bfloat16* d_h, const __nv_bfloat16* d_branch,
                                                const __nv_bfloat16* d_post_norm_w,
                                                const __nv_bfloat16* d_next_norm_w,
                                                __nv_bfloat16* d_next_norm_out, int rows,
                                                float eps) {
    warp::kernels::pdl_wait();

    __shared__ float warp_sums_a[2];
    __shared__ float warp_sums_b[2];
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    if (row < rows) {
        const size_t row_off = static_cast<size_t>(row) * kHidden512;
        const auto* const b_ptr = reinterpret_cast<const uint4*>(d_branch + row_off);
        auto* const h_ptr = reinterpret_cast<uint4*>(d_h + row_off);
        const auto* const pw_ptr = reinterpret_cast<const uint4*>(d_post_norm_w);

        float b[8];
        float pw[8];
        float h[8];
        unpack_u4_to_f32x8(b_ptr[tid], b);
        unpack_u4_to_f32x8(pw_ptr[tid], pw);
        unpack_u4_to_f32x8(h_ptr[tid], h);

        float ss_b = 0.0F;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            ss_b = fmaf(b[i], b[i], ss_b);
        }
        const float inv_rms_b =
            1.0F /
            sqrtf((block_reduce_sum_2warps(ss_b, warp_sums_a) / static_cast<float>(kHidden512)) +
                  eps);

        float ss_h = 0.0F;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float bn = round_bf16_f32((b[i] * inv_rms_b) * pw[i]);
            h[i] = round_bf16_f32(h[i] + bn);
            if constexpr (kFuseNext) {
                ss_h = fmaf(h[i], h[i], ss_h);
            }
        }
        h_ptr[tid] = pack_f32x8_to_u4(h);

        if constexpr (kFuseNext) {
            const float inv_rms_h = 1.0F / sqrtf((block_reduce_sum_2warps(ss_h, warp_sums_b) /
                                                  static_cast<float>(kHidden512)) +
                                                 eps);
            const auto* const nw_ptr = reinterpret_cast<const uint4*>(d_next_norm_w);
            float nw[8];
            unpack_u4_to_f32x8(nw_ptr[tid], nw);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                h[i] = (h[i] * inv_rms_h) * nw[i];
            }
            auto* const out_ptr = reinterpret_cast<uint4*>(d_next_norm_out + row_off);
            out_ptr[tid] = pack_f32x8_to_u4(h);
        }
    }

    warp::kernels::pdl_launch_dependents();
}

// 6. GeGLU (gelu_pytorch_tanh(gate) * up) for FFN=2048.
__global__ void __launch_bounds__(kThreads256)
    embgemma2_geglu_tanh_bf16_kernel(const __nv_bfloat16* d_gate, const __nv_bfloat16* d_up,
                                     __nv_bfloat16* d_out, int rows, size_t in_row_stride) {
    warp::kernels::pdl_wait();

    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (row < rows) {
        const size_t in_off = static_cast<size_t>(row) * in_row_stride;
        const auto* const g_ptr = reinterpret_cast<const uint4*>(d_gate + in_off);
        const auto* const u_ptr = reinterpret_cast<const uint4*>(d_up + in_off);
        auto* const out_ptr =
            reinterpret_cast<uint4*>(d_out + (static_cast<size_t>(row) * kFfn2048));

        float g[8];
        float u[8];
        unpack_u4_to_f32x8(g_ptr[tid], g);
        unpack_u4_to_f32x8(u_ptr[tid], u);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            g[i] = round_bf16_f32(gelu_tanh_f32(g[i])) * u[i];
        }
        out_ptr[tid] = pack_f32x8_to_u4(g);
    }

    warp::kernels::pdl_launch_dependents();
}

// 7. PLE gate activation: gelu_pytorch_tanh(ple_gate) * ple_layer (H_ple=512).
__global__ void __launch_bounds__(kThreads512)
    embgemma2_gelu_tanh_mul_bf16_kernel(const __nv_bfloat16* d_ple_gate,
                                        const __nv_bfloat16* d_ple_layer, __nv_bfloat16* d_out,
                                        int rows) {
    warp::kernels::pdl_wait();

    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (row < rows) {
        const size_t off = static_cast<size_t>(row) * kHidden512;
        const auto* const g_ptr = reinterpret_cast<const uint4*>(d_ple_gate + off);
        const auto* const p_ptr = reinterpret_cast<const uint4*>(d_ple_layer + off);
        auto* const out_ptr = reinterpret_cast<uint4*>(d_out + off);

        float g[8];
        float p[8];
        unpack_u4_to_f32x8(g_ptr[tid], g);
        unpack_u4_to_f32x8(p_ptr[tid], p);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            g[i] = round_bf16_f32(gelu_tanh_f32(g[i])) * p[i];
        }
        out_ptr[tid] = pack_f32x8_to_u4(g);
    }

    warp::kernels::pdl_launch_dependents();
}

// 8. Gate A2 fused epilogue: post_per_layer_input_norm + residual + *layer_scalar + optional
// next-layer input_layernorm (or final_norm).
template <bool kFuseNext>
__global__ void __launch_bounds__(kThreads512) embgemma2_ple_postnorm_res_scale_prenorm_bf16_kernel(
    __nv_bfloat16* d_h, const __nv_bfloat16* d_ple_proj, const __nv_bfloat16* d_post_ple_w,
    const __nv_bfloat16* d_layer_scalar, const __nv_bfloat16* d_next_norm_w,
    __nv_bfloat16* d_next_norm_out, int rows, float eps) {
    warp::kernels::pdl_wait();

    __shared__ float warp_sums_a[2];
    __shared__ float warp_sums_b[2];
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    if (row < rows) {
        const size_t row_off = static_cast<size_t>(row) * kHidden512;
        const auto* const p_ptr = reinterpret_cast<const uint4*>(d_ple_proj + row_off);
        auto* const h_ptr = reinterpret_cast<uint4*>(d_h + row_off);
        const auto* const pw_ptr = reinterpret_cast<const uint4*>(d_post_ple_w);

        float p[8];
        float pw[8];
        float h[8];
        unpack_u4_to_f32x8(p_ptr[tid], p);
        unpack_u4_to_f32x8(pw_ptr[tid], pw);
        unpack_u4_to_f32x8(h_ptr[tid], h);

        float ss_p = 0.0F;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            ss_p = fmaf(p[i], p[i], ss_p);
        }
        const float inv_rms_p =
            1.0F /
            sqrtf((block_reduce_sum_2warps(ss_p, warp_sums_a) / static_cast<float>(kHidden512)) +
                  eps);
        const float layer_scale = __bfloat162float(d_layer_scalar[0]);

        float ss_h = 0.0F;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float pn = round_bf16_f32((p[i] * inv_rms_p) * pw[i]);
            const float h_sum = round_bf16_f32(h[i] + pn);
            h[i] = round_bf16_f32(h_sum * layer_scale);
            if constexpr (kFuseNext) {
                ss_h = fmaf(h[i], h[i], ss_h);
            }
        }
        h_ptr[tid] = pack_f32x8_to_u4(h);

        if constexpr (kFuseNext) {
            const float inv_rms_h = 1.0F / sqrtf((block_reduce_sum_2warps(ss_h, warp_sums_b) /
                                                  static_cast<float>(kHidden512)) +
                                                 eps);
            const auto* const nw_ptr = reinterpret_cast<const uint4*>(d_next_norm_w);
            float nw[8];
            unpack_u4_to_f32x8(nw_ptr[tid], nw);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                h[i] = (h[i] * inv_rms_h) * nw[i];
            }
            auto* const out_ptr = reinterpret_cast<uint4*>(d_next_norm_out + row_off);
            out_ptr[tid] = pack_f32x8_to_u4(h);
        }
    }

    warp::kernels::pdl_launch_dependents();
}

// 9a. Gate A2 unfused ablation: in-place residual add h += branch.
__global__ void __launch_bounds__(kThreads512)
    embgemma2_residual_add_bf16_kernel(__nv_bfloat16* d_h, const __nv_bfloat16* d_branch,
                                       int rows) {
    warp::kernels::pdl_wait();

    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (row < rows) {
        const size_t off = static_cast<size_t>(row) * kHidden512;
        auto* const h_ptr = reinterpret_cast<uint4*>(d_h + off);
        const auto* const b_ptr = reinterpret_cast<const uint4*>(d_branch + off);
        float h[8];
        float b[8];
        unpack_u4_to_f32x8(h_ptr[tid], h);
        unpack_u4_to_f32x8(b_ptr[tid], b);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            h[i] += b[i];
        }
        h_ptr[tid] = pack_f32x8_to_u4(h);
    }

    warp::kernels::pdl_launch_dependents();
}

// 9b. Gate A2 unfused ablation: in-place layer scalar multiply h *= layer_scalar[0].
__global__ void __launch_bounds__(kThreads512)
    embgemma2_scale_scalar_bf16_kernel(__nv_bfloat16* d_h, const __nv_bfloat16* d_layer_scalar,
                                       int rows) {
    warp::kernels::pdl_wait();

    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (row < rows) {
        const float scale = __bfloat162float(d_layer_scalar[0]);
        auto* const h_ptr = reinterpret_cast<uint4*>(d_h + (static_cast<size_t>(row) * kHidden512));
        float h[8];
        unpack_u4_to_f32x8(h_ptr[tid], h);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            h[i] *= scale;
        }
        h_ptr[tid] = pack_f32x8_to_u4(h);
    }

    warp::kernels::pdl_launch_dependents();
}

// 10. Zero padded tail rows [actual_seq_len, bucket_rows) in CUDA Graph mode.
__global__ void __launch_bounds__(kThreads256)
    embgemma2_zero_tail_rows_bf16_kernel(__nv_bfloat16* d_buf, const int32_t* d_actual_seq_len,
                                         int bucket_rows, int row_vecs_u4) {
    warp::kernels::pdl_wait();

    const int row = static_cast<int>(blockIdx.x);
    const int actual = *d_actual_seq_len;
    if (row >= actual && row < bucket_rows) {
        auto* const dst =
            reinterpret_cast<uint4*>(d_buf + (static_cast<size_t>(row) * row_vecs_u4 * 8U));
        for (int v = static_cast<int>(threadIdx.x); v < row_vecs_u4; v += kThreads256) {
            dst[v] = make_uint4(0U, 0U, 0U, 0U);
        }
    }

    warp::kernels::pdl_launch_dependents();
}

// 11. Commuted Step 5a: FP32 mean pool over [seq_beg, seq_end) of H=512 BF16 rows -> FP32 [B, 512].
__global__ void __launch_bounds__(kThreads256)
    embgemma2_mean_pool_f32_kernel(const __nv_bfloat16* d_h_norm, const int32_t* d_seq_offsets,
                                   const int32_t* d_single_seq_len, float* d_pooled_f32,
                                   int batch_size) {
    warp::kernels::pdl_wait();

    const int seq = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (seq < batch_size) {
        const int beg = (d_single_seq_len != nullptr) ? 0 : d_seq_offsets[seq];
        const int end = (d_single_seq_len != nullptr) ? *d_single_seq_len : d_seq_offsets[seq + 1];
        const float inv_len = (end > beg) ? (1.0F / static_cast<float>(end - beg)) : 0.0F;

        const int c0 = tid;
        const int c1 = tid + kThreads256;
        float s0 = 0.0F;
        float s1 = 0.0F;
        for (int t = beg; t < end; ++t) {
            const __nv_bfloat16* const row = d_h_norm + (static_cast<size_t>(t) * kHidden512);
            s0 += __bfloat162float(row[c0]);
            s1 += __bfloat162float(row[c1]);
        }
        float* const out = d_pooled_f32 + (static_cast<size_t>(seq) * kHidden512);
        out[c0] = s0 * inv_len;
        out[c1] = s1 * inv_len;
    }

    warp::kernels::pdl_launch_dependents();
}

// 12. Commuted Step 5b: FP32 [B, 512] @ BF16 [out_dim, 512].T -> FP32 [B, out_dim].
// Each warp loads 1 full row of W_proj (16 floats/lane) into registers once and streams all B.
__global__ void __launch_bounds__(128)
    embgemma2_proj_f32_bf16w_kernel(const float* d_pooled_f32, const __nv_bfloat16* d_proj_w,
                                    float* d_proj_f32, int batch_size, int out_dim) {
    warp::kernels::pdl_wait();

    const int warp = static_cast<int>(threadIdx.x >> 5U);
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int out_row = (static_cast<int>(blockIdx.x) * 4) + warp;

    if (out_row < out_dim) {
        const auto* const w_row =
            reinterpret_cast<const uint4*>(d_proj_w + (static_cast<size_t>(out_row) * kHidden512));
        float w_lo[8];
        float w_hi[8];
        unpack_u4_to_f32x8(w_row[lane * 2], w_lo);
        unpack_u4_to_f32x8(w_row[(lane * 2) + 1], w_hi);

        for (int b = 0; b < batch_size; ++b) {
            const auto* const x_row = reinterpret_cast<const float4*>(
                d_pooled_f32 + (static_cast<size_t>(b) * kHidden512));
            const float4 x0 = x_row[lane * 4];
            const float4 x1 = x_row[(lane * 4) + 1];
            const float4 x2 = x_row[(lane * 4) + 2];
            const float4 x3 = x_row[(lane * 4) + 3];

            float acc = fmaf(w_lo[0], x0.x, 0.0F);
            acc = fmaf(w_lo[1], x0.y, acc);
            acc = fmaf(w_lo[2], x0.z, acc);
            acc = fmaf(w_lo[3], x0.w, acc);
            acc = fmaf(w_lo[4], x1.x, acc);
            acc = fmaf(w_lo[5], x1.y, acc);
            acc = fmaf(w_lo[6], x1.z, acc);
            acc = fmaf(w_lo[7], x1.w, acc);
            acc = fmaf(w_hi[0], x2.x, acc);
            acc = fmaf(w_hi[1], x2.y, acc);
            acc = fmaf(w_hi[2], x2.z, acc);
            acc = fmaf(w_hi[3], x2.w, acc);
            acc = fmaf(w_hi[4], x3.x, acc);
            acc = fmaf(w_hi[5], x3.y, acc);
            acc = fmaf(w_hi[6], x3.z, acc);
            acc = fmaf(w_hi[7], x3.w, acc);

            const float dot = warp_reduce_sum(acc);
            if (lane == 0) {
                d_proj_f32[(static_cast<size_t>(b) * static_cast<size_t>(out_dim)) + out_row] = dot;
            }
        }
    }

    warp::kernels::pdl_launch_dependents();
}

// 13. Step 5c: MRL slice [:dim] + FP32 L2 normalization (x / max(||x||_2, 1e-12f)).
__global__ void __launch_bounds__(kThreads256)
    embgemma2_mrl_l2norm_f32_kernel(const float* d_proj_f32, float* d_out_f32, int batch_size,
                                    int full_dim, int resolved_dim, const int32_t* d_resolved_dim) {
    warp::kernels::pdl_wait();

    __shared__ float warp_sums[8];
    const int seq = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    if (seq < batch_size) {
        const int dim = (d_resolved_dim != nullptr) ? *d_resolved_dim : resolved_dim;
        const float* const src = d_proj_f32 + (static_cast<size_t>(seq) * full_dim);
        float* const dst = d_out_f32 + (static_cast<size_t>(seq) * dim);

        float ss = 0.0F;
        for (int c = tid; c < dim; c += kThreads256) {
            const float v = src[c];
            ss = fmaf(v, v, ss);
        }
        const float total_ss = block_reduce_sum_8warps(ss, warp_sums);
        const float inv_norm = 1.0F / fmaxf(sqrtf(total_ss), kL2NormEps);

        for (int c = tid; c < dim; c += kThreads256) {
            dst[c] = src[c] * inv_norm;
        }
    }

    warp::kernels::pdl_launch_dependents();
}

// 14. Gate A3 uncommuted ablation: MeanPool(projected BF16 [T, 768]) -> MRL[:dim] -> FP32 L2 norm.
__global__ void __launch_bounds__(kThreads256)
    embgemma2_mean_pool_mrl_l2norm_bf16_to_f32_kernel(const __nv_bfloat16* d_proj_bf16,
                                                      const int32_t* d_seq_offsets,
                                                      float* d_out_f32, int batch_size,
                                                      int full_dim, int resolved_dim) {
    warp::kernels::pdl_wait();

    __shared__ float s_pooled[768];
    __shared__ float warp_sums[8];
    const int seq = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    if (seq < batch_size) {
        const int beg = d_seq_offsets[seq];
        const int end = d_seq_offsets[seq + 1];
        const float inv_len = (end > beg) ? (1.0F / static_cast<float>(end - beg)) : 0.0F;

        float ss = 0.0F;
        for (int c = tid; c < resolved_dim; c += kThreads256) {
            float sum = 0.0F;
            for (int t = beg; t < end; ++t) {
                sum += __bfloat162float(d_proj_bf16[(static_cast<size_t>(t) * full_dim) + c]);
            }
            const float mean = sum * inv_len;
            s_pooled[c] = mean;
            ss = fmaf(mean, mean, ss);
        }
        const float total_ss = block_reduce_sum_8warps(ss, warp_sums);
        const float inv_norm = 1.0F / fmaxf(sqrtf(total_ss), kL2NormEps);

        float* const dst = d_out_f32 + (static_cast<size_t>(seq) * resolved_dim);
        for (int c = tid; c < resolved_dim; c += kThreads256) {
            dst[c] = s_pooled[c] * inv_norm;
        }
    }

    warp::kernels::pdl_launch_dependents();
}

// 15a. Dynamic per-tensor FP8 activation amax reduction.
__global__ void __launch_bounds__(kThreads256)
    embgemma2_quant_bf16_to_fp8_amax_kernel(const __nv_bfloat16* d_x, float* d_amax_scratch,
                                            uint64_t n_vec8) {
    warp::kernels::pdl_wait();

    __shared__ float warp_maxes[8];
    float local_max = 0.0F;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(kThreads256);
    const auto* const x_vec = reinterpret_cast<const uint4*>(d_x);
    for (uint64_t idx = (static_cast<uint64_t>(blockIdx.x) * kThreads256) + threadIdx.x;
         idx < n_vec8; idx += stride) {
        float v[8];
        unpack_u4_to_f32x8(x_vec[idx], v);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            local_max = fmaxf(local_max, fabsf(v[i]));
        }
    }
    const float cta_max = block_reduce_max_8warps(local_max, warp_maxes);
    if (threadIdx.x == 0U) {
        d_amax_scratch[blockIdx.x] = cta_max;
    }

    warp::kernels::pdl_launch_dependents();
}

// 15b. Dynamic per-tensor FP8 E4M3 activation quantization.
__global__ void __launch_bounds__(kThreads256)
    embgemma2_quant_bf16_to_fp8_encode_kernel(const __nv_bfloat16* d_x, const float* d_amax_scratch,
                                              uint8_t* d_codes_e4m3, float* d_scale_out,
                                              uint64_t n_vec8, uint32_t amax_blocks) {
    warp::kernels::pdl_wait();

    __shared__ float warp_maxes[8];
    const float partial = (threadIdx.x < amax_blocks) ? d_amax_scratch[threadIdx.x] : 0.0F;
    const float amax = block_reduce_max_8warps(partial, warp_maxes);
    const float s_a = (amax == 0.0F) ? 1.0F : __fdiv_rn(amax, kFp8E4M3Max);
    if (blockIdx.x == 0U && threadIdx.x == 0U) {
        *d_scale_out = s_a;
    }

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(kThreads256);
    const auto* const x_vec = reinterpret_cast<const uint4*>(d_x);
    auto* const out_vec = reinterpret_cast<uint2*>(d_codes_e4m3);
    for (uint64_t idx = (static_cast<uint64_t>(blockIdx.x) * kThreads256) + threadIdx.x;
         idx < n_vec8; idx += stride) {
        float v[8];
        unpack_u4_to_f32x8(x_vec[idx], v);
        const uint16_t p0 = f32x2_to_e4m3x2(__fdiv_rn(v[0], s_a), __fdiv_rn(v[1], s_a));
        const uint16_t p1 = f32x2_to_e4m3x2(__fdiv_rn(v[2], s_a), __fdiv_rn(v[3], s_a));
        const uint16_t p2 = f32x2_to_e4m3x2(__fdiv_rn(v[4], s_a), __fdiv_rn(v[5], s_a));
        const uint16_t p3 = f32x2_to_e4m3x2(__fdiv_rn(v[6], s_a), __fdiv_rn(v[7], s_a));
        out_vec[idx] = make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16U),
                                  static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16U));
    }

    warp::kernels::pdl_launch_dependents();
}

// 16. Block-32 UE8M0 tiled_128x4 MXFP8 activation quantization matching CublasLtExecutor.
__global__ void __launch_bounds__(kThreads256)
    embgemma2_quant_bf16_to_mxfp8_g32_kernel(const __nv_bfloat16* d_x, uint8_t* d_codes_e4m3,
                                             uint8_t* d_scales_ue8m0, uint64_t rows,
                                             uint64_t k_groups, uint64_t k_tiles,
                                             uint32_t quant_blocks, uint32_t pad_blocks) {
    warp::kernels::pdl_wait();

    if (blockIdx.x < quant_blocks) {
        const int sub_lane = static_cast<int>(threadIdx.x & 3U);
        const uint64_t total_groups = rows * k_groups;
        const uint64_t start_group =
            (static_cast<uint64_t>(blockIdx.x) * kMxfp8GroupsPerBlock) + (threadIdx.x >> 2U);
        const uint64_t group_stride = static_cast<uint64_t>(quant_blocks) * kMxfp8GroupsPerBlock;
        const uint64_t padded_groups =
            ((total_groups + kMxfp8GroupsPerBlock - 1ULL) / kMxfp8GroupsPerBlock) *
            kMxfp8GroupsPerBlock;

        for (uint64_t g = start_group; g < padded_groups; g += group_stride) {
            const bool active = g < total_groups;
            float v[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
            if (active) {
                const size_t base =
                    (static_cast<size_t>(g) * 32U) + (static_cast<size_t>(sub_lane) * 8U);
                unpack_u4_to_f32x8(*reinterpret_cast<const uint4*>(d_x + base), v);
            }

            float amax = 0.0F;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                amax = fmaxf(amax, fabsf(v[i]));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 2));

            if (active) {
                const uint8_t scale_ue8m0 = compute_mxfp8_scale_ue8m0(amax);
                uint2 packed = make_uint2(0U, 0U);
                if (amax > 0.0F) {
                    const float inv_s =
                        __uint_as_float((254U - static_cast<uint32_t>(scale_ue8m0)) << 23U);
                    const uint16_t p0 = f32x2_to_e4m3x2(v[0] * inv_s, v[1] * inv_s);
                    const uint16_t p1 = f32x2_to_e4m3x2(v[2] * inv_s, v[3] * inv_s);
                    const uint16_t p2 = f32x2_to_e4m3x2(v[4] * inv_s, v[5] * inv_s);
                    const uint16_t p3 = f32x2_to_e4m3x2(v[6] * inv_s, v[7] * inv_s);
                    packed =
                        make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16U),
                                   static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16U));
                }
                const size_t out_off =
                    (static_cast<size_t>(g) * 32U) + (static_cast<size_t>(sub_lane) * 8U);
                *reinterpret_cast<uint2*>(d_codes_e4m3 + out_off) = packed;

                if (sub_lane == 0) {
                    const uint64_t row = g / k_groups;
                    const uint64_t kg = g - (row * k_groups);
                    const size_t scale_off = mxfp8_scale_offset(row, kg, k_tiles);
                    d_scales_ue8m0[scale_off] = scale_ue8m0;
                    if (kg + 1ULL == k_groups) {
                        const uint32_t tail_cols = static_cast<uint32_t>(3ULL - (kg & 3ULL));
                        for (uint32_t c = 1U; c <= tail_cols; ++c) {
                            d_scales_ue8m0[scale_off + c] = kMxfp8ScaleUnit;
                        }
                    }
                }
            }
        }
    } else {
        const uint64_t pad_block = static_cast<uint64_t>(blockIdx.x - quant_blocks);
        const uint64_t pad_stride = static_cast<uint64_t>(pad_blocks) * kThreads256;
        const uint64_t last_row_tile = (rows - 1ULL) >> 7U;
        const uint64_t pad_rows = ((last_row_tile + 1ULL) << 7U) - rows;
        const uint64_t pad_words = pad_rows * k_tiles;

        for (uint64_t idx = (pad_block * kThreads256) + threadIdx.x; idx < pad_words;
             idx += pad_stride) {
            const uint64_t k_tile = idx / pad_rows;
            const uint64_t r_off = idx - (k_tile * pad_rows);
            const uint64_t in_tile_row = (rows + r_off) & 127ULL;
            const size_t tile_base =
                static_cast<size_t>(((last_row_tile * k_tiles) + k_tile) << 9U);
            const size_t in_tile_off =
                static_cast<size_t>(((in_tile_row & 31ULL) << 4U) + ((in_tile_row >> 5U) << 2U));
            *reinterpret_cast<uint32_t*>(d_scales_ue8m0 + tile_base + in_tile_off) =
                kMxfp8ScalePadWord;
        }
    }

    warp::kernels::pdl_launch_dependents();
}

} // namespace

namespace detail {

warp_status_t launch_embgemma2_embed_gather_scale_bf16(const __nv_bfloat16* embed_table,
                                                       const int32_t* d_tokens,
                                                       __nv_bfloat16* d_out, int total_tokens,
                                                       int hidden_size, int vocab_size,
                                                       float embed_scale,
                                                       cudaStream_t stream) noexcept {
    if (embed_table == nullptr || d_tokens == nullptr || d_out == nullptr || total_tokens <= 0 ||
        hidden_size != kHidden512 || vocab_size <= 0 || !is_aligned_16(embed_table) ||
        !is_aligned_16(d_out)) {
        return WARP_ERR_INVALID_ARG;
    }
    return warp::kernels::launch_pdl(embgemma2_embed_gather_scale_bf16_kernel,
                                     dim3(static_cast<uint32_t>(total_tokens)), dim3(kThreads512),
                                     0U, stream, embed_table, d_tokens, d_out, total_tokens,
                                     vocab_size, embed_scale);
}

warp_status_t launch_embgemma2_scatter_media_bf16(const __nv_bfloat16* d_media_src,
                                                  const int32_t* d_dst_indices,
                                                  __nv_bfloat16* d_inputs_embeds,
                                                  int num_media_tokens, int hidden_size,
                                                  cudaStream_t stream) noexcept {
    if (num_media_tokens == 0) {
        return WARP_OK;
    }
    if (d_media_src == nullptr || d_dst_indices == nullptr || d_inputs_embeds == nullptr ||
        num_media_tokens < 0 || hidden_size != kHidden512 || !is_aligned_16(d_media_src) ||
        !is_aligned_16(d_inputs_embeds)) {
        return WARP_ERR_INVALID_ARG;
    }
    return warp::kernels::launch_pdl(embgemma2_scatter_media_bf16_kernel,
                                     dim3(static_cast<uint32_t>(num_media_tokens)),
                                     dim3(kThreads512), 0U, stream, d_media_src, d_dst_indices,
                                     d_inputs_embeds, num_media_tokens);
}

warp_status_t launch_embgemma2_ple_scale_rmsnorm_bf16(
    const __nv_bfloat16* d_ple_raw, const __nv_bfloat16* d_norm_w, __nv_bfloat16* d_ple_out,
    int total_tokens, int num_layers, int hidden_ple, float ple_scale, float eps,
    bool transpose_to_layer_major, cudaStream_t stream) noexcept {
    if (d_ple_raw == nullptr || d_norm_w == nullptr || d_ple_out == nullptr || total_tokens <= 0 ||
        num_layers <= 0 || hidden_ple != kHidden512 || !is_aligned_16(d_ple_raw) ||
        !is_aligned_16(d_norm_w) || !is_aligned_16(d_ple_out)) {
        return WARP_ERR_INVALID_ARG;
    }
    const dim3 grid(static_cast<uint32_t>(total_tokens * num_layers));
    if (transpose_to_layer_major) {
        return warp::kernels::launch_pdl(embgemma2_ple_scale_rmsnorm_bf16_kernel<true>, grid,
                                         dim3(kThreads512), 0U, stream, d_ple_raw, d_norm_w,
                                         d_ple_out, total_tokens, num_layers, ple_scale, eps);
    }
    return warp::kernels::launch_pdl(embgemma2_ple_scale_rmsnorm_bf16_kernel<false>, grid,
                                     dim3(kThreads512), 0U, stream, d_ple_raw, d_norm_w, d_ple_out,
                                     total_tokens, num_layers, ple_scale, eps);
}

warp_status_t launch_embgemma2_rmsnorm_bf16(const __nv_bfloat16* d_src,
                                            const __nv_bfloat16* d_norm_w, __nv_bfloat16* d_dst,
                                            int rows, int hidden_size, float eps,
                                            cudaStream_t stream) noexcept {
    if (d_src == nullptr || d_norm_w == nullptr || d_dst == nullptr || rows <= 0 ||
        hidden_size != kHidden512 || !is_aligned_16(d_src) || !is_aligned_16(d_norm_w) ||
        !is_aligned_16(d_dst)) {
        return WARP_ERR_INVALID_ARG;
    }
    return warp::kernels::launch_pdl(embgemma2_rmsnorm_bf16_kernel,
                                     dim3(static_cast<uint32_t>(rows)), dim3(kThreads512), 0U,
                                     stream, d_src, d_norm_w, d_dst, rows, eps);
}

warp_status_t launch_embgemma2_post_norm_res_prenorm_bf16(
    __nv_bfloat16* d_h, const __nv_bfloat16* d_branch, const __nv_bfloat16* d_post_norm_w,
    const __nv_bfloat16* d_next_norm_w, __nv_bfloat16* d_next_norm_out, int rows, int hidden_size,
    float eps, cudaStream_t stream) noexcept {
    if (d_h == nullptr || d_branch == nullptr || d_post_norm_w == nullptr || rows <= 0 ||
        hidden_size != kHidden512 || !is_aligned_16(d_h) || !is_aligned_16(d_branch) ||
        !is_aligned_16(d_post_norm_w)) {
        return WARP_ERR_INVALID_ARG;
    }
    const dim3 grid(static_cast<uint32_t>(rows));
    if (d_next_norm_w != nullptr) {
        if (d_next_norm_out == nullptr || !is_aligned_16(d_next_norm_w) ||
            !is_aligned_16(d_next_norm_out)) {
            return WARP_ERR_INVALID_ARG;
        }
        return warp::kernels::launch_pdl(embgemma2_post_norm_res_prenorm_bf16_kernel<true>, grid,
                                         dim3(kThreads512), 0U, stream, d_h, d_branch,
                                         d_post_norm_w, d_next_norm_w, d_next_norm_out, rows, eps);
    }
    return warp::kernels::launch_pdl(embgemma2_post_norm_res_prenorm_bf16_kernel<false>, grid,
                                     dim3(kThreads512), 0U, stream, d_h, d_branch, d_post_norm_w,
                                     nullptr, nullptr, rows, eps);
}

warp_status_t launch_embgemma2_geglu_tanh_bf16(const __nv_bfloat16* d_gate,
                                               const __nv_bfloat16* d_up, __nv_bfloat16* d_out,
                                               int rows, int ffn_dim, int in_row_stride,
                                               cudaStream_t stream) noexcept {
    if (d_gate == nullptr || d_up == nullptr || d_out == nullptr || rows <= 0 ||
        ffn_dim != kFfn2048 || in_row_stride < kFfn2048 || (in_row_stride % 8) != 0 ||
        !is_aligned_16(d_gate) || !is_aligned_16(d_up) || !is_aligned_16(d_out)) {
        return WARP_ERR_INVALID_ARG;
    }
    return warp::kernels::launch_pdl(
        embgemma2_geglu_tanh_bf16_kernel, dim3(static_cast<uint32_t>(rows)), dim3(kThreads256), 0U,
        stream, d_gate, d_up, d_out, rows, static_cast<size_t>(in_row_stride));
}

warp_status_t launch_embgemma2_gelu_tanh_mul_bf16(const __nv_bfloat16* d_ple_gate,
                                                  const __nv_bfloat16* d_ple_layer,
                                                  __nv_bfloat16* d_out, int rows, int hidden_ple,
                                                  cudaStream_t stream) noexcept {
    if (d_ple_gate == nullptr || d_ple_layer == nullptr || d_out == nullptr || rows <= 0 ||
        hidden_ple != kHidden512 || !is_aligned_16(d_ple_gate) || !is_aligned_16(d_ple_layer) ||
        !is_aligned_16(d_out)) {
        return WARP_ERR_INVALID_ARG;
    }
    return warp::kernels::launch_pdl(embgemma2_gelu_tanh_mul_bf16_kernel,
                                     dim3(static_cast<uint32_t>(rows)), dim3(kThreads512), 0U,
                                     stream, d_ple_gate, d_ple_layer, d_out, rows);
}

warp_status_t launch_embgemma2_ple_postnorm_res_scale_prenorm_bf16(
    __nv_bfloat16* d_h, const __nv_bfloat16* d_ple_proj, const __nv_bfloat16* d_post_ple_w,
    const __nv_bfloat16* d_layer_scalar, const __nv_bfloat16* d_next_norm_w,
    __nv_bfloat16* d_next_norm_out, int rows, int hidden_size, float eps,
    cudaStream_t stream) noexcept {
    if (d_h == nullptr || d_ple_proj == nullptr || d_post_ple_w == nullptr ||
        d_layer_scalar == nullptr || rows <= 0 || hidden_size != kHidden512 ||
        !is_aligned_16(d_h) || !is_aligned_16(d_ple_proj) || !is_aligned_16(d_post_ple_w)) {
        return WARP_ERR_INVALID_ARG;
    }
    const dim3 grid(static_cast<uint32_t>(rows));
    if (d_next_norm_w != nullptr) {
        if (d_next_norm_out == nullptr || !is_aligned_16(d_next_norm_w) ||
            !is_aligned_16(d_next_norm_out)) {
            return WARP_ERR_INVALID_ARG;
        }
        return warp::kernels::launch_pdl(embgemma2_ple_postnorm_res_scale_prenorm_bf16_kernel<true>,
                                         grid, dim3(kThreads512), 0U, stream, d_h, d_ple_proj,
                                         d_post_ple_w, d_layer_scalar, d_next_norm_w,
                                         d_next_norm_out, rows, eps);
    }
    return warp::kernels::launch_pdl(embgemma2_ple_postnorm_res_scale_prenorm_bf16_kernel<false>,
                                     grid, dim3(kThreads512), 0U, stream, d_h, d_ple_proj,
                                     d_post_ple_w, d_layer_scalar, nullptr, nullptr, rows, eps);
}

warp_status_t launch_embgemma2_residual_add_bf16(__nv_bfloat16* d_h, const __nv_bfloat16* d_branch,
                                                 int rows, int hidden_size,
                                                 cudaStream_t stream) noexcept {
    if (d_h == nullptr || d_branch == nullptr || rows <= 0 || hidden_size != kHidden512 ||
        !is_aligned_16(d_h) || !is_aligned_16(d_branch)) {
        return WARP_ERR_INVALID_ARG;
    }
    return warp::kernels::launch_pdl(embgemma2_residual_add_bf16_kernel,
                                     dim3(static_cast<uint32_t>(rows)), dim3(kThreads512), 0U,
                                     stream, d_h, d_branch, rows);
}

warp_status_t launch_embgemma2_scale_scalar_bf16(__nv_bfloat16* d_h,
                                                 const __nv_bfloat16* d_layer_scalar, int rows,
                                                 int hidden_size, cudaStream_t stream) noexcept {
    if (d_h == nullptr || d_layer_scalar == nullptr || rows <= 0 || hidden_size != kHidden512 ||
        !is_aligned_16(d_h)) {
        return WARP_ERR_INVALID_ARG;
    }
    return warp::kernels::launch_pdl(embgemma2_scale_scalar_bf16_kernel,
                                     dim3(static_cast<uint32_t>(rows)), dim3(kThreads512), 0U,
                                     stream, d_h, d_layer_scalar, rows);
}

warp_status_t launch_embgemma2_zero_tail_rows_bf16(__nv_bfloat16* d_buf,
                                                   const int32_t* d_actual_seq_len, int bucket_rows,
                                                   int row_elems, cudaStream_t stream) noexcept {
    if (d_buf == nullptr || d_actual_seq_len == nullptr || bucket_rows <= 0 || row_elems <= 0 ||
        (row_elems % 8) != 0 || !is_aligned_16(d_buf)) {
        return WARP_ERR_INVALID_ARG;
    }
    return warp::kernels::launch_pdl(
        embgemma2_zero_tail_rows_bf16_kernel, dim3(static_cast<uint32_t>(bucket_rows)),
        dim3(kThreads256), 0U, stream, d_buf, d_actual_seq_len, bucket_rows, row_elems / 8);
}

warp_status_t launch_embgemma2_mean_pool_f32(const __nv_bfloat16* d_h_norm,
                                             const int32_t* d_seq_offsets,
                                             const int32_t* d_single_seq_len, float* d_pooled_f32,
                                             int batch_size, int hidden_size,
                                             cudaStream_t stream) noexcept {
    if (d_h_norm == nullptr || d_pooled_f32 == nullptr || batch_size <= 0 ||
        hidden_size != kHidden512 || (d_seq_offsets == nullptr && d_single_seq_len == nullptr)) {
        return WARP_ERR_INVALID_ARG;
    }
    return warp::kernels::launch_pdl(
        embgemma2_mean_pool_f32_kernel, dim3(static_cast<uint32_t>(batch_size)), dim3(kThreads256),
        0U, stream, d_h_norm, d_seq_offsets, d_single_seq_len, d_pooled_f32, batch_size);
}

warp_status_t launch_embgemma2_proj_f32_bf16w(const float* d_pooled_f32,
                                              const __nv_bfloat16* d_proj_w, float* d_proj_f32,
                                              int batch_size, int hidden_size, int out_dim,
                                              cudaStream_t stream) noexcept {
    if (d_pooled_f32 == nullptr || d_proj_w == nullptr || d_proj_f32 == nullptr ||
        batch_size <= 0 || hidden_size != kHidden512 || out_dim <= 0 ||
        !is_aligned_16(d_pooled_f32) || !is_aligned_16(d_proj_w)) {
        return WARP_ERR_INVALID_ARG;
    }
    const uint32_t grid_x = static_cast<uint32_t>((out_dim + 3) / 4);
    return warp::kernels::launch_pdl(embgemma2_proj_f32_bf16w_kernel, dim3(grid_x), dim3(128U), 0U,
                                     stream, d_pooled_f32, d_proj_w, d_proj_f32, batch_size,
                                     out_dim);
}

warp_status_t launch_embgemma2_mrl_l2norm_f32(const float* d_proj_f32, float* d_out_f32,
                                              int batch_size, int full_dim, int resolved_dim,
                                              const int32_t* d_resolved_dim,
                                              cudaStream_t stream) noexcept {
    if (d_proj_f32 == nullptr || d_out_f32 == nullptr || batch_size <= 0 || full_dim <= 0 ||
        (d_resolved_dim == nullptr && (resolved_dim <= 0 || resolved_dim > full_dim))) {
        return WARP_ERR_INVALID_ARG;
    }
    return warp::kernels::launch_pdl(
        embgemma2_mrl_l2norm_f32_kernel, dim3(static_cast<uint32_t>(batch_size)), dim3(kThreads256),
        0U, stream, d_proj_f32, d_out_f32, batch_size, full_dim, resolved_dim, d_resolved_dim);
}

warp_status_t launch_embgemma2_mean_pool_mrl_l2norm_bf16_to_f32(const __nv_bfloat16* d_proj_bf16,
                                                                const int32_t* d_seq_offsets,
                                                                float* d_out_f32, int batch_size,
                                                                int full_dim, int resolved_dim,
                                                                cudaStream_t stream) noexcept {
    if (d_proj_bf16 == nullptr || d_seq_offsets == nullptr || d_out_f32 == nullptr ||
        batch_size <= 0 || full_dim != 768 || resolved_dim <= 0 || resolved_dim > full_dim) {
        return WARP_ERR_INVALID_ARG;
    }
    return warp::kernels::launch_pdl(embgemma2_mean_pool_mrl_l2norm_bf16_to_f32_kernel,
                                     dim3(static_cast<uint32_t>(batch_size)), dim3(kThreads256), 0U,
                                     stream, d_proj_bf16, d_seq_offsets, d_out_f32, batch_size,
                                     full_dim, resolved_dim);
}

warp_status_t launch_embgemma2_quant_bf16_to_fp8(const __nv_bfloat16* d_x, uint8_t* d_codes_e4m3,
                                                 float* d_scale_out, float* d_amax_scratch,
                                                 int64_t rows, int64_t k_dim,
                                                 cudaStream_t stream) noexcept {
    if (d_x == nullptr || d_codes_e4m3 == nullptr || d_scale_out == nullptr ||
        d_amax_scratch == nullptr || rows <= 0LL || k_dim <= 0LL || ((rows * k_dim) & 7LL) != 0LL ||
        !is_aligned_16(d_x) || !is_aligned_8(d_codes_e4m3) || !is_aligned_4(d_scale_out) ||
        !is_aligned_4(d_amax_scratch)) {
        return WARP_ERR_INVALID_ARG;
    }
    const uint64_t n_vec8 = (static_cast<uint64_t>(rows) * static_cast<uint64_t>(k_dim)) >> 3U;
    const uint64_t total_ctas = (n_vec8 + kThreads256 - 1ULL) / kThreads256;
    const auto amax_blocks = static_cast<uint32_t>(std::min<uint64_t>(kMaxAmaxBlocks, total_ctas));
    const auto quant_blocks = static_cast<uint32_t>(std::min<uint64_t>(kMaxGridBlocks, total_ctas));

    if (const warp_status_t st =
            warp::kernels::launch_pdl(embgemma2_quant_bf16_to_fp8_amax_kernel, dim3(amax_blocks),
                                      dim3(kThreads256), 0U, stream, d_x, d_amax_scratch, n_vec8);
        st != WARP_OK) {
        return st;
    }
    return warp::kernels::launch_pdl(embgemma2_quant_bf16_to_fp8_encode_kernel, dim3(quant_blocks),
                                     dim3(kThreads256), 0U, stream, d_x, d_amax_scratch,
                                     d_codes_e4m3, d_scale_out, n_vec8, amax_blocks);
}

warp_status_t launch_embgemma2_quant_bf16_to_mxfp8(const __nv_bfloat16* d_x, uint8_t* d_codes_e4m3,
                                                   uint8_t* d_scales_ue8m0, int64_t rows,
                                                   int64_t k_dim, cudaStream_t stream) noexcept {
    if (d_x == nullptr || d_codes_e4m3 == nullptr || d_scales_ue8m0 == nullptr || rows <= 0LL ||
        k_dim <= 0LL || (k_dim % 32LL) != 0LL || !is_aligned_16(d_x) ||
        !is_aligned_8(d_codes_e4m3) || !is_aligned_4(d_scales_ue8m0)) {
        return WARP_ERR_INVALID_ARG;
    }
    const uint64_t u_rows = static_cast<uint64_t>(rows);
    const uint64_t k_groups = static_cast<uint64_t>(k_dim) / 32ULL;
    const uint64_t k_tiles = (k_groups + 3ULL) / 4ULL;
    const uint64_t total_groups = u_rows * k_groups;
    const uint64_t padded_rows = ((u_rows + 127ULL) / 128ULL) * 128ULL;
    const uint64_t pad_words = (padded_rows - u_rows) * k_tiles;

    const auto quant_blocks = static_cast<uint32_t>(std::min<uint64_t>(
        kMaxGridBlocks, (total_groups + kMxfp8GroupsPerBlock - 1ULL) / kMxfp8GroupsPerBlock));
    const auto pad_blocks =
        (pad_words == 0ULL) ? 0U
                            : static_cast<uint32_t>(std::min<uint64_t>(
                                  kMaxGridBlocks, (pad_words + kThreads256 - 1ULL) / kThreads256));
    return warp::kernels::launch_pdl(embgemma2_quant_bf16_to_mxfp8_g32_kernel,
                                     dim3(quant_blocks + pad_blocks), dim3(kThreads256), 0U, stream,
                                     d_x, d_codes_e4m3, d_scales_ue8m0, u_rows, k_groups, k_tiles,
                                     quant_blocks, pad_blocks);
}

} // namespace detail
} // namespace warp::models::embeddinggemma2
