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

inline constexpr int kKvThreads = 128;
inline constexpr int kKvWarps = kKvThreads / detail::kWarpSize; // 4 warps
inline constexpr int kHeadDim256 = 256;

// Applies (1 + w) RMSNorm and NeoX partial M-RoPE on 256-dim vector held across 32 lanes (8/lane).
template <bool kRotary64>
__device__ __forceinline__ void
apply_rmsnorm_and_mrope_256(float v[8], const __nv_bfloat16* norm_w, const float* row_cos,
                            const float* row_sin, uint32_t rotary_dim, float rms_norm_eps,
                            float* smem_warp_256, int lane) noexcept {
    const int d_off = lane * 8;
    float ss = 0.0F;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        ss = fmaf(v[i], v[i], ss);
    }
    const float total_ss = detail::warp_sum(ss);
    const float inv_rms = 1.0F / sqrtf((total_ss * (1.0F / 256.0F)) + rms_norm_eps);

    float w[8];
    detail::load_bf16x8_f32(norm_w + d_off, w);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = v[i] * inv_rms * (1.0F + w[i]);
    }

    if constexpr (kRotary64) {
        // rotary_dim == 64 (half == 32): lanes 0..3 hold [0..31], lanes 4..7 hold [32..63].
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float peer = __shfl_xor_sync(0xFFFFFFFFU, v[i], 4);
            if (lane < 4) {
                const int j = d_off + i;
                v[i] = fmaf(v[i], row_cos[j], -(peer * row_sin[j]));
            } else if (lane < 8) {
                const int j = ((lane - 4) * 8) + i;
                v[i] = fmaf(v[i], row_cos[j], peer * row_sin[j]);
            }
        }
    } else {
        const uint32_t half_rot = rotary_dim / 2U;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            smem_warp_256[d_off + i] = v[i];
        }
        __syncwarp();
        for (uint32_t j = static_cast<uint32_t>(lane); j < half_rot; j += detail::kWarpSize) {
            const float x0 = smem_warp_256[j];
            const float x1 = smem_warp_256[j + half_rot];
            const float c = row_cos[j];
            const float s = row_sin[j];
            smem_warp_256[j] = fmaf(x0, c, -(x1 * s));
            smem_warp_256[j + half_rot] = fmaf(x1, c, x0 * s);
        }
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = smem_warp_256[d_off + i];
        }
        __syncwarp();
    }
}

__device__ __forceinline__ void quantize_store_nvfp4_256(const float v[8], uint8_t* codes_dst,
                                                         uint8_t* scales_dst,
                                                         float* global_scale_dst,
                                                         int lane) noexcept {
    float local_amax = 0.0F;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        local_amax = fmaxf(local_amax, fabsf(v[i]));
    }
    const float vec_amax = detail::warp_max(local_amax);
    const float global_scale =
        (vec_amax > 0.0F) ? __fdiv_rn(vec_amax, detail::kFp8E4M3Max * detail::kFp4E2M1Max) : 1.0F;
    if (lane == 0) {
        *global_scale_dst = global_scale;
    }

    // 2 consecutive lanes (2g, 2g+1) hold 16 elements of NVFP4 scale block g = lane >> 1.
    float grp_amax = fmaxf(local_amax, __shfl_xor_sync(0xFFFFFFFFU, local_amax, 1));

    uint8_t scale_u8 = 0U;
    uint32_t packed_word = 0U;
    if (grp_amax > 0.0F) {
        const float denom = detail::kFp4E2M1Max * global_scale;
        const float raw_s = (denom > 0.0F && isfinite(denom))
                                ? __fdiv_rn(grp_amax, denom)
                                : __fdiv_rn(__fdiv_rn(grp_amax, detail::kFp4E2M1Max), global_scale);
        scale_u8 = detail::f32_to_ue4m3_sat(raw_s);
        const float s_blk = detail::ue4m3_to_f32(scale_u8);
        const float total_scale = s_blk * global_scale;

        const uint8_t n0 = detail::f32_to_e2m1_rne(
            detail::scale_div_nvfp4(v[0], s_blk, global_scale, total_scale));
        const uint8_t n1 = detail::f32_to_e2m1_rne(
            detail::scale_div_nvfp4(v[1], s_blk, global_scale, total_scale));
        const uint8_t n2 = detail::f32_to_e2m1_rne(
            detail::scale_div_nvfp4(v[2], s_blk, global_scale, total_scale));
        const uint8_t n3 = detail::f32_to_e2m1_rne(
            detail::scale_div_nvfp4(v[3], s_blk, global_scale, total_scale));
        const uint8_t n4 = detail::f32_to_e2m1_rne(
            detail::scale_div_nvfp4(v[4], s_blk, global_scale, total_scale));
        const uint8_t n5 = detail::f32_to_e2m1_rne(
            detail::scale_div_nvfp4(v[5], s_blk, global_scale, total_scale));
        const uint8_t n6 = detail::f32_to_e2m1_rne(
            detail::scale_div_nvfp4(v[6], s_blk, global_scale, total_scale));
        const uint8_t n7 = detail::f32_to_e2m1_rne(
            detail::scale_div_nvfp4(v[7], s_blk, global_scale, total_scale));

        const uint32_t b0 = static_cast<uint32_t>(n0 | (n1 << 4U));
        const uint32_t b1 = static_cast<uint32_t>(n2 | (n3 << 4U));
        const uint32_t b2 = static_cast<uint32_t>(n4 | (n5 << 4U));
        const uint32_t b3 = static_cast<uint32_t>(n6 | (n7 << 4U));
        packed_word = b0 | (b1 << 8U) | (b2 << 16U) | (b3 << 24U);
    }

    reinterpret_cast<uint32_t*>(codes_dst)[lane] = packed_word;
    if ((lane & 1) == 0) {
        scales_dst[lane >> 1] = scale_u8;
    }
}

__device__ __forceinline__ void quantize_store_int8_256(const float v[8], int8_t* codes_dst,
                                                        __half* scales_dst, int lane) noexcept {
    float amax = 0.0F;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        amax = fmaxf(amax, fabsf(v[i]));
    }
    // 4 consecutive lanes hold 32 elements of group g = lane >> 2 (FP16 scale per 32 elements).
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 2));

    const __half scale_h =
        (amax > 0.0F)
            ? __float2half_rn(fminf(__fdiv_rn(amax, detail::kInt8Max), detail::kFp16MaxFinite))
            : __float2half(0.0F);
    const float scale_f = __half2float(scale_h);

    if ((lane & 3) == 0) {
        scales_dst[lane >> 2] = scale_h;
    }

    uint32_t w0 = 0U;
    uint32_t w1 = 0U;
    if (scale_f > 0.0F) {
        int8_t q[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float scaled =
                fminf(fmaxf(__fdiv_rn(v[i], scale_f), -detail::kInt8Max), detail::kInt8Max);
            q[i] = static_cast<int8_t>(__float2int_rn(scaled));
        }
        w0 = static_cast<uint32_t>(static_cast<uint8_t>(q[0])) |
             (static_cast<uint32_t>(static_cast<uint8_t>(q[1])) << 8U) |
             (static_cast<uint32_t>(static_cast<uint8_t>(q[2])) << 16U) |
             (static_cast<uint32_t>(static_cast<uint8_t>(q[3])) << 24U);
        w1 = static_cast<uint32_t>(static_cast<uint8_t>(q[4])) |
             (static_cast<uint32_t>(static_cast<uint8_t>(q[5])) << 8U) |
             (static_cast<uint32_t>(static_cast<uint8_t>(q[6])) << 16U) |
             (static_cast<uint32_t>(static_cast<uint8_t>(q[7])) << 24U);
    }
    reinterpret_cast<uint2*>(codes_dst)[lane] = make_uint2(w0, w1);
}

// Prepares Q (de-interleave [Q_h | gate_h], (1+w) q_norm, M-RoPE, optional warp-shuffle FWHT256)
// + optional gate_out copy.
template <bool kApplyFwht, bool kRotary64>
__global__ void __launch_bounds__(kKvThreads)
    qsa_kv_prep_q_kernel(const __nv_bfloat16* q_proj, int64_t q_proj_row_stride,
                         const __nv_bfloat16* q_norm_w, const float* cos, const float* sin,
                         __nv_bfloat16* q_out, __nv_bfloat16* gate_out, uint32_t total_rows,
                         uint32_t num_q_heads, uint32_t rotary_dim, float rms_norm_eps) {
    warp::kernels::pdl_wait();

    extern __shared__ float s_buf[]; // [kKvWarps * 256] when !kRotary64, else 0 B

    const uint32_t warp = threadIdx.x >> 5U;
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const size_t flat = (static_cast<size_t>(blockIdx.x) * kKvWarps) + warp;
    const size_t total_heads = static_cast<size_t>(total_rows) * num_q_heads;
    if (flat >= total_heads) {
        warp::kernels::pdl_launch_dependents();
        return;
    }

    const size_t row = flat / num_q_heads;
    const size_t h = flat - (row * num_q_heads);
    const int d_off = lane * 8;
    const uint32_t half_rot = rotary_dim / 2U;

    const __nv_bfloat16* const qh_src =
        q_proj + (row * static_cast<size_t>(q_proj_row_stride)) + (h * 2U * kHeadDim256) + d_off;

    float v[8];
    detail::load_bf16x8_f32(qh_src, v);

    float* const warp_smem = s_buf + (static_cast<size_t>(warp) * kHeadDim256);
    apply_rmsnorm_and_mrope_256<kRotary64>(v, q_norm_w, cos + (row * half_rot),
                                           sin + (row * half_rot), rotary_dim, rms_norm_eps,
                                           warp_smem, lane);

    if constexpr (kApplyFwht) {
        detail::fwht256_warp_shuffle(v, lane);
    }

    float g_v[8];
    if (gate_out != nullptr) {
        detail::load_bf16x8_f32(qh_src + kHeadDim256, g_v);
    }

    warp::kernels::pdl_launch_dependents();
    const size_t out_off = (flat * kHeadDim256) + d_off;
    detail::store_f32x8_bf16(q_out + out_off, v);
    if (gate_out != nullptr) {
        detail::store_f32x8_bf16(gate_out + out_off, g_v);
    }
}

template <bool kRotary64>
__global__ void __launch_bounds__(kKvThreads)
    qsa_kv_append_int8_kernel(const __nv_bfloat16* k_src, int64_t k_row_stride,
                              const __nv_bfloat16* v_src, int64_t v_row_stride,
                              const __nv_bfloat16* k_norm_w, const float* cos, const float* sin,
                              const int32_t* d_row_to_seq, const int32_t* d_positions,
                              uint32_t total_rows, uint32_t num_kv_heads, uint32_t rotary_dim,
                              float rms_norm_eps, QsaKvTableDeviceView kv_table,
                              QsaKvBlockGeometry geom) {
    warp::kernels::pdl_wait();

    extern __shared__ float s_buf[]; // [kKvWarps * 256] when !kRotary64, else 0 B

    const uint32_t warp = threadIdx.x >> 5U;
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const size_t flat = (static_cast<size_t>(blockIdx.x) * kKvWarps) + warp;
    const size_t total_items = static_cast<size_t>(total_rows) * num_kv_heads * 2U;
    if (flat >= total_items) {
        warp::kernels::pdl_launch_dependents();
        return;
    }

    const size_t plane = flat & 1U; // 0 = K, 1 = V
    const size_t rh = flat >> 1U;
    const size_t row = rh / num_kv_heads;
    const uint32_t kv_h = static_cast<uint32_t>(rh - (row * num_kv_heads));
    const int d_off = lane * 8;
    const uint32_t half_rot = rotary_dim / 2U;

    const int seq_idx = (d_row_to_seq != nullptr) ? d_row_to_seq[row] : 0;
    const uint32_t pos = static_cast<uint32_t>(d_positions[row]);
    const uint32_t logical_blk = pos / geom.tokens_per_kv_block;
    const uint32_t tok_in_blk = pos - (logical_blk * geom.tokens_per_kv_block);
    uint8_t* const blk =
        detail::kv_sub_block_ptr(kv_table, geom.sub_block_bytes, seq_idx, logical_blk);

    float v[8];
    if (plane == 0U) {
        const __nv_bfloat16* const src = k_src + (row * static_cast<size_t>(k_row_stride)) +
                                         (static_cast<size_t>(kv_h) * kHeadDim256) + d_off;
        detail::load_bf16x8_f32(src, v);
        float* const warp_smem = s_buf + (static_cast<size_t>(warp) * kHeadDim256);
        apply_rmsnorm_and_mrope_256<kRotary64>(v, k_norm_w, cos + (row * half_rot),
                                               sin + (row * half_rot), rotary_dim, rms_norm_eps,
                                               warp_smem, lane);
    } else {
        // No v_norm, no M-RoPE on V.
        const __nv_bfloat16* const src = v_src + (row * static_cast<size_t>(v_row_stride)) +
                                         (static_cast<size_t>(kv_h) * kHeadDim256) + d_off;
        detail::load_bf16x8_f32(src, v);
    }

    warp::kernels::pdl_launch_dependents();
    const uint32_t code_plane_off = (plane == 0U) ? geom.k_codes_offset : geom.v_codes_offset;
    const uint32_t scale_plane_off = (plane == 0U) ? geom.k_scales_offset : geom.v_scales_offset;
    auto* const codes_dst = reinterpret_cast<int8_t*>(
        blk + code_plane_off + (tok_in_blk * geom.k_code_bytes_per_token) + (kv_h * kHeadDim256));
    constexpr uint32_t kScalesPerHead = kHeadDim256 / 32U;
    auto* const scales_dst =
        reinterpret_cast<__half*>(blk + scale_plane_off +
                                  (tok_in_blk * geom.k_scale_bytes_per_token)) +
        (kv_h * kScalesPerHead);

    quantize_store_int8_256(v, codes_dst, scales_dst, lane);
}

template <bool kRotary64>
__global__ void __launch_bounds__(kKvThreads)
    qsa_kv_append_nvfp4_kernel(const __nv_bfloat16* k_src, int64_t k_row_stride,
                               const __nv_bfloat16* v_src, int64_t v_row_stride,
                               const __nv_bfloat16* k_norm_w, const float* cos, const float* sin,
                               const int32_t* d_row_to_seq, const int32_t* d_positions,
                               uint32_t total_rows, uint32_t num_kv_heads, uint32_t rotary_dim,
                               float rms_norm_eps, QsaKvTableDeviceView kv_table,
                               QsaKvBlockGeometry geom) {
    warp::kernels::pdl_wait();

    extern __shared__ float s_buf[]; // [kKvWarps * 256] when !kRotary64, else 0 B

    const uint32_t warp = threadIdx.x >> 5U;
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const size_t flat = (static_cast<size_t>(blockIdx.x) * kKvWarps) + warp;
    const size_t total_items = static_cast<size_t>(total_rows) * num_kv_heads * 2U;
    if (flat >= total_items) {
        warp::kernels::pdl_launch_dependents();
        return;
    }

    const size_t plane = flat & 1U; // 0 = K, 1 = V
    const size_t rh = flat >> 1U;
    const size_t row = rh / num_kv_heads;
    const uint32_t kv_h = static_cast<uint32_t>(rh - (row * num_kv_heads));
    const int d_off = lane * 8;
    const uint32_t half_rot = rotary_dim / 2U;

    const int seq_idx = (d_row_to_seq != nullptr) ? d_row_to_seq[row] : 0;
    const uint32_t pos = static_cast<uint32_t>(d_positions[row]);
    const uint32_t logical_blk = pos / geom.tokens_per_kv_block;
    const uint32_t tok_in_blk = pos - (logical_blk * geom.tokens_per_kv_block);
    uint8_t* const blk =
        detail::kv_sub_block_ptr(kv_table, geom.sub_block_bytes, seq_idx, logical_blk);
    float* const warp_smem = s_buf + (static_cast<size_t>(warp) * kHeadDim256);

    float v[8];
    if (plane == 0U) {
        const __nv_bfloat16* const src = k_src + (row * static_cast<size_t>(k_row_stride)) +
                                         (static_cast<size_t>(kv_h) * kHeadDim256) + d_off;
        detail::load_bf16x8_f32(src, v);
        apply_rmsnorm_and_mrope_256<kRotary64>(v, k_norm_w, cos + (row * half_rot),
                                               sin + (row * half_rot), rotary_dim, rms_norm_eps,
                                               warp_smem, lane);
    } else {
        const __nv_bfloat16* const src = v_src + (row * static_cast<size_t>(v_row_stride)) +
                                         (static_cast<size_t>(kv_h) * kHeadDim256) + d_off;
        detail::load_bf16x8_f32(src, v);
    }

    detail::fwht256_warp_shuffle(v, lane);

    warp::kernels::pdl_launch_dependents();
    const uint32_t code_plane_off = (plane == 0U) ? geom.k_codes_offset : geom.v_codes_offset;
    const uint32_t scale_plane_off = (plane == 0U) ? geom.k_scales_offset : geom.v_scales_offset;
    const uint32_t global_plane_off =
        (plane == 0U) ? geom.k_global_scales_offset : geom.v_global_scales_offset;

    uint8_t* const codes_dst =
        blk + code_plane_off + (tok_in_blk * geom.k_code_bytes_per_token) + (kv_h * 128U);
    uint8_t* const scales_dst =
        blk + scale_plane_off + (tok_in_blk * geom.k_scale_bytes_per_token) + (kv_h * 16U);
    auto* const global_scale_dst =
        reinterpret_cast<float*>(blk + global_plane_off +
                                 (tok_in_blk * geom.k_global_scale_bytes_per_token)) +
        kv_h;

    quantize_store_nvfp4_256(v, codes_dst, scales_dst, global_scale_dst, lane);
}

template <bool kApplyFwht>
[[nodiscard]] warp_status_t launch_prep_q(const QsaKvAppendParams& params,
                                          int64_t eff_q_proj_stride, cudaStream_t stream) noexcept {
    const uint32_t rows = static_cast<uint32_t>(params.total_rows);
    const size_t total_heads = static_cast<size_t>(rows) * params.cfg.num_q_heads;
    const size_t blocks = (total_heads + kKvWarps - 1U) / kKvWarps;
    const bool rot64 = (params.cfg.rotary_dim == 64U);
    const size_t smem_bytes =
        rot64 ? 0U : (static_cast<size_t>(kKvWarps) * kHeadDim256 * sizeof(float));

    if (rot64) {
        return warp::kernels::launch_pdl(
            qsa_kv_prep_q_kernel<kApplyFwht, true>, dim3(static_cast<uint32_t>(blocks)),
            dim3(kKvThreads), smem_bytes, stream, params.q_proj, eff_q_proj_stride, params.q_norm_w,
            params.cos, params.sin, params.q_out, params.gate_out, rows, params.cfg.num_q_heads,
            params.cfg.rotary_dim, params.cfg.rms_norm_eps);
    }
    return warp::kernels::launch_pdl(
        qsa_kv_prep_q_kernel<kApplyFwht, false>, dim3(static_cast<uint32_t>(blocks)),
        dim3(kKvThreads), smem_bytes, stream, params.q_proj, eff_q_proj_stride, params.q_norm_w,
        params.cos, params.sin, params.q_out, params.gate_out, rows, params.cfg.num_q_heads,
        params.cfg.rotary_dim, params.cfg.rms_norm_eps);
}

} // namespace

warp_status_t qsa_kv_append(const QsaKvAppendParams& params, cudaStream_t stream) noexcept {
    QsaKvBlockGeometry geom{};
    if (compute_qsa_kv_block_geometry(params.cfg, geom) != WARP_OK) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.cfg.head_dim != static_cast<uint32_t>(kHeadDim256)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.k_src == nullptr || params.v_src == nullptr || params.k_norm_w == nullptr ||
        params.cos == nullptr || params.sin == nullptr || params.d_positions == nullptr ||
        params.total_rows <= 0 || !detail::is_valid_kv_table(params.kv_table)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.q_proj != nullptr && (params.q_out == nullptr || params.q_norm_w == nullptr)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.q_proj == nullptr && (params.q_out != nullptr || params.gate_out != nullptr)) {
        return WARP_ERR_INVALID_ARG;
    }

    const int64_t min_q_stride =
        2LL * static_cast<int64_t>(params.cfg.num_q_heads) * static_cast<int64_t>(kHeadDim256);
    const int64_t min_kv_stride =
        static_cast<int64_t>(params.cfg.num_kv_heads) * static_cast<int64_t>(kHeadDim256);
    if (params.q_proj_row_stride < 0LL ||
        (params.q_proj_row_stride > 0LL && params.q_proj_row_stride < min_q_stride) ||
        params.k_row_stride < 0LL ||
        (params.k_row_stride > 0LL && params.k_row_stride < min_kv_stride) ||
        params.v_row_stride < 0LL ||
        (params.v_row_stride > 0LL && params.v_row_stride < min_kv_stride)) {
        return WARP_ERR_INVALID_ARG;
    }

    const int64_t eff_q_stride =
        (params.q_proj_row_stride == 0LL) ? min_q_stride : params.q_proj_row_stride;
    const int64_t eff_k_stride = (params.k_row_stride == 0LL) ? min_kv_stride : params.k_row_stride;
    const int64_t eff_v_stride = (params.v_row_stride == 0LL) ? min_kv_stride : params.v_row_stride;

    const uint32_t rows = static_cast<uint32_t>(params.total_rows);
    const bool rot64 = (params.cfg.rotary_dim == 64U);

    // Fused Q prep (optional)
    if (params.q_proj != nullptr) {
        const warp_status_t st = (params.cfg.kv_codec == QsaKvCodec::Int8)
                                     ? launch_prep_q<false>(params, eff_q_stride, stream)
                                     : launch_prep_q<true>(params, eff_q_stride, stream);
        if (st != WARP_OK) {
            return st;
        }
    }

    const size_t total_kv_items = static_cast<size_t>(rows) * params.cfg.num_kv_heads * 2U;
    const size_t kv_blocks = (total_kv_items + kKvWarps - 1U) / kKvWarps;
    const size_t smem = rot64 ? 0U : (static_cast<size_t>(kKvWarps) * kHeadDim256 * sizeof(float));

    if (params.cfg.kv_codec == QsaKvCodec::Int8) {
        if (rot64) {
            return warp::kernels::launch_pdl(
                qsa_kv_append_int8_kernel<true>, dim3(static_cast<uint32_t>(kv_blocks)),
                dim3(kKvThreads), smem, stream, params.k_src, eff_k_stride, params.v_src,
                eff_v_stride, params.k_norm_w, params.cos, params.sin, params.d_row_to_seq,
                params.d_positions, rows, params.cfg.num_kv_heads, params.cfg.rotary_dim,
                params.cfg.rms_norm_eps, params.kv_table, geom);
        }
        return warp::kernels::launch_pdl(
            qsa_kv_append_int8_kernel<false>, dim3(static_cast<uint32_t>(kv_blocks)),
            dim3(kKvThreads), smem, stream, params.k_src, eff_k_stride, params.v_src, eff_v_stride,
            params.k_norm_w, params.cos, params.sin, params.d_row_to_seq, params.d_positions, rows,
            params.cfg.num_kv_heads, params.cfg.rotary_dim, params.cfg.rms_norm_eps,
            params.kv_table, geom);
    }

    // Fused NVFP4 + warp-shuffle FWHT256
    if (rot64) {
        return warp::kernels::launch_pdl(
            qsa_kv_append_nvfp4_kernel<true>, dim3(static_cast<uint32_t>(kv_blocks)),
            dim3(kKvThreads), smem, stream, params.k_src, eff_k_stride, params.v_src, eff_v_stride,
            params.k_norm_w, params.cos, params.sin, params.d_row_to_seq, params.d_positions, rows,
            params.cfg.num_kv_heads, params.cfg.rotary_dim, params.cfg.rms_norm_eps,
            params.kv_table, geom);
    }
    return warp::kernels::launch_pdl(
        qsa_kv_append_nvfp4_kernel<false>, dim3(static_cast<uint32_t>(kv_blocks)), dim3(kKvThreads),
        smem, stream, params.k_src, eff_k_stride, params.v_src, eff_v_stride, params.k_norm_w,
        params.cos, params.sin, params.d_row_to_seq, params.d_positions, rows,
        params.cfg.num_kv_heads, params.cfg.rotary_dim, params.cfg.rms_norm_eps, params.kv_table,
        geom);
}

} // namespace warp::qsa
