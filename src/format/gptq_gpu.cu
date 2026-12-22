#include "warp/result.hpp"
#include "warp/warp_format.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <string>
#include <vector>

namespace warp::convert_gpu {

namespace {

inline constexpr int kBlockThreads = 256;
inline constexpr int kWarpSize = 32;
inline constexpr int kWarpsPerBlock = kBlockThreads / kWarpSize;
inline constexpr int kCholBlock = 32;
inline constexpr int kGptqBlock = 128;
inline constexpr uint32_t kFp8MseCandidates = 21U;
inline constexpr float kFp8MseAlphaMin = 0.80F;
inline constexpr float kFp8MseAlphaStep = 0.01F;
inline constexpr double kCholMinPivot = 1e-12;
inline constexpr float kMinPositiveScale = std::numeric_limits<float>::min();
inline constexpr std::array<double, 4> kDampSchedule = {0.01, 0.05, 0.1, 0.25};

[[nodiscard]] __host__ __device__ __forceinline__ float
fp8_mse_candidate_scale(float amax, uint32_t cand) noexcept {
    const float alpha = kFp8MseAlphaMin + (static_cast<float>(cand) * kFp8MseAlphaStep);
    const float raw = (cand + 1U == kFp8MseCandidates) ? (amax / kWarpFp8MaxVal)
                                                       : ((amax * alpha) / kWarpFp8MaxVal);
    return (raw > kMinPositiveScale) ? raw : kMinPositiveScale;
}

enum class SrcDtypeTag : uint32_t {
    BF16 = 0U,
    F16 = 1U,
    F32 = 2U,
};

[[nodiscard]] inline Result<bool> check_cuda(cudaError_t err, const char* context) {
    if (err != cudaSuccess) {
        return Result<bool>::failure(std::format("{}: {}", context, cudaGetErrorString(err)));
    }
    return Result<bool>::success(true);
}

[[nodiscard]] __device__ __forceinline__ float warp_max_f32(float v) noexcept {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFU, v, offset));
    }
    return v;
}

[[nodiscard]] __device__ __forceinline__ float block_max_f32(float v) noexcept {
    __shared__ float warp_maxes[kWarpsPerBlock];
    v = warp_max_f32(v);
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int warp = static_cast<int>(threadIdx.x >> 5U);
    if (lane == 0) {
        warp_maxes[warp] = v;
    }
    __syncthreads();
    if (threadIdx.x == 0U) {
        float total = 0.0F;
#pragma unroll
        for (int i = 0; i < kWarpsPerBlock; ++i) {
            total = fmaxf(total, warp_maxes[i]);
        }
        warp_maxes[0] = total;
    }
    __syncthreads();
    return warp_maxes[0];
}

[[nodiscard]] __device__ __forceinline__ double warp_sum_f64(double v) noexcept {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFU, v, offset);
    }
    return v;
}

[[nodiscard]] __device__ __forceinline__ double block_sum_f64(double v) noexcept {
    __shared__ double warp_sums[kWarpsPerBlock];
    v = warp_sum_f64(v);
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int warp = static_cast<int>(threadIdx.x >> 5U);
    if (lane == 0) {
        warp_sums[warp] = v;
    }
    __syncthreads();
    if (threadIdx.x == 0U) {
        double total = 0.0;
#pragma unroll
        for (int i = 0; i < kWarpsPerBlock; ++i) {
            total += warp_sums[i];
        }
        warp_sums[0] = total;
    }
    __syncthreads();
    return warp_sums[0];
}

[[nodiscard]] __device__ __forceinline__ uint32_t half_warp_mask() noexcept {
    return ((threadIdx.x & 16U) == 0U) ? 0x0000FFFFU : 0xFFFF0000U;
}

[[nodiscard]] __device__ __forceinline__ float half_warp_max_f32(float v) noexcept {
    const uint32_t mask = half_warp_mask();
    v = fmaxf(v, __shfl_xor_sync(mask, v, 8));
    v = fmaxf(v, __shfl_xor_sync(mask, v, 4));
    v = fmaxf(v, __shfl_xor_sync(mask, v, 2));
    v = fmaxf(v, __shfl_xor_sync(mask, v, 1));
    return v;
}

[[nodiscard]] __device__ __forceinline__ float half_warp_sum_f32(float v) noexcept {
    const uint32_t mask = half_warp_mask();
    v += __shfl_xor_sync(mask, v, 8);
    v += __shfl_xor_sync(mask, v, 4);
    v += __shfl_xor_sync(mask, v, 2);
    v += __shfl_xor_sync(mask, v, 1);
    return v;
}

[[nodiscard]] __device__ __forceinline__ uint16_t f32x2_to_e4m3x2_dev(float v0, float v1) noexcept {
    uint16_t packed = 0U;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(packed) : "f"(v1), "f"(v0));
    return packed;
}

[[nodiscard]] __device__ __forceinline__ uint8_t f32_to_e4m3_dev(float v) noexcept {
    return static_cast<uint8_t>(f32x2_to_e4m3x2_dev(v, 0.0F) & 0xFFU);
}

[[nodiscard]] __device__ __forceinline__ float e4m3_to_f32_dev(uint8_t code) noexcept {
    const auto in16 = static_cast<uint16_t>(code);
    float out = 0.0F;
    asm("{ .reg .b32 h2;\n"
        "  .reg .b16 h0, h1;\n"
        "  cvt.rn.f16x2.e4m3x2 h2, %1;\n"
        "  mov.b32 {h0, h1}, h2;\n"
        "  cvt.f32.f16 %0, h0; }\n"
        : "=f"(out)
        : "h"(in16));
    return out;
}

[[nodiscard]] __device__ __forceinline__ float safe_div_prod_dev(float num, float a,
                                                                 float b) noexcept {
    const float prod = a * b;
    if (prod > 0.0F && isfinite(prod)) {
        return __fdiv_rn(num, prod);
    }
    return __fdiv_rn(__fdiv_rn(num, a), b);
}

// Saturates a positive block's raw scale (including FP32 underflow to +0.0F and overflow to +Inf)
// to [2^-9, 448.0] -> UE4M3 in [0x01, 0x7E]. Callers must guard with group_amax > 0.0F.
[[nodiscard]] __device__ __forceinline__ uint8_t
f32_to_ue4m3_positive_sat_dev(float value) noexcept {
    const float clamped = fminf(fmaxf(value, kWarpNvfp4ScaleMinFloat), kWarpNvfp4ScaleMaxFloat);
    uint8_t code = f32_to_e4m3_dev(clamped);
    if (code == kWarpNvfp4ScaleZero) {
        code = kWarpNvfp4ScaleMinNonZero;
    } else if (code > kWarpNvfp4ScaleMax) {
        code = kWarpNvfp4ScaleMax;
    }
    return code;
}

// Baseline sm_120 branchless IEEE-754 RNE satfinite FP32 -> E2M1 nibble encoder.
[[nodiscard]] __device__ __forceinline__ uint8_t f32_to_e2m1_rn_dev(float x) noexcept {
    const uint32_t bits = __float_as_uint(x);
    const uint32_t sign = (bits >> 28U) & 0x8U;
    const float a = fabsf(x);
    uint32_t mag = 0U;
    mag += static_cast<uint32_t>(a > 0.25F);
    mag += static_cast<uint32_t>(a >= 0.75F);
    mag += static_cast<uint32_t>(a > 1.25F);
    mag += static_cast<uint32_t>(a >= 1.75F);
    mag += static_cast<uint32_t>(a > 2.5F);
    mag += static_cast<uint32_t>(a >= 3.5F);
    mag += static_cast<uint32_t>(a > 5.0F);
    return static_cast<uint8_t>(sign | mag);
}

[[nodiscard]] __device__ __forceinline__ float e2m1_to_f32_dev(uint8_t nib) noexcept {
    const uint32_t mag = static_cast<uint32_t>(nib) & 0x7U;
    float v = 0.0F;
    if (mag <= 4U) {
        v = static_cast<float>(mag) * 0.5F;
    } else if (mag == 5U) {
        v = 3.0F;
    } else if (mag == 6U) {
        v = 4.0F;
    } else {
        v = 6.0F;
    }
    return ((nib & 0x8U) != 0U) ? -v : v;
}

[[nodiscard]] __device__ __forceinline__ size_t nvfp4_scale_offset_dev(uint64_t row, uint64_t kg,
                                                                       uint64_t k_tiles) noexcept {
    const uint64_t tile_idx = ((row >> 7U) * k_tiles) + (kg >> 2U);
    const uint64_t in_tile_row = row & 127ULL;
    const uint64_t in_tile_off =
        ((in_tile_row & 31ULL) << 4U) + ((in_tile_row >> 5U) << 2U) + (kg & 3ULL);
    return static_cast<size_t>((tile_idx << 9U) + in_tile_off);
}

[[nodiscard]] __device__ __forceinline__ float decode_src_dev(const void* src, SrcDtypeTag tag,
                                                              uint64_t idx) noexcept {
    if (tag == SrcDtypeTag::BF16) {
        const uint16_t raw = static_cast<const uint16_t*>(src)[idx];
        return __uint_as_float(static_cast<uint32_t>(raw) << 16U);
    }
    if (tag == SrcDtypeTag::F16) {
        const __half raw = static_cast<const __half*>(src)[idx];
        return __half2float(raw);
    }
    return static_cast<const float*>(src)[idx];
}

[[nodiscard]] __device__ __forceinline__ float
eval_nvfp4_block_loss_dev(float w, float act_w, uint8_t scale_byte, float global_scale) noexcept {
    const float s_blk = e4m3_to_f32_dev(scale_byte);
    const uint8_t nib = f32_to_e2m1_rn_dev(safe_div_prod_dev(w, s_blk, global_scale));
    const float w_hat = e2m1_to_f32_dev(nib) * s_blk * global_scale;
    const float diff = act_w * (w - w_hat);
    return half_warp_sum_f32(diff * diff);
}

[[nodiscard]] SrcDtypeTag to_src_dtype_tag(DType dtype) noexcept {
    if (dtype == DType::F16) {
        return SrcDtypeTag::F16;
    }
    if (dtype == DType::F32) {
        return SrcDtypeTag::F32;
    }
    return SrcDtypeTag::BF16;
}

} // namespace

// ---- Offline GPU kernels (each exempted via no-acqbulk in tools/pdl_order.allow) ----

__global__ void __launch_bounds__(kBlockThreads)
    convert_to_f32_and_amax_kernel(const void* src, SrcDtypeTag tag, float* dst_f32, uint64_t total,
                                   uint32_t* amax_bits_out, uint32_t* nonfinite_out) {
    float local_max = 0.0F;
    uint32_t local_nonfinite = 0U;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(kBlockThreads);
    for (uint64_t idx = (static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(kBlockThreads)) +
                        static_cast<uint64_t>(threadIdx.x);
         idx < total; idx += stride) {
        const float v = decode_src_dev(src, tag, idx);
        if (dst_f32 != nullptr) {
            dst_f32[idx] = v;
        }
        if (isfinite(v)) {
            local_max = fmaxf(local_max, fabsf(v));
        } else {
            local_nonfinite = 1U;
        }
    }

    const float cta_max = block_max_f32(local_max);
    if (threadIdx.x == 0U && cta_max > 0.0F) {
        atomicMax(amax_bits_out, __float_as_uint(cta_max));
    }
    if (__syncthreads_or(local_nonfinite != 0U) != 0 && threadIdx.x == 0U) {
        atomicOr(nonfinite_out, 1U);
    }
}

__global__ void __launch_bounds__(kBlockThreads)
    quantize_fp8_codes_kernel(const float* w_f32, uint8_t* codes_out, uint64_t total,
                              float global_scale) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(kBlockThreads);
    for (uint64_t idx = (static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(kBlockThreads)) +
                        static_cast<uint64_t>(threadIdx.x);
         idx < total; idx += stride) {
        codes_out[idx] = f32_to_e4m3_dev(__fdiv_rn(w_f32[idx], global_scale));
    }
}

__global__ void __launch_bounds__(kBlockThreads)
    fp8_mse_grid_kernel(const float* w_f32, const float* act_absmean, uint64_t total, uint64_t cols,
                        float amax, double* partial_err_out) {
    const uint32_t cand = blockIdx.y;
    const float scale = fp8_mse_candidate_scale(amax, cand);

    double local_err = 0.0;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(kBlockThreads);
    for (uint64_t idx = (static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(kBlockThreads)) +
                        static_cast<uint64_t>(threadIdx.x);
         idx < total; idx += stride) {
        const float w = w_f32[idx];
        const uint8_t q_byte = f32_to_e4m3_dev(__fdiv_rn(w, scale));
        const float w_hat = e4m3_to_f32_dev(q_byte) * scale;
        const double act_w =
            (act_absmean != nullptr) ? static_cast<double>(act_absmean[idx % cols]) : 1.0;
        const double diff = act_w * (static_cast<double>(w) - static_cast<double>(w_hat));
        local_err += diff * diff;
    }

    const double cta_sum = block_sum_f64(local_err);
    if (threadIdx.x == 0U) {
        partial_err_out[(static_cast<size_t>(cand) * static_cast<size_t>(gridDim.x)) +
                        static_cast<size_t>(blockIdx.x)] = cta_sum;
    }
}

// Mode 0: RTN, Mode 1: FourOverSix, Mode 2: AwqLite46. Half-warp (16 lanes) per 16-element group.
template <int kMode>
__global__ void __launch_bounds__(kBlockThreads)
    quantize_nvfp4_blockwise_kernel(const float* w_f32, const float* act_absmean,
                                    uint8_t* codes_out, uint8_t* scales_out, uint64_t rows,
                                    uint64_t cols, uint64_t k_groups, uint64_t k_tiles,
                                    float global_scale) {
    constexpr uint64_t kGroupsPerCta = kBlockThreads / 16U;
    const uint64_t total_groups = rows * k_groups;
    const uint64_t g = (static_cast<uint64_t>(blockIdx.x) * kGroupsPerCta) + (threadIdx.x >> 4U);
    if (g >= total_groups) {
        return;
    }

    const uint32_t lane16 = threadIdx.x & 15U;
    const uint64_t row = g / k_groups;
    const uint64_t kg = g - (row * k_groups);
    const uint64_t col = (kg * kWarpNvfp4GroupSize) + lane16;
    const float w = w_f32[(row * cols) + col];

    const float group_amax = half_warp_max_f32(fabsf(w));

    uint8_t best_scale = kWarpNvfp4ScaleZero;
    uint8_t nib = 0U;
    if (group_amax > 0.0F) {
        const uint8_t s6 = f32_to_ue4m3_positive_sat_dev(
            safe_div_prod_dev(group_amax, kWarpNvfp4MaxVal, global_scale));
        best_scale = s6;

        if constexpr (kMode == 1) {
            const uint8_t s4 =
                f32_to_ue4m3_positive_sat_dev(safe_div_prod_dev(group_amax, 4.0F, global_scale));
            if (s4 != s6) {
                const float err6 = eval_nvfp4_block_loss_dev(w, 1.0F, s6, global_scale);
                const float err4 = eval_nvfp4_block_loss_dev(w, 1.0F, s4, global_scale);
                if (err4 < err6) {
                    best_scale = s4;
                }
            }
        } else if constexpr (kMode == 2) {
            float act_w = (act_absmean != nullptr) ? act_absmean[col] : 1.0F;
            const float act_norm_sq = half_warp_sum_f32(act_w * act_w);
            if (!(act_norm_sq > 0.0F)) {
                act_w = 1.0F;
            }
            const uint8_t s4 =
                f32_to_ue4m3_positive_sat_dev(safe_div_prod_dev(group_amax, 4.0F, global_scale));
            float best_loss = eval_nvfp4_block_loss_dev(w, act_w, s6, global_scale);

            const int c_lo =
                max(static_cast<int>(kWarpNvfp4ScaleMinNonZero), static_cast<int>(s6) - 6);
            const int c_hi = min(static_cast<int>(kWarpNvfp4ScaleMax), static_cast<int>(s4) + 2);
            for (int c = c_lo; c <= c_hi; ++c) {
                const auto cand = static_cast<uint8_t>(c);
                if (cand == s6) {
                    continue;
                }
                const float loss = eval_nvfp4_block_loss_dev(w, act_w, cand, global_scale);
                if (loss < best_loss) {
                    best_loss = loss;
                    best_scale = cand;
                }
            }
        }

        const float s_blk = e4m3_to_f32_dev(best_scale);
        nib = f32_to_e2m1_rn_dev(safe_div_prod_dev(w, s_blk, global_scale));
    }

    const uint32_t odd_nib = __shfl_down_sync(half_warp_mask(), static_cast<uint32_t>(nib), 1);
    if ((lane16 & 1U) == 0U) {
        const uint64_t half_k = cols >> 1U;
        codes_out[(row * half_k) + (kg * 8ULL) + (lane16 >> 1U)] =
            static_cast<uint8_t>(nib | static_cast<uint8_t>(odd_nib << 4U));
    }
    if (lane16 == 0U) {
        scales_out[nvfp4_scale_offset_dev(row, kg, k_tiles)] = best_scale;
    }
}

__global__ void __launch_bounds__(kBlockThreads)
    prepare_reversed_h_f64_kernel(const float* h_f32, const int32_t* perm, double* mat_f64,
                                  uint64_t k_dim, double diag_add, uint32_t* nonfinite_out) {
    const uint64_t row = (static_cast<uint64_t>(blockIdx.y) * 16ULL) + threadIdx.y;
    const uint64_t col = (static_cast<uint64_t>(blockIdx.x) * 16ULL) + threadIdx.x;
    if (row >= k_dim || col >= k_dim) {
        return;
    }
    const uint64_t rev_r = (k_dim - 1ULL) - row;
    const uint64_t rev_c = (k_dim - 1ULL) - col;
    const uint64_t src_r = (perm != nullptr) ? static_cast<uint64_t>(perm[rev_r]) : rev_r;
    const uint64_t src_c = (perm != nullptr) ? static_cast<uint64_t>(perm[rev_c]) : rev_c;

    const float v_rc = h_f32[(src_r * k_dim) + src_c];
    const float v_cr = h_f32[(src_c * k_dim) + src_r];
    if (!isfinite(v_rc) || !isfinite(v_cr)) {
        if (nonfinite_out != nullptr) {
            atomicOr(nonfinite_out, 1U);
        }
        mat_f64[(row * k_dim) + col] = 0.0;
        return;
    }
    double val = 0.5 * (static_cast<double>(v_rc) + static_cast<double>(v_cr));
    if (row == col) {
        val += diag_add;
    }
    mat_f64[(row * k_dim) + col] = val;
}

__global__ void __launch_bounds__(kWarpSize)
    chol_panel_f64_kernel(double* mat, uint64_t k_dim, uint64_t b, int bs, uint32_t* not_pd) {
    if (*not_pd != 0U) {
        return;
    }
    __shared__ double tile[kCholBlock][kCholBlock + 1];
    const int tid = static_cast<int>(threadIdx.x);

    if (tid < bs) {
        for (int c = 0; c < bs; ++c) {
            tile[tid][c] =
                mat[((b + static_cast<uint64_t>(tid)) * k_dim) + (b + static_cast<uint64_t>(c))];
        }
    }
    __syncthreads();

    for (int k = 0; k < bs; ++k) {
        if (tid == 0) {
            const double diag = tile[k][k];
            if (!isfinite(diag) || diag <= kCholMinPivot) {
                atomicOr(not_pd, 1U);
                tile[k][k] = 1.0;
            } else {
                tile[k][k] = sqrt(diag);
            }
        }
        __syncthreads();

        const double diag_l = tile[k][k];
        if (tid > k && tid < bs) {
            tile[tid][k] /= diag_l;
        }
        __syncthreads();

        if (tid > k && tid < bs) {
            const double l_ik = tile[tid][k];
            for (int c = k + 1; c <= tid; ++c) {
                tile[tid][c] = fma(-l_ik, tile[c][k], tile[tid][c]);
            }
        }
        __syncthreads();
    }

    if (tid < bs) {
        for (int c = 0; c <= tid; ++c) {
            mat[((b + static_cast<uint64_t>(tid)) * k_dim) + (b + static_cast<uint64_t>(c))] =
                tile[tid][c];
        }
    }
}

__global__ void __launch_bounds__(kWarpSize)
    chol_trsm_f64_kernel(double* mat, uint64_t k_dim, uint64_t b, int bs, const uint32_t* not_pd) {
    if (*not_pd != 0U) {
        return;
    }
    __shared__ double s_l[kCholBlock][kCholBlock + 1];
    __shared__ double s_a[kCholBlock][kCholBlock + 1];

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < bs) {
        for (int c = 0; c <= tid; ++c) {
            s_l[tid][c] =
                mat[((b + static_cast<uint64_t>(tid)) * k_dim) + (b + static_cast<uint64_t>(c))];
        }
    }

    const uint64_t row = b + static_cast<uint64_t>(bs) +
                         (static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(kCholBlock)) +
                         static_cast<uint64_t>(tid);
    const bool valid = row < k_dim;
    if (valid) {
        for (int c = 0; c < bs; ++c) {
            s_a[tid][c] = mat[(row * k_dim) + (b + static_cast<uint64_t>(c))];
        }
    }
    __syncthreads();

    if (valid) {
        for (int c = 0; c < bs; ++c) {
            double sum = s_a[tid][c];
            for (int k = 0; k < c; ++k) {
                sum = fma(-s_a[tid][k], s_l[c][k], sum);
            }
            s_a[tid][c] = sum / s_l[c][c];
        }
        for (int c = 0; c < bs; ++c) {
            mat[(row * k_dim) + (b + static_cast<uint64_t>(c))] = s_a[tid][c];
        }
    }
}

// Trailing lower-triangle SYRK: A[r0:r0+64, c0:c0+64] -= L[r0:r0+64, b:b+bs] @ L[c0:c0+64, b:b+bs]^T.
__global__ void __launch_bounds__(kBlockThreads)
    chol_syrk_f64_kernel(double* mat, uint64_t k_dim, uint64_t b, int bs, const uint32_t* not_pd) {
    if (*not_pd != 0U || blockIdx.x > blockIdx.y) {
        return;
    }

    __shared__ double s_a[kCholBlock][65];
    __shared__ double s_b[kCholBlock][65];

    const uint64_t base = b + static_cast<uint64_t>(bs);
    const uint64_t r0 = base + (static_cast<uint64_t>(blockIdx.y) * 64ULL);
    const uint64_t c0 = base + (static_cast<uint64_t>(blockIdx.x) * 64ULL);
    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t tid = (ty * 16U) + tx;

    for (uint32_t idx = tid; idx < 64U * 32U; idx += 256U) {
        const uint32_t row_off = idx >> 5U;
        const uint32_t k_off = idx & 31U;
        const uint64_t gr_a = r0 + row_off;
        const uint64_t gr_b = c0 + row_off;
        const uint64_t gc = b + k_off;
        s_a[k_off][row_off] =
            (gr_a < k_dim && static_cast<int>(k_off) < bs) ? mat[(gr_a * k_dim) + gc] : 0.0;
        s_b[k_off][row_off] =
            (gr_b < k_dim && static_cast<int>(k_off) < bs) ? mat[(gr_b * k_dim) + gc] : 0.0;
    }
    __syncthreads();

    double c00 = 0.0, c01 = 0.0, c02 = 0.0, c03 = 0.0;
    double c10 = 0.0, c11 = 0.0, c12 = 0.0, c13 = 0.0;
    double c20 = 0.0, c21 = 0.0, c22 = 0.0, c23 = 0.0;
    double c30 = 0.0, c31 = 0.0, c32 = 0.0, c33 = 0.0;

    for (int k = 0; k < bs; ++k) {
        const double a0 = s_a[k][ty];
        const double a1 = s_a[k][ty + 16U];
        const double a2 = s_a[k][ty + 32U];
        const double a3 = s_a[k][ty + 48U];
        const double b0 = s_b[k][tx];
        const double b1 = s_b[k][tx + 16U];
        const double b2 = s_b[k][tx + 32U];
        const double b3 = s_b[k][tx + 48U];

        c00 = fma(a0, b0, c00);
        c01 = fma(a0, b1, c01);
        c02 = fma(a0, b2, c02);
        c03 = fma(a0, b3, c03);
        c10 = fma(a1, b0, c10);
        c11 = fma(a1, b1, c11);
        c12 = fma(a1, b2, c12);
        c13 = fma(a1, b3, c13);
        c20 = fma(a2, b0, c20);
        c21 = fma(a2, b1, c21);
        c22 = fma(a2, b2, c22);
        c23 = fma(a2, b3, c23);
        c30 = fma(a3, b0, c30);
        c31 = fma(a3, b1, c31);
        c32 = fma(a3, b2, c32);
        c33 = fma(a3, b3, c33);
    }

    const auto sub_if_lower = [&](uint64_t dr, uint64_t dc, double acc) {
        const uint64_t r = r0 + dr;
        const uint64_t c = c0 + dc;
        if (r < k_dim && c < k_dim && r >= c) {
            mat[(r * k_dim) + c] -= acc;
        }
    };

    sub_if_lower(ty, tx, c00);
    sub_if_lower(ty, tx + 16U, c01);
    sub_if_lower(ty, tx + 32U, c02);
    sub_if_lower(ty, tx + 48U, c03);
    sub_if_lower(ty + 16U, tx, c10);
    sub_if_lower(ty + 16U, tx + 16U, c11);
    sub_if_lower(ty + 16U, tx + 32U, c12);
    sub_if_lower(ty + 16U, tx + 48U, c13);
    sub_if_lower(ty + 32U, tx, c20);
    sub_if_lower(ty + 32U, tx + 16U, c21);
    sub_if_lower(ty + 32U, tx + 32U, c22);
    sub_if_lower(ty + 32U, tx + 48U, c23);
    sub_if_lower(ty + 48U, tx, c30);
    sub_if_lower(ty + 48U, tx + 16U, c31);
    sub_if_lower(ty + 48U, tx + 32U, c32);
    sub_if_lower(ty + 48U, tx + 48U, c33);
}

__global__ void __launch_bounds__(kWarpSize)
    trtri_panel_f64_kernel(double* mat, uint64_t k_dim, uint64_t b, int bs) {
    __shared__ double s_l[kCholBlock][kCholBlock + 1];
    __shared__ double s_x[kCholBlock][kCholBlock + 1];
    const int tid = static_cast<int>(threadIdx.x);

    if (tid < bs) {
        for (int c = 0; c <= tid; ++c) {
            s_l[tid][c] =
                mat[((b + static_cast<uint64_t>(tid)) * k_dim) + (b + static_cast<uint64_t>(c))];
        }
    }
    __syncthreads();

    if (tid < bs) {
        s_x[tid][tid] = 1.0 / s_l[tid][tid];
        for (int row = tid + 1; row < bs; ++row) {
            double sum = 0.0;
            for (int k = tid; k < row; ++k) {
                sum = fma(s_l[row][k], s_x[k][tid], sum);
            }
            s_x[row][tid] = -sum / s_l[row][row];
        }
        for (int row = tid; row < bs; ++row) {
            mat[((b + static_cast<uint64_t>(row)) * k_dim) + (b + static_cast<uint64_t>(tid))] =
                s_x[row][tid];
        }
    }
}

__global__ void __launch_bounds__(kBlockThreads)
    trtri_left_trmm_f64_kernel(const double* mat, double* strip, uint64_t k_dim, uint64_t b,
                               int bs) {
    __shared__ double s_x[kCholBlock][kCholBlock + 1];
    __shared__ double s_l[kCholBlock][kCholBlock + 1];

    const uint32_t tx = threadIdx.x; // 0..31
    const uint32_t ty = threadIdx.y; // 0..7
    const uint64_t c0 = static_cast<uint64_t>(blockIdx.x) * 32ULL;

    for (uint32_t r = ty; r < static_cast<uint32_t>(bs); r += 8U) {
        if (static_cast<int>(tx) <= static_cast<int>(r)) {
            s_x[r][tx] = mat[((b + r) * k_dim) + (b + tx)];
        } else {
            s_x[r][tx] = 0.0;
        }
        const uint64_t gc = c0 + tx;
        s_l[r][tx] = (gc < b) ? mat[((b + r) * k_dim) + gc] : 0.0;
    }
    __syncthreads();

    const uint64_t gc = c0 + tx;
    if (gc >= b) {
        return;
    }
    for (int r = static_cast<int>(ty); r < bs; r += 8) {
        double sum = 0.0;
        for (int k = 0; k <= r; ++k) {
            sum = fma(s_x[r][k], s_l[k][tx], sum);
        }
        strip[(static_cast<uint64_t>(r) * k_dim) + gc] = -sum;
    }
}

__global__ void __launch_bounds__(128)
    trtri_right_trmm_f64_kernel(double* mat, const double* strip, uint64_t k_dim, uint64_t b,
                                int bs) {
    __shared__ double s_a[kCholBlock][33];
    __shared__ double s_b[kCholBlock][65];

    const uint64_t c0 = static_cast<uint64_t>(blockIdx.x) * 64ULL;
    const uint32_t tx = threadIdx.x; // 0..15
    const uint32_t ty = threadIdx.y; // 0..7
    const uint32_t tid = (ty * 16U) + tx;

    double c00 = 0.0, c01 = 0.0, c02 = 0.0, c03 = 0.0;
    double c10 = 0.0, c11 = 0.0, c12 = 0.0, c13 = 0.0;
    double c20 = 0.0, c21 = 0.0, c22 = 0.0, c23 = 0.0;
    double c30 = 0.0, c31 = 0.0, c32 = 0.0, c33 = 0.0;

    for (uint64_t kb = c0; kb < b; kb += 32ULL) {
        for (uint32_t idx = tid; idx < 32U * 32U; idx += 128U) {
            const uint32_t r_off = idx >> 5U;
            const uint32_t k_off = idx & 31U;
            const uint64_t gk = kb + k_off;
            s_a[k_off][r_off] =
                (static_cast<int>(r_off) < bs && gk < b) ? strip[(r_off * k_dim) + gk] : 0.0;
        }
        for (uint32_t idx = tid; idx < 32U * 64U; idx += 128U) {
            const uint32_t k_off = idx >> 6U;
            const uint32_t c_off = idx & 63U;
            const uint64_t gk = kb + k_off;
            const uint64_t gc = c0 + c_off;
            s_b[k_off][c_off] = (gk < b && gc < b && gk >= gc) ? mat[(gk * k_dim) + gc] : 0.0;
        }
        __syncthreads();

        const int k_lim = ((b - kb) < 32ULL) ? static_cast<int>(b - kb) : 32;
        for (int k = 0; k < k_lim; ++k) {
            const double a0 = s_a[k][ty];
            const double a1 = s_a[k][ty + 8U];
            const double a2 = s_a[k][ty + 16U];
            const double a3 = s_a[k][ty + 24U];
            const double b0 = s_b[k][tx];
            const double b1 = s_b[k][tx + 16U];
            const double b2 = s_b[k][tx + 32U];
            const double b3 = s_b[k][tx + 48U];

            c00 = fma(a0, b0, c00);
            c01 = fma(a0, b1, c01);
            c02 = fma(a0, b2, c02);
            c03 = fma(a0, b3, c03);
            c10 = fma(a1, b0, c10);
            c11 = fma(a1, b1, c11);
            c12 = fma(a1, b2, c12);
            c13 = fma(a1, b3, c13);
            c20 = fma(a2, b0, c20);
            c21 = fma(a2, b1, c21);
            c22 = fma(a2, b2, c22);
            c23 = fma(a2, b3, c23);
            c30 = fma(a3, b0, c30);
            c31 = fma(a3, b1, c31);
            c32 = fma(a3, b2, c32);
            c33 = fma(a3, b3, c33);
        }
        __syncthreads();
    }

    const auto store_if = [&](uint32_t dr, uint32_t dc, double acc) {
        const uint64_t gc = c0 + dc;
        if (static_cast<int>(dr) < bs && gc < b) {
            mat[((b + dr) * k_dim) + gc] = acc;
        }
    };

    store_if(ty, tx, c00);
    store_if(ty, tx + 16U, c01);
    store_if(ty, tx + 32U, c02);
    store_if(ty, tx + 48U, c03);
    store_if(ty + 8U, tx, c10);
    store_if(ty + 8U, tx + 16U, c11);
    store_if(ty + 8U, tx + 32U, c12);
    store_if(ty + 8U, tx + 48U, c13);
    store_if(ty + 16U, tx, c20);
    store_if(ty + 16U, tx + 16U, c21);
    store_if(ty + 16U, tx + 32U, c22);
    store_if(ty + 16U, tx + 48U, c23);
    store_if(ty + 24U, tx, c30);
    store_if(ty + 24U, tx + 16U, c31);
    store_if(ty + 24U, tx + 32U, c32);
    store_if(ty + 24U, tx + 48U, c33);
}

__global__ void __launch_bounds__(kBlockThreads)
    extract_upper_u_f32_kernel(const double* mat_f64, float* u_f32, float* u_inv_diag,
                               uint64_t k_dim, uint32_t* bad_flag) {
    const uint64_t row = (static_cast<uint64_t>(blockIdx.y) * 16ULL) + threadIdx.y;
    const uint64_t col = (static_cast<uint64_t>(blockIdx.x) * 16ULL) + threadIdx.x;
    if (row >= k_dim || col >= k_dim) {
        return;
    }
    if (col < row) {
        u_f32[(row * k_dim) + col] = 0.0F;
        return;
    }
    const uint64_t rev_r = (k_dim - 1ULL) - row;
    const uint64_t rev_c = (k_dim - 1ULL) - col;
    const double val_d = mat_f64[(rev_r * k_dim) + rev_c];
    const auto val_f = static_cast<float>(val_d);
    if (!isfinite(val_f)) {
        atomicOr(bad_flag, 1U);
    }
    u_f32[(row * k_dim) + col] = val_f;

    if (row == col) {
        const auto inv_d = static_cast<float>(1.0 / val_d);
        if (!isfinite(inv_d) || !(val_d > 0.0)) {
            atomicOr(bad_flag, 1U);
        }
        u_inv_diag[row] = inv_d;
    }
}

__global__ void __launch_bounds__(kBlockThreads)
    compute_static_nvfp4_scales_kernel(const float* w_f32, uint8_t* static_scales, uint64_t rows,
                                       uint64_t cols, uint64_t k_groups, float global_scale) {
    constexpr uint64_t kGroupsPerCta = kBlockThreads / 16U;
    const uint64_t total_groups = rows * k_groups;
    const uint64_t g = (static_cast<uint64_t>(blockIdx.x) * kGroupsPerCta) + (threadIdx.x >> 4U);
    if (g >= total_groups) {
        return;
    }
    const uint32_t lane16 = threadIdx.x & 15U;
    const uint64_t row = g / k_groups;
    const uint64_t kg = g - (row * k_groups);
    const float w = w_f32[(row * cols) + (kg * kWarpNvfp4GroupSize) + lane16];
    const float group_amax = half_warp_max_f32(fabsf(w));
    if (lane16 == 0U) {
        static_scales[(row * k_groups) + kg] =
            (group_amax > 0.0F) ? f32_to_ue4m3_positive_sat_dev(
                                      safe_div_prod_dev(group_amax, kWarpNvfp4MaxVal, global_scale))
                                : kWarpNvfp4ScaleZero;
    }
}

__global__ void __launch_bounds__(kBlockThreads)
    permute_cols_f32_kernel(const float* src, float* dst, const int32_t* perm, uint64_t rows,
                            uint64_t cols) {
    const uint64_t total = rows * cols;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(kBlockThreads);
    for (uint64_t idx = (static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(kBlockThreads)) +
                        static_cast<uint64_t>(threadIdx.x);
         idx < total; idx += stride) {
        const uint64_t row = idx / cols;
        const uint64_t col = idx - (row * cols);
        const auto src_col = static_cast<uint64_t>(perm[col]);
        dst[idx] = src[(row * cols) + src_col];
    }
}

// kMode 0: FP8 GPTQ; kMode 1: NVFP4 GPTQ (actorder=None); kMode 2: NVFP4 GptqStatic.
template <int kMode>
__global__ void __launch_bounds__(kBlockThreads)
    gptq_block_kernel(const float* w_work, const float* u_f32, const float* u_inv_diag,
                      const int32_t* perm, const uint8_t* static_scales, uint8_t* codes_or_nibs,
                      uint8_t* scales_out, float* err_out, uint64_t rows, uint64_t cols,
                      uint64_t c0, int b_cols, uint64_t k_groups, uint64_t k_tiles,
                      float global_scale) {
    __shared__ float s_w[kWarpsPerBlock][kGptqBlock];
    __shared__ float s_u[kGptqBlock];
    __shared__ int32_t s_perm[kGptqBlock];

    const uint32_t warp_id = threadIdx.x >> 5U;
    const uint32_t lane = threadIdx.x & 31U;
    const uint64_t row = (static_cast<uint64_t>(blockIdx.x) * kWarpsPerBlock) + warp_id;
    const bool row_valid = row < rows;

    if constexpr (kMode == 2) {
        if (static_cast<int>(threadIdx.x) < b_cols) {
            s_perm[threadIdx.x] = perm[c0 + threadIdx.x];
        }
    }

    if (row_valid) {
#pragma unroll
        for (int k = static_cast<int>(lane); k < kGptqBlock; k += 32) {
            s_w[warp_id][k] = (k < b_cols) ? w_work[(row * cols) + c0 + k] : 0.0F;
        }
    }
    __syncthreads();

    uint8_t cur_scale_byte = kWarpNvfp4ScaleZero;
    float cur_s_blk = 0.0F;
    uint8_t pending_lo_nib = 0U;
    const uint64_t half_k = cols >> 1U;

    for (int j = 0; j < b_cols; ++j) {
        if (static_cast<int>(threadIdx.x) < b_cols) {
            s_u[threadIdx.x] = u_f32[((c0 + static_cast<uint64_t>(j)) * cols) + (c0 + threadIdx.x)];
        }
        __syncthreads();

        if constexpr (kMode == 1) {
            if ((j & 15) == 0) {
                float v_abs = (row_valid && lane < 16U) ? fabsf(s_w[warp_id][j + lane]) : 0.0F;
                v_abs = half_warp_max_f32(v_abs);
                const float group_amax = __shfl_sync(0xFFFFFFFFU, v_abs, 0);
                cur_scale_byte = (group_amax > 0.0F)
                                     ? f32_to_ue4m3_positive_sat_dev(safe_div_prod_dev(
                                           group_amax, kWarpNvfp4MaxVal, global_scale))
                                     : kWarpNvfp4ScaleZero;
                cur_s_blk = e4m3_to_f32_dev(cur_scale_byte);
                if (row_valid && lane == 0U) {
                    const uint64_t kg = (c0 + static_cast<uint64_t>(j)) >> 4U;
                    scales_out[nvfp4_scale_offset_dev(row, kg, k_tiles)] = cur_scale_byte;
                }
            }
        }

        if (row_valid) {
            float err_j = 0.0F;
            if (lane == 0U) {
                const float w_j = s_w[warp_id][j];
                float w_hat = 0.0F;
                if constexpr (kMode == 0) {
                    const uint8_t q_byte = f32_to_e4m3_dev(__fdiv_rn(w_j, global_scale));
                    codes_or_nibs[(row * cols) + c0 + static_cast<uint64_t>(j)] = q_byte;
                    w_hat = e4m3_to_f32_dev(q_byte) * global_scale;
                } else if constexpr (kMode == 1) {
                    uint8_t nib = 0U;
                    if (cur_scale_byte != kWarpNvfp4ScaleZero) {
                        nib = f32_to_e2m1_rn_dev(safe_div_prod_dev(w_j, cur_s_blk, global_scale));
                        w_hat = e2m1_to_f32_dev(nib) * cur_s_blk * global_scale;
                    }
                    if ((j & 1) == 0) {
                        pending_lo_nib = nib;
                    } else {
                        codes_or_nibs[(row * half_k) + ((c0 + static_cast<uint64_t>(j)) >> 1U)] =
                            static_cast<uint8_t>(pending_lo_nib | static_cast<uint8_t>(nib << 4U));
                    }
                } else {
                    const auto orig_col = static_cast<uint64_t>(s_perm[j]);
                    const uint64_t kg = orig_col >> 4U;
                    const uint8_t scale_byte = static_scales[(row * k_groups) + kg];
                    uint8_t nib = 0U;
                    if (scale_byte != kWarpNvfp4ScaleZero) {
                        const float s_blk = e4m3_to_f32_dev(scale_byte);
                        nib = f32_to_e2m1_rn_dev(safe_div_prod_dev(w_j, s_blk, global_scale));
                        w_hat = e2m1_to_f32_dev(nib) * s_blk * global_scale;
                    }
                    codes_or_nibs[(row * cols) + orig_col] = nib;
                }
                err_j = (w_j - w_hat) * u_inv_diag[c0 + static_cast<uint64_t>(j)];
                err_out[(row * static_cast<uint64_t>(b_cols)) + static_cast<uint64_t>(j)] = err_j;
            }
            err_j = __shfl_sync(0xFFFFFFFFU, err_j, 0);

#pragma unroll
            for (int k = static_cast<int>(lane); k < kGptqBlock; k += 32) {
                if (k > j && k < b_cols) {
                    s_w[warp_id][k] = fmaf(-err_j, s_u[k], s_w[warp_id][k]);
                }
            }
        }
        __syncthreads();
    }
}

// Trailing update: W[0:rows, c1:cols] -= Err[0:rows, 0:b_cols] @ U[c0:c1, c1:cols].
__global__ void __launch_bounds__(kBlockThreads)
    gptq_trailing_update_kernel(float* w_work, const float* err_buf, const float* u_f32,
                                uint64_t rows, uint64_t cols, uint64_t c0, int b_cols) {
    __shared__ float s_a[32][65];
    __shared__ float s_b[32][65];

    const uint64_t c1 = c0 + static_cast<uint64_t>(b_cols);
    const uint64_t r0 = static_cast<uint64_t>(blockIdx.y) * 64ULL;
    const uint64_t col0 = c1 + (static_cast<uint64_t>(blockIdx.x) * 64ULL);
    const uint32_t tx = threadIdx.x; // 0..15
    const uint32_t ty = threadIdx.y; // 0..15
    const uint32_t tid = (ty * 16U) + tx;

    float c00 = 0.0F, c01 = 0.0F, c02 = 0.0F, c03 = 0.0F;
    float c10 = 0.0F, c11 = 0.0F, c12 = 0.0F, c13 = 0.0F;
    float c20 = 0.0F, c21 = 0.0F, c22 = 0.0F, c23 = 0.0F;
    float c30 = 0.0F, c31 = 0.0F, c32 = 0.0F, c33 = 0.0F;

    for (int kb = 0; kb < b_cols; kb += 32) {
        for (uint32_t idx = tid; idx < 64U * 32U; idx += 256U) {
            const uint32_t r_off = idx >> 5U;
            const uint32_t k_off = idx & 31U;
            const uint64_t gr = r0 + r_off;
            const int gk = kb + static_cast<int>(k_off);
            s_a[k_off][r_off] =
                (gr < rows && gk < b_cols)
                    ? err_buf[(gr * static_cast<uint64_t>(b_cols)) + static_cast<uint64_t>(gk)]
                    : 0.0F;
        }
        for (uint32_t idx = tid; idx < 32U * 64U; idx += 256U) {
            const uint32_t k_off = idx >> 6U;
            const uint32_t c_off = idx & 63U;
            const int gk = kb + static_cast<int>(k_off);
            const uint64_t gc = col0 + c_off;
            s_b[k_off][c_off] = (gk < b_cols && gc < cols)
                                    ? u_f32[((c0 + static_cast<uint64_t>(gk)) * cols) + gc]
                                    : 0.0F;
        }
        __syncthreads();

        const int k_lim = min(32, b_cols - kb);
        for (int k = 0; k < k_lim; ++k) {
            const float a0 = s_a[k][ty];
            const float a1 = s_a[k][ty + 16U];
            const float a2 = s_a[k][ty + 32U];
            const float a3 = s_a[k][ty + 48U];
            const float b0 = s_b[k][tx];
            const float b1 = s_b[k][tx + 16U];
            const float b2 = s_b[k][tx + 32U];
            const float b3 = s_b[k][tx + 48U];

            c00 = fmaf(a0, b0, c00);
            c01 = fmaf(a0, b1, c01);
            c02 = fmaf(a0, b2, c02);
            c03 = fmaf(a0, b3, c03);
            c10 = fmaf(a1, b0, c10);
            c11 = fmaf(a1, b1, c11);
            c12 = fmaf(a1, b2, c12);
            c13 = fmaf(a1, b3, c13);
            c20 = fmaf(a2, b0, c20);
            c21 = fmaf(a2, b1, c21);
            c22 = fmaf(a2, b2, c22);
            c23 = fmaf(a2, b3, c23);
            c30 = fmaf(a3, b0, c30);
            c31 = fmaf(a3, b1, c31);
            c32 = fmaf(a3, b2, c32);
            c33 = fmaf(a3, b3, c33);
        }
        __syncthreads();
    }

    const auto sub_if = [&](uint32_t dr, uint32_t dc, float acc) {
        const uint64_t r = r0 + dr;
        const uint64_t c = col0 + dc;
        if (r < rows && c < cols) {
            w_work[(r * cols) + c] -= acc;
        }
    };

    sub_if(ty, tx, c00);
    sub_if(ty, tx + 16U, c01);
    sub_if(ty, tx + 32U, c02);
    sub_if(ty, tx + 48U, c03);
    sub_if(ty + 16U, tx, c10);
    sub_if(ty + 16U, tx + 16U, c11);
    sub_if(ty + 16U, tx + 32U, c12);
    sub_if(ty + 16U, tx + 48U, c13);
    sub_if(ty + 32U, tx, c20);
    sub_if(ty + 32U, tx + 16U, c21);
    sub_if(ty + 32U, tx + 32U, c22);
    sub_if(ty + 32U, tx + 48U, c23);
    sub_if(ty + 48U, tx, c30);
    sub_if(ty + 48U, tx + 16U, c31);
    sub_if(ty + 48U, tx + 32U, c32);
    sub_if(ty + 48U, tx + 48U, c33);
}

__global__ void __launch_bounds__(kBlockThreads)
    pack_nvfp4_static_kernel(const uint8_t* q_nibs, const uint8_t* static_scales,
                             uint8_t* codes_out, uint8_t* scales_out, uint64_t rows, uint64_t cols,
                             uint64_t k_groups, uint64_t k_tiles) {
    const uint64_t half_k = cols >> 1U;
    const uint64_t total_bytes = rows * half_k;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(kBlockThreads);
    for (uint64_t idx = (static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(kBlockThreads)) +
                        static_cast<uint64_t>(threadIdx.x);
         idx < total_bytes; idx += stride) {
        const uint64_t row = idx / half_k;
        const uint64_t byte_col = idx - (row * half_k);
        const uint64_t c = byte_col << 1U;
        const uint8_t lo = q_nibs[(row * cols) + c];
        const uint8_t hi = q_nibs[(row * cols) + c + 1ULL];
        codes_out[idx] = static_cast<uint8_t>(lo | static_cast<uint8_t>(hi << 4U));
        if ((byte_col & 7ULL) == 0ULL) {
            const uint64_t kg = byte_col >> 3U;
            scales_out[nvfp4_scale_offset_dev(row, kg, k_tiles)] =
                static_scales[(row * k_groups) + kg];
        }
    }
}

// ---- Host launch wrappers invoked by warp_convert_gpu.cu ----

struct AmaxResult {
    float amax = 0.0F;
    bool has_nonfinite = false;
};

Result<AmaxResult> launch_convert_and_amax(const void* d_src, DType src_dtype, float* d_dst_f32,
                                           uint64_t total_elems, uint32_t* d_flags,
                                           cudaStream_t stream) {
    if (auto r = check_cuda(cudaMemsetAsync(d_flags, 0, 2U * sizeof(uint32_t), stream),
                            "cudaMemsetAsync(amax_flags)");
        !r.ok()) {
        return Result<AmaxResult>::failure(std::move(r.error));
    }
    const uint64_t blocks =
        std::min<uint64_t>(1024ULL, (total_elems + kBlockThreads - 1ULL) / kBlockThreads);
    convert_to_f32_and_amax_kernel<<<static_cast<uint32_t>(blocks), kBlockThreads, 0, stream>>>(
        d_src, to_src_dtype_tag(src_dtype), d_dst_f32, total_elems, d_flags, d_flags + 1);
    if (auto r = check_cuda(cudaGetLastError(), "convert_to_f32_and_amax_kernel"); !r.ok()) {
        return Result<AmaxResult>::failure(std::move(r.error));
    }
    std::array<uint32_t, 2> host_flags{};
    if (auto r = check_cuda(cudaMemcpyAsync(host_flags.data(), d_flags, 2U * sizeof(uint32_t),
                                            cudaMemcpyDeviceToHost, stream),
                            "cudaMemcpyAsync(amax_flags)");
        !r.ok()) {
        return Result<AmaxResult>::failure(std::move(r.error));
    }
    if (auto r = check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(amax)");
        !r.ok()) {
        return Result<AmaxResult>::failure(std::move(r.error));
    }
    AmaxResult out;
    out.amax = std::bit_cast<float>(host_flags[0]);
    out.has_nonfinite = (host_flags[1] != 0U);
    return Result<AmaxResult>::success(out);
}

Result<float> launch_fp8_mse_scale(const float* d_w_f32, const float* d_act_absmean,
                                   uint64_t total_elems, uint64_t cols, float amax,
                                   double* d_partial_err, cudaStream_t stream) {
    if (amax == 0.0F) {
        return Result<float>::success(1.0F);
    }
    const uint32_t grid_x = static_cast<uint32_t>(
        std::min<uint64_t>(256ULL, (total_elems + kBlockThreads - 1ULL) / kBlockThreads));
    const dim3 grid(grid_x, kFp8MseCandidates);
    fp8_mse_grid_kernel<<<grid, kBlockThreads, 0, stream>>>(d_w_f32, d_act_absmean, total_elems,
                                                            cols, amax, d_partial_err);
    if (auto r = check_cuda(cudaGetLastError(), "fp8_mse_grid_kernel"); !r.ok()) {
        return Result<float>::failure(std::move(r.error));
    }

    const size_t n_partials = static_cast<size_t>(kFp8MseCandidates) * static_cast<size_t>(grid_x);
    std::vector<double> host_partials(n_partials);
    if (auto r =
            check_cuda(cudaMemcpyAsync(host_partials.data(), d_partial_err,
                                       n_partials * sizeof(double), cudaMemcpyDeviceToHost, stream),
                       "cudaMemcpyAsync(fp8_mse)");
        !r.ok()) {
        return Result<float>::failure(std::move(r.error));
    }
    if (auto r = check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(fp8_mse)");
        !r.ok()) {
        return Result<float>::failure(std::move(r.error));
    }

    uint32_t best_cand = kFp8MseCandidates - 1U;
    double best_err = std::numeric_limits<double>::infinity();
    for (uint32_t c = 0U; c < kFp8MseCandidates; ++c) {
        double sum = 0.0;
        const size_t base = static_cast<size_t>(c) * static_cast<size_t>(grid_x);
        for (uint32_t b = 0U; b < grid_x; ++b) {
            sum += host_partials[base + b];
        }
        if (sum < best_err || (sum == best_err && c > best_cand)) {
            best_err = sum;
            best_cand = c;
        }
    }
    return Result<float>::success(fp8_mse_candidate_scale(amax, best_cand));
}

Result<bool> launch_fp8_quant_codes(const float* d_w_f32, uint8_t* d_codes, uint64_t total_elems,
                                    float global_scale, cudaStream_t stream) {
    const uint64_t blocks =
        std::min<uint64_t>(4096ULL, (total_elems + kBlockThreads - 1ULL) / kBlockThreads);
    quantize_fp8_codes_kernel<<<static_cast<uint32_t>(blocks), kBlockThreads, 0, stream>>>(
        d_w_f32, d_codes, total_elems, global_scale);
    return check_cuda(cudaGetLastError(), "quantize_fp8_codes_kernel");
}

Result<bool> launch_nvfp4_blockwise(const float* d_w_f32, const float* d_act_absmean,
                                    uint8_t* d_codes, uint8_t* d_scales, uint64_t rows,
                                    uint64_t cols, uint64_t scale_bytes, float global_scale,
                                    int mode, cudaStream_t stream) {
    if (auto r = check_cuda(cudaMemsetAsync(d_scales, 0, static_cast<size_t>(scale_bytes), stream),
                            "cudaMemsetAsync(nvfp4_scales)");
        !r.ok()) {
        return r;
    }
    const uint64_t k_groups = cols / kWarpNvfp4GroupSize;
    const uint64_t k_tiles = (k_groups + kWarpNvfp4ScaleTileCols - 1ULL) / kWarpNvfp4ScaleTileCols;
    const uint64_t total_groups = rows * k_groups;
    constexpr uint64_t kGroupsPerCta = kBlockThreads / 16U;
    const uint64_t blocks = (total_groups + kGroupsPerCta - 1ULL) / kGroupsPerCta;
    const auto grid_x = static_cast<uint32_t>(blocks);

    if (mode == 0) {
        quantize_nvfp4_blockwise_kernel<0><<<grid_x, kBlockThreads, 0, stream>>>(
            d_w_f32, nullptr, d_codes, d_scales, rows, cols, k_groups, k_tiles, global_scale);
    } else if (mode == 1) {
        quantize_nvfp4_blockwise_kernel<1><<<grid_x, kBlockThreads, 0, stream>>>(
            d_w_f32, nullptr, d_codes, d_scales, rows, cols, k_groups, k_tiles, global_scale);
    } else {
        quantize_nvfp4_blockwise_kernel<2><<<grid_x, kBlockThreads, 0, stream>>>(
            d_w_f32, d_act_absmean, d_codes, d_scales, rows, cols, k_groups, k_tiles, global_scale);
    }
    return check_cuda(cudaGetLastError(), "quantize_nvfp4_blockwise_kernel");
}

// Computes upper Cholesky factor U of (P H P^T + damp*mean_diag*I)^{-1} in FP64 on GPU,
// with auto-dampening backoff damp in {0.01, 0.05, 0.1, 0.25}.
Result<double> launch_compute_gptq_hinv_f64(const float* d_h_f32, const int32_t* d_perm,
                                            double mean_diag, uint64_t k_dim, double* d_mat_f64,
                                            double* d_strip_f64, float* d_u_f32,
                                            float* d_u_inv_diag, uint32_t* d_flags,
                                            cudaStream_t stream) {
    const double eff_mean_diag = (std::isfinite(mean_diag) && mean_diag > 0.0) ? mean_diag : 1.0;
    const dim3 block2d(16U, 16U);
    const dim3 grid2d(static_cast<uint32_t>((k_dim + 15ULL) / 16ULL),
                      static_cast<uint32_t>((k_dim + 15ULL) / 16ULL));

    for (const double damp : kDampSchedule) {
        if (auto r = check_cuda(cudaMemsetAsync(d_flags, 0, 2U * sizeof(uint32_t), stream),
                                "cudaMemsetAsync(chol_flags)");
            !r.ok()) {
            return Result<double>::failure(std::move(r.error));
        }

        const double diag_add = damp * eff_mean_diag;
        prepare_reversed_h_f64_kernel<<<grid2d, block2d, 0, stream>>>(d_h_f32, d_perm, d_mat_f64,
                                                                      k_dim, diag_add, d_flags + 1);
        if (auto r = check_cuda(cudaGetLastError(), "prepare_reversed_h_f64_kernel"); !r.ok()) {
            return Result<double>::failure(std::move(r.error));
        }

        // Blocked lower Cholesky: P H P^T + diag_add*I = L_tilde L_tilde^T.
        for (uint64_t b = 0; b < k_dim; b += kCholBlock) {
            const int bs = static_cast<int>(std::min<uint64_t>(kCholBlock, k_dim - b));
            chol_panel_f64_kernel<<<1U, kWarpSize, 0, stream>>>(d_mat_f64, k_dim, b, bs, d_flags);
            if (auto r = check_cuda(cudaGetLastError(), "chol_panel_f64_kernel"); !r.ok()) {
                return Result<double>::failure(std::move(r.error));
            }
            const uint64_t rem = k_dim - (b + static_cast<uint64_t>(bs));
            if (rem > 0ULL) {
                const auto trsm_blocks =
                    static_cast<uint32_t>((rem + kCholBlock - 1ULL) / kCholBlock);
                chol_trsm_f64_kernel<<<trsm_blocks, kWarpSize, 0, stream>>>(d_mat_f64, k_dim, b, bs,
                                                                            d_flags);
                if (auto r = check_cuda(cudaGetLastError(), "chol_trsm_f64_kernel"); !r.ok()) {
                    return Result<double>::failure(std::move(r.error));
                }
                const auto syrk_tiles = static_cast<uint32_t>((rem + 63ULL) / 64ULL);
                chol_syrk_f64_kernel<<<dim3(syrk_tiles, syrk_tiles), dim3(16U, 16U), 0, stream>>>(
                    d_mat_f64, k_dim, b, bs, d_flags);
                if (auto r = check_cuda(cudaGetLastError(), "chol_syrk_f64_kernel"); !r.ok()) {
                    return Result<double>::failure(std::move(r.error));
                }
            }
        }

        std::array<uint32_t, 2> host_flags{};
        if (auto r = check_cuda(cudaMemcpyAsync(host_flags.data(), d_flags, 2U * sizeof(uint32_t),
                                                cudaMemcpyDeviceToHost, stream),
                                "cudaMemcpyAsync(chol_flags)");
            !r.ok()) {
            return Result<double>::failure(std::move(r.error));
        }
        if (auto r = check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(chol)");
            !r.ok()) {
            return Result<double>::failure(std::move(r.error));
        }
        if (host_flags[1] != 0U) {
            return Result<double>::failure("calibration Hessian contains non-finite values");
        }
        if (host_flags[0] != 0U) {
            continue;
        }

        // Blocked in-place lower triangular inversion: L_tilde -> L_tilde^{-1}.
        for (uint64_t b = 0; b < k_dim; b += kCholBlock) {
            const int bs = static_cast<int>(std::min<uint64_t>(kCholBlock, k_dim - b));
            trtri_panel_f64_kernel<<<1U, kWarpSize, 0, stream>>>(d_mat_f64, k_dim, b, bs);
            if (auto r = check_cuda(cudaGetLastError(), "trtri_panel_f64_kernel"); !r.ok()) {
                return Result<double>::failure(std::move(r.error));
            }
            if (b > 0ULL) {
                const auto left_blocks = static_cast<uint32_t>((b + 31ULL) / 32ULL);
                trtri_left_trmm_f64_kernel<<<left_blocks, dim3(32U, 8U), 0, stream>>>(
                    d_mat_f64, d_strip_f64, k_dim, b, bs);
                if (auto r = check_cuda(cudaGetLastError(), "trtri_left_trmm_f64_kernel");
                    !r.ok()) {
                    return Result<double>::failure(std::move(r.error));
                }
                const auto right_blocks = static_cast<uint32_t>((b + 63ULL) / 64ULL);
                trtri_right_trmm_f64_kernel<<<right_blocks, dim3(16U, 8U), 0, stream>>>(
                    d_mat_f64, d_strip_f64, k_dim, b, bs);
                if (auto r = check_cuda(cudaGetLastError(), "trtri_right_trmm_f64_kernel");
                    !r.ok()) {
                    return Result<double>::failure(std::move(r.error));
                }
            }
        }

        // Extract U = P L_tilde^{-1} P to FP32 and verify finite positive diagonal.
        if (auto r = check_cuda(cudaMemsetAsync(d_flags, 0, sizeof(uint32_t), stream),
                                "cudaMemsetAsync(u_flag)");
            !r.ok()) {
            return Result<double>::failure(std::move(r.error));
        }
        extract_upper_u_f32_kernel<<<grid2d, block2d, 0, stream>>>(d_mat_f64, d_u_f32, d_u_inv_diag,
                                                                   k_dim, d_flags);
        if (auto r = check_cuda(cudaGetLastError(), "extract_upper_u_f32_kernel"); !r.ok()) {
            return Result<double>::failure(std::move(r.error));
        }
        uint32_t bad_u = 0U;
        if (auto r = check_cuda(
                cudaMemcpyAsync(&bad_u, d_flags, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream),
                "cudaMemcpyAsync(u_flag)");
            !r.ok()) {
            return Result<double>::failure(std::move(r.error));
        }
        if (auto r = check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(u_extract)");
            !r.ok()) {
            return Result<double>::failure(std::move(r.error));
        }
        if (bad_u == 0U) {
            return Result<double>::success(damp);
        }
    }

    return Result<double>::failure(
        "GPTQ FP64 Cholesky failed to become positive-definite across dampening schedule "
        "{0.01, 0.05, 0.1, 0.25}");
}

Result<bool> launch_gptq_quantize(const float* d_w_src_f32, float* d_w_work, const float* d_u_f32,
                                  const float* d_u_inv_diag, const int32_t* d_perm,
                                  uint8_t* d_static_scales, uint8_t* d_q_nibs, uint8_t* d_codes,
                                  uint8_t* d_scales, float* d_err, uint64_t rows, uint64_t cols,
                                  uint64_t scale_bytes, float global_scale, int mode,
                                  cudaStream_t stream) {
    const uint64_t total_elems = rows * cols;
    const uint64_t k_groups = cols / kWarpNvfp4GroupSize;
    const uint64_t k_tiles = (k_groups + kWarpNvfp4ScaleTileCols - 1ULL) / kWarpNvfp4ScaleTileCols;

    if (mode != 0) {
        if (auto r =
                check_cuda(cudaMemsetAsync(d_scales, 0, static_cast<size_t>(scale_bytes), stream),
                           "cudaMemsetAsync(gptq_nvfp4_scales)");
            !r.ok()) {
            return r;
        }
    }

    if (mode == 2) {
        constexpr uint64_t kGroupsPerCta = kBlockThreads / 16U;
        const auto sc_blocks =
            static_cast<uint32_t>(((rows * k_groups) + kGroupsPerCta - 1ULL) / kGroupsPerCta);
        compute_static_nvfp4_scales_kernel<<<sc_blocks, kBlockThreads, 0, stream>>>(
            d_w_src_f32, d_static_scales, rows, cols, k_groups, global_scale);
        if (auto r = check_cuda(cudaGetLastError(), "compute_static_nvfp4_scales_kernel");
            !r.ok()) {
            return r;
        }
        const auto perm_blocks = static_cast<uint32_t>(
            std::min<uint64_t>(4096ULL, (total_elems + kBlockThreads - 1ULL) / kBlockThreads));
        permute_cols_f32_kernel<<<perm_blocks, kBlockThreads, 0, stream>>>(d_w_src_f32, d_w_work,
                                                                           d_perm, rows, cols);
        if (auto r = check_cuda(cudaGetLastError(), "permute_cols_f32_kernel"); !r.ok()) {
            return r;
        }
    } else if (d_w_work != d_w_src_f32) {
        if (auto r = check_cuda(cudaMemcpyAsync(d_w_work, d_w_src_f32,
                                                static_cast<size_t>(total_elems) * sizeof(float),
                                                cudaMemcpyDeviceToDevice, stream),
                                "cudaMemcpyAsync(gptq_w_work)");
            !r.ok()) {
            return r;
        }
    }

    const auto row_blocks = static_cast<uint32_t>((rows + kWarpsPerBlock - 1ULL) / kWarpsPerBlock);
    const auto trail_grid_y = static_cast<uint32_t>((rows + 63ULL) / 64ULL);

    for (uint64_t c0 = 0; c0 < cols; c0 += kGptqBlock) {
        const int b_cols = static_cast<int>(std::min<uint64_t>(kGptqBlock, cols - c0));
        if (mode == 0) {
            gptq_block_kernel<0><<<row_blocks, kBlockThreads, 0, stream>>>(
                d_w_work, d_u_f32, d_u_inv_diag, nullptr, nullptr, d_codes, nullptr, d_err, rows,
                cols, c0, b_cols, k_groups, k_tiles, global_scale);
        } else if (mode == 1) {
            gptq_block_kernel<1><<<row_blocks, kBlockThreads, 0, stream>>>(
                d_w_work, d_u_f32, d_u_inv_diag, nullptr, nullptr, d_codes, d_scales, d_err, rows,
                cols, c0, b_cols, k_groups, k_tiles, global_scale);
        } else {
            gptq_block_kernel<2><<<row_blocks, kBlockThreads, 0, stream>>>(
                d_w_work, d_u_f32, d_u_inv_diag, d_perm, d_static_scales, d_q_nibs, nullptr, d_err,
                rows, cols, c0, b_cols, k_groups, k_tiles, global_scale);
        }
        if (auto r = check_cuda(cudaGetLastError(), "gptq_block_kernel"); !r.ok()) {
            return r;
        }

        const uint64_t c1 = c0 + static_cast<uint64_t>(b_cols);
        if (c1 < cols) {
            const auto trail_grid_x = static_cast<uint32_t>(((cols - c1) + 63ULL) / 64ULL);
            gptq_trailing_update_kernel<<<dim3(trail_grid_x, trail_grid_y), dim3(16U, 16U), 0,
                                          stream>>>(d_w_work, d_err, d_u_f32, rows, cols, c0,
                                                    b_cols);
            if (auto r = check_cuda(cudaGetLastError(), "gptq_trailing_update_kernel"); !r.ok()) {
                return r;
            }
        }
    }

    if (mode == 2) {
        const uint64_t total_bytes = rows * (cols >> 1U);
        const auto pack_blocks = static_cast<uint32_t>(
            std::min<uint64_t>(4096ULL, (total_bytes + kBlockThreads - 1ULL) / kBlockThreads));
        pack_nvfp4_static_kernel<<<pack_blocks, kBlockThreads, 0, stream>>>(
            d_q_nibs, d_static_scales, d_codes, d_scales, rows, cols, k_groups, k_tiles);
        if (auto r = check_cuda(cudaGetLastError(), "pack_nvfp4_static_kernel"); !r.ok()) {
            return r;
        }
    }
    return Result<bool>::success(true);
}

} // namespace warp::convert_gpu
