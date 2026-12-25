#include "warp/kernels/nvfp4_gemm.hpp"

#include "warp/kernels/narrow_bf16.cuh"
#include "warp/kernels/pdl.cuh"
#include "warp/kernels/quantize.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

namespace warp::kernels {
namespace {

inline constexpr int kBlockThreads = 256;
inline constexpr int kWarpSize = 32;
inline constexpr int kWarpsPerBlock = kBlockThreads / kWarpSize;
inline constexpr int kCachedMaxHidden = 4096;
inline constexpr int kMaxCachedChunks = 2; // 2 * 8 elements * 256 threads = 4096
inline constexpr uint64_t kMaxAmaxBlocks = 256ULL;
inline constexpr uint64_t kMaxGridBlocks = 65535ULL;
inline constexpr size_t kNvfp4OutputAlignBytes = 256U;
inline constexpr float kFp8E4M3Max = 448.0F;
inline constexpr float kFp4E2M1Max = 6.0F;
inline constexpr float kUe4m3MinSubnormal = 0x1p-9F;

static_assert(kMaxAmaxBlocks * sizeof(float) == kActAmaxScratchBytes);

struct Float8 {
    float4 lo;
    float4 hi;
};

[[nodiscard]] bool is_aligned(const void* ptr, size_t align) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & (align - 1U)) == 0U;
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

__device__ __forceinline__ uint32_t add_bf16x2_bits(uint32_t x_bits, uint32_t b_bits) noexcept {
    const float2 xf = bf16x2_bits_to_f32x2(x_bits);
    const float2 bf = bf16x2_bits_to_f32x2(b_bits);
    return f32x2_to_bf16x2_bits(xf.x + bf.x, xf.y + bf.y);
}

__device__ __forceinline__ Float8 unpack_bf16_u4(uint4 raw) noexcept {
    const float2 p0 = bf16x2_bits_to_f32x2(raw.x);
    const float2 p1 = bf16x2_bits_to_f32x2(raw.y);
    const float2 p2 = bf16x2_bits_to_f32x2(raw.z);
    const float2 p3 = bf16x2_bits_to_f32x2(raw.w);
    return {make_float4(p0.x, p0.y, p1.x, p1.y), make_float4(p2.x, p2.y, p3.x, p3.y)};
}

template <typename InT>
__device__ __forceinline__ Float8 load_x8(const InT* row_ptr, int vec_idx) noexcept {
    if constexpr (sizeof(InT) == sizeof(__nv_bfloat16)) {
        const auto* u4_ptr = reinterpret_cast<const uint4*>(row_ptr);
        return unpack_bf16_u4(u4_ptr[vec_idx]);
    } else {
        const auto* f4_ptr = reinterpret_cast<const float4*>(row_ptr);
        return {f4_ptr[vec_idx * 2], f4_ptr[(vec_idx * 2) + 1]};
    }
}

template <typename InT>
__device__ __forceinline__ float load_x1(const InT* row_ptr, int64_t elem_idx) noexcept {
    if constexpr (sizeof(InT) == sizeof(__nv_bfloat16)) {
        return __bfloat162float(row_ptr[elem_idx]);
    } else {
        return row_ptr[elem_idx];
    }
}

template <typename InT, bool kAddRes> using XPtrT = std::conditional_t<kAddRes, InT*, const InT*>;

template <typename InT, bool kAddRes>
__device__ __forceinline__ Float8 load_maybe_add_x8(XPtrT<InT, kAddRes> row_ptr,
                                                    const __nv_bfloat16* branch_row,
                                                    int vec_idx) noexcept {
    if constexpr (!kAddRes) {
        return load_x8(row_ptr, vec_idx);
    } else {
        const uint4 bv = reinterpret_cast<const uint4*>(branch_row)[vec_idx];
        if constexpr (sizeof(InT) == sizeof(__nv_bfloat16)) {
            auto* x_u4 = reinterpret_cast<uint4*>(row_ptr);
            const uint4 xv = x_u4[vec_idx];
            const uint4 updated =
                make_uint4(add_bf16x2_bits(xv.x, bv.x), add_bf16x2_bits(xv.y, bv.y),
                           add_bf16x2_bits(xv.z, bv.z), add_bf16x2_bits(xv.w, bv.w));
            x_u4[vec_idx] = updated;
            return unpack_bf16_u4(updated);
        } else {
            auto* f4_ptr = reinterpret_cast<float4*>(row_ptr);
            float4 lo = f4_ptr[vec_idx * 2];
            const float2 b0 = bf16x2_bits_to_f32x2(bv.x);
            const float2 b1 = bf16x2_bits_to_f32x2(bv.y);
            lo.x += b0.x;
            lo.y += b0.y;
            lo.z += b1.x;
            lo.w += b1.y;
            f4_ptr[vec_idx * 2] = lo;

            float4 hi = f4_ptr[(vec_idx * 2) + 1];
            const float2 b2 = bf16x2_bits_to_f32x2(bv.z);
            const float2 b3 = bf16x2_bits_to_f32x2(bv.w);
            hi.x += b2.x;
            hi.y += b2.y;
            hi.z += b3.x;
            hi.w += b3.y;
            f4_ptr[(vec_idx * 2) + 1] = hi;
            return {lo, hi};
        }
    }
}

template <typename InT, bool kAddRes>
__device__ __forceinline__ float load_maybe_add_x1(XPtrT<InT, kAddRes> row_ptr,
                                                   const __nv_bfloat16* branch_row,
                                                   int64_t elem_idx) noexcept {
    if constexpr (!kAddRes) {
        return load_x1(row_ptr, elem_idx);
    } else {
        const float sum = load_x1(row_ptr, elem_idx) + __bfloat162float(branch_row[elem_idx]);
        if constexpr (sizeof(InT) == sizeof(__nv_bfloat16)) {
            const __nv_bfloat16 q = __float2bfloat16_rn(sum);
            row_ptr[elem_idx] = q;
            return __bfloat162float(q);
        } else {
            row_ptr[elem_idx] = sum;
            return sum;
        }
    }
}

__device__ __forceinline__ float sum_sq_f4(float4 v) noexcept {
    return fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
}

__device__ __forceinline__ float sum_sq_f8(Float8 v) noexcept {
    return sum_sq_f4(v.lo) + sum_sq_f4(v.hi);
}

__device__ __forceinline__ float max_abs_f8(Float8 v) noexcept {
    return fmaxf(fmaxf(fmaxf(fabsf(v.lo.x), fabsf(v.lo.y)), fmaxf(fabsf(v.lo.z), fabsf(v.lo.w))),
                 fmaxf(fmaxf(fabsf(v.hi.x), fabsf(v.hi.y)), fmaxf(fabsf(v.hi.z), fabsf(v.hi.w))));
}

__device__ __forceinline__ float warp_sum(float v) noexcept {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFU, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) noexcept {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFU, v, offset));
    }
    return v;
}

__device__ __forceinline__ float block_sum(float v) noexcept {
    __shared__ float warp_vals[kWarpsPerBlock];
    v = warp_sum(v);
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int warp = static_cast<int>(threadIdx.x >> 5U);
    if (lane == 0) {
        warp_vals[warp] = v;
    }
    __syncthreads();

    if (threadIdx.x == 0U) {
        float total = 0.0F;
#pragma unroll
        for (int i = 0; i < kWarpsPerBlock; ++i) {
            total += warp_vals[i];
        }
        warp_vals[0] = total;
    }
    __syncthreads();
    const float result = warp_vals[0];
    __syncthreads();
    return result;
}

__device__ __forceinline__ float block_max(float v) noexcept {
    __shared__ float warp_vals[kWarpsPerBlock];
    v = warp_max(v);
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int warp = static_cast<int>(threadIdx.x >> 5U);
    if (lane == 0) {
        warp_vals[warp] = v;
    }
    __syncthreads();

    if (threadIdx.x == 0U) {
        float total = 0.0F;
#pragma unroll
        for (int i = 0; i < kWarpsPerBlock; ++i) {
            total = fmaxf(total, warp_vals[i]);
        }
        warp_vals[0] = total;
    }
    __syncthreads();
    const float result = warp_vals[0];
    __syncthreads();
    return result;
}

__device__ __forceinline__ float apply_weight_offset(float w, float weight_offset) noexcept {
    return (weight_offset == 0.0F) ? w : (w + weight_offset);
}

__device__ __forceinline__ Float8 norm_scale_f8(Float8 x, float inv_rms, const uint4* w_u4,
                                                int vec_idx, float weight_offset) noexcept {
    Float8 y = {
        make_float4(x.lo.x * inv_rms, x.lo.y * inv_rms, x.lo.z * inv_rms, x.lo.w * inv_rms),
        make_float4(x.hi.x * inv_rms, x.hi.y * inv_rms, x.hi.z * inv_rms, x.hi.w * inv_rms)};
    if (w_u4 != nullptr) {
        const Float8 w = unpack_bf16_u4(w_u4[vec_idx]);
        y.lo.x *= apply_weight_offset(w.lo.x, weight_offset);
        y.lo.y *= apply_weight_offset(w.lo.y, weight_offset);
        y.lo.z *= apply_weight_offset(w.lo.z, weight_offset);
        y.lo.w *= apply_weight_offset(w.lo.w, weight_offset);
        y.hi.x *= apply_weight_offset(w.hi.x, weight_offset);
        y.hi.y *= apply_weight_offset(w.hi.y, weight_offset);
        y.hi.z *= apply_weight_offset(w.hi.z, weight_offset);
        y.hi.w *= apply_weight_offset(w.hi.w, weight_offset);
    }
    return y;
}

__device__ __forceinline__ uint16_t f32x2_to_e4m3x2(float v0, float v1) noexcept {
    uint16_t packed = 0U;
    // PTX cvt.rn.satfinite.e4m3x2.f32 d, a, b writes b into d[7:0] and a into d[15:8].
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(packed) : "f"(v1), "f"(v0));
    return packed;
}

__device__ __forceinline__ void store_fp8_x8(uint8_t* dst, Float8 y, float s_a) noexcept {
    const uint16_t p0 = f32x2_to_e4m3x2(__fdiv_rn(y.lo.x, s_a), __fdiv_rn(y.lo.y, s_a));
    const uint16_t p1 = f32x2_to_e4m3x2(__fdiv_rn(y.lo.z, s_a), __fdiv_rn(y.lo.w, s_a));
    const uint16_t p2 = f32x2_to_e4m3x2(__fdiv_rn(y.hi.x, s_a), __fdiv_rn(y.hi.y, s_a));
    const uint16_t p3 = f32x2_to_e4m3x2(__fdiv_rn(y.hi.z, s_a), __fdiv_rn(y.hi.w, s_a));
    *reinterpret_cast<uint2*>(dst) =
        make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16U),
                   static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16U));
}

__device__ __forceinline__ float scale_div_nvfp4(float v, float s_blk, float s_global,
                                                 float total_scale) noexcept {
    if (total_scale > 0.0F && isfinite(total_scale)) {
        return __fdiv_rn(v, total_scale);
    }
    return __fdiv_rn(__fdiv_rn(v, s_blk), s_global);
}

__device__ __forceinline__ size_t nvfp4_scale_offset(uint64_t row, uint64_t kg,
                                                     uint64_t k_tiles) noexcept {
    const uint64_t tile_idx = ((row >> 7U) * k_tiles) + (kg >> 2U);
    const uint64_t in_tile_row = row & 127ULL;
    const uint64_t in_tile_off =
        ((in_tile_row & 31ULL) << 4U) + ((in_tile_row >> 5U) << 2U) + (kg & 3ULL);
    return static_cast<size_t>((tile_idx << 9U) + in_tile_off);
}

__device__ __forceinline__ void quantize_store_nvfp4_pair(Float8 y, bool active, int sub_lane,
                                                          uint64_t row, uint64_t kg,
                                                          uint64_t k_groups, uint64_t k_tiles,
                                                          float s_global_a, uint8_t* codes_e2m1_out,
                                                          uint8_t* scales_ue4m3_out) noexcept {
    float group_amax = active ? max_abs_f8(y) : 0.0F;
    group_amax = fmaxf(group_amax, __shfl_xor_sync(0xFFFFFFFFU, group_amax, 1));

    if (!active) {
        return;
    }

    uint8_t scale_byte = kNvfp4ScalePad;
    uint32_t packed_word = 0U;
    if (group_amax > 0.0F) {
        const float denom = kFp4E2M1Max * s_global_a;
        const float raw_s = (denom > 0.0F && isfinite(denom))
                                ? __fdiv_rn(group_amax, denom)
                                : __fdiv_rn(__fdiv_rn(group_amax, kFp4E2M1Max), s_global_a);
        const float s_sat = fminf(fmaxf(raw_s, kUe4m3MinSubnormal), kFp8E4M3Max);
        scale_byte = static_cast<uint8_t>(f32x2_to_e4m3x2(s_sat, 0.0F) & 0xFFU);
        const float s_blk = ue4m3_to_f32(scale_byte);
        const float total_scale = s_blk * s_global_a;

        const uint8_t b0 = f32x2_to_e2m1x2(scale_div_nvfp4(y.lo.x, s_blk, s_global_a, total_scale),
                                           scale_div_nvfp4(y.lo.y, s_blk, s_global_a, total_scale));
        const uint8_t b1 = f32x2_to_e2m1x2(scale_div_nvfp4(y.lo.z, s_blk, s_global_a, total_scale),
                                           scale_div_nvfp4(y.lo.w, s_blk, s_global_a, total_scale));
        const uint8_t b2 = f32x2_to_e2m1x2(scale_div_nvfp4(y.hi.x, s_blk, s_global_a, total_scale),
                                           scale_div_nvfp4(y.hi.y, s_blk, s_global_a, total_scale));
        const uint8_t b3 = f32x2_to_e2m1x2(scale_div_nvfp4(y.hi.z, s_blk, s_global_a, total_scale),
                                           scale_div_nvfp4(y.hi.w, s_blk, s_global_a, total_scale));
        packed_word = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8U) |
                      (static_cast<uint32_t>(b2) << 16U) | (static_cast<uint32_t>(b3) << 24U);
    }

    const uint64_t g = (row * k_groups) + kg;
    const size_t code_off = (static_cast<size_t>(g) * 8U) + (static_cast<size_t>(sub_lane) * 4U);
    *reinterpret_cast<uint32_t*>(codes_e2m1_out + code_off) = packed_word;

    if (sub_lane == 0) {
        const size_t scale_off = nvfp4_scale_offset(row, kg, k_tiles);
        scales_ue4m3_out[scale_off] = scale_byte;
        if (kg + 1ULL == k_groups) {
            const uint32_t tail_cols = static_cast<uint32_t>(3ULL - (kg & 3ULL));
            for (uint32_t c = 1U; c <= tail_cols; ++c) {
                scales_ue4m3_out[scale_off + c] = kNvfp4ScalePad;
            }
        }
    }
}

__device__ __forceinline__ void zero_nvfp4_pad_rows(uint8_t* scales_ue4m3_out, uint64_t rows,
                                                    uint64_t k_tiles, uint64_t pad_block,
                                                    uint32_t pad_blocks) noexcept {
    const uint64_t pad_stride =
        static_cast<uint64_t>(pad_blocks) * static_cast<uint64_t>(kBlockThreads);
    const uint64_t last_row_tile = (rows - 1ULL) >> 7U;
    const uint64_t pad_rows = ((last_row_tile + 1ULL) << 7U) - rows;
    const uint64_t pad_words = pad_rows * k_tiles;

    for (uint64_t idx = (pad_block * static_cast<uint64_t>(kBlockThreads)) +
                        static_cast<uint64_t>(threadIdx.x);
         idx < pad_words; idx += pad_stride) {
        const uint64_t k_tile = idx / pad_rows;
        const uint64_t r_off = idx - (k_tile * pad_rows);
        const uint64_t in_tile_row = (rows + r_off) & 127ULL;
        const size_t tile_base = static_cast<size_t>(((last_row_tile * k_tiles) + k_tile) << 9U);
        const size_t in_tile_off =
            static_cast<size_t>(((in_tile_row & 31ULL) << 4U) + ((in_tile_row >> 5U) << 2U));
        *reinterpret_cast<uint32_t*>(scales_ue4m3_out + tile_base + in_tile_off) = 0U;
    }
}

// Pass 1 for multi-row dynamic mode (shared by FP8 and NVFP4): computes per-tensor amax of
// RMSNorm(x, w, eps, weight_offset) directly in FP32 without writing an intermediate BF16 tensor.
// When kAddRes is true, updates x += branch_out in-place during this pass so Pass 2 can reuse the
// standard kAddRes=false quant kernel directly.
template <typename InT, bool kVec, bool kCached, bool kAddRes>
__global__ void __launch_bounds__(kBlockThreads)
    rmsnorm_amax_kernel(XPtrT<InT, kAddRes> x, const __nv_bfloat16* branch_out,
                        const __nv_bfloat16* weight, float* scratch_f32, uint64_t rows,
                        int hidden_dim, float eps, float weight_offset) {
    pdl_wait();

    const auto* w_u4 = reinterpret_cast<const uint4*>(weight);
    const int n_vecs = hidden_dim / 8;
    float cta_max = 0.0F;

    for (uint64_t row = static_cast<uint64_t>(blockIdx.x); row < rows;
         row += static_cast<uint64_t>(gridDim.x)) {
        const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(hidden_dim);
        XPtrT<InT, kAddRes> x_row = x + row_off;
        const __nv_bfloat16* b_row = kAddRes ? (branch_out + row_off) : nullptr;

        if constexpr (kVec && kCached) {
            Float8 cache[kMaxCachedChunks];
            float ss = 0.0F;
#pragma unroll
            for (int c = 0; c < kMaxCachedChunks; ++c) {
                const int idx = (c * kBlockThreads) + static_cast<int>(threadIdx.x);
                if (idx < n_vecs) {
                    cache[c] = load_maybe_add_x8<InT, kAddRes>(x_row, b_row, idx);
                    ss += sum_sq_f8(cache[c]);
                } else {
                    cache[c] = {};
                }
            }
            const float total_ss = block_sum(ss);
            const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(hidden_dim)) + eps);

#pragma unroll
            for (int c = 0; c < kMaxCachedChunks; ++c) {
                const int idx = (c * kBlockThreads) + static_cast<int>(threadIdx.x);
                if (idx < n_vecs) {
                    const Float8 y = norm_scale_f8(cache[c], inv_rms, w_u4, idx, weight_offset);
                    cta_max = fmaxf(cta_max, max_abs_f8(y));
                }
            }
        } else if constexpr (kVec) {
            float ss = 0.0F;
            for (int idx = static_cast<int>(threadIdx.x); idx < n_vecs; idx += kBlockThreads) {
                ss += sum_sq_f8(load_maybe_add_x8<InT, kAddRes>(x_row, b_row, idx));
            }
            const float total_ss = block_sum(ss);
            const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(hidden_dim)) + eps);

            for (int idx = static_cast<int>(threadIdx.x); idx < n_vecs; idx += kBlockThreads) {
                const Float8 y =
                    norm_scale_f8(load_x8(x_row, idx), inv_rms, w_u4, idx, weight_offset);
                cta_max = fmaxf(cta_max, max_abs_f8(y));
            }
        } else {
            const auto hd_i64 = static_cast<int64_t>(hidden_dim);
            float ss = 0.0F;
            for (int64_t i = static_cast<int64_t>(threadIdx.x); i < hd_i64; i += kBlockThreads) {
                const float v = load_maybe_add_x1<InT, kAddRes>(x_row, b_row, i);
                ss = fmaf(v, v, ss);
            }
            const float total_ss = block_sum(ss);
            const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(hidden_dim)) + eps);

            for (int64_t i = static_cast<int64_t>(threadIdx.x); i < hd_i64; i += kBlockThreads) {
                float v = load_x1(x_row, i) * inv_rms;
                if (weight != nullptr) {
                    v *= apply_weight_offset(__bfloat162float(weight[i]), weight_offset);
                }
                cta_max = fmaxf(cta_max, fabsf(v));
            }
        }
    }

    const float reduced_max = block_max(cta_max);
    if (threadIdx.x == 0U) {
        scratch_f32[blockIdx.x] = reduced_max;
    }

    pdl_launch_dependents();
}

// Single-row 1-pass dynamic fused RMSNorm + FP8 (zero intermediate writes, single read of x).
template <typename InT, bool kAddRes>
__global__ void __launch_bounds__(kBlockThreads)
    rmsnorm_act_fp8_single_row_kernel(XPtrT<InT, kAddRes> x, const __nv_bfloat16* branch_out,
                                      const __nv_bfloat16* weight, uint8_t* codes_e4m3_out,
                                      float* scale_out, int hidden_dim, float eps,
                                      float weight_offset) {
    pdl_wait();

    const auto* w_u4 = reinterpret_cast<const uint4*>(weight);
    const int n_vecs = hidden_dim / 8;
    Float8 cache[kMaxCachedChunks];
    float ss = 0.0F;

#pragma unroll
    for (int c = 0; c < kMaxCachedChunks; ++c) {
        const int idx = (c * kBlockThreads) + static_cast<int>(threadIdx.x);
        if (idx < n_vecs) {
            cache[c] = load_maybe_add_x8<InT, kAddRes>(x, branch_out, idx);
            ss += sum_sq_f8(cache[c]);
        } else {
            cache[c] = {};
        }
    }

    const float total_ss = block_sum(ss);
    const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(hidden_dim)) + eps);

    float local_max = 0.0F;
#pragma unroll
    for (int c = 0; c < kMaxCachedChunks; ++c) {
        const int idx = (c * kBlockThreads) + static_cast<int>(threadIdx.x);
        if (idx < n_vecs) {
            cache[c] = norm_scale_f8(cache[c], inv_rms, w_u4, idx, weight_offset);
            local_max = fmaxf(local_max, max_abs_f8(cache[c]));
        }
    }

    const float amax = block_max(local_max);
    const float raw_s = __fdiv_rn(amax, kFp8E4M3Max);
    const float s_a = (raw_s > 0.0F) ? raw_s : 1.0F;
    if (threadIdx.x == 0U) {
        *scale_out = s_a;
    }

#pragma unroll
    for (int c = 0; c < kMaxCachedChunks; ++c) {
        const int idx = (c * kBlockThreads) + static_cast<int>(threadIdx.x);
        if (idx < n_vecs) {
            store_fp8_x8(codes_e4m3_out + (static_cast<size_t>(idx) * 8U), cache[c], s_a);
        }
    }

    pdl_launch_dependents();
}

// General fused RMSNorm + FP8 quantize kernel (Pass 2 for dynamic mode, or single-pass static).
template <typename InT, bool kVec, bool kCached, bool kDynamic, bool kAddRes>
__global__ void __launch_bounds__(kBlockThreads)
    rmsnorm_act_fp8_quant_kernel(XPtrT<InT, kAddRes> x, const __nv_bfloat16* branch_out,
                                 const __nv_bfloat16* weight, const float* scratch_f32,
                                 uint8_t* codes_e4m3_out, float* scale_out, uint64_t rows,
                                 int hidden_dim, float eps, float weight_offset,
                                 uint32_t amax_blocks, float fixed_scale) {
    pdl_wait();

    float s_a = fixed_scale;
    if constexpr (kDynamic) {
        const float partial = (threadIdx.x < amax_blocks) ? scratch_f32[threadIdx.x] : 0.0F;
        const float amax = block_max(partial);
        const float raw_s = __fdiv_rn(amax, kFp8E4M3Max);
        s_a = (raw_s > 0.0F) ? raw_s : 1.0F;
    }

    if (blockIdx.x == 0U && threadIdx.x == 0U) {
        *scale_out = s_a;
    }

    const auto* w_u4 = reinterpret_cast<const uint4*>(weight);
    const int n_vecs = hidden_dim / 8;

    for (uint64_t row = static_cast<uint64_t>(blockIdx.x); row < rows;
         row += static_cast<uint64_t>(gridDim.x)) {
        const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(hidden_dim);
        XPtrT<InT, kAddRes> x_row = x + row_off;
        const __nv_bfloat16* b_row = kAddRes ? (branch_out + row_off) : nullptr;
        uint8_t* out_row = codes_e4m3_out + row_off;

        if constexpr (kVec && kCached) {
            Float8 cache[kMaxCachedChunks];
            float ss = 0.0F;
#pragma unroll
            for (int c = 0; c < kMaxCachedChunks; ++c) {
                const int idx = (c * kBlockThreads) + static_cast<int>(threadIdx.x);
                if (idx < n_vecs) {
                    cache[c] = load_maybe_add_x8<InT, kAddRes>(x_row, b_row, idx);
                    ss += sum_sq_f8(cache[c]);
                } else {
                    cache[c] = {};
                }
            }
            const float total_ss = block_sum(ss);
            const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(hidden_dim)) + eps);

#pragma unroll
            for (int c = 0; c < kMaxCachedChunks; ++c) {
                const int idx = (c * kBlockThreads) + static_cast<int>(threadIdx.x);
                if (idx < n_vecs) {
                    const Float8 y = norm_scale_f8(cache[c], inv_rms, w_u4, idx, weight_offset);
                    store_fp8_x8(out_row + (static_cast<size_t>(idx) * 8U), y, s_a);
                }
            }
        } else if constexpr (kVec) {
            float ss = 0.0F;
            for (int idx = static_cast<int>(threadIdx.x); idx < n_vecs; idx += kBlockThreads) {
                ss += sum_sq_f8(load_maybe_add_x8<InT, kAddRes>(x_row, b_row, idx));
            }
            const float total_ss = block_sum(ss);
            const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(hidden_dim)) + eps);

            for (int idx = static_cast<int>(threadIdx.x); idx < n_vecs; idx += kBlockThreads) {
                const Float8 y =
                    norm_scale_f8(load_x8(x_row, idx), inv_rms, w_u4, idx, weight_offset);
                store_fp8_x8(out_row + (static_cast<size_t>(idx) * 8U), y, s_a);
            }
        } else {
            const auto hd_i64 = static_cast<int64_t>(hidden_dim);
            float ss = 0.0F;
            for (int64_t i = static_cast<int64_t>(threadIdx.x); i < hd_i64; i += kBlockThreads) {
                const float v = load_maybe_add_x1<InT, kAddRes>(x_row, b_row, i);
                ss = fmaf(v, v, ss);
            }
            const float total_ss = block_sum(ss);
            const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(hidden_dim)) + eps);

            for (int64_t i = static_cast<int64_t>(threadIdx.x); i < hd_i64; i += kBlockThreads) {
                float v = load_x1(x_row, i) * inv_rms;
                if (weight != nullptr) {
                    v *= apply_weight_offset(__bfloat162float(weight[i]), weight_offset);
                }
                const float q = __fdiv_rn(v, s_a);
                out_row[i] = static_cast<uint8_t>(f32x2_to_e4m3x2(q, 0.0F) & 0xFFU);
            }
        }
    }

    pdl_launch_dependents();
}

// Single-row 1-pass dynamic fused RMSNorm + NVFP4 G16 (zero intermediate writes, single read of x).
// Block 0 normalizes, computes global_scale/alpha, and emits row 0 codes & scales; blocks 1..pad
// zero the 127 padded rows in parallel.
template <typename InT, bool kAddRes>
__global__ void __launch_bounds__(kBlockThreads)
    rmsnorm_act_nvfp4_single_row_kernel(XPtrT<InT, kAddRes> x, const __nv_bfloat16* branch_out,
                                        const __nv_bfloat16* weight, uint8_t* codes_e2m1_out,
                                        uint8_t* scales_ue4m3_out, float* global_scale_out,
                                        float* alpha_out, float weight_global_scale, int hidden_dim,
                                        uint64_t k_groups, uint64_t k_tiles, float eps,
                                        float weight_offset, uint32_t pad_blocks) {
    pdl_wait();

    if (blockIdx.x == 0U) {
        const auto* w_u4 = reinterpret_cast<const uint4*>(weight);
        const int n_vecs = hidden_dim / 8;
        const int sub_lane = static_cast<int>(threadIdx.x & 1U);
        Float8 cache[kMaxCachedChunks];
        float ss = 0.0F;

#pragma unroll
        for (int c = 0; c < kMaxCachedChunks; ++c) {
            const int idx = (c * kBlockThreads) + static_cast<int>(threadIdx.x);
            if (idx < n_vecs) {
                cache[c] = load_maybe_add_x8<InT, kAddRes>(x, branch_out, idx);
                ss += sum_sq_f8(cache[c]);
            } else {
                cache[c] = {};
            }
        }

        const float total_ss = block_sum(ss);
        const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(hidden_dim)) + eps);

        float local_max = 0.0F;
#pragma unroll
        for (int c = 0; c < kMaxCachedChunks; ++c) {
            const int idx = (c * kBlockThreads) + static_cast<int>(threadIdx.x);
            if (idx < n_vecs) {
                cache[c] = norm_scale_f8(cache[c], inv_rms, w_u4, idx, weight_offset);
                local_max = fmaxf(local_max, max_abs_f8(cache[c]));
            }
        }

        const float amax = block_max(local_max);
        const float raw_s = __fdiv_rn(amax, kFp8E4M3Max * kFp4E2M1Max);
        const float s_global_a = (raw_s > 0.0F) ? raw_s : 1.0F;
        if (threadIdx.x == 0U) {
            if (global_scale_out != nullptr) {
                *global_scale_out = s_global_a;
            }
            if (alpha_out != nullptr) {
                *alpha_out = weight_global_scale * s_global_a;
            }
        }

#pragma unroll
        for (int c = 0; c < kMaxCachedChunks; ++c) {
            const int idx = (c * kBlockThreads) + static_cast<int>(threadIdx.x);
            const bool active = idx < n_vecs;
            quantize_store_nvfp4_pair(cache[c], active, sub_lane, 0ULL,
                                      static_cast<uint64_t>(idx >> 1), k_groups, k_tiles,
                                      s_global_a, codes_e2m1_out, scales_ue4m3_out);
        }
    } else {
        zero_nvfp4_pad_rows(scales_ue4m3_out, 1ULL, k_tiles, static_cast<uint64_t>(blockIdx.x - 1U),
                            pad_blocks);
    }

    pdl_launch_dependents();
}

// General fused RMSNorm + NVFP4 G16 quantize kernel (Pass 2 for dynamic mode, or 1-pass static).
template <typename InT, bool kCached, bool kDynamic, bool kAddRes>
__global__ void __launch_bounds__(kBlockThreads, 4)
    rmsnorm_act_nvfp4_quant_kernel(XPtrT<InT, kAddRes> x, const __nv_bfloat16* branch_out,
                                   const __nv_bfloat16* weight, const float* scratch_f32,
                                   uint8_t* codes_e2m1_out, uint8_t* scales_ue4m3_out,
                                   float* global_scale_out, float* alpha_out,
                                   float weight_global_scale, uint64_t rows, int hidden_dim,
                                   uint32_t k_groups, uint32_t k_tiles, float eps,
                                   float weight_offset, uint32_t amax_blocks, uint32_t row_blocks,
                                   uint32_t pad_blocks, float fixed_global_scale) {
    pdl_wait();

    if (blockIdx.x >= row_blocks) {
        zero_nvfp4_pad_rows(scales_ue4m3_out, rows, static_cast<uint64_t>(k_tiles),
                            static_cast<uint64_t>(blockIdx.x - row_blocks), pad_blocks);
        pdl_launch_dependents();
        return;
    }

    float s_global_a = fixed_global_scale;
    if constexpr (kDynamic) {
        const float partial = (threadIdx.x < amax_blocks) ? scratch_f32[threadIdx.x] : 0.0F;
        const float amax = block_max(partial);
        const float raw_s = __fdiv_rn(amax, kFp8E4M3Max * kFp4E2M1Max);
        s_global_a = (raw_s > 0.0F) ? raw_s : 1.0F;
    }

    if (blockIdx.x == 0U && threadIdx.x == 0U) {
        if (global_scale_out != nullptr) {
            *global_scale_out = s_global_a;
        }
        if (alpha_out != nullptr) {
            *alpha_out = weight_global_scale * s_global_a;
        }
    }

    const auto* w_u4 = reinterpret_cast<const uint4*>(weight);
    const int n_vecs = hidden_dim / 8;
    const int padded_vecs = ((n_vecs + kBlockThreads - 1) / kBlockThreads) * kBlockThreads;
    const int sub_lane = static_cast<int>(threadIdx.x & 1U);
    const auto k_groups64 = static_cast<uint64_t>(k_groups);
    const auto k_tiles64 = static_cast<uint64_t>(k_tiles);

    for (uint64_t row = static_cast<uint64_t>(blockIdx.x); row < rows;
         row += static_cast<uint64_t>(row_blocks)) {
        const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(hidden_dim);
        XPtrT<InT, kAddRes> x_row = x + row_off;
        const __nv_bfloat16* b_row = kAddRes ? (branch_out + row_off) : nullptr;

        if constexpr (kCached) {
            Float8 cache[kMaxCachedChunks];
            float ss = 0.0F;
#pragma unroll
            for (int c = 0; c < kMaxCachedChunks; ++c) {
                const int idx = (c * kBlockThreads) + static_cast<int>(threadIdx.x);
                if (idx < n_vecs) {
                    cache[c] = load_maybe_add_x8<InT, kAddRes>(x_row, b_row, idx);
                    ss += sum_sq_f8(cache[c]);
                } else {
                    cache[c] = {};
                }
            }
            const float total_ss = block_sum(ss);
            const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(hidden_dim)) + eps);

#pragma unroll
            for (int c = 0; c < kMaxCachedChunks; ++c) {
                const int idx = (c * kBlockThreads) + static_cast<int>(threadIdx.x);
                const bool active = idx < n_vecs;
                Float8 y{};
                if (active) {
                    y = norm_scale_f8(cache[c], inv_rms, w_u4, idx, weight_offset);
                }
                quantize_store_nvfp4_pair(y, active, sub_lane, row, static_cast<uint64_t>(idx >> 1),
                                          k_groups64, k_tiles64, s_global_a, codes_e2m1_out,
                                          scales_ue4m3_out);
            }
        } else {
            float ss = 0.0F;
            for (int idx = static_cast<int>(threadIdx.x); idx < n_vecs; idx += kBlockThreads) {
                ss += sum_sq_f8(load_maybe_add_x8<InT, kAddRes>(x_row, b_row, idx));
            }
            const float total_ss = block_sum(ss);
            const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(hidden_dim)) + eps);

            for (int idx = static_cast<int>(threadIdx.x); idx < padded_vecs; idx += kBlockThreads) {
                const bool active = idx < n_vecs;
                Float8 y{};
                if (active) {
                    y = norm_scale_f8(load_x8(x_row, idx), inv_rms, w_u4, idx, weight_offset);
                }
                quantize_store_nvfp4_pair(y, active, sub_lane, row, static_cast<uint64_t>(idx >> 1),
                                          k_groups64, k_tiles64, s_global_a, codes_e2m1_out,
                                          scales_ue4m3_out);
            }
        }
    }

    pdl_launch_dependents();
}

template <typename InT, bool kAddRes>
[[nodiscard]] warp_status_t
launch_rmsnorm_act_fp8(XPtrT<InT, kAddRes> x, const __nv_bfloat16* branch_out, const void* weight,
                       WarpElemDType weight_dtype, uint8_t* codes_e4m3_out, float* scale_out,
                       int64_t rows, int64_t k_dim, float eps, void* scratch, size_t scratch_bytes,
                       cudaStream_t stream, float weight_offset, float fixed_scale) noexcept {
    constexpr int64_t kMaxDim = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    if (x == nullptr || (kAddRes && branch_out == nullptr) || codes_e4m3_out == nullptr ||
        scale_out == nullptr || rows <= 0LL || k_dim <= 0LL || rows > kMaxDim || k_dim > kMaxDim ||
        !is_aligned(x, alignof(InT)) ||
        (kAddRes && !is_aligned(branch_out, alignof(__nv_bfloat16))) ||
        !is_aligned(scale_out, 4U) || !std::isfinite(eps) || eps < 0.0F ||
        !std::isfinite(weight_offset) || !std::isfinite(fixed_scale) || fixed_scale < 0.0F) {
        return WARP_ERR_INVALID_ARG;
    }
    if (weight != nullptr &&
        (weight_dtype != WarpElemDType::BF16 || !is_aligned(weight, alignof(__nv_bfloat16)))) {
        return WARP_ERR_INVALID_ARG;
    }

    const bool dynamic = (fixed_scale == 0.0F);
    if (dynamic &&
        (scratch == nullptr || scratch_bytes < kActAmaxScratchBytes || !is_aligned(scratch, 4U))) {
        return WARP_ERR_INVALID_ARG;
    }

    const auto* w_bf16 = static_cast<const __nv_bfloat16*>(weight);
    const auto u_rows = static_cast<uint64_t>(rows);
    const auto k32 = static_cast<int>(k_dim);
    const bool vec_ok =
        ((k_dim % 8LL) == 0LL) && is_aligned(x, 16U) && (!kAddRes || is_aligned(branch_out, 16U)) &&
        is_aligned(codes_e4m3_out, 8U) && (w_bf16 == nullptr || is_aligned(w_bf16, 16U));
    const bool cached = vec_ok && (k_dim <= static_cast<int64_t>(kCachedMaxHidden));
    const dim3 block(kBlockThreads);

    if (dynamic && rows == 1LL && cached) {
        return launch_pdl(rmsnorm_act_fp8_single_row_kernel<InT, kAddRes>, dim3(1U), block, 0U,
                          stream, x, branch_out, w_bf16, codes_e4m3_out, scale_out, k32, eps,
                          weight_offset);
    }

    const auto row_blocks = static_cast<uint32_t>(std::min<uint64_t>(kMaxGridBlocks, u_rows));
    auto* scratch_f32 = static_cast<float*>(scratch);

    if (dynamic) {
        const auto amax_blocks = static_cast<uint32_t>(std::min<uint64_t>(kMaxAmaxBlocks, u_rows));
        warp_status_t amax_st = WARP_OK;
        if (cached) {
            amax_st = launch_pdl(rmsnorm_amax_kernel<InT, true, true, kAddRes>, dim3(amax_blocks),
                                 block, 0U, stream, x, branch_out, w_bf16, scratch_f32, u_rows, k32,
                                 eps, weight_offset);
        } else if (vec_ok) {
            amax_st = launch_pdl(rmsnorm_amax_kernel<InT, true, false, kAddRes>, dim3(amax_blocks),
                                 block, 0U, stream, x, branch_out, w_bf16, scratch_f32, u_rows, k32,
                                 eps, weight_offset);
        } else {
            amax_st = launch_pdl(rmsnorm_amax_kernel<InT, false, false, kAddRes>, dim3(amax_blocks),
                                 block, 0U, stream, x, branch_out, w_bf16, scratch_f32, u_rows, k32,
                                 eps, weight_offset);
        }
        if (amax_st != WARP_OK) {
            return amax_st;
        }

        // Pass 1 already updated x in-place when kAddRes is true; Pass 2 reads updated x cleanly.
        const InT* x_ro = x;
        if (cached) {
            return launch_pdl(rmsnorm_act_fp8_quant_kernel<InT, true, true, true, false>,
                              dim3(row_blocks), block, 0U, stream, x_ro, nullptr, w_bf16,
                              scratch_f32, codes_e4m3_out, scale_out, u_rows, k32, eps,
                              weight_offset, amax_blocks, 0.0F);
        }
        if (vec_ok) {
            return launch_pdl(rmsnorm_act_fp8_quant_kernel<InT, true, false, true, false>,
                              dim3(row_blocks), block, 0U, stream, x_ro, nullptr, w_bf16,
                              scratch_f32, codes_e4m3_out, scale_out, u_rows, k32, eps,
                              weight_offset, amax_blocks, 0.0F);
        }
        return launch_pdl(rmsnorm_act_fp8_quant_kernel<InT, false, false, true, false>,
                          dim3(row_blocks), block, 0U, stream, x_ro, nullptr, w_bf16, scratch_f32,
                          codes_e4m3_out, scale_out, u_rows, k32, eps, weight_offset, amax_blocks,
                          0.0F);
    }

    if (cached) {
        return launch_pdl(rmsnorm_act_fp8_quant_kernel<InT, true, true, false, kAddRes>,
                          dim3(row_blocks), block, 0U, stream, x, branch_out, w_bf16, nullptr,
                          codes_e4m3_out, scale_out, u_rows, k32, eps, weight_offset, 0U,
                          fixed_scale);
    }
    if (vec_ok) {
        return launch_pdl(rmsnorm_act_fp8_quant_kernel<InT, true, false, false, kAddRes>,
                          dim3(row_blocks), block, 0U, stream, x, branch_out, w_bf16, nullptr,
                          codes_e4m3_out, scale_out, u_rows, k32, eps, weight_offset, 0U,
                          fixed_scale);
    }
    return launch_pdl(rmsnorm_act_fp8_quant_kernel<InT, false, false, false, kAddRes>,
                      dim3(row_blocks), block, 0U, stream, x, branch_out, w_bf16, nullptr,
                      codes_e4m3_out, scale_out, u_rows, k32, eps, weight_offset, 0U, fixed_scale);
}

template <typename InT, bool kAddRes>
[[nodiscard]] warp_status_t
launch_rmsnorm_act_nvfp4(XPtrT<InT, kAddRes> x, const __nv_bfloat16* branch_out, const void* weight,
                         WarpElemDType weight_dtype, uint8_t* codes_e2m1_out,
                         uint8_t* scales_ue4m3_out, float* global_scale_out, float* alpha_out,
                         float weight_global_scale, int64_t rows, int64_t k_dim, float eps,
                         void* scratch, size_t scratch_bytes, cudaStream_t stream,
                         float weight_offset, float fixed_global_scale) noexcept {
    constexpr int64_t kMaxDim = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    if (x == nullptr || (kAddRes && branch_out == nullptr) || codes_e2m1_out == nullptr ||
        scales_ue4m3_out == nullptr || rows <= 0LL || k_dim <= 0LL ||
        (k_dim % kNvfp4ActKAlign) != 0LL || rows > kMaxDim || k_dim > kMaxDim ||
        !is_aligned(x, 16U) || (kAddRes && !is_aligned(branch_out, 16U)) ||
        !is_aligned(codes_e2m1_out, kNvfp4OutputAlignBytes) ||
        !is_aligned(scales_ue4m3_out, kNvfp4OutputAlignBytes) ||
        (global_scale_out != nullptr && !is_aligned(global_scale_out, sizeof(float))) ||
        (alpha_out != nullptr && !is_aligned(alpha_out, sizeof(float))) || !std::isfinite(eps) ||
        eps < 0.0F || !std::isfinite(weight_offset) || !std::isfinite(fixed_global_scale) ||
        fixed_global_scale < 0.0F || !std::isfinite(weight_global_scale) ||
        (alpha_out != nullptr ? (weight_global_scale <= 0.0F) : (weight_global_scale < 0.0F))) {
        return WARP_ERR_INVALID_ARG;
    }
    if (weight != nullptr && (weight_dtype != WarpElemDType::BF16 || !is_aligned(weight, 16U))) {
        return WARP_ERR_INVALID_ARG;
    }

    const bool dynamic = (fixed_global_scale == 0.0F);
    if (dynamic &&
        (scratch == nullptr || scratch_bytes < kActAmaxScratchBytes || !is_aligned(scratch, 16U))) {
        return WARP_ERR_INVALID_ARG;
    }

    const auto* w_bf16 = static_cast<const __nv_bfloat16*>(weight);
    const auto u_rows = static_cast<uint64_t>(rows);
    const auto u_k = static_cast<uint64_t>(k_dim);
    const auto k32 = static_cast<int>(k_dim);
    const uint64_t k_groups = u_k / static_cast<uint64_t>(kNvfp4GroupSize);
    const uint64_t k_tiles = (k_groups + kNvfp4ScaleTileCols - 1ULL) / kNvfp4ScaleTileCols;
    const uint64_t padded_rows =
        ((u_rows + kNvfp4ScaleTileRows - 1ULL) / kNvfp4ScaleTileRows) * kNvfp4ScaleTileRows;
    const uint64_t pad_words = (padded_rows - u_rows) * k_tiles;

    const auto row_blocks = static_cast<uint32_t>(std::min<uint64_t>(kMaxGridBlocks, u_rows));
    const auto pad_blocks =
        (pad_words == 0ULL)
            ? 0U
            : static_cast<uint32_t>(std::min<uint64_t>(
                  kMaxGridBlocks, (pad_words + static_cast<uint64_t>(kBlockThreads) - 1ULL) /
                                      static_cast<uint64_t>(kBlockThreads)));
    const bool cached = k_dim <= static_cast<int64_t>(kCachedMaxHidden);
    const dim3 block(kBlockThreads);

    if (dynamic && rows == 1LL && cached) {
        return launch_pdl(rmsnorm_act_nvfp4_single_row_kernel<InT, kAddRes>, dim3(1U + pad_blocks),
                          block, 0U, stream, x, branch_out, w_bf16, codes_e2m1_out,
                          scales_ue4m3_out, global_scale_out, alpha_out, weight_global_scale, k32,
                          k_groups, k_tiles, eps, weight_offset, pad_blocks);
    }

    const auto k_groups32 = static_cast<uint32_t>(k_groups);
    const auto k_tiles32 = static_cast<uint32_t>(k_tiles);
    const dim3 quant_grid(row_blocks + pad_blocks);
    if (dynamic) {
        const auto amax_blocks = static_cast<uint32_t>(std::min<uint64_t>(kMaxAmaxBlocks, u_rows));
        auto* scratch_f32 = static_cast<float*>(scratch);
        const warp_status_t amax_st =
            cached ? launch_pdl(rmsnorm_amax_kernel<InT, true, true, kAddRes>, dim3(amax_blocks),
                                block, 0U, stream, x, branch_out, w_bf16, scratch_f32, u_rows, k32,
                                eps, weight_offset)
                   : launch_pdl(rmsnorm_amax_kernel<InT, true, false, kAddRes>, dim3(amax_blocks),
                                block, 0U, stream, x, branch_out, w_bf16, scratch_f32, u_rows, k32,
                                eps, weight_offset);
        if (amax_st != WARP_OK) {
            return amax_st;
        }
        const InT* x_ro = x;
        return cached
                   ? launch_pdl(rmsnorm_act_nvfp4_quant_kernel<InT, true, true, false>, quant_grid,
                                block, 0U, stream, x_ro, nullptr, w_bf16, scratch_f32,
                                codes_e2m1_out, scales_ue4m3_out, global_scale_out, alpha_out,
                                weight_global_scale, u_rows, k32, k_groups32, k_tiles32, eps,
                                weight_offset, amax_blocks, row_blocks, pad_blocks, 0.0F)
                   : launch_pdl(rmsnorm_act_nvfp4_quant_kernel<InT, false, true, false>, quant_grid,
                                block, 0U, stream, x_ro, nullptr, w_bf16, scratch_f32,
                                codes_e2m1_out, scales_ue4m3_out, global_scale_out, alpha_out,
                                weight_global_scale, u_rows, k32, k_groups32, k_tiles32, eps,
                                weight_offset, amax_blocks, row_blocks, pad_blocks, 0.0F);
    }

    return cached ? launch_pdl(rmsnorm_act_nvfp4_quant_kernel<InT, true, false, kAddRes>,
                               quant_grid, block, 0U, stream, x, branch_out, w_bf16, nullptr,
                               codes_e2m1_out, scales_ue4m3_out, global_scale_out, alpha_out,
                               weight_global_scale, u_rows, k32, k_groups32, k_tiles32, eps,
                               weight_offset, 0U, row_blocks, pad_blocks, fixed_global_scale)
                  : launch_pdl(rmsnorm_act_nvfp4_quant_kernel<InT, false, false, kAddRes>,
                               quant_grid, block, 0U, stream, x, branch_out, w_bf16, nullptr,
                               codes_e2m1_out, scales_ue4m3_out, global_scale_out, alpha_out,
                               weight_global_scale, u_rows, k32, k_groups32, k_tiles32, eps,
                               weight_offset, 0U, row_blocks, pad_blocks, fixed_global_scale);
}

} // namespace

warp_status_t rmsnorm_act_fp8_bf16(const __nv_bfloat16* x, const void* weight,
                                   WarpElemDType weight_dtype, uint8_t* codes_e4m3_out,
                                   float* scale_out, int64_t rows, int64_t k_dim, float eps,
                                   void* scratch, size_t scratch_bytes, cudaStream_t stream,
                                   float weight_offset, float fixed_scale) noexcept {
    return launch_rmsnorm_act_fp8<__nv_bfloat16, false>(
        x, nullptr, weight, weight_dtype, codes_e4m3_out, scale_out, rows, k_dim, eps, scratch,
        scratch_bytes, stream, weight_offset, fixed_scale);
}

warp_status_t rmsnorm_act_fp8_f32(const float* x, const void* weight, WarpElemDType weight_dtype,
                                  uint8_t* codes_e4m3_out, float* scale_out, int64_t rows,
                                  int64_t k_dim, float eps, void* scratch, size_t scratch_bytes,
                                  cudaStream_t stream, float weight_offset,
                                  float fixed_scale) noexcept {
    return launch_rmsnorm_act_fp8<float, false>(x, nullptr, weight, weight_dtype, codes_e4m3_out,
                                                scale_out, rows, k_dim, eps, scratch, scratch_bytes,
                                                stream, weight_offset, fixed_scale);
}

warp_status_t rmsnorm_act_nvfp4_g16_bf16(const __nv_bfloat16* x, const void* weight,
                                         WarpElemDType weight_dtype, uint8_t* codes_e2m1_out,
                                         uint8_t* scales_ue4m3_out, float* global_scale_out,
                                         float* alpha_out, float weight_global_scale, int64_t rows,
                                         int64_t k_dim, float eps, void* scratch,
                                         size_t scratch_bytes, cudaStream_t stream,
                                         float weight_offset, float fixed_global_scale) noexcept {
    return launch_rmsnorm_act_nvfp4<__nv_bfloat16, false>(
        x, nullptr, weight, weight_dtype, codes_e2m1_out, scales_ue4m3_out, global_scale_out,
        alpha_out, weight_global_scale, rows, k_dim, eps, scratch, scratch_bytes, stream,
        weight_offset, fixed_global_scale);
}

warp_status_t rmsnorm_act_nvfp4_g16_f32(const float* x, const void* weight,
                                        WarpElemDType weight_dtype, uint8_t* codes_e2m1_out,
                                        uint8_t* scales_ue4m3_out, float* global_scale_out,
                                        float* alpha_out, float weight_global_scale, int64_t rows,
                                        int64_t k_dim, float eps, void* scratch,
                                        size_t scratch_bytes, cudaStream_t stream,
                                        float weight_offset, float fixed_global_scale) noexcept {
    return launch_rmsnorm_act_nvfp4<float, false>(
        x, nullptr, weight, weight_dtype, codes_e2m1_out, scales_ue4m3_out, global_scale_out,
        alpha_out, weight_global_scale, rows, k_dim, eps, scratch, scratch_bytes, stream,
        weight_offset, fixed_global_scale);
}

warp_status_t residual_add_rmsnorm_act_fp8_bf16(__nv_bfloat16* x_residual,
                                                const __nv_bfloat16* branch_out, const void* norm_w,
                                                WarpElemDType w_dtype, uint8_t* codes_e4m3_out,
                                                float* scale_out, int64_t rows, int hidden_dim,
                                                float eps, void* scratch, size_t scratch_bytes,
                                                cudaStream_t stream, float weight_offset,
                                                float fixed_scale) noexcept {
    return launch_rmsnorm_act_fp8<__nv_bfloat16, true>(
        x_residual, branch_out, norm_w, w_dtype, codes_e4m3_out, scale_out, rows,
        static_cast<int64_t>(hidden_dim), eps, scratch, scratch_bytes, stream, weight_offset,
        fixed_scale);
}

warp_status_t residual_add_rmsnorm_act_fp8_f32(float* x_residual, const __nv_bfloat16* branch_out,
                                               const void* norm_w, WarpElemDType w_dtype,
                                               uint8_t* codes_e4m3_out, float* scale_out,
                                               int64_t rows, int hidden_dim, float eps,
                                               void* scratch, size_t scratch_bytes,
                                               cudaStream_t stream, float weight_offset,
                                               float fixed_scale) noexcept {
    return launch_rmsnorm_act_fp8<float, true>(x_residual, branch_out, norm_w, w_dtype,
                                               codes_e4m3_out, scale_out, rows,
                                               static_cast<int64_t>(hidden_dim), eps, scratch,
                                               scratch_bytes, stream, weight_offset, fixed_scale);
}

warp_status_t residual_add_rmsnorm_act_nvfp4_g16_bf16(
    __nv_bfloat16* x_residual, const __nv_bfloat16* branch_out, const void* norm_w,
    WarpElemDType w_dtype, uint8_t* codes_e2m1_out, uint8_t* scales_ue4m3_out,
    float* global_scale_out, float* alpha_out, float weight_global_scale, int64_t rows,
    int hidden_dim, float eps, void* scratch, size_t scratch_bytes, cudaStream_t stream,
    float weight_offset, float fixed_global_scale) noexcept {
    return launch_rmsnorm_act_nvfp4<__nv_bfloat16, true>(
        x_residual, branch_out, norm_w, w_dtype, codes_e2m1_out, scales_ue4m3_out, global_scale_out,
        alpha_out, weight_global_scale, rows, static_cast<int64_t>(hidden_dim), eps, scratch,
        scratch_bytes, stream, weight_offset, fixed_global_scale);
}

warp_status_t residual_add_rmsnorm_act_nvfp4_g16_f32(
    float* x_residual, const __nv_bfloat16* branch_out, const void* norm_w, WarpElemDType w_dtype,
    uint8_t* codes_e2m1_out, uint8_t* scales_ue4m3_out, float* global_scale_out, float* alpha_out,
    float weight_global_scale, int64_t rows, int hidden_dim, float eps, void* scratch,
    size_t scratch_bytes, cudaStream_t stream, float weight_offset,
    float fixed_global_scale) noexcept {
    return launch_rmsnorm_act_nvfp4<float, true>(
        x_residual, branch_out, norm_w, w_dtype, codes_e2m1_out, scales_ue4m3_out, global_scale_out,
        alpha_out, weight_global_scale, rows, static_cast<int64_t>(hidden_dim), eps, scratch,
        scratch_bytes, stream, weight_offset, fixed_global_scale);
}

} // namespace warp::kernels
