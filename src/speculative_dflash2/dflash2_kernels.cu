#include "dflash2_kernels.hpp"

#include "warp/kernels/pdl.cuh"
#include "warp/kernels/rope.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

namespace warp::speculative_dflash2 {
namespace {

inline constexpr int kBlockThreads = 256;
inline constexpr int kWarpSize = 32;
inline constexpr uint32_t kMaxGridY = 65535U;
inline constexpr uint32_t kRopePairs128 = kDflash2AttnHeadDim / 2U;

struct Dflash2RopeFreq128 {
    double inv[kRopePairs128];
};

[[nodiscard]] Dflash2RopeFreq128 make_rope_freq_128(float rope_theta) noexcept {
    Dflash2RopeFreq128 freq{};
    const auto theta_f64 = static_cast<double>(rope_theta);
    const auto hd_f64 = static_cast<double>(kDflash2AttnHeadDim);
    for (uint32_t i = 0U; i < kRopePairs128; ++i) {
        freq.inv[i] = std::pow(theta_f64, (-2.0 * static_cast<double>(i)) / hd_f64);
    }
    return freq;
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

__device__ __forceinline__ void unpack_bf16_u4(uint4 raw, float4& lo, float4& hi) noexcept {
    const float2 p0 = bf16x2_bits_to_f32x2(raw.x);
    const float2 p1 = bf16x2_bits_to_f32x2(raw.y);
    const float2 p2 = bf16x2_bits_to_f32x2(raw.z);
    const float2 p3 = bf16x2_bits_to_f32x2(raw.w);
    lo = make_float4(p0.x, p0.y, p1.x, p1.y);
    hi = make_float4(p2.x, p2.y, p3.x, p3.y);
}

__device__ __forceinline__ uint4 pack_f4x2_to_bf16_u4(float4 lo, float4 hi) noexcept {
    return make_uint4(f32x2_to_bf16x2_bits(lo.x, lo.y), f32x2_to_bf16x2_bits(lo.z, lo.w),
                      f32x2_to_bf16x2_bits(hi.x, hi.y), f32x2_to_bf16x2_bits(hi.z, hi.w));
}

__device__ __forceinline__ float sum_sq_f4(float4 v) noexcept {
    return fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
}

__device__ __forceinline__ uint4 norm_scale_direct_u4(float4 lo, float4 hi, float inv_rms,
                                                      uint4 w_raw) noexcept {
    float4 w_lo{};
    float4 w_hi{};
    unpack_bf16_u4(w_raw, w_lo, w_hi);
    const float4 out_lo =
        make_float4((lo.x * inv_rms) * w_lo.x, (lo.y * inv_rms) * w_lo.y,
                    (lo.z * inv_rms) * w_lo.z, (lo.w * inv_rms) * w_lo.w);
    const float4 out_hi =
        make_float4((hi.x * inv_rms) * w_hi.x, (hi.y * inv_rms) * w_hi.y,
                    (hi.z * inv_rms) * w_hi.z, (hi.w * inv_rms) * w_hi.w);
    return pack_f4x2_to_bf16_u4(out_lo, out_hi);
}

__device__ __forceinline__ float warp_sum(float v) noexcept {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFU, v, offset);
    }
    return v;
}

template <int kThreads> __device__ __forceinline__ float block_sum(float v) noexcept {
    constexpr int kWarps = kThreads / kWarpSize;
    __shared__ float warp_sums[kWarps];

    v = warp_sum(v);
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int warp = static_cast<int>(threadIdx.x >> 5U);
    if (lane == 0) {
        warp_sums[warp] = v;
    }
    __syncthreads();

    if (threadIdx.x == 0U) {
        float total = 0.0F;
#pragma unroll
        for (int i = 0; i < kWarps; ++i) {
            total += warp_sums[i];
        }
        warp_sums[0] = total;
    }
    __syncthreads();
    const float result = warp_sums[0];
    __syncthreads();
    return result;
}

__device__ __forceinline__ void rope_sincos_f64_phase(int32_t pos, double inv_freq, float& out_s,
                                                      float& out_c) noexcept {
    constexpr double kInvTwoPi = 0.15915494309189533577;
    constexpr double kTwoPi = 6.28318530717958647692;
    const double angle = static_cast<double>(pos) * inv_freq;
    const double reduced = fma(-floor(angle * kInvTwoPi), kTwoPi, angle);
    __sincosf(static_cast<float>(reduced), &out_s, &out_c);
}

// ---- 1. pack_tap --------------------------------------------------------------------------------

template <bool kVec>
__global__ void __launch_bounds__(kBlockThreads)
    dflash2_pack_tap_bf16_kernel(const __nv_bfloat16* tap_lane, __nv_bfloat16* packed_out,
                                 uint32_t num_tap_layers, uint32_t lane_cap, uint32_t hidden_size,
                                 uint32_t row_offset) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    const uint32_t r = blockIdx.x;
    const uint32_t layer = blockIdx.y;
    const uint64_t src_row =
        (static_cast<uint64_t>(row_offset) + static_cast<uint64_t>(r)) % lane_cap;
    const size_t src_base =
        ((static_cast<size_t>(layer) * static_cast<size_t>(lane_cap)) + src_row) *
        static_cast<size_t>(hidden_size);
    const size_t dst_base =
        ((static_cast<size_t>(r) * static_cast<size_t>(num_tap_layers)) + layer) *
        static_cast<size_t>(hidden_size);

    if constexpr (kVec) {
        const uint32_t n_vecs = hidden_size >> 3U;
        const auto* src_u4 = reinterpret_cast<const uint4*>(tap_lane + src_base);
        auto* dst_u4 = reinterpret_cast<uint4*>(packed_out + dst_base);
        for (uint32_t v = threadIdx.x; v < n_vecs; v += static_cast<uint32_t>(kBlockThreads)) {
            dst_u4[v] = src_u4[v];
        }
    } else {
        const __nv_bfloat16* src = tap_lane + src_base;
        __nv_bfloat16* dst = packed_out + dst_base;
        for (uint32_t c = threadIdx.x; c < hidden_size; c += static_cast<uint32_t>(kBlockThreads)) {
            dst[c] = src[c];
        }
    }
}

template <bool kVec>
__global__ void __launch_bounds__(kBlockThreads)
    dflash2_pack_tap_slots_bf16_kernel(const __nv_bfloat16* tap_lane,
                                       const Dflash2GpuSlotMeta* d_meta, __nv_bfloat16* packed_out,
                                       uint32_t num_tap_layers, uint32_t lane_cap,
                                       uint32_t hidden_size, uint32_t rows_per_slot) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    const uint32_t out_r = blockIdx.x;
    const uint32_t layer = blockIdx.y;
    const uint32_t slot = out_r / rows_per_slot;
    const uint32_t local_r = out_r - (slot * rows_per_slot);

    const Dflash2GpuSlotMeta meta = d_meta[slot];
    const int32_t raw_keep = meta.keep;
    const int32_t cap_rows = static_cast<int32_t>(rows_per_slot);
    const int32_t keep = (raw_keep <= 0) ? 0 : ((raw_keep < cap_rows) ? raw_keep : cap_rows);
    const bool valid = (static_cast<int32_t>(local_r) < keep) && (meta.commit_src_row >= 0);

    const size_t dst_base =
        ((static_cast<size_t>(out_r) * static_cast<size_t>(num_tap_layers)) + layer) *
        static_cast<size_t>(hidden_size);

    if (!valid) {
        if constexpr (kVec) {
            const uint32_t n_vecs = hidden_size >> 3U;
            auto* dst_u4 = reinterpret_cast<uint4*>(packed_out + dst_base);
            const uint4 zero = make_uint4(0U, 0U, 0U, 0U);
            for (uint32_t v = threadIdx.x; v < n_vecs; v += static_cast<uint32_t>(kBlockThreads)) {
                dst_u4[v] = zero;
            }
        } else {
            __nv_bfloat16* dst = packed_out + dst_base;
            const __nv_bfloat16 zero = __float2bfloat16_rn(0.0F);
            for (uint32_t c = threadIdx.x; c < hidden_size;
                 c += static_cast<uint32_t>(kBlockThreads)) {
                dst[c] = zero;
            }
        }
        return;
    }

    const uint64_t src_row =
        (static_cast<uint64_t>(meta.commit_src_row) + static_cast<uint64_t>(local_r)) % lane_cap;
    const size_t src_base =
        ((static_cast<size_t>(layer) * static_cast<size_t>(lane_cap)) + src_row) *
        static_cast<size_t>(hidden_size);

    if constexpr (kVec) {
        const uint32_t n_vecs = hidden_size >> 3U;
        const auto* src_u4 = reinterpret_cast<const uint4*>(tap_lane + src_base);
        auto* dst_u4 = reinterpret_cast<uint4*>(packed_out + dst_base);
        for (uint32_t v = threadIdx.x; v < n_vecs; v += static_cast<uint32_t>(kBlockThreads)) {
            dst_u4[v] = src_u4[v];
        }
    } else {
        const __nv_bfloat16* src = tap_lane + src_base;
        __nv_bfloat16* dst = packed_out + dst_base;
        for (uint32_t c = threadIdx.x; c < hidden_size; c += static_cast<uint32_t>(kBlockThreads)) {
            dst[c] = src[c];
        }
    }
}

// ---- 2. build_draft_inputs [anchor, mask x (block_size - 1)] -> FP32 residual (+ optional norm) -

template <bool kCachedSingleVec, bool kVec, bool kFuseNorm>
__global__ void __launch_bounds__(kBlockThreads)
    dflash2_build_draft_inputs_f32_kernel(const __nv_bfloat16* embed_tokens,
                                          const __nv_bfloat16* mask_embed,
                                          const Dflash2GpuSlotMeta* d_meta, float* x_res_out,
                                          const __nv_bfloat16* input_norm_w, __nv_bfloat16* xn_out,
                                          uint32_t block_size, uint32_t hidden_size,
                                          uint32_t vocab_size, float eps) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    const uint32_t t = blockIdx.x;
    const uint32_t slot = blockIdx.y;
    const size_t dst_base =
        ((static_cast<size_t>(slot) * static_cast<size_t>(block_size)) + t) *
        static_cast<size_t>(hidden_size);

    const __nv_bfloat16* src = mask_embed;
    bool write_zero = false;
    if (t == 0U) {
        const int32_t anchor = d_meta[slot].anchor_token_id;
        if (anchor >= 0 && static_cast<uint32_t>(anchor) < vocab_size) {
            src = embed_tokens + (static_cast<size_t>(anchor) * static_cast<size_t>(hidden_size));
        } else {
            write_zero = true;
        }
    }

    if constexpr (kCachedSingleVec && kVec) {
        const uint32_t n_vecs = hidden_size >> 3U;
        const uint32_t v = threadIdx.x;
        const bool active = v < n_vecs;
        float4 lo = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        float4 hi = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        float ss = 0.0F;
        if (active) {
            if (!write_zero) {
                unpack_bf16_u4(reinterpret_cast<const uint4*>(src)[v], lo, hi);
            }
            auto* dst_f4 = reinterpret_cast<float4*>(x_res_out + dst_base);
            dst_f4[v * 2U] = lo;
            dst_f4[(v * 2U) + 1U] = hi;
            if constexpr (kFuseNorm) {
                ss = sum_sq_f4(lo) + sum_sq_f4(hi);
            }
        }
        if constexpr (kFuseNorm) {
            const float total_ss = block_sum<kBlockThreads>(ss);
            const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(hidden_size)) + eps);
            if (active) {
                const auto* nw = reinterpret_cast<const uint4*>(input_norm_w);
                auto* dst_xn = reinterpret_cast<uint4*>(xn_out + dst_base);
                dst_xn[v] = norm_scale_direct_u4(lo, hi, inv_rms, nw[v]);
            }
        }
    } else if constexpr (kVec) {
        const uint32_t n_vecs = hidden_size >> 3U;
        const auto* src_u4 = reinterpret_cast<const uint4*>(src);
        auto* dst_f4 = reinterpret_cast<float4*>(x_res_out + dst_base);
        float ss = 0.0F;
        for (uint32_t v = threadIdx.x; v < n_vecs; v += static_cast<uint32_t>(kBlockThreads)) {
            float4 lo = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
            float4 hi = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
            if (!write_zero) {
                unpack_bf16_u4(src_u4[v], lo, hi);
            }
            dst_f4[v * 2U] = lo;
            dst_f4[(v * 2U) + 1U] = hi;
            if constexpr (kFuseNorm) {
                ss += sum_sq_f4(lo) + sum_sq_f4(hi);
            }
        }
        if constexpr (kFuseNorm) {
            const float total_ss = block_sum<kBlockThreads>(ss);
            const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(hidden_size)) + eps);
            const auto* nw = reinterpret_cast<const uint4*>(input_norm_w);
            auto* dst_xn = reinterpret_cast<uint4*>(xn_out + dst_base);
            for (uint32_t v = threadIdx.x; v < n_vecs; v += static_cast<uint32_t>(kBlockThreads)) {
                dst_xn[v] = norm_scale_direct_u4(dst_f4[v * 2U], dst_f4[(v * 2U) + 1U], inv_rms,
                                                 nw[v]);
            }
        }
    } else {
        float* dst_f = x_res_out + dst_base;
        float ss = 0.0F;
        for (uint32_t c = threadIdx.x; c < hidden_size; c += static_cast<uint32_t>(kBlockThreads)) {
            const float val = write_zero ? 0.0F : __bfloat162float(src[c]);
            dst_f[c] = val;
            if constexpr (kFuseNorm) {
                ss = fmaf(val, val, ss);
            }
        }
        if constexpr (kFuseNorm) {
            const float total_ss = block_sum<kBlockThreads>(ss);
            const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(hidden_size)) + eps);
            __nv_bfloat16* dst_xn = xn_out + dst_base;
            for (uint32_t c = threadIdx.x; c < hidden_size;
                 c += static_cast<uint32_t>(kBlockThreads)) {
                dst_xn[c] = __float2bfloat16_rn((dst_f[c] * inv_rms) *
                                                __bfloat162float(input_norm_w[c]));
            }
        }
    }
}

// ---- 3. dyn_conv2 pre, post_add (FP32 residual), and Gate B1 fused post_add_rmsnorm -------------

__device__ __forceinline__ void apply_conv_tap_bf16_u4(uint4 base_raw, float dyn_val, uint4 x_raw,
                                                       float4& acc_lo, float4& acc_hi,
                                                       bool accumulate) noexcept {
    float4 b_lo{};
    float4 b_hi{};
    float4 x_lo{};
    float4 x_hi{};
    unpack_bf16_u4(base_raw, b_lo, b_hi);
    unpack_bf16_u4(x_raw, x_lo, x_hi);
    if (accumulate) {
        acc_lo.x = fmaf(b_lo.x + dyn_val, x_lo.x, acc_lo.x);
        acc_lo.y = fmaf(b_lo.y + dyn_val, x_lo.y, acc_lo.y);
        acc_lo.z = fmaf(b_lo.z + dyn_val, x_lo.z, acc_lo.z);
        acc_lo.w = fmaf(b_lo.w + dyn_val, x_lo.w, acc_lo.w);
        acc_hi.x = fmaf(b_hi.x + dyn_val, x_hi.x, acc_hi.x);
        acc_hi.y = fmaf(b_hi.y + dyn_val, x_hi.y, acc_hi.y);
        acc_hi.z = fmaf(b_hi.z + dyn_val, x_hi.z, acc_hi.z);
        acc_hi.w = fmaf(b_hi.w + dyn_val, x_hi.w, acc_hi.w);
    } else {
        acc_lo = make_float4((b_lo.x + dyn_val) * x_lo.x, (b_lo.y + dyn_val) * x_lo.y,
                             (b_lo.z + dyn_val) * x_lo.z, (b_lo.w + dyn_val) * x_lo.w);
        acc_hi = make_float4((b_hi.x + dyn_val) * x_hi.x, (b_hi.y + dyn_val) * x_hi.y,
                             (b_hi.z + dyn_val) * x_hi.z, (b_hi.w + dyn_val) * x_hi.w);
    }
}

template <typename SubT>
__device__ __forceinline__ void apply_conv_tap_sub8(uint4 base_raw, float dyn_val,
                                                    const SubT* sub_row, uint32_t vec_idx,
                                                    float4& acc_lo, float4& acc_hi) noexcept {
    float4 b_lo{};
    float4 b_hi{};
    float4 s_lo{};
    float4 s_hi{};
    unpack_bf16_u4(base_raw, b_lo, b_hi);
    if constexpr (std::is_same_v<SubT, float>) {
        const auto* s_f4 = reinterpret_cast<const float4*>(sub_row);
        s_lo = s_f4[vec_idx * 2U];
        s_hi = s_f4[(vec_idx * 2U) + 1U];
    } else {
        unpack_bf16_u4(reinterpret_cast<const uint4*>(sub_row)[vec_idx], s_lo, s_hi);
    }
    acc_lo.x = fmaf(b_lo.x + dyn_val, s_lo.x, acc_lo.x);
    acc_lo.y = fmaf(b_lo.y + dyn_val, s_lo.y, acc_lo.y);
    acc_lo.z = fmaf(b_lo.z + dyn_val, s_lo.z, acc_lo.z);
    acc_lo.w = fmaf(b_lo.w + dyn_val, s_lo.w, acc_lo.w);
    acc_hi.x = fmaf(b_hi.x + dyn_val, s_hi.x, acc_hi.x);
    acc_hi.y = fmaf(b_hi.y + dyn_val, s_hi.y, acc_hi.y);
    acc_hi.z = fmaf(b_hi.z + dyn_val, s_hi.z, acc_hi.z);
    acc_hi.w = fmaf(b_hi.w + dyn_val, s_hi.w, acc_hi.w);
}

template <typename SubT>
__device__ __forceinline__ float load_sub_scalar(const SubT* ptr, uint32_t idx) noexcept {
    if constexpr (std::is_same_v<SubT, float>) {
        return ptr[idx];
    } else {
        return __bfloat162float(ptr[idx]);
    }
}

template <bool kVec>
__global__ void __launch_bounds__(kBlockThreads)
    dflash2_dyn_conv2_pre_bf16_kernel(const __nv_bfloat16* xn, const __nv_bfloat16* base_kernel,
                                      const float* dyn, __nv_bfloat16* out, uint32_t block_size,
                                      uint32_t hidden_size, uint32_t conv_group_size) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    const uint32_t r = blockIdx.x;
    const uint32_t t = r % block_size;
    const uint32_t num_groups = hidden_size / conv_group_size;
    const size_t h_sz = static_cast<size_t>(hidden_size);
    const size_t row_off = static_cast<size_t>(r) * h_sz;
    const float* dyn_row = dyn + (static_cast<size_t>(r) * static_cast<size_t>(4U * num_groups));

    if constexpr (kVec) {
        const uint32_t n_vecs = hidden_size >> 3U;
        const uint32_t vecs_per_group = conv_group_size >> 3U;
        const auto* x_cur = reinterpret_cast<const uint4*>(xn + row_off);
        const auto* x_prev =
            (t > 0U) ? reinterpret_cast<const uint4*>(xn + row_off - h_sz) : nullptr;
        const auto* b0 = reinterpret_cast<const uint4*>(base_kernel);
        const auto* b1 = reinterpret_cast<const uint4*>(base_kernel + h_sz);
        auto* dst = reinterpret_cast<uint4*>(out + row_off);

        for (uint32_t v = threadIdx.x; v < n_vecs; v += static_cast<uint32_t>(kBlockThreads)) {
            const uint32_t g = v / vecs_per_group;
            float4 acc_lo{};
            float4 acc_hi{};
            apply_conv_tap_bf16_u4(b0[v], dyn_row[g], x_cur[v], acc_lo, acc_hi, false);
            if (t > 0U) {
                apply_conv_tap_bf16_u4(b1[v], dyn_row[num_groups + g], x_prev[v], acc_lo, acc_hi,
                                       true);
            }
            dst[v] = pack_f4x2_to_bf16_u4(acc_lo, acc_hi);
        }
    } else {
        const __nv_bfloat16* x_cur = xn + row_off;
        const __nv_bfloat16* x_prev = (t > 0U) ? (xn + row_off - h_sz) : nullptr;
        const __nv_bfloat16* b0 = base_kernel;
        const __nv_bfloat16* b1 = base_kernel + h_sz;
        __nv_bfloat16* dst = out + row_off;

        for (uint32_t c = threadIdx.x; c < hidden_size; c += static_cast<uint32_t>(kBlockThreads)) {
            const uint32_t g = c / conv_group_size;
            float acc = (__bfloat162float(b0[c]) + dyn_row[g]) * __bfloat162float(x_cur[c]);
            if (t > 0U) {
                acc = fmaf(__bfloat162float(b1[c]) + dyn_row[num_groups + g],
                           __bfloat162float(x_prev[c]), acc);
            }
            dst[c] = __float2bfloat16_rn(acc);
        }
    }
}

template <typename SubT, bool kVec>
__global__ void __launch_bounds__(kBlockThreads)
    dflash2_dyn_conv2_post_add_f32_kernel(float* x_res, const SubT* sublayer_out,
                                          const __nv_bfloat16* base_kernel, const float* dyn,
                                          uint32_t block_size, uint32_t hidden_size,
                                          uint32_t conv_group_size) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    const uint32_t r = blockIdx.x;
    const uint32_t t = r % block_size;
    const uint32_t num_groups = hidden_size / conv_group_size;
    const size_t h_sz = static_cast<size_t>(hidden_size);
    const size_t row_off = static_cast<size_t>(r) * h_sz;
    const float* dyn_post = dyn + (static_cast<size_t>(r) * static_cast<size_t>(4U * num_groups)) +
                            static_cast<size_t>(2U * num_groups);
    const SubT* s_cur = sublayer_out + row_off;
    const SubT* s_prev = (t > 0U) ? (sublayer_out + row_off - h_sz) : nullptr;

    if constexpr (kVec) {
        const uint32_t n_vecs = hidden_size >> 3U;
        const uint32_t vecs_per_group = conv_group_size >> 3U;
        const auto* b2 = reinterpret_cast<const uint4*>(base_kernel + (2U * h_sz));
        const auto* b3 = reinterpret_cast<const uint4*>(base_kernel + (3U * h_sz));
        auto* xr = reinterpret_cast<float4*>(x_res + row_off);

        for (uint32_t v = threadIdx.x; v < n_vecs; v += static_cast<uint32_t>(kBlockThreads)) {
            const uint32_t g = v / vecs_per_group;
            float4 acc_lo = xr[v * 2U];
            float4 acc_hi = xr[(v * 2U) + 1U];
            apply_conv_tap_sub8(b2[v], dyn_post[g], s_cur, v, acc_lo, acc_hi);
            if (t > 0U) {
                apply_conv_tap_sub8(b3[v], dyn_post[num_groups + g], s_prev, v, acc_lo, acc_hi);
            }
            xr[v * 2U] = acc_lo;
            xr[(v * 2U) + 1U] = acc_hi;
        }
    } else {
        const __nv_bfloat16* b2 = base_kernel + (2U * h_sz);
        const __nv_bfloat16* b3 = base_kernel + (3U * h_sz);
        float* xr = x_res + row_off;

        for (uint32_t c = threadIdx.x; c < hidden_size; c += static_cast<uint32_t>(kBlockThreads)) {
            const uint32_t g = c / conv_group_size;
            float acc = fmaf(__bfloat162float(b2[c]) + dyn_post[g], load_sub_scalar(s_cur, c),
                             xr[c]);
            if (t > 0U) {
                acc = fmaf(__bfloat162float(b3[c]) + dyn_post[num_groups + g],
                           load_sub_scalar(s_prev, c), acc);
            }
            xr[c] = acc;
        }
    }
}

template <typename SubT, bool kCachedSingleVec, bool kVec, bool kSkipAnchor>
__global__ void __launch_bounds__(kBlockThreads)
    dflash2_dyn_conv2_post_add_rmsnorm_f32_kernel(float* x_res, const SubT* sublayer_out,
                                                  const __nv_bfloat16* base_kernel,
                                                  const float* dyn,
                                                  const __nv_bfloat16* next_norm_w,
                                                  __nv_bfloat16* xn_next, uint32_t block_size,
                                                  uint32_t hidden_size, uint32_t conv_group_size,
                                                  float eps) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    const uint32_t r = blockIdx.x;
    const uint32_t slot = r / block_size;
    const uint32_t t = r - (slot * block_size);
    const uint32_t num_groups = hidden_size / conv_group_size;
    const size_t h_sz = static_cast<size_t>(hidden_size);
    const size_t row_off = static_cast<size_t>(r) * h_sz;
    const float* dyn_post = dyn + (static_cast<size_t>(r) * static_cast<size_t>(4U * num_groups)) +
                            static_cast<size_t>(2U * num_groups);
    const SubT* s_cur = sublayer_out + row_off;
    const SubT* s_prev = (t > 0U) ? (sublayer_out + row_off - h_sz) : nullptr;
    const bool emit_norm = !(kSkipAnchor && (t == 0U));
    const uint32_t norm_t = (t > 0U) ? (t - 1U) : 0U;
    const size_t norm_row =
        kSkipAnchor ? ((static_cast<size_t>(slot) * static_cast<size_t>(block_size - 1U)) +
                       static_cast<size_t>(norm_t))
                    : static_cast<size_t>(r);
    const size_t norm_off = norm_row * h_sz;

    if constexpr (kCachedSingleVec && kVec) {
        const uint32_t n_vecs = hidden_size >> 3U;
        const uint32_t vecs_per_group = conv_group_size >> 3U;
        const uint32_t v = threadIdx.x;
        const bool active = v < n_vecs;

        float4 x_lo{};
        float4 x_hi{};
        float ss = 0.0F;
        if (active) {
            const auto* b2 = reinterpret_cast<const uint4*>(base_kernel + (2U * h_sz));
            const auto* b3 = reinterpret_cast<const uint4*>(base_kernel + (3U * h_sz));
            auto* xr = reinterpret_cast<float4*>(x_res + row_off);

            const uint32_t g = v / vecs_per_group;
            x_lo = xr[v * 2U];
            x_hi = xr[(v * 2U) + 1U];
            apply_conv_tap_sub8(b2[v], dyn_post[g], s_cur, v, x_lo, x_hi);
            if (t > 0U) {
                apply_conv_tap_sub8(b3[v], dyn_post[num_groups + g], s_prev, v, x_lo, x_hi);
            }
            xr[v * 2U] = x_lo;
            xr[(v * 2U) + 1U] = x_hi;
            if (emit_norm) {
                ss = sum_sq_f4(x_lo) + sum_sq_f4(x_hi);
            }
        }
        if (!emit_norm) {
            return;
        }
        const float total_ss = block_sum<kBlockThreads>(ss);
        const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(hidden_size)) + eps);
        if (active) {
            const auto* nw = reinterpret_cast<const uint4*>(next_norm_w);
            auto* dst = reinterpret_cast<uint4*>(xn_next + norm_off);
            dst[v] = norm_scale_direct_u4(x_lo, x_hi, inv_rms, nw[v]);
        }
    } else if constexpr (kVec) {
        const uint32_t n_vecs = hidden_size >> 3U;
        const uint32_t vecs_per_group = conv_group_size >> 3U;
        const auto* b2 = reinterpret_cast<const uint4*>(base_kernel + (2U * h_sz));
        const auto* b3 = reinterpret_cast<const uint4*>(base_kernel + (3U * h_sz));
        auto* xr = reinterpret_cast<float4*>(x_res + row_off);

        float ss = 0.0F;
        for (uint32_t v = threadIdx.x; v < n_vecs; v += static_cast<uint32_t>(kBlockThreads)) {
            const uint32_t g = v / vecs_per_group;
            float4 x_lo = xr[v * 2U];
            float4 x_hi = xr[(v * 2U) + 1U];
            apply_conv_tap_sub8(b2[v], dyn_post[g], s_cur, v, x_lo, x_hi);
            if (t > 0U) {
                apply_conv_tap_sub8(b3[v], dyn_post[num_groups + g], s_prev, v, x_lo, x_hi);
            }
            xr[v * 2U] = x_lo;
            xr[(v * 2U) + 1U] = x_hi;
            if (emit_norm) {
                ss += sum_sq_f4(x_lo) + sum_sq_f4(x_hi);
            }
        }
        if (!emit_norm) {
            return;
        }
        const float total_ss = block_sum<kBlockThreads>(ss);
        const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(hidden_size)) + eps);
        const auto* nw = reinterpret_cast<const uint4*>(next_norm_w);
        auto* dst = reinterpret_cast<uint4*>(xn_next + norm_off);
        for (uint32_t v = threadIdx.x; v < n_vecs; v += static_cast<uint32_t>(kBlockThreads)) {
            dst[v] = norm_scale_direct_u4(xr[v * 2U], xr[(v * 2U) + 1U], inv_rms, nw[v]);
        }
    } else {
        const __nv_bfloat16* b2 = base_kernel + (2U * h_sz);
        const __nv_bfloat16* b3 = base_kernel + (3U * h_sz);
        float* xr = x_res + row_off;

        float ss = 0.0F;
        for (uint32_t c = threadIdx.x; c < hidden_size; c += static_cast<uint32_t>(kBlockThreads)) {
            const uint32_t g = c / conv_group_size;
            float acc = fmaf(__bfloat162float(b2[c]) + dyn_post[g], load_sub_scalar(s_cur, c),
                             xr[c]);
            if (t > 0U) {
                acc = fmaf(__bfloat162float(b3[c]) + dyn_post[num_groups + g],
                           load_sub_scalar(s_prev, c), acc);
            }
            xr[c] = acc;
            if (emit_norm) {
                ss = fmaf(acc, acc, ss);
            }
        }
        if (!emit_norm) {
            return;
        }
        const float total_ss = block_sum<kBlockThreads>(ss);
        const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(hidden_size)) + eps);
        __nv_bfloat16* dst = xn_next + norm_off;
        for (uint32_t c = threadIdx.x; c < hidden_size; c += static_cast<uint32_t>(kBlockThreads)) {
            dst[c] = __float2bfloat16_rn((xr[c] * inv_rms) * __bfloat162float(next_norm_w[c]));
        }
    }
}

// ---- 4. QKV / Context KV norm + 1D NeoX RoPE + circular ring write ------------------------------

__global__ void __launch_bounds__(kDflash2AttnHeadDim)
    dflash2_qkv_norm_rope_ring_write_bf16_kernel(
        const __nv_bfloat16* q_in, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
        const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
        const Dflash2GpuSlotMeta* d_meta, __nv_bfloat16* q_out, __nv_bfloat16* ring_k,
        __nv_bfloat16* ring_v, int64_t q_row_stride, int64_t kv_row_stride,
        int64_t ring_slot_stride_elems, uint32_t block_size, uint32_t num_heads,
        uint32_t num_kv_heads, uint32_t ring_cap, float eps,
        const __grid_constant__ Dflash2RopeFreq128 rope) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    __shared__ float red[4];
    __shared__ float y_sh[kDflash2AttnHeadDim];

    const uint32_t r = blockIdx.x;
    const uint32_t slot = r / block_size;
    const uint32_t t = r - (slot * block_size);
    const uint32_t h = blockIdx.y;
    const uint32_t d = threadIdx.x;
    const uint32_t lane = d & 31U;
    const uint32_t warp = d >> 5U;

    const bool is_q = h < num_heads;
    const uint32_t head = is_q ? h : (h - num_heads);

    const float xv =
        is_q ? __bfloat162float(
                   q_in[(static_cast<int64_t>(r) * q_row_stride) +
                        (static_cast<int64_t>(head) * kDflash2AttnHeadDim) + d])
             : __bfloat162float(
                   k_in[(static_cast<int64_t>(r) * kv_row_stride) +
                        (static_cast<int64_t>(head) * kDflash2AttnHeadDim) + d]);

    const float ws = warp_sum(xv * xv);
    if (lane == 0U) {
        red[warp] = ws;
    }
    __syncthreads();

    const float total_ss = (red[0] + red[1]) + (red[2] + red[3]);
    const float inv_rms =
        1.0F / sqrtf((total_ss * (1.0F / static_cast<float>(kDflash2AttnHeadDim))) + eps);
    const float nw = __bfloat162float(is_q ? q_norm_w[d] : k_norm_w[d]);
    y_sh[d] = (xv * inv_rms) * nw;
    __syncthreads();

    const int32_t pos = d_meta[slot].pos0 + static_cast<int32_t>(t);
    if (pos < 0) {
        return;
    }

    const uint32_t pair = d & (kRopePairs128 - 1U);
    float sin_v = 0.0F;
    float cos_v = 1.0F;
    rope_sincos_f64_phase(pos, rope.inv[pair], sin_v, cos_v);

    float y0 = 0.0F;
    float y1 = 0.0F;
    warp::kernels::rope_rotate_neox_f32(y_sh[pair], y_sh[pair + kRopePairs128], cos_v, sin_v, y0,
                                        y1);
    const float rot = (d < kRopePairs128) ? y0 : y1;

    if (is_q) {
        const size_t q_off =
            (((static_cast<size_t>(r) * static_cast<size_t>(num_heads)) + head) *
             static_cast<size_t>(kDflash2AttnHeadDim)) +
            d;
        q_out[q_off] = __float2bfloat16_rn(rot);
        return;
    }

    const int64_t cell = static_cast<int64_t>(pos) % static_cast<int64_t>(ring_cap);
    const int64_t dst_off =
        (static_cast<int64_t>(slot) * ring_slot_stride_elems) +
        (((cell * static_cast<int64_t>(num_kv_heads)) + static_cast<int64_t>(head)) *
         static_cast<int64_t>(kDflash2AttnHeadDim)) +
        static_cast<int64_t>(d);
    ring_k[dst_off] = __float2bfloat16_rn(rot);
    ring_v[dst_off] = v_in[(static_cast<int64_t>(r) * kv_row_stride) +
                           (static_cast<int64_t>(head) * kDflash2AttnHeadDim) + d];
}

template <bool kUseMeta, bool kGuardByKeep>
__global__ void __launch_bounds__(kDflash2AttnHeadDim)
    dflash2_ctx_kv_norm_rope_ring_write_bf16_kernel(
        const __nv_bfloat16* k_in, const __nv_bfloat16* v_in, const __nv_bfloat16* k_norm_w,
        const Dflash2GpuSlotMeta* d_meta, __nv_bfloat16* ring_k, __nv_bfloat16* ring_v,
        int64_t kv_row_stride, int64_t ring_slot_stride_elems, uint32_t rows_per_slot,
        uint32_t prefill_slot_idx, int32_t prefill_pos0, uint32_t num_kv_heads, uint32_t ring_cap,
        float eps, const __grid_constant__ Dflash2RopeFreq128 rope) {
    warp::kernels::pdl_wait();
    warp::kernels::pdl_launch_dependents();

    __shared__ float red[4];
    __shared__ float y_sh[kDflash2AttnHeadDim];

    const uint32_t r = blockIdx.x;
    const uint32_t head = blockIdx.y;
    const uint32_t d = threadIdx.x;
    const uint32_t lane = d & 31U;
    const uint32_t warp = d >> 5U;

    uint32_t slot = prefill_slot_idx;
    int32_t pos = prefill_pos0 + static_cast<int32_t>(r);
    if constexpr (kUseMeta) {
        slot = r / rows_per_slot;
        const uint32_t t = r - (slot * rows_per_slot);
        const Dflash2GpuSlotMeta meta = d_meta[slot];
        if constexpr (kGuardByKeep) {
            if (static_cast<int32_t>(t) >= meta.keep) {
                return;
            }
        }
        pos = meta.commit_pos0 + static_cast<int32_t>(t);
    }
    if (pos < 0) {
        return;
    }

    const int64_t src_off = (static_cast<int64_t>(r) * kv_row_stride) +
                            (static_cast<int64_t>(head) * kDflash2AttnHeadDim) +
                            static_cast<int64_t>(d);
    const float xv = __bfloat162float(k_in[src_off]);

    const float ws = warp_sum(xv * xv);
    if (lane == 0U) {
        red[warp] = ws;
    }
    __syncthreads();

    const float total_ss = (red[0] + red[1]) + (red[2] + red[3]);
    const float inv_rms =
        1.0F / sqrtf((total_ss * (1.0F / static_cast<float>(kDflash2AttnHeadDim))) + eps);
    y_sh[d] = (xv * inv_rms) * __bfloat162float(k_norm_w[d]);
    __syncthreads();

    const uint32_t pair = d & (kRopePairs128 - 1U);
    float sin_v = 0.0F;
    float cos_v = 1.0F;
    rope_sincos_f64_phase(pos, rope.inv[pair], sin_v, cos_v);

    float y0 = 0.0F;
    float y1 = 0.0F;
    warp::kernels::rope_rotate_neox_f32(y_sh[pair], y_sh[pair + kRopePairs128], cos_v, sin_v, y0,
                                        y1);
    const float rot = (d < kRopePairs128) ? y0 : y1;

    const int64_t cell = static_cast<int64_t>(pos) % static_cast<int64_t>(ring_cap);
    const int64_t dst_off =
        (static_cast<int64_t>(slot) * ring_slot_stride_elems) +
        (((cell * static_cast<int64_t>(num_kv_heads)) + static_cast<int64_t>(head)) *
         static_cast<int64_t>(kDflash2AttnHeadDim)) +
        static_cast<int64_t>(d);
    ring_k[dst_off] = __float2bfloat16_rn(rot);
    ring_v[dst_off] = v_in[src_off];
}

[[nodiscard]] bool validate_conv2_dims(uint32_t num_slots, uint32_t block_size,
                                       uint32_t hidden_size, uint32_t conv_group_size,
                                       uint32_t& total_rows_out) noexcept {
    if (num_slots == 0U || block_size == 0U || hidden_size == 0U || conv_group_size == 0U ||
        (hidden_size % conv_group_size) != 0U) {
        return false;
    }
    const uint64_t total_rows =
        static_cast<uint64_t>(num_slots) * static_cast<uint64_t>(block_size);
    if (total_rows == 0ULL ||
        total_rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return false;
    }
    total_rows_out = static_cast<uint32_t>(total_rows);
    return true;
}

template <typename SubT>
[[nodiscard]] warp_status_t launch_dyn_conv2_post_add(
    float* x_res, const SubT* sublayer_out, const __nv_bfloat16* base_kernel, const float* dyn,
    uint32_t num_slots, uint32_t block_size, uint32_t hidden_size, uint32_t conv_group_size,
    cudaStream_t stream) noexcept {
    uint32_t total_rows = 0U;
    if (x_res == nullptr || sublayer_out == nullptr || base_kernel == nullptr || dyn == nullptr ||
        static_cast<const void*>(x_res) == static_cast<const void*>(sublayer_out) ||
        !validate_conv2_dims(num_slots, block_size, hidden_size, conv_group_size, total_rows)) {
        return WARP_ERR_INVALID_ARG;
    }

    const bool vec_ok = ((hidden_size % 8U) == 0U) && ((conv_group_size % 8U) == 0U) &&
                        is_aligned_16(x_res) && is_aligned_16(sublayer_out) &&
                        is_aligned_16(base_kernel);
    const dim3 grid(total_rows);
    const dim3 block(static_cast<uint32_t>(kBlockThreads));

    if (vec_ok) {
        return warp::kernels::launch_pdl(dflash2_dyn_conv2_post_add_f32_kernel<SubT, true>, grid,
                                         block, 0U, stream, x_res, sublayer_out, base_kernel, dyn,
                                         block_size, hidden_size, conv_group_size);
    }
    return warp::kernels::launch_pdl(dflash2_dyn_conv2_post_add_f32_kernel<SubT, false>, grid,
                                     block, 0U, stream, x_res, sublayer_out, base_kernel, dyn,
                                     block_size, hidden_size, conv_group_size);
}

template <typename SubT>
[[nodiscard]] warp_status_t launch_dyn_conv2_post_add_rmsnorm(
    float* x_res, const SubT* sublayer_out, const __nv_bfloat16* base_kernel, const float* dyn,
    const __nv_bfloat16* next_norm_w, __nv_bfloat16* xn_next, uint32_t num_slots,
    uint32_t block_size, uint32_t hidden_size, uint32_t conv_group_size, float eps,
    bool skip_anchor_row_for_norm, cudaStream_t stream) noexcept {
    uint32_t total_rows = 0U;
    if (x_res == nullptr || sublayer_out == nullptr || base_kernel == nullptr || dyn == nullptr ||
        next_norm_w == nullptr || xn_next == nullptr ||
        static_cast<const void*>(x_res) == static_cast<const void*>(sublayer_out) ||
        static_cast<const void*>(x_res) == static_cast<const void*>(xn_next) ||
        static_cast<const void*>(sublayer_out) == static_cast<const void*>(xn_next) ||
        !std::isfinite(eps) || eps < 0.0F || (skip_anchor_row_for_norm && block_size < 2U) ||
        !validate_conv2_dims(num_slots, block_size, hidden_size, conv_group_size, total_rows)) {
        return WARP_ERR_INVALID_ARG;
    }

    const bool vec_ok = ((hidden_size % 8U) == 0U) && ((conv_group_size % 8U) == 0U) &&
                        is_aligned_16(x_res) && is_aligned_16(sublayer_out) &&
                        is_aligned_16(base_kernel) && is_aligned_16(next_norm_w) &&
                        is_aligned_16(xn_next);
    const bool single_vec = vec_ok && (hidden_size <= static_cast<uint32_t>(kBlockThreads * 8));
    const dim3 grid(total_rows);
    const dim3 block(static_cast<uint32_t>(kBlockThreads));

    if (skip_anchor_row_for_norm) {
        if (single_vec) {
            return warp::kernels::launch_pdl(
                dflash2_dyn_conv2_post_add_rmsnorm_f32_kernel<SubT, true, true, true>, grid, block,
                0U, stream, x_res, sublayer_out, base_kernel, dyn, next_norm_w, xn_next, block_size,
                hidden_size, conv_group_size, eps);
        }
        if (vec_ok) {
            return warp::kernels::launch_pdl(
                dflash2_dyn_conv2_post_add_rmsnorm_f32_kernel<SubT, false, true, true>, grid, block,
                0U, stream, x_res, sublayer_out, base_kernel, dyn, next_norm_w, xn_next, block_size,
                hidden_size, conv_group_size, eps);
        }
        return warp::kernels::launch_pdl(
            dflash2_dyn_conv2_post_add_rmsnorm_f32_kernel<SubT, false, false, true>, grid, block,
            0U, stream, x_res, sublayer_out, base_kernel, dyn, next_norm_w, xn_next, block_size,
            hidden_size, conv_group_size, eps);
    }

    if (single_vec) {
        return warp::kernels::launch_pdl(
            dflash2_dyn_conv2_post_add_rmsnorm_f32_kernel<SubT, true, true, false>, grid, block, 0U,
            stream, x_res, sublayer_out, base_kernel, dyn, next_norm_w, xn_next, block_size,
            hidden_size, conv_group_size, eps);
    }
    if (vec_ok) {
        return warp::kernels::launch_pdl(
            dflash2_dyn_conv2_post_add_rmsnorm_f32_kernel<SubT, false, true, false>, grid, block,
            0U, stream, x_res, sublayer_out, base_kernel, dyn, next_norm_w, xn_next, block_size,
            hidden_size, conv_group_size, eps);
    }
    return warp::kernels::launch_pdl(
        dflash2_dyn_conv2_post_add_rmsnorm_f32_kernel<SubT, false, false, false>, grid, block, 0U,
        stream, x_res, sublayer_out, base_kernel, dyn, next_norm_w, xn_next, block_size,
        hidden_size, conv_group_size, eps);
}

} // namespace

warp_status_t dflash2_pack_tap_bf16(const __nv_bfloat16* tap_lane, __nv_bfloat16* packed_out,
                                    uint32_t num_tap_layers, uint32_t lane_cap,
                                    uint32_t hidden_size, uint32_t row_offset, uint32_t rows,
                                    cudaStream_t stream) noexcept {
    if (tap_lane == nullptr || packed_out == nullptr || tap_lane == packed_out ||
        num_tap_layers == 0U || num_tap_layers > kMaxGridY || lane_cap == 0U ||
        hidden_size == 0U || rows == 0U) {
        return WARP_ERR_INVALID_ARG;
    }

    const bool vec_ok = ((hidden_size % 8U) == 0U) && is_aligned_16(tap_lane) &&
                        is_aligned_16(packed_out);
    const dim3 grid(rows, num_tap_layers);
    const dim3 block(static_cast<uint32_t>(kBlockThreads));

    if (vec_ok) {
        return warp::kernels::launch_pdl(dflash2_pack_tap_bf16_kernel<true>, grid, block, 0U,
                                         stream, tap_lane, packed_out, num_tap_layers, lane_cap,
                                         hidden_size, row_offset);
    }
    return warp::kernels::launch_pdl(dflash2_pack_tap_bf16_kernel<false>, grid, block, 0U, stream,
                                     tap_lane, packed_out, num_tap_layers, lane_cap, hidden_size,
                                     row_offset);
}

warp_status_t dflash2_pack_tap_slots_bf16(const __nv_bfloat16* tap_lane,
                                          const Dflash2GpuSlotMeta* d_meta,
                                          __nv_bfloat16* packed_out, uint32_t num_tap_layers,
                                          uint32_t lane_cap, uint32_t hidden_size,
                                          uint32_t num_slots, uint32_t rows_per_slot,
                                          cudaStream_t stream) noexcept {
    if (tap_lane == nullptr || d_meta == nullptr || packed_out == nullptr ||
        tap_lane == packed_out || num_tap_layers == 0U || num_tap_layers > kMaxGridY ||
        lane_cap == 0U || hidden_size == 0U || num_slots == 0U || rows_per_slot == 0U) {
        return WARP_ERR_INVALID_ARG;
    }

    const uint64_t total_rows =
        static_cast<uint64_t>(num_slots) * static_cast<uint64_t>(rows_per_slot);
    if (total_rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return WARP_ERR_INVALID_ARG;
    }

    const bool vec_ok = ((hidden_size % 8U) == 0U) && is_aligned_16(tap_lane) &&
                        is_aligned_16(packed_out);
    const dim3 grid(static_cast<uint32_t>(total_rows), num_tap_layers);
    const dim3 block(static_cast<uint32_t>(kBlockThreads));

    if (vec_ok) {
        return warp::kernels::launch_pdl(dflash2_pack_tap_slots_bf16_kernel<true>, grid, block, 0U,
                                         stream, tap_lane, d_meta, packed_out, num_tap_layers,
                                         lane_cap, hidden_size, rows_per_slot);
    }
    return warp::kernels::launch_pdl(dflash2_pack_tap_slots_bf16_kernel<false>, grid, block, 0U,
                                     stream, tap_lane, d_meta, packed_out, num_tap_layers, lane_cap,
                                     hidden_size, rows_per_slot);
}

warp_status_t dflash2_build_draft_inputs_f32(
    const __nv_bfloat16* embed_tokens, const __nv_bfloat16* mask_embed,
    const Dflash2GpuSlotMeta* d_meta, float* x_res_out, const __nv_bfloat16* input_norm_w,
    __nv_bfloat16* xn_out, uint32_t num_slots, uint32_t block_size, uint32_t hidden_size,
    uint32_t vocab_size, float eps, cudaStream_t stream) noexcept {
    const bool fuse_norm = (input_norm_w != nullptr) || (xn_out != nullptr);
    if (embed_tokens == nullptr || mask_embed == nullptr || d_meta == nullptr ||
        x_res_out == nullptr || (fuse_norm && (input_norm_w == nullptr || xn_out == nullptr)) ||
        (fuse_norm && (!std::isfinite(eps) || eps < 0.0F)) ||
        (fuse_norm && static_cast<const void*>(x_res_out) == static_cast<const void*>(xn_out)) ||
        num_slots == 0U || num_slots > kMaxGridY || block_size == 0U || hidden_size == 0U ||
        vocab_size == 0U) {
        return WARP_ERR_INVALID_ARG;
    }

    const bool vec_ok = ((hidden_size % 8U) == 0U) && is_aligned_16(embed_tokens) &&
                        is_aligned_16(mask_embed) && is_aligned_16(x_res_out) &&
                        (!fuse_norm || (is_aligned_16(input_norm_w) && is_aligned_16(xn_out)));
    const bool single_vec = vec_ok && (hidden_size <= static_cast<uint32_t>(kBlockThreads * 8));
    const dim3 grid(block_size, num_slots);
    const dim3 block(static_cast<uint32_t>(kBlockThreads));

    if (fuse_norm) {
        if (single_vec) {
            return warp::kernels::launch_pdl(
                dflash2_build_draft_inputs_f32_kernel<true, true, true>, grid, block, 0U, stream,
                embed_tokens, mask_embed, d_meta, x_res_out, input_norm_w, xn_out, block_size,
                hidden_size, vocab_size, eps);
        }
        if (vec_ok) {
            return warp::kernels::launch_pdl(
                dflash2_build_draft_inputs_f32_kernel<false, true, true>, grid, block, 0U, stream,
                embed_tokens, mask_embed, d_meta, x_res_out, input_norm_w, xn_out, block_size,
                hidden_size, vocab_size, eps);
        }
        return warp::kernels::launch_pdl(
            dflash2_build_draft_inputs_f32_kernel<false, false, true>, grid, block, 0U, stream,
            embed_tokens, mask_embed, d_meta, x_res_out, input_norm_w, xn_out, block_size,
            hidden_size, vocab_size, eps);
    }

    if (single_vec) {
        return warp::kernels::launch_pdl(
            dflash2_build_draft_inputs_f32_kernel<true, true, false>, grid, block, 0U, stream,
            embed_tokens, mask_embed, d_meta, x_res_out, nullptr, nullptr, block_size, hidden_size,
            vocab_size, eps);
    }
    if (vec_ok) {
        return warp::kernels::launch_pdl(
            dflash2_build_draft_inputs_f32_kernel<false, true, false>, grid, block, 0U, stream,
            embed_tokens, mask_embed, d_meta, x_res_out, nullptr, nullptr, block_size, hidden_size,
            vocab_size, eps);
    }
    return warp::kernels::launch_pdl(
        dflash2_build_draft_inputs_f32_kernel<false, false, false>, grid, block, 0U, stream,
        embed_tokens, mask_embed, d_meta, x_res_out, nullptr, nullptr, block_size, hidden_size,
        vocab_size, eps);
}

warp_status_t dflash2_dyn_conv2_pre_bf16(const __nv_bfloat16* xn, const __nv_bfloat16* base_kernel,
                                         const float* dyn, __nv_bfloat16* out, uint32_t num_slots,
                                         uint32_t block_size, uint32_t hidden_size,
                                         uint32_t conv_group_size, cudaStream_t stream) noexcept {
    uint32_t total_rows = 0U;
    if (xn == nullptr || base_kernel == nullptr || dyn == nullptr || out == nullptr || xn == out ||
        !validate_conv2_dims(num_slots, block_size, hidden_size, conv_group_size, total_rows)) {
        return WARP_ERR_INVALID_ARG;
    }

    const bool vec_ok = ((hidden_size % 8U) == 0U) && ((conv_group_size % 8U) == 0U) &&
                        is_aligned_16(xn) && is_aligned_16(base_kernel) && is_aligned_16(out);
    const dim3 grid(total_rows);
    const dim3 block(static_cast<uint32_t>(kBlockThreads));

    if (vec_ok) {
        return warp::kernels::launch_pdl(dflash2_dyn_conv2_pre_bf16_kernel<true>, grid, block, 0U,
                                         stream, xn, base_kernel, dyn, out, block_size, hidden_size,
                                         conv_group_size);
    }
    return warp::kernels::launch_pdl(dflash2_dyn_conv2_pre_bf16_kernel<false>, grid, block, 0U,
                                     stream, xn, base_kernel, dyn, out, block_size, hidden_size,
                                     conv_group_size);
}

warp_status_t dflash2_dyn_conv2_post_add_f32(float* x_res, const float* sublayer_out,
                                             const __nv_bfloat16* base_kernel, const float* dyn,
                                             uint32_t num_slots, uint32_t block_size,
                                             uint32_t hidden_size, uint32_t conv_group_size,
                                             cudaStream_t stream) noexcept {
    return launch_dyn_conv2_post_add(x_res, sublayer_out, base_kernel, dyn, num_slots, block_size,
                                     hidden_size, conv_group_size, stream);
}

warp_status_t dflash2_dyn_conv2_post_add_f32_bf16(float* x_res, const __nv_bfloat16* sublayer_out,
                                                  const __nv_bfloat16* base_kernel,
                                                  const float* dyn, uint32_t num_slots,
                                                  uint32_t block_size, uint32_t hidden_size,
                                                  uint32_t conv_group_size,
                                                  cudaStream_t stream) noexcept {
    return launch_dyn_conv2_post_add(x_res, sublayer_out, base_kernel, dyn, num_slots, block_size,
                                     hidden_size, conv_group_size, stream);
}

warp_status_t dflash2_dyn_conv2_post_add_rmsnorm_f32(
    float* x_res, const float* sublayer_out, const __nv_bfloat16* base_kernel, const float* dyn,
    const __nv_bfloat16* next_norm_w, __nv_bfloat16* xn_next, uint32_t num_slots,
    uint32_t block_size, uint32_t hidden_size, uint32_t conv_group_size, float eps,
    bool skip_anchor_row_for_norm, cudaStream_t stream) noexcept {
    return launch_dyn_conv2_post_add_rmsnorm(x_res, sublayer_out, base_kernel, dyn, next_norm_w,
                                             xn_next, num_slots, block_size, hidden_size,
                                             conv_group_size, eps, skip_anchor_row_for_norm,
                                             stream);
}

warp_status_t dflash2_dyn_conv2_post_add_rmsnorm_f32_bf16(
    float* x_res, const __nv_bfloat16* sublayer_out, const __nv_bfloat16* base_kernel,
    const float* dyn, const __nv_bfloat16* next_norm_w, __nv_bfloat16* xn_next, uint32_t num_slots,
    uint32_t block_size, uint32_t hidden_size, uint32_t conv_group_size, float eps,
    bool skip_anchor_row_for_norm, cudaStream_t stream) noexcept {
    return launch_dyn_conv2_post_add_rmsnorm(x_res, sublayer_out, base_kernel, dyn, next_norm_w,
                                             xn_next, num_slots, block_size, hidden_size,
                                             conv_group_size, eps, skip_anchor_row_for_norm,
                                             stream);
}

warp_status_t dflash2_qkv_norm_rope_ring_write_bf16(const Dflash2QkvPrepParams& params,
                                                    cudaStream_t stream) noexcept {
    if (params.q_in == nullptr || params.k_in == nullptr || params.v_in == nullptr ||
        params.q_norm_w == nullptr || params.k_norm_w == nullptr || params.d_meta == nullptr ||
        params.q_out == nullptr || params.ring_k == nullptr || params.ring_v == nullptr ||
        params.num_slots == 0U || params.block_size == 0U || params.num_heads == 0U ||
        params.num_kv_heads == 0U || params.head_dim != kDflash2AttnHeadDim ||
        params.ring_cap == 0U || !std::isfinite(params.rms_norm_eps) ||
        params.rms_norm_eps < 0.0F || !std::isfinite(params.rope_theta) ||
        params.rope_theta <= 0.0F) {
        return WARP_ERR_INVALID_ARG;
    }

    const int64_t min_q_stride =
        static_cast<int64_t>(params.num_heads) * static_cast<int64_t>(kDflash2AttnHeadDim);
    const int64_t min_kv_stride =
        static_cast<int64_t>(params.num_kv_heads) * static_cast<int64_t>(kDflash2AttnHeadDim);
    const int64_t min_ring_stride = static_cast<int64_t>(params.ring_cap) * min_kv_stride;
    const int64_t q_stride = (params.q_row_stride == 0LL) ? min_q_stride : params.q_row_stride;
    const int64_t kv_stride = (params.kv_row_stride == 0LL) ? min_kv_stride : params.kv_row_stride;
    const int64_t ring_stride =
        (params.ring_slot_stride_elems == 0LL) ? min_ring_stride : params.ring_slot_stride_elems;

    if (q_stride < min_q_stride || kv_stride < min_kv_stride || ring_stride < min_ring_stride) {
        return WARP_ERR_INVALID_ARG;
    }

    const uint64_t total_rows =
        static_cast<uint64_t>(params.num_slots) * static_cast<uint64_t>(params.block_size);
    const uint64_t total_heads =
        static_cast<uint64_t>(params.num_heads) + static_cast<uint64_t>(params.num_kv_heads);
    if (total_rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
        total_heads > kMaxGridY) {
        return WARP_ERR_INVALID_ARG;
    }

    const Dflash2RopeFreq128 rope = make_rope_freq_128(params.rope_theta);
    const dim3 grid(static_cast<uint32_t>(total_rows), static_cast<uint32_t>(total_heads));
    const dim3 block(kDflash2AttnHeadDim);
    return warp::kernels::launch_pdl(
        dflash2_qkv_norm_rope_ring_write_bf16_kernel, grid, block, 0U, stream, params.q_in,
        params.k_in, params.v_in, params.q_norm_w, params.k_norm_w, params.d_meta, params.q_out,
        params.ring_k, params.ring_v, q_stride, kv_stride, ring_stride, params.block_size,
        params.num_heads, params.num_kv_heads, params.ring_cap, params.rms_norm_eps, rope);
}

warp_status_t dflash2_ctx_kv_norm_rope_ring_write_bf16(const Dflash2CtxKvWriteParams& params,
                                                       cudaStream_t stream) noexcept {
    if (params.k_in == nullptr || params.v_in == nullptr || params.k_norm_w == nullptr ||
        params.ring_k == nullptr || params.ring_v == nullptr || params.rows_per_slot == 0U ||
        params.num_kv_heads == 0U || params.num_kv_heads > kMaxGridY ||
        params.head_dim != kDflash2AttnHeadDim || params.ring_cap == 0U ||
        !std::isfinite(params.rms_norm_eps) || params.rms_norm_eps < 0.0F ||
        !std::isfinite(params.rope_theta) || params.rope_theta <= 0.0F) {
        return WARP_ERR_INVALID_ARG;
    }

    const bool use_meta = params.d_meta != nullptr;
    if (use_meta && params.num_slots == 0U) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!use_meta && params.prefill_pos0 < 0) {
        return WARP_ERR_INVALID_ARG;
    }

    const int64_t min_kv_stride =
        static_cast<int64_t>(params.num_kv_heads) * static_cast<int64_t>(kDflash2AttnHeadDim);
    const int64_t min_ring_stride = static_cast<int64_t>(params.ring_cap) * min_kv_stride;
    const int64_t kv_stride = (params.kv_row_stride == 0LL) ? min_kv_stride : params.kv_row_stride;
    const int64_t ring_stride =
        (params.ring_slot_stride_elems == 0LL) ? min_ring_stride : params.ring_slot_stride_elems;
    if (kv_stride < min_kv_stride || ring_stride < min_ring_stride) {
        return WARP_ERR_INVALID_ARG;
    }

    const uint64_t total_rows =
        use_meta ? (static_cast<uint64_t>(params.num_slots) *
                    static_cast<uint64_t>(params.rows_per_slot))
                 : static_cast<uint64_t>(params.rows_per_slot);
    if (total_rows == 0ULL || total_rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return WARP_ERR_INVALID_ARG;
    }

    const Dflash2RopeFreq128 rope = make_rope_freq_128(params.rope_theta);
    const dim3 grid(static_cast<uint32_t>(total_rows), params.num_kv_heads);
    const dim3 block(kDflash2AttnHeadDim);

    if (!use_meta) {
        return warp::kernels::launch_pdl(
            dflash2_ctx_kv_norm_rope_ring_write_bf16_kernel<false, false>, grid, block, 0U, stream,
            params.k_in, params.v_in, params.k_norm_w, nullptr, params.ring_k, params.ring_v,
            kv_stride, ring_stride, params.rows_per_slot, params.prefill_slot_idx,
            params.prefill_pos0, params.num_kv_heads, params.ring_cap, params.rms_norm_eps, rope);
    }
    if (params.guard_by_keep) {
        return warp::kernels::launch_pdl(
            dflash2_ctx_kv_norm_rope_ring_write_bf16_kernel<true, true>, grid, block, 0U, stream,
            params.k_in, params.v_in, params.k_norm_w, params.d_meta, params.ring_k, params.ring_v,
            kv_stride, ring_stride, params.rows_per_slot, 0U, 0, params.num_kv_heads,
            params.ring_cap, params.rms_norm_eps, rope);
    }
    return warp::kernels::launch_pdl(
        dflash2_ctx_kv_norm_rope_ring_write_bf16_kernel<true, false>, grid, block, 0U, stream,
        params.k_in, params.v_in, params.k_norm_w, params.d_meta, params.ring_k, params.ring_v,
        kv_stride, ring_stride, params.rows_per_slot, 0U, 0, params.num_kv_heads, params.ring_cap,
        params.rms_norm_eps, rope);
}

} // namespace warp::speculative_dflash2
