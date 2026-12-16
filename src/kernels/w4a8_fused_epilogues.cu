#include "warp/kernels/int4_gemm.hpp"

#include "warp/kernels/pdl.cuh"
#include "warp/kernels/quantize.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace warp::kernels {
namespace {

inline constexpr int kBlockThreads = 256;
inline constexpr int kWarpSize = 32;
inline constexpr int64_t kGroupsPerBlock = 64LL; // 4 threads per G32 group
inline constexpr int64_t kMaxGridBlocks = 65535LL;
inline constexpr int kCachedMaxHidden = 4096;
inline constexpr int kMaxCachedChunks = 2; // 2 * 8 elements * 256 threads = 4096

struct Float8 {
    float4 lo;
    float4 hi;
};

[[nodiscard]] bool is_aligned_16(const void* ptr) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & 15U) == 0U;
}

[[nodiscard]] bool is_aligned_4(const void* ptr) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & 3U) == 0U;
}

__device__ __forceinline__ float2 bf16x2_bits_to_f32x2(uint32_t bits) noexcept {
    __nv_bfloat162 pair;
    memcpy(&pair, &bits, sizeof(pair));
    return __bfloat1622float2(pair);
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

template <bool kVec>
__device__ __forceinline__ Float8 load_bf16x8(const __nv_bfloat16* ptr) noexcept {
    if constexpr (kVec) {
        const uint4 raw = *reinterpret_cast<const uint4*>(ptr);
        const float2 p0 = bf16x2_bits_to_f32x2(raw.x);
        const float2 p1 = bf16x2_bits_to_f32x2(raw.y);
        const float2 p2 = bf16x2_bits_to_f32x2(raw.z);
        const float2 p3 = bf16x2_bits_to_f32x2(raw.w);
        return {make_float4(p0.x, p0.y, p1.x, p1.y), make_float4(p2.x, p2.y, p3.x, p3.y)};
    }
    return {make_float4(__bfloat162float(ptr[0]), __bfloat162float(ptr[1]),
                        __bfloat162float(ptr[2]), __bfloat162float(ptr[3])),
            make_float4(__bfloat162float(ptr[4]), __bfloat162float(ptr[5]),
                        __bfloat162float(ptr[6]), __bfloat162float(ptr[7]))};
}

template <bool kVec> __device__ __forceinline__ Float8 load_f32x8(const float* ptr) noexcept {
    if constexpr (kVec) {
        return {*reinterpret_cast<const float4*>(ptr), *reinterpret_cast<const float4*>(ptr + 4)};
    }
    return {make_float4(ptr[0], ptr[1], ptr[2], ptr[3]),
            make_float4(ptr[4], ptr[5], ptr[6], ptr[7])};
}

__device__ __forceinline__ int32_t quantize_q8_elem(float v, float d) noexcept {
    if (d == 0.0F) {
        return 0;
    }
    const int32_t q = __float2int_rn(__fdiv_rn(v, d));
    return max(-127, min(127, q));
}

__device__ __forceinline__ uint32_t pack_i8x4(int32_t a, int32_t b, int32_t c, int32_t d) noexcept {
    return (static_cast<uint32_t>(a) & 0xFFU) | ((static_cast<uint32_t>(b) & 0xFFU) << 8U) |
           ((static_cast<uint32_t>(c) & 0xFFU) << 16U) |
           ((static_cast<uint32_t>(d) & 0xFFU) << 24U);
}

template <bool kVec>
__device__ __forceinline__ void store_i8x4(int8_t* dst, uint32_t word) noexcept {
    if constexpr (kVec) {
        *reinterpret_cast<uint32_t*>(dst) = word;
        return;
    }
    dst[0] = static_cast<int8_t>(word & 0xFFU);
    dst[1] = static_cast<int8_t>((word >> 8U) & 0xFFU);
    dst[2] = static_cast<int8_t>((word >> 16U) & 0xFFU);
    dst[3] = static_cast<int8_t>((word >> 24U) & 0xFFU);
}

template <bool kVec>
__device__ __forceinline__ void quantize_and_store_q8_quad(Float8 v, int sub_lane, bool active,
                                                           int8_t* codes_out, float* scales_out,
                                                           int64_t group_idx) noexcept {
    float amax =
        fmaxf(fmaxf(fmaxf(fabsf(v.lo.x), fabsf(v.lo.y)), fmaxf(fabsf(v.lo.z), fabsf(v.lo.w))),
              fmaxf(fmaxf(fabsf(v.hi.x), fabsf(v.hi.y)), fmaxf(fabsf(v.hi.z), fabsf(v.hi.w))));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 2));

    const float d = __fdiv_rn(amax, 127.0F);
    const int32_t q0 = quantize_q8_elem(v.lo.x, d);
    const int32_t q1 = quantize_q8_elem(v.lo.y, d);
    const int32_t q2 = quantize_q8_elem(v.lo.z, d);
    const int32_t q3 = quantize_q8_elem(v.lo.w, d);
    const int32_t q4 = quantize_q8_elem(v.hi.x, d);
    const int32_t q5 = quantize_q8_elem(v.hi.y, d);
    const int32_t q6 = quantize_q8_elem(v.hi.z, d);
    const int32_t q7 = quantize_q8_elem(v.hi.w, d);

    if (active) {
        const uint32_t even_word = pack_i8x4(q0, q2, q4, q6);
        const uint32_t odd_word = pack_i8x4(q1, q3, q5, q7);
        int8_t* group_codes = codes_out + (static_cast<size_t>(group_idx) * 32U);
        const size_t lane_off = static_cast<size_t>(sub_lane) * 4U;
        store_i8x4<kVec>(group_codes + lane_off, even_word);
        store_i8x4<kVec>(group_codes + 16U + lane_off, odd_word);
        if (sub_lane == 0) {
            scales_out[group_idx] = d;
        }
    }
}

__device__ __forceinline__ float sum_sq_f4(float4 v) noexcept {
    return fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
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

template <bool kVec>
__device__ __forceinline__ Float8 scale_norm_f8(Float8 x, float inv_rms,
                                                const __nv_bfloat16* weight,
                                                int elem_off) noexcept {
    Float8 y = {
        make_float4(x.lo.x * inv_rms, x.lo.y * inv_rms, x.lo.z * inv_rms, x.lo.w * inv_rms),
        make_float4(x.hi.x * inv_rms, x.hi.y * inv_rms, x.hi.z * inv_rms, x.hi.w * inv_rms)};
    if (weight != nullptr) {
        const Float8 w = load_bf16x8<kVec>(weight + elem_off);
        y.lo.x *= w.lo.x;
        y.lo.y *= w.lo.y;
        y.lo.z *= w.lo.z;
        y.lo.w *= w.lo.w;
        y.hi.x *= w.hi.x;
        y.hi.y *= w.hi.y;
        y.hi.z *= w.hi.z;
        y.hi.w *= w.hi.w;
    }
    return y;
}

// Gate D(b): Fused GeGLU + G32 even/odd Q8 quantization.
template <bool kVec>
__global__ void __launch_bounds__(kBlockThreads)
    geglu_q8_g32_bf16_kernel(const __nv_bfloat16* gate_up, int8_t* codes_out, float* scales_out,
                             int64_t total_groups, int ffn_dim, int ffn_groups) {
    pdl_wait();

    const int sub_lane = static_cast<int>(threadIdx.x & 3U);
    const int64_t start_group = (static_cast<int64_t>(blockIdx.x) * kGroupsPerBlock) +
                                static_cast<int64_t>(threadIdx.x >> 2U);
    const int64_t group_stride = static_cast<int64_t>(gridDim.x) * kGroupsPerBlock;
    const int64_t padded_groups =
        ((total_groups + kGroupsPerBlock - 1LL) / kGroupsPerBlock) * kGroupsPerBlock;
    const auto ffn = static_cast<size_t>(ffn_dim);

    for (int64_t g = start_group; g < padded_groups; g += group_stride) {
        const bool active = g < total_groups;
        Float8 v{};
        if (active) {
            const int64_t row = g / static_cast<int64_t>(ffn_groups);
            const auto col =
                (static_cast<size_t>(g - (row * static_cast<int64_t>(ffn_groups))) * 32U) +
                (static_cast<size_t>(sub_lane) * 8U);
            const __nv_bfloat16* gate_ptr = gate_up + (static_cast<size_t>(row) * ffn * 2U) + col;
            const Float8 gv = load_bf16x8<kVec>(gate_ptr);
            const Float8 uv = load_bf16x8<kVec>(gate_ptr + ffn);
            v = {make_float4(
                     gelu_pytorch_tanh(gv.lo.x) * uv.lo.x, gelu_pytorch_tanh(gv.lo.y) * uv.lo.y,
                     gelu_pytorch_tanh(gv.lo.z) * uv.lo.z, gelu_pytorch_tanh(gv.lo.w) * uv.lo.w),
                 make_float4(
                     gelu_pytorch_tanh(gv.hi.x) * uv.hi.x, gelu_pytorch_tanh(gv.hi.y) * uv.hi.y,
                     gelu_pytorch_tanh(gv.hi.z) * uv.hi.z, gelu_pytorch_tanh(gv.hi.w) * uv.hi.w)};
        }
        quantize_and_store_q8_quad<kVec>(v, sub_lane, active, codes_out, scales_out, g);
    }

    pdl_launch_dependents();
}

// Gate D(c): Fused FP32 RMSNorm (direct * w) + G32 even/odd Q8 quantization (cached <= 4096).
template <bool kVec>
__global__ void __launch_bounds__(kBlockThreads)
    rmsnorm_q8_g32_f32_cached_kernel(const float* x, const __nv_bfloat16* weight, int8_t* codes_out,
                                     float* scales_out, int hidden_dim, float eps) {
    pdl_wait();

    const auto row = static_cast<int64_t>(blockIdx.x);
    const int n_vecs = hidden_dim / 8;
    const int n_groups = hidden_dim / 32;
    const float* x_row = x + (static_cast<size_t>(row) * static_cast<size_t>(hidden_dim));
    const int sub_lane = static_cast<int>(threadIdx.x & 3U);

    Float8 cache[kMaxCachedChunks];
    float ss = 0.0F;
#pragma unroll
    for (int c = 0; c < kMaxCachedChunks; ++c) {
        const int idx = (c * kBlockThreads) + static_cast<int>(threadIdx.x);
        if (idx < n_vecs) {
            cache[c] = load_f32x8<kVec>(x_row + (idx * 8));
            ss += sum_sq_f4(cache[c].lo) + sum_sq_f4(cache[c].hi);
        } else {
            cache[c] = {};
        }
    }

    const float total_ss = block_sum<kBlockThreads>(ss);
    const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(hidden_dim)) + eps);
    const int64_t row_group_base = row * static_cast<int64_t>(n_groups);

#pragma unroll
    for (int c = 0; c < kMaxCachedChunks; ++c) {
        const int idx = (c * kBlockThreads) + static_cast<int>(threadIdx.x);
        const bool active = idx < n_vecs;
        const Float8 v =
            active ? scale_norm_f8<kVec>(cache[c], inv_rms, weight, idx * 8) : Float8{};
        const int64_t group_idx = row_group_base + static_cast<int64_t>(idx >> 2);
        quantize_and_store_q8_quad<kVec>(v, sub_lane, active, codes_out, scales_out, group_idx);
    }

    pdl_launch_dependents();
}

// Gate D(c): General streaming path for hidden_dim > 4096 (arbitrary hidden_dim % 32 == 0).
template <bool kVec>
__global__ void __launch_bounds__(kBlockThreads)
    rmsnorm_q8_g32_f32_stream_kernel(const float* x, const __nv_bfloat16* weight, int8_t* codes_out,
                                     float* scales_out, int hidden_dim, float eps) {
    pdl_wait();

    const auto row = static_cast<int64_t>(blockIdx.x);
    const int n_vecs = hidden_dim / 8;
    const int n_groups = hidden_dim / 32;
    const int padded_vecs = ((n_vecs + kBlockThreads - 1) / kBlockThreads) * kBlockThreads;
    const float* x_row = x + (static_cast<size_t>(row) * static_cast<size_t>(hidden_dim));
    const int sub_lane = static_cast<int>(threadIdx.x & 3U);

    float ss = 0.0F;
    for (int idx = static_cast<int>(threadIdx.x); idx < n_vecs; idx += kBlockThreads) {
        const Float8 xv = load_f32x8<kVec>(x_row + (idx * 8));
        ss += sum_sq_f4(xv.lo) + sum_sq_f4(xv.hi);
    }

    const float total_ss = block_sum<kBlockThreads>(ss);
    const float inv_rms = 1.0F / sqrtf((total_ss / static_cast<float>(hidden_dim)) + eps);
    const int64_t row_group_base = row * static_cast<int64_t>(n_groups);

    for (int idx = static_cast<int>(threadIdx.x); idx < padded_vecs; idx += kBlockThreads) {
        const bool active = idx < n_vecs;
        Float8 v{};
        if (active) {
            const Float8 xv = load_f32x8<kVec>(x_row + (idx * 8));
            v = scale_norm_f8<kVec>(xv, inv_rms, weight, idx * 8);
        }
        const int64_t group_idx = row_group_base + static_cast<int64_t>(idx >> 2);
        quantize_and_store_q8_quad<kVec>(v, sub_lane, active, codes_out, scales_out, group_idx);
    }

    pdl_launch_dependents();
}

} // namespace

warp_status_t geglu_q8_g32_bf16(const __nv_bfloat16* gate_up, int8_t* codes_out, float* scales_out,
                                int64_t rows, int64_t ffn_dim, cudaStream_t stream) noexcept {
    constexpr int64_t kMaxDim = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    if (gate_up == nullptr || codes_out == nullptr || scales_out == nullptr || rows <= 0LL ||
        ffn_dim <= 0LL || (ffn_dim % kQuantGroupSize) != 0LL || rows > kMaxDim ||
        ffn_dim > kMaxDim) {
        return WARP_ERR_INVALID_ARG;
    }

    const int64_t ffn_groups = ffn_dim / kQuantGroupSize;
    const int64_t total_groups = rows * ffn_groups;
    const int64_t blocks =
        std::min<int64_t>(kMaxGridBlocks, (total_groups + kGroupsPerBlock - 1LL) / kGroupsPerBlock);
    const dim3 grid(static_cast<uint32_t>(blocks));
    const dim3 block(kBlockThreads);

    if (is_aligned_16(gate_up) && is_aligned_4(codes_out)) {
        return launch_pdl(geglu_q8_g32_bf16_kernel<true>, grid, block, 0U, stream, gate_up,
                          codes_out, scales_out, total_groups, static_cast<int>(ffn_dim),
                          static_cast<int>(ffn_groups));
    }
    return launch_pdl(geglu_q8_g32_bf16_kernel<false>, grid, block, 0U, stream, gate_up, codes_out,
                      scales_out, total_groups, static_cast<int>(ffn_dim),
                      static_cast<int>(ffn_groups));
}

warp_status_t rmsnorm_q8_g32_f32(const float* x, const void* weight, WarpElemDType weight_dtype,
                                 int8_t* codes_out, float* scales_out, int64_t rows,
                                 int64_t hidden_dim, float eps, cudaStream_t stream) noexcept {
    constexpr int64_t kMaxDim = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    if (x == nullptr || codes_out == nullptr || scales_out == nullptr || rows <= 0LL ||
        hidden_dim <= 0LL || (hidden_dim % kQuantGroupSize) != 0LL || rows > kMaxDim ||
        hidden_dim > kMaxDim || !std::isfinite(eps) || eps < 0.0F) {
        return WARP_ERR_INVALID_ARG;
    }
    if (weight != nullptr && weight_dtype != WarpElemDType::BF16) {
        return WARP_ERR_INVALID_ARG;
    }

    const auto* w_bf16 = static_cast<const __nv_bfloat16*>(weight);
    const dim3 grid(static_cast<uint32_t>(rows));
    const dim3 block(kBlockThreads);
    const bool vec_ok =
        is_aligned_16(x) && is_aligned_4(codes_out) && (w_bf16 == nullptr || is_aligned_16(w_bf16));

    if (hidden_dim <= kCachedMaxHidden) {
        if (vec_ok) {
            return launch_pdl(rmsnorm_q8_g32_f32_cached_kernel<true>, grid, block, 0U, stream, x,
                              w_bf16, codes_out, scales_out, static_cast<int>(hidden_dim), eps);
        }
        return launch_pdl(rmsnorm_q8_g32_f32_cached_kernel<false>, grid, block, 0U, stream, x,
                          w_bf16, codes_out, scales_out, static_cast<int>(hidden_dim), eps);
    }

    if (vec_ok) {
        return launch_pdl(rmsnorm_q8_g32_f32_stream_kernel<true>, grid, block, 0U, stream, x,
                          w_bf16, codes_out, scales_out, static_cast<int>(hidden_dim), eps);
    }
    return launch_pdl(rmsnorm_q8_g32_f32_stream_kernel<false>, grid, block, 0U, stream, x, w_bf16,
                      codes_out, scales_out, static_cast<int>(hidden_dim), eps);
}

} // namespace warp::kernels
