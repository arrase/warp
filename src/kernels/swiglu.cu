#include "warp/kernels/elementwise.hpp"

#include "warp/kernels/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>

namespace warp::kernels {
namespace {

inline constexpr int kBlockThreads = 256;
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

__device__ __forceinline__ float silu_f32(float g) noexcept {
    if (g >= 0.0F) {
        return __fdiv_rn(g, 1.0F + expf(-g));
    }
    const float e = expf(g);
    return __fdiv_rn(g * e, 1.0F + e);
}

__device__ __forceinline__ uint32_t swiglu_pair(uint32_t g_bits, uint32_t u_bits) noexcept {
    const float2 g = bf16x2_bits_to_f32x2(g_bits);
    const float2 u = bf16x2_bits_to_f32x2(u_bits);
    return f32x2_to_bf16x2_bits(silu_f32(g.x) * u.x, silu_f32(g.y) * u.y);
}

template <bool kFused>
__global__ void __launch_bounds__(kBlockThreads)
    swiglu_bf16_vec_kernel(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out,
                           int ffn_dim) {
    pdl_wait();
    pdl_launch_dependents();

    const auto row = static_cast<size_t>(blockIdx.x);
    const auto ffn = static_cast<size_t>(ffn_dim);
    const int64_t n_vecs = static_cast<int64_t>(ffn_dim) / 8LL;
    const __nv_bfloat16* gate_row = kFused ? (gate + (row * ffn * 2U)) : (gate + (row * ffn));
    const __nv_bfloat16* up_row = kFused ? (gate_row + ffn) : (up + (row * ffn));
    const auto* gate_u4 = reinterpret_cast<const uint4*>(gate_row);
    const auto* up_u4 = reinterpret_cast<const uint4*>(up_row);
    auto* out_u4 = reinterpret_cast<uint4*>(out + (row * ffn));

    const int64_t stride = static_cast<int64_t>(gridDim.y) * kBlockThreads;
    for (int64_t idx = (static_cast<int64_t>(blockIdx.y) * kBlockThreads) + threadIdx.x;
         idx < n_vecs; idx += stride) {
        const uint4 gv = gate_u4[idx];
        const uint4 uv = up_u4[idx];
        out_u4[idx] = make_uint4(swiglu_pair(gv.x, uv.x), swiglu_pair(gv.y, uv.y),
                                 swiglu_pair(gv.z, uv.z), swiglu_pair(gv.w, uv.w));
    }
}

template <bool kFused>
__global__ void __launch_bounds__(kBlockThreads)
    swiglu_bf16_scalar_kernel(const __nv_bfloat16* gate, const __nv_bfloat16* up,
                              __nv_bfloat16* out, int ffn_dim) {
    pdl_wait();
    pdl_launch_dependents();

    const auto row = static_cast<size_t>(blockIdx.x);
    const auto ffn = static_cast<size_t>(ffn_dim);
    const auto ffn_i64 = static_cast<int64_t>(ffn_dim);
    const __nv_bfloat16* gate_row = kFused ? (gate + (row * ffn * 2U)) : (gate + (row * ffn));
    const __nv_bfloat16* up_row = kFused ? (gate_row + ffn) : (up + (row * ffn));
    __nv_bfloat16* out_row = out + (row * ffn);

    const int64_t stride = static_cast<int64_t>(gridDim.y) * kBlockThreads;
    for (int64_t i = (static_cast<int64_t>(blockIdx.y) * kBlockThreads) + threadIdx.x; i < ffn_i64;
         i += stride) {
        const float g = __bfloat162float(gate_row[i]);
        const float u = __bfloat162float(up_row[i]);
        out_row[i] = __float2bfloat16_rn(silu_f32(g) * u);
    }
}

template <bool kFused>
[[nodiscard]] warp_status_t dispatch_swiglu(const __nv_bfloat16* gate, const __nv_bfloat16* up,
                                            __nv_bfloat16* out, int64_t rows, int ffn_dim,
                                            cudaStream_t stream) noexcept {
    const auto ffn_i64 = static_cast<int64_t>(ffn_dim);
    const bool vec_ok = ((ffn_dim % 8) == 0) && is_aligned_16(gate) &&
                        (kFused || is_aligned_16(up)) && is_aligned_16(out);
    if (vec_ok) {
        const int64_t n_vecs = ffn_i64 / 8LL;
        const int64_t num_blocks_y = ((n_vecs - 1LL) / kBlockThreads) + 1LL;
        const auto blocks_y =
            static_cast<uint32_t>(std::min<int64_t>(static_cast<int64_t>(kMaxGridY), num_blocks_y));
        const dim3 grid(static_cast<uint32_t>(rows), blocks_y);
        return launch_pdl(swiglu_bf16_vec_kernel<kFused>, grid, dim3(kBlockThreads), 0U, stream,
                          gate, up, out, ffn_dim);
    }

    const int64_t num_blocks_y = ((ffn_i64 - 1LL) / kBlockThreads) + 1LL;
    const auto blocks_y =
        static_cast<uint32_t>(std::min<int64_t>(static_cast<int64_t>(kMaxGridY), num_blocks_y));
    const dim3 grid(static_cast<uint32_t>(rows), blocks_y);
    return launch_pdl(swiglu_bf16_scalar_kernel<kFused>, grid, dim3(kBlockThreads), 0U, stream,
                      gate, up, out, ffn_dim);
}

} // namespace

warp_status_t swiglu_bf16(const __nv_bfloat16* gate_up, __nv_bfloat16* out, int64_t rows,
                          int ffn_dim, cudaStream_t stream) noexcept {
    if (gate_up == nullptr || out == nullptr || rows <= 0LL ||
        rows > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) || ffn_dim <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    return dispatch_swiglu<true>(gate_up, nullptr, out, rows, ffn_dim, stream);
}

warp_status_t swiglu_bf16(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out,
                          int64_t rows, int ffn_dim, cudaStream_t stream) noexcept {
    if (gate == nullptr || up == nullptr || out == nullptr || rows <= 0LL ||
        rows > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) || ffn_dim <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    return dispatch_swiglu<false>(gate, up, out, rows, ffn_dim, stream);
}

} // namespace warp::kernels
