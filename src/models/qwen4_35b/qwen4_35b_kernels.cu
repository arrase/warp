#include "qwen4_35b_kernels.cuh"

#include "warp/kernels/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace warp::models::qwen4_35b {
namespace {

inline constexpr int kBlockThreads = 256;
inline constexpr int kWarpsPerBlock = kBlockThreads / 32;

[[nodiscard]] bool is_aligned_ptr(const void* ptr, size_t align) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) % align) == 0U;
}

__device__ __forceinline__ float warp_reduce_sum(float val) noexcept {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFU, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) noexcept {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xFFFFFFFFU, val, offset));
    }
    return val;
}

__device__ __forceinline__ void unpack_bf16_u4(uint4 raw, float4& lo, float4& hi) noexcept {
    const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&raw.z);
    const __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&raw.w);
    const float2 f0 = __bfloat1622float2(b0);
    const float2 f1 = __bfloat1622float2(b1);
    const float2 f2 = __bfloat1622float2(b2);
    const float2 f3 = __bfloat1622float2(b3);
    lo = make_float4(f0.x, f0.y, f1.x, f1.y);
    hi = make_float4(f2.x, f2.y, f3.x, f3.y);
}

__device__ __forceinline__ uint4 pack_f4x2_to_bf16_u4(float4 lo, float4 hi) noexcept {
    const __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(lo.x, lo.y));
    const __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(lo.z, lo.w));
    const __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(hi.x, hi.y));
    const __nv_bfloat162 b3 = __float22bfloat162_rn(make_float2(hi.z, hi.w));
    uint4 out{};
    out.x = *reinterpret_cast<const uint32_t*>(&b0);
    out.y = *reinterpret_cast<const uint32_t*>(&b1);
    out.z = *reinterpret_cast<const uint32_t*>(&b2);
    out.w = *reinterpret_cast<const uint32_t*>(&b3);
    return out;
}

template <bool kVec>
__global__ void __launch_bounds__(kBlockThreads)
    qwen4_embed_gather_bf16_kernel(const __nv_bfloat16* table, const int32_t* token_ids,
                                   __nv_bfloat16* out_bf16, int64_t rows, int hidden_dim,
                                   int64_t vocab_size) {
    warp::kernels::pdl_wait();

    const auto r = static_cast<int64_t>(blockIdx.x);
    if (r < rows) {
        const auto tok = static_cast<int64_t>(token_ids[r]);
        const bool valid = (tok >= 0LL && tok < vocab_size);
        const auto h = static_cast<int64_t>(hidden_dim);
        __nv_bfloat16* const dst = out_bf16 + (r * h);
        const __nv_bfloat16* const src = valid ? (table + (tok * h)) : nullptr;

        if constexpr (kVec) {
            const int n_vecs = hidden_dim / 8;
            auto* const dst_u4 = reinterpret_cast<uint4*>(dst);
            const auto* const src_u4 = valid ? reinterpret_cast<const uint4*>(src) : nullptr;
            const uint4 zero4 = make_uint4(0U, 0U, 0U, 0U);
            for (int v = static_cast<int>(threadIdx.x); v < n_vecs; v += kBlockThreads) {
                dst_u4[v] = valid ? src_u4[v] : zero4;
            }
        } else {
            const __nv_bfloat16 zero = __float2bfloat16_rn(0.0F);
            for (int d = static_cast<int>(threadIdx.x); d < hidden_dim; d += kBlockThreads) {
                dst[d] = valid ? src[d] : zero;
            }
        }
    }

    warp::kernels::pdl_launch_dependents();
}

template <bool kVec>
__global__ void __launch_bounds__(kBlockThreads)
    qwen4_scatter_vision_embeds_bf16_kernel(const __nv_bfloat16* vision_embeds,
                                            __nv_bfloat16* embed_bf16, int32_t dst_row_start,
                                            int64_t src_row_start, int32_t copy_rows,
                                            int hidden_dim) {
    warp::kernels::pdl_wait();

    const auto i = static_cast<int32_t>(blockIdx.x);
    if (i < copy_rows) {
        const auto h = static_cast<int64_t>(hidden_dim);
        const __nv_bfloat16* const src = vision_embeds + ((src_row_start + i) * h);
        __nv_bfloat16* const dst = embed_bf16 + (static_cast<int64_t>(dst_row_start + i) * h);

        if constexpr (kVec) {
            const int n_vecs = hidden_dim / 8;
            const auto* const src_u4 = reinterpret_cast<const uint4*>(src);
            auto* const dst_u4 = reinterpret_cast<uint4*>(dst);
            for (int v = static_cast<int>(threadIdx.x); v < n_vecs; v += kBlockThreads) {
                dst_u4[v] = src_u4[v];
            }
        } else {
            for (int d = static_cast<int>(threadIdx.x); d < hidden_dim; d += kBlockThreads) {
                dst[d] = src[d];
            }
        }
    }

    warp::kernels::pdl_launch_dependents();
}

template <bool kVec>
__global__ void __launch_bounds__(kBlockThreads)
    qwen4_shared_gate_combine_bf16_kernel(const __nv_bfloat16* routed_bf16,
                                          const __nv_bfloat16* mlp_in_bf16,
                                          const __nv_bfloat16* shared_gate_w_bf16,
                                          const __nv_bfloat16* shared_ffn_bf16,
                                          __nv_bfloat16* out_bf16, int64_t rows, int hidden_dim) {
    warp::kernels::pdl_wait();

    __shared__ float s_warp_sums[kWarpsPerBlock];
    __shared__ float s_gate_val;

    const auto r = static_cast<int64_t>(blockIdx.x);
    if (r < rows) {
        const auto h = static_cast<int64_t>(hidden_dim);
        const int64_t row_off = r * h;
        const __nv_bfloat16* const x_row = mlp_in_bf16 + row_off;
        const __nv_bfloat16* const r_row = routed_bf16 + row_off;
        const __nv_bfloat16* const s_row = shared_ffn_bf16 + row_off;
        __nv_bfloat16* const o_row = out_bf16 + row_off;

        float acc = 0.0F;
        if constexpr (kVec) {
            const int n_vecs = hidden_dim / 8;
            const auto* const x_u4 = reinterpret_cast<const uint4*>(x_row);
            const auto* const w_u4 = reinterpret_cast<const uint4*>(shared_gate_w_bf16);
            for (int v = static_cast<int>(threadIdx.x); v < n_vecs; v += kBlockThreads) {
                float4 x_lo{};
                float4 x_hi{};
                float4 w_lo{};
                float4 w_hi{};
                unpack_bf16_u4(x_u4[v], x_lo, x_hi);
                unpack_bf16_u4(w_u4[v], w_lo, w_hi);
                acc = fmaf(x_lo.x, w_lo.x, acc);
                acc = fmaf(x_lo.y, w_lo.y, acc);
                acc = fmaf(x_lo.z, w_lo.z, acc);
                acc = fmaf(x_lo.w, w_lo.w, acc);
                acc = fmaf(x_hi.x, w_hi.x, acc);
                acc = fmaf(x_hi.y, w_hi.y, acc);
                acc = fmaf(x_hi.z, w_hi.z, acc);
                acc = fmaf(x_hi.w, w_hi.w, acc);
            }
        } else {
            for (int d = static_cast<int>(threadIdx.x); d < hidden_dim; d += kBlockThreads) {
                acc =
                    fmaf(__bfloat162float(x_row[d]), __bfloat162float(shared_gate_w_bf16[d]), acc);
            }
        }

        const float warp_sum = warp_reduce_sum(acc);
        const int lane = static_cast<int>(threadIdx.x & 31U);
        const int warp = static_cast<int>(threadIdx.x >> 5U);
        if (lane == 0) {
            s_warp_sums[warp] = warp_sum;
        }
        __syncthreads();

        if (warp == 0) {
            float total = (lane < kWarpsPerBlock) ? s_warp_sums[lane] : 0.0F;
            total = warp_reduce_sum(total);
            if (lane == 0) {
                s_gate_val = 1.0F / (1.0F + expf(-total));
            }
        }
        __syncthreads();

        const float gate = s_gate_val;
        if constexpr (kVec) {
            const int n_vecs = hidden_dim / 8;
            const auto* const r_u4 = reinterpret_cast<const uint4*>(r_row);
            const auto* const s_u4 = reinterpret_cast<const uint4*>(s_row);
            auto* const o_u4 = reinterpret_cast<uint4*>(o_row);
            for (int v = static_cast<int>(threadIdx.x); v < n_vecs; v += kBlockThreads) {
                float4 r_lo{};
                float4 r_hi{};
                float4 s_lo{};
                float4 s_hi{};
                unpack_bf16_u4(r_u4[v], r_lo, r_hi);
                unpack_bf16_u4(s_u4[v], s_lo, s_hi);
                const float4 out_lo =
                    make_float4(fmaf(gate, s_lo.x, r_lo.x), fmaf(gate, s_lo.y, r_lo.y),
                                fmaf(gate, s_lo.z, r_lo.z), fmaf(gate, s_lo.w, r_lo.w));
                const float4 out_hi =
                    make_float4(fmaf(gate, s_hi.x, r_hi.x), fmaf(gate, s_hi.y, r_hi.y),
                                fmaf(gate, s_hi.z, r_hi.z), fmaf(gate, s_hi.w, r_hi.w));
                o_u4[v] = pack_f4x2_to_bf16_u4(out_lo, out_hi);
            }
        } else {
            for (int d = static_cast<int>(threadIdx.x); d < hidden_dim; d += kBlockThreads) {
                const float val =
                    fmaf(gate, __bfloat162float(s_row[d]), __bfloat162float(r_row[d]));
                o_row[d] = __float2bfloat16_rn(val);
            }
        }
    }

    warp::kernels::pdl_launch_dependents();
}

__global__ void __launch_bounds__(kBlockThreads)
    qwen4_fill_prefill_logical_pos_kernel(int32_t* out_pos, int32_t q_offset, int32_t chunk_len) {
    warp::kernels::pdl_wait();

    const auto i =
        static_cast<int32_t>((blockIdx.x * static_cast<uint32_t>(kBlockThreads)) + threadIdx.x);
    if (i < chunk_len) {
        out_pos[i] = q_offset + i;
    }

    warp::kernels::pdl_launch_dependents();
}

__global__ void __launch_bounds__(kBlockThreads)
    qwen4_compute_decode_logical_pos_kernel(const int32_t* kv_lens, int32_t* out_pos,
                                            int32_t total_rows) {
    warp::kernels::pdl_wait();

    const auto r =
        static_cast<int32_t>((blockIdx.x * static_cast<uint32_t>(kBlockThreads)) + threadIdx.x);
    if (r < total_rows) {
        const int32_t len = kv_lens[r];
        out_pos[r] = (len > 0) ? (len - 1) : 0;
    }

    warp::kernels::pdl_launch_dependents();
}

__global__ void __launch_bounds__(kBlockThreads)
    qwen4_act_fp8_per_row_bf16_kernel(const __nv_bfloat16* d_in, uint8_t* d_out_fp8,
                                      float* d_row_scales, float* d_unit_scale, int64_t cols) {
    warp::kernels::pdl_wait();

    const int64_t r = static_cast<int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const __nv_bfloat16* const x_row = d_in + (r * cols);
    uint8_t* const q_row = d_out_fp8 + (r * cols);

    float local_max = 0.0F;
    for (int64_t c = tid; c < cols; c += kBlockThreads) {
        const float v = fabsf(__bfloat162float(x_row[c]));
        if (isfinite(v)) {
            local_max = fmaxf(local_max, v);
        }
    }
    local_max = warp_reduce_max(local_max);
    __shared__ float s_warp_max[kWarpsPerBlock];
    if (lane == 0) {
        s_warp_max[warp] = local_max;
    }
    __syncthreads();

    float row_amax = 0.0F;
    if (warp == 0) {
        const float wv = (lane < kWarpsPerBlock) ? s_warp_max[lane] : 0.0F;
        row_amax = warp_reduce_max(wv);
        if (lane == 0) {
            constexpr float kFp8E4m3Max = 448.0F;
            const float scale = (row_amax > 0.0F) ? __fdiv_rn(row_amax, kFp8E4m3Max) : 1.0F;
            s_warp_max[0] = scale;
            d_row_scales[r] = scale;
            if (r == 0LL && d_unit_scale != nullptr) {
                *d_unit_scale = 1.0F;
            }
        }
    }
    __syncthreads();

    const float scale = s_warp_max[0];
    for (int64_t c = tid; c < cols; c += kBlockThreads) {
        const float v = __fdiv_rn(__bfloat162float(x_row[c]), scale);
        q_row[c] =
            static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
    }

    warp::kernels::pdl_launch_dependents();
}

template <bool kVec4>
__global__ void __launch_bounds__(kBlockThreads)
    qwen4_scale_logits_rows_f32_kernel(float* d_logits, const float* d_row_scales, int64_t cols,
                                       int64_t row_stride) {
    warp::kernels::pdl_wait();

    const int64_t r = static_cast<int64_t>(blockIdx.y);
    const float scale = d_row_scales[r];
    float* const row_ptr = d_logits + (r * row_stride);

    if constexpr (kVec4) {
        const int64_t n_vec = cols >> 2;
        auto* const vec_ptr = reinterpret_cast<float4*>(row_ptr);
        const int64_t start =
            (static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(kBlockThreads)) +
            static_cast<int64_t>(threadIdx.x);
        const int64_t stride =
            static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(kBlockThreads);
        for (int64_t i = start; i < n_vec; i += stride) {
            float4 v = vec_ptr[i];
            v.x *= scale;
            v.y *= scale;
            v.z *= scale;
            v.w *= scale;
            vec_ptr[i] = v;
        }
    } else {
        const int64_t start =
            (static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(kBlockThreads)) +
            static_cast<int64_t>(threadIdx.x);
        const int64_t stride =
            static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(kBlockThreads);
        for (int64_t c = start; c < cols; c += stride) {
            row_ptr[c] *= scale;
        }
    }

    warp::kernels::pdl_launch_dependents();
}

} // namespace

warp_status_t qwen4_embed_gather_bf16(const __nv_bfloat16* table, const int32_t* token_ids,
                                      __nv_bfloat16* out_bf16, int64_t rows, int hidden_dim,
                                      int64_t vocab_size, cudaStream_t stream) noexcept {
    if (table == nullptr || token_ids == nullptr || out_bf16 == nullptr || rows <= 0LL ||
        hidden_dim <= 0 || vocab_size <= 0LL) {
        return WARP_ERR_INVALID_ARG;
    }
    const dim3 grid(static_cast<uint32_t>(rows));
    const dim3 block(kBlockThreads);
    const bool vec_ok =
        ((hidden_dim % 8) == 0) && is_aligned_ptr(table, 16U) && is_aligned_ptr(out_bf16, 16U);
    if (vec_ok) {
        return warp::kernels::launch_pdl(qwen4_embed_gather_bf16_kernel<true>, grid, block, 0U,
                                         stream, table, token_ids, out_bf16, rows, hidden_dim,
                                         vocab_size);
    }
    return warp::kernels::launch_pdl(qwen4_embed_gather_bf16_kernel<false>, grid, block, 0U, stream,
                                     table, token_ids, out_bf16, rows, hidden_dim, vocab_size);
}

warp_status_t qwen4_scatter_vision_embeds_bf16(const __nv_bfloat16* d_vision_embeds,
                                               __nv_bfloat16* d_embed_bf16, int32_t token_offset,
                                               int32_t token_count, size_t embed_row_offset,
                                               int32_t q_offset, int32_t chunk_len, int hidden_dim,
                                               cudaStream_t stream) noexcept {
    if (d_vision_embeds == nullptr || d_embed_bf16 == nullptr || token_count <= 0 ||
        chunk_len <= 0 || hidden_dim <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    const int32_t lo = std::max(token_offset, q_offset);
    const int32_t hi = std::min(token_offset + token_count, q_offset + chunk_len);
    if (lo >= hi) {
        return WARP_OK;
    }
    const int32_t copy_rows = hi - lo;
    const int32_t dst_row_start = lo - q_offset;
    const int64_t src_row_start =
        static_cast<int64_t>(embed_row_offset) + static_cast<int64_t>(lo - token_offset);

    const dim3 grid(static_cast<uint32_t>(copy_rows));
    const dim3 block(kBlockThreads);
    const bool vec_ok = ((hidden_dim % 8) == 0) && is_aligned_ptr(d_vision_embeds, 16U) &&
                        is_aligned_ptr(d_embed_bf16, 16U);
    if (vec_ok) {
        return warp::kernels::launch_pdl(qwen4_scatter_vision_embeds_bf16_kernel<true>, grid, block,
                                         0U, stream, d_vision_embeds, d_embed_bf16, dst_row_start,
                                         src_row_start, copy_rows, hidden_dim);
    }
    return warp::kernels::launch_pdl(qwen4_scatter_vision_embeds_bf16_kernel<false>, grid, block,
                                     0U, stream, d_vision_embeds, d_embed_bf16, dst_row_start,
                                     src_row_start, copy_rows, hidden_dim);
}

warp_status_t qwen4_shared_gate_combine_bf16(const __nv_bfloat16* d_routed_bf16,
                                             const __nv_bfloat16* d_mlp_in_bf16,
                                             const __nv_bfloat16* d_shared_gate_w_bf16,
                                             const __nv_bfloat16* d_shared_ffn_bf16,
                                             __nv_bfloat16* d_out_bf16, int64_t rows,
                                             int hidden_dim, cudaStream_t stream) noexcept {
    if (d_routed_bf16 == nullptr || d_mlp_in_bf16 == nullptr || d_shared_gate_w_bf16 == nullptr ||
        d_shared_ffn_bf16 == nullptr || d_out_bf16 == nullptr || rows <= 0LL || hidden_dim <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    const dim3 grid(static_cast<uint32_t>(rows));
    const dim3 block(kBlockThreads);
    const bool vec_ok = ((hidden_dim % 8) == 0) && is_aligned_ptr(d_routed_bf16, 16U) &&
                        is_aligned_ptr(d_mlp_in_bf16, 16U) &&
                        is_aligned_ptr(d_shared_gate_w_bf16, 16U) &&
                        is_aligned_ptr(d_shared_ffn_bf16, 16U) && is_aligned_ptr(d_out_bf16, 16U);
    if (vec_ok) {
        return warp::kernels::launch_pdl(
            qwen4_shared_gate_combine_bf16_kernel<true>, grid, block, 0U, stream, d_routed_bf16,
            d_mlp_in_bf16, d_shared_gate_w_bf16, d_shared_ffn_bf16, d_out_bf16, rows, hidden_dim);
    }
    return warp::kernels::launch_pdl(qwen4_shared_gate_combine_bf16_kernel<false>, grid, block, 0U,
                                     stream, d_routed_bf16, d_mlp_in_bf16, d_shared_gate_w_bf16,
                                     d_shared_ffn_bf16, d_out_bf16, rows, hidden_dim);
}

warp_status_t qwen4_fill_prefill_logical_pos(int32_t* d_out_pos, int32_t q_offset,
                                             int32_t chunk_len, cudaStream_t stream) noexcept {
    if (d_out_pos == nullptr || q_offset < 0 || chunk_len <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    const auto blocks = static_cast<uint32_t>((chunk_len + kBlockThreads - 1) / kBlockThreads);
    return warp::kernels::launch_pdl(qwen4_fill_prefill_logical_pos_kernel, dim3(blocks),
                                     dim3(kBlockThreads), 0U, stream, d_out_pos, q_offset,
                                     chunk_len);
}

warp_status_t qwen4_compute_decode_logical_pos(const int32_t* d_kv_lens, int32_t* d_out_pos,
                                               int32_t total_rows, cudaStream_t stream) noexcept {
    if (d_kv_lens == nullptr || d_out_pos == nullptr || total_rows <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    const auto blocks = static_cast<uint32_t>((total_rows + kBlockThreads - 1) / kBlockThreads);
    return warp::kernels::launch_pdl(qwen4_compute_decode_logical_pos_kernel, dim3(blocks),
                                     dim3(kBlockThreads), 0U, stream, d_kv_lens, d_out_pos,
                                     total_rows);
}

warp_status_t qwen4_act_fp8_per_row_bf16(const __nv_bfloat16* d_in, uint8_t* d_out_fp8,
                                         float* d_row_scales, float* d_unit_scale, int64_t rows,
                                         int64_t cols, cudaStream_t stream) noexcept {
    if (d_in == nullptr || d_out_fp8 == nullptr || d_row_scales == nullptr || rows <= 0LL ||
        cols <= 0LL) {
        return WARP_ERR_INVALID_ARG;
    }
    return warp::kernels::launch_pdl(qwen4_act_fp8_per_row_bf16_kernel,
                                     dim3(static_cast<uint32_t>(rows)), dim3(kBlockThreads), 0U,
                                     stream, d_in, d_out_fp8, d_row_scales, d_unit_scale, cols);
}

warp_status_t qwen4_scale_logits_rows_f32(float* d_logits, const float* d_row_scales, int64_t rows,
                                          int64_t cols, int64_t row_stride,
                                          cudaStream_t stream) noexcept {
    if (d_logits == nullptr || d_row_scales == nullptr || rows <= 0LL || cols <= 0LL ||
        row_stride < cols) {
        return WARP_ERR_INVALID_ARG;
    }
    const bool vec_ok = ((cols & 3LL) == 0LL) && ((row_stride & 3LL) == 0LL) &&
                        is_aligned_ptr(d_logits, 16U);
    const int64_t work = vec_ok ? (cols >> 2) : cols;
    const auto x_blocks = static_cast<uint32_t>(
        std::min<int64_t>(256LL, (work + kBlockThreads - 1LL) / kBlockThreads));
    const dim3 grid(x_blocks, static_cast<uint32_t>(rows));
    if (vec_ok) {
        return warp::kernels::launch_pdl(qwen4_scale_logits_rows_f32_kernel<true>, grid,
                                         dim3(kBlockThreads), 0U, stream, d_logits, d_row_scales,
                                         cols, row_stride);
    }
    return warp::kernels::launch_pdl(qwen4_scale_logits_rows_f32_kernel<false>, grid,
                                     dim3(kBlockThreads), 0U, stream, d_logits, d_row_scales, cols,
                                     row_stride);
}

} // namespace warp::models::qwen4_35b
