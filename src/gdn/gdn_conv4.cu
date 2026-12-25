#include "gdn_internal.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace warp::gdn {
namespace {

inline constexpr int kConvThreads = 256;
inline constexpr int kConvTokensPerBlock = 64;

__device__ __forceinline__ int find_seq_for_token(const int32_t* d_cu_seqlens, int num_seqs,
                                                  int tok) noexcept {
    if (d_cu_seqlens == nullptr || num_seqs <= 1) {
        return 0;
    }
    int lo = 0;
    int hi = num_seqs;
    while (lo < hi) {
        const int mid = lo + ((hi - lo) >> 1);
        if (d_cu_seqlens[mid + 1] <= tok) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

__global__ void __launch_bounds__(kConvThreads)
    gdn_conv4_prefill_kernel(const __nv_bfloat16* qkv_in, const __nv_bfloat16* conv_w,
                             __nv_bfloat16* mixed_qkv_out, const float* initial_conv_state,
                             const int32_t* d_cu_seqlens, const int32_t* d_prev_idx,
                             int total_tokens, int num_seqs, int conv_dim) {
    warp::kernels::pdl_wait();

    const int t_start = static_cast<int>(blockIdx.x) * kConvTokensPerBlock;
    const int t_end = min(total_tokens, t_start + kConvTokensPerBlock);
    const int ch = (static_cast<int>(blockIdx.y) * kConvThreads) + static_cast<int>(threadIdx.x);
    if (ch >= conv_dim || t_start >= t_end) {
        warp::kernels::pdl_launch_dependents();
        return;
    }

    const auto w01 = __bfloat1622float2(
        *reinterpret_cast<const __nv_bfloat162*>(conv_w + (static_cast<size_t>(ch) * 4U)));
    const auto w23 = __bfloat1622float2(
        *reinterpret_cast<const __nv_bfloat162*>(conv_w + (static_cast<size_t>(ch) * 4U) + 2U));

    if (d_prev_idx != nullptr) {
        const auto tok_stride = static_cast<size_t>(total_tokens);
        for (int t = t_start; t < t_end; ++t) {
            const int32_t p1 = d_prev_idx[static_cast<size_t>(t)];
            const int32_t p2 = d_prev_idx[tok_stride + static_cast<size_t>(t)];
            const int32_t p3 = d_prev_idx[(2U * tok_stride) + static_cast<size_t>(t)];
            const float v0 =
                (p3 >= 0) ? __bfloat162float(qkv_in[(static_cast<size_t>(p3) * conv_dim) + ch])
                          : 0.0F;
            const float v1 =
                (p2 >= 0) ? __bfloat162float(qkv_in[(static_cast<size_t>(p2) * conv_dim) + ch])
                          : 0.0F;
            const float v2 =
                (p1 >= 0) ? __bfloat162float(qkv_in[(static_cast<size_t>(p1) * conv_dim) + ch])
                          : 0.0F;
            const float x = __bfloat162float(qkv_in[(static_cast<size_t>(t) * conv_dim) + ch]);
            mixed_qkv_out[(static_cast<size_t>(t) * conv_dim) + ch] =
                __float2bfloat16_rn(conv4_silu_f32(v0, v1, v2, x, w01.x, w01.y, w23.x, w23.y));
        }
        warp::kernels::pdl_launch_dependents();
        return;
    }

    int seq_id = find_seq_for_token(d_cu_seqlens, num_seqs, t_start);
    int seq_start = (d_cu_seqlens != nullptr) ? d_cu_seqlens[seq_id] : 0;
    int seq_end = (d_cu_seqlens != nullptr) ? d_cu_seqlens[seq_id + 1] : total_tokens;

    auto load_hist = [&](int s_id, int local_t, int shift) -> float {
        const int src = local_t - shift;
        if (src >= 0) {
            return __bfloat162float(qkv_in[(static_cast<size_t>(seq_start + src) * conv_dim) + ch]);
        }
        if (initial_conv_state != nullptr) {
            const size_t base =
                ((static_cast<size_t>(s_id) * static_cast<size_t>(conv_dim)) + ch) * 3U;
            return initial_conv_state[base + static_cast<size_t>(src + 3)];
        }
        return 0.0F;
    };

    const int init_local = t_start - seq_start;
    float v0 = load_hist(seq_id, init_local, 3);
    float v1 = load_hist(seq_id, init_local, 2);
    float v2 = load_hist(seq_id, init_local, 1);

    for (int t = t_start; t < t_end; ++t) {
        if (t >= seq_end) {
            seq_id = find_seq_for_token(d_cu_seqlens, num_seqs, t);
            seq_start = d_cu_seqlens[seq_id];
            seq_end = d_cu_seqlens[seq_id + 1];
            v0 = load_hist(seq_id, 0, 3);
            v1 = load_hist(seq_id, 0, 2);
            v2 = load_hist(seq_id, 0, 1);
        }
        const float x = __bfloat162float(qkv_in[(static_cast<size_t>(t) * conv_dim) + ch]);
        mixed_qkv_out[(static_cast<size_t>(t) * conv_dim) + ch] =
            __float2bfloat16_rn(conv4_silu_f32(v0, v1, v2, x, w01.x, w01.y, w23.x, w23.y));
        v0 = v1;
        v1 = v2;
        v2 = x;
    }

    warp::kernels::pdl_launch_dependents();
}

__global__ void __launch_bounds__(kConvThreads)
    gdn_conv4_final_state_kernel(const __nv_bfloat16* qkv_in, const float* initial_conv_state,
                                 float* final_conv_state, const int32_t* d_cu_seqlens,
                                 const int32_t* d_prev_idx, int total_tokens, int num_seqs,
                                 int conv_dim) {
    warp::kernels::pdl_wait();

    const int ch = (static_cast<int>(blockIdx.x) * kConvThreads) + static_cast<int>(threadIdx.x);
    const int seq_id = static_cast<int>(blockIdx.y);
    if (ch >= conv_dim || seq_id >= num_seqs) {
        warp::kernels::pdl_launch_dependents();
        return;
    }

    const int seq_start = (d_cu_seqlens != nullptr) ? d_cu_seqlens[seq_id] : 0;
    const int seq_end = (d_cu_seqlens != nullptr) ? d_cu_seqlens[seq_id + 1] : total_tokens;
    const int seg_len = seq_end - seq_start;

    const size_t dst_base =
        ((static_cast<size_t>(seq_id) * static_cast<size_t>(conv_dim)) + ch) * 3U;

    if (d_prev_idx != nullptr) {
        float h0 = 0.0F;
        float h1 = 0.0F;
        float h2 = 0.0F;
        if (seg_len > 0) {
            const int last = seq_end - 1;
            const auto tok_stride = static_cast<size_t>(total_tokens);
            const int32_t p1 = d_prev_idx[static_cast<size_t>(last)];
            const int32_t p2 = d_prev_idx[tok_stride + static_cast<size_t>(last)];
            h2 = __bfloat162float(qkv_in[(static_cast<size_t>(last) * conv_dim) + ch]);
            if (p1 >= 0) {
                h1 = __bfloat162float(qkv_in[(static_cast<size_t>(p1) * conv_dim) + ch]);
            }
            if (p2 >= 0) {
                h0 = __bfloat162float(qkv_in[(static_cast<size_t>(p2) * conv_dim) + ch]);
            }
        }
        final_conv_state[dst_base + 0U] = h0;
        final_conv_state[dst_base + 1U] = h1;
        final_conv_state[dst_base + 2U] = h2;
        warp::kernels::pdl_launch_dependents();
        return;
    }

    float out_taps[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int src = seg_len - 3 + k;
        if (src >= 0) {
            out_taps[k] =
                __bfloat162float(qkv_in[(static_cast<size_t>(seq_start + src) * conv_dim) + ch]);
        } else if (initial_conv_state != nullptr) {
            out_taps[k] = initial_conv_state[dst_base + static_cast<size_t>(src + 3)];
        } else {
            out_taps[k] = 0.0F;
        }
    }
    final_conv_state[dst_base + 0U] = out_taps[0];
    final_conv_state[dst_base + 1U] = out_taps[1];
    final_conv_state[dst_base + 2U] = out_taps[2];

    warp::kernels::pdl_launch_dependents();
}

} // namespace

warp_status_t launch_gdn_conv4_prefill(const GdnConv4PrefillParams& params,
                                       const GdnLayerGeometry& geom, cudaStream_t stream) noexcept {
    const auto ch_blocks = static_cast<uint32_t>((geom.conv_dim + kConvThreads - 1) / kConvThreads);
    const auto tok_blocks = static_cast<uint32_t>((params.total_tokens + kConvTokensPerBlock - 1) /
                                                  kConvTokensPerBlock);

    if (const warp_status_t st = warp::kernels::launch_pdl(
            gdn_conv4_prefill_kernel, dim3(tok_blocks, ch_blocks),
            dim3(static_cast<uint32_t>(kConvThreads)), 0U, stream, params.qkv_in, params.conv_w,
            params.mixed_qkv_out, params.initial_conv_state, params.d_cu_seqlens, params.d_prev_idx,
            params.total_tokens, params.num_seqs, geom.conv_dim);
        st != WARP_OK) {
        return st;
    }

    if (params.final_conv_state != nullptr) {
        return warp::kernels::launch_pdl(
            gdn_conv4_final_state_kernel, dim3(ch_blocks, static_cast<uint32_t>(params.num_seqs)),
            dim3(static_cast<uint32_t>(kConvThreads)), 0U, stream, params.qkv_in,
            params.initial_conv_state, params.final_conv_state, params.d_cu_seqlens,
            params.d_prev_idx, params.total_tokens, params.num_seqs, geom.conv_dim);
    }
    return WARP_OK;
}

} // namespace warp::gdn