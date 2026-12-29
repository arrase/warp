#include "hc_internal.cuh"

#include "warp/hc/hc.hpp"
#include "warp/kernels/pdl.cuh"
#include "warp/kernels/quantize.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

namespace warp::hc {
namespace {

using detail::block_sum;
using detail::compute_tap_row;
using detail::dot8_f4;
using detail::e4m3_to_f32;
using detail::is_aligned;
using detail::kBlockThreads;
using detail::kMaxCachedHidden;
using detail::kMaxGridBlocks;
using detail::kMixUpChunkR;
using detail::kSmallMBlockThreads;
using detail::kSmallMWarps;
using detail::pack_f4x2_to_bf16_u4;
using detail::sigmoid_f32;
using detail::silu_f32;
using detail::sum_sq_f4;
using detail::unpack_bf16_u4;
using detail::unpack_e4m3_u2;
using detail::warp_sum;
using kernels::launch_pdl;
using kernels::pdl_launch_dependents;
using kernels::pdl_wait;

inline constexpr int64_t kDecodeRegimeMaxTokens = 32LL;
inline constexpr size_t kFp8ScaleSlotBytes = kHcScratchAlignBytes;

[[nodiscard]] bool is_supported_mix_precision(CublasLtPrecision precision) noexcept {
    return precision == CublasLtPrecision::BF16 || precision == CublasLtPrecision::FP8;
}

[[nodiscard]] uint32_t capped_token_blocks(int64_t num_tokens) noexcept {
    return static_cast<uint32_t>(std::min<int64_t>(num_tokens, kMaxGridBlocks));
}

template <bool kVec>
__global__ void __launch_bounds__(kBlockThreads)
    hc_init_streams_kernel(const __nv_bfloat16* embed_in, __nv_bfloat16* hyper_out,
                           int64_t num_tokens, uint32_t hc_count, uint32_t hidden_size) {
    pdl_wait();
    pdl_launch_dependents();

    const auto hidden_i64 = static_cast<int64_t>(hidden_size);
    const auto hc_i64 = static_cast<int64_t>(hc_count);
    const int64_t hc_hidden = hc_i64 * hidden_i64;

    if constexpr (kVec) {
        const int64_t n_vecs = hidden_i64 / 8LL;
        for (int64_t t = static_cast<int64_t>(blockIdx.x); t < num_tokens;
             t += static_cast<int64_t>(gridDim.x)) {
            const auto* emb_vec = reinterpret_cast<const uint4*>(embed_in + (t * hidden_i64));
            const int64_t tok_base = t * hc_hidden;
            for (int64_t v = static_cast<int64_t>(threadIdx.x); v < n_vecs; v += kBlockThreads) {
                const uint4 raw = emb_vec[v];
                for (int64_t s = 0LL; s < hc_i64; ++s) {
                    auto* dst_u4 =
                        reinterpret_cast<uint4*>(hyper_out + tok_base + (s * hidden_i64));
                    dst_u4[v] = raw;
                }
            }
        }
    } else {
        for (int64_t t = static_cast<int64_t>(blockIdx.x); t < num_tokens;
             t += static_cast<int64_t>(gridDim.x)) {
            const __nv_bfloat16* emb_row = embed_in + (t * hidden_i64);
            const int64_t tok_base = t * hc_hidden;
            for (int64_t d = static_cast<int64_t>(threadIdx.x); d < hidden_i64;
                 d += kBlockThreads) {
                const __nv_bfloat16 val = emb_row[d];
                for (int64_t s = 0LL; s < hc_i64; ++s) {
                    hyper_out[tok_base + (s * hidden_i64) + d] = val;
                }
            }
        }
    }
}

template <bool kVec>
__global__ void __launch_bounds__(kBlockThreads)
    hc_combine_kernel(const __nv_bfloat16* hyper_in, const __nv_bfloat16* sublayer_out,
                      const float* injection_weights, __nv_bfloat16* hyper_out, int64_t num_tokens,
                      uint32_t hc_count, uint32_t hidden_size) {
    pdl_wait();
    pdl_launch_dependents();

    const auto hidden_i64 = static_cast<int64_t>(hidden_size);
    const auto hc_i64 = static_cast<int64_t>(hc_count);
    const int64_t hc_hidden = hc_i64 * hidden_i64;

    if constexpr (kVec) {
        const int64_t n_vecs = hidden_i64 / 8LL;
        for (int64_t t = static_cast<int64_t>(blockIdx.x); t < num_tokens;
             t += static_cast<int64_t>(gridDim.x)) {
            const auto* sub_u4 = reinterpret_cast<const uint4*>(sublayer_out + (t * hidden_i64));
            const float* inj_row = injection_weights + (t * hc_i64);
            const int64_t tok_base = t * hc_hidden;

            for (int64_t v = static_cast<int64_t>(threadIdx.x); v < n_vecs; v += kBlockThreads) {
                float4 sub_lo{};
                float4 sub_hi{};
                unpack_bf16_u4(sub_u4[v], sub_lo, sub_hi);

                for (int64_t s = 0LL; s < hc_i64; ++s) {
                    const float w = inj_row[s];
                    const int64_t stream_off = tok_base + (s * hidden_i64);
                    const auto* in_u4 = reinterpret_cast<const uint4*>(hyper_in + stream_off);
                    auto* out_u4 = reinterpret_cast<uint4*>(hyper_out + stream_off);
                    float4 h_lo{};
                    float4 h_hi{};
                    unpack_bf16_u4(in_u4[v], h_lo, h_hi);
                    const float4 res_lo =
                        make_float4(fmaf(sub_lo.x, w, h_lo.x), fmaf(sub_lo.y, w, h_lo.y),
                                    fmaf(sub_lo.z, w, h_lo.z), fmaf(sub_lo.w, w, h_lo.w));
                    const float4 res_hi =
                        make_float4(fmaf(sub_hi.x, w, h_hi.x), fmaf(sub_hi.y, w, h_hi.y),
                                    fmaf(sub_hi.z, w, h_hi.z), fmaf(sub_hi.w, w, h_hi.w));
                    out_u4[v] = pack_f4x2_to_bf16_u4(res_lo, res_hi);
                }
            }
        }
    } else {
        for (int64_t t = static_cast<int64_t>(blockIdx.x); t < num_tokens;
             t += static_cast<int64_t>(gridDim.x)) {
            const __nv_bfloat16* sub_row = sublayer_out + (t * hidden_i64);
            const float* inj_row = injection_weights + (t * hc_i64);
            const int64_t tok_base = t * hc_hidden;

            for (int64_t d = static_cast<int64_t>(threadIdx.x); d < hidden_i64;
                 d += kBlockThreads) {
                const float sv = __bfloat162float(sub_row[d]);
                for (int64_t s = 0LL; s < hc_i64; ++s) {
                    const float w = inj_row[s];
                    const int64_t idx = tok_base + (s * hidden_i64) + d;
                    const float hv = __bfloat162float(hyper_in[idx]);
                    hyper_out[idx] = __float2bfloat16_rn(fmaf(sv, w, hv));
                }
            }
        }
    }
}

__device__ __forceinline__ uint4 norm_and_scale_one_plus_w(float4 lo, float4 hi, float inv_rms,
                                                           uint4 nw_raw) noexcept {
    float4 nw_lo{};
    float4 nw_hi{};
    unpack_bf16_u4(nw_raw, nw_lo, nw_hi);
    const float4 out_lo =
        make_float4(lo.x * inv_rms * (1.0F + nw_lo.x), lo.y * inv_rms * (1.0F + nw_lo.y),
                    lo.z * inv_rms * (1.0F + nw_lo.z), lo.w * inv_rms * (1.0F + nw_lo.w));
    const float4 out_hi =
        make_float4(hi.x * inv_rms * (1.0F + nw_hi.x), hi.y * inv_rms * (1.0F + nw_hi.y),
                    hi.z * inv_rms * (1.0F + nw_hi.z), hi.w * inv_rms * (1.0F + nw_hi.w));
    return pack_f4x2_to_bf16_u4(out_lo, out_hi);
}

// Grouped (1 + w) RMSNorm over [T, hc_count, hidden_size] BF16 with optional fused DelayedCombine
// (updates hyper_out in-place or out-of-place in ONE pass) and optional fused block_inject_weight
// projection (2 * sigmoid((normed @ W_inj^T) / hc_count)).
template <bool kCombine, bool kWithInject, bool kCachedSingleVec, bool kVec>
__global__ void __launch_bounds__(kBlockThreads)
    hc_rmsnorm_inject_kernel(const __nv_bfloat16* hyper_in, const __nv_bfloat16* prev_sublayer_out,
                             const float* prev_injection_weights, __nv_bfloat16* hyper_out,
                             const __nv_bfloat16* norm_weight,
                             const __nv_bfloat16* block_inject_weight, __nv_bfloat16* hyper_normed,
                             float* injection_weights_out, int64_t num_tokens, uint32_t hc_count,
                             uint32_t hidden_size, float eps) {
    pdl_wait();
    pdl_launch_dependents();

    const auto hidden_i64 = static_cast<int64_t>(hidden_size);
    const auto hc_i64 = static_cast<int64_t>(hc_count);
    const int64_t hc_hidden = hc_i64 * hidden_i64;
    const float inv_hidden = 1.0F / static_cast<float>(hidden_size);
    const float inv_hc = 1.0F / static_cast<float>(hc_count);

    for (int64_t t = static_cast<int64_t>(blockIdx.x); t < num_tokens;
         t += static_cast<int64_t>(gridDim.x)) {
        const int64_t tok_base = t * hc_hidden;
        float inj_acc[kHcMaxStreams] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};

        if constexpr (kCachedSingleVec && kVec) {
            const int64_t n_vecs = hidden_i64 / 8LL;
            const int64_t v = static_cast<int64_t>(threadIdx.x);
            const bool active = v < n_vecs;

            float4 prev_lo{};
            float4 prev_hi{};
            if constexpr (kCombine) {
                if (active) {
                    const auto* prev_u4 =
                        reinterpret_cast<const uint4*>(prev_sublayer_out + (t * hidden_i64));
                    unpack_bf16_u4(prev_u4[v], prev_lo, prev_hi);
                }
            }

            for (int64_t in_s = 0LL; in_s < hc_i64; ++in_s) {
                const int64_t stream_off = tok_base + (in_s * hidden_i64);
                float4 lo{};
                float4 hi{};
                if (active) {
                    const auto* in_u4 = reinterpret_cast<const uint4*>(hyper_in + stream_off);
                    unpack_bf16_u4(in_u4[v], lo, hi);

                    if constexpr (kCombine) {
                        const float pw = prev_injection_weights[(t * hc_i64) + in_s];
                        lo = make_float4(fmaf(prev_lo.x, pw, lo.x), fmaf(prev_lo.y, pw, lo.y),
                                         fmaf(prev_lo.z, pw, lo.z), fmaf(prev_lo.w, pw, lo.w));
                        hi = make_float4(fmaf(prev_hi.x, pw, hi.x), fmaf(prev_hi.y, pw, hi.y),
                                         fmaf(prev_hi.z, pw, hi.z), fmaf(prev_hi.w, pw, hi.w));
                        const uint4 h_u4 = pack_f4x2_to_bf16_u4(lo, hi);
                        auto* out_u4 = reinterpret_cast<uint4*>(hyper_out + stream_off);
                        out_u4[v] = h_u4;
                        // Round-trip through BF16 so fused combine matches hc_combine + hc_mix.
                        unpack_bf16_u4(h_u4, lo, hi);
                    }
                }

                const float local_ss = active ? (sum_sq_f4(lo) + sum_sq_f4(hi)) : 0.0F;
                const float total_ss = block_sum<kBlockThreads>(local_ss);
                const float inv_rms = 1.0F / sqrtf((total_ss * inv_hidden) + eps);

                if (active) {
                    const auto* nw_u4 =
                        reinterpret_cast<const uint4*>(norm_weight + (in_s * hidden_i64));
                    const uint4 normed_u4 = norm_and_scale_one_plus_w(lo, hi, inv_rms, nw_u4[v]);
                    auto* dst_u4 = reinterpret_cast<uint4*>(hyper_normed + stream_off);
                    dst_u4[v] = normed_u4;

                    if constexpr (kWithInject) {
                        float4 n_lo{};
                        float4 n_hi{};
                        unpack_bf16_u4(normed_u4, n_lo, n_hi);
#pragma unroll
                        for (uint32_t out_s = 0U; out_s < kHcMaxStreams; ++out_s) {
                            if (out_s < hc_count) {
                                const auto* wi_u4 = reinterpret_cast<const uint4*>(
                                    block_inject_weight +
                                    (static_cast<int64_t>(out_s) * hc_hidden) +
                                    (in_s * hidden_i64));
                                float4 w_lo{};
                                float4 w_hi{};
                                unpack_bf16_u4(wi_u4[v], w_lo, w_hi);
                                inj_acc[out_s] += dot8_f4(n_lo, n_hi, w_lo, w_hi);
                            }
                        }
                    }
                }
            }
        } else if constexpr (kVec) {
            const int64_t n_vecs = hidden_i64 / 8LL;
            const auto* prev_u4 =
                kCombine ? reinterpret_cast<const uint4*>(prev_sublayer_out + (t * hidden_i64))
                         : nullptr;

            for (int64_t in_s = 0LL; in_s < hc_i64; ++in_s) {
                const int64_t stream_off = tok_base + (in_s * hidden_i64);
                const float pw = kCombine ? prev_injection_weights[(t * hc_i64) + in_s] : 0.0F;
                float local_ss = 0.0F;

                for (int64_t v = static_cast<int64_t>(threadIdx.x); v < n_vecs;
                     v += kBlockThreads) {
                    const auto* in_u4 = reinterpret_cast<const uint4*>(hyper_in + stream_off);
                    float4 lo{};
                    float4 hi{};
                    unpack_bf16_u4(in_u4[v], lo, hi);

                    if constexpr (kCombine) {
                        float4 prev_lo{};
                        float4 prev_hi{};
                        unpack_bf16_u4(prev_u4[v], prev_lo, prev_hi);
                        lo = make_float4(fmaf(prev_lo.x, pw, lo.x), fmaf(prev_lo.y, pw, lo.y),
                                         fmaf(prev_lo.z, pw, lo.z), fmaf(prev_lo.w, pw, lo.w));
                        hi = make_float4(fmaf(prev_hi.x, pw, hi.x), fmaf(prev_hi.y, pw, hi.y),
                                         fmaf(prev_hi.z, pw, hi.z), fmaf(prev_hi.w, pw, hi.w));
                        const uint4 h_u4 = pack_f4x2_to_bf16_u4(lo, hi);
                        auto* out_u4 = reinterpret_cast<uint4*>(hyper_out + stream_off);
                        out_u4[v] = h_u4;
                        unpack_bf16_u4(h_u4, lo, hi);
                    }
                    local_ss += sum_sq_f4(lo) + sum_sq_f4(hi);
                }

                const float total_ss = block_sum<kBlockThreads>(local_ss);
                const float inv_rms = 1.0F / sqrtf((total_ss * inv_hidden) + eps);
                const __nv_bfloat16* h_src = kCombine ? hyper_out : hyper_in;
                const auto* nw_u4 =
                    reinterpret_cast<const uint4*>(norm_weight + (in_s * hidden_i64));
                auto* dst_u4 = reinterpret_cast<uint4*>(hyper_normed + stream_off);

                for (int64_t v = static_cast<int64_t>(threadIdx.x); v < n_vecs;
                     v += kBlockThreads) {
                    const auto* src_u4 = reinterpret_cast<const uint4*>(h_src + stream_off);
                    float4 lo{};
                    float4 hi{};
                    unpack_bf16_u4(src_u4[v], lo, hi);

                    const uint4 normed_u4 = norm_and_scale_one_plus_w(lo, hi, inv_rms, nw_u4[v]);
                    dst_u4[v] = normed_u4;

                    if constexpr (kWithInject) {
                        float4 n_lo{};
                        float4 n_hi{};
                        unpack_bf16_u4(normed_u4, n_lo, n_hi);
#pragma unroll
                        for (uint32_t out_s = 0U; out_s < kHcMaxStreams; ++out_s) {
                            if (out_s < hc_count) {
                                const auto* wi_u4 = reinterpret_cast<const uint4*>(
                                    block_inject_weight +
                                    (static_cast<int64_t>(out_s) * hc_hidden) +
                                    (in_s * hidden_i64));
                                float4 w_lo{};
                                float4 w_hi{};
                                unpack_bf16_u4(wi_u4[v], w_lo, w_hi);
                                inj_acc[out_s] += dot8_f4(n_lo, n_hi, w_lo, w_hi);
                            }
                        }
                    }
                }
            }
        } else {
            const __nv_bfloat16* prev_row =
                kCombine ? (prev_sublayer_out + (t * hidden_i64)) : nullptr;
            for (int64_t in_s = 0LL; in_s < hc_i64; ++in_s) {
                const int64_t stream_off = tok_base + (in_s * hidden_i64);
                const float pw = kCombine ? prev_injection_weights[(t * hc_i64) + in_s] : 0.0F;
                float local_ss = 0.0F;

                for (int64_t d = static_cast<int64_t>(threadIdx.x); d < hidden_i64;
                     d += kBlockThreads) {
                    const int64_t idx = stream_off + d;
                    float val = __bfloat162float(hyper_in[idx]);
                    if constexpr (kCombine) {
                        val = fmaf(__bfloat162float(prev_row[d]), pw, val);
                        const __nv_bfloat16 bv = __float2bfloat16_rn(val);
                        hyper_out[idx] = bv;
                        val = __bfloat162float(bv);
                    }
                    local_ss = fmaf(val, val, local_ss);
                }

                const float total_ss = block_sum<kBlockThreads>(local_ss);
                const float inv_rms = 1.0F / sqrtf((total_ss * inv_hidden) + eps);
                const __nv_bfloat16* h_src = kCombine ? hyper_out : hyper_in;

                for (int64_t d = static_cast<int64_t>(threadIdx.x); d < hidden_i64;
                     d += kBlockThreads) {
                    const int64_t idx = stream_off + d;
                    const float val = __bfloat162float(h_src[idx]);
                    const float w = __bfloat162float(norm_weight[(in_s * hidden_i64) + d]);
                    const __nv_bfloat16 n_bf16 = __float2bfloat16_rn(val * inv_rms * (1.0F + w));
                    hyper_normed[idx] = n_bf16;

                    if constexpr (kWithInject) {
                        const float nf = __bfloat162float(n_bf16);
#pragma unroll
                        for (uint32_t out_s = 0U; out_s < kHcMaxStreams; ++out_s) {
                            if (out_s < hc_count) {
                                const float wi = __bfloat162float(
                                    block_inject_weight[(static_cast<int64_t>(out_s) * hc_hidden) +
                                                        (in_s * hidden_i64) + d]);
                                inj_acc[out_s] = fmaf(nf, wi, inj_acc[out_s]);
                            }
                        }
                    }
                }
            }
        }

        if constexpr (kWithInject) {
#pragma unroll
            for (uint32_t out_s = 0U; out_s < kHcMaxStreams; ++out_s) {
                if (out_s < hc_count) {
                    const float total_inj = block_sum<kBlockThreads>(inj_acc[out_s]);
                    if (threadIdx.x == 0U) {
                        injection_weights_out[(t * hc_i64) + static_cast<int64_t>(out_s)] =
                            2.0F * sigmoid_f32(total_inj * inv_hc);
                    }
                }
            }
        }
    }
}

// FusedSmallM (T <= 4): input_mix_weight_down [hc_lowrank, hc_hidden] with fused / hc_count + SiLU.
// Reads each weight row ONCE across up to kTileM tokens (BF16 or FP8 W8A16).
template <CublasLtPrecision kPrec, int kTileM>
__global__ void __launch_bounds__(kSmallMBlockThreads)
    hc_mix_down_small_m_kernel(const __nv_bfloat16* normed, const void* w_down,
                               const void* w_down_scales, __nv_bfloat16* mix_down_out,
                               int64_t num_tokens, uint32_t hc_count, uint32_t hc_hidden,
                               uint32_t hc_lowrank) {
    pdl_wait();

    const uint32_t r = blockIdx.x;
    const int64_t m_base = static_cast<int64_t>(blockIdx.y) * static_cast<int64_t>(kTileM);
    const int m_count = static_cast<int>(min(static_cast<int64_t>(kTileM), num_tokens - m_base));
    if (r >= hc_lowrank || m_count <= 0) {
        pdl_launch_dependents();
        return;
    }

    const auto k_i64 = static_cast<int64_t>(hc_hidden);
    const int64_t k_vecs = k_i64 / 8LL;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float acc[kTileM];
#pragma unroll
    for (int tm = 0; tm < kTileM; ++tm) {
        acc[tm] = 0.0F;
    }

    if constexpr (kPrec == CublasLtPrecision::BF16) {
        const auto* w_row = reinterpret_cast<const uint4*>(
            static_cast<const __nv_bfloat16*>(w_down) + (static_cast<int64_t>(r) * k_i64));
        for (int64_t kv = static_cast<int64_t>(tid); kv < k_vecs; kv += kSmallMBlockThreads) {
            float4 w_lo{};
            float4 w_hi{};
            unpack_bf16_u4(w_row[kv], w_lo, w_hi);
#pragma unroll
            for (int tm = 0; tm < kTileM; ++tm) {
                if (tm < m_count) {
                    const auto* x_row = reinterpret_cast<const uint4*>(
                        normed + ((m_base + static_cast<int64_t>(tm)) * k_i64));
                    float4 x_lo{};
                    float4 x_hi{};
                    unpack_bf16_u4(x_row[kv], x_lo, x_hi);
                    acc[tm] += dot8_f4(w_lo, w_hi, x_lo, x_hi);
                }
            }
        }
    } else {
        const auto* w_row = reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(w_down) +
                                                           (static_cast<int64_t>(r) * k_i64));
        for (int64_t kv = static_cast<int64_t>(tid); kv < k_vecs; kv += kSmallMBlockThreads) {
            float4 w_lo{};
            float4 w_hi{};
            unpack_e4m3_u2(w_row[kv], w_lo, w_hi);
#pragma unroll
            for (int tm = 0; tm < kTileM; ++tm) {
                if (tm < m_count) {
                    const auto* x_row = reinterpret_cast<const uint4*>(
                        normed + ((m_base + static_cast<int64_t>(tm)) * k_i64));
                    float4 x_lo{};
                    float4 x_hi{};
                    unpack_bf16_u4(x_row[kv], x_lo, x_hi);
                    acc[tm] += dot8_f4(w_lo, w_hi, x_lo, x_hi);
                }
            }
        }
    }

    __shared__ float warp_partials[kSmallMWarps][kTileM];
#pragma unroll
    for (int tm = 0; tm < kTileM; ++tm) {
        const float wsum = warp_sum(acc[tm]);
        if (lane == 0) {
            warp_partials[warp][tm] = wsum;
        }
    }
    __syncthreads();

    pdl_launch_dependents();

    if (tid < m_count) {
        float total = 0.0F;
#pragma unroll
        for (int w = 0; w < kSmallMWarps; ++w) {
            total += warp_partials[w][tid];
        }
        if constexpr (kPrec == CublasLtPrecision::FP8) {
            if (w_down_scales != nullptr) {
                total *= *static_cast<const float*>(w_down_scales);
            }
        }
        const float scaled = total / static_cast<float>(hc_count);
        const int64_t out_idx =
            ((m_base + static_cast<int64_t>(tid)) * static_cast<int64_t>(hc_lowrank)) +
            static_cast<int64_t>(r);
        mix_down_out[out_idx] = __float2bfloat16_rn(silu_f32(scaled));
    }
}

// FusedSmallM (T <= 4): input_mix_weight_up [hc_hidden, hc_lowrank] + sigmoid + weighted mean
// collapse across streams + zero-cost LayerTapBuffer write (zero HBM materialization of mix_up).
template <CublasLtPrecision kPrec, int kTileM, bool kVecR>
__global__ void __launch_bounds__(kSmallMBlockThreads)
    hc_mix_up_collapse_small_m_kernel(const __nv_bfloat16* mix_down, const void* w_up,
                                      const void* w_up_scales, const __nv_bfloat16* normed,
                                      __nv_bfloat16* block_input_out, __nv_bfloat16* tap_lane_base,
                                      uint32_t tap_lane_capacity, uint32_t tap_write_pos,
                                      int64_t num_tokens, uint32_t hc_count, uint32_t hidden_size,
                                      uint32_t hc_lowrank) {
    pdl_wait();

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t d =
        (blockIdx.x * static_cast<uint32_t>(kSmallMWarps)) + static_cast<uint32_t>(warp);
    const int64_t m_base = static_cast<int64_t>(blockIdx.y) * static_cast<int64_t>(kTileM);
    const int m_count = static_cast<int>(min(static_cast<int64_t>(kTileM), num_tokens - m_base));
    if (m_count <= 0) {
        pdl_launch_dependents();
        return;
    }

    const bool valid_d = d < hidden_size;
    const auto r_i64 = static_cast<int64_t>(hc_lowrank);
    const auto hidden_i64 = static_cast<int64_t>(hidden_size);
    const auto hc_i64 = static_cast<int64_t>(hc_count);
    const int64_t hc_hidden = hc_i64 * hidden_i64;
    const float inv_hc = 1.0F / static_cast<float>(hc_count);
    const float fp8_scale = (kPrec == CublasLtPrecision::FP8 && w_up_scales != nullptr)
                                ? *static_cast<const float*>(w_up_scales)
                                : 1.0F;

    __shared__ __align__(16) __nv_bfloat16 s_mix_down[kTileM][kMixUpChunkR];
    __shared__ float s_sum_out[kSmallMWarps][kTileM];

    if (lane == 0) {
#pragma unroll
        for (int tm = 0; tm < kTileM; ++tm) {
            s_sum_out[warp][tm] = 0.0F;
        }
    }

    auto load_mix_down_chunk = [&](uint32_t r_base, uint32_t chunk_len) {
        const uint32_t total = static_cast<uint32_t>(m_count) * chunk_len;
        for (uint32_t idx = static_cast<uint32_t>(tid); idx < total; idx += kSmallMBlockThreads) {
            const uint32_t tm = idx / chunk_len;
            const uint32_t col = idx - (tm * chunk_len);
            s_mix_down[tm][col] = mix_down[((m_base + static_cast<int64_t>(tm)) * r_i64) +
                                           static_cast<int64_t>(r_base + col)];
        }
    };

    const bool single_chunk = hc_lowrank <= static_cast<uint32_t>(kMixUpChunkR);
    if (single_chunk) {
        load_mix_down_chunk(0U, hc_lowrank);
        __syncthreads();
    }

    for (uint32_t s = 0U; s < hc_count; ++s) {
        float dot_acc[kTileM];
#pragma unroll
        for (int tm = 0; tm < kTileM; ++tm) {
            dot_acc[tm] = 0.0F;
        }
        const uint64_t w_row_idx = (static_cast<uint64_t>(s) * static_cast<uint64_t>(hidden_size)) +
                                   static_cast<uint64_t>(d);

        for (uint32_t r_base = 0U; r_base < hc_lowrank;
             r_base += static_cast<uint32_t>(kMixUpChunkR)) {
            const uint32_t chunk_len =
                min(static_cast<uint32_t>(kMixUpChunkR), hc_lowrank - r_base);
            if (!single_chunk) {
                load_mix_down_chunk(r_base, chunk_len);
                __syncthreads();
            }

            if (valid_d) {
                if constexpr (kVecR) {
                    const uint32_t n_vecs = chunk_len >> 3U;
                    if constexpr (kPrec == CublasLtPrecision::BF16) {
                        const auto* w_row = reinterpret_cast<const uint4*>(
                            static_cast<const __nv_bfloat16*>(w_up) +
                            (static_cast<int64_t>(w_row_idx) * r_i64) +
                            static_cast<int64_t>(r_base));
                        for (uint32_t v = static_cast<uint32_t>(lane); v < n_vecs; v += 32U) {
                            float4 w_lo{};
                            float4 w_hi{};
                            unpack_bf16_u4(w_row[v], w_lo, w_hi);
#pragma unroll
                            for (int tm = 0; tm < kTileM; ++tm) {
                                if (tm < m_count) {
                                    const auto* x_u4 =
                                        reinterpret_cast<const uint4*>(s_mix_down[tm]);
                                    float4 x_lo{};
                                    float4 x_hi{};
                                    unpack_bf16_u4(x_u4[v], x_lo, x_hi);
                                    dot_acc[tm] += dot8_f4(w_lo, w_hi, x_lo, x_hi);
                                }
                            }
                        }
                    } else {
                        const auto* w_row = reinterpret_cast<const uint2*>(
                            static_cast<const uint8_t*>(w_up) +
                            (static_cast<int64_t>(w_row_idx) * r_i64) +
                            static_cast<int64_t>(r_base));
                        for (uint32_t v = static_cast<uint32_t>(lane); v < n_vecs; v += 32U) {
                            float4 w_lo{};
                            float4 w_hi{};
                            unpack_e4m3_u2(w_row[v], w_lo, w_hi);
#pragma unroll
                            for (int tm = 0; tm < kTileM; ++tm) {
                                if (tm < m_count) {
                                    const auto* x_u4 =
                                        reinterpret_cast<const uint4*>(s_mix_down[tm]);
                                    float4 x_lo{};
                                    float4 x_hi{};
                                    unpack_bf16_u4(x_u4[v], x_lo, x_hi);
                                    dot_acc[tm] += dot8_f4(w_lo, w_hi, x_lo, x_hi);
                                }
                            }
                        }
                    }
                } else {
                    for (uint32_t c = static_cast<uint32_t>(lane); c < chunk_len; c += 32U) {
                        const int64_t w_off = (static_cast<int64_t>(w_row_idx) * r_i64) +
                                              static_cast<int64_t>(r_base + c);
                        float wv = 0.0F;
                        if constexpr (kPrec == CublasLtPrecision::BF16) {
                            wv = __bfloat162float(static_cast<const __nv_bfloat16*>(w_up)[w_off]);
                        } else {
                            wv = e4m3_to_f32(static_cast<const uint8_t*>(w_up)[w_off]);
                        }
#pragma unroll
                        for (int tm = 0; tm < kTileM; ++tm) {
                            if (tm < m_count) {
                                dot_acc[tm] =
                                    fmaf(wv, __bfloat162float(s_mix_down[tm][c]), dot_acc[tm]);
                            }
                        }
                    }
                }
            }

            if (!single_chunk) {
                __syncthreads();
            }
        }

#pragma unroll
        for (int tm = 0; tm < kTileM; ++tm) {
            const float total_dot = warp_sum(dot_acc[tm]);
            if (lane == 0 && valid_d && tm < m_count) {
                const float u =
                    (kPrec == CublasLtPrecision::FP8) ? (total_dot * fp8_scale) : total_dot;
                const float g = sigmoid_f32(u);
                const int64_t t = m_base + static_cast<int64_t>(tm);
                const int64_t n_idx = (t * hc_hidden) + (static_cast<int64_t>(s) * hidden_i64) +
                                      static_cast<int64_t>(d);
                s_sum_out[warp][tm] = fmaf(g, __bfloat162float(normed[n_idx]), s_sum_out[warp][tm]);
            }
        }
    }

    pdl_launch_dependents();

    if (lane == 0 && valid_d) {
#pragma unroll
        for (int tm = 0; tm < kTileM; ++tm) {
            if (tm < m_count) {
                const int64_t t = m_base + static_cast<int64_t>(tm);
                const __nv_bfloat16 out_bf16 = __float2bfloat16_rn(s_sum_out[warp][tm] * inv_hc);
                block_input_out[(t * hidden_i64) + static_cast<int64_t>(d)] = out_bf16;
                if (tap_lane_base != nullptr) {
                    const uint64_t tap_row =
                        compute_tap_row(static_cast<uint64_t>(t), tap_write_pos, tap_lane_capacity);
                    tap_lane_base[(tap_row * static_cast<uint64_t>(hidden_size)) +
                                  static_cast<uint64_t>(d)] = out_bf16;
                }
            }
        }
    }
}

template <bool kVec>
__global__ void __launch_bounds__(kBlockThreads)
    hc_silu_inplace_bf16_kernel(__nv_bfloat16* data, int64_t n_items) {
    pdl_wait();
    pdl_launch_dependents();

    const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(kBlockThreads);
    const int64_t start = (static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(kBlockThreads)) +
                          static_cast<int64_t>(threadIdx.x);

    if constexpr (kVec) {
        auto* vec = reinterpret_cast<uint4*>(data);
        for (int64_t i = start; i < n_items; i += stride) {
            float4 lo{};
            float4 hi{};
            unpack_bf16_u4(vec[i], lo, hi);
            lo = make_float4(silu_f32(lo.x), silu_f32(lo.y), silu_f32(lo.z), silu_f32(lo.w));
            hi = make_float4(silu_f32(hi.x), silu_f32(hi.y), silu_f32(hi.z), silu_f32(hi.w));
            vec[i] = pack_f4x2_to_bf16_u4(lo, hi);
        }
    } else {
        for (int64_t i = start; i < n_items; i += stride) {
            data[i] = __float2bfloat16_rn(silu_f32(__bfloat162float(data[i])));
        }
    }
}

// Fused sigmoid(mix_up) * normed stream-mean collapse + optional zero-cost LayerTapBuffer write.
template <bool kVec>
__global__ void __launch_bounds__(kBlockThreads)
    hc_mix_up_collapse_bf16_kernel(const __nv_bfloat16* mix_up, const __nv_bfloat16* normed,
                                   __nv_bfloat16* block_input_out, __nv_bfloat16* tap_lane_base,
                                   uint32_t tap_lane_capacity, uint32_t tap_write_pos,
                                   int64_t num_tokens, uint32_t hc_count, uint32_t hidden_size) {
    pdl_wait();
    pdl_launch_dependents();

    const auto hidden_i64 = static_cast<int64_t>(hidden_size);
    const auto hc_i64 = static_cast<int64_t>(hc_count);
    const int64_t hc_hidden = hc_i64 * hidden_i64;
    const float inv_hc = 1.0F / static_cast<float>(hc_count);

    if constexpr (kVec) {
        const int64_t n_vecs = hidden_i64 / 8LL;
        for (int64_t t = static_cast<int64_t>(blockIdx.x); t < num_tokens;
             t += static_cast<int64_t>(gridDim.x)) {
            const int64_t tok_base = t * hc_hidden;
            auto* out_u4 = reinterpret_cast<uint4*>(block_input_out + (t * hidden_i64));
            uint4* tap_u4 = nullptr;
            if (tap_lane_base != nullptr) {
                const uint64_t tap_row =
                    compute_tap_row(static_cast<uint64_t>(t), tap_write_pos, tap_lane_capacity);
                tap_u4 = reinterpret_cast<uint4*>(tap_lane_base +
                                                  (tap_row * static_cast<uint64_t>(hidden_size)));
            }

            for (int64_t v = static_cast<int64_t>(threadIdx.x); v < n_vecs; v += kBlockThreads) {
                float4 acc_lo = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
                float4 acc_hi = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
                for (int64_t s = 0LL; s < hc_i64; ++s) {
                    const int64_t stream_off = tok_base + (s * hidden_i64);
                    const auto* mu_u4 = reinterpret_cast<const uint4*>(mix_up + stream_off);
                    const auto* nm_u4 = reinterpret_cast<const uint4*>(normed + stream_off);
                    float4 m_lo{};
                    float4 m_hi{};
                    float4 n_lo{};
                    float4 n_hi{};
                    unpack_bf16_u4(mu_u4[v], m_lo, m_hi);
                    unpack_bf16_u4(nm_u4[v], n_lo, n_hi);
                    acc_lo.x = fmaf(sigmoid_f32(m_lo.x), n_lo.x, acc_lo.x);
                    acc_lo.y = fmaf(sigmoid_f32(m_lo.y), n_lo.y, acc_lo.y);
                    acc_lo.z = fmaf(sigmoid_f32(m_lo.z), n_lo.z, acc_lo.z);
                    acc_lo.w = fmaf(sigmoid_f32(m_lo.w), n_lo.w, acc_lo.w);
                    acc_hi.x = fmaf(sigmoid_f32(m_hi.x), n_hi.x, acc_hi.x);
                    acc_hi.y = fmaf(sigmoid_f32(m_hi.y), n_hi.y, acc_hi.y);
                    acc_hi.z = fmaf(sigmoid_f32(m_hi.z), n_hi.z, acc_hi.z);
                    acc_hi.w = fmaf(sigmoid_f32(m_hi.w), n_hi.w, acc_hi.w);
                }
                acc_lo = make_float4(acc_lo.x * inv_hc, acc_lo.y * inv_hc, acc_lo.z * inv_hc,
                                     acc_lo.w * inv_hc);
                acc_hi = make_float4(acc_hi.x * inv_hc, acc_hi.y * inv_hc, acc_hi.z * inv_hc,
                                     acc_hi.w * inv_hc);
                const uint4 packed = pack_f4x2_to_bf16_u4(acc_lo, acc_hi);
                out_u4[v] = packed;
                if (tap_u4 != nullptr) {
                    tap_u4[v] = packed;
                }
            }
        }
    } else {
        for (int64_t t = static_cast<int64_t>(blockIdx.x); t < num_tokens;
             t += static_cast<int64_t>(gridDim.x)) {
            const int64_t tok_base = t * hc_hidden;
            __nv_bfloat16* out_row = block_input_out + (t * hidden_i64);
            __nv_bfloat16* tap_row_ptr = nullptr;
            if (tap_lane_base != nullptr) {
                const uint64_t tap_row =
                    compute_tap_row(static_cast<uint64_t>(t), tap_write_pos, tap_lane_capacity);
                tap_row_ptr = tap_lane_base + (tap_row * static_cast<uint64_t>(hidden_size));
            }

            for (int64_t d = static_cast<int64_t>(threadIdx.x); d < hidden_i64;
                 d += kBlockThreads) {
                float acc = 0.0F;
                for (int64_t s = 0LL; s < hc_i64; ++s) {
                    const int64_t idx = tok_base + (s * hidden_i64) + d;
                    acc = fmaf(sigmoid_f32(__bfloat162float(mix_up[idx])),
                               __bfloat162float(normed[idx]), acc);
                }
                const __nv_bfloat16 out_bf16 = __float2bfloat16_rn(acc * inv_hc);
                out_row[d] = out_bf16;
                if (tap_row_ptr != nullptr) {
                    tap_row_ptr[d] = out_bf16;
                }
            }
        }
    }
}

template <bool kCombine, bool kWithInject>
[[nodiscard]] warp_status_t
launch_rmsnorm_inject(const __nv_bfloat16* hyper_in, const __nv_bfloat16* prev_sublayer_out,
                      const float* prev_injection_weights, __nv_bfloat16* hyper_out,
                      const __nv_bfloat16* norm_weight, const __nv_bfloat16* block_inject_weight,
                      __nv_bfloat16* hyper_normed, float* injection_weights_out, int64_t num_tokens,
                      const HcConfig& cfg, cudaStream_t stream) noexcept {
    const bool vec_ok =
        is_aligned(hyper_in, 16U) && is_aligned(norm_weight, 16U) &&
        is_aligned(hyper_normed, 16U) &&
        (!kCombine || (is_aligned(prev_sublayer_out, 16U) && is_aligned(hyper_out, 16U))) &&
        (!kWithInject || is_aligned(block_inject_weight, 16U));
    const dim3 grid(capped_token_blocks(num_tokens));
    const dim3 block(kBlockThreads);

    if (vec_ok && cfg.hidden_size <= kMaxCachedHidden) {
        return launch_pdl(hc_rmsnorm_inject_kernel<kCombine, kWithInject, true, true>, grid, block,
                          0U, stream, hyper_in, prev_sublayer_out, prev_injection_weights,
                          hyper_out, norm_weight, block_inject_weight, hyper_normed,
                          injection_weights_out, num_tokens, cfg.hc_count, cfg.hidden_size,
                          cfg.rms_norm_eps);
    }
    if (vec_ok) {
        return launch_pdl(hc_rmsnorm_inject_kernel<kCombine, kWithInject, false, true>, grid, block,
                          0U, stream, hyper_in, prev_sublayer_out, prev_injection_weights,
                          hyper_out, norm_weight, block_inject_weight, hyper_normed,
                          injection_weights_out, num_tokens, cfg.hc_count, cfg.hidden_size,
                          cfg.rms_norm_eps);
    }
    return launch_pdl(hc_rmsnorm_inject_kernel<kCombine, kWithInject, false, false>, grid, block,
                      0U, stream, hyper_in, prev_sublayer_out, prev_injection_weights, hyper_out,
                      norm_weight, block_inject_weight, hyper_normed, injection_weights_out,
                      num_tokens, cfg.hc_count, cfg.hidden_size, cfg.rms_norm_eps);
}

[[nodiscard]] warp_status_t
dispatch_rmsnorm_inject(const __nv_bfloat16* hyper_in, const __nv_bfloat16* prev_sublayer_out,
                        const float* prev_injection_weights, __nv_bfloat16* hyper_out,
                        const __nv_bfloat16* norm_weight, const __nv_bfloat16* block_inject_weight,
                        __nv_bfloat16* hyper_normed, float* injection_weights_out,
                        int64_t num_tokens, const HcConfig& cfg, bool do_combine, bool do_inject,
                        cudaStream_t stream) noexcept {
    if (do_combine && do_inject) {
        return launch_rmsnorm_inject<true, true>(
            hyper_in, prev_sublayer_out, prev_injection_weights, hyper_out, norm_weight,
            block_inject_weight, hyper_normed, injection_weights_out, num_tokens, cfg, stream);
    }
    if (do_combine) {
        return launch_rmsnorm_inject<true, false>(
            hyper_in, prev_sublayer_out, prev_injection_weights, hyper_out, norm_weight,
            block_inject_weight, hyper_normed, injection_weights_out, num_tokens, cfg, stream);
    }
    if (do_inject) {
        return launch_rmsnorm_inject<false, true>(
            hyper_in, prev_sublayer_out, prev_injection_weights, hyper_out, norm_weight,
            block_inject_weight, hyper_normed, injection_weights_out, num_tokens, cfg, stream);
    }
    return launch_rmsnorm_inject<false, false>(
        hyper_in, prev_sublayer_out, prev_injection_weights, hyper_out, norm_weight,
        block_inject_weight, hyper_normed, injection_weights_out, num_tokens, cfg, stream);
}

template <CublasLtPrecision kPrec, int kTileM>
[[nodiscard]] warp_status_t
launch_small_m_pair(const __nv_bfloat16* normed, __nv_bfloat16* mix_down, const HcWeights& weights,
                    __nv_bfloat16* block_input_out, __nv_bfloat16* tap_lane_base,
                    uint32_t tap_lane_capacity, uint32_t tap_write_pos, int64_t num_tokens,
                    const HcConfig& cfg, cudaStream_t stream) noexcept {
    const uint32_t hc_hidden = cfg.hc_count * cfg.hidden_size;
    const auto tile_y = static_cast<uint32_t>((num_tokens + static_cast<int64_t>(kTileM) - 1LL) /
                                              static_cast<int64_t>(kTileM));
    const dim3 down_grid(cfg.hc_lowrank, tile_y);
    const dim3 block(kSmallMBlockThreads);

    if (const warp_status_t st =
            launch_pdl(hc_mix_down_small_m_kernel<kPrec, kTileM>, down_grid, block, 0U, stream,
                       normed, weights.input_mix_weight_down, weights.input_mix_weight_down_scales,
                       mix_down, num_tokens, cfg.hc_count, hc_hidden, cfg.hc_lowrank);
        st != WARP_OK) {
        return st;
    }

    const uint32_t up_grid_x = (cfg.hidden_size + static_cast<uint32_t>(kSmallMWarps) - 1U) /
                               static_cast<uint32_t>(kSmallMWarps);
    const dim3 up_grid(up_grid_x, tile_y);
    const bool vec_r =
        ((cfg.hc_lowrank & 7U) == 0U) &&
        ((kPrec == CublasLtPrecision::BF16) ? is_aligned(weights.input_mix_weight_up, 16U)
                                            : is_aligned(weights.input_mix_weight_up, 8U));
    if (vec_r) {
        return launch_pdl(hc_mix_up_collapse_small_m_kernel<kPrec, kTileM, true>, up_grid, block,
                          0U, stream, mix_down, weights.input_mix_weight_up,
                          weights.input_mix_weight_up_scales, normed, block_input_out,
                          tap_lane_base, tap_lane_capacity, tap_write_pos, num_tokens, cfg.hc_count,
                          cfg.hidden_size, cfg.hc_lowrank);
    }
    return launch_pdl(hc_mix_up_collapse_small_m_kernel<kPrec, kTileM, false>, up_grid, block, 0U,
                      stream, mix_down, weights.input_mix_weight_up,
                      weights.input_mix_weight_up_scales, normed, block_input_out, tap_lane_base,
                      tap_lane_capacity, tap_write_pos, num_tokens, cfg.hc_count, cfg.hidden_size,
                      cfg.hc_lowrank);
}

template <CublasLtPrecision kPrec>
[[nodiscard]] warp_status_t dispatch_small_m_tile(
    const __nv_bfloat16* normed, __nv_bfloat16* mix_down, const HcWeights& weights,
    __nv_bfloat16* block_input_out, __nv_bfloat16* tap_lane_base, uint32_t tap_lane_capacity,
    uint32_t tap_write_pos, int64_t num_tokens, const HcConfig& cfg, cudaStream_t stream) noexcept {
    if (num_tokens == 1LL) {
        return launch_small_m_pair<kPrec, 1>(normed, mix_down, weights, block_input_out,
                                             tap_lane_base, tap_lane_capacity, tap_write_pos,
                                             num_tokens, cfg, stream);
    }
    if (num_tokens == 2LL) {
        return launch_small_m_pair<kPrec, 2>(normed, mix_down, weights, block_input_out,
                                             tap_lane_base, tap_lane_capacity, tap_write_pos,
                                             num_tokens, cfg, stream);
    }
    return launch_small_m_pair<kPrec, 4>(normed, mix_down, weights, block_input_out, tap_lane_base,
                                         tap_lane_capacity, tap_write_pos, num_tokens, cfg, stream);
}

[[nodiscard]] warp_status_t
resolve_hc_cublaslt_key(const CublasLtExecutor& executor, const CublasLtPipelineState& pipeline,
                        CublasLtPrecision precision, uint64_t n, uint64_t k, int64_t num_tokens,
                        CublasLtAlgoKey& key_out, CublasLtAlgoEntry& entry_out) noexcept {
    const CublasLtRegime primary =
        (num_tokens <= kDecodeRegimeMaxTokens) ? CublasLtRegime::Decode : CublasLtRegime::Prefill;
    const CublasLtRegime alternate =
        (primary == CublasLtRegime::Decode) ? CublasLtRegime::Prefill : CublasLtRegime::Decode;

    const auto try_regime = [&](CublasLtRegime regime) noexcept -> bool {
        const CublasLtAlgoKey candidate{
            .precision = precision,
            .n = n,
            .k = k,
            .regime = regime,
            .output_dtype = CublasLtOutputDtype::BF16,
            .output_layout = CublasLtOutputLayout::RowMajor,
            .pointer_mode = CublasLtPointerMode::Host,
            .sm_count_target = pipeline.sm_count_target(),
        };
        const std::optional<CublasLtAlgoEntry> found = executor.cache().find(candidate);
        if (!found.has_value()) {
            return false;
        }
        key_out = candidate;
        entry_out = *found;
        return true;
    };

    if (try_regime(primary) || try_regime(alternate)) {
        return WARP_OK;
    }
    return WARP_ERR_INVALID_ARG;
}

[[nodiscard]] warp_status_t
run_hc_cublaslt_linear(const CublasLtExecutor& executor, CublasLtPipelineState& pipeline,
                       const CublasLtAlgoKey& key, const __nv_bfloat16* act_bf16,
                       const void* weight, const void* weight_scales, __nv_bfloat16* out_bf16,
                       std::byte* quant_act, std::byte* quant_scales, size_t quant_scales_bytes,
                       int64_t num_tokens, float alpha, cudaStream_t stream) noexcept {
    const std::byte* gemm_act = reinterpret_cast<const std::byte*>(act_bf16);
    const std::byte* gemm_act_scales = nullptr;

    if (key.precision == CublasLtPrecision::FP8) {
        auto* codes_out = reinterpret_cast<uint8_t*>(quant_act);
        auto* scale_out = reinterpret_cast<float*>(quant_scales);
        if (const warp_status_t q_st = kernels::act_fp8_bf16(
                act_bf16, codes_out, scale_out, num_tokens, static_cast<int64_t>(key.k),
                quant_scales + kFp8ScaleSlotBytes, quant_scales_bytes - kFp8ScaleSlotBytes, stream,
                0.0F);
            q_st != WARP_OK) {
            return q_st;
        }
        gemm_act = quant_act;
        gemm_act_scales = quant_scales;
    }

    const CublasLtOperands ops{
        .m = static_cast<uint64_t>(num_tokens),
        .weight = static_cast<const std::byte*>(weight),
        .activation = gemm_act,
        .output = reinterpret_cast<std::byte*>(out_bf16),
        .residual = nullptr,
        .weight_scales = static_cast<const std::byte*>(weight_scales),
        .activation_scales = gemm_act_scales,
        .alpha = alpha,
        .beta = 0.0F,
    };
    return executor.execute(pipeline, key, ops, stream);
}

[[nodiscard]] warp_status_t validate_common_mix_weights(const HcWeights& weights,
                                                        bool require_inject) noexcept {
    if (weights.norm_weight == nullptr || weights.input_mix_weight_down == nullptr ||
        weights.input_mix_weight_up == nullptr ||
        !is_aligned(weights.norm_weight, alignof(__nv_bfloat16))) {
        return WARP_ERR_INVALID_ARG;
    }
    if (require_inject && (weights.block_inject_weight == nullptr ||
                           !is_aligned(weights.block_inject_weight, alignof(__nv_bfloat16)))) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!is_supported_mix_precision(weights.mix_proj_precision)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (weights.mix_proj_precision == CublasLtPrecision::BF16) {
        if (weights.input_mix_weight_down_scales != nullptr ||
            weights.input_mix_weight_up_scales != nullptr) {
            return WARP_ERR_INVALID_ARG;
        }
        if (!is_aligned(weights.input_mix_weight_down, alignof(__nv_bfloat16)) ||
            !is_aligned(weights.input_mix_weight_up, alignof(__nv_bfloat16))) {
            return WARP_ERR_INVALID_ARG;
        }
    } else {
        if ((weights.input_mix_weight_down_scales != nullptr &&
             !is_aligned(weights.input_mix_weight_down_scales, alignof(float))) ||
            (weights.input_mix_weight_up_scales != nullptr &&
             !is_aligned(weights.input_mix_weight_up_scales, alignof(float)))) {
            return WARP_ERR_INVALID_ARG;
        }
    }
    return WARP_OK;
}

[[nodiscard]] warp_status_t
execute_hc_pipeline(const __nv_bfloat16* hyper_in, const __nv_bfloat16* prev_sublayer_out,
                    const float* prev_injection_weights, __nv_bfloat16* hyper_out,
                    __nv_bfloat16* block_input_out, float* injection_weights_out,
                    __nv_bfloat16* tap_lane_base, uint32_t tap_lane_capacity,
                    uint32_t tap_write_pos, int64_t num_tokens, const HcWeights& weights,
                    const HcConfig& cfg, void* scratch, size_t scratch_bytes,
                    const CublasLtExecutor* cublas_executor, CublasLtPipelineState* cublas_pipeline,
                    bool do_combine, bool do_inject, cudaStream_t stream) noexcept {
    if (validate_hc_config(cfg) != WARP_OK || num_tokens <= 0LL ||
        compute_hc_stream_bytes(cfg, num_tokens) == 0U) {
        return WARP_ERR_INVALID_ARG;
    }

    if (hyper_in == nullptr || !is_aligned(hyper_in, alignof(__nv_bfloat16)) ||
        block_input_out == nullptr || !is_aligned(block_input_out, alignof(__nv_bfloat16))) {
        return WARP_ERR_INVALID_ARG;
    }
    if (do_combine &&
        (prev_sublayer_out == nullptr || !is_aligned(prev_sublayer_out, alignof(__nv_bfloat16)) ||
         prev_injection_weights == nullptr || !is_aligned(prev_injection_weights, alignof(float)) ||
         hyper_out == nullptr || !is_aligned(hyper_out, alignof(__nv_bfloat16)))) {
        return WARP_ERR_INVALID_ARG;
    }
    if (do_inject &&
        (injection_weights_out == nullptr || !is_aligned(injection_weights_out, alignof(float)))) {
        return WARP_ERR_INVALID_ARG;
    }
    if (tap_lane_base != nullptr && !is_aligned(tap_lane_base, alignof(__nv_bfloat16))) {
        return WARP_ERR_INVALID_ARG;
    }
    if (const warp_status_t w_st = validate_common_mix_weights(weights, do_inject);
        w_st != WARP_OK) {
        return w_st;
    }

    const uint32_t hc_hidden = cfg.hc_count * cfg.hidden_size;
    const bool use_fused_small_m = num_tokens <= static_cast<int64_t>(cfg.small_m_max_tokens);
    const bool need_quant_scratch =
        !use_fused_small_m && (weights.mix_proj_precision == CublasLtPrecision::FP8);

    HcScratchPlan plan{};
    if (compute_hc_scratch_plan(cfg, num_tokens, false, plan, need_quant_scratch) != WARP_OK) {
        return WARP_ERR_INVALID_ARG;
    }
    if (scratch == nullptr || !is_aligned(scratch, kHcScratchAlignBytes) ||
        scratch_bytes < plan.total_bytes) {
        return WARP_ERR_INVALID_ARG;
    }

    auto* scratch_bytes_ptr = static_cast<std::byte*>(scratch);
    auto* hyper_normed =
        reinterpret_cast<__nv_bfloat16*>(scratch_bytes_ptr + plan.hyper_normed_offset);
    auto* mix_down = reinterpret_cast<__nv_bfloat16*>(scratch_bytes_ptr + plan.mix_down_offset);
    auto* mix_up = reinterpret_cast<__nv_bfloat16*>(scratch_bytes_ptr + plan.mix_up_offset);
    std::byte* quant_act =
        need_quant_scratch ? (scratch_bytes_ptr + plan.quant_act_offset) : nullptr;
    std::byte* quant_scales =
        need_quant_scratch ? (scratch_bytes_ptr + plan.quant_scales_offset) : nullptr;

    // Pre-validate alignment / cuBLASLt keys before launching any kernel so failures are atomic.
    CublasLtAlgoKey down_key{};
    CublasLtAlgoKey up_key{};
    if (use_fused_small_m) {
        const size_t down_align =
            (weights.mix_proj_precision == CublasLtPrecision::BF16) ? 16U : 8U;
        if (!is_aligned(weights.input_mix_weight_down, down_align)) {
            return WARP_ERR_INVALID_ARG;
        }
        if (static_cast<uint64_t>((num_tokens + 3LL) / 4LL) > 65535ULL) {
            return WARP_ERR_INVALID_ARG;
        }
    } else {
        if (cublas_executor == nullptr || cublas_pipeline == nullptr || !cublas_pipeline->valid()) {
            return WARP_ERR_INVALID_ARG;
        }
        CublasLtAlgoEntry down_entry{};
        CublasLtAlgoEntry up_entry{};
        if (resolve_hc_cublaslt_key(*cublas_executor, *cublas_pipeline, weights.mix_proj_precision,
                                    cfg.hc_lowrank, hc_hidden, num_tokens, down_key,
                                    down_entry) != WARP_OK ||
            resolve_hc_cublaslt_key(*cublas_executor, *cublas_pipeline, weights.mix_proj_precision,
                                    hc_hidden, cfg.hc_lowrank, num_tokens, up_key,
                                    up_entry) != WARP_OK) {
            return WARP_ERR_INVALID_ARG;
        }

        const std::byte* down_act =
            need_quant_scratch ? quant_act : (scratch_bytes_ptr + plan.hyper_normed_offset);
        const std::byte* up_act =
            need_quant_scratch ? quant_act : (scratch_bytes_ptr + plan.mix_down_offset);
        const std::byte* act_scales = need_quant_scratch ? quant_scales : nullptr;

        const CublasLtOperands down_ops{
            .m = static_cast<uint64_t>(num_tokens),
            .weight = static_cast<const std::byte*>(weights.input_mix_weight_down),
            .activation = down_act,
            .output = scratch_bytes_ptr + plan.mix_down_offset,
            .residual = nullptr,
            .weight_scales = static_cast<const std::byte*>(weights.input_mix_weight_down_scales),
            .activation_scales = act_scales,
            .alpha = 1.0F / static_cast<float>(cfg.hc_count),
            .beta = 0.0F,
        };
        const CublasLtOperands up_ops{
            .m = static_cast<uint64_t>(num_tokens),
            .weight = static_cast<const std::byte*>(weights.input_mix_weight_up),
            .activation = up_act,
            .output = scratch_bytes_ptr + plan.mix_up_offset,
            .residual = nullptr,
            .weight_scales = static_cast<const std::byte*>(weights.input_mix_weight_up_scales),
            .activation_scales = act_scales,
            .alpha = 1.0F,
            .beta = 0.0F,
        };
        if (const warp_status_t v_dn = validate_cublaslt_operands(
                down_key, down_ops, cublas_pipeline->workspace(),
                cublas_pipeline->workspace_bytes(), down_entry.required_workspace_bytes);
            v_dn != WARP_OK) {
            return v_dn;
        }
        if (const warp_status_t v_up = validate_cublaslt_operands(
                up_key, up_ops, cublas_pipeline->workspace(), cublas_pipeline->workspace_bytes(),
                up_entry.required_workspace_bytes);
            v_up != WARP_OK) {
            return v_up;
        }
    }

    // Step 1: Fused DelayedCombine (when do_combine == true) + grouped (1 + w) RMSNorm +
    // optional block_inject_weight projection.
    if (const warp_status_t r_st = dispatch_rmsnorm_inject(
            hyper_in, prev_sublayer_out, prev_injection_weights, hyper_out, weights.norm_weight,
            weights.block_inject_weight, hyper_normed, injection_weights_out, num_tokens, cfg,
            do_combine, do_inject, stream);
        r_st != WARP_OK) {
        return r_st;
    }

    // Step 2 & 3: mix_down -> SiLU -> mix_up -> sigmoid * normed collapse (+ optional tap write).
    if (use_fused_small_m) {
        if (weights.mix_proj_precision == CublasLtPrecision::BF16) {
            return dispatch_small_m_tile<CublasLtPrecision::BF16>(
                hyper_normed, mix_down, weights, block_input_out, tap_lane_base, tap_lane_capacity,
                tap_write_pos, num_tokens, cfg, stream);
        }
        return dispatch_small_m_tile<CublasLtPrecision::FP8>(
            hyper_normed, mix_down, weights, block_input_out, tap_lane_base, tap_lane_capacity,
            tap_write_pos, num_tokens, cfg, stream);
    }

    const float inv_hc = 1.0F / static_cast<float>(cfg.hc_count);
    if (const warp_status_t dn_st = run_hc_cublaslt_linear(
            *cublas_executor, *cublas_pipeline, down_key, hyper_normed,
            weights.input_mix_weight_down, weights.input_mix_weight_down_scales, mix_down,
            quant_act, quant_scales, plan.quant_scales_bytes, num_tokens, inv_hc, stream);
        dn_st != WARP_OK) {
        return dn_st;
    }

    const int64_t mix_down_elems = num_tokens * static_cast<int64_t>(cfg.hc_lowrank);
    const bool silu_vec = ((mix_down_elems & 7LL) == 0LL) && is_aligned(mix_down, 16U);
    const int64_t silu_items = silu_vec ? (mix_down_elems >> 3U) : mix_down_elems;
    const int64_t silu_ctas = (silu_items + kBlockThreads - 1LL) / kBlockThreads;
    const dim3 silu_grid(static_cast<uint32_t>(std::min<int64_t>(silu_ctas, kMaxGridBlocks)));
    if (const warp_status_t s_st =
            silu_vec ? launch_pdl(hc_silu_inplace_bf16_kernel<true>, silu_grid, dim3(kBlockThreads),
                                  0U, stream, mix_down, silu_items)
                     : launch_pdl(hc_silu_inplace_bf16_kernel<false>, silu_grid,
                                  dim3(kBlockThreads), 0U, stream, mix_down, silu_items);
        s_st != WARP_OK) {
        return s_st;
    }

    if (const warp_status_t up_st = run_hc_cublaslt_linear(
            *cublas_executor, *cublas_pipeline, up_key, mix_down, weights.input_mix_weight_up,
            weights.input_mix_weight_up_scales, mix_up, quant_act, quant_scales,
            plan.quant_scales_bytes, num_tokens, 1.0F, stream);
        up_st != WARP_OK) {
        return up_st;
    }

    const bool collapse_vec = is_aligned(mix_up, 16U) && is_aligned(hyper_normed, 16U) &&
                              is_aligned(block_input_out, 16U) &&
                              (tap_lane_base == nullptr || is_aligned(tap_lane_base, 16U));
    const dim3 col_grid(capped_token_blocks(num_tokens));
    return collapse_vec ? launch_pdl(hc_mix_up_collapse_bf16_kernel<true>, col_grid,
                                     dim3(kBlockThreads), 0U, stream, mix_up, hyper_normed,
                                     block_input_out, tap_lane_base, tap_lane_capacity,
                                     tap_write_pos, num_tokens, cfg.hc_count, cfg.hidden_size)
                        : launch_pdl(hc_mix_up_collapse_bf16_kernel<false>, col_grid,
                                     dim3(kBlockThreads), 0U, stream, mix_up, hyper_normed,
                                     block_input_out, tap_lane_base, tap_lane_capacity,
                                     tap_write_pos, num_tokens, cfg.hc_count, cfg.hidden_size);
}

} // namespace

warp_status_t hc_prepare(const HcConfig& cfg) noexcept {
    return validate_hc_config(cfg);
}

warp_status_t hc_init_streams(const __nv_bfloat16* embed_in, __nv_bfloat16* hyper_out,
                              int64_t num_tokens, const HcConfig& cfg,
                              cudaStream_t stream) noexcept {
    if (validate_hc_config(cfg) != WARP_OK || num_tokens <= 0LL ||
        compute_hc_stream_bytes(cfg, num_tokens) == 0U || embed_in == nullptr ||
        hyper_out == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!is_aligned(embed_in, alignof(__nv_bfloat16)) ||
        !is_aligned(hyper_out, alignof(__nv_bfloat16))) {
        return WARP_ERR_INVALID_ARG;
    }

    const bool vec_ok = is_aligned(embed_in, 16U) && is_aligned(hyper_out, 16U);
    const dim3 grid(capped_token_blocks(num_tokens));
    const dim3 block(kBlockThreads);
    return vec_ok ? launch_pdl(hc_init_streams_kernel<true>, grid, block, 0U, stream, embed_in,
                               hyper_out, num_tokens, cfg.hc_count, cfg.hidden_size)
                  : launch_pdl(hc_init_streams_kernel<false>, grid, block, 0U, stream, embed_in,
                               hyper_out, num_tokens, cfg.hc_count, cfg.hidden_size);
}

warp_status_t hc_combine(const HcCombineParams& params, cudaStream_t stream) noexcept {
    if (validate_hc_config(params.cfg) != WARP_OK || params.num_tokens <= 0LL ||
        compute_hc_stream_bytes(params.cfg, params.num_tokens) == 0U) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.hyper_in == nullptr || !is_aligned(params.hyper_in, alignof(__nv_bfloat16)) ||
        params.sublayer_out == nullptr ||
        !is_aligned(params.sublayer_out, alignof(__nv_bfloat16)) ||
        params.injection_weights == nullptr ||
        !is_aligned(params.injection_weights, alignof(float)) || params.hyper_out == nullptr ||
        !is_aligned(params.hyper_out, alignof(__nv_bfloat16))) {
        return WARP_ERR_INVALID_ARG;
    }

    const bool vec_ok = is_aligned(params.hyper_in, 16U) && is_aligned(params.sublayer_out, 16U) &&
                        is_aligned(params.hyper_out, 16U);
    const dim3 grid(capped_token_blocks(params.num_tokens));
    const dim3 block(kBlockThreads);
    return vec_ok ? launch_pdl(hc_combine_kernel<true>, grid, block, 0U, stream, params.hyper_in,
                               params.sublayer_out, params.injection_weights, params.hyper_out,
                               params.num_tokens, params.cfg.hc_count, params.cfg.hidden_size)
                  : launch_pdl(hc_combine_kernel<false>, grid, block, 0U, stream, params.hyper_in,
                               params.sublayer_out, params.injection_weights, params.hyper_out,
                               params.num_tokens, params.cfg.hc_count, params.cfg.hidden_size);
}

warp_status_t hc_mix(const HcMixParams& params, cudaStream_t stream) noexcept {
    return execute_hc_pipeline(params.hyper_in, nullptr, nullptr, nullptr, params.block_input_out,
                               params.injection_weights_out, params.tap_lane_base,
                               params.tap_lane_capacity, params.tap_write_pos, params.num_tokens,
                               params.weights, params.cfg, params.scratch, params.scratch_bytes,
                               params.cublas_executor, params.cublas_pipeline, false, true, stream);
}

warp_status_t hc_combine_and_mix(const HcCombineAndMixParams& params,
                                 cudaStream_t stream) noexcept {
    const bool do_inject = (params.next_injection_weights_out != nullptr);
    return execute_hc_pipeline(
        params.hyper_in, params.prev_sublayer_out, params.prev_injection_weights, params.hyper_out,
        params.next_block_input_out, params.next_injection_weights_out, params.tap_lane_base,
        params.tap_lane_capacity, params.tap_write_pos, params.num_tokens, params.next_weights,
        params.cfg, params.scratch, params.scratch_bytes, params.cublas_executor,
        params.cublas_pipeline, true, do_inject, stream);
}

warp_status_t hc_final_mixer(const HcFinalMixerParams& params, cudaStream_t stream) noexcept {
    return execute_hc_pipeline(
        params.hyper_in, nullptr, nullptr, nullptr, params.hidden_out, nullptr, nullptr, 0U, 0U,
        params.num_tokens, params.weights, params.cfg, params.scratch, params.scratch_bytes,
        params.cublas_executor, params.cublas_pipeline, false, false, stream);
}

} // namespace warp::hc
