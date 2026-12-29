#include "golden.hpp"
#include "usm_conformer/usm_conformer.hpp"
#include "warp/checked_math.hpp"
#include "warp/cublaslt_executor.hpp"
#include "warp/vmm.hpp"
#include "warp/vmm_arenas.hpp"
#include "warp/warp_format.hpp"
#include "warp/warp_loader.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace warp::encoders::usm_conformer {
namespace {

constexpr uint16_t kSentinelBf16Bits = 0x7F7FU;
constexpr size_t kCublasWorkspaceBytes = 32ULL * 1024ULL * 1024ULL;
constexpr int kNumLayers = 12;
constexpr int kHiddenSize = 1024;
constexpr int kFfnDim = 4096;
constexpr int kOutDim = 512;

__global__ void fill_u16_sentinel_kernel(uint16_t* dst, size_t n, uint16_t val) {
    const size_t idx =
        (static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x)) + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t i = idx; i < n; i += stride) {
        dst[i] = val;
    }
}

void fill_bf16_sentinel(__nv_bfloat16* ptr, size_t count, cudaStream_t stream) {
    constexpr uint32_t kThreads = 256U;
    const auto blocks =
        static_cast<uint32_t>(std::min<size_t>(65535U, (count + kThreads - 1U) / kThreads));
    fill_u16_sentinel_kernel<<<blocks, kThreads, 0U, stream>>>(reinterpret_cast<uint16_t*>(ptr),
                                                               count, kSentinelBf16Bits);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
}

// ---- Gate B1-B4 unfused baseline kernels (test-only; not linked into libwarp_usm_conformer) ----

__device__ __forceinline__ float test_clamp(float x, float lo, float hi) noexcept {
    if (x < lo) {
        return lo;
    }
    if (x > hi) {
        return hi;
    }
    return x;
}

__device__ __forceinline__ float test_softplus(float x) noexcept {
    return (x > 20.0F) ? x : log1pf(expf(x));
}

// Gate B1 unfused baseline pass 1: materialize [num_blocks, 8, 12, 24] logits in HBM.
__global__ void test_unfused_attn_logits_kernel(const __nv_bfloat16* d_q, const __nv_bfloat16* d_k,
                                                const __nv_bfloat16* d_rel_k,
                                                const __nv_bfloat16* d_pds,
                                                const detail::AudioAttnBlockDesc* d_blocks,
                                                float* d_logits, float logit_cap,
                                                float invalid_val) {
    const int b = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x); // 0..287 -> (ql=tid/24, c=tid%24)
    if (tid >= 288) {
        return;
    }
    const int ql = tid / 24;
    const int c = tid - (ql * 24);
    const detail::AudioAttnBlockDesc blk = d_blocks[b];
    const int q = blk.q_start + ql;
    const int k = blk.q_start - 12 + c;
    const int dist = q - k;
    const size_t out_idx = (((static_cast<size_t>(b) * 8U + h) * 12U + ql) * 24U) + c;

    if (q >= blk.clip_len || k < 0 || k >= blk.clip_len || dist < 0 || dist >= 12) {
        d_logits[out_idx] = invalid_val;
        return;
    }

    const float inv_ln2 = 1.0F / logf(2.0F);
    const float q_scale = rsqrtf(128.0F) * inv_ln2;
    const float k_scale = logf(1.0F + expf(1.0F)) * inv_ln2;
    const size_t q_base = (static_cast<size_t>(blk.clip_offset + q) * 1024U) + (h * 128U);
    const size_t k_base = (static_cast<size_t>(blk.clip_offset + k) * 1024U) + (h * 128U);
    const size_t r_base = (static_cast<size_t>(12 - dist) * 1024U) + (h * 128U);

    float dot_ac = 0.0F;
    float dot_bd = 0.0F;
    for (int d = 0; d < 128; ++d) {
        const float qs =
            __bfloat162float(d_q[q_base + d]) * q_scale * test_softplus(__bfloat162float(d_pds[d]));
        dot_ac = fmaf(qs, __bfloat162float(d_k[k_base + d]) * k_scale, dot_ac);
        dot_bd = fmaf(qs, __bfloat162float(d_rel_k[r_base + d]), dot_bd);
    }
    d_logits[out_idx] = tanhf((dot_ac + dot_bd) / logit_cap) * logit_cap;
}

// Gate B1 unfused baseline pass 2: softmax + P @ V from materialized HBM logits.
__global__ void test_unfused_attn_softmax_pv_kernel(const float* d_logits, const __nv_bfloat16* d_v,
                                                    const detail::AudioAttnBlockDesc* d_blocks,
                                                    __nv_bfloat16* d_out) {
    const int b = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    const detail::AudioAttnBlockDesc blk = d_blocks[b];

    for (int ql = 0; ql < 12; ++ql) {
        const int q = blk.q_start + ql;
        if (q >= blk.clip_len) {
            continue;
        }
        const float* const row = d_logits + (((static_cast<size_t>(b) * 8U + h) * 12U + ql) * 24U);
        float m = -FLT_MAX;
        for (int c = 0; c < 24; ++c) {
            m = fmaxf(m, row[c]);
        }
        float denom = 0.0F;
        for (int c = 0; c < 24; ++c) {
            denom += expf(row[c] - m);
        }
        float acc = 0.0F;
        for (int c = 0; c < 24; ++c) {
            const int k = blk.q_start - 12 + c;
            if (k >= 0 && k < blk.clip_len) {
                const float p = expf(row[c] - m) / denom;
                const size_t v_idx =
                    (static_cast<size_t>(blk.clip_offset + k) * 1024U) + (h * 128U) + d;
                acc = fmaf(p, __bfloat162float(d_v[v_idx]), acc);
            }
        }
        const size_t o_idx = (static_cast<size_t>(blk.clip_offset + q) * 1024U) + (h * 128U) + d;
        d_out[o_idx] = __float2bfloat16_rn(acc);
    }
}

// Gate B2 unfused baseline: plain SiLU without fused clamps.
__global__ void test_plain_silu_bf16_kernel(const __nv_bfloat16* src, __nv_bfloat16* dst,
                                            size_t count) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = (static_cast<size_t>(blockIdx.x) * blockDim.x) + threadIdx.x; i < count;
         i += stride) {
        const float x = __bfloat162float(src[i]);
        dst[i] = __float2bfloat16_rn(x / (1.0F + expf(-x)));
    }
}

// Gate B3 unfused baseline: im2col for SSCP layer1 ([T2 * 32, 1152]) + standalone LN(32)+ReLU.
__global__ void test_sscp_l1_im2col_kernel(const __nv_bfloat16* d_l0_nhwc, int t1, int t2,
                                           __nv_bfloat16* d_col) {
    const int pos = static_cast<int>(blockIdx.x); // 0..t2*32-1
    const int t2_i = pos / 32;
    const int f2_i = pos - (t2_i * 32);
    const int ic = static_cast<int>(threadIdx.x); // 0..127
    const __nv_bfloat16 zero_bf16 = __float2bfloat16_rn(0.0F);
    __nv_bfloat16* const dst_row = d_col + (static_cast<size_t>(pos) * 1152U);

    for (int k = 0; k < 9; ++k) {
        const int ky = k / 3;
        const int kx = k - (ky * 3);
        const int in_t = (t2_i * 2) - 1 + ky;
        const int in_f = (f2_i * 2) - 1 + kx;
        __nv_bfloat16 v = zero_bf16;
        if (in_t >= 0 && in_t < t1 && in_f >= 0 && in_f < 64) {
            v = d_l0_nhwc[(((static_cast<size_t>(in_t) * 64U) + in_f) * 128U) + ic];
        }
        dst_row[(ic * 9) + k] = v;
    }
}

__global__ void test_sscp_l1_ln_relu_kernel(const __nv_bfloat16* src, const __nv_bfloat16* norm_w,
                                            __nv_bfloat16* dst, float eps) {
    const int pos = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(threadIdx.x); // 0..31
    const float v = __bfloat162float(src[(static_cast<size_t>(pos) * 32U) + c]);
    float s = v;
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_xor_sync(0xFFFFFFFFU, s, off);
    }
    const float mean = s * (1.0F / 32.0F);
    const float diff = v - mean;
    float sv = diff * diff;
    for (int off = 16; off > 0; off >>= 1) {
        sv += __shfl_xor_sync(0xFFFFFFFFU, sv, off);
    }
    const float inv_std = 1.0F / sqrtf((sv * (1.0F / 32.0F)) + eps);
    const float normed =
        __bfloat162float(__float2bfloat16_rn((diff * inv_std) * __bfloat162float(norm_w[c])));
    dst[(static_cast<size_t>(pos) * 32U) + c] =
        __float2bfloat16_rn((normed > 0.0F) ? normed : 0.0F);
}

// Gate B4 unfused split LConv1D kernels.
__global__ void test_lconv_glu_kernel(const __nv_bfloat16* src, __nv_bfloat16* dst, int rows) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const __nv_bfloat16* const s = src + (static_cast<size_t>(row) * 2048U);
    __nv_bfloat16* const d = dst + (static_cast<size_t>(row) * 1024U);
    for (int c = static_cast<int>(threadIdx.x); c < 1024; c += static_cast<int>(blockDim.x)) {
        const float a = __bfloat162float(s[c]);
        const float b = __bfloat162float(s[c + 1024]);
        d[c] = __float2bfloat16_rn(a / (1.0F + expf(-b)));
    }
}

__global__ void test_lconv_dw_conv1d_kernel(const __nv_bfloat16* glu_in, const __nv_bfloat16* dw_w,
                                            const int32_t* d_clip_start, __nv_bfloat16* dst,
                                            float grad_clip) {
    const int row = static_cast<int>(blockIdx.x);
    const int clip_start = d_clip_start[row];
    const int local_t = row - clip_start;
    __nv_bfloat16* const d = dst + (static_cast<size_t>(row) * 1024U);
    for (int c = static_cast<int>(threadIdx.x); c < 1024; c += static_cast<int>(blockDim.x)) {
        const __nv_bfloat16* const wc = dw_w + (static_cast<size_t>(c) * 5U);
        float acc = 0.0F;
        for (int k = 0; k < 5; ++k) {
            const int sl = local_t - 4 + k;
            if (sl >= 0) {
                acc = fmaf(
                    __bfloat162float(glu_in[(static_cast<size_t>(clip_start + sl) * 1024U) + c]),
                    __bfloat162float(wc[k]), acc);
            }
        }
        const float cv =
            test_clamp(__bfloat162float(__float2bfloat16_rn(acc)), -grad_clip, grad_clip);
        d[c] = __float2bfloat16_rn(cv);
    }
}

__global__ void test_lconv_norm_silu_kernel(const __nv_bfloat16* src, const __nv_bfloat16* norm_w,
                                            __nv_bfloat16* dst, float eps) {
    __shared__ float s_buf[1024];
    __shared__ float warp_sums[4];
    const auto row = static_cast<size_t>(blockIdx.x);
    const __nv_bfloat16* const s = src + (row * 1024U);
    __nv_bfloat16* const d = dst + (row * 1024U);

    float ss = 0.0F;
    for (int c = static_cast<int>(threadIdx.x); c < 1024; c += 128) {
        const float v = __bfloat162float(s[c]);
        s_buf[c] = v;
        ss = fmaf(v, v, ss);
    }
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xFFFFFFFFU, ss, off);
    }
    if ((threadIdx.x & 31U) == 0U) {
        warp_sums[threadIdx.x >> 5U] = ss;
    }
    __syncthreads();
    if (threadIdx.x == 0U) {
        warp_sums[0] = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
    }
    __syncthreads();
    const float inv_rms = 1.0F / sqrtf((warp_sums[0] / 1024.0F) + eps);
    for (int c = static_cast<int>(threadIdx.x); c < 1024; c += 128) {
        const float n = __bfloat162float(
            __float2bfloat16_rn((s_buf[c] * inv_rms) * __bfloat162float(norm_w[c])));
        d[c] = __float2bfloat16_rn(n / (1.0F + expf(-n)));
    }
}

[[nodiscard]] uint16_t bf16_to_u16(__nv_bfloat16 v) noexcept {
    uint16_t bits = 0U;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

[[nodiscard]] std::filesystem::path golden_dir() {
    return std::filesystem::path(WARP_SOURCE_DIR) / ".warp_golden" / "embeddinggemma2";
}

[[nodiscard]] std::filesystem::path warp_model_path() {
    return std::filesystem::path(WARP_SOURCE_DIR) / ".warp_golden" / "embeddinggemma-2.warp";
}

void require_tensor_offset(const WarpTensorIndex& idx, std::string_view name, size_t base_offset,
                           size_t& out_rel_offset) {
    const WarpTensorDesc* desc = idx.find(name);
    ASSERT_NE(desc, nullptr) << "missing .warp tensor: " << name;
    ASSERT_EQ(desc->section, kSectionAudio) << "wrong section for " << name;
    ASSERT_GE(desc->data_offset, base_offset) << "offset underflow for " << name;
    out_rel_offset = static_cast<size_t>(desc->data_offset - base_offset);
}

void parse_clipped_offsets(const WarpTensorIndex& idx, std::string_view prefix, size_t layer_base,
                           ClippableLinearOffsets& out) {
    ASSERT_NO_FATAL_FAILURE(require_tensor_offset(idx, std::format("{}.linear.weight", prefix),
                                                  layer_base, out.weight));
    ASSERT_NO_FATAL_FAILURE(
        require_tensor_offset(idx, std::format("{}.input_min", prefix), layer_base, out.input_min));
    ASSERT_NO_FATAL_FAILURE(
        require_tensor_offset(idx, std::format("{}.input_max", prefix), layer_base, out.input_max));
    ASSERT_NO_FATAL_FAILURE(require_tensor_offset(idx, std::format("{}.output_min", prefix),
                                                  layer_base, out.output_min));
    ASSERT_NO_FATAL_FAILURE(require_tensor_offset(idx, std::format("{}.output_max", prefix),
                                                  layer_base, out.output_max));
}

void parse_ffn_offsets(const WarpTensorIndex& idx, std::string_view prefix, size_t layer_base,
                       AudioFfnOffsets& out) {
    ASSERT_NO_FATAL_FAILURE(require_tensor_offset(
        idx, std::format("{}.pre_layer_norm.weight", prefix), layer_base, out.pre_layer_norm));
    ASSERT_NO_FATAL_FAILURE(parse_clipped_offsets(idx, std::format("{}.ffw_layer_1", prefix),
                                                  layer_base, out.ffw_layer_1));
    ASSERT_NO_FATAL_FAILURE(parse_clipped_offsets(idx, std::format("{}.ffw_layer_2", prefix),
                                                  layer_base, out.ffw_layer_2));
    ASSERT_NO_FATAL_FAILURE(require_tensor_offset(
        idx, std::format("{}.post_layer_norm.weight", prefix), layer_base, out.post_layer_norm));
}

void parse_layer_offsets(const WarpTensorIndex& idx, int layer_idx, size_t layer_base,
                         AudioLayerOffsets& out) {
    const std::string p = std::format("model.audio_tower.layers.{}.", layer_idx);
    ASSERT_NO_FATAL_FAILURE(
        parse_ffn_offsets(idx, p + "feed_forward1", layer_base, out.feed_forward1));
    ASSERT_NO_FATAL_FAILURE(
        require_tensor_offset(idx, p + "norm_pre_attn.weight", layer_base, out.norm_pre_attn));
    ASSERT_NO_FATAL_FAILURE(
        require_tensor_offset(idx, p + "self_attn.per_dim_scale", layer_base, out.per_dim_scale));
    ASSERT_NO_FATAL_FAILURE(
        parse_clipped_offsets(idx, p + "self_attn.q_proj", layer_base, out.q_proj));
    ASSERT_NO_FATAL_FAILURE(
        parse_clipped_offsets(idx, p + "self_attn.k_proj", layer_base, out.k_proj));
    ASSERT_NO_FATAL_FAILURE(
        parse_clipped_offsets(idx, p + "self_attn.v_proj", layer_base, out.v_proj));
    ASSERT_NO_FATAL_FAILURE(require_tensor_offset(idx, p + "self_attn.relative_k_proj.weight",
                                                  layer_base, out.relative_k_proj));
    ASSERT_NO_FATAL_FAILURE(parse_clipped_offsets(idx, p + "self_attn.post", layer_base, out.post));
    ASSERT_NO_FATAL_FAILURE(
        require_tensor_offset(idx, p + "norm_post_attn.weight", layer_base, out.norm_post_attn));
    ASSERT_NO_FATAL_FAILURE(require_tensor_offset(idx, p + "lconv1d.pre_layer_norm.weight",
                                                  layer_base, out.lconv_pre_layer_norm));
    ASSERT_NO_FATAL_FAILURE(
        parse_clipped_offsets(idx, p + "lconv1d.linear_start", layer_base, out.lconv_linear_start));
    ASSERT_NO_FATAL_FAILURE(require_tensor_offset(idx, p + "lconv1d.depthwise_conv1d.weight",
                                                  layer_base, out.lconv_depthwise_conv1d));
    ASSERT_NO_FATAL_FAILURE(require_tensor_offset(idx, p + "lconv1d.conv_norm.weight", layer_base,
                                                  out.lconv_conv_norm));
    ASSERT_NO_FATAL_FAILURE(
        parse_clipped_offsets(idx, p + "lconv1d.linear_end", layer_base, out.lconv_linear_end));
    ASSERT_NO_FATAL_FAILURE(
        parse_ffn_offsets(idx, p + "feed_forward2", layer_base, out.feed_forward2));
    ASSERT_NO_FATAL_FAILURE(
        require_tensor_offset(idx, p + "norm_out.weight", layer_base, out.norm_out));
}

void build_audio_weight_source_from_warp(const WarpFile& wf, PinnedWarpArena& out_pinned,
                                         AudioWeightSource& out_src) {
    auto idx_res = wf.load_tensor_index();
    ASSERT_TRUE(idx_res.ok()) << idx_res.error;
    const WarpTensorIndex& idx = *idx_res.value;

    auto pinned_res = PinnedWarpLoader::load_section(wf, kSectionAudio);
    ASSERT_TRUE(pinned_res.ok()) << pinned_res.error;
    out_pinned = std::move(*pinned_res.value);

    AudioNonLayerOffsets nl{};
    const std::string sscp = "model.audio_tower.subsample_conv_projection.";
    ASSERT_NO_FATAL_FAILURE(
        require_tensor_offset(idx, sscp + "layer0.conv.weight", 0U, nl.sscp_layer0_conv));
    ASSERT_NO_FATAL_FAILURE(
        require_tensor_offset(idx, sscp + "layer0.norm.weight", 0U, nl.sscp_layer0_norm));
    ASSERT_NO_FATAL_FAILURE(
        require_tensor_offset(idx, sscp + "layer1.conv.weight", 0U, nl.sscp_layer1_conv));
    ASSERT_NO_FATAL_FAILURE(
        require_tensor_offset(idx, sscp + "layer1.norm.weight", 0U, nl.sscp_layer1_norm));
    ASSERT_NO_FATAL_FAILURE(
        require_tensor_offset(idx, sscp + "input_proj_linear.weight", 0U, nl.sscp_input_proj));
    ASSERT_NO_FATAL_FAILURE(require_tensor_offset(idx, "model.audio_tower.output_proj.weight", 0U,
                                                  nl.output_proj_weight));
    ASSERT_NO_FATAL_FAILURE(
        require_tensor_offset(idx, "model.audio_tower.output_proj.bias", 0U, nl.output_proj_bias));
    ASSERT_NO_FATAL_FAILURE(require_tensor_offset(
        idx, "model.embed_audio.embedding_projection.weight", 0U, nl.embed_audio_proj));

    std::vector<EncoderLayerBlob> blobs;
    blobs.reserve(kNumLayers);
    AudioLayerOffsets ref_lo{};
    for (int l = 0; l < kNumLayers; ++l) {
        const std::string first_name =
            std::format("model.audio_tower.layers.{}.feed_forward1.pre_layer_norm.weight", l);
        const std::string last_name = std::format("model.audio_tower.layers.{}.norm_out.weight", l);
        const WarpTensorDesc* first = idx.find(first_name);
        const WarpTensorDesc* last = idx.find(last_name);
        ASSERT_NE(first, nullptr) << first_name;
        ASSERT_NE(last, nullptr) << last_name;
        const auto start = static_cast<size_t>(first->data_offset);
        const auto end = static_cast<size_t>(last->data_offset + last->data_size);
        ASSERT_GT(end, start);
        size_t blob_size = 0U;
        ASSERT_TRUE(checked_align_up_pow2(end - start, kAudioAlignBytes, blob_size));
        blobs.push_back({.byte_offset = start, .byte_size = blob_size});

        AudioLayerOffsets cur_lo{};
        ASSERT_NO_FATAL_FAILURE(parse_layer_offsets(idx, l, start, cur_lo));
        if (l == 0) {
            ref_lo = cur_lo;
        } else {
            ASSERT_EQ(std::memcmp(&ref_lo, &cur_lo, sizeof(AudioLayerOffsets)), 0)
                << "relative layer offsets drifted at layer " << l;
        }
    }

    out_src = AudioWeightSource{};
    out_src.is_vram_resident = false;
    out_src.host_base = out_pinned.data();
    out_src.host_total_bytes = out_pinned.size();
    const auto reg_ranges = out_pinned.registered_ranges();
    out_src.pinned_ranges.reserve(reg_ranges.size());
    for (const auto r : reg_ranges) {
        out_src.pinned_ranges.push_back({.base = r.data(), .size = r.size()});
    }
    out_src.non_layer = nl;
    out_src.layer_offsets = ref_lo;
    out_src.layers = std::move(blobs);
}

[[nodiscard]] std::vector<double> download_to_f64(const void* d_ptr, int rows, int cols,
                                                  bool is_f32, cudaStream_t stream) {
    const size_t count = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    std::vector<double> out(count);
    if (is_f32) {
        std::vector<float> tmp(count);
        EXPECT_EQ(cudaMemcpyAsync(tmp.data(), d_ptr, count * sizeof(float), cudaMemcpyDeviceToHost,
                                  stream),
                  cudaSuccess);
        EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        for (size_t i = 0U; i < count; ++i) {
            out[i] = static_cast<double>(tmp[i]);
        }
        return out;
    }

    std::vector<__nv_bfloat16> tmp(count);
    EXPECT_EQ(cudaMemcpyAsync(tmp.data(), d_ptr, count * sizeof(__nv_bfloat16),
                              cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    for (size_t i = 0U; i < count; ++i) {
        out[i] = static_cast<double>(__bfloat162float(tmp[i]));
    }
    return out;
}

void assert_no_sentinel_and_finite(const __nv_bfloat16* d_ptr, size_t count, cudaStream_t stream,
                                   std::string_view label, std::vector<double>& out_f64) {
    std::vector<__nv_bfloat16> host(count);
    ASSERT_EQ(cudaMemcpyAsync(host.data(), d_ptr, count * sizeof(__nv_bfloat16),
                              cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    out_f64.resize(count);
    for (size_t i = 0U; i < count; ++i) {
        ASSERT_NE(bf16_to_u16(host[i]), kSentinelBf16Bits) << label << ": sentinel at idx " << i;
        const float v = __bfloat162float(host[i]);
        ASSERT_TRUE(std::isfinite(v)) << label << ": non-finite at idx " << i;
        out_f64[i] = static_cast<double>(v);
    }
}

void check_golden_stage(const GoldenPackage& pkg, std::string_view golden_name,
                        std::span<const double> got, double min_cosine, std::string_view tag) {
    const GoldenTensorEntry* entry = pkg.find_tensor(golden_name);
    ASSERT_NE(entry, nullptr) << "missing golden tensor " << golden_name;
    auto ref_res = pkg.read_f64(golden_name);
    ASSERT_TRUE(ref_res.ok()) << ref_res.error;
    const Tolerances tol{
        .max_abs_err = 1.0e9,
        .max_rel_l2_err = 1.0e9,
        .min_cosine_similarity = min_cosine,
    };
    const CompareReport rep = compare_tensors(*ref_res.value, got, entry->shape, tol);
    std::cout << std::format("[{}] {:46s} cosine={:.7f} max_abs={:.6e} rel_l2={:.6e}\n", tag,
                             golden_name, rep.metrics.cosine_similarity, rep.metrics.max_abs_err,
                             rep.metrics.rel_l2_err);
    EXPECT_TRUE(rep.passed) << tag << " " << golden_name << ": " << rep.error;
}

[[nodiscard]] float measure_ms(cudaStream_t stream, int iters, const std::function<void()>& fn) {
    // Warmup
    fn();
    EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    cudaEvent_t t0 = nullptr;
    cudaEvent_t t1 = nullptr;
    EXPECT_EQ(cudaEventCreate(&t0), cudaSuccess);
    EXPECT_EQ(cudaEventCreate(&t1), cudaSuccess);
    EXPECT_EQ(cudaEventRecord(t0, stream), cudaSuccess);
    for (int i = 0; i < iters; ++i) {
        fn();
    }
    EXPECT_EQ(cudaEventRecord(t1, stream), cudaSuccess);
    EXPECT_EQ(cudaEventSynchronize(t1), cudaSuccess);
    float ms = 0.0F;
    EXPECT_EQ(cudaEventElapsedTime(&ms, t0, t1), cudaSuccess);
    (void)cudaEventDestroy(t0);
    (void)cudaEventDestroy(t1);
    return ms / static_cast<float>(iters);
}

class UsmConformerGpuTest : public ::testing::Test {
  protected:
    static void SetUpTestSuite() {
        auto pkg_res = GoldenPackage::open(golden_dir());
        ASSERT_TRUE(pkg_res.ok()) << pkg_res.error;
        golden_ = std::make_unique<GoldenPackage>(std::move(*pkg_res.value));

        auto wf_res = WarpFile::open(warp_model_path());
        ASSERT_TRUE(wf_res.ok()) << wf_res.error;
        warp_file_ = std::make_unique<WarpFile>(std::move(*wf_res.value));

        ASSERT_EQ(cudaStreamCreateWithFlags(&compute_stream_, cudaStreamNonBlocking), cudaSuccess);
        ASSERT_EQ(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking), cudaSuccess);

        auto ops_res = make_cuda_vmm_driver_ops(0);
        ASSERT_TRUE(ops_res.ok()) << ops_res.error;
        quiescer_ = std::make_unique<StreamQuiescer>(*ops_res.value);
        ASSERT_EQ(quiescer_->register_stream(reinterpret_cast<VmmStreamHandle>(compute_stream_)),
                  WARP_OK);
        ASSERT_EQ(quiescer_->register_stream(reinterpret_cast<VmmStreamHandle>(copy_stream_)),
                  WARP_OK);

        // 280 pages = 560 MiB reservoir backing both Pipeline B local_scratch (64 MiB) and
        // shared EncoderRegion borrows (up to 400 MiB).
        PhysicalPageReservoirConfig res_cfg{};
        res_cfg.max_pages = 280ULL;
        res_cfg.desktop_reserve_bytes = 0ULL;
        res_cfg.init_stream = reinterpret_cast<VmmStreamHandle>(compute_stream_);
        auto res_out = PhysicalPageReservoir::create(*ops_res.value, res_cfg);
        ASSERT_TRUE(res_out.ok()) << res_out.error;
        reservoir_ = std::move(*res_out.value);

        // Dedicated Pipeline B local transient scratch (used in VRAM-resident mode).
        ScratchArenaConfig local_cfg{};
        local_cfg.slab_bytes = 64ULL * 1024ULL * 1024ULL;
        local_cfg.encoder_region_bytes = 64ULL * 1024ULL * 1024ULL;
        auto local_out = ScratchArena::create(*reservoir_, *quiescer_, local_cfg);
        ASSERT_TRUE(local_out.ok()) << local_out.error;
        local_scratch_ = std::make_unique<ScratchArena>(std::move(*local_out.value));

        // EncoderRegion-owning arena (16 GB double-slot streaming + VRAM overflow fallback).
        ScratchArenaConfig enc_cfg{};
        enc_cfg.slab_bytes = 16ULL * 1024ULL * 1024ULL;
        enc_cfg.encoder_region_bytes = 384ULL * 1024ULL * 1024ULL;
        auto enc_out = ScratchArena::create(*reservoir_, *quiescer_, enc_cfg);
        ASSERT_TRUE(enc_out.ok()) << enc_out.error;
        encoder_scratch_ = std::make_unique<ScratchArena>(std::move(*enc_out.value));
        encoder_scratch_->set_encoder_borrow_release_callback([](size_t released) {
            last_released_pages_.store(released, std::memory_order_release);
            total_release_calls_.fetch_add(1U, std::memory_order_acq_rel);
        });

        ASSERT_TRUE(CublasLtSession::shared().available());
        auto ws_res = CudaDeviceArena::allocate(kCublasWorkspaceBytes);
        ASSERT_TRUE(ws_res.ok()) << ws_res.error;
        cublas_ws_ = std::move(*ws_res.value);
        cublas_state_ = std::make_unique<CublasLtPipelineState>();
        ASSERT_EQ(cublas_state_->init(CublasLtSession::shared(),
                                      static_cast<std::byte*>(cublas_ws_.data()),
                                      cublas_ws_.size()),
                  WARP_OK);
        cublas_ = std::make_unique<CublasLtExecutor>(CublasLtSession::shared());

        const UsmConformerConfig cfg{};
        ASSERT_EQ(UsmConformerAudio::prepare(cfg, *cublas_, *cublas_state_, compute_stream_),
                  WARP_OK);

        ASSERT_NO_FATAL_FAILURE(
            build_audio_weight_source_from_warp(*warp_file_, pinned_audio_, host_src_));
        auto vram_res = CudaDeviceArena::allocate(pinned_audio_.size());
        ASSERT_TRUE(vram_res.ok()) << vram_res.error;
        vram_audio_ = std::move(*vram_res.value);
        ASSERT_EQ(audio_copy_h2d_async(
                      static_cast<VmmDevicePtr>(reinterpret_cast<uintptr_t>(vram_audio_.data())),
                      host_src_.host_base, host_src_.host_total_bytes, host_src_.pinned_ranges,
                      copy_stream_),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(copy_stream_), cudaSuccess);

        vram_src_ = host_src_;
        vram_src_.is_vram_resident = true;
        vram_src_.vram_base =
            static_cast<VmmDevicePtr>(reinterpret_cast<uintptr_t>(vram_audio_.data()));
        vram_src_.vram_total_bytes = vram_audio_.size();
        vram_src_.host_base = nullptr;
        vram_src_.host_total_bytes = 0U;
        vram_src_.pinned_ranges.clear();
    }

    static void TearDownTestSuite() {
        vram_audio_ = CudaDeviceArena{};
        pinned_audio_ = PinnedWarpArena{};
        cublas_.reset();
        if (cublas_state_) {
            cublas_state_->reset();
            cublas_state_.reset();
        }
        cublas_ws_ = CudaDeviceArena{};
        encoder_scratch_.reset();
        local_scratch_.reset();
        reservoir_.reset();
        if (quiescer_) {
            if (copy_stream_ != nullptr) {
                (void)quiescer_->unregister_stream(reinterpret_cast<VmmStreamHandle>(copy_stream_));
            }
            if (compute_stream_ != nullptr) {
                (void)quiescer_->unregister_stream(
                    reinterpret_cast<VmmStreamHandle>(compute_stream_));
            }
            quiescer_.reset();
        }
        if (copy_stream_ != nullptr) {
            (void)cudaStreamDestroy(copy_stream_);
            copy_stream_ = nullptr;
        }
        if (compute_stream_ != nullptr) {
            (void)cudaStreamDestroy(compute_stream_);
            compute_stream_ = nullptr;
        }
        warp_file_.reset();
        golden_.reset();
    }

    static std::unique_ptr<GoldenPackage> golden_;
    static std::unique_ptr<WarpFile> warp_file_;
    static cudaStream_t compute_stream_;
    static cudaStream_t copy_stream_;
    static std::unique_ptr<StreamQuiescer> quiescer_;
    static std::unique_ptr<PhysicalPageReservoir> reservoir_;
    static std::unique_ptr<ScratchArena> local_scratch_;
    static std::unique_ptr<ScratchArena> encoder_scratch_;
    static CudaDeviceArena cublas_ws_;
    static std::unique_ptr<CublasLtPipelineState> cublas_state_;
    static std::unique_ptr<CublasLtExecutor> cublas_;
    static PinnedWarpArena pinned_audio_;
    static AudioWeightSource host_src_;
    static CudaDeviceArena vram_audio_;
    static AudioWeightSource vram_src_;
    static std::atomic<size_t> last_released_pages_;
    static std::atomic<size_t> total_release_calls_;
};

std::unique_ptr<GoldenPackage> UsmConformerGpuTest::golden_;
std::unique_ptr<WarpFile> UsmConformerGpuTest::warp_file_;
cudaStream_t UsmConformerGpuTest::compute_stream_ = nullptr;
cudaStream_t UsmConformerGpuTest::copy_stream_ = nullptr;
std::unique_ptr<StreamQuiescer> UsmConformerGpuTest::quiescer_;
std::unique_ptr<PhysicalPageReservoir> UsmConformerGpuTest::reservoir_;
std::unique_ptr<ScratchArena> UsmConformerGpuTest::local_scratch_;
std::unique_ptr<ScratchArena> UsmConformerGpuTest::encoder_scratch_;
CudaDeviceArena UsmConformerGpuTest::cublas_ws_;
std::unique_ptr<CublasLtPipelineState> UsmConformerGpuTest::cublas_state_;
std::unique_ptr<CublasLtExecutor> UsmConformerGpuTest::cublas_;
PinnedWarpArena UsmConformerGpuTest::pinned_audio_;
AudioWeightSource UsmConformerGpuTest::host_src_;
CudaDeviceArena UsmConformerGpuTest::vram_audio_;
AudioWeightSource UsmConformerGpuTest::vram_src_;
std::atomic<size_t> UsmConformerGpuTest::last_released_pages_{0U};
std::atomic<size_t> UsmConformerGpuTest::total_release_calls_{0U};

TEST_F(UsmConformerGpuTest, GoldenBisectableVramAndEncoderRegionParity) {
    struct CaseSpec {
        const char* id;
        int expected_mel;
        int expected_tokens;
        bool has_stage_traces;
    };
    const std::array<CaseSpec, 4U> cases{{
        {.id = "aud_short_44k",
         .expected_mel = 79,
         .expected_tokens = 20,
         .has_stage_traces = true},
        {.id = "aud_medium_48k",
         .expected_mel = 399,
         .expected_tokens = 100,
         .has_stage_traces = true},
        {.id = "aud_long_30s",
         .expected_mel = 2999,
         .expected_tokens = 750,
         .has_stage_traces = false},
        {.id = "aud_silence", .expected_mel = 49, .expected_tokens = 13, .has_stage_traces = false},
    }};

    const UsmConformerConfig cfg{};
    constexpr size_t kMaxOutElems = 750U * kOutDim;
    auto out_buf_res = CudaDeviceArena::allocate(kMaxOutElems * sizeof(__nv_bfloat16));
    ASSERT_TRUE(out_buf_res.ok()) << out_buf_res.error;
    auto* const d_out = static_cast<__nv_bfloat16*>(out_buf_res.value->data());

    for (const CaseSpec& cs : cases) {
        const std::string mel_key = std::format("audio.{}.mel128_f32", cs.id);
        const GoldenTensorEntry* mel_entry = golden_->find_tensor(mel_key);
        ASSERT_NE(mel_entry, nullptr) << mel_key;
        ASSERT_EQ(mel_entry->shape.size(), 2U);
        ASSERT_EQ(mel_entry->shape[0], static_cast<uint64_t>(cs.expected_mel));
        ASSERT_EQ(mel_entry->shape[1], 128ULL);

        auto mel_res = golden_->read_f32(mel_key);
        ASSERT_TRUE(mel_res.ok()) << mel_res.error;
        const std::array<AudioMelClipInput, 1U> clips{{
            {.mel_frames = cs.expected_mel,
             .host_mel128 = mel_res.value->data(),
             .mel128_floats = mel_res.value->size()},
        }};

        int tot_mel = 0;
        int tot_tok = 0;
        ASSERT_EQ(UsmConformerAudio::validate_clips(cfg, clips, tot_mel, tot_tok), WARP_OK);
        ASSERT_EQ(tot_mel, cs.expected_mel);
        ASSERT_EQ(tot_tok, cs.expected_tokens);

        const size_t out_elems = static_cast<size_t>(tot_tok) * kOutDim;
        const auto run_mode = [&](const AudioWeightSource& src, std::string_view tag,
                                  bool record_dma_ev, std::vector<double>& out_f64,
                                  UsmConformerRunStats& stats) {
            std::unordered_map<std::string, std::vector<double>> traces;
            UsmConformerTraceHooks hooks{};
            if (cs.has_stage_traces) {
                hooks.on_sscp_out = [&](const void* p, int r, int c, bool f32, cudaStream_t s) {
                    traces[std::format("audio.{}.sscp_out", cs.id)] =
                        download_to_f64(p, r, c, f32, s);
                };
                hooks.on_layer_attn_out = [&](int l, const void* p, int r, int c, bool f32,
                                              cudaStream_t s) {
                    if (l == 0) {
                        traces[std::format("audio.{}.conformer_layer0_attn_out", cs.id)] =
                            download_to_f64(p, r, c, f32, s);
                    }
                };
                hooks.on_layer_out = [&](int l, const void* p, int r, int c, bool f32,
                                         cudaStream_t s) {
                    if (l == 0) {
                        traces[std::format("audio.{}.conformer_layer0_out", cs.id)] =
                            download_to_f64(p, r, c, f32, s);
                    }
                };
                hooks.on_output_proj = [&](const void* p, int r, int c, bool f32, cudaStream_t s) {
                    traces[std::format("audio.{}.conformer_output_proj", cs.id)] =
                        download_to_f64(p, r, c, f32, s);
                };
            }

            cudaEvent_t dma_ev = nullptr;
            if (record_dma_ev) {
                ASSERT_EQ(cudaEventCreateWithFlags(&dma_ev, cudaEventDisableTiming), cudaSuccess);
            }

            fill_bf16_sentinel(d_out, out_elems, compute_stream_);
            ASSERT_EQ(UsmConformerAudio::encode(cfg, src, clips, d_out, encoder_scratch_.get(),
                                                local_scratch_.get(), *cublas_, *cublas_state_,
                                                compute_stream_, copy_stream_, dma_ev,
                                                cs.has_stage_traces ? &hooks : nullptr, &stats),
                      WARP_OK)
                << tag;
            if (dma_ev != nullptr) {
                ASSERT_EQ(cudaEventSynchronize(dma_ev), cudaSuccess);
                ASSERT_EQ(cudaEventDestroy(dma_ev), cudaSuccess);
            }
            ASSERT_NO_FATAL_FAILURE(
                assert_no_sentinel_and_finite(d_out, out_elems, compute_stream_, tag, out_f64));

            if (cs.has_stage_traces) {
                // Empirically verified HF CPU-BF16 / FP32 vs CUDA-BF16 golden floors
                // (aud_medium_48k: HF CPU-BF16 0.99932/0.99946, HF FP32 0.99927/0.99934).
                ASSERT_NO_FATAL_FAILURE(check_golden_stage(
                    *golden_, std::format("audio.{}.sscp_out", cs.id),
                    traces[std::format("audio.{}.sscp_out", cs.id)], 0.99999, tag));
                ASSERT_NO_FATAL_FAILURE(check_golden_stage(
                    *golden_, std::format("audio.{}.conformer_layer0_attn_out", cs.id),
                    traces[std::format("audio.{}.conformer_layer0_attn_out", cs.id)], 0.99999,
                    tag));
                ASSERT_NO_FATAL_FAILURE(check_golden_stage(
                    *golden_, std::format("audio.{}.conformer_layer0_out", cs.id),
                    traces[std::format("audio.{}.conformer_layer0_out", cs.id)], 0.99995, tag));
                ASSERT_NO_FATAL_FAILURE(check_golden_stage(
                    *golden_, std::format("audio.{}.conformer_output_proj", cs.id),
                    traces[std::format("audio.{}.conformer_output_proj", cs.id)], 0.9994, tag));
            }
            ASSERT_NO_FATAL_FAILURE(check_golden_stage(
                *golden_, std::format("audio.{}.embed_audio_out", cs.id), out_f64, 0.9995, tag));
        };

        // 1. VRAM-resident mode (must allocate from local_scratch_ with 0 EncoderRegion borrows).
        std::vector<double> vram_out;
        UsmConformerRunStats vram_stats{};
        ASSERT_NO_FATAL_FAILURE(run_mode(vram_src_, std::format("{}_vram", cs.id),
                                         !cs.has_stage_traces, vram_out, vram_stats));
        EXPECT_EQ(vram_stats.encoder_borrowed_pages, 0U) << cs.id;
        EXPECT_EQ(encoder_scratch_->encoder_mapped_pages(), 0U) << cs.id;

        // 2. EncoderRegion double-slot streaming mode.
        const size_t rel_before = total_release_calls_.load(std::memory_order_acquire);
        std::vector<double> enc_out;
        UsmConformerRunStats enc_stats{};
        ASSERT_NO_FATAL_FAILURE(
            run_mode(host_src_, std::format("{}_enc_2slot", cs.id), false, enc_out, enc_stats));
        EXPECT_GT(enc_stats.encoder_borrowed_pages, 0U) << cs.id;
        EXPECT_LE(enc_stats.encoder_borrowed_pages, 160U) << cs.id;
        EXPECT_EQ(encoder_scratch_->encoder_mapped_pages(), 0U) << cs.id;
        EXPECT_EQ(total_release_calls_.load(std::memory_order_acquire), rel_before + 1U) << cs.id;
        EXPECT_EQ(last_released_pages_.load(std::memory_order_acquire),
                  enc_stats.encoder_borrowed_pages)
            << cs.id;

        // 3. Exact VRAM vs EncoderRegion parity.
        const std::array<uint64_t, 2U> out_shape{static_cast<uint64_t>(tot_tok),
                                                 static_cast<uint64_t>(kOutDim)};
        const CompareReport parity = compare_tensors(vram_out, enc_out, out_shape);
        EXPECT_GT(parity.metrics.cosine_similarity, 0.999999) << cs.id;
        EXPECT_LT(parity.metrics.max_abs_err, 1.0e-5) << cs.id;
    }

    // 4. VRAM-mode activation-only EncoderRegion fallback when local_scratch_ is full.
    {
        auto mel_res = golden_->read_f32("audio.aud_medium_48k.mel128_f32");
        ASSERT_TRUE(mel_res.ok()) << mel_res.error;
        const std::array<AudioMelClipInput, 1U> clips{{
            {.mel_frames = 399,
             .host_mel128 = mel_res.value->data(),
             .mel128_floats = mel_res.value->size()},
        }};
        const ScratchMark mark = local_scratch_->mark();
        const uint64_t fill_bytes = local_scratch_->remaining_bytes() - (1ULL * 1024ULL * 1024ULL);
        ASSERT_TRUE(local_scratch_->alloc(fill_bytes, kAudioAlignBytes).ok());

        UsmConformerRunStats fb_stats{};
        const size_t out_elems = 100U * kOutDim;
        fill_bf16_sentinel(d_out, out_elems, compute_stream_);
        ASSERT_EQ(UsmConformerAudio::encode(cfg, vram_src_, clips, d_out, encoder_scratch_.get(),
                                            local_scratch_.get(), *cublas_, *cublas_state_,
                                            compute_stream_, copy_stream_, nullptr, nullptr,
                                            &fb_stats),
                  WARP_OK);
        std::vector<double> fb_out;
        ASSERT_NO_FATAL_FAILURE(assert_no_sentinel_and_finite(d_out, out_elems, compute_stream_,
                                                              "vram_act_fallback", fb_out));
        ASSERT_NO_FATAL_FAILURE(check_golden_stage(*golden_, "audio.aud_medium_48k.embed_audio_out",
                                                   fb_out, 0.9995, "vram_act_fallback"));
        EXPECT_GT(fb_stats.encoder_borrowed_pages, 0U);
        EXPECT_EQ(encoder_scratch_->encoder_mapped_pages(), 0U);
        ASSERT_EQ(local_scratch_->reset(mark), WARP_OK);
    }
}

TEST_F(UsmConformerGpuTest, MultiClipBatchMatchesIndividualAndZeroCrossClipBleed) {
    auto mel_short = golden_->read_f32("audio.aud_short_44k.mel128_f32");
    auto mel_med = golden_->read_f32("audio.aud_medium_48k.mel128_f32");
    auto mel_sil = golden_->read_f32("audio.aud_silence.mel128_f32");
    ASSERT_TRUE(mel_short.ok()) << mel_short.error;
    ASSERT_TRUE(mel_med.ok()) << mel_med.error;
    ASSERT_TRUE(mel_sil.ok()) << mel_sil.error;

    const AudioMelClipInput c_short{.mel_frames = 79,
                                    .host_mel128 = mel_short.value->data(),
                                    .mel128_floats = mel_short.value->size()};
    const AudioMelClipInput c_med{.mel_frames = 399,
                                  .host_mel128 = mel_med.value->data(),
                                  .mel128_floats = mel_med.value->size()};
    const AudioMelClipInput c_sil{.mel_frames = 49,
                                  .host_mel128 = mel_sil.value->data(),
                                  .mel128_floats = mel_sil.value->size()};

    const UsmConformerConfig cfg{};
    constexpr int kTotTok = 20 + 100 + 13;
    auto out_buf_res =
        CudaDeviceArena::allocate(static_cast<size_t>(kTotTok) * kOutDim * sizeof(__nv_bfloat16));
    ASSERT_TRUE(out_buf_res.ok()) << out_buf_res.error;
    auto* const d_out = static_cast<__nv_bfloat16*>(out_buf_res.value->data());

    const auto run_single = [&](const AudioMelClipInput& clip, int tokens,
                                std::vector<double>& out_f64) {
        const std::array<AudioMelClipInput, 1U> arr{clip};
        const size_t elems = static_cast<size_t>(tokens) * kOutDim;
        fill_bf16_sentinel(d_out, elems, compute_stream_);
        ASSERT_EQ(UsmConformerAudio::encode(cfg, vram_src_, arr, d_out, encoder_scratch_.get(),
                                            local_scratch_.get(), *cublas_, *cublas_state_,
                                            compute_stream_, copy_stream_),
                  WARP_OK);
        ASSERT_NO_FATAL_FAILURE(
            assert_no_sentinel_and_finite(d_out, elems, compute_stream_, "single_ref", out_f64));
    };

    std::vector<double> ref_short;
    std::vector<double> ref_med;
    std::vector<double> ref_sil;
    ASSERT_NO_FATAL_FAILURE(run_single(c_short, 20, ref_short));
    ASSERT_NO_FATAL_FAILURE(run_single(c_med, 100, ref_med));
    ASSERT_NO_FATAL_FAILURE(run_single(c_sil, 13, ref_sil));

    const std::array<AudioMelClipInput, 3U> batch{c_short, c_med, c_sil};
    const auto verify_batch = [&](const AudioWeightSource& src, std::string_view tag) {
        const size_t total_elems = static_cast<size_t>(kTotTok) * kOutDim;
        fill_bf16_sentinel(d_out, total_elems, compute_stream_);
        ASSERT_EQ(UsmConformerAudio::encode(cfg, src, batch, d_out, encoder_scratch_.get(),
                                            local_scratch_.get(), *cublas_, *cublas_state_,
                                            compute_stream_, copy_stream_),
                  WARP_OK)
            << tag;
        std::vector<double> batch_out;
        ASSERT_NO_FATAL_FAILURE(
            assert_no_sentinel_and_finite(d_out, total_elems, compute_stream_, tag, batch_out));
        EXPECT_EQ(encoder_scratch_->encoder_mapped_pages(), 0U) << tag;

        const auto check_slice = [&](std::span<const double> ref, int tok_off, int tok_cnt,
                                     std::string_view name) {
            const size_t start = static_cast<size_t>(tok_off) * kOutDim;
            const size_t len = static_cast<size_t>(tok_cnt) * kOutDim;
            const std::array<uint64_t, 2U> sh{static_cast<uint64_t>(tok_cnt),
                                              static_cast<uint64_t>(kOutDim)};
            const CompareReport rep =
                compare_tensors(ref, std::span<const double>(batch_out).subspan(start, len), sh);
            EXPECT_GT(rep.metrics.cosine_similarity, 0.999999) << tag << " " << name;
            EXPECT_LT(rep.metrics.max_abs_err, 1.0e-5) << tag << " " << name;
        };
        check_slice(ref_short, 0, 20, "aud_short_44k");
        check_slice(ref_med, 20, 100, "aud_medium_48k");
        check_slice(ref_sil, 120, 13, "aud_silence");
    };

    ASSERT_NO_FATAL_FAILURE(verify_batch(vram_src_, "multi_vram"));
    ASSERT_NO_FATAL_FAILURE(verify_batch(host_src_, "multi_enc_2slot"));
}

TEST_F(UsmConformerGpuTest, NegativeRedControlsAndZeroPageLeak) {
    auto mel_short = golden_->read_f32("audio.aud_short_44k.mel128_f32");
    ASSERT_TRUE(mel_short.ok()) << mel_short.error;

    const UsmConformerConfig cfg{};
    constexpr size_t kOutElems = 20U * kOutDim;
    auto out_buf_res = CudaDeviceArena::allocate((kOutElems * sizeof(__nv_bfloat16)) + 256U);
    ASSERT_TRUE(out_buf_res.ok()) << out_buf_res.error;
    auto* const d_out = static_cast<__nv_bfloat16*>(out_buf_res.value->data());

    fill_bf16_sentinel(d_out, kOutElems, compute_stream_);
    ASSERT_EQ(cudaStreamSynchronize(compute_stream_), cudaSuccess);
    const size_t releases_before = total_release_calls_.load(std::memory_order_acquire);

    // 1. Empty clips.
    EXPECT_EQ(UsmConformerAudio::encode(cfg, host_src_, {}, d_out, encoder_scratch_.get(),
                                        local_scratch_.get(), *cublas_, *cublas_state_,
                                        compute_stream_, copy_stream_),
              WARP_ERR_INVALID_ARG);

    // 2. Zero mel frames and exceeding 2999 mel frames.
    std::vector<float> dummy_over(3000U * 128U, 0.0F);
    const std::array<AudioMelClipInput, 1U> bad_zero{{
        {.mel_frames = 0, .host_mel128 = mel_short.value->data(), .mel128_floats = 0U},
    }};
    EXPECT_EQ(UsmConformerAudio::encode(cfg, host_src_, bad_zero, d_out, encoder_scratch_.get(),
                                        local_scratch_.get(), *cublas_, *cublas_state_,
                                        compute_stream_, copy_stream_),
              WARP_ERR_INVALID_ARG);

    const std::array<AudioMelClipInput, 1U> bad_over{{
        {.mel_frames = 3000, .host_mel128 = dummy_over.data(), .mel128_floats = dummy_over.size()},
    }};
    EXPECT_EQ(UsmConformerAudio::encode(cfg, host_src_, bad_over, d_out, encoder_scratch_.get(),
                                        local_scratch_.get(), *cublas_, *cublas_state_,
                                        compute_stream_, copy_stream_),
              WARP_ERR_INVALID_ARG);

    // 3. Float count mismatch and null host pointer.
    const std::array<AudioMelClipInput, 1U> bad_len{{
        {.mel_frames = 79,
         .host_mel128 = mel_short.value->data(),
         .mel128_floats = mel_short.value->size() - 128U},
    }};
    EXPECT_EQ(UsmConformerAudio::encode(cfg, host_src_, bad_len, d_out, encoder_scratch_.get(),
                                        local_scratch_.get(), *cublas_, *cublas_state_,
                                        compute_stream_, copy_stream_),
              WARP_ERR_INVALID_ARG);

    const std::array<AudioMelClipInput, 1U> bad_null{{
        {.mel_frames = 79, .host_mel128 = nullptr, .mel128_floats = mel_short.value->size()},
    }};
    EXPECT_EQ(UsmConformerAudio::encode(cfg, host_src_, bad_null, d_out, encoder_scratch_.get(),
                                        local_scratch_.get(), *cublas_, *cublas_state_,
                                        compute_stream_, copy_stream_),
              WARP_ERR_INVALID_ARG);

    // 4. Misaligned d_out_embeds (not 256 B-aligned).
    const std::array<AudioMelClipInput, 1U> valid_clip{{
        {.mel_frames = 79,
         .host_mel128 = mel_short.value->data(),
         .mel128_floats = mel_short.value->size()},
    }};
    EXPECT_EQ(UsmConformerAudio::encode(cfg, host_src_, valid_clip, d_out + 1,
                                        encoder_scratch_.get(), local_scratch_.get(), *cublas_,
                                        *cublas_state_, compute_stream_, copy_stream_),
              WARP_ERR_INVALID_ARG);

    // 5. EncoderRegion mode with null encoder_region_scratch, and invalid (default-constructed)
    //    local_act_scratch / encoder_region_scratch must fail cleanly without borrowing.
    EXPECT_EQ(UsmConformerAudio::encode(cfg, host_src_, valid_clip, d_out, nullptr,
                                        local_scratch_.get(), *cublas_, *cublas_state_,
                                        compute_stream_, copy_stream_),
              WARP_ERR_INVALID_ARG);

    ScratchArena uninit_scratch;
    EXPECT_EQ(UsmConformerAudio::encode(cfg, vram_src_, valid_clip, d_out, encoder_scratch_.get(),
                                        &uninit_scratch, *cublas_, *cublas_state_, compute_stream_,
                                        copy_stream_),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(UsmConformerAudio::encode(cfg, host_src_, valid_clip, d_out, &uninit_scratch,
                                        local_scratch_.get(), *cublas_, *cublas_state_,
                                        compute_stream_, copy_stream_),
              WARP_ERR_INVALID_ARG);

    // 6. Positive sentinel red control: verify all rejected calls left output sentinel intact and
    //    zero pages leaked.
    std::vector<__nv_bfloat16> h_check(kOutElems);
    ASSERT_EQ(cudaMemcpy(h_check.data(), d_out, kOutElems * sizeof(__nv_bfloat16),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    for (size_t i = 0U; i < kOutElems; ++i) {
        ASSERT_EQ(bf16_to_u16(h_check[i]), kSentinelBf16Bits);
    }
    EXPECT_EQ(encoder_scratch_->encoder_mapped_pages(), 0U);
    EXPECT_EQ(total_release_calls_.load(std::memory_order_acquire), releases_before);

    // 7. Positive red control for bad logit_cap mutation: invalid cap must be caught cleanly.
    UsmConformerConfig bad_cfg = cfg;
    bad_cfg.attention_logit_cap = 0.0F;
    EXPECT_EQ(UsmConformerAudio::encode(bad_cfg, vram_src_, valid_clip, d_out,
                                        encoder_scratch_.get(), local_scratch_.get(), *cublas_,
                                        *cublas_state_, compute_stream_, copy_stream_),
              WARP_ERR_INVALID_ARG);
}

TEST_F(UsmConformerGpuTest, GateB1ToB4ParityAndLatencyTelemetry) {
    const UsmConformerConfig cfg{};
    const AudioLayerDeviceView lw0 = [&]() {
        AudioStreamSession s;
        AudioStreamSessionConfig scfg{};
        scfg.activation_bytes = 256U;
        EXPECT_EQ(s.init(vram_src_, scfg, encoder_scratch_.get(), local_scratch_.get()), WARP_OK);
        AudioLayerDeviceView view{};
        EXPECT_EQ(s.acquire_layer(0, view, compute_stream_), WARP_OK);
        s.finish(true, compute_stream_, copy_stream_);
        return view;
    }();
    const AudioNonLayerDeviceView nlv = [&]() {
        AudioStreamSession s;
        AudioStreamSessionConfig scfg{};
        scfg.activation_bytes = 256U;
        EXPECT_EQ(s.init(vram_src_, scfg, encoder_scratch_.get(), local_scratch_.get()), WARP_OK);
        const AudioNonLayerDeviceView view = s.non_layer_view();
        s.finish(true, compute_stream_, copy_stream_);
        return view;
    }();

    // Load 30s mel clip (2999 frames -> 750 soft tokens) for realistic peak-size Gate B checks.
    auto mel30_res = golden_->read_f32("audio.aud_long_30s.mel128_f32");
    ASSERT_TRUE(mel30_res.ok()) << mel30_res.error;
    constexpr int kMel30 = 2999;
    constexpr int kT1_30 = 1500;
    constexpr int kT2_30 = 750;
    constexpr int kBlocks30 = (kT2_30 + 11) / 12; // 63

    // ---- Gate B3: Fused SSCP Conv2d+LN+ReLU vs im2col + cuBLASLt + LN + ReLU ----
    {
        const std::array<CublasLtPrepareSpec, 1U> l1_spec{{
            {.key =
                 CublasLtAlgoKey{
                     .precision = CublasLtPrecision::BF16,
                     .n = 32ULL,
                     .k = 1152ULL,
                     .regime = CublasLtRegime::Prefill,
                     .output_dtype = CublasLtOutputDtype::BF16,
                     .output_layout = CublasLtOutputLayout::RowMajor,
                     .pointer_mode = CublasLtPointerMode::Host,
                 }},
        }};
        ASSERT_EQ(cublas_->prepare(*cublas_state_, l1_spec, compute_stream_), WARP_OK);

        auto d_mel = CudaDeviceArena::allocate(mel30_res.value->size() * sizeof(float));
        auto d_clip = CudaDeviceArena::allocate(sizeof(detail::AudioClipDesc));
        auto d_l0 = CudaDeviceArena::allocate(static_cast<size_t>(kT1_30) * 64U * 128U *
                                              sizeof(__nv_bfloat16));
        auto d_l1_fused =
            CudaDeviceArena::allocate(static_cast<size_t>(kT2_30) * 1024U * sizeof(__nv_bfloat16));
        auto d_l1_col = CudaDeviceArena::allocate(static_cast<size_t>(kT2_30) * 32U * 1152U *
                                                  sizeof(__nv_bfloat16));
        auto d_l1_gemm =
            CudaDeviceArena::allocate(static_cast<size_t>(kT2_30) * 1024U * sizeof(__nv_bfloat16));
        auto d_l1_unfused =
            CudaDeviceArena::allocate(static_cast<size_t>(kT2_30) * 1024U * sizeof(__nv_bfloat16));
        ASSERT_TRUE(d_mel.ok() && d_clip.ok() && d_l0.ok() && d_l1_fused.ok() && d_l1_col.ok() &&
                    d_l1_gemm.ok() && d_l1_unfused.ok());

        const detail::AudioClipDesc h_clip{
            .mel_offset = 0,
            .mel_frames = kMel30,
            .t1_offset = 0,
            .t1_frames = kT1_30,
            .t2_offset = 0,
            .t2_frames = kT2_30,
        };
        ASSERT_EQ(cudaMemcpyAsync(d_mel.value->data(), mel30_res.value->data(),
                                  mel30_res.value->size() * sizeof(float), cudaMemcpyHostToDevice,
                                  compute_stream_),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(d_clip.value->data(), &h_clip, sizeof(h_clip),
                                  cudaMemcpyHostToDevice, compute_stream_),
                  cudaSuccess);

        const float l0_ms = measure_ms(compute_stream_, 20, [&]() {
            ASSERT_EQ(detail::launch_conformer_sscp_layer0_bf16(
                          static_cast<const float*>(d_mel.value->data()),
                          static_cast<const detail::AudioClipDesc*>(d_clip.value->data()), 1,
                          kT1_30, nlv.sscp_layer0_conv, nlv.sscp_layer0_norm,
                          static_cast<__nv_bfloat16*>(d_l0.value->data()), cfg.rms_norm_eps,
                          compute_stream_),
                      WARP_OK);
        });
        const float l1_fused_ms = measure_ms(compute_stream_, 20, [&]() {
            ASSERT_EQ(detail::launch_conformer_sscp_layer1_bf16(
                          static_cast<const __nv_bfloat16*>(d_l0.value->data()),
                          static_cast<const detail::AudioClipDesc*>(d_clip.value->data()), 1,
                          kT2_30, nlv.sscp_layer1_conv, nlv.sscp_layer1_norm,
                          static_cast<__nv_bfloat16*>(d_l1_fused.value->data()), cfg.rms_norm_eps,
                          compute_stream_),
                      WARP_OK);
        });
        const float l1_unfused_ms = measure_ms(compute_stream_, 20, [&]() {
            test_sscp_l1_im2col_kernel<<<dim3(kT2_30 * 32U), dim3(128U), 0U, compute_stream_>>>(
                static_cast<const __nv_bfloat16*>(d_l0.value->data()), kT1_30, kT2_30,
                static_cast<__nv_bfloat16*>(d_l1_col.value->data()));
            const CublasLtOperands ops{
                .m = static_cast<uint64_t>(kT2_30) * 32ULL,
                .weight = reinterpret_cast<const std::byte*>(nlv.sscp_layer1_conv),
                .activation = static_cast<const std::byte*>(d_l1_col.value->data()),
                .output = static_cast<std::byte*>(d_l1_gemm.value->data()),
                .alpha = 1.0F,
                .beta = 0.0F,
            };
            ASSERT_EQ(cublas_->execute(*cublas_state_, l1_spec[0].key, ops, compute_stream_),
                      WARP_OK);
            test_sscp_l1_ln_relu_kernel<<<dim3(kT2_30 * 32U), dim3(32U), 0U, compute_stream_>>>(
                static_cast<const __nv_bfloat16*>(d_l1_gemm.value->data()), nlv.sscp_layer1_norm,
                static_cast<__nv_bfloat16*>(d_l1_unfused.value->data()), cfg.rms_norm_eps);
        });

        const auto f_out =
            download_to_f64(d_l1_fused.value->data(), kT2_30, 1024, false, compute_stream_);
        const auto u_out =
            download_to_f64(d_l1_unfused.value->data(), kT2_30, 1024, false, compute_stream_);
        const std::array<uint64_t, 2U> sh{kT2_30, 1024};
        const CompareReport rep = compare_tensors(u_out, f_out, sh);
        EXPECT_GT(rep.metrics.cosine_similarity, 0.99999);
        std::cout << std::format("[Gate B3 SSCP 30s] layer0={:.3f} ms | layer1 fused={:.3f} ms vs "
                                 "im2col+cuBLASLt={:.3f} ms (cos={:.7f})\n",
                                 l0_ms, l1_fused_ms, l1_unfused_ms, rep.metrics.cosine_similarity);
    }

    // ---- Gate B1: Fused 12x24 local attention vs unfused HBM baseline (30s, 750 tok) ----
    {
        const size_t qkv_elems = static_cast<size_t>(kT2_30) * kHiddenSize;
        const size_t rel_elems = 13U * kHiddenSize;
        std::vector<__nv_bfloat16> h_q(qkv_elems);
        std::vector<__nv_bfloat16> h_k(qkv_elems);
        std::vector<__nv_bfloat16> h_v(qkv_elems);
        std::vector<__nv_bfloat16> h_r(rel_elems);
        for (size_t i = 0U; i < qkv_elems; ++i) {
            h_q[i] = __float2bfloat16_rn(std::sin(static_cast<float>(i) * 0.013F) * 2.5F);
            h_k[i] = __float2bfloat16_rn(std::cos(static_cast<float>(i) * 0.017F) * 2.5F);
            h_v[i] = __float2bfloat16_rn(std::sin(static_cast<float>(i) * 0.023F) * 1.5F);
        }
        for (size_t i = 0U; i < rel_elems; ++i) {
            h_r[i] = __float2bfloat16_rn(std::cos(static_cast<float>(i) * 0.031F) * 1.0F);
        }

        std::vector<detail::AudioAttnBlockDesc> h_blks;
        h_blks.reserve(kBlocks30);
        for (int b = 0; b < kBlocks30; ++b) {
            h_blks.push_back({.clip_offset = 0, .clip_len = kT2_30, .q_start = b * 12, .pad0 = 0});
        }

        auto d_q = CudaDeviceArena::allocate(qkv_elems * sizeof(__nv_bfloat16));
        auto d_k = CudaDeviceArena::allocate(qkv_elems * sizeof(__nv_bfloat16));
        auto d_v = CudaDeviceArena::allocate(qkv_elems * sizeof(__nv_bfloat16));
        auto d_r = CudaDeviceArena::allocate(rel_elems * sizeof(__nv_bfloat16));
        auto d_b = CudaDeviceArena::allocate(h_blks.size() * sizeof(detail::AudioAttnBlockDesc));
        auto d_of = CudaDeviceArena::allocate(qkv_elems * sizeof(__nv_bfloat16));
        auto d_ou = CudaDeviceArena::allocate(qkv_elems * sizeof(__nv_bfloat16));
        auto d_logits = CudaDeviceArena::allocate(static_cast<size_t>(kBlocks30) * 8U * 12U * 24U *
                                                  sizeof(float));
        ASSERT_TRUE(d_q.ok() && d_k.ok() && d_v.ok() && d_r.ok() && d_b.ok() && d_of.ok() &&
                    d_ou.ok() && d_logits.ok());

        ASSERT_EQ(cudaMemcpy(d_q.value->data(), h_q.data(), qkv_elems * 2U, cudaMemcpyHostToDevice),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_k.value->data(), h_k.data(), qkv_elems * 2U, cudaMemcpyHostToDevice),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_v.value->data(), h_v.data(), qkv_elems * 2U, cudaMemcpyHostToDevice),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_r.value->data(), h_r.data(), rel_elems * 2U, cudaMemcpyHostToDevice),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_b.value->data(), h_blks.data(),
                             h_blks.size() * sizeof(detail::AudioAttnBlockDesc),
                             cudaMemcpyHostToDevice),
                  cudaSuccess);

        const float fused_ms = measure_ms(compute_stream_, 50, [&]() {
            ASSERT_EQ(detail::launch_conformer_local_attn_12x24_bf16(
                          static_cast<const __nv_bfloat16*>(d_q.value->data()),
                          static_cast<const __nv_bfloat16*>(d_k.value->data()),
                          static_cast<const __nv_bfloat16*>(d_v.value->data()),
                          static_cast<const __nv_bfloat16*>(d_r.value->data()), lw0.per_dim_scale,
                          nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                          static_cast<const detail::AudioAttnBlockDesc*>(d_b.value->data()),
                          kBlocks30, static_cast<__nv_bfloat16*>(d_of.value->data()),
                          cfg.attention_logit_cap, cfg.attention_invalid_logits_value, false,
                          compute_stream_),
                      WARP_OK);
        });
        const float unfused_ms = measure_ms(compute_stream_, 50, [&]() {
            test_unfused_attn_logits_kernel<<<dim3(kBlocks30, 8U), dim3(288U), 0U,
                                              compute_stream_>>>(
                static_cast<const __nv_bfloat16*>(d_q.value->data()),
                static_cast<const __nv_bfloat16*>(d_k.value->data()),
                static_cast<const __nv_bfloat16*>(d_r.value->data()), lw0.per_dim_scale,
                static_cast<const detail::AudioAttnBlockDesc*>(d_b.value->data()),
                static_cast<float*>(d_logits.value->data()), cfg.attention_logit_cap,
                cfg.attention_invalid_logits_value);
            test_unfused_attn_softmax_pv_kernel<<<dim3(kBlocks30, 8U), dim3(128U), 0U,
                                                  compute_stream_>>>(
                static_cast<const float*>(d_logits.value->data()),
                static_cast<const __nv_bfloat16*>(d_v.value->data()),
                static_cast<const detail::AudioAttnBlockDesc*>(d_b.value->data()),
                static_cast<__nv_bfloat16*>(d_ou.value->data()));
        });

        const auto f_out =
            download_to_f64(d_of.value->data(), kT2_30, kHiddenSize, false, compute_stream_);
        const auto u_out =
            download_to_f64(d_ou.value->data(), kT2_30, kHiddenSize, false, compute_stream_);
        const std::array<uint64_t, 2U> sh{kT2_30, kHiddenSize};
        const CompareReport rep = compare_tensors(u_out, f_out, sh);
        EXPECT_GT(rep.metrics.cosine_similarity, 0.999999);
        std::cout << std::format(
            "[Gate B1 12x24 Attn 30s] fused={:.3f} ms vs unfused={:.3f} ms (cos={:.7f})\n",
            fused_ms, unfused_ms, rep.metrics.cosine_similarity);
    }

    // ---- Gate B2: ClippableLinear fused clamp vs standalone clamp (bit-exact!) ----
    {
        const size_t n_elems = static_cast<size_t>(kT2_30) * kFfnDim;
        std::vector<__nv_bfloat16> h_in(n_elems);
        for (size_t i = 0U; i < n_elems; ++i) {
            // Deliberately span beyond [-40, +40] so both input and output clamps trigger heavily.
            h_in[i] = __float2bfloat16_rn(std::sin(static_cast<float>(i) * 0.007F) * 60.0F);
        }
        auto d_in = CudaDeviceArena::allocate(n_elems * sizeof(__nv_bfloat16));
        auto d_fused = CudaDeviceArena::allocate(n_elems * sizeof(__nv_bfloat16));
        auto d_tmp = CudaDeviceArena::allocate(n_elems * sizeof(__nv_bfloat16));
        auto d_unfused = CudaDeviceArena::allocate(n_elems * sizeof(__nv_bfloat16));
        ASSERT_TRUE(d_in.ok() && d_fused.ok() && d_tmp.ok() && d_unfused.ok());
        ASSERT_EQ(cudaMemcpy(d_in.value->data(), h_in.data(), n_elems * 2U, cudaMemcpyHostToDevice),
                  cudaSuccess);

        const float fused_ms = measure_ms(compute_stream_, 50, [&]() {
            ASSERT_EQ(detail::launch_conformer_clamp_silu_clamp_bf16(
                          static_cast<const __nv_bfloat16*>(d_in.value->data()),
                          lw0.feed_forward1.ffw_layer_1.output_min,
                          lw0.feed_forward1.ffw_layer_1.output_max,
                          lw0.feed_forward1.ffw_layer_2.input_min,
                          lw0.feed_forward1.ffw_layer_2.input_max,
                          static_cast<__nv_bfloat16*>(d_fused.value->data()), kT2_30, kFfnDim,
                          compute_stream_),
                      WARP_OK);
        });
        const float unfused_ms = measure_ms(compute_stream_, 50, [&]() {
            ASSERT_EQ(detail::launch_conformer_clamp_bf16(
                          static_cast<const __nv_bfloat16*>(d_in.value->data()),
                          lw0.feed_forward1.ffw_layer_1.output_min,
                          lw0.feed_forward1.ffw_layer_1.output_max,
                          static_cast<__nv_bfloat16*>(d_tmp.value->data()), n_elems,
                          compute_stream_),
                      WARP_OK);
            const auto blk =
                static_cast<uint32_t>(std::min<size_t>(65535U, (n_elems + 255U) / 256U));
            test_plain_silu_bf16_kernel<<<dim3(blk), dim3(256U), 0U, compute_stream_>>>(
                static_cast<const __nv_bfloat16*>(d_tmp.value->data()),
                static_cast<__nv_bfloat16*>(d_unfused.value->data()), n_elems);
            ASSERT_EQ(detail::launch_conformer_clamp_bf16(
                          static_cast<const __nv_bfloat16*>(d_unfused.value->data()),
                          lw0.feed_forward1.ffw_layer_2.input_min,
                          lw0.feed_forward1.ffw_layer_2.input_max,
                          static_cast<__nv_bfloat16*>(d_unfused.value->data()), n_elems,
                          compute_stream_),
                      WARP_OK);
        });

        std::vector<uint16_t> h_f(n_elems);
        std::vector<uint16_t> h_u(n_elems);
        ASSERT_EQ(
            cudaMemcpy(h_f.data(), d_fused.value->data(), n_elems * 2U, cudaMemcpyDeviceToHost),
            cudaSuccess);
        ASSERT_EQ(
            cudaMemcpy(h_u.data(), d_unfused.value->data(), n_elems * 2U, cudaMemcpyDeviceToHost),
            cudaSuccess);
        size_t diff_bits = 0U;
        for (size_t i = 0U; i < n_elems; ++i) {
            if (h_f[i] != h_u[i]) {
                ++diff_bits;
            }
        }
        EXPECT_EQ(diff_bits, 0U) << "Gate B2 fused clamp must be bit-exact with standalone clamp";
        std::cout << std::format(
            "[Gate B2 ClippableLinear 30s] fused={:.3f} ms vs standalone={:.3f} ms "
            "(diff_bits={})\n",
            fused_ms, unfused_ms, diff_bits);
    }

    // ---- Gate B4: Fused LConv1D vs split kernels (bit-exact!) ----
    {
        const size_t in_elems = static_cast<size_t>(kT2_30) * 2048U;
        const size_t out_elems = static_cast<size_t>(kT2_30) * 1024U;
        std::vector<__nv_bfloat16> h_in(in_elems);
        for (size_t i = 0U; i < in_elems; ++i) {
            h_in[i] = __float2bfloat16_rn(std::sin(static_cast<float>(i) * 0.011F) * 40.0F);
        }
        std::vector<int32_t> h_clip_start(kT2_30, 0);

        auto d_in = CudaDeviceArena::allocate(in_elems * 2U);
        auto d_cs = CudaDeviceArena::allocate(kT2_30 * sizeof(int32_t));
        auto d_fused = CudaDeviceArena::allocate(out_elems * 2U);
        auto d_in_c = CudaDeviceArena::allocate(in_elems * 2U);
        auto d_glu = CudaDeviceArena::allocate(out_elems * 2U);
        auto d_dw = CudaDeviceArena::allocate(out_elems * 2U);
        auto d_unfused = CudaDeviceArena::allocate(out_elems * 2U);
        ASSERT_TRUE(d_in.ok() && d_cs.ok() && d_fused.ok() && d_in_c.ok() && d_glu.ok() &&
                    d_dw.ok() && d_unfused.ok());
        ASSERT_EQ(
            cudaMemcpy(d_in.value->data(), h_in.data(), in_elems * 2U, cudaMemcpyHostToDevice),
            cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_cs.value->data(), h_clip_start.data(), kT2_30 * sizeof(int32_t),
                             cudaMemcpyHostToDevice),
                  cudaSuccess);

        const float fused_ms = measure_ms(compute_stream_, 50, [&]() {
            ASSERT_EQ(detail::launch_conformer_lconv1d_fused_bf16(
                          static_cast<const __nv_bfloat16*>(d_in.value->data()),
                          lw0.lconv_linear_start.output_min, lw0.lconv_linear_start.output_max,
                          lw0.lconv_depthwise_conv1d, lw0.lconv_conv_norm,
                          lw0.lconv_linear_end.input_min, lw0.lconv_linear_end.input_max,
                          static_cast<const int32_t*>(d_cs.value->data()),
                          static_cast<__nv_bfloat16*>(d_fused.value->data()), kT2_30,
                          cfg.gradient_clipping, cfg.rms_norm_eps, compute_stream_),
                      WARP_OK);
        });
        const float split_ms = measure_ms(compute_stream_, 50, [&]() {
            ASSERT_EQ(detail::launch_conformer_clamp_bf16(
                          static_cast<const __nv_bfloat16*>(d_in.value->data()),
                          lw0.lconv_linear_start.output_min, lw0.lconv_linear_start.output_max,
                          static_cast<__nv_bfloat16*>(d_in_c.value->data()), in_elems,
                          compute_stream_),
                      WARP_OK);
            test_lconv_glu_kernel<<<dim3(kT2_30), dim3(128U), 0U, compute_stream_>>>(
                static_cast<const __nv_bfloat16*>(d_in_c.value->data()),
                static_cast<__nv_bfloat16*>(d_glu.value->data()), kT2_30);
            test_lconv_dw_conv1d_kernel<<<dim3(kT2_30), dim3(128U), 0U, compute_stream_>>>(
                static_cast<const __nv_bfloat16*>(d_glu.value->data()), lw0.lconv_depthwise_conv1d,
                static_cast<const int32_t*>(d_cs.value->data()),
                static_cast<__nv_bfloat16*>(d_dw.value->data()), cfg.gradient_clipping);
            test_lconv_norm_silu_kernel<<<dim3(kT2_30), dim3(128U), 0U, compute_stream_>>>(
                static_cast<const __nv_bfloat16*>(d_dw.value->data()), lw0.lconv_conv_norm,
                static_cast<__nv_bfloat16*>(d_unfused.value->data()), cfg.rms_norm_eps);
            ASSERT_EQ(detail::launch_conformer_clamp_bf16(
                          static_cast<const __nv_bfloat16*>(d_unfused.value->data()),
                          lw0.lconv_linear_end.input_min, lw0.lconv_linear_end.input_max,
                          static_cast<__nv_bfloat16*>(d_unfused.value->data()), out_elems,
                          compute_stream_),
                      WARP_OK);
        });

        std::vector<uint16_t> h_f(out_elems);
        std::vector<uint16_t> h_u(out_elems);
        ASSERT_EQ(
            cudaMemcpy(h_f.data(), d_fused.value->data(), out_elems * 2U, cudaMemcpyDeviceToHost),
            cudaSuccess);
        ASSERT_EQ(
            cudaMemcpy(h_u.data(), d_unfused.value->data(), out_elems * 2U, cudaMemcpyDeviceToHost),
            cudaSuccess);
        size_t diff_bits = 0U;
        for (size_t i = 0U; i < out_elems; ++i) {
            if (h_f[i] != h_u[i]) {
                ++diff_bits;
            }
        }
        EXPECT_EQ(diff_bits, 0U) << "Gate B4 fused LConv1D must be bit-exact with split pipeline";
        std::cout << std::format(
            "[Gate B4 LConv1D 30s] fused={:.3f} ms vs split={:.3f} ms (diff_bits={})\n", fused_ms,
            split_ms, diff_bits);
    }

    // ---- End-to-End 1 s / 10 s / 30 s latency telemetry (VRAM vs EncoderRegion) ----
    {
        struct DurSpec {
            const char* label;
            int mel_frames;
        };
        const std::array<DurSpec, 3U> durs{{
            {.label = "1s", .mel_frames = 99},
            {.label = "10s", .mel_frames = 999},
            {.label = "30s", .mel_frames = 2999},
        }};
        auto d_out = CudaDeviceArena::allocate(750U * kOutDim * sizeof(__nv_bfloat16));
        ASSERT_TRUE(d_out.ok()) << d_out.error;

        for (const DurSpec& ds : durs) {
            const std::array<AudioMelClipInput, 1U> clips{{
                {.mel_frames = ds.mel_frames,
                 .host_mel128 = mel30_res.value->data(),
                 .mel128_floats = static_cast<size_t>(ds.mel_frames) * 128U},
            }};
            auto* const d_out_ptr = static_cast<__nv_bfloat16*>(d_out.value->data());
            const float vram_ms = measure_ms(compute_stream_, 10, [&]() {
                ASSERT_EQ(UsmConformerAudio::encode(cfg, vram_src_, clips, d_out_ptr,
                                                    encoder_scratch_.get(), local_scratch_.get(),
                                                    *cublas_, *cublas_state_, compute_stream_,
                                                    copy_stream_),
                          WARP_OK);
            });
            const float enc_ms = measure_ms(compute_stream_, 5, [&]() {
                ASSERT_EQ(UsmConformerAudio::encode(cfg, host_src_, clips, d_out_ptr,
                                                    encoder_scratch_.get(), local_scratch_.get(),
                                                    *cublas_, *cublas_state_, compute_stream_,
                                                    copy_stream_),
                          WARP_OK);
            });
            std::cout << std::format(
                "[UsmConformer E2E {:3s}] mel={:4d} tok={:3d} | VRAM={:.3f} ms | "
                "EncoderRegion={:.3f} ms\n",
                ds.label, ds.mel_frames, UsmConformerAudio::compute_sscp_tokens(ds.mel_frames),
                vram_ms, enc_ms);
        }
    }
}

} // namespace
} // namespace warp::encoders::usm_conformer
