#include "golden.hpp"
#include "unified_embedder/unified_embedder.hpp"
#include "warp/checked_math.hpp"
#include "warp/cublaslt_executor.hpp"
#include "warp/safetensors.hpp"
#include "warp/warp_loader.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace warp::encoders::unified_embedder {
namespace {

constexpr uint16_t kSentinelBf16Bits = 0x7F7FU;
constexpr size_t kCublasWorkspaceBytes = 32ULL * 1024ULL * 1024ULL;
constexpr int kPatchSide = 48;
constexpr int kPatchDim = 6912;
constexpr int kEmbedDim = 3840;
constexpr int kPosEmbSize = 1120;
constexpr int kAudioDim = 640;
constexpr float kLayerNormEps = 1.0e-5F;
constexpr float kRmsNormEps = 1.0e-6F;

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

[[nodiscard]] uint16_t bf16_to_u16(__nv_bfloat16 v) noexcept {
    uint16_t bits = 0U;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

[[nodiscard]] double round_bf16_f64(double v) noexcept {
    return static_cast<double>(__bfloat162float(__float2bfloat16_rn(static_cast<float>(v))));
}

[[nodiscard]] size_t align256(size_t bytes) noexcept {
    size_t out = 0U;
    (void)checked_align_up_pow2(bytes, kUnifiedAlignBytes, out);
    return out;
}

[[nodiscard]] uint32_t next_xorshift32(uint32_t& state) noexcept {
    state ^= state << 13U;
    state ^= state >> 17U;
    state ^= state << 5U;
    return state;
}

[[nodiscard]] float rand_signed_unit(uint32_t& rng) noexcept {
    return (static_cast<float>(next_xorshift32(rng) & 0xFFFFU) / 32768.0F) - 1.0F;
}

struct ScopedPinnedHost {
    void* ptr = nullptr;
    size_t bytes = 0U;

    ScopedPinnedHost() noexcept = default;
    ~ScopedPinnedHost() noexcept {
        if (ptr != nullptr) {
            (void)cudaFreeHost(ptr);
        }
    }
    ScopedPinnedHost(const ScopedPinnedHost&) = delete;
    ScopedPinnedHost& operator=(const ScopedPinnedHost&) = delete;

    void allocate(size_t n_bytes) {
        if (ptr != nullptr) {
            (void)cudaFreeHost(ptr);
            ptr = nullptr;
            bytes = 0U;
        }
        ASSERT_EQ(cudaHostAlloc(&ptr, n_bytes, cudaHostAllocPortable), cudaSuccess);
        bytes = n_bytes;
    }
};

struct SyntheticHostWeights {
    std::vector<__nv_bfloat16> ln1_w;
    std::vector<__nv_bfloat16> ln1_b;
    std::vector<__nv_bfloat16> dense_w;
    std::vector<__nv_bfloat16> dense_b;
    std::vector<__nv_bfloat16> ln2_w;
    std::vector<__nv_bfloat16> ln2_b;
    std::vector<__nv_bfloat16> pos_emb;
    std::vector<__nv_bfloat16> pos_norm_w;
    std::vector<__nv_bfloat16> pos_norm_b;
    std::vector<__nv_bfloat16> vis_proj_w;
    std::vector<__nv_bfloat16> aud_proj_w;
};

SyntheticHostWeights make_synthetic_weights(uint32_t seed, float dense_weight_scale) {
    uint32_t rng = seed;
    auto fill_vec = [&](size_t n, float scale, float offset = 0.0F) {
        std::vector<__nv_bfloat16> v(n);
        for (size_t i = 0U; i < n; ++i) {
            v[i] = __float2bfloat16_rn(offset + (rand_signed_unit(rng) * scale));
        }
        return v;
    };

    SyntheticHostWeights w{};
    w.ln1_w = fill_vec(kPatchDim, 0.25F, 1.0F);
    w.ln1_b = fill_vec(kPatchDim, 0.10F, 0.0F);
    w.dense_w = fill_vec(static_cast<size_t>(kEmbedDim) * kPatchDim, dense_weight_scale, 0.0F);
    w.dense_b = fill_vec(kEmbedDim, dense_weight_scale * 2.0F, 0.0F);
    w.ln2_w = fill_vec(kEmbedDim, 0.25F, 1.0F);
    w.ln2_b = fill_vec(kEmbedDim, 0.10F, 0.0F);
    w.pos_emb = fill_vec(static_cast<size_t>(kPosEmbSize) * 2U * kEmbedDim, 0.35F, 0.0F);
    w.pos_norm_w = fill_vec(kEmbedDim, 0.25F, 1.0F);
    w.pos_norm_b = fill_vec(kEmbedDim, 0.10F, 0.0F);
    w.vis_proj_w = fill_vec(static_cast<size_t>(kEmbedDim) * kEmbedDim, 0.04F, 0.0F);
    w.aud_proj_w = fill_vec(static_cast<size_t>(kEmbedDim) * kAudioDim, 0.08F, 0.0F);
    return w;
}

struct DeviceWeightPack {
    CudaDeviceArena arena;
    UnifiedVisionWeights vision{};
    UnifiedAudioWeights audio{};

    void upload(const SyntheticHostWeights& h, cudaStream_t stream) {
        const size_t bf16 = sizeof(__nv_bfloat16);
        size_t cursor = 0U;
        auto reserve = [&](size_t elems) -> size_t {
            const size_t off = cursor;
            cursor += align256(elems * bf16);
            return off;
        };

        const size_t off_ln1_w = reserve(h.ln1_w.size());
        const size_t off_ln1_b = reserve(h.ln1_b.size());
        const size_t off_dense_w = reserve(h.dense_w.size());
        const size_t off_dense_b = reserve(h.dense_b.size());
        const size_t off_ln2_w = reserve(h.ln2_w.size());
        const size_t off_ln2_b = reserve(h.ln2_b.size());
        const size_t off_pos_emb = reserve(h.pos_emb.size());
        const size_t off_pn_w = reserve(h.pos_norm_w.size());
        const size_t off_pn_b = reserve(h.pos_norm_b.size());
        const size_t off_vproj_w = reserve(h.vis_proj_w.size());
        const size_t off_aproj_w = reserve(h.aud_proj_w.size());

        auto arena_res = CudaDeviceArena::allocate(cursor);
        ASSERT_TRUE(arena_res.ok()) << arena_res.error;
        arena = std::move(*arena_res.value);
        auto* const base = static_cast<std::byte*>(arena.data());

        auto cp = [&](size_t off, const std::vector<__nv_bfloat16>& src) -> const __nv_bfloat16* {
            auto* dst = reinterpret_cast<__nv_bfloat16*>(base + off);
            EXPECT_EQ(
                cudaMemcpyAsync(dst, src.data(), src.size() * bf16, cudaMemcpyHostToDevice, stream),
                cudaSuccess);
            return dst;
        };

        vision.patch_ln1_weight = cp(off_ln1_w, h.ln1_w);
        vision.patch_ln1_bias = cp(off_ln1_b, h.ln1_b);
        vision.patch_dense_weight = cp(off_dense_w, h.dense_w);
        vision.patch_dense_bias = cp(off_dense_b, h.dense_b);
        vision.patch_ln2_weight = cp(off_ln2_w, h.ln2_w);
        vision.patch_ln2_bias = cp(off_ln2_b, h.ln2_b);
        vision.pos_embedding = cp(off_pos_emb, h.pos_emb);
        vision.pos_norm_weight = cp(off_pn_w, h.pos_norm_w);
        vision.pos_norm_bias = cp(off_pn_b, h.pos_norm_b);
        vision.embedding_projection_weight = cp(off_vproj_w, h.vis_proj_w);
        audio.embedding_projection_weight = cp(off_aproj_w, h.aud_proj_w);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    }
};

struct VisionRefTrace {
    std::vector<double> raw_patches_bf16;
    std::vector<double> after_ln1;
    std::vector<double> after_dense;
    std::vector<double> after_ln2;
    std::vector<double> after_add_pos;
    std::vector<double> after_pos_norm;
    std::vector<double> after_rmsnorm;
    std::vector<double> vision_embeds;
};

void ref_layernorm_row_f64(const double* src, const __nv_bfloat16* w, const __nv_bfloat16* b,
                           double* dst, int dim, double eps) {
    double sum = 0.0;
    for (int i = 0; i < dim; ++i) {
        sum += src[i];
    }
    const double mean = sum / static_cast<double>(dim);
    double var_sum = 0.0;
    for (int i = 0; i < dim; ++i) {
        const double d = src[i] - mean;
        var_sum += d * d;
    }
    const double inv_std = 1.0 / std::sqrt((var_sum / static_cast<double>(dim)) + eps);
    for (int i = 0; i < dim; ++i) {
        const double wi = static_cast<double>(__bfloat162float(w[i]));
        const double bi = static_cast<double>(__bfloat162float(b[i]));
        dst[i] = round_bf16_f64((((src[i] - mean) * inv_std) * wi) + bi);
    }
}

void ref_rmsnorm_unweighted_row_f64(const double* src, double* dst, int dim, double eps) {
    double ss = 0.0;
    for (int i = 0; i < dim; ++i) {
        ss += src[i] * src[i];
    }
    const double inv_rms = 1.0 / std::sqrt((ss / static_cast<double>(dim)) + eps);
    for (int i = 0; i < dim; ++i) {
        dst[i] = round_bf16_f64(src[i] * inv_rms);
    }
}

VisionRefTrace ref_vision_forward_f64(const SyntheticHostWeights& w,
                                      std::span<const UnifiedVisionImageInput> imgs) {
    int total_tokens = 0;
    for (const auto& img : imgs) {
        total_tokens += (img.width / kPatchSide) * (img.height / kPatchSide);
    }

    VisionRefTrace out{};
    out.raw_patches_bf16.resize(static_cast<size_t>(total_tokens) * kPatchDim);
    out.after_ln1.resize(static_cast<size_t>(total_tokens) * kPatchDim);
    out.after_dense.resize(static_cast<size_t>(total_tokens) * kEmbedDim);
    out.after_ln2.resize(static_cast<size_t>(total_tokens) * kEmbedDim);
    out.after_add_pos.resize(static_cast<size_t>(total_tokens) * kEmbedDim);
    out.after_pos_norm.resize(static_cast<size_t>(total_tokens) * kEmbedDim);
    out.after_rmsnorm.resize(static_cast<size_t>(total_tokens) * kEmbedDim);
    out.vision_embeds.resize(static_cast<size_t>(total_tokens) * kEmbedDim);

    int tok = 0;
    for (const auto& img : imgs) {
        const int gx = img.width / kPatchSide;
        const int gy = img.height / kPatchSide;
        for (int by = 0; by < gy; ++by) {
            for (int bx = 0; bx < gx; ++bx) {
                const auto t = static_cast<size_t>(tok);
                double* const raw_row = out.raw_patches_bf16.data() + (t * kPatchDim);
                for (int dy = 0; dy < kPatchSide; ++dy) {
                    for (int dx = 0; dx < kPatchSide; ++dx) {
                        const int src_row = (by * kPatchSide) + dy;
                        const int src_col = (bx * kPatchSide) + dx;
                        const size_t src_off =
                            ((static_cast<size_t>(src_row) * static_cast<size_t>(img.width)) +
                             static_cast<size_t>(src_col)) *
                            3U;
                        const size_t dst_off =
                            ((static_cast<size_t>(dy) * kPatchSide) + static_cast<size_t>(dx)) * 3U;
                        for (int c = 0; c < 3; ++c) {
                            const double u =
                                static_cast<double>(img.host_rgb8[src_off + c]) / 255.0;
                            raw_row[dst_off + c] = round_bf16_f64(u);
                        }
                    }
                }

                double* const ln1_row = out.after_ln1.data() + (t * kPatchDim);
                ref_layernorm_row_f64(raw_row, w.ln1_w.data(), w.ln1_b.data(), ln1_row, kPatchDim,
                                      static_cast<double>(kLayerNormEps));

                double* const dense_row = out.after_dense.data() + (t * kEmbedDim);
                for (int n = 0; n < kEmbedDim; ++n) {
                    const __nv_bfloat16* const w_row =
                        w.dense_w.data() + (static_cast<size_t>(n) * kPatchDim);
                    double acc = 0.0;
                    for (int k = 0; k < kPatchDim; ++k) {
                        acc += ln1_row[k] * static_cast<double>(__bfloat162float(w_row[k]));
                    }
                    acc = round_bf16_f64(acc);
                    const double b = static_cast<double>(__bfloat162float(w.dense_b[n]));
                    dense_row[n] = round_bf16_f64(acc + b);
                }

                double* const ln2_row = out.after_ln2.data() + (t * kEmbedDim);
                ref_layernorm_row_f64(dense_row, w.ln2_w.data(), w.ln2_b.data(), ln2_row, kEmbedDim,
                                      static_cast<double>(kLayerNormEps));

                double* const add_pos_row = out.after_add_pos.data() + (t * kEmbedDim);
                const __nv_bfloat16* const px_row =
                    w.pos_emb.data() + ((static_cast<size_t>(bx) * 2U) * kEmbedDim);
                const __nv_bfloat16* const py_row =
                    w.pos_emb.data() + (((static_cast<size_t>(by) * 2U) + 1U) * kEmbedDim);
                for (int c = 0; c < kEmbedDim; ++c) {
                    const double pos =
                        round_bf16_f64(static_cast<double>(__bfloat162float(px_row[c])) +
                                       static_cast<double>(__bfloat162float(py_row[c])));
                    add_pos_row[c] = round_bf16_f64(ln2_row[c] + pos);
                }

                double* const pn_row = out.after_pos_norm.data() + (t * kEmbedDim);
                ref_layernorm_row_f64(add_pos_row, w.pos_norm_w.data(), w.pos_norm_b.data(), pn_row,
                                      kEmbedDim, static_cast<double>(kLayerNormEps));

                double* const rms_row = out.after_rmsnorm.data() + (t * kEmbedDim);
                ref_rmsnorm_unweighted_row_f64(pn_row, rms_row, kEmbedDim,
                                               static_cast<double>(kRmsNormEps));

                double* const emb_row = out.vision_embeds.data() + (t * kEmbedDim);
                for (int n = 0; n < kEmbedDim; ++n) {
                    const __nv_bfloat16* const w_row =
                        w.vis_proj_w.data() + (static_cast<size_t>(n) * kEmbedDim);
                    double acc = 0.0;
                    for (int k = 0; k < kEmbedDim; ++k) {
                        acc += rms_row[k] * static_cast<double>(__bfloat162float(w_row[k]));
                    }
                    emb_row[n] = round_bf16_f64(acc);
                }
                ++tok;
            }
        }
    }
    return out;
}

struct AudioRefTrace {
    std::vector<double> after_rmsnorm;
    std::vector<double> audio_embeds;
};

AudioRefTrace ref_audio_forward_f64(const SyntheticHostWeights& w,
                                    std::span<const UnifiedAudioClipInput> clips) {
    size_t total_tokens = 0U;
    for (const auto& clip : clips) {
        total_tokens += (clip.num_samples + kAudioDim - 1U) / kAudioDim;
    }

    AudioRefTrace out{};
    out.after_rmsnorm.resize(total_tokens * kAudioDim);
    out.audio_embeds.resize(total_tokens * kEmbedDim);

    size_t tok = 0U;
    std::array<double, kAudioDim> frame{};
    for (const auto& clip : clips) {
        const size_t clip_toks = (clip.num_samples + kAudioDim - 1U) / kAudioDim;
        for (size_t lt = 0U; lt < clip_toks; ++lt) {
            const size_t base = lt * kAudioDim;
            for (size_t j = 0U; j < kAudioDim; ++j) {
                const double raw = ((base + j) < clip.num_samples)
                                       ? static_cast<double>(clip.host_pcm[base + j])
                                       : 0.0;
                frame[j] = round_bf16_f64(raw);
            }
            double* const rms_row = out.after_rmsnorm.data() + (tok * kAudioDim);
            ref_rmsnorm_unweighted_row_f64(frame.data(), rms_row, kAudioDim,
                                           static_cast<double>(kRmsNormEps));

            double* const emb_row = out.audio_embeds.data() + (tok * kEmbedDim);
            for (int n = 0; n < kEmbedDim; ++n) {
                const __nv_bfloat16* const w_row =
                    w.aud_proj_w.data() + (static_cast<size_t>(n) * kAudioDim);
                double acc = 0.0;
                for (int k = 0; k < kAudioDim; ++k) {
                    acc += rms_row[k] * static_cast<double>(__bfloat162float(w_row[k]));
                }
                emb_row[n] = round_bf16_f64(acc);
            }
            ++tok;
        }
    }
    return out;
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

void expect_close_f64(std::span<const double> ref, std::span<const double> got,
                      std::span<const uint64_t> shape, double min_cosine, std::string_view label,
                      double max_rel_l2 = 1.0e9, double max_abs = 1.0e9) {
    const Tolerances tol{
        .max_abs_err = max_abs,
        .max_rel_l2_err = max_rel_l2,
        .min_cosine_similarity = min_cosine,
    };
    const CompareReport rep = compare_tensors(ref, got, shape, tol);
    EXPECT_TRUE(rep.passed) << label << ": cosine=" << rep.metrics.cosine_similarity
                            << " max_abs=" << rep.metrics.max_abs_err
                            << " rel_l2=" << rep.metrics.rel_l2_err << " err=" << rep.error;
}

std::vector<uint8_t> make_textured_rgb8(int w, int h, uint32_t seed) {
    std::vector<uint8_t> buf(static_cast<size_t>(w) * static_cast<size_t>(h) * 3U);
    uint32_t rng = seed;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t off =
                ((static_cast<size_t>(y) * static_cast<size_t>(w)) + static_cast<size_t>(x)) * 3U;
            buf[off + 0U] =
                static_cast<uint8_t>(((x * 7) + (y * 3) + (next_xorshift32(rng) & 31U)) & 0xFFU);
            buf[off + 1U] =
                static_cast<uint8_t>(((x * 5) ^ (y * 11) ^ (next_xorshift32(rng) & 63U)) & 0xFFU);
            buf[off + 2U] =
                static_cast<uint8_t>((255U - ((x + y) & 0xFFU)) ^ (next_xorshift32(rng) & 15U));
        }
    }
    return buf;
}

std::vector<uint8_t> make_low_variance_smooth_rgb8(int w, int h) {
    std::vector<uint8_t> buf(static_cast<size_t>(w) * static_cast<size_t>(h) * 3U);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t off =
                ((static_cast<size_t>(y) * static_cast<size_t>(w)) + static_cast<size_t>(x)) * 3U;
            const uint8_t d = static_cast<uint8_t>(((x + y) & 1) != 0 ? 128U : 127U);
            buf[off + 0U] = d;
            buf[off + 1U] = static_cast<uint8_t>((x & 1) != 0 ? 128U : 127U);
            buf[off + 2U] = static_cast<uint8_t>((y & 1) != 0 ? 128U : 127U);
        }
    }
    return buf;
}

std::vector<float> make_synthetic_pcm(size_t n_samples, float amplitude, uint32_t seed) {
    std::vector<float> pcm(n_samples);
    uint32_t rng = seed;
    for (size_t i = 0U; i < n_samples; ++i) {
        const float t = static_cast<float>(i) / 16000.0F;
        const float tone = (0.6F * std::sin(2.0F * 3.14159265F * 440.0F * t)) +
                           (0.3F * std::cos(2.0F * 3.14159265F * 1120.0F * t)) +
                           (0.1F * rand_signed_unit(rng));
        pcm[i] = tone * amplitude;
    }
    return pcm;
}

[[nodiscard]] std::filesystem::path unified_golden_dir() {
    return std::filesystem::path(WARP_SOURCE_DIR) / ".warp_golden" / "unified_embedder";
}

[[nodiscard]] std::filesystem::path resolve_12b_hf_snapshot(std::string_view preferred_rev) {
    const char* home = std::getenv("HOME");
    if (home == nullptr) {
        return {};
    }
    const std::filesystem::path snapshots =
        std::filesystem::path(home) / ".cache" / "huggingface" / "hub" /
        "models--google--gemma-4-12B-it-qat-q4_0-unquantized" / "snapshots";
    if (!std::filesystem::is_directory(snapshots)) {
        return {};
    }
    if (!preferred_rev.empty()) {
        const std::filesystem::path exact = snapshots / std::string(preferred_rev);
        if (std::filesystem::is_directory(exact)) {
            return exact;
        }
    }
    std::vector<std::filesystem::path> candidates;
    for (const auto& entry : std::filesystem::directory_iterator(snapshots)) {
        if (entry.is_directory()) {
            candidates.push_back(entry.path());
        }
    }
    std::sort(candidates.begin(), candidates.end());
    return candidates.empty() ? std::filesystem::path{} : candidates.back();
}

void upload_hf_tensor(const SafetensorsCheckpoint& ckpt, std::string_view name, std::byte* d_dst,
                      size_t expected_bytes, cudaStream_t stream) {
    auto bytes_res = ckpt.tensor_bytes(name);
    ASSERT_TRUE(bytes_res.ok()) << "missing HF tensor " << name << ": " << bytes_res.error;
    ASSERT_EQ(bytes_res.value->size(), expected_bytes) << "size mismatch for " << name;
    ASSERT_EQ(cudaMemcpyAsync(d_dst, bytes_res.value->data(), expected_bytes,
                              cudaMemcpyHostToDevice, stream),
              cudaSuccess);
    ckpt.advise_dontneed(name);
}

void load_real_12b_unified_weights(const SafetensorsCheckpoint& ckpt, DeviceWeightPack& out,
                                   cudaStream_t stream) {
    const size_t bf16 = sizeof(__nv_bfloat16);
    const size_t sz_p = static_cast<size_t>(kPatchDim) * bf16;
    const size_t sz_e = static_cast<size_t>(kEmbedDim) * bf16;
    const size_t sz_dense = static_cast<size_t>(kEmbedDim) * kPatchDim * bf16;
    const size_t sz_pos = static_cast<size_t>(kPosEmbSize) * 2U * kEmbedDim * bf16;
    const size_t sz_vproj = static_cast<size_t>(kEmbedDim) * kEmbedDim * bf16;
    const size_t sz_aproj = static_cast<size_t>(kEmbedDim) * kAudioDim * bf16;

    size_t cursor = 0U;
    auto push = [&](size_t bytes) -> size_t {
        const size_t off = cursor;
        cursor += align256(bytes);
        return off;
    };

    const size_t o_ln1_w = push(sz_p);
    const size_t o_ln1_b = push(sz_p);
    const size_t o_dense_w = push(sz_dense);
    const size_t o_dense_b = push(sz_e);
    const size_t o_ln2_w = push(sz_e);
    const size_t o_ln2_b = push(sz_e);
    const size_t o_pos = push(sz_pos);
    const size_t o_pn_w = push(sz_e);
    const size_t o_pn_b = push(sz_e);
    const size_t o_vproj = push(sz_vproj);
    const size_t o_aproj = push(sz_aproj);

    auto arena_res = CudaDeviceArena::allocate(cursor);
    ASSERT_TRUE(arena_res.ok()) << arena_res.error;
    out.arena = std::move(*arena_res.value);
    auto* const base = static_cast<std::byte*>(out.arena.data());

    ASSERT_NO_FATAL_FAILURE(upload_hf_tensor(ckpt, "model.vision_embedder.patch_ln1.weight",
                                             base + o_ln1_w, sz_p, stream));
    ASSERT_NO_FATAL_FAILURE(upload_hf_tensor(ckpt, "model.vision_embedder.patch_ln1.bias",
                                             base + o_ln1_b, sz_p, stream));
    ASSERT_NO_FATAL_FAILURE(upload_hf_tensor(ckpt, "model.vision_embedder.patch_dense.weight",
                                             base + o_dense_w, sz_dense, stream));
    ASSERT_NO_FATAL_FAILURE(upload_hf_tensor(ckpt, "model.vision_embedder.patch_dense.bias",
                                             base + o_dense_b, sz_e, stream));
    ASSERT_NO_FATAL_FAILURE(upload_hf_tensor(ckpt, "model.vision_embedder.patch_ln2.weight",
                                             base + o_ln2_w, sz_e, stream));
    ASSERT_NO_FATAL_FAILURE(upload_hf_tensor(ckpt, "model.vision_embedder.patch_ln2.bias",
                                             base + o_ln2_b, sz_e, stream));
    ASSERT_NO_FATAL_FAILURE(upload_hf_tensor(ckpt, "model.vision_embedder.pos_embedding",
                                             base + o_pos, sz_pos, stream));
    ASSERT_NO_FATAL_FAILURE(upload_hf_tensor(ckpt, "model.vision_embedder.pos_norm.weight",
                                             base + o_pn_w, sz_e, stream));
    ASSERT_NO_FATAL_FAILURE(
        upload_hf_tensor(ckpt, "model.vision_embedder.pos_norm.bias", base + o_pn_b, sz_e, stream));
    ASSERT_NO_FATAL_FAILURE(upload_hf_tensor(ckpt, "model.embed_vision.embedding_projection.weight",
                                             base + o_vproj, sz_vproj, stream));
    ASSERT_NO_FATAL_FAILURE(upload_hf_tensor(ckpt, "model.embed_audio.embedding_projection.weight",
                                             base + o_aproj, sz_aproj, stream));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    out.vision.patch_ln1_weight = reinterpret_cast<const __nv_bfloat16*>(base + o_ln1_w);
    out.vision.patch_ln1_bias = reinterpret_cast<const __nv_bfloat16*>(base + o_ln1_b);
    out.vision.patch_dense_weight = reinterpret_cast<const __nv_bfloat16*>(base + o_dense_w);
    out.vision.patch_dense_bias = reinterpret_cast<const __nv_bfloat16*>(base + o_dense_b);
    out.vision.patch_ln2_weight = reinterpret_cast<const __nv_bfloat16*>(base + o_ln2_w);
    out.vision.patch_ln2_bias = reinterpret_cast<const __nv_bfloat16*>(base + o_ln2_b);
    out.vision.pos_embedding = reinterpret_cast<const __nv_bfloat16*>(base + o_pos);
    out.vision.pos_norm_weight = reinterpret_cast<const __nv_bfloat16*>(base + o_pn_w);
    out.vision.pos_norm_bias = reinterpret_cast<const __nv_bfloat16*>(base + o_pn_b);
    out.vision.embedding_projection_weight = reinterpret_cast<const __nv_bfloat16*>(base + o_vproj);
    out.audio.embedding_projection_weight = reinterpret_cast<const __nv_bfloat16*>(base + o_aproj);
}

class UnifiedEmbedderSyntheticTest : public ::testing::Test {
  protected:
    static void SetUpTestSuite() {
        ASSERT_EQ(cudaStreamCreateWithFlags(&compute_stream_, cudaStreamNonBlocking), cudaSuccess);
        ASSERT_EQ(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking), cudaSuccess);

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

        const UnifiedEmbedderConfig cfg{};
        ASSERT_EQ(UnifiedEmbedder::prepare(cfg, *cublas_, *cublas_state_, compute_stream_),
                  WARP_OK);

        host_w_normal_ = make_synthetic_weights(0x12345678U, 0.03F);
        ASSERT_NO_FATAL_FAILURE(dev_w_normal_.upload(host_w_normal_, compute_stream_));

        // Large patch_dense weights -> activations peak > +-75,776 (> FP16 max 65,504).
        host_w_extreme_ = make_synthetic_weights(0x9E3779B9U, 450.0F);
        ASSERT_NO_FATAL_FAILURE(dev_w_extreme_.upload(host_w_extreme_, compute_stream_));
    }

    static void TearDownTestSuite() {
        dev_w_extreme_ = DeviceWeightPack{};
        dev_w_normal_ = DeviceWeightPack{};
        cublas_.reset();
        if (cublas_state_) {
            cublas_state_->reset();
            cublas_state_.reset();
        }
        cublas_ws_ = CudaDeviceArena{};
        if (copy_stream_ != nullptr) {
            (void)cudaStreamDestroy(copy_stream_);
            copy_stream_ = nullptr;
        }
        if (compute_stream_ != nullptr) {
            (void)cudaStreamDestroy(compute_stream_);
            compute_stream_ = nullptr;
        }
    }

    static cudaStream_t compute_stream_;
    static cudaStream_t copy_stream_;
    static CudaDeviceArena cublas_ws_;
    static std::unique_ptr<CublasLtPipelineState> cublas_state_;
    static std::unique_ptr<CublasLtExecutor> cublas_;
    static SyntheticHostWeights host_w_normal_;
    static DeviceWeightPack dev_w_normal_;
    static SyntheticHostWeights host_w_extreme_;
    static DeviceWeightPack dev_w_extreme_;
};

cudaStream_t UnifiedEmbedderSyntheticTest::compute_stream_ = nullptr;
cudaStream_t UnifiedEmbedderSyntheticTest::copy_stream_ = nullptr;
CudaDeviceArena UnifiedEmbedderSyntheticTest::cublas_ws_;
std::unique_ptr<CublasLtPipelineState> UnifiedEmbedderSyntheticTest::cublas_state_;
std::unique_ptr<CublasLtExecutor> UnifiedEmbedderSyntheticTest::cublas_;
SyntheticHostWeights UnifiedEmbedderSyntheticTest::host_w_normal_;
DeviceWeightPack UnifiedEmbedderSyntheticTest::dev_w_normal_;
SyntheticHostWeights UnifiedEmbedderSyntheticTest::host_w_extreme_;
DeviceWeightPack UnifiedEmbedderSyntheticTest::dev_w_extreme_;

TEST_F(UnifiedEmbedderSyntheticTest, VisionExactFp64ReferenceTexturedSmoothAndExtreme) {
    const UnifiedEmbedderConfig cfg{};

    auto check_case = [&](std::string_view label, const SyntheticHostWeights& hw,
                          const DeviceWeightPack& dw, const std::vector<uint8_t>& rgb, int w, int h,
                          bool verify_extreme_peak) {
        const std::array<UnifiedVisionImageInput, 1U> imgs{{
            {.width = w, .height = h, .host_rgb8 = rgb.data(), .rgb8_bytes = rgb.size()},
        }};
        int tokens = 0;
        ASSERT_EQ(UnifiedEmbedder::validate_images(cfg, imgs, tokens), WARP_OK) << label;

        size_t scratch_bytes = 0U;
        ASSERT_EQ(UnifiedEmbedder::required_vision_scratch_bytes(cfg, imgs, true, scratch_bytes),
                  WARP_OK)
            << label;
        auto scratch_res = CudaDeviceArena::allocate(scratch_bytes);
        ASSERT_TRUE(scratch_res.ok()) << scratch_res.error;

        const size_t out_elems = static_cast<size_t>(tokens) * kEmbedDim;
        auto out_res = CudaDeviceArena::allocate(out_elems * sizeof(__nv_bfloat16));
        ASSERT_TRUE(out_res.ok()) << out_res.error;
        auto* const d_out = static_cast<__nv_bfloat16*>(out_res.value->data());

        // 1. Traced run capturing all 8 bisectable stages.
        std::unordered_map<std::string, std::vector<double>> got_stages;
        UnifiedVisionTraceHooks hooks{};
        hooks.on_raw_patches_bf16 = [&](const void* p, int r, int c, bool f32, cudaStream_t s) {
            got_stages["raw_48x48x3_bf16"] = download_to_f64(p, r, c, f32, s);
        };
        hooks.on_after_ln1 = [&](const void* p, int r, int c, bool f32, cudaStream_t s) {
            got_stages["after_ln1"] = download_to_f64(p, r, c, f32, s);
        };
        hooks.on_after_dense = [&](const void* p, int r, int c, bool f32, cudaStream_t s) {
            got_stages["after_dense"] = download_to_f64(p, r, c, f32, s);
        };
        hooks.on_after_ln2 = [&](const void* p, int r, int c, bool f32, cudaStream_t s) {
            got_stages["after_ln2"] = download_to_f64(p, r, c, f32, s);
        };
        hooks.on_after_add_pos = [&](const void* p, int r, int c, bool f32, cudaStream_t s) {
            got_stages["after_add_pos"] = download_to_f64(p, r, c, f32, s);
        };
        hooks.on_after_pos_norm = [&](const void* p, int r, int c, bool f32, cudaStream_t s) {
            got_stages["after_pos_norm"] = download_to_f64(p, r, c, f32, s);
        };
        hooks.on_after_rmsnorm = [&](const void* p, int r, int c, bool f32, cudaStream_t s) {
            got_stages["after_rmsnorm"] = download_to_f64(p, r, c, f32, s);
        };

        fill_bf16_sentinel(d_out, out_elems, compute_stream_);
        ASSERT_EQ(UnifiedEmbedder::encode_vision(cfg, dw.vision, imgs, d_out,
                                                 static_cast<std::byte*>(scratch_res.value->data()),
                                                 scratch_bytes, *cublas_, *cublas_state_,
                                                 compute_stream_, nullptr, &hooks),
                  WARP_OK)
            << label;
        std::vector<double> traced_out;
        ASSERT_NO_FATAL_FAILURE(
            assert_no_sentinel_and_finite(d_out, out_elems, compute_stream_, label, traced_out));

        const VisionRefTrace ref = ref_vision_forward_f64(hw, imgs);
        if (verify_extreme_peak) {
            double peak_abs = 0.0;
            for (const double v : got_stages["after_dense"]) {
                peak_abs = std::max(peak_abs, std::abs(v));
            }
            EXPECT_GT(peak_abs, 65504.0)
                << label << ": expected patch_dense activations exceeding FP16 max (65504)";
        }

        const std::array<uint64_t, 2U> p_shape{static_cast<uint64_t>(tokens), kPatchDim};
        const std::array<uint64_t, 2U> e_shape{static_cast<uint64_t>(tokens), kEmbedDim};

        expect_close_f64(ref.raw_patches_bf16, got_stages["raw_48x48x3_bf16"], p_shape, 0.999999,
                         std::format("{}.raw_48x48x3_bf16", label), 1.0e-6, 1.0e-6);
        expect_close_f64(ref.after_ln1, got_stages["after_ln1"], p_shape, 0.99999,
                         std::format("{}.after_ln1", label), 1.0e-2);
        expect_close_f64(ref.after_dense, got_stages["after_dense"], e_shape, 0.99995,
                         std::format("{}.after_dense", label));
        expect_close_f64(ref.after_ln2, got_stages["after_ln2"], e_shape, 0.99995,
                         std::format("{}.after_ln2", label));
        expect_close_f64(ref.after_add_pos, got_stages["after_add_pos"], e_shape, 0.99995,
                         std::format("{}.after_add_pos", label));
        expect_close_f64(ref.after_pos_norm, got_stages["after_pos_norm"], e_shape, 0.99995,
                         std::format("{}.after_pos_norm", label));
        expect_close_f64(ref.after_rmsnorm, got_stages["after_rmsnorm"], e_shape, 0.99995,
                         std::format("{}.after_rmsnorm", label));
        expect_close_f64(ref.vision_embeds, traced_out, e_shape, 0.99995,
                         std::format("{}.vision_embeds_traced", label), 1.5e-2);

        // 2. Untraced locked fused fast path must match traced path and FP64 reference.
        size_t fast_scratch_bytes = 0U;
        ASSERT_EQ(
            UnifiedEmbedder::required_vision_scratch_bytes(cfg, imgs, false, fast_scratch_bytes),
            WARP_OK);
        fill_bf16_sentinel(d_out, out_elems, compute_stream_);
        ASSERT_EQ(UnifiedEmbedder::encode_vision(cfg, dw.vision, imgs, d_out,
                                                 static_cast<std::byte*>(scratch_res.value->data()),
                                                 fast_scratch_bytes, *cublas_, *cublas_state_,
                                                 compute_stream_),
                  WARP_OK)
            << label;
        std::vector<double> fused_out;
        ASSERT_NO_FATAL_FAILURE(assert_no_sentinel_and_finite(
            d_out, out_elems, compute_stream_, std::format("{}.fused", label), fused_out));
        expect_close_f64(traced_out, fused_out, e_shape, 0.99999,
                         std::format("{}.fused_vs_traced", label), 2.0e-3);
        expect_close_f64(ref.vision_embeds, fused_out, e_shape, 0.99995,
                         std::format("{}.vision_embeds_fused", label), 1.5e-2);
    };

    check_case("textured_96x96", host_w_normal_, dev_w_normal_, make_textured_rgb8(96, 96, 11U), 96,
               96, false);
    check_case("single_token_48x48", host_w_normal_, dev_w_normal_, make_textured_rgb8(48, 48, 22U),
               48, 48, false);
    check_case("low_variance_smooth_96x48", host_w_normal_, dev_w_normal_,
               make_low_variance_smooth_rgb8(96, 48), 96, 48, false);
    check_case("extreme_activations_96x48", host_w_extreme_, dev_w_extreme_,
               make_textured_rgb8(96, 48, 33U), 96, 48, true);
}

TEST_F(UnifiedEmbedderSyntheticTest, VisionMultiImageConcatenatedAndDmaEvent) {
    const UnifiedEmbedderConfig cfg{};
    const std::vector<uint8_t> rgb0 = make_textured_rgb8(144, 96, 101U);
    const std::vector<uint8_t> rgb1 = make_textured_rgb8(96, 144, 202U);
    const std::array<UnifiedVisionImageInput, 2U> imgs{{
        {.width = 144, .height = 96, .host_rgb8 = rgb0.data(), .rgb8_bytes = rgb0.size()},
        {.width = 96, .height = 144, .host_rgb8 = rgb1.data(), .rgb8_bytes = rgb1.size()},
    }};
    int total_tokens = 0;
    ASSERT_EQ(UnifiedEmbedder::validate_images(cfg, imgs, total_tokens), WARP_OK);
    ASSERT_EQ(total_tokens, 12);

    size_t sc_bytes = 0U;
    ASSERT_EQ(UnifiedEmbedder::required_vision_scratch_bytes(cfg, imgs, false, sc_bytes), WARP_OK);
    auto scratch_res = CudaDeviceArena::allocate(sc_bytes);
    ASSERT_TRUE(scratch_res.ok()) << scratch_res.error;

    const size_t out_elems = static_cast<size_t>(total_tokens) * kEmbedDim;
    auto out_res = CudaDeviceArena::allocate(out_elems * sizeof(__nv_bfloat16));
    ASSERT_TRUE(out_res.ok()) << out_res.error;
    auto* const d_out = static_cast<__nv_bfloat16*>(out_res.value->data());

    cudaEvent_t dma_ev = nullptr;
    ASSERT_EQ(cudaEventCreateWithFlags(&dma_ev, cudaEventDisableTiming), cudaSuccess);

    fill_bf16_sentinel(d_out, out_elems, compute_stream_);
    ASSERT_EQ(UnifiedEmbedder::encode_vision(cfg, dev_w_normal_.vision, imgs, d_out,
                                             static_cast<std::byte*>(scratch_res.value->data()),
                                             sc_bytes, *cublas_, *cublas_state_, compute_stream_,
                                             dma_ev),
              WARP_OK);
    ASSERT_EQ(cudaEventSynchronize(dma_ev), cudaSuccess);

    std::vector<double> got;
    ASSERT_NO_FATAL_FAILURE(
        assert_no_sentinel_and_finite(d_out, out_elems, compute_stream_, "multi_vision", got));

    const VisionRefTrace ref = ref_vision_forward_f64(host_w_normal_, imgs);
    const std::array<uint64_t, 2U> shape{static_cast<uint64_t>(total_tokens), kEmbedDim};
    expect_close_f64(ref.vision_embeds, got, shape, 0.99995, "multi_vision_vs_f64", 1.5e-2);

    ASSERT_EQ(cudaEventDestroy(dma_ev), cudaSuccess);
}

TEST_F(UnifiedEmbedderSyntheticTest, AudioExactFp64ReferenceEdgeLengthsSilenceAndQuiet) {
    const UnifiedEmbedderConfig cfg{};

    auto check_audio = [&](std::string_view label, const std::vector<float>& pcm,
                           bool expect_exact_zero, double max_rel_l2, double max_abs) {
        const std::array<UnifiedAudioClipInput, 1U> clips{{
            {.host_pcm = pcm.data(), .num_samples = pcm.size()},
        }};
        int tokens = 0;
        ASSERT_EQ(UnifiedEmbedder::validate_audio(cfg, clips, tokens), WARP_OK) << label;
        const int expected_tokens = static_cast<int>((pcm.size() + kAudioDim - 1U) / kAudioDim);
        ASSERT_EQ(tokens, expected_tokens) << label;

        size_t scratch_bytes = 0U;
        ASSERT_EQ(UnifiedEmbedder::required_audio_scratch_bytes(cfg, clips, scratch_bytes), WARP_OK)
            << label;
        auto scratch_res = CudaDeviceArena::allocate(scratch_bytes);
        ASSERT_TRUE(scratch_res.ok()) << scratch_res.error;

        const size_t out_elems = static_cast<size_t>(tokens) * kEmbedDim;
        auto out_res = CudaDeviceArena::allocate(out_elems * sizeof(__nv_bfloat16));
        ASSERT_TRUE(out_res.ok()) << out_res.error;
        auto* const d_out = static_cast<__nv_bfloat16*>(out_res.value->data());

        std::vector<double> got_rms;
        UnifiedAudioTraceHooks hooks{};
        hooks.on_after_rmsnorm = [&](const void* p, int r, int c, bool f32, cudaStream_t s) {
            got_rms = download_to_f64(p, r, c, f32, s);
        };

        fill_bf16_sentinel(d_out, out_elems, compute_stream_);
        ASSERT_EQ(UnifiedEmbedder::encode_audio(cfg, dev_w_normal_.audio, clips, d_out,
                                                static_cast<std::byte*>(scratch_res.value->data()),
                                                scratch_bytes, *cublas_, *cublas_state_,
                                                compute_stream_, nullptr, nullptr, nullptr, &hooks),
                  WARP_OK)
            << label;

        std::vector<double> got_embeds;
        ASSERT_NO_FATAL_FAILURE(
            assert_no_sentinel_and_finite(d_out, out_elems, compute_stream_, label, got_embeds));

        if (expect_exact_zero) {
            for (const double v : got_rms) {
                ASSERT_EQ(v, 0.0) << label << ": non-zero after_rmsnorm on silence";
            }
            for (const double v : got_embeds) {
                ASSERT_EQ(v, 0.0) << label << ": non-zero audio_embeds on silence";
            }
            return;
        }

        const AudioRefTrace ref = ref_audio_forward_f64(host_w_normal_, clips);
        const std::array<uint64_t, 2U> rms_shape{static_cast<uint64_t>(tokens), kAudioDim};
        const std::array<uint64_t, 2U> emb_shape{static_cast<uint64_t>(tokens), kEmbedDim};
        expect_close_f64(ref.after_rmsnorm, got_rms, rms_shape, 0.99999,
                         std::format("{}.after_rmsnorm", label), max_rel_l2, max_abs);
        expect_close_f64(ref.audio_embeds, got_embeds, emb_shape, 0.99995,
                         std::format("{}.audio_embeds", label), max_rel_l2, max_abs);
    };

    for (const size_t len : std::array<size_t, 7U>{1U, 160U, 639U, 640U, 641U, 1000U, 1920U}) {
        check_audio(std::format("edge_len_{}", len),
                    make_synthetic_pcm(len, 0.5F, static_cast<uint32_t>(len + 77U)), false, 1.5e-2,
                    1.0e9);
    }

    check_audio("silence_640", std::vector<float>(640U, 0.0F), true, 0.0, 0.0);
    check_audio("silence_1000", std::vector<float>(1000U, 0.0F), true, 0.0, 0.0);
    check_audio("quiet_1e-4_len_1000", make_synthetic_pcm(1000U, 1.5e-4F, 9001U), false, 1.5e-2,
                5.0e-3);

    // 30 s full-length audio (480,000 samples -> 750 tokens).
    const std::vector<float> pcm_30s = make_synthetic_pcm(480000U, 0.4F, 480000U);
    const std::array<UnifiedAudioClipInput, 1U> clip_30s{{
        {.host_pcm = pcm_30s.data(), .num_samples = pcm_30s.size()},
    }};
    int toks_30s = 0;
    ASSERT_EQ(UnifiedEmbedder::validate_audio(cfg, clip_30s, toks_30s), WARP_OK);
    ASSERT_EQ(toks_30s, 750);
    size_t sc_30s = 0U;
    ASSERT_EQ(UnifiedEmbedder::required_audio_scratch_bytes(cfg, clip_30s, sc_30s), WARP_OK);
    auto sc_buf = CudaDeviceArena::allocate(sc_30s);
    ASSERT_TRUE(sc_buf.ok()) << sc_buf.error;
    const size_t out_30s_elems = static_cast<size_t>(toks_30s) * kEmbedDim;
    auto out_30s_buf = CudaDeviceArena::allocate(out_30s_elems * sizeof(__nv_bfloat16));
    ASSERT_TRUE(out_30s_buf.ok()) << out_30s_buf.error;
    auto* const d_out_30s = static_cast<__nv_bfloat16*>(out_30s_buf.value->data());
    fill_bf16_sentinel(d_out_30s, out_30s_elems, compute_stream_);
    ASSERT_EQ(UnifiedEmbedder::encode_audio(cfg, dev_w_normal_.audio, clip_30s, d_out_30s,
                                            static_cast<std::byte*>(sc_buf.value->data()), sc_30s,
                                            *cublas_, *cublas_state_, compute_stream_),
              WARP_OK);
    std::vector<double> got_30s;
    ASSERT_NO_FATAL_FAILURE(assert_no_sentinel_and_finite(d_out_30s, out_30s_elems, compute_stream_,
                                                          "audio_30s", got_30s));
    for (const size_t t_idx : std::array<size_t, 2U>{0U, 749U}) {
        const std::array<UnifiedAudioClipInput, 1U> one_frame{{
            {.host_pcm = pcm_30s.data() + (t_idx * kAudioDim), .num_samples = kAudioDim},
        }};
        const AudioRefTrace ref1 = ref_audio_forward_f64(host_w_normal_, one_frame);
        const std::span<const double> got_row(got_30s.data() + (t_idx * kEmbedDim), kEmbedDim);
        const std::array<uint64_t, 2U> row_shape{1ULL, kEmbedDim};
        expect_close_f64(ref1.audio_embeds, got_row, row_shape, 0.99995,
                         std::format("audio_30s_tok_{}", t_idx), 1.5e-2);
    }
}

TEST_F(UnifiedEmbedderSyntheticTest, AudioMultiClipConcatenatedAndPipelinedAsyncDma) {
    const UnifiedEmbedderConfig cfg{};
    cudaEvent_t ev_dma = nullptr;
    cudaEvent_t ev_scratch_ready = nullptr;
    ASSERT_EQ(cudaEventCreateWithFlags(&ev_dma, cudaEventDisableTiming), cudaSuccess);
    ASSERT_EQ(cudaEventCreateWithFlags(&ev_scratch_ready, cudaEventDisableTiming), cudaSuccess);

    auto check_batch = [&](std::string_view label, std::span<const std::vector<float>> host_clips) {
        std::vector<ScopedPinnedHost> pinned(host_clips.size());
        std::vector<UnifiedAudioClipInput> clips(host_clips.size());
        for (size_t i = 0U; i < host_clips.size(); ++i) {
            pinned[i].allocate(host_clips[i].size() * sizeof(float));
            std::memcpy(pinned[i].ptr, host_clips[i].data(), pinned[i].bytes);
            clips[i] = {
                .host_pcm = static_cast<const float*>(pinned[i].ptr),
                .num_samples = host_clips[i].size(),
            };
        }
        int total_tokens = 0;
        ASSERT_EQ(UnifiedEmbedder::validate_audio(cfg, clips, total_tokens), WARP_OK) << label;

        size_t sc_bytes = 0U;
        ASSERT_EQ(UnifiedEmbedder::required_audio_scratch_bytes(cfg, clips, sc_bytes), WARP_OK)
            << label;
        auto scratch_res = CudaDeviceArena::allocate(sc_bytes);
        ASSERT_TRUE(scratch_res.ok()) << scratch_res.error;

        const size_t out_elems = static_cast<size_t>(total_tokens) * kEmbedDim;
        auto out_res = CudaDeviceArena::allocate(out_elems * sizeof(__nv_bfloat16));
        ASSERT_TRUE(out_res.ok()) << out_res.error;
        auto* const d_out = static_cast<__nv_bfloat16*>(out_res.value->data());

        // Single-stream reference.
        fill_bf16_sentinel(d_out, out_elems, compute_stream_);
        ASSERT_EQ(UnifiedEmbedder::encode_audio(cfg, dev_w_normal_.audio, clips, d_out,
                                                static_cast<std::byte*>(scratch_res.value->data()),
                                                sc_bytes, *cublas_, *cublas_state_,
                                                compute_stream_),
                  WARP_OK)
            << label;
        std::vector<double> single_out;
        ASSERT_NO_FATAL_FAILURE(assert_no_sentinel_and_finite(
            d_out, out_elems, compute_stream_, std::format("{}.single", label), single_out));

        // Async copy_stream (exercises concatenated for short batches, pipelined for >= 512 toks).
        fill_bf16_sentinel(d_out, out_elems, compute_stream_);
        ASSERT_EQ(UnifiedEmbedder::encode_audio(cfg, dev_w_normal_.audio, clips, d_out,
                                                static_cast<std::byte*>(scratch_res.value->data()),
                                                sc_bytes, *cublas_, *cublas_state_, compute_stream_,
                                                copy_stream_, ev_dma, ev_scratch_ready),
                  WARP_OK)
            << label;
        std::vector<double> async_out;
        ASSERT_NO_FATAL_FAILURE(assert_no_sentinel_and_finite(
            d_out, out_elems, compute_stream_, std::format("{}.async", label), async_out));
        ASSERT_EQ(cudaStreamSynchronize(copy_stream_), cudaSuccess);

        const std::array<uint64_t, 2U> shape{static_cast<uint64_t>(total_tokens), kEmbedDim};
        expect_close_f64(single_out, async_out, shape, 0.999999,
                         std::format("{}.single_vs_async", label), 1.0e-6, 1.0e-6);
    };

    const std::vector<std::vector<float>> short_clips = {
        make_synthetic_pcm(160U, 0.5F, 1U),
        make_synthetic_pcm(641U, 0.4F, 2U),
        make_synthetic_pcm(1280U, 0.6F, 3U),
    };
    check_batch("short_multi_concat", short_clips);

    const std::vector<std::vector<float>> long_clips = {
        make_synthetic_pcm(480000U, 0.45F, 11U),
        make_synthetic_pcm(480000U, 0.55F, 22U),
    };
    check_batch("long_multi_pipelined", long_clips);

    ASSERT_EQ(cudaEventDestroy(ev_scratch_ready), cudaSuccess);
    ASSERT_EQ(cudaEventDestroy(ev_dma), cudaSuccess);
}

TEST_F(UnifiedEmbedderSyntheticTest, SharedScratchUnsynchronizedCrossStreamStress) {
    const UnifiedEmbedderConfig cfg{};
    cudaEvent_t ev_dma = nullptr;
    cudaEvent_t ev_scratch_ready = nullptr;
    ASSERT_EQ(cudaEventCreateWithFlags(&ev_dma, cudaEventDisableTiming), cudaSuccess);
    ASSERT_EQ(cudaEventCreateWithFlags(&ev_scratch_ready, cudaEventDisableTiming), cudaSuccess);

    auto download_bf16_bits = [&](const __nv_bfloat16* d_ptr, size_t count, std::string_view label,
                                  std::vector<uint16_t>& bits) {
        std::vector<__nv_bfloat16> host(count);
        ASSERT_EQ(
            cudaMemcpy(host.data(), d_ptr, count * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost),
            cudaSuccess)
            << label;
        bits.resize(count);
        for (size_t i = 0U; i < count; ++i) {
            bits[i] = bf16_to_u16(host[i]);
            ASSERT_NE(bits[i], kSentinelBf16Bits) << label << ": sentinel at idx " << i;
            ASSERT_TRUE(std::isfinite(__bfloat162float(host[i])))
                << label << ": non-finite at idx " << i;
        }
    };

    // Pinned host vision input (48 tokens: 384x288) so both H2D DMA and compute are active.
    constexpr int kVisW = 384;
    constexpr int kVisH = 288;
    const std::vector<uint8_t> vis_src = make_textured_rgb8(kVisW, kVisH, 0xCAFEU);
    ScopedPinnedHost vis_pinned{};
    vis_pinned.allocate(vis_src.size());
    std::memcpy(vis_pinned.ptr, vis_src.data(), vis_src.size());
    const std::array<UnifiedVisionImageInput, 1U> vis_imgs{{
        {.width = kVisW,
         .height = kVisH,
         .host_rgb8 = static_cast<const uint8_t*>(vis_pinned.ptr),
         .rgb8_bytes = vis_src.size()},
    }};
    int vis_tokens = 0;
    ASSERT_EQ(UnifiedEmbedder::validate_images(cfg, vis_imgs, vis_tokens), WARP_OK);
    ASSERT_EQ(vis_tokens, 48);

    struct PinnedAudioBatch {
        std::vector<ScopedPinnedHost> storage;
        std::vector<UnifiedAudioClipInput> clips;
        int total_tokens = 0;

        explicit PinnedAudioBatch(size_t n) : storage(n), clips(n) {}
    };

    auto init_pinned_batch = [&](PinnedAudioBatch& batch,
                                 std::span<const std::pair<size_t, uint32_t>> specs,
                                 float amplitude) {
        ASSERT_EQ(batch.storage.size(), specs.size());
        for (size_t i = 0U; i < specs.size(); ++i) {
            const std::vector<float> pcm =
                make_synthetic_pcm(specs[i].first, amplitude, specs[i].second);
            batch.storage[i].allocate(pcm.size() * sizeof(float));
            std::memcpy(batch.storage[i].ptr, pcm.data(), batch.storage[i].bytes);
            batch.clips[i] = {
                .host_pcm = static_cast<const float*>(batch.storage[i].ptr),
                .num_samples = pcm.size(),
            };
        }
        ASSERT_EQ(UnifiedEmbedder::validate_audio(cfg, batch.clips, batch.total_tokens), WARP_OK);
    };

    // Two distinct long multi-clip batches (>= 512 tokens -> pipelined async DMA path).
    const std::array<std::pair<size_t, uint32_t>, 2U> long_a_specs{
        {{164000U, 101U}, {164000U, 102U}}};
    const std::array<std::pair<size_t, uint32_t>, 2U> long_b_specs{
        {{166000U, 201U}, {166000U, 202U}}};
    PinnedAudioBatch long_a(long_a_specs.size());
    PinnedAudioBatch long_b(long_b_specs.size());
    ASSERT_NO_FATAL_FAILURE(init_pinned_batch(long_a, long_a_specs, 0.55F));
    ASSERT_NO_FATAL_FAILURE(init_pinned_batch(long_b, long_b_specs, 0.35F));
    ASSERT_GE(long_a.total_tokens, 512);
    ASSERT_GE(long_b.total_tokens, 512);

    // Two distinct short multi-clip batches (< 512 tokens -> concatenated async DMA path).
    const std::array<std::pair<size_t, uint32_t>, 2U> short_a_specs{{{641U, 301U}, {1280U, 302U}}};
    const std::array<std::pair<size_t, uint32_t>, 2U> short_b_specs{{{1000U, 401U}, {1600U, 402U}}};
    PinnedAudioBatch short_a(short_a_specs.size());
    PinnedAudioBatch short_b(short_b_specs.size());
    ASSERT_NO_FATAL_FAILURE(init_pinned_batch(short_a, short_a_specs, 0.65F));
    ASSERT_NO_FATAL_FAILURE(init_pinned_batch(short_b, short_b_specs, 0.25F));
    ASSERT_LT(short_a.total_tokens, 512);
    ASSERT_LT(short_b.total_tokens, 512);

    // ONE single shared d_scratch arena covering all vision and audio calls.
    size_t sc_vis = 0U;
    size_t sc_long_a = 0U;
    size_t sc_long_b = 0U;
    size_t sc_short_a = 0U;
    size_t sc_short_b = 0U;
    ASSERT_EQ(UnifiedEmbedder::required_vision_scratch_bytes(cfg, vis_imgs, false, sc_vis),
              WARP_OK);
    ASSERT_EQ(UnifiedEmbedder::required_audio_scratch_bytes(cfg, long_a.clips, sc_long_a), WARP_OK);
    ASSERT_EQ(UnifiedEmbedder::required_audio_scratch_bytes(cfg, long_b.clips, sc_long_b), WARP_OK);
    ASSERT_EQ(UnifiedEmbedder::required_audio_scratch_bytes(cfg, short_a.clips, sc_short_a),
              WARP_OK);
    ASSERT_EQ(UnifiedEmbedder::required_audio_scratch_bytes(cfg, short_b.clips, sc_short_b),
              WARP_OK);
    const size_t shared_scratch_bytes =
        std::max({sc_vis, sc_long_a, sc_long_b, sc_short_a, sc_short_b});
    auto shared_scratch_res = CudaDeviceArena::allocate(shared_scratch_bytes);
    ASSERT_TRUE(shared_scratch_res.ok()) << shared_scratch_res.error;
    auto* const d_shared_scratch = static_cast<std::byte*>(shared_scratch_res.value->data());

    const size_t max_aud_elems =
        static_cast<size_t>(std::max(long_a.total_tokens, long_b.total_tokens)) * kEmbedDim;
    const size_t vis_elems = static_cast<size_t>(vis_tokens) * kEmbedDim;

    auto capture_vis_ref = [&](std::vector<uint16_t>& out_bits) {
        auto buf = CudaDeviceArena::allocate(vis_elems * sizeof(__nv_bfloat16));
        ASSERT_TRUE(buf.ok()) << buf.error;
        auto* const d_out = static_cast<__nv_bfloat16*>(buf.value->data());
        fill_bf16_sentinel(d_out, vis_elems, compute_stream_);
        ASSERT_EQ(UnifiedEmbedder::encode_vision(cfg, dev_w_normal_.vision, vis_imgs, d_out,
                                                 d_shared_scratch, shared_scratch_bytes, *cublas_,
                                                 *cublas_state_, compute_stream_),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(compute_stream_), cudaSuccess);
        ASSERT_NO_FATAL_FAILURE(download_bf16_bits(d_out, vis_elems, "ref_vis", out_bits));
    };

    auto capture_aud_ref = [&](const PinnedAudioBatch& batch, std::string_view label,
                               std::vector<uint16_t>& out_bits) {
        const size_t elems = static_cast<size_t>(batch.total_tokens) * kEmbedDim;
        auto buf = CudaDeviceArena::allocate(elems * sizeof(__nv_bfloat16));
        ASSERT_TRUE(buf.ok()) << buf.error;
        auto* const d_out = static_cast<__nv_bfloat16*>(buf.value->data());
        fill_bf16_sentinel(d_out, elems, compute_stream_);
        ASSERT_EQ(UnifiedEmbedder::encode_audio(cfg, dev_w_normal_.audio, batch.clips, d_out,
                                                d_shared_scratch, shared_scratch_bytes, *cublas_,
                                                *cublas_state_, compute_stream_, copy_stream_,
                                                ev_dma, ev_scratch_ready),
                  WARP_OK)
            << label;
        ASSERT_EQ(cudaStreamSynchronize(compute_stream_), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(copy_stream_), cudaSuccess);
        ASSERT_NO_FATAL_FAILURE(download_bf16_bits(d_out, elems, label, out_bits));
    };

    std::vector<uint16_t> ref_vis_bits;
    std::vector<uint16_t> ref_long_a_bits;
    std::vector<uint16_t> ref_long_b_bits;
    std::vector<uint16_t> ref_short_a_bits;
    std::vector<uint16_t> ref_short_b_bits;
    ASSERT_NO_FATAL_FAILURE(capture_vis_ref(ref_vis_bits));
    ASSERT_NO_FATAL_FAILURE(capture_aud_ref(long_a, "ref_long_a", ref_long_a_bits));
    ASSERT_NO_FATAL_FAILURE(capture_aud_ref(long_b, "ref_long_b", ref_long_b_bits));
    ASSERT_NO_FATAL_FAILURE(capture_aud_ref(short_a, "ref_short_a", ref_short_a_bits));
    ASSERT_NO_FATAL_FAILURE(capture_aud_ref(short_b, "ref_short_b", ref_short_b_bits));

    // (a) Trimodal shared-scratch stress: encode_vision -> encode_audio with ZERO host sync.
    constexpr size_t kIters = 4U;
    std::vector<CudaDeviceArena> vis_outs(kIters);
    std::vector<CudaDeviceArena> aud_outs(kIters);
    for (size_t i = 0U; i < kIters; ++i) {
        auto v_res = CudaDeviceArena::allocate(vis_elems * sizeof(__nv_bfloat16));
        ASSERT_TRUE(v_res.ok()) << v_res.error;
        vis_outs[i] = std::move(*v_res.value);
        auto a_res = CudaDeviceArena::allocate(max_aud_elems * sizeof(__nv_bfloat16));
        ASSERT_TRUE(a_res.ok()) << a_res.error;
        aud_outs[i] = std::move(*a_res.value);
        fill_bf16_sentinel(static_cast<__nv_bfloat16*>(vis_outs[i].data()), vis_elems,
                           compute_stream_);
        fill_bf16_sentinel(static_cast<__nv_bfloat16*>(aud_outs[i].data()), max_aud_elems,
                           compute_stream_);
    }
    ASSERT_EQ(cudaStreamSynchronize(compute_stream_), cudaSuccess);

    for (size_t i = 0U; i < kIters; ++i) {
        const PinnedAudioBatch& aud_batch = ((i & 1U) == 0U) ? long_a : short_a;
        ASSERT_EQ(UnifiedEmbedder::encode_vision(cfg, dev_w_normal_.vision, vis_imgs,
                                                 static_cast<__nv_bfloat16*>(vis_outs[i].data()),
                                                 d_shared_scratch, shared_scratch_bytes, *cublas_,
                                                 *cublas_state_, compute_stream_),
                  WARP_OK);
        ASSERT_EQ(UnifiedEmbedder::encode_audio(cfg, dev_w_normal_.audio, aud_batch.clips,
                                                static_cast<__nv_bfloat16*>(aud_outs[i].data()),
                                                d_shared_scratch, shared_scratch_bytes, *cublas_,
                                                *cublas_state_, compute_stream_, copy_stream_,
                                                ev_dma, ev_scratch_ready),
                  WARP_OK);
    }
    ASSERT_EQ(cudaStreamSynchronize(compute_stream_), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(copy_stream_), cudaSuccess);

    for (size_t i = 0U; i < kIters; ++i) {
        std::vector<uint16_t> got_vis;
        ASSERT_NO_FATAL_FAILURE(
            download_bf16_bits(static_cast<const __nv_bfloat16*>(vis_outs[i].data()), vis_elems,
                               std::format("trimodal_vis_{}", i), got_vis));
        ASSERT_EQ(got_vis, ref_vis_bits) << "Vision output diverged on trimodal iter " << i;

        const bool is_long = ((i & 1U) == 0U);
        const PinnedAudioBatch& aud_batch = is_long ? long_a : short_a;
        const std::vector<uint16_t>& ref_aud = is_long ? ref_long_a_bits : ref_short_a_bits;
        const size_t aud_elems = static_cast<size_t>(aud_batch.total_tokens) * kEmbedDim;
        std::vector<uint16_t> got_aud;
        ASSERT_NO_FATAL_FAILURE(
            download_bf16_bits(static_cast<const __nv_bfloat16*>(aud_outs[i].data()), aud_elems,
                               std::format("trimodal_aud_{}", i), got_aud));
        ASSERT_EQ(got_aud, ref_aud) << "Audio output diverged on trimodal iter " << i;
    }

    // (b) Back-to-back encode_audio -> encode_audio sharing ONE d_scratch with ZERO host sync
    // (pipelined->pipelined, concatenated->concatenated, and mixed concatenated<->pipelined).
    auto run_back_to_back_audio =
        [&](std::string_view label,
            std::span<const std::pair<const PinnedAudioBatch*, const std::vector<uint16_t>*>> seq) {
            for (size_t i = 0U; i < seq.size(); ++i) {
                fill_bf16_sentinel(static_cast<__nv_bfloat16*>(aud_outs[i].data()), max_aud_elems,
                                   compute_stream_);
            }
            ASSERT_EQ(cudaStreamSynchronize(compute_stream_), cudaSuccess);

            for (size_t i = 0U; i < seq.size(); ++i) {
                ASSERT_EQ(UnifiedEmbedder::encode_audio(
                              cfg, dev_w_normal_.audio, seq[i].first->clips,
                              static_cast<__nv_bfloat16*>(aud_outs[i].data()), d_shared_scratch,
                              shared_scratch_bytes, *cublas_, *cublas_state_, compute_stream_,
                              copy_stream_, ev_dma, ev_scratch_ready),
                          WARP_OK)
                    << label << " step " << i;
            }
            ASSERT_EQ(cudaStreamSynchronize(compute_stream_), cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(copy_stream_), cudaSuccess);

            for (size_t i = 0U; i < seq.size(); ++i) {
                const size_t elems = static_cast<size_t>(seq[i].first->total_tokens) * kEmbedDim;
                std::vector<uint16_t> got;
                ASSERT_NO_FATAL_FAILURE(
                    download_bf16_bits(static_cast<const __nv_bfloat16*>(aud_outs[i].data()), elems,
                                       std::format("{}_{}", label, i), got));
                ASSERT_EQ(got, *seq[i].second) << label << " diverged at step " << i;
            }
        };

    const std::array<std::pair<const PinnedAudioBatch*, const std::vector<uint16_t>*>, 4U> seq_long{
        {
            {&long_a, &ref_long_a_bits},
            {&long_b, &ref_long_b_bits},
            {&long_a, &ref_long_a_bits},
            {&long_b, &ref_long_b_bits},
        }};
    ASSERT_NO_FATAL_FAILURE(run_back_to_back_audio("audio_b2b_pipelined", seq_long));

    const std::array<std::pair<const PinnedAudioBatch*, const std::vector<uint16_t>*>, 4U>
        seq_short{{
            {&short_a, &ref_short_a_bits},
            {&short_b, &ref_short_b_bits},
            {&short_a, &ref_short_a_bits},
            {&short_b, &ref_short_b_bits},
        }};
    ASSERT_NO_FATAL_FAILURE(run_back_to_back_audio("audio_b2b_concat", seq_short));

    const std::array<std::pair<const PinnedAudioBatch*, const std::vector<uint16_t>*>, 4U>
        seq_mixed{{
            {&short_a, &ref_short_a_bits},
            {&long_a, &ref_long_a_bits},
            {&short_b, &ref_short_b_bits},
            {&long_b, &ref_long_b_bits},
        }};
    ASSERT_NO_FATAL_FAILURE(run_back_to_back_audio("audio_b2b_mixed", seq_mixed));

    ASSERT_EQ(cudaEventDestroy(ev_scratch_ready), cudaSuccess);
    ASSERT_EQ(cudaEventDestroy(ev_dma), cudaSuccess);
}

TEST_F(UnifiedEmbedderSyntheticTest, NegativeRedControlsAndNumericalMutations) {
    const UnifiedEmbedderConfig cfg{};
    const std::vector<uint8_t> valid_rgb = make_textured_rgb8(96, 96, 777U);
    const std::vector<float> valid_pcm = make_synthetic_pcm(1000U, 0.5F, 888U);

    constexpr size_t kOutElems = 4U * kEmbedDim;
    auto out_res = CudaDeviceArena::allocate((kOutElems * sizeof(__nv_bfloat16)) + 256U);
    ASSERT_TRUE(out_res.ok()) << out_res.error;
    auto* const d_out = static_cast<__nv_bfloat16*>(out_res.value->data());

    auto scratch_res = CudaDeviceArena::allocate(16ULL * 1024ULL * 1024ULL);
    ASSERT_TRUE(scratch_res.ok()) << scratch_res.error;
    auto* const d_scratch = static_cast<std::byte*>(scratch_res.value->data());
    const size_t scratch_bytes = scratch_res.value->size();

    fill_bf16_sentinel(d_out, kOutElems, compute_stream_);
    ASSERT_EQ(cudaStreamSynchronize(compute_stream_), cudaSuccess);

    // 1. Vision invalid arguments.
    EXPECT_EQ(UnifiedEmbedder::encode_vision(cfg, dev_w_normal_.vision, {}, d_out, d_scratch,
                                             scratch_bytes, *cublas_, *cublas_state_,
                                             compute_stream_),
              WARP_ERR_INVALID_ARG);

    std::vector<uint8_t> bad_h_rgb(96U * 50U * 3U, 128U);
    const std::array<UnifiedVisionImageInput, 1U> bad_h{{
        {.width = 96, .height = 50, .host_rgb8 = bad_h_rgb.data(), .rgb8_bytes = bad_h_rgb.size()},
    }};
    EXPECT_EQ(UnifiedEmbedder::encode_vision(cfg, dev_w_normal_.vision, bad_h, d_out, d_scratch,
                                             scratch_bytes, *cublas_, *cublas_state_,
                                             compute_stream_),
              WARP_ERR_INVALID_ARG);

    std::vector<uint8_t> bad_w_rgb(50U * 96U * 3U, 128U);
    const std::array<UnifiedVisionImageInput, 1U> bad_w{{
        {.width = 50, .height = 96, .host_rgb8 = bad_w_rgb.data(), .rgb8_bytes = bad_w_rgb.size()},
    }};
    EXPECT_EQ(UnifiedEmbedder::encode_vision(cfg, dev_w_normal_.vision, bad_w, d_out, d_scratch,
                                             scratch_bytes, *cublas_, *cublas_state_,
                                             compute_stream_),
              WARP_ERR_INVALID_ARG);

    UnifiedEmbedderConfig small_pos_cfg = cfg;
    small_pos_cfg.mm_posemb_size = 1;
    const std::array<UnifiedVisionImageInput, 1U> exceed_pos{{
        {.width = 96, .height = 48, .host_rgb8 = valid_rgb.data(), .rgb8_bytes = 96U * 48U * 3U},
    }};
    EXPECT_EQ(UnifiedEmbedder::encode_vision(small_pos_cfg, dev_w_normal_.vision, exceed_pos, d_out,
                                             d_scratch, scratch_bytes, *cublas_, *cublas_state_,
                                             compute_stream_),
              WARP_ERR_INVALID_ARG);

    std::vector<uint8_t> too_big_rgb(960U * 720U * 3U, 64U);
    const std::array<UnifiedVisionImageInput, 1U> exceed_soft{{
        {.width = 960,
         .height = 720,
         .host_rgb8 = too_big_rgb.data(),
         .rgb8_bytes = too_big_rgb.size()},
    }};
    EXPECT_EQ(UnifiedEmbedder::encode_vision(cfg, dev_w_normal_.vision, exceed_soft, d_out,
                                             d_scratch, scratch_bytes, *cublas_, *cublas_state_,
                                             compute_stream_),
              WARP_ERR_INVALID_ARG);

    const std::array<UnifiedVisionImageInput, 1U> valid_img{{
        {.width = 96, .height = 96, .host_rgb8 = valid_rgb.data(), .rgb8_bytes = valid_rgb.size()},
    }};
    EXPECT_EQ(UnifiedEmbedder::encode_vision(cfg, dev_w_normal_.vision, valid_img, d_out + 1,
                                             d_scratch, scratch_bytes, *cublas_, *cublas_state_,
                                             compute_stream_),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(UnifiedEmbedder::encode_vision(cfg, dev_w_normal_.vision, valid_img, d_out, d_scratch,
                                             256U, *cublas_, *cublas_state_, compute_stream_),
              WARP_ERR_INVALID_ARG);

    // 2. Audio invalid arguments (empty, L == 0, null host_pcm, misaligned output, missing event).
    EXPECT_EQ(UnifiedEmbedder::encode_audio(cfg, dev_w_normal_.audio, {}, d_out, d_scratch,
                                            scratch_bytes, *cublas_, *cublas_state_,
                                            compute_stream_),
              WARP_ERR_INVALID_ARG);

    const std::array<UnifiedAudioClipInput, 1U> zero_len{{
        {.host_pcm = valid_pcm.data(), .num_samples = 0U},
    }};
    EXPECT_EQ(UnifiedEmbedder::encode_audio(cfg, dev_w_normal_.audio, zero_len, d_out, d_scratch,
                                            scratch_bytes, *cublas_, *cublas_state_,
                                            compute_stream_),
              WARP_ERR_INVALID_ARG);

    const std::array<UnifiedAudioClipInput, 1U> null_pcm{{
        {.host_pcm = nullptr, .num_samples = 640U},
    }};
    EXPECT_EQ(UnifiedEmbedder::encode_audio(cfg, dev_w_normal_.audio, null_pcm, d_out, d_scratch,
                                            scratch_bytes, *cublas_, *cublas_state_,
                                            compute_stream_),
              WARP_ERR_INVALID_ARG);

    const std::array<UnifiedAudioClipInput, 1U> valid_clip{{
        {.host_pcm = valid_pcm.data(), .num_samples = valid_pcm.size()},
    }};
    EXPECT_EQ(UnifiedEmbedder::encode_audio(cfg, dev_w_normal_.audio, valid_clip, d_out + 1,
                                            d_scratch, scratch_bytes, *cublas_, *cublas_state_,
                                            compute_stream_),
              WARP_ERR_INVALID_ARG);

    cudaEvent_t ev_neg = nullptr;
    ASSERT_EQ(cudaEventCreateWithFlags(&ev_neg, cudaEventDisableTiming), cudaSuccess);
    EXPECT_EQ(UnifiedEmbedder::encode_audio(cfg, dev_w_normal_.audio, valid_clip, d_out, d_scratch,
                                            scratch_bytes, *cublas_, *cublas_state_,
                                            compute_stream_, copy_stream_, nullptr, ev_neg),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(UnifiedEmbedder::encode_audio(cfg, dev_w_normal_.audio, valid_clip, d_out, d_scratch,
                                            scratch_bytes, *cublas_, *cublas_state_,
                                            compute_stream_, copy_stream_, ev_neg, nullptr),
              WARP_ERR_INVALID_ARG);
    ASSERT_EQ(cudaEventDestroy(ev_neg), cudaSuccess);

    // Non-positive / NaN / Inf eps rejected cleanly across vision, audio, and prepare.
    const std::array<float, 5U> bad_eps_values{{
        0.0F,
        -1.0e-5F,
        std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
    }};
    for (const float bad_eps : bad_eps_values) {
        UnifiedEmbedderConfig bad_ln_cfg = cfg;
        bad_ln_cfg.layer_norm_eps = bad_eps;
        EXPECT_EQ(UnifiedEmbedder::prepare(bad_ln_cfg, *cublas_, *cublas_state_, compute_stream_),
                  WARP_ERR_INVALID_ARG);
        EXPECT_EQ(UnifiedEmbedder::encode_vision(bad_ln_cfg, dev_w_normal_.vision, valid_img, d_out,
                                                 d_scratch, scratch_bytes, *cublas_, *cublas_state_,
                                                 compute_stream_),
                  WARP_ERR_INVALID_ARG);

        UnifiedEmbedderConfig bad_rms_cfg = cfg;
        bad_rms_cfg.rms_norm_eps = bad_eps;
        EXPECT_EQ(UnifiedEmbedder::prepare(bad_rms_cfg, *cublas_, *cublas_state_, compute_stream_),
                  WARP_ERR_INVALID_ARG);
        EXPECT_EQ(UnifiedEmbedder::encode_vision(bad_rms_cfg, dev_w_normal_.vision, valid_img,
                                                 d_out, d_scratch, scratch_bytes, *cublas_,
                                                 *cublas_state_, compute_stream_),
                  WARP_ERR_INVALID_ARG);
        EXPECT_EQ(UnifiedEmbedder::encode_audio(bad_rms_cfg, dev_w_normal_.audio, valid_clip, d_out,
                                                d_scratch, scratch_bytes, *cublas_, *cublas_state_,
                                                compute_stream_),
                  WARP_ERR_INVALID_ARG);
    }

    // Sentinel buffer must remain completely untouched after every rejected call.
    std::vector<__nv_bfloat16> sentinel_chk(kOutElems);
    ASSERT_EQ(cudaMemcpy(sentinel_chk.data(), d_out, kOutElems * sizeof(__nv_bfloat16),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    for (const __nv_bfloat16 v : sentinel_chk) {
        ASSERT_EQ(bf16_to_u16(v), kSentinelBf16Bits);
    }

    // 3. Positive numerical red-controls.
    const std::array<uint64_t, 2U> v_shape{4ULL, kEmbedDim};
    const VisionRefTrace ref_v = ref_vision_forward_f64(host_w_normal_, valid_img);

    std::vector<uint8_t> stacked_9x16_rgb(valid_rgb.size());
    for (int by = 0; by < 2; ++by) {
        for (int bx = 0; bx < 2; ++bx) {
            size_t dst_linear = 0U;
            for (int sy = 0; sy < 3; ++sy) {
                for (int sx = 0; sx < 3; ++sx) {
                    for (int py = 0; py < 16; ++py) {
                        for (int px = 0; px < 16; ++px) {
                            const int src_y = (by * 48) + (sy * 16) + py;
                            const int src_x = (bx * 48) + (sx * 16) + px;
                            const int dst_y = (by * 48) + static_cast<int>(dst_linear / 48U);
                            const int dst_x = (bx * 48) + static_cast<int>(dst_linear % 48U);
                            for (int c = 0; c < 3; ++c) {
                                stacked_9x16_rgb[((static_cast<size_t>(dst_y) * 96U) + dst_x) * 3U +
                                                 c] =
                                    valid_rgb[((static_cast<size_t>(src_y) * 96U) + src_x) * 3U +
                                              c];
                            }
                            ++dst_linear;
                        }
                    }
                }
            }
        }
    }
    const std::array<UnifiedVisionImageInput, 1U> wrong_layout_img{{
        {.width = 96,
         .height = 96,
         .host_rgb8 = stacked_9x16_rgb.data(),
         .rgb8_bytes = stacked_9x16_rgb.size()},
    }};
    ASSERT_EQ(UnifiedEmbedder::encode_vision(cfg, dev_w_normal_.vision, wrong_layout_img, d_out,
                                             d_scratch, scratch_bytes, *cublas_, *cublas_state_,
                                             compute_stream_),
              WARP_OK);
    std::vector<double> wrong_layout_out;
    ASSERT_NO_FATAL_FAILURE(assert_no_sentinel_and_finite(d_out, kOutElems, compute_stream_,
                                                          "red_control_9x16", wrong_layout_out));
    const CompareReport bad_layout_rep =
        compare_tensors(ref_v.vision_embeds, wrong_layout_out, v_shape);
    EXPECT_LT(bad_layout_rep.metrics.cosine_similarity, 0.95)
        << "Red-control failed: wrong 9x16x16x3 layout still matched 48x48x3 HWC reference";

    std::vector<float> neg_pcm(valid_pcm.size());
    for (size_t i = 0U; i < valid_pcm.size(); ++i) {
        neg_pcm[i] = -valid_pcm[i];
    }
    const std::array<UnifiedAudioClipInput, 1U> neg_clip{{
        {.host_pcm = neg_pcm.data(), .num_samples = neg_pcm.size()},
    }};
    const AudioRefTrace ref_a = ref_audio_forward_f64(host_w_normal_, valid_clip);
    ASSERT_EQ(UnifiedEmbedder::encode_audio(cfg, dev_w_normal_.audio, neg_clip, d_out, d_scratch,
                                            scratch_bytes, *cublas_, *cublas_state_,
                                            compute_stream_),
              WARP_OK);
    std::vector<double> neg_out;
    ASSERT_NO_FATAL_FAILURE(assert_no_sentinel_and_finite(d_out, 2U * kEmbedDim, compute_stream_,
                                                          "red_control_neg_pcm", neg_out));
    const std::array<uint64_t, 2U> a_shape{2ULL, kEmbedDim};
    const CompareReport bad_audio_rep = compare_tensors(ref_a.audio_embeds, neg_out, a_shape);
    EXPECT_LT(bad_audio_rep.metrics.cosine_similarity, 0.0)
        << "Red-control failed: negated PCM did not invert embedding direction";
}

TEST(UnifiedEmbedderHfGoldenTest, VisionAndAudioRealHfParity) {
    const std::filesystem::path gdir = unified_golden_dir();
    if (!std::filesystem::is_directory(gdir)) {
        GTEST_SKIP() << "Real HF golden dir absent (headless CI): " << gdir;
    }

    auto pkg_res = GoldenPackage::open(gdir);
    ASSERT_TRUE(pkg_res.ok()) << pkg_res.error;
    const GoldenPackage& pkg = *pkg_res.value;

    const std::filesystem::path snap = resolve_12b_hf_snapshot(pkg.revision());
    if (snap.empty()) {
        GTEST_SKIP() << "HF 12B snapshot absent in ~/.cache/huggingface/hub";
    }

    auto ckpt_res = SafetensorsCheckpoint::open(snap);
    ASSERT_TRUE(ckpt_res.ok()) << ckpt_res.error;

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);

    ASSERT_TRUE(CublasLtSession::shared().available());
    auto ws_res = CudaDeviceArena::allocate(kCublasWorkspaceBytes);
    ASSERT_TRUE(ws_res.ok()) << ws_res.error;
    CublasLtPipelineState cublas_state;
    ASSERT_EQ(cublas_state.init(CublasLtSession::shared(),
                                static_cast<std::byte*>(ws_res.value->data()),
                                ws_res.value->size()),
              WARP_OK);
    CublasLtExecutor cublas(CublasLtSession::shared());

    const UnifiedEmbedderConfig cfg{};
    ASSERT_EQ(UnifiedEmbedder::prepare(cfg, cublas, cublas_state, stream), WARP_OK);

    DeviceWeightPack weights{};
    ASSERT_NO_FATAL_FAILURE(load_real_12b_unified_weights(*ckpt_res.value, weights, stream));

    auto check_stage = [&](std::string_view tensor_name, std::span<const double> got,
                           double min_cos, double max_rel_l2 = 1.0e9, double max_abs = 1.0e9) {
        const GoldenTensorEntry* entry = pkg.find_tensor(tensor_name);
        ASSERT_NE(entry, nullptr) << "missing golden tensor " << tensor_name;
        auto ref_res = pkg.read_f64(tensor_name);
        ASSERT_TRUE(ref_res.ok()) << ref_res.error;
        const Tolerances tol{
            .max_abs_err = max_abs,
            .max_rel_l2_err = max_rel_l2,
            .min_cosine_similarity = min_cos,
        };
        const CompareReport rep = compare_tensors(*ref_res.value, got, entry->shape, tol);
        std::cout << std::format("[hf_golden] {:40s} cosine={:.7f} max_abs={:.6e} rel_l2={:.6e}\n",
                                 tensor_name, rep.metrics.cosine_similarity,
                                 rep.metrics.max_abs_err, rep.metrics.rel_l2_err);
        EXPECT_TRUE(rep.passed) << tensor_name << ": " << rep.error;
    };

    // Vision cases: vis_textured, vis_280, vis_smooth_lowvar (+ all 8 bisectable stages).
    int vision_cases_checked = 0;
    for (const GoldenTensorEntry& entry : pkg.tensors()) {
        constexpr std::string_view kRgbSuffix = ".rgb8";
        if (entry.name.size() <= kRgbSuffix.size() || !entry.name.ends_with(kRgbSuffix)) {
            continue;
        }
        const std::string prefix = entry.name.substr(0U, entry.name.size() - kRgbSuffix.size());
        const std::string emb_name = prefix + ".vision_embeds";
        if (pkg.find_tensor(emb_name) == nullptr) {
            continue;
        }
        ASSERT_EQ(entry.shape.size(), 3U) << entry.name;
        auto rgb_res = pkg.read_u8(entry.name);
        ASSERT_TRUE(rgb_res.ok()) << rgb_res.error;

        const std::array<UnifiedVisionImageInput, 1U> imgs{{
            {.width = static_cast<int>(entry.shape[1]),
             .height = static_cast<int>(entry.shape[0]),
             .host_rgb8 = rgb_res.value->data(),
             .rgb8_bytes = rgb_res.value->size()},
        }};
        int tokens = 0;
        ASSERT_EQ(UnifiedEmbedder::validate_images(cfg, imgs, tokens), WARP_OK) << prefix;

        const bool has_stage_traces = pkg.find_tensor(prefix + ".after_ln1") != nullptr ||
                                      pkg.find_tensor(prefix + ".after_dense") != nullptr ||
                                      pkg.find_tensor(prefix + ".after_rmsnorm") != nullptr;
        size_t sc_bytes = 0U;
        ASSERT_EQ(
            UnifiedEmbedder::required_vision_scratch_bytes(cfg, imgs, has_stage_traces, sc_bytes),
            WARP_OK);
        auto sc_buf = CudaDeviceArena::allocate(sc_bytes);
        ASSERT_TRUE(sc_buf.ok()) << sc_buf.error;

        const size_t out_elems = static_cast<size_t>(tokens) * kEmbedDim;
        auto out_buf = CudaDeviceArena::allocate(out_elems * sizeof(__nv_bfloat16));
        ASSERT_TRUE(out_buf.ok()) << out_buf.error;
        auto* const d_out = static_cast<__nv_bfloat16*>(out_buf.value->data());

        // Locked fused fast path.
        size_t fast_sc_bytes = 0U;
        ASSERT_EQ(UnifiedEmbedder::required_vision_scratch_bytes(cfg, imgs, false, fast_sc_bytes),
                  WARP_OK);
        fill_bf16_sentinel(d_out, out_elems, stream);
        ASSERT_EQ(UnifiedEmbedder::encode_vision(cfg, weights.vision, imgs, d_out,
                                                 static_cast<std::byte*>(sc_buf.value->data()),
                                                 fast_sc_bytes, cublas, cublas_state, stream),
                  WARP_OK)
            << prefix;
        std::vector<double> got_embeds;
        ASSERT_NO_FATAL_FAILURE(
            assert_no_sentinel_and_finite(d_out, out_elems, stream, emb_name, got_embeds));
        ASSERT_NO_FATAL_FAILURE(check_stage(emb_name, got_embeds, 0.9999));

        if (has_stage_traces) {
            std::unordered_map<std::string, std::vector<double>> stages;
            UnifiedVisionTraceHooks hooks{};
            hooks.on_raw_patches_bf16 = [&](const void* p, int r, int c, bool f32, cudaStream_t s) {
                stages["raw_48x48x3_bf16"] = download_to_f64(p, r, c, f32, s);
            };
            hooks.on_after_ln1 = [&](const void* p, int r, int c, bool f32, cudaStream_t s) {
                stages["after_ln1"] = download_to_f64(p, r, c, f32, s);
            };
            hooks.on_after_dense = [&](const void* p, int r, int c, bool f32, cudaStream_t s) {
                stages["after_dense"] = download_to_f64(p, r, c, f32, s);
            };
            hooks.on_after_ln2 = [&](const void* p, int r, int c, bool f32, cudaStream_t s) {
                stages["after_ln2"] = download_to_f64(p, r, c, f32, s);
            };
            hooks.on_after_add_pos = [&](const void* p, int r, int c, bool f32, cudaStream_t s) {
                stages["after_add_pos"] = download_to_f64(p, r, c, f32, s);
            };
            hooks.on_after_pos_norm = [&](const void* p, int r, int c, bool f32, cudaStream_t s) {
                stages["after_pos_norm"] = download_to_f64(p, r, c, f32, s);
            };
            hooks.on_after_rmsnorm = [&](const void* p, int r, int c, bool f32, cudaStream_t s) {
                stages["after_rmsnorm"] = download_to_f64(p, r, c, f32, s);
            };
            fill_bf16_sentinel(d_out, out_elems, stream);
            ASSERT_EQ(UnifiedEmbedder::encode_vision(cfg, weights.vision, imgs, d_out,
                                                     static_cast<std::byte*>(sc_buf.value->data()),
                                                     sc_bytes, cublas, cublas_state, stream,
                                                     nullptr, &hooks),
                      WARP_OK)
                << prefix;
            for (const auto& [stage_key, stage_vals] : stages) {
                const std::string full_name = prefix + "." + stage_key;
                if (pkg.find_tensor(full_name) != nullptr) {
                    ASSERT_NO_FATAL_FAILURE(check_stage(full_name, stage_vals, 0.9999));
                }
            }
        }
        ++vision_cases_checked;
    }

    // Audio cases: aud_len1..aud_len1000, aud_silence, aud_quiet, aud_30s.
    int audio_cases_checked = 0;
    for (const GoldenTensorEntry& entry : pkg.tensors()) {
        std::string prefix;
        if (entry.name.ends_with(".pcm16k")) {
            prefix = entry.name.substr(0U, entry.name.size() - 7U);
        } else if (entry.name.ends_with(".pcm")) {
            prefix = entry.name.substr(0U, entry.name.size() - 4U);
        } else {
            continue;
        }
        const std::string emb_name = prefix + ".audio_embeds";
        if (pkg.find_tensor(emb_name) == nullptr) {
            continue;
        }
        auto pcm_res = pkg.read_f32(entry.name);
        ASSERT_TRUE(pcm_res.ok()) << pcm_res.error;
        const std::array<UnifiedAudioClipInput, 1U> clips{{
            {.host_pcm = pcm_res.value->data(), .num_samples = pcm_res.value->size()},
        }};
        int tokens = 0;
        ASSERT_EQ(UnifiedEmbedder::validate_audio(cfg, clips, tokens), WARP_OK) << prefix;

        size_t sc_bytes = 0U;
        ASSERT_EQ(UnifiedEmbedder::required_audio_scratch_bytes(cfg, clips, sc_bytes), WARP_OK);
        auto sc_buf = CudaDeviceArena::allocate(sc_bytes);
        ASSERT_TRUE(sc_buf.ok()) << sc_buf.error;

        const size_t out_elems = static_cast<size_t>(tokens) * kEmbedDim;
        auto out_buf = CudaDeviceArena::allocate(out_elems * sizeof(__nv_bfloat16));
        ASSERT_TRUE(out_buf.ok()) << out_buf.error;
        auto* const d_out = static_cast<__nv_bfloat16*>(out_buf.value->data());

        std::vector<double> got_rms;
        UnifiedAudioTraceHooks hooks{};
        const std::string rms_name = prefix + ".after_rmsnorm";
        if (pkg.find_tensor(rms_name) != nullptr) {
            hooks.on_after_rmsnorm = [&](const void* p, int r, int c, bool f32, cudaStream_t s) {
                got_rms = download_to_f64(p, r, c, f32, s);
            };
        }

        fill_bf16_sentinel(d_out, out_elems, stream);
        ASSERT_EQ(UnifiedEmbedder::encode_audio(
                      cfg, weights.audio, clips, d_out,
                      static_cast<std::byte*>(sc_buf.value->data()), sc_bytes, cublas, cublas_state,
                      stream, nullptr, nullptr, nullptr, hooks.on_after_rmsnorm ? &hooks : nullptr),
                  WARP_OK)
            << prefix;

        std::vector<double> got_embeds;
        ASSERT_NO_FATAL_FAILURE(
            assert_no_sentinel_and_finite(d_out, out_elems, stream, emb_name, got_embeds));

        auto ref_res = pkg.read_f64(emb_name);
        ASSERT_TRUE(ref_res.ok()) << ref_res.error;
        auto ref_norm_res = l2_norm(*ref_res.value);
        ASSERT_TRUE(ref_norm_res.ok()) << ref_norm_res.error;

        if (*ref_norm_res.value == 0.0) {
            for (const double v : got_embeds) {
                ASSERT_EQ(v, 0.0) << emb_name << ": non-zero output on silence";
            }
            if (!got_rms.empty()) {
                for (const double v : got_rms) {
                    ASSERT_EQ(v, 0.0) << rms_name << ": non-zero RMSNorm on silence";
                }
            }
            std::cout << std::format("[hf_golden] {:40s} exact_zero=OK\n", emb_name);
        } else {
            const bool is_quiet = (prefix.find("quiet") != std::string::npos);
            const double max_rel = is_quiet ? 2.0e-2 : 1.0e9;
            const double max_abs = is_quiet ? 1.0e-2 : 1.0e9;
            if (!got_rms.empty()) {
                ASSERT_NO_FATAL_FAILURE(check_stage(rms_name, got_rms, 0.9999, max_rel, max_abs));
            }
            ASSERT_NO_FATAL_FAILURE(check_stage(emb_name, got_embeds, 0.9999, max_rel, max_abs));
        }
        ++audio_cases_checked;
    }

    EXPECT_GE(vision_cases_checked, 3) << "Expected >= 3 vision golden cases in " << gdir;
    EXPECT_GE(audio_cases_checked, 9) << "Expected >= 9 audio golden cases in " << gdir;

    cublas_state.reset();
    ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

} // namespace
} // namespace warp::encoders::unified_embedder
