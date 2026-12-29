#include "warp/attn/attn.hpp"
#include "warp/attn/attn_types.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace warp::attn {
namespace {

// Quiet BF16 NaN sentinel (0x7FC0) pre-filled on every output buffer before every launch.
constexpr uint16_t kSentinelNanBits = 0x7FC0U;

__global__ void fill_u16_kernel(uint16_t* dst, size_t n, uint16_t val) {
    const size_t idx =
        (static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x)) + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t i = idx; i < n; i += stride) {
        dst[i] = val;
    }
}

__global__ void fill_bf16_pattern_kernel(__nv_bfloat16* dst, size_t n, float amp, uint32_t seed) {
    const size_t idx =
        (static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x)) + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t i = idx; i < n; i += stride) {
        uint32_t x = static_cast<uint32_t>(i) ^ (seed * 0x9E3779B9U);
        x ^= x >> 16U;
        x *= 0x7FEB352DU;
        x ^= x >> 15U;
        const float u = static_cast<float>(x & 0xFFFFU) / 65536.0F;
        dst[i] = __float2bfloat16_rn(((2.0F * u) - 1.0F) * amp);
    }
}

__global__ void check_bf16_finite_non_sentinel_kernel(const __nv_bfloat16* src, size_t n,
                                                      uint16_t sentinel, uint32_t* bad_count) {
    const size_t idx =
        (static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x)) + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    uint32_t local_bad = 0U;
    for (size_t i = idx; i < n; i += stride) {
        uint16_t bits = 0U;
        memcpy(&bits, &src[i], sizeof(bits));
        const float v = __bfloat162float(src[i]);
        if (!isfinite(v) || bits == sentinel) {
            ++local_bad;
        }
    }
    if (local_bad > 0U) {
        atomicAdd(bad_count, local_bad);
    }
}

void launch_fill_u16(void* ptr, size_t count, uint16_t val, cudaStream_t stream) {
    if (count == 0U) {
        return;
    }
    constexpr uint32_t kThreads = 256U;
    const auto blocks =
        static_cast<uint32_t>(std::min<size_t>(65535U, (count + kThreads - 1U) / kThreads));
    fill_u16_kernel<<<blocks, kThreads, 0U, stream>>>(static_cast<uint16_t*>(ptr), count, val);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
}

void launch_fill_bf16_pattern(__nv_bfloat16* ptr, size_t count, float amp, uint32_t seed,
                              cudaStream_t stream) {
    if (count == 0U) {
        return;
    }
    constexpr uint32_t kThreads = 256U;
    const auto blocks =
        static_cast<uint32_t>(std::min<size_t>(65535U, (count + kThreads - 1U) / kThreads));
    fill_bf16_pattern_kernel<<<blocks, kThreads, 0U, stream>>>(ptr, count, amp, seed);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
}

struct ScopedStream {
    cudaStream_t handle = nullptr;

    ScopedStream() = default;
    ~ScopedStream() noexcept {
        if (handle != nullptr) {
            (void)cudaStreamDestroy(handle);
        }
    }
    ScopedStream(const ScopedStream&) = delete;
    ScopedStream& operator=(const ScopedStream&) = delete;
    ScopedStream(ScopedStream&&) = delete;
    ScopedStream& operator=(ScopedStream&&) = delete;

    void init() {
        ASSERT_EQ(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking), cudaSuccess);
    }
};

struct ScopedEvent {
    cudaEvent_t handle = nullptr;

    ScopedEvent() = default;
    ~ScopedEvent() noexcept {
        if (handle != nullptr) {
            (void)cudaEventDestroy(handle);
        }
    }
    ScopedEvent(const ScopedEvent&) = delete;
    ScopedEvent& operator=(const ScopedEvent&) = delete;
    ScopedEvent(ScopedEvent&&) = delete;
    ScopedEvent& operator=(ScopedEvent&&) = delete;

    void init() { ASSERT_EQ(cudaEventCreate(&handle), cudaSuccess); }
};

template <typename T> struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0U;

    explicit DevBuf(size_t n) : count(n) {
        if (n > 0U) {
            void* raw = nullptr;
            EXPECT_EQ(cudaMalloc(&raw, n * sizeof(T)), cudaSuccess);
            ptr = static_cast<T*>(raw);
        }
    }
    explicit DevBuf(const std::vector<T>& src) : DevBuf(src.size()) { upload(src); }
    ~DevBuf() noexcept {
        if (ptr != nullptr) {
            (void)cudaFree(ptr);
        }
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&&) = delete;
    DevBuf& operator=(DevBuf&&) = delete;

    void upload(const std::vector<T>& src, cudaStream_t stream = nullptr) const {
        ASSERT_EQ(src.size(), count);
        if (count == 0U) {
            return;
        }
        ASSERT_EQ(
            cudaMemcpyAsync(ptr, src.data(), count * sizeof(T), cudaMemcpyHostToDevice, stream),
            cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    }

    [[nodiscard]] std::vector<T> download(cudaStream_t stream = nullptr) const {
        std::vector<T> dst(count);
        if (count > 0U) {
            EXPECT_EQ(
                cudaMemcpyAsync(dst.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost, stream),
                cudaSuccess);
            EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        }
        return dst;
    }

    void fill_bf16_sentinel(cudaStream_t stream, uint16_t bits = kSentinelNanBits) const {
        static_assert(sizeof(T) == sizeof(uint16_t));
        launch_fill_u16(ptr, count, bits, stream);
    }
};

[[nodiscard]] uint16_t bf16_bits(__nv_bfloat16 x) noexcept {
    uint16_t bits = 0U;
    std::memcpy(&bits, &x, sizeof(bits));
    return bits;
}

[[nodiscard]] uint32_t xorshift32(uint32_t& state) noexcept {
    state ^= state << 13U;
    state ^= state >> 17U;
    state ^= state << 5U;
    return state;
}

[[nodiscard]] float rand_signed(uint32_t& state, float amp) noexcept {
    const float u = static_cast<float>(xorshift32(state) & 0x00FFFFFFU) / 16777216.0F;
    return ((2.0F * u) - 1.0F) * amp;
}

[[nodiscard]] std::vector<__nv_bfloat16> make_tensor(int rows, int n_heads, int hd, float amp,
                                                     bool is_value, uint32_t seed) {
    std::vector<__nv_bfloat16> out(static_cast<size_t>(rows) * static_cast<size_t>(n_heads) *
                                   static_cast<size_t>(hd));
    uint32_t rng = seed;
    for (int r = 0; r < rows; ++r) {
        for (int h = 0; h < n_heads; ++h) {
            const size_t base =
                ((static_cast<size_t>(r) * static_cast<size_t>(n_heads)) + static_cast<size_t>(h)) *
                static_cast<size_t>(hd);
            for (int d = 0; d < hd; ++d) {
                float val = rand_signed(rng, amp);
                if (is_value) {
                    const float wave = 0.35F * std::sin((0.023F * static_cast<float>(r)) +
                                                        (0.17F * static_cast<float>(d)) +
                                                        (0.41F * static_cast<float>(h)));
                    val = wave + (0.35F * val);
                }
                out[base + static_cast<size_t>(d)] = __float2bfloat16_rn(val);
            }
        }
    }
    return out;
}

void expect_no_sentinel_and_finite(std::span<const __nv_bfloat16> buf, uint16_t sentinel_bits,
                                   std::string_view label) {
    for (size_t i = 0U; i < buf.size(); ++i) {
        ASSERT_NE(bf16_bits(buf[i]), sentinel_bits) << label << ": sentinel at idx " << i;
        ASSERT_TRUE(std::isfinite(__bfloat162float(buf[i])))
            << label << ": non-finite at idx " << i;
    }
}

struct ParityMetrics {
    double cosine = 0.0;
    double max_abs_err = 0.0;
};

[[nodiscard]] ParityMetrics compute_parity(std::span<const double> ref,
                                           std::span<const __nv_bfloat16> got) noexcept {
    double dot_rg = 0.0;
    double norm_r = 0.0;
    double norm_g = 0.0;
    double max_abs = 0.0;
    for (size_t i = 0U; i < ref.size(); ++i) {
        const double r = ref[i];
        const double g = static_cast<double>(__bfloat162float(got[i]));
        dot_rg += r * g;
        norm_r += r * r;
        norm_g += g * g;
        max_abs = std::max(max_abs, std::abs(r - g));
    }
    const double denom = std::sqrt(norm_r) * std::sqrt(norm_g);
    return ParityMetrics{
        .cosine = (denom > 0.0) ? (dot_rg / denom) : 0.0,
        .max_abs_err = max_abs,
    };
}

// Clean-room FP64 bidirectional varlen attention reference with optional symmetric sliding window.
// When window_size == 0: full bidirectional within sequence [seq_beg, seq_end).
// When window_size > 0 and inclusive_window == true:  |q - k| <= window_size.
// When window_size > 0 and inclusive_window == false: |q - k| <  window_size (negative control).
[[nodiscard]] std::vector<double>
fp64_bidir_varlen_ref(std::span<const __nv_bfloat16> q, std::span<const __nv_bfloat16> k,
                      std::span<const __nv_bfloat16> v, int n_head, int n_kv, int hd,
                      float attn_scale, std::span<const int32_t> cu_seqlens, int32_t window_size,
                      bool inclusive_window = true) {
    const int total = cu_seqlens.back();
    const int group_size = n_head / n_kv;
    const auto scale_d = static_cast<double>(attn_scale);
    std::vector<double> out(
        static_cast<size_t>(total) * static_cast<size_t>(n_head) * static_cast<size_t>(hd), 0.0);

    std::vector<double> scores;
    std::vector<double> acc(static_cast<size_t>(hd), 0.0);

    for (size_t seq = 0U; seq + 1U < cu_seqlens.size(); ++seq) {
        const int seq_beg = cu_seqlens[seq];
        const int seq_end = cu_seqlens[seq + 1U];

        for (int row = seq_beg; row < seq_end; ++row) {
            int k_beg = seq_beg;
            int k_end = seq_end;
            if (window_size > 0) {
                const int radius = inclusive_window ? window_size : (window_size - 1);
                k_beg = std::max(seq_beg, row - radius);
                k_end = std::min(seq_end, row + radius + 1);
            }
            const int active_k = std::max(0, k_end - k_beg);
            scores.resize(static_cast<size_t>(active_k));

            for (int h = 0; h < n_head; ++h) {
                const int kv_h = h / group_size;
                const size_t q_base = ((static_cast<size_t>(row) * static_cast<size_t>(n_head)) +
                                       static_cast<size_t>(h)) *
                                      static_cast<size_t>(hd);
                double m = -std::numeric_limits<double>::infinity();
                for (int j = 0; j < active_k; ++j) {
                    const int k_row = k_beg + j;
                    const size_t k_base =
                        ((static_cast<size_t>(k_row) * static_cast<size_t>(n_kv)) +
                         static_cast<size_t>(kv_h)) *
                        static_cast<size_t>(hd);
                    double dp = 0.0;
                    for (int d = 0; d < hd; ++d) {
                        dp += static_cast<double>(
                                  __bfloat162float(q[q_base + static_cast<size_t>(d)])) *
                              static_cast<double>(
                                  __bfloat162float(k[k_base + static_cast<size_t>(d)]));
                    }
                    const double s = dp * scale_d;
                    scores[static_cast<size_t>(j)] = s;
                    m = std::max(m, s);
                }

                double sum_exp = 0.0;
                std::fill(acc.begin(), acc.end(), 0.0);
                for (int j = 0; j < active_k; ++j) {
                    const double w = std::exp(scores[static_cast<size_t>(j)] - m);
                    sum_exp += w;
                    const int k_row = k_beg + j;
                    const size_t v_base =
                        ((static_cast<size_t>(k_row) * static_cast<size_t>(n_kv)) +
                         static_cast<size_t>(kv_h)) *
                        static_cast<size_t>(hd);
                    for (int d = 0; d < hd; ++d) {
                        acc[static_cast<size_t>(d)] += w * static_cast<double>(__bfloat162float(
                                                               v[v_base + static_cast<size_t>(d)]));
                    }
                }

                const double inv = (sum_exp > 0.0) ? (1.0 / sum_exp) : 0.0;
                for (int d = 0; d < hd; ++d) {
                    out[q_base + static_cast<size_t>(d)] = acc[static_cast<size_t>(d)] * inv;
                }
            }
        }
    }
    return out;
}

// Clean-room FP64 reference for attn_qkv_norm_rope_nonpaged_bf16:
//   - Q/K: direct (*w) FP64 RMSNorm (eps) + full standard NeoX RoPE across all head_dim / 2 pairs.
//   - V:   unweighted FP64 RMSNorm (eps).
void fp64_qkv_norm_rope_ref(std::span<const __nv_bfloat16> qkv,
                            std::span<const __nv_bfloat16> q_norm_w,
                            std::span<const __nv_bfloat16> k_norm_w,
                            std::span<const int32_t> positions, int total_tokens, int n_head,
                            int n_kv, int hd, double rope_theta, double eps,
                            std::vector<double>& ref_q, std::vector<double>& ref_k,
                            std::vector<double>& ref_v) {
    const int heads_per_row = n_head + (2 * n_kv);
    const int half_hd = hd / 2;
    ref_q.assign(static_cast<size_t>(total_tokens) * static_cast<size_t>(n_head) *
                     static_cast<size_t>(hd),
                 0.0);
    ref_k.assign(static_cast<size_t>(total_tokens) * static_cast<size_t>(n_kv) *
                     static_cast<size_t>(hd),
                 0.0);
    ref_v.assign(static_cast<size_t>(total_tokens) * static_cast<size_t>(n_kv) *
                     static_cast<size_t>(hd),
                 0.0);

    std::vector<double> inv_freq(static_cast<size_t>(half_hd), 0.0);
    for (int i = 0; i < half_hd; ++i) {
        inv_freq[static_cast<size_t>(i)] =
            1.0 / std::pow(rope_theta, (2.0 * static_cast<double>(i)) / static_cast<double>(hd));
    }

    std::vector<double> tmp(static_cast<size_t>(hd), 0.0);
    for (int row = 0; row < total_tokens; ++row) {
        const auto pos = static_cast<double>(positions[static_cast<size_t>(row)]);
        for (int slot = 0; slot < heads_per_row; ++slot) {
            const size_t src_base =
                ((static_cast<size_t>(row) * static_cast<size_t>(heads_per_row)) +
                 static_cast<size_t>(slot)) *
                static_cast<size_t>(hd);
            double ss = 0.0;
            for (int d = 0; d < hd; ++d) {
                const double x =
                    static_cast<double>(__bfloat162float(qkv[src_base + static_cast<size_t>(d)]));
                tmp[static_cast<size_t>(d)] = x;
                ss += x * x;
            }
            const double inv_rms = 1.0 / std::sqrt((ss / static_cast<double>(hd)) + eps);

            if (slot < n_head) {
                const size_t dst_base = ((static_cast<size_t>(row) * static_cast<size_t>(n_head)) +
                                         static_cast<size_t>(slot)) *
                                        static_cast<size_t>(hd);
                for (int i = 0; i < half_hd; ++i) {
                    const double x0 =
                        tmp[static_cast<size_t>(i)] * inv_rms *
                        static_cast<double>(__bfloat162float(q_norm_w[static_cast<size_t>(i)]));
                    const double x1 = tmp[static_cast<size_t>(i + half_hd)] * inv_rms *
                                      static_cast<double>(__bfloat162float(
                                          q_norm_w[static_cast<size_t>(i + half_hd)]));
                    const double angle = pos * inv_freq[static_cast<size_t>(i)];
                    const double c = std::cos(angle);
                    const double s = std::sin(angle);
                    ref_q[dst_base + static_cast<size_t>(i)] = (x0 * c) - (x1 * s);
                    ref_q[dst_base + static_cast<size_t>(i + half_hd)] = (x1 * c) + (x0 * s);
                }
            } else if (slot < (n_head + n_kv)) {
                const int kv_h = slot - n_head;
                const size_t dst_base = ((static_cast<size_t>(row) * static_cast<size_t>(n_kv)) +
                                         static_cast<size_t>(kv_h)) *
                                        static_cast<size_t>(hd);
                for (int i = 0; i < half_hd; ++i) {
                    const double x0 =
                        tmp[static_cast<size_t>(i)] * inv_rms *
                        static_cast<double>(__bfloat162float(k_norm_w[static_cast<size_t>(i)]));
                    const double x1 = tmp[static_cast<size_t>(i + half_hd)] * inv_rms *
                                      static_cast<double>(__bfloat162float(
                                          k_norm_w[static_cast<size_t>(i + half_hd)]));
                    const double angle = pos * inv_freq[static_cast<size_t>(i)];
                    const double c = std::cos(angle);
                    const double s = std::sin(angle);
                    ref_k[dst_base + static_cast<size_t>(i)] = (x0 * c) - (x1 * s);
                    ref_k[dst_base + static_cast<size_t>(i + half_hd)] = (x1 * c) + (x0 * s);
                }
            } else {
                const int kv_h = slot - n_head - n_kv;
                const size_t dst_base = ((static_cast<size_t>(row) * static_cast<size_t>(n_kv)) +
                                         static_cast<size_t>(kv_h)) *
                                        static_cast<size_t>(hd);
                for (int d = 0; d < hd; ++d) {
                    ref_v[dst_base + static_cast<size_t>(d)] =
                        tmp[static_cast<size_t>(d)] * inv_rms;
                }
            }
        }
    }
}

TEST(AttnNonPagedEmbgemma2GpuTest, BidirectionalSwaHd256ParityAndBoundary) {
    ScopedStream stream;
    ASSERT_NO_FATAL_FAILURE(stream.init());

    constexpr int kHeads = 4;
    constexpr int kKvHeads = 2;
    constexpr int kHd = 256;
    constexpr int32_t kWindow = 512;
    constexpr float kScale = 1.0F;

    const AttnNonPagedConfig cfg{
        .n_head = kHeads,
        .n_kv = kKvHeads,
        .head_dim = kHd,
        .attn_scale = kScale,
        .mask = AttnNonPagedMask::BidirectionalVarlen,
        .window_size = kWindow,
    };
    ASSERT_EQ(attn_nonpaged_prepare(cfg), WARP_OK);

    // 1. Single sequence S = 640 and varlen multi-sequence [17, 513, 640].
    const std::vector<std::vector<int32_t>> kCuCases = {
        {0, 640},
        {0, 17, 530, 1170},
    };
    uint32_t seed = 2001U;
    for (const auto& cu : kCuCases) {
        const int total = cu.back();
        const auto h_q = make_tensor(total, kHeads, kHd, 0.25F, false, seed);
        const auto h_k = make_tensor(total, kKvHeads, kHd, 0.25F, false, seed + 17U);
        const auto h_v = make_tensor(total, kKvHeads, kHd, 0.5F, true, seed + 31U);
        seed += 100U;

        std::vector<AttnNonPagedQTileDesc> h_tiles;
        ASSERT_EQ(build_nonpaged_varlen_q_tiles(cu, cu, total, total, h_tiles), WARP_OK);

        DevBuf<__nv_bfloat16> d_q(h_q);
        DevBuf<__nv_bfloat16> d_k(h_k);
        DevBuf<__nv_bfloat16> d_v(h_v);
        DevBuf<AttnNonPagedQTileDesc> d_tiles(h_tiles);
        DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(total) * kHeads * kHd);
        d_out.fill_bf16_sentinel(stream.handle, kSentinelNanBits);

        const AttnNonPagedParams p{
            .q = d_q.ptr,
            .k = d_k.ptr,
            .v = d_v.ptr,
            .out = d_out.ptr,
            .total_q = total,
            .total_k = total,
            .d_tiles = d_tiles.ptr,
            .num_q_tiles = static_cast<int>(h_tiles.size()),
            .cfg = cfg,
            .window_size = kWindow,
        };
        ASSERT_EQ(attn_nonpaged_bf16(p, stream.handle), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

        const auto got = d_out.download(stream.handle);
        const std::string tag = "SWA_HD256_total=" + std::to_string(total);
        ASSERT_NO_FATAL_FAILURE(expect_no_sentinel_and_finite(got, kSentinelNanBits, tag));

        const std::vector<double> ref =
            fp64_bidir_varlen_ref(h_q, h_k, h_v, kHeads, kKvHeads, kHd, kScale, cu, kWindow, true);
        const ParityMetrics m = compute_parity(ref, got);
        EXPECT_GT(m.cosine, 0.99999) << tag;
        EXPECT_LT(m.max_abs_err, 1.0e-2) << tag;
    }

    // 2. Explicit exact boundary probe: |q - k| == 512 INCLUDED vs |q - k| == 513 EXCLUDED,
    //    plus negative controls proving strict < 512 and <= 513 both fail deterministically.
    {
        constexpr int kS = 640;
        const std::array<int32_t, 2> cu{0, kS};
        std::vector<__nv_bfloat16> h_q(static_cast<size_t>(kS) * kHeads * kHd,
                                       __float2bfloat16_rn(0.0F));
        std::vector<__nv_bfloat16> h_k(static_cast<size_t>(kS) * kKvHeads * kHd,
                                       __float2bfloat16_rn(0.0F));
        std::vector<__nv_bfloat16> h_v(static_cast<size_t>(kS) * kKvHeads * kHd,
                                       __float2bfloat16_rn(0.0F));

        // Right boundary for q = 0: k = 512 (|0 - 512| == 512 -> INCLUDED, V = +3.0),
        // k = 513 (|0 - 513| == 513 -> EXCLUDED, higher score, V = -9.0).
        for (int h = 0; h < kHeads; ++h) {
            const size_t q0_base = static_cast<size_t>(h) * kHd;
            const size_t q639_base =
                ((static_cast<size_t>(639) * kHeads) + static_cast<size_t>(h)) * kHd;
            for (int d = 0; d < 16; ++d) {
                h_q[q0_base + static_cast<size_t>(d)] = __float2bfloat16_rn(1.0F);
                h_q[q639_base + static_cast<size_t>(16 + d)] = __float2bfloat16_rn(1.0F);
            }
        }
        for (int kv_h = 0; kv_h < kKvHeads; ++kv_h) {
            const auto set_kv = [&](int k_row, int d_start, float k_val, float v_val) {
                const size_t base =
                    ((static_cast<size_t>(k_row) * kKvHeads) + static_cast<size_t>(kv_h)) * kHd;
                for (int d = 0; d < 16; ++d) {
                    h_k[base + static_cast<size_t>(d_start + d)] = __float2bfloat16_rn(k_val);
                }
                for (int d = 0; d < kHd; ++d) {
                    h_v[base + static_cast<size_t>(d)] = __float2bfloat16_rn(v_val);
                }
            };
            // Right edge of q = 0
            set_kv(512, 0, 1.0F, 3.0F);
            set_kv(513, 0, 2.0F, -9.0F);
            // Left edge of q = 639: k = 127 (|639 - 127| == 512 -> INCLUDED, V = +4.0),
            // k = 126 (|639 - 126| == 513 -> EXCLUDED, higher score, V = -10.0).
            set_kv(127, 16, 1.0F, 4.0F);
            set_kv(126, 16, 2.0F, -10.0F);
        }

        std::vector<AttnNonPagedQTileDesc> h_tiles;
        ASSERT_EQ(build_nonpaged_varlen_q_tiles(cu, cu, kS, kS, h_tiles), WARP_OK);

        DevBuf<__nv_bfloat16> d_q(h_q);
        DevBuf<__nv_bfloat16> d_k(h_k);
        DevBuf<__nv_bfloat16> d_v(h_v);
        DevBuf<AttnNonPagedQTileDesc> d_tiles(h_tiles);
        DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(kS) * kHeads * kHd);
        d_out.fill_bf16_sentinel(stream.handle, kSentinelNanBits);

        // Also test overriding window_size via params.window_size with cfg.window_size == 0.
        AttnNonPagedConfig cfg_zero = cfg;
        cfg_zero.window_size = 0;
        const AttnNonPagedParams p{
            .q = d_q.ptr,
            .k = d_k.ptr,
            .v = d_v.ptr,
            .out = d_out.ptr,
            .total_q = kS,
            .total_k = kS,
            .d_tiles = d_tiles.ptr,
            .num_q_tiles = static_cast<int>(h_tiles.size()),
            .cfg = cfg_zero,
            .window_size = kWindow,
        };
        ASSERT_EQ(attn_nonpaged_bf16(p, stream.handle), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

        const auto got = d_out.download(stream.handle);
        ASSERT_NO_FATAL_FAILURE(expect_no_sentinel_and_finite(got, kSentinelNanBits, "boundary"));

        for (int h = 0; h < kHeads; ++h) {
            const float v_q0 = __bfloat162float(got[static_cast<size_t>(h) * kHd]);
            const float v_q639 = __bfloat162float(
                got[((static_cast<size_t>(639) * kHeads) + static_cast<size_t>(h)) * kHd]);
            EXPECT_NEAR(v_q0, 3.0F, 2.0e-2F) << "q=0 must include k=512 and exclude k=513";
            EXPECT_NEAR(v_q639, 4.0F, 2.0e-2F) << "q=639 must include k=127 and exclude k=126";
        }

        const std::vector<double> ref_inclusive =
            fp64_bidir_varlen_ref(h_q, h_k, h_v, kHeads, kKvHeads, kHd, kScale, cu, kWindow, true);
        const ParityMetrics m_inc = compute_parity(ref_inclusive, got);
        EXPECT_LT(m_inc.max_abs_err, 2.0e-2);

        // Negative control: strict < 512 oracle MUST disagree with the inclusive <= 512 output.
        const std::vector<double> ref_strict =
            fp64_bidir_varlen_ref(h_q, h_k, h_v, kHeads, kKvHeads, kHd, kScale, cu, kWindow, false);
        const ParityMetrics m_strict = compute_parity(ref_strict, got);
        EXPECT_GT(m_strict.max_abs_err, 3.5)
            << "Negative control failed: strict < 512 oracle matched inclusive <= 512 output";

        // Negative control: <= 513 oracle MUST also disagree (proving k=513 / k=126 are excluded).
        const std::vector<double> ref_plus1 = fp64_bidir_varlen_ref(
            h_q, h_k, h_v, kHeads, kKvHeads, kHd, kScale, cu, kWindow + 1, true);
        const ParityMetrics m_plus1 = compute_parity(ref_plus1, got);
        EXPECT_GT(m_plus1.max_abs_err, 10.0)
            << "Negative control failed: <= 513 oracle matched <= 512 output";
    }

    // 3. Full symmetric span 2*W + 1 = 1025 on S = 1026 at q = 512 (k = 0 and k = 1024 included,
    //    k = 1025 excluded).
    {
        constexpr int kS = 1026;
        const std::array<int32_t, 2> cu{0, kS};
        std::vector<__nv_bfloat16> h_q(static_cast<size_t>(kS) * kHeads * kHd,
                                       __float2bfloat16_rn(0.0F));
        std::vector<__nv_bfloat16> h_k(static_cast<size_t>(kS) * kKvHeads * kHd,
                                       __float2bfloat16_rn(0.0F));
        std::vector<__nv_bfloat16> h_v(static_cast<size_t>(kS) * kKvHeads * kHd,
                                       __float2bfloat16_rn(0.0F));
        for (int h = 0; h < kHeads; ++h) {
            const size_t q512_base =
                ((static_cast<size_t>(512) * kHeads) + static_cast<size_t>(h)) * kHd;
            for (int d = 0; d < 16; ++d) {
                h_q[q512_base + static_cast<size_t>(d)] = __float2bfloat16_rn(1.0F);
            }
        }
        for (int kv_h = 0; kv_h < kKvHeads; ++kv_h) {
            const auto set_kv = [&](int k_row, float k_val, float v_val) {
                const size_t base =
                    ((static_cast<size_t>(k_row) * kKvHeads) + static_cast<size_t>(kv_h)) * kHd;
                for (int d = 0; d < 16; ++d) {
                    h_k[base + static_cast<size_t>(d)] = __float2bfloat16_rn(k_val);
                }
                for (int d = 0; d < kHd; ++d) {
                    h_v[base + static_cast<size_t>(d)] = __float2bfloat16_rn(v_val);
                }
            };
            set_kv(0, 1.0F, 2.0F);
            set_kv(1024, 1.0F, 6.0F);
            set_kv(1025, 2.0F, -20.0F);
        }

        std::vector<AttnNonPagedQTileDesc> h_tiles;
        ASSERT_EQ(build_nonpaged_varlen_q_tiles(cu, cu, kS, kS, h_tiles), WARP_OK);

        DevBuf<__nv_bfloat16> d_q(h_q);
        DevBuf<__nv_bfloat16> d_k(h_k);
        DevBuf<__nv_bfloat16> d_v(h_v);
        DevBuf<AttnNonPagedQTileDesc> d_tiles(h_tiles);
        DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(kS) * kHeads * kHd);
        d_out.fill_bf16_sentinel(stream.handle, kSentinelNanBits);

        const AttnNonPagedParams p{
            .q = d_q.ptr,
            .k = d_k.ptr,
            .v = d_v.ptr,
            .out = d_out.ptr,
            .total_q = kS,
            .total_k = kS,
            .d_tiles = d_tiles.ptr,
            .num_q_tiles = static_cast<int>(h_tiles.size()),
            .cfg = cfg,
        };
        ASSERT_EQ(attn_nonpaged_bf16(p, stream.handle), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

        const auto got = d_out.download(stream.handle);
        ASSERT_NO_FATAL_FAILURE(expect_no_sentinel_and_finite(got, kSentinelNanBits, "span1025"));
        for (int h = 0; h < kHeads; ++h) {
            const float v_q512 = __bfloat162float(
                got[((static_cast<size_t>(512) * kHeads) + static_cast<size_t>(h)) * kHd]);
            EXPECT_NEAR(v_q512, 4.0F, 2.0e-2F)
                << "q=512 must attend to full 1025-key span [0..1024] and exclude k=1025";
        }
    }
}

TEST(AttnNonPagedEmbgemma2GpuTest, NonPagedSplitDHd512Parity) {
    ScopedStream stream;
    ASSERT_NO_FATAL_FAILURE(stream.init());

    constexpr int kHd = 512;

    // 1. 4Q/1KV MQA, k_eq_v = false, attn_scale = 1.0 on S in {1, 17, 64, 512, 640}.
    {
        constexpr int kHeads = 4;
        constexpr int kKvHeads = 1;
        constexpr float kScale = 1.0F;
        const AttnNonPagedConfig cfg{
            .n_head = kHeads,
            .n_kv = kKvHeads,
            .head_dim = kHd,
            .attn_scale = kScale,
            .mask = AttnNonPagedMask::BidirectionalVarlen,
            .window_size = 0,
        };
        ASSERT_EQ(attn_nonpaged_prepare(cfg), WARP_OK);

        uint32_t seed = 3100U;
        for (const int s_len : {1, 17, 64, 512, 640}) {
            const std::array<int32_t, 2> cu{0, s_len};
            const auto h_q = make_tensor(s_len, kHeads, kHd, 0.22F, false, seed);
            const auto h_k = make_tensor(s_len, kKvHeads, kHd, 0.22F, false, seed + 13U);
            const auto h_v = make_tensor(s_len, kKvHeads, kHd, 0.5F, true, seed + 29U);
            seed += 50U;

            std::vector<AttnNonPagedQTileDesc> h_tiles;
            ASSERT_EQ(build_nonpaged_varlen_q_tiles(cu, cu, s_len, s_len, h_tiles), WARP_OK);

            DevBuf<__nv_bfloat16> d_q(h_q);
            DevBuf<__nv_bfloat16> d_k(h_k);
            DevBuf<__nv_bfloat16> d_v(h_v);
            DevBuf<AttnNonPagedQTileDesc> d_tiles(h_tiles);
            DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(s_len) * kHeads * kHd);
            d_out.fill_bf16_sentinel(stream.handle, kSentinelNanBits);

            const AttnNonPagedParams p{
                .q = d_q.ptr,
                .k = d_k.ptr,
                .v = d_v.ptr,
                .out = d_out.ptr,
                .total_q = s_len,
                .total_k = s_len,
                .d_tiles = d_tiles.ptr,
                .num_q_tiles = static_cast<int>(h_tiles.size()),
                .cfg = cfg,
            };
            ASSERT_EQ(attn_nonpaged_bf16(p, stream.handle), WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

            const auto got = d_out.download(stream.handle);
            const std::string tag = "SplitD_HD512_S=" + std::to_string(s_len);
            ASSERT_NO_FATAL_FAILURE(expect_no_sentinel_and_finite(got, kSentinelNanBits, tag));

            const std::vector<double> ref =
                fp64_bidir_varlen_ref(h_q, h_k, h_v, kHeads, kKvHeads, kHd, kScale, cu, 0, true);
            const ParityMetrics m = compute_parity(ref, got);
            EXPECT_GT(m.cosine, 0.99999) << tag;
            EXPECT_LT(m.max_abs_err, 1.0e-2) << tag;
        }
    }

    // 2. Varlen batch [13, 128, 257] (4Q/1KV MQA, attn_scale = 1.0) + tile_offset slicing parity.
    {
        constexpr int kHeads = 4;
        constexpr int kKvHeads = 1;
        constexpr float kScale = 1.0F;
        const std::array<int32_t, 4> cu{0, 13, 141, 398};
        const int total = cu.back();

        const AttnNonPagedConfig cfg{
            .n_head = kHeads,
            .n_kv = kKvHeads,
            .head_dim = kHd,
            .attn_scale = kScale,
            .mask = AttnNonPagedMask::BidirectionalVarlen,
        };
        ASSERT_EQ(attn_nonpaged_prepare(cfg), WARP_OK);

        const auto h_q = make_tensor(total, kHeads, kHd, 0.25F, false, 4101U);
        const auto h_k = make_tensor(total, kKvHeads, kHd, 0.25F, false, 4111U);
        const auto h_v = make_tensor(total, kKvHeads, kHd, 0.5F, true, 4127U);

        std::vector<AttnNonPagedQTileDesc> h_tiles;
        ASSERT_EQ(build_nonpaged_varlen_q_tiles(cu, cu, total, total, h_tiles), WARP_OK);
        ASSERT_EQ(h_tiles.size(), 8U);

        DevBuf<__nv_bfloat16> d_q(h_q);
        DevBuf<__nv_bfloat16> d_k(h_k);
        DevBuf<__nv_bfloat16> d_v(h_v);
        DevBuf<AttnNonPagedQTileDesc> d_tiles(h_tiles);
        DevBuf<__nv_bfloat16> d_out_full(static_cast<size_t>(total) * kHeads * kHd);
        DevBuf<__nv_bfloat16> d_out_sliced(static_cast<size_t>(total) * kHeads * kHd);
        d_out_full.fill_bf16_sentinel(stream.handle, kSentinelNanBits);
        d_out_sliced.fill_bf16_sentinel(stream.handle, kSentinelNanBits);

        const AttnNonPagedParams full_p{
            .q = d_q.ptr,
            .k = d_k.ptr,
            .v = d_v.ptr,
            .out = d_out_full.ptr,
            .total_q = total,
            .total_k = total,
            .d_tiles = d_tiles.ptr,
            .num_q_tiles = static_cast<int>(h_tiles.size()),
            .cfg = cfg,
        };
        ASSERT_EQ(attn_nonpaged_bf16(full_p, stream.handle), WARP_OK);

        constexpr std::array<std::pair<int, int>, 2> kSlices{{{0, 3}, {3, 5}}};
        for (const auto& [off, cnt] : kSlices) {
            AttnNonPagedParams sp = full_p;
            sp.out = d_out_sliced.ptr;
            sp.tile_offset = off;
            sp.num_q_tiles = cnt;
            ASSERT_EQ(attn_nonpaged_bf16(sp, stream.handle), WARP_OK);
        }
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

        const auto got_full = d_out_full.download(stream.handle);
        const auto got_sliced = d_out_sliced.download(stream.handle);
        ASSERT_NO_FATAL_FAILURE(
            expect_no_sentinel_and_finite(got_full, kSentinelNanBits, "SplitD_varlen_full"));
        ASSERT_NO_FATAL_FAILURE(
            expect_no_sentinel_and_finite(got_sliced, kSentinelNanBits, "SplitD_varlen_sliced"));
        ASSERT_EQ(
            std::memcmp(got_full.data(), got_sliced.data(), got_full.size() * sizeof(uint16_t)), 0);

        const std::vector<double> ref =
            fp64_bidir_varlen_ref(h_q, h_k, h_v, kHeads, kKvHeads, kHd, kScale, cu, 0, true);
        const ParityMetrics m = compute_parity(ref, got_full);
        EXPECT_GT(m.cosine, 0.99999);
        EXPECT_LT(m.max_abs_err, 1.0e-2);
    }

    // 3. General GQA (8Q/2KV) + non-unit scale + Split-D SWA (W = 512 on S = 640).
    {
        constexpr int kHeads = 8;
        constexpr int kKvHeads = 2;
        constexpr int kS = 640;
        const float kScale = 1.0F / std::sqrt(static_cast<float>(kHd));
        const std::array<int32_t, 2> cu{0, kS};

        const AttnNonPagedConfig cfg{
            .n_head = kHeads,
            .n_kv = kKvHeads,
            .head_dim = kHd,
            .attn_scale = kScale,
            .mask = AttnNonPagedMask::BidirectionalVarlen,
            .window_size = 512,
        };
        ASSERT_EQ(attn_nonpaged_prepare(cfg), WARP_OK);

        const auto h_q = make_tensor(kS, kHeads, kHd, 0.7F, false, 4501U);
        const auto h_k = make_tensor(kS, kKvHeads, kHd, 0.7F, false, 4513U);
        const auto h_v = make_tensor(kS, kKvHeads, kHd, 0.5F, true, 4523U);

        std::vector<AttnNonPagedQTileDesc> h_tiles;
        ASSERT_EQ(build_nonpaged_varlen_q_tiles(cu, cu, kS, kS, h_tiles), WARP_OK);

        DevBuf<__nv_bfloat16> d_q(h_q);
        DevBuf<__nv_bfloat16> d_k(h_k);
        DevBuf<__nv_bfloat16> d_v(h_v);
        DevBuf<AttnNonPagedQTileDesc> d_tiles(h_tiles);
        DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(kS) * kHeads * kHd);
        d_out.fill_bf16_sentinel(stream.handle, kSentinelNanBits);

        const AttnNonPagedParams p{
            .q = d_q.ptr,
            .k = d_k.ptr,
            .v = d_v.ptr,
            .out = d_out.ptr,
            .total_q = kS,
            .total_k = kS,
            .d_tiles = d_tiles.ptr,
            .num_q_tiles = static_cast<int>(h_tiles.size()),
            .cfg = cfg,
        };
        ASSERT_EQ(attn_nonpaged_bf16(p, stream.handle), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

        const auto got = d_out.download(stream.handle);
        ASSERT_NO_FATAL_FAILURE(expect_no_sentinel_and_finite(got, kSentinelNanBits, "SplitD_GQA"));

        const std::vector<double> ref =
            fp64_bidir_varlen_ref(h_q, h_k, h_v, kHeads, kKvHeads, kHd, kScale, cu, 512, true);
        const ParityMetrics m = compute_parity(ref, got);
        EXPECT_GT(m.cosine, 0.99999);
        EXPECT_LT(m.max_abs_err, 1.0e-2);
    }
}

TEST(AttnNonPagedEmbgemma2GpuTest, QkvNormRopeNonPagedParity) {
    ScopedStream stream;
    ASSERT_NO_FATAL_FAILURE(stream.init());

    struct Case {
        int hd;
        int n_head;
        int n_kv;
        float rope_theta;
        uint32_t seed;
    };
    const std::array<Case, 2> kCases = {{
        {.hd = 256, .n_head = 4, .n_kv = 2, .rope_theta = 10000.0F, .seed = 5101U},
        {.hd = 512, .n_head = 4, .n_kv = 1, .rope_theta = 1000000.0F, .seed = 5201U},
    }};

    constexpr float kEps = 1.0e-6F;
    // Varlen positions across 3 sequences + explicit boundary positions up to 2047.
    std::vector<int32_t> h_pos;
    for (int i = 0; i < 19; ++i) {
        h_pos.push_back(i);
    }
    for (int i = 0; i < 129; ++i) {
        h_pos.push_back(i);
    }
    for (int p : {0, 1, 7, 63, 64, 255, 256, 511, 512, 1023, 1024, 2047}) {
        h_pos.push_back(p);
    }
    const int total_tokens = static_cast<int>(h_pos.size());
    const DevBuf<int32_t> d_pos(h_pos);

    for (const auto& tc : kCases) {
        const int heads_per_row = tc.n_head + (2 * tc.n_kv);
        const auto h_qkv = make_tensor(total_tokens, heads_per_row, tc.hd, 1.2F, false, tc.seed);
        const auto h_qw = make_tensor(1, 1, tc.hd, 0.8F, false, tc.seed + 11U);
        const auto h_kw = make_tensor(1, 1, tc.hd, 0.8F, false, tc.seed + 23U);

        DevBuf<__nv_bfloat16> d_qkv(h_qkv);
        DevBuf<__nv_bfloat16> d_qw(h_qw);
        DevBuf<__nv_bfloat16> d_kw(h_kw);
        DevBuf<__nv_bfloat16> d_q(static_cast<size_t>(total_tokens) * tc.n_head * tc.hd);
        DevBuf<__nv_bfloat16> d_k(static_cast<size_t>(total_tokens) * tc.n_kv * tc.hd);
        DevBuf<__nv_bfloat16> d_v(static_cast<size_t>(total_tokens) * tc.n_kv * tc.hd);
        d_q.fill_bf16_sentinel(stream.handle, kSentinelNanBits);
        d_k.fill_bf16_sentinel(stream.handle, kSentinelNanBits);
        d_v.fill_bf16_sentinel(stream.handle, kSentinelNanBits);

        const AttnNonPagedQkvNormRopeParams p{
            .d_qkv = d_qkv.ptr,
            .d_q_norm_w = d_qw.ptr,
            .d_k_norm_w = d_kw.ptr,
            .d_positions = d_pos.ptr,
            .d_q = d_q.ptr,
            .d_k = d_k.ptr,
            .d_v = d_v.ptr,
            .total_tokens = total_tokens,
            .n_head = tc.n_head,
            .n_kv = tc.n_kv,
            .head_dim = tc.hd,
            .rope_theta = tc.rope_theta,
            .eps = kEps,
        };
        ASSERT_EQ(attn_qkv_norm_rope_nonpaged_bf16(p, stream.handle), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

        const auto got_q = d_q.download(stream.handle);
        const auto got_k = d_k.download(stream.handle);
        const auto got_v = d_v.download(stream.handle);
        const std::string tag = "QkvNormRope_HD=" + std::to_string(tc.hd);
        ASSERT_NO_FATAL_FAILURE(expect_no_sentinel_and_finite(got_q, kSentinelNanBits, tag + "_Q"));
        ASSERT_NO_FATAL_FAILURE(expect_no_sentinel_and_finite(got_k, kSentinelNanBits, tag + "_K"));
        ASSERT_NO_FATAL_FAILURE(expect_no_sentinel_and_finite(got_v, kSentinelNanBits, tag + "_V"));

        std::vector<double> ref_q;
        std::vector<double> ref_k;
        std::vector<double> ref_v;
        fp64_qkv_norm_rope_ref(h_qkv, h_qw, h_kw, h_pos, total_tokens, tc.n_head, tc.n_kv, tc.hd,
                               static_cast<double>(tc.rope_theta), static_cast<double>(kEps), ref_q,
                               ref_k, ref_v);

        const ParityMetrics mq = compute_parity(ref_q, got_q);
        const ParityMetrics mk = compute_parity(ref_k, got_k);
        const ParityMetrics mv = compute_parity(ref_v, got_v);
        EXPECT_GT(mq.cosine, 0.99999) << tag << " Q";
        EXPECT_LT(mq.max_abs_err, 2.0e-2) << tag << " Q";
        EXPECT_GT(mk.cosine, 0.99999) << tag << " K";
        EXPECT_LT(mk.max_abs_err, 2.0e-2) << tag << " K";
        EXPECT_GT(mv.cosine, 0.99999) << tag << " V";
        EXPECT_LT(mv.max_abs_err, 1.5e-2) << tag << " V";

        // Negative control on HD=512: verify upper pair i=100 (beyond 1/4 p-RoPE cutoff 64)
        // actually rotates at pos=2047, proving full standard NeoX RoPE rather than partial RoPE.
        if (tc.hd == 512) {
            const int last_row = total_tokens - 1;
            ASSERT_EQ(h_pos[static_cast<size_t>(last_row)], 2047);
            const size_t q_base = static_cast<size_t>(last_row) * tc.n_head * tc.hd;
            const size_t src_base = static_cast<size_t>(last_row) * heads_per_row * tc.hd;
            double ss = 0.0;
            for (int d = 0; d < tc.hd; ++d) {
                const double x =
                    static_cast<double>(__bfloat162float(h_qkv[src_base + static_cast<size_t>(d)]));
                ss += x * x;
            }
            const double inv_rms = 1.0 / std::sqrt((ss / tc.hd) + kEps);
            double max_unrot_diff = 0.0;
            for (int i = 64; i < 160; ++i) {
                const double x_val =
                    static_cast<double>(__bfloat162float(h_qkv[src_base + static_cast<size_t>(i)]));
                const double unrot =
                    x_val * inv_rms *
                    static_cast<double>(__bfloat162float(h_qw[static_cast<size_t>(i)]));
                const double got_val =
                    static_cast<double>(__bfloat162float(got_q[q_base + static_cast<size_t>(i)]));
                max_unrot_diff = std::max(max_unrot_diff, std::abs(unrot - got_val));
            }
            EXPECT_GT(max_unrot_diff, 0.1)
                << "Upper NeoX pairs [64..159] did not rotate (partial RoPE bug)";
        }
    }
}

TEST(AttnNonPagedEmbgemma2GpuTest, NegativeArgumentRejectionsPreserveSentinel) {
    ScopedStream stream;
    ASSERT_NO_FATAL_FAILURE(stream.init());

    constexpr int kT = 16;
    constexpr int kHeads = 4;
    constexpr int kKv = 1;
    constexpr int kHd = 512;

    DevBuf<__nv_bfloat16> d_buf(static_cast<size_t>(kT) * (kHeads + (2 * kKv)) * kHd);
    DevBuf<__nv_bfloat16> d_w(static_cast<size_t>(kHd));
    DevBuf<int32_t> d_pos(static_cast<size_t>(kT));
    DevBuf<AttnNonPagedQTileDesc> d_tiles(1U);
    DevBuf<__nv_bfloat16> d_guard(static_cast<size_t>(kT) * kHeads * kHd);
    d_guard.fill_bf16_sentinel(stream.handle, kSentinelNanBits);
    ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

    // Config & prepare rejections.
    AttnNonPagedConfig bad_cfg{
        .n_head = kHeads,
        .n_kv = kKv,
        .head_dim = 256,
        .attn_scale = 1.0F,
        .mask = AttnNonPagedMask::BidirectionalVarlen,
        .window_size = -1,
    };
    EXPECT_EQ(validate_attn_nonpaged_config(bad_cfg), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(attn_nonpaged_prepare(bad_cfg), WARP_ERR_INVALID_ARG);

    bad_cfg.window_size = 512;
    bad_cfg.mask = AttnNonPagedMask::IsolatedQuestions;
    EXPECT_EQ(attn_nonpaged_prepare(bad_cfg), WARP_ERR_INVALID_ARG);

    bad_cfg.head_dim = 512;
    bad_cfg.window_size = 0;
    EXPECT_EQ(attn_nonpaged_prepare(bad_cfg), WARP_ERR_INVALID_ARG);

    // attn_nonpaged_bf16 rejections.
    const AttnNonPagedParams base_p{
        .q = d_buf.ptr,
        .k = d_buf.ptr,
        .v = d_buf.ptr,
        .out = d_guard.ptr,
        .total_q = kT,
        .total_k = kT,
        .d_tiles = d_tiles.ptr,
        .num_q_tiles = 1,
        .cfg =
            AttnNonPagedConfig{
                .n_head = kHeads,
                .n_kv = kKv,
                .head_dim = 256,
                .attn_scale = 1.0F,
                .mask = AttnNonPagedMask::BidirectionalVarlen,
                .window_size = 512,
            },
        .window_size = 512,
    };
    {
        AttnNonPagedParams p = base_p;
        p.window_size = -1;
        EXPECT_EQ(attn_nonpaged_bf16(p, stream.handle), WARP_ERR_INVALID_ARG);

        p = base_p;
        p.window_size = 256; // conflicts with cfg.window_size == 512
        EXPECT_EQ(attn_nonpaged_bf16(p, stream.handle), WARP_ERR_INVALID_ARG);

        p = base_p;
        p.cfg.mask = AttnNonPagedMask::IsolatedQuestions;
        EXPECT_EQ(attn_nonpaged_bf16(p, stream.handle), WARP_ERR_INVALID_ARG);

        p = base_p;
        p.total_k = kT + 1; // symmetric SWA requires total_q == total_k
        EXPECT_EQ(attn_nonpaged_bf16(p, stream.handle), WARP_ERR_INVALID_ARG);

        p = base_p;
        p.cfg.head_dim = 512;
        p.total_q = kT - 1; // Split-D SWA also rejects total_q != total_k
        EXPECT_EQ(attn_nonpaged_bf16(p, stream.handle), WARP_ERR_INVALID_ARG);

        p = base_p;
        p.cfg.head_dim = 512;
        p.gate = d_buf.ptr;
        p.cfg.window_size = 0;
        p.window_size = 0;
        EXPECT_EQ(attn_nonpaged_bf16(p, stream.handle), WARP_ERR_INVALID_ARG);
    }

    // attn_qkv_norm_rope_nonpaged_bf16 rejections.
    const AttnNonPagedQkvNormRopeParams base_qkv{
        .d_qkv = d_buf.ptr,
        .d_q_norm_w = d_w.ptr,
        .d_k_norm_w = d_w.ptr,
        .d_positions = d_pos.ptr,
        .d_q = d_guard.ptr,
        .d_k = d_guard.ptr,
        .d_v = d_guard.ptr,
        .total_tokens = kT,
        .n_head = kHeads,
        .n_kv = kKv,
        .head_dim = kHd,
        .rope_theta = 1000000.0F,
        .eps = 1.0e-6F,
    };
    {
        AttnNonPagedQkvNormRopeParams p = base_qkv;
        p.head_dim = 128;
        EXPECT_EQ(attn_qkv_norm_rope_nonpaged_bf16(p, stream.handle), WARP_ERR_INVALID_ARG);

        p = base_qkv;
        p.rope_theta = 0.0F;
        EXPECT_EQ(attn_qkv_norm_rope_nonpaged_bf16(p, stream.handle), WARP_ERR_INVALID_ARG);

        p = base_qkv;
        p.eps = -1.0F;
        EXPECT_EQ(attn_qkv_norm_rope_nonpaged_bf16(p, stream.handle), WARP_ERR_INVALID_ARG);

        p = base_qkv;
        p.d_qkv = nullptr;
        EXPECT_EQ(attn_qkv_norm_rope_nonpaged_bf16(p, stream.handle), WARP_ERR_INVALID_ARG);

        p = base_qkv;
        p.d_q = d_guard.ptr + 1; // misaligned (< 16 B)
        EXPECT_EQ(attn_qkv_norm_rope_nonpaged_bf16(p, stream.handle), WARP_ERR_INVALID_ARG);
    }

    const auto guard_after = d_guard.download(stream.handle);
    for (const __nv_bfloat16 v : guard_after) {
        ASSERT_EQ(bf16_bits(v), kSentinelNanBits);
    }
}

TEST(AttnNonPagedEmbgemma2GpuTest, GateA1Benchmark) {
    ScopedStream stream;
    ScopedEvent ev_start;
    ScopedEvent ev_stop;
    ASSERT_NO_FATAL_FAILURE(stream.init());
    ASSERT_NO_FATAL_FAILURE(ev_start.init());
    ASSERT_NO_FATAL_FAILURE(ev_stop.init());

    constexpr int kMaxB = 32;
    constexpr int kMaxS = 2048;
    constexpr int kMaxT = kMaxB * kMaxS;
    constexpr int kWarmup = 3;
    constexpr int kIters = 10;

    const AttnNonPagedConfig swa_cfg{
        .n_head = 4,
        .n_kv = 2,
        .head_dim = 256,
        .attn_scale = 1.0F,
        .mask = AttnNonPagedMask::BidirectionalVarlen,
        .window_size = 512,
    };
    const AttnNonPagedConfig global_cfg{
        .n_head = 4,
        .n_kv = 1,
        .head_dim = 512,
        .attn_scale = 1.0F,
        .mask = AttnNonPagedMask::BidirectionalVarlen,
        .window_size = 0,
    };
    ASSERT_EQ(attn_nonpaged_prepare(swa_cfg), WARP_OK);
    ASSERT_EQ(attn_nonpaged_prepare(global_cfg), WARP_OK);

    // Allocate once for max shape (HD=512 4Q/1KV uses 640 MiB total, reused for HD=256 4Q/2KV).
    DevBuf<__nv_bfloat16> d_q(static_cast<size_t>(kMaxT) * 4U * 512U);
    DevBuf<__nv_bfloat16> d_k(static_cast<size_t>(kMaxT) * 1U * 512U);
    DevBuf<__nv_bfloat16> d_v(static_cast<size_t>(kMaxT) * 1U * 512U);
    DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(kMaxT) * 4U * 512U);
    DevBuf<uint32_t> d_bad(1U);

    launch_fill_bf16_pattern(d_q.ptr, d_q.count, 0.25F, 101U, stream.handle);
    launch_fill_bf16_pattern(d_k.ptr, d_k.count, 0.25F, 202U, stream.handle);
    launch_fill_bf16_pattern(d_v.ptr, d_v.count, 0.40F, 303U, stream.handle);
    ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

    std::printf("\n[GateA1Benchmark] Non-Paged Bidirectional Attention Latency (median us)\n");
    std::printf("  %-18s  %-6s  %-6s  %10s\n", "Kernel", "B", "S", "Median(us)");

    auto run_case = [&](const char* label, const AttnNonPagedConfig& cfg, int batch, int seq_len) {
        const int total = batch * seq_len;
        std::vector<int32_t> cu(static_cast<size_t>(batch) + 1U, 0);
        for (int b = 0; b <= batch; ++b) {
            cu[static_cast<size_t>(b)] = b * seq_len;
        }
        std::vector<AttnNonPagedQTileDesc> h_tiles;
        ASSERT_EQ(build_nonpaged_varlen_q_tiles(cu, cu, total, total, h_tiles), WARP_OK);
        DevBuf<AttnNonPagedQTileDesc> d_tiles(h_tiles);

        const size_t out_elems = static_cast<size_t>(total) * static_cast<size_t>(cfg.n_head) *
                                 static_cast<size_t>(cfg.head_dim);
        launch_fill_u16(d_out.ptr, out_elems, kSentinelNanBits, stream.handle);

        const AttnNonPagedParams p{
            .q = d_q.ptr,
            .k = d_k.ptr,
            .v = d_v.ptr,
            .out = d_out.ptr,
            .total_q = total,
            .total_k = total,
            .d_tiles = d_tiles.ptr,
            .num_q_tiles = static_cast<int>(h_tiles.size()),
            .cfg = cfg,
        };

        // First run validates zero sentinel / zero NaN on output.
        ASSERT_EQ(attn_nonpaged_bf16(p, stream.handle), WARP_OK);
        ASSERT_EQ(cudaMemsetAsync(d_bad.ptr, 0, sizeof(uint32_t), stream.handle), cudaSuccess);
        check_bf16_finite_non_sentinel_kernel<<<256U, 256U, 0U, stream.handle>>>(
            d_out.ptr, out_elems, kSentinelNanBits, d_bad.ptr);
        ASSERT_EQ(cudaGetLastError(), cudaSuccess);
        const auto bad = d_bad.download(stream.handle);
        ASSERT_EQ(bad[0], 0U) << label << " B=" << batch << " S=" << seq_len;

        for (int w = 0; w < kWarmup; ++w) {
            ASSERT_EQ(attn_nonpaged_bf16(p, stream.handle), WARP_OK);
        }
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

        std::vector<double> samples_us;
        samples_us.reserve(kIters);
        for (int it = 0; it < kIters; ++it) {
            ASSERT_EQ(cudaEventRecord(ev_start.handle, stream.handle), cudaSuccess);
            ASSERT_EQ(attn_nonpaged_bf16(p, stream.handle), WARP_OK);
            ASSERT_EQ(cudaEventRecord(ev_stop.handle, stream.handle), cudaSuccess);
            ASSERT_EQ(cudaEventSynchronize(ev_stop.handle), cudaSuccess);
            float ms = 0.0F;
            ASSERT_EQ(cudaEventElapsedTime(&ms, ev_start.handle, ev_stop.handle), cudaSuccess);
            samples_us.push_back(static_cast<double>(ms) * 1000.0);
        }
        std::sort(samples_us.begin(), samples_us.end());
        const double median_us = samples_us[samples_us.size() / 2U];
        EXPECT_GT(median_us, 0.0);
        std::printf("  %-18s  %-6d  %-6d  %10.2f\n", label, batch, seq_len, median_us);
    };

    for (const int b : {1, 8, 32}) {
        for (const int s : {32, 128, 512, 2048}) {
            ASSERT_NO_FATAL_FAILURE(run_case("SWA_HD256_W512", swa_cfg, b, s));
            ASSERT_NO_FATAL_FAILURE(run_case("SplitD_HD512", global_cfg, b, s));
        }
    }
}

} // namespace
} // namespace warp::attn
