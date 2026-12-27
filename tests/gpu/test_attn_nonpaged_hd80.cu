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
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace warp::attn {
namespace {

// Finite non-zero BF16 sentinel values: 0x7F7F (max finite BF16) and -13.5f (0xC158).
constexpr uint16_t kSentinelMaxFiniteBits = 0x7F7FU;
constexpr uint16_t kSentinelNeg13p5Bits = 0xC158U;

__global__ void fill_u16_kernel(uint16_t* dst, size_t n, uint16_t val) {
    const size_t idx =
        (static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x)) + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t i = idx; i < n; i += stride) {
        dst[i] = val;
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

    void fill_bf16_sentinel(cudaStream_t stream, uint16_t bits = kSentinelMaxFiniteBits) const {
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

// Generate padded [rows, n_heads, padded_hd] BF16 tensor with active lanes [0, active_hd)
// populated and padded lanes [active_hd, padded_hd) filled with exact 0.0f.
[[nodiscard]] std::vector<__nv_bfloat16> make_padded_tensor(int rows, int n_heads, int padded_hd,
                                                            int active_hd, float amp, bool is_value,
                                                            uint32_t seed) {
    std::vector<__nv_bfloat16> out(static_cast<size_t>(rows) * static_cast<size_t>(n_heads) *
                                       static_cast<size_t>(padded_hd),
                                   __float2bfloat16_rn(0.0F));
    uint32_t rng = seed;
    for (int r = 0; r < rows; ++r) {
        for (int h = 0; h < n_heads; ++h) {
            const size_t base =
                ((static_cast<size_t>(r) * static_cast<size_t>(n_heads)) + static_cast<size_t>(h)) *
                static_cast<size_t>(padded_hd);
            for (int d = 0; d < active_hd; ++d) {
                float val = rand_signed(rng, amp);
                if (is_value) {
                    const float wave = 0.35F * std::sin((0.023F * static_cast<float>(r)) +
                                                        (0.19F * static_cast<float>(d)) +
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

// Independent FP64 clean-room oracle over active lanes [0, active_hd) for selected query rows.
[[nodiscard]] ParityMetrics compare_against_fp64_varlen_oracle(
    std::span<const __nv_bfloat16> q, std::span<const __nv_bfloat16> k,
    std::span<const __nv_bfloat16> v, std::span<const __nv_bfloat16> got_out, int n_head, int n_kv,
    int in_hd, int out_hd, int active_hd, float attn_scale, std::span<const int32_t> cu_seqlens,
    std::span<const int> sample_rows) {
    const int group_size = n_head / n_kv;
    const auto scale_d = static_cast<double>(attn_scale);

    double dot_rg = 0.0;
    double norm_r = 0.0;
    double norm_g = 0.0;
    double max_abs = 0.0;

    std::vector<double> scores;
    std::vector<double> acc(static_cast<size_t>(active_hd), 0.0);

    for (const int row : sample_rows) {
        int seq_beg = 0;
        int seq_end = 0;
        for (size_t s = 0U; s + 1U < cu_seqlens.size(); ++s) {
            if (row >= cu_seqlens[s] && row < cu_seqlens[s + 1U]) {
                seq_beg = cu_seqlens[s];
                seq_end = cu_seqlens[s + 1U];
                break;
            }
        }
        const int seq_len = seq_end - seq_beg;
        scores.resize(static_cast<size_t>(seq_len));

        for (int h = 0; h < n_head; ++h) {
            const int kv_h = h / group_size;
            const size_t q_base = ((static_cast<size_t>(row) * static_cast<size_t>(n_head)) +
                                   static_cast<size_t>(h)) *
                                  static_cast<size_t>(in_hd);
            const size_t o_base = ((static_cast<size_t>(row) * static_cast<size_t>(n_head)) +
                                   static_cast<size_t>(h)) *
                                  static_cast<size_t>(out_hd);

            double m = -std::numeric_limits<double>::infinity();
            for (int j = 0; j < seq_len; ++j) {
                const int k_row = seq_beg + j;
                const size_t k_base = ((static_cast<size_t>(k_row) * static_cast<size_t>(n_kv)) +
                                       static_cast<size_t>(kv_h)) *
                                      static_cast<size_t>(in_hd);
                double dp = 0.0;
                for (int d = 0; d < active_hd; ++d) {
                    dp +=
                        static_cast<double>(__bfloat162float(q[q_base + static_cast<size_t>(d)])) *
                        static_cast<double>(__bfloat162float(k[k_base + static_cast<size_t>(d)]));
                }
                const double s = dp * scale_d;
                scores[static_cast<size_t>(j)] = s;
                m = std::max(m, s);
            }

            double sum_exp = 0.0;
            std::fill(acc.begin(), acc.end(), 0.0);
            for (int j = 0; j < seq_len; ++j) {
                const double w = std::exp(scores[static_cast<size_t>(j)] - m);
                sum_exp += w;
                const int k_row = seq_beg + j;
                const size_t v_base = ((static_cast<size_t>(k_row) * static_cast<size_t>(n_kv)) +
                                       static_cast<size_t>(kv_h)) *
                                      static_cast<size_t>(in_hd);
                for (int d = 0; d < active_hd; ++d) {
                    acc[static_cast<size_t>(d)] +=
                        w *
                        static_cast<double>(__bfloat162float(v[v_base + static_cast<size_t>(d)]));
                }
            }

            const double inv = (sum_exp > 0.0) ? (1.0 / sum_exp) : 0.0;
            for (int d = 0; d < active_hd; ++d) {
                const double ref_v = acc[static_cast<size_t>(d)] * inv;
                const double got_v =
                    static_cast<double>(__bfloat162float(got_out[o_base + static_cast<size_t>(d)]));
                dot_rg += ref_v * got_v;
                norm_r += ref_v * ref_v;
                norm_g += got_v * got_v;
                max_abs = std::max(max_abs, std::abs(ref_v - got_v));
            }
        }
    }

    const double denom = std::sqrt(norm_r) * std::sqrt(norm_g);
    return ParityMetrics{
        .cosine = (denom > 0.0) ? (dot_rg / denom) : 0.0,
        .max_abs_err = max_abs,
    };
}

[[nodiscard]] std::vector<int> build_boundary_sample_rows(std::span<const int32_t> cu_seqlens) {
    std::vector<int> rows;
    for (size_t s = 0U; s + 1U < cu_seqlens.size(); ++s) {
        const int beg = cu_seqlens[s];
        const int end = cu_seqlens[s + 1U];
        const int len = end - beg;
        if (len <= 640) {
            for (int r = beg; r < end; ++r) {
                rows.push_back(r);
            }
            continue;
        }
        // Cover every Br=64 tile start/end plus the full partial tail and interior samples.
        for (int off = 0; off < len; off += 64) {
            rows.push_back(beg + off);
            if ((off + 31) < len) {
                rows.push_back(beg + off + 31);
            }
            if ((off + 63) < len) {
                rows.push_back(beg + off + 63);
            }
        }
        for (int r = std::max(beg, end - 32); r < end; ++r) {
            rows.push_back(r);
        }
    }
    std::sort(rows.begin(), rows.end());
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
    return rows;
}

TEST(AttnNonPagedHd80GpuTest, SingleImagePlainAndUnpadParity) {
    ScopedStream stream;
    ASSERT_NO_FATAL_FAILURE(stream.init());

    struct Case {
        int m;
        int n_head;
        int n_kv;
        float attn_scale;
        uint16_t sentinel_bits;
        uint32_t seed;
    };
    const std::array<Case, 5> kCases = {{
        {.m = 256,
         .n_head = 16,
         .n_kv = 16,
         .attn_scale = 1.0F,
         .sentinel_bits = kSentinelMaxFiniteBits,
         .seed = 101U},
        {.m = 256,
         .n_head = 16,
         .n_kv = 16,
         .attn_scale = 1.0F / std::sqrt(72.0F),
         .sentinel_bits = kSentinelNeg13p5Bits,
         .seed = 202U},
        {.m = 256,
         .n_head = 16,
         .n_kv = 4,
         .attn_scale = 1.0F,
         .sentinel_bits = kSentinelMaxFiniteBits,
         .seed = 303U},
        {.m = 630,
         .n_head = 16,
         .n_kv = 16,
         .attn_scale = 1.0F,
         .sentinel_bits = kSentinelNeg13p5Bits,
         .seed = 404U},
        {.m = 2520,
         .n_head = 16,
         .n_kv = 16,
         .attn_scale = 1.0F,
         .sentinel_bits = kSentinelMaxFiniteBits,
         .seed = 505U},
    }};

    for (const auto& tc : kCases) {
        const AttnNonPagedConfig cfg{
            .n_head = tc.n_head,
            .n_kv = tc.n_kv,
            .head_dim = 80,
            .attn_scale = tc.attn_scale,
            .mask = AttnNonPagedMask::BidirectionalVarlen,
        };
        ASSERT_EQ(attn_nonpaged_prepare(cfg), WARP_OK);

        const float qk_amp = (tc.attn_scale == 1.0F) ? 0.45F : 1.0F;
        const auto h_q = make_padded_tensor(tc.m, tc.n_head, 80, 72, qk_amp, false, tc.seed);
        const auto h_k = make_padded_tensor(tc.m, tc.n_kv, 80, 72, qk_amp, false, tc.seed + 17U);
        const auto h_v = make_padded_tensor(tc.m, tc.n_kv, 80, 72, 0.5F, true, tc.seed + 31U);

        const std::array<int32_t, 2> cu{0, tc.m};
        std::vector<AttnNonPagedQTileDesc> h_tiles;
        ASSERT_EQ(build_nonpaged_varlen_q_tiles(cu, cu, tc.m, tc.m, h_tiles), WARP_OK);

        DevBuf<__nv_bfloat16> d_q(h_q);
        DevBuf<__nv_bfloat16> d_k(h_k);
        DevBuf<__nv_bfloat16> d_v(h_v);
        DevBuf<AttnNonPagedQTileDesc> d_tiles(h_tiles);
        DevBuf<__nv_bfloat16> d_out_plain(static_cast<size_t>(tc.m) *
                                          static_cast<size_t>(tc.n_head) * 80U);
        DevBuf<__nv_bfloat16> d_out_unpad(static_cast<size_t>(tc.m) *
                                          static_cast<size_t>(tc.n_head) * 72U);
        d_out_plain.fill_bf16_sentinel(stream.handle, tc.sentinel_bits);
        d_out_unpad.fill_bf16_sentinel(stream.handle, tc.sentinel_bits);

        const AttnNonPagedParams plain_params{
            .q = d_q.ptr,
            .k = d_k.ptr,
            .v = d_v.ptr,
            .out = d_out_plain.ptr,
            .total_q = tc.m,
            .total_k = tc.m,
            .d_tiles = d_tiles.ptr,
            .num_q_tiles = static_cast<int>(h_tiles.size()),
            .cfg = cfg,
            .unpadded_head_dim = 0,
            .tile_offset = 0,
        };
        ASSERT_EQ(attn_nonpaged_bf16(plain_params, stream.handle), WARP_OK);

        AttnNonPagedParams unpad_params = plain_params;
        unpad_params.out = d_out_unpad.ptr;
        unpad_params.unpadded_head_dim = 72;
        ASSERT_EQ(attn_nonpaged_bf16(unpad_params, stream.handle), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

        const auto got_plain = d_out_plain.download(stream.handle);
        const auto got_unpad = d_out_unpad.download(stream.handle);
        const std::string tag = "M=" + std::to_string(tc.m);
        ASSERT_NO_FATAL_FAILURE(expect_no_sentinel_and_finite(got_plain, tc.sentinel_bits, tag));
        ASSERT_NO_FATAL_FAILURE(expect_no_sentinel_and_finite(got_unpad, tc.sentinel_bits, tag));

        // Verify bit-exact parity between PlainStoreEpilogue<80> [0..72) and
        // UnpadStoreEpilogue<80, 72>, and exact 0.0f on padded lanes [72..79].
        for (int r = 0; r < tc.m; ++r) {
            for (int h = 0; h < tc.n_head; ++h) {
                const size_t p_base = ((static_cast<size_t>(r) * static_cast<size_t>(tc.n_head)) +
                                       static_cast<size_t>(h)) *
                                      80U;
                const size_t u_base = ((static_cast<size_t>(r) * static_cast<size_t>(tc.n_head)) +
                                       static_cast<size_t>(h)) *
                                      72U;
                for (int d = 0; d < 72; ++d) {
                    ASSERT_EQ(bf16_bits(got_unpad[u_base + static_cast<size_t>(d)]),
                              bf16_bits(got_plain[p_base + static_cast<size_t>(d)]))
                        << tag << " r=" << r << " h=" << h << " d=" << d;
                }
                for (int d = 72; d < 80; ++d) {
                    ASSERT_EQ(__bfloat162float(got_plain[p_base + static_cast<size_t>(d)]), 0.0F)
                        << tag << " pad lane r=" << r << " h=" << h << " d=" << d;
                }
            }
        }

        const std::vector<int> sample_rows = build_boundary_sample_rows(cu);
        const ParityMetrics metrics =
            compare_against_fp64_varlen_oracle(h_q, h_k, h_v, got_unpad, tc.n_head, tc.n_kv, 80, 72,
                                               72, tc.attn_scale, cu, sample_rows);
        EXPECT_GT(metrics.cosine, 0.99999) << tag;
        EXPECT_LT(metrics.max_abs_err, 1.0e-2) << tag;
    }
}

TEST(AttnNonPagedHd80GpuTest, MultiImageVarlenAndTileOffsetSlicing) {
    ScopedStream stream;
    ASSERT_NO_FATAL_FAILURE(stream.init());

    constexpr int kHeads = 16;
    constexpr int kKvHeads = 16;
    constexpr int kTotal = 3780;
    const std::array<int32_t, 4> cu{0, 630, 1260, kTotal};

    const AttnNonPagedConfig cfg{
        .n_head = kHeads,
        .n_kv = kKvHeads,
        .head_dim = 80,
        .attn_scale = 1.0F,
        .mask = AttnNonPagedMask::BidirectionalVarlen,
    };
    ASSERT_EQ(attn_nonpaged_prepare(cfg), WARP_OK);

    const auto h_q = make_padded_tensor(kTotal, kHeads, 80, 72, 0.45F, false, 701U);
    const auto h_k = make_padded_tensor(kTotal, kKvHeads, 80, 72, 0.45F, false, 709U);
    const auto h_v = make_padded_tensor(kTotal, kKvHeads, 80, 72, 0.5F, true, 719U);

    std::vector<AttnNonPagedQTileDesc> h_tiles;
    ASSERT_EQ(build_nonpaged_varlen_q_tiles(cu, cu, kTotal, kTotal, h_tiles), WARP_OK);
    ASSERT_EQ(h_tiles.size(), 60U);

    DevBuf<__nv_bfloat16> d_q(h_q);
    DevBuf<__nv_bfloat16> d_k(h_k);
    DevBuf<__nv_bfloat16> d_v(h_v);
    DevBuf<AttnNonPagedQTileDesc> d_tiles(h_tiles);

    DevBuf<__nv_bfloat16> d_out_full_plain(static_cast<size_t>(kTotal) * kHeads * 80U);
    DevBuf<__nv_bfloat16> d_out_full_unpad(static_cast<size_t>(kTotal) * kHeads * 72U);
    DevBuf<__nv_bfloat16> d_out_sliced_unpad(static_cast<size_t>(kTotal) * kHeads * 72U);
    d_out_full_plain.fill_bf16_sentinel(stream.handle, kSentinelMaxFiniteBits);
    d_out_full_unpad.fill_bf16_sentinel(stream.handle, kSentinelNeg13p5Bits);
    d_out_sliced_unpad.fill_bf16_sentinel(stream.handle, kSentinelMaxFiniteBits);

    const AttnNonPagedParams base{
        .q = d_q.ptr,
        .k = d_k.ptr,
        .v = d_v.ptr,
        .out = d_out_full_plain.ptr,
        .total_q = kTotal,
        .total_k = kTotal,
        .d_tiles = d_tiles.ptr,
        .num_q_tiles = static_cast<int>(h_tiles.size()),
        .cfg = cfg,
        .unpadded_head_dim = 0,
        .tile_offset = 0,
    };
    ASSERT_EQ(attn_nonpaged_bf16(base, stream.handle), WARP_OK);

    AttnNonPagedParams full_unpad = base;
    full_unpad.out = d_out_full_unpad.ptr;
    full_unpad.unpadded_head_dim = 72;
    ASSERT_EQ(attn_nonpaged_bf16(full_unpad, stream.handle), WARP_OK);

    // Cooperative tile slicing across 3 launches using tile_offset > 0.
    constexpr std::array<std::pair<int, int>, 3> kSlices{{{0, 13}, {13, 24}, {37, 23}}};
    for (const auto& [offset, count] : kSlices) {
        ASSERT_EQ(validate_nonpaged_tile_slice(static_cast<int>(h_tiles.size()), offset, count),
                  WARP_OK);
        AttnNonPagedParams slice_p = full_unpad;
        slice_p.out = d_out_sliced_unpad.ptr;
        slice_p.tile_offset = offset;
        slice_p.num_q_tiles = count;
        ASSERT_EQ(attn_nonpaged_bf16(slice_p, stream.handle), WARP_OK);
    }
    ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

    const auto got_plain = d_out_full_plain.download(stream.handle);
    const auto got_full = d_out_full_unpad.download(stream.handle);
    const auto got_sliced = d_out_sliced_unpad.download(stream.handle);

    ASSERT_NO_FATAL_FAILURE(
        expect_no_sentinel_and_finite(got_plain, kSentinelMaxFiniteBits, "varlen_plain"));
    ASSERT_NO_FATAL_FAILURE(
        expect_no_sentinel_and_finite(got_full, kSentinelNeg13p5Bits, "varlen_full"));
    ASSERT_NO_FATAL_FAILURE(
        expect_no_sentinel_and_finite(got_sliced, kSentinelMaxFiniteBits, "varlen_sliced"));

    // Bit-exact equality between full launch and tile_offset-sliced launches.
    ASSERT_EQ(std::memcmp(got_full.data(), got_sliced.data(), got_full.size() * sizeof(uint16_t)),
              0);

    // Bit-exact equality on [0..72) between plain HD=80 and unpad HD=72.
    for (int r = 0; r < kTotal; ++r) {
        for (int h = 0; h < kHeads; ++h) {
            const size_t p_base =
                ((static_cast<size_t>(r) * kHeads) + static_cast<size_t>(h)) * 80U;
            const size_t u_base =
                ((static_cast<size_t>(r) * kHeads) + static_cast<size_t>(h)) * 72U;
            for (int d = 0; d < 72; ++d) {
                ASSERT_EQ(bf16_bits(got_full[u_base + static_cast<size_t>(d)]),
                          bf16_bits(got_plain[p_base + static_cast<size_t>(d)]));
            }
        }
    }

    const std::vector<int> sample_rows = build_boundary_sample_rows(cu);
    const ParityMetrics metrics = compare_against_fp64_varlen_oracle(
        h_q, h_k, h_v, got_sliced, kHeads, kKvHeads, 80, 72, 72, 1.0F, cu, sample_rows);
    EXPECT_GT(metrics.cosine, 0.99999);
    EXPECT_LT(metrics.max_abs_err, 1.0e-2);
}

TEST(AttnNonPagedHd80GpuTest, Hd64NonPagedVarlenAndRuntimeScale) {
    ScopedStream stream;
    ASSERT_NO_FATAL_FAILURE(stream.init());

    constexpr int kHeads = 12;
    constexpr int kKvHeads = 12;
    constexpr int kTotal = 256;
    const std::array<int32_t, 3> cu{0, 96, kTotal};

    for (const float scale : {1.0F, 0.125F}) {
        const AttnNonPagedConfig cfg{
            .n_head = kHeads,
            .n_kv = kKvHeads,
            .head_dim = 64,
            .attn_scale = scale,
            .mask = AttnNonPagedMask::BidirectionalVarlen,
        };
        ASSERT_EQ(attn_nonpaged_prepare(cfg), WARP_OK);

        const float amp = (scale == 1.0F) ? 0.45F : 1.0F;
        const auto h_q = make_padded_tensor(kTotal, kHeads, 64, 64, amp, false, 801U);
        const auto h_k = make_padded_tensor(kTotal, kKvHeads, 64, 64, amp, false, 811U);
        const auto h_v = make_padded_tensor(kTotal, kKvHeads, 64, 64, 0.5F, true, 821U);

        std::vector<AttnNonPagedQTileDesc> h_tiles;
        ASSERT_EQ(build_nonpaged_varlen_q_tiles(cu, cu, kTotal, kTotal, h_tiles), WARP_OK);

        DevBuf<__nv_bfloat16> d_q(h_q);
        DevBuf<__nv_bfloat16> d_k(h_k);
        DevBuf<__nv_bfloat16> d_v(h_v);
        DevBuf<AttnNonPagedQTileDesc> d_tiles(h_tiles);
        DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(kTotal) * kHeads * 64U);
        d_out.fill_bf16_sentinel(stream.handle, kSentinelNeg13p5Bits);

        const AttnNonPagedParams p{
            .q = d_q.ptr,
            .k = d_k.ptr,
            .v = d_v.ptr,
            .out = d_out.ptr,
            .total_q = kTotal,
            .total_k = kTotal,
            .d_tiles = d_tiles.ptr,
            .num_q_tiles = static_cast<int>(h_tiles.size()),
            .cfg = cfg,
        };
        ASSERT_EQ(attn_nonpaged_bf16(p, stream.handle), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

        const auto got = d_out.download(stream.handle);
        ASSERT_NO_FATAL_FAILURE(expect_no_sentinel_and_finite(got, kSentinelNeg13p5Bits, "hd64"));

        const std::vector<int> sample_rows = build_boundary_sample_rows(cu);
        const ParityMetrics metrics = compare_against_fp64_varlen_oracle(
            h_q, h_k, h_v, got, kHeads, kKvHeads, 64, 64, 64, scale, cu, sample_rows);
        EXPECT_GT(metrics.cosine, 0.99999) << "scale=" << scale;
        EXPECT_LT(metrics.max_abs_err, 1.0e-2) << "scale=" << scale;
    }
}

TEST(AttnNonPagedHd80GpuTest, NegativeRedControlPadPollutionAndArgRejections) {
    ScopedStream stream;
    ASSERT_NO_FATAL_FAILURE(stream.init());

    constexpr int kM = 128;
    constexpr int kHeads = 16;
    const std::array<int32_t, 2> cu{0, kM};
    const AttnNonPagedConfig cfg{
        .n_head = kHeads,
        .n_kv = kHeads,
        .head_dim = 80,
        .attn_scale = 1.0F,
        .mask = AttnNonPagedMask::BidirectionalVarlen,
    };
    ASSERT_EQ(attn_nonpaged_prepare(cfg), WARP_OK);

    const auto h_q_clean = make_padded_tensor(kM, kHeads, 80, 72, 0.45F, false, 901U);
    const auto h_k_clean = make_padded_tensor(kM, kHeads, 80, 72, 0.45F, false, 907U);
    const auto h_v = make_padded_tensor(kM, kHeads, 80, 72, 0.5F, true, 911U);

    // Inject non-zero garbage ONLY into padded lanes [72..79] of Q and K.
    auto h_q_dirty = h_q_clean;
    auto h_k_dirty = h_k_clean;
    for (int r = 0; r < kM; ++r) {
        const float sign = ((r & 1) == 0) ? 2.0F : -2.0F;
        for (int h = 0; h < kHeads; ++h) {
            const size_t base = ((static_cast<size_t>(r) * kHeads) + static_cast<size_t>(h)) * 80U;
            for (int d = 72; d < 80; ++d) {
                h_q_dirty[base + static_cast<size_t>(d)] = __float2bfloat16_rn(sign);
                h_k_dirty[base + static_cast<size_t>(d)] =
                    __float2bfloat16_rn((r < (kM / 2)) ? 2.0F : -2.0F);
            }
        }
    }

    std::vector<AttnNonPagedQTileDesc> h_tiles;
    ASSERT_EQ(build_nonpaged_varlen_q_tiles(cu, cu, kM, kM, h_tiles), WARP_OK);

    DevBuf<__nv_bfloat16> d_q_clean(h_q_clean);
    DevBuf<__nv_bfloat16> d_k_clean(h_k_clean);
    DevBuf<__nv_bfloat16> d_q_dirty(h_q_dirty);
    DevBuf<__nv_bfloat16> d_k_dirty(h_k_dirty);
    DevBuf<__nv_bfloat16> d_v(h_v);
    DevBuf<AttnNonPagedQTileDesc> d_tiles(h_tiles);
    DevBuf<__nv_bfloat16> d_out_clean(static_cast<size_t>(kM) * kHeads * 72U);
    DevBuf<__nv_bfloat16> d_out_dirty(static_cast<size_t>(kM) * kHeads * 72U);
    d_out_clean.fill_bf16_sentinel(stream.handle, kSentinelMaxFiniteBits);
    d_out_dirty.fill_bf16_sentinel(stream.handle, kSentinelMaxFiniteBits);

    const AttnNonPagedParams clean_p{
        .q = d_q_clean.ptr,
        .k = d_k_clean.ptr,
        .v = d_v.ptr,
        .out = d_out_clean.ptr,
        .total_q = kM,
        .total_k = kM,
        .d_tiles = d_tiles.ptr,
        .num_q_tiles = static_cast<int>(h_tiles.size()),
        .cfg = cfg,
        .unpadded_head_dim = 72,
    };
    ASSERT_EQ(attn_nonpaged_bf16(clean_p, stream.handle), WARP_OK);

    AttnNonPagedParams dirty_p = clean_p;
    dirty_p.q = d_q_dirty.ptr;
    dirty_p.k = d_k_dirty.ptr;
    dirty_p.out = d_out_dirty.ptr;
    ASSERT_EQ(attn_nonpaged_bf16(dirty_p, stream.handle), WARP_OK);
    ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

    const auto got_clean = d_out_clean.download(stream.handle);
    const auto got_dirty = d_out_dirty.download(stream.handle);
    double max_diff = 0.0;
    for (size_t i = 0U; i < got_clean.size(); ++i) {
        max_diff =
            std::max(max_diff, std::abs(static_cast<double>(__bfloat162float(got_clean[i])) -
                                        static_cast<double>(__bfloat162float(got_dirty[i]))));
    }
    EXPECT_GT(max_diff, 1.0e-2) << "Red-control failed: dirty [72..79] lanes did not alter output";

    // API argument rejections leave sentinel output untouched.
    DevBuf<__nv_bfloat16> d_guard(static_cast<size_t>(kM) * kHeads * 80U);
    d_guard.fill_bf16_sentinel(stream.handle, kSentinelNeg13p5Bits);
    ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

    AttnNonPagedParams bad = clean_p;
    bad.out = d_guard.ptr;

    bad.tile_offset = -1;
    EXPECT_EQ(attn_nonpaged_bf16(bad, stream.handle), WARP_ERR_INVALID_ARG);

    bad = clean_p;
    bad.out = d_guard.ptr;
    bad.unpadded_head_dim = 64;
    EXPECT_EQ(attn_nonpaged_bf16(bad, stream.handle), WARP_ERR_INVALID_ARG);

    bad = clean_p;
    bad.out = d_guard.ptr;
    bad.gate = d_q_clean.ptr;
    bad.unpadded_head_dim = 0;
    EXPECT_EQ(attn_nonpaged_bf16(bad, stream.handle), WARP_ERR_INVALID_ARG);

    bad = clean_p;
    bad.out = d_guard.ptr;
    bad.cfg.head_dim = 64;
    bad.unpadded_head_dim = 72;
    EXPECT_EQ(attn_nonpaged_bf16(bad, stream.handle), WARP_ERR_INVALID_ARG);

    bad = clean_p;
    bad.out = d_guard.ptr;
    bad.cfg.head_dim = 256;
    bad.unpadded_head_dim = 72;
    EXPECT_EQ(attn_nonpaged_bf16(bad, stream.handle), WARP_ERR_INVALID_ARG);

    // Gated QKV prep remains strictly HD=256 only.
    const AttnNonPagedQkvPrepParams bad_prep{
        .q_proj = d_q_clean.ptr,
        .q_out = d_guard.ptr,
        .q_norm_w = d_k_clean.ptr,
        .d_q_positions = nullptr,
        .q_rows = 4,
        .n_head = kHeads,
        .n_kv = kHeads,
        .head_dim = 80,
    };
    EXPECT_EQ(attn_qkv_prep_gated_bf16(bad_prep, stream.handle), WARP_ERR_INVALID_ARG);

    const auto guard_after = d_guard.download(stream.handle);
    for (const __nv_bfloat16 v : guard_after) {
        ASSERT_EQ(bf16_bits(v), kSentinelNeg13p5Bits);
    }
}

} // namespace
} // namespace warp::attn
