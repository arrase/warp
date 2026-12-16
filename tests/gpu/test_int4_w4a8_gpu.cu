#include "golden.hpp"
#include "warp/kernels/gemma4_primitives.hpp"
#include "warp/kernels/int4_gemm.hpp"
#include "warp/kernels/quantize.hpp"
#include "warp/pdl_state.hpp"
#include "warp/warp_format.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace warp::kernels {
namespace {

constexpr int kSentinelByte = 0xA5;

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
    ~DevBuf() {
        if (ptr != nullptr) {
            (void)cudaFree(ptr);
        }
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    void upload(const std::vector<T>& src) const {
        ASSERT_EQ(src.size(), count);
        ASSERT_EQ(cudaMemcpy(ptr, src.data(), count * sizeof(T), cudaMemcpyHostToDevice),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
    }
    [[nodiscard]] std::vector<T> download() const {
        std::vector<T> dst(count);
        EXPECT_EQ(cudaMemcpy(dst.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        return dst;
    }
    void fill_sentinel(cudaStream_t stream = nullptr) const {
        ASSERT_EQ(cudaMemsetAsync(ptr, kSentinelByte, count * sizeof(T), stream), cudaSuccess);
        if (stream == nullptr) {
            ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
        }
    }
};

struct StreamGuard {
    cudaStream_t handle = nullptr;
    StreamGuard() {
        EXPECT_EQ(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking), cudaSuccess);
    }
    ~StreamGuard() {
        if (handle != nullptr) {
            (void)cudaStreamDestroy(handle);
        }
    }
    StreamGuard(const StreamGuard&) = delete;
    StreamGuard& operator=(const StreamGuard&) = delete;
};

template <typename T> void expect_all_sentinel(const DevBuf<T>& buf) {
    const auto data = buf.download();
    std::vector<std::byte> expected(data.size() * sizeof(T), static_cast<std::byte>(kSentinelByte));
    EXPECT_EQ(std::memcmp(data.data(), expected.data(), expected.size()), 0);
}

[[nodiscard]] uint32_t xorshift32(uint32_t& state) noexcept {
    state ^= state << 13U;
    state ^= state >> 17U;
    state ^= state << 5U;
    return state;
}

[[nodiscard]] float rand_sym(uint32_t& state, float scale = 1.0F) noexcept {
    const float u = static_cast<float>(xorshift32(state) & 0x00FFFFFFU) / 16777216.0F;
    return ((2.0F * u) - 1.0F) * scale;
}

[[nodiscard]] __nv_bfloat16 f32_to_bf16(float x) noexcept {
    return __float2bfloat16_rn(x);
}

[[nodiscard]] float bf16_to_f32(__nv_bfloat16 x) noexcept {
    return __bfloat162float(x);
}

[[nodiscard]] uint16_t f32_to_f16_bits(float x) noexcept {
    const __half h = __float2half_rn(x);
    uint16_t bits = 0U;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

[[nodiscard]] float f16_bits_to_f32(uint16_t bits) noexcept {
    __half_raw raw{};
    raw.x = bits;
    return __half2float(__half(raw));
}

[[nodiscard]] double ulp_bf16(double x) noexcept {
    const double ax = std::fabs(x);
    if (ax == 0.0) {
        return std::ldexp(1.0, -133);
    }
    int exp2 = 0;
    (void)std::frexp(ax, &exp2);
    // BF16 has 7 mantissa bits (8 bits of significand precision -> ulp = 2^(exp2 - 8)).
    return std::ldexp(1.0, std::max(exp2 - 8, -133));
}

[[nodiscard]] double ref_gelu_pytorch_tanh(double g) noexcept {
    constexpr double kSqrt2OverPi = 0.79788456080286535587989211986876;
    constexpr double kCubicCoeff = 0.044715;
    const double inner = kSqrt2OverPi * (g + (kCubicCoeff * g * g * g));
    if (inner < 0.0) {
        return g / (1.0 + std::exp(-2.0 * inner));
    }
    return 0.5 * g * (1.0 + std::tanh(inner));
}

struct SyntheticW4A8Case {
    std::vector<int8_t> act_codes;
    std::vector<float> act_scales;
    std::vector<uint8_t> w_codes;
    std::vector<uint16_t> w_scales;
};

[[nodiscard]] SyntheticW4A8Case make_synthetic_case(int m, int n, int k, uint32_t seed) {
    const int k_groups = k / 32;
    SyntheticW4A8Case c;
    c.act_codes.resize(static_cast<size_t>(m) * static_cast<size_t>(k));
    c.act_scales.resize(static_cast<size_t>(m) * static_cast<size_t>(k_groups));
    c.w_codes.resize(static_cast<size_t>(n) * static_cast<size_t>(k / 2));
    c.w_scales.resize(static_cast<size_t>(n / 64) * static_cast<size_t>(k_groups) * 64U);

    uint32_t rng = seed;
    for (int row = 0; row < m; ++row) {
        for (int g = 0; g < k_groups; ++g) {
            const float sc =
                0.002F + (0.015F * (static_cast<float>(xorshift32(rng) & 0xFFFFU) / 65536.0F));
            c.act_scales[(static_cast<size_t>(row) * static_cast<size_t>(k_groups)) + g] = sc;
            for (int j = 0; j < 32; ++j) {
                const int q = static_cast<int>(xorshift32(rng) % 255U) - 127;
                c.act_codes[(static_cast<size_t>(row) * static_cast<size_t>(k)) +
                            (static_cast<size_t>(g) * 32U) + j] = static_cast<int8_t>(q);
            }
        }
    }
    for (int row = 0; row < n; ++row) {
        for (int g = 0; g < k_groups; ++g) {
            const float sc =
                0.002F + (0.02F * (static_cast<float>(xorshift32(rng) & 0xFFFFU) / 65536.0F));
            c.w_scales[warp::int4_sym_g32_scale_index(
                static_cast<uint64_t>(row), static_cast<uint64_t>(g),
                static_cast<uint64_t>(k_groups))] = f32_to_f16_bits(sc);
            for (int j = 0; j < 16; ++j) {
                const uint8_t lo = static_cast<uint8_t>(xorshift32(rng) & 0x0FU);
                const uint8_t hi = static_cast<uint8_t>(xorshift32(rng) & 0x0FU);
                c.w_codes[(static_cast<size_t>(row) * static_cast<size_t>(k / 2)) +
                          (static_cast<size_t>(g) * 16U) + j] =
                    static_cast<uint8_t>(lo | (hi << 4));
            }
        }
    }
    return c;
}

// Clean-room FP64 oracle for dequant(act_q8_even_odd) * dequant(w_int4_row_k_lo_hi)^T.
void compute_fp64_w4a8_oracle(const SyntheticW4A8Case& c, int m, int n, int k,
                              std::vector<double>& y_ref, std::vector<double>& abs_sum) {
    const int k_groups = k / 32;
    const size_t total = static_cast<size_t>(m) * static_cast<size_t>(n);
    y_ref.assign(total, 0.0);
    abs_sum.assign(total, 0.0);

    for (int row = 0; row < m; ++row) {
        for (int col = 0; col < n; ++col) {
            double acc = 0.0;
            double abs_acc = 0.0;
            for (int g = 0; g < k_groups; ++g) {
                const double da = static_cast<double>(
                    c.act_scales[(static_cast<size_t>(row) * static_cast<size_t>(k_groups)) + g]);
                const uint16_t dw_bits = c.w_scales[warp::int4_sym_g32_scale_index(
                    static_cast<uint64_t>(col), static_cast<uint64_t>(g),
                    static_cast<uint64_t>(k_groups))];
                const double dw = static_cast<double>(f16_bits_to_f32(dw_bits));
                const double group_scale = da * dw;
                const size_t a_base = (static_cast<size_t>(row) * static_cast<size_t>(k)) +
                                      (static_cast<size_t>(g) * 32U);
                const size_t w_base = (static_cast<size_t>(col) * static_cast<size_t>(k / 2)) +
                                      (static_cast<size_t>(g) * 16U);
                int32_t dot = 0;
                int32_t abs_dot = 0;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t packed = c.w_codes[w_base + j];
                    const int32_t w_even = static_cast<int32_t>(packed & 0x0FU) - 8;
                    const int32_t w_odd = static_cast<int32_t>((packed >> 4U) & 0x0FU) - 8;
                    const int32_t a_even = static_cast<int32_t>(c.act_codes[a_base + j]);
                    const int32_t a_odd = static_cast<int32_t>(c.act_codes[a_base + 16U + j]);
                    dot += (a_even * w_even) + (a_odd * w_odd);
                    abs_dot +=
                        (std::abs(a_even) * std::abs(w_even)) + (std::abs(a_odd) * std::abs(w_odd));
                }
                acc += static_cast<double>(dot) * group_scale;
                abs_acc += static_cast<double>(abs_dot) * std::fabs(group_scale);
            }
            const size_t out_idx = (static_cast<size_t>(row) * static_cast<size_t>(n)) + col;
            y_ref[out_idx] = acc;
            abs_sum[out_idx] = abs_acc;
        }
    }
}

void verify_w4a8_synthetic_shape(int m, int n, int k, uint32_t seed) {
    const auto c = make_synthetic_case(m, n, k, seed);
    std::vector<double> y_ref;
    std::vector<double> abs_sum;
    compute_fp64_w4a8_oracle(c, m, n, k, y_ref, abs_sum);

    const DevBuf<int8_t> d_a(c.act_codes);
    const DevBuf<float> d_da(c.act_scales);
    const DevBuf<uint8_t> d_w(c.w_codes);
    const DevBuf<uint16_t> d_dw(c.w_scales);
    const DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(m) * static_cast<size_t>(n));
    d_out.fill_sentinel();

    ASSERT_EQ(w4a8_tma_gemm_bf16(d_a.ptr, d_da.ptr, d_w.ptr, d_dw.ptr, d_out.ptr, m, n, k, nullptr),
              WARP_OK)
        << "m=" << m << " n=" << n << " k=" << k;
    ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);

    const auto out_bf16 = d_out.download();
    std::vector<double> y_got(out_bf16.size());
    const double eps_k = std::ldexp(1.0, -16);
    for (size_t i = 0U; i < out_bf16.size(); ++i) {
        y_got[i] = static_cast<double>(bf16_to_f32(out_bf16[i]));
        ASSERT_TRUE(std::isfinite(y_got[i])) << "m=" << m << " n=" << n << " k=" << k << " i=" << i;
        const double tol = ulp_bf16(y_ref[i]) + (eps_k * abs_sum[i]);
        EXPECT_LE(std::fabs(y_got[i] - y_ref[i]), tol)
            << "m=" << m << " n=" << n << " k=" << k << " i=" << i << " got=" << y_got[i]
            << " ref=" << y_ref[i];
    }

    const auto cos_res = warp::cosine_similarity(y_ref, y_got);
    ASSERT_TRUE(cos_res.ok());
    EXPECT_GT(*cos_res.value, 0.99999) << "m=" << m << " n=" << n << " k=" << k;
}

[[nodiscard]] std::vector<double> dequantize_q8_g32_host(const std::vector<int8_t>& codes,
                                                         const std::vector<float>& scales,
                                                         int64_t rows, int64_t dim) {
    const int64_t groups = dim / 32LL;
    std::vector<double> out(static_cast<size_t>(rows) * static_cast<size_t>(dim), 0.0);
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t g = 0; g < groups; ++g) {
            const size_t gi = static_cast<size_t>((r * groups) + g);
            const double d = static_cast<double>(scales[gi]);
            const size_t cbase = gi * 32U;
            const size_t obase = (static_cast<size_t>(r) * static_cast<size_t>(dim)) +
                                 (static_cast<size_t>(g) * 32U);
            for (size_t j = 0U; j < 16U; ++j) {
                out[obase + (2U * j)] = static_cast<double>(codes[cbase + j]) * d;
                out[obase + (2U * j) + 1U] = static_cast<double>(codes[cbase + 16U + j]) * d;
            }
        }
    }
    return out;
}

void verify_q8_g32_tight_oracle(const std::vector<double>& ref_f64,
                                const std::vector<int8_t>& codes, const std::vector<float>& scales,
                                const std::vector<int32_t>* q_sums, int64_t rows, int64_t dim,
                                const char* label) {
    const int64_t groups = dim / 32LL;
    ASSERT_EQ(ref_f64.size(), static_cast<size_t>(rows * dim)) << label;
    ASSERT_EQ(codes.size(), static_cast<size_t>(rows * dim)) << label;
    ASSERT_EQ(scales.size(), static_cast<size_t>(rows * groups)) << label;
    if (q_sums != nullptr) {
        ASSERT_EQ(q_sums->size(), static_cast<size_t>(rows * groups)) << label;
    }

    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t g = 0; g < groups; ++g) {
            const size_t gi = static_cast<size_t>((r * groups) + g);
            const size_t rbase = (static_cast<size_t>(r) * static_cast<size_t>(dim)) +
                                 (static_cast<size_t>(g) * 32U);
            const size_t cbase = gi * 32U;

            float vals[32];
            float amax = 0.0F;
            for (int j = 0; j < 32; ++j) {
                vals[j] = static_cast<float>(ref_f64[rbase + static_cast<size_t>(j)]);
                amax = std::max(amax, std::fabs(vals[j]));
            }

            const float d_got = scales[gi];
            ASSERT_TRUE(std::isfinite(d_got)) << label << " r=" << r << " g=" << g;

            if (amax == 0.0F) {
                EXPECT_EQ(d_got, 0.0F) << label << " zero-group r=" << r << " g=" << g;
                for (int j = 0; j < 32; ++j) {
                    EXPECT_EQ(codes[cbase + static_cast<size_t>(j)], 0)
                        << label << " zero-group r=" << r << " g=" << g << " j=" << j;
                }
                if (q_sums != nullptr) {
                    EXPECT_EQ((*q_sums)[gi], 0)
                        << label << " zero-group q_sum r=" << r << " g=" << g;
                }
                continue;
            }

            const float d_ref = amax / 127.0F;
            const double rel_d =
                std::fabs(static_cast<double>(d_got) - static_cast<double>(d_ref)) /
                static_cast<double>(d_ref);
            EXPECT_GT(d_got, 0.0F) << label << " r=" << r << " g=" << g;
            EXPECT_LT(rel_d, 1e-5)
                << label << " r=" << r << " g=" << g << " d_got=" << d_got << " d_ref=" << d_ref;

            int32_t sum_got = 0;
            for (int j = 0; j < 32; ++j) {
                const size_t slot = ((j & 1) == 0) ? static_cast<size_t>(j >> 1)
                                                   : (16U + static_cast<size_t>(j >> 1));
                const int q_got = static_cast<int>(codes[cbase + slot]);
                const int q_ref =
                    std::clamp(static_cast<int>(std::llround(static_cast<double>(vals[j]) /
                                                             static_cast<double>(d_ref))),
                               -127, 127);
                EXPECT_GE(q_got, -127) << label << " r=" << r << " g=" << g << " j=" << j;
                EXPECT_LE(q_got, 127) << label << " r=" << r << " g=" << g << " j=" << j;
                EXPECT_LE(std::abs(q_got - q_ref), 1)
                    << label << " r=" << r << " g=" << g << " j=" << j << " q_got=" << q_got
                    << " q_ref=" << q_ref;
                sum_got += q_got;
            }
            if (q_sums != nullptr) {
                EXPECT_EQ((*q_sums)[gi], sum_got) << label << " q_sum r=" << r << " g=" << g;
            }
        }
    }
}

// =========================================================================
// 1. Synthetic FP64 Clean-Room Oracle Across Arbitrary Shapes & K-Tails
// =========================================================================
TEST(W4A8TmaGemmGpu, SyntheticArbitraryShapesAndKTails) {
    struct ShapeCase {
        int m;
        int n;
        int k;
    };
    const ShapeCase cases[] = {
        // K % 128 != 0 tail cases (k_groups % 4 in {1, 2, 3}) + N = 64 & N = 192!
        {1, 64, 32},
        {63, 64, 64},
        {64, 128, 96},
        {65, 192, 160},
        {129, 192, 160},
        // K % 128 == 0 cases across M boundaries (64x128 path and 128x128 path)
        {1, 64, 128},
        {63, 128, 256},
        {64, 192, 256},
        {65, 128, 256},
        {127, 64, 256},
        {128, 128, 256},
        {129, 192, 256},
        // Realistic K = 3840 (Gemma 4 hidden_dim)
        {17, 128, 3840},
        {129, 192, 3840},
    };
    uint32_t seed = 0x13579BDFU;
    for (const auto& sc : cases) {
        verify_w4a8_synthetic_shape(sc.m, sc.n, sc.k, seed);
        seed += 0x9E3779B9U;
    }
}

// =========================================================================
// 2. All-Zero Groups and Excess-8 Saturation Extremes (-8 and +7)
// =========================================================================
TEST(W4A8TmaGemmGpu, ZeroGroupsAndExcess8SaturationExtremes) {
    const int m = 65;
    const int n = 128;
    const int k = 256;
    const int k_groups = k / 32;

    SyntheticW4A8Case c;
    c.act_codes.assign(static_cast<size_t>(m) * k, static_cast<int8_t>(127));
    c.act_scales.assign(static_cast<size_t>(m) * k_groups, 0.01F);
    c.w_codes.assign(static_cast<size_t>(n) * (k / 2), 0x88U); // nib=8 -> q=0
    c.w_scales.assign(static_cast<size_t>(n / 64) * k_groups * 64U, f32_to_f16_bits(0.0F));

    // Row 0..31: all-zero group (scale=0, codes=0x88) -> exact 0.0!
    // Row 32..63: nib=0 (q=-8) with a=+127 -> exact maximum negative product!
    // Row 64..95: nib=15 (q=+7) with a=+127 -> exact maximum positive product!
    // Row 96..127: alternating nib=0 (even, q=-8) and nib=15 (odd, q=+7) with a_even=-127, a_odd=+127!
    for (int row = 0; row < m; ++row) {
        for (int g = 0; g < k_groups; ++g) {
            const size_t a_base = (static_cast<size_t>(row) * k) + (static_cast<size_t>(g) * 32U);
            if ((row & 1) == 1) {
                for (int j = 0; j < 16; ++j) {
                    c.act_codes[a_base + j] = static_cast<int8_t>(-127);
                    c.act_codes[a_base + 16U + j] = static_cast<int8_t>(127);
                }
            }
        }
    }
    for (int col = 32; col < n; ++col) {
        const uint8_t byte_val = (col < 64) ? 0x00U : ((col < 96) ? 0xFFU : 0xF0U);
        const uint16_t sc_bits = f32_to_f16_bits(0.025F);
        for (int g = 0; g < k_groups; ++g) {
            c.w_scales[warp::int4_sym_g32_scale_index(col, g, k_groups)] = sc_bits;
            for (int j = 0; j < 16; ++j) {
                c.w_codes[(static_cast<size_t>(col) * (k / 2)) + (static_cast<size_t>(g) * 16U) +
                          j] = byte_val;
            }
        }
    }

    std::vector<double> y_ref;
    std::vector<double> abs_sum;
    compute_fp64_w4a8_oracle(c, m, n, k, y_ref, abs_sum);

    const DevBuf<int8_t> d_a(c.act_codes);
    const DevBuf<float> d_da(c.act_scales);
    const DevBuf<uint8_t> d_w(c.w_codes);
    const DevBuf<uint16_t> d_dw(c.w_scales);
    const DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(m) * n);
    d_out.fill_sentinel();

    ASSERT_EQ(w4a8_tma_gemm_bf16(d_a.ptr, d_da.ptr, d_w.ptr, d_dw.ptr, d_out.ptr, m, n, k, nullptr),
              WARP_OK);
    ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);

    const auto out_bf16 = d_out.download();
    for (int row = 0; row < m; ++row) {
        for (int col = 0; col < n; ++col) {
            const size_t idx = (static_cast<size_t>(row) * n) + col;
            const double got = static_cast<double>(bf16_to_f32(out_bf16[idx]));
            if (col < 32) {
                EXPECT_EQ(got, 0.0) << "zero-group row=" << row << " col=" << col;
            } else {
                const double tol = ulp_bf16(y_ref[idx]) + (std::ldexp(1.0, -16) * abs_sum[idx]);
                EXPECT_LE(std::fabs(got - y_ref[idx]), tol)
                    << "extreme row=" << row << " col=" << col << " got=" << got
                    << " ref=" << y_ref[idx];
            }
        }
    }
}

// =========================================================================
// 3. Bit-Exact Chunk Invariance (M=512 == 256+256 AND 64x128 == 128x128)
// =========================================================================
TEST(W4A8TmaGemmGpu, BitExactChunkInvarianceAndCrossTileParity) {
    // Shape 1: M=512, N=8192, K=256 -> M=512 triggers 128x128 (tiles_128 = 4*64 = 256 >= 216),
    // while M=256 (tiles_128 = 128 < 216) and M=64 trigger 64x128!
    // Comparing M=512 vs [0..255] + [256..511] simultaneously proves BOTH chunk invariance
    // AND bit-exact parity between the 128x128 and 64x128 tile kernels!
    for (const auto [n, k] : std::vector<std::pair<int, int>>{{8192, 256}, {192, 160}}) {
        const int m = 512;
        const int half = 256;
        const int k_groups = k / 32;
        const auto c = make_synthetic_case(m, n, k, 0xCAFEBABEU + static_cast<uint32_t>(k));

        const DevBuf<int8_t> d_a(c.act_codes);
        const DevBuf<float> d_da(c.act_scales);
        const DevBuf<uint8_t> d_w(c.w_codes);
        const DevBuf<uint16_t> d_dw(c.w_scales);

        const DevBuf<__nv_bfloat16> d_full(static_cast<size_t>(m) * n);
        const DevBuf<__nv_bfloat16> d_chunked(static_cast<size_t>(m) * n);
        d_full.fill_sentinel();
        d_chunked.fill_sentinel();

        ASSERT_EQ(
            w4a8_tma_gemm_bf16(d_a.ptr, d_da.ptr, d_w.ptr, d_dw.ptr, d_full.ptr, m, n, k, nullptr),
            WARP_OK);

        // Split into 256 + 256 with 128 B aligned slice bases (256 * k and 256 * k_groups * 4
        // are both multiples of 128 B for k in {256, 160}!).
        ASSERT_EQ(w4a8_tma_gemm_bf16(d_a.ptr, d_da.ptr, d_w.ptr, d_dw.ptr, d_chunked.ptr, half, n,
                                     k, nullptr),
                  WARP_OK);
        ASSERT_EQ(w4a8_tma_gemm_bf16(d_a.ptr + (static_cast<size_t>(half) * k),
                                     d_da.ptr + (static_cast<size_t>(half) * k_groups), d_w.ptr,
                                     d_dw.ptr, d_chunked.ptr + (static_cast<size_t>(half) * n),
                                     half, n, k, nullptr),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);

        const auto full = d_full.download();
        const auto chunked = d_chunked.download();
        ASSERT_EQ(std::memcmp(full.data(), chunked.data(), full.size() * sizeof(__nv_bfloat16)), 0)
            << "Chunk invariance / cross-tile mismatch for N=" << n << " K=" << k;
    }

    // Single-wave 64x128 ST4 schedule (tiles_64 = 1*30 = 30 <= sm_count on RTX 5060 Ti):
    // verify M=32 under PdlScope matches 16+16 chunk split AND rows 0..31 of multi-wave M=128
    // bit-identically, plus sampled FP64 oracle across every N-tile!
    {
        const int m_big = 128;
        const int m_sw = 32;
        const int m_half = 16;
        const int n = 3840;
        const int k = 4096;
        const int k_groups = k / 32;
        const auto c = make_synthetic_case(m_big, n, k, 0x57401234U);

        const DevBuf<int8_t> d_a(c.act_codes);
        const DevBuf<float> d_da(c.act_scales);
        const DevBuf<uint8_t> d_w(c.w_codes);
        const DevBuf<uint16_t> d_dw(c.w_scales);

        const DevBuf<__nv_bfloat16> d_big(static_cast<size_t>(m_big) * n);
        const DevBuf<__nv_bfloat16> d_sw(static_cast<size_t>(m_sw) * n);
        const DevBuf<__nv_bfloat16> d_split(static_cast<size_t>(m_sw) * n);
        d_big.fill_sentinel();
        d_sw.fill_sentinel();
        d_split.fill_sentinel();

        ASSERT_EQ(w4a8_tma_gemm_bf16(d_a.ptr, d_da.ptr, d_w.ptr, d_dw.ptr, d_big.ptr, m_big, n, k,
                                     nullptr),
                  WARP_OK);
        {
            const warp::PdlScope pdl_scope;
            ASSERT_EQ(w4a8_tma_gemm_bf16(d_a.ptr, d_da.ptr, d_w.ptr, d_dw.ptr, d_sw.ptr, m_sw, n, k,
                                         nullptr),
                      WARP_OK);
            ASSERT_EQ(w4a8_tma_gemm_bf16(d_a.ptr, d_da.ptr, d_w.ptr, d_dw.ptr, d_split.ptr, m_half,
                                         n, k, nullptr),
                      WARP_OK);
            ASSERT_EQ(w4a8_tma_gemm_bf16(
                          d_a.ptr + (static_cast<size_t>(m_half) * k),
                          d_da.ptr + (static_cast<size_t>(m_half) * k_groups), d_w.ptr, d_dw.ptr,
                          d_split.ptr + (static_cast<size_t>(m_half) * n), m_half, n, k, nullptr),
                      WARP_OK);
        }
        ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);

        const auto big = d_big.download();
        const auto sw = d_sw.download();
        const auto split = d_split.download();
        ASSERT_EQ(std::memcmp(sw.data(), split.data(), sw.size() * sizeof(__nv_bfloat16)), 0)
            << "Single-wave M=32 vs 16+16 chunk split mismatch under PdlScope";
        ASSERT_EQ(std::memcmp(sw.data(), big.data(), sw.size() * sizeof(__nv_bfloat16)), 0)
            << "Single-wave M=32 (ST4) vs multi-wave M=128 (ST2) cross-tile mismatch";

        const double eps_k = std::ldexp(1.0, -16);
        for (int row = 0; row < m_sw; row += 4) {
            for (int col = 0; col < n; col += 128) {
                double acc = 0.0;
                double abs_acc = 0.0;
                for (int g = 0; g < k_groups; ++g) {
                    const double da = static_cast<double>(
                        c.act_scales[(static_cast<size_t>(row) * k_groups) + g]);
                    const double dw = static_cast<double>(f16_bits_to_f32(
                        c.w_scales[warp::int4_sym_g32_scale_index(col, g, k_groups)]));
                    const double gs = da * dw;
                    int dot = 0;
                    int abs_dot = 0;
                    const size_t ab =
                        (static_cast<size_t>(row) * k) + (static_cast<size_t>(g) * 32U);
                    const size_t wb =
                        (static_cast<size_t>(col) * (k / 2)) + (static_cast<size_t>(g) * 16U);
                    for (size_t j = 0U; j < 16U; ++j) {
                        const int ae = static_cast<int>(c.act_codes[ab + j]);
                        const int ao = static_cast<int>(c.act_codes[ab + 16U + j]);
                        const uint8_t pk = c.w_codes[wb + j];
                        const int we = static_cast<int>(pk & 0x0FU) - 8;
                        const int wo = static_cast<int>((pk >> 4U) & 0x0FU) - 8;
                        dot += (ae * we) + (ao * wo);
                        abs_dot += (std::abs(ae) * std::abs(we)) + (std::abs(ao) * std::abs(wo));
                    }
                    acc += static_cast<double>(dot) * gs;
                    abs_acc += static_cast<double>(abs_dot) * std::fabs(gs);
                }
                const double got =
                    static_cast<double>(bf16_to_f32(sw[(static_cast<size_t>(row) * n) + col]));
                const double tol = ulp_bf16(acc) + (eps_k * abs_acc);
                EXPECT_LE(std::fabs(got - acc), tol)
                    << "Single-wave FP64 oracle mismatch row=" << row << " col=" << col;
            }
        }
    }
}

// =========================================================================
// 4. Real Gemma 4 12B QAT Golden Activations (12 Real + 2 Student-t nu=3)
//    + End-to-End MLP Fused Gate D(b) Chain Verification!
// =========================================================================
TEST(W4A8TmaGemmGpu, RealGemma4GoldenActivationsAndMlpChain) {
    const std::filesystem::path root(WARP_SOURCE_DIR);
    const auto warp_path = root / ".warp_golden" / "gemma4:12b-it-qat.warp";
    const auto acts_dir = root / ".warp_golden" / "gemma4_12b_it_qat_acts";

    ASSERT_TRUE(std::filesystem::exists(warp_path)) << "Missing " << warp_path;
    ASSERT_TRUE(std::filesystem::exists(acts_dir)) << "Missing " << acts_dir;

    auto wf_res = warp::WarpFile::open(warp_path);
    ASSERT_TRUE(wf_res.ok()) << wf_res.error;
    const auto& wf = *wf_res.value;

    auto idx_res = wf.load_tensor_index();
    ASSERT_TRUE(idx_res.ok()) << idx_res.error;
    const auto& tidx = *idx_res.value;

    auto pkg_res = warp::GoldenPackage::open(acts_dir);
    ASSERT_TRUE(pkg_res.ok()) << pkg_res.error;
    const auto& pkg = *pkg_res.value;

    struct ProjCheck {
        const char* in_name;
        const char* ref_name;
        const char* weight_name;
    };
    const ProjCheck checks[] = {
        {"layers.0.qkv_in", "layers.0.qkv_ref",
         "model.language_model.layers.0.self_attn.qkv_proj.weight"},
        {"layers.0.o_in", "layers.0.o_ref",
         "model.language_model.layers.0.self_attn.o_proj.weight"},
        {"layers.0.gate_up_in", "layers.0.gate_up_ref",
         "model.language_model.layers.0.mlp.gate_up_proj.weight"},
        {"layers.0.down_in", "layers.0.down_ref",
         "model.language_model.layers.0.mlp.down_proj.weight"},
        {"layers.5.qkv_in", "layers.5.qk_ref",
         "model.language_model.layers.5.self_attn.qk_proj.weight"},
        {"layers.5.o_in", "layers.5.o_ref",
         "model.language_model.layers.5.self_attn.o_proj.weight"},
        {"layers.5.gate_up_in", "layers.5.gate_up_ref",
         "model.language_model.layers.5.mlp.gate_up_proj.weight"},
        {"layers.5.down_in", "layers.5.down_ref",
         "model.language_model.layers.5.mlp.down_proj.weight"},
        {"layers.47.qkv_in", "layers.47.qk_ref",
         "model.language_model.layers.47.self_attn.qk_proj.weight"},
        {"layers.47.o_in", "layers.47.o_ref",
         "model.language_model.layers.47.self_attn.o_proj.weight"},
        {"layers.47.gate_up_in", "layers.47.gate_up_ref",
         "model.language_model.layers.47.mlp.gate_up_proj.weight"},
        {"layers.47.down_in", "layers.47.down_ref",
         "model.language_model.layers.47.mlp.down_proj.weight"},
        {"student_t_nu3.gate_up_in", "student_t_nu3.gate_up_ref",
         "model.language_model.layers.47.mlp.gate_up_proj.weight"},
        {"student_t_nu3.down_in", "student_t_nu3.down_ref",
         "model.language_model.layers.47.mlp.down_proj.weight"},
    };

    auto load_int4_weight = [&](std::string_view name, std::vector<uint8_t>& codes,
                                std::vector<uint16_t>& scales, int64_t& n_out, int64_t& k_out) {
        const auto* td = tidx.find(name);
        ASSERT_NE(td, nullptr) << "Weight not found: " << name;
        ASSERT_EQ(td->codec, warp::WarpCodec::INT4_SYM_G32);
        ASSERT_EQ(td->shape.size(), 2U);
        n_out = static_cast<int64_t>(td->shape[0]);
        k_out = static_cast<int64_t>(td->shape[1]);

        const auto* sec = wf.find_section(td->section);
        ASSERT_NE(sec, nullptr);
        codes.resize(td->data_size);
        scales.resize(td->scales_size / sizeof(uint16_t));

        auto r1 = wf.read_range_into(sec->offset + td->data_offset, td->data_size,
                                     reinterpret_cast<std::byte*>(codes.data()), 1U,
                                     warp::WarpReadMode::BufferedOnly);
        ASSERT_TRUE(r1.ok()) << r1.error;
        auto r2 = wf.read_range_into(sec->offset + td->scales_offset, td->scales_size,
                                     reinterpret_cast<std::byte*>(scales.data()), 1U,
                                     warp::WarpReadMode::BufferedOnly);
        ASSERT_TRUE(r2.ok()) << r2.error;
    };

    int sm_count = 0;
    ASSERT_EQ(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0), cudaSuccess);
    ASSERT_GT(sm_count, 0);

    for (const auto& ck : checks) {
        const auto* in_entry = pkg.find_tensor(ck.in_name);
        ASSERT_NE(in_entry, nullptr) << ck.in_name;
        ASSERT_EQ(in_entry->shape.size(), 2U);
        const auto m = static_cast<int64_t>(in_entry->shape[0]);
        const auto k = static_cast<int64_t>(in_entry->shape[1]);

        auto in_f32_res = pkg.read_f32(ck.in_name);
        ASSERT_TRUE(in_f32_res.ok()) << in_f32_res.error;
        const auto& in_f32 = *in_f32_res.value;

        auto ref_f64_res = pkg.read_f64(ck.ref_name);
        ASSERT_TRUE(ref_f64_res.ok()) << ref_f64_res.error;
        const auto& ref_f64 = *ref_f64_res.value;

        std::vector<__nv_bfloat16> in_bf16(in_f32.size());
        for (size_t i = 0U; i < in_f32.size(); ++i) {
            in_bf16[i] = f32_to_bf16(in_f32[i]);
        }

        std::vector<uint8_t> w_codes;
        std::vector<uint16_t> w_scales;
        int64_t wn = 0;
        int64_t wk = 0;
        load_int4_weight(ck.weight_name, w_codes, w_scales, wn, wk);
        ASSERT_EQ(wk, k);
        ASSERT_EQ(ref_f64.size(), static_cast<size_t>(m * wn));

        const DevBuf<__nv_bfloat16> d_in(in_bf16);
        const DevBuf<int8_t> d_a(static_cast<size_t>(m * k));
        const DevBuf<float> d_da(static_cast<size_t>(m * (k / 32LL)));
        const DevBuf<uint8_t> d_w(w_codes);
        const DevBuf<uint16_t> d_dw(w_scales);
        const DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(m * wn));
        const DevBuf<__nv_bfloat16> d_w4a16(static_cast<size_t>(m * wn));
        const size_t sk_bytes = w4a16_decode_scratch_bytes(m, wn, k, sm_count);
        const DevBuf<uint8_t> d_sk(sk_bytes);
        d_a.fill_sentinel();
        d_da.fill_sentinel();
        d_out.fill_sentinel();
        d_w4a16.fill_sentinel();
        if (sk_bytes > 0U) {
            d_sk.fill_sentinel();
        }

        ASSERT_EQ(act_q8_g32_bf16(d_in.ptr, d_a.ptr, d_da.ptr, nullptr, m, k, nullptr), WARP_OK);
        ASSERT_EQ(
            w4a8_tma_gemm_bf16(d_a.ptr, d_da.ptr, d_w.ptr, d_dw.ptr, d_out.ptr, m, wn, k, nullptr),
            WARP_OK);
        ASSERT_EQ(w4a16_decode_gemm_bf16(d_in.ptr, d_w.ptr, d_dw.ptr, d_w4a16.ptr, m, wn, k,
                                         sm_count, d_sk.ptr, sk_bytes, nullptr),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);

        const auto out_bf16 = d_out.download();
        const auto w4a16_bf16 = d_w4a16.download();
        std::vector<double> got_f64(out_bf16.size());
        std::vector<double> w4a16_f64(w4a16_bf16.size());
        for (size_t i = 0U; i < out_bf16.size(); ++i) {
            got_f64[i] = static_cast<double>(bf16_to_f32(out_bf16[i]));
            w4a16_f64[i] = static_cast<double>(bf16_to_f32(w4a16_bf16[i]));
        }

        const auto cos_r = warp::cosine_similarity(ref_f64, got_f64);
        const auto rel_r = warp::rel_l2_err(ref_f64, got_f64);
        const auto cos_w4a16 = warp::cosine_similarity(w4a16_f64, got_f64);
        const auto rel_w4a16 = warp::rel_l2_err(w4a16_f64, got_f64);
        ASSERT_TRUE(cos_r.ok()) << ck.ref_name;
        ASSERT_TRUE(rel_r.ok()) << ck.ref_name;
        ASSERT_TRUE(cos_w4a16.ok()) << ck.ref_name;
        ASSERT_TRUE(rel_w4a16.ok()) << ck.ref_name;

        std::string prop_key = ck.ref_name;
        std::replace(prop_key.begin(), prop_key.end(), '.', '_');
        char rel_buf[32];
        std::snprintf(rel_buf, sizeof(rel_buf), "%.6f", *rel_w4a16.value);
        RecordProperty("w4a8_vs_w4a16_rel_l2_" + prop_key, rel_buf);

        std::printf("[GOLDEN W4A8] %-26s [%ldx%ldx%ld] vs_fp64(cos=%.7f rel=%.6f) "
                    "vs_w4a16(cos=%.7f rel=%.6f)\n",
                    ck.ref_name, m, wn, k, *cos_r.value, *rel_r.value, *cos_w4a16.value,
                    *rel_w4a16.value);
        EXPECT_GT(*cos_r.value, 0.9995) << ck.ref_name;
        EXPECT_LT(*rel_r.value, 0.02) << ck.ref_name;
        EXPECT_GT(*cos_w4a16.value, 0.9995) << ck.ref_name << " (W4A8 vs W4A16)";
        EXPECT_LT(*rel_w4a16.value, 0.02) << ck.ref_name << " (W4A8 vs W4A16)";
    }

    // Also verify full real-model MLP chain:
    // act_q8_g32(gate_up_in) -> w4a8(gate_up) -> geglu_q8_g32_bf16 -> w4a8(down) vs down_ref!
    for (const int layer : {0, 47}) {
        const std::string pfx = "layers." + std::to_string(layer);
        const std::string wpfx = "model.language_model.layers." + std::to_string(layer) + ".mlp.";
        auto gu_in_r = pkg.read_f32(pfx + ".gate_up_in");
        auto dn_ref_r = pkg.read_f64(pfx + ".down_ref");
        ASSERT_TRUE(gu_in_r.ok());
        ASSERT_TRUE(dn_ref_r.ok());

        const int64_t m = 64LL;
        const int64_t hidden = 3840LL;
        const int64_t ffn = 15360LL;
        std::vector<__nv_bfloat16> gu_in_bf16(gu_in_r.value->size());
        for (size_t i = 0U; i < gu_in_bf16.size(); ++i) {
            gu_in_bf16[i] = f32_to_bf16((*gu_in_r.value)[i]);
        }

        std::vector<uint8_t> w_gu_c, w_dn_c;
        std::vector<uint16_t> w_gu_s, w_dn_s;
        int64_t n1 = 0, k1 = 0, n2 = 0, k2 = 0;
        load_int4_weight(wpfx + "gate_up_proj.weight", w_gu_c, w_gu_s, n1, k1);
        load_int4_weight(wpfx + "down_proj.weight", w_dn_c, w_dn_s, n2, k2);
        ASSERT_EQ(n1, 2LL * ffn);
        ASSERT_EQ(k1, hidden);
        ASSERT_EQ(n2, hidden);
        ASSERT_EQ(k2, ffn);

        const DevBuf<__nv_bfloat16> d_in(gu_in_bf16);
        const DevBuf<int8_t> d_a1(static_cast<size_t>(m * hidden));
        const DevBuf<float> d_da1(static_cast<size_t>(m * (hidden / 32LL)));
        const DevBuf<uint8_t> d_wgu(w_gu_c);
        const DevBuf<uint16_t> d_dwgu(w_gu_s);
        const DevBuf<__nv_bfloat16> d_gu_out(static_cast<size_t>(m * 2LL * ffn));
        const DevBuf<int8_t> d_a2(static_cast<size_t>(m * ffn));
        const DevBuf<float> d_da2(static_cast<size_t>(m * (ffn / 32LL)));
        const DevBuf<uint8_t> d_wdn(w_dn_c);
        const DevBuf<uint16_t> d_dwdn(w_dn_s);
        const DevBuf<__nv_bfloat16> d_dn_out(static_cast<size_t>(m * hidden));
        d_gu_out.fill_sentinel();
        d_a2.fill_sentinel();
        d_da2.fill_sentinel();
        d_dn_out.fill_sentinel();

        ASSERT_EQ(act_q8_g32_bf16(d_in.ptr, d_a1.ptr, d_da1.ptr, nullptr, m, hidden, nullptr),
                  WARP_OK);
        ASSERT_EQ(w4a8_tma_gemm_bf16(d_a1.ptr, d_da1.ptr, d_wgu.ptr, d_dwgu.ptr, d_gu_out.ptr, m,
                                     2LL * ffn, hidden, nullptr),
                  WARP_OK);
        ASSERT_EQ(geglu_q8_g32_bf16(d_gu_out.ptr, d_a2.ptr, d_da2.ptr, m, ffn, nullptr), WARP_OK);
        ASSERT_EQ(w4a8_tma_gemm_bf16(d_a2.ptr, d_da2.ptr, d_wdn.ptr, d_dwdn.ptr, d_dn_out.ptr, m,
                                     hidden, ffn, nullptr),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);

        const auto dn_bf16 = d_dn_out.download();
        std::vector<double> dn_got(dn_bf16.size());
        for (size_t i = 0U; i < dn_bf16.size(); ++i) {
            dn_got[i] = static_cast<double>(bf16_to_f32(dn_bf16[i]));
        }
        const auto cos_r = warp::cosine_similarity(*dn_ref_r.value, dn_got);
        const auto rel_r = warp::rel_l2_err(*dn_ref_r.value, dn_got);
        ASSERT_TRUE(cos_r.ok());
        ASSERT_TRUE(rel_r.ok());
        std::printf("[GOLDEN MLP CHAIN L%02d]     cos=%.7f rel_l2=%.6f\n", layer, *cos_r.value,
                    *rel_r.value);
        EXPECT_GT(*cos_r.value, 0.999) << "layer=" << layer;
        EXPECT_LT(*rel_r.value, 0.04) << "layer=" << layer;
    }
}

// =========================================================================
// 5. Gate D(b): Fused geglu_q8_g32_bf16 Parity (FP64 Oracle + Unfused Chain)
// =========================================================================
TEST(W4A8TmaGemmGpu, GegluQ8G32ParityAndExtremeNegativeGate) {
    for (const auto [rows, ffn] :
         std::vector<std::pair<int64_t, int64_t>>{{1, 32}, {7, 96}, {5, 160}, {64, 15360}}) {
        uint32_t rng = 0x55AA1234U + static_cast<uint32_t>(ffn);
        std::vector<__nv_bfloat16> h_in(static_cast<size_t>(rows * 2LL * ffn));
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = 0; c < ffn; ++c) {
                float gv = rand_sym(rng, 4.0F);
                float uv = rand_sym(rng, 4.0F);
                // Force all-zero group on group 0 of row 0, sign-mixed heavy outliers on group 1 of
                // row 0 (when ffn >= 64), and extreme negative gate on group 0 of last row (rows>1)
                if (r == 0 && c < 32) {
                    gv = 0.0F;
                    uv = 0.0F;
                } else if (r == 0 && c >= 32 && c < 64) {
                    const bool is_outlier = (c == 33 || c == 50);
                    gv =
                        is_outlier ? ((c == 33) ? 18.0F : 16.0F) : (((c & 1) == 0) ? 1.5F : -0.75F);
                    uv =
                        is_outlier ? ((c == 33) ? 8.0F : -7.5F) : (((c & 2) == 0) ? 0.05F : -0.05F);
                } else if (rows > 1 && r == rows - 1 && c < 32) {
                    gv = -12.0F - static_cast<float>(c % 8);
                    uv = 3.5F;
                }
                h_in[static_cast<size_t>((r * 2LL * ffn) + c)] = f32_to_bf16(gv);
                h_in[static_cast<size_t>((r * 2LL * ffn) + ffn + c)] = f32_to_bf16(uv);
            }
        }

        // Clean-room FP64 GeGLU reference
        std::vector<double> ref_f64(static_cast<size_t>(rows * ffn));
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = 0; c < ffn; ++c) {
                const double g = static_cast<double>(
                    bf16_to_f32(h_in[static_cast<size_t>((r * 2LL * ffn) + c)]));
                const double u = static_cast<double>(
                    bf16_to_f32(h_in[static_cast<size_t>((r * 2LL * ffn) + ffn + c)]));
                ref_f64[static_cast<size_t>((r * ffn) + c)] = ref_gelu_pytorch_tanh(g) * u;
            }
        }

        const DevBuf<__nv_bfloat16> d_in(h_in);
        const DevBuf<int8_t> d_codes(static_cast<size_t>(rows * ffn));
        const DevBuf<float> d_scales(static_cast<size_t>(rows * (ffn / 32LL)));
        d_codes.fill_sentinel();
        d_scales.fill_sentinel();

        ASSERT_EQ(geglu_q8_g32_bf16(d_in.ptr, d_codes.ptr, d_scales.ptr, rows, ffn, nullptr),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);

        const auto codes = d_codes.download();
        const auto scales = d_scales.download();
        verify_q8_g32_tight_oracle(ref_f64, codes, scales, nullptr, rows, ffn, "geglu_q8_g32_bf16");

        const auto deq = dequantize_q8_g32_host(codes, scales, rows, ffn);
        const auto cos_r = warp::cosine_similarity(ref_f64, deq);
        const auto rel_r = warp::rel_l2_err(ref_f64, deq);
        ASSERT_TRUE(cos_r.ok());
        ASSERT_TRUE(rel_r.ok());
        EXPECT_GT(*cos_r.value, 0.9999) << "rows=" << rows << " ffn=" << ffn;
        EXPECT_LT(*rel_r.value, 0.01) << "rows=" << rows << " ffn=" << ffn;

        // Also test unaligned fallback path (offset by +2 bytes on input and +1 byte on codes)
        // and verify act_q8_g32_bf16 q_sums oracle (all-zero group, heavy outliers, non-128 width)
        if (rows == 7 && ffn == 96) {
            std::vector<__nv_bfloat16> padded_in(h_in.size() + 1U, f32_to_bf16(0.0F));
            std::copy(h_in.begin(), h_in.end(), padded_in.begin() + 1);
            const DevBuf<__nv_bfloat16> d_pin(padded_in);
            const DevBuf<int8_t> d_pcodes(static_cast<size_t>(rows * ffn) + 1U);
            const DevBuf<float> d_pscales(static_cast<size_t>(rows * (ffn / 32LL)));
            d_pcodes.fill_sentinel();
            d_pscales.fill_sentinel();
            ASSERT_EQ(geglu_q8_g32_bf16(d_pin.ptr + 1, d_pcodes.ptr + 1, d_pscales.ptr, rows, ffn,
                                        nullptr),
                      WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
            const auto pcodes = d_pcodes.download();
            const auto pscales = d_pscales.download();
            EXPECT_EQ(std::memcmp(codes.data(), pcodes.data() + 1, codes.size()), 0);
            EXPECT_EQ(std::memcmp(scales.data(), pscales.data(), scales.size() * sizeof(float)), 0);

            std::vector<__nv_bfloat16> bf16_act(ref_f64.size());
            std::vector<double> bf16_ref_f64(ref_f64.size());
            for (size_t i = 0U; i < ref_f64.size(); ++i) {
                bf16_act[i] = f32_to_bf16(static_cast<float>(ref_f64[i]));
                bf16_ref_f64[i] = static_cast<double>(bf16_to_f32(bf16_act[i]));
            }
            const DevBuf<__nv_bfloat16> d_act(bf16_act);
            const DevBuf<int8_t> d_ac(static_cast<size_t>(rows * ffn));
            const DevBuf<float> d_as(static_cast<size_t>(rows * (ffn / 32LL)));
            const DevBuf<int32_t> d_aq(static_cast<size_t>(rows * (ffn / 32LL)));
            d_ac.fill_sentinel();
            d_as.fill_sentinel();
            d_aq.fill_sentinel();
            ASSERT_EQ(act_q8_g32_bf16(d_act.ptr, d_ac.ptr, d_as.ptr, d_aq.ptr, rows, ffn, nullptr),
                      WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
            const auto ac = d_ac.download();
            const auto as = d_as.download();
            const auto aq = d_aq.download();
            verify_q8_g32_tight_oracle(bf16_ref_f64, ac, as, &aq, rows, ffn,
                                       "act_q8_g32_bf16_geglu_qsums");
        }
    }
}

// =========================================================================
// 6. Gate D(c): Fused rmsnorm_q8_g32_f32 Parity (Direct * w, Cached & Stream)
// =========================================================================
TEST(W4A8TmaGemmGpu, RmsnormQ8G32ParityCachedAndStreamDirectWeight) {
    // Test cached (<= 4096: 32, 96, 160, 3840, 4096) and stream (> 4096: 5120), scaled & unscaled!
    for (const auto& [rows, hidden, with_weight] : std::vector<std::tuple<int64_t, int64_t, bool>>{
             {3, 32, true},
             {5, 96, false},
             {5, 160, true},
             {16, 3840, true},
             {8, 4096, true},
             {4, 5120, true},
             {4, 5120, false},
         }) {
        uint32_t rng = 0x2468ACE0U + static_cast<uint32_t>(hidden);
        std::vector<float> h_x(static_cast<size_t>(rows * hidden));
        std::vector<__nv_bfloat16> h_w(static_cast<size_t>(hidden));
        for (float& v : h_x) {
            v = rand_sym(rng, 5.0F);
        }
        // Force row 0 to all-zero (exact scale=0, q=0) and row 1 group 1 to sign-mixed heavy
        // outliers (when hidden >= 64).
        for (int64_t c = 0; c < hidden; ++c) {
            h_x[static_cast<size_t>(c)] = 0.0F;
        }
        if (rows > 1 && hidden >= 64) {
            for (int64_t c = 32; c < 64; ++c) {
                const bool is_outlier = (c == 35 || c == 58);
                h_x[static_cast<size_t>(hidden + c)] =
                    is_outlier ? ((c == 35) ? 250.0F : -220.0F) : (((c & 1) == 0) ? 0.05F : -0.05F);
            }
        }
        // Choose weights far from 1.0 (e.g. around 0.25..2.5) so a (1 + w) bug would fail loudly!
        for (size_t i = 0U; i < h_w.size(); ++i) {
            h_w[i] = f32_to_bf16(0.25F + (2.25F * (static_cast<float>(i % 17U) / 16.0F)));
        }

        const float eps = 1e-6F;
        std::vector<double> ref_f64(static_cast<size_t>(rows * hidden));
        for (int64_t r = 0; r < rows; ++r) {
            double ss = 0.0;
            for (int64_t c = 0; c < hidden; ++c) {
                const double xv = static_cast<double>(h_x[static_cast<size_t>((r * hidden) + c)]);
                ss += xv * xv;
            }
            const double inv_rms = 1.0 / std::sqrt((ss / static_cast<double>(hidden)) + eps);
            for (int64_t c = 0; c < hidden; ++c) {
                double y =
                    static_cast<double>(h_x[static_cast<size_t>((r * hidden) + c)]) * inv_rms;
                if (with_weight) {
                    y *= static_cast<double>(bf16_to_f32(h_w[static_cast<size_t>(c)]));
                }
                ref_f64[static_cast<size_t>((r * hidden) + c)] = y;
            }
        }

        const DevBuf<float> d_x(h_x);
        const DevBuf<__nv_bfloat16> d_w(h_w);
        const DevBuf<int8_t> d_codes(static_cast<size_t>(rows * hidden));
        const DevBuf<float> d_scales(static_cast<size_t>(rows * (hidden / 32LL)));
        d_codes.fill_sentinel();
        d_scales.fill_sentinel();

        ASSERT_EQ(rmsnorm_q8_g32_f32(d_x.ptr, with_weight ? d_w.ptr : nullptr, WarpElemDType::BF16,
                                     d_codes.ptr, d_scales.ptr, rows, hidden, eps, nullptr),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);

        const auto codes = d_codes.download();
        const auto scales = d_scales.download();
        verify_q8_g32_tight_oracle(ref_f64, codes, scales, nullptr, rows, hidden,
                                   "rmsnorm_q8_g32_f32");

        const auto deq = dequantize_q8_g32_host(codes, scales, rows, hidden);
        const auto cos_r = warp::cosine_similarity(ref_f64, deq);
        const auto rel_r = warp::rel_l2_err(ref_f64, deq);
        ASSERT_TRUE(cos_r.ok());
        ASSERT_TRUE(rel_r.ok());
        EXPECT_GT(*cos_r.value, 0.9999) << "hidden=" << hidden << " with_weight=" << with_weight;
        EXPECT_LT(*rel_r.value, 0.01) << "hidden=" << hidden << " with_weight=" << with_weight;

        // Verify act_q8_g32_bf16 q_sums oracle on RMSNorm BF16 output (zero row + outliers)
        if (hidden == 96 && !with_weight) {
            std::vector<__nv_bfloat16> bf16_act(ref_f64.size());
            std::vector<double> bf16_ref_f64(ref_f64.size());
            for (size_t i = 0U; i < ref_f64.size(); ++i) {
                bf16_act[i] = f32_to_bf16(static_cast<float>(ref_f64[i]));
                bf16_ref_f64[i] = static_cast<double>(bf16_to_f32(bf16_act[i]));
            }
            const DevBuf<__nv_bfloat16> d_act(bf16_act);
            const DevBuf<int8_t> d_ac(static_cast<size_t>(rows * hidden));
            const DevBuf<float> d_as(static_cast<size_t>(rows * (hidden / 32LL)));
            const DevBuf<int32_t> d_aq(static_cast<size_t>(rows * (hidden / 32LL)));
            d_ac.fill_sentinel();
            d_as.fill_sentinel();
            d_aq.fill_sentinel();
            ASSERT_EQ(
                act_q8_g32_bf16(d_act.ptr, d_ac.ptr, d_as.ptr, d_aq.ptr, rows, hidden, nullptr),
                WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
            const auto ac = d_ac.download();
            const auto as = d_as.download();
            const auto aq = d_aq.download();
            verify_q8_g32_tight_oracle(bf16_ref_f64, ac, as, &aq, rows, hidden,
                                       "act_q8_g32_bf16_rmsnorm_qsums");
        }

        // Also verify unaligned scalar path matches vectorized path bit-for-bit
        if (hidden == 3840 && with_weight) {
            std::vector<float> px(h_x.size() + 1U, 0.0F);
            std::copy(h_x.begin(), h_x.end(), px.begin() + 1);
            const DevBuf<float> d_px(px);
            const DevBuf<int8_t> d_pc(static_cast<size_t>(rows * hidden) + 1U);
            const DevBuf<float> d_ps(static_cast<size_t>(rows * (hidden / 32LL)));
            d_pc.fill_sentinel();
            d_ps.fill_sentinel();
            ASSERT_EQ(rmsnorm_q8_g32_f32(d_px.ptr + 1, d_w.ptr, WarpElemDType::BF16, d_pc.ptr + 1,
                                         d_ps.ptr, rows, hidden, eps, nullptr),
                      WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
            const auto pc = d_pc.download();
            const auto ps = d_ps.download();
            EXPECT_EQ(std::memcmp(codes.data(), pc.data() + 1, codes.size()), 0);
            EXPECT_EQ(std::memcmp(scales.data(), ps.data(), scales.size() * sizeof(float)), 0);
        }
    }
}

// =========================================================================
// 7. PDL Chained Pipeline Parity (PDL Enabled == PDL Disabled Bit-Exact!)
// =========================================================================
TEST(W4A8TmaGemmGpu, PdlChainedPipelineBitExact) {
    const int64_t m = 64LL;
    const int64_t hidden = 256LL;
    const int64_t ffn = 128LL;
    uint32_t rng = 0x778899AAU;

    std::vector<float> h_res(static_cast<size_t>(m * hidden));
    std::vector<__nv_bfloat16> h_nw(static_cast<size_t>(hidden));
    for (float& v : h_res) {
        v = rand_sym(rng, 2.0F);
    }
    for (__nv_bfloat16& w : h_nw) {
        w = f32_to_bf16(0.5F + std::fabs(rand_sym(rng, 1.0F)));
    }
    const auto w_gu = make_synthetic_case(static_cast<int>(m), static_cast<int>(2 * ffn),
                                          static_cast<int>(hidden), 0x1111U);
    const auto w_dn = make_synthetic_case(static_cast<int>(m), static_cast<int>(hidden),
                                          static_cast<int>(ffn), 0x2222U);

    const DevBuf<float> d_res(h_res);
    const DevBuf<__nv_bfloat16> d_nw(h_nw);
    const DevBuf<int8_t> d_a1(static_cast<size_t>(m * hidden));
    const DevBuf<float> d_da1(static_cast<size_t>(m * (hidden / 32LL)));
    const DevBuf<uint8_t> d_wgu(w_gu.w_codes);
    const DevBuf<uint16_t> d_dwgu(w_gu.w_scales);
    const DevBuf<__nv_bfloat16> d_gu_out(static_cast<size_t>(m * 2LL * ffn));
    const DevBuf<int8_t> d_a2(static_cast<size_t>(m * ffn));
    const DevBuf<float> d_da2(static_cast<size_t>(m * (ffn / 32LL)));
    const DevBuf<uint8_t> d_wdn(w_dn.w_codes);
    const DevBuf<uint16_t> d_dwdn(w_dn.w_scales);
    const DevBuf<__nv_bfloat16> d_out_pdl(static_cast<size_t>(m * hidden));
    const DevBuf<__nv_bfloat16> d_out_ref(static_cast<size_t>(m * hidden));

    StreamGuard stream;
    auto run_chain = [&](bool enable_pdl, const DevBuf<__nv_bfloat16>& dst) {
        d_a1.fill_sentinel(stream.handle);
        d_da1.fill_sentinel(stream.handle);
        d_gu_out.fill_sentinel(stream.handle);
        d_a2.fill_sentinel(stream.handle);
        d_da2.fill_sentinel(stream.handle);
        dst.fill_sentinel(stream.handle);

        std::optional<warp::PdlScope> pdl_scope;
        if (enable_pdl) {
            pdl_scope.emplace();
        }
        ASSERT_EQ(rmsnorm_q8_g32_f32(d_res.ptr, d_nw.ptr, WarpElemDType::BF16, d_a1.ptr, d_da1.ptr,
                                     m, hidden, 1e-6F, stream.handle),
                  WARP_OK);
        ASSERT_EQ(w4a8_tma_gemm_bf16(d_a1.ptr, d_da1.ptr, d_wgu.ptr, d_dwgu.ptr, d_gu_out.ptr, m,
                                     2LL * ffn, hidden, stream.handle),
                  WARP_OK);
        ASSERT_EQ(geglu_q8_g32_bf16(d_gu_out.ptr, d_a2.ptr, d_da2.ptr, m, ffn, stream.handle),
                  WARP_OK);
        ASSERT_EQ(w4a8_tma_gemm_bf16(d_a2.ptr, d_da2.ptr, d_wdn.ptr, d_dwdn.ptr, dst.ptr, m, hidden,
                                     ffn, stream.handle),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
    };

    run_chain(false, d_out_ref);
    run_chain(true, d_out_pdl);

    const auto ref = d_out_ref.download();
    const auto pdl = d_out_pdl.download();
    EXPECT_EQ(std::memcmp(ref.data(), pdl.data(), ref.size() * sizeof(__nv_bfloat16)), 0);
}

// =========================================================================
// 8. Negative Guard Tests (Invalid Args / Misaligned TMA -> Sentinel Untouched)
// =========================================================================
TEST(W4A8TmaGemmGpu, NegativeGuardsLeaveSentinelUntouched) {
    const int64_t m = 64LL;
    const int64_t n = 128LL;
    const int64_t k = 128LL;
    const DevBuf<int8_t> d_a(static_cast<size_t>(m * k) + 128U);
    const DevBuf<float> d_da(static_cast<size_t>(m * (k / 32LL)) + 64U);
    const DevBuf<uint8_t> d_w(static_cast<size_t>(n * (k / 2LL)) + 128U);
    const DevBuf<uint16_t> d_dw(static_cast<size_t>((n / 64LL) * (k / 32LL) * 64LL) + 128U);
    const DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(m * n) + 8U);
    d_out.fill_sentinel();

    // Invalid dims
    EXPECT_EQ(w4a8_tma_gemm_bf16(d_a.ptr, d_da.ptr, d_w.ptr, d_dw.ptr, d_out.ptr, 0, n, k, nullptr),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(
        w4a8_tma_gemm_bf16(d_a.ptr, d_da.ptr, d_w.ptr, d_dw.ptr, d_out.ptr, -1, n, k, nullptr),
        WARP_ERR_INVALID_ARG);
    EXPECT_EQ(
        w4a8_tma_gemm_bf16(d_a.ptr, d_da.ptr, d_w.ptr, d_dw.ptr, d_out.ptr, m, 96, k, nullptr),
        WARP_ERR_INVALID_ARG);
    EXPECT_EQ(
        w4a8_tma_gemm_bf16(d_a.ptr, d_da.ptr, d_w.ptr, d_dw.ptr, d_out.ptr, m, n, 48, nullptr),
        WARP_ERR_INVALID_ARG);
    // int32 overflow guards (P1-7: dim, total_tiles, and (n/64)*(k/32) > INT32_MAX)
    EXPECT_EQ(w4a8_tma_gemm_bf16(d_a.ptr, d_da.ptr, d_w.ptr, d_dw.ptr, d_out.ptr, (1LL << 31), n, k,
                                 nullptr),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(w4a8_tma_gemm_bf16(d_a.ptr, d_da.ptr, d_w.ptr, d_dw.ptr, d_out.ptr, (1LL << 26),
                                 (1LL << 20), k, nullptr),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(w4a8_tma_gemm_bf16(d_a.ptr, d_da.ptr, d_w.ptr, d_dw.ptr, d_out.ptr, m, (1LL << 26),
                                 (1LL << 16), nullptr),
              WARP_ERR_INVALID_ARG);
    // Null pointers
    EXPECT_EQ(w4a8_tma_gemm_bf16(nullptr, d_da.ptr, d_w.ptr, d_dw.ptr, d_out.ptr, m, n, k, nullptr),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(w4a8_tma_gemm_bf16(d_a.ptr, nullptr, d_w.ptr, d_dw.ptr, d_out.ptr, m, n, k, nullptr),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(w4a8_tma_gemm_bf16(d_a.ptr, d_da.ptr, nullptr, d_dw.ptr, d_out.ptr, m, n, k, nullptr),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(w4a8_tma_gemm_bf16(d_a.ptr, d_da.ptr, d_w.ptr, nullptr, d_out.ptr, m, n, k, nullptr),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(w4a8_tma_gemm_bf16(d_a.ptr, d_da.ptr, d_w.ptr, d_dw.ptr, nullptr, m, n, k, nullptr),
              WARP_ERR_INVALID_ARG);
    // < 128 B misaligned TMA pointers (Phase 05 §4.5) and < 4 B misaligned BF16 output
    EXPECT_EQ(
        w4a8_tma_gemm_bf16(d_a.ptr + 64, d_da.ptr, d_w.ptr, d_dw.ptr, d_out.ptr, m, n, k, nullptr),
        WARP_ERR_INVALID_ARG);
    EXPECT_EQ(
        w4a8_tma_gemm_bf16(d_a.ptr, d_da.ptr + 16, d_w.ptr, d_dw.ptr, d_out.ptr, m, n, k, nullptr),
        WARP_ERR_INVALID_ARG);
    EXPECT_EQ(
        w4a8_tma_gemm_bf16(d_a.ptr, d_da.ptr, d_w.ptr + 64, d_dw.ptr, d_out.ptr, m, n, k, nullptr),
        WARP_ERR_INVALID_ARG);
    EXPECT_EQ(
        w4a8_tma_gemm_bf16(d_a.ptr, d_da.ptr, d_w.ptr, d_dw.ptr + 32, d_out.ptr, m, n, k, nullptr),
        WARP_ERR_INVALID_ARG);
    EXPECT_EQ(
        w4a8_tma_gemm_bf16(d_a.ptr, d_da.ptr, d_w.ptr, d_dw.ptr, d_out.ptr + 1, m, n, k, nullptr),
        WARP_ERR_INVALID_ARG);
    expect_all_sentinel(d_out);

    // Gate D(b) geglu_q8_g32_bf16 negative guards
    const DevBuf<int8_t> d_c(64U * 64U);
    const DevBuf<float> d_s(64U * 2U);
    d_c.fill_sentinel();
    d_s.fill_sentinel();
    EXPECT_EQ(geglu_q8_g32_bf16(nullptr, d_c.ptr, d_s.ptr, 4, 64, nullptr), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(geglu_q8_g32_bf16(d_out.ptr, nullptr, d_s.ptr, 4, 64, nullptr), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(geglu_q8_g32_bf16(d_out.ptr, d_c.ptr, nullptr, 4, 64, nullptr), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(geglu_q8_g32_bf16(d_out.ptr, d_c.ptr, d_s.ptr, 0, 64, nullptr), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(geglu_q8_g32_bf16(d_out.ptr, d_c.ptr, d_s.ptr, 4, 48, nullptr), WARP_ERR_INVALID_ARG);
    expect_all_sentinel(d_c);
    expect_all_sentinel(d_s);

    // Gate D(c) rmsnorm_q8_g32_f32 negative guards (including non-BF16 norm weight rejection!)
    EXPECT_EQ(rmsnorm_q8_g32_f32(nullptr, d_out.ptr, WarpElemDType::BF16, d_c.ptr, d_s.ptr, 4, 64,
                                 1e-6F, nullptr),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_q8_g32_f32(d_da.ptr, d_out.ptr, WarpElemDType::F32, d_c.ptr, d_s.ptr, 4, 64,
                                 1e-6F, nullptr),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_q8_g32_f32(d_da.ptr, d_out.ptr, WarpElemDType::F16, d_c.ptr, d_s.ptr, 4, 64,
                                 1e-6F, nullptr),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_q8_g32_f32(d_da.ptr, d_out.ptr, WarpElemDType::BF16, d_c.ptr, d_s.ptr, 4, 48,
                                 1e-6F, nullptr),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_q8_g32_f32(d_da.ptr, d_out.ptr, WarpElemDType::BF16, d_c.ptr, d_s.ptr, 4, 64,
                                 -1.0F, nullptr),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_q8_g32_f32(d_da.ptr, d_out.ptr, WarpElemDType::BF16, d_c.ptr, d_s.ptr, 4, 64,
                                 std::numeric_limits<float>::quiet_NaN(), nullptr),
              WARP_ERR_INVALID_ARG);
    expect_all_sentinel(d_c);
    expect_all_sentinel(d_s);
}

} // namespace
} // namespace warp::kernels
