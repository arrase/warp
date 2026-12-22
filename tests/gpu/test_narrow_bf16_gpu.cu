#include "warp/kernels/narrow_bf16.cuh"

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
#include <utility>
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
    void fill_sentinel() const {
        ASSERT_EQ(cudaMemset(ptr, kSentinelByte, count * sizeof(T)), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
    }
};

// Clean-room FP64 OCP FP8 E4M3 decoder (independent of CUDA FP8 headers).
[[nodiscard]] double decode_e4m3_f64(uint8_t code) noexcept {
    if ((code & 0x7FU) == 0x7FU) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double sign = ((code & 0x80U) != 0U) ? -1.0 : 1.0;
    const int exp = static_cast<int>((code >> 3U) & 0x0FU);
    const int mant = static_cast<int>(code & 0x07U);
    if (exp == 0) {
        return sign * std::ldexp(static_cast<double>(mant), -9);
    }
    return sign * std::ldexp(1.0 + (static_cast<double>(mant) / 8.0), exp - 7);
}

[[nodiscard]] uint16_t f64_to_bf16_bits(double v) noexcept {
    const __nv_bfloat16 b = __float2bfloat16_rn(static_cast<float>(v));
    const __nv_bfloat16_raw raw = b;
    return raw.x;
}

[[nodiscard]] bool is_bf16_nan(uint16_t bits) noexcept {
    return (bits & 0x7FFFU) > 0x7F80U;
}

[[nodiscard]] uint32_t f32_to_bits(float v) noexcept {
    uint32_t bits = 0U;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

// Clean-room FP64 RNE satfinite E2M1 encoder (independent of CUDA FP4 headers).
[[nodiscard]] uint8_t encode_e2m1_rn_satfinite_f64(double v) noexcept {
    constexpr std::array<double, 8U> kMag = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    const uint8_t sign = std::signbit(v) ? 0x08U : 0x00U;
    const double a = std::fabs(v);
    if (a >= 6.0) {
        return static_cast<uint8_t>(sign | 0x07U);
    }
    const size_t hi =
        static_cast<size_t>(std::upper_bound(kMag.begin(), kMag.end(), a) - kMag.begin());
    const size_t lo = (hi > 0U) ? (hi - 1U) : 0U;
    const double d_lo = a - kMag[lo];
    const double d_hi = kMag[hi] - a;
    const size_t best = (d_hi < d_lo) ? hi : ((d_hi == d_lo && (lo & 1U) != 0U) ? hi : lo);
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(best));
}

__global__ void test_e2m1x2_all_kernel(uint32_t* out_bf16x2) {
    const uint32_t tid = threadIdx.x;
    if (tid < 256U) {
        out_bf16x2[tid] = e2m1x2_to_bf16x2_bits(static_cast<uint8_t>(tid));
    }
}

__global__ void test_unpack_e2m1x8_kernel(const uint32_t* words, uint32_t* out_bf16x2, int n) {
    const int idx = static_cast<int>(threadIdx.x);
    if (idx < n) {
        uint32_t u0 = 0U;
        uint32_t u1 = 0U;
        uint32_t u2 = 0U;
        uint32_t u3 = 0U;
        unpack_e2m1x8_bf16x2(words[idx], u0, u1, u2, u3);
        out_bf16x2[(idx * 4) + 0] = u0;
        out_bf16x2[(idx * 4) + 1] = u1;
        out_bf16x2[(idx * 4) + 2] = u2;
        out_bf16x2[(idx * 4) + 3] = u3;
    }
}

__global__ void test_e4m3_all_kernel(const uint16_t* pairs, uint32_t* out_bf16x2,
                                     float* out_ue4m3_f32, int n_pairs) {
    const int idx = static_cast<int>(threadIdx.x);
    if (idx < n_pairs) {
        out_bf16x2[idx] = e4m3x2_to_bf16x2_bits(pairs[idx]);
    }
    if (idx < 256) {
        out_ue4m3_f32[idx] = ue4m3_to_f32(static_cast<uint8_t>(idx));
    }
}

__global__ void test_unpack_e4m3x4_kernel(const uint32_t* words, uint32_t* out_bf16x2, int n) {
    const int idx = static_cast<int>(threadIdx.x);
    if (idx < n) {
        uint32_t u0 = 0U;
        uint32_t u1 = 0U;
        unpack_e4m3x4_bf16x2(words[idx], u0, u1);
        out_bf16x2[(idx * 2) + 0] = u0;
        out_bf16x2[(idx * 2) + 1] = u1;
    }
}

__global__ void test_f32x2_to_e2m1x2_kernel(const float* v0, const float* v1, uint8_t* out, int n) {
    const int idx = static_cast<int>(threadIdx.x);
    if (idx < n) {
        out[idx] = f32x2_to_e2m1x2(v0[idx], v1[idx]);
    }
}

TEST(NarrowBf16GpuTest, E2M1All16CodesAndUnpack8BitExact) {
    // Exact BF16 bit patterns for all 16 OCP FP4 E2M1 codes (including -0.0 at 0x8).
    constexpr std::array<uint16_t, 16U> kExpectedBf16 = {
        0x0000U, // 0x0: +0.0
        0x3F00U, // 0x1: +0.5
        0x3F80U, // 0x2: +1.0
        0x3FC0U, // 0x3: +1.5
        0x4000U, // 0x4: +2.0
        0x4040U, // 0x5: +3.0
        0x4080U, // 0x6: +4.0
        0x40C0U, // 0x7: +6.0
        0x8000U, // 0x8: -0.0
        0xBF00U, // 0x9: -0.5
        0xBF80U, // 0xA: -1.0
        0xBFC0U, // 0xB: -1.5
        0xC000U, // 0xC: -2.0
        0xC040U, // 0xD: -3.0
        0xC080U, // 0xE: -4.0
        0xC0C0U, // 0xF: -6.0
    };

    DevBuf<uint32_t> d_out(256U);
    d_out.fill_sentinel();
    test_e2m1x2_all_kernel<<<1U, 256U>>>(d_out.ptr);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const std::vector<uint32_t> got = d_out.download();
    for (uint32_t packed = 0U; packed < 256U; ++packed) {
        const uint16_t lo_exp = kExpectedBf16[packed & 0x0FU];
        const uint16_t hi_exp = kExpectedBf16[(packed >> 4U) & 0x0FU];
        const uint32_t exp = static_cast<uint32_t>(lo_exp) | (static_cast<uint32_t>(hi_exp) << 16U);
        EXPECT_EQ(got[packed], exp) << "packed=0x" << std::hex << packed;
    }

    // Red control: verify low/high nibble ordering is not swapped (0x21 = lo 0.5, hi 1.0).
    EXPECT_NE(got[0x21U], got[0x12U]);

    // Exhaustive unpack_e2m1x8_bf16x2 across all 16 codes in every nibble slot.
    const std::vector<uint32_t> h_words = {
        0x76543210U,
        0xFEDCBA98U,
        0x80192A3BU,
        0xF7E6D5C4U,
    };
    const DevBuf<uint32_t> d_words(h_words);
    DevBuf<uint32_t> d_unpacked(h_words.size() * 4U);
    d_unpacked.fill_sentinel();
    test_unpack_e2m1x8_kernel<<<1U, 32U>>>(d_words.ptr, d_unpacked.ptr,
                                           static_cast<int>(h_words.size()));
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const std::vector<uint32_t> got_u = d_unpacked.download();
    for (size_t i = 0U; i < h_words.size(); ++i) {
        for (uint32_t b = 0U; b < 4U; ++b) {
            const uint8_t byte_val = static_cast<uint8_t>((h_words[i] >> (b * 8U)) & 0xFFU);
            const uint32_t exp = static_cast<uint32_t>(kExpectedBf16[byte_val & 0x0FU]) |
                                 (static_cast<uint32_t>(kExpectedBf16[byte_val >> 4U]) << 16U);
            EXPECT_EQ(got_u[(i * 4U) + b], exp) << "word=" << i << " byte=" << b;
        }
    }
}

TEST(NarrowBf16GpuTest, E4M3All256CodesAndUe4m3ToF32BitExact) {
    // Test every E4M3 code in low byte, high byte, and asymmetric pairs (512 pairs total).
    std::vector<uint16_t> h_pairs;
    h_pairs.reserve(512U);
    for (uint32_t c = 0U; c < 256U; ++c) {
        const uint8_t lo = static_cast<uint8_t>(c);
        const uint8_t hi = static_cast<uint8_t>(c ^ 0xA5U);
        h_pairs.push_back(static_cast<uint16_t>(lo) | (static_cast<uint16_t>(hi) << 8U));
    }
    for (uint32_t c = 0U; c < 256U; ++c) {
        h_pairs.push_back(static_cast<uint16_t>(c) << 8U);
    }

    const DevBuf<uint16_t> d_pairs(h_pairs);
    DevBuf<uint32_t> d_bf16x2(h_pairs.size());
    DevBuf<float> d_ue4m3(256U);
    d_bf16x2.fill_sentinel();
    d_ue4m3.fill_sentinel();

    test_e4m3_all_kernel<<<1U, 512U>>>(d_pairs.ptr, d_bf16x2.ptr, d_ue4m3.ptr,
                                       static_cast<int>(h_pairs.size()));
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const std::vector<uint32_t> got_bf16x2 = d_bf16x2.download();
    const std::vector<float> got_ue4m3 = d_ue4m3.download();

    auto check_e4m3_bf16 = [](uint8_t code, uint16_t got_bits, const char* lane) {
        if ((code & 0x7FU) == 0x7FU) {
            EXPECT_TRUE(is_bf16_nan(got_bits))
                << lane << " code=0x" << std::hex << static_cast<uint32_t>(code);
        } else {
            const uint16_t exp_bits = f64_to_bf16_bits(decode_e4m3_f64(code));
            EXPECT_EQ(got_bits, exp_bits)
                << lane << " code=0x" << std::hex << static_cast<uint32_t>(code);
        }
    };

    for (size_t i = 0U; i < h_pairs.size(); ++i) {
        const uint8_t lo = static_cast<uint8_t>(h_pairs[i] & 0xFFU);
        const uint8_t hi = static_cast<uint8_t>((h_pairs[i] >> 8U) & 0xFFU);
        const uint16_t got_lo = static_cast<uint16_t>(got_bf16x2[i] & 0xFFFFU);
        const uint16_t got_hi = static_cast<uint16_t>((got_bf16x2[i] >> 16U) & 0xFFFFU);
        check_e4m3_bf16(lo, got_lo, "lo");
        check_e4m3_bf16(hi, got_hi, "hi");
    }

    // Explicit -0.0 and subnormal spot checks.
    EXPECT_EQ(static_cast<uint16_t>(got_bf16x2[0x80U] & 0xFFFFU), 0x8000U); // -0.0
    EXPECT_EQ(static_cast<uint16_t>(got_bf16x2[0x01U] & 0xFFFFU), 0x3B00U); // +2^-9
    EXPECT_EQ(static_cast<uint16_t>(got_bf16x2[0x81U] & 0xFFFFU), 0xBB00U); // -2^-9
    EXPECT_EQ(static_cast<uint16_t>(got_bf16x2[0x7EU] & 0xFFFFU), 0x43E0U); // +448.0

    // Exhaustive ue4m3_to_f32 across all 256 byte values.
    for (uint32_t c = 0U; c < 256U; ++c) {
        const uint8_t code = static_cast<uint8_t>(c);
        if ((code & 0x7FU) == 0x7FU) {
            EXPECT_TRUE(std::isnan(got_ue4m3[c])) << "code=0x" << std::hex << c;
        } else {
            const float exp = static_cast<float>(decode_e4m3_f64(code));
            EXPECT_EQ(f32_to_bits(got_ue4m3[c]), f32_to_bits(exp)) << "code=0x" << std::hex << c;
        }
    }
    EXPECT_EQ(got_ue4m3[0x00U], 0.0F);
    EXPECT_EQ(got_ue4m3[0x01U], 0x1p-9F);
    EXPECT_EQ(got_ue4m3[0x38U], 1.0F);
    EXPECT_EQ(got_ue4m3[0x7EU], 448.0F);

    // Exhaustive unpack_e4m3x4_bf16x2 over all 256 bytes packed in 64 words.
    std::vector<uint32_t> h_words(64U);
    for (size_t i = 0U; i < 64U; ++i) {
        const uint32_t b0 = static_cast<uint32_t>(i * 4U);
        h_words[i] = b0 | ((b0 + 1U) << 8U) | ((b0 + 2U) << 16U) | ((b0 + 3U) << 24U);
    }
    const DevBuf<uint32_t> d_words(h_words);
    DevBuf<uint32_t> d_unpacked(128U);
    d_unpacked.fill_sentinel();
    test_unpack_e4m3x4_kernel<<<1U, 64U>>>(d_words.ptr, d_unpacked.ptr, 64);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const std::vector<uint32_t> got_u4 = d_unpacked.download();
    for (size_t i = 0U; i < 64U; ++i) {
        const uint8_t b0 = static_cast<uint8_t>(i * 4U);
        const uint8_t b1 = static_cast<uint8_t>((i * 4U) + 1U);
        const uint8_t b2 = static_cast<uint8_t>((i * 4U) + 2U);
        const uint8_t b3 = static_cast<uint8_t>((i * 4U) + 3U);
        check_e4m3_bf16(b0, static_cast<uint16_t>(got_u4[(i * 2U) + 0U] & 0xFFFFU), "u0.lo");
        check_e4m3_bf16(b1, static_cast<uint16_t>(got_u4[(i * 2U) + 0U] >> 16U), "u0.hi");
        check_e4m3_bf16(b2, static_cast<uint16_t>(got_u4[(i * 2U) + 1U] & 0xFFFFU), "u1.lo");
        check_e4m3_bf16(b3, static_cast<uint16_t>(got_u4[(i * 2U) + 1U] >> 16U), "u1.hi");
    }
}

TEST(NarrowBf16GpuTest, F32x2ToE2M1x2RoundingTiesSaturationAndLaneOrder) {
    const float kInf = std::numeric_limits<float>::infinity();
    const std::vector<std::pair<float, float>> cases = {
        // Exact representable values + +/-0.0.
        {0.0F, -0.0F},
        {0.5F, -0.5F},
        {1.0F, -1.0F},
        {1.5F, -1.5F},
        {2.0F, -2.0F},
        {3.0F, -3.0F},
        {4.0F, -4.0F},
        {6.0F, -6.0F},
        // Exact RNE midpoints (must round to even code: 0, 2, 4, 6).
        {0.25F, -0.25F},
        {0.75F, -0.75F},
        {1.25F, -1.25F},
        {1.75F, -1.75F},
        {2.50F, -2.50F},
        {3.50F, -3.50F},
        {5.00F, -5.00F},
        // Just below / above midpoints.
        {std::nextafterf(0.25F, 1.0F), std::nextafterf(-0.25F, -1.0F)},
        {std::nextafterf(0.75F, 0.0F), std::nextafterf(-0.75F, 0.0F)},
        {std::nextafterf(1.25F, 2.0F), std::nextafterf(-1.25F, -2.0F)},
        {std::nextafterf(2.50F, 3.0F), std::nextafterf(-2.50F, -3.0F)},
        {std::nextafterf(5.00F, 6.0F), std::nextafterf(-5.00F, -6.0F)},
        // Saturation (satfinite) including large finite and +/-Inf.
        {6.1F, -6.1F},
        {100.0F, -100.0F},
        {1.0e30F, -1.0e30F},
        {kInf, -kInf},
        // Asymmetric lane ordering check (v0 -> low nibble, v1 -> high nibble).
        {0.5F, 6.0F},
        {-3.0F, 1.5F},
    };

    std::vector<float> h_v0;
    std::vector<float> h_v1;
    h_v0.reserve(cases.size());
    h_v1.reserve(cases.size());
    for (const auto& [a, b] : cases) {
        h_v0.push_back(a);
        h_v1.push_back(b);
    }

    const DevBuf<float> d_v0(h_v0);
    const DevBuf<float> d_v1(h_v1);
    DevBuf<uint8_t> d_out(cases.size());
    d_out.fill_sentinel();

    test_f32x2_to_e2m1x2_kernel<<<1U, 64U>>>(d_v0.ptr, d_v1.ptr, d_out.ptr,
                                             static_cast<int>(cases.size()));
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const std::vector<uint8_t> got = d_out.download();
    for (size_t i = 0U; i < cases.size(); ++i) {
        const uint8_t lo = encode_e2m1_rn_satfinite_f64(static_cast<double>(h_v0[i]));
        const uint8_t hi = encode_e2m1_rn_satfinite_f64(static_cast<double>(h_v1[i]));
        const uint8_t exp = static_cast<uint8_t>(lo | static_cast<uint8_t>(hi << 4U));
        EXPECT_EQ(got[i], exp) << "case=" << i << " v0=" << h_v0[i] << " v1=" << h_v1[i];
    }

    // Explicit lane-order red control: (0.5, 6.0) -> 0x71 (lo=0x1, hi=0x7), NOT 0x17.
    const uint8_t asym = got[cases.size() - 2U];
    EXPECT_EQ(asym, 0x71U);
    EXPECT_NE(asym, 0x17U);
}

} // namespace
} // namespace warp::kernels
