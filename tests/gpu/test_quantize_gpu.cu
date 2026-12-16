#include "warp/cublaslt_executor.hpp"
#include "warp/kernels/quantize.hpp"
#include "warp/pdl_state.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace warp::kernels {
namespace {

constexpr int kSentinelByte = 0xA5;
constexpr size_t kWorkspaceBytes = 32ULL * 1024ULL * 1024ULL;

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

uint32_t xorshift32(uint32_t& s) noexcept {
    s ^= s << 13U;
    s ^= s >> 17U;
    s ^= s << 5U;
    return s;
}

__nv_bfloat16 bits_to_bf16(uint16_t bits) noexcept {
    __nv_bfloat16_raw raw{};
    raw.x = bits;
    return __nv_bfloat16(raw);
}

std::vector<__nv_bfloat16> make_rand_bf16(size_t n, uint32_t& rng, float scale) {
    std::vector<__nv_bfloat16> v(n);
    for (__nv_bfloat16& x : v) {
        const float u = (static_cast<float>(xorshift32(rng) & 0xFFFFFFU) / 8388608.0F) - 1.0F;
        x = __float2bfloat16_rn(u * scale);
    }
    return v;
}

struct Q8OracleResult {
    std::vector<int8_t> codes;
    std::vector<float> scales;
    std::vector<int32_t> q_sums;
};

// Clean-room CPU oracle for act_q8_g32 (even-k in [0..15], odd-k in [16..31]).
Q8OracleResult cpu_q8_g32_oracle(const std::vector<__nv_bfloat16>& x, int64_t rows, int64_t k_dim) {
    const int64_t total_groups = rows * (k_dim / kQuantGroupSize);
    Q8OracleResult out;
    out.codes.assign(static_cast<size_t>(rows * k_dim), 0);
    out.scales.assign(static_cast<size_t>(total_groups), 0.0F);
    out.q_sums.assign(static_cast<size_t>(total_groups), 0);

    for (int64_t g = 0LL; g < total_groups; ++g) {
        const size_t base = static_cast<size_t>(g) * 32U;
        float amax = 0.0F;
        for (size_t j = 0U; j < 32U; ++j) {
            amax = std::max(amax, std::fabs(__bfloat162float(x[base + j])));
        }
        const float d = amax / 127.0F;
        out.scales[static_cast<size_t>(g)] = d;
        if (d == 0.0F) {
            continue;
        }
        int32_t sum = 0;
        for (size_t j = 0U; j < 32U; ++j) {
            const float v = __bfloat162float(x[base + j]);
            const int32_t q = std::clamp(static_cast<int32_t>(std::lrintf(v / d)), -127, 127);
            const size_t dst = ((j & 1U) == 0U) ? (j >> 1U) : (16U + (j >> 1U));
            out.codes[base + dst] = static_cast<int8_t>(q);
            sum += q;
        }
        out.q_sums[static_cast<size_t>(g)] = sum;
    }
    return out;
}

// Clean-room FP64 OCP FP8 E4M3 decoder & RNE satfinite encoder (independent of CUDA FP8 headers).
double decode_e4m3_f64(uint8_t code) noexcept {
    const double sign = ((code & 0x80U) != 0U) ? -1.0 : 1.0;
    const int exp = static_cast<int>((code >> 3U) & 0x0FU);
    const int mant = static_cast<int>(code & 0x07U);
    if (exp == 0) {
        return sign * std::ldexp(static_cast<double>(mant), -9);
    }
    return sign * std::ldexp(1.0 + (static_cast<double>(mant) / 8.0), exp - 7);
}

uint8_t encode_e4m3_rn_satfinite_f64(double v) noexcept {
    static const std::array<double, 127U> kMag = []() {
        std::array<double, 127U> t{};
        for (uint8_t c = 0U; c < 127U; ++c) {
            t[c] = decode_e4m3_f64(c);
        }
        return t;
    }();
    const uint8_t sign = std::signbit(v) ? 0x80U : 0x00U;
    const double a = std::fabs(v);
    if (a >= 448.0) {
        return static_cast<uint8_t>(sign | 0x7EU);
    }
    const size_t hi =
        static_cast<size_t>(std::upper_bound(kMag.begin(), kMag.end(), a) - kMag.begin());
    const size_t lo = (hi > 0U) ? (hi - 1U) : 0U;
    const double d_lo = a - kMag[lo];
    const double d_hi = kMag[hi] - a;
    const size_t best = (d_hi < d_lo) ? hi : ((d_hi == d_lo && (lo & 1U) != 0U) ? hi : lo);
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(best));
}

uint8_t compute_ue8m0_oracle_f64(double amax) noexcept {
    if (amax == 0.0) {
        return kMxfp8ScaleUnit;
    }
    int e = static_cast<int>(std::floor(std::log2(amax / 448.0))) - 1;
    while (amax > std::ldexp(448.0, e)) {
        ++e;
    }
    return static_cast<uint8_t>(std::clamp(e + 127, 0, 254));
}

struct Mxfp8OracleResult {
    std::vector<uint8_t> codes;
    std::vector<uint8_t> scales_swizzled;
    std::vector<uint8_t> scales_raw;
};

Mxfp8OracleResult cpu_mxfp8_g32_oracle(const std::vector<__nv_bfloat16>& x, int64_t rows,
                                       int64_t k_dim) {
    const uint64_t u_rows = static_cast<uint64_t>(rows);
    const uint64_t u_k = static_cast<uint64_t>(k_dim);
    const uint64_t k_groups = u_k / 32ULL;

    Mxfp8OracleResult out;
    out.codes.assign(static_cast<size_t>(u_rows * u_k), 0U);
    out.scales_raw.assign(static_cast<size_t>(u_rows * k_groups), kMxfp8ScaleUnit);
    out.scales_swizzled.assign(cublaslt_mxfp8_scale_bytes(u_rows, u_k), kMxfp8ScaleUnit);

    for (uint64_t r = 0ULL; r < u_rows; ++r) {
        for (uint64_t kg = 0ULL; kg < k_groups; ++kg) {
            const size_t base = static_cast<size_t>((r * u_k) + (kg * 32ULL));
            double amax = 0.0;
            for (size_t j = 0U; j < 32U; ++j) {
                amax =
                    std::max(amax, std::fabs(static_cast<double>(__bfloat162float(x[base + j]))));
            }
            const uint8_t scale = compute_ue8m0_oracle_f64(amax);
            out.scales_raw[static_cast<size_t>((r * k_groups) + kg)] = scale;
            out.scales_swizzled[cublaslt_mxfp8_scale_index(r, kg, u_k)] = scale;
            if (amax == 0.0) {
                continue;
            }
            const int e_clamped = static_cast<int>(scale) - 127;
            for (size_t j = 0U; j < 32U; ++j) {
                const double v = static_cast<double>(__bfloat162float(x[base + j]));
                out.codes[base + j] = encode_e4m3_rn_satfinite_f64(std::ldexp(v, -e_clamped));
            }
        }
    }
    return out;
}

void dequant_mxfp8_row_f64(const Mxfp8OracleResult& q, int64_t row, int64_t k_dim,
                           double* dst) noexcept {
    const int64_t k_groups = k_dim / kQuantGroupSize;
    for (int64_t g = 0LL; g < k_groups; ++g) {
        const uint8_t s_code = q.scales_raw[static_cast<size_t>((row * k_groups) + g)];
        const double scale = std::ldexp(1.0, static_cast<int>(s_code) - 127);
        const size_t src_base = static_cast<size_t>((row * k_dim) + (g * 32LL));
        const size_t dst_base = static_cast<size_t>(g * 32LL);
        for (size_t j = 0U; j < 32U; ++j) {
            dst[dst_base + j] = decode_e4m3_f64(q.codes[src_base + j]) * scale;
        }
    }
}

TEST(QuantizeGpuTest, ActQ8G32ShapeMatrixAndQSumModes) {
    ASSERT_EQ(std::fegetround(), FE_TONEAREST);
    StreamGuard stream;
    uint32_t rng = 0x12345678U;
    constexpr std::array<int64_t, 4U> kRowsList = {1LL, 7LL, 64LL, 129LL};
    constexpr std::array<int64_t, 6U> kDimsList = {32LL, 64LL, 96LL, 160LL, 3840LL, 15360LL};

    for (const int64_t rows : kRowsList) {
        for (const int64_t k_dim : kDimsList) {
            auto h_x = make_rand_bf16(static_cast<size_t>(rows * k_dim), rng, 12.0F);
            const size_t zero_base = static_cast<size_t>(k_dim - kQuantGroupSize);
            std::fill_n(h_x.begin() + static_cast<ptrdiff_t>(zero_base), 32,
                        __float2bfloat16_rn(0.0F));
            const Q8OracleResult ref = cpu_q8_g32_oracle(h_x, rows, k_dim);
            const DevBuf<__nv_bfloat16> d_x(h_x);
            const DevBuf<int8_t> d_codes(ref.codes.size());
            const DevBuf<float> d_scales(ref.scales.size());
            const DevBuf<int32_t> d_sums(ref.q_sums.size());

            for (const bool with_sums : {true, false}) {
                d_codes.fill_sentinel(stream.handle);
                d_scales.fill_sentinel(stream.handle);
                d_sums.fill_sentinel(stream.handle);
                ASSERT_EQ(act_q8_g32_bf16(d_x.ptr, d_codes.ptr, d_scales.ptr,
                                          with_sums ? d_sums.ptr : nullptr, rows, k_dim,
                                          stream.handle),
                          WARP_OK);
                ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

                EXPECT_EQ(d_codes.download(), ref.codes) << "rows=" << rows << " k=" << k_dim;
                const auto got_scales = d_scales.download();
                EXPECT_EQ(std::memcmp(got_scales.data(), ref.scales.data(),
                                      ref.scales.size() * sizeof(float)),
                          0);
                if (with_sums) {
                    EXPECT_EQ(d_sums.download(), ref.q_sums);
                } else {
                    expect_all_sentinel(d_sums);
                }
            }
        }
    }

    // Unaligned scalar fallback (x + 1, codes_out + 1).
    const auto h_unaligned = make_rand_bf16(3U * 96U, rng, 5.0F);
    const Q8OracleResult ref = cpu_q8_g32_oracle(h_unaligned, 3LL, 96LL);
    std::vector<__nv_bfloat16> x_pad(h_unaligned.size() + 1U, __float2bfloat16_rn(99.0F));
    std::copy(h_unaligned.begin(), h_unaligned.end(), x_pad.begin() + 1);
    const DevBuf<__nv_bfloat16> d_x(x_pad);
    const DevBuf<int8_t> d_codes(ref.codes.size() + 1U);
    const DevBuf<float> d_scales(ref.scales.size());
    const DevBuf<int32_t> d_sums(ref.q_sums.size());
    d_codes.fill_sentinel();
    d_scales.fill_sentinel();
    d_sums.fill_sentinel();
    ASSERT_EQ(act_q8_g32_bf16(d_x.ptr + 1, d_codes.ptr + 1, d_scales.ptr, d_sums.ptr, 3LL, 96LL,
                              stream.handle),
              WARP_OK);
    ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
    const auto got_codes = d_codes.download();
    EXPECT_EQ(static_cast<uint8_t>(got_codes[0]), static_cast<uint8_t>(kSentinelByte));
    EXPECT_EQ(std::memcmp(got_codes.data() + 1, ref.codes.data(), ref.codes.size()), 0);
    EXPECT_EQ(d_sums.download(), ref.q_sums);
}

TEST(QuantizeGpuTest, ActQ8G32EdgeCasesRneTiesAndEvenOddLayout) {
    ASSERT_EQ(std::fegetround(), FE_TONEAREST);
    StreamGuard stream;
    constexpr int64_t kDim = 6LL * kQuantGroupSize;
    std::vector<__nv_bfloat16> h_x(static_cast<size_t>(kDim), __float2bfloat16_rn(0.0F));

    // Group 0: +0.0; Group 1: +/-0.0; Group 2: exact RNE ties (d=1.0);
    // Group 3: even-k > 0 vs odd-k < 0; Group 4: non-exact d = 1/127; Group 5: BF16 subnormals.
    constexpr std::array<float, 32U> kTieVals = {
        0.5F,   1.5F,   2.5F,   3.5F,    4.5F,    5.5F,   -0.5F,   -1.5F,   -2.5F, -3.5F, -4.5F,
        -5.5F,  125.5F, 126.5F, -125.5F, -126.5F, 127.0F, -127.0F, 0.0F,    -0.0F, 63.5F, 64.5F,
        -63.5F, -64.5F, 10.5F,  11.5F,   -10.5F,  -11.5F, 127.0F,  -127.0F, 1.0F,  -1.0F,
    };
    for (size_t j = 0U; j < 32U; ++j) {
        h_x[32U + j] = bits_to_bf16(((j & 1U) != 0U) ? 0x8000U : 0x0000U);
        h_x[64U + j] = __float2bfloat16_rn(kTieVals[j]);
        const float ramp =
            ((j & 1U) == 0U) ? static_cast<float>(j + 2U) : -static_cast<float>(j + 2U);
        h_x[96U + j] = __float2bfloat16_rn(ramp);
        h_x[128U + j] = __float2bfloat16_rn((static_cast<float>(j) - 16.0F) / 16.0F);
        h_x[160U + j] = bits_to_bf16(static_cast<uint16_t>(j + 1U));
    }
    h_x[96U + 31U] = __float2bfloat16_rn(-127.0F);

    const Q8OracleResult ref = cpu_q8_g32_oracle(h_x, 1LL, kDim);
    const DevBuf<__nv_bfloat16> d_x(h_x);
    const DevBuf<int8_t> d_codes(ref.codes.size());
    const DevBuf<float> d_scales(ref.scales.size());
    const DevBuf<int32_t> d_sums(ref.q_sums.size());
    d_codes.fill_sentinel();
    d_scales.fill_sentinel();
    d_sums.fill_sentinel();
    {
        const PdlScope pdl;
        ASSERT_EQ(act_q8_g32_bf16(d_x.ptr, d_codes.ptr, d_scales.ptr, d_sums.ptr, 1LL, kDim,
                                  stream.handle),
                  WARP_OK);
        ASSERT_EQ(act_q8_g32_bf16(d_x.ptr, d_codes.ptr, d_scales.ptr, d_sums.ptr, 1LL, kDim,
                                  stream.handle),
                  WARP_OK);
    }
    ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

    const auto got_codes = d_codes.download();
    const auto got_scales = d_scales.download();
    EXPECT_EQ(got_codes, ref.codes);
    EXPECT_EQ(std::memcmp(got_scales.data(), ref.scales.data(), ref.scales.size() * sizeof(float)),
              0);
    EXPECT_EQ(d_sums.download(), ref.q_sums);
    EXPECT_EQ(got_scales[0], 0.0F);
    EXPECT_EQ(got_scales[1], 0.0F);
    EXPECT_EQ(got_scales[2], 1.0F);

    constexpr std::array<std::pair<size_t, int8_t>, 8U> kTieChecks = {
        {{0U, 0}, {1U, 2}, {6U, 126}, {8U, 127}, {16U, 2}, {19U, -2}, {22U, 126}, {24U, -127}}};
    for (const auto& [off, exp] : kTieChecks) {
        EXPECT_EQ(got_codes[64U + off], exp);
    }
    for (size_t b = 0U; b < 16U; ++b) {
        EXPECT_GT(got_codes[96U + b], 0);
        EXPECT_LT(got_codes[96U + 16U + b], 0);
    }
}

TEST(QuantizeGpuTest, NegativeGuards) {
    StreamGuard stream;
    const cudaStream_t s = stream.handle;
    const DevBuf<__nv_bfloat16> x(64U);
    const DevBuf<int8_t> q8c(64U);
    const DevBuf<float> q8s(2U);
    const DevBuf<int32_t> q8sum(2U);
    const DevBuf<uint8_t> mxc(64U);
    const DevBuf<uint8_t> mxs(mxfp8_scale_buffer_bytes(1LL, 64LL));
    q8c.fill_sentinel();
    q8s.fill_sentinel();
    q8sum.fill_sentinel();
    mxc.fill_sentinel();
    mxs.fill_sentinel();

    EXPECT_EQ(mxfp8_scale_buffer_bytes(0LL, 32LL), 0U);
    EXPECT_EQ(mxfp8_scale_buffer_bytes(1LL, 0LL), 0U);
    EXPECT_EQ(mxfp8_scale_buffer_bytes(1LL, 33LL), 0U);

    EXPECT_EQ(act_q8_g32_bf16(nullptr, q8c.ptr, q8s.ptr, q8sum.ptr, 1LL, 32LL, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(act_q8_g32_bf16(x.ptr, nullptr, q8s.ptr, q8sum.ptr, 1LL, 32LL, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(act_q8_g32_bf16(x.ptr, q8c.ptr, nullptr, q8sum.ptr, 1LL, 32LL, s),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(act_mxfp8_g32_bf16(nullptr, mxc.ptr, mxs.ptr, 1LL, 32LL, s), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(act_mxfp8_g32_bf16(x.ptr, nullptr, mxs.ptr, 1LL, 32LL, s), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(act_mxfp8_g32_bf16(x.ptr, mxc.ptr, nullptr, 1LL, 32LL, s), WARP_ERR_INVALID_ARG);

    constexpr std::array<std::pair<int64_t, int64_t>, 5U> kBadDims = {
        {{0LL, 32LL}, {-2LL, 32LL}, {1LL, 0LL}, {1LL, 16LL}, {1LL, 33LL}}};
    for (const auto& [rows, k_dim] : kBadDims) {
        EXPECT_EQ(act_q8_g32_bf16(x.ptr, q8c.ptr, q8s.ptr, q8sum.ptr, rows, k_dim, s),
                  WARP_ERR_INVALID_ARG);
        EXPECT_EQ(act_mxfp8_g32_bf16(x.ptr, mxc.ptr, mxs.ptr, rows, k_dim, s),
                  WARP_ERR_INVALID_ARG);
    }
    expect_all_sentinel(q8c);
    expect_all_sentinel(q8s);
    expect_all_sentinel(q8sum);
    expect_all_sentinel(mxc);
    expect_all_sentinel(mxs);
}

TEST(QuantizeGpuTest, ActMxfp8G32ShapeMatrixAndPaddedScaleFill) {
    StreamGuard stream;
    uint32_t rng = 0xCAFE1234U;
    constexpr std::array<int64_t, 4U> kRowsList = {1LL, 7LL, 127LL, 129LL};
    constexpr std::array<int64_t, 5U> kDimsList = {32LL, 64LL, 96LL, 160LL, 3840LL};

    for (const int64_t rows : kRowsList) {
        for (const int64_t k_dim : kDimsList) {
            const size_t scale_bytes = mxfp8_scale_buffer_bytes(rows, k_dim);
            ASSERT_EQ(scale_bytes, cublaslt_mxfp8_scale_bytes(static_cast<uint64_t>(rows),
                                                              static_cast<uint64_t>(k_dim)));
            const auto h_x = make_rand_bf16(static_cast<size_t>(rows * k_dim), rng, 8.0F);
            const Mxfp8OracleResult ref = cpu_mxfp8_g32_oracle(h_x, rows, k_dim);
            const DevBuf<__nv_bfloat16> d_x(h_x);
            const DevBuf<uint8_t> d_codes(ref.codes.size());
            const DevBuf<uint8_t> d_scales(scale_bytes);
            d_codes.fill_sentinel(stream.handle);
            d_scales.fill_sentinel(stream.handle);

            ASSERT_EQ(
                act_mxfp8_g32_bf16(d_x.ptr, d_codes.ptr, d_scales.ptr, rows, k_dim, stream.handle),
                WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
            EXPECT_EQ(d_codes.download(), ref.codes) << "rows=" << rows << " k=" << k_dim;
            EXPECT_EQ(d_scales.download(), ref.scales_swizzled)
                << "rows=" << rows << " k=" << k_dim;
        }
    }

    // Unaligned scalar fallback (x + 1, codes + 1, scales + 1).
    const auto h_x = make_rand_bf16(5U * 96U, rng, 3.0F);
    const Mxfp8OracleResult ref = cpu_mxfp8_g32_oracle(h_x, 5LL, 96LL);
    std::vector<__nv_bfloat16> x_pad(h_x.size() + 1U, __float2bfloat16_rn(1.0F));
    std::copy(h_x.begin(), h_x.end(), x_pad.begin() + 1);
    const DevBuf<__nv_bfloat16> d_x(x_pad);
    const DevBuf<uint8_t> d_codes(ref.codes.size() + 1U);
    const DevBuf<uint8_t> d_scales(ref.scales_swizzled.size() + 1U);
    d_codes.fill_sentinel();
    d_scales.fill_sentinel();
    ASSERT_EQ(act_mxfp8_g32_bf16(d_x.ptr + 1, d_codes.ptr + 1, d_scales.ptr + 1, 5LL, 96LL,
                                 stream.handle),
              WARP_OK);
    ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
    const auto got_codes = d_codes.download();
    const auto got_scales = d_scales.download();
    EXPECT_EQ(got_codes[0], static_cast<uint8_t>(kSentinelByte));
    EXPECT_EQ(got_scales[0], static_cast<uint8_t>(kSentinelByte));
    EXPECT_EQ(std::memcmp(got_codes.data() + 1, ref.codes.data(), ref.codes.size()), 0);
    EXPECT_EQ(
        std::memcmp(got_scales.data() + 1, ref.scales_swizzled.data(), ref.scales_swizzled.size()),
        0);
}

TEST(QuantizeGpuTest, ActMxfp8G32EdgeCasesScaleBoundariesAndPairOrder) {
    StreamGuard stream;
    constexpr int64_t kDim = 8LL * kQuantGroupSize;
    std::vector<__nv_bfloat16> h_x(static_cast<size_t>(kDim), __float2bfloat16_rn(0.0F));

    for (size_t j = 0U; j < 32U; ++j) {
        h_x[j] = bits_to_bf16(((j & 1U) != 0U) ? 0x8000U : 0x0000U);        // Group 0: +/-0.0
        h_x[192U + j] = bits_to_bf16(static_cast<uint16_t>(1U + (j * 4U))); // Group 6: subnormals
    }
    h_x[32U + 0U] = bits_to_bf16(0x43E0U); // Group 1: 448.0 -> e=0 (0x7F)
    h_x[32U + 1U] = bits_to_bf16(0xC3E0U);
    h_x[32U + 2U] = __float2bfloat16_rn(432.0F); // Exact E4M3 tie -> 0x7E
    h_x[64U + 0U] = bits_to_bf16(0x43E1U);       // Group 2: 450.0 (next BF16 > 448) -> e=1 (0x80)
    h_x[64U + 1U] = __float2bfloat16_rn(-224.0F);
    for (size_t p = 0U; p < 16U; ++p) { // Group 3: asymmetric pairs (even +, odd -)
        h_x[96U + (2U * p)] = __float2bfloat16_rn(static_cast<float>(10U + (4U * p)));
        h_x[96U + (2U * p) + 1U] = __float2bfloat16_rn(-static_cast<float>(1U + p));
    }
    h_x[128U + 0U] = bits_to_bf16(0x477EU); // Group 4: 65024.0 -> 0x87
    h_x[128U + 1U] = __float2bfloat16_rn(-1024.0F);
    h_x[160U + 0U] = bits_to_bf16(0x7F7FU); // Group 5: max BF16 -> 0xF7 (!= 0xFF)
    h_x[160U + 1U] = bits_to_bf16(0xFF7FU);
    h_x[224U + 0U] = bits_to_bf16(0x4360U); // Group 7: 224.0 -> 0x7E
    h_x[224U + 1U] = __float2bfloat16_rn(-1.0F);

    const Mxfp8OracleResult ref = cpu_mxfp8_g32_oracle(h_x, 1LL, kDim);
    const DevBuf<__nv_bfloat16> d_x(h_x);
    const DevBuf<uint8_t> d_codes(ref.codes.size());
    const DevBuf<uint8_t> d_scales(mxfp8_scale_buffer_bytes(1LL, kDim));
    d_codes.fill_sentinel();
    d_scales.fill_sentinel();
    ASSERT_EQ(act_mxfp8_g32_bf16(d_x.ptr, d_codes.ptr, d_scales.ptr, 1LL, kDim, stream.handle),
              WARP_OK);
    ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

    const auto got_codes = d_codes.download();
    const auto got_scales = d_scales.download();
    EXPECT_EQ(got_codes, ref.codes);
    EXPECT_EQ(got_scales, ref.scales_swizzled);

    constexpr std::array<std::pair<uint64_t, uint8_t>, 7U> kScaleChecks = {{{0ULL, 0x7FU},
                                                                            {1ULL, 0x7FU},
                                                                            {2ULL, 0x80U},
                                                                            {4ULL, 0x87U},
                                                                            {5ULL, 0xF7U},
                                                                            {6ULL, 0x00U},
                                                                            {7ULL, 0x7EU}}};
    for (const auto& [kg, exp] : kScaleChecks) {
        EXPECT_EQ(got_scales[cublaslt_mxfp8_scale_index(0ULL, kg, static_cast<uint64_t>(kDim))],
                  exp);
    }
    EXPECT_EQ(got_codes[32U + 0U], 0x7EU);
    EXPECT_EQ(got_codes[32U + 1U], 0xFEU);
    EXPECT_EQ(got_codes[32U + 2U], 0x7EU);
    for (size_t j = 0U; j < 32U; ++j) {
        EXPECT_EQ(got_codes[j], 0x00U);
    }
    for (size_t p = 0U; p < 16U; ++p) {
        EXPECT_EQ(got_codes[96U + (2U * p)] & 0x80U, 0x00U);
        EXPECT_EQ(got_codes[96U + (2U * p) + 1U] & 0x80U, 0x80U);
    }
    for (const uint8_t s : got_scales) {
        EXPECT_NE(s, 0xFFU);
    }
}

TEST(QuantizeGpuTest, ActMxfp8G32CublasLtEndToEndAndDecodeInvariance) {
    ASSERT_TRUE(CublasLtSession::shared().available());
    StreamGuard stream;
    constexpr int64_t kN = 128LL;
    constexpr int64_t kK = 3840LL;

    const DevBuf<std::byte> d_ws(kWorkspaceBytes);
    CublasLtPipelineState pipeline;
    ASSERT_EQ(pipeline.init(CublasLtSession::shared(), d_ws.ptr, d_ws.count), WARP_OK);
    CublasLtExecutor executor;

    uint32_t rng = 0x55AA33CCU;
    const auto h_w_bf16 = make_rand_bf16(static_cast<size_t>(kN * kK), rng, 2.0F);
    const Mxfp8OracleResult w_mx = cpu_mxfp8_g32_oracle(h_w_bf16, kN, kK);
    const DevBuf<uint8_t> d_w_codes(w_mx.codes);
    const DevBuf<uint8_t> d_w_scales(w_mx.scales_swizzled);
    const auto* w_bytes = reinterpret_cast<const std::byte*>(d_w_codes.ptr);
    const auto* ws_bytes = reinterpret_cast<const std::byte*>(d_w_scales.ptr);

    const auto make_key = [&](CublasLtRegime regime) {
        return CublasLtAlgoKey{CublasLtPrecision::MXFP8,  static_cast<uint64_t>(kN),
                               static_cast<uint64_t>(kK), regime,
                               CublasLtOutputDtype::FP32, CublasLtOutputLayout::RowMajor};
    };
    const CublasLtAlgoKey decode_key = make_key(CublasLtRegime::Decode);
    const CublasLtAlgoKey prefill_key = make_key(CublasLtRegime::Prefill);
    const std::array<CublasLtPrepareSpec, 2U> specs = {{
        {.key = decode_key, .weight_sample = w_bytes, .weight_scale_sample = ws_bytes},
        {.key = prefill_key, .weight_sample = w_bytes, .weight_scale_sample = ws_bytes},
    }};
    ASSERT_EQ(executor.prepare(pipeline, specs, stream.handle), WARP_OK);

    std::vector<double> w_deq(static_cast<size_t>(kN * kK));
    for (int64_t n = 0LL; n < kN; ++n) {
        dequant_mxfp8_row_f64(w_mx, n, kK, w_deq.data() + static_cast<size_t>(n * kK));
    }

    const auto run_quant_gemm = [&](const std::vector<__nv_bfloat16>& h_x, int64_t m,
                                    const CublasLtAlgoKey& key) {
        const DevBuf<__nv_bfloat16> d_x(h_x);
        const DevBuf<uint8_t> d_c(static_cast<size_t>(m * kK));
        const DevBuf<uint8_t> d_s(mxfp8_scale_buffer_bytes(m, kK));
        const DevBuf<float> d_o(static_cast<size_t>(m * kN));
        d_c.fill_sentinel(stream.handle);
        d_s.fill_sentinel(stream.handle);
        d_o.fill_sentinel(stream.handle);
        {
            const PdlScope pdl;
            EXPECT_EQ(act_mxfp8_g32_bf16(d_x.ptr, d_c.ptr, d_s.ptr, m, kK, stream.handle), WARP_OK);
            const CublasLtOperands ops{
                .m = static_cast<uint64_t>(m),
                .weight = w_bytes,
                .activation = reinterpret_cast<const std::byte*>(d_c.ptr),
                .output = reinterpret_cast<std::byte*>(d_o.ptr),
                .weight_scales = ws_bytes,
                .activation_scales = reinterpret_cast<const std::byte*>(d_s.ptr),
            };
            EXPECT_EQ(executor.execute(pipeline, key, ops, stream.handle), WARP_OK);
        }
        EXPECT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
        return d_o.download();
    };

    const double gemm_eps = std::ldexp(1.0, -16);
    constexpr std::array<int64_t, 5U> kTestMs = {1LL, 7LL, 8LL, 127LL, 129LL};
    std::vector<__nv_bfloat16> saved_x8;
    std::vector<float> saved_out8;
    std::vector<double> x_row(static_cast<size_t>(kK));

    for (const int64_t m : kTestMs) {
        const auto h_x = make_rand_bf16(static_cast<size_t>(m * kK), rng, 3.0F);
        const Mxfp8OracleResult x_mx = cpu_mxfp8_g32_oracle(h_x, m, kK);
        const auto got_out = run_quant_gemm(h_x, m, (m <= 8LL) ? decode_key : prefill_key);

        for (int64_t r = 0LL; r < m; ++r) {
            dequant_mxfp8_row_f64(x_mx, r, kK, x_row.data());
            for (int64_t n = 0LL; n < kN; ++n) {
                double acc = 0.0;
                double asum = 0.0;
                const double* w_row = w_deq.data() + static_cast<size_t>(n * kK);
                for (int64_t k = 0LL; k < kK; ++k) {
                    const double prod = x_row[static_cast<size_t>(k)] * w_row[k];
                    acc += prod;
                    asum += std::fabs(prod);
                }
                const double got = static_cast<double>(got_out[static_cast<size_t>((r * kN) + n)]);
                EXPECT_LE(std::fabs(got - acc), gemm_eps * asum)
                    << "m=" << m << " r=" << r << " n=" << n;
            }
        }
        if (m == 8LL) {
            saved_x8 = h_x;
            saved_out8 = got_out;
        }
    }

    // Verify bit-exact M = 1 vs every row r = 0..7 of M = 8.
    for (int64_t r = 0LL; r < 8LL; ++r) {
        const auto row_begin = saved_x8.begin() + static_cast<ptrdiff_t>(r * kK);
        const std::vector<__nv_bfloat16> row_vec(row_begin, row_begin + static_cast<ptrdiff_t>(kK));
        const auto got_o1 = run_quant_gemm(row_vec, 1LL, decode_key);
        EXPECT_EQ(std::memcmp(got_o1.data(), saved_out8.data() + static_cast<size_t>(r * kN),
                              static_cast<size_t>(kN) * sizeof(float)),
                  0)
            << "bit-exact M=1 vs M=8 mismatch at row=" << r;
    }
}

} // namespace
} // namespace warp::kernels
