#include "warp/cublaslt_executor.hpp"
#include "warp/pdl_state.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace warp {
namespace {

constexpr size_t kWorkspaceBytes = 32ULL * 1024ULL * 1024ULL;

struct GpuBuf {
    std::byte* ptr = nullptr;
    size_t bytes = 0U;

    explicit GpuBuf(size_t n_bytes) : bytes(n_bytes) {
        if (n_bytes > 0U) {
            void* raw = nullptr;
            EXPECT_EQ(cudaMalloc(&raw, n_bytes), cudaSuccess);
            ptr = static_cast<std::byte*>(raw);
        }
    }
    ~GpuBuf() {
        if (ptr != nullptr) {
            (void)cudaFree(ptr);
        }
    }

    GpuBuf(const GpuBuf&) = delete;
    GpuBuf& operator=(const GpuBuf&) = delete;
    GpuBuf(GpuBuf&&) = delete;
    GpuBuf& operator=(GpuBuf&&) = delete;

    void upload(const void* src, size_t n_bytes) const {
        ASSERT_EQ(cudaMemcpy(ptr, src, n_bytes, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
    }
    void download(void* dst, size_t n_bytes) const {
        ASSERT_EQ(cudaMemcpy(dst, ptr, n_bytes, cudaMemcpyDeviceToHost), cudaSuccess);
    }
    void fill(int val) const {
        ASSERT_EQ(cudaMemset(ptr, val, bytes), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
    }
    void fill_async(int val, size_t n_bytes, cudaStream_t stream) const {
        ASSERT_EQ(cudaMemsetAsync(ptr, val, n_bytes, stream), cudaSuccess);
    }
};

struct GpuStream {
    cudaStream_t handle = nullptr;

    GpuStream() {
        EXPECT_EQ(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking), cudaSuccess);
    }
    ~GpuStream() {
        if (handle != nullptr) {
            (void)cudaStreamDestroy(handle);
        }
    }

    GpuStream(const GpuStream&) = delete;
    GpuStream& operator=(const GpuStream&) = delete;
    GpuStream(GpuStream&&) = delete;
    GpuStream& operator=(GpuStream&&) = delete;
};

uint32_t next_rng(uint32_t& s) noexcept {
    s ^= s << 13U;
    s ^= s >> 17U;
    s ^= s << 5U;
    return s;
}

float rand_signed(uint32_t& s, float scale) noexcept {
    return ((static_cast<float>(next_rng(s) & 0xFFFFU) / 32768.0F) - 1.0F) * scale;
}

double bf16_ulp(double value) noexcept {
    const double a = std::fabs(value);
    if (a == 0.0) {
        return std::ldexp(1.0, -133);
    }
    int exp = 0;
    (void)std::frexp(a, &exp);
    return std::ldexp(1.0, exp - 8);
}

double decode_ue8m0(uint8_t code) noexcept {
    return std::ldexp(1.0, static_cast<int>(code) - 127);
}

double decode_e2m1(uint8_t nibble) noexcept {
    static constexpr std::array<double, 8U> kMag = {
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    };
    const double mag = kMag[nibble & 0x07U];
    return ((nibble & 0x08U) != 0U) ? -mag : mag;
}

double unpack_e2m1(const std::vector<uint8_t>& packed, uint64_t row, uint64_t k,
                   uint64_t k_dim) noexcept {
    const uint8_t byte = packed[static_cast<size_t>(row * (k_dim / 2ULL) + (k / 2ULL))];
    const uint8_t nibble = ((k & 1ULL) == 0ULL) ? (byte & 0x0FU) : ((byte >> 4U) & 0x0FU);
    return decode_e2m1(nibble);
}

double decode_ue4m3(uint8_t code) noexcept {
    const int exp = static_cast<int>((code >> 3U) & 0x0FU);
    const int mant = static_cast<int>(code & 0x07U);
    if (exp == 0) {
        return static_cast<double>(mant) * std::ldexp(1.0, -9);
    }
    return (1.0 + (static_cast<double>(mant) / 8.0)) * std::ldexp(1.0, exp - 7);
}

double round_bf16_double(double v) noexcept {
    return static_cast<double>(__bfloat162float(__float2bfloat16(static_cast<float>(v))));
}

CublasLtAlgoKey make_key(CublasLtPrecision prec, uint64_t n, uint64_t k,
                         CublasLtRegime regime = CublasLtRegime::Decode,
                         CublasLtOutputDtype out_dtype = CublasLtOutputDtype::BF16,
                         CublasLtOutputLayout layout = CublasLtOutputLayout::RowMajor,
                         CublasLtPointerMode pointer_mode = CublasLtPointerMode::Host) noexcept {
    return {
        .precision = prec,
        .n = n,
        .k = k,
        .regime = regime,
        .output_dtype = out_dtype,
        .output_layout = layout,
        .pointer_mode = pointer_mode,
    };
}

class CublasLtExecutorGpuTest : public ::testing::Test {
  protected:
    void SetUp() override {
        ASSERT_TRUE(CublasLtSession::shared().available());
        ws_buf_ = std::make_unique<GpuBuf>(kWorkspaceBytes);
        ASSERT_NE(ws_buf_->ptr, nullptr);
        ASSERT_EQ(pipeline_.init(CublasLtSession::shared(), ws_buf_->ptr, ws_buf_->bytes), WARP_OK);
    }

    void TearDown() override {
        pipeline_.reset();
        ws_buf_.reset();
    }

    GpuStream stream_;
    std::unique_ptr<GpuBuf> ws_buf_;
    CublasLtPipelineState pipeline_;
    CublasLtExecutor executor_;
};

TEST_F(CublasLtExecutorGpuTest, Bf16OracleRowAndColMajor) {
    constexpr uint64_t kM = 8ULL;
    constexpr uint64_t kN = 128ULL;
    constexpr uint64_t kK = 256ULL;

    uint32_t rng = 0x10203040U;
    std::vector<__nv_bfloat16> h_w(kN * kK);
    std::vector<__nv_bfloat16> h_x(kM * kK);
    for (auto& v : h_w) {
        v = __float2bfloat16(rand_signed(rng, 0.5F));
    }
    for (auto& v : h_x) {
        v = __float2bfloat16(rand_signed(rng, 0.5F));
    }

    GpuBuf d_w(h_w.size() * sizeof(__nv_bfloat16));
    GpuBuf d_x(h_x.size() * sizeof(__nv_bfloat16));
    GpuBuf d_out(kM * kN * sizeof(float));
    d_w.upload(h_w.data(), d_w.bytes);
    d_x.upload(h_x.data(), d_x.bytes);

    std::vector<double> ref(kM * kN, 0.0);
    std::vector<double> abs_sum(kM * kN, 0.0);
    for (uint64_t m = 0ULL; m < kM; ++m) {
        for (uint64_t n = 0ULL; n < kN; ++n) {
            double acc = 0.0;
            double asum = 0.0;
            for (uint64_t k = 0ULL; k < kK; ++k) {
                const double xv = static_cast<double>(__bfloat162float(h_x[m * kK + k]));
                const double wv = static_cast<double>(__bfloat162float(h_w[n * kK + k]));
                acc += xv * wv;
                asum += std::fabs(xv * wv);
            }
            ref[m * kN + n] = acc;
            abs_sum[m * kN + n] = asum;
        }
    }

    struct Mode {
        CublasLtOutputDtype dtype;
        CublasLtOutputLayout layout;
    };
    const std::array<Mode, 4U> modes = {{
        {CublasLtOutputDtype::BF16, CublasLtOutputLayout::RowMajor},
        {CublasLtOutputDtype::FP32, CublasLtOutputLayout::RowMajor},
        {CublasLtOutputDtype::BF16, CublasLtOutputLayout::ColMajor},
        {CublasLtOutputDtype::FP32, CublasLtOutputLayout::ColMajor},
    }};
    const double gemm_eps = std::ldexp(1.0, -16);

    for (const Mode& mode : modes) {
        const CublasLtAlgoKey key = make_key(CublasLtPrecision::BF16, kN, kK,
                                             CublasLtRegime::Decode, mode.dtype, mode.layout);
        ASSERT_EQ(executor_.prepare_one(pipeline_, {.key = key, .weight_sample = d_w.ptr},
                                        stream_.handle),
                  WARP_OK);

        const auto cached = executor_.cache().find(key);
        ASSERT_TRUE(cached.has_value());
        EXPECT_TRUE(is_deterministic_cublaslt_config(key.regime, cached->reduction_scheme,
                                                     cached->splitk_num));

        d_out.fill_async(0xA5, d_out.bytes, stream_.handle);
        const CublasLtOperands ops{
            .m = kM, .weight = d_w.ptr, .activation = d_x.ptr, .output = d_out.ptr};
        ASSERT_EQ(executor_.execute(pipeline_, key, ops, stream_.handle), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);

        std::vector<double> got_vals(kM * kN);
        if (mode.dtype == CublasLtOutputDtype::BF16) {
            std::vector<__nv_bfloat16> h_out(kM * kN);
            d_out.download(h_out.data(), h_out.size() * sizeof(__nv_bfloat16));
            for (size_t i = 0U; i < h_out.size(); ++i) {
                got_vals[i] = static_cast<double>(__bfloat162float(h_out[i]));
            }
        } else {
            std::vector<float> h_out(kM * kN);
            d_out.download(h_out.data(), h_out.size() * sizeof(float));
            for (size_t i = 0U; i < h_out.size(); ++i) {
                got_vals[i] = static_cast<double>(h_out[i]);
            }
        }
        for (uint64_t m = 0ULL; m < kM; ++m) {
            for (uint64_t n = 0ULL; n < kN; ++n) {
                const size_t idx = (mode.layout == CublasLtOutputLayout::RowMajor)
                                       ? static_cast<size_t>(m * kN + n)
                                       : static_cast<size_t>(n * kM + m);
                const double target = (mode.dtype == CublasLtOutputDtype::BF16)
                                          ? round_bf16_double(ref[m * kN + n])
                                          : ref[m * kN + n];
                const double bound =
                    ((mode.dtype == CublasLtOutputDtype::BF16) ? bf16_ulp(ref[m * kN + n]) : 0.0) +
                    gemm_eps * abs_sum[m * kN + n];
                EXPECT_LE(std::fabs(got_vals[idx] - target), bound);
            }
        }
    }
}

TEST_F(CublasLtExecutorGpuTest, Bf16DecodeInvarianceAndOracle) {
    constexpr uint64_t kM = 8ULL;
    constexpr uint64_t kN = 128ULL;
    constexpr uint64_t kK = 256ULL;

    uint32_t rng = 0x55667788U;
    std::vector<__nv_bfloat16> h_w(kN * kK);
    std::vector<__nv_bfloat16> h_x(kM * kK);
    for (auto& v : h_w) {
        v = __float2bfloat16(rand_signed(rng, 0.5F));
    }
    for (auto& v : h_x) {
        v = __float2bfloat16(rand_signed(rng, 0.5F));
    }

    GpuBuf d_w(h_w.size() * sizeof(__nv_bfloat16));
    GpuBuf d_x(h_x.size() * sizeof(__nv_bfloat16));
    GpuBuf d_x1(kK * sizeof(__nv_bfloat16));
    GpuBuf d_out8(kM * kN * sizeof(__nv_bfloat16));
    GpuBuf d_out1(kN * sizeof(__nv_bfloat16));
    d_w.upload(h_w.data(), d_w.bytes);
    d_x.upload(h_x.data(), d_x.bytes);

    const CublasLtAlgoKey key = make_key(CublasLtPrecision::BF16, kN, kK, CublasLtRegime::Decode,
                                         CublasLtOutputDtype::BF16, CublasLtOutputLayout::RowMajor);
    ASSERT_EQ(
        executor_.prepare_one(pipeline_, {.key = key, .weight_sample = d_w.ptr}, stream_.handle),
        WARP_OK);

    d_out8.fill_async(0xA5, d_out8.bytes, stream_.handle);
    const CublasLtOperands ops8{
        .m = kM, .weight = d_w.ptr, .activation = d_x.ptr, .output = d_out8.ptr};
    ASSERT_EQ(executor_.execute(pipeline_, key, ops8, stream_.handle), WARP_OK);
    ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);

    std::vector<__nv_bfloat16> h_out8(kM * kN);
    d_out8.download(h_out8.data(), d_out8.bytes);

    const double gemm_eps = std::ldexp(1.0, -16);
    for (uint64_t m = 0ULL; m < kM; ++m) {
        for (uint64_t n = 0ULL; n < kN; ++n) {
            double acc = 0.0;
            double asum = 0.0;
            for (uint64_t k = 0ULL; k < kK; ++k) {
                const double xv = static_cast<double>(__bfloat162float(h_x[m * kK + k]));
                const double wv = static_cast<double>(__bfloat162float(h_w[n * kK + k]));
                acc += xv * wv;
                asum += std::fabs(xv * wv);
            }
            const double got = static_cast<double>(__bfloat162float(h_out8[m * kN + n]));
            EXPECT_LE(std::fabs(got - round_bf16_double(acc)), bf16_ulp(acc) + gemm_eps * asum);
        }
    }

    std::vector<__nv_bfloat16> h_out1(kN);
    for (uint64_t r = 0ULL; r < kM; ++r) {
        d_x1.upload(h_x.data() + r * kK, d_x1.bytes);
        d_out1.fill_async(0x5A, d_out1.bytes, stream_.handle);
        const CublasLtOperands ops1{
            .m = 1ULL, .weight = d_w.ptr, .activation = d_x1.ptr, .output = d_out1.ptr};
        ASSERT_EQ(executor_.execute(pipeline_, key, ops1, stream_.handle), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);
        d_out1.download(h_out1.data(), d_out1.bytes);
        EXPECT_EQ(std::memcmp(h_out1.data(), h_out8.data() + r * kN, kN * sizeof(__nv_bfloat16)), 0)
            << "decode invariance mismatch at row " << r;
    }
}

TEST_F(CublasLtExecutorGpuTest, Bf16PrefillOddDimsSplitInvariance) {
    struct Shape {
        uint64_t n;
        uint64_t k;
    };
    constexpr std::array<Shape, 2U> kShapes = {{{65ULL, 63ULL}, {63ULL, 65ULL}}};
    constexpr uint64_t kFullM = 128ULL;
    constexpr uint64_t kHalfM = 64ULL;
    const double gemm_eps = std::ldexp(1.0, -16);

    uint32_t rng = 0x31415926U;
    for (const Shape& shape : kShapes) {
        SCOPED_TRACE(::testing::Message() << "N=" << shape.n << " K=" << shape.k);
        std::vector<__nv_bfloat16> h_w(shape.n * shape.k);
        std::vector<__nv_bfloat16> h_x(kFullM * shape.k);
        for (auto& v : h_w) {
            v = __float2bfloat16(rand_signed(rng, 0.5F));
        }
        for (auto& v : h_x) {
            v = __float2bfloat16(rand_signed(rng, 0.5F));
        }

        GpuBuf d_w(h_w.size() * sizeof(__nv_bfloat16));
        GpuBuf d_x(h_x.size() * sizeof(__nv_bfloat16));
        GpuBuf d_x_c1(kHalfM * shape.k * sizeof(__nv_bfloat16));
        GpuBuf d_full(kFullM * shape.n * sizeof(__nv_bfloat16));
        GpuBuf d_c0(kHalfM * shape.n * sizeof(__nv_bfloat16));
        GpuBuf d_c1(kHalfM * shape.n * sizeof(__nv_bfloat16));
        d_w.upload(h_w.data(), d_w.bytes);
        d_x.upload(h_x.data(), d_x.bytes);
        d_x_c1.upload(h_x.data() + kHalfM * shape.k, d_x_c1.bytes);

        const CublasLtAlgoKey key = make_key(CublasLtPrecision::BF16, shape.n, shape.k,
                                             CublasLtRegime::Prefill, CublasLtOutputDtype::BF16);
        ASSERT_EQ(executor_.prepare_one(pipeline_, {.key = key, .weight_sample = d_w.ptr},
                                        stream_.handle),
                  WARP_OK);

        d_full.fill_async(0xA5, d_full.bytes, stream_.handle);
        d_c0.fill_async(0x5A, d_c0.bytes, stream_.handle);
        d_c1.fill_async(0x5A, d_c1.bytes, stream_.handle);

        ASSERT_EQ(executor_.execute(
                      pipeline_, key,
                      {.m = kFullM, .weight = d_w.ptr, .activation = d_x.ptr, .output = d_full.ptr},
                      stream_.handle),
                  WARP_OK);
        ASSERT_EQ(executor_.execute(
                      pipeline_, key,
                      {.m = kHalfM, .weight = d_w.ptr, .activation = d_x.ptr, .output = d_c0.ptr},
                      stream_.handle),
                  WARP_OK);
        ASSERT_EQ(
            executor_.execute(
                pipeline_, key,
                {.m = kHalfM, .weight = d_w.ptr, .activation = d_x_c1.ptr, .output = d_c1.ptr},
                stream_.handle),
            WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);

        std::vector<__nv_bfloat16> h_full(kFullM * shape.n);
        std::vector<__nv_bfloat16> h_c0(kHalfM * shape.n);
        std::vector<__nv_bfloat16> h_c1(kHalfM * shape.n);
        d_full.download(h_full.data(), d_full.bytes);
        d_c0.download(h_c0.data(), d_c0.bytes);
        d_c1.download(h_c1.data(), d_c1.bytes);

        const size_t half_bytes = kHalfM * shape.n * sizeof(__nv_bfloat16);
        EXPECT_EQ(std::memcmp(h_full.data(), h_c0.data(), half_bytes), 0);
        EXPECT_EQ(std::memcmp(h_full.data() + kHalfM * shape.n, h_c1.data(), half_bytes), 0);

        for (uint64_t m = 0ULL; m < kFullM; ++m) {
            for (uint64_t n = 0ULL; n < shape.n; ++n) {
                double acc = 0.0;
                double asum = 0.0;
                for (uint64_t k = 0ULL; k < shape.k; ++k) {
                    const double xv = static_cast<double>(__bfloat162float(h_x[m * shape.k + k]));
                    const double wv = static_cast<double>(__bfloat162float(h_w[n * shape.k + k]));
                    acc += xv * wv;
                    asum += std::fabs(xv * wv);
                }
                const double got = static_cast<double>(__bfloat162float(h_full[m * shape.n + n]));
                EXPECT_LE(std::fabs(got - round_bf16_double(acc)), bf16_ulp(acc) + gemm_eps * asum);
            }
        }
    }
}

TEST_F(CublasLtExecutorGpuTest, Fp8PerTensorOracleScaledAndUnit) {
    constexpr uint64_t kM = 8ULL;
    constexpr uint64_t kN = 128ULL;
    constexpr uint64_t kK = 256ULL;

    uint32_t rng = 0x2468ACE0U;
    std::vector<__nv_fp8_e4m3> h_w(kN * kK);
    std::vector<__nv_fp8_e4m3> h_x(kM * kK);
    for (auto& v : h_w) {
        v = __nv_fp8_e4m3(rand_signed(rng, 1.5F));
    }
    for (auto& v : h_x) {
        v = __nv_fp8_e4m3(rand_signed(rng, 1.5F));
    }

    GpuBuf d_w(h_w.size());
    GpuBuf d_x(h_x.size());
    GpuBuf d_out(kM * kN * sizeof(__nv_bfloat16));
    GpuBuf d_sw(sizeof(float));
    GpuBuf d_sx(sizeof(float));
    const float sw_val = 0.75F;
    const float sx_val = 1.25F;
    d_w.upload(h_w.data(), d_w.bytes);
    d_x.upload(h_x.data(), d_x.bytes);
    d_sw.upload(&sw_val, sizeof(sw_val));
    d_sx.upload(&sx_val, sizeof(sx_val));

    const CublasLtAlgoKey key = make_key(CublasLtPrecision::FP8, kN, kK);
    ASSERT_EQ(executor_.prepare_one(pipeline_, {.key = key}, stream_.handle), WARP_OK);

    const double gemm_eps = std::ldexp(1.0, -16);
    for (const bool scaled : {true, false}) {
        const double total_scale = scaled ? (static_cast<double>(sw_val) * sx_val) : 1.0;
        d_out.fill_async(0xA5, d_out.bytes, stream_.handle);
        const CublasLtOperands ops{
            .m = kM,
            .weight = d_w.ptr,
            .activation = d_x.ptr,
            .output = d_out.ptr,
            .weight_scales = scaled ? d_sw.ptr : nullptr,
            .activation_scales = scaled ? d_sx.ptr : nullptr,
        };
        ASSERT_EQ(executor_.execute(pipeline_, key, ops, stream_.handle), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);

        std::vector<__nv_bfloat16> h_out(kM * kN);
        d_out.download(h_out.data(), d_out.bytes);
        for (uint64_t m = 0ULL; m < kM; ++m) {
            for (uint64_t n = 0ULL; n < kN; ++n) {
                double acc = 0.0;
                double asum = 0.0;
                for (uint64_t k = 0ULL; k < kK; ++k) {
                    const double xv = static_cast<double>(static_cast<float>(h_x[m * kK + k]));
                    const double wv = static_cast<double>(static_cast<float>(h_w[n * kK + k]));
                    acc += xv * wv;
                    asum += std::fabs(xv * wv);
                }
                const double y_ref = acc * total_scale;
                const double got = static_cast<double>(__bfloat162float(h_out[m * kN + n]));
                EXPECT_LE(std::fabs(got - round_bf16_double(y_ref)),
                          bf16_ulp(y_ref) + gemm_eps * (asum * total_scale));
            }
        }
    }
}

TEST_F(CublasLtExecutorGpuTest, Mxfp8Fp32OracleAndInvariance) {
    constexpr uint64_t kM = 8ULL;
    constexpr uint64_t kN = 256ULL;
    constexpr uint64_t kK = 256ULL;
    constexpr uint64_t kGroups = kK / kCublasLtMxfp8GroupSize;

    uint32_t rng = 0xCAFEBABEU;
    std::vector<__nv_fp8_e4m3> h_w(kN * kK);
    std::vector<__nv_fp8_e4m3> h_x(kM * kK);
    for (auto& v : h_w) {
        v = __nv_fp8_e4m3(rand_signed(rng, 1.5F));
    }
    for (auto& v : h_x) {
        v = __nv_fp8_e4m3(rand_signed(rng, 1.5F));
    }

    const auto make_scales = [&](uint64_t rows, std::vector<uint8_t>& raw,
                                 std::vector<uint8_t>& swz) {
        raw.resize(rows * kGroups);
        swz.assign(cublaslt_mxfp8_scale_bytes(rows, kK), 0x7FU);
        for (uint64_t r = 0ULL; r < rows; ++r) {
            for (uint64_t g = 0ULL; g < kGroups; ++g) {
                const auto code = static_cast<uint8_t>(0x7CU + (next_rng(rng) % 7U));
                raw[r * kGroups + g] = code;
                swz[cublaslt_mxfp8_scale_index(r, g, kK)] = code;
            }
        }
    };
    std::vector<uint8_t> raw_sw;
    std::vector<uint8_t> raw_sx;
    std::vector<uint8_t> sw_swz;
    std::vector<uint8_t> sx_swz;
    make_scales(kN, raw_sw, sw_swz);
    make_scales(kM, raw_sx, sx_swz);

    GpuBuf d_w(h_w.size());
    GpuBuf d_x(h_x.size());
    GpuBuf d_x1(kK);
    GpuBuf d_sw(sw_swz.size());
    GpuBuf d_sx(sx_swz.size());
    GpuBuf d_sx1(cublaslt_mxfp8_scale_bytes(1ULL, kK));
    GpuBuf d_out8(kM * kN * sizeof(float));
    GpuBuf d_out1(kN * sizeof(float));
    d_w.upload(h_w.data(), d_w.bytes);
    d_x.upload(h_x.data(), d_x.bytes);
    d_sw.upload(sw_swz.data(), d_sw.bytes);
    d_sx.upload(sx_swz.data(), d_sx.bytes);

    const CublasLtAlgoKey key = make_key(CublasLtPrecision::MXFP8, kN, kK, CublasLtRegime::Decode,
                                         CublasLtOutputDtype::FP32);
    ASSERT_EQ(executor_.prepare_one(
                  pipeline_,
                  {.key = key, .weight_sample = d_w.ptr, .weight_scale_sample = d_sw.ptr},
                  stream_.handle),
              WARP_OK);

    d_out8.fill_async(0xA5, d_out8.bytes, stream_.handle);
    const CublasLtOperands ops8{
        .m = kM,
        .weight = d_w.ptr,
        .activation = d_x.ptr,
        .output = d_out8.ptr,
        .weight_scales = d_sw.ptr,
        .activation_scales = d_sx.ptr,
    };
    ASSERT_EQ(executor_.execute(pipeline_, key, ops8, stream_.handle), WARP_OK);
    ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);

    std::vector<float> h_out8(kM * kN);
    d_out8.download(h_out8.data(), d_out8.bytes);

    const double gemm_eps = std::ldexp(1.0, -16);
    for (uint64_t m = 0ULL; m < kM; ++m) {
        for (uint64_t n = 0ULL; n < kN; ++n) {
            double acc = 0.0;
            double asum = 0.0;
            for (uint64_t g = 0ULL; g < kGroups; ++g) {
                const double s =
                    decode_ue8m0(raw_sx[m * kGroups + g]) * decode_ue8m0(raw_sw[n * kGroups + g]);
                for (uint64_t t = 0ULL; t < kCublasLtMxfp8GroupSize; ++t) {
                    const uint64_t k = g * kCublasLtMxfp8GroupSize + t;
                    const double prod = static_cast<double>(static_cast<float>(h_x[m * kK + k])) *
                                        static_cast<double>(static_cast<float>(h_w[n * kK + k])) *
                                        s;
                    acc += prod;
                    asum += std::fabs(prod);
                }
            }
            EXPECT_LE(std::fabs(static_cast<double>(h_out8[m * kN + n]) - acc), gemm_eps * asum);
        }
    }

    std::vector<float> h_out1(kN);
    for (uint64_t r = 0ULL; r < kM; ++r) {
        d_x1.upload(h_x.data() + r * kK, kK);
        std::vector<uint8_t> sx1(d_sx1.bytes, 0x7FU);
        for (uint64_t g = 0ULL; g < kGroups; ++g) {
            sx1[cublaslt_mxfp8_scale_index(0ULL, g, kK)] = raw_sx[r * kGroups + g];
        }
        d_sx1.upload(sx1.data(), sx1.size());
        d_out1.fill_async(0x5A, d_out1.bytes, stream_.handle);
        const CublasLtOperands ops1{
            .m = 1ULL,
            .weight = d_w.ptr,
            .activation = d_x1.ptr,
            .output = d_out1.ptr,
            .weight_scales = d_sw.ptr,
            .activation_scales = d_sx1.ptr,
        };
        ASSERT_EQ(executor_.execute(pipeline_, key, ops1, stream_.handle), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);
        d_out1.download(h_out1.data(), d_out1.bytes);
        EXPECT_EQ(std::memcmp(h_out1.data(), h_out8.data() + r * kN, kN * sizeof(float)), 0);
    }
}

TEST_F(CublasLtExecutorGpuTest, PrefillChunkInvarianceBf16Fp8Mxfp8) {
    constexpr uint64_t kN = 256ULL;
    constexpr uint64_t kK = 256ULL;
    constexpr uint64_t kFullM = 512ULL;

    struct Case {
        CublasLtPrecision prec;
        CublasLtOutputDtype out_dtype;
        bool test_128_split;
    };
    const std::array<Case, 3U> cases = {{
        {CublasLtPrecision::BF16, CublasLtOutputDtype::BF16, true},
        {CublasLtPrecision::FP8, CublasLtOutputDtype::BF16, true},
        {CublasLtPrecision::MXFP8, CublasLtOutputDtype::FP32, false},
    }};

    for (const Case& c : cases) {
        const size_t ab_sz = (c.prec == CublasLtPrecision::BF16) ? 2U : 1U;
        const size_t out_sz = (c.out_dtype == CublasLtOutputDtype::FP32) ? 4U : 2U;
        const CublasLtAlgoKey key = make_key(c.prec, kN, kK, CublasLtRegime::Prefill, c.out_dtype);
        ASSERT_EQ(executor_.prepare_one(pipeline_, {.key = key}, stream_.handle), WARP_OK);
        const auto cached = executor_.cache().find(key);
        ASSERT_TRUE(cached.has_value());
        EXPECT_EQ(cached->reduction_scheme, static_cast<uint32_t>(CUBLASLT_REDUCTION_SCHEME_NONE));
        EXPECT_LE(cached->splitk_num, 1);

        GpuBuf d_w(kN * kK * ab_sz);
        GpuBuf d_x(kFullM * kK * ab_sz);
        GpuBuf d_full(kFullM * kN * out_sz);
        GpuBuf d_split(kFullM * kN * out_sz);
        GpuBuf d_sw(c.prec == CublasLtPrecision::MXFP8 ? cublaslt_mxfp8_scale_bytes(kN, kK) : 0U);
        GpuBuf d_sx(c.prec == CublasLtPrecision::MXFP8 ? cublaslt_mxfp8_scale_bytes(kFullM, kK)
                                                       : 0U);

        uint32_t rng = 0x99887766U;
        std::vector<std::byte> h_w(d_w.bytes);
        std::vector<std::byte> h_x(d_x.bytes);
        for (std::byte& b : h_w) {
            b = static_cast<std::byte>(0x38U + (next_rng(rng) & 0x07U));
        }
        for (std::byte& b : h_x) {
            b = static_cast<std::byte>(0x38U + (next_rng(rng) & 0x07U));
        }
        d_w.upload(h_w.data(), d_w.bytes);
        d_x.upload(h_x.data(), d_x.bytes);
        if (c.prec == CublasLtPrecision::MXFP8) {
            d_sw.fill(0x7F);
            d_sx.fill(0x7F);
        }

        const auto verify_split = [&](uint64_t total_m, uint64_t half_m) {
            const size_t total_bytes = total_m * kN * out_sz;
            const size_t half_out_bytes = half_m * kN * out_sz;
            const size_t half_act_bytes = half_m * kK * ab_sz;
            d_full.fill_async(0xA5, total_bytes, stream_.handle);
            d_split.fill_async(0x5A, total_bytes, stream_.handle);

            const std::byte* sx_c1 = (c.prec == CublasLtPrecision::MXFP8)
                                         ? (d_sx.ptr + cublaslt_mxfp8_scale_bytes(half_m, kK))
                                         : nullptr;
            const CublasLtOperands op_full{.m = total_m,
                                           .weight = d_w.ptr,
                                           .activation = d_x.ptr,
                                           .output = d_full.ptr,
                                           .weight_scales = d_sw.ptr,
                                           .activation_scales = d_sx.ptr};
            const CublasLtOperands op_c0{.m = half_m,
                                         .weight = d_w.ptr,
                                         .activation = d_x.ptr,
                                         .output = d_split.ptr,
                                         .weight_scales = d_sw.ptr,
                                         .activation_scales = d_sx.ptr};
            const CublasLtOperands op_c1{.m = half_m,
                                         .weight = d_w.ptr,
                                         .activation = d_x.ptr + half_act_bytes,
                                         .output = d_split.ptr + half_out_bytes,
                                         .weight_scales = d_sw.ptr,
                                         .activation_scales = sx_c1};
            ASSERT_EQ(executor_.execute(pipeline_, key, op_full, stream_.handle), WARP_OK);
            ASSERT_EQ(executor_.execute(pipeline_, key, op_c0, stream_.handle), WARP_OK);
            ASSERT_EQ(executor_.execute(pipeline_, key, op_c1, stream_.handle), WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);

            std::vector<std::byte> h_full(total_bytes);
            std::vector<std::byte> h_split(total_bytes);
            d_full.download(h_full.data(), total_bytes);
            d_split.download(h_split.data(), total_bytes);
            EXPECT_EQ(std::memcmp(h_full.data(), h_split.data(), total_bytes), 0);
        };

        verify_split(kFullM, 256ULL);
        if (c.test_128_split) {
            verify_split(128ULL, 64ULL);
        }
    }
}

TEST_F(CublasLtExecutorGpuTest, NegativeGuardsAlignmentAndCaptureRejection) {
    constexpr uint64_t kN = 128ULL;
    constexpr uint64_t kK = 128ULL;
    const CublasLtAlgoKey prepared_key = make_key(CublasLtPrecision::BF16, kN, kK);
    const CublasLtAlgoKey uncached_key = make_key(CublasLtPrecision::BF16, 256ULL, kK);
    ASSERT_EQ(executor_.prepare_one(pipeline_, {.key = prepared_key}, stream_.handle), WARP_OK);

    GpuBuf d_w(kN * kK * 2U + 256U);
    GpuBuf d_x(8U * kK * 2U + 256U);
    GpuBuf d_out(8U * kN * 2U + 256U);
    d_out.fill(0xA5);

    const CublasLtOperands misaligned_ops{
        .m = 1ULL, .weight = d_w.ptr + 16U, .activation = d_x.ptr, .output = d_out.ptr};
    EXPECT_EQ(executor_.execute(pipeline_, prepared_key, misaligned_ops, stream_.handle),
              WARP_ERR_INVALID_ARG);
    std::vector<uint8_t> sentinel_check(kN * 2U, 0U);
    d_out.download(sentinel_check.data(), sentinel_check.size());
    for (const uint8_t b : sentinel_check) {
        EXPECT_EQ(b, 0xA5U);
    }

    const CublasLtOperands valid_ops{
        .m = 1ULL, .weight = d_w.ptr, .activation = d_x.ptr, .output = d_out.ptr};
    EXPECT_EQ(executor_.execute(pipeline_, uncached_key, valid_ops, stream_.handle),
              WARP_ERR_INVALID_ARG);

    // Session ownership guard: executor bound to a distinct session rejects foreign pipeline.
    const CublasLtSession other_session;
    ASSERT_TRUE(other_session.available());
    CublasLtExecutor other_executor(other_session);
    EXPECT_EQ(other_executor.prepare_one(pipeline_, {.key = prepared_key}, stream_.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(other_executor.execute(pipeline_, prepared_key, valid_ops, stream_.handle),
              WARP_ERR_INVALID_ARG);

    ASSERT_EQ(cudaStreamBeginCapture(stream_.handle, cudaStreamCaptureModeThreadLocal),
              cudaSuccess);
    EXPECT_EQ(executor_.execute(pipeline_, uncached_key, valid_ops, stream_.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(executor_.prepare_one(pipeline_, {.key = uncached_key}, stream_.handle),
              WARP_ERR_INVALID_ARG);
    cudaGraph_t graph = nullptr;
    ASSERT_EQ(cudaStreamEndCapture(stream_.handle, &graph), cudaSuccess);
    if (graph != nullptr) {
        ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
    }
}

TEST_F(CublasLtExecutorGpuTest, PreparedCudaGraphReplayMatchesEagerBitExact) {
    constexpr uint64_t kN = 128ULL;
    constexpr uint64_t kK = 256ULL;
    const CublasLtAlgoKey bf16_key = make_key(CublasLtPrecision::BF16, kN, kK);
    const CublasLtAlgoKey mxfp8_key = make_key(CublasLtPrecision::MXFP8, kN, kK,
                                               CublasLtRegime::Decode, CublasLtOutputDtype::FP32);
    const std::array<CublasLtPrepareSpec, 2U> specs = {{{.key = bf16_key}, {.key = mxfp8_key}}};
    ASSERT_EQ(executor_.prepare(pipeline_, specs, stream_.handle), WARP_OK);

    GpuBuf d_w_bf16(kN * kK * 2U);
    GpuBuf d_x_bf16(4U * kK * 2U);
    GpuBuf d_w_mx(kN * kK);
    GpuBuf d_x_mx(4U * kK);
    GpuBuf d_sw_mx(cublaslt_mxfp8_scale_bytes(kN, kK));
    GpuBuf d_sx_mx(cublaslt_mxfp8_scale_bytes(4U, kK));
    GpuBuf d_out_b1(kN * 2U);
    GpuBuf d_out_b4(4U * kN * 2U);
    GpuBuf d_out_mx(4U * kN * sizeof(float));

    d_w_bf16.fill(0x3C);
    d_x_bf16.fill(0x3D);
    d_w_mx.fill(0x3A);
    d_x_mx.fill(0x3B);
    d_sw_mx.fill(0x7F);
    d_sx_mx.fill(0x7F);

    const auto run_seq = [&]() {
        ASSERT_EQ(executor_.execute(pipeline_, bf16_key,
                                    {.m = 1ULL,
                                     .weight = d_w_bf16.ptr,
                                     .activation = d_x_bf16.ptr,
                                     .output = d_out_b1.ptr},
                                    stream_.handle),
                  WARP_OK);
        ASSERT_EQ(executor_.execute(pipeline_, bf16_key,
                                    {.m = 4ULL,
                                     .weight = d_w_bf16.ptr,
                                     .activation = d_x_bf16.ptr,
                                     .output = d_out_b4.ptr},
                                    stream_.handle),
                  WARP_OK);
        ASSERT_EQ(executor_.execute(pipeline_, mxfp8_key,
                                    {.m = 4ULL,
                                     .weight = d_w_mx.ptr,
                                     .activation = d_x_mx.ptr,
                                     .output = d_out_mx.ptr,
                                     .weight_scales = d_sw_mx.ptr,
                                     .activation_scales = d_sx_mx.ptr},
                                    stream_.handle),
                  WARP_OK);
    };

    d_out_b1.fill_async(0xA5, d_out_b1.bytes, stream_.handle);
    d_out_b4.fill_async(0xA5, d_out_b4.bytes, stream_.handle);
    d_out_mx.fill_async(0xA5, d_out_mx.bytes, stream_.handle);
    run_seq();
    ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);

    std::vector<std::byte> eager_b1(d_out_b1.bytes);
    std::vector<std::byte> eager_b4(d_out_b4.bytes);
    std::vector<std::byte> eager_mx(d_out_mx.bytes);
    d_out_b1.download(eager_b1.data(), eager_b1.size());
    d_out_b4.download(eager_b4.data(), eager_b4.size());
    d_out_mx.download(eager_mx.data(), eager_mx.size());

    ASSERT_EQ(cudaStreamBeginCapture(stream_.handle, cudaStreamCaptureModeThreadLocal),
              cudaSuccess);
    run_seq();
    cudaGraph_t graph = nullptr;
    ASSERT_EQ(cudaStreamEndCapture(stream_.handle, &graph), cudaSuccess);
    ASSERT_NE(graph, nullptr);
    cudaGraphExec_t graph_exec = nullptr;
    ASSERT_EQ(cudaGraphInstantiate(&graph_exec, graph, 0ULL), cudaSuccess);

    d_out_b1.fill_async(0x5A, d_out_b1.bytes, stream_.handle);
    d_out_b4.fill_async(0x5A, d_out_b4.bytes, stream_.handle);
    d_out_mx.fill_async(0x5A, d_out_mx.bytes, stream_.handle);
    ASSERT_EQ(cudaGraphLaunch(graph_exec, stream_.handle), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);

    std::vector<std::byte> graph_b1(d_out_b1.bytes);
    std::vector<std::byte> graph_b4(d_out_b4.bytes);
    std::vector<std::byte> graph_mx(d_out_mx.bytes);
    d_out_b1.download(graph_b1.data(), graph_b1.size());
    d_out_b4.download(graph_b4.data(), graph_b4.size());
    d_out_mx.download(graph_mx.data(), graph_mx.size());

    EXPECT_EQ(std::memcmp(eager_b1.data(), graph_b1.data(), eager_b1.size()), 0);
    EXPECT_EQ(std::memcmp(eager_b4.data(), graph_b4.data(), eager_b4.size()), 0);
    EXPECT_EQ(std::memcmp(eager_mx.data(), graph_mx.data(), eager_mx.size()), 0);

    ASSERT_EQ(cudaGraphExecDestroy(graph_exec), cudaSuccess);
    ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
}

TEST_F(CublasLtExecutorGpuTest, PdlScopeFirstPlainResetAndDualPipelines) {
    constexpr uint64_t kN = 128ULL;
    constexpr uint64_t kK = 256ULL;
    const CublasLtAlgoKey key = make_key(CublasLtPrecision::BF16, kN, kK);
    ASSERT_EQ(executor_.prepare_one(pipeline_, {.key = key}, stream_.handle), WARP_OK);

    GpuBuf d_w(kN * kK * 2U);
    GpuBuf d_x(4U * kK * 2U);
    GpuBuf d_out1(4U * kN * 2U);
    GpuBuf d_out2(4U * kN * 2U);
    d_w.fill(0x3C);
    d_x.fill(0x3D);

    {
        const PdlScope scope;
        EXPECT_FALSE(pdl_consume_launch_flag());
        EXPECT_TRUE(pdl_consume_launch_flag());
        EXPECT_FALSE(pdl_thread_state().first_plain);

        ASSERT_EQ(executor_.execute(
                      pipeline_, key,
                      {.m = 4ULL, .weight = d_w.ptr, .activation = d_x.ptr, .output = d_out1.ptr},
                      stream_.handle),
                  WARP_OK);

        EXPECT_TRUE(pdl_thread_state().first_plain);
        EXPECT_FALSE(pdl_consume_launch_flag());
        EXPECT_TRUE(pdl_consume_launch_flag());
    }

    GpuBuf ws2(kWorkspaceBytes);
    GpuStream stream2;
    CublasLtPipelineState pipeline2;
    ASSERT_EQ(pipeline2.init(CublasLtSession::shared(), ws2.ptr, ws2.bytes), WARP_OK);
    d_out2.fill_async(0x5A, d_out2.bytes, stream2.handle);
    ASSERT_EQ(executor_.execute(
                  pipeline2, key,
                  {.m = 4ULL, .weight = d_w.ptr, .activation = d_x.ptr, .output = d_out2.ptr},
                  stream2.handle),
              WARP_OK);
    ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream2.handle), cudaSuccess);

    std::vector<std::byte> h1(d_out1.bytes);
    std::vector<std::byte> h2(d_out2.bytes);
    d_out1.download(h1.data(), h1.size());
    d_out2.download(h2.data(), h2.size());
    EXPECT_EQ(std::memcmp(h1.data(), h2.data(), h1.size()), 0);
}

TEST_F(CublasLtExecutorGpuTest, Nvfp4OracleAndDevicePointerMode) {
    constexpr uint64_t kM = 8ULL;
    constexpr uint64_t kN = 256ULL;
    constexpr uint64_t kK = 256ULL;
    constexpr uint64_t kGroups = kK / kCublasLtNvfp4GroupSize;
    constexpr float kGlobalScaleW = 0.375F;
    constexpr float kGlobalScaleA = 1.5F;
    constexpr float kAlphaVal = kGlobalScaleW * kGlobalScaleA;
    constexpr float kBetaVal = 0.0F;

    uint32_t rng = 0xDEADBEEFU;
    std::vector<uint8_t> h_w(cublaslt_ab_matrix_bytes(CublasLtPrecision::NVFP4, kN, kK));
    std::vector<uint8_t> h_x(cublaslt_ab_matrix_bytes(CublasLtPrecision::NVFP4, kM, kK));
    for (uint8_t& b : h_w) {
        b = static_cast<uint8_t>(next_rng(rng) & 0xFFU);
    }
    for (uint8_t& b : h_x) {
        b = static_cast<uint8_t>(next_rng(rng) & 0xFFU);
    }

    const auto make_scales = [&](uint64_t rows, std::vector<uint8_t>& raw,
                                 std::vector<uint8_t>& swz) {
        raw.resize(static_cast<size_t>(rows * kGroups));
        swz.assign(cublaslt_nvfp4_scale_bytes(rows, kK), 0x00U);
        for (uint64_t r = 0ULL; r < rows; ++r) {
            for (uint64_t g = 0ULL; g < kGroups; ++g) {
                uint8_t code = static_cast<uint8_t>(0x30U + (next_rng(rng) % 15U));
                if (r == 0ULL && g == 0ULL) {
                    code = 0x00U;
                } else if (r == 0ULL && g == 1ULL) {
                    code = 0x04U;
                }
                raw[static_cast<size_t>(r * kGroups + g)] = code;
                swz[cublaslt_nvfp4_scale_index(r, g, kK)] = code;
            }
        }
    };
    std::vector<uint8_t> raw_sw;
    std::vector<uint8_t> raw_sx;
    std::vector<uint8_t> sw_swz;
    std::vector<uint8_t> sx_swz;
    make_scales(kN, raw_sw, sw_swz);
    make_scales(kM, raw_sx, sx_swz);

    std::vector<double> ref(static_cast<size_t>(kM * kN), 0.0);
    std::vector<double> abs_sum(static_cast<size_t>(kM * kN), 0.0);
    const double alpha_d = static_cast<double>(kAlphaVal);
    for (uint64_t m = 0ULL; m < kM; ++m) {
        for (uint64_t n = 0ULL; n < kN; ++n) {
            double acc = 0.0;
            double asum = 0.0;
            for (uint64_t g = 0ULL; g < kGroups; ++g) {
                const double s = decode_ue4m3(raw_sx[static_cast<size_t>(m * kGroups + g)]) *
                                 decode_ue4m3(raw_sw[static_cast<size_t>(n * kGroups + g)]) *
                                 alpha_d;
                for (uint64_t t = 0ULL; t < kCublasLtNvfp4GroupSize; ++t) {
                    const uint64_t k = g * kCublasLtNvfp4GroupSize + t;
                    const double prod = unpack_e2m1(h_x, m, k, kK) * unpack_e2m1(h_w, n, k, kK) * s;
                    acc += prod;
                    asum += std::fabs(prod);
                }
            }
            ref[static_cast<size_t>(m * kN + n)] = acc;
            abs_sum[static_cast<size_t>(m * kN + n)] = asum;
        }
    }

    const size_t row_x_bytes = cublaslt_ab_matrix_bytes(CublasLtPrecision::NVFP4, 1ULL, kK);
    GpuBuf d_w(h_w.size());
    GpuBuf d_x(h_x.size());
    GpuBuf d_x1(row_x_bytes);
    GpuBuf d_sw(sw_swz.size());
    GpuBuf d_sx(sx_swz.size());
    GpuBuf d_sx1(cublaslt_nvfp4_scale_bytes(1ULL, kK));
    GpuBuf d_out8(static_cast<size_t>(kM * kN) * sizeof(float));
    GpuBuf d_out1(static_cast<size_t>(kN) * sizeof(float));
    GpuBuf d_alpha(sizeof(float));
    GpuBuf d_beta(sizeof(float));
    d_w.upload(h_w.data(), d_w.bytes);
    d_x.upload(h_x.data(), d_x.bytes);
    d_sw.upload(sw_swz.data(), d_sw.bytes);
    d_sx.upload(sx_swz.data(), d_sx.bytes);
    d_alpha.upload(&kAlphaVal, sizeof(kAlphaVal));
    d_beta.upload(&kBetaVal, sizeof(kBetaVal));

    struct Mode {
        CublasLtPointerMode ptr_mode;
        CublasLtOutputDtype out_dtype;
    };
    const std::array<Mode, 4U> modes = {{
        {CublasLtPointerMode::Host, CublasLtOutputDtype::BF16},
        {CublasLtPointerMode::Device, CublasLtOutputDtype::BF16},
        {CublasLtPointerMode::Host, CublasLtOutputDtype::FP32},
        {CublasLtPointerMode::Device, CublasLtOutputDtype::FP32},
    }};
    const double gemm_eps = std::ldexp(1.0, -16);

    for (const Mode& mode : modes) {
        SCOPED_TRACE(::testing::Message() << "ptr_mode=" << static_cast<int>(mode.ptr_mode)
                                          << " out_dtype=" << static_cast<int>(mode.out_dtype));
        const CublasLtAlgoKey key =
            make_key(CublasLtPrecision::NVFP4, kN, kK, CublasLtRegime::Decode, mode.out_dtype,
                     CublasLtOutputLayout::RowMajor, mode.ptr_mode);
        ASSERT_EQ(executor_.prepare_one(
                      pipeline_,
                      {.key = key, .weight_sample = d_w.ptr, .weight_scale_sample = d_sw.ptr},
                      stream_.handle),
                  WARP_OK);

        const auto cached = executor_.cache().find(key);
        ASSERT_TRUE(cached.has_value());
        EXPECT_TRUE(is_deterministic_cublaslt_config(key.regime, cached->reduction_scheme,
                                                     cached->splitk_num));

        const size_t elem_bytes =
            (mode.out_dtype == CublasLtOutputDtype::BF16) ? sizeof(__nv_bfloat16) : sizeof(float);
        const size_t full_bytes = static_cast<size_t>(kM * kN) * elem_bytes;
        const size_t row_bytes = static_cast<size_t>(kN) * elem_bytes;
        const bool is_dev = (mode.ptr_mode == CublasLtPointerMode::Device);

        d_out8.fill_async(0xA5, full_bytes, stream_.handle);
        const CublasLtOperands ops8{
            .m = kM,
            .weight = d_w.ptr,
            .activation = d_x.ptr,
            .output = d_out8.ptr,
            .weight_scales = d_sw.ptr,
            .activation_scales = d_sx.ptr,
            .alpha = is_dev ? 1.0F : kAlphaVal,
            .beta = 0.0F,
            .alpha_dev = is_dev ? reinterpret_cast<const float*>(d_alpha.ptr) : nullptr,
            .beta_dev = is_dev ? reinterpret_cast<const float*>(d_beta.ptr) : nullptr,
        };
        ASSERT_EQ(executor_.execute(pipeline_, key, ops8, stream_.handle), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);

        std::vector<std::byte> raw_out8(full_bytes);
        d_out8.download(raw_out8.data(), full_bytes);
        for (size_t idx = 0U; idx < static_cast<size_t>(kM * kN); ++idx) {
            double got = 0.0;
            if (mode.out_dtype == CublasLtOutputDtype::BF16) {
                __nv_bfloat16 val{};
                std::memcpy(&val, raw_out8.data() + idx * sizeof(__nv_bfloat16), sizeof(val));
                got = static_cast<double>(__bfloat162float(val));
            } else {
                float val = 0.0F;
                std::memcpy(&val, raw_out8.data() + idx * sizeof(float), sizeof(val));
                got = static_cast<double>(val);
            }
            const double target = (mode.out_dtype == CublasLtOutputDtype::BF16)
                                      ? round_bf16_double(ref[idx])
                                      : ref[idx];
            const double bound =
                ((mode.out_dtype == CublasLtOutputDtype::BF16) ? bf16_ulp(ref[idx]) : 0.0) +
                gemm_eps * abs_sum[idx];
            EXPECT_LE(std::fabs(got - target), bound);
        }

        // Decode invariance: M = 1 matches row r of M = 8 bit-for-bit.
        std::vector<std::byte> raw_out1(row_bytes);
        for (uint64_t r = 0ULL; r < kM; ++r) {
            d_x1.upload(h_x.data() + static_cast<size_t>(r) * row_x_bytes, row_x_bytes);
            std::vector<uint8_t> sx1(d_sx1.bytes, 0x00U);
            for (uint64_t g = 0ULL; g < kGroups; ++g) {
                sx1[cublaslt_nvfp4_scale_index(0ULL, g, kK)] =
                    raw_sx[static_cast<size_t>(r * kGroups + g)];
            }
            d_sx1.upload(sx1.data(), sx1.size());
            d_out1.fill_async(0x5A, row_bytes, stream_.handle);
            const CublasLtOperands ops1{
                .m = 1ULL,
                .weight = d_w.ptr,
                .activation = d_x1.ptr,
                .output = d_out1.ptr,
                .weight_scales = d_sw.ptr,
                .activation_scales = d_sx1.ptr,
                .alpha = is_dev ? 1.0F : kAlphaVal,
                .beta = 0.0F,
                .alpha_dev = is_dev ? reinterpret_cast<const float*>(d_alpha.ptr) : nullptr,
                .beta_dev = is_dev ? reinterpret_cast<const float*>(d_beta.ptr) : nullptr,
            };
            ASSERT_EQ(executor_.execute(pipeline_, key, ops1, stream_.handle), WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);
            d_out1.download(raw_out1.data(), row_bytes);
            EXPECT_EQ(std::memcmp(raw_out1.data(),
                                  raw_out8.data() + static_cast<size_t>(r) * row_bytes, row_bytes),
                      0)
                << "NVFP4 decode invariance mismatch at row " << r;
        }

        // Anti-no-op check: updating device alpha scales output dynamically without re-prepare.
        if (is_dev && mode.out_dtype == CublasLtOutputDtype::FP32) {
            const float doubled_alpha = 2.0F * kAlphaVal;
            d_alpha.upload(&doubled_alpha, sizeof(doubled_alpha));
            d_out8.fill_async(0x33, full_bytes, stream_.handle);
            ASSERT_EQ(executor_.execute(pipeline_, key, ops8, stream_.handle), WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);
            std::vector<float> doubled_out(static_cast<size_t>(kM * kN));
            d_out8.download(doubled_out.data(), full_bytes);
            EXPECT_NE(std::memcmp(doubled_out.data(), raw_out8.data(), full_bytes), 0);
            for (size_t idx = 0U; idx < doubled_out.size(); ++idx) {
                EXPECT_LE(std::fabs(static_cast<double>(doubled_out[idx]) - (2.0 * ref[idx])),
                          gemm_eps * (2.0 * abs_sum[idx]));
            }
            d_alpha.upload(&kAlphaVal, sizeof(kAlphaVal));
        }
    }

    // Prefill chunk invariance: M = 512 vs 256 + 256 in NVFP4 Device pointer mode.
    constexpr uint64_t kFullM = 512ULL;
    constexpr uint64_t kHalfM = 256ULL;
    const CublasLtAlgoKey prefill_key = make_key(
        CublasLtPrecision::NVFP4, kN, kK, CublasLtRegime::Prefill, CublasLtOutputDtype::BF16,
        CublasLtOutputLayout::RowMajor, CublasLtPointerMode::Device);
    ASSERT_EQ(executor_.prepare_one(
                  pipeline_,
                  {.key = prefill_key, .weight_sample = d_w.ptr, .weight_scale_sample = d_sw.ptr},
                  stream_.handle),
              WARP_OK);
    const auto prefill_cached = executor_.cache().find(prefill_key);
    ASSERT_TRUE(prefill_cached.has_value());
    EXPECT_EQ(prefill_cached->reduction_scheme,
              static_cast<uint32_t>(CUBLASLT_REDUCTION_SCHEME_NONE));
    EXPECT_LE(prefill_cached->splitk_num, 1);

    std::vector<uint8_t> h_xp(cublaslt_ab_matrix_bytes(CublasLtPrecision::NVFP4, kFullM, kK));
    for (uint8_t& b : h_xp) {
        b = static_cast<uint8_t>(next_rng(rng) & 0xFFU);
    }
    std::vector<uint8_t> raw_sxp;
    std::vector<uint8_t> sxp_swz;
    make_scales(kFullM, raw_sxp, sxp_swz);

    GpuBuf d_xp(h_xp.size());
    GpuBuf d_sxp(sxp_swz.size());
    GpuBuf d_full(static_cast<size_t>(kFullM * kN) * sizeof(__nv_bfloat16));
    GpuBuf d_split(static_cast<size_t>(kFullM * kN) * sizeof(__nv_bfloat16));
    d_xp.upload(h_xp.data(), d_xp.bytes);
    d_sxp.upload(sxp_swz.data(), d_sxp.bytes);
    d_full.fill_async(0xA5, d_full.bytes, stream_.handle);
    d_split.fill_async(0x5A, d_split.bytes, stream_.handle);

    const size_t half_act_bytes = cublaslt_ab_matrix_bytes(CublasLtPrecision::NVFP4, kHalfM, kK);
    const size_t half_out_bytes = static_cast<size_t>(kHalfM * kN) * sizeof(__nv_bfloat16);
    const std::byte* const sxp_c1 = d_sxp.ptr + cublaslt_nvfp4_scale_bytes(kHalfM, kK);
    const auto* const alpha_dev = reinterpret_cast<const float*>(d_alpha.ptr);
    const auto* const beta_dev = reinterpret_cast<const float*>(d_beta.ptr);

    ASSERT_EQ(executor_.execute(pipeline_, prefill_key,
                                {.m = kFullM,
                                 .weight = d_w.ptr,
                                 .activation = d_xp.ptr,
                                 .output = d_full.ptr,
                                 .weight_scales = d_sw.ptr,
                                 .activation_scales = d_sxp.ptr,
                                 .alpha_dev = alpha_dev,
                                 .beta_dev = beta_dev},
                                stream_.handle),
              WARP_OK);
    ASSERT_EQ(executor_.execute(pipeline_, prefill_key,
                                {.m = kHalfM,
                                 .weight = d_w.ptr,
                                 .activation = d_xp.ptr,
                                 .output = d_split.ptr,
                                 .weight_scales = d_sw.ptr,
                                 .activation_scales = d_sxp.ptr,
                                 .alpha_dev = alpha_dev,
                                 .beta_dev = beta_dev},
                                stream_.handle),
              WARP_OK);
    ASSERT_EQ(executor_.execute(pipeline_, prefill_key,
                                {.m = kHalfM,
                                 .weight = d_w.ptr,
                                 .activation = d_xp.ptr + half_act_bytes,
                                 .output = d_split.ptr + half_out_bytes,
                                 .weight_scales = d_sw.ptr,
                                 .activation_scales = sxp_c1,
                                 .alpha_dev = alpha_dev,
                                 .beta_dev = beta_dev},
                                stream_.handle),
              WARP_OK);
    ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);

    std::vector<std::byte> h_full(d_full.bytes);
    std::vector<std::byte> h_split(d_split.bytes);
    d_full.download(h_full.data(), h_full.size());
    d_split.download(h_split.data(), h_split.size());
    EXPECT_EQ(std::memcmp(h_full.data(), h_split.data(), h_full.size()), 0);
}

TEST_F(CublasLtExecutorGpuTest, Fp8PerTensorDevicePointerMode) {
    constexpr uint64_t kM = 8ULL;
    constexpr uint64_t kN = 128ULL;
    constexpr uint64_t kK = 256ULL;

    uint32_t rng = 0x13579BDFU;
    std::vector<__nv_fp8_e4m3> h_w(static_cast<size_t>(kN * kK));
    std::vector<__nv_fp8_e4m3> h_x(static_cast<size_t>(kM * kK));
    for (auto& v : h_w) {
        v = __nv_fp8_e4m3(rand_signed(rng, 1.5F));
    }
    for (auto& v : h_x) {
        v = __nv_fp8_e4m3(rand_signed(rng, 1.5F));
    }

    GpuBuf d_w(h_w.size());
    GpuBuf d_x(h_x.size());
    GpuBuf d_x1(static_cast<size_t>(kK));
    GpuBuf d_out8(static_cast<size_t>(kM * kN) * sizeof(__nv_bfloat16));
    GpuBuf d_out1(static_cast<size_t>(kN) * sizeof(__nv_bfloat16));
    GpuBuf d_sw(sizeof(float));
    GpuBuf d_sx(sizeof(float));
    GpuBuf d_alpha(sizeof(float));
    GpuBuf d_beta(sizeof(float));
    const float sw_val = 0.75F;
    const float sx_val = 1.25F;
    const float alpha_val = 0.5F;
    const float beta_val = 0.0F;
    d_w.upload(h_w.data(), d_w.bytes);
    d_x.upload(h_x.data(), d_x.bytes);
    d_sw.upload(&sw_val, sizeof(sw_val));
    d_sx.upload(&sx_val, sizeof(sx_val));
    d_alpha.upload(&alpha_val, sizeof(alpha_val));
    d_beta.upload(&beta_val, sizeof(beta_val));

    const CublasLtAlgoKey key =
        make_key(CublasLtPrecision::FP8, kN, kK, CublasLtRegime::Decode, CublasLtOutputDtype::BF16,
                 CublasLtOutputLayout::RowMajor, CublasLtPointerMode::Device);
    ASSERT_EQ(executor_.prepare_one(pipeline_, {.key = key}, stream_.handle), WARP_OK);

    const auto* const alpha_dev = reinterpret_cast<const float*>(d_alpha.ptr);
    const auto* const beta_dev = reinterpret_cast<const float*>(d_beta.ptr);
    const double gemm_eps = std::ldexp(1.0, -16);

    for (const bool scaled : {true, false}) {
        const double total_scale = static_cast<double>(alpha_val) *
                                   (scaled ? (static_cast<double>(sw_val) * sx_val) : 1.0);
        d_out8.fill_async(0xA5, d_out8.bytes, stream_.handle);
        const CublasLtOperands ops8{
            .m = kM,
            .weight = d_w.ptr,
            .activation = d_x.ptr,
            .output = d_out8.ptr,
            .weight_scales = scaled ? d_sw.ptr : nullptr,
            .activation_scales = scaled ? d_sx.ptr : nullptr,
            .alpha_dev = alpha_dev,
            .beta_dev = beta_dev,
        };
        ASSERT_EQ(executor_.execute(pipeline_, key, ops8, stream_.handle), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);

        std::vector<__nv_bfloat16> h_out8(static_cast<size_t>(kM * kN));
        d_out8.download(h_out8.data(), d_out8.bytes);
        for (uint64_t m = 0ULL; m < kM; ++m) {
            for (uint64_t n = 0ULL; n < kN; ++n) {
                double acc = 0.0;
                double asum = 0.0;
                for (uint64_t k = 0ULL; k < kK; ++k) {
                    const double xv = static_cast<double>(static_cast<float>(h_x[m * kK + k]));
                    const double wv = static_cast<double>(static_cast<float>(h_w[n * kK + k]));
                    acc += xv * wv;
                    asum += std::fabs(xv * wv);
                }
                const double y_ref = acc * total_scale;
                const double got = static_cast<double>(__bfloat162float(h_out8[m * kN + n]));
                EXPECT_LE(std::fabs(got - round_bf16_double(y_ref)),
                          bf16_ulp(y_ref) + gemm_eps * (asum * total_scale));
            }
        }

        if (scaled) {
            std::vector<__nv_bfloat16> h_out1(static_cast<size_t>(kN));
            for (uint64_t r = 0ULL; r < kM; ++r) {
                d_x1.upload(h_x.data() + r * kK, static_cast<size_t>(kK));
                d_out1.fill_async(0x5A, d_out1.bytes, stream_.handle);
                const CublasLtOperands ops1{
                    .m = 1ULL,
                    .weight = d_w.ptr,
                    .activation = d_x1.ptr,
                    .output = d_out1.ptr,
                    .weight_scales = d_sw.ptr,
                    .activation_scales = d_sx.ptr,
                    .alpha_dev = alpha_dev,
                    .beta_dev = beta_dev,
                };
                ASSERT_EQ(executor_.execute(pipeline_, key, ops1, stream_.handle), WARP_OK);
                ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);
                d_out1.download(h_out1.data(), d_out1.bytes);
                EXPECT_EQ(std::memcmp(h_out1.data(), h_out8.data() + r * kN,
                                      static_cast<size_t>(kN) * sizeof(__nv_bfloat16)),
                          0);
            }
        }
    }
}

TEST_F(CublasLtExecutorGpuTest, NegativeGuardsDevicePointerModeAndNvfp4) {
    constexpr uint64_t kN = 128ULL;
    constexpr uint64_t kK = 128ULL;
    const CublasLtAlgoKey dev_key = make_key(
        CublasLtPrecision::NVFP4, kN, kK, CublasLtRegime::Decode, CublasLtOutputDtype::BF16,
        CublasLtOutputLayout::RowMajor, CublasLtPointerMode::Device);
    const CublasLtAlgoKey host_key = make_key(
        CublasLtPrecision::NVFP4, kN, kK, CublasLtRegime::Decode, CublasLtOutputDtype::BF16,
        CublasLtOutputLayout::RowMajor, CublasLtPointerMode::Host);
    const CublasLtAlgoKey uncached_dev_key = make_key(
        CublasLtPrecision::NVFP4, 256ULL, kK, CublasLtRegime::Decode, CublasLtOutputDtype::BF16,
        CublasLtOutputLayout::RowMajor, CublasLtPointerMode::Device);
    const CublasLtAlgoKey bad_k_key = make_key(
        CublasLtPrecision::NVFP4, kN, 48ULL, CublasLtRegime::Decode, CublasLtOutputDtype::BF16,
        CublasLtOutputLayout::RowMajor, CublasLtPointerMode::Device);

    EXPECT_EQ(executor_.prepare_one(pipeline_, {.key = bad_k_key}, stream_.handle),
              WARP_ERR_INVALID_ARG);
    ASSERT_EQ(executor_.prepare_one(pipeline_, {.key = dev_key}, stream_.handle), WARP_OK);
    ASSERT_EQ(executor_.prepare_one(pipeline_, {.key = host_key}, stream_.handle), WARP_OK);

    GpuBuf d_w(cublaslt_ab_matrix_bytes(CublasLtPrecision::NVFP4, kN, kK));
    GpuBuf d_x(cublaslt_ab_matrix_bytes(CublasLtPrecision::NVFP4, 1ULL, kK));
    GpuBuf d_sw(cublaslt_nvfp4_scale_bytes(kN, kK) + 256U);
    GpuBuf d_sx(cublaslt_nvfp4_scale_bytes(1ULL, kK));
    GpuBuf d_out(static_cast<size_t>(kN) * sizeof(__nv_bfloat16));
    GpuBuf d_scalars(16U);
    d_out.fill(0xA5);

    const auto* const alpha_dev = reinterpret_cast<const float*>(d_scalars.ptr);
    const auto* const beta_dev = reinterpret_cast<const float*>(d_scalars.ptr + 4U);
    const CublasLtOperands base_dev{
        .m = 1ULL,
        .weight = d_w.ptr,
        .activation = d_x.ptr,
        .output = d_out.ptr,
        .weight_scales = d_sw.ptr,
        .activation_scales = d_sx.ptr,
        .alpha_dev = alpha_dev,
        .beta_dev = beta_dev,
    };

    const auto expect_rejected_no_write = [&](const CublasLtAlgoKey& key,
                                              const CublasLtOperands& bad_ops) {
        EXPECT_EQ(executor_.execute(pipeline_, key, bad_ops, stream_.handle), WARP_ERR_INVALID_ARG);
        std::vector<uint8_t> check(d_out.bytes, 0U);
        d_out.download(check.data(), check.size());
        for (const uint8_t b : check) {
            EXPECT_EQ(b, 0xA5U);
        }
    };

    auto null_alpha = base_dev;
    null_alpha.alpha_dev = nullptr;
    expect_rejected_no_write(dev_key, null_alpha);

    auto null_beta = base_dev;
    null_beta.beta_dev = nullptr;
    expect_rejected_no_write(dev_key, null_beta);

    auto misaligned_alpha = base_dev;
    misaligned_alpha.alpha_dev = reinterpret_cast<const float*>(d_scalars.ptr + 1U);
    expect_rejected_no_write(dev_key, misaligned_alpha);

    auto misaligned_beta = base_dev;
    misaligned_beta.beta_dev = reinterpret_cast<const float*>(d_scalars.ptr + 2U);
    expect_rejected_no_write(dev_key, misaligned_beta);

    auto null_sw = base_dev;
    null_sw.weight_scales = nullptr;
    expect_rejected_no_write(dev_key, null_sw);

    auto misaligned_sw = base_dev;
    misaligned_sw.weight_scales = d_sw.ptr + 16U;
    expect_rejected_no_write(dev_key, misaligned_sw);

    // Host mode rejects device alpha/beta pointers.
    expect_rejected_no_write(host_key, base_dev);

    // Un-prepared Device-mode NVFP4 key rejected inside CUDA Graph capture.
    ASSERT_EQ(cudaStreamBeginCapture(stream_.handle, cudaStreamCaptureModeThreadLocal),
              cudaSuccess);
    EXPECT_EQ(executor_.execute(pipeline_, uncached_dev_key, base_dev, stream_.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(executor_.prepare_one(pipeline_, {.key = uncached_dev_key}, stream_.handle),
              WARP_ERR_INVALID_ARG);
    cudaGraph_t graph = nullptr;
    ASSERT_EQ(cudaStreamEndCapture(stream_.handle, &graph), cudaSuccess);
    if (graph != nullptr) {
        ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
    }
}

TEST_F(CublasLtExecutorGpuTest, PreparedCudaGraphReplayDevicePointerModeMatchesEagerBitExact) {
    constexpr uint64_t kN = 128ULL;
    constexpr uint64_t kK = 256ULL;
    const CublasLtAlgoKey nvfp4_key = make_key(
        CublasLtPrecision::NVFP4, kN, kK, CublasLtRegime::Decode, CublasLtOutputDtype::BF16,
        CublasLtOutputLayout::RowMajor, CublasLtPointerMode::Device);
    const CublasLtAlgoKey fp8_key =
        make_key(CublasLtPrecision::FP8, kN, kK, CublasLtRegime::Decode, CublasLtOutputDtype::BF16,
                 CublasLtOutputLayout::RowMajor, CublasLtPointerMode::Device);
    const std::array<CublasLtPrepareSpec, 2U> specs = {{{.key = nvfp4_key}, {.key = fp8_key}}};
    ASSERT_EQ(executor_.prepare(pipeline_, specs, stream_.handle), WARP_OK);

    GpuBuf d_w_nv(cublaslt_ab_matrix_bytes(CublasLtPrecision::NVFP4, kN, kK));
    GpuBuf d_x_nv(cublaslt_ab_matrix_bytes(CublasLtPrecision::NVFP4, 4ULL, kK));
    GpuBuf d_sw_nv(cublaslt_nvfp4_scale_bytes(kN, kK));
    GpuBuf d_sx_nv(cublaslt_nvfp4_scale_bytes(4ULL, kK));
    GpuBuf d_w_fp8(cublaslt_ab_matrix_bytes(CublasLtPrecision::FP8, kN, kK));
    GpuBuf d_x_fp8(cublaslt_ab_matrix_bytes(CublasLtPrecision::FP8, 4ULL, kK));
    GpuBuf d_sw_fp8(sizeof(float));
    GpuBuf d_sx_fp8(sizeof(float));
    GpuBuf d_out_nv1(static_cast<size_t>(kN) * sizeof(__nv_bfloat16));
    GpuBuf d_out_nv4(static_cast<size_t>(4ULL * kN) * sizeof(__nv_bfloat16));
    GpuBuf d_out_fp8(static_cast<size_t>(4ULL * kN) * sizeof(__nv_bfloat16));
    GpuBuf d_alpha(sizeof(float));
    GpuBuf d_beta(sizeof(float));

    d_w_nv.fill(0x23);
    d_x_nv.fill(0x41);
    d_sw_nv.fill(0x38);
    d_sx_nv.fill(0x38);
    d_w_fp8.fill(0x3A);
    d_x_fp8.fill(0x3B);
    const float unit_scale = 1.0F;
    const float alpha_first = 0.5625F;
    const float alpha_second = 1.125F;
    const float beta_zero = 0.0F;
    d_sw_fp8.upload(&unit_scale, sizeof(unit_scale));
    d_sx_fp8.upload(&unit_scale, sizeof(unit_scale));
    d_alpha.upload(&alpha_first, sizeof(alpha_first));
    d_beta.upload(&beta_zero, sizeof(beta_zero));

    const auto* const alpha_dev = reinterpret_cast<const float*>(d_alpha.ptr);
    const auto* const beta_dev = reinterpret_cast<const float*>(d_beta.ptr);

    const auto run_seq = [&]() {
        ASSERT_EQ(executor_.execute(pipeline_, nvfp4_key,
                                    {.m = 1ULL,
                                     .weight = d_w_nv.ptr,
                                     .activation = d_x_nv.ptr,
                                     .output = d_out_nv1.ptr,
                                     .weight_scales = d_sw_nv.ptr,
                                     .activation_scales = d_sx_nv.ptr,
                                     .alpha_dev = alpha_dev,
                                     .beta_dev = beta_dev},
                                    stream_.handle),
                  WARP_OK);
        ASSERT_EQ(executor_.execute(pipeline_, nvfp4_key,
                                    {.m = 4ULL,
                                     .weight = d_w_nv.ptr,
                                     .activation = d_x_nv.ptr,
                                     .output = d_out_nv4.ptr,
                                     .weight_scales = d_sw_nv.ptr,
                                     .activation_scales = d_sx_nv.ptr,
                                     .alpha_dev = alpha_dev,
                                     .beta_dev = beta_dev},
                                    stream_.handle),
                  WARP_OK);
        ASSERT_EQ(executor_.execute(pipeline_, fp8_key,
                                    {.m = 4ULL,
                                     .weight = d_w_fp8.ptr,
                                     .activation = d_x_fp8.ptr,
                                     .output = d_out_fp8.ptr,
                                     .weight_scales = d_sw_fp8.ptr,
                                     .activation_scales = d_sx_fp8.ptr,
                                     .alpha_dev = alpha_dev,
                                     .beta_dev = beta_dev},
                                    stream_.handle),
                  WARP_OK);
    };

    // PdlScope boundary check + eager reference with alpha_first.
    {
        const PdlScope scope;
        EXPECT_FALSE(pdl_consume_launch_flag());
        EXPECT_TRUE(pdl_consume_launch_flag());
        d_out_nv1.fill_async(0xA5, d_out_nv1.bytes, stream_.handle);
        d_out_nv4.fill_async(0xA5, d_out_nv4.bytes, stream_.handle);
        d_out_fp8.fill_async(0xA5, d_out_fp8.bytes, stream_.handle);
        run_seq();
        EXPECT_TRUE(pdl_thread_state().first_plain);
    }
    ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);

    std::vector<std::byte> eager_nv1(d_out_nv1.bytes);
    std::vector<std::byte> eager_nv4(d_out_nv4.bytes);
    std::vector<std::byte> eager_fp8(d_out_fp8.bytes);
    d_out_nv1.download(eager_nv1.data(), eager_nv1.size());
    d_out_nv4.download(eager_nv4.data(), eager_nv4.size());
    d_out_fp8.download(eager_fp8.data(), eager_fp8.size());

    ASSERT_EQ(cudaStreamBeginCapture(stream_.handle, cudaStreamCaptureModeThreadLocal),
              cudaSuccess);
    run_seq();
    cudaGraph_t graph = nullptr;
    ASSERT_EQ(cudaStreamEndCapture(stream_.handle, &graph), cudaSuccess);
    ASSERT_NE(graph, nullptr);
    cudaGraphExec_t graph_exec = nullptr;
    ASSERT_EQ(cudaGraphInstantiate(&graph_exec, graph, 0ULL), cudaSuccess);

    d_out_nv1.fill_async(0x5A, d_out_nv1.bytes, stream_.handle);
    d_out_nv4.fill_async(0x5A, d_out_nv4.bytes, stream_.handle);
    d_out_fp8.fill_async(0x5A, d_out_fp8.bytes, stream_.handle);
    ASSERT_EQ(cudaGraphLaunch(graph_exec, stream_.handle), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);

    std::vector<std::byte> graph_nv1(d_out_nv1.bytes);
    std::vector<std::byte> graph_nv4(d_out_nv4.bytes);
    std::vector<std::byte> graph_fp8(d_out_fp8.bytes);
    d_out_nv1.download(graph_nv1.data(), graph_nv1.size());
    d_out_nv4.download(graph_nv4.data(), graph_nv4.size());
    d_out_fp8.download(graph_fp8.data(), graph_fp8.size());

    EXPECT_EQ(std::memcmp(eager_nv1.data(), graph_nv1.data(), eager_nv1.size()), 0);
    EXPECT_EQ(std::memcmp(eager_nv4.data(), graph_nv4.data(), eager_nv4.size()), 0);
    EXPECT_EQ(std::memcmp(eager_fp8.data(), graph_fp8.data(), eager_fp8.size()), 0);

    // Mutate *d_alpha in place on GPU and replay the exact same graph without re-capture.
    d_alpha.upload(&alpha_second, sizeof(alpha_second));
    d_out_nv1.fill_async(0x33, d_out_nv1.bytes, stream_.handle);
    d_out_nv4.fill_async(0x33, d_out_nv4.bytes, stream_.handle);
    d_out_fp8.fill_async(0x33, d_out_fp8.bytes, stream_.handle);
    ASSERT_EQ(cudaGraphLaunch(graph_exec, stream_.handle), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);

    std::vector<std::byte> graph2_nv1(d_out_nv1.bytes);
    std::vector<std::byte> graph2_nv4(d_out_nv4.bytes);
    std::vector<std::byte> graph2_fp8(d_out_fp8.bytes);
    d_out_nv1.download(graph2_nv1.data(), graph2_nv1.size());
    d_out_nv4.download(graph2_nv4.data(), graph2_nv4.size());
    d_out_fp8.download(graph2_fp8.data(), graph2_fp8.size());

    d_out_nv1.fill_async(0x77, d_out_nv1.bytes, stream_.handle);
    d_out_nv4.fill_async(0x77, d_out_nv4.bytes, stream_.handle);
    d_out_fp8.fill_async(0x77, d_out_fp8.bytes, stream_.handle);
    run_seq();
    ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);

    std::vector<std::byte> eager2_nv1(d_out_nv1.bytes);
    std::vector<std::byte> eager2_nv4(d_out_nv4.bytes);
    std::vector<std::byte> eager2_fp8(d_out_fp8.bytes);
    d_out_nv1.download(eager2_nv1.data(), eager2_nv1.size());
    d_out_nv4.download(eager2_nv4.data(), eager2_nv4.size());
    d_out_fp8.download(eager2_fp8.data(), eager2_fp8.size());

    EXPECT_EQ(std::memcmp(eager2_nv1.data(), graph2_nv1.data(), eager2_nv1.size()), 0);
    EXPECT_EQ(std::memcmp(eager2_nv4.data(), graph2_nv4.data(), eager2_nv4.size()), 0);
    EXPECT_EQ(std::memcmp(eager2_fp8.data(), graph2_fp8.data(), eager2_fp8.size()), 0);
    EXPECT_NE(std::memcmp(eager_nv1.data(), graph2_nv1.data(), eager_nv1.size()), 0);
    EXPECT_NE(std::memcmp(eager_fp8.data(), graph2_fp8.data(), eager_fp8.size()), 0);

    ASSERT_EQ(cudaGraphExecDestroy(graph_exec), cudaSuccess);
    ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
}

TEST_F(CublasLtExecutorGpuTest, PrepareOneDeterministicAcrossRepeatedExecutors) {
    struct Case {
        const char* name;
        CublasLtAlgoKey key;
        uint64_t m;
    };
    const std::array<Case, 3U> cases = {{
        {"router_decode_128x2816",
         make_key(CublasLtPrecision::BF16, 128ULL, 2816ULL, CublasLtRegime::Decode,
                  CublasLtOutputDtype::FP32, CublasLtOutputLayout::RowMajor),
         1ULL},
        {"router_prefill_128x2816",
         make_key(CublasLtPrecision::BF16, 128ULL, 2816ULL, CublasLtRegime::Prefill,
                  CublasLtOutputDtype::FP32, CublasLtOutputLayout::RowMajor),
         64ULL},
        {"fp8_decode_1024x2560",
         make_key(CublasLtPrecision::FP8, 1024ULL, 2560ULL, CublasLtRegime::Decode,
                  CublasLtOutputDtype::BF16, CublasLtOutputLayout::RowMajor),
         1ULL},
    }};

    uint32_t rng = 0xCAFEBABEU;
    for (const Case& c : cases) {
        SCOPED_TRACE(c.name);
        const bool is_fp8 = (c.key.precision == CublasLtPrecision::FP8);
        const size_t w_bytes = cublaslt_ab_matrix_bytes(c.key.precision, c.key.n, c.key.k);
        const size_t x_bytes = cublaslt_ab_matrix_bytes(c.key.precision, c.m, c.key.k);
        const size_t out_elem = (c.key.output_dtype == CublasLtOutputDtype::BF16) ? 2U : 4U;
        const size_t out_bytes = static_cast<size_t>(c.m * c.key.n) * out_elem;

        std::vector<std::byte> h_w(w_bytes);
        std::vector<std::byte> h_x(x_bytes);
        if (is_fp8) {
            for (auto& b : h_w) {
                b = static_cast<std::byte>(__nv_fp8_e4m3(rand_signed(rng, 1.0F)).__x);
            }
            for (auto& b : h_x) {
                b = static_cast<std::byte>(__nv_fp8_e4m3(rand_signed(rng, 1.0F)).__x);
            }
        } else {
            auto* pw = reinterpret_cast<__nv_bfloat16*>(h_w.data());
            auto* px = reinterpret_cast<__nv_bfloat16*>(h_x.data());
            for (size_t i = 0U; i < w_bytes / 2U; ++i) {
                pw[i] = __float2bfloat16(rand_signed(rng, 0.25F));
            }
            for (size_t i = 0U; i < x_bytes / 2U; ++i) {
                px[i] = __float2bfloat16(rand_signed(rng, 0.25F));
            }
        }

        GpuBuf d_w(w_bytes);
        GpuBuf d_x(x_bytes);
        GpuBuf d_out(out_bytes);
        GpuBuf d_scale(is_fp8 ? sizeof(float) : 0U);
        d_w.upload(h_w.data(), w_bytes);
        d_x.upload(h_x.data(), x_bytes);
        if (is_fp8) {
            const float one = 1.0F;
            d_scale.upload(&one, sizeof(one));
        }

        CublasLtAlgoEntry ref_entry{};
        std::vector<std::byte> ref_out(out_bytes);
        constexpr int kRuns = 5;
        for (int run = 0; run < kRuns; ++run) {
            CublasLtExecutor fresh_exec;
            ASSERT_EQ(
                fresh_exec.prepare_one(pipeline_,
                                       {.key = c.key,
                                        .weight_sample = d_w.ptr,
                                        .weight_scale_sample = is_fp8 ? d_scale.ptr : nullptr},
                                       stream_.handle),
                WARP_OK);
            const auto entry = fresh_exec.cache().find(c.key);
            ASSERT_TRUE(entry.has_value());

            d_out.fill_async(0xA5, out_bytes, stream_.handle);
            const CublasLtOperands ops{
                .m = c.m,
                .weight = d_w.ptr,
                .activation = d_x.ptr,
                .output = d_out.ptr,
                .weight_scales = is_fp8 ? d_scale.ptr : nullptr,
                .activation_scales = is_fp8 ? d_scale.ptr : nullptr,
            };
            ASSERT_EQ(fresh_exec.execute(pipeline_, c.key, ops, stream_.handle), WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);
            std::vector<std::byte> got_out(out_bytes);
            d_out.download(got_out.data(), out_bytes);

            if (run == 0) {
                ref_entry = *entry;
                ref_out = std::move(got_out);
            } else {
                EXPECT_EQ(entry->algo_id, ref_entry.algo_id) << "run=" << run;
                EXPECT_EQ(entry->reduction_scheme, ref_entry.reduction_scheme) << "run=" << run;
                EXPECT_EQ(entry->splitk_num, ref_entry.splitk_num) << "run=" << run;
                EXPECT_EQ(std::memcmp(got_out.data(), ref_out.data(), out_bytes), 0)
                    << "output mismatch on run=" << run;
            }
        }
    }
}

TEST_F(CublasLtExecutorGpuTest, WarmupForGraphCaptureAndSmCountTarget) {
    int dev_sms = 0;
    ASSERT_EQ(cudaDeviceGetAttribute(&dev_sms, cudaDevAttrMultiProcessorCount, 0), cudaSuccess);
    ASSERT_GT(dev_sms, 0);
    const uint32_t sm_target = std::min<uint32_t>(16U, static_cast<uint32_t>(dev_sms));

    GpuBuf ws_sm(kWorkspaceBytes);
    CublasLtPipelineState pipeline_sm;
    ASSERT_EQ(pipeline_sm.init(CublasLtSession::shared(), ws_sm.ptr, ws_sm.bytes, sm_target),
              WARP_OK);
    EXPECT_EQ(pipeline_sm.sm_count_target(), sm_target);

    constexpr uint64_t kN = 128ULL;
    constexpr uint64_t kK = 256ULL;
    constexpr uint64_t kPrefillM = 64ULL;

    GpuBuf d_w_bf16((kN * kK * sizeof(__nv_bfloat16)) + 256U);
    GpuBuf d_x_bf16(kPrefillM * kK * sizeof(__nv_bfloat16));
    GpuBuf d_out_bf16_dec(kN * sizeof(__nv_bfloat16));
    GpuBuf d_out_bf16_pre(kPrefillM * kN * sizeof(__nv_bfloat16));
    GpuBuf d_w_nv(cublaslt_ab_matrix_bytes(CublasLtPrecision::NVFP4, kN, kK));
    GpuBuf d_x_nv(cublaslt_ab_matrix_bytes(CublasLtPrecision::NVFP4, 1ULL, kK));
    GpuBuf d_sw_nv(cublaslt_nvfp4_scale_bytes(kN, kK) + 256U);
    GpuBuf d_sx_nv(cublaslt_nvfp4_scale_bytes(1ULL, kK));
    GpuBuf d_out_nv(kN * sizeof(__nv_bfloat16));
    GpuBuf d_alpha(sizeof(float));
    GpuBuf d_beta(sizeof(float));

    d_w_bf16.fill(0x3C);
    d_x_bf16.fill(0x3D);
    d_w_nv.fill(0x23);
    d_x_nv.fill(0x41);
    d_sw_nv.fill(0x38);
    d_sx_nv.fill(0x38);
    const float one = 1.0F;
    const float zero = 0.0F;
    d_alpha.upload(&one, sizeof(one));
    d_beta.upload(&zero, sizeof(zero));

    // Spec 0 leaves sm_count_target == 0 (resolved to pipeline_sm's sm_target); others set it.
    CublasLtAlgoKey bf16_dec_wild = make_key(CublasLtPrecision::BF16, kN, kK,
                                             CublasLtRegime::Decode, CublasLtOutputDtype::BF16);
    CublasLtAlgoKey bf16_dec_sm = bf16_dec_wild;
    bf16_dec_sm.sm_count_target = sm_target;

    CublasLtAlgoKey bf16_pre_sm = make_key(CublasLtPrecision::BF16, kN, kK, CublasLtRegime::Prefill,
                                           CublasLtOutputDtype::BF16);
    bf16_pre_sm.sm_count_target = sm_target;

    CublasLtAlgoKey fp8_dec_sm =
        make_key(CublasLtPrecision::FP8, kN, kK, CublasLtRegime::Decode, CublasLtOutputDtype::BF16);
    fp8_dec_sm.sm_count_target = sm_target;

    CublasLtAlgoKey mxfp8_dec_sm = make_key(CublasLtPrecision::MXFP8, kN, kK,
                                            CublasLtRegime::Decode, CublasLtOutputDtype::FP32);
    mxfp8_dec_sm.sm_count_target = sm_target;

    CublasLtAlgoKey nvfp4_dec_sm = make_key(
        CublasLtPrecision::NVFP4, kN, kK, CublasLtRegime::Decode, CublasLtOutputDtype::BF16,
        CublasLtOutputLayout::RowMajor, CublasLtPointerMode::Device);
    nvfp4_dec_sm.sm_count_target = sm_target;

    const std::array<CublasLtPrepareSpec, 5U> specs = {{
        {.key = bf16_dec_wild},
        {.key = bf16_pre_sm, .weight_sample = d_w_bf16.ptr},
        {.key = fp8_dec_sm},
        {.key = mxfp8_dec_sm},
        {.key = nvfp4_dec_sm, .weight_sample = d_w_nv.ptr, .weight_scale_sample = d_sw_nv.ptr},
    }};

    // prepare(..., run_graph_warmup=true) prepares and warms all specs for graph capture.
    ASSERT_EQ(executor_.prepare(pipeline_sm, specs, stream_.handle, /*run_graph_warmup=*/true),
              WARP_OK);
    EXPECT_TRUE(executor_.cache().contains(bf16_dec_sm));
    EXPECT_FALSE(executor_.cache().contains(bf16_dec_wild));
    EXPECT_TRUE(executor_.cache().contains(bf16_pre_sm));
    EXPECT_TRUE(executor_.cache().contains(fp8_dec_sm));
    EXPECT_TRUE(executor_.cache().contains(mxfp8_dec_sm));
    EXPECT_TRUE(executor_.cache().contains(nvfp4_dec_sm));

    // Direct warmup_for_graph_capture calls (empty and populated).
    EXPECT_EQ(executor_.warmup_for_graph_capture(pipeline_sm, {}, stream_.handle), WARP_OK);
    EXPECT_EQ(executor_.warmup_for_graph_capture(pipeline_sm, specs, stream_.handle), WARP_OK);

    // CUDA Graph capture + replay immediately after warmup matches eager execution bit-exact.
    const auto* const alpha_dev = reinterpret_cast<const float*>(d_alpha.ptr);
    const auto* const beta_dev = reinterpret_cast<const float*>(d_beta.ptr);
    const auto run_seq = [&]() {
        ASSERT_EQ(executor_.execute(pipeline_sm, bf16_dec_wild,
                                    {.m = 1ULL,
                                     .weight = d_w_bf16.ptr,
                                     .activation = d_x_bf16.ptr,
                                     .output = d_out_bf16_dec.ptr},
                                    stream_.handle),
                  WARP_OK);
        ASSERT_EQ(executor_.execute(pipeline_sm, bf16_pre_sm,
                                    {.m = kPrefillM,
                                     .weight = d_w_bf16.ptr,
                                     .activation = d_x_bf16.ptr,
                                     .output = d_out_bf16_pre.ptr},
                                    stream_.handle),
                  WARP_OK);
        ASSERT_EQ(executor_.execute(pipeline_sm, nvfp4_dec_sm,
                                    {.m = 1ULL,
                                     .weight = d_w_nv.ptr,
                                     .activation = d_x_nv.ptr,
                                     .output = d_out_nv.ptr,
                                     .weight_scales = d_sw_nv.ptr,
                                     .activation_scales = d_sx_nv.ptr,
                                     .alpha_dev = alpha_dev,
                                     .beta_dev = beta_dev},
                                    stream_.handle),
                  WARP_OK);
    };

    d_out_bf16_dec.fill_async(0xA5, d_out_bf16_dec.bytes, stream_.handle);
    d_out_bf16_pre.fill_async(0xA5, d_out_bf16_pre.bytes, stream_.handle);
    d_out_nv.fill_async(0xA5, d_out_nv.bytes, stream_.handle);
    run_seq();
    ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);

    std::vector<std::byte> eager_dec(d_out_bf16_dec.bytes);
    std::vector<std::byte> eager_pre(d_out_bf16_pre.bytes);
    std::vector<std::byte> eager_nv(d_out_nv.bytes);
    d_out_bf16_dec.download(eager_dec.data(), eager_dec.size());
    d_out_bf16_pre.download(eager_pre.data(), eager_pre.size());
    d_out_nv.download(eager_nv.data(), eager_nv.size());

    ASSERT_EQ(cudaStreamBeginCapture(stream_.handle, cudaStreamCaptureModeThreadLocal),
              cudaSuccess);
    run_seq();
    cudaGraph_t graph = nullptr;
    ASSERT_EQ(cudaStreamEndCapture(stream_.handle, &graph), cudaSuccess);
    ASSERT_NE(graph, nullptr);
    cudaGraphExec_t graph_exec = nullptr;
    ASSERT_EQ(cudaGraphInstantiate(&graph_exec, graph, 0ULL), cudaSuccess);

    d_out_bf16_dec.fill_async(0x5A, d_out_bf16_dec.bytes, stream_.handle);
    d_out_bf16_pre.fill_async(0x5A, d_out_bf16_pre.bytes, stream_.handle);
    d_out_nv.fill_async(0x5A, d_out_nv.bytes, stream_.handle);
    ASSERT_EQ(cudaGraphLaunch(graph_exec, stream_.handle), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream_.handle), cudaSuccess);

    std::vector<std::byte> graph_dec(d_out_bf16_dec.bytes);
    std::vector<std::byte> graph_pre(d_out_bf16_pre.bytes);
    std::vector<std::byte> graph_nv(d_out_nv.bytes);
    d_out_bf16_dec.download(graph_dec.data(), graph_dec.size());
    d_out_bf16_pre.download(graph_pre.data(), graph_pre.size());
    d_out_nv.download(graph_nv.data(), graph_nv.size());

    EXPECT_EQ(std::memcmp(eager_dec.data(), graph_dec.data(), eager_dec.size()), 0);
    EXPECT_EQ(std::memcmp(eager_pre.data(), graph_pre.data(), eager_pre.size()), 0);
    EXPECT_EQ(std::memcmp(eager_nv.data(), graph_nv.data(), eager_nv.size()), 0);
    ASSERT_EQ(cudaGraphExecDestroy(graph_exec), cudaSuccess);
    ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);

    // Negative controls: sm_count_target mismatch, unprepared key, misaligned samples, capture.
    CublasLtAlgoKey mismatched_sm = bf16_dec_sm;
    mismatched_sm.sm_count_target = sm_target + 8U;
    const std::array<CublasLtPrepareSpec, 1U> bad_sm_spec = {{{.key = mismatched_sm}}};
    EXPECT_EQ(executor_.prepare_one(pipeline_sm, bad_sm_spec[0], stream_.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(executor_.warmup_for_graph_capture(pipeline_sm, bad_sm_spec, stream_.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(executor_.execute(pipeline_sm, mismatched_sm,
                                {.m = 1ULL,
                                 .weight = d_w_bf16.ptr,
                                 .activation = d_x_bf16.ptr,
                                 .output = d_out_bf16_dec.ptr},
                                stream_.handle),
              WARP_ERR_INVALID_ARG);
    // Pipeline with sm_count_target == 0 also rejects non-zero key sm_count_target.
    const std::array<CublasLtPrepareSpec, 1U> nonzero_spec = {{{.key = bf16_dec_sm}}};
    EXPECT_EQ(executor_.warmup_for_graph_capture(pipeline_, nonzero_spec, stream_.handle),
              WARP_ERR_INVALID_ARG);

    CublasLtAlgoKey uncached_sm = bf16_dec_sm;
    uncached_sm.n = 256ULL;
    const std::array<CublasLtPrepareSpec, 1U> uncached_spec = {{{.key = uncached_sm}}};
    EXPECT_EQ(executor_.warmup_for_graph_capture(pipeline_sm, uncached_spec, stream_.handle),
              WARP_ERR_INVALID_ARG);

    const std::array<CublasLtPrepareSpec, 1U> bad_w_align = {
        {{.key = bf16_pre_sm, .weight_sample = d_w_bf16.ptr + 16U}}};
    EXPECT_EQ(executor_.warmup_for_graph_capture(pipeline_sm, bad_w_align, stream_.handle),
              WARP_ERR_INVALID_ARG);

    const std::array<CublasLtPrepareSpec, 1U> bad_sw_align = {
        {{.key = nvfp4_dec_sm, .weight_scale_sample = d_sw_nv.ptr + 16U}}};
    EXPECT_EQ(executor_.warmup_for_graph_capture(pipeline_sm, bad_sw_align, stream_.handle),
              WARP_ERR_INVALID_ARG);

    const CublasLtSession other_session;
    ASSERT_TRUE(other_session.available());
    CublasLtExecutor other_executor(other_session);
    EXPECT_EQ(other_executor.warmup_for_graph_capture(pipeline_sm, specs, stream_.handle),
              WARP_ERR_INVALID_ARG);

    ASSERT_EQ(cudaStreamBeginCapture(stream_.handle, cudaStreamCaptureModeThreadLocal),
              cudaSuccess);
    EXPECT_EQ(executor_.warmup_for_graph_capture(pipeline_sm, specs, stream_.handle),
              WARP_ERR_INVALID_ARG);
    cudaGraph_t bad_graph = nullptr;
    ASSERT_EQ(cudaStreamEndCapture(stream_.handle, &bad_graph), cudaSuccess);
    if (bad_graph != nullptr) {
        ASSERT_EQ(cudaGraphDestroy(bad_graph), cudaSuccess);
    }

    pipeline_sm.reset();
}

} // namespace
} // namespace warp
