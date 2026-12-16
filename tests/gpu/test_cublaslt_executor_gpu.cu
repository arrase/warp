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

double round_bf16_double(double v) noexcept {
    return static_cast<double>(__bfloat162float(__float2bfloat16(static_cast<float>(v))));
}

CublasLtAlgoKey make_key(CublasLtPrecision prec, uint64_t n, uint64_t k,
                         CublasLtRegime regime = CublasLtRegime::Decode,
                         CublasLtOutputDtype out_dtype = CublasLtOutputDtype::BF16,
                         CublasLtOutputLayout layout = CublasLtOutputLayout::RowMajor) noexcept {
    return {
        .precision = prec,
        .n = n,
        .k = k,
        .regime = regime,
        .output_dtype = out_dtype,
        .output_layout = layout,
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

} // namespace
} // namespace warp
