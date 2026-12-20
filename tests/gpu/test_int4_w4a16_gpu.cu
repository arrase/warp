#include "golden.hpp"
#include "vmm_test_helpers.cuh"
#include "warp/kernels/int4_gemm.hpp"
#include "warp/kernels/quantize.hpp"
#include "warp/pdl_state.hpp"
#include "warp/vmm.hpp"
#include "warp/vmm_arenas.hpp"
#include "warp/warp_format.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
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
    void fill_sentinel(cudaStream_t stream = nullptr) const {
        ASSERT_EQ(cudaMemsetAsync(ptr, kSentinelByte, count * sizeof(T), stream), cudaSuccess);
        if (stream == nullptr) {
            ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
        }
    }
};

struct ScopedCudaGraph {
    cudaGraph_t handle = nullptr;
    ~ScopedCudaGraph() {
        if (handle != nullptr) {
            (void)cudaGraphDestroy(handle);
        }
    }
    ScopedCudaGraph() = default;
    ScopedCudaGraph(const ScopedCudaGraph&) = delete;
    ScopedCudaGraph& operator=(const ScopedCudaGraph&) = delete;
};

struct ScopedCudaGraphExec {
    cudaGraphExec_t handle = nullptr;
    ~ScopedCudaGraphExec() {
        if (handle != nullptr) {
            (void)cudaGraphExecDestroy(handle);
        }
    }
    ScopedCudaGraphExec() = default;
    ScopedCudaGraphExec(const ScopedCudaGraphExec&) = delete;
    ScopedCudaGraphExec& operator=(const ScopedCudaGraphExec&) = delete;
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
    return std::ldexp(1.0, std::max(exp2 - 8, -133));
}

[[nodiscard]] int device_sm_count() {
    int sm = 0;
    EXPECT_EQ(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0), cudaSuccess);
    return sm;
}

struct SyntheticW4A16Case {
    std::vector<__nv_bfloat16> act;
    std::vector<uint8_t> w_codes;
    std::vector<uint16_t> w_scales;
};

[[nodiscard]] SyntheticW4A16Case make_synthetic_case(int m, int n, int k, uint32_t seed) {
    const int k_groups = k / 32;
    SyntheticW4A16Case c;
    c.act.resize(static_cast<size_t>(m) * static_cast<size_t>(k));
    c.w_codes.resize(static_cast<size_t>(n) * static_cast<size_t>(k / 2));
    c.w_scales.resize(static_cast<size_t>(n / 64) * static_cast<size_t>(k_groups) * 64U);

    uint32_t rng = seed;
    for (auto& v : c.act) {
        v = f32_to_bf16(rand_sym(rng, 0.25F));
    }
    for (int row = 0; row < n; ++row) {
        for (int g = 0; g < k_groups; ++g) {
            const float sc =
                0.0012F + (0.0048F * (static_cast<float>(xorshift32(rng) & 0xFFFFU) / 65536.0F));
            c.w_scales[warp::int4_sym_g32_scale_index(
                static_cast<uint64_t>(row), static_cast<uint64_t>(g),
                static_cast<uint64_t>(k_groups))] = f32_to_f16_bits(sc);
            for (int j = 0; j < 16; ++j) {
                const uint8_t lo = static_cast<uint8_t>(xorshift32(rng) & 0x0FU);
                const uint8_t hi = static_cast<uint8_t>(xorshift32(rng) & 0x0FU);
                c.w_codes[(static_cast<size_t>(row) * static_cast<size_t>(k / 2)) +
                          (static_cast<size_t>(g) * 16U) + j] =
                    static_cast<uint8_t>(lo | (hi << 4U));
            }
        }
    }
    return c;
}

// Clean-room FP64 oracle for BF16_act * dequant(INT4_SYM_G32 row_k_lo_hi, F16 tile_n64_k32)^T.
void compute_fp64_w4a16_oracle(const __nv_bfloat16* act, const uint8_t* w_codes,
                               const uint16_t* w_scales, int m, int n, int k, int col_step,
                               std::vector<double>& y_ref, std::vector<double>& abs_sum) {
    const int k_groups = k / 32;
    const int n_checked = (n + col_step - 1) / col_step;
    const size_t total = static_cast<size_t>(m) * static_cast<size_t>(n_checked);
    y_ref.assign(total, 0.0);
    abs_sum.assign(total, 0.0);

    for (int row = 0; row < m; ++row) {
        const __nv_bfloat16* arow = act + (static_cast<size_t>(row) * static_cast<size_t>(k));
        int ci = 0;
        for (int col = 0; col < n; col += col_step, ++ci) {
            const uint8_t* wrow = w_codes + (static_cast<size_t>(col) * static_cast<size_t>(k / 2));
            double acc = 0.0;
            double abs_acc = 0.0;
            for (int g = 0; g < k_groups; ++g) {
                const uint16_t dw_bits = w_scales[warp::int4_sym_g32_scale_index(
                    static_cast<uint64_t>(col), static_cast<uint64_t>(g),
                    static_cast<uint64_t>(k_groups))];
                const double dw = static_cast<double>(f16_bits_to_f32(dw_bits));
                const uint8_t* cgrp = wrow + (static_cast<size_t>(g) * 16U);
                const __nv_bfloat16* agrp = arow + (static_cast<size_t>(g) * 32U);
                for (int b = 0; b < 16; ++b) {
                    const uint8_t packed = cgrp[b];
                    const double w0 =
                        static_cast<double>(static_cast<int>(packed & 0x0FU) - 8) * dw;
                    const double w1 =
                        static_cast<double>(static_cast<int>((packed >> 4U) & 0x0FU) - 8) * dw;
                    const double x0 = static_cast<double>(bf16_to_f32(agrp[2 * b]));
                    const double x1 = static_cast<double>(bf16_to_f32(agrp[(2 * b) + 1]));
                    acc += (x0 * w0) + (x1 * w1);
                    abs_acc += std::fabs(x0 * w0) + std::fabs(x1 * w1);
                }
            }
            const size_t idx = (static_cast<size_t>(row) * static_cast<size_t>(n_checked)) + ci;
            y_ref[idx] = acc;
            abs_sum[idx] = abs_acc;
        }
    }
}

void verify_against_fp64(const std::vector<__nv_bfloat16>& out_bf16,
                         const std::vector<double>& y_ref, const std::vector<double>& abs_sum,
                         int m, int n, int col_step, const char* label,
                         double max_abs_limit = 1.0e-3) {
    const int n_checked = (n + col_step - 1) / col_step;
    std::vector<double> y_got(static_cast<size_t>(m) * static_cast<size_t>(n_checked));
    const double eps_k = std::ldexp(1.0, -16);
    double max_abs = 0.0;

    for (int row = 0; row < m; ++row) {
        int ci = 0;
        for (int col = 0; col < n; col += col_step, ++ci) {
            const size_t ref_idx = (static_cast<size_t>(row) * static_cast<size_t>(n_checked)) + ci;
            const size_t out_idx = (static_cast<size_t>(row) * static_cast<size_t>(n)) + col;
            const double got = static_cast<double>(bf16_to_f32(out_bf16[out_idx]));
            ASSERT_TRUE(std::isfinite(got)) << label << " row=" << row << " col=" << col;
            y_got[ref_idx] = got;

            const double ref_r =
                static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(y_ref[ref_idx]))));
            const double diff_rounded = std::fabs(got - ref_r);
            max_abs = std::max(max_abs, diff_rounded);
            const double tol = ulp_bf16(y_ref[ref_idx]) + (eps_k * abs_sum[ref_idx]);
            EXPECT_LE(std::fabs(got - y_ref[ref_idx]), tol)
                << label << " row=" << row << " col=" << col << " got=" << got
                << " ref=" << y_ref[ref_idx];
        }
    }

    EXPECT_LT(max_abs, max_abs_limit) << label << " max_abs=" << max_abs;
    const auto cos_res = warp::cosine_similarity(y_ref, y_got);
    ASSERT_TRUE(cos_res.ok()) << label;
    EXPECT_GT(*cos_res.value, 0.99999) << label << " cos=" << *cos_res.value;
}

void verify_w4a16_synthetic_shape(int m, int n, int k, int sm_count, uint32_t seed) {
    const auto c = make_synthetic_case(m, n, k, seed);
    const int col_step = std::max(1, n / 256);
    std::vector<double> y_ref;
    std::vector<double> abs_sum;
    compute_fp64_w4a16_oracle(c.act.data(), c.w_codes.data(), c.w_scales.data(), m, n, k, col_step,
                              y_ref, abs_sum);

    const DevBuf<__nv_bfloat16> d_x(c.act);
    const DevBuf<uint8_t> d_w(c.w_codes);
    const DevBuf<uint16_t> d_s(c.w_scales);
    const DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(m) * static_cast<size_t>(n));
    d_out.fill_sentinel();

    const size_t scratch_bytes = w4a16_decode_scratch_bytes(m, n, k, sm_count);
    const DevBuf<uint8_t> d_scratch(scratch_bytes);
    if (scratch_bytes > 0U) {
        d_scratch.fill_sentinel();
    }

    ASSERT_EQ(w4a16_decode_gemm_bf16(d_x.ptr, d_w.ptr, d_s.ptr, d_out.ptr, m, n, k, sm_count,
                                     d_scratch.ptr, scratch_bytes, nullptr),
              WARP_OK)
        << "m=" << m << " n=" << n << " k=" << k;
    ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);

    const auto out = d_out.download();
    char label[96];
    std::snprintf(label, sizeof(label), "W4A16[%dx%dx%d sm=%d]", m, n, k, sm_count);
    verify_against_fp64(out, y_ref, abs_sum, m, n, col_step, label);
}

// =========================================================================
// 0. w4a16_decode_prepare (Dynamic SMEM Pre-Configuration for Graph Capture)
// =========================================================================
TEST(W4A16DecodeGemmGpu, DecodePrepareAllowsDirectGraphCaptureAtM16) {
    EXPECT_EQ(w4a16_decode_prepare(0LL), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(w4a16_decode_prepare(-1LL), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(w4a16_decode_prepare(14LL), WARP_OK);
    ASSERT_EQ(w4a16_decode_prepare(16LL), WARP_OK);

    warp::vmm_test::ScopedCudaStream stream;
    ASSERT_EQ(stream.create_non_blocking(), cudaSuccess);

    const int sm = device_sm_count();
    constexpr int kM = 16;
    constexpr int kN = 128;
    for (const int k : {256, 288}) {
        const auto c = make_synthetic_case(kM, kN, k, 0x16160000U + static_cast<uint32_t>(k));
        const DevBuf<__nv_bfloat16> d_x(c.act);
        const DevBuf<uint8_t> d_w(c.w_codes);
        const DevBuf<uint16_t> d_s(c.w_scales);
        const DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(kM) * static_cast<size_t>(kN));
        const size_t scratch_bytes = w4a16_decode_scratch_bytes(kM, kN, k, sm);
        const DevBuf<uint8_t> d_scratch(scratch_bytes);
        if (scratch_bytes > 0U) {
            d_scratch.fill_sentinel(stream.get());
        }
        d_out.fill_sentinel(stream.get());

        ScopedCudaGraph graph;
        ScopedCudaGraphExec exec;
        ASSERT_EQ(cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeThreadLocal),
                  cudaSuccess);
        ASSERT_EQ(w4a16_decode_gemm_bf16(d_x.ptr, d_w.ptr, d_s.ptr, d_out.ptr, kM, kN, k, sm,
                                         d_scratch.ptr, scratch_bytes, stream.get()),
                  WARP_OK)
            << "Direct graph capture after w4a16_decode_prepare(16) failed for k=" << k;
        ASSERT_EQ(cudaStreamEndCapture(stream.get(), &graph.handle), cudaSuccess);
        ASSERT_EQ(cudaGraphInstantiate(&exec.handle, graph.handle, nullptr, nullptr, 0U),
                  cudaSuccess);
        ASSERT_EQ(cudaGraphLaunch(exec.handle, stream.get()), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

        std::vector<double> y_ref;
        std::vector<double> abs_sum;
        compute_fp64_w4a16_oracle(c.act.data(), c.w_codes.data(), c.w_scales.data(), kM, kN, k, 1,
                                  y_ref, abs_sum);
        verify_against_fp64(d_out.download(), y_ref, abs_sum, kM, kN, 1,
                            "W4A16DecodePrepareGraphM16");
    }

    EXPECT_EQ(w4a16_decode_prepare(32LL), WARP_OK);
    EXPECT_EQ(w4a16_decode_prepare(64LL), WARP_OK);
}

// =========================================================================
// 1. Synthetic FP64 Clean-Room Oracle Across Arbitrary Shapes & K-Tails
// =========================================================================
TEST(W4A16DecodeGemmGpu, SyntheticArbitraryShapesAndKTails) {
    const int sm = device_sm_count();
    struct ShapeCase {
        int m;
        int n;
        int k;
    };
    const ShapeCase cases[] = {
        // Non-256-aligned K tails (k_groups % 8 in 1..7) across all M configs & N multiples of 64.
        {1, 64, 32},
        {3, 64, 64},
        {7, 128, 96},
        {8, 192, 160},
        {9, 64, 192},
        {16, 128, 224},
        {17, 192, 256},
        {32, 64, 288},
        {33, 128, 288},
        {64, 192, 256},
        {65, 64, 96}, // M > 64 multi-tile Y path
        // Larger realistic shapes including split-K > 1 (1024x3840 -> 16 tiles < 36 SMs).
        {5, 1024, 3840},
        {4, 3840, 288},
    };
    uint32_t seed = 0x24681357U;
    for (const auto& sc : cases) {
        verify_w4a16_synthetic_shape(sc.m, sc.n, sc.k, sm, seed);
        seed += 0x9E3779B9U;
    }
}

// =========================================================================
// 2. Zero Groups, Extreme -8/+7 Weights, Subnormal & 10-Bit F16 Scales
// =========================================================================
TEST(W4A16DecodeGemmGpu, ZeroGroupsExtremesAndF16ScalePrecision) {
    const int m = 9;
    const int n = 128;
    const int k = 288; // Non-256-aligned K tail simultaneously verified.
    const int k_groups = k / 32;
    const int sm = device_sm_count();

    SyntheticW4A16Case c;
    c.act.assign(static_cast<size_t>(m) * static_cast<size_t>(k), f32_to_bf16(0.5F));
    c.w_codes.assign(static_cast<size_t>(n) * static_cast<size_t>(k / 2), 0x88U);
    c.w_scales.assign(static_cast<size_t>(n / 64) * static_cast<size_t>(k_groups) * 64U, 0U);

    for (int row = 0; row < m; ++row) {
        for (int j = 0; j < k; ++j) {
            const float val = ((row & 1) == 0) ? 0.5F : ((j & 1) == 0 ? -0.5F : 0.75F);
            c.act[(static_cast<size_t>(row) * static_cast<size_t>(k)) + j] = f32_to_bf16(val);
        }
    }

    for (int col = 32; col < n; ++col) {
        uint8_t byte_val = 0x88U;
        uint16_t sc_bits = 0U;
        if (col < 48) {
            byte_val = 0x00U; // q = -8
            sc_bits = f32_to_f16_bits(0.015625F);
        } else if (col < 64) {
            byte_val = 0xFFU; // q = +7
            sc_bits = f32_to_f16_bits(0.015625F);
        } else if (col < 80) {
            byte_val = 0xF0U; // even=-8, odd=+7
            sc_bits = f32_to_f16_bits(0.015625F);
        } else if (col < 96) {
            // Subnormal FP16 scales (0x0001 = 2^-24, 0x0200 = 2^-15, 0x03FF = max subnormal).
            byte_val = 0xFFU;
            constexpr std::array<uint16_t, 3> kSubnormals = {0x0001U, 0x0200U, 0x03FFU};
            sc_bits = kSubnormals[static_cast<size_t>(col) % kSubnormals.size()];
        } else {
            // Full 10-bit F16 mantissa (1.0 + 3/1024 = 0x3C03, truncated to 1.0 if cast to BF16!).
            byte_val = 0xFFU;
            sc_bits = 0x3C03U;
        }
        for (int g = 0; g < k_groups; ++g) {
            c.w_scales[warp::int4_sym_g32_scale_index(col, g, k_groups)] = sc_bits;
            for (int b = 0; b < 16; ++b) {
                c.w_codes[(static_cast<size_t>(col) * static_cast<size_t>(k / 2)) +
                          (static_cast<size_t>(g) * 16U) + b] = byte_val;
            }
        }
    }

    std::vector<double> y_ref;
    std::vector<double> abs_sum;
    compute_fp64_w4a16_oracle(c.act.data(), c.w_codes.data(), c.w_scales.data(), m, n, k, 1, y_ref,
                              abs_sum);

    const DevBuf<__nv_bfloat16> d_x(c.act);
    const DevBuf<uint8_t> d_w(c.w_codes);
    const DevBuf<uint16_t> d_s(c.w_scales);
    const DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(m) * static_cast<size_t>(n));
    d_out.fill_sentinel();

    ASSERT_EQ(w4a16_decode_gemm_bf16(d_x.ptr, d_w.ptr, d_s.ptr, d_out.ptr, m, n, k, sm, nullptr, 0U,
                                     nullptr),
              WARP_OK);
    ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);

    const auto out = d_out.download();
    for (int row = 0; row < m; ++row) {
        for (int col = 0; col < 32; ++col) {
            EXPECT_EQ(bf16_to_f32(out[(static_cast<size_t>(row) * static_cast<size_t>(n)) + col]),
                      0.0F)
                << "zero-group row=" << row << " col=" << col;
        }
    }
    // Verify 10-bit F16 scale precision on col 96, row 0:
    // sum(x*q) = 288 * 0.5 * 7 = 1008.0; * (1 + 3/1024) = 1010.953125 -> BF16 = 1012.0 (or 1008.0
    // if BF16-truncated scale was used!).
    const float got_10bit = bf16_to_f32(out[96]);
    EXPECT_GT(got_10bit, 1008.5F) << "F16 scale mantissa appears truncated to BF16!";

    verify_against_fp64(out, y_ref, abs_sum, m, n, 1, "ZeroExtremesSubnormalF16", 4.0);
}

// =========================================================================
// 3. Forced Split-K > 1 Over Sentinel-Prefilled VA_Scratch + CUDA Graph Replay
// =========================================================================
TEST(W4A16DecodeGemmGpu, SplitKVaScratchAndCudaGraphDeterminism) {
    auto ops_out = warp::make_cuda_vmm_driver_ops(0);
    ASSERT_TRUE(ops_out.ok()) << ops_out.error;
    const warp::VmmDriverOps ops = *ops_out.value;

    warp::vmm_test::ScopedCudaStream stream;
    ASSERT_EQ(stream.create_non_blocking(), cudaSuccess);

    warp::PhysicalPageReservoirConfig res_cfg{};
    res_cfg.max_pages = 32ULL;
    res_cfg.init_stream = stream.handle();
    auto res_out = warp::PhysicalPageReservoir::create(ops, res_cfg);
    ASSERT_TRUE(res_out.ok()) << res_out.error;
    auto reservoir = std::move(*res_out.value);

    warp::StreamQuiescer quiescer(ops);
    warp::vmm_test::ScopedStreamRegistration stream_reg(quiescer, stream.handle());
    ASSERT_EQ(stream_reg.register_now(), WARP_OK);

    warp::ScratchArenaConfig scratch_cfg{};
    scratch_cfg.slab_bytes = 16ULL * 1024ULL * 1024ULL;
    scratch_cfg.encoder_region_bytes = 2ULL * 1024ULL * 1024ULL;
    auto arena_out = warp::ScratchArena::create(*reservoir, quiescer, scratch_cfg);
    ASSERT_TRUE(arena_out.ok()) << arena_out.error;
    auto arena = std::move(*arena_out.value);

    const int sm_native = device_sm_count();
    ASSERT_GT(choose_w4a16_split_k(1024LL, 8192LL, sm_native), 1);
    ASSERT_GT(choose_w4a16_split_k(3840LL, 4096LL, 170), 1);

    // Case A: Native 36 SMs small-N (1024x8192, ks=4) using VA_Scratch slab.
    {
        const int n = 1024;
        const int k = 8192;
        const int m = 8;
        const auto c = make_synthetic_case(m, n, k, 0x31415926U);
        const DevBuf<__nv_bfloat16> d_x(c.act);
        const DevBuf<uint8_t> d_w(c.w_codes);
        const DevBuf<uint16_t> d_s(c.w_scales);
        const DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(m) * static_cast<size_t>(n));

        const size_t req = w4a16_decode_scratch_bytes(m, n, k, sm_native);
        ASSERT_GT(req, 0U);
        auto slice_out = arena.alloc(req, 256ULL);
        ASSERT_TRUE(slice_out.ok()) << slice_out.error;
        void* va_scratch = warp::vmm_test::device_ptr_cast<void>(slice_out.value->va);

        // Fill BOTH VA_Scratch and output with 0xA5 sentinel (proves zero-memset safety!).
        ASSERT_EQ(cudaMemsetAsync(va_scratch, kSentinelByte, req, stream.get()), cudaSuccess);
        d_out.fill_sentinel(stream.get());
        ASSERT_EQ(w4a16_decode_gemm_bf16(d_x.ptr, d_w.ptr, d_s.ptr, d_out.ptr, m, n, k, sm_native,
                                         va_scratch, req, stream.get()),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

        const auto out = d_out.download();
        std::vector<double> y_ref;
        std::vector<double> abs_sum;
        compute_fp64_w4a16_oracle(c.act.data(), c.w_codes.data(), c.w_scales.data(), m, n, k, 4,
                                  y_ref, abs_sum);
        verify_against_fp64(out, y_ref, abs_sum, m, n, 4, "SplitK_1024x8192_VA_Scratch");
        arena.reset_all();
    }

    // Case B: Simulated RTX 5090 (sm_count=170) on Gemma 4 3840x4096 (ks=4) at M=8 (<=48 KiB SMEM)
    // and M=32 (>48 KiB dynamic SMEM), proving CUDA Graph capture + multi-replay bit-exactness
    // inside PdlScope over sentinel-prefilled VA_Scratch!
    for (const int m : {8, 32}) {
        const int n = 3840;
        const int k = 4096;
        const int sim_sm = 170;
        const auto c = make_synthetic_case(m, n, k, 0x50900000U + static_cast<uint32_t>(m));
        const DevBuf<__nv_bfloat16> d_x(c.act);
        const DevBuf<uint8_t> d_w(c.w_codes);
        const DevBuf<uint16_t> d_s(c.w_scales);
        const DevBuf<__nv_bfloat16> d_eager(static_cast<size_t>(m) * static_cast<size_t>(n));
        const DevBuf<__nv_bfloat16> d_graph(static_cast<size_t>(m) * static_cast<size_t>(n));

        const size_t req = w4a16_decode_scratch_bytes(m, n, k, sim_sm);
        ASSERT_GT(req, 0U);
        auto slice_out = arena.alloc(req, 256ULL);
        ASSERT_TRUE(slice_out.ok()) << slice_out.error;
        void* va_scratch = warp::vmm_test::device_ptr_cast<void>(slice_out.value->va);

        // Eager reference inside PdlScope.
        ASSERT_EQ(cudaMemsetAsync(va_scratch, kSentinelByte, req, stream.get()), cudaSuccess);
        d_eager.fill_sentinel(stream.get());
        {
            const warp::PdlScope scope;
            ASSERT_EQ(w4a16_decode_gemm_bf16(d_x.ptr, d_w.ptr, d_s.ptr, d_eager.ptr, m, n, k,
                                             sim_sm, va_scratch, req, stream.get()),
                      WARP_OK);
        }
        ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
        const auto eager_out = d_eager.download();

        std::vector<double> y_ref;
        std::vector<double> abs_sum;
        compute_fp64_w4a16_oracle(c.act.data(), c.w_codes.data(), c.w_scales.data(), m, n, k, 16,
                                  y_ref, abs_sum);
        verify_against_fp64(eager_out, y_ref, abs_sum, m, n, 16, "SplitK_Sim5090_3840x4096");

        // Capture CUDA Graph (two-kernel split-K under PdlScope).
        ScopedCudaGraph graph;
        ScopedCudaGraphExec exec;
        ASSERT_EQ(cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeThreadLocal),
                  cudaSuccess);
        {
            const warp::PdlScope scope;
            ASSERT_EQ(w4a16_decode_gemm_bf16(d_x.ptr, d_w.ptr, d_s.ptr, d_graph.ptr, m, n, k,
                                             sim_sm, va_scratch, req, stream.get()),
                      WARP_OK);
        }
        ASSERT_EQ(cudaStreamEndCapture(stream.get(), &graph.handle), cudaSuccess);
        ASSERT_EQ(cudaGraphInstantiate(&exec.handle, graph.handle, nullptr, nullptr, 0U),
                  cudaSuccess);

        // Replay 3 times with sentinel-corrupted VA_Scratch & output before each replay!
        for (int rep = 0; rep < 3; ++rep) {
            ASSERT_EQ(cudaMemsetAsync(va_scratch, kSentinelByte ^ rep, req, stream.get()),
                      cudaSuccess);
            d_graph.fill_sentinel(stream.get());
            ASSERT_EQ(cudaGraphLaunch(exec.handle, stream.get()), cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
            const auto replay_out = d_graph.download();
            ASSERT_EQ(std::memcmp(eager_out.data(), replay_out.data(),
                                  eager_out.size() * sizeof(__nv_bfloat16)),
                      0)
                << "CUDA Graph replay mismatch at m=" << m << " rep=" << rep;
        }
        arena.reset_all();
    }
}

// =========================================================================
// 4. Bit-Exact M-Invariance (Phase 05 §4.3) Across All 6 Gemma 4 Shapes + Split-K
// =========================================================================
TEST(W4A16DecodeGemmGpu, BitExactMInvarianceAcrossGemma4AndSplitK) {
    const int sm = device_sm_count();
    struct Shape {
        int n;
        int k;
    };
    const std::array<Shape, 8> shapes = {{
        {3840, 4096},
        {3840, 8192},
        {3840, 15360},
        {8192, 3840},
        {8704, 3840},
        {30720, 3840},
        {1024, 8192}, // Forced ks > 1 split-K shape
        {128, 288},   // Non-256-aligned K tail shape
    }};
    std::vector<int> test_ms;
    for (int m = 2; m < static_cast<int>(kDefaultInt4MSwitch); ++m) {
        test_ms.push_back(m);
    }
    test_ms.push_back(17);
    test_ms.push_back(32);
    constexpr int kMMax = 32;

    uint32_t seed = 0xCAFE1234U;
    for (const auto& sh : shapes) {
        const auto c = make_synthetic_case(kMMax, sh.n, sh.k, seed);
        seed += 0x10203040U;

        const DevBuf<__nv_bfloat16> d_x(c.act);
        const DevBuf<uint8_t> d_w(c.w_codes);
        const DevBuf<uint16_t> d_s(c.w_scales);
        const DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(kMMax) * static_cast<size_t>(sh.n));
        const size_t max_scratch = w4a16_decode_scratch_bytes(kMMax, sh.n, sh.k, sm);
        const DevBuf<uint8_t> d_scratch(max_scratch);

        // Compute exact M=1 reference for every row r = 0..kMMax-1.
        std::vector<__nv_bfloat16> m1_refs(static_cast<size_t>(kMMax) * static_cast<size_t>(sh.n));
        const size_t m1_scratch = w4a16_decode_scratch_bytes(1LL, sh.n, sh.k, sm);
        for (int r = 0; r < kMMax; ++r) {
            ASSERT_EQ(cudaMemset(d_out.ptr, kSentinelByte, static_cast<size_t>(sh.n) * 2U),
                      cudaSuccess);
            if (m1_scratch > 0U) {
                ASSERT_EQ(cudaMemset(d_scratch.ptr, kSentinelByte, m1_scratch), cudaSuccess);
            }
            ASSERT_EQ(w4a16_decode_gemm_bf16(
                          d_x.ptr + (static_cast<size_t>(r) * static_cast<size_t>(sh.k)), d_w.ptr,
                          d_s.ptr, d_out.ptr, 1LL, sh.n, sh.k, sm, d_scratch.ptr, m1_scratch,
                          nullptr),
                      WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
            ASSERT_EQ(
                cudaMemcpy(m1_refs.data() + (static_cast<size_t>(r) * static_cast<size_t>(sh.n)),
                           d_out.ptr, static_cast<size_t>(sh.n) * sizeof(__nv_bfloat16),
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
        }

        // Assert M=1 output is 100% bit-identical to EVERY row 0..M-1 for every M in test_ms!
        for (const int m : test_ms) {
            const size_t req = w4a16_decode_scratch_bytes(m, sh.n, sh.k, sm);
            ASSERT_EQ(cudaMemset(d_out.ptr, kSentinelByte,
                                 static_cast<size_t>(m) * static_cast<size_t>(sh.n) * 2U),
                      cudaSuccess);
            if (req > 0U) {
                ASSERT_EQ(cudaMemset(d_scratch.ptr, kSentinelByte, req), cudaSuccess);
            }
            ASSERT_EQ(w4a16_decode_gemm_bf16(d_x.ptr, d_w.ptr, d_s.ptr, d_out.ptr, m, sh.n, sh.k,
                                             sm, d_scratch.ptr, req, nullptr),
                      WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);

            std::vector<__nv_bfloat16> got(static_cast<size_t>(m) * static_cast<size_t>(sh.n));
            ASSERT_EQ(cudaMemcpy(got.data(), d_out.ptr, got.size() * sizeof(__nv_bfloat16),
                                 cudaMemcpyDeviceToHost),
                      cudaSuccess);
            ASSERT_EQ(std::memcmp(got.data(), m1_refs.data(), got.size() * sizeof(__nv_bfloat16)),
                      0)
                << "Bit-exact M-invariance mismatch for N=" << sh.n << " K=" << sh.k << " M=" << m;
        }
    }
}

// =========================================================================
// 5. Real Gemma 4 12B QAT Golden Weights & Activations (M = 1, 8)
// =========================================================================
TEST(W4A16DecodeGemmGpu, RealGemma4GoldenWeightsAndActivations) {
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

    const int sm = device_sm_count();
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
        {"layers.47.down_in", "layers.47.down_ref",
         "model.language_model.layers.47.mlp.down_proj.weight"},
        {"student_t_nu3.down_in", "student_t_nu3.down_ref",
         "model.language_model.layers.47.mlp.down_proj.weight"},
    };

    for (const auto& ck : checks) {
        const auto* td = tidx.find(ck.weight_name);
        ASSERT_NE(td, nullptr) << ck.weight_name;
        ASSERT_EQ(td->codec, warp::WarpCodec::INT4_SYM_G32);
        const auto wn = static_cast<int64_t>(td->shape[0]);
        const auto wk = static_cast<int64_t>(td->shape[1]);

        const auto* sec = wf.find_section(td->section);
        ASSERT_NE(sec, nullptr);
        std::vector<uint8_t> w_codes(td->data_size);
        std::vector<uint16_t> w_scales(td->scales_size / sizeof(uint16_t));
        ASSERT_TRUE(wf.read_range_into(sec->offset + td->data_offset, td->data_size,
                                       reinterpret_cast<std::byte*>(w_codes.data()), 1U,
                                       warp::WarpReadMode::BufferedOnly)
                        .ok());
        ASSERT_TRUE(wf.read_range_into(sec->offset + td->scales_offset, td->scales_size,
                                       reinterpret_cast<std::byte*>(w_scales.data()), 1U,
                                       warp::WarpReadMode::BufferedOnly)
                        .ok());

        auto in_f32_res = pkg.read_f32(ck.in_name);
        auto ref_f64_res = pkg.read_f64(ck.ref_name);
        ASSERT_TRUE(in_f32_res.ok()) << in_f32_res.error;
        ASSERT_TRUE(ref_f64_res.ok()) << ref_f64_res.error;

        const DevBuf<uint8_t> d_w(w_codes);
        const DevBuf<uint16_t> d_s(w_scales);

        for (const int m : {1, 8}) {
            std::vector<__nv_bfloat16> in_bf16(static_cast<size_t>(m) * static_cast<size_t>(wk));
            for (size_t i = 0U; i < in_bf16.size(); ++i) {
                in_bf16[i] = f32_to_bf16((*in_f32_res.value)[i]);
            }

            const DevBuf<__nv_bfloat16> d_in(in_bf16);
            const DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(m) * static_cast<size_t>(wn));
            d_out.fill_sentinel();

            ASSERT_EQ(w4a16_decode_gemm_bf16(d_in.ptr, d_w.ptr, d_s.ptr, d_out.ptr, m, wn, wk, sm,
                                             nullptr, 0U, nullptr),
                      WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);

            const auto out_bf16 = d_out.download();

            // 1. Compare full output against unquantized golden FP64 reference.
            std::vector<double> ref_slice(ref_f64_res.value->begin(),
                                          ref_f64_res.value->begin() +
                                              static_cast<ptrdiff_t>(out_bf16.size()));
            std::vector<double> got_f64(out_bf16.size());
            for (size_t i = 0U; i < out_bf16.size(); ++i) {
                got_f64[i] = static_cast<double>(bf16_to_f32(out_bf16[i]));
            }
            const auto cos_r = warp::cosine_similarity(ref_slice, got_f64);
            const auto rel_r = warp::rel_l2_err(ref_slice, got_f64);
            ASSERT_TRUE(cos_r.ok()) << ck.ref_name;
            ASSERT_TRUE(rel_r.ok()) << ck.ref_name;
            std::printf("[GOLDEN W4A16] %-24s M=%d [%ldx%ld] cos=%.7f rel_l2=%.6f\n", ck.ref_name,
                        m, wn, wk, *cos_r.value, *rel_r.value);
            EXPECT_GT(*cos_r.value, 0.9999) << ck.ref_name << " M=" << m;
            EXPECT_LT(*rel_r.value, 0.01) << ck.ref_name << " M=" << m;

            // 2. Compare sampled columns against exact dequantized FP64 reference (GEMM bound).
            if (m == 1) {
                const int col_step = std::max(1, static_cast<int>(wn) / 256);
                std::vector<double> deq_ref;
                std::vector<double> abs_sum;
                compute_fp64_w4a16_oracle(in_bf16.data(), w_codes.data(), w_scales.data(), m,
                                          static_cast<int>(wn), static_cast<int>(wk), col_step,
                                          deq_ref, abs_sum);
                // Real activations have larger output magnitudes (~10-500), so check strict Phase 05
                // GEMM bound per element + cosine > 0.99999 (ulp_bf16 scales with magnitude).
                const int n_checked = (static_cast<int>(wn) + col_step - 1) / col_step;
                std::vector<double> got_sampled(static_cast<size_t>(n_checked));
                const double eps_k = std::ldexp(1.0, -16);
                int ci = 0;
                for (int col = 0; col < static_cast<int>(wn); col += col_step, ++ci) {
                    const double got = static_cast<double>(bf16_to_f32(out_bf16[col]));
                    got_sampled[ci] = got;
                    const double tol = ulp_bf16(deq_ref[ci]) + (eps_k * abs_sum[ci]);
                    EXPECT_LE(std::fabs(got - deq_ref[ci]), tol)
                        << ck.ref_name << " col=" << col << " got=" << got
                        << " ref=" << deq_ref[ci];
                }
                const auto deq_cos = warp::cosine_similarity(deq_ref, got_sampled);
                ASSERT_TRUE(deq_cos.ok());
                EXPECT_GT(*deq_cos.value, 0.99999) << ck.ref_name;
            }
        }
    }
}

// =========================================================================
// 6. Unified Dispatch (< M_switch W4A16, >= M_switch W4A8) + Negative Guards
// =========================================================================
TEST(W4A16DecodeGemmGpu, UnifiedDispatchRegimesPdlAndNegativeGuards) {
    const int sm = device_sm_count();
    const Int4GemmCalibration cal = default_int4_gemm_calibration(sm);
    const int n = 128;
    const int k = 256;
    const int m_max = 64;

    const auto c = make_synthetic_case(m_max, n, k, 0xABCDEF01U);
    const DevBuf<__nv_bfloat16> d_x(c.act);
    const DevBuf<uint8_t> d_w(c.w_codes);
    const DevBuf<uint16_t> d_s(c.w_scales);
    const DevBuf<__nv_bfloat16> d_disp(static_cast<size_t>(m_max) * static_cast<size_t>(n));
    const DevBuf<__nv_bfloat16> d_ref(static_cast<size_t>(m_max) * static_cast<size_t>(n));

    const size_t max_scratch = std::max(int4_gemm_scratch_bytes(cal, m_max, n, k),
                                        w4a16_decode_scratch_bytes(cal.m_switch - 1LL, n, k, sm));
    const DevBuf<uint8_t> d_scratch(std::max<size_t>(max_scratch, 4096U));

    // A. Decode regime (m = 1, m_switch - 1): bit-exact match with w4a16_decode_gemm_bf16.
    for (const int64_t m : {1LL, cal.m_switch - 1LL}) {
        const size_t req = int4_gemm_scratch_bytes(cal, m, n, k);
        d_disp.fill_sentinel();
        d_ref.fill_sentinel();
        if (req > 0U) {
            d_scratch.fill_sentinel();
        }
        ASSERT_EQ(int4_sym_g32_gemm_bf16(d_x.ptr, d_w.ptr, d_s.ptr, d_disp.ptr, m, n, k, cal,
                                         req > 0U ? d_scratch.ptr : nullptr, req, nullptr),
                  WARP_OK);
        ASSERT_EQ(w4a16_decode_gemm_bf16(d_x.ptr, d_w.ptr, d_s.ptr, d_ref.ptr, m, n, k, sm,
                                         req > 0U ? d_scratch.ptr : nullptr, req, nullptr),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
        const auto disp = d_disp.download();
        const auto ref = d_ref.download();
        ASSERT_EQ(std::memcmp(disp.data(), ref.data(),
                              static_cast<size_t>(m) * static_cast<size_t>(n) * 2U),
                  0)
            << "Decode dispatch mismatch at m=" << m;
    }

    // B. Prefill regime (m_switch, m_switch + 1, 64): bit-exact match with act_q8 + w4a8_tma.
    const std::array<int64_t, 3> prefill_ms = {cal.m_switch, cal.m_switch + 1LL, 64LL};
    for (const int64_t m : prefill_ms) {
        const size_t req = int4_gemm_scratch_bytes(cal, m, n, k);
        ASSERT_GT(req, 0U);
        const W4A8ScratchLayout layout = w4a8_scratch_layout(m, k);

        d_disp.fill_sentinel();
        d_scratch.fill_sentinel();
        {
            const warp::PdlScope scope;
            ASSERT_EQ(int4_sym_g32_gemm_bf16(d_x.ptr, d_w.ptr, d_s.ptr, d_disp.ptr, m, n, k, cal,
                                             d_scratch.ptr, req, nullptr),
                      WARP_OK);
        }
        ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
        const auto disp = d_disp.download();

        d_ref.fill_sentinel();
        d_scratch.fill_sentinel();
        auto* q_codes = reinterpret_cast<int8_t*>(d_scratch.ptr + layout.codes_offset);
        auto* q_scales = reinterpret_cast<float*>(d_scratch.ptr + layout.scales_offset);
        ASSERT_EQ(act_q8_g32_bf16(d_x.ptr, q_codes, q_scales, nullptr, m, k, nullptr), WARP_OK);
        ASSERT_EQ(
            w4a8_tma_gemm_bf16(q_codes, q_scales, d_w.ptr, d_s.ptr, d_ref.ptr, m, n, k, nullptr),
            WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
        const auto ref = d_ref.download();

        ASSERT_EQ(std::memcmp(disp.data(), ref.data(),
                              static_cast<size_t>(m) * static_cast<size_t>(n) * 2U),
                  0)
            << "Prefill dispatch mismatch at m=" << m;
    }

    // C. Negative guards: ALL invalid calls return WARP_ERR_INVALID_ARG and leave sentinels intact.
    const DevBuf<__nv_bfloat16> d_guard_out(static_cast<size_t>(m_max) * static_cast<size_t>(n) +
                                            8U);
    const DevBuf<uint8_t> d_guard_scratch(max_scratch + 256U);
    d_guard_out.fill_sentinel();
    d_guard_scratch.fill_sentinel();

    // W4A16 direct invalid args
    EXPECT_EQ(w4a16_decode_gemm_bf16(nullptr, d_w.ptr, d_s.ptr, d_guard_out.ptr, 4, n, k, sm,
                                     nullptr, 0U, nullptr),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(w4a16_decode_gemm_bf16(d_x.ptr, nullptr, d_s.ptr, d_guard_out.ptr, 4, n, k, sm,
                                     nullptr, 0U, nullptr),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(w4a16_decode_gemm_bf16(d_x.ptr, d_w.ptr, nullptr, d_guard_out.ptr, 4, n, k, sm,
                                     nullptr, 0U, nullptr),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(w4a16_decode_gemm_bf16(d_x.ptr, d_w.ptr, d_s.ptr, nullptr, 4, n, k, sm, nullptr, 0U,
                                     nullptr),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(w4a16_decode_gemm_bf16(d_x.ptr, d_w.ptr, d_s.ptr, d_guard_out.ptr, 0, n, k, sm,
                                     nullptr, 0U, nullptr),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(w4a16_decode_gemm_bf16(d_x.ptr, d_w.ptr, d_s.ptr, d_guard_out.ptr, 4, 96, k, sm,
                                     nullptr, 0U, nullptr),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(w4a16_decode_gemm_bf16(d_x.ptr, d_w.ptr, d_s.ptr, d_guard_out.ptr, 4, n, 48, sm,
                                     nullptr, 0U, nullptr),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(w4a16_decode_gemm_bf16(d_x.ptr, d_w.ptr, d_s.ptr, d_guard_out.ptr, 4, n, k, 0,
                                     nullptr, 0U, nullptr),
              WARP_ERR_INVALID_ARG);
    // int32 m_tiles overflow boundary (m + kMCols - 1 > INT32_MAX)
    EXPECT_EQ(w4a16_decode_gemm_bf16(d_x.ptr, d_w.ptr, d_s.ptr, d_guard_out.ptr,
                                     std::numeric_limits<int32_t>::max(), n, k, sm, nullptr, 0U,
                                     nullptr),
              WARP_ERR_INVALID_ARG);
    // < 16 B misaligned pointers for cp.async
    EXPECT_EQ(w4a16_decode_gemm_bf16(d_x.ptr + 1, d_w.ptr, d_s.ptr, d_guard_out.ptr, 4, n, k, sm,
                                     nullptr, 0U, nullptr),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(w4a16_decode_gemm_bf16(d_x.ptr, d_w.ptr + 8, d_s.ptr, d_guard_out.ptr, 4, n, k, sm,
                                     nullptr, 0U, nullptr),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(w4a16_decode_gemm_bf16(d_x.ptr, d_w.ptr, d_s.ptr + 4, d_guard_out.ptr, 4, n, k, sm,
                                     nullptr, 0U, nullptr),
              WARP_ERR_INVALID_ARG);
    // Split-K > 1 missing / undersized / misaligned scratch (1024x8192 -> ks=4 on 36 SMs)
    const size_t sk_req = w4a16_decode_scratch_bytes(4LL, 1024LL, 8192LL, sm);
    ASSERT_GT(sk_req, 0U);
    EXPECT_EQ(w4a16_decode_gemm_bf16(d_x.ptr, d_w.ptr, d_s.ptr, d_guard_out.ptr, 4, 1024, 8192, sm,
                                     nullptr, sk_req, nullptr),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(w4a16_decode_gemm_bf16(d_x.ptr, d_w.ptr, d_s.ptr, d_guard_out.ptr, 4, 1024, 8192, sm,
                                     d_guard_scratch.ptr, sk_req - 1U, nullptr),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(w4a16_decode_gemm_bf16(d_x.ptr, d_w.ptr, d_s.ptr, d_guard_out.ptr, 4, 1024, 8192, sm,
                                     d_guard_scratch.ptr + 4, sk_req, nullptr),
              WARP_ERR_INVALID_ARG);

    // Unified dispatch negative guards (including prefill TMA alignment & undersized scratch)
    const size_t prefill_req = int4_gemm_scratch_bytes(cal, cal.m_switch, n, k);
    EXPECT_EQ(int4_sym_g32_gemm_bf16(d_x.ptr, d_w.ptr, d_s.ptr, d_guard_out.ptr, 0, n, k, cal,
                                     d_guard_scratch.ptr, prefill_req, nullptr),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(int4_sym_g32_gemm_bf16(d_x.ptr, d_w.ptr, d_s.ptr, d_guard_out.ptr, 4, 96, k, cal,
                                     d_guard_scratch.ptr, prefill_req, nullptr),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(int4_sym_g32_gemm_bf16(d_x.ptr, d_w.ptr, d_s.ptr, d_guard_out.ptr, 4, n, 48, cal,
                                     d_guard_scratch.ptr, prefill_req, nullptr),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(int4_sym_g32_gemm_bf16(d_x.ptr, d_w.ptr, d_s.ptr, d_guard_out.ptr, cal.m_switch, n, k,
                                     Int4GemmCalibration{.sm_count = 0, .m_switch = 17LL},
                                     d_guard_scratch.ptr, prefill_req, nullptr),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(int4_sym_g32_gemm_bf16(d_x.ptr, d_w.ptr, d_s.ptr, d_guard_out.ptr, cal.m_switch, n, k,
                                     Int4GemmCalibration{.sm_count = sm, .m_switch = 0LL},
                                     d_guard_scratch.ptr, prefill_req, nullptr),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(int4_sym_g32_gemm_bf16(d_x.ptr, d_w.ptr, d_s.ptr, d_guard_out.ptr, cal.m_switch, n, k,
                                     cal, nullptr, prefill_req, nullptr),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(int4_sym_g32_gemm_bf16(d_x.ptr, d_w.ptr, d_s.ptr, d_guard_out.ptr, cal.m_switch, n, k,
                                     cal, d_guard_scratch.ptr, prefill_req - 1U, nullptr),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(int4_sym_g32_gemm_bf16(d_x.ptr, d_w.ptr, d_s.ptr, d_guard_out.ptr, cal.m_switch, n, k,
                                     cal, d_guard_scratch.ptr + 64, prefill_req, nullptr),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(int4_sym_g32_gemm_bf16(d_x.ptr, d_w.ptr + 64, d_s.ptr, d_guard_out.ptr, cal.m_switch,
                                     n, k, cal, d_guard_scratch.ptr, prefill_req, nullptr),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(int4_sym_g32_gemm_bf16(d_x.ptr, d_w.ptr, d_s.ptr + 32, d_guard_out.ptr, cal.m_switch,
                                     n, k, cal, d_guard_scratch.ptr, prefill_req, nullptr),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(int4_sym_g32_gemm_bf16(d_x.ptr, d_w.ptr, d_s.ptr, d_guard_out.ptr + 1, cal.m_switch,
                                     n, k, cal, d_guard_scratch.ptr, prefill_req, nullptr),
              WARP_ERR_INVALID_ARG);

    expect_all_sentinel(d_guard_out);
    expect_all_sentinel(d_guard_scratch);
}

} // namespace
} // namespace warp::kernels
