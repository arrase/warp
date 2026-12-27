#include "warp/kernels/elementwise.hpp"
#include "warp/kernels/pdl.cuh"
#include "warp/kernels/rope.cuh"
#include "warp/pdl_state.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace warp::kernels {
namespace {

constexpr int kSentinelByte = 0xA5;
constexpr float kEps = 1.0e-6F;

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

uint32_t xorshift32(uint32_t& s) noexcept {
    s ^= s << 13U;
    s ^= s >> 17U;
    s ^= s << 5U;
    return s;
}

float rand_range(uint32_t& s, float lo, float hi) noexcept {
    return lo + ((static_cast<float>(xorshift32(s) & 0xFFFFFFU) / 16777216.0F) * (hi - lo));
}

__nv_bfloat16 f64_to_bf16(double v) noexcept {
    return __float2bfloat16_rn(static_cast<float>(v));
}

uint16_t bf16_bits(__nv_bfloat16 v) noexcept {
    const __nv_bfloat16_raw raw = v;
    return raw.x;
}

__nv_bfloat16 bits_to_bf16(uint16_t bits) noexcept {
    __nv_bfloat16_raw raw{};
    raw.x = bits;
    return __nv_bfloat16(raw);
}

std::vector<float> make_rand_f32(size_t n, uint32_t& rng, float lo, float hi) {
    std::vector<float> v(n);
    for (float& x : v) {
        x = rand_range(rng, lo, hi);
    }
    return v;
}

std::vector<__nv_bfloat16> make_rand_bf16(size_t n, uint32_t& rng, float lo, float hi) {
    std::vector<__nv_bfloat16> v(n);
    for (__nv_bfloat16& x : v) {
        x = f64_to_bf16(rand_range(rng, lo, hi));
    }
    return v;
}

uint32_t bf16_ulp_dist(__nv_bfloat16 a, __nv_bfloat16 b) noexcept {
    if (__bfloat162float(a) == __bfloat162float(b)) {
        return 0U;
    }
    auto ord = [](uint16_t bits) noexcept -> int32_t {
        return ((bits & 0x8000U) != 0U) ? -static_cast<int32_t>(bits & 0x7FFFU)
                                        : static_cast<int32_t>(bits);
    };
    return static_cast<uint32_t>(std::abs(ord(bf16_bits(a)) - ord(bf16_bits(b))));
}

double compute_rel_l2(const std::vector<float>& got, const std::vector<double>& ref) noexcept {
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0U; i < got.size(); ++i) {
        const double d = static_cast<double>(got[i]) - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
}

double row_inv_rms_f64(const std::vector<double>& row_vals, size_t off, int dim) noexcept {
    double ss = 0.0;
    for (int i = 0; i < dim; ++i) {
        const double v = row_vals[off + i];
        ss += v * v;
    }
    return 1.0 / std::sqrt((ss / static_cast<double>(dim)) + static_cast<double>(kEps));
}

uint32_t max_rmsnorm_bf16_ulp(const std::vector<__nv_bfloat16>& got, const std::vector<double>& x,
                              const std::vector<__nv_bfloat16>& h_w, int64_t rows, int hidden,
                              bool weighted) noexcept {
    uint32_t max_ulp = 0U;
    for (int64_t r = 0; r < rows; ++r) {
        const size_t off = static_cast<size_t>(r) * static_cast<size_t>(hidden);
        const double inv = row_inv_rms_f64(x, off, hidden);
        for (int i = 0; i < hidden; ++i) {
            const double w = weighted ? static_cast<double>(__bfloat162float(h_w[i])) : 1.0;
            max_ulp =
                std::max(max_ulp, bf16_ulp_dist(got[off + i], f64_to_bf16(x[off + i] * inv * w)));
        }
    }
    return max_ulp;
}

__global__ void test_rope_head_helper_kernel(__nv_bfloat16* head, RopeTab tab, int32_t pos) {
    pdl_wait();
    pdl_launch_dependents();
    if (threadIdx.x == 0U && blockIdx.x == 0U) {
        rope_apply_head_bf16_inplace(head, tab, pos);
    }
}

__global__ void dummy_pdl_kernel(int* out) {
    pdl_wait();
    pdl_launch_dependents();
    if (threadIdx.x == 0U && blockIdx.x == 0U) {
        out[0] = 1;
    }
}

TEST(ElementwiseGpuTest, RmsNormF32ToBf16WeightedUnweightedAndRedControl) {
    StreamGuard st;
    uint32_t rng = 0x12345678U;
    struct Case {
        int64_t rows;
        int hidden;
        bool weighted;
    };
    const std::array<Case, 5> cases = {{
        {1, 3840, true},
        {4, 3840, true},
        {2, 3840, false},
        {2, 4608, true},
        {3, 131, true},
    }};

    for (const Case& tc : cases) {
        const size_t total = static_cast<size_t>(tc.rows) * static_cast<size_t>(tc.hidden);
        const auto h_x = make_rand_f32(total, rng, -3.5F, 3.5F);
        const auto h_w = make_rand_bf16(static_cast<size_t>(tc.hidden), rng, -1.5F, 2.5F);
        std::vector<double> x_f64(h_x.begin(), h_x.end());

        DevBuf<float> d_x(h_x);
        DevBuf<__nv_bfloat16> d_w(h_w);
        DevBuf<__nv_bfloat16> d_out(total);
        d_out.fill_sentinel();

        ASSERT_EQ(rmsnorm_f32_to_bf16(d_x.ptr, tc.weighted ? d_w.ptr : nullptr, WarpElemDType::BF16,
                                      d_out.ptr, tc.rows, tc.hidden, kEps, st.handle),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);
        const auto h_out = d_out.download();

        uint32_t max_ulp = 0U;
        uint32_t one_plus_w_fail = 0U;
        for (int64_t r = 0; r < tc.rows; ++r) {
            const size_t off = static_cast<size_t>(r) * static_cast<size_t>(tc.hidden);
            const double inv = row_inv_rms_f64(x_f64, off, tc.hidden);
            for (int i = 0; i < tc.hidden; ++i) {
                const double w = tc.weighted ? static_cast<double>(__bfloat162float(h_w[i])) : 1.0;
                max_ulp = std::max(
                    max_ulp, bf16_ulp_dist(h_out[off + i], f64_to_bf16(x_f64[off + i] * inv * w)));
                if (tc.weighted && bf16_ulp_dist(h_out[off + i], f64_to_bf16(x_f64[off + i] * inv *
                                                                             (1.0 + w))) > 1U) {
                    ++one_plus_w_fail;
                }
            }
        }
        EXPECT_LE(max_ulp, 1U) << "rows=" << tc.rows << " hidden=" << tc.hidden;
        if (tc.weighted) {
            EXPECT_GT(one_plus_w_fail, total / 2U); // Red control: direct *w != (1+w).
        }
    }
}

TEST(ElementwiseGpuTest, RmsNormBf16ToBf16PerHeadAndHidden) {
    StreamGuard st;
    uint32_t rng = 0x9E3779B9U;
    struct Case {
        int64_t rows;
        int hidden;
        bool with_scale;
    };
    const std::array<Case, 6> cases = {{
        {16, 256, true},
        {16, 512, true},
        {8, 512, false}, // Gemma 4 unweighted V-norm
        {3, 3840, true},
        {2, 4608, true},
        {3, 77, false},
    }};

    for (const Case& tc : cases) {
        const size_t total = static_cast<size_t>(tc.rows) * static_cast<size_t>(tc.hidden);
        const auto h_x = make_rand_bf16(total, rng, -4.0F, 4.0F);
        const auto h_w = make_rand_bf16(static_cast<size_t>(tc.hidden), rng, 0.1F, 3.0F);
        std::vector<double> x_f64(total);
        for (size_t i = 0U; i < total; ++i) {
            x_f64[i] = static_cast<double>(__bfloat162float(h_x[i]));
        }

        DevBuf<__nv_bfloat16> d_x(h_x);
        DevBuf<__nv_bfloat16> d_w(h_w);
        DevBuf<__nv_bfloat16> d_out(total);
        d_out.fill_sentinel();

        ASSERT_EQ(rmsnorm_bf16_to_bf16(d_x.ptr, tc.with_scale ? d_w.ptr : nullptr,
                                       WarpElemDType::BF16, tc.with_scale, d_out.ptr, tc.rows,
                                       tc.hidden, kEps, st.handle),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);
        const auto h_out = d_out.download();

        EXPECT_LE(max_rmsnorm_bf16_ulp(h_out, x_f64, h_w, tc.rows, tc.hidden, tc.with_scale), 1U)
            << "rows=" << tc.rows << " hidden=" << tc.hidden;
    }
}

TEST(ElementwiseGpuTest, ResidualAddRmsNormScaleAndFusedNextNorm) {
    StreamGuard st;
    uint32_t rng = 0xCAFEBABEU;
    for (const int hidden : std::array<int, 3>{3840, 4608, 99}) {
        constexpr int64_t kRows = 3LL;
        const size_t total = static_cast<size_t>(kRows) * static_cast<size_t>(hidden);
        const auto h_x0 = make_rand_f32(total, rng, -5.0F, 5.0F);
        const auto h_br = make_rand_bf16(total, rng, -3.0F, 3.0F);
        const auto h_w = make_rand_bf16(static_cast<size_t>(hidden), rng, 0.2F, 2.0F);
        const auto h_nw = make_rand_bf16(static_cast<size_t>(hidden), rng, 0.2F, 2.0F);
        const std::vector<__nv_bfloat16> h_sc = {f64_to_bf16(0.0037)};

        std::vector<double> br_f64(total);
        for (size_t i = 0U; i < total; ++i) {
            br_f64[i] = static_cast<double>(__bfloat162float(h_br[i]));
        }
        std::vector<double> ref_add(total);
        std::vector<double> ref_scale(total);
        const double sc = static_cast<double>(__bfloat162float(h_sc[0]));
        for (int64_t r = 0; r < kRows; ++r) {
            const size_t off = static_cast<size_t>(r) * static_cast<size_t>(hidden);
            const double inv = row_inv_rms_f64(br_f64, off, hidden);
            for (int i = 0; i < hidden; ++i) {
                const double w = static_cast<double>(__bfloat162float(h_w[i]));
                ref_add[off + i] = static_cast<double>(h_x0[off + i]) + (br_f64[off + i] * inv * w);
                ref_scale[off + i] = ref_add[off + i] * sc;
            }
        }

        DevBuf<float> d_x(h_x0);
        DevBuf<__nv_bfloat16> d_br(h_br);
        DevBuf<__nv_bfloat16> d_w(h_w);
        DevBuf<__nv_bfloat16> d_nw(h_nw);
        DevBuf<__nv_bfloat16> d_sc(h_sc);
        DevBuf<__nv_bfloat16> d_next(total);

        ASSERT_EQ(residual_add_rmsnorm(d_x.ptr, d_br.ptr, d_w.ptr, WarpElemDType::BF16, kRows,
                                       hidden, kEps, st.handle),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);
        EXPECT_LT(compute_rel_l2(d_x.download(), ref_add), 1.0e-6);

        d_x.upload(h_x0);
        ASSERT_EQ(residual_add_rmsnorm_scale(d_x.ptr, d_br.ptr, d_w.ptr, WarpElemDType::BF16,
                                             d_sc.ptr, WarpElemDType::BF16, kRows, hidden, kEps,
                                             st.handle),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);
        EXPECT_LT(compute_rel_l2(d_x.download(), ref_scale), 1.0e-6);

        d_x.upload(h_x0);
        d_next.fill_sentinel();
        ASSERT_EQ(residual_add_rmsnorm_scale_next_norm(
                      d_x.ptr, d_br.ptr, d_w.ptr, WarpElemDType::BF16, d_sc.ptr,
                      WarpElemDType::BF16, d_nw.ptr, WarpElemDType::BF16, d_next.ptr, kRows, hidden,
                      kEps, st.handle),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);
        EXPECT_LT(compute_rel_l2(d_x.download(), ref_scale), 1.0e-6);
        EXPECT_LE(max_rmsnorm_bf16_ulp(d_next.download(), ref_scale, h_nw, kRows, hidden, true), 1U)
            << "hidden=" << hidden;
    }
}

TEST(ElementwiseGpuTest, GeGluBf16ExactTanh) {
    StreamGuard st;
    uint32_t rng = 0x55AA1234U;
    constexpr double kSqrt2OverPi = 0.7978845608028654;

    for (const int ffn : std::array<int, 2>{15360, 133}) {
        constexpr int64_t kRows = 2LL;
        const size_t in_n = static_cast<size_t>(kRows) * static_cast<size_t>(ffn) * 2U;
        const size_t out_n = static_cast<size_t>(kRows) * static_cast<size_t>(ffn);
        auto h_gu = make_rand_bf16(in_n, rng, -6.0F, 6.0F);
        const std::array<float, 8> ext = {0.0F,   -0.0F, -10.0F,   10.0F,
                                          -50.0F, 50.0F, -1000.0F, 1000.0F};
        for (size_t i = 0U; i < ext.size(); ++i) {
            h_gu[i] = __float2bfloat16_rn(ext[i]);
            h_gu[static_cast<size_t>(ffn) + i] = f64_to_bf16(1.25);
        }

        DevBuf<__nv_bfloat16> d_gu(h_gu);
        DevBuf<__nv_bfloat16> d_out(out_n);
        d_out.fill_sentinel();
        ASSERT_EQ(geglu_bf16(d_gu.ptr, d_out.ptr, kRows, ffn, st.handle), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);
        const auto h_out = d_out.download();

        uint32_t max_ulp = 0U;
        for (int64_t r = 0; r < kRows; ++r) {
            for (int i = 0; i < ffn; ++i) {
                const size_t gi = (static_cast<size_t>(r) * ffn * 2U) + i;
                const size_t oi = (static_cast<size_t>(r) * ffn) + i;
                const double g = static_cast<double>(__bfloat162float(h_gu[gi]));
                const double u = static_cast<double>(__bfloat162float(h_gu[gi + ffn]));
                const double z = kSqrt2OverPi * (g + (0.044715 * g * g * g));
                const double gelu =
                    (z < 0.0) ? (g / (1.0 + std::exp(-2.0 * z))) : (0.5 * g * (1.0 + std::tanh(z)));
                ASSERT_TRUE(std::isfinite(__bfloat162float(h_out[oi])));
                max_ulp = std::max(max_ulp, bf16_ulp_dist(h_out[oi], f64_to_bf16(gelu * u)));
            }
        }
        EXPECT_LE(max_ulp, 1U) << "ffn=" << ffn;
    }
}

TEST(ElementwiseGpuTest, RopeSwaAndProportionalPRopeQuarterBitExactTail) {
    StreamGuard st;
    uint32_t rng = 0x13572468U;
    const std::vector<int32_t> h_pos = {0, 1, 255, 256, 1023, 1024, 4095, 65535, 262143};
    const auto rows = static_cast<int64_t>(h_pos.size());
    DevBuf<int32_t> d_pos(h_pos);

    struct RopeCase {
        int hd;
        int rot;
        double theta;
        int heads;
        int stride;
    };
    const std::array<RopeCase, 2> cases = {{
        {256, 128, 10000.0, 8, 256},
        {512, 64, 1000000.0, 4, 528},
    }};
    const std::array<uint16_t, 4> special = {0x8000U, 0x0001U, 0x8001U, 0xA55AU};

    for (const RopeCase& tc : cases) {
        std::vector<float> h_lo(rope_lo_floats(tc.rot));
        std::vector<float> h_hi(rope_hi_floats(tc.rot, 262144LL));
        ASSERT_EQ(build_rope_table(tc.hd, tc.rot, tc.theta, 262144LL, h_lo, h_hi), WARP_OK);
        DevBuf<float> d_lo(h_lo);
        DevBuf<float> d_hi(h_hi);
        const RopeTab tab{d_lo.ptr, d_hi.ptr, tc.hd, tc.rot, 262144LL};

        const size_t total = static_cast<size_t>(rows) * tc.heads * tc.stride;
        auto h_orig = make_rand_bf16(total, rng, -5.0F, 5.0F);
        const int half = tc.hd / 2;
        for (int64_t r = 0; r < rows; ++r) {
            for (int h = 0; h < tc.heads; ++h) {
                const size_t base = ((static_cast<size_t>(r) * tc.heads) + h) * tc.stride;
                for (int d = tc.rot; d < half; ++d) {
                    h_orig[base + d] = bits_to_bf16(special[d & 3]);
                    h_orig[base + half + d] = bits_to_bf16(special[(d + 1) & 3]);
                }
                for (int d = tc.hd; d < tc.stride; ++d) {
                    h_orig[base + d] = bits_to_bf16(0xA5A5U);
                }
            }
        }

        DevBuf<__nv_bfloat16> d_x(h_orig);
        ASSERT_EQ(rope_apply_bf16(d_x.ptr, d_pos.ptr, tab, rows, tc.heads, tc.stride, st.handle),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);
        const auto h_out = d_x.download();

        uint32_t max_ulp = 0U;
        for (int64_t r = 0; r < rows; ++r) {
            const int32_t pos = h_pos[static_cast<size_t>(r)];
            for (int h = 0; h < tc.heads; ++h) {
                const size_t base = ((static_cast<size_t>(r) * tc.heads) + h) * tc.stride;
                for (int j = 0; j < tc.rot; ++j) {
                    const double ang = static_cast<double>(pos) *
                                       std::pow(tc.theta, (-2.0 * static_cast<double>(j)) / tc.hd);
                    const double c = std::cos(ang);
                    const double s = std::sin(ang);
                    const double x0 = static_cast<double>(__bfloat162float(h_orig[base + j]));
                    const double x1 =
                        static_cast<double>(__bfloat162float(h_orig[base + half + j]));
                    max_ulp = std::max(
                        max_ulp, bf16_ulp_dist(h_out[base + j], f64_to_bf16((x0 * c) - (x1 * s))));
                    max_ulp = std::max(max_ulp, bf16_ulp_dist(h_out[base + half + j],
                                                              f64_to_bf16((x1 * c) + (x0 * s))));
                }
                if (tc.rot < half) {
                    const size_t bytes = static_cast<size_t>(half - tc.rot) * sizeof(__nv_bfloat16);
                    EXPECT_EQ(std::memcmp(&h_out[base + tc.rot], &h_orig[base + tc.rot], bytes), 0);
                    EXPECT_EQ(std::memcmp(&h_out[base + half + tc.rot],
                                          &h_orig[base + half + tc.rot], bytes),
                              0);
                }
                if (tc.stride > tc.hd) {
                    EXPECT_EQ(
                        std::memcmp(&h_out[base + tc.hd], &h_orig[base + tc.hd],
                                    static_cast<size_t>(tc.stride - tc.hd) * sizeof(__nv_bfloat16)),
                        0);
                }
            }
        }
        EXPECT_LE(max_ulp, 1U) << "hd=" << tc.hd;

        // Verify Phase 06 inline helper `rope_apply_head_bf16_inplace` matches row (rows - 1) head 0.
        const size_t last_base = static_cast<size_t>(rows - 1) * tc.heads * tc.stride;
        DevBuf<__nv_bfloat16> d_one(static_cast<size_t>(tc.hd));
        d_one.upload(
            std::vector<__nv_bfloat16>(h_orig.begin() + static_cast<ptrdiff_t>(last_base),
                                       h_orig.begin() + static_cast<ptrdiff_t>(last_base) + tc.hd));
        ASSERT_EQ(launch_pdl(test_rope_head_helper_kernel, dim3(1U), dim3(1U), 0U, st.handle,
                             d_one.ptr, tab, h_pos.back()),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);
        const auto h_one_out = d_one.download();
        EXPECT_EQ(std::memcmp(h_one_out.data(), &h_out[last_base],
                              static_cast<size_t>(tc.hd) * sizeof(__nv_bfloat16)),
                  0);
    }
}

TEST(ElementwiseGpuTest, RmsNormHeadsAndStridedRopeFusedQkvBuffers) {
    StreamGuard st;
    uint32_t rng = 0x778899AAU;
    constexpr int64_t kRows = 8LL;
    const std::vector<int32_t> h_pos = {0, 1, 255, 256, 1023, 4095, 65535, 262143};
    const DevBuf<int32_t> d_pos(h_pos);

    // 1. SWA fused [M=8, 8192]: [16Q x 256 | 8K x 256 | 8V x 256].
    {
        constexpr int kQHeads = 16;
        constexpr int kKHeads = 8;
        constexpr int kHd = 256;
        constexpr int kRot = 128;
        constexpr int64_t kStride = 8192LL;
        constexpr int64_t kKOff = 4096LL;
        constexpr int64_t kVOff = 6144LL;
        constexpr uint16_t kVSentinel = 0xA55AU;

        std::vector<float> h_lo(rope_lo_floats(kRot));
        std::vector<float> h_hi(rope_hi_floats(kRot, 262144LL));
        ASSERT_EQ(build_rope_table(kHd, kRot, 10000.0, 262144LL, h_lo, h_hi), WARP_OK);
        const DevBuf<float> d_lo(h_lo);
        const DevBuf<float> d_hi(h_hi);
        const RopeTab tab{d_lo.ptr, d_hi.ptr, kHd, kRot, 262144LL};

        auto h_buf = make_rand_bf16(static_cast<size_t>(kRows * kStride), rng, -4.0F, 4.0F);
        for (int64_t r = 0; r < kRows; ++r) {
            for (int64_t c = kVOff; c < kStride; ++c) {
                h_buf[static_cast<size_t>((r * kStride) + c)] = bits_to_bf16(kVSentinel);
            }
        }
        const auto h_wq = make_rand_bf16(kHd, rng, 0.25F, 2.0F);
        const auto h_wk = make_rand_bf16(kHd, rng, 0.25F, 2.0F);

        DevBuf<__nv_bfloat16> d_buf(h_buf);
        const DevBuf<__nv_bfloat16> d_wq(h_wq);
        const DevBuf<__nv_bfloat16> d_wk(h_wk);

        ASSERT_EQ(rmsnorm_heads_bf16_to_bf16(d_buf.ptr, d_wq.ptr, WarpElemDType::BF16, true,
                                             d_buf.ptr, kRows, kQHeads, kHd, kStride, kStride, kEps,
                                             st.handle),
                  WARP_OK);
        ASSERT_EQ(rmsnorm_heads_bf16_to_bf16(d_buf.ptr + kKOff, d_wk.ptr, WarpElemDType::BF16, true,
                                             d_buf.ptr + kKOff, kRows, kKHeads, kHd, kStride,
                                             kStride, kEps, st.handle),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);
        const auto h_after_norm = d_buf.download();

        auto check_norm_slice = [&](int64_t col_off, int n_heads,
                                    const std::vector<__nv_bfloat16>& h_w) {
            uint32_t max_ulp = 0U;
            for (int64_t r = 0; r < kRows; ++r) {
                for (int h = 0; h < n_heads; ++h) {
                    const size_t base = static_cast<size_t>((r * kStride) + col_off + (h * kHd));
                    std::vector<double> head_x(kHd);
                    for (int i = 0; i < kHd; ++i) {
                        head_x[i] = static_cast<double>(__bfloat162float(h_buf[base + i]));
                    }
                    const double inv = row_inv_rms_f64(head_x, 0U, kHd);
                    for (int i = 0; i < kHd; ++i) {
                        const double w = static_cast<double>(__bfloat162float(h_w[i]));
                        max_ulp =
                            std::max(max_ulp, bf16_ulp_dist(h_after_norm[base + i],
                                                            f64_to_bf16(head_x[i] * inv * w)));
                    }
                }
            }
            EXPECT_LE(max_ulp, 1U);
        };
        check_norm_slice(0LL, kQHeads, h_wq);
        check_norm_slice(kKOff, kKHeads, h_wk);

        for (int64_t r = 0; r < kRows; ++r) {
            for (int64_t c = kVOff; c < kStride; ++c) {
                ASSERT_EQ(bf16_bits(h_after_norm[static_cast<size_t>((r * kStride) + c)]),
                          kVSentinel);
            }
        }

        ASSERT_EQ(
            rope_apply_bf16(d_buf.ptr, d_pos.ptr, tab, kRows, kQHeads, kHd, kStride, st.handle),
            WARP_OK);
        ASSERT_EQ(rope_apply_bf16(d_buf.ptr + kKOff, d_pos.ptr, tab, kRows, kKHeads, kHd, kStride,
                                  st.handle),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);
        const auto h_after_rope = d_buf.download();

        auto check_rope_slice = [&](int64_t col_off, int n_heads) {
            uint32_t max_ulp = 0U;
            constexpr int kHalf = kHd / 2;
            for (int64_t r = 0; r < kRows; ++r) {
                const int32_t pos = h_pos[static_cast<size_t>(r)];
                for (int h = 0; h < n_heads; ++h) {
                    const size_t base = static_cast<size_t>((r * kStride) + col_off + (h * kHd));
                    for (int j = 0; j < kRot; ++j) {
                        const double ang = static_cast<double>(pos) *
                                           std::pow(10000.0, (-2.0 * static_cast<double>(j)) / kHd);
                        const double c = std::cos(ang);
                        const double s = std::sin(ang);
                        const double x0 =
                            static_cast<double>(__bfloat162float(h_after_norm[base + j]));
                        const double x1 =
                            static_cast<double>(__bfloat162float(h_after_norm[base + kHalf + j]));
                        max_ulp =
                            std::max(max_ulp, bf16_ulp_dist(h_after_rope[base + j],
                                                            f64_to_bf16((x0 * c) - (x1 * s))));
                        max_ulp =
                            std::max(max_ulp, bf16_ulp_dist(h_after_rope[base + kHalf + j],
                                                            f64_to_bf16((x1 * c) + (x0 * s))));
                    }
                }
            }
            EXPECT_LE(max_ulp, 1U);
        };
        check_rope_slice(0LL, kQHeads);
        check_rope_slice(kKOff, kKHeads);

        // Adjacent V sentinel region must remain bit-exact untouched after Q+K rmsnorm and RoPE.
        for (int64_t r = 0; r < kRows; ++r) {
            for (int64_t c = kVOff; c < kStride; ++c) {
                ASSERT_EQ(bf16_bits(h_after_rope[static_cast<size_t>((r * kStride) + c)]),
                          kVSentinel);
            }
        }
    }

    // 2. Global fused [M=8, 8704]: [16Q x 512 | 1V x 512] with proportional RoPE (rotary_pairs=64)
    //    and separate unweighted V-norm pass leaving Q sentinel untouched.
    {
        constexpr int kQHeads = 16;
        constexpr int kHd = 512;
        constexpr int kRot = 64;
        constexpr int kHalf = kHd / 2;
        constexpr int64_t kStride = 8704LL;
        constexpr int64_t kVOff = 8192LL;
        constexpr uint16_t kVSentinel = 0x5AA5U;
        constexpr uint16_t kQSentinel = 0xA55AU;

        std::vector<float> h_lo(rope_lo_floats(kRot));
        std::vector<float> h_hi(rope_hi_floats(kRot, 262144LL));
        ASSERT_EQ(build_rope_table(kHd, kRot, 1000000.0, 262144LL, h_lo, h_hi), WARP_OK);
        const DevBuf<float> d_lo(h_lo);
        const DevBuf<float> d_hi(h_hi);
        const RopeTab tab{d_lo.ptr, d_hi.ptr, kHd, kRot, 262144LL};

        auto h_buf = make_rand_bf16(static_cast<size_t>(kRows * kStride), rng, -4.0F, 4.0F);
        for (int64_t r = 0; r < kRows; ++r) {
            for (int64_t c = kVOff; c < kStride; ++c) {
                h_buf[static_cast<size_t>((r * kStride) + c)] = bits_to_bf16(kVSentinel);
            }
        }
        const auto h_wq = make_rand_bf16(kHd, rng, 0.25F, 2.0F);

        DevBuf<__nv_bfloat16> d_buf(h_buf);
        const DevBuf<__nv_bfloat16> d_wq(h_wq);

        ASSERT_EQ(rmsnorm_heads_bf16_to_bf16(d_buf.ptr, d_wq.ptr, WarpElemDType::BF16, true,
                                             d_buf.ptr, kRows, kQHeads, kHd, kStride, kStride, kEps,
                                             st.handle),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);
        const auto h_after_norm = d_buf.download();

        ASSERT_EQ(
            rope_apply_bf16(d_buf.ptr, d_pos.ptr, tab, kRows, kQHeads, kHd, kStride, st.handle),
            WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);
        const auto h_after_rope = d_buf.download();

        uint32_t max_norm_ulp = 0U;
        uint32_t max_rope_ulp = 0U;
        for (int64_t r = 0; r < kRows; ++r) {
            const int32_t pos = h_pos[static_cast<size_t>(r)];
            for (int h = 0; h < kQHeads; ++h) {
                const size_t base = static_cast<size_t>((r * kStride) + (h * kHd));
                std::vector<double> head_x(kHd);
                for (int i = 0; i < kHd; ++i) {
                    head_x[i] = static_cast<double>(__bfloat162float(h_buf[base + i]));
                }
                const double inv = row_inv_rms_f64(head_x, 0U, kHd);
                for (int i = 0; i < kHd; ++i) {
                    const double w = static_cast<double>(__bfloat162float(h_wq[i]));
                    max_norm_ulp =
                        std::max(max_norm_ulp, bf16_ulp_dist(h_after_norm[base + i],
                                                             f64_to_bf16(head_x[i] * inv * w)));
                }
                for (int j = 0; j < kRot; ++j) {
                    const double ang = static_cast<double>(pos) *
                                       std::pow(1000000.0, (-2.0 * static_cast<double>(j)) / kHd);
                    const double c = std::cos(ang);
                    const double s = std::sin(ang);
                    const double x0 = static_cast<double>(__bfloat162float(h_after_norm[base + j]));
                    const double x1 =
                        static_cast<double>(__bfloat162float(h_after_norm[base + kHalf + j]));
                    max_rope_ulp =
                        std::max(max_rope_ulp, bf16_ulp_dist(h_after_rope[base + j],
                                                             f64_to_bf16((x0 * c) - (x1 * s))));
                    max_rope_ulp =
                        std::max(max_rope_ulp, bf16_ulp_dist(h_after_rope[base + kHalf + j],
                                                             f64_to_bf16((x1 * c) + (x0 * s))));
                }
                // Unrotated 3/4 tail must be bit-exact unchanged from post-norm Q.
                const size_t tail_bytes = static_cast<size_t>(kHalf - kRot) * sizeof(__nv_bfloat16);
                EXPECT_EQ(
                    std::memcmp(&h_after_rope[base + kRot], &h_after_norm[base + kRot], tail_bytes),
                    0);
                EXPECT_EQ(std::memcmp(&h_after_rope[base + kHalf + kRot],
                                      &h_after_norm[base + kHalf + kRot], tail_bytes),
                          0);
            }
            for (int64_t c = kVOff; c < kStride; ++c) {
                ASSERT_EQ(bf16_bits(h_after_rope[static_cast<size_t>((r * kStride) + c)]),
                          kVSentinel);
            }
        }
        EXPECT_LE(max_norm_ulp, 1U);
        EXPECT_LE(max_rope_ulp, 1U);

        // Unweighted strided V-norm on [M=8, 8704] leaves Q sentinel untouched.
        auto h_vbuf = make_rand_bf16(static_cast<size_t>(kRows * kStride), rng, -4.0F, 4.0F);
        for (int64_t r = 0; r < kRows; ++r) {
            for (int64_t c = 0; c < kVOff; ++c) {
                h_vbuf[static_cast<size_t>((r * kStride) + c)] = bits_to_bf16(kQSentinel);
            }
        }
        DevBuf<__nv_bfloat16> d_vbuf(h_vbuf);
        ASSERT_EQ(rmsnorm_heads_bf16_to_bf16(d_vbuf.ptr + kVOff, nullptr, WarpElemDType::BF16,
                                             false, d_vbuf.ptr + kVOff, kRows, 1, kHd, kStride,
                                             kStride, kEps, st.handle),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);
        const auto h_vout = d_vbuf.download();
        uint32_t max_v_ulp = 0U;
        for (int64_t r = 0; r < kRows; ++r) {
            for (int64_t c = 0; c < kVOff; ++c) {
                ASSERT_EQ(bf16_bits(h_vout[static_cast<size_t>((r * kStride) + c)]), kQSentinel);
            }
            const size_t base = static_cast<size_t>((r * kStride) + kVOff);
            std::vector<double> vx(kHd);
            for (int i = 0; i < kHd; ++i) {
                vx[i] = static_cast<double>(__bfloat162float(h_vbuf[base + i]));
            }
            const double inv = row_inv_rms_f64(vx, 0U, kHd);
            for (int i = 0; i < kHd; ++i) {
                max_v_ulp =
                    std::max(max_v_ulp, bf16_ulp_dist(h_vout[base + i], f64_to_bf16(vx[i] * inv)));
            }
        }
        EXPECT_LE(max_v_ulp, 1U);
    }

    // 3. Odd/unaligned scalar fallback for rmsnorm_heads_bf16_to_bf16 (distinct in/out strides).
    {
        constexpr int64_t kOddRows = 4LL;
        constexpr int kHeads = 3;
        constexpr int kHd = 77;
        constexpr int64_t kInStride = 250LL;
        constexpr int64_t kOutStride = 260LL;
        constexpr uint16_t kPadSentinel = 0xA5A5U;

        const auto h_x =
            make_rand_bf16(static_cast<size_t>(kOddRows * kInStride), rng, -3.0F, 3.0F);
        const auto h_w = make_rand_bf16(kHd, rng, 0.2F, 2.5F);
        const DevBuf<__nv_bfloat16> d_x(h_x);
        const DevBuf<__nv_bfloat16> d_w(h_w);
        DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(kOddRows * kOutStride));
        d_out.fill_sentinel();

        ASSERT_EQ(rmsnorm_heads_bf16_to_bf16(d_x.ptr, d_w.ptr, WarpElemDType::BF16, true, d_out.ptr,
                                             kOddRows, kHeads, kHd, kInStride, kOutStride, kEps,
                                             st.handle),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);
        const auto h_out = d_out.download();

        uint32_t max_ulp = 0U;
        for (int64_t r = 0; r < kOddRows; ++r) {
            for (int h = 0; h < kHeads; ++h) {
                const size_t x_base = static_cast<size_t>((r * kInStride) + (h * kHd));
                const size_t o_base = static_cast<size_t>((r * kOutStride) + (h * kHd));
                std::vector<double> hx(kHd);
                for (int i = 0; i < kHd; ++i) {
                    hx[i] = static_cast<double>(__bfloat162float(h_x[x_base + i]));
                }
                const double inv = row_inv_rms_f64(hx, 0U, kHd);
                for (int i = 0; i < kHd; ++i) {
                    const double w = static_cast<double>(__bfloat162float(h_w[i]));
                    max_ulp = std::max(
                        max_ulp, bf16_ulp_dist(h_out[o_base + i], f64_to_bf16(hx[i] * inv * w)));
                }
            }
            for (int64_t c = static_cast<int64_t>(kHeads * kHd); c < kOutStride; ++c) {
                EXPECT_EQ(bf16_bits(h_out[static_cast<size_t>((r * kOutStride) + c)]),
                          kPadSentinel);
            }
        }
        EXPECT_LE(max_ulp, 1U);
    }
}

TEST(ElementwiseGpuTest, EmbedGatherVramAndMappedPinnedHost) {
    StreamGuard st;
    uint32_t rng = 0x0BADF00DU;
    constexpr int64_t kVocab = 64LL;
    const std::vector<int32_t> h_tokens = {0, 17, 63, 5, -1, 64}; // Last 2 verify OOB zeroing.
    const auto rows = static_cast<int64_t>(h_tokens.size());
    DevBuf<int32_t> d_tokens(h_tokens);

    for (const int hidden : std::array<int, 2>{3840, 101}) {
        const size_t tbl_n = static_cast<size_t>(kVocab) * hidden;
        const size_t out_n = static_cast<size_t>(rows) * hidden;
        const auto h_table = make_rand_bf16(tbl_n, rng, -2.0F, 2.0F);
        DevBuf<__nv_bfloat16> d_table(h_table);

        void* pinned = nullptr;
        void* mapped = nullptr;
        ASSERT_EQ(cudaHostAlloc(&pinned, tbl_n * sizeof(__nv_bfloat16), cudaHostAllocMapped),
                  cudaSuccess);
        std::memcpy(pinned, h_table.data(), tbl_n * sizeof(__nv_bfloat16));
        ASSERT_EQ(cudaHostGetDevicePointer(&mapped, pinned, 0U), cudaSuccess);
        DevBuf<float> d_out(out_n);

        for (const float scale : std::array<float, 2>{62.0F, 1.0F}) {
            std::vector<double> ref(out_n, 0.0);
            for (int64_t r = 0; r < rows; ++r) {
                const int32_t tok = h_tokens[static_cast<size_t>(r)];
                if (tok >= 0 && tok < kVocab) {
                    for (int i = 0; i < hidden; ++i) {
                        ref[(static_cast<size_t>(r) * hidden) + i] =
                            static_cast<double>(__bfloat162float(
                                h_table[(static_cast<size_t>(tok) * hidden) + i])) *
                            static_cast<double>(scale);
                    }
                }
            }
            for (const __nv_bfloat16* src : std::array<const __nv_bfloat16*, 2>{
                     d_table.ptr, static_cast<const __nv_bfloat16*>(mapped)}) {
                d_out.fill_sentinel();
                ASSERT_EQ(embed_gather_bf16_to_f32(src, d_tokens.ptr, d_out.ptr, rows, hidden,
                                                   kVocab, scale, st.handle),
                          WARP_OK);
                ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);
                const auto got = d_out.download();
                EXPECT_LT(compute_rel_l2(got, ref), 1.0e-6);
                for (int i = 0; i < hidden; ++i) {
                    EXPECT_EQ(got[(4U * hidden) + i], 0.0F);
                    EXPECT_EQ(got[(5U * hidden) + i], 0.0F);
                }
            }
        }
        ASSERT_EQ(cudaFreeHost(pinned), cudaSuccess);
    }
}

TEST(ElementwiseGpuTest, LogitSoftcapF32AccuracyAndTail) {
    StreamGuard st;
    uint32_t rng = 0xDEADBEEFU;
    constexpr float kCap = 30.0F;
    const std::array<float, 9> ext = {0.0F,   -0.0F,   15.0F,    -15.0F,  30.0F,
                                      -30.0F, 1000.0F, -1000.0F, 10000.0F};

    for (const int64_t count : std::array<int64_t, 2>{262144LL, 262147LL}) {
        auto h_in = make_rand_f32(static_cast<size_t>(count) + 1U, rng, -200.0F, 200.0F);
        h_in[0] = 777.0F;
        for (size_t i = 0U; i < ext.size(); ++i) {
            h_in[i + 1U] = ext[i];
        }
        h_in[static_cast<size_t>(count)] = -10000.0F;
        DevBuf<float> d_buf(h_in.size());

        auto verify_softcap = [&](const std::vector<float>& src, size_t off) {
            d_buf.upload(src);
            ASSERT_EQ(logit_softcap_f32(d_buf.ptr + off, count, kCap, st.handle), WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);
            const auto got = d_buf.download();
            if (off == 1U) {
                EXPECT_EQ(got[0], 777.0F);
            }
            double max_abs = 0.0;
            for (int64_t i = 0; i < count; ++i) {
                const double ref = 30.0 * std::tanh(static_cast<double>(src[off + i]) / 30.0);
                max_abs = std::max(max_abs, std::fabs(static_cast<double>(got[off + i]) - ref));
            }
            EXPECT_LT(max_abs, 1.0e-5) << "off=" << off << " count=" << count;
        };

        std::vector<float> aligned_in(h_in.begin() + 1, h_in.end());
        aligned_in.push_back(0.0F);
        verify_softcap(aligned_in, 0U);
        verify_softcap(h_in, 1U);
    }
}

TEST(ElementwiseGpuTest, PdlScopeChainAndCudaGraphBitExact) {
    StreamGuard st;
    uint32_t rng = 0x2468ACE0U;
    constexpr int64_t kRows = 2LL;
    constexpr int kHidden = 512;
    constexpr int kFfn = 256;
    constexpr int64_t kVocab = 16LL;

    const auto h_table = make_rand_bf16(static_cast<size_t>(kVocab * kHidden), rng, -2.0F, 2.0F);
    const auto h_w = make_rand_bf16(kHidden, rng, 0.5F, 1.5F);
    const std::vector<__nv_bfloat16> h_sc = {f64_to_bf16(0.5)};
    const std::vector<int32_t> h_tokens = {3, 11};
    const std::vector<int32_t> h_pos = {5, 300};
    std::vector<float> h_lo(rope_lo_floats(128));
    std::vector<float> h_hi(rope_hi_floats(128, 1024LL));
    ASSERT_EQ(build_rope_table(256, 128, 10000.0, 1024LL, h_lo, h_hi), WARP_OK);

    DevBuf<__nv_bfloat16> d_table(h_table);
    DevBuf<__nv_bfloat16> d_w(h_w);
    DevBuf<__nv_bfloat16> d_sc(h_sc);
    DevBuf<int32_t> d_tokens(h_tokens);
    DevBuf<int32_t> d_pos(h_pos);
    DevBuf<float> d_lo(h_lo);
    DevBuf<float> d_hi(h_hi);
    const RopeTab tab{d_lo.ptr, d_hi.ptr, 256, 128, 1024LL};

    DevBuf<float> d_res(kRows * kHidden);
    DevBuf<__nv_bfloat16> d_norm(kRows * kHidden);
    DevBuf<__nv_bfloat16> d_next(kRows * kHidden);
    DevBuf<__nv_bfloat16> d_geglu(kRows * kFfn);

    auto run_chain = [&](cudaStream_t stream) {
        const warp::PdlScope scope;
        ASSERT_TRUE(warp::pdl_thread_state().first_plain);
        ASSERT_EQ(embed_gather_bf16_to_f32(d_table.ptr, d_tokens.ptr, d_res.ptr, kRows, kHidden,
                                           kVocab, 62.0F, stream),
                  WARP_OK);
        ASSERT_FALSE(warp::pdl_thread_state().first_plain);
        ASSERT_EQ(rmsnorm_f32_to_bf16(d_res.ptr, d_w.ptr, WarpElemDType::BF16, d_norm.ptr, kRows,
                                      kHidden, kEps, stream),
                  WARP_OK);
        ASSERT_EQ(rope_apply_bf16(d_norm.ptr, d_pos.ptr, tab, kRows, 2, 256, stream), WARP_OK);
        ASSERT_EQ(geglu_bf16(d_norm.ptr, d_geglu.ptr, kRows, kFfn, stream), WARP_OK);
        ASSERT_EQ(residual_add_rmsnorm(d_res.ptr, d_norm.ptr, d_w.ptr, WarpElemDType::BF16, kRows,
                                       kHidden, kEps, stream),
                  WARP_OK);
        warp::pdl_mark_plain_boundary();
        ASSERT_TRUE(warp::pdl_thread_state().first_plain);
        ASSERT_EQ(residual_add_rmsnorm_scale_next_norm(
                      d_res.ptr, d_norm.ptr, d_w.ptr, WarpElemDType::BF16, d_sc.ptr,
                      WarpElemDType::BF16, d_w.ptr, WarpElemDType::BF16, d_next.ptr, kRows, kHidden,
                      kEps, stream),
                  WARP_OK);
        ASSERT_FALSE(warp::pdl_thread_state().first_plain);
        ASSERT_EQ(logit_softcap_f32(d_res.ptr, kRows * kHidden, 30.0F, stream), WARP_OK);
    };

    d_res.fill_sentinel();
    d_norm.fill_sentinel();
    d_next.fill_sentinel();
    d_geglu.fill_sentinel();
    run_chain(st.handle);
    ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);
    const auto eager_res = d_res.download();
    const auto eager_next = d_next.download();

    d_res.fill_sentinel();
    d_norm.fill_sentinel();
    d_next.fill_sentinel();
    d_geglu.fill_sentinel();
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    ASSERT_EQ(cudaStreamBeginCapture(st.handle, cudaStreamCaptureModeThreadLocal), cudaSuccess);
    run_chain(st.handle);
    ASSERT_EQ(cudaStreamEndCapture(st.handle, &graph), cudaSuccess);
    ASSERT_EQ(cudaGraphInstantiate(&graph_exec, graph, 0U), cudaSuccess);
    ASSERT_EQ(cudaGraphLaunch(graph_exec, st.handle), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);
    const auto graph_res = d_res.download();
    const auto graph_next = d_next.download();
    EXPECT_EQ(std::memcmp(eager_res.data(), graph_res.data(), eager_res.size() * sizeof(float)), 0);
    EXPECT_EQ(std::memcmp(eager_next.data(), graph_next.data(),
                          eager_next.size() * sizeof(__nv_bfloat16)),
              0);
    ASSERT_EQ(cudaGraphExecDestroy(graph_exec), cudaSuccess);
    ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
}

TEST(ElementwiseGpuTest, NegativeLauncherGuardsLeaveSentinelUntouched) {
    StreamGuard st;
    DevBuf<float> d_f32(64U);
    DevBuf<__nv_bfloat16> d_bf16(64U);
    DevBuf<int32_t> d_i32(4U);
    DevBuf<int> d_dummy(1U);
    d_f32.fill_sentinel();
    d_bf16.fill_sentinel();
    const auto bf16_before = d_bf16.download();
    const auto f32_before = d_f32.download();

    const RopeTab bad_tab{nullptr, nullptr, 64, 16, 128};
    const RopeTab ok_tab{d_f32.ptr, d_f32.ptr, 64, 16, 128};
    const RopeTab misalign_lo_tab{d_f32.ptr + 1, d_f32.ptr, 64, 16, 128};
    const RopeTab misalign_hi_tab{d_f32.ptr, d_f32.ptr + 1, 64, 16, 128};
    const std::array<warp_status_t, 30> bad_calls = {
        rmsnorm_f32_to_bf16(d_f32.ptr, d_bf16.ptr, WarpElemDType::F32, d_bf16.ptr, 1, 64, kEps,
                            st.handle),
        rmsnorm_f32_to_bf16(d_f32.ptr, d_bf16.ptr, WarpElemDType::F16, d_bf16.ptr, 1, 64, kEps,
                            st.handle),
        rmsnorm_bf16_to_bf16(d_bf16.ptr, d_bf16.ptr, WarpElemDType::F32, true, d_bf16.ptr, 1, 64,
                             kEps, st.handle),
        rmsnorm_bf16_to_bf16(d_bf16.ptr, nullptr, WarpElemDType::BF16, true, d_bf16.ptr, 1, 64,
                             kEps, st.handle),
        rmsnorm_heads_bf16_to_bf16(d_bf16.ptr, d_bf16.ptr, WarpElemDType::BF16, true, d_bf16.ptr, 1,
                                   0, 32, 32, 32, kEps, st.handle),
        rmsnorm_heads_bf16_to_bf16(d_bf16.ptr, d_bf16.ptr, WarpElemDType::BF16, true, d_bf16.ptr, 1,
                                   2, 32, 63, 64, kEps, st.handle),
        rmsnorm_heads_bf16_to_bf16(d_bf16.ptr, d_bf16.ptr, WarpElemDType::BF16, true, d_bf16.ptr, 1,
                                   2, 32, 64, 63, kEps, st.handle),
        rmsnorm_heads_bf16_to_bf16(d_bf16.ptr, d_bf16.ptr, WarpElemDType::F32, true, d_bf16.ptr, 1,
                                   2, 32, 64, 64, kEps, st.handle),
        residual_add_rmsnorm(d_f32.ptr, d_bf16.ptr, d_bf16.ptr, WarpElemDType::F32, 1, 64, kEps,
                             st.handle),
        residual_add_rmsnorm_scale(d_f32.ptr, d_bf16.ptr, d_bf16.ptr, WarpElemDType::BF16,
                                   d_bf16.ptr, WarpElemDType::F32, 1, 64, kEps, st.handle),
        residual_add_rmsnorm_scale_next_norm(
            d_f32.ptr, d_bf16.ptr, d_bf16.ptr, WarpElemDType::BF16, d_bf16.ptr, WarpElemDType::BF16,
            d_bf16.ptr, WarpElemDType::F16, d_bf16.ptr, 1, 64, kEps, st.handle),
        rmsnorm_f32_to_bf16(nullptr, d_bf16.ptr, WarpElemDType::BF16, d_bf16.ptr, 1, 64, kEps,
                            st.handle),
        rmsnorm_f32_to_bf16(d_f32.ptr, d_bf16.ptr, WarpElemDType::BF16, d_bf16.ptr, 0, 64, kEps,
                            st.handle),
        rmsnorm_f32_to_bf16(d_f32.ptr, d_bf16.ptr, WarpElemDType::BF16, d_bf16.ptr, 1, 64, -1.0F,
                            st.handle),
        geglu_bf16(nullptr, d_bf16.ptr, 1, 32, st.handle),
        geglu_bf16(d_bf16.ptr, d_bf16.ptr, 0, 32, st.handle),
        geglu_bf16(d_bf16.ptr, d_bf16.ptr, 1, 0, st.handle),
        rope_apply_bf16(d_bf16.ptr, d_i32.ptr, bad_tab, 1, 1, 64, st.handle),
        rope_apply_bf16(d_bf16.ptr, d_i32.ptr, ok_tab, 1, 1, 32, st.handle),
        rope_apply_bf16(d_bf16.ptr, d_i32.ptr, misalign_lo_tab, 1, 1, 64, st.handle),
        rope_apply_bf16(d_bf16.ptr, d_i32.ptr, misalign_hi_tab, 1, 1, 64, st.handle),
        rope_apply_bf16(d_bf16.ptr, d_i32.ptr, ok_tab, 1, 2, 64, -1LL, st.handle),
        rope_apply_bf16(d_bf16.ptr, d_i32.ptr, ok_tab, 1, 2, 64, 127LL, st.handle),
        embed_gather_bf16_to_f32(nullptr, d_i32.ptr, d_f32.ptr, 1, 64, 16, 1.0F, st.handle),
        embed_gather_bf16_to_f32(d_bf16.ptr, d_i32.ptr, d_f32.ptr, 1, 64, 0, 1.0F, st.handle),
        embed_gather_bf16_to_f32(d_bf16.ptr, d_i32.ptr, d_f32.ptr, 1, 64, 16,
                                 std::numeric_limits<float>::infinity(), st.handle),
        logit_softcap_f32(nullptr, 64, 30.0F, st.handle),
        logit_softcap_f32(d_f32.ptr, 0, 30.0F, st.handle),
        logit_softcap_f32(d_f32.ptr, 64, 0.0F, st.handle),
        launch_pdl(dummy_pdl_kernel, dim3(1U), dim3(1U), kMaxDynamicSmemBytes + 1U, st.handle,
                   d_dummy.ptr),
    };
    for (size_t i = 0U; i < bad_calls.size(); ++i) {
        EXPECT_EQ(bad_calls[i], WARP_ERR_INVALID_ARG) << "negative case " << i;
    }

    ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);
    const auto bf16_after = d_bf16.download();
    const auto f32_after = d_f32.download();
    EXPECT_EQ(std::memcmp(bf16_before.data(), bf16_after.data(),
                          bf16_before.size() * sizeof(__nv_bfloat16)),
              0);
    EXPECT_EQ(std::memcmp(f32_before.data(), f32_after.data(), f32_before.size() * sizeof(float)),
              0);
}

TEST(ElementwiseGpuTest, SwiGluBf16FusedSeparatePdlGraphAndNegativeGuards) {
    StreamGuard st;
    uint32_t rng = 0x61C88647U;

    auto silu_f64 = [](double g) noexcept -> double {
        if (g >= 0.0) {
            return g / (1.0 + std::exp(-g));
        }
        const double e = std::exp(g);
        return (g * e) / (1.0 + e);
    };

    const std::array<float, 12> ext = {0.0F,   -0.0F,  -1.0F,   1.0F,   -10.0F,   10.0F,
                                       -88.0F, -90.0F, -100.0F, 100.0F, -1000.0F, 1000.0F};

    for (const int ffn : std::array<int, 2>{9216, 131}) {
        constexpr int64_t kRows = 2LL;
        const size_t in_n = static_cast<size_t>(kRows) * static_cast<size_t>(ffn) * 2U;
        const size_t out_n = static_cast<size_t>(kRows) * static_cast<size_t>(ffn);
        auto h_gu = make_rand_bf16(in_n, rng, -8.0F, 8.0F);
        for (size_t i = 0U; i < ext.size(); ++i) {
            h_gu[i] = (i == 1U) ? bits_to_bf16(0x8000U) : __float2bfloat16_rn(ext[i]);
            h_gu[static_cast<size_t>(ffn) + i] = f64_to_bf16(1.25);
        }

        std::vector<__nv_bfloat16> h_gate(out_n);
        std::vector<__nv_bfloat16> h_up(out_n);
        for (int64_t r = 0; r < kRows; ++r) {
            const size_t src_g = static_cast<size_t>(r) * static_cast<size_t>(ffn) * 2U;
            const size_t dst = static_cast<size_t>(r) * static_cast<size_t>(ffn);
            std::copy_n(h_gu.begin() + static_cast<ptrdiff_t>(src_g), ffn,
                        h_gate.begin() + static_cast<ptrdiff_t>(dst));
            std::copy_n(h_gu.begin() + static_cast<ptrdiff_t>(src_g + ffn), ffn,
                        h_up.begin() + static_cast<ptrdiff_t>(dst));
        }

        const DevBuf<__nv_bfloat16> d_gu(h_gu);
        const DevBuf<__nv_bfloat16> d_gate(h_gate);
        const DevBuf<__nv_bfloat16> d_up(h_up);
        DevBuf<__nv_bfloat16> d_out_fused(out_n);
        DevBuf<__nv_bfloat16> d_out_sep(out_n);
        d_out_fused.fill_sentinel();
        d_out_sep.fill_sentinel();

        ASSERT_EQ(swiglu_bf16(d_gu.ptr, d_out_fused.ptr, kRows, ffn, st.handle), WARP_OK);
        ASSERT_EQ(swiglu_bf16(d_gate.ptr, d_up.ptr, d_out_sep.ptr, kRows, ffn, st.handle), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);

        const auto h_out_fused = d_out_fused.download();
        const auto h_out_sep = d_out_sep.download();
        EXPECT_EQ(std::memcmp(h_out_fused.data(), h_out_sep.data(), out_n * sizeof(__nv_bfloat16)),
                  0)
            << "fused vs separate mismatch at ffn=" << ffn;

        uint32_t max_ulp = 0U;
        for (int64_t r = 0; r < kRows; ++r) {
            for (int i = 0; i < ffn; ++i) {
                const size_t oi = (static_cast<size_t>(r) * static_cast<size_t>(ffn)) + i;
                const double g = static_cast<double>(__bfloat162float(h_gate[oi]));
                const double u = static_cast<double>(__bfloat162float(h_up[oi]));
                ASSERT_TRUE(std::isfinite(__bfloat162float(h_out_fused[oi])));
                max_ulp =
                    std::max(max_ulp, bf16_ulp_dist(h_out_fused[oi], f64_to_bf16(silu_f64(g) * u)));
            }
        }
        EXPECT_LE(max_ulp, 1U) << "ffn=" << ffn;
    }

    // PdlScope + CUDA Graph capture bit-exactness vs eager (fused & separate).
    {
        constexpr int64_t kRows = 2LL;
        constexpr int kFfn = 9216;
        const auto h_gu = make_rand_bf16(static_cast<size_t>(kRows * kFfn * 2LL), rng, -6.0F, 6.0F);
        const auto h_g = make_rand_bf16(static_cast<size_t>(kRows * kFfn), rng, -6.0F, 6.0F);
        const auto h_u = make_rand_bf16(static_cast<size_t>(kRows * kFfn), rng, -6.0F, 6.0F);
        const DevBuf<__nv_bfloat16> d_gu(h_gu);
        const DevBuf<__nv_bfloat16> d_g(h_g);
        const DevBuf<__nv_bfloat16> d_u(h_u);
        DevBuf<__nv_bfloat16> d_of_eager(static_cast<size_t>(kRows * kFfn));
        DevBuf<__nv_bfloat16> d_os_eager(static_cast<size_t>(kRows * kFfn));
        DevBuf<__nv_bfloat16> d_of_graph(static_cast<size_t>(kRows * kFfn));
        DevBuf<__nv_bfloat16> d_os_graph(static_cast<size_t>(kRows * kFfn));

        auto run = [&](DevBuf<__nv_bfloat16>& of, DevBuf<__nv_bfloat16>& os, cudaStream_t s) {
            const warp::PdlScope scope;
            ASSERT_EQ(swiglu_bf16(d_gu.ptr, of.ptr, kRows, kFfn, s), WARP_OK);
            ASSERT_EQ(swiglu_bf16(d_g.ptr, d_u.ptr, os.ptr, kRows, kFfn, s), WARP_OK);
        };

        d_of_eager.fill_sentinel();
        d_os_eager.fill_sentinel();
        run(d_of_eager, d_os_eager, st.handle);
        ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);

        d_of_graph.fill_sentinel();
        d_os_graph.fill_sentinel();
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t graph_exec = nullptr;
        ASSERT_EQ(cudaStreamBeginCapture(st.handle, cudaStreamCaptureModeThreadLocal), cudaSuccess);
        run(d_of_graph, d_os_graph, st.handle);
        ASSERT_EQ(cudaStreamEndCapture(st.handle, &graph), cudaSuccess);
        ASSERT_EQ(cudaGraphInstantiate(&graph_exec, graph, 0U), cudaSuccess);
        ASSERT_EQ(cudaGraphLaunch(graph_exec, st.handle), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);

        const auto ef = d_of_eager.download();
        const auto gf = d_of_graph.download();
        const auto es = d_os_eager.download();
        const auto gs = d_os_graph.download();
        EXPECT_EQ(std::memcmp(ef.data(), gf.data(), ef.size() * sizeof(__nv_bfloat16)), 0);
        EXPECT_EQ(std::memcmp(es.data(), gs.data(), es.size() * sizeof(__nv_bfloat16)), 0);
        ASSERT_EQ(cudaGraphExecDestroy(graph_exec), cudaSuccess);
        ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
    }

    // Negative guards leave sentinel untouched.
    {
        DevBuf<__nv_bfloat16> d_buf(64U);
        d_buf.fill_sentinel();
        const auto before = d_buf.download();
        EXPECT_EQ(swiglu_bf16(nullptr, d_buf.ptr, 1LL, 32, st.handle), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(swiglu_bf16(d_buf.ptr, nullptr, 1LL, 32, st.handle), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(swiglu_bf16(d_buf.ptr, d_buf.ptr, 0LL, 32, st.handle), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(swiglu_bf16(d_buf.ptr, d_buf.ptr, 1LL, 0, st.handle), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(swiglu_bf16(nullptr, d_buf.ptr, d_buf.ptr, 1LL, 32, st.handle),
                  WARP_ERR_INVALID_ARG);
        EXPECT_EQ(swiglu_bf16(d_buf.ptr, nullptr, d_buf.ptr, 1LL, 32, st.handle),
                  WARP_ERR_INVALID_ARG);
        EXPECT_EQ(swiglu_bf16(d_buf.ptr, d_buf.ptr, nullptr, 1LL, 32, st.handle),
                  WARP_ERR_INVALID_ARG);
        EXPECT_EQ(swiglu_bf16(d_buf.ptr, d_buf.ptr, d_buf.ptr, 0LL, 32, st.handle),
                  WARP_ERR_INVALID_ARG);
        EXPECT_EQ(swiglu_bf16(d_buf.ptr, d_buf.ptr, d_buf.ptr, 1LL, -8, st.handle),
                  WARP_ERR_INVALID_ARG);
        ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);
        const auto after = d_buf.download();
        EXPECT_EQ(std::memcmp(before.data(), after.data(), before.size() * sizeof(__nv_bfloat16)),
                  0);
    }
}

TEST(ElementwiseGpuTest, RmsNormWeightOffsetOnePlusWAndRedControl) {
    StreamGuard st;
    uint32_t rng = 0x99887766U;

    // 1. rmsnorm_f32_to_bf16 across cached (2560), vec (4608), and scalar (131) paths.
    for (const int hidden : std::array<int, 3>{2560, 4608, 131}) {
        constexpr int64_t kRows = 3LL;
        const size_t total = static_cast<size_t>(kRows) * static_cast<size_t>(hidden);
        const auto h_x = make_rand_f32(total, rng, -3.5F, 3.5F);
        const auto h_w = make_rand_bf16(static_cast<size_t>(hidden), rng, -0.5F, 0.5F);
        const std::vector<double> x_f64(h_x.begin(), h_x.end());

        const DevBuf<float> d_x(h_x);
        const DevBuf<__nv_bfloat16> d_w(h_w);
        DevBuf<__nv_bfloat16> d_out_off(total);
        DevBuf<__nv_bfloat16> d_out_zero_def(total);
        DevBuf<__nv_bfloat16> d_out_zero_exp(total);
        d_out_off.fill_sentinel();
        d_out_zero_def.fill_sentinel();
        d_out_zero_exp.fill_sentinel();

        ASSERT_EQ(rmsnorm_f32_to_bf16(d_x.ptr, d_w.ptr, WarpElemDType::BF16, d_out_off.ptr, kRows,
                                      hidden, kEps, st.handle, 1.0F),
                  WARP_OK);
        ASSERT_EQ(rmsnorm_f32_to_bf16(d_x.ptr, d_w.ptr, WarpElemDType::BF16, d_out_zero_def.ptr,
                                      kRows, hidden, kEps, st.handle),
                  WARP_OK);
        ASSERT_EQ(rmsnorm_f32_to_bf16(d_x.ptr, d_w.ptr, WarpElemDType::BF16, d_out_zero_exp.ptr,
                                      kRows, hidden, kEps, st.handle, 0.0F),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);

        const auto h_off = d_out_off.download();
        const auto h_zdef = d_out_zero_def.download();
        const auto h_zexp = d_out_zero_exp.download();
        EXPECT_EQ(std::memcmp(h_zdef.data(), h_zexp.data(), total * sizeof(__nv_bfloat16)), 0);

        uint32_t max_ulp = 0U;
        uint32_t zero_offset_disagree = 0U;
        for (int64_t r = 0; r < kRows; ++r) {
            const size_t off = static_cast<size_t>(r) * static_cast<size_t>(hidden);
            const double inv = row_inv_rms_f64(x_f64, off, hidden);
            for (int i = 0; i < hidden; ++i) {
                const double w = static_cast<double>(__bfloat162float(h_w[i]));
                max_ulp =
                    std::max(max_ulp, bf16_ulp_dist(h_off[off + i],
                                                    f64_to_bf16(x_f64[off + i] * inv * (1.0 + w))));
                if (bf16_ulp_dist(h_off[off + i], h_zdef[off + i]) > 1U) {
                    ++zero_offset_disagree;
                }
            }
        }
        EXPECT_LE(max_ulp, 1U) << "f32_to_bf16 hidden=" << hidden;
        EXPECT_GT(zero_offset_disagree, total / 2U); // Red control: (1 + w) != w.
    }

    // 2. rmsnorm_bf16_to_bf16 across warp (256), cached (2560), vec (4608), and scalar (77).
    for (const int hidden : std::array<int, 4>{256, 2560, 4608, 77}) {
        constexpr int64_t kRows = 4LL;
        const size_t total = static_cast<size_t>(kRows) * static_cast<size_t>(hidden);
        const auto h_x = make_rand_bf16(total, rng, -4.0F, 4.0F);
        const auto h_w = make_rand_bf16(static_cast<size_t>(hidden), rng, -0.5F, 0.5F);
        std::vector<double> x_f64(total);
        for (size_t i = 0U; i < total; ++i) {
            x_f64[i] = static_cast<double>(__bfloat162float(h_x[i]));
        }

        const DevBuf<__nv_bfloat16> d_x(h_x);
        const DevBuf<__nv_bfloat16> d_w(h_w);
        DevBuf<__nv_bfloat16> d_out_off(total);
        DevBuf<__nv_bfloat16> d_out_zero(total);
        d_out_off.fill_sentinel();
        d_out_zero.fill_sentinel();

        ASSERT_EQ(rmsnorm_bf16_to_bf16(d_x.ptr, d_w.ptr, WarpElemDType::BF16, true, d_out_off.ptr,
                                       kRows, hidden, kEps, st.handle, 1.0F),
                  WARP_OK);
        ASSERT_EQ(rmsnorm_bf16_to_bf16(d_x.ptr, d_w.ptr, WarpElemDType::BF16, true, d_out_zero.ptr,
                                       kRows, hidden, kEps, st.handle, 0.0F),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);

        const auto h_off = d_out_off.download();
        const auto h_zero = d_out_zero.download();
        uint32_t max_ulp = 0U;
        uint32_t zero_offset_disagree = 0U;
        for (int64_t r = 0; r < kRows; ++r) {
            const size_t off = static_cast<size_t>(r) * static_cast<size_t>(hidden);
            const double inv = row_inv_rms_f64(x_f64, off, hidden);
            for (int i = 0; i < hidden; ++i) {
                const double w = static_cast<double>(__bfloat162float(h_w[i]));
                max_ulp =
                    std::max(max_ulp, bf16_ulp_dist(h_off[off + i],
                                                    f64_to_bf16(x_f64[off + i] * inv * (1.0 + w))));
                if (bf16_ulp_dist(h_off[off + i], h_zero[off + i]) > 1U) {
                    ++zero_offset_disagree;
                }
            }
        }
        EXPECT_LE(max_ulp, 1U) << "bf16_to_bf16 hidden=" << hidden;
        EXPECT_GT(zero_offset_disagree, total / 2U);
    }

    // 3. rmsnorm_heads_bf16_to_bf16 strided (warp 256 & scalar 77) with weight_offset = 1.0F.
    for (const int hd : std::array<int, 2>{256, 77}) {
        constexpr int64_t kRows = 4LL;
        constexpr int kHeads = 4;
        const int64_t stride = (hd == 256) ? 2048LL : 320LL;
        const auto h_x = make_rand_bf16(static_cast<size_t>(kRows * stride), rng, -3.0F, 3.0F);
        const auto h_w = make_rand_bf16(static_cast<size_t>(hd), rng, -0.5F, 0.5F);
        const DevBuf<__nv_bfloat16> d_x(h_x);
        const DevBuf<__nv_bfloat16> d_w(h_w);
        DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(kRows * stride));
        d_out.fill_sentinel();

        ASSERT_EQ(rmsnorm_heads_bf16_to_bf16(d_x.ptr, d_w.ptr, WarpElemDType::BF16, true, d_out.ptr,
                                             kRows, kHeads, hd, stride, stride, kEps, st.handle,
                                             1.0F),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);
        const auto h_out = d_out.download();

        uint32_t max_ulp = 0U;
        for (int64_t r = 0; r < kRows; ++r) {
            for (int h = 0; h < kHeads; ++h) {
                const size_t base = static_cast<size_t>((r * stride) + (h * hd));
                std::vector<double> hx(static_cast<size_t>(hd));
                for (int i = 0; i < hd; ++i) {
                    hx[i] = static_cast<double>(__bfloat162float(h_x[base + i]));
                }
                const double inv = row_inv_rms_f64(hx, 0U, hd);
                for (int i = 0; i < hd; ++i) {
                    const double w = static_cast<double>(__bfloat162float(h_w[i]));
                    max_ulp =
                        std::max(max_ulp, bf16_ulp_dist(h_out[base + i],
                                                        f64_to_bf16(hx[i] * inv * (1.0 + w))));
                }
            }
        }
        EXPECT_LE(max_ulp, 1U) << "heads hd=" << hd;
    }

    // 4. Reject non-finite weight_offset (NaN, +Inf, -Inf) on all 3 RMSNorm launchers.
    {
        const float kNan = std::numeric_limits<float>::quiet_NaN();
        const float kInf = std::numeric_limits<float>::infinity();
        const DevBuf<float> d_f32(64U);
        const DevBuf<__nv_bfloat16> d_bf16(64U);
        DevBuf<__nv_bfloat16> d_out(64U);
        d_out.fill_sentinel();
        const auto before = d_out.download();
        for (const float bad_off : {kNan, kInf, -kInf}) {
            EXPECT_EQ(rmsnorm_f32_to_bf16(d_f32.ptr, d_bf16.ptr, WarpElemDType::BF16, d_out.ptr,
                                          1LL, 64, kEps, st.handle, bad_off),
                      WARP_ERR_INVALID_ARG);
            EXPECT_EQ(rmsnorm_bf16_to_bf16(d_bf16.ptr, d_bf16.ptr, WarpElemDType::BF16, true,
                                           d_out.ptr, 1LL, 64, kEps, st.handle, bad_off),
                      WARP_ERR_INVALID_ARG);
            EXPECT_EQ(rmsnorm_heads_bf16_to_bf16(d_bf16.ptr, d_bf16.ptr, WarpElemDType::BF16, true,
                                                 d_out.ptr, 1LL, 2, 32, 64LL, 64LL, kEps, st.handle,
                                                 bad_off),
                      WARP_ERR_INVALID_ARG);
        }
        ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);
        const auto after = d_out.download();
        EXPECT_EQ(std::memcmp(before.data(), after.data(), before.size() * sizeof(__nv_bfloat16)),
                  0);
    }
}

TEST(ElementwiseGpuTest, ParallelFfnInputsF32AllPathsDtypesAndStandaloneParity) {
    StreamGuard st;
    uint32_t rng = 0x16031111U;

    auto make_rand_f16 = [&](size_t n, float lo, float hi) {
        std::vector<__half> v(n);
        for (__half& x : v) {
            x = __float2half_rn(rand_range(rng, lo, hi));
        }
        return v;
    };

    struct DtypeCombo {
        WarpElemDType d1;
        WarpElemDType d2;
        WarpElemDType dr;
    };
    const std::array<DtypeCombo, 3> combos = {{
        {WarpElemDType::BF16, WarpElemDType::BF16, WarpElemDType::F32},
        {WarpElemDType::F32, WarpElemDType::F16, WarpElemDType::BF16},
        {WarpElemDType::F16, WarpElemDType::F32, WarpElemDType::F16},
    }};

    for (const int hidden : std::array<int, 3>{2816, 4608, 131}) {
        constexpr int64_t kRows = 4LL;
        const size_t total = static_cast<size_t>(kRows) * static_cast<size_t>(hidden);
        auto h_x = make_rand_f32(total, rng, -3.5F, 3.5F);
        // Zero out row 0 to validate eps == 0.0F safe_inv_rms handling as well.
        std::fill_n(h_x.begin(), hidden, 0.0F);
        const std::vector<double> x_f64(h_x.begin(), h_x.end());

        const auto h_w_bf16 = make_rand_bf16(static_cast<size_t>(hidden), rng, -1.5F, 2.0F);
        const auto h_w_f32 = make_rand_f32(static_cast<size_t>(hidden), rng, 0.25F, 1.75F);
        const auto h_w_f16 = make_rand_f16(static_cast<size_t>(hidden), -1.0F, 1.5F);

        const DevBuf<float> d_x(h_x);
        const DevBuf<__nv_bfloat16> d_w_bf16(h_w_bf16);
        const DevBuf<float> d_w_f32(h_w_f32);
        const DevBuf<__half> d_w_f16(h_w_f16);
        DevBuf<__nv_bfloat16> d_o1(total);
        DevBuf<__nv_bfloat16> d_o2(total);
        DevBuf<__nv_bfloat16> d_or(total);

        auto weight_ptr = [&](WarpElemDType dt) -> const void* {
            if (dt == WarpElemDType::BF16) {
                return d_w_bf16.ptr;
            }
            if (dt == WarpElemDType::F32) {
                return d_w_f32.ptr;
            }
            return d_w_f16.ptr;
        };
        auto weight_val = [&](WarpElemDType dt, int i) -> double {
            if (dt == WarpElemDType::BF16) {
                return static_cast<double>(__bfloat162float(h_w_bf16[i]));
            }
            if (dt == WarpElemDType::F32) {
                return static_cast<double>(h_w_f32[i]);
            }
            return static_cast<double>(__half2float(h_w_f16[i]));
        };

        for (const DtypeCombo& cb : combos) {
            for (const float eps : {kEps, 0.0F}) {
                const float w_off = (cb.d1 == WarpElemDType::F16) ? 1.0F : 0.0F;
                d_o1.fill_sentinel();
                d_o2.fill_sentinel();
                d_or.fill_sentinel();

                const ParallelFfnInputsF32Params p{
                    .x_residual_f32 = d_x.ptr,
                    .w_pre_ffw_1 = weight_ptr(cb.d1),
                    .w_pre_ffw_1_dtype = cb.d1,
                    .w_pre_ffw_2 = weight_ptr(cb.d2),
                    .w_pre_ffw_2_dtype = cb.d2,
                    .w_router_scale = weight_ptr(cb.dr),
                    .w_router_scale_dtype = cb.dr,
                    .out_pre_ffw_1 = d_o1.ptr,
                    .out_pre_ffw_2 = d_o2.ptr,
                    .out_router_bf16 = d_or.ptr,
                    .rows = kRows,
                    .hidden_dim = hidden,
                    .eps = eps,
                    .weight_offset = w_off,
                };
                ASSERT_EQ(parallel_ffn_inputs_f32(p, st.handle), WARP_OK);
                ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);

                const auto got1 = d_o1.download();
                const auto got2 = d_o2.download();
                const auto gotr = d_or.download();

                const double inv_sqrt_h = 1.0 / std::sqrt(static_cast<double>(hidden));
                uint32_t max_u1 = 0U;
                uint32_t max_u2 = 0U;
                uint32_t max_ur = 0U;
                size_t red_offset_diffs = 0U;
                for (int64_t r = 0LL; r < kRows; ++r) {
                    const size_t off = static_cast<size_t>(r) * static_cast<size_t>(hidden);
                    double ss = 0.0;
                    for (int i = 0; i < hidden; ++i) {
                        ss += x_f64[off + i] * x_f64[off + i];
                    }
                    const double mean_sq =
                        (ss / static_cast<double>(hidden)) + static_cast<double>(eps);
                    const double inv = (mean_sq > 0.0) ? (1.0 / std::sqrt(mean_sq)) : 0.0;
                    for (int i = 0; i < hidden; ++i) {
                        const double xv = x_f64[off + i];
                        const double w1 = weight_val(cb.d1, i) + static_cast<double>(w_off);
                        const double w2 = weight_val(cb.d2, i) + static_cast<double>(w_off);
                        const double wr = weight_val(cb.dr, i);
                        ASSERT_TRUE(std::isfinite(__bfloat162float(got1[off + i])));
                        ASSERT_TRUE(std::isfinite(__bfloat162float(got2[off + i])));
                        ASSERT_TRUE(std::isfinite(__bfloat162float(gotr[off + i])));
                        max_u1 = std::max(max_u1,
                                          bf16_ulp_dist(got1[off + i], f64_to_bf16(xv * inv * w1)));
                        max_u2 = std::max(max_u2,
                                          bf16_ulp_dist(got2[off + i], f64_to_bf16(xv * inv * w2)));
                        max_ur = std::max(
                            max_ur,
                            bf16_ulp_dist(gotr[off + i], f64_to_bf16(xv * inv * inv_sqrt_h * wr)));
                        if (w_off != 0.0F && r > 0LL &&
                            bf16_ulp_dist(got1[off + i],
                                          f64_to_bf16(xv * inv * weight_val(cb.d1, i))) > 1U) {
                            ++red_offset_diffs;
                        }
                    }
                }
                EXPECT_LE(max_u1, 1U) << "hidden=" << hidden << " eps=" << eps;
                EXPECT_LE(max_u2, 1U) << "hidden=" << hidden << " eps=" << eps;
                EXPECT_LE(max_ur, 1U) << "hidden=" << hidden << " eps=" << eps;
                if (w_off != 0.0F) {
                    EXPECT_GT(red_offset_diffs, (total - static_cast<size_t>(hidden)) / 2U);
                }

                // Bit-exact parity with standalone rmsnorm_f32_to_bf16 on BF16 weights + eps > 0.
                if (cb.d1 == WarpElemDType::BF16 && cb.d2 == WarpElemDType::BF16 && eps > 0.0F) {
                    DevBuf<__nv_bfloat16> d_ref1(total);
                    d_ref1.fill_sentinel();
                    ASSERT_EQ(rmsnorm_f32_to_bf16(d_x.ptr, d_w_bf16.ptr, WarpElemDType::BF16,
                                                  d_ref1.ptr, kRows, hidden, eps, st.handle, w_off),
                              WARP_OK);
                    ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);
                    const auto ref1 = d_ref1.download();
                    EXPECT_EQ(std::memcmp(got1.data(), ref1.data(), total * sizeof(__nv_bfloat16)),
                              0)
                        << "hidden=" << hidden;
                    EXPECT_EQ(std::memcmp(got2.data(), ref1.data(), total * sizeof(__nv_bfloat16)),
                              0)
                        << "hidden=" << hidden;
                }
            }
        }
    }
}

TEST(ElementwiseGpuTest, ParallelFfnMergeResidualScaleNextNormAllPathsDtypesAndGraph) {
    StreamGuard st;
    uint32_t rng = 0x16032222U;

    auto make_rand_f16 = [&](size_t n, float lo, float hi) {
        std::vector<__half> v(n);
        for (__half& x : v) {
            x = __float2half_rn(rand_range(rng, lo, hi));
        }
        return v;
    };

    for (const int hidden : std::array<int, 3>{2816, 4608, 131}) {
        constexpr int64_t kRows = 3LL;
        const size_t total = static_cast<size_t>(kRows) * static_cast<size_t>(hidden);
        const auto h_x0 = make_rand_f32(total, rng, -4.0F, 4.0F);
        const auto h_b1 = make_rand_bf16(total, rng, -3.0F, 3.0F);
        const auto h_b2 = make_rand_bf16(total, rng, -3.0F, 3.0F);
        const auto h_w1_bf16 = make_rand_bf16(static_cast<size_t>(hidden), rng, 0.2F, 2.0F);
        const auto h_w2_f32 = make_rand_f32(static_cast<size_t>(hidden), rng, 0.2F, 2.0F);
        const auto h_wp_f16 = make_rand_f16(static_cast<size_t>(hidden), 0.2F, 2.0F);
        const auto h_wn_bf16 = make_rand_bf16(static_cast<size_t>(hidden), rng, 0.2F, 2.0F);
        const auto h_w2_bf16 = make_rand_bf16(static_cast<size_t>(hidden), rng, 0.2F, 2.0F);
        const auto h_wp_bf16 = make_rand_bf16(static_cast<size_t>(hidden), rng, 0.2F, 2.0F);
        const std::vector<__half> h_sc_f16 = {__float2half_rn(0.375F)};
        const std::vector<__nv_bfloat16> h_sc_bf16 = {f64_to_bf16(0.375)};

        // Clean-room FP64 oracle for mixed dtypes (w1=BF16, w2=F32, wp=F16, sc=F16, wn=BF16).
        std::vector<double> b1_f64(total);
        std::vector<double> b2_f64(total);
        for (size_t i = 0U; i < total; ++i) {
            b1_f64[i] = static_cast<double>(__bfloat162float(h_b1[i]));
            b2_f64[i] = static_cast<double>(__bfloat162float(h_b2[i]));
        }
        std::vector<double> ref_x(total);
        const double sc_val = static_cast<double>(__half2float(h_sc_f16[0]));
        for (int64_t r = 0LL; r < kRows; ++r) {
            const size_t off = static_cast<size_t>(r) * static_cast<size_t>(hidden);
            const double inv1 = row_inv_rms_f64(b1_f64, off, hidden);
            const double inv2 = row_inv_rms_f64(b2_f64, off, hidden);
            std::vector<double> s_row(static_cast<size_t>(hidden));
            for (int i = 0; i < hidden; ++i) {
                const double w1 = static_cast<double>(__bfloat162float(h_w1_bf16[i]));
                const double w2 = static_cast<double>(h_w2_f32[i]);
                s_row[i] = (b1_f64[off + i] * inv1 * w1) + (b2_f64[off + i] * inv2 * w2);
            }
            const double inv_post = row_inv_rms_f64(s_row, 0U, hidden);
            for (int i = 0; i < hidden; ++i) {
                const double wp = static_cast<double>(__half2float(h_wp_f16[i]));
                ref_x[off + i] =
                    (static_cast<double>(h_x0[off + i]) + (s_row[i] * inv_post * wp)) * sc_val;
            }
        }

        DevBuf<float> d_x(h_x0);
        DevBuf<__nv_bfloat16> d_b1(h_b1);
        const DevBuf<__nv_bfloat16> d_b2(h_b2);
        const DevBuf<__nv_bfloat16> d_w1(h_w1_bf16);
        const DevBuf<float> d_w2(h_w2_f32);
        const DevBuf<__half> d_wp(h_wp_f16);
        const DevBuf<__half> d_sc(h_sc_f16);
        const DevBuf<__nv_bfloat16> d_wn(h_wn_bf16);
        DevBuf<__nv_bfloat16> d_next(total);

        // Mode 1: without next_input_w / next_out.
        const ParallelFfnMergeParams p_no_next{
            .x_residual_f32 = d_x.ptr,
            .h_branch_1 = d_b1.ptr,
            .h_branch_2 = d_b2.ptr,
            .w_post_1 = d_w1.ptr,
            .w_post_2 = d_w2.ptr,
            .w_post_ffw = d_wp.ptr,
            .layer_scalar = d_sc.ptr,
            .next_input_w = nullptr,
            .next_out = nullptr,
            .rows = kRows,
            .hidden_dim = hidden,
            .eps = kEps,
            .w_post_1_dtype = WarpElemDType::BF16,
            .w_post_2_dtype = WarpElemDType::F32,
            .w_post_ffw_dtype = WarpElemDType::F16,
            .layer_scalar_dtype = WarpElemDType::F16,
            .next_input_w_dtype = WarpElemDType::BF16,
        };
        ASSERT_EQ(parallel_ffn_merge_residual_scale_next_norm(p_no_next, st.handle), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);
        EXPECT_LT(compute_rel_l2(d_x.download(), ref_x), 1.0e-6) << "no_next hidden=" << hidden;

        // Mode 2: with next_input_w / next_out (separate buffer AND aliased to h_branch_1).
        for (const bool alias_b1 : {false, true}) {
            d_x.upload(h_x0);
            d_b1.upload(h_b1);
            d_next.fill_sentinel();
            ParallelFfnMergeParams p_next = p_no_next;
            p_next.next_input_w = d_wn.ptr;
            p_next.next_input_w_dtype = WarpElemDType::BF16;
            p_next.next_out = alias_b1 ? d_b1.ptr : d_next.ptr;
            ASSERT_EQ(parallel_ffn_merge_residual_scale_next_norm(p_next, st.handle), WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);
            EXPECT_LT(compute_rel_l2(d_x.download(), ref_x), 1.0e-6)
                << "next hidden=" << hidden << " alias=" << alias_b1;
            const auto got_next = alias_b1 ? d_b1.download() : d_next.download();
            EXPECT_LE(max_rmsnorm_bf16_ulp(got_next, ref_x, h_wn_bf16, kRows, hidden, true), 1U)
                << "next hidden=" << hidden << " alias=" << alias_b1;
        }

        // Mode 3: Gate C agreement vs standalone 4-kernel BF16 chain at hidden == 2816.
        if (hidden == 2816) {
            const DevBuf<__nv_bfloat16> d_w2_b(h_w2_bf16);
            const DevBuf<__nv_bfloat16> d_wp_b(h_wp_bf16);
            const DevBuf<__nv_bfloat16> d_sc_b(h_sc_bf16);
            DevBuf<float> d_x_fused(h_x0);
            DevBuf<float> d_x_stand(h_x0);
            DevBuf<__nv_bfloat16> d_n1(total);
            DevBuf<__nv_bfloat16> d_n2(total);
            DevBuf<__nv_bfloat16> d_next_fused(total);
            DevBuf<__nv_bfloat16> d_next_stand(total);
            d_b1.upload(h_b1);
            d_n1.fill_sentinel();
            d_n2.fill_sentinel();
            d_next_fused.fill_sentinel();
            d_next_stand.fill_sentinel();

            const ParallelFfnMergeParams p_bf16{
                .x_residual_f32 = d_x_fused.ptr,
                .h_branch_1 = d_b1.ptr,
                .h_branch_2 = d_b2.ptr,
                .w_post_1 = d_w1.ptr,
                .w_post_2 = d_w2_b.ptr,
                .w_post_ffw = d_wp_b.ptr,
                .layer_scalar = d_sc_b.ptr,
                .next_input_w = d_wn.ptr,
                .next_out = d_next_fused.ptr,
                .rows = kRows,
                .hidden_dim = hidden,
                .eps = kEps,
                .w_post_1_dtype = WarpElemDType::BF16,
                .w_post_2_dtype = WarpElemDType::BF16,
                .w_post_ffw_dtype = WarpElemDType::BF16,
                .layer_scalar_dtype = WarpElemDType::BF16,
                .next_input_w_dtype = WarpElemDType::BF16,
            };
            ASSERT_EQ(parallel_ffn_merge_residual_scale_next_norm(p_bf16, st.handle), WARP_OK);

            ASSERT_EQ(rmsnorm_bf16_to_bf16(d_b1.ptr, d_w1.ptr, WarpElemDType::BF16, true, d_n1.ptr,
                                           kRows, hidden, kEps, st.handle),
                      WARP_OK);
            ASSERT_EQ(rmsnorm_bf16_to_bf16(d_b2.ptr, d_w2_b.ptr, WarpElemDType::BF16, true,
                                           d_n2.ptr, kRows, hidden, kEps, st.handle),
                      WARP_OK);
            ASSERT_EQ(residual_add_bf16(d_n1.ptr, d_n2.ptr, kRows, hidden, st.handle), WARP_OK);
            ASSERT_EQ(residual_add_rmsnorm_scale_next_norm(
                          d_x_stand.ptr, d_n1.ptr, d_wp_b.ptr, WarpElemDType::BF16, d_sc_b.ptr,
                          WarpElemDType::BF16, d_wn.ptr, WarpElemDType::BF16, d_next_stand.ptr,
                          kRows, hidden, kEps, st.handle),
                      WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);

            const auto xf = d_x_fused.download();
            const auto xs = d_x_stand.download();
            const std::vector<double> xs_f64(xs.begin(), xs.end());
            EXPECT_LT(compute_rel_l2(xf, xs_f64), 5.0e-3);
        }
    }

    // PdlScope + CUDA Graph capture bit-exactness chaining entry -> merge at hidden = 2816.
    {
        constexpr int64_t kRows = 2LL;
        constexpr int kHidden = 2816;
        const size_t total = static_cast<size_t>(kRows * kHidden);
        const auto h_x0 = make_rand_f32(total, rng, -3.0F, 3.0F);
        const auto h_w1 = make_rand_bf16(kHidden, rng, 0.3F, 1.8F);
        const auto h_w2 = make_rand_bf16(kHidden, rng, 0.3F, 1.8F);
        const auto h_wr = make_rand_f32(kHidden, rng, 0.5F, 1.5F);
        const std::vector<__nv_bfloat16> h_sc = {f64_to_bf16(0.5)};

        const DevBuf<__nv_bfloat16> d_w1(h_w1);
        const DevBuf<__nv_bfloat16> d_w2(h_w2);
        const DevBuf<float> d_wr(h_wr);
        const DevBuf<__nv_bfloat16> d_sc(h_sc);
        DevBuf<float> d_x(h_x0);
        DevBuf<__nv_bfloat16> d_o1(total);
        DevBuf<__nv_bfloat16> d_o2(total);
        DevBuf<__nv_bfloat16> d_or(total);
        DevBuf<__nv_bfloat16> d_next(total);

        auto run_chain = [&](cudaStream_t stream) {
            const warp::PdlScope scope;
            const ParallelFfnInputsF32Params pin{
                .x_residual_f32 = d_x.ptr,
                .w_pre_ffw_1 = d_w1.ptr,
                .w_pre_ffw_1_dtype = WarpElemDType::BF16,
                .w_pre_ffw_2 = d_w2.ptr,
                .w_pre_ffw_2_dtype = WarpElemDType::BF16,
                .w_router_scale = d_wr.ptr,
                .w_router_scale_dtype = WarpElemDType::F32,
                .out_pre_ffw_1 = d_o1.ptr,
                .out_pre_ffw_2 = d_o2.ptr,
                .out_router_bf16 = d_or.ptr,
                .rows = kRows,
                .hidden_dim = kHidden,
                .eps = kEps,
                .weight_offset = 0.0F,
            };
            ASSERT_EQ(parallel_ffn_inputs_f32(pin, stream), WARP_OK);
            const ParallelFfnMergeParams pm{
                .x_residual_f32 = d_x.ptr,
                .h_branch_1 = d_o1.ptr,
                .h_branch_2 = d_o2.ptr,
                .w_post_1 = d_w1.ptr,
                .w_post_2 = d_w2.ptr,
                .w_post_ffw = d_w1.ptr,
                .layer_scalar = d_sc.ptr,
                .next_input_w = d_w2.ptr,
                .next_out = d_next.ptr,
                .rows = kRows,
                .hidden_dim = kHidden,
                .eps = kEps,
                .w_post_1_dtype = WarpElemDType::BF16,
                .w_post_2_dtype = WarpElemDType::BF16,
                .w_post_ffw_dtype = WarpElemDType::BF16,
                .layer_scalar_dtype = WarpElemDType::BF16,
                .next_input_w_dtype = WarpElemDType::BF16,
            };
            ASSERT_EQ(parallel_ffn_merge_residual_scale_next_norm(pm, stream), WARP_OK);
        };

        d_o1.fill_sentinel();
        d_o2.fill_sentinel();
        d_or.fill_sentinel();
        d_next.fill_sentinel();
        run_chain(st.handle);
        ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);
        const auto eager_x = d_x.download();
        const auto eager_r = d_or.download();
        const auto eager_n = d_next.download();

        d_x.upload(h_x0);
        d_o1.fill_sentinel();
        d_o2.fill_sentinel();
        d_or.fill_sentinel();
        d_next.fill_sentinel();
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ASSERT_EQ(cudaStreamBeginCapture(st.handle, cudaStreamCaptureModeThreadLocal), cudaSuccess);
        run_chain(st.handle);
        ASSERT_EQ(cudaStreamEndCapture(st.handle, &graph), cudaSuccess);
        ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0ULL), cudaSuccess);
        ASSERT_EQ(cudaGraphLaunch(exec, st.handle), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);

        const auto graph_x = d_x.download();
        const auto graph_r = d_or.download();
        const auto graph_n = d_next.download();
        EXPECT_EQ(std::memcmp(eager_x.data(), graph_x.data(), total * sizeof(float)), 0);
        EXPECT_EQ(std::memcmp(eager_r.data(), graph_r.data(), total * sizeof(__nv_bfloat16)), 0);
        EXPECT_EQ(std::memcmp(eager_n.data(), graph_n.data(), total * sizeof(__nv_bfloat16)), 0);
        ASSERT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
        ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
    }
}

TEST(ElementwiseGpuTest, ParallelFfnNegativeGuardsLeaveSentinelsUntouched) {
    StreamGuard st;
    constexpr int kHidden = 64;
    DevBuf<float> d_x(kHidden);
    DevBuf<__nv_bfloat16> d_b(kHidden);
    DevBuf<__nv_bfloat16> d_o1(kHidden);
    DevBuf<__nv_bfloat16> d_o2(kHidden);
    DevBuf<__nv_bfloat16> d_or(kHidden);
    DevBuf<__nv_bfloat16> d_next(kHidden);

    d_x.fill_sentinel();
    d_o1.fill_sentinel();
    d_o2.fill_sentinel();
    d_or.fill_sentinel();
    d_next.fill_sentinel();
    const auto x_before = d_x.download();
    const auto o1_before = d_o1.download();
    const auto o2_before = d_o2.download();
    const auto or_before = d_or.download();
    const auto next_before = d_next.download();

    const ParallelFfnInputsF32Params ok_in{
        .x_residual_f32 = d_x.ptr,
        .w_pre_ffw_1 = d_b.ptr,
        .w_pre_ffw_1_dtype = WarpElemDType::BF16,
        .w_pre_ffw_2 = d_b.ptr,
        .w_pre_ffw_2_dtype = WarpElemDType::BF16,
        .w_router_scale = d_b.ptr,
        .w_router_scale_dtype = WarpElemDType::BF16,
        .out_pre_ffw_1 = d_o1.ptr,
        .out_pre_ffw_2 = d_o2.ptr,
        .out_router_bf16 = d_or.ptr,
        .rows = 1LL,
        .hidden_dim = kHidden,
        .eps = kEps,
        .weight_offset = 0.0F,
    };
    const ParallelFfnMergeParams ok_m{
        .x_residual_f32 = d_x.ptr,
        .h_branch_1 = d_b.ptr,
        .h_branch_2 = d_b.ptr,
        .w_post_1 = d_b.ptr,
        .w_post_2 = d_b.ptr,
        .w_post_ffw = d_b.ptr,
        .layer_scalar = d_b.ptr,
        .next_input_w = nullptr,
        .next_out = nullptr,
        .rows = 1LL,
        .hidden_dim = kHidden,
        .eps = kEps,
        .w_post_1_dtype = WarpElemDType::BF16,
        .w_post_2_dtype = WarpElemDType::BF16,
        .w_post_ffw_dtype = WarpElemDType::BF16,
        .layer_scalar_dtype = WarpElemDType::BF16,
        .next_input_w_dtype = WarpElemDType::BF16,
    };

    {
        auto p = ok_in;
        p.x_residual_f32 = nullptr;
        EXPECT_EQ(parallel_ffn_inputs_f32(p, st.handle), WARP_ERR_INVALID_ARG);
    }
    {
        auto p = ok_in;
        p.out_router_bf16 = nullptr;
        EXPECT_EQ(parallel_ffn_inputs_f32(p, st.handle), WARP_ERR_INVALID_ARG);
    }
    {
        auto p = ok_in;
        p.w_router_scale_dtype = static_cast<WarpElemDType>(99U);
        EXPECT_EQ(parallel_ffn_inputs_f32(p, st.handle), WARP_ERR_INVALID_ARG);
    }
    {
        auto p = ok_in;
        p.rows = 0LL;
        EXPECT_EQ(parallel_ffn_inputs_f32(p, st.handle), WARP_ERR_INVALID_ARG);
    }
    {
        auto p = ok_in;
        p.eps = -1.0F;
        EXPECT_EQ(parallel_ffn_inputs_f32(p, st.handle), WARP_ERR_INVALID_ARG);
    }
    {
        auto p = ok_in;
        p.weight_offset = std::numeric_limits<float>::quiet_NaN();
        EXPECT_EQ(parallel_ffn_inputs_f32(p, st.handle), WARP_ERR_INVALID_ARG);
    }
    {
        auto p = ok_m;
        p.h_branch_2 = nullptr;
        EXPECT_EQ(parallel_ffn_merge_residual_scale_next_norm(p, st.handle), WARP_ERR_INVALID_ARG);
    }
    {
        auto p = ok_m;
        p.layer_scalar = nullptr;
        EXPECT_EQ(parallel_ffn_merge_residual_scale_next_norm(p, st.handle), WARP_ERR_INVALID_ARG);
    }
    {
        auto p = ok_m;
        p.next_input_w = d_b.ptr; // next_out still null -> mismatch
        EXPECT_EQ(parallel_ffn_merge_residual_scale_next_norm(p, st.handle), WARP_ERR_INVALID_ARG);
    }
    {
        auto p = ok_m;
        p.next_out = d_next.ptr; // next_input_w still null -> mismatch
        EXPECT_EQ(parallel_ffn_merge_residual_scale_next_norm(p, st.handle), WARP_ERR_INVALID_ARG);
    }
    {
        auto p = ok_m;
        p.next_input_w = d_b.ptr;
        p.next_out = d_next.ptr;
        p.next_input_w_dtype = static_cast<WarpElemDType>(99U);
        EXPECT_EQ(parallel_ffn_merge_residual_scale_next_norm(p, st.handle), WARP_ERR_INVALID_ARG);
    }
    {
        auto p = ok_m;
        p.hidden_dim = 0;
        EXPECT_EQ(parallel_ffn_merge_residual_scale_next_norm(p, st.handle), WARP_ERR_INVALID_ARG);
    }

    ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);
    const auto x_after = d_x.download();
    const auto o1_after = d_o1.download();
    const auto o2_after = d_o2.download();
    const auto or_after = d_or.download();
    const auto next_after = d_next.download();
    EXPECT_EQ(std::memcmp(x_before.data(), x_after.data(), kHidden * sizeof(float)), 0);
    EXPECT_EQ(std::memcmp(o1_before.data(), o1_after.data(), kHidden * sizeof(__nv_bfloat16)), 0);
    EXPECT_EQ(std::memcmp(o2_before.data(), o2_after.data(), kHidden * sizeof(__nv_bfloat16)), 0);
    EXPECT_EQ(std::memcmp(or_before.data(), or_after.data(), kHidden * sizeof(__nv_bfloat16)), 0);
    EXPECT_EQ(std::memcmp(next_before.data(), next_after.data(), kHidden * sizeof(__nv_bfloat16)),
              0);
}

} // namespace
} // namespace warp::kernels
