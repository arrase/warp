#include "warp/kernels/elementwise.hpp"
#include "warp/kernels/nvfp4_gemm.hpp"
#include "warp/kernels/quantize.hpp"
#include "warp/pdl_state.hpp"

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
#include <vector>

namespace warp::kernels {
namespace {

constexpr int kSentinelByte = 0xA5;
constexpr int kScaleSentinelByte = 0x7F; // Illegal UE4M3 sentinel (catches missed writes)
constexpr uint32_t kScalarSentinelU32 = 0xDEADBEEFU;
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
    DevBuf(DevBuf&&) = delete;
    DevBuf& operator=(DevBuf&&) = delete;

    [[nodiscard]] size_t bytes() const noexcept { return count * sizeof(T); }

    void upload(const std::vector<T>& src) const {
        ASSERT_EQ(src.size(), count);
        if (count == 0U) {
            return;
        }
        ASSERT_EQ(cudaMemcpy(ptr, src.data(), bytes(), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
    }

    [[nodiscard]] std::vector<T> download() const {
        std::vector<T> dst(count);
        if (count > 0U) {
            EXPECT_EQ(cudaMemcpy(dst.data(), ptr, bytes(), cudaMemcpyDeviceToHost), cudaSuccess);
        }
        return dst;
    }

    void fill_sentinel(int byte_val = kSentinelByte, cudaStream_t stream = nullptr) const {
        if (count == 0U) {
            return;
        }
        ASSERT_EQ(cudaMemsetAsync(ptr, byte_val, bytes(), stream), cudaSuccess);
        if (stream == nullptr) {
            ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
        }
    }

    void fill_u32_sentinel(uint32_t word = kScalarSentinelU32) const {
        if (count == 0U) {
            return;
        }
        ASSERT_EQ(bytes() % sizeof(uint32_t), 0U);
        const std::vector<uint32_t> pattern(bytes() / sizeof(uint32_t), word);
        ASSERT_EQ(cudaMemcpy(ptr, pattern.data(), bytes(), cudaMemcpyHostToDevice), cudaSuccess);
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

template <typename T> void expect_all_sentinel(const DevBuf<T>& buf, int byte_val = kSentinelByte) {
    const auto data = buf.download();
    const std::vector<std::byte> expected(buf.bytes(), static_cast<std::byte>(byte_val));
    EXPECT_EQ(std::memcmp(data.data(), expected.data(), expected.size()), 0);
}

[[nodiscard]] uint32_t xorshift32(uint32_t& s) noexcept {
    s ^= s << 13U;
    s ^= s >> 17U;
    s ^= s << 5U;
    return s;
}

[[nodiscard]] float rand_range(uint32_t& s, float lo, float hi) noexcept {
    return lo + ((static_cast<float>(xorshift32(s) & 0xFFFFFFU) / 16777216.0F) * (hi - lo));
}

[[nodiscard]] __nv_bfloat16 f64_to_bf16(double v) noexcept {
    return __float2bfloat16_rn(static_cast<float>(v));
}

[[nodiscard]] uint16_t bf16_bits(__nv_bfloat16 v) noexcept {
    const __nv_bfloat16_raw raw = v;
    return raw.x;
}

[[nodiscard]] uint32_t bf16_ulp_dist(__nv_bfloat16 a, __nv_bfloat16 b) noexcept {
    if (__bfloat162float(a) == __bfloat162float(b)) {
        return 0U;
    }
    auto ord = [](uint16_t bits) noexcept -> int32_t {
        return ((bits & 0x8000U) != 0U) ? -static_cast<int32_t>(bits & 0x7FFFU)
                                        : static_cast<int32_t>(bits);
    };
    return static_cast<uint32_t>(std::abs(ord(bf16_bits(a)) - ord(bf16_bits(b))));
}

[[nodiscard]] std::vector<float> make_rand_f32(size_t n, uint32_t& rng, float lo, float hi) {
    std::vector<float> v(n);
    for (float& x : v) {
        x = rand_range(rng, lo, hi);
    }
    return v;
}

[[nodiscard]] std::vector<__nv_bfloat16> make_rand_bf16(size_t n, uint32_t& rng, float lo,
                                                        float hi) {
    std::vector<__nv_bfloat16> v(n);
    for (__nv_bfloat16& x : v) {
        x = f64_to_bf16(rand_range(rng, lo, hi));
    }
    return v;
}

[[nodiscard]] double compute_rel_l2(const std::vector<double>& got,
                                    const std::vector<double>& ref) noexcept {
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0U; i < got.size(); ++i) {
        const double d = got[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
}

[[nodiscard]] double decode_e4m3_f64(uint8_t code) noexcept {
    const double sign = ((code & 0x80U) != 0U) ? -1.0 : 1.0;
    const int exp = static_cast<int>((code >> 3U) & 0x0FU);
    const int mant = static_cast<int>(code & 0x07U);
    if (exp == 0) {
        return sign * std::ldexp(static_cast<double>(mant), -9);
    }
    return sign * std::ldexp(1.0 + (static_cast<double>(mant) / 8.0), exp - 7);
}

[[nodiscard]] double decode_e2m1_f64(uint8_t nib) noexcept {
    constexpr std::array<double, 8U> kMag = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    const double mag = kMag[nib & 0x07U];
    return ((nib & 0x08U) != 0U) ? -mag : mag;
}

[[nodiscard]] size_t nvfp4_scale_offset_host(int64_t row, int64_t kg, int64_t k_tiles) noexcept {
    const auto u_row = static_cast<uint64_t>(row);
    const auto u_kg = static_cast<uint64_t>(kg);
    const auto u_kt = static_cast<uint64_t>(k_tiles);
    const uint64_t tile_idx = ((u_row >> 7U) * u_kt) + (u_kg >> 2U);
    const uint64_t in_tile_row = u_row & 127ULL;
    const uint64_t in_tile_off =
        ((in_tile_row & 31ULL) << 4U) + ((in_tile_row >> 5U) << 2U) + (u_kg & 3ULL);
    return static_cast<size_t>((tile_idx << 9U) + in_tile_off);
}

[[nodiscard]] double row_inv_rms_f64(const std::vector<double>& vals, size_t off,
                                     int hidden_dim) noexcept {
    double ss = 0.0;
    for (int i = 0; i < hidden_dim; ++i) {
        const double v = vals[off + static_cast<size_t>(i)];
        ss += v * v;
    }
    return 1.0 / std::sqrt((ss / static_cast<double>(hidden_dim)) + static_cast<double>(kEps));
}

// =========================================================================
// 1. Unscaled Row Gather (BF16 / FP32) + OOB Index Negative Control
// =========================================================================
TEST(PrenormKernelsGpuTest, GatherRowsBf16AndF32AccuracyAndOobControl) {
    StreamGuard st;
    uint32_t rng = 0x13572468U;

    struct Case {
        int64_t num_indices;
        int hidden_dim;
        int64_t src_rows;
        bool unaligned_slice;
    };
    const std::array<Case, 9> cases = {{
        {1, 2560, 128, false},
        {7, 2560, 128, false},
        {32, 2560, 256, false},
        {64, 2560, 256, false},
        {117, 2560, 300, false},
        {513, 2560, 600, false},
        {11, 131, 64, false}, // Scalar fallback (non-multiple-of-8)
        {9, 4608, 40, false}, // Large hidden_dim multi-block-y
        {13, 2560, 64, true}, // Scalar fallback (non-16 B aligned slice)
    }};

    for (const Case& tc : cases) {
        const size_t pad = tc.unaligned_slice ? 1U : 0U;
        const size_t src_elems =
            static_cast<size_t>(tc.src_rows) * static_cast<size_t>(tc.hidden_dim);
        const size_t dst_elems =
            static_cast<size_t>(tc.num_indices) * static_cast<size_t>(tc.hidden_dim);

        std::vector<int32_t> h_indices(static_cast<size_t>(tc.num_indices));
        for (int64_t i = 0; i < tc.num_indices; ++i) {
            if (i % 7LL == 0LL && tc.num_indices > 1LL) {
                h_indices[static_cast<size_t>(i)] = -1;
            } else if (i % 11LL == 0LL && tc.num_indices > 1LL) {
                h_indices[static_cast<size_t>(i)] = static_cast<int32_t>(tc.src_rows);
            } else if (i % 13LL == 0LL && tc.num_indices > 1LL) {
                h_indices[static_cast<size_t>(i)] = std::numeric_limits<int32_t>::max();
            } else if (i % 17LL == 0LL && tc.num_indices > 1LL) {
                h_indices[static_cast<size_t>(i)] = -1024;
            } else {
                h_indices[static_cast<size_t>(i)] =
                    static_cast<int32_t>(xorshift32(rng) % static_cast<uint32_t>(tc.src_rows));
            }
        }
        const DevBuf<int32_t> d_indices(h_indices);

        // BF16 gather
        {
            const auto h_src = make_rand_bf16(src_elems + pad, rng, -4.0F, 4.0F);
            const DevBuf<__nv_bfloat16> d_src(h_src);
            DevBuf<__nv_bfloat16> d_dst(dst_elems + pad);
            d_dst.fill_sentinel(kSentinelByte);

            {
                const PdlScope pdl;
                ASSERT_EQ(gather_rows_bf16(d_src.ptr + pad, d_indices.ptr, d_dst.ptr + pad,
                                           tc.num_indices, tc.hidden_dim, tc.src_rows, st.handle),
                          WARP_OK);
            }
            ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);
            const auto h_dst = d_dst.download();

            for (int64_t i = 0; i < tc.num_indices; ++i) {
                const int32_t idx = h_indices[static_cast<size_t>(i)];
                const size_t dst_off =
                    pad + (static_cast<size_t>(i) * static_cast<size_t>(tc.hidden_dim));
                const bool oob = (idx < 0 || static_cast<int64_t>(idx) >= tc.src_rows);
                for (int j = 0; j < tc.hidden_dim; ++j) {
                    const uint16_t got_bits = bf16_bits(h_dst[dst_off + static_cast<size_t>(j)]);
                    if (oob) {
                        ASSERT_EQ(got_bits, 0U)
                            << "OOB BF16 gather must write 0 at row=" << i << " col=" << j;
                    } else {
                        const size_t src_off =
                            pad + (static_cast<size_t>(idx) * static_cast<size_t>(tc.hidden_dim));
                        ASSERT_EQ(got_bits, bf16_bits(h_src[src_off + static_cast<size_t>(j)]))
                            << "BF16 gather mismatch at row=" << i << " col=" << j;
                    }
                }
            }
        }

        // FP32 gather
        {
            const auto h_src = make_rand_f32(src_elems + pad, rng, -5.0F, 5.0F);
            const DevBuf<float> d_src(h_src);
            DevBuf<float> d_dst(dst_elems + pad);
            d_dst.fill_sentinel(kSentinelByte);

            {
                const PdlScope pdl;
                ASSERT_EQ(gather_rows_f32(d_src.ptr + pad, d_indices.ptr, d_dst.ptr + pad,
                                          tc.num_indices, tc.hidden_dim, tc.src_rows, st.handle),
                          WARP_OK);
            }
            ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);
            const auto h_dst = d_dst.download();

            for (int64_t i = 0; i < tc.num_indices; ++i) {
                const int32_t idx = h_indices[static_cast<size_t>(i)];
                const size_t dst_off =
                    pad + (static_cast<size_t>(i) * static_cast<size_t>(tc.hidden_dim));
                const bool oob = (idx < 0 || static_cast<int64_t>(idx) >= tc.src_rows);
                for (int j = 0; j < tc.hidden_dim; ++j) {
                    const float got = h_dst[dst_off + static_cast<size_t>(j)];
                    if (oob) {
                        ASSERT_EQ(got, 0.0F)
                            << "OOB FP32 gather must write 0 at row=" << i << " col=" << j;
                    } else {
                        const size_t src_off =
                            pad + (static_cast<size_t>(idx) * static_cast<size_t>(tc.hidden_dim));
                        ASSERT_EQ(got, h_src[src_off + static_cast<size_t>(j)])
                            << "FP32 gather mismatch at row=" << i << " col=" << j;
                    }
                }
            }
        }
    }
}

// =========================================================================
// 2. Plain In-Place Residual Add (BF16 and FP32+BF16)
// =========================================================================
TEST(PrenormKernelsGpuTest, ResidualAddBf16AndF32Accuracy) {
    StreamGuard st;
    uint32_t rng = 0x2468ACE0U;

    struct Case {
        int64_t rows;
        int hidden_dim;
        bool unaligned_slice;
    };
    const std::array<Case, 9> cases = {{
        {1, 2560, false},
        {7, 2560, false},
        {32, 2560, false},
        {64, 2560, false},
        {117, 2560, false},
        {513, 2560, false},
        {5, 131, false}, // Scalar fallback (total % 8 != 0)
        {3, 4608, false},
        {9, 2560, true}, // Scalar fallback (non-16 B aligned)
    }};

    for (const Case& tc : cases) {
        const size_t pad = tc.unaligned_slice ? 1U : 0U;
        const size_t total = static_cast<size_t>(tc.rows) * static_cast<size_t>(tc.hidden_dim);
        const auto h_b = make_rand_bf16(total + pad, rng, -2.5F, 2.5F);
        const DevBuf<__nv_bfloat16> d_b(h_b);

        // BF16 in-place residual add
        {
            const auto h_x = make_rand_bf16(total + pad, rng, -3.0F, 3.0F);
            DevBuf<__nv_bfloat16> d_x(h_x);
            ASSERT_EQ(
                residual_add_bf16(d_x.ptr + pad, d_b.ptr + pad, tc.rows, tc.hidden_dim, st.handle),
                WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);
            const auto got = d_x.download();

            uint32_t max_ulp = 0U;
            for (size_t i = 0U; i < total; ++i) {
                const double ref = static_cast<double>(__bfloat162float(h_x[pad + i])) +
                                   static_cast<double>(__bfloat162float(h_b[pad + i]));
                max_ulp = std::max(max_ulp, bf16_ulp_dist(got[pad + i], f64_to_bf16(ref)));
            }
            EXPECT_EQ(max_ulp, 0U) << "rows=" << tc.rows << " hidden=" << tc.hidden_dim;
        }

        // FP32 + BF16 in-place residual add
        {
            const auto h_x = make_rand_f32(total + pad, rng, -3.0F, 3.0F);
            DevBuf<float> d_x(h_x);
            ASSERT_EQ(residual_add_f32_bf16(d_x.ptr + pad, d_b.ptr + pad, tc.rows, tc.hidden_dim,
                                            st.handle),
                      WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);
            const auto got = d_x.download();

            std::vector<double> got_f64(total);
            std::vector<double> ref_f64(total);
            for (size_t i = 0U; i < total; ++i) {
                got_f64[i] = static_cast<double>(got[pad + i]);
                ref_f64[i] = static_cast<double>(h_x[pad + i]) +
                             static_cast<double>(__bfloat162float(h_b[pad + i]));
            }
            EXPECT_LT(compute_rel_l2(got_f64, ref_f64), 1.0e-6)
                << "rows=" << tc.rows << " hidden=" << tc.hidden_dim;
        }
    }
}

// =========================================================================
// 3. Fused Pre-Norm Residual Add + RMSNorm (BF16 & FP32) + Red Control
// =========================================================================
TEST(PrenormKernelsGpuTest, ResidualAddPrenormBf16AndF32AccuracyAndRedControl) {
    StreamGuard st;
    uint32_t rng = 0x55AA1234U;

    struct Case {
        int64_t rows;
        int hidden_dim;
        float weight_offset;
        bool weighted;
    };
    const std::array<Case, 10> cases = {{
        {1, 2560, 0.0F, true},
        {7, 2560, 1.0F, true},
        {32, 2560, 1.0F, true},
        {64, 2560, 0.0F, true},
        {117, 2560, 1.0F, true},
        {513, 2560, 1.0F, true},
        {3, 2560, 0.0F, false}, // Unweighted norm_w == nullptr
        {5, 131, 1.0F, true},   // Scalar fallback
        {4, 4608, 1.0F, true},  // Uncached vec (> 4096)
        {4, 4608, 0.0F, true},  // Uncached vec offset=0
    }};

    for (const Case& tc : cases) {
        const size_t total = static_cast<size_t>(tc.rows) * static_cast<size_t>(tc.hidden_dim);
        const auto h_b = make_rand_bf16(total, rng, -2.0F, 2.0F);
        const auto h_w = make_rand_bf16(static_cast<size_t>(tc.hidden_dim), rng, -0.8F, 1.6F);
        const DevBuf<__nv_bfloat16> d_b(h_b);
        const DevBuf<__nv_bfloat16> d_w(h_w);
        const void* w_ptr = tc.weighted ? static_cast<const void*>(d_w.ptr) : nullptr;

        // BF16 residual variant
        {
            const auto h_x = make_rand_bf16(total, rng, -2.5F, 2.5F);
            DevBuf<__nv_bfloat16> d_x_fused(h_x);
            DevBuf<__nv_bfloat16> d_out_fused(total);
            d_out_fused.fill_sentinel(kSentinelByte);

            DevBuf<__nv_bfloat16> d_x_ref(h_x);
            DevBuf<__nv_bfloat16> d_out_ref(total);
            d_out_ref.fill_sentinel(kSentinelByte);

            ASSERT_EQ(residual_add_prenorm_bf16(d_x_fused.ptr, d_b.ptr, w_ptr, WarpElemDType::BF16,
                                                d_out_fused.ptr, tc.rows, tc.hidden_dim, kEps,
                                                st.handle, tc.weight_offset),
                      WARP_OK);
            ASSERT_EQ(residual_add_bf16(d_x_ref.ptr, d_b.ptr, tc.rows, tc.hidden_dim, st.handle),
                      WARP_OK);
            ASSERT_EQ(rmsnorm_bf16_to_bf16(d_x_ref.ptr, w_ptr, WarpElemDType::BF16, tc.weighted,
                                           d_out_ref.ptr, tc.rows, tc.hidden_dim, kEps, st.handle,
                                           tc.weight_offset),
                      WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);

            const auto got_x = d_x_fused.download();
            const auto ref_x = d_x_ref.download();
            const auto got_out = d_out_fused.download();
            const auto ref_out = d_out_ref.download();
            EXPECT_EQ(std::memcmp(got_x.data(), ref_x.data(), d_x_fused.bytes()), 0)
                << "BF16 fused x_residual diverged from standalone";
            EXPECT_EQ(std::memcmp(got_out.data(), ref_out.data(), d_out_fused.bytes()), 0)
                << "BF16 fused next_out diverged from standalone";

            // Independent FP64 oracle check + weight_offset red control
            std::vector<double> h_f64(total);
            for (size_t i = 0U; i < total; ++i) {
                const __nv_bfloat16 h_q =
                    f64_to_bf16(static_cast<double>(__bfloat162float(h_x[i])) +
                                static_cast<double>(__bfloat162float(h_b[i])));
                h_f64[i] = static_cast<double>(__bfloat162float(h_q));
            }
            uint32_t max_ulp = 0U;
            size_t wrong_offset_mismatch = 0U;
            for (int64_t r = 0; r < tc.rows; ++r) {
                const size_t off = static_cast<size_t>(r) * static_cast<size_t>(tc.hidden_dim);
                const double inv = row_inv_rms_f64(h_f64, off, tc.hidden_dim);
                for (int i = 0; i < tc.hidden_dim; ++i) {
                    const double w =
                        tc.weighted ? static_cast<double>(__bfloat162float(h_w[i])) : 1.0;
                    const double scale =
                        tc.weighted ? (w + static_cast<double>(tc.weight_offset)) : 1.0;
                    const __nv_bfloat16 exp_v =
                        f64_to_bf16(h_f64[off + static_cast<size_t>(i)] * inv * scale);
                    max_ulp = std::max(max_ulp,
                                       bf16_ulp_dist(got_out[off + static_cast<size_t>(i)], exp_v));

                    if (tc.weighted && tc.weight_offset == 1.0F) {
                        const __nv_bfloat16 wrong_v =
                            f64_to_bf16(h_f64[off + static_cast<size_t>(i)] * inv * w);
                        if (bf16_ulp_dist(got_out[off + static_cast<size_t>(i)], wrong_v) > 1U) {
                            ++wrong_offset_mismatch;
                        }
                    }
                }
            }
            EXPECT_LE(max_ulp, 1U) << "rows=" << tc.rows << " hidden=" << tc.hidden_dim;
            if (tc.weighted && tc.weight_offset == 1.0F) {
                EXPECT_GT(wrong_offset_mismatch, total / 2U);
            }
        }

        // FP32 residual variant
        {
            const auto h_x = make_rand_f32(total, rng, -2.5F, 2.5F);
            DevBuf<float> d_x_fused(h_x);
            DevBuf<__nv_bfloat16> d_out_fused(total);
            d_out_fused.fill_sentinel(kSentinelByte);

            DevBuf<float> d_x_ref(h_x);
            DevBuf<__nv_bfloat16> d_out_ref(total);
            d_out_ref.fill_sentinel(kSentinelByte);

            ASSERT_EQ(residual_add_prenorm_f32(d_x_fused.ptr, d_b.ptr, w_ptr, WarpElemDType::BF16,
                                               d_out_fused.ptr, tc.rows, tc.hidden_dim, kEps,
                                               st.handle, tc.weight_offset),
                      WARP_OK);
            ASSERT_EQ(
                residual_add_f32_bf16(d_x_ref.ptr, d_b.ptr, tc.rows, tc.hidden_dim, st.handle),
                WARP_OK);
            ASSERT_EQ(rmsnorm_f32_to_bf16(d_x_ref.ptr, w_ptr, WarpElemDType::BF16, d_out_ref.ptr,
                                          tc.rows, tc.hidden_dim, kEps, st.handle,
                                          tc.weight_offset),
                      WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);

            const auto got_x = d_x_fused.download();
            const auto ref_x = d_x_ref.download();
            const auto got_out = d_out_fused.download();
            const auto ref_out = d_out_ref.download();
            EXPECT_EQ(std::memcmp(got_x.data(), ref_x.data(), d_x_fused.bytes()), 0);
            EXPECT_EQ(std::memcmp(got_out.data(), ref_out.data(), d_out_fused.bytes()), 0);

            std::vector<double> h_f64(total);
            for (size_t i = 0U; i < total; ++i) {
                h_f64[i] =
                    static_cast<double>(h_x[i]) + static_cast<double>(__bfloat162float(h_b[i]));
            }
            uint32_t max_ulp = 0U;
            for (int64_t r = 0; r < tc.rows; ++r) {
                const size_t off = static_cast<size_t>(r) * static_cast<size_t>(tc.hidden_dim);
                const double inv = row_inv_rms_f64(h_f64, off, tc.hidden_dim);
                for (int i = 0; i < tc.hidden_dim; ++i) {
                    const double w =
                        tc.weighted ? static_cast<double>(__bfloat162float(h_w[i])) : 1.0;
                    const double scale =
                        tc.weighted ? (w + static_cast<double>(tc.weight_offset)) : 1.0;
                    const __nv_bfloat16 exp_v =
                        f64_to_bf16(h_f64[off + static_cast<size_t>(i)] * inv * scale);
                    max_ulp = std::max(max_ulp,
                                       bf16_ulp_dist(got_out[off + static_cast<size_t>(i)], exp_v));
                }
            }
            EXPECT_LE(max_ulp, 1U)
                << "FP32 prenorm rows=" << tc.rows << " hidden=" << tc.hidden_dim;
        }
    }
}

// =========================================================================
// 4. Fused BF16 Dual Projection with Split Contiguous Outputs (All Regimes)
// =========================================================================
TEST(PrenormKernelsGpuTest, Bf16DualProjSplitOutAllRegimesAndGraphReplay) {
    StreamGuard st;
    uint32_t rng = 0xCAFEBABEU;

    struct Case {
        int64_t rows;
        int out_dim;
        int k_dim;
    };
    const std::array<Case, 13> cases = {{
        {1, 32, 2560},   // Tiny-M vectorized
        {7, 32, 2560},   // Tiny-M vectorized
        {16, 32, 2560},  // MMA Regime 1 boundary
        {32, 32, 2560},  // MMA Regime 1
        {64, 32, 2560},  // MMA Regime 1
        {96, 32, 2560},  // MMA Regime 1
        {117, 32, 2560}, // MMA Regime 1 irregular M
        {256, 32, 2560}, // MMA Regime 1
        {513, 32, 2560}, // MMA Regime 2 irregular M >= 512
        {35, 17, 48},    // MMA Regime 1 irregular M, N, K < 64
        {520, 45, 80},   // MMA Regime 2 irregular M, N, K not % 64
        {32, 32, 24},    // Vectorized fallback (k_dim % 8 == 0, % 16 != 0)
        {19, 13, 37},    // Scalar fallback (odd k_dim)
    }};

    for (const Case& tc : cases) {
        const size_t x_n = static_cast<size_t>(tc.rows) * static_cast<size_t>(tc.k_dim);
        const size_t w_n = static_cast<size_t>(tc.out_dim) * static_cast<size_t>(tc.k_dim);
        const size_t out_n = static_cast<size_t>(tc.rows) * static_cast<size_t>(tc.out_dim);

        const auto h_x = make_rand_bf16(x_n, rng, -0.5F, 0.5F);
        const auto h_wa = make_rand_bf16(w_n, rng, -0.5F, 0.5F);
        const auto h_wb = make_rand_bf16(w_n, rng, -0.5F, 0.5F);

        const DevBuf<__nv_bfloat16> d_x(h_x);
        const DevBuf<__nv_bfloat16> d_wa(h_wa);
        const DevBuf<__nv_bfloat16> d_wb(h_wb);
        DevBuf<__nv_bfloat16> d_out_a(out_n);
        DevBuf<__nv_bfloat16> d_out_b(out_n);
        d_out_a.fill_sentinel(kSentinelByte);
        d_out_b.fill_sentinel(kSentinelByte);

        {
            const PdlScope pdl;
            ASSERT_EQ(bf16_dual_proj_split_out(d_x.ptr, d_wa.ptr, d_wb.ptr, d_out_a.ptr,
                                               d_out_b.ptr, tc.rows, tc.out_dim, tc.k_dim,
                                               st.handle),
                      WARP_OK);
        }
        ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);
        const auto got_a = d_out_a.download();
        const auto got_b = d_out_b.download();

        // Independent FP64 CPU reference
        std::vector<double> ref_a(out_n, 0.0);
        std::vector<double> ref_b(out_n, 0.0);
        std::vector<double> got_a_f64(out_n, 0.0);
        std::vector<double> got_b_f64(out_n, 0.0);
        for (int64_t m = 0; m < tc.rows; ++m) {
            const size_t x_row = static_cast<size_t>(m) * static_cast<size_t>(tc.k_dim);
            for (int n = 0; n < tc.out_dim; ++n) {
                const size_t w_row = static_cast<size_t>(n) * static_cast<size_t>(tc.k_dim);
                double acc_a = 0.0;
                double acc_b = 0.0;
                for (int k = 0; k < tc.k_dim; ++k) {
                    const double xv =
                        static_cast<double>(__bfloat162float(h_x[x_row + static_cast<size_t>(k)]));
                    acc_a += xv * static_cast<double>(
                                      __bfloat162float(h_wa[w_row + static_cast<size_t>(k)]));
                    acc_b += xv * static_cast<double>(
                                      __bfloat162float(h_wb[w_row + static_cast<size_t>(k)]));
                }
                const size_t idx = (static_cast<size_t>(m) * static_cast<size_t>(tc.out_dim)) +
                                   static_cast<size_t>(n);
                ref_a[idx] = acc_a;
                ref_b[idx] = acc_b;
                got_a_f64[idx] = static_cast<double>(__bfloat162float(got_a[idx]));
                got_b_f64[idx] = static_cast<double>(__bfloat162float(got_b[idx]));
            }
        }

        EXPECT_LT(compute_rel_l2(got_a_f64, ref_a), 5.0e-3)
            << "out_a rows=" << tc.rows << " out_dim=" << tc.out_dim << " k_dim=" << tc.k_dim;
        EXPECT_LT(compute_rel_l2(got_b_f64, ref_b), 5.0e-3)
            << "out_b rows=" << tc.rows << " out_dim=" << tc.out_dim << " k_dim=" << tc.k_dim;

        // Red control: out_a and out_b must be distinct contiguous projections
        EXPECT_NE(std::memcmp(got_a.data(), got_b.data(), d_out_a.bytes()), 0);
    }

    // CUDA Graph capture & replay check for Regime 1 (M=64, N=32, K=2560)
    {
        constexpr int64_t kRows = 64LL;
        constexpr int kOut = 32;
        constexpr int kK = 2560;
        const auto h_x = make_rand_bf16(static_cast<size_t>(kRows * kK), rng, -0.5F, 0.5F);
        const auto h_wa = make_rand_bf16(static_cast<size_t>(kOut * kK), rng, -0.5F, 0.5F);
        const auto h_wb = make_rand_bf16(static_cast<size_t>(kOut * kK), rng, -0.5F, 0.5F);

        const DevBuf<__nv_bfloat16> d_x(h_x);
        const DevBuf<__nv_bfloat16> d_wa(h_wa);
        const DevBuf<__nv_bfloat16> d_wb(h_wb);
        DevBuf<__nv_bfloat16> d_oa(static_cast<size_t>(kRows * kOut));
        DevBuf<__nv_bfloat16> d_ob(static_cast<size_t>(kRows * kOut));
        d_oa.fill_sentinel(kSentinelByte);
        d_ob.fill_sentinel(kSentinelByte);

        ASSERT_EQ(bf16_dual_proj_split_out(d_x.ptr, d_wa.ptr, d_wb.ptr, d_oa.ptr, d_ob.ptr, kRows,
                                           kOut, kK, st.handle),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);
        const auto eager_a = d_oa.download();
        const auto eager_b = d_ob.download();

        ScopedCudaGraph graph;
        ASSERT_EQ(cudaStreamBeginCapture(st.handle, cudaStreamCaptureModeThreadLocal), cudaSuccess);
        {
            const PdlScope pdl;
            ASSERT_EQ(bf16_dual_proj_split_out(d_x.ptr, d_wa.ptr, d_wb.ptr, d_oa.ptr, d_ob.ptr,
                                               kRows, kOut, kK, st.handle),
                      WARP_OK);
        }
        ASSERT_EQ(cudaStreamEndCapture(st.handle, &graph.handle), cudaSuccess);

        ScopedCudaGraphExec exec;
        ASSERT_EQ(cudaGraphInstantiate(&exec.handle, graph.handle, 0ULL), cudaSuccess);
        d_oa.fill_sentinel(0x5A, st.handle);
        d_ob.fill_sentinel(0x5A, st.handle);
        ASSERT_EQ(cudaGraphLaunch(exec.handle, st.handle), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);

        const auto graph_a = d_oa.download();
        const auto graph_b = d_ob.download();
        EXPECT_EQ(std::memcmp(graph_a.data(), eager_a.data(), d_oa.bytes()), 0);
        EXPECT_EQ(std::memcmp(graph_b.data(), eager_b.data(), d_ob.bytes()), 0);
    }
}

// =========================================================================
// 5. Fused Pre-Norm Residual Add + RMSNorm + FP8 Quant (BF16 & FP32)
// =========================================================================
TEST(PrenormKernelsGpuTest, ResidualAddRmsNormActFp8EquivalenceAndOracle) {
    StreamGuard st;
    uint32_t rng = 0x778899AAU;

    struct Case {
        int64_t rows;
        int hidden_dim;
        float weight_offset;
        float fixed_scale;
    };
    const std::array<Case, 10> cases = {{
        {1, 2560, 1.0F, 0.0F},   // Single-row 1-pass dynamic
        {7, 2560, 0.0F, 0.0F},   // Multi-row cached dynamic
        {32, 2560, 1.0F, 0.0F},  // Multi-row cached dynamic
        {64, 2560, 1.0F, 0.25F}, // Multi-row cached static (scratch=nullptr)
        {117, 2560, 0.0F, 0.0F}, // Irregular M dynamic
        {513, 2560, 1.0F, 0.0F}, // Large irregular M dynamic
        {1, 2560, 1.0F, 0.125F}, // Single-row static
        {5, 131, 1.0F, 0.0F},    // Scalar fallback dynamic
        {5, 131, 0.0F, 0.25F},   // Scalar fallback static
        {4, 4608, 1.0F, 0.0F},   // Uncached vec (> 4096) dynamic
    }};

    DevBuf<std::byte> d_scratch(kActAmaxScratchBytes);

    for (const Case& tc : cases) {
        const size_t total = static_cast<size_t>(tc.rows) * static_cast<size_t>(tc.hidden_dim);
        const auto h_b = make_rand_bf16(total, rng, -2.0F, 2.0F);
        const auto h_w = make_rand_bf16(static_cast<size_t>(tc.hidden_dim), rng, -0.5F, 1.5F);
        const DevBuf<__nv_bfloat16> d_b(h_b);
        const DevBuf<__nv_bfloat16> d_w(h_w);
        void* sc_ptr = (tc.fixed_scale == 0.0F) ? static_cast<void*>(d_scratch.ptr) : nullptr;
        const size_t sc_bytes = (tc.fixed_scale == 0.0F) ? d_scratch.bytes() : 0U;

        // BF16 residual variant
        {
            const auto h_x = make_rand_bf16(total, rng, -2.5F, 2.5F);
            DevBuf<__nv_bfloat16> d_x_fused(h_x);
            DevBuf<uint8_t> d_c_fused(total);
            DevBuf<float> d_s_fused(1U);
            d_c_fused.fill_sentinel(kSentinelByte);
            d_s_fused.fill_u32_sentinel();
            d_scratch.fill_sentinel(kSentinelByte);

            DevBuf<__nv_bfloat16> d_x_ref(h_x);
            DevBuf<uint8_t> d_c_ref(total);
            DevBuf<float> d_s_ref(1U);
            d_c_ref.fill_sentinel(kSentinelByte);
            d_s_ref.fill_u32_sentinel();

            {
                const PdlScope pdl;
                ASSERT_EQ(residual_add_rmsnorm_act_fp8_bf16(
                              d_x_fused.ptr, d_b.ptr, d_w.ptr, WarpElemDType::BF16, d_c_fused.ptr,
                              d_s_fused.ptr, tc.rows, tc.hidden_dim, kEps, sc_ptr, sc_bytes,
                              st.handle, tc.weight_offset, tc.fixed_scale),
                          WARP_OK);
            }
            ASSERT_EQ(residual_add_bf16(d_x_ref.ptr, d_b.ptr, tc.rows, tc.hidden_dim, st.handle),
                      WARP_OK);
            ASSERT_EQ(rmsnorm_act_fp8_bf16(d_x_ref.ptr, d_w.ptr, WarpElemDType::BF16, d_c_ref.ptr,
                                           d_s_ref.ptr, tc.rows, tc.hidden_dim, kEps, sc_ptr,
                                           sc_bytes, st.handle, tc.weight_offset, tc.fixed_scale),
                      WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);

            const auto got_x = d_x_fused.download();
            const auto ref_x = d_x_ref.download();
            const auto got_c = d_c_fused.download();
            const auto ref_c = d_c_ref.download();
            const auto got_s = d_s_fused.download();
            const auto ref_s = d_s_ref.download();

            EXPECT_EQ(std::memcmp(got_x.data(), ref_x.data(), d_x_fused.bytes()), 0);
            EXPECT_EQ(std::memcmp(got_c.data(), ref_c.data(), d_c_fused.bytes()), 0);
            EXPECT_EQ(got_s[0], ref_s[0]);

            // Independent FP64 oracle check
            std::vector<double> h_f64(total);
            for (size_t i = 0U; i < total; ++i) {
                const __nv_bfloat16 q = f64_to_bf16(static_cast<double>(__bfloat162float(h_x[i])) +
                                                    static_cast<double>(__bfloat162float(h_b[i])));
                h_f64[i] = static_cast<double>(__bfloat162float(q));
            }
            std::vector<double> ref_norm(total);
            std::vector<double> deq_got(total);
            for (int64_t r = 0; r < tc.rows; ++r) {
                const size_t off = static_cast<size_t>(r) * static_cast<size_t>(tc.hidden_dim);
                const double inv = row_inv_rms_f64(h_f64, off, tc.hidden_dim);
                for (int i = 0; i < tc.hidden_dim; ++i) {
                    const double w = static_cast<double>(__bfloat162float(h_w[i])) +
                                     static_cast<double>(tc.weight_offset);
                    ref_norm[off + static_cast<size_t>(i)] =
                        h_f64[off + static_cast<size_t>(i)] * inv * w;
                    ASSERT_NE(got_c[off + static_cast<size_t>(i)] & 0x7FU, 0x7FU);
                    deq_got[off + static_cast<size_t>(i)] =
                        decode_e4m3_f64(got_c[off + static_cast<size_t>(i)]) *
                        static_cast<double>(got_s[0]);
                }
            }
            EXPECT_LT(compute_rel_l2(deq_got, ref_norm), 0.04)
                << "FP8 BF16 oracle rows=" << tc.rows << " hidden=" << tc.hidden_dim;
        }

        // FP32 residual variant
        {
            const auto h_x = make_rand_f32(total, rng, -2.5F, 2.5F);
            DevBuf<float> d_x_fused(h_x);
            DevBuf<uint8_t> d_c_fused(total);
            DevBuf<float> d_s_fused(1U);
            d_c_fused.fill_sentinel(kSentinelByte);
            d_s_fused.fill_u32_sentinel();
            d_scratch.fill_sentinel(kSentinelByte);

            DevBuf<float> d_x_ref(h_x);
            DevBuf<uint8_t> d_c_ref(total);
            DevBuf<float> d_s_ref(1U);
            d_c_ref.fill_sentinel(kSentinelByte);
            d_s_ref.fill_u32_sentinel();

            ASSERT_EQ(residual_add_rmsnorm_act_fp8_f32(
                          d_x_fused.ptr, d_b.ptr, d_w.ptr, WarpElemDType::BF16, d_c_fused.ptr,
                          d_s_fused.ptr, tc.rows, tc.hidden_dim, kEps, sc_ptr, sc_bytes, st.handle,
                          tc.weight_offset, tc.fixed_scale),
                      WARP_OK);
            ASSERT_EQ(
                residual_add_f32_bf16(d_x_ref.ptr, d_b.ptr, tc.rows, tc.hidden_dim, st.handle),
                WARP_OK);
            ASSERT_EQ(rmsnorm_act_fp8_f32(d_x_ref.ptr, d_w.ptr, WarpElemDType::BF16, d_c_ref.ptr,
                                          d_s_ref.ptr, tc.rows, tc.hidden_dim, kEps, sc_ptr,
                                          sc_bytes, st.handle, tc.weight_offset, tc.fixed_scale),
                      WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);

            const auto got_x = d_x_fused.download();
            const auto ref_x = d_x_ref.download();
            const auto got_c = d_c_fused.download();
            const auto ref_c = d_c_ref.download();
            const auto got_s = d_s_fused.download();
            const auto ref_s = d_s_ref.download();

            EXPECT_EQ(std::memcmp(got_x.data(), ref_x.data(), d_x_fused.bytes()), 0);
            EXPECT_EQ(std::memcmp(got_c.data(), ref_c.data(), d_c_fused.bytes()), 0);
            EXPECT_EQ(got_s[0], ref_s[0]);
        }
    }
}

// =========================================================================
// 6. Fused Pre-Norm Residual Add + RMSNorm + NVFP4 G16 Quant (BF16 & FP32)
// =========================================================================
TEST(PrenormKernelsGpuTest, ResidualAddRmsNormActNvfp4G16EquivalenceAndOracle) {
    StreamGuard st;
    uint32_t rng = 0x31415926U;

    struct Case {
        int64_t rows;
        int hidden_dim;
        float weight_offset;
        float fixed_gs;
    };
    const std::array<Case, 9> cases = {{
        {1, 2560, 1.0F, 0.0F},   // Single-row 1-pass dynamic
        {7, 2560, 0.0F, 0.0F},   // Multi-row cached dynamic
        {32, 2560, 1.0F, 0.0F},  // Multi-row cached dynamic
        {64, 2560, 1.0F, 0.05F}, // Multi-row cached static (scratch=nullptr)
        {117, 2560, 1.0F, 0.0F}, // Irregular M (tests M-tail pad zeroing)
        {513, 2560, 1.0F, 0.0F}, // Large irregular M (crosses 128-row tile boundary)
        {1, 2560, 1.0F, 0.05F},  // Single-row static
        {9, 96, 1.0F, 0.0F},     // K-tail (6 groups -> 2 padded scale cols)
        {4, 4608, 1.0F, 0.0F},   // Uncached (> 4096) dynamic
    }};

    constexpr float kWeightGs = 0.03F;
    DevBuf<std::byte> d_scratch(kActAmaxScratchBytes);

    for (const Case& tc : cases) {
        const size_t total = static_cast<size_t>(tc.rows) * static_cast<size_t>(tc.hidden_dim);
        const size_t code_bytes = nvfp4_codes_buffer_bytes(tc.rows, tc.hidden_dim);
        const size_t scale_bytes = nvfp4_scale_buffer_bytes(tc.rows, tc.hidden_dim);
        ASSERT_GT(code_bytes, 0U);
        ASSERT_GT(scale_bytes, 0U);

        const auto h_b = make_rand_bf16(total, rng, -2.0F, 2.0F);
        const auto h_w = make_rand_bf16(static_cast<size_t>(tc.hidden_dim), rng, -0.4F, 1.4F);
        const DevBuf<__nv_bfloat16> d_b(h_b);
        const DevBuf<__nv_bfloat16> d_w(h_w);
        void* sc_ptr = (tc.fixed_gs == 0.0F) ? static_cast<void*>(d_scratch.ptr) : nullptr;
        const size_t sc_bytes = (tc.fixed_gs == 0.0F) ? d_scratch.bytes() : 0U;

        // BF16 residual variant
        {
            const auto h_x = make_rand_bf16(total, rng, -2.5F, 2.5F);
            DevBuf<__nv_bfloat16> d_x_fused(h_x);
            DevBuf<uint8_t> d_c_fused(code_bytes);
            DevBuf<uint8_t> d_sc_fused(scale_bytes);
            DevBuf<float> d_gs_fused(1U);
            DevBuf<float> d_al_fused(1U);
            d_c_fused.fill_sentinel(kSentinelByte);
            d_sc_fused.fill_sentinel(kScaleSentinelByte);
            d_gs_fused.fill_u32_sentinel();
            d_al_fused.fill_u32_sentinel();
            d_scratch.fill_sentinel(kSentinelByte);

            DevBuf<__nv_bfloat16> d_x_ref(h_x);
            DevBuf<uint8_t> d_c_ref(code_bytes);
            DevBuf<uint8_t> d_sc_ref(scale_bytes);
            DevBuf<float> d_gs_ref(1U);
            DevBuf<float> d_al_ref(1U);
            d_c_ref.fill_sentinel(kSentinelByte);
            d_sc_ref.fill_sentinel(kScaleSentinelByte);
            d_gs_ref.fill_u32_sentinel();
            d_al_ref.fill_u32_sentinel();

            {
                const PdlScope pdl;
                ASSERT_EQ(residual_add_rmsnorm_act_nvfp4_g16_bf16(
                              d_x_fused.ptr, d_b.ptr, d_w.ptr, WarpElemDType::BF16, d_c_fused.ptr,
                              d_sc_fused.ptr, d_gs_fused.ptr, d_al_fused.ptr, kWeightGs, tc.rows,
                              tc.hidden_dim, kEps, sc_ptr, sc_bytes, st.handle, tc.weight_offset,
                              tc.fixed_gs),
                          WARP_OK);
            }
            ASSERT_EQ(residual_add_bf16(d_x_ref.ptr, d_b.ptr, tc.rows, tc.hidden_dim, st.handle),
                      WARP_OK);
            ASSERT_EQ(rmsnorm_act_nvfp4_g16_bf16(
                          d_x_ref.ptr, d_w.ptr, WarpElemDType::BF16, d_c_ref.ptr, d_sc_ref.ptr,
                          d_gs_ref.ptr, d_al_ref.ptr, kWeightGs, tc.rows, tc.hidden_dim, kEps,
                          sc_ptr, sc_bytes, st.handle, tc.weight_offset, tc.fixed_gs),
                      WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);

            const auto got_x = d_x_fused.download();
            const auto ref_x = d_x_ref.download();
            const auto got_c = d_c_fused.download();
            const auto ref_c = d_c_ref.download();
            const auto got_sc = d_sc_fused.download();
            const auto ref_sc = d_sc_ref.download();
            const auto got_gs = d_gs_fused.download();
            const auto ref_gs = d_gs_ref.download();
            const auto got_al = d_al_fused.download();
            const auto ref_al = d_al_ref.download();

            EXPECT_EQ(std::memcmp(got_x.data(), ref_x.data(), d_x_fused.bytes()), 0);
            EXPECT_EQ(std::memcmp(got_c.data(), ref_c.data(), d_c_fused.bytes()), 0);
            EXPECT_EQ(std::memcmp(got_sc.data(), ref_sc.data(), d_sc_fused.bytes()), 0);
            EXPECT_EQ(got_gs[0], ref_gs[0]);
            EXPECT_EQ(got_al[0], ref_al[0]);

            // Verify every scale byte <= 0x7E (no 0x7F sentinel survives!)
            for (size_t i = 0U; i < got_sc.size(); ++i) {
                ASSERT_LE(got_sc[i], kNvfp4ScaleMax) << "Illegal UE4M3 scale at byte " << i;
            }

            // Independent FP64 oracle check
            std::vector<double> h_f64(total);
            for (size_t i = 0U; i < total; ++i) {
                const __nv_bfloat16 q = f64_to_bf16(static_cast<double>(__bfloat162float(h_x[i])) +
                                                    static_cast<double>(__bfloat162float(h_b[i])));
                h_f64[i] = static_cast<double>(__bfloat162float(q));
            }
            const int64_t k_groups = static_cast<int64_t>(tc.hidden_dim) / kNvfp4GroupSize;
            const int64_t k_tiles = (k_groups + 3LL) / 4LL;
            std::vector<double> ref_norm(total);
            std::vector<double> deq_got(total);
            for (int64_t r = 0; r < tc.rows; ++r) {
                const size_t off = static_cast<size_t>(r) * static_cast<size_t>(tc.hidden_dim);
                const double inv = row_inv_rms_f64(h_f64, off, tc.hidden_dim);
                for (int i = 0; i < tc.hidden_dim; ++i) {
                    const double w = static_cast<double>(__bfloat162float(h_w[i])) +
                                     static_cast<double>(tc.weight_offset);
                    ref_norm[off + static_cast<size_t>(i)] =
                        h_f64[off + static_cast<size_t>(i)] * inv * w;

                    const int64_t kg = static_cast<int64_t>(i) / kNvfp4GroupSize;
                    const size_t byte_idx = (off + static_cast<size_t>(i)) / 2U;
                    const uint8_t packed = got_c[byte_idx];
                    const uint8_t nib =
                        ((i & 1) == 0) ? (packed & 0x0FU) : ((packed >> 4U) & 0x0FU);
                    const uint8_t s_byte = got_sc[nvfp4_scale_offset_host(r, kg, k_tiles)];
                    deq_got[off + static_cast<size_t>(i)] = decode_e2m1_f64(nib) *
                                                            decode_e4m3_f64(s_byte) *
                                                            static_cast<double>(got_gs[0]);
                }
            }
            EXPECT_LT(compute_rel_l2(deq_got, ref_norm), 0.16)
                << "NVFP4 BF16 oracle rows=" << tc.rows << " hidden=" << tc.hidden_dim;
        }

        // FP32 residual variant
        {
            const auto h_x = make_rand_f32(total, rng, -2.5F, 2.5F);
            DevBuf<float> d_x_fused(h_x);
            DevBuf<uint8_t> d_c_fused(code_bytes);
            DevBuf<uint8_t> d_sc_fused(scale_bytes);
            DevBuf<float> d_gs_fused(1U);
            DevBuf<float> d_al_fused(1U);
            d_c_fused.fill_sentinel(kSentinelByte);
            d_sc_fused.fill_sentinel(kScaleSentinelByte);
            d_gs_fused.fill_u32_sentinel();
            d_al_fused.fill_u32_sentinel();
            d_scratch.fill_sentinel(kSentinelByte);

            DevBuf<float> d_x_ref(h_x);
            DevBuf<uint8_t> d_c_ref(code_bytes);
            DevBuf<uint8_t> d_sc_ref(scale_bytes);
            DevBuf<float> d_gs_ref(1U);
            DevBuf<float> d_al_ref(1U);
            d_c_ref.fill_sentinel(kSentinelByte);
            d_sc_ref.fill_sentinel(kScaleSentinelByte);
            d_gs_ref.fill_u32_sentinel();
            d_al_ref.fill_u32_sentinel();

            ASSERT_EQ(residual_add_rmsnorm_act_nvfp4_g16_f32(
                          d_x_fused.ptr, d_b.ptr, d_w.ptr, WarpElemDType::BF16, d_c_fused.ptr,
                          d_sc_fused.ptr, d_gs_fused.ptr, d_al_fused.ptr, kWeightGs, tc.rows,
                          tc.hidden_dim, kEps, sc_ptr, sc_bytes, st.handle, tc.weight_offset,
                          tc.fixed_gs),
                      WARP_OK);
            ASSERT_EQ(
                residual_add_f32_bf16(d_x_ref.ptr, d_b.ptr, tc.rows, tc.hidden_dim, st.handle),
                WARP_OK);
            ASSERT_EQ(rmsnorm_act_nvfp4_g16_f32(
                          d_x_ref.ptr, d_w.ptr, WarpElemDType::BF16, d_c_ref.ptr, d_sc_ref.ptr,
                          d_gs_ref.ptr, d_al_ref.ptr, kWeightGs, tc.rows, tc.hidden_dim, kEps,
                          sc_ptr, sc_bytes, st.handle, tc.weight_offset, tc.fixed_gs),
                      WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);

            const auto got_x = d_x_fused.download();
            const auto ref_x = d_x_ref.download();
            const auto got_c = d_c_fused.download();
            const auto ref_c = d_c_ref.download();
            const auto got_sc = d_sc_fused.download();
            const auto ref_sc = d_sc_ref.download();
            const auto got_gs = d_gs_fused.download();
            const auto ref_gs = d_gs_ref.download();
            const auto got_al = d_al_fused.download();
            const auto ref_al = d_al_ref.download();

            EXPECT_EQ(std::memcmp(got_x.data(), ref_x.data(), d_x_fused.bytes()), 0);
            EXPECT_EQ(std::memcmp(got_c.data(), ref_c.data(), d_c_fused.bytes()), 0);
            EXPECT_EQ(std::memcmp(got_sc.data(), ref_sc.data(), d_sc_fused.bytes()), 0);
            EXPECT_EQ(got_gs[0], ref_gs[0]);
            EXPECT_EQ(got_al[0], ref_al[0]);
        }
    }

    // CUDA Graph capture & replay for fused dynamic NVFP4 pre-norm + quant
    {
        constexpr int64_t kRows = 32LL;
        constexpr int kHidden = 2560;
        const size_t total = static_cast<size_t>(kRows) * static_cast<size_t>(kHidden);
        const auto h_x = make_rand_bf16(total, rng, -2.0F, 2.0F);
        const auto h_b = make_rand_bf16(total, rng, -1.5F, 1.5F);
        const auto h_w = make_rand_bf16(static_cast<size_t>(kHidden), rng, -0.5F, 1.5F);

        DevBuf<__nv_bfloat16> d_x(h_x);
        const DevBuf<__nv_bfloat16> d_b(h_b);
        const DevBuf<__nv_bfloat16> d_w(h_w);
        DevBuf<uint8_t> d_c(nvfp4_codes_buffer_bytes(kRows, kHidden));
        DevBuf<uint8_t> d_sc(nvfp4_scale_buffer_bytes(kRows, kHidden));
        DevBuf<float> d_gs(1U);
        DevBuf<float> d_al(1U);

        d_c.fill_sentinel(kSentinelByte);
        d_sc.fill_sentinel(kScaleSentinelByte);
        d_gs.fill_u32_sentinel();
        d_al.fill_u32_sentinel();
        d_scratch.fill_sentinel(kSentinelByte);

        ASSERT_EQ(residual_add_rmsnorm_act_nvfp4_g16_bf16(
                      d_x.ptr, d_b.ptr, d_w.ptr, WarpElemDType::BF16, d_c.ptr, d_sc.ptr, d_gs.ptr,
                      d_al.ptr, kWeightGs, kRows, kHidden, kEps, d_scratch.ptr, d_scratch.bytes(),
                      st.handle, 1.0F, 0.0F),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);
        const auto eager_x = d_x.download();
        const auto eager_c = d_c.download();
        const auto eager_sc = d_sc.download();
        const auto eager_gs = d_gs.download();
        const auto eager_al = d_al.download();

        // Reset input and capture CUDA Graph
        d_x.upload(h_x);
        ScopedCudaGraph graph;
        ASSERT_EQ(cudaStreamBeginCapture(st.handle, cudaStreamCaptureModeThreadLocal), cudaSuccess);
        {
            const PdlScope pdl;
            ASSERT_EQ(residual_add_rmsnorm_act_nvfp4_g16_bf16(
                          d_x.ptr, d_b.ptr, d_w.ptr, WarpElemDType::BF16, d_c.ptr, d_sc.ptr,
                          d_gs.ptr, d_al.ptr, kWeightGs, kRows, kHidden, kEps, d_scratch.ptr,
                          d_scratch.bytes(), st.handle, 1.0F, 0.0F),
                      WARP_OK);
        }
        ASSERT_EQ(cudaStreamEndCapture(st.handle, &graph.handle), cudaSuccess);

        ScopedCudaGraphExec exec;
        ASSERT_EQ(cudaGraphInstantiate(&exec.handle, graph.handle, 0ULL), cudaSuccess);
        d_x.upload(h_x);
        d_c.fill_sentinel(0x5A, st.handle);
        d_sc.fill_sentinel(kScaleSentinelByte, st.handle);
        d_scratch.fill_sentinel(0x5A, st.handle);
        ASSERT_EQ(cudaGraphLaunch(exec.handle, st.handle), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(st.handle), cudaSuccess);

        EXPECT_EQ(std::memcmp(d_x.download().data(), eager_x.data(), d_x.bytes()), 0);
        EXPECT_EQ(std::memcmp(d_c.download().data(), eager_c.data(), d_c.bytes()), 0);
        EXPECT_EQ(std::memcmp(d_sc.download().data(), eager_sc.data(), d_sc.bytes()), 0);
        EXPECT_EQ(d_gs.download()[0], eager_gs[0]);
        EXPECT_EQ(d_al.download()[0], eager_al[0]);
    }
}

// =========================================================================
// 7. Negative Launcher Matrix (WARP_ERR_INVALID_ARG, Zero Launch, Sentinels)
// =========================================================================
TEST(PrenormKernelsGpuTest, NegativeLauncherMatrixSentinelUntouched) {
    StreamGuard st;
    const cudaStream_t stream = st.handle;
    const float kNan = std::numeric_limits<float>::quiet_NaN();
    const float kInf = std::numeric_limits<float>::infinity();
    constexpr int64_t kOverI32 = static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1LL;

    DevBuf<uint8_t> d_in(16384U);
    DevBuf<uint8_t> d_w(16384U);
    DevBuf<uint8_t> d_out1(16384U);
    DevBuf<uint8_t> d_out2(16384U);
    DevBuf<uint8_t> d_sc(kActAmaxScratchBytes + 1024U);
    DevBuf<uint8_t> d_gs(256U);
    DevBuf<uint8_t> d_al(256U);

    d_in.fill_sentinel(kSentinelByte);
    d_out1.fill_sentinel(kSentinelByte);
    d_out2.fill_sentinel(kSentinelByte);
    d_sc.fill_sentinel(kSentinelByte);
    d_gs.fill_sentinel(kSentinelByte);
    d_al.fill_sentinel(kSentinelByte);

    auto* x_bf16 = reinterpret_cast<__nv_bfloat16*>(d_in.ptr);
    auto* x_f32 = reinterpret_cast<float*>(d_in.ptr);
    const auto* b_bf16 = reinterpret_cast<const __nv_bfloat16*>(d_w.ptr);
    const auto* idx_i32 = reinterpret_cast<const int32_t*>(d_w.ptr);
    const auto* w_void = static_cast<const void*>(d_w.ptr);
    auto* out_bf16 = reinterpret_cast<__nv_bfloat16*>(d_out1.ptr);
    auto* out_f32 = reinterpret_cast<float*>(d_out1.ptr);
    auto* out_bf16_b = reinterpret_cast<__nv_bfloat16*>(d_out2.ptr);
    auto* out_c = d_out1.ptr;
    auto* out_s = d_out2.ptr;
    auto* sc = static_cast<void*>(d_sc.ptr);
    auto* out_gs = reinterpret_cast<float*>(d_gs.ptr);
    auto* out_al = reinterpret_cast<float*>(d_al.ptr);

    // 1. gather_rows_{bf16,f32}
    EXPECT_EQ(gather_rows_bf16(nullptr, idx_i32, out_bf16, 4, 64, 16, stream),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(gather_rows_bf16(x_bf16, nullptr, out_bf16, 4, 64, 16, stream), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(gather_rows_bf16(x_bf16, idx_i32, nullptr, 4, 64, 16, stream), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(gather_rows_bf16(x_bf16, idx_i32, out_bf16, 0, 64, 16, stream), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(gather_rows_bf16(x_bf16, idx_i32, out_bf16, kOverI32, 64, 16, stream),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(gather_rows_bf16(x_bf16, idx_i32, out_bf16, 4, 0, 16, stream), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(gather_rows_bf16(x_bf16, idx_i32, out_bf16, 4, 64, 0, stream), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(gather_rows_bf16(reinterpret_cast<const __nv_bfloat16*>(d_in.ptr + 1), idx_i32,
                               out_bf16, 4, 64, 16, stream),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(gather_rows_bf16(x_bf16, reinterpret_cast<const int32_t*>(d_w.ptr + 2), out_bf16, 4,
                               64, 16, stream),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(gather_rows_f32(nullptr, idx_i32, out_f32, 4, 64, 16, stream), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(gather_rows_f32(reinterpret_cast<const float*>(d_in.ptr + 2), idx_i32, out_f32, 4, 64,
                              16, stream),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(gather_rows_f32(x_f32, idx_i32, reinterpret_cast<float*>(d_out1.ptr + 2), 4, 64, 16,
                              stream),
              WARP_ERR_INVALID_ARG);

    // 2. residual_add_{bf16,f32_bf16}
    EXPECT_EQ(residual_add_bf16(nullptr, b_bf16, 4, 64, stream), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(residual_add_bf16(x_bf16, nullptr, 4, 64, stream), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(residual_add_bf16(x_bf16, b_bf16, 0, 64, stream), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(residual_add_bf16(x_bf16, b_bf16, kOverI32, 64, stream), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(residual_add_bf16(x_bf16, b_bf16, 4, 0, stream), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(
        residual_add_bf16(reinterpret_cast<__nv_bfloat16*>(d_in.ptr + 1), b_bf16, 4, 64, stream),
        WARP_ERR_INVALID_ARG);
    EXPECT_EQ(residual_add_f32_bf16(nullptr, b_bf16, 4, 64, stream), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(residual_add_f32_bf16(reinterpret_cast<float*>(d_in.ptr + 2), b_bf16, 4, 64, stream),
              WARP_ERR_INVALID_ARG);

    // 3. residual_add_prenorm_{bf16,f32}
    EXPECT_EQ(residual_add_prenorm_bf16(nullptr, b_bf16, w_void, WarpElemDType::BF16, out_bf16, 4,
                                        64, kEps, stream),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(residual_add_prenorm_bf16(x_bf16, nullptr, w_void, WarpElemDType::BF16, out_bf16, 4,
                                        64, kEps, stream),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(residual_add_prenorm_bf16(x_bf16, b_bf16, w_void, WarpElemDType::BF16, nullptr, 4, 64,
                                        kEps, stream),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(residual_add_prenorm_bf16(x_bf16, b_bf16, w_void, WarpElemDType::F32, out_bf16, 4, 64,
                                        kEps, stream),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(residual_add_prenorm_bf16(x_bf16, b_bf16, w_void, WarpElemDType::BF16, out_bf16, 4,
                                        64, -1.0F, stream),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(residual_add_prenorm_bf16(x_bf16, b_bf16, w_void, WarpElemDType::BF16, out_bf16, 4,
                                        64, kEps, stream, kNan),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(residual_add_prenorm_f32(reinterpret_cast<float*>(d_in.ptr + 2), b_bf16, w_void,
                                       WarpElemDType::BF16, out_bf16, 4, 64, kEps, stream),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(residual_add_prenorm_f32(x_f32, b_bf16, w_void, WarpElemDType::BF16, out_bf16, 0, 64,
                                       kEps, stream),
              WARP_ERR_INVALID_ARG);

    // 4. bf16_dual_proj_split_out
    EXPECT_EQ(
        bf16_dual_proj_split_out(nullptr, b_bf16, b_bf16, out_bf16, out_bf16_b, 4, 32, 64, stream),
        WARP_ERR_INVALID_ARG);
    EXPECT_EQ(
        bf16_dual_proj_split_out(x_bf16, nullptr, b_bf16, out_bf16, out_bf16_b, 4, 32, 64, stream),
        WARP_ERR_INVALID_ARG);
    EXPECT_EQ(
        bf16_dual_proj_split_out(x_bf16, b_bf16, nullptr, out_bf16, out_bf16_b, 4, 32, 64, stream),
        WARP_ERR_INVALID_ARG);
    EXPECT_EQ(
        bf16_dual_proj_split_out(x_bf16, b_bf16, b_bf16, nullptr, out_bf16_b, 4, 32, 64, stream),
        WARP_ERR_INVALID_ARG);
    EXPECT_EQ(
        bf16_dual_proj_split_out(x_bf16, b_bf16, b_bf16, out_bf16, nullptr, 4, 32, 64, stream),
        WARP_ERR_INVALID_ARG);
    EXPECT_EQ(
        bf16_dual_proj_split_out(x_bf16, b_bf16, b_bf16, out_bf16, out_bf16_b, 0, 32, 64, stream),
        WARP_ERR_INVALID_ARG);
    EXPECT_EQ(
        bf16_dual_proj_split_out(x_bf16, b_bf16, b_bf16, out_bf16, out_bf16_b, 4, 0, 64, stream),
        WARP_ERR_INVALID_ARG);
    EXPECT_EQ(
        bf16_dual_proj_split_out(x_bf16, b_bf16, b_bf16, out_bf16, out_bf16_b, 4, 32, 0, stream),
        WARP_ERR_INVALID_ARG);
    EXPECT_EQ(bf16_dual_proj_split_out(reinterpret_cast<const __nv_bfloat16*>(d_in.ptr + 1), b_bf16,
                                       b_bf16, out_bf16, out_bf16_b, 4, 32, 64, stream),
              WARP_ERR_INVALID_ARG);

    // 5. residual_add_rmsnorm_act_fp8_{bf16,f32}
    EXPECT_EQ(residual_add_rmsnorm_act_fp8_bf16(nullptr, b_bf16, w_void, WarpElemDType::BF16, out_c,
                                                out_gs, 2, 64, kEps, sc, kActAmaxScratchBytes,
                                                stream),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(residual_add_rmsnorm_act_fp8_bf16(x_bf16, nullptr, w_void, WarpElemDType::BF16, out_c,
                                                out_gs, 2, 64, kEps, sc, kActAmaxScratchBytes,
                                                stream),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(residual_add_rmsnorm_act_fp8_bf16(x_bf16, b_bf16, w_void, WarpElemDType::BF16,
                                                nullptr, out_gs, 2, 64, kEps, sc,
                                                kActAmaxScratchBytes, stream),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(residual_add_rmsnorm_act_fp8_bf16(x_bf16, b_bf16, w_void, WarpElemDType::BF16, out_c,
                                                nullptr, 2, 64, kEps, sc, kActAmaxScratchBytes,
                                                stream),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(residual_add_rmsnorm_act_fp8_bf16(x_bf16, b_bf16, w_void, WarpElemDType::F32, out_c,
                                                out_gs, 2, 64, kEps, sc, kActAmaxScratchBytes,
                                                stream),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(residual_add_rmsnorm_act_fp8_bf16(x_bf16, b_bf16, w_void, WarpElemDType::BF16, out_c,
                                                out_gs, 2, 64, kEps, nullptr, kActAmaxScratchBytes,
                                                stream),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(residual_add_rmsnorm_act_fp8_bf16(x_bf16, b_bf16, w_void, WarpElemDType::BF16, out_c,
                                                out_gs, 2, 64, kEps, sc, kActAmaxScratchBytes - 1U,
                                                stream),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(residual_add_rmsnorm_act_fp8_f32(reinterpret_cast<float*>(d_in.ptr + 2), b_bf16,
                                               w_void, WarpElemDType::BF16, out_c, out_gs, 2, 64,
                                               kEps, sc, kActAmaxScratchBytes, stream),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(residual_add_rmsnorm_act_fp8_f32(x_f32, b_bf16, w_void, WarpElemDType::BF16, out_c,
                                               out_gs, 2, 64, kEps, sc, kActAmaxScratchBytes,
                                               stream, 0.0F, -1.0F),
              WARP_ERR_INVALID_ARG);

    // 6. residual_add_rmsnorm_act_nvfp4_g16_{bf16,f32}
    EXPECT_EQ(residual_add_rmsnorm_act_nvfp4_g16_bf16(nullptr, b_bf16, w_void, WarpElemDType::BF16,
                                                      out_c, out_s, out_gs, out_al, 1.0F, 2, 64,
                                                      kEps, sc, kActAmaxScratchBytes, stream),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(residual_add_rmsnorm_act_nvfp4_g16_bf16(x_bf16, nullptr, w_void, WarpElemDType::BF16,
                                                      out_c, out_s, out_gs, out_al, 1.0F, 2, 64,
                                                      kEps, sc, kActAmaxScratchBytes, stream),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(residual_add_rmsnorm_act_nvfp4_g16_bf16(
                  x_bf16, reinterpret_cast<const __nv_bfloat16*>(d_w.ptr + 8), w_void,
                  WarpElemDType::BF16, out_c, out_s, out_gs, out_al, 1.0F, 2, 64, kEps, sc,
                  kActAmaxScratchBytes, stream),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(residual_add_rmsnorm_act_nvfp4_g16_bf16(x_bf16, b_bf16, w_void, WarpElemDType::BF16,
                                                      out_c, out_s, out_gs, out_al, 1.0F, 2, 48,
                                                      kEps, sc, kActAmaxScratchBytes, stream),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(residual_add_rmsnorm_act_nvfp4_g16_bf16(x_bf16, b_bf16, w_void, WarpElemDType::BF16,
                                                      out_c + 128, out_s, out_gs, out_al, 1.0F, 2,
                                                      64, kEps, sc, kActAmaxScratchBytes, stream),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(residual_add_rmsnorm_act_nvfp4_g16_bf16(x_bf16, b_bf16, w_void, WarpElemDType::BF16,
                                                      out_c, out_s + 16, out_gs, out_al, 1.0F, 2,
                                                      64, kEps, sc, kActAmaxScratchBytes, stream),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(residual_add_rmsnorm_act_nvfp4_g16_f32(x_f32, b_bf16, w_void, WarpElemDType::BF16,
                                                     out_c, out_s, out_gs, out_al, 0.0F, 2, 64,
                                                     kEps, sc, kActAmaxScratchBytes, stream),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(residual_add_rmsnorm_act_nvfp4_g16_f32(x_f32, b_bf16, w_void, WarpElemDType::BF16,
                                                     out_c, out_s, out_gs, out_al, 1.0F, 2, 64,
                                                     kInf, sc, kActAmaxScratchBytes, stream),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(residual_add_rmsnorm_act_nvfp4_g16_f32(
                  x_f32, b_bf16, w_void, WarpElemDType::BF16, out_c, out_s, out_gs, out_al, 1.0F, 2,
                  64, kEps, sc, kActAmaxScratchBytes, stream, 0.0F, -0.5F),
              WARP_ERR_INVALID_ARG);

    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    expect_all_sentinel(d_in);
    expect_all_sentinel(d_out1);
    expect_all_sentinel(d_out2);
    expect_all_sentinel(d_sc);
    expect_all_sentinel(d_gs);
    expect_all_sentinel(d_al);
}

} // namespace
} // namespace warp::kernels
