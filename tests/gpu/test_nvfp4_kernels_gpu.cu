#include "golden.hpp"
#include "vmm_test_helpers.cuh"
#include "warp/cublaslt_executor.hpp"
#include "warp/kernels/elementwise.hpp"
#include "warp/kernels/nvfp4_epilogue.hpp"
#include "warp/kernels/nvfp4_gemm.hpp"
#include "warp/kernels/quantize.hpp"
#include "warp/pdl_state.hpp"
#include "warp/vmm.hpp"
#include "warp/vmm_arenas.hpp"
#include "warp/warp_format.hpp"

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
#include <queue>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace warp::kernels {
namespace {

using vmm_test::device_ptr_cast;
using vmm_test::ScopedCudaStream;
using vmm_test::ScopedStreamRegistration;

constexpr int kSentinelByte = 0xA5;
constexpr int kScaleSentinelByte = 0x7F; // Illegal UE4M3 sentinel (catches missed writes)
constexpr uint32_t kScalarSentinelU32 = 0xDEADBEEFU;
constexpr size_t kCublasLtWorkspaceBytes = 32ULL * 1024ULL * 1024ULL;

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
    [[nodiscard]] std::byte* raw_bytes() noexcept { return reinterpret_cast<std::byte*>(ptr); }
    [[nodiscard]] const std::byte* raw_bytes() const noexcept {
        return reinterpret_cast<const std::byte*>(ptr);
    }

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

[[nodiscard]] float rand_sym(uint32_t& rng, float scale = 1.0F) noexcept {
    const float u = static_cast<float>(xorshift32(rng) & 0x00FFFFFFU) / 16777216.0F;
    return ((2.0F * u) - 1.0F) * scale;
}

[[nodiscard]] __nv_bfloat16 f32_to_bf16(float x) noexcept {
    return __float2bfloat16_rn(x);
}

[[nodiscard]] float bf16_to_f32(__nv_bfloat16 x) noexcept {
    return __bfloat162float(x);
}

[[nodiscard]] __nv_bfloat16 bits_to_bf16(uint16_t bits) noexcept {
    __nv_bfloat16_raw raw{};
    raw.x = bits;
    return __nv_bfloat16(raw);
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

[[nodiscard]] double silu_f64(double g) noexcept {
    if (g >= 0.0) {
        return g / (1.0 + std::exp(-g));
    }
    const double e = std::exp(g);
    return (g * e) / (1.0 + e);
}

// Clean-room FP64 E2M1 decoder (independent of hardware PTX / CUDA headers).
[[nodiscard]] double decode_e2m1_f64(uint8_t nib) noexcept {
    constexpr std::array<double, 8U> kMag = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    const double mag = kMag[nib & 0x07U];
    return ((nib & 0x08U) != 0U) ? -mag : mag;
}

// Clean-room FP64 OCP FP8 E4M3 finite decoder (valid codes: 0x00..0x7E and 0x80..0xFE).
[[nodiscard]] double decode_e4m3_f64(uint8_t code) noexcept {
    const double sign = ((code & 0x80U) != 0U) ? -1.0 : 1.0;
    const int exp = static_cast<int>((code >> 3U) & 0x0FU);
    const int mant = static_cast<int>(code & 0x07U);
    if (exp == 0) {
        return sign * std::ldexp(static_cast<double>(mant), -9);
    }
    return sign * std::ldexp(1.0 + (static_cast<double>(mant) / 8.0), exp - 7);
}

[[nodiscard]] uint8_t encode_e4m3_rn_satfinite_f64(double v) noexcept {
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

[[nodiscard]] int e4m3_signed_rank(uint8_t code) noexcept {
    const int mag = static_cast<int>(code & 0x7FU);
    return ((code & 0x80U) != 0U) ? -mag : mag;
}

struct Nvfp4MatrixHost {
    std::vector<uint8_t> codes;
    std::vector<uint8_t> scales;
    std::vector<double> deq_f64; // Dequantized without global_scale: E2M1 * UE4M3
};

[[nodiscard]] Nvfp4MatrixHost make_synthetic_nvfp4(int64_t rows, int64_t k, uint32_t& rng,
                                                   bool include_zero_blocks = true) {
    const uint64_t u_rows = static_cast<uint64_t>(rows);
    const uint64_t u_k = static_cast<uint64_t>(k);
    const uint64_t k_groups = u_k / static_cast<uint64_t>(kNvfp4GroupSize);

    Nvfp4MatrixHost m;
    m.codes.resize(nvfp4_codes_buffer_bytes(rows, k), 0U);
    m.scales.assign(nvfp4_scale_buffer_bytes(rows, k), kNvfp4ScalePad);
    m.deq_f64.assign(static_cast<size_t>(u_rows * u_k), 0.0);

    for (uint64_t r = 0ULL; r < u_rows; ++r) {
        for (uint64_t kg = 0ULL; kg < k_groups; ++kg) {
            const bool zero_blk =
                include_zero_blocks && (((r * 13ULL + kg * 7ULL) % 19ULL) == 0ULL);
            // UE4M3 in [0x24, 0x3C] => [0.1875, 1.5] keeps dot products well conditioned.
            const uint8_t sc_byte =
                zero_blk ? kNvfp4ScalePad : static_cast<uint8_t>(0x24U + (xorshift32(rng) % 25U));
            m.scales[warp::warp_nvfp4_scale_index(r, kg, u_k)] = sc_byte;
            const double sc_val = decode_e4m3_f64(sc_byte);

            const size_t code_base = static_cast<size_t>((r * (u_k / 2ULL)) + (kg * 8ULL));
            const size_t deq_base = static_cast<size_t>((r * u_k) + (kg * 16ULL));
            for (size_t b = 0U; b < 8U; ++b) {
                const uint8_t lo = zero_blk ? 0U : static_cast<uint8_t>(xorshift32(rng) & 0x0FU);
                const uint8_t hi = zero_blk ? 0U : static_cast<uint8_t>(xorshift32(rng) & 0x0FU);
                m.codes[code_base + b] = static_cast<uint8_t>(lo | static_cast<uint8_t>(hi << 4U));
                m.deq_f64[deq_base + (2U * b)] = decode_e2m1_f64(lo) * sc_val;
                m.deq_f64[deq_base + (2U * b) + 1U] = decode_e2m1_f64(hi) * sc_val;
            }
        }
    }
    return m;
}

struct Fp8MatrixHost {
    std::vector<uint8_t> codes;
    std::vector<double> deq_f64; // Decoded E4M3 without w_global_scale
};

[[nodiscard]] Fp8MatrixHost make_synthetic_fp8(int64_t rows, int64_t k, uint32_t& rng) {
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(k);
    Fp8MatrixHost m;
    m.codes.resize(total);
    m.deq_f64.resize(total);
    for (size_t i = 0U; i < total; ++i) {
        // Sample finite E4M3 in [0x00..0x48] with random sign -> magnitudes up to ~4.0.
        const uint32_t r = xorshift32(rng);
        const uint8_t mag = static_cast<uint8_t>(r % 0x49U);
        const uint8_t sign = ((r & 0x100U) != 0U) ? 0x80U : 0x00U;
        const uint8_t code = static_cast<uint8_t>(sign | mag);
        m.codes[i] = code;
        m.deq_f64[i] = decode_e4m3_f64(code);
    }
    return m;
}

[[nodiscard]] std::vector<__nv_bfloat16> make_rand_bf16(size_t n, uint32_t& rng, float scale) {
    std::vector<__nv_bfloat16> v(n);
    for (__nv_bfloat16& x : v) {
        x = f32_to_bf16(rand_sym(rng, scale));
    }
    return v;
}

[[nodiscard]] std::vector<float> make_rand_f32(size_t n, uint32_t& rng, float scale) {
    std::vector<float> v(n);
    for (float& x : v) {
        x = rand_sym(rng, scale);
    }
    return v;
}

void compute_gate_up_swiglu_f64_row(const Nvfp4MatrixHost& a, const Nvfp4MatrixHost& w_gu,
                                    double alpha, int64_t row, int64_t ffn_dim, int64_t k_dim,
                                    std::vector<double>& y_ref, std::vector<double>& y_tol) {
    y_ref.resize(static_cast<size_t>(ffn_dim));
    y_tol.resize(static_cast<size_t>(ffn_dim));
    const double eps_k = std::ldexp(1.0, -16);
    const double* a_row =
        a.deq_f64.data() + (static_cast<size_t>(row) * static_cast<size_t>(k_dim));

    for (int64_t c = 0LL; c < ffn_dim; ++c) {
        const double* wg =
            w_gu.deq_f64.data() + (static_cast<size_t>(c) * static_cast<size_t>(k_dim));
        const double* wu =
            w_gu.deq_f64.data() + (static_cast<size_t>(ffn_dim + c) * static_cast<size_t>(k_dim));
        double g_acc = 0.0;
        double g_abs = 0.0;
        double u_acc = 0.0;
        double u_abs = 0.0;
        for (int64_t k = 0LL; k < k_dim; ++k) {
            const double av = a_row[k];
            const double pg = av * wg[k];
            const double pu = av * wu[k];
            g_acc += pg;
            g_abs += std::fabs(pg);
            u_acc += pu;
            u_abs += std::fabs(pu);
        }
        const double g = g_acc * alpha;
        const double u = u_acc * alpha;
        const double dg = eps_k * (g_abs * std::fabs(alpha));
        const double du = eps_k * (u_abs * std::fabs(alpha));
        const double sg = silu_f64(g);
        const double y = sg * u;
        y_ref[static_cast<size_t>(c)] = y;
        // Propagate GEMM rounding bounds through SwiGLU (|silu'(g)| < 1.1) + BF16 rounding + expf.
        y_tol[static_cast<size_t>(c)] = ulp_bf16(y) + (1.15 * dg * (std::fabs(u) + du)) +
                                        (std::fabs(sg) * du) + (4.0e-7 * (std::fabs(y) + 1.0e-6));
    }
}

struct Nvfp4QuantF64Oracle {
    std::vector<uint8_t> codes;
    std::vector<uint8_t> scales;
    std::vector<double> deq_f64;
    float global_scale = 1.0F;
    float alpha = 1.0F;
};

[[nodiscard]] Nvfp4QuantF64Oracle quantize_f64_to_nvfp4_oracle(const std::vector<double>& y,
                                                               int64_t rows, int64_t k_dim,
                                                               float weight_global_scale,
                                                               float fixed_global_scale) {
    const uint64_t u_rows = static_cast<uint64_t>(rows);
    const uint64_t u_k = static_cast<uint64_t>(k_dim);
    const uint64_t k_groups = u_k / static_cast<uint64_t>(kNvfp4GroupSize);

    Nvfp4QuantF64Oracle out;
    out.codes.assign(nvfp4_codes_buffer_bytes(rows, k_dim), 0U);
    out.scales.assign(nvfp4_scale_buffer_bytes(rows, k_dim), kNvfp4ScalePad);
    out.deq_f64.assign(static_cast<size_t>(u_rows * u_k), 0.0);

    if (fixed_global_scale > 0.0F) {
        out.global_scale = fixed_global_scale;
    } else {
        double amax = 0.0;
        for (const double v : y) {
            amax = std::max(amax, std::fabs(v));
        }
        out.global_scale = (amax == 0.0) ? 1.0F : static_cast<float>(amax / (448.0 * 6.0));
    }
    out.alpha = weight_global_scale * out.global_scale;
    const double sg = static_cast<double>(out.global_scale);

    for (uint64_t r = 0ULL; r < u_rows; ++r) {
        for (uint64_t kg = 0ULL; kg < k_groups; ++kg) {
            const size_t y_base = static_cast<size_t>((r * u_k) + (kg * 16ULL));
            double group_amax = 0.0;
            for (size_t j = 0U; j < 16U; ++j) {
                group_amax = std::max(group_amax, std::fabs(y[y_base + j]));
            }
            const size_t s_idx = warp::warp_nvfp4_scale_index(r, kg, u_k);
            if (group_amax == 0.0) {
                out.scales[s_idx] = kNvfp4ScalePad;
                continue;
            }
            const double raw_s = group_amax / (6.0 * sg);
            const double s_sat = std::clamp(raw_s, std::ldexp(1.0, -9), 448.0);
            const uint8_t sc_byte = encode_e4m3_rn_satfinite_f64(s_sat);
            out.scales[s_idx] = sc_byte;
            const double s_blk = decode_e4m3_f64(sc_byte);
            const double total_scale = s_blk * sg;

            const size_t code_base = static_cast<size_t>((r * (u_k / 2ULL)) + (kg * 8ULL));
            for (size_t b = 0U; b < 8U; ++b) {
                const uint8_t n0 = encode_e2m1_rn_satfinite_f64(y[y_base + (2U * b)] / total_scale);
                const uint8_t n1 =
                    encode_e2m1_rn_satfinite_f64(y[y_base + (2U * b) + 1U] / total_scale);
                out.codes[code_base + b] =
                    static_cast<uint8_t>(n0 | static_cast<uint8_t>(n1 << 4U));
                out.deq_f64[y_base + (2U * b)] = decode_e2m1_f64(n0) * total_scale;
                out.deq_f64[y_base + (2U * b) + 1U] = decode_e2m1_f64(n1) * total_scale;
            }
        }
    }
    return out;
}

[[nodiscard]] std::vector<double> dequantize_nvfp4_f64(const std::vector<uint8_t>& codes,
                                                       const std::vector<uint8_t>& scales,
                                                       double global_scale, int64_t rows,
                                                       int64_t k_dim) {
    const uint64_t u_rows = static_cast<uint64_t>(rows);
    const uint64_t u_k = static_cast<uint64_t>(k_dim);
    const uint64_t k_groups = u_k / static_cast<uint64_t>(kNvfp4GroupSize);
    std::vector<double> out(static_cast<size_t>(u_rows * u_k), 0.0);

    for (uint64_t r = 0ULL; r < u_rows; ++r) {
        for (uint64_t kg = 0ULL; kg < k_groups; ++kg) {
            const uint8_t sc_byte = scales[warp::warp_nvfp4_scale_index(r, kg, u_k)];
            const double total_scale = decode_e4m3_f64(sc_byte) * global_scale;
            const size_t code_base = static_cast<size_t>((r * (u_k / 2ULL)) + (kg * 8ULL));
            const size_t dst_base = static_cast<size_t>((r * u_k) + (kg * 16ULL));
            for (size_t b = 0U; b < 8U; ++b) {
                const uint8_t packed = codes[code_base + b];
                out[dst_base + (2U * b)] = decode_e2m1_f64(packed & 0x0FU) * total_scale;
                out[dst_base + (2U * b) + 1U] =
                    decode_e2m1_f64((packed >> 4U) & 0x0FU) * total_scale;
            }
        }
    }
    return out;
}

void verify_nvfp4_scale_invariants(const std::vector<uint8_t>& scales, int64_t rows, int64_t k_dim,
                                   const char* label) {
    const uint64_t u_rows = static_cast<uint64_t>(rows);
    const uint64_t u_k = static_cast<uint64_t>(k_dim);
    const uint64_t k_groups = u_k / static_cast<uint64_t>(kNvfp4GroupSize);
    const uint64_t padded_rows =
        ((u_rows + kNvfp4ScaleTileRows - 1ULL) / kNvfp4ScaleTileRows) * kNvfp4ScaleTileRows;
    const uint64_t padded_k_groups =
        ((k_groups + kNvfp4ScaleTileCols - 1ULL) / kNvfp4ScaleTileCols) * kNvfp4ScaleTileCols;

    ASSERT_EQ(scales.size(), nvfp4_scale_buffer_bytes(rows, k_dim)) << label;
    for (size_t i = 0U; i < scales.size(); ++i) {
        ASSERT_LE(scales[i], kNvfp4ScaleMax) << label << " illegal UE4M3 byte at idx=" << i;
    }
    // Check K-tail columns on live rows.
    for (uint64_t r = 0ULL; r < u_rows; ++r) {
        for (uint64_t kg = k_groups; kg < padded_k_groups; ++kg) {
            ASSERT_EQ(scales[warp::warp_nvfp4_scale_index(r, kg, u_k)], kNvfp4ScalePad)
                << label << " non-zero K-tail r=" << r << " kg=" << kg;
        }
    }
    // Check M-tail rows across all columns.
    for (uint64_t r = u_rows; r < padded_rows; ++r) {
        for (uint64_t kg = 0ULL; kg < padded_k_groups; ++kg) {
            ASSERT_EQ(scales[warp::warp_nvfp4_scale_index(r, kg, u_k)], kNvfp4ScalePad)
                << label << " non-zero M-tail r=" << r << " kg=" << kg;
        }
    }
}

[[nodiscard]] std::vector<double> rmsnorm_f64_oracle(const std::vector<double>& x,
                                                     const std::vector<__nv_bfloat16>* weight,
                                                     int64_t rows, int64_t k_dim, float eps,
                                                     float weight_offset) {
    std::vector<double> y(static_cast<size_t>(rows * k_dim), 0.0);
    for (int64_t r = 0LL; r < rows; ++r) {
        const size_t base = static_cast<size_t>(r * k_dim);
        double ss = 0.0;
        for (int64_t k = 0LL; k < k_dim; ++k) {
            const double v = x[base + static_cast<size_t>(k)];
            ss += v * v;
        }
        const double inv_rms =
            1.0 / std::sqrt((ss / static_cast<double>(k_dim)) + static_cast<double>(eps));
        for (int64_t k = 0LL; k < k_dim; ++k) {
            double v = x[base + static_cast<size_t>(k)] * inv_rms;
            if (weight != nullptr) {
                const double w =
                    static_cast<double>(bf16_to_f32((*weight)[static_cast<size_t>(k)]));
                v *= (weight_offset == 0.0F) ? w : (w + static_cast<double>(weight_offset));
            }
            y[base + static_cast<size_t>(k)] = v;
        }
    }
    return y;
}

[[nodiscard]] uint32_t count_straddling_2d_boxes(uint64_t rel_start, uint32_t height_rows,
                                                 uint64_t stride_bytes, uint32_t box_x,
                                                 uint32_t box_y) noexcept {
    const uint32_t tiles_y = (height_rows + box_y - 1U) / box_y;
    uint32_t count = 0U;
    for (uint32_t ty = 0U; ty < tiles_y; ++ty) {
        const uint32_t first_row = ty * box_y;
        const uint32_t last_row = std::min(first_row + box_y, height_rows) - 1U;
        const uint64_t first_byte = rel_start + (static_cast<uint64_t>(first_row) * stride_bytes);
        const uint64_t last_byte =
            rel_start + (static_cast<uint64_t>(last_row) * stride_bytes) + (box_x - 1U);
        if ((first_byte / kVmmPageBytes) < (last_byte / kVmmPageBytes)) {
            ++count;
        }
    }
    return count;
}

[[nodiscard]] std::vector<bool> extract_graph_kernel_programmatic_edges(cudaGraph_t graph) {
    size_t num_nodes = 0U;
    EXPECT_EQ(cudaGraphGetNodes(graph, nullptr, &num_nodes), cudaSuccess);
    std::vector<cudaGraphNode_t> nodes(num_nodes);
    if (num_nodes > 0U) {
        EXPECT_EQ(cudaGraphGetNodes(graph, nodes.data(), &num_nodes), cudaSuccess);
    }

    size_t num_edges = 0U;
    EXPECT_EQ(cudaGraphGetEdges(graph, nullptr, nullptr, nullptr, &num_edges), cudaSuccess);
    std::vector<cudaGraphNode_t> from(num_edges);
    std::vector<cudaGraphNode_t> to(num_edges);
    std::vector<cudaGraphEdgeData> edge_data(num_edges);
    if (num_edges > 0U) {
        EXPECT_EQ(cudaGraphGetEdges(graph, from.data(), to.data(), edge_data.data(), &num_edges),
                  cudaSuccess);
    }

    std::unordered_map<cudaGraphNode_t, size_t> index_of;
    index_of.reserve(num_nodes);
    for (size_t i = 0U; i < num_nodes; ++i) {
        index_of.emplace(nodes[i], i);
    }

    std::vector<std::vector<size_t>> adj(num_nodes);
    std::vector<size_t> indeg(num_nodes, 0U);
    std::vector<bool> has_programmatic_in_edge(num_nodes, false);
    for (size_t e = 0U; e < num_edges; ++e) {
        const size_t u = index_of.at(from[e]);
        const size_t v = index_of.at(to[e]);
        adj[u].push_back(v);
        ++indeg[v];
        if (edge_data[e].from_port == cudaGraphKernelNodePortProgrammatic &&
            edge_data[e].type == cudaGraphDependencyTypeProgrammatic) {
            has_programmatic_in_edge[v] = true;
        }
    }

    std::queue<size_t> q;
    for (size_t i = 0U; i < num_nodes; ++i) {
        if (indeg[i] == 0U) {
            q.push(i);
        }
    }

    std::vector<bool> pdl_flags;
    while (!q.empty()) {
        const size_t u = q.front();
        q.pop();

        cudaGraphNodeType node_type = cudaGraphNodeTypeEmpty;
        EXPECT_EQ(cudaGraphNodeGetType(nodes[u], &node_type), cudaSuccess);
        if (node_type == cudaGraphNodeTypeKernel) {
            pdl_flags.push_back(has_programmatic_in_edge[u]);
        }

        for (const size_t v : adj[u]) {
            if (--indeg[v] == 0U) {
                q.push(v);
            }
        }
    }
    return pdl_flags;
}

// =========================================================================
// 0. Unprepared >48 KiB SMEM Window GEMMs Rejected During CUDA Graph Capture
// =========================================================================
// Must run BEFORE any test calls nvfp4_w4a16_window_prepare or
// fp8_w8a16_window_prepare (dynamic SMEM attribute cache is process-wide).
TEST(Nvfp4KernelsGpuTest, UnpreparedCudaGraphCaptureRejectedSentinelUntouched) {
    ScopedCudaStream stream;
    ASSERT_EQ(stream.create_non_blocking(), cudaSuccess);
    const cudaStream_t st = stream.get();

    const DevBuf<__nv_bfloat16> d_x(33U * 256U);
    const DevBuf<uint8_t> d_w_nv4(nvfp4_codes_buffer_bytes(128LL, 256LL));
    const DevBuf<uint8_t> d_sw_nv4(nvfp4_scale_buffer_bytes(128LL, 256LL));
    const DevBuf<uint8_t> d_w_fp8(128U * 128U);
    const DevBuf<__nv_bfloat16> d_out_nv4_32(32U * 128U);
    const DevBuf<__nv_bfloat16> d_out_nv4_33(33U * 128U);
    const DevBuf<__nv_bfloat16> d_out_fp8_33(33U * 128U);

    d_out_nv4_32.fill_sentinel(kSentinelByte);
    d_out_nv4_33.fill_sentinel(kSentinelByte);
    d_out_fp8_33.fill_sentinel(kSentinelByte);

    ScopedCudaGraph graph;
    ASSERT_EQ(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), cudaSuccess);
    // nvfp4_w4a16 <2,4,1> at m=32 (51,200 B > 48 KiB) and <2,4,2> at m=33 (52,224 B > 48 KiB).
    EXPECT_EQ(nvfp4_w4a16_window_gemm_bf16(d_x.ptr, d_w_nv4.ptr, d_sw_nv4.ptr, 1.0F,
                                           d_out_nv4_32.ptr, 32LL, 128LL, 256LL, 4, nullptr, 0U,
                                           st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(nvfp4_w4a16_window_gemm_bf16(d_x.ptr, d_w_nv4.ptr, d_sw_nv4.ptr, 1.0F,
                                           d_out_nv4_33.ptr, 33LL, 128LL, 256LL, 4, nullptr, 0U,
                                           st),
              WARP_ERR_INVALID_ARG);
    // fp8_w8a16 <3,4,2> at m=33 (49,920 B > 48 KiB).
    EXPECT_EQ(fp8_w8a16_window_gemm_bf16(d_x.ptr, d_w_fp8.ptr, 1.0F, d_out_fp8_33.ptr, 33LL, 128LL,
                                         128LL, 4, nullptr, 0U, st),
              WARP_ERR_INVALID_ARG);
    ASSERT_EQ(cudaStreamEndCapture(st, &graph.handle), cudaSuccess);
    ASSERT_NE(graph.handle, nullptr);

    size_t num_nodes = 1U;
    ASSERT_EQ(cudaGraphGetNodes(graph.handle, nullptr, &num_nodes), cudaSuccess);
    EXPECT_EQ(num_nodes, 0U);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(st), cudaSuccess);
    expect_all_sentinel(d_out_nv4_32);
    expect_all_sentinel(d_out_nv4_33);
    expect_all_sentinel(d_out_fp8_33);
}

// =========================================================================
// 1. nvfp4_gate_up_swiglu_bf16: Edge Shapes & Independent FP64 Oracle
// =========================================================================
TEST(Nvfp4KernelsGpuTest, GateUpSwigluBf16OracleAndEdgeShapes) {
    ASSERT_EQ(nvfp4_gate_up_swiglu_prepare(), WARP_OK);
    ScopedCudaStream stream;
    ASSERT_EQ(stream.create_non_blocking(), cudaSuccess);

    struct Shape {
        int64_t m;
        int64_t ffn;
        int64_t k;
        bool sample_rows;
    };
    constexpr std::array<Shape, 13U> kShapes = {{
        // Min divisors across all M regimes (16x128, 32x128, 64x128, 128x64) + K=64 < kTileK=128
        {1LL, 128LL, 64LL, false},
        {7LL, 128LL, 64LL, false},
        {16LL, 128LL, 64LL, false},
        {32LL, 128LL, 64LL, false},
        {64LL, 128LL, 64LL, false},
        {129LL, 128LL, 64LL, false},
        {256LL, 128LL, 64LL, false},
        {512LL, 128LL, 64LL, false},
        // Realistic intermediate & large shapes
        {7LL, 512LL, 256LL, false},
        {64LL, 512LL, 256LL, false},
        {129LL, 512LL, 256LL, false},
        {16LL, 1024LL, 2560LL, false},
        {129LL, 1024LL, 2560LL, true},
    }};

    uint32_t rng = 0x10203040U;
    for (const Shape& s : kShapes) {
        SCOPED_TRACE(::testing::Message() << "m=" << s.m << " ffn=" << s.ffn << " k=" << s.k);
        const float alpha_val = (s.k >= 2560LL) ? 0.015F : 0.0625F;
        const Nvfp4MatrixHost a = make_synthetic_nvfp4(s.m, s.k, rng);
        const Nvfp4MatrixHost w_gu = make_synthetic_nvfp4(2LL * s.ffn, s.k, rng);

        const DevBuf<uint8_t> d_a(a.codes);
        const DevBuf<uint8_t> d_sa(a.scales);
        const DevBuf<uint8_t> d_w(w_gu.codes);
        const DevBuf<uint8_t> d_sw(w_gu.scales);
        const DevBuf<float> d_alpha(std::vector<float>{alpha_val});
        const DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(s.m * s.ffn));
        d_out.fill_sentinel(kSentinelByte, stream.get());

        ASSERT_EQ(nvfp4_gate_up_swiglu_bf16(d_a.ptr, d_sa.ptr, d_w.ptr, d_sw.ptr, d_alpha.ptr,
                                            d_out.ptr, s.m, s.ffn, s.k, stream.get()),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

        const auto got_bf16 = d_out.download();
        for (const __nv_bfloat16 v : got_bf16) {
            ASSERT_TRUE(std::isfinite(bf16_to_f32(v)));
        }

        std::vector<int64_t> check_rows;
        if (!s.sample_rows) {
            check_rows.reserve(static_cast<size_t>(s.m));
            for (int64_t r = 0LL; r < s.m; ++r) {
                check_rows.push_back(r);
            }
        } else {
            check_rows = {0LL, 1LL, 15LL, 16LL, 63LL, 64LL, 127LL, s.m - 1LL};
        }

        std::vector<double> all_ref;
        std::vector<double> all_got;
        all_ref.reserve(check_rows.size() * static_cast<size_t>(s.ffn));
        all_got.reserve(check_rows.size() * static_cast<size_t>(s.ffn));
        std::vector<double> row_ref;
        std::vector<double> row_tol;
        for (const int64_t r : check_rows) {
            compute_gate_up_swiglu_f64_row(a, w_gu, static_cast<double>(alpha_val), r, s.ffn, s.k,
                                           row_ref, row_tol);
            const size_t base = static_cast<size_t>(r * s.ffn);
            for (int64_t c = 0LL; c < s.ffn; ++c) {
                const double got = static_cast<double>(bf16_to_f32(got_bf16[base + c]));
                EXPECT_LE(std::fabs(got - row_ref[c]), row_tol[c])
                    << "r=" << r << " c=" << c << " got=" << got << " ref=" << row_ref[c];
                all_ref.push_back(row_ref[c]);
                all_got.push_back(got);
            }
        }
        const auto cos_res = warp::cosine_similarity(all_ref, all_got);
        ASSERT_TRUE(cos_res.ok());
        EXPECT_GT(*cos_res.value, 0.99999);
    }
}

// =========================================================================
// 2. nvfp4_gate_up_swiglu_nvfp4: Oracle, Scale Bounds, Zero/Overflow, Tails
// =========================================================================
TEST(Nvfp4KernelsGpuTest, GateUpSwigluNvfp4OracleScalesAndTailZero) {
    ASSERT_EQ(nvfp4_gate_up_swiglu_prepare(), WARP_OK);
    ScopedCudaStream stream;
    ASSERT_EQ(stream.create_non_blocking(), cudaSuccess);

    struct Shape {
        int64_t m;
        int64_t ffn;
        int64_t k;
    };
    constexpr std::array<Shape, 9U> kShapes = {{
        {1LL, 128LL, 64LL},
        {7LL, 128LL, 64LL},
        {16LL, 128LL, 64LL},
        {64LL, 128LL, 64LL},
        {129LL, 128LL, 64LL},
        {256LL, 128LL, 64LL},
        {512LL, 128LL, 64LL},
        {129LL, 512LL, 256LL},
        {16LL, 1024LL, 2560LL},
    }};

    uint32_t rng = 0x50607080U;
    for (const Shape& s : kShapes) {
        SCOPED_TRACE(::testing::Message() << "m=" << s.m << " ffn=" << s.ffn << " k=" << s.k);
        const float alpha_val = (s.k >= 2560LL) ? 0.015F : 0.05F;
        const float fixed_gs = 0.03125F;
        const float down_w_gs = 0.25F;
        const Nvfp4MatrixHost a = make_synthetic_nvfp4(s.m, s.k, rng);
        const Nvfp4MatrixHost w_gu = make_synthetic_nvfp4(2LL * s.ffn, s.k, rng);

        const DevBuf<uint8_t> d_a(a.codes);
        const DevBuf<uint8_t> d_sa(a.scales);
        const DevBuf<uint8_t> d_w(w_gu.codes);
        const DevBuf<uint8_t> d_sw(w_gu.scales);
        const DevBuf<float> d_alpha(std::vector<float>{alpha_val});
        const DevBuf<uint8_t> d_out_codes(nvfp4_codes_buffer_bytes(s.m, s.ffn));
        const DevBuf<uint8_t> d_out_scales(nvfp4_scale_buffer_bytes(s.m, s.ffn));
        const DevBuf<float> d_out_gs(1U);
        const DevBuf<float> d_out_alpha(1U);

        d_out_codes.fill_sentinel(kSentinelByte, stream.get());
        d_out_scales.fill_sentinel(kScaleSentinelByte, stream.get());
        d_out_gs.fill_u32_sentinel();
        d_out_alpha.fill_u32_sentinel();

        ASSERT_EQ(nvfp4_gate_up_swiglu_nvfp4(d_a.ptr, d_sa.ptr, d_w.ptr, d_sw.ptr, d_alpha.ptr,
                                             d_out_codes.ptr, d_out_scales.ptr, d_out_gs.ptr,
                                             d_out_alpha.ptr, down_w_gs, fixed_gs, s.m, s.ffn, s.k,
                                             stream.get()),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

        const auto got_codes = d_out_codes.download();
        const auto got_scales = d_out_scales.download();
        const float got_gs = d_out_gs.download()[0];
        const float got_a = d_out_alpha.download()[0];
        const float exp_a = down_w_gs * fixed_gs;
        EXPECT_EQ(std::memcmp(&got_gs, &fixed_gs, sizeof(float)), 0);
        EXPECT_EQ(std::memcmp(&got_a, &exp_a, sizeof(float)), 0);
        ASSERT_NO_FATAL_FAILURE(verify_nvfp4_scale_invariants(got_scales, s.m, s.ffn, "epilogue"));

        // Compare against independent FP64 SwiGLU -> NVFP4 oracle (full rows for small/medium).
        const bool full_check = (s.m * s.ffn * s.k <= 20'000'000LL);
        const int64_t n_rows_chk = full_check ? s.m : 16LL;
        std::vector<double> swiglu_ref(static_cast<size_t>(n_rows_chk * s.ffn));
        std::vector<double> row_ref;
        std::vector<double> row_tol;
        for (int64_t r = 0LL; r < n_rows_chk; ++r) {
            compute_gate_up_swiglu_f64_row(a, w_gu, static_cast<double>(alpha_val), r, s.ffn, s.k,
                                           row_ref, row_tol);
            std::copy(row_ref.begin(), row_ref.end(),
                      swiglu_ref.begin() + static_cast<ptrdiff_t>(r * s.ffn));
        }
        const Nvfp4QuantF64Oracle q_ref =
            quantize_f64_to_nvfp4_oracle(swiglu_ref, n_rows_chk, s.ffn, down_w_gs, fixed_gs);

        const uint64_t ffn_groups = static_cast<uint64_t>(s.ffn / kNvfp4GroupSize);
        for (int64_t r = 0LL; r < n_rows_chk; ++r) {
            for (uint64_t kg = 0ULL; kg < ffn_groups; ++kg) {
                const uint8_t s_got = got_scales[warp::warp_nvfp4_scale_index(
                    static_cast<uint64_t>(r), kg, static_cast<uint64_t>(s.ffn))];
                const uint8_t s_ref = q_ref.scales[warp::warp_nvfp4_scale_index(
                    static_cast<uint64_t>(r), kg, static_cast<uint64_t>(s.ffn))];
                EXPECT_LE(std::abs(static_cast<int>(s_got) - static_cast<int>(s_ref)), 1)
                    << "scale diff r=" << r << " kg=" << kg;
            }
        }

        // Cross-check dequantized output via warp::dequantize_nvfp4_planes_rows.
        auto deq_res = warp::dequantize_nvfp4_planes_rows(
            got_codes, got_scales, fixed_gs, static_cast<uint64_t>(s.m),
            static_cast<uint64_t>(s.ffn), 0ULL, static_cast<uint64_t>(n_rows_chk));
        ASSERT_TRUE(deq_res.ok()) << deq_res.error;
        std::vector<double> got_deq_f64(deq_res.value->size());
        for (size_t i = 0U; i < got_deq_f64.size(); ++i) {
            got_deq_f64[i] = static_cast<double>((*deq_res.value)[i]);
        }
        const auto cos_res = warp::cosine_similarity(q_ref.deq_f64, got_deq_f64);
        const auto rel_res = warp::rel_l2_err(q_ref.deq_f64, got_deq_f64);
        ASSERT_TRUE(cos_res.ok());
        ASSERT_TRUE(rel_res.ok());
        EXPECT_GT(*cos_res.value, 0.9999);
        EXPECT_LT(*rel_res.value, 5.0e-3);
    }

    // Explicit zero-block (scale==0x00, codes==0x00), overflowing block (scale==0x7E, never 0x00),
    // and optional null scalar pointers (sentinels untouched).
    {
        constexpr int64_t kM = 5LL;
        constexpr int64_t kFfn = 128LL;
        constexpr int64_t kK = 64LL;
        Nvfp4MatrixHost a = make_synthetic_nvfp4(kM, kK, rng, false);
        Nvfp4MatrixHost w_gu = make_synthetic_nvfp4(2LL * kFfn, kK, rng, false);

        // Make columns 0..15 have zero gate/up weights -> exact zero block (kg=0).
        for (int64_t c = 0LL; c < 16LL; ++c) {
            for (uint64_t kg = 0ULL; kg < static_cast<uint64_t>(kK / 16LL); ++kg) {
                w_gu.scales[warp::warp_nvfp4_scale_index(static_cast<uint64_t>(c), kg, kK)] = 0x00U;
                w_gu.scales[warp::warp_nvfp4_scale_index(static_cast<uint64_t>(kFfn + c), kg, kK)] =
                    0x00U;
            }
        }
        // Make row 0, columns 16..31 have maximum positive gate & up products -> overflow -> 0x7E.
        std::fill(a.codes.begin(), a.codes.begin() + (kK / 2LL), static_cast<uint8_t>(0x77U));
        for (uint64_t kg = 0ULL; kg < static_cast<uint64_t>(kK / 16LL); ++kg) {
            a.scales[warp::warp_nvfp4_scale_index(0ULL, kg, kK)] = 0x38U; // 1.0
        }
        for (int64_t c = 16LL; c < 32LL; ++c) {
            std::fill_n(w_gu.codes.begin() + static_cast<ptrdiff_t>(c * (kK / 2LL)), kK / 2LL,
                        static_cast<uint8_t>(0x77U));
            std::fill_n(w_gu.codes.begin() + static_cast<ptrdiff_t>((kFfn + c) * (kK / 2LL)),
                        kK / 2LL, static_cast<uint8_t>(0x77U));
            for (uint64_t kg = 0ULL; kg < static_cast<uint64_t>(kK / 16LL); ++kg) {
                w_gu.scales[warp::warp_nvfp4_scale_index(static_cast<uint64_t>(c), kg, kK)] = 0x38U;
                w_gu.scales[warp::warp_nvfp4_scale_index(static_cast<uint64_t>(kFfn + c), kg, kK)] =
                    0x38U;
            }
        }

        const DevBuf<uint8_t> d_a(a.codes);
        const DevBuf<uint8_t> d_sa(a.scales);
        const DevBuf<uint8_t> d_w(w_gu.codes);
        const DevBuf<uint8_t> d_sw(w_gu.scales);
        const DevBuf<float> d_alpha(std::vector<float>{1.0F});
        const DevBuf<uint8_t> d_oc(nvfp4_codes_buffer_bytes(kM, kFfn));
        const DevBuf<uint8_t> d_os(nvfp4_scale_buffer_bytes(kM, kFfn));
        const DevBuf<float> d_gs(1U);
        const DevBuf<float> d_al(1U);
        d_oc.fill_sentinel(kSentinelByte, stream.get());
        d_os.fill_sentinel(kScaleSentinelByte, stream.get());
        d_gs.fill_sentinel(kSentinelByte, stream.get());
        d_al.fill_sentinel(kSentinelByte, stream.get());

        // Very small fixed_global_scale forces group 1 to overflow 448.0 * 6.0 -> clamp to 0x7E.
        ASSERT_EQ(nvfp4_gate_up_swiglu_nvfp4(d_a.ptr, d_sa.ptr, d_w.ptr, d_sw.ptr, d_alpha.ptr,
                                             d_oc.ptr, d_os.ptr, nullptr, nullptr, 0.0F, 0.001F, kM,
                                             kFfn, kK, stream.get()),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

        const auto oc = d_oc.download();
        const auto os = d_os.download();
        ASSERT_NO_FATAL_FAILURE(verify_nvfp4_scale_invariants(os, kM, kFfn, "zero_overflow"));
        expect_all_sentinel(d_gs);
        expect_all_sentinel(d_al);

        for (int64_t r = 0LL; r < kM; ++r) {
            EXPECT_EQ(os[warp::warp_nvfp4_scale_index(static_cast<uint64_t>(r), 0ULL, kFfn)],
                      kNvfp4ScalePad);
            for (size_t b = 0U; b < 8U; ++b) {
                EXPECT_EQ(oc[static_cast<size_t>(r * (kFfn / 2LL)) + b], 0x00U);
            }
        }
        // Row 0, kg=1 overflow block MUST saturate to 0x7E (NEVER 0x00 or 0x7F) and codes = 0x77.
        EXPECT_EQ(os[warp::warp_nvfp4_scale_index(0ULL, 1ULL, kFfn)], kNvfp4ScaleMax);
        for (size_t b = 0U; b < 8U; ++b) {
            EXPECT_EQ(oc[8U + b], 0x77U);
        }
    }
}

// =========================================================================
// 3. nvfp4_gate_up_swiglu_{bf16,nvfp4}: Bit-Exact Chunk & Row Invariance
// =========================================================================
TEST(Nvfp4KernelsGpuTest, GateUpSwigluBitExactChunkAndRowInvariance) {
    ASSERT_EQ(nvfp4_gate_up_swiglu_prepare(), WARP_OK);
    ScopedCudaStream stream;
    ASSERT_EQ(stream.create_non_blocking(), cudaSuccess);

    uint32_t rng = 0xABCDEF12U;

    // A. Chunk invariance: M=512 vs 256+256 for BOTH bf16 and nvfp4 variants.
    for (const auto& [ffn, k] :
         std::array<std::pair<int64_t, int64_t>, 2U>{{{512LL, 256LL}, {1024LL, 2560LL}}}) {
        SCOPED_TRACE(::testing::Message() << "chunk ffn=" << ffn << " k=" << k);
        constexpr int64_t kFullM = 512LL;
        constexpr int64_t kHalfM = 256LL;
        const float alpha_val = (k >= 2560LL) ? 0.015F : 0.05F;
        constexpr float kFixedGs = 0.03125F;

        const Nvfp4MatrixHost a = make_synthetic_nvfp4(kFullM, k, rng);
        const Nvfp4MatrixHost w = make_synthetic_nvfp4(2LL * ffn, k, rng);

        const DevBuf<uint8_t> d_a(a.codes);
        const DevBuf<uint8_t> d_sa(a.scales);
        const DevBuf<uint8_t> d_w(w.codes);
        const DevBuf<uint8_t> d_sw(w.scales);
        const DevBuf<float> d_alpha(std::vector<float>{alpha_val});

        const size_t half_a_bytes = nvfp4_codes_buffer_bytes(kHalfM, k);
        const size_t half_sa_bytes = nvfp4_scale_buffer_bytes(kHalfM, k);
        const size_t half_oc_bytes = nvfp4_codes_buffer_bytes(kHalfM, ffn);
        const size_t half_os_bytes = nvfp4_scale_buffer_bytes(kHalfM, ffn);

        // BF16 variant
        const DevBuf<__nv_bfloat16> d_bf_full(static_cast<size_t>(kFullM * ffn));
        const DevBuf<__nv_bfloat16> d_bf_split(static_cast<size_t>(kFullM * ffn));
        d_bf_full.fill_sentinel(kSentinelByte, stream.get());
        d_bf_split.fill_sentinel(0x5A, stream.get());

        ASSERT_EQ(nvfp4_gate_up_swiglu_bf16(d_a.ptr, d_sa.ptr, d_w.ptr, d_sw.ptr, d_alpha.ptr,
                                            d_bf_full.ptr, kFullM, ffn, k, stream.get()),
                  WARP_OK);
        ASSERT_EQ(nvfp4_gate_up_swiglu_bf16(d_a.ptr, d_sa.ptr, d_w.ptr, d_sw.ptr, d_alpha.ptr,
                                            d_bf_split.ptr, kHalfM, ffn, k, stream.get()),
                  WARP_OK);
        ASSERT_EQ(nvfp4_gate_up_swiglu_bf16(d_a.ptr + half_a_bytes, d_sa.ptr + half_sa_bytes,
                                            d_w.ptr, d_sw.ptr, d_alpha.ptr,
                                            d_bf_split.ptr + static_cast<size_t>(kHalfM * ffn),
                                            kHalfM, ffn, k, stream.get()),
                  WARP_OK);

        // NVFP4 variant
        const DevBuf<uint8_t> d_oc_full(nvfp4_codes_buffer_bytes(kFullM, ffn));
        const DevBuf<uint8_t> d_os_full(nvfp4_scale_buffer_bytes(kFullM, ffn));
        const DevBuf<uint8_t> d_oc_split(nvfp4_codes_buffer_bytes(kFullM, ffn));
        const DevBuf<uint8_t> d_os_split(nvfp4_scale_buffer_bytes(kFullM, ffn));
        d_oc_full.fill_sentinel(kSentinelByte, stream.get());
        d_os_full.fill_sentinel(kScaleSentinelByte, stream.get());
        d_oc_split.fill_sentinel(0x5A, stream.get());
        d_os_split.fill_sentinel(kScaleSentinelByte, stream.get());

        ASSERT_EQ(nvfp4_gate_up_swiglu_nvfp4(d_a.ptr, d_sa.ptr, d_w.ptr, d_sw.ptr, d_alpha.ptr,
                                             d_oc_full.ptr, d_os_full.ptr, nullptr, nullptr, 0.0F,
                                             kFixedGs, kFullM, ffn, k, stream.get()),
                  WARP_OK);
        ASSERT_EQ(nvfp4_gate_up_swiglu_nvfp4(d_a.ptr, d_sa.ptr, d_w.ptr, d_sw.ptr, d_alpha.ptr,
                                             d_oc_split.ptr, d_os_split.ptr, nullptr, nullptr, 0.0F,
                                             kFixedGs, kHalfM, ffn, k, stream.get()),
                  WARP_OK);
        ASSERT_EQ(nvfp4_gate_up_swiglu_nvfp4(
                      d_a.ptr + half_a_bytes, d_sa.ptr + half_sa_bytes, d_w.ptr, d_sw.ptr,
                      d_alpha.ptr, d_oc_split.ptr + half_oc_bytes, d_os_split.ptr + half_os_bytes,
                      nullptr, nullptr, 0.0F, kFixedGs, kHalfM, ffn, k, stream.get()),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

        const auto bf_full = d_bf_full.download();
        const auto bf_split = d_bf_split.download();
        EXPECT_EQ(std::memcmp(bf_full.data(), bf_split.data(), d_bf_full.bytes()), 0);
        EXPECT_EQ(d_oc_full.download(), d_oc_split.download());
        EXPECT_EQ(d_os_full.download(), d_os_split.download());
    }

    // B. Row invariance across CTA schedules: M=1 vs row r of M=8 (16x128) and M=129 (128x64).
    for (const auto& [ffn, k] :
         std::array<std::pair<int64_t, int64_t>, 2U>{{{128LL, 64LL}, {256LL, 256LL}}}) {
        SCOPED_TRACE(::testing::Message() << "row_inv ffn=" << ffn << " k=" << k);
        constexpr int64_t kM129 = 129LL;
        constexpr int64_t kM8 = 8LL;
        constexpr float kAlpha = 0.05F;
        constexpr float kFixedGs = 0.03125F;
        const uint64_t k_groups = static_cast<uint64_t>(k / kNvfp4GroupSize);
        const uint64_t ffn_groups = static_cast<uint64_t>(ffn / kNvfp4GroupSize);

        const Nvfp4MatrixHost a129 = make_synthetic_nvfp4(kM129, k, rng);
        const Nvfp4MatrixHost w = make_synthetic_nvfp4(2LL * ffn, k, rng);

        // Extract M=8 prefix with cleanly swizzled scales.
        std::vector<uint8_t> a8_codes(a129.codes.begin(),
                                      a129.codes.begin() +
                                          static_cast<ptrdiff_t>(nvfp4_codes_buffer_bytes(kM8, k)));
        std::vector<uint8_t> a8_scales(nvfp4_scale_buffer_bytes(kM8, k), kNvfp4ScalePad);
        for (uint64_t r = 0ULL; r < static_cast<uint64_t>(kM8); ++r) {
            for (uint64_t kg = 0ULL; kg < k_groups; ++kg) {
                a8_scales[warp::warp_nvfp4_scale_index(r, kg, static_cast<uint64_t>(k))] =
                    a129.scales[warp::warp_nvfp4_scale_index(r, kg, static_cast<uint64_t>(k))];
            }
        }

        const DevBuf<uint8_t> d_w(w.codes);
        const DevBuf<uint8_t> d_sw(w.scales);
        const DevBuf<float> d_alpha(std::vector<float>{kAlpha});

        const DevBuf<uint8_t> d_a129(a129.codes);
        const DevBuf<uint8_t> d_sa129(a129.scales);
        const DevBuf<__nv_bfloat16> d_bf129(static_cast<size_t>(kM129 * ffn));
        const DevBuf<uint8_t> d_oc129(nvfp4_codes_buffer_bytes(kM129, ffn));
        const DevBuf<uint8_t> d_os129(nvfp4_scale_buffer_bytes(kM129, ffn));
        d_bf129.fill_sentinel(kSentinelByte, stream.get());
        d_oc129.fill_sentinel(kSentinelByte, stream.get());
        d_os129.fill_sentinel(kScaleSentinelByte, stream.get());

        const DevBuf<uint8_t> d_a8(a8_codes);
        const DevBuf<uint8_t> d_sa8(a8_scales);
        const DevBuf<__nv_bfloat16> d_bf8(static_cast<size_t>(kM8 * ffn));
        const DevBuf<uint8_t> d_oc8(nvfp4_codes_buffer_bytes(kM8, ffn));
        const DevBuf<uint8_t> d_os8(nvfp4_scale_buffer_bytes(kM8, ffn));
        d_bf8.fill_sentinel(0x5A, stream.get());
        d_oc8.fill_sentinel(0x5A, stream.get());
        d_os8.fill_sentinel(kScaleSentinelByte, stream.get());

        ASSERT_EQ(nvfp4_gate_up_swiglu_bf16(d_a129.ptr, d_sa129.ptr, d_w.ptr, d_sw.ptr, d_alpha.ptr,
                                            d_bf129.ptr, kM129, ffn, k, stream.get()),
                  WARP_OK);
        ASSERT_EQ(nvfp4_gate_up_swiglu_nvfp4(d_a129.ptr, d_sa129.ptr, d_w.ptr, d_sw.ptr,
                                             d_alpha.ptr, d_oc129.ptr, d_os129.ptr, nullptr,
                                             nullptr, 0.0F, kFixedGs, kM129, ffn, k, stream.get()),
                  WARP_OK);
        ASSERT_EQ(nvfp4_gate_up_swiglu_bf16(d_a8.ptr, d_sa8.ptr, d_w.ptr, d_sw.ptr, d_alpha.ptr,
                                            d_bf8.ptr, kM8, ffn, k, stream.get()),
                  WARP_OK);
        ASSERT_EQ(nvfp4_gate_up_swiglu_nvfp4(d_a8.ptr, d_sa8.ptr, d_w.ptr, d_sw.ptr, d_alpha.ptr,
                                             d_oc8.ptr, d_os8.ptr, nullptr, nullptr, 0.0F, kFixedGs,
                                             kM8, ffn, k, stream.get()),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

        const auto bf129 = d_bf129.download();
        const auto oc129 = d_oc129.download();
        const auto os129 = d_os129.download();
        const auto bf8 = d_bf8.download();
        const auto oc8 = d_oc8.download();
        const auto os8 = d_os8.download();

        // Rows 0..7 of M=129 must match M=8 bit-for-bit.
        EXPECT_EQ(std::memcmp(bf8.data(), bf129.data(), d_bf8.bytes()), 0);
        EXPECT_EQ(std::memcmp(oc8.data(), oc129.data(), d_oc8.bytes()), 0);
        for (uint64_t r = 0ULL; r < static_cast<uint64_t>(kM8); ++r) {
            for (uint64_t kg = 0ULL; kg < ffn_groups; ++kg) {
                EXPECT_EQ(os8[warp::warp_nvfp4_scale_index(r, kg, static_cast<uint64_t>(ffn))],
                          os129[warp::warp_nvfp4_scale_index(r, kg, static_cast<uint64_t>(ffn))]);
            }
        }

        // Check M=1 against sampled rows across M=8 and M=129 (including boundary row 128!).
        const std::array<int64_t, 7U> sample_rows = {0LL, 1LL, 7LL, 16LL, 63LL, 127LL, 128LL};
        const DevBuf<uint8_t> d_a1(nvfp4_codes_buffer_bytes(1LL, k));
        const DevBuf<uint8_t> d_sa1(nvfp4_scale_buffer_bytes(1LL, k));
        const DevBuf<__nv_bfloat16> d_bf1(static_cast<size_t>(ffn));
        const DevBuf<uint8_t> d_oc1(nvfp4_codes_buffer_bytes(1LL, ffn));
        const DevBuf<uint8_t> d_os1(nvfp4_scale_buffer_bytes(1LL, ffn));

        for (const int64_t r : sample_rows) {
            const size_t a_row_bytes = static_cast<size_t>(k / 2LL);
            std::vector<uint8_t> a1_c(
                a129.codes.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(r) * a_row_bytes),
                a129.codes.begin() +
                    static_cast<ptrdiff_t>(static_cast<size_t>(r + 1LL) * a_row_bytes));
            std::vector<uint8_t> a1_s(nvfp4_scale_buffer_bytes(1LL, k), kNvfp4ScalePad);
            for (uint64_t kg = 0ULL; kg < k_groups; ++kg) {
                a1_s[warp::warp_nvfp4_scale_index(0ULL, kg, static_cast<uint64_t>(k))] =
                    a129.scales[warp::warp_nvfp4_scale_index(static_cast<uint64_t>(r), kg,
                                                             static_cast<uint64_t>(k))];
            }
            d_a1.upload(a1_c);
            d_sa1.upload(a1_s);
            d_bf1.fill_sentinel(kSentinelByte, stream.get());
            d_oc1.fill_sentinel(kSentinelByte, stream.get());
            d_os1.fill_sentinel(kScaleSentinelByte, stream.get());

            ASSERT_EQ(nvfp4_gate_up_swiglu_bf16(d_a1.ptr, d_sa1.ptr, d_w.ptr, d_sw.ptr, d_alpha.ptr,
                                                d_bf1.ptr, 1LL, ffn, k, stream.get()),
                      WARP_OK);
            ASSERT_EQ(nvfp4_gate_up_swiglu_nvfp4(
                          d_a1.ptr, d_sa1.ptr, d_w.ptr, d_sw.ptr, d_alpha.ptr, d_oc1.ptr, d_os1.ptr,
                          nullptr, nullptr, 0.0F, kFixedGs, 1LL, ffn, k, stream.get()),
                      WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

            const auto bf1 = d_bf1.download();
            const auto oc1 = d_oc1.download();
            const auto os1 = d_os1.download();
            EXPECT_EQ(std::memcmp(bf1.data(), bf129.data() + static_cast<size_t>(r * ffn),
                                  static_cast<size_t>(ffn) * sizeof(__nv_bfloat16)),
                      0)
                << "M=1 vs M=129 bf16 mismatch at r=" << r;
            EXPECT_EQ(std::memcmp(oc1.data(), oc129.data() + static_cast<size_t>(r * (ffn / 2LL)),
                                  static_cast<size_t>(ffn / 2LL)),
                      0)
                << "M=1 vs M=129 nvfp4 codes mismatch at r=" << r;
            for (uint64_t kg = 0ULL; kg < ffn_groups; ++kg) {
                EXPECT_EQ(os1[warp::warp_nvfp4_scale_index(0ULL, kg, static_cast<uint64_t>(ffn))],
                          os129[warp::warp_nvfp4_scale_index(static_cast<uint64_t>(r), kg,
                                                             static_cast<uint64_t>(ffn))])
                    << "M=1 vs M=129 nvfp4 scale mismatch at r=" << r << " kg=" << kg;
            }
        }
    }
}

// =========================================================================
// 4. 2D + 3D TMA x 2 MiB VMM Boundary Crossing (Dense + Scratch Arenas)
// =========================================================================
TEST(Nvfp4KernelsGpuTest, GateUpSwigluVmmTwoMiBBoundaryCrossing) {
    ASSERT_EQ(nvfp4_gate_up_swiglu_prepare(), WARP_OK);

    auto ops_out = make_cuda_vmm_driver_ops(0);
    ASSERT_TRUE(ops_out.ok()) << ops_out.error;
    const VmmDriverOps ops = *ops_out.value;

    ScopedCudaStream stream;
    ASSERT_EQ(stream.create_non_blocking(), cudaSuccess);

    PhysicalPageReservoirConfig res_cfg;
    res_cfg.max_pages = 16ULL;
    res_cfg.init_stream = stream.handle();
    auto res_out = PhysicalPageReservoir::create(ops, std::move(res_cfg));
    ASSERT_TRUE(res_out.ok()) << res_out.error;
    auto& reservoir = **res_out.value;

    StreamQuiescer quiescer(ops);
    ScopedStreamRegistration stream_reg(quiescer, stream.handle());
    ASSERT_EQ(stream_reg.register_now(), WARP_OK);

    constexpr int64_t kM = 256LL;
    constexpr int64_t kFfn = 1024LL;
    constexpr int64_t kK = 2560LL;
    constexpr float kAlpha = 0.015F;
    constexpr float kFixedGs = 0.03125F;
    constexpr float kDownGs = 0.25F;

    constexpr uint64_t kRowBytes = static_cast<uint64_t>(kK / 2LL); // 1280 B
    const uint64_t a_codes_bytes = nvfp4_codes_buffer_bytes(kM, kK);
    const uint64_t a_scales_bytes = nvfp4_scale_buffer_bytes(kM, kK);
    const uint64_t w_codes_bytes = nvfp4_codes_buffer_bytes(2LL * kFfn, kK);
    const uint64_t w_scales_bytes = nvfp4_scale_buffer_bytes(2LL * kFfn, kK);
    const uint64_t out_bf16_bytes = static_cast<uint64_t>(kM * kFfn) * sizeof(__nv_bfloat16);
    const uint64_t out_codes_bytes = nvfp4_codes_buffer_bytes(kM, kFfn);
    const uint64_t out_scales_bytes = nvfp4_scale_buffer_bytes(kM, kFfn);

    // Dense arena: 4 x 2 MiB mapped pages + trailing Zero-Page guard.
    constexpr size_t kDensePages = 4U;
    auto dense_out =
        VirtualArena::create(reservoir, quiescer,
                             VirtualArenaConfig{.virtual_bytes = kDensePages * kVmmPageBytes,
                                                .trailing_guard_pages = 1U,
                                                .internal_guard_pages = {}});
    ASSERT_TRUE(dense_out.ok()) << dense_out.error;
    VirtualArena dense_arena = std::move(*dense_out.value);
    ASSERT_EQ(dense_arena.map_range(0U, kDensePages), WARP_OK);

    // Place w_codes so both gate (page 0->1) and up (page 1->2) 2D TMA boxes straddle 2 MiB.
    const uint64_t w_codes_off = kVmmPageBytes - (32ULL * kRowBytes);
    ASSERT_EQ(w_codes_off % 256ULL, 0ULL);
    // Place w_scales so 3D TMA box (2 x 512 B) straddles page 2->3.
    const uint64_t w_scales_off = (3ULL * kVmmPageBytes) - 512ULL;
    ASSERT_EQ(w_scales_off % 256ULL, 0ULL);
    ASSERT_GT(w_scales_off, w_codes_off + w_codes_bytes);
    ASSERT_LE(w_scales_off + w_scales_bytes, dense_arena.usable_bytes());
    ASSERT_GE(count_straddling_2d_boxes(w_codes_off, static_cast<uint32_t>(2LL * kFfn), kRowBytes,
                                        64U, 64U),
              2U);

    // ScratchArena: 6 x 2 MiB always-resident slab + encoder VA.
    auto scratch_out =
        ScratchArena::create(reservoir, quiescer,
                             ScratchArenaConfig{.slab_bytes = 6ULL * kVmmPageBytes,
                                                .encoder_region_bytes = kVmmPageBytes});
    ASSERT_TRUE(scratch_out.ok()) << scratch_out.error;
    ScratchArena scratch_arena = std::move(*scratch_out.value);

    const auto alloc_at_offset = [&](uint64_t target_off, uint64_t size) {
        EXPECT_GT(target_off, scratch_arena.used_bytes());
        auto pad = scratch_arena.alloc(target_off - scratch_arena.used_bytes(), 256ULL);
        EXPECT_TRUE(pad.ok()) << pad.error;
        auto slice = scratch_arena.alloc(size, 256ULL);
        EXPECT_TRUE(slice.ok()) << slice.error;
        EXPECT_EQ(slice.value->offset_bytes, target_off);
        return *slice.value;
    };

    const auto s_a_codes = alloc_at_offset(kVmmPageBytes - (64ULL * kRowBytes), a_codes_bytes);
    const auto s_a_scales = alloc_at_offset((2ULL * kVmmPageBytes) - 512ULL, a_scales_bytes);
    const auto s_out_bf16 =
        alloc_at_offset((3ULL * kVmmPageBytes) - (out_bf16_bytes / 2ULL), out_bf16_bytes);
    const auto s_out_codes =
        alloc_at_offset((4ULL * kVmmPageBytes) - (out_codes_bytes / 2ULL), out_codes_bytes);
    const auto s_out_scales = alloc_at_offset((5ULL * kVmmPageBytes) - 512ULL, out_scales_bytes);
    auto s_scalars_res = scratch_arena.alloc(768ULL, 256ULL);
    ASSERT_TRUE(s_scalars_res.ok()) << s_scalars_res.error;

    ASSERT_GE(count_straddling_2d_boxes(s_a_codes.offset_bytes, static_cast<uint32_t>(kM),
                                        kRowBytes, 64U, 128U),
              1U);

    uint32_t rng = 0x708090A0U;
    const Nvfp4MatrixHost a = make_synthetic_nvfp4(kM, kK, rng);
    const Nvfp4MatrixHost w = make_synthetic_nvfp4(2LL * kFfn, kK, rng);

    auto* const vmm_w_codes = device_ptr_cast<uint8_t>(dense_arena.base_va() + w_codes_off);
    auto* const vmm_w_scales = device_ptr_cast<uint8_t>(dense_arena.base_va() + w_scales_off);
    auto* const vmm_a_codes = device_ptr_cast<uint8_t>(s_a_codes.va);
    auto* const vmm_a_scales = device_ptr_cast<uint8_t>(s_a_scales.va);
    auto* const vmm_out_bf16 = device_ptr_cast<__nv_bfloat16>(s_out_bf16.va);
    auto* const vmm_out_codes = device_ptr_cast<uint8_t>(s_out_codes.va);
    auto* const vmm_out_scales = device_ptr_cast<uint8_t>(s_out_scales.va);
    auto* const vmm_alpha = device_ptr_cast<float>(s_scalars_res.value->va);
    auto* const vmm_out_gs = device_ptr_cast<float>(s_scalars_res.value->va + 256ULL);
    auto* const vmm_out_al = device_ptr_cast<float>(s_scalars_res.value->va + 512ULL);

    ASSERT_EQ(cudaMemcpyAsync(vmm_w_codes, w.codes.data(), w_codes_bytes, cudaMemcpyHostToDevice,
                              stream.get()),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(vmm_w_scales, w.scales.data(), w_scales_bytes, cudaMemcpyHostToDevice,
                              stream.get()),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(vmm_a_codes, a.codes.data(), a_codes_bytes, cudaMemcpyHostToDevice,
                              stream.get()),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(vmm_a_scales, a.scales.data(), a_scales_bytes, cudaMemcpyHostToDevice,
                              stream.get()),
              cudaSuccess);
    ASSERT_EQ(
        cudaMemcpyAsync(vmm_alpha, &kAlpha, sizeof(kAlpha), cudaMemcpyHostToDevice, stream.get()),
        cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(vmm_out_bf16, kSentinelByte, out_bf16_bytes, stream.get()),
              cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(vmm_out_codes, kSentinelByte, out_codes_bytes, stream.get()),
              cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(vmm_out_scales, kScaleSentinelByte, out_scales_bytes, stream.get()),
              cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(vmm_out_gs, kSentinelByte, sizeof(float), stream.get()), cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(vmm_out_al, kSentinelByte, sizeof(float), stream.get()), cudaSuccess);

    {
        const PdlScope pdl;
        ASSERT_EQ(nvfp4_gate_up_swiglu_bf16(vmm_a_codes, vmm_a_scales, vmm_w_codes, vmm_w_scales,
                                            vmm_alpha, vmm_out_bf16, kM, kFfn, kK, stream.get()),
                  WARP_OK);
        ASSERT_EQ(nvfp4_gate_up_swiglu_nvfp4(vmm_a_codes, vmm_a_scales, vmm_w_codes, vmm_w_scales,
                                             vmm_alpha, vmm_out_codes, vmm_out_scales, vmm_out_gs,
                                             vmm_out_al, kDownGs, kFixedGs, kM, kFfn, kK,
                                             stream.get()),
                  WARP_OK);
    }
    ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

    std::vector<__nv_bfloat16> h_vmm_bf16(static_cast<size_t>(kM * kFfn));
    std::vector<uint8_t> h_vmm_codes(out_codes_bytes);
    std::vector<uint8_t> h_vmm_scales(out_scales_bytes);
    float h_vmm_gs = 0.0F;
    float h_vmm_al = 0.0F;
    ASSERT_EQ(cudaMemcpy(h_vmm_bf16.data(), vmm_out_bf16, out_bf16_bytes, cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(h_vmm_codes.data(), vmm_out_codes, out_codes_bytes, cudaMemcpyDeviceToHost),
        cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(h_vmm_scales.data(), vmm_out_scales, out_scales_bytes, cudaMemcpyDeviceToHost),
        cudaSuccess);
    ASSERT_EQ(cudaMemcpy(&h_vmm_gs, vmm_out_gs, sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(&h_vmm_al, vmm_out_al, sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);

    // Contiguous cudaMalloc reference run.
    const DevBuf<uint8_t> ref_a(a.codes);
    const DevBuf<uint8_t> ref_sa(a.scales);
    const DevBuf<uint8_t> ref_w(w.codes);
    const DevBuf<uint8_t> ref_sw(w.scales);
    const DevBuf<float> ref_alpha(std::vector<float>{kAlpha});
    const DevBuf<__nv_bfloat16> ref_bf16(static_cast<size_t>(kM * kFfn));
    const DevBuf<uint8_t> ref_codes(out_codes_bytes);
    const DevBuf<uint8_t> ref_scales(out_scales_bytes);
    const DevBuf<float> ref_gs(1U);
    const DevBuf<float> ref_al(1U);
    ref_bf16.fill_sentinel(0x5A, stream.get());
    ref_codes.fill_sentinel(0x5A, stream.get());
    ref_scales.fill_sentinel(kScaleSentinelByte, stream.get());
    ref_gs.fill_sentinel(0x5A, stream.get());
    ref_al.fill_sentinel(0x5A, stream.get());

    {
        const PdlScope pdl;
        ASSERT_EQ(nvfp4_gate_up_swiglu_bf16(ref_a.ptr, ref_sa.ptr, ref_w.ptr, ref_sw.ptr,
                                            ref_alpha.ptr, ref_bf16.ptr, kM, kFfn, kK,
                                            stream.get()),
                  WARP_OK);
        ASSERT_EQ(nvfp4_gate_up_swiglu_nvfp4(ref_a.ptr, ref_sa.ptr, ref_w.ptr, ref_sw.ptr,
                                             ref_alpha.ptr, ref_codes.ptr, ref_scales.ptr,
                                             ref_gs.ptr, ref_al.ptr, kDownGs, kFixedGs, kM, kFfn,
                                             kK, stream.get()),
                  WARP_OK);
    }
    ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

    const auto h_ref_bf16 = ref_bf16.download();
    EXPECT_EQ(std::memcmp(h_vmm_bf16.data(), h_ref_bf16.data(), out_bf16_bytes), 0);
    EXPECT_EQ(h_vmm_codes, ref_codes.download());
    EXPECT_EQ(h_vmm_scales, ref_scales.download());
    EXPECT_EQ(h_vmm_gs, ref_gs.download()[0]);
    EXPECT_EQ(h_vmm_al, ref_al.download()[0]);
}

// =========================================================================
// 5. nvfp4_w4a16_window_gemm_bf16: Non-SplitK, SplitK, M-Inv, Scale Bounds
// =========================================================================
TEST(Nvfp4KernelsGpuTest, Nvfp4W4A16WindowGemmOracleSplitKInvarianceAndBoundaries) {
    ASSERT_EQ(nvfp4_w4a16_window_prepare(64LL), WARP_OK);
    ScopedCudaStream stream;
    ASSERT_EQ(stream.create_non_blocking(), cudaSuccess);

    const double eps_k = std::ldexp(1.0, -16);
    uint32_t rng = 0x22334455U;

    // A. Non-split-K and split-K FP64 oracle (with 0xA5 uninitialized-safe scratch).
    struct Case {
        int64_t m;
        int64_t n;
        int64_t k;
        int sm_count;
        bool expect_split_k;
        int64_t col_stride;
    };
    constexpr std::array<Case, 12U> kCases = {{
        {1LL, 128LL, 64LL, 4, false, 1LL},
        {7LL, 128LL, 192LL, 4, false, 1LL},
        {16LL, 512LL, 256LL, 4, false, 1LL},
        {17LL, 256LL, 256LL, 4, false, 1LL}, // <2,4,1> schedule (35,840 B SMEM <= 48 KiB)
        {32LL, 256LL, 256LL, 4, false, 1LL}, // <2,4,1> >48 KiB SMEM (51,200 B)
        {33LL, 256LL, 256LL, 4, false, 1LL}, // <2,4,2> dual-m_grp 256-thread (52,224 B SMEM)
        {65LL, 256LL, 256LL, 4, false, 1LL}, // <2,4,2> gridDim.y > 1 (83,968 B SMEM)
        {1LL, 256LL, 2560LL, 36, true, 1LL},
        {8LL, 256LL, 2560LL, 36, true, 1LL},
        {4LL, 256LL, 2112LL, 36, true, 1LL}, // split-K + K % 256 != 0
        {1LL, 2560LL, 9216LL, 36, true, 1LL},
        {4LL, 2560LL, 9216LL, 36, true, 4LL},
    }};

    for (const Case& c : kCases) {
        SCOPED_TRACE(::testing::Message()
                     << "m=" << c.m << " n=" << c.n << " k=" << c.k << " sm=" << c.sm_count);
        const int ks = choose_nvfp4_w4a16_split_k(c.n, c.k, c.sm_count);
        const size_t sk_bytes = nvfp4_w4a16_scratch_bytes(c.m, c.n, c.k, c.sm_count);
        if (c.expect_split_k) {
            ASSERT_GT(ks, 1);
            ASSERT_GT(sk_bytes, 0U);
        } else {
            ASSERT_EQ(ks, 1);
            ASSERT_EQ(sk_bytes, 0U);
        }

        const float w_gs = (c.k >= 2560LL) ? 0.025F : 0.125F;
        const auto h_x = make_rand_bf16(static_cast<size_t>(c.m * c.k), rng, 1.5F);
        const Nvfp4MatrixHost w = make_synthetic_nvfp4(c.n, c.k, rng);

        const DevBuf<__nv_bfloat16> d_x(h_x);
        const DevBuf<uint8_t> d_w(w.codes);
        const DevBuf<uint8_t> d_sw(w.scales);
        const DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(c.m * c.n));
        const DevBuf<std::byte> d_sk(sk_bytes);
        d_out.fill_sentinel(kSentinelByte, stream.get());
        d_sk.fill_sentinel(kSentinelByte, stream.get());

        ASSERT_EQ(nvfp4_w4a16_window_gemm_bf16(d_x.ptr, d_w.ptr, d_sw.ptr, w_gs, d_out.ptr, c.m,
                                               c.n, c.k, c.sm_count, d_sk.ptr, sk_bytes,
                                               stream.get()),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

        const auto got = d_out.download();
        for (const __nv_bfloat16 v : got) {
            ASSERT_TRUE(std::isfinite(bf16_to_f32(v)));
        }

        std::vector<double> all_ref;
        std::vector<double> all_got;
        for (int64_t r = 0LL; r < c.m; ++r) {
            for (int64_t col = 0LL; col < c.n; col += c.col_stride) {
                double acc = 0.0;
                double asum = 0.0;
                const size_t x_base = static_cast<size_t>(r * c.k);
                const size_t w_base = static_cast<size_t>(col * c.k);
                for (int64_t k = 0LL; k < c.k; ++k) {
                    const double prod =
                        static_cast<double>(bf16_to_f32(h_x[x_base + k])) * w.deq_f64[w_base + k];
                    acc += prod;
                    asum += std::fabs(prod);
                }
                const double y_ref = acc * static_cast<double>(w_gs);
                const double y_got =
                    static_cast<double>(bf16_to_f32(got[static_cast<size_t>((r * c.n) + col)]));
                const double tol = ulp_bf16(y_ref) + (eps_k * asum * static_cast<double>(w_gs));
                EXPECT_LE(std::fabs(y_got - y_ref), tol)
                    << "r=" << r << " col=" << col << " got=" << y_got << " ref=" << y_ref;
                all_ref.push_back(y_ref);
                all_got.push_back(y_got);
            }
        }
        const auto cos_res = warp::cosine_similarity(all_ref, all_got);
        ASSERT_TRUE(cos_res.ok());
        EXPECT_GT(*cos_res.value, 0.99999);
    }

    // B. Bit-exact M-invariance: M=1 == row r of M=8 and M=16 (both non-split-K and split-K).
    for (const auto& [n, k, sm] : std::array<std::tuple<int64_t, int64_t, int>, 2U>{
             {{256LL, 256LL, 4}, {256LL, 2560LL, 36}}}) {
        SCOPED_TRACE(::testing::Message() << "m_inv n=" << n << " k=" << k << " sm=" << sm);
        constexpr int64_t kM16 = 16LL;
        constexpr int64_t kM8 = 8LL;
        constexpr float kWGs = 0.05F;
        const auto h_x16 = make_rand_bf16(static_cast<size_t>(kM16 * k), rng, 1.25F);
        const Nvfp4MatrixHost w = make_synthetic_nvfp4(n, k, rng);

        const DevBuf<__nv_bfloat16> d_x16(h_x16);
        const DevBuf<uint8_t> d_w(w.codes);
        const DevBuf<uint8_t> d_sw(w.scales);
        const DevBuf<__nv_bfloat16> d_o16(static_cast<size_t>(kM16 * n));
        const DevBuf<__nv_bfloat16> d_o8(static_cast<size_t>(kM8 * n));
        const DevBuf<__nv_bfloat16> d_o1(static_cast<size_t>(n));
        const size_t sk16 = nvfp4_w4a16_scratch_bytes(kM16, n, k, sm);
        const size_t sk8 = nvfp4_w4a16_scratch_bytes(kM8, n, k, sm);
        const size_t sk1 = nvfp4_w4a16_scratch_bytes(1LL, n, k, sm);
        const DevBuf<std::byte> d_sk(sk16);

        d_o16.fill_sentinel(kSentinelByte, stream.get());
        d_sk.fill_sentinel(kSentinelByte, stream.get());
        ASSERT_EQ(nvfp4_w4a16_window_gemm_bf16(d_x16.ptr, d_w.ptr, d_sw.ptr, kWGs, d_o16.ptr, kM16,
                                               n, k, sm, d_sk.ptr, sk16, stream.get()),
                  WARP_OK);

        d_o8.fill_sentinel(0x5A, stream.get());
        d_sk.fill_sentinel(0x5A, stream.get());
        ASSERT_EQ(nvfp4_w4a16_window_gemm_bf16(d_x16.ptr, d_w.ptr, d_sw.ptr, kWGs, d_o8.ptr, kM8, n,
                                               k, sm, d_sk.ptr, sk8, stream.get()),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

        const auto o16 = d_o16.download();
        const auto o8 = d_o8.download();
        EXPECT_EQ(std::memcmp(o8.data(), o16.data(), d_o8.bytes()), 0);

        for (const int64_t r : std::array<int64_t, 6U>{0LL, 1LL, 3LL, 7LL, 8LL, 15LL}) {
            d_o1.fill_sentinel(0x3C, stream.get());
            d_sk.fill_sentinel(0x3C, stream.get());
            ASSERT_EQ(nvfp4_w4a16_window_gemm_bf16(d_x16.ptr + static_cast<size_t>(r * k), d_w.ptr,
                                                   d_sw.ptr, kWGs, d_o1.ptr, 1LL, n, k, sm,
                                                   d_sk.ptr, sk1, stream.get()),
                      WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
            const auto o1 = d_o1.download();
            EXPECT_EQ(std::memcmp(o1.data(), o16.data() + static_cast<size_t>(r * n), d_o1.bytes()),
                      0)
                << "M=1 vs M=16 mismatch at r=" << r;
        }
    }

    // C. Extreme UE4M3 scale boundaries: 0x00, 0x01, 0x07, 0x38, 0x7E.
    {
        constexpr int64_t kM = 4LL;
        constexpr int64_t kN = 128LL;
        constexpr int64_t kK = 256LL;
        constexpr float kWGs = 0.5F;
        constexpr uint64_t kGroups = static_cast<uint64_t>(kK / kNvfp4GroupSize);

        // Keep activation magnitude modest (~0.01) so even 0x7E (448.0 * 6.0 * 256) stays well
        // inside BF16 range without overflow, while 0x01 (2^-9) remains well above BF16 subnormals.
        const auto h_x = make_rand_bf16(static_cast<size_t>(kM * kK), rng, 0.01F);
        Nvfp4MatrixHost w;
        w.codes.resize(nvfp4_codes_buffer_bytes(kN, kK));
        w.scales.assign(nvfp4_scale_buffer_bytes(kN, kK), kNvfp4ScalePad);
        w.deq_f64.assign(static_cast<size_t>(kN * kK), 0.0);

        constexpr std::array<uint8_t, 5U> kBoundaryScales = {0x00U, 0x01U, 0x07U, 0x38U, 0x7EU};
        for (int64_t row = 0LL; row < kN; ++row) {
            for (uint64_t kg = 0ULL; kg < kGroups; ++kg) {
                uint8_t sc = 0x38U;
                if (row < 16LL) {
                    sc = 0x00U;
                } else if (row < 32LL) {
                    sc = 0x01U;
                } else if (row < 48LL) {
                    sc = 0x07U;
                } else if (row < 64LL) {
                    sc = 0x38U;
                } else if (row < 80LL) {
                    sc = 0x7EU;
                } else {
                    sc = kBoundaryScales[(static_cast<size_t>(row) + static_cast<size_t>(kg)) %
                                         kBoundaryScales.size()];
                }
                w.scales[warp::warp_nvfp4_scale_index(static_cast<uint64_t>(row), kg, kK)] = sc;
                const double sc_val = decode_e4m3_f64(sc);
                const size_t c_base =
                    static_cast<size_t>((row * (kK / 2LL)) + static_cast<int64_t>(kg * 8ULL));
                const size_t d_base =
                    static_cast<size_t>((row * kK) + static_cast<int64_t>(kg * 16ULL));
                for (size_t b = 0U; b < 8U; ++b) {
                    const uint8_t lo = static_cast<uint8_t>(xorshift32(rng) & 0x0FU);
                    const uint8_t hi = static_cast<uint8_t>(xorshift32(rng) & 0x0FU);
                    w.codes[c_base + b] = static_cast<uint8_t>(lo | static_cast<uint8_t>(hi << 4U));
                    w.deq_f64[d_base + (2U * b)] = decode_e2m1_f64(lo) * sc_val;
                    w.deq_f64[d_base + (2U * b) + 1U] = decode_e2m1_f64(hi) * sc_val;
                }
            }
        }

        const DevBuf<__nv_bfloat16> d_x(h_x);
        const DevBuf<uint8_t> d_w(w.codes);
        const DevBuf<uint8_t> d_sw(w.scales);
        const DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(kM * kN));
        d_out.fill_sentinel(kSentinelByte, stream.get());

        ASSERT_EQ(nvfp4_w4a16_window_gemm_bf16(d_x.ptr, d_w.ptr, d_sw.ptr, kWGs, d_out.ptr, kM, kN,
                                               kK, 4, nullptr, 0U, stream.get()),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

        const auto got = d_out.download();
        for (int64_t r = 0LL; r < kM; ++r) {
            for (int64_t col = 0LL; col < kN; ++col) {
                double acc = 0.0;
                double asum = 0.0;
                for (int64_t k = 0LL; k < kK; ++k) {
                    const double prod =
                        static_cast<double>(bf16_to_f32(h_x[static_cast<size_t>((r * kK) + k)])) *
                        w.deq_f64[static_cast<size_t>((col * kK) + k)];
                    acc += prod;
                    asum += std::fabs(prod);
                }
                const double y_ref = acc * static_cast<double>(kWGs);
                const double y_got =
                    static_cast<double>(bf16_to_f32(got[static_cast<size_t>((r * kN) + col)]));
                if (col < 16LL) {
                    EXPECT_EQ(y_got, 0.0) << "zero-scale row must be exact 0.0";
                } else {
                    const double tol = ulp_bf16(y_ref) + (eps_k * asum * static_cast<double>(kWGs));
                    EXPECT_LE(std::fabs(y_got - y_ref), tol)
                        << "boundary col=" << col << " got=" << y_got << " ref=" << y_ref;
                }
            }
        }
    }
}

// =========================================================================
// 6. fp8_w8a16_window_gemm_bf16: Non-SplitK, SplitK, M-Inv, E4M3 Extremes
// =========================================================================
TEST(Nvfp4KernelsGpuTest, Fp8W8A16WindowGemmOracleSplitKInvarianceAndExtremes) {
    ASSERT_EQ(fp8_w8a16_window_prepare(64LL), WARP_OK);
    ScopedCudaStream stream;
    ASSERT_EQ(stream.create_non_blocking(), cudaSuccess);

    const double eps_k = std::ldexp(1.0, -16);
    uint32_t rng = 0x66778899U;

    // A. Non-split-K and split-K FP64 oracle (with 0xA5 uninitialized-safe scratch).
    struct Case {
        int64_t m;
        int64_t n;
        int64_t k;
        int sm_count;
        bool expect_split_k;
        int64_t col_stride;
    };
    constexpr std::array<Case, 10U> kCases = {{
        {1LL, 64LL, 16LL, 4, false, 1LL},
        {7LL, 64LL, 48LL, 4, false, 1LL},
        {16LL, 256LL, 128LL, 4, false, 1LL},
        {33LL, 128LL, 128LL, 4, false, 1LL}, // >48 KiB SMEM schedule (<3,4,2>)
        {65LL, 128LL, 128LL, 4, false, 1LL}, // <3,4,2> gridDim.y > 1 (73,728 B SMEM)
        {1LL, 1024LL, 2560LL, 36, true, 2LL},
        {8LL, 1024LL, 2560LL, 36, true, 4LL},
        {4LL, 256LL, 1072LL, 36, true, 1LL}, // split-K + K % 128 != 0
        {4LL, 2560LL, 4096LL, 36, false, 8LL},
        {4LL, 2560LL, 4096LL, 64, true, 8LL}, // split-K on realistic (2560, 4096)
    }};

    for (const Case& c : kCases) {
        SCOPED_TRACE(::testing::Message()
                     << "m=" << c.m << " n=" << c.n << " k=" << c.k << " sm=" << c.sm_count);
        const int ks = choose_fp8_w8a16_split_k(c.n, c.k, c.sm_count);
        const size_t sk_bytes = fp8_w8a16_scratch_bytes(c.m, c.n, c.k, c.sm_count);
        if (c.expect_split_k) {
            ASSERT_GT(ks, 1);
            ASSERT_GT(sk_bytes, 0U);
        } else {
            ASSERT_EQ(ks, 1);
            ASSERT_EQ(sk_bytes, 0U);
        }

        const float w_gs = (c.k >= 2560LL) ? 0.02F : 0.125F;
        const auto h_x = make_rand_bf16(static_cast<size_t>(c.m * c.k), rng, 1.25F);
        const Fp8MatrixHost w = make_synthetic_fp8(c.n, c.k, rng);

        const DevBuf<__nv_bfloat16> d_x(h_x);
        const DevBuf<uint8_t> d_w(w.codes);
        const DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(c.m * c.n));
        const DevBuf<std::byte> d_sk(sk_bytes);
        d_out.fill_sentinel(kSentinelByte, stream.get());
        d_sk.fill_sentinel(kSentinelByte, stream.get());

        ASSERT_EQ(fp8_w8a16_window_gemm_bf16(d_x.ptr, d_w.ptr, w_gs, d_out.ptr, c.m, c.n, c.k,
                                             c.sm_count, d_sk.ptr, sk_bytes, stream.get()),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

        const auto got = d_out.download();
        for (const __nv_bfloat16 v : got) {
            ASSERT_TRUE(std::isfinite(bf16_to_f32(v)));
        }

        std::vector<double> all_ref;
        std::vector<double> all_got;
        for (int64_t r = 0LL; r < c.m; ++r) {
            for (int64_t col = 0LL; col < c.n; col += c.col_stride) {
                double acc = 0.0;
                double asum = 0.0;
                const size_t x_base = static_cast<size_t>(r * c.k);
                const size_t w_base = static_cast<size_t>(col * c.k);
                for (int64_t k = 0LL; k < c.k; ++k) {
                    const double prod =
                        static_cast<double>(bf16_to_f32(h_x[x_base + k])) * w.deq_f64[w_base + k];
                    acc += prod;
                    asum += std::fabs(prod);
                }
                const double y_ref = acc * static_cast<double>(w_gs);
                const double y_got =
                    static_cast<double>(bf16_to_f32(got[static_cast<size_t>((r * c.n) + col)]));
                const double tol = ulp_bf16(y_ref) + (eps_k * asum * static_cast<double>(w_gs));
                EXPECT_LE(std::fabs(y_got - y_ref), tol)
                    << "r=" << r << " col=" << col << " got=" << y_got << " ref=" << y_ref;
                all_ref.push_back(y_ref);
                all_got.push_back(y_got);
            }
        }
        const auto cos_res = warp::cosine_similarity(all_ref, all_got);
        ASSERT_TRUE(cos_res.ok());
        EXPECT_GT(*cos_res.value, 0.99999);
    }

    // B. Bit-exact M-invariance: M=1 == row r of M=8 and M=32 (both non-split-K and split-K).
    for (const auto& [n, k, sm] : std::array<std::tuple<int64_t, int64_t, int>, 2U>{
             {{256LL, 128LL, 4}, {1024LL, 2560LL, 36}}}) {
        SCOPED_TRACE(::testing::Message() << "fp8_m_inv n=" << n << " k=" << k << " sm=" << sm);
        constexpr int64_t kM32 = 32LL;
        constexpr int64_t kM8 = 8LL;
        constexpr float kWGs = 0.05F;
        const auto h_x32 = make_rand_bf16(static_cast<size_t>(kM32 * k), rng, 1.0F);
        const Fp8MatrixHost w = make_synthetic_fp8(n, k, rng);

        const DevBuf<__nv_bfloat16> d_x32(h_x32);
        const DevBuf<uint8_t> d_w(w.codes);
        const DevBuf<__nv_bfloat16> d_o32(static_cast<size_t>(kM32 * n));
        const DevBuf<__nv_bfloat16> d_o8(static_cast<size_t>(kM8 * n));
        const DevBuf<__nv_bfloat16> d_o1(static_cast<size_t>(n));
        const size_t sk32 = fp8_w8a16_scratch_bytes(kM32, n, k, sm);
        const size_t sk8 = fp8_w8a16_scratch_bytes(kM8, n, k, sm);
        const size_t sk1 = fp8_w8a16_scratch_bytes(1LL, n, k, sm);
        const DevBuf<std::byte> d_sk(sk32);

        d_o32.fill_sentinel(kSentinelByte, stream.get());
        d_sk.fill_sentinel(kSentinelByte, stream.get());
        ASSERT_EQ(fp8_w8a16_window_gemm_bf16(d_x32.ptr, d_w.ptr, kWGs, d_o32.ptr, kM32, n, k, sm,
                                             d_sk.ptr, sk32, stream.get()),
                  WARP_OK);

        d_o8.fill_sentinel(0x5A, stream.get());
        d_sk.fill_sentinel(0x5A, stream.get());
        ASSERT_EQ(fp8_w8a16_window_gemm_bf16(d_x32.ptr, d_w.ptr, kWGs, d_o8.ptr, kM8, n, k, sm,
                                             d_sk.ptr, sk8, stream.get()),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

        const auto o32 = d_o32.download();
        const auto o8 = d_o8.download();
        EXPECT_EQ(std::memcmp(o8.data(), o32.data(), d_o8.bytes()), 0);

        for (const int64_t r : std::array<int64_t, 6U>{0LL, 1LL, 7LL, 8LL, 15LL, 31LL}) {
            d_o1.fill_sentinel(0x3C, stream.get());
            d_sk.fill_sentinel(0x3C, stream.get());
            ASSERT_EQ(fp8_w8a16_window_gemm_bf16(d_x32.ptr + static_cast<size_t>(r * k), d_w.ptr,
                                                 kWGs, d_o1.ptr, 1LL, n, k, sm, d_sk.ptr, sk1,
                                                 stream.get()),
                      WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
            const auto o1 = d_o1.download();
            EXPECT_EQ(std::memcmp(o1.data(), o32.data() + static_cast<size_t>(r * n), d_o1.bytes()),
                      0)
                << "M=1 vs M=32 mismatch at r=" << r;
        }
    }

    // C. Extreme E4M3 codes (negatives, -0.0, subnormals, +/-448.0, all 254 finite codes).
    {
        constexpr int64_t kM = 4LL;
        constexpr int64_t kN = 64LL;
        constexpr int64_t kK = 256LL;
        const auto h_x = make_rand_bf16(static_cast<size_t>(kM * kK), rng, 0.05F);
        Fp8MatrixHost w;
        w.codes.resize(static_cast<size_t>(kN * kK), 0x00U);
        w.deq_f64.resize(static_cast<size_t>(kN * kK), 0.0);

        for (int64_t row = 0LL; row < kN; ++row) {
            for (int64_t k = 0LL; k < kK; ++k) {
                uint8_t code = 0x00U;
                if (row < 8LL) {
                    code = ((k & 1LL) != 0LL) ? 0x80U : 0x00U; // +/-0.0
                } else if (row < 16LL) {
                    code = static_cast<uint8_t>((((k & 1LL) != 0LL) ? 0x80U : 0x00U) |
                                                static_cast<uint8_t>(1U + (k % 7LL))); // subnormals
                } else if (row < 24LL) {
                    code = ((k & 1LL) != 0LL) ? 0xFEU : 0x7EU; // +/-448.0
                } else {
                    // Exhaustively sweep all 254 finite E4M3 codes (skipping 0x7F and 0xFF).
                    const uint32_t idx = static_cast<uint32_t>((row * 17LL + k) % 254LL);
                    code = (idx < 127U) ? static_cast<uint8_t>(idx)
                                        : static_cast<uint8_t>(0x80U + (idx - 127U));
                }
                w.codes[static_cast<size_t>((row * kK) + k)] = code;
                w.deq_f64[static_cast<size_t>((row * kK) + k)] = decode_e4m3_f64(code);
            }
        }

        const DevBuf<__nv_bfloat16> d_x(h_x);
        const DevBuf<uint8_t> d_w(w.codes);
        const DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(kM * kN));

        for (const float w_gs : std::array<float, 2U>{0.0625F, 1.375F}) {
            d_out.fill_sentinel(kSentinelByte, stream.get());
            ASSERT_EQ(fp8_w8a16_window_gemm_bf16(d_x.ptr, d_w.ptr, w_gs, d_out.ptr, kM, kN, kK, 4,
                                                 nullptr, 0U, stream.get()),
                      WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

            const auto got = d_out.download();
            for (int64_t r = 0LL; r < kM; ++r) {
                for (int64_t col = 0LL; col < kN; ++col) {
                    double acc = 0.0;
                    double asum = 0.0;
                    for (int64_t k = 0LL; k < kK; ++k) {
                        const double prod = static_cast<double>(bf16_to_f32(
                                                h_x[static_cast<size_t>((r * kK) + k)])) *
                                            w.deq_f64[static_cast<size_t>((col * kK) + k)];
                        acc += prod;
                        asum += std::fabs(prod);
                    }
                    const double y_ref = acc * static_cast<double>(w_gs);
                    const double y_got =
                        static_cast<double>(bf16_to_f32(got[static_cast<size_t>((r * kN) + col)]));
                    if (col < 8LL) {
                        EXPECT_EQ(y_got, 0.0) << "+/-0.0 row must be exact 0.0";
                    } else {
                        const double tol =
                            ulp_bf16(y_ref) + (eps_k * asum * static_cast<double>(w_gs));
                        EXPECT_LE(std::fabs(y_got - y_ref), tol)
                            << "e4m3 extreme col=" << col << " got=" << y_got << " ref=" << y_ref;
                    }
                }
            }
        }
    }
}

// =========================================================================
// 7. rmsnorm_act_fp8_{bf16,f32} & rmsnorm_act_nvfp4_g16_{bf16,f32}
// =========================================================================
TEST(Nvfp4KernelsGpuTest, RmsnormActFp8AndNvfp4OracleCrossCheckAndBoundaries) {
    ScopedCudaStream stream;
    ASSERT_EQ(stream.create_non_blocking(), cudaSuccess);

    constexpr float kEps = 1.0e-6F;
    constexpr float kWGs = 0.125F;
    const DevBuf<std::byte> d_scratch(kActAmaxScratchBytes);
    const DevBuf<float> d_scale(1U);
    const DevBuf<float> d_gs(1U);
    const DevBuf<float> d_alpha(1U);

    uint32_t rng = 0x99AABBCCU;

    // A. Covering matrix for rmsnorm_act_fp8_{bf16,f32} across M, K (incl. 4160 & 35 scalar),
    //    weight_offset in {0.0, 1.0}, weight == nullptr & BF16 weight, dynamic & static.
    struct Fp8NormCase {
        int64_t m;
        int64_t k;
        bool use_f32;
        bool with_weight;
        float w_off;
        float fixed_scale;
    };
    constexpr std::array<Fp8NormCase, 12U> kFp8Cases = {{
        {1LL, 32LL, false, true, 0.0F, 0.0F},      // single-row cached bf16 dynamic
        {1LL, 64LL, true, true, 1.0F, 0.0F},       // single-row cached f32 dynamic + offset=1
        {7LL, 32LL, false, false, 0.0F, 0.0F},     // weight == nullptr bf16 dynamic
        {7LL, 64LL, true, false, 0.0F, 0.0625F},   // weight == nullptr f32 static
        {16LL, 2560LL, false, true, 1.0F, 0.0F},   // realistic cached bf16 dynamic
        {16LL, 2560LL, true, true, 0.0F, 0.05F},   // realistic cached f32 static
        {129LL, 2560LL, false, true, 0.0F, 0.0F},  // multi-tile cached bf16 dynamic
        {1LL, 4160LL, false, true, 1.0F, 0.0F},    // uncached (>4096) bf16 dynamic
        {7LL, 4160LL, true, true, 0.0F, 0.0F},     // uncached (>4096) f32 dynamic
        {16LL, 4160LL, false, false, 0.0F, 0.04F}, // uncached (>4096) static + null weight
        {1LL, 35LL, false, true, 1.0F, 0.0F},      // scalar fallback bf16 dynamic
        {7LL, 35LL, true, true, 0.0F, 0.05F},      // scalar fallback f32 static
    }};

    for (const Fp8NormCase& c : kFp8Cases) {
        SCOPED_TRACE(::testing::Message()
                     << "fp8 m=" << c.m << " k=" << c.k << " f32=" << c.use_f32
                     << " w=" << c.with_weight << " off=" << c.w_off << " fs=" << c.fixed_scale);
        const size_t n_elems = static_cast<size_t>(c.m * c.k);
        std::vector<double> x_f64(n_elems);
        std::vector<__nv_bfloat16> h_w;
        if (c.with_weight) {
            h_w = make_rand_bf16(static_cast<size_t>(c.k), rng, 0.5F);
            for (__nv_bfloat16& wv : h_w) {
                wv = f32_to_bf16(bf16_to_f32(wv) + 1.0F);
            }
        }
        const DevBuf<__nv_bfloat16> d_w(h_w);
        const DevBuf<uint8_t> d_codes(n_elems);
        d_codes.fill_sentinel(kSentinelByte, stream.get());
        d_scale.fill_u32_sentinel();
        d_scratch.fill_sentinel(kSentinelByte, stream.get());

        const bool dynamic = (c.fixed_scale == 0.0F);
        void* sc_ptr = dynamic ? static_cast<void*>(d_scratch.ptr) : nullptr;
        const size_t sc_bytes = dynamic ? d_scratch.bytes() : 0U;

        if (c.use_f32) {
            const auto h_x = make_rand_f32(n_elems, rng, 3.0F);
            for (size_t i = 0U; i < n_elems; ++i) {
                x_f64[i] = static_cast<double>(h_x[i]);
            }
            const DevBuf<float> d_x(h_x);
            ASSERT_EQ(rmsnorm_act_fp8_f32(d_x.ptr, c.with_weight ? d_w.ptr : nullptr,
                                          WarpElemDType::BF16, d_codes.ptr, d_scale.ptr, c.m, c.k,
                                          kEps, sc_ptr, sc_bytes, stream.get(), c.w_off,
                                          c.fixed_scale),
                      WARP_OK);
        } else {
            const auto h_x = make_rand_bf16(n_elems, rng, 3.0F);
            for (size_t i = 0U; i < n_elems; ++i) {
                x_f64[i] = static_cast<double>(bf16_to_f32(h_x[i]));
            }
            const DevBuf<__nv_bfloat16> d_x(h_x);
            ASSERT_EQ(rmsnorm_act_fp8_bf16(d_x.ptr, c.with_weight ? d_w.ptr : nullptr,
                                           WarpElemDType::BF16, d_codes.ptr, d_scale.ptr, c.m, c.k,
                                           kEps, sc_ptr, sc_bytes, stream.get(), c.w_off,
                                           c.fixed_scale),
                      WARP_OK);
        }
        ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

        const auto y_ref =
            rmsnorm_f64_oracle(x_f64, c.with_weight ? &h_w : nullptr, c.m, c.k, kEps, c.w_off);
        double amax_ref = 0.0;
        for (const double v : y_ref) {
            amax_ref = std::max(amax_ref, std::fabs(v));
        }
        const double s_ref = dynamic ? ((amax_ref == 0.0) ? 1.0 : (amax_ref / 448.0))
                                     : static_cast<double>(c.fixed_scale);
        const float got_scale = d_scale.download()[0];
        ASSERT_TRUE(std::isfinite(got_scale));
        if (!dynamic) {
            EXPECT_EQ(got_scale, c.fixed_scale);
        } else {
            EXPECT_LE(std::fabs(static_cast<double>(got_scale) - s_ref) / s_ref, 1.0e-5);
        }

        const auto got_codes = d_codes.download();
        std::vector<double> deq_got(n_elems);
        std::vector<double> deq_ref(n_elems);
        for (size_t i = 0U; i < n_elems; ++i) {
            ASSERT_NE(got_codes[i] & 0x7FU, 0x7FU); // Never NaN
            const uint8_t ref_code = encode_e4m3_rn_satfinite_f64(y_ref[i] / s_ref);
            EXPECT_LE(std::abs(e4m3_signed_rank(got_codes[i]) - e4m3_signed_rank(ref_code)), 1)
                << "i=" << i;
            deq_got[i] = decode_e4m3_f64(got_codes[i]) * static_cast<double>(got_scale);
            deq_ref[i] = decode_e4m3_f64(ref_code) * s_ref;
        }
        const auto cos_res = warp::cosine_similarity(deq_ref, deq_got);
        ASSERT_TRUE(cos_res.ok());
        EXPECT_GT(*cos_res.value, 0.99999);
    }

    // B. Covering matrix for rmsnorm_act_nvfp4_g16_{bf16,f32} across M, K (incl. 4160 uncached &
    //    K-tail 32/96/4128), weight_offset in {0.0, 1.0}, weight == nullptr & BF16, dyn & static.
    struct Nvfp4NormCase {
        int64_t m;
        int64_t k;
        bool use_f32;
        bool with_weight;
        float w_off;
        float fixed_gs;
    };
    constexpr std::array<Nvfp4NormCase, 12U> kNvfp4Cases = {{
        {1LL, 32LL, false, true, 0.0F, 0.0F},        // single-row cached bf16 dynamic + K-tail
        {1LL, 64LL, true, true, 1.0F, 0.0F},         // single-row cached f32 dynamic + offset=1
        {7LL, 32LL, false, false, 0.0F, 0.0F},       // weight==nullptr + K-tail + M-tail
        {7LL, 64LL, true, false, 0.0F, 0.015625F},   // weight==nullptr + static
        {16LL, 2560LL, false, true, 1.0F, 0.0F},     // realistic cached bf16 dynamic
        {16LL, 2560LL, true, true, 0.0F, 0.015625F}, // realistic cached f32 static
        {128LL, 64LL, false, true, 0.0F, 0.0F},      // M=128 (rows % 128 == 0, pad_blocks == 0)
        {129LL, 2560LL, false, true, 0.0F, 0.0F},    // M=129 (>128 tile boundary)
        {1LL, 4160LL, false, true, 1.0F, 0.0F},      // uncached (>4096) bf16 dynamic
        {7LL, 4160LL, true, true, 0.0F, 0.0F},       // uncached (>4096) f32 dynamic
        {16LL, 4128LL, false, false, 0.0F, 0.02F},   // uncached + K-tail (258 % 4 == 2) + static
        {129LL, 64LL, true, true, 1.0F, 0.0F},       // M=129 f32 dynamic
    }};

    for (const Nvfp4NormCase& c : kNvfp4Cases) {
        SCOPED_TRACE(::testing::Message()
                     << "nvfp4 m=" << c.m << " k=" << c.k << " f32=" << c.use_f32
                     << " w=" << c.with_weight << " off=" << c.w_off << " fgs=" << c.fixed_gs);
        const size_t n_elems = static_cast<size_t>(c.m * c.k);
        std::vector<double> x_f64(n_elems);
        std::vector<__nv_bfloat16> h_w;
        if (c.with_weight) {
            h_w = make_rand_bf16(static_cast<size_t>(c.k), rng, 0.5F);
            for (__nv_bfloat16& wv : h_w) {
                wv = f32_to_bf16(bf16_to_f32(wv) + 1.0F);
            }
        }
        const DevBuf<__nv_bfloat16> d_w(h_w);
        const DevBuf<uint8_t> d_codes(nvfp4_codes_buffer_bytes(c.m, c.k));
        const DevBuf<uint8_t> d_scales(nvfp4_scale_buffer_bytes(c.m, c.k));
        d_codes.fill_sentinel(kSentinelByte, stream.get());
        d_scales.fill_sentinel(kScaleSentinelByte, stream.get());
        d_gs.fill_u32_sentinel();
        d_alpha.fill_u32_sentinel();
        d_scratch.fill_sentinel(kSentinelByte, stream.get());

        const bool dynamic = (c.fixed_gs == 0.0F);
        void* sc_ptr = dynamic ? static_cast<void*>(d_scratch.ptr) : nullptr;
        const size_t sc_bytes = dynamic ? d_scratch.bytes() : 0U;

        if (c.use_f32) {
            const auto h_x = make_rand_f32(n_elems, rng, 3.0F);
            for (size_t i = 0U; i < n_elems; ++i) {
                x_f64[i] = static_cast<double>(h_x[i]);
            }
            const DevBuf<float> d_x(h_x);
            ASSERT_EQ(rmsnorm_act_nvfp4_g16_f32(d_x.ptr, c.with_weight ? d_w.ptr : nullptr,
                                                WarpElemDType::BF16, d_codes.ptr, d_scales.ptr,
                                                d_gs.ptr, d_alpha.ptr, kWGs, c.m, c.k, kEps, sc_ptr,
                                                sc_bytes, stream.get(), c.w_off, c.fixed_gs),
                      WARP_OK);
        } else {
            const auto h_x = make_rand_bf16(n_elems, rng, 3.0F);
            for (size_t i = 0U; i < n_elems; ++i) {
                x_f64[i] = static_cast<double>(bf16_to_f32(h_x[i]));
            }
            const DevBuf<__nv_bfloat16> d_x(h_x);
            ASSERT_EQ(rmsnorm_act_nvfp4_g16_bf16(
                          d_x.ptr, c.with_weight ? d_w.ptr : nullptr, WarpElemDType::BF16,
                          d_codes.ptr, d_scales.ptr, d_gs.ptr, d_alpha.ptr, kWGs, c.m, c.k, kEps,
                          sc_ptr, sc_bytes, stream.get(), c.w_off, c.fixed_gs),
                      WARP_OK);
        }
        ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

        const auto got_codes = d_codes.download();
        const auto got_scales = d_scales.download();
        const float got_gs = d_gs.download()[0];
        const float got_al = d_alpha.download()[0];
        ASSERT_NO_FATAL_FAILURE(verify_nvfp4_scale_invariants(got_scales, c.m, c.k, "rmsnorm_nv4"));

        const auto y_ref =
            rmsnorm_f64_oracle(x_f64, c.with_weight ? &h_w : nullptr, c.m, c.k, kEps, c.w_off);
        const Nvfp4QuantF64Oracle q_ref =
            quantize_f64_to_nvfp4_oracle(y_ref, c.m, c.k, kWGs, c.fixed_gs);

        if (!dynamic) {
            EXPECT_EQ(got_gs, c.fixed_gs);
            EXPECT_EQ(got_al, kWGs * c.fixed_gs);
        } else {
            EXPECT_LE(std::fabs(static_cast<double>(got_gs) - q_ref.global_scale) /
                          q_ref.global_scale,
                      1.0e-5);
            EXPECT_LE(std::fabs(static_cast<double>(got_al) - q_ref.alpha) / q_ref.alpha, 1.0e-5);
        }

        const uint64_t k_groups = static_cast<uint64_t>(c.k / kNvfp4GroupSize);
        for (int64_t r = 0LL; r < c.m; ++r) {
            for (uint64_t kg = 0ULL; kg < k_groups; ++kg) {
                const uint8_t s_got = got_scales[warp::warp_nvfp4_scale_index(
                    static_cast<uint64_t>(r), kg, static_cast<uint64_t>(c.k))];
                const uint8_t s_ref = q_ref.scales[warp::warp_nvfp4_scale_index(
                    static_cast<uint64_t>(r), kg, static_cast<uint64_t>(c.k))];
                EXPECT_LE(std::abs(static_cast<int>(s_got) - static_cast<int>(s_ref)), 1);
            }
        }
        const auto got_deq =
            dequantize_nvfp4_f64(got_codes, got_scales, static_cast<double>(got_gs), c.m, c.k);
        const auto cos_res = warp::cosine_similarity(q_ref.deq_f64, got_deq);
        const auto rel_res = warp::rel_l2_err(q_ref.deq_f64, got_deq);
        ASSERT_TRUE(cos_res.ok());
        ASSERT_TRUE(rel_res.ok());
        EXPECT_GT(*cos_res.value, 0.9999);
        EXPECT_LT(*rel_res.value, 5.0e-3);
    }

    // C. Cross-check against standalone rmsnorm + act_{fp8,nvfp4_g16} for both bf16 and f32 inputs.
    {
        constexpr int64_t kM = 8LL;
        constexpr int64_t kK = 256LL;
        const auto h_x_bf16 = make_rand_bf16(static_cast<size_t>(kM * kK), rng, 2.5F);
        const auto h_x_f32 = make_rand_f32(static_cast<size_t>(kM * kK), rng, 2.5F);
        auto h_w = make_rand_bf16(static_cast<size_t>(kK), rng, 0.3F);
        for (__nv_bfloat16& v : h_w) {
            v = f32_to_bf16(bf16_to_f32(v) + 1.0F);
        }

        const DevBuf<__nv_bfloat16> d_x_bf16(h_x_bf16);
        const DevBuf<float> d_x_f32(h_x_f32);
        const DevBuf<__nv_bfloat16> d_w(h_w);
        const DevBuf<__nv_bfloat16> d_norm(static_cast<size_t>(kM * kK));
        const DevBuf<uint8_t> d_fp8_fused(static_cast<size_t>(kM * kK));
        const DevBuf<uint8_t> d_fp8_ref(static_cast<size_t>(kM * kK));
        const DevBuf<float> d_s_fused(1U);
        const DevBuf<float> d_s_ref(1U);
        const DevBuf<uint8_t> d_nv4_c_fused(nvfp4_codes_buffer_bytes(kM, kK));
        const DevBuf<uint8_t> d_nv4_s_fused(nvfp4_scale_buffer_bytes(kM, kK));
        const DevBuf<uint8_t> d_nv4_c_ref(nvfp4_codes_buffer_bytes(kM, kK));
        const DevBuf<uint8_t> d_nv4_s_ref(nvfp4_scale_buffer_bytes(kM, kK));

        for (const float w_off : std::array<float, 2U>{0.0F, 1.0F}) {
            // BF16 input path
            d_norm.fill_sentinel(kSentinelByte, stream.get());
            d_fp8_fused.fill_sentinel(kSentinelByte, stream.get());
            d_fp8_ref.fill_sentinel(kSentinelByte, stream.get());
            d_nv4_c_fused.fill_sentinel(kSentinelByte, stream.get());
            d_nv4_s_fused.fill_sentinel(kScaleSentinelByte, stream.get());
            d_nv4_c_ref.fill_sentinel(kSentinelByte, stream.get());
            d_nv4_s_ref.fill_sentinel(kScaleSentinelByte, stream.get());

            ASSERT_EQ(rmsnorm_bf16_to_bf16(d_x_bf16.ptr, d_w.ptr, WarpElemDType::BF16, true,
                                           d_norm.ptr, kM, static_cast<int>(kK), kEps, stream.get(),
                                           w_off),
                      WARP_OK);
            ASSERT_EQ(act_fp8_bf16(d_norm.ptr, d_fp8_ref.ptr, d_s_ref.ptr, kM, kK, d_scratch.ptr,
                                   d_scratch.bytes(), stream.get()),
                      WARP_OK);
            ASSERT_EQ(rmsnorm_act_fp8_bf16(d_x_bf16.ptr, d_w.ptr, WarpElemDType::BF16,
                                           d_fp8_fused.ptr, d_s_fused.ptr, kM, kK, kEps,
                                           d_scratch.ptr, d_scratch.bytes(), stream.get(), w_off),
                      WARP_OK);
            ASSERT_EQ(act_nvfp4_g16_bf16(d_norm.ptr, d_nv4_c_ref.ptr, d_nv4_s_ref.ptr, d_gs.ptr,
                                         nullptr, kWGs, kM, kK, d_scratch.ptr, d_scratch.bytes(),
                                         stream.get()),
                      WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
            const float gs_ref = d_gs.download()[0];

            ASSERT_EQ(rmsnorm_act_nvfp4_g16_bf16(d_x_bf16.ptr, d_w.ptr, WarpElemDType::BF16,
                                                 d_nv4_c_fused.ptr, d_nv4_s_fused.ptr, d_gs.ptr,
                                                 nullptr, kWGs, kM, kK, kEps, d_scratch.ptr,
                                                 d_scratch.bytes(), stream.get(), w_off),
                      WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
            const float gs_fused = d_gs.download()[0];

            const auto fp8_f = d_fp8_fused.download();
            const auto fp8_r = d_fp8_ref.download();
            const float sf = d_s_fused.download()[0];
            const float sr = d_s_ref.download()[0];
            // Standalone path double-rounds through BF16 (<= 1 BF16 ULP shift on amax and
            // <= 1 E4M3 quantization step per element); fused path keeps FP32 through quantize.
            EXPECT_LE(std::fabs(sf - sr) / sf, 0.005F);
            std::vector<double> df(fp8_f.size());
            std::vector<double> dr(fp8_r.size());
            for (size_t i = 0U; i < fp8_f.size(); ++i) {
                EXPECT_LE(std::abs(e4m3_signed_rank(fp8_f[i]) - e4m3_signed_rank(fp8_r[i])), 1)
                    << "i=" << i;
                df[i] = decode_e4m3_f64(fp8_f[i]) * static_cast<double>(sf);
                dr[i] = decode_e4m3_f64(fp8_r[i]) * static_cast<double>(sr);
            }
            const auto cos_fp8 = warp::cosine_similarity(dr, df);
            ASSERT_TRUE(cos_fp8.ok());
            EXPECT_GT(*cos_fp8.value, 0.9995);

            const auto nv4_f = dequantize_nvfp4_f64(d_nv4_c_fused.download(),
                                                    d_nv4_s_fused.download(), gs_fused, kM, kK);
            const auto nv4_r = dequantize_nvfp4_f64(d_nv4_c_ref.download(), d_nv4_s_ref.download(),
                                                    gs_ref, kM, kK);
            const auto cos_nv4 = warp::cosine_similarity(nv4_r, nv4_f);
            ASSERT_TRUE(cos_nv4.ok());
            EXPECT_GT(*cos_nv4.value, 0.999);

            // F32 input path vs standalone rmsnorm_f32_to_bf16 + act_{fp8,nvfp4_g16}_bf16
            ASSERT_EQ(rmsnorm_f32_to_bf16(d_x_f32.ptr, d_w.ptr, WarpElemDType::BF16, d_norm.ptr, kM,
                                          static_cast<int>(kK), kEps, stream.get(), w_off),
                      WARP_OK);
            ASSERT_EQ(act_fp8_bf16(d_norm.ptr, d_fp8_ref.ptr, d_s_ref.ptr, kM, kK, d_scratch.ptr,
                                   d_scratch.bytes(), stream.get()),
                      WARP_OK);
            ASSERT_EQ(rmsnorm_act_fp8_f32(d_x_f32.ptr, d_w.ptr, WarpElemDType::BF16,
                                          d_fp8_fused.ptr, d_s_fused.ptr, kM, kK, kEps,
                                          d_scratch.ptr, d_scratch.bytes(), stream.get(), w_off),
                      WARP_OK);
            ASSERT_EQ(act_nvfp4_g16_bf16(d_norm.ptr, d_nv4_c_ref.ptr, d_nv4_s_ref.ptr, d_gs.ptr,
                                         nullptr, kWGs, kM, kK, d_scratch.ptr, d_scratch.bytes(),
                                         stream.get()),
                      WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
            const float gs_f32_ref = d_gs.download()[0];
            const auto fp8_f32_f = d_fp8_fused.download();
            const auto fp8_f32_r = d_fp8_ref.download();
            const float sf32 = d_s_fused.download()[0];
            const float sr32 = d_s_ref.download()[0];
            EXPECT_LE(std::fabs(sf32 - sr32) / sf32, 0.005F);
            for (size_t i = 0U; i < fp8_f32_f.size(); ++i) {
                EXPECT_LE(std::abs(e4m3_signed_rank(fp8_f32_f[i]) - e4m3_signed_rank(fp8_f32_r[i])),
                          1);
                df[i] = decode_e4m3_f64(fp8_f32_f[i]) * static_cast<double>(sf32);
                dr[i] = decode_e4m3_f64(fp8_f32_r[i]) * static_cast<double>(sr32);
            }
            const auto cos_fp8_f32 = warp::cosine_similarity(dr, df);
            ASSERT_TRUE(cos_fp8_f32.ok());
            EXPECT_GT(*cos_fp8_f32.value, 0.9995);

            ASSERT_EQ(rmsnorm_act_nvfp4_g16_f32(d_x_f32.ptr, d_w.ptr, WarpElemDType::BF16,
                                                d_nv4_c_fused.ptr, d_nv4_s_fused.ptr, d_gs.ptr,
                                                nullptr, kWGs, kM, kK, kEps, d_scratch.ptr,
                                                d_scratch.bytes(), stream.get(), w_off),
                      WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
            const float gs_f32_fused = d_gs.download()[0];
            const auto nv4_f32_f = dequantize_nvfp4_f64(
                d_nv4_c_fused.download(), d_nv4_s_fused.download(), gs_f32_fused, kM, kK);
            const auto nv4_f32_r = dequantize_nvfp4_f64(d_nv4_c_ref.download(),
                                                        d_nv4_s_ref.download(), gs_f32_ref, kM, kK);
            const auto cos_nv4_f32 = warp::cosine_similarity(nv4_f32_r, nv4_f32_f);
            ASSERT_TRUE(cos_nv4_f32.ok());
            EXPECT_GT(*cos_nv4_f32.value, 0.999);
        }
    }

    // D. Explicit UE4M3 boundary test for rmsnorm_act_nvfp4_g16_{bf16,f32}:
    //    zero block -> 0x00, tiny non-zero -> 0x01, max subnormal -> 0x07, unit -> 0x38,
    //    max legal -> 0x7E, overflowing finite -> 0x7E (NEVER 0x00!), 100% M-tail & K-tail == 0x00.
    {
        constexpr int64_t kM = 3LL;
        constexpr int64_t kK = 96LL; // 6 groups -> K-tail cols 6, 7 + M-tail rows 3..127!
        std::vector<__nv_bfloat16> h_w(static_cast<size_t>(kK), f32_to_bf16(0.0F));
        // With x == +1.0 everywhere and eps == 0.0f, inv_rms == 1.0 exact, so y[k] == weight[k]!
        // Group 0: 0.0 -> 0x00
        // Group 1: tiny non-zero 1e-10 -> subnormal floor 0x01
        h_w[16U] = f32_to_bf16(1.0e-10F);
        // Group 2: 6 * 7 * 2^-9 -> max subnormal 0x07
        h_w[32U] = f32_to_bf16(6.0F * 7.0F * 0x1p-9F);
        // Group 3: 6.0 -> unit 0x38
        h_w[48U] = f32_to_bf16(6.0F);
        // Group 4: 6 * 448 = 2688.0 -> max legal 0x7E
        h_w[64U] = f32_to_bf16(2688.0F);
        // Group 5: max finite BF16 (0x7F7F) -> overflowing finite block MUST saturate to 0x7E!
        h_w[80U] = bits_to_bf16(0x7F7FU);
        h_w[81U] = bits_to_bf16(0xFF7FU);

        const std::vector<__nv_bfloat16> h_x_bf16(static_cast<size_t>(kM * kK), f32_to_bf16(1.0F));
        const std::vector<float> h_x_f32(static_cast<size_t>(kM * kK), 1.0F);
        const DevBuf<__nv_bfloat16> d_w(h_w);
        const DevBuf<__nv_bfloat16> d_x_bf16(h_x_bf16);
        const DevBuf<float> d_x_f32(h_x_f32);
        const DevBuf<uint8_t> d_codes(nvfp4_codes_buffer_bytes(kM, kK));
        const DevBuf<uint8_t> d_scales(nvfp4_scale_buffer_bytes(kM, kK));

        for (const bool use_f32 : {false, true}) {
            d_codes.fill_sentinel(kSentinelByte, stream.get());
            d_scales.fill_sentinel(kScaleSentinelByte, stream.get());
            d_gs.fill_u32_sentinel();
            d_alpha.fill_u32_sentinel();
            if (use_f32) {
                ASSERT_EQ(rmsnorm_act_nvfp4_g16_f32(d_x_f32.ptr, d_w.ptr, WarpElemDType::BF16,
                                                    d_codes.ptr, d_scales.ptr, d_gs.ptr,
                                                    d_alpha.ptr, 0.5F, kM, kK, 0.0F, nullptr, 0U,
                                                    stream.get(), 0.0F, 1.0F),
                          WARP_OK);
            } else {
                ASSERT_EQ(rmsnorm_act_nvfp4_g16_bf16(d_x_bf16.ptr, d_w.ptr, WarpElemDType::BF16,
                                                     d_codes.ptr, d_scales.ptr, d_gs.ptr,
                                                     d_alpha.ptr, 0.5F, kM, kK, 0.0F, nullptr, 0U,
                                                     stream.get(), 0.0F, 1.0F),
                          WARP_OK);
            }
            ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

            const auto sc = d_scales.download();
            const auto cd = d_codes.download();
            ASSERT_NO_FATAL_FAILURE(verify_nvfp4_scale_invariants(sc, kM, kK, "ue4m3_boundary"));
            EXPECT_EQ(d_gs.download()[0], 1.0F);
            EXPECT_EQ(d_alpha.download()[0], 0.5F);

            for (uint64_t r = 0ULL; r < static_cast<uint64_t>(kM); ++r) {
                EXPECT_EQ(sc[warp::warp_nvfp4_scale_index(r, 0ULL, kK)], 0x00U); // zero block
                EXPECT_EQ(sc[warp::warp_nvfp4_scale_index(r, 1ULL, kK)], 0x01U); // subnormal floor
                EXPECT_EQ(sc[warp::warp_nvfp4_scale_index(r, 2ULL, kK)], 0x07U); // max subnormal
                EXPECT_EQ(sc[warp::warp_nvfp4_scale_index(r, 3ULL, kK)], 0x38U); // 1.0
                EXPECT_EQ(sc[warp::warp_nvfp4_scale_index(r, 4ULL, kK)], 0x7EU); // 448.0
                EXPECT_EQ(sc[warp::warp_nvfp4_scale_index(r, 5ULL, kK)], 0x7EU); // overflow -> 0x7E
                // Overflow codes saturated to (+6.0, -6.0) -> byte 0 = 0xF7.
                const size_t row_off = static_cast<size_t>(r * (kK / 2ULL));
                EXPECT_EQ(cd[row_off + (5U * 8U)], 0xF7U);
                for (size_t b = 0U; b < 8U; ++b) {
                    EXPECT_EQ(cd[row_off + b], 0x00U);
                }
            }
        }

        // Dynamic all-zeros input -> s_global_A == 1.0f, alpha == weight_global_scale, all 0x00.
        const DevBuf<__nv_bfloat16> d_zero(
            std::vector<__nv_bfloat16>(static_cast<size_t>(kM * kK), f32_to_bf16(0.0F)));
        d_codes.fill_sentinel(kSentinelByte, stream.get());
        d_scales.fill_sentinel(kScaleSentinelByte, stream.get());
        d_gs.fill_u32_sentinel();
        d_alpha.fill_u32_sentinel();
        d_scratch.fill_sentinel(kSentinelByte, stream.get());
        ASSERT_EQ(rmsnorm_act_nvfp4_g16_bf16(d_zero.ptr, nullptr, WarpElemDType::BF16, d_codes.ptr,
                                             d_scales.ptr, d_gs.ptr, d_alpha.ptr, 2.25F, kM, kK,
                                             kEps, d_scratch.ptr, d_scratch.bytes(), stream.get()),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
        EXPECT_EQ(d_gs.download()[0], 1.0F);
        EXPECT_EQ(d_alpha.download()[0], 2.25F);
        for (const uint8_t b : d_codes.download()) {
            EXPECT_EQ(b, 0x00U);
        }
        for (const uint8_t b : d_scales.download()) {
            EXPECT_EQ(b, 0x00U);
        }
    }

    // E. FP32 subnormal amax underflow regression (x={1e-44F, 0, ...}, eps=1.0F, weight=nullptr):
    //    amax / 448 and amax / 2688 underflow FP32 to 0.0F; both single-row (M=1) and multi-row
    //    (M=4) dynamic kernels must fall back to scale=1.0F with zero FP8 NaN (0x7F) and legal
    //    UE4M3 scales (<= 0x7E).
    for (const int64_t m : std::array<int64_t, 2U>{1LL, 4LL}) {
        SCOPED_TRACE(::testing::Message() << "subnormal_amax m=" << m);
        constexpr int64_t kK = 64LL;
        constexpr float kSubEps = 1.0F;
        constexpr float kSubWGs = 2.25F;

        std::vector<float> h_sub(static_cast<size_t>(m * kK), 0.0F);
        h_sub[0] = 1.0e-44F;
        const DevBuf<float> d_sub(h_sub);

        // FP8 dynamic path
        const DevBuf<uint8_t> d_fp8_codes(static_cast<size_t>(m * kK));
        d_fp8_codes.fill_sentinel(kSentinelByte, stream.get());
        d_scale.fill_u32_sentinel();
        d_scratch.fill_sentinel(kSentinelByte, stream.get());
        ASSERT_EQ(rmsnorm_act_fp8_f32(d_sub.ptr, nullptr, WarpElemDType::BF16, d_fp8_codes.ptr,
                                      d_scale.ptr, m, kK, kSubEps, d_scratch.ptr, d_scratch.bytes(),
                                      stream.get()),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
        EXPECT_EQ(d_scale.download()[0], 1.0F);
        for (const uint8_t b : d_fp8_codes.download()) {
            ASSERT_NE(b & 0x7FU, 0x7FU);
            EXPECT_EQ(b, 0x00U);
        }

        // NVFP4 G16 dynamic path
        const DevBuf<uint8_t> d_nv4_codes(nvfp4_codes_buffer_bytes(m, kK));
        const DevBuf<uint8_t> d_nv4_scales(nvfp4_scale_buffer_bytes(m, kK));
        d_nv4_codes.fill_sentinel(kSentinelByte, stream.get());
        d_nv4_scales.fill_sentinel(kScaleSentinelByte, stream.get());
        d_gs.fill_u32_sentinel();
        d_alpha.fill_u32_sentinel();
        d_scratch.fill_sentinel(kSentinelByte, stream.get());
        ASSERT_EQ(rmsnorm_act_nvfp4_g16_f32(d_sub.ptr, nullptr, WarpElemDType::BF16,
                                            d_nv4_codes.ptr, d_nv4_scales.ptr, d_gs.ptr,
                                            d_alpha.ptr, kSubWGs, m, kK, kSubEps, d_scratch.ptr,
                                            d_scratch.bytes(), stream.get()),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
        EXPECT_EQ(d_gs.download()[0], 1.0F);
        EXPECT_EQ(d_alpha.download()[0], kSubWGs);

        const auto nv4_codes = d_nv4_codes.download();
        const auto nv4_scales = d_nv4_scales.download();
        ASSERT_NO_FATAL_FAILURE(verify_nvfp4_scale_invariants(nv4_scales, m, kK, "subnormal_nv4"));
        for (const uint8_t b : nv4_codes) {
            EXPECT_EQ(b, 0x00U);
        }
        const uint64_t k_groups = static_cast<uint64_t>(kK / kNvfp4GroupSize);
        for (uint64_t r = 0ULL; r < static_cast<uint64_t>(m); ++r) {
            for (uint64_t kg = 0ULL; kg < k_groups; ++kg) {
                const uint8_t s = nv4_scales[warp::warp_nvfp4_scale_index(r, kg, kK)];
                const uint8_t expected_s = (r == 0ULL && kg == 0ULL) ? 0x01U : 0x00U;
                EXPECT_EQ(s, expected_s) << "r=" << r << " kg=" << kg;
            }
        }
    }
}

// =========================================================================
// 8. Full PdlScope + CUDA Graph Capture & Replay Chains (0-Bit Diff vs Eager)
// =========================================================================
TEST(Nvfp4KernelsGpuTest, PdlScopeAndCudaGraphChainsBitExact) {
    ASSERT_TRUE(CublasLtSession::shared().available());
    ASSERT_EQ(nvfp4_gate_up_swiglu_prepare(), WARP_OK);
    ASSERT_EQ(nvfp4_w4a16_window_prepare(16LL), WARP_OK);

    ScopedCudaStream stream;
    ASSERT_EQ(stream.create_non_blocking(), cudaSuccess);

    DevBuf<std::byte> d_ws(kCublasLtWorkspaceBytes);
    CublasLtPipelineState pipeline;
    ASSERT_EQ(pipeline.init(CublasLtSession::shared(), d_ws.ptr, d_ws.bytes()), WARP_OK);
    CublasLtExecutor executor;

    uint32_t rng = 0xCAFE5678U;
    constexpr float kEps = 1.0e-6F;
    const DevBuf<float> d_beta_zero(std::vector<float>{0.0F});
    const DevBuf<std::byte> d_amax_scratch(kActAmaxScratchBytes);

    // -----------------------------------------------------------------
    // Chain 1: Dynamic NVFP4 MLP chain
    // rmsnorm_act_nvfp4_g16_bf16 -> nvfp4_gate_up_swiglu_bf16 ->
    // act_nvfp4_g16_bf16 -> CublasLtExecutor NVFP4 (POINTER_MODE_DEVICE)
    // Capture ONCE, replay twice with DIFFERENT x distributions (proving
    // dynamic alpha_dev updates inside the captured graph without recapture!).
    // -----------------------------------------------------------------
    {
        constexpr int64_t kM = 16LL;
        constexpr int64_t kK = 256LL;
        constexpr int64_t kFfn = 256LL;
        constexpr float kGuWGs = 0.05F;
        constexpr float kDownWGs = 0.04F;

        auto h_norm_w = make_rand_bf16(static_cast<size_t>(kK), rng, 0.25F);
        for (__nv_bfloat16& v : h_norm_w) {
            v = f32_to_bf16(bf16_to_f32(v) + 1.0F);
        }
        const Nvfp4MatrixHost w_gu = make_synthetic_nvfp4(2LL * kFfn, kK, rng);
        const Nvfp4MatrixHost w_dn = make_synthetic_nvfp4(kK, kFfn, rng);

        // Input A: uniform-like distribution -> moderate RMSNorm amax.
        const auto h_x_a = make_rand_bf16(static_cast<size_t>(kM * kK), rng, 1.0F);
        // Input B: spiky outlier distribution -> ~10x larger RMSNorm amax -> distinct alpha_dev!
        std::vector<__nv_bfloat16> h_x_b(static_cast<size_t>(kM * kK), f32_to_bf16(0.05F));
        for (int64_t r = 0LL; r < kM; ++r) {
            h_x_b[static_cast<size_t>((r * kK) + ((r * 13LL) % kK))] = f32_to_bf16(12.0F);
            h_x_b[static_cast<size_t>((r * kK) + ((r * 17LL + 1LL) % kK))] = f32_to_bf16(-8.0F);
        }

        const DevBuf<__nv_bfloat16> d_norm_w(h_norm_w);
        const DevBuf<uint8_t> d_w_gu(w_gu.codes);
        const DevBuf<uint8_t> d_sw_gu(w_gu.scales);
        const DevBuf<uint8_t> d_w_dn(w_dn.codes);
        const DevBuf<uint8_t> d_sw_dn(w_dn.scales);

        const CublasLtAlgoKey dn_key{
            .precision = CublasLtPrecision::NVFP4,
            .n = static_cast<uint64_t>(kK),
            .k = static_cast<uint64_t>(kFfn),
            .regime = CublasLtRegime::Prefill,
            .output_dtype = CublasLtOutputDtype::BF16,
            .output_layout = CublasLtOutputLayout::RowMajor,
            .pointer_mode = CublasLtPointerMode::Device,
        };
        ASSERT_EQ(executor.prepare_one(pipeline,
                                       {.key = dn_key,
                                        .weight_sample = d_w_dn.raw_bytes(),
                                        .weight_scale_sample = d_sw_dn.raw_bytes()},
                                       stream.get()),
                  WARP_OK);

        DevBuf<__nv_bfloat16> d_x(h_x_a);
        DevBuf<uint8_t> d_a1_c(nvfp4_codes_buffer_bytes(kM, kK));
        DevBuf<uint8_t> d_a1_s(nvfp4_scale_buffer_bytes(kM, kK));
        DevBuf<float> d_alpha1(1U);
        DevBuf<__nv_bfloat16> d_mid(static_cast<size_t>(kM * kFfn));
        DevBuf<uint8_t> d_a2_c(nvfp4_codes_buffer_bytes(kM, kFfn));
        DevBuf<uint8_t> d_a2_s(nvfp4_scale_buffer_bytes(kM, kFfn));
        DevBuf<float> d_alpha2(1U);
        DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(kM * kK));

        const auto clear_intermediates = [&](int sent) {
            d_a1_c.fill_sentinel(sent, stream.get());
            d_a1_s.fill_sentinel(kScaleSentinelByte, stream.get());
            d_alpha1.fill_sentinel(sent, stream.get());
            d_mid.fill_sentinel(sent, stream.get());
            d_a2_c.fill_sentinel(sent, stream.get());
            d_a2_s.fill_sentinel(kScaleSentinelByte, stream.get());
            d_alpha2.fill_sentinel(sent, stream.get());
            d_out.fill_sentinel(sent, stream.get());
            d_amax_scratch.fill_sentinel(sent, stream.get());
        };

        const auto run_dyn_chain = [&]() {
            const PdlScope pdl;
            ASSERT_EQ(rmsnorm_act_nvfp4_g16_bf16(d_x.ptr, d_norm_w.ptr, WarpElemDType::BF16,
                                                 d_a1_c.ptr, d_a1_s.ptr, nullptr, d_alpha1.ptr,
                                                 kGuWGs, kM, kK, kEps, d_amax_scratch.ptr,
                                                 d_amax_scratch.bytes(), stream.get(), 1.0F),
                      WARP_OK);
            EXPECT_FALSE(pdl_thread_state().first_plain);
            ASSERT_EQ(nvfp4_gate_up_swiglu_bf16(d_a1_c.ptr, d_a1_s.ptr, d_w_gu.ptr, d_sw_gu.ptr,
                                                d_alpha1.ptr, d_mid.ptr, kM, kFfn, kK,
                                                stream.get()),
                      WARP_OK);
            EXPECT_FALSE(pdl_thread_state().first_plain);
            ASSERT_EQ(act_nvfp4_g16_bf16(d_mid.ptr, d_a2_c.ptr, d_a2_s.ptr, nullptr, d_alpha2.ptr,
                                         kDownWGs, kM, kFfn, d_amax_scratch.ptr,
                                         d_amax_scratch.bytes(), stream.get()),
                      WARP_OK);
            EXPECT_FALSE(pdl_thread_state().first_plain);
            const CublasLtOperands dn_ops{
                .m = static_cast<uint64_t>(kM),
                .weight = d_w_dn.raw_bytes(),
                .activation = d_a2_c.raw_bytes(),
                .output = d_out.raw_bytes(),
                .weight_scales = d_sw_dn.raw_bytes(),
                .activation_scales = d_a2_s.raw_bytes(),
                .alpha_dev = d_alpha2.ptr,
                .beta_dev = d_beta_zero.ptr,
            };
            ASSERT_EQ(executor.execute(pipeline, dn_key, dn_ops, stream.get()), WARP_OK);
            EXPECT_TRUE(pdl_thread_state().first_plain);
        };

        // Eager reference for x_A.
        d_x.upload(h_x_a);
        clear_intermediates(kSentinelByte);
        ASSERT_NO_FATAL_FAILURE(run_dyn_chain());
        ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
        const auto eager_a = d_out.download();
        const float alpha1_a = d_alpha1.download()[0];
        const float alpha2_a = d_alpha2.download()[0];

        // Capture ONCE into a CUDA Graph.
        ScopedCudaGraph graph;
        ASSERT_EQ(cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeThreadLocal),
                  cudaSuccess);
        ASSERT_NO_FATAL_FAILURE(run_dyn_chain());
        ASSERT_EQ(cudaStreamEndCapture(stream.get(), &graph.handle), cudaSuccess);
        ASSERT_NE(graph.handle, nullptr);

        ScopedCudaGraphExec graph_exec;
        ASSERT_EQ(cudaGraphInstantiate(&graph_exec.handle, graph.handle, 0ULL), cudaSuccess);

        // Replay #1 on x_A -> 0-bit diff vs eager_a.
        clear_intermediates(0x5A);
        ASSERT_EQ(cudaGraphLaunch(graph_exec.handle, stream.get()), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
        const auto graph_a = d_out.download();
        EXPECT_EQ(std::memcmp(graph_a.data(), eager_a.data(), d_out.bytes()), 0);
        EXPECT_EQ(d_alpha1.download()[0], alpha1_a);
        EXPECT_EQ(d_alpha2.download()[0], alpha2_a);

        // Mutate input d_x to spiky x_B, replay SAME graph without recapture!
        d_x.upload(h_x_b);
        clear_intermediates(0x3C);
        ASSERT_EQ(cudaGraphLaunch(graph_exec.handle, stream.get()), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
        const auto graph_b = d_out.download();
        const float alpha1_b = d_alpha1.download()[0];
        const float alpha2_b = d_alpha2.download()[0];

        // Eager reference on x_B.
        clear_intermediates(0x69);
        ASSERT_NO_FATAL_FAILURE(run_dyn_chain());
        ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
        const auto eager_b = d_out.download();

        EXPECT_EQ(std::memcmp(graph_b.data(), eager_b.data(), d_out.bytes()), 0);
        EXPECT_NE(std::memcmp(graph_a.data(), graph_b.data(), d_out.bytes()), 0);
        EXPECT_NE(alpha1_a, alpha1_b);
        EXPECT_NE(alpha2_a, alpha2_b);
    }

    // -----------------------------------------------------------------
    // Chain 2: Static NVFP4 MLP chain
    // rmsnorm_act_nvfp4_g16_bf16(fixed) -> nvfp4_gate_up_swiglu_nvfp4(fixed) ->
    // CublasLtExecutor NVFP4 (POINTER_MODE_DEVICE) + PDL graph edge audit.
    // -----------------------------------------------------------------
    {
        constexpr int64_t kM = 16LL;
        constexpr int64_t kK = 256LL;
        constexpr int64_t kFfn = 256LL;
        constexpr float kGuWGs = 0.05F;
        constexpr float kDownWGs = 0.04F;
        constexpr float kFixedGs1 = 0.02F;
        constexpr float kFixedGs2 = 0.03F;

        const auto h_x = make_rand_bf16(static_cast<size_t>(kM * kK), rng, 2.0F);
        const auto h_norm_w = make_rand_bf16(static_cast<size_t>(kK), rng, 0.5F);
        const Nvfp4MatrixHost w_gu = make_synthetic_nvfp4(2LL * kFfn, kK, rng);
        const Nvfp4MatrixHost w_dn = make_synthetic_nvfp4(kK, kFfn, rng);

        const DevBuf<__nv_bfloat16> d_x(h_x);
        const DevBuf<__nv_bfloat16> d_norm_w(h_norm_w);
        const DevBuf<uint8_t> d_w_gu(w_gu.codes);
        const DevBuf<uint8_t> d_sw_gu(w_gu.scales);
        const DevBuf<uint8_t> d_w_dn(w_dn.codes);
        const DevBuf<uint8_t> d_sw_dn(w_dn.scales);

        const CublasLtAlgoKey dn_key{
            .precision = CublasLtPrecision::NVFP4,
            .n = static_cast<uint64_t>(kK),
            .k = static_cast<uint64_t>(kFfn),
            .regime = CublasLtRegime::Prefill,
            .output_dtype = CublasLtOutputDtype::BF16,
            .output_layout = CublasLtOutputLayout::RowMajor,
            .pointer_mode = CublasLtPointerMode::Device,
        };
        // Already prepared in Chain 1, verify cached!
        ASSERT_TRUE(executor.cache().contains(dn_key));

        DevBuf<uint8_t> d_a1_c(nvfp4_codes_buffer_bytes(kM, kK));
        DevBuf<uint8_t> d_a1_s(nvfp4_scale_buffer_bytes(kM, kK));
        DevBuf<float> d_alpha1(1U);
        DevBuf<uint8_t> d_a2_c(nvfp4_codes_buffer_bytes(kM, kFfn));
        DevBuf<uint8_t> d_a2_s(nvfp4_scale_buffer_bytes(kM, kFfn));
        DevBuf<float> d_alpha2(1U);
        DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(kM * kK));

        const auto run_static_chain = [&]() {
            const PdlScope pdl;
            ASSERT_EQ(rmsnorm_act_nvfp4_g16_bf16(d_x.ptr, d_norm_w.ptr, WarpElemDType::BF16,
                                                 d_a1_c.ptr, d_a1_s.ptr, nullptr, d_alpha1.ptr,
                                                 kGuWGs, kM, kK, kEps, nullptr, 0U, stream.get(),
                                                 1.0F, kFixedGs1),
                      WARP_OK);
            ASSERT_EQ(nvfp4_gate_up_swiglu_nvfp4(d_a1_c.ptr, d_a1_s.ptr, d_w_gu.ptr, d_sw_gu.ptr,
                                                 d_alpha1.ptr, d_a2_c.ptr, d_a2_s.ptr, nullptr,
                                                 d_alpha2.ptr, kDownWGs, kFixedGs2, kM, kFfn, kK,
                                                 stream.get()),
                      WARP_OK);
            const CublasLtOperands dn_ops{
                .m = static_cast<uint64_t>(kM),
                .weight = d_w_dn.raw_bytes(),
                .activation = d_a2_c.raw_bytes(),
                .output = d_out.raw_bytes(),
                .weight_scales = d_sw_dn.raw_bytes(),
                .activation_scales = d_a2_s.raw_bytes(),
                .alpha_dev = d_alpha2.ptr,
                .beta_dev = d_beta_zero.ptr,
            };
            ASSERT_EQ(executor.execute(pipeline, dn_key, dn_ops, stream.get()), WARP_OK);
            EXPECT_TRUE(pdl_thread_state().first_plain);
        };

        d_a1_c.fill_sentinel(kSentinelByte, stream.get());
        d_a1_s.fill_sentinel(kScaleSentinelByte, stream.get());
        d_a2_c.fill_sentinel(kSentinelByte, stream.get());
        d_a2_s.fill_sentinel(kScaleSentinelByte, stream.get());
        d_out.fill_sentinel(kSentinelByte, stream.get());
        ASSERT_NO_FATAL_FAILURE(run_static_chain());
        ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
        const auto eager_out = d_out.download();

        ScopedCudaGraph graph;
        ASSERT_EQ(cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeThreadLocal),
                  cudaSuccess);
        ASSERT_NO_FATAL_FAILURE(run_static_chain());
        ASSERT_EQ(cudaStreamEndCapture(stream.get(), &graph.handle), cudaSuccess);
        ASSERT_NE(graph.handle, nullptr);

        // Audit captured programmatic dependency edges:
        // node 0 (rmsnorm_act_nvfp4): plain; node 1 (gate_up_swiglu_nvfp4): PDL; cuBLASLt: plain.
        const auto pdl_flags = extract_graph_kernel_programmatic_edges(graph.handle);
        ASSERT_GE(pdl_flags.size(), 3U);
        EXPECT_FALSE(pdl_flags[0]);
        EXPECT_TRUE(pdl_flags[1]);
        for (size_t i = 2U; i < pdl_flags.size(); ++i) {
            EXPECT_FALSE(pdl_flags[i]);
        }

        ScopedCudaGraphExec graph_exec;
        ASSERT_EQ(cudaGraphInstantiate(&graph_exec.handle, graph.handle, 0ULL), cudaSuccess);
        d_a1_c.fill_sentinel(0x5A, stream.get());
        d_a1_s.fill_sentinel(kScaleSentinelByte, stream.get());
        d_a2_c.fill_sentinel(0x5A, stream.get());
        d_a2_s.fill_sentinel(kScaleSentinelByte, stream.get());
        d_out.fill_sentinel(0x5A, stream.get());
        ASSERT_EQ(cudaGraphLaunch(graph_exec.handle, stream.get()), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
        const auto graph_out = d_out.download();
        EXPECT_EQ(std::memcmp(graph_out.data(), eager_out.data(), d_out.bytes()), 0);
    }

    // -----------------------------------------------------------------
    // Chain 3: Decode W4A16 MLP chain (with split-K!)
    // nvfp4_w4a16_window_gemm_bf16 -> swiglu_bf16 -> nvfp4_w4a16_window_gemm_bf16
    // -----------------------------------------------------------------
    {
        constexpr int64_t kM = 4LL;
        constexpr int64_t kK = 2560LL;
        constexpr int64_t kFfn = 256LL;
        constexpr int kSm = 36;
        constexpr float kGuGs = 0.025F;
        constexpr float kDnGs = 0.05F;

        const size_t sk_gu = nvfp4_w4a16_scratch_bytes(kM, 2LL * kFfn, kK, kSm);
        const size_t sk_dn = nvfp4_w4a16_scratch_bytes(kM, kK, kFfn, kSm);
        ASSERT_GT(sk_gu, 0U); // Exercises split-K inside CUDA Graph!

        const auto h_x = make_rand_bf16(static_cast<size_t>(kM * kK), rng, 1.0F);
        const Nvfp4MatrixHost w_gu = make_synthetic_nvfp4(2LL * kFfn, kK, rng);
        const Nvfp4MatrixHost w_dn = make_synthetic_nvfp4(kK, kFfn, rng);

        const DevBuf<__nv_bfloat16> d_x(h_x);
        const DevBuf<uint8_t> d_w_gu(w_gu.codes);
        const DevBuf<uint8_t> d_sw_gu(w_gu.scales);
        const DevBuf<uint8_t> d_w_dn(w_dn.codes);
        const DevBuf<uint8_t> d_sw_dn(w_dn.scales);
        const DevBuf<std::byte> d_sk(std::max(sk_gu, sk_dn));
        const DevBuf<__nv_bfloat16> d_gu(static_cast<size_t>(kM * 2LL * kFfn));
        const DevBuf<__nv_bfloat16> d_act(static_cast<size_t>(kM * kFfn));
        const DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(kM * kK));

        const auto run_w4a16_chain = [&]() {
            const PdlScope pdl;
            ASSERT_EQ(nvfp4_w4a16_window_gemm_bf16(d_x.ptr, d_w_gu.ptr, d_sw_gu.ptr, kGuGs,
                                                   d_gu.ptr, kM, 2LL * kFfn, kK, kSm, d_sk.ptr,
                                                   d_sk.bytes(), stream.get()),
                      WARP_OK);
            ASSERT_EQ(swiglu_bf16(d_gu.ptr, d_act.ptr, kM, static_cast<int>(kFfn), stream.get()),
                      WARP_OK);
            ASSERT_EQ(nvfp4_w4a16_window_gemm_bf16(
                          d_act.ptr, d_w_dn.ptr, d_sw_dn.ptr, kDnGs, d_out.ptr, kM, kK, kFfn, kSm,
                          sk_dn > 0U ? d_sk.ptr : nullptr, sk_dn, stream.get()),
                      WARP_OK);
        };

        d_gu.fill_sentinel(kSentinelByte, stream.get());
        d_act.fill_sentinel(kSentinelByte, stream.get());
        d_out.fill_sentinel(kSentinelByte, stream.get());
        d_sk.fill_sentinel(kSentinelByte, stream.get());
        ASSERT_NO_FATAL_FAILURE(run_w4a16_chain());
        ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
        const auto eager_out = d_out.download();

        ScopedCudaGraph graph;
        ASSERT_EQ(cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeThreadLocal),
                  cudaSuccess);
        ASSERT_NO_FATAL_FAILURE(run_w4a16_chain());
        ASSERT_EQ(cudaStreamEndCapture(stream.get(), &graph.handle), cudaSuccess);
        ASSERT_NE(graph.handle, nullptr);

        ScopedCudaGraphExec graph_exec;
        ASSERT_EQ(cudaGraphInstantiate(&graph_exec.handle, graph.handle, 0ULL), cudaSuccess);
        d_gu.fill_sentinel(0x5A, stream.get());
        d_act.fill_sentinel(0x5A, stream.get());
        d_out.fill_sentinel(0x5A, stream.get());
        d_sk.fill_sentinel(0x5A, stream.get());
        ASSERT_EQ(cudaGraphLaunch(graph_exec.handle, stream.get()), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
        const auto graph_out = d_out.download();
        EXPECT_EQ(std::memcmp(graph_out.data(), eager_out.data(), d_out.bytes()), 0);
    }

    // -----------------------------------------------------------------
    // Chain 4: FP8 chain
    // rmsnorm_act_fp8_bf16 (dynamic) -> CublasLtExecutor FP8
    // -----------------------------------------------------------------
    {
        constexpr int64_t kM = 8LL;
        constexpr int64_t kN = 128LL;
        constexpr int64_t kK = 256LL;

        const auto h_x = make_rand_bf16(static_cast<size_t>(kM * kK), rng, 2.0F);
        const auto h_norm_w = make_rand_bf16(static_cast<size_t>(kK), rng, 0.4F);
        const Fp8MatrixHost w_fp8 = make_synthetic_fp8(kN, kK, rng);

        const DevBuf<__nv_bfloat16> d_x(h_x);
        const DevBuf<__nv_bfloat16> d_norm_w(h_norm_w);
        const DevBuf<uint8_t> d_w_fp8(w_fp8.codes);
        const DevBuf<float> d_sw_fp8(std::vector<float>{0.5F});
        DevBuf<uint8_t> d_a_fp8(static_cast<size_t>(kM * kK));
        DevBuf<float> d_sa_fp8(1U);
        DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(kM * kN));

        const CublasLtAlgoKey fp8_key{
            .precision = CublasLtPrecision::FP8,
            .n = static_cast<uint64_t>(kN),
            .k = static_cast<uint64_t>(kK),
            .regime = CublasLtRegime::Decode,
            .output_dtype = CublasLtOutputDtype::BF16,
            .output_layout = CublasLtOutputLayout::RowMajor,
            .pointer_mode = CublasLtPointerMode::Host,
        };
        ASSERT_EQ(executor.prepare_one(pipeline, {.key = fp8_key}, stream.get()), WARP_OK);

        const auto run_fp8_chain = [&]() {
            const PdlScope pdl;
            ASSERT_EQ(rmsnorm_act_fp8_bf16(d_x.ptr, d_norm_w.ptr, WarpElemDType::BF16, d_a_fp8.ptr,
                                           d_sa_fp8.ptr, kM, kK, kEps, d_amax_scratch.ptr,
                                           d_amax_scratch.bytes(), stream.get(), 1.0F),
                      WARP_OK);
            EXPECT_FALSE(pdl_thread_state().first_plain);
            const CublasLtOperands ops{
                .m = static_cast<uint64_t>(kM),
                .weight = d_w_fp8.raw_bytes(),
                .activation = d_a_fp8.raw_bytes(),
                .output = d_out.raw_bytes(),
                .weight_scales = d_sw_fp8.raw_bytes(),
                .activation_scales = d_sa_fp8.raw_bytes(),
            };
            ASSERT_EQ(executor.execute(pipeline, fp8_key, ops, stream.get()), WARP_OK);
            EXPECT_TRUE(pdl_thread_state().first_plain);
        };

        d_a_fp8.fill_sentinel(kSentinelByte, stream.get());
        d_sa_fp8.fill_sentinel(kSentinelByte, stream.get());
        d_out.fill_sentinel(kSentinelByte, stream.get());
        d_amax_scratch.fill_sentinel(kSentinelByte, stream.get());
        ASSERT_NO_FATAL_FAILURE(run_fp8_chain());
        ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
        const auto eager_out = d_out.download();

        ScopedCudaGraph graph;
        ASSERT_EQ(cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeThreadLocal),
                  cudaSuccess);
        ASSERT_NO_FATAL_FAILURE(run_fp8_chain());
        ASSERT_EQ(cudaStreamEndCapture(stream.get(), &graph.handle), cudaSuccess);
        ASSERT_NE(graph.handle, nullptr);

        ScopedCudaGraphExec graph_exec;
        ASSERT_EQ(cudaGraphInstantiate(&graph_exec.handle, graph.handle, 0ULL), cudaSuccess);
        d_a_fp8.fill_sentinel(0x5A, stream.get());
        d_sa_fp8.fill_sentinel(0x5A, stream.get());
        d_out.fill_sentinel(0x5A, stream.get());
        d_amax_scratch.fill_sentinel(0x5A, stream.get());
        ASSERT_EQ(cudaGraphLaunch(graph_exec.handle, stream.get()), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
        const auto graph_out = d_out.download();
        EXPECT_EQ(std::memcmp(graph_out.data(), eager_out.data(), d_out.bytes()), 0);
    }
}

// =========================================================================
// 9. Negative Launcher Matrix (WARP_ERR_INVALID_ARG, Zero Launch, Sentinels)
// =========================================================================
TEST(Nvfp4KernelsGpuTest, NegativeLauncherMatrixSentinelUntouched) {
    ScopedCudaStream stream;
    ASSERT_EQ(stream.create_non_blocking(), cudaSuccess);
    const cudaStream_t st = stream.get();

    const float kNan = std::numeric_limits<float>::quiet_NaN();
    const float kInf = std::numeric_limits<float>::infinity();
    constexpr int64_t kOverI32 = static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1LL;

    const DevBuf<uint8_t> d_in(16384U);
    const DevBuf<uint8_t> d_w(16384U);
    const DevBuf<uint8_t> d_s1(16384U);
    const DevBuf<uint8_t> d_s2(16384U);
    const DevBuf<uint8_t> d_out1(16384U);
    const DevBuf<uint8_t> d_out2(16384U);
    const DevBuf<uint8_t> d_sc(kActAmaxScratchBytes + 16384U);
    const DevBuf<uint8_t> d_al(256U);
    const DevBuf<uint8_t> d_gs(256U);

    d_out1.fill_sentinel(kSentinelByte);
    d_out2.fill_sentinel(kSentinelByte);
    d_sc.fill_sentinel(kSentinelByte);
    d_al.fill_sentinel(kSentinelByte);
    d_gs.fill_sentinel(kSentinelByte);

    const auto* a_c = d_in.ptr;
    const auto* a_s = d_s1.ptr;
    const auto* w_c = d_w.ptr;
    const auto* w_s = d_s2.ptr;
    const auto* x_bf16 = reinterpret_cast<const __nv_bfloat16*>(d_in.ptr);
    const auto* x_f32 = reinterpret_cast<const float*>(d_in.ptr);
    const auto* norm_w = static_cast<const void*>(d_w.ptr);
    auto* out_bf16 = reinterpret_cast<__nv_bfloat16*>(d_out1.ptr);
    auto* out_c = d_out1.ptr;
    auto* out_s = d_out2.ptr;
    auto* sc = static_cast<void*>(d_sc.ptr);
    const auto* alpha_in = reinterpret_cast<const float*>(d_s1.ptr);
    auto* out_gs = reinterpret_cast<float*>(d_gs.ptr);
    auto* out_al = reinterpret_cast<float*>(d_al.ptr);

    // Prepare guards
    EXPECT_EQ(nvfp4_w4a16_window_prepare(0LL), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(nvfp4_w4a16_window_prepare(-4LL), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(fp8_w8a16_window_prepare(0LL), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(fp8_w8a16_window_prepare(-4LL), WARP_ERR_INVALID_ARG);

    // 1. nvfp4_gate_up_swiglu_bf16
    EXPECT_EQ(nvfp4_gate_up_swiglu_bf16(nullptr, a_s, w_c, w_s, alpha_in, out_bf16, 4, 128, 64, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(nvfp4_gate_up_swiglu_bf16(a_c, nullptr, w_c, w_s, alpha_in, out_bf16, 4, 128, 64, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(nvfp4_gate_up_swiglu_bf16(a_c, a_s, nullptr, w_s, alpha_in, out_bf16, 4, 128, 64, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(nvfp4_gate_up_swiglu_bf16(a_c, a_s, w_c, nullptr, alpha_in, out_bf16, 4, 128, 64, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(nvfp4_gate_up_swiglu_bf16(a_c, a_s, w_c, w_s, nullptr, out_bf16, 4, 128, 64, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(nvfp4_gate_up_swiglu_bf16(a_c, a_s, w_c, w_s, alpha_in, nullptr, 4, 128, 64, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(nvfp4_gate_up_swiglu_bf16(a_c, a_s, w_c, w_s, alpha_in, out_bf16, 0, 128, 64, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(nvfp4_gate_up_swiglu_bf16(a_c, a_s, w_c, w_s, alpha_in, out_bf16, -1, 128, 64, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(nvfp4_gate_up_swiglu_bf16(a_c, a_s, w_c, w_s, alpha_in, out_bf16, 4, 64, 64, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(nvfp4_gate_up_swiglu_bf16(a_c, a_s, w_c, w_s, alpha_in, out_bf16, 4, 128, 32, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(
        nvfp4_gate_up_swiglu_bf16(a_c + 128, a_s, w_c, w_s, alpha_in, out_bf16, 4, 128, 64, st),
        WARP_ERR_INVALID_ARG);
    EXPECT_EQ(
        nvfp4_gate_up_swiglu_bf16(a_c, a_s + 16, w_c, w_s, alpha_in, out_bf16, 4, 128, 64, st),
        WARP_ERR_INVALID_ARG);
    EXPECT_EQ(
        nvfp4_gate_up_swiglu_bf16(a_c, a_s, w_c + 128, w_s, alpha_in, out_bf16, 4, 128, 64, st),
        WARP_ERR_INVALID_ARG);
    EXPECT_EQ(
        nvfp4_gate_up_swiglu_bf16(a_c, a_s, w_c, w_s + 128, alpha_in, out_bf16, 4, 128, 64, st),
        WARP_ERR_INVALID_ARG);
    EXPECT_EQ(nvfp4_gate_up_swiglu_bf16(a_c, a_s, w_c, w_s,
                                        reinterpret_cast<const float*>(d_s1.ptr + 2), out_bf16, 4,
                                        128, 64, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(nvfp4_gate_up_swiglu_bf16(a_c, a_s, w_c, w_s, alpha_in,
                                        reinterpret_cast<__nv_bfloat16*>(d_out1.ptr + 2), 4, 128,
                                        64, st),
              WARP_ERR_INVALID_ARG);

    // 2. nvfp4_gate_up_swiglu_nvfp4
    EXPECT_EQ(nvfp4_gate_up_swiglu_nvfp4(a_c, a_s, w_c, w_s, alpha_in, nullptr, out_s, out_gs,
                                         out_al, 1.0F, 1.0F, 4, 128, 64, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(nvfp4_gate_up_swiglu_nvfp4(a_c, a_s, w_c, w_s, alpha_in, out_c, nullptr, out_gs,
                                         out_al, 1.0F, 1.0F, 4, 128, 64, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(nvfp4_gate_up_swiglu_nvfp4(a_c, a_s, w_c, w_s, alpha_in, out_c + 128, out_s, out_gs,
                                         out_al, 1.0F, 1.0F, 4, 128, 64, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(nvfp4_gate_up_swiglu_nvfp4(a_c, a_s, w_c, w_s, alpha_in, out_c, out_s + 16, out_gs,
                                         out_al, 1.0F, 1.0F, 4, 128, 64, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(nvfp4_gate_up_swiglu_nvfp4(a_c, a_s, w_c, w_s, alpha_in, out_c, out_s,
                                         reinterpret_cast<float*>(d_gs.ptr + 2), out_al, 1.0F, 1.0F,
                                         4, 128, 64, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(nvfp4_gate_up_swiglu_nvfp4(a_c, a_s, w_c, w_s, alpha_in, out_c, out_s, out_gs,
                                         reinterpret_cast<float*>(d_al.ptr + 2), 1.0F, 1.0F, 4, 128,
                                         64, st),
              WARP_ERR_INVALID_ARG);
    for (const float bad : {0.0F, -1.0F, kNan, kInf, -kInf}) {
        EXPECT_EQ(nvfp4_gate_up_swiglu_nvfp4(a_c, a_s, w_c, w_s, alpha_in, out_c, out_s, out_gs,
                                             out_al, 1.0F, bad, 4, 128, 64, st),
                  WARP_ERR_INVALID_ARG);
        EXPECT_EQ(nvfp4_gate_up_swiglu_nvfp4(a_c, a_s, w_c, w_s, alpha_in, out_c, out_s, out_gs,
                                             out_al, bad, 1.0F, 4, 128, 64, st),
                  WARP_ERR_INVALID_ARG);
    }

    // 3. nvfp4_w4a16_window_gemm_bf16
    EXPECT_EQ(nvfp4_w4a16_window_gemm_bf16(nullptr, w_c, w_s, 1.0F, out_bf16, 4, 128, 64, 4,
                                           nullptr, 0U, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(nvfp4_w4a16_window_gemm_bf16(x_bf16, nullptr, w_s, 1.0F, out_bf16, 4, 128, 64, 4,
                                           nullptr, 0U, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(nvfp4_w4a16_window_gemm_bf16(x_bf16, w_c, nullptr, 1.0F, out_bf16, 4, 128, 64, 4,
                                           nullptr, 0U, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(nvfp4_w4a16_window_gemm_bf16(x_bf16, w_c, w_s, 1.0F, nullptr, 4, 128, 64, 4, nullptr,
                                           0U, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(nvfp4_w4a16_window_gemm_bf16(x_bf16, w_c, w_s, 1.0F, out_bf16, 0, 128, 64, 4, nullptr,
                                           0U, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(nvfp4_w4a16_window_gemm_bf16(x_bf16, w_c, w_s, 1.0F, out_bf16, 4, 64, 64, 4, nullptr,
                                           0U, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(nvfp4_w4a16_window_gemm_bf16(x_bf16, w_c, w_s, 1.0F, out_bf16, 4, 128, 32, 4, nullptr,
                                           0U, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(nvfp4_w4a16_window_gemm_bf16(x_bf16, w_c, w_s, 1.0F, out_bf16, 4, 128, 64, 0, nullptr,
                                           0U, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(nvfp4_w4a16_window_gemm_bf16(reinterpret_cast<const __nv_bfloat16*>(d_in.ptr + 8),
                                           w_c, w_s, 1.0F, out_bf16, 4, 128, 64, 4, nullptr, 0U,
                                           st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(nvfp4_w4a16_window_gemm_bf16(x_bf16, w_c + 8, w_s, 1.0F, out_bf16, 4, 128, 64, 4,
                                           nullptr, 0U, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(nvfp4_w4a16_window_gemm_bf16(x_bf16, w_c, w_s + 8, 1.0F, out_bf16, 4, 128, 64, 4,
                                           nullptr, 0U, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(nvfp4_w4a16_window_gemm_bf16(x_bf16, w_c, w_s, 1.0F,
                                           reinterpret_cast<__nv_bfloat16*>(d_out1.ptr + 1), 4, 128,
                                           64, 4, nullptr, 0U, st),
              WARP_ERR_INVALID_ARG);
    for (const float bad : {0.0F, -1.0F, kNan, kInf}) {
        EXPECT_EQ(nvfp4_w4a16_window_gemm_bf16(x_bf16, w_c, w_s, bad, out_bf16, 4, 128, 64, 4,
                                               nullptr, 0U, st),
                  WARP_ERR_INVALID_ARG);
    }
    // Split-K scratch guards for (m=4, n=256, k=2560, sm=36)
    const size_t nv4_req_sk = nvfp4_w4a16_scratch_bytes(4, 256, 2560, 36);
    ASSERT_GT(nv4_req_sk, 0U);
    EXPECT_EQ(nvfp4_w4a16_window_gemm_bf16(x_bf16, w_c, w_s, 1.0F, out_bf16, 4, 256, 2560, 36,
                                           nullptr, nv4_req_sk, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(nvfp4_w4a16_window_gemm_bf16(x_bf16, w_c, w_s, 1.0F, out_bf16, 4, 256, 2560, 36, sc,
                                           nv4_req_sk - 1U, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(nvfp4_w4a16_window_gemm_bf16(x_bf16, w_c, w_s, 1.0F, out_bf16, 4, 256, 2560, 36,
                                           static_cast<void*>(d_sc.ptr + 8), nv4_req_sk, st),
              WARP_ERR_INVALID_ARG);

    // 4. fp8_w8a16_window_gemm_bf16
    EXPECT_EQ(
        fp8_w8a16_window_gemm_bf16(nullptr, w_c, 1.0F, out_bf16, 4, 64, 16, 4, nullptr, 0U, st),
        WARP_ERR_INVALID_ARG);
    EXPECT_EQ(
        fp8_w8a16_window_gemm_bf16(x_bf16, nullptr, 1.0F, out_bf16, 4, 64, 16, 4, nullptr, 0U, st),
        WARP_ERR_INVALID_ARG);
    EXPECT_EQ(fp8_w8a16_window_gemm_bf16(x_bf16, w_c, 1.0F, nullptr, 4, 64, 16, 4, nullptr, 0U, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(
        fp8_w8a16_window_gemm_bf16(x_bf16, w_c, 1.0F, out_bf16, 0, 64, 16, 4, nullptr, 0U, st),
        WARP_ERR_INVALID_ARG);
    EXPECT_EQ(
        fp8_w8a16_window_gemm_bf16(x_bf16, w_c, 1.0F, out_bf16, 4, 32, 16, 4, nullptr, 0U, st),
        WARP_ERR_INVALID_ARG);
    EXPECT_EQ(fp8_w8a16_window_gemm_bf16(x_bf16, w_c, 1.0F, out_bf16, 4, 64, 8, 4, nullptr, 0U, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(
        fp8_w8a16_window_gemm_bf16(x_bf16, w_c, 1.0F, out_bf16, 4, 64, 16, 0, nullptr, 0U, st),
        WARP_ERR_INVALID_ARG);
    EXPECT_EQ(fp8_w8a16_window_gemm_bf16(reinterpret_cast<const __nv_bfloat16*>(d_in.ptr + 8), w_c,
                                         1.0F, out_bf16, 4, 64, 16, 4, nullptr, 0U, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(
        fp8_w8a16_window_gemm_bf16(x_bf16, w_c + 8, 1.0F, out_bf16, 4, 64, 16, 4, nullptr, 0U, st),
        WARP_ERR_INVALID_ARG);
    EXPECT_EQ(fp8_w8a16_window_gemm_bf16(x_bf16, w_c, 1.0F,
                                         reinterpret_cast<__nv_bfloat16*>(d_out1.ptr + 1), 4, 64,
                                         16, 4, nullptr, 0U, st),
              WARP_ERR_INVALID_ARG);
    for (const float bad : {0.0F, -1.0F, kNan, kInf}) {
        EXPECT_EQ(
            fp8_w8a16_window_gemm_bf16(x_bf16, w_c, bad, out_bf16, 4, 64, 16, 4, nullptr, 0U, st),
            WARP_ERR_INVALID_ARG);
    }
    const size_t fp8_req_sk = fp8_w8a16_scratch_bytes(1, 1024, 2560, 36);
    ASSERT_GT(fp8_req_sk, 0U);
    EXPECT_EQ(fp8_w8a16_window_gemm_bf16(x_bf16, w_c, 1.0F, out_bf16, 1, 1024, 2560, 36, nullptr,
                                         fp8_req_sk, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(fp8_w8a16_window_gemm_bf16(x_bf16, w_c, 1.0F, out_bf16, 1, 1024, 2560, 36, sc,
                                         fp8_req_sk - 1U, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(fp8_w8a16_window_gemm_bf16(x_bf16, w_c, 1.0F, out_bf16, 1, 1024, 2560, 36,
                                         static_cast<void*>(d_sc.ptr + 8), fp8_req_sk, st),
              WARP_ERR_INVALID_ARG);

    // 5. rmsnorm_act_fp8_{bf16,f32}
    EXPECT_EQ(rmsnorm_act_fp8_bf16(nullptr, norm_w, WarpElemDType::BF16, out_c, out_gs, 2, 64,
                                   1e-6F, sc, kActAmaxScratchBytes, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_act_fp8_bf16(x_bf16, norm_w, WarpElemDType::BF16, nullptr, out_gs, 2, 64,
                                   1e-6F, sc, kActAmaxScratchBytes, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_act_fp8_bf16(x_bf16, norm_w, WarpElemDType::BF16, out_c, nullptr, 2, 64,
                                   1e-6F, sc, kActAmaxScratchBytes, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_act_fp8_bf16(x_bf16, norm_w, WarpElemDType::F32, out_c, out_gs, 2, 64, 1e-6F,
                                   sc, kActAmaxScratchBytes, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_act_fp8_bf16(x_bf16, norm_w, WarpElemDType::BF16, out_c, out_gs, 0, 64, 1e-6F,
                                   sc, kActAmaxScratchBytes, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_act_fp8_bf16(x_bf16, norm_w, WarpElemDType::BF16, out_c, out_gs, kOverI32, 64,
                                   1e-6F, sc, kActAmaxScratchBytes, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_act_fp8_bf16(x_bf16, norm_w, WarpElemDType::BF16, out_c,
                                   reinterpret_cast<float*>(d_gs.ptr + 2), 2, 64, 1e-6F, sc,
                                   kActAmaxScratchBytes, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_act_fp8_bf16(x_bf16, norm_w, WarpElemDType::BF16, out_c, out_gs, 2, 64, 1e-6F,
                                   nullptr, kActAmaxScratchBytes, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_act_fp8_bf16(x_bf16, norm_w, WarpElemDType::BF16, out_c, out_gs, 2, 64, 1e-6F,
                                   sc, kActAmaxScratchBytes - 1U, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_act_fp8_bf16(x_bf16, norm_w, WarpElemDType::BF16, out_c, out_gs, 2, 64, 1e-6F,
                                   static_cast<void*>(d_sc.ptr + 2), kActAmaxScratchBytes, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_act_fp8_f32(x_f32, norm_w, WarpElemDType::BF16, out_c, out_gs, 2, 64, -1e-6F,
                                  sc, kActAmaxScratchBytes, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_act_fp8_f32(x_f32, norm_w, WarpElemDType::BF16, out_c, out_gs, 2, 64, 1e-6F,
                                  sc, kActAmaxScratchBytes, st, kNan, 0.0F),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_act_fp8_f32(x_f32, norm_w, WarpElemDType::BF16, out_c, out_gs, 2, 64, 1e-6F,
                                  sc, kActAmaxScratchBytes, st, 0.0F, -1.0F),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_act_fp8_f32(nullptr, norm_w, WarpElemDType::BF16, out_c, out_gs, 2, 64, 1e-6F,
                                  sc, kActAmaxScratchBytes, st),
              WARP_ERR_INVALID_ARG);

    // 6. rmsnorm_act_nvfp4_g16_{bf16,f32}
    EXPECT_EQ(rmsnorm_act_nvfp4_g16_bf16(nullptr, norm_w, WarpElemDType::BF16, out_c, out_s, out_gs,
                                         out_al, 1.0F, 2, 64, 1e-6F, sc, kActAmaxScratchBytes, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_act_nvfp4_g16_bf16(x_bf16, norm_w, WarpElemDType::BF16, nullptr, out_s,
                                         out_gs, out_al, 1.0F, 2, 64, 1e-6F, sc,
                                         kActAmaxScratchBytes, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_act_nvfp4_g16_bf16(x_bf16, norm_w, WarpElemDType::BF16, out_c, nullptr,
                                         out_gs, out_al, 1.0F, 2, 64, 1e-6F, sc,
                                         kActAmaxScratchBytes, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_act_nvfp4_g16_bf16(x_bf16, norm_w, WarpElemDType::BF16, out_c, out_s, out_gs,
                                         out_al, 1.0F, 2, 48, 1e-6F, sc, kActAmaxScratchBytes, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_act_nvfp4_g16_bf16(x_bf16, norm_w, WarpElemDType::F32, out_c, out_s, out_gs,
                                         out_al, 1.0F, 2, 64, 1e-6F, sc, kActAmaxScratchBytes, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_act_nvfp4_g16_bf16(reinterpret_cast<const __nv_bfloat16*>(d_in.ptr + 8),
                                         norm_w, WarpElemDType::BF16, out_c, out_s, out_gs, out_al,
                                         1.0F, 2, 64, 1e-6F, sc, kActAmaxScratchBytes, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_act_nvfp4_g16_bf16(x_bf16, static_cast<const void*>(d_w.ptr + 8),
                                         WarpElemDType::BF16, out_c, out_s, out_gs, out_al, 1.0F, 2,
                                         64, 1e-6F, sc, kActAmaxScratchBytes, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_act_nvfp4_g16_bf16(x_bf16, norm_w, WarpElemDType::BF16, out_c + 128, out_s,
                                         out_gs, out_al, 1.0F, 2, 64, 1e-6F, sc,
                                         kActAmaxScratchBytes, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_act_nvfp4_g16_bf16(x_bf16, norm_w, WarpElemDType::BF16, out_c, out_s + 16,
                                         out_gs, out_al, 1.0F, 2, 64, 1e-6F, sc,
                                         kActAmaxScratchBytes, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_act_nvfp4_g16_bf16(x_bf16, norm_w, WarpElemDType::BF16, out_c, out_s,
                                         reinterpret_cast<float*>(d_gs.ptr + 2), out_al, 1.0F, 2,
                                         64, 1e-6F, sc, kActAmaxScratchBytes, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_act_nvfp4_g16_bf16(x_bf16, norm_w, WarpElemDType::BF16, out_c, out_s, out_gs,
                                         reinterpret_cast<float*>(d_al.ptr + 2), 1.0F, 2, 64, 1e-6F,
                                         sc, kActAmaxScratchBytes, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_act_nvfp4_g16_bf16(
                  x_bf16, norm_w, WarpElemDType::BF16, out_c, out_s, out_gs, out_al, 1.0F, 2, 64,
                  1e-6F, static_cast<void*>(d_sc.ptr + 8), kActAmaxScratchBytes, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_act_nvfp4_g16_bf16(x_bf16, norm_w, WarpElemDType::BF16, out_c, out_s, out_gs,
                                         out_al, 1.0F, 2, 64, 1e-6F, nullptr, kActAmaxScratchBytes,
                                         st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_act_nvfp4_g16_bf16(x_bf16, norm_w, WarpElemDType::BF16, out_c, out_s, out_gs,
                                         out_al, 1.0F, 2, 64, 1e-6F, sc, kActAmaxScratchBytes - 1U,
                                         st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_act_nvfp4_g16_f32(x_f32, norm_w, WarpElemDType::BF16, out_c, out_s, out_gs,
                                        out_al, 0.0F, 2, 64, 1e-6F, sc, kActAmaxScratchBytes, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_act_nvfp4_g16_f32(x_f32, norm_w, WarpElemDType::BF16, out_c, out_s, out_gs,
                                        out_al, kNan, 2, 64, 1e-6F, sc, kActAmaxScratchBytes, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_act_nvfp4_g16_f32(x_f32, norm_w, WarpElemDType::BF16, out_c, out_s, out_gs,
                                        out_al, 1.0F, 2, 64, 1e-6F, sc, kActAmaxScratchBytes, st,
                                        0.0F, -1.0F),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_act_nvfp4_g16_f32(x_f32, norm_w, WarpElemDType::BF16, out_c, out_s, out_gs,
                                        out_al, 1.0F, 2, 64, kInf, sc, kActAmaxScratchBytes, st),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(rmsnorm_act_nvfp4_g16_f32(nullptr, norm_w, WarpElemDType::BF16, out_c, out_s, out_gs,
                                        out_al, 1.0F, 2, 64, 1e-6F, sc, kActAmaxScratchBytes, st),
              WARP_ERR_INVALID_ARG);

    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(st), cudaSuccess);
    expect_all_sentinel(d_out1);
    expect_all_sentinel(d_out2);
    expect_all_sentinel(d_sc);
    expect_all_sentinel(d_al);
    expect_all_sentinel(d_gs);
}

} // namespace
} // namespace warp::kernels
