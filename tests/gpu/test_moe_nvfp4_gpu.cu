#include "l2_flush.hpp"
#include "vmm_test_helpers.cuh"
#include "warp/kernels/moe_gemm.hpp"
#include "warp/kernels/moe_nvfp4_gemm.hpp"
#include "warp/moe_layout.hpp"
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
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <utility>
#include <vector>

namespace warp::kernels {
namespace {

constexpr int kSentinelByte = 0xA5;
constexpr int kScaleSentinelByte = 0x7F; // Illegal UE4M3 sentinel (catches missed writes)
constexpr int32_t kDefaultBlockM = 64;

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
};

struct ScopedStream {
    cudaStream_t handle = nullptr;
    ScopedStream() {
        EXPECT_EQ(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking), cudaSuccess);
    }
    ~ScopedStream() {
        if (handle != nullptr) {
            (void)cudaStreamDestroy(handle);
        }
    }
    ScopedStream(const ScopedStream&) = delete;
    ScopedStream& operator=(const ScopedStream&) = delete;
};

struct ScopedEvent {
    cudaEvent_t handle = nullptr;
    ScopedEvent() { EXPECT_EQ(cudaEventCreate(&handle), cudaSuccess); }
    ~ScopedEvent() {
        if (handle != nullptr) {
            (void)cudaEventDestroy(handle);
        }
    }
    ScopedEvent(const ScopedEvent&) = delete;
    ScopedEvent& operator=(const ScopedEvent&) = delete;
};

struct ScopedGraph {
    cudaGraph_t handle = nullptr;
    ~ScopedGraph() {
        if (handle != nullptr) {
            (void)cudaGraphDestroy(handle);
        }
    }
    ScopedGraph() = default;
    ScopedGraph(const ScopedGraph&) = delete;
    ScopedGraph& operator=(const ScopedGraph&) = delete;
};

struct ScopedGraphExec {
    cudaGraphExec_t handle = nullptr;
    ~ScopedGraphExec() {
        if (handle != nullptr) {
            (void)cudaGraphExecDestroy(handle);
        }
    }
    ScopedGraphExec() = default;
    ScopedGraphExec(const ScopedGraphExec&) = delete;
    ScopedGraphExec& operator=(const ScopedGraphExec&) = delete;
};

template <typename T> void expect_all_sentinel(const DevBuf<T>& buf, int byte_val = kSentinelByte) {
    const auto data = buf.download();
    const std::vector<std::byte> expected(buf.bytes(), static_cast<std::byte>(byte_val));
    EXPECT_EQ(std::memcmp(data.data(), expected.data(), expected.size()), 0);
}

[[nodiscard]] int query_sm_count() noexcept {
    int sm_count = 0;
    EXPECT_EQ(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0), cudaSuccess);
    return sm_count;
}

[[nodiscard]] double query_fp4_peak_tops() noexcept {
    int sm_count = 0;
    int clk_khz = 0;
    EXPECT_EQ(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0), cudaSuccess);
    EXPECT_EQ(cudaDeviceGetAttribute(&clk_khz, cudaDevAttrClockRate, 0), cudaSuccess);
    // Blackwell sm_120 dense FP4 tensor throughput: 4096 ops / SM / clock.
    const double clk_ghz = static_cast<double>(clk_khz) * 1.0e-6;
    return static_cast<double>(sm_count) * clk_ghz * 4.096;
}

[[nodiscard]] uint32_t xorshift32(uint32_t& s) noexcept {
    s ^= s << 13U;
    s ^= s >> 17U;
    s ^= s << 5U;
    return s;
}

[[nodiscard]] float rand_sym(uint32_t& rng, float scale) noexcept {
    const float u = static_cast<float>(xorshift32(rng) & 0x00FFFFFFU) / 16777216.0F;
    return ((2.0F * u) - 1.0F) * scale;
}

[[nodiscard]] float rand_range(uint32_t& rng, float lo, float hi) noexcept {
    const float u = static_cast<float>(xorshift32(rng) & 0x00FFFFFFU) / 16777216.0F;
    return lo + ((hi - lo) * u);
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

[[nodiscard]] double gelu_pytorch_tanh_f64(double g) noexcept {
    constexpr double kSqrt2OverPi = 0.79788456080286535587989211986876;
    constexpr double kCubic = 0.044715;
    const double inner = kSqrt2OverPi * (g + (kCubic * g * g * g));
    return 0.5 * g * (1.0 + std::tanh(inner));
}

[[nodiscard]] double apply_act_f64(MoeActivation act, double g, double u) noexcept {
    return (act == MoeActivation::SwiGlu) ? (silu_f64(g) * u) : (gelu_pytorch_tanh_f64(g) * u);
}

[[nodiscard]] double decode_e2m1_f64(uint8_t nib) noexcept {
    constexpr std::array<double, 8U> kMag = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    const double mag = kMag[nib & 0x07U];
    return ((nib & 0x08U) != 0U) ? -mag : mag;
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

[[nodiscard]] double compute_cosine_f64(const std::vector<double>& ref,
                                        const std::vector<double>& got) noexcept {
    double dot = 0.0;
    double n_ref = 0.0;
    double n_got = 0.0;
    for (size_t i = 0U; i < ref.size(); ++i) {
        dot += ref[i] * got[i];
        n_ref += ref[i] * ref[i];
        n_got += got[i] * got[i];
    }
    if (n_ref == 0.0 && n_got == 0.0) {
        return 1.0;
    }
    if (n_ref == 0.0 || n_got == 0.0) {
        return 0.0;
    }
    return dot / (std::sqrt(n_ref) * std::sqrt(n_got));
}

[[nodiscard]] std::vector<__nv_bfloat16> make_rand_bf16(size_t n, uint32_t& rng, float scale) {
    std::vector<__nv_bfloat16> out(n);
    for (__nv_bfloat16& v : out) {
        v = __float2bfloat16_rn(rand_sym(rng, scale));
    }
    return out;
}

// Synthetic packed NVFP4_PLANES experts stored in exact MoeExpertBlobLayout with distinct
// per-expert FP32 global scales {s_gate[e], s_up[e], s_down[e]} and valid UE4M3 <= 0x7E.
struct SyntheticNvfp4Experts {
    MoeExpertBlobLayout layout{};
    std::vector<uint8_t> host_blobs;
    std::vector<float> host_scales; // [E * 3]: {s_gate, s_up, s_down}

    [[nodiscard]] const uint8_t* expert_blob(int32_t e) const noexcept {
        return host_blobs.data() +
               (static_cast<size_t>(e) * static_cast<size_t>(layout.blob_stride_bytes));
    }

    [[nodiscard]] float s_gate(int32_t e) const noexcept {
        return host_scales[static_cast<size_t>((e * 3) + 0)];
    }
    [[nodiscard]] float s_up(int32_t e) const noexcept {
        return host_scales[static_cast<size_t>((e * 3) + 1)];
    }
    [[nodiscard]] float s_down(int32_t e) const noexcept {
        return host_scales[static_cast<size_t>((e * 3) + 2)];
    }
};

void fill_packed_nvfp4_plane(uint8_t* codes_dst, uint8_t* scales_dst, uint64_t rows, uint64_t cols,
                             uint32_t& rng, bool include_zero_blocks) {
    const uint64_t code_bytes = rows * (cols / 2ULL);
    auto* codes_u32 = reinterpret_cast<uint32_t*>(codes_dst);
    const size_t n_words = static_cast<size_t>(code_bytes / 4ULL);
    for (size_t i = 0U; i < n_words; ++i) {
        codes_u32[i] = xorshift32(rng);
    }

    const uint64_t scale_bytes = warp::warp_nvfp4_scale_bytes(rows, cols);
    std::memset(scales_dst, kNvfp4ScalePad, static_cast<size_t>(scale_bytes));
    const uint64_t k_groups = cols / static_cast<uint64_t>(kNvfp4GroupSize);
    for (uint64_t r = 0ULL; r < rows; ++r) {
        for (uint64_t kg = 0ULL; kg < k_groups; ++kg) {
            const bool zero_blk =
                include_zero_blocks && ((((r * 13ULL) + (kg * 7ULL)) % 23ULL) == 0ULL);
            // Valid UE4M3 in [0x24, 0x38] -> [0.1875, 1.0]; 0x00 for zero blocks.
            const uint8_t sc =
                zero_blk ? kNvfp4ScalePad : static_cast<uint8_t>(0x24U + (xorshift32(rng) % 21U));
            scales_dst[warp::warp_nvfp4_scale_index(r, kg, cols)] = sc;
            if (zero_blk) {
                std::memset(codes_dst + (r * (cols / 2ULL)) + (kg * 8ULL), 0, 8U);
            }
        }
    }
}

[[nodiscard]] SyntheticNvfp4Experts make_synthetic_experts(int32_t num_experts, int32_t top_k,
                                                           int64_t hidden_size,
                                                           int64_t intermediate_size, uint32_t& rng,
                                                           bool include_zero_blocks = true) {
    auto lay_res = warp::compute_moe_blob_layout(warp::MoeBlobLayoutSpec{
        .codec = WarpCodec::NVFP4_PLANES,
        .activation = MoeActivation::SwiGlu,
        .router_policy = MoeRouterPolicy::SoftmaxTopK,
        .num_layers = 1U,
        .num_experts = static_cast<uint32_t>(num_experts),
        .top_k = static_cast<uint32_t>(top_k),
        .hidden_size = static_cast<uint32_t>(hidden_size),
        .intermediate_size = static_cast<uint32_t>(intermediate_size),
        .norm_topk_prob = true,
    });
    EXPECT_TRUE(lay_res.ok()) << lay_res.error;

    SyntheticNvfp4Experts out;
    out.layout = *lay_res.value;
    out.host_blobs.assign(static_cast<size_t>(out.layout.total_experts_bytes), 0U);
    out.host_scales.resize(static_cast<size_t>(num_experts) * 3U);

    // Distinct, widely-separated per-expert FP32 scale ranges so conflating {s_gate, s_up, s_down}
    // or across experts fails numerical parity immediately.
    const float h_norm = 1.0F / std::sqrt(static_cast<float>(hidden_size));
    const float i_norm = 1.0F / std::sqrt(static_cast<float>(intermediate_size));

    for (int32_t e = 0; e < num_experts; ++e) {
        uint8_t* blob = out.host_blobs.data() + (static_cast<size_t>(e) *
                                                 static_cast<size_t>(out.layout.blob_stride_bytes));
        fill_packed_nvfp4_plane(blob + out.layout.planes.gate_codes_offset,
                                blob + out.layout.planes.gate_scales_offset,
                                static_cast<uint64_t>(intermediate_size),
                                static_cast<uint64_t>(hidden_size), rng, include_zero_blocks);
        fill_packed_nvfp4_plane(blob + out.layout.planes.up_codes_offset,
                                blob + out.layout.planes.up_scales_offset,
                                static_cast<uint64_t>(intermediate_size),
                                static_cast<uint64_t>(hidden_size), rng, include_zero_blocks);
        fill_packed_nvfp4_plane(blob + out.layout.planes.down_codes_offset,
                                blob + out.layout.planes.down_scales_offset,
                                static_cast<uint64_t>(hidden_size),
                                static_cast<uint64_t>(intermediate_size), rng, include_zero_blocks);

        out.host_scales[static_cast<size_t>((e * 3) + 0)] =
            rand_range(rng, 1.5F * h_norm, 3.5F * h_norm);
        out.host_scales[static_cast<size_t>((e * 3) + 1)] =
            rand_range(rng, 6.0F * h_norm, 14.0F * h_norm);
        out.host_scales[static_cast<size_t>((e * 3) + 2)] =
            rand_range(rng, 0.4F * i_norm, 1.4F * i_norm);
    }
    return out;
}

[[nodiscard]] std::vector<double> dequantize_plane_f64(const uint8_t* codes, const uint8_t* scales,
                                                       double global_scale, int64_t rows,
                                                       int64_t cols) {
    const auto u_rows = static_cast<uint64_t>(rows);
    const auto u_cols = static_cast<uint64_t>(cols);
    const uint64_t k_groups = u_cols / static_cast<uint64_t>(kNvfp4GroupSize);
    std::vector<double> out(static_cast<size_t>(u_rows * u_cols), 0.0);
    for (uint64_t r = 0ULL; r < u_rows; ++r) {
        for (uint64_t kg = 0ULL; kg < k_groups; ++kg) {
            const uint8_t sc = scales[warp::warp_nvfp4_scale_index(r, kg, u_cols)];
            const double scale = decode_e4m3_f64(sc) * global_scale;
            const size_t c_base = static_cast<size_t>((r * (u_cols / 2ULL)) + (kg * 8ULL));
            const size_t d_base = static_cast<size_t>((r * u_cols) + (kg * 16ULL));
            for (size_t b = 0U; b < 8U; ++b) {
                const uint8_t packed = codes[c_base + b];
                out[d_base + (2U * b)] = decode_e2m1_f64(packed & 0x0FU) * scale;
                out[d_base + (2U * b) + 1U] = decode_e2m1_f64((packed >> 4U) & 0x0FU) * scale;
            }
        }
    }
    return out;
}

[[nodiscard]] std::vector<double> quantize_dequant_vec_nvfp4_f64(const std::vector<double>& x,
                                                                 double s_global) {
    std::vector<double> out(x.size(), 0.0);
    const size_t groups = x.size() / static_cast<size_t>(kNvfp4GroupSize);
    for (size_t g = 0U; g < groups; ++g) {
        const size_t base = g * static_cast<size_t>(kNvfp4GroupSize);
        double amax = 0.0;
        for (size_t j = 0U; j < 16U; ++j) {
            amax = std::max(amax, std::fabs(x[base + j]));
        }
        if (amax == 0.0) {
            continue;
        }
        const double raw_s = amax / (6.0 * s_global);
        const double s_sat = std::clamp(raw_s, std::ldexp(1.0, -9), 448.0);
        const uint8_t sc = encode_e4m3_rn_satfinite_f64(s_sat);
        const double total_s = decode_e4m3_f64(sc) * s_global;
        for (size_t j = 0U; j < 16U; ++j) {
            const uint8_t nib = encode_e2m1_rn_satfinite_f64(x[base + j] / total_s);
            out[base + j] = decode_e2m1_f64(nib) * total_s;
        }
    }
    return out;
}

struct DeqExpertCache {
    struct Entry {
        std::vector<double> gate;
        std::vector<double> up;
        std::vector<double> down;
    };
    const SyntheticNvfp4Experts& experts;
    std::unordered_map<int32_t, Entry> cache;

    explicit DeqExpertCache(const SyntheticNvfp4Experts& e) : experts(e) {}

    [[nodiscard]] const Entry& get(int32_t e) {
        const auto it = cache.find(e);
        if (it != cache.end()) {
            return it->second;
        }
        const uint8_t* blob = experts.expert_blob(e);
        const int64_t h = static_cast<int64_t>(experts.layout.hidden_size);
        const int64_t inter = static_cast<int64_t>(experts.layout.intermediate_size);
        Entry ent;
        ent.gate = dequantize_plane_f64(blob + experts.layout.planes.gate_codes_offset,
                                        blob + experts.layout.planes.gate_scales_offset,
                                        static_cast<double>(experts.s_gate(e)), inter, h);
        ent.up = dequantize_plane_f64(blob + experts.layout.planes.up_codes_offset,
                                      blob + experts.layout.planes.up_scales_offset,
                                      static_cast<double>(experts.s_up(e)), inter, h);
        ent.down = dequantize_plane_f64(blob + experts.layout.planes.down_codes_offset,
                                        blob + experts.layout.planes.down_scales_offset,
                                        static_cast<double>(experts.s_down(e)), h, inter);
        return cache.emplace(e, std::move(ent)).first->second;
    }
};

struct RoutingData {
    std::vector<int32_t> indices; // [m * top_k]
    std::vector<float> weights;   // [m * top_k]
};

[[nodiscard]] RoutingData make_uniform_routing(int64_t m, int32_t num_experts, int32_t top_k,
                                               uint32_t& rng) {
    RoutingData r;
    r.indices.resize(static_cast<size_t>(m * top_k));
    r.weights.resize(static_cast<size_t>(m * top_k));
    std::vector<int32_t> pool(static_cast<size_t>(num_experts));
    std::iota(pool.begin(), pool.end(), 0);
    for (int64_t tok = 0LL; tok < m; ++tok) {
        double w_sum = 0.0;
        for (int32_t s = 0; s < top_k; ++s) {
            const int32_t pick =
                s + static_cast<int32_t>(xorshift32(rng) % static_cast<uint32_t>(num_experts - s));
            std::swap(pool[static_cast<size_t>(s)], pool[static_cast<size_t>(pick)]);
            r.indices[static_cast<size_t>((tok * top_k) + s)] = pool[static_cast<size_t>(s)];
            const float w = rand_range(rng, 0.1F, 1.0F);
            r.weights[static_cast<size_t>((tok * top_k) + s)] = w;
            w_sum += static_cast<double>(w);
        }
        for (int32_t s = 0; s < top_k; ++s) {
            r.weights[static_cast<size_t>((tok * top_k) + s)] = static_cast<float>(
                static_cast<double>(r.weights[static_cast<size_t>((tok * top_k) + s)]) / w_sum);
        }
    }
    return r;
}

[[nodiscard]] RoutingData make_zipf_routing(int64_t m, int32_t num_experts, int32_t top_k,
                                            double alpha, uint32_t& rng) {
    std::vector<double> cdf(static_cast<size_t>(num_experts));
    double total = 0.0;
    for (int32_t e = 0; e < num_experts; ++e) {
        total += 1.0 / std::pow(static_cast<double>(e + 1), alpha);
        cdf[static_cast<size_t>(e)] = total;
    }
    for (double& v : cdf) {
        v /= total;
    }

    RoutingData r;
    r.indices.resize(static_cast<size_t>(m * top_k));
    r.weights.resize(static_cast<size_t>(m * top_k));
    std::vector<uint8_t> used(static_cast<size_t>(num_experts), 0U);
    for (int64_t tok = 0LL; tok < m; ++tok) {
        std::fill(used.begin(), used.end(), 0U);
        double w_sum = 0.0;
        for (int32_t s = 0; s < top_k; ++s) {
            int32_t chosen = 0;
            for (int attempt = 0; attempt < 32; ++attempt) {
                const double u = static_cast<double>(xorshift32(rng) & 0x00FFFFFFU) / 16777216.0;
                const auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
                const int32_t cand =
                    std::min<int32_t>(num_experts - 1, static_cast<int32_t>(it - cdf.begin()));
                if (used[static_cast<size_t>(cand)] == 0U) {
                    chosen = cand;
                    break;
                }
            }
            if (used[static_cast<size_t>(chosen)] != 0U) {
                for (int32_t e = 0; e < num_experts; ++e) {
                    if (used[static_cast<size_t>(e)] == 0U) {
                        chosen = e;
                        break;
                    }
                }
            }
            used[static_cast<size_t>(chosen)] = 1U;
            r.indices[static_cast<size_t>((tok * top_k) + s)] = chosen;
            const float w = rand_range(rng, 0.1F, 1.0F);
            r.weights[static_cast<size_t>((tok * top_k) + s)] = w;
            w_sum += static_cast<double>(w);
        }
        for (int32_t s = 0; s < top_k; ++s) {
            r.weights[static_cast<size_t>((tok * top_k) + s)] = static_cast<float>(
                static_cast<double>(r.weights[static_cast<size_t>((tok * top_k) + s)]) / w_sum);
        }
    }
    return r;
}

// Clean-room FP64 reference for a single token through resident (or cold) experts.
[[nodiscard]] std::vector<double>
ref_token_moe_f64(const std::vector<__nv_bfloat16>& x_bf16, const RoutingData& routing,
                  DeqExpertCache& cache, const std::vector<uint8_t>* resident_mask, int64_t tok,
                  int64_t hidden, int64_t inter, int32_t top_k, MoeActivation act,
                  bool want_resident = true) {
    std::vector<double> x_row(static_cast<size_t>(hidden));
    for (int64_t c = 0LL; c < hidden; ++c) {
        x_row[static_cast<size_t>(c)] =
            static_cast<double>(__bfloat162float(x_bf16[static_cast<size_t>((tok * hidden) + c)]));
    }

    std::vector<double> acc(static_cast<size_t>(hidden), 0.0);
    std::vector<double> mid(static_cast<size_t>(inter), 0.0);
    for (int32_t s = 0; s < top_k; ++s) {
        const int32_t e = routing.indices[static_cast<size_t>((tok * top_k) + s)];
        const bool is_res =
            (resident_mask == nullptr) || ((*resident_mask)[static_cast<size_t>(e)] != 0U);
        if (is_res != want_resident) {
            continue;
        }
        const double w =
            static_cast<double>(routing.weights[static_cast<size_t>((tok * top_k) + s)]);
        const auto& ent = cache.get(e);
        for (int64_t i = 0LL; i < inter; ++i) {
            double g = 0.0;
            double u = 0.0;
            const double* wg = ent.gate.data() + static_cast<size_t>(i * hidden);
            const double* wu = ent.up.data() + static_cast<size_t>(i * hidden);
            for (int64_t c = 0LL; c < hidden; ++c) {
                const double xv = x_row[static_cast<size_t>(c)];
                g += xv * wg[c];
                u += xv * wu[c];
            }
            mid[static_cast<size_t>(i)] = apply_act_f64(act, g, u);
        }
        for (int64_t h = 0LL; h < hidden; ++h) {
            double d = 0.0;
            const double* wd = ent.down.data() + static_cast<size_t>(h * inter);
            for (int64_t i = 0LL; i < inter; ++i) {
                d += mid[static_cast<size_t>(i)] * wd[i];
            }
            acc[static_cast<size_t>(h)] += w * d;
        }
    }
    return acc;
}

// Clean-room FP64 reference matching summed individual dense W4A4 NVFP4 GEMMs (with quantized A
// using s_global_a and quantized SwiGLU/GeGLU intermediate using s_global_mid).
[[nodiscard]] std::vector<double>
ref_token_moe_w4a4_dense_f64(const std::vector<__nv_bfloat16>& x_bf16, const RoutingData& routing,
                             DeqExpertCache& cache, double s_global_a, double s_global_mid,
                             int64_t tok, int64_t hidden, int64_t inter, int32_t top_k,
                             MoeActivation act) {
    std::vector<double> x_row(static_cast<size_t>(hidden));
    for (int64_t c = 0LL; c < hidden; ++c) {
        x_row[static_cast<size_t>(c)] =
            static_cast<double>(__bfloat162float(x_bf16[static_cast<size_t>((tok * hidden) + c)]));
    }
    const std::vector<double> x_q = quantize_dequant_vec_nvfp4_f64(x_row, s_global_a);

    std::vector<double> acc(static_cast<size_t>(hidden), 0.0);
    std::vector<double> mid(static_cast<size_t>(inter), 0.0);
    for (int32_t s = 0; s < top_k; ++s) {
        const int32_t e = routing.indices[static_cast<size_t>((tok * top_k) + s)];
        const double w =
            static_cast<double>(routing.weights[static_cast<size_t>((tok * top_k) + s)]);
        const auto& ent = cache.get(e);
        for (int64_t i = 0LL; i < inter; ++i) {
            double g = 0.0;
            double u = 0.0;
            const double* wg = ent.gate.data() + static_cast<size_t>(i * hidden);
            const double* wu = ent.up.data() + static_cast<size_t>(i * hidden);
            for (int64_t c = 0LL; c < hidden; ++c) {
                const double xv = x_q[static_cast<size_t>(c)];
                g += xv * wg[c];
                u += xv * wu[c];
            }
            mid[static_cast<size_t>(i)] = apply_act_f64(act, g, u);
        }
        const std::vector<double> mid_q = quantize_dequant_vec_nvfp4_f64(mid, s_global_mid);
        for (int64_t h = 0LL; h < hidden; ++h) {
            double d = 0.0;
            const double* wd = ent.down.data() + static_cast<size_t>(h * inter);
            for (int64_t i = 0LL; i < inter; ++i) {
                d += mid_q[static_cast<size_t>(i)] * wd[i];
            }
            acc[static_cast<size_t>(h)] += w * d;
        }
    }
    return acc;
}

[[nodiscard]] size_t count_programmatic_graph_edges(cudaGraph_t graph) {
    size_t num_edges = 0U;
    EXPECT_EQ(cudaGraphGetEdges(graph, nullptr, nullptr, nullptr, &num_edges), cudaSuccess);
    if (num_edges == 0U) {
        return 0U;
    }
    std::vector<cudaGraphNode_t> from(num_edges);
    std::vector<cudaGraphNode_t> to(num_edges);
    std::vector<cudaGraphEdgeData> data(num_edges);
    EXPECT_EQ(cudaGraphGetEdges(graph, from.data(), to.data(), data.data(), &num_edges),
              cudaSuccess);
    size_t pdl_edges = 0U;
    for (size_t i = 0U; i < num_edges; ++i) {
        if (data[i].from_port == cudaGraphKernelNodePortProgrammatic &&
            data[i].type == cudaGraphDependencyTypeProgrammatic) {
            ++pdl_edges;
        }
    }
    return pdl_edges;
}

// =========================================================================
// 1. moe_tile W4A16: Tight Rounding-Floor Bound & Full 256x512x2048 Oracle
// =========================================================================
TEST(MoeNvfp4GpuTest, TileW4A16RoundingFloorAndOracle256x512x2048) {
    ASSERT_EQ(moe_nvfp4_w4a16_tile_prepare(), WARP_OK);
    ScopedStream stream;
    const int sm_count = query_sm_count();

    constexpr int32_t kE = 256;
    constexpr int32_t kTopK = 8;
    constexpr int64_t kH = 2048LL;
    constexpr int64_t kI = 512LL;
    constexpr int64_t kM = 8LL;

    uint32_t rng = 0x20261401U;
    const SyntheticNvfp4Experts experts = make_synthetic_experts(kE, kTopK, kH, kI, rng);
    const std::vector<__nv_bfloat16> h_x = make_rand_bf16(static_cast<size_t>(kM * kH), rng, 0.5F);
    const RoutingData routing = make_uniform_routing(kM, kE, kTopK, rng);

    const DevBuf<uint8_t> d_blobs(experts.host_blobs);
    const DevBuf<float> d_scales(experts.host_scales);
    const DevBuf<__nv_bfloat16> d_x(h_x);
    const DevBuf<int32_t> d_idx(routing.indices);
    const DevBuf<float> d_w(routing.weights);

    const MoeAlignScratchLayout align_lay = moe_align_scratch_layout(kM, kE, kTopK, kDefaultBlockM);
    DevBuf<uint8_t> d_align_scratch(align_lay.total_bytes);
    d_align_scratch.fill_sentinel(kSentinelByte, stream.handle);

    MoeAlignWorkspace ws{};
    ASSERT_EQ(moe_align_and_split(d_idx.ptr, d_w.ptr, nullptr, nullptr, kM, kE, kTopK, 17LL,
                                  kDefaultBlockM, d_align_scratch.ptr, d_align_scratch.bytes(),
                                  nullptr, &ws, stream.handle),
              WARP_OK);

    const MoeNvfp4ExpertTable tbl =
        make_moe_nvfp4_expert_table(experts.layout, d_blobs.ptr, nullptr, d_scales.ptr);
    DeqExpertCache cache(experts);

    // 1A. Tight per-GEMM rounding-floor bound on Gate, Up, and Down projections with distinct
    // {s_gate[e], s_up[e], s_down[e]}.
    const std::vector<__nv_bfloat16> h_inter =
        make_rand_bf16(static_cast<size_t>(kM * kTopK * kI), rng, 1.5F);
    const DevBuf<__nv_bfloat16> d_inter(h_inter);

    for (const MoeNvfp4ProjKind kind :
         {MoeNvfp4ProjKind::Gate, MoeNvfp4ProjKind::Up, MoeNvfp4ProjKind::Down}) {
        const bool is_down = (kind == MoeNvfp4ProjKind::Down);
        const int64_t n_dim = is_down ? kH : kI;
        const int64_t k_dim = is_down ? kI : kH;
        const MoeNvfp4TileScratchLayout proj_lay =
            moe_nvfp4_tile_proj_scratch_layout(kM, kE, kTopK, n_dim, k_dim, sm_count);
        ASSERT_GT(proj_lay.total_bytes, 0U);
        DevBuf<uint8_t> d_proj_scratch(proj_lay.total_bytes);
        DevBuf<__nv_bfloat16> d_proj_out(static_cast<size_t>(kM * kTopK * n_dim));
        d_proj_scratch.fill_sentinel(kSentinelByte, stream.handle);
        d_proj_out.fill_sentinel(kSentinelByte, stream.handle);

        {
            const PdlScope pdl;
            ASSERT_EQ(moe_nvfp4_w4a16_tile_proj_bf16(is_down ? d_inter.ptr : d_x.ptr, tbl, ws,
                                                     d_proj_out.ptr, kM, n_dim, k_dim, kE, kTopK,
                                                     kind, sm_count, false, d_proj_scratch.ptr,
                                                     d_proj_scratch.bytes(), stream.handle),
                      WARP_OK);
        }
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

        const auto got_bf16 = d_proj_out.download();
        for (int64_t tok = 0LL; tok < 2LL; ++tok) {
            for (int32_t s = 0; s < kTopK; ++s) {
                const int64_t pair = (tok * kTopK) + s;
                const int32_t e = routing.indices[static_cast<size_t>(pair)];
                const auto& ent = cache.get(e);
                const std::vector<double>& w_mat =
                    (kind == MoeNvfp4ProjKind::Gate)
                        ? ent.gate
                        : ((kind == MoeNvfp4ProjKind::Up) ? ent.up : ent.down);
                const __nv_bfloat16* x_src =
                    is_down ? (h_inter.data() + static_cast<size_t>(pair * k_dim))
                            : (h_x.data() + static_cast<size_t>(tok * k_dim));
                for (int64_t r = 0LL; r < n_dim; ++r) {
                    double acc = 0.0;
                    double abs_sum = 0.0;
                    const double* w_row = w_mat.data() + static_cast<size_t>(r * k_dim);
                    for (int64_t kk = 0LL; kk < k_dim; ++kk) {
                        const double prod =
                            static_cast<double>(__bfloat162float(x_src[kk])) * w_row[kk];
                        acc += prod;
                        abs_sum += std::fabs(prod);
                    }
                    const double got = static_cast<double>(
                        __bfloat162float(got_bf16[static_cast<size_t>((pair * n_dim) + r)]));
                    const double bound = ulp_bf16(acc) + (std::ldexp(1.0, -16) * abs_sum);
                    ASSERT_LE(std::fabs(got - acc), bound)
                        << "kind=" << static_cast<int>(kind) << " pair=" << pair << " r=" << r
                        << " got=" << got << " ref=" << acc << " bound=" << bound;
                }
            }
        }
    }

    // 1B. Full 2-pass moe_tile W4A16 MoE layer (SwiGLU & GeGLU) vs clean-room FP64 oracle.
    const MoeNvfp4TileScratchLayout tile_lay =
        moe_nvfp4_tile_scratch_layout(kM, kE, kTopK, kH, kI, sm_count);
    DevBuf<uint8_t> d_tile_scratch(tile_lay.total_bytes);
    DevBuf<__nv_bfloat16> d_slot_out(static_cast<size_t>(kM * kTopK * kH));
    DevBuf<float> d_out_f32(static_cast<size_t>(kM * kH));
    DevBuf<__nv_bfloat16> d_out_bf16(static_cast<size_t>(kM * kH));

    for (const MoeActivation act : {MoeActivation::SwiGlu, MoeActivation::GeGlu}) {
        d_tile_scratch.fill_sentinel(kSentinelByte, stream.handle);
        d_slot_out.fill_sentinel(kSentinelByte, stream.handle);
        d_out_f32.fill_sentinel(kSentinelByte, stream.handle);
        d_out_bf16.fill_sentinel(kSentinelByte, stream.handle);

        {
            const PdlScope pdl;
            ASSERT_EQ(moe_nvfp4_w4a16_tile_layer(d_x.ptr, tbl, ws, d_slot_out.ptr, kM, kH, kI, kE,
                                                 kTopK, act, sm_count, false, d_tile_scratch.ptr,
                                                 d_tile_scratch.bytes(), stream.handle),
                      WARP_OK);
            ASSERT_EQ(moe_weighted_finalize_f32(d_slot_out.ptr, d_idx.ptr, d_w.ptr, nullptr,
                                                nullptr, d_out_f32.ptr, kM, kH, kE, kTopK,
                                                stream.handle),
                      WARP_OK);
            ASSERT_EQ(moe_weighted_finalize_bf16(d_slot_out.ptr, d_idx.ptr, d_w.ptr, nullptr,
                                                 nullptr, d_out_bf16.ptr, kM, kH, kE, kTopK,
                                                 stream.handle),
                      WARP_OK);
        }
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

        const auto got_f32 = d_out_f32.download();
        const auto got_bf16 = d_out_bf16.download();
        std::vector<double> all_ref;
        std::vector<double> all_got_f32;
        std::vector<double> all_got_bf16;
        all_ref.reserve(static_cast<size_t>(kM * kH));
        all_got_f32.reserve(static_cast<size_t>(kM * kH));
        all_got_bf16.reserve(static_cast<size_t>(kM * kH));

        for (int64_t tok = 0LL; tok < kM; ++tok) {
            const auto ref_row =
                ref_token_moe_f64(h_x, routing, cache, nullptr, tok, kH, kI, kTopK, act);
            for (int64_t h = 0LL; h < kH; ++h) {
                const size_t idx = static_cast<size_t>((tok * kH) + h);
                ASSERT_TRUE(std::isfinite(got_f32[idx]));
                ASSERT_TRUE(std::isfinite(__bfloat162float(got_bf16[idx])));
                all_ref.push_back(ref_row[static_cast<size_t>(h)]);
                all_got_f32.push_back(static_cast<double>(got_f32[idx]));
                all_got_bf16.push_back(static_cast<double>(__bfloat162float(got_bf16[idx])));
            }
        }
        EXPECT_GT(compute_cosine_f64(all_ref, all_got_f32), 0.9999)
            << "act=" << static_cast<int>(act);
        EXPECT_GT(compute_cosine_f64(all_ref, all_got_bf16), 0.9999)
            << "act=" << static_cast<int>(act);
    }
}

// =========================================================================
// 1C. moe_tile W4A16 Non-256-Aligned K Parity (kKAligned256 == false)
// =========================================================================
TEST(MoeNvfp4GpuTest, TileW4A16NonMultipleOf256KParity) {
    ASSERT_EQ(moe_nvfp4_w4a16_tile_prepare(), WARP_OK);
    ScopedStream stream;
    const int sm_count = query_sm_count();
    uint32_t rng = 0x20261411U;

    // Part A: Compact H = 384, I = 384 (both % 128 == 0, % 256 != 0) exercises
    // moe_tile_gate_up_kernel<SwiGlu/GeGlu, false> and moe_tile_proj_kernel<false>.
    {
        constexpr int32_t kE = 16;
        constexpr int32_t kTopK = 4;
        constexpr int64_t kH = 384LL;
        constexpr int64_t kI = 384LL;
        constexpr int64_t kM = 6LL;

        const SyntheticNvfp4Experts experts = make_synthetic_experts(kE, kTopK, kH, kI, rng);
        const std::vector<__nv_bfloat16> h_x =
            make_rand_bf16(static_cast<size_t>(kM * kH), rng, 0.5F);
        const RoutingData routing = make_uniform_routing(kM, kE, kTopK, rng);

        const DevBuf<uint8_t> d_blobs(experts.host_blobs);
        const DevBuf<float> d_scales(experts.host_scales);
        const DevBuf<__nv_bfloat16> d_x(h_x);
        const DevBuf<int32_t> d_idx(routing.indices);
        const DevBuf<float> d_w(routing.weights);

        const MoeAlignScratchLayout al = moe_align_scratch_layout(kM, kE, kTopK, kDefaultBlockM);
        DevBuf<uint8_t> d_asc(al.total_bytes);
        d_asc.fill_sentinel(kSentinelByte, stream.handle);
        MoeAlignWorkspace ws{};
        ASSERT_EQ(moe_align_and_split(d_idx.ptr, d_w.ptr, nullptr, nullptr, kM, kE, kTopK, 17LL,
                                      kDefaultBlockM, d_asc.ptr, d_asc.bytes(), nullptr, &ws,
                                      stream.handle),
                  WARP_OK);

        const MoeNvfp4ExpertTable tbl =
            make_moe_nvfp4_expert_table(experts.layout, d_blobs.ptr, nullptr, d_scales.ptr);
        const MoeNvfp4TileScratchLayout tl =
            moe_nvfp4_tile_scratch_layout(kM, kE, kTopK, kH, kI, sm_count);
        ASSERT_GT(tl.total_bytes, 0U);
        DevBuf<uint8_t> d_tsc(tl.total_bytes);
        DevBuf<__nv_bfloat16> d_slot_out(static_cast<size_t>(kM * kTopK * kH));
        DevBuf<float> d_out_f32(static_cast<size_t>(kM * kH));
        DevBuf<__nv_bfloat16> d_out_bf16(static_cast<size_t>(kM * kH));
        DeqExpertCache cache(experts);

        for (const MoeActivation act : {MoeActivation::SwiGlu, MoeActivation::GeGlu}) {
            d_tsc.fill_sentinel(kSentinelByte, stream.handle);
            d_slot_out.fill_sentinel(kSentinelByte, stream.handle);
            d_out_f32.fill_sentinel(kSentinelByte, stream.handle);
            d_out_bf16.fill_sentinel(kSentinelByte, stream.handle);
            {
                const PdlScope pdl;
                ASSERT_EQ(moe_nvfp4_w4a16_tile_layer(d_x.ptr, tbl, ws, d_slot_out.ptr, kM, kH, kI,
                                                     kE, kTopK, act, sm_count, false, d_tsc.ptr,
                                                     d_tsc.bytes(), stream.handle),
                          WARP_OK);
                ASSERT_EQ(moe_weighted_finalize_f32(d_slot_out.ptr, d_idx.ptr, d_w.ptr, nullptr,
                                                    nullptr, d_out_f32.ptr, kM, kH, kE, kTopK,
                                                    stream.handle),
                          WARP_OK);
                ASSERT_EQ(moe_weighted_finalize_bf16(d_slot_out.ptr, d_idx.ptr, d_w.ptr, nullptr,
                                                     nullptr, d_out_bf16.ptr, kM, kH, kE, kTopK,
                                                     stream.handle),
                          WARP_OK);
            }
            ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

            const auto got_f32 = d_out_f32.download();
            const auto got_bf16 = d_out_bf16.download();
            std::vector<double> all_ref;
            std::vector<double> all_f32;
            std::vector<double> all_bf16;
            all_ref.reserve(static_cast<size_t>(kM * kH));
            all_f32.reserve(static_cast<size_t>(kM * kH));
            all_bf16.reserve(static_cast<size_t>(kM * kH));
            for (int64_t tok = 0LL; tok < kM; ++tok) {
                const auto rr =
                    ref_token_moe_f64(h_x, routing, cache, nullptr, tok, kH, kI, kTopK, act);
                for (int64_t h = 0LL; h < kH; ++h) {
                    const size_t idx = static_cast<size_t>((tok * kH) + h);
                    ASSERT_TRUE(std::isfinite(got_f32[idx]));
                    ASSERT_TRUE(std::isfinite(__bfloat162float(got_bf16[idx])));
                    all_ref.push_back(rr[static_cast<size_t>(h)]);
                    all_f32.push_back(static_cast<double>(got_f32[idx]));
                    all_bf16.push_back(static_cast<double>(__bfloat162float(got_bf16[idx])));
                }
            }
            EXPECT_GT(compute_cosine_f64(all_ref, all_f32), 0.9999)
                << "H=384 I=384 act=" << static_cast<int>(act);
            EXPECT_GT(compute_cosine_f64(all_ref, all_bf16), 0.9999)
                << "H=384 I=384 act=" << static_cast<int>(act);
        }
    }

    // Part B: k_dim = 192 (sub-256 multiple of 64) standalone moe_nvfp4_w4a16_tile_proj_bf16.
    {
        constexpr int32_t kE = 8;
        constexpr int32_t kTopK = 4;
        constexpr int64_t kN = 128LL;
        constexpr int64_t kK = 192LL;
        constexpr int64_t kM = 6LL;

        const uint64_t codes_bytes = static_cast<uint64_t>(kN) * static_cast<uint64_t>(kK / 2LL);
        const uint64_t scales_bytes =
            warp::warp_nvfp4_scale_bytes(static_cast<uint64_t>(kN), static_cast<uint64_t>(kK));
        ASSERT_GT(scales_bytes, 0ULL);
        const uint64_t blob_stride = codes_bytes + scales_bytes;

        std::vector<uint8_t> h_blobs(static_cast<size_t>(kE) * static_cast<size_t>(blob_stride),
                                     0U);
        std::vector<float> h_scales(static_cast<size_t>(kE) * 3U, 0.0F);
        const float k_norm = 1.0F / std::sqrt(static_cast<float>(kK));
        for (int32_t e = 0; e < kE; ++e) {
            uint8_t* blob =
                h_blobs.data() + (static_cast<size_t>(e) * static_cast<size_t>(blob_stride));
            fill_packed_nvfp4_plane(blob, blob + codes_bytes, static_cast<uint64_t>(kN),
                                    static_cast<uint64_t>(kK), rng, true);
            h_scales[static_cast<size_t>((e * 3) + 0)] =
                rand_range(rng, 1.5F * k_norm, 3.5F * k_norm);
            h_scales[static_cast<size_t>((e * 3) + 1)] =
                rand_range(rng, 5.0F * k_norm, 9.0F * k_norm);
            h_scales[static_cast<size_t>((e * 3) + 2)] =
                rand_range(rng, 0.4F * k_norm, 1.4F * k_norm);
        }

        const std::vector<__nv_bfloat16> h_x_tok =
            make_rand_bf16(static_cast<size_t>(kM * kK), rng, 0.5F);
        const std::vector<__nv_bfloat16> h_x_pair =
            make_rand_bf16(static_cast<size_t>(kM * kTopK * kK), rng, 0.5F);
        const RoutingData routing = make_uniform_routing(kM, kE, kTopK, rng);

        const DevBuf<uint8_t> d_blobs(h_blobs);
        const DevBuf<float> d_scales(h_scales);
        const DevBuf<__nv_bfloat16> d_x_tok(h_x_tok);
        const DevBuf<__nv_bfloat16> d_x_pair(h_x_pair);
        const DevBuf<int32_t> d_idx(routing.indices);
        const DevBuf<float> d_w(routing.weights);

        const MoeAlignScratchLayout al = moe_align_scratch_layout(kM, kE, kTopK, kDefaultBlockM);
        DevBuf<uint8_t> d_asc(al.total_bytes);
        d_asc.fill_sentinel(kSentinelByte, stream.handle);
        MoeAlignWorkspace ws{};
        ASSERT_EQ(moe_align_and_split(d_idx.ptr, d_w.ptr, nullptr, nullptr, kM, kE, kTopK, 17LL,
                                      kDefaultBlockM, d_asc.ptr, d_asc.bytes(), nullptr, &ws,
                                      stream.handle),
                  WARP_OK);

        const MoeNvfp4ExpertTable proj_tbl{
            .experts_base = d_blobs.ptr,
            .d_expert_slot = nullptr,
            .d_expert_ptrs = nullptr,
            .d_experts_scales = d_scales.ptr,
            .gate_codes_offset = 0ULL,
            .up_codes_offset = 0ULL,
            .gate_scales_offset = codes_bytes,
            .up_scales_offset = codes_bytes,
            .down_codes_offset = 0ULL,
            .down_scales_offset = codes_bytes,
            .blob_stride_bytes = blob_stride,
        };

        const MoeNvfp4TileScratchLayout pl =
            moe_nvfp4_tile_proj_scratch_layout(kM, kE, kTopK, kN, kK, sm_count);
        ASSERT_GT(pl.total_bytes, 0U);
        DevBuf<uint8_t> d_psc(pl.total_bytes);
        DevBuf<__nv_bfloat16> d_proj_out(static_cast<size_t>(kM * kTopK * kN));

        for (const MoeNvfp4ProjKind kind : {MoeNvfp4ProjKind::Gate, MoeNvfp4ProjKind::Down}) {
            const bool is_down = (kind == MoeNvfp4ProjKind::Down);
            const int scale_slot = is_down ? 2 : 0;
            d_psc.fill_sentinel(kSentinelByte, stream.handle);
            d_proj_out.fill_sentinel(kSentinelByte, stream.handle);
            {
                const PdlScope pdl;
                ASSERT_EQ(moe_nvfp4_w4a16_tile_proj_bf16(is_down ? d_x_pair.ptr : d_x_tok.ptr,
                                                         proj_tbl, ws, d_proj_out.ptr, kM, kN, kK,
                                                         kE, kTopK, kind, sm_count, false,
                                                         d_psc.ptr, d_psc.bytes(), stream.handle),
                          WARP_OK);
            }
            ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

            const auto got_bf16 = d_proj_out.download();
            for (int64_t tok = 0LL; tok < kM; ++tok) {
                for (int32_t s = 0; s < kTopK; ++s) {
                    const int64_t pair = (tok * kTopK) + s;
                    const int32_t e = routing.indices[static_cast<size_t>(pair)];
                    const uint8_t* blob = h_blobs.data() + (static_cast<size_t>(e) *
                                                            static_cast<size_t>(blob_stride));
                    const auto w_deq = dequantize_plane_f64(
                        blob, blob + codes_bytes,
                        static_cast<double>(h_scales[static_cast<size_t>((e * 3) + scale_slot)]),
                        kN, kK);
                    const __nv_bfloat16* x_src =
                        is_down ? (h_x_pair.data() + static_cast<size_t>(pair * kK))
                                : (h_x_tok.data() + static_cast<size_t>(tok * kK));
                    for (int64_t r = 0LL; r < kN; ++r) {
                        double acc = 0.0;
                        double abs_sum = 0.0;
                        const double* w_row = w_deq.data() + static_cast<size_t>(r * kK);
                        for (int64_t kk = 0LL; kk < kK; ++kk) {
                            const double prod =
                                static_cast<double>(__bfloat162float(x_src[kk])) * w_row[kk];
                            acc += prod;
                            abs_sum += std::fabs(prod);
                        }
                        const double got = static_cast<double>(
                            __bfloat162float(got_bf16[static_cast<size_t>((pair * kN) + r)]));
                        const double bound = ulp_bf16(acc) + (std::ldexp(1.0, -16) * abs_sum);
                        ASSERT_LE(std::fabs(got - acc), bound)
                            << "k=192 kind=" << static_cast<int>(kind) << " pair=" << pair
                            << " r=" << r << " got=" << got << " ref=" << acc;
                    }
                }
            }
        }
    }
}

// =========================================================================
// 2. Grouped W4A4 (C1 & C2): Dense NVFP4 Parity, FP64 Oracle & UE4M3 Audit
// =========================================================================
TEST(MoeNvfp4GpuTest, GroupedW4A4C1AndC2OracleAndDenseParity256x512x2048) {
    ASSERT_EQ(moe_nvfp4_w4a4_grouped_prepare(), WARP_OK);
    ScopedStream stream;

    constexpr int32_t kE = 256;
    constexpr int32_t kTopK = 8;
    constexpr int64_t kH = 2048LL;
    constexpr int64_t kI = 512LL;
    constexpr int64_t kM = 64LL;
    constexpr float kFixedMidGs = 0.03125F;

    uint32_t rng = 0x20261402U;
    const SyntheticNvfp4Experts experts = make_synthetic_experts(kE, kTopK, kH, kI, rng);
    const std::vector<__nv_bfloat16> h_x = make_rand_bf16(static_cast<size_t>(kM * kH), rng, 0.5F);
    const RoutingData routing = make_zipf_routing(kM, kE, kTopK, 1.05, rng);

    const DevBuf<uint8_t> d_blobs(experts.host_blobs);
    const DevBuf<float> d_scales(experts.host_scales);
    const DevBuf<__nv_bfloat16> d_x(h_x);
    const DevBuf<int32_t> d_idx(routing.indices);
    const DevBuf<float> d_w(routing.weights);

    const MoeAlignScratchLayout align_lay = moe_align_scratch_layout(kM, kE, kTopK, kDefaultBlockM);
    DevBuf<uint8_t> d_align_scratch(align_lay.total_bytes);
    d_align_scratch.fill_sentinel(kSentinelByte, stream.handle);

    MoeAlignWorkspace ws{};
    ASSERT_EQ(moe_align_and_split(d_idx.ptr, d_w.ptr, nullptr, nullptr, kM, kE, kTopK, 17LL,
                                  kDefaultBlockM, d_align_scratch.ptr, d_align_scratch.bytes(),
                                  nullptr, &ws, stream.handle),
              WARP_OK);

    const MoeNvfp4ExpertTable tbl =
        make_moe_nvfp4_expert_table(experts.layout, d_blobs.ptr, nullptr, d_scales.ptr);
    DeqExpertCache cache(experts);

    DevBuf<__nv_bfloat16> d_slot_out(static_cast<size_t>(kM * kTopK * kH));
    DevBuf<float> d_out_f32(static_cast<size_t>(kM * kH));

    struct Config {
        MoeNvfp4GroupedMode mode;
        int32_t block_m;
        MoeActivation act;
    };
    const std::array<Config, 5U> configs = {{
        {MoeNvfp4GroupedMode::Bf16Intermediate, kMoeNvfp4GroupedBlockM64, MoeActivation::SwiGlu},
        {MoeNvfp4GroupedMode::DirectNvfp4Epilogue, kMoeNvfp4GroupedBlockM64, MoeActivation::SwiGlu},
        {MoeNvfp4GroupedMode::Bf16Intermediate, kMoeNvfp4GroupedBlockM32, MoeActivation::SwiGlu},
        {MoeNvfp4GroupedMode::DirectNvfp4Epilogue, kMoeNvfp4GroupedBlockM32, MoeActivation::SwiGlu},
        {MoeNvfp4GroupedMode::DirectNvfp4Epilogue, kMoeNvfp4GroupedBlockM64, MoeActivation::GeGlu},
    }};

    const std::array<int64_t, 6U> sample_toks = {0LL, 1LL, 7LL, 19LL, 37LL, kM - 1LL};

    for (const Config& cfg : configs) {
        SCOPED_TRACE(::testing::Message() << "mode=" << static_cast<int>(cfg.mode) << " block_m="
                                          << cfg.block_m << " act=" << static_cast<int>(cfg.act));

        const MoeNvfp4GroupedScratchLayout lay =
            moe_nvfp4_grouped_scratch_layout(kM, kE, kTopK, kH, kI, cfg.block_m, cfg.mode);
        ASSERT_GT(lay.total_bytes, 0U);
        DevBuf<uint8_t> d_scratch(lay.total_bytes);
        // Fill scratch with illegal UE4M3 sentinel 0x7F so any missed scale write is caught!
        d_scratch.fill_sentinel(kScaleSentinelByte, stream.handle);
        d_slot_out.fill_sentinel(kSentinelByte, stream.handle);
        d_out_f32.fill_sentinel(kSentinelByte, stream.handle);

        const float mid_gs =
            (cfg.mode == MoeNvfp4GroupedMode::DirectNvfp4Epilogue) ? kFixedMidGs : 0.0F;
        {
            const PdlScope pdl;
            ASSERT_EQ(moe_nvfp4_w4a4_grouped_layer(d_x.ptr, tbl, ws, d_slot_out.ptr, kM, kH, kI, kE,
                                                   kTopK, cfg.act, cfg.mode, cfg.block_m, false,
                                                   d_scratch.ptr, d_scratch.bytes(), stream.handle,
                                                   mid_gs),
                      WARP_OK);
            ASSERT_EQ(moe_weighted_finalize_f32(d_slot_out.ptr, d_idx.ptr, d_w.ptr, nullptr,
                                                nullptr, d_out_f32.ptr, kM, kH, kE, kTopK,
                                                stream.handle),
                      WARP_OK);
        }
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

        // Audit UE4M3 <= 0x7E on every input scale byte and every active block mid scale byte.
        const auto h_scratch = d_scratch.download();
        int32_t num_blocks = 0;
        float s_global_a = 0.0F;
        float s_global_mid = 0.0F;
        std::memcpy(&num_blocks, h_scratch.data() + lay.num_blocks_offset, sizeof(int32_t));
        std::memcpy(&s_global_a, h_scratch.data() + lay.s_global_a_offset, sizeof(float));
        std::memcpy(&s_global_mid, h_scratch.data() + lay.s_global_mid_offset, sizeof(float));
        ASSERT_GT(num_blocks, 0);
        ASSERT_TRUE(std::isfinite(s_global_a) && s_global_a > 0.0F);
        ASSERT_TRUE(std::isfinite(s_global_mid) && s_global_mid > 0.0F);
        if (cfg.mode == MoeNvfp4GroupedMode::DirectNvfp4Epilogue) {
            EXPECT_EQ(std::memcmp(&s_global_mid, &kFixedMidGs, sizeof(float)), 0);
        }

        const size_t x_scale_len = static_cast<size_t>(kM * (kH / kNvfp4GroupSize));
        for (size_t i = 0U; i < x_scale_len; ++i) {
            ASSERT_LE(h_scratch[lay.x_scales_offset + i], kNvfp4ScaleMax)
                << "illegal x_scale at " << i;
        }
        const size_t active_mid_scale_len = static_cast<size_t>(num_blocks) *
                                            static_cast<size_t>(cfg.block_m) *
                                            static_cast<size_t>(kI / kNvfp4GroupSize);
        for (size_t i = 0U; i < active_mid_scale_len; ++i) {
            ASSERT_LE(h_scratch[lay.mid_scales_offset + i], kNvfp4ScaleMax)
                << "illegal mid_scale at " << i;
        }

        const auto got_f32 = d_out_f32.download();
        std::vector<double> all_got;
        std::vector<double> all_dense_nvfp4;
        std::vector<double> all_fp64_ref;
        all_got.reserve(sample_toks.size() * static_cast<size_t>(kH));
        all_dense_nvfp4.reserve(sample_toks.size() * static_cast<size_t>(kH));
        all_fp64_ref.reserve(sample_toks.size() * static_cast<size_t>(kH));

        for (const int64_t tok : sample_toks) {
            const auto dense_ref = ref_token_moe_w4a4_dense_f64(
                h_x, routing, cache, static_cast<double>(s_global_a),
                static_cast<double>(s_global_mid), tok, kH, kI, kTopK, cfg.act);
            const auto fp64_ref =
                ref_token_moe_f64(h_x, routing, cache, nullptr, tok, kH, kI, kTopK, cfg.act);
            for (int64_t h = 0LL; h < kH; ++h) {
                const float v = got_f32[static_cast<size_t>((tok * kH) + h)];
                ASSERT_TRUE(std::isfinite(v));
                all_got.push_back(static_cast<double>(v));
                all_dense_nvfp4.push_back(dense_ref[static_cast<size_t>(h)]);
                all_fp64_ref.push_back(fp64_ref[static_cast<size_t>(h)]);
            }
        }

        // Matches summed individual dense NVFP4 GEMMs tightly (cosine > 0.9995) AND dequantized
        // FP64 reference within W4A4 codec tolerance!
        EXPECT_GT(compute_cosine_f64(all_dense_nvfp4, all_got), 0.9995);
        EXPECT_GT(compute_cosine_f64(all_fp64_ref, all_got), 0.98);
    }
}

// =========================================================================
// 3. Adversarial Routing Matrix, Zero-Page Cold Experts & 0/8 Hot Token
// =========================================================================
TEST(MoeNvfp4GpuTest, AdversarialRoutingAndHybridZeroHotToken) {
    ASSERT_EQ(moe_nvfp4_w4a16_tile_prepare(), WARP_OK);
    ASSERT_EQ(moe_nvfp4_w4a4_grouped_prepare(), WARP_OK);
    ScopedStream stream;
    const int sm_count = query_sm_count();

    constexpr int32_t kE = 32;
    constexpr int32_t kTopK = 8;
    constexpr int64_t kH = 256LL;
    constexpr int64_t kI = 256LL;
    constexpr float kFixedMidGs = 0.03125F;

    uint32_t rng = 0x20261403U;
    const SyntheticNvfp4Experts experts = make_synthetic_experts(kE, kTopK, kH, kI, rng);
    const DevBuf<uint8_t> d_blobs(experts.host_blobs);
    const DevBuf<float> d_scales(experts.host_scales);
    DeqExpertCache cache(experts);

    // 3A. Sweep M in {1, 4, 8, 16, 32, 64, 128, 256, 512} across moe_tile, C1, and C2 with
    // empty experts, scrambled slot indirection, and Zipf/single-expert-heavy skew.
    constexpr std::array<int64_t, 9U> kMValues = {1LL,  4LL,   8LL,   16LL, 32LL,
                                                  64LL, 128LL, 256LL, 512LL};
    for (const int64_t m : kMValues) {
        SCOPED_TRACE(::testing::Message() << "M=" << m);
        const std::vector<__nv_bfloat16> h_x =
            make_rand_bf16(static_cast<size_t>(m * kH), rng, 0.5F);
        // Restrict routing to a skewed subset so many experts stay completely empty (0 tokens).
        RoutingData routing = make_zipf_routing(m, kE, kTopK, 1.3, rng);
        if (m == 16LL) {
            // Single-cluster saturation: all tokens routed to experts {0..7} in reversed order.
            for (int64_t tok = 0LL; tok < m; ++tok) {
                for (int32_t s = 0; s < kTopK; ++s) {
                    routing.indices[static_cast<size_t>((tok * kTopK) + s)] = (kTopK - 1) - s;
                    routing.weights[static_cast<size_t>((tok * kTopK) + s)] =
                        1.0F / static_cast<float>(kTopK);
                }
            }
        }

        // Scrambled non-identity slot mapping (all resident, reordered in memory).
        std::vector<int32_t> h_slots(static_cast<size_t>(kE));
        std::vector<uint8_t> h_reordered(experts.host_blobs.size(), 0U);
        for (int32_t e = 0; e < kE; ++e) {
            const int32_t slot = (e * 7 + 5) % kE; // bijective permutation since gcd(7, 32) == 1
            h_slots[static_cast<size_t>(e)] = slot;
            std::memcpy(
                h_reordered.data() + (static_cast<size_t>(slot) *
                                      static_cast<size_t>(experts.layout.blob_stride_bytes)),
                experts.expert_blob(e), static_cast<size_t>(experts.layout.blob_stride_bytes));
        }

        const DevBuf<uint8_t> d_reordered(h_reordered);
        const DevBuf<int32_t> d_slots(h_slots);
        const DevBuf<__nv_bfloat16> d_x(h_x);
        const DevBuf<int32_t> d_idx(routing.indices);
        const DevBuf<float> d_w(routing.weights);

        const MoeAlignScratchLayout align_lay =
            moe_align_scratch_layout(m, kE, kTopK, kDefaultBlockM);
        DevBuf<uint8_t> d_align_scratch(align_lay.total_bytes);
        d_align_scratch.fill_sentinel(kSentinelByte, stream.handle);
        MoeAlignWorkspace ws{};
        ASSERT_EQ(moe_align_and_split(d_idx.ptr, d_w.ptr, d_slots.ptr, nullptr, m, kE, kTopK, 17LL,
                                      kDefaultBlockM, d_align_scratch.ptr, d_align_scratch.bytes(),
                                      nullptr, &ws, stream.handle),
                  WARP_OK);

        const MoeNvfp4ExpertTable tbl =
            make_moe_nvfp4_expert_table(experts.layout, d_reordered.ptr, d_slots.ptr, d_scales.ptr);

        DevBuf<__nv_bfloat16> d_slot_out(static_cast<size_t>(m * kTopK * kH));
        DevBuf<float> d_out(static_cast<size_t>(m * kH));

        // moe_tile W4A16
        {
            const MoeNvfp4TileScratchLayout tl =
                moe_nvfp4_tile_scratch_layout(m, kE, kTopK, kH, kI, sm_count);
            DevBuf<uint8_t> d_sc(tl.total_bytes);
            d_sc.fill_sentinel(kSentinelByte, stream.handle);
            d_slot_out.fill_sentinel(kSentinelByte, stream.handle);
            d_out.fill_sentinel(kSentinelByte, stream.handle);
            {
                const PdlScope pdl;
                ASSERT_EQ(moe_nvfp4_w4a16_tile_layer(d_x.ptr, tbl, ws, d_slot_out.ptr, m, kH, kI,
                                                     kE, kTopK, MoeActivation::SwiGlu, sm_count,
                                                     false, d_sc.ptr, d_sc.bytes(), stream.handle),
                          WARP_OK);
                ASSERT_EQ(moe_weighted_finalize_f32(d_slot_out.ptr, d_idx.ptr, d_w.ptr, d_slots.ptr,
                                                    nullptr, d_out.ptr, m, kH, kE, kTopK,
                                                    stream.handle),
                          WARP_OK);
            }
            ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
            const auto got = d_out.download();
            const std::array<int64_t, 3U> check_rows = {0LL, m / 2LL, m - 1LL};
            std::vector<double> ref_v;
            std::vector<double> got_v;
            for (const int64_t tok : check_rows) {
                const auto rr = ref_token_moe_f64(h_x, routing, cache, nullptr, tok, kH, kI, kTopK,
                                                  MoeActivation::SwiGlu);
                for (int64_t h = 0LL; h < kH; ++h) {
                    ref_v.push_back(rr[static_cast<size_t>(h)]);
                    got_v.push_back(static_cast<double>(got[static_cast<size_t>((tok * kH) + h)]));
                }
            }
            EXPECT_GT(compute_cosine_f64(ref_v, got_v), 0.9999);
        }

        // Grouped W4A4 C1 & C2
        for (const MoeNvfp4GroupedMode mode :
             {MoeNvfp4GroupedMode::Bf16Intermediate, MoeNvfp4GroupedMode::DirectNvfp4Epilogue}) {
            const int32_t bm = (m <= 32LL) ? kMoeNvfp4GroupedBlockM32 : kMoeNvfp4GroupedBlockM64;
            const MoeNvfp4GroupedScratchLayout gl =
                moe_nvfp4_grouped_scratch_layout(m, kE, kTopK, kH, kI, bm, mode);
            DevBuf<uint8_t> d_sc(gl.total_bytes);
            d_sc.fill_sentinel(kScaleSentinelByte, stream.handle);
            d_slot_out.fill_sentinel(kSentinelByte, stream.handle);
            d_out.fill_sentinel(kSentinelByte, stream.handle);
            const float mid_gs =
                (mode == MoeNvfp4GroupedMode::DirectNvfp4Epilogue) ? kFixedMidGs : 0.0F;
            {
                const PdlScope pdl;
                ASSERT_EQ(moe_nvfp4_w4a4_grouped_layer(d_x.ptr, tbl, ws, d_slot_out.ptr, m, kH, kI,
                                                       kE, kTopK, MoeActivation::SwiGlu, mode, bm,
                                                       false, d_sc.ptr, d_sc.bytes(), stream.handle,
                                                       mid_gs),
                          WARP_OK);
                ASSERT_EQ(moe_weighted_finalize_f32(d_slot_out.ptr, d_idx.ptr, d_w.ptr, d_slots.ptr,
                                                    nullptr, d_out.ptr, m, kH, kE, kTopK,
                                                    stream.handle),
                          WARP_OK);
            }
            ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
            const auto got = d_out.download();
            const std::array<int64_t, 3U> check_rows = {0LL, m / 2LL, m - 1LL};
            std::vector<double> ref_v;
            std::vector<double> got_v;
            for (const int64_t tok : check_rows) {
                const auto rr = ref_token_moe_f64(h_x, routing, cache, nullptr, tok, kH, kI, kTopK,
                                                  MoeActivation::SwiGlu);
                for (int64_t h = 0LL; h < kH; ++h) {
                    const float v = got[static_cast<size_t>((tok * kH) + h)];
                    ASSERT_TRUE(std::isfinite(v));
                    ref_v.push_back(rr[static_cast<size_t>(h)]);
                    got_v.push_back(static_cast<double>(v));
                }
            }
            EXPECT_GT(compute_cosine_f64(ref_v, got_v), 0.98);
        }
    }

    // 3B. Mixed resident + Zero-Page-parked experts + 0/8 hot token + indirect d_expert_ptrs +
    // exact y_gpu_f32 + y_cpu_f32 == y_total.
    {
        constexpr int64_t kM = 8LL;
        const std::vector<__nv_bfloat16> h_x =
            make_rand_bf16(static_cast<size_t>(kM * kH), rng, 0.5F);
        RoutingData routing = make_uniform_routing(kM, kE, kTopK, rng);
        // Token 0 routed strictly to experts {0..7} -> mark all 8 cold (0/8 hot token!).
        // Token 1 routed strictly to experts {8..15} -> mark all 8 hot (8/8 hot token!).
        for (int32_t s = 0; s < kTopK; ++s) {
            routing.indices[static_cast<size_t>(s)] = s;
            routing.indices[static_cast<size_t>(kTopK + s)] = kTopK + s;
        }

        std::vector<uint8_t> resident_mask(static_cast<size_t>(kE), 0U);
        std::vector<int32_t> h_slots(static_cast<size_t>(kE), kMoeColdSlot);
        std::vector<const uint8_t*> h_ptrs(static_cast<size_t>(kE), nullptr);
        for (int32_t e = 0; e < kE; ++e) {
            const bool res = (e >= 8 && (e < 16 || (e % 2 == 0)));
            resident_mask[static_cast<size_t>(e)] = res ? 1U : 0U;
            if (res) {
                h_slots[static_cast<size_t>(e)] = e;
                h_ptrs[static_cast<size_t>(e)] =
                    d_blobs.ptr + (static_cast<size_t>(e) *
                                   static_cast<size_t>(experts.layout.blob_stride_bytes));
            }
        }

        const DevBuf<int32_t> d_slots(h_slots);
        const DevBuf<const uint8_t*> d_ptrs(h_ptrs);
        const DevBuf<__nv_bfloat16> d_x(h_x);
        const DevBuf<int32_t> d_idx(routing.indices);
        const DevBuf<float> d_w(routing.weights);

        const MoeAlignScratchLayout align_lay =
            moe_align_scratch_layout(kM, kE, kTopK, kDefaultBlockM);
        DevBuf<uint8_t> d_align_scratch(align_lay.total_bytes);
        d_align_scratch.fill_sentinel(kSentinelByte, stream.handle);
        MoeAlignWorkspace ws{};
        ASSERT_EQ(moe_align_and_split(d_idx.ptr, d_w.ptr, d_slots.ptr, nullptr, kM, kE, kTopK, 17LL,
                                      kDefaultBlockM, d_align_scratch.ptr, d_align_scratch.bytes(),
                                      nullptr, &ws, stream.handle),
                  WARP_OK);

        // Exercise direct indirect pointer table (d_expert_ptrs with nullptr for cold experts).
        const MoeNvfp4ExpertTable ptr_tbl =
            make_moe_nvfp4_expert_table(experts.layout, nullptr, nullptr, d_scales.ptr, d_ptrs.ptr);

        const MoeNvfp4TileScratchLayout tl =
            moe_nvfp4_tile_scratch_layout(kM, kE, kTopK, kH, kI, sm_count);
        DevBuf<uint8_t> d_sc(tl.total_bytes);
        DevBuf<__nv_bfloat16> d_slot_out(static_cast<size_t>(kM * kTopK * kH));
        DevBuf<float> d_y_gpu(static_cast<size_t>(kM * kH));
        d_sc.fill_sentinel(kSentinelByte, stream.handle);
        d_slot_out.fill_sentinel(kSentinelByte, stream.handle);
        d_y_gpu.fill_sentinel(kSentinelByte, stream.handle);

        {
            const PdlScope pdl;
            ASSERT_EQ(moe_nvfp4_w4a16_tile_layer(d_x.ptr, ptr_tbl, ws, d_slot_out.ptr, kM, kH, kI,
                                                 kE, kTopK, MoeActivation::SwiGlu, sm_count, false,
                                                 d_sc.ptr, d_sc.bytes(), stream.handle),
                      WARP_OK);
            ASSERT_EQ(moe_weighted_finalize_f32(d_slot_out.ptr, d_idx.ptr, d_w.ptr, nullptr,
                                                reinterpret_cast<const void* const*>(d_ptrs.ptr),
                                                d_y_gpu.ptr, kM, kH, kE, kTopK, stream.handle),
                      WARP_OK);
        }
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

        const auto y_gpu = d_y_gpu.download();

        // Token 0 (0/8 hot) MUST be bit-exact +0.0f (0x00000000) across all H elements!
        for (int64_t h = 0LL; h < kH; ++h) {
            uint32_t bits = 0U;
            std::memcpy(&bits, &y_gpu[static_cast<size_t>(h)], sizeof(uint32_t));
            ASSERT_EQ(bits, 0U) << "0/8 hot token non-zero at h=" << h;
        }

        // Verify y_gpu_f32 + y_cpu_f32 == y_total across all tokens!
        std::vector<double> all_gpu_ref;
        std::vector<double> all_cpu_ref;
        std::vector<double> all_total_ref;
        std::vector<double> all_merged;
        all_gpu_ref.reserve(static_cast<size_t>(kM * kH));
        all_cpu_ref.reserve(static_cast<size_t>(kM * kH));
        all_total_ref.reserve(static_cast<size_t>(kM * kH));
        all_merged.reserve(static_cast<size_t>(kM * kH));
        for (int64_t tok = 0LL; tok < kM; ++tok) {
            const auto y_hot_ref = ref_token_moe_f64(h_x, routing, cache, &resident_mask, tok, kH,
                                                     kI, kTopK, MoeActivation::SwiGlu, true);
            const auto y_cpu = ref_token_moe_f64(h_x, routing, cache, &resident_mask, tok, kH, kI,
                                                 kTopK, MoeActivation::SwiGlu, false);
            const auto y_tot = ref_token_moe_f64(h_x, routing, cache, nullptr, tok, kH, kI, kTopK,
                                                 MoeActivation::SwiGlu);
            for (int64_t h = 0LL; h < kH; ++h) {
                const float merged = y_gpu[static_cast<size_t>((tok * kH) + h)] +
                                     static_cast<float>(y_cpu[static_cast<size_t>(h)]);
                all_gpu_ref.push_back(y_hot_ref[static_cast<size_t>(h)]);
                all_cpu_ref.push_back(y_cpu[static_cast<size_t>(h)]);
                all_total_ref.push_back(y_tot[static_cast<size_t>(h)]);
                all_merged.push_back(static_cast<double>(merged));
            }
        }
        EXPECT_GT(compute_cosine_f64(all_total_ref, all_merged), 0.9999);

        // Also exercise grouped W4A4 (C1 & C2) with dynamic and static input global scales
        // (moe_w4a4_quant_dense_kernel<true> and <false>) over d_expert_ptrs + 0/8 hot token.
        constexpr float kFixedInGs = 0.0005F;
        struct GroupedPtrCfg {
            MoeNvfp4GroupedMode mode;
            float in_gs;
        };
        const std::array<GroupedPtrCfg, 4U> grouped_cfgs = {{
            {MoeNvfp4GroupedMode::Bf16Intermediate, 0.0F},
            {MoeNvfp4GroupedMode::Bf16Intermediate, kFixedInGs},
            {MoeNvfp4GroupedMode::DirectNvfp4Epilogue, 0.0F},
            {MoeNvfp4GroupedMode::DirectNvfp4Epilogue, kFixedInGs},
        }};
        for (const GroupedPtrCfg& cfg : grouped_cfgs) {
            SCOPED_TRACE(::testing::Message() << "3B grouped mode=" << static_cast<int>(cfg.mode)
                                              << " in_gs=" << cfg.in_gs);
            const MoeNvfp4GroupedScratchLayout gl = moe_nvfp4_grouped_scratch_layout(
                kM, kE, kTopK, kH, kI, kMoeNvfp4GroupedBlockM32, cfg.mode);
            ASSERT_GT(gl.total_bytes, 0U);
            DevBuf<uint8_t> d_gsc(gl.total_bytes);
            d_gsc.fill_sentinel(kScaleSentinelByte, stream.handle);
            d_slot_out.fill_sentinel(kSentinelByte, stream.handle);
            d_y_gpu.fill_sentinel(kSentinelByte, stream.handle);

            const float mid_gs =
                (cfg.mode == MoeNvfp4GroupedMode::DirectNvfp4Epilogue) ? kFixedMidGs : 0.0F;
            {
                const PdlScope pdl;
                ASSERT_EQ(moe_nvfp4_w4a4_grouped_layer(
                              d_x.ptr, ptr_tbl, ws, d_slot_out.ptr, kM, kH, kI, kE, kTopK,
                              MoeActivation::SwiGlu, cfg.mode, kMoeNvfp4GroupedBlockM32, false,
                              d_gsc.ptr, d_gsc.bytes(), stream.handle, mid_gs, cfg.in_gs),
                          WARP_OK);
                ASSERT_EQ(
                    moe_weighted_finalize_f32(d_slot_out.ptr, d_idx.ptr, d_w.ptr, nullptr,
                                              reinterpret_cast<const void* const*>(d_ptrs.ptr),
                                              d_y_gpu.ptr, kM, kH, kE, kTopK, stream.handle),
                    WARP_OK);
            }
            ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

            const auto h_gsc = d_gsc.download();
            int32_t num_blocks = 0;
            float s_global_a = 0.0F;
            std::memcpy(&num_blocks, h_gsc.data() + gl.num_blocks_offset, sizeof(int32_t));
            std::memcpy(&s_global_a, h_gsc.data() + gl.s_global_a_offset, sizeof(float));
            ASSERT_GT(num_blocks, 0);
            if (cfg.in_gs > 0.0F) {
                EXPECT_EQ(std::memcmp(&s_global_a, &cfg.in_gs, sizeof(float)), 0);
            } else {
                EXPECT_TRUE(std::isfinite(s_global_a) && s_global_a > 0.0F);
            }
            const size_t x_scale_len = static_cast<size_t>(kM * (kH / kNvfp4GroupSize));
            for (size_t i = 0U; i < x_scale_len; ++i) {
                ASSERT_LE(h_gsc[gl.x_scales_offset + i], kNvfp4ScaleMax);
            }
            const size_t active_mid_len = static_cast<size_t>(num_blocks) *
                                          static_cast<size_t>(kMoeNvfp4GroupedBlockM32) *
                                          static_cast<size_t>(kI / kNvfp4GroupSize);
            for (size_t i = 0U; i < active_mid_len; ++i) {
                ASSERT_LE(h_gsc[gl.mid_scales_offset + i], kNvfp4ScaleMax);
            }

            const auto g_y_gpu = d_y_gpu.download();
            for (int64_t h = 0LL; h < kH; ++h) {
                uint32_t bits = 0U;
                std::memcpy(&bits, &g_y_gpu[static_cast<size_t>(h)], sizeof(uint32_t));
                ASSERT_EQ(bits, 0U) << "0/8 hot token non-zero at h=" << h;
            }

            std::vector<double> g_gpu_got;
            std::vector<double> g_merged;
            g_gpu_got.reserve(static_cast<size_t>(kM * kH));
            g_merged.reserve(static_cast<size_t>(kM * kH));
            for (size_t idx = 0U; idx < static_cast<size_t>(kM * kH); ++idx) {
                ASSERT_TRUE(std::isfinite(g_y_gpu[idx]));
                g_gpu_got.push_back(static_cast<double>(g_y_gpu[idx]));
                g_merged.push_back(
                    static_cast<double>(g_y_gpu[idx] + static_cast<float>(all_cpu_ref[idx])));
            }
            EXPECT_GT(compute_cosine_f64(all_gpu_ref, g_gpu_got), 0.98);
            EXPECT_GT(compute_cosine_f64(all_total_ref, g_merged), 0.985);
        }
    }

    // 3C. All-cold batch (0 active resident experts): every kernel early-exits cleanly and
    // finalize emits bit-exact 0.0f everywhere.
    {
        constexpr int64_t kM = 8LL;
        const std::vector<__nv_bfloat16> h_x =
            make_rand_bf16(static_cast<size_t>(kM * kH), rng, 0.5F);
        const RoutingData routing = make_uniform_routing(kM, kE, kTopK, rng);
        const std::vector<int32_t> all_cold(static_cast<size_t>(kE), kMoeColdSlot);

        const DevBuf<int32_t> d_slots(all_cold);
        const DevBuf<__nv_bfloat16> d_x(h_x);
        const DevBuf<int32_t> d_idx(routing.indices);
        const DevBuf<float> d_w(routing.weights);

        const MoeAlignScratchLayout align_lay =
            moe_align_scratch_layout(kM, kE, kTopK, kDefaultBlockM);
        DevBuf<uint8_t> d_align_scratch(align_lay.total_bytes);
        MoeAlignWorkspace ws{};
        ASSERT_EQ(moe_align_and_split(d_idx.ptr, d_w.ptr, d_slots.ptr, nullptr, kM, kE, kTopK, 17LL,
                                      kDefaultBlockM, d_align_scratch.ptr, d_align_scratch.bytes(),
                                      nullptr, &ws, stream.handle),
                  WARP_OK);

        const MoeNvfp4ExpertTable tbl =
            make_moe_nvfp4_expert_table(experts.layout, d_blobs.ptr, d_slots.ptr, d_scales.ptr);
        DevBuf<__nv_bfloat16> d_slot_out(static_cast<size_t>(kM * kTopK * kH));
        DevBuf<float> d_out(static_cast<size_t>(kM * kH));

        const MoeNvfp4TileScratchLayout tl =
            moe_nvfp4_tile_scratch_layout(kM, kE, kTopK, kH, kI, sm_count);
        DevBuf<uint8_t> d_tsc(tl.total_bytes);
        const MoeNvfp4GroupedScratchLayout gl = moe_nvfp4_grouped_scratch_layout(
            kM, kE, kTopK, kH, kI, kMoeNvfp4GroupedBlockM32, MoeNvfp4GroupedMode::Bf16Intermediate);
        DevBuf<uint8_t> d_gsc(gl.total_bytes);

        d_slot_out.fill_sentinel(kSentinelByte, stream.handle);
        d_out.fill_sentinel(kSentinelByte, stream.handle);
        {
            const PdlScope pdl;
            ASSERT_EQ(moe_nvfp4_w4a16_tile_layer(d_x.ptr, tbl, ws, d_slot_out.ptr, kM, kH, kI, kE,
                                                 kTopK, MoeActivation::SwiGlu, sm_count, false,
                                                 d_tsc.ptr, d_tsc.bytes(), stream.handle),
                      WARP_OK);
            ASSERT_EQ(moe_nvfp4_w4a4_grouped_layer(
                          d_x.ptr, tbl, ws, d_slot_out.ptr, kM, kH, kI, kE, kTopK,
                          MoeActivation::SwiGlu, MoeNvfp4GroupedMode::Bf16Intermediate,
                          kMoeNvfp4GroupedBlockM32, false, d_gsc.ptr, d_gsc.bytes(), stream.handle),
                      WARP_OK);
            ASSERT_EQ(moe_nvfp4_w4a4_grouped_layer(d_x.ptr, tbl, ws, d_slot_out.ptr, kM, kH, kI, kE,
                                                   kTopK, MoeActivation::SwiGlu,
                                                   MoeNvfp4GroupedMode::DirectNvfp4Epilogue,
                                                   kMoeNvfp4GroupedBlockM32, false, d_gsc.ptr,
                                                   d_gsc.bytes(), stream.handle, kFixedMidGs),
                      WARP_OK);
            ASSERT_EQ(moe_weighted_finalize_f32(d_slot_out.ptr, d_idx.ptr, d_w.ptr, d_slots.ptr,
                                                nullptr, d_out.ptr, kM, kH, kE, kTopK,
                                                stream.handle),
                      WARP_OK);
        }
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

        const auto out = d_out.download();
        for (size_t i = 0U; i < out.size(); ++i) {
            uint32_t bits = 0U;
            std::memcpy(&bits, &out[i], sizeof(uint32_t));
            ASSERT_EQ(bits, 0U);
        }
        expect_all_sentinel(d_slot_out);
    }
}

// =========================================================================
// 4. Wave 3 Gate D Composition: only_small_experts + only_large_experts
// =========================================================================
TEST(MoeNvfp4GpuTest, HybridSmallLargeExpertFilterGateDComposition) {
    ASSERT_EQ(moe_nvfp4_w4a16_tile_prepare(), WARP_OK);
    ASSERT_EQ(moe_nvfp4_w4a4_grouped_prepare(), WARP_OK);
    ScopedStream stream;
    const int sm_count = query_sm_count();

    constexpr int32_t kE = 32;
    constexpr int32_t kTopK = 8;
    constexpr int64_t kH = 256LL;
    constexpr int64_t kI = 256LL;
    constexpr int64_t kM = 64LL;
    constexpr int64_t kMSwitch = 17LL;

    uint32_t rng = 0x20261404U;
    const SyntheticNvfp4Experts experts = make_synthetic_experts(kE, kTopK, kH, kI, rng);
    const std::vector<__nv_bfloat16> h_x = make_rand_bf16(static_cast<size_t>(kM * kH), rng, 0.5F);
    const RoutingData routing = make_zipf_routing(kM, kE, kTopK, 1.15, rng);

    const DevBuf<uint8_t> d_blobs(experts.host_blobs);
    const DevBuf<float> d_scales(experts.host_scales);
    const DevBuf<__nv_bfloat16> d_x(h_x);
    const DevBuf<int32_t> d_idx(routing.indices);
    const DevBuf<float> d_w(routing.weights);

    const MoeAlignScratchLayout align_lay = moe_align_scratch_layout(kM, kE, kTopK, kDefaultBlockM);
    DevBuf<uint8_t> d_align_scratch(align_lay.total_bytes);
    MoeAlignWorkspace ws{};
    ASSERT_EQ(moe_align_and_split(d_idx.ptr, d_w.ptr, nullptr, nullptr, kM, kE, kTopK, kMSwitch,
                                  kDefaultBlockM, d_align_scratch.ptr, d_align_scratch.bytes(),
                                  nullptr, &ws, stream.handle),
              WARP_OK);

    // Confirm both small and large expert partitions are non-empty under Zipf routing.
    ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
    int32_t n_small = 0;
    int32_t n_large = 0;
    ASSERT_EQ(cudaMemcpy(&n_small, ws.d_num_small_experts, sizeof(int32_t), cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(&n_large, ws.d_num_large_experts, sizeof(int32_t), cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_GT(n_small, 0);
    ASSERT_GT(n_large, 0);

    const MoeNvfp4ExpertTable tbl =
        make_moe_nvfp4_expert_table(experts.layout, d_blobs.ptr, nullptr, d_scales.ptr);
    const MoeNvfp4TileScratchLayout tl =
        moe_nvfp4_tile_scratch_layout(kM, kE, kTopK, kH, kI, sm_count);
    const MoeNvfp4GroupedScratchLayout gl = moe_nvfp4_grouped_scratch_layout(
        kM, kE, kTopK, kH, kI, kMoeNvfp4GroupedBlockM64, MoeNvfp4GroupedMode::DirectNvfp4Epilogue);
    DevBuf<uint8_t> d_tsc(tl.total_bytes);
    DevBuf<uint8_t> d_gsc(gl.total_bytes);
    DevBuf<__nv_bfloat16> d_slot_out(static_cast<size_t>(kM * kTopK * kH));
    DevBuf<float> d_out_f32(static_cast<size_t>(kM * kH));

    d_tsc.fill_sentinel(kSentinelByte, stream.handle);
    d_gsc.fill_sentinel(kScaleSentinelByte, stream.handle);
    d_slot_out.fill_sentinel(kSentinelByte, stream.handle);
    d_out_f32.fill_sentinel(kSentinelByte, stream.handle);

    {
        const PdlScope pdl;
        ASSERT_EQ(moe_nvfp4_w4a16_tile_layer(d_x.ptr, tbl, ws, d_slot_out.ptr, kM, kH, kI, kE,
                                             kTopK, MoeActivation::SwiGlu, sm_count, true,
                                             d_tsc.ptr, d_tsc.bytes(), stream.handle),
                  WARP_OK);
        ASSERT_EQ(moe_nvfp4_w4a4_grouped_layer(d_x.ptr, tbl, ws, d_slot_out.ptr, kM, kH, kI, kE,
                                               kTopK, MoeActivation::SwiGlu,
                                               MoeNvfp4GroupedMode::DirectNvfp4Epilogue,
                                               kMoeNvfp4GroupedBlockM64, true, d_gsc.ptr,
                                               d_gsc.bytes(), stream.handle, 0.03125F),
                  WARP_OK);
        ASSERT_EQ(moe_weighted_finalize_f32(d_slot_out.ptr, d_idx.ptr, d_w.ptr, nullptr, nullptr,
                                            d_out_f32.ptr, kM, kH, kE, kTopK, stream.handle),
                  WARP_OK);
    }
    ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

    DeqExpertCache cache(experts);
    const auto got = d_out_f32.download();
    std::vector<double> all_ref;
    std::vector<double> all_got;
    for (int64_t tok = 0LL; tok < 8LL; ++tok) {
        const auto rr = ref_token_moe_f64(h_x, routing, cache, nullptr, tok, kH, kI, kTopK,
                                          MoeActivation::SwiGlu);
        for (int64_t h = 0LL; h < kH; ++h) {
            all_ref.push_back(rr[static_cast<size_t>(h)]);
            all_got.push_back(static_cast<double>(got[static_cast<size_t>((tok * kH) + h)]));
        }
    }
    EXPECT_GT(compute_cosine_f64(all_ref, all_got), 0.985);
}

// =========================================================================
// 5. Bit-Exact NT = 1..8 Invariance (moe_tile W4A16 + Finalize)
// =========================================================================
TEST(MoeNvfp4GpuTest, BitExactNT1To8Invariance) {
    ASSERT_EQ(moe_nvfp4_w4a16_tile_prepare(), WARP_OK);
    ScopedStream stream;
    const int sm_count = query_sm_count();

    constexpr int32_t kE = 256;
    constexpr int32_t kTopK = 8;
    constexpr int64_t kH = 2048LL;
    constexpr int64_t kI = 512LL;
    constexpr int64_t kMaxNT = 8LL;

    uint32_t rng = 0x20261405U;
    const SyntheticNvfp4Experts experts = make_synthetic_experts(kE, kTopK, kH, kI, rng);
    const std::vector<__nv_bfloat16> h_x8 =
        make_rand_bf16(static_cast<size_t>(kMaxNT * kH), rng, 0.5F);
    // Heavy expert overlap across the 8 tokens so M_e grows from 1 up to 8!
    const RoutingData r8 = make_zipf_routing(kMaxNT, 16, kTopK, 1.2, rng);

    const DevBuf<uint8_t> d_blobs(experts.host_blobs);
    const DevBuf<float> d_scales(experts.host_scales);
    const MoeNvfp4ExpertTable tbl =
        make_moe_nvfp4_expert_table(experts.layout, d_blobs.ptr, nullptr, d_scales.ptr);

    auto run_window = [&](const std::vector<__nv_bfloat16>& x_in,
                          const std::vector<int32_t>& idx_in, const std::vector<float>& w_in,
                          int64_t nt, MoeActivation act, std::vector<float>& out_f32,
                          std::vector<__nv_bfloat16>& out_bf16) {
        const DevBuf<__nv_bfloat16> d_x(x_in);
        const DevBuf<int32_t> d_idx(idx_in);
        const DevBuf<float> d_w(w_in);

        const MoeAlignScratchLayout al = moe_align_scratch_layout(nt, kE, kTopK, kDefaultBlockM);
        const MoeNvfp4TileScratchLayout tl =
            moe_nvfp4_tile_scratch_layout(nt, kE, kTopK, kH, kI, sm_count);
        DevBuf<uint8_t> d_asc(al.total_bytes);
        DevBuf<uint8_t> d_tsc(tl.total_bytes);
        DevBuf<__nv_bfloat16> d_slot(static_cast<size_t>(nt * kTopK * kH));
        DevBuf<float> d_f32(static_cast<size_t>(nt * kH));
        DevBuf<__nv_bfloat16> d_bf16(static_cast<size_t>(nt * kH));

        d_asc.fill_sentinel(kSentinelByte, stream.handle);
        d_tsc.fill_sentinel(kSentinelByte, stream.handle);
        d_slot.fill_sentinel(kSentinelByte, stream.handle);
        d_f32.fill_sentinel(kSentinelByte, stream.handle);
        d_bf16.fill_sentinel(kSentinelByte, stream.handle);

        MoeAlignWorkspace ws{};
        {
            const PdlScope pdl;
            ASSERT_EQ(moe_align_and_split(d_idx.ptr, d_w.ptr, nullptr, nullptr, nt, kE, kTopK, 17LL,
                                          kDefaultBlockM, d_asc.ptr, d_asc.bytes(), nullptr, &ws,
                                          stream.handle),
                      WARP_OK);
            ASSERT_EQ(moe_nvfp4_w4a16_tile_layer(d_x.ptr, tbl, ws, d_slot.ptr, nt, kH, kI, kE,
                                                 kTopK, act, sm_count, false, d_tsc.ptr,
                                                 d_tsc.bytes(), stream.handle),
                      WARP_OK);
            ASSERT_EQ(moe_weighted_finalize_f32(d_slot.ptr, d_idx.ptr, d_w.ptr, nullptr, nullptr,
                                                d_f32.ptr, nt, kH, kE, kTopK, stream.handle),
                      WARP_OK);
            ASSERT_EQ(moe_weighted_finalize_bf16(d_slot.ptr, d_idx.ptr, d_w.ptr, nullptr, nullptr,
                                                 d_bf16.ptr, nt, kH, kE, kTopK, stream.handle),
                      WARP_OK);
        }
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
        out_f32 = d_f32.download();
        out_bf16 = d_bf16.download();
    };

    for (const MoeActivation act : {MoeActivation::SwiGlu, MoeActivation::GeGlu}) {
        // Run NT = 1 independently for each row i in [0, 8).
        std::vector<std::vector<float>> ref_f32_rows(static_cast<size_t>(kMaxNT));
        std::vector<std::vector<__nv_bfloat16>> ref_bf16_rows(static_cast<size_t>(kMaxNT));
        for (int64_t i = 0LL; i < kMaxNT; ++i) {
            std::vector<__nv_bfloat16> x1(h_x8.begin() + static_cast<ptrdiff_t>(i * kH),
                                          h_x8.begin() + static_cast<ptrdiff_t>((i + 1LL) * kH));
            std::vector<int32_t> idx1(r8.indices.begin() + static_cast<ptrdiff_t>(i * kTopK),
                                      r8.indices.begin() +
                                          static_cast<ptrdiff_t>((i + 1LL) * kTopK));
            std::vector<float> w1(r8.weights.begin() + static_cast<ptrdiff_t>(i * kTopK),
                                  r8.weights.begin() + static_cast<ptrdiff_t>((i + 1LL) * kTopK));
            run_window(x1, idx1, w1, 1LL, act, ref_f32_rows[static_cast<size_t>(i)],
                       ref_bf16_rows[static_cast<size_t>(i)]);
        }

        // Compare row i of NT in {2, 4, 8} bit-for-bit against NT = 1.
        for (const int64_t nt : {2LL, 4LL, 8LL}) {
            std::vector<__nv_bfloat16> xn(h_x8.begin(),
                                          h_x8.begin() + static_cast<ptrdiff_t>(nt * kH));
            std::vector<int32_t> idxn(r8.indices.begin(),
                                      r8.indices.begin() + static_cast<ptrdiff_t>(nt * kTopK));
            std::vector<float> wn(r8.weights.begin(),
                                  r8.weights.begin() + static_cast<ptrdiff_t>(nt * kTopK));
            std::vector<float> got_f32;
            std::vector<__nv_bfloat16> got_bf16;
            run_window(xn, idxn, wn, nt, act, got_f32, got_bf16);

            for (int64_t i = 0LL; i < nt; ++i) {
                ASSERT_EQ(std::memcmp(got_f32.data() + static_cast<size_t>(i * kH),
                                      ref_f32_rows[static_cast<size_t>(i)].data(),
                                      static_cast<size_t>(kH) * sizeof(float)),
                          0)
                    << "F32 bit-invariance mismatch act=" << static_cast<int>(act) << " nt=" << nt
                    << " row=" << i;
                ASSERT_EQ(std::memcmp(got_bf16.data() + static_cast<size_t>(i * kH),
                                      ref_bf16_rows[static_cast<size_t>(i)].data(),
                                      static_cast<size_t>(kH) * sizeof(__nv_bfloat16)),
                          0)
                    << "BF16 bit-invariance mismatch act=" << static_cast<int>(act) << " nt=" << nt
                    << " row=" << i;
            }
        }
    }
}

// =========================================================================
// 6. CUDA Graph Capture & Replay (FULL_RESIDENT, PdlScope, Bit-Identical)
// =========================================================================
TEST(MoeNvfp4GpuTest, CudaGraphCaptureAndReplayFullResident) {
    ASSERT_EQ(moe_nvfp4_w4a16_tile_prepare(), WARP_OK);
    ASSERT_EQ(moe_nvfp4_w4a4_grouped_prepare(), WARP_OK);
    ScopedStream stream;
    const int sm_count = query_sm_count();

    constexpr int32_t kE = 256;
    constexpr int32_t kTopK = 8;
    constexpr int64_t kH = 2048LL;
    constexpr int64_t kI = 512LL;
    constexpr int64_t kDecodeM = 8LL;
    constexpr int64_t kPrefillM = 64LL;

    uint32_t rng = 0x20261406U;
    const SyntheticNvfp4Experts experts = make_synthetic_experts(kE, kTopK, kH, kI, rng);
    const DevBuf<uint8_t> d_blobs(experts.host_blobs);
    const DevBuf<float> d_scales(experts.host_scales);
    const MoeNvfp4ExpertTable tbl =
        make_moe_nvfp4_expert_table(experts.layout, d_blobs.ptr, nullptr, d_scales.ptr);

    // 6A. Decode chain: align -> moe_tile W4A16 -> finalize_f32 (FULL_RESIDENT).
    {
        const auto h_x_a = make_rand_bf16(static_cast<size_t>(kDecodeM * kH), rng, 0.5F);
        const auto h_x_b = make_rand_bf16(static_cast<size_t>(kDecodeM * kH), rng, 0.5F);
        const auto r_a = make_uniform_routing(kDecodeM, kE, kTopK, rng);
        const auto r_b = make_zipf_routing(kDecodeM, kE, kTopK, 1.1, rng);

        DevBuf<__nv_bfloat16> d_x(h_x_a);
        DevBuf<int32_t> d_idx(r_a.indices);
        DevBuf<float> d_w(r_a.weights);
        const MoeAlignScratchLayout al =
            moe_align_scratch_layout(kDecodeM, kE, kTopK, kDefaultBlockM);
        const MoeNvfp4TileScratchLayout tl =
            moe_nvfp4_tile_scratch_layout(kDecodeM, kE, kTopK, kH, kI, sm_count);
        DevBuf<uint8_t> d_asc(al.total_bytes);
        DevBuf<uint8_t> d_tsc(tl.total_bytes);
        DevBuf<__nv_bfloat16> d_slot(static_cast<size_t>(kDecodeM * kTopK * kH));
        DevBuf<float> d_out(static_cast<size_t>(kDecodeM * kH));

        auto launch_decode_chain = [&]() {
            MoeAlignWorkspace ws{};
            const PdlScope pdl;
            ASSERT_EQ(moe_align_and_split(d_idx.ptr, d_w.ptr, nullptr, nullptr, kDecodeM, kE, kTopK,
                                          17LL, kDefaultBlockM, d_asc.ptr, d_asc.bytes(), nullptr,
                                          &ws, stream.handle),
                      WARP_OK);
            ASSERT_EQ(moe_nvfp4_w4a16_tile_layer(d_x.ptr, tbl, ws, d_slot.ptr, kDecodeM, kH, kI, kE,
                                                 kTopK, MoeActivation::SwiGlu, sm_count, false,
                                                 d_tsc.ptr, d_tsc.bytes(), stream.handle),
                      WARP_OK);
            ASSERT_EQ(moe_weighted_finalize_f32(d_slot.ptr, d_idx.ptr, d_w.ptr, nullptr, nullptr,
                                                d_out.ptr, kDecodeM, kH, kE, kTopK, stream.handle),
                      WARP_OK);
        };

        ScopedGraph graph;
        ASSERT_EQ(cudaStreamBeginCapture(stream.handle, cudaStreamCaptureModeThreadLocal),
                  cudaSuccess);
        launch_decode_chain();
        ASSERT_EQ(cudaStreamEndCapture(stream.handle, &graph.handle), cudaSuccess);
        ASSERT_NE(graph.handle, nullptr);
        EXPECT_GT(count_programmatic_graph_edges(graph.handle), 0U);

        ScopedGraphExec exec;
        ASSERT_EQ(cudaGraphInstantiate(&exec.handle, graph.handle, 0ULL), cudaSuccess);

        // Replay #1 on input A vs eager on input A.
        d_asc.fill_sentinel(kSentinelByte, stream.handle);
        d_tsc.fill_sentinel(kSentinelByte, stream.handle);
        d_slot.fill_sentinel(kSentinelByte, stream.handle);
        d_out.fill_sentinel(kSentinelByte, stream.handle);
        ASSERT_EQ(cudaGraphLaunch(exec.handle, stream.handle), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
        const auto graph_out_a = d_out.download();

        d_out.fill_sentinel(0x5A, stream.handle);
        launch_decode_chain();
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
        const auto eager_out_a = d_out.download();
        ASSERT_EQ(std::memcmp(graph_out_a.data(), eager_out_a.data(), d_out.bytes()), 0);

        // Replay #2 after updating input buffers in-place to input B (different routing!).
        d_x.upload(h_x_b);
        d_idx.upload(r_b.indices);
        d_w.upload(r_b.weights);
        d_out.fill_sentinel(kSentinelByte, stream.handle);
        ASSERT_EQ(cudaGraphLaunch(exec.handle, stream.handle), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
        const auto graph_out_b = d_out.download();

        d_out.fill_sentinel(0x5A, stream.handle);
        launch_decode_chain();
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
        const auto eager_out_b = d_out.download();
        ASSERT_EQ(std::memcmp(graph_out_b.data(), eager_out_b.data(), d_out.bytes()), 0);
        EXPECT_NE(std::memcmp(graph_out_a.data(), graph_out_b.data(), d_out.bytes()), 0);
    }

    // 6B. Prefill chain: align -> grouped W4A4 (C1 & C2) -> finalize_bf16.
    for (const MoeNvfp4GroupedMode mode :
         {MoeNvfp4GroupedMode::Bf16Intermediate, MoeNvfp4GroupedMode::DirectNvfp4Epilogue}) {
        const auto h_x = make_rand_bf16(static_cast<size_t>(kPrefillM * kH), rng, 0.5F);
        const auto routing = make_zipf_routing(kPrefillM, kE, kTopK, 1.1, rng);
        const DevBuf<__nv_bfloat16> d_x(h_x);
        const DevBuf<int32_t> d_idx(routing.indices);
        const DevBuf<float> d_w(routing.weights);

        const MoeAlignScratchLayout al =
            moe_align_scratch_layout(kPrefillM, kE, kTopK, kDefaultBlockM);
        const MoeNvfp4GroupedScratchLayout gl = moe_nvfp4_grouped_scratch_layout(
            kPrefillM, kE, kTopK, kH, kI, kMoeNvfp4GroupedBlockM64, mode);
        DevBuf<uint8_t> d_asc(al.total_bytes);
        DevBuf<uint8_t> d_gsc(gl.total_bytes);
        DevBuf<__nv_bfloat16> d_slot(static_cast<size_t>(kPrefillM * kTopK * kH));
        DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(kPrefillM * kH));
        const float mid_gs = (mode == MoeNvfp4GroupedMode::DirectNvfp4Epilogue) ? 0.03125F : 0.0F;

        auto launch_prefill_chain = [&]() {
            MoeAlignWorkspace ws{};
            const PdlScope pdl;
            ASSERT_EQ(moe_align_and_split(d_idx.ptr, d_w.ptr, nullptr, nullptr, kPrefillM, kE,
                                          kTopK, 17LL, kDefaultBlockM, d_asc.ptr, d_asc.bytes(),
                                          nullptr, &ws, stream.handle),
                      WARP_OK);
            ASSERT_EQ(moe_nvfp4_w4a4_grouped_layer(d_x.ptr, tbl, ws, d_slot.ptr, kPrefillM, kH, kI,
                                                   kE, kTopK, MoeActivation::SwiGlu, mode,
                                                   kMoeNvfp4GroupedBlockM64, false, d_gsc.ptr,
                                                   d_gsc.bytes(), stream.handle, mid_gs),
                      WARP_OK);
            ASSERT_EQ(moe_weighted_finalize_bf16(d_slot.ptr, d_idx.ptr, d_w.ptr, nullptr, nullptr,
                                                 d_out.ptr, kPrefillM, kH, kE, kTopK,
                                                 stream.handle),
                      WARP_OK);
        };

        ScopedGraph graph;
        ASSERT_EQ(cudaStreamBeginCapture(stream.handle, cudaStreamCaptureModeThreadLocal),
                  cudaSuccess);
        launch_prefill_chain();
        ASSERT_EQ(cudaStreamEndCapture(stream.handle, &graph.handle), cudaSuccess);
        ASSERT_NE(graph.handle, nullptr);
        EXPECT_GT(count_programmatic_graph_edges(graph.handle), 0U);

        ScopedGraphExec exec;
        ASSERT_EQ(cudaGraphInstantiate(&exec.handle, graph.handle, 0ULL), cudaSuccess);

        d_gsc.fill_sentinel(kScaleSentinelByte, stream.handle);
        d_slot.fill_sentinel(kSentinelByte, stream.handle);
        d_out.fill_sentinel(kSentinelByte, stream.handle);
        ASSERT_EQ(cudaGraphLaunch(exec.handle, stream.handle), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
        const auto graph_out = d_out.download();

        d_out.fill_sentinel(0x5A, stream.handle);
        launch_prefill_chain();
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
        const auto eager_out = d_out.download();
        ASSERT_EQ(std::memcmp(graph_out.data(), eager_out.data(), d_out.bytes()), 0);
    }
}

// =========================================================================
// 7. Negative Controls: Invalid Args Rejected With Sentinels Untouched
// =========================================================================
TEST(MoeNvfp4GpuTest, NegativeArgsReturnInvalidArgSentinelUntouched) {
    ScopedStream stream;
    const int sm_count = query_sm_count();

    constexpr int32_t kE = 16;
    constexpr int32_t kTopK = 4;
    constexpr int64_t kH = 256LL;
    constexpr int64_t kI = 256LL;
    constexpr int64_t kM = 8LL;

    uint32_t rng = 0x20261407U;
    const SyntheticNvfp4Experts experts = make_synthetic_experts(kE, kTopK, kH, kI, rng);
    const DevBuf<uint8_t> d_blobs(experts.host_blobs);
    const DevBuf<float> d_scales(experts.host_scales);
    const DevBuf<__nv_bfloat16> d_x(static_cast<size_t>(kM * kH));
    const DevBuf<int32_t> d_idx(static_cast<size_t>(kM * kTopK));
    const DevBuf<float> d_w(static_cast<size_t>(kM * kTopK));
    const DevBuf<__nv_bfloat16> d_slot_out(static_cast<size_t>(kM * kTopK * kH));
    const DevBuf<float> d_out_f32(static_cast<size_t>(kM * kH));

    const MoeAlignScratchLayout al = moe_align_scratch_layout(kM, kE, kTopK, kDefaultBlockM);
    DevBuf<uint8_t> d_asc(al.total_bytes);
    const MoeAlignWorkspace ws = bind_moe_align_workspace(d_asc.ptr, d_asc.bytes(), al);
    const MoeNvfp4ExpertTable tbl =
        make_moe_nvfp4_expert_table(experts.layout, d_blobs.ptr, nullptr, d_scales.ptr);

    const MoeNvfp4TileScratchLayout tl =
        moe_nvfp4_tile_scratch_layout(kM, kE, kTopK, kH, kI, sm_count);
    const MoeNvfp4GroupedScratchLayout gl = moe_nvfp4_grouped_scratch_layout(
        kM, kE, kTopK, kH, kI, kMoeNvfp4GroupedBlockM64, MoeNvfp4GroupedMode::DirectNvfp4Epilogue);
    DevBuf<uint8_t> d_tsc(tl.total_bytes);
    DevBuf<uint8_t> d_gsc(gl.total_bytes);

    d_slot_out.fill_sentinel(kSentinelByte);
    d_out_f32.fill_sentinel(kSentinelByte);

    // Null input / null scales / misaligned dimensions / insufficient scratch.
    MoeNvfp4ExpertTable bad_tbl = tbl;
    bad_tbl.d_experts_scales = nullptr;
    EXPECT_EQ(moe_nvfp4_w4a16_tile_layer(nullptr, tbl, ws, d_slot_out.ptr, kM, kH, kI, kE, kTopK,
                                         MoeActivation::SwiGlu, sm_count, false, d_tsc.ptr,
                                         d_tsc.bytes(), stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(moe_nvfp4_w4a16_tile_layer(d_x.ptr, bad_tbl, ws, d_slot_out.ptr, kM, kH, kI, kE,
                                         kTopK, MoeActivation::SwiGlu, sm_count, false, d_tsc.ptr,
                                         d_tsc.bytes(), stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(moe_nvfp4_w4a16_tile_layer(d_x.ptr, tbl, ws, d_slot_out.ptr, kM, kH + 64LL, kI, kE,
                                         kTopK, MoeActivation::SwiGlu, sm_count, false, d_tsc.ptr,
                                         d_tsc.bytes(), stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(moe_nvfp4_w4a16_tile_layer(d_x.ptr, tbl, ws, d_slot_out.ptr, kM, kH, kI, kE, kTopK,
                                         MoeActivation::SwiGlu, sm_count, false, d_tsc.ptr,
                                         tl.total_bytes - 1U, stream.handle),
              WARP_ERR_INVALID_ARG);

    // C2 requires finite positive fixed_mid_global_scale; invalid block_m rejected.
    EXPECT_EQ(moe_nvfp4_w4a4_grouped_layer(
                  d_x.ptr, tbl, ws, d_slot_out.ptr, kM, kH, kI, kE, kTopK, MoeActivation::SwiGlu,
                  MoeNvfp4GroupedMode::DirectNvfp4Epilogue, kMoeNvfp4GroupedBlockM64, false,
                  d_gsc.ptr, d_gsc.bytes(), stream.handle, 0.0F),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(moe_nvfp4_w4a4_grouped_layer(
                  d_x.ptr, tbl, ws, d_slot_out.ptr, kM, kH, kI, kE, kTopK, MoeActivation::SwiGlu,
                  MoeNvfp4GroupedMode::DirectNvfp4Epilogue, kMoeNvfp4GroupedBlockM64, false,
                  d_gsc.ptr, d_gsc.bytes(), stream.handle, std::numeric_limits<float>::quiet_NaN()),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(moe_nvfp4_w4a4_grouped_layer(d_x.ptr, tbl, ws, d_slot_out.ptr, kM, kH, kI, kE, kTopK,
                                           MoeActivation::SwiGlu,
                                           MoeNvfp4GroupedMode::Bf16Intermediate, 16, false,
                                           d_gsc.ptr, d_gsc.bytes(), stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(moe_nvfp4_w4a4_grouped_layer(
                  d_x.ptr, tbl, ws, d_slot_out.ptr, kM, kH, kI, kE, kTopK, MoeActivation::SwiGlu,
                  MoeNvfp4GroupedMode::DirectNvfp4Epilogue, kMoeNvfp4GroupedBlockM64, false,
                  d_gsc.ptr + 16U, d_gsc.bytes() - 16U, stream.handle, 0.03125F),
              WARP_ERR_INVALID_ARG);

    // Finalize invalid args (zero hidden_size, misaligned d_expert_ptrs).
    EXPECT_EQ(moe_weighted_finalize_f32(d_slot_out.ptr, d_idx.ptr, d_w.ptr, nullptr, nullptr,
                                        d_out_f32.ptr, kM, 0LL, kE, kTopK, stream.handle),
              WARP_ERR_INVALID_ARG);
    const auto* misalign_ptrs =
        reinterpret_cast<const void* const*>(reinterpret_cast<const uint8_t*>(d_blobs.ptr) + 4U);
    EXPECT_EQ(moe_weighted_finalize_f32(d_slot_out.ptr, d_idx.ptr, d_w.ptr, nullptr, misalign_ptrs,
                                        d_out_f32.ptr, kM, kH, kE, kTopK, stream.handle),
              WARP_ERR_INVALID_ARG);

    // Oversized > INT32_MAX dimensions rejected without 32-bit truncation or signed overflow.
    constexpr int64_t kOversizedDim = (1LL << 32) + 128LL;
    constexpr int64_t kOversizedInter =
        ((static_cast<int64_t>(std::numeric_limits<int32_t>::max()) / 2LL) & ~127LL) + 128LL;
    EXPECT_EQ(
        moe_nvfp4_tile_proj_scratch_layout(kM, kE, kTopK, kOversizedDim, kH, sm_count).total_bytes,
        0U);
    EXPECT_EQ(
        moe_nvfp4_tile_proj_scratch_layout(kM, kE, kTopK, kH, kOversizedDim, sm_count).total_bytes,
        0U);
    EXPECT_EQ(moe_nvfp4_tile_scratch_layout(kM, kE, kTopK, kOversizedDim, kI, sm_count).total_bytes,
              0U);
    EXPECT_EQ(
        moe_nvfp4_tile_scratch_layout(kM, kE, kTopK, kH, kOversizedInter, sm_count).total_bytes,
        0U);
    EXPECT_EQ(moe_nvfp4_grouped_scratch_layout(kM, kE, kTopK, kOversizedDim, kI,
                                               kMoeNvfp4GroupedBlockM64,
                                               MoeNvfp4GroupedMode::DirectNvfp4Epilogue)
                  .total_bytes,
              0U);
    EXPECT_EQ(moe_nvfp4_grouped_scratch_layout(kM, kE, kTopK, kH, kOversizedInter,
                                               kMoeNvfp4GroupedBlockM64,
                                               MoeNvfp4GroupedMode::Bf16Intermediate)
                  .total_bytes,
              0U);
    EXPECT_EQ(moe_nvfp4_w4a16_tile_proj_bf16(d_x.ptr, tbl, ws, d_slot_out.ptr, kM, kOversizedDim,
                                             kH, kE, kTopK, MoeNvfp4ProjKind::Gate, sm_count, false,
                                             d_tsc.ptr, d_tsc.bytes(), stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(moe_nvfp4_w4a16_tile_proj_bf16(
                  d_x.ptr, tbl, ws, d_slot_out.ptr, kM, kH, kOversizedDim, kE, kTopK,
                  MoeNvfp4ProjKind::Down, sm_count, false, d_tsc.ptr, d_tsc.bytes(), stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(moe_nvfp4_w4a16_tile_layer(d_x.ptr, tbl, ws, d_slot_out.ptr, kM, kOversizedDim, kI,
                                         kE, kTopK, MoeActivation::SwiGlu, sm_count, false,
                                         d_tsc.ptr, d_tsc.bytes(), stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(moe_nvfp4_w4a16_tile_layer(d_x.ptr, tbl, ws, d_slot_out.ptr, kM, kH, kOversizedInter,
                                         kE, kTopK, MoeActivation::SwiGlu, sm_count, false,
                                         d_tsc.ptr, d_tsc.bytes(), stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(moe_nvfp4_w4a4_grouped_layer(d_x.ptr, tbl, ws, d_slot_out.ptr, kM, kOversizedDim, kI,
                                           kE, kTopK, MoeActivation::SwiGlu,
                                           MoeNvfp4GroupedMode::DirectNvfp4Epilogue,
                                           kMoeNvfp4GroupedBlockM64, false, d_gsc.ptr,
                                           d_gsc.bytes(), stream.handle, 0.03125F),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(moe_nvfp4_w4a4_grouped_layer(
                  d_x.ptr, tbl, ws, d_slot_out.ptr, kM, kH, kOversizedInter, kE, kTopK,
                  MoeActivation::SwiGlu, MoeNvfp4GroupedMode::Bf16Intermediate,
                  kMoeNvfp4GroupedBlockM64, false, d_gsc.ptr, d_gsc.bytes(), stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(moe_weighted_finalize_f32(d_slot_out.ptr, d_idx.ptr, d_w.ptr, nullptr, nullptr,
                                        d_out_f32.ptr, kM, kOversizedDim, kE, kTopK, stream.handle),
              WARP_ERR_INVALID_ARG);

    ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
    expect_all_sentinel(d_slot_out);
    expect_all_sentinel(d_out_f32);
}

// =========================================================================
// 7B. UE4M3 Boundary Audit: 0x7E Ceiling, 0x01 Subnormal Floor & 0x00 Zero Row
// =========================================================================
TEST(MoeNvfp4GpuTest, Ue4m3BoundaryAuditZeroSubnormalCeiling) {
    ASSERT_EQ(moe_nvfp4_w4a4_grouped_prepare(), WARP_OK);
    ScopedStream stream;

    constexpr int32_t kE = 16;
    constexpr int32_t kTopK = 4;
    constexpr int64_t kH = 256LL;
    constexpr int64_t kI = 256LL;
    constexpr int64_t kM = 8LL;
    constexpr int32_t kBlockM = kMoeNvfp4GroupedBlockM32;

    uint32_t rng = 0x20261412U;
    const SyntheticNvfp4Experts experts = make_synthetic_experts(kE, kTopK, kH, kI, rng, false);
    std::vector<__nv_bfloat16> h_x = make_rand_bf16(static_cast<size_t>(kM * kH), rng, 0.5F);
    // Token 0 is an all-zero activation row; tokens 1..7 are non-zero.
    std::fill_n(h_x.begin(), static_cast<size_t>(kH), __float2bfloat16_rn(0.0F));
    const std::vector<__nv_bfloat16> h_x_zero(static_cast<size_t>(kM * kH),
                                              __float2bfloat16_rn(0.0F));
    const RoutingData routing = make_uniform_routing(kM, kE, kTopK, rng);

    const DevBuf<uint8_t> d_blobs(experts.host_blobs);
    const DevBuf<float> d_scales(experts.host_scales);
    const DevBuf<__nv_bfloat16> d_x(h_x);
    const DevBuf<__nv_bfloat16> d_x_zero(h_x_zero);
    const DevBuf<int32_t> d_idx(routing.indices);
    const DevBuf<float> d_w(routing.weights);

    const MoeAlignScratchLayout al = moe_align_scratch_layout(kM, kE, kTopK, kDefaultBlockM);
    DevBuf<uint8_t> d_asc(al.total_bytes);
    d_asc.fill_sentinel(kSentinelByte, stream.handle);
    MoeAlignWorkspace ws{};
    ASSERT_EQ(moe_align_and_split(d_idx.ptr, d_w.ptr, nullptr, nullptr, kM, kE, kTopK, 17LL,
                                  kDefaultBlockM, d_asc.ptr, d_asc.bytes(), nullptr, &ws,
                                  stream.handle),
              WARP_OK);
    ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

    std::vector<int32_t> h_sorted(static_cast<size_t>(al.max_padded_tokens), 0);
    ASSERT_EQ(cudaMemcpy(h_sorted.data(), ws.sorted_token_ids, h_sorted.size() * sizeof(int32_t),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);

    const MoeNvfp4ExpertTable tbl =
        make_moe_nvfp4_expert_table(experts.layout, d_blobs.ptr, nullptr, d_scales.ptr);
    DevBuf<__nv_bfloat16> d_slot_out(static_cast<size_t>(kM * kTopK * kH));
    DevBuf<float> d_out_f32(static_cast<size_t>(kM * kH));

    struct AuditCounts {
        size_t x_hits_0x7e = 0U;
        size_t x_hits_0x01 = 0U;
        size_t x_hits_gt_0x01 = 0U;
        size_t mid_hits_0x7e = 0U;
        size_t mid_hits_0x01 = 0U;
        size_t mid_hits_gt_0x01 = 0U;
        size_t zero_tok_mid_groups = 0U;
    };

    auto run_and_audit = [&](MoeNvfp4GroupedMode mode, float fixed_mid_gs, float fixed_in_gs,
                             const DevBuf<__nv_bfloat16>& x_buf, bool all_zero_input) {
        const MoeNvfp4GroupedScratchLayout gl =
            moe_nvfp4_grouped_scratch_layout(kM, kE, kTopK, kH, kI, kBlockM, mode);
        EXPECT_GT(gl.total_bytes, 0U);
        DevBuf<uint8_t> d_gsc(gl.total_bytes);
        d_gsc.fill_sentinel(kScaleSentinelByte, stream.handle);
        d_slot_out.fill_sentinel(kSentinelByte, stream.handle);
        d_out_f32.fill_sentinel(kSentinelByte, stream.handle);
        {
            const PdlScope pdl;
            EXPECT_EQ(moe_nvfp4_w4a4_grouped_layer(x_buf.ptr, tbl, ws, d_slot_out.ptr, kM, kH, kI,
                                                   kE, kTopK, MoeActivation::SwiGlu, mode, kBlockM,
                                                   false, d_gsc.ptr, d_gsc.bytes(), stream.handle,
                                                   fixed_mid_gs, fixed_in_gs),
                      WARP_OK);
            EXPECT_EQ(moe_weighted_finalize_f32(d_slot_out.ptr, d_idx.ptr, d_w.ptr, nullptr,
                                                nullptr, d_out_f32.ptr, kM, kH, kE, kTopK,
                                                stream.handle),
                      WARP_OK);
        }
        EXPECT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

        const auto h_gsc = d_gsc.download();
        const auto h_out = d_out_f32.download();
        for (size_t i = 0U; i < h_out.size(); ++i) {
            EXPECT_TRUE(std::isfinite(h_out[i]));
            if (all_zero_input || i < static_cast<size_t>(kH)) {
                uint32_t bits = 0U;
                std::memcpy(&bits, &h_out[i], sizeof(uint32_t));
                EXPECT_EQ(bits, 0U);
            }
        }

        AuditCounts counts{};
        const size_t h_groups = static_cast<size_t>(kH / kNvfp4GroupSize);
        for (int64_t tok = 0LL; tok < kM; ++tok) {
            for (size_t g = 0U; g < h_groups; ++g) {
                const uint8_t sc =
                    h_gsc[gl.x_scales_offset + (static_cast<size_t>(tok) * h_groups) + g];
                EXPECT_LE(sc, kNvfp4ScaleMax);
                if (all_zero_input || tok == 0LL) {
                    EXPECT_EQ(sc, kNvfp4ScalePad);
                } else {
                    if (sc == kNvfp4ScaleMax) {
                        ++counts.x_hits_0x7e;
                    } else if (sc == 0x01U) {
                        ++counts.x_hits_0x01;
                    }
                    if (sc > 0x01U) {
                        ++counts.x_hits_gt_0x01;
                    }
                }
            }
        }

        int32_t num_blocks = 0;
        std::memcpy(&num_blocks, h_gsc.data() + gl.num_blocks_offset, sizeof(int32_t));
        EXPECT_GT(num_blocks, 0);
        const auto* blk_sorted_bases =
            reinterpret_cast<const int32_t*>(h_gsc.data() + gl.blk_sorted_bases_offset);
        const auto* blk_m_counts =
            reinterpret_cast<const int32_t*>(h_gsc.data() + gl.blk_m_counts_offset);
        const size_t i_groups = static_cast<size_t>(kI / kNvfp4GroupSize);

        for (int32_t b = 0; b < num_blocks; ++b) {
            const int32_t m_cnt = blk_m_counts[b];
            const int32_t sorted_base = blk_sorted_bases[b];
            for (int32_t r = 0; r < kBlockM; ++r) {
                const bool is_tail = r >= m_cnt;
                const int32_t tok =
                    is_tail ? -1 : (h_sorted[static_cast<size_t>(sorted_base + r)] / kTopK);
                const size_t row_off = gl.mid_scales_offset +
                                       (((static_cast<size_t>(b) * static_cast<size_t>(kBlockM)) +
                                         static_cast<size_t>(r)) *
                                        i_groups);
                for (size_t g = 0U; g < i_groups; ++g) {
                    const uint8_t sc = h_gsc[row_off + g];
                    EXPECT_LE(sc, kNvfp4ScaleMax);
                    if (is_tail || all_zero_input || tok == 0) {
                        EXPECT_EQ(sc, kNvfp4ScalePad);
                        if (!is_tail && tok == 0) {
                            ++counts.zero_tok_mid_groups;
                        }
                    } else {
                        if (sc == kNvfp4ScaleMax) {
                            ++counts.mid_hits_0x7e;
                        } else if (sc == 0x01U) {
                            ++counts.mid_hits_0x01;
                        }
                        if (sc > 0x01U) {
                            ++counts.mid_hits_gt_0x01;
                        }
                    }
                }
            }
        }
        return counts;
    };

    // 1. Extreme low global scale (1e-6f): 0x7E ceiling hits occur; ZERO > 0x7E (0x7F NaN never).
    {
        const AuditCounts c =
            run_and_audit(MoeNvfp4GroupedMode::DirectNvfp4Epilogue, 1.0e-6F, 0.0F, d_x, false);
        EXPECT_GT(c.mid_hits_0x7e, 0U);
        EXPECT_GT(c.zero_tok_mid_groups, 0U);
    }
    {
        const AuditCounts c =
            run_and_audit(MoeNvfp4GroupedMode::DirectNvfp4Epilogue, 0.03125F, 1.0e-6F, d_x, false);
        EXPECT_GT(c.x_hits_0x7e, 0U);
    }

    // 2. Extreme high global scale (1e6f): 0x01 subnormal floor on non-zero groups.
    {
        const AuditCounts c =
            run_and_audit(MoeNvfp4GroupedMode::DirectNvfp4Epilogue, 1.0e6F, 0.0F, d_x, false);
        EXPECT_GT(c.mid_hits_0x01, 0U);
        EXPECT_EQ(c.mid_hits_gt_0x01, 0U);
        EXPECT_GT(c.zero_tok_mid_groups, 0U);
    }
    {
        const AuditCounts c =
            run_and_audit(MoeNvfp4GroupedMode::DirectNvfp4Epilogue, 0.03125F, 1.0e6F, d_x, false);
        EXPECT_GT(c.x_hits_0x01, 0U);
        EXPECT_EQ(c.x_hits_gt_0x01, 0U);
    }

    // 3. All-zero activation batch: every x_scale and mid_scale byte is 0x00 in both C1 and C2.
    (void)run_and_audit(MoeNvfp4GroupedMode::Bf16Intermediate, 0.0F, 0.0F, d_x_zero, true);
    (void)run_and_audit(MoeNvfp4GroupedMode::DirectNvfp4Epilogue, 0.03125F, 0.0F, d_x_zero, true);
}

// =========================================================================
// 7C. VirtualArena 2 MiB Straddle + Trailing PROT_READ Zero-Page Guard
// =========================================================================
TEST(MoeNvfp4GpuTest, VirtualArenaZeroPageStraddleAndZeroHotToken) {
    ASSERT_EQ(moe_nvfp4_w4a16_tile_prepare(), WARP_OK);
    ASSERT_EQ(moe_nvfp4_w4a4_grouped_prepare(), WARP_OK);

    auto ops_out = make_cuda_vmm_driver_ops(0);
    ASSERT_TRUE(ops_out.ok()) << ops_out.error;
    const VmmDriverOps ops = *ops_out.value;

    vmm_test::ScopedCudaStream stream;
    ASSERT_EQ(stream.create_non_blocking(), cudaSuccess);

    constexpr int32_t kE = 256;
    constexpr int32_t kTopK = 8;
    constexpr int64_t kH = 2048LL;
    constexpr int64_t kI = 512LL;
    constexpr int32_t kHotSlots = 32;
    constexpr int64_t kM = 4LL;
    constexpr float kFixedMidGs = 0.03125F;

    uint32_t rng = 0x20261413U;
    const SyntheticNvfp4Experts experts = make_synthetic_experts(kE, kTopK, kH, kI, rng);
    const MoeExpertBlobLayout& layout = experts.layout;
    ASSERT_EQ(layout.blob_stride_bytes, 1769472ULL);

    // 32 hot slots * 1,769,472 B == 56,623,104 B == 27 * 2 MiB exactly:
    //   - Slot 1 straddles the 2 MiB cuMemMap boundary (1,769,472 < 2,097,152 < 3,538,944).
    //   - Slot 31 ends at exact byte 27 * 2 MiB, abutting the trailing PROT_READ Zero-Page.
    const size_t hot_bytes =
        static_cast<size_t>(kHotSlots) * static_cast<size_t>(layout.blob_stride_bytes);
    const size_t mapped_pages = (hot_bytes + kVmmPageBytes - 1U) / kVmmPageBytes;
    ASSERT_EQ(mapped_pages, 27U);
    ASSERT_EQ(hot_bytes, mapped_pages * kVmmPageBytes);
    ASSERT_LT(layout.blob_stride_bytes, kVmmPageBytes);
    ASSERT_GT(2ULL * layout.blob_stride_bytes, kVmmPageBytes);

    PhysicalPageReservoirConfig res_cfg;
    res_cfg.max_pages = mapped_pages + 2ULL;
    res_cfg.init_stream = stream.handle();
    auto res_out = PhysicalPageReservoir::create(ops, std::move(res_cfg));
    ASSERT_TRUE(res_out.ok()) << res_out.error;
    auto& reservoir = **res_out.value;

    StreamQuiescer quiescer(ops);
    vmm_test::ScopedStreamRegistration stream_reg(quiescer, stream.handle());
    ASSERT_EQ(stream_reg.register_now(), WARP_OK);

    auto arena_out =
        VirtualArena::create(reservoir, quiescer,
                             VirtualArenaConfig{.virtual_bytes = mapped_pages * kVmmPageBytes,
                                                .trailing_guard_pages = 1U,
                                                .internal_guard_pages = {}});
    ASSERT_TRUE(arena_out.ok()) << arena_out.error;
    VirtualArena arena = std::move(*arena_out.value);
    for (size_t p = 0U; p < mapped_pages; ++p) {
        ASSERT_EQ(arena.map_page(p), WARP_OK);
    }

    // Map experts 16..47 into VA_MoE slots 0..31 (and identical contiguous cudaMalloc buffer for
    // bit-exact parity check). Experts 0..15 and 48..255 remain cold (-1).
    std::vector<int32_t> h_slot(static_cast<size_t>(kE), kMoeColdSlot);
    std::vector<uint8_t> resident_mask(static_cast<size_t>(kE), 0U);
    std::vector<uint8_t> h_hot_contig(hot_bytes, 0U);
    for (int32_t s = 0; s < kHotSlots; ++s) {
        const int32_t e = 16 + s;
        h_slot[static_cast<size_t>(e)] = s;
        resident_mask[static_cast<size_t>(e)] = 1U;
        const size_t slot_off =
            static_cast<size_t>(s) * static_cast<size_t>(layout.blob_stride_bytes);
        std::memcpy(h_hot_contig.data() + slot_off, experts.expert_blob(e),
                    static_cast<size_t>(layout.blob_stride_bytes));
        ASSERT_EQ(cudaMemcpyAsync(vmm_test::device_ptr_cast<uint8_t>(arena.base_va()) + slot_off,
                                  experts.expert_blob(e),
                                  static_cast<size_t>(layout.blob_stride_bytes),
                                  cudaMemcpyHostToDevice, stream.get()),
                  cudaSuccess);
    }
    ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

    // 4 tokens exercising 0/8 hot, slot 1 (2 MiB straddle), slots 2 & 4 (4/8 MiB straddles),
    // and slot 31 (exact trailing PROT_READ Zero-Page abutment):
    RoutingData routing;
    routing.indices = {
        0,  1,  2,  3,  4,  5,  6,  7,  // tok 0: 0/8 hot (bit-exact +0.0f)
        0,  17, 1,  18, 2,  20, 3,  47, // tok 1: 4/8 hot (slots 1, 2, 4, 31)
        16, 17, 18, 20, 44, 45, 46, 47, // tok 2: 8/8 hot (includes slot 1 & slot 31)
        8,  9,  10, 11, 12, 13, 14, 47, // tok 3: 1/8 hot (7 cold + slot 31 abutting Zero-Page)
    };
    routing.weights.assign(static_cast<size_t>(kM * kTopK), 0.125F);
    const std::vector<__nv_bfloat16> h_x = make_rand_bf16(static_cast<size_t>(kM * kH), rng, 0.5F);

    DeqExpertCache cache(experts);
    std::vector<double> ref_gpu;
    std::vector<double> ref_cpu;
    std::vector<double> ref_total;
    ref_gpu.reserve(static_cast<size_t>(kM * kH));
    ref_cpu.reserve(static_cast<size_t>(kM * kH));
    ref_total.reserve(static_cast<size_t>(kM * kH));
    for (int64_t tok = 0LL; tok < kM; ++tok) {
        const auto g = ref_token_moe_f64(h_x, routing, cache, &resident_mask, tok, kH, kI, kTopK,
                                         MoeActivation::SwiGlu, true);
        const auto c = ref_token_moe_f64(h_x, routing, cache, &resident_mask, tok, kH, kI, kTopK,
                                         MoeActivation::SwiGlu, false);
        const auto t = ref_token_moe_f64(h_x, routing, cache, nullptr, tok, kH, kI, kTopK,
                                         MoeActivation::SwiGlu);
        ref_gpu.insert(ref_gpu.end(), g.begin(), g.end());
        ref_cpu.insert(ref_cpu.end(), c.begin(), c.end());
        ref_total.insert(ref_total.end(), t.begin(), t.end());
    }

    const DevBuf<uint8_t> d_contig_blobs(h_hot_contig);
    const DevBuf<float> d_scales(experts.host_scales);
    const DevBuf<__nv_bfloat16> d_x(h_x);
    const DevBuf<int32_t> d_idx(routing.indices);
    const DevBuf<float> d_w(routing.weights);
    const DevBuf<int32_t> d_slot(h_slot);

    const MoeAlignScratchLayout al = moe_align_scratch_layout(kM, kE, kTopK, kDefaultBlockM);
    DevBuf<uint8_t> d_asc(al.total_bytes);
    d_asc.fill_sentinel(kSentinelByte, stream.get());
    MoeAlignWorkspace ws{};
    ASSERT_EQ(moe_align_and_split(d_idx.ptr, d_w.ptr, d_slot.ptr, nullptr, kM, kE, kTopK, 17LL,
                                  kDefaultBlockM, d_asc.ptr, d_asc.bytes(), nullptr, &ws,
                                  stream.get()),
              WARP_OK);

    const MoeNvfp4ExpertTable vmm_tbl = make_moe_nvfp4_expert_table(
        layout, vmm_test::device_ptr_cast<const uint8_t>(arena.base_va()), d_slot.ptr,
        d_scales.ptr);
    const MoeNvfp4ExpertTable contig_tbl =
        make_moe_nvfp4_expert_table(layout, d_contig_blobs.ptr, d_slot.ptr, d_scales.ptr);

    const int sm_count = query_sm_count();
    const MoeNvfp4TileScratchLayout tl =
        moe_nvfp4_tile_scratch_layout(kM, kE, kTopK, kH, kI, sm_count);
    const MoeNvfp4GroupedScratchLayout gl_c1 = moe_nvfp4_grouped_scratch_layout(
        kM, kE, kTopK, kH, kI, kMoeNvfp4GroupedBlockM32, MoeNvfp4GroupedMode::Bf16Intermediate);
    const MoeNvfp4GroupedScratchLayout gl_c2 = moe_nvfp4_grouped_scratch_layout(
        kM, kE, kTopK, kH, kI, kMoeNvfp4GroupedBlockM32, MoeNvfp4GroupedMode::DirectNvfp4Epilogue);
    DevBuf<uint8_t> d_tsc(tl.total_bytes);
    DevBuf<uint8_t> d_gsc(std::max(gl_c1.total_bytes, gl_c2.total_bytes));
    DevBuf<__nv_bfloat16> d_slot_out(static_cast<size_t>(kM * kTopK * kH));
    DevBuf<float> d_out_vmm(static_cast<size_t>(kM * kH));
    DevBuf<float> d_out_contig(static_cast<size_t>(kM * kH));

    auto verify_vmm_vs_contig_and_oracle = [&](const char* label, double min_gpu_cos,
                                               double min_tot_cos) {
        ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
        const auto vmm_got = d_out_vmm.download();
        const auto contig_got = d_out_contig.download();
        ASSERT_EQ(std::memcmp(vmm_got.data(), contig_got.data(), d_out_vmm.bytes()), 0)
            << label << " VirtualArena vs contiguous cudaMalloc mismatch";

        for (int64_t h = 0LL; h < kH; ++h) {
            uint32_t bits = 0U;
            std::memcpy(&bits, &vmm_got[static_cast<size_t>(h)], sizeof(uint32_t));
            ASSERT_EQ(bits, 0U) << label << " tok0 (0/8 hot) non-zero at h=" << h;
        }

        std::vector<double> gpu_d(vmm_got.size());
        std::vector<double> tot_d(vmm_got.size());
        for (size_t i = 0U; i < vmm_got.size(); ++i) {
            ASSERT_TRUE(std::isfinite(vmm_got[i])) << label << " non-finite at " << i;
            gpu_d[i] = static_cast<double>(vmm_got[i]);
            tot_d[i] = static_cast<double>(vmm_got[i] + static_cast<float>(ref_cpu[i]));
        }
        EXPECT_GT(compute_cosine_f64(ref_gpu, gpu_d), min_gpu_cos) << label << " y_gpu";
        EXPECT_GT(compute_cosine_f64(ref_total, tot_d), min_tot_cos) << label << " y_total";
    };

    // 1. W4A16 moe_tile over VirtualArena + Zero-Page.
    auto run_w4a16 = [&](const MoeNvfp4ExpertTable& tbl, DevBuf<float>& out_buf) {
        d_tsc.fill_sentinel(kSentinelByte, stream.get());
        d_slot_out.fill_sentinel(kSentinelByte, stream.get());
        out_buf.fill_sentinel(kSentinelByte, stream.get());
        const PdlScope pdl;
        ASSERT_EQ(moe_nvfp4_w4a16_tile_layer(d_x.ptr, tbl, ws, d_slot_out.ptr, kM, kH, kI, kE,
                                             kTopK, MoeActivation::SwiGlu, sm_count, false,
                                             d_tsc.ptr, d_tsc.bytes(), stream.get()),
                  WARP_OK);
        ASSERT_EQ(moe_weighted_finalize_f32(d_slot_out.ptr, d_idx.ptr, d_w.ptr, d_slot.ptr, nullptr,
                                            out_buf.ptr, kM, kH, kE, kTopK, stream.get()),
                  WARP_OK);
    };
    run_w4a16(vmm_tbl, d_out_vmm);
    run_w4a16(contig_tbl, d_out_contig);
    verify_vmm_vs_contig_and_oracle("W4A16_NVFP4_VMM", 0.9999, 0.9999);

    // 2. W4A4 grouped (C1 & C2) over VirtualArena + Zero-Page.
    for (const MoeNvfp4GroupedMode mode :
         {MoeNvfp4GroupedMode::Bf16Intermediate, MoeNvfp4GroupedMode::DirectNvfp4Epilogue}) {
        const float mid_gs =
            (mode == MoeNvfp4GroupedMode::DirectNvfp4Epilogue) ? kFixedMidGs : 0.0F;
        auto run_w4a4 = [&](const MoeNvfp4ExpertTable& tbl, DevBuf<float>& out_buf) {
            d_gsc.fill_sentinel(kScaleSentinelByte, stream.get());
            d_slot_out.fill_sentinel(kSentinelByte, stream.get());
            out_buf.fill_sentinel(kSentinelByte, stream.get());
            const PdlScope pdl;
            ASSERT_EQ(moe_nvfp4_w4a4_grouped_layer(d_x.ptr, tbl, ws, d_slot_out.ptr, kM, kH, kI, kE,
                                                   kTopK, MoeActivation::SwiGlu, mode,
                                                   kMoeNvfp4GroupedBlockM32, false, d_gsc.ptr,
                                                   d_gsc.bytes(), stream.get(), mid_gs),
                      WARP_OK);
            ASSERT_EQ(moe_weighted_finalize_f32(d_slot_out.ptr, d_idx.ptr, d_w.ptr, d_slot.ptr,
                                                nullptr, out_buf.ptr, kM, kH, kE, kTopK,
                                                stream.get()),
                      WARP_OK);
        };
        run_w4a4(vmm_tbl, d_out_vmm);
        run_w4a4(contig_tbl, d_out_contig);
        verify_vmm_vs_contig_and_oracle((mode == MoeNvfp4GroupedMode::Bf16Intermediate)
                                            ? "W4A4_C1_NVFP4_VMM"
                                            : "W4A4_C2_NVFP4_VMM",
                                        0.98, 0.985);
    }
}

// =========================================================================
// 8. Empirical A/B Gate C Benchmark (256 x 512x2048 top-8, L2Flush)
// =========================================================================
TEST(MoeNvfp4GpuTest, EmpiricalGateCBenchmarkL2Flush) {
    ASSERT_EQ(moe_nvfp4_w4a4_grouped_prepare(), WARP_OK);
    ScopedStream stream;
    ScopedEvent ev_start;
    ScopedEvent ev_stop;

    int l2_bytes = 0;
    ASSERT_EQ(cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, 0), cudaSuccess);
    L2Flush l2_flush(static_cast<uint64_t>(l2_bytes));
    ASSERT_TRUE(l2_flush.valid());
    const double peak_fp4_tops = query_fp4_peak_tops();

    constexpr int32_t kE = 256;
    constexpr int32_t kTopK = 8;
    constexpr int64_t kH = 2048LL;
    constexpr int64_t kI = 512LL;
    constexpr int64_t kMaxM = 512LL;
    constexpr float kFixedMidGs = 0.03125F;
    constexpr int kWarmup = 5;
    constexpr int kIters = 20;

    uint32_t rng = 0x20261408U;
    const SyntheticNvfp4Experts experts = make_synthetic_experts(kE, kTopK, kH, kI, rng, false);
    const std::vector<__nv_bfloat16> h_x =
        make_rand_bf16(static_cast<size_t>(kMaxM * kH), rng, 0.5F);

    const DevBuf<uint8_t> d_blobs(experts.host_blobs);
    const DevBuf<float> d_scales(experts.host_scales);
    const DevBuf<__nv_bfloat16> d_x(h_x);
    const MoeNvfp4ExpertTable tbl =
        make_moe_nvfp4_expert_table(experts.layout, d_blobs.ptr, nullptr, d_scales.ptr);

    const MoeAlignScratchLayout max_al = moe_align_scratch_layout(kMaxM, kE, kTopK, kDefaultBlockM);
    const MoeNvfp4GroupedScratchLayout max_gl_c1_64 = moe_nvfp4_grouped_scratch_layout(
        kMaxM, kE, kTopK, kH, kI, kMoeNvfp4GroupedBlockM64, MoeNvfp4GroupedMode::Bf16Intermediate);
    const MoeNvfp4GroupedScratchLayout max_gl_c1_32 = moe_nvfp4_grouped_scratch_layout(
        128LL, kE, kTopK, kH, kI, kMoeNvfp4GroupedBlockM32, MoeNvfp4GroupedMode::Bf16Intermediate);
    DevBuf<uint8_t> d_asc(max_al.total_bytes);
    DevBuf<uint8_t> d_gsc(std::max(max_gl_c1_64.total_bytes, max_gl_c1_32.total_bytes));
    DevBuf<__nv_bfloat16> d_slot_out(static_cast<size_t>(kMaxM * kTopK * kH));
    DevBuf<__nv_bfloat16> d_out_bf16(static_cast<size_t>(kMaxM * kH));

    auto measure_median_us = [&](auto&& launch_fn) -> double {
        for (int i = 0; i < kWarmup; ++i) {
            EXPECT_EQ(l2_flush.flush(stream.handle), cudaSuccess);
            launch_fn();
        }
        EXPECT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

        std::vector<double> samples_us;
        samples_us.reserve(kIters);
        for (int i = 0; i < kIters; ++i) {
            EXPECT_EQ(l2_flush.flush(stream.handle), cudaSuccess);
            EXPECT_EQ(cudaEventRecord(ev_start.handle, stream.handle), cudaSuccess);
            launch_fn();
            EXPECT_EQ(cudaEventRecord(ev_stop.handle, stream.handle), cudaSuccess);
            EXPECT_EQ(cudaEventSynchronize(ev_stop.handle), cudaSuccess);
            float ms = 0.0F;
            EXPECT_EQ(cudaEventElapsedTime(&ms, ev_start.handle, ev_stop.handle), cudaSuccess);
            samples_us.push_back(static_cast<double>(ms) * 1000.0);
        }
        std::sort(samples_us.begin(), samples_us.end());
        return samples_us[samples_us.size() / 2U];
    };

    std::printf("\n[GATE_C] Empirical A/B Gate C: 256 x 512x2048 top-8 SwiGLU "
                "(L2Flush=%zu MiB, peak_FP4=%.1f TOPS)\n",
                l2_flush.bytes() / (1024U * 1024U), peak_fp4_tops);

    constexpr std::array<int64_t, 4U> kMValues = {64LL, 128LL, 256LL, 512LL};
    int c2_wins = 0;
    int total_cases = 0;

    for (const bool is_zipf : {false, true}) {
        const char* dist_name = is_zipf ? "zipf" : "uniform";
        for (const int64_t m : kMValues) {
            const RoutingData routing = is_zipf ? make_zipf_routing(m, kE, kTopK, 1.1, rng)
                                                : make_uniform_routing(m, kE, kTopK, rng);
            const DevBuf<int32_t> d_idx(routing.indices);
            const DevBuf<float> d_w(routing.weights);

            MoeAlignWorkspace ws{};
            ASSERT_EQ(moe_align_and_split(d_idx.ptr, d_w.ptr, nullptr, nullptr, m, kE, kTopK, 17LL,
                                          kDefaultBlockM, d_asc.ptr, d_asc.bytes(), nullptr, &ws,
                                          stream.handle),
                      WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

            const int32_t bm = (m <= 128LL) ? kMoeNvfp4GroupedBlockM32 : kMoeNvfp4GroupedBlockM64;
            const double flops = 6.0 * static_cast<double>(m) * static_cast<double>(kTopK) *
                                 static_cast<double>(kI) * static_cast<double>(kH);

            auto run_c1 = [&]() {
                const PdlScope pdl;
                EXPECT_EQ(moe_nvfp4_w4a4_grouped_layer(
                              d_x.ptr, tbl, ws, d_slot_out.ptr, m, kH, kI, kE, kTopK,
                              MoeActivation::SwiGlu, MoeNvfp4GroupedMode::Bf16Intermediate, bm,
                              false, d_gsc.ptr, d_gsc.bytes(), stream.handle, 0.0F),
                          WARP_OK);
                EXPECT_EQ(moe_weighted_finalize_bf16(d_slot_out.ptr, d_idx.ptr, d_w.ptr, nullptr,
                                                     nullptr, d_out_bf16.ptr, m, kH, kE, kTopK,
                                                     stream.handle),
                          WARP_OK);
            };
            auto run_c2 = [&]() {
                const PdlScope pdl;
                EXPECT_EQ(moe_nvfp4_w4a4_grouped_layer(
                              d_x.ptr, tbl, ws, d_slot_out.ptr, m, kH, kI, kE, kTopK,
                              MoeActivation::SwiGlu, MoeNvfp4GroupedMode::DirectNvfp4Epilogue, bm,
                              false, d_gsc.ptr, d_gsc.bytes(), stream.handle, kFixedMidGs),
                          WARP_OK);
                EXPECT_EQ(moe_weighted_finalize_bf16(d_slot_out.ptr, d_idx.ptr, d_w.ptr, nullptr,
                                                     nullptr, d_out_bf16.ptr, m, kH, kE, kTopK,
                                                     stream.handle),
                          WARP_OK);
            };

            const double c1_us = measure_median_us(run_c1);
            const double c2_us = measure_median_us(run_c2);
            const double c1_tops = flops / (c1_us * 1.0e6);
            const double c2_tops = flops / (c2_us * 1.0e6);
            const double c1_mfu = (c1_tops / peak_fp4_tops) * 100.0;
            const double c2_mfu = (c2_tops / peak_fp4_tops) * 100.0;
            const double speedup = c1_us / c2_us;
            const char* winner = (c2_us < c1_us) ? "C2" : "C1";
            if (c2_us < c1_us) {
                ++c2_wins;
            }
            ++total_cases;

            std::printf("[GATE_C] dist=%-7s M=%3lld bm=%2d | "
                        "C1=%7.1f us (%6.1f TOPS, %5.2f%% MFU) | "
                        "C2=%7.1f us (%6.1f TOPS, %5.2f%% MFU) | "
                        "speedup=%.3fx | winner=%s\n",
                        dist_name, static_cast<long long>(m), bm, c1_us, c1_tops, c1_mfu, c2_us,
                        c2_tops, c2_mfu, speedup, winner);

            EXPECT_GT(c1_us, 0.0);
            EXPECT_GT(c2_us, 0.0);
        }
    }

    std::printf("[GATE_C] Summary: C2 won %d/%d cases -> overall winner=%s\n", c2_wins, total_cases,
                (c2_wins * 2 >= total_cases) ? "C2 (DirectNvfp4Epilogue)"
                                             : "C1 (Bf16Intermediate)");
}

} // namespace
} // namespace warp::kernels
