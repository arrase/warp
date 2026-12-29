#include "l2_flush.hpp"
#include "vmm_test_helpers.cuh"
#include "warp/core/memory_governor.hpp"
#include "warp/cublaslt_executor.hpp"
#include "warp/kernels/moe_dispatch.hpp"
#include "warp/kernels/moe_gemm.hpp"
#include "warp/kernels/moe_int4_gemm.hpp"
#include "warp/kernels/moe_nvfp4_gemm.hpp"
#include "warp/moe_layout.hpp"
#include "warp/pdl_state.hpp"
#include "warp/vmm.hpp"
#include "warp/vmm_arenas.hpp"
#include "warp/vmm_moe_arena.hpp"
#include "warp/warp_format.hpp"
#include "warp/warp_loader.hpp"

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
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

namespace warp::kernels {
namespace {

constexpr int kSentinelByte = 0xA5;
constexpr size_t kCublasLtWorkspaceBytes = 32ULL * 1024ULL * 1024ULL;
constexpr float kDefaultRouterEps = 1.0e-6F;
constexpr float kNvfp4FixedMidGs = 0.03125F;
constexpr double kGeluSqrt2OverPi = 0.79788456080286535588;
constexpr double kGeluCubicCoeff = 0.044715;

constexpr int32_t kInt4E = 128;
constexpr int32_t kInt4TopK = 8;
constexpr int64_t kInt4H = 2816LL;
constexpr int64_t kInt4I = 704LL;

constexpr int32_t kNvfp4E = 256;
constexpr int32_t kNvfp4TopK = 8;
constexpr int64_t kNvfp4H = 2048LL;
constexpr int64_t kNvfp4I = 512LL;

__global__ void test_accum_f32_kernel(float* dst, const float* src, size_t count) {
    const size_t idx = (static_cast<size_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    if (idx < count) {
        dst[idx] += src[idx];
    }
}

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

    void upload_async(const std::vector<T>& src, cudaStream_t stream) const {
        ASSERT_EQ(src.size(), count);
        if (count == 0U) {
            return;
        }
        ASSERT_EQ(cudaMemcpyAsync(ptr, src.data(), bytes(), cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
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

    [[nodiscard]] VmmStreamHandle vmm_handle() const noexcept {
        return reinterpret_cast<VmmStreamHandle>(handle);
    }
};

struct ScopedEvent {
    cudaEvent_t handle = nullptr;
    explicit ScopedEvent(unsigned int flags = cudaEventDefault) {
        EXPECT_EQ(cudaEventCreateWithFlags(&handle, flags), cudaSuccess);
    }
    ~ScopedEvent() {
        if (handle != nullptr) {
            (void)cudaEventDestroy(handle);
        }
    }
    ScopedEvent(const ScopedEvent&) = delete;
    ScopedEvent& operator=(const ScopedEvent&) = delete;
};

struct ScopedPinnedWorklist {
    CpuColdWorklist* ptr = nullptr;
    ScopedPinnedWorklist() {
        void* raw = nullptr;
        EXPECT_EQ(cudaHostAlloc(&raw, sizeof(CpuColdWorklist), cudaHostAllocMapped), cudaSuccess);
        ptr = static_cast<CpuColdWorklist*>(raw);
    }
    ~ScopedPinnedWorklist() {
        if (ptr != nullptr) {
            (void)cudaFreeHost(ptr);
        }
    }
    void fill_sentinel() const {
        std::memset(static_cast<void*>(ptr), kSentinelByte, sizeof(CpuColdWorklist));
    }
    ScopedPinnedWorklist(const ScopedPinnedWorklist&) = delete;
    ScopedPinnedWorklist& operator=(const ScopedPinnedWorklist&) = delete;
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

template <typename T>
void expect_all_sentinel(const DevBuf<T>& buf, const char* label, int byte_val = kSentinelByte) {
    const std::vector<T> data = buf.download();
    const auto* raw = reinterpret_cast<const uint8_t*>(data.data());
    const size_t nbytes = buf.bytes();
    for (size_t i = 0U; i < nbytes; ++i) {
        if (raw[i] != static_cast<uint8_t>(byte_val)) {
            ADD_FAILURE() << label << " modified at byte " << i << ": got 0x" << std::hex
                          << static_cast<unsigned>(raw[i]) << " expected 0x"
                          << static_cast<unsigned>(byte_val);
            return;
        }
    }
}

[[nodiscard]] int device_sm_count() {
    int sm = 0;
    EXPECT_EQ(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0), cudaSuccess);
    return sm;
}

[[nodiscard]] uint32_t xorshift32(uint32_t& state) noexcept {
    state ^= state << 13U;
    state ^= state >> 17U;
    state ^= state << 5U;
    return state;
}

[[nodiscard]] float rand_sym(uint32_t& state, float scale) noexcept {
    const float u = static_cast<float>(xorshift32(state) & 0x00FFFFFFU) / 16777216.0F;
    return ((2.0F * u) - 1.0F) * scale;
}

[[nodiscard]] float rand_pos(uint32_t& state, float lo, float hi) noexcept {
    const float u = static_cast<float>(xorshift32(state) & 0x00FFFFFFU) / 16777216.0F;
    return lo + ((hi - lo) * u);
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

[[nodiscard]] double gelu_pytorch_tanh_f64(double x) noexcept {
    const double inner = kGeluSqrt2OverPi * (x + (kGeluCubicCoeff * x * x * x));
    return 0.5 * x * (1.0 + std::tanh(inner));
}

[[nodiscard]] double silu_f64(double x) noexcept {
    if (x >= 0.0) {
        return x / (1.0 + std::exp(-x));
    }
    const double e = std::exp(x);
    return (x * e) / (1.0 + e);
}

[[nodiscard]] double apply_act_f64(MoeActivation act, double g, double u) noexcept {
    return (act == MoeActivation::GeGlu) ? (gelu_pytorch_tanh_f64(g) * u) : (silu_f64(g) * u);
}

[[nodiscard]] double cosine_similarity(const std::vector<double>& a, const std::vector<double>& b) {
    EXPECT_EQ(a.size(), b.size());
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (size_t i = 0U; i < a.size(); ++i) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if (na == 0.0 && nb == 0.0) {
        return 1.0;
    }
    if (na == 0.0 || nb == 0.0) {
        return 0.0;
    }
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

[[nodiscard]] MoeLayerGeometry make_int4_geom() noexcept {
    return MoeLayerGeometry{
        .hidden_size = kInt4H,
        .intermediate_size = kInt4I,
        .num_experts = kInt4E,
        .top_k = kInt4TopK,
        .codec = WarpCodec::INT4_SYM_G32,
        .activation = MoeActivation::GeGlu,
        .router_policy = MoeRouterPolicy::PreNormScaledSoftmax,
        .norm_topk_prob = true,
        .router_rms_eps = kDefaultRouterEps,
    };
}

[[nodiscard]] MoeLayerGeometry make_nvfp4_geom() noexcept {
    return MoeLayerGeometry{
        .hidden_size = kNvfp4H,
        .intermediate_size = kNvfp4I,
        .num_experts = kNvfp4E,
        .top_k = kNvfp4TopK,
        .codec = WarpCodec::NVFP4_PLANES,
        .activation = MoeActivation::SwiGlu,
        .router_policy = MoeRouterPolicy::SoftmaxTopK,
        .norm_topk_prob = true,
        .router_rms_eps = kDefaultRouterEps,
    };
}

[[nodiscard]] MoeBlobLayoutSpec make_blob_layout_spec(const MoeLayerGeometry& geom) noexcept {
    return MoeBlobLayoutSpec{
        .codec = geom.codec,
        .activation = geom.activation,
        .router_policy = geom.router_policy,
        .num_layers = 1U,
        .num_experts = static_cast<uint32_t>(geom.num_experts),
        .top_k = static_cast<uint32_t>(geom.top_k),
        .hidden_size = static_cast<uint32_t>(geom.hidden_size),
        .intermediate_size = static_cast<uint32_t>(geom.intermediate_size),
        .norm_topk_prob = geom.norm_topk_prob,
    };
}

[[nodiscard]] std::vector<__nv_bfloat16> make_bf16_input(int64_t m, int64_t hidden, uint32_t& rng,
                                                         float scale = 0.35F) {
    std::vector<__nv_bfloat16> x(static_cast<size_t>(m * hidden));
    for (__nv_bfloat16& v : x) {
        v = __float2bfloat16_rn(rand_sym(rng, scale));
    }
    return x;
}

[[nodiscard]] std::vector<__nv_bfloat16> make_router_proj(int32_t num_experts, int64_t h,
                                                          uint32_t& rng) {
    std::vector<__nv_bfloat16> proj(static_cast<size_t>(num_experts) * static_cast<size_t>(h));
    for (int32_t e = 0; e < num_experts; ++e) {
        const float bias = 0.025F * static_cast<float>((e % 17) - 8);
        for (int64_t c = 0LL; c < h; ++c) {
            proj[(static_cast<size_t>(e) * static_cast<size_t>(h)) + static_cast<size_t>(c)] =
                __float2bfloat16_rn(rand_sym(rng, 0.35F) + ((c == (e % h)) ? bias : 0.0F));
        }
    }
    return proj;
}

struct RoutingData {
    std::vector<int32_t> indices;
    std::vector<float> weights;
};

[[nodiscard]] RoutingData make_routing(int64_t m, int32_t num_experts, int32_t top_k, bool zipf,
                                       uint32_t& rng) {
    RoutingData rf;
    rf.indices.resize(static_cast<size_t>(m * top_k));
    rf.weights.resize(static_cast<size_t>(m * top_k));

    std::vector<double> cdf(static_cast<size_t>(num_experts), 0.0);
    if (zipf) {
        double total = 0.0;
        for (int32_t e = 0; e < num_experts; ++e) {
            total += 1.0 / std::pow(static_cast<double>(e + 1), 1.05);
            cdf[static_cast<size_t>(e)] = total;
        }
        for (double& v : cdf) {
            v /= total;
        }
    }

    std::vector<uint8_t> used(static_cast<size_t>(num_experts), 0U);
    for (int64_t t = 0LL; t < m; ++t) {
        std::fill(used.begin(), used.end(), 0U);
        float w_sum = 0.0F;
        for (int32_t s = 0; s < top_k; ++s) {
            int32_t picked = 0;
            if (!zipf) {
                picked = static_cast<int32_t>(xorshift32(rng) % static_cast<uint32_t>(num_experts));
            } else {
                const double u = static_cast<double>(xorshift32(rng) & 0x00FFFFFFU) / 16777216.0;
                const auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
                picked =
                    static_cast<int32_t>(std::min<ptrdiff_t>(it - cdf.begin(), num_experts - 1));
            }
            while (used[static_cast<size_t>(picked)] != 0U) {
                picked = (picked + 1) % num_experts;
            }
            used[static_cast<size_t>(picked)] = 1U;
            const float w = rand_pos(rng, 0.1F, 1.0F);
            const size_t idx = (static_cast<size_t>(t) * static_cast<size_t>(top_k)) + s;
            rf.indices[idx] = picked;
            rf.weights[idx] = w;
            w_sum += w;
        }
        for (int32_t s = 0; s < top_k; ++s) {
            rf.weights[(static_cast<size_t>(t) * static_cast<size_t>(top_k)) + s] /= w_sum;
        }
    }
    return rf;
}

// ---- Clean-room FP64 Router Oracle ----

[[nodiscard]] std::vector<double> ref_prenorm_scale_f64(const std::vector<__nv_bfloat16>& x_bf16,
                                                        const std::vector<float>& router_scale,
                                                        int64_t m, int64_t h, double eps) {
    std::vector<double> out(static_cast<size_t>(m * h), 0.0);
    const double inv_sqrt_h = 1.0 / std::sqrt(static_cast<double>(h));
    for (int64_t r = 0LL; r < m; ++r) {
        double ss = 0.0;
        for (int64_t c = 0LL; c < h; ++c) {
            const double v =
                static_cast<double>(__bfloat162float(x_bf16[static_cast<size_t>((r * h) + c)]));
            ss += v * v;
        }
        const double mean_sq = (ss / static_cast<double>(h)) + eps;
        const double inv_rms = (mean_sq > 0.0) ? (1.0 / std::sqrt(mean_sq)) : 0.0;
        for (int64_t c = 0LL; c < h; ++c) {
            const size_t idx = static_cast<size_t>((r * h) + c);
            const double v = static_cast<double>(__bfloat162float(x_bf16[idx]));
            out[idx] = (v * inv_rms) * static_cast<double>(router_scale[static_cast<size_t>(c)]) *
                       inv_sqrt_h;
        }
    }
    return out;
}

[[nodiscard]] double bf16_ulp(double val) noexcept {
    const double a = std::fabs(val);
    if (a == 0.0) {
        return std::ldexp(1.0, -133);
    }
    int exp = 0;
    (void)std::frexp(a, &exp);
    return std::ldexp(1.0, exp - 8);
}

[[nodiscard]] std::vector<double> ref_router_logits_f64(const std::vector<__nv_bfloat16>& x_bf16,
                                                        const std::vector<__nv_bfloat16>& proj_bf16,
                                                        const std::vector<float>* router_scale,
                                                        int64_t m, const MoeLayerGeometry& geom) {
    const int64_t h = geom.hidden_size;
    const int32_t e_cnt = geom.num_experts;
    std::vector<double> x_eff;
    if (geom.router_policy == MoeRouterPolicy::PreNormScaledSoftmax) {
        x_eff = ref_prenorm_scale_f64(x_bf16, *router_scale, m, h,
                                      static_cast<double>(geom.router_rms_eps));
    } else {
        x_eff.resize(static_cast<size_t>(m * h));
        for (size_t i = 0U; i < x_eff.size(); ++i) {
            x_eff[i] = static_cast<double>(__bfloat162float(x_bf16[i]));
        }
    }

    std::vector<double> logits(static_cast<size_t>(m * e_cnt), 0.0);
    for (int64_t r = 0LL; r < m; ++r) {
        for (int32_t e = 0; e < e_cnt; ++e) {
            double acc = 0.0;
            const size_t x_off = static_cast<size_t>(r * h);
            const size_t w_off = static_cast<size_t>(e) * static_cast<size_t>(h);
            for (int64_t c = 0LL; c < h; ++c) {
                acc += x_eff[x_off + static_cast<size_t>(c)] *
                       static_cast<double>(
                           __bfloat162float(proj_bf16[w_off + static_cast<size_t>(c)]));
            }
            logits[(static_cast<size_t>(r) * static_cast<size_t>(e_cnt)) + static_cast<size_t>(e)] =
                acc;
        }
    }
    return logits;
}

[[nodiscard]] RoutingData ref_topk_softmax_f64(const std::vector<double>& logits,
                                               const std::vector<float>* per_expert_scale,
                                               int64_t m, const MoeLayerGeometry& geom) {
    const int32_t e_cnt = geom.num_experts;
    const int32_t k_cnt = geom.top_k;
    RoutingData out;
    out.indices.resize(static_cast<size_t>(m * k_cnt));
    out.weights.resize(static_cast<size_t>(m * k_cnt));
    const bool renorm =
        (geom.router_policy == MoeRouterPolicy::PreNormScaledSoftmax) || geom.norm_topk_prob;
    std::vector<double> probs(static_cast<size_t>(e_cnt));
    std::vector<int32_t> order(static_cast<size_t>(e_cnt));

    for (int64_t r = 0LL; r < m; ++r) {
        const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(e_cnt);
        double max_l = -std::numeric_limits<double>::infinity();
        for (int32_t e = 0; e < e_cnt; ++e) {
            max_l = std::max(max_l, logits[row_off + static_cast<size_t>(e)]);
        }
        double sum_exp = 0.0;
        for (int32_t e = 0; e < e_cnt; ++e) {
            probs[static_cast<size_t>(e)] =
                std::exp(logits[row_off + static_cast<size_t>(e)] - max_l);
            sum_exp += probs[static_cast<size_t>(e)];
        }
        for (int32_t e = 0; e < e_cnt; ++e) {
            probs[static_cast<size_t>(e)] /= sum_exp;
        }
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            return probs[static_cast<size_t>(a)] > probs[static_cast<size_t>(b)];
        });
        double top_sum = 0.0;
        for (int32_t k = 0; k < k_cnt; ++k) {
            top_sum += probs[static_cast<size_t>(order[static_cast<size_t>(k)])];
        }
        const size_t dst = static_cast<size_t>(r * k_cnt);
        for (int32_t k = 0; k < k_cnt; ++k) {
            const int32_t eid = order[static_cast<size_t>(k)];
            double w = probs[static_cast<size_t>(eid)];
            if (renorm) {
                w /= top_sum;
            }
            if (per_expert_scale != nullptr) {
                w *= static_cast<double>((*per_expert_scale)[static_cast<size_t>(eid)]);
            }
            out.indices[dst + static_cast<size_t>(k)] = eid;
            out.weights[dst + static_cast<size_t>(k)] = static_cast<float>(w);
        }
    }
    return out;
}

// ---- INT4_SYM_G32 Synthetic Experts & Clean-Room FP64 Oracle ----

void fill_int4_matrix(uint8_t* codes, uint16_t* scales, int64_t n, int64_t k, uint32_t& rng) {
    const int64_t k_groups = k / 32LL;
    const int64_t half_k = k / 2LL;
    for (int64_t row = 0LL; row < n; ++row) {
        uint8_t* wrow = codes + (static_cast<size_t>(row) * static_cast<size_t>(half_k));
        for (int64_t g = 0LL; g < k_groups; ++g) {
            const float sc = rand_pos(rng, 0.0012F, 0.0055F);
            scales[warp::int4_sym_g32_scale_index(
                static_cast<uint64_t>(row), static_cast<uint64_t>(g),
                static_cast<uint64_t>(k_groups))] = f32_to_f16_bits(sc);
            uint8_t* cgrp = wrow + (static_cast<size_t>(g) * 16U);
            for (int b = 0; b < 16; ++b) {
                cgrp[b] = static_cast<uint8_t>(xorshift32(rng) & 0xFFU);
            }
        }
    }
}

void fill_int4_expert_blob(uint8_t* blob, const MoeExpertBlobLayout& layout, uint32_t& rng) {
    std::memset(blob, 0, static_cast<size_t>(layout.blob_stride_bytes));
    const auto h = static_cast<int64_t>(layout.hidden_size);
    const auto inter = static_cast<int64_t>(layout.intermediate_size);
    fill_int4_matrix(blob + layout.planes.gate_codes_offset,
                     reinterpret_cast<uint16_t*>(blob + layout.planes.gate_scales_offset), inter, h,
                     rng);
    fill_int4_matrix(blob + layout.planes.up_codes_offset,
                     reinterpret_cast<uint16_t*>(blob + layout.planes.up_scales_offset), inter, h,
                     rng);
    fill_int4_matrix(blob + layout.planes.down_codes_offset,
                     reinterpret_cast<uint16_t*>(blob + layout.planes.down_scales_offset), h, inter,
                     rng);
}

void ref_int4_matvec_f64(const double* x, const uint8_t* codes, const uint16_t* scales, int64_t n,
                         int64_t k, std::vector<double>& y_out) {
    const int64_t k_groups = k / 32LL;
    const int64_t half_k = k / 2LL;
    y_out.assign(static_cast<size_t>(n), 0.0);
    for (int64_t col = 0LL; col < n; ++col) {
        const uint8_t* wrow = codes + (static_cast<size_t>(col) * static_cast<size_t>(half_k));
        double acc = 0.0;
        for (int64_t g = 0LL; g < k_groups; ++g) {
            const uint16_t dw_bits = scales[warp::int4_sym_g32_scale_index(
                static_cast<uint64_t>(col), static_cast<uint64_t>(g),
                static_cast<uint64_t>(k_groups))];
            const double dw = static_cast<double>(f16_bits_to_f32(dw_bits));
            const uint8_t* cgrp = wrow + (static_cast<size_t>(g) * 16U);
            const double* xgrp = x + (static_cast<size_t>(g) * 32U);
            double g_acc = 0.0;
            for (int b = 0; b < 16; ++b) {
                const uint8_t packed = cgrp[b];
                const double q0 = static_cast<double>(static_cast<int>(packed & 0x0FU) - 8);
                const double q1 = static_cast<double>(static_cast<int>((packed >> 4U) & 0x0FU) - 8);
                g_acc += (xgrp[2 * b] * q0) + (xgrp[(2 * b) + 1] * q1);
            }
            acc += g_acc * dw;
        }
        y_out[static_cast<size_t>(col)] = acc;
    }
}

void ref_int4_single_expert_f64(const std::vector<double>& x_row, const uint8_t* blob,
                                const MoeExpertBlobLayout& layout, MoeActivation act,
                                std::vector<double>& down_out) {
    const auto h = static_cast<int64_t>(layout.hidden_size);
    const auto inter = static_cast<int64_t>(layout.intermediate_size);
    std::vector<double> gate_out;
    std::vector<double> up_out;
    std::vector<double> act_out(static_cast<size_t>(inter));
    ref_int4_matvec_f64(x_row.data(), blob + layout.planes.gate_codes_offset,
                        reinterpret_cast<const uint16_t*>(blob + layout.planes.gate_scales_offset),
                        inter, h, gate_out);
    ref_int4_matvec_f64(x_row.data(), blob + layout.planes.up_codes_offset,
                        reinterpret_cast<const uint16_t*>(blob + layout.planes.up_scales_offset),
                        inter, h, up_out);
    for (int64_t c = 0LL; c < inter; ++c) {
        act_out[static_cast<size_t>(c)] =
            apply_act_f64(act, gate_out[static_cast<size_t>(c)], up_out[static_cast<size_t>(c)]);
    }
    ref_int4_matvec_f64(act_out.data(), blob + layout.planes.down_codes_offset,
                        reinterpret_cast<const uint16_t*>(blob + layout.planes.down_scales_offset),
                        h, inter, down_out);
}

[[nodiscard]] std::vector<double>
ref_int4_rows_f64(const std::vector<__nv_bfloat16>& x_bf16, const std::vector<int32_t>& indices,
                  const std::vector<float>& weights, const uint8_t* host_blobs_base,
                  const MoeExpertBlobLayout& layout, MoeActivation act,
                  const std::vector<int64_t>& rows) {
    const auto h = static_cast<int64_t>(layout.hidden_size);
    const auto top_k = static_cast<int32_t>(layout.top_k);
    std::vector<double> y(rows.size() * static_cast<size_t>(h), 0.0);
    std::vector<double> x_row(static_cast<size_t>(h));
    std::vector<double> down_out;
    for (size_t ri = 0U; ri < rows.size(); ++ri) {
        const int64_t tok = rows[ri];
        for (int64_t c = 0LL; c < h; ++c) {
            x_row[static_cast<size_t>(c)] =
                static_cast<double>(__bfloat162float(x_bf16[static_cast<size_t>((tok * h) + c)]));
        }
        const size_t dst = ri * static_cast<size_t>(h);
        for (int32_t s = 0; s < top_k; ++s) {
            const size_t p = (static_cast<size_t>(tok) * static_cast<size_t>(top_k)) + s;
            const int32_t e = indices[p];
            const double w = static_cast<double>(weights[p]);
            const uint8_t* blob = host_blobs_base + (static_cast<size_t>(e) *
                                                     static_cast<size_t>(layout.blob_stride_bytes));
            ref_int4_single_expert_f64(x_row, blob, layout, act, down_out);
            for (int64_t c = 0LL; c < h; ++c) {
                y[dst + static_cast<size_t>(c)] += w * down_out[static_cast<size_t>(c)];
            }
        }
    }
    return y;
}

// CPU FP64 cold-expert evaluator strictly iterating over CpuColdWorklist using PinnedWarpArena.
[[nodiscard]] std::vector<float>
eval_int4_cold_worklist_f32(const std::vector<__nv_bfloat16>& x_bf16, const CpuColdWorklist& wl,
                            const MoeArena& arena, const MoeExpertBlobLayout& layout,
                            MoeActivation act, int64_t m) {
    const auto h = static_cast<int64_t>(layout.hidden_size);
    std::vector<double> accum(static_cast<size_t>(m * h), 0.0);
    std::vector<double> x_row(static_cast<size_t>(h));
    std::vector<double> down_out;

    for (uint32_t ci = 0U; ci < wl.num_cold_experts; ++ci) {
        const CpuColdExpertEntry& ent = wl.entries[ci];
        const auto* blob = reinterpret_cast<const uint8_t*>(
            arena.host_expert_ptr(0U, static_cast<uint32_t>(ent.expert_id)));
        EXPECT_NE(blob, nullptr);
        if (blob == nullptr) {
            continue;
        }
        for (uint8_t ti = 0U; ti < ent.token_count; ++ti) {
            const int64_t tok = static_cast<int64_t>(ent.token_ids[ti]);
            const double w = static_cast<double>(ent.weights[ti]);
            for (int64_t c = 0LL; c < h; ++c) {
                x_row[static_cast<size_t>(c)] = static_cast<double>(
                    __bfloat162float(x_bf16[static_cast<size_t>((tok * h) + c)]));
            }
            ref_int4_single_expert_f64(x_row, blob, layout, act, down_out);
            const size_t dst = static_cast<size_t>(tok * h);
            for (int64_t c = 0LL; c < h; ++c) {
                accum[dst + static_cast<size_t>(c)] += w * down_out[static_cast<size_t>(c)];
            }
        }
    }

    std::vector<float> out(accum.size());
    for (size_t i = 0U; i < accum.size(); ++i) {
        out[i] = static_cast<float>(accum[i]);
    }
    return out;
}

// ---- NVFP4_PLANES Synthetic Experts & Clean-Room FP64 Oracle ----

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

void fill_packed_nvfp4_plane(uint8_t* codes_dst, uint8_t* scales_dst, uint64_t rows, uint64_t cols,
                             uint32_t& rng) {
    const uint64_t code_bytes = rows * (cols / 2ULL);
    auto* codes_u32 = reinterpret_cast<uint32_t*>(codes_dst);
    for (size_t i = 0U; i < static_cast<size_t>(code_bytes / 4ULL); ++i) {
        codes_u32[i] = xorshift32(rng);
    }
    const uint64_t scale_bytes = warp::warp_nvfp4_scale_bytes(rows, cols);
    std::memset(scales_dst, kNvfp4ScalePad, static_cast<size_t>(scale_bytes));
    const uint64_t k_groups = cols / static_cast<uint64_t>(kNvfp4GroupSize);
    for (uint64_t r = 0ULL; r < rows; ++r) {
        for (uint64_t kg = 0ULL; kg < k_groups; ++kg) {
            const uint8_t sc = static_cast<uint8_t>(0x24U + (xorshift32(rng) % 21U));
            scales_dst[warp::warp_nvfp4_scale_index(r, kg, cols)] = sc;
        }
    }
}

void fill_nvfp4_expert_blob(uint8_t* blob, const MoeExpertBlobLayout& layout, uint32_t& rng) {
    std::memset(blob, 0, static_cast<size_t>(layout.blob_stride_bytes));
    fill_packed_nvfp4_plane(blob + layout.planes.gate_codes_offset,
                            blob + layout.planes.gate_scales_offset, layout.intermediate_size,
                            layout.hidden_size, rng);
    fill_packed_nvfp4_plane(blob + layout.planes.up_codes_offset,
                            blob + layout.planes.up_scales_offset, layout.intermediate_size,
                            layout.hidden_size, rng);
    fill_packed_nvfp4_plane(blob + layout.planes.down_codes_offset,
                            blob + layout.planes.down_scales_offset, layout.hidden_size,
                            layout.intermediate_size, rng);
}

[[nodiscard]] std::vector<float> make_nvfp4_expert_scales(int32_t num_experts, int64_t hidden_size,
                                                          int64_t intermediate_size,
                                                          uint32_t& rng) {
    std::vector<float> scales(static_cast<size_t>(num_experts) * 3U);
    const float h_norm = 1.0F / std::sqrt(static_cast<float>(hidden_size));
    const float i_norm = 1.0F / std::sqrt(static_cast<float>(intermediate_size));
    for (int32_t e = 0; e < num_experts; ++e) {
        scales[static_cast<size_t>((e * 3) + 0)] = rand_pos(rng, 1.5F * h_norm, 3.5F * h_norm);
        scales[static_cast<size_t>((e * 3) + 1)] = rand_pos(rng, 6.0F * h_norm, 14.0F * h_norm);
        scales[static_cast<size_t>((e * 3) + 2)] = rand_pos(rng, 0.4F * i_norm, 1.4F * i_norm);
    }
    return scales;
}

void ref_nvfp4_matvec_f64(const double* x, const uint8_t* codes, const uint8_t* scales,
                          double global_scale, int64_t rows, int64_t cols,
                          std::vector<double>& y_out) {
    const auto u_rows = static_cast<uint64_t>(rows);
    const auto u_cols = static_cast<uint64_t>(cols);
    const uint64_t k_groups = u_cols / static_cast<uint64_t>(kNvfp4GroupSize);
    y_out.assign(static_cast<size_t>(rows), 0.0);
    for (uint64_t r = 0ULL; r < u_rows; ++r) {
        double acc = 0.0;
        const size_t row_c_base = static_cast<size_t>(r * (u_cols / 2ULL));
        for (uint64_t kg = 0ULL; kg < k_groups; ++kg) {
            const uint8_t sc = scales[warp::warp_nvfp4_scale_index(r, kg, u_cols)];
            const double scale = decode_e4m3_f64(sc) * global_scale;
            const uint8_t* cptr = codes + row_c_base + static_cast<size_t>(kg * 8ULL);
            const double* xptr = x + static_cast<size_t>(kg * 16ULL);
            double g_acc = 0.0;
            for (size_t b = 0U; b < 8U; ++b) {
                const uint8_t packed = cptr[b];
                g_acc += (xptr[2U * b] * decode_e2m1_f64(packed & 0x0FU)) +
                         (xptr[(2U * b) + 1U] * decode_e2m1_f64((packed >> 4U) & 0x0FU));
            }
            acc += g_acc * scale;
        }
        y_out[static_cast<size_t>(r)] = acc;
    }
}

void ref_nvfp4_single_expert_f64(const std::vector<double>& x_row, const uint8_t* blob,
                                 const float* expert_scales_3, const MoeExpertBlobLayout& layout,
                                 MoeActivation act, std::vector<double>& down_out) {
    const auto h = static_cast<int64_t>(layout.hidden_size);
    const auto inter = static_cast<int64_t>(layout.intermediate_size);
    std::vector<double> gate_out;
    std::vector<double> up_out;
    std::vector<double> act_out(static_cast<size_t>(inter));
    ref_nvfp4_matvec_f64(x_row.data(), blob + layout.planes.gate_codes_offset,
                         blob + layout.planes.gate_scales_offset,
                         static_cast<double>(expert_scales_3[0]), inter, h, gate_out);
    ref_nvfp4_matvec_f64(x_row.data(), blob + layout.planes.up_codes_offset,
                         blob + layout.planes.up_scales_offset,
                         static_cast<double>(expert_scales_3[1]), inter, h, up_out);
    for (int64_t c = 0LL; c < inter; ++c) {
        act_out[static_cast<size_t>(c)] =
            apply_act_f64(act, gate_out[static_cast<size_t>(c)], up_out[static_cast<size_t>(c)]);
    }
    ref_nvfp4_matvec_f64(act_out.data(), blob + layout.planes.down_codes_offset,
                         blob + layout.planes.down_scales_offset,
                         static_cast<double>(expert_scales_3[2]), h, inter, down_out);
}

[[nodiscard]] std::vector<double>
ref_nvfp4_rows_f64(const std::vector<__nv_bfloat16>& x_bf16, const std::vector<int32_t>& indices,
                   const std::vector<float>& weights, const uint8_t* host_blobs_base,
                   const std::vector<float>& host_scales, const MoeExpertBlobLayout& layout,
                   MoeActivation act, const std::vector<int64_t>& rows) {
    const auto h = static_cast<int64_t>(layout.hidden_size);
    const auto top_k = static_cast<int32_t>(layout.top_k);
    std::vector<double> y(rows.size() * static_cast<size_t>(h), 0.0);
    std::vector<double> x_row(static_cast<size_t>(h));
    std::vector<double> down_out;
    for (size_t ri = 0U; ri < rows.size(); ++ri) {
        const int64_t tok = rows[ri];
        for (int64_t c = 0LL; c < h; ++c) {
            x_row[static_cast<size_t>(c)] =
                static_cast<double>(__bfloat162float(x_bf16[static_cast<size_t>((tok * h) + c)]));
        }
        const size_t dst = ri * static_cast<size_t>(h);
        for (int32_t s = 0; s < top_k; ++s) {
            const size_t p = (static_cast<size_t>(tok) * static_cast<size_t>(top_k)) + s;
            const int32_t e = indices[p];
            const double w = static_cast<double>(weights[p]);
            const uint8_t* blob = host_blobs_base + (static_cast<size_t>(e) *
                                                     static_cast<size_t>(layout.blob_stride_bytes));
            ref_nvfp4_single_expert_f64(x_row, blob, &host_scales[static_cast<size_t>(e) * 3U],
                                        layout, act, down_out);
            for (int64_t c = 0LL; c < h; ++c) {
                y[dst + static_cast<size_t>(c)] += w * down_out[static_cast<size_t>(c)];
            }
        }
    }
    return y;
}

[[nodiscard]] std::vector<float>
eval_nvfp4_cold_worklist_f32(const std::vector<__nv_bfloat16>& x_bf16, const CpuColdWorklist& wl,
                             const MoeArena& arena, const std::vector<float>& host_scales,
                             const MoeExpertBlobLayout& layout, MoeActivation act, int64_t m) {
    const auto h = static_cast<int64_t>(layout.hidden_size);
    std::vector<double> accum(static_cast<size_t>(m * h), 0.0);
    std::vector<double> x_row(static_cast<size_t>(h));
    std::vector<double> down_out;

    for (uint32_t ci = 0U; ci < wl.num_cold_experts; ++ci) {
        const CpuColdExpertEntry& ent = wl.entries[ci];
        const auto* blob = reinterpret_cast<const uint8_t*>(
            arena.host_expert_ptr(0U, static_cast<uint32_t>(ent.expert_id)));
        EXPECT_NE(blob, nullptr);
        if (blob == nullptr) {
            continue;
        }
        for (uint8_t ti = 0U; ti < ent.token_count; ++ti) {
            const int64_t tok = static_cast<int64_t>(ent.token_ids[ti]);
            const double w = static_cast<double>(ent.weights[ti]);
            for (int64_t c = 0LL; c < h; ++c) {
                x_row[static_cast<size_t>(c)] = static_cast<double>(
                    __bfloat162float(x_bf16[static_cast<size_t>((tok * h) + c)]));
            }
            ref_nvfp4_single_expert_f64(x_row, blob,
                                        &host_scales[static_cast<size_t>(ent.expert_id) * 3U],
                                        layout, act, down_out);
            const size_t dst = static_cast<size_t>(tok * h);
            for (int64_t c = 0LL; c < h; ++c) {
                accum[dst + static_cast<size_t>(c)] += w * down_out[static_cast<size_t>(c)];
            }
        }
    }

    std::vector<float> out(accum.size());
    for (size_t i = 0U; i < accum.size(); ++i) {
        out[i] = static_cast<float>(accum[i]);
    }
    return out;
}

[[nodiscard]] std::vector<int64_t> sample_row_indices(int64_t m) {
    if (m <= 8LL) {
        std::vector<int64_t> rows(static_cast<size_t>(m));
        std::iota(rows.begin(), rows.end(), 0LL);
        return rows;
    }
    return {0LL, 1LL, m / 3LL, (2LL * m) / 3LL, m - 1LL};
}

template <typename T>
[[nodiscard]] std::vector<double> extract_rows_f64(const std::vector<T>& mat, int64_t hidden,
                                                   const std::vector<int64_t>& rows) {
    std::vector<double> out;
    out.reserve(rows.size() * static_cast<size_t>(hidden));
    for (const int64_t r : rows) {
        const size_t base = static_cast<size_t>(r * hidden);
        for (int64_t c = 0LL; c < hidden; ++c) {
            if constexpr (std::is_same_v<T, __nv_bfloat16>) {
                out.push_back(static_cast<double>(__bfloat162float(mat[base + c])));
            } else {
                out.push_back(static_cast<double>(mat[base + c]));
            }
        }
    }
    return out;
}

// Builds a PinnedWarpArena filled with all synthetic INT4 or NVFP4 expert blobs (Gate A winner).
[[nodiscard]] PinnedWarpArena make_pinned_experts(const MoeExpertBlobLayout& layout,
                                                  uint32_t& rng) {
    auto arena_res =
        PinnedWarpArena::allocate_unregistered(static_cast<size_t>(layout.total_experts_bytes));
    EXPECT_TRUE(arena_res.ok()) << arena_res.error;
    PinnedWarpArena pinned = std::move(*arena_res.value);
    auto* raw = reinterpret_cast<uint8_t*>(pinned.data());
    for (uint32_t e = 0U; e < layout.num_experts; ++e) {
        uint8_t* blob =
            raw + (static_cast<size_t>(e) * static_cast<size_t>(layout.blob_stride_bytes));
        if (layout.codec == WarpCodec::INT4_SYM_G32) {
            fill_int4_expert_blob(blob, layout, rng);
        } else {
            fill_nvfp4_expert_blob(blob, layout, rng);
        }
    }
    auto reg_res = pinned.register_with_cuda(HostRegisterMode::Portable);
    EXPECT_TRUE(reg_res.ok()) << reg_res.error;
    return pinned;
}

// =========================================================================
// Test 1 (FIRST — before prepare()): Pre-prepare() > 48 KiB CUDA Graph
// capture rejection via moe_int4_dispatch_layer_bf16 (m = 16).
// =========================================================================
TEST(MoeE2eVmmGraphGpuTest, Test1UnpreparedInt4DispatchCudaGraphCaptureRejected) {
    ScopedStream stream;
    const int sm = device_sm_count();
    uint32_t rng = 0x14010001U;

    const MoeLayerGeometry geom = make_int4_geom();
    const MoeDispatchCalibration cal = default_moe_dispatch_calibration(sm);
    constexpr int64_t kM = 16LL;

    auto lay_res = compute_moe_blob_layout(make_blob_layout_spec(geom));
    ASSERT_TRUE(lay_res.ok()) << lay_res.error;
    const MoeExpertBlobLayout& blob_layout = *lay_res.value;

    // 4 small slots mapped via d_expert_slot to keep Test 1 lightweight while keeping full 2816x704.
    constexpr int32_t kHotSlots = 8;
    std::vector<uint8_t> h_blobs(static_cast<size_t>(kHotSlots) * blob_layout.blob_stride_bytes,
                                 0U);
    const DevBuf<uint8_t> d_blobs(h_blobs);
    std::vector<int32_t> h_slot(static_cast<size_t>(geom.num_experts), kMoeColdSlot);
    for (int32_t s = 0; s < kHotSlots; ++s) {
        h_slot[static_cast<size_t>(s)] = s;
    }
    const DevBuf<int32_t> d_slot(h_slot);
    const MoeInt4ExpertWeights w_desc =
        make_moe_int4_expert_weights(blob_layout, d_blobs.ptr, d_slot.ptr);

    DevBuf<MoeInt4SlotTmaDescs> d_tma(static_cast<size_t>(kHotSlots));
    ASSERT_EQ(moe_int4_encode_tma_table_slots(w_desc, kHotSlots, geom.hidden_size,
                                              geom.intermediate_size, d_tma.ptr, stream.handle),
              WARP_OK);

    const RoutingData rt = make_routing(kM, geom.num_experts, geom.top_k, false, rng);
    const DevBuf<__nv_bfloat16> d_x(make_bf16_input(kM, geom.hidden_size, rng));
    const DevBuf<int32_t> d_idx(rt.indices);
    const DevBuf<float> d_w(rt.weights);

    const MoeInt4DispatchScratchLayout sc_lay = moe_int4_dispatch_scratch_layout(kM, geom, cal);
    ASSERT_GT(sc_lay.total_bytes, 0U);
    DevBuf<uint8_t> d_scratch(sc_lay.total_bytes);
    DevBuf<__nv_bfloat16> d_out_bf16(static_cast<size_t>(kM * geom.hidden_size));
    d_scratch.fill_sentinel(kSentinelByte, stream.handle);
    d_out_bf16.fill_sentinel(kSentinelByte, stream.handle);
    ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

    const MoeInt4DispatchParams params{
        .x_bf16 = d_x.ptr,
        .topk_indices = d_idx.ptr,
        .topk_weights = d_w.ptr,
        .weights = w_desc,
        .d_tma_table = d_tma.ptr,
        .tma_indexed_by_expert = false,
        .m = kM,
        .geom = geom,
        .cal = cal,
        .scratch = d_scratch.ptr,
        .scratch_bytes = d_scratch.bytes(),
    };

    ScopedGraph graph;
    ASSERT_EQ(cudaStreamBeginCapture(stream.handle, cudaStreamCaptureModeThreadLocal), cudaSuccess);
    EXPECT_EQ(moe_int4_dispatch_layer_bf16(params, d_out_bf16.ptr, stream.handle),
              WARP_ERR_INVALID_ARG);
    ASSERT_EQ(cudaStreamEndCapture(stream.handle, &graph.handle), cudaSuccess);

    size_t num_nodes = 999U;
    ASSERT_EQ(cudaGraphGetNodes(graph.handle, nullptr, &num_nodes), cudaSuccess);
    EXPECT_EQ(num_nodes, 0U);

    expect_all_sentinel(d_scratch, "unprepared_int4_dispatch_scratch");
    expect_all_sentinel(d_out_bf16, "unprepared_int4_dispatch_out_bf16");
}

// =========================================================================
// Test 2: Full FULL_RESIDENT decode layer (moe_router_forward ->
// moe_{int4,nvfp4}_dispatch_layer_bf16) captured in a single cudaGraphExec_t
// with 0 D2H syncs, bit-exact replay vs eager, and FP64 oracle parity.
// =========================================================================
TEST(MoeE2eVmmGraphGpuTest, Test2FullResidentDecodeSingleCudaGraphAndOracleParity) {
    ASSERT_TRUE(CublasLtSession::shared().available());
    ASSERT_EQ(moe_int4_dispatch_prepare(64LL), WARP_OK);
    ASSERT_EQ(moe_nvfp4_dispatch_prepare(), WARP_OK);

    ScopedStream stream;
    const int sm = device_sm_count();
    const MoeDispatchCalibration cal = default_moe_dispatch_calibration(sm);
    uint32_t rng = 0x14020002U;

    DevBuf<std::byte> d_lt_ws(kCublasLtWorkspaceBytes);
    CublasLtPipelineState pipeline;
    ASSERT_EQ(pipeline.init(CublasLtSession::shared(), d_lt_ws.ptr, d_lt_ws.bytes()), WARP_OK);
    CublasLtExecutor executor;

    // ---- Part A: INT4_SYM_G32 (128 x 704x2816, PreNormScaledSoftmax + GeGLU) ----
    {
        const MoeLayerGeometry geom = make_int4_geom();
        auto lay_res = compute_moe_blob_layout(make_blob_layout_spec(geom));
        ASSERT_TRUE(lay_res.ok()) << lay_res.error;
        const MoeExpertBlobLayout& blob_layout = *lay_res.value;

        std::vector<uint8_t> h_blobs(static_cast<size_t>(blob_layout.total_experts_bytes));
        for (int32_t e = 0; e < geom.num_experts; ++e) {
            fill_int4_expert_blob(h_blobs.data() +
                                      (static_cast<size_t>(e) * blob_layout.blob_stride_bytes),
                                  blob_layout, rng);
        }
        const DevBuf<uint8_t> d_blobs(h_blobs);
        const MoeInt4ExpertWeights w_desc = make_moe_int4_expert_weights(blob_layout, d_blobs.ptr);
        DevBuf<MoeInt4SlotTmaDescs> d_tma(static_cast<size_t>(geom.num_experts));
        ASSERT_EQ(moe_int4_encode_tma_table_slots(w_desc, geom.num_experts, geom.hidden_size,
                                                  geom.intermediate_size, d_tma.ptr, stream.handle),
                  WARP_OK);

        const std::vector<__nv_bfloat16> h_proj =
            make_router_proj(geom.num_experts, geom.hidden_size, rng);
        std::vector<float> h_rscale(static_cast<size_t>(geom.hidden_size));
        std::vector<float> h_escale(static_cast<size_t>(geom.num_experts));
        for (float& s : h_rscale) {
            s = rand_pos(rng, 0.7F, 1.3F);
        }
        for (float& s : h_escale) {
            s = rand_pos(rng, 0.6F, 1.4F);
        }
        const DevBuf<__nv_bfloat16> d_proj(h_proj);
        const DevBuf<float> d_rscale(h_rscale);
        const DevBuf<float> d_escale(h_escale);

        const CublasLtAlgoKey key = make_moe_router_cublaslt_key(geom, CublasLtRegime::Decode);
        ASSERT_EQ(executor.prepare_one(pipeline, {.key = key, .weight_sample = d_proj.raw_bytes()},
                                       stream.handle),
                  WARP_OK);

        for (const int64_t m : {1LL, 8LL, 16LL}) {
            SCOPED_TRACE(::testing::Message() << "INT4 FULL_RESIDENT graph M=" << m);
            const std::vector<__nv_bfloat16> h_x_cap = make_bf16_input(m, geom.hidden_size, rng);
            const std::vector<__nv_bfloat16> h_x_rep = make_bf16_input(m, geom.hidden_size, rng);
            DevBuf<__nv_bfloat16> d_x(h_x_cap);
            DevBuf<int32_t> d_idx(static_cast<size_t>(m * geom.top_k));
            DevBuf<float> d_w(static_cast<size_t>(m * geom.top_k));
            DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(m * geom.hidden_size));

            const MoeRouterScratchLayout r_lay = moe_router_scratch_layout(m, geom, false);
            const MoeInt4DispatchScratchLayout d_lay =
                moe_int4_dispatch_scratch_layout(m, geom, cal);
            ASSERT_GT(r_lay.total_bytes, 0U);
            ASSERT_GT(d_lay.total_bytes, 0U);
            DevBuf<uint8_t> d_rscratch(r_lay.total_bytes);
            DevBuf<uint8_t> d_dscratch(d_lay.total_bytes);

            const MoeRouterForwardParams r_params{
                .x_bf16 = d_x.ptr,
                .router_proj_bf16 = d_proj.ptr,
                .router_scale_opt = d_rscale.ptr,
                .router_scale_dtype = MoeScaleDtype::F32,
                .per_expert_scale_opt = d_escale.ptr,
                .per_expert_scale_dtype = MoeScaleDtype::F32,
                .topk_indices_out = d_idx.ptr,
                .topk_weights_out = d_w.ptr,
                .m = m,
                .geom = geom,
                .cublaslt_regime = CublasLtRegime::Decode,
                .logits_dtype = CublasLtOutputDtype::BF16,
                .scratch = d_rscratch.ptr,
                .scratch_bytes = d_rscratch.bytes(),
            };
            const MoeInt4DispatchParams d_params{
                .x_bf16 = d_x.ptr,
                .topk_indices = d_idx.ptr,
                .topk_weights = d_w.ptr,
                .weights = w_desc,
                .d_tma_table = d_tma.ptr,
                .tma_indexed_by_expert = false,
                .m = m,
                .geom = geom,
                .cal = cal,
                .scratch = d_dscratch.ptr,
                .scratch_bytes = d_dscratch.bytes(),
            };

            auto run_layer = [&]() {
                const PdlScope pdl;
                ASSERT_EQ(moe_router_forward(executor, pipeline, r_params, stream.handle), WARP_OK);
                ASSERT_EQ(moe_int4_dispatch_layer_bf16(d_params, d_out.ptr, stream.handle),
                          WARP_OK);
            };

            ScopedGraph graph;
            ScopedGraphExec exec;
            ASSERT_EQ(cudaStreamBeginCapture(stream.handle, cudaStreamCaptureModeThreadLocal),
                      cudaSuccess);
            run_layer();
            ASSERT_EQ(cudaStreamEndCapture(stream.handle, &graph.handle), cudaSuccess);
            size_t num_nodes = 0U;
            ASSERT_EQ(cudaGraphGetNodes(graph.handle, nullptr, &num_nodes), cudaSuccess);
            EXPECT_GT(num_nodes, 0U);
            ASSERT_EQ(cudaGraphInstantiate(&exec.handle, graph.handle, 0ULL), cudaSuccess);

            // Replay graph on fresh tokens with sentinel pre-fill.
            d_x.upload(h_x_rep);
            d_rscratch.fill_sentinel(kSentinelByte, stream.handle);
            d_dscratch.fill_sentinel(kSentinelByte, stream.handle);
            d_idx.fill_sentinel(kSentinelByte, stream.handle);
            d_w.fill_sentinel(kSentinelByte, stream.handle);
            d_out.fill_sentinel(kSentinelByte, stream.handle);
            ASSERT_EQ(cudaGraphLaunch(exec.handle, stream.handle), cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

            const std::vector<int32_t> g_idx = d_idx.download();
            const std::vector<float> g_w = d_w.download();
            const std::vector<__nv_bfloat16> g_out = d_out.download();

            // Eager run on identical tokens with sentinel pre-fill.
            d_rscratch.fill_sentinel(kSentinelByte, stream.handle);
            d_dscratch.fill_sentinel(kSentinelByte, stream.handle);
            d_idx.fill_sentinel(kSentinelByte, stream.handle);
            d_w.fill_sentinel(kSentinelByte, stream.handle);
            d_out.fill_sentinel(kSentinelByte, stream.handle);
            run_layer();
            ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

            const std::vector<int32_t> e_idx = d_idx.download();
            const std::vector<float> e_w = d_w.download();
            const std::vector<__nv_bfloat16> e_out = d_out.download();

            EXPECT_EQ(std::memcmp(g_idx.data(), e_idx.data(), g_idx.size() * sizeof(int32_t)), 0);
            EXPECT_EQ(std::memcmp(g_w.data(), e_w.data(), g_w.size() * sizeof(float)), 0);
            EXPECT_EQ(std::memcmp(g_out.data(), e_out.data(), g_out.size() * sizeof(__nv_bfloat16)),
                      0);

            // Clean-room FP64 router (logits GEMM + top-K softmax) + MoE oracle verification.
            const std::vector<uint8_t> rscratch_host = d_rscratch.download();
            const size_t n_logits = static_cast<size_t>(m * geom.num_experts);
            std::vector<double> emitted_logits_f64(n_logits);
            const auto* emitted_bf16 =
                reinterpret_cast<const __nv_bfloat16*>(rscratch_host.data() + r_lay.logits_offset);
            const std::vector<double> ref_logits =
                ref_router_logits_f64(h_x_rep, h_proj, &h_rscale, m, geom);
            for (size_t i = 0U; i < n_logits; ++i) {
                emitted_logits_f64[i] = static_cast<double>(__bfloat162float(emitted_bf16[i]));
                EXPECT_LE(std::fabs(emitted_logits_f64[i] - ref_logits[i]),
                          bf16_ulp(ref_logits[i]) + 2.5e-2);
            }
            const RoutingData ref_rt = ref_topk_softmax_f64(emitted_logits_f64, &h_escale, m, geom);
            EXPECT_EQ(g_idx, ref_rt.indices);
            for (size_t i = 0U; i < g_w.size(); ++i) {
                EXPECT_NEAR(g_w[i], ref_rt.weights[i], 1.0e-5F);
            }
            const std::vector<int64_t> eval_rows = sample_row_indices(m);
            const std::vector<double> ref_y = ref_int4_rows_f64(
                h_x_rep, g_idx, g_w, h_blobs.data(), blob_layout, geom.activation, eval_rows);
            const std::vector<double> got_y = extract_rows_f64(g_out, geom.hidden_size, eval_rows);
            EXPECT_GT(cosine_similarity(ref_y, got_y), 0.999);
        }
    }

    // ---- Part B: NVFP4_PLANES (256 x 512x2048, SoftmaxTopK + SwiGLU) ----
    {
        const MoeLayerGeometry geom = make_nvfp4_geom();
        auto lay_res = compute_moe_blob_layout(make_blob_layout_spec(geom));
        ASSERT_TRUE(lay_res.ok()) << lay_res.error;
        const MoeExpertBlobLayout& blob_layout = *lay_res.value;

        std::vector<uint8_t> h_blobs(static_cast<size_t>(blob_layout.total_experts_bytes));
        for (int32_t e = 0; e < geom.num_experts; ++e) {
            fill_nvfp4_expert_blob(h_blobs.data() +
                                       (static_cast<size_t>(e) * blob_layout.blob_stride_bytes),
                                   blob_layout, rng);
        }
        const std::vector<float> h_scales = make_nvfp4_expert_scales(
            geom.num_experts, geom.hidden_size, geom.intermediate_size, rng);
        const DevBuf<uint8_t> d_blobs(h_blobs);
        const DevBuf<float> d_scales(h_scales);
        const MoeNvfp4ExpertTable exp_tbl =
            make_moe_nvfp4_expert_table(blob_layout, d_blobs.ptr, nullptr, d_scales.ptr);

        const std::vector<__nv_bfloat16> h_proj =
            make_router_proj(geom.num_experts, geom.hidden_size, rng);
        const DevBuf<__nv_bfloat16> d_proj(h_proj);
        const CublasLtAlgoKey key = make_moe_router_cublaslt_key(geom, CublasLtRegime::Decode);
        ASSERT_EQ(executor.prepare_one(pipeline, {.key = key, .weight_sample = d_proj.raw_bytes()},
                                       stream.handle),
                  WARP_OK);

        for (const int64_t m : {1LL, 8LL, 16LL}) {
            SCOPED_TRACE(::testing::Message() << "NVFP4 FULL_RESIDENT graph M=" << m);
            const std::vector<__nv_bfloat16> h_x_cap = make_bf16_input(m, geom.hidden_size, rng);
            const std::vector<__nv_bfloat16> h_x_rep = make_bf16_input(m, geom.hidden_size, rng);
            DevBuf<__nv_bfloat16> d_x(h_x_cap);
            DevBuf<int32_t> d_idx(static_cast<size_t>(m * geom.top_k));
            DevBuf<float> d_w(static_cast<size_t>(m * geom.top_k));
            DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(m * geom.hidden_size));

            const MoeRouterScratchLayout r_lay = moe_router_scratch_layout(m, geom, false);
            const MoeNvfp4DispatchScratchLayout d_lay =
                moe_nvfp4_dispatch_scratch_layout(m, geom, cal, kNvfp4FixedMidGs);
            ASSERT_GT(r_lay.total_bytes, 0U);
            ASSERT_GT(d_lay.total_bytes, 0U);
            DevBuf<uint8_t> d_rscratch(r_lay.total_bytes);
            DevBuf<uint8_t> d_dscratch(d_lay.total_bytes);

            const MoeRouterForwardParams r_params{
                .x_bf16 = d_x.ptr,
                .router_proj_bf16 = d_proj.ptr,
                .topk_indices_out = d_idx.ptr,
                .topk_weights_out = d_w.ptr,
                .m = m,
                .geom = geom,
                .cublaslt_regime = CublasLtRegime::Decode,
                .logits_dtype = CublasLtOutputDtype::BF16,
                .scratch = d_rscratch.ptr,
                .scratch_bytes = d_rscratch.bytes(),
            };
            const MoeNvfp4DispatchParams d_params{
                .x_bf16 = d_x.ptr,
                .topk_indices = d_idx.ptr,
                .topk_weights = d_w.ptr,
                .experts = exp_tbl,
                .m = m,
                .geom = geom,
                .cal = cal,
                .scratch = d_dscratch.ptr,
                .scratch_bytes = d_dscratch.bytes(),
                .fixed_mid_global_scale = kNvfp4FixedMidGs,
            };

            auto run_layer = [&]() {
                const PdlScope pdl;
                ASSERT_EQ(moe_router_forward(executor, pipeline, r_params, stream.handle), WARP_OK);
                ASSERT_EQ(moe_nvfp4_dispatch_layer_bf16(d_params, d_out.ptr, stream.handle),
                          WARP_OK);
            };

            ScopedGraph graph;
            ScopedGraphExec exec;
            ASSERT_EQ(cudaStreamBeginCapture(stream.handle, cudaStreamCaptureModeThreadLocal),
                      cudaSuccess);
            run_layer();
            ASSERT_EQ(cudaStreamEndCapture(stream.handle, &graph.handle), cudaSuccess);
            size_t num_nodes = 0U;
            ASSERT_EQ(cudaGraphGetNodes(graph.handle, nullptr, &num_nodes), cudaSuccess);
            EXPECT_GT(num_nodes, 0U);
            ASSERT_EQ(cudaGraphInstantiate(&exec.handle, graph.handle, 0ULL), cudaSuccess);

            d_x.upload(h_x_rep);
            d_rscratch.fill_sentinel(kSentinelByte, stream.handle);
            d_dscratch.fill_sentinel(kSentinelByte, stream.handle);
            d_idx.fill_sentinel(kSentinelByte, stream.handle);
            d_w.fill_sentinel(kSentinelByte, stream.handle);
            d_out.fill_sentinel(kSentinelByte, stream.handle);
            ASSERT_EQ(cudaGraphLaunch(exec.handle, stream.handle), cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

            const std::vector<int32_t> g_idx = d_idx.download();
            const std::vector<float> g_w = d_w.download();
            const std::vector<__nv_bfloat16> g_out = d_out.download();

            d_rscratch.fill_sentinel(kSentinelByte, stream.handle);
            d_dscratch.fill_sentinel(kSentinelByte, stream.handle);
            d_idx.fill_sentinel(kSentinelByte, stream.handle);
            d_w.fill_sentinel(kSentinelByte, stream.handle);
            d_out.fill_sentinel(kSentinelByte, stream.handle);
            run_layer();
            ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

            const std::vector<int32_t> e_idx = d_idx.download();
            const std::vector<float> e_w = d_w.download();
            const std::vector<__nv_bfloat16> e_out = d_out.download();

            EXPECT_EQ(std::memcmp(g_idx.data(), e_idx.data(), g_idx.size() * sizeof(int32_t)), 0);
            EXPECT_EQ(std::memcmp(g_w.data(), e_w.data(), g_w.size() * sizeof(float)), 0);
            EXPECT_EQ(std::memcmp(g_out.data(), e_out.data(), g_out.size() * sizeof(__nv_bfloat16)),
                      0);

            const std::vector<uint8_t> rscratch_host = d_rscratch.download();
            const size_t n_logits = static_cast<size_t>(m * geom.num_experts);
            std::vector<double> emitted_logits_f64(n_logits);
            const auto* emitted_bf16 =
                reinterpret_cast<const __nv_bfloat16*>(rscratch_host.data() + r_lay.logits_offset);
            const std::vector<double> ref_logits =
                ref_router_logits_f64(h_x_rep, h_proj, nullptr, m, geom);
            for (size_t i = 0U; i < n_logits; ++i) {
                emitted_logits_f64[i] = static_cast<double>(__bfloat162float(emitted_bf16[i]));
                EXPECT_LE(std::fabs(emitted_logits_f64[i] - ref_logits[i]),
                          bf16_ulp(ref_logits[i]) + 2.5e-2);
            }
            const RoutingData ref_rt = ref_topk_softmax_f64(emitted_logits_f64, nullptr, m, geom);
            EXPECT_EQ(g_idx, ref_rt.indices);
            for (size_t i = 0U; i < g_w.size(); ++i) {
                EXPECT_NEAR(g_w[i], ref_rt.weights[i], 1.0e-5F);
            }
            const std::vector<int64_t> eval_rows = sample_row_indices(m);
            const std::vector<double> ref_y =
                ref_nvfp4_rows_f64(h_x_rep, g_idx, g_w, h_blobs.data(), h_scales, blob_layout,
                                   geom.activation, eval_rows);
            const std::vector<double> got_y = extract_rows_f64(g_out, geom.hidden_size, eval_rows);
            EXPECT_GT(cosine_similarity(ref_y, got_y), 0.995);
        }
    }
}

// =========================================================================
// Test 2b: CUDA Graph capture at M = 128 (HybridSplit) succeeds directly
// after moe_int4_dispatch_prepare(64LL) (single source-of-truth SMEM cache
// via pdl.cuh, zero duplicate state) and replays bit-exact vs eager.
// =========================================================================
TEST(MoeE2eVmmGraphGpuTest, Test2bInt4HybridSplitM128CudaGraphAfterPrepare64) {
    ASSERT_EQ(moe_int4_dispatch_prepare(64LL), WARP_OK);

    ScopedStream stream;
    const int sm = device_sm_count();
    const MoeDispatchCalibration cal = default_moe_dispatch_calibration(sm);
    const MoeLayerGeometry geom = make_int4_geom();
    constexpr int64_t kM = 128LL;
    ASSERT_EQ(select_moe_dispatch_mode(kM, geom, cal), MoeDispatchMode::HybridSplit);

    uint32_t rng = 0x1402B128U;
    auto lay_res = compute_moe_blob_layout(make_blob_layout_spec(geom));
    ASSERT_TRUE(lay_res.ok()) << lay_res.error;
    const MoeExpertBlobLayout& blob_layout = *lay_res.value;

    std::vector<uint8_t> h_blobs(static_cast<size_t>(blob_layout.total_experts_bytes));
    for (int32_t e = 0; e < geom.num_experts; ++e) {
        fill_int4_expert_blob(h_blobs.data() +
                                  (static_cast<size_t>(e) * blob_layout.blob_stride_bytes),
                              blob_layout, rng);
    }
    const DevBuf<uint8_t> d_blobs(h_blobs);
    const MoeInt4ExpertWeights w_desc = make_moe_int4_expert_weights(blob_layout, d_blobs.ptr);
    DevBuf<MoeInt4SlotTmaDescs> d_tma(static_cast<size_t>(geom.num_experts));
    ASSERT_EQ(moe_int4_encode_tma_table_slots(w_desc, geom.num_experts, geom.hidden_size,
                                              geom.intermediate_size, d_tma.ptr, stream.handle),
              WARP_OK);

    const std::vector<__nv_bfloat16> h_x_cap = make_bf16_input(kM, geom.hidden_size, rng);
    const std::vector<__nv_bfloat16> h_x_rep = make_bf16_input(kM, geom.hidden_size, rng);
    const RoutingData rt_cap = make_routing(kM, geom.num_experts, geom.top_k, true, rng);
    const RoutingData rt_rep = make_routing(kM, geom.num_experts, geom.top_k, true, rng);

    DevBuf<__nv_bfloat16> d_x(h_x_cap);
    DevBuf<int32_t> d_idx(rt_cap.indices);
    DevBuf<float> d_w(rt_cap.weights);

    const MoeInt4DispatchScratchLayout sc_lay = moe_int4_dispatch_scratch_layout(kM, geom, cal);
    ASSERT_GT(sc_lay.total_bytes, 0U);
    DevBuf<uint8_t> d_scratch(sc_lay.total_bytes);
    DevBuf<__nv_bfloat16> d_out_bf16(static_cast<size_t>(kM * geom.hidden_size));

    const MoeInt4DispatchParams params{
        .x_bf16 = d_x.ptr,
        .topk_indices = d_idx.ptr,
        .topk_weights = d_w.ptr,
        .weights = w_desc,
        .d_tma_table = d_tma.ptr,
        .tma_indexed_by_expert = false,
        .m = kM,
        .geom = geom,
        .cal = cal,
        .scratch = d_scratch.ptr,
        .scratch_bytes = d_scratch.bytes(),
    };

    ScopedGraph graph;
    ScopedGraphExec exec;
    ASSERT_EQ(cudaStreamBeginCapture(stream.handle, cudaStreamCaptureModeThreadLocal), cudaSuccess);
    {
        const PdlScope pdl;
        ASSERT_EQ(moe_int4_dispatch_layer_bf16(params, d_out_bf16.ptr, stream.handle), WARP_OK);
    }
    ASSERT_EQ(cudaStreamEndCapture(stream.handle, &graph.handle), cudaSuccess);
    ASSERT_EQ(cudaGraphInstantiate(&exec.handle, graph.handle, 0ULL), cudaSuccess);

    size_t num_nodes = 0U;
    ASSERT_EQ(cudaGraphGetNodes(graph.handle, nullptr, &num_nodes), cudaSuccess);
    EXPECT_GT(num_nodes, 0U);

    d_x.upload(h_x_rep);
    d_idx.upload(rt_rep.indices);
    d_w.upload(rt_rep.weights);
    d_scratch.fill_sentinel(kSentinelByte, stream.handle);
    d_out_bf16.fill_sentinel(kSentinelByte, stream.handle);
    ASSERT_EQ(cudaGraphLaunch(exec.handle, stream.handle), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
    const std::vector<__nv_bfloat16> graph_out = d_out_bf16.download();

    d_scratch.fill_sentinel(kSentinelByte, stream.handle);
    d_out_bf16.fill_sentinel(kSentinelByte, stream.handle);
    {
        const PdlScope pdl;
        ASSERT_EQ(moe_int4_dispatch_layer_bf16(params, d_out_bf16.ptr, stream.handle), WARP_OK);
    }
    ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
    const std::vector<__nv_bfloat16> eager_out = d_out_bf16.download();

    EXPECT_EQ(
        std::memcmp(graph_out.data(), eager_out.data(), graph_out.size() * sizeof(__nv_bfloat16)),
        0);

    const std::vector<int64_t> eval_rows = sample_row_indices(kM);
    const std::vector<double> ref_y =
        ref_int4_rows_f64(h_x_rep, rt_rep.indices, rt_rep.weights, h_blobs.data(), blob_layout,
                          geom.activation, eval_rows);
    const std::vector<double> got_y = extract_rows_f64(graph_out, geom.hidden_size, eval_rows);
    EXPECT_GT(cosine_similarity(ref_y, got_y), 0.99);
}

// =========================================================================
// Test 3: Dispatch correctness across regimes (M = 1, 8, 32, 128, 256;
// uniform & Zipf; INT4 & NVFP4 C1/C2) + deterministic NT = 1..8 invariance.
// =========================================================================
TEST(MoeE2eVmmGraphGpuTest, Test3DispatchRegimesAndDeterministicInvariance) {
    ASSERT_EQ(moe_int4_dispatch_prepare(64LL), WARP_OK);
    ASSERT_EQ(moe_nvfp4_dispatch_prepare(), WARP_OK);

    ScopedStream stream;
    const int sm = device_sm_count();
    const MoeDispatchCalibration cal = default_moe_dispatch_calibration(sm);
    uint32_t rng = 0x14030003U;

    constexpr std::array<int64_t, 5U> kRegimeM = {1LL, 8LL, 32LL, 128LL, 256LL};

    // ---- Part A: INT4_SYM_G32 ----
    {
        const MoeLayerGeometry geom = make_int4_geom();
        auto lay_res = compute_moe_blob_layout(make_blob_layout_spec(geom));
        ASSERT_TRUE(lay_res.ok()) << lay_res.error;
        const MoeExpertBlobLayout& blob_layout = *lay_res.value;

        std::vector<uint8_t> h_blobs(static_cast<size_t>(blob_layout.total_experts_bytes));
        for (int32_t e = 0; e < geom.num_experts; ++e) {
            fill_int4_expert_blob(h_blobs.data() +
                                      (static_cast<size_t>(e) * blob_layout.blob_stride_bytes),
                                  blob_layout, rng);
        }
        const DevBuf<uint8_t> d_blobs(h_blobs);
        const MoeInt4ExpertWeights w_desc = make_moe_int4_expert_weights(blob_layout, d_blobs.ptr);
        DevBuf<MoeInt4SlotTmaDescs> d_tma(static_cast<size_t>(geom.num_experts));
        ASSERT_EQ(moe_int4_encode_tma_table_slots(w_desc, geom.num_experts, geom.hidden_size,
                                                  geom.intermediate_size, d_tma.ptr, stream.handle),
                  WARP_OK);

        for (const bool zipf : {false, true}) {
            for (const int64_t m : kRegimeM) {
                SCOPED_TRACE(::testing::Message() << "INT4 regime M=" << m << " zipf=" << zipf);
                const std::vector<__nv_bfloat16> h_x = make_bf16_input(m, geom.hidden_size, rng);
                const RoutingData rt = make_routing(m, geom.num_experts, geom.top_k, zipf, rng);
                const DevBuf<__nv_bfloat16> d_x(h_x);
                const DevBuf<int32_t> d_idx(rt.indices);
                const DevBuf<float> d_w(rt.weights);

                const MoeInt4DispatchScratchLayout sc_lay =
                    moe_int4_dispatch_scratch_layout(m, geom, cal);
                ASSERT_GT(sc_lay.total_bytes, 0U);
                DevBuf<uint8_t> d_scratch(sc_lay.total_bytes);
                DevBuf<__nv_bfloat16> d_out_bf16(static_cast<size_t>(m * geom.hidden_size));
                d_scratch.fill_sentinel(kSentinelByte, stream.handle);
                d_out_bf16.fill_sentinel(kSentinelByte, stream.handle);

                const MoeInt4DispatchParams params{
                    .x_bf16 = d_x.ptr,
                    .topk_indices = d_idx.ptr,
                    .topk_weights = d_w.ptr,
                    .weights = w_desc,
                    .d_tma_table = d_tma.ptr,
                    .tma_indexed_by_expert = false,
                    .m = m,
                    .geom = geom,
                    .cal = cal,
                    .scratch = d_scratch.ptr,
                    .scratch_bytes = d_scratch.bytes(),
                };
                {
                    const PdlScope pdl;
                    ASSERT_EQ(moe_int4_dispatch_layer_bf16(params, d_out_bf16.ptr, stream.handle),
                              WARP_OK);
                }
                ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

                const std::vector<int64_t> rows = sample_row_indices(m);
                const std::vector<double> ref =
                    ref_int4_rows_f64(h_x, rt.indices, rt.weights, h_blobs.data(), blob_layout,
                                      geom.activation, rows);
                const std::vector<double> got =
                    extract_rows_f64(d_out_bf16.download(), geom.hidden_size, rows);
                EXPECT_GT(cosine_similarity(ref, got), 0.99);
            }
        }

        // Deterministic NT = 1..8 bit-exact invariance on row 0 (BF16 and F32).
        const std::vector<__nv_bfloat16> h_x8 = make_bf16_input(8LL, geom.hidden_size, rng);
        const RoutingData rt8 = make_routing(8LL, geom.num_experts, geom.top_k, true, rng);
        std::vector<__nv_bfloat16> ref_row0_bf16;
        std::vector<float> ref_row0_f32;
        for (int64_t nt = 1LL; nt <= 8LL; ++nt) {
            const std::vector<__nv_bfloat16> h_x(
                h_x8.begin(), h_x8.begin() + static_cast<ptrdiff_t>(nt * geom.hidden_size));
            const std::vector<int32_t> h_idx(
                rt8.indices.begin(), rt8.indices.begin() + static_cast<ptrdiff_t>(nt * geom.top_k));
            const std::vector<float> h_w(
                rt8.weights.begin(), rt8.weights.begin() + static_cast<ptrdiff_t>(nt * geom.top_k));
            const DevBuf<__nv_bfloat16> d_x(h_x);
            const DevBuf<int32_t> d_idx(h_idx);
            const DevBuf<float> d_w(h_w);

            const MoeInt4DispatchScratchLayout sc_lay =
                moe_int4_dispatch_scratch_layout(nt, geom, cal);
            DevBuf<uint8_t> d_scratch(sc_lay.total_bytes);
            DevBuf<__nv_bfloat16> d_out_bf16(static_cast<size_t>(nt * geom.hidden_size));
            DevBuf<float> d_out_f32(static_cast<size_t>(nt * geom.hidden_size));
            d_scratch.fill_sentinel(kSentinelByte, stream.handle);
            d_out_bf16.fill_sentinel(kSentinelByte, stream.handle);
            d_out_f32.fill_sentinel(kSentinelByte, stream.handle);

            const MoeInt4DispatchParams params{
                .x_bf16 = d_x.ptr,
                .topk_indices = d_idx.ptr,
                .topk_weights = d_w.ptr,
                .weights = w_desc,
                .d_tma_table = d_tma.ptr,
                .m = nt,
                .geom = geom,
                .cal = cal,
                .scratch = d_scratch.ptr,
                .scratch_bytes = d_scratch.bytes(),
            };
            {
                const PdlScope pdl;
                ASSERT_EQ(moe_int4_dispatch_layer_bf16(params, d_out_bf16.ptr, stream.handle),
                          WARP_OK);
            }
            d_scratch.fill_sentinel(kSentinelByte, stream.handle);
            {
                const PdlScope pdl;
                ASSERT_EQ(moe_int4_dispatch_layer_f32(params, d_out_f32.ptr, stream.handle),
                          WARP_OK);
            }
            ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

            const auto got_bf16 = d_out_bf16.download();
            const auto got_f32 = d_out_f32.download();
            const auto row_elems = static_cast<size_t>(geom.hidden_size);
            if (nt == 1LL) {
                ref_row0_bf16.assign(got_bf16.begin(), got_bf16.begin() + row_elems);
                ref_row0_f32.assign(got_f32.begin(), got_f32.begin() + row_elems);
            } else {
                EXPECT_EQ(std::memcmp(got_bf16.data(), ref_row0_bf16.data(),
                                      row_elems * sizeof(__nv_bfloat16)),
                          0)
                    << "INT4 BF16 invariance failed at NT=" << nt;
                EXPECT_EQ(
                    std::memcmp(got_f32.data(), ref_row0_f32.data(), row_elems * sizeof(float)), 0)
                    << "INT4 F32 invariance failed at NT=" << nt;
            }
        }
    }

    // ---- Part B: NVFP4_PLANES (C1 dynamic and C2 static) ----
    {
        const MoeLayerGeometry geom = make_nvfp4_geom();
        auto lay_res = compute_moe_blob_layout(make_blob_layout_spec(geom));
        ASSERT_TRUE(lay_res.ok()) << lay_res.error;
        const MoeExpertBlobLayout& blob_layout = *lay_res.value;

        std::vector<uint8_t> h_blobs(static_cast<size_t>(blob_layout.total_experts_bytes));
        for (int32_t e = 0; e < geom.num_experts; ++e) {
            fill_nvfp4_expert_blob(h_blobs.data() +
                                       (static_cast<size_t>(e) * blob_layout.blob_stride_bytes),
                                   blob_layout, rng);
        }
        const std::vector<float> h_scales = make_nvfp4_expert_scales(
            geom.num_experts, geom.hidden_size, geom.intermediate_size, rng);
        const DevBuf<uint8_t> d_blobs(h_blobs);
        const DevBuf<float> d_scales(h_scales);
        const MoeNvfp4ExpertTable exp_tbl =
            make_moe_nvfp4_expert_table(blob_layout, d_blobs.ptr, nullptr, d_scales.ptr);

        for (const float mid_gs : {0.0F, kNvfp4FixedMidGs}) {
            for (const bool zipf : {false, true}) {
                const std::vector<int64_t> nv_m_list =
                    zipf ? std::vector<int64_t>{1LL, 8LL, 32LL, 128LL, 256LL, 512LL}
                         : std::vector<int64_t>{1LL, 8LL, 32LL, 128LL, 256LL};
                for (const int64_t m : nv_m_list) {
                    SCOPED_TRACE(::testing::Message() << "NVFP4 regime M=" << m << " zipf=" << zipf
                                                      << " mid_gs=" << mid_gs);
                    const std::vector<__nv_bfloat16> h_x =
                        make_bf16_input(m, geom.hidden_size, rng);
                    const RoutingData rt = make_routing(m, geom.num_experts, geom.top_k, zipf, rng);
                    const DevBuf<__nv_bfloat16> d_x(h_x);
                    const DevBuf<int32_t> d_idx(rt.indices);
                    const DevBuf<float> d_w(rt.weights);

                    const MoeNvfp4DispatchScratchLayout sc_lay =
                        moe_nvfp4_dispatch_scratch_layout(m, geom, cal, mid_gs);
                    ASSERT_GT(sc_lay.total_bytes, 0U);
                    DevBuf<uint8_t> d_scratch(sc_lay.total_bytes);
                    DevBuf<__nv_bfloat16> d_out_bf16(static_cast<size_t>(m * geom.hidden_size));
                    d_scratch.fill_sentinel(kSentinelByte, stream.handle);
                    d_out_bf16.fill_sentinel(kSentinelByte, stream.handle);

                    const MoeNvfp4DispatchParams params{
                        .x_bf16 = d_x.ptr,
                        .topk_indices = d_idx.ptr,
                        .topk_weights = d_w.ptr,
                        .experts = exp_tbl,
                        .m = m,
                        .geom = geom,
                        .cal = cal,
                        .scratch = d_scratch.ptr,
                        .scratch_bytes = d_scratch.bytes(),
                        .fixed_mid_global_scale = mid_gs,
                    };
                    {
                        const PdlScope pdl;
                        ASSERT_EQ(
                            moe_nvfp4_dispatch_layer_bf16(params, d_out_bf16.ptr, stream.handle),
                            WARP_OK);
                    }
                    ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

                    const std::vector<int64_t> rows = sample_row_indices(m);
                    const std::vector<double> ref =
                        ref_nvfp4_rows_f64(h_x, rt.indices, rt.weights, h_blobs.data(), h_scales,
                                           blob_layout, geom.activation, rows);
                    const std::vector<double> got =
                        extract_rows_f64(d_out_bf16.download(), geom.hidden_size, rows);
                    EXPECT_GT(cosine_similarity(ref, got), 0.98);
                }
            }
        }

        // Deterministic NT = 1..8 bit-exact invariance on row 0 (BF16 and F32).
        const std::vector<__nv_bfloat16> h_x8 = make_bf16_input(8LL, geom.hidden_size, rng);
        const RoutingData rt8 = make_routing(8LL, geom.num_experts, geom.top_k, true, rng);
        std::vector<__nv_bfloat16> ref_row0_bf16;
        std::vector<float> ref_row0_f32;
        for (int64_t nt = 1LL; nt <= 8LL; ++nt) {
            const std::vector<__nv_bfloat16> h_x(
                h_x8.begin(), h_x8.begin() + static_cast<ptrdiff_t>(nt * geom.hidden_size));
            const std::vector<int32_t> h_idx(
                rt8.indices.begin(), rt8.indices.begin() + static_cast<ptrdiff_t>(nt * geom.top_k));
            const std::vector<float> h_w(
                rt8.weights.begin(), rt8.weights.begin() + static_cast<ptrdiff_t>(nt * geom.top_k));
            const DevBuf<__nv_bfloat16> d_x(h_x);
            const DevBuf<int32_t> d_idx(h_idx);
            const DevBuf<float> d_w(h_w);

            const MoeNvfp4DispatchScratchLayout sc_lay =
                moe_nvfp4_dispatch_scratch_layout(nt, geom, cal, kNvfp4FixedMidGs);
            DevBuf<uint8_t> d_scratch(sc_lay.total_bytes);
            DevBuf<__nv_bfloat16> d_out_bf16(static_cast<size_t>(nt * geom.hidden_size));
            DevBuf<float> d_out_f32(static_cast<size_t>(nt * geom.hidden_size));
            d_scratch.fill_sentinel(kSentinelByte, stream.handle);
            d_out_bf16.fill_sentinel(kSentinelByte, stream.handle);
            d_out_f32.fill_sentinel(kSentinelByte, stream.handle);

            const MoeNvfp4DispatchParams params{
                .x_bf16 = d_x.ptr,
                .topk_indices = d_idx.ptr,
                .topk_weights = d_w.ptr,
                .experts = exp_tbl,
                .m = nt,
                .geom = geom,
                .cal = cal,
                .scratch = d_scratch.ptr,
                .scratch_bytes = d_scratch.bytes(),
                .fixed_mid_global_scale = kNvfp4FixedMidGs,
            };
            {
                const PdlScope pdl;
                ASSERT_EQ(moe_nvfp4_dispatch_layer_bf16(params, d_out_bf16.ptr, stream.handle),
                          WARP_OK);
            }
            d_scratch.fill_sentinel(kSentinelByte, stream.handle);
            {
                const PdlScope pdl;
                ASSERT_EQ(moe_nvfp4_dispatch_layer_f32(params, d_out_f32.ptr, stream.handle),
                          WARP_OK);
            }
            ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

            const auto got_bf16 = d_out_bf16.download();
            const auto got_f32 = d_out_f32.download();
            const auto row_elems = static_cast<size_t>(geom.hidden_size);
            if (nt == 1LL) {
                ref_row0_bf16.assign(got_bf16.begin(), got_bf16.begin() + row_elems);
                ref_row0_f32.assign(got_f32.begin(), got_f32.begin() + row_elems);
            } else {
                EXPECT_EQ(std::memcmp(got_bf16.data(), ref_row0_bf16.data(),
                                      row_elems * sizeof(__nv_bfloat16)),
                          0)
                    << "NVFP4 BF16 invariance failed at NT=" << nt;
                EXPECT_EQ(
                    std::memcmp(got_f32.data(), ref_row0_f32.data(), row_elems * sizeof(float)), 0)
                    << "NVFP4 F32 invariance failed at NT=" << nt;
            }
        }
    }
}

// =========================================================================
// Test 4: Full HYBRID_ELASTIC E2E lifecycle using real VmmMoEArena +
// PinnedWarpArena (CudaPinned) + MemoryGovernorCore + ScopedEncoderBorrow +
// make_cuda_moe_transfer_ops on BOTH INT4_SYM_G32 and NVFP4_PLANES:
//   Phase A: Initial hybrid decode NT=4 including a 0/8 hot-expert token
//   Phase B: ScopedEncoderBorrow retraction (tail-first descending unmap)
//   Phase C: Background async promotion & quiesced step-boundary commit
// =========================================================================
TEST(MoeE2eVmmGraphGpuTest, Test4HybridElasticLifecycleBorrowRetractionAndAsyncPromotion) {
    ASSERT_TRUE(CublasLtSession::shared().available());
    ASSERT_EQ(moe_int4_dispatch_prepare(64LL), WARP_OK);
    ASSERT_EQ(moe_nvfp4_dispatch_prepare(), WARP_OK);

    auto ops_out = make_cuda_vmm_driver_ops(0);
    ASSERT_TRUE(ops_out.ok()) << ops_out.error;
    const VmmDriverOps vmm_ops = *ops_out.value;

    const int sm = device_sm_count();
    const MoeDispatchCalibration cal = default_moe_dispatch_calibration(sm);
    uint32_t rng = 0x14040004U;

    DevBuf<std::byte> d_lt_ws(kCublasLtWorkspaceBytes);
    CublasLtPipelineState pipeline;
    ASSERT_EQ(pipeline.init(CublasLtSession::shared(), d_lt_ws.ptr, d_lt_ws.bytes()), WARP_OK);
    CublasLtExecutor executor;

    auto run_hybrid_lifecycle = [&](const MoeLayerGeometry& geom, size_t initial_pages,
                                    size_t min_pages, size_t borrow_pages) {
        const bool is_int4 = (geom.codec == WarpCodec::INT4_SYM_G32);
        SCOPED_TRACE(is_int4 ? "HYBRID_ELASTIC INT4_SYM_G32" : "HYBRID_ELASTIC NVFP4_PLANES");

        auto lay_res = compute_moe_blob_layout(make_blob_layout_spec(geom));
        ASSERT_TRUE(lay_res.ok()) << lay_res.error;
        const MoeExpertBlobLayout& blob_layout = *lay_res.value;

        // Verify blob_stride crosses 2 MiB page boundaries across slots.
        ASSERT_NE(blob_layout.blob_stride_bytes % kVmmPageBytes, 0ULL);

        PinnedWarpArena pinned_experts = make_pinned_experts(blob_layout, rng);
        ASSERT_TRUE(pinned_experts.is_registered());
        const auto* host_blobs_u8 = reinterpret_cast<const uint8_t*>(pinned_experts.data());

        std::vector<float> h_nvfp4_scales;
        DevBuf<float> d_nvfp4_scales(is_int4 ? 0U : static_cast<size_t>(geom.num_experts) * 3U);
        if (!is_int4) {
            h_nvfp4_scales = make_nvfp4_expert_scales(geom.num_experts, geom.hidden_size,
                                                      geom.intermediate_size, rng);
            d_nvfp4_scales.upload(h_nvfp4_scales);
        }

        ScopedStream compute_stream;
        ScopedStream copy_stream;
        StreamQuiescer quiescer(vmm_ops);
        vmm_test::ScopedStreamRegistration reg_compute(quiescer, compute_stream.vmm_handle());
        vmm_test::ScopedStreamRegistration reg_copy(quiescer, copy_stream.vmm_handle());
        ASSERT_EQ(reg_compute.register_now(), WARP_OK);
        ASSERT_EQ(reg_copy.register_now(), WARP_OK);

        // Tight physical page reservoir:
        //   slab = 2 pages, VA_MoE = initial_pages, free headroom = 1 page, Zero-Page = 1 page
        //   -> borrowing borrow_pages > 1 MUST reclaim (borrow_pages - 1) pages from VA_MoE!
        constexpr size_t kSlabPages = 2U;
        const size_t reservoir_max_pages = kSlabPages + initial_pages + 2U; // +1 free +1 Zero-Page
        PhysicalPageReservoirConfig res_cfg{};
        res_cfg.max_pages = reservoir_max_pages;
        res_cfg.init_stream = compute_stream.vmm_handle();
        auto res_out = PhysicalPageReservoir::create(vmm_ops, res_cfg);
        ASSERT_TRUE(res_out.ok()) << res_out.error;
        PhysicalPageReservoir& reservoir = **res_out.value;

        auto scratch_out = ScratchArena::create(
            reservoir, quiescer,
            ScratchArenaConfig{.slab_bytes = kSlabPages * kVmmPageBytes,
                               .encoder_region_bytes = (borrow_pages + 4U) * kVmmPageBytes,
                               .persistent_bytes = 0ULL});
        ASSERT_TRUE(scratch_out.ok()) << scratch_out.error;
        ScratchArena scratch_arena = std::move(*scratch_out.value);

        DevBuf<int32_t> d_expert_slot(static_cast<size_t>(geom.num_experts));
        d_expert_slot.fill_sentinel(kSentinelByte, compute_stream.handle);

        MoeArenaConfig moe_cfg{};
        moe_cfg.num_layers = 1U;
        moe_cfg.num_experts = static_cast<uint32_t>(geom.num_experts);
        moe_cfg.blob_stride_bytes = blob_layout.blob_stride_bytes;
        moe_cfg.backing_mode = MoeBackingMode::HybridPinned;
        moe_cfg.host_experts_base = pinned_experts.data();
        moe_cfg.host_experts_bytes = pinned_experts.size();
        moe_cfg.d_expert_slot_va =
            static_cast<VmmDevicePtr>(reinterpret_cast<uintptr_t>(d_expert_slot.ptr));
        moe_cfg.min_pages = min_pages;
        moe_cfg.max_pages = initial_pages;
        moe_cfg.ewma_decay = 0.5F;
        moe_cfg.hysteresis_ratio = 1.15F;
        moe_cfg.max_in_flight_promotions = 4U;
        moe_cfg.default_compute_stream = compute_stream.vmm_handle();
        moe_cfg.transfer_ops = make_cuda_moe_transfer_ops();

        auto moe_out = MoeArena::create(reservoir, quiescer, moe_cfg);
        ASSERT_TRUE(moe_out.ok()) << moe_out.error;
        MoeArena& moe_arena = **moe_out.value;

        core::MemoryGovernorCore governor;
        ASSERT_EQ(
            governor.register_arena(moe_arena.make_governor_descriptor("test:va_moe", "test")),
            WARP_OK);
        scratch_arena.set_encoder_borrow_reclaim_callback(
            [&](size_t needed_pages) -> warp_status_t {
                const size_t reclaimed = governor.reclaim_unpinned_pages_for_borrow(needed_pages);
                return (reclaimed >= needed_pages) ? WARP_OK : WARP_REFUSED_CAPACITY;
            });

        // Build NT = 4 decode inputs + router weights so that:
        //   - tokens 0..2 hit a mix of hot experts (including tail slots!) and cold experts
        //   - token 3 hits strictly 0/8 hot experts (8/8 cold experts)!
        constexpr int64_t kNT = 4LL;
        const std::vector<__nv_bfloat16> h_x = make_bf16_input(kNT, geom.hidden_size, rng, 0.5F);
        const std::vector<__nv_bfloat16> h_proj =
            make_router_proj(geom.num_experts, geom.hidden_size, rng);
        std::vector<float> h_rscale(static_cast<size_t>(geom.hidden_size), 1.0F);
        std::vector<float> h_escale(static_cast<size_t>(geom.num_experts), 1.0F);

        const DevBuf<__nv_bfloat16> d_x(h_x);
        const DevBuf<__nv_bfloat16> d_proj(h_proj);
        const DevBuf<float> d_rscale(h_rscale);
        const DevBuf<float> d_escale(h_escale);

        const CublasLtAlgoKey r_key = make_moe_router_cublaslt_key(geom, CublasLtRegime::Decode);
        ASSERT_EQ(executor.prepare_one(pipeline,
                                       {.key = r_key, .weight_sample = d_proj.raw_bytes()},
                                       compute_stream.handle),
                  WARP_OK);

        // Run router once to observe exact routed experts for tokens 0..3, then craft initial
        // profile so token 3's 8 experts are ALL cold, while tokens 0..2 hit both interior & tail
        // hot slots AND cold experts!
        const MoeRouterScratchLayout r_lay = moe_router_scratch_layout(kNT, geom, false);
        DevBuf<uint8_t> d_rscratch(r_lay.total_bytes);
        DevBuf<int32_t> d_idx(static_cast<size_t>(kNT * geom.top_k));
        DevBuf<float> d_w(static_cast<size_t>(kNT * geom.top_k));

        const MoeRouterForwardParams r_params{
            .x_bf16 = d_x.ptr,
            .router_proj_bf16 = d_proj.ptr,
            .router_scale_opt = is_int4 ? static_cast<const void*>(d_rscale.ptr) : nullptr,
            .router_scale_dtype = MoeScaleDtype::F32,
            .per_expert_scale_opt = is_int4 ? static_cast<const void*>(d_escale.ptr) : nullptr,
            .per_expert_scale_dtype = MoeScaleDtype::F32,
            .topk_indices_out = d_idx.ptr,
            .topk_weights_out = d_w.ptr,
            .m = kNT,
            .geom = geom,
            .cublaslt_regime = CublasLtRegime::Decode,
            .logits_dtype = CublasLtOutputDtype::BF16,
            .scratch = d_rscratch.ptr,
            .scratch_bytes = d_rscratch.bytes(),
        };
        ASSERT_EQ(moe_router_forward(executor, pipeline, r_params, compute_stream.handle), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(compute_stream.handle), cudaSuccess);
        const std::vector<int32_t> routed_idx = d_idx.download();
        const std::vector<float> routed_w = d_w.download();

        std::vector<uint8_t> tok3_set(static_cast<size_t>(geom.num_experts), 0U);
        for (int32_t s = 0; s < geom.top_k; ++s) {
            tok3_set[static_cast<size_t>(routed_idx[static_cast<size_t>((3 * geom.top_k) + s)])] =
                1U;
        }
        std::vector<int32_t> tok012_candidates;
        std::vector<uint8_t> seen_cand(static_cast<size_t>(geom.num_experts), 0U);
        for (int64_t t = 0LL; t < 3LL; ++t) {
            for (int32_t s = 0; s < geom.top_k; ++s) {
                const int32_t e = routed_idx[static_cast<size_t>((t * geom.top_k) + s)];
                if (tok3_set[static_cast<size_t>(e)] == 0U &&
                    seen_cand[static_cast<size_t>(e)] == 0U) {
                    seen_cand[static_cast<size_t>(e)] = 1U;
                    tok012_candidates.push_back(e);
                }
            }
        }
        const size_t initial_slot_cap = moe_arena.cap_slots(initial_pages);
        ASSERT_GE(initial_slot_cap, 6U);
        ASSERT_GE(tok012_candidates.size(), initial_slot_cap);

        // Assign highest frequencies strictly to initial_slot_cap candidates from tokens 0..2
        // (leaving token 3's 8 experts AND remaining tok012 experts cold!).
        std::vector<float> profile(static_cast<size_t>(geom.num_experts), 0.1F);
        for (size_t s = 0U; s < initial_slot_cap; ++s) {
            profile[static_cast<size_t>(tok012_candidates[s])] =
                100.0F - static_cast<float>(s) * 2.0F;
        }
        for (int32_t s = 0; s < geom.top_k; ++s) {
            profile[static_cast<size_t>(routed_idx[static_cast<size_t>((3 * geom.top_k) + s)])] =
                0.01F;
        }

        ASSERT_EQ(moe_arena.seed_from_profile(profile, initial_pages, copy_stream.vmm_handle(),
                                              compute_stream.vmm_handle()),
                  WARP_OK);
        ASSERT_EQ(moe_arena.stats().mapped_pages, initial_pages);
        ASSERT_EQ(moe_arena.stats().hot_expert_count, initial_slot_cap);

        // Confirm token 3 has 0/8 hot experts!
        for (int32_t s = 0; s < geom.top_k; ++s) {
            const int32_t e = routed_idx[static_cast<size_t>((3 * geom.top_k) + s)];
            ASSERT_EQ(moe_arena.expert_slot(0U, static_cast<uint32_t>(e)), -1);
        }

        const auto* va_moe_base = reinterpret_cast<const uint8_t*>(
            static_cast<uintptr_t>(moe_arena.virtual_arena().base_va()));
        DevBuf<MoeInt4SlotTmaDescs> d_tma(is_int4 ? initial_slot_cap : 0U);
        auto reencode_int4_tma = [&]() {
            if (!is_int4) {
                return;
            }
            const auto slot_cap = static_cast<int32_t>(moe_arena.stats().slot_capacity);
            if (slot_cap > 0) {
                const MoeInt4ExpertWeights w_desc =
                    make_moe_int4_expert_weights(blob_layout, va_moe_base, d_expert_slot.ptr);
                ASSERT_EQ(moe_int4_encode_tma_table_slots(w_desc, slot_cap, geom.hidden_size,
                                                          geom.intermediate_size, d_tma.ptr,
                                                          compute_stream.handle),
                          WARP_OK);
            }
        };
        reencode_int4_tma();

        // Full-resident FP64 oracle across all 4 tokens (ground truth for Phases A, B, and C).
        const std::vector<int64_t> all_rows = {0LL, 1LL, 2LL, 3LL};
        const std::vector<double> full_ref =
            is_int4 ? ref_int4_rows_f64(h_x, routed_idx, routed_w, host_blobs_u8, blob_layout,
                                        geom.activation, all_rows)
                    : ref_nvfp4_rows_f64(h_x, routed_idx, routed_w, host_blobs_u8, h_nvfp4_scales,
                                         blob_layout, geom.activation, all_rows);

        const size_t dispatch_scratch_bytes =
            is_int4
                ? moe_int4_dispatch_scratch_layout(kNT, geom, cal).total_bytes
                : moe_nvfp4_dispatch_scratch_layout(kNT, geom, cal, kNvfp4FixedMidGs).total_bytes;
        DevBuf<uint8_t> d_dscratch(dispatch_scratch_bytes);
        DevBuf<float> d_y_gpu_f32(static_cast<size_t>(kNT * geom.hidden_size));
        DevBuf<float> d_y_cpu_f32(static_cast<size_t>(kNT * geom.hidden_size));
        DevBuf<__nv_bfloat16> d_y_merged_bf16(static_cast<size_t>(kNT * geom.hidden_size));
        DevBuf<uint32_t> d_online_counts(static_cast<size_t>(geom.num_experts));
        ScopedPinnedWorklist pinned_wl;

        std::vector<uint32_t> expected_step_counts(static_cast<size_t>(geom.num_experts), 0U);
        for (const int32_t e : routed_idx) {
            ++expected_step_counts[static_cast<size_t>(e)];
        }

        auto run_hybrid_step_and_verify = [&](const char* phase_tag, bool expect_tok3_zero_gpu,
                                              std::vector<uint32_t>& out_online_counts,
                                              CpuColdWorklist& out_wl) {
            SCOPED_TRACE(phase_tag);
            ASSERT_EQ(cudaMemsetAsync(d_online_counts.ptr, 0, d_online_counts.bytes(),
                                      compute_stream.handle),
                      cudaSuccess);
            d_rscratch.fill_sentinel(kSentinelByte, compute_stream.handle);
            d_dscratch.fill_sentinel(kSentinelByte, compute_stream.handle);
            d_idx.fill_sentinel(kSentinelByte, compute_stream.handle);
            d_w.fill_sentinel(kSentinelByte, compute_stream.handle);
            d_y_gpu_f32.fill_sentinel(kSentinelByte, compute_stream.handle);
            d_y_merged_bf16.fill_sentinel(kSentinelByte, compute_stream.handle);
            pinned_wl.fill_sentinel();
            ASSERT_EQ(cudaStreamSynchronize(compute_stream.handle), cudaSuccess);

            {
                const PdlScope pdl;
                ASSERT_EQ(moe_router_forward(executor, pipeline, r_params, compute_stream.handle),
                          WARP_OK);
                if (is_int4) {
                    const MoeInt4DispatchParams dp{
                        .x_bf16 = d_x.ptr,
                        .topk_indices = d_idx.ptr,
                        .topk_weights = d_w.ptr,
                        .weights = make_moe_int4_expert_weights(blob_layout, va_moe_base,
                                                                d_expert_slot.ptr),
                        .d_tma_table = d_tma.ptr,
                        .tma_indexed_by_expert = false,
                        .m = kNT,
                        .geom = geom,
                        .cal = cal,
                        .scratch = d_dscratch.ptr,
                        .scratch_bytes = d_dscratch.bytes(),
                        .d_online_counts = d_online_counts.ptr,
                        .d_pinned_cold_worklist = pinned_wl.ptr,
                    };
                    ASSERT_EQ(
                        moe_int4_dispatch_layer_f32(dp, d_y_gpu_f32.ptr, compute_stream.handle),
                        WARP_OK);
                } else {
                    const MoeNvfp4DispatchParams dp{
                        .x_bf16 = d_x.ptr,
                        .topk_indices = d_idx.ptr,
                        .topk_weights = d_w.ptr,
                        .experts = make_moe_nvfp4_expert_table(
                            blob_layout, va_moe_base, d_expert_slot.ptr, d_nvfp4_scales.ptr),
                        .m = kNT,
                        .geom = geom,
                        .cal = cal,
                        .scratch = d_dscratch.ptr,
                        .scratch_bytes = d_dscratch.bytes(),
                        .fixed_mid_global_scale = kNvfp4FixedMidGs,
                        .d_online_counts = d_online_counts.ptr,
                        .d_pinned_cold_worklist = pinned_wl.ptr,
                    };
                    ASSERT_EQ(
                        moe_nvfp4_dispatch_layer_f32(dp, d_y_gpu_f32.ptr, compute_stream.handle),
                        WARP_OK);
                }
            }
            ASSERT_EQ(cudaStreamSynchronize(compute_stream.handle), cudaSuccess);

            out_online_counts = d_online_counts.download();
            EXPECT_EQ(out_online_counts, expected_step_counts);

            std::memcpy(&out_wl, pinned_wl.ptr, sizeof(CpuColdWorklist));
            EXPECT_EQ(out_wl.num_tokens, static_cast<uint32_t>(kNT));
            EXPECT_GT(out_wl.num_cold_experts, 0U);

            if (expect_tok3_zero_gpu) {
                const std::vector<float> gpu_f32 = d_y_gpu_f32.download();
                const size_t tok3_base = static_cast<size_t>(3LL * geom.hidden_size);
                for (int64_t c = 0LL; c < geom.hidden_size; ++c) {
                    EXPECT_EQ(gpu_f32[tok3_base + static_cast<size_t>(c)], 0.0F);
                }
            }

            // Evaluate strictly cold experts on CPU from PinnedWarpArena, upload, and merge.
            const std::vector<float> h_y_cpu =
                is_int4 ? eval_int4_cold_worklist_f32(h_x, out_wl, moe_arena, blob_layout,
                                                      geom.activation, kNT)
                        : eval_nvfp4_cold_worklist_f32(h_x, out_wl, moe_arena, h_nvfp4_scales,
                                                       blob_layout, geom.activation, kNT);
            d_y_cpu_f32.upload(h_y_cpu);

            {
                const PdlScope pdl;
                ASSERT_EQ(moe_merge_gpu_cpu_f32_to_bf16(d_y_gpu_f32.ptr, d_y_cpu_f32.ptr,
                                                        d_y_merged_bf16.ptr, kNT, geom.hidden_size,
                                                        compute_stream.handle),
                          WARP_OK);
            }
            ASSERT_EQ(cudaStreamSynchronize(compute_stream.handle), cudaSuccess);

            const std::vector<double> got_merged =
                extract_rows_f64(d_y_merged_bf16.download(), geom.hidden_size, all_rows);
            EXPECT_GT(cosine_similarity(full_ref, got_merged), 0.999);
        };

        // ---- Phase A: Initial Hybrid Decode ----
        std::vector<uint32_t> counts_a;
        CpuColdWorklist wl_a{};
        run_hybrid_step_and_verify("Phase A (initial hybrid decode)", true, counts_a, wl_a);
        const uint32_t cold_count_a = wl_a.num_cold_experts;

        // Record which experts currently sit in the tail slots that will be evicted during borrow.
        const size_t expected_reclaim = borrow_pages - 1U;
        const size_t expected_after_pages = initial_pages - expected_reclaim;
        const size_t expected_after_cap = moe_arena.cap_slots(expected_after_pages);
        ASSERT_LT(expected_after_cap, initial_slot_cap);
        std::vector<int32_t> retracted_experts;
        for (size_t s = expected_after_cap; s < initial_slot_cap; ++s) {
            const int32_t e = moe_arena.slot_expert(s);
            if (e >= 0) {
                retracted_experts.push_back(e);
            }
        }
        ASSERT_FALSE(retracted_experts.empty());

        // ---- Phase B: ScopedEncoderBorrow Retraction ----
        {
            auto borrow_out = ScopedEncoderBorrow::acquire(scratch_arena, 0U, borrow_pages);
            ASSERT_TRUE(borrow_out.ok()) << borrow_out.error;
            const MoeArenaStats after_stats = moe_arena.stats();
            EXPECT_EQ(after_stats.mapped_pages, expected_after_pages);
            EXPECT_EQ(after_stats.slot_capacity, expected_after_cap);
            EXPECT_EQ(d_expert_slot.download(), moe_arena.snapshot_slot_table());
            for (const int32_t e : retracted_experts) {
                EXPECT_EQ(moe_arena.expert_slot(0U, static_cast<uint32_t>(e)), -1);
            }

            std::vector<uint32_t> counts_b;
            CpuColdWorklist wl_b{};
            run_hybrid_step_and_verify("Phase B (post-borrow retraction)", true, counts_b, wl_b);
            EXPECT_GT(wl_b.num_cold_experts, cold_count_a);

            // Verify every retracted expert routed in tokens 0..2 is now present in CpuColdWorklist!
            for (const int32_t re : retracted_experts) {
                bool found = false;
                for (uint32_t ci = 0U; ci < wl_b.num_cold_experts; ++ci) {
                    if (wl_b.entries[ci].expert_id == re) {
                        found = true;
                        break;
                    }
                }
                EXPECT_TRUE(found) << "Retracted expert " << re << " missing from CpuColdWorklist";
            }
        }
        // ScopedEncoderBorrow destroyed -> physical pages returned to reservoir!
        EXPECT_EQ(scratch_arena.encoder_mapped_pages(), 0U);

        // ---- Phase C: Background Async Promotion ----
        ASSERT_EQ(moe_arena.expand_tail_pages(initial_pages), WARP_OK);
        const MoeArenaStats expanded_stats = moe_arena.stats();
        ASSERT_EQ(expanded_stats.mapped_pages, initial_pages);
        ASSERT_EQ(expanded_stats.slot_capacity, initial_slot_cap);

        // Feed GPU online activation counts into MoeArena keep_hottest() EWMA (boosting token 3's
        // experts strongly so background promotion pulls cold experts into the freed tail slots!).
        std::vector<uint32_t> promo_counts = counts_a;
        for (int32_t s = 0; s < geom.top_k; ++s) {
            const int32_t e = routed_idx[static_cast<size_t>((3 * geom.top_k) + s)];
            promo_counts[static_cast<size_t>(e)] += 50U;
        }
        ASSERT_EQ(moe_arena.record_layer_activations(0U, promo_counts), WARP_OK);

        auto sub_out = moe_arena.submit_pending_promotions(copy_stream.vmm_handle(),
                                                           compute_stream.vmm_handle());
        ASSERT_TRUE(sub_out.ok()) << sub_out.error;
        ASSERT_GT(*sub_out.value, 0U);

        ASSERT_EQ(cudaStreamSynchronize(copy_stream.handle), cudaSuccess);
        auto commit_out = moe_arena.poll_and_commit_promotions(compute_stream.vmm_handle());
        ASSERT_TRUE(commit_out.ok()) << commit_out.error;
        EXPECT_EQ(*commit_out.value, *sub_out.value);
        EXPECT_EQ(d_expert_slot.download(), moe_arena.snapshot_slot_table());

        // Verify at least one previously cold token-3 expert is now promoted into a resident slot!
        size_t tok3_promoted = 0U;
        for (int32_t s = 0; s < geom.top_k; ++s) {
            const int32_t e = routed_idx[static_cast<size_t>((3 * geom.top_k) + s)];
            if (moe_arena.expert_slot(0U, static_cast<uint32_t>(e)) >= 0) {
                ++tok3_promoted;
            }
        }
        EXPECT_GT(tok3_promoted, 0U);

        reencode_int4_tma();

        std::vector<uint32_t> counts_c;
        CpuColdWorklist wl_c{};
        run_hybrid_step_and_verify("Phase C (post-promotion)", false, counts_c, wl_c);

        // Verify promoted experts are no longer in CpuColdWorklist!
        for (int32_t s = 0; s < geom.top_k; ++s) {
            const int32_t e = routed_idx[static_cast<size_t>((3 * geom.top_k) + s)];
            if (moe_arena.expert_slot(0U, static_cast<uint32_t>(e)) >= 0) {
                for (uint32_t ci = 0U; ci < wl_c.num_cold_experts; ++ci) {
                    EXPECT_NE(wl_c.entries[ci].expert_id, e);
                }
            }
        }
    };

    // INT4_SYM_G32: 16 pages = 32 MiB -> cap_slots(16) = 10; borrow 6 -> retract 5 -> 11 pages -> 6 slots.
    run_hybrid_lifecycle(make_int4_geom(), 16U, 4U, 6U);
    // NVFP4_PLANES: 12 pages = 24 MiB -> cap_slots(12) = 14; borrow 5 -> retract 4 -> 8 pages -> 9 slots.
    run_hybrid_lifecycle(make_nvfp4_geom(), 12U, 4U, 5U);
}

// =========================================================================
// Test 5: Heavy Prefill GroupedOnly (M = 256 INT4 W4A8 2D-TMA, M = 512
// NVFP4 W4A4) Double-Buffered VA_Scratch Streaming using real
// MoePrefillStreamCoordinator + MoeArena + ScratchArena + PinnedWarpArena
// with d_expert_ptrs directly (zero synthetic d_slot_mask workaround).
// =========================================================================
TEST(MoeE2eVmmGraphGpuTest, Test5PrefillDoubleBufferedVaScratchStreaming) {
    ASSERT_EQ(moe_int4_dispatch_prepare(64LL), WARP_OK);
    ASSERT_EQ(moe_nvfp4_dispatch_prepare(), WARP_OK);

    auto ops_out = make_cuda_vmm_driver_ops(0);
    ASSERT_TRUE(ops_out.ok()) << ops_out.error;
    const VmmDriverOps vmm_ops = *ops_out.value;

    const int sm = device_sm_count();
    const MoeDispatchCalibration cal = default_moe_dispatch_calibration(sm);
    uint32_t rng = 0x14050005U;

    auto run_streaming_prefill = [&](const MoeLayerGeometry& geom, int64_t m, size_t hot_pages,
                                     size_t batch_slots, size_t slab_pages) {
        const bool is_int4 = (geom.codec == WarpCodec::INT4_SYM_G32);
        SCOPED_TRACE(is_int4 ? "VA_Scratch Streaming INT4_SYM_G32 GroupedOnly"
                             : "VA_Scratch Streaming NVFP4_PLANES GroupedOnly");
        ASSERT_EQ(select_moe_dispatch_mode(m, geom, cal), MoeDispatchMode::GroupedOnly);

        auto lay_res = compute_moe_blob_layout(make_blob_layout_spec(geom));
        ASSERT_TRUE(lay_res.ok()) << lay_res.error;
        const MoeExpertBlobLayout& blob_layout = *lay_res.value;

        PinnedWarpArena pinned_experts = make_pinned_experts(blob_layout, rng);
        const auto* host_blobs_u8 = reinterpret_cast<const uint8_t*>(pinned_experts.data());

        std::vector<float> h_nvfp4_scales;
        DevBuf<float> d_nvfp4_scales(is_int4 ? 0U : static_cast<size_t>(geom.num_experts) * 3U);
        if (!is_int4) {
            h_nvfp4_scales = make_nvfp4_expert_scales(geom.num_experts, geom.hidden_size,
                                                      geom.intermediate_size, rng);
            d_nvfp4_scales.upload(h_nvfp4_scales);
        }

        ScopedStream compute_stream;
        ScopedStream copy_stream;
        StreamQuiescer quiescer(vmm_ops);
        vmm_test::ScopedStreamRegistration reg_compute(quiescer, compute_stream.vmm_handle());
        vmm_test::ScopedStreamRegistration reg_copy(quiescer, copy_stream.vmm_handle());
        ASSERT_EQ(reg_compute.register_now(), WARP_OK);
        ASSERT_EQ(reg_copy.register_now(), WARP_OK);

        PhysicalPageReservoirConfig res_cfg{};
        res_cfg.max_pages = slab_pages + hot_pages + 4U;
        res_cfg.init_stream = compute_stream.vmm_handle();
        auto res_out = PhysicalPageReservoir::create(vmm_ops, res_cfg);
        ASSERT_TRUE(res_out.ok()) << res_out.error;
        PhysicalPageReservoir& reservoir = **res_out.value;

        auto scratch_out =
            ScratchArena::create(reservoir, quiescer,
                                 ScratchArenaConfig{.slab_bytes = slab_pages * kVmmPageBytes,
                                                    .encoder_region_bytes = 2ULL * kVmmPageBytes,
                                                    .persistent_bytes = 0ULL});
        ASSERT_TRUE(scratch_out.ok()) << scratch_out.error;
        ScratchArena scratch_arena = std::move(*scratch_out.value);

        DevBuf<int32_t> d_arena_slot(static_cast<size_t>(geom.num_experts));
        MoeArenaConfig moe_cfg{};
        moe_cfg.num_layers = 1U;
        moe_cfg.num_experts = static_cast<uint32_t>(geom.num_experts);
        moe_cfg.blob_stride_bytes = blob_layout.blob_stride_bytes;
        moe_cfg.backing_mode = MoeBackingMode::HybridPinned;
        moe_cfg.host_experts_base = pinned_experts.data();
        moe_cfg.host_experts_bytes = pinned_experts.size();
        moe_cfg.d_expert_slot_va =
            static_cast<VmmDevicePtr>(reinterpret_cast<uintptr_t>(d_arena_slot.ptr));
        moe_cfg.max_pages = hot_pages;
        moe_cfg.default_compute_stream = compute_stream.vmm_handle();
        moe_cfg.transfer_ops = make_cuda_moe_transfer_ops();

        auto moe_out = MoeArena::create(reservoir, quiescer, moe_cfg);
        ASSERT_TRUE(moe_out.ok()) << moe_out.error;
        MoeArena& moe_arena = **moe_out.value;

        // Zipf profile so hottest experts live in VA_MoE and cold tail streams via VA_Scratch.
        std::vector<float> prof(static_cast<size_t>(geom.num_experts));
        for (int32_t e = 0; e < geom.num_experts; ++e) {
            prof[static_cast<size_t>(e)] = 1.0F / static_cast<float>(e + 1);
        }
        ASSERT_EQ(moe_arena.seed_from_profile(prof, hot_pages, copy_stream.vmm_handle(),
                                              compute_stream.vmm_handle()),
                  WARP_OK);
        const size_t hot_count = moe_arena.stats().hot_expert_count;
        ASSERT_GT(hot_count, 0U);
        ASSERT_LT(hot_count, static_cast<size_t>(geom.num_experts));

        const uint64_t stream_buf_bytes =
            2ULL * static_cast<uint64_t>(batch_slots) * blob_layout.blob_stride_bytes;
        auto slice_out = scratch_arena.alloc(stream_buf_bytes, kMoeScratchAlignBytes);
        ASSERT_TRUE(slice_out.ok()) << slice_out.error;

        auto coord_out =
            MoePrefillStreamCoordinator::create(slice_out.value->va, slice_out.value->size_bytes,
                                                blob_layout.blob_stride_bytes, batch_slots);
        ASSERT_TRUE(coord_out.ok()) << coord_out.error;
        const MoePrefillStreamCoordinator& coord = *coord_out.value;

        const std::vector<MoeStreamBatch> batches = coord.plan_layer(moe_arena, 0U);
        ASSERT_GE(batches.size(), 3U);

        const std::vector<__nv_bfloat16> h_x = make_bf16_input(m, geom.hidden_size, rng);
        const RoutingData rt = make_routing(m, geom.num_experts, geom.top_k, true, rng);
        const DevBuf<__nv_bfloat16> d_x(h_x);
        const DevBuf<int32_t> d_idx(rt.indices);
        const DevBuf<float> d_w(rt.weights);

        const size_t disp_sc_bytes =
            is_int4 ? moe_int4_dispatch_scratch_layout(m, geom, cal).total_bytes
                    : moe_nvfp4_dispatch_scratch_layout(m, geom, cal, kNvfp4FixedMidGs).total_bytes;
        DevBuf<uint8_t> d_disp_scratch(disp_sc_bytes);
        DevBuf<float> d_chunk_y(static_cast<size_t>(m * geom.hidden_size));
        DevBuf<float> d_accum_y(static_cast<size_t>(m * geom.hidden_size));
        d_accum_y.fill_sentinel(kSentinelByte, compute_stream.handle);

        // Per-bank device pointer tables and TMA descriptor tables (zero synthetic slot mask).
        std::array<DevBuf<const void*>, 2U> d_ptrs = {
            DevBuf<const void*>(static_cast<size_t>(geom.num_experts)),
            DevBuf<const void*>(static_cast<size_t>(geom.num_experts)),
        };
        std::array<DevBuf<MoeInt4SlotTmaDescs>, 2U> d_tma_bank = {
            DevBuf<MoeInt4SlotTmaDescs>(is_int4 ? static_cast<size_t>(geom.num_experts) : 0U),
            DevBuf<MoeInt4SlotTmaDescs>(is_int4 ? static_cast<size_t>(geom.num_experts) : 0U),
        };
        std::array<ScopedEvent, 2U> ev_bank_ready = {
            ScopedEvent(cudaEventDisableTiming),
            ScopedEvent(cudaEventDisableTiming),
        };
        std::array<ScopedEvent, 2U> ev_bank_done = {
            ScopedEvent(cudaEventDisableTiming),
            ScopedEvent(cudaEventDisableTiming),
        };
        std::array<bool, 2U> bank_used = {false, false};

        // Pre-enqueue batch 0 into bank 0 on copy_stream.
        ASSERT_EQ(coord.enqueue_batch_copies(moe_arena, batches[0], copy_stream.vmm_handle()),
                  WARP_OK);
        ASSERT_EQ(cudaEventRecord(ev_bank_ready[batches[0].bank].handle, copy_stream.handle),
                  cudaSuccess);

        std::vector<VmmDevicePtr> host_ptrs_u64(static_cast<size_t>(geom.num_experts), 0ULL);
        std::vector<const void*> host_ptrs_void(static_cast<size_t>(geom.num_experts), nullptr);
        const MoeInt4ExpertWeights int4_offsets =
            make_moe_int4_expert_weights(blob_layout, nullptr);
        const size_t total_out_elems = static_cast<size_t>(m * geom.hidden_size);

        for (size_t bi = 0U; bi < batches.size(); ++bi) {
            const uint32_t cur_bank = batches[bi].bank;

            // Overlap next batch's H2D on copy_stream into the alternate bank!
            if (bi + 1U < batches.size()) {
                const uint32_t next_bank = batches[bi + 1U].bank;
                if (bank_used[next_bank]) {
                    ASSERT_EQ(
                        cudaStreamWaitEvent(copy_stream.handle, ev_bank_done[next_bank].handle, 0U),
                        cudaSuccess);
                }
                ASSERT_EQ(coord.enqueue_batch_copies(moe_arena, batches[bi + 1U],
                                                     copy_stream.vmm_handle()),
                          WARP_OK);
                ASSERT_EQ(cudaEventRecord(ev_bank_ready[next_bank].handle, copy_stream.handle),
                          cudaSuccess);
            }

            // Batch 0 executes [VA_MoE hot slots + VA_Scratch bank 0 streamed slots];
            // batches bi > 0 execute strictly [VA_Scratch bank (bi&1) streamed slots] so every
            // expert is evaluated exactly once.
            ASSERT_EQ(coord.build_expert_ptrs(moe_arena, 0U, batches[bi], host_ptrs_u64), WARP_OK);
            if (bi > 0U) {
                for (int32_t e = 0; e < geom.num_experts; ++e) {
                    if (moe_arena.expert_slot(0U, static_cast<uint32_t>(e)) >= 0) {
                        host_ptrs_u64[static_cast<size_t>(e)] = 0ULL;
                    }
                }
            }
            for (int32_t e = 0; e < geom.num_experts; ++e) {
                const VmmDevicePtr va = host_ptrs_u64[static_cast<size_t>(e)];
                host_ptrs_void[static_cast<size_t>(e)] =
                    (va != 0ULL) ? reinterpret_cast<const void*>(static_cast<uintptr_t>(va))
                                 : nullptr;
            }

            d_ptrs[cur_bank].upload_async(host_ptrs_void, compute_stream.handle);
            if (is_int4) {
                ASSERT_EQ(moe_int4_encode_tma_table_ptrs(
                              host_ptrs_void.data(), geom.num_experts, int4_offsets,
                              geom.hidden_size, geom.intermediate_size, d_tma_bank[cur_bank].ptr,
                              compute_stream.handle),
                          WARP_OK);
            }

            ASSERT_EQ(
                cudaStreamWaitEvent(compute_stream.handle, ev_bank_ready[cur_bank].handle, 0U),
                cudaSuccess);

            float* dst_y = (bi == 0U) ? d_accum_y.ptr : d_chunk_y.ptr;
            if (bi > 0U) {
                d_chunk_y.fill_sentinel(kSentinelByte, compute_stream.handle);
            }
            d_disp_scratch.fill_sentinel(kSentinelByte, compute_stream.handle);

            {
                const PdlScope pdl;
                if (is_int4) {
                    const MoeInt4DispatchParams dp{
                        .x_bf16 = d_x.ptr,
                        .topk_indices = d_idx.ptr,
                        .topk_weights = d_w.ptr,
                        .weights = make_moe_int4_expert_weights(
                            blob_layout, nullptr, d_arena_slot.ptr, d_ptrs[cur_bank].ptr),
                        .d_tma_table = d_tma_bank[cur_bank].ptr,
                        .tma_indexed_by_expert = true,
                        .m = m,
                        .geom = geom,
                        .cal = cal,
                        .scratch = d_disp_scratch.ptr,
                        .scratch_bytes = d_disp_scratch.bytes(),
                    };
                    ASSERT_EQ(moe_int4_dispatch_layer_f32(dp, dst_y, compute_stream.handle),
                              WARP_OK);
                } else {
                    const MoeNvfp4DispatchParams dp{
                        .x_bf16 = d_x.ptr,
                        .topk_indices = d_idx.ptr,
                        .topk_weights = d_w.ptr,
                        .experts = make_moe_nvfp4_expert_table(
                            blob_layout, nullptr, d_arena_slot.ptr, d_nvfp4_scales.ptr,
                            reinterpret_cast<const uint8_t* const*>(d_ptrs[cur_bank].ptr)),
                        .m = m,
                        .geom = geom,
                        .cal = cal,
                        .scratch = d_disp_scratch.ptr,
                        .scratch_bytes = d_disp_scratch.bytes(),
                        .fixed_mid_global_scale = kNvfp4FixedMidGs,
                    };
                    ASSERT_EQ(moe_nvfp4_dispatch_layer_f32(dp, dst_y, compute_stream.handle),
                              WARP_OK);
                }
            }

            if (bi > 0U) {
                constexpr uint32_t kThreads = 256U;
                const auto blocks =
                    static_cast<uint32_t>((total_out_elems + kThreads - 1U) / kThreads);
                test_accum_f32_kernel<<<blocks, kThreads, 0U, compute_stream.handle>>>(
                    d_accum_y.ptr, d_chunk_y.ptr, total_out_elems);
                ASSERT_EQ(cudaGetLastError(), cudaSuccess);
            }

            ASSERT_EQ(cudaEventRecord(ev_bank_done[cur_bank].handle, compute_stream.handle),
                      cudaSuccess);
            bank_used[cur_bank] = true;
        }

        ASSERT_EQ(cudaStreamSynchronize(compute_stream.handle), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(copy_stream.handle), cudaSuccess);
        const std::vector<float> streamed_y = d_accum_y.download();

        // Compare against full-resident GPU dispatch AND clean-room FP64 oracle!
        DevBuf<uint8_t> d_full_blobs(static_cast<size_t>(blob_layout.total_experts_bytes));
        ASSERT_EQ(cudaMemcpy(d_full_blobs.ptr, host_blobs_u8, d_full_blobs.bytes(),
                             cudaMemcpyHostToDevice),
                  cudaSuccess);
        DevBuf<float> d_full_y(total_out_elems);
        d_full_y.fill_sentinel(kSentinelByte, compute_stream.handle);
        d_disp_scratch.fill_sentinel(kSentinelByte, compute_stream.handle);
        if (is_int4) {
            const MoeInt4ExpertWeights full_w =
                make_moe_int4_expert_weights(blob_layout, d_full_blobs.ptr);
            DevBuf<MoeInt4SlotTmaDescs> d_full_tma(static_cast<size_t>(geom.num_experts));
            ASSERT_EQ(moe_int4_encode_tma_table_slots(full_w, geom.num_experts, geom.hidden_size,
                                                      geom.intermediate_size, d_full_tma.ptr,
                                                      compute_stream.handle),
                      WARP_OK);
            const MoeInt4DispatchParams dp{
                .x_bf16 = d_x.ptr,
                .topk_indices = d_idx.ptr,
                .topk_weights = d_w.ptr,
                .weights = full_w,
                .d_tma_table = d_full_tma.ptr,
                .m = m,
                .geom = geom,
                .cal = cal,
                .scratch = d_disp_scratch.ptr,
                .scratch_bytes = d_disp_scratch.bytes(),
            };
            ASSERT_EQ(moe_int4_dispatch_layer_f32(dp, d_full_y.ptr, compute_stream.handle),
                      WARP_OK);
        } else {
            const MoeNvfp4DispatchParams dp{
                .x_bf16 = d_x.ptr,
                .topk_indices = d_idx.ptr,
                .topk_weights = d_w.ptr,
                .experts = make_moe_nvfp4_expert_table(blob_layout, d_full_blobs.ptr, nullptr,
                                                       d_nvfp4_scales.ptr),
                .m = m,
                .geom = geom,
                .cal = cal,
                .scratch = d_disp_scratch.ptr,
                .scratch_bytes = d_disp_scratch.bytes(),
                .fixed_mid_global_scale = kNvfp4FixedMidGs,
            };
            ASSERT_EQ(moe_nvfp4_dispatch_layer_f32(dp, d_full_y.ptr, compute_stream.handle),
                      WARP_OK);
        }
        ASSERT_EQ(cudaStreamSynchronize(compute_stream.handle), cudaSuccess);
        const std::vector<float> full_gpu_y = d_full_y.download();

        const std::vector<int64_t> eval_rows = sample_row_indices(m);
        const std::vector<double> streamed_f64 =
            extract_rows_f64(streamed_y, geom.hidden_size, eval_rows);
        const std::vector<double> full_gpu_f64 =
            extract_rows_f64(full_gpu_y, geom.hidden_size, eval_rows);
        const std::vector<double> oracle_f64 =
            is_int4 ? ref_int4_rows_f64(h_x, rt.indices, rt.weights, host_blobs_u8, blob_layout,
                                        geom.activation, eval_rows)
                    : ref_nvfp4_rows_f64(h_x, rt.indices, rt.weights, host_blobs_u8, h_nvfp4_scales,
                                         blob_layout, geom.activation, eval_rows);

        EXPECT_GT(cosine_similarity(full_gpu_f64, streamed_f64), 0.999);
        EXPECT_GT(cosine_similarity(oracle_f64, streamed_f64), is_int4 ? 0.99 : 0.98);
    };

    // INT4: M=256 (GroupedOnly W4A8 2D-TMA), 16 hot pages (~10 hot experts), batch_slots=16 -> 56 slab pages.
    run_streaming_prefill(make_int4_geom(), 256LL, 16U, 16U, 56U);
    // NVFP4: M=512 (GroupedOnly W4A4), 12 hot pages (~14 hot experts), batch_slots=32 -> 58 slab pages.
    run_streaming_prefill(make_nvfp4_geom(), 512LL, 12U, 32U, 58U);
}

// =========================================================================
// Test 5b: Regression test verifying d_expert_ptrs != nullptr with
// d_expert_slot == nullptr (nullptr cold entries + CpuColdWorklist +
// d_online_counts + 0/8 hot token) for BOTH INT4 and NVFP4 dispatchers.
// =========================================================================
TEST(MoeE2eVmmGraphGpuTest, Test5bExpertPtrsOnlyResidencyWithoutExpertSlot) {
    ASSERT_EQ(moe_int4_dispatch_prepare(64LL), WARP_OK);
    ASSERT_EQ(moe_nvfp4_dispatch_prepare(), WARP_OK);

    ScopedStream stream;
    const int sm = device_sm_count();
    const MoeDispatchCalibration cal = default_moe_dispatch_calibration(sm);
    uint32_t rng = 0x1405B005U;

    auto run_ptrs_only = [&](const MoeLayerGeometry& geom) {
        const bool is_int4 = (geom.codec == WarpCodec::INT4_SYM_G32);
        SCOPED_TRACE(is_int4 ? "d_expert_ptrs only INT4_SYM_G32"
                             : "d_expert_ptrs only NVFP4_PLANES");

        constexpr int64_t kM = 4LL;
        auto lay_res = compute_moe_blob_layout(make_blob_layout_spec(geom));
        ASSERT_TRUE(lay_res.ok()) << lay_res.error;
        const MoeExpertBlobLayout& blob_layout = *lay_res.value;

        std::vector<uint8_t> h_blobs(static_cast<size_t>(blob_layout.total_experts_bytes));
        for (int32_t e = 0; e < geom.num_experts; ++e) {
            uint8_t* dst =
                h_blobs.data() + (static_cast<size_t>(e) * blob_layout.blob_stride_bytes);
            if (is_int4) {
                fill_int4_expert_blob(dst, blob_layout, rng);
            } else {
                fill_nvfp4_expert_blob(dst, blob_layout, rng);
            }
        }
        const DevBuf<uint8_t> d_blobs(h_blobs);

        std::vector<float> h_nvfp4_scales;
        DevBuf<float> d_nvfp4_scales(is_int4 ? 0U : static_cast<size_t>(geom.num_experts) * 3U);
        if (!is_int4) {
            h_nvfp4_scales = make_nvfp4_expert_scales(geom.num_experts, geom.hidden_size,
                                                      geom.intermediate_size, rng);
            d_nvfp4_scales.upload(h_nvfp4_scales);
        }

        // Even experts are resident (non-null ptr); odd experts are cold (nullptr).
        std::vector<const void*> h_ptrs(static_cast<size_t>(geom.num_experts), nullptr);
        for (int32_t e = 0; e < geom.num_experts; e += 2) {
            h_ptrs[static_cast<size_t>(e)] =
                d_blobs.ptr + (static_cast<size_t>(e) * blob_layout.blob_stride_bytes);
        }
        const DevBuf<const void*> d_ptrs(h_ptrs);

        const std::vector<__nv_bfloat16> h_x = make_bf16_input(kM, geom.hidden_size, rng);
        RoutingData rt;
        rt.indices.resize(static_cast<size_t>(kM * geom.top_k));
        rt.weights.resize(static_cast<size_t>(kM * geom.top_k));
        std::vector<float> hot_only_weights(rt.weights.size(), 0.0F);
        std::vector<uint32_t> expected_online(static_cast<size_t>(geom.num_experts), 0U);
        for (int64_t t = 0LL; t < kM; ++t) {
            float w_sum = 0.0F;
            for (int32_t s = 0; s < geom.top_k; ++s) {
                // Token 3 picks strictly odd (cold) experts -> 0/8 hot; tokens 0..2 pick mixed.
                const int32_t e =
                    (t == 3LL) ? ((s * 2) + 1)
                               : static_cast<int32_t>(((t * 7LL) + (s * 5LL)) % geom.num_experts);
                const float w = rand_pos(rng, 0.1F, 1.0F);
                const size_t p = (static_cast<size_t>(t) * static_cast<size_t>(geom.top_k)) + s;
                rt.indices[p] = e;
                rt.weights[p] = w;
                w_sum += w;
                ++expected_online[static_cast<size_t>(e)];
            }
            for (int32_t s = 0; s < geom.top_k; ++s) {
                const size_t p = (static_cast<size_t>(t) * static_cast<size_t>(geom.top_k)) + s;
                rt.weights[p] /= w_sum;
                if (h_ptrs[static_cast<size_t>(rt.indices[p])] != nullptr) {
                    hot_only_weights[p] = rt.weights[p];
                }
            }
        }

        const DevBuf<__nv_bfloat16> d_x(h_x);
        const DevBuf<int32_t> d_idx(rt.indices);
        const DevBuf<float> d_w(rt.weights);
        DevBuf<uint32_t> d_online(static_cast<size_t>(geom.num_experts));
        ASSERT_EQ(cudaMemsetAsync(d_online.ptr, 0, d_online.bytes(), stream.handle), cudaSuccess);
        ScopedPinnedWorklist pinned_wl;
        pinned_wl.fill_sentinel();

        const size_t sc_bytes =
            is_int4
                ? moe_int4_dispatch_scratch_layout(kM, geom, cal).total_bytes
                : moe_nvfp4_dispatch_scratch_layout(kM, geom, cal, kNvfp4FixedMidGs).total_bytes;
        DevBuf<uint8_t> d_scratch(sc_bytes);
        DevBuf<float> d_out_f32(static_cast<size_t>(kM * geom.hidden_size));
        d_scratch.fill_sentinel(kSentinelByte, stream.handle);
        d_out_f32.fill_sentinel(kSentinelByte, stream.handle);

        {
            const PdlScope pdl;
            if (is_int4) {
                const MoeInt4DispatchParams dp{
                    .x_bf16 = d_x.ptr,
                    .topk_indices = d_idx.ptr,
                    .topk_weights = d_w.ptr,
                    .weights =
                        make_moe_int4_expert_weights(blob_layout, nullptr, nullptr, d_ptrs.ptr),
                    .d_tma_table = nullptr,
                    .tma_indexed_by_expert = false,
                    .m = kM,
                    .geom = geom,
                    .cal = cal,
                    .scratch = d_scratch.ptr,
                    .scratch_bytes = d_scratch.bytes(),
                    .d_online_counts = d_online.ptr,
                    .d_pinned_cold_worklist = pinned_wl.ptr,
                };
                ASSERT_EQ(moe_int4_dispatch_layer_f32(dp, d_out_f32.ptr, stream.handle), WARP_OK);
            } else {
                const MoeNvfp4DispatchParams dp{
                    .x_bf16 = d_x.ptr,
                    .topk_indices = d_idx.ptr,
                    .topk_weights = d_w.ptr,
                    .experts = make_moe_nvfp4_expert_table(
                        blob_layout, nullptr, nullptr, d_nvfp4_scales.ptr,
                        reinterpret_cast<const uint8_t* const*>(d_ptrs.ptr)),
                    .m = kM,
                    .geom = geom,
                    .cal = cal,
                    .scratch = d_scratch.ptr,
                    .scratch_bytes = d_scratch.bytes(),
                    .fixed_mid_global_scale = kNvfp4FixedMidGs,
                    .d_online_counts = d_online.ptr,
                    .d_pinned_cold_worklist = pinned_wl.ptr,
                };
                ASSERT_EQ(moe_nvfp4_dispatch_layer_f32(dp, d_out_f32.ptr, stream.handle), WARP_OK);
            }
        }
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

        // Online counters include both hot and cold experts.
        EXPECT_EQ(d_online.download(), expected_online);

        // Verify CpuColdWorklist matches exact cold routed pairs in ascending expert_id order.
        CpuColdWorklist wl{};
        std::memcpy(&wl, pinned_wl.ptr, sizeof(CpuColdWorklist));
        EXPECT_EQ(wl.num_tokens, static_cast<uint32_t>(kM));
        uint32_t expected_cold_experts = 0U;
        for (int32_t e = 0; e < geom.num_experts; ++e) {
            if (h_ptrs[static_cast<size_t>(e)] == nullptr &&
                expected_online[static_cast<size_t>(e)] > 0U) {
                ASSERT_LT(expected_cold_experts, wl.num_cold_experts);
                const CpuColdExpertEntry& ent = wl.entries[expected_cold_experts];
                EXPECT_EQ(ent.expert_id, e);
                uint8_t expected_tok_cnt = 0U;
                for (int64_t t = 0LL; t < kM; ++t) {
                    for (int32_t s = 0; s < geom.top_k; ++s) {
                        const size_t p =
                            (static_cast<size_t>(t) * static_cast<size_t>(geom.top_k)) + s;
                        if (rt.indices[p] == e) {
                            ASSERT_LT(expected_tok_cnt, ent.token_count);
                            EXPECT_EQ(ent.token_ids[expected_tok_cnt], static_cast<uint8_t>(t));
                            EXPECT_FLOAT_EQ(ent.weights[expected_tok_cnt], rt.weights[p]);
                            ++expected_tok_cnt;
                        }
                    }
                }
                EXPECT_EQ(ent.token_count, expected_tok_cnt);
                ++expected_cold_experts;
            }
        }
        EXPECT_EQ(wl.num_cold_experts, expected_cold_experts);
        ASSERT_GT(expected_cold_experts, 0U);

        const std::vector<float> got_f32 = d_out_f32.download();
        // Token 3 had 0/8 hot experts -> must deterministically write +0.0f.
        const size_t tok3_base = static_cast<size_t>(3LL * geom.hidden_size);
        for (int64_t c = 0LL; c < geom.hidden_size; ++c) {
            EXPECT_EQ(got_f32[tok3_base + static_cast<size_t>(c)], 0.0F);
        }

        const std::vector<int64_t> hot_rows = {0LL, 1LL, 2LL};
        const std::vector<double> ref_f64 =
            is_int4 ? ref_int4_rows_f64(h_x, rt.indices, hot_only_weights, h_blobs.data(),
                                        blob_layout, geom.activation, hot_rows)
                    : ref_nvfp4_rows_f64(h_x, rt.indices, hot_only_weights, h_blobs.data(),
                                         h_nvfp4_scales, blob_layout, geom.activation, hot_rows);
        const std::vector<double> got_f64 = extract_rows_f64(got_f32, geom.hidden_size, hot_rows);
        EXPECT_GT(cosine_similarity(ref_f64, got_f64), is_int4 ? 0.999 : 0.995);
    };

    run_ptrs_only(make_int4_geom());
    run_ptrs_only(make_nvfp4_geom());
}

// =========================================================================
// Test 5c: Multi-batch moe_int4_dispatch_slots_bf16 + single final
// moe_weighted_finalize_bf16 matches single-batch full-resident
// moe_int4_dispatch_layer_bf16 BIT-EXACT across TileOnly, HybridSplit,
// and GroupedOnly regimes regardless of expert batch partitioning.
// =========================================================================
TEST(MoeE2eVmmGraphGpuTest, Test5cInt4SlotAccumulationBitExactAcrossBatchPartitions) {
    ASSERT_EQ(moe_int4_dispatch_prepare(64LL), WARP_OK);
    ScopedStream stream;
    const int sm = device_sm_count();
    const MoeDispatchCalibration cal = default_moe_dispatch_calibration(sm);
    const MoeLayerGeometry geom = make_int4_geom();
    auto lay_res = compute_moe_blob_layout(make_blob_layout_spec(geom));
    ASSERT_TRUE(lay_res.ok()) << lay_res.error;
    const MoeExpertBlobLayout& blob_layout = *lay_res.value;

    uint32_t rng = 0x5C01A77CU;
    std::vector<uint8_t> h_blobs(static_cast<size_t>(blob_layout.total_experts_bytes));
    for (int32_t e = 0; e < geom.num_experts; ++e) {
        fill_int4_expert_blob(h_blobs.data() +
                                  (static_cast<size_t>(e) * blob_layout.blob_stride_bytes),
                              blob_layout, rng);
    }
    const DevBuf<uint8_t> d_blobs(h_blobs);
    const MoeInt4ExpertWeights full_w = make_moe_int4_expert_weights(blob_layout, d_blobs.ptr);
    DevBuf<MoeInt4SlotTmaDescs> d_tma(static_cast<size_t>(geom.num_experts));
    ASSERT_EQ(moe_int4_encode_tma_table_slots(full_w, geom.num_experts, geom.hidden_size,
                                              geom.intermediate_size, d_tma.ptr, stream.handle),
              WARP_OK);
    ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

    struct RegimeCase {
        const char* name;
        int64_t m;
        bool zipf;
    };
    const std::array<RegimeCase, 3U> cases = {{
        {"TileOnly_M8", 8LL, true},
        {"HybridSplit_M128_Zipf", 128LL, true},
        {"GroupedOnly_M256_Uniform", 256LL, false},
    }};
    const std::array<int32_t, 2U> batch_counts = {2, 5};

    for (const RegimeCase& rc : cases) {
        SCOPED_TRACE(rc.name);
        const std::vector<__nv_bfloat16> h_x = make_bf16_input(rc.m, geom.hidden_size, rng);
        const RoutingData rt = make_routing(rc.m, geom.num_experts, geom.top_k, rc.zipf, rng);
        const DevBuf<__nv_bfloat16> d_x(h_x);
        const DevBuf<int32_t> d_idx(rt.indices);
        const DevBuf<float> d_w(rt.weights);

        const MoeInt4DispatchScratchLayout sc_lay =
            moe_int4_dispatch_scratch_layout(rc.m, geom, cal);
        ASSERT_GT(sc_lay.total_bytes, 0U);
        DevBuf<uint8_t> d_scratch(sc_lay.total_bytes);
        DevBuf<__nv_bfloat16> d_ref(static_cast<size_t>(rc.m * geom.hidden_size));
        DevBuf<__nv_bfloat16> d_got(static_cast<size_t>(rc.m * geom.hidden_size));

        // Full-resident single-batch reference.
        d_scratch.fill_sentinel(kSentinelByte, stream.handle);
        d_ref.fill_sentinel(kSentinelByte, stream.handle);
        const MoeInt4DispatchParams ref_params{
            .x_bf16 = d_x.ptr,
            .topk_indices = d_idx.ptr,
            .topk_weights = d_w.ptr,
            .weights = full_w,
            .d_tma_table = d_tma.ptr,
            .tma_indexed_by_expert = false,
            .m = rc.m,
            .geom = geom,
            .cal = cal,
            .scratch = d_scratch.ptr,
            .scratch_bytes = d_scratch.bytes(),
        };
        ASSERT_EQ(moe_int4_dispatch_layer_bf16(ref_params, d_ref.ptr, stream.handle), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
        const std::vector<__nv_bfloat16> h_ref = d_ref.download();

        // Multi-batch disjoint expert partitions -> slot accumulation -> single final finalize.
        DevBuf<const void*> d_ptrs(static_cast<size_t>(geom.num_experts));
        std::vector<const void*> h_ptrs(static_cast<size_t>(geom.num_experts), nullptr);
        for (const int32_t num_batches : batch_counts) {
            d_scratch.fill_sentinel(kSentinelByte, stream.handle);
            d_got.fill_sentinel(kSentinelByte, stream.handle);
            __nv_bfloat16* d_slot_out = nullptr;
            for (int32_t b = 0; b < num_batches; ++b) {
                std::fill(h_ptrs.begin(), h_ptrs.end(), nullptr);
                for (int32_t e = 0; e < geom.num_experts; ++e) {
                    if ((e % num_batches) == b) {
                        h_ptrs[static_cast<size_t>(e)] =
                            d_blobs.ptr + (static_cast<size_t>(e) * blob_layout.blob_stride_bytes);
                    }
                }
                ASSERT_EQ(cudaMemcpyAsync(d_ptrs.ptr, h_ptrs.data(),
                                          h_ptrs.size() * sizeof(const void*),
                                          cudaMemcpyHostToDevice, stream.handle),
                          cudaSuccess);
                const MoeInt4DispatchParams batch_params{
                    .x_bf16 = d_x.ptr,
                    .topk_indices = d_idx.ptr,
                    .topk_weights = d_w.ptr,
                    .weights =
                        make_moe_int4_expert_weights(blob_layout, nullptr, nullptr, d_ptrs.ptr),
                    .d_tma_table = d_tma.ptr,
                    .tma_indexed_by_expert = true,
                    .m = rc.m,
                    .geom = geom,
                    .cal = cal,
                    .scratch = d_scratch.ptr,
                    .scratch_bytes = d_scratch.bytes(),
                };
                ASSERT_EQ(moe_int4_dispatch_slots_bf16(batch_params, &d_slot_out, stream.handle),
                          WARP_OK);
                ASSERT_NE(d_slot_out, nullptr);
            }
            ASSERT_EQ(moe_weighted_finalize_bf16(d_slot_out, d_idx.ptr, d_w.ptr, nullptr, nullptr,
                                                 d_got.ptr, rc.m, geom.hidden_size,
                                                 geom.num_experts, geom.top_k, stream.handle),
                      WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
            const std::vector<__nv_bfloat16> h_got = d_got.download();
            EXPECT_EQ(std::memcmp(h_got.data(), h_ref.data(), h_ref.size() * sizeof(__nv_bfloat16)),
                      0)
                << rc.name << " num_batches=" << num_batches;
        }
    }
}

// =========================================================================
// Test 5d: Multi-batch moe_nvfp4_dispatch_slots_bf16 + single final
// moe_weighted_finalize_bf16 matches single-batch full-resident
// moe_nvfp4_dispatch_layer_bf16 BIT-EXACT across TileOnly, HybridSplit,
// and GroupedOnly regimes regardless of expert batch partitioning.
// =========================================================================
TEST(MoeE2eVmmGraphGpuTest, Test5dNvfp4SlotAccumulationBitExactAcrossBatchPartitions) {
    ASSERT_EQ(moe_nvfp4_dispatch_prepare(), WARP_OK);
    ScopedStream stream;
    const int sm = device_sm_count();
    const MoeDispatchCalibration cal = default_moe_dispatch_calibration(sm);
    const MoeLayerGeometry geom = make_nvfp4_geom();
    auto lay_res = compute_moe_blob_layout(make_blob_layout_spec(geom));
    ASSERT_TRUE(lay_res.ok()) << lay_res.error;
    const MoeExpertBlobLayout& blob_layout = *lay_res.value;

    uint32_t rng = 0x5D02B88DU;
    std::vector<uint8_t> h_blobs(static_cast<size_t>(blob_layout.total_experts_bytes));
    for (int32_t e = 0; e < geom.num_experts; ++e) {
        fill_nvfp4_expert_blob(h_blobs.data() +
                                   (static_cast<size_t>(e) * blob_layout.blob_stride_bytes),
                               blob_layout, rng);
    }
    const std::vector<float> h_scales =
        make_nvfp4_expert_scales(geom.num_experts, geom.hidden_size, geom.intermediate_size, rng);
    const DevBuf<uint8_t> d_blobs(h_blobs);
    const DevBuf<float> d_scales(h_scales);
    const MoeNvfp4ExpertTable full_tbl =
        make_moe_nvfp4_expert_table(blob_layout, d_blobs.ptr, nullptr, d_scales.ptr);

    struct RegimeCase {
        const char* name;
        int64_t m;
        bool zipf;
        MoeDispatchMode expected_mode;
    };
    const std::array<RegimeCase, 3U> cases = {{
        {"TileOnly_M8", 8LL, true, MoeDispatchMode::TileOnly},
        {"HybridSplit_M128_Zipf", 128LL, true, MoeDispatchMode::HybridSplit},
        {"GroupedOnly_M512_Uniform", 512LL, false, MoeDispatchMode::GroupedOnly},
    }};
    const std::array<int32_t, 2U> batch_counts = {2, 5};

    for (const RegimeCase& rc : cases) {
        SCOPED_TRACE(rc.name);
        const std::vector<__nv_bfloat16> h_x = make_bf16_input(rc.m, geom.hidden_size, rng);
        const RoutingData rt = make_routing(rc.m, geom.num_experts, geom.top_k, rc.zipf, rng);
        const DevBuf<__nv_bfloat16> d_x(h_x);
        const DevBuf<int32_t> d_idx(rt.indices);
        const DevBuf<float> d_w(rt.weights);

        const MoeNvfp4DispatchScratchLayout sc_lay =
            moe_nvfp4_dispatch_scratch_layout(rc.m, geom, cal, kNvfp4FixedMidGs);
        ASSERT_GT(sc_lay.total_bytes, 0U);
        ASSERT_EQ(sc_lay.mode, rc.expected_mode);
        DevBuf<uint8_t> d_scratch(sc_lay.total_bytes);
        DevBuf<__nv_bfloat16> d_ref(static_cast<size_t>(rc.m * geom.hidden_size));
        DevBuf<__nv_bfloat16> d_got(static_cast<size_t>(rc.m * geom.hidden_size));

        // Full-resident single-batch reference.
        d_scratch.fill_sentinel(kSentinelByte, stream.handle);
        d_ref.fill_sentinel(kSentinelByte, stream.handle);
        const MoeNvfp4DispatchParams ref_params{
            .x_bf16 = d_x.ptr,
            .topk_indices = d_idx.ptr,
            .topk_weights = d_w.ptr,
            .experts = full_tbl,
            .m = rc.m,
            .geom = geom,
            .cal = cal,
            .scratch = d_scratch.ptr,
            .scratch_bytes = d_scratch.bytes(),
            .fixed_mid_global_scale = kNvfp4FixedMidGs,
        };
        ASSERT_EQ(moe_nvfp4_dispatch_layer_bf16(ref_params, d_ref.ptr, stream.handle), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
        const std::vector<__nv_bfloat16> h_ref = d_ref.download();

        // Multi-batch disjoint expert partitions -> slot accumulation -> single final finalize.
        DevBuf<const uint8_t*> d_ptrs(static_cast<size_t>(geom.num_experts));
        std::vector<const uint8_t*> h_ptrs(static_cast<size_t>(geom.num_experts), nullptr);
        constexpr int kAltSentinelByte = kSentinelByte ^ 0xFF;
        for (const int32_t num_batches : batch_counts) {
            d_scratch.fill_sentinel(kAltSentinelByte, stream.handle);
            d_got.fill_sentinel(kAltSentinelByte, stream.handle);
            __nv_bfloat16* d_slot_out = nullptr;
            for (int32_t b = 0; b < num_batches; ++b) {
                std::fill(h_ptrs.begin(), h_ptrs.end(), nullptr);
                for (int32_t e = 0; e < geom.num_experts; ++e) {
                    if ((e % num_batches) == b) {
                        h_ptrs[static_cast<size_t>(e)] =
                            d_blobs.ptr + (static_cast<size_t>(e) * blob_layout.blob_stride_bytes);
                    }
                }
                ASSERT_EQ(cudaMemcpyAsync(d_ptrs.ptr, h_ptrs.data(),
                                          h_ptrs.size() * sizeof(const uint8_t*),
                                          cudaMemcpyHostToDevice, stream.handle),
                          cudaSuccess);
                const MoeNvfp4DispatchParams batch_params{
                    .x_bf16 = d_x.ptr,
                    .topk_indices = d_idx.ptr,
                    .topk_weights = d_w.ptr,
                    .experts = make_moe_nvfp4_expert_table(blob_layout, nullptr, nullptr,
                                                           d_scales.ptr, d_ptrs.ptr),
                    .m = rc.m,
                    .geom = geom,
                    .cal = cal,
                    .scratch = d_scratch.ptr,
                    .scratch_bytes = d_scratch.bytes(),
                    .fixed_mid_global_scale = kNvfp4FixedMidGs,
                };
                ASSERT_EQ(moe_nvfp4_dispatch_slots_bf16(batch_params, &d_slot_out, stream.handle),
                          WARP_OK);
                ASSERT_NE(d_slot_out, nullptr);
            }
            ASSERT_EQ(moe_weighted_finalize_bf16(d_slot_out, d_idx.ptr, d_w.ptr, nullptr, nullptr,
                                                 d_got.ptr, rc.m, geom.hidden_size,
                                                 geom.num_experts, geom.top_k, stream.handle),
                      WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
            const std::vector<__nv_bfloat16> h_got = d_got.download();
            EXPECT_EQ(std::memcmp(h_got.data(), h_ref.data(), h_ref.size() * sizeof(__nv_bfloat16)),
                      0)
                << rc.name << " num_batches=" << num_batches;
        }
    }
}

// =========================================================================
// Test 6: Negative argument & sentinel preservation checks across
// moe_router_forward, moe_int4_dispatch_*, and moe_nvfp4_dispatch_*.
// =========================================================================
TEST(MoeE2eVmmGraphGpuTest, Test6NegativeArgsAndSentinelPreservation) {
    ASSERT_TRUE(CublasLtSession::shared().available());
    ASSERT_EQ(moe_int4_dispatch_prepare(64LL), WARP_OK);
    ASSERT_EQ(moe_nvfp4_dispatch_prepare(), WARP_OK);

    ScopedStream stream;
    const int sm = device_sm_count();
    const MoeDispatchCalibration cal = default_moe_dispatch_calibration(sm);
    const MoeLayerGeometry int4_geom = make_int4_geom();
    const MoeLayerGeometry nvfp4_geom = make_nvfp4_geom();

    // Pure-CPU scratch layout negative controls.
    EXPECT_EQ(moe_int4_dispatch_prepare(0LL), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(moe_int4_dispatch_scratch_layout(0LL, int4_geom, cal).total_bytes, 0U);
    EXPECT_EQ(moe_int4_dispatch_scratch_layout(8LL, nvfp4_geom, cal).total_bytes, 0U);
    EXPECT_EQ(
        moe_int4_dispatch_scratch_layout(8LL, int4_geom, MoeDispatchCalibration{}).total_bytes, 0U);
    EXPECT_EQ(moe_nvfp4_dispatch_scratch_layout(0LL, nvfp4_geom, cal).total_bytes, 0U);
    EXPECT_EQ(moe_nvfp4_dispatch_scratch_layout(8LL, int4_geom, cal).total_bytes, 0U);
    EXPECT_EQ(moe_nvfp4_dispatch_scratch_layout(8LL, nvfp4_geom, cal, -1.0F).total_bytes, 0U);
    EXPECT_EQ(moe_nvfp4_dispatch_scratch_layout(8LL, nvfp4_geom, cal,
                                                std::numeric_limits<float>::quiet_NaN())
                  .total_bytes,
              0U);

    DevBuf<std::byte> d_lt_ws(kCublasLtWorkspaceBytes);
    CublasLtPipelineState pipeline;
    ASSERT_EQ(pipeline.init(CublasLtSession::shared(), d_lt_ws.ptr, d_lt_ws.bytes()), WARP_OK);
    CublasLtExecutor executor;

    constexpr int64_t kM = 4LL;
    DevBuf<__nv_bfloat16> d_x(static_cast<size_t>(kM * kInt4H));
    DevBuf<__nv_bfloat16> d_proj(static_cast<size_t>(kInt4E * kInt4H));
    DevBuf<float> d_rscale(static_cast<size_t>(kInt4H));
    d_x.fill_sentinel(0, stream.handle);
    d_proj.fill_sentinel(0, stream.handle);
    d_rscale.fill_sentinel(0, stream.handle);
    ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
    DevBuf<int32_t> d_idx(static_cast<size_t>(kM * kInt4TopK));
    DevBuf<float> d_w(static_cast<size_t>(kM * kInt4TopK));
    DevBuf<__nv_bfloat16> d_out_bf16(static_cast<size_t>(kM * kInt4H));
    DevBuf<float> d_out_f32(static_cast<size_t>(kM * kInt4H));
    ScopedPinnedWorklist pinned_wl;

    const MoeRouterScratchLayout r_lay = moe_router_scratch_layout(kM, int4_geom, false);
    DevBuf<uint8_t> d_rscratch(r_lay.total_bytes);

    auto reset_sentinels = [&]() {
        d_idx.fill_sentinel(kSentinelByte, stream.handle);
        d_w.fill_sentinel(kSentinelByte, stream.handle);
        d_out_bf16.fill_sentinel(kSentinelByte, stream.handle);
        d_out_f32.fill_sentinel(kSentinelByte, stream.handle);
        d_rscratch.fill_sentinel(kSentinelByte, stream.handle);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
    };

    // Router negative controls (unprepared key, null router_scale, undersized/unaligned scratch).
    reset_sentinels();
    MoeRouterForwardParams bad_r{
        .x_bf16 = d_x.ptr,
        .router_proj_bf16 = d_proj.ptr,
        .router_scale_opt = d_rscale.ptr,
        .topk_indices_out = d_idx.ptr,
        .topk_weights_out = d_w.ptr,
        .m = kM,
        .geom = int4_geom,
        .scratch = d_rscratch.ptr,
        .scratch_bytes = d_rscratch.bytes(),
    };
    EXPECT_EQ(moe_router_forward(executor, pipeline, bad_r, stream.handle), WARP_ERR_INVALID_ARG);
    expect_all_sentinel(d_rscratch, "router_unprepared_scratch");
    expect_all_sentinel(d_idx, "router_unprepared_idx");
    expect_all_sentinel(d_w, "router_unprepared_w");

    const CublasLtAlgoKey r_key = make_moe_router_cublaslt_key(int4_geom, CublasLtRegime::Decode);
    ASSERT_EQ(executor.prepare_one(pipeline, {.key = r_key, .weight_sample = d_proj.raw_bytes()},
                                   stream.handle),
              WARP_OK);

    bad_r.router_scale_opt = nullptr; // Required for PreNormScaledSoftmax
    EXPECT_EQ(moe_router_forward(executor, pipeline, bad_r, stream.handle), WARP_ERR_INVALID_ARG);
    bad_r.router_scale_opt = d_rscale.ptr;

    bad_r.scratch_bytes = r_lay.total_bytes - 1U;
    EXPECT_EQ(moe_router_forward(executor, pipeline, bad_r, stream.handle), WARP_ERR_INVALID_ARG);
    bad_r.scratch_bytes = d_rscratch.bytes();

    bad_r.scratch = d_rscratch.ptr + 16U;
    bad_r.scratch_bytes = d_rscratch.bytes() - 16U;
    EXPECT_EQ(moe_router_forward(executor, pipeline, bad_r, stream.handle), WARP_ERR_INVALID_ARG);
    bad_r.scratch = d_rscratch.ptr;
    bad_r.scratch_bytes = d_rscratch.bytes();

    CublasLtPipelineState empty_pipeline;
    EXPECT_EQ(moe_router_forward(executor, empty_pipeline, bad_r, stream.handle),
              WARP_ERR_INVALID_ARG);
    expect_all_sentinel(d_rscratch, "router_invalid_args_scratch");
    expect_all_sentinel(d_idx, "router_invalid_args_idx");
    expect_all_sentinel(d_w, "router_invalid_args_w");

    // INT4 dispatch negative controls.
    const MoeInt4DispatchScratchLayout i4_lay =
        moe_int4_dispatch_scratch_layout(256LL, int4_geom, cal);
    DevBuf<uint8_t> d_i4_scratch(i4_lay.total_bytes);
    d_i4_scratch.fill_sentinel(kSentinelByte, stream.handle);
    ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

    auto i4_blob_res = compute_moe_blob_layout(make_blob_layout_spec(int4_geom));
    ASSERT_TRUE(i4_blob_res.ok());
    DevBuf<uint8_t> d_dummy_blob(static_cast<size_t>(i4_blob_res.value->blob_stride_bytes));

    MoeInt4DispatchParams bad_i4{
        .x_bf16 = d_x.ptr,
        .topk_indices = d_idx.ptr,
        .topk_weights = d_w.ptr,
        .weights = make_moe_int4_expert_weights(*i4_blob_res.value, d_dummy_blob.ptr),
        .d_tma_table = nullptr,
        .m = kM,
        .geom = int4_geom,
        .cal = cal,
        .scratch = d_i4_scratch.ptr,
        .scratch_bytes = d_i4_scratch.bytes(),
    };
    EXPECT_EQ(moe_int4_dispatch_layer_bf16(bad_i4, nullptr, stream.handle), WARP_ERR_INVALID_ARG);
    bad_i4.geom = nvfp4_geom;
    EXPECT_EQ(moe_int4_dispatch_layer_bf16(bad_i4, d_out_bf16.ptr, stream.handle),
              WARP_ERR_INVALID_ARG);
    bad_i4.geom = int4_geom;

    // Missing d_tma_table when HybridSplit (M=128) or GroupedOnly (M=256) is active.
    bad_i4.m = 128LL;
    EXPECT_EQ(moe_int4_dispatch_layer_bf16(bad_i4, d_out_bf16.ptr, stream.handle),
              WARP_ERR_INVALID_ARG);
    bad_i4.m = 256LL;
    EXPECT_EQ(moe_int4_dispatch_layer_bf16(bad_i4, d_out_bf16.ptr, stream.handle),
              WARP_ERR_INVALID_ARG);

    // d_expert_ptrs != nullptr with tma_indexed_by_expert == false must reject for HybridSplit / GroupedOnly.
    DevBuf<const void*> d_dummy_ptrs(static_cast<size_t>(kInt4E));
    DevBuf<MoeInt4SlotTmaDescs> d_dummy_tma(1U);
    bad_i4.weights =
        make_moe_int4_expert_weights(*i4_blob_res.value, nullptr, nullptr, d_dummy_ptrs.ptr);
    bad_i4.d_tma_table = d_dummy_tma.ptr;
    bad_i4.tma_indexed_by_expert = false;
    bad_i4.m = 128LL;
    EXPECT_EQ(moe_int4_dispatch_layer_bf16(bad_i4, d_out_bf16.ptr, stream.handle),
              WARP_ERR_INVALID_ARG);
    bad_i4.m = 256LL;
    EXPECT_EQ(moe_int4_dispatch_layer_bf16(bad_i4, d_out_bf16.ptr, stream.handle),
              WARP_ERR_INVALID_ARG);
    bad_i4.weights = make_moe_int4_expert_weights(*i4_blob_res.value, d_dummy_blob.ptr);
    bad_i4.d_tma_table = nullptr;
    bad_i4.m = kM;

    // Cold worklist with m = 17 > kMoeMaxColdTokens (16) must be rejected.
    bad_i4.m = static_cast<int64_t>(kMoeMaxColdTokens) + 1LL;
    bad_i4.d_pinned_cold_worklist = pinned_wl.ptr;
    EXPECT_EQ(moe_int4_dispatch_layer_f32(bad_i4, d_out_f32.ptr, stream.handle),
              WARP_ERR_INVALID_ARG);
    bad_i4.m = kM;
    bad_i4.d_pinned_cold_worklist = nullptr;

    // Undersized / unaligned scratch.
    bad_i4.scratch = d_i4_scratch.ptr + 16U;
    bad_i4.scratch_bytes = d_i4_scratch.bytes() - 16U;
    EXPECT_EQ(moe_int4_dispatch_layer_bf16(bad_i4, d_out_bf16.ptr, stream.handle),
              WARP_ERR_INVALID_ARG);
    bad_i4.scratch = d_i4_scratch.ptr;
    bad_i4.scratch_bytes = 64U;
    EXPECT_EQ(moe_int4_dispatch_layer_bf16(bad_i4, d_out_bf16.ptr, stream.handle),
              WARP_ERR_INVALID_ARG);

    // Both experts_base and d_expert_ptrs null.
    bad_i4.scratch_bytes = d_i4_scratch.bytes();
    bad_i4.weights.experts_base = nullptr;
    EXPECT_EQ(moe_int4_dispatch_layer_bf16(bad_i4, d_out_bf16.ptr, stream.handle),
              WARP_ERR_INVALID_ARG);

    // moe_int4_dispatch_slots_bf16 negative controls (null output pointer, cold worklist rejected).
    bad_i4.weights = make_moe_int4_expert_weights(*i4_blob_res.value, d_dummy_blob.ptr);
    EXPECT_EQ(moe_int4_dispatch_slots_bf16(bad_i4, nullptr, stream.handle), WARP_ERR_INVALID_ARG);
    __nv_bfloat16* dummy_slot_out = reinterpret_cast<__nv_bfloat16*>(0x1234U);
    bad_i4.d_pinned_cold_worklist = pinned_wl.ptr;
    EXPECT_EQ(moe_int4_dispatch_slots_bf16(bad_i4, &dummy_slot_out, stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(dummy_slot_out, reinterpret_cast<__nv_bfloat16*>(0x1234U));
    bad_i4.d_pinned_cold_worklist = nullptr;

    expect_all_sentinel(d_i4_scratch, "int4_negative_scratch");
    expect_all_sentinel(d_out_bf16, "int4_negative_out_bf16");
    expect_all_sentinel(d_out_f32, "int4_negative_out_f32");

    // NVFP4 dispatch negative controls.
    const MoeNvfp4DispatchScratchLayout nv_lay =
        moe_nvfp4_dispatch_scratch_layout(64LL, nvfp4_geom, cal, kNvfp4FixedMidGs);
    DevBuf<uint8_t> d_nv_scratch(nv_lay.total_bytes);
    d_nv_scratch.fill_sentinel(kSentinelByte, stream.handle);
    ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

    auto nv_blob_res = compute_moe_blob_layout(make_blob_layout_spec(nvfp4_geom));
    ASSERT_TRUE(nv_blob_res.ok());
    DevBuf<float> d_nv_scales(static_cast<size_t>(kNvfp4E) * 3U);

    MoeNvfp4DispatchParams bad_nv{
        .x_bf16 = d_x.ptr,
        .topk_indices = d_idx.ptr,
        .topk_weights = d_w.ptr,
        .experts = make_moe_nvfp4_expert_table(*nv_blob_res.value, d_dummy_blob.ptr, nullptr,
                                               d_nv_scales.ptr),
        .m = kM,
        .geom = nvfp4_geom,
        .cal = cal,
        .scratch = d_nv_scratch.ptr,
        .scratch_bytes = d_nv_scratch.bytes(),
        .fixed_mid_global_scale = kNvfp4FixedMidGs,
    };
    EXPECT_EQ(moe_nvfp4_dispatch_layer_bf16(bad_nv, nullptr, stream.handle), WARP_ERR_INVALID_ARG);
    bad_nv.geom = int4_geom;
    EXPECT_EQ(moe_nvfp4_dispatch_layer_bf16(bad_nv, d_out_bf16.ptr, stream.handle),
              WARP_ERR_INVALID_ARG);
    bad_nv.geom = nvfp4_geom;

    bad_nv.fixed_mid_global_scale = -0.5F;
    EXPECT_EQ(moe_nvfp4_dispatch_layer_bf16(bad_nv, d_out_bf16.ptr, stream.handle),
              WARP_ERR_INVALID_ARG);
    bad_nv.fixed_mid_global_scale = kNvfp4FixedMidGs;

    bad_nv.fixed_input_global_scale = std::numeric_limits<float>::infinity();
    EXPECT_EQ(moe_nvfp4_dispatch_layer_f32(bad_nv, d_out_f32.ptr, stream.handle),
              WARP_ERR_INVALID_ARG);
    bad_nv.fixed_input_global_scale = 0.0F;

    bad_nv.m = static_cast<int64_t>(kMoeMaxColdTokens) + 1LL;
    bad_nv.d_pinned_cold_worklist = pinned_wl.ptr;
    EXPECT_EQ(moe_nvfp4_dispatch_layer_f32(bad_nv, d_out_f32.ptr, stream.handle),
              WARP_ERR_INVALID_ARG);
    bad_nv.m = kM;
    bad_nv.d_pinned_cold_worklist = nullptr;

    bad_nv.experts.d_experts_scales = nullptr;
    EXPECT_EQ(moe_nvfp4_dispatch_layer_bf16(bad_nv, d_out_bf16.ptr, stream.handle),
              WARP_ERR_INVALID_ARG);
    bad_nv.experts.d_experts_scales = d_nv_scales.ptr;

    // moe_nvfp4_dispatch_slots_bf16 negative controls (null output, cold worklist/event rejected).
    EXPECT_EQ(moe_nvfp4_dispatch_slots_bf16(bad_nv, nullptr, stream.handle), WARP_ERR_INVALID_ARG);
    __nv_bfloat16* nv_slot_out = reinterpret_cast<__nv_bfloat16*>(0x1234U);
    bad_nv.d_pinned_cold_worklist = pinned_wl.ptr;
    EXPECT_EQ(moe_nvfp4_dispatch_slots_bf16(bad_nv, &nv_slot_out, stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(nv_slot_out, reinterpret_cast<__nv_bfloat16*>(0x1234U));
    bad_nv.d_pinned_cold_worklist = nullptr;

    ScopedEvent nv_cold_ev;
    bad_nv.ev_cold_worklist_ready = nv_cold_ev.handle;
    EXPECT_EQ(moe_nvfp4_dispatch_slots_bf16(bad_nv, &nv_slot_out, stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(nv_slot_out, reinterpret_cast<__nv_bfloat16*>(0x1234U));
    bad_nv.ev_cold_worklist_ready = nullptr;

    expect_all_sentinel(d_nv_scratch, "nvfp4_negative_scratch");
    expect_all_sentinel(d_out_bf16, "nvfp4_negative_out_bf16");
    expect_all_sentinel(d_out_f32, "nvfp4_negative_out_f32");
}

// =========================================================================
// Test 7 (*GateD*): Empirical Gate D Experiment ((D1) vs (D2) vs (D3)) on
// real sm_120 silicon across M in {1, 2, 4, 8, 16, 32, 64, 128, 256, 512},
// Uniform & Zipf, both INT4_SYM_G32 and NVFP4_PLANES (C2), L2Flush = 64 MiB,
// interleaved per-iteration timing.
// =========================================================================
TEST(MoeE2eVmmGraphGpuTest, Test7GateDInt4AndNvfp4EmpiricalDispatchSweep) {
    ASSERT_EQ(moe_int4_dispatch_prepare(512LL), WARP_OK);
    ASSERT_EQ(moe_nvfp4_dispatch_prepare(), WARP_OK);

    ScopedStream stream;
    ScopedEvent ev_start;
    ScopedEvent ev_stop;
    const int sm = device_sm_count();

    int l2_bytes = 0;
    ASSERT_EQ(cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, 0), cudaSuccess);
    const uint64_t l2_arg =
        std::max<uint64_t>(static_cast<uint64_t>(l2_bytes), 32ULL * 1024ULL * 1024ULL);
    L2Flush l2_flush(l2_arg);
    ASSERT_TRUE(l2_flush.valid());

    constexpr std::array<int64_t, 10U> kSweepM = {1LL,  2LL,  4LL,   8LL,   16LL,
                                                  32LL, 64LL, 128LL, 256LL, 512LL};
    constexpr std::array<int64_t, 6U> kSwitchSweep = {8LL, 12LL, 16LL, 17LL, 24LL, 32LL};
    constexpr int kWarmup = 5;
    constexpr int kIters = 21;
    uint32_t rng = 0x140D000DU;

    auto run_interleaved =
        [&](const std::vector<std::function<void()>>& fns) -> std::vector<double> {
        const size_t n = fns.size();
        for (int w = 0; w < kWarmup; ++w) {
            for (size_t c = 0U; c < n; ++c) {
                EXPECT_EQ(l2_flush.flush(stream.handle), cudaSuccess);
                fns[c]();
            }
        }
        EXPECT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

        std::vector<std::vector<double>> samples(n);
        for (auto& s : samples) {
            s.reserve(kIters);
        }
        for (int it = 0; it < kIters; ++it) {
            for (size_t c = 0U; c < n; ++c) {
                EXPECT_EQ(l2_flush.flush(stream.handle), cudaSuccess);
                EXPECT_EQ(cudaEventRecord(ev_start.handle, stream.handle), cudaSuccess);
                fns[c]();
                EXPECT_EQ(cudaEventRecord(ev_stop.handle, stream.handle), cudaSuccess);
                EXPECT_EQ(cudaEventSynchronize(ev_stop.handle), cudaSuccess);
                float ms = 0.0F;
                EXPECT_EQ(cudaEventElapsedTime(&ms, ev_start.handle, ev_stop.handle), cudaSuccess);
                samples[c].push_back(static_cast<double>(ms) * 1000.0);
            }
        }
        std::vector<double> medians(n);
        for (size_t c = 0U; c < n; ++c) {
            std::sort(samples[c].begin(), samples[c].end());
            medians[c] = samples[c][samples[c].size() / 2U];
        }
        return medians;
    };

    // ---- Gate D Part 1: INT4_SYM_G32 (128 x 704x2816, top_k=8, GeGLU) ----
    {
        const MoeLayerGeometry geom = make_int4_geom();
        auto lay_res = compute_moe_blob_layout(make_blob_layout_spec(geom));
        ASSERT_TRUE(lay_res.ok()) << lay_res.error;
        const MoeExpertBlobLayout& blob_layout = *lay_res.value;

        std::vector<uint8_t> h_blobs(static_cast<size_t>(blob_layout.total_experts_bytes));
        for (int32_t e = 0; e < kInt4E; ++e) {
            fill_int4_expert_blob(h_blobs.data() +
                                      (static_cast<size_t>(e) * blob_layout.blob_stride_bytes),
                                  blob_layout, rng);
        }
        const DevBuf<uint8_t> d_blobs(h_blobs);
        const MoeInt4ExpertWeights w_desc = make_moe_int4_expert_weights(blob_layout, d_blobs.ptr);
        DevBuf<MoeInt4SlotTmaDescs> d_tma(static_cast<size_t>(kInt4E));
        ASSERT_EQ(moe_int4_encode_tma_table_slots(w_desc, kInt4E, kInt4H, kInt4I, d_tma.ptr,
                                                  stream.handle),
                  WARP_OK);

        const MoeAlignScratchLayout max_align =
            moe_align_scratch_layout(512LL, kInt4E, kInt4TopK, kMoeDefaultPrefillBlockM);
        const MoeInt4W4A16ScratchLayout max_tile =
            moe_int4_w4a16_tile_scratch_layout(512LL, kInt4H, kInt4I, kInt4E, kInt4TopK, sm);
        const MoeInt4W4A8ScratchLayout max_grp = moe_int4_w4a8_grouped_scratch_layout(
            512LL, kInt4H, kInt4I, kInt4E, kInt4TopK, kMoeDefaultPrefillBlockM);
        DevBuf<uint8_t> d_align_sc(max_align.total_bytes);
        DevBuf<uint8_t> d_tile_sc(max_tile.total_bytes);
        DevBuf<uint8_t> d_grp_sc(max_grp.total_bytes);
        DevBuf<__nv_bfloat16> d_slot_out(static_cast<size_t>(512LL * kInt4TopK * kInt4H));
        DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(512LL * kInt4H));
        const MoeDispatchCalibration cal = default_moe_dispatch_calibration(sm);
        size_t max_disp_bytes = 0U;
        for (const int64_t m : kSweepM) {
            max_disp_bytes = std::max(max_disp_bytes,
                                      moe_int4_dispatch_scratch_layout(m, geom, cal).total_bytes);
        }
        DevBuf<uint8_t> d_disp_sc(max_disp_bytes);

        for (const bool zipf : {false, true}) {
            std::printf(
                "\n[Gate D INT4_SYM_G32 128x704x2816 GeGLU] dist=%s (L2Flush=%zu MiB, sm=%d)\n",
                zipf ? "Zipf" : "Uniform", l2_flush.bytes() / (1024U * 1024U), sm);
            std::printf(
                "   M |  W4A16 |   W4A8 | D2_sw8 | D2_s12 | D2_s16 | D2_s17 | D2_s24 | D2_s32 | "
                "Disp   | Winner\n");

            for (const int64_t m : kSweepM) {
                const std::vector<__nv_bfloat16> h_x = make_bf16_input(m, kInt4H, rng);
                const RoutingData rt = make_routing(m, kInt4E, kInt4TopK, zipf, rng);
                const DevBuf<__nv_bfloat16> d_x(h_x);
                const DevBuf<int32_t> d_idx(rt.indices);
                const DevBuf<float> d_w(rt.weights);

                const MoeAlignScratchLayout a_lay =
                    moe_align_scratch_layout(m, kInt4E, kInt4TopK, kMoeDefaultPrefillBlockM);
                const MoeInt4W4A16ScratchLayout t_lay =
                    moe_int4_w4a16_tile_scratch_layout(m, kInt4H, kInt4I, kInt4E, kInt4TopK, sm);
                const MoeInt4W4A8ScratchLayout g_lay = moe_int4_w4a8_grouped_scratch_layout(
                    m, kInt4H, kInt4I, kInt4E, kInt4TopK, kMoeDefaultPrefillBlockM);

                std::vector<std::function<void()>> fns;
                // 0: Pure W4A16
                fns.emplace_back([&]() {
                    const PdlScope pdl;
                    MoeAlignWorkspace ws{};
                    EXPECT_EQ(moe_align_and_split(d_idx.ptr, d_w.ptr, nullptr, nullptr, m, kInt4E,
                                                  kInt4TopK, 17LL, kMoeDefaultPrefillBlockM,
                                                  d_align_sc.ptr, a_lay.total_bytes, nullptr, &ws,
                                                  stream.handle),
                              WARP_OK);
                    EXPECT_EQ(moe_int4_w4a16_tile_layer_bf16(
                                  d_x.ptr, d_idx.ptr, d_w.ptr, w_desc, ws, d_out.ptr, m, kInt4H,
                                  kInt4I, kInt4E, kInt4TopK, MoeActivation::GeGlu, sm,
                                  MoeExpertFilter::AllResident, d_tile_sc.ptr, t_lay.total_bytes,
                                  stream.handle),
                              WARP_OK);
                });
                // 1: Pure W4A8
                fns.emplace_back([&]() {
                    const PdlScope pdl;
                    MoeAlignWorkspace ws{};
                    EXPECT_EQ(moe_align_and_split(d_idx.ptr, d_w.ptr, nullptr, nullptr, m, kInt4E,
                                                  kInt4TopK, 17LL, kMoeDefaultPrefillBlockM,
                                                  d_align_sc.ptr, a_lay.total_bytes, nullptr, &ws,
                                                  stream.handle),
                              WARP_OK);
                    EXPECT_EQ(moe_int4_w4a8_grouped_layer_bf16(
                                  d_x.ptr, d_idx.ptr, d_w.ptr, w_desc, d_tma.ptr, false, ws,
                                  d_out.ptr, m, kInt4H, kInt4I, kInt4E, kInt4TopK,
                                  kMoeDefaultPrefillBlockM, MoeActivation::GeGlu,
                                  MoeExpertFilter::AllResident, 0LL, d_grp_sc.ptr,
                                  g_lay.total_bytes, stream.handle),
                              WARP_OK);
                });
                // 2..7: Hybrid D2 sweep
                for (const int64_t sw : kSwitchSweep) {
                    fns.emplace_back([&, sw]() {
                        const PdlScope pdl;
                        MoeAlignWorkspace ws{};
                        EXPECT_EQ(moe_align_and_split(
                                      d_idx.ptr, d_w.ptr, nullptr, nullptr, m, kInt4E, kInt4TopK,
                                      sw, kMoeDefaultPrefillBlockM, d_align_sc.ptr,
                                      a_lay.total_bytes, nullptr, &ws, stream.handle),
                                  WARP_OK);
                        auto* act_bf16 =
                            reinterpret_cast<__nv_bfloat16*>(d_tile_sc.ptr + t_lay.act_bf16_offset);
                        EXPECT_EQ(moe_int4_w4a16_tile_gate_up_act(
                                      d_x.ptr, w_desc, ws, act_bf16, m, kInt4H, kInt4I, kInt4E,
                                      kInt4TopK, MoeActivation::GeGlu, sm,
                                      MoeExpertFilter::SmallOnly, d_tile_sc.ptr, t_lay.total_bytes,
                                      stream.handle),
                                  WARP_OK);
                        EXPECT_EQ(moe_int4_w4a16_tile_down(
                                      act_bf16, w_desc, ws, d_slot_out.ptr, m, kInt4H, kInt4I,
                                      kInt4E, kInt4TopK, sm, MoeExpertFilter::SmallOnly,
                                      d_tile_sc.ptr, t_lay.total_bytes, stream.handle),
                                  WARP_OK);
                        auto* a1_c =
                            reinterpret_cast<int8_t*>(d_grp_sc.ptr + g_lay.act1_codes_offset);
                        auto* a1_s =
                            reinterpret_cast<float*>(d_grp_sc.ptr + g_lay.act1_scales_offset);
                        auto* a2_c =
                            reinterpret_cast<int8_t*>(d_grp_sc.ptr + g_lay.act2_codes_offset);
                        auto* a2_s =
                            reinterpret_cast<float*>(d_grp_sc.ptr + g_lay.act2_scales_offset);
                        EXPECT_EQ(moe_permute_act_q8_g32_bf16(d_x.ptr, ws, a1_c, a1_s, m, kInt4H,
                                                              kInt4TopK, kMoeDefaultPrefillBlockM,
                                                              MoeExpertFilter::LargeOnly, sw,
                                                              stream.handle),
                                  WARP_OK);
                        EXPECT_EQ(moe_int4_w4a8_grouped_gate_up_act(
                                      a1_c, a1_s, w_desc, d_tma.ptr, false, ws, a2_c, a2_s, kInt4H,
                                      kInt4I, kMoeDefaultPrefillBlockM, MoeActivation::GeGlu,
                                      MoeExpertFilter::LargeOnly, sw, stream.handle),
                                  WARP_OK);
                        EXPECT_EQ(moe_int4_w4a8_grouped_down(
                                      a2_c, a2_s, w_desc, d_tma.ptr, false, ws, d_slot_out.ptr, m,
                                      kInt4H, kInt4I, kInt4TopK, kMoeDefaultPrefillBlockM,
                                      MoeExpertFilter::LargeOnly, sw, stream.handle),
                                  WARP_OK);
                        EXPECT_EQ(moe_weighted_finalize_bf16(d_slot_out.ptr, d_idx.ptr, d_w.ptr,
                                                             nullptr, nullptr, d_out.ptr, m, kInt4H,
                                                             kInt4E, kInt4TopK, stream.handle),
                                  WARP_OK);
                    });
                }
                // 8: Locked-in Dispatcher
                const MoeInt4DispatchParams dp{
                    .x_bf16 = d_x.ptr,
                    .topk_indices = d_idx.ptr,
                    .topk_weights = d_w.ptr,
                    .weights = w_desc,
                    .d_tma_table = d_tma.ptr,
                    .m = m,
                    .geom = geom,
                    .cal = cal,
                    .scratch = d_disp_sc.ptr,
                    .scratch_bytes = d_disp_sc.bytes(),
                };
                fns.emplace_back([&]() {
                    const PdlScope pdl;
                    EXPECT_EQ(moe_int4_dispatch_layer_bf16(dp, d_out.ptr, stream.handle), WARP_OK);
                });

                const std::vector<double> us = run_interleaved(fns);
                const std::array<const char*, 8U> names = {"W4A16",  "W4A8",   "D2_sw8", "D2_s12",
                                                           "D2_s16", "D2_s17", "D2_s24", "D2_s32"};
                size_t best_i = 0U;
                for (size_t i = 1U; i < 8U; ++i) {
                    if (us[i] < us[best_i]) {
                        best_i = i;
                    }
                }
                std::printf(
                    " %3lld | %6.1f | %6.1f | %6.1f | %6.1f | %6.1f | %6.1f | %6.1f | %6.1f | "
                    "%6.1f | %s\n",
                    static_cast<long long>(m), us[0], us[1], us[2], us[3], us[4], us[5], us[6],
                    us[7], us[8], names[best_i]);
            }
        }
    }

    // ---- Gate D Part 2: NVFP4_PLANES (256 x 512x2048, top_k=8, SwiGLU, C2) ----
    {
        const MoeLayerGeometry geom = make_nvfp4_geom();
        auto lay_res = compute_moe_blob_layout(make_blob_layout_spec(geom));
        ASSERT_TRUE(lay_res.ok()) << lay_res.error;
        const MoeExpertBlobLayout& blob_layout = *lay_res.value;

        std::vector<uint8_t> h_blobs(static_cast<size_t>(blob_layout.total_experts_bytes));
        for (int32_t e = 0; e < kNvfp4E; ++e) {
            fill_nvfp4_expert_blob(h_blobs.data() +
                                       (static_cast<size_t>(e) * blob_layout.blob_stride_bytes),
                                   blob_layout, rng);
        }
        const std::vector<float> h_scales =
            make_nvfp4_expert_scales(kNvfp4E, kNvfp4H, kNvfp4I, rng);
        const DevBuf<uint8_t> d_blobs(h_blobs);
        const DevBuf<float> d_scales(h_scales);
        const MoeNvfp4ExpertTable exp_tbl =
            make_moe_nvfp4_expert_table(blob_layout, d_blobs.ptr, nullptr, d_scales.ptr);

        const MoeAlignScratchLayout max_align32 =
            moe_align_scratch_layout(512LL, kNvfp4E, kNvfp4TopK, kMoeNvfp4GroupedBlockM32);
        const MoeAlignScratchLayout max_align64 =
            moe_align_scratch_layout(512LL, kNvfp4E, kNvfp4TopK, kMoeNvfp4GroupedBlockM64);
        const MoeNvfp4TileScratchLayout max_tile =
            moe_nvfp4_tile_scratch_layout(512LL, kNvfp4E, kNvfp4TopK, kNvfp4H, kNvfp4I, sm);
        const MoeNvfp4GroupedScratchLayout max_grp32 = moe_nvfp4_grouped_scratch_layout(
            512LL, kNvfp4E, kNvfp4TopK, kNvfp4H, kNvfp4I, kMoeNvfp4GroupedBlockM32,
            MoeNvfp4GroupedMode::DirectNvfp4Epilogue);
        const MoeNvfp4GroupedScratchLayout max_grp64 = moe_nvfp4_grouped_scratch_layout(
            512LL, kNvfp4E, kNvfp4TopK, kNvfp4H, kNvfp4I, kMoeNvfp4GroupedBlockM64,
            MoeNvfp4GroupedMode::DirectNvfp4Epilogue);
        DevBuf<uint8_t> d_align_sc(std::max(max_align32.total_bytes, max_align64.total_bytes));
        DevBuf<uint8_t> d_tile_sc(max_tile.total_bytes);
        DevBuf<uint8_t> d_grp_sc(std::max(max_grp32.total_bytes, max_grp64.total_bytes));
        DevBuf<__nv_bfloat16> d_slot_out(static_cast<size_t>(512LL * kNvfp4TopK * kNvfp4H));
        DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(512LL * kNvfp4H));
        const MoeDispatchCalibration cal = default_moe_dispatch_calibration(sm);
        size_t max_disp_bytes = 0U;
        for (const int64_t m : kSweepM) {
            max_disp_bytes = std::max(
                max_disp_bytes,
                moe_nvfp4_dispatch_scratch_layout(m, geom, cal, kNvfp4FixedMidGs).total_bytes);
        }
        DevBuf<uint8_t> d_disp_sc(max_disp_bytes);

        for (const bool zipf : {false, true}) {
            std::printf(
                "\n[Gate D NVFP4_PLANES 256x512x2048 SwiGLU C2] dist=%s (L2Flush=%zu MiB, sm=%d)\n",
                zipf ? "Zipf" : "Uniform", l2_flush.bytes() / (1024U * 1024U), sm);
            std::printf(
                "   M |  W4A16 | W4A4_32| W4A4_64| 32_s8  | 32_s12 | 32_s16 | 32_s17 | 32_s24 | "
                "32_s32 | 64_s8  | 64_s12 | 64_s16 | 64_s17 | 64_s24 | 64_s32 | Disp   | Winner\n");

            for (const int64_t m : kSweepM) {
                const std::vector<__nv_bfloat16> h_x = make_bf16_input(m, kNvfp4H, rng);
                const RoutingData rt = make_routing(m, kNvfp4E, kNvfp4TopK, zipf, rng);
                const DevBuf<__nv_bfloat16> d_x(h_x);
                const DevBuf<int32_t> d_idx(rt.indices);
                const DevBuf<float> d_w(rt.weights);

                const MoeAlignScratchLayout a32 =
                    moe_align_scratch_layout(m, kNvfp4E, kNvfp4TopK, kMoeNvfp4GroupedBlockM32);
                const MoeAlignScratchLayout a64 =
                    moe_align_scratch_layout(m, kNvfp4E, kNvfp4TopK, kMoeNvfp4GroupedBlockM64);
                const MoeNvfp4TileScratchLayout t_lay =
                    moe_nvfp4_tile_scratch_layout(m, kNvfp4E, kNvfp4TopK, kNvfp4H, kNvfp4I, sm);
                const MoeNvfp4GroupedScratchLayout g32 = moe_nvfp4_grouped_scratch_layout(
                    m, kNvfp4E, kNvfp4TopK, kNvfp4H, kNvfp4I, kMoeNvfp4GroupedBlockM32,
                    MoeNvfp4GroupedMode::DirectNvfp4Epilogue);
                const MoeNvfp4GroupedScratchLayout g64 = moe_nvfp4_grouped_scratch_layout(
                    m, kNvfp4E, kNvfp4TopK, kNvfp4H, kNvfp4I, kMoeNvfp4GroupedBlockM64,
                    MoeNvfp4GroupedMode::DirectNvfp4Epilogue);

                std::vector<std::function<void()>> fns;
                // 0: Pure W4A16
                fns.emplace_back([&]() {
                    const PdlScope pdl;
                    MoeAlignWorkspace ws{};
                    EXPECT_EQ(moe_align_and_split(d_idx.ptr, d_w.ptr, nullptr, nullptr, m, kNvfp4E,
                                                  kNvfp4TopK, 17LL, kMoeNvfp4GroupedBlockM32,
                                                  d_align_sc.ptr, a32.total_bytes, nullptr, &ws,
                                                  stream.handle),
                              WARP_OK);
                    EXPECT_EQ(moe_nvfp4_w4a16_tile_layer(
                                  d_x.ptr, exp_tbl, ws, d_slot_out.ptr, m, kNvfp4H, kNvfp4I,
                                  kNvfp4E, kNvfp4TopK, MoeActivation::SwiGlu, sm, false,
                                  d_tile_sc.ptr, t_lay.total_bytes, stream.handle),
                              WARP_OK);
                    EXPECT_EQ(moe_weighted_finalize_bf16(d_slot_out.ptr, d_idx.ptr, d_w.ptr,
                                                         nullptr, nullptr, d_out.ptr, m, kNvfp4H,
                                                         kNvfp4E, kNvfp4TopK, stream.handle),
                              WARP_OK);
                });
                // 1: Pure W4A4 BM=32
                fns.emplace_back([&]() {
                    const PdlScope pdl;
                    MoeAlignWorkspace ws{};
                    EXPECT_EQ(moe_align_and_split(d_idx.ptr, d_w.ptr, nullptr, nullptr, m, kNvfp4E,
                                                  kNvfp4TopK, 17LL, kMoeNvfp4GroupedBlockM32,
                                                  d_align_sc.ptr, a32.total_bytes, nullptr, &ws,
                                                  stream.handle),
                              WARP_OK);
                    EXPECT_EQ(moe_nvfp4_w4a4_grouped_layer(
                                  d_x.ptr, exp_tbl, ws, d_slot_out.ptr, m, kNvfp4H, kNvfp4I,
                                  kNvfp4E, kNvfp4TopK, MoeActivation::SwiGlu,
                                  MoeNvfp4GroupedMode::DirectNvfp4Epilogue,
                                  kMoeNvfp4GroupedBlockM32, false, d_grp_sc.ptr, g32.total_bytes,
                                  stream.handle, kNvfp4FixedMidGs),
                              WARP_OK);
                    EXPECT_EQ(moe_weighted_finalize_bf16(d_slot_out.ptr, d_idx.ptr, d_w.ptr,
                                                         nullptr, nullptr, d_out.ptr, m, kNvfp4H,
                                                         kNvfp4E, kNvfp4TopK, stream.handle),
                              WARP_OK);
                });
                // 2: Pure W4A4 BM=64
                fns.emplace_back([&]() {
                    const PdlScope pdl;
                    MoeAlignWorkspace ws{};
                    EXPECT_EQ(moe_align_and_split(d_idx.ptr, d_w.ptr, nullptr, nullptr, m, kNvfp4E,
                                                  kNvfp4TopK, 17LL, kMoeNvfp4GroupedBlockM64,
                                                  d_align_sc.ptr, a64.total_bytes, nullptr, &ws,
                                                  stream.handle),
                              WARP_OK);
                    EXPECT_EQ(moe_nvfp4_w4a4_grouped_layer(
                                  d_x.ptr, exp_tbl, ws, d_slot_out.ptr, m, kNvfp4H, kNvfp4I,
                                  kNvfp4E, kNvfp4TopK, MoeActivation::SwiGlu,
                                  MoeNvfp4GroupedMode::DirectNvfp4Epilogue,
                                  kMoeNvfp4GroupedBlockM64, false, d_grp_sc.ptr, g64.total_bytes,
                                  stream.handle, kNvfp4FixedMidGs),
                              WARP_OK);
                    EXPECT_EQ(moe_weighted_finalize_bf16(d_slot_out.ptr, d_idx.ptr, d_w.ptr,
                                                         nullptr, nullptr, d_out.ptr, m, kNvfp4H,
                                                         kNvfp4E, kNvfp4TopK, stream.handle),
                              WARP_OK);
                });
                // 3..8: Hybrid D2 BM=32
                for (const int64_t sw : kSwitchSweep) {
                    fns.emplace_back([&, sw]() {
                        const PdlScope pdl;
                        MoeAlignWorkspace ws{};
                        EXPECT_EQ(moe_align_and_split(d_idx.ptr, d_w.ptr, nullptr, nullptr, m,
                                                      kNvfp4E, kNvfp4TopK, sw,
                                                      kMoeNvfp4GroupedBlockM32, d_align_sc.ptr,
                                                      a32.total_bytes, nullptr, &ws, stream.handle),
                                  WARP_OK);
                        EXPECT_EQ(moe_nvfp4_w4a16_tile_layer(
                                      d_x.ptr, exp_tbl, ws, d_slot_out.ptr, m, kNvfp4H, kNvfp4I,
                                      kNvfp4E, kNvfp4TopK, MoeActivation::SwiGlu, sm, true,
                                      d_tile_sc.ptr, t_lay.total_bytes, stream.handle),
                                  WARP_OK);
                        EXPECT_EQ(moe_nvfp4_w4a4_grouped_layer(
                                      d_x.ptr, exp_tbl, ws, d_slot_out.ptr, m, kNvfp4H, kNvfp4I,
                                      kNvfp4E, kNvfp4TopK, MoeActivation::SwiGlu,
                                      MoeNvfp4GroupedMode::DirectNvfp4Epilogue,
                                      kMoeNvfp4GroupedBlockM32, true, d_grp_sc.ptr, g32.total_bytes,
                                      stream.handle, kNvfp4FixedMidGs),
                                  WARP_OK);
                        EXPECT_EQ(moe_weighted_finalize_bf16(
                                      d_slot_out.ptr, d_idx.ptr, d_w.ptr, nullptr, nullptr,
                                      d_out.ptr, m, kNvfp4H, kNvfp4E, kNvfp4TopK, stream.handle),
                                  WARP_OK);
                    });
                }
                // 9..14: Hybrid D2 BM=64
                for (const int64_t sw : kSwitchSweep) {
                    fns.emplace_back([&, sw]() {
                        const PdlScope pdl;
                        MoeAlignWorkspace ws{};
                        EXPECT_EQ(moe_align_and_split(d_idx.ptr, d_w.ptr, nullptr, nullptr, m,
                                                      kNvfp4E, kNvfp4TopK, sw,
                                                      kMoeNvfp4GroupedBlockM64, d_align_sc.ptr,
                                                      a64.total_bytes, nullptr, &ws, stream.handle),
                                  WARP_OK);
                        EXPECT_EQ(moe_nvfp4_w4a16_tile_layer(
                                      d_x.ptr, exp_tbl, ws, d_slot_out.ptr, m, kNvfp4H, kNvfp4I,
                                      kNvfp4E, kNvfp4TopK, MoeActivation::SwiGlu, sm, true,
                                      d_tile_sc.ptr, t_lay.total_bytes, stream.handle),
                                  WARP_OK);
                        EXPECT_EQ(moe_nvfp4_w4a4_grouped_layer(
                                      d_x.ptr, exp_tbl, ws, d_slot_out.ptr, m, kNvfp4H, kNvfp4I,
                                      kNvfp4E, kNvfp4TopK, MoeActivation::SwiGlu,
                                      MoeNvfp4GroupedMode::DirectNvfp4Epilogue,
                                      kMoeNvfp4GroupedBlockM64, true, d_grp_sc.ptr, g64.total_bytes,
                                      stream.handle, kNvfp4FixedMidGs),
                                  WARP_OK);
                        EXPECT_EQ(moe_weighted_finalize_bf16(
                                      d_slot_out.ptr, d_idx.ptr, d_w.ptr, nullptr, nullptr,
                                      d_out.ptr, m, kNvfp4H, kNvfp4E, kNvfp4TopK, stream.handle),
                                  WARP_OK);
                    });
                }
                // 15: Locked-in Dispatcher
                const MoeNvfp4DispatchParams dp{
                    .x_bf16 = d_x.ptr,
                    .topk_indices = d_idx.ptr,
                    .topk_weights = d_w.ptr,
                    .experts = exp_tbl,
                    .m = m,
                    .geom = geom,
                    .cal = cal,
                    .scratch = d_disp_sc.ptr,
                    .scratch_bytes = d_disp_sc.bytes(),
                    .fixed_mid_global_scale = kNvfp4FixedMidGs,
                };
                fns.emplace_back([&]() {
                    const PdlScope pdl;
                    EXPECT_EQ(moe_nvfp4_dispatch_layer_bf16(dp, d_out.ptr, stream.handle), WARP_OK);
                });

                const std::vector<double> us = run_interleaved(fns);
                const std::array<const char*, 15U> names = {
                    "W4A16",  "W4A4_32", "W4A4_64", "32_s8",  "32_s12",
                    "32_s16", "32_s17",  "32_s24",  "32_s32", "64_s8",
                    "64_s12", "64_s16",  "64_s17",  "64_s24", "64_s32"};
                size_t best_i = 0U;
                for (size_t i = 1U; i < 15U; ++i) {
                    if (us[i] < us[best_i]) {
                        best_i = i;
                    }
                }
                std::printf(
                    " %3lld | %6.1f | %6.1f | %6.1f | %6.1f | %6.1f | %6.1f | %6.1f | %6.1f | "
                    "%6.1f | %6.1f | %6.1f | %6.1f | %6.1f | %6.1f | %6.1f | %6.1f | %s\n",
                    static_cast<long long>(m), us[0], us[1], us[2], us[3], us[4], us[5], us[6],
                    us[7], us[8], us[9], us[10], us[11], us[12], us[13], us[14], us[15],
                    names[best_i]);
            }
        }
    }
}

} // namespace
} // namespace warp::kernels
