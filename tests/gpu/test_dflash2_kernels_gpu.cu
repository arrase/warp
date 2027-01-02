#include "dflash2_kernels.hpp"
#include "dflash2_types.hpp"
#include "golden.hpp"
#include "warp/cublaslt_executor.hpp"
#include "warp/kernels/elementwise.hpp"
#include "warp/pdl_state.hpp"
#include "warp/safetensors.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace warp::speculative_dflash2 {
namespace {

inline constexpr uint16_t kSentinelBf16Bits = 0x7FC1U;
inline constexpr uint16_t kNanBf16Bits = 0x7FC0U;
inline constexpr uint32_t kSentinelF32Bits = 0x7FC01234U;
inline constexpr int32_t kSentinelI32 = -999;
inline constexpr size_t kCublasWorkspaceBytes = 32ULL * 1024ULL * 1024ULL;
inline constexpr uint32_t kProdHidden = 2048U;
inline constexpr uint32_t kProdIntermediate = 6144U;
inline constexpr uint32_t kProdHeads = 16U;
inline constexpr uint32_t kProdKvHeads = 2U;
inline constexpr uint32_t kProdHeadDim = 128U;
inline constexpr uint32_t kProdWindow = 2048U;
inline constexpr uint32_t kProdRingCap = 2112U;
inline constexpr uint32_t kProdConvGroup = 16U;
inline constexpr uint32_t kProdSelectorRank = 256U;
inline constexpr uint32_t kProdTopK = 16U;
inline constexpr uint32_t kProdLayers = 5U;
inline constexpr uint32_t kProdMaskTokenId = 248077U;
inline constexpr uint32_t kProdVocabSize = 248320U;
inline constexpr float kProdEps = 1.0e-6F;
inline constexpr float kProdRopeTheta = 1.0e7F;

__global__ void fill_u16_pattern_kernel(uint16_t* dst, size_t count, uint16_t pattern) {
    const size_t idx =
        (static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x)) + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t i = idx; i < count; i += stride) {
        dst[i] = pattern;
    }
}

__global__ void fill_u32_pattern_kernel(uint32_t* dst, size_t count, uint32_t pattern) {
    const size_t idx =
        (static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x)) + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t i = idx; i < count; i += stride) {
        dst[i] = pattern;
    }
}

void fill_bf16_bits(__nv_bfloat16* ptr, size_t count, uint16_t bits, cudaStream_t stream) {
    if (count == 0U) {
        return;
    }
    constexpr uint32_t kThreads = 256U;
    const auto blocks =
        static_cast<uint32_t>(std::min<size_t>(65535U, (count + kThreads - 1U) / kThreads));
    fill_u16_pattern_kernel<<<blocks, kThreads, 0U, stream>>>(reinterpret_cast<uint16_t*>(ptr),
                                                              count, bits);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
}

void fill_f32_sentinel(float* ptr, size_t count, cudaStream_t stream,
                       uint32_t bits = kSentinelF32Bits) {
    if (count == 0U) {
        return;
    }
    constexpr uint32_t kThreads = 256U;
    const auto blocks =
        static_cast<uint32_t>(std::min<size_t>(65535U, (count + kThreads - 1U) / kThreads));
    fill_u32_pattern_kernel<<<blocks, kThreads, 0U, stream>>>(reinterpret_cast<uint32_t*>(ptr),
                                                              count, bits);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
}

void fill_i32_sentinel(int32_t* ptr, size_t count, int32_t val, cudaStream_t stream) {
    if (count == 0U) {
        return;
    }
    const uint32_t bits = std::bit_cast<uint32_t>(val);
    constexpr uint32_t kThreads = 256U;
    const auto blocks =
        static_cast<uint32_t>(std::min<size_t>(65535U, (count + kThreads - 1U) / kThreads));
    fill_u32_pattern_kernel<<<blocks, kThreads, 0U, stream>>>(reinterpret_cast<uint32_t*>(ptr),
                                                              count, bits);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
}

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
    GpuBuf(GpuBuf&& other) noexcept : ptr(other.ptr), bytes(other.bytes) {
        other.ptr = nullptr;
        other.bytes = 0U;
    }
    GpuBuf& operator=(GpuBuf&&) = delete;

    void upload(const void* src, size_t n_bytes, cudaStream_t stream) const {
        ASSERT_LE(n_bytes, bytes);
        ASSERT_EQ(cudaMemcpyAsync(ptr, src, n_bytes, cudaMemcpyHostToDevice, stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    }

    void download(void* dst, size_t n_bytes, cudaStream_t stream) const {
        ASSERT_LE(n_bytes, bytes);
        ASSERT_EQ(cudaMemcpyAsync(dst, ptr, n_bytes, cudaMemcpyDeviceToHost, stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    }

    template <typename T> [[nodiscard]] T* as() const noexcept { return reinterpret_cast<T*>(ptr); }
};

struct MappedPinnedBuf {
    void* host_ptr = nullptr;
    void* dev_ptr = nullptr;
    size_t bytes = 0U;

    explicit MappedPinnedBuf(size_t n_bytes) : bytes(n_bytes) {
        if (n_bytes > 0U) {
            EXPECT_EQ(cudaHostAlloc(&host_ptr, n_bytes,
                                    cudaHostAllocPortable | cudaHostAllocMapped),
                      cudaSuccess);
            if (host_ptr != nullptr) {
                EXPECT_EQ(cudaHostGetDevicePointer(&dev_ptr, host_ptr, 0U), cudaSuccess);
            }
        }
    }
    ~MappedPinnedBuf() {
        if (host_ptr != nullptr) {
            (void)cudaFreeHost(host_ptr);
        }
    }

    MappedPinnedBuf(const MappedPinnedBuf&) = delete;
    MappedPinnedBuf& operator=(const MappedPinnedBuf&) = delete;
    MappedPinnedBuf(MappedPinnedBuf&&) = delete;
    MappedPinnedBuf& operator=(MappedPinnedBuf&&) = delete;

    template <typename T> [[nodiscard]] T* host() const noexcept {
        return reinterpret_cast<T*>(host_ptr);
    }
    template <typename T> [[nodiscard]] T* dev() const noexcept {
        return reinterpret_cast<T*>(dev_ptr);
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

[[nodiscard]] uint16_t bf16_bits(__nv_bfloat16 v) noexcept {
    const __nv_bfloat16_raw raw = v;
    return raw.x;
}

[[nodiscard]] __nv_bfloat16 bf16_from_bits(uint16_t bits) noexcept {
    return __nv_bfloat16(__nv_bfloat16_raw{bits});
}

[[nodiscard]] uint32_t next_rng(uint32_t& state) noexcept {
    state ^= state << 13U;
    state ^= state >> 17U;
    state ^= state << 5U;
    return state;
}

[[nodiscard]] float rand_signed(uint32_t& state, float scale) noexcept {
    return ((static_cast<float>(next_rng(state) & 0xFFFFU) / 32768.0F) - 1.0F) * scale;
}

[[nodiscard]] std::vector<__nv_bfloat16> make_rand_bf16(size_t count, float scale, uint32_t& rng) {
    std::vector<__nv_bfloat16> out(count);
    for (size_t i = 0U; i < count; ++i) {
        out[i] = __float2bfloat16_rn(rand_signed(rng, scale));
    }
    return out;
}

[[nodiscard]] std::vector<float> make_rand_f32(size_t count, float scale, uint32_t& rng) {
    std::vector<float> out(count);
    for (size_t i = 0U; i < count; ++i) {
        out[i] = rand_signed(rng, scale);
    }
    return out;
}

[[nodiscard]] std::vector<double> bf16_vec_to_f64(std::span<const __nv_bfloat16> src) {
    std::vector<double> out(src.size());
    for (size_t i = 0U; i < src.size(); ++i) {
        out[i] = static_cast<double>(__bfloat162float(src[i]));
    }
    return out;
}

[[nodiscard]] std::vector<double> f32_vec_to_f64(std::span<const float> src) {
    std::vector<double> out(src.size());
    for (size_t i = 0U; i < src.size(); ++i) {
        out[i] = static_cast<double>(src[i]);
    }
    return out;
}

void assert_no_bf16_sentinel(std::span<const __nv_bfloat16> data, std::string_view label) {
    for (size_t i = 0U; i < data.size(); ++i) {
        ASSERT_NE(bf16_bits(data[i]), kSentinelBf16Bits) << label << " sentinel at " << i;
        ASSERT_TRUE(std::isfinite(__bfloat162float(data[i]))) << label << " non-finite at " << i;
    }
}

void assert_no_f32_sentinel(std::span<const float> data, std::string_view label) {
    for (size_t i = 0U; i < data.size(); ++i) {
        ASSERT_NE(std::bit_cast<uint32_t>(data[i]), kSentinelF32Bits)
            << label << " sentinel at " << i;
        ASSERT_TRUE(std::isfinite(data[i])) << label << " non-finite at " << i;
    }
}

void assert_no_i32_sentinel(std::span<const int32_t> data, std::string_view label) {
    for (size_t i = 0U; i < data.size(); ++i) {
        ASSERT_NE(data[i], kSentinelI32) << label << " sentinel at " << i;
    }
}

void check_f64_parity(std::span<const double> ref, std::span<const double> got, double min_cosine,
                      double max_rel_l2, double max_abs, std::string_view label) {
    const std::array<uint64_t, 1> shape{static_cast<uint64_t>(ref.size())};
    const Tolerances tol{
        .max_abs_err = max_abs,
        .max_rel_l2_err = max_rel_l2,
        .min_cosine_similarity = min_cosine,
    };
    const CompareReport rep = compare_tensors(ref, got, shape, tol);
    EXPECT_TRUE(rep.passed) << label << ": " << rep.error << " (cos="
                            << rep.metrics.cosine_similarity
                            << ", max_abs=" << rep.metrics.max_abs_err
                            << ", rel_l2=" << rep.metrics.rel_l2_err << ")";
}

// ---- Clean-room CPU FP64 oracles ----------------------------------------------------------------

[[nodiscard]] float philox_uniform_cpu_ref(uint64_t seed, uint64_t step_idx) noexcept {
    constexpr uint32_t kM0 = 0xD2511F53U;
    constexpr uint32_t kM1 = 0xCD9E8D57U;
    constexpr uint32_t kW0 = 0x9E3779B9U;
    constexpr uint32_t kW1 = 0xBB67AE85U;

    auto k0 = static_cast<uint32_t>(seed);
    auto k1 = static_cast<uint32_t>(seed >> 32U);
    auto c0 = static_cast<uint32_t>(step_idx);
    auto c1 = static_cast<uint32_t>(step_idx >> 32U);
    uint32_t c2 = 0U;
    uint32_t c3 = 0U;

    for (int round = 0; round < 10; ++round) {
        const uint64_t p0 = static_cast<uint64_t>(kM0) * static_cast<uint64_t>(c0);
        const uint64_t p1 = static_cast<uint64_t>(kM1) * static_cast<uint64_t>(c2);
        const auto hi0 = static_cast<uint32_t>(p0 >> 32U);
        const auto lo0 = static_cast<uint32_t>(p0);
        const auto hi1 = static_cast<uint32_t>(p1 >> 32U);
        const auto lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += kW0;
        k1 += kW1;
    }
    return static_cast<float>(c0 >> 8U) * (1.0F / 16777216.0F);
}

[[nodiscard]] std::vector<double> rmsnorm_direct_f64(std::span<const double> x,
                                                     std::span<const double> w, size_t rows,
                                                     size_t dim, double eps) {
    std::vector<double> out(rows * dim, 0.0);
    for (size_t r = 0U; r < rows; ++r) {
        double ss = 0.0;
        for (size_t c = 0U; c < dim; ++c) {
            const double v = x[(r * dim) + c];
            ss += v * v;
        }
        const double inv = 1.0 / std::sqrt((ss / static_cast<double>(dim)) + eps);
        for (size_t c = 0U; c < dim; ++c) {
            out[(r * dim) + c] = (x[(r * dim) + c] * inv) * w[c];
        }
    }
    return out;
}

void rope_neox_1d_head_f64(std::span<double> head, int32_t pos, double theta) {
    const size_t hd = head.size();
    const size_t half = hd / 2U;
    for (size_t p = 0U; p < half; ++p) {
        const double inv_freq =
            std::pow(theta, (-2.0 * static_cast<double>(p)) / static_cast<double>(hd));
        const double ang = static_cast<double>(pos) * inv_freq;
        const double c = std::cos(ang);
        const double s = std::sin(ang);
        const double x0 = head[p];
        const double x1 = head[p + half];
        head[p] = (x0 * c) - (x1 * s);
        head[p + half] = (x0 * s) + (x1 * c);
    }
}

[[nodiscard]] std::vector<double>
ring_window_attn_f64(std::span<const double> q, std::span<const double> ring_k,
                     std::span<const double> ring_v, std::span<const Dflash2GpuSlotMeta> metas,
                     uint32_t block_size, uint32_t num_heads, uint32_t num_kv_heads,
                     uint32_t head_dim, uint32_t window, uint32_t ring_cap, bool is_causal,
                     double attn_scale) {
    const size_t num_slots = metas.size();
    const size_t group_size = num_heads / num_kv_heads;
    const size_t ring_slot_stride =
        static_cast<size_t>(ring_cap) * static_cast<size_t>(num_kv_heads) * head_dim;
    std::vector<double> out(num_slots * block_size * num_heads * head_dim, 0.0);

    for (size_t s = 0U; s < num_slots; ++s) {
        const int64_t pos0 = metas[s].pos0;
        const int64_t min_pos = metas[s].min_pos;
        const size_t ring_base = s * ring_slot_stride;

        for (uint32_t t = 0U; t < block_size; ++t) {
            const int64_t row_hi = is_causal ? (pos0 + t + 1LL) : (pos0 + block_size);
            const int64_t row_lo =
                std::max<int64_t>(min_pos, pos0 + (is_causal ? t : 0LL) - window + 1LL);
            if (row_lo >= row_hi) {
                continue;
            }
            const auto span = static_cast<size_t>(row_hi - row_lo);

            for (uint32_t h = 0U; h < num_heads; ++h) {
                const uint32_t kvh = h / static_cast<uint32_t>(group_size);
                const size_t q_off = ((((s * block_size) + t) * num_heads) + h) * head_dim;

                std::vector<double> scores(span, 0.0);
                double max_s = -std::numeric_limits<double>::infinity();
                for (size_t idx = 0U; idx < span; ++idx) {
                    const int64_t k_pos = row_lo + static_cast<int64_t>(idx);
                    const auto ce = static_cast<size_t>(k_pos % static_cast<int64_t>(ring_cap));
                    const size_t k_off = ring_base + (((ce * num_kv_heads) + kvh) * head_dim);
                    double dot = 0.0;
                    for (uint32_t d = 0U; d < head_dim; ++d) {
                        dot += q[q_off + d] * ring_k[k_off + d];
                    }
                    scores[idx] = dot * attn_scale;
                    max_s = std::max(max_s, scores[idx]);
                }

                double sum_p = 0.0;
                for (double& sc : scores) {
                    sc = std::exp(sc - max_s);
                    sum_p += sc;
                }

                for (uint32_t d = 0U; d < head_dim; ++d) {
                    double acc = 0.0;
                    for (size_t idx = 0U; idx < span; ++idx) {
                        const int64_t k_pos = row_lo + static_cast<int64_t>(idx);
                        const auto ce = static_cast<size_t>(k_pos % static_cast<int64_t>(ring_cap));
                        const size_t v_off = ring_base + (((ce * num_kv_heads) + kvh) * head_dim);
                        acc += (scores[idx] / sum_p) * ring_v[v_off + d];
                    }
                    out[q_off + d] = acc;
                }
            }
        }
    }
    return out;
}

struct CpuSelectorOut {
    std::vector<int32_t> tokens;
    std::vector<int32_t> q_ids;
    std::vector<double> q_probs;
    std::vector<double> conf;
};

[[nodiscard]] CpuSelectorOut candidate_path_cpu_f64(
    std::span<const int32_t> topk_ids, std::span<const float> topk_logits,
    std::span<const float> h_proj, std::span<const __nv_bfloat16> pred_full,
    std::span<const __nv_bfloat16> succ_full, std::span<const Dflash2GpuSlotMeta> metas,
    uint32_t num_drafts, uint32_t top_k, uint32_t rank, float temperature, uint64_t seed) {
    const size_t num_slots = metas.size();
    CpuSelectorOut out{};
    out.tokens.resize(num_slots * num_drafts, 0);
    out.q_ids.assign(topk_ids.begin(), topk_ids.end());
    out.q_probs.assign(num_slots * num_drafts * top_k, 0.0);
    out.conf.assign(num_slots * num_drafts, 0.0);

    for (size_t s = 0U; s < num_slots; ++s) {
        int32_t prev = metas[s].anchor_token_id;
        for (uint32_t p = 0U; p < num_drafts; ++p) {
            const size_t step_flat = (s * num_drafts) + p;
            const size_t row_off = step_flat * top_k;
            const size_t h_off = step_flat * rank;

            std::vector<double> scores(top_k, -std::numeric_limits<double>::infinity());
            int best_k = -1;
            int32_t best_id = std::numeric_limits<int32_t>::max();
            double best_s = -std::numeric_limits<double>::infinity();
            for (uint32_t k = 0U; k < top_k; ++k) {
                const int32_t cid = topk_ids[row_off + k];
                if (cid < 0) {
                    continue;
                }
                double dot = 0.0;
                if (prev >= 0) {
                    for (uint32_t i = 0U; i < rank; ++i) {
                        const double pr =
                            static_cast<double>(__bfloat162float(pred_full[(prev * rank) + i]));
                        const double sr =
                            static_cast<double>(__bfloat162float(succ_full[(cid * rank) + i]));
                        dot += (pr * static_cast<double>(h_proj[h_off + i])) * sr;
                    }
                }
                scores[k] = static_cast<double>(topk_logits[row_off + k]) + dot;
                if (best_k < 0 || scores[k] > best_s || (scores[k] == best_s && cid < best_id)) {
                    best_k = static_cast<int>(k);
                    best_id = cid;
                    best_s = scores[k];
                }
            }

            double z1 = 0.0;
            for (uint32_t k = 0U; k < top_k; ++k) {
                if (topk_ids[row_off + k] >= 0) {
                    z1 += std::exp(scores[k] - best_s);
                }
            }
            out.conf[step_flat] = (z1 > 0.0) ? (1.0 / z1) : 0.0;

            int pick = best_k;
            if (temperature == 0.0F) {
                out.q_probs[row_off + static_cast<size_t>(best_k)] = 1.0;
            } else {
                const double inv_t = 1.0 / static_cast<double>(temperature);
                double zt = 0.0;
                std::vector<double> exps(top_k, 0.0);
                for (uint32_t k = 0U; k < top_k; ++k) {
                    if (topk_ids[row_off + k] >= 0) {
                        exps[k] = std::exp((scores[k] - best_s) * inv_t);
                        zt += exps[k];
                    }
                }
                for (uint32_t k = 0U; k < top_k; ++k) {
                    out.q_probs[row_off + k] = exps[k] / zt;
                }
                const double u = static_cast<double>(
                    philox_uniform_cpu_ref(seed, static_cast<uint64_t>(metas[s].pos0) + p));
                double cdf = 0.0;
                int last_valid = best_k;
                bool found = false;
                for (uint32_t k = 0U; k < top_k; ++k) {
                    if (topk_ids[row_off + k] < 0) {
                        continue;
                    }
                    last_valid = static_cast<int>(k);
                    const double pr = out.q_probs[row_off + k];
                    if (pr <= 0.0) {
                        continue;
                    }
                    cdf += pr;
                    if (!found && u < cdf) {
                        pick = static_cast<int>(k);
                        found = true;
                    }
                }
                if (!found) {
                    pick = last_valid;
                }
            }
            out.tokens[step_flat] = topk_ids[row_off + static_cast<size_t>(pick)];
            prev = out.tokens[step_flat];
        }
    }
    return out;
}

[[nodiscard]] std::filesystem::path resolve_hf_snapshot(std::string_view model_dir_name) {
    const char* home = std::getenv("HOME");
    if (home == nullptr) {
        return {};
    }
    const std::filesystem::path snapshots =
        std::filesystem::path(home) / ".cache" / "huggingface" / "hub" / model_dir_name /
        "snapshots";
    if (!std::filesystem::is_directory(snapshots)) {
        return {};
    }
    std::vector<std::filesystem::path> dirs;
    for (const auto& entry : std::filesystem::directory_iterator(snapshots)) {
        if (entry.is_directory()) {
            dirs.push_back(entry.path());
        }
    }
    std::sort(dirs.begin(), dirs.end());
    return dirs.empty() ? std::filesystem::path{} : dirs.back();
}

[[nodiscard]] std::filesystem::path dflash2_real_golden_dir() {
#ifdef WARP_SOURCE_DIR
    return std::filesystem::path(WARP_SOURCE_DIR) / ".warp_golden" / "phase23" /
           "dflash2_trace_real";
#else
    return std::filesystem::path(".warp_golden") / "phase23" / "dflash2_trace_real";
#endif
}

// ---- Test 1: pack_tap (fixed prefill wrap + GPU-resident multi-slot decode) ---------------------

TEST(Dflash2KernelsGpuTest, PackTapPrefillAndSlotDecode) {
    GpuStream stream;
    uint32_t rng = 0x12345678U;
    constexpr uint32_t kNumTaps = 5U;
    constexpr uint32_t kLaneCap = 16U;
    constexpr uint32_t kH = kProdHidden;

    const auto h_tap = make_rand_bf16(static_cast<size_t>(kNumTaps) * kLaneCap * kH, 1.5F, rng);
    GpuBuf d_tap(h_tap.size() * sizeof(__nv_bfloat16));
    d_tap.upload(h_tap.data(), d_tap.bytes, stream.handle);

    // 1A. Fixed prefill mode wrapping across lane_cap (row_offset = 12, rows = 8 -> rows 12..15, 0..3).
    constexpr uint32_t kRowOffset = 12U;
    constexpr uint32_t kRows = 8U;
    GpuBuf d_packed(static_cast<size_t>(kRows) * kNumTaps * kH * sizeof(__nv_bfloat16));
    fill_bf16_bits(d_packed.as<__nv_bfloat16>(), static_cast<size_t>(kRows) * kNumTaps * kH,
                   kSentinelBf16Bits, stream.handle);

    {
        const warp::PdlScope pdl;
        ASSERT_EQ(dflash2_pack_tap_bf16(d_tap.as<const __nv_bfloat16>(),
                                        d_packed.as<__nv_bfloat16>(), kNumTaps, kLaneCap, kH,
                                        kRowOffset, kRows, stream.handle),
                  WARP_OK);
    }

    std::vector<__nv_bfloat16> got(static_cast<size_t>(kRows) * kNumTaps * kH);
    d_packed.download(got.data(), d_packed.bytes, stream.handle);
    assert_no_bf16_sentinel(got, "pack_tap_prefill");

    for (uint32_t r = 0U; r < kRows; ++r) {
        const uint32_t src_row = (kRowOffset + r) % kLaneCap;
        for (uint32_t l = 0U; l < kNumTaps; ++l) {
            for (uint32_t c = 0U; c < kH; ++c) {
                const size_t src_idx = (((l * kLaneCap) + src_row) * kH) + c;
                const size_t dst_idx = (((r * kNumTaps) + l) * kH) + c;
                ASSERT_EQ(bf16_bits(got[dst_idx]), bf16_bits(h_tap[src_idx]));
            }
        }
    }

    // 1B. Multi-slot GPU-resident d_meta decode mode (B = 2, keep = {3, 8}).
    constexpr uint32_t kSlots = 2U;
    constexpr uint32_t kRowsPerSlot = kDflash2BlockSize;
    std::array<Dflash2GpuSlotMeta, kSlots> h_meta{};
    h_meta[0].commit_src_row = 2;
    h_meta[0].keep = 3;
    h_meta[1].commit_src_row = 10;
    h_meta[1].keep = 8;

    GpuBuf d_meta(sizeof(h_meta));
    d_meta.upload(h_meta.data(), sizeof(h_meta), stream.handle);

    const size_t total_out = static_cast<size_t>(kSlots) * kRowsPerSlot * kNumTaps * kH;
    GpuBuf d_packed_slots(total_out * sizeof(__nv_bfloat16));
    fill_bf16_bits(d_packed_slots.as<__nv_bfloat16>(), total_out, kSentinelBf16Bits, stream.handle);

    {
        const warp::PdlScope pdl;
        ASSERT_EQ(dflash2_pack_tap_slots_bf16(
                      d_tap.as<const __nv_bfloat16>(), d_meta.as<const Dflash2GpuSlotMeta>(),
                      d_packed_slots.as<__nv_bfloat16>(), kNumTaps, kLaneCap, kH, kSlots,
                      kRowsPerSlot, stream.handle),
                  WARP_OK);
    }

    std::vector<__nv_bfloat16> got_slots(total_out);
    d_packed_slots.download(got_slots.data(), d_packed_slots.bytes, stream.handle);
    assert_no_bf16_sentinel(got_slots, "pack_tap_slots");

    for (uint32_t s = 0U; s < kSlots; ++s) {
        for (uint32_t r = 0U; r < kRowsPerSlot; ++r) {
            const uint32_t out_r = (s * kRowsPerSlot) + r;
            const bool valid = static_cast<int32_t>(r) < h_meta[s].keep;
            const uint32_t src_row = (static_cast<uint32_t>(h_meta[s].commit_src_row) + r) % kLaneCap;
            for (uint32_t l = 0U; l < kNumTaps; ++l) {
                for (uint32_t c = 0U; c < kH; ++c) {
                    const size_t dst_idx = (((out_r * kNumTaps) + l) * kH) + c;
                    if (valid) {
                        const size_t src_idx = (((l * kLaneCap) + src_row) * kH) + c;
                        ASSERT_EQ(bf16_bits(got_slots[dst_idx]), bf16_bits(h_tap[src_idx]));
                    } else {
                        ASSERT_EQ(bf16_bits(got_slots[dst_idx]), 0U);
                    }
                }
            }
        }
    }
}

// ---- Test 2: build_draft_inputs FP32 (+ fused Layer 0 norm, VRAM & UVA mapped pinned) -----------

TEST(Dflash2KernelsGpuTest, BuildDraftInputsVramAndMappedPinned) {
    GpuStream stream;
    uint32_t rng = 0x2468ACE0U;
    constexpr uint32_t kVocab = 128U;
    constexpr uint32_t kSlots = 2U;
    constexpr uint32_t kBlock = kDflash2BlockSize;
    constexpr uint32_t kH = kProdHidden;

    const auto h_embed = make_rand_bf16(static_cast<size_t>(kVocab) * kH, 1.0F, rng);
    const auto h_mask = make_rand_bf16(kH, 1.0F, rng);
    const auto h_nw = make_rand_bf16(kH, 1.2F, rng);

    std::array<Dflash2GpuSlotMeta, kSlots> h_meta{};
    h_meta[0].anchor_token_id = 17;
    h_meta[1].anchor_token_id = 119;

    GpuBuf d_embed_vram(h_embed.size() * sizeof(__nv_bfloat16));
    d_embed_vram.upload(h_embed.data(), d_embed_vram.bytes, stream.handle);

    MappedPinnedBuf pinned_embed(h_embed.size() * sizeof(__nv_bfloat16));
    std::copy_n(h_embed.data(), h_embed.size(), pinned_embed.host<__nv_bfloat16>());

    GpuBuf d_mask(h_mask.size() * sizeof(__nv_bfloat16));
    GpuBuf d_nw(h_nw.size() * sizeof(__nv_bfloat16));
    d_mask.upload(h_mask.data(), d_mask.bytes, stream.handle);
    d_nw.upload(h_nw.data(), d_nw.bytes, stream.handle);

    GpuBuf d_meta(sizeof(h_meta));
    d_meta.upload(h_meta.data(), sizeof(h_meta), stream.handle);

    const size_t out_elems = static_cast<size_t>(kSlots) * kBlock * kH;
    GpuBuf d_res_standalone(out_elems * sizeof(float));
    GpuBuf d_res_fused(out_elems * sizeof(float));
    GpuBuf d_xn_split(out_elems * sizeof(__nv_bfloat16));
    GpuBuf d_xn_fused(out_elems * sizeof(__nv_bfloat16));

    for (const bool use_pinned : {false, true}) {
        fill_f32_sentinel(d_res_standalone.as<float>(), out_elems, stream.handle);
        fill_f32_sentinel(d_res_fused.as<float>(), out_elems, stream.handle);
        fill_bf16_bits(d_xn_split.as<__nv_bfloat16>(), out_elems, kSentinelBf16Bits, stream.handle);
        fill_bf16_bits(d_xn_fused.as<__nv_bfloat16>(), out_elems, kSentinelBf16Bits, stream.handle);

        const __nv_bfloat16* embed_ptr =
            use_pinned ? pinned_embed.dev<const __nv_bfloat16>()
                       : d_embed_vram.as<const __nv_bfloat16>();
        {
            const warp::PdlScope pdl;
            ASSERT_EQ(dflash2_build_draft_inputs_f32(embed_ptr, d_mask.as<const __nv_bfloat16>(),
                                                     d_meta.as<const Dflash2GpuSlotMeta>(),
                                                     d_res_standalone.as<float>(), nullptr, nullptr,
                                                     kSlots, kBlock, kH, kVocab, kProdEps,
                                                     stream.handle),
                      WARP_OK);
            ASSERT_EQ(warp::kernels::rmsnorm_f32_to_bf16(
                          d_res_standalone.as<const float>(), d_nw.as<const void>(),
                          warp::kernels::WarpElemDType::BF16, d_xn_split.as<__nv_bfloat16>(),
                          static_cast<int64_t>(kSlots * kBlock), static_cast<int>(kH), kProdEps,
                          stream.handle, 0.0F),
                      WARP_OK);
            ASSERT_EQ(dflash2_build_draft_inputs_f32(
                          embed_ptr, d_mask.as<const __nv_bfloat16>(),
                          d_meta.as<const Dflash2GpuSlotMeta>(), d_res_fused.as<float>(),
                          d_nw.as<const __nv_bfloat16>(), d_xn_fused.as<__nv_bfloat16>(), kSlots,
                          kBlock, kH, kVocab, kProdEps, stream.handle),
                      WARP_OK);
        }
        std::vector<float> got_res(out_elems);
        std::vector<float> got_res_fused(out_elems);
        std::vector<__nv_bfloat16> got_xn_split(out_elems);
        std::vector<__nv_bfloat16> got_xn_fused(out_elems);
        d_res_standalone.download(got_res.data(), d_res_standalone.bytes, stream.handle);
        d_res_fused.download(got_res_fused.data(), d_res_fused.bytes, stream.handle);
        d_xn_split.download(got_xn_split.data(), d_xn_split.bytes, stream.handle);
        d_xn_fused.download(got_xn_fused.data(), d_xn_fused.bytes, stream.handle);

        const char* tag = use_pinned ? "build_draft_pinned" : "build_draft_vram";
        assert_no_f32_sentinel(got_res, tag);
        assert_no_f32_sentinel(got_res_fused, tag);
        assert_no_bf16_sentinel(got_xn_fused, tag);

        for (uint32_t s = 0U; s < kSlots; ++s) {
            for (uint32_t t = 0U; t < kBlock; ++t) {
                for (uint32_t c = 0U; c < kH; ++c) {
                    const size_t dst_idx = (((s * kBlock) + t) * kH) + c;
                    const __nv_bfloat16 exp =
                        (t == 0U) ? h_embed[(static_cast<size_t>(h_meta[s].anchor_token_id) * kH) +
                                            c]
                                  : h_mask[c];
                    const uint32_t exp_f32_bits = std::bit_cast<uint32_t>(__bfloat162float(exp));
                    ASSERT_EQ(std::bit_cast<uint32_t>(got_res[dst_idx]), exp_f32_bits);
                    ASSERT_EQ(std::bit_cast<uint32_t>(got_res_fused[dst_idx]), exp_f32_bits);
                    ASSERT_EQ(bf16_bits(got_xn_fused[dst_idx]), bf16_bits(got_xn_split[dst_idx]));
                }
            }
        }
    }
}

// ---- Test 3: dyn_conv2 pre, post_add (FP32 res), and Gate B1 fused post_add_rmsnorm -------------

TEST(Dflash2KernelsGpuTest, DynConv2PrePostAndFusedNormBitExactParity) {
    GpuStream stream;
    uint32_t rng = 0x55AA33CCU;
    constexpr uint32_t kSlots = 2U;
    constexpr uint32_t kBlock = kDflash2BlockSize;
    constexpr uint32_t kRows = kSlots * kBlock;
    constexpr uint32_t kH = kProdHidden;
    constexpr uint32_t kGroupSize = kProdConvGroup;
    constexpr uint32_t kGroups = kH / kGroupSize;

    const auto h_xn = make_rand_bf16(static_cast<size_t>(kRows) * kH, 1.2F, rng);
    const auto h_sub_f32 = make_rand_f32(static_cast<size_t>(kRows) * kH, 1.1F, rng);
    const auto h_sub_bf16 = make_rand_bf16(static_cast<size_t>(kRows) * kH, 1.1F, rng);
    const auto h_res0 = make_rand_f32(static_cast<size_t>(kRows) * kH, 1.0F, rng);
    const auto h_base = make_rand_bf16(4ULL * kH, 0.4F, rng);
    const auto h_dyn = make_rand_f32(static_cast<size_t>(kRows) * 4U * kGroups, 0.4F, rng);
    const auto h_nw = make_rand_bf16(kH, 1.2F, rng);

    GpuBuf d_xn(h_xn.size() * sizeof(__nv_bfloat16));
    GpuBuf d_sub_f32(h_sub_f32.size() * sizeof(float));
    GpuBuf d_sub_bf16(h_sub_bf16.size() * sizeof(__nv_bfloat16));
    GpuBuf d_base(h_base.size() * sizeof(__nv_bfloat16));
    GpuBuf d_dyn(h_dyn.size() * sizeof(float));
    GpuBuf d_nw(h_nw.size() * sizeof(__nv_bfloat16));
    d_xn.upload(h_xn.data(), d_xn.bytes, stream.handle);
    d_sub_f32.upload(h_sub_f32.data(), d_sub_f32.bytes, stream.handle);
    d_sub_bf16.upload(h_sub_bf16.data(), d_sub_bf16.bytes, stream.handle);
    d_base.upload(h_base.data(), d_base.bytes, stream.handle);
    d_dyn.upload(h_dyn.data(), d_dyn.bytes, stream.handle);
    d_nw.upload(h_nw.data(), d_nw.bytes, stream.handle);

    // 3A. dyn_conv2_pre vs FP64 oracle (verifying strict t == 0 zero-padding at EACH slot!).
    GpuBuf d_pre_out(h_xn.size() * sizeof(__nv_bfloat16));
    fill_bf16_bits(d_pre_out.as<__nv_bfloat16>(), h_xn.size(), kSentinelBf16Bits, stream.handle);
    {
        const warp::PdlScope pdl;
        ASSERT_EQ(dflash2_dyn_conv2_pre_bf16(d_xn.as<const __nv_bfloat16>(),
                                             d_base.as<const __nv_bfloat16>(),
                                             d_dyn.as<const float>(), d_pre_out.as<__nv_bfloat16>(),
                                             kSlots, kBlock, kH, kGroupSize, stream.handle),
                  WARP_OK);
    }
    std::vector<__nv_bfloat16> got_pre(h_xn.size());
    d_pre_out.download(got_pre.data(), d_pre_out.bytes, stream.handle);
    assert_no_bf16_sentinel(got_pre, "dyn_conv2_pre");

    std::vector<double> ref_pre(h_xn.size(), 0.0);
    for (uint32_t s = 0U; s < kSlots; ++s) {
        for (uint32_t t = 0U; t < kBlock; ++t) {
            const uint32_t r = (s * kBlock) + t;
            for (uint32_t c = 0U; c < kH; ++c) {
                const uint32_t g = c / kGroupSize;
                const double b0 = static_cast<double>(__bfloat162float(h_base[c]));
                const double d0 = static_cast<double>(h_dyn[(r * 4U * kGroups) + g]);
                double v = (b0 + d0) * static_cast<double>(__bfloat162float(h_xn[(r * kH) + c]));
                if (t > 0U) {
                    const double b1 = static_cast<double>(__bfloat162float(h_base[kH + c]));
                    const double d1 = static_cast<double>(h_dyn[(r * 4U * kGroups) + kGroups + g]);
                    v += (b1 + d1) *
                         static_cast<double>(__bfloat162float(h_xn[((r - 1U) * kH) + c]));
                }
                ref_pre[(r * kH) + c] = v;
            }
        }
    }
    check_f64_parity(ref_pre, bf16_vec_to_f64(got_pre), 0.99999, 0.005, 1.5e-2, "dyn_conv2_pre");

    // 3B. Split post_add_f32 + rmsnorm_f32_to_bf16 vs fused post_add_rmsnorm_f32 (bit-exact!).
    GpuBuf d_res_split(h_res0.size() * sizeof(float));
    GpuBuf d_res_fused(h_res0.size() * sizeof(float));
    GpuBuf d_xn_split(h_res0.size() * sizeof(__nv_bfloat16));
    GpuBuf d_xn_fused(h_res0.size() * sizeof(__nv_bfloat16));
    d_res_split.upload(h_res0.data(), d_res_split.bytes, stream.handle);
    d_res_fused.upload(h_res0.data(), d_res_fused.bytes, stream.handle);
    fill_bf16_bits(d_xn_split.as<__nv_bfloat16>(), h_res0.size(), kSentinelBf16Bits, stream.handle);
    fill_bf16_bits(d_xn_fused.as<__nv_bfloat16>(), h_res0.size(), kSentinelBf16Bits, stream.handle);

    {
        const warp::PdlScope pdl;
        ASSERT_EQ(dflash2_dyn_conv2_post_add_f32(
                      d_res_split.as<float>(), d_sub_f32.as<const float>(),
                      d_base.as<const __nv_bfloat16>(), d_dyn.as<const float>(), kSlots, kBlock, kH,
                      kGroupSize, stream.handle),
                  WARP_OK);
        ASSERT_EQ(warp::kernels::rmsnorm_f32_to_bf16(
                      d_res_split.as<const float>(), d_nw.as<const void>(),
                      warp::kernels::WarpElemDType::BF16, d_xn_split.as<__nv_bfloat16>(),
                      static_cast<int64_t>(kRows), static_cast<int>(kH), kProdEps, stream.handle,
                      0.0F),
                  WARP_OK);
        ASSERT_EQ(dflash2_dyn_conv2_post_add_rmsnorm_f32(
                      d_res_fused.as<float>(), d_sub_f32.as<const float>(),
                      d_base.as<const __nv_bfloat16>(), d_dyn.as<const float>(),
                      d_nw.as<const __nv_bfloat16>(), d_xn_fused.as<__nv_bfloat16>(), kSlots,
                      kBlock, kH, kGroupSize, kProdEps, false, stream.handle),
                  WARP_OK);
    }

    std::vector<float> res_split(h_res0.size());
    std::vector<float> res_fused(h_res0.size());
    std::vector<__nv_bfloat16> xn_split(h_res0.size());
    std::vector<__nv_bfloat16> xn_fused(h_res0.size());
    d_res_split.download(res_split.data(), d_res_split.bytes, stream.handle);
    d_res_fused.download(res_fused.data(), d_res_fused.bytes, stream.handle);
    d_xn_split.download(xn_split.data(), d_xn_split.bytes, stream.handle);
    d_xn_fused.download(xn_fused.data(), d_xn_fused.bytes, stream.handle);

    assert_no_f32_sentinel(res_fused, "post_add_fused_res_f32");
    assert_no_bf16_sentinel(xn_fused, "post_add_fused_norm_f32");
    for (size_t i = 0U; i < h_res0.size(); ++i) {
        ASSERT_EQ(std::bit_cast<uint32_t>(res_fused[i]), std::bit_cast<uint32_t>(res_split[i]))
            << "res_f32 mismatch at " << i;
        ASSERT_EQ(bf16_bits(xn_fused[i]), bf16_bits(xn_split[i])) << "norm mismatch at " << i;
    }

    std::vector<double> ref_post(h_res0.size(), 0.0);
    for (uint32_t s = 0U; s < kSlots; ++s) {
        for (uint32_t t = 0U; t < kBlock; ++t) {
            const uint32_t r = (s * kBlock) + t;
            for (uint32_t c = 0U; c < kH; ++c) {
                const uint32_t g = c / kGroupSize;
                const double b2 = static_cast<double>(__bfloat162float(h_base[(2U * kH) + c]));
                const double d2 = static_cast<double>(h_dyn[(r * 4U * kGroups) + (2U * kGroups) + g]);
                double acc = static_cast<double>(h_res0[(r * kH) + c]) +
                             ((b2 + d2) * static_cast<double>(h_sub_f32[(r * kH) + c]));
                if (t > 0U) {
                    const double b3 = static_cast<double>(__bfloat162float(h_base[(3U * kH) + c]));
                    const double d3 =
                        static_cast<double>(h_dyn[(r * 4U * kGroups) + (3U * kGroups) + g]);
                    acc += (b3 + d3) * static_cast<double>(h_sub_f32[((r - 1U) * kH) + c]);
                }
                ref_post[(r * kH) + c] = acc;
            }
        }
    }
    check_f64_parity(ref_post, f32_vec_to_f64(res_fused), 0.9999999, 1.0e-5, 1.0e-5,
                     "post_add_f32_oracle");

    // 3C. BF16-sublayer overload parity: split post_add_f32_bf16 + rmsnorm vs fused bit-exact.
    d_res_split.upload(h_res0.data(), d_res_split.bytes, stream.handle);
    d_res_fused.upload(h_res0.data(), d_res_fused.bytes, stream.handle);
    fill_bf16_bits(d_xn_split.as<__nv_bfloat16>(), h_res0.size(), kSentinelBf16Bits, stream.handle);
    fill_bf16_bits(d_xn_fused.as<__nv_bfloat16>(), h_res0.size(), kSentinelBf16Bits, stream.handle);
    {
        const warp::PdlScope pdl;
        ASSERT_EQ(dflash2_dyn_conv2_post_add_f32_bf16(
                      d_res_split.as<float>(), d_sub_bf16.as<const __nv_bfloat16>(),
                      d_base.as<const __nv_bfloat16>(), d_dyn.as<const float>(), kSlots, kBlock, kH,
                      kGroupSize, stream.handle),
                  WARP_OK);
        ASSERT_EQ(warp::kernels::rmsnorm_f32_to_bf16(
                      d_res_split.as<const float>(), d_nw.as<const void>(),
                      warp::kernels::WarpElemDType::BF16, d_xn_split.as<__nv_bfloat16>(),
                      static_cast<int64_t>(kRows), static_cast<int>(kH), kProdEps, stream.handle,
                      0.0F),
                  WARP_OK);
        ASSERT_EQ(dflash2_dyn_conv2_post_add_rmsnorm_f32_bf16(
                      d_res_fused.as<float>(), d_sub_bf16.as<const __nv_bfloat16>(),
                      d_base.as<const __nv_bfloat16>(), d_dyn.as<const float>(),
                      d_nw.as<const __nv_bfloat16>(), d_xn_fused.as<__nv_bfloat16>(), kSlots,
                      kBlock, kH, kGroupSize, kProdEps, false, stream.handle),
                  WARP_OK);
    }
    d_res_split.download(res_split.data(), d_res_split.bytes, stream.handle);
    d_res_fused.download(res_fused.data(), d_res_fused.bytes, stream.handle);
    d_xn_split.download(xn_split.data(), d_xn_split.bytes, stream.handle);
    d_xn_fused.download(xn_fused.data(), d_xn_fused.bytes, stream.handle);
    for (size_t i = 0U; i < h_res0.size(); ++i) {
        ASSERT_EQ(std::bit_cast<uint32_t>(res_fused[i]), std::bit_cast<uint32_t>(res_split[i]))
            << "res_f32_bf16 mismatch at " << i;
        ASSERT_EQ(bf16_bits(xn_fused[i]), bf16_bits(xn_split[i])) << "norm_bf16 mismatch at " << i;
    }

    // 3D. skip_anchor_row_for_norm = true writes packed [B * 7, H] matching rows 1..7 bit-exact.
    constexpr size_t kDraftNormElems = static_cast<size_t>(kSlots) * (kBlock - 1U) * kH;
    GpuBuf d_res_skip(h_res0.size() * sizeof(float));
    GpuBuf d_xn_skip(kDraftNormElems * sizeof(__nv_bfloat16));
    d_res_skip.upload(h_res0.data(), d_res_skip.bytes, stream.handle);
    fill_bf16_bits(d_xn_skip.as<__nv_bfloat16>(), kDraftNormElems, kSentinelBf16Bits,
                   stream.handle);

    ASSERT_EQ(dflash2_dyn_conv2_post_add_rmsnorm_f32_bf16(
                  d_res_skip.as<float>(), d_sub_bf16.as<const __nv_bfloat16>(),
                  d_base.as<const __nv_bfloat16>(), d_dyn.as<const float>(),
                  d_nw.as<const __nv_bfloat16>(), d_xn_skip.as<__nv_bfloat16>(), kSlots, kBlock, kH,
                  kGroupSize, kProdEps, true, stream.handle),
              WARP_OK);

    std::vector<__nv_bfloat16> xn_skip(kDraftNormElems);
    d_xn_skip.download(xn_skip.data(), d_xn_skip.bytes, stream.handle);
    assert_no_bf16_sentinel(xn_skip, "post_add_fused_skip_anchor");

    for (uint32_t s = 0U; s < kSlots; ++s) {
        for (uint32_t t = 1U; t < kBlock; ++t) {
            for (uint32_t c = 0U; c < kH; ++c) {
                const size_t full_idx = (((s * kBlock) + t) * kH) + c;
                const size_t skip_idx = (((s * (kBlock - 1U)) + (t - 1U)) * kH) + c;
                ASSERT_EQ(bf16_bits(xn_skip[skip_idx]), bf16_bits(xn_split[full_idx]));
            }
        }
    }

    // 3E. Outlier precision check: ~9.5e5 residual preserves small +0.5f updates (zero 4096-ULP BF16 loss).
    std::vector<float> h_outlier_res(static_cast<size_t>(kBlock) * kH, 950000.0F);
    std::vector<float> h_outlier_sub(static_cast<size_t>(kBlock) * kH, 0.5F);
    std::vector<__nv_bfloat16> h_unit_base(4ULL * kH, __float2bfloat16_rn(0.0F));
    std::fill_n(h_unit_base.data() + (2ULL * kH), kH, __float2bfloat16_rn(1.0F));
    std::vector<float> h_zero_dyn(static_cast<size_t>(kBlock) * 4U * kGroups, 0.0F);

    GpuBuf d_out_res(h_outlier_res.size() * sizeof(float));
    GpuBuf d_out_sub(h_outlier_sub.size() * sizeof(float));
    GpuBuf d_unit_base(h_unit_base.size() * sizeof(__nv_bfloat16));
    GpuBuf d_zero_dyn(h_zero_dyn.size() * sizeof(float));
    d_out_res.upload(h_outlier_res.data(), d_out_res.bytes, stream.handle);
    d_out_sub.upload(h_outlier_sub.data(), d_out_sub.bytes, stream.handle);
    d_unit_base.upload(h_unit_base.data(), d_unit_base.bytes, stream.handle);
    d_zero_dyn.upload(h_zero_dyn.data(), d_zero_dyn.bytes, stream.handle);

    ASSERT_EQ(dflash2_dyn_conv2_post_add_f32(
                  d_out_res.as<float>(), d_out_sub.as<const float>(),
                  d_unit_base.as<const __nv_bfloat16>(), d_zero_dyn.as<const float>(), 1U, kBlock,
                  kH, kGroupSize, stream.handle),
              WARP_OK);
    std::vector<float> got_outlier(h_outlier_res.size());
    d_out_res.download(got_outlier.data(), d_out_res.bytes, stream.handle);
    EXPECT_FLOAT_EQ(got_outlier[0], 950000.5F);
    EXPECT_FLOAT_EQ(got_outlier.back(), 950000.5F);
}

// ---- Test 4: qkv_norm_rope_ring_write + ctx_kv_norm_rope_ring_write across ring wrap ------------

TEST(Dflash2KernelsGpuTest, QkvAndCtxKvNormRopeRingWrite) {
    GpuStream stream;
    uint32_t rng = 0x99887766U;
    constexpr uint32_t kSlots = 2U;
    constexpr uint32_t kBlock = kDflash2BlockSize;
    constexpr uint32_t kRows = kSlots * kBlock;
    constexpr uint32_t kRingCap = kProdRingCap;
    constexpr size_t kKvDim = static_cast<size_t>(kProdKvHeads) * kProdHeadDim;
    constexpr size_t kQDim = static_cast<size_t>(kProdHeads) * kProdHeadDim;
    constexpr size_t kRingSlotElems = static_cast<size_t>(kRingCap) * kKvDim;

    const auto h_q = make_rand_bf16(kRows * kQDim, 1.0F, rng);
    const auto h_k = make_rand_bf16(kRows * kKvDim, 1.0F, rng);
    const auto h_v = make_rand_bf16(kRows * kKvDim, 1.0F, rng);
    const auto h_qn = make_rand_bf16(kProdHeadDim, 1.2F, rng);
    const auto h_kn = make_rand_bf16(kProdHeadDim, 1.2F, rng);

    // Slot 0 wraps 2108..2115 across 2112 -> cells 2108..2111, 0..3; Slot 1 starts at 4220 -> 2108..
    std::array<Dflash2GpuSlotMeta, kSlots> h_meta{};
    h_meta[0].pos0 = 2108;
    h_meta[0].commit_pos0 = 2100;
    h_meta[0].keep = 5;
    h_meta[1].pos0 = 4222;
    h_meta[1].commit_pos0 = 4214;
    h_meta[1].keep = 8;

    GpuBuf d_q(h_q.size() * sizeof(__nv_bfloat16));
    GpuBuf d_k(h_k.size() * sizeof(__nv_bfloat16));
    GpuBuf d_v(h_v.size() * sizeof(__nv_bfloat16));
    GpuBuf d_qn(h_qn.size() * sizeof(__nv_bfloat16));
    GpuBuf d_kn(h_kn.size() * sizeof(__nv_bfloat16));
    GpuBuf d_meta(sizeof(h_meta));
    d_q.upload(h_q.data(), d_q.bytes, stream.handle);
    d_k.upload(h_k.data(), d_k.bytes, stream.handle);
    d_v.upload(h_v.data(), d_v.bytes, stream.handle);
    d_qn.upload(h_qn.data(), d_qn.bytes, stream.handle);
    d_kn.upload(h_kn.data(), d_kn.bytes, stream.handle);
    d_meta.upload(h_meta.data(), sizeof(h_meta), stream.handle);

    GpuBuf d_q_out(h_q.size() * sizeof(__nv_bfloat16));
    GpuBuf d_ring_k(kSlots * kRingSlotElems * sizeof(__nv_bfloat16));
    GpuBuf d_ring_v(kSlots * kRingSlotElems * sizeof(__nv_bfloat16));
    fill_bf16_bits(d_q_out.as<__nv_bfloat16>(), h_q.size(), kSentinelBf16Bits, stream.handle);
    fill_bf16_bits(d_ring_k.as<__nv_bfloat16>(), kSlots * kRingSlotElems, kSentinelBf16Bits,
                   stream.handle);
    fill_bf16_bits(d_ring_v.as<__nv_bfloat16>(), kSlots * kRingSlotElems, kSentinelBf16Bits,
                   stream.handle);

    const Dflash2QkvPrepParams qkv_p{
        .q_in = d_q.as<const __nv_bfloat16>(),
        .k_in = d_k.as<const __nv_bfloat16>(),
        .v_in = d_v.as<const __nv_bfloat16>(),
        .q_norm_w = d_qn.as<const __nv_bfloat16>(),
        .k_norm_w = d_kn.as<const __nv_bfloat16>(),
        .d_meta = d_meta.as<const Dflash2GpuSlotMeta>(),
        .q_out = d_q_out.as<__nv_bfloat16>(),
        .ring_k = d_ring_k.as<__nv_bfloat16>(),
        .ring_v = d_ring_v.as<__nv_bfloat16>(),
        .q_row_stride = static_cast<int64_t>(kQDim),
        .kv_row_stride = static_cast<int64_t>(kKvDim),
        .ring_slot_stride_elems = static_cast<int64_t>(kRingSlotElems),
        .num_slots = kSlots,
        .block_size = kBlock,
        .num_heads = kProdHeads,
        .num_kv_heads = kProdKvHeads,
        .head_dim = kProdHeadDim,
        .ring_cap = kRingCap,
        .rms_norm_eps = kProdEps,
        .rope_theta = kProdRopeTheta,
    };

    const Dflash2CtxKvWriteParams ctx_p{
        .k_in = d_k.as<const __nv_bfloat16>(),
        .v_in = d_v.as<const __nv_bfloat16>(),
        .k_norm_w = d_kn.as<const __nv_bfloat16>(),
        .d_meta = d_meta.as<const Dflash2GpuSlotMeta>(),
        .ring_k = d_ring_k.as<__nv_bfloat16>(),
        .ring_v = d_ring_v.as<__nv_bfloat16>(),
        .kv_row_stride = static_cast<int64_t>(kKvDim),
        .ring_slot_stride_elems = static_cast<int64_t>(kRingSlotElems),
        .num_slots = kSlots,
        .rows_per_slot = kBlock,
        .guard_by_keep = true,
        .num_kv_heads = kProdKvHeads,
        .head_dim = kProdHeadDim,
        .ring_cap = kRingCap,
        .rms_norm_eps = kProdEps,
        .rope_theta = kProdRopeTheta,
    };

    {
        const warp::PdlScope pdl;
        ASSERT_EQ(dflash2_ctx_kv_norm_rope_ring_write_bf16(ctx_p, stream.handle), WARP_OK);
        ASSERT_EQ(dflash2_qkv_norm_rope_ring_write_bf16(qkv_p, stream.handle), WARP_OK);
    }

    std::vector<__nv_bfloat16> got_q(h_q.size());
    std::vector<__nv_bfloat16> got_rk(kSlots * kRingSlotElems);
    std::vector<__nv_bfloat16> got_rv(kSlots * kRingSlotElems);
    d_q_out.download(got_q.data(), d_q_out.bytes, stream.handle);
    d_ring_k.download(got_rk.data(), d_ring_k.bytes, stream.handle);
    d_ring_v.download(got_rv.data(), d_ring_v.bytes, stream.handle);
    assert_no_bf16_sentinel(got_q, "qkv_prep_q");

    const auto q_f64 = bf16_vec_to_f64(h_q);
    const auto k_f64 = bf16_vec_to_f64(h_k);
    const auto qn_f64 = bf16_vec_to_f64(h_qn);
    const auto kn_f64 = bf16_vec_to_f64(h_kn);
    auto ref_q = rmsnorm_direct_f64(q_f64, qn_f64, kRows * kProdHeads, kProdHeadDim, kProdEps);
    auto ref_k = rmsnorm_direct_f64(k_f64, kn_f64, kRows * kProdKvHeads, kProdHeadDim, kProdEps);

    for (uint32_t s = 0U; s < kSlots; ++s) {
        for (uint32_t t = 0U; t < kBlock; ++t) {
            const uint32_t r = (s * kBlock) + t;
            const int32_t pos = h_meta[s].pos0 + static_cast<int32_t>(t);
            for (uint32_t h = 0U; h < kProdHeads; ++h) {
                const size_t off = (((r * kProdHeads) + h) * kProdHeadDim);
                rope_neox_1d_head_f64(std::span<double>(ref_q.data() + off, kProdHeadDim), pos,
                                      kProdRopeTheta);
            }
            const auto cell = static_cast<size_t>(pos % static_cast<int32_t>(kRingCap));
            for (uint32_t kh = 0U; kh < kProdKvHeads; ++kh) {
                const size_t src_off = ((r * kProdKvHeads) + kh) * kProdHeadDim;
                std::vector<double> kh_vec(ref_k.begin() + static_cast<ptrdiff_t>(src_off),
                                           ref_k.begin() +
                                               static_cast<ptrdiff_t>(src_off + kProdHeadDim));
                rope_neox_1d_head_f64(kh_vec, pos, kProdRopeTheta);
                const size_t ring_off =
                    (s * kRingSlotElems) + (((cell * kProdKvHeads) + kh) * kProdHeadDim);
                std::vector<double> got_kh(kProdHeadDim);
                for (uint32_t d = 0U; d < kProdHeadDim; ++d) {
                    ASSERT_NE(bf16_bits(got_rk[ring_off + d]), kSentinelBf16Bits);
                    ASSERT_EQ(bf16_bits(got_rv[ring_off + d]), bf16_bits(h_v[src_off + d]));
                    got_kh[d] = static_cast<double>(__bfloat162float(got_rk[ring_off + d]));
                }
                check_f64_parity(kh_vec, got_kh, 0.99999, 0.005, 1.5e-2, "ring_k_wrap");
            }
        }
        // Verify guard_by_keep did NOT overwrite rejected ctx rows (slot 0 keep=5 -> t=5,6,7 untouched).
        for (int32_t t = h_meta[s].keep; t < static_cast<int32_t>(kBlock); ++t) {
            const int32_t rej_pos = h_meta[s].commit_pos0 + t;
            const auto cell = static_cast<size_t>(rej_pos % static_cast<int32_t>(kRingCap));
            const size_t ring_off = (s * kRingSlotElems) + (cell * kKvDim);
            ASSERT_EQ(bf16_bits(got_rk[ring_off]), kSentinelBf16Bits);
        }
    }
    check_f64_parity(ref_q, bf16_vec_to_f64(got_q), 0.99999, 0.005, 1.5e-2, "qkv_prep_q_rot");
}

// ---- Test 5: ring_window_attn (is_causal=true/false, ring wrap, min_pos NaN floor, CUDA Graph) --

TEST(Dflash2KernelsGpuTest, RingWindowAttnCausalAndNonCausalWrapAndMinPos) {
    GpuStream stream;
    uint32_t rng = 0xCAFEBABEU;
    constexpr uint32_t kSlots = 2U;
    constexpr uint32_t kBlock = kDflash2BlockSize;
    constexpr uint32_t kRingCap = kProdRingCap;
    constexpr size_t kQDim = static_cast<size_t>(kProdHeads) * kProdHeadDim;
    constexpr size_t kKvDim = static_cast<size_t>(kProdKvHeads) * kProdHeadDim;
    constexpr size_t kRingSlotElems = static_cast<size_t>(kRingCap) * kKvDim;
    const float attn_scale = 1.0F / std::sqrt(static_cast<float>(kProdHeadDim));

    const auto h_q = make_rand_bf16(kSlots * kBlock * kQDim, 0.7F, rng);
    std::vector<__nv_bfloat16> h_rk(kSlots * kRingSlotElems);
    std::vector<__nv_bfloat16> h_rv(kSlots * kRingSlotElems);
    const auto rand_k = make_rand_bf16(kSlots * kRingSlotElems, 0.7F, rng);
    const auto rand_v = make_rand_bf16(kSlots * kRingSlotElems, 0.7F, rng);
    h_rk = rand_k;
    h_rv = rand_v;

    // Slot 0: full ring wrap (pos0 = 2108, min_pos = 0 -> window spans [61..2115] across wrap 2112).
    // Slot 1: prefix-hit floor (min_pos = 1800, pos0 = 1820) with POISONED NaN in cells [0..1799]!
    std::array<Dflash2GpuSlotMeta, kSlots> h_meta{};
    h_meta[0].pos0 = 2108;
    h_meta[0].min_pos = 0;
    h_meta[1].pos0 = 1820;
    h_meta[1].min_pos = 1800;

    for (size_t cell = 0U; cell < 1800U; ++cell) {
        const size_t base = kRingSlotElems + (cell * kKvDim);
        for (size_t i = 0U; i < kKvDim; ++i) {
            h_rk[base + i] = bf16_from_bits(kNanBf16Bits);
            h_rv[base + i] = bf16_from_bits(kNanBf16Bits);
        }
    }

    GpuBuf d_q(h_q.size() * sizeof(__nv_bfloat16));
    GpuBuf d_rk(h_rk.size() * sizeof(__nv_bfloat16));
    GpuBuf d_rv(h_rv.size() * sizeof(__nv_bfloat16));
    GpuBuf d_meta(sizeof(h_meta));
    d_q.upload(h_q.data(), d_q.bytes, stream.handle);
    d_rk.upload(h_rk.data(), d_rk.bytes, stream.handle);
    d_rv.upload(h_rv.data(), d_rv.bytes, stream.handle);
    d_meta.upload(h_meta.data(), sizeof(h_meta), stream.handle);

    const uint32_t num_splits =
        dflash2_ring_attn_num_splits(kProdWindow, kBlock, kSlots, kProdKvHeads, 36U);
    ASSERT_GT(num_splits, 1U);
    const size_t scratch_bytes =
        dflash2_ring_attn_scratch_bytes(kSlots, kBlock, kProdHeads, kProdHeadDim, num_splits);
    ASSERT_GT(scratch_bytes, 0U);

    GpuBuf d_scratch(scratch_bytes);
    GpuBuf d_out_causal(h_q.size() * sizeof(__nv_bfloat16));
    GpuBuf d_out_noncausal(h_q.size() * sizeof(__nv_bfloat16));

    const auto q_f64 = bf16_vec_to_f64(h_q);
    const auto rk_f64 = bf16_vec_to_f64(h_rk);
    const auto rv_f64 = bf16_vec_to_f64(h_rv);

    for (const bool is_causal : {true, false}) {
        GpuBuf& d_out = is_causal ? d_out_causal : d_out_noncausal;
        fill_f32_sentinel(d_scratch.as<float>(), scratch_bytes / sizeof(float), stream.handle);
        fill_bf16_bits(d_out.as<__nv_bfloat16>(), h_q.size(), kSentinelBf16Bits, stream.handle);

        const Dflash2RingAttnParams attn_p{
            .q = d_q.as<const __nv_bfloat16>(),
            .ring_k = d_rk.as<const __nv_bfloat16>(),
            .ring_v = d_rv.as<const __nv_bfloat16>(),
            .d_meta = d_meta.as<const Dflash2GpuSlotMeta>(),
            .partial_scratch = d_scratch.as<float>(),
            .out = d_out.as<__nv_bfloat16>(),
            .ring_slot_stride_elems = static_cast<int64_t>(kRingSlotElems),
            .num_slots = kSlots,
            .block_size = kBlock,
            .num_heads = kProdHeads,
            .num_kv_heads = kProdKvHeads,
            .head_dim = kProdHeadDim,
            .sliding_window = kProdWindow,
            .ring_cap = kRingCap,
            .num_splits = num_splits,
            .is_causal = is_causal,
            .attn_scale = attn_scale,
        };
        {
            const warp::PdlScope pdl;
            ASSERT_EQ(dflash2_ring_window_attn_bf16(attn_p, stream.handle), WARP_OK);
        }

        std::vector<__nv_bfloat16> got(h_q.size());
        d_out.download(got.data(), d_out.bytes, stream.handle);
        assert_no_bf16_sentinel(got, is_causal ? "attn_causal" : "attn_noncausal");

        const auto ref = ring_window_attn_f64(q_f64, rk_f64, rv_f64, h_meta, kBlock, kProdHeads,
                                              kProdKvHeads, kProdHeadDim, kProdWindow, kRingCap,
                                              is_causal, static_cast<double>(attn_scale));
        check_f64_parity(ref, bf16_vec_to_f64(got), 0.9999, 0.01, 2.0e-2,
                         is_causal ? "attn_causal" : "attn_noncausal");
    }

    // Mandatory red control: is_causal=true and is_causal=false MUST differ meaningfully.
    std::vector<__nv_bfloat16> got_c(h_q.size());
    std::vector<__nv_bfloat16> got_nc(h_q.size());
    d_out_causal.download(got_c.data(), d_out_causal.bytes, stream.handle);
    d_out_noncausal.download(got_nc.data(), d_out_noncausal.bytes, stream.handle);
    double max_diff = 0.0;
    for (size_t i = 0U; i < h_q.size(); ++i) {
        max_diff = std::max(max_diff, std::abs(static_cast<double>(__bfloat162float(got_c[i])) -
                                               static_cast<double>(__bfloat162float(got_nc[i]))));
    }
    EXPECT_GT(max_diff, 1.0e-2) << "causal vs non-causal attention unexpectedly identical";

    // CUDA Graph capture vs eager bit-exact parity across dynamic d_meta updates (zero recapture!).
    GpuBuf d_out_graph(h_q.size() * sizeof(__nv_bfloat16));
    const Dflash2RingAttnParams graph_p{
        .q = d_q.as<const __nv_bfloat16>(),
        .ring_k = d_rk.as<const __nv_bfloat16>(),
        .ring_v = d_rv.as<const __nv_bfloat16>(),
        .d_meta = d_meta.as<const Dflash2GpuSlotMeta>(),
        .partial_scratch = d_scratch.as<float>(),
        .out = d_out_graph.as<__nv_bfloat16>(),
        .ring_slot_stride_elems = static_cast<int64_t>(kRingSlotElems),
        .num_slots = kSlots,
        .block_size = kBlock,
        .num_heads = kProdHeads,
        .num_kv_heads = kProdKvHeads,
        .head_dim = kProdHeadDim,
        .sliding_window = kProdWindow,
        .ring_cap = kRingCap,
        .num_splits = num_splits,
        .is_causal = true,
        .attn_scale = attn_scale,
    };

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(cudaStreamBeginCapture(stream.handle, cudaStreamCaptureModeThreadLocal), cudaSuccess);
    {
        const warp::PdlScope pdl;
        ASSERT_EQ(dflash2_ring_window_attn_bf16(graph_p, stream.handle), WARP_OK);
    }
    ASSERT_EQ(cudaStreamEndCapture(stream.handle, &graph), cudaSuccess);
    ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0ULL), cudaSuccess);

    // Update d_meta dynamically to new positions without recapturing!
    h_meta[0].pos0 = 2110;
    h_meta[0].min_pos = 100;
    h_meta[1].pos0 = 1900;
    h_meta[1].min_pos = 1800;
    d_meta.upload(h_meta.data(), sizeof(h_meta), stream.handle);

    fill_bf16_bits(d_out_graph.as<__nv_bfloat16>(), h_q.size(), kSentinelBf16Bits, stream.handle);
    ASSERT_EQ(cudaGraphLaunch(exec, stream.handle), cudaSuccess);
    std::vector<__nv_bfloat16> got_graph(h_q.size());
    d_out_graph.download(got_graph.data(), d_out_graph.bytes, stream.handle);

    Dflash2RingAttnParams eager_p = graph_p;
    eager_p.out = d_out_causal.as<__nv_bfloat16>();
    fill_bf16_bits(d_out_causal.as<__nv_bfloat16>(), h_q.size(), kSentinelBf16Bits, stream.handle);
    ASSERT_EQ(dflash2_ring_window_attn_bf16(eager_p, stream.handle), WARP_OK);
    std::vector<__nv_bfloat16> got_eager(h_q.size());
    d_out_causal.download(got_eager.data(), d_out_causal.bytes, stream.handle);

    for (size_t i = 0U; i < h_q.size(); ++i) {
        ASSERT_EQ(bf16_bits(got_graph[i]), bf16_bits(got_eager[i]))
            << "graph vs eager mismatch at " << i;
    }

    ASSERT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
    ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
}

// ---- Test 6: candidate_path parallel vs single-CTA (split VRAM/Pinned codebooks, T=0 & T>0) -----

TEST(Dflash2KernelsGpuTest, CandidatePathParallelVsSlotsGreedyAndPhilox) {
    GpuStream stream;
    uint32_t rng = 0x13572468U;
    constexpr uint32_t kSlots = 2U;
    constexpr uint32_t kDrafts = kDflash2DraftTokens;
    constexpr uint32_t kTopK = kProdTopK;
    constexpr uint32_t kRank = kProdSelectorRank;
    constexpr uint32_t kVocab = 512U;
    constexpr uint32_t kShortlist = 256U;

    const auto h_pred_full = make_rand_bf16(static_cast<size_t>(kVocab) * kRank, 0.5F, rng);
    const auto h_succ_full = make_rand_bf16(static_cast<size_t>(kVocab) * kRank, 0.5F, rng);

    // Put even token IDs in VRAM base codebook and odd token IDs ONLY in mapped pinned full table.
    std::vector<int32_t> h_col_of(kVocab, -1);
    std::vector<__nv_bfloat16> h_pred_base(static_cast<size_t>(kShortlist) * kRank);
    std::vector<__nv_bfloat16> h_succ_base(static_cast<size_t>(kShortlist) * kRank);
    for (uint32_t i = 0U; i < kShortlist; ++i) {
        const uint32_t tok = i * 2U;
        h_col_of[tok] = static_cast<int32_t>(i);
        std::copy_n(h_pred_full.data() + (static_cast<size_t>(tok) * kRank), kRank,
                    h_pred_base.data() + (static_cast<size_t>(i) * kRank));
        std::copy_n(h_succ_full.data() + (static_cast<size_t>(tok) * kRank), kRank,
                    h_succ_base.data() + (static_cast<size_t>(i) * kRank));
    }

    std::vector<int32_t> h_topk_ids(static_cast<size_t>(kSlots) * kDrafts * kTopK);
    std::vector<float> h_topk_logits(static_cast<size_t>(kSlots) * kDrafts * kTopK);
    std::vector<float> h_proj(static_cast<size_t>(kSlots) * kDrafts * kRank);
    for (size_t s = 0U; s < kSlots; ++s) {
        for (uint32_t p = 0U; p < kDrafts; ++p) {
            const size_t base = ((s * kDrafts) + p) * kTopK;
            for (uint32_t k = 0U; k < kTopK; ++k) {
                // Mix even (VRAM) and odd (UVA mapped pinned) candidate IDs + one -1 sentinel slot.
                h_topk_ids[base + k] = (k == kTopK - 1U) ? -1
                                                         : static_cast<int32_t>(((s * 97U) + (p * 31U) + (k * 17U)) % kVocab);
                h_topk_logits[base + k] = rand_signed(rng, 2.5F);
            }
        }
    }
    for (float& v : h_proj) {
        v = rand_signed(rng, 0.8F);
    }

    std::array<Dflash2GpuSlotMeta, kSlots> h_meta{};
    h_meta[0].anchor_token_id = 12; // VRAM listed
    h_meta[0].pos0 = 137;
    h_meta[1].anchor_token_id = 333; // UVA pinned unlisted
    h_meta[1].pos0 = 512;

    GpuBuf d_topk_ids(h_topk_ids.size() * sizeof(int32_t));
    GpuBuf d_topk_logits(h_topk_logits.size() * sizeof(float));
    GpuBuf d_h_proj(h_proj.size() * sizeof(float));
    GpuBuf d_pred_base(h_pred_base.size() * sizeof(__nv_bfloat16));
    GpuBuf d_succ_base(h_succ_base.size() * sizeof(__nv_bfloat16));
    GpuBuf d_col_of(h_col_of.size() * sizeof(int32_t));
    GpuBuf d_meta(sizeof(h_meta));
    d_topk_ids.upload(h_topk_ids.data(), d_topk_ids.bytes, stream.handle);
    d_topk_logits.upload(h_topk_logits.data(), d_topk_logits.bytes, stream.handle);
    d_h_proj.upload(h_proj.data(), d_h_proj.bytes, stream.handle);
    d_pred_base.upload(h_pred_base.data(), d_pred_base.bytes, stream.handle);
    d_succ_base.upload(h_succ_base.data(), d_succ_base.bytes, stream.handle);
    d_col_of.upload(h_col_of.data(), d_col_of.bytes, stream.handle);
    d_meta.upload(h_meta.data(), sizeof(h_meta), stream.handle);

    MappedPinnedBuf pinned_pred(h_pred_full.size() * sizeof(__nv_bfloat16));
    MappedPinnedBuf pinned_succ(h_succ_full.size() * sizeof(__nv_bfloat16));
    std::copy_n(h_pred_full.data(), h_pred_full.size(), pinned_pred.host<__nv_bfloat16>());
    std::copy_n(h_succ_full.data(), h_succ_full.size(), pinned_succ.host<__nv_bfloat16>());

    const size_t pairs_bytes = dflash2_selector_pairs_scratch_bytes(kSlots, kDrafts, kTopK);
    GpuBuf d_pairs(pairs_bytes);
    GpuBuf d_tok_par(static_cast<size_t>(kSlots) * kDrafts * sizeof(int32_t));
    GpuBuf d_ids_par(h_topk_ids.size() * sizeof(int32_t));
    GpuBuf d_probs_par(h_topk_logits.size() * sizeof(float));
    GpuBuf d_conf_par(static_cast<size_t>(kSlots) * kDrafts * sizeof(float));
    GpuBuf d_tok_slot(static_cast<size_t>(kSlots) * kDrafts * sizeof(int32_t));
    GpuBuf d_ids_slot(h_topk_ids.size() * sizeof(int32_t));
    GpuBuf d_probs_slot(h_topk_logits.size() * sizeof(float));
    GpuBuf d_conf_slot(static_cast<size_t>(kSlots) * kDrafts * sizeof(float));

    for (const float temp : {0.0F, 0.8F}) {
        constexpr uint64_t kSeed = 20260501ULL;
        fill_f32_sentinel(d_pairs.as<float>(), pairs_bytes / sizeof(float), stream.handle);
        fill_i32_sentinel(d_tok_par.as<int32_t>(), static_cast<size_t>(kSlots) * kDrafts,
                          kSentinelI32, stream.handle);
        fill_i32_sentinel(d_ids_par.as<int32_t>(), h_topk_ids.size(), kSentinelI32, stream.handle);
        fill_f32_sentinel(d_probs_par.as<float>(), h_topk_logits.size(), stream.handle);
        fill_f32_sentinel(d_conf_par.as<float>(), static_cast<size_t>(kSlots) * kDrafts,
                          stream.handle);
        fill_i32_sentinel(d_tok_slot.as<int32_t>(), static_cast<size_t>(kSlots) * kDrafts,
                          kSentinelI32, stream.handle);
        fill_i32_sentinel(d_ids_slot.as<int32_t>(), h_topk_ids.size(), kSentinelI32, stream.handle);
        fill_f32_sentinel(d_probs_slot.as<float>(), h_topk_logits.size(), stream.handle);
        fill_f32_sentinel(d_conf_slot.as<float>(), static_cast<size_t>(kSlots) * kDrafts,
                          stream.handle);

        Dflash2SelectorParams par_p{
            .topk_ids = d_topk_ids.as<const int32_t>(),
            .topk_logits = d_topk_logits.as<const float>(),
            .h_proj = d_h_proj.as<const float>(),
            .pred_base_cb = d_pred_base.as<const __nv_bfloat16>(),
            .succ_base_cb = d_succ_base.as<const __nv_bfloat16>(),
            .pred_full_cb = pinned_pred.dev<const __nv_bfloat16>(),
            .succ_full_cb = pinned_succ.dev<const __nv_bfloat16>(),
            .col_of = d_col_of.as<const int32_t>(),
            .d_meta = d_meta.as<const Dflash2GpuSlotMeta>(),
            .pairs_scratch = d_pairs.as<float>(),
            .draft_tokens_out = d_tok_par.as<int32_t>(),
            .draft_topk_ids_out = d_ids_par.as<int32_t>(),
            .draft_topk_probs_out = d_probs_par.as<float>(),
            .draft_conf_out = d_conf_par.as<float>(),
            .seed = kSeed,
            .temperature = temp,
            .num_slots = kSlots,
            .num_drafts = kDrafts,
            .top_k = kTopK,
            .selector_rank = kRank,
            .vocab_size = kVocab,
        };
        Dflash2SelectorParams slot_p = par_p;
        slot_p.pairs_scratch = nullptr;
        slot_p.draft_tokens_out = d_tok_slot.as<int32_t>();
        slot_p.draft_topk_ids_out = d_ids_slot.as<int32_t>();
        slot_p.draft_topk_probs_out = d_probs_slot.as<float>();
        slot_p.draft_conf_out = d_conf_slot.as<float>();

        {
            const warp::PdlScope pdl;
            ASSERT_EQ(dflash2_candidate_path_parallel(par_p, stream.handle), WARP_OK);
            ASSERT_EQ(dflash2_candidate_path_slots(slot_p, stream.handle), WARP_OK);
        }

        std::vector<int32_t> tok_par(static_cast<size_t>(kSlots) * kDrafts);
        std::vector<int32_t> ids_par(h_topk_ids.size());
        std::vector<float> probs_par(h_topk_logits.size());
        std::vector<float> conf_par(static_cast<size_t>(kSlots) * kDrafts);
        std::vector<int32_t> tok_slot(static_cast<size_t>(kSlots) * kDrafts);
        std::vector<int32_t> ids_slot(h_topk_ids.size());
        std::vector<float> probs_slot(h_topk_logits.size());
        std::vector<float> conf_slot(static_cast<size_t>(kSlots) * kDrafts);

        d_tok_par.download(tok_par.data(), d_tok_par.bytes, stream.handle);
        d_ids_par.download(ids_par.data(), d_ids_par.bytes, stream.handle);
        d_probs_par.download(probs_par.data(), d_probs_par.bytes, stream.handle);
        d_conf_par.download(conf_par.data(), d_conf_par.bytes, stream.handle);
        d_tok_slot.download(tok_slot.data(), d_tok_slot.bytes, stream.handle);
        d_ids_slot.download(ids_slot.data(), d_ids_slot.bytes, stream.handle);
        d_probs_slot.download(probs_slot.data(), d_probs_slot.bytes, stream.handle);
        d_conf_slot.download(conf_slot.data(), d_conf_slot.bytes, stream.handle);

        assert_no_i32_sentinel(tok_par, "selector_tok_par");
        assert_no_i32_sentinel(ids_par, "selector_ids_par");
        assert_no_f32_sentinel(probs_par, "selector_probs_par");
        assert_no_f32_sentinel(conf_par, "selector_conf_par");

        // Bit-exact parity between Gate C1 Candidate 1 (parallel) and Candidate 2 (single-CTA).
        ASSERT_EQ(tok_par, tok_slot);
        ASSERT_EQ(ids_par, ids_slot);
        for (size_t i = 0U; i < probs_par.size(); ++i) {
            ASSERT_EQ(std::bit_cast<uint32_t>(probs_par[i]),
                      std::bit_cast<uint32_t>(probs_slot[i]));
        }
        for (size_t i = 0U; i < conf_par.size(); ++i) {
            ASSERT_EQ(std::bit_cast<uint32_t>(conf_par[i]), std::bit_cast<uint32_t>(conf_slot[i]));
        }

        // Parity against clean-room CPU FP64 + Philox oracle.
        const auto ref = candidate_path_cpu_f64(h_topk_ids, h_topk_logits, h_proj, h_pred_full,
                                                h_succ_full, h_meta, kDrafts, kTopK, kRank, temp,
                                                kSeed);
        EXPECT_EQ(tok_par, ref.tokens);
        EXPECT_EQ(ids_par, ref.q_ids);
        check_f64_parity(ref.q_probs, f32_vec_to_f64(probs_par), 0.999999, 1.0e-4, 1.0e-5,
                         "selector_probs");
        check_f64_parity(ref.conf, f32_vec_to_f64(conf_par), 0.999999, 1.0e-4, 1.0e-5,
                         "selector_conf");
    }

    // Greedy lower-ID tie-break verification + duplicate (score, token_id) lane agreement check.
    std::vector<int32_t> tie_ids(kTopK, -1);
    std::vector<float> tie_logits(kTopK, 0.0F);
    tie_ids[0] = 42;
    tie_logits[0] = 3.5F;
    tie_ids[1] = 10;
    tie_logits[1] = 3.5F;
    tie_ids[2] = 10;
    tie_logits[2] = 3.5F;
    std::vector<float> zero_h(kRank, 0.0F);

    GpuBuf d_tie_ids(tie_ids.size() * sizeof(int32_t));
    GpuBuf d_tie_logits(tie_logits.size() * sizeof(float));
    GpuBuf d_zero_h(zero_h.size() * sizeof(float));
    d_tie_ids.upload(tie_ids.data(), d_tie_ids.bytes, stream.handle);
    d_tie_logits.upload(tie_logits.data(), d_tie_logits.bytes, stream.handle);
    d_zero_h.upload(zero_h.data(), d_zero_h.bytes, stream.handle);

    Dflash2SelectorParams tie_p{
        .topk_ids = d_tie_ids.as<const int32_t>(),
        .topk_logits = d_tie_logits.as<const float>(),
        .h_proj = d_zero_h.as<const float>(),
        .pred_base_cb = d_pred_base.as<const __nv_bfloat16>(),
        .succ_base_cb = d_succ_base.as<const __nv_bfloat16>(),
        .pred_full_cb = pinned_pred.dev<const __nv_bfloat16>(),
        .succ_full_cb = pinned_succ.dev<const __nv_bfloat16>(),
        .col_of = d_col_of.as<const int32_t>(),
        .d_meta = d_meta.as<const Dflash2GpuSlotMeta>(),
        .pairs_scratch = d_pairs.as<float>(),
        .draft_tokens_out = d_tok_par.as<int32_t>(),
        .draft_topk_ids_out = d_ids_par.as<int32_t>(),
        .draft_topk_probs_out = d_probs_par.as<float>(),
        .seed = 0ULL,
        .temperature = 0.0F,
        .num_slots = 1U,
        .num_drafts = 1U,
        .top_k = kTopK,
        .selector_rank = kRank,
        .vocab_size = kVocab,
    };
    for (const bool use_slots : {false, true}) {
        fill_f32_sentinel(d_probs_par.as<float>(), kTopK, stream.handle);
        ASSERT_EQ(use_slots ? dflash2_candidate_path_slots(tie_p, stream.handle)
                            : dflash2_candidate_path_parallel(tie_p, stream.handle),
                  WARP_OK);
        int32_t picked_tie = -1;
        std::vector<float> tie_probs(kTopK, 0.0F);
        d_tok_par.download(&picked_tie, sizeof(picked_tie), stream.handle);
        d_probs_par.download(tie_probs.data(), tie_probs.size() * sizeof(float), stream.handle);
        EXPECT_EQ(picked_tie, 10);
        // Duplicate (score, token_id) lanes [1] and [2] must agree strictly on lowest lane [1].
        EXPECT_FLOAT_EQ(tie_probs[0], 0.0F);
        EXPECT_FLOAT_EQ(tie_probs[1], 1.0F);
        EXPECT_FLOAT_EQ(tie_probs[2], 0.0F);
        float prob_sum = 0.0F;
        for (const float pr : tie_probs) {
            prob_sum += pr;
        }
        EXPECT_FLOAT_EQ(prob_sum, 1.0F);
    }
}

// ---- Test 7: Full 5-layer bisectable + chained parity against dflash2_trace_real ----------------

TEST(Dflash2KernelsGpuTest, RealCheckpointFiveLayerBisectableGoldenParity) {
    const std::filesystem::path golden_dir = dflash2_real_golden_dir();
    const std::filesystem::path drafter_dir =
        resolve_hf_snapshot("models--RadixArk--Qwen4-35B-A3B-Dflash2");
    const std::filesystem::path target_dir = resolve_hf_snapshot("models--Qwen--Qwen4-35B-A3B");
    if (!std::filesystem::is_directory(golden_dir) || drafter_dir.empty() || target_dir.empty()) {
        GTEST_SKIP() << "real DFlash 2 golden fixture or HF snapshots not present";
    }

    auto pkg_res = GoldenPackage::open(golden_dir);
    ASSERT_TRUE(pkg_res.ok()) << pkg_res.error;
    const GoldenPackage& pkg = *pkg_res.value;

    auto drafter_res = SafetensorsCheckpoint::open(drafter_dir);
    ASSERT_TRUE(drafter_res.ok()) << drafter_res.error;
    const SafetensorsCheckpoint& drafter_ckpt = *drafter_res.value;

    auto target_res = SafetensorsCheckpoint::open(target_dir);
    ASSERT_TRUE(target_res.ok()) << target_res.error;
    const SafetensorsCheckpoint& target_ckpt = *target_res.value;

    ASSERT_TRUE(CublasLtSession::shared().available());
    GpuStream stream;
    GpuBuf ws_buf(kCublasWorkspaceBytes);
    CublasLtPipelineState pipeline;
    ASSERT_EQ(pipeline.init(CublasLtSession::shared(), ws_buf.ptr, ws_buf.bytes), WARP_OK);
    CublasLtExecutor executor(CublasLtSession::shared());

    auto upload_tensor = [&](const SafetensorsCheckpoint& ckpt, std::string_view name) -> GpuBuf {
        auto bytes_res = ckpt.tensor_bytes(name);
        EXPECT_TRUE(bytes_res.ok()) << name << ": " << bytes_res.error;
        GpuBuf buf(bytes_res.value->size());
        buf.upload(bytes_res.value->data(), bytes_res.value->size(), stream.handle);
        return buf;
    };

    auto run_bf16_gemm = [&](const GpuBuf& d_w, const GpuBuf& d_x, GpuBuf& d_y, uint64_t m,
                             uint64_t n, uint64_t k,
                             CublasLtOutputDtype out_dtype = CublasLtOutputDtype::BF16) {
        const CublasLtAlgoKey key{
            .precision = CublasLtPrecision::BF16,
            .n = n,
            .k = k,
            .regime = CublasLtRegime::Decode,
            .output_dtype = out_dtype,
            .output_layout = CublasLtOutputLayout::RowMajor,
            .pointer_mode = CublasLtPointerMode::Host,
        };
        if (!executor.cache().contains(key)) {
            const CublasLtPrepareSpec spec{.key = key, .weight_sample = d_w.ptr};
            ASSERT_EQ(executor.prepare_one(pipeline, spec, stream.handle), WARP_OK);
        }
        const CublasLtOperands ops{
            .m = m,
            .weight = d_w.ptr,
            .activation = d_x.ptr,
            .output = d_y.ptr,
            .alpha = 1.0F,
            .beta = 0.0F,
            .output_ld = n,
        };
        ASSERT_EQ(executor.execute(pipeline, key, ops, stream.handle), WARP_OK);
    };

    auto check_stage_bf16 = [&](std::string_view golden_name, const GpuBuf& d_buf, size_t count,
                                double min_cosine, double max_rel_l2, double max_abs,
                                std::string_view label = {}) {
        std::vector<__nv_bfloat16> got(count);
        d_buf.download(got.data(), count * sizeof(__nv_bfloat16), stream.handle);
        const std::string_view tag = label.empty() ? golden_name : label;
        assert_no_bf16_sentinel(got, tag);
        auto ref_res = pkg.read_f64(golden_name);
        ASSERT_TRUE(ref_res.ok()) << ref_res.error;
        check_f64_parity(*ref_res.value, bf16_vec_to_f64(got), min_cosine, max_rel_l2, max_abs,
                         tag);
    };

    auto check_stage_f32 = [&](std::string_view golden_name, const GpuBuf& d_buf, size_t count,
                               double min_cosine, double max_rel_l2, double max_abs,
                               std::string_view label = {}) {
        std::vector<float> got(count);
        d_buf.download(got.data(), count * sizeof(float), stream.handle);
        const std::string_view tag = label.empty() ? golden_name : label;
        assert_no_f32_sentinel(got, tag);
        auto ref_res = pkg.read_f64(golden_name);
        ASSERT_TRUE(ref_res.ok()) << ref_res.error;
        check_f64_parity(*ref_res.value, f32_vec_to_f64(got), min_cosine, max_rel_l2, max_abs,
                         tag);
    };

    auto upload_golden_bf16 = [&](std::string_view golden_name, GpuBuf& dst) {
        auto vals_res = pkg.read_f32(golden_name);
        ASSERT_TRUE(vals_res.ok()) << golden_name << ": " << vals_res.error;
        std::vector<__nv_bfloat16> tmp(vals_res.value->size());
        for (size_t i = 0U; i < tmp.size(); ++i) {
            tmp[i] = __float2bfloat16_rn((*vals_res.value)[i]);
        }
        dst.upload(tmp.data(), tmp.size() * sizeof(__nv_bfloat16), stream.handle);
    };

    // Load golden inputs.
    auto commit_taps_f32 = pkg.read_f32("inputs.commit_taps_bf16");
    auto anchor_i32 = pkg.read_i32("inputs.anchor_id_i32");
    auto pos0_i32 = pkg.read_i32("inputs.pos0_i32");
    auto min_pos_i32 = pkg.read_i32("inputs.min_pos_i32");
    auto seed_i32 = pkg.read_i32("meta.seed_i32");
    auto temp_f32 = pkg.read_f32("meta.temperature_f32");
    auto head_topk_ids = pkg.read_i32("trace.head_topk_ids_i32");
    auto head_topk_logits = pkg.read_f32("trace.head_topk_logits_f32");
    ASSERT_TRUE(commit_taps_f32.ok() && anchor_i32.ok() && pos0_i32.ok() && min_pos_i32.ok() &&
                seed_i32.ok() && temp_f32.ok() && head_topk_ids.ok() && head_topk_logits.ok());

    const int32_t anchor_id = (*anchor_i32.value)[0];
    const int32_t pos0 = (*pos0_i32.value)[0];
    const int32_t min_pos = (*min_pos_i32.value)[0];
    const auto seed = static_cast<uint64_t>((*seed_i32.value)[0]);
    const float temp = (*temp_f32.value)[0];

    std::vector<__nv_bfloat16> h_taps(commit_taps_f32.value->size());
    for (size_t i = 0U; i < h_taps.size(); ++i) {
        h_taps[i] = __float2bfloat16_rn((*commit_taps_f32.value)[i]);
    }
    GpuBuf d_taps(h_taps.size() * sizeof(__nv_bfloat16));
    d_taps.upload(h_taps.data(), d_taps.bytes, stream.handle);

    // Extract anchor and mask embeddings from Qwen4 target checkpoint (zero-copy mmap slice).
    const std::string_view embed_key = target_ckpt.contains("model.language_model.embed_tokens.weight")
                                           ? "model.language_model.embed_tokens.weight"
                                           : "model.embed_tokens.weight";
    auto embed_bytes_res = target_ckpt.tensor_bytes(embed_key);
    ASSERT_TRUE(embed_bytes_res.ok()) << embed_bytes_res.error;
    const size_t row_bytes = static_cast<size_t>(kProdHidden) * sizeof(__nv_bfloat16);
    GpuBuf d_anchor_table(row_bytes);
    GpuBuf d_mask_embed(row_bytes);
    d_anchor_table.upload(embed_bytes_res.value->data() +
                              (static_cast<size_t>(anchor_id) * row_bytes),
                          row_bytes, stream.handle);
    d_mask_embed.upload(embed_bytes_res.value->data() +
                            (static_cast<size_t>(kProdMaskTokenId) * row_bytes),
                        row_bytes, stream.handle);

    // Shared weights.
    const GpuBuf d_fc_w = upload_tensor(drafter_ckpt, "fc.weight");
    const GpuBuf d_hidden_norm_w = upload_tensor(drafter_ckpt, "hidden_norm.weight");
    const GpuBuf d_final_norm_w = upload_tensor(drafter_ckpt, "norm.weight");
    const GpuBuf d_sel_h_w =
        upload_tensor(drafter_ckpt, "candidate_selector.hidden_projection.weight");

    constexpr uint32_t kCtxLen = kDflash2BlockSize;
    constexpr size_t kBlockElems = static_cast<size_t>(kDflash2BlockSize) * kProdHidden;
    constexpr size_t kKvDim = static_cast<size_t>(kProdKvHeads) * kProdHeadDim;
    constexpr size_t kRingElems = static_cast<size_t>(kProdRingCap) * kKvDim;
    constexpr size_t kSelHElems = static_cast<size_t>(kDflash2DraftTokens) * kProdSelectorRank;

    const uint32_t num_splits =
        dflash2_ring_attn_num_splits(kProdWindow, kDflash2BlockSize, 1U, kProdKvHeads, 36U);
    const size_t attn_scratch_bytes =
        dflash2_ring_attn_scratch_bytes(1U, kDflash2BlockSize, kProdHeads, kProdHeadDim, num_splits);

    Dflash2GpuSlotMeta meta_build{};
    meta_build.anchor_token_id = 0;
    meta_build.pos0 = pos0;
    meta_build.min_pos = min_pos;
    GpuBuf d_meta_build(sizeof(meta_build));
    d_meta_build.upload(&meta_build, sizeof(meta_build), stream.handle);

    GpuBuf d_packed(static_cast<size_t>(kCtxLen) * 5U * kProdHidden * sizeof(__nv_bfloat16));
    GpuBuf d_fc_out(static_cast<size_t>(kCtxLen) * kProdHidden * sizeof(float));
    GpuBuf d_ctx_hidden(static_cast<size_t>(kCtxLen) * kProdHidden * sizeof(__nv_bfloat16));
    GpuBuf d_x_res(kBlockElems * sizeof(float));
    GpuBuf d_ring_k(kRingElems * sizeof(__nv_bfloat16));
    GpuBuf d_ring_v(kRingElems * sizeof(__nv_bfloat16));
    GpuBuf d_attn_scratch(attn_scratch_bytes);
    GpuBuf d_xn(kBlockElems * sizeof(__nv_bfloat16));
    GpuBuf d_dyn(static_cast<size_t>(kDflash2BlockSize) * 512U * sizeof(float));
    GpuBuf d_conv_in(kBlockElems * sizeof(__nv_bfloat16));
    GpuBuf d_q_raw(kBlockElems * sizeof(__nv_bfloat16));
    GpuBuf d_k_raw(static_cast<size_t>(kDflash2BlockSize) * kKvDim * sizeof(__nv_bfloat16));
    GpuBuf d_v_raw(static_cast<size_t>(kDflash2BlockSize) * kKvDim * sizeof(__nv_bfloat16));
    GpuBuf d_q_rot(kBlockElems * sizeof(__nv_bfloat16));
    GpuBuf d_attn_ctx(kBlockElems * sizeof(__nv_bfloat16));
    GpuBuf d_sub_out(kBlockElems * sizeof(float));
    GpuBuf d_gate(static_cast<size_t>(kDflash2BlockSize) * kProdIntermediate *
                  sizeof(__nv_bfloat16));
    GpuBuf d_up(static_cast<size_t>(kDflash2BlockSize) * kProdIntermediate * sizeof(__nv_bfloat16));
    GpuBuf d_swiglu(static_cast<size_t>(kDflash2BlockSize) * kProdIntermediate *
                    sizeof(__nv_bfloat16));
    GpuBuf d_final_norm(static_cast<size_t>(kDflash2DraftTokens) * kProdHidden *
                        sizeof(__nv_bfloat16));
    GpuBuf d_sel_h(kSelHElems * sizeof(float));

    const float attn_scale = 1.0F / std::sqrt(static_cast<float>(kProdHeadDim));

    // ---- Part A: Bisected single-stage checks from exact golden inputs (rel_l2 <= 0.005, cos >= 0.99995) ----
    {
        const GpuBuf d_l0_in_ln = upload_tensor(drafter_ckpt, "layers.0.input_layernorm.weight");
        const GpuBuf d_l0_post_ln =
            upload_tensor(drafter_ckpt, "layers.0.post_attention_layernorm.weight");
        const GpuBuf d_l0_q_w = upload_tensor(drafter_ckpt, "layers.0.self_attn.q_proj.weight");
        const GpuBuf d_l0_k_w = upload_tensor(drafter_ckpt, "layers.0.self_attn.k_proj.weight");
        const GpuBuf d_l0_v_w = upload_tensor(drafter_ckpt, "layers.0.self_attn.v_proj.weight");
        const GpuBuf d_l0_o_w = upload_tensor(drafter_ckpt, "layers.0.self_attn.o_proj.weight");
        const GpuBuf d_l0_qn_w = upload_tensor(drafter_ckpt, "layers.0.self_attn.q_norm.weight");
        const GpuBuf d_l0_kn_w = upload_tensor(drafter_ckpt, "layers.0.self_attn.k_norm.weight");
        const GpuBuf d_l0_gate_w = upload_tensor(drafter_ckpt, "layers.0.mlp.gate_proj.weight");
        const GpuBuf d_l0_up_w = upload_tensor(drafter_ckpt, "layers.0.mlp.up_proj.weight");
        const GpuBuf d_l0_down_w = upload_tensor(drafter_ckpt, "layers.0.mlp.down_proj.weight");
        const GpuBuf d_l0_ac_base =
            upload_tensor(drafter_ckpt, "layers.0.attention_conv.base_kernel");
        const GpuBuf d_l0_ac_proj =
            upload_tensor(drafter_ckpt, "layers.0.attention_conv.kernel_projection.weight");
        const GpuBuf d_l0_mc_base = upload_tensor(drafter_ckpt, "layers.0.mlp_conv.base_kernel");
        const GpuBuf d_l0_mc_proj =
            upload_tensor(drafter_ckpt, "layers.0.mlp_conv.kernel_projection.weight");

        // A1. Bisected layer0_attn_out directly from golden ctx_hidden + golden layer0_pre_conv.
        GpuBuf d_gold_ctx(static_cast<size_t>(kCtxLen) * kProdHidden * sizeof(__nv_bfloat16));
        GpuBuf d_gold_pre(kBlockElems * sizeof(__nv_bfloat16));
        upload_golden_bf16("trace.ctx_hidden_f32", d_gold_ctx);
        upload_golden_bf16("trace.layer0_pre_conv_f32", d_gold_pre);

        fill_bf16_bits(d_ring_k.as<__nv_bfloat16>(), kRingElems, kSentinelBf16Bits, stream.handle);
        fill_bf16_bits(d_ring_v.as<__nv_bfloat16>(), kRingElems, kSentinelBf16Bits, stream.handle);
        run_bf16_gemm(d_l0_k_w, d_gold_ctx, d_k_raw, kCtxLen, kKvDim, kProdHidden);
        run_bf16_gemm(d_l0_v_w, d_gold_ctx, d_v_raw, kCtxLen, kKvDim, kProdHidden);
        ASSERT_EQ(dflash2_ctx_kv_norm_rope_ring_write_bf16(
                      Dflash2CtxKvWriteParams{
                          .k_in = d_k_raw.as<const __nv_bfloat16>(),
                          .v_in = d_v_raw.as<const __nv_bfloat16>(),
                          .k_norm_w = d_l0_kn_w.as<const __nv_bfloat16>(),
                          .d_meta = nullptr,
                          .ring_k = d_ring_k.as<__nv_bfloat16>(),
                          .ring_v = d_ring_v.as<__nv_bfloat16>(),
                          .rows_per_slot = kCtxLen,
                          .prefill_slot_idx = 0U,
                          .prefill_pos0 = 0,
                          .num_kv_heads = kProdKvHeads,
                          .head_dim = kProdHeadDim,
                          .ring_cap = kProdRingCap,
                          .rms_norm_eps = kProdEps,
                          .rope_theta = kProdRopeTheta,
                      },
                      stream.handle),
                  WARP_OK);
        run_bf16_gemm(d_l0_q_w, d_gold_pre, d_q_raw, kDflash2BlockSize, kProdHidden, kProdHidden);
        run_bf16_gemm(d_l0_k_w, d_gold_pre, d_k_raw, kDflash2BlockSize, kKvDim, kProdHidden);
        run_bf16_gemm(d_l0_v_w, d_gold_pre, d_v_raw, kDflash2BlockSize, kKvDim, kProdHidden);
        ASSERT_EQ(dflash2_qkv_norm_rope_ring_write_bf16(
                      Dflash2QkvPrepParams{
                          .q_in = d_q_raw.as<const __nv_bfloat16>(),
                          .k_in = d_k_raw.as<const __nv_bfloat16>(),
                          .v_in = d_v_raw.as<const __nv_bfloat16>(),
                          .q_norm_w = d_l0_qn_w.as<const __nv_bfloat16>(),
                          .k_norm_w = d_l0_kn_w.as<const __nv_bfloat16>(),
                          .d_meta = d_meta_build.as<const Dflash2GpuSlotMeta>(),
                          .q_out = d_q_rot.as<__nv_bfloat16>(),
                          .ring_k = d_ring_k.as<__nv_bfloat16>(),
                          .ring_v = d_ring_v.as<__nv_bfloat16>(),
                          .num_slots = 1U,
                          .block_size = kDflash2BlockSize,
                          .num_heads = kProdHeads,
                          .num_kv_heads = kProdKvHeads,
                          .head_dim = kProdHeadDim,
                          .ring_cap = kProdRingCap,
                          .rms_norm_eps = kProdEps,
                          .rope_theta = kProdRopeTheta,
                      },
                      stream.handle),
                  WARP_OK);
        ASSERT_EQ(dflash2_ring_window_attn_bf16(
                      Dflash2RingAttnParams{
                          .q = d_q_rot.as<const __nv_bfloat16>(),
                          .ring_k = d_ring_k.as<const __nv_bfloat16>(),
                          .ring_v = d_ring_v.as<const __nv_bfloat16>(),
                          .d_meta = d_meta_build.as<const Dflash2GpuSlotMeta>(),
                          .partial_scratch = d_attn_scratch.as<float>(),
                          .out = d_attn_ctx.as<__nv_bfloat16>(),
                          .num_slots = 1U,
                          .block_size = kDflash2BlockSize,
                          .num_heads = kProdHeads,
                          .num_kv_heads = kProdKvHeads,
                          .head_dim = kProdHeadDim,
                          .sliding_window = kProdWindow,
                          .ring_cap = kProdRingCap,
                          .num_splits = num_splits,
                          .is_causal = true,
                          .attn_scale = attn_scale,
                      },
                      stream.handle),
                  WARP_OK);
        fill_f32_sentinel(d_sub_out.as<float>(), kBlockElems, stream.handle);
        run_bf16_gemm(d_l0_o_w, d_attn_ctx, d_sub_out, kDflash2BlockSize, kProdHidden, kProdHidden,
                      CublasLtOutputDtype::FP32);
        check_stage_f32("trace.layer0_attn_out_f32", d_sub_out, kBlockElems, 0.99995, 0.005, 1.0,
                        "bisected.layer0_attn_out");

        // A2. Bisected layer0_post_attn directly from initial x_res + golden layer0_attn_out_f32.
        fill_f32_sentinel(d_x_res.as<float>(), kBlockElems, stream.handle);
        fill_bf16_bits(d_xn.as<__nv_bfloat16>(), kBlockElems, kSentinelBf16Bits, stream.handle);
        ASSERT_EQ(dflash2_build_draft_inputs_f32(
                      d_anchor_table.as<const __nv_bfloat16>(),
                      d_mask_embed.as<const __nv_bfloat16>(),
                      d_meta_build.as<const Dflash2GpuSlotMeta>(), d_x_res.as<float>(),
                      d_l0_in_ln.as<const __nv_bfloat16>(), d_xn.as<__nv_bfloat16>(), 1U,
                      kDflash2BlockSize, kProdHidden, 1U, kProdEps, stream.handle),
                  WARP_OK);
        run_bf16_gemm(d_l0_ac_proj, d_xn, d_dyn, kDflash2BlockSize, 512U, kProdHidden,
                      CublasLtOutputDtype::FP32);
        auto gold_attn_f32 = pkg.read_f32("trace.layer0_attn_out_f32");
        ASSERT_TRUE(gold_attn_f32.ok());
        d_sub_out.upload(gold_attn_f32.value->data(), d_sub_out.bytes, stream.handle);
        ASSERT_EQ(dflash2_dyn_conv2_post_add_f32(
                      d_x_res.as<float>(), d_sub_out.as<const float>(),
                      d_l0_ac_base.as<const __nv_bfloat16>(), d_dyn.as<const float>(), 1U,
                      kDflash2BlockSize, kProdHidden, kProdConvGroup, stream.handle),
                  WARP_OK);
        check_stage_f32("trace.layer0_post_attn_f32", d_x_res, kBlockElems, 0.99995, 0.005, 5.0,
                        "bisected.layer0_post_attn");

        // A3. Bisected layer0_mlp_out directly from golden layer0_post_attn_f32.
        auto gold_post_f32 = pkg.read_f32("trace.layer0_post_attn_f32");
        ASSERT_TRUE(gold_post_f32.ok());
        d_x_res.upload(gold_post_f32.value->data(), d_x_res.bytes, stream.handle);
        ASSERT_EQ(warp::kernels::rmsnorm_f32_to_bf16(
                      d_x_res.as<const float>(), d_l0_post_ln.as<const void>(),
                      warp::kernels::WarpElemDType::BF16, d_xn.as<__nv_bfloat16>(),
                      kDflash2BlockSize, static_cast<int>(kProdHidden), kProdEps, stream.handle,
                      0.0F),
                  WARP_OK);
        run_bf16_gemm(d_l0_mc_proj, d_xn, d_dyn, kDflash2BlockSize, 512U, kProdHidden,
                      CublasLtOutputDtype::FP32);
        ASSERT_EQ(dflash2_dyn_conv2_pre_bf16(d_xn.as<const __nv_bfloat16>(),
                                             d_l0_mc_base.as<const __nv_bfloat16>(),
                                             d_dyn.as<const float>(), d_conv_in.as<__nv_bfloat16>(),
                                             1U, kDflash2BlockSize, kProdHidden, kProdConvGroup,
                                             stream.handle),
                  WARP_OK);
        run_bf16_gemm(d_l0_gate_w, d_conv_in, d_gate, kDflash2BlockSize, kProdIntermediate,
                      kProdHidden);
        run_bf16_gemm(d_l0_up_w, d_conv_in, d_up, kDflash2BlockSize, kProdIntermediate,
                      kProdHidden);
        ASSERT_EQ(warp::kernels::swiglu_bf16(d_gate.as<const __nv_bfloat16>(),
                                             d_up.as<const __nv_bfloat16>(),
                                             d_swiglu.as<__nv_bfloat16>(), kDflash2BlockSize,
                                             static_cast<int>(kProdIntermediate), stream.handle),
                  WARP_OK);
        fill_f32_sentinel(d_sub_out.as<float>(), kBlockElems, stream.handle);
        run_bf16_gemm(d_l0_down_w, d_swiglu, d_sub_out, kDflash2BlockSize, kProdHidden,
                      kProdIntermediate, CublasLtOutputDtype::FP32);
        check_stage_f32("trace.layer0_mlp_out_f32", d_sub_out, kBlockElems, 0.99995, 0.005, 60.0,
                        "bisected.layer0_mlp_out");

        // A4. Bisected selector_h directly from golden final_norm_f32 via cuBLASLt BF16 -> FP32.
        upload_golden_bf16("trace.final_norm_f32", d_final_norm);
        fill_f32_sentinel(d_sel_h.as<float>(), kSelHElems, stream.handle);
        run_bf16_gemm(d_sel_h_w, d_final_norm, d_sel_h, kDflash2DraftTokens, kProdSelectorRank,
                      kProdHidden, CublasLtOutputDtype::FP32);
        check_stage_f32("trace.selector_h_f32", d_sel_h, kSelHElems, 0.99995, 0.005, 0.35,
                        "bisected.selector_h");
    }

    // ---- Part B: Full 5-layer chained pass (FP32 residual stream + cuBLASLt FP32 dyn/sub_out) ----
    fill_bf16_bits(d_packed.as<__nv_bfloat16>(), static_cast<size_t>(kCtxLen) * 5U * kProdHidden,
                   kSentinelBf16Bits, stream.handle);
    fill_f32_sentinel(d_fc_out.as<float>(), static_cast<size_t>(kCtxLen) * kProdHidden,
                      stream.handle);
    fill_bf16_bits(d_ctx_hidden.as<__nv_bfloat16>(), static_cast<size_t>(kCtxLen) * kProdHidden,
                   kSentinelBf16Bits, stream.handle);

    ASSERT_EQ(dflash2_pack_tap_bf16(d_taps.as<const __nv_bfloat16>(), d_packed.as<__nv_bfloat16>(),
                                    5U, kCtxLen, kProdHidden, 0U, kCtxLen, stream.handle),
              WARP_OK);
    run_bf16_gemm(d_fc_w, d_packed, d_fc_out, kCtxLen, kProdHidden, 5U * kProdHidden,
                  CublasLtOutputDtype::FP32);
    ASSERT_EQ(warp::kernels::rmsnorm_f32_to_bf16(
                  d_fc_out.as<const float>(), d_hidden_norm_w.as<const void>(),
                  warp::kernels::WarpElemDType::BF16, d_ctx_hidden.as<__nv_bfloat16>(), kCtxLen,
                  static_cast<int>(kProdHidden), kProdEps, stream.handle, 0.0F),
              WARP_OK);
    check_stage_bf16("trace.ctx_hidden_f32", d_ctx_hidden,
                     static_cast<size_t>(kCtxLen) * kProdHidden, 0.99995, 0.005, 0.05,
                     "chained.ctx_hidden");

    const GpuBuf d_l0_in_ln = upload_tensor(drafter_ckpt, "layers.0.input_layernorm.weight");
    fill_f32_sentinel(d_x_res.as<float>(), kBlockElems, stream.handle);
    fill_bf16_bits(d_xn.as<__nv_bfloat16>(), kBlockElems, kSentinelBf16Bits, stream.handle);
    ASSERT_EQ(dflash2_build_draft_inputs_f32(
                  d_anchor_table.as<const __nv_bfloat16>(), d_mask_embed.as<const __nv_bfloat16>(),
                  d_meta_build.as<const Dflash2GpuSlotMeta>(), d_x_res.as<float>(),
                  d_l0_in_ln.as<const __nv_bfloat16>(), d_xn.as<__nv_bfloat16>(), 1U,
                  kDflash2BlockSize, kProdHidden, 1U, kProdEps, stream.handle),
              WARP_OK);

    for (uint32_t layer = 0U; layer < kProdLayers; ++layer) {
        const std::string p = std::format("layers.{}.", layer);
        const GpuBuf d_post_ln = upload_tensor(drafter_ckpt, p + "post_attention_layernorm.weight");
        const GpuBuf d_q_w = upload_tensor(drafter_ckpt, p + "self_attn.q_proj.weight");
        const GpuBuf d_k_w = upload_tensor(drafter_ckpt, p + "self_attn.k_proj.weight");
        const GpuBuf d_v_w = upload_tensor(drafter_ckpt, p + "self_attn.v_proj.weight");
        const GpuBuf d_o_w = upload_tensor(drafter_ckpt, p + "self_attn.o_proj.weight");
        const GpuBuf d_qn_w = upload_tensor(drafter_ckpt, p + "self_attn.q_norm.weight");
        const GpuBuf d_kn_w = upload_tensor(drafter_ckpt, p + "self_attn.k_norm.weight");
        const GpuBuf d_gate_w = upload_tensor(drafter_ckpt, p + "mlp.gate_proj.weight");
        const GpuBuf d_up_w = upload_tensor(drafter_ckpt, p + "mlp.up_proj.weight");
        const GpuBuf d_down_w = upload_tensor(drafter_ckpt, p + "mlp.down_proj.weight");
        const GpuBuf d_ac_base = upload_tensor(drafter_ckpt, p + "attention_conv.base_kernel");
        const GpuBuf d_ac_proj =
            upload_tensor(drafter_ckpt, p + "attention_conv.kernel_projection.weight");
        const GpuBuf d_mc_base = upload_tensor(drafter_ckpt, p + "mlp_conv.base_kernel");
        const GpuBuf d_mc_proj =
            upload_tensor(drafter_ckpt, p + "mlp_conv.kernel_projection.weight");

        // Commit context KV into this layer's ring.
        fill_bf16_bits(d_ring_k.as<__nv_bfloat16>(), kRingElems, kSentinelBf16Bits, stream.handle);
        fill_bf16_bits(d_ring_v.as<__nv_bfloat16>(), kRingElems, kSentinelBf16Bits, stream.handle);
        run_bf16_gemm(d_k_w, d_ctx_hidden, d_k_raw, kCtxLen, kKvDim, kProdHidden);
        run_bf16_gemm(d_v_w, d_ctx_hidden, d_v_raw, kCtxLen, kKvDim, kProdHidden);
        ASSERT_EQ(dflash2_ctx_kv_norm_rope_ring_write_bf16(
                      Dflash2CtxKvWriteParams{
                          .k_in = d_k_raw.as<const __nv_bfloat16>(),
                          .v_in = d_v_raw.as<const __nv_bfloat16>(),
                          .k_norm_w = d_kn_w.as<const __nv_bfloat16>(),
                          .d_meta = nullptr,
                          .ring_k = d_ring_k.as<__nv_bfloat16>(),
                          .ring_v = d_ring_v.as<__nv_bfloat16>(),
                          .rows_per_slot = kCtxLen,
                          .prefill_slot_idx = 0U,
                          .prefill_pos0 = 0,
                          .num_kv_heads = kProdKvHeads,
                          .head_dim = kProdHeadDim,
                          .ring_cap = kProdRingCap,
                          .rms_norm_eps = kProdEps,
                          .rope_theta = kProdRopeTheta,
                      },
                      stream.handle),
                  WARP_OK);

        // Attention sublayer (cuBLASLt BF16 -> FP32 for kernel_projection & o_proj).
        run_bf16_gemm(d_ac_proj, d_xn, d_dyn, kDflash2BlockSize, 512U, kProdHidden,
                      CublasLtOutputDtype::FP32);
        ASSERT_EQ(dflash2_dyn_conv2_pre_bf16(d_xn.as<const __nv_bfloat16>(),
                                             d_ac_base.as<const __nv_bfloat16>(),
                                             d_dyn.as<const float>(), d_conv_in.as<__nv_bfloat16>(),
                                             1U, kDflash2BlockSize, kProdHidden, kProdConvGroup,
                                             stream.handle),
                  WARP_OK);
        if (layer == 0U) {
            check_stage_bf16("trace.layer0_pre_conv_f32", d_conv_in, kBlockElems, 0.99995, 0.005,
                             0.15, "chained.layer0_pre_conv");
        }

        run_bf16_gemm(d_q_w, d_conv_in, d_q_raw, kDflash2BlockSize, kProdHidden, kProdHidden);
        run_bf16_gemm(d_k_w, d_conv_in, d_k_raw, kDflash2BlockSize, kKvDim, kProdHidden);
        run_bf16_gemm(d_v_w, d_conv_in, d_v_raw, kDflash2BlockSize, kKvDim, kProdHidden);
        ASSERT_EQ(dflash2_qkv_norm_rope_ring_write_bf16(
                      Dflash2QkvPrepParams{
                          .q_in = d_q_raw.as<const __nv_bfloat16>(),
                          .k_in = d_k_raw.as<const __nv_bfloat16>(),
                          .v_in = d_v_raw.as<const __nv_bfloat16>(),
                          .q_norm_w = d_qn_w.as<const __nv_bfloat16>(),
                          .k_norm_w = d_kn_w.as<const __nv_bfloat16>(),
                          .d_meta = d_meta_build.as<const Dflash2GpuSlotMeta>(),
                          .q_out = d_q_rot.as<__nv_bfloat16>(),
                          .ring_k = d_ring_k.as<__nv_bfloat16>(),
                          .ring_v = d_ring_v.as<__nv_bfloat16>(),
                          .num_slots = 1U,
                          .block_size = kDflash2BlockSize,
                          .num_heads = kProdHeads,
                          .num_kv_heads = kProdKvHeads,
                          .head_dim = kProdHeadDim,
                          .ring_cap = kProdRingCap,
                          .rms_norm_eps = kProdEps,
                          .rope_theta = kProdRopeTheta,
                      },
                      stream.handle),
                  WARP_OK);

        ASSERT_EQ(dflash2_ring_window_attn_bf16(
                      Dflash2RingAttnParams{
                          .q = d_q_rot.as<const __nv_bfloat16>(),
                          .ring_k = d_ring_k.as<const __nv_bfloat16>(),
                          .ring_v = d_ring_v.as<const __nv_bfloat16>(),
                          .d_meta = d_meta_build.as<const Dflash2GpuSlotMeta>(),
                          .partial_scratch = d_attn_scratch.as<float>(),
                          .out = d_attn_ctx.as<__nv_bfloat16>(),
                          .num_slots = 1U,
                          .block_size = kDflash2BlockSize,
                          .num_heads = kProdHeads,
                          .num_kv_heads = kProdKvHeads,
                          .head_dim = kProdHeadDim,
                          .sliding_window = kProdWindow,
                          .ring_cap = kProdRingCap,
                          .num_splits = num_splits,
                          .is_causal = true,
                          .attn_scale = attn_scale,
                      },
                      stream.handle),
                  WARP_OK);
        run_bf16_gemm(d_o_w, d_attn_ctx, d_sub_out, kDflash2BlockSize, kProdHidden, kProdHidden,
                      CublasLtOutputDtype::FP32);
        if (layer == 0U) {
            check_stage_f32("trace.layer0_attn_out_f32", d_sub_out, kBlockElems, 0.99995, 0.005,
                            1.5, "chained.layer0_attn_out");
        }

        // Fused attention post_add (FP32 residual) + post_attention_layernorm -> BF16 d_xn.
        ASSERT_EQ(dflash2_dyn_conv2_post_add_rmsnorm_f32(
                      d_x_res.as<float>(), d_sub_out.as<const float>(),
                      d_ac_base.as<const __nv_bfloat16>(), d_dyn.as<const float>(),
                      d_post_ln.as<const __nv_bfloat16>(), d_xn.as<__nv_bfloat16>(), 1U,
                      kDflash2BlockSize, kProdHidden, kProdConvGroup, kProdEps, false,
                      stream.handle),
                  WARP_OK);
        if (layer == 0U) {
            check_stage_f32("trace.layer0_post_attn_f32", d_x_res, kBlockElems, 0.99995, 0.005,
                            35.0, "chained.layer0_post_attn");
        }

        // MLP sublayer.
        run_bf16_gemm(d_mc_proj, d_xn, d_dyn, kDflash2BlockSize, 512U, kProdHidden,
                      CublasLtOutputDtype::FP32);
        ASSERT_EQ(dflash2_dyn_conv2_pre_bf16(d_xn.as<const __nv_bfloat16>(),
                                             d_mc_base.as<const __nv_bfloat16>(),
                                             d_dyn.as<const float>(), d_conv_in.as<__nv_bfloat16>(),
                                             1U, kDflash2BlockSize, kProdHidden, kProdConvGroup,
                                             stream.handle),
                  WARP_OK);
        run_bf16_gemm(d_gate_w, d_conv_in, d_gate, kDflash2BlockSize, kProdIntermediate,
                      kProdHidden);
        run_bf16_gemm(d_up_w, d_conv_in, d_up, kDflash2BlockSize, kProdIntermediate, kProdHidden);
        ASSERT_EQ(warp::kernels::swiglu_bf16(d_gate.as<const __nv_bfloat16>(),
                                             d_up.as<const __nv_bfloat16>(),
                                             d_swiglu.as<__nv_bfloat16>(), kDflash2BlockSize,
                                             static_cast<int>(kProdIntermediate), stream.handle),
                  WARP_OK);
        run_bf16_gemm(d_down_w, d_swiglu, d_sub_out, kDflash2BlockSize, kProdHidden,
                      kProdIntermediate, CublasLtOutputDtype::FP32);
        if (layer == 0U) {
            check_stage_f32("trace.layer0_mlp_out_f32", d_sub_out, kBlockElems, 0.9999, 0.012, 65.0,
                            "chained.layer0_mlp_out");
        }

        if (layer + 1U < kProdLayers) {
            const GpuBuf d_next_in_ln = upload_tensor(
                drafter_ckpt, std::format("layers.{}.input_layernorm.weight", layer + 1U));
            ASSERT_EQ(dflash2_dyn_conv2_post_add_rmsnorm_f32(
                          d_x_res.as<float>(), d_sub_out.as<const float>(),
                          d_mc_base.as<const __nv_bfloat16>(), d_dyn.as<const float>(),
                          d_next_in_ln.as<const __nv_bfloat16>(), d_xn.as<__nv_bfloat16>(), 1U,
                          kDflash2BlockSize, kProdHidden, kProdConvGroup, kProdEps, false,
                          stream.handle),
                      WARP_OK);
        } else {
            fill_bf16_bits(d_final_norm.as<__nv_bfloat16>(),
                           static_cast<size_t>(kDflash2DraftTokens) * kProdHidden,
                           kSentinelBf16Bits, stream.handle);
            ASSERT_EQ(dflash2_dyn_conv2_post_add_rmsnorm_f32(
                          d_x_res.as<float>(), d_sub_out.as<const float>(),
                          d_mc_base.as<const __nv_bfloat16>(), d_dyn.as<const float>(),
                          d_final_norm_w.as<const __nv_bfloat16>(),
                          d_final_norm.as<__nv_bfloat16>(), 1U, kDflash2BlockSize, kProdHidden,
                          kProdConvGroup, kProdEps, true, stream.handle),
                      WARP_OK);
        }
    }

    check_stage_bf16("trace.final_norm_f32", d_final_norm,
                     static_cast<size_t>(kDflash2DraftTokens) * kProdHidden, 0.9975, 0.075, 3.0,
                     "chained.final_norm");

    // Selector hidden_projection -> h [7, 256] FP32 via cuBLASLt BF16 -> FP32.
    fill_f32_sentinel(d_sel_h.as<float>(), kSelHElems, stream.handle);
    run_bf16_gemm(d_sel_h_w, d_final_norm, d_sel_h, kDflash2DraftTokens, kProdSelectorRank,
                  kProdHidden, CublasLtOutputDtype::FP32);
    check_stage_f32("trace.selector_h_f32", d_sel_h, kSelHElems, 0.9975, 0.075, 6.0,
                    "chained.selector_h");

    // Run bilinear candidate_path (both parallel and single-CTA) using real codebooks in UVA
    // mapped pinned memory.
    auto pred_bytes_res = drafter_ckpt.tensor_bytes("candidate_selector.predecessor_codebook");
    auto succ_bytes_res = drafter_ckpt.tensor_bytes("candidate_selector.successor_codebook");
    ASSERT_TRUE(pred_bytes_res.ok() && succ_bytes_res.ok());

    MappedPinnedBuf pinned_pred(pred_bytes_res.value->size());
    MappedPinnedBuf pinned_succ(succ_bytes_res.value->size());
    std::memcpy(pinned_pred.host_ptr, pred_bytes_res.value->data(), pinned_pred.bytes);
    std::memcpy(pinned_succ.host_ptr, succ_bytes_res.value->data(), pinned_succ.bytes);

    GpuBuf d_topk_ids(head_topk_ids.value->size() * sizeof(int32_t));
    GpuBuf d_topk_logits(head_topk_logits.value->size() * sizeof(float));
    d_topk_ids.upload(head_topk_ids.value->data(), d_topk_ids.bytes, stream.handle);
    d_topk_logits.upload(head_topk_logits.value->data(), d_topk_logits.bytes, stream.handle);

    Dflash2GpuSlotMeta meta_sel{};
    meta_sel.anchor_token_id = anchor_id;
    meta_sel.pos0 = pos0;
    meta_sel.min_pos = min_pos;
    GpuBuf d_meta_sel(sizeof(meta_sel));
    d_meta_sel.upload(&meta_sel, sizeof(meta_sel), stream.handle);

    const size_t pairs_bytes =
        dflash2_selector_pairs_scratch_bytes(1U, kDflash2DraftTokens, kProdTopK);
    GpuBuf d_pairs(pairs_bytes);
    GpuBuf d_out_toks(kDflash2DraftTokens * sizeof(int32_t));
    GpuBuf d_out_q_ids(head_topk_ids.value->size() * sizeof(int32_t));
    GpuBuf d_out_q_probs(head_topk_logits.value->size() * sizeof(float));
    GpuBuf d_out_conf(kDflash2DraftTokens * sizeof(float));

    const Dflash2SelectorParams sel_p{
        .topk_ids = d_topk_ids.as<const int32_t>(),
        .topk_logits = d_topk_logits.as<const float>(),
        .h_proj = d_sel_h.as<const float>(),
        .pred_base_cb = pinned_pred.dev<const __nv_bfloat16>(),
        .succ_base_cb = pinned_succ.dev<const __nv_bfloat16>(),
        .col_of = nullptr,
        .d_meta = d_meta_sel.as<const Dflash2GpuSlotMeta>(),
        .pairs_scratch = d_pairs.as<float>(),
        .draft_tokens_out = d_out_toks.as<int32_t>(),
        .draft_topk_ids_out = d_out_q_ids.as<int32_t>(),
        .draft_topk_probs_out = d_out_q_probs.as<float>(),
        .draft_conf_out = d_out_conf.as<float>(),
        .seed = seed,
        .temperature = temp,
        .num_slots = 1U,
        .num_drafts = kDflash2DraftTokens,
        .top_k = kProdTopK,
        .selector_rank = kProdSelectorRank,
        .vocab_size = kProdVocabSize,
    };

    auto ref_toks = pkg.read_i32("trace.selected_tokens_i32");
    auto ref_q_ids = pkg.read_i32("trace.selected_q_ids_i32");
    auto ref_q_probs = pkg.read_f64("trace.selected_q_probs_f32");
    auto ref_conf = pkg.read_f64("trace.selected_conf_f32");
    ASSERT_TRUE(ref_toks.ok() && ref_q_ids.ok() && ref_q_probs.ok() && ref_conf.ok());

    for (const bool use_slots : {false, true}) {
        fill_f32_sentinel(d_pairs.as<float>(), pairs_bytes / sizeof(float), stream.handle);
        fill_i32_sentinel(d_out_toks.as<int32_t>(), kDflash2DraftTokens, kSentinelI32,
                          stream.handle);
        fill_i32_sentinel(d_out_q_ids.as<int32_t>(), head_topk_ids.value->size(), kSentinelI32,
                          stream.handle);
        fill_f32_sentinel(d_out_q_probs.as<float>(), head_topk_logits.value->size(), stream.handle);
        fill_f32_sentinel(d_out_conf.as<float>(), kDflash2DraftTokens, stream.handle);

        ASSERT_EQ(use_slots ? dflash2_candidate_path_slots(sel_p, stream.handle)
                            : dflash2_candidate_path_parallel(sel_p, stream.handle),
                  WARP_OK);

        std::vector<int32_t> got_toks(kDflash2DraftTokens);
        std::vector<int32_t> got_q_ids(head_topk_ids.value->size());
        std::vector<float> got_q_probs(head_topk_logits.value->size());
        std::vector<float> got_conf(kDflash2DraftTokens);
        d_out_toks.download(got_toks.data(), d_out_toks.bytes, stream.handle);
        d_out_q_ids.download(got_q_ids.data(), d_out_q_ids.bytes, stream.handle);
        d_out_q_probs.download(got_q_probs.data(), d_out_q_probs.bytes, stream.handle);
        d_out_conf.download(got_conf.data(), d_out_conf.bytes, stream.handle);

        EXPECT_EQ(got_toks, *ref_toks.value);
        EXPECT_EQ(got_q_ids, *ref_q_ids.value);
        check_f64_parity(*ref_q_probs.value, f32_vec_to_f64(got_q_probs), 0.9999, 1.0e-4, 1.0e-5,
                         "trace.selected_q_probs_f32");
        check_f64_parity(*ref_conf.value, f32_vec_to_f64(got_conf), 0.995, 0.10, 0.05,
                         "chained.selected_conf_f32");
    }

    // Bisected selector parity from exact golden trace.selector_h_f32 (tight 1e-4 tolerance).
    auto golden_sel_h = pkg.read_f32("trace.selector_h_f32");
    ASSERT_TRUE(golden_sel_h.ok());
    d_sel_h.upload(golden_sel_h.value->data(), d_sel_h.bytes, stream.handle);
    fill_f32_sentinel(d_out_conf.as<float>(), kDflash2DraftTokens, stream.handle);
    ASSERT_EQ(dflash2_candidate_path_parallel(sel_p, stream.handle), WARP_OK);
    std::vector<float> bisected_conf(kDflash2DraftTokens);
    d_out_conf.download(bisected_conf.data(), d_out_conf.bytes, stream.handle);
    check_f64_parity(*ref_conf.value, f32_vec_to_f64(bisected_conf), 0.99999, 1.0e-3, 1.0e-3,
                     "bisected.selected_conf_f32");
}

// ---- Test 8: Negative / invalid-argument checks -------------------------------------------------

TEST(Dflash2KernelsGpuTest, InvalidArgNegativeTests) {
    GpuStream stream;
    GpuBuf dummy(4096U);
    auto* bf = dummy.as<__nv_bfloat16>();
    auto* fl = dummy.as<float>();
    auto* i32 = dummy.as<int32_t>();
    auto* meta = dummy.as<Dflash2GpuSlotMeta>();

    EXPECT_EQ(dflash2_pack_tap_bf16(nullptr, bf, 5U, 16U, 2048U, 0U, 8U, stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(dflash2_pack_tap_bf16(bf, bf, 5U, 16U, 2048U, 0U, 8U, stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(dflash2_build_draft_inputs_f32(bf, bf, meta, fl, bf, nullptr, 1U, 8U, 2048U, 100U,
                                             1e-6F, stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(dflash2_build_draft_inputs_f32(bf, bf, meta, fl, bf, bf + 16, 1U, 8U, 2048U, 100U,
                                             -1.0F, stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(dflash2_dyn_conv2_pre_bf16(bf, bf, fl, bf, 1U, 8U, 2048U, 16U, stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(dflash2_dyn_conv2_pre_bf16(bf, bf, fl, bf + 16, 1U, 8U, 2048U, 15U, stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(dflash2_dyn_conv2_post_add_f32(fl, fl, bf, fl + 64, 1U, 8U, 2048U, 16U,
                                             stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(dflash2_dyn_conv2_post_add_rmsnorm_f32(fl, fl + 16, bf + 32, fl + 48, bf + 64,
                                                     bf + 80, 1U, 1U, 2048U, 16U, 1e-6F, true,
                                                     stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(dflash2_dyn_conv2_post_add_rmsnorm_f32_bf16(fl, bf + 16, bf + 32, fl + 48, bf + 64,
                                                          bf + 80, 1U, 1U, 2048U, 16U, 1e-6F, true,
                                                          stream.handle),
              WARP_ERR_INVALID_ARG);

    Dflash2RingAttnParams bad_attn{};
    bad_attn.q = bf;
    bad_attn.ring_k = bf;
    bad_attn.ring_v = bf;
    bad_attn.d_meta = meta;
    bad_attn.partial_scratch = fl;
    bad_attn.out = bf;
    bad_attn.num_slots = 1U;
    bad_attn.ring_cap = 16U; // < kDflash2AttnChunkSize (32)
    bad_attn.num_splits = 1U;
    EXPECT_EQ(dflash2_ring_window_attn_bf16(bad_attn, stream.handle), WARP_ERR_INVALID_ARG);

    Dflash2SelectorParams bad_sel{};
    bad_sel.topk_ids = i32;
    bad_sel.topk_logits = fl;
    bad_sel.h_proj = fl;
    bad_sel.pred_base_cb = bf;
    bad_sel.succ_base_cb = bf;
    bad_sel.col_of = i32; // requires pred_full_cb & succ_full_cb
    bad_sel.d_meta = meta;
    bad_sel.draft_tokens_out = i32;
    bad_sel.num_slots = 1U;
    bad_sel.vocab_size = 100U;
    EXPECT_EQ(dflash2_candidate_path_slots(bad_sel, stream.handle), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(dflash2_candidate_path_parallel(bad_sel, stream.handle), WARP_ERR_INVALID_ARG);
}

// ---- Test 9: Gate B1 / C1 CUDA-event A/B timing helper ------------------------------------------

TEST(Dflash2KernelsGpuTest, GateB1C1MicroBenchmarkAB) {
    GpuStream stream;
    uint32_t rng = 0x76543210U;
    constexpr int kWarmup = 20;
    constexpr int kIters = 100;

    auto time_us = [&](auto&& fn) -> float {
        for (int i = 0; i < kWarmup; ++i) {
            fn();
        }
        cudaEvent_t t0 = nullptr;
        cudaEvent_t t1 = nullptr;
        EXPECT_EQ(cudaEventCreate(&t0), cudaSuccess);
        EXPECT_EQ(cudaEventCreate(&t1), cudaSuccess);
        EXPECT_EQ(cudaEventRecord(t0, stream.handle), cudaSuccess);
        for (int i = 0; i < kIters; ++i) {
            fn();
        }
        EXPECT_EQ(cudaEventRecord(t1, stream.handle), cudaSuccess);
        EXPECT_EQ(cudaEventSynchronize(t1), cudaSuccess);
        float ms = 0.0F;
        EXPECT_EQ(cudaEventElapsedTime(&ms, t0, t1), cudaSuccess);
        (void)cudaEventDestroy(t0);
        (void)cudaEventDestroy(t1);
        return (ms * 1000.0F) / static_cast<float>(kIters);
    };

    // Gate B1: fused dyn_conv2_post_add_rmsnorm_f32 vs split post_add_f32 + rmsnorm_f32_to_bf16.
    constexpr size_t kElems = static_cast<size_t>(kDflash2BlockSize) * kProdHidden;
    const auto h_res = make_rand_f32(kElems, 1.0F, rng);
    const auto h_sub = make_rand_f32(kElems, 1.0F, rng);
    const auto h_base = make_rand_bf16(4ULL * kProdHidden, 0.3F, rng);
    const auto h_dyn = make_rand_f32(static_cast<size_t>(kDflash2BlockSize) * 512U, 0.3F, rng);
    const auto h_nw = make_rand_bf16(kProdHidden, 1.0F, rng);

    GpuBuf d_res(kElems * sizeof(float));
    GpuBuf d_sub(kElems * sizeof(float));
    GpuBuf d_base(h_base.size() * sizeof(__nv_bfloat16));
    GpuBuf d_dyn(h_dyn.size() * sizeof(float));
    GpuBuf d_nw(h_nw.size() * sizeof(__nv_bfloat16));
    GpuBuf d_xn(kElems * sizeof(__nv_bfloat16));
    d_res.upload(h_res.data(), d_res.bytes, stream.handle);
    d_sub.upload(h_sub.data(), d_sub.bytes, stream.handle);
    d_base.upload(h_base.data(), d_base.bytes, stream.handle);
    d_dyn.upload(h_dyn.data(), d_dyn.bytes, stream.handle);
    d_nw.upload(h_nw.data(), d_nw.bytes, stream.handle);

    const float b1_split_us = time_us([&]() {
        const warp::PdlScope pdl;
        ASSERT_EQ(dflash2_dyn_conv2_post_add_f32(
                      d_res.as<float>(), d_sub.as<const float>(), d_base.as<const __nv_bfloat16>(),
                      d_dyn.as<const float>(), 1U, kDflash2BlockSize, kProdHidden, kProdConvGroup,
                      stream.handle),
                  WARP_OK);
        ASSERT_EQ(warp::kernels::rmsnorm_f32_to_bf16(
                      d_res.as<const float>(), d_nw.as<const void>(),
                      warp::kernels::WarpElemDType::BF16, d_xn.as<__nv_bfloat16>(),
                      kDflash2BlockSize, static_cast<int>(kProdHidden), kProdEps, stream.handle,
                      0.0F),
                  WARP_OK);
    });
    const float b1_fused_us = time_us([&]() {
        const warp::PdlScope pdl;
        ASSERT_EQ(dflash2_dyn_conv2_post_add_rmsnorm_f32(
                      d_res.as<float>(), d_sub.as<const float>(), d_base.as<const __nv_bfloat16>(),
                      d_dyn.as<const float>(), d_nw.as<const __nv_bfloat16>(),
                      d_xn.as<__nv_bfloat16>(), 1U, kDflash2BlockSize, kProdHidden, kProdConvGroup,
                      kProdEps, false, stream.handle),
                  WARP_OK);
    });

    // Gate C1: parallel 2-stage vs single-CTA candidate_path (B = 1).
    constexpr uint32_t kShort = 256U;
    const auto h_cb = make_rand_bf16(static_cast<size_t>(kShort) * kProdSelectorRank, 0.5F, rng);
    std::vector<int32_t> h_ids(static_cast<size_t>(kDflash2DraftTokens) * kProdTopK);
    std::vector<float> h_logits(h_ids.size(), 1.0F);
    std::vector<float> h_h(static_cast<size_t>(kDflash2DraftTokens) * kProdSelectorRank, 0.25F);
    for (size_t i = 0U; i < h_ids.size(); ++i) {
        h_ids[i] = static_cast<int32_t>(i % kShort);
    }
    Dflash2GpuSlotMeta meta{};
    meta.anchor_token_id = 3;
    meta.pos0 = 32;

    GpuBuf d_cb(h_cb.size() * sizeof(__nv_bfloat16));
    GpuBuf d_ids(h_ids.size() * sizeof(int32_t));
    GpuBuf d_logits(h_logits.size() * sizeof(float));
    GpuBuf d_h(h_h.size() * sizeof(float));
    GpuBuf d_meta(sizeof(meta));
    GpuBuf d_pairs(dflash2_selector_pairs_scratch_bytes(1U, kDflash2DraftTokens, kProdTopK));
    GpuBuf d_toks(kDflash2DraftTokens * sizeof(int32_t));
    GpuBuf d_q_probs(h_ids.size() * sizeof(float));
    d_cb.upload(h_cb.data(), d_cb.bytes, stream.handle);
    d_ids.upload(h_ids.data(), d_ids.bytes, stream.handle);
    d_logits.upload(h_logits.data(), d_logits.bytes, stream.handle);
    d_h.upload(h_h.data(), d_h.bytes, stream.handle);
    d_meta.upload(&meta, sizeof(meta), stream.handle);

    const Dflash2SelectorParams sel_p{
        .topk_ids = d_ids.as<const int32_t>(),
        .topk_logits = d_logits.as<const float>(),
        .h_proj = d_h.as<const float>(),
        .pred_base_cb = d_cb.as<const __nv_bfloat16>(),
        .succ_base_cb = d_cb.as<const __nv_bfloat16>(),
        .d_meta = d_meta.as<const Dflash2GpuSlotMeta>(),
        .pairs_scratch = d_pairs.as<float>(),
        .draft_tokens_out = d_toks.as<int32_t>(),
        .draft_topk_probs_out = d_q_probs.as<float>(),
        .temperature = 0.0F,
        .num_slots = 1U,
        .num_drafts = kDflash2DraftTokens,
        .top_k = kProdTopK,
        .selector_rank = kProdSelectorRank,
        .vocab_size = kShort,
    };

    const float c1_par_us = time_us([&]() {
        const warp::PdlScope pdl;
        ASSERT_EQ(dflash2_candidate_path_parallel(sel_p, stream.handle), WARP_OK);
    });
    const float c1_slot_us = time_us([&]() {
        const warp::PdlScope pdl;
        ASSERT_EQ(dflash2_candidate_path_slots(sel_p, stream.handle), WARP_OK);
    });

    std::cout << std::format(
        "[DFlash2 A/B] Gate B1 dyn_conv2_post+norm (FP32 res): split={:.2f} us vs fused={:.2f} us "
        "| Gate C1 selector (B=1): parallel={:.2f} us vs single_cta={:.2f} us\n",
        b1_split_us, b1_fused_us, c1_par_us, c1_slot_us);
    EXPECT_GT(b1_fused_us, 0.0F);
    EXPECT_GT(c1_par_us, 0.0F);
    EXPECT_GT(c1_slot_us, 0.0F);
}

} // namespace
} // namespace warp::speculative_dflash2
