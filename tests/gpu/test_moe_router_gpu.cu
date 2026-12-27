#include "l2_flush.hpp"
#include "warp/cublaslt_executor.hpp"
#include "warp/kernels/moe_dispatch.hpp"
#include "warp/kernels/moe_gemm.hpp"
#include "warp/pdl_state.hpp"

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
#include <vector>

namespace warp::kernels {
namespace {

constexpr int kSentinelByte = 0xA5;
constexpr size_t kCublasLtWorkspaceBytes = 32ULL * 1024ULL * 1024ULL;
constexpr float kDefaultEps = 1.0e-6F;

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
        ASSERT_EQ(cudaMemcpy(ptr, src.data(), bytes(), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
    }

    [[nodiscard]] std::vector<T> download() const {
        std::vector<T> dst(count);
        EXPECT_EQ(cudaMemcpy(dst.data(), ptr, bytes(), cudaMemcpyDeviceToHost), cudaSuccess);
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

[[nodiscard]] uint32_t xorshift32(uint32_t& s) noexcept {
    s ^= s << 13U;
    s ^= s >> 17U;
    s ^= s << 5U;
    return s;
}

[[nodiscard]] float rand_sym(uint32_t& s, float scale) noexcept {
    const float u = static_cast<float>(xorshift32(s) & 0x00FFFFFFU) / 16777216.0F;
    return ((2.0F * u) - 1.0F) * scale;
}

[[nodiscard]] float rand_pos(uint32_t& s, float lo, float hi) noexcept {
    const float u = static_cast<float>(xorshift32(s) & 0x00FFFFFFU) / 16777216.0F;
    return lo + ((hi - lo) * u);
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

// Clean-room FP64 reference matching tools/golden/src/warp_golden/moe_oracle.py.
[[nodiscard]] std::vector<double> ref_prenorm_scale_f64(const std::vector<__nv_bfloat16>& res_bf16,
                                                        const std::vector<double>& router_scale,
                                                        int64_t m, int64_t h, double eps) {
    std::vector<double> out(static_cast<size_t>(m * h), 0.0);
    const double inv_sqrt_h = 1.0 / std::sqrt(static_cast<double>(h));
    for (int64_t r = 0LL; r < m; ++r) {
        double ss = 0.0;
        for (int64_t c = 0LL; c < h; ++c) {
            const size_t idx = static_cast<size_t>((r * h) + c);
            const double v = static_cast<double>(__bfloat162float(res_bf16[idx]));
            ss += v * v;
        }
        const double mean_sq = (ss / static_cast<double>(h)) + eps;
        const double inv_rms = (mean_sq > 0.0) ? (1.0 / std::sqrt(mean_sq)) : 0.0;
        for (int64_t c = 0LL; c < h; ++c) {
            const size_t idx = static_cast<size_t>((r * h) + c);
            const double v = static_cast<double>(__bfloat162float(res_bf16[idx]));
            out[idx] = (v * inv_rms) * router_scale[static_cast<size_t>(c)] * inv_sqrt_h;
        }
    }
    return out;
}

struct TopkRefResult {
    std::vector<int32_t> indices;
    std::vector<float> weights;
};

[[nodiscard]] TopkRefResult ref_topk_softmax_f64(const std::vector<double>& logits,
                                                 const std::vector<double>* per_expert_scale,
                                                 int64_t m, int32_t num_experts, int32_t top_k,
                                                 MoeRouterPolicy policy, bool norm_topk_prob) {
    TopkRefResult res;
    res.indices.resize(static_cast<size_t>(m * top_k));
    res.weights.resize(static_cast<size_t>(m * top_k));

    const bool renorm = (policy == MoeRouterPolicy::PreNormScaledSoftmax) || norm_topk_prob;
    std::vector<double> probs(static_cast<size_t>(num_experts));
    std::vector<int32_t> order(static_cast<size_t>(num_experts));

    for (int64_t r = 0LL; r < m; ++r) {
        const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(num_experts);
        double max_v = -std::numeric_limits<double>::infinity();
        for (int32_t e = 0; e < num_experts; ++e) {
            max_v = std::max(max_v, logits[row_off + static_cast<size_t>(e)]);
        }
        double sum_exp = 0.0;
        for (int32_t e = 0; e < num_experts; ++e) {
            const double shifted = logits[row_off + static_cast<size_t>(e)] - max_v;
            probs[static_cast<size_t>(e)] = std::exp(shifted);
            sum_exp += probs[static_cast<size_t>(e)];
        }
        for (int32_t e = 0; e < num_experts; ++e) {
            probs[static_cast<size_t>(e)] /= sum_exp;
        }

        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            return probs[static_cast<size_t>(a)] > probs[static_cast<size_t>(b)];
        });

        double top_sum = 0.0;
        for (int32_t k = 0; k < top_k; ++k) {
            top_sum += probs[static_cast<size_t>(order[static_cast<size_t>(k)])];
        }
        const size_t out_off = static_cast<size_t>(r) * static_cast<size_t>(top_k);
        for (int32_t k = 0; k < top_k; ++k) {
            const int32_t idx = order[static_cast<size_t>(k)];
            double w = probs[static_cast<size_t>(idx)];
            if (renorm) {
                w /= top_sum;
            }
            if (per_expert_scale != nullptr) {
                w *= (*per_expert_scale)[static_cast<size_t>(idx)];
            }
            res.indices[out_off + static_cast<size_t>(k)] = idx;
            res.weights[out_off + static_cast<size_t>(k)] = static_cast<float>(w);
        }
    }
    return res;
}

[[nodiscard]] std::vector<double> ref_matmul_f64(const std::vector<double>& x,
                                                 const std::vector<__nv_bfloat16>& proj_bf16,
                                                 int64_t m, int32_t num_experts, int64_t h) {
    std::vector<double> logits(static_cast<size_t>(m * num_experts), 0.0);
    for (int64_t r = 0LL; r < m; ++r) {
        for (int32_t e = 0; e < num_experts; ++e) {
            double acc = 0.0;
            const size_t x_off = static_cast<size_t>(r * h);
            const size_t w_off = static_cast<size_t>(e) * static_cast<size_t>(h);
            for (int64_t c = 0LL; c < h; ++c) {
                const size_t wi = w_off + static_cast<size_t>(c);
                const double wv = static_cast<double>(__bfloat162float(proj_bf16[wi]));
                acc += x[x_off + static_cast<size_t>(c)] * wv;
            }
            logits[(static_cast<size_t>(r) * static_cast<size_t>(num_experts)) +
                   static_cast<size_t>(e)] = acc;
        }
    }
    return logits;
}

// Make router projection weights with clean per-expert logit margins so BF16 vs FP32 rounding
// cannot create near-ties in parity tests (while still exercising full dense dot products).
[[nodiscard]] std::vector<__nv_bfloat16> make_router_proj(int32_t num_experts, int64_t h,
                                                          uint32_t& rng) {
    std::vector<__nv_bfloat16> proj(static_cast<size_t>(num_experts) * static_cast<size_t>(h));
    for (int32_t e = 0; e < num_experts; ++e) {
        const float bias = 0.015F * static_cast<float>((e % 17) - 8);
        for (int64_t c = 0LL; c < h; ++c) {
            proj[(static_cast<size_t>(e) * static_cast<size_t>(h)) + static_cast<size_t>(c)] =
                __float2bfloat16_rn(rand_sym(rng, 0.35F) + ((c == (e % h)) ? bias : 0.0F));
        }
    }
    return proj;
}

struct AlignRefResult {
    std::vector<int32_t> expert_counts;
    std::vector<int32_t> expert_offsets;
    std::vector<int32_t> sorted_token_ids;
    std::vector<int32_t> tile_expert_ids;
    std::vector<int32_t> tile_m_offsets;
    std::vector<int32_t> tile_m_counts;
    std::vector<int32_t> small_expert_ids;
    std::vector<int32_t> large_expert_ids;
    std::vector<uint32_t> online_counts;
    CpuColdWorklist cold_worklist{};
    int32_t num_tokens_post_padded = 0;
    int32_t num_m_blocks = 0;
};

[[nodiscard]] AlignRefResult ref_align_and_split(const std::vector<int32_t>& topk_indices,
                                                 const std::vector<float>& topk_weights,
                                                 const std::vector<int32_t>* expert_slot, int64_t m,
                                                 int32_t num_experts, int32_t top_k,
                                                 int64_t m_e_switch, int32_t block_m,
                                                 bool build_cold) {
    AlignRefResult ref;
    const int32_t total_pairs = static_cast<int32_t>(m * top_k);
    ref.expert_counts.assign(static_cast<size_t>(num_experts), 0);
    ref.online_counts.assign(static_cast<size_t>(num_experts), 0U);
    std::vector<std::vector<int32_t>> buckets(static_cast<size_t>(num_experts));

    for (int32_t p = 0; p < total_pairs; ++p) {
        const int32_t e = topk_indices[static_cast<size_t>(p)];
        if (e >= 0 && e < num_experts) {
            ++ref.online_counts[static_cast<size_t>(e)];
            const bool resident =
                (expert_slot == nullptr) || ((*expert_slot)[static_cast<size_t>(e)] >= 0);
            if (resident) {
                ++ref.expert_counts[static_cast<size_t>(e)];
                buckets[static_cast<size_t>(e)].push_back(p);
            }
        }
    }

    ref.expert_offsets.resize(static_cast<size_t>(num_experts) + 1U, 0);
    int32_t cur_blocks = 0;
    for (int32_t e = 0; e < num_experts; ++e) {
        const int32_t c = ref.expert_counts[static_cast<size_t>(e)];
        ref.expert_offsets[static_cast<size_t>(e)] = cur_blocks * block_m;
        const int32_t nb = (c > 0) ? (((c - 1) / block_m) + 1) : 0;
        if (c > 0 && static_cast<int64_t>(c) < m_e_switch) {
            ref.small_expert_ids.push_back(e);
        } else if (static_cast<int64_t>(c) >= m_e_switch) {
            ref.large_expert_ids.push_back(e);
        }
        for (int32_t lb = 0; lb < nb; ++lb) {
            ref.tile_expert_ids.push_back(e);
            ref.tile_m_offsets.push_back(lb * block_m);
            ref.tile_m_counts.push_back(std::min(block_m, c - (lb * block_m)));
        }
        cur_blocks += nb;
    }
    ref.num_m_blocks = cur_blocks;
    ref.num_tokens_post_padded = cur_blocks * block_m;
    ref.expert_offsets[static_cast<size_t>(num_experts)] = ref.num_tokens_post_padded;

    ref.sorted_token_ids.assign(static_cast<size_t>(ref.num_tokens_post_padded), total_pairs);
    for (int32_t e = 0; e < num_experts; ++e) {
        const int32_t base = ref.expert_offsets[static_cast<size_t>(e)];
        for (size_t i = 0U; i < buckets[static_cast<size_t>(e)].size(); ++i) {
            ref.sorted_token_ids[static_cast<size_t>(base) + i] =
                buckets[static_cast<size_t>(e)][i];
        }
    }

    if (build_cold) {
        ref.cold_worklist.num_tokens = static_cast<uint32_t>(m);
        uint32_t num_cold = 0U;
        for (int32_t e = 0; e < num_experts; ++e) {
            const bool cold =
                (expert_slot != nullptr) && ((*expert_slot)[static_cast<size_t>(e)] < 0);
            if (cold && ref.online_counts[static_cast<size_t>(e)] > 0U) {
                CpuColdExpertEntry& ent = ref.cold_worklist.entries[num_cold++];
                ent.expert_id = e;
                int32_t tc = 0;
                for (int32_t p = 0; p < total_pairs; ++p) {
                    if (topk_indices[static_cast<size_t>(p)] == e && tc < kMoeMaxColdTokens) {
                        ent.token_ids[tc] = static_cast<uint8_t>(p / top_k);
                        ent.weights[tc] = topk_weights[static_cast<size_t>(p)];
                        ++tc;
                    }
                }
                ent.token_count = static_cast<uint8_t>(tc);
            }
        }
        ref.cold_worklist.num_cold_experts = num_cold;
    }

    return ref;
}

void verify_align_output(const MoeAlignWorkspace& ws, const AlignRefResult& ref,
                         int32_t num_experts, const CpuColdWorklist* got_cold) {
    int32_t got_padded = -1;
    int32_t got_blocks = -1;
    int32_t got_small = -1;
    int32_t got_large = -1;
    ASSERT_EQ(cudaMemcpy(&got_padded, ws.d_num_tokens_post_padded, sizeof(int32_t),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(&got_blocks, ws.d_num_m_blocks, sizeof(int32_t), cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(&got_small, ws.d_num_small_experts, sizeof(int32_t), cudaMemcpyDeviceToHost),
        cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(&got_large, ws.d_num_large_experts, sizeof(int32_t), cudaMemcpyDeviceToHost),
        cudaSuccess);

    EXPECT_EQ(got_padded, ref.num_tokens_post_padded);
    EXPECT_EQ(got_blocks, ref.num_m_blocks);
    EXPECT_EQ(got_small, static_cast<int32_t>(ref.small_expert_ids.size()));
    EXPECT_EQ(got_large, static_cast<int32_t>(ref.large_expert_ids.size()));

    std::vector<int32_t> got_counts(static_cast<size_t>(num_experts));
    std::vector<int32_t> got_offsets(static_cast<size_t>(num_experts) + 1U);
    ASSERT_EQ(cudaMemcpy(got_counts.data(), ws.expert_counts, got_counts.size() * sizeof(int32_t),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(got_offsets.data(), ws.expert_offsets,
                         got_offsets.size() * sizeof(int32_t), cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(got_counts, ref.expert_counts);
    EXPECT_EQ(got_offsets, ref.expert_offsets);

    if (ref.num_tokens_post_padded > 0) {
        std::vector<int32_t> got_sorted(static_cast<size_t>(ref.num_tokens_post_padded));
        ASSERT_EQ(cudaMemcpy(got_sorted.data(), ws.sorted_token_ids,
                             got_sorted.size() * sizeof(int32_t), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        EXPECT_EQ(got_sorted, ref.sorted_token_ids);
    }

    if (ref.num_m_blocks > 0) {
        const auto nb = static_cast<size_t>(ref.num_m_blocks);
        std::vector<int32_t> got_eids(nb);
        std::vector<int32_t> got_tile_eids(nb);
        std::vector<int32_t> got_tile_offs(nb);
        std::vector<int32_t> got_tile_cnts(nb);
        ASSERT_EQ(cudaMemcpy(got_eids.data(), ws.expert_ids, nb * sizeof(int32_t),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(got_tile_eids.data(), ws.d_tile_expert_ids, nb * sizeof(int32_t),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(got_tile_offs.data(), ws.d_tile_m_offsets, nb * sizeof(int32_t),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(got_tile_cnts.data(), ws.d_tile_m_counts, nb * sizeof(int32_t),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        EXPECT_EQ(got_eids, ref.tile_expert_ids);
        EXPECT_EQ(got_tile_eids, ref.tile_expert_ids);
        EXPECT_EQ(got_tile_offs, ref.tile_m_offsets);
        EXPECT_EQ(got_tile_cnts, ref.tile_m_counts);
    }

    if (!ref.small_expert_ids.empty()) {
        std::vector<int32_t> got_small_ids(ref.small_expert_ids.size());
        ASSERT_EQ(cudaMemcpy(got_small_ids.data(), ws.d_small_expert_ids,
                             got_small_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        EXPECT_EQ(got_small_ids, ref.small_expert_ids);
    }
    if (!ref.large_expert_ids.empty()) {
        std::vector<int32_t> got_large_ids(ref.large_expert_ids.size());
        ASSERT_EQ(cudaMemcpy(got_large_ids.data(), ws.d_large_expert_ids,
                             got_large_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        EXPECT_EQ(got_large_ids, ref.large_expert_ids);
    }

    if (got_cold != nullptr) {
        EXPECT_EQ(got_cold->num_cold_experts, ref.cold_worklist.num_cold_experts);
        EXPECT_EQ(got_cold->num_tokens, ref.cold_worklist.num_tokens);
        EXPECT_EQ(got_cold->reserved[0], 0U);
        EXPECT_EQ(got_cold->reserved[1], 0U);
        for (uint32_t c = 0U; c < ref.cold_worklist.num_cold_experts; ++c) {
            const CpuColdExpertEntry& g = got_cold->entries[c];
            const CpuColdExpertEntry& e = ref.cold_worklist.entries[c];
            EXPECT_EQ(g.expert_id, e.expert_id) << "cold entry " << c;
            EXPECT_EQ(g.token_count, e.token_count) << "cold entry " << c;
            EXPECT_EQ(g.reserved[0], 0U);
            EXPECT_EQ(g.reserved[1], 0U);
            EXPECT_EQ(g.reserved[2], 0U);
            EXPECT_EQ(g.pad[0], 0U);
            EXPECT_EQ(g.pad[1], 0U);
            for (int k = 0; k < kMoeMaxColdTokens; ++k) {
                EXPECT_EQ(g.token_ids[k], e.token_ids[k]) << "cold entry " << c << " k=" << k;
                EXPECT_EQ(g.weights[k], e.weights[k]) << "cold entry " << c << " k=" << k;
            }
        }
    }
}

TEST(MoeRouterGpuTest, PrenormScaleParityBothScaleDtypesAndScalarFallback) {
    ScopedStream stream;
    uint32_t rng = 0x11223344U;

    const std::array<int64_t, 3U> hidden_sizes = {2816LL, 4608LL, 70LL};
    constexpr int64_t kM = 5LL;

    for (const int64_t h : hidden_sizes) {
        std::vector<__nv_bfloat16> h_res(static_cast<size_t>(kM * h));
        std::vector<float> h_scale_f32(static_cast<size_t>(h));
        std::vector<__nv_bfloat16> h_scale_bf16(static_cast<size_t>(h));
        std::vector<double> ref_scale_f32(static_cast<size_t>(h));
        std::vector<double> ref_scale_bf16(static_cast<size_t>(h));

        for (auto& v : h_res) {
            v = __float2bfloat16_rn(rand_sym(rng, 1.5F));
        }
        for (int64_t c = 0LL; c < h; ++c) {
            const float s = rand_pos(rng, 0.5F, 1.5F);
            h_scale_f32[static_cast<size_t>(c)] = s;
            h_scale_bf16[static_cast<size_t>(c)] = __float2bfloat16_rn(s);
            ref_scale_f32[static_cast<size_t>(c)] = static_cast<double>(s);
            ref_scale_bf16[static_cast<size_t>(c)] =
                static_cast<double>(__bfloat162float(h_scale_bf16[static_cast<size_t>(c)]));
        }

        const DevBuf<__nv_bfloat16> d_res(h_res);
        const DevBuf<float> d_scale_f32(h_scale_f32);
        const DevBuf<__nv_bfloat16> d_scale_bf16(h_scale_bf16);
        DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(kM * h));

        for (const MoeScaleDtype dtype : {MoeScaleDtype::F32, MoeScaleDtype::BF16}) {
            d_out.fill_sentinel(kSentinelByte, stream.handle);
            const void* scale_ptr = (dtype == MoeScaleDtype::F32)
                                        ? static_cast<const void*>(d_scale_f32.ptr)
                                        : static_cast<const void*>(d_scale_bf16.ptr);
            ASSERT_EQ(moe_router_prenorm_scale_bf16(d_res.ptr, scale_ptr, dtype, d_out.ptr, kM, h,
                                                    kDefaultEps, stream.handle),
                      WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

            const std::vector<__nv_bfloat16> got = d_out.download();
            const std::vector<double> ref = ref_prenorm_scale_f64(
                h_res, (dtype == MoeScaleDtype::F32) ? ref_scale_f32 : ref_scale_bf16, kM, h,
                static_cast<double>(kDefaultEps));

            for (size_t i = 0U; i < ref.size(); ++i) {
                const double g = static_cast<double>(__bfloat162float(got[i]));
                const double tol = bf16_ulp(ref[i]) + 1.0e-5;
                EXPECT_LE(std::fabs(g - ref[i]), tol) << "h=" << h << " idx=" << i;
            }
        }
    }
}

TEST(MoeRouterGpuTest, TopkSoftmaxParityTieBreakingAndPolicies) {
    ScopedStream stream;
    uint32_t rng = 0x55667788U;

    struct Case {
        int64_t m;
        int32_t num_experts;
        int32_t top_k;
        MoeRouterPolicy policy;
        bool norm_topk_prob;
        bool with_expert_scale;
        MoeScaleDtype scale_dtype;
    };
    const std::array<Case, 5U> cases = {{
        {7LL, 128, 8, MoeRouterPolicy::PreNormScaledSoftmax, true, true, MoeScaleDtype::F32},
        {5LL, 128, 8, MoeRouterPolicy::PreNormScaledSoftmax, false, true, MoeScaleDtype::BF16},
        {9LL, 256, 8, MoeRouterPolicy::SoftmaxTopK, true, false, MoeScaleDtype::F32},
        {9LL, 256, 8, MoeRouterPolicy::SoftmaxTopK, false, false, MoeScaleDtype::F32},
        {3LL, 37, 5, MoeRouterPolicy::SoftmaxTopK, true, true, MoeScaleDtype::F32},
    }};

    for (const Case& tc : cases) {
        std::vector<float> h_logits_f32(static_cast<size_t>(tc.m * tc.num_experts));
        std::vector<__nv_bfloat16> h_logits_bf16(h_logits_f32.size());
        std::vector<double> ref_logits_f32(h_logits_f32.size());
        std::vector<double> ref_logits_bf16(h_logits_f32.size());

        for (int64_t r = 0LL; r < tc.m; ++r) {
            for (int32_t e = 0; e < tc.num_experts; ++e) {
                const size_t idx = (static_cast<size_t>(r) * static_cast<size_t>(tc.num_experts)) +
                                   static_cast<size_t>(e);
                // Distinct spacing avoids accidental BF16 tie swaps except in tie tests.
                const float v =
                    rand_sym(rng, 2.0F) + (0.04F * static_cast<float>(((e * 7) + r) % 19));
                h_logits_f32[idx] = v;
                h_logits_bf16[idx] = __float2bfloat16_rn(v);
                ref_logits_f32[idx] = static_cast<double>(v);
                ref_logits_bf16[idx] = static_cast<double>(__bfloat162float(h_logits_bf16[idx]));
            }
        }

        std::vector<float> h_escale_f32(static_cast<size_t>(tc.num_experts));
        std::vector<__nv_bfloat16> h_escale_bf16(static_cast<size_t>(tc.num_experts));
        std::vector<double> ref_escale(static_cast<size_t>(tc.num_experts));
        for (int32_t e = 0; e < tc.num_experts; ++e) {
            const float s = rand_pos(rng, 0.5F, 1.5F);
            h_escale_f32[static_cast<size_t>(e)] = s;
            h_escale_bf16[static_cast<size_t>(e)] = __float2bfloat16_rn(s);
            ref_escale[static_cast<size_t>(e)] =
                (tc.scale_dtype == MoeScaleDtype::F32)
                    ? static_cast<double>(s)
                    : static_cast<double>(__bfloat162float(h_escale_bf16[static_cast<size_t>(e)]));
        }

        const DevBuf<float> d_logits_f32(h_logits_f32);
        const DevBuf<__nv_bfloat16> d_logits_bf16(h_logits_bf16);
        const DevBuf<float> d_escale_f32(h_escale_f32);
        const DevBuf<__nv_bfloat16> d_escale_bf16(h_escale_bf16);
        DevBuf<int32_t> d_idx(static_cast<size_t>(tc.m * tc.top_k));
        DevBuf<float> d_w(static_cast<size_t>(tc.m * tc.top_k));

        const void* escale_ptr = nullptr;
        if (tc.with_expert_scale) {
            escale_ptr = (tc.scale_dtype == MoeScaleDtype::F32)
                             ? static_cast<const void*>(d_escale_f32.ptr)
                             : static_cast<const void*>(d_escale_bf16.ptr);
        }

        // Verify BF16 logits path.
        d_idx.fill_sentinel(kSentinelByte, stream.handle);
        d_w.fill_sentinel(kSentinelByte, stream.handle);
        ASSERT_EQ(moe_router_topk_softmax_f32(d_logits_bf16.ptr, escale_ptr, tc.scale_dtype,
                                              d_idx.ptr, d_w.ptr, tc.m, tc.num_experts, tc.top_k,
                                              tc.policy, tc.norm_topk_prob, stream.handle),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

        const TopkRefResult ref_bf16 =
            ref_topk_softmax_f64(ref_logits_bf16, tc.with_expert_scale ? &ref_escale : nullptr,
                                 tc.m, tc.num_experts, tc.top_k, tc.policy, tc.norm_topk_prob);
        EXPECT_EQ(d_idx.download(), ref_bf16.indices);
        const std::vector<float> got_w_bf16 = d_w.download();
        for (size_t i = 0U; i < ref_bf16.weights.size(); ++i) {
            EXPECT_NEAR(got_w_bf16[i], ref_bf16.weights[i], 1.0e-5F) << "bf16 i=" << i;
        }

        // Verify F32 logits path.
        d_idx.fill_sentinel(kSentinelByte, stream.handle);
        d_w.fill_sentinel(kSentinelByte, stream.handle);
        ASSERT_EQ(moe_router_topk_softmax_f32(d_logits_f32.ptr, escale_ptr, tc.scale_dtype,
                                              d_idx.ptr, d_w.ptr, tc.m, tc.num_experts, tc.top_k,
                                              tc.policy, tc.norm_topk_prob, stream.handle),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

        const TopkRefResult ref_f32 =
            ref_topk_softmax_f64(ref_logits_f32, tc.with_expert_scale ? &ref_escale : nullptr, tc.m,
                                 tc.num_experts, tc.top_k, tc.policy, tc.norm_topk_prob);
        EXPECT_EQ(d_idx.download(), ref_f32.indices);
        const std::vector<float> got_w_f32 = d_w.download();
        for (size_t i = 0U; i < ref_f32.weights.size(); ++i) {
            EXPECT_NEAR(got_w_f32[i], ref_f32.weights[i], 1.0e-5F) << "f32 i=" << i;
        }
    }

    // Explicit deterministic lowest-expert_id tie-breaking check (all equal + subset ties).
    constexpr int32_t kE = 256;
    constexpr int32_t kK = 8;
    std::vector<float> h_tie(2U * kE, -1.0F);
    // Row 0: all 256 experts equal -> must pick {0, 1, 2, 3, 4, 5, 6, 7}.
    std::fill_n(h_tie.begin(), kE, 0.5F);
    // Row 1: exact tie at {5, 31, 32, 63, 64, 127, 128, 200, 255} -> lowest 8 must win.
    const std::array<int32_t, 9U> tied_ids = {5, 31, 32, 63, 64, 127, 128, 200, 255};
    for (const int32_t id : tied_ids) {
        h_tie[kE + id] = 3.0F;
    }

    const DevBuf<float> d_tie(h_tie);
    DevBuf<int32_t> d_tie_idx(2U * kK);
    DevBuf<float> d_tie_w(2U * kK);
    d_tie_idx.fill_sentinel(kSentinelByte, stream.handle);
    d_tie_w.fill_sentinel(kSentinelByte, stream.handle);
    ASSERT_EQ(moe_router_topk_softmax_f32(d_tie.ptr, nullptr, MoeScaleDtype::F32, d_tie_idx.ptr,
                                          d_tie_w.ptr, 2LL, kE, kK, MoeRouterPolicy::SoftmaxTopK,
                                          true, stream.handle),
              WARP_OK);
    ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

    const std::vector<int32_t> got_tie_idx = d_tie_idx.download();
    const std::vector<int32_t> exp_tie_idx = {0, 1,  2,  3,  4,  5,   6,   7,
                                              5, 31, 32, 63, 64, 127, 128, 200};
    EXPECT_EQ(got_tie_idx, exp_tie_idx);
}

TEST(MoeRouterGpuTest, NonFiniteLogitsAndZeroEpsEdgeCases) {
    ASSERT_TRUE(CublasLtSession::shared().available());
    ScopedStream stream;
    uint32_t rng = 0x13572468U;

    auto bf16_from_bits = [](uint16_t bits) noexcept -> __nv_bfloat16 {
        __nv_bfloat16 v{};
        std::memcpy(static_cast<void*>(&v), &bits, sizeof(v));
        return v;
    };

    // Subtest A: eps == 0.0F with an all-zero residual row across cached (2816), vec (4608), and
    // scalar (70) prenorm kernels, plus full (E1) cuBLASLt + top-K with non-null per_expert_scale.
    for (const int64_t h : {2816LL, 4608LL, 70LL}) {
        constexpr int64_t kM = 2LL;
        std::vector<__nv_bfloat16> h_res(static_cast<size_t>(kM * h), __float2bfloat16_rn(0.0F));
        for (int64_t c = 0LL; c < h; ++c) {
            h_res[static_cast<size_t>(h + c)] = __float2bfloat16_rn(rand_sym(rng, 1.0F));
        }
        std::vector<float> h_rscale(static_cast<size_t>(h));
        std::vector<double> ref_rscale(static_cast<size_t>(h));
        for (int64_t c = 0LL; c < h; ++c) {
            const float s = rand_pos(rng, 0.5F, 1.5F);
            h_rscale[static_cast<size_t>(c)] = s;
            ref_rscale[static_cast<size_t>(c)] = static_cast<double>(s);
        }

        const DevBuf<__nv_bfloat16> d_res(h_res);
        const DevBuf<float> d_rscale(h_rscale);
        DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(kM * h));
        d_out.fill_sentinel(kSentinelByte, stream.handle);

        ASSERT_EQ(moe_router_prenorm_scale_bf16(d_res.ptr, d_rscale.ptr, MoeScaleDtype::F32,
                                                d_out.ptr, kM, h, 0.0F, stream.handle),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

        const std::vector<__nv_bfloat16> got = d_out.download();
        for (int64_t c = 0LL; c < h; ++c) {
            const float v = __bfloat162float(got[static_cast<size_t>(c)]);
            ASSERT_TRUE(std::isfinite(v)) << "zero row h=" << h << " c=" << c;
            EXPECT_EQ(v, 0.0F) << "zero row h=" << h << " c=" << c;
        }
        const std::vector<double> ref = ref_prenorm_scale_f64(h_res, ref_rscale, kM, h, 0.0);
        for (int64_t c = 0LL; c < h; ++c) {
            const size_t idx = static_cast<size_t>(h + c);
            const double g = static_cast<double>(__bfloat162float(got[idx]));
            ASSERT_TRUE(std::isfinite(g)) << "nonzero row h=" << h << " c=" << c;
            EXPECT_LE(std::fabs(g - ref[idx]), bf16_ulp(ref[idx]) + 1.0e-5);
        }
    }

    // End-to-end (E1) pipeline on eps == 0.0F all-zero row with exact-sized per_expert_scale_opt
    // (num_experts = 128 < 256 so any OOB read at index 256 trips memcheck).
    {
        constexpr int64_t kM = 2LL;
        constexpr int64_t kH = 2816LL;
        constexpr int32_t kE = 128;
        constexpr int32_t kK = 8;

        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(kM * kH), __float2bfloat16_rn(0.0F));
        for (int64_t c = 0LL; c < kH; ++c) {
            h_x[static_cast<size_t>(kH + c)] = __float2bfloat16_rn(rand_sym(rng, 1.0F));
        }
        const std::vector<__nv_bfloat16> h_proj = make_router_proj(kE, kH, rng);
        std::vector<float> h_rscale(static_cast<size_t>(kH), 1.0F);
        std::vector<float> h_escale(static_cast<size_t>(kE));
        for (float& s : h_escale) {
            s = rand_pos(rng, 0.5F, 1.5F);
        }

        const DevBuf<__nv_bfloat16> d_x(h_x);
        const DevBuf<__nv_bfloat16> d_proj(h_proj);
        const DevBuf<float> d_rscale(h_rscale);
        const DevBuf<float> d_escale(h_escale);
        DevBuf<__nv_bfloat16> d_normed(static_cast<size_t>(kM * kH));
        DevBuf<__nv_bfloat16> d_logits(static_cast<size_t>(kM * kE));
        DevBuf<int32_t> d_idx(static_cast<size_t>(kM * kK));
        DevBuf<float> d_w(static_cast<size_t>(kM * kK));
        d_normed.fill_sentinel(kSentinelByte, stream.handle);
        d_logits.fill_sentinel(kSentinelByte, stream.handle);
        d_idx.fill_sentinel(kSentinelByte, stream.handle);
        d_w.fill_sentinel(kSentinelByte, stream.handle);

        DevBuf<std::byte> d_lt_ws(kCublasLtWorkspaceBytes);
        CublasLtPipelineState pipeline;
        ASSERT_EQ(pipeline.init(CublasLtSession::shared(), d_lt_ws.ptr, d_lt_ws.bytes()), WARP_OK);
        CublasLtExecutor executor;
        const CublasLtAlgoKey key{
            .precision = CublasLtPrecision::BF16,
            .n = static_cast<uint64_t>(kE),
            .k = static_cast<uint64_t>(kH),
            .regime = CublasLtRegime::Decode,
            .output_dtype = CublasLtOutputDtype::BF16,
            .output_layout = CublasLtOutputLayout::RowMajor,
            .pointer_mode = CublasLtPointerMode::Host,
        };
        ASSERT_EQ(executor.prepare_one(pipeline, {.key = key, .weight_sample = d_proj.raw_bytes()},
                                       stream.handle),
                  WARP_OK);

        ASSERT_EQ(moe_router_prenorm_scale_bf16(d_x.ptr, d_rscale.ptr, MoeScaleDtype::F32,
                                                d_normed.ptr, kM, kH, 0.0F, stream.handle),
                  WARP_OK);
        const CublasLtOperands ops{
            .m = static_cast<uint64_t>(kM),
            .weight = d_proj.raw_bytes(),
            .activation = d_normed.raw_bytes(),
            .output = d_logits.raw_bytes(),
        };
        ASSERT_EQ(executor.execute(pipeline, key, ops, stream.handle), WARP_OK);
        ASSERT_EQ(moe_router_topk_softmax_f32(
                      d_logits.ptr, d_escale.ptr, MoeScaleDtype::F32, d_idx.ptr, d_w.ptr, kM, kE,
                      kK, MoeRouterPolicy::PreNormScaledSoftmax, true, stream.handle),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

        const std::vector<int32_t> got_idx = d_idx.download();
        const std::vector<float> got_w = d_w.download();
        for (int64_t r = 0LL; r < kM; ++r) {
            std::vector<bool> seen(static_cast<size_t>(kE), false);
            for (int32_t k = 0; k < kK; ++k) {
                const size_t pos = static_cast<size_t>((r * kK) + k);
                const int32_t eid = got_idx[pos];
                ASSERT_GE(eid, 0);
                ASSERT_LT(eid, kE);
                EXPECT_FALSE(seen[static_cast<size_t>(eid)]);
                seen[static_cast<size_t>(eid)] = true;
                ASSERT_TRUE(std::isfinite(got_w[pos]));
                EXPECT_GE(got_w[pos], 0.0F);
            }
        }
        for (int32_t k = 0; k < kK; ++k) {
            EXPECT_EQ(got_idx[static_cast<size_t>(k)], k);
            EXPECT_NEAR(got_w[static_cast<size_t>(k)],
                        (1.0F / static_cast<float>(kK)) * h_escale[static_cast<size_t>(k)],
                        1.0e-5F);
        }
    }

    // Subtest B: Adversarial NaN / +Inf / -Inf logits directly into moe_router_topk_softmax_f32
    // (both F32 and BF16 overloads, both renorm policies, both scale dtypes) with exact-sized
    // non-null per_expert_scale_opt (num_experts < kMoeMaxExperts so any index 256 trips memcheck).
    struct DegenerateCase {
        int32_t num_experts;
        int32_t top_k;
        bool renorm;
        MoeScaleDtype scale_dtype;
    };
    const std::array<DegenerateCase, 4U> cases = {{
        {37, 5, true, MoeScaleDtype::F32},
        {37, 5, false, MoeScaleDtype::BF16},
        {128, 8, true, MoeScaleDtype::BF16},
        {128, 8, false, MoeScaleDtype::F32},
    }};

    const float kNanF32 = std::numeric_limits<float>::quiet_NaN();
    const float kPosInfF32 = std::numeric_limits<float>::infinity();
    const float kNegInfF32 = -std::numeric_limits<float>::infinity();
    const __nv_bfloat16 kNanBf16 = bf16_from_bits(0x7FC0U);
    const __nv_bfloat16 kPosInfBf16 = bf16_from_bits(0x7F80U);
    const __nv_bfloat16 kNegInfBf16 = bf16_from_bits(0xFF80U);
    ASSERT_TRUE(std::isnan(__bfloat162float(kNanBf16)));
    ASSERT_TRUE(std::isinf(__bfloat162float(kPosInfBf16)) && __bfloat162float(kPosInfBf16) > 0.0F);
    ASSERT_TRUE(std::isinf(__bfloat162float(kNegInfBf16)) && __bfloat162float(kNegInfBf16) < 0.0F);

    for (const DegenerateCase& tc : cases) {
        constexpr int64_t kRows = 7LL;
        std::vector<float> h_f32(static_cast<size_t>(kRows * tc.num_experts), 0.0F);
        std::vector<__nv_bfloat16> h_bf16(h_f32.size(), __float2bfloat16_rn(0.0F));

        auto set_elem = [&](int64_t r, int32_t e, float vf, __nv_bfloat16 vb) {
            const size_t idx = (static_cast<size_t>(r) * static_cast<size_t>(tc.num_experts)) +
                               static_cast<size_t>(e);
            h_f32[idx] = vf;
            h_bf16[idx] = vb;
        };

        for (int32_t e = 0; e < tc.num_experts; ++e) {
            const float fin = rand_sym(rng, 1.5F);
            const __nv_bfloat16 fin_b = __float2bfloat16_rn(fin);
            set_elem(0LL, e, kNanF32, kNanBf16);       // Row 0: all NaN
            set_elem(1LL, e, kPosInfF32, kPosInfBf16); // Row 1: all +Inf
            set_elem(2LL, e, kNegInfF32, kNegInfBf16); // Row 2: all -Inf
            set_elem(3LL, e, fin, fin_b);              // Row 3: single +Inf + finite
            set_elem(4LL, e, fin, fin_b);              // Row 4: single NaN + finite
            if ((e % 4) == 0) {
                set_elem(5LL, e, kNanF32, kNanBf16);
            } else if ((e % 4) == 1) {
                set_elem(5LL, e, kPosInfF32, kPosInfBf16);
            } else if ((e % 4) == 2) {
                set_elem(5LL, e, kNegInfF32, kNegInfBf16);
            } else {
                set_elem(5LL, e, fin, fin_b);
            }
            set_elem(6LL, e, fin, fin_b); // Row 6: single -Inf + finite
        }
        set_elem(3LL, 13, kPosInfF32, kPosInfBf16);
        set_elem(4LL, 7, kNanF32, kNanBf16);
        set_elem(6LL, 5, kNegInfF32, kNegInfBf16);

        std::vector<float> h_escale_f32(static_cast<size_t>(tc.num_experts));
        std::vector<__nv_bfloat16> h_escale_bf16(static_cast<size_t>(tc.num_experts));
        std::vector<float> eff_escale(static_cast<size_t>(tc.num_experts));
        for (int32_t e = 0; e < tc.num_experts; ++e) {
            const float s = rand_pos(rng, 0.5F, 1.5F);
            h_escale_f32[static_cast<size_t>(e)] = s;
            h_escale_bf16[static_cast<size_t>(e)] = __float2bfloat16_rn(s);
            eff_escale[static_cast<size_t>(e)] =
                (tc.scale_dtype == MoeScaleDtype::F32)
                    ? s
                    : __bfloat162float(h_escale_bf16[static_cast<size_t>(e)]);
        }

        const DevBuf<float> d_f32(h_f32);
        const DevBuf<__nv_bfloat16> d_bf16(h_bf16);
        const DevBuf<float> d_escale_f32(h_escale_f32);
        const DevBuf<__nv_bfloat16> d_escale_bf16(h_escale_bf16);
        DevBuf<int32_t> d_idx(static_cast<size_t>(kRows * tc.top_k));
        DevBuf<float> d_w(static_cast<size_t>(kRows * tc.top_k));

        const void* escale_ptr = (tc.scale_dtype == MoeScaleDtype::F32)
                                     ? static_cast<const void*>(d_escale_f32.ptr)
                                     : static_cast<const void*>(d_escale_bf16.ptr);
        const MoeRouterPolicy policy = MoeRouterPolicy::SoftmaxTopK;

        auto verify_degenerate_outputs = [&](const char* tag) {
            const std::vector<int32_t> got_idx = d_idx.download();
            const std::vector<float> got_w = d_w.download();
            const float base_w = tc.renorm ? (1.0F / static_cast<float>(tc.top_k)) : 0.0F;
            for (int64_t r = 0LL; r < kRows; ++r) {
                std::vector<bool> seen(static_cast<size_t>(tc.num_experts), false);
                for (int32_t k = 0; k < tc.top_k; ++k) {
                    const size_t pos = static_cast<size_t>((r * tc.top_k) + k);
                    const int32_t eid = got_idx[pos];
                    ASSERT_GE(eid, 0) << tag << " r=" << r << " k=" << k;
                    ASSERT_LT(eid, tc.num_experts) << tag << " r=" << r << " k=" << k;
                    EXPECT_FALSE(seen[static_cast<size_t>(eid)]) << tag << " r=" << r << " k=" << k;
                    seen[static_cast<size_t>(eid)] = true;
                    ASSERT_TRUE(std::isfinite(got_w[pos])) << tag << " r=" << r << " k=" << k;
                    if (r < 6LL) {
                        EXPECT_EQ(eid, k) << tag << " r=" << r << " k=" << k;
                        EXPECT_NEAR(got_w[pos], base_w * eff_escale[static_cast<size_t>(k)],
                                    1.0e-5F)
                            << tag << " r=" << r << " k=" << k;
                    } else {
                        EXPECT_NE(eid, 5) << tag << " single -Inf expert must not be picked";
                        EXPECT_GT(got_w[pos], 0.0F) << tag << " r=" << r << " k=" << k;
                    }
                }
            }
        };

        d_idx.fill_sentinel(kSentinelByte, stream.handle);
        d_w.fill_sentinel(kSentinelByte, stream.handle);
        ASSERT_EQ(moe_router_topk_softmax_f32(d_f32.ptr, escale_ptr, tc.scale_dtype, d_idx.ptr,
                                              d_w.ptr, kRows, tc.num_experts, tc.top_k, policy,
                                              tc.renorm, stream.handle),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
        verify_degenerate_outputs("f32");

        d_idx.fill_sentinel(kSentinelByte, stream.handle);
        d_w.fill_sentinel(kSentinelByte, stream.handle);
        ASSERT_EQ(moe_router_topk_softmax_f32(d_bf16.ptr, escale_ptr, tc.scale_dtype, d_idx.ptr,
                                              d_w.ptr, kRows, tc.num_experts, tc.top_k, policy,
                                              tc.renorm, stream.handle),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
        verify_degenerate_outputs("bf16");
    }
}

TEST(MoeRouterGpuTest, CublasLtRouterPipelineParity) {
    ASSERT_TRUE(CublasLtSession::shared().available());
    ScopedStream stream;
    uint32_t rng = 0xCAFEBABEU;

    struct RouterSpec {
        int32_t num_experts;
        int64_t hidden_size;
        int32_t top_k;
        MoeRouterPolicy policy;
        bool norm_topk_prob;
        MoeScaleDtype scale_dtype;
    };

    const std::array<RouterSpec, 4U> specs = {{
        {128, 2816LL, 8, MoeRouterPolicy::PreNormScaledSoftmax, true, MoeScaleDtype::F32},
        {128, 2816LL, 8, MoeRouterPolicy::PreNormScaledSoftmax, true, MoeScaleDtype::BF16},
        {256, 2048LL, 8, MoeRouterPolicy::SoftmaxTopK, true, MoeScaleDtype::F32},
        {256, 2048LL, 8, MoeRouterPolicy::SoftmaxTopK, false, MoeScaleDtype::F32},
    }};

    DevBuf<std::byte> d_lt_ws(kCublasLtWorkspaceBytes);
    CublasLtPipelineState pipeline;
    ASSERT_EQ(pipeline.init(CublasLtSession::shared(), d_lt_ws.ptr, d_lt_ws.bytes()), WARP_OK);
    CublasLtExecutor executor;

    for (const RouterSpec& sp : specs) {
        constexpr int64_t kMaxM = 16LL;
        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(kMaxM * sp.hidden_size));
        for (auto& v : h_x) {
            v = __float2bfloat16_rn(rand_sym(rng, 1.25F));
        }
        const std::vector<__nv_bfloat16> h_proj =
            make_router_proj(sp.num_experts, sp.hidden_size, rng);

        std::vector<float> h_rscale_f32(static_cast<size_t>(sp.hidden_size));
        std::vector<__nv_bfloat16> h_rscale_bf16(static_cast<size_t>(sp.hidden_size));
        std::vector<double> ref_rscale(static_cast<size_t>(sp.hidden_size));
        for (int64_t c = 0LL; c < sp.hidden_size; ++c) {
            const float s = rand_pos(rng, 0.7F, 1.3F);
            h_rscale_f32[static_cast<size_t>(c)] = s;
            h_rscale_bf16[static_cast<size_t>(c)] = __float2bfloat16_rn(s);
            ref_rscale[static_cast<size_t>(c)] =
                (sp.scale_dtype == MoeScaleDtype::F32)
                    ? static_cast<double>(s)
                    : static_cast<double>(__bfloat162float(h_rscale_bf16[static_cast<size_t>(c)]));
        }

        std::vector<float> h_escale_f32(static_cast<size_t>(sp.num_experts));
        std::vector<__nv_bfloat16> h_escale_bf16(static_cast<size_t>(sp.num_experts));
        std::vector<double> ref_escale(static_cast<size_t>(sp.num_experts));
        for (int32_t e = 0; e < sp.num_experts; ++e) {
            const float s = rand_pos(rng, 0.6F, 1.4F);
            h_escale_f32[static_cast<size_t>(e)] = s;
            h_escale_bf16[static_cast<size_t>(e)] = __float2bfloat16_rn(s);
            ref_escale[static_cast<size_t>(e)] =
                (sp.scale_dtype == MoeScaleDtype::F32)
                    ? static_cast<double>(s)
                    : static_cast<double>(__bfloat162float(h_escale_bf16[static_cast<size_t>(e)]));
        }

        const DevBuf<__nv_bfloat16> d_x(h_x);
        const DevBuf<__nv_bfloat16> d_proj(h_proj);
        const DevBuf<float> d_rscale_f32(h_rscale_f32);
        const DevBuf<__nv_bfloat16> d_rscale_bf16(h_rscale_bf16);
        const DevBuf<float> d_escale_f32(h_escale_f32);
        const DevBuf<__nv_bfloat16> d_escale_bf16(h_escale_bf16);

        const bool is_prenorm = (sp.policy == MoeRouterPolicy::PreNormScaledSoftmax);
        const void* rscale_ptr = nullptr;
        const void* escale_ptr = nullptr;
        if (is_prenorm) {
            rscale_ptr = (sp.scale_dtype == MoeScaleDtype::F32)
                             ? static_cast<const void*>(d_rscale_f32.ptr)
                             : static_cast<const void*>(d_rscale_bf16.ptr);
            escale_ptr = (sp.scale_dtype == MoeScaleDtype::F32)
                             ? static_cast<const void*>(d_escale_f32.ptr)
                             : static_cast<const void*>(d_escale_bf16.ptr);
        }

        // Clean-room FP64 reference across all kMaxM rows.
        std::vector<double> x_effective;
        if (is_prenorm) {
            x_effective = ref_prenorm_scale_f64(h_x, ref_rscale, kMaxM, sp.hidden_size,
                                                static_cast<double>(kDefaultEps));
        } else {
            x_effective.resize(h_x.size());
            for (size_t i = 0U; i < h_x.size(); ++i) {
                x_effective[i] = static_cast<double>(__bfloat162float(h_x[i]));
            }
        }
        const std::vector<double> ref_logits =
            ref_matmul_f64(x_effective, h_proj, kMaxM, sp.num_experts, sp.hidden_size);

        const CublasLtAlgoKey key{
            .precision = CublasLtPrecision::BF16,
            .n = static_cast<uint64_t>(sp.num_experts),
            .k = static_cast<uint64_t>(sp.hidden_size),
            .regime = CublasLtRegime::Decode,
            .output_dtype = CublasLtOutputDtype::BF16,
            .output_layout = CublasLtOutputLayout::RowMajor,
            .pointer_mode = CublasLtPointerMode::Host,
        };
        ASSERT_EQ(executor.prepare_one(pipeline, {.key = key, .weight_sample = d_proj.raw_bytes()},
                                       stream.handle),
                  WARP_OK);

        for (const int64_t m : {1LL, 4LL, 8LL, 16LL}) {
            DevBuf<__nv_bfloat16> d_normed(static_cast<size_t>(m * sp.hidden_size));
            DevBuf<__nv_bfloat16> d_logits(static_cast<size_t>(m * sp.num_experts));
            DevBuf<int32_t> d_e1_idx(static_cast<size_t>(m * sp.top_k));
            DevBuf<float> d_e1_w(static_cast<size_t>(m * sp.top_k));
            d_normed.fill_sentinel(kSentinelByte, stream.handle);
            d_logits.fill_sentinel(kSentinelByte, stream.handle);
            d_e1_idx.fill_sentinel(kSentinelByte, stream.handle);
            d_e1_w.fill_sentinel(kSentinelByte, stream.handle);

            const std::byte* act_ptr = d_x.raw_bytes();
            if (is_prenorm) {
                ASSERT_EQ(moe_router_prenorm_scale_bf16(d_x.ptr, rscale_ptr, sp.scale_dtype,
                                                        d_normed.ptr, m, sp.hidden_size,
                                                        kDefaultEps, stream.handle),
                          WARP_OK);
                act_ptr = d_normed.raw_bytes();
            }
            const CublasLtOperands ops{
                .m = static_cast<uint64_t>(m),
                .weight = d_proj.raw_bytes(),
                .activation = act_ptr,
                .output = d_logits.raw_bytes(),
            };
            ASSERT_EQ(executor.execute(pipeline, key, ops, stream.handle), WARP_OK);
            ASSERT_EQ(moe_router_topk_softmax_f32(
                          d_logits.ptr, escale_ptr, sp.scale_dtype, d_e1_idx.ptr, d_e1_w.ptr, m,
                          sp.num_experts, sp.top_k, sp.policy, sp.norm_topk_prob, stream.handle),
                      WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

            // Verify (E1) cuBLASLt BF16 logits against clean-room FP64 GEMM reference.
            const std::vector<__nv_bfloat16> got_e1_logits = d_logits.download();
            std::vector<double> e1_logits_f64(got_e1_logits.size());
            for (size_t i = 0U; i < got_e1_logits.size(); ++i) {
                e1_logits_f64[i] = static_cast<double>(__bfloat162float(got_e1_logits[i]));
                const double tol = bf16_ulp(ref_logits[i]) + 2.5e-2;
                EXPECT_LE(std::fabs(e1_logits_f64[i] - ref_logits[i]), tol)
                    << "E1 logit E=" << sp.num_experts << " m=" << m << " i=" << i;
            }

            // Verify (E1) top-K indices & weights match FP64 softmax over the emitted logits.
            const TopkRefResult ref_e1 =
                ref_topk_softmax_f64(e1_logits_f64, is_prenorm ? &ref_escale : nullptr, m,
                                     sp.num_experts, sp.top_k, sp.policy, sp.norm_topk_prob);
            EXPECT_EQ(d_e1_idx.download(), ref_e1.indices) << "E=" << sp.num_experts << " m=" << m;
            const std::vector<float> e1_w = d_e1_w.download();
            for (size_t i = 0U; i < e1_w.size(); ++i) {
                EXPECT_NEAR(e1_w[i], ref_e1.weights[i], 1.0e-5F)
                    << "E1 weight E=" << sp.num_experts << " m=" << m << " i=" << i;
            }
        }
    }
}

TEST(MoeRouterGpuTest, AlignAndSplitAdversarialCasesAndOnlineCounters) {
    ScopedStream stream;
    ScopedPinnedWorklist pinned_wl;
    uint32_t rng = 0xDEADBEEFU;

    // Case A: Empty experts + Zipf skew across m_e_switch = 17 (M=128, E=128, top_k=8, block_m=64).
    {
        constexpr int64_t kM = 128LL;
        constexpr int32_t kE = 128;
        constexpr int32_t kK = 8;
        constexpr int64_t kSwitch = 17LL;
        constexpr int32_t kBlockM = 64;

        std::vector<int32_t> h_idx(static_cast<size_t>(kM * kK));
        std::vector<float> h_w(h_idx.size(), 0.125F);
        for (int64_t t = 0LL; t < kM; ++t) {
            // Concentrate slots 0..2 on hot experts {0, 1, 2, 3, 4} (>17 tokens), slots 3..7 on
            // sparse experts (<17 tokens), leaving experts >= 96 completely empty!
            h_idx[static_cast<size_t>(t * kK + 0)] = static_cast<int32_t>(t % 3LL);
            h_idx[static_cast<size_t>(t * kK + 1)] = 3 + static_cast<int32_t>(t % 2LL);
            h_idx[static_cast<size_t>(t * kK + 2)] = 5 + static_cast<int32_t>(t % 4LL);
            for (int32_t s = 3; s < kK; ++s) {
                h_idx[static_cast<size_t>(t * kK + s)] =
                    16 + static_cast<int32_t>((t * 5LL + s * 13LL) % 80LL);
            }
        }

        const MoeAlignScratchLayout lay = moe_align_scratch_layout(kM, kE, kK, kBlockM);
        ASSERT_GT(lay.total_bytes, 0U);
        const DevBuf<int32_t> d_idx(h_idx);
        DevBuf<uint32_t> d_online(static_cast<size_t>(kE));
        DevBuf<uint8_t> d_scratch(lay.total_bytes);
        ASSERT_EQ(cudaMemsetAsync(d_online.ptr, 0, d_online.bytes(), stream.handle), cudaSuccess);
        d_scratch.fill_sentinel(kSentinelByte, stream.handle);

        MoeAlignWorkspace ws{};
        ASSERT_EQ(moe_align_and_split(d_idx.ptr, nullptr, nullptr, d_online.ptr, kM, kE, kK,
                                      kSwitch, kBlockM, d_scratch.ptr, d_scratch.bytes(), nullptr,
                                      &ws, stream.handle),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

        const AlignRefResult ref =
            ref_align_and_split(h_idx, h_w, nullptr, kM, kE, kK, kSwitch, kBlockM, false);
        ASSERT_FALSE(ref.small_expert_ids.empty());
        ASSERT_FALSE(ref.large_expert_ids.empty());
        verify_align_output(ws, ref, kE, nullptr);
        EXPECT_EQ(d_online.download(), ref.online_counts);
    }

    // Case B: 1-expert saturation (M=150, top_k=1, block_m=64 -> 3 tiles: 64, 64, 22).
    {
        constexpr int64_t kM = 150LL;
        constexpr int32_t kE = 128;
        constexpr int32_t kK = 1;
        constexpr int32_t kBlockM = 64;

        std::vector<int32_t> h_idx(static_cast<size_t>(kM), 42);
        std::vector<float> h_w(static_cast<size_t>(kM), 1.0F);
        const MoeAlignScratchLayout lay = moe_align_scratch_layout(kM, kE, kK, kBlockM);
        const DevBuf<int32_t> d_idx(h_idx);
        DevBuf<uint8_t> d_scratch(lay.total_bytes);
        d_scratch.fill_sentinel(kSentinelByte, stream.handle);

        MoeAlignWorkspace ws{};
        ASSERT_EQ(moe_align_and_split(d_idx.ptr, nullptr, nullptr, nullptr, kM, kE, kK, 17LL,
                                      kBlockM, d_scratch.ptr, d_scratch.bytes(), nullptr, &ws,
                                      stream.handle),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

        const AlignRefResult ref =
            ref_align_and_split(h_idx, h_w, nullptr, kM, kE, kK, 17LL, kBlockM, false);
        EXPECT_EQ(ref.num_m_blocks, 3);
        EXPECT_EQ(ref.tile_m_counts, (std::vector<int32_t>{64, 64, 22}));
        verify_align_output(ws, ref, kE, nullptr);
    }

    // Case C: 0/8 hot experts (all routed experts parked cold -> 0 GPU blocks, full CpuColdWorklist
    // + online counters incremented for cold experts!).
    {
        constexpr int64_t kM = 4LL;
        constexpr int32_t kE = 128;
        constexpr int32_t kK = 8;
        constexpr int32_t kBlockM = 64;

        std::vector<int32_t> h_slot(kE, kMoeColdSlot);
        // Mark unchosen experts 100..127 resident; all routed experts come from 0..31 (all cold).
        for (int32_t e = 100; e < kE; ++e) {
            h_slot[static_cast<size_t>(e)] = e - 100;
        }
        std::vector<int32_t> h_idx(static_cast<size_t>(kM * kK));
        std::vector<float> h_w(h_idx.size());
        for (int64_t t = 0LL; t < kM; ++t) {
            for (int32_t s = 0; s < kK; ++s) {
                h_idx[static_cast<size_t>((t * kK) + s)] =
                    static_cast<int32_t>(((t * 3LL) + (s * 4LL)) % 32LL);
                h_w[static_cast<size_t>(t * kK + s)] = rand_pos(rng, 0.05F, 0.25F);
            }
        }

        const MoeAlignScratchLayout lay = moe_align_scratch_layout(kM, kE, kK, kBlockM);
        const DevBuf<int32_t> d_idx(h_idx);
        const DevBuf<float> d_w(h_w);
        const DevBuf<int32_t> d_slot(h_slot);
        DevBuf<uint32_t> d_online(kE);
        DevBuf<uint8_t> d_scratch(lay.total_bytes);
        ASSERT_EQ(cudaMemsetAsync(d_online.ptr, 0, d_online.bytes(), stream.handle), cudaSuccess);
        d_scratch.fill_sentinel(kSentinelByte, stream.handle);
        pinned_wl.fill_sentinel();

        MoeAlignWorkspace ws{};
        ASSERT_EQ(moe_align_and_split(d_idx.ptr, d_w.ptr, d_slot.ptr, d_online.ptr, kM, kE, kK,
                                      17LL, kBlockM, d_scratch.ptr, d_scratch.bytes(),
                                      pinned_wl.ptr, &ws, stream.handle),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

        const AlignRefResult ref =
            ref_align_and_split(h_idx, h_w, &h_slot, kM, kE, kK, 17LL, kBlockM, true);
        EXPECT_EQ(ref.num_m_blocks, 0);
        EXPECT_GT(ref.cold_worklist.num_cold_experts, 0U);
        verify_align_output(ws, ref, kE, pinned_wl.ptr);
        EXPECT_EQ(d_online.download(), ref.online_counts);
    }

    // Case D: Mixed hot/cold + CpuColdWorklist across ALL NT = 1..8 + cumulative online counters.
    {
        constexpr int32_t kE = 256;
        constexpr int32_t kK = 8;
        constexpr int32_t kBlockM = 64;

        std::vector<int32_t> h_slot(kE, kMoeColdSlot);
        for (int32_t e = 0; e < kE; ++e) {
            if ((e % 3) != 0) {
                h_slot[static_cast<size_t>(e)] = e;
            }
        }
        const DevBuf<int32_t> d_slot(h_slot);
        DevBuf<uint32_t> d_online(kE);
        ASSERT_EQ(cudaMemsetAsync(d_online.ptr, 0, d_online.bytes(), stream.handle), cudaSuccess);
        std::vector<uint32_t> expected_cum_online(kE, 0U);

        for (int64_t nt = 1LL; nt <= 8LL; ++nt) {
            std::vector<int32_t> h_idx(static_cast<size_t>(nt * kK));
            std::vector<float> h_w(h_idx.size());
            for (int64_t t = 0LL; t < nt; ++t) {
                // Guarantee distinct top_k experts per token with deliberate cross-token cold
                // sharing (experts 0, 3, 6 hit by multiple tokens) and mixed hot/cold hits.
                for (int32_t s = 0; s < kK; ++s) {
                    const int32_t e =
                        (s < 3) ? (s * 3) : static_cast<int32_t>((12 + (t * 5) + (s * 7)) % kE);
                    h_idx[static_cast<size_t>(t * kK + s)] = e;
                    h_w[static_cast<size_t>(t * kK + s)] = rand_pos(rng, 0.02F, 0.4F);
                }
            }

            const MoeAlignScratchLayout lay = moe_align_scratch_layout(nt, kE, kK, kBlockM);
            const DevBuf<int32_t> d_idx(h_idx);
            const DevBuf<float> d_w(h_w);
            DevBuf<uint8_t> d_scratch(lay.total_bytes);
            d_scratch.fill_sentinel(kSentinelByte, stream.handle);
            pinned_wl.fill_sentinel();

            MoeAlignWorkspace ws{};
            ASSERT_EQ(moe_align_and_split(d_idx.ptr, d_w.ptr, d_slot.ptr, d_online.ptr, nt, kE, kK,
                                          17LL, kBlockM, d_scratch.ptr, d_scratch.bytes(),
                                          pinned_wl.ptr, &ws, stream.handle),
                      WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

            const AlignRefResult ref =
                ref_align_and_split(h_idx, h_w, &h_slot, nt, kE, kK, 17LL, kBlockM, true);
            verify_align_output(ws, ref, kE, pinned_wl.ptr);

            for (int32_t e = 0; e < kE; ++e) {
                expected_cum_online[static_cast<size_t>(e)] +=
                    ref.online_counts[static_cast<size_t>(e)];
            }
            EXPECT_EQ(d_online.download(), expected_cum_online) << "NT=" << nt;
        }
    }

    // Case E: d_expert_ptrs residency predicate with d_expert_slot == nullptr (and precedence over
    // conflicting d_expert_slot).
    {
        constexpr int64_t kM = 4LL;
        constexpr int32_t kE = 128;
        constexpr int32_t kK = 8;
        constexpr int32_t kBlockM = 64;

        std::vector<const void*> h_ptrs(kE, nullptr);
        std::vector<int32_t> h_expected_slot(kE, kMoeColdSlot);
        std::vector<int32_t> h_conflicting_slot(kE, 0); // Marks every expert hot; must be ignored.
        for (int32_t e = 0; e < kE; ++e) {
            if ((e % 2) == 0) {
                h_ptrs[static_cast<size_t>(e)] =
                    reinterpret_cast<const void*>(static_cast<uintptr_t>((e + 1) * 256));
                h_expected_slot[static_cast<size_t>(e)] = e;
            }
        }

        std::vector<int32_t> h_idx(static_cast<size_t>(kM * kK));
        std::vector<float> h_w(h_idx.size());
        for (int64_t t = 0LL; t < kM; ++t) {
            for (int32_t s = 0; s < kK; ++s) {
                // Token 3 picks strictly odd (cold) experts; tokens 0..2 pick mixed even/odd.
                const int32_t e =
                    (t == 3LL) ? ((s * 2) + 1) : static_cast<int32_t>(((t * 7LL) + (s * 5LL)) % kE);
                h_idx[static_cast<size_t>((t * kK) + s)] = e;
                h_w[static_cast<size_t>((t * kK) + s)] = rand_pos(rng, 0.05F, 0.35F);
            }
        }

        const MoeAlignScratchLayout lay = moe_align_scratch_layout(kM, kE, kK, kBlockM);
        const DevBuf<int32_t> d_idx(h_idx);
        const DevBuf<float> d_w(h_w);
        const DevBuf<const void*> d_ptrs(h_ptrs);
        const DevBuf<int32_t> d_conflict_slot(h_conflicting_slot);
        DevBuf<uint32_t> d_online(kE);
        DevBuf<uint8_t> d_scratch(lay.total_bytes);

        const AlignRefResult ref =
            ref_align_and_split(h_idx, h_w, &h_expected_slot, kM, kE, kK, 17LL, kBlockM, true);
        ASSERT_GT(ref.cold_worklist.num_cold_experts, 0U);

        const std::array<const int32_t*, 2U> slot_args = {nullptr, d_conflict_slot.ptr};
        for (const int32_t* slot_arg : slot_args) {
            ASSERT_EQ(cudaMemsetAsync(d_online.ptr, 0, d_online.bytes(), stream.handle),
                      cudaSuccess);
            d_scratch.fill_sentinel(kSentinelByte, stream.handle);
            pinned_wl.fill_sentinel();

            MoeAlignWorkspace ws{};
            ASSERT_EQ(moe_align_and_split(d_idx.ptr, d_w.ptr, slot_arg, d_ptrs.ptr, d_online.ptr,
                                          kM, kE, kK, 17LL, kBlockM, d_scratch.ptr,
                                          d_scratch.bytes(), pinned_wl.ptr, &ws, stream.handle),
                      WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

            verify_align_output(ws, ref, kE, pinned_wl.ptr);
            EXPECT_EQ(d_online.download(), ref.online_counts);
        }
    }
}

TEST(MoeRouterGpuTest, CudaGraphCaptureAndReplayZeroD2H) {
    ASSERT_TRUE(CublasLtSession::shared().available());
    ScopedStream stream;
    uint32_t rng = 0x2468ACE0U;

    constexpr int64_t kM = 8LL;
    constexpr int64_t kH = 2816LL;
    constexpr int32_t kE = 128;
    constexpr int32_t kK = 8;
    constexpr int32_t kBlockM = 64;

    const std::vector<__nv_bfloat16> h_proj = make_router_proj(kE, kH, rng);
    std::vector<float> h_rscale(static_cast<size_t>(kH));
    std::vector<float> h_escale(static_cast<size_t>(kE));
    for (float& v : h_rscale) {
        v = rand_pos(rng, 0.8F, 1.2F);
    }
    for (float& v : h_escale) {
        v = rand_pos(rng, 0.7F, 1.3F);
    }

    auto make_x = [&](uint32_t& s) {
        std::vector<__nv_bfloat16> x(static_cast<size_t>(kM * kH));
        for (auto& v : x) {
            v = __float2bfloat16_rn(rand_sym(s, 1.2F));
        }
        return x;
    };
    const std::vector<__nv_bfloat16> h_x_capture = make_x(rng);
    const std::vector<__nv_bfloat16> h_x_replay = make_x(rng);

    DevBuf<__nv_bfloat16> d_x(h_x_capture);
    const DevBuf<__nv_bfloat16> d_proj(h_proj);
    const DevBuf<float> d_rscale(h_rscale);
    const DevBuf<float> d_escale(h_escale);

    DevBuf<std::byte> d_lt_ws(kCublasLtWorkspaceBytes);
    CublasLtPipelineState pipeline;
    ASSERT_EQ(pipeline.init(CublasLtSession::shared(), d_lt_ws.ptr, d_lt_ws.bytes()), WARP_OK);
    CublasLtExecutor executor;
    const CublasLtAlgoKey key{
        .precision = CublasLtPrecision::BF16,
        .n = static_cast<uint64_t>(kE),
        .k = static_cast<uint64_t>(kH),
        .regime = CublasLtRegime::Decode,
        .output_dtype = CublasLtOutputDtype::BF16,
        .output_layout = CublasLtOutputLayout::RowMajor,
        .pointer_mode = CublasLtPointerMode::Host,
    };
    ASSERT_EQ(executor.prepare_one(pipeline, {.key = key, .weight_sample = d_proj.raw_bytes()},
                                   stream.handle),
              WARP_OK);

    const MoeAlignScratchLayout align_lay = moe_align_scratch_layout(kM, kE, kK, kBlockM);
    DevBuf<__nv_bfloat16> d_normed(static_cast<size_t>(kM * kH));
    DevBuf<__nv_bfloat16> d_logits(static_cast<size_t>(kM * kE));
    DevBuf<int32_t> d_idx(static_cast<size_t>(kM * kK));
    DevBuf<float> d_w(static_cast<size_t>(kM * kK));
    DevBuf<uint8_t> d_align_scratch(align_lay.total_bytes);

    auto run_chain = [&]() {
        const PdlScope pdl;
        ASSERT_EQ(moe_router_prenorm_scale_bf16(d_x.ptr, d_rscale.ptr, MoeScaleDtype::F32,
                                                d_normed.ptr, kM, kH, kDefaultEps, stream.handle),
                  WARP_OK);
        const CublasLtOperands ops{
            .m = static_cast<uint64_t>(kM),
            .weight = d_proj.raw_bytes(),
            .activation = d_normed.raw_bytes(),
            .output = d_logits.raw_bytes(),
        };
        ASSERT_EQ(executor.execute(pipeline, key, ops, stream.handle), WARP_OK);
        ASSERT_EQ(moe_router_topk_softmax_f32(
                      d_logits.ptr, d_escale.ptr, MoeScaleDtype::F32, d_idx.ptr, d_w.ptr, kM, kE,
                      kK, MoeRouterPolicy::PreNormScaledSoftmax, true, stream.handle),
                  WARP_OK);
        ASSERT_EQ(moe_align_and_split(d_idx.ptr, d_w.ptr, nullptr, nullptr, kM, kE, kK, 17LL,
                                      kBlockM, d_align_scratch.ptr, d_align_scratch.bytes(),
                                      nullptr, nullptr, stream.handle),
                  WARP_OK);
    };

    d_x.upload(h_x_capture);
    ScopedGraph graph;
    ScopedGraphExec exec;
    ASSERT_EQ(cudaStreamBeginCapture(stream.handle, cudaStreamCaptureModeThreadLocal), cudaSuccess);
    run_chain();
    ASSERT_EQ(cudaStreamEndCapture(stream.handle, &graph.handle), cudaSuccess);
    ASSERT_EQ(cudaGraphInstantiate(&exec.handle, graph.handle, 0ULL), cudaSuccess);

    // Upload fresh tokens, sentinel pre-fill outputs, replay graph, and compare vs eager.
    d_x.upload(h_x_replay);
    d_normed.fill_sentinel(kSentinelByte, stream.handle);
    d_logits.fill_sentinel(kSentinelByte, stream.handle);
    d_idx.fill_sentinel(kSentinelByte, stream.handle);
    d_w.fill_sentinel(kSentinelByte, stream.handle);
    d_align_scratch.fill_sentinel(kSentinelByte, stream.handle);
    ASSERT_EQ(cudaGraphLaunch(exec.handle, stream.handle), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

    const std::vector<int32_t> graph_idx = d_idx.download();
    const std::vector<float> graph_w = d_w.download();
    const std::vector<uint8_t> graph_scratch = d_align_scratch.download();

    d_normed.fill_sentinel(kSentinelByte, stream.handle);
    d_logits.fill_sentinel(kSentinelByte, stream.handle);
    d_idx.fill_sentinel(kSentinelByte, stream.handle);
    d_w.fill_sentinel(kSentinelByte, stream.handle);
    d_align_scratch.fill_sentinel(kSentinelByte, stream.handle);
    run_chain();
    ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

    EXPECT_EQ(graph_idx, d_idx.download());
    EXPECT_EQ(graph_w, d_w.download());
    EXPECT_EQ(graph_scratch, d_align_scratch.download());
}

TEST(MoeRouterGpuTest, NegativeArgsReturnInvalidArg) {
    ScopedStream stream;
    ScopedPinnedWorklist pinned_wl;

    constexpr int64_t kColdOverflowM = static_cast<int64_t>(kMoeMaxColdTokens) + 1LL;
    DevBuf<__nv_bfloat16> d_x(16U * 128U);
    DevBuf<float> d_scale(128U);
    DevBuf<int32_t> d_idx(static_cast<size_t>(kColdOverflowM) * 8U);
    DevBuf<float> d_w(static_cast<size_t>(kColdOverflowM) * 8U);
    const MoeAlignScratchLayout lay = moe_align_scratch_layout(8LL, 128, 8, 64);
    const MoeAlignScratchLayout lay_overflow = moe_align_scratch_layout(kColdOverflowM, 128, 8, 64);
    DevBuf<uint8_t> d_scratch(std::max(lay.total_bytes, lay_overflow.total_bytes));

    // Pre-norm invalid args.
    EXPECT_EQ(moe_router_prenorm_scale_bf16(nullptr, d_scale.ptr, MoeScaleDtype::F32, d_x.ptr, 4LL,
                                            128LL, kDefaultEps, stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(moe_router_prenorm_scale_bf16(d_x.ptr, nullptr, MoeScaleDtype::F32, d_x.ptr, 4LL,
                                            128LL, kDefaultEps, stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(moe_router_prenorm_scale_bf16(d_x.ptr, d_scale.ptr, MoeScaleDtype::F32, d_x.ptr, 4LL,
                                            128LL, -1.0F, stream.handle),
              WARP_ERR_INVALID_ARG);

    // Top-K softmax invalid args.
    EXPECT_EQ(moe_router_topk_softmax_f32(d_x.ptr, nullptr, MoeScaleDtype::F32, d_idx.ptr, d_w.ptr,
                                          4LL, kMoeMaxExperts + 1, 8, MoeRouterPolicy::SoftmaxTopK,
                                          true, stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(moe_router_topk_softmax_f32(d_x.ptr, nullptr, MoeScaleDtype::F32, d_idx.ptr, d_w.ptr,
                                          4LL, 8, 9, MoeRouterPolicy::SoftmaxTopK, true,
                                          stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(moe_router_topk_softmax_f32(d_x.ptr, nullptr, MoeScaleDtype::F32, d_idx.ptr, d_w.ptr,
                                          4LL, 16, 4, static_cast<MoeRouterPolicy>(99U), true,
                                          stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(moe_router_topk_softmax_f32(d_scale.ptr, nullptr, MoeScaleDtype::F32, d_idx.ptr,
                                          d_w.ptr, 4LL, 16, 4, static_cast<MoeRouterPolicy>(99U),
                                          true, stream.handle),
              WARP_ERR_INVALID_ARG);

    // Align invalid args (cold worklist with m=17 > 16, null weights, small/unaligned scratch,
    // misaligned d_expert_ptrs).
    EXPECT_EQ(moe_align_and_split(d_idx.ptr, d_w.ptr, nullptr, nullptr, kColdOverflowM, 128, 8,
                                  17LL, 64, d_scratch.ptr, d_scratch.bytes(), pinned_wl.ptr,
                                  nullptr, stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(moe_align_and_split(d_idx.ptr, nullptr, nullptr, nullptr, 4LL, 128, 8, 17LL, 64,
                                  d_scratch.ptr, d_scratch.bytes(), pinned_wl.ptr, nullptr,
                                  stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(moe_align_and_split(d_idx.ptr, d_w.ptr, nullptr, nullptr, 8LL, 128, 8, 17LL, 64,
                                  d_scratch.ptr, lay.total_bytes - 1U, nullptr, nullptr,
                                  stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(moe_align_and_split(d_idx.ptr, d_w.ptr, nullptr, nullptr, 8LL, 128, 8, 17LL, 64,
                                  d_scratch.ptr + 16U, lay.total_bytes - 16U, nullptr, nullptr,
                                  stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(moe_align_and_split(d_idx.ptr, d_w.ptr, nullptr, nullptr, 8LL, 128, 8, 0LL, 64,
                                  d_scratch.ptr, d_scratch.bytes(), nullptr, nullptr,
                                  stream.handle),
              WARP_ERR_INVALID_ARG);
    const auto* misaligned_ptrs = reinterpret_cast<const void* const*>(d_scratch.ptr + 1U);
    EXPECT_EQ(moe_align_and_split(d_idx.ptr, d_w.ptr, nullptr, misaligned_ptrs, nullptr, 8LL, 128,
                                  8, 17LL, 64, d_scratch.ptr, d_scratch.bytes(), nullptr, nullptr,
                                  stream.handle),
              WARP_ERR_INVALID_ARG);
}

TEST(MoeRouterGpuTest, RouterAndAlignL2FlushTiming) {
    ASSERT_TRUE(CublasLtSession::shared().available());
    ScopedStream stream;
    ScopedEvent ev_start;
    ScopedEvent ev_stop;

    int l2_bytes = 0;
    ASSERT_EQ(cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, 0), cudaSuccess);
    L2Flush l2_flush(static_cast<uint64_t>(l2_bytes));
    ASSERT_TRUE(l2_flush.valid());

    DevBuf<std::byte> d_lt_ws(kCublasLtWorkspaceBytes);
    CublasLtPipelineState pipeline;
    ASSERT_EQ(pipeline.init(CublasLtSession::shared(), d_lt_ws.ptr, d_lt_ws.bytes()), WARP_OK);
    CublasLtExecutor executor;

    struct RouterTimingGeometry {
        const char* label;
        int32_t num_experts;
        int64_t hidden_size;
        int32_t top_k;
        MoeRouterPolicy policy;
    };
    const std::array<RouterTimingGeometry, 2U> geoms = {{
        {"128x2816 PreNormScaledSoftmax", 128, 2816LL, 8, MoeRouterPolicy::PreNormScaledSoftmax},
        {"256x2048 SoftmaxTopK", 256, 2048LL, 8, MoeRouterPolicy::SoftmaxTopK},
    }};
    constexpr std::array<int64_t, 5U> kMValues = {1LL, 2LL, 4LL, 8LL, 16LL};
    constexpr int kWarmup = 10;
    constexpr int kIters = 40;
    constexpr int32_t kBlockM = 64;

    uint32_t rng = 0x778899AAU;

    for (const RouterTimingGeometry& g : geoms) {
        const bool is_prenorm = (g.policy == MoeRouterPolicy::PreNormScaledSoftmax);
        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(16LL * g.hidden_size));
        for (auto& v : h_x) {
            v = __float2bfloat16_rn(rand_sym(rng, 1.0F));
        }
        const std::vector<__nv_bfloat16> h_proj =
            make_router_proj(g.num_experts, g.hidden_size, rng);
        std::vector<float> h_rscale(static_cast<size_t>(g.hidden_size), 1.0F);
        std::vector<float> h_escale(static_cast<size_t>(g.num_experts), 1.0F);

        const DevBuf<__nv_bfloat16> d_x(h_x);
        const DevBuf<__nv_bfloat16> d_proj(h_proj);
        const DevBuf<float> d_rscale(h_rscale);
        const DevBuf<float> d_escale(h_escale);
        DevBuf<__nv_bfloat16> d_normed(static_cast<size_t>(16LL * g.hidden_size));
        DevBuf<__nv_bfloat16> d_logits(static_cast<size_t>(16LL * g.num_experts));
        DevBuf<int32_t> d_idx(static_cast<size_t>(16LL * g.top_k));
        DevBuf<float> d_w(static_cast<size_t>(16LL * g.top_k));

        const MoeAlignScratchLayout max_align =
            moe_align_scratch_layout(16LL, g.num_experts, g.top_k, kBlockM);
        DevBuf<uint8_t> d_align_scratch(max_align.total_bytes);

        const CublasLtAlgoKey key{
            .precision = CublasLtPrecision::BF16,
            .n = static_cast<uint64_t>(g.num_experts),
            .k = static_cast<uint64_t>(g.hidden_size),
            .regime = CublasLtRegime::Decode,
            .output_dtype = CublasLtOutputDtype::BF16,
            .output_layout = CublasLtOutputLayout::RowMajor,
            .pointer_mode = CublasLtPointerMode::Host,
        };
        ASSERT_EQ(executor.prepare_one(pipeline, {.key = key, .weight_sample = d_proj.raw_bytes()},
                                       stream.handle),
                  WARP_OK);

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

        std::printf("\n[Router E1 cuBLASLt] %s (L2Flush=%zu MiB)\n", g.label,
                    l2_flush.bytes() / (1024U * 1024U));
        std::printf("  M  | E1_router(us) | E1+align(us)\n");

        for (const int64_t m : kMValues) {
            const void* rscale_ptr = is_prenorm ? static_cast<const void*>(d_rscale.ptr) : nullptr;
            const void* escale_ptr = is_prenorm ? static_cast<const void*>(d_escale.ptr) : nullptr;

            auto run_e1_router = [&]() {
                const PdlScope pdl;
                const std::byte* act_ptr = d_x.raw_bytes();
                if (is_prenorm) {
                    EXPECT_EQ(moe_router_prenorm_scale_bf16(d_x.ptr, rscale_ptr, MoeScaleDtype::F32,
                                                            d_normed.ptr, m, g.hidden_size,
                                                            kDefaultEps, stream.handle),
                              WARP_OK);
                    act_ptr = d_normed.raw_bytes();
                }
                const CublasLtOperands ops{
                    .m = static_cast<uint64_t>(m),
                    .weight = d_proj.raw_bytes(),
                    .activation = act_ptr,
                    .output = d_logits.raw_bytes(),
                };
                EXPECT_EQ(executor.execute(pipeline, key, ops, stream.handle), WARP_OK);
                EXPECT_EQ(moe_router_topk_softmax_f32(d_logits.ptr, escale_ptr, MoeScaleDtype::F32,
                                                      d_idx.ptr, d_w.ptr, m, g.num_experts, g.top_k,
                                                      g.policy, true, stream.handle),
                          WARP_OK);
            };

            auto run_e1_full = [&]() {
                const PdlScope pdl;
                const std::byte* act_ptr = d_x.raw_bytes();
                if (is_prenorm) {
                    EXPECT_EQ(moe_router_prenorm_scale_bf16(d_x.ptr, rscale_ptr, MoeScaleDtype::F32,
                                                            d_normed.ptr, m, g.hidden_size,
                                                            kDefaultEps, stream.handle),
                              WARP_OK);
                    act_ptr = d_normed.raw_bytes();
                }
                const CublasLtOperands ops{
                    .m = static_cast<uint64_t>(m),
                    .weight = d_proj.raw_bytes(),
                    .activation = act_ptr,
                    .output = d_logits.raw_bytes(),
                };
                EXPECT_EQ(executor.execute(pipeline, key, ops, stream.handle), WARP_OK);
                EXPECT_EQ(moe_router_topk_softmax_f32(d_logits.ptr, escale_ptr, MoeScaleDtype::F32,
                                                      d_idx.ptr, d_w.ptr, m, g.num_experts, g.top_k,
                                                      g.policy, true, stream.handle),
                          WARP_OK);
                EXPECT_EQ(moe_align_and_split(d_idx.ptr, d_w.ptr, nullptr, nullptr, m,
                                              g.num_experts, g.top_k, 17LL, kBlockM,
                                              d_align_scratch.ptr, d_align_scratch.bytes(), nullptr,
                                              nullptr, stream.handle),
                          WARP_OK);
            };

            const double e1_router_us = measure_median_us(run_e1_router);
            const double e1_full_us = measure_median_us(run_e1_full);

            std::printf(" %2lld | %13.2f | %12.2f\n", static_cast<long long>(m), e1_router_us,
                        e1_full_us);

            EXPECT_GT(e1_router_us, 0.0);
            EXPECT_GT(e1_full_us, 0.0);
        }
    }
}

TEST(MoeRouterGpuTest, PrenormScaleF32AndRouterForwardF32OrPrecomputed) {
    ASSERT_TRUE(CublasLtSession::shared().available());
    ScopedStream stream;
    uint32_t rng = 0x1602F320U;

    auto ref_prenorm_f32_f64 = [](const std::vector<float>& x_f32,
                                  const std::vector<double>& router_scale, int64_t m, int64_t h,
                                  double eps) -> std::vector<double> {
        std::vector<double> out(static_cast<size_t>(m * h), 0.0);
        const double inv_sqrt_h = 1.0 / std::sqrt(static_cast<double>(h));
        for (int64_t r = 0LL; r < m; ++r) {
            double ss = 0.0;
            for (int64_t c = 0LL; c < h; ++c) {
                const double v = static_cast<double>(x_f32[static_cast<size_t>((r * h) + c)]);
                ss += v * v;
            }
            const double mean_sq = (ss / static_cast<double>(h)) + eps;
            const double inv_rms = (mean_sq > 0.0) ? (1.0 / std::sqrt(mean_sq)) : 0.0;
            for (int64_t c = 0LL; c < h; ++c) {
                const size_t idx = static_cast<size_t>((r * h) + c);
                out[idx] = (static_cast<double>(x_f32[idx]) * inv_rms) *
                           router_scale[static_cast<size_t>(c)] * inv_sqrt_h;
            }
        }
        return out;
    };

    // Subtest A: moe_router_prenorm_scale_f32 across cached (2816), vec (4608), and scalar (70),
    // both F32 & BF16 router_scale, plus eps == 0.0F all-zero row.
    for (const int32_t h : std::array<int32_t, 3U>{2816, 4608, 70}) {
        constexpr int64_t kM = 4LL;
        std::vector<float> h_x(static_cast<size_t>(kM * h), 0.0F);
        // Leave row 0 all zeros to verify eps == 0.0F safety; randomize rows 1..3.
        for (int64_t i = static_cast<int64_t>(h); i < kM * h; ++i) {
            h_x[static_cast<size_t>(i)] = rand_sym(rng, 2.0F);
        }
        std::vector<float> h_scale_f32(static_cast<size_t>(h));
        std::vector<__nv_bfloat16> h_scale_bf16(static_cast<size_t>(h));
        std::vector<double> ref_scale_f32(static_cast<size_t>(h));
        std::vector<double> ref_scale_bf16(static_cast<size_t>(h));
        for (int32_t c = 0; c < h; ++c) {
            const float s = rand_pos(rng, 0.5F, 1.5F);
            h_scale_f32[static_cast<size_t>(c)] = s;
            h_scale_bf16[static_cast<size_t>(c)] = __float2bfloat16_rn(s);
            ref_scale_f32[static_cast<size_t>(c)] = static_cast<double>(s);
            ref_scale_bf16[static_cast<size_t>(c)] =
                static_cast<double>(__bfloat162float(h_scale_bf16[static_cast<size_t>(c)]));
        }

        const DevBuf<float> d_x(h_x);
        const DevBuf<float> d_scale_f32(h_scale_f32);
        const DevBuf<__nv_bfloat16> d_scale_bf16(h_scale_bf16);
        DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(kM * h));

        for (const float eps : {kDefaultEps, 0.0F}) {
            for (const MoeScaleDtype dtype : {MoeScaleDtype::F32, MoeScaleDtype::BF16}) {
                d_out.fill_sentinel(kSentinelByte, stream.handle);
                const void* scale_ptr = (dtype == MoeScaleDtype::F32)
                                            ? static_cast<const void*>(d_scale_f32.ptr)
                                            : static_cast<const void*>(d_scale_bf16.ptr);
                ASSERT_EQ(moe_router_prenorm_scale_f32(d_x.ptr, scale_ptr, dtype, d_out.ptr, kM, h,
                                                       eps, stream.handle),
                          WARP_OK);
                ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

                const std::vector<__nv_bfloat16> got = d_out.download();
                const std::vector<double> ref = ref_prenorm_f32_f64(
                    h_x, (dtype == MoeScaleDtype::F32) ? ref_scale_f32 : ref_scale_bf16, kM, h,
                    static_cast<double>(eps));
                for (size_t i = 0U; i < ref.size(); ++i) {
                    const double g = static_cast<double>(__bfloat162float(got[i]));
                    ASSERT_TRUE(std::isfinite(g)) << "h=" << h << " eps=" << eps << " i=" << i;
                    EXPECT_LE(std::fabs(g - ref[i]), bf16_ulp(ref[i]) + 1.0e-5)
                        << "h=" << h << " eps=" << eps << " i=" << i;
                }
            }
        }
    }

    // Subtest B: moe_router_forward with x_f32 and precomputed_prenorm_bf16 (+ CUDA Graph parity).
    constexpr int64_t kH = 2816LL;
    constexpr int32_t kE = 128;
    constexpr int32_t kK = 8;
    const MoeLayerGeometry geom{
        .hidden_size = kH,
        .intermediate_size = 704LL,
        .num_experts = kE,
        .top_k = kK,
        .codec = WarpCodec::INT4_SYM_G32,
        .activation = MoeActivation::GeGlu,
        .router_policy = MoeRouterPolicy::PreNormScaledSoftmax,
        .norm_topk_prob = true,
        .router_rms_eps = kDefaultEps,
    };

    const std::vector<__nv_bfloat16> h_proj = make_router_proj(kE, kH, rng);
    std::vector<float> h_rscale(static_cast<size_t>(kH));
    std::vector<float> h_escale(static_cast<size_t>(kE));
    std::vector<double> ref_rscale(static_cast<size_t>(kH));
    std::vector<double> ref_escale(static_cast<size_t>(kE));
    for (int64_t c = 0LL; c < kH; ++c) {
        const float s = rand_pos(rng, 0.7F, 1.3F);
        h_rscale[static_cast<size_t>(c)] = s;
        ref_rscale[static_cast<size_t>(c)] = static_cast<double>(s);
    }
    for (int32_t e = 0; e < kE; ++e) {
        const float s = rand_pos(rng, 0.6F, 1.4F);
        h_escale[static_cast<size_t>(e)] = s;
        ref_escale[static_cast<size_t>(e)] = static_cast<double>(s);
    }

    const DevBuf<__nv_bfloat16> d_proj(h_proj);
    const DevBuf<float> d_rscale(h_rscale);
    const DevBuf<float> d_escale(h_escale);

    DevBuf<std::byte> d_lt_ws(kCublasLtWorkspaceBytes);
    CublasLtPipelineState pipeline;
    ASSERT_EQ(pipeline.init(CublasLtSession::shared(), d_lt_ws.ptr, d_lt_ws.bytes()), WARP_OK);
    CublasLtExecutor executor;
    const CublasLtAlgoKey key =
        make_moe_router_cublaslt_key(geom, CublasLtRegime::Decode, CublasLtOutputDtype::BF16);
    ASSERT_EQ(executor.prepare_one(pipeline, {.key = key, .weight_sample = d_proj.raw_bytes()},
                                   stream.handle),
              WARP_OK);

    for (const int64_t m : {1LL, 8LL}) {
        std::vector<float> h_x_f32(static_cast<size_t>(m * kH));
        for (float& v : h_x_f32) {
            v = rand_sym(rng, 1.5F);
        }
        const DevBuf<float> d_x_f32(h_x_f32);
        const MoeRouterScratchLayout lay = moe_router_scratch_layout(m, geom, false);
        ASSERT_GT(lay.total_bytes, 0U);
        ASSERT_GT(lay.logits_offset, 0U);

        DevBuf<uint8_t> d_scratch_f32(lay.total_bytes);
        DevBuf<uint8_t> d_scratch_pre(lay.total_bytes);
        DevBuf<__nv_bfloat16> d_precomputed(static_cast<size_t>(m * kH));
        DevBuf<int32_t> d_idx_f32(static_cast<size_t>(m * kK));
        DevBuf<float> d_w_f32(static_cast<size_t>(m * kK));
        DevBuf<int32_t> d_idx_pre(static_cast<size_t>(m * kK));
        DevBuf<float> d_w_pre(static_cast<size_t>(m * kK));

        d_scratch_f32.fill_sentinel(kSentinelByte, stream.handle);
        d_idx_f32.fill_sentinel(kSentinelByte, stream.handle);
        d_w_f32.fill_sentinel(kSentinelByte, stream.handle);

        const MoeRouterForwardParams f32_params{
            .x_bf16 = nullptr,
            .router_proj_bf16 = d_proj.ptr,
            .router_scale_opt = d_rscale.ptr,
            .router_scale_dtype = MoeScaleDtype::F32,
            .per_expert_scale_opt = d_escale.ptr,
            .per_expert_scale_dtype = MoeScaleDtype::F32,
            .topk_indices_out = d_idx_f32.ptr,
            .topk_weights_out = d_w_f32.ptr,
            .m = m,
            .geom = geom,
            .cublaslt_regime = CublasLtRegime::Decode,
            .logits_dtype = CublasLtOutputDtype::BF16,
            .scratch = d_scratch_f32.ptr,
            .scratch_bytes = d_scratch_f32.bytes(),
            .x_f32 = d_x_f32.ptr,
            .precomputed_prenorm_bf16 = nullptr,
        };
        {
            const PdlScope pdl;
            ASSERT_EQ(moe_router_forward(executor, pipeline, f32_params, stream.handle), WARP_OK);
        }
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

        // Compare against precomputed_prenorm_bf16 (skips prenorm -> normed scratch untouched).
        d_precomputed.fill_sentinel(kSentinelByte, stream.handle);
        d_scratch_pre.fill_sentinel(kSentinelByte, stream.handle);
        d_idx_pre.fill_sentinel(kSentinelByte, stream.handle);
        d_w_pre.fill_sentinel(kSentinelByte, stream.handle);

        ASSERT_EQ(moe_router_prenorm_scale_f32(d_x_f32.ptr, d_rscale.ptr, MoeScaleDtype::F32,
                                               d_precomputed.ptr, m, static_cast<int32_t>(kH),
                                               kDefaultEps, stream.handle),
                  WARP_OK);
        const MoeRouterForwardParams pre_params{
            .x_bf16 = nullptr,
            .router_proj_bf16 = d_proj.ptr,
            .router_scale_opt = nullptr,
            .router_scale_dtype = MoeScaleDtype::F32,
            .per_expert_scale_opt = d_escale.ptr,
            .per_expert_scale_dtype = MoeScaleDtype::F32,
            .topk_indices_out = d_idx_pre.ptr,
            .topk_weights_out = d_w_pre.ptr,
            .m = m,
            .geom = geom,
            .cublaslt_regime = CublasLtRegime::Decode,
            .logits_dtype = CublasLtOutputDtype::BF16,
            .scratch = d_scratch_pre.ptr,
            .scratch_bytes = d_scratch_pre.bytes(),
            .x_f32 = nullptr,
            .precomputed_prenorm_bf16 = d_precomputed.ptr,
        };
        {
            const PdlScope pdl;
            ASSERT_EQ(moe_router_forward(executor, pipeline, pre_params, stream.handle), WARP_OK);
        }
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

        EXPECT_EQ(d_idx_pre.download(), d_idx_f32.download()) << "m=" << m;
        EXPECT_EQ(d_w_pre.download(), d_w_f32.download()) << "m=" << m;

        // Verify precomputed path did not touch normed_offset slice of scratch.
        const std::vector<uint8_t> pre_scratch = d_scratch_pre.download();
        for (size_t b = 0U; b < lay.logits_offset; ++b) {
            ASSERT_EQ(pre_scratch[b], static_cast<uint8_t>(kSentinelByte))
                << "prenorm scratch unexpectedly written at byte " << b;
        }

        // Verify all three stages against clean-room FP64 reference (matching
        // CublasLtRouterPipelineParity): prenorm BF16, cuBLASLt BF16 logits, then top-K softmax
        // over the verified BF16 logits so sub-ULP BF16 rounding of near-tied random logits
        // cannot spuriously swap adjacent ranks.
        const std::vector<uint8_t> f32_scratch = d_scratch_f32.download();
        const std::vector<double> ref_normed =
            ref_prenorm_f32_f64(h_x_f32, ref_rscale, m, kH, static_cast<double>(kDefaultEps));
        for (size_t i = 0U; i < ref_normed.size(); ++i) {
            __nv_bfloat16 nb{};
            std::memcpy(&nb, f32_scratch.data() + lay.normed_offset + (i * sizeof(__nv_bfloat16)),
                        sizeof(__nv_bfloat16));
            const double got_n = static_cast<double>(__bfloat162float(nb));
            EXPECT_LE(std::fabs(got_n - ref_normed[i]), bf16_ulp(ref_normed[i]) + 1.0e-5)
                << "normed m=" << m << " i=" << i;
        }

        const std::vector<double> ref_logits = ref_matmul_f64(ref_normed, h_proj, m, kE, kH);
        std::vector<double> got_logits_f64(ref_logits.size());
        for (size_t i = 0U; i < ref_logits.size(); ++i) {
            __nv_bfloat16 lb{};
            std::memcpy(&lb, f32_scratch.data() + lay.logits_offset + (i * sizeof(__nv_bfloat16)),
                        sizeof(__nv_bfloat16));
            got_logits_f64[i] = static_cast<double>(__bfloat162float(lb));
            const double tol = bf16_ulp(ref_logits[i]) + 2.5e-2;
            EXPECT_LE(std::fabs(got_logits_f64[i] - ref_logits[i]), tol)
                << "logit m=" << m << " i=" << i;
        }

        const TopkRefResult ref =
            ref_topk_softmax_f64(got_logits_f64, &ref_escale, m, kE, kK, geom.router_policy, true);
        EXPECT_EQ(d_idx_f32.download(), ref.indices) << "m=" << m;
        const std::vector<float> got_w = d_w_f32.download();
        for (size_t i = 0U; i < ref.weights.size(); ++i) {
            EXPECT_NEAR(got_w[i], ref.weights[i], 1.0e-5F) << "m=" << m << " i=" << i;
        }

        // Verify CUDA Graph capture & replay bit-exactness on the x_f32 router path.
        if (m == 8LL) {
            const std::vector<int32_t> eager_idx = d_idx_f32.download();
            ScopedGraph graph;
            ScopedGraphExec exec;
            ASSERT_EQ(cudaStreamBeginCapture(stream.handle, cudaStreamCaptureModeThreadLocal),
                      cudaSuccess);
            {
                const PdlScope pdl;
                ASSERT_EQ(moe_router_forward(executor, pipeline, f32_params, stream.handle),
                          WARP_OK);
            }
            ASSERT_EQ(cudaStreamEndCapture(stream.handle, &graph.handle), cudaSuccess);
            ASSERT_EQ(cudaGraphInstantiate(&exec.handle, graph.handle, 0ULL), cudaSuccess);

            d_scratch_f32.fill_sentinel(kSentinelByte, stream.handle);
            d_idx_f32.fill_sentinel(kSentinelByte, stream.handle);
            d_w_f32.fill_sentinel(kSentinelByte, stream.handle);
            ASSERT_EQ(cudaGraphLaunch(exec.handle, stream.handle), cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
            EXPECT_EQ(d_idx_f32.download(), eager_idx);
            EXPECT_EQ(d_w_f32.download(), got_w);
        }
    }
}

TEST(MoeRouterGpuTest, PrenormScaleF32AndRouterForwardNegativeGuards) {
    ASSERT_TRUE(CublasLtSession::shared().available());
    ScopedStream stream;

    constexpr int64_t kM = 4LL;
    constexpr int64_t kH = 2816LL;
    constexpr int32_t kE = 128;
    constexpr int32_t kK = 8;

    DevBuf<float> d_x_f32(static_cast<size_t>(kM * kH));
    DevBuf<__nv_bfloat16> d_x_bf16(static_cast<size_t>(kM * kH));
    DevBuf<__nv_bfloat16> d_out(static_cast<size_t>(kM * kH));
    DevBuf<__nv_bfloat16> d_proj(static_cast<size_t>(kE * kH));
    DevBuf<float> d_scale(static_cast<size_t>(kH));
    DevBuf<int32_t> d_idx(static_cast<size_t>(kM * kK));
    DevBuf<float> d_w(static_cast<size_t>(kM * kK));

    // Pre-fill input buffers with a finite non-zero sentinel pattern (0x3C3C in BF16 and
    // 0x3C3C3C3C in FP32 are both finite ~+0.0115) before CublasLtExecutor::prepare_one reads
    // weight_sample under compute-sanitizer --tool initcheck.
    constexpr uint8_t kFiniteInputByte = 0x3CU;
    d_x_f32.fill_sentinel(kFiniteInputByte, stream.handle);
    d_x_bf16.fill_sentinel(kFiniteInputByte, stream.handle);
    d_proj.fill_sentinel(kFiniteInputByte, stream.handle);
    d_scale.fill_sentinel(kFiniteInputByte, stream.handle);

    const MoeLayerGeometry geom_pre{
        .hidden_size = kH,
        .intermediate_size = 704LL,
        .num_experts = kE,
        .top_k = kK,
        .codec = WarpCodec::INT4_SYM_G32,
        .activation = MoeActivation::GeGlu,
        .router_policy = MoeRouterPolicy::PreNormScaledSoftmax,
        .norm_topk_prob = true,
        .router_rms_eps = kDefaultEps,
    };
    const MoeRouterScratchLayout lay = moe_router_scratch_layout(kM, geom_pre, false);
    DevBuf<uint8_t> d_scratch(lay.total_bytes);

    DevBuf<std::byte> d_lt_ws(kCublasLtWorkspaceBytes);
    CublasLtPipelineState pipeline;
    ASSERT_EQ(pipeline.init(CublasLtSession::shared(), d_lt_ws.ptr, d_lt_ws.bytes()), WARP_OK);
    CublasLtExecutor executor;
    const CublasLtAlgoKey key =
        make_moe_router_cublaslt_key(geom_pre, CublasLtRegime::Decode, CublasLtOutputDtype::BF16);
    ASSERT_EQ(executor.prepare_one(pipeline, {.key = key, .weight_sample = d_proj.raw_bytes()},
                                   stream.handle),
              WARP_OK);

    d_out.fill_sentinel(kSentinelByte, stream.handle);
    d_idx.fill_sentinel(kSentinelByte, stream.handle);
    d_w.fill_sentinel(kSentinelByte, stream.handle);
    d_scratch.fill_sentinel(kSentinelByte, stream.handle);
    ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
    const auto out_before = d_out.download();
    const auto idx_before = d_idx.download();
    const auto w_before = d_w.download();
    const auto sc_before = d_scratch.download();

    // moe_router_prenorm_scale_f32 negative guards.
    EXPECT_EQ(moe_router_prenorm_scale_f32(nullptr, d_scale.ptr, MoeScaleDtype::F32, d_out.ptr, kM,
                                           static_cast<int32_t>(kH), kDefaultEps, stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(moe_router_prenorm_scale_f32(d_x_f32.ptr, nullptr, MoeScaleDtype::F32, d_out.ptr, kM,
                                           static_cast<int32_t>(kH), kDefaultEps, stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(moe_router_prenorm_scale_f32(d_x_f32.ptr, d_scale.ptr, MoeScaleDtype::F32, nullptr,
                                           kM, static_cast<int32_t>(kH), kDefaultEps,
                                           stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(moe_router_prenorm_scale_f32(d_x_f32.ptr, d_scale.ptr, MoeScaleDtype::F32, d_out.ptr,
                                           0LL, static_cast<int32_t>(kH), kDefaultEps,
                                           stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(moe_router_prenorm_scale_f32(d_x_f32.ptr, d_scale.ptr, MoeScaleDtype::F32, d_out.ptr,
                                           kM, 0, kDefaultEps, stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(moe_router_prenorm_scale_f32(d_x_f32.ptr, d_scale.ptr, MoeScaleDtype::F32, d_out.ptr,
                                           kM, static_cast<int32_t>(kH), -1.0F, stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(moe_router_prenorm_scale_f32(d_x_f32.ptr, d_scale.ptr, static_cast<MoeScaleDtype>(9U),
                                           d_out.ptr, kM, static_cast<int32_t>(kH), kDefaultEps,
                                           stream.handle),
              WARP_ERR_INVALID_ARG);

    // moe_router_forward negative guards for x_f32 / x_bf16 / precomputed_prenorm_bf16.
    const MoeRouterForwardParams base{
        .x_bf16 = nullptr,
        .router_proj_bf16 = d_proj.ptr,
        .router_scale_opt = d_scale.ptr,
        .router_scale_dtype = MoeScaleDtype::F32,
        .per_expert_scale_opt = nullptr,
        .per_expert_scale_dtype = MoeScaleDtype::F32,
        .topk_indices_out = d_idx.ptr,
        .topk_weights_out = d_w.ptr,
        .m = kM,
        .geom = geom_pre,
        .cublaslt_regime = CublasLtRegime::Decode,
        .logits_dtype = CublasLtOutputDtype::BF16,
        .scratch = d_scratch.ptr,
        .scratch_bytes = d_scratch.bytes(),
        .x_f32 = nullptr,
        .precomputed_prenorm_bf16 = nullptr,
    };

    // Neither x_bf16, x_f32, nor precomputed provided.
    EXPECT_EQ(moe_router_forward(executor, pipeline, base, stream.handle), WARP_ERR_INVALID_ARG);
    {
        auto p = base;
        p.x_bf16 = d_x_bf16.ptr;
        p.x_f32 = d_x_f32.ptr; // Both set -> ambiguous
        EXPECT_EQ(moe_router_forward(executor, pipeline, p, stream.handle), WARP_ERR_INVALID_ARG);
    }
    {
        auto p = base;
        p.x_bf16 = d_x_bf16.ptr;
        p.x_f32 = d_x_f32.ptr;
        p.precomputed_prenorm_bf16 = d_x_bf16.ptr; // Ambiguous even with precomputed
        EXPECT_EQ(moe_router_forward(executor, pipeline, p, stream.handle), WARP_ERR_INVALID_ARG);
    }
    {
        auto p = base;
        p.x_f32 = d_x_f32.ptr;
        p.geom.router_policy = MoeRouterPolicy::SoftmaxTopK; // x_f32 requires PreNormScaledSoftmax
        EXPECT_EQ(moe_router_forward(executor, pipeline, p, stream.handle), WARP_ERR_INVALID_ARG);
    }
    {
        auto p = base;
        p.precomputed_prenorm_bf16 = d_x_bf16.ptr;
        p.geom.router_policy = MoeRouterPolicy::SoftmaxTopK; // precomputed requires prenorm policy
        EXPECT_EQ(moe_router_forward(executor, pipeline, p, stream.handle), WARP_ERR_INVALID_ARG);
    }
    {
        auto p = base;
        p.x_f32 = d_x_f32.ptr;
        p.router_scale_opt = nullptr; // Required when precomputed is null
        EXPECT_EQ(moe_router_forward(executor, pipeline, p, stream.handle), WARP_ERR_INVALID_ARG);
    }

    ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
    const auto out_after = d_out.download();
    const auto w_after = d_w.download();
    EXPECT_EQ(
        std::memcmp(out_after.data(), out_before.data(), out_before.size() * sizeof(__nv_bfloat16)),
        0);
    EXPECT_EQ(d_idx.download(), idx_before);
    EXPECT_EQ(std::memcmp(w_after.data(), w_before.data(), w_before.size() * sizeof(float)), 0);
    EXPECT_EQ(d_scratch.download(), sc_before);
}

} // namespace
} // namespace warp::kernels
