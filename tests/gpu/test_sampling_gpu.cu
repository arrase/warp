#include "warp/pdl_state.hpp"
#include "warp/sampling/sampling_gpu.hpp"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <set>
#include <vector>

namespace warp::sampling {
namespace {

constexpr int kSentinelByte = 0xA5;
constexpr int kDefaultVocab = 262144;
constexpr float kDefaultSoftcap = 30.0F;
constexpr float kLogprobTol = 1.0e-5F;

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

    void upload(const std::vector<T>& src, cudaStream_t stream = nullptr) const {
        ASSERT_EQ(src.size(), count);
        if (count == 0U) {
            return;
        }
        ASSERT_EQ(cudaMemcpyAsync(ptr, src.data(), bytes(), cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    }

    [[nodiscard]] std::vector<T> download(cudaStream_t stream = nullptr) const {
        std::vector<T> dst(count);
        if (count == 0U) {
            return dst;
        }
        EXPECT_EQ(cudaMemcpyAsync(dst.data(), ptr, bytes(), cudaMemcpyDeviceToHost, stream),
                  cudaSuccess);
        EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        return dst;
    }

    void fill_sentinel(int byte_val = kSentinelByte, cudaStream_t stream = nullptr) const {
        if (count == 0U) {
            return;
        }
        ASSERT_EQ(cudaMemsetAsync(ptr, byte_val, bytes(), stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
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
    ScopedCudaGraph() = default;
    ~ScopedCudaGraph() {
        if (handle != nullptr) {
            (void)cudaGraphDestroy(handle);
        }
    }
    ScopedCudaGraph(const ScopedCudaGraph&) = delete;
    ScopedCudaGraph& operator=(const ScopedCudaGraph&) = delete;
};

struct ScopedCudaGraphExec {
    cudaGraphExec_t handle = nullptr;
    ScopedCudaGraphExec() = default;
    ~ScopedCudaGraphExec() {
        if (handle != nullptr) {
            (void)cudaGraphExecDestroy(handle);
        }
    }
    ScopedCudaGraphExec(const ScopedCudaGraphExec&) = delete;
    ScopedCudaGraphExec& operator=(const ScopedCudaGraphExec&) = delete;
};

[[nodiscard]] uint32_t xorshift32(uint32_t& state) noexcept {
    state ^= state << 13U;
    state ^= state >> 17U;
    state ^= state << 5U;
    return state;
}

[[nodiscard]] float rand_range(uint32_t& state, float lo, float hi) noexcept {
    const float u = static_cast<float>(xorshift32(state) & 0xFFFFFFU) / 16777216.0F;
    return lo + (u * (hi - lo));
}

[[nodiscard]] std::vector<float> make_rand_logits(size_t n, uint32_t& rng, float lo = -12.0F,
                                                  float hi = 12.0F) {
    std::vector<float> out(n);
    for (float& x : out) {
        x = rand_range(rng, lo, hi);
    }
    return out;
}

struct OracleRow {
    int32_t argmax_id = -1;
    double max_logit = -std::numeric_limits<double>::infinity();
    double lse = -std::numeric_limits<double>::infinity();
    std::vector<double> transformed;
    std::vector<std::pair<int32_t, double>> top_entries;
};

[[nodiscard]] OracleRow compute_fp64_oracle(const float* raw_row, int vocab_size, float softcap,
                                            const std::vector<LogitBiasEntry>& biases,
                                            const std::vector<uint32_t>* bitmask,
                                            uint32_t top_k_out) {
    OracleRow out{};
    out.transformed.resize(static_cast<size_t>(vocab_size));

    for (int i = 0; i < vocab_size; ++i) {
        double v = static_cast<double>(raw_row[i]);
        if (softcap > 0.0F) {
            const double cap = static_cast<double>(softcap);
            v = cap * std::tanh(v / cap);
        }
        out.transformed[static_cast<size_t>(i)] = v;
    }
    for (const LogitBiasEntry& entry : biases) {
        if (entry.token_id >= 0 && entry.token_id < vocab_size) {
            const auto idx = static_cast<size_t>(entry.token_id);
            if (std::isinf(entry.bias) && entry.bias < 0.0F) {
                out.transformed[idx] = -std::numeric_limits<double>::infinity();
            } else {
                out.transformed[idx] += static_cast<double>(entry.bias);
            }
        }
    }
    if (bitmask != nullptr) {
        for (int i = 0; i < vocab_size; ++i) {
            const uint32_t word = (*bitmask)[static_cast<size_t>(i >> 5)];
            if (((word >> static_cast<uint32_t>(i & 31)) & 1U) == 0U) {
                out.transformed[static_cast<size_t>(i)] = -std::numeric_limits<double>::infinity();
            }
        }
    }

    for (int i = 0; i < vocab_size; ++i) {
        const double v = out.transformed[static_cast<size_t>(i)];
        if (!std::isfinite(v)) {
            continue;
        }
        if (out.argmax_id < 0 || v > out.max_logit) {
            out.max_logit = v;
            out.argmax_id = i;
        }
    }

    if (out.argmax_id >= 0) {
        double sum_exp = 0.0;
        for (int i = 0; i < vocab_size; ++i) {
            const double v = out.transformed[static_cast<size_t>(i)];
            if (std::isfinite(v)) {
                sum_exp += std::exp(v - out.max_logit);
            }
        }
        out.lse = out.max_logit + std::log(sum_exp);
    }

    if (top_k_out > 0U && out.argmax_id >= 0) {
        std::vector<int32_t> finite_ids;
        finite_ids.reserve(static_cast<size_t>(vocab_size));
        for (int i = 0; i < vocab_size; ++i) {
            if (std::isfinite(out.transformed[static_cast<size_t>(i)])) {
                finite_ids.push_back(i);
            }
        }
        const size_t k = std::min<size_t>(top_k_out, finite_ids.size());
        std::partial_sort(finite_ids.begin(), finite_ids.begin() + static_cast<ptrdiff_t>(k),
                          finite_ids.end(), [&](int32_t a, int32_t b) {
                              const double va = out.transformed[static_cast<size_t>(a)];
                              const double vb = out.transformed[static_cast<size_t>(b)];
                              if (va != vb) {
                                  return va > vb;
                              }
                              return a < b;
                          });
        out.top_entries.reserve(k);
        for (size_t i = 0U; i < k; ++i) {
            const int32_t id = finite_ids[i];
            out.top_entries.emplace_back(id, out.transformed[static_cast<size_t>(id)] - out.lse);
        }
    }
    return out;
}

void expect_unused_top_entries_clean(const SamplingTokenResult& res) {
    ASSERT_LE(res.top_count, kMaxTopLogprobs);
    for (uint32_t k = res.top_count; k < kMaxTopLogprobs; ++k) {
        EXPECT_EQ(res.top_entries[k].token_id, -1) << "slot " << k;
        EXPECT_TRUE(std::isinf(res.top_entries[k].logprob) && res.top_entries[k].logprob < 0.0F)
            << "slot " << k;
    }
}

void expect_results_bit_equal(const SamplingTokenResult& a, const SamplingTokenResult& b) {
    EXPECT_EQ(a.sampled_id, b.sampled_id);
    EXPECT_EQ(std::memcmp(&a.sampled_logprob, &b.sampled_logprob, sizeof(float)), 0);
    EXPECT_EQ(a.top_count, b.top_count);
    for (uint32_t k = 0U; k < kMaxTopLogprobs; ++k) {
        EXPECT_EQ(a.top_entries[k].token_id, b.top_entries[k].token_id) << "slot " << k;
        EXPECT_EQ(std::memcmp(&a.top_entries[k].logprob, &b.top_entries[k].logprob, sizeof(float)),
                  0)
            << "slot " << k;
    }
}

TEST(SamplingGpuTest, GreedyParityVocab262kRows1And4) {
    StreamGuard stream;
    uint32_t rng = 0x12345678U;

    for (const int rows : {1, 4}) {
        std::vector<float> h_logits =
            make_rand_logits(static_cast<size_t>(rows) * static_cast<size_t>(kDefaultVocab), rng);

        // Inject exact max-logit ties across chunks on row 0 to verify lowest-ID tie-breaking.
        h_logits[100] = 25.0F;
        h_logits[90000] = 25.0F;
        h_logits[200000] = 25.0F;

        DevBuf<float> d_logits(h_logits);
        DevBuf<SamplingTokenResult> d_results(static_cast<size_t>(rows));
        DevBuf<uint8_t> d_scratch(sampling_scratch_bytes(rows));

        for (const uint32_t top_k : {0U, 5U, 20U}) {
            std::vector<DeviceSamplingRowParams> h_params(static_cast<size_t>(rows));
            for (int r = 0; r < rows; ++r) {
                h_params[static_cast<size_t>(r)].temperature = 0.0F;
                h_params[static_cast<size_t>(r)].top_logprobs = top_k;
            }
            DevBuf<DeviceSamplingRowParams> d_params(h_params);

            d_results.fill_sentinel(kSentinelByte, stream.handle);
            d_scratch.fill_sentinel(kSentinelByte, stream.handle);

            const warp_status_t st = sample_post_lm_head_fused_f32(
                d_logits.ptr, d_params.ptr, nullptr, d_results.ptr, d_scratch.ptr,
                d_scratch.bytes(), rows, kDefaultVocab, top_k, kDefaultSoftcap, stream.handle);
            ASSERT_EQ(st, WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

            const std::vector<SamplingTokenResult> h_res = d_results.download(stream.handle);
            for (int r = 0; r < rows; ++r) {
                const OracleRow ref = compute_fp64_oracle(
                    h_logits.data() + (static_cast<size_t>(r) * static_cast<size_t>(kDefaultVocab)),
                    kDefaultVocab, kDefaultSoftcap, {}, nullptr, top_k);

                const SamplingTokenResult& got = h_res[static_cast<size_t>(r)];
                EXPECT_EQ(got.sampled_id, ref.argmax_id) << "rows=" << rows << " r=" << r;
                if (r == 0) {
                    EXPECT_EQ(got.sampled_id, 100);
                }
                EXPECT_NEAR(got.sampled_logprob, static_cast<float>(ref.max_logit - ref.lse),
                            kLogprobTol);
                EXPECT_EQ(got.top_count, static_cast<uint32_t>(ref.top_entries.size()));
                for (uint32_t k = 0U; k < got.top_count; ++k) {
                    EXPECT_EQ(got.top_entries[k].token_id, ref.top_entries[k].first)
                        << "rows=" << rows << " r=" << r << " k=" << k;
                    EXPECT_NEAR(got.top_entries[k].logprob,
                                static_cast<float>(ref.top_entries[k].second), kLogprobTol)
                        << "rows=" << rows << " r=" << r << " k=" << k;
                }
                expect_unused_top_entries_clean(got);
            }

            // Greedy mode must leave logits strictly read-only (zero writeback traffic).
            const std::vector<float> h_logits_after = d_logits.download(stream.handle);
            EXPECT_EQ(std::memcmp(h_logits.data(), h_logits_after.data(),
                                  h_logits.size() * sizeof(float)),
                      0);
        }
    }
}

TEST(SamplingGpuTest, GreedyAdversarialAscendingAndUnalignedVocab) {
    StreamGuard stream;

    // 1. Strictly ascending logits across 262,144 tokens exercises Stage 1 parallel peel (n_cand>16).
    {
        std::vector<float> h_logits(static_cast<size_t>(kDefaultVocab));
        for (int i = 0; i < kDefaultVocab; ++i) {
            h_logits[static_cast<size_t>(i)] =
                -10.0F + (20.0F * static_cast<float>(i) / static_cast<float>(kDefaultVocab - 1));
        }

        DeviceSamplingRowParams row_param{};
        row_param.temperature = 0.0F;
        row_param.top_logprobs = kMaxTopLogprobs;

        DevBuf<float> d_logits(h_logits);
        DevBuf<DeviceSamplingRowParams> d_params(std::vector<DeviceSamplingRowParams>{row_param});
        DevBuf<SamplingTokenResult> d_results(1U);
        DevBuf<uint8_t> d_scratch(sampling_scratch_bytes(1));
        d_results.fill_sentinel(kSentinelByte, stream.handle);

        ASSERT_EQ(sample_post_lm_head_fused_f32(d_logits.ptr, d_params.ptr, nullptr, d_results.ptr,
                                                d_scratch.ptr, d_scratch.bytes(), 1, kDefaultVocab,
                                                kMaxTopLogprobs, kDefaultSoftcap, stream.handle),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

        const OracleRow ref = compute_fp64_oracle(h_logits.data(), kDefaultVocab, kDefaultSoftcap,
                                                  {}, nullptr, kMaxTopLogprobs);
        const SamplingTokenResult got = d_results.download(stream.handle)[0];
        EXPECT_EQ(got.sampled_id, kDefaultVocab - 1);
        EXPECT_EQ(got.top_count, kMaxTopLogprobs);
        for (uint32_t k = 0U; k < kMaxTopLogprobs; ++k) {
            EXPECT_EQ(got.top_entries[k].token_id, ref.top_entries[k].first);
            EXPECT_NEAR(got.top_entries[k].logprob, static_cast<float>(ref.top_entries[k].second),
                        kLogprobTol);
        }
    }

    // 2. Non-multiple-of-4 vocab (4099) across 3 rows exercises unaligned rows & scalar tails.
    {
        constexpr int kUnalignedVocab = 4099;
        constexpr int kRows = 3;
        uint32_t rng = 0x55AA1337U;
        const std::vector<float> h_logits = make_rand_logits(
            static_cast<size_t>(kRows) * static_cast<size_t>(kUnalignedVocab), rng);

        std::vector<DeviceSamplingRowParams> h_params(static_cast<size_t>(kRows));
        for (auto& p : h_params) {
            p.temperature = 0.0F;
            p.top_logprobs = kMaxTopLogprobs;
        }

        DevBuf<float> d_logits(h_logits);
        DevBuf<DeviceSamplingRowParams> d_params(h_params);
        DevBuf<SamplingTokenResult> d_results(static_cast<size_t>(kRows));
        DevBuf<uint8_t> d_scratch(sampling_scratch_bytes(kRows));
        d_results.fill_sentinel(kSentinelByte, stream.handle);

        ASSERT_EQ(sample_post_lm_head_fused_f32(d_logits.ptr, d_params.ptr, nullptr, d_results.ptr,
                                                d_scratch.ptr, d_scratch.bytes(), kRows,
                                                kUnalignedVocab, kMaxTopLogprobs, kDefaultSoftcap,
                                                stream.handle),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

        const std::vector<SamplingTokenResult> h_res = d_results.download(stream.handle);
        for (int r = 0; r < kRows; ++r) {
            const OracleRow ref = compute_fp64_oracle(
                h_logits.data() + (static_cast<size_t>(r) * static_cast<size_t>(kUnalignedVocab)),
                kUnalignedVocab, kDefaultSoftcap, {}, nullptr, kMaxTopLogprobs);
            const SamplingTokenResult& got = h_res[static_cast<size_t>(r)];
            EXPECT_EQ(got.sampled_id, ref.argmax_id);
            EXPECT_NEAR(got.sampled_logprob, static_cast<float>(ref.max_logit - ref.lse),
                        kLogprobTol);
            EXPECT_EQ(got.top_count, kMaxTopLogprobs);
            for (uint32_t k = 0U; k < kMaxTopLogprobs; ++k) {
                EXPECT_EQ(got.top_entries[k].token_id, ref.top_entries[k].first);
                EXPECT_NEAR(got.top_entries[k].logprob,
                            static_cast<float>(ref.top_entries[k].second), kLogprobTol);
            }
        }
    }
}

TEST(SamplingGpuTest, FusedVsSplitAndPostSoftcapBiasSemantics) {
    StreamGuard stream;
    uint32_t rng = 0xCAFEBABEU;
    constexpr int kRows = 2;

    std::vector<float> h_logits =
        make_rand_logits(static_cast<size_t>(kRows) * static_cast<size_t>(kDefaultVocab), rng);

    // Row 0: verify bias (-INFINITY suppress & +50.0 boost) applies POST-softcap, not squashed.
    constexpr int32_t kTokA = 258882;
    constexpr int32_t kTokB = 12345;
    constexpr int32_t kTokC = 777;
    h_logits[static_cast<size_t>(kTokA)] = 100.0F; // softcap -> ~29.924, then -INF bias
    h_logits[static_cast<size_t>(kTokB)] = 100.0F; // softcap -> ~29.924
    h_logits[static_cast<size_t>(kTokC)] = 0.0F;   // softcap -> 0.0, then +50.0 bias -> 50.0

    std::vector<LogitBiasEntry> h_bias_row0 = {
        {.token_id = kTokA, .bias = -std::numeric_limits<float>::infinity()},
        {.token_id = kTokC, .bias = 50.0F},
    };

    // Row 1: > 64 bias entries inside chunk 0 to exercise the SMEM overflow fallback.
    std::vector<LogitBiasEntry> h_bias_row1;
    h_bias_row1.reserve(96U);
    for (int32_t i = 0; i < 96; ++i) {
        h_bias_row1.push_back({.token_id = i * 10, .bias = (i == 73) ? 40.0F : 0.5F});
    }

    std::vector<LogitBiasEntry> h_bias_flat = h_bias_row0;
    const auto row1_bias_offset = static_cast<int32_t>(h_bias_flat.size());
    h_bias_flat.insert(h_bias_flat.end(), h_bias_row1.begin(), h_bias_row1.end());

    // Build bitmask for row 0 with all bits allowed first, then test clearing kTokC.
    const size_t mask_words = static_cast<size_t>((kDefaultVocab + 31) / 32);
    std::vector<uint32_t> h_mask_row0(mask_words, 0xFFFFFFFFU);
    DevBuf<uint32_t> d_mask_row0(h_mask_row0);

    std::vector<DeviceSamplingRowParams> h_params(kRows);
    h_params[0].top_logprobs = kMaxTopLogprobs;
    h_params[0].bias_slice = {.offset = 0, .count = static_cast<int32_t>(h_bias_row0.size())};
    h_params[0].d_bitmask = d_mask_row0.ptr;

    h_params[1].top_logprobs = kMaxTopLogprobs;
    h_params[1].bias_slice = {
        .offset = row1_bias_offset,
        .count = static_cast<int32_t>(h_bias_row1.size()),
    };

    DevBuf<float> d_logits_fused(h_logits);
    DevBuf<DeviceSamplingRowParams> d_params(h_params);
    DevBuf<LogitBiasEntry> d_bias(h_bias_flat);
    DevBuf<SamplingTokenResult> d_res_fused(kRows);
    DevBuf<uint8_t> d_scratch(sampling_scratch_bytes(kRows));

    d_res_fused.fill_sentinel(kSentinelByte, stream.handle);

    {
        warp::PdlScope pdl;
        ASSERT_EQ(sample_post_lm_head_fused_f32(d_logits_fused.ptr, d_params.ptr, d_bias.ptr,
                                                d_res_fused.ptr, d_scratch.ptr, d_scratch.bytes(),
                                                kRows, kDefaultVocab, kMaxTopLogprobs,
                                                kDefaultSoftcap, stream.handle),
                  WARP_OK);
    }
    ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

    const std::vector<SamplingTokenResult> fused = d_res_fused.download(stream.handle);

    // Row 0 must pick kTokC (post-softcap +50 beats softcapped ~29.924) and exclude kTokA.
    EXPECT_EQ(fused[0].sampled_id, kTokC);
    for (uint32_t k = 0U; k < fused[0].top_count; ++k) {
        EXPECT_NE(fused[0].top_entries[k].token_id, kTokA);
    }
    // Row 1 must pick token 730 (+40 bias in overflow path).
    EXPECT_EQ(fused[1].sampled_id, 730);

    for (int r = 0; r < kRows; ++r) {
        const auto& biases = (r == 0) ? h_bias_row0 : h_bias_row1;
        const OracleRow ref = compute_fp64_oracle(
            h_logits.data() + (static_cast<size_t>(r) * static_cast<size_t>(kDefaultVocab)),
            kDefaultVocab, kDefaultSoftcap, biases, (r == 0) ? &h_mask_row0 : nullptr,
            kMaxTopLogprobs);

        EXPECT_EQ(fused[static_cast<size_t>(r)].sampled_id, ref.argmax_id);
        EXPECT_NEAR(fused[static_cast<size_t>(r)].sampled_logprob,
                    static_cast<float>(ref.max_logit - ref.lse), kLogprobTol);
        EXPECT_EQ(fused[static_cast<size_t>(r)].top_count, ref.top_entries.size());
        for (uint32_t k = 0U; k < fused[static_cast<size_t>(r)].top_count; ++k) {
            EXPECT_EQ(fused[static_cast<size_t>(r)].top_entries[k].token_id,
                      ref.top_entries[k].first);
            EXPECT_NEAR(fused[static_cast<size_t>(r)].top_entries[k].logprob,
                        static_cast<float>(ref.top_entries[k].second), kLogprobTol);
        }
    }

    // Now clear bit kTokC in row 0 bitmask -> must fall back cleanly to kTokB (post-softcap).
    h_mask_row0[static_cast<size_t>(kTokC >> 5)] &= ~(1U << static_cast<uint32_t>(kTokC & 31));
    d_mask_row0.upload(h_mask_row0, stream.handle);
    d_res_fused.fill_sentinel(kSentinelByte, stream.handle);

    ASSERT_EQ(sample_post_lm_head_fused_f32(d_logits_fused.ptr, d_params.ptr, d_bias.ptr,
                                            d_res_fused.ptr, d_scratch.ptr, d_scratch.bytes(),
                                            kRows, kDefaultVocab, kMaxTopLogprobs, kDefaultSoftcap,
                                            stream.handle),
              WARP_OK);
    ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
    const std::vector<SamplingTokenResult> masked = d_res_fused.download(stream.handle);
    EXPECT_EQ(masked[0].sampled_id, kTokB);
}

TEST(SamplingGpuTest, ForcedTokenEmitsExactLogprobAndTop20) {
    StreamGuard stream;
    uint32_t rng = 0x99887766U;
    constexpr int kRows = 2;

    const std::vector<float> h_logits =
        make_rand_logits(static_cast<size_t>(kRows) * static_cast<size_t>(kDefaultVocab), rng);

    const size_t mask_words = static_cast<size_t>((kDefaultVocab + 31) / 32);
    std::vector<uint32_t> h_mask_row1(mask_words, 0xFFFFFFFFU);
    constexpr int32_t kForcedRow0 = 42424;
    constexpr int32_t kForcedRow1 = 101;
    h_mask_row1[static_cast<size_t>(kForcedRow1 >> 5)] &=
        ~(1U << static_cast<uint32_t>(kForcedRow1 & 31));
    DevBuf<uint32_t> d_mask_row1(h_mask_row1);

    std::vector<DeviceSamplingRowParams> h_params(kRows);
    h_params[0].temperature = 0.9F;
    h_params[0].top_logprobs = kMaxTopLogprobs;
    h_params[0].forced_token_id = kForcedRow0;

    h_params[1].temperature = 0.0F;
    h_params[1].top_logprobs = kMaxTopLogprobs;
    h_params[1].forced_token_id = kForcedRow1;
    h_params[1].d_bitmask = d_mask_row1.ptr;

    DevBuf<float> d_logits(h_logits);
    DevBuf<DeviceSamplingRowParams> d_params(h_params);
    DevBuf<SamplingTokenResult> d_results(kRows);
    DevBuf<uint8_t> d_scratch(sampling_scratch_bytes(kRows));
    d_results.fill_sentinel(kSentinelByte, stream.handle);

    ASSERT_EQ(sample_post_lm_head_fused_f32(d_logits.ptr, d_params.ptr, nullptr, d_results.ptr,
                                            d_scratch.ptr, d_scratch.bytes(), kRows, kDefaultVocab,
                                            kMaxTopLogprobs, kDefaultSoftcap, stream.handle),
              WARP_OK);
    ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

    const std::vector<SamplingTokenResult> res = d_results.download(stream.handle);

    // Row 0: unmasked forced token.
    const OracleRow ref0 = compute_fp64_oracle(h_logits.data(), kDefaultVocab, kDefaultSoftcap, {},
                                               nullptr, kMaxTopLogprobs);
    EXPECT_EQ(res[0].sampled_id, kForcedRow0);
    EXPECT_NEAR(res[0].sampled_logprob,
                static_cast<float>(ref0.transformed[static_cast<size_t>(kForcedRow0)] - ref0.lse),
                kLogprobTol);
    EXPECT_EQ(res[0].top_count, kMaxTopLogprobs);
    for (uint32_t k = 0U; k < kMaxTopLogprobs; ++k) {
        EXPECT_EQ(res[0].top_entries[k].token_id, ref0.top_entries[k].first);
        EXPECT_NEAR(res[0].top_entries[k].logprob, static_cast<float>(ref0.top_entries[k].second),
                    kLogprobTol);
    }

    // Row 1: masked forced token must report -INFINITY (never NaN) while still returning top-20.
    const OracleRow ref1 = compute_fp64_oracle(h_logits.data() + kDefaultVocab, kDefaultVocab,
                                               kDefaultSoftcap, {}, &h_mask_row1, kMaxTopLogprobs);
    EXPECT_EQ(res[1].sampled_id, kForcedRow1);
    EXPECT_TRUE(std::isinf(res[1].sampled_logprob) && res[1].sampled_logprob < 0.0F);
    EXPECT_FALSE(std::isnan(res[1].sampled_logprob));
    EXPECT_EQ(res[1].top_count, kMaxTopLogprobs);
    for (uint32_t k = 0U; k < kMaxTopLogprobs; ++k) {
        EXPECT_EQ(res[1].top_entries[k].token_id, ref1.top_entries[k].first);
    }

    // Forced rows must leave logits strictly read-only.
    const std::vector<float> h_logits_after = d_logits.download(stream.handle);
    EXPECT_EQ(std::memcmp(h_logits.data(), h_logits_after.data(), h_logits.size() * sizeof(float)),
              0);
}

TEST(SamplingGpuTest, BitmaskSingleAllowedStandaloneAndAllZeroRedControl) {
    StreamGuard stream;
    uint32_t rng = 0x31415926U;
    const size_t mask_words = static_cast<size_t>((kDefaultVocab + 31) / 32);

    // 1. Single allowed bit forces that token for both T=0 and T>0; all-zero bitmask red control.
    {
        constexpr int kRows = 3;
        constexpr int32_t kOnlyTok = 131073;
        const std::vector<float> h_logits =
            make_rand_logits(static_cast<size_t>(kRows) * static_cast<size_t>(kDefaultVocab), rng);

        std::vector<uint32_t> h_single_mask(mask_words, 0U);
        h_single_mask[static_cast<size_t>(kOnlyTok >> 5)] = 1U
                                                            << static_cast<uint32_t>(kOnlyTok & 31);
        std::vector<uint32_t> h_zero_mask(mask_words, 0U);

        DevBuf<uint32_t> d_single_mask(h_single_mask);
        DevBuf<uint32_t> d_zero_mask(h_zero_mask);

        std::vector<DeviceSamplingRowParams> h_params(kRows);
        h_params[0].temperature = 0.0F;
        h_params[0].top_logprobs = 5U;
        h_params[0].d_bitmask = d_single_mask.ptr;

        h_params[1].temperature = 0.8F;
        h_params[1].top_k = 50;
        h_params[1].top_p = 0.9F;
        h_params[1].min_p = 0.05F;
        h_params[1].seed = 77ULL;
        h_params[1].step_idx = 3ULL;
        h_params[1].top_logprobs = 5U;
        h_params[1].d_bitmask = d_single_mask.ptr;

        // Red control: all-zero bitmask.
        h_params[2].temperature = 0.8F;
        h_params[2].top_logprobs = 5U;
        h_params[2].d_bitmask = d_zero_mask.ptr;

        DevBuf<float> d_logits(h_logits);
        DevBuf<DeviceSamplingRowParams> d_params(h_params);
        DevBuf<SamplingTokenResult> d_results(kRows);
        DevBuf<uint8_t> d_scratch(sampling_scratch_bytes(kRows));
        d_results.fill_sentinel(kSentinelByte, stream.handle);

        ASSERT_EQ(sample_post_lm_head_fused_f32(d_logits.ptr, d_params.ptr, nullptr, d_results.ptr,
                                                d_scratch.ptr, d_scratch.bytes(), kRows,
                                                kDefaultVocab, 5U, kDefaultSoftcap, stream.handle),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

        const std::vector<SamplingTokenResult> res = d_results.download(stream.handle);

        EXPECT_EQ(res[0].sampled_id, kOnlyTok);
        EXPECT_NEAR(res[0].sampled_logprob, 0.0F, kLogprobTol);
        EXPECT_EQ(res[0].top_count, 1U);
        EXPECT_EQ(res[0].top_entries[0].token_id, kOnlyTok);
        EXPECT_NEAR(res[0].top_entries[0].logprob, 0.0F, kLogprobTol);
        expect_unused_top_entries_clean(res[0]);

        EXPECT_EQ(res[1].sampled_id, kOnlyTok);
        EXPECT_NEAR(res[1].sampled_logprob, 0.0F, kLogprobTol);
        EXPECT_EQ(res[1].top_count, 1U);
        expect_unused_top_entries_clean(res[1]);

        // All-zero bitmask red control: clean sentinel, zero NaN, zero invalid token ID.
        EXPECT_EQ(res[2].sampled_id, -1);
        EXPECT_TRUE(std::isinf(res[2].sampled_logprob) && res[2].sampled_logprob < 0.0F);
        EXPECT_FALSE(std::isnan(res[2].sampled_logprob));
        EXPECT_EQ(res[2].top_count, 0U);
        expect_unused_top_entries_clean(res[2]);
    }

    // 2. Standalone apply_token_bitmask_inplace_f32 (nullptr no-op + mixed row pointers).
    {
        constexpr int kRows = 2;
        constexpr int kVocab = 4099;
        const size_t small_words = static_cast<size_t>((kVocab + 31) / 32);
        const std::vector<float> h_logits =
            make_rand_logits(static_cast<size_t>(kRows) * static_cast<size_t>(kVocab), rng);
        DevBuf<float> d_logits(h_logits);

        // nullptr outer array is a clean no-op.
        ASSERT_EQ(
            apply_token_bitmask_inplace_f32(d_logits.ptr, nullptr, kRows, kVocab, stream.handle),
            WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
        const std::vector<float> after_noop = d_logits.download(stream.handle);
        EXPECT_EQ(std::memcmp(h_logits.data(), after_noop.data(), h_logits.size() * sizeof(float)),
                  0);

        // Row 0 unmasked (nullptr), Row 1 keeps only even token IDs.
        std::vector<uint32_t> h_even_mask(small_words, 0x55555555U);
        DevBuf<uint32_t> d_even_mask(h_even_mask);
        const std::vector<const uint32_t*> h_ptrs = {nullptr, d_even_mask.ptr};
        DevBuf<const uint32_t*> d_ptrs(h_ptrs);

        {
            warp::PdlScope pdl;
            ASSERT_EQ(apply_token_bitmask_inplace_f32(d_logits.ptr, d_ptrs.ptr, kRows, kVocab,
                                                      stream.handle),
                      WARP_OK);
        }
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

        const std::vector<float> after_mask = d_logits.download(stream.handle);
        for (int i = 0; i < kVocab; ++i) {
            EXPECT_EQ(after_mask[static_cast<size_t>(i)], h_logits[static_cast<size_t>(i)]);
            const float row1_v = after_mask[static_cast<size_t>(kVocab + i)];
            if ((i & 1) == 0) {
                EXPECT_EQ(row1_v, h_logits[static_cast<size_t>(kVocab + i)]);
            } else {
                EXPECT_TRUE(std::isinf(row1_v) && row1_v < 0.0F);
            }
        }
    }
}

TEST(SamplingGpuTest, StochasticBatchInvarianceAndDistributionSupport) {
    StreamGuard stream;
    uint32_t rng = 0xDEADBEEFU;

    // 1. Batch-invariance: rows=1 vs each row i of rows=4 with identical (seed, step_idx).
    {
        constexpr int kBatch = 4;
        const std::vector<float> h_logits_batch =
            make_rand_logits(static_cast<size_t>(kBatch) * static_cast<size_t>(kDefaultVocab), rng);

        DevBuf<uint8_t> d_scratch(sampling_scratch_bytes(kBatch));
        DevBuf<SamplingTokenResult> d_res_batch(kBatch);
        DevBuf<SamplingTokenResult> d_res_single(1U);

        for (uint64_t step = 0ULL; step < 3ULL; ++step) {
            std::vector<DeviceSamplingRowParams> h_params(kBatch);
            for (int r = 0; r < kBatch; ++r) {
                auto& p = h_params[static_cast<size_t>(r)];
                p.temperature = 0.85F;
                p.top_k = 40;
                p.top_p = 0.90F;
                p.min_p = 0.02F;
                p.seed = 0xABCD0000ULL + static_cast<uint64_t>(r);
                p.step_idx = step;
                p.top_logprobs = kMaxTopLogprobs;
            }

            DevBuf<float> d_logits_batch(h_logits_batch);
            DevBuf<DeviceSamplingRowParams> d_params_batch(h_params);
            d_res_batch.fill_sentinel(kSentinelByte, stream.handle);

            ASSERT_EQ(sample_post_lm_head_fused_f32(
                          d_logits_batch.ptr, d_params_batch.ptr, nullptr, d_res_batch.ptr,
                          d_scratch.ptr, d_scratch.bytes(), kBatch, kDefaultVocab, kMaxTopLogprobs,
                          kDefaultSoftcap, stream.handle),
                      WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
            const std::vector<SamplingTokenResult> res_batch = d_res_batch.download(stream.handle);

            for (int r = 0; r < kBatch; ++r) {
                std::vector<float> single_row(
                    h_logits_batch.begin() +
                        (static_cast<ptrdiff_t>(r) * static_cast<ptrdiff_t>(kDefaultVocab)),
                    h_logits_batch.begin() +
                        (static_cast<ptrdiff_t>(r + 1) * static_cast<ptrdiff_t>(kDefaultVocab)));
                DevBuf<float> d_logits_single(single_row);
                DevBuf<DeviceSamplingRowParams> d_param_single(
                    std::vector<DeviceSamplingRowParams>{h_params[static_cast<size_t>(r)]});
                d_res_single.fill_sentinel(kSentinelByte, stream.handle);

                ASSERT_EQ(sample_post_lm_head_fused_f32(
                              d_logits_single.ptr, d_param_single.ptr, nullptr, d_res_single.ptr,
                              d_scratch.ptr, d_scratch.bytes(), 1, kDefaultVocab, kMaxTopLogprobs,
                              kDefaultSoftcap, stream.handle),
                          WARP_OK);
                ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
                const SamplingTokenResult res_single = d_res_single.download(stream.handle)[0];

                expect_results_bit_equal(res_batch[static_cast<size_t>(r)], res_single);
            }
        }
    }

    // 2. Support guarantees: top_k=5, min_p=0.25, top_p=0.60, masked exclusion, and tied top_k+top_p.
    {
        constexpr int kVocab = 2048;
        std::vector<float> h_logits(kVocab, -20.0F);
        // Top-5 tokens with known logits so support sets are crystal clear.
        // probs at T=1.0: exp(0)=1, exp(-0.2)=0.8187, exp(-0.5)=0.6065, exp(-1.0)=0.3679,
        // exp(-2.0)=0.1353; token 5 is masked to -INF even though raw logit is huge!
        h_logits[10] = 10.0F;
        h_logits[20] = 9.8F;
        h_logits[30] = 9.5F;
        h_logits[40] = 9.0F;
        h_logits[50] = 8.0F;
        h_logits[60] = 7.0F;
        h_logits[5] = 50.0F; // Will be masked by bitmask -> must NEVER be sampled!

        const size_t mask_words = static_cast<size_t>((kVocab + 31) / 32);
        std::vector<uint32_t> h_mask(mask_words, 0xFFFFFFFFU);
        h_mask[0] &= ~(1U << 5U);
        DevBuf<uint32_t> d_mask(h_mask);

        DevBuf<uint8_t> d_scratch(sampling_scratch_bytes(1));
        DevBuf<SamplingTokenResult> d_res(1U);

        // 2a. top_k = 5
        std::set<int32_t> seen_topk;
        const std::set<int32_t> allowed_topk = {10, 20, 30, 40, 50};
        for (uint64_t step = 0ULL; step < 64ULL; ++step) {
            DevBuf<float> d_logits(h_logits);
            DeviceSamplingRowParams p{};
            p.temperature = 1.0F;
            p.top_k = 5;
            p.seed = 12345ULL;
            p.step_idx = step;
            p.d_bitmask = d_mask.ptr;
            DevBuf<DeviceSamplingRowParams> d_p(std::vector<DeviceSamplingRowParams>{p});

            ASSERT_EQ(sample_post_lm_head_fused_f32(d_logits.ptr, d_p.ptr, nullptr, d_res.ptr,
                                                    d_scratch.ptr, d_scratch.bytes(), 1, kVocab, 0U,
                                                    0.0F, stream.handle),
                      WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
            const int32_t tok = d_res.download(stream.handle)[0].sampled_id;
            EXPECT_NE(tok, 5);
            EXPECT_TRUE(allowed_topk.contains(tok)) << "step=" << step << " tok=" << tok;
            seen_topk.insert(tok);
        }
        EXPECT_GE(seen_topk.size(), 3U);

        // 2b. min_p = 0.25 -> keeps tokens with exp(x - 10) >= 0.25 => {10, 20, 30, 40}
        const std::set<int32_t> allowed_minp = {10, 20, 30, 40};
        for (uint64_t step = 0ULL; step < 64ULL; ++step) {
            DevBuf<float> d_logits(h_logits);
            DeviceSamplingRowParams p{};
            p.temperature = 1.0F;
            p.min_p = 0.25F;
            p.seed = 23456ULL;
            p.step_idx = step;
            p.d_bitmask = d_mask.ptr;
            DevBuf<DeviceSamplingRowParams> d_p(std::vector<DeviceSamplingRowParams>{p});

            ASSERT_EQ(sample_post_lm_head_fused_f32(d_logits.ptr, d_p.ptr, nullptr, d_res.ptr,
                                                    d_scratch.ptr, d_scratch.bytes(), 1, kVocab, 0U,
                                                    0.0F, stream.handle),
                      WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
            const int32_t tok = d_res.download(stream.handle)[0].sampled_id;
            EXPECT_TRUE(allowed_minp.contains(tok)) << "step=" << step << " tok=" << tok;
        }

        // 2c. top_p = 0.60 -> total weight ~2.978; top-2 = 1.819 (61.1% >= 60%) => {10, 20}
        const std::set<int32_t> allowed_topp = {10, 20};
        std::set<int32_t> seen_topp;
        for (uint64_t step = 0ULL; step < 64ULL; ++step) {
            DevBuf<float> d_logits(h_logits);
            DeviceSamplingRowParams p{};
            p.temperature = 1.0F;
            p.top_p = 0.60F;
            p.seed = 34567ULL;
            p.step_idx = step;
            p.d_bitmask = d_mask.ptr;
            DevBuf<DeviceSamplingRowParams> d_p(std::vector<DeviceSamplingRowParams>{p});

            ASSERT_EQ(sample_post_lm_head_fused_f32(d_logits.ptr, d_p.ptr, nullptr, d_res.ptr,
                                                    d_scratch.ptr, d_scratch.bytes(), 1, kVocab, 0U,
                                                    0.0F, stream.handle),
                      WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
            const int32_t tok = d_res.download(stream.handle)[0].sampled_id;
            EXPECT_TRUE(allowed_topp.contains(tok)) << "step=" << step << " tok=" << tok;
            seen_topp.insert(tok);
        }
        EXPECT_EQ(seen_topp.size(), 2U);

        // 2d. All-tied logits (128 identical values) with top_k=10 and top_p=0.5 -> strictly {0..4}
        const std::vector<float> h_tied(128U, 5.0F);
        std::set<int32_t> seen_tied;
        for (uint64_t step = 0ULL; step < 64ULL; ++step) {
            DevBuf<float> d_logits(h_tied);
            DeviceSamplingRowParams p{};
            p.temperature = 1.0F;
            p.top_k = 10;
            p.top_p = 0.5F;
            p.seed = 45678ULL;
            p.step_idx = step;
            DevBuf<DeviceSamplingRowParams> d_p(std::vector<DeviceSamplingRowParams>{p});

            ASSERT_EQ(sample_post_lm_head_fused_f32(d_logits.ptr, d_p.ptr, nullptr, d_res.ptr,
                                                    d_scratch.ptr, d_scratch.bytes(), 1, 128, 0U,
                                                    0.0F, stream.handle),
                      WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
            const int32_t tok = d_res.download(stream.handle)[0].sampled_id;
            EXPECT_GE(tok, 0);
            EXPECT_LT(tok, 5) << "step=" << step << " tok=" << tok;
            seen_tied.insert(tok);
        }
        EXPECT_EQ(seen_tied.size(), 5U);
    }
}

TEST(SamplingGpuTest, ForcedTargetLogprobsParityVocab262kRows16) {
    StreamGuard stream;
    uint32_t rng = 0x76543210U;
    constexpr int kRows = 16;

    const std::vector<float> h_logits =
        make_rand_logits(static_cast<size_t>(kRows) * static_cast<size_t>(kDefaultVocab), rng);
    std::vector<int32_t> h_targets(kRows);
    for (int r = 0; r < kRows - 2; ++r) {
        h_targets[static_cast<size_t>(r)] =
            static_cast<int32_t>(xorshift32(rng) % static_cast<uint32_t>(kDefaultVocab));
    }
    // Out-of-range targets on last 2 rows must return -INFINITY (non-NaN).
    h_targets[kRows - 2] = -1;
    h_targets[kRows - 1] = kDefaultVocab;

    DevBuf<float> d_logits(h_logits);
    DevBuf<int32_t> d_targets(h_targets);
    DevBuf<ForcedScoreRowOutput> d_out(kRows);
    DevBuf<uint8_t> d_scratch(sampling_scratch_bytes(kRows));

    for (const float softcap : {kDefaultSoftcap, 0.0F}) {
        d_out.fill_sentinel(kSentinelByte, stream.handle);
        d_scratch.fill_sentinel(kSentinelByte, stream.handle);

        {
            warp::PdlScope pdl;
            ASSERT_EQ(forced_target_logprobs_f32(d_logits.ptr, d_targets.ptr, d_out.ptr,
                                                 d_scratch.ptr, d_scratch.bytes(), kRows,
                                                 kDefaultVocab, softcap, stream.handle),
                      WARP_OK);
        }
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

        const std::vector<ForcedScoreRowOutput> out = d_out.download(stream.handle);
        for (int r = 0; r < kRows; ++r) {
            const OracleRow ref = compute_fp64_oracle(
                h_logits.data() + (static_cast<size_t>(r) * static_cast<size_t>(kDefaultVocab)),
                kDefaultVocab, softcap, {}, nullptr, 0U);
            const ForcedScoreRowOutput& got = out[static_cast<size_t>(r)];

            EXPECT_EQ(got.argmax_id, ref.argmax_id) << "softcap=" << softcap << " r=" << r;
            EXPECT_NEAR(got.max_logit, static_cast<float>(ref.max_logit), kLogprobTol);
            EXPECT_EQ(got.reserved, 0);

            const int32_t tid = h_targets[static_cast<size_t>(r)];
            if (tid >= 0 && tid < kDefaultVocab) {
                const double ref_lp = ref.transformed[static_cast<size_t>(tid)] - ref.lse;
                EXPECT_NEAR(got.target_logprob, static_cast<float>(ref_lp), kLogprobTol)
                    << "softcap=" << softcap << " r=" << r;
            } else {
                EXPECT_TRUE(std::isinf(got.target_logprob) && got.target_logprob < 0.0F);
                EXPECT_FALSE(std::isnan(got.target_logprob));
            }
        }
    }

    // forced_target_logprobs_f32 must leave logits strictly read-only.
    const std::vector<float> h_logits_after = d_logits.download(stream.handle);
    EXPECT_EQ(std::memcmp(h_logits.data(), h_logits_after.data(), h_logits.size() * sizeof(float)),
              0);
}

TEST(SamplingGpuTest, CudaGraphCaptureAndReplayBitExact) {
    StreamGuard stream;
    uint32_t rng = 0x11223344U;
    constexpr int kRows = 2;

    const std::vector<float> h_logits_init =
        make_rand_logits(static_cast<size_t>(kRows) * static_cast<size_t>(kDefaultVocab), rng);
    const std::vector<float> h_logits_replay =
        make_rand_logits(static_cast<size_t>(kRows) * static_cast<size_t>(kDefaultVocab), rng);

    std::vector<DeviceSamplingRowParams> h_params_replay(kRows);
    h_params_replay[0].temperature = 0.0F;
    h_params_replay[0].top_logprobs = kMaxTopLogprobs;

    h_params_replay[1].temperature = 0.8F;
    h_params_replay[1].top_k = 32;
    h_params_replay[1].top_p = 0.9F;
    h_params_replay[1].min_p = 0.05F;
    h_params_replay[1].seed = 9001ULL;
    h_params_replay[1].step_idx = 17ULL;
    h_params_replay[1].top_logprobs = kMaxTopLogprobs;

    DevBuf<uint8_t> d_scratch(sampling_scratch_bytes(kRows));

    // 1. Capture & replay Gate C Fused path (PdlScope + sample_post_lm_head_fused_f32).
    {
        DevBuf<float> d_logits_graph(h_logits_init);
        DevBuf<DeviceSamplingRowParams> d_params_graph(h_params_replay);
        DevBuf<SamplingTokenResult> d_res_graph(kRows);

        ScopedCudaGraph graph;
        ScopedCudaGraphExec exec;
        ASSERT_EQ(cudaStreamBeginCapture(stream.handle, cudaStreamCaptureModeThreadLocal),
                  cudaSuccess);
        {
            warp::PdlScope pdl;
            ASSERT_EQ(sample_post_lm_head_fused_f32(
                          d_logits_graph.ptr, d_params_graph.ptr, nullptr, d_res_graph.ptr,
                          d_scratch.ptr, d_scratch.bytes(), kRows, kDefaultVocab, kMaxTopLogprobs,
                          kDefaultSoftcap, stream.handle),
                      WARP_OK);
        }
        ASSERT_EQ(cudaStreamEndCapture(stream.handle, &graph.handle), cudaSuccess);
        ASSERT_EQ(cudaGraphInstantiate(&exec.handle, graph.handle, 0ULL), cudaSuccess);

        // Replay with fresh logits.
        d_logits_graph.upload(h_logits_replay, stream.handle);
        d_res_graph.fill_sentinel(kSentinelByte, stream.handle);
        ASSERT_EQ(cudaGraphLaunch(exec.handle, stream.handle), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
        const std::vector<SamplingTokenResult> res_graph = d_res_graph.download(stream.handle);

        // Eager reference on identical inputs.
        DevBuf<float> d_logits_eager(h_logits_replay);
        DevBuf<SamplingTokenResult> d_res_eager(kRows);
        d_res_eager.fill_sentinel(kSentinelByte, stream.handle);
        {
            warp::PdlScope pdl;
            ASSERT_EQ(sample_post_lm_head_fused_f32(
                          d_logits_eager.ptr, d_params_graph.ptr, nullptr, d_res_eager.ptr,
                          d_scratch.ptr, d_scratch.bytes(), kRows, kDefaultVocab, kMaxTopLogprobs,
                          kDefaultSoftcap, stream.handle),
                      WARP_OK);
        }
        ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
        const std::vector<SamplingTokenResult> res_eager = d_res_eager.download(stream.handle);

        for (int r = 0; r < kRows; ++r) {
            expect_results_bit_equal(res_graph[static_cast<size_t>(r)],
                                     res_eager[static_cast<size_t>(r)]);
        }
    }
}

TEST(SamplingGpuTest, MixedBatchLogitSafeResampleMatchesFreshMasked) {
    StreamGuard stream;
    uint32_t rng = 0x51A09C23U;
    constexpr int kRows = 2;

    std::vector<float> h_logits =
        make_rand_logits(static_cast<size_t>(kRows) * static_cast<size_t>(kDefaultVocab), rng);

    // Inject high logits + post-softcap bias on both rows so double-softcap or double-bias would
    // dramatically shift argmax / stochastic distribution / logprobs if not skipped cleanly.
    h_logits[1234] = 80.0F;
    h_logits[5678] = 60.0F;
    h_logits[static_cast<size_t>(kDefaultVocab) + 4321U] = 75.0F;
    h_logits[static_cast<size_t>(kDefaultVocab) + 8765U] = 65.0F;
    h_logits[static_cast<size_t>(kDefaultVocab) + 9999U] = 64.5F;

    const std::vector<LogitBiasEntry> h_bias_row0 = {
        {.token_id = 1234, .bias = 12.5F},
        {.token_id = 5678, .bias = 8.0F},
        {.token_id = 77, .bias = -std::numeric_limits<float>::infinity()},
    };
    const std::vector<LogitBiasEntry> h_bias_row1 = {
        {.token_id = 4321, .bias = 14.0F},
        {.token_id = 8765, .bias = 11.0F},
        {.token_id = 9999, .bias = 10.5F},
        {.token_id = 88, .bias = -std::numeric_limits<float>::infinity()},
    };

    std::vector<LogitBiasEntry> h_bias_flat = h_bias_row0;
    const auto row1_bias_offset = static_cast<int32_t>(h_bias_flat.size());
    h_bias_flat.insert(h_bias_flat.end(), h_bias_row1.begin(), h_bias_row1.end());

    // Pass 1: unmasked mixed batch (row 0 greedy T == 0, row 1 stochastic T > 0).
    std::vector<DeviceSamplingRowParams> h_params(kRows);
    h_params[0].temperature = 0.0F;
    h_params[0].top_logprobs = kMaxTopLogprobs;
    h_params[0].bias_slice = {.offset = 0, .count = static_cast<int32_t>(h_bias_row0.size())};

    h_params[1].temperature = 0.85F;
    h_params[1].top_k = 40;
    h_params[1].top_p = 0.90F;
    h_params[1].min_p = 0.02F;
    h_params[1].seed = 0x900DF00DULL;
    h_params[1].step_idx = 11ULL;
    h_params[1].top_logprobs = kMaxTopLogprobs;
    h_params[1].bias_slice = {
        .offset = row1_bias_offset,
        .count = static_cast<int32_t>(h_bias_row1.size()),
    };

    DevBuf<float> d_logits_resample(h_logits);
    DevBuf<DeviceSamplingRowParams> d_params(h_params);
    DevBuf<LogitBiasEntry> d_bias(h_bias_flat);
    DevBuf<SamplingTokenResult> d_results(kRows);
    DevBuf<uint8_t> d_scratch(sampling_scratch_bytes(kRows));

    d_results.fill_sentinel(kSentinelByte, stream.handle);
    ASSERT_EQ(sample_post_lm_head_fused_f32(d_logits_resample.ptr, d_params.ptr, d_bias.ptr,
                                            d_results.ptr, d_scratch.ptr, d_scratch.bytes(), kRows,
                                            kDefaultVocab, kMaxTopLogprobs, kDefaultSoftcap,
                                            stream.handle),
              WARP_OK);
    ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
    const std::vector<SamplingTokenResult> pass1 = d_results.download(stream.handle);
    ASSERT_GE(pass1[0].sampled_id, 0);
    ASSERT_GE(pass1[1].sampled_id, 0);

    // Build bitmasks rejecting each row's pass-1 winner.
    const size_t mask_words = static_cast<size_t>((kDefaultVocab + 31) / 32);
    std::vector<uint32_t> h_mask0(mask_words, 0xFFFFFFFFU);
    std::vector<uint32_t> h_mask1(mask_words, 0xFFFFFFFFU);
    h_mask0[static_cast<size_t>(pass1[0].sampled_id >> 5)] &=
        ~(1U << static_cast<uint32_t>(pass1[0].sampled_id & 31));
    h_mask1[static_cast<size_t>(pass1[1].sampled_id >> 5)] &=
        ~(1U << static_cast<uint32_t>(pass1[1].sampled_id & 31));
    DevBuf<uint32_t> d_mask0(h_mask0);
    DevBuf<uint32_t> d_mask1(h_mask1);

    // Pass 2: single mixed-batch resample on the SAME d_logits_resample buffer.
    // Row 0 (T == 0) logits were untouched -> flags = 0U.
    // Row 1 (T > 0) logits were mutated in-place in pass 1 -> flags = kSampleFlagPretransformed.
    std::vector<DeviceSamplingRowParams> h_params_pass2 = h_params;
    h_params_pass2[0].d_bitmask = d_mask0.ptr;
    h_params_pass2[0].flags = 0U;
    h_params_pass2[1].d_bitmask = d_mask1.ptr;
    h_params_pass2[1].flags = kSampleFlagPretransformed;
    d_params.upload(h_params_pass2, stream.handle);

    d_results.fill_sentinel(kSentinelByte, stream.handle);
    {
        warp::PdlScope pdl;
        ASSERT_EQ(sample_post_lm_head_fused_f32(d_logits_resample.ptr, d_params.ptr, d_bias.ptr,
                                                d_results.ptr, d_scratch.ptr, d_scratch.bytes(),
                                                kRows, kDefaultVocab, kMaxTopLogprobs,
                                                kDefaultSoftcap, stream.handle),
                  WARP_OK);
    }
    ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
    const std::vector<SamplingTokenResult> pass2 = d_results.download(stream.handle);

    // Fresh 1-pass masked reference on untouched original logits (flags = 0U on both rows).
    std::vector<DeviceSamplingRowParams> h_params_fresh = h_params;
    h_params_fresh[0].d_bitmask = d_mask0.ptr;
    h_params_fresh[0].flags = 0U;
    h_params_fresh[1].d_bitmask = d_mask1.ptr;
    h_params_fresh[1].flags = 0U;

    DevBuf<float> d_logits_fresh(h_logits);
    DevBuf<DeviceSamplingRowParams> d_params_fresh(h_params_fresh);
    DevBuf<SamplingTokenResult> d_results_fresh(kRows);
    d_results_fresh.fill_sentinel(kSentinelByte, stream.handle);

    ASSERT_EQ(sample_post_lm_head_fused_f32(d_logits_fresh.ptr, d_params_fresh.ptr, d_bias.ptr,
                                            d_results_fresh.ptr, d_scratch.ptr, d_scratch.bytes(),
                                            kRows, kDefaultVocab, kMaxTopLogprobs, kDefaultSoftcap,
                                            stream.handle),
              WARP_OK);
    ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);
    const std::vector<SamplingTokenResult> fresh = d_results_fresh.download(stream.handle);

    EXPECT_NE(pass2[0].sampled_id, pass1[0].sampled_id);
    EXPECT_NE(pass2[1].sampled_id, pass1[1].sampled_id);

    // Must match fresh 1-pass masked run BIT-EXACTLY for both T == 0 and T > 0 rows.
    for (int r = 0; r < kRows; ++r) {
        expect_results_bit_equal(pass2[static_cast<size_t>(r)], fresh[static_cast<size_t>(r)]);

        const auto& biases = (r == 0) ? h_bias_row0 : h_bias_row1;
        const auto& mask = (r == 0) ? h_mask0 : h_mask1;
        const OracleRow ref = compute_fp64_oracle(
            h_logits.data() + (static_cast<size_t>(r) * static_cast<size_t>(kDefaultVocab)),
            kDefaultVocab, kDefaultSoftcap, biases, &mask, kMaxTopLogprobs);
        const SamplingTokenResult& got = pass2[static_cast<size_t>(r)];
        ASSERT_EQ(got.top_count, static_cast<uint32_t>(ref.top_entries.size()));
        for (uint32_t k = 0U; k < got.top_count; ++k) {
            EXPECT_EQ(got.top_entries[k].token_id, ref.top_entries[k].first);
            EXPECT_NEAR(got.top_entries[k].logprob, static_cast<float>(ref.top_entries[k].second),
                        kLogprobTol);
        }
        EXPECT_NEAR(
            got.sampled_logprob,
            static_cast<float>(ref.transformed[static_cast<size_t>(got.sampled_id)] - ref.lse),
            kLogprobTol);
    }
}

TEST(SamplingGpuTest, NegativeLauncherValidation) {
    StreamGuard stream;

    EXPECT_EQ(sampling_scratch_bytes(0), 0U);
    EXPECT_EQ(sampling_scratch_bytes(-4), 0U);
    const size_t req1 = sampling_scratch_bytes(1);
    ASSERT_GT(req1, 0U);
    EXPECT_EQ(req1 % kSamplingScratchAlignBytes, 0U);

    DevBuf<float> d_logits(64U);
    DevBuf<DeviceSamplingRowParams> d_params(1U);
    DevBuf<SamplingTokenResult> d_results(1U);
    DevBuf<int32_t> d_targets(1U);
    DevBuf<ForcedScoreRowOutput> d_out(1U);
    DevBuf<uint8_t> d_scratch(req1);

    // apply_token_bitmask_inplace_f32 invalid args.
    EXPECT_EQ(apply_token_bitmask_inplace_f32(nullptr, nullptr, 1, 64, stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(apply_token_bitmask_inplace_f32(d_logits.ptr, nullptr, 0, 64, stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(apply_token_bitmask_inplace_f32(d_logits.ptr, nullptr, 1, 0, stream.handle),
              WARP_ERR_INVALID_ARG);

    // sample_post_lm_head_fused_f32 invalid args.
    EXPECT_EQ(sample_post_lm_head_fused_f32(nullptr, d_params.ptr, nullptr, d_results.ptr,
                                            d_scratch.ptr, req1, 1, 64, 0U, 30.0F, stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(sample_post_lm_head_fused_f32(d_logits.ptr, nullptr, nullptr, d_results.ptr,
                                            d_scratch.ptr, req1, 1, 64, 0U, 30.0F, stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(sample_post_lm_head_fused_f32(d_logits.ptr, d_params.ptr, nullptr, nullptr,
                                            d_scratch.ptr, req1, 1, 64, 0U, 30.0F, stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(sample_post_lm_head_fused_f32(d_logits.ptr, d_params.ptr, nullptr, d_results.ptr,
                                            nullptr, req1, 1, 64, 0U, 30.0F, stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(sample_post_lm_head_fused_f32(d_logits.ptr, d_params.ptr, nullptr, d_results.ptr,
                                            d_scratch.ptr + 1, req1 - 1U, 1, 64, 0U, 30.0F,
                                            stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(sample_post_lm_head_fused_f32(d_logits.ptr, d_params.ptr, nullptr, d_results.ptr,
                                            d_scratch.ptr, req1 - 1U, 1, 64, 0U, 30.0F,
                                            stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(sample_post_lm_head_fused_f32(d_logits.ptr, d_params.ptr, nullptr, d_results.ptr,
                                            d_scratch.ptr, req1, 0, 64, 0U, 30.0F, stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(sample_post_lm_head_fused_f32(d_logits.ptr, d_params.ptr, nullptr, d_results.ptr,
                                            d_scratch.ptr, req1, 1, 0, 0U, 30.0F, stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(sample_post_lm_head_fused_f32(d_logits.ptr, d_params.ptr, nullptr, d_results.ptr,
                                            d_scratch.ptr, req1, 1, 64, kMaxTopLogprobs + 1U, 30.0F,
                                            stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(sample_post_lm_head_fused_f32(d_logits.ptr, d_params.ptr, nullptr, d_results.ptr,
                                            d_scratch.ptr, req1, 1, 64, 0U, -1.0F, stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(sample_post_lm_head_fused_f32(d_logits.ptr, d_params.ptr, nullptr, d_results.ptr,
                                            d_scratch.ptr, req1, 1, 64, 0U,
                                            std::numeric_limits<float>::quiet_NaN(), stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(sample_post_lm_head_fused_f32(d_logits.ptr, d_params.ptr, nullptr, d_results.ptr,
                                            d_scratch.ptr, req1, 1, 64, 0U,
                                            std::numeric_limits<float>::infinity(), stream.handle),
              WARP_ERR_INVALID_ARG);

    // forced_target_logprobs_f32 invalid args.
    EXPECT_EQ(forced_target_logprobs_f32(nullptr, d_targets.ptr, d_out.ptr, d_scratch.ptr, req1, 1,
                                         64, 30.0F, stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(forced_target_logprobs_f32(d_logits.ptr, nullptr, d_out.ptr, d_scratch.ptr, req1, 1,
                                         64, 30.0F, stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(forced_target_logprobs_f32(d_logits.ptr, d_targets.ptr, nullptr, d_scratch.ptr, req1,
                                         1, 64, 30.0F, stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(forced_target_logprobs_f32(d_logits.ptr, d_targets.ptr, d_out.ptr, nullptr, req1, 1,
                                         64, 30.0F, stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(forced_target_logprobs_f32(d_logits.ptr, d_targets.ptr, d_out.ptr, d_scratch.ptr,
                                         req1 - 1U, 1, 64, 30.0F, stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(forced_target_logprobs_f32(d_logits.ptr, d_targets.ptr, d_out.ptr, d_scratch.ptr,
                                         req1, 0, 64, 30.0F, stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(forced_target_logprobs_f32(d_logits.ptr, d_targets.ptr, d_out.ptr, d_scratch.ptr,
                                         req1, 1, 0, 30.0F, stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(forced_target_logprobs_f32(d_logits.ptr, d_targets.ptr, d_out.ptr, d_scratch.ptr,
                                         req1, 1, 64, -5.0F, stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(forced_target_logprobs_f32(d_logits.ptr, d_targets.ptr, d_out.ptr, d_scratch.ptr,
                                         req1, 1, 64, std::numeric_limits<float>::quiet_NaN(),
                                         stream.handle),
              WARP_ERR_INVALID_ARG);
}

} // namespace
} // namespace warp::sampling
