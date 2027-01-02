#include "warp/pdl_state.hpp"
#include "warp/sampling/sampling_gpu.hpp"
#include "warp/speculative/speculative_verify.hpp"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <utility>
#include <vector>

namespace warp::sampling {
namespace {

constexpr int kSentinelByte = 0xA5;
constexpr float kLogprobTol = 1.0e-5F;
constexpr double kBoundaryEps = 2.0e-6;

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

[[nodiscard]] int32_t sample_ref_categorical(std::span<const double> probs, float u) noexcept {
    double total = 0.0;
    int32_t last_pos = -1;
    for (size_t i = 0U; i < probs.size(); ++i) {
        if (probs[i] > 0.0) {
            total += probs[i];
            last_pos = static_cast<int32_t>(i);
        }
    }
    const double thresh = static_cast<double>(u) * total;
    double cdf = 0.0;
    for (size_t i = 0U; i < probs.size(); ++i) {
        if (probs[i] <= 0.0) {
            continue;
        }
        cdf += probs[i];
        if (cdf > thresh) {
            return static_cast<int32_t>(i);
        }
    }
    return last_pos;
}

[[nodiscard]] double compute_tvd(std::span<const uint64_t> counts, uint64_t total_trials,
                                 std::span<const double> expected_probs) noexcept {
    double l1 = 0.0;
    const auto inv_total = 1.0 / static_cast<double>(total_trials);
    for (size_t i = 0U; i < counts.size(); ++i) {
        const double emp = static_cast<double>(counts[i]) * inv_total;
        l1 += std::abs(emp - expected_probs[i]);
    }
    return 0.5 * l1;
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

void compute_target_probs_from_logits(const float* raw_logits, int rows, int vocab_size,
                                      float temperature, float softcap,
                                      const std::vector<uint32_t>* bitmask,
                                      std::vector<float>& probs_out) {
    probs_out.assign(static_cast<size_t>(rows) * static_cast<size_t>(vocab_size), 0.0F);
    std::vector<float> row_buf(static_cast<size_t>(vocab_size));
    const std::span<const uint32_t> mask_span =
        (bitmask != nullptr) ? std::span<const uint32_t>(*bitmask) : std::span<const uint32_t>{};

    for (int r = 0; r < rows; ++r) {
        const float* src = raw_logits + (static_cast<size_t>(r) * static_cast<size_t>(vocab_size));
        for (int v = 0; v < vocab_size; ++v) {
            float x = src[v];
            if (softcap > 0.0F) {
                x = softcap * std::tanh(x / softcap);
            }
            row_buf[static_cast<size_t>(v)] = x;
        }
        const std::span<float> dst(probs_out.data() +
                                       (static_cast<size_t>(r) * static_cast<size_t>(vocab_size)),
                                   static_cast<size_t>(vocab_size));
        ASSERT_EQ(speculative::compute_masked_softmax_probs(row_buf, temperature, mask_span, dst),
                  WARP_OK);
    }
}

[[nodiscard]] speculative::VerifyDecision
reconstruct_prefix_decision(std::span<const int32_t> draft_tokens,
                            std::span<const SpecVerifyRowOutput> gpu_rows,
                            speculative::ForcedVerifyMode forced_mode) noexcept {
    speculative::VerifyDecision dec{};
    const auto draft_len = static_cast<int>(draft_tokens.size());
    if (forced_mode == speculative::ForcedVerifyMode::ForceZeroAccept) {
        dec.accepted_count = 0;
        dec.committed_count = 1;
        dec.rejected_pos = 0;
        dec.all_drafts_accepted = false;
        dec.bonus_or_recovery_token = gpu_rows[0].token_result.sampled_id;
        dec.committed_tokens[0] = dec.bonus_or_recovery_token;
        return dec;
    }

    int accepted = 0;
    while (accepted < draft_len && gpu_rows[static_cast<size_t>(accepted)].accepted != 0U) {
        dec.committed_tokens[static_cast<size_t>(accepted)] =
            draft_tokens[static_cast<size_t>(accepted)];
        ++accepted;
    }
    const int32_t next_tok = gpu_rows[static_cast<size_t>(accepted)].token_result.sampled_id;
    dec.accepted_count = accepted;
    dec.committed_count = accepted + 1;
    dec.all_drafts_accepted = (accepted == draft_len);
    dec.rejected_pos = (accepted < draft_len) ? accepted : -1;
    dec.bonus_or_recovery_token = next_tok;
    dec.committed_tokens[static_cast<size_t>(accepted)] = next_tok;
    return dec;
}

[[nodiscard]] bool is_near_cdf_boundary(std::span<const double> weights, double u) noexcept {
    double total = 0.0;
    for (const double w : weights) {
        if (w > 0.0) {
            total += w;
        }
    }
    if (total <= 0.0) {
        return true;
    }
    const double thresh = u * total;
    double cdf = 0.0;
    for (const double w : weights) {
        if (w <= 0.0) {
            continue;
        }
        cdf += w;
        if (std::abs(cdf - thresh) < (kBoundaryEps * total)) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] bool is_prefix_near_fp_boundary(const speculative::SparseTopKVerifyParams& params) {
    const size_t draft_len = params.draft_tokens.size();
    const auto vocab_u = static_cast<size_t>(params.vocab_size);
    const auto max_k_u = static_cast<size_t>(params.max_top_k);
    std::vector<double> weights(vocab_u, 0.0);

    for (size_t j = 0U; j < draft_len; ++j) {
        const std::span<const float> p_row = params.target_probs.subspan(j * vocab_u, vocab_u);
        const int32_t draft_id = params.draft_tokens[j];
        const auto p_d = static_cast<double>(p_row[static_cast<size_t>(draft_id)]);
        const size_t row_k = params.row_topk_counts[j];

        std::vector<double> q_norm(vocab_u, 0.0);
        double sum_q = 0.0;
        if (row_k > 0U && !params.draft_topk_ids.empty()) {
            const std::span<const int32_t> row_ids =
                params.draft_topk_ids.subspan(j * max_k_u, row_k);
            const std::span<const float> row_probs =
                params.draft_topk_probs.subspan(j * max_k_u, row_k);
            for (size_t m = 0U; m < row_k; ++m) {
                if (row_ids[m] >= 0 && row_ids[m] < params.vocab_size && row_probs[m] > 0.0F) {
                    q_norm[static_cast<size_t>(row_ids[m])] += static_cast<double>(row_probs[m]);
                    sum_q += static_cast<double>(row_probs[m]);
                }
            }
            if (sum_q > 0.0) {
                for (double& q : q_norm) {
                    q /= sum_q;
                }
            }
        }

        const double q_d = q_norm[static_cast<size_t>(draft_id)];
        const bool use_pm = (row_k == 0U) || (sum_q <= 0.0) || (q_d <= 0.0);
        const double accept_prob =
            (p_d <= 0.0) ? 0.0 : (use_pm ? std::min(1.0, p_d) : std::min(1.0, p_d / q_d));

        float u_acc = 0.0F;
        float u_res = 0.0F;
        speculative::philox_uniform_pair_f32(params.seed,
                                             params.step_idx + static_cast<uint64_t>(j),
                                             speculative::kSpecVerifyPhiloxSalt, u_acc, u_res);
        if (std::abs(static_cast<double>(u_acc) - accept_prob) < kBoundaryEps) {
            return true;
        }
        if (static_cast<double>(u_acc) >= accept_prob) {
            for (size_t v = 0U; v < vocab_u; ++v) {
                if (use_pm) {
                    weights[v] =
                        (static_cast<int32_t>(v) == draft_id) ? 0.0 : static_cast<double>(p_row[v]);
                } else {
                    weights[v] = std::max(0.0, static_cast<double>(p_row[v]) - q_norm[v]);
                }
            }
            return is_near_cdf_boundary(weights, static_cast<double>(u_res));
        }
    }

    const std::span<const float> bonus_p =
        params.target_probs.subspan(draft_len * vocab_u, vocab_u);
    for (size_t v = 0U; v < vocab_u; ++v) {
        weights[v] = static_cast<double>(bonus_p[v]);
    }
    const float u_bonus = speculative::philox_uniform_f32(
        params.seed, params.step_idx + static_cast<uint64_t>(draft_len));
    return is_near_cdf_boundary(weights, static_cast<double>(u_bonus));
}

void expect_unused_top_entries_clean(const SamplingTokenResult& res) {
    ASSERT_LE(res.top_count, kMaxTopLogprobs);
    for (uint32_t k = res.top_count; k < kMaxTopLogprobs; ++k) {
        EXPECT_EQ(res.top_entries[k].token_id, -1) << "slot " << k;
        EXPECT_TRUE(std::isinf(res.top_entries[k].logprob) && res.top_entries[k].logprob < 0.0F)
            << "slot " << k;
    }
}

void expect_spec_row_bit_equal(const SpecVerifyRowOutput& a, const SpecVerifyRowOutput& b) {
    EXPECT_EQ(a.accepted, b.accepted);
    EXPECT_EQ(a.reserved, b.reserved);
    EXPECT_EQ(a.token_result.sampled_id, b.token_result.sampled_id);
    EXPECT_EQ(std::memcmp(&a.token_result.sampled_logprob, &b.token_result.sampled_logprob,
                          sizeof(float)),
              0);
    EXPECT_EQ(a.token_result.top_count, b.token_result.top_count);
    for (uint32_t k = 0U; k < kMaxTopLogprobs; ++k) {
        EXPECT_EQ(a.token_result.top_entries[k].token_id, b.token_result.top_entries[k].token_id)
            << "slot " << k;
        EXPECT_EQ(std::memcmp(&a.token_result.top_entries[k].logprob,
                              &b.token_result.top_entries[k].logprob, sizeof(float)),
                  0)
            << "slot " << k;
    }
}

// ============================================================================
// 1. CPU-vs-GPU Parity: Top-16 Full-Support, Truncated (sum(q)<1), Duplicates,
//    and Safety Fallbacks to PointMass
// ============================================================================
TEST(SpecSparseTopkGpuTest, CpuParityFullSupportTruncatedDuplicatesAndFallback) {
    StreamGuard stream;

    // 1A) Multi-token prefix (K = 4, 5 rows/trial, V = 64) across 64 independent trials
    //     mixing full-support Top-16, truncated sum(q) < 1, and -1 unused padding.
    {
        constexpr int kDraftLen = 4;
        constexpr int kRowsPerTrial = kDraftLen + 1;
        constexpr int kVocab = 64;
        constexpr int kTrials = 64;
        constexpr int kTotalRows = kTrials * kRowsPerTrial;
        constexpr float kTemp = 0.85F;
        constexpr uint32_t kTopLp = 8U;
        constexpr int kMaxK = static_cast<int>(kMaxSpecSparseTopK);

        const std::array<uint8_t, kDraftLen> row_counts = {4U, 8U, 12U, 16U};
        const std::array<double, kDraftLen> row_target_sums = {0.60, 1.00, 0.72, 1.00};

        std::vector<int32_t> h_sparse_ids(static_cast<size_t>(kDraftLen * kMaxK), -1);
        std::vector<float> h_sparse_probs(static_cast<size_t>(kDraftLen * kMaxK), 0.0F);
        std::vector<std::array<double, kVocab>> draft_q_norm(kDraftLen);

        for (int row = 0; row < kDraftLen; ++row) {
            draft_q_norm[static_cast<size_t>(row)].fill(0.0);
            const int cnt = static_cast<int>(row_counts[static_cast<size_t>(row)]);
            double raw_sum = 0.0;
            // For row 2 (cnt = 12), inject two -1 unused slots inside the active prefix.
            const int active_entries = (row == 2) ? 10 : cnt;
            for (int m = 0; m < active_entries; ++m) {
                const int32_t id = ((row * 13) + ((active_entries - 1 - m) * 3)) % kVocab;
                const float w = static_cast<float>(m + 1);
                h_sparse_ids[static_cast<size_t>((row * kMaxK) + m)] = id;
                h_sparse_probs[static_cast<size_t>((row * kMaxK) + m)] = w;
                raw_sum += static_cast<double>(w);
            }
            const double scale = row_target_sums[static_cast<size_t>(row)] / raw_sum;
            for (int m = 0; m < active_entries; ++m) {
                const size_t idx = static_cast<size_t>((row * kMaxK) + m);
                h_sparse_probs[idx] =
                    static_cast<float>(static_cast<double>(h_sparse_probs[idx]) * scale);
                const int32_t id = h_sparse_ids[idx];
                draft_q_norm[static_cast<size_t>(row)][static_cast<size_t>(id)] +=
                    static_cast<double>(h_sparse_probs[idx]) /
                    row_target_sums[static_cast<size_t>(row)];
            }
        }

        // Construct base target logits for K + 1 rows so zero-, partial-, and full-accept occur.
        std::vector<float> base_logits(static_cast<size_t>(kRowsPerTrial * kVocab), 0.0F);
        for (int row = 0; row < kRowsPerTrial; ++row) {
            double bg_sum = 0.0;
            std::array<double, kVocab> bg{};
            for (int v = 0; v < kVocab; ++v) {
                bg[static_cast<size_t>(v)] = 1.0 + static_cast<double>(((v * 7) + (row * 5)) % 11);
                bg_sum += bg[static_cast<size_t>(v)];
            }
            for (int v = 0; v < kVocab; ++v) {
                const double bg_p = bg[static_cast<size_t>(v)] / bg_sum;
                const double q_p =
                    (row < kDraftLen)
                        ? draft_q_norm[static_cast<size_t>(row)][static_cast<size_t>(v)]
                        : bg_p;
                const double p_target = (0.65 * q_p) + (0.35 * bg_p);
                base_logits[static_cast<size_t>((row * kVocab) + v)] =
                    static_cast<float>(static_cast<double>(kTemp) * std::log(p_target));
            }
        }

        std::vector<float> base_target_probs;
        ASSERT_NO_FATAL_FAILURE(compute_target_probs_from_logits(
            base_logits.data(), kRowsPerTrial, kVocab, kTemp, 0.0F, nullptr, base_target_probs));

        std::vector<float> h_logits(static_cast<size_t>(kTotalRows * kVocab));
        for (int t = 0; t < kTrials; ++t) {
            std::copy(base_logits.begin(), base_logits.end(),
                      h_logits.begin() + static_cast<ptrdiff_t>(t * kRowsPerTrial * kVocab));
        }

        DevBuf<float> d_logits(h_logits);
        DevBuf<int32_t> d_sparse_ids(h_sparse_ids);
        DevBuf<float> d_sparse_probs(h_sparse_probs);
        DevBuf<SpecVerifyRowOutput> d_out(static_cast<size_t>(kTotalRows));
        DevBuf<uint8_t> d_scratch(sampling_scratch_bytes(kTotalRows));

        std::vector<SpecVerifyRowParams> h_params(static_cast<size_t>(kTotalRows));
        std::vector<std::array<int32_t, kDraftLen>> trial_drafts(static_cast<size_t>(kTrials));
        constexpr uint64_t kSeed = 98765ULL;

        for (int t = 0; t < kTrials; ++t) {
            const uint64_t base_step = static_cast<uint64_t>(t) * 16ULL;
            for (int j = 0; j < kDraftLen; ++j) {
                const float u_d = speculative::philox_uniform_f32(
                    12345ULL, (static_cast<uint64_t>(t) * 4ULL) + static_cast<uint64_t>(j));
                const int32_t tok =
                    sample_ref_categorical(draft_q_norm[static_cast<size_t>(j)], u_d);
                trial_drafts[static_cast<size_t>(t)][static_cast<size_t>(j)] = tok;

                auto& rp = h_params[static_cast<size_t>((t * kRowsPerTrial) + j)];
                rp.sample_params.temperature = kTemp;
                rp.sample_params.top_p = 1.0F;
                rp.sample_params.seed = kSeed;
                rp.sample_params.step_idx = base_step + static_cast<uint64_t>(j);
                rp.sample_params.top_logprobs = kTopLp;
                rp.draft_token_id = tok;
                rp.reject_mode = static_cast<uint8_t>(SpecRejectMode::SparseTopK);
                rp.forced_mode = static_cast<uint8_t>(speculative::ForcedVerifyMode::Normal);
                rp.d_draft_topk_ids = d_sparse_ids.ptr + (j * kMaxK);
                rp.d_draft_topk_probs = d_sparse_probs.ptr + (j * kMaxK);
                rp.draft_topk_k = row_counts[static_cast<size_t>(j)];
            }

            // Trailing bonus row.
            auto& bp = h_params[static_cast<size_t>((t * kRowsPerTrial) + kDraftLen)];
            bp.sample_params.temperature = kTemp;
            bp.sample_params.top_p = 1.0F;
            bp.sample_params.seed = kSeed;
            bp.sample_params.step_idx = base_step + static_cast<uint64_t>(kDraftLen);
            bp.sample_params.top_logprobs = kTopLp;
            bp.draft_token_id = -1;
            bp.reject_mode = static_cast<uint8_t>(SpecRejectMode::SparseTopK);
            bp.forced_mode = static_cast<uint8_t>(speculative::ForcedVerifyMode::Normal);
            bp.draft_topk_k = 0U;
        }

        DevBuf<SpecVerifyRowParams> d_params(h_params);
        d_out.fill_sentinel(kSentinelByte, stream.handle);
        d_scratch.fill_sentinel(kSentinelByte, stream.handle);

        {
            const PdlScope pdl_scope;
            ASSERT_EQ(speculative_verify_and_resample_f32(
                          d_logits.ptr, d_params.ptr, nullptr, d_out.ptr, d_scratch.ptr,
                          d_scratch.bytes(), kTotalRows, kVocab, kTopLp, 0.0F, stream.handle),
                      WARP_OK);
        }
        const std::vector<SpecVerifyRowOutput> h_out = d_out.download(stream.handle);

        bool saw_zero_accept = false;
        bool saw_partial_accept = false;
        bool saw_full_accept = false;
        int non_boundary_checked = 0;

        for (int t = 0; t < kTrials; ++t) {
            const uint64_t base_step = static_cast<uint64_t>(t) * 16ULL;
            const auto& draft = trial_drafts[static_cast<size_t>(t)];
            const speculative::SparseTopKVerifyParams cpu_params{
                .draft_tokens = draft,
                .target_probs = base_target_probs,
                .draft_topk_ids = h_sparse_ids,
                .draft_topk_probs = h_sparse_probs,
                .row_topk_counts = row_counts,
                .max_top_k = kMaxK,
                .vocab_size = kVocab,
                .seed = kSeed,
                .step_idx = base_step,
                .forced_mode = speculative::ForcedVerifyMode::Normal,
            };
            const speculative::VerifyDecision cpu_dec =
                speculative::verify_stochastic_sparse_topk_prefix(cpu_params);
            const std::span<const SpecVerifyRowOutput> gpu_slice(
                h_out.data() + static_cast<size_t>(t * kRowsPerTrial),
                static_cast<size_t>(kRowsPerTrial));
            const speculative::VerifyDecision gpu_dec = reconstruct_prefix_decision(
                draft, gpu_slice, speculative::ForcedVerifyMode::Normal);

            // Bonus row is never marked accepted.
            EXPECT_EQ(gpu_slice[static_cast<size_t>(kDraftLen)].accepted, 0U);
            for (int r = 0; r < kRowsPerTrial; ++r) {
                const auto& got = gpu_slice[static_cast<size_t>(r)];
                EXPECT_GE(got.token_result.sampled_id, 0);
                EXPECT_LT(got.token_result.sampled_id, kVocab);
                EXPECT_TRUE(std::isfinite(got.token_result.sampled_logprob));
                expect_unused_top_entries_clean(got.token_result);
            }

            if (!is_prefix_near_fp_boundary(cpu_params)) {
                ++non_boundary_checked;
                EXPECT_EQ(gpu_dec.accepted_count, cpu_dec.accepted_count) << "trial=" << t;
                EXPECT_EQ(gpu_dec.committed_count, cpu_dec.committed_count) << "trial=" << t;
                EXPECT_EQ(gpu_dec.rejected_pos, cpu_dec.rejected_pos) << "trial=" << t;
                EXPECT_EQ(gpu_dec.all_drafts_accepted, cpu_dec.all_drafts_accepted)
                    << "trial=" << t;
                EXPECT_EQ(gpu_dec.bonus_or_recovery_token, cpu_dec.bonus_or_recovery_token)
                    << "trial=" << t;
                for (int i = 0; i < cpu_dec.committed_count; ++i) {
                    EXPECT_EQ(gpu_dec.committed_tokens[static_cast<size_t>(i)],
                              cpu_dec.committed_tokens[static_cast<size_t>(i)])
                        << "trial=" << t << " i=" << i;
                }
            }

            saw_zero_accept = saw_zero_accept || (gpu_dec.accepted_count == 0);
            saw_partial_accept =
                saw_partial_accept || (gpu_dec.accepted_count > 0 && !gpu_dec.all_drafts_accepted);
            saw_full_accept = saw_full_accept || gpu_dec.all_drafts_accepted;
        }

        EXPECT_GE(non_boundary_checked, kTrials - 2);
        EXPECT_TRUE(saw_zero_accept);
        EXPECT_TRUE(saw_partial_accept);
        EXPECT_TRUE(saw_full_accept);

        // Verify exact top_logprobs & sampled_logprob on trial 0 against independent FP64 oracle.
        for (int r = 0; r < kRowsPerTrial; ++r) {
            const OracleRow ref =
                compute_fp64_oracle(base_logits.data() + static_cast<size_t>(r * kVocab), kVocab,
                                    0.0F, {}, nullptr, kTopLp);
            const auto& res = h_out[static_cast<size_t>(r)].token_result;
            ASSERT_EQ(res.top_count, kTopLp);
            for (uint32_t k = 0U; k < kTopLp; ++k) {
                EXPECT_EQ(res.top_entries[k].token_id, ref.top_entries[k].first);
                EXPECT_NEAR(res.top_entries[k].logprob,
                            static_cast<float>(ref.top_entries[k].second), kLogprobTol);
            }
            const double ref_lp = ref.transformed[static_cast<size_t>(res.sampled_id)] - ref.lse;
            EXPECT_NEAR(res.sampled_logprob, static_cast<float>(ref_lp), kLogprobTol);
        }
    }

    // 1B) Duplicate IDs + ignored -1 entry + truncated sum(q) < 1.0 parity with CPU.
    {
        constexpr int kVocab = 32;
        constexpr int kTrials = 48;
        constexpr float kTemp = 1.0F;

        std::vector<float> single_logits(kVocab, 0.0F);
        for (int v = 0; v < kVocab; ++v) {
            single_logits[static_cast<size_t>(v)] = std::log(static_cast<float>(1 + ((v * 5) % 9)));
        }
        std::vector<float> two_row_logits(static_cast<size_t>(2 * kVocab));
        std::copy(single_logits.begin(), single_logits.end(), two_row_logits.begin());
        std::copy(single_logits.begin(), single_logits.end(), two_row_logits.begin() + kVocab);

        std::vector<float> two_row_probs;
        ASSERT_NO_FATAL_FAILURE(compute_target_probs_from_logits(
            two_row_logits.data(), 2, kVocab, kTemp, 0.0F, nullptr, two_row_probs));

        // Duplicates on IDs 5 (0.15 + 0.25 = 0.40) and 1 (0.10 + 0.10 = 0.20), plus ID 9 (0.20)
        // and ignored -1 slot (even with positive prob 0.50!). Total valid mass = 0.80.
        const std::vector<int32_t> h_dup_ids = {5, 1, 5, -1, 1, 9};
        const std::vector<float> h_dup_probs = {0.15F, 0.10F, 0.25F, 0.50F, 0.10F, 0.20F};
        // CPU validate_sparse_topk_row skips id == -1 with non-negative prob without summing it.
        const std::array<uint8_t, 1> row_cnt = {6U};

        std::vector<float> h_logits(static_cast<size_t>(kTrials * kVocab));
        for (int t = 0; t < kTrials; ++t) {
            std::copy(single_logits.begin(), single_logits.end(),
                      h_logits.begin() + static_cast<ptrdiff_t>(t * kVocab));
        }

        DevBuf<float> d_logits(h_logits);
        DevBuf<int32_t> d_dup_ids(h_dup_ids);
        DevBuf<float> d_dup_probs(h_dup_probs);
        DevBuf<SpecVerifyRowOutput> d_out(kTrials);
        DevBuf<uint8_t> d_scratch(sampling_scratch_bytes(kTrials));

        std::vector<SpecVerifyRowParams> h_params(kTrials);
        for (int t = 0; t < kTrials; ++t) {
            auto& rp = h_params[static_cast<size_t>(t)];
            rp.sample_params.temperature = kTemp;
            rp.sample_params.top_p = 1.0F;
            rp.sample_params.seed = 27182ULL;
            rp.sample_params.step_idx = static_cast<uint64_t>(t);
            rp.draft_token_id = (t % 3 == 0) ? 5 : ((t % 3 == 1) ? 1 : 9);
            rp.reject_mode = static_cast<uint8_t>(SpecRejectMode::SparseTopK);
            rp.d_draft_topk_ids = d_dup_ids.ptr;
            rp.d_draft_topk_probs = d_dup_probs.ptr;
            rp.draft_topk_k = 6U;
        }
        DevBuf<SpecVerifyRowParams> d_params(h_params);
        d_out.fill_sentinel(kSentinelByte, stream.handle);
        d_scratch.fill_sentinel(kSentinelByte, stream.handle);

        ASSERT_EQ(speculative_verify_and_resample_f32(d_logits.ptr, d_params.ptr, nullptr,
                                                      d_out.ptr, d_scratch.ptr, d_scratch.bytes(),
                                                      kTrials, kVocab, 0U, 0.0F, stream.handle),
                  WARP_OK);
        const auto h_out = d_out.download(stream.handle);

        int checked = 0;
        for (int t = 0; t < kTrials; ++t) {
            const std::array<int32_t, 1> draft = {h_params[static_cast<size_t>(t)].draft_token_id};
            const speculative::SparseTopKVerifyParams cpu_params{
                .draft_tokens = draft,
                .target_probs = two_row_probs,
                .draft_topk_ids = h_dup_ids,
                .draft_topk_probs = h_dup_probs,
                .row_topk_counts = row_cnt,
                .max_top_k = 6,
                .vocab_size = kVocab,
                .seed = 27182ULL,
                .step_idx = static_cast<uint64_t>(t),
                .forced_mode = speculative::ForcedVerifyMode::Normal,
            };
            const speculative::VerifyDecision cpu_dec =
                speculative::verify_stochastic_sparse_topk_prefix(cpu_params);
            if (!is_prefix_near_fp_boundary(cpu_params)) {
                ++checked;
                const auto& got = h_out[static_cast<size_t>(t)];
                EXPECT_EQ(got.accepted, static_cast<uint8_t>(cpu_dec.accepted_count));
                if (cpu_dec.accepted_count == 1) {
                    EXPECT_EQ(got.token_result.sampled_id, draft[0]);
                } else {
                    EXPECT_EQ(got.token_result.sampled_id, cpu_dec.bonus_or_recovery_token);
                }
            }
        }
        EXPECT_GE(checked, kTrials - 1);
    }

    // 1C) Safety fallbacks (q(d)==0, all -1 IDs, OOB IDs, non-positive/NaN/INF probs, k > 16,
    //     null sparse pointers) must match PointMass bit-for-bit with zero OOB accesses.
    {
        constexpr int kVocab = 32;
        constexpr int kCases = 7;
        uint32_t rng = 0x42421337U;
        std::vector<float> h_logits(static_cast<size_t>(kCases * kVocab));
        for (float& x : h_logits) {
            x = rand_range(rng, -4.0F, 4.0F);
        }

        const std::vector<int32_t> h_ids_absent = {0, 1, 2, 3};
        const std::vector<float> h_probs_valid = {0.4F, 0.3F, 0.2F, 0.1F};
        const std::vector<int32_t> h_ids_neg = {-1, -1, -1, -1};
        const std::vector<int32_t> h_ids_oob = {kVocab, kVocab + 5, -2, -1};
        const std::vector<float> h_probs_bad = {
            0.0F,
            -0.5F,
            std::numeric_limits<float>::quiet_NaN(),
            std::numeric_limits<float>::infinity(),
        };

        DevBuf<int32_t> d_ids_absent(h_ids_absent);
        DevBuf<float> d_probs_valid(h_probs_valid);
        DevBuf<int32_t> d_ids_neg(h_ids_neg);
        DevBuf<int32_t> d_ids_oob(h_ids_oob);
        DevBuf<float> d_probs_bad(h_probs_bad);

        std::vector<SpecVerifyRowParams> h_sparse_params(kCases);
        std::vector<SpecVerifyRowParams> h_pm_params(kCases);
        for (int c = 0; c < kCases; ++c) {
            auto& sp = h_sparse_params[static_cast<size_t>(c)];
            sp.sample_params.temperature = 0.9F;
            sp.sample_params.top_p = 1.0F;
            sp.sample_params.seed = 31415ULL;
            sp.sample_params.step_idx = static_cast<uint64_t>(c);
            sp.sample_params.top_logprobs = 5U;
            sp.draft_token_id = 20; // absent from {0,1,2,3}
            sp.reject_mode = static_cast<uint8_t>(SpecRejectMode::SparseTopK);

            auto& pm = h_pm_params[static_cast<size_t>(c)];
            pm = sp;
            pm.reject_mode = static_cast<uint8_t>(SpecRejectMode::PointMass);
        }

        // Case 0: draft token absent from sparse support (q(d) == 0).
        h_sparse_params[0].d_draft_topk_ids = d_ids_absent.ptr;
        h_sparse_params[0].d_draft_topk_probs = d_probs_valid.ptr;
        h_sparse_params[0].draft_topk_k = 4U;

        // Case 1: all -1 IDs (sum_q == 0).
        h_sparse_params[1].d_draft_topk_ids = d_ids_neg.ptr;
        h_sparse_params[1].d_draft_topk_probs = d_probs_valid.ptr;
        h_sparse_params[1].draft_topk_k = 4U;

        // Case 2: OOB IDs >= vocab_size.
        h_sparse_params[2].d_draft_topk_ids = d_ids_oob.ptr;
        h_sparse_params[2].d_draft_topk_probs = d_probs_valid.ptr;
        h_sparse_params[2].draft_topk_k = 4U;

        // Case 3: zero / negative / NaN / +INF probabilities.
        h_sparse_params[3].draft_token_id = 0;
        h_pm_params[3].draft_token_id = 0;
        h_sparse_params[3].d_draft_topk_ids = d_ids_absent.ptr;
        h_sparse_params[3].d_draft_topk_probs = d_probs_bad.ptr;
        h_sparse_params[3].draft_topk_k = 4U;

        // Case 4: draft_topk_k > kMaxSpecSparseTopK (must not read OOB or overflow SMEM).
        h_sparse_params[4].draft_token_id = 0;
        h_pm_params[4].draft_token_id = 0;
        h_sparse_params[4].d_draft_topk_ids = d_ids_absent.ptr;
        h_sparse_params[4].d_draft_topk_probs = d_probs_valid.ptr;
        h_sparse_params[4].draft_topk_k = 32U;

        // Case 5: nullptr d_draft_topk_ids.
        h_sparse_params[5].d_draft_topk_ids = nullptr;
        h_sparse_params[5].d_draft_topk_probs = d_probs_valid.ptr;
        h_sparse_params[5].draft_topk_k = 4U;

        // Case 6: nullptr d_draft_topk_probs.
        h_sparse_params[6].d_draft_topk_ids = d_ids_absent.ptr;
        h_sparse_params[6].d_draft_topk_probs = nullptr;
        h_sparse_params[6].draft_topk_k = 4U;

        DevBuf<float> d_logits_sparse(h_logits);
        DevBuf<float> d_logits_pm(h_logits);
        DevBuf<SpecVerifyRowParams> d_sparse_params(h_sparse_params);
        DevBuf<SpecVerifyRowParams> d_pm_params(h_pm_params);
        DevBuf<SpecVerifyRowOutput> d_out_sparse(kCases);
        DevBuf<SpecVerifyRowOutput> d_out_pm(kCases);
        DevBuf<uint8_t> d_scratch(sampling_scratch_bytes(kCases));

        d_out_sparse.fill_sentinel(kSentinelByte, stream.handle);
        d_scratch.fill_sentinel(kSentinelByte, stream.handle);
        ASSERT_EQ(speculative_verify_and_resample_f32(
                      d_logits_sparse.ptr, d_sparse_params.ptr, nullptr, d_out_sparse.ptr,
                      d_scratch.ptr, d_scratch.bytes(), kCases, kVocab, 5U, 0.0F, stream.handle),
                  WARP_OK);

        d_out_pm.fill_sentinel(kSentinelByte, stream.handle);
        d_scratch.fill_sentinel(kSentinelByte, stream.handle);
        ASSERT_EQ(speculative_verify_and_resample_f32(
                      d_logits_pm.ptr, d_pm_params.ptr, nullptr, d_out_pm.ptr, d_scratch.ptr,
                      d_scratch.bytes(), kCases, kVocab, 5U, 0.0F, stream.handle),
                  WARP_OK);

        const auto out_sparse = d_out_sparse.download(stream.handle);
        const auto out_pm = d_out_pm.download(stream.handle);
        for (int c = 0; c < kCases; ++c) {
            expect_spec_row_bit_equal(out_sparse[static_cast<size_t>(c)],
                                      out_pm[static_cast<size_t>(c)]);
        }
    }
}

// ============================================================================
// 2. Statistical Losslessness: Wave 1 Counterexample (N = 20,000),
//    Truncated Top-16 (N = 20,000), and Philox Salt Independence
// ============================================================================
TEST(SpecSparseTopkGpuTest, Wave1CounterexampleAndTruncatedTop16StatisticalLossless) {
    StreamGuard stream;

    // 2A) Exact Wave 1 counterexample:
    //     p = [0.2, 0.2, 0.6], q_full = [0.5, 0.0, 0.5], Top-1 sparse row {0: 0.5}.
    //     Without FP64 renormalization of sum(q) = 0.5 -> 1.0, output P(0) = 0.30 (TVD = 0.10).
    {
        constexpr int kVocab = 3;
        constexpr int kBatch = 250;
        constexpr int kIters = 80; // N = 20,000 GPU draws
        constexpr uint64_t kTotalTrials =
            static_cast<uint64_t>(kBatch) * static_cast<uint64_t>(kIters);

        const std::array<double, kVocab> target_p = {0.2, 0.2, 0.6};
        const std::array<double, kVocab> q_full = {0.5, 0.0, 0.5};
        const std::array<float, kVocab> raw_logits = {
            std::log(0.2F),
            std::log(0.2F),
            std::log(0.6F),
        };
        std::vector<float> h_logits_batch(static_cast<size_t>(kBatch * kVocab));
        for (int r = 0; r < kBatch; ++r) {
            std::copy(raw_logits.begin(), raw_logits.end(),
                      h_logits_batch.begin() + static_cast<ptrdiff_t>(r * kVocab));
        }

        DevBuf<float> d_logits(static_cast<size_t>(kBatch * kVocab));
        DevBuf<int32_t> d_top1_ids(std::vector<int32_t>{0});
        DevBuf<float> d_top1_probs(std::vector<float>{0.5F});
        DevBuf<SpecVerifyRowParams> d_params(kBatch);
        DevBuf<SpecVerifyRowOutput> d_out(kBatch);
        DevBuf<uint8_t> d_scratch(sampling_scratch_bytes(kBatch));

        std::array<uint64_t, kVocab> counts{};
        std::vector<SpecVerifyRowParams> h_params(kBatch);

        for (int it = 0; it < kIters; ++it) {
            d_logits.upload(h_logits_batch, stream.handle);
            d_out.fill_sentinel(kSentinelByte, stream.handle);
            d_scratch.fill_sentinel(kSentinelByte, stream.handle);
            for (int r = 0; r < kBatch; ++r) {
                const uint64_t trial = (static_cast<uint64_t>(it) * static_cast<uint64_t>(kBatch)) +
                                       static_cast<uint64_t>(r);
                auto& rp = h_params[static_cast<size_t>(r)];
                rp = SpecVerifyRowParams{};
                rp.sample_params.temperature = 1.0F;
                rp.sample_params.top_p = 1.0F;
                rp.sample_params.seed = 2027ULL;
                rp.sample_params.step_idx = trial;
                rp.draft_token_id =
                    sample_ref_categorical(q_full, speculative::philox_uniform_f32(9001ULL, trial));
                rp.reject_mode = static_cast<uint8_t>(SpecRejectMode::SparseTopK);
                rp.d_draft_topk_ids = d_top1_ids.ptr;
                rp.d_draft_topk_probs = d_top1_probs.ptr;
                rp.draft_topk_k = 1U;
            }
            d_params.upload(h_params, stream.handle);

            {
                const PdlScope pdl_scope;
                ASSERT_EQ(speculative_verify_and_resample_f32(
                              d_logits.ptr, d_params.ptr, nullptr, d_out.ptr, d_scratch.ptr,
                              d_scratch.bytes(), kBatch, kVocab, 0U, 0.0F, stream.handle),
                          WARP_OK);
            }
            const auto out = d_out.download(stream.handle);
            for (int r = 0; r < kBatch; ++r) {
                const int32_t tok = out[static_cast<size_t>(r)].token_result.sampled_id;
                ASSERT_GE(tok, 0);
                ASSERT_LT(tok, kVocab);
                ++counts[static_cast<size_t>(tok)];
            }
        }

        const double tvd_p = compute_tvd(counts, kTotalTrials, target_p);
        const double tvd_q = compute_tvd(counts, kTotalTrials, q_full);
        const double emp_p0 = static_cast<double>(counts[0]) / static_cast<double>(kTotalTrials);
        EXPECT_LT(tvd_p, 0.02);
        EXPECT_NEAR(emp_p0, 0.2, 0.02); // Unrenormalized bug would yield ~0.30.
        EXPECT_GT(tvd_q, 0.25);         // Red control: must not follow draft q_full.
    }

    // 2B) Truncated Top-16 over V = 32 (sum(q_top16) ~= 0.72 < 1.0, D ~ q_full) over N = 20,000.
    {
        constexpr int kVocab = 32;
        constexpr int kBatch = 250;
        constexpr int kIters = 80; // N = 20,000 GPU draws
        constexpr uint64_t kTotalTrials =
            static_cast<uint64_t>(kBatch) * static_cast<uint64_t>(kIters);

        std::array<double, kVocab> target_p{};
        std::array<double, kVocab> q_full{};
        double sum_p = 0.0;
        double sum_q = 0.0;
        for (int v = 0; v < kVocab; ++v) {
            target_p[static_cast<size_t>(v)] = 1.0 + static_cast<double>((v * 7) % 13);
            sum_p += target_p[static_cast<size_t>(v)];
            // Skewed draft distribution peaking on high token IDs so TVD(p, q_full) > 0.30.
            q_full[static_cast<size_t>(v)] = (v >= 16) ? (3.0 + static_cast<double>(v - 16) * 0.4)
                                                       : (0.8 + static_cast<double>(v % 5) * 0.2);
            sum_q += q_full[static_cast<size_t>(v)];
        }
        std::vector<float> raw_logits(kVocab);
        for (int v = 0; v < kVocab; ++v) {
            target_p[static_cast<size_t>(v)] /= sum_p;
            q_full[static_cast<size_t>(v)] /= sum_q;
            raw_logits[static_cast<size_t>(v)] =
                static_cast<float>(std::log(target_p[static_cast<size_t>(v)]));
        }

        // Top-16 shortlist in deliberately unsorted order (tokens 16..31 carry ~79% mass < 1.0).
        std::vector<int32_t> h_top16_ids(kMaxSpecSparseTopK);
        std::vector<float> h_top16_probs(kMaxSpecSparseTopK);
        for (uint8_t m = 0U; m < kMaxSpecSparseTopK; ++m) {
            const int32_t id = 31 - static_cast<int32_t>(m);
            h_top16_ids[m] = id;
            h_top16_probs[m] = static_cast<float>(q_full[static_cast<size_t>(id)]);
        }

        std::vector<float> h_logits_batch(static_cast<size_t>(kBatch * kVocab));
        for (int r = 0; r < kBatch; ++r) {
            std::copy(raw_logits.begin(), raw_logits.end(),
                      h_logits_batch.begin() + static_cast<ptrdiff_t>(r * kVocab));
        }

        DevBuf<float> d_logits(static_cast<size_t>(kBatch * kVocab));
        DevBuf<int32_t> d_top16_ids(h_top16_ids);
        DevBuf<float> d_top16_probs(h_top16_probs);
        DevBuf<SpecVerifyRowParams> d_params(kBatch);
        DevBuf<SpecVerifyRowOutput> d_out(kBatch);
        DevBuf<uint8_t> d_scratch(sampling_scratch_bytes(kBatch));

        std::array<uint64_t, kVocab> counts{};
        std::vector<SpecVerifyRowParams> h_params(kBatch);

        for (int it = 0; it < kIters; ++it) {
            d_logits.upload(h_logits_batch, stream.handle);
            d_out.fill_sentinel(kSentinelByte, stream.handle);
            for (int r = 0; r < kBatch; ++r) {
                const uint64_t trial = (static_cast<uint64_t>(it) * static_cast<uint64_t>(kBatch)) +
                                       static_cast<uint64_t>(r);
                auto& rp = h_params[static_cast<size_t>(r)];
                rp = SpecVerifyRowParams{};
                rp.sample_params.temperature = 1.0F;
                rp.sample_params.top_p = 1.0F;
                rp.sample_params.seed = 7777ULL;
                rp.sample_params.step_idx = trial;
                rp.draft_token_id =
                    sample_ref_categorical(q_full, speculative::philox_uniform_f32(5555ULL, trial));
                rp.reject_mode = static_cast<uint8_t>(SpecRejectMode::SparseTopK);
                rp.d_draft_topk_ids = d_top16_ids.ptr;
                rp.d_draft_topk_probs = d_top16_probs.ptr;
                rp.draft_topk_k = kMaxSpecSparseTopK;
            }
            d_params.upload(h_params, stream.handle);

            ASSERT_EQ(speculative_verify_and_resample_f32(
                          d_logits.ptr, d_params.ptr, nullptr, d_out.ptr, d_scratch.ptr,
                          d_scratch.bytes(), kBatch, kVocab, 0U, 0.0F, stream.handle),
                      WARP_OK);
            const auto out = d_out.download(stream.handle);
            for (int r = 0; r < kBatch; ++r) {
                const int32_t tok = out[static_cast<size_t>(r)].token_result.sampled_id;
                ASSERT_GE(tok, 0);
                ASSERT_LT(tok, kVocab);
                ++counts[static_cast<size_t>(tok)];
            }
        }

        const double tvd_p = compute_tvd(counts, kTotalTrials, target_p);
        const double tvd_q = compute_tvd(counts, kTotalTrials, q_full);
        EXPECT_LT(tvd_p, 0.02);
        EXPECT_GT(tvd_q, 0.20);
    }

    // 2C) Philox salt separation under shared (seed, step_idx) between drafter and verifier.
    {
        constexpr int kVocab = 3;
        constexpr int kBatch = 250;
        constexpr int kIters = 80; // N = 20,000 GPU draws
        constexpr uint64_t kTotalTrials =
            static_cast<uint64_t>(kBatch) * static_cast<uint64_t>(kIters);
        constexpr uint64_t kSharedSeed = 424242ULL;

        const std::array<double, kVocab> target_p = {0.2, 0.3, 0.5};
        const std::array<double, kVocab> draft_q = {0.5, 0.5, 0.0};
        const std::array<float, kVocab> raw_logits = {
            std::log(0.2F),
            std::log(0.3F),
            std::log(0.5F),
        };
        std::vector<float> h_logits_batch(static_cast<size_t>(kBatch * kVocab));
        for (int r = 0; r < kBatch; ++r) {
            std::copy(raw_logits.begin(), raw_logits.end(),
                      h_logits_batch.begin() + static_cast<ptrdiff_t>(r * kVocab));
        }

        DevBuf<float> d_logits(static_cast<size_t>(kBatch * kVocab));
        DevBuf<int32_t> d_ids(std::vector<int32_t>{0, 1});
        DevBuf<float> d_probs(std::vector<float>{0.5F, 0.5F});
        DevBuf<SpecVerifyRowParams> d_params(kBatch);
        DevBuf<SpecVerifyRowOutput> d_out(kBatch);
        DevBuf<uint8_t> d_scratch(sampling_scratch_bytes(kBatch));

        std::array<uint64_t, kVocab> counts{};
        std::vector<SpecVerifyRowParams> h_params(kBatch);

        for (int it = 0; it < kIters; ++it) {
            d_logits.upload(h_logits_batch, stream.handle);
            d_out.fill_sentinel(kSentinelByte, stream.handle);
            for (int r = 0; r < kBatch; ++r) {
                const uint64_t trial = (static_cast<uint64_t>(it) * static_cast<uint64_t>(kBatch)) +
                                       static_cast<uint64_t>(r);
                auto& rp = h_params[static_cast<size_t>(r)];
                rp = SpecVerifyRowParams{};
                rp.sample_params.temperature = 1.0F;
                rp.sample_params.top_p = 1.0F;
                rp.sample_params.seed = kSharedSeed;
                rp.sample_params.step_idx = trial;
                // Deliberately reuse the exact same (seed, step_idx) with salt == 0 for D ~ q.
                rp.draft_token_id = sample_ref_categorical(
                    draft_q, speculative::philox_uniform_f32(kSharedSeed, trial));
                rp.reject_mode = static_cast<uint8_t>(SpecRejectMode::SparseTopK);
                rp.d_draft_topk_ids = d_ids.ptr;
                rp.d_draft_topk_probs = d_probs.ptr;
                rp.draft_topk_k = 2U;
            }
            d_params.upload(h_params, stream.handle);

            ASSERT_EQ(speculative_verify_and_resample_f32(
                          d_logits.ptr, d_params.ptr, nullptr, d_out.ptr, d_scratch.ptr,
                          d_scratch.bytes(), kBatch, kVocab, 0U, 0.0F, stream.handle),
                      WARP_OK);
            const auto out = d_out.download(stream.handle);
            for (int r = 0; r < kBatch; ++r) {
                const int32_t tok = out[static_cast<size_t>(r)].token_result.sampled_id;
                ASSERT_GE(tok, 0);
                ASSERT_LT(tok, kVocab);
                ++counts[static_cast<size_t>(tok)];
            }
        }

        const double tvd_p = compute_tvd(counts, kTotalTrials, target_p);
        const double tvd_q = compute_tvd(counts, kTotalTrials, draft_q);
        EXPECT_LT(tvd_p, 0.02);
        EXPECT_GT(tvd_q, 0.40);
    }
}

// ============================================================================
// 3. Disarmed Row (draft_topk_k == 0) Bit-Exact PointMass Parity & Grammar
//    Bitmask Zero-Leakage + Conditional Losslessness
// ============================================================================
TEST(SpecSparseTopkGpuTest, DisarmedRowPointMassBitExactAndGrammarBitmaskZeroLeak) {
    StreamGuard stream;

    // 3A) draft_topk_k == 0 (e.g. grammar-mutated row) MUST match PointMass bit-for-bit even
    //     when populated sparse buffers are attached.
    {
        constexpr int kVocab = 128;
        constexpr int kRows = 64;
        constexpr uint32_t kTopLp = 10U;
        uint32_t rng = 0xCAFE1234U;

        std::vector<float> h_logits(static_cast<size_t>(kRows * kVocab));
        for (float& x : h_logits) {
            x = rand_range(rng, -6.0F, 6.0F);
        }

        const size_t mask_words = static_cast<size_t>((kVocab + 31) / 32);
        std::vector<uint32_t> h_mask(mask_words, 0x55555555U); // allow even tokens only
        DevBuf<uint32_t> d_mask(h_mask);

        // Non-null sparse buffers that MUST be completely ignored when draft_topk_k == 0.
        std::vector<int32_t> h_ignored_ids(kMaxSpecSparseTopK);
        std::vector<float> h_ignored_probs(kMaxSpecSparseTopK, 0.0625F);
        for (uint8_t m = 0U; m < kMaxSpecSparseTopK; ++m) {
            h_ignored_ids[m] = static_cast<int32_t>(m * 2);
        }
        DevBuf<int32_t> d_ignored_ids(h_ignored_ids);
        DevBuf<float> d_ignored_probs(h_ignored_probs);

        std::vector<SpecVerifyRowParams> h_disarmed(kRows);
        std::vector<SpecVerifyRowParams> h_pm(kRows);
        for (int r = 0; r < kRows; ++r) {
            auto& dp = h_disarmed[static_cast<size_t>(r)];
            dp.sample_params.temperature = 0.75F + (0.05F * static_cast<float>(r % 5));
            dp.sample_params.top_k = ((r % 3) == 0) ? 20 : 0;
            dp.sample_params.top_p = ((r % 4) == 0) ? 0.85F : 1.0F;
            dp.sample_params.min_p = ((r % 5) == 0) ? 0.05F : 0.0F;
            dp.sample_params.seed = 0xBEEF0000ULL + static_cast<uint64_t>(r);
            dp.sample_params.step_idx = static_cast<uint64_t>(r * 7);
            dp.sample_params.top_logprobs = kTopLp;
            dp.sample_params.d_bitmask = ((r & 1) == 0) ? d_mask.ptr : nullptr;
            dp.draft_token_id = static_cast<int32_t>((r * 3) % kVocab);
            dp.reject_mode = static_cast<uint8_t>(SpecRejectMode::SparseTopK);
            dp.d_draft_topk_ids = d_ignored_ids.ptr;
            dp.d_draft_topk_probs = d_ignored_probs.ptr;
            dp.draft_topk_k = 0U;

            auto& pp = h_pm[static_cast<size_t>(r)];
            pp = dp;
            pp.reject_mode = static_cast<uint8_t>(SpecRejectMode::PointMass);
            pp.d_draft_topk_ids = nullptr;
            pp.d_draft_topk_probs = nullptr;
        }

        DevBuf<float> d_logits_disarmed(h_logits);
        DevBuf<float> d_logits_pm(h_logits);
        DevBuf<SpecVerifyRowParams> d_disarmed(h_disarmed);
        DevBuf<SpecVerifyRowParams> d_pm(h_pm);
        DevBuf<SpecVerifyRowOutput> d_out_disarmed(kRows);
        DevBuf<SpecVerifyRowOutput> d_out_pm(kRows);
        DevBuf<uint8_t> d_scratch(sampling_scratch_bytes(kRows));

        d_out_disarmed.fill_sentinel(kSentinelByte, stream.handle);
        d_scratch.fill_sentinel(kSentinelByte, stream.handle);
        ASSERT_EQ(speculative_verify_and_resample_f32(d_logits_disarmed.ptr, d_disarmed.ptr,
                                                      nullptr, d_out_disarmed.ptr, d_scratch.ptr,
                                                      d_scratch.bytes(), kRows, kVocab, kTopLp,
                                                      30.0F, stream.handle),
                  WARP_OK);

        d_out_pm.fill_sentinel(kSentinelByte, stream.handle);
        d_scratch.fill_sentinel(kSentinelByte, stream.handle);
        ASSERT_EQ(speculative_verify_and_resample_f32(
                      d_logits_pm.ptr, d_pm.ptr, nullptr, d_out_pm.ptr, d_scratch.ptr,
                      d_scratch.bytes(), kRows, kVocab, kTopLp, 30.0F, stream.handle),
                  WARP_OK);

        const auto out_disarmed = d_out_disarmed.download(stream.handle);
        const auto out_pm = d_out_pm.download(stream.handle);
        for (int r = 0; r < kRows; ++r) {
            expect_spec_row_bit_equal(out_disarmed[static_cast<size_t>(r)],
                                      out_pm[static_cast<size_t>(r)]);
        }
    }

    // 3B) Grammar bitmask protection: 0% forbidden token or forbidden top_logprobs leakage,
    //     conditional losslessness over allowed subset A, and all-zero bitmask red control.
    {
        constexpr int kVocab = 64;
        constexpr int kMaskWords = (kVocab + 31) / 32;
        constexpr int kBatch = 200;
        constexpr int kIters = 40; // 8,000 GPU draws
        constexpr uint64_t kTotalTrials =
            static_cast<uint64_t>(kBatch) * static_cast<uint64_t>(kIters);
        constexpr std::array<int32_t, 4> kAllowed = {3, 7, 15, 42};

        std::vector<uint32_t> h_mask(kMaskWords, 0U);
        for (const int32_t id : kAllowed) {
            h_mask[static_cast<size_t>(id >> 5)] |= (1U << static_cast<uint32_t>(id & 31));
        }
        auto is_allowed = [&](int32_t id) noexcept {
            return std::ranges::find(kAllowed, id) != kAllowed.end();
        };

        std::vector<float> raw_logits(kVocab, -25.0F);
        // Forbidden tokens carry huge raw logits to catch any masking leak immediately.
        raw_logits[0] = 50.0F;
        raw_logits[1] = 45.0F;
        raw_logits[10] = 40.0F;
        raw_logits[3] = 0.0F;
        raw_logits[7] = std::log(2.0F);
        raw_logits[15] = std::log(3.0F);
        raw_logits[42] = std::log(4.0F);

        // Conditional target p(. | A) = {3: 0.1, 7: 0.2, 15: 0.3, 42: 0.4}.
        std::vector<double> expected_p(kVocab, 0.0);
        expected_p[3] = 0.1;
        expected_p[7] = 0.2;
        expected_p[15] = 0.3;
        expected_p[42] = 0.4;

        // Unmasked sparse draft includes forbidden tokens 0 and 10 carrying 50% of raw mass.
        const std::vector<int32_t> h_sparse_ids = {0, 3, 10, 7, 15, 42};
        const std::vector<float> h_sparse_probs = {0.30F, 0.25F, 0.20F, 0.15F, 0.05F, 0.05F};
        std::vector<double> unmasked_q(kVocab, 0.0);
        for (size_t i = 0U; i < h_sparse_ids.size(); ++i) {
            unmasked_q[static_cast<size_t>(h_sparse_ids[i])] =
                static_cast<double>(h_sparse_probs[i]);
        }

        std::vector<float> h_logits_batch(static_cast<size_t>(kBatch * kVocab));
        for (int r = 0; r < kBatch; ++r) {
            std::copy(raw_logits.begin(), raw_logits.end(),
                      h_logits_batch.begin() + static_cast<ptrdiff_t>(r * kVocab));
        }

        DevBuf<float> d_logits(static_cast<size_t>(kBatch * kVocab));
        DevBuf<uint32_t> d_mask(h_mask);
        DevBuf<int32_t> d_sparse_ids(h_sparse_ids);
        DevBuf<float> d_sparse_probs(h_sparse_probs);
        DevBuf<SpecVerifyRowParams> d_params(kBatch);
        DevBuf<SpecVerifyRowOutput> d_out(kBatch);
        DevBuf<uint8_t> d_scratch(sampling_scratch_bytes(kBatch));

        std::vector<uint64_t> counts(kVocab, 0ULL);
        uint64_t forbidden_sampled = 0ULL;
        uint64_t forbidden_top_lp = 0ULL;
        uint64_t forbidden_accepted = 0ULL;
        std::vector<SpecVerifyRowParams> h_params(kBatch);

        for (int it = 0; it < kIters; ++it) {
            d_logits.upload(h_logits_batch, stream.handle);
            d_out.fill_sentinel(kSentinelByte, stream.handle);
            for (int r = 0; r < kBatch; ++r) {
                const uint64_t trial = (static_cast<uint64_t>(it) * static_cast<uint64_t>(kBatch)) +
                                       static_cast<uint64_t>(r);
                auto& rp = h_params[static_cast<size_t>(r)];
                rp = SpecVerifyRowParams{};
                rp.sample_params.temperature = 1.0F;
                rp.sample_params.top_p = 1.0F;
                rp.sample_params.seed = 6161ULL;
                rp.sample_params.step_idx = trial;
                rp.sample_params.top_logprobs = 8U;
                rp.sample_params.d_bitmask = d_mask.ptr;
                rp.draft_token_id = sample_ref_categorical(
                    unmasked_q, speculative::philox_uniform_f32(8181ULL, trial));
                rp.reject_mode = static_cast<uint8_t>(SpecRejectMode::SparseTopK);
                rp.d_draft_topk_ids = d_sparse_ids.ptr;
                rp.d_draft_topk_probs = d_sparse_probs.ptr;
                rp.draft_topk_k = static_cast<uint8_t>(h_sparse_ids.size());
            }
            d_params.upload(h_params, stream.handle);

            ASSERT_EQ(speculative_verify_and_resample_f32(
                          d_logits.ptr, d_params.ptr, nullptr, d_out.ptr, d_scratch.ptr,
                          d_scratch.bytes(), kBatch, kVocab, 8U, 0.0F, stream.handle),
                      WARP_OK);
            const auto out = d_out.download(stream.handle);
            for (int r = 0; r < kBatch; ++r) {
                const auto& row_out = out[static_cast<size_t>(r)];
                const int32_t tok = row_out.token_result.sampled_id;
                ASSERT_GE(tok, 0);
                ASSERT_LT(tok, kVocab);
                if (!is_allowed(tok)) {
                    ++forbidden_sampled;
                }
                if (!is_allowed(h_params[static_cast<size_t>(r)].draft_token_id) &&
                    row_out.accepted != 0U) {
                    ++forbidden_accepted;
                }
                ++counts[static_cast<size_t>(tok)];
                if (it == 0) {
                    EXPECT_EQ(row_out.token_result.top_count, 4U);
                    for (uint32_t k = 0U; k < row_out.token_result.top_count; ++k) {
                        if (!is_allowed(row_out.token_result.top_entries[k].token_id)) {
                            ++forbidden_top_lp;
                        }
                    }
                    expect_unused_top_entries_clean(row_out.token_result);
                }
            }
        }

        EXPECT_EQ(forbidden_sampled, 0ULL);
        EXPECT_EQ(forbidden_accepted, 0ULL);
        EXPECT_EQ(forbidden_top_lp, 0ULL);
        const double tvd = compute_tvd(counts, kTotalTrials, expected_p);
        EXPECT_LT(tvd, 0.025);

        // Edge red controls:
        //   Row 0: ForceFullAccept with forbidden draft token 0 MUST reject & emit allowed token.
        //   Row 1: all-zero bitmask MUST emit clean sentinel (-1, -INF, accepted=0, top_count=0).
        std::vector<uint32_t> h_zero_mask(kMaskWords, 0U);
        DevBuf<uint32_t> d_zero_mask(h_zero_mask);
        std::vector<float> h_edge_logits(static_cast<size_t>(2 * kVocab));
        std::copy(raw_logits.begin(), raw_logits.end(), h_edge_logits.begin());
        std::copy(raw_logits.begin(), raw_logits.end(), h_edge_logits.begin() + kVocab);

        std::vector<SpecVerifyRowParams> h_edge(2U);
        h_edge[0].sample_params.temperature = 1.0F;
        h_edge[0].sample_params.top_p = 1.0F;
        h_edge[0].sample_params.seed = 42ULL;
        h_edge[0].sample_params.step_idx = 0ULL;
        h_edge[0].sample_params.top_logprobs = 8U;
        h_edge[0].sample_params.d_bitmask = d_mask.ptr;
        h_edge[0].draft_token_id = 0; // forbidden
        h_edge[0].reject_mode = static_cast<uint8_t>(SpecRejectMode::SparseTopK);
        h_edge[0].forced_mode =
            static_cast<uint8_t>(speculative::ForcedVerifyMode::ForceFullAccept);
        h_edge[0].d_draft_topk_ids = d_sparse_ids.ptr;
        h_edge[0].d_draft_topk_probs = d_sparse_probs.ptr;
        h_edge[0].draft_topk_k = static_cast<uint8_t>(h_sparse_ids.size());

        h_edge[1] = h_edge[0];
        h_edge[1].sample_params.d_bitmask = d_zero_mask.ptr;
        h_edge[1].forced_mode = static_cast<uint8_t>(speculative::ForcedVerifyMode::Normal);

        DevBuf<float> d_edge_logits(h_edge_logits);
        DevBuf<SpecVerifyRowParams> d_edge_params(h_edge);
        DevBuf<SpecVerifyRowOutput> d_edge_out(2U);
        d_edge_out.fill_sentinel(kSentinelByte, stream.handle);
        d_scratch.fill_sentinel(kSentinelByte, stream.handle);

        ASSERT_EQ(speculative_verify_and_resample_f32(
                      d_edge_logits.ptr, d_edge_params.ptr, nullptr, d_edge_out.ptr, d_scratch.ptr,
                      d_scratch.bytes(), 2, kVocab, 8U, 0.0F, stream.handle),
                  WARP_OK);
        const auto edge_out = d_edge_out.download(stream.handle);

        EXPECT_EQ(edge_out[0].accepted, 0U);
        EXPECT_TRUE(is_allowed(edge_out[0].token_result.sampled_id));
        EXPECT_EQ(edge_out[0].token_result.top_count, 4U);
        for (uint32_t k = 0U; k < edge_out[0].token_result.top_count; ++k) {
            EXPECT_TRUE(is_allowed(edge_out[0].token_result.top_entries[k].token_id));
        }

        EXPECT_EQ(edge_out[1].accepted, 0U);
        EXPECT_EQ(edge_out[1].token_result.sampled_id, -1);
        EXPECT_TRUE(std::isinf(edge_out[1].token_result.sampled_logprob) &&
                    edge_out[1].token_result.sampled_logprob < 0.0F);
        EXPECT_FALSE(std::isnan(edge_out[1].token_result.sampled_logprob));
        EXPECT_EQ(edge_out[1].token_result.top_count, 0U);
        expect_unused_top_entries_clean(edge_out[1].token_result);
    }
}

// ============================================================================
// 4. ForcedVerifyMode, T = 0 Greedy, final_logit_softcapping, and Large-Vocab
//    (V = 248,320) K = 7 (8-Row) Stress + CUDA Graph Replay Parity
// ============================================================================
TEST(SpecSparseTopkGpuTest, ForcedModesGreedySoftcapAndVocab248kStress) {
    StreamGuard stream;

    // 4A) Unaligned vocab (4099), softcap = 30.0F, ForceZeroAccept, ForceFullAccept, T = 0 greedy.
    {
        constexpr int kVocab = 4099;
        constexpr int kDraftLen = 7;
        constexpr int kRows = kDraftLen + 1;
        constexpr float kSoftcap = 30.0F;
        constexpr float kTemp = 0.85F;
        constexpr uint32_t kTopLp = kMaxTopLogprobs;
        constexpr int kMaxK = static_cast<int>(kMaxSpecSparseTopK);

        uint32_t rng = 0x55AA7788U;
        std::vector<float> h_logits(static_cast<size_t>(kRows * kVocab));
        for (float& x : h_logits) {
            x = rand_range(rng, -15.0F, 15.0F);
        }

        // Inject clear peaks > softcap so softcapping actively transforms logits.
        const std::array<int32_t, kRows> peaks = {17, 1025, 2048, 3071, 4098, 5, 1999, 3333};
        for (int r = 0; r < kRows; ++r) {
            h_logits[static_cast<size_t>((r * kVocab) + peaks[static_cast<size_t>(r)])] = 85.0F;
            h_logits[static_cast<size_t>((r * kVocab) +
                                         ((peaks[static_cast<size_t>(r)] + 1) % kVocab))] = 60.0F;
        }

        // Draft tokens match rows 0, 1, 2, 5 and mismatch rows 3, 4, 6.
        const std::array<int32_t, kDraftLen> draft = {17, 1025, 2048, 100, 200, 5, 300};
        std::vector<int32_t> h_sparse_ids(static_cast<size_t>(kDraftLen * kMaxK), -1);
        std::vector<float> h_sparse_probs(static_cast<size_t>(kDraftLen * kMaxK), 0.0F);
        std::array<uint8_t, kDraftLen> row_counts{};
        row_counts.fill(static_cast<uint8_t>(kMaxK));

        for (int j = 0; j < kDraftLen; ++j) {
            for (int m = 0; m < kMaxK; ++m) {
                const int32_t id =
                    (m == 0) ? draft[static_cast<size_t>(j)] : ((j * 97 + m * 31) % kVocab);
                h_sparse_ids[static_cast<size_t>((j * kMaxK) + m)] = id;
                h_sparse_probs[static_cast<size_t>((j * kMaxK) + m)] =
                    1.0F / static_cast<float>(kMaxK);
            }
        }

        DevBuf<int32_t> d_sparse_ids(h_sparse_ids);
        DevBuf<float> d_sparse_probs(h_sparse_probs);
        DevBuf<SpecVerifyRowOutput> d_out(kRows);
        DevBuf<uint8_t> d_scratch(sampling_scratch_bytes(kRows));

        // 4A-i) T = 0 greedy with SparseTopK + softcap = 30.0F (must leave logits read-only).
        {
            DevBuf<float> d_logits(h_logits);
            std::vector<SpecVerifyRowParams> h_params(kRows);
            for (int r = 0; r < kRows; ++r) {
                auto& rp = h_params[static_cast<size_t>(r)];
                rp.sample_params.temperature = 0.0F;
                rp.sample_params.top_logprobs = kTopLp;
                rp.reject_mode = static_cast<uint8_t>(SpecRejectMode::SparseTopK);
                if (r < kDraftLen) {
                    rp.draft_token_id = draft[static_cast<size_t>(r)];
                    rp.d_draft_topk_ids = d_sparse_ids.ptr + (r * kMaxK);
                    rp.d_draft_topk_probs = d_sparse_probs.ptr + (r * kMaxK);
                    rp.draft_topk_k = static_cast<uint8_t>(kMaxK);
                }
            }
            DevBuf<SpecVerifyRowParams> d_params(h_params);
            d_out.fill_sentinel(kSentinelByte, stream.handle);
            d_scratch.fill_sentinel(kSentinelByte, stream.handle);

            ASSERT_EQ(speculative_verify_and_resample_f32(
                          d_logits.ptr, d_params.ptr, nullptr, d_out.ptr, d_scratch.ptr,
                          d_scratch.bytes(), kRows, kVocab, kTopLp, kSoftcap, stream.handle),
                      WARP_OK);
            const auto out = d_out.download(stream.handle);

            for (int r = 0; r < kRows; ++r) {
                const OracleRow ref =
                    compute_fp64_oracle(h_logits.data() + static_cast<size_t>(r * kVocab), kVocab,
                                        kSoftcap, {}, nullptr, kTopLp);
                const auto& got = out[static_cast<size_t>(r)];
                EXPECT_EQ(got.token_result.sampled_id, ref.argmax_id);
                const uint8_t exp_acc =
                    (r < kDraftLen && draft[static_cast<size_t>(r)] == ref.argmax_id) ? 1U : 0U;
                EXPECT_EQ(got.accepted, exp_acc) << "r=" << r;
                EXPECT_NEAR(got.token_result.sampled_logprob,
                            static_cast<float>(ref.max_logit - ref.lse), kLogprobTol);
                ASSERT_EQ(got.token_result.top_count, kTopLp);
                for (uint32_t k = 0U; k < kTopLp; ++k) {
                    EXPECT_EQ(got.token_result.top_entries[k].token_id, ref.top_entries[k].first);
                    EXPECT_NEAR(got.token_result.top_entries[k].logprob,
                                static_cast<float>(ref.top_entries[k].second), kLogprobTol);
                }
            }

            // Greedy mode must not overwrite d_logits.
            const auto logits_after = d_logits.download(stream.handle);
            EXPECT_EQ(
                std::memcmp(h_logits.data(), logits_after.data(), h_logits.size() * sizeof(float)),
                0);
        }

        // 4A-ii) ForceZeroAccept & ForceFullAccept with T = 0.85F, softcap = 30.0F, SparseTopK.
        std::vector<float> cpu_probs;
        ASSERT_NO_FATAL_FAILURE(compute_target_probs_from_logits(
            h_logits.data(), kRows, kVocab, kTemp, kSoftcap, nullptr, cpu_probs));

        for (const auto mode : {speculative::ForcedVerifyMode::ForceZeroAccept,
                                speculative::ForcedVerifyMode::ForceFullAccept}) {
            constexpr uint64_t kSeed = 13579ULL;
            constexpr uint64_t kStep = 42ULL;
            DevBuf<float> d_logits(h_logits);
            std::vector<SpecVerifyRowParams> h_params(kRows);
            for (int r = 0; r < kRows; ++r) {
                auto& rp = h_params[static_cast<size_t>(r)];
                rp.sample_params.temperature = kTemp;
                rp.sample_params.top_p = 1.0F;
                rp.sample_params.seed = kSeed;
                rp.sample_params.step_idx = kStep + static_cast<uint64_t>(r);
                rp.sample_params.top_logprobs = kTopLp;
                rp.reject_mode = static_cast<uint8_t>(SpecRejectMode::SparseTopK);
                rp.forced_mode = static_cast<uint8_t>(mode);
                if (r < kDraftLen) {
                    rp.draft_token_id = draft[static_cast<size_t>(r)];
                    rp.d_draft_topk_ids = d_sparse_ids.ptr + (r * kMaxK);
                    rp.d_draft_topk_probs = d_sparse_probs.ptr + (r * kMaxK);
                    rp.draft_topk_k = static_cast<uint8_t>(kMaxK);
                }
            }
            DevBuf<SpecVerifyRowParams> d_params(h_params);
            d_out.fill_sentinel(kSentinelByte, stream.handle);
            d_scratch.fill_sentinel(kSentinelByte, stream.handle);

            ASSERT_EQ(speculative_verify_and_resample_f32(
                          d_logits.ptr, d_params.ptr, nullptr, d_out.ptr, d_scratch.ptr,
                          d_scratch.bytes(), kRows, kVocab, kTopLp, kSoftcap, stream.handle),
                      WARP_OK);
            const auto out = d_out.download(stream.handle);

            const speculative::VerifyDecision cpu_dec =
                speculative::verify_stochastic_sparse_topk_prefix(
                    speculative::SparseTopKVerifyParams{
                        .draft_tokens = draft,
                        .target_probs = cpu_probs,
                        .draft_topk_ids = h_sparse_ids,
                        .draft_topk_probs = h_sparse_probs,
                        .row_topk_counts = row_counts,
                        .max_top_k = kMaxK,
                        .vocab_size = kVocab,
                        .seed = kSeed,
                        .step_idx = kStep,
                        .forced_mode = mode,
                    });

            if (mode == speculative::ForcedVerifyMode::ForceZeroAccept) {
                for (int r = 0; r < kRows; ++r) {
                    EXPECT_EQ(out[static_cast<size_t>(r)].accepted, 0U);
                }
                EXPECT_EQ(out[0].token_result.sampled_id, cpu_dec.bonus_or_recovery_token);
            } else {
                for (int j = 0; j < kDraftLen; ++j) {
                    const OracleRow ref =
                        compute_fp64_oracle(h_logits.data() + static_cast<size_t>(j * kVocab),
                                            kVocab, kSoftcap, {}, nullptr, kTopLp);
                    EXPECT_EQ(out[static_cast<size_t>(j)].accepted, 1U);
                    EXPECT_EQ(out[static_cast<size_t>(j)].token_result.sampled_id,
                              draft[static_cast<size_t>(j)]);
                    const double ref_lp =
                        ref.transformed[static_cast<size_t>(draft[static_cast<size_t>(j)])] -
                        ref.lse;
                    EXPECT_NEAR(out[static_cast<size_t>(j)].token_result.sampled_logprob,
                                static_cast<float>(ref_lp), kLogprobTol);
                }
                EXPECT_EQ(out[kDraftLen].accepted, 0U);
                EXPECT_EQ(out[kDraftLen].token_result.sampled_id, cpu_dec.bonus_or_recovery_token);
            }
        }
    }

    // 4B) Large vocab (V = 248,320), K = 7 (8 rows) stress + CPU parity + CUDA Graph replay!
    {
        constexpr int kVocab = 248320;
        constexpr int kDraftLen = 7;
        constexpr int kRows = kDraftLen + 1;
        constexpr float kTemp = 0.9F;
        constexpr uint32_t kTopLp = kMaxTopLogprobs;
        constexpr int kMaxK = static_cast<int>(kMaxSpecSparseTopK);

        uint32_t rng = 0x24832099U;
        std::vector<float> h_logits(static_cast<size_t>(kRows * kVocab));
        for (float& x : h_logits) {
            x = rand_range(rng, -6.0F, 4.0F);
        }

        // Plant concentrated target peaks + sparse Top-16 lists spanning the full 248,320 vocab.
        std::vector<int32_t> h_sparse_ids(static_cast<size_t>(kDraftLen * kMaxK), -1);
        std::vector<float> h_sparse_probs(static_cast<size_t>(kDraftLen * kMaxK), 0.0F);
        std::array<int32_t, kDraftLen> draft{};
        std::array<uint8_t, kDraftLen> row_counts = {16U, 16U, 8U, 0U, 16U, 12U, 16U};

        for (int j = 0; j < kDraftLen; ++j) {
            const int cnt = static_cast<int>(row_counts[static_cast<size_t>(j)]);
            float* row_l = h_logits.data() + static_cast<size_t>(j * kVocab);
            const int32_t base_id = (j * 31001 + 17) % kVocab;
            for (int m = 0; m < kMaxK; ++m) {
                const int32_t id = (base_id + (m * 14983)) % kVocab;
                // Spread strong target mass across sparse entries and one out-of-shortlist peak
                // so residual resampling exercises full-vocab 248,320 scan cleanly.
                row_l[id] = 14.0F - (0.35F * static_cast<float>(m));
                if (m < cnt) {
                    h_sparse_ids[static_cast<size_t>((j * kMaxK) + m)] = id;
                    // Truncated mass (~0.80) on odd rows, full mass (1.0) on even rows.
                    const float scale = ((j & 1) == 0) ? 1.0F : 0.80F;
                    h_sparse_probs[static_cast<size_t>((j * kMaxK) + m)] =
                        scale / static_cast<float>(cnt);
                }
            }
            const int32_t extra_peak = (base_id + 123457) % kVocab;
            row_l[extra_peak] = 15.2F;
            // Pick draft tokens mixing high-accept and likely-reject positions.
            draft[static_cast<size_t>(j)] = (base_id + ((j % 4) * 14983)) % kVocab;
        }
        // Bonus row peaks.
        float* bonus_l = h_logits.data() + static_cast<size_t>(kDraftLen * kVocab);
        bonus_l[248319] = 15.5F;
        bonus_l[100001] = 15.0F;
        bonus_l[42] = 14.5F;

        DevBuf<int32_t> d_sparse_ids(h_sparse_ids);
        DevBuf<float> d_sparse_probs(h_sparse_probs);
        DevBuf<uint8_t> d_scratch(sampling_scratch_bytes(kRows));

        for (const float softcap : {0.0F, 30.0F}) {
            std::vector<float> cpu_probs;
            ASSERT_NO_FATAL_FAILURE(compute_target_probs_from_logits(
                h_logits.data(), kRows, kVocab, kTemp, softcap, nullptr, cpu_probs));

            constexpr uint64_t kSeed = 0x10203040ULL;
            constexpr uint64_t kStep = 77ULL;
            std::vector<SpecVerifyRowParams> h_params(kRows);
            for (int r = 0; r < kRows; ++r) {
                auto& rp = h_params[static_cast<size_t>(r)];
                rp.sample_params.temperature = kTemp;
                rp.sample_params.top_p = 1.0F;
                rp.sample_params.seed = kSeed;
                rp.sample_params.step_idx = kStep + static_cast<uint64_t>(r);
                rp.sample_params.top_logprobs = kTopLp;
                rp.reject_mode = static_cast<uint8_t>(SpecRejectMode::SparseTopK);
                if (r < kDraftLen) {
                    rp.draft_token_id = draft[static_cast<size_t>(r)];
                    rp.d_draft_topk_ids = d_sparse_ids.ptr + (r * kMaxK);
                    rp.d_draft_topk_probs = d_sparse_probs.ptr + (r * kMaxK);
                    rp.draft_topk_k = row_counts[static_cast<size_t>(r)];
                } else {
                    rp.draft_token_id = -1;
                    rp.draft_topk_k = 0U;
                }
            }

            DevBuf<float> d_logits_eager(h_logits);
            DevBuf<SpecVerifyRowParams> d_params(h_params);
            DevBuf<SpecVerifyRowOutput> d_out_eager(kRows);
            d_out_eager.fill_sentinel(kSentinelByte, stream.handle);
            d_scratch.fill_sentinel(kSentinelByte, stream.handle);

            {
                const PdlScope pdl_scope;
                ASSERT_EQ(speculative_verify_and_resample_f32(
                              d_logits_eager.ptr, d_params.ptr, nullptr, d_out_eager.ptr,
                              d_scratch.ptr, d_scratch.bytes(), kRows, kVocab, kTopLp, softcap,
                              stream.handle),
                          WARP_OK);
            }
            const auto out_eager = d_out_eager.download(stream.handle);

            // Verify every row's logprobs & top-20 against independent FP64 oracle.
            for (int r = 0; r < kRows; ++r) {
                const OracleRow ref =
                    compute_fp64_oracle(h_logits.data() + static_cast<size_t>(r * kVocab), kVocab,
                                        softcap, {}, nullptr, kTopLp);
                const auto& got = out_eager[static_cast<size_t>(r)];
                ASSERT_GE(got.token_result.sampled_id, 0);
                ASSERT_LT(got.token_result.sampled_id, kVocab);
                const double ref_lp =
                    ref.transformed[static_cast<size_t>(got.token_result.sampled_id)] - ref.lse;
                EXPECT_NEAR(got.token_result.sampled_logprob, static_cast<float>(ref_lp),
                            kLogprobTol)
                    << "softcap=" << softcap << " r=" << r;
                ASSERT_EQ(got.token_result.top_count, kTopLp);
                for (uint32_t k = 0U; k < kTopLp; ++k) {
                    EXPECT_EQ(got.token_result.top_entries[k].token_id, ref.top_entries[k].first);
                    EXPECT_NEAR(got.token_result.top_entries[k].logprob,
                                static_cast<float>(ref.top_entries[k].second), kLogprobTol);
                }
                expect_unused_top_entries_clean(got.token_result);
            }

            // Cross-check reconstructed prefix decision against pure-CPU oracle.
            const speculative::SparseTopKVerifyParams cpu_params{
                .draft_tokens = draft,
                .target_probs = cpu_probs,
                .draft_topk_ids = h_sparse_ids,
                .draft_topk_probs = h_sparse_probs,
                .row_topk_counts = row_counts,
                .max_top_k = kMaxK,
                .vocab_size = kVocab,
                .seed = kSeed,
                .step_idx = kStep,
                .forced_mode = speculative::ForcedVerifyMode::Normal,
            };
            const speculative::VerifyDecision cpu_dec =
                speculative::verify_stochastic_sparse_topk_prefix(cpu_params);
            const speculative::VerifyDecision gpu_dec = reconstruct_prefix_decision(
                draft, out_eager, speculative::ForcedVerifyMode::Normal);
            if (!is_prefix_near_fp_boundary(cpu_params)) {
                EXPECT_EQ(gpu_dec.accepted_count, cpu_dec.accepted_count);
                EXPECT_EQ(gpu_dec.committed_count, cpu_dec.committed_count);
                EXPECT_EQ(gpu_dec.rejected_pos, cpu_dec.rejected_pos);
                EXPECT_EQ(gpu_dec.bonus_or_recovery_token, cpu_dec.bonus_or_recovery_token);
            }

            // CUDA Graph capture & replay MUST match eager execution bit-for-bit.
            if (softcap == 0.0F) {
                DevBuf<float> d_logits_graph(h_logits);
                DevBuf<SpecVerifyRowOutput> d_out_graph(kRows);

                ScopedCudaGraph graph;
                ScopedCudaGraphExec exec;
                ASSERT_EQ(cudaStreamBeginCapture(stream.handle, cudaStreamCaptureModeThreadLocal),
                          cudaSuccess);
                {
                    const PdlScope pdl_scope;
                    ASSERT_EQ(speculative_verify_and_resample_f32(
                                  d_logits_graph.ptr, d_params.ptr, nullptr, d_out_graph.ptr,
                                  d_scratch.ptr, d_scratch.bytes(), kRows, kVocab, kTopLp, softcap,
                                  stream.handle),
                              WARP_OK);
                }
                ASSERT_EQ(cudaStreamEndCapture(stream.handle, &graph.handle), cudaSuccess);
                ASSERT_EQ(cudaGraphInstantiate(&exec.handle, graph.handle, 0ULL), cudaSuccess);

                d_logits_graph.upload(h_logits, stream.handle);
                d_out_graph.fill_sentinel(kSentinelByte, stream.handle);
                d_scratch.fill_sentinel(kSentinelByte, stream.handle);
                ASSERT_EQ(cudaGraphLaunch(exec.handle, stream.handle), cudaSuccess);
                ASSERT_EQ(cudaStreamSynchronize(stream.handle), cudaSuccess);

                const auto out_graph = d_out_graph.download(stream.handle);
                for (int r = 0; r < kRows; ++r) {
                    expect_spec_row_bit_equal(out_graph[static_cast<size_t>(r)],
                                              out_eager[static_cast<size_t>(r)]);
                }
            }
        }
    }
}

} // namespace
} // namespace warp::sampling
