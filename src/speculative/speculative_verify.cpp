#include "warp/speculative/speculative_verify.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>

namespace warp::speculative {
namespace {

[[nodiscard]] bool is_valid_forced_mode(ForcedVerifyMode mode) noexcept {
    using enum ForcedVerifyMode;
    return mode == Normal || mode == ForceZeroAccept || mode == ForceFullAccept;
}

[[nodiscard]] bool is_valid_uniform(float u) noexcept {
    return std::isfinite(u) && u >= 0.0F && u < 1.0F;
}

[[nodiscard]] bool validate_prob_row(std::span<const float> row, bool require_positive_sum,
                                     double& sum_out) noexcept {
    double sum = 0.0;
    for (const float p : row) {
        if (!std::isfinite(p) || p < 0.0F) {
            return false;
        }
        sum += static_cast<double>(p);
    }
    if (require_positive_sum && sum <= 0.0) {
        return false;
    }
    sum_out = sum;
    return true;
}

[[nodiscard]] int32_t sample_categorical(std::span<const float> probs, float u) noexcept {
    double total = 0.0;
    int32_t last_positive = -1;
    for (size_t v = 0U; v < probs.size(); ++v) {
        const auto p = static_cast<double>(probs[v]);
        if (p > 0.0) {
            total += p;
            last_positive = static_cast<int32_t>(v);
        }
    }
    if (last_positive < 0 || total <= 0.0) {
        return -1;
    }
    const double threshold = static_cast<double>(u) * total;
    double cdf = 0.0;
    for (size_t v = 0U; v < probs.size(); ++v) {
        const auto p = static_cast<double>(probs[v]);
        if (p <= 0.0) {
            continue;
        }
        cdf += p;
        if (cdf > threshold) {
            return static_cast<int32_t>(v);
        }
    }
    return last_positive;
}

[[nodiscard]] int32_t sample_residual_point_mass(std::span<const float> target_row,
                                                 int32_t rejected_draft_id, float u) noexcept {
    double total = 0.0;
    int32_t last_positive = -1;
    for (size_t v = 0U; v < target_row.size(); ++v) {
        if (std::cmp_equal(v, rejected_draft_id)) {
            continue;
        }
        const auto p = static_cast<double>(target_row[v]);
        if (p > 0.0) {
            total += p;
            last_positive = static_cast<int32_t>(v);
        }
    }
    if (last_positive < 0 || total <= 0.0) {
        return sample_categorical(target_row, u);
    }
    const double threshold = static_cast<double>(u) * total;
    double cdf = 0.0;
    for (size_t v = 0U; v < target_row.size(); ++v) {
        if (std::cmp_equal(v, rejected_draft_id)) {
            continue;
        }
        const auto p = static_cast<double>(target_row[v]);
        if (p <= 0.0) {
            continue;
        }
        cdf += p;
        if (cdf > threshold) {
            return static_cast<int32_t>(v);
        }
    }
    return last_positive;
}

[[nodiscard]] int32_t sample_residual_full(std::span<const float> target_row,
                                           std::span<const float> draft_row, float u) noexcept {
    double total = 0.0;
    int32_t last_positive = -1;
    for (size_t v = 0U; v < target_row.size(); ++v) {
        const double diff = static_cast<double>(target_row[v]) - static_cast<double>(draft_row[v]);
        if (diff > 0.0) {
            total += diff;
            last_positive = static_cast<int32_t>(v);
        }
    }
    if (last_positive < 0 || total <= 0.0) {
        return sample_categorical(target_row, u);
    }
    const double threshold = static_cast<double>(u) * total;
    double cdf = 0.0;
    for (size_t v = 0U; v < target_row.size(); ++v) {
        const double diff = static_cast<double>(target_row[v]) - static_cast<double>(draft_row[v]);
        if (diff <= 0.0) {
            continue;
        }
        cdf += diff;
        if (cdf > threshold) {
            return static_cast<int32_t>(v);
        }
    }
    return last_positive;
}

void finalize_decision(std::span<const int32_t> draft_tokens, int accepted, int32_t next_token,
                       VerifyDecision& out) noexcept {
    const auto draft_len = static_cast<int>(draft_tokens.size());
    out = VerifyDecision{};
    out.accepted_count = accepted;
    out.committed_count = accepted + 1;
    out.all_drafts_accepted = (accepted == draft_len);
    out.rejected_pos = (accepted < draft_len) ? accepted : -1;
    out.bonus_or_recovery_token = next_token;
    for (int i = 0; i < accepted; ++i) {
        out.committed_tokens[static_cast<size_t>(i)] = draft_tokens[static_cast<size_t>(i)];
    }
    out.committed_tokens[static_cast<size_t>(accepted)] = next_token;
}

// Validate stochastic verification shapes, token bounds, uniforms, and simplex rows up front
// so the rejection sampling loop cannot observe invalid probabilities or indices.
[[nodiscard]] bool
validate_stochastic_verify_inputs(const StochasticVerifyParams& params) noexcept {
    const size_t draft_len = params.draft_tokens.size();
    if (!is_valid_forced_mode(params.forced_mode) || params.vocab_size <= 0 ||
        draft_len > static_cast<size_t>(kMaxSpecDraftTokens) ||
        params.accept_uniforms.size() != draft_len || !is_valid_uniform(params.resample_uniform)) {
        return false;
    }

    const auto vocab_u = static_cast<size_t>(params.vocab_size);
    const bool has_full_draft_probs = !params.draft_probs.empty();
    if (params.target_probs.size() != (draft_len + 1U) * vocab_u ||
        (has_full_draft_probs && params.draft_probs.size() != draft_len * vocab_u)) {
        return false;
    }

    for (size_t j = 0U; j < draft_len; ++j) {
        if (params.draft_tokens[j] < 0 || params.draft_tokens[j] >= params.vocab_size ||
            !is_valid_uniform(params.accept_uniforms[j])) {
            return false;
        }
    }

    for (size_t j = 0U; j <= draft_len; ++j) {
        if (double row_sum = 0.0;
            !validate_prob_row(params.target_probs.subspan(j * vocab_u, vocab_u), true, row_sum)) {
            return false;
        }
    }
    if (has_full_draft_probs) {
        for (size_t j = 0U; j < draft_len; ++j) {
            if (double row_sum = 0.0; !validate_prob_row(
                    params.draft_probs.subspan(j * vocab_u, vocab_u), true, row_sum)) {
                return false;
            }
        }
    }
    return true;
}

struct SparseProbEntry {
    int32_t id = -1;
    double prob = 0.0;
};

[[nodiscard]] bool validate_sparse_topk_row(std::span<const int32_t> ids,
                                            std::span<const float> probs, int vocab_size) noexcept {
    constexpr double kMaxSparseSum = 1.0 + 1.0e-3;
    double sum = 0.0;
    for (size_t m = 0U; m < ids.size(); ++m) {
        const int32_t id = ids[m];
        const float prob = probs[m];
        if ((id != -1 && (id < 0 || id >= vocab_size)) || !std::isfinite(prob) || prob < 0.0F) {
            return false;
        }
        if (id >= 0) {
            sum += static_cast<double>(prob);
        }
    }
    return sum <= kMaxSparseSum;
}

[[nodiscard]] bool
validate_sparse_topk_verify_inputs(const SparseTopKVerifyParams& params) noexcept {
    const size_t draft_len = params.draft_tokens.size();
    if (!is_valid_forced_mode(params.forced_mode) || params.vocab_size <= 0 ||
        params.max_top_k <= 0 || params.max_top_k > kMaxSpecSparseTopK ||
        draft_len > static_cast<size_t>(kMaxSpecDraftTokens) ||
        params.row_topk_counts.size() != draft_len) {
        return false;
    }

    const auto vocab_u = static_cast<size_t>(params.vocab_size);
    const auto max_k_u = static_cast<size_t>(params.max_top_k);
    if (params.target_probs.size() != (draft_len + 1U) * vocab_u) {
        return false;
    }

    bool any_sparse_row = false;
    for (size_t j = 0U; j < draft_len; ++j) {
        if (params.draft_tokens[j] < 0 || params.draft_tokens[j] >= params.vocab_size ||
            std::cmp_greater(params.row_topk_counts[j], params.max_top_k)) {
            return false;
        }
        if (params.row_topk_counts[j] > 0U) {
            any_sparse_row = true;
        }
    }

    const size_t expected_sparse = draft_len * max_k_u;
    const bool sparse_sizes_match = params.draft_topk_ids.size() == expected_sparse &&
                                    params.draft_topk_probs.size() == expected_sparse;
    const bool sparse_both_empty = params.draft_topk_ids.empty() && params.draft_topk_probs.empty();
    if (any_sparse_row ? !sparse_sizes_match : !(sparse_sizes_match || sparse_both_empty)) {
        return false;
    }

    for (size_t j = 0U; j <= draft_len; ++j) {
        if (double row_sum = 0.0;
            !validate_prob_row(params.target_probs.subspan(j * vocab_u, vocab_u), true, row_sum)) {
            return false;
        }
    }
    for (size_t j = 0U; j < draft_len; ++j) {
        const size_t row_k = params.row_topk_counts[j];
        if (row_k > 0U &&
            !validate_sparse_topk_row(params.draft_topk_ids.subspan(j * max_k_u, row_k),
                                      params.draft_topk_probs.subspan(j * max_k_u, row_k),
                                      params.vocab_size)) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] size_t collect_sorted_sparse_row(
    std::span<const int32_t> ids, std::span<const float> probs,
    std::array<SparseProbEntry, static_cast<size_t>(kMaxSpecSparseTopK)>& out) noexcept {
    size_t count = 0U;
    for (size_t m = 0U; m < ids.size(); ++m) {
        if (ids[m] >= 0 && probs[m] > 0.0F) {
            out[count++] = SparseProbEntry{.id = ids[m], .prob = static_cast<double>(probs[m])};
        }
    }
    std::ranges::sort(std::span<SparseProbEntry>(out.data(), count),
                      [](const SparseProbEntry& lhs, const SparseProbEntry& rhs) noexcept {
                          return lhs.id < rhs.id;
                      });
    size_t merged = 0U;
    for (size_t i = 0U; i < count; ++i) {
        if (merged > 0U && out[merged - 1U].id == out[i].id) {
            out[merged - 1U].prob += out[i].prob;
        } else {
            out[merged++] = out[i];
        }
    }
    double sum_q = 0.0;
    for (size_t i = 0U; i < merged; ++i) {
        sum_q += out[i].prob;
    }
    if (sum_q <= 0.0) {
        return 0U;
    }
    for (size_t i = 0U; i < merged; ++i) {
        out[i].prob /= sum_q;
    }
    return merged;
}

[[nodiscard]] double lookup_sparse_prob(std::span<const SparseProbEntry> entries,
                                        int32_t token_id) noexcept {
    for (const SparseProbEntry& entry : entries) {
        if (entry.id == token_id) {
            return entry.prob;
        }
        if (entry.id > token_id) {
            break;
        }
    }
    return 0.0;
}

[[nodiscard]] int32_t sample_residual_sparse_topk(std::span<const float> target_row,
                                                  std::span<const SparseProbEntry> sparse_entries,
                                                  float u) noexcept {
    double total = 0.0;
    int32_t last_positive = -1;
    size_t cursor = 0U;
    for (size_t v = 0U; v < target_row.size(); ++v) {
        double q_v = 0.0;
        if (cursor < sparse_entries.size() && std::cmp_equal(v, sparse_entries[cursor].id)) {
            q_v = sparse_entries[cursor].prob;
            ++cursor;
        }
        const double diff = static_cast<double>(target_row[v]) - q_v;
        if (diff > 0.0) {
            total += diff;
            last_positive = static_cast<int32_t>(v);
        }
    }
    if (last_positive < 0 || total <= 0.0) {
        return sample_categorical(target_row, u);
    }
    const double threshold = static_cast<double>(u) * total;
    double cdf = 0.0;
    cursor = 0U;
    for (size_t v = 0U; v < target_row.size(); ++v) {
        double q_v = 0.0;
        if (cursor < sparse_entries.size() && std::cmp_equal(v, sparse_entries[cursor].id)) {
            q_v = sparse_entries[cursor].prob;
            ++cursor;
        }
        const double diff = static_cast<double>(target_row[v]) - q_v;
        if (diff <= 0.0) {
            continue;
        }
        cdf += diff;
        if (cdf > threshold) {
            return static_cast<int32_t>(v);
        }
    }
    return last_positive;
}

[[nodiscard]] bool grant_one_round_robin_pass(std::span<const int> requested_k,
                                              std::span<int> granted_k_out,
                                              int& remaining_draft) noexcept {
    bool progressed = false;
    for (size_t i = 0U; i < requested_k.size(); ++i) {
        if (remaining_draft <= 0) {
            break;
        }
        if (const int cap = std::min(requested_k[i], kMaxSpecDraftTokens); granted_k_out[i] < cap) {
            ++granted_k_out[i];
            --remaining_draft;
            progressed = true;
        }
    }
    return progressed;
}

// Compute lossless Leviathan/Chen acceptance probability min(1, p(d) / q(d)); when draft_row is
// empty the draft distribution is a point mass at d so q(d) = 1.
[[nodiscard]] double compute_stochastic_accept_prob(std::span<const float> p_row,
                                                    std::span<const float> q_row,
                                                    int32_t draft_token) noexcept {
    const auto p_d = static_cast<double>(p_row[static_cast<size_t>(draft_token)]);
    if (q_row.empty()) {
        return std::min(1.0, p_d);
    }
    const auto q_d = static_cast<double>(q_row[static_cast<size_t>(draft_token)]);
    if (p_d <= 0.0) {
        return 0.0;
    }
    if (q_d <= 0.0) {
        return 1.0;
    }
    return std::min(1.0, p_d / q_d);
}

} // namespace

warp_status_t allocate_batch_draft_budgets(std::span<const int> requested_k, int max_total_rows,
                                           std::span<int> granted_k_out) noexcept {
    if (requested_k.size() != granted_k_out.size()) {
        return WARP_ERR_INVALID_ARG;
    }
    std::ranges::fill(granted_k_out, 0);
    if (max_total_rows < 0 || max_total_rows > kMaxSpecBatchRows) {
        return WARP_ERR_INVALID_ARG;
    }
    if (requested_k.empty()) {
        return WARP_OK;
    }
    if (requested_k.size() > static_cast<size_t>(max_total_rows)) {
        return WARP_ERR_INVALID_ARG;
    }
    for (const int req : requested_k) {
        if (req < 0) {
            return WARP_ERR_INVALID_ARG;
        }
    }

    int remaining_draft = max_total_rows - static_cast<int>(requested_k.size());
    bool progressed = true;
    while (remaining_draft > 0 && progressed) {
        progressed = grant_one_round_robin_pass(requested_k, granted_k_out, remaining_draft);
    }
    return WARP_OK;
}

void philox_uniform_pair_f32(uint64_t seed, uint64_t step_idx, uint32_t salt, float& u0,
                             float& u1) noexcept {
    constexpr uint32_t kM0 = 0xD2511F53U;
    constexpr uint32_t kM1 = 0xCD9E8D57U;
    constexpr uint32_t kW0 = 0x9E3779B9U;
    constexpr uint32_t kW1 = 0xBB67AE85U;

    auto k0 = static_cast<uint32_t>(seed);
    auto k1 = static_cast<uint32_t>(seed >> 32U);
    auto c0 = static_cast<uint32_t>(step_idx);
    auto c1 = static_cast<uint32_t>(step_idx >> 32U);
    uint32_t c2 = salt;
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
    u0 = static_cast<float>(c0 >> 8U) * (1.0F / 16777216.0F);
    u1 = static_cast<float>(c1 >> 8U) * (1.0F / 16777216.0F);
}

float philox_uniform_f32(uint64_t seed, uint64_t step_idx) noexcept {
    float u0 = 0.0F;
    float u1 = 0.0F;
    philox_uniform_pair_f32(seed, step_idx, 0U, u0, u1);
    return u0;
}

warp_status_t compute_masked_softmax_probs(std::span<const float> logits, float temperature,
                                           std::span<const uint32_t> bitmask,
                                           std::span<float> probs_out) noexcept {
    if (logits.empty() || logits.size() != probs_out.size() || !std::isfinite(temperature) ||
        temperature <= 0.0F) {
        std::ranges::fill(probs_out, 0.0F);
        return WARP_ERR_INVALID_ARG;
    }
    if (const size_t required_words = (logits.size() + 31U) / 32U;
        !bitmask.empty() && bitmask.size() < required_words) {
        std::ranges::fill(probs_out, 0.0F);
        return WARP_ERR_INVALID_ARG;
    }

    const auto is_allowed = [&](size_t idx) noexcept {
        if (bitmask.empty()) {
            return true;
        }
        return ((bitmask[idx >> 5U] >> (idx & 31U)) & 1U) != 0U;
    };

    double max_scaled = -std::numeric_limits<double>::infinity();
    const double inv_temp = 1.0 / static_cast<double>(temperature);
    for (size_t i = 0U; i < logits.size(); ++i) {
        if (!is_allowed(i)) {
            continue;
        }
        if (std::isinf(logits[i]) && std::signbit(logits[i])) {
            continue;
        }
        if (!std::isfinite(logits[i])) {
            std::ranges::fill(probs_out, 0.0F);
            return WARP_ERR_INVALID_ARG;
        }
        const double scaled = static_cast<double>(logits[i]) * inv_temp;
        max_scaled = std::max(max_scaled, scaled);
    }

    if (!std::isfinite(max_scaled)) {
        std::ranges::fill(probs_out, 0.0F);
        return WARP_ERR_INVALID_ARG;
    }

    double sum_exp = 0.0;
    for (size_t i = 0U; i < logits.size(); ++i) {
        if (!is_allowed(i) || !std::isfinite(logits[i])) {
            probs_out[i] = 0.0F;
            continue;
        }
        const double w = std::exp((static_cast<double>(logits[i]) * inv_temp) - max_scaled);
        probs_out[i] = static_cast<float>(w);
        sum_exp += w;
    }

    if (sum_exp <= 0.0 || !std::isfinite(sum_exp)) {
        std::ranges::fill(probs_out, 0.0F);
        return WARP_ERR_INVALID_ARG;
    }

    const double inv_sum = 1.0 / sum_exp;
    for (float& prob : probs_out) {
        prob = static_cast<float>(static_cast<double>(prob) * inv_sum);
    }
    return WARP_OK;
}

warp_status_t verify_greedy_prefix(std::span<const int32_t> draft_tokens,
                                   std::span<const int32_t> target_argmax_ids,
                                   ForcedVerifyMode forced_mode, VerifyDecision& out) noexcept {
    out = VerifyDecision{};
    if (!is_valid_forced_mode(forced_mode) ||
        draft_tokens.size() > static_cast<size_t>(kMaxSpecDraftTokens) ||
        target_argmax_ids.size() != draft_tokens.size() + 1U) {
        return WARP_ERR_INVALID_ARG;
    }
    for (const int32_t token : draft_tokens) {
        if (token < 0) {
            return WARP_ERR_INVALID_ARG;
        }
    }
    for (const int32_t token : target_argmax_ids) {
        if (token < 0) {
            return WARP_ERR_INVALID_ARG;
        }
    }

    const auto draft_len = static_cast<int>(draft_tokens.size());
    if (forced_mode == ForcedVerifyMode::ForceZeroAccept) {
        finalize_decision(draft_tokens, 0, target_argmax_ids[0], out);
        return WARP_OK;
    }
    if (forced_mode == ForcedVerifyMode::ForceFullAccept) {
        finalize_decision(draft_tokens, draft_len,
                          target_argmax_ids[static_cast<size_t>(draft_len)], out);
        return WARP_OK;
    }

    int accepted = 0;
    while (accepted < draft_len && draft_tokens[static_cast<size_t>(accepted)] ==
                                       target_argmax_ids[static_cast<size_t>(accepted)]) {
        ++accepted;
    }
    finalize_decision(draft_tokens, accepted, target_argmax_ids[static_cast<size_t>(accepted)],
                      out);
    return WARP_OK;
}

// Run lossless stochastic speculative rejection sampling across draft_tokens against target_probs
// (and optional full draft_probs), returning accepted prefix plus bonus or residual recovery token.
warp_status_t verify_stochastic_prefix(const StochasticVerifyParams& params,
                                       VerifyDecision& out) noexcept {
    out = VerifyDecision{};
    if (!validate_stochastic_verify_inputs(params)) {
        return WARP_ERR_INVALID_ARG;
    }

    const size_t draft_len = params.draft_tokens.size();
    const auto vocab_u = static_cast<size_t>(params.vocab_size);
    const bool has_full_draft_probs = !params.draft_probs.empty();

    if (params.forced_mode == ForcedVerifyMode::ForceZeroAccept) {
        const int32_t tok =
            sample_categorical(params.target_probs.subspan(0U, vocab_u), params.resample_uniform);
        if (tok < 0) {
            return WARP_ERR_INTERNAL;
        }
        finalize_decision(params.draft_tokens, 0, tok, out);
        return WARP_OK;
    }
    if (params.forced_mode == ForcedVerifyMode::ForceFullAccept) {
        const int32_t bonus = sample_categorical(
            params.target_probs.subspan(draft_len * vocab_u, vocab_u), params.resample_uniform);
        if (bonus < 0) {
            return WARP_ERR_INTERNAL;
        }
        finalize_decision(params.draft_tokens, static_cast<int>(draft_len), bonus, out);
        return WARP_OK;
    }

    for (size_t j = 0U; j < draft_len; ++j) {
        const std::span<const float> p_row = params.target_probs.subspan(j * vocab_u, vocab_u);
        const std::span<const float> q_row = has_full_draft_probs
                                                 ? params.draft_probs.subspan(j * vocab_u, vocab_u)
                                                 : std::span<const float>{};
        if (const int32_t d = params.draft_tokens[j];
            static_cast<double>(params.accept_uniforms[j]) >=
            compute_stochastic_accept_prob(p_row, q_row, d)) {
            const int32_t recovery =
                has_full_draft_probs
                    ? sample_residual_full(p_row, q_row, params.resample_uniform)
                    : sample_residual_point_mass(p_row, d, params.resample_uniform);
            if (recovery < 0) {
                return WARP_ERR_INTERNAL;
            }
            finalize_decision(params.draft_tokens, static_cast<int>(j), recovery, out);
            return WARP_OK;
        }
    }

    const int32_t bonus = sample_categorical(
        params.target_probs.subspan(draft_len * vocab_u, vocab_u), params.resample_uniform);
    if (bonus < 0) {
        return WARP_ERR_INTERNAL;
    }
    finalize_decision(params.draft_tokens, static_cast<int>(draft_len), bonus, out);
    return WARP_OK;
}

VerifyDecision verify_stochastic_sparse_topk_prefix(const SparseTopKVerifyParams& params) noexcept {
    VerifyDecision out{};
    if (!validate_sparse_topk_verify_inputs(params)) {
        return out;
    }

    const size_t draft_len = params.draft_tokens.size();
    const auto vocab_u = static_cast<size_t>(params.vocab_size);
    const auto max_k_u = static_cast<size_t>(params.max_top_k);

    if (params.forced_mode == ForcedVerifyMode::ForceZeroAccept) {
        const float u_res = philox_uniform_f32(params.seed, params.step_idx);
        if (const int32_t tok = sample_categorical(params.target_probs.subspan(0U, vocab_u), u_res);
            tok >= 0) {
            finalize_decision(params.draft_tokens, 0, tok, out);
        }
        return out;
    }
    if (params.forced_mode == ForcedVerifyMode::ForceFullAccept) {
        const float u_bonus =
            philox_uniform_f32(params.seed, params.step_idx + static_cast<uint64_t>(draft_len));
        if (const int32_t bonus = sample_categorical(
                params.target_probs.subspan(draft_len * vocab_u, vocab_u), u_bonus);
            bonus >= 0) {
            finalize_decision(params.draft_tokens, static_cast<int>(draft_len), bonus, out);
        }
        return out;
    }

    for (size_t j = 0U; j < draft_len; ++j) {
        const std::span<const float> p_row = params.target_probs.subspan(j * vocab_u, vocab_u);
        const int32_t draft_id = params.draft_tokens[j];
        const auto p_d = static_cast<double>(p_row[static_cast<size_t>(draft_id)]);
        const size_t row_k = params.row_topk_counts[j];

        std::array<SparseProbEntry, static_cast<size_t>(kMaxSpecSparseTopK)> sparse_buf{};
        size_t entry_count = 0U;
        double q_d = 0.0;
        if (row_k > 0U) {
            const std::span<const int32_t> row_ids =
                params.draft_topk_ids.subspan(j * max_k_u, row_k);
            const std::span<const float> row_probs =
                params.draft_topk_probs.subspan(j * max_k_u, row_k);
            entry_count = collect_sorted_sparse_row(row_ids, row_probs, sparse_buf);
            q_d = lookup_sparse_prob(
                std::span<const SparseProbEntry>(sparse_buf.data(), entry_count), draft_id);
        }

        const bool use_point_mass = (row_k == 0U) || (q_d <= 0.0);
        double accept_prob = 0.0;
        if (p_d > 0.0) {
            accept_prob = use_point_mass ? std::min(1.0, p_d) : std::min(1.0, p_d / q_d);
        }
        float u_acc = 0.0F;
        float u_res = 0.0F;
        philox_uniform_pair_f32(params.seed, params.step_idx + static_cast<uint64_t>(j),
                                kSpecVerifyPhiloxSalt, u_acc, u_res);
        if (static_cast<double>(u_acc) >= accept_prob) {
            const int32_t recovery =
                use_point_mass
                    ? sample_residual_point_mass(p_row, draft_id, u_res)
                    : sample_residual_sparse_topk(
                          p_row, std::span<const SparseProbEntry>(sparse_buf.data(), entry_count),
                          u_res);
            if (recovery >= 0) {
                finalize_decision(params.draft_tokens, static_cast<int>(j), recovery, out);
            }
            return out;
        }
    }

    const float u_bonus =
        philox_uniform_f32(params.seed, params.step_idx + static_cast<uint64_t>(draft_len));
    if (const int32_t bonus =
            sample_categorical(params.target_probs.subspan(draft_len * vocab_u, vocab_u), u_bonus);
        bonus >= 0) {
        finalize_decision(params.draft_tokens, static_cast<int>(draft_len), bonus, out);
    }
    return out;
}

} // namespace warp::speculative
