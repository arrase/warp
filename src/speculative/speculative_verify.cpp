#include "warp/speculative/speculative_verify.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>

namespace warp::speculative {
namespace {

[[nodiscard]] bool is_valid_forced_mode(ForcedVerifyMode mode) noexcept {
    return mode == ForcedVerifyMode::Normal || mode == ForcedVerifyMode::ForceZeroAccept ||
           mode == ForcedVerifyMode::ForceFullAccept;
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
    const int draft_len = static_cast<int>(draft_tokens.size());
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
[[nodiscard]] bool validate_stochastic_verify_inputs(
    std::span<const int32_t> draft_tokens, std::span<const float> target_probs,
    std::span<const float> draft_probs, int vocab_size, std::span<const float> accept_uniforms,
    float resample_uniform, ForcedVerifyMode forced_mode) noexcept {
    const size_t draft_len = draft_tokens.size();
    if (!is_valid_forced_mode(forced_mode) || vocab_size <= 0 ||
        draft_len > static_cast<size_t>(kMaxSpecDraftTokens) ||
        accept_uniforms.size() != draft_len || !is_valid_uniform(resample_uniform)) {
        return false;
    }

    const auto vocab_u = static_cast<size_t>(vocab_size);
    const bool has_full_draft_probs = !draft_probs.empty();
    if (target_probs.size() != (draft_len + 1U) * vocab_u ||
        (has_full_draft_probs && draft_probs.size() != draft_len * vocab_u)) {
        return false;
    }

    for (size_t j = 0U; j < draft_len; ++j) {
        if (draft_tokens[j] < 0 || draft_tokens[j] >= vocab_size ||
            !is_valid_uniform(accept_uniforms[j])) {
            return false;
        }
    }

    for (size_t j = 0U; j <= draft_len; ++j) {
        double row_sum = 0.0;
        if (!validate_prob_row(target_probs.subspan(j * vocab_u, vocab_u), true, row_sum)) {
            return false;
        }
    }
    if (has_full_draft_probs) {
        for (size_t j = 0U; j < draft_len; ++j) {
            double row_sum = 0.0;
            if (!validate_prob_row(draft_probs.subspan(j * vocab_u, vocab_u), true, row_sum)) {
                return false;
            }
        }
    }
    return true;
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
        progressed = false;
        for (size_t i = 0U; i < requested_k.size() && remaining_draft > 0; ++i) {
            const int cap = std::min(requested_k[i], kMaxSpecDraftTokens);
            if (granted_k_out[i] < cap) {
                ++granted_k_out[i];
                --remaining_draft;
                progressed = true;
            }
        }
    }
    return WARP_OK;
}

float philox_uniform_f32(uint64_t seed, uint64_t step_idx) noexcept {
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

warp_status_t compute_masked_softmax_probs(std::span<const float> logits, float temperature,
                                           std::span<const uint32_t> bitmask,
                                           std::span<float> probs_out) noexcept {
    if (logits.empty() || logits.size() != probs_out.size() || !std::isfinite(temperature) ||
        temperature <= 0.0F) {
        std::ranges::fill(probs_out, 0.0F);
        return WARP_ERR_INVALID_ARG;
    }
    const size_t required_words = (logits.size() + 31U) / 32U;
    if (!bitmask.empty() && bitmask.size() < required_words) {
        std::ranges::fill(probs_out, 0.0F);
        return WARP_ERR_INVALID_ARG;
    }

    const auto is_allowed = [&](size_t idx) noexcept -> bool {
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

    const int draft_len = static_cast<int>(draft_tokens.size());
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
warp_status_t verify_stochastic_prefix(std::span<const int32_t> draft_tokens,
                                       std::span<const float> target_probs,
                                       std::span<const float> draft_probs, int vocab_size,
                                       std::span<const float> accept_uniforms,
                                       float resample_uniform, ForcedVerifyMode forced_mode,
                                       VerifyDecision& out) noexcept {
    out = VerifyDecision{};
    if (!validate_stochastic_verify_inputs(draft_tokens, target_probs, draft_probs, vocab_size,
                                           accept_uniforms, resample_uniform, forced_mode)) {
        return WARP_ERR_INVALID_ARG;
    }

    const size_t draft_len = draft_tokens.size();
    const auto vocab_u = static_cast<size_t>(vocab_size);
    const bool has_full_draft_probs = !draft_probs.empty();

    if (forced_mode == ForcedVerifyMode::ForceZeroAccept) {
        const int32_t tok = sample_categorical(target_probs.subspan(0U, vocab_u), resample_uniform);
        if (tok < 0) {
            return WARP_ERR_INTERNAL;
        }
        finalize_decision(draft_tokens, 0, tok, out);
        return WARP_OK;
    }
    if (forced_mode == ForcedVerifyMode::ForceFullAccept) {
        const int32_t bonus = sample_categorical(target_probs.subspan(draft_len * vocab_u, vocab_u),
                                                 resample_uniform);
        if (bonus < 0) {
            return WARP_ERR_INTERNAL;
        }
        finalize_decision(draft_tokens, static_cast<int>(draft_len), bonus, out);
        return WARP_OK;
    }

    for (size_t j = 0U; j < draft_len; ++j) {
        const std::span<const float> p_row = target_probs.subspan(j * vocab_u, vocab_u);
        const std::span<const float> q_row = has_full_draft_probs
                                                 ? draft_probs.subspan(j * vocab_u, vocab_u)
                                                 : std::span<const float>{};
        const int32_t d = draft_tokens[j];
        if (static_cast<double>(accept_uniforms[j]) >=
            compute_stochastic_accept_prob(p_row, q_row, d)) {
            const int32_t recovery = has_full_draft_probs
                                         ? sample_residual_full(p_row, q_row, resample_uniform)
                                         : sample_residual_point_mass(p_row, d, resample_uniform);
            if (recovery < 0) {
                return WARP_ERR_INTERNAL;
            }
            finalize_decision(draft_tokens, static_cast<int>(j), recovery, out);
            return WARP_OK;
        }
    }

    const int32_t bonus =
        sample_categorical(target_probs.subspan(draft_len * vocab_u, vocab_u), resample_uniform);
    if (bonus < 0) {
        return WARP_ERR_INTERNAL;
    }
    finalize_decision(draft_tokens, static_cast<int>(draft_len), bonus, out);
    return WARP_OK;
}

} // namespace warp::speculative
