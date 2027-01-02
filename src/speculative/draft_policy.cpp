#include "warp/speculative/draft_policy.hpp"

#include "warp/noexcept_mutex_lock.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace warp::speculative {
namespace {

inline constexpr int kStrongSuffixMatchLen = 4;
inline constexpr double kBatchLatencySlope = 0.25;
inline constexpr double kHybridCostDiscount = 0.65;
inline constexpr double kHybridVerifyOverhead = 0.008;
inline constexpr double kFullResidentVerifyOverhead = 0.04;
inline constexpr double kHybridMinGain = 1.01;
inline constexpr double kFullResidentMinGain = 1.04;
inline constexpr double kFixedBlockMinGain = 1.02;

[[nodiscard]] bool is_valid_mode(warp_speculative_mode_t mode) noexcept {
    return mode == WARP_SPECULATIVE_AUTO || mode == WARP_SPECULATIVE_ENABLED ||
           mode == WARP_SPECULATIVE_SUFFIX_ONLY || mode == WARP_SPECULATIVE_DISABLED;
}

[[nodiscard]] bool is_valid_cost_model(DraftCostModel model) noexcept {
    return model == DraftCostModel::AutoregressiveLinear || model == DraftCostModel::FixedBlock;
}

[[nodiscard]] bool is_unit_prob(float value) noexcept {
    return std::isfinite(value) && value >= 0.0F && value <= 1.0F;
}

} // namespace

warp_status_t validate_draft_policy_config(const DraftPolicyConfig& config) noexcept {
    if (!is_valid_mode(config.mode)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (config.max_seq_slots < 1) {
        return WARP_ERR_INVALID_ARG;
    }
    if (config.max_draft_tokens < 1 || config.max_draft_tokens > kMaxSpecDraftTokens) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!std::isfinite(config.ewma_alpha) || config.ewma_alpha <= 0.0F ||
        config.ewma_alpha > 1.0F) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!is_unit_prob(config.initial_tau_suffix) || !is_unit_prob(config.initial_tau_neural) ||
        !is_unit_prob(config.suffix_min_confidence) || !is_unit_prob(config.suffix_min_tau_ewma)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!std::isfinite(config.default_neural_drafter_ms_per_step) ||
        config.default_neural_drafter_ms_per_step <= 0.0F) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!std::isfinite(config.default_verify_step_ms) || config.default_verify_step_ms <= 0.0F) {
        return WARP_ERR_INVALID_ARG;
    }
    if (config.suffix_min_match_len < 1) {
        return WARP_ERR_INVALID_ARG;
    }
    if (config.probe_interval_steps < 1U) {
        return WARP_ERR_INVALID_ARG;
    }
    if (config.probe_draft_len < 1 || config.probe_draft_len > config.max_draft_tokens) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!is_valid_cost_model(config.neural_cost_model)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (config.suffix_override_min_len < 0) {
        return WARP_ERR_INVALID_ARG;
    }
    return WARP_OK;
}

DraftPolicy::DraftPolicy(const DraftPolicyConfig& config)
    : config_(config), neural_drafter_ms_per_step_ewma_(config.default_neural_drafter_ms_per_step),
      verify_step_ms_ewma_(config.default_verify_step_ms),
      slots_(config.max_seq_slots > 0 ? static_cast<size_t>(config.max_seq_slots) : 0U) {
    for (auto& slot : slots_) {
        init_slot_unlocked(slot);
    }
}

Result<std::unique_ptr<DraftPolicy>> DraftPolicy::create(const DraftPolicyConfig& config) {
    if (validate_draft_policy_config(config) != WARP_OK) {
        return Result<std::unique_ptr<DraftPolicy>>::failure("invalid DraftPolicyConfig");
    }
    return Result<std::unique_ptr<DraftPolicy>>::success(std::make_unique<DraftPolicy>(config));
}

warp_speculative_mode_t DraftPolicy::effective_mode_unlocked() const noexcept {
    if (config_.mode == WARP_SPECULATIVE_AUTO) {
        return config_.has_neural_drafter ? WARP_SPECULATIVE_ENABLED : WARP_SPECULATIVE_SUFFIX_ONLY;
    }
    if (config_.mode == WARP_SPECULATIVE_ENABLED && !config_.has_neural_drafter) {
        return WARP_SPECULATIVE_SUFFIX_ONLY;
    }
    return config_.mode;
}

int DraftPolicy::compute_optimal_neural_k_unlocked(float tau_neural, int max_k,
                                                   int active_batch_size) const noexcept {
    if (max_k <= 0) {
        return 0;
    }
    const int eff_batch = std::max(1, active_batch_size);
    const double batch_scale = 1.0 + (kBatchLatencySlope * static_cast<double>(eff_batch - 1));

    if (config_.neural_cost_model == DraftCostModel::FixedBlock) {
        // Block drafters pay a constant per-step latency regardless of width, and observe_step
        // tracks step_tau = accepted_tokens / drafted_tokens directly, so expected committed
        // tokens per step are 1 + max_k * tau_neural.
        const double expected_tokens =
            1.0 + (static_cast<double>(max_k) * static_cast<double>(tau_neural));
        const double drafter_ms =
            static_cast<double>(neural_drafter_ms_per_step_ewma_) * batch_scale;
        const auto verify_ms = static_cast<double>(verify_step_ms_ewma_);
        const double net_gain = (expected_tokens * verify_ms) / (drafter_ms + verify_ms);
        return (net_gain >= kFixedBlockMinGain) ? max_k : 0;
    }

    const double alpha = static_cast<double>(neural_drafter_ms_per_step_ewma_) /
                         static_cast<double>(verify_step_ms_ewma_);
    const double hybrid_discount = config_.is_hybrid_elastic ? kHybridCostDiscount : 1.0;
    const double verify_overhead =
        config_.is_hybrid_elastic ? kHybridVerifyOverhead : kFullResidentVerifyOverhead;
    const double min_gain = config_.is_hybrid_elastic ? kHybridMinGain : kFullResidentMinGain;
    const double cost_per_draft = (alpha * batch_scale * hybrid_discount) + verify_overhead;

    double expected_tokens = 1.0;
    double tau_pow = 1.0;
    double best_gain = 1.0;
    int best_k = 0;

    for (int k = 1; k <= max_k; ++k) {
        tau_pow *= static_cast<double>(tau_neural);
        expected_tokens += tau_pow;
        const double denom = 1.0 + (static_cast<double>(k) * cost_per_draft);
        const double gain = expected_tokens / denom;
        if (gain >= min_gain && gain > best_gain) {
            best_gain = gain;
            best_k = k;
        }
    }
    return best_k;
}

void DraftPolicy::init_slot_unlocked(SlotPolicyState& slot) const noexcept {
    slot.tau_suffix_ewma = config_.initial_tau_suffix;
    slot.tau_neural_ewma = config_.initial_tau_neural;
    slot.adaptive_neural_k =
        compute_optimal_neural_k_unlocked(slot.tau_neural_ewma, config_.max_draft_tokens, 1);
    slot.neural_backoff_steps = 0U;
    slot.suffix_backoff_steps = 0U;
}

DraftDecision DraftPolicy::select_suffix_decision_unlocked(SlotPolicyState& slot,
                                                           const DraftProposal& suffix_prop,
                                                           bool neural_allowed,
                                                           int neural_k) const noexcept {
    if (suffix_prop.draft_len <= 0 || suffix_prop.match_len < config_.suffix_min_match_len ||
        suffix_prop.min_confidence < config_.suffix_min_confidence) {
        return {};
    }

    const bool suffix_tau_ok = slot.tau_suffix_ewma >= config_.suffix_min_tau_ewma;
    bool suffix_probe = false;
    if (suffix_tau_ok) {
        slot.suffix_backoff_steps = 0U;
    } else {
        if (slot.suffix_backoff_steps < config_.probe_interval_steps) {
            ++slot.suffix_backoff_steps;
        }
        suffix_probe = (slot.suffix_backoff_steps >= config_.probe_interval_steps);
    }

    if (!suffix_tau_ok && !suffix_probe) {
        return {};
    }
    const bool block_override_active = config_.neural_cost_model == DraftCostModel::FixedBlock &&
                                       config_.suffix_override_min_len > 0 && neural_allowed &&
                                       neural_k > 0;
    const bool prefer_suffix =
        block_override_active
            ? (suffix_prop.draft_len >= std::min(config_.suffix_override_min_len, neural_k))
            : (!neural_allowed || neural_k == 0 || suffix_prop.draft_len >= neural_k ||
               suffix_prop.match_len >= kStrongSuffixMatchLen ||
               (slot.tau_suffix_ewma >= slot.tau_neural_ewma && suffix_prop.draft_len >= 2));
    if (!prefer_suffix) {
        return {};
    }

    slot.suffix_backoff_steps = 0U;
    return DraftDecision{
        .source = DraftSource::Suffix,
        .target_k = suffix_prop.draft_len,
        .suffix_proposal = suffix_prop,
        .is_probe = suffix_probe,
    };
}

DraftDecision DraftPolicy::select_neural_decision_unlocked(SlotPolicyState& slot, int neural_k,
                                                           int max_k) const noexcept {
    if (neural_k > 0) {
        slot.neural_backoff_steps = 0U;
        return DraftDecision{
            .source = DraftSource::Neural,
            .target_k = neural_k,
            .suffix_proposal = {},
            .is_probe = false,
        };
    }
    ++slot.neural_backoff_steps;
    if (slot.neural_backoff_steps >= config_.probe_interval_steps) {
        slot.neural_backoff_steps = 0U;
        const int probe_k = (config_.neural_cost_model == DraftCostModel::FixedBlock)
                                ? max_k
                                : std::min(config_.probe_draft_len, max_k);
        return DraftDecision{
            .source = DraftSource::Neural,
            .target_k = probe_k,
            .suffix_proposal = {},
            .is_probe = true,
        };
    }
    return {};
}

DraftDecision DraftPolicy::choose_draft(const DraftPolicyRequest& request,
                                        const SuffixDrafter* suffix_drafter) noexcept {
    bool try_suffix = false;
    int suffix_max_k = 0;
    {
        const NoexceptMutexLock lock(mu_);
        if (request.slot_idx >= slots_.size()) {
            return {};
        }
        const warp_speculative_mode_t eff_mode = effective_mode_unlocked();
        suffix_max_k =
            std::min({request.max_draft_len, config_.max_draft_tokens, kMaxSpecDraftTokens});
        try_suffix = eff_mode != WARP_SPECULATIVE_DISABLED && suffix_drafter != nullptr &&
                     !request.grammar_forbids_suffix && suffix_max_k > 0;
    }

    // Invoke SuffixDrafter outside DraftPolicy::mu_ so locks never nest.
    DraftProposal suffix_prop{};
    const bool has_suffix =
        try_suffix && suffix_drafter->propose(request.slot_idx, suffix_max_k, suffix_prop);

    const NoexceptMutexLock lock(mu_);
    if (request.slot_idx >= slots_.size()) {
        return {};
    }
    const warp_speculative_mode_t eff_mode = effective_mode_unlocked();
    const int max_k =
        std::min({request.max_draft_len, config_.max_draft_tokens, kMaxSpecDraftTokens});
    if (eff_mode == WARP_SPECULATIVE_DISABLED || max_k <= 0) {
        return {};
    }
    if (has_suffix && suffix_prop.draft_len > max_k) {
        suffix_prop.draft_len = max_k;
    }

    SlotPolicyState& slot = slots_[request.slot_idx];
    const bool neural_allowed =
        eff_mode == WARP_SPECULATIVE_ENABLED && !request.grammar_forbids_neural;
    const int neural_k = neural_allowed
                             ? compute_optimal_neural_k_unlocked(slot.tau_neural_ewma, max_k,
                                                                 request.active_batch_size)
                             : 0;

    if (has_suffix) {
        if (const DraftDecision suffix_dec =
                select_suffix_decision_unlocked(slot, suffix_prop, neural_allowed, neural_k);
            suffix_dec.source != DraftSource::None) {
            return suffix_dec;
        }
    }

    if (neural_allowed) {
        return select_neural_decision_unlocked(slot, neural_k, max_k);
    }

    return {};
}

warp_status_t DraftPolicy::observe_step(const PolicyStepObservation& obs) noexcept {
    if (obs.drafted_tokens < 0 || obs.accepted_tokens < 0 ||
        obs.accepted_tokens > obs.drafted_tokens) {
        return WARP_ERR_INVALID_ARG;
    }

    const NoexceptMutexLock lock(mu_);
    if (obs.slot_idx >= slots_.size()) {
        return WARP_ERR_INVALID_ARG;
    }

    // Raw telemetry always updates, including grammar-mutated windows.
    ++stats_.verify_steps;
    stats_.draft_tokens += static_cast<uint64_t>(obs.drafted_tokens);
    stats_.accepted_tokens += static_cast<uint64_t>(obs.accepted_tokens);
    if (obs.source == DraftSource::Suffix && obs.drafted_tokens > 0) {
        ++stats_.suffix_hits;
    }
    if (std::isfinite(obs.drafter_ms) && obs.drafter_ms > 0.0F) {
        stats_.drafter_time_us +=
            static_cast<uint64_t>(std::llround(static_cast<double>(obs.drafter_ms) * 1000.0));
    }
    if (obs.grammar_mutated) {
        ++stats_.grammar_mutated_windows;
        return WARP_OK;
    }

    const float alpha = config_.ewma_alpha;
    const float one_minus_alpha = 1.0F - alpha;

    if (std::isfinite(obs.verify_ms) && obs.verify_ms > 0.0F) {
        verify_step_ms_ewma_ = (one_minus_alpha * verify_step_ms_ewma_) + (alpha * obs.verify_ms);
        slots_[obs.slot_idx].adaptive_neural_k = compute_optimal_neural_k_unlocked(
            slots_[obs.slot_idx].tau_neural_ewma, config_.max_draft_tokens, 1);
    }

    if (obs.drafted_tokens == 0) {
        return WARP_OK;
    }

    SlotPolicyState& slot = slots_[obs.slot_idx];
    const float step_tau =
        static_cast<float>(obs.accepted_tokens) / static_cast<float>(obs.drafted_tokens);

    if (obs.source == DraftSource::Suffix) {
        slot.tau_suffix_ewma = (one_minus_alpha * slot.tau_suffix_ewma) + (alpha * step_tau);
        if (slot.tau_suffix_ewma >= config_.suffix_min_tau_ewma) {
            slot.suffix_backoff_steps = 0U;
        }
    } else if (obs.source == DraftSource::Neural) {
        slot.tau_neural_ewma = (one_minus_alpha * slot.tau_neural_ewma) + (alpha * step_tau);
        if (std::isfinite(obs.drafter_ms) && obs.drafter_ms > 0.0F) {
            const float ms_per_step =
                (config_.neural_cost_model == DraftCostModel::FixedBlock)
                    ? obs.drafter_ms
                    : (obs.drafter_ms / static_cast<float>(obs.drafted_tokens));
            neural_drafter_ms_per_step_ewma_ =
                (one_minus_alpha * neural_drafter_ms_per_step_ewma_) + (alpha * ms_per_step);
        }
        slot.adaptive_neural_k =
            compute_optimal_neural_k_unlocked(slot.tau_neural_ewma, config_.max_draft_tokens, 1);
        if (slot.adaptive_neural_k > 0) {
            slot.neural_backoff_steps = 0U;
        }
    }

    return WARP_OK;
}

void DraftPolicy::reset_slot(size_t slot_idx) noexcept {
    const NoexceptMutexLock lock(mu_);
    if (slot_idx >= slots_.size()) {
        return;
    }
    init_slot_unlocked(slots_[slot_idx]);
}

void DraftPolicy::reset() noexcept {
    const NoexceptMutexLock lock(mu_);
    neural_drafter_ms_per_step_ewma_ = config_.default_neural_drafter_ms_per_step;
    verify_step_ms_ewma_ = config_.default_verify_step_ms;
    stats_ = SpeculativeStepStats{};
    for (auto& slot : slots_) {
        init_slot_unlocked(slot);
    }
}

warp_status_t DraftPolicy::reconfigure(const DraftPolicyConfig& new_config) {
    if (validate_draft_policy_config(new_config) != WARP_OK) {
        return WARP_ERR_INVALID_ARG;
    }
    std::vector<SlotPolicyState> new_slots(static_cast<size_t>(new_config.max_seq_slots));
    const NoexceptMutexLock lock(mu_);
    config_ = new_config;
    slots_.swap(new_slots);
    neural_drafter_ms_per_step_ewma_ = config_.default_neural_drafter_ms_per_step;
    verify_step_ms_ewma_ = config_.default_verify_step_ms;
    stats_ = SpeculativeStepStats{};
    for (auto& slot : slots_) {
        init_slot_unlocked(slot);
    }
    return WARP_OK;
}

SpeculativeStepStats DraftPolicy::stats() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return stats_;
}

SlotPolicySnapshot DraftPolicy::slot_snapshot(size_t slot_idx) const noexcept {
    const NoexceptMutexLock lock(mu_);
    if (slot_idx >= slots_.size()) {
        return {};
    }
    const SlotPolicyState& slot = slots_[slot_idx];
    return SlotPolicySnapshot{
        .valid = true,
        .tau_suffix_ewma = slot.tau_suffix_ewma,
        .tau_neural_ewma = slot.tau_neural_ewma,
        .adaptive_neural_k = slot.adaptive_neural_k,
        .neural_backoff_steps = slot.neural_backoff_steps,
        .suffix_backoff_steps = slot.suffix_backoff_steps,
        .neural_drafter_ms_per_step = neural_drafter_ms_per_step_ewma_,
        .verify_step_ms = verify_step_ms_ewma_,
    };
}

DraftPolicyConfig DraftPolicy::config() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return config_;
}

} // namespace warp::speculative
