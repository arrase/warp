#pragma once

#include "warp.h"
#include "warp/result.hpp"
#include "warp/speculative/speculative_types.hpp"
#include "warp/speculative/suffix_drafter.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace warp::speculative {

struct DraftPolicyConfig {
    warp_speculative_mode_t mode = WARP_SPECULATIVE_AUTO;
    int max_seq_slots = 64;
    int max_draft_tokens = kMaxSpecDraftTokens;
    bool is_hybrid_elastic = false;
    bool has_neural_drafter = true;

    float ewma_alpha = 0.25F;
    float initial_tau_suffix = 0.60F;
    float initial_tau_neural = 0.65F;
    float default_neural_drafter_ms_per_step = 1.0F;
    float default_verify_step_ms = 10.0F;

    int suffix_min_match_len = 2;
    float suffix_min_confidence = 0.20F;
    float suffix_min_tau_ewma = 0.25F;

    uint32_t probe_interval_steps = 8U;
    int probe_draft_len = 2;

    DraftCostModel neural_cost_model = DraftCostModel::AutoregressiveLinear;
    int suffix_override_min_len = 0;
};

struct DraftPolicyRequest {
    size_t slot_idx = 0U;
    int max_draft_len = kMaxSpecDraftTokens;
    int active_batch_size = 1;
    bool grammar_forbids_suffix = false;
    bool grammar_forbids_neural = false;
};

struct DraftDecision {
    DraftSource source = DraftSource::None;
    int target_k = 0;
    DraftProposal suffix_proposal{};
    bool is_probe = false;
};

struct PolicyStepObservation {
    size_t slot_idx = 0U;
    DraftSource source = DraftSource::None;
    int drafted_tokens = 0;
    int accepted_tokens = 0;
    float drafter_ms = 0.0F;
    float verify_ms = 0.0F;
    bool grammar_mutated = false;
};

struct SlotPolicySnapshot {
    bool valid = false;
    float tau_suffix_ewma = 0.0F;
    float tau_neural_ewma = 0.0F;
    int adaptive_neural_k = 0;
    uint32_t neural_backoff_steps = 0U;
    uint32_t suffix_backoff_steps = 0U;
    float neural_drafter_ms_per_step = 0.0F;
    float verify_step_ms = 0.0F;
};

[[nodiscard]] warp_status_t validate_draft_policy_config(const DraftPolicyConfig& config) noexcept;

// Online adaptive cascade controller (Suffix -> Neural) with batch-aware K tuning, periodic
// recovery probes, and strict exclusion of grammar-mutated windows from EWMA / K updates.
class DraftPolicy {
  public:
    explicit DraftPolicy(const DraftPolicyConfig& config = {});

    DraftPolicy(const DraftPolicy&) = delete;
    DraftPolicy& operator=(const DraftPolicy&) = delete;
    DraftPolicy(DraftPolicy&&) = delete;
    DraftPolicy& operator=(DraftPolicy&&) = delete;
    ~DraftPolicy() = default;

    [[nodiscard]] static Result<std::unique_ptr<DraftPolicy>>
    create(const DraftPolicyConfig& config);

    [[nodiscard]] DraftDecision choose_draft(const DraftPolicyRequest& request,
                                             const SuffixDrafter* suffix_drafter) noexcept;

    [[nodiscard]] warp_status_t observe_step(const PolicyStepObservation& obs) noexcept;

    void reset_slot(size_t slot_idx) noexcept;
    void reset() noexcept;

    [[nodiscard]] warp_status_t reconfigure(const DraftPolicyConfig& new_config);

    [[nodiscard]] SpeculativeStepStats stats() const noexcept;
    [[nodiscard]] SlotPolicySnapshot slot_snapshot(size_t slot_idx) const noexcept;
    [[nodiscard]] DraftPolicyConfig config() const noexcept;

  private:
    struct SlotPolicyState {
        float tau_suffix_ewma = 0.60F;
        float tau_neural_ewma = 0.65F;
        int adaptive_neural_k = 4;
        uint32_t neural_backoff_steps = 0U;
        uint32_t suffix_backoff_steps = 0U;
    };

    [[nodiscard]] warp_speculative_mode_t effective_mode_unlocked() const noexcept;
    [[nodiscard]] int compute_optimal_neural_k_unlocked(float tau_neural, int max_k,
                                                        int active_batch_size) const noexcept;
    [[nodiscard]] DraftDecision select_suffix_decision_unlocked(SlotPolicyState& slot,
                                                                const DraftProposal& suffix_prop,
                                                                bool neural_allowed,
                                                                int neural_k) const noexcept;
    [[nodiscard]] DraftDecision select_neural_decision_unlocked(SlotPolicyState& slot, int neural_k,
                                                                int max_k) const noexcept;
    void init_slot_unlocked(SlotPolicyState& slot) const noexcept;

    mutable std::mutex mu_;
    DraftPolicyConfig config_{};
    float neural_drafter_ms_per_step_ewma_ = 1.0F;
    float verify_step_ms_ewma_ = 10.0F;
    SpeculativeStepStats stats_{};
    std::vector<SlotPolicyState> slots_;
};

} // namespace warp::speculative
