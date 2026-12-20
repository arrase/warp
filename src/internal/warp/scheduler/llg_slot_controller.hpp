#pragma once

#include "warp.h"
#include "warp/sampling/sampling_types.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

struct LlgMatcher;

namespace warp::scheduler {

struct LlgSlotConfig {
    bool gate_after_thought = false;
    bool lazy_tool_trigger = false;
};

// Model-agnostic RAII owner and phase-gating controller for a single LlgMatcher*.
class LlgSlotController {
  public:
    LlgSlotController() noexcept = default;
    explicit LlgSlotController(LlgMatcher* matcher, LlgSlotConfig config = {}) noexcept;
    ~LlgSlotController() noexcept;

    LlgSlotController(const LlgSlotController&) = delete;
    LlgSlotController& operator=(const LlgSlotController&) = delete;
    LlgSlotController(LlgSlotController&& other) noexcept;
    LlgSlotController& operator=(LlgSlotController&& other) noexcept;

    void reset(LlgMatcher* matcher = nullptr, LlgSlotConfig config = {}) noexcept;

    [[nodiscard]] bool has_matcher() const noexcept { return matcher_ != nullptr; }
    [[nodiscard]] const LlgSlotConfig& config() const noexcept { return config_; }
    [[nodiscard]] bool tool_triggered() const noexcept { return tool_triggered_; }

    // True when LlgMatcher* should actively constrain tokens in the given reasoning phase.
    [[nodiscard]] bool is_active_for_phase(sampling::ReasoningPhase phase) const noexcept;

    // True when pre_phase == Idle and gate_after_thought is enabled (1st-token fork between
    // thought_start_seq and immediate Answer transition).
    [[nodiscard]] bool needs_idle_fork_handling(sampling::ReasoningPhase pre_phase) const noexcept;

    // Next expected thought-opening token during an Idle fork, if any.
    [[nodiscard]] std::optional<int32_t>
    expected_idle_thought_token(const sampling::ReasoningDialect& dialect) const noexcept;

    void observe_idle_thought_token() noexcept { ++idle_thought_match_len_; }
    [[nodiscard]] bool in_partial_idle_thought() const noexcept {
        return idle_thought_match_len_ > 0U;
    }

    // Activates lazy tool triggering after tool_call_start_seq has been emitted and consumes the
    // trigger token sequence into LlgMatcher* when accepted by the grammar.
    [[nodiscard]] warp_status_t on_tool_trigger(std::span<const int32_t> trigger_seq) noexcept;

    [[nodiscard]] size_t mask_byte_size() const noexcept;

    // Calls llg_matcher_validate_tokens; returns count validated (>= 0) or -1 on error, recording
    // steady_clock latency in nanoseconds when out_latency_ns != nullptr.
    [[nodiscard]] int32_t validate_tokens(const uint32_t* tokens, size_t n,
                                          uint64_t* out_latency_ns = nullptr) noexcept;

    [[nodiscard]] warp_status_t consume_token(uint32_t tok) noexcept;
    [[nodiscard]] warp_status_t consume_tokens(const uint32_t* toks, size_t n) noexcept;

    // Computes bitmask into dest and verifies non-error + non-zero allowed-token count.
    [[nodiscard]] warp_status_t compute_mask_into_checked(uint32_t* dest, size_t byte_len) noexcept;

    // Computes the step bitmask for an active or Idle-fork slot:
    // - Partial multi-token thought_start_seq (idle_thought_match_len_ > 0): strictly restricts
    //   mask to expected_idle_thought_token(dialect) so the opening sequence completes atomically.
    // - Initial Idle fork (idle_thought_match_len_ == 0): ORs thought_start_seq[0] into grammar
    //   mask so the model may either enter Thought or emit a grammar-valid Answer.
    [[nodiscard]] warp_status_t
    compute_step_mask_checked(uint32_t* dest, size_t byte_len, int32_t vocab_size,
                              bool is_idle_fork,
                              const sampling::ReasoningDialect& dialect) noexcept;

    // Computes fast-forward tokens and explicitly consumes them into LlgMatcher*.
    [[nodiscard]] warp_status_t compute_and_consume_ff_tokens(std::vector<int32_t>& out,
                                                              size_t max_tokens);

    [[nodiscard]] warp_status_t rollback(size_t n) noexcept;

    [[nodiscard]] bool is_error() const noexcept;
    [[nodiscard]] bool is_stopped_cleanly() const noexcept;
    [[nodiscard]] std::string_view error_message() const noexcept;

  private:
    LlgMatcher* matcher_ = nullptr;
    LlgSlotConfig config_{};
    bool tool_triggered_ = false;
    size_t idle_thought_match_len_ = 0U;
};

} // namespace warp::scheduler
