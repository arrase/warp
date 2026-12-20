#pragma once

#include "warp.h"
#include "warp/sampling/sampling_types.hpp"
#include "warp/scheduler/scheduler_types.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace warp::sampling {

inline constexpr int32_t kMaxUtf8GraceTokens = 4;
inline constexpr int32_t kMaxThinkingLoopPeriod = 64;

// Precomputes O(1) CodeTracker / soft-stop / UTF-8 flags for a single decoded token piece.
[[nodiscard]] VocabTokenFlags classify_vocab_token(std::string_view piece) noexcept;

// Validates SamplingParams against vocab_size (returns WARP_ERR_INVALID_ARG on violation).
[[nodiscard]] warp_status_t validate_sampling_params(const SamplingParams& params,
                                                     int32_t vocab_size) noexcept;

// O(1)-per-token tracker for markdown triple-backtick code fences and incomplete UTF-8 tails.
class CodeTracker {
  public:
    explicit CodeTracker(std::span<const VocabTokenFlags> vocab_flags = {}) noexcept;

    void observe_token(int32_t token_id) noexcept;
    void reset() noexcept;

    [[nodiscard]] bool in_code_block() const noexcept { return in_code_block_; }
    [[nodiscard]] bool utf8_incomplete() const noexcept { return utf8_pending_bytes_ > 0U; }

  private:
    std::span<const VocabTokenFlags> vocab_flags_;
    uint32_t consecutive_backticks_ = 0U;
    uint8_t utf8_pending_bytes_ = 0U;
    bool in_code_block_ = false;
};

// Dialect-agnostic reasoning state machine (Idle -> Thought -> WaitingUtf8/SoftStop -> Forcing ->
// Answer).
class ReasoningController {
  public:
    ReasoningController() = default;
    ReasoningController(ReasoningDialect dialect, const ReasoningConfig& config,
                        int32_t max_new_tokens, std::span<const VocabTokenFlags> vocab_flags);

    void request_answer_now() noexcept;

    // Peeks the next forced closing token (1 per decode step so every token enters VA_KV).
    [[nodiscard]] std::optional<int32_t> next_forced_token() const noexcept;

    [[nodiscard]] bool is_stop_token(int32_t token_id) const noexcept;

    void observe_emitted_token(int32_t token_id, bool was_forced);

    [[nodiscard]] ReasoningPhase phase() const noexcept { return phase_; }
    [[nodiscard]] int32_t effective_budget() const noexcept { return effective_budget_; }
    [[nodiscard]] int32_t thought_tokens() const noexcept { return thought_tokens_; }
    [[nodiscard]] bool loop_detected() const noexcept { return loop_detected_; }
    [[nodiscard]] bool in_tool_call() const noexcept { return in_tool_call_; }
    [[nodiscard]] bool thought_closed() const noexcept { return thought_closed_; }
    [[nodiscard]] const CodeTracker& code_tracker() const noexcept { return code_tracker_; }
    [[nodiscard]] const ReasoningDialect& dialect() const noexcept { return dialect_; }
    [[nodiscard]] const ReasoningConfig& config() const noexcept { return config_; }

  private:
    void begin_forcing() noexcept;
    void initiate_thought_close() noexcept;
    void push_recent(int32_t token_id) noexcept;
    void push_loop_token(int32_t token_id) noexcept;
    [[nodiscard]] bool matches_recent_suffix(std::span<const int32_t> seq) const noexcept;
    [[nodiscard]] bool detect_thinking_loop() const noexcept;
    [[nodiscard]] bool ends_sentence_or_newline(int32_t token_id) const noexcept;

    ReasoningDialect dialect_{};
    ReasoningConfig config_{};
    std::span<const VocabTokenFlags> vocab_flags_;
    CodeTracker code_tracker_;

    ReasoningPhase phase_ = ReasoningPhase::Answer;
    int32_t effective_budget_ = 0;
    int32_t thought_tokens_ = 0;
    int32_t utf8_grace_remaining_ = 0;
    size_t start_match_len_ = 0U;

    std::vector<int32_t> forced_queue_;
    size_t forced_index_ = 0U;

    std::vector<int32_t> recent_tokens_;
    size_t recent_capacity_ = 0U;

    std::vector<int32_t> loop_ring_;
    size_t loop_head_ = 0U;
    size_t loop_count_ = 0U;

    bool loop_detected_ = false;
    bool in_tool_call_ = false;
    bool thought_closed_ = false;
};

// Host-side per-slot sampler coordinator: parameter validation, bias/suppression merge, and
// post-GPU token consumption.
class PhaseSamplerHost {
  public:
    PhaseSamplerHost() = default;

    [[nodiscard]] warp_status_t init(int32_t vocab_size, const SamplingParams& params,
                                     ReasoningDialect dialect, const ReasoningConfig& reasoning,
                                     int32_t max_new_tokens,
                                     std::span<const VocabTokenFlags> vocab_flags);

    [[nodiscard]] std::optional<int32_t> next_forced_token() const noexcept;
    [[nodiscard]] std::vector<LogitBiasEntry> effective_logit_bias() const;

    [[nodiscard]] scheduler::StepEvent consume_gpu_result(uint64_t request_id,
                                                          const SamplingTokenResult& gpu_result,
                                                          bool was_forced = false);

    void request_answer_now() noexcept;

    [[nodiscard]] ReasoningPhase phase() const noexcept { return controller_.phase(); }
    [[nodiscard]] bool is_finished() const noexcept { return finished_; }
    [[nodiscard]] int32_t generated_tokens() const noexcept { return generated_tokens_; }
    [[nodiscard]] int32_t vocab_size() const noexcept { return vocab_size_; }
    [[nodiscard]] const SamplingParams& sampling_params() const noexcept { return params_; }
    [[nodiscard]] const ReasoningController& controller() const noexcept { return controller_; }
    [[nodiscard]] bool initialized() const noexcept { return initialized_; }

  private:
    bool initialized_ = false;
    int32_t vocab_size_ = 0;
    int32_t max_new_tokens_ = 0;
    int32_t generated_tokens_ = 0;
    bool finished_ = false;
    SamplingParams params_{};
    ReasoningController controller_;
};

} // namespace warp::sampling
