#include "warp/sampling/phase_sampler.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace warp::sampling {
namespace {

[[nodiscard]] int32_t compute_effective_budget(const ReasoningDialect& dialect,
                                               const ReasoningConfig& config,
                                               int32_t max_new_tokens) noexcept {
    using enum ReasoningEffort;
    if (!config.enable_thinking) {
        return 0;
    }

    int32_t budget = std::numeric_limits<int32_t>::max();
    if (config.reasoning_budget_tokens > 0) {
        budget = config.reasoning_budget_tokens;
    } else {
        switch (config.reasoning_effort) {
        case Low:
            budget = dialect.effort_low_budget;
            break;
        case Medium:
            budget = dialect.effort_medium_budget;
            break;
        case High:
            budget = dialect.effort_high_budget;
            break;
        case XHigh:
        case Default:
            budget = std::numeric_limits<int32_t>::max();
            break;
        }
    }

    if (config.answer_room > 0) {
        const int32_t room_cap = std::max<int32_t>(0, max_new_tokens - config.answer_room);
        budget = std::min(budget, room_cap);
    }
    return std::max<int32_t>(0, budget);
}

enum class IdleStepResult : uint8_t { Matching, EnteredThought, EnteredAnswer };

enum class PostStepAction : uint8_t { None, BeginForcing, InitiateClose };

[[nodiscard]] bool advance_forced_queue(std::vector<int32_t>& forced_queue, size_t& forced_index,
                                        int32_t token_id, bool was_forced,
                                        bool matched_thought_end) noexcept {
    bool done = !was_forced && matched_thought_end;
    if (was_forced && forced_index < forced_queue.size() &&
        forced_queue[forced_index] == token_id) {
        ++forced_index;
        done = (forced_index >= forced_queue.size());
    }
    if (done) {
        forced_queue.clear();
        forced_index = 0U;
    }
    return done;
}

[[nodiscard]] IdleStepResult advance_idle_match(std::span<const int32_t> thought_start_seq,
                                                size_t& start_match_len,
                                                int32_t token_id) noexcept {
    using enum IdleStepResult;
    if (start_match_len < thought_start_seq.size() &&
        token_id == thought_start_seq[start_match_len]) {
        ++start_match_len;
        return (start_match_len == thought_start_seq.size()) ? EnteredThought : Matching;
    }
    return EnteredAnswer;
}

[[nodiscard]] PostStepAction enter_thought_phase(int32_t effective_budget, int32_t soft_stop_tokens,
                                                 ReasoningPhase& phase) noexcept {
    using enum ReasoningPhase;
    if (effective_budget == 0) {
        return PostStepAction::BeginForcing;
    }
    phase = (soft_stop_tokens > 0 && effective_budget <= soft_stop_tokens) ? SoftStop : Thought;
    return PostStepAction::None;
}

[[nodiscard]] PostStepAction evaluate_thought_step(int32_t thought_tokens, int32_t effective_budget,
                                                   int32_t soft_stop_tokens, bool loop_detected,
                                                   bool can_soft_stop_now,
                                                   ReasoningPhase& phase) noexcept {
    using enum PostStepAction;
    using enum ReasoningPhase;
    if (thought_tokens >= effective_budget || loop_detected) {
        return InitiateClose;
    }
    if (phase == Thought && soft_stop_tokens > 0 &&
        (effective_budget - thought_tokens) <= soft_stop_tokens) {
        phase = SoftStop;
    }
    if (phase == SoftStop && can_soft_stop_now) {
        return BeginForcing;
    }
    return None;
}

[[nodiscard]] PostStepAction step_waiting_utf8(bool matched_thought_end, bool utf8_incomplete,
                                               int32_t& utf8_grace_remaining,
                                               std::vector<int32_t>& recent_tokens,
                                               ReasoningPhase& phase,
                                               bool& thought_closed) noexcept {
    using enum PostStepAction;
    if (matched_thought_end) {
        recent_tokens.clear();
        phase = ReasoningPhase::Answer;
        thought_closed = true;
        return None;
    }
    --utf8_grace_remaining;
    return (!utf8_incomplete || utf8_grace_remaining <= 0) ? BeginForcing : None;
}

} // namespace

ReasoningController::ReasoningController(ReasoningDialect dialect, const ReasoningConfig& config,
                                         int32_t max_new_tokens,
                                         std::span<const VocabTokenFlags> vocab_flags)
    : dialect_(std::move(dialect)), config_(config), vocab_flags_(vocab_flags),
      code_tracker_(vocab_flags),
      effective_budget_(compute_effective_budget(dialect_, config_, max_new_tokens)) {
    forced_queue_.reserve(dialect_.close_code_fence_seq.size() + dialect_.thought_end_seq.size());

    recent_capacity_ = std::max({
        dialect_.thought_start_seq.size(),
        dialect_.thought_end_seq.size(),
        dialect_.tool_call_start_seq.size(),
        size_t{1U},
    });
    recent_tokens_.reserve(recent_capacity_);

    if (config_.thinking_loop_tokens > 0) {
        const size_t ring_cap = std::max<size_t>(static_cast<size_t>(kMaxThinkingLoopPeriod) * 2U,
                                                 static_cast<size_t>(config_.thinking_loop_tokens));
        loop_ring_.assign(ring_cap, 0);
    }

    if (!config_.enable_thinking) {
        if (config_.prompt_opens_thought) {
            begin_forcing();
        } else {
            phase_ = ReasoningPhase::Answer;
        }
        return;
    }

    if (config_.prompt_opens_thought) {
        if (enter_thought_phase(effective_budget_, config_.soft_stop_tokens, phase_) ==
            PostStepAction::BeginForcing) {
            begin_forcing();
        }
        return;
    }

    phase_ = dialect_.thought_start_seq.empty() ? ReasoningPhase::Answer : ReasoningPhase::Idle;
}

void ReasoningController::begin_forcing() noexcept {
    forced_queue_.clear();
    forced_index_ = 0U;
    if (code_tracker_.in_code_block()) {
        for (const int32_t id : dialect_.close_code_fence_seq) {
            forced_queue_.push_back(id);
        }
    }
    for (const int32_t id : dialect_.thought_end_seq) {
        forced_queue_.push_back(id);
    }
    if (!forced_queue_.empty()) {
        phase_ = ReasoningPhase::Forcing;
    } else {
        phase_ = ReasoningPhase::Answer;
        thought_closed_ = true;
    }
}

void ReasoningController::initiate_thought_close() noexcept {
    if (code_tracker_.utf8_incomplete()) {
        phase_ = ReasoningPhase::WaitingUtf8;
        utf8_grace_remaining_ = kMaxUtf8GraceTokens;
    } else {
        begin_forcing();
    }
}

void ReasoningController::request_answer_now() noexcept {
    using enum ReasoningPhase;
    if (phase_ == Thought || phase_ == SoftStop) {
        initiate_thought_close();
    } else if (phase_ == Idle) {
        phase_ = Answer;
    }
}

std::optional<int32_t> ReasoningController::next_forced_token() const noexcept {
    if (phase_ == ReasoningPhase::Forcing && forced_index_ < forced_queue_.size()) {
        return forced_queue_[forced_index_];
    }
    return std::nullopt;
}

bool ReasoningController::is_stop_token(int32_t token_id) const noexcept {
    return std::ranges::find(dialect_.eos_token_ids, token_id) != dialect_.eos_token_ids.end();
}

void ReasoningController::push_recent(int32_t token_id) noexcept {
    if (recent_capacity_ == 0U) {
        return;
    }
    if (recent_tokens_.size() == recent_capacity_) {
        recent_tokens_.erase(recent_tokens_.begin());
    }
    recent_tokens_.push_back(token_id);
}

void ReasoningController::push_loop_token(int32_t token_id) noexcept {
    if (loop_ring_.empty()) {
        return;
    }
    loop_ring_[loop_head_] = token_id;
    loop_head_ = (loop_head_ + 1U) % loop_ring_.size();
    if (loop_count_ < loop_ring_.size()) {
        ++loop_count_;
    }
}

bool ReasoningController::matches_recent_suffix(std::span<const int32_t> seq) const noexcept {
    if (seq.empty() || recent_tokens_.size() < seq.size()) {
        return false;
    }
    const size_t offset = recent_tokens_.size() - seq.size();
    for (size_t i = 0U; i < seq.size(); ++i) {
        if (recent_tokens_[offset + i] != seq[i]) {
            return false;
        }
    }
    return true;
}

bool ReasoningController::detect_thinking_loop() const noexcept {
    if (config_.thinking_loop_tokens <= 0 || loop_ring_.empty()) {
        return false;
    }
    const auto min_span = static_cast<size_t>(config_.thinking_loop_tokens);
    if (loop_count_ < min_span) {
        return false;
    }

    const size_t cap = loop_ring_.size();
    auto at_back = [this, cap](size_t back_offset) noexcept {
        const size_t idx = (loop_head_ + cap - 1U - back_offset) % cap;
        return loop_ring_[idx];
    };

    for (size_t period = 1U; period <= static_cast<size_t>(kMaxThinkingLoopPeriod); ++period) {
        const size_t span_len = std::max(min_span, period * 2U);
        if (loop_count_ < span_len) {
            continue;
        }
        bool match = true;
        const size_t checks = span_len - period;
        for (size_t i = 0U; i < checks; ++i) {
            if (at_back(i) != at_back(i + period)) {
                match = false;
                break;
            }
        }
        if (match) {
            return true;
        }
    }
    return false;
}

bool ReasoningController::ends_sentence_or_newline(int32_t token_id) const noexcept {
    if (token_id < 0 || static_cast<size_t>(token_id) >= vocab_flags_.size()) {
        return false;
    }
    return vocab_flags_[static_cast<size_t>(token_id)].ends_sentence_or_newline != 0U;
}

void ReasoningController::observe_emitted_token(int32_t token_id, bool was_forced) {
    using enum ReasoningPhase;
    code_tracker_.observe_token(token_id);
    push_recent(token_id);

    PostStepAction action = PostStepAction::None;
    switch (phase_) {
    case Forcing:
        if (advance_forced_queue(forced_queue_, forced_index_, token_id, was_forced,
                                 matches_recent_suffix(dialect_.thought_end_seq))) {
            recent_tokens_.clear();
            phase_ = Answer;
            thought_closed_ = true;
        }
        break;

    case Idle:
        if (const IdleStepResult step =
                advance_idle_match(dialect_.thought_start_seq, start_match_len_, token_id);
            step == IdleStepResult::EnteredThought) {
            recent_tokens_.clear();
            thought_tokens_ = 0;
            loop_head_ = 0U;
            loop_count_ = 0U;
            action = enter_thought_phase(effective_budget_, config_.soft_stop_tokens, phase_);
        } else if (step == IdleStepResult::EnteredAnswer) {
            phase_ = Answer;
            in_tool_call_ = in_tool_call_ || matches_recent_suffix(dialect_.tool_call_start_seq);
        }
        break;

    case Thought:
    case SoftStop: {
        if (matches_recent_suffix(dialect_.thought_end_seq)) {
            recent_tokens_.clear();
            phase_ = Answer;
            thought_closed_ = true;
            break;
        }
        ++thought_tokens_;
        push_loop_token(token_id);
        const bool loop_hit = (thought_tokens_ < effective_budget_) && detect_thinking_loop();
        loop_detected_ = loop_detected_ || loop_hit;
        const bool can_soft_stop = !code_tracker_.in_code_block() &&
                                   !code_tracker_.utf8_incomplete() &&
                                   ends_sentence_or_newline(token_id);
        action = evaluate_thought_step(thought_tokens_, effective_budget_, config_.soft_stop_tokens,
                                       loop_hit, can_soft_stop, phase_);
        break;
    }

    case WaitingUtf8:
        action = step_waiting_utf8(matches_recent_suffix(dialect_.thought_end_seq),
                                   code_tracker_.utf8_incomplete(), utf8_grace_remaining_,
                                   recent_tokens_, phase_, thought_closed_);
        break;

    case Answer:
        in_tool_call_ = in_tool_call_ || matches_recent_suffix(dialect_.tool_call_start_seq);
        break;
    }

    if (action == PostStepAction::BeginForcing) {
        begin_forcing();
    } else if (action == PostStepAction::InitiateClose) {
        initiate_thought_close();
    }
}

} // namespace warp::sampling
