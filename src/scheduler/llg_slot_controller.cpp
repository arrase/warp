#include "warp/scheduler/llg_slot_controller.hpp"

#include <llguidance.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace warp::scheduler {

LlgSlotController::LlgSlotController(LlgMatcher* matcher, LlgSlotConfig config) noexcept
    : matcher_(matcher), config_(config) {}

LlgSlotController::~LlgSlotController() noexcept {
    if (matcher_ != nullptr) {
        llg_free_matcher(matcher_);
        matcher_ = nullptr;
    }
}

LlgSlotController::LlgSlotController(LlgSlotController&& other) noexcept
    : matcher_(std::exchange(other.matcher_, nullptr)), config_(other.config_),
      tool_triggered_(std::exchange(other.tool_triggered_, false)),
      idle_thought_match_len_(std::exchange(other.idle_thought_match_len_, 0U)) {}

LlgSlotController& LlgSlotController::operator=(LlgSlotController&& other) noexcept {
    if (this != &other) {
        if (matcher_ != nullptr) {
            llg_free_matcher(matcher_);
        }
        matcher_ = std::exchange(other.matcher_, nullptr);
        config_ = other.config_;
        tool_triggered_ = std::exchange(other.tool_triggered_, false);
        idle_thought_match_len_ = std::exchange(other.idle_thought_match_len_, 0U);
    }
    return *this;
}

void LlgSlotController::reset(LlgMatcher* matcher, LlgSlotConfig config) noexcept {
    if (matcher_ != nullptr && matcher_ != matcher) {
        llg_free_matcher(matcher_);
    }
    matcher_ = matcher;
    config_ = config;
    tool_triggered_ = false;
    idle_thought_match_len_ = 0U;
}

bool LlgSlotController::is_active_for_phase(sampling::ReasoningPhase phase) const noexcept {
    if (matcher_ == nullptr) {
        return false;
    }
    if (config_.lazy_tool_trigger && !tool_triggered_) {
        return false;
    }
    if (config_.gate_after_thought) {
        return phase == sampling::ReasoningPhase::Answer;
    }
    return true;
}

bool LlgSlotController::needs_idle_fork_handling(
    sampling::ReasoningPhase pre_phase) const noexcept {
    return matcher_ != nullptr && config_.gate_after_thought && !config_.lazy_tool_trigger &&
           pre_phase == sampling::ReasoningPhase::Idle;
}

std::optional<int32_t> LlgSlotController::expected_idle_thought_token(
    const sampling::ReasoningDialect& dialect) const noexcept {
    if (idle_thought_match_len_ < dialect.thought_start_seq.size()) {
        return dialect.thought_start_seq[idle_thought_match_len_];
    }
    return std::nullopt;
}

warp_status_t LlgSlotController::on_tool_trigger(std::span<const int32_t> trigger_seq) noexcept {
    tool_triggered_ = true;
    if (matcher_ == nullptr || trigger_seq.empty()) {
        return WARP_OK;
    }
    if (llg_matcher_is_error(matcher_)) {
        return WARP_ERR_GRAMMAR;
    }
    constexpr size_t kMaxTriggerTokens = 16U;
    if (trigger_seq.size() > kMaxTriggerTokens) {
        return WARP_ERR_INVALID_ARG;
    }

    std::array<uint32_t, kMaxTriggerTokens> tokens{};
    for (size_t i = 0U; i < trigger_seq.size(); ++i) {
        if (trigger_seq[i] < 0) {
            return WARP_ERR_GRAMMAR;
        }
        tokens[i] = static_cast<uint32_t>(trigger_seq[i]);
    }

    const int32_t valid = validate_tokens(tokens.data(), trigger_seq.size(), nullptr);
    if (valid < 0 || llg_matcher_is_error(matcher_)) {
        return WARP_ERR_GRAMMAR;
    }
    if (static_cast<size_t>(valid) == trigger_seq.size()) {
        return consume_tokens(tokens.data(), trigger_seq.size());
    }
    return WARP_OK;
}

size_t LlgSlotController::mask_byte_size() const noexcept {
    if (matcher_ == nullptr) {
        return 0U;
    }
    return llg_matcher_get_mask_byte_size(matcher_);
}

int32_t LlgSlotController::validate_tokens(const uint32_t* tokens, size_t n,
                                           uint64_t* out_latency_ns) noexcept {
    if (matcher_ == nullptr || (n > 0U && tokens == nullptr)) {
        return -1;
    }
    if (llg_matcher_is_error(matcher_)) {
        return -1;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const int32_t rc = llg_matcher_validate_tokens(matcher_, tokens, n);
    const auto t1 = std::chrono::steady_clock::now();
    if (out_latency_ns != nullptr) {
        *out_latency_ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    }
    if (rc < 0 || llg_matcher_is_error(matcher_)) {
        return -1;
    }
    return rc;
}

warp_status_t LlgSlotController::consume_token(uint32_t tok) noexcept {
    if (matcher_ == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    if (llg_matcher_is_error(matcher_)) {
        return WARP_ERR_GRAMMAR;
    }
    if (llg_matcher_consume_token(matcher_, tok) != 0 || llg_matcher_is_error(matcher_)) {
        return WARP_ERR_GRAMMAR;
    }
    return WARP_OK;
}

warp_status_t LlgSlotController::consume_tokens(const uint32_t* toks, size_t n) noexcept {
    if (matcher_ == nullptr || (n > 0U && toks == nullptr)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (n == 0U) {
        return llg_matcher_is_error(matcher_) ? WARP_ERR_GRAMMAR : WARP_OK;
    }
    if (llg_matcher_is_error(matcher_)) {
        return WARP_ERR_GRAMMAR;
    }
    if (llg_matcher_consume_tokens(matcher_, toks, n) != 0 || llg_matcher_is_error(matcher_)) {
        return WARP_ERR_GRAMMAR;
    }
    return WARP_OK;
}

warp_status_t LlgSlotController::compute_mask_into_checked(uint32_t* dest,
                                                           size_t byte_len) noexcept {
    if (matcher_ == nullptr || dest == nullptr || (byte_len % sizeof(uint32_t)) != 0U) {
        return WARP_ERR_INVALID_ARG;
    }
    if (llg_matcher_is_error(matcher_)) {
        return WARP_ERR_GRAMMAR;
    }

    const size_t expected_bytes = llg_matcher_get_mask_byte_size(matcher_);
    if (expected_bytes == 0U || (expected_bytes % sizeof(uint32_t)) != 0U ||
        byte_len < expected_bytes) {
        return WARP_ERR_GRAMMAR;
    }

    if (llg_matcher_compute_mask_into(matcher_, dest, expected_bytes) != 0 ||
        llg_matcher_is_error(matcher_)) {
        return WARP_ERR_GRAMMAR;
    }

    const size_t n_words = expected_bytes / sizeof(uint32_t);
    const size_t total_words = byte_len / sizeof(uint32_t);
    if (total_words > n_words) {
        std::fill_n(dest + n_words, total_words - n_words, 0U);
    }

    uint32_t any_bit = 0U;
    for (size_t i = 0U; i < n_words; ++i) {
        any_bit |= dest[i];
    }
    return (any_bit != 0U) ? WARP_OK : WARP_ERR_GRAMMAR;
}

warp_status_t
LlgSlotController::compute_step_mask_checked(uint32_t* dest, size_t byte_len, int32_t vocab_size,
                                             bool is_idle_fork,
                                             const sampling::ReasoningDialect& dialect) noexcept {
    if (dest == nullptr || (byte_len % sizeof(uint32_t)) != 0U || vocab_size <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    if (is_idle_fork && in_partial_idle_thought()) {
        const std::optional<int32_t> thought_tok = expected_idle_thought_token(dialect);
        if (!thought_tok.has_value() || *thought_tok < 0 || *thought_tok >= vocab_size) {
            return WARP_ERR_GRAMMAR;
        }
        const auto u_tok = static_cast<uint32_t>(*thought_tok);
        const auto word_idx = static_cast<size_t>(u_tok >> 5U);
        if (word_idx >= (byte_len / sizeof(uint32_t))) {
            return WARP_ERR_INVALID_ARG;
        }
        std::memset(dest, 0, byte_len);
        dest[word_idx] = (1U << (u_tok & 31U));
        return WARP_OK;
    }

    if (const warp_status_t st = compute_mask_into_checked(dest, byte_len); st != WARP_OK) {
        return st;
    }
    if (is_idle_fork) {
        if (const std::optional<int32_t> thought_tok = expected_idle_thought_token(dialect);
            thought_tok.has_value() && *thought_tok >= 0 && *thought_tok < vocab_size) {
            const auto u_tok = static_cast<uint32_t>(*thought_tok);
            const auto word_idx = static_cast<size_t>(u_tok >> 5U);
            if (word_idx < (byte_len / sizeof(uint32_t))) {
                dest[word_idx] |= (1U << (u_tok & 31U));
            }
        }
    }
    return WARP_OK;
}

warp_status_t LlgSlotController::compute_and_consume_ff_tokens(std::vector<int32_t>& out,
                                                               size_t max_tokens) {
    if (matcher_ == nullptr || max_tokens == 0U) {
        return WARP_OK;
    }
    if (llg_matcher_is_error(matcher_)) {
        return WARP_ERR_GRAMMAR;
    }
    if (llg_matcher_is_stopped(matcher_)) {
        return WARP_OK;
    }

    std::vector<uint32_t> buf(max_tokens);
    const int32_t n = llg_matcher_compute_ff_tokens(matcher_, buf.data(), buf.size());
    if (n < 0 || llg_matcher_is_error(matcher_)) {
        return WARP_ERR_GRAMMAR;
    }
    if (n == 0) {
        return WARP_OK;
    }

    const auto count = static_cast<size_t>(n);
    if (llg_matcher_consume_tokens(matcher_, buf.data(), count) != 0 ||
        llg_matcher_is_error(matcher_)) {
        return WARP_ERR_GRAMMAR;
    }

    out.reserve(out.size() + count);
    for (size_t i = 0U; i < count; ++i) {
        out.push_back(static_cast<int32_t>(buf[i]));
    }
    return WARP_OK;
}

warp_status_t LlgSlotController::rollback(size_t n) noexcept {
    if (matcher_ == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    if (llg_matcher_is_error(matcher_)) {
        return WARP_ERR_GRAMMAR;
    }
    if (llg_matcher_rollback(matcher_, n) != 0 || llg_matcher_is_error(matcher_)) {
        return WARP_ERR_GRAMMAR;
    }
    return WARP_OK;
}

bool LlgSlotController::is_error() const noexcept {
    return matcher_ != nullptr && llg_matcher_is_error(matcher_);
}

bool LlgSlotController::is_stopped_cleanly() const noexcept {
    return matcher_ != nullptr && !llg_matcher_is_error(matcher_) &&
           llg_matcher_is_stopped(matcher_);
}

std::string_view LlgSlotController::error_message() const noexcept {
    if (matcher_ == nullptr || !llg_matcher_is_error(matcher_)) {
        return {};
    }
    const char* msg = llg_matcher_get_error(matcher_);
    return (msg != nullptr) ? std::string_view(msg) : std::string_view{};
}

} // namespace warp::scheduler
