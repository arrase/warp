#include "warp/sampling/phase_sampler.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace warp::sampling {
namespace {

[[nodiscard]] uint8_t clamp_u8(size_t value) noexcept {
    return static_cast<uint8_t>(std::min<size_t>(value, 255U));
}

[[nodiscard]] uint8_t utf8_expected_len(uint8_t lead) noexcept {
    if ((lead & 0x80U) == 0U) {
        return 1U;
    }
    if ((lead & 0xE0U) == 0xC0U) {
        return 2U;
    }
    if ((lead & 0xF0U) == 0xE0U) {
        return 3U;
    }
    if ((lead & 0xF8U) == 0xF0U) {
        return 4U;
    }
    return 0U;
}

[[nodiscard]] bool is_utf8_cont(uint8_t byte) noexcept {
    return (byte & 0xC0U) == 0x80U;
}

} // namespace

VocabTokenFlags classify_vocab_token(std::string_view piece) noexcept {
    VocabTokenFlags flags{};
    if (piece.empty()) {
        return flags;
    }

    // Backtick fence geometry.
    size_t lead = 0U;
    while (lead < piece.size() && piece[lead] == '`') {
        ++lead;
    }
    if (lead == piece.size()) {
        flags.is_all_backticks = 1U;
        flags.leading_backticks = clamp_u8(lead);
        flags.trailing_backticks = clamp_u8(lead);
        flags.fence_count = clamp_u8(lead / 3U);
    } else {
        size_t trail = 0U;
        while (trail < piece.size() && piece[piece.size() - 1U - trail] == '`') {
            ++trail;
        }
        size_t mid_fences = 0U;
        size_t run = 0U;
        const size_t mid_end = piece.size() - trail;
        for (size_t i = lead; i < mid_end; ++i) {
            if (piece[i] == '`') {
                ++run;
            } else {
                mid_fences += run / 3U;
                run = 0U;
            }
        }
        mid_fences += run / 3U;
        flags.leading_backticks = clamp_u8(lead);
        flags.trailing_backticks = clamp_u8(trail);
        flags.fence_count = clamp_u8(mid_fences);
    }

    // Sentence or newline terminator (ignoring trailing spaces/tabs).
    size_t trimmed_end = piece.size();
    while (trimmed_end > 0U &&
           (piece[trimmed_end - 1U] == ' ' || piece[trimmed_end - 1U] == '\t')) {
        --trimmed_end;
    }
    if (trimmed_end > 0U) {
        const char ch = piece[trimmed_end - 1U];
        if (ch == '\n' || ch == '\r' || ch == '.' || ch == '!' || ch == '?') {
            flags.ends_sentence_or_newline = 1U;
        }
    }

    // Leading UTF-8 continuation bytes count.
    size_t lead_cont = 0U;
    while (lead_cont < piece.size() && is_utf8_cont(static_cast<uint8_t>(piece[lead_cont]))) {
        ++lead_cont;
    }
    flags.is_utf8_continuation_start = clamp_u8(lead_cont);

    // Trailing incomplete UTF-8 multi-byte sequence detection.
    size_t tail_cont = 0U;
    while (tail_cont < piece.size() && tail_cont < 3U &&
           is_utf8_cont(static_cast<uint8_t>(piece[piece.size() - 1U - tail_cont]))) {
        ++tail_cont;
    }
    if (tail_cont < piece.size()) {
        const auto lead_byte = static_cast<uint8_t>(piece[piece.size() - 1U - tail_cont]);
        const uint8_t expected = utf8_expected_len(lead_byte);
        const size_t present = tail_cont + 1U;
        if (expected > present) {
            flags.utf8_incomplete_tail = static_cast<uint8_t>(expected - present);
        }
    }

    return flags;
}

CodeTracker::CodeTracker(std::span<const VocabTokenFlags> vocab_flags) noexcept
    : vocab_flags_(vocab_flags) {}

void CodeTracker::observe_token(int32_t token_id) noexcept {
    if (token_id < 0 || static_cast<size_t>(token_id) >= vocab_flags_.size()) {
        consecutive_backticks_ = 0U;
        utf8_pending_bytes_ = 0U;
        return;
    }

    const VocabTokenFlags flags = vocab_flags_[static_cast<size_t>(token_id)];

    if (flags.is_all_backticks != 0U) {
        const uint32_t bt = (flags.leading_backticks > 0U)
                                ? static_cast<uint32_t>(flags.leading_backticks)
                                : (static_cast<uint32_t>(flags.fence_count) * 3U);
        const uint32_t total = consecutive_backticks_ + bt;
        if (((total / 3U) & 1U) != 0U) {
            in_code_block_ = !in_code_block_;
        }
        consecutive_backticks_ = total % 3U;
    } else {
        const uint32_t lead_fences =
            (consecutive_backticks_ + static_cast<uint32_t>(flags.leading_backticks)) / 3U;
        const auto mid_fences = static_cast<uint32_t>(flags.fence_count);
        const uint32_t trail_fences = static_cast<uint32_t>(flags.trailing_backticks) / 3U;
        if (((lead_fences + mid_fences + trail_fences) & 1U) != 0U) {
            in_code_block_ = !in_code_block_;
        }
        consecutive_backticks_ = static_cast<uint32_t>(flags.trailing_backticks) % 3U;
    }

    if (flags.utf8_incomplete_tail != 0U) {
        utf8_pending_bytes_ = flags.utf8_incomplete_tail;
    } else if (utf8_pending_bytes_ > 0U) {
        if (flags.is_utf8_continuation_start > 0U) {
            utf8_pending_bytes_ =
                (flags.is_utf8_continuation_start >= utf8_pending_bytes_)
                    ? 0U
                    : static_cast<uint8_t>(utf8_pending_bytes_ - flags.is_utf8_continuation_start);
        } else {
            utf8_pending_bytes_ = 0U;
        }
    }
}

void CodeTracker::reset() noexcept {
    consecutive_backticks_ = 0U;
    utf8_pending_bytes_ = 0U;
    in_code_block_ = false;
}

} // namespace warp::sampling
