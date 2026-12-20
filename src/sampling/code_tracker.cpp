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
    if (lead < 0x80U) {
        return 1U;
    }
    if (lead >= 0xC2U && lead <= 0xDFU) {
        return 2U;
    }
    if (lead >= 0xE0U && lead <= 0xEFU) {
        return 3U;
    }
    if (lead >= 0xF0U && lead <= 0xF4U) {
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
        flags.fence_count = (lead >= 3U) ? 1U : 0U;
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
                if (run >= 3U) {
                    ++mid_fences;
                }
                run = 0U;
            }
        }
        if (run >= 3U) {
            ++mid_fences;
        }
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
    flags.is_all_utf8_continuation = (lead_cont == piece.size()) ? 1U : 0U;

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
        auto bt = static_cast<uint32_t>(flags.leading_backticks);
        if (bt == 0U && flags.fence_count > 0U) {
            bt = 3U;
        }
        const uint32_t prev = consecutive_backticks_;
        consecutive_backticks_ = std::min<uint32_t>(3U, prev + bt);
        if (prev < 3U && consecutive_backticks_ >= 3U) {
            in_code_block_ = !in_code_block_;
        }
    } else {
        const uint32_t prev = consecutive_backticks_;
        const uint32_t lead_total =
            std::min<uint32_t>(3U, prev + static_cast<uint32_t>(flags.leading_backticks));
        uint32_t toggles = (prev < 3U && lead_total >= 3U) ? 1U : 0U;
        toggles += static_cast<uint32_t>(flags.fence_count);
        const uint32_t trail_sat =
            std::min<uint32_t>(3U, static_cast<uint32_t>(flags.trailing_backticks));
        if (trail_sat >= 3U) {
            ++toggles;
        }
        if ((toggles & 1U) != 0U) {
            in_code_block_ = !in_code_block_;
        }
        consecutive_backticks_ = trail_sat;
    }

    if (flags.is_all_utf8_continuation != 0U) {
        if (utf8_pending_bytes_ > 0U) {
            utf8_pending_bytes_ =
                (flags.is_utf8_continuation_start >= utf8_pending_bytes_)
                    ? 0U
                    : static_cast<uint8_t>(utf8_pending_bytes_ - flags.is_utf8_continuation_start);
        }
    } else {
        utf8_pending_bytes_ = flags.utf8_incomplete_tail;
    }
}

void CodeTracker::reset() noexcept {
    consecutive_backticks_ = 0U;
    utf8_pending_bytes_ = 0U;
    in_code_block_ = false;
}

} // namespace warp::sampling
