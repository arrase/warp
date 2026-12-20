#include "warp/sampling/phase_sampler.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

namespace warp::sampling {
namespace {

[[nodiscard]] uint8_t clamp_u8(size_t value) noexcept {
    return static_cast<uint8_t>(std::min<size_t>(value, 255U));
}

[[nodiscard]] uint8_t utf8_expected_len(std::byte lead) noexcept {
    if (lead < std::byte{0x80U}) {
        return 1U;
    }
    if (lead >= std::byte{0xC2U} && lead <= std::byte{0xDFU}) {
        return 2U;
    }
    if (lead >= std::byte{0xE0U} && lead <= std::byte{0xEFU}) {
        return 3U;
    }
    if (lead >= std::byte{0xF0U} && lead <= std::byte{0xF4U}) {
        return 4U;
    }
    return 0U;
}

[[nodiscard]] bool is_utf8_cont(std::byte value) noexcept {
    return (value & std::byte{0xC0U}) == std::byte{0x80U};
}

[[nodiscard]] size_t count_mid_backtick_fences(std::string_view middle) noexcept {
    size_t fences = 0U;
    size_t run = 0U;
    for (const char ch : middle) {
        if (ch == '`') {
            ++run;
            continue;
        }
        if (run >= 3U) {
            ++fences;
        }
        run = 0U;
    }
    if (run >= 3U) {
        ++fences;
    }
    return fences;
}

void classify_backticks(std::string_view piece, VocabTokenFlags& flags) noexcept {
    size_t lead = 0U;
    while (lead < piece.size() && piece[lead] == '`') {
        ++lead;
    }
    if (lead == piece.size()) {
        flags.is_all_backticks = 1U;
        flags.leading_backticks = clamp_u8(lead);
        flags.trailing_backticks = clamp_u8(lead);
        flags.fence_count = (lead >= 3U) ? 1U : 0U;
        return;
    }

    size_t trail = 0U;
    while (trail < piece.size() && piece[piece.size() - 1U - trail] == '`') {
        ++trail;
    }
    const size_t mid_fences =
        count_mid_backtick_fences(piece.substr(lead, piece.size() - lead - trail));
    flags.leading_backticks = clamp_u8(lead);
    flags.trailing_backticks = clamp_u8(trail);
    flags.fence_count = clamp_u8(mid_fences);
}

[[nodiscard]] bool has_sentence_or_newline_end(std::string_view piece) noexcept {
    size_t trimmed_end = piece.size();
    while (trimmed_end > 0U &&
           (piece[trimmed_end - 1U] == ' ' || piece[trimmed_end - 1U] == '\t')) {
        --trimmed_end;
    }
    if (trimmed_end == 0U) {
        return false;
    }
    const char ch = piece[trimmed_end - 1U];
    return ch == '\n' || ch == '\r' || ch == '.' || ch == '!' || ch == '?';
}

void classify_utf8_flags(std::span<const std::byte> bytes, VocabTokenFlags& flags) noexcept {
    size_t lead_cont = 0U;
    while (lead_cont < bytes.size() && is_utf8_cont(bytes[lead_cont])) {
        ++lead_cont;
    }
    flags.is_utf8_continuation_start = clamp_u8(lead_cont);
    flags.is_all_utf8_continuation = (lead_cont == bytes.size()) ? 1U : 0U;

    size_t tail_cont = 0U;
    while (tail_cont < bytes.size() && tail_cont < 3U &&
           is_utf8_cont(bytes[bytes.size() - 1U - tail_cont])) {
        ++tail_cont;
    }
    if (tail_cont < bytes.size()) {
        if (const uint8_t expected = utf8_expected_len(bytes[bytes.size() - 1U - tail_cont]);
            expected > tail_cont + 1U) {
            flags.utf8_incomplete_tail = static_cast<uint8_t>(expected - (tail_cont + 1U));
        }
    }
}

} // namespace

VocabTokenFlags classify_vocab_token(std::string_view piece) noexcept {
    VocabTokenFlags flags{};
    if (piece.empty()) {
        return flags;
    }

    classify_backticks(piece, flags);
    if (has_sentence_or_newline_end(piece)) {
        flags.ends_sentence_or_newline = 1U;
    }
    classify_utf8_flags(std::as_bytes(std::span<const char>(piece)), flags);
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
