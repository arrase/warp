#pragma once

#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>
#include <system_error>

namespace warp::detail {

[[nodiscard]] constexpr bool is_ascii_space(char ch) noexcept {
    return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n';
}

[[nodiscard]] constexpr char to_ascii_lower(char ch) noexcept {
    return (ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch - 'A' + 'a') : ch;
}

[[nodiscard]] constexpr std::string_view trim_ascii_whitespace(std::string_view sv) noexcept {
    while (!sv.empty() && is_ascii_space(sv.front())) {
        sv.remove_prefix(1U);
    }
    while (!sv.empty() && is_ascii_space(sv.back())) {
        sv.remove_suffix(1U);
    }
    return sv;
}

[[nodiscard]] constexpr bool ends_with_ascii_ci(std::string_view sv,
                                                std::string_view lower_suffix) noexcept {
    if (sv.size() < lower_suffix.size()) {
        return false;
    }
    const size_t start = sv.size() - lower_suffix.size();
    for (size_t i = 0U; i < lower_suffix.size(); ++i) {
        if (to_ascii_lower(sv[start + i]) != lower_suffix[i]) {
            return false;
        }
    }
    return true;
}

struct IecSuffix {
    std::string_view lower_suffix;
    uint64_t multiplier;
};

} // namespace warp::detail

namespace warp {

[[nodiscard]] inline std::optional<uint64_t> parse_byte_size_iec(std::string_view text) noexcept {
    constexpr auto kIecSuffixes = std::to_array<detail::IecSuffix>({
        {.lower_suffix = "gib", .multiplier = 1024ULL * 1024ULL * 1024ULL},
        {.lower_suffix = "mib", .multiplier = 1024ULL * 1024ULL},
        {.lower_suffix = "kib", .multiplier = 1024ULL},
    });

    const std::string_view trimmed = detail::trim_ascii_whitespace(text);
    if (trimmed.empty()) {
        return std::nullopt;
    }

    uint64_t mult = 1ULL;
    std::string_view digits = trimmed;
    for (const detail::IecSuffix& entry : kIecSuffixes) {
        if (detail::ends_with_ascii_ci(trimmed, entry.lower_suffix)) {
            mult = entry.multiplier;
            digits.remove_suffix(entry.lower_suffix.size());
            digits = detail::trim_ascii_whitespace(digits);
            break;
        }
    }
    if (digits.empty()) {
        return std::nullopt;
    }

    uint64_t val = 0ULL;
    if (const auto [ptr, ec] = std::from_chars(digits.data(), digits.data() + digits.size(), val);
        ec != std::errc{} || ptr != (digits.data() + digits.size()) ||
        val > (std::numeric_limits<uint64_t>::max() / mult)) {
        return std::nullopt;
    }
    return val * mult;
}

} // namespace warp
