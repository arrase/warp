#pragma once

#include <concepts>
#include <limits>

namespace warp {

template <std::unsigned_integral T>
[[nodiscard]] constexpr bool checked_mul(T a, T b, T& out) noexcept {
    if (a != T{0} && b > (std::numeric_limits<T>::max() / a)) {
        return false;
    }
    out = static_cast<T>(a * b);
    return true;
}

template <std::unsigned_integral T>
[[nodiscard]] constexpr bool checked_add(T a, T b, T& out) noexcept {
    if (b > (std::numeric_limits<T>::max() - a)) {
        return false;
    }
    out = static_cast<T>(a + b);
    return true;
}

template <std::unsigned_integral T>
[[nodiscard]] constexpr bool checked_align_up_pow2(T value, T alignment, T& out) noexcept {
    const auto mask = static_cast<T>(alignment - T{1});
    T padded = T{0};
    if (!checked_add(value, mask, padded)) {
        return false;
    }
    out = static_cast<T>(padded & ~mask);
    return true;
}

} // namespace warp
