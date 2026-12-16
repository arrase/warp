#include "warp/kernels/gemma4_primitives.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace warp::kernels {

namespace {

[[nodiscard]] bool checked_mul_size(size_t a, size_t b, size_t& out) noexcept {
    if (a != 0U && b > (std::numeric_limits<size_t>::max() / a)) {
        return false;
    }
    out = a * b;
    return true;
}

} // namespace

size_t rope_lo_floats(int rotary_pairs) noexcept {
    if (rotary_pairs <= 0) {
        return 0U;
    }
    const auto rp = static_cast<size_t>(rotary_pairs);
    size_t entries = 0U;
    size_t floats = 0U;
    if (!checked_mul_size(static_cast<size_t>(kRopeLoEntries), rp, entries) ||
        !checked_mul_size(entries, 2U, floats)) {
        return 0U;
    }
    return floats;
}

size_t rope_hi_floats(int rotary_pairs, int64_t max_positions) noexcept {
    if (rotary_pairs <= 0 || max_positions <= 0LL) {
        return 0U;
    }
    const int64_t hi_rows = ((max_positions - 1LL) / kRopeLoEntries) + 1LL;
    const auto rp = static_cast<size_t>(rotary_pairs);
    size_t entries = 0U;
    size_t floats = 0U;
    if (!checked_mul_size(static_cast<size_t>(hi_rows), rp, entries) ||
        !checked_mul_size(entries, 2U, floats)) {
        return 0U;
    }
    return floats;
}

warp_status_t build_rope_table(int head_dim, int rotary_pairs, double theta, int64_t max_positions,
                               std::span<float> lo_out, std::span<float> hi_out) noexcept {
    if (head_dim <= 0 || (head_dim % 2) != 0) {
        return WARP_ERR_INVALID_ARG;
    }
    if (rotary_pairs < 0 || rotary_pairs > (head_dim / 2)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!std::isfinite(theta) || theta <= 0.0 || max_positions <= 0LL) {
        return WARP_ERR_INVALID_ARG;
    }

    const size_t expected_lo = rope_lo_floats(rotary_pairs);
    const size_t expected_hi = rope_hi_floats(rotary_pairs, max_positions);
    if (rotary_pairs > 0 && (expected_lo == 0U || expected_hi == 0U)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (lo_out.size() != expected_lo || hi_out.size() != expected_hi) {
        return WARP_ERR_INVALID_ARG;
    }
    if (rotary_pairs == 0) {
        return WARP_OK;
    }

    const auto rp = static_cast<size_t>(rotary_pairs);
    const int64_t hi_rows = ((max_positions - 1LL) / kRopeLoEntries) + 1LL;
    const auto hd_f64 = static_cast<double>(head_dim);

    for (int i = 0; i < rotary_pairs; ++i) {
        const double inv_freq = std::pow(theta, (-2.0 * static_cast<double>(i)) / hd_f64);
        const auto pair_col = static_cast<size_t>(i);

        for (int64_t b = 0LL; b < kRopeLoEntries; ++b) {
            const double angle = static_cast<double>(b) * inv_freq;
            const size_t base = ((static_cast<size_t>(b) * rp) + pair_col) * 2U;
            lo_out[base] = static_cast<float>(std::cos(angle));
            lo_out[base + 1U] = static_cast<float>(std::sin(angle));
        }

        for (int64_t a = 0LL; a < hi_rows; ++a) {
            const double angle = static_cast<double>(a * kRopeLoEntries) * inv_freq;
            const size_t base = ((static_cast<size_t>(a) * rp) + pair_col) * 2U;
            hi_out[base] = static_cast<float>(std::cos(angle));
            hi_out[base + 1U] = static_cast<float>(std::sin(angle));
        }
    }

    return WARP_OK;
}

} // namespace warp::kernels
