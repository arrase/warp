#pragma once

#include "warp/checked_math.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace warp::kernels::detail {

inline constexpr int64_t kMinSplitKSteps = 8LL;
inline constexpr int64_t kMaxSplitK = 6LL;

[[nodiscard]] inline int choose_window_split_k(int64_t tiles, int64_t total_steps,
                                               int sm_count) noexcept {
    const auto sm = static_cast<int64_t>(sm_count);
    if (tiles >= sm || total_steps < kMinSplitKSteps) {
        return 1;
    }

    const int64_t target_ctas = sm * 2LL;
    const int64_t ks_max = std::min<int64_t>(kMaxSplitK, std::max<int64_t>(1LL, total_steps / 4LL));
    double best_cost = std::numeric_limits<double>::infinity();
    int best_ks = 1;

    for (int64_t ks = 1LL; ks <= ks_max; ++ks) {
        const int64_t steps_per_slice = (total_steps + ks - 1LL) / ks;
        if (const int64_t effective_ks = (total_steps + steps_per_slice - 1LL) / steps_per_slice;
            effective_ks != ks) {
            continue;
        }
        const int64_t items = tiles * ks;
        const int64_t waves = (items + target_ctas - 1LL) / target_ctas;
        const int64_t max_per_sm = (items + sm - 1LL) / sm;
        const double overhead = (ks > 1LL) ? (2.5 + (0.5 * static_cast<double>(ks))) : 0.0;
        const double wave_factor =
            std::max(static_cast<double>(waves) * 2.0, static_cast<double>(max_per_sm));
        const double cost = wave_factor * (static_cast<double>(steps_per_slice) + overhead);
        if (cost < (best_cost - 1.0e-9)) {
            best_cost = cost;
            best_ks = static_cast<int>(ks);
        }
    }
    return best_ks;
}

[[nodiscard]] inline size_t split_k_partial_scratch_bytes(int ks, int64_t m, int64_t n,
                                                          size_t align_bytes) noexcept {
    if (ks <= 1) {
        return 0U;
    }

    size_t mn = 0U;
    size_t ksmn = 0U;
    size_t raw_bytes = 0U;
    size_t aligned_bytes = 0U;
    if (!warp::checked_mul(static_cast<size_t>(m), static_cast<size_t>(n), mn) ||
        !warp::checked_mul(static_cast<size_t>(ks), mn, ksmn) ||
        !warp::checked_mul(ksmn, sizeof(float), raw_bytes) ||
        !warp::checked_align_up_pow2(raw_bytes, align_bytes, aligned_bytes)) {
        return 0U;
    }
    return aligned_bytes;
}

} // namespace warp::kernels::detail
