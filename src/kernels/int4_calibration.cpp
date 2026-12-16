#include "warp/kernels/int4_gemm.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace warp::kernels {
namespace {

inline constexpr int64_t kGroupsPerStep = 8LL; // CH = 256 = 8 * G32
inline constexpr int64_t kMinSplitKSteps = 8LL;
inline constexpr int64_t kMaxSplitK = 6LL;

[[nodiscard]] bool checked_mul_size(size_t a, size_t b, size_t& out) noexcept {
    if (a != 0U && b > (std::numeric_limits<size_t>::max() / a)) {
        return false;
    }
    out = a * b;
    return true;
}

[[nodiscard]] bool checked_add_size(size_t a, size_t b, size_t& out) noexcept {
    if (b > (std::numeric_limits<size_t>::max() - a)) {
        return false;
    }
    out = a + b;
    return true;
}

[[nodiscard]] bool align_up_256(size_t bytes, size_t& out) noexcept {
    constexpr size_t kMask = kInt4ScratchAlignBytes - 1U;
    size_t padded = 0U;
    if (!checked_add_size(bytes, kMask, padded)) {
        return false;
    }
    out = padded & ~kMask;
    return true;
}

[[nodiscard]] bool valid_int4_dims(int64_t m, int64_t n, int64_t k) noexcept {
    return m > 0LL && n > 0LL && k > 0LL && (n % kInt4GemmRowAlign) == 0LL &&
           (k % kInt4GemmKAlign) == 0LL;
}

} // namespace

Int4GemmCalibration default_int4_gemm_calibration(int sm_count) noexcept {
    Int4GemmCalibration cal{};
    cal.sm_count = sm_count;
    cal.m_switch = kDefaultInt4MSwitch;
    return cal;
}

Int4GemmCalibration calibrate_int4_gemm_from_roofline(int sm_count, double bf16_tflops,
                                                      double int8_tops) noexcept {
    constexpr double kHalfRateBf16RatioThreshold = 3.0;
    Int4GemmCalibration cal = default_int4_gemm_calibration(sm_count);
    if (!std::isfinite(bf16_tflops) || !std::isfinite(int8_tops) || bf16_tflops <= 0.0 ||
        int8_tops <= 0.0) {
        return cal;
    }
    if ((int8_tops / bf16_tflops) < kHalfRateBf16RatioThreshold) {
        cal.m_switch = kFullRateBf16Int4MSwitch;
    }
    return cal;
}

Int4GemmRegime select_int4_gemm_regime(const Int4GemmCalibration& cal, int64_t m, int64_t /*n*/,
                                       int64_t /*k*/) noexcept {
    if (m < cal.m_switch) {
        return Int4GemmRegime::DecodeW4A16;
    }
    return Int4GemmRegime::PrefillW4A8;
}

int choose_w4a16_split_k(int64_t n, int64_t k, int sm_count) noexcept {
    if (n <= 0LL || k <= 0LL || (n % kInt4GemmRowAlign) != 0LL || (k % kInt4GemmKAlign) != 0LL ||
        sm_count <= 0) {
        return 1;
    }

    const int64_t tiles = n / kInt4GemmRowAlign;
    const int64_t k_groups = k / kInt4GemmKAlign;
    const int64_t total_steps = (k_groups + kGroupsPerStep - 1LL) / kGroupsPerStep;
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

W4A8ScratchLayout w4a8_scratch_layout(int64_t m, int64_t k) noexcept {
    if (m <= 0LL || k <= 0LL || (k % kInt4GemmKAlign) != 0LL) {
        return {};
    }
    const auto um = static_cast<size_t>(m);
    const auto uk = static_cast<size_t>(k);
    const auto ukg = static_cast<size_t>(k / kInt4GemmKAlign);

    size_t raw_codes = 0U;
    size_t codes_aligned = 0U;
    size_t scale_elems = 0U;
    size_t raw_scales = 0U;
    size_t scales_aligned = 0U;
    size_t total = 0U;
    if (!checked_mul_size(um, uk, raw_codes) || !align_up_256(raw_codes, codes_aligned) ||
        !checked_mul_size(um, ukg, scale_elems) ||
        !checked_mul_size(scale_elems, sizeof(float), raw_scales) ||
        !align_up_256(raw_scales, scales_aligned) ||
        !checked_add_size(codes_aligned, scales_aligned, total)) {
        return {};
    }
    return W4A8ScratchLayout{
        .codes_offset = 0U,
        .scales_offset = codes_aligned,
        .total_bytes = total,
    };
}

size_t w4a16_decode_scratch_bytes(int64_t m, int64_t n, int64_t k, int sm_count) noexcept {
    if (!valid_int4_dims(m, n, k) || sm_count <= 0) {
        return 0U;
    }
    const int ks = choose_w4a16_split_k(n, k, sm_count);
    if (ks <= 1) {
        return 0U;
    }

    size_t mn = 0U;
    size_t ksmn = 0U;
    size_t raw_bytes = 0U;
    size_t aligned_bytes = 0U;
    if (!checked_mul_size(static_cast<size_t>(m), static_cast<size_t>(n), mn) ||
        !checked_mul_size(static_cast<size_t>(ks), mn, ksmn) ||
        !checked_mul_size(ksmn, sizeof(float), raw_bytes) ||
        !align_up_256(raw_bytes, aligned_bytes)) {
        return 0U;
    }
    return aligned_bytes;
}

size_t int4_gemm_scratch_bytes(const Int4GemmCalibration& cal, int64_t m, int64_t n,
                               int64_t k) noexcept {
    if (!valid_int4_dims(m, n, k) || cal.sm_count <= 0 || cal.m_switch <= 0LL) {
        return 0U;
    }
    if (select_int4_gemm_regime(cal, m, n, k) == Int4GemmRegime::DecodeW4A16) {
        return w4a16_decode_scratch_bytes(m, n, k, cal.sm_count);
    }
    return w4a8_scratch_layout(m, k).total_bytes;
}

} // namespace warp::kernels
