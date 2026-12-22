#include "warp/checked_math.hpp"
#include "warp/kernels/int4_gemm.hpp"
#include "window_split_k.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace warp::kernels {
namespace {

inline constexpr int64_t kGroupsPerStep = 8LL; // CH = 256 = 8 * G32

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
    return detail::choose_window_split_k(tiles, total_steps, sm_count);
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
    if (!warp::checked_mul(um, uk, raw_codes) ||
        !warp::checked_align_up_pow2(raw_codes, kInt4ScratchAlignBytes, codes_aligned) ||
        !warp::checked_mul(um, ukg, scale_elems) ||
        !warp::checked_mul(scale_elems, sizeof(float), raw_scales) ||
        !warp::checked_align_up_pow2(raw_scales, kInt4ScratchAlignBytes, scales_aligned) ||
        !warp::checked_add(codes_aligned, scales_aligned, total)) {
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
    return detail::split_k_partial_scratch_bytes(ks, m, n, kInt4ScratchAlignBytes);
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
