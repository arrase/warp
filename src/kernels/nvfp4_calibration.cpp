#include "warp/checked_math.hpp"
#include "warp/kernels/nvfp4_gemm.hpp"
#include "warp/kernels/quantize.hpp"
#include "window_split_k.hpp"

#include <cstddef>
#include <cstdint>

namespace warp::kernels {
namespace {

inline constexpr int64_t kNvfp4ChunkK = 256LL; // 16 * G16 = 128 B packed row chunk
inline constexpr int64_t kFp8ChunkK = 128LL;   // 8 * 16 B = 128 B FP8 row chunk

[[nodiscard]] bool valid_nvfp4_w4a16_dims(int64_t m, int64_t n, int64_t k) noexcept {
    return m > 0LL && n > 0LL && k > 0LL && (n % kNvfp4GemmRowAlign) == 0LL &&
           (k % kNvfp4GemmKAlign) == 0LL;
}

[[nodiscard]] bool valid_fp8_w8a16_dims(int64_t m, int64_t n, int64_t k) noexcept {
    return m > 0LL && n > 0LL && k > 0LL && (n % kFp8GemmRowAlign) == 0LL &&
           (k % kFp8GemmKAlign) == 0LL;
}

} // namespace

Nvfp4GemmCalibration default_nvfp4_gemm_calibration(int sm_count) noexcept {
    Nvfp4GemmCalibration cal{};
    cal.sm_count = sm_count;
    cal.m_switch = kDefaultNvfp4MSwitch;
    return cal;
}

Nvfp4GemmRegime select_nvfp4_gemm_regime(const Nvfp4GemmCalibration& cal, int64_t m, int64_t /*n*/,
                                         int64_t /*k*/) noexcept {
    if (m < cal.m_switch) {
        return Nvfp4GemmRegime::DecodeW4A16;
    }
    return Nvfp4GemmRegime::PrefillW4A4;
}

int choose_nvfp4_w4a16_split_k(int64_t n, int64_t k, int sm_count) noexcept {
    if (n <= 0LL || k <= 0LL || (n % kNvfp4GemmRowAlign) != 0LL || (k % kNvfp4GemmKAlign) != 0LL ||
        sm_count <= 0) {
        return 1;
    }

    const int64_t tiles = n / kNvfp4GemmRowAlign;
    const int64_t total_steps = ((k - 1LL) / kNvfp4ChunkK) + 1LL;
    return detail::choose_window_split_k(tiles, total_steps, sm_count);
}

size_t nvfp4_w4a16_scratch_bytes(int64_t m, int64_t n, int64_t k, int sm_count) noexcept {
    if (!valid_nvfp4_w4a16_dims(m, n, k) || sm_count <= 0) {
        return 0U;
    }
    const int ks = choose_nvfp4_w4a16_split_k(n, k, sm_count);
    return detail::split_k_partial_scratch_bytes(ks, m, n, kNvfp4ScratchAlignBytes);
}

Fp8GemmCalibration default_fp8_gemm_calibration(int sm_count) noexcept {
    Fp8GemmCalibration cal{};
    cal.sm_count = sm_count;
    cal.m_switch = kDefaultFp8MSwitch;
    return cal;
}

Fp8GemmRegime select_fp8_gemm_regime(const Fp8GemmCalibration& cal, int64_t m, int64_t /*n*/,
                                     int64_t /*k*/) noexcept {
    if (m < cal.m_switch) {
        return Fp8GemmRegime::DecodeW8A16;
    }
    return Fp8GemmRegime::PrefillW8A8;
}

int choose_fp8_w8a16_split_k(int64_t n, int64_t k, int sm_count) noexcept {
    if (n <= 0LL || k <= 0LL || (n % kFp8GemmRowAlign) != 0LL || (k % kFp8GemmKAlign) != 0LL ||
        sm_count <= 0) {
        return 1;
    }

    const int64_t tiles = n / kFp8GemmRowAlign;
    const int64_t total_steps = ((k - 1LL) / kFp8ChunkK) + 1LL;
    return detail::choose_window_split_k(tiles, total_steps, sm_count);
}

size_t fp8_w8a16_scratch_bytes(int64_t m, int64_t n, int64_t k, int sm_count) noexcept {
    if (!valid_fp8_w8a16_dims(m, n, k) || sm_count <= 0) {
        return 0U;
    }
    const int ks = choose_fp8_w8a16_split_k(n, k, sm_count);
    return detail::split_k_partial_scratch_bytes(ks, m, n, kFp8ScratchAlignBytes);
}

Nvfp4ActScratchLayout nvfp4_act_scratch_layout(int64_t m, int64_t k) noexcept {
    if (m <= 0LL || k <= 0LL || (k % kNvfp4ActKAlign) != 0LL) {
        return {};
    }
    const size_t raw_codes = nvfp4_codes_buffer_bytes(m, k);
    const size_t raw_scales = nvfp4_scale_buffer_bytes(m, k);
    if (raw_codes == 0U || raw_scales == 0U) {
        return {};
    }

    size_t codes_aligned = 0U;
    size_t scales_aligned = 0U;
    size_t amax_aligned = 0U;
    size_t scalar_aligned = 0U;
    size_t scales_off = 0U;
    size_t amax_off = 0U;
    size_t global_scale_off = 0U;
    size_t alpha_off = 0U;
    size_t total = 0U;
    if (!warp::checked_align_up_pow2(raw_codes, kNvfp4ScratchAlignBytes, codes_aligned) ||
        !warp::checked_align_up_pow2(raw_scales, kNvfp4ScratchAlignBytes, scales_aligned) ||
        !warp::checked_align_up_pow2(kActAmaxScratchBytes, kNvfp4ScratchAlignBytes, amax_aligned) ||
        !warp::checked_align_up_pow2(sizeof(float), kNvfp4ScratchAlignBytes, scalar_aligned) ||
        !warp::checked_add(size_t{0U}, codes_aligned, scales_off) ||
        !warp::checked_add(scales_off, scales_aligned, amax_off) ||
        !warp::checked_add(amax_off, amax_aligned, global_scale_off) ||
        !warp::checked_add(global_scale_off, scalar_aligned, alpha_off) ||
        !warp::checked_add(alpha_off, scalar_aligned, total)) {
        return {};
    }

    return Nvfp4ActScratchLayout{
        .codes_offset = 0U,
        .scales_offset = scales_off,
        .amax_scratch_offset = amax_off,
        .global_scale_offset = global_scale_off,
        .alpha_offset = alpha_off,
        .total_bytes = total,
    };
}

} // namespace warp::kernels
