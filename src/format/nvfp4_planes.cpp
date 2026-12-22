#include "warp/warp_format.hpp"

#include "format_internal.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <span>
#include <vector>

namespace warp {

namespace {

using detail::checked_add_u64;
using detail::checked_mul_u64;
using detail::checked_round_up_u64;

inline constexpr uint64_t kNvfp4ScaleTileBytes = kWarpNvfp4ScaleTileRows * kWarpNvfp4ScaleTileCols;
inline constexpr uint64_t kNvfp4ScaleSubRows = 32ULL;
inline constexpr uint64_t kNvfp4ScaleRowStride = 16ULL;

inline constexpr std::array<float, 16> kE2m1DecodeTable{
    0.0F,  0.5F,  1.0F,  1.5F,  2.0F,  3.0F,  4.0F,  6.0F,
    -0.0F, -0.5F, -1.0F, -1.5F, -2.0F, -3.0F, -4.0F, -6.0F,
};

[[nodiscard]] constexpr uint64_t nvfp4_in_tile_offset(uint64_t row, uint64_t k_group) noexcept {
    const uint64_t in_tile_row = row % kWarpNvfp4ScaleTileRows;
    return ((in_tile_row % kNvfp4ScaleSubRows) * kNvfp4ScaleRowStride) +
           ((in_tile_row / kNvfp4ScaleSubRows) * kWarpNvfp4ScaleTileCols) +
           (k_group % kWarpNvfp4ScaleTileCols);
}

} // namespace

uint64_t warp_nvfp4_codes_bytes(uint64_t rows, uint64_t cols) noexcept {
    if (rows == 0ULL || cols == 0ULL || (cols % kWarpNvfp4GroupSize) != 0ULL) {
        return 0ULL;
    }
    uint64_t total = 0ULL;
    if (!checked_mul_u64(rows, cols / 2ULL, total)) {
        return 0ULL;
    }
    return total;
}

uint64_t warp_nvfp4_scale_bytes(uint64_t rows, uint64_t cols) noexcept {
    if (rows == 0ULL || cols == 0ULL || (cols % kWarpNvfp4GroupSize) != 0ULL) {
        return 0ULL;
    }
    uint64_t padded_rows = 0ULL;
    uint64_t padded_k_groups = 0ULL;
    uint64_t total = 0ULL;
    if (!checked_round_up_u64(rows, kWarpNvfp4ScaleTileRows, padded_rows) ||
        !checked_round_up_u64(cols / kWarpNvfp4GroupSize, kWarpNvfp4ScaleTileCols,
                              padded_k_groups) ||
        !checked_mul_u64(padded_rows, padded_k_groups, total)) {
        return 0ULL;
    }
    return total;
}

size_t warp_nvfp4_scale_index(uint64_t row, uint64_t k_group, uint64_t cols) noexcept {
    if (cols < kWarpNvfp4GroupSize || (cols % kWarpNvfp4GroupSize) != 0ULL) {
        return 0U;
    }
    uint64_t padded_k_groups = 0ULL;
    if (!checked_round_up_u64(cols / kWarpNvfp4GroupSize, kWarpNvfp4ScaleTileCols,
                              padded_k_groups)) {
        return 0U;
    }
    const uint64_t k_tiles = padded_k_groups / kWarpNvfp4ScaleTileCols;
    uint64_t row_tile_base = 0ULL;
    uint64_t tile_idx = 0ULL;
    uint64_t tile_byte_base = 0ULL;
    uint64_t total = 0ULL;
    if (!checked_mul_u64(row / kWarpNvfp4ScaleTileRows, k_tiles, row_tile_base) ||
        !checked_add_u64(row_tile_base, k_group / kWarpNvfp4ScaleTileCols, tile_idx) ||
        !checked_mul_u64(tile_idx, kNvfp4ScaleTileBytes, tile_byte_base) ||
        !checked_add_u64(tile_byte_base, nvfp4_in_tile_offset(row, k_group), total) ||
        total > std::numeric_limits<size_t>::max()) {
        return 0U;
    }
    return static_cast<size_t>(total);
}

uint8_t f32_to_ue4m3_sat(float value) noexcept {
    if (std::isnan(value) || value <= 0.0F) {
        return kWarpNvfp4ScaleZero;
    }
    if (value <= kWarpNvfp4ScaleMinFloat) {
        return kWarpNvfp4ScaleMinNonZero;
    }
    if (value >= kWarpNvfp4ScaleMaxFloat) {
        return kWarpNvfp4ScaleMax;
    }

    const auto bits = std::bit_cast<uint32_t>(value);
    // Min normal E4M3 is 2^-6 (0x3C800000 in IEEE-754 binary32).
    if (bits >= 0x3C800000U) {
        const uint32_t base = bits - (120U << 23U);
        const uint32_t rounded = (base + 0x7FFFFU + ((base >> 20U) & 1U)) >> 20U;
        return static_cast<uint8_t>(std::min<uint32_t>(rounded, kWarpNvfp4ScaleMax));
    }

    // Subnormal E4M3 range (2^-9, 2^-6): RNE onto step 2^-9.
    const uint32_t exp_f32 = bits >> 23U;
    const uint32_t sig = (1U << 23U) | (bits & 0x7FFFFFU);
    const uint32_t shift = 141U - exp_f32;
    const uint32_t q = sig >> shift;
    const uint32_t half = 1U << (shift - 1U);
    const uint32_t rem = sig & ((1U << shift) - 1U);
    const uint32_t rounded =
        q + static_cast<uint32_t>(rem > half || (rem == half && (q & 1U) != 0U));
    return static_cast<uint8_t>(rounded);
}

float ue4m3_to_f32(uint8_t code) noexcept {
    if (code == kWarpNvfp4ScaleZero) {
        return 0.0F;
    }
    if (code > kWarpNvfp4ScaleMax) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    const uint32_t exp = (static_cast<uint32_t>(code) >> 3U) & 0x0FU;
    const uint32_t mant = static_cast<uint32_t>(code) & 0x07U;
    if (exp == 0U) {
        return static_cast<float>(mant) * kWarpNvfp4ScaleMinFloat;
    }
    const uint32_t f32_bits = ((exp + 120U) << 23U) | (mant << 20U);
    return std::bit_cast<float>(f32_bits);
}

Result<std::vector<float>> dequantize_nvfp4_planes_rows(std::span<const uint8_t> codes,
                                                        std::span<const uint8_t> scales,
                                                        float global_scale, uint64_t n, uint64_t k,
                                                        uint64_t row_start, uint64_t row_count) {
    if (!std::isfinite(global_scale) || global_scale <= 0.0F) {
        return Result<std::vector<float>>::failure(
            "NVFP4_PLANES dequantize requires finite positive global_scale");
    }
    if (n == 0ULL || k == 0ULL || (k % kWarpNvfp4GroupSize) != 0ULL) {
        return Result<std::vector<float>>::failure(
            "NVFP4_PLANES dequantize requires positive N and K % 16 == 0");
    }
    if (row_start > n || row_count > n - row_start) {
        return Result<std::vector<float>>::failure("NVFP4_PLANES dequantize row slice out of "
                                                   "bounds");
    }

    const uint64_t expected_codes = warp_nvfp4_codes_bytes(n, k);
    const uint64_t expected_scales = warp_nvfp4_scale_bytes(n, k);
    uint64_t out_elems = 0ULL;
    if (expected_codes == 0ULL || expected_scales == 0ULL ||
        !checked_mul_u64(row_count, k, out_elems) ||
        out_elems > std::numeric_limits<size_t>::max()) {
        return Result<std::vector<float>>::failure("dimension overflow in NVFP4_PLANES dequantize");
    }
    if (codes.size() != expected_codes) {
        return Result<std::vector<float>>::failure("codes size mismatch for NVFP4_PLANES");
    }
    if (scales.size() != expected_scales) {
        return Result<std::vector<float>>::failure("scales size mismatch for NVFP4_PLANES");
    }

    const uint64_t half_k = k / 2ULL;
    const uint64_t k_groups = k / kWarpNvfp4GroupSize;
    constexpr uint64_t kBytesPerGroup = kWarpNvfp4GroupSize / 2ULL;
    const auto g_scale = static_cast<double>(global_scale);

    std::vector<float> out(static_cast<size_t>(out_elems));
    for (uint64_t r = 0; r < row_count; ++r) {
        const uint64_t row = row_start + r;
        const uint8_t* const codes_row = codes.data() + static_cast<size_t>(row * half_k);
        float* const dst_row = out.data() + static_cast<size_t>(r * k);

        for (uint64_t kg = 0; kg < k_groups; ++kg) {
            const uint8_t scale_byte = scales[warp_nvfp4_scale_index(row, kg, k)];
            if (scale_byte > kWarpNvfp4ScaleMax) {
                return Result<std::vector<float>>::failure(
                    std::format("NVFP4_PLANES illegal UE4M3 scale byte 0x{:02X} at row={} kg={}",
                                scale_byte, row, kg));
            }
            const double eff_scale = static_cast<double>(ue4m3_to_f32(scale_byte)) * g_scale;
            const uint8_t* const codes_grp = codes_row + static_cast<size_t>(kg * kBytesPerGroup);
            float* const dst_grp = dst_row + static_cast<size_t>(kg * kWarpNvfp4GroupSize);

            for (uint64_t b = 0; b < kBytesPerGroup; ++b) {
                const uint8_t packed = codes_grp[b];
                const uint8_t lo = packed & 0x0FU;
                const uint8_t hi = packed >> 4U;
                dst_grp[2U * b] =
                    static_cast<float>(static_cast<double>(kE2m1DecodeTable[lo]) * eff_scale);
                dst_grp[(2U * b) + 1U] =
                    static_cast<float>(static_cast<double>(kE2m1DecodeTable[hi]) * eff_scale);
            }
        }
    }

    return Result<std::vector<float>>::success(std::move(out));
}

Result<std::vector<float>> dequantize_nvfp4_planes(std::span<const uint8_t> codes,
                                                   std::span<const uint8_t> scales,
                                                   float global_scale, uint64_t n, uint64_t k) {
    return dequantize_nvfp4_planes_rows(codes, scales, global_scale, n, k, 0ULL, n);
}

} // namespace warp
