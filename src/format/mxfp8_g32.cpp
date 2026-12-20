#include "warp/warp_format.hpp"

#include "format_internal.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>

namespace warp {

namespace {

using detail::checked_add_u64;
using detail::checked_mul_u64;
using detail::checked_round_up_u64;

inline constexpr uint64_t kMxfp8ScaleTileBytes = kWarpMxfp8ScaleTileRows * kWarpMxfp8ScaleTileCols;
inline constexpr uint64_t kMxfp8ScaleSubRows = 32ULL;
inline constexpr uint64_t kMxfp8ScaleRowStride = 16ULL;

[[nodiscard]] constexpr uint64_t mxfp8_in_tile_offset(uint64_t row, uint64_t k_group) noexcept {
    const uint64_t in_tile_row = row % kWarpMxfp8ScaleTileRows;
    return ((in_tile_row % kMxfp8ScaleSubRows) * kMxfp8ScaleRowStride) +
           ((in_tile_row / kMxfp8ScaleSubRows) * kWarpMxfp8ScaleTileCols) +
           (k_group % kWarpMxfp8ScaleTileCols);
}

// Matches src/kernels/act_mxfp8_g32.cu compute_mxfp8_scale_ue8m0 bit-for-bit.
[[nodiscard]] uint8_t compute_mxfp8_scale_ue8m0(float amax) noexcept {
    if (amax == 0.0F) {
        return kWarpMxfp8ScaleUnit;
    }
    const auto u = std::bit_cast<uint32_t>(amax);
    const uint32_t exp_bits = (u >> 23U) & 0xFFU;
    if (exp_bits == 0U) {
        return 0U;
    }
    const uint32_t mant = u & 0x7FFFFFU;
    const int32_t exp_unbiased = static_cast<int32_t>(exp_bits) - 127;
    const int32_t e = (mant <= 0x600000U) ? (exp_unbiased - 8) : (exp_unbiased - 7);
    const int32_t biased = std::clamp(e + 127, 0, 254);
    return static_cast<uint8_t>(biased);
}

// Matches PTX cvt.rn.satfinite.e4m3x2.f32 bit-for-bit across all finite FP32 inputs.
[[nodiscard]] std::byte f32_to_e4m3_rn_satfinite(float value) noexcept {
    const auto bits = std::bit_cast<uint32_t>(value);
    const auto sign = static_cast<std::byte>((bits >> 24U) & 0x80U);
    const uint32_t abs_bits = bits & 0x7FFFFFFFU;
    if (abs_bits >= 0x43E00000U) {
        return sign | std::byte{0x7EU};
    }
    if (abs_bits >= 0x3C800000U) {
        const uint32_t base = abs_bits - (120U << 23U);
        const uint32_t rounded = (base + 0x7FFFFU + ((base >> 20U) & 1U)) >> 20U;
        return sign | static_cast<std::byte>(rounded);
    }
    if (abs_bits <= 0x3A800000U) {
        return sign;
    }
    const uint32_t exp_f32 = abs_bits >> 23U;
    const uint32_t sig = (1U << 23U) | (abs_bits & 0x7FFFFFU);
    const uint32_t shift = 141U - exp_f32;
    const uint32_t q = sig >> shift;
    const uint32_t half = 1U << (shift - 1U);
    const uint32_t rem = sig & ((1U << shift) - 1U);
    const uint32_t rounded =
        q + static_cast<uint32_t>(rem > half || (rem == half && (q & 1U) != 0U));
    return sign | static_cast<std::byte>(rounded);
}

[[nodiscard]] bool quantize_mxfp8_group(const uint16_t* src_grp, uint8_t* codes_grp,
                                        uint8_t& out_scale) noexcept {
    std::array<float, kWarpMxfp8GroupSize> vals{};
    float amax = 0.0F;
    for (size_t j = 0; j < kWarpMxfp8GroupSize; ++j) {
        const uint16_t raw = src_grp[j];
        if ((raw & 0x7F80U) == 0x7F80U) {
            return false;
        }
        const float v = bf16_to_f32(raw);
        vals[j] = v;
        amax = std::max(amax, std::fabs(v));
    }

    const uint8_t scale = compute_mxfp8_scale_ue8m0(amax);
    out_scale = scale;
    if (amax == 0.0F) {
        std::memset(codes_grp, 0, kWarpMxfp8GroupSize);
        return true;
    }

    const auto inv_scale = std::bit_cast<float>((254U - static_cast<uint32_t>(scale)) << 23U);
    for (size_t j = 0; j < kWarpMxfp8GroupSize; ++j) {
        codes_grp[j] = std::to_integer<uint8_t>(f32_to_e4m3_rn_satfinite(vals[j] * inv_scale));
    }
    return true;
}

} // namespace

uint64_t warp_mxfp8_scale_bytes(uint64_t rows, uint64_t cols) noexcept {
    if (rows == 0ULL || cols == 0ULL || (cols % kWarpMxfp8GroupSize) != 0ULL) {
        return 0ULL;
    }
    uint64_t padded_rows = 0ULL;
    uint64_t padded_k_groups = 0ULL;
    uint64_t total = 0ULL;
    if (!checked_round_up_u64(rows, kWarpMxfp8ScaleTileRows, padded_rows) ||
        !checked_round_up_u64(cols / kWarpMxfp8GroupSize, kWarpMxfp8ScaleTileCols,
                              padded_k_groups) ||
        !checked_mul_u64(padded_rows, padded_k_groups, total)) {
        return 0ULL;
    }
    return total;
}

size_t warp_mxfp8_scale_index(uint64_t row, uint64_t k_group, uint64_t cols) noexcept {
    if (cols < kWarpMxfp8GroupSize || (cols % kWarpMxfp8GroupSize) != 0ULL) {
        return 0U;
    }
    uint64_t padded_k_groups = 0ULL;
    if (!checked_round_up_u64(cols / kWarpMxfp8GroupSize, kWarpMxfp8ScaleTileCols,
                              padded_k_groups)) {
        return 0U;
    }
    const uint64_t k_tiles = padded_k_groups / kWarpMxfp8ScaleTileCols;
    uint64_t row_tile_base = 0ULL;
    uint64_t tile_idx = 0ULL;
    uint64_t tile_byte_base = 0ULL;
    uint64_t total = 0ULL;
    if (!checked_mul_u64(row / kWarpMxfp8ScaleTileRows, k_tiles, row_tile_base) ||
        !checked_add_u64(row_tile_base, k_group / kWarpMxfp8ScaleTileCols, tile_idx) ||
        !checked_mul_u64(tile_idx, kMxfp8ScaleTileBytes, tile_byte_base) ||
        !checked_add_u64(tile_byte_base, mxfp8_in_tile_offset(row, k_group), total) ||
        total > std::numeric_limits<size_t>::max()) {
        return 0U;
    }
    return static_cast<size_t>(total);
}

bool quantize_mxfp8_g32_bf16_row_range(std::span<const uint16_t> bf16_rows, uint64_t total_rows,
                                       uint64_t cols, uint64_t row_begin, uint64_t row_end,
                                       std::span<uint8_t> codes_e4m3_out,
                                       std::span<uint8_t> scales_ue8m0_out) noexcept {
    if (total_rows == 0ULL || cols == 0ULL || (cols % kWarpMxfp8GroupSize) != 0ULL ||
        row_begin >= row_end || row_end > total_rows ||
        (row_begin % kWarpMxfp8ScaleTileRows) != 0ULL ||
        (row_end != total_rows && (row_end % kWarpMxfp8ScaleTileRows) != 0ULL)) {
        return false;
    }

    const uint64_t chunk_rows = row_end - row_begin;
    if (uint64_t expected_elems = 0ULL; !checked_mul_u64(chunk_rows, cols, expected_elems) ||
                                        bf16_rows.size() != expected_elems ||
                                        codes_e4m3_out.size() != expected_elems) {
        return false;
    }

    const uint64_t total_scale_bytes = warp_mxfp8_scale_bytes(total_rows, cols);
    const uint64_t chunk_scale_bytes = warp_mxfp8_scale_bytes(chunk_rows, cols);
    if (total_scale_bytes == 0ULL || chunk_scale_bytes == 0ULL ||
        scales_ue8m0_out.size() != total_scale_bytes) {
        return false;
    }

    const uint64_t k_groups = cols / kWarpMxfp8GroupSize;
    uint64_t padded_k_groups = 0ULL;
    if (!checked_round_up_u64(k_groups, kWarpMxfp8ScaleTileCols, padded_k_groups)) {
        return false;
    }
    const uint64_t tile_bytes = (padded_k_groups / kWarpMxfp8ScaleTileCols) * kMxfp8ScaleTileBytes;
    const uint64_t scales_byte_offset = (row_begin / kWarpMxfp8ScaleTileRows) * tile_bytes;
    if (scales_byte_offset > total_scale_bytes ||
        chunk_scale_bytes > total_scale_bytes - scales_byte_offset) {
        return false;
    }

    const std::span<uint8_t> scales_slice = scales_ue8m0_out.subspan(
        static_cast<size_t>(scales_byte_offset), static_cast<size_t>(chunk_scale_bytes));
    std::memset(scales_slice.data(), kWarpMxfp8ScaleUnit, scales_slice.size());

    for (uint64_t r = 0; r < chunk_rows; ++r) {
        const uint16_t* const src_row = bf16_rows.data() + static_cast<size_t>(r * cols);
        uint8_t* const codes_row = codes_e4m3_out.data() + static_cast<size_t>(r * cols);
        for (uint64_t kg = 0; kg < k_groups; ++kg) {
            uint8_t scale = kWarpMxfp8ScaleUnit;
            if (!quantize_mxfp8_group(src_row + static_cast<size_t>(kg * kWarpMxfp8GroupSize),
                                      codes_row + static_cast<size_t>(kg * kWarpMxfp8GroupSize),
                                      scale)) {
                return false;
            }
            scales_slice[warp_mxfp8_scale_index(r, kg, cols)] = scale;
        }
    }
    return true;
}

bool quantize_mxfp8_g32_bf16_rows(std::span<const uint16_t> bf16_rows, uint64_t rows, uint64_t cols,
                                  std::span<uint8_t> codes_e4m3_out,
                                  std::span<uint8_t> scales_ue8m0_out) noexcept {
    return quantize_mxfp8_g32_bf16_row_range(bf16_rows, rows, cols, 0ULL, rows, codes_e4m3_out,
                                             scales_ue8m0_out);
}

} // namespace warp
