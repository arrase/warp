#pragma once

#include "format_internal.hpp"
#include "warp/result.hpp"

#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <string_view>

namespace warp::detail {

struct DequantSliceSpec {
    std::string_view codec_name;
    uint64_t n = 0ULL;
    uint64_t k = 0ULL;
    uint64_t row_start = 0ULL;
    uint64_t row_count = 0ULL;
    size_t codes_size = 0U;
    size_t scales_size = 0U;
    uint64_t expected_codes = 0ULL;
    uint64_t expected_scales = 0ULL;
};

[[nodiscard]] inline Result<size_t> validate_quant_dequant_slice(const DequantSliceSpec& spec) {
    if (spec.row_start > spec.n || spec.row_count > spec.n - spec.row_start) {
        return Result<size_t>::failure(
            std::format("{} dequantize row slice out of bounds", spec.codec_name));
    }
    uint64_t out_elems = 0ULL;
    if (spec.expected_codes == 0ULL || spec.expected_scales == 0ULL ||
        !checked_mul_u64(spec.row_count, spec.k, out_elems) ||
        out_elems > std::numeric_limits<size_t>::max()) {
        return Result<size_t>::failure(
            std::format("dimension overflow in {} dequantize", spec.codec_name));
    }
    if (spec.codes_size != spec.expected_codes) {
        return Result<size_t>::failure(std::format("codes size mismatch for {}", spec.codec_name));
    }
    if (spec.scales_size != spec.expected_scales) {
        return Result<size_t>::failure(std::format("scales size mismatch for {}", spec.codec_name));
    }
    return Result<size_t>::success(static_cast<size_t>(out_elems));
}

} // namespace warp::detail
