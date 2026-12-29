#include "warp/warp_format.hpp"

#include "format_internal.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <limits>
#include <span>
#include <string_view>
#include <thread>
#include <vector>

namespace warp {

namespace {

using detail::checked_mul_u64;

constexpr double kFp16MaxFinite = 65504.0;
constexpr uint32_t kL2RefineSteps = 2U;
constexpr uint64_t kRowsPerWorkChunk = 256ULL;

// Exact float64 representations of ple::kIq4NlLut[16] and the 15 adjacent midpoints.
constexpr std::array<double, 16U> kIq4NlLutF64 = {
    static_cast<double>(ple::kIq4NlLut[0]),  static_cast<double>(ple::kIq4NlLut[1]),
    static_cast<double>(ple::kIq4NlLut[2]),  static_cast<double>(ple::kIq4NlLut[3]),
    static_cast<double>(ple::kIq4NlLut[4]),  static_cast<double>(ple::kIq4NlLut[5]),
    static_cast<double>(ple::kIq4NlLut[6]),  static_cast<double>(ple::kIq4NlLut[7]),
    static_cast<double>(ple::kIq4NlLut[8]),  static_cast<double>(ple::kIq4NlLut[9]),
    static_cast<double>(ple::kIq4NlLut[10]), static_cast<double>(ple::kIq4NlLut[11]),
    static_cast<double>(ple::kIq4NlLut[12]), static_cast<double>(ple::kIq4NlLut[13]),
    static_cast<double>(ple::kIq4NlLut[14]), static_cast<double>(ple::kIq4NlLut[15]),
};

constexpr std::array<double, 15U> kIq4NlMidF64 = {
    0.5 * (kIq4NlLutF64[0] + kIq4NlLutF64[1]),   0.5 * (kIq4NlLutF64[1] + kIq4NlLutF64[2]),
    0.5 * (kIq4NlLutF64[2] + kIq4NlLutF64[3]),   0.5 * (kIq4NlLutF64[3] + kIq4NlLutF64[4]),
    0.5 * (kIq4NlLutF64[4] + kIq4NlLutF64[5]),   0.5 * (kIq4NlLutF64[5] + kIq4NlLutF64[6]),
    0.5 * (kIq4NlLutF64[6] + kIq4NlLutF64[7]),   0.5 * (kIq4NlLutF64[7] + kIq4NlLutF64[8]),
    0.5 * (kIq4NlLutF64[8] + kIq4NlLutF64[9]),   0.5 * (kIq4NlLutF64[9] + kIq4NlLutF64[10]),
    0.5 * (kIq4NlLutF64[10] + kIq4NlLutF64[11]), 0.5 * (kIq4NlLutF64[11] + kIq4NlLutF64[12]),
    0.5 * (kIq4NlLutF64[12] + kIq4NlLutF64[13]), 0.5 * (kIq4NlLutF64[13] + kIq4NlLutF64[14]),
    0.5 * (kIq4NlLutF64[14] + kIq4NlLutF64[15]),
};

// Exact 4-step branchless nearest-neighbor lookup matching best_index_int8(16, kIq4NlLut, x)
// with upper-index tie-breaking at exact midpoints.
[[nodiscard]] inline uint8_t best_index_iq4_nl(double x) noexcept {
    uint32_t idx = (x >= kIq4NlMidF64[7]) ? 8U : 0U;
    idx += (x >= kIq4NlMidF64[idx + 3U]) ? 4U : 0U;
    idx += (x >= kIq4NlMidF64[idx + 1U]) ? 2U : 0U;
    idx += (x >= kIq4NlMidF64[idx]) ? 1U : 0U;
    return static_cast<uint8_t>(idx);
}

template <DType SrcDType>
[[nodiscard]] bool decode_block_32(std::span<const std::byte> src, uint64_t elem_offset,
                                   std::array<double, ple::kPleBlockElems>& vals,
                                   double& max_signed_val) noexcept {
    double max_abs = 0.0;
    double signed_extreme = 0.0;

    if constexpr (SrcDType == DType::BF16) {
        constexpr size_t kElemBytes = 2U;
        std::array<uint16_t, ple::kPleBlockElems> raw{};
        const auto slice = src.subspan(static_cast<size_t>(elem_offset) * kElemBytes, sizeof(raw));
        std::memcpy(raw.data(), slice.data(), sizeof(raw));
        for (size_t j = 0U; j < ple::kPleBlockElems; ++j) {
            if ((raw[j] & 0x7F80U) == 0x7F80U) {
                return false;
            }
            const double v = bf16_to_f64(raw[j]);
            vals[j] = v;
            if (const double a = std::fabs(v); a > max_abs) {
                max_abs = a;
                signed_extreme = v;
            }
        }
    } else if constexpr (SrcDType == DType::F16) {
        constexpr size_t kElemBytes = 2U;
        std::array<uint16_t, ple::kPleBlockElems> raw{};
        const auto slice = src.subspan(static_cast<size_t>(elem_offset) * kElemBytes, sizeof(raw));
        std::memcpy(raw.data(), slice.data(), sizeof(raw));
        for (size_t j = 0U; j < ple::kPleBlockElems; ++j) {
            if ((raw[j] & 0x7C00U) == 0x7C00U) {
                return false;
            }
            const double v = f16_to_f64(raw[j]);
            vals[j] = v;
            if (const double a = std::fabs(v); a > max_abs) {
                max_abs = a;
                signed_extreme = v;
            }
        }
    } else {
        constexpr size_t kElemBytes = 4U;
        std::array<float, ple::kPleBlockElems> raw{};
        const auto slice = src.subspan(static_cast<size_t>(elem_offset) * kElemBytes, sizeof(raw));
        std::memcpy(raw.data(), slice.data(), sizeof(raw));
        for (size_t j = 0U; j < ple::kPleBlockElems; ++j) {
            if (!std::isfinite(raw[j])) {
                return false;
            }
            const auto v = static_cast<double>(raw[j]);
            vals[j] = v;
            if (const double a = std::fabs(v); a > max_abs) {
                max_abs = a;
                signed_extreme = v;
            }
        }
    }

    max_signed_val = signed_extreme;
    return true;
}

template <DType SrcDType>
[[nodiscard]] bool quantize_iq4_nl_block(std::span<const std::byte> src, uint64_t elem_offset,
                                         uint8_t* dst_block) noexcept {
    std::array<double, ple::kPleBlockElems> vals{};
    double max_val = 0.0;
    if (!decode_block_32<SrcDType>(src, elem_offset, vals, max_val)) {
        return false;
    }

    if (max_val == 0.0) {
        std::memset(dst_block, 0, ple::kPleBlockBytes);
        return true;
    }

    // Signed scale puts the dominant extreme directly onto kIq4NlLut[0] = -127, followed by
    // 2-step L2 scale refinement (Gate E2 winner).
    double scale = max_val / kIq4NlLutF64[0];
    for (uint32_t step = 0U; step < kL2RefineSteps; ++step) {
        if (scale == 0.0 || !std::isfinite(scale)) {
            break;
        }
        const double inv_scale = 1.0 / scale;
        const bool use_mul = std::isfinite(inv_scale) && inv_scale != 0.0;
        double sum_wg = 0.0;
        double sum_gg = 0.0;
        for (size_t j = 0U; j < ple::kPleBlockElems; ++j) {
            const double scaled = use_mul ? (vals[j] * inv_scale) : (vals[j] / scale);
            const double g = kIq4NlLutF64[best_index_iq4_nl(scaled)];
            sum_wg += vals[j] * g;
            sum_gg += g * g;
        }
        if (sum_gg == 0.0) {
            break;
        }
        scale = sum_wg / sum_gg;
    }

    const double clamped = std::clamp(scale, -kFp16MaxFinite, kFp16MaxFinite);
    const uint16_t d_f16 = f32_to_f16(static_cast<float>(clamped));
    if ((d_f16 & 0x7C00U) == 0x7C00U) {
        std::memset(dst_block, 0, ple::kPleBlockBytes);
        return true;
    }
    const double d_val = f16_to_f64(d_f16);
    if (d_val == 0.0 || !std::isfinite(d_val)) {
        std::memset(dst_block, 0, ple::kPleBlockBytes);
        return true;
    }

    const double inv_d = 1.0 / d_val;
    const bool use_mul = std::isfinite(inv_d) && inv_d != 0.0;

    dst_block[ple::kPleBlockScaleOffsetBytes] =
        static_cast<uint8_t>(static_cast<uint32_t>(d_f16) & 0xFFU);
    dst_block[ple::kPleBlockScaleOffsetBytes + 1U] =
        static_cast<uint8_t>((static_cast<uint32_t>(d_f16) >> 8U) & 0xFFU);

    uint8_t* const qs = dst_block + ple::kPleBlockNibblesOffsetBytes;
    for (size_t j = 0U; j < ple::kPleBlockHalfElems; ++j) {
        const double s_lo = use_mul ? (vals[j] * inv_d) : (vals[j] / d_val);
        const double s_hi = use_mul ? (vals[j + ple::kPleBlockHalfElems] * inv_d)
                                    : (vals[j + ple::kPleBlockHalfElems] / d_val);
        const uint8_t q_lo = best_index_iq4_nl(s_lo);
        const uint8_t q_hi = best_index_iq4_nl(s_hi);
        qs[j] = static_cast<uint8_t>(q_lo | static_cast<uint8_t>(q_hi << 4U));
    }
    return true;
}

template <DType SrcDType>
[[nodiscard]] bool run_iq4_nl_quantize(std::span<const std::byte> src, uint64_t row_count,
                                       uint64_t row_dim, uint8_t* dst, size_t active_threads) {
    const uint64_t blocks_per_row = row_dim / ple::kPleBlockElems;
    const uint64_t row_bytes = blocks_per_row * ple::kPleBlockBytes;
    const uint64_t num_chunks = (row_count + kRowsPerWorkChunk - 1ULL) / kRowsPerWorkChunk;

    std::atomic<uint64_t> next_chunk{0ULL};
    std::atomic<bool> failed{false};

    auto worker = [src, row_count, row_dim, blocks_per_row, row_bytes, num_chunks, dst, &next_chunk,
                   &failed] {
        while (!failed.load(std::memory_order_relaxed)) {
            const uint64_t chunk_idx = next_chunk.fetch_add(1ULL, std::memory_order_relaxed);
            if (chunk_idx >= num_chunks) {
                return;
            }
            const uint64_t r0 = chunk_idx * kRowsPerWorkChunk;
            const uint64_t r1 = std::min<uint64_t>(row_count, r0 + kRowsPerWorkChunk);
            for (uint64_t r = r0; r < r1; ++r) {
                const uint64_t row_elem = r * row_dim;
                uint8_t* const dst_row = dst + (r * row_bytes);
                for (uint64_t blk = 0ULL; blk < blocks_per_row; ++blk) {
                    if (!quantize_iq4_nl_block<SrcDType>(src,
                                                         row_elem + (blk * ple::kPleBlockElems),
                                                         dst_row + (blk * ple::kPleBlockBytes))) {
                        failed.store(true, std::memory_order_relaxed);
                        return;
                    }
                }
            }
        }
    };

    if (active_threads <= 1U) {
        worker();
    } else {
        std::vector<std::jthread> pool;
        pool.reserve(active_threads - 1U);
        for (size_t i = 1U; i < active_threads; ++i) {
            pool.emplace_back(worker);
        }
        worker();
    }
    return !failed.load(std::memory_order_relaxed);
}

} // namespace

Result<bool> quantize_iq4_nl_rows(std::span<const std::byte> src_bytes, DType src_dtype,
                                  uint64_t row_count, uint64_t row_dim,
                                  std::span<uint8_t> dst_bytes, size_t num_threads) {
    if (src_dtype != DType::BF16 && src_dtype != DType::F16 && src_dtype != DType::F32) {
        return Result<bool>::failure("IQ4_NL_ROW quantization requires BF16, F16, or F32 input");
    }
    const uint64_t row_bytes = iq4_nl_row_bytes(row_dim);
    if (row_count == 0ULL || row_bytes == 0ULL) {
        return Result<bool>::failure(
            "IQ4_NL_ROW quantization requires positive row_count and row_dim % 32 == 0");
    }

    uint64_t total_elems = 0ULL;
    uint64_t expected_src_bytes = 0ULL;
    uint64_t expected_dst_bytes = 0ULL;
    if (!checked_mul_u64(row_count, row_dim, total_elems) ||
        !checked_mul_u64(total_elems, static_cast<uint64_t>(dtype_size(src_dtype)),
                         expected_src_bytes) ||
        !checked_mul_u64(row_count, row_bytes, expected_dst_bytes)) {
        return Result<bool>::failure("dimension overflow in IQ4_NL_ROW quantization");
    }
    if (src_bytes.size() != expected_src_bytes) {
        return Result<bool>::failure("source buffer byte size mismatch for IQ4_NL_ROW");
    }
    if (dst_bytes.size() != expected_dst_bytes) {
        return Result<bool>::failure("destination buffer byte size mismatch for IQ4_NL_ROW");
    }

    const size_t hw = std::max<size_t>(1U, std::thread::hardware_concurrency());
    const size_t max_threads = std::max<size_t>(hw, 64U);
    const size_t requested = (num_threads == 0U) ? hw : std::min<size_t>(num_threads, max_threads);
    const uint64_t num_chunks = (row_count + kRowsPerWorkChunk - 1ULL) / kRowsPerWorkChunk;
    const auto active_threads =
        static_cast<size_t>(std::min<uint64_t>(requested, std::max<uint64_t>(1ULL, num_chunks)));

    bool ok = false;
    if (src_dtype == DType::BF16) {
        ok = run_iq4_nl_quantize<DType::BF16>(src_bytes, row_count, row_dim, dst_bytes.data(),
                                              active_threads);
    } else if (src_dtype == DType::F16) {
        ok = run_iq4_nl_quantize<DType::F16>(src_bytes, row_count, row_dim, dst_bytes.data(),
                                             active_threads);
    } else {
        ok = run_iq4_nl_quantize<DType::F32>(src_bytes, row_count, row_dim, dst_bytes.data(),
                                             active_threads);
    }

    if (!ok) {
        return Result<bool>::failure(
            "non-finite weight (NaN or Inf) encountered during IQ4_NL_ROW quantization");
    }
    return Result<bool>::success(true);
}

Result<std::vector<float>> dequantize_iq4_nl_rows(std::span<const uint8_t> packed,
                                                  uint64_t row_count, uint64_t row_dim) {
    const uint64_t row_bytes = iq4_nl_row_bytes(row_dim);
    if (row_count == 0ULL || row_bytes == 0ULL) {
        return Result<std::vector<float>>::failure(
            "IQ4_NL_ROW dequantization requires positive row_count and row_dim % 32 == 0");
    }

    uint64_t expected_packed = 0ULL;
    uint64_t total_elems = 0ULL;
    if (!checked_mul_u64(row_count, row_bytes, expected_packed) ||
        !checked_mul_u64(row_count, row_dim, total_elems) ||
        total_elems > std::numeric_limits<size_t>::max()) {
        return Result<std::vector<float>>::failure("dimension overflow in IQ4_NL_ROW dequantize");
    }
    if (packed.size() != expected_packed) {
        return Result<std::vector<float>>::failure(
            "packed buffer byte size mismatch for IQ4_NL_ROW dequantize");
    }

    const uint64_t blocks_per_row = row_dim / ple::kPleBlockElems;
    std::vector<float> out(static_cast<size_t>(total_elems));

    for (uint64_t r = 0ULL; r < row_count; ++r) {
        const uint8_t* const src_row = packed.data() + (r * row_bytes);
        float* const dst_row = out.data() + (r * row_dim);

        for (uint64_t blk = 0ULL; blk < blocks_per_row; ++blk) {
            const uint8_t* const blk_ptr = src_row + (blk * ple::kPleBlockBytes);
            const auto raw_scale = static_cast<uint16_t>(
                static_cast<uint16_t>(blk_ptr[ple::kPleBlockScaleOffsetBytes]) |
                static_cast<uint16_t>(
                    static_cast<uint16_t>(blk_ptr[ple::kPleBlockScaleOffsetBytes + 1U]) << 8U));
            if ((raw_scale & 0x7C00U) == 0x7C00U) {
                return Result<std::vector<float>>::failure(
                    std::format("non-finite IQ4_NL_ROW FP16 scale 0x{:04X} at row {}, block {}",
                                raw_scale, r, blk));
            }
            const float d = f16_to_f32(raw_scale);
            const uint8_t* const qs = blk_ptr + ple::kPleBlockNibblesOffsetBytes;
            float* const dst_blk = dst_row + (blk * ple::kPleBlockElems);
            for (size_t j = 0U; j < ple::kPleBlockHalfElems; ++j) {
                const uint32_t q = qs[j];
                dst_blk[j] = d * static_cast<float>(ple::kIq4NlLut[q & 0x0FU]);
                dst_blk[j + ple::kPleBlockHalfElems] =
                    d * static_cast<float>(ple::kIq4NlLut[(q >> 4U) & 0x0FU]);
            }
        }
    }
    return Result<std::vector<float>>::success(std::move(out));
}

} // namespace warp
