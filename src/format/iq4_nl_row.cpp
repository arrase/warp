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
#include <functional>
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
[[nodiscard]] inline uint32_t best_index_iq4_nl(double x) noexcept {
    uint32_t idx = (x >= kIq4NlMidF64[7]) ? 8U : 0U;
    idx += (x >= kIq4NlMidF64[idx + 3U]) ? 4U : 0U;
    idx += (x >= kIq4NlMidF64[idx + 1U]) ? 2U : 0U;
    idx += (x >= kIq4NlMidF64[idx]) ? 1U : 0U;
    return idx;
}

template <DType SrcDType> struct RawElemType {
    using type = float;
};

template <> struct RawElemType<DType::BF16> {
    using type = uint16_t;
};

template <> struct RawElemType<DType::F16> {
    using type = uint16_t;
};

template <DType SrcDType>
[[nodiscard]] inline bool decode_elem(typename RawElemType<SrcDType>::type raw,
                                      double& out) noexcept {
    if constexpr (SrcDType == DType::BF16) {
        if ((raw & 0x7F80U) == 0x7F80U) {
            return false;
        }
        out = bf16_to_f64(raw);
        return true;
    } else if constexpr (SrcDType == DType::F16) {
        if ((raw & 0x7C00U) == 0x7C00U) {
            return false;
        }
        out = f16_to_f64(raw);
        return true;
    } else {
        if (!std::isfinite(raw)) {
            return false;
        }
        out = static_cast<double>(raw);
        return true;
    }
}

template <DType SrcDType>
[[nodiscard]] bool decode_block_32(std::span<const std::byte> src, uint64_t elem_offset,
                                   std::array<double, ple::kPleBlockElems>& vals,
                                   double& max_signed_val) noexcept {
    using RawT = RawElemType<SrcDType>::type;
    std::array<RawT, ple::kPleBlockElems> raw{};
    const auto slice = src.subspan(static_cast<size_t>(elem_offset) * sizeof(RawT), sizeof(raw));
    std::memcpy(raw.data(), slice.data(), sizeof(raw));

    double max_abs = 0.0;
    double signed_extreme = 0.0;
    for (size_t j = 0U; j < ple::kPleBlockElems; ++j) {
        double v = 0.0;
        if (!decode_elem<SrcDType>(raw[j], v)) {
            return false;
        }
        vals[j] = v;
        if (const double a = std::fabs(v); a > max_abs) {
            max_abs = a;
            signed_extreme = v;
        }
    }

    max_signed_val = signed_extreme;
    return true;
}

[[nodiscard]] bool refine_iq4_nl_scale_step(const std::array<double, ple::kPleBlockElems>& vals,
                                            double& scale) noexcept {
    if (scale == 0.0 || !std::isfinite(scale)) {
        return false;
    }
    const double inv_scale = 1.0 / scale;
    const bool use_mul = std::isfinite(inv_scale) && inv_scale != 0.0;
    double sum_wg = 0.0;
    double sum_gg = 0.0;
    for (const double v : vals) {
        const double scaled = use_mul ? (v * inv_scale) : (v / scale);
        const double g = kIq4NlLutF64[best_index_iq4_nl(scaled)];
        sum_wg += v * g;
        sum_gg += g * g;
    }
    if (sum_gg == 0.0) {
        return false;
    }
    scale = sum_wg / sum_gg;
    return true;
}

template <DType SrcDType>
[[nodiscard]] bool quantize_iq4_nl_block(std::span<const std::byte> src, uint64_t elem_offset,
                                         std::span<std::byte> dst_block) noexcept {
    std::array<double, ple::kPleBlockElems> vals{};
    double max_val = 0.0;
    if (!decode_block_32<SrcDType>(src, elem_offset, vals, max_val)) {
        return false;
    }

    if (max_val == 0.0) {
        std::ranges::fill(dst_block, std::byte{0});
        return true;
    }

    // Signed scale puts the dominant extreme directly onto kIq4NlLut[0] = -127, followed by
    // 2-step L2 scale refinement (Gate E2 winner).
    double scale = max_val / kIq4NlLutF64[0];
    for (uint32_t step = 0U; step < kL2RefineSteps; ++step) {
        if (!refine_iq4_nl_scale_step(vals, scale)) {
            break;
        }
    }

    const double clamped = std::clamp(scale, -kFp16MaxFinite, kFp16MaxFinite);
    const uint16_t d_f16 = f32_to_f16(static_cast<float>(clamped));
    if ((d_f16 & 0x7C00U) == 0x7C00U) {
        std::ranges::fill(dst_block, std::byte{0});
        return true;
    }
    const double d_val = f16_to_f64(d_f16);
    if (d_val == 0.0 || !std::isfinite(d_val)) {
        std::ranges::fill(dst_block, std::byte{0});
        return true;
    }

    const double inv_d = 1.0 / d_val;
    const bool use_mul = std::isfinite(inv_d) && inv_d != 0.0;

    dst_block[ple::kPleBlockScaleOffsetBytes] =
        static_cast<std::byte>(static_cast<uint32_t>(d_f16) & 0xFFU);
    dst_block[ple::kPleBlockScaleOffsetBytes + 1U] =
        static_cast<std::byte>((static_cast<uint32_t>(d_f16) >> 8U) & 0xFFU);

    const auto qs = dst_block.subspan(ple::kPleBlockNibblesOffsetBytes, ple::kPleBlockHalfElems);
    for (size_t j = 0U; j < ple::kPleBlockHalfElems; ++j) {
        const double s_lo = use_mul ? (vals[j] * inv_d) : (vals[j] / d_val);
        const double s_hi = use_mul ? (vals[j + ple::kPleBlockHalfElems] * inv_d)
                                    : (vals[j + ple::kPleBlockHalfElems] / d_val);
        const auto q_lo = static_cast<std::byte>(best_index_iq4_nl(s_lo));
        const auto q_hi = static_cast<std::byte>(best_index_iq4_nl(s_hi));
        qs[j] = q_lo | (q_hi << 4U);
    }
    return true;
}

struct Iq4NlWorkState {
    std::span<const std::byte> src;
    std::span<std::byte> dst;
    uint64_t row_count = 0ULL;
    uint64_t row_dim = 0ULL;
    uint64_t blocks_per_row = 0ULL;
    uint64_t row_bytes = 0ULL;
    uint64_t num_chunks = 0ULL;
    std::atomic<uint64_t> next_chunk{0ULL};
    std::atomic<bool> failed{false};
};

template <DType SrcDType>
[[nodiscard]] bool quantize_iq4_nl_row(const Iq4NlWorkState& state, uint64_t row_idx) noexcept {
    const uint64_t row_elem = row_idx * state.row_dim;
    const auto dst_row = state.dst.subspan(static_cast<size_t>(row_idx * state.row_bytes),
                                           static_cast<size_t>(state.row_bytes));
    for (uint64_t blk = 0ULL; blk < state.blocks_per_row; ++blk) {
        if (!quantize_iq4_nl_block<SrcDType>(
                state.src, row_elem + (blk * ple::kPleBlockElems),
                dst_row.subspan(static_cast<size_t>(blk * ple::kPleBlockBytes),
                                ple::kPleBlockBytes))) {
            return false;
        }
    }
    return true;
}

template <DType SrcDType> void run_iq4_nl_worker(Iq4NlWorkState& state) noexcept {
    while (!state.failed.load()) {
        const uint64_t chunk_idx = state.next_chunk.fetch_add(1ULL);
        if (chunk_idx >= state.num_chunks) {
            return;
        }
        const uint64_t r0 = chunk_idx * kRowsPerWorkChunk;
        const uint64_t r1 = std::min<uint64_t>(state.row_count, r0 + kRowsPerWorkChunk);
        for (uint64_t r = r0; r < r1; ++r) {
            if (!quantize_iq4_nl_row<SrcDType>(state, r)) {
                state.failed.store(true);
                return;
            }
        }
    }
}

template <DType SrcDType>
[[nodiscard]] bool run_iq4_nl_quantize(std::span<const std::byte> src, uint64_t row_count,
                                       uint64_t row_dim, std::span<std::byte> dst,
                                       size_t active_threads) {
    const uint64_t blocks_per_row = row_dim / ple::kPleBlockElems;
    Iq4NlWorkState state;
    state.src = src;
    state.dst = dst;
    state.row_count = row_count;
    state.row_dim = row_dim;
    state.blocks_per_row = blocks_per_row;
    state.row_bytes = blocks_per_row * ple::kPleBlockBytes;
    state.num_chunks = (row_count + kRowsPerWorkChunk - 1ULL) / kRowsPerWorkChunk;

    if (active_threads <= 1U) {
        run_iq4_nl_worker<SrcDType>(state);
    } else {
        std::vector<std::jthread> pool;
        pool.reserve(active_threads - 1U);
        for (size_t i = 1U; i < active_threads; ++i) {
            pool.emplace_back(run_iq4_nl_worker<SrcDType>, std::ref(state));
        }
        run_iq4_nl_worker<SrcDType>(state);
    }
    return !state.failed.load();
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

    const auto dst_span = std::as_writable_bytes(dst_bytes);
    bool ok = false;
    if (src_dtype == DType::BF16) {
        ok = run_iq4_nl_quantize<DType::BF16>(src_bytes, row_count, row_dim, dst_span,
                                              active_threads);
    } else if (src_dtype == DType::F16) {
        ok = run_iq4_nl_quantize<DType::F16>(src_bytes, row_count, row_dim, dst_span,
                                             active_threads);
    } else {
        ok = run_iq4_nl_quantize<DType::F32>(src_bytes, row_count, row_dim, dst_span,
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
