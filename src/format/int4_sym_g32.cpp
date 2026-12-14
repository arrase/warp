#include "warpinfer/warp_format.hpp"

#include "format_internal.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <thread>

namespace warpinfer {

namespace {

using detail::checked_mul_u64;

// Below this threshold, 1.0F / d0 risks overflow or subnormal precision loss -> use double path.
constexpr float kFastFloatScaleFloor = 1e-30F;
// Bit-exact with std::lround(clamp(x, -8, 7)) across all finite float32 values on [-8, 7].
constexpr float kHalfMinusUlpF32 = 0.49999997F;

template <DType SrcDType>
inline bool decode_group_32(const std::byte* src, uint64_t group_elem,
                            std::array<float, kWarpInt4GroupSize>& w) noexcept {
    uint32_t nonfinite = 0U;
    if constexpr (SrcDType == DType::BF16) {
        std::array<uint16_t, kWarpInt4GroupSize> raw{};
        std::memcpy(raw.data(), src + (group_elem * 2ULL), sizeof(raw));
        for (uint64_t j = 0; j < kWarpInt4GroupSize; ++j) {
            nonfinite |= static_cast<uint32_t>((raw[j] & 0x7F80U) == 0x7F80U);
            w[j] = bf16_to_f32(raw[j]);
        }
    } else if constexpr (SrcDType == DType::F32) {
        std::array<uint32_t, kWarpInt4GroupSize> raw{};
        std::memcpy(raw.data(), src + (group_elem * 4ULL), sizeof(raw));
        for (uint64_t j = 0; j < kWarpInt4GroupSize; ++j) {
            nonfinite |= static_cast<uint32_t>((raw[j] & 0x7F800000U) == 0x7F800000U);
            w[j] = std::bit_cast<float>(raw[j]);
        }
    } else {
        std::array<uint16_t, kWarpInt4GroupSize> raw{};
        std::memcpy(raw.data(), src + (group_elem * 2ULL), sizeof(raw));
        for (uint64_t j = 0; j < kWarpInt4GroupSize; ++j) {
            nonfinite |= static_cast<uint32_t>((raw[j] & 0x7C00U) == 0x7C00U);
            w[j] = f16_to_f32(raw[j]);
        }
    }
    return nonfinite == 0U;
}

template <DType SrcDType>
bool quantize_row_tile(const std::byte* src, uint64_t tile_idx, uint64_t k, uint8_t* codes_out,
                       uint16_t* scales_out) noexcept {
    const uint64_t row_base = tile_idx * kWarpInt4ScaleTileN;
    const uint64_t k_groups = k / kWarpInt4GroupSize;
    const uint64_t half_k = k / 2ULL;
    uint16_t* const tile_scales = scales_out + (tile_idx * k_groups * kWarpInt4ScaleTileN);

    std::array<float, kWarpInt4GroupSize> w{};
    std::array<int, kWarpInt4GroupSize> q{};

    for (uint64_t r_local = 0; r_local < kWarpInt4ScaleTileN; ++r_local) {
        const uint64_t row = row_base + r_local;
        const uint64_t src_row_elem = row * k;
        uint8_t* const codes_row = codes_out + (row * half_k);

        for (uint64_t kb = 0; kb < k_groups; ++kb) {
            const uint64_t group_elem = src_row_elem + (kb * kWarpInt4GroupSize);
            if (!decode_group_32<SrcDType>(src, group_elem, w)) {
                return false;
            }

            float w_min = w[0];
            float w_max = w[0];
            for (uint64_t j = 1; j < kWarpInt4GroupSize; ++j) {
                w_min = std::min(w_min, w[j]);
                w_max = std::max(w_max, w[j]);
            }

            const float d0_f32 = std::max(-w_min / 8.0F, w_max / 7.0F);
            uint16_t scale_bf16 = 0U;
            uint8_t* const codes_grp = codes_row + (kb * 16ULL);

            if (d0_f32 <= 0.0F) {
                std::memset(codes_grp, 0x88, 16U);
            } else if (d0_f32 >= kFastFloatScaleFloor) {
                const float inv_d0 = 1.0F / d0_f32;
                double sum_wq = 0.0;
                int sum_qq = 0;

                for (uint64_t j = 0; j < kWarpInt4GroupSize; ++j) {
                    const float xc = std::clamp(w[j] * inv_d0, -8.0F, 7.0F);
                    const float bias = (xc >= 0.0F) ? kHalfMinusUlpF32 : -kHalfMinusUlpF32;
                    const int qi = static_cast<int>(xc + bias);
                    q[j] = qi;
                    sum_wq += static_cast<double>(w[j]) * static_cast<double>(qi);
                    sum_qq += qi * qi;
                }

                const float d_ls = (sum_qq > 0)
                                       ? static_cast<float>(sum_wq / static_cast<double>(sum_qq))
                                       : d0_f32;
                scale_bf16 = f32_to_bf16(d_ls);

                for (uint64_t b = 0; b < 16U; ++b) {
                    const auto lo = static_cast<uint32_t>(q[2U * b] + 8);
                    const auto hi = static_cast<uint32_t>(q[(2U * b) + 1U] + 8);
                    codes_grp[b] = static_cast<uint8_t>(lo | (hi << 4U));
                }
            } else {
                // Tiny normal/subnormal weights: compute inv_d0 in double so 1/d0 never overflows.
                const double d0 =
                    std::max(-static_cast<double>(w_min) / 8.0, static_cast<double>(w_max) / 7.0);
                const double inv_d0 = 1.0 / d0;
                double sum_wq = 0.0;
                int sum_qq = 0;

                for (uint64_t j = 0; j < kWarpInt4GroupSize; ++j) {
                    const long rounded = std::lround(static_cast<double>(w[j]) * inv_d0);
                    const int qi = static_cast<int>(std::clamp<long>(rounded, -8L, 7L));
                    q[j] = qi;
                    sum_wq += static_cast<double>(w[j]) * static_cast<double>(qi);
                    sum_qq += qi * qi;
                }

                const double d_ls = (sum_qq > 0) ? (sum_wq / static_cast<double>(sum_qq)) : d0;
                scale_bf16 = f32_to_bf16(static_cast<float>(d_ls));

                for (uint64_t b = 0; b < 16U; ++b) {
                    const auto lo = static_cast<uint32_t>(q[2U * b] + 8);
                    const auto hi = static_cast<uint32_t>(q[(2U * b) + 1U] + 8);
                    codes_grp[b] = static_cast<uint8_t>(lo | (hi << 4U));
                }
            }

            tile_scales[(kb * kWarpInt4ScaleTileN) + r_local] = scale_bf16;
        }
    }

    return true;
}

template <DType SrcDType>
bool run_quantize_tiles(const std::byte* src, uint64_t num_tiles, uint64_t k, uint8_t* codes_out,
                        uint16_t* scales_out, size_t active_threads) {
    std::atomic<uint64_t> next_tile{0};
    std::atomic<bool> saw_non_finite{false};

    auto worker = [&] {
        for (;;) {
            if (saw_non_finite.load(std::memory_order_relaxed)) {
                return;
            }
            const uint64_t tile = next_tile.fetch_add(1ULL, std::memory_order_relaxed);
            if (tile >= num_tiles) {
                return;
            }
            if (!quantize_row_tile<SrcDType>(src, tile, k, codes_out, scales_out)) {
                saw_non_finite.store(true, std::memory_order_relaxed);
                return;
            }
        }
    };

    if (active_threads <= 1U) {
        worker();
    } else {
        std::vector<std::jthread> pool;
        pool.reserve(active_threads - 1U);
        for (size_t i = 1; i < active_threads; ++i) {
            pool.emplace_back(worker);
        }
        worker();
    }

    return !saw_non_finite.load(std::memory_order_relaxed);
}

} // namespace

Result<bool> quantize_qat_int4_sym_g32(std::span<const std::byte> src_bytes, DType src_dtype,
                                       uint64_t n, uint64_t k, std::span<uint8_t> codes_out,
                                       std::span<uint16_t> scales_out, size_t num_threads) {
    if (src_dtype != DType::BF16 && src_dtype != DType::F32 && src_dtype != DType::F16) {
        return Result<bool>::failure("INT4_SYM_G32 quantization requires BF16, F16, or F32 input");
    }
    if (n == 0ULL || k == 0ULL || (n % kWarpInt4ScaleTileN) != 0ULL ||
        (k % kWarpInt4GroupSize) != 0ULL) {
        return Result<bool>::failure(
            "INT4_SYM_G32 requires positive dimensions with N % 64 == 0 and K % 32 == 0");
    }

    uint64_t total_elems = 0;
    uint64_t expected_src_bytes = 0;
    uint64_t expected_codes = 0;
    uint64_t expected_scales = 0;
    const uint64_t k_groups = k / kWarpInt4GroupSize;
    if (!checked_mul_u64(n, k, total_elems) ||
        !checked_mul_u64(total_elems, static_cast<uint64_t>(dtype_size(src_dtype)),
                         expected_src_bytes) ||
        !checked_mul_u64(n, k / 2ULL, expected_codes) ||
        !checked_mul_u64(n, k_groups, expected_scales)) {
        return Result<bool>::failure("dimension overflow in INT4_SYM_G32 quantization");
    }

    if (src_bytes.size() != expected_src_bytes) {
        return Result<bool>::failure("source buffer byte size mismatch for INT4_SYM_G32");
    }
    if (codes_out.size() != expected_codes) {
        return Result<bool>::failure("codes_out buffer size mismatch for INT4_SYM_G32");
    }
    if (scales_out.size() != expected_scales) {
        return Result<bool>::failure("scales_out buffer size mismatch for INT4_SYM_G32");
    }

    const uint64_t num_tiles = n / kWarpInt4ScaleTileN;
    const size_t hw = std::max<size_t>(1U, std::thread::hardware_concurrency());
    const size_t requested = (num_threads == 0U) ? hw : num_threads;
    // Cap threads so tiny matrices do not pay OS thread spawn overhead for < 2 tiles/thread.
    const uint64_t useful_threads = std::max<uint64_t>(1ULL, (num_tiles + 1ULL) / 2ULL);
    const auto active_threads = static_cast<size_t>(std::min<uint64_t>(requested, useful_threads));

    bool ok = false;
    if (src_dtype == DType::BF16) {
        ok = run_quantize_tiles<DType::BF16>(src_bytes.data(), num_tiles, k, codes_out.data(),
                                             scales_out.data(), active_threads);
    } else if (src_dtype == DType::F32) {
        ok = run_quantize_tiles<DType::F32>(src_bytes.data(), num_tiles, k, codes_out.data(),
                                            scales_out.data(), active_threads);
    } else {
        ok = run_quantize_tiles<DType::F16>(src_bytes.data(), num_tiles, k, codes_out.data(),
                                            scales_out.data(), active_threads);
    }

    if (!ok) {
        return Result<bool>::failure("non-finite weight (NaN or Inf) encountered during QAT "
                                     "INT4_SYM_G32 quantization");
    }
    return Result<bool>::success(true);
}

Result<std::vector<float>> dequantize_int4_sym_g32_rows(std::span<const uint8_t> codes,
                                                        std::span<const uint16_t> scales,
                                                        uint64_t n, uint64_t k, uint64_t row_start,
                                                        uint64_t row_count) {
    if (n == 0ULL || k == 0ULL || (n % kWarpInt4ScaleTileN) != 0ULL ||
        (k % kWarpInt4GroupSize) != 0ULL) {
        return Result<std::vector<float>>::failure(
            "INT4_SYM_G32 dequantize requires positive N % 64 == 0 and K % 32 == 0");
    }
    if (row_start > n || row_count > n - row_start) {
        return Result<std::vector<float>>::failure("dequantize row slice out of bounds");
    }

    uint64_t expected_codes = 0;
    uint64_t expected_scales = 0;
    uint64_t out_elems = 0;
    const uint64_t k_groups = k / kWarpInt4GroupSize;
    if (!checked_mul_u64(n, k / 2ULL, expected_codes) ||
        !checked_mul_u64(n, k_groups, expected_scales) ||
        !checked_mul_u64(row_count, k, out_elems) ||
        out_elems > std::numeric_limits<size_t>::max()) {
        return Result<std::vector<float>>::failure("dimension overflow in INT4_SYM_G32 dequantize");
    }
    if (codes.size() != expected_codes) {
        return Result<std::vector<float>>::failure("codes size mismatch for INT4_SYM_G32");
    }
    if (scales.size() != expected_scales) {
        return Result<std::vector<float>>::failure("scales size mismatch for INT4_SYM_G32");
    }

    const uint64_t half_k = k / 2ULL;
    std::vector<float> out(static_cast<size_t>(out_elems));

    for (uint64_t r = 0; r < row_count; ++r) {
        const uint64_t row = row_start + r;
        const uint8_t* const codes_row = codes.data() + (row * half_k);
        float* const dst_row = out.data() + (r * k);

        for (uint64_t kb = 0; kb < k_groups; ++kb) {
            const float d = bf16_to_f32(scales[int4_sym_g32_scale_index(row, kb, k_groups)]);
            const uint8_t* const codes_grp = codes_row + (kb * 16ULL);
            float* const dst_grp = dst_row + (kb * kWarpInt4GroupSize);

            for (uint64_t b = 0; b < 16U; ++b) {
                const uint8_t packed = codes_grp[b];
                const int q0 = static_cast<int>(packed & 0x0FU) - 8;
                const int q1 = static_cast<int>(packed >> 4U) - 8;
                dst_grp[2U * b] = static_cast<float>(q0) * d;
                dst_grp[(2U * b) + 1U] = static_cast<float>(q1) * d;
            }
        }
    }

    return Result<std::vector<float>>::success(std::move(out));
}

Result<std::vector<float>> dequantize_int4_sym_g32(std::span<const uint8_t> codes,
                                                   std::span<const uint16_t> scales, uint64_t n,
                                                   uint64_t k) {
    return dequantize_int4_sym_g32_rows(codes, scales, n, k, 0ULL, n);
}

} // namespace warpinfer
