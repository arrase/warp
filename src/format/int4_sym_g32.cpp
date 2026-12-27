#include "warp/warp_format.hpp"

#include "dequant_validate.hpp"
#include "format_internal.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <emmintrin.h>
#include <limits>
#include <thread>

namespace warp {

namespace {

using detail::checked_mul_u64;

// Below this threshold, 1.0F / d0 risks overflow or subnormal precision loss -> use double path.
constexpr float kFastFloatScaleFloor = 1e-30F;
// Maximum finite IEEE-754 binary16 scale value.
constexpr double kMaxF16Scale = 65504.0;
// Bit-exact with std::lround(clamp(x, -8, 7)) across all finite float32 values on [-8, 7].
constexpr float kHalfMinusUlpF32 = 0.49999997F;
// 64 groups * 64 rows * 2 B = 8 KiB tile_scales working set, resident inside L1d.
constexpr uint64_t kScaleKbBlock = 64ULL;

enum class QuantizeStatus : uint8_t {
    Ok,
    NonFiniteWeight,
    ScaleOverflow,
};

inline __m128i load_u128(const std::byte* ptr) noexcept {
    __m128i vec{};
    std::memcpy(&vec, ptr, sizeof(vec));
    return vec;
}

template <DType SrcDType>
inline bool decode_group_32_sse2(const std::byte* src, uint64_t group_elem,
                                 std::array<float, kWarpInt4GroupSize>& w, float& w_min,
                                 float& w_max) noexcept {
    __m128 vmin = _mm_set1_ps(std::numeric_limits<float>::infinity());
    __m128 vmax = _mm_set1_ps(-std::numeric_limits<float>::infinity());
    auto store_and_reduce = [&](size_t idx, __m128 v) noexcept {
        _mm_store_ps(w.data() + (idx * 4U), v);
        vmin = _mm_min_ps(vmin, v);
        vmax = _mm_max_ps(vmax, v);
    };

    if constexpr (SrcDType == DType::BF16) {
        const std::byte* const ptr = src + (group_elem * 2ULL);
        const __m128i r0 = load_u128(ptr);
        const __m128i r1 = load_u128(ptr + 16U);
        const __m128i r2 = load_u128(ptr + 32U);
        const __m128i r3 = load_u128(ptr + 48U);

        const __m128i exp_mask = _mm_set1_epi16(static_cast<short>(0x7F80));
        const __m128i nf0 = _mm_cmpeq_epi16(_mm_and_si128(r0, exp_mask), exp_mask);
        const __m128i nf1 = _mm_cmpeq_epi16(_mm_and_si128(r1, exp_mask), exp_mask);
        const __m128i nf2 = _mm_cmpeq_epi16(_mm_and_si128(r2, exp_mask), exp_mask);
        const __m128i nf3 = _mm_cmpeq_epi16(_mm_and_si128(r3, exp_mask), exp_mask);
        if (const __m128i nf_any = _mm_or_si128(_mm_or_si128(nf0, nf1), _mm_or_si128(nf2, nf3));
            _mm_movemask_epi8(nf_any) != 0) {
            return false;
        }

        const __m128i zero = _mm_setzero_si128();
        store_and_reduce(0U, _mm_castsi128_ps(_mm_unpacklo_epi16(zero, r0)));
        store_and_reduce(1U, _mm_castsi128_ps(_mm_unpackhi_epi16(zero, r0)));
        store_and_reduce(2U, _mm_castsi128_ps(_mm_unpacklo_epi16(zero, r1)));
        store_and_reduce(3U, _mm_castsi128_ps(_mm_unpackhi_epi16(zero, r1)));
        store_and_reduce(4U, _mm_castsi128_ps(_mm_unpacklo_epi16(zero, r2)));
        store_and_reduce(5U, _mm_castsi128_ps(_mm_unpackhi_epi16(zero, r2)));
        store_and_reduce(6U, _mm_castsi128_ps(_mm_unpacklo_epi16(zero, r3)));
        store_and_reduce(7U, _mm_castsi128_ps(_mm_unpackhi_epi16(zero, r3)));
    } else if constexpr (SrcDType == DType::F32) {
        const std::byte* const ptr = src + (group_elem * 4ULL);
        const __m128i exp_mask = _mm_set1_epi32(0x7F800000);
        __m128i nf_any = _mm_setzero_si128();
        for (size_t i = 0; i < 8U; ++i) {
            const __m128i raw = load_u128(ptr + (i * 16U));
            nf_any = _mm_or_si128(nf_any, _mm_cmpeq_epi32(_mm_and_si128(raw, exp_mask), exp_mask));
            store_and_reduce(i, _mm_castsi128_ps(raw));
        }
        if (_mm_movemask_epi8(nf_any) != 0) {
            return false;
        }
    } else {
        std::array<uint16_t, kWarpInt4GroupSize> raw{};
        std::memcpy(raw.data(), src + (group_elem * 2ULL), sizeof(raw));
        uint32_t nonfinite = 0U;
        for (size_t j = 0; j < kWarpInt4GroupSize; ++j) {
            nonfinite |= static_cast<uint32_t>((raw[j] & 0x7C00U) == 0x7C00U);
            w[j] = f16_to_f32(raw[j]);
        }
        if (nonfinite != 0U) {
            return false;
        }
        for (size_t i = 0; i < 8U; ++i) {
            const __m128 v = _mm_load_ps(w.data() + (i * 4U));
            vmin = _mm_min_ps(vmin, v);
            vmax = _mm_max_ps(vmax, v);
        }
    }

    vmin = _mm_min_ps(vmin, _mm_movehl_ps(vmin, vmin));
    vmin = _mm_min_ps(vmin, _mm_shuffle_ps(vmin, vmin, 0x55));
    w_min = _mm_cvtss_f32(vmin);

    vmax = _mm_max_ps(vmax, _mm_movehl_ps(vmax, vmax));
    vmax = _mm_max_ps(vmax, _mm_shuffle_ps(vmax, vmax, 0x55));
    w_max = _mm_cvtss_f32(vmax);
    return true;
}

// Early-exit relative MSE threshold (0.01^2 = 1e-4 => <= 1% rel L2 error) for QAT grid search.
constexpr double kQatGridEarlyExitRelMse = 1.0e-4;

struct FastQuantResult {
    double d_ls = 0.0;
    double sse_f16 = 0.0;
    uint16_t scale_f16 = 0U;
    bool valid_f16 = false;
};

inline double compute_sum_w2_sse2(const std::array<float, kWarpInt4GroupSize>& w) noexcept {
    __m128d acc_lo = _mm_setzero_pd();
    __m128d acc_hi = _mm_setzero_pd();
    for (size_t idx = 0; idx < 8U; ++idx) {
        const __m128 wv = _mm_load_ps(w.data() + (idx * 4U));
        const __m128d lo = _mm_cvtps_pd(wv);
        const __m128d hi = _mm_cvtps_pd(_mm_movehl_ps(wv, wv));
        acc_lo = _mm_add_pd(acc_lo, _mm_mul_pd(lo, lo));
        acc_hi = _mm_add_pd(acc_hi, _mm_mul_pd(hi, hi));
    }
    const __m128d acc = _mm_add_pd(acc_lo, acc_hi);
    return _mm_cvtsd_f64(acc) + _mm_cvtsd_f64(_mm_unpackhi_pd(acc, acc));
}

inline FastQuantResult quantize_group_fast_sse2(const std::array<float, kWarpInt4GroupSize>& w,
                                                double sum_w2, float d0_f32,
                                                uint8_t* codes_grp) noexcept {
    const __m128 v_inv_d0 = _mm_set1_ps(1.0F / d0_f32);
    const __m128 v_lo = _mm_set1_ps(-8.0F);
    const __m128 v_hi = _mm_set1_ps(7.0F);
    const __m128 v_sign_mask = _mm_set1_ps(-0.0F);
    const __m128 v_half = _mm_set1_ps(kHalfMinusUlpF32);
    const __m128i v_eight = _mm_set1_epi16(static_cast<short>(8));
    const __m128i mask_lo = _mm_set1_epi16(static_cast<short>(0x000F));
    const __m128i zero = _mm_setzero_si128();

    __m128i qq = zero;
    __m128d acc_lo = _mm_setzero_pd();
    __m128d acc_hi = _mm_setzero_pd();

    auto quantize_vec4 = [&](size_t idx) noexcept {
        const __m128 wv = _mm_load_ps(w.data() + (idx * 4U));
        const __m128 xc = _mm_min_ps(_mm_max_ps(_mm_mul_ps(wv, v_inv_d0), v_lo), v_hi);
        const __m128 bias = _mm_or_ps(_mm_and_ps(xc, v_sign_mask), v_half);
        const __m128i qi = _mm_cvttps_epi32(_mm_add_ps(xc, bias));
        acc_lo = _mm_add_pd(acc_lo, _mm_mul_pd(_mm_cvtps_pd(wv), _mm_cvtepi32_pd(qi)));
        acc_hi = _mm_add_pd(acc_hi, _mm_mul_pd(_mm_cvtps_pd(_mm_movehl_ps(wv, wv)),
                                               _mm_cvtepi32_pd(_mm_srli_si128(qi, 8))));
        return qi;
    };

    for (size_t pair = 0; pair < 4U; ++pair) {
        const __m128i q16_pair =
            _mm_packs_epi32(quantize_vec4(2U * pair), quantize_vec4((2U * pair) + 1U));
        qq = _mm_add_epi32(qq, _mm_madd_epi16(q16_pair, q16_pair));
        const __m128i u8 = _mm_packus_epi16(_mm_add_epi16(q16_pair, v_eight), zero);
        const __m128i p = _mm_or_si128(_mm_and_si128(u8, mask_lo), _mm_srli_epi16(u8, 4));
        const auto packed4 = static_cast<uint32_t>(_mm_cvtsi128_si32(_mm_packus_epi16(p, zero)));
        std::memcpy(codes_grp + (pair * 4U), &packed4, sizeof(packed4));
    }

    qq = _mm_add_epi32(qq, _mm_srli_si128(qq, 8));
    qq = _mm_add_epi32(qq, _mm_srli_si128(qq, 4));
    const int sum_qq = _mm_cvtsi128_si32(qq);

    const __m128d acc = _mm_add_pd(acc_lo, acc_hi);
    const double sum_wq = _mm_cvtsd_f64(acc) + _mm_cvtsd_f64(_mm_unpackhi_pd(acc, acc));

    // d0_f32 >= 1e-30F guarantees at least one non-zero quantized code (sum_qq >= 1).
    const double d_ls = sum_wq / static_cast<double>(sum_qq);
    if (!std::isfinite(d_ls) || d_ls > kMaxF16Scale) {
        return FastQuantResult{.d_ls = d_ls, .sse_f16 = 0.0, .scale_f16 = 0U, .valid_f16 = false};
    }
    const uint16_t scale_f16 = f32_to_f16(static_cast<float>(d_ls));
    const auto d_f16 = static_cast<double>(f16_to_f32(scale_f16));
    const double delta = d_f16 - d_ls;
    const double sse_f16 =
        std::max(0.0, (sum_w2 - (d_ls * sum_wq)) + (delta * delta * static_cast<double>(sum_qq)));
    return FastQuantResult{
        .d_ls = d_ls,
        .sse_f16 = sse_f16,
        .scale_f16 = scale_f16,
        .valid_f16 = true,
    };
}

[[gnu::noinline, gnu::cold]] double
quantize_group_tiny_f64(const std::array<float, kWarpInt4GroupSize>& w, float w_min, float w_max,
                        uint8_t* codes_grp) noexcept {
    // Tiny normal/subnormal weights: compute inv_d0 in double so 1/d0 never overflows.
    const double d0 = std::max(-static_cast<double>(w_min) / 8.0, static_cast<double>(w_max) / 7.0);
    const double inv_d0 = 1.0 / d0;
    double sum_wq = 0.0;
    int sum_qq = 0;
    std::array<int, kWarpInt4GroupSize> q{};

    for (size_t j = 0; j < kWarpInt4GroupSize; ++j) {
        const long rounded = std::lround(static_cast<double>(w[j]) * inv_d0);
        const auto qi = static_cast<int>(std::clamp<long>(rounded, -8L, 7L));
        q[j] = qi;
        sum_wq += static_cast<double>(w[j]) * static_cast<double>(qi);
        sum_qq += qi * qi;
    }

    const double d_ls = (sum_qq > 0) ? (sum_wq / static_cast<double>(sum_qq)) : d0;
    for (size_t b = 0; b < 16U; ++b) {
        const auto lo = static_cast<uint32_t>(q[2U * b] + 8);
        const auto hi = static_cast<uint32_t>(q[(2U * b) + 1U] + 8);
        codes_grp[b] = static_cast<uint8_t>(lo | (hi << 4U));
    }
    return d_ls;
}

template <DType SrcDType>
inline QuantizeStatus quantize_single_group(const std::byte* src, uint64_t group_elem,
                                            uint8_t* codes_grp, uint16_t& out_scale) noexcept {
    using enum QuantizeStatus;
    alignas(16) std::array<float, kWarpInt4GroupSize> w{};
    float w_min = 0.0F;
    float w_max = 0.0F;
    if (!decode_group_32_sse2<SrcDType>(src, group_elem, w, w_min, w_max)) {
        return NonFiniteWeight;
    }

    const float d0_f32 = std::max(-w_min / 8.0F, w_max / 7.0F);
    if (d0_f32 <= 0.0F) {
        std::memset(codes_grp, 0x88, 16U);
        out_scale = 0U;
        return Ok;
    }

    if (d0_f32 < kFastFloatScaleFloor) {
        const double d_ls = quantize_group_tiny_f64(w, w_min, w_max, codes_grp);
        if (!std::isfinite(d_ls) || d_ls > kMaxF16Scale) {
            return ScaleOverflow;
        }
        out_scale = f32_to_f16(static_cast<float>(d_ls));
        return Ok;
    }

    const double sum_w2 = compute_sum_w2_sse2(w);
    const FastQuantResult base = quantize_group_fast_sse2(w, sum_w2, d0_f32, codes_grp);
    if (!base.valid_f16) {
        return ScaleOverflow;
    }

    // Fast path: full-range QAT groups (extremum at -8 or +7) match the lattice on d0 immediately.
    const double early_exit_sse = kQatGridEarlyExitRelMse * sum_w2;
    if (base.sse_f16 <= early_exit_sse) {
        out_scale = base.scale_f16;
        return Ok;
    }

    // Sub-full-range QAT grids (e.g. Gemma 4 26B MLP/MoE groups whose max(|q|) is in {1..7})
    // satisfy absmax = k * d_true for some integer k in [1, 7]; accept a sub-full-range lattice
    // divisor only when it actually snaps to a QAT grid (<= 2% rel L2 error, leaving non-QAT
    // continuous weights on the full-range d0 scale).
    constexpr double kQatLatticeMatchRelMse = 4.0e-4;
    const double lattice_match_sse = kQatLatticeMatchRelMse * sum_w2;
    const float amax = std::max(-w_min, w_max);
    double best_sse = base.sse_f16;
    uint16_t best_scale = base.scale_f16;
    bool found_lattice = false;
    std::array<uint8_t, 16U> best_codes{};
    std::array<uint8_t, 16U> cand_codes{};
    for (int k = 7; k >= 1; --k) {
        const float d_cand = amax / static_cast<float>(k);
        if (d_cand <= d0_f32 * 1.0001F) {
            continue;
        }
        const FastQuantResult cand = quantize_group_fast_sse2(w, sum_w2, d_cand, cand_codes.data());
        if (!cand.valid_f16) {
            continue;
        }
        if (cand.sse_f16 < best_sse && cand.sse_f16 <= lattice_match_sse) {
            best_sse = cand.sse_f16;
            best_scale = cand.scale_f16;
            best_codes = cand_codes;
            found_lattice = true;
            if (best_sse <= early_exit_sse) {
                break;
            }
        }
    }

    if (found_lattice) {
        std::memcpy(codes_grp, best_codes.data(), best_codes.size());
        out_scale = best_scale;
    } else {
        out_scale = base.scale_f16;
    }
    return Ok;
}

template <DType SrcDType>
inline QuantizeStatus quantize_row_kblock(const std::byte* src, uint64_t src_row_elem, uint64_t kb0,
                                          uint64_t kb_end, uint8_t* codes_row,
                                          uint16_t* row_scales) noexcept {
    for (uint64_t kb = kb0; kb < kb_end; ++kb) {
        uint16_t scale_f16 = 0U;
        if (const QuantizeStatus st = quantize_single_group<SrcDType>(
                src, src_row_elem + (kb * kWarpInt4GroupSize), codes_row + (kb * 16ULL), scale_f16);
            st != QuantizeStatus::Ok) {
            return st;
        }
        row_scales[kb * kWarpInt4ScaleTileN] = scale_f16;
    }
    return QuantizeStatus::Ok;
}

template <DType SrcDType>
QuantizeStatus quantize_row_tile(const std::byte* src, uint64_t tile_idx, uint64_t k,
                                 uint8_t* codes_out, uint16_t* scales_out) noexcept {
    const uint64_t row_base = tile_idx * kWarpInt4ScaleTileN;
    const uint64_t k_groups = k / kWarpInt4GroupSize;
    const uint64_t half_k = k / 2ULL;
    uint16_t* const tile_scales = scales_out + (tile_idx * k_groups * kWarpInt4ScaleTileN);

    for (uint64_t kb0 = 0; kb0 < k_groups; kb0 += kScaleKbBlock) {
        const uint64_t kb_end = std::min<uint64_t>(kb0 + kScaleKbBlock, k_groups);
        for (uint64_t r_local = 0; r_local < kWarpInt4ScaleTileN; ++r_local) {
            const uint64_t row = row_base + r_local;
            if (const QuantizeStatus st = quantize_row_kblock<SrcDType>(
                    src, row * k, kb0, kb_end, codes_out + (row * half_k), tile_scales + r_local);
                st != QuantizeStatus::Ok) {
                return st;
            }
        }
    }

    return QuantizeStatus::Ok;
}

template <DType SrcDType>
QuantizeStatus run_quantize_tiles(const std::byte* src, uint64_t num_tiles, uint64_t k,
                                  uint8_t* codes_out, uint16_t* scales_out, size_t active_threads) {
    std::atomic<uint64_t> next_tile{0};
    std::atomic first_err{QuantizeStatus::Ok};

    auto worker = [src, num_tiles, k, codes_out, scales_out, &next_tile, &first_err] {
        using enum QuantizeStatus;
        for (;;) {
            if (first_err.load() != Ok) {
                return;
            }
            const uint64_t tile = next_tile.fetch_add(1ULL);
            if (tile >= num_tiles) {
                return;
            }
            if (const QuantizeStatus st =
                    quantize_row_tile<SrcDType>(src, tile, k, codes_out, scales_out);
                st != Ok) {
                QuantizeStatus expected = Ok;
                first_err.compare_exchange_strong(expected, st);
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

    return first_err.load();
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
    if (const uint64_t k_groups = k / kWarpInt4GroupSize;
        !checked_mul_u64(n, k, total_elems) ||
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
    const size_t max_threads = std::max<size_t>(hw, 64U);
    const size_t requested = (num_threads == 0U) ? hw : std::min<size_t>(num_threads, max_threads);
    // Cap threads so tiny matrices do not pay OS thread spawn overhead for < 2 tiles/thread.
    const uint64_t useful_threads = std::max<uint64_t>(1ULL, (num_tiles + 1ULL) / 2ULL);
    const auto active_threads = static_cast<size_t>(std::min<uint64_t>(requested, useful_threads));

    QuantizeStatus status = QuantizeStatus::Ok;
    if (src_dtype == DType::BF16) {
        status = run_quantize_tiles<DType::BF16>(src_bytes.data(), num_tiles, k, codes_out.data(),
                                                 scales_out.data(), active_threads);
    } else if (src_dtype == DType::F32) {
        status = run_quantize_tiles<DType::F32>(src_bytes.data(), num_tiles, k, codes_out.data(),
                                                scales_out.data(), active_threads);
    } else {
        status = run_quantize_tiles<DType::F16>(src_bytes.data(), num_tiles, k, codes_out.data(),
                                                scales_out.data(), active_threads);
    }

    using enum QuantizeStatus;
    switch (status) {
    case NonFiniteWeight:
        return Result<bool>::failure("non-finite weight (NaN or Inf) encountered during QAT "
                                     "INT4_SYM_G32 quantization");
    case ScaleOverflow:
        return Result<bool>::failure("INT4_SYM_G32 F16 scale overflow (> 65504.0 or non-finite) "
                                     "encountered during QAT quantization");
    case Ok:
        break;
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
    uint64_t expected_codes = 0ULL;
    uint64_t expected_scales = 0ULL;
    const uint64_t k_groups = k / kWarpInt4GroupSize;
    if (!checked_mul_u64(n, k / 2ULL, expected_codes)) {
        expected_codes = 0ULL;
    }
    if (!checked_mul_u64(n, k_groups, expected_scales)) {
        expected_scales = 0ULL;
    }
    auto out_elems_res = detail::validate_quant_dequant_slice({
        .codec_name = "INT4_SYM_G32",
        .n = n,
        .k = k,
        .row_start = row_start,
        .row_count = row_count,
        .codes_size = codes.size(),
        .scales_size = scales.size(),
        .expected_codes = expected_codes,
        .expected_scales = expected_scales,
    });
    if (!out_elems_res.ok()) {
        return Result<std::vector<float>>::failure(std::move(out_elems_res.error));
    }

    const uint64_t half_k = k / 2ULL;
    std::vector<float> out(*out_elems_res.value);

    for (uint64_t r = 0; r < row_count; ++r) {
        const uint64_t row = row_start + r;
        const uint8_t* const codes_row = codes.data() + (row * half_k);
        float* const dst_row = out.data() + (r * k);

        for (uint64_t kb = 0; kb < k_groups; ++kb) {
            const float d = f16_to_f32(scales[int4_sym_g32_scale_index(row, kb, k_groups)]);
            const uint8_t* const codes_grp = codes_row + (kb * 16ULL);
            float* const dst_grp = dst_row + (kb * kWarpInt4GroupSize);

            for (uint64_t b = 0; b < 16U; ++b) {
                const std::byte packed{codes_grp[b]};
                const int q0 = std::to_integer<int>(packed & std::byte{0x0F}) - 8;
                const int q1 = std::to_integer<int>(packed >> 4U) - 8;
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

} // namespace warp
