#include "cpu_moe_microkernels.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <emmintrin.h>
#include <span>

namespace warp::kernels::cpu_detail {

namespace {

__m128i load_vec128(const uint16_t* ptr) noexcept {
    __m128i vec{};
    std::memcpy(&vec, ptr, sizeof(vec));
    return vec;
}

void store_vec128(int8_t* ptr, __m128i vec) noexcept {
    std::memcpy(ptr, &vec, sizeof(vec));
}

void decode_bf16_16(const uint16_t* src, float* dst) noexcept {
    const __m128i zero = _mm_setzero_si128();
    const __m128i r0 = load_vec128(src);
    const __m128i r1 = load_vec128(src + 8U);
    _mm_store_ps(dst, _mm_castsi128_ps(_mm_unpacklo_epi16(zero, r0)));
    _mm_store_ps(dst + 4U, _mm_castsi128_ps(_mm_unpackhi_epi16(zero, r0)));
    _mm_store_ps(dst + 8U, _mm_castsi128_ps(_mm_unpacklo_epi16(zero, r1)));
    _mm_store_ps(dst + 12U, _mm_castsi128_ps(_mm_unpackhi_epi16(zero, r1)));
}

void copy_f32_16(const float* src, float* dst) noexcept {
    _mm_store_ps(dst, _mm_loadu_ps(src));
    _mm_store_ps(dst + 4U, _mm_loadu_ps(src + 4U));
    _mm_store_ps(dst + 8U, _mm_loadu_ps(src + 8U));
    _mm_store_ps(dst + 12U, _mm_loadu_ps(src + 12U));
}

float compute_amax(const float* vals, uint32_t count) noexcept {
    const __m128 abs_mask = _mm_castsi128_ps(_mm_set1_epi32(0x7FFFFFFF));
    __m128 vmax = _mm_setzero_ps();
    for (uint32_t i = 0U; i < count; i += 4U) {
        const __m128 v = _mm_and_ps(_mm_load_ps(vals + i), abs_mask);
        vmax = _mm_max_ps(vmax, v);
    }
    vmax = _mm_max_ps(vmax, _mm_movehl_ps(vmax, vmax));
    vmax = _mm_max_ps(vmax, _mm_shuffle_ps(vmax, vmax, 0x55));
    return _mm_cvtss_f32(vmax);
}

// Quantizes `count` (16 or 32) aligned floats into symmetric int8 [-127, 127].
float quantize_group_sse2(const float* vals, uint32_t count, int8_t* q_out) noexcept {
    const float amax = compute_amax(vals, count);
    const float scale = amax / 127.0F;
    if (!(amax > 0.0F) || !(scale > 0.0F)) {
        const __m128i zero = _mm_setzero_si128();
        for (uint32_t i = 0U; i < count; i += 16U) {
            store_vec128(q_out + i, zero);
        }
        return 0.0F;
    }

    const __m128 v_scale = _mm_set1_ps(scale);
    const __m128 v_lo = _mm_set1_ps(-127.0F);
    const __m128 v_hi = _mm_set1_ps(127.0F);

    for (uint32_t i = 0U; i < count; i += 16U) {
        const __m128 q0 =
            _mm_min_ps(_mm_max_ps(_mm_div_ps(_mm_load_ps(vals + i), v_scale), v_lo), v_hi);
        const __m128 q1 =
            _mm_min_ps(_mm_max_ps(_mm_div_ps(_mm_load_ps(vals + i + 4U), v_scale), v_lo), v_hi);
        const __m128 q2 =
            _mm_min_ps(_mm_max_ps(_mm_div_ps(_mm_load_ps(vals + i + 8U), v_scale), v_lo), v_hi);
        const __m128 q3 =
            _mm_min_ps(_mm_max_ps(_mm_div_ps(_mm_load_ps(vals + i + 12U), v_scale), v_lo), v_hi);

        const __m128i i01 = _mm_packs_epi32(_mm_cvtps_epi32(q0), _mm_cvtps_epi32(q1));
        const __m128i i23 = _mm_packs_epi32(_mm_cvtps_epi32(q2), _mm_cvtps_epi32(q3));
        const __m128i q8 = _mm_packs_epi16(i01, i23);
        store_vec128(q_out + i, q8);
    }
    return scale;
}

int32_t sum_i8_group(std::span<const int8_t> q) noexcept {
    int32_t sum = 0;
    for (const int8_t val : q) {
        sum += static_cast<int32_t>(val);
    }
    return sum;
}

void pack_even_odd_64(const int8_t* q, int8_t* dst) noexcept {
    for (size_t j = 0U; j < 32U; ++j) {
        dst[j] = q[2U * j];
        dst[32U + j] = q[(2U * j) + 1U];
    }
}

void pack_even_odd_32(const int8_t* q, int8_t* dst) noexcept {
    for (size_t j = 0U; j < 16U; ++j) {
        dst[j] = q[2U * j];
        dst[16U + j] = q[(2U * j) + 1U];
    }
}

void quantize_block64_nvfp4(const float* buf, int8_t* act_q8_dst, float* scales_g16_dst,
                            int32_t* sums_g16_dst) noexcept {
    alignas(16) std::array<int8_t, 64> q{};
    for (size_t sub = 0U; sub < 4U; ++sub) {
        scales_g16_dst[sub] = quantize_group_sse2(buf + (sub * 16U), 16U, q.data() + (sub * 16U));
        sums_g16_dst[sub] = sum_i8_group(std::span<const int8_t>{q}.subspan(sub * 16U, 16U));
    }
    pack_even_odd_64(q.data(), act_q8_dst);
}

} // namespace

void cpu_moe_quantize_bf16_g32(const uint16_t* x_bf16, uint32_t k, int8_t* act_q8_out,
                               float* act_scales_out, int32_t* act_sums_out) noexcept {
    alignas(16) std::array<float, 64> buf{};
    alignas(16) std::array<int8_t, 64> q{};

    const uint32_t k64 = k & ~63U;
    for (uint32_t off = 0U; off < k64; off += 64U) {
        for (size_t s = 0U; s < 4U; ++s) {
            decode_bf16_16(x_bf16 + off + (s * 16U), buf.data() + (s * 16U));
        }
        const uint32_t g = off / 32U;
        act_scales_out[g] = quantize_group_sse2(buf.data(), 32U, q.data());
        act_scales_out[g + 1U] = quantize_group_sse2(buf.data() + 32U, 32U, q.data() + 32U);
        act_sums_out[g] = sum_i8_group(std::span<const int8_t>{q}.subspan(0U, 32U));
        act_sums_out[g + 1U] = sum_i8_group(std::span<const int8_t>{q}.subspan(32U, 32U));
        pack_even_odd_64(q.data(), act_q8_out + off);
    }

    if (k64 < k) {
        decode_bf16_16(x_bf16 + k64, buf.data());
        decode_bf16_16(x_bf16 + k64 + 16U, buf.data() + 16U);
        const uint32_t g = k64 / 32U;
        act_scales_out[g] = quantize_group_sse2(buf.data(), 32U, q.data());
        act_sums_out[g] = sum_i8_group(std::span<const int8_t>{q}.subspan(0U, 32U));
        pack_even_odd_32(q.data(), act_q8_out + k64);
    }
}

void cpu_moe_quantize_f32_g32(const float* x_f32, uint32_t k, int8_t* act_q8_out,
                              float* act_scales_out, int32_t* act_sums_out) noexcept {
    alignas(16) std::array<float, 64> buf{};
    alignas(16) std::array<int8_t, 64> q{};

    const uint32_t k64 = k & ~63U;
    for (uint32_t off = 0U; off < k64; off += 64U) {
        for (size_t s = 0U; s < 4U; ++s) {
            copy_f32_16(x_f32 + off + (s * 16U), buf.data() + (s * 16U));
        }
        const uint32_t g = off / 32U;
        act_scales_out[g] = quantize_group_sse2(buf.data(), 32U, q.data());
        act_scales_out[g + 1U] = quantize_group_sse2(buf.data() + 32U, 32U, q.data() + 32U);
        act_sums_out[g] = sum_i8_group(std::span<const int8_t>{q}.subspan(0U, 32U));
        act_sums_out[g + 1U] = sum_i8_group(std::span<const int8_t>{q}.subspan(32U, 32U));
        pack_even_odd_64(q.data(), act_q8_out + off);
    }

    if (k64 < k) {
        copy_f32_16(x_f32 + k64, buf.data());
        copy_f32_16(x_f32 + k64 + 16U, buf.data() + 16U);
        const uint32_t g = k64 / 32U;
        act_scales_out[g] = quantize_group_sse2(buf.data(), 32U, q.data());
        act_sums_out[g] = sum_i8_group(std::span<const int8_t>{q}.subspan(0U, 32U));
        pack_even_odd_32(q.data(), act_q8_out + k64);
    }
}

void cpu_moe_quantize_bf16_nvfp4(const uint16_t* x_bf16, uint32_t k, int8_t* act_q8_out,
                                 float* act_scales_g16_out, int32_t* act_sums_g16_out) noexcept {
    alignas(16) std::array<float, 64> buf{};
    const uint32_t k_blocks = k / 64U;
    for (uint32_t blk = 0U; blk < k_blocks; ++blk) {
        const uint32_t off = blk * 64U;
        for (size_t s = 0U; s < 4U; ++s) {
            decode_bf16_16(x_bf16 + off + (s * 16U), buf.data() + (s * 16U));
        }
        quantize_block64_nvfp4(buf.data(), act_q8_out + off,
                               act_scales_g16_out + (static_cast<size_t>(blk) * 4U),
                               act_sums_g16_out + (static_cast<size_t>(blk) * 4U));
    }
}

void cpu_moe_quantize_f32_nvfp4(const float* x_f32, uint32_t k, int8_t* act_q8_out,
                                float* act_scales_g16_out, int32_t* act_sums_g16_out) noexcept {
    alignas(16) std::array<float, 64> buf{};
    const uint32_t k_blocks = k / 64U;
    for (uint32_t blk = 0U; blk < k_blocks; ++blk) {
        const uint32_t off = blk * 64U;
        for (size_t s = 0U; s < 4U; ++s) {
            copy_f32_16(x_f32 + off + (s * 16U), buf.data() + (s * 16U));
        }
        quantize_block64_nvfp4(buf.data(), act_q8_out + off,
                               act_scales_g16_out + (static_cast<size_t>(blk) * 4U),
                               act_sums_g16_out + (static_cast<size_t>(blk) * 4U));
    }
}

} // namespace warp::kernels::cpu_detail
