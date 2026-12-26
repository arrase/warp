// Strictly ISA-isolated AVX2+FMA+F16C translation unit.
// Compiled exclusively with: -mavx2 -mfma -mf16c -mno-avxvnni -mno-avx512f -fno-lto.

#include "cpu_moe_microkernels.hpp"

#include <cstddef>
#include <cstdint>
#include <immintrin.h>
#include <numbers>

#define WARP_CPU_MOE_USE_VNNI 0
#include "cpu_moe_avx2_common.inl"

namespace warp::kernels::cpu_detail::avx2_impl {
namespace {

// Degree-7 Cody-Waite exp(x) for x <= 0.0F; >= 23-bit accurate with clean 0.0F underflow tail.
inline __m256 exp_nonpos_avx2(__m256 x) noexcept {
    const __m256 v_min_x = _mm256_set1_ps(-87.33654475F);
    const __m256 underflow = _mm256_cmp_ps(x, v_min_x, _CMP_LT_OQ);
    const __m256 xc = _mm256_max_ps(x, v_min_x);

    const __m256 v_log2e = _mm256_set1_ps(std::numbers::log2e_v<float>);
    // Exact Cody-Waite high split paired with v_ln2_lo so kf * v_ln2_hi is exact in float32.
    const __m256 v_ln2_hi = _mm256_set1_ps(0.693145751953125F); // NOLINT(modernize-use-std-numbers)
    const __m256 v_ln2_lo = _mm256_set1_ps(1.4286067653301870e-6F);

    const __m256 kf =
        _mm256_round_ps(_mm256_mul_ps(xc, v_log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(kf, v_ln2_hi, xc);
    r = _mm256_fnmadd_ps(kf, v_ln2_lo, r);

    __m256 p = _mm256_set1_ps(1.0F / 5040.0F);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0F / 720.0F));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0F / 120.0F));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0F / 24.0F));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0F / 6.0F));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5F));
    const __m256 r2 = _mm256_mul_ps(r, r);
    p = _mm256_fmadd_ps(p, r2, _mm256_add_ps(r, _mm256_set1_ps(1.0F)));

    const __m256i ki = _mm256_cvtps_epi32(kf);
    const __m256i exp_bits = _mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23);
    const __m256 res = _mm256_mul_ps(p, _mm256_castsi256_ps(exp_bits));
    return _mm256_andnot_ps(underflow, res);
}

inline __m256 geglu_vec_avx2(__m256 g, __m256 u) noexcept {
    // 0.5 * g * (1 + tanh(y)) = g / (1 + exp(-2y)) for g >= 0, (g * exp(2y)) / (1 + exp(2y)) for
    // g < 0. Clamping g to [-12, 12] in z keeps z finite while saturating |g| >= 12 cleanly.
    const __m256 g_clamp =
        _mm256_min_ps(_mm256_max_ps(g, _mm256_set1_ps(-12.0F)), _mm256_set1_ps(12.0F));
    const __m256 g2 = _mm256_mul_ps(g_clamp, g_clamp);
    const __m256 poly =
        _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(0.044715F), g2), g_clamp, g_clamp);
    const __m256 z = _mm256_mul_ps(_mm256_set1_ps(1.5957691216057308F), poly);
    const __m256 e = exp_nonpos_avx2(_mm256_or_ps(z, _mm256_set1_ps(-0.0F)));
    const __m256 num = _mm256_blendv_ps(g, _mm256_mul_ps(g, e), g);
    const __m256 denom = _mm256_add_ps(_mm256_set1_ps(1.0F), e);
    return _mm256_mul_ps(_mm256_div_ps(num, denom), u);
}

inline __m256 swiglu_vec_avx2(__m256 g, __m256 u) noexcept {
    const __m256 e = exp_nonpos_avx2(_mm256_or_ps(g, _mm256_set1_ps(-0.0F)));
    const __m256 num = _mm256_blendv_ps(g, _mm256_mul_ps(g, e), g);
    const __m256 denom = _mm256_add_ps(_mm256_set1_ps(1.0F), e);
    return _mm256_mul_ps(_mm256_div_ps(num, denom), u);
}

} // namespace
} // namespace warp::kernels::cpu_detail::avx2_impl

namespace warp::kernels::cpu_detail {

void cpu_moe_int4_gemm_tile_avx2(const CpuInt4TileArgs* args) noexcept {
    avx2_impl::int4_gemm_tile_impl(args);
}

void cpu_moe_int4_raw_dot_avx2(const uint8_t* codes, const int8_t* act_q8, int32_t* dot_out,
                               uint32_t row_count, uint32_t k) noexcept {
    avx2_impl::int4_raw_dot_impl(codes, act_q8, dot_out, row_count, k);
}

bool cpu_moe_nvfp4_gemm_tile_avx2(const CpuNvfp4TileArgs* args) noexcept {
    return avx2_impl::nvfp4_gemm_tile_impl(args);
}

void cpu_moe_nvfp4_raw_dot_avx2(const uint8_t* codes, const int8_t* act_q8, int32_t* dot_out,
                                uint32_t row_count, uint32_t k) noexcept {
    avx2_impl::nvfp4_raw_dot_impl(codes, act_q8, dot_out, row_count, k);
}

void cpu_moe_activation_avx2(const float* gate, const float* up, float* out, uint32_t count,
                             uint8_t activation_kind) noexcept {
    const uint32_t vec_end = count & ~7U;
    if (activation_kind == kCpuActGeGlu) {
        for (uint32_t i = 0U; i < vec_end; i += 8U) {
            const __m256 g = _mm256_loadu_ps(gate + i);
            const __m256 u = _mm256_loadu_ps(up + i);
            _mm256_storeu_ps(out + i, avx2_impl::geglu_vec_avx2(g, u));
        }
        if (vec_end < count) {
            alignas(32) float g_tail[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
            alignas(32) float u_tail[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
            alignas(32) float o_tail[8];
            const uint32_t rem = count - vec_end;
            for (uint32_t j = 0U; j < rem; ++j) {
                g_tail[j] = gate[vec_end + j];
                u_tail[j] = up[vec_end + j];
            }
            _mm256_store_ps(
                o_tail, avx2_impl::geglu_vec_avx2(_mm256_load_ps(g_tail), _mm256_load_ps(u_tail)));
            for (uint32_t j = 0U; j < rem; ++j) {
                out[vec_end + j] = o_tail[j];
            }
        }
    } else {
        for (uint32_t i = 0U; i < vec_end; i += 8U) {
            const __m256 g = _mm256_loadu_ps(gate + i);
            const __m256 u = _mm256_loadu_ps(up + i);
            _mm256_storeu_ps(out + i, avx2_impl::swiglu_vec_avx2(g, u));
        }
        if (vec_end < count) {
            alignas(32) float g_tail[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
            alignas(32) float u_tail[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
            alignas(32) float o_tail[8];
            const uint32_t rem = count - vec_end;
            for (uint32_t j = 0U; j < rem; ++j) {
                g_tail[j] = gate[vec_end + j];
                u_tail[j] = up[vec_end + j];
            }
            _mm256_store_ps(
                o_tail, avx2_impl::swiglu_vec_avx2(_mm256_load_ps(g_tail), _mm256_load_ps(u_tail)));
            for (uint32_t j = 0U; j < rem; ++j) {
                out[vec_end + j] = o_tail[j];
            }
        }
    }
}

} // namespace warp::kernels::cpu_detail
