// Shared static POD helpers included ONLY by moe_kernels_avx2.cpp (WARP_CPU_MOE_USE_VNNI=0)
// and moe_kernels_avx2_vnni.cpp (WARP_CPU_MOE_USE_VNNI=1).
//
// INVARIANTS:
//   - Zero STL headers, zero templates, zero static constructors, zero STB_WEAK/COMDAT symbols.
//   - Every helper lives in an anonymous namespace (internal linkage) and every table is
//     `constexpr` (.rodata).
//   - All loads on weights, scales, and activations are unaligned.

#ifndef WARP_CPU_MOE_USE_VNNI
#error "WARP_CPU_MOE_USE_VNNI must be defined to 0 or 1 before including cpu_moe_avx2_common.inl"
#endif

#if WARP_CPU_MOE_USE_VNNI
namespace warp::kernels::cpu_detail::avx2_vnni_impl {
#else
namespace warp::kernels::cpu_detail::avx2_impl {
#endif

namespace {

// +12 bias-shifted unsigned representation of 2 * E2M1 in [0, 24] for u8 * s8 dot products.
constexpr uint8_t kNvfp4ShiftedLut[16] = {
    12U, 13U, 14U, 15U, 16U, 18U, 20U, 24U, 12U, 11U, 10U, 9U, 8U, 6U, 4U, 0U,
};

// Exact 0.5 * UE4M3 LUT in .rodata for codes [0x00, 0x7E]; 0x7F..0xFF rejected before indexing.
constexpr float kHalfUe4m3Lut[128] = {
    0.0F,
    1.0F / 1024.0F,
    2.0F / 1024.0F,
    3.0F / 1024.0F,
    4.0F / 1024.0F,
    5.0F / 1024.0F,
    6.0F / 1024.0F,
    7.0F / 1024.0F,
    8.0F / 1024.0F,
    9.0F / 1024.0F,
    10.0F / 1024.0F,
    11.0F / 1024.0F,
    12.0F / 1024.0F,
    13.0F / 1024.0F,
    14.0F / 1024.0F,
    15.0F / 1024.0F,
    16.0F / 1024.0F,
    18.0F / 1024.0F,
    20.0F / 1024.0F,
    22.0F / 1024.0F,
    24.0F / 1024.0F,
    26.0F / 1024.0F,
    28.0F / 1024.0F,
    30.0F / 1024.0F,
    32.0F / 1024.0F,
    36.0F / 1024.0F,
    40.0F / 1024.0F,
    44.0F / 1024.0F,
    48.0F / 1024.0F,
    52.0F / 1024.0F,
    56.0F / 1024.0F,
    60.0F / 1024.0F,
    64.0F / 1024.0F,
    72.0F / 1024.0F,
    80.0F / 1024.0F,
    88.0F / 1024.0F,
    96.0F / 1024.0F,
    104.0F / 1024.0F,
    112.0F / 1024.0F,
    120.0F / 1024.0F,
    128.0F / 1024.0F,
    144.0F / 1024.0F,
    160.0F / 1024.0F,
    176.0F / 1024.0F,
    192.0F / 1024.0F,
    208.0F / 1024.0F,
    224.0F / 1024.0F,
    240.0F / 1024.0F,
    256.0F / 1024.0F,
    288.0F / 1024.0F,
    320.0F / 1024.0F,
    352.0F / 1024.0F,
    384.0F / 1024.0F,
    416.0F / 1024.0F,
    448.0F / 1024.0F,
    480.0F / 1024.0F,
    0.5F,
    0.5625F,
    0.625F,
    0.6875F,
    0.75F,
    0.8125F,
    0.875F,
    0.9375F,
    1.0F,
    1.125F,
    1.25F,
    1.375F,
    1.5F,
    1.625F,
    1.75F,
    1.875F,
    2.0F,
    2.25F,
    2.5F,
    2.75F,
    3.0F,
    3.25F,
    3.5F,
    3.75F,
    4.0F,
    4.5F,
    5.0F,
    5.5F,
    6.0F,
    6.5F,
    7.0F,
    7.5F,
    8.0F,
    9.0F,
    10.0F,
    11.0F,
    12.0F,
    13.0F,
    14.0F,
    15.0F,
    16.0F,
    18.0F,
    20.0F,
    22.0F,
    24.0F,
    26.0F,
    28.0F,
    30.0F,
    32.0F,
    36.0F,
    40.0F,
    44.0F,
    48.0F,
    52.0F,
    56.0F,
    60.0F,
    64.0F,
    72.0F,
    80.0F,
    88.0F,
    96.0F,
    104.0F,
    112.0F,
    120.0F,
    128.0F,
    144.0F,
    160.0F,
    176.0F,
    192.0F,
    208.0F,
    224.0F,
    0.0F,
};

constexpr uint32_t kMaxBatchTokens = 16U;
constexpr uint32_t kInt4KTileElems = 512U;
constexpr uint32_t kInt4PrefetchAheadElems = 512U;
constexpr uint32_t kNvfp4KTileAtoms = 8U;
constexpr uint32_t kNvfp4PrefetchAheadAtoms = 8U;

struct TokenActPtrs {
    const int8_t* act[kMaxBatchTokens];
    const float* scale[kMaxBatchTokens];
    const int32_t* sum[kMaxBatchTokens];
};

inline __m256i dot_pair_u8_s8(__m256i u8_even, __m256i s8_even, __m256i u8_odd,
                              __m256i s8_odd) noexcept {
#if WARP_CPU_MOE_USE_VNNI
    const __m256i acc = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u8_even, s8_even);
    return _mm256_dpbusd_avx_epi32(acc, u8_odd, s8_odd);
#else
    // Max |p_even + p_odd| is 7680 (INT4) or 12288 (NVFP4), strictly below INT16_MAX (32767).
    const __m256i p_even = _mm256_maddubs_epi16(u8_even, s8_even);
    const __m256i p_odd = _mm256_maddubs_epi16(u8_odd, s8_odd);
    const __m256i sum16 = _mm256_add_epi16(p_even, p_odd);
    return _mm256_madd_epi16(sum16, _mm256_set1_epi16(1));
#endif
}

inline __m256i dot_single_u8_s8(__m256i u8_w, __m256i s8_a) noexcept {
#if WARP_CPU_MOE_USE_VNNI
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u8_w, s8_a);
#else
    const __m256i prod16 = _mm256_maddubs_epi16(u8_w, s8_a);
    return _mm256_madd_epi16(prod16, _mm256_set1_epi16(1));
#endif
}

inline uint32_t resolve_token_id(const uint8_t* ids, uint32_t t) noexcept {
    return (ids != nullptr) ? static_cast<uint32_t>(ids[t]) : t;
}

inline int32_t hsum_epi32_256(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    return _mm_cvtsi128_si32(s);
}

// Reduces 4 row dot vectors [g0_0..3 | g1_0..3] into [r0_g0, r1_g0, r2_g0, r3_g0 | r0..3_g1].
inline __m256i reduce4_g32_pair(__m256i d0, __m256i d1, __m256i d2, __m256i d3) noexcept {
    const __m256i h01 = _mm256_hadd_epi32(d0, d1);
    const __m256i h23 = _mm256_hadd_epi32(d2, d3);
    return _mm256_hadd_epi32(h01, h23);
}

// Reduces 4 row dot vectors of a single trailing G32 group into [r0, r1, r2, r3].
inline __m128i reduce4_g32_single(__m256i d0, __m256i d1, __m256i d2, __m256i d3) noexcept {
    const __m256i s = reduce4_g32_pair(d0, d1, d2, d3);
    return _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
}

// -----------------------------------------------------------------------------
// INT4_SYM_G32 microkernels (MR=8 + Direct register-pinned nt1/2/4/8 + T0 prefetch)
// -----------------------------------------------------------------------------

void int4_raw_dot_impl(const uint8_t* codes, const int8_t* act_q8, int32_t* dot_out,
                       uint32_t row_count, uint32_t k) noexcept {
    const uint32_t k_groups = k / 32U;
    const size_t row_bytes = static_cast<size_t>(k) / 2U;
    const uint32_t k64 = k & ~63U;
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m128i mask_0f_128 = _mm_set1_epi8(0x0F);

    for (uint32_t r = 0U; r < row_count; ++r) {
        const uint8_t* const c_row = codes + (static_cast<size_t>(r) * row_bytes);
        int32_t* const d_row = dot_out + (static_cast<size_t>(r) * k_groups);

        for (uint32_t k_off = 0U; k_off < k64; k_off += 64U) {
            const uint32_t kg = k_off / 32U;
            const __m256i w =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c_row + (k_off / 2U)));
            const __m256i w_lo = _mm256_and_si256(w, mask_0f);
            const __m256i w_hi = _mm256_and_si256(_mm256_srli_epi16(w, 4), mask_0f);
            const __m256i a_even =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(act_q8 + k_off));
            const __m256i a_odd =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(act_q8 + k_off + 32U));
            const __m256i acc = dot_pair_u8_s8(w_lo, a_even, w_hi, a_odd);
            const __m256i h1 = _mm256_hadd_epi32(acc, acc);
            const __m256i h2 = _mm256_hadd_epi32(h1, h1);
            d_row[kg] = _mm256_cvtsi256_si32(h2);
            d_row[kg + 1U] = _mm256_extract_epi32(h2, 4);
        }

        if (k64 < k) {
            const uint32_t kg = k64 / 32U;
            const __m128i w16 =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(c_row + (k64 / 2U)));
            const __m128i w_lo = _mm_and_si128(w16, mask_0f_128);
            const __m128i w_hi = _mm_and_si128(_mm_srli_epi16(w16, 4), mask_0f_128);
            const __m256i w32 = _mm256_set_m128i(w_hi, w_lo);
            const __m256i a32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(act_q8 + k64));
            d_row[kg] = hsum_epi32_256(dot_single_u8_s8(w32, a32));
        }
    }
}

inline __m256i int4_sum4_single_tok(const uint8_t* const* c_rows, uint32_t byte_off, __m256i a_even,
                                    __m256i a_odd, __m256i mask_0f) noexcept {
    const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c_rows[0] + byte_off));
    const __m256i d0 = dot_pair_u8_s8(_mm256_and_si256(w0, mask_0f), a_even,
                                      _mm256_and_si256(_mm256_srli_epi16(w0, 4), mask_0f), a_odd);

    const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c_rows[1] + byte_off));
    const __m256i d1 = dot_pair_u8_s8(_mm256_and_si256(w1, mask_0f), a_even,
                                      _mm256_and_si256(_mm256_srli_epi16(w1, 4), mask_0f), a_odd);

    const __m256i w2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c_rows[2] + byte_off));
    const __m256i d2 = dot_pair_u8_s8(_mm256_and_si256(w2, mask_0f), a_even,
                                      _mm256_and_si256(_mm256_srli_epi16(w2, 4), mask_0f), a_odd);

    const __m256i w3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c_rows[3] + byte_off));
    const __m256i d3 = dot_pair_u8_s8(_mm256_and_si256(w3, mask_0f), a_even,
                                      _mm256_and_si256(_mm256_srli_epi16(w3, 4), mask_0f), a_odd);

    return reduce4_g32_pair(d0, d1, d2, d3);
}

inline void int4_sum4_pair_tok(const uint8_t* const* c_rows, uint32_t byte_off, __m256i a0_e,
                               __m256i a0_o, __m256i a1_e, __m256i a1_o, __m256i mask_0f,
                               __m256i* sum_t0, __m256i* sum_t1) noexcept {
    const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c_rows[0] + byte_off));
    const __m256i w0_lo = _mm256_and_si256(w0, mask_0f);
    const __m256i w0_hi = _mm256_and_si256(_mm256_srli_epi16(w0, 4), mask_0f);
    const __m256i d0_t0 = dot_pair_u8_s8(w0_lo, a0_e, w0_hi, a0_o);
    const __m256i d0_t1 = dot_pair_u8_s8(w0_lo, a1_e, w0_hi, a1_o);

    const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c_rows[1] + byte_off));
    const __m256i w1_lo = _mm256_and_si256(w1, mask_0f);
    const __m256i w1_hi = _mm256_and_si256(_mm256_srli_epi16(w1, 4), mask_0f);
    const __m256i h01_t0 = _mm256_hadd_epi32(d0_t0, dot_pair_u8_s8(w1_lo, a0_e, w1_hi, a0_o));
    const __m256i h01_t1 = _mm256_hadd_epi32(d0_t1, dot_pair_u8_s8(w1_lo, a1_e, w1_hi, a1_o));

    const __m256i w2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c_rows[2] + byte_off));
    const __m256i w2_lo = _mm256_and_si256(w2, mask_0f);
    const __m256i w2_hi = _mm256_and_si256(_mm256_srli_epi16(w2, 4), mask_0f);
    const __m256i d2_t0 = dot_pair_u8_s8(w2_lo, a0_e, w2_hi, a0_o);
    const __m256i d2_t1 = dot_pair_u8_s8(w2_lo, a1_e, w2_hi, a1_o);

    const __m256i w3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c_rows[3] + byte_off));
    const __m256i w3_lo = _mm256_and_si256(w3, mask_0f);
    const __m256i w3_hi = _mm256_and_si256(_mm256_srli_epi16(w3, 4), mask_0f);
    const __m256i h23_t0 = _mm256_hadd_epi32(d2_t0, dot_pair_u8_s8(w3_lo, a0_e, w3_hi, a0_o));
    const __m256i h23_t1 = _mm256_hadd_epi32(d2_t1, dot_pair_u8_s8(w3_lo, a1_e, w3_hi, a1_o));

    *sum_t0 = _mm256_hadd_epi32(h01_t0, h23_t0);
    *sum_t1 = _mm256_hadd_epi32(h01_t1, h23_t1);
}

inline __m256 int4_mr8_update_facc(__m256 facc, __m256i sum0123, __m256i sum4567, __m256 ws0,
                                   __m256 ws1, float act_scale0, float act_scale1, int32_t act_sum0,
                                   int32_t act_sum1) noexcept {
    const __m256i dots_g0 = _mm256_permute2x128_si256(sum0123, sum4567, 0x20);
    const __m256i dots_g1 = _mm256_permute2x128_si256(sum0123, sum4567, 0x31);
    const __m256 corr_g0 =
        _mm256_cvtepi32_ps(_mm256_sub_epi32(dots_g0, _mm256_set1_epi32(8 * act_sum0)));
    const __m256 corr_g1 =
        _mm256_cvtepi32_ps(_mm256_sub_epi32(dots_g1, _mm256_set1_epi32(8 * act_sum1)));
    const __m256 eff_s0 = _mm256_mul_ps(ws0, _mm256_set1_ps(act_scale0));
    const __m256 eff_s1 = _mm256_mul_ps(ws1, _mm256_set1_ps(act_scale1));
    facc = _mm256_fmadd_ps(corr_g0, eff_s0, facc);
    return _mm256_fmadd_ps(corr_g1, eff_s1, facc);
}

inline void int4_mr8_pair_step(const uint8_t* const* c_rows, uint32_t byte_off, uint32_t k_off,
                               uint32_t kg, const TokenActPtrs* toks, uint32_t i0, uint32_t i1,
                               __m256 ws0, __m256 ws1, __m256i mask_0f, __m256* f0,
                               __m256* f1) noexcept {
    const __m256i a0_e =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(toks->act[i0] + k_off));
    const __m256i a0_o =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(toks->act[i0] + k_off + 32U));
    const __m256i a1_e =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(toks->act[i1] + k_off));
    const __m256i a1_o =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(toks->act[i1] + k_off + 32U));

    __m256i s0123_0;
    __m256i s0123_1;
    __m256i s4567_0;
    __m256i s4567_1;
    int4_sum4_pair_tok(c_rows, byte_off, a0_e, a0_o, a1_e, a1_o, mask_0f, &s0123_0, &s0123_1);
    int4_sum4_pair_tok(c_rows + 4U, byte_off, a0_e, a0_o, a1_e, a1_o, mask_0f, &s4567_0, &s4567_1);

    *f0 = int4_mr8_update_facc(*f0, s0123_0, s4567_0, ws0, ws1, toks->scale[i0][kg],
                               toks->scale[i0][kg + 1U], toks->sum[i0][kg], toks->sum[i0][kg + 1U]);
    *f1 = int4_mr8_update_facc(*f1, s0123_1, s4567_1, ws0, ws1, toks->scale[i1][kg],
                               toks->scale[i1][kg + 1U], toks->sum[i1][kg], toks->sum[i1][kg + 1U]);
}

inline void int4_prefetch_rows8(const uint8_t* const* c_rows, uint32_t k_off, uint32_t k,
                                bool do_prefetch) noexcept {
    if (do_prefetch && ((k_off + kInt4PrefetchAheadElems) < k)) {
        const uint32_t pf_off = (k_off + kInt4PrefetchAheadElems) / 2U;
        for (uint32_t r = 0U; r < 8U; ++r) {
            _mm_prefetch(reinterpret_cast<const char*>(c_rows[r] + pf_off), _MM_HINT_T0);
        }
    }
}

void int4_mr8_kloop_nt1(const uint8_t* const* c_rows, const uint16_t* scale_base,
                        const TokenActPtrs* toks, uint32_t tb, uint32_t k_start, uint32_t k_end,
                        uint32_t k, bool do_prefetch, float* acc0) noexcept {
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    __m256 f0 = _mm256_load_ps(acc0);
    for (uint32_t k_off = k_start; k_off < k_end; k_off += 64U) {
        const uint32_t kg = k_off / 32U;
        const uint32_t byte_off = k_off / 2U;
        int4_prefetch_rows8(c_rows, k_off, k, do_prefetch);

        const uint16_t* const sp0 = scale_base + (static_cast<size_t>(kg) * 64U);
        const __m256 ws0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp0)));
        const __m256 ws1 =
            _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp0 + 64U)));

        const __m256i a0_e =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(toks->act[tb] + k_off));
        const __m256i a0_o =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(toks->act[tb] + k_off + 32U));
        const __m256i s0123 = int4_sum4_single_tok(c_rows, byte_off, a0_e, a0_o, mask_0f);
        const __m256i s4567 = int4_sum4_single_tok(c_rows + 4U, byte_off, a0_e, a0_o, mask_0f);
        f0 = int4_mr8_update_facc(f0, s0123, s4567, ws0, ws1, toks->scale[tb][kg],
                                  toks->scale[tb][kg + 1U], toks->sum[tb][kg],
                                  toks->sum[tb][kg + 1U]);
    }
    _mm256_store_ps(acc0, f0);
}

void int4_mr8_kloop_nt2(const uint8_t* const* c_rows, const uint16_t* scale_base,
                        const TokenActPtrs* toks, uint32_t tb, uint32_t k_start, uint32_t k_end,
                        uint32_t k, bool do_prefetch, float (*acc)[8]) noexcept {
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    __m256 f0 = _mm256_load_ps(acc[0]);
    __m256 f1 = _mm256_load_ps(acc[1]);
    for (uint32_t k_off = k_start; k_off < k_end; k_off += 64U) {
        const uint32_t kg = k_off / 32U;
        const uint32_t byte_off = k_off / 2U;
        int4_prefetch_rows8(c_rows, k_off, k, do_prefetch);

        const uint16_t* const sp0 = scale_base + (static_cast<size_t>(kg) * 64U);
        const __m256 ws0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp0)));
        const __m256 ws1 =
            _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp0 + 64U)));
        int4_mr8_pair_step(c_rows, byte_off, k_off, kg, toks, tb, tb + 1U, ws0, ws1, mask_0f, &f0,
                           &f1);
    }
    _mm256_store_ps(acc[0], f0);
    _mm256_store_ps(acc[1], f1);
}

void int4_mr8_kloop_nt4(const uint8_t* const* c_rows, const uint16_t* scale_base,
                        const TokenActPtrs* toks, uint32_t tb, uint32_t k_start, uint32_t k_end,
                        uint32_t k, bool do_prefetch, float (*acc)[8]) noexcept {
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    __m256 f0 = _mm256_load_ps(acc[0]);
    __m256 f1 = _mm256_load_ps(acc[1]);
    __m256 f2 = _mm256_load_ps(acc[2]);
    __m256 f3 = _mm256_load_ps(acc[3]);
    for (uint32_t k_off = k_start; k_off < k_end; k_off += 64U) {
        const uint32_t kg = k_off / 32U;
        const uint32_t byte_off = k_off / 2U;
        int4_prefetch_rows8(c_rows, k_off, k, do_prefetch);

        const uint16_t* const sp0 = scale_base + (static_cast<size_t>(kg) * 64U);
        const __m256 ws0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp0)));
        const __m256 ws1 =
            _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp0 + 64U)));
        int4_mr8_pair_step(c_rows, byte_off, k_off, kg, toks, tb, tb + 1U, ws0, ws1, mask_0f, &f0,
                           &f1);
        int4_mr8_pair_step(c_rows, byte_off, k_off, kg, toks, tb + 2U, tb + 3U, ws0, ws1, mask_0f,
                           &f2, &f3);
    }
    _mm256_store_ps(acc[0], f0);
    _mm256_store_ps(acc[1], f1);
    _mm256_store_ps(acc[2], f2);
    _mm256_store_ps(acc[3], f3);
}

void int4_mr8_kloop_nt8(const uint8_t* const* c_rows, const uint16_t* scale_base,
                        const TokenActPtrs* toks, uint32_t tb, uint32_t k_start, uint32_t k_end,
                        uint32_t k, bool do_prefetch, float (*acc)[8]) noexcept {
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    __m256 f0 = _mm256_load_ps(acc[0]);
    __m256 f1 = _mm256_load_ps(acc[1]);
    __m256 f2 = _mm256_load_ps(acc[2]);
    __m256 f3 = _mm256_load_ps(acc[3]);
    __m256 f4 = _mm256_load_ps(acc[4]);
    __m256 f5 = _mm256_load_ps(acc[5]);
    __m256 f6 = _mm256_load_ps(acc[6]);
    __m256 f7 = _mm256_load_ps(acc[7]);
    for (uint32_t k_off = k_start; k_off < k_end; k_off += 64U) {
        const uint32_t kg = k_off / 32U;
        const uint32_t byte_off = k_off / 2U;
        int4_prefetch_rows8(c_rows, k_off, k, do_prefetch);

        const uint16_t* const sp0 = scale_base + (static_cast<size_t>(kg) * 64U);
        const __m256 ws0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp0)));
        const __m256 ws1 =
            _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp0 + 64U)));
        int4_mr8_pair_step(c_rows, byte_off, k_off, kg, toks, tb, tb + 1U, ws0, ws1, mask_0f, &f0,
                           &f1);
        int4_mr8_pair_step(c_rows, byte_off, k_off, kg, toks, tb + 2U, tb + 3U, ws0, ws1, mask_0f,
                           &f2, &f3);
        int4_mr8_pair_step(c_rows, byte_off, k_off, kg, toks, tb + 4U, tb + 5U, ws0, ws1, mask_0f,
                           &f4, &f5);
        int4_mr8_pair_step(c_rows, byte_off, k_off, kg, toks, tb + 6U, tb + 7U, ws0, ws1, mask_0f,
                           &f6, &f7);
    }
    _mm256_store_ps(acc[0], f0);
    _mm256_store_ps(acc[1], f1);
    _mm256_store_ps(acc[2], f2);
    _mm256_store_ps(acc[3], f3);
    _mm256_store_ps(acc[4], f4);
    _mm256_store_ps(acc[5], f5);
    _mm256_store_ps(acc[6], f6);
    _mm256_store_ps(acc[7], f7);
}

inline __m128i int4_sum4_tail_single_tok(const uint8_t* const* c_rows, uint32_t byte_off,
                                         __m256i a32, __m128i mask_0f_128) noexcept {
    const __m128i w0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c_rows[0] + byte_off));
    const __m256i d0 =
        dot_single_u8_s8(_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(w0, 4), mask_0f_128),
                                          _mm_and_si128(w0, mask_0f_128)),
                         a32);

    const __m128i w1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c_rows[1] + byte_off));
    const __m256i d1 =
        dot_single_u8_s8(_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(w1, 4), mask_0f_128),
                                          _mm_and_si128(w1, mask_0f_128)),
                         a32);

    const __m128i w2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c_rows[2] + byte_off));
    const __m256i d2 =
        dot_single_u8_s8(_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(w2, 4), mask_0f_128),
                                          _mm_and_si128(w2, mask_0f_128)),
                         a32);

    const __m128i w3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c_rows[3] + byte_off));
    const __m256i d3 =
        dot_single_u8_s8(_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(w3, 4), mask_0f_128),
                                          _mm_and_si128(w3, mask_0f_128)),
                         a32);

    return reduce4_g32_single(d0, d1, d2, d3);
}

void int4_store_rows8(float* dst, __m256 val, const float* acc_weights,
                      uint32_t t_global) noexcept {
    if (acc_weights != nullptr) {
        const __m256 cur = _mm256_loadu_ps(dst);
        const __m256 w = _mm256_set1_ps(acc_weights[t_global]);
        _mm256_storeu_ps(dst, _mm256_fmadd_ps(w, val, cur));
    } else {
        _mm256_storeu_ps(dst, val);
    }
}

void int4_gemm_mr8_block(const CpuInt4TileArgs* args, uint32_t lr, uint32_t t_base,
                         uint32_t batch_nt) noexcept {
    const uint32_t k = args->k;
    const uint32_t k_groups = k / 32U;
    const uint32_t k64 = k & ~63U;
    const size_t row_bytes = static_cast<size_t>(k) / 2U;
    const uint32_t row0 = args->row_start + lr;
    const uint16_t* const scale_base =
        args->scales_f16 + (static_cast<size_t>(row0 / 64U) * k_groups * 64U) + (row0 % 64U);

    const uint8_t* c_rows[8];
    for (uint32_t r = 0U; r < 8U; ++r) {
        c_rows[r] = args->codes + (static_cast<size_t>(row0 + r) * row_bytes);
    }

    TokenActPtrs toks;
    for (uint32_t i = 0U; i < batch_nt; ++i) {
        const uint32_t src_t = resolve_token_id(args->src_token_ids, t_base + i);
        toks.act[i] = args->act_q8 + (static_cast<size_t>(src_t) * k);
        toks.scale[i] = args->act_scales + (static_cast<size_t>(src_t) * k_groups);
        toks.sum[i] = args->act_sums + (static_cast<size_t>(src_t) * k_groups);
    }

    alignas(32) float acc_buf[kMaxBatchTokens][8];
    const __m256 zero_f = _mm256_setzero_ps();
    for (uint32_t i = 0U; i < batch_nt; ++i) {
        _mm256_store_ps(acc_buf[i], zero_f);
    }

    if (k64 > 0U) {
        const uint32_t k_tile = (batch_nt <= 8U) ? k64 : kInt4KTileElems;
        for (uint32_t k_start = 0U; k_start < k64; k_start += k_tile) {
            const uint32_t k_end = ((k_start + k_tile) < k64) ? (k_start + k_tile) : k64;
            uint32_t tb = 0U;
            while (tb < batch_nt) {
                const uint32_t rem = batch_nt - tb;
                const bool do_prefetch = (tb == 0U);
                if (rem >= 8U) {
                    int4_mr8_kloop_nt8(c_rows, scale_base, &toks, tb, k_start, k_end, k,
                                       do_prefetch, acc_buf + tb);
                    tb += 8U;
                } else if (rem >= 4U) {
                    int4_mr8_kloop_nt4(c_rows, scale_base, &toks, tb, k_start, k_end, k,
                                       do_prefetch, acc_buf + tb);
                    tb += 4U;
                } else if (rem >= 2U) {
                    int4_mr8_kloop_nt2(c_rows, scale_base, &toks, tb, k_start, k_end, k,
                                       do_prefetch, acc_buf + tb);
                    tb += 2U;
                } else {
                    int4_mr8_kloop_nt1(c_rows, scale_base, &toks, tb, k_start, k_end, k,
                                       do_prefetch, acc_buf[tb]);
                    tb += 1U;
                }
            }
        }
    }

    if (k64 < k) {
        const uint32_t kg = k64 / 32U;
        const uint32_t byte_off = k64 / 2U;
        const __m128i mask_0f_128 = _mm_set1_epi8(0x0F);
        const uint16_t* const sp = scale_base + (static_cast<size_t>(kg) * 64U);
        const __m256 ws = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp)));

        for (uint32_t i = 0U; i < batch_nt; ++i) {
            const __m256i a32 =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(toks.act[i] + k64));
            const __m128i r0123 = int4_sum4_tail_single_tok(c_rows, byte_off, a32, mask_0f_128);
            const __m128i r4567 =
                int4_sum4_tail_single_tok(c_rows + 4U, byte_off, a32, mask_0f_128);
            const __m256i dots = _mm256_set_m128i(r4567, r0123);
            const __m256 corr =
                _mm256_cvtepi32_ps(_mm256_sub_epi32(dots, _mm256_set1_epi32(8 * toks.sum[i][kg])));
            const __m256 eff_s = _mm256_mul_ps(ws, _mm256_set1_ps(toks.scale[i][kg]));
            const __m256 cur = _mm256_load_ps(acc_buf[i]);
            _mm256_store_ps(acc_buf[i], _mm256_fmadd_ps(corr, eff_s, cur));
        }
    }

    for (uint32_t i = 0U; i < batch_nt; ++i) {
        const uint32_t dst_t = resolve_token_id(args->dst_token_ids, t_base + i);
        float* const dst = args->out_f32 +
                           (static_cast<size_t>(dst_t) * static_cast<size_t>(args->out_stride)) +
                           lr;
        int4_store_rows8(dst, _mm256_load_ps(acc_buf[i]), args->accumulate_weights, t_base + i);
    }
}

// Single-row tail ONLY for arbitrary unit-test tiles where row_count % 8 != 0.
void int4_gemm_mr1_row(const CpuInt4TileArgs* args, uint32_t lr, uint32_t t_base,
                       uint32_t batch_nt) noexcept {
    const uint32_t k = args->k;
    const uint32_t k_groups = k / 32U;
    const uint32_t k64 = k & ~63U;
    const size_t row_bytes = static_cast<size_t>(k) / 2U;
    const uint32_t row = args->row_start + lr;
    const uint8_t* const c_row = args->codes + (static_cast<size_t>(row) * row_bytes);
    const uint16_t* const scale_base =
        args->scales_f16 + (static_cast<size_t>(row / 64U) * k_groups * 64U) + (row % 64U);
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m128i mask_0f_128 = _mm_set1_epi8(0x0F);

    for (uint32_t i = 0U; i < batch_nt; ++i) {
        const uint32_t src_t = resolve_token_id(args->src_token_ids, t_base + i);
        const uint32_t dst_t = resolve_token_id(args->dst_token_ids, t_base + i);
        const int8_t* const act_tok = args->act_q8 + (static_cast<size_t>(src_t) * k);
        const float* const act_scales_tok =
            args->act_scales + (static_cast<size_t>(src_t) * k_groups);
        const int32_t* const act_sums_tok =
            args->act_sums + (static_cast<size_t>(src_t) * k_groups);

        float acc = 0.0F;
        for (uint32_t k_off = 0U; k_off < k64; k_off += 64U) {
            const uint32_t kg = k_off / 32U;
            const __m256i w =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c_row + (k_off / 2U)));
            const __m256i w_lo = _mm256_and_si256(w, mask_0f);
            const __m256i w_hi = _mm256_and_si256(_mm256_srli_epi16(w, 4), mask_0f);
            const __m256i a_e =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(act_tok + k_off));
            const __m256i a_o =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(act_tok + k_off + 32U));
            const __m256i raw = dot_pair_u8_s8(w_lo, a_e, w_hi, a_o);
            const __m256i h1 = _mm256_hadd_epi32(raw, raw);
            const __m256i h2 = _mm256_hadd_epi32(h1, h1);
            const int32_t d0 = _mm256_cvtsi256_si32(h2) - (8 * act_sums_tok[kg]);
            const int32_t d1 = _mm256_extract_epi32(h2, 4) - (8 * act_sums_tok[kg + 1U]);
            const uint16_t raw_s0 = scale_base[static_cast<size_t>(kg) * 64U];
            const uint16_t raw_s1 = scale_base[(static_cast<size_t>(kg) + 1U) * 64U];
            const float ws0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(raw_s0)));
            const float ws1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(raw_s1)));
            acc += static_cast<float>(d0) * (ws0 * act_scales_tok[kg]);
            acc += static_cast<float>(d1) * (ws1 * act_scales_tok[kg + 1U]);
        }

        if (k64 < k) {
            const uint32_t kg = k64 / 32U;
            const __m128i w16 =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(c_row + (k64 / 2U)));
            const __m256i w32 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(w16, 4), mask_0f_128),
                                                 _mm_and_si128(w16, mask_0f_128));
            const __m256i a32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(act_tok + k64));
            const int32_t d_tail =
                hsum_epi32_256(dot_single_u8_s8(w32, a32)) - (8 * act_sums_tok[kg]);
            const uint16_t raw_s = scale_base[static_cast<size_t>(kg) * 64U];
            const float ws = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(raw_s)));
            acc += static_cast<float>(d_tail) * (ws * act_scales_tok[kg]);
        }

        float* const dst = args->out_f32 +
                           (static_cast<size_t>(dst_t) * static_cast<size_t>(args->out_stride)) +
                           lr;
        if (args->accumulate_weights != nullptr) {
            *dst += args->accumulate_weights[t_base + i] * acc;
        } else {
            *dst = acc;
        }
    }
}

void int4_gemm_tile_impl(const CpuInt4TileArgs* args) noexcept {
    if (args->row_count == 0U || args->k == 0U || args->nt == 0U) {
        return;
    }

    for (uint32_t t_base = 0U; t_base < args->nt; t_base += kMaxBatchTokens) {
        const uint32_t batch_nt =
            ((t_base + kMaxBatchTokens) <= args->nt) ? kMaxBatchTokens : (args->nt - t_base);
        uint32_t lr = 0U;
        while (lr < args->row_count) {
            const uint32_t row = args->row_start + lr;
            const uint32_t tile_rem = 64U - (row % 64U);
            const uint32_t rem = args->row_count - lr;
            const uint32_t avail = (tile_rem < rem) ? tile_rem : rem;

            if (avail >= 8U) {
                int4_gemm_mr8_block(args, lr, t_base, batch_nt);
                lr += 8U;
            } else {
                int4_gemm_mr1_row(args, lr, t_base, batch_nt);
                lr += 1U;
            }
        }
    }
}

// -----------------------------------------------------------------------------
// NVFP4_PLANES microkernels (G16 + Strip4 K-tile sub-strips + T0 prefetch)
// -----------------------------------------------------------------------------

void nvfp4_raw_dot_impl(const uint8_t* codes, const int8_t* act_q8, int32_t* dot_out,
                        uint32_t row_count, uint32_t k) noexcept {
    const uint32_t k_groups16 = k / 16U;
    const uint32_t k_atoms = k / 64U;
    const size_t row_bytes = static_cast<size_t>(k) / 2U;
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m256i lut_vec = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(kNvfp4ShiftedLut)));

    for (uint32_t r = 0U; r < row_count; ++r) {
        const uint8_t* const c_row = codes + (static_cast<size_t>(r) * row_bytes);
        int32_t* const d_row = dot_out + (static_cast<size_t>(r) * k_groups16);

        for (uint32_t k_atom = 0U; k_atom < k_atoms; ++k_atom) {
            const uint32_t k_off = k_atom * 64U;
            const __m256i w =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c_row + (k_off / 2U)));
            const __m256i w_lo = _mm256_shuffle_epi8(lut_vec, _mm256_and_si256(w, mask_0f));
            const __m256i w_hi =
                _mm256_shuffle_epi8(lut_vec, _mm256_and_si256(_mm256_srli_epi16(w, 4), mask_0f));
            const __m256i a_e =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(act_q8 + k_off));
            const __m256i a_o =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(act_q8 + k_off + 32U));
            const __m256i acc = dot_pair_u8_s8(w_lo, a_e, w_hi, a_o);
            const __m256i h = _mm256_hadd_epi32(acc, acc);
            const __m256i packed = _mm256_permute4x64_epi64(h, 0xD8);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(d_row + (static_cast<size_t>(k_atom) * 4U)),
                             _mm256_castsi256_si128(packed));
        }
    }
}

inline bool validate_nvfp4_scales_16(__m128i scales) noexcept {
    const int sign_mask = _mm_movemask_epi8(scales);
    const int nan_mask = _mm_movemask_epi8(_mm_cmpeq_epi8(scales, _mm_set1_epi8(0x7F)));
    return (static_cast<uint32_t>(sign_mask) | static_cast<uint32_t>(nan_mask)) == 0U;
}

inline void decode_nvfp4_scales_16(__m128i scales, __m256* w_scale_01,
                                   __m256* w_scale_23) noexcept {
    alignas(16) uint8_t sb[16];
    _mm_store_si128(reinterpret_cast<__m128i*>(sb), scales);
    *w_scale_01 = _mm256_setr_ps(kHalfUe4m3Lut[sb[0]], kHalfUe4m3Lut[sb[1]], kHalfUe4m3Lut[sb[2]],
                                 kHalfUe4m3Lut[sb[3]], kHalfUe4m3Lut[sb[4]], kHalfUe4m3Lut[sb[5]],
                                 kHalfUe4m3Lut[sb[6]], kHalfUe4m3Lut[sb[7]]);
    *w_scale_23 = _mm256_setr_ps(
        kHalfUe4m3Lut[sb[8]], kHalfUe4m3Lut[sb[9]], kHalfUe4m3Lut[sb[10]], kHalfUe4m3Lut[sb[11]],
        kHalfUe4m3Lut[sb[12]], kHalfUe4m3Lut[sb[13]], kHalfUe4m3Lut[sb[14]], kHalfUe4m3Lut[sb[15]]);
}

inline __m256 load_nvfp4_act_scale_256(const float* act_scales_g16_tok, uint32_t k_atom) noexcept {
    const __m128 s4 = _mm_loadu_ps(act_scales_g16_tok + (static_cast<size_t>(k_atom) * 4U));
    return _mm256_set_m128(s4, s4);
}

inline __m256i load_nvfp4_bias12_256(const int32_t* act_sums_tok, uint32_t k_atom) noexcept {
    const __m128i s4 = _mm_loadu_si128(
        reinterpret_cast<const __m128i*>(act_sums_tok + (static_cast<size_t>(k_atom) * 4U)));
    const __m256i s8 = _mm256_set_m128i(s4, s4);
    return _mm256_add_epi32(_mm256_slli_epi32(s8, 3), _mm256_slli_epi32(s8, 2));
}

// Reduces p01=[r0_0..3 | r1_0..3] and p23=[r2_0..3 | r3_0..3] into 128-bit [r0, r1, r2, r3].
inline __m128 hpack_nvfp4_4rows(__m256 p01, __m256 p23) noexcept {
    const __m256 t0 = _mm256_hadd_ps(p01, p23);
    const __m256 t1 = _mm256_hadd_ps(t0, t0);
    const __m128 lo = _mm256_castps256_ps128(t1);
    const __m128 hi = _mm256_extractf128_ps(t1, 1);
    return _mm_unpacklo_ps(lo, hi);
}

inline void nvfp4_prefetch_atom(const uint8_t* const* c_rows, const uint8_t* scale_row_base,
                                uint32_t k_atom, uint32_t k_atoms, bool do_prefetch) noexcept {
    if (do_prefetch && ((k_atom + kNvfp4PrefetchAheadAtoms) < k_atoms)) {
        const uint32_t pf_byte = (k_atom + kNvfp4PrefetchAheadAtoms) * 32U;
        _mm_prefetch(reinterpret_cast<const char*>(c_rows[0] + pf_byte), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(c_rows[1] + pf_byte), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(c_rows[2] + pf_byte), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(c_rows[3] + pf_byte), _MM_HINT_T0);
        _mm_prefetch(
            reinterpret_cast<const char*>(
                scale_row_base + (static_cast<size_t>(k_atom + kNvfp4PrefetchAheadAtoms) * 512U)),
            _MM_HINT_T0);
    }
}

inline void nvfp4_4row_dots_single(const uint8_t* const* c_rows, uint32_t byte_off, __m256i a_e,
                                   __m256i a_o, __m256i mask_0f, __m256i lut_vec, __m256i* v01,
                                   __m256i* v23) noexcept {
    const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c_rows[0] + byte_off));
    const __m256i d0 = dot_pair_u8_s8(
        _mm256_shuffle_epi8(lut_vec, _mm256_and_si256(w0, mask_0f)), a_e,
        _mm256_shuffle_epi8(lut_vec, _mm256_and_si256(_mm256_srli_epi16(w0, 4), mask_0f)), a_o);

    const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c_rows[1] + byte_off));
    const __m256i d1 = dot_pair_u8_s8(
        _mm256_shuffle_epi8(lut_vec, _mm256_and_si256(w1, mask_0f)), a_e,
        _mm256_shuffle_epi8(lut_vec, _mm256_and_si256(_mm256_srli_epi16(w1, 4), mask_0f)), a_o);
    *v01 = _mm256_permute4x64_epi64(_mm256_hadd_epi32(d0, d1), 0xD8);

    const __m256i w2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c_rows[2] + byte_off));
    const __m256i d2 = dot_pair_u8_s8(
        _mm256_shuffle_epi8(lut_vec, _mm256_and_si256(w2, mask_0f)), a_e,
        _mm256_shuffle_epi8(lut_vec, _mm256_and_si256(_mm256_srli_epi16(w2, 4), mask_0f)), a_o);

    const __m256i w3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c_rows[3] + byte_off));
    const __m256i d3 = dot_pair_u8_s8(
        _mm256_shuffle_epi8(lut_vec, _mm256_and_si256(w3, mask_0f)), a_e,
        _mm256_shuffle_epi8(lut_vec, _mm256_and_si256(_mm256_srli_epi16(w3, 4), mask_0f)), a_o);
    *v23 = _mm256_permute4x64_epi64(_mm256_hadd_epi32(d2, d3), 0xD8);
}

inline void nvfp4_4row_dots_pair(const uint8_t* const* c_rows, uint32_t byte_off, __m256i a0_e,
                                 __m256i a0_o, __m256i a1_e, __m256i a1_o, __m256i mask_0f,
                                 __m256i lut_vec, __m256i* v01_0, __m256i* v23_0, __m256i* v01_1,
                                 __m256i* v23_1) noexcept {
    const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c_rows[0] + byte_off));
    const __m256i w0_lo = _mm256_shuffle_epi8(lut_vec, _mm256_and_si256(w0, mask_0f));
    const __m256i w0_hi =
        _mm256_shuffle_epi8(lut_vec, _mm256_and_si256(_mm256_srli_epi16(w0, 4), mask_0f));
    const __m256i d0_0 = dot_pair_u8_s8(w0_lo, a0_e, w0_hi, a0_o);
    const __m256i d0_1 = dot_pair_u8_s8(w0_lo, a1_e, w0_hi, a1_o);

    const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c_rows[1] + byte_off));
    const __m256i w1_lo = _mm256_shuffle_epi8(lut_vec, _mm256_and_si256(w1, mask_0f));
    const __m256i w1_hi =
        _mm256_shuffle_epi8(lut_vec, _mm256_and_si256(_mm256_srli_epi16(w1, 4), mask_0f));
    *v01_0 = _mm256_permute4x64_epi64(
        _mm256_hadd_epi32(d0_0, dot_pair_u8_s8(w1_lo, a0_e, w1_hi, a0_o)), 0xD8);
    *v01_1 = _mm256_permute4x64_epi64(
        _mm256_hadd_epi32(d0_1, dot_pair_u8_s8(w1_lo, a1_e, w1_hi, a1_o)), 0xD8);

    const __m256i w2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c_rows[2] + byte_off));
    const __m256i w2_lo = _mm256_shuffle_epi8(lut_vec, _mm256_and_si256(w2, mask_0f));
    const __m256i w2_hi =
        _mm256_shuffle_epi8(lut_vec, _mm256_and_si256(_mm256_srli_epi16(w2, 4), mask_0f));
    const __m256i d2_0 = dot_pair_u8_s8(w2_lo, a0_e, w2_hi, a0_o);
    const __m256i d2_1 = dot_pair_u8_s8(w2_lo, a1_e, w2_hi, a1_o);

    const __m256i w3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c_rows[3] + byte_off));
    const __m256i w3_lo = _mm256_shuffle_epi8(lut_vec, _mm256_and_si256(w3, mask_0f));
    const __m256i w3_hi =
        _mm256_shuffle_epi8(lut_vec, _mm256_and_si256(_mm256_srli_epi16(w3, 4), mask_0f));
    *v23_0 = _mm256_permute4x64_epi64(
        _mm256_hadd_epi32(d2_0, dot_pair_u8_s8(w3_lo, a0_e, w3_hi, a0_o)), 0xD8);
    *v23_1 = _mm256_permute4x64_epi64(
        _mm256_hadd_epi32(d2_1, dot_pair_u8_s8(w3_lo, a1_e, w3_hi, a1_o)), 0xD8);
}

inline void nvfp4_strip_pair_step(const uint8_t* const* c_rows, uint32_t byte_off, uint32_t k_off,
                                  uint32_t k_atom, const TokenActPtrs* toks, uint32_t i0,
                                  uint32_t i1, __m256 ws01, __m256 ws23, __m256i mask_0f,
                                  __m256i lut_vec, __m256* f01_0, __m256* f23_0, __m256* f01_1,
                                  __m256* f23_1) noexcept {
    const __m256i a0_e =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(toks->act[i0] + k_off));
    const __m256i a0_o =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(toks->act[i0] + k_off + 32U));
    const __m256i a1_e =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(toks->act[i1] + k_off));
    const __m256i a1_o =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(toks->act[i1] + k_off + 32U));

    __m256i v01_0;
    __m256i v23_0;
    __m256i v01_1;
    __m256i v23_1;
    nvfp4_4row_dots_pair(c_rows, byte_off, a0_e, a0_o, a1_e, a1_o, mask_0f, lut_vec, &v01_0, &v23_0,
                         &v01_1, &v23_1);

    const __m256i b12_0 = load_nvfp4_bias12_256(toks->sum[i0], k_atom);
    const __m256 as_0 = load_nvfp4_act_scale_256(toks->scale[i0], k_atom);
    *f01_0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(v01_0, b12_0)),
                             _mm256_mul_ps(ws01, as_0), *f01_0);
    *f23_0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(v23_0, b12_0)),
                             _mm256_mul_ps(ws23, as_0), *f23_0);

    const __m256i b12_1 = load_nvfp4_bias12_256(toks->sum[i1], k_atom);
    const __m256 as_1 = load_nvfp4_act_scale_256(toks->scale[i1], k_atom);
    *f01_1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(v01_1, b12_1)),
                             _mm256_mul_ps(ws01, as_1), *f01_1);
    *f23_1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(v23_1, b12_1)),
                             _mm256_mul_ps(ws23, as_1), *f23_1);
}

inline void nvfp4_store_4strided(const CpuNvfp4TileArgs* args, uint32_t lr_base, uint32_t t_global,
                                 __m128 vals) noexcept {
    alignas(16) float out4[4];
    const float mult = (args->accumulate_weights != nullptr)
                           ? (args->global_scale * args->accumulate_weights[t_global])
                           : args->global_scale;
    _mm_store_ps(out4, _mm_mul_ps(vals, _mm_set1_ps(mult)));

    const uint32_t dst_t = resolve_token_id(args->dst_token_ids, t_global);
    float* const out_tok = args->out_f32 +
                           (static_cast<size_t>(dst_t) * static_cast<size_t>(args->out_stride)) +
                           lr_base;
    if (args->accumulate_weights != nullptr) {
        out_tok[0] += out4[0];
        out_tok[32] += out4[1];
        out_tok[64] += out4[2];
        out_tok[96] += out4[3];
    } else {
        out_tok[0] = out4[0];
        out_tok[32] = out4[1];
        out_tok[64] = out4[2];
        out_tok[96] = out4[3];
    }
}

bool nvfp4_strip_kloop_nt1(const uint8_t* const* c_rows, const uint8_t* scale_row_base,
                           const TokenActPtrs* toks, uint32_t tb, uint32_t ka_start,
                           uint32_t ka_end, uint32_t k_atoms, bool first_strip, float* acc01,
                           float* acc23) noexcept {
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m256i lut_vec = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(kNvfp4ShiftedLut)));
    __m256 f01 = _mm256_load_ps(acc01);
    __m256 f23 = _mm256_load_ps(acc23);

    for (uint32_t k_atom = ka_start; k_atom < ka_end; ++k_atom) {
        nvfp4_prefetch_atom(c_rows, scale_row_base, k_atom, k_atoms, first_strip);
        const __m128i scales16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
            scale_row_base + (static_cast<size_t>(k_atom) * 512U)));
        if (first_strip && !validate_nvfp4_scales_16(scales16)) {
            return false;
        }
        __m256 ws01;
        __m256 ws23;
        decode_nvfp4_scales_16(scales16, &ws01, &ws23);

        const uint32_t k_off = k_atom * 64U;
        const __m256i a_e =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(toks->act[tb] + k_off));
        const __m256i a_o =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(toks->act[tb] + k_off + 32U));
        __m256i v01;
        __m256i v23;
        nvfp4_4row_dots_single(c_rows, k_atom * 32U, a_e, a_o, mask_0f, lut_vec, &v01, &v23);

        const __m256i b12 = load_nvfp4_bias12_256(toks->sum[tb], k_atom);
        const __m256 as = load_nvfp4_act_scale_256(toks->scale[tb], k_atom);
        f01 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(v01, b12)),
                              _mm256_mul_ps(ws01, as), f01);
        f23 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(v23, b12)),
                              _mm256_mul_ps(ws23, as), f23);
    }

    _mm256_store_ps(acc01, f01);
    _mm256_store_ps(acc23, f23);
    return true;
}

bool nvfp4_strip_kloop_nt2(const uint8_t* const* c_rows, const uint8_t* scale_row_base,
                           const TokenActPtrs* toks, uint32_t tb, uint32_t ka_start,
                           uint32_t ka_end, uint32_t k_atoms, bool first_strip, float (*acc01)[8],
                           float (*acc23)[8]) noexcept {
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m256i lut_vec = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(kNvfp4ShiftedLut)));
    __m256 f01_0 = _mm256_load_ps(acc01[0]);
    __m256 f23_0 = _mm256_load_ps(acc23[0]);
    __m256 f01_1 = _mm256_load_ps(acc01[1]);
    __m256 f23_1 = _mm256_load_ps(acc23[1]);

    for (uint32_t k_atom = ka_start; k_atom < ka_end; ++k_atom) {
        nvfp4_prefetch_atom(c_rows, scale_row_base, k_atom, k_atoms, first_strip);
        const __m128i scales16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
            scale_row_base + (static_cast<size_t>(k_atom) * 512U)));
        if (first_strip && !validate_nvfp4_scales_16(scales16)) {
            return false;
        }
        __m256 ws01;
        __m256 ws23;
        decode_nvfp4_scales_16(scales16, &ws01, &ws23);

        nvfp4_strip_pair_step(c_rows, k_atom * 32U, k_atom * 64U, k_atom, toks, tb, tb + 1U, ws01,
                              ws23, mask_0f, lut_vec, &f01_0, &f23_0, &f01_1, &f23_1);
    }

    _mm256_store_ps(acc01[0], f01_0);
    _mm256_store_ps(acc23[0], f23_0);
    _mm256_store_ps(acc01[1], f01_1);
    _mm256_store_ps(acc23[1], f23_1);
    return true;
}

bool nvfp4_strip_kloop_nt4(const uint8_t* const* c_rows, const uint8_t* scale_row_base,
                           const TokenActPtrs* toks, uint32_t tb, uint32_t ka_start,
                           uint32_t ka_end, uint32_t k_atoms, bool first_strip, float (*acc01)[8],
                           float (*acc23)[8]) noexcept {
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m256i lut_vec = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(kNvfp4ShiftedLut)));
    __m256 f01_0 = _mm256_load_ps(acc01[0]);
    __m256 f23_0 = _mm256_load_ps(acc23[0]);
    __m256 f01_1 = _mm256_load_ps(acc01[1]);
    __m256 f23_1 = _mm256_load_ps(acc23[1]);
    __m256 f01_2 = _mm256_load_ps(acc01[2]);
    __m256 f23_2 = _mm256_load_ps(acc23[2]);
    __m256 f01_3 = _mm256_load_ps(acc01[3]);
    __m256 f23_3 = _mm256_load_ps(acc23[3]);

    for (uint32_t k_atom = ka_start; k_atom < ka_end; ++k_atom) {
        nvfp4_prefetch_atom(c_rows, scale_row_base, k_atom, k_atoms, first_strip);
        const __m128i scales16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
            scale_row_base + (static_cast<size_t>(k_atom) * 512U)));
        if (first_strip && !validate_nvfp4_scales_16(scales16)) {
            return false;
        }
        __m256 ws01;
        __m256 ws23;
        decode_nvfp4_scales_16(scales16, &ws01, &ws23);

        const uint32_t k_off = k_atom * 64U;
        const uint32_t byte_off = k_atom * 32U;
        nvfp4_strip_pair_step(c_rows, byte_off, k_off, k_atom, toks, tb, tb + 1U, ws01, ws23,
                              mask_0f, lut_vec, &f01_0, &f23_0, &f01_1, &f23_1);
        nvfp4_strip_pair_step(c_rows, byte_off, k_off, k_atom, toks, tb + 2U, tb + 3U, ws01, ws23,
                              mask_0f, lut_vec, &f01_2, &f23_2, &f01_3, &f23_3);
    }

    _mm256_store_ps(acc01[0], f01_0);
    _mm256_store_ps(acc23[0], f23_0);
    _mm256_store_ps(acc01[1], f01_1);
    _mm256_store_ps(acc23[1], f23_1);
    _mm256_store_ps(acc01[2], f01_2);
    _mm256_store_ps(acc23[2], f23_2);
    _mm256_store_ps(acc01[3], f01_3);
    _mm256_store_ps(acc23[3], f23_3);
    return true;
}

bool nvfp4_4row_strip4_ktile(const CpuNvfp4TileArgs* args, const uint8_t* const* c_rows,
                             const uint8_t* scale_row_base, uint32_t lr_base, uint32_t t_base,
                             uint32_t batch_nt, const TokenActPtrs* toks) noexcept {
    const uint32_t k_atoms = args->k / 64U;

    alignas(32) float acc01_buf[kMaxBatchTokens][8];
    alignas(32) float acc23_buf[kMaxBatchTokens][8];
    const __m256 zero_f = _mm256_setzero_ps();
    for (uint32_t i = 0U; i < batch_nt; ++i) {
        _mm256_store_ps(acc01_buf[i], zero_f);
        _mm256_store_ps(acc23_buf[i], zero_f);
    }

    const uint32_t k_tile_atoms = (batch_nt <= 4U) ? k_atoms : kNvfp4KTileAtoms;
    for (uint32_t ka_start = 0U; ka_start < k_atoms; ka_start += k_tile_atoms) {
        const uint32_t ka_end =
            ((ka_start + k_tile_atoms) < k_atoms) ? (ka_start + k_tile_atoms) : k_atoms;
        uint32_t tb = 0U;
        while (tb < batch_nt) {
            const uint32_t rem = batch_nt - tb;
            const bool first_strip = (tb == 0U);
            bool ok = false;
            if (rem >= 4U) {
                ok = nvfp4_strip_kloop_nt4(c_rows, scale_row_base, toks, tb, ka_start, ka_end,
                                           k_atoms, first_strip, acc01_buf + tb, acc23_buf + tb);
                tb += 4U;
            } else if (rem >= 2U) {
                ok = nvfp4_strip_kloop_nt2(c_rows, scale_row_base, toks, tb, ka_start, ka_end,
                                           k_atoms, first_strip, acc01_buf + tb, acc23_buf + tb);
                tb += 2U;
            } else {
                ok = nvfp4_strip_kloop_nt1(c_rows, scale_row_base, toks, tb, ka_start, ka_end,
                                           k_atoms, first_strip, acc01_buf[tb], acc23_buf[tb]);
                tb += 1U;
            }
            if (!ok) {
                return false;
            }
        }
    }

    for (uint32_t i = 0U; i < batch_nt; ++i) {
        const __m128 r0123 =
            hpack_nvfp4_4rows(_mm256_load_ps(acc01_buf[i]), _mm256_load_ps(acc23_buf[i]));
        nvfp4_store_4strided(args, lr_base, t_base + i, r0123);
    }
    return true;
}

bool nvfp4_gemm_tile_impl(const CpuNvfp4TileArgs* args) noexcept {
    if (args->row_count == 0U || args->k == 0U || args->nt == 0U) {
        return true;
    }

    const uint32_t k = args->k;
    const uint32_t k_atoms = k / 64U;
    const uint32_t k_groups16 = k / 16U;
    const size_t row_bytes = static_cast<size_t>(k) / 2U;

    for (uint32_t t_base = 0U; t_base < args->nt; t_base += kMaxBatchTokens) {
        const uint32_t batch_nt =
            ((t_base + kMaxBatchTokens) <= args->nt) ? kMaxBatchTokens : (args->nt - t_base);

        TokenActPtrs toks;
        for (uint32_t i = 0U; i < batch_nt; ++i) {
            const uint32_t src_t = resolve_token_id(args->src_token_ids, t_base + i);
            toks.act[i] = args->act_q8 + (static_cast<size_t>(src_t) * k);
            toks.scale[i] = args->act_scales_g16 + (static_cast<size_t>(src_t) * k_groups16);
            toks.sum[i] = args->act_sums_g16 + (static_cast<size_t>(src_t) * k_groups16);
        }

        for (uint32_t lr_tile = 0U; lr_tile < args->row_count; lr_tile += 128U) {
            const uint32_t tile_row_base = args->row_start + lr_tile;
            const size_t tile_scale_base =
                (static_cast<size_t>(tile_row_base / 128U) * k_atoms) * 512U;

            for (uint32_t r = 0U; r < 32U; ++r) {
                const uint32_t row0 = tile_row_base + r;
                const uint8_t* c_rows[4];
                c_rows[0] = args->codes + (static_cast<size_t>(row0) * row_bytes);
                c_rows[1] = args->codes + (static_cast<size_t>(row0 + 32U) * row_bytes);
                c_rows[2] = args->codes + (static_cast<size_t>(row0 + 64U) * row_bytes);
                c_rows[3] = args->codes + (static_cast<size_t>(row0 + 96U) * row_bytes);

                const uint8_t* const scale_row_base =
                    args->scales_ue4m3 + tile_scale_base + (static_cast<size_t>(r) * 16U);

                if (!nvfp4_4row_strip4_ktile(args, c_rows, scale_row_base, lr_tile + r, t_base,
                                             batch_nt, &toks)) {
                    return false;
                }
            }
        }
    }

    return true;
}

} // namespace

#if WARP_CPU_MOE_USE_VNNI
} // namespace warp::kernels::cpu_detail::avx2_vnni_impl
#else
} // namespace warp::kernels::cpu_detail::avx2_impl
#endif
