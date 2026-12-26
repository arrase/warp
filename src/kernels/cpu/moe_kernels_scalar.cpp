#include "cpu_moe_microkernels.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

namespace warp::kernels::cpu_detail {

namespace {

// +12 bias-shifted unsigned representation of 2 * E2M1 in [0, 24].
constexpr std::array<uint8_t, 16> kNvfp4ShiftedLut = {
    12U, 13U, 14U, 15U, 16U, 18U, 20U, 24U, 12U, 11U, 10U, 9U, 8U, 6U, 4U, 0U,
};

// Exact 0.5 * UE4M3 LUT for codes [0x00, 0x7E]; index 0x7F is guarded before access.
constexpr std::array<float, 128> kHalfUe4m3Lut = {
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

constexpr uint8_t kNvfp4ScaleMax = 0x7EU;

float f16_to_f32_scalar(uint16_t bits) noexcept {
    const uint32_t raw = bits;
    const uint32_t sign = raw >> 15U;
    const uint32_t exp = (raw >> 10U) & 0x1FU;
    const uint32_t mant = raw & 0x03FFU;

    uint32_t f32_bits = 0U;
    if (exp == 0U) {
        if (mant == 0U) {
            f32_bits = sign << 31U;
        } else {
            uint32_t m = mant;
            uint32_t shift = 0U;
            while ((m & 0x0400U) == 0U) {
                m <<= 1U;
                ++shift;
            }
            const uint32_t f32_exp = 113U - shift;
            const uint32_t f32_mant = m & 0x03FFU;
            f32_bits = (sign << 31U) | (f32_exp << 23U) | (f32_mant << 13U);
        }
    } else if (exp == 0x1FU) {
        f32_bits = (sign << 31U) | 0x7F800000U | (mant << 13U);
    } else {
        const uint32_t f32_exp = exp + (127U - 15U);
        f32_bits = (sign << 31U) | (f32_exp << 23U) | (mant << 13U);
    }

    return std::bit_cast<float>(f32_bits);
}

int32_t int4_dot_g32_scalar(const uint8_t* codes_grp, const int8_t* act_even,
                            const int8_t* act_odd) noexcept {
    int32_t dot = 0;
    for (uint32_t b = 0U; b < 16U; ++b) {
        const uint32_t packed = codes_grp[b];
        const auto lo = static_cast<int32_t>(packed & 0x0FU);
        const auto hi = static_cast<int32_t>(packed >> 4U);
        dot += lo * static_cast<int32_t>(act_even[b]);
        dot += hi * static_cast<int32_t>(act_odd[b]);
    }
    return dot;
}

int32_t nvfp4_dot_g16_scalar(const uint8_t* codes_grp, const int8_t* act_even,
                             const int8_t* act_odd) noexcept {
    int32_t dot = 0;
    for (uint32_t b = 0U; b < 8U; ++b) {
        const uint32_t packed = codes_grp[b];
        const auto u_lo = static_cast<int32_t>(kNvfp4ShiftedLut[packed & 0x0FU]);
        const auto u_hi = static_cast<int32_t>(kNvfp4ShiftedLut[packed >> 4U]);
        dot += u_lo * static_cast<int32_t>(act_even[b]);
        dot += u_hi * static_cast<int32_t>(act_odd[b]);
    }
    return dot;
}

uint32_t resolve_token_id(const uint8_t* ids, uint32_t t) noexcept {
    return (ids != nullptr) ? static_cast<uint32_t>(ids[t]) : t;
}

size_t int4_scale_index(uint32_t row, uint32_t kg, uint32_t k_groups) noexcept {
    const auto tile = static_cast<size_t>(row / 64U);
    const auto in_tile = static_cast<size_t>(row % 64U);
    return (((tile * k_groups) + kg) * 64U) + in_tile;
}

size_t nvfp4_scale_index(uint32_t row, uint32_t k_atom, size_t sub, uint32_t k_atoms) noexcept {
    const auto row_tile = static_cast<size_t>(row / 128U);
    const auto in_tile_row = static_cast<size_t>(row % 128U);
    const size_t tile_base = ((row_tile * k_atoms) + k_atom) * 512U;
    return tile_base + ((in_tile_row % 32U) * 16U) + ((in_tile_row / 32U) * 4U) + sub;
}

[[nodiscard]] bool validate_nvfp4_row_scales(const uint8_t* scales_ue4m3, uint32_t row,
                                             uint32_t k_atoms) noexcept {
    for (uint32_t k_atom = 0U; k_atom < k_atoms; ++k_atom) {
        for (size_t sub = 0U; sub < 4U; ++sub) {
            if (scales_ue4m3[nvfp4_scale_index(row, k_atom, sub, k_atoms)] > kNvfp4ScaleMax) {
                return false;
            }
        }
    }
    return true;
}

[[nodiscard]] float nvfp4_dot_row_token_scalar(const CpuNvfp4TileArgs& args,
                                               const uint8_t* codes_row, uint32_t row,
                                               uint32_t src_t) noexcept {
    const uint32_t k_groups16 = args.k / 16U;
    const uint32_t k_atoms = args.k / 64U;
    const int8_t* const act_tok = args.act_q8 + (static_cast<size_t>(src_t) * args.k);
    const float* const act_scales_tok =
        args.act_scales_g16 + (static_cast<size_t>(src_t) * k_groups16);
    const int32_t* const act_sums_tok =
        args.act_sums_g16 + (static_cast<size_t>(src_t) * k_groups16);

    float acc = 0.0F;
    for (uint32_t k_atom = 0U; k_atom < k_atoms; ++k_atom) {
        const uint32_t k_off = k_atom * 64U;
        const uint8_t* const c_atom = codes_row + (static_cast<size_t>(k_off) / 2U);
        const int8_t* const a_even = act_tok + k_off;
        const int8_t* const a_odd = act_tok + k_off + 32U;

        for (size_t sub = 0U; sub < 4U; ++sub) {
            const size_t g16 = (static_cast<size_t>(k_atom) * 4U) + sub;
            const uint8_t s_byte = args.scales_ue4m3[nvfp4_scale_index(row, k_atom, sub, k_atoms)];
            const float w_scale = kHalfUe4m3Lut[s_byte];
            const float a_scale = act_scales_tok[g16];
            const int32_t raw_dot =
                nvfp4_dot_g16_scalar(c_atom + (sub * 8U), a_even + (sub * 8U), a_odd + (sub * 8U));
            const int32_t dot_centered = raw_dot - (12 * act_sums_tok[g16]);
            acc += static_cast<float>(dot_centered) * (w_scale * a_scale);
        }
    }
    return acc;
}

} // namespace

void cpu_moe_int4_raw_dot_scalar(const uint8_t* codes, const int8_t* act_q8, int32_t* dot_out,
                                 uint32_t row_count, uint32_t k) noexcept {
    const uint32_t k_groups = k / 32U;
    const size_t row_bytes = static_cast<size_t>(k) / 2U;
    const uint32_t k64 = k & ~63U;

    for (uint32_t r = 0U; r < row_count; ++r) {
        const uint8_t* const codes_row = codes + (static_cast<size_t>(r) * row_bytes);
        int32_t* const out_row = dot_out + (static_cast<size_t>(r) * k_groups);

        for (uint32_t k_off = 0U; k_off < k64; k_off += 64U) {
            const uint32_t kg = k_off / 32U;
            const uint8_t* const c0 = codes_row + (static_cast<size_t>(k_off) / 2U);
            const int8_t* const a_even = act_q8 + k_off;
            const int8_t* const a_odd = act_q8 + k_off + 32U;
            out_row[kg] = int4_dot_g32_scalar(c0, a_even, a_odd);
            out_row[kg + 1U] = int4_dot_g32_scalar(c0 + 16U, a_even + 16U, a_odd + 16U);
        }

        if (k64 < k) {
            const uint32_t kg = k64 / 32U;
            const uint8_t* const c_tail = codes_row + (static_cast<size_t>(k64) / 2U);
            out_row[kg] = int4_dot_g32_scalar(c_tail, act_q8 + k64, act_q8 + k64 + 16U);
        }
    }
}

void cpu_moe_int4_gemm_tile_scalar(const CpuInt4TileArgs* args) noexcept {
    const uint32_t row_count = args->row_count;
    const uint32_t k = args->k;
    const uint32_t nt = args->nt;
    if (row_count == 0U || k == 0U || nt == 0U) {
        return;
    }

    const uint32_t k_groups = k / 32U;
    const size_t row_bytes = static_cast<size_t>(k) / 2U;
    const uint32_t k64 = k & ~63U;

    for (uint32_t t = 0U; t < nt; ++t) {
        const uint32_t src_t = resolve_token_id(args->src_token_ids, t);
        const uint32_t dst_t = resolve_token_id(args->dst_token_ids, t);
        const int8_t* const act_tok = args->act_q8 + (static_cast<size_t>(src_t) * k);
        const float* const act_scales_tok =
            args->act_scales + (static_cast<size_t>(src_t) * k_groups);
        const int32_t* const act_sums_tok =
            args->act_sums + (static_cast<size_t>(src_t) * k_groups);
        float* const out_tok =
            args->out_f32 + (static_cast<size_t>(dst_t) * static_cast<size_t>(args->out_stride));

        for (uint32_t lr = 0U; lr < row_count; ++lr) {
            const uint32_t row = args->row_start + lr;
            const uint8_t* const codes_row = args->codes + (static_cast<size_t>(row) * row_bytes);
            float acc = 0.0F;

            for (uint32_t k_off = 0U; k_off < k64; k_off += 64U) {
                const uint32_t kg = k_off / 32U;
                const uint8_t* const c0 = codes_row + (static_cast<size_t>(k_off) / 2U);
                const int8_t* const a_even = act_tok + k_off;
                const int8_t* const a_odd = act_tok + k_off + 32U;

                const int32_t d0 = int4_dot_g32_scalar(c0, a_even, a_odd) - (8 * act_sums_tok[kg]);
                const float ws0 =
                    f16_to_f32_scalar(args->scales_f16[int4_scale_index(row, kg, k_groups)]);
                acc += static_cast<float>(d0) * (ws0 * act_scales_tok[kg]);

                const int32_t d1 = int4_dot_g32_scalar(c0 + 16U, a_even + 16U, a_odd + 16U) -
                                   (8 * act_sums_tok[kg + 1U]);
                const float ws1 =
                    f16_to_f32_scalar(args->scales_f16[int4_scale_index(row, kg + 1U, k_groups)]);
                acc += static_cast<float>(d1) * (ws1 * act_scales_tok[kg + 1U]);
            }

            if (k64 < k) {
                const uint32_t kg = k64 / 32U;
                const uint8_t* const c_tail = codes_row + (static_cast<size_t>(k64) / 2U);
                const int32_t d_tail =
                    int4_dot_g32_scalar(c_tail, act_tok + k64, act_tok + k64 + 16U) -
                    (8 * act_sums_tok[kg]);
                const float ws_tail =
                    f16_to_f32_scalar(args->scales_f16[int4_scale_index(row, kg, k_groups)]);
                acc += static_cast<float>(d_tail) * (ws_tail * act_scales_tok[kg]);
            }

            if (args->accumulate_weights != nullptr) {
                out_tok[lr] += args->accumulate_weights[t] * acc;
            } else {
                out_tok[lr] = acc;
            }
        }
    }
}

void cpu_moe_nvfp4_raw_dot_scalar(const uint8_t* codes, const int8_t* act_q8, int32_t* dot_out,
                                  uint32_t row_count, uint32_t k) noexcept {
    const uint32_t k_groups16 = k / 16U;
    const uint32_t k_atoms = k / 64U;
    const size_t row_bytes = static_cast<size_t>(k) / 2U;

    for (uint32_t r = 0U; r < row_count; ++r) {
        const uint8_t* const codes_row = codes + (static_cast<size_t>(r) * row_bytes);
        int32_t* const out_row = dot_out + (static_cast<size_t>(r) * k_groups16);

        for (uint32_t k_atom = 0U; k_atom < k_atoms; ++k_atom) {
            const uint32_t k_off = k_atom * 64U;
            const uint8_t* const c_atom = codes_row + (static_cast<size_t>(k_off) / 2U);
            const int8_t* const a_even = act_q8 + k_off;
            const int8_t* const a_odd = act_q8 + k_off + 32U;

            for (size_t sub = 0U; sub < 4U; ++sub) {
                out_row[(static_cast<size_t>(k_atom) * 4U) + sub] = nvfp4_dot_g16_scalar(
                    c_atom + (sub * 8U), a_even + (sub * 8U), a_odd + (sub * 8U));
            }
        }
    }
}

bool cpu_moe_nvfp4_gemm_tile_scalar(const CpuNvfp4TileArgs* args) noexcept {
    const uint32_t row_count = args->row_count;
    const uint32_t k = args->k;
    const uint32_t nt = args->nt;
    if (row_count == 0U || k == 0U || nt == 0U) {
        return true;
    }

    const uint32_t k_atoms = k / 64U;
    const size_t row_bytes = static_cast<size_t>(k) / 2U;

    for (uint32_t lr = 0U; lr < row_count; ++lr) {
        const uint32_t row = args->row_start + lr;
        const uint8_t* const codes_row = args->codes + (static_cast<size_t>(row) * row_bytes);
        if (!validate_nvfp4_row_scales(args->scales_ue4m3, row, k_atoms)) {
            return false;
        }

        for (uint32_t t = 0U; t < nt; ++t) {
            const uint32_t src_t = resolve_token_id(args->src_token_ids, t);
            const uint32_t dst_t = resolve_token_id(args->dst_token_ids, t);
            float* const out_tok = args->out_f32 + (static_cast<size_t>(dst_t) *
                                                    static_cast<size_t>(args->out_stride));
            const float val =
                nvfp4_dot_row_token_scalar(*args, codes_row, row, src_t) * args->global_scale;
            if (args->accumulate_weights != nullptr) {
                out_tok[lr] += args->accumulate_weights[t] * val;
            } else {
                out_tok[lr] = val;
            }
        }
    }

    return true;
}

} // namespace warp::kernels::cpu_detail
