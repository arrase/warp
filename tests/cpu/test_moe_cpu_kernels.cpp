#include "warp/cpu_isa.hpp"
#include "warp/kernels/cpu_moe.hpp"
#include "warp/moe_layout.hpp"
#include "warp/safetensors.hpp"
#include "warp/warp_format.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numbers>
#include <span>
#include <utility>
#include <vector>

namespace warp::kernels {
namespace {

constexpr float kOutputSentinel = 1234.567F;
constexpr int32_t kDotSentinel = 0x5A5A5A5A;

constexpr std::array<double, 16U> kE2m1DecodeF64 = {
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
};

constexpr std::array<uint8_t, 16U> kNvfp4ShiftedU8 = {
    12U, 13U, 14U, 15U, 16U, 18U, 20U, 24U, 12U, 11U, 10U, 9U, 8U, 6U, 4U, 0U,
};

[[nodiscard]] uint32_t xorshift32(uint32_t& state) noexcept {
    state ^= state << 13U;
    state ^= state >> 17U;
    state ^= state << 5U;
    return state;
}

[[nodiscard]] float rand_f32(uint32_t& state, float lo, float hi) noexcept {
    const float u = static_cast<float>(xorshift32(state) & 0x00FFFFFFU) / 16777216.0F;
    return lo + ((hi - lo) * u);
}

[[nodiscard]] std::vector<CpuIsa> supported_isas() {
    std::vector<CpuIsa> isas{CpuIsa::SSE2};
    if (cpu_moe_isa_supported(CpuIsa::AVX2)) {
        isas.push_back(CpuIsa::AVX2);
    }
    if (cpu_moe_isa_supported(CpuIsa::AVX2_VNNI)) {
        isas.push_back(CpuIsa::AVX2_VNNI);
    }
    return isas;
}

[[nodiscard]] double gelu_pytorch_tanh_f64(double x) noexcept {
    const double k = std::sqrt(2.0 / std::numbers::pi);
    const double inner = k * (x + (0.044715 * x * x * x));
    return 0.5 * x * (1.0 + std::tanh(inner));
}

[[nodiscard]] double silu_f64(double x) noexcept {
    if (x >= 0.0) {
        return x / (1.0 + std::exp(-x));
    }
    const double e = std::exp(x);
    return (x * e) / (1.0 + e);
}

[[nodiscard]] double cosine_similarity(std::span<const float> actual,
                                       std::span<const double> expected) noexcept {
    if (actual.size() != expected.size() || actual.empty()) {
        return -1.0;
    }
    double dot = 0.0;
    double norm_a = 0.0;
    double norm_e = 0.0;
    for (size_t i = 0U; i < actual.size(); ++i) {
        const double a = static_cast<double>(actual[i]);
        const double e = expected[i];
        if (!std::isfinite(a) || !std::isfinite(e)) {
            return -1.0;
        }
        dot += a * e;
        norm_a += a * a;
        norm_e += e * e;
    }
    if (!(norm_a > 0.0) || !(norm_e > 0.0)) {
        return -1.0;
    }
    return dot / (std::sqrt(norm_a) * std::sqrt(norm_e));
}

[[nodiscard]] double rel_l2_error(std::span<const float> actual,
                                  std::span<const double> expected) noexcept {
    if (actual.size() != expected.size() || actual.empty()) {
        return std::numeric_limits<double>::infinity();
    }
    double err_sq = 0.0;
    double ref_sq = 0.0;
    for (size_t i = 0U; i < actual.size(); ++i) {
        const double a = static_cast<double>(actual[i]);
        const double e = expected[i];
        if (!std::isfinite(a) || !std::isfinite(e)) {
            return std::numeric_limits<double>::infinity();
        }
        const double diff = a - e;
        err_sq += diff * diff;
        ref_sq += e * e;
    }
    if (!(ref_sq > 0.0)) {
        return std::numeric_limits<double>::infinity();
    }
    return std::sqrt(err_sq / ref_sq);
}

[[nodiscard]] std::vector<int32_t> oracle_int4_raw_dot(const uint8_t* codes, const int8_t* act_q8,
                                                       uint32_t row_count, uint32_t k) {
    const uint32_t k_groups = k / 32U;
    const size_t row_bytes = static_cast<size_t>(k) / 2U;
    const uint32_t k64 = k & ~63U;
    std::vector<int32_t> out(static_cast<size_t>(row_count) * k_groups, 0);

    for (uint32_t r = 0U; r < row_count; ++r) {
        const uint8_t* const c_row = codes + (static_cast<size_t>(r) * row_bytes);
        int32_t* const d_row = out.data() + (static_cast<size_t>(r) * k_groups);
        for (uint32_t k_off = 0U; k_off < k64; k_off += 64U) {
            for (uint32_t half = 0U; half < 2U; ++half) {
                int32_t acc = 0;
                const uint8_t* const c_grp =
                    c_row + (static_cast<size_t>(k_off) / 2U) + (static_cast<size_t>(half) * 16U);
                const int8_t* const a_even = act_q8 + k_off + (static_cast<size_t>(half) * 16U);
                const int8_t* const a_odd =
                    act_q8 + k_off + 32U + (static_cast<size_t>(half) * 16U);
                for (uint32_t b = 0U; b < 16U; ++b) {
                    const uint8_t packed = c_grp[b];
                    acc += static_cast<int32_t>(packed & 0x0FU) * static_cast<int32_t>(a_even[b]);
                    acc += static_cast<int32_t>(packed >> 4U) * static_cast<int32_t>(a_odd[b]);
                }
                d_row[(k_off / 32U) + half] = acc;
            }
        }
        if (k64 < k) {
            int32_t acc = 0;
            const uint8_t* const c_grp = c_row + (static_cast<size_t>(k64) / 2U);
            const int8_t* const a_even = act_q8 + k64;
            const int8_t* const a_odd = act_q8 + k64 + 16U;
            for (uint32_t b = 0U; b < 16U; ++b) {
                const uint8_t packed = c_grp[b];
                acc += static_cast<int32_t>(packed & 0x0FU) * static_cast<int32_t>(a_even[b]);
                acc += static_cast<int32_t>(packed >> 4U) * static_cast<int32_t>(a_odd[b]);
            }
            d_row[k64 / 32U] = acc;
        }
    }
    return out;
}

[[nodiscard]] std::vector<int32_t> oracle_nvfp4_raw_dot(const uint8_t* codes, const int8_t* act_q8,
                                                        uint32_t row_count, uint32_t k) {
    const uint32_t k_groups16 = k / 16U;
    const uint32_t k_atoms = k / 64U;
    const size_t row_bytes = static_cast<size_t>(k) / 2U;
    std::vector<int32_t> out(static_cast<size_t>(row_count) * k_groups16, 0);

    for (uint32_t r = 0U; r < row_count; ++r) {
        const uint8_t* const c_row = codes + (static_cast<size_t>(r) * row_bytes);
        int32_t* const d_row = out.data() + (static_cast<size_t>(r) * k_groups16);
        for (uint32_t atom = 0U; atom < k_atoms; ++atom) {
            const uint32_t k_off = atom * 64U;
            const uint8_t* const c_atom = c_row + (static_cast<size_t>(k_off) / 2U);
            const int8_t* const a_even = act_q8 + k_off;
            const int8_t* const a_odd = act_q8 + k_off + 32U;
            for (uint32_t sub = 0U; sub < 4U; ++sub) {
                int32_t acc = 0;
                const uint8_t* const c_grp = c_atom + (static_cast<size_t>(sub) * 8U);
                const int8_t* const e_grp = a_even + (static_cast<size_t>(sub) * 8U);
                const int8_t* const o_grp = a_odd + (static_cast<size_t>(sub) * 8U);
                for (uint32_t b = 0U; b < 8U; ++b) {
                    const uint8_t packed = c_grp[b];
                    acc += static_cast<int32_t>(kNvfp4ShiftedU8[packed & 0x0FU]) *
                           static_cast<int32_t>(e_grp[b]);
                    acc += static_cast<int32_t>(kNvfp4ShiftedU8[packed >> 4U]) *
                           static_cast<int32_t>(o_grp[b]);
                }
                d_row[(atom * 4U) + sub] = acc;
            }
        }
    }
    return out;
}

void matmul_int4_f64(const uint8_t* codes, const uint16_t* scales, uint32_t n, uint32_t k,
                     const double* x_f64, uint32_t nt, double* y_f64) {
    const uint64_t k_groups = k / kWarpInt4GroupSize;
    const size_t half_k = static_cast<size_t>(k) / 2U;
    std::vector<double> w_row(k);

    for (uint32_t r = 0U; r < n; ++r) {
        const uint8_t* const c_row = codes + (static_cast<size_t>(r) * half_k);
        for (uint64_t kb = 0ULL; kb < k_groups; ++kb) {
            const double d = f16_to_f64(scales[int4_sym_g32_scale_index(r, kb, k_groups)]);
            const uint8_t* const c_grp = c_row + static_cast<size_t>(kb * 16ULL);
            double* const dst = w_row.data() + static_cast<size_t>(kb * 32ULL);
            for (uint32_t b = 0U; b < 16U; ++b) {
                const int q0 = static_cast<int>(c_grp[b] & 0x0FU) - 8;
                const int q1 = static_cast<int>(c_grp[b] >> 4U) - 8;
                dst[2U * b] = static_cast<double>(q0) * d;
                dst[(2U * b) + 1U] = static_cast<double>(q1) * d;
            }
        }
        for (uint32_t t = 0U; t < nt; ++t) {
            const double* const xt = x_f64 + (static_cast<size_t>(t) * k);
            double acc = 0.0;
            for (uint32_t j = 0U; j < k; ++j) {
                acc += w_row[j] * xt[j];
            }
            y_f64[(static_cast<size_t>(t) * n) + r] = acc;
        }
    }
}

void matmul_nvfp4_f64(const uint8_t* codes, const uint8_t* scales, float global_scale, uint32_t n,
                      uint32_t k, const double* x_f64, uint32_t nt, double* y_f64) {
    const uint64_t k_groups = k / kWarpNvfp4GroupSize;
    const size_t half_k = static_cast<size_t>(k) / 2U;
    const auto g_scale = static_cast<double>(global_scale);
    std::vector<double> w_row(k);

    for (uint32_t r = 0U; r < n; ++r) {
        const uint8_t* const c_row = codes + (static_cast<size_t>(r) * half_k);
        for (uint64_t kg = 0ULL; kg < k_groups; ++kg) {
            const uint8_t s_byte = scales[warp_nvfp4_scale_index(r, kg, k)];
            const double eff = static_cast<double>(ue4m3_to_f32(s_byte)) * g_scale;
            const uint8_t* const c_grp = c_row + static_cast<size_t>(kg * 8ULL);
            double* const dst = w_row.data() + static_cast<size_t>(kg * 16ULL);
            for (uint32_t b = 0U; b < 8U; ++b) {
                const uint8_t packed = c_grp[b];
                dst[2U * b] = kE2m1DecodeF64[packed & 0x0FU] * eff;
                dst[(2U * b) + 1U] = kE2m1DecodeF64[packed >> 4U] * eff;
            }
        }
        for (uint32_t t = 0U; t < nt; ++t) {
            const double* const xt = x_f64 + (static_cast<size_t>(t) * k);
            double acc = 0.0;
            for (uint32_t j = 0U; j < k; ++j) {
                acc += w_row[j] * xt[j];
            }
            y_f64[(static_cast<size_t>(t) * n) + r] = acc;
        }
    }
}

[[nodiscard]] std::vector<double> eval_single_expert_oracle_f64(const MoeExpertBlobLayout& layout,
                                                                const std::byte* expert_blob,
                                                                const float* expert_global_scales_3,
                                                                const uint16_t* x_bf16,
                                                                uint32_t nt) {
    const uint32_t h = layout.hidden_size;
    const uint32_t inter = layout.intermediate_size;
    const MoeExpertPlanes& p = layout.planes;

    std::vector<double> x_f64(static_cast<size_t>(nt) * h);
    for (size_t i = 0U; i < x_f64.size(); ++i) {
        x_f64[i] = bf16_to_f64(x_bf16[i]);
    }

    std::vector<double> gate_f64(static_cast<size_t>(nt) * inter, 0.0);
    std::vector<double> up_f64(static_cast<size_t>(nt) * inter, 0.0);
    std::vector<double> mid_f64(static_cast<size_t>(nt) * inter, 0.0);
    std::vector<double> out_f64(static_cast<size_t>(nt) * h, 0.0);

    if (layout.codec == WarpCodec::INT4_SYM_G32) {
        matmul_int4_f64(reinterpret_cast<const uint8_t*>(expert_blob + p.gate_codes_offset),
                        reinterpret_cast<const uint16_t*>(expert_blob + p.gate_scales_offset),
                        inter, h, x_f64.data(), nt, gate_f64.data());
        matmul_int4_f64(reinterpret_cast<const uint8_t*>(expert_blob + p.up_codes_offset),
                        reinterpret_cast<const uint16_t*>(expert_blob + p.up_scales_offset), inter,
                        h, x_f64.data(), nt, up_f64.data());
    } else {
        matmul_nvfp4_f64(reinterpret_cast<const uint8_t*>(expert_blob + p.gate_codes_offset),
                         reinterpret_cast<const uint8_t*>(expert_blob + p.gate_scales_offset),
                         expert_global_scales_3[0], inter, h, x_f64.data(), nt, gate_f64.data());
        matmul_nvfp4_f64(reinterpret_cast<const uint8_t*>(expert_blob + p.up_codes_offset),
                         reinterpret_cast<const uint8_t*>(expert_blob + p.up_scales_offset),
                         expert_global_scales_3[1], inter, h, x_f64.data(), nt, up_f64.data());
    }

    for (size_t i = 0U; i < mid_f64.size(); ++i) {
        const double act = (layout.activation == MoeActivation::GeGlu)
                               ? gelu_pytorch_tanh_f64(gate_f64[i])
                               : silu_f64(gate_f64[i]);
        mid_f64[i] = act * up_f64[i];
    }

    if (layout.codec == WarpCodec::INT4_SYM_G32) {
        matmul_int4_f64(reinterpret_cast<const uint8_t*>(expert_blob + p.down_codes_offset),
                        reinterpret_cast<const uint16_t*>(expert_blob + p.down_scales_offset), h,
                        inter, mid_f64.data(), nt, out_f64.data());
    } else {
        matmul_nvfp4_f64(reinterpret_cast<const uint8_t*>(expert_blob + p.down_codes_offset),
                         reinterpret_cast<const uint8_t*>(expert_blob + p.down_scales_offset),
                         expert_global_scales_3[2], h, inter, mid_f64.data(), nt, out_f64.data());
    }
    return out_f64;
}

struct ExpertFixture {
    MoeExpertBlobLayout layout{};
    std::vector<std::byte> blob;
    std::array<float, 3U> global_scales{0.0F, 0.0F, 0.0F};
};

void pack_int4_matrix_qat(uint8_t* codes_dst, uint16_t* scales_dst, uint64_t n, uint64_t k,
                          float weight_bound, uint32_t& rng) {
    std::vector<float> src(static_cast<size_t>(n * k));
    for (float& w : src) {
        w = rand_f32(rng, -weight_bound, weight_bound);
    }
    const auto res = quantize_qat_int4_sym_g32(
        std::as_bytes(std::span<const float>(src)), DType::F32, n, k,
        std::span<uint8_t>(codes_dst, static_cast<size_t>(int4_sym_g32_codes_bytes(n, k))),
        std::span<uint16_t>(scales_dst, static_cast<size_t>(n * (k / kWarpInt4GroupSize))), 1U);
    ASSERT_TRUE(res.ok()) << res.error;
}

ExpertFixture make_int4_fixture(uint32_t hidden_size, uint32_t intermediate_size,
                                MoeActivation activation, uint32_t seed) {
    ExpertFixture f;
    const auto layout_res = compute_moe_blob_layout(MoeBlobLayoutSpec{
        .codec = WarpCodec::INT4_SYM_G32,
        .activation = activation,
        .router_policy = MoeRouterPolicy::PreNormScaledSoftmax,
        .num_layers = 1U,
        .num_experts = 1U,
        .top_k = 1U,
        .hidden_size = hidden_size,
        .intermediate_size = intermediate_size,
        .norm_topk_prob = true,
    });
    EXPECT_TRUE(layout_res.ok()) << layout_res.error;
    f.layout = *layout_res.value;
    f.blob.assign(static_cast<size_t>(f.layout.blob_stride_bytes), std::byte{0});

    uint32_t rng = seed;
    const float bound_h = 3.5F / std::sqrt(static_cast<float>(hidden_size));
    const float bound_i = 2.0F / std::sqrt(static_cast<float>(intermediate_size));
    const MoeExpertPlanes& p = f.layout.planes;
    pack_int4_matrix_qat(reinterpret_cast<uint8_t*>(f.blob.data() + p.gate_codes_offset),
                         reinterpret_cast<uint16_t*>(f.blob.data() + p.gate_scales_offset),
                         intermediate_size, hidden_size, bound_h, rng);
    pack_int4_matrix_qat(reinterpret_cast<uint8_t*>(f.blob.data() + p.up_codes_offset),
                         reinterpret_cast<uint16_t*>(f.blob.data() + p.up_scales_offset),
                         intermediate_size, hidden_size, bound_h, rng);
    pack_int4_matrix_qat(reinterpret_cast<uint8_t*>(f.blob.data() + p.down_codes_offset),
                         reinterpret_cast<uint16_t*>(f.blob.data() + p.down_scales_offset),
                         hidden_size, intermediate_size, bound_i, rng);
    return f;
}

void fill_nvfp4_matrix(uint8_t* codes_dst, uint8_t* scales_dst, uint64_t rows, uint64_t cols,
                       uint32_t& rng) {
    const uint64_t code_bytes = warp_nvfp4_codes_bytes(rows, cols);
    for (uint64_t i = 0ULL; i < code_bytes; ++i) {
        codes_dst[i] = static_cast<uint8_t>(xorshift32(rng) & 0xFFU);
    }
    const uint64_t scale_bytes = warp_nvfp4_scale_bytes(rows, cols);
    std::memset(scales_dst, 0x00, static_cast<size_t>(scale_bytes));

    const uint64_t k_groups = cols / kWarpNvfp4GroupSize;
    for (uint64_t r = 0ULL; r < rows; ++r) {
        for (uint64_t kg = 0ULL; kg < k_groups; ++kg) {
            const uint32_t v = xorshift32(rng);
            // Cover zero (0x00), subnormal UE4M3 (0x04..0x07), and normal UE4M3 (0x08..0x1B).
            const uint8_t s_byte =
                ((v & 0x3FU) == 0U) ? 0x00U : static_cast<uint8_t>(0x04U + (v % 24U));
            scales_dst[warp_nvfp4_scale_index(r, kg, cols)] = s_byte;
        }
    }
}

ExpertFixture make_nvfp4_fixture(uint32_t hidden_size, uint32_t intermediate_size,
                                 MoeActivation activation, uint32_t seed) {
    ExpertFixture f;
    const auto layout_res = compute_moe_blob_layout(MoeBlobLayoutSpec{
        .codec = WarpCodec::NVFP4_PLANES,
        .activation = activation,
        .router_policy = MoeRouterPolicy::SoftmaxTopK,
        .num_layers = 1U,
        .num_experts = 1U,
        .top_k = 1U,
        .hidden_size = hidden_size,
        .intermediate_size = intermediate_size,
        .norm_topk_prob = true,
    });
    EXPECT_TRUE(layout_res.ok()) << layout_res.error;
    f.layout = *layout_res.value;
    f.blob.assign(static_cast<size_t>(f.layout.blob_stride_bytes), std::byte{0});
    f.global_scales = {0.73F, 1.41F, 0.59F};

    uint32_t rng = seed;
    const MoeExpertPlanes& p = f.layout.planes;
    fill_nvfp4_matrix(reinterpret_cast<uint8_t*>(f.blob.data() + p.gate_codes_offset),
                      reinterpret_cast<uint8_t*>(f.blob.data() + p.gate_scales_offset),
                      intermediate_size, hidden_size, rng);
    fill_nvfp4_matrix(reinterpret_cast<uint8_t*>(f.blob.data() + p.up_codes_offset),
                      reinterpret_cast<uint8_t*>(f.blob.data() + p.up_scales_offset),
                      intermediate_size, hidden_size, rng);
    fill_nvfp4_matrix(reinterpret_cast<uint8_t*>(f.blob.data() + p.down_codes_offset),
                      reinterpret_cast<uint8_t*>(f.blob.data() + p.down_scales_offset), hidden_size,
                      intermediate_size, rng);
    return f;
}

std::vector<uint16_t> make_bf16_inputs(uint32_t nt, uint32_t hidden_size, uint32_t seed) {
    uint32_t rng = seed;
    std::vector<uint16_t> x(static_cast<size_t>(nt) * hidden_size);
    for (uint16_t& val : x) {
        val = f32_to_bf16(rand_f32(rng, -1.0F, 1.0F));
    }
    return x;
}

TEST(MoeCpuKernelsTest, Int4RawDotBitExactAcrossIsasAndWorstCase) {
    const std::vector<CpuIsa> isas = supported_isas();
    constexpr uint32_t kRows = 9U;

    for (const uint32_t k : {32U, 96U, 704U}) {
        const size_t code_bytes = static_cast<size_t>(kRows) * (k / 2U);
        const size_t out_elems = static_cast<size_t>(kRows) * (k / 32U);
        if (k == 704U) {
            EXPECT_EQ(k / 2U, 352U);
        }

        // Worst-case 0xFF nibbles (15) * -128 activations -> exact -61440 per G32 group.
        {
            const std::vector<uint8_t> codes(code_bytes, 0xFFU);
            const std::vector<int8_t> act_neg128(k, static_cast<int8_t>(-128));
            const std::vector<int32_t> expected(out_elems, -61440);
            std::vector<int32_t> sse2_out;

            for (const CpuIsa isa : isas) {
                std::vector<int32_t> out(out_elems, kDotSentinel);
                ASSERT_EQ(cpu_moe_int4_raw_dot_i32(isa, codes.data(), act_neg128.data(), out.data(),
                                                   kRows, k),
                          WARP_OK)
                    << "isa=" << cpu_isa_name(isa) << " k=" << k;
                EXPECT_EQ(out, expected) << "isa=" << cpu_isa_name(isa) << " k=" << k;
                if (isa == CpuIsa::SSE2) {
                    sse2_out = out;
                } else {
                    EXPECT_EQ(out, sse2_out) << "isa=" << cpu_isa_name(isa) << " k=" << k;
                }
            }
        }

        // Worst-case 0xFF nibbles * +127 activations -> exact +60960 per G32 group.
        {
            const std::vector<uint8_t> codes(code_bytes, 0xFFU);
            const std::vector<int8_t> act_pos127(k, static_cast<int8_t>(127));
            const std::vector<int32_t> expected(out_elems, 60960);

            for (const CpuIsa isa : isas) {
                std::vector<int32_t> out(out_elems, kDotSentinel);
                ASSERT_EQ(cpu_moe_int4_raw_dot_i32(isa, codes.data(), act_pos127.data(), out.data(),
                                                   kRows, k),
                          WARP_OK);
                EXPECT_EQ(out, expected) << "isa=" << cpu_isa_name(isa) << " k=" << k;
            }
        }

        // Full-range pseudo-random nibbles x signed int8 [-128, +127].
        {
            uint32_t rng = 0x15140001U ^ k;
            std::vector<uint8_t> codes(code_bytes);
            for (uint8_t& c : codes) {
                c = static_cast<uint8_t>(xorshift32(rng) & 0xFFU);
            }
            std::vector<int8_t> act(k);
            for (uint32_t j = 0U; j < k; ++j) {
                act[j] =
                    ((j & 7U) == 0U)
                        ? static_cast<int8_t>(-128)
                        : static_cast<int8_t>(static_cast<int32_t>(xorshift32(rng) & 0xFFU) - 128);
            }

            const std::vector<int32_t> oracle =
                oracle_int4_raw_dot(codes.data(), act.data(), kRows, k);
            std::vector<int32_t> sse2_out;
            for (const CpuIsa isa : isas) {
                std::vector<int32_t> out(out_elems, kDotSentinel);
                ASSERT_EQ(
                    cpu_moe_int4_raw_dot_i32(isa, codes.data(), act.data(), out.data(), kRows, k),
                    WARP_OK);
                EXPECT_EQ(out, oracle) << "isa=" << cpu_isa_name(isa) << " k=" << k;
                if (isa == CpuIsa::SSE2) {
                    sse2_out = out;
                } else {
                    EXPECT_EQ(out, sse2_out) << "isa=" << cpu_isa_name(isa) << " k=" << k;
                }
            }
        }
    }
}

TEST(MoeCpuKernelsTest, Nvfp4RawDotBitExactAcrossIsasAndWorstCase) {
    const std::vector<CpuIsa> isas = supported_isas();
    constexpr uint32_t kRows = 9U;

    for (const uint32_t k : {64U, 512U, 2048U}) {
        const size_t code_bytes = static_cast<size_t>(kRows) * (k / 2U);
        const size_t out_elems = static_cast<size_t>(kRows) * (k / 16U);

        // Worst-case 0x77 nibbles (E2M1 +6.0 -> shifted 24) * -128 -> exact -49152 per G16 group.
        {
            const std::vector<uint8_t> codes(code_bytes, 0x77U);
            const std::vector<int8_t> act_neg128(k, static_cast<int8_t>(-128));
            const std::vector<int32_t> expected(out_elems, -49152);
            std::vector<int32_t> sse2_out;

            for (const CpuIsa isa : isas) {
                std::vector<int32_t> out(out_elems, kDotSentinel);
                ASSERT_EQ(cpu_moe_nvfp4_raw_dot_i32(isa, codes.data(), act_neg128.data(),
                                                    out.data(), kRows, k),
                          WARP_OK)
                    << "isa=" << cpu_isa_name(isa) << " k=" << k;
                EXPECT_EQ(out, expected) << "isa=" << cpu_isa_name(isa) << " k=" << k;
                if (isa == CpuIsa::SSE2) {
                    sse2_out = out;
                } else {
                    EXPECT_EQ(out, sse2_out) << "isa=" << cpu_isa_name(isa) << " k=" << k;
                }
            }
        }

        // Worst-case 0xFF nibbles (E2M1 -6.0 -> shifted 0) * -128 -> exact 0;
        // and 0x77 * +127 -> exact +48768.
        {
            const std::vector<uint8_t> codes_neg6(code_bytes, 0xFFU);
            const std::vector<int8_t> act_neg128(k, static_cast<int8_t>(-128));
            const std::vector<int32_t> expected_zero(out_elems, 0);

            const std::vector<uint8_t> codes_pos6(code_bytes, 0x77U);
            const std::vector<int8_t> act_pos127(k, static_cast<int8_t>(127));
            const std::vector<int32_t> expected_pos(out_elems, 48768);

            for (const CpuIsa isa : isas) {
                std::vector<int32_t> out(out_elems, kDotSentinel);
                ASSERT_EQ(cpu_moe_nvfp4_raw_dot_i32(isa, codes_neg6.data(), act_neg128.data(),
                                                    out.data(), kRows, k),
                          WARP_OK);
                EXPECT_EQ(out, expected_zero);

                std::ranges::fill(out, kDotSentinel);
                ASSERT_EQ(cpu_moe_nvfp4_raw_dot_i32(isa, codes_pos6.data(), act_pos127.data(),
                                                    out.data(), kRows, k),
                          WARP_OK);
                EXPECT_EQ(out, expected_pos);
            }
        }

        // Full-range pseudo-random E2M1 nibbles x signed int8 [-128, +127].
        {
            uint32_t rng = 0x15F40001U ^ k;
            std::vector<uint8_t> codes(code_bytes);
            for (uint8_t& c : codes) {
                c = static_cast<uint8_t>(xorshift32(rng) & 0xFFU);
            }
            std::vector<int8_t> act(k);
            for (uint32_t j = 0U; j < k; ++j) {
                act[j] =
                    ((j & 7U) == 0U)
                        ? static_cast<int8_t>(-128)
                        : static_cast<int8_t>(static_cast<int32_t>(xorshift32(rng) & 0xFFU) - 128);
            }

            const std::vector<int32_t> oracle =
                oracle_nvfp4_raw_dot(codes.data(), act.data(), kRows, k);
            std::vector<int32_t> sse2_out;
            for (const CpuIsa isa : isas) {
                std::vector<int32_t> out(out_elems, kDotSentinel);
                ASSERT_EQ(
                    cpu_moe_nvfp4_raw_dot_i32(isa, codes.data(), act.data(), out.data(), kRows, k),
                    WARP_OK);
                EXPECT_EQ(out, oracle) << "isa=" << cpu_isa_name(isa) << " k=" << k;
                if (isa == CpuIsa::SSE2) {
                    sse2_out = out;
                } else {
                    EXPECT_EQ(out, sse2_out) << "isa=" << cpu_isa_name(isa) << " k=" << k;
                }
            }
        }
    }
}

TEST(MoeCpuKernelsTest, Int4SingleExpertOracleParityAndInvariance) {
    constexpr uint32_t kHidden = 2816U;
    constexpr uint32_t kInter = 704U;
    constexpr uint32_t kNt = 8U;

    const ExpertFixture fx = make_int4_fixture(kHidden, kInter, MoeActivation::GeGlu, 0x20260401U);
    EXPECT_EQ(fx.layout.planes.down_codes_bytes, static_cast<uint64_t>(kHidden) * 352ULL);
    EXPECT_EQ(fx.layout.tail_pad_bytes, 1024ULL);
    for (uint64_t off = fx.layout.payload_bytes; off < fx.layout.blob_stride_bytes; ++off) {
        ASSERT_EQ(fx.blob[static_cast<size_t>(off)], std::byte{0});
    }

    const std::vector<uint16_t> x_bf16 = make_bf16_inputs(kNt, kHidden, 0x20260402U);
    const std::vector<double> oracle =
        eval_single_expert_oracle_f64(fx.layout, fx.blob.data(), nullptr, x_bf16.data(), kNt);

    const std::vector<CpuIsa> isas = supported_isas();

    // Verify all supported ISAs against clean-room FP64 oracle and AVX2 vs AVX2_VNNI parity.
    std::vector<float> avx2_out;
    for (const CpuIsa isa : isas) {
        std::vector<float> out(static_cast<size_t>(kNt) * kHidden, kOutputSentinel);
        ASSERT_EQ(cpu_moe_eval_single_expert(isa, fx.layout, fx.blob.data(), nullptr, x_bf16.data(),
                                             kNt, out.data()),
                  WARP_OK)
            << "isa=" << cpu_isa_name(isa);
        for (uint32_t t = 0U; t < kNt; ++t) {
            const auto act_row =
                std::span<const float>(out).subspan(static_cast<size_t>(t) * kHidden, kHidden);
            const auto ref_row =
                std::span<const double>(oracle).subspan(static_cast<size_t>(t) * kHidden, kHidden);
            EXPECT_GT(cosine_similarity(act_row, ref_row), 0.9999)
                << "isa=" << cpu_isa_name(isa) << " tok=" << t;
            EXPECT_LT(rel_l2_error(act_row, ref_row), 0.015)
                << "isa=" << cpu_isa_name(isa) << " tok=" << t;
        }
        if (isa == CpuIsa::AVX2) {
            avx2_out = out;
        } else if (isa == CpuIsa::AVX2_VNNI && !avx2_out.empty()) {
            float max_abs = 0.0F;
            for (size_t i = 0U; i < out.size(); ++i) {
                max_abs = std::max(max_abs, std::fabs(out[i] - avx2_out[i]));
            }
            EXPECT_LE(max_abs, 1.0e-5F);
        }

        // Verify bit-exact NT=1 vs NT=8 invariance for this ISA.
        for (const uint32_t tok : {0U, 3U, 7U}) {
            std::vector<float> out_nt1(kHidden, kOutputSentinel);
            ASSERT_EQ(cpu_moe_eval_single_expert(
                          isa, fx.layout, fx.blob.data(), nullptr,
                          x_bf16.data() + (static_cast<size_t>(tok) * kHidden), 1U, out_nt1.data()),
                      WARP_OK);
            for (uint32_t h = 0U; h < kHidden; ++h) {
                ASSERT_EQ(out_nt1[h], out[(static_cast<size_t>(tok) * kHidden) + h])
                    << "isa=" << cpu_isa_name(isa) << " tok=" << tok << " h=" << h;
            }
        }
    }
}

TEST(MoeCpuKernelsTest, Nvfp4SingleExpertOracleParityAndInvariance) {
    constexpr uint32_t kHidden = 2048U;
    constexpr uint32_t kInter = 512U;
    constexpr uint32_t kNt = 8U;

    const ExpertFixture fx =
        make_nvfp4_fixture(kHidden, kInter, MoeActivation::SwiGlu, 0x20260501U);
    ASSERT_FLOAT_EQ(fx.global_scales[0], 0.73F);
    ASSERT_FLOAT_EQ(fx.global_scales[1], 1.41F);
    ASSERT_FLOAT_EQ(fx.global_scales[2], 0.59F);

    const std::vector<uint16_t> x_bf16 = make_bf16_inputs(kNt, kHidden, 0x20260502U);
    const std::vector<double> oracle = eval_single_expert_oracle_f64(
        fx.layout, fx.blob.data(), fx.global_scales.data(), x_bf16.data(), kNt);

    // Sanity check: swapping s_gate <-> s_up, swapping s_gate <-> s_down, and replacing s_down
    // with 1.0F must all violate the magnitude-sensitive rel_l2_error < 0.015 threshold.
    const auto ref_row0 = std::span<const double>(oracle).subspan(0U, kHidden);
    const std::array<std::pair<const char*, std::array<float, 3U>>, 3U> scale_mutations = {{
        {"swap_gate_up", {fx.global_scales[1], fx.global_scales[0], fx.global_scales[2]}},
        {"swap_gate_down", {fx.global_scales[2], fx.global_scales[1], fx.global_scales[0]}},
        {"unit_down_scale", {fx.global_scales[0], fx.global_scales[1], 1.0F}},
    }};
    for (const auto& [label, mutated_scales] : scale_mutations) {
        std::vector<float> mutated_out(kHidden, kOutputSentinel);
        ASSERT_EQ(cpu_moe_eval_single_expert(CpuIsa::SSE2, fx.layout, fx.blob.data(),
                                             mutated_scales.data(), x_bf16.data(), 1U,
                                             mutated_out.data()),
                  WARP_OK)
            << label;
        EXPECT_GE(rel_l2_error(mutated_out, ref_row0), 0.015) << label;
    }

    const std::vector<CpuIsa> isas = supported_isas();

    // Verify all supported ISAs against clean-room FP64 oracle and AVX2 vs AVX2_VNNI parity.
    std::vector<float> avx2_out;
    for (const CpuIsa isa : isas) {
        std::vector<float> out(static_cast<size_t>(kNt) * kHidden, kOutputSentinel);
        ASSERT_EQ(cpu_moe_eval_single_expert(isa, fx.layout, fx.blob.data(),
                                             fx.global_scales.data(), x_bf16.data(), kNt,
                                             out.data()),
                  WARP_OK)
            << "isa=" << cpu_isa_name(isa);
        for (uint32_t t = 0U; t < kNt; ++t) {
            const auto act_row =
                std::span<const float>(out).subspan(static_cast<size_t>(t) * kHidden, kHidden);
            const auto ref_row =
                std::span<const double>(oracle).subspan(static_cast<size_t>(t) * kHidden, kHidden);
            EXPECT_GT(cosine_similarity(act_row, ref_row), 0.9999)
                << "isa=" << cpu_isa_name(isa) << " tok=" << t;
            EXPECT_LT(rel_l2_error(act_row, ref_row), 0.015)
                << "isa=" << cpu_isa_name(isa) << " tok=" << t;
        }
        if (isa == CpuIsa::AVX2) {
            avx2_out = out;
        } else if (isa == CpuIsa::AVX2_VNNI && !avx2_out.empty()) {
            float max_abs = 0.0F;
            for (size_t i = 0U; i < out.size(); ++i) {
                max_abs = std::max(max_abs, std::fabs(out[i] - avx2_out[i]));
            }
            EXPECT_LE(max_abs, 1.0e-5F);
        }

        // Verify bit-exact NT=1 vs NT=8 invariance for this ISA.
        for (const uint32_t tok : {0U, 3U, 7U}) {
            std::vector<float> out_nt1(kHidden, kOutputSentinel);
            ASSERT_EQ(cpu_moe_eval_single_expert(
                          isa, fx.layout, fx.blob.data(), fx.global_scales.data(),
                          x_bf16.data() + (static_cast<size_t>(tok) * kHidden), 1U, out_nt1.data()),
                      WARP_OK);
            for (uint32_t h = 0U; h < kHidden; ++h) {
                ASSERT_EQ(out_nt1[h], out[(static_cast<size_t>(tok) * kHidden) + h])
                    << "isa=" << cpu_isa_name(isa) << " tok=" << tok << " h=" << h;
            }
        }
    }
}

TEST(MoeCpuKernelsTest, CrossCodecActivationParity) {
    constexpr uint32_t kHidden = 256U;
    constexpr uint32_t kInter = 128U;
    constexpr uint32_t kNt = 4U;

    const std::array<ExpertFixture, 2U> fixtures = {{
        make_int4_fixture(kHidden, kInter, MoeActivation::SwiGlu, 0x20260601U),
        make_nvfp4_fixture(kHidden, kInter, MoeActivation::GeGlu, 0x20260602U),
    }};
    const std::vector<CpuIsa> isas = supported_isas();

    for (size_t fi = 0U; fi < fixtures.size(); ++fi) {
        const ExpertFixture& fx = fixtures[fi];
        const float* g_scales =
            (fx.layout.codec == WarpCodec::NVFP4_PLANES) ? fx.global_scales.data() : nullptr;
        const std::vector<uint16_t> x_bf16 =
            make_bf16_inputs(kNt, kHidden, 0x20260610U + static_cast<uint32_t>(fi));
        const std::vector<double> oracle =
            eval_single_expert_oracle_f64(fx.layout, fx.blob.data(), g_scales, x_bf16.data(), kNt);

        for (const CpuIsa isa : isas) {
            std::vector<float> out(static_cast<size_t>(kNt) * kHidden, kOutputSentinel);
            ASSERT_EQ(cpu_moe_eval_single_expert(isa, fx.layout, fx.blob.data(), g_scales,
                                                 x_bf16.data(), kNt, out.data()),
                      WARP_OK);
            for (uint32_t t = 0U; t < kNt; ++t) {
                const auto act_row =
                    std::span<const float>(out).subspan(static_cast<size_t>(t) * kHidden, kHidden);
                const auto ref_row = std::span<const double>(oracle).subspan(
                    static_cast<size_t>(t) * kHidden, kHidden);
                EXPECT_GT(cosine_similarity(act_row, ref_row), 0.9999)
                    << "case=" << fi << " isa=" << cpu_isa_name(isa) << " tok=" << t;
                EXPECT_LT(rel_l2_error(act_row, ref_row), 0.015)
                    << "case=" << fi << " isa=" << cpu_isa_name(isa) << " tok=" << t;
            }
        }

        // Verify the opposite activation produces a distinct result.
        MoeExpertBlobLayout alt_layout = fx.layout;
        alt_layout.activation = (fx.layout.activation == MoeActivation::GeGlu)
                                    ? MoeActivation::SwiGlu
                                    : MoeActivation::GeGlu;
        std::vector<float> alt_out(static_cast<size_t>(kNt) * kHidden, kOutputSentinel);
        ASSERT_EQ(cpu_moe_eval_single_expert(CpuIsa::SSE2, alt_layout, fx.blob.data(), g_scales,
                                             x_bf16.data(), kNt, alt_out.data()),
                  WARP_OK);
        for (uint32_t t = 0U; t < kNt; ++t) {
            const auto alt_row =
                std::span<const float>(alt_out).subspan(static_cast<size_t>(t) * kHidden, kHidden);
            const auto ref_row =
                std::span<const double>(oracle).subspan(static_cast<size_t>(t) * kHidden, kHidden);
            EXPECT_GE(rel_l2_error(alt_row, ref_row), 0.015) << "case=" << fi << " tok=" << t;
        }
    }
}

TEST(MoeCpuKernelsTest, UnalignedBufferPointersZeroFaultsAndBitExact) {
    const std::vector<CpuIsa> isas = supported_isas();

    // 1. Raw INT4 and NVFP4 dot products with +1 B misaligned codes/act pointers and +4 B dot_out.
    {
        constexpr uint32_t kRows = 5U;
        constexpr uint32_t k = 128U;
        uint32_t rng = 0x99887766U;
        std::vector<uint8_t> codes_aligned(static_cast<size_t>(kRows) * (k / 2U));
        for (uint8_t& c : codes_aligned) {
            c = static_cast<uint8_t>(xorshift32(rng) & 0xFFU);
        }
        std::vector<int8_t> act_aligned(k);
        for (int8_t& a : act_aligned) {
            a = static_cast<int8_t>(static_cast<int32_t>(xorshift32(rng) & 0xFFU) - 128);
        }

        std::vector<uint8_t> codes_padded(codes_aligned.size() + 33U, 0xCC);
        std::memcpy(codes_padded.data() + 1U, codes_aligned.data(), codes_aligned.size());
        std::vector<int8_t> act_padded(act_aligned.size() + 33U, 0x55);
        std::memcpy(act_padded.data() + 1U, act_aligned.data(), act_aligned.size());

        for (const CpuIsa isa : isas) {
            std::vector<int32_t> int4_ref(static_cast<size_t>(kRows) * (k / 32U), kDotSentinel);
            std::vector<int32_t> int4_unaligned(int4_ref.size() + 9U, kDotSentinel);
            ASSERT_EQ(cpu_moe_int4_raw_dot_i32(isa, codes_aligned.data(), act_aligned.data(),
                                               int4_ref.data(), kRows, k),
                      WARP_OK);
            ASSERT_EQ(cpu_moe_int4_raw_dot_i32(isa, codes_padded.data() + 1U,
                                               act_padded.data() + 1U, int4_unaligned.data() + 1U,
                                               kRows, k),
                      WARP_OK);
            for (size_t i = 0U; i < int4_ref.size(); ++i) {
                EXPECT_EQ(int4_unaligned[i + 1U], int4_ref[i]);
            }

            std::vector<int32_t> nv_ref(static_cast<size_t>(kRows) * (k / 16U), kDotSentinel);
            std::vector<int32_t> nv_unaligned(nv_ref.size() + 9U, kDotSentinel);
            ASSERT_EQ(cpu_moe_nvfp4_raw_dot_i32(isa, codes_aligned.data(), act_aligned.data(),
                                                nv_ref.data(), kRows, k),
                      WARP_OK);
            ASSERT_EQ(cpu_moe_nvfp4_raw_dot_i32(isa, codes_padded.data() + 1U,
                                                act_padded.data() + 1U, nv_unaligned.data() + 1U,
                                                kRows, k),
                      WARP_OK);
            for (size_t i = 0U; i < nv_ref.size(); ++i) {
                EXPECT_EQ(nv_unaligned[i + 1U], nv_ref[i]);
            }
        }
    }

    // 2. Single-expert INT4_SYM_G32 with non-32B-aligned blob (+2 B and +16 B), x_bf16 (+2 B),
    //    and out_f32 (+4 B) pointers.
    {
        constexpr uint32_t kHidden = 256U;
        constexpr uint32_t kInter = 128U;
        constexpr uint32_t kNt = 4U;
        const ExpertFixture fx =
            make_int4_fixture(kHidden, kInter, MoeActivation::GeGlu, 0x33445566U);
        const std::vector<uint16_t> x_bf16 = make_bf16_inputs(kNt, kHidden, 0x33445567U);

        std::vector<uint16_t> x_unaligned(x_bf16.size() + 9U, 0xBEEFU);
        std::memcpy(x_unaligned.data() + 1U, x_bf16.data(), x_bf16.size() * sizeof(uint16_t));

        for (const size_t blob_off : {size_t{2U}, size_t{16U}}) {
            std::vector<std::byte> blob_shifted(fx.blob.size() + 64U, std::byte{0xAA});
            std::memcpy(blob_shifted.data() + blob_off, fx.blob.data(), fx.blob.size());

            for (const CpuIsa isa : isas) {
                std::vector<float> ref_out(static_cast<size_t>(kNt) * kHidden, kOutputSentinel);
                ASSERT_EQ(cpu_moe_eval_single_expert(isa, fx.layout, fx.blob.data(), nullptr,
                                                     x_bf16.data(), kNt, ref_out.data()),
                          WARP_OK);

                std::vector<float> unaligned_out(ref_out.size() + 9U, kOutputSentinel);
                ASSERT_EQ(cpu_moe_eval_single_expert(isa, fx.layout, blob_shifted.data() + blob_off,
                                                     nullptr, x_unaligned.data() + 1U, kNt,
                                                     unaligned_out.data() + 1U),
                          WARP_OK);
                for (size_t i = 0U; i < ref_out.size(); ++i) {
                    ASSERT_EQ(unaligned_out[i + 1U], ref_out[i]);
                }
            }
        }
    }

    // 3. Single-expert NVFP4_PLANES with +1 B and +16 B misaligned blob pointers, +2 B x_bf16,
    //    and +4 B out_f32 pointers.
    {
        constexpr uint32_t kHidden = 256U;
        constexpr uint32_t kInter = 128U;
        constexpr uint32_t kNt = 4U;
        const ExpertFixture fx =
            make_nvfp4_fixture(kHidden, kInter, MoeActivation::SwiGlu, 0x44556677U);
        const std::vector<uint16_t> x_bf16 = make_bf16_inputs(kNt, kHidden, 0x44556678U);

        std::vector<uint16_t> x_unaligned(x_bf16.size() + 9U, 0xBEEFU);
        std::memcpy(x_unaligned.data() + 1U, x_bf16.data(), x_bf16.size() * sizeof(uint16_t));

        for (const size_t blob_off : {size_t{1U}, size_t{16U}}) {
            std::vector<std::byte> blob_shifted(fx.blob.size() + 64U, std::byte{0xAA});
            std::memcpy(blob_shifted.data() + blob_off, fx.blob.data(), fx.blob.size());

            for (const CpuIsa isa : isas) {
                std::vector<float> ref_out(static_cast<size_t>(kNt) * kHidden, kOutputSentinel);
                ASSERT_EQ(cpu_moe_eval_single_expert(isa, fx.layout, fx.blob.data(),
                                                     fx.global_scales.data(), x_bf16.data(), kNt,
                                                     ref_out.data()),
                          WARP_OK);

                std::vector<float> unaligned_out(ref_out.size() + 9U, kOutputSentinel);
                ASSERT_EQ(cpu_moe_eval_single_expert(isa, fx.layout, blob_shifted.data() + blob_off,
                                                     fx.global_scales.data(),
                                                     x_unaligned.data() + 1U, kNt,
                                                     unaligned_out.data() + 1U),
                          WARP_OK);
                for (size_t i = 0U; i < ref_out.size(); ++i) {
                    ASSERT_EQ(unaligned_out[i + 1U], ref_out[i]);
                }
            }
        }
    }
}

TEST(MoeCpuKernelsTest, ActivationAndQuantizationHelpersParity) {
    const std::vector<CpuIsa> isas = supported_isas();

    // Activation parity across SSE2 (scalar libm) and AVX2/AVX2_VNNI (SIMD polynomial),
    // including tail count (134 % 8 == 6) and extreme boundary inputs in vector and tail lanes.
    constexpr uint32_t kCount = 134U;
    constexpr std::array<float, 6U> kExtremeGates = {-200.0F, -80.0F, -20.0F, 0.0F, 20.0F, 80.0F};
    uint32_t rng = 0x77771111U;
    std::vector<float> gate(kCount);
    std::vector<float> up(kCount);
    for (uint32_t i = 0U; i < kCount; ++i) {
        gate[i] = rand_f32(rng, -12.0F, 12.0F);
        up[i] = rand_f32(rng, -3.0F, 3.0F);
    }
    for (size_t i = 0U; i < kExtremeGates.size(); ++i) {
        gate[i] = kExtremeGates[i];
        gate[kCount - kExtremeGates.size() + i] = kExtremeGates[i];
    }

    for (const MoeActivation act : {MoeActivation::GeGlu, MoeActivation::SwiGlu}) {
        std::vector<double> ref(kCount);
        for (uint32_t i = 0U; i < kCount; ++i) {
            const double g = static_cast<double>(gate[i]);
            const double u = static_cast<double>(up[i]);
            ref[i] = ((act == MoeActivation::GeGlu) ? gelu_pytorch_tanh_f64(g) : silu_f64(g)) * u;
        }
        for (const CpuIsa isa : isas) {
            std::vector<float> out(kCount, kOutputSentinel);
            ASSERT_EQ(
                cpu_moe_apply_activation(isa, act, gate.data(), up.data(), out.data(), kCount),
                WARP_OK);
            EXPECT_GT(cosine_similarity(out, ref), 0.99999);
            for (uint32_t i = 0U; i < kCount; ++i) {
                EXPECT_TRUE(std::isfinite(out[i]))
                    << "isa=" << cpu_isa_name(isa) << " act=" << static_cast<int>(act) << " i=" << i
                    << " g=" << gate[i];
                const double tol = 2.0e-6 * std::max(1.0, std::fabs(ref[i]));
                EXPECT_LE(std::fabs(static_cast<double>(out[i]) - ref[i]), tol)
                    << "isa=" << cpu_isa_name(isa) << " act=" << static_cast<int>(act) << " i=" << i
                    << " g=" << gate[i];
            }
        }
        // count == 0 is a valid no-op.
        std::vector<float> untouched(4U, kOutputSentinel);
        EXPECT_EQ(cpu_moe_apply_activation(CpuIsa::SSE2, act, gate.data(), up.data(),
                                           untouched.data(), 0U),
                  WARP_OK);
        EXPECT_FLOAT_EQ(untouched[0], kOutputSentinel);
    }

    // Quantization helpers: verify zero group handling and exact sum(q8) invariant.
    constexpr uint32_t kG32 = 96U;
    std::vector<uint16_t> x_g32 = make_bf16_inputs(1U, kG32, 0x88882222U);
    std::fill_n(x_g32.begin() + 32, 32, static_cast<uint16_t>(0U));
    std::vector<int8_t> q8_g32(kG32, 0x5A);
    std::vector<float> scales_g32(kG32 / 32U, kOutputSentinel);
    std::vector<int32_t> sums_g32(kG32 / 32U, kDotSentinel);
    ASSERT_EQ(cpu_moe_quantize_bf16_g32_row(x_g32.data(), kG32, q8_g32.data(), scales_g32.data(),
                                            sums_g32.data()),
              WARP_OK);
    EXPECT_FLOAT_EQ(scales_g32[1], 0.0F);
    EXPECT_EQ(sums_g32[1], 0);
    int32_t sum0 = 0;
    for (uint32_t j = 0U; j < 16U; ++j) {
        sum0 += static_cast<int32_t>(q8_g32[j]) + static_cast<int32_t>(q8_g32[32U + j]);
    }
    EXPECT_EQ(sums_g32[0], sum0);

    constexpr uint32_t kNv = 128U;
    std::vector<uint16_t> x_nv = make_bf16_inputs(1U, kNv, 0x88883333U);
    std::fill_n(x_nv.begin() + 64, 64, static_cast<uint16_t>(0U));
    std::vector<int8_t> q8_nv(kNv, 0x5A);
    std::vector<float> scales_nv(kNv / 16U, kOutputSentinel);
    std::vector<int32_t> sums_nv(kNv / 16U, kDotSentinel);
    ASSERT_EQ(cpu_moe_quantize_bf16_nvfp4_row(x_nv.data(), kNv, q8_nv.data(), scales_nv.data(),
                                              sums_nv.data()),
              WARP_OK);
    for (uint32_t g = 4U; g < 8U; ++g) {
        EXPECT_FLOAT_EQ(scales_nv[g], 0.0F);
        EXPECT_EQ(sums_nv[g], 0);
    }
    int32_t nv_sum0 = 0;
    for (uint32_t j = 0U; j < 8U; ++j) {
        nv_sum0 += static_cast<int32_t>(q8_nv[j]) + static_cast<int32_t>(q8_nv[32U + j]);
    }
    EXPECT_EQ(sums_nv[0], nv_sum0);
}

TEST(MoeCpuKernelsTest, NegativeControlsNvfp4IllegalUe4m3Scales) {
    constexpr uint32_t kHidden = 256U;
    constexpr uint32_t kInter = 128U;
    constexpr uint32_t kNt = 4U;

    const ExpertFixture base_fx =
        make_nvfp4_fixture(kHidden, kInter, MoeActivation::SwiGlu, 0x55667788U);
    const std::vector<uint16_t> x_bf16 = make_bf16_inputs(kNt, kHidden, 0x55667789U);
    const std::vector<CpuIsa> isas = supported_isas();

    struct InjectionTarget {
        const char* name;
        uint64_t plane_offset;
        uint64_t rows;
        uint64_t cols;
    };
    const std::array<InjectionTarget, 3U> targets = {{
        {"gate", base_fx.layout.planes.gate_scales_offset, kInter, kHidden},
        {"up", base_fx.layout.planes.up_scales_offset, kInter, kHidden},
        {"down", base_fx.layout.planes.down_scales_offset, kHidden, kInter},
    }};

    const std::array<uint8_t, 4U> illegal_bytes = {0x7FU, 0x80U, 0xFEU, 0xFFU};

    for (const InjectionTarget& target : targets) {
        const uint64_t k_groups = target.cols / kWarpNvfp4GroupSize;
        const std::array<std::pair<uint64_t, uint64_t>, 3U> coords = {{
            {0ULL, 0ULL},
            {target.rows / 2ULL, k_groups / 2ULL},
            {target.rows - 1ULL, k_groups - 1ULL},
        }};

        for (size_t ci = 0U; ci < illegal_bytes.size(); ++ci) {
            const uint8_t bad_scale = illegal_bytes[ci];
            const auto [row, kg] = coords[ci % coords.size()];

            std::vector<std::byte> corrupted = base_fx.blob;
            const size_t idx = warp_nvfp4_scale_index(row, kg, target.cols);
            corrupted[static_cast<size_t>(target.plane_offset) + idx] = std::byte{bad_scale};

            for (const CpuIsa isa : isas) {
                std::vector<float> out(static_cast<size_t>(kNt) * kHidden, kOutputSentinel);
                EXPECT_EQ(cpu_moe_eval_single_expert(isa, base_fx.layout, corrupted.data(),
                                                     base_fx.global_scales.data(), x_bf16.data(),
                                                     kNt, out.data()),
                          WARP_ERR_INVALID_ARG)
                    << "plane=" << target.name << " bad=0x" << std::hex
                    << static_cast<unsigned>(bad_scale) << std::dec << " isa=" << cpu_isa_name(isa);
            }
        }
    }
}

TEST(MoeCpuKernelsTest, NegativeControlsInvalidGlobalScalesArgsAndUnsupportedIsa) {
    constexpr uint32_t kHidden = 256U;
    constexpr uint32_t kInter = 128U;
    const ExpertFixture nv_fx =
        make_nvfp4_fixture(kHidden, kInter, MoeActivation::SwiGlu, 0x66778899U);
    const ExpertFixture i4_fx =
        make_int4_fixture(kHidden, kInter, MoeActivation::GeGlu, 0x6677889AU);
    const std::vector<uint16_t> x_bf16 = make_bf16_inputs(2U, kHidden, 0x6677889BU);
    std::vector<float> out(2U * kHidden, kOutputSentinel);

    // Null global scales on NVFP4_PLANES.
    EXPECT_EQ(cpu_moe_eval_single_expert(CpuIsa::SSE2, nv_fx.layout, nv_fx.blob.data(), nullptr,
                                         x_bf16.data(), 1U, out.data()),
              WARP_ERR_INVALID_ARG);

    // Non-positive or non-finite global scales in each of the 3 slots.
    const std::array<float, 5U> bad_scales = {
        0.0F,
        -1.0F,
        std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
    };
    for (size_t slot = 0U; slot < 3U; ++slot) {
        for (const float bad : bad_scales) {
            std::array<float, 3U> scales = nv_fx.global_scales;
            scales[slot] = bad;
            EXPECT_EQ(cpu_moe_eval_single_expert(CpuIsa::SSE2, nv_fx.layout, nv_fx.blob.data(),
                                                 scales.data(), x_bf16.data(), 1U, out.data()),
                      WARP_ERR_INVALID_ARG);
        }
    }

    // Null pointers, invalid nt, invalid layout dimensions, corrupted plane sizes/offsets.
    EXPECT_EQ(cpu_moe_eval_single_expert(CpuIsa::SSE2, i4_fx.layout, nullptr, nullptr,
                                         x_bf16.data(), 1U, out.data()),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(cpu_moe_eval_single_expert(CpuIsa::SSE2, i4_fx.layout, i4_fx.blob.data(), nullptr,
                                         nullptr, 1U, out.data()),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(cpu_moe_eval_single_expert(CpuIsa::SSE2, i4_fx.layout, i4_fx.blob.data(), nullptr,
                                         x_bf16.data(), 1U, nullptr),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(cpu_moe_eval_single_expert(CpuIsa::SSE2, i4_fx.layout, i4_fx.blob.data(), nullptr,
                                         x_bf16.data(), 0U, out.data()),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(cpu_moe_eval_single_expert(CpuIsa::SSE2, i4_fx.layout, i4_fx.blob.data(), nullptr,
                                         x_bf16.data(), 17U, out.data()),
              WARP_ERR_INVALID_ARG);

    MoeExpertBlobLayout bad_layout = i4_fx.layout;
    bad_layout.hidden_size = 96U;
    EXPECT_EQ(cpu_moe_eval_single_expert(CpuIsa::SSE2, bad_layout, i4_fx.blob.data(), nullptr,
                                         x_bf16.data(), 1U, out.data()),
              WARP_ERR_INVALID_ARG);

    bad_layout = i4_fx.layout;
    bad_layout.codec = WarpCodec::BF16;
    EXPECT_EQ(cpu_moe_eval_single_expert(CpuIsa::SSE2, bad_layout, i4_fx.blob.data(), nullptr,
                                         x_bf16.data(), 1U, out.data()),
              WARP_ERR_INVALID_ARG);

    bad_layout = i4_fx.layout;
    bad_layout.planes.gate_scales_offset += 1ULL;
    EXPECT_EQ(cpu_moe_eval_single_expert(CpuIsa::SSE2, bad_layout, i4_fx.blob.data(), nullptr,
                                         x_bf16.data(), 1U, out.data()),
              WARP_ERR_INVALID_ARG);

    bad_layout = nv_fx.layout;
    bad_layout.planes.down_codes_bytes -= 1ULL;
    EXPECT_EQ(cpu_moe_eval_single_expert(CpuIsa::SSE2, bad_layout, nv_fx.blob.data(),
                                         nv_fx.global_scales.data(), x_bf16.data(), 1U, out.data()),
              WARP_ERR_INVALID_ARG);

    // Unsupported ISA override across all ISA-parameterized entrypoints.
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
    const auto bogus_isa = static_cast<CpuIsa>(99U);
    EXPECT_FALSE(cpu_moe_isa_supported(bogus_isa));
    EXPECT_EQ(cpu_moe_eval_single_expert(bogus_isa, i4_fx.layout, i4_fx.blob.data(), nullptr,
                                         x_bf16.data(), 1U, out.data()),
              WARP_ERR_UNSUPPORTED);

    std::array<uint8_t, 64U> dummy_codes{};
    std::array<int8_t, 64U> dummy_act{};
    std::array<int32_t, 8U> dummy_dot{};
    std::array<float, 8U> dummy_f32{};
    EXPECT_EQ(cpu_moe_int4_raw_dot_i32(bogus_isa, dummy_codes.data(), dummy_act.data(),
                                       dummy_dot.data(), 1U, 32U),
              WARP_ERR_UNSUPPORTED);
    EXPECT_EQ(cpu_moe_nvfp4_raw_dot_i32(bogus_isa, dummy_codes.data(), dummy_act.data(),
                                        dummy_dot.data(), 1U, 64U),
              WARP_ERR_UNSUPPORTED);
    EXPECT_EQ(cpu_moe_apply_activation(bogus_isa, MoeActivation::GeGlu, dummy_f32.data(),
                                       dummy_f32.data(), dummy_f32.data(), 4U),
              WARP_ERR_UNSUPPORTED);

    if (!cpu_moe_isa_supported(CpuIsa::AVX2_VNNI)) {
        EXPECT_EQ(cpu_moe_eval_single_expert(CpuIsa::AVX2_VNNI, i4_fx.layout, i4_fx.blob.data(),
                                             nullptr, x_bf16.data(), 1U, out.data()),
                  WARP_ERR_UNSUPPORTED);
    }

    // Invalid dimension / null pointer checks on raw dot, quantize, and activation helpers.
    EXPECT_EQ(cpu_moe_int4_raw_dot_i32(CpuIsa::SSE2, nullptr, dummy_act.data(), dummy_dot.data(),
                                       1U, 32U),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(cpu_moe_int4_raw_dot_i32(CpuIsa::SSE2, dummy_codes.data(), dummy_act.data(),
                                       dummy_dot.data(), 0U, 32U),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(cpu_moe_int4_raw_dot_i32(CpuIsa::SSE2, dummy_codes.data(), dummy_act.data(),
                                       dummy_dot.data(), 1U, 16U),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(cpu_moe_nvfp4_raw_dot_i32(CpuIsa::SSE2, dummy_codes.data(), nullptr, dummy_dot.data(),
                                        1U, 64U),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(cpu_moe_nvfp4_raw_dot_i32(CpuIsa::SSE2, dummy_codes.data(), dummy_act.data(),
                                        dummy_dot.data(), 1U, 32U),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(cpu_moe_quantize_bf16_g32_row(nullptr, 32U, dummy_act.data(), dummy_f32.data(),
                                            dummy_dot.data()),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(cpu_moe_quantize_bf16_g32_row(x_bf16.data(), 16U, dummy_act.data(), dummy_f32.data(),
                                            dummy_dot.data()),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(cpu_moe_quantize_bf16_nvfp4_row(x_bf16.data(), 32U, dummy_act.data(),
                                              dummy_f32.data(), dummy_dot.data()),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(cpu_moe_apply_activation(CpuIsa::SSE2, MoeActivation::GeGlu, nullptr,
                                       dummy_f32.data(), dummy_f32.data(), 4U),
              WARP_ERR_INVALID_ARG);
}

} // namespace
} // namespace warp::kernels
