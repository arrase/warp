#include "warp/cpu_isa.hpp"
#include "warp/kernels/cpu_moe.hpp"
#include "warp/moe_layout.hpp"
#include "warp/safetensors.hpp"
#include "warp/warp_format.hpp"

#include <gtest/gtest.h>
#include <sched.h>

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

constexpr float kOutputSentinel = 777.25F;
constexpr uint32_t kNumExperts = 24U;

constexpr std::array<double, 16U> kE2m1DecodeF64 = {
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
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

[[nodiscard]] std::vector<uint32_t> pick_worker_cpu_ids(size_t count) {
    std::vector<uint32_t> online;
    cpu_set_t set;
    CPU_ZERO(&set);
    if (::sched_getaffinity(0, sizeof(set), &set) == 0) {
        for (uint32_t cpu = 0U; cpu < static_cast<uint32_t>(CPU_SETSIZE); ++cpu) {
            if (CPU_ISSET(cpu, &set)) {
                online.push_back(cpu);
            }
        }
    }
    if (online.empty()) {
        online = {0U, 1U, 2U, 3U};
    }

    std::vector<uint32_t> ids;
    ids.reserve(count);
    for (size_t i = 0U; i < count; ++i) {
        ids.push_back(online[i % online.size()]);
    }
    return ids;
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

[[nodiscard]] std::vector<double> eval_worklist_oracle_f64(const CpuMoeLayerView& layer,
                                                           const CpuColdWorklist& worklist,
                                                           const uint16_t* h_x_bf16) {
    const MoeExpertBlobLayout& layout = layer.layout;
    const MoeExpertPlanes& p = layout.planes;
    const uint32_t m = worklist.num_tokens;
    const uint32_t h = layout.hidden_size;
    const uint32_t inter = layout.intermediate_size;

    std::vector<double> out_f64(static_cast<size_t>(m) * h, 0.0);

    for (uint32_t ce = 0U; ce < worklist.num_cold_experts; ++ce) {
        const CpuColdExpertEntry& entry = worklist.entries[ce];
        const uint32_t nt = entry.token_count;
        const auto expert_id = static_cast<uint32_t>(entry.expert_id);
        const std::byte* blob =
            layer.host_experts_base + (static_cast<uint64_t>(expert_id) * layout.blob_stride_bytes);
        const float* g_scales =
            (layout.codec == WarpCodec::NVFP4_PLANES)
                ? (layer.host_experts_scales +
                   (static_cast<size_t>(expert_id) * kWarpMoeNvfp4GlobalScalesPerExpert))
                : nullptr;

        std::vector<double> x_sub(static_cast<size_t>(nt) * h);
        for (uint32_t ti = 0U; ti < nt; ++ti) {
            const uint32_t tok = entry.token_ids[ti];
            for (uint32_t j = 0U; j < h; ++j) {
                x_sub[(static_cast<size_t>(ti) * h) + j] =
                    bf16_to_f64(h_x_bf16[(static_cast<size_t>(tok) * h) + j]);
            }
        }

        std::vector<double> gate_f64(static_cast<size_t>(nt) * inter, 0.0);
        std::vector<double> up_f64(static_cast<size_t>(nt) * inter, 0.0);
        std::vector<double> mid_f64(static_cast<size_t>(nt) * inter, 0.0);
        std::vector<double> expert_out(static_cast<size_t>(nt) * h, 0.0);

        if (layout.codec == WarpCodec::INT4_SYM_G32) {
            matmul_int4_f64(reinterpret_cast<const uint8_t*>(blob + p.gate_codes_offset),
                            reinterpret_cast<const uint16_t*>(blob + p.gate_scales_offset), inter,
                            h, x_sub.data(), nt, gate_f64.data());
            matmul_int4_f64(reinterpret_cast<const uint8_t*>(blob + p.up_codes_offset),
                            reinterpret_cast<const uint16_t*>(blob + p.up_scales_offset), inter, h,
                            x_sub.data(), nt, up_f64.data());
        } else {
            matmul_nvfp4_f64(reinterpret_cast<const uint8_t*>(blob + p.gate_codes_offset),
                             reinterpret_cast<const uint8_t*>(blob + p.gate_scales_offset),
                             g_scales[0], inter, h, x_sub.data(), nt, gate_f64.data());
            matmul_nvfp4_f64(reinterpret_cast<const uint8_t*>(blob + p.up_codes_offset),
                             reinterpret_cast<const uint8_t*>(blob + p.up_scales_offset),
                             g_scales[1], inter, h, x_sub.data(), nt, up_f64.data());
        }

        for (size_t i = 0U; i < mid_f64.size(); ++i) {
            const double act = (layout.activation == MoeActivation::GeGlu)
                                   ? gelu_pytorch_tanh_f64(gate_f64[i])
                                   : silu_f64(gate_f64[i]);
            mid_f64[i] = act * up_f64[i];
        }

        if (layout.codec == WarpCodec::INT4_SYM_G32) {
            matmul_int4_f64(reinterpret_cast<const uint8_t*>(blob + p.down_codes_offset),
                            reinterpret_cast<const uint16_t*>(blob + p.down_scales_offset), h,
                            inter, mid_f64.data(), nt, expert_out.data());
        } else {
            matmul_nvfp4_f64(reinterpret_cast<const uint8_t*>(blob + p.down_codes_offset),
                             reinterpret_cast<const uint8_t*>(blob + p.down_scales_offset),
                             g_scales[2], h, inter, mid_f64.data(), nt, expert_out.data());
        }

        for (uint32_t ti = 0U; ti < nt; ++ti) {
            const uint32_t tok = entry.token_ids[ti];
            const auto w = static_cast<double>(entry.weights[ti]);
            for (uint32_t j = 0U; j < h; ++j) {
                out_f64[(static_cast<size_t>(tok) * h) + j] +=
                    w * expert_out[(static_cast<size_t>(ti) * h) + j];
            }
        }
    }

    return out_f64;
}

struct SyntheticLayer {
    MoeExpertBlobLayout layout{};
    std::vector<std::byte> storage;
    std::vector<float> expert_scales;

    [[nodiscard]] CpuMoeLayerView view() const noexcept {
        return CpuMoeLayerView{
            .layout = layout,
            .host_experts_base = storage.data(),
            .host_experts_scales = expert_scales.empty() ? nullptr : expert_scales.data(),
        };
    }
};

void fill_int4_plane(uint8_t* codes, uint16_t* scales, uint64_t n, uint64_t k,
                     const std::array<uint16_t, 32U>& scale_lut, uint32_t& rng) {
    const uint64_t code_bytes = int4_sym_g32_codes_bytes(n, k);
    for (uint64_t i = 0ULL; i < code_bytes; ++i) {
        codes[i] = static_cast<uint8_t>(xorshift32(rng) & 0xFFU);
    }
    const uint64_t k_groups = k / kWarpInt4GroupSize;
    for (uint64_t r = 0ULL; r < n; ++r) {
        for (uint64_t kb = 0ULL; kb < k_groups; ++kb) {
            scales[int4_sym_g32_scale_index(r, kb, k_groups)] = scale_lut[xorshift32(rng) & 31U];
        }
    }
}

SyntheticLayer make_int4_layer(uint32_t num_experts, uint32_t hidden_size,
                               uint32_t intermediate_size, MoeActivation activation,
                               uint32_t seed) {
    SyntheticLayer layer;
    const auto res = compute_moe_blob_layout(MoeBlobLayoutSpec{
        .codec = WarpCodec::INT4_SYM_G32,
        .activation = activation,
        .router_policy = MoeRouterPolicy::PreNormScaledSoftmax,
        .num_layers = 1U,
        .num_experts = num_experts,
        .top_k = 8U,
        .hidden_size = hidden_size,
        .intermediate_size = intermediate_size,
        .norm_topk_prob = true,
    });
    EXPECT_TRUE(res.ok()) << res.error;
    layer.layout = *res.value;
    layer.storage.assign(static_cast<size_t>(layer.layout.total_experts_bytes), std::byte{0});

    uint32_t rng = seed;
    std::array<uint16_t, 32U> scale_lut{};
    const float base_s = 0.25F / std::sqrt(static_cast<float>(hidden_size));
    for (uint16_t& s : scale_lut) {
        s = f32_to_f16(rand_f32(rng, base_s * 0.5F, base_s * 1.5F));
    }

    const MoeExpertPlanes& p = layer.layout.planes;
    for (uint32_t e = 0U; e < num_experts; ++e) {
        std::byte* blob =
            layer.storage.data() + static_cast<size_t>(e * layer.layout.blob_stride_bytes);
        fill_int4_plane(reinterpret_cast<uint8_t*>(blob + p.gate_codes_offset),
                        reinterpret_cast<uint16_t*>(blob + p.gate_scales_offset), intermediate_size,
                        hidden_size, scale_lut, rng);
        fill_int4_plane(reinterpret_cast<uint8_t*>(blob + p.up_codes_offset),
                        reinterpret_cast<uint16_t*>(blob + p.up_scales_offset), intermediate_size,
                        hidden_size, scale_lut, rng);
        fill_int4_plane(reinterpret_cast<uint8_t*>(blob + p.down_codes_offset),
                        reinterpret_cast<uint16_t*>(blob + p.down_scales_offset), hidden_size,
                        intermediate_size, scale_lut, rng);
    }
    return layer;
}

void fill_nvfp4_plane(uint8_t* codes, uint8_t* scales, uint64_t rows, uint64_t cols,
                      uint32_t& rng) {
    const uint64_t code_bytes = warp_nvfp4_codes_bytes(rows, cols);
    for (uint64_t i = 0ULL; i < code_bytes; ++i) {
        codes[i] = static_cast<uint8_t>(xorshift32(rng) & 0xFFU);
    }
    const uint64_t scale_bytes = warp_nvfp4_scale_bytes(rows, cols);
    std::memset(scales, 0x00, static_cast<size_t>(scale_bytes));
    const uint64_t k_groups = cols / kWarpNvfp4GroupSize;
    for (uint64_t r = 0ULL; r < rows; ++r) {
        for (uint64_t kg = 0ULL; kg < k_groups; ++kg) {
            scales[warp_nvfp4_scale_index(r, kg, cols)] =
                static_cast<uint8_t>(0x08U + (xorshift32(rng) % 20U));
        }
    }
}

SyntheticLayer make_nvfp4_layer(uint32_t num_experts, uint32_t hidden_size,
                                uint32_t intermediate_size, MoeActivation activation,
                                uint32_t seed) {
    SyntheticLayer layer;
    const auto res = compute_moe_blob_layout(MoeBlobLayoutSpec{
        .codec = WarpCodec::NVFP4_PLANES,
        .activation = activation,
        .router_policy = MoeRouterPolicy::SoftmaxTopK,
        .num_layers = 1U,
        .num_experts = num_experts,
        .top_k = 8U,
        .hidden_size = hidden_size,
        .intermediate_size = intermediate_size,
        .norm_topk_prob = true,
    });
    EXPECT_TRUE(res.ok()) << res.error;
    layer.layout = *res.value;
    layer.storage.assign(static_cast<size_t>(layer.layout.total_experts_bytes), std::byte{0});
    layer.expert_scales.resize(static_cast<size_t>(num_experts) *
                               kWarpMoeNvfp4GlobalScalesPerExpert);

    uint32_t rng = seed;
    const MoeExpertPlanes& p = layer.layout.planes;
    for (uint32_t e = 0U; e < num_experts; ++e) {
        // Distinct per-projection global scales (s_gate != s_up != s_down) per expert.
        layer.expert_scales[(static_cast<size_t>(e) * 3U) + 0U] =
            0.55F + (0.02F * static_cast<float>(e));
        layer.expert_scales[(static_cast<size_t>(e) * 3U) + 1U] =
            1.25F + (0.03F * static_cast<float>(e));
        layer.expert_scales[(static_cast<size_t>(e) * 3U) + 2U] =
            0.40F + (0.015F * static_cast<float>(e));

        std::byte* blob =
            layer.storage.data() + static_cast<size_t>(e * layer.layout.blob_stride_bytes);
        fill_nvfp4_plane(reinterpret_cast<uint8_t*>(blob + p.gate_codes_offset),
                         reinterpret_cast<uint8_t*>(blob + p.gate_scales_offset), intermediate_size,
                         hidden_size, rng);
        fill_nvfp4_plane(reinterpret_cast<uint8_t*>(blob + p.up_codes_offset),
                         reinterpret_cast<uint8_t*>(blob + p.up_scales_offset), intermediate_size,
                         hidden_size, rng);
        fill_nvfp4_plane(reinterpret_cast<uint8_t*>(blob + p.down_codes_offset),
                         reinterpret_cast<uint8_t*>(blob + p.down_scales_offset), hidden_size,
                         intermediate_size, rng);
    }
    return layer;
}

std::vector<uint16_t> make_bf16_inputs(uint32_t m, uint32_t hidden_size, uint32_t seed) {
    uint32_t rng = seed;
    std::vector<uint16_t> x(static_cast<size_t>(m) * hidden_size);
    for (uint16_t& val : x) {
        val = f32_to_bf16(rand_f32(rng, -1.0F, 1.0F));
    }
    return x;
}

// Builds a deterministic ascending-expert-id worklist. When leave_zero_cold_tokens is true and
// m >= 2, token 0 (and token m - 1 when m >= 4) receives 0 cold experts so mixed 0-cold /
// multi-cold tokens are verified.
CpuColdWorklist make_worklist(uint32_t m, uint32_t num_cold_experts, uint32_t num_experts,
                              bool leave_zero_cold_tokens, uint32_t seed,
                              std::vector<uint32_t>& token_cold_counts_out) {
    CpuColdWorklist wl{};
    wl.num_tokens = m;
    wl.num_cold_experts = num_cold_experts;
    token_cold_counts_out.assign(m, 0U);

    if (num_cold_experts == 0U) {
        return wl;
    }

    std::vector<uint8_t> eligible_tokens;
    for (uint32_t tok = 0U; tok < m; ++tok) {
        if (leave_zero_cold_tokens && m >= 2U && (tok == 0U || (m >= 4U && tok == m - 1U))) {
            continue;
        }
        eligible_tokens.push_back(static_cast<uint8_t>(tok));
    }
    if (eligible_tokens.empty()) {
        eligible_tokens.push_back(0U);
    }

    uint32_t rng = seed;
    for (uint32_t ce = 0U; ce < num_cold_experts; ++ce) {
        CpuColdExpertEntry& entry = wl.entries[ce];
        entry.expert_id = static_cast<int32_t>((ce * num_experts) / num_cold_experts);

        const uint32_t max_tc = static_cast<uint32_t>(eligible_tokens.size());
        const uint32_t tc = std::min<uint32_t>(max_tc, 1U + (xorshift32(rng) % max_tc));
        entry.token_count = static_cast<uint8_t>(tc);

        std::vector<uint8_t> perm = eligible_tokens;
        for (size_t i = perm.size() - 1U; i > 0U; --i) {
            const size_t j = xorshift32(rng) % (i + 1U);
            std::swap(perm[i], perm[j]);
        }
        std::sort(perm.begin(), perm.begin() + static_cast<std::ptrdiff_t>(tc));

        for (uint32_t ti = 0U; ti < tc; ++ti) {
            entry.token_ids[ti] = perm[ti];
            entry.weights[ti] = rand_f32(rng, 0.15F, 0.85F);
            ++token_cold_counts_out[perm[ti]];
        }
    }
    return wl;
}

CpuColdWorklist extract_single_token_worklist(const CpuColdWorklist& full_wl, uint8_t target_tok) {
    CpuColdWorklist single{};
    single.num_tokens = 1U;
    single.num_cold_experts = 0U;

    for (uint32_t ce = 0U; ce < full_wl.num_cold_experts; ++ce) {
        const CpuColdExpertEntry& src = full_wl.entries[ce];
        for (uint32_t ti = 0U; ti < src.token_count; ++ti) {
            if (src.token_ids[ti] == target_tok) {
                CpuColdExpertEntry& dst = single.entries[single.num_cold_experts++];
                dst.expert_id = src.expert_id;
                dst.token_count = 1U;
                dst.token_ids[0] = 0U;
                dst.weights[0] = src.weights[ti];
                break;
            }
        }
    }
    return single;
}

void verify_layer_matrix(const SyntheticLayer& layer, uint32_t seed_base) {
    const uint32_t h = layer.layout.hidden_size;
    const CpuMoeLayerView view = layer.view();

    CpuMoeConfig cfg{};
    cfg.worker_cpu_ids = pick_worker_cpu_ids(4U);
    cfg.lazy_start = true;
    ExpertPool pool(std::move(cfg));

    const std::array<std::pair<uint32_t, uint32_t>, 9U> cases = {{
        {1U, 0U},
        {1U, 1U},
        {2U, 2U},
        {4U, 4U},
        {8U, 0U},
        {8U, 8U},
        {16U, 1U},
        {16U, 8U},
        {16U, 20U},
    }};

    for (size_t idx = 0U; idx < cases.size(); ++idx) {
        const auto [m, num_cold] = cases[idx];
        const std::vector<uint16_t> x_bf16 =
            make_bf16_inputs(m, h, seed_base + static_cast<uint32_t>(idx * 17U));
        std::vector<uint32_t> tok_counts;
        const bool leave_zero = (m >= 2U) && (num_cold > 0U);
        const CpuColdWorklist wl =
            make_worklist(m, num_cold, kNumExperts, leave_zero,
                          seed_base + static_cast<uint32_t>(idx * 31U) + 1U, tok_counts);

        std::vector<float> out1(static_cast<size_t>(m) * h, kOutputSentinel);
        ASSERT_EQ(pool.execute_layer(wl, x_bf16.data(), view, out1.data()), WARP_OK)
            << "m=" << m << " cold=" << num_cold;

        std::vector<float> out2(static_cast<size_t>(m) * h, kOutputSentinel);
        ASSERT_EQ(pool.execute_layer(wl, x_bf16.data(), view, out2.data()), WARP_OK)
            << "repeat m=" << m << " cold=" << num_cold;

        // Bit-exact repeatability across runs.
        EXPECT_EQ(out1, out2) << "m=" << m << " cold=" << num_cold;

        const std::vector<double> oracle = eval_worklist_oracle_f64(view, wl, x_bf16.data());
        for (uint32_t tok = 0U; tok < m; ++tok) {
            const auto act_row =
                std::span<const float>(out1).subspan(static_cast<size_t>(tok) * h, h);
            if (tok_counts[tok] == 0U) {
                for (const float val : act_row) {
                    ASSERT_EQ(val, 0.0F) << "0-cold token=" << tok << " m=" << m;
                }
            } else {
                const auto ref_row =
                    std::span<const double>(oracle).subspan(static_cast<size_t>(tok) * h, h);
                EXPECT_GT(cosine_similarity(act_row, ref_row), 0.9999)
                    << "m=" << m << " cold=" << num_cold << " tok=" << tok;
                EXPECT_LT(rel_l2_error(act_row, ref_row), 0.015)
                    << "m=" << m << " cold=" << num_cold << " tok=" << tok;
            }
        }
    }

    // Verify bit-exact NT=1 vs NT=8 invariance:
    //   (a) thread count 1 (0 workers) vs 8 (7 workers)
    //   (b) token batch size M=1 (nt=1) vs M=8 (nt up to 8)
    {
        constexpr uint32_t kM = 8U;
        const std::vector<uint16_t> x_bf16 = make_bf16_inputs(kM, h, seed_base + 0x9001U);
        std::vector<uint32_t> tok_counts;
        CpuColdWorklist wl =
            make_worklist(kM, 8U, kNumExperts, false, seed_base + 0x9002U, tok_counts);
        // Force entry 0 to serve all 8 tokens (nt = 8) so the NT=8 strip path is guaranteed active.
        wl.entries[0].token_count = kM;
        for (uint32_t t = 0U; t < kM; ++t) {
            wl.entries[0].token_ids[t] = static_cast<uint8_t>(t);
            wl.entries[0].weights[t] = 0.25F + (0.05F * static_cast<float>(t));
        }

        CpuMoeConfig cfg_t1{};
        cfg_t1.lazy_start = true;
        ExpertPool pool_t1(std::move(cfg_t1));

        CpuMoeConfig cfg_t8{};
        cfg_t8.worker_cpu_ids = pick_worker_cpu_ids(7U);
        cfg_t8.lazy_start = true;
        ExpertPool pool_t8(std::move(cfg_t8));

        std::vector<float> out_t1(static_cast<size_t>(kM) * h, kOutputSentinel);
        std::vector<float> out_t8(static_cast<size_t>(kM) * h, kOutputSentinel);
        ASSERT_EQ(pool_t1.execute_layer(wl, x_bf16.data(), view, out_t1.data()), WARP_OK);
        ASSERT_EQ(pool_t8.execute_layer(wl, x_bf16.data(), view, out_t8.data()), WARP_OK);
        EXPECT_EQ(out_t1, out_t8);

        for (const uint8_t tok : {uint8_t{0U}, uint8_t{3U}, uint8_t{7U}}) {
            const CpuColdWorklist single_wl = extract_single_token_worklist(wl, tok);
            std::vector<float> out_single(h, kOutputSentinel);
            ASSERT_EQ(pool_t8.execute_layer(single_wl,
                                            x_bf16.data() + (static_cast<size_t>(tok) * h), view,
                                            out_single.data()),
                      WARP_OK);
            for (uint32_t j = 0U; j < h; ++j) {
                ASSERT_EQ(out_single[j], out_t8[(static_cast<size_t>(tok) * h) + j])
                    << "NT=1 vs NT=8 tok=" << static_cast<unsigned>(tok) << " h=" << j;
            }
        }
    }
}

TEST(ExpertPoolTest, LazyLifecycleZeroColdWorklistAndRapidChurn) {
    const SyntheticLayer layer =
        make_int4_layer(kNumExperts, 256U, 192U, MoeActivation::GeGlu, 0x10101010U);
    const CpuMoeLayerView view = layer.view();
    const uint32_t h = layer.layout.hidden_size;
    const std::vector<uint16_t> x_bf16 = make_bf16_inputs(8U, h, 0x10101011U);

    // Lazy start remains unstarted until first non-empty worklist.
    {
        CpuMoeConfig cfg{};
        cfg.worker_cpu_ids = pick_worker_cpu_ids(4U);
        cfg.lazy_start = true;
        ExpertPool pool(std::move(cfg));

        EXPECT_FALSE(pool.started());
        EXPECT_EQ(pool.worker_count(), 0U);
        EXPECT_EQ(pool.active_isa(), detect_cpu_isa());

        CpuColdWorklist empty_wl{};
        empty_wl.num_tokens = 8U;
        empty_wl.num_cold_experts = 0U;
        std::vector<float> y_cpu(8U * h, kOutputSentinel);
        ASSERT_EQ(pool.execute_layer(empty_wl, x_bf16.data(), view, y_cpu.data()), WARP_OK);
        EXPECT_FALSE(pool.started());
        EXPECT_EQ(pool.worker_count(), 0U);
        for (const float v : y_cpu) {
            ASSERT_EQ(v, 0.0F);
        }

        std::vector<uint32_t> tok_counts;
        const CpuColdWorklist active_wl =
            make_worklist(4U, 4U, kNumExperts, false, 0x10101012U, tok_counts);
        std::vector<float> y_active(4U * h, kOutputSentinel);
        ASSERT_EQ(pool.execute_layer(active_wl, x_bf16.data(), view, y_active.data()), WARP_OK);
        EXPECT_TRUE(pool.started());
        EXPECT_EQ(pool.worker_count(), 4U);
        EXPECT_EQ(pool.ensure_started(), WARP_OK);
        EXPECT_EQ(pool.worker_count(), 4U);
    }

    // Eager start spawns immediately.
    {
        CpuMoeConfig cfg{};
        cfg.worker_cpu_ids = pick_worker_cpu_ids(4U);
        cfg.lazy_start = false;
        ExpertPool pool(std::move(cfg));
        EXPECT_TRUE(pool.started());
        EXPECT_EQ(pool.worker_count(), 4U);
    }

    // Rapid construct / execute / move / destroy loop under TSan across spin_us = 0 (immediate
    // futex park), spin_us = 200 (default spin-then-futex), and begin_step()/quiesce().
    constexpr std::array<uint32_t, 3U> kSpinBudgets = {0U, 200U, 200U};
    std::vector<uint32_t> tok_counts;
    const CpuColdWorklist wl = make_worklist(4U, 6U, kNumExperts, false, 0x10101013U, tok_counts);
    std::vector<float> y_buf(4U * h, kOutputSentinel);

    for (uint32_t iter = 0U; iter < 12U; ++iter) {
        const bool use_step_scope = (iter % 3U) == 2U;
        CpuMoeConfig cfg{};
        cfg.worker_cpu_ids = pick_worker_cpu_ids(4U);
        cfg.lazy_start = (iter % 2U) == 0U;
        cfg.spin_us = kSpinBudgets[iter % kSpinBudgets.size()];

        ExpertPool pool(std::move(cfg));
        ExpertPool moved = std::move(pool);
        if (use_step_scope) {
            moved.begin_step();
        }
        std::ranges::fill(y_buf, kOutputSentinel);
        ASSERT_EQ(moved.execute_layer(wl, x_bf16.data(), view, y_buf.data()), WARP_OK);
        if (use_step_scope || (iter % 2U) == 0U) {
            moved.quiesce();
        }
    }
}

TEST(ExpertPoolTest, Int4MultiThreadedParityDeterminismAndMCoverage) {
    const SyntheticLayer layer =
        make_int4_layer(kNumExperts, 256U, 192U, MoeActivation::GeGlu, 0x20202020U);
    verify_layer_matrix(layer, 0x20203000U);
}

TEST(ExpertPoolTest, Nvfp4MultiThreadedParityDeterminismAndMCoverage) {
    const SyntheticLayer layer =
        make_nvfp4_layer(kNumExperts, 512U, 256U, MoeActivation::SwiGlu, 0x30303030U);
    verify_layer_matrix(layer, 0x30304000U);
}

TEST(ExpertPoolTest, CrossCodecActivationParity) {
    constexpr uint32_t kHidden = 256U;
    constexpr uint32_t kInter = 128U;
    constexpr uint32_t kM = 4U;

    const std::array<SyntheticLayer, 2U> layers = {{
        make_int4_layer(kNumExperts, kHidden, kInter, MoeActivation::SwiGlu, 0x20260701U),
        make_nvfp4_layer(kNumExperts, kHidden, kInter, MoeActivation::GeGlu, 0x20260702U),
    }};

    CpuMoeConfig cfg{};
    cfg.worker_cpu_ids = pick_worker_cpu_ids(4U);
    cfg.lazy_start = true;
    ExpertPool pool(std::move(cfg));

    for (size_t li = 0U; li < layers.size(); ++li) {
        const CpuMoeLayerView view = layers[li].view();
        const std::vector<uint16_t> x_bf16 =
            make_bf16_inputs(kM, kHidden, 0x20260710U + static_cast<uint32_t>(li));
        std::vector<uint32_t> tok_counts;
        const CpuColdWorklist wl = make_worklist(
            kM, 6U, kNumExperts, false, 0x20260720U + static_cast<uint32_t>(li), tok_counts);

        std::vector<float> out(static_cast<size_t>(kM) * kHidden, kOutputSentinel);
        ASSERT_EQ(pool.execute_layer(wl, x_bf16.data(), view, out.data()), WARP_OK)
            << "case=" << li;

        const std::vector<double> oracle = eval_worklist_oracle_f64(view, wl, x_bf16.data());
        for (uint32_t tok = 0U; tok < kM; ++tok) {
            ASSERT_GT(tok_counts[tok], 0U) << "case=" << li << " tok=" << tok;
            const auto act_row =
                std::span<const float>(out).subspan(static_cast<size_t>(tok) * kHidden, kHidden);
            const auto ref_row = std::span<const double>(oracle).subspan(
                static_cast<size_t>(tok) * kHidden, kHidden);
            EXPECT_GT(cosine_similarity(act_row, ref_row), 0.9999)
                << "case=" << li << " tok=" << tok;
            EXPECT_LT(rel_l2_error(act_row, ref_row), 0.015) << "case=" << li << " tok=" << tok;
        }

        // Verify the opposite activation produces a distinct result.
        CpuMoeLayerView alt_view = view;
        alt_view.layout.activation = (view.layout.activation == MoeActivation::GeGlu)
                                         ? MoeActivation::SwiGlu
                                         : MoeActivation::GeGlu;
        std::vector<float> alt_out(static_cast<size_t>(kM) * kHidden, kOutputSentinel);
        ASSERT_EQ(pool.execute_layer(wl, x_bf16.data(), alt_view, alt_out.data()), WARP_OK)
            << "case=" << li;
        EXPECT_NE(alt_out, out) << "case=" << li;
        for (uint32_t tok = 0U; tok < kM; ++tok) {
            const auto alt_row = std::span<const float>(alt_out).subspan(
                static_cast<size_t>(tok) * kHidden, kHidden);
            const auto ref_row = std::span<const double>(oracle).subspan(
                static_cast<size_t>(tok) * kHidden, kHidden);
            EXPECT_GE(rel_l2_error(alt_row, ref_row), 0.015) << "case=" << li << " tok=" << tok;
        }
    }
}

TEST(ExpertPoolTest, WaitModesMultiThreadedStressAndParity) {
    const SyntheticLayer int4_layer =
        make_int4_layer(kNumExperts, 256U, 192U, MoeActivation::GeGlu, 0x40404040U);
    const SyntheticLayer nvfp4_layer =
        make_nvfp4_layer(kNumExperts, 512U, 256U, MoeActivation::SwiGlu, 0x50505050U);

    struct WaitModeSpec {
        const char* label;
        uint32_t spin_us;
        bool use_begin_step;
        bool call_quiesce;
    };
    constexpr std::array<WaitModeSpec, 4U> kModes = {{
        {"immediate_futex_0us", 0U, false, false},
        {"default_spin_200us", 200U, false, true},
        {"step_scoped_spin_200us", 200U, true, true},
        {"step_scoped_spin_0us", 0U, true, true},
    }};
    const std::array<const SyntheticLayer*, 2U> layers = {&int4_layer, &nvfp4_layer};

    for (size_t li = 0U; li < layers.size(); ++li) {
        const SyntheticLayer& layer = *layers[li];
        const CpuMoeLayerView view = layer.view();
        const uint32_t h = layer.layout.hidden_size;
        constexpr uint32_t kM = 8U;
        const std::vector<uint16_t> x_bf16 =
            make_bf16_inputs(kM, h, 0x60000000U + static_cast<uint32_t>(li));
        std::vector<uint32_t> tok_counts;
        const CpuColdWorklist wl = make_worklist(
            kM, 12U, kNumExperts, true, 0x60001000U + static_cast<uint32_t>(li), tok_counts);

        std::vector<float> baseline_out;
        for (const WaitModeSpec& mode : kModes) {
            CpuMoeConfig cfg{};
            cfg.worker_cpu_ids = pick_worker_cpu_ids(4U);
            cfg.lazy_start = true;
            cfg.spin_us = mode.spin_us;

            ExpertPool pool(std::move(cfg));
            if (mode.use_begin_step) {
                pool.begin_step();
            }

            std::vector<float> out(static_cast<size_t>(kM) * h, kOutputSentinel);
            for (uint32_t step = 0U; step < 6U; ++step) {
                std::ranges::fill(out, kOutputSentinel);
                ASSERT_EQ(pool.execute_layer(wl, x_bf16.data(), view, out.data()), WARP_OK)
                    << "layer=" << li << " mode=" << mode.label << " step=" << step;
                if (baseline_out.empty()) {
                    baseline_out = out;
                } else {
                    EXPECT_EQ(out, baseline_out)
                        << "layer=" << li << " mode=" << mode.label << " step=" << step;
                }
            }

            if (mode.call_quiesce) {
                pool.quiesce();
                // Verify clean futex wake-up after quiesce().
                std::ranges::fill(out, kOutputSentinel);
                ASSERT_EQ(pool.execute_layer(wl, x_bf16.data(), view, out.data()), WARP_OK)
                    << "layer=" << li << " mode=" << mode.label << " post-quiesce";
                EXPECT_EQ(out, baseline_out);
            }
        }
    }
}

TEST(ExpertPoolTest, NegativeControlsWorklistValidationAndInvalidScaleRecovery) {
    SyntheticLayer nv_layer =
        make_nvfp4_layer(kNumExperts, 256U, 128U, MoeActivation::SwiGlu, 0x70707070U);
    const CpuMoeLayerView view = nv_layer.view();
    const uint32_t h = nv_layer.layout.hidden_size;
    const std::vector<uint16_t> x_bf16 = make_bf16_inputs(16U, h, 0x70707071U);
    std::vector<float> y_cpu(16U * h, kOutputSentinel);

    CpuMoeConfig cfg{};
    cfg.worker_cpu_ids = pick_worker_cpu_ids(4U);
    cfg.lazy_start = false;
    ExpertPool pool(std::move(cfg));
    ASSERT_TRUE(pool.started());

    auto make_valid_wl = []() {
        CpuColdWorklist wl{};
        wl.num_tokens = 4U;
        wl.num_cold_experts = 2U;
        wl.entries[0].expert_id = 1;
        wl.entries[0].token_count = 2U;
        wl.entries[0].token_ids[0] = 0U;
        wl.entries[0].token_ids[1] = 2U;
        wl.entries[0].weights[0] = 0.5F;
        wl.entries[0].weights[1] = 0.5F;
        wl.entries[1].expert_id = 3;
        wl.entries[1].token_count = 1U;
        wl.entries[1].token_ids[0] = 1U;
        wl.entries[1].weights[0] = 1.0F;
        return wl;
    };

    const CpuColdWorklist valid_wl = make_valid_wl();
    std::vector<float> good_ref(4U * h, kOutputSentinel);
    ASSERT_EQ(pool.execute_layer(valid_wl, x_bf16.data(), view, good_ref.data()), WARP_OK);

    // Invalid worklist fields.
    {
        CpuColdWorklist bad = valid_wl;
        bad.num_tokens = 0U;
        EXPECT_EQ(pool.execute_layer(bad, x_bf16.data(), view, y_cpu.data()), WARP_ERR_INVALID_ARG);
    }
    {
        CpuColdWorklist bad = valid_wl;
        bad.num_tokens = 17U;
        EXPECT_EQ(pool.execute_layer(bad, x_bf16.data(), view, y_cpu.data()), WARP_ERR_INVALID_ARG);
    }
    {
        CpuColdWorklist bad = valid_wl;
        bad.num_cold_experts = 129U;
        EXPECT_EQ(pool.execute_layer(bad, x_bf16.data(), view, y_cpu.data()), WARP_ERR_INVALID_ARG);
    }
    {
        CpuColdWorklist bad = valid_wl;
        bad.entries[0].token_count = 0U;
        EXPECT_EQ(pool.execute_layer(bad, x_bf16.data(), view, y_cpu.data()), WARP_ERR_INVALID_ARG);
    }
    {
        CpuColdWorklist bad = valid_wl;
        bad.entries[0].token_count = 5U; // > num_tokens (4)
        EXPECT_EQ(pool.execute_layer(bad, x_bf16.data(), view, y_cpu.data()), WARP_ERR_INVALID_ARG);
    }
    {
        CpuColdWorklist bad = valid_wl;
        bad.entries[0].token_ids[1] = 4U; // >= num_tokens (4)
        EXPECT_EQ(pool.execute_layer(bad, x_bf16.data(), view, y_cpu.data()), WARP_ERR_INVALID_ARG);
    }
    {
        CpuColdWorklist bad = valid_wl;
        bad.entries[0].token_ids[0] = 2U;
        bad.entries[0].token_ids[1] = 2U; // duplicate token_id
        EXPECT_EQ(pool.execute_layer(bad, x_bf16.data(), view, y_cpu.data()), WARP_ERR_INVALID_ARG);
    }
    {
        CpuColdWorklist bad = valid_wl;
        bad.entries[0].expert_id = -1;
        EXPECT_EQ(pool.execute_layer(bad, x_bf16.data(), view, y_cpu.data()), WARP_ERR_INVALID_ARG);
    }
    {
        CpuColdWorklist bad = valid_wl;
        bad.entries[1].expert_id = static_cast<int32_t>(kNumExperts);
        EXPECT_EQ(pool.execute_layer(bad, x_bf16.data(), view, y_cpu.data()), WARP_ERR_INVALID_ARG);
    }

    // Null buffers & invalid global scales.
    EXPECT_EQ(pool.execute_layer(valid_wl, nullptr, view, y_cpu.data()), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(pool.execute_layer(valid_wl, x_bf16.data(), view, nullptr), WARP_ERR_INVALID_ARG);
    {
        CpuMoeLayerView bad_view = view;
        bad_view.host_experts_base = nullptr;
        EXPECT_EQ(pool.execute_layer(valid_wl, x_bf16.data(), bad_view, y_cpu.data()),
                  WARP_ERR_INVALID_ARG);
    }
    {
        CpuMoeLayerView bad_view = view;
        bad_view.host_experts_scales = nullptr;
        EXPECT_EQ(pool.execute_layer(valid_wl, x_bf16.data(), bad_view, y_cpu.data()),
                  WARP_ERR_INVALID_ARG);
    }
    {
        std::vector<float> bad_scales = nv_layer.expert_scales;
        bad_scales[(1U * 3U) + 1U] = std::numeric_limits<float>::quiet_NaN();
        CpuMoeLayerView bad_view = view;
        bad_view.host_experts_scales = bad_scales.data();
        EXPECT_EQ(pool.execute_layer(valid_wl, x_bf16.data(), bad_view, y_cpu.data()),
                  WARP_ERR_INVALID_ARG);
    }

    // Inject scale_ue4m3 = 0x7F in Pass 1 (gate, up) and Pass 2 (down) of cold expert 1:
    // workers must return WARP_ERR_INVALID_ARG cleanly without hanging and stay reusable.
    const size_t exp1_off = static_cast<size_t>(1U * nv_layer.layout.blob_stride_bytes);
    {
        const size_t gate_idx = exp1_off +
                                static_cast<size_t>(nv_layer.layout.planes.gate_scales_offset) +
                                warp_nvfp4_scale_index(64ULL, 4ULL, nv_layer.layout.hidden_size);
        const std::byte saved = nv_layer.storage[gate_idx];
        nv_layer.storage[gate_idx] = std::byte{0x7F};
        EXPECT_EQ(pool.execute_layer(valid_wl, x_bf16.data(), view, y_cpu.data()),
                  WARP_ERR_INVALID_ARG);
        nv_layer.storage[gate_idx] = saved;
    }
    {
        const size_t up_idx = exp1_off +
                              static_cast<size_t>(nv_layer.layout.planes.up_scales_offset) +
                              warp_nvfp4_scale_index(96ULL, 8ULL, nv_layer.layout.hidden_size);
        const std::byte saved = nv_layer.storage[up_idx];
        nv_layer.storage[up_idx] = std::byte{0x7F};
        EXPECT_EQ(pool.execute_layer(valid_wl, x_bf16.data(), view, y_cpu.data()),
                  WARP_ERR_INVALID_ARG);
        nv_layer.storage[up_idx] = saved;
    }
    {
        const size_t down_idx =
            exp1_off + static_cast<size_t>(nv_layer.layout.planes.down_scales_offset) +
            warp_nvfp4_scale_index(128ULL, 2ULL, nv_layer.layout.intermediate_size);
        const std::byte saved = nv_layer.storage[down_idx];
        nv_layer.storage[down_idx] = std::byte{0x7F};
        EXPECT_EQ(pool.execute_layer(valid_wl, x_bf16.data(), view, y_cpu.data()),
                  WARP_ERR_INVALID_ARG);
        nv_layer.storage[down_idx] = saved;
    }

    // Subsequent valid call on the same ExpertPool must succeed and match good_ref bit-exactly.
    std::vector<float> recovered(4U * h, kOutputSentinel);
    ASSERT_EQ(pool.execute_layer(valid_wl, x_bf16.data(), view, recovered.data()), WARP_OK);
    EXPECT_EQ(recovered, good_ref);

    // Unsupported ISA override fails cleanly without starting threads.
    {
        CpuMoeConfig bad_cfg{};
        bad_cfg.worker_cpu_ids = pick_worker_cpu_ids(2U);
        // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
        bad_cfg.isa_override = static_cast<CpuIsa>(99U);
        bad_cfg.lazy_start = true;
        ExpertPool bad_pool(std::move(bad_cfg));
        EXPECT_FALSE(bad_pool.started());
        EXPECT_EQ(bad_pool.ensure_started(), WARP_ERR_UNSUPPORTED);
        EXPECT_EQ(bad_pool.execute_layer(valid_wl, x_bf16.data(), view, y_cpu.data()),
                  WARP_ERR_UNSUPPORTED);
        EXPECT_FALSE(bad_pool.started());
    }
}

} // namespace
} // namespace warp::kernels
