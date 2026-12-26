#include "bench.hpp"
#include "bench_gpu_common.cuh"
#include "llc_flush.hpp"
#include "warp.h"
#include "warp/cpu_isa.hpp"
#include "warp/kernels/cpu_moe.hpp"
#include "warp/kernels/moe_gemm.hpp"
#include "warp/moe_layout.hpp"
#include "warp/pinned_host_memory.hpp"
#include "warp/warp_format.hpp"
#include "warp/warp_loader.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace warp {
namespace {

using bench_detail::BenchSampleWindow;
using bench_detail::CaseTelemetry;
using bench_detail::finalize_result_telemetry;
using bench_detail::GpuBenchContext;
using bench_detail::kBytesPerMib;
using bench_detail::make_l1_bench_case;
using bench_detail::warp_check;

constexpr uint32_t kTopK = 8U;
constexpr uint32_t kDefaultColdExperts = 4U;
constexpr uint32_t kMaxBenchTokens = 8U;

constexpr uint32_t kInt4Hidden = 2816U;
constexpr uint32_t kInt4Inter = 704U;
constexpr uint32_t kInt4PoolExperts = 32U;

constexpr uint32_t kNvfp4Hidden = 2048U;
constexpr uint32_t kNvfp4Inter = 512U;
constexpr uint32_t kNvfp4PoolExperts = 64U;

template <typename T> T unwrap_result(Result<T> outcome, const char* context) {
    if (!outcome.ok()) {
        throw std::runtime_error(std::string(context) + " failed: " + outcome.error);
    }
    return std::move(*outcome.value);
}

[[nodiscard]] uint32_t xorshift32(uint32_t& state) noexcept {
    state ^= state << 13U;
    state ^= state >> 17U;
    state ^= state << 5U;
    return state;
}

[[nodiscard]] float rand_range(uint32_t& state, float lo, float hi) noexcept {
    const float u = static_cast<float>(xorshift32(state) & 0x00FFFFFFU) / 16777216.0F;
    return lo + ((hi - lo) * u);
}

[[nodiscard]] uint16_t f32_to_f16_bits(float x) noexcept {
    const __half h = __float2half_rn(x);
    uint16_t bits = 0U;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

[[nodiscard]] uint16_t f32_to_bf16_bits(float x) noexcept {
    const __nv_bfloat16 bf = __float2bfloat16_rn(x);
    uint16_t bits = 0U;
    std::memcpy(&bits, &bf, sizeof(bits));
    return bits;
}

[[nodiscard]] constexpr std::string_view isa_slug(CpuIsa isa) noexcept {
    switch (isa) {
    case CpuIsa::SSE2:
        return "sse2";
    case CpuIsa::AVX2:
        return "avx2";
    case CpuIsa::AVX2_VNNI:
        return "avx2_vnni";
    }
    return "sse2";
}

[[nodiscard]] std::vector<CpuIsa> supported_simd_isas() {
    std::vector<CpuIsa> isas;
    for (const CpuIsa candidate : {CpuIsa::AVX2, CpuIsa::AVX2_VNNI}) {
        if (kernels::cpu_moe_isa_supported(candidate)) {
            isas.push_back(candidate);
        }
    }
    if (isas.empty()) {
        isas.push_back(CpuIsa::SSE2);
    }
    return isas;
}

[[nodiscard]] std::vector<uint32_t> extract_worker_cpu_ids(const warp_prober_result_t& probe) {
    const size_t count = std::min<size_t>(probe.cpu_worker_count, WARP_PROBER_MAX_WORKERS);
    return std::vector<uint32_t>(probe.worker_cpu_ids, probe.worker_cpu_ids + count);
}

[[nodiscard]] std::optional<double> compute_ddr_bw_pct(double effective_gb_s,
                                                       const ProberRoofline& roofline) noexcept {
    if (!std::isfinite(effective_gb_s) || effective_gb_s <= 0.0 ||
        !std::isfinite(roofline.ddr_bw_gbs) || roofline.ddr_bw_gbs <= 0.0) {
        return std::nullopt;
    }
    return (effective_gb_s / roofline.ddr_bw_gbs) * 100.0;
}

void fill_int4_matrix(uint8_t* codes, uint16_t* scales, uint64_t n, uint64_t k,
                      const std::array<uint16_t, 64U>& scale_lut, uint32_t& rng) {
    const size_t code_u32_count = static_cast<size_t>((n * (k / 2ULL)) / 4ULL);
    auto* codes_u32 = reinterpret_cast<uint32_t*>(codes);
    for (size_t i = 0U; i < code_u32_count; ++i) {
        codes_u32[i] = xorshift32(rng);
    }
    const uint64_t k_groups = k / static_cast<uint64_t>(kWarpInt4GroupSize);
    for (uint64_t row = 0ULL; row < n; ++row) {
        for (uint64_t g = 0ULL; g < k_groups; ++g) {
            scales[int4_sym_g32_scale_index(row, g, k_groups)] = scale_lut[xorshift32(rng) & 63U];
        }
    }
}

void fill_int4_expert_blob(uint8_t* blob, const MoeExpertBlobLayout& layout,
                           const std::array<uint16_t, 64U>& scale_lut, uint32_t& rng) {
    std::memset(blob, 0, static_cast<size_t>(layout.blob_stride_bytes));
    fill_int4_matrix(blob + layout.planes.gate_codes_offset,
                     reinterpret_cast<uint16_t*>(blob + layout.planes.gate_scales_offset),
                     layout.intermediate_size, layout.hidden_size, scale_lut, rng);
    fill_int4_matrix(blob + layout.planes.up_codes_offset,
                     reinterpret_cast<uint16_t*>(blob + layout.planes.up_scales_offset),
                     layout.intermediate_size, layout.hidden_size, scale_lut, rng);
    fill_int4_matrix(blob + layout.planes.down_codes_offset,
                     reinterpret_cast<uint16_t*>(blob + layout.planes.down_scales_offset),
                     layout.hidden_size, layout.intermediate_size, scale_lut, rng);
}

void fill_nvfp4_plane(uint8_t* codes_dst, uint8_t* scales_dst, uint64_t rows, uint64_t cols,
                      uint32_t& rng) {
    const size_t code_u32_count = static_cast<size_t>((rows * (cols / 2ULL)) / 4ULL);
    auto* codes_u32 = reinterpret_cast<uint32_t*>(codes_dst);
    for (size_t i = 0U; i < code_u32_count; ++i) {
        codes_u32[i] = xorshift32(rng);
    }
    const uint64_t scale_bytes = warp_nvfp4_scale_bytes(rows, cols);
    std::memset(scales_dst, 0x00, static_cast<size_t>(scale_bytes));
    const uint64_t k_groups = cols / static_cast<uint64_t>(kWarpNvfp4GroupSize);
    for (uint64_t r = 0ULL; r < rows; ++r) {
        for (uint64_t kg = 0ULL; kg < k_groups; ++kg) {
            // Strictly valid UE4M3 scales <= 0x7E (kWarpNvfp4ScaleMax).
            scales_dst[warp_nvfp4_scale_index(r, kg, cols)] =
                static_cast<uint8_t>(0x24U + (xorshift32(rng) % 21U));
        }
    }
}

void fill_nvfp4_expert_blob(uint8_t* blob, const MoeExpertBlobLayout& layout, uint32_t& rng) {
    std::memset(blob, 0, static_cast<size_t>(layout.blob_stride_bytes));
    fill_nvfp4_plane(blob + layout.planes.gate_codes_offset,
                     blob + layout.planes.gate_scales_offset, layout.intermediate_size,
                     layout.hidden_size, rng);
    fill_nvfp4_plane(blob + layout.planes.up_codes_offset, blob + layout.planes.up_scales_offset,
                     layout.intermediate_size, layout.hidden_size, rng);
    fill_nvfp4_plane(blob + layout.planes.down_codes_offset,
                     blob + layout.planes.down_scales_offset, layout.hidden_size,
                     layout.intermediate_size, rng);
}

[[nodiscard]] std::vector<float> make_nvfp4_expert_scales(uint32_t num_experts,
                                                          uint32_t hidden_size,
                                                          uint32_t intermediate_size,
                                                          uint32_t& rng) {
    std::vector<float> scales(static_cast<size_t>(num_experts) * 3U);
    const float h_norm = 1.0F / std::sqrt(static_cast<float>(hidden_size));
    const float i_norm = 1.0F / std::sqrt(static_cast<float>(intermediate_size));
    for (uint32_t e = 0U; e < num_experts; ++e) {
        scales[(static_cast<size_t>(e) * 3U) + 0U] = rand_range(rng, 1.5F * h_norm, 3.5F * h_norm);
        scales[(static_cast<size_t>(e) * 3U) + 1U] = rand_range(rng, 6.0F * h_norm, 14.0F * h_norm);
        scales[(static_cast<size_t>(e) * 3U) + 2U] = rand_range(rng, 0.4F * i_norm, 1.4F * i_norm);
    }
    return scales;
}

struct PinnedExpertPool {
    std::string codec_slug;
    MoeExpertBlobLayout layout{};
    PinnedWarpArena pinned_arena;
    std::vector<float> expert_scales;
    std::vector<uint16_t> x_bf16;
    std::vector<float> y_cpu_f32;

    [[nodiscard]] kernels::CpuMoeLayerView view() const noexcept {
        return kernels::CpuMoeLayerView{
            .layout = layout,
            .host_experts_base = pinned_arena.data(),
            .host_experts_scales = expert_scales.empty() ? nullptr : expert_scales.data(),
        };
    }
};

[[nodiscard]] PinnedExpertPool make_int4_pinned_pool(PinnedHostMemory& pinned_mgr) {
    PinnedExpertPool pool;
    pool.codec_slug = "int4_sym_g32_704x2816";
    pool.layout = unwrap_result(compute_moe_blob_layout(MoeBlobLayoutSpec{
                                    .codec = WarpCodec::INT4_SYM_G32,
                                    .activation = MoeActivation::GeGlu,
                                    .router_policy = MoeRouterPolicy::PreNormScaledSoftmax,
                                    .num_layers = 1U,
                                    .num_experts = kInt4PoolExperts,
                                    .top_k = kTopK,
                                    .hidden_size = kInt4Hidden,
                                    .intermediate_size = kInt4Inter,
                                    .norm_topk_prob = true,
                                }),
                                "compute_moe_blob_layout(int4)");

    pool.pinned_arena =
        unwrap_result(PinnedWarpArena::allocate_unregistered(
                          static_cast<size_t>(pool.layout.total_experts_bytes), pinned_mgr),
                      "PinnedWarpArena::allocate_unregistered(int4)");

    uint32_t rng = 0x15A00001U;
    std::array<uint16_t, 64U> scale_lut{};
    for (uint16_t& entry : scale_lut) {
        entry = f32_to_f16_bits(rand_range(rng, 0.0012F, 0.0055F));
    }

    auto* base = reinterpret_cast<uint8_t*>(pool.pinned_arena.data());
    for (uint32_t e = 0U; e < kInt4PoolExperts; ++e) {
        fill_int4_expert_blob(base + (static_cast<size_t>(e) * pool.layout.blob_stride_bytes),
                              pool.layout, scale_lut, rng);
    }

    (void)unwrap_result(pool.pinned_arena.register_with_cuda(HostRegisterMode::Portable),
                        "PinnedWarpArena::register_with_cuda(int4)");

    pool.x_bf16.resize(static_cast<size_t>(kMaxBenchTokens) * kInt4Hidden);
    for (uint16_t& v : pool.x_bf16) {
        v = f32_to_bf16_bits(rand_range(rng, -0.35F, 0.35F));
    }
    pool.y_cpu_f32.resize(static_cast<size_t>(kMaxBenchTokens) * kInt4Hidden, 0.0F);
    return pool;
}

[[nodiscard]] PinnedExpertPool make_nvfp4_pinned_pool(PinnedHostMemory& pinned_mgr) {
    PinnedExpertPool pool;
    pool.codec_slug = "nvfp4_planes_512x2048";
    pool.layout = unwrap_result(compute_moe_blob_layout(MoeBlobLayoutSpec{
                                    .codec = WarpCodec::NVFP4_PLANES,
                                    .activation = MoeActivation::SwiGlu,
                                    .router_policy = MoeRouterPolicy::SoftmaxTopK,
                                    .num_layers = 1U,
                                    .num_experts = kNvfp4PoolExperts,
                                    .top_k = kTopK,
                                    .hidden_size = kNvfp4Hidden,
                                    .intermediate_size = kNvfp4Inter,
                                    .norm_topk_prob = true,
                                }),
                                "compute_moe_blob_layout(nvfp4)");

    pool.pinned_arena =
        unwrap_result(PinnedWarpArena::allocate_unregistered(
                          static_cast<size_t>(pool.layout.total_experts_bytes), pinned_mgr),
                      "PinnedWarpArena::allocate_unregistered(nvfp4)");

    uint32_t rng = 0x15B00001U;
    auto* base = reinterpret_cast<uint8_t*>(pool.pinned_arena.data());
    for (uint32_t e = 0U; e < kNvfp4PoolExperts; ++e) {
        fill_nvfp4_expert_blob(base + (static_cast<size_t>(e) * pool.layout.blob_stride_bytes),
                               pool.layout, rng);
    }
    pool.expert_scales =
        make_nvfp4_expert_scales(kNvfp4PoolExperts, kNvfp4Hidden, kNvfp4Inter, rng);

    (void)unwrap_result(pool.pinned_arena.register_with_cuda(HostRegisterMode::Portable),
                        "PinnedWarpArena::register_with_cuda(nvfp4)");

    pool.x_bf16.resize(static_cast<size_t>(kMaxBenchTokens) * kNvfp4Hidden);
    for (uint16_t& v : pool.x_bf16) {
        v = f32_to_bf16_bits(rand_range(rng, -0.35F, 0.35F));
    }
    pool.y_cpu_f32.resize(static_cast<size_t>(kMaxBenchTokens) * kNvfp4Hidden, 0.0F);
    return pool;
}

[[nodiscard]] kernels::CpuColdWorklist make_rotated_worklist(uint32_t pool_experts,
                                                             uint32_t num_cold, uint32_t nt,
                                                             uint32_t step_index) noexcept {
    kernels::CpuColdWorklist wl{};
    wl.num_cold_experts = num_cold;
    wl.num_tokens = nt;
    const uint32_t base_expert = (step_index * num_cold) % pool_experts;
    const float weight = 1.0F / static_cast<float>(num_cold);
    for (uint32_t e = 0U; e < num_cold; ++e) {
        kernels::CpuColdExpertEntry& entry = wl.entries[e];
        entry.expert_id = static_cast<int32_t>(base_expert + e);
        entry.token_count = static_cast<uint8_t>(nt);
        for (uint32_t t = 0U; t < nt; ++t) {
            entry.token_ids[t] = static_cast<uint8_t>(t);
            entry.weights[t] = weight;
        }
    }
    return wl;
}

struct CpuBenchEnv {
    const GpuBenchContext& ctx;
    const ProberRoofline& roofline;
    const std::vector<uint32_t>& worker_cpu_ids;
    LlcFlush& llc_flush;
    int warmup = 10;
    int iters = 50;
    double pinned_peak_mib = 0.0;
};

[[nodiscard]] BenchCase make_cpu_moe_case(std::string id, std::string metric, std::string unit,
                                          std::string direction, const BenchStats& stats,
                                          const CaseTelemetry& telemetry, double pinned_peak_mib,
                                          std::optional<double> ddr_bw_pct = std::nullopt) {
    BenchCase bench_case =
        make_l1_bench_case("moe_cpu", std::move(id), std::move(metric), std::move(unit),
                           std::move(direction), stats, telemetry);
    bench_case.pinned_ram_peak_mib = pinned_peak_mib;
    bench_case.ddr_bw_pct = ddr_bw_pct;
    return bench_case;
}

struct LayerRunSamples {
    std::vector<double> us_per_expert;
    std::vector<double> bw_gbs;
    CaseTelemetry telemetry;
};

[[nodiscard]] LayerRunSamples measure_layer_run(const CpuBenchEnv& env, PinnedExpertPool& pool_data,
                                                std::optional<CpuIsa> isa_override,
                                                uint32_t num_cold, uint32_t nt) {
    kernels::ExpertPool expert_pool(kernels::CpuMoeConfig{
        .worker_cpu_ids = env.worker_cpu_ids,
        .isa_override = isa_override,
        .lazy_start = true,
        .spin_us = 200U,
    });
    warp_check(expert_pool.ensure_started(), "ExpertPool::ensure_started");

    const kernels::CpuMoeLayerView layer_view = pool_data.view();
    const uint32_t pool_experts = pool_data.layout.num_experts;
    const double total_payload_bytes =
        static_cast<double>(num_cold) * static_cast<double>(pool_data.layout.payload_bytes);

    BenchSampleWindow window(env.ctx);
    for (int i = 0; i < env.warmup; ++i) {
        const kernels::CpuColdWorklist wl =
            make_rotated_worklist(pool_experts, num_cold, nt, static_cast<uint32_t>(i));
        warp_check(expert_pool.execute_layer(wl, pool_data.x_bf16.data(), layer_view,
                                             pool_data.y_cpu_f32.data()),
                   "ExpertPool::execute_layer(warmup)");
    }

    LayerRunSamples out;
    out.us_per_expert.reserve(static_cast<size_t>(env.iters));
    out.bw_gbs.reserve(static_cast<size_t>(env.iters));

    for (int i = 0; i < env.iters; ++i) {
        const kernels::CpuColdWorklist wl = make_rotated_worklist(
            pool_experts, num_cold, nt, static_cast<uint32_t>(env.warmup + i));
        env.llc_flush.flush();

        const auto t0 = std::chrono::steady_clock::now();
        warp_check(expert_pool.execute_layer(wl, pool_data.x_bf16.data(), layer_view,
                                             pool_data.y_cpu_f32.data()),
                   "ExpertPool::execute_layer");
        const auto t1 = std::chrono::steady_clock::now();

        const double elapsed_s = std::chrono::duration<double>(t1 - t0).count();
        if (elapsed_s <= 0.0) {
            throw std::runtime_error("non-positive elapsed time during ExpertPool::execute_layer");
        }
        out.us_per_expert.push_back((elapsed_s * 1e6) / static_cast<double>(num_cold));
        out.bw_gbs.push_back(total_payload_bytes / (elapsed_s * 1e9));
        if (i == 0 || (i + 1) == env.iters) {
            window.sample_peak();
        }
    }

    expert_pool.quiesce();
    out.telemetry = window.finish();
    return out;
}

void run_standard_moe_cpu_cases(const CpuBenchEnv& env, PinnedExpertPool& int4_pool,
                                PinnedExpertPool& nvfp4_pool, std::vector<BenchCase>& cases_out) {
    const std::vector<CpuIsa> isas = supported_simd_isas();
    const std::array<PinnedExpertPool*, 2U> pools{&int4_pool, &nvfp4_pool};
    constexpr std::array<uint32_t, 4U> kNtValues{1U, 2U, 4U, 8U};

    for (const CpuIsa isa : isas) {
        const std::string_view isa_name = isa_slug(isa);
        for (PinnedExpertPool* pool_ptr : pools) {
            const double total_payload_bytes = static_cast<double>(kDefaultColdExperts) *
                                               static_cast<double>(pool_ptr->layout.payload_bytes);
            for (const uint32_t nt : kNtValues) {
                const LayerRunSamples samples =
                    measure_layer_run(env, *pool_ptr, isa, kDefaultColdExperts, nt);
                const BenchStats us_stats = compute_stats(samples.us_per_expert);
                const BenchStats bw_stats = compute_stats(samples.bw_gbs);

                const double p50_total_s =
                    (us_stats.p50 * static_cast<double>(kDefaultColdExperts)) * 1e-6;
                const double effective_gb_s = total_payload_bytes / (p50_total_s * 1e9);
                const std::optional<double> ddr_bw_pct =
                    compute_ddr_bw_pct(effective_gb_s, env.roofline);

                cases_out.push_back(make_cpu_moe_case(
                    std::format("{}_{}_nt{}_us_per_expert", isa_name, pool_ptr->codec_slug, nt),
                    "moe_cpu_latency", "us", "lower_is_better", us_stats, samples.telemetry,
                    env.pinned_peak_mib, ddr_bw_pct));
                cases_out.push_back(make_cpu_moe_case(
                    std::format("{}_{}_nt{}_bw", isa_name, pool_ptr->codec_slug, nt), "moe_cpu_bw",
                    "GB/s", "higher_is_better", bw_stats, samples.telemetry, env.pinned_peak_mib,
                    ddr_bw_pct));
            }
        }
    }
}

} // namespace

BenchResult run_moe_cpu_bench(const MoeCpuBenchOptions& options) {
    if (options.device_index < 0) {
        throw std::invalid_argument("device_index must be >= 0");
    }
    if (options.warmup < kMinWarmupIters) {
        throw std::invalid_argument("warmup must be >= 1");
    }
    if (options.iters < kMinL1Iters) {
        throw std::invalid_argument("L1 benchmarks require iters >= 30");
    }

    const GpuBenchContext ctx(options.device_index);
    BenchResult result = ctx.make_result();
    const ProberRoofline roofline = result.prober_roofline.value_or(ProberRoofline{});
    const std::vector<uint32_t> worker_cpu_ids = extract_worker_cpu_ids(ctx.probe_res);
    LlcFlush llc_flush(ctx.probe_res.cpu_llc_bytes);

    PinnedHostMemory& pinned_mgr =
        PinnedHostMemory::global(ctx.probe_res.max_pinned_ram_budget_bytes);
    pinned_mgr.reset_peak();

    PinnedExpertPool int4_pool = make_int4_pinned_pool(pinned_mgr);
    PinnedExpertPool nvfp4_pool = make_nvfp4_pinned_pool(pinned_mgr);

    const double pinned_peak_mib =
        static_cast<double>(pinned_mgr.peak_pinned_bytes()) / kBytesPerMib;

    const CpuBenchEnv env{
        .ctx = ctx,
        .roofline = roofline,
        .worker_cpu_ids = worker_cpu_ids,
        .llc_flush = llc_flush,
        .warmup = options.warmup,
        .iters = options.iters,
        .pinned_peak_mib = pinned_peak_mib,
    };

    run_standard_moe_cpu_cases(env, int4_pool, nvfp4_pool, result.cases);
    finalize_result_telemetry(result);
    return result;
}

} // namespace warp
