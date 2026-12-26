#include "bench.hpp"
#include "bench_gpu_common.cuh"
#include "l2_flush.hpp"
#include "warp.h"
#include "warp/cublaslt_executor.hpp"
#include "warp/kernels/moe_dispatch.hpp"
#include "warp/kernels/moe_gemm.hpp"
#include "warp/kernels/moe_int4_gemm.hpp"
#include "warp/kernels/moe_nvfp4_gemm.hpp"
#include "warp/moe_layout.hpp"
#include "warp/pdl_state.hpp"
#include "warp/pinned_host_memory.hpp"
#include "warp/vmm.hpp"
#include "warp/vmm_moe_arena.hpp"
#include "warp/warp_format.hpp"
#include "warp/warp_loader.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace warp {
namespace {

using bench_detail::BenchSampleWindow;
using bench_detail::CaseTelemetry;
using bench_detail::compute_bw_mbu_pct;
using bench_detail::cuda_check;
using bench_detail::fill_bf16_device;
using bench_detail::fill_f32_device;
using bench_detail::finalize_result_telemetry;
using bench_detail::GpuBenchContext;
using bench_detail::kBytesPerMib;
using bench_detail::L1TimingEnv;
using bench_detail::make_l1_bench_case;
using bench_detail::measure_timed_case;
using bench_detail::ScopedCudaEvent;
using bench_detail::ScopedCudaStream;
using bench_detail::ScopedDeviceMem;
using bench_detail::warp_check;

constexpr size_t kExpectedMoeGpuCases = 20U;
constexpr size_t kCublasLtWorkspaceBytes = 32ULL * kMiB;
constexpr float kDefaultRouterEps = 1.0e-6F;
constexpr float kNvfp4FixedMidGlobalScale = 0.03125F;
constexpr double kZipfAlpha = 1.05;

constexpr int32_t kInt4NumExperts = 128;
constexpr int32_t kInt4TopK = 8;
constexpr int64_t kInt4Hidden = 2816LL;
constexpr int64_t kInt4Inter = 704LL;

constexpr int32_t kNvfp4NumExperts = 256;
constexpr int32_t kNvfp4TopK = 8;
constexpr int64_t kNvfp4Hidden = 2048LL;
constexpr int64_t kNvfp4Inter = 512LL;

constexpr uint32_t kPromotePoolExperts = 16U;
constexpr size_t kPromoteReservoirPages = 16U;
constexpr size_t kPromoteMappedPages = 6U;

[[nodiscard]] VmmStreamHandle to_vmm_stream(cudaStream_t stream) noexcept {
    return reinterpret_cast<VmmStreamHandle>(stream);
}

std::string format_vmm_error(warp_status_t status, const std::string& detail) {
    return detail.empty() ? std::string(warp_status_name(status)) : detail;
}

template <typename T> T unwrap_vmm(VmmOutcome<T> outcome, const char* context) {
    if (!outcome.ok()) {
        throw std::runtime_error(std::string(context) +
                                 " failed: " + format_vmm_error(outcome.status, outcome.error));
    }
    return std::move(*outcome.value);
}

template <typename T> T unwrap_result(Result<T> outcome, const char* context) {
    if (!outcome.ok()) {
        throw std::runtime_error(std::string(context) + " failed: " + outcome.error);
    }
    return std::move(*outcome.value);
}

class ScopedStreamRegistration {
  public:
    ScopedStreamRegistration(StreamQuiescer& quiescer, cudaStream_t stream)
        : quiescer_(quiescer), stream_(to_vmm_stream(stream)) {
        warp_check(quiescer_.register_stream(stream_), "StreamQuiescer::register_stream");
    }

    ~ScopedStreamRegistration() noexcept { (void)quiescer_.unregister_stream(stream_); }

    ScopedStreamRegistration(const ScopedStreamRegistration&) = delete;
    ScopedStreamRegistration& operator=(const ScopedStreamRegistration&) = delete;
    ScopedStreamRegistration(ScopedStreamRegistration&&) = delete;
    ScopedStreamRegistration& operator=(ScopedStreamRegistration&&) = delete;

  private:
    StreamQuiescer& quiescer_;
    VmmStreamHandle stream_ = nullptr;
};

[[nodiscard]] uint32_t xorshift32(uint32_t& state) noexcept {
    state ^= state << 13U;
    state ^= state >> 17U;
    state ^= state << 5U;
    return state;
}

[[nodiscard]] float rand_pos(uint32_t& state, float lo, float hi) noexcept {
    const float u = static_cast<float>(xorshift32(state) & 0x00FFFFFFU) / 16777216.0F;
    return lo + ((hi - lo) * u);
}

[[nodiscard]] uint16_t f32_to_f16_bits(float x) noexcept {
    const __half h = __float2half_rn(x);
    uint16_t bits = 0U;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

[[nodiscard]] std::vector<double> ms_to_us(const std::vector<double>& ms_samples) {
    std::vector<double> us_samples;
    us_samples.reserve(ms_samples.size());
    for (const double ms : ms_samples) {
        us_samples.push_back(ms * 1000.0);
    }
    return us_samples;
}

[[nodiscard]] std::optional<double> compute_mfu_pct(double flops, double p50_ms,
                                                    double peak_tflops) noexcept {
    if (!std::isfinite(p50_ms) || p50_ms <= 0.0 || !std::isfinite(peak_tflops) ||
        peak_tflops <= 0.0) {
        return std::nullopt;
    }
    const double achieved_tflops = flops / (p50_ms * 1e9);
    return (achieved_tflops / peak_tflops) * 100.0;
}

[[nodiscard]] double moe_layer_flops(int64_t m, const kernels::MoeLayerGeometry& geom) noexcept {
    return 2.0 * static_cast<double>(m) * static_cast<double>(geom.top_k) *
           (3.0 * static_cast<double>(geom.hidden_size) *
            static_cast<double>(geom.intermediate_size));
}

template <typename T>
void upload_vec(const ScopedDeviceMem& dst, const std::vector<T>& src, cudaStream_t stream) {
    const size_t bytes = src.size() * sizeof(T);
    if (bytes > dst.bytes) {
        throw std::runtime_error("device buffer too small for upload_vec");
    }
    if (bytes > 0U) {
        cuda_check(cudaMemcpyAsync(dst.ptr, src.data(), bytes, cudaMemcpyHostToDevice, stream),
                   "cudaMemcpyAsync(H2D)");
        cuda_check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(H2D)");
    }
}

[[nodiscard]] kernels::MoeLayerGeometry make_int4_geom() noexcept {
    return kernels::MoeLayerGeometry{
        .hidden_size = kInt4Hidden,
        .intermediate_size = kInt4Inter,
        .num_experts = kInt4NumExperts,
        .top_k = kInt4TopK,
        .codec = WarpCodec::INT4_SYM_G32,
        .activation = MoeActivation::GeGlu,
        .router_policy = MoeRouterPolicy::PreNormScaledSoftmax,
        .norm_topk_prob = true,
        .router_rms_eps = kDefaultRouterEps,
    };
}

[[nodiscard]] kernels::MoeLayerGeometry make_nvfp4_geom() noexcept {
    return kernels::MoeLayerGeometry{
        .hidden_size = kNvfp4Hidden,
        .intermediate_size = kNvfp4Inter,
        .num_experts = kNvfp4NumExperts,
        .top_k = kNvfp4TopK,
        .codec = WarpCodec::NVFP4_PLANES,
        .activation = MoeActivation::SwiGlu,
        .router_policy = MoeRouterPolicy::SoftmaxTopK,
        .norm_topk_prob = true,
        .router_rms_eps = kDefaultRouterEps,
    };
}

struct RoutingData {
    std::vector<int32_t> indices;
    std::vector<float> weights;
    uint64_t distinct_active_experts = 0ULL;
};

[[nodiscard]] RoutingData make_routing(int64_t m, int32_t num_experts, int32_t top_k, bool zipf,
                                       uint32_t seed) {
    if (num_experts <= 0 || num_experts > kernels::kMoeMaxExperts) {
        throw std::invalid_argument("num_experts out of range for make_routing");
    }
    const auto num_experts_sz = static_cast<size_t>(num_experts);
    uint32_t rng = seed;
    RoutingData out;
    out.indices.resize(static_cast<size_t>(m * top_k));
    out.weights.resize(static_cast<size_t>(m * top_k));

    std::array<double, static_cast<size_t>(kernels::kMoeMaxExperts)> cdf{};
    if (zipf) {
        double total = 0.0;
        for (size_t e = 0U; e < num_experts_sz; ++e) {
            total += 1.0 / std::pow(static_cast<double>(e + 1U), kZipfAlpha);
            cdf[e] = total;
        }
        for (size_t e = 0U; e < num_experts_sz; ++e) {
            cdf[e] /= total;
        }
    }

    std::array<uint8_t, static_cast<size_t>(kernels::kMoeMaxExperts)> used{};
    std::array<uint8_t, static_cast<size_t>(kernels::kMoeMaxExperts)> active{};
    for (int64_t t = 0LL; t < m; ++t) {
        std::fill_n(used.begin(), num_experts_sz, static_cast<uint8_t>(0U));
        float w_sum = 0.0F;
        for (int32_t s = 0; s < top_k; ++s) {
            int32_t picked = 0;
            if (!zipf) {
                picked = static_cast<int32_t>(xorshift32(rng) % static_cast<uint32_t>(num_experts));
            } else {
                const double u = static_cast<double>(xorshift32(rng) & 0x00FFFFFFU) / 16777216.0;
                const auto cdf_end = cdf.begin() + static_cast<ptrdiff_t>(num_experts_sz);
                const auto it = std::lower_bound(cdf.begin(), cdf_end, u);
                picked =
                    static_cast<int32_t>(std::min<ptrdiff_t>(it - cdf.begin(), num_experts - 1));
            }
            while (used[static_cast<size_t>(picked)] != 0U) {
                picked = (picked + 1) % num_experts;
            }
            used[static_cast<size_t>(picked)] = 1U;
            active[static_cast<size_t>(picked)] = 1U;
            const float w = rand_pos(rng, 0.1F, 1.0F);
            const size_t idx =
                (static_cast<size_t>(t) * static_cast<size_t>(top_k)) + static_cast<size_t>(s);
            out.indices[idx] = picked;
            out.weights[idx] = w;
            w_sum += w;
        }
        for (int32_t s = 0; s < top_k; ++s) {
            const size_t idx =
                (static_cast<size_t>(t) * static_cast<size_t>(top_k)) + static_cast<size_t>(s);
            out.weights[idx] /= w_sum;
        }
    }

    out.distinct_active_experts = static_cast<uint64_t>(
        std::count(active.begin(), active.begin() + static_cast<ptrdiff_t>(num_experts_sz),
                   static_cast<uint8_t>(1U)));
    return out;
}

void fill_int4_matrix(uint8_t* codes, uint16_t* scales, int64_t n, int64_t k,
                      const std::array<uint16_t, 64U>& scale_lut, uint32_t& rng) {
    const size_t code_u32_count = (static_cast<size_t>(n) * static_cast<size_t>(k / 2LL)) / 4U;
    auto* codes_u32 = reinterpret_cast<uint32_t*>(codes);
    for (size_t i = 0U; i < code_u32_count; ++i) {
        codes_u32[i] = xorshift32(rng);
    }
    const auto k_groups = static_cast<uint64_t>(k / 32LL);
    for (uint64_t row = 0ULL; row < static_cast<uint64_t>(n); ++row) {
        for (uint64_t g = 0ULL; g < k_groups; ++g) {
            scales[int4_sym_g32_scale_index(row, g, k_groups)] = scale_lut[xorshift32(rng) & 63U];
        }
    }
}

void fill_int4_expert_blob(uint8_t* blob, const MoeExpertBlobLayout& layout,
                           const std::array<uint16_t, 64U>& scale_lut, uint32_t& rng) {
    std::memset(blob, 0, static_cast<size_t>(layout.blob_stride_bytes));
    const auto h = static_cast<int64_t>(layout.hidden_size);
    const auto inter = static_cast<int64_t>(layout.intermediate_size);
    fill_int4_matrix(blob + layout.planes.gate_codes_offset,
                     reinterpret_cast<uint16_t*>(blob + layout.planes.gate_scales_offset), inter, h,
                     scale_lut, rng);
    fill_int4_matrix(blob + layout.planes.up_codes_offset,
                     reinterpret_cast<uint16_t*>(blob + layout.planes.up_scales_offset), inter, h,
                     scale_lut, rng);
    fill_int4_matrix(blob + layout.planes.down_codes_offset,
                     reinterpret_cast<uint16_t*>(blob + layout.planes.down_scales_offset), h, inter,
                     scale_lut, rng);
}

void fill_nvfp4_plane(uint8_t* codes_dst, uint8_t* scales_dst, uint64_t rows, uint64_t cols,
                      uint32_t& rng) {
    const size_t code_u32_count = static_cast<size_t>((rows * (cols / 2ULL)) / 4ULL);
    auto* codes_u32 = reinterpret_cast<uint32_t*>(codes_dst);
    for (size_t i = 0U; i < code_u32_count; ++i) {
        codes_u32[i] = xorshift32(rng);
    }
    const uint64_t scale_bytes = warp_nvfp4_scale_bytes(rows, cols);
    std::memset(scales_dst, kernels::kNvfp4ScalePad, static_cast<size_t>(scale_bytes));
    const uint64_t k_groups = cols / static_cast<uint64_t>(kernels::kNvfp4GroupSize);
    for (uint64_t r = 0ULL; r < rows; ++r) {
        for (uint64_t kg = 0ULL; kg < k_groups; ++kg) {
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

[[nodiscard]] std::vector<float> make_nvfp4_expert_scales(int32_t num_experts, int64_t hidden_size,
                                                          int64_t intermediate_size,
                                                          uint32_t& rng) {
    std::vector<float> scales(static_cast<size_t>(num_experts) * 3U);
    const float h_norm = 1.0F / std::sqrt(static_cast<float>(hidden_size));
    const float i_norm = 1.0F / std::sqrt(static_cast<float>(intermediate_size));
    for (int32_t e = 0; e < num_experts; ++e) {
        scales[static_cast<size_t>((e * 3) + 0)] = rand_pos(rng, 1.5F * h_norm, 3.5F * h_norm);
        scales[static_cast<size_t>((e * 3) + 1)] = rand_pos(rng, 6.0F * h_norm, 14.0F * h_norm);
        scales[static_cast<size_t>((e * 3) + 2)] = rand_pos(rng, 0.4F * i_norm, 1.4F * i_norm);
    }
    return scales;
}

struct MoeBenchEnv {
    const L1TimingEnv& timing;
    const ProberRoofline& roofline;
    const kernels::MoeDispatchCalibration& cal;
    cudaStream_t copy_stream = nullptr;
};

void benchmark_moe_routers(const MoeBenchEnv& env, std::vector<BenchCase>& cases_out) {
    if (!CublasLtSession::shared().available()) {
        throw std::runtime_error("cuBLASLt is unavailable for moe_gpu router benchmarks");
    }

    const ScopedDeviceMem d_lt_ws(kCublasLtWorkspaceBytes);
    CublasLtPipelineState pipeline;
    warp_check(pipeline.init(CublasLtSession::shared(), static_cast<std::byte*>(d_lt_ws.ptr),
                             d_lt_ws.bytes),
               "CublasLtPipelineState::init");
    CublasLtExecutor executor;

    struct RouterCaseSpec {
        const char* id = nullptr;
        int64_t m = 0LL;
    };

    auto run_router_family = [&](const kernels::MoeLayerGeometry& geom,
                                 std::span<const RouterCaseSpec> specs, uint32_t seed_base) {
        const bool is_prenorm = (geom.router_policy == MoeRouterPolicy::PreNormScaledSoftmax);
        constexpr int64_t kMaxRouterM = 512LL;

        const ScopedDeviceMem d_x(static_cast<size_t>(kMaxRouterM * geom.hidden_size) *
                                  sizeof(__nv_bfloat16));
        const ScopedDeviceMem d_proj(static_cast<size_t>(geom.num_experts) *
                                     static_cast<size_t>(geom.hidden_size) * sizeof(__nv_bfloat16));
        const ScopedDeviceMem d_rscale(
            is_prenorm ? (static_cast<size_t>(geom.hidden_size) * sizeof(float)) : 0U);
        const ScopedDeviceMem d_escale(
            is_prenorm ? (static_cast<size_t>(geom.num_experts) * sizeof(float)) : 0U);
        const ScopedDeviceMem d_idx(static_cast<size_t>(kMaxRouterM * geom.top_k) *
                                    sizeof(int32_t));
        const ScopedDeviceMem d_w(static_cast<size_t>(kMaxRouterM * geom.top_k) * sizeof(float));

        const kernels::MoeRouterScratchLayout max_sc =
            kernels::moe_router_scratch_layout(kMaxRouterM, geom, false);
        if (max_sc.total_bytes == 0U) {
            throw std::runtime_error("invalid moe_router_scratch_layout");
        }
        const ScopedDeviceMem d_rscratch(max_sc.total_bytes);

        fill_bf16_device(static_cast<__nv_bfloat16*>(d_x.ptr),
                         static_cast<size_t>(kMaxRouterM * geom.hidden_size), -0.35F, 0.70F,
                         seed_base, env.timing.stream);
        fill_bf16_device(static_cast<__nv_bfloat16*>(d_proj.ptr),
                         static_cast<size_t>(geom.num_experts) *
                             static_cast<size_t>(geom.hidden_size),
                         -0.35F, 0.70F, seed_base + 1U, env.timing.stream);
        if (is_prenorm) {
            fill_f32_device(static_cast<float*>(d_rscale.ptr),
                            static_cast<size_t>(geom.hidden_size), 0.7F, 0.6F, seed_base + 2U,
                            env.timing.stream);
            fill_f32_device(static_cast<float*>(d_escale.ptr),
                            static_cast<size_t>(geom.num_experts), 0.6F, 0.8F, seed_base + 3U,
                            env.timing.stream);
        }
        cuda_check(cudaMemsetAsync(d_rscratch.ptr, 0, d_rscratch.bytes, env.timing.stream),
                   "cudaMemsetAsync(router scratch)");
        cuda_check(cudaStreamSynchronize(env.timing.stream), "cudaStreamSynchronize(router init)");

        const std::array<CublasLtPrepareSpec, 2U> prep_specs{{
            {
                .key = kernels::make_moe_router_cublaslt_key(geom, CublasLtRegime::Decode),
                .weight_sample = static_cast<const std::byte*>(d_proj.ptr),
            },
            {
                .key = kernels::make_moe_router_cublaslt_key(geom, CublasLtRegime::Prefill),
                .weight_sample = static_cast<const std::byte*>(d_proj.ptr),
            },
        }};
        warp_check(executor.prepare(pipeline, prep_specs, env.timing.stream),
                   "CublasLtExecutor::prepare(moe_router)");
        cuda_check(cudaStreamSynchronize(env.timing.stream), "cudaStreamSynchronize(router prep)");

        for (const RouterCaseSpec& spec : specs) {
            const bool is_decode = (spec.m <= 64LL);
            const kernels::MoeRouterForwardParams params{
                .x_bf16 = static_cast<const __nv_bfloat16*>(d_x.ptr),
                .router_proj_bf16 = static_cast<const __nv_bfloat16*>(d_proj.ptr),
                .router_scale_opt = is_prenorm ? d_rscale.ptr : nullptr,
                .router_scale_dtype = kernels::MoeScaleDtype::F32,
                .per_expert_scale_opt = is_prenorm ? d_escale.ptr : nullptr,
                .per_expert_scale_dtype = kernels::MoeScaleDtype::F32,
                .topk_indices_out = static_cast<int32_t*>(d_idx.ptr),
                .topk_weights_out = static_cast<float*>(d_w.ptr),
                .m = spec.m,
                .geom = geom,
                .cublaslt_regime = is_decode ? CublasLtRegime::Decode : CublasLtRegime::Prefill,
                .logits_dtype = CublasLtOutputDtype::BF16,
                .scratch = d_rscratch.ptr,
                .scratch_bytes = d_rscratch.bytes,
            };

            CaseTelemetry telemetry;
            const std::vector<double> ms_samples = measure_timed_case(
                env.timing, is_decode,
                [&]() {
                    const PdlScope pdl_scope;
                    warp_check(
                        kernels::moe_router_forward(executor, pipeline, params, env.timing.stream),
                        "moe_router_forward");
                },
                telemetry);

            const BenchStats ms_stats = compute_stats(ms_samples);
            const BenchStats us_stats = compute_stats(ms_to_us(ms_samples));

            std::optional<double> mbu_pct;
            std::optional<double> mfu_pct;
            if (is_decode) {
                const uint64_t weight_bytes =
                    (static_cast<uint64_t>(geom.num_experts) *
                     static_cast<uint64_t>(geom.hidden_size) * sizeof(__nv_bfloat16)) +
                    (is_prenorm ? ((static_cast<uint64_t>(geom.hidden_size) +
                                    static_cast<uint64_t>(geom.num_experts)) *
                                   sizeof(float))
                                : 0ULL);
                const uint64_t io_bytes =
                    (static_cast<uint64_t>(spec.m) * static_cast<uint64_t>(geom.hidden_size) *
                     sizeof(__nv_bfloat16)) +
                    (static_cast<uint64_t>(spec.m) * static_cast<uint64_t>(geom.top_k) *
                     (sizeof(int32_t) + sizeof(float)));
                mbu_pct = compute_bw_mbu_pct(weight_bytes + io_bytes, ms_stats.p50, env.roofline);
            } else {
                const double flops = 2.0 * static_cast<double>(spec.m) *
                                     static_cast<double>(geom.num_experts) *
                                     static_cast<double>(geom.hidden_size);
                mfu_pct = compute_mfu_pct(flops, ms_stats.p50, env.roofline.bf16_tflops);
            }

            cases_out.push_back(make_l1_bench_case("moe_gpu", spec.id, "moe_router_latency", "us",
                                                   "lower_is_better", us_stats, telemetry, mbu_pct,
                                                   mfu_pct));
        }
    };

    const std::array<RouterCaseSpec, 3U> prenorm_specs{{
        {"moe_router_prenorm_e128_h2816_m1", 1LL},
        {"moe_router_prenorm_e128_h2816_m8", 8LL},
        {"moe_router_prenorm_e128_h2816_m512", 512LL},
    }};
    const std::array<RouterCaseSpec, 2U> softmax_specs{{
        {"moe_router_softmax_e256_h2048_m1", 1LL},
        {"moe_router_softmax_e256_h2048_m512", 512LL},
    }};

    run_router_family(make_int4_geom(), prenorm_specs, 14101U);
    run_router_family(make_nvfp4_geom(), softmax_specs, 14201U);
}

void benchmark_moe_int4(const MoeBenchEnv& env, std::vector<BenchCase>& cases_out) {
    const kernels::MoeLayerGeometry geom = make_int4_geom();
    const MoeExpertBlobLayout blob_layout =
        unwrap_result(compute_moe_blob_layout(MoeBlobLayoutSpec{
                          .codec = geom.codec,
                          .activation = geom.activation,
                          .router_policy = geom.router_policy,
                          .num_layers = 1U,
                          .num_experts = static_cast<uint32_t>(geom.num_experts),
                          .top_k = static_cast<uint32_t>(geom.top_k),
                          .hidden_size = static_cast<uint32_t>(geom.hidden_size),
                          .intermediate_size = static_cast<uint32_t>(geom.intermediate_size),
                          .norm_topk_prob = geom.norm_topk_prob,
                      }),
                      "compute_moe_blob_layout(int4)");

    std::array<uint16_t, 64U> scale_lut{};
    uint32_t rng = 0x14A00001U;
    for (uint16_t& entry : scale_lut) {
        entry = f32_to_f16_bits(rand_pos(rng, 0.0012F, 0.0055F));
    }

    std::vector<uint8_t> h_blobs(static_cast<size_t>(blob_layout.total_experts_bytes));
    for (int32_t e = 0; e < geom.num_experts; ++e) {
        fill_int4_expert_blob(h_blobs.data() +
                                  (static_cast<size_t>(e) * blob_layout.blob_stride_bytes),
                              blob_layout, scale_lut, rng);
    }

    const ScopedDeviceMem d_blobs(h_blobs.size());
    upload_vec(d_blobs, h_blobs, env.timing.stream);
    h_blobs.clear();
    h_blobs.shrink_to_fit();

    const kernels::MoeInt4ExpertWeights w_desc =
        kernels::make_moe_int4_expert_weights(blob_layout, d_blobs.ptr);
    const ScopedDeviceMem d_tma(kernels::moe_int4_tma_table_bytes(geom.num_experts));
    warp_check(kernels::moe_int4_encode_tma_table_slots(
                   w_desc, geom.num_experts, geom.hidden_size, geom.intermediate_size,
                   static_cast<kernels::MoeInt4SlotTmaDescs*>(d_tma.ptr), env.timing.stream),
               "moe_int4_encode_tma_table_slots");

    struct DispatchCaseSpec {
        const char* id = nullptr;
        const char* metric = nullptr;
        int64_t m = 0LL;
        bool zipf = false;
        kernels::MoeDispatchMode expected_mode = kernels::MoeDispatchMode::TileOnly;
        uint32_t seed = 0U;
    };

    const std::array<DispatchCaseSpec, 7U> specs{{
        {"moe_int4_e128_i704_h2816_decode_m1", "moe_decode_latency", 1LL, false,
         kernels::MoeDispatchMode::TileOnly, 0x14B10001U},
        {"moe_int4_e128_i704_h2816_decode_m4", "moe_decode_latency", 4LL, false,
         kernels::MoeDispatchMode::TileOnly, 0x14B10004U},
        {"moe_int4_e128_i704_h2816_decode_m8", "moe_decode_latency", 8LL, false,
         kernels::MoeDispatchMode::TileOnly, 0x14B10008U},
        {"moe_int4_e128_i704_h2816_hybrid_zipf_m128", "moe_hybrid_latency", 128LL, true,
         kernels::MoeDispatchMode::HybridSplit, 0x14B10128U},
        {"moe_int4_e128_i704_h2816_prefill_unif_m256", "moe_prefill_latency", 256LL, false,
         kernels::MoeDispatchMode::GroupedOnly, 0x14B10256U},
        {"moe_int4_e128_i704_h2816_prefill_unif_m512", "moe_prefill_latency", 512LL, false,
         kernels::MoeDispatchMode::GroupedOnly, 0x14B10512U},
        {"moe_int4_e128_i704_h2816_prefill_zipf_m512", "moe_prefill_latency", 512LL, true,
         kernels::MoeDispatchMode::GroupedOnly, 0x14B11512U},
    }};

    int64_t max_m = 0LL;
    size_t max_scratch_bytes = 0U;
    for (const DispatchCaseSpec& spec : specs) {
        if (kernels::select_moe_dispatch_mode(spec.m, geom, env.cal) != spec.expected_mode) {
            throw std::runtime_error(std::string("unexpected INT4 dispatch mode for ") + spec.id);
        }
        const kernels::MoeInt4DispatchScratchLayout lay =
            kernels::moe_int4_dispatch_scratch_layout(spec.m, geom, env.cal);
        if (lay.total_bytes == 0U) {
            throw std::runtime_error("invalid moe_int4_dispatch_scratch_layout");
        }
        max_m = std::max(max_m, spec.m);
        max_scratch_bytes = std::max(max_scratch_bytes, lay.total_bytes);
    }

    const ScopedDeviceMem d_x(static_cast<size_t>(max_m * geom.hidden_size) *
                              sizeof(__nv_bfloat16));
    const ScopedDeviceMem d_out(static_cast<size_t>(max_m * geom.hidden_size) *
                                sizeof(__nv_bfloat16));
    const ScopedDeviceMem d_idx(static_cast<size_t>(max_m * geom.top_k) * sizeof(int32_t));
    const ScopedDeviceMem d_w(static_cast<size_t>(max_m * geom.top_k) * sizeof(float));
    const ScopedDeviceMem d_scratch(max_scratch_bytes);

    fill_bf16_device(static_cast<__nv_bfloat16*>(d_x.ptr),
                     static_cast<size_t>(max_m * geom.hidden_size), -0.35F, 0.70F, 14301U,
                     env.timing.stream);
    cuda_check(cudaMemsetAsync(d_out.ptr, 0, d_out.bytes, env.timing.stream),
               "cudaMemsetAsync(int4 out)");
    cuda_check(cudaMemsetAsync(d_scratch.ptr, 0, d_scratch.bytes, env.timing.stream),
               "cudaMemsetAsync(int4 scratch)");
    cuda_check(cudaStreamSynchronize(env.timing.stream), "cudaStreamSynchronize(int4 init)");

    for (const DispatchCaseSpec& spec : specs) {
        const RoutingData rt =
            make_routing(spec.m, geom.num_experts, geom.top_k, spec.zipf, spec.seed);
        upload_vec(d_idx, rt.indices, env.timing.stream);
        upload_vec(d_w, rt.weights, env.timing.stream);

        const kernels::MoeInt4DispatchParams params{
            .x_bf16 = static_cast<const __nv_bfloat16*>(d_x.ptr),
            .topk_indices = static_cast<const int32_t*>(d_idx.ptr),
            .topk_weights = static_cast<const float*>(d_w.ptr),
            .weights = w_desc,
            .d_tma_table = static_cast<const kernels::MoeInt4SlotTmaDescs*>(d_tma.ptr),
            .tma_indexed_by_expert = false,
            .m = spec.m,
            .geom = geom,
            .cal = env.cal,
            .scratch = d_scratch.ptr,
            .scratch_bytes = d_scratch.bytes,
        };

        CaseTelemetry telemetry;
        const std::vector<double> ms_samples = measure_timed_case(
            env.timing, true,
            [&]() {
                const PdlScope pdl_scope;
                warp_check(kernels::moe_int4_dispatch_layer_bf16(
                               params, static_cast<__nv_bfloat16*>(d_out.ptr), env.timing.stream),
                           "moe_int4_dispatch_layer_bf16");
            },
            telemetry);

        const BenchStats ms_stats = compute_stats(ms_samples);
        const BenchStats us_stats = compute_stats(ms_to_us(ms_samples));

        std::optional<double> mbu_pct;
        std::optional<double> mfu_pct;
        if (spec.expected_mode == kernels::MoeDispatchMode::TileOnly) {
            const uint64_t active_bytes =
                (rt.distinct_active_experts * blob_layout.blob_stride_bytes) +
                (static_cast<uint64_t>(spec.m) * static_cast<uint64_t>(geom.hidden_size) *
                 sizeof(__nv_bfloat16) * 2ULL);
            mbu_pct = compute_bw_mbu_pct(active_bytes, ms_stats.p50, env.roofline);
        } else {
            mfu_pct = compute_mfu_pct(moe_layer_flops(spec.m, geom), ms_stats.p50,
                                      env.roofline.int8_tops);
        }

        cases_out.push_back(make_l1_bench_case("moe_gpu", spec.id, spec.metric, "us",
                                               "lower_is_better", us_stats, telemetry, mbu_pct,
                                               mfu_pct));
    }
}

void benchmark_moe_nvfp4(const MoeBenchEnv& env, std::vector<BenchCase>& cases_out) {
    const kernels::MoeLayerGeometry geom = make_nvfp4_geom();
    const MoeExpertBlobLayout blob_layout =
        unwrap_result(compute_moe_blob_layout(MoeBlobLayoutSpec{
                          .codec = geom.codec,
                          .activation = geom.activation,
                          .router_policy = geom.router_policy,
                          .num_layers = 1U,
                          .num_experts = static_cast<uint32_t>(geom.num_experts),
                          .top_k = static_cast<uint32_t>(geom.top_k),
                          .hidden_size = static_cast<uint32_t>(geom.hidden_size),
                          .intermediate_size = static_cast<uint32_t>(geom.intermediate_size),
                          .norm_topk_prob = geom.norm_topk_prob,
                      }),
                      "compute_moe_blob_layout(nvfp4)");

    uint32_t rng = 0x14C00001U;
    std::vector<uint8_t> h_blobs(static_cast<size_t>(blob_layout.total_experts_bytes));
    for (int32_t e = 0; e < geom.num_experts; ++e) {
        fill_nvfp4_expert_blob(h_blobs.data() +
                                   (static_cast<size_t>(e) * blob_layout.blob_stride_bytes),
                               blob_layout, rng);
    }
    const std::vector<float> h_scales =
        make_nvfp4_expert_scales(geom.num_experts, geom.hidden_size, geom.intermediate_size, rng);

    const ScopedDeviceMem d_blobs(h_blobs.size());
    upload_vec(d_blobs, h_blobs, env.timing.stream);
    h_blobs.clear();
    h_blobs.shrink_to_fit();

    const ScopedDeviceMem d_scales(h_scales.size() * sizeof(float));
    upload_vec(d_scales, h_scales, env.timing.stream);

    const kernels::MoeNvfp4ExpertTable expert_table =
        kernels::make_moe_nvfp4_expert_table(blob_layout, static_cast<const uint8_t*>(d_blobs.ptr),
                                             nullptr, static_cast<const float*>(d_scales.ptr));

    struct DispatchCaseSpec {
        const char* id = nullptr;
        const char* metric = nullptr;
        int64_t m = 0LL;
        bool zipf = false;
        kernels::MoeDispatchMode expected_mode = kernels::MoeDispatchMode::TileOnly;
        uint32_t seed = 0U;
    };

    const std::array<DispatchCaseSpec, 6U> specs{{
        {"moe_nvfp4_e256_i512_h2048_decode_m1", "moe_decode_latency", 1LL, false,
         kernels::MoeDispatchMode::TileOnly, 0x14D10001U},
        {"moe_nvfp4_e256_i512_h2048_decode_m4", "moe_decode_latency", 4LL, false,
         kernels::MoeDispatchMode::TileOnly, 0x14D10004U},
        {"moe_nvfp4_e256_i512_h2048_decode_m8", "moe_decode_latency", 8LL, false,
         kernels::MoeDispatchMode::TileOnly, 0x14D10008U},
        {"moe_nvfp4_e256_i512_h2048_hybrid_zipf_m256", "moe_hybrid_latency", 256LL, true,
         kernels::MoeDispatchMode::HybridSplit, 0x14D10256U},
        {"moe_nvfp4_e256_i512_h2048_prefill_unif_m512", "moe_prefill_latency", 512LL, false,
         kernels::MoeDispatchMode::GroupedOnly, 0x14D10512U},
        {"moe_nvfp4_e256_i512_h2048_prefill_zipf_m512", "moe_prefill_latency", 512LL, true,
         kernels::MoeDispatchMode::GroupedOnly, 0x14D11512U},
    }};

    int64_t max_m = 0LL;
    size_t max_scratch_bytes = 0U;
    for (const DispatchCaseSpec& spec : specs) {
        if (kernels::select_moe_dispatch_mode(spec.m, geom, env.cal) != spec.expected_mode) {
            throw std::runtime_error(std::string("unexpected NVFP4 dispatch mode for ") + spec.id);
        }
        const kernels::MoeNvfp4DispatchScratchLayout lay =
            kernels::moe_nvfp4_dispatch_scratch_layout(spec.m, geom, env.cal,
                                                       kNvfp4FixedMidGlobalScale);
        if (lay.total_bytes == 0U) {
            throw std::runtime_error("invalid moe_nvfp4_dispatch_scratch_layout");
        }
        max_m = std::max(max_m, spec.m);
        max_scratch_bytes = std::max(max_scratch_bytes, lay.total_bytes);
    }

    const ScopedDeviceMem d_x(static_cast<size_t>(max_m * geom.hidden_size) *
                              sizeof(__nv_bfloat16));
    const ScopedDeviceMem d_out(static_cast<size_t>(max_m * geom.hidden_size) *
                                sizeof(__nv_bfloat16));
    const ScopedDeviceMem d_idx(static_cast<size_t>(max_m * geom.top_k) * sizeof(int32_t));
    const ScopedDeviceMem d_w(static_cast<size_t>(max_m * geom.top_k) * sizeof(float));
    const ScopedDeviceMem d_scratch(max_scratch_bytes);

    fill_bf16_device(static_cast<__nv_bfloat16*>(d_x.ptr),
                     static_cast<size_t>(max_m * geom.hidden_size), -0.35F, 0.70F, 14401U,
                     env.timing.stream);
    cuda_check(cudaMemsetAsync(d_out.ptr, 0, d_out.bytes, env.timing.stream),
               "cudaMemsetAsync(nvfp4 out)");
    cuda_check(cudaMemsetAsync(d_scratch.ptr, 0, d_scratch.bytes, env.timing.stream),
               "cudaMemsetAsync(nvfp4 scratch)");
    cuda_check(cudaStreamSynchronize(env.timing.stream), "cudaStreamSynchronize(nvfp4 init)");

    for (const DispatchCaseSpec& spec : specs) {
        const RoutingData rt =
            make_routing(spec.m, geom.num_experts, geom.top_k, spec.zipf, spec.seed);
        upload_vec(d_idx, rt.indices, env.timing.stream);
        upload_vec(d_w, rt.weights, env.timing.stream);

        const kernels::MoeNvfp4DispatchParams params{
            .x_bf16 = static_cast<const __nv_bfloat16*>(d_x.ptr),
            .topk_indices = static_cast<const int32_t*>(d_idx.ptr),
            .topk_weights = static_cast<const float*>(d_w.ptr),
            .experts = expert_table,
            .m = spec.m,
            .geom = geom,
            .cal = env.cal,
            .scratch = d_scratch.ptr,
            .scratch_bytes = d_scratch.bytes,
            .fixed_mid_global_scale = kNvfp4FixedMidGlobalScale,
        };

        CaseTelemetry telemetry;
        const std::vector<double> ms_samples = measure_timed_case(
            env.timing, true,
            [&]() {
                const PdlScope pdl_scope;
                warp_check(kernels::moe_nvfp4_dispatch_layer_bf16(
                               params, static_cast<__nv_bfloat16*>(d_out.ptr), env.timing.stream),
                           "moe_nvfp4_dispatch_layer_bf16");
            },
            telemetry);

        const BenchStats ms_stats = compute_stats(ms_samples);
        const BenchStats us_stats = compute_stats(ms_to_us(ms_samples));

        std::optional<double> mbu_pct;
        std::optional<double> mfu_pct;
        if (spec.expected_mode == kernels::MoeDispatchMode::TileOnly) {
            const uint64_t active_bytes =
                (rt.distinct_active_experts * blob_layout.blob_stride_bytes) +
                (static_cast<uint64_t>(spec.m) * static_cast<uint64_t>(geom.hidden_size) *
                 sizeof(__nv_bfloat16) * 2ULL);
            mbu_pct = compute_bw_mbu_pct(active_bytes, ms_stats.p50, env.roofline);
        } else {
            mfu_pct = compute_mfu_pct(moe_layer_flops(spec.m, geom), ms_stats.p50,
                                      env.roofline.nvfp4_tflops);
        }

        cases_out.push_back(make_l1_bench_case("moe_gpu", spec.id, spec.metric, "us",
                                               "lower_is_better", us_stats, telemetry, mbu_pct,
                                               mfu_pct));
    }
}

void benchmark_moe_vmm_promote(const MoeBenchEnv& env, int device_index,
                               std::vector<BenchCase>& cases_out) {
    const VmmDriverOps vmm_ops =
        unwrap_vmm(make_cuda_vmm_driver_ops(device_index), "make_cuda_vmm_driver_ops");

    const std::unique_ptr<PhysicalPageReservoir> reservoir =
        unwrap_vmm(PhysicalPageReservoir::create(
                       vmm_ops,
                       PhysicalPageReservoirConfig{
                           .max_pages = kPromoteReservoirPages,
                           .desktop_reserve_bytes = env.timing.ctx.probe_res.desktop_reserve_bytes,
                           .pinned_mmu_vram_bytes_provider = {},
                           .init_stream = to_vmm_stream(env.timing.stream),
                       }),
                   "PhysicalPageReservoir::create(moe promote)");

    StreamQuiescer quiescer(vmm_ops);
    const ScopedStreamRegistration compute_reg(quiescer, env.timing.stream);
    const ScopedStreamRegistration copy_reg(quiescer, env.copy_stream);

    PinnedHostMemory& pinned_mgr =
        PinnedHostMemory::global(env.timing.ctx.probe_res.max_pinned_ram_budget_bytes);

    auto run_promote_case = [&](const char* case_id, const kernels::MoeLayerGeometry& geom) {
        const MoeExpertBlobLayout blob_layout =
            unwrap_result(compute_moe_blob_layout(MoeBlobLayoutSpec{
                              .codec = geom.codec,
                              .activation = geom.activation,
                              .router_policy = geom.router_policy,
                              .num_layers = 1U,
                              .num_experts = kPromotePoolExperts,
                              .top_k = static_cast<uint32_t>(geom.top_k),
                              .hidden_size = static_cast<uint32_t>(geom.hidden_size),
                              .intermediate_size = static_cast<uint32_t>(geom.intermediate_size),
                              .norm_topk_prob = geom.norm_topk_prob,
                          }),
                          "compute_moe_blob_layout(promote)");

        pinned_mgr.reset_peak();
        PinnedWarpArena pinned =
            unwrap_result(PinnedWarpArena::allocate_unregistered(
                              static_cast<size_t>(blob_layout.total_experts_bytes), pinned_mgr),
                          "PinnedWarpArena::allocate_unregistered");
        std::memset(pinned.data(), 0x5A, pinned.size());
        (void)unwrap_result(pinned.register_with_cuda(HostRegisterMode::Portable),
                            "PinnedWarpArena::register_with_cuda");
        const double pinned_peak_mib =
            static_cast<double>(pinned_mgr.peak_pinned_bytes()) / kBytesPerMib;

        const ScopedDeviceMem d_slot(static_cast<size_t>(kPromotePoolExperts) * sizeof(int32_t));
        MoeArenaConfig moe_cfg{};
        moe_cfg.num_layers = 1U;
        moe_cfg.num_experts = kPromotePoolExperts;
        moe_cfg.blob_stride_bytes = blob_layout.blob_stride_bytes;
        moe_cfg.backing_mode = MoeBackingMode::HybridPinned;
        moe_cfg.host_experts_base = pinned.data();
        moe_cfg.host_experts_bytes = pinned.size();
        moe_cfg.d_expert_slot_va =
            static_cast<VmmDevicePtr>(reinterpret_cast<uintptr_t>(d_slot.ptr));
        moe_cfg.max_pages = kPromoteMappedPages;
        moe_cfg.default_compute_stream = to_vmm_stream(env.timing.stream);
        moe_cfg.transfer_ops = make_cuda_moe_transfer_ops();

        const std::unique_ptr<MoeArena> arena =
            unwrap_vmm(MoeArena::create(*reservoir, quiescer, moe_cfg), "MoeArena::create");
        warp_check(arena->seed_from_profile({}, kPromoteMappedPages, to_vmm_stream(env.copy_stream),
                                            to_vmm_stream(env.timing.stream)),
                   "MoeArena::seed_from_profile");

        const size_t slot_cap = arena->stats().slot_capacity;
        if (slot_cap == 0U) {
            throw std::runtime_error("MoeArena has zero mapped slots for promote benchmark");
        }
        const MoeTransferOps& xfer = arena->config().transfer_ops;
        const auto copy_bytes = static_cast<size_t>(blob_layout.blob_stride_bytes);

        BenchSampleWindow window(env.timing.ctx);
        for (int i = 0; i < env.timing.warmup; ++i) {
            const uint32_t expert_idx = static_cast<uint32_t>(i) % kPromotePoolExperts;
            const size_t slot_idx = static_cast<size_t>(i) % slot_cap;
            warp_check(xfer.copy_h2d_async(xfer.ctx, arena->slot_va(slot_idx),
                                           arena->host_expert_ptr(0U, expert_idx), copy_bytes,
                                           to_vmm_stream(env.copy_stream)),
                       "MoeTransferOps::copy_h2d_async(warmup)");
        }
        cuda_check(cudaStreamSynchronize(env.copy_stream), "cudaStreamSynchronize(promote warmup)");

        std::vector<double> gbs_samples;
        gbs_samples.reserve(static_cast<size_t>(env.timing.iters));
        for (int i = 0; i < env.timing.iters; ++i) {
            const uint32_t expert_idx = static_cast<uint32_t>(i) % kPromotePoolExperts;
            const size_t slot_idx = static_cast<size_t>(i) % slot_cap;
            cuda_check(cudaEventRecord(env.timing.start_event, env.copy_stream),
                       "cudaEventRecord(promote start)");
            warp_check(xfer.copy_h2d_async(xfer.ctx, arena->slot_va(slot_idx),
                                           arena->host_expert_ptr(0U, expert_idx), copy_bytes,
                                           to_vmm_stream(env.copy_stream)),
                       "MoeTransferOps::copy_h2d_async");
            cuda_check(cudaEventRecord(env.timing.stop_event, env.copy_stream),
                       "cudaEventRecord(promote stop)");
            cuda_check(cudaEventSynchronize(env.timing.stop_event),
                       "cudaEventSynchronize(promote stop)");

            float elapsed_ms = 0.0F;
            cuda_check(
                cudaEventElapsedTime(&elapsed_ms, env.timing.start_event, env.timing.stop_event),
                "cudaEventElapsedTime(promote)");
            if (elapsed_ms <= 0.0F) {
                throw std::runtime_error("non-positive elapsed time during MoeArena H2D promote");
            }
            const double gb_s = static_cast<double>(blob_layout.blob_stride_bytes) /
                                (static_cast<double>(elapsed_ms) * 1e6);
            gbs_samples.push_back(gb_s);
            if (i == 0 || (i + 1) == env.timing.iters) {
                window.sample_peak();
            }
        }

        const CaseTelemetry telemetry = window.finish();
        BenchCase bench_case =
            make_l1_bench_case("moe_gpu", case_id, "moe_vmm_promote_bw", "GB/s", "higher_is_better",
                               compute_stats(gbs_samples), telemetry);
        bench_case.pinned_ram_peak_mib = pinned_peak_mib;
        cases_out.push_back(std::move(bench_case));
    };

    run_promote_case("moe_vmm_promote_pinned_int4_3mib", make_int4_geom());
    warp_check(reservoir->trim_free_pool(0U), "trim_free_pool(moe promote int4)");

    run_promote_case("moe_vmm_promote_pinned_nvfp4_1p7mib", make_nvfp4_geom());
    warp_check(reservoir->trim_free_pool(0U), "trim_free_pool(moe promote nvfp4)");
}

} // namespace

BenchResult run_moe_gpu_bench(const MoeGpuBenchOptions& options) {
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
    result.cases.reserve(kExpectedMoeGpuCases);

    warp_check(kernels::moe_int4_dispatch_prepare(64LL), "moe_int4_dispatch_prepare");
    warp_check(kernels::moe_nvfp4_dispatch_prepare(), "moe_nvfp4_dispatch_prepare");

    const ScopedCudaStream compute_stream;
    const ScopedCudaStream copy_stream;
    const ScopedCudaEvent start_event;
    const ScopedCudaEvent stop_event;
    L2Flush l2_flush(ctx.probe_res.l2_cache_bytes);

    const L1TimingEnv timing_env{
        .ctx = ctx,
        .l2_flush = l2_flush,
        .stream = compute_stream.stream,
        .start_event = start_event.event,
        .stop_event = stop_event.event,
        .warmup = options.warmup,
        .iters = options.iters,
    };
    const ProberRoofline roofline = result.prober_roofline.value_or(ProberRoofline{});
    const kernels::MoeDispatchCalibration cal =
        kernels::default_moe_dispatch_calibration(static_cast<int>(ctx.probe_res.sm_count));
    const MoeBenchEnv env{
        .timing = timing_env,
        .roofline = roofline,
        .cal = cal,
        .copy_stream = copy_stream.stream,
    };

    benchmark_moe_routers(env, result.cases);
    benchmark_moe_int4(env, result.cases);
    benchmark_moe_nvfp4(env, result.cases);
    benchmark_moe_vmm_promote(env, options.device_index, result.cases);

    finalize_result_telemetry(result);
    return result;
}

} // namespace warp
