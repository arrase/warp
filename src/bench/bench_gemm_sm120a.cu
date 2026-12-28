#include "bench.hpp"
#include "bench_gpu_common.cuh"
#include "l2_flush.hpp"
#include "warp/cublaslt.hpp"
#include "warp/cublaslt_executor.hpp"
#include "warp/kernels/elementwise.hpp"
#include "warp/kernels/nvfp4_epilogue.hpp"
#include "warp/kernels/nvfp4_gemm.hpp"
#include "warp/kernels/quantize.hpp"
#include "warp/warp_format.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace warp {
namespace {

using bench_detail::capture_pdl_graph;
using bench_detail::CaseTelemetry;
using bench_detail::compute_bw_mbu_pct;
using bench_detail::cuda_check;
using bench_detail::fill_bf16_device;
using bench_detail::finalize_result_telemetry;
using bench_detail::GpuBenchContext;
using bench_detail::L1TimingEnv;
using bench_detail::make_l1_bench_case;
using bench_detail::make_paired_speedup_case;
using bench_detail::make_ref_speedup_case;
using bench_detail::measure_interleaved_ab;
using bench_detail::measure_timed_case;
using bench_detail::open_bench_warp;
using bench_detail::OpenedBenchWarp;
using bench_detail::ScopedCudaEvent;
using bench_detail::ScopedCudaGraphExec;
using bench_detail::ScopedCudaStream;
using bench_detail::ScopedDeviceMem;
using bench_detail::validate_l1_gemm_options;
using bench_detail::warp_check;

constexpr std::string_view kSuiteName = "gemm_sm120a";
constexpr uint64_t kL2FlushTokenThreshold = 64ULL;
constexpr int64_t kWindowPrepareMaxM = 64LL;
constexpr float kRmsNormEps = 1.0e-6F;
constexpr float kRmsNormWeightOffset = 1.0F;
constexpr float kFallbackPositiveScale = 0.005F;

constexpr std::array<uint64_t, 8> kDefaultNvfp4MValues{
    1ULL, 4ULL, 8ULL, 16ULL, 32ULL, 64ULL, 512ULL, 4096ULL,
};
constexpr std::array<uint64_t, 7> kDefaultFp8MValues{
    1ULL, 8ULL, 16ULL, 32ULL, 64ULL, 512ULL, 4096ULL,
};
constexpr std::array<uint64_t, 3> kDefaultGateBMValues{64ULL, 512ULL, 4096ULL};
constexpr std::array<uint64_t, 3> kDefaultGateDMValues{1ULL, 64ULL, 4096ULL};
constexpr std::array<uint64_t, 2> kDefaultPdlGraphMValues{64ULL, 512ULL};
constexpr std::array<uint64_t, 3> kDefaultReadoutMValues{1ULL, 8ULL, 64ULL};

struct Nvfp4DeviceWeight {
    ScopedDeviceMem codes;
    ScopedDeviceMem scales;
    float global_scale = 0.0F;
    uint64_t n = 0ULL;
    uint64_t k = 0ULL;
};

struct Fp8DeviceWeight {
    ScopedDeviceMem codes;
    ScopedDeviceMem scale_dev;
    float global_scale = 0.0F;
    uint64_t n = 0ULL;
    uint64_t k = 0ULL;
};

struct Bf16DeviceWeight {
    ScopedDeviceMem data;
    uint64_t n = 0ULL;
    uint64_t k = 0ULL;
};

struct MlpTensorPair {
    const WarpTensorDesc* gate_up = nullptr;
    const WarpTensorDesc* gate = nullptr;
    const WarpTensorDesc* up = nullptr;
    const WarpTensorDesc* down = nullptr;
    uint64_t ffn_dim = 0ULL;
    uint64_t k_dim = 0ULL;

    [[nodiscard]] bool valid() const noexcept {
        return down != nullptr && (gate_up != nullptr || gate != nullptr) && ffn_dim > 0ULL &&
               k_dim > 0ULL &&
               (ffn_dim % static_cast<uint64_t>(kernels::kNvfp4GemmRowAlign)) == 0ULL &&
               (k_dim % static_cast<uint64_t>(kernels::kNvfp4GemmKAlign)) == 0ULL;
    }
};

struct Sm120aBenchEnv {
    const GpuBenchContext& ctx;
    const ProberRoofline& roofline;
    const kernels::Nvfp4GemmCalibration& nvfp4_cal;
    const kernels::Fp8GemmCalibration& fp8_cal;
    const StringMap<double>& ref_p50;
    L1TimingEnv timing;
    CublasLtPipelineState& pipeline;
    CublasLtExecutor& executor;
    const float* beta_zero_dev = nullptr;
};

struct Nvfp4ActSlicePtrs {
    uint8_t* codes = nullptr;
    uint8_t* scales = nullptr;
    void* amax_scratch = nullptr;
    float* global_scale = nullptr;
    float* alpha = nullptr;
};

[[nodiscard]] Nvfp4ActSlicePtrs slice_nvfp4_act_scratch(void* base,
                                                        const kernels::Nvfp4ActScratchLayout& lo) {
    auto* bytes = static_cast<std::byte*>(base);
    return Nvfp4ActSlicePtrs{
        .codes = reinterpret_cast<uint8_t*>(bytes + lo.codes_offset),
        .scales = reinterpret_cast<uint8_t*>(bytes + lo.scales_offset),
        .amax_scratch = bytes + lo.amax_scratch_offset,
        .global_scale = reinterpret_cast<float*>(bytes + lo.global_scale_offset),
        .alpha = reinterpret_cast<float*>(bytes + lo.alpha_offset),
    };
}

[[nodiscard]] BenchCase make_bench_case(std::string id, std::string metric, std::string unit,
                                        std::string direction, const BenchStats& stats,
                                        const CaseTelemetry& telemetry,
                                        std::optional<double> mbu_pct = std::nullopt,
                                        std::optional<double> mfu_pct = std::nullopt) {
    return make_l1_bench_case(kSuiteName, std::move(id), std::move(metric), std::move(unit),
                              std::move(direction), stats, telemetry, mbu_pct, mfu_pct);
}

[[nodiscard]] std::optional<double> compute_mfu_pct(double flops, double p50_ms,
                                                    double ceiling_tflops) noexcept {
    if (p50_ms <= 0.0 || ceiling_tflops <= 0.0) {
        return std::nullopt;
    }
    return ((flops / (p50_ms * 1e9)) / ceiling_tflops) * 100.0;
}

[[nodiscard]] uint64_t max_in_span(std::span<const uint64_t> values) noexcept {
    uint64_t out = 0ULL;
    for (const uint64_t v : values) {
        out = std::max(out, v);
    }
    return out;
}

[[nodiscard]] std::vector<uint64_t> select_prefill_m_subset(std::span<const uint64_t> custom_m,
                                                            std::span<const uint64_t> defaults) {
    if (custom_m.empty()) {
        return std::vector<uint64_t>(defaults.begin(), defaults.end());
    }
    std::vector<uint64_t> filtered;
    for (const uint64_t m : custom_m) {
        if (m >= 16ULL) {
            filtered.push_back(m);
        }
    }
    if (filtered.empty()) {
        filtered.push_back(custom_m.back());
    }
    return filtered;
}

[[nodiscard]] ScopedDeviceMem read_warp_range_to_gpu(const WarpFile& file,
                                                     std::string_view section_name, uint64_t offset,
                                                     uint64_t size, const char* label) {
    const SectionEntry* section = file.find_section(section_name);
    if (section == nullptr) {
        throw std::runtime_error("missing .warp section '" + std::string(section_name) + "'");
    }
    std::vector<std::byte> host(static_cast<size_t>(size));
    const auto rd = file.read_range_into(section->offset + offset, size, host.data(), 1U,
                                         WarpReadMode::BufferedOnly);
    if (!rd.ok()) {
        throw std::runtime_error(std::string("failed to read ") + label + ": " + rd.error);
    }
    ScopedDeviceMem dev(host.size());
    cuda_check(cudaMemcpy(dev.ptr, host.data(), host.size(), cudaMemcpyHostToDevice), label);
    return dev;
}

[[nodiscard]] const WarpTensorDesc* find_representative_tensor(const WarpTensorIndex& index,
                                                               std::string_view section,
                                                               WarpCodec codec,
                                                               GemmShape shape) noexcept {
    for (const WarpTensorDesc& tensor : index.tensors) {
        if (tensor.section == section && tensor.codec == codec && tensor.shape.size() == 2U &&
            tensor.shape[0] == shape.n && tensor.shape[1] == shape.k) {
            return &tensor;
        }
    }
    return nullptr;
}

[[nodiscard]] Nvfp4DeviceWeight load_nvfp4_weight_to_gpu(const WarpFile& file,
                                                         const WarpTensorDesc& desc) {
    const uint64_t n = desc.shape[0];
    const uint64_t k = desc.shape[1];
    const uint64_t expected_codes = warp_nvfp4_codes_bytes(n, k);
    const uint64_t expected_scales = warp_nvfp4_scale_bytes(n, k);
    if (desc.data_size != expected_codes || desc.scales_size != expected_scales ||
        !std::isfinite(desc.global_scale) || desc.global_scale <= 0.0F) {
        throw std::runtime_error("NVFP4_PLANES tensor '" + desc.name +
                                 "' metadata does not match shape");
    }
    Nvfp4DeviceWeight weight;
    weight.codes = read_warp_range_to_gpu(file, desc.section, desc.data_offset, expected_codes,
                                          "cudaMemcpy(nvfp4 codes)");
    weight.scales = read_warp_range_to_gpu(file, desc.section, desc.scales_offset, expected_scales,
                                           "cudaMemcpy(nvfp4 scales)");
    weight.global_scale = desc.global_scale;
    weight.n = n;
    weight.k = k;
    return weight;
}

[[nodiscard]] Fp8DeviceWeight load_fp8_weight_to_gpu(const WarpFile& file,
                                                     const WarpTensorDesc& desc) {
    const uint64_t n = desc.shape[0];
    const uint64_t k = desc.shape[1];
    const uint64_t expected_codes = n * k;
    if (desc.data_size != expected_codes || !std::isfinite(desc.global_scale) ||
        desc.global_scale <= 0.0F) {
        throw std::runtime_error("FP8 tensor '" + desc.name + "' metadata does not match shape");
    }
    Fp8DeviceWeight weight;
    weight.codes = read_warp_range_to_gpu(file, desc.section, desc.data_offset, expected_codes,
                                          "cudaMemcpy(fp8 codes)");
    weight.scale_dev = ScopedDeviceMem(sizeof(float));
    cuda_check(
        cudaMemcpy(weight.scale_dev.ptr, &desc.global_scale, sizeof(float), cudaMemcpyHostToDevice),
        "cudaMemcpy(fp8 weight scale)");
    weight.global_scale = desc.global_scale;
    weight.n = n;
    weight.k = k;
    return weight;
}

[[nodiscard]] Bf16DeviceWeight load_bf16_matrix_to_gpu(const WarpFile& file,
                                                       const WarpTensorDesc& desc) {
    const uint64_t n = desc.shape[0];
    const uint64_t k = desc.shape[1];
    const uint64_t expected_bytes = n * k * sizeof(__nv_bfloat16);
    if (desc.data_size != expected_bytes) {
        throw std::runtime_error("BF16 tensor '" + desc.name + "' byte size does not match shape");
    }
    Bf16DeviceWeight weight;
    weight.data = read_warp_range_to_gpu(file, desc.section, desc.data_offset, expected_bytes,
                                         "cudaMemcpy(bf16 weight)");
    weight.n = n;
    weight.k = k;
    return weight;
}

[[nodiscard]] ScopedDeviceMem load_norm_weight_to_gpu(const WarpFile& file,
                                                      const WarpTensorIndex& index,
                                                      uint64_t hidden_dim, cudaStream_t stream) {
    const WarpTensorDesc* preferred = nullptr;
    const WarpTensorDesc* fallback = nullptr;
    for (const WarpTensorDesc& tensor : index.tensors) {
        if (tensor.section != "dense" || tensor.codec != WarpCodec::BF16 ||
            tensor.shape.size() != 1U || tensor.shape[0] != hidden_dim) {
            continue;
        }
        if (tensor.name.find("layernorm") != std::string::npos ||
            tensor.name.find("norm") != std::string::npos) {
            preferred = &tensor;
            break;
        }
        if (fallback == nullptr) {
            fallback = &tensor;
        }
    }
    const WarpTensorDesc* chosen = (preferred != nullptr) ? preferred : fallback;
    if (chosen != nullptr && chosen->data_size == hidden_dim * sizeof(__nv_bfloat16)) {
        return read_warp_range_to_gpu(file, chosen->section, chosen->data_offset, chosen->data_size,
                                      "cudaMemcpy(norm weight)");
    }
    ScopedDeviceMem synthetic(static_cast<size_t>(hidden_dim * sizeof(__nv_bfloat16)));
    fill_bf16_device(static_cast<__nv_bfloat16*>(synthetic.ptr), static_cast<size_t>(hidden_dim),
                     -0.1F, 0.25F, 402U, stream);
    cuda_check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(norm init)");
    return synthetic;
}

[[nodiscard]] MlpTensorPair find_mlp_tensor_pair(const WarpTensorIndex& index) noexcept {
    MlpTensorPair pair;
    const WarpTensorDesc* named_down = nullptr;
    for (const WarpTensorDesc& tensor : index.tensors) {
        if (tensor.section == "dense" && tensor.codec == WarpCodec::NVFP4_PLANES &&
            tensor.shape.size() == 2U && tensor.name.find("down_proj") != std::string::npos) {
            named_down = &tensor;
            break;
        }
    }

    auto match_for_down = [&](const WarpTensorDesc& down_desc) -> MlpTensorPair {
        MlpTensorPair cand;
        const uint64_t k_dim = down_desc.shape[0];
        const uint64_t ffn_dim = down_desc.shape[1];
        cand.down = &down_desc;
        cand.ffn_dim = ffn_dim;
        cand.k_dim = k_dim;
        for (const WarpTensorDesc& tensor : index.tensors) {
            if (tensor.section != "dense" || tensor.codec != WarpCodec::NVFP4_PLANES ||
                tensor.shape.size() != 2U) {
                continue;
            }
            if (cand.gate_up == nullptr && tensor.shape[0] == (2ULL * ffn_dim) &&
                tensor.shape[1] == k_dim) {
                cand.gate_up = &tensor;
            } else if (tensor.shape[0] == ffn_dim && tensor.shape[1] == k_dim) {
                if (cand.gate == nullptr && tensor.name.find("gate_proj") != std::string::npos) {
                    cand.gate = &tensor;
                } else if (cand.up == nullptr && tensor.name.find("up_proj") != std::string::npos) {
                    cand.up = &tensor;
                }
            }
        }
        return cand;
    };

    if (named_down != nullptr) {
        pair = match_for_down(*named_down);
        if (pair.valid()) {
            return pair;
        }
    }
    for (const WarpTensorDesc& tensor : index.tensors) {
        if (tensor.section == "dense" && tensor.codec == WarpCodec::NVFP4_PLANES &&
            tensor.shape.size() == 2U) {
            const MlpTensorPair cand = match_for_down(tensor);
            if (cand.valid()) {
                return cand;
            }
        }
    }
    return {};
}

[[nodiscard]] Nvfp4DeviceWeight load_fused_gate_up_to_gpu(const WarpFile& file,
                                                          const MlpTensorPair& pair) {
    if (pair.gate_up != nullptr) {
        return load_nvfp4_weight_to_gpu(file, *pair.gate_up);
    }
    const Nvfp4DeviceWeight gate_w = load_nvfp4_weight_to_gpu(file, *pair.gate);
    const Nvfp4DeviceWeight up_w =
        (pair.up != nullptr) ? load_nvfp4_weight_to_gpu(file, *pair.up) : Nvfp4DeviceWeight{};
    const ScopedDeviceMem& up_codes = (pair.up != nullptr) ? up_w.codes : gate_w.codes;
    const ScopedDeviceMem& up_scales = (pair.up != nullptr) ? up_w.scales : gate_w.scales;

    Nvfp4DeviceWeight fused;
    fused.n = 2ULL * pair.ffn_dim;
    fused.k = pair.k_dim;
    fused.global_scale = gate_w.global_scale;
    fused.codes = ScopedDeviceMem(gate_w.codes.bytes + up_codes.bytes);
    fused.scales = ScopedDeviceMem(gate_w.scales.bytes + up_scales.bytes);

    auto* dst_c = static_cast<std::byte*>(fused.codes.ptr);
    auto* dst_s = static_cast<std::byte*>(fused.scales.ptr);
    cuda_check(cudaMemcpy(dst_c, gate_w.codes.ptr, gate_w.codes.bytes, cudaMemcpyDeviceToDevice),
               "cudaMemcpy(fused gate codes)");
    cuda_check(cudaMemcpy(dst_c + gate_w.codes.bytes, up_codes.ptr, up_codes.bytes,
                          cudaMemcpyDeviceToDevice),
               "cudaMemcpy(fused up codes)");
    cuda_check(cudaMemcpy(dst_s, gate_w.scales.ptr, gate_w.scales.bytes, cudaMemcpyDeviceToDevice),
               "cudaMemcpy(fused gate scales)");
    cuda_check(cudaMemcpy(dst_s + gate_w.scales.bytes, up_scales.ptr, up_scales.bytes,
                          cudaMemcpyDeviceToDevice),
               "cudaMemcpy(fused up scales)");
    return fused;
}

void prepare_cublaslt_key_once(const Sm120aBenchEnv& env, const CublasLtAlgoKey& key,
                               const void* weight_sample, const void* weight_scale_sample) {
    if (env.executor.cache().contains(key)) {
        return;
    }
    const CublasLtPrepareSpec spec{
        .key = key,
        .weight_sample = static_cast<const std::byte*>(weight_sample),
        .weight_scale_sample = static_cast<const std::byte*>(weight_scale_sample),
    };
    warp_check(env.executor.prepare_one(env.pipeline, spec, env.timing.stream),
               "CublasLtExecutor::prepare_one");
}

[[nodiscard]] float read_positive_device_scalar(const float* dev_ptr, cudaStream_t stream) {
    float host_val = 0.0F;
    cuda_check(cudaMemcpyAsync(&host_val, dev_ptr, sizeof(float), cudaMemcpyDeviceToHost, stream),
               "cudaMemcpyAsync(device scalar)");
    cuda_check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(device scalar)");
    return (std::isfinite(host_val) && host_val > 0.0F) ? host_val : kFallbackPositiveScale;
}

void benchmark_nvfp4_shape_sweep(const Sm120aBenchEnv& env, const WarpFile& file,
                                 const WarpTensorIndex& index, std::span<const GemmShape> shapes,
                                 std::span<const uint64_t> m_values,
                                 std::vector<BenchCase>& cases_out) {
    const uint64_t max_m = max_in_span(m_values);
    const int sm_count = env.nvfp4_cal.sm_count;

    for (const GemmShape shape : shapes) {
        if ((shape.n % static_cast<uint64_t>(kernels::kNvfp4GemmRowAlign)) != 0ULL ||
            (shape.k % static_cast<uint64_t>(kernels::kNvfp4GemmKAlign)) != 0ULL) {
            continue;
        }
        const WarpTensorDesc* desc =
            find_representative_tensor(index, "dense", WarpCodec::NVFP4_PLANES, shape);
        if (desc == nullptr) {
            continue;
        }

        const Nvfp4DeviceWeight weight = load_nvfp4_weight_to_gpu(file, *desc);
        const CublasLtAlgoKey prefill_dev_key{
            .precision = CublasLtPrecision::NVFP4,
            .n = shape.n,
            .k = shape.k,
            .regime = CublasLtRegime::Prefill,
            .output_dtype = CublasLtOutputDtype::BF16,
            .output_layout = CublasLtOutputLayout::RowMajor,
            .pointer_mode = CublasLtPointerMode::Device,
        };
        const bool uses_prefill = std::ranges::any_of(m_values, [&](uint64_t m) {
            return kernels::select_nvfp4_gemm_regime(
                       env.nvfp4_cal, static_cast<int64_t>(m), static_cast<int64_t>(shape.n),
                       static_cast<int64_t>(shape.k)) == kernels::Nvfp4GemmRegime::PrefillW4A4;
        });
        if (uses_prefill) {
            prepare_cublaslt_key_once(env, prefill_dev_key, weight.codes.ptr, weight.scales.ptr);
        }

        const ScopedDeviceMem act_bf16(
            static_cast<size_t>(max_m * shape.k * sizeof(__nv_bfloat16)));
        const ScopedDeviceMem out_bf16(
            static_cast<size_t>(max_m * shape.n * sizeof(__nv_bfloat16)));
        size_t max_w4a16_scratch = 0U;
        for (const uint64_t m : m_values) {
            if (kernels::select_nvfp4_gemm_regime(
                    env.nvfp4_cal, static_cast<int64_t>(m), static_cast<int64_t>(shape.n),
                    static_cast<int64_t>(shape.k)) == kernels::Nvfp4GemmRegime::DecodeW4A16) {
                max_w4a16_scratch = std::max(
                    max_w4a16_scratch, kernels::nvfp4_w4a16_scratch_bytes(
                                           static_cast<int64_t>(m), static_cast<int64_t>(shape.n),
                                           static_cast<int64_t>(shape.k), sm_count));
            }
        }
        const ScopedDeviceMem w4a16_scratch(max_w4a16_scratch);
        const kernels::Nvfp4ActScratchLayout max_act_layout = kernels::nvfp4_act_scratch_layout(
            static_cast<int64_t>(max_m), static_cast<int64_t>(shape.k));
        const ScopedDeviceMem act_scratch(uses_prefill ? max_act_layout.total_bytes : 0U);

        fill_bf16_device(static_cast<__nv_bfloat16*>(act_bf16.ptr),
                         static_cast<size_t>(max_m * shape.k), -0.5F, 1.0F, 1337U,
                         env.timing.stream);
        cuda_check(cudaMemsetAsync(out_bf16.ptr, 0, out_bf16.bytes, env.timing.stream),
                   "cudaMemsetAsync(nvfp4 out)");
        cuda_check(cudaStreamSynchronize(env.timing.stream),
                   "cudaStreamSynchronize(nvfp4 shape init)");

        const uint64_t weight_total_bytes = weight.codes.bytes + weight.scales.bytes;
        for (const uint64_t m : m_values) {
            const auto i_m = static_cast<int64_t>(m);
            const auto i_n = static_cast<int64_t>(shape.n);
            const auto i_k = static_cast<int64_t>(shape.k);
            const bool w4a16_regime =
                (kernels::select_nvfp4_gemm_regime(env.nvfp4_cal, i_m, i_n, i_k) ==
                 kernels::Nvfp4GemmRegime::DecodeW4A16);
            const bool need_l2_flush =
                (weight_total_bytes <= 2ULL * env.ctx.probe_res.l2_cache_bytes) ||
                (m <= kL2FlushTokenThreshold);
            const size_t w4a16_needed =
                w4a16_regime ? kernels::nvfp4_w4a16_scratch_bytes(i_m, i_n, i_k, sm_count) : 0U;
            const kernels::Nvfp4ActScratchLayout act_layout =
                kernels::nvfp4_act_scratch_layout(i_m, i_k);

            auto launch_gemm = [&]() {
                if (w4a16_regime) {
                    warp_check(kernels::nvfp4_w4a16_window_gemm_bf16(
                                   static_cast<const __nv_bfloat16*>(act_bf16.ptr),
                                   static_cast<const uint8_t*>(weight.codes.ptr),
                                   static_cast<const uint8_t*>(weight.scales.ptr),
                                   weight.global_scale, static_cast<__nv_bfloat16*>(out_bf16.ptr),
                                   i_m, i_n, i_k, sm_count, w4a16_scratch.ptr, w4a16_needed,
                                   env.timing.stream),
                               "nvfp4_w4a16_window_gemm_bf16");
                    return;
                }
                const Nvfp4ActSlicePtrs act = slice_nvfp4_act_scratch(act_scratch.ptr, act_layout);
                warp_check(kernels::act_nvfp4_g16_bf16(
                               static_cast<const __nv_bfloat16*>(act_bf16.ptr), act.codes,
                               act.scales, nullptr, act.alpha, weight.global_scale, i_m, i_k,
                               act.amax_scratch, kernels::kActAmaxScratchBytes, env.timing.stream),
                           "act_nvfp4_g16_bf16");
                const CublasLtOperands ops{
                    .m = m,
                    .weight = static_cast<const std::byte*>(weight.codes.ptr),
                    .activation = reinterpret_cast<const std::byte*>(act.codes),
                    .output = static_cast<std::byte*>(out_bf16.ptr),
                    .residual = nullptr,
                    .weight_scales = static_cast<const std::byte*>(weight.scales.ptr),
                    .activation_scales = reinterpret_cast<const std::byte*>(act.scales),
                    .alpha = 1.0F,
                    .beta = 0.0F,
                    .alpha_dev = act.alpha,
                    .beta_dev = env.beta_zero_dev,
                };
                warp_check(
                    env.executor.execute(env.pipeline, prefill_dev_key, ops, env.timing.stream),
                    "CublasLtExecutor::execute(NVFP4)");
            };

            CaseTelemetry telemetry;
            const std::vector<double> samples =
                measure_timed_case(env.timing, need_l2_flush, launch_gemm, telemetry);
            const BenchStats stats = compute_stats(samples);
            const GemmRefMetrics metrics = compute_sm120a_nvfp4_metrics(
                shape.n, shape.k, m, w4a16_regime, stats.p50, env.roofline);

            const std::string shape_suffix = "_n" + std::to_string(shape.n) + "_k" +
                                             std::to_string(shape.k) + "_m" + std::to_string(m);
            cases_out.push_back(make_bench_case("gemm_sm120a_nvfp4" + shape_suffix, "gemm_latency",
                                                "ms", "lower_is_better", stats, telemetry,
                                                metrics.mbu_pct, metrics.mfu_pct));

            if (const auto ref_it = env.ref_p50.find("gemm_ref_nvfp4" + shape_suffix);
                ref_it != env.ref_p50.end()) {
                cases_out.push_back(make_ref_speedup_case(
                    kSuiteName, "gemm_sm120a_nvfp4_vs_ref" + shape_suffix,
                    "speedup_vs_cublaslt_nvfp4", ref_it->second, samples, telemetry));
            }
        }
    }
}

void benchmark_fp8_shape_sweep(const Sm120aBenchEnv& env, const WarpFile& file,
                               const WarpTensorIndex& index, std::span<const GemmShape> shapes,
                               std::span<const uint64_t> m_values,
                               std::vector<BenchCase>& cases_out) {
    const uint64_t max_m = max_in_span(m_values);
    const int sm_count = env.fp8_cal.sm_count;

    for (const GemmShape shape : shapes) {
        if ((shape.n % static_cast<uint64_t>(kernels::kFp8GemmRowAlign)) != 0ULL ||
            (shape.k % static_cast<uint64_t>(kernels::kFp8GemmKAlign)) != 0ULL) {
            continue;
        }
        const WarpTensorDesc* desc =
            find_representative_tensor(index, "dense", WarpCodec::FP8, shape);
        if (desc == nullptr) {
            continue;
        }

        const Fp8DeviceWeight weight = load_fp8_weight_to_gpu(file, *desc);
        const CublasLtAlgoKey prefill_host_key{
            .precision = CublasLtPrecision::FP8,
            .n = shape.n,
            .k = shape.k,
            .regime = CublasLtRegime::Prefill,
            .output_dtype = CublasLtOutputDtype::BF16,
            .output_layout = CublasLtOutputLayout::RowMajor,
            .pointer_mode = CublasLtPointerMode::Host,
        };
        const bool uses_prefill = std::ranges::any_of(m_values, [&](uint64_t m) {
            return kernels::select_fp8_gemm_regime(
                       env.fp8_cal, static_cast<int64_t>(m), static_cast<int64_t>(shape.n),
                       static_cast<int64_t>(shape.k)) == kernels::Fp8GemmRegime::PrefillW8A8;
        });
        if (uses_prefill) {
            prepare_cublaslt_key_once(env, prefill_host_key, weight.codes.ptr,
                                      weight.scale_dev.ptr);
        }

        const ScopedDeviceMem act_bf16(
            static_cast<size_t>(max_m * shape.k * sizeof(__nv_bfloat16)));
        const ScopedDeviceMem out_bf16(
            static_cast<size_t>(max_m * shape.n * sizeof(__nv_bfloat16)));
        size_t max_w8a16_scratch = 0U;
        for (const uint64_t m : m_values) {
            if (kernels::select_fp8_gemm_regime(
                    env.fp8_cal, static_cast<int64_t>(m), static_cast<int64_t>(shape.n),
                    static_cast<int64_t>(shape.k)) == kernels::Fp8GemmRegime::DecodeW8A16) {
                max_w8a16_scratch = std::max(
                    max_w8a16_scratch, kernels::fp8_w8a16_scratch_bytes(
                                           static_cast<int64_t>(m), static_cast<int64_t>(shape.n),
                                           static_cast<int64_t>(shape.k), sm_count));
            }
        }
        const ScopedDeviceMem w8a16_scratch(max_w8a16_scratch);
        const ScopedDeviceMem act_fp8(uses_prefill ? static_cast<size_t>(max_m * shape.k) : 0U);
        const ScopedDeviceMem act_scale_dev(uses_prefill ? sizeof(float) : 0U);
        const ScopedDeviceMem amax_scratch(uses_prefill ? kernels::kActAmaxScratchBytes : 0U);

        fill_bf16_device(static_cast<__nv_bfloat16*>(act_bf16.ptr),
                         static_cast<size_t>(max_m * shape.k), -0.5F, 1.0F, 2337U,
                         env.timing.stream);
        cuda_check(cudaMemsetAsync(out_bf16.ptr, 0, out_bf16.bytes, env.timing.stream),
                   "cudaMemsetAsync(fp8 out)");
        cuda_check(cudaStreamSynchronize(env.timing.stream),
                   "cudaStreamSynchronize(fp8 shape init)");

        for (const uint64_t m : m_values) {
            const auto i_m = static_cast<int64_t>(m);
            const auto i_n = static_cast<int64_t>(shape.n);
            const auto i_k = static_cast<int64_t>(shape.k);
            const bool w8a16_regime =
                (kernels::select_fp8_gemm_regime(env.fp8_cal, i_m, i_n, i_k) ==
                 kernels::Fp8GemmRegime::DecodeW8A16);
            const bool need_l2_flush =
                (weight.codes.bytes <= 2ULL * env.ctx.probe_res.l2_cache_bytes) ||
                (m <= kL2FlushTokenThreshold);
            const size_t w8a16_needed =
                w8a16_regime ? kernels::fp8_w8a16_scratch_bytes(i_m, i_n, i_k, sm_count) : 0U;

            auto launch_gemm = [&]() {
                if (w8a16_regime) {
                    warp_check(kernels::fp8_w8a16_window_gemm_bf16(
                                   static_cast<const __nv_bfloat16*>(act_bf16.ptr),
                                   static_cast<const uint8_t*>(weight.codes.ptr),
                                   weight.global_scale, static_cast<__nv_bfloat16*>(out_bf16.ptr),
                                   i_m, i_n, i_k, sm_count, w8a16_scratch.ptr, w8a16_needed,
                                   env.timing.stream),
                               "fp8_w8a16_window_gemm_bf16");
                    return;
                }
                warp_check(kernels::act_fp8_bf16(static_cast<const __nv_bfloat16*>(act_bf16.ptr),
                                                 static_cast<uint8_t*>(act_fp8.ptr),
                                                 static_cast<float*>(act_scale_dev.ptr), i_m, i_k,
                                                 amax_scratch.ptr, amax_scratch.bytes,
                                                 env.timing.stream),
                           "act_fp8_bf16");
                const CublasLtOperands ops{
                    .m = m,
                    .weight = static_cast<const std::byte*>(weight.codes.ptr),
                    .activation = static_cast<const std::byte*>(act_fp8.ptr),
                    .output = static_cast<std::byte*>(out_bf16.ptr),
                    .residual = nullptr,
                    .weight_scales = static_cast<const std::byte*>(weight.scale_dev.ptr),
                    .activation_scales = static_cast<const std::byte*>(act_scale_dev.ptr),
                    .alpha = 1.0F,
                    .beta = 0.0F,
                    .alpha_dev = nullptr,
                    .beta_dev = nullptr,
                };
                warp_check(
                    env.executor.execute(env.pipeline, prefill_host_key, ops, env.timing.stream),
                    "CublasLtExecutor::execute(FP8)");
            };

            CaseTelemetry telemetry;
            const std::vector<double> samples =
                measure_timed_case(env.timing, need_l2_flush, launch_gemm, telemetry);
            const BenchStats stats = compute_stats(samples);
            const GemmRefMetrics metrics = compute_sm120a_fp8_metrics(
                shape.n, shape.k, m, w8a16_regime, stats.p50, env.roofline);

            const std::string shape_suffix = "_n" + std::to_string(shape.n) + "_k" +
                                             std::to_string(shape.k) + "_m" + std::to_string(m);
            cases_out.push_back(make_bench_case("gemm_sm120a_fp8" + shape_suffix, "gemm_latency",
                                                "ms", "lower_is_better", stats, telemetry,
                                                metrics.mbu_pct, metrics.mfu_pct));

            if (const auto ref_it = env.ref_p50.find("gemm_ref_fp8" + shape_suffix);
                ref_it != env.ref_p50.end()) {
                cases_out.push_back(make_ref_speedup_case(
                    kSuiteName, "gemm_sm120a_fp8_vs_ref" + shape_suffix, "speedup_vs_cublaslt_fp8",
                    ref_it->second, samples, telemetry));
            }
        }
    }
}

void benchmark_gate_b_mlp_fusion(const Sm120aBenchEnv& env, const Nvfp4DeviceWeight& w_gu,
                                 const Nvfp4DeviceWeight& w_dn, std::span<const uint64_t> m_values,
                                 std::vector<BenchCase>& cases_out) {
    const uint64_t ffn_dim = w_dn.k;
    const uint64_t k_dim = w_dn.n;
    const uint64_t max_m = max_in_span(m_values);

    const CublasLtAlgoKey gu_dev_key{
        .precision = CublasLtPrecision::NVFP4,
        .n = 2ULL * ffn_dim,
        .k = k_dim,
        .regime = CublasLtRegime::Prefill,
        .output_dtype = CublasLtOutputDtype::BF16,
        .output_layout = CublasLtOutputLayout::RowMajor,
        .pointer_mode = CublasLtPointerMode::Device,
    };
    const CublasLtAlgoKey dn_dev_key{
        .precision = CublasLtPrecision::NVFP4,
        .n = k_dim,
        .k = ffn_dim,
        .regime = CublasLtRegime::Prefill,
        .output_dtype = CublasLtOutputDtype::BF16,
        .output_layout = CublasLtOutputLayout::RowMajor,
        .pointer_mode = CublasLtPointerMode::Device,
    };
    const CublasLtAlgoKey dn_host_key{
        .precision = CublasLtPrecision::NVFP4,
        .n = k_dim,
        .k = ffn_dim,
        .regime = CublasLtRegime::Prefill,
        .output_dtype = CublasLtOutputDtype::BF16,
        .output_layout = CublasLtOutputLayout::RowMajor,
        .pointer_mode = CublasLtPointerMode::Host,
    };
    prepare_cublaslt_key_once(env, gu_dev_key, w_gu.codes.ptr, w_gu.scales.ptr);
    prepare_cublaslt_key_once(env, dn_dev_key, w_dn.codes.ptr, w_dn.scales.ptr);
    prepare_cublaslt_key_once(env, dn_host_key, w_dn.codes.ptr, w_dn.scales.ptr);

    const ScopedDeviceMem x_bf16(static_cast<size_t>(max_m * k_dim * sizeof(__nv_bfloat16)));
    const ScopedDeviceMem gu_bf16(
        static_cast<size_t>(max_m * (2ULL * ffn_dim) * sizeof(__nv_bfloat16)));
    const ScopedDeviceMem mid_bf16(static_cast<size_t>(max_m * ffn_dim * sizeof(__nv_bfloat16)));
    const ScopedDeviceMem out_bf16(static_cast<size_t>(max_m * k_dim * sizeof(__nv_bfloat16)));

    const kernels::Nvfp4ActScratchLayout max_a1_lo =
        kernels::nvfp4_act_scratch_layout(static_cast<int64_t>(max_m), static_cast<int64_t>(k_dim));
    const kernels::Nvfp4ActScratchLayout max_a2_lo = kernels::nvfp4_act_scratch_layout(
        static_cast<int64_t>(max_m), static_cast<int64_t>(ffn_dim));
    const ScopedDeviceMem a1_scratch(max_a1_lo.total_bytes);
    const ScopedDeviceMem a2_scratch(max_a2_lo.total_bytes);

    fill_bf16_device(static_cast<__nv_bfloat16*>(x_bf16.ptr), static_cast<size_t>(max_m * k_dim),
                     -0.5F, 1.0F, 3337U, env.timing.stream);
    cuda_check(cudaMemsetAsync(gu_bf16.ptr, 0, gu_bf16.bytes, env.timing.stream),
               "cudaMemsetAsync(gate_b gu)");
    cuda_check(cudaMemsetAsync(mid_bf16.ptr, 0, mid_bf16.bytes, env.timing.stream),
               "cudaMemsetAsync(gate_b mid)");
    cuda_check(cudaMemsetAsync(out_bf16.ptr, 0, out_bf16.bytes, env.timing.stream),
               "cudaMemsetAsync(gate_b out)");
    cuda_check(cudaStreamSynchronize(env.timing.stream), "cudaStreamSynchronize(gate_b init)");

    const uint64_t mlp_weight_bytes =
        w_gu.codes.bytes + w_gu.scales.bytes + w_dn.codes.bytes + w_dn.scales.bytes;

    for (const uint64_t m : m_values) {
        const auto i_m = static_cast<int64_t>(m);
        const auto i_ffn = static_cast<int64_t>(ffn_dim);
        const auto i_k = static_cast<int64_t>(k_dim);
        const kernels::Nvfp4ActScratchLayout a1_lo = kernels::nvfp4_act_scratch_layout(i_m, i_k);
        const kernels::Nvfp4ActScratchLayout a2_lo = kernels::nvfp4_act_scratch_layout(i_m, i_ffn);
        const Nvfp4ActSlicePtrs a1 = slice_nvfp4_act_scratch(a1_scratch.ptr, a1_lo);
        const Nvfp4ActSlicePtrs a2 = slice_nvfp4_act_scratch(a2_scratch.ptr, a2_lo);

        // Pre-quantize MLP input activation and calibrate a representative static mid scale.
        warp_check(kernels::act_nvfp4_g16_bf16(static_cast<const __nv_bfloat16*>(x_bf16.ptr),
                                               a1.codes, a1.scales, a1.global_scale, a1.alpha,
                                               w_gu.global_scale, i_m, i_k, a1.amax_scratch,
                                               kernels::kActAmaxScratchBytes, env.timing.stream),
                   "act_nvfp4_g16_bf16(gate_b input)");
        warp_check(kernels::nvfp4_gate_up_swiglu_bf16(
                       a1.codes, a1.scales, static_cast<const uint8_t*>(w_gu.codes.ptr),
                       static_cast<const uint8_t*>(w_gu.scales.ptr), a1.alpha,
                       static_cast<__nv_bfloat16*>(mid_bf16.ptr), i_m, i_ffn, i_k,
                       env.timing.stream),
                   "nvfp4_gate_up_swiglu_bf16(gate_b cal)");
        warp_check(kernels::act_nvfp4_g16_bf16(static_cast<const __nv_bfloat16*>(mid_bf16.ptr),
                                               a2.codes, a2.scales, a2.global_scale, a2.alpha,
                                               w_dn.global_scale, i_m, i_ffn, a2.amax_scratch,
                                               kernels::kActAmaxScratchBytes, env.timing.stream),
                   "act_nvfp4_g16_bf16(gate_b cal)");
        const float fixed_mid_gs = read_positive_device_scalar(a2.global_scale, env.timing.stream);

        const CublasLtOperands gu_ops{
            .m = m,
            .weight = static_cast<const std::byte*>(w_gu.codes.ptr),
            .activation = reinterpret_cast<const std::byte*>(a1.codes),
            .output = static_cast<std::byte*>(gu_bf16.ptr),
            .residual = nullptr,
            .weight_scales = static_cast<const std::byte*>(w_gu.scales.ptr),
            .activation_scales = reinterpret_cast<const std::byte*>(a1.scales),
            .alpha = 1.0F,
            .beta = 0.0F,
            .alpha_dev = a1.alpha,
            .beta_dev = env.beta_zero_dev,
        };
        const CublasLtOperands dn_dev_ops{
            .m = m,
            .weight = static_cast<const std::byte*>(w_dn.codes.ptr),
            .activation = reinterpret_cast<const std::byte*>(a2.codes),
            .output = static_cast<std::byte*>(out_bf16.ptr),
            .residual = nullptr,
            .weight_scales = static_cast<const std::byte*>(w_dn.scales.ptr),
            .activation_scales = reinterpret_cast<const std::byte*>(a2.scales),
            .alpha = 1.0F,
            .beta = 0.0F,
            .alpha_dev = a2.alpha,
            .beta_dev = env.beta_zero_dev,
        };
        const CublasLtOperands dn_host_ops{
            .m = m,
            .weight = static_cast<const std::byte*>(w_dn.codes.ptr),
            .activation = reinterpret_cast<const std::byte*>(a2.codes),
            .output = static_cast<std::byte*>(out_bf16.ptr),
            .residual = nullptr,
            .weight_scales = static_cast<const std::byte*>(w_dn.scales.ptr),
            .activation_scales = reinterpret_cast<const std::byte*>(a2.scales),
            .alpha = w_dn.global_scale * fixed_mid_gs,
            .beta = 0.0F,
            .alpha_dev = nullptr,
            .beta_dev = nullptr,
        };

        auto run_unfused = [&]() {
            warp_check(env.executor.execute(env.pipeline, gu_dev_key, gu_ops, env.timing.stream),
                       "CublasLtExecutor::execute(gate_b unfused gu)");
            warp_check(kernels::swiglu_bf16(static_cast<const __nv_bfloat16*>(gu_bf16.ptr),
                                            static_cast<__nv_bfloat16*>(mid_bf16.ptr), i_m,
                                            static_cast<int>(ffn_dim), env.timing.stream),
                       "swiglu_bf16(gate_b unfused)");
            warp_check(kernels::act_nvfp4_g16_bf16(
                           static_cast<const __nv_bfloat16*>(mid_bf16.ptr), a2.codes, a2.scales,
                           nullptr, a2.alpha, w_dn.global_scale, i_m, i_ffn, a2.amax_scratch,
                           kernels::kActAmaxScratchBytes, env.timing.stream),
                       "act_nvfp4_g16_bf16(gate_b unfused)");
            warp_check(
                env.executor.execute(env.pipeline, dn_dev_key, dn_dev_ops, env.timing.stream),
                "CublasLtExecutor::execute(gate_b unfused dn)");
        };
        auto run_fused_dyn = [&]() {
            warp_check(kernels::nvfp4_gate_up_swiglu_bf16(
                           a1.codes, a1.scales, static_cast<const uint8_t*>(w_gu.codes.ptr),
                           static_cast<const uint8_t*>(w_gu.scales.ptr), a1.alpha,
                           static_cast<__nv_bfloat16*>(mid_bf16.ptr), i_m, i_ffn, i_k,
                           env.timing.stream),
                       "nvfp4_gate_up_swiglu_bf16(gate_b dyn)");
            warp_check(kernels::act_nvfp4_g16_bf16(
                           static_cast<const __nv_bfloat16*>(mid_bf16.ptr), a2.codes, a2.scales,
                           nullptr, a2.alpha, w_dn.global_scale, i_m, i_ffn, a2.amax_scratch,
                           kernels::kActAmaxScratchBytes, env.timing.stream),
                       "act_nvfp4_g16_bf16(gate_b dyn)");
            warp_check(
                env.executor.execute(env.pipeline, dn_dev_key, dn_dev_ops, env.timing.stream),
                "CublasLtExecutor::execute(gate_b dyn dn)");
        };
        auto run_fused_static = [&]() {
            warp_check(kernels::nvfp4_gate_up_swiglu_nvfp4(
                           a1.codes, a1.scales, static_cast<const uint8_t*>(w_gu.codes.ptr),
                           static_cast<const uint8_t*>(w_gu.scales.ptr), a1.alpha, a2.codes,
                           a2.scales, nullptr, nullptr, w_dn.global_scale, fixed_mid_gs, i_m, i_ffn,
                           i_k, env.timing.stream),
                       "nvfp4_gate_up_swiglu_nvfp4(gate_b static)");
            warp_check(
                env.executor.execute(env.pipeline, dn_host_key, dn_host_ops, env.timing.stream),
                "CublasLtExecutor::execute(gate_b static dn)");
        };

        const bool flush_l2 = (mlp_weight_bytes <= 2ULL * env.ctx.probe_res.l2_cache_bytes) ||
                              (m <= kL2FlushTokenThreshold);
        const double mlp_flops = 6.0 * static_cast<double>(m) * static_cast<double>(ffn_dim) *
                                 static_cast<double>(k_dim);
        const uint64_t mlp_bytes =
            mlp_weight_bytes + (m * k_dim / 2ULL) + (m * (k_dim / 16ULL)) + (m * k_dim * 2ULL);
        const std::string suffix = "_m" + std::to_string(m);

        std::vector<double> unfused_dyn_ms;
        std::vector<double> fused_dyn_ms;
        CaseTelemetry dyn_tel;
        measure_interleaved_ab(env.timing, flush_l2, run_unfused, run_fused_dyn, unfused_dyn_ms,
                               fused_dyn_ms, dyn_tel);

        const BenchStats unfused_stats = compute_stats(unfused_dyn_ms);
        const BenchStats fused_dyn_stats = compute_stats(fused_dyn_ms);
        cases_out.push_back(make_bench_case(
            "gemm_sm120a_mlp_unfused" + suffix, "mlp_latency", "ms", "lower_is_better",
            unfused_stats, dyn_tel, compute_bw_mbu_pct(mlp_bytes, unfused_stats.p50, env.roofline),
            compute_mfu_pct(mlp_flops, unfused_stats.p50, env.roofline.nvfp4_tflops)));
        cases_out.push_back(make_bench_case(
            "gemm_sm120a_mlp_fused_dyn" + suffix, "mlp_latency", "ms", "lower_is_better",
            fused_dyn_stats, dyn_tel,
            compute_bw_mbu_pct(mlp_bytes, fused_dyn_stats.p50, env.roofline),
            compute_mfu_pct(mlp_flops, fused_dyn_stats.p50, env.roofline.nvfp4_tflops)));
        cases_out.push_back(
            make_paired_speedup_case(kSuiteName, "gemm_sm120a_mlp_fused_dyn_speedup" + suffix,
                                     "fusion_speedup", unfused_dyn_ms, fused_dyn_ms, dyn_tel));

        std::vector<double> unfused_static_ms;
        std::vector<double> fused_static_ms;
        CaseTelemetry static_tel;
        measure_interleaved_ab(env.timing, flush_l2, run_unfused, run_fused_static,
                               unfused_static_ms, fused_static_ms, static_tel);

        const BenchStats fused_static_stats = compute_stats(fused_static_ms);
        cases_out.push_back(make_bench_case(
            "gemm_sm120a_mlp_fused_static" + suffix, "mlp_latency", "ms", "lower_is_better",
            fused_static_stats, static_tel,
            compute_bw_mbu_pct(mlp_bytes, fused_static_stats.p50, env.roofline),
            compute_mfu_pct(mlp_flops, fused_static_stats.p50, env.roofline.nvfp4_tflops)));
        cases_out.push_back(make_paired_speedup_case(
            kSuiteName, "gemm_sm120a_mlp_fused_static_speedup" + suffix, "fusion_speedup",
            unfused_static_ms, fused_static_ms, static_tel));
    }
}

void benchmark_gate_d_rmsnorm_fusion(const Sm120aBenchEnv& env, const ScopedDeviceMem& norm_w,
                                     uint64_t k_dim, std::span<const uint64_t> m_values,
                                     std::vector<BenchCase>& cases_out) {
    if (k_dim == 0ULL || (k_dim % static_cast<uint64_t>(kernels::kNvfp4ActKAlign)) != 0ULL) {
        return;
    }
    const uint64_t max_m = max_in_span(m_values);
    const auto i_k = static_cast<int64_t>(k_dim);

    const ScopedDeviceMem x_bf16(static_cast<size_t>(max_m * k_dim * sizeof(__nv_bfloat16)));
    const ScopedDeviceMem mid_bf16(static_cast<size_t>(max_m * k_dim * sizeof(__nv_bfloat16)));
    const ScopedDeviceMem fp8_codes(static_cast<size_t>(max_m * k_dim));
    const ScopedDeviceMem fp8_scale_dev(sizeof(float));
    const ScopedDeviceMem amax_scratch(kernels::kActAmaxScratchBytes);
    const kernels::Nvfp4ActScratchLayout max_nv_lo =
        kernels::nvfp4_act_scratch_layout(static_cast<int64_t>(max_m), i_k);
    const ScopedDeviceMem nv_scratch(max_nv_lo.total_bytes);

    fill_bf16_device(static_cast<__nv_bfloat16*>(x_bf16.ptr), static_cast<size_t>(max_m * k_dim),
                     -1.0F, 2.0F, 4337U, env.timing.stream);
    cuda_check(cudaMemsetAsync(mid_bf16.ptr, 0, mid_bf16.bytes, env.timing.stream),
               "cudaMemsetAsync(gate_d mid)");
    cuda_check(cudaStreamSynchronize(env.timing.stream), "cudaStreamSynchronize(gate_d init)");

    // Calibrate representative static scales from the input tensor once.
    const Nvfp4ActSlicePtrs cal_nv = slice_nvfp4_act_scratch(nv_scratch.ptr, max_nv_lo);
    warp_check(kernels::rmsnorm_act_fp8_bf16(
                   static_cast<const __nv_bfloat16*>(x_bf16.ptr), norm_w.ptr,
                   kernels::WarpElemDType::BF16, static_cast<uint8_t*>(fp8_codes.ptr),
                   static_cast<float*>(fp8_scale_dev.ptr), static_cast<int64_t>(max_m), i_k,
                   kRmsNormEps, amax_scratch.ptr, amax_scratch.bytes, env.timing.stream,
                   kRmsNormWeightOffset),
               "rmsnorm_act_fp8_bf16(cal)");
    warp_check(kernels::rmsnorm_act_nvfp4_g16_bf16(
                   static_cast<const __nv_bfloat16*>(x_bf16.ptr), norm_w.ptr,
                   kernels::WarpElemDType::BF16, cal_nv.codes, cal_nv.scales, cal_nv.global_scale,
                   cal_nv.alpha, 1.0F, static_cast<int64_t>(max_m), i_k, kRmsNormEps,
                   cal_nv.amax_scratch, kernels::kActAmaxScratchBytes, env.timing.stream,
                   kRmsNormWeightOffset),
               "rmsnorm_act_nvfp4_g16_bf16(cal)");
    const float fixed_fp8_scale = read_positive_device_scalar(
        static_cast<const float*>(fp8_scale_dev.ptr), env.timing.stream);
    const float fixed_nvfp4_gs =
        read_positive_device_scalar(cal_nv.global_scale, env.timing.stream);

    for (const uint64_t m : m_values) {
        const auto i_m = static_cast<int64_t>(m);
        const std::string suffix = "_k" + std::to_string(k_dim) + "_m" + std::to_string(m);
        const uint64_t fp8_fused_bytes =
            (m * k_dim * sizeof(__nv_bfloat16)) + (k_dim * sizeof(__nv_bfloat16)) + (m * k_dim);
        const uint64_t nvfp4_fused_bytes = (m * k_dim * sizeof(__nv_bfloat16)) +
                                           (k_dim * sizeof(__nv_bfloat16)) + ((m * k_dim) / 2ULL) +
                                           (m * (k_dim / 16ULL));

        auto run_fp8_pair = [&](bool is_static) {
            const float fixed = is_static ? fixed_fp8_scale : 0.0F;
            void* scratch_ptr = is_static ? nullptr : amax_scratch.ptr;
            const size_t scratch_sz = is_static ? 0U : amax_scratch.bytes;
            auto run_unfused = [&]() {
                warp_check(
                    kernels::rmsnorm_bf16_to_bf16(static_cast<const __nv_bfloat16*>(x_bf16.ptr),
                                                  norm_w.ptr, kernels::WarpElemDType::BF16, true,
                                                  static_cast<__nv_bfloat16*>(mid_bf16.ptr), i_m,
                                                  static_cast<int>(k_dim), kRmsNormEps,
                                                  env.timing.stream, kRmsNormWeightOffset),
                    "rmsnorm_bf16_to_bf16(gate_d fp8)");
                warp_check(kernels::act_fp8_bf16(static_cast<const __nv_bfloat16*>(mid_bf16.ptr),
                                                 static_cast<uint8_t*>(fp8_codes.ptr),
                                                 static_cast<float*>(fp8_scale_dev.ptr), i_m, i_k,
                                                 scratch_ptr, scratch_sz, env.timing.stream, fixed),
                           "act_fp8_bf16(gate_d)");
            };
            auto run_fused = [&]() {
                warp_check(kernels::rmsnorm_act_fp8_bf16(
                               static_cast<const __nv_bfloat16*>(x_bf16.ptr), norm_w.ptr,
                               kernels::WarpElemDType::BF16, static_cast<uint8_t*>(fp8_codes.ptr),
                               static_cast<float*>(fp8_scale_dev.ptr), i_m, i_k, kRmsNormEps,
                               scratch_ptr, scratch_sz, env.timing.stream, kRmsNormWeightOffset,
                               fixed),
                           "rmsnorm_act_fp8_bf16(gate_d)");
            };

            std::vector<double> unfused_ms;
            std::vector<double> fused_ms;
            CaseTelemetry tel;
            measure_interleaved_ab(env.timing, true, run_unfused, run_fused, unfused_ms, fused_ms,
                                   tel);

            const BenchStats fused_stats = compute_stats(fused_ms);
            const std::string tag = is_static ? "static" : "dyn";
            cases_out.push_back(make_bench_case(
                "gemm_sm120a_rmsnorm_act_fp8_" + tag + suffix, "epilogue_latency", "ms",
                "lower_is_better", fused_stats, tel,
                compute_bw_mbu_pct(fp8_fused_bytes, fused_stats.p50, env.roofline)));
            cases_out.push_back(make_paired_speedup_case(
                kSuiteName, "gemm_sm120a_rmsnorm_act_fp8_" + tag + "_speedup" + suffix,
                "fusion_speedup", unfused_ms, fused_ms, tel));
        };

        const kernels::Nvfp4ActScratchLayout nv_lo = kernels::nvfp4_act_scratch_layout(i_m, i_k);
        const Nvfp4ActSlicePtrs nv = slice_nvfp4_act_scratch(nv_scratch.ptr, nv_lo);
        auto run_nvfp4_pair = [&](bool is_static) {
            const float fixed = is_static ? fixed_nvfp4_gs : 0.0F;
            void* scratch_ptr = is_static ? nullptr : nv.amax_scratch;
            const size_t scratch_sz = is_static ? 0U : kernels::kActAmaxScratchBytes;
            auto run_unfused = [&]() {
                warp_check(
                    kernels::rmsnorm_bf16_to_bf16(static_cast<const __nv_bfloat16*>(x_bf16.ptr),
                                                  norm_w.ptr, kernels::WarpElemDType::BF16, true,
                                                  static_cast<__nv_bfloat16*>(mid_bf16.ptr), i_m,
                                                  static_cast<int>(k_dim), kRmsNormEps,
                                                  env.timing.stream, kRmsNormWeightOffset),
                    "rmsnorm_bf16_to_bf16(gate_d nvfp4)");
                warp_check(kernels::act_nvfp4_g16_bf16(
                               static_cast<const __nv_bfloat16*>(mid_bf16.ptr), nv.codes, nv.scales,
                               nullptr, nv.alpha, 1.0F, i_m, i_k, scratch_ptr, scratch_sz,
                               env.timing.stream, fixed),
                           "act_nvfp4_g16_bf16(gate_d)");
            };
            auto run_fused = [&]() {
                warp_check(kernels::rmsnorm_act_nvfp4_g16_bf16(
                               static_cast<const __nv_bfloat16*>(x_bf16.ptr), norm_w.ptr,
                               kernels::WarpElemDType::BF16, nv.codes, nv.scales, nullptr, nv.alpha,
                               1.0F, i_m, i_k, kRmsNormEps, scratch_ptr, scratch_sz,
                               env.timing.stream, kRmsNormWeightOffset, fixed),
                           "rmsnorm_act_nvfp4_g16_bf16(gate_d)");
            };

            std::vector<double> unfused_ms;
            std::vector<double> fused_ms;
            CaseTelemetry tel;
            measure_interleaved_ab(env.timing, true, run_unfused, run_fused, unfused_ms, fused_ms,
                                   tel);

            const BenchStats fused_stats = compute_stats(fused_ms);
            const std::string tag = is_static ? "static" : "dyn";
            cases_out.push_back(make_bench_case(
                "gemm_sm120a_rmsnorm_act_nvfp4_" + tag + suffix, "epilogue_latency", "ms",
                "lower_is_better", fused_stats, tel,
                compute_bw_mbu_pct(nvfp4_fused_bytes, fused_stats.p50, env.roofline)));
            cases_out.push_back(make_paired_speedup_case(
                kSuiteName, "gemm_sm120a_rmsnorm_act_nvfp4_" + tag + "_speedup" + suffix,
                "fusion_speedup", unfused_ms, fused_ms, tel));
        };

        run_fp8_pair(false);
        run_fp8_pair(true);
        run_nvfp4_pair(false);
        run_nvfp4_pair(true);
    }
}

void benchmark_pdl_mlp_graph(const Sm120aBenchEnv& env, const ScopedDeviceMem& norm_w,
                             const Nvfp4DeviceWeight& w_gu, const Nvfp4DeviceWeight& w_dn,
                             std::span<const uint64_t> m_values,
                             std::vector<BenchCase>& cases_out) {
    const uint64_t ffn_dim = w_dn.k;
    const uint64_t k_dim = w_dn.n;
    const uint64_t max_m = max_in_span(m_values);

    const CublasLtAlgoKey dn_dev_key{
        .precision = CublasLtPrecision::NVFP4,
        .n = k_dim,
        .k = ffn_dim,
        .regime = CublasLtRegime::Prefill,
        .output_dtype = CublasLtOutputDtype::BF16,
        .output_layout = CublasLtOutputLayout::RowMajor,
        .pointer_mode = CublasLtPointerMode::Device,
    };
    prepare_cublaslt_key_once(env, dn_dev_key, w_dn.codes.ptr, w_dn.scales.ptr);

    const ScopedDeviceMem x_bf16(static_cast<size_t>(max_m * k_dim * sizeof(__nv_bfloat16)));
    const ScopedDeviceMem mid_bf16(static_cast<size_t>(max_m * ffn_dim * sizeof(__nv_bfloat16)));
    const ScopedDeviceMem out_bf16(static_cast<size_t>(max_m * k_dim * sizeof(__nv_bfloat16)));
    const kernels::Nvfp4ActScratchLayout max_a1_lo =
        kernels::nvfp4_act_scratch_layout(static_cast<int64_t>(max_m), static_cast<int64_t>(k_dim));
    const kernels::Nvfp4ActScratchLayout max_a2_lo = kernels::nvfp4_act_scratch_layout(
        static_cast<int64_t>(max_m), static_cast<int64_t>(ffn_dim));
    const ScopedDeviceMem a1_scratch(max_a1_lo.total_bytes);
    const ScopedDeviceMem a2_scratch(max_a2_lo.total_bytes);

    fill_bf16_device(static_cast<__nv_bfloat16*>(x_bf16.ptr), static_cast<size_t>(max_m * k_dim),
                     -0.5F, 1.0F, 5337U, env.timing.stream);
    cuda_check(cudaMemsetAsync(mid_bf16.ptr, 0, mid_bf16.bytes, env.timing.stream),
               "cudaMemsetAsync(pdl mid)");
    cuda_check(cudaMemsetAsync(out_bf16.ptr, 0, out_bf16.bytes, env.timing.stream),
               "cudaMemsetAsync(pdl out)");
    cuda_check(cudaStreamSynchronize(env.timing.stream), "cudaStreamSynchronize(pdl mlp init)");

    const uint64_t mlp_weight_bytes =
        w_gu.codes.bytes + w_gu.scales.bytes + w_dn.codes.bytes + w_dn.scales.bytes;

    for (const uint64_t m : m_values) {
        const auto i_m = static_cast<int64_t>(m);
        const auto i_ffn = static_cast<int64_t>(ffn_dim);
        const auto i_k = static_cast<int64_t>(k_dim);
        const kernels::Nvfp4ActScratchLayout a1_lo = kernels::nvfp4_act_scratch_layout(i_m, i_k);
        const kernels::Nvfp4ActScratchLayout a2_lo = kernels::nvfp4_act_scratch_layout(i_m, i_ffn);
        const Nvfp4ActSlicePtrs a1 = slice_nvfp4_act_scratch(a1_scratch.ptr, a1_lo);
        const Nvfp4ActSlicePtrs a2 = slice_nvfp4_act_scratch(a2_scratch.ptr, a2_lo);

        const CublasLtOperands dn_ops{
            .m = m,
            .weight = static_cast<const std::byte*>(w_dn.codes.ptr),
            .activation = reinterpret_cast<const std::byte*>(a2.codes),
            .output = static_cast<std::byte*>(out_bf16.ptr),
            .residual = nullptr,
            .weight_scales = static_cast<const std::byte*>(w_dn.scales.ptr),
            .activation_scales = reinterpret_cast<const std::byte*>(a2.scales),
            .alpha = 1.0F,
            .beta = 0.0F,
            .alpha_dev = a2.alpha,
            .beta_dev = env.beta_zero_dev,
        };

        auto record_chain = [&]() {
            warp_check(kernels::rmsnorm_act_nvfp4_g16_bf16(
                           static_cast<const __nv_bfloat16*>(x_bf16.ptr), norm_w.ptr,
                           kernels::WarpElemDType::BF16, a1.codes, a1.scales, nullptr, a1.alpha,
                           w_gu.global_scale, i_m, i_k, kRmsNormEps, a1.amax_scratch,
                           kernels::kActAmaxScratchBytes, env.timing.stream, kRmsNormWeightOffset),
                       "pdl rmsnorm_act_nvfp4_g16_bf16");
            warp_check(kernels::nvfp4_gate_up_swiglu_bf16(
                           a1.codes, a1.scales, static_cast<const uint8_t*>(w_gu.codes.ptr),
                           static_cast<const uint8_t*>(w_gu.scales.ptr), a1.alpha,
                           static_cast<__nv_bfloat16*>(mid_bf16.ptr), i_m, i_ffn, i_k,
                           env.timing.stream),
                       "pdl nvfp4_gate_up_swiglu_bf16");
            warp_check(kernels::act_nvfp4_g16_bf16(
                           static_cast<const __nv_bfloat16*>(mid_bf16.ptr), a2.codes, a2.scales,
                           nullptr, a2.alpha, w_dn.global_scale, i_m, i_ffn, a2.amax_scratch,
                           kernels::kActAmaxScratchBytes, env.timing.stream),
                       "pdl act_nvfp4_g16_bf16");
            warp_check(env.executor.execute(env.pipeline, dn_dev_key, dn_ops, env.timing.stream),
                       "pdl CublasLtExecutor::execute(NVFP4)");
        };

        ScopedCudaGraphExec graph_exec;
        capture_pdl_graph(env.timing.stream, true, record_chain, graph_exec);

        auto replay_graph = [&]() {
            cuda_check(cudaGraphLaunch(graph_exec.exec, env.timing.stream),
                       "cudaGraphLaunch(pdl mlp)");
        };

        const bool flush_l2 = (mlp_weight_bytes <= 2ULL * env.ctx.probe_res.l2_cache_bytes) ||
                              (m <= kL2FlushTokenThreshold);
        CaseTelemetry telemetry;
        const std::vector<double> samples =
            measure_timed_case(env.timing, flush_l2, replay_graph, telemetry);
        const BenchStats stats = compute_stats(samples);

        const uint64_t total_bytes =
            mlp_weight_bytes + (k_dim * sizeof(__nv_bfloat16)) + (2ULL * m * k_dim * 2ULL);
        const double mlp_flops = 6.0 * static_cast<double>(m) * static_cast<double>(ffn_dim) *
                                 static_cast<double>(k_dim);
        cases_out.push_back(
            make_bench_case("gemm_sm120a_pdl_mlp_graph_m" + std::to_string(m), "pdl_graph_latency",
                            "ms", "lower_is_better", stats, telemetry,
                            compute_bw_mbu_pct(total_bytes, stats.p50, env.roofline),
                            compute_mfu_pct(mlp_flops, stats.p50, env.roofline.nvfp4_tflops)));
    }
}

void benchmark_readout_bf16(const Sm120aBenchEnv& env, const WarpFile& file,
                            const WarpTensorIndex& index, std::span<const uint64_t> m_values,
                            std::vector<BenchCase>& cases_out) {
    const std::optional<GemmShape> readout_shape = extract_readout_shape(index);
    if (!readout_shape.has_value()) {
        return;
    }
    const WarpTensorDesc* desc =
        find_representative_tensor(index, "readout", WarpCodec::BF16, *readout_shape);
    if (desc == nullptr) {
        return;
    }

    const Bf16DeviceWeight weight = load_bf16_matrix_to_gpu(file, *desc);
    const uint64_t n = weight.n;
    const uint64_t k = weight.k;
    const uint64_t max_m = max_in_span(m_values);

    const CublasLtAlgoKey decode_key{
        .precision = CublasLtPrecision::BF16,
        .n = n,
        .k = k,
        .regime = CublasLtRegime::Decode,
        .output_dtype = CublasLtOutputDtype::BF16,
        .output_layout = CublasLtOutputLayout::RowMajor,
        .pointer_mode = CublasLtPointerMode::Host,
    };
    const CublasLtAlgoKey prefill_key{
        .precision = CublasLtPrecision::BF16,
        .n = n,
        .k = k,
        .regime = CublasLtRegime::Prefill,
        .output_dtype = CublasLtOutputDtype::BF16,
        .output_layout = CublasLtOutputLayout::RowMajor,
        .pointer_mode = CublasLtPointerMode::Host,
    };
    if (std::ranges::any_of(m_values, [](uint64_t m) { return m <= 16ULL; })) {
        prepare_cublaslt_key_once(env, decode_key, weight.data.ptr, nullptr);
    }
    if (std::ranges::any_of(m_values, [](uint64_t m) { return m > 16ULL; })) {
        prepare_cublaslt_key_once(env, prefill_key, weight.data.ptr, nullptr);
    }

    const ScopedDeviceMem act_bf16(static_cast<size_t>(max_m * k * sizeof(__nv_bfloat16)));
    const ScopedDeviceMem out_bf16(static_cast<size_t>(max_m * n * sizeof(__nv_bfloat16)));
    fill_bf16_device(static_cast<__nv_bfloat16*>(act_bf16.ptr), static_cast<size_t>(max_m * k),
                     -0.5F, 1.0F, 6337U, env.timing.stream);
    cuda_check(cudaMemsetAsync(out_bf16.ptr, 0, out_bf16.bytes, env.timing.stream),
               "cudaMemsetAsync(readout out)");
    cuda_check(cudaStreamSynchronize(env.timing.stream), "cudaStreamSynchronize(readout init)");

    for (const uint64_t m : m_values) {
        const CublasLtAlgoKey& active_key = (m <= 16ULL) ? decode_key : prefill_key;
        const bool need_l2_flush = (weight.data.bytes <= 2ULL * env.ctx.probe_res.l2_cache_bytes) ||
                                   (m <= kL2FlushTokenThreshold);
        const CublasLtOperands ops{
            .m = m,
            .weight = static_cast<const std::byte*>(weight.data.ptr),
            .activation = static_cast<const std::byte*>(act_bf16.ptr),
            .output = static_cast<std::byte*>(out_bf16.ptr),
            .residual = nullptr,
            .weight_scales = nullptr,
            .activation_scales = nullptr,
            .alpha = 1.0F,
            .beta = 0.0F,
            .alpha_dev = nullptr,
            .beta_dev = nullptr,
        };
        auto launch_readout = [&]() {
            warp_check(env.executor.execute(env.pipeline, active_key, ops, env.timing.stream),
                       "CublasLtExecutor::execute(readout BF16)");
        };

        CaseTelemetry telemetry;
        const std::vector<double> samples =
            measure_timed_case(env.timing, need_l2_flush, launch_readout, telemetry);
        const BenchStats stats = compute_stats(samples);
        const GemmRefMetrics metrics =
            compute_gemm_ref_metrics(GemmRefPrecision::BF16, n, k, m, stats.p50, env.roofline);

        const std::string shape_suffix =
            "_n" + std::to_string(n) + "_k" + std::to_string(k) + "_m" + std::to_string(m);
        cases_out.push_back(make_bench_case("gemm_sm120a_readout_bf16" + shape_suffix,
                                            "gemm_latency", "ms", "lower_is_better", stats,
                                            telemetry, metrics.mbu_pct, metrics.mfu_pct));

        if (const auto ref_it = env.ref_p50.find("gemm_ref_bf16" + shape_suffix);
            ref_it != env.ref_p50.end()) {
            cases_out.push_back(make_ref_speedup_case(
                kSuiteName, "gemm_sm120a_readout_bf16_vs_ref" + shape_suffix,
                "speedup_vs_cublaslt_bf16", ref_it->second, samples, telemetry));
        }
    }
}

} // namespace

BenchResult run_gemm_sm120a_bench(const GemmSm120aBenchOptions& options) {
    const std::span<const uint64_t> nvfp4_m = options.m_values.empty()
                                                  ? std::span<const uint64_t>(kDefaultNvfp4MValues)
                                                  : std::span<const uint64_t>(options.m_values);
    const std::span<const uint64_t> fp8_m = options.m_values.empty()
                                                ? std::span<const uint64_t>(kDefaultFp8MValues)
                                                : std::span<const uint64_t>(options.m_values);
    const std::span<const uint64_t> gate_d_m = options.m_values.empty()
                                                   ? std::span<const uint64_t>(kDefaultGateDMValues)
                                                   : std::span<const uint64_t>(options.m_values);
    const std::span<const uint64_t> readout_m =
        options.m_values.empty() ? std::span<const uint64_t>(kDefaultReadoutMValues)
                                 : std::span<const uint64_t>(options.m_values);
    const std::vector<uint64_t> gate_b_m =
        select_prefill_m_subset(options.m_values, kDefaultGateBMValues);
    const std::vector<uint64_t> pdl_graph_m =
        select_prefill_m_subset(options.m_values, kDefaultPdlGraphMValues);

    validate_l1_gemm_options(options.device_index, options.warmup, options.iters, options.file_path,
                             nvfp4_m);

    StringMap<double> ref_p50;
    if (!options.reference_path.empty()) {
        ref_p50 = load_gemm_ref_p50_map(options.reference_path);
    }

    const OpenedBenchWarp opened = open_bench_warp(options.file_path);
    const std::vector<GemmShape> nvfp4_shapes = extract_nvfp4_gemm_shapes(opened.index);
    const std::vector<GemmShape> fp8_shapes = extract_fp8_gemm_shapes(opened.index);
    if (nvfp4_shapes.empty() && fp8_shapes.empty()) {
        throw std::runtime_error("no 2D dense NVFP4_PLANES or FP8 tensors found in .warp index");
    }

    const CublasLtSession& lt = CublasLtSession::shared();
    if (!lt.available()) {
        throw std::runtime_error("libcublasLt.so.13 is unavailable via dlopen");
    }

    const GpuBenchContext ctx(options.device_index);
    BenchResult result = ctx.make_result();
    result.model_id = opened.model_id;
    result.model_sha256 = opened.file.header_sha256_hex();

    const ProberRoofline roofline = result.prober_roofline.value_or(ProberRoofline{});
    const int sm_count = static_cast<int>(ctx.probe_res.sm_count);
    const kernels::Nvfp4GemmCalibration nvfp4_cal =
        kernels::default_nvfp4_gemm_calibration(sm_count);
    const kernels::Fp8GemmCalibration fp8_cal = kernels::default_fp8_gemm_calibration(sm_count);

    const ScopedCudaStream stream;
    const ScopedCudaEvent start_event;
    const ScopedCudaEvent stop_event;
    L2Flush l2_flush(ctx.probe_res.l2_cache_bytes);

    TierBudget budget{};
    budget.cublaslt_workspaces_bytes = ctx.probe_res.cublaslt_workspaces_bytes;
    budget.green_ctx_enabled = (ctx.probe_res.green_ctx_enabled != 0U);
    budget.green_ctx_p0_sms = ctx.probe_res.green_ctx_p0_sms;
    const CublasLtWorkspaceLayout ws_layout = derive_cublaslt_workspace_layout(budget);
    const ScopedDeviceMem workspace(static_cast<size_t>(ws_layout.per_workspace_bytes));
    cuda_check(cudaMemsetAsync(workspace.ptr, 0, workspace.bytes, stream.stream),
               "cudaMemsetAsync(cublaslt workspace)");

    CublasLtPipelineState pipeline;
    warp_check(pipeline.init(lt, static_cast<std::byte*>(workspace.ptr), workspace.bytes),
               "CublasLtPipelineState::init");
    CublasLtExecutor executor(lt);

    const ScopedDeviceMem beta_zero_dev(sizeof(float));
    const float zero_f32 = 0.0F;
    cuda_check(cudaMemcpyAsync(beta_zero_dev.ptr, &zero_f32, sizeof(zero_f32),
                               cudaMemcpyHostToDevice, stream.stream),
               "cudaMemcpyAsync(beta_zero)");
    cuda_check(cudaStreamSynchronize(stream.stream), "cudaStreamSynchronize(sm120a setup)");

    warp_check(kernels::nvfp4_gate_up_swiglu_prepare(), "nvfp4_gate_up_swiglu_prepare");
    warp_check(kernels::nvfp4_w4a16_window_prepare(kWindowPrepareMaxM),
               "nvfp4_w4a16_window_prepare");
    warp_check(kernels::fp8_w8a16_window_prepare(kWindowPrepareMaxM), "fp8_w8a16_window_prepare");

    const Sm120aBenchEnv env{
        .ctx = ctx,
        .roofline = roofline,
        .nvfp4_cal = nvfp4_cal,
        .fp8_cal = fp8_cal,
        .ref_p50 = ref_p50,
        .timing =
            L1TimingEnv{
                .ctx = ctx,
                .l2_flush = l2_flush,
                .stream = stream.stream,
                .start_event = start_event.event,
                .stop_event = stop_event.event,
                .warmup = options.warmup,
                .iters = options.iters,
            },
        .pipeline = pipeline,
        .executor = executor,
        .beta_zero_dev = static_cast<const float*>(beta_zero_dev.ptr),
    };

    benchmark_nvfp4_shape_sweep(env, opened.file, opened.index, nvfp4_shapes, nvfp4_m,
                                result.cases);
    benchmark_fp8_shape_sweep(env, opened.file, opened.index, fp8_shapes, fp8_m, result.cases);

    const MlpTensorPair mlp_pair = find_mlp_tensor_pair(opened.index);
    uint64_t hidden_dim = 0ULL;
    if (mlp_pair.valid()) {
        hidden_dim = mlp_pair.k_dim;
    } else if (!nvfp4_shapes.empty()) {
        hidden_dim = nvfp4_shapes.front().k;
    } else if (!fp8_shapes.empty()) {
        hidden_dim = fp8_shapes.front().k;
    }

    if (mlp_pair.valid()) {
        const Nvfp4DeviceWeight w_gu = load_fused_gate_up_to_gpu(opened.file, mlp_pair);
        const Nvfp4DeviceWeight w_dn = load_nvfp4_weight_to_gpu(opened.file, *mlp_pair.down);
        const ScopedDeviceMem norm_w =
            load_norm_weight_to_gpu(opened.file, opened.index, hidden_dim, stream.stream);

        benchmark_gate_b_mlp_fusion(env, w_gu, w_dn, gate_b_m, result.cases);
        benchmark_gate_d_rmsnorm_fusion(env, norm_w, hidden_dim, gate_d_m, result.cases);
        benchmark_pdl_mlp_graph(env, norm_w, w_gu, w_dn, pdl_graph_m, result.cases);
    } else if (hidden_dim > 0ULL) {
        const ScopedDeviceMem norm_w =
            load_norm_weight_to_gpu(opened.file, opened.index, hidden_dim, stream.stream);
        benchmark_gate_d_rmsnorm_fusion(env, norm_w, hidden_dim, gate_d_m, result.cases);
    }

    benchmark_readout_bf16(env, opened.file, opened.index, readout_m, result.cases);

    if (result.cases.empty()) {
        throw std::runtime_error("gemm_sm120a produced zero valid benchmark cases");
    }

    finalize_result_telemetry(result);
    return result;
}

} // namespace warp
