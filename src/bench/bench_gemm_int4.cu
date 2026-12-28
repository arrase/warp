#include "bench.hpp"
#include "bench_gpu_common.cuh"
#include "l2_flush.hpp"
#include "warp/cublaslt.hpp"
#include "warp/cublaslt_executor.hpp"
#include "warp/kernels/elementwise.hpp"
#include "warp/kernels/int4_gemm.hpp"
#include "warp/kernels/quantize.hpp"
#include "warp/warp_format.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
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
using bench_detail::fill_f32_device;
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

constexpr std::string_view kSuiteName = "gemm_int4";
constexpr uint64_t kL2FlushTokenThreshold = 64ULL;
constexpr std::array<uint64_t, 9> kDefaultMValues{
    1ULL, 2ULL, 4ULL, 8ULL, 16ULL, 32ULL, 64ULL, 512ULL, 4096ULL,
};
constexpr std::array<uint64_t, 2> kGateDMValues{512ULL, 4096ULL};
constexpr int64_t kGateDGegluN = 15360LL;
constexpr int64_t kGateDRmsNormE = 3840LL;
constexpr float kRmsNormEps = 1e-6F;
constexpr uint64_t kLmHeadQuantChunkRows = 16384ULL;

struct Int4DeviceWeight {
    ScopedDeviceMem codes;
    ScopedDeviceMem scales;
    uint64_t n = 0ULL;
    uint64_t k = 0ULL;
};

struct Int4BenchEnv {
    const GpuBenchContext& ctx;
    const ProberRoofline& roofline;
    const kernels::Int4GemmCalibration& cal;
    const StringMap<double>& ref_p50;
    L1TimingEnv timing;
};

const WarpTensorDesc* find_representative_int4_tensor(const WarpTensorIndex& index,
                                                      GemmShape shape) noexcept {
    for (const WarpTensorDesc& tensor : index.tensors) {
        if (tensor.section == "dense" && tensor.codec == WarpCodec::INT4_SYM_G32 &&
            tensor.shape.size() == 2U && tensor.shape[0] == shape.n && tensor.shape[1] == shape.k) {
            return &tensor;
        }
    }
    return nullptr;
}

const WarpTensorDesc* find_lm_head_tensor(const WarpTensorIndex& index) noexcept {
    const WarpTensorDesc* embed_tokens = nullptr;
    const WarpTensorDesc* first_embedding = nullptr;
    for (const WarpTensorDesc& tensor : index.tensors) {
        if (tensor.shape.size() != 2U || tensor.shape[0] == 0ULL || tensor.shape[1] == 0ULL) {
            continue;
        }
        const bool in_embeddings = (tensor.section == "embeddings");
        if (tensor.section != "dense" && !in_embeddings) {
            continue;
        }
        if (tensor.name.find("lm_head") != std::string::npos) {
            return &tensor;
        }
        if (!in_embeddings) {
            continue;
        }
        if (embed_tokens == nullptr && tensor.name.find("embed_tokens") != std::string::npos) {
            embed_tokens = &tensor;
        }
        if (first_embedding == nullptr) {
            first_embedding = &tensor;
        }
    }
    return (embed_tokens != nullptr) ? embed_tokens : first_embedding;
}

Int4DeviceWeight load_int4_weight_to_gpu(const WarpFile& file, const WarpTensorDesc& desc) {
    const SectionEntry* section = file.find_section(desc.section);
    if (section == nullptr) {
        throw std::runtime_error("missing .warp section '" + desc.section + "'");
    }
    const uint64_t n = desc.shape[0];
    const uint64_t k = desc.shape[1];
    const uint64_t expected_codes = int4_sym_g32_codes_bytes(n, k);
    const uint64_t expected_scales = int4_sym_g32_scales_bytes(n, k);
    if (desc.data_size != expected_codes || desc.scales_size != expected_scales) {
        throw std::runtime_error("INT4_SYM_G32 tensor '" + desc.name +
                                 "' byte sizes do not match shape");
    }

    std::vector<std::byte> host_codes(static_cast<size_t>(expected_codes));
    const auto codes_read = file.read_range_into(section->offset + desc.data_offset, expected_codes,
                                                 host_codes.data(), 1U, WarpReadMode::BufferedOnly);
    if (!codes_read.ok()) {
        throw std::runtime_error("failed to read INT4 codes for '" + desc.name +
                                 "': " + codes_read.error);
    }

    std::vector<std::byte> host_scales(static_cast<size_t>(expected_scales));
    const auto scales_read =
        file.read_range_into(section->offset + desc.scales_offset, expected_scales,
                             host_scales.data(), 1U, WarpReadMode::BufferedOnly);
    if (!scales_read.ok()) {
        throw std::runtime_error("failed to read INT4 scales for '" + desc.name +
                                 "': " + scales_read.error);
    }

    Int4DeviceWeight weight;
    weight.n = n;
    weight.k = k;
    weight.codes = ScopedDeviceMem(host_codes.size());
    weight.scales = ScopedDeviceMem(host_scales.size());
    cuda_check(
        cudaMemcpy(weight.codes.ptr, host_codes.data(), host_codes.size(), cudaMemcpyHostToDevice),
        "cudaMemcpy(int4 codes)");
    cuda_check(cudaMemcpy(weight.scales.ptr, host_scales.data(), host_scales.size(),
                          cudaMemcpyHostToDevice),
               "cudaMemcpy(int4 scales)");
    return weight;
}

BenchCase make_bench_case(std::string id, std::string metric, std::string unit,
                          std::string direction, const BenchStats& stats,
                          const CaseTelemetry& telemetry,
                          std::optional<double> mbu_pct = std::nullopt,
                          std::optional<double> mfu_pct = std::nullopt) {
    return make_l1_bench_case(kSuiteName, std::move(id), std::move(metric), std::move(unit),
                              std::move(direction), stats, telemetry, mbu_pct, mfu_pct);
}

void benchmark_int4_shape_sweep(const Int4BenchEnv& env, const WarpFile& file,
                                const WarpTensorIndex& index, std::span<const GemmShape> shapes,
                                std::span<const uint64_t> m_values,
                                std::vector<BenchCase>& cases_out) {
    uint64_t max_m = 0ULL;
    for (uint64_t m : m_values) {
        max_m = std::max(max_m, m);
    }

    for (const GemmShape shape : shapes) {
        if ((shape.n % static_cast<uint64_t>(kernels::kInt4GemmRowAlign)) != 0ULL ||
            (shape.k % static_cast<uint64_t>(kernels::kInt4GemmKAlign)) != 0ULL) {
            continue;
        }
        const WarpTensorDesc* desc = find_representative_int4_tensor(index, shape);
        if (desc == nullptr) {
            continue;
        }

        const Int4DeviceWeight weight = load_int4_weight_to_gpu(file, *desc);
        const ScopedDeviceMem act_buf(static_cast<size_t>(max_m * shape.k * sizeof(__nv_bfloat16)));
        const ScopedDeviceMem out_buf(static_cast<size_t>(max_m * shape.n * sizeof(__nv_bfloat16)));

        size_t max_scratch = 0U;
        for (uint64_t m : m_values) {
            max_scratch = std::max(
                max_scratch, kernels::int4_gemm_scratch_bytes(env.cal, static_cast<int64_t>(m),
                                                              static_cast<int64_t>(shape.n),
                                                              static_cast<int64_t>(shape.k)));
        }
        const ScopedDeviceMem scratch_buf(max_scratch);

        fill_bf16_device(static_cast<__nv_bfloat16*>(act_buf.ptr),
                         static_cast<size_t>(max_m * shape.k), -0.5F, 1.0F, 1337U,
                         env.timing.stream);
        cuda_check(cudaMemsetAsync(out_buf.ptr, 0, out_buf.bytes, env.timing.stream),
                   "cudaMemsetAsync(out_buf)");
        cuda_check(cudaStreamSynchronize(env.timing.stream), "cudaStreamSynchronize(shape init)");

        const uint64_t weight_total_bytes = weight.codes.bytes + weight.scales.bytes;
        for (const uint64_t m : m_values) {
            const auto i_m = static_cast<int64_t>(m);
            const auto i_n = static_cast<int64_t>(shape.n);
            const auto i_k = static_cast<int64_t>(shape.k);
            const size_t scratch_needed = kernels::int4_gemm_scratch_bytes(env.cal, i_m, i_n, i_k);
            const bool w4a8_regime = (kernels::select_int4_gemm_regime(env.cal, i_m, i_n, i_k) ==
                                      kernels::Int4GemmRegime::PrefillW4A8);
            const bool need_l2_flush =
                (weight_total_bytes <= 2ULL * env.ctx.probe_res.l2_cache_bytes) ||
                (m <= kL2FlushTokenThreshold);

            auto launch_gemm = [&]() {
                warp_check(kernels::int4_sym_g32_gemm_bf16(
                               static_cast<const __nv_bfloat16*>(act_buf.ptr),
                               static_cast<const uint8_t*>(weight.codes.ptr),
                               static_cast<const uint16_t*>(weight.scales.ptr),
                               static_cast<__nv_bfloat16*>(out_buf.ptr), i_m, i_n, i_k, env.cal,
                               scratch_buf.ptr, scratch_needed, env.timing.stream),
                           "int4_sym_g32_gemm_bf16");
            };

            CaseTelemetry telemetry;
            const std::vector<double> samples =
                measure_timed_case(env.timing, need_l2_flush, launch_gemm, telemetry);
            const BenchStats stats = compute_stats(samples);
            const GemmRefMetrics metrics = compute_int4_gemm_metrics(
                shape.n, shape.k, m, w4a8_regime, stats.p50, env.roofline);

            const std::string shape_suffix = "_n" + std::to_string(shape.n) + "_k" +
                                             std::to_string(shape.k) + "_m" + std::to_string(m);
            cases_out.push_back(make_bench_case("gemm_int4" + shape_suffix, "gemm_latency", "ms",
                                                "lower_is_better", stats, telemetry,
                                                metrics.mbu_pct, metrics.mfu_pct));

            if (const auto bf16_it = env.ref_p50.find("gemm_ref_bf16" + shape_suffix);
                bf16_it != env.ref_p50.end()) {
                cases_out.push_back(make_ref_speedup_case(
                    kSuiteName, "gemm_int4_vs_bf16" + shape_suffix, "speedup_vs_cublaslt_bf16",
                    bf16_it->second, samples, telemetry));
            }
            if (m == 512ULL || m == 4096ULL) {
                if (const auto fp8_it = env.ref_p50.find("gemm_ref_fp8" + shape_suffix);
                    fp8_it != env.ref_p50.end()) {
                    cases_out.push_back(make_ref_speedup_case(
                        kSuiteName, "gemm_int4_vs_fp8" + shape_suffix, "speedup_vs_cublaslt_fp8",
                        fp8_it->second, samples, telemetry));
                }
            }
        }
    }
}

void measure_pdl_gemma4_swa_chain(const Int4BenchEnv& env, const WarpFile& file,
                                  const WarpTensorDesc& qkv_desc, const WarpTensorDesc& o_desc,
                                  const WarpTensorDesc& gate_up_desc,
                                  const WarpTensorDesc& down_desc,
                                  std::vector<double>& plain_samples,
                                  std::vector<double>& pdl_samples, CaseTelemetry& telemetry) {
    constexpr int64_t kE = 3840LL;
    constexpr int64_t kQkvN = 8192LL;
    constexpr int64_t kOIn = 4096LL;
    constexpr int64_t kGateUpN = 30720LL;
    constexpr int64_t kFfnN = 15360LL;
    constexpr int kHeadDim = 256;
    constexpr int kRotaryPairs = 128;
    constexpr int64_t kMaxPos = 4096LL;
    const int sm_count = static_cast<int>(env.ctx.probe_res.sm_count);

    const Int4DeviceWeight w_qkv = load_int4_weight_to_gpu(file, qkv_desc);
    const Int4DeviceWeight w_o = load_int4_weight_to_gpu(file, o_desc);
    const Int4DeviceWeight w_gate_up = load_int4_weight_to_gpu(file, gate_up_desc);
    const Int4DeviceWeight w_down = load_int4_weight_to_gpu(file, down_desc);

    const ScopedDeviceMem residual(static_cast<size_t>(kE) * sizeof(float));
    const ScopedDeviceMem norm_w(static_cast<size_t>(kE) * sizeof(__nv_bfloat16));
    const ScopedDeviceMem qk_norm_w(static_cast<size_t>(kHeadDim) * sizeof(__nv_bfloat16));
    const ScopedDeviceMem layer_scalar(sizeof(__nv_bfloat16));
    const ScopedDeviceMem act_e(static_cast<size_t>(kE) * sizeof(__nv_bfloat16));
    const ScopedDeviceMem qkv_out(static_cast<size_t>(kQkvN) * sizeof(__nv_bfloat16));
    const ScopedDeviceMem q_normed(static_cast<size_t>(kOIn) * sizeof(__nv_bfloat16));
    const ScopedDeviceMem k_normed(static_cast<size_t>(2048LL) * sizeof(__nv_bfloat16));
    const ScopedDeviceMem v_normed(static_cast<size_t>(2048LL) * sizeof(__nv_bfloat16));
    const ScopedDeviceMem o_out(static_cast<size_t>(kE) * sizeof(__nv_bfloat16));
    const ScopedDeviceMem gate_up_out(static_cast<size_t>(kGateUpN) * sizeof(__nv_bfloat16));
    const ScopedDeviceMem ffn_act(static_cast<size_t>(kFfnN) * sizeof(__nv_bfloat16));
    const ScopedDeviceMem down_out(static_cast<size_t>(kE) * sizeof(__nv_bfloat16));

    std::vector<float> host_rope_lo(kernels::rope_lo_floats(kRotaryPairs));
    std::vector<float> host_rope_hi(kernels::rope_hi_floats(kRotaryPairs, kMaxPos));
    warp_check(kernels::build_rope_table(kHeadDim, kRotaryPairs, 10000.0, kMaxPos, host_rope_lo,
                                         host_rope_hi),
               "build_rope_table");
    const ScopedDeviceMem rope_lo(host_rope_lo.size() * sizeof(float));
    const ScopedDeviceMem rope_hi(host_rope_hi.size() * sizeof(float));
    const ScopedDeviceMem positions(sizeof(int32_t));
    const int32_t pos0 = 42;
    const __nv_bfloat16 scalar_val = __float2bfloat16(0.5F);
    cuda_check(cudaMemcpy(rope_lo.ptr, host_rope_lo.data(), rope_lo.bytes, cudaMemcpyHostToDevice),
               "cudaMemcpy(rope_lo)");
    cuda_check(cudaMemcpy(rope_hi.ptr, host_rope_hi.data(), rope_hi.bytes, cudaMemcpyHostToDevice),
               "cudaMemcpy(rope_hi)");
    cuda_check(cudaMemcpy(positions.ptr, &pos0, sizeof(pos0), cudaMemcpyHostToDevice),
               "cudaMemcpy(positions)");
    cuda_check(
        cudaMemcpy(layer_scalar.ptr, &scalar_val, sizeof(scalar_val), cudaMemcpyHostToDevice),
        "cudaMemcpy(layer_scalar)");

    fill_f32_device(static_cast<float*>(residual.ptr), static_cast<size_t>(kE), -1.0F, 2.0F, 101U,
                    env.timing.stream);
    fill_bf16_device(static_cast<__nv_bfloat16*>(norm_w.ptr), static_cast<size_t>(kE), 0.75F, 0.5F,
                     102U, env.timing.stream);
    fill_bf16_device(static_cast<__nv_bfloat16*>(qk_norm_w.ptr), static_cast<size_t>(kHeadDim),
                     0.75F, 0.5F, 103U, env.timing.stream);

    const size_t scratch_bytes =
        std::max({kernels::w4a16_decode_scratch_bytes(1LL, kQkvN, kE, sm_count),
                  kernels::w4a16_decode_scratch_bytes(1LL, kE, kOIn, sm_count),
                  kernels::w4a16_decode_scratch_bytes(1LL, kGateUpN, kE, sm_count),
                  kernels::w4a16_decode_scratch_bytes(1LL, kE, kFfnN, sm_count)});
    const ScopedDeviceMem scratch(scratch_bytes);
    cuda_check(cudaStreamSynchronize(env.timing.stream), "cudaStreamSynchronize(pdl init)");

    const kernels::RopeTab rope_tab{
        .lo = static_cast<const float*>(rope_lo.ptr),
        .hi = static_cast<const float*>(rope_hi.ptr),
        .head_dim = kHeadDim,
        .rotary_pairs = kRotaryPairs,
        .max_positions = kMaxPos,
    };

    auto record_chain = [&]() {
        auto* res_f32 = static_cast<float*>(residual.ptr);
        auto* act_bf16 = static_cast<__nv_bfloat16*>(act_e.ptr);
        auto* qkv_bf16 = static_cast<__nv_bfloat16*>(qkv_out.ptr);
        auto* q_bf16 = static_cast<__nv_bfloat16*>(q_normed.ptr);
        auto* k_bf16 = static_cast<__nv_bfloat16*>(k_normed.ptr);
        auto* v_bf16 = static_cast<__nv_bfloat16*>(v_normed.ptr);
        auto* o_bf16 = static_cast<__nv_bfloat16*>(o_out.ptr);
        auto* gu_bf16 = static_cast<__nv_bfloat16*>(gate_up_out.ptr);
        auto* ffn_bf16 = static_cast<__nv_bfloat16*>(ffn_act.ptr);
        auto* down_bf16 = static_cast<__nv_bfloat16*>(down_out.ptr);
        const auto* pos_i32 = static_cast<const int32_t*>(positions.ptr);

        warp_check(kernels::rmsnorm_f32_to_bf16(res_f32, norm_w.ptr, kernels::WarpElemDType::BF16,
                                                act_bf16, 1LL, static_cast<int>(kE), kRmsNormEps,
                                                env.timing.stream),
                   "pdl rmsnorm_f32_to_bf16(pre_attn)");
        warp_check(kernels::w4a16_decode_gemm_bf16(
                       act_bf16, static_cast<const uint8_t*>(w_qkv.codes.ptr),
                       static_cast<const uint16_t*>(w_qkv.scales.ptr), qkv_bf16, 1LL, kQkvN, kE,
                       sm_count, scratch.ptr, scratch.bytes, env.timing.stream),
                   "pdl w4a16(qkv)");
        warp_check(kernels::rmsnorm_bf16_to_bf16(qkv_bf16, qk_norm_w.ptr,
                                                 kernels::WarpElemDType::BF16, true, q_bf16, 16LL,
                                                 kHeadDim, kRmsNormEps, env.timing.stream),
                   "pdl rmsnorm(q)");
        warp_check(kernels::rmsnorm_bf16_to_bf16(qkv_bf16 + 4096, qk_norm_w.ptr,
                                                 kernels::WarpElemDType::BF16, true, k_bf16, 8LL,
                                                 kHeadDim, kRmsNormEps, env.timing.stream),
                   "pdl rmsnorm(k)");
        warp_check(kernels::rmsnorm_bf16_to_bf16(qkv_bf16 + 6144, nullptr,
                                                 kernels::WarpElemDType::BF16, false, v_bf16, 8LL,
                                                 kHeadDim, kRmsNormEps, env.timing.stream),
                   "pdl rmsnorm(v)");
        warp_check(kernels::rope_apply_bf16(q_bf16, pos_i32, rope_tab, 1LL, 16, kHeadDim,
                                            env.timing.stream),
                   "pdl rope(q)");
        warp_check(kernels::rope_apply_bf16(k_bf16, pos_i32, rope_tab, 1LL, 8, kHeadDim,
                                            env.timing.stream),
                   "pdl rope(k)");
        warp_check(kernels::w4a16_decode_gemm_bf16(
                       q_bf16, static_cast<const uint8_t*>(w_o.codes.ptr),
                       static_cast<const uint16_t*>(w_o.scales.ptr), o_bf16, 1LL, kE, kOIn,
                       sm_count, scratch.ptr, scratch.bytes, env.timing.stream),
                   "pdl w4a16(o)");
        warp_check(kernels::residual_add_rmsnorm(
                       res_f32, o_bf16, norm_w.ptr, kernels::WarpElemDType::BF16, 1LL,
                       static_cast<int>(kE), kRmsNormEps, env.timing.stream),
                   "pdl residual_add_rmsnorm");
        warp_check(kernels::rmsnorm_f32_to_bf16(res_f32, norm_w.ptr, kernels::WarpElemDType::BF16,
                                                act_bf16, 1LL, static_cast<int>(kE), kRmsNormEps,
                                                env.timing.stream),
                   "pdl rmsnorm_f32_to_bf16(pre_ffn)");
        warp_check(kernels::w4a16_decode_gemm_bf16(
                       act_bf16, static_cast<const uint8_t*>(w_gate_up.codes.ptr),
                       static_cast<const uint16_t*>(w_gate_up.scales.ptr), gu_bf16, 1LL, kGateUpN,
                       kE, sm_count, scratch.ptr, scratch.bytes, env.timing.stream),
                   "pdl w4a16(gate_up)");
        warp_check(kernels::geglu_bf16(gu_bf16, ffn_bf16, 1LL, kFfnN, env.timing.stream),
                   "pdl geglu");
        warp_check(kernels::w4a16_decode_gemm_bf16(
                       ffn_bf16, static_cast<const uint8_t*>(w_down.codes.ptr),
                       static_cast<const uint16_t*>(w_down.scales.ptr), down_bf16, 1LL, kE, kFfnN,
                       sm_count, scratch.ptr, scratch.bytes, env.timing.stream),
                   "pdl w4a16(down)");
        warp_check(kernels::residual_add_rmsnorm_scale_next_norm(
                       res_f32, down_bf16, norm_w.ptr, kernels::WarpElemDType::BF16,
                       layer_scalar.ptr, kernels::WarpElemDType::BF16, norm_w.ptr,
                       kernels::WarpElemDType::BF16, act_bf16, 1LL, static_cast<int>(kE),
                       kRmsNormEps, env.timing.stream),
                   "pdl residual_add_rmsnorm_scale_next_norm");
    };

    ScopedCudaGraphExec plain_exec;
    ScopedCudaGraphExec pdl_exec;
    capture_pdl_graph(env.timing.stream, false, record_chain, plain_exec);
    capture_pdl_graph(env.timing.stream, true, record_chain, pdl_exec);

    auto run_plain = [&]() {
        cuda_check(cudaGraphLaunch(plain_exec.exec, env.timing.stream), "cudaGraphLaunch(plain)");
    };
    auto run_pdl = [&]() {
        cuda_check(cudaGraphLaunch(pdl_exec.exec, env.timing.stream), "cudaGraphLaunch(pdl)");
    };
    measure_interleaved_ab(env.timing, true, run_plain, run_pdl, plain_samples, pdl_samples,
                           telemetry);
}

void measure_pdl_generic_chain(const Int4BenchEnv& env, const WarpFile& file,
                               const WarpTensorDesc& desc, std::vector<double>& plain_samples,
                               std::vector<double>& pdl_samples, CaseTelemetry& telemetry) {
    const int sm_count = static_cast<int>(env.ctx.probe_res.sm_count);
    const Int4DeviceWeight weight = load_int4_weight_to_gpu(file, desc);
    const auto n = static_cast<int64_t>(weight.n);
    const auto k = static_cast<int64_t>(weight.k);
    const ScopedDeviceMem residual(static_cast<size_t>(k) * sizeof(float));
    const ScopedDeviceMem norm_w(static_cast<size_t>(k) * sizeof(__nv_bfloat16));
    const ScopedDeviceMem act_buf(static_cast<size_t>(k) * sizeof(__nv_bfloat16));
    const ScopedDeviceMem out_buf(static_cast<size_t>(n) * sizeof(__nv_bfloat16));
    const ScopedDeviceMem out_normed(static_cast<size_t>(n) * sizeof(__nv_bfloat16));
    const ScopedDeviceMem scratch(kernels::w4a16_decode_scratch_bytes(1LL, n, k, sm_count));
    fill_f32_device(static_cast<float*>(residual.ptr), static_cast<size_t>(k), -1.0F, 2.0F, 201U,
                    env.timing.stream);
    fill_bf16_device(static_cast<__nv_bfloat16*>(norm_w.ptr), static_cast<size_t>(k), 0.75F, 0.5F,
                     202U, env.timing.stream);
    cuda_check(cudaStreamSynchronize(env.timing.stream),
               "cudaStreamSynchronize(pdl fallback init)");

    auto record_chain = [&]() {
        warp_check(kernels::rmsnorm_f32_to_bf16(
                       static_cast<const float*>(residual.ptr), norm_w.ptr,
                       kernels::WarpElemDType::BF16, static_cast<__nv_bfloat16*>(act_buf.ptr), 1LL,
                       static_cast<int>(k), kRmsNormEps, env.timing.stream),
                   "pdl fallback rmsnorm");
        warp_check(kernels::w4a16_decode_gemm_bf16(static_cast<const __nv_bfloat16*>(act_buf.ptr),
                                                   static_cast<const uint8_t*>(weight.codes.ptr),
                                                   static_cast<const uint16_t*>(weight.scales.ptr),
                                                   static_cast<__nv_bfloat16*>(out_buf.ptr), 1LL, n,
                                                   k, sm_count, scratch.ptr, scratch.bytes,
                                                   env.timing.stream),
                   "pdl fallback w4a16");
        warp_check(kernels::rmsnorm_bf16_to_bf16(static_cast<const __nv_bfloat16*>(out_buf.ptr),
                                                 nullptr, kernels::WarpElemDType::BF16, false,
                                                 static_cast<__nv_bfloat16*>(out_normed.ptr), 1LL,
                                                 static_cast<int>(n), kRmsNormEps,
                                                 env.timing.stream),
                   "pdl fallback post_norm");
    };

    ScopedCudaGraphExec plain_exec;
    ScopedCudaGraphExec pdl_exec;
    capture_pdl_graph(env.timing.stream, false, record_chain, plain_exec);
    capture_pdl_graph(env.timing.stream, true, record_chain, pdl_exec);

    auto run_plain = [&]() {
        cuda_check(cudaGraphLaunch(plain_exec.exec, env.timing.stream), "cudaGraphLaunch(plain)");
    };
    auto run_pdl = [&]() {
        cuda_check(cudaGraphLaunch(pdl_exec.exec, env.timing.stream), "cudaGraphLaunch(pdl)");
    };
    measure_interleaved_ab(env.timing, true, run_plain, run_pdl, plain_samples, pdl_samples,
                           telemetry);
}

void benchmark_pdl_decode_chain(const Int4BenchEnv& env, const WarpFile& file,
                                const WarpTensorIndex& index, std::span<const GemmShape> shapes,
                                std::vector<BenchCase>& cases_out) {
    const WarpTensorDesc* qkv_desc =
        find_representative_int4_tensor(index, GemmShape{.n = 8192ULL, .k = 3840ULL});
    const WarpTensorDesc* o_desc =
        find_representative_int4_tensor(index, GemmShape{.n = 3840ULL, .k = 4096ULL});
    const WarpTensorDesc* gate_up_desc =
        find_representative_int4_tensor(index, GemmShape{.n = 30720ULL, .k = 3840ULL});
    const WarpTensorDesc* down_desc =
        find_representative_int4_tensor(index, GemmShape{.n = 3840ULL, .k = 15360ULL});

    std::vector<double> plain_samples;
    std::vector<double> pdl_samples;
    CaseTelemetry telemetry;

    if (qkv_desc != nullptr && o_desc != nullptr && gate_up_desc != nullptr &&
        down_desc != nullptr) {
        measure_pdl_gemma4_swa_chain(env, file, *qkv_desc, *o_desc, *gate_up_desc, *down_desc,
                                     plain_samples, pdl_samples, telemetry);
    } else if (!shapes.empty()) {
        const WarpTensorDesc* desc = find_representative_int4_tensor(index, shapes.front());
        if (desc == nullptr) {
            return;
        }
        measure_pdl_generic_chain(env, file, *desc, plain_samples, pdl_samples, telemetry);
    } else {
        return;
    }

    cases_out.push_back(make_bench_case("gemm_int4_pdl_decode_plain_m1", "pdl_chain_latency", "ms",
                                        "lower_is_better", compute_stats(plain_samples),
                                        telemetry));
    cases_out.push_back(make_bench_case("gemm_int4_pdl_decode_enabled_m1", "pdl_chain_latency",
                                        "ms", "lower_is_better", compute_stats(pdl_samples),
                                        telemetry));
    cases_out.push_back(make_paired_speedup_case(kSuiteName, "gemm_int4_pdl_decode_speedup_m1",
                                                 "pdl_decode_speedup", plain_samples, pdl_samples,
                                                 telemetry));
}

void benchmark_gate_d_epilogues(const Int4BenchEnv& env, std::vector<BenchCase>& cases_out) {
    constexpr uint64_t kMaxM = kGateDMValues.back();

    // Gate D(b): geglu_q8_g32_bf16 vs geglu_bf16 + act_q8_g32_bf16 (N = 15360).
    {
        const ScopedDeviceMem gate_up(static_cast<size_t>(kMaxM) *
                                      static_cast<size_t>(2LL * kGateDGegluN) *
                                      sizeof(__nv_bfloat16));
        const ScopedDeviceMem intermediate(
            static_cast<size_t>(kMaxM) * static_cast<size_t>(kGateDGegluN) * sizeof(__nv_bfloat16));
        const ScopedDeviceMem codes_out(static_cast<size_t>(kMaxM) *
                                        static_cast<size_t>(kGateDGegluN));
        const ScopedDeviceMem scales_out(static_cast<size_t>(kMaxM) *
                                         static_cast<size_t>(kGateDGegluN / 32LL) * sizeof(float));

        fill_bf16_device(static_cast<__nv_bfloat16*>(gate_up.ptr),
                         static_cast<size_t>(kMaxM) * static_cast<size_t>(2LL * kGateDGegluN),
                         -1.0F, 2.0F, 301U, env.timing.stream);
        cuda_check(cudaStreamSynchronize(env.timing.stream),
                   "cudaStreamSynchronize(gate d geglu init)");

        for (const uint64_t m : kGateDMValues) {
            const auto rows = static_cast<int64_t>(m);
            auto run_unfused = [&]() {
                warp_check(kernels::geglu_bf16(static_cast<const __nv_bfloat16*>(gate_up.ptr),
                                               static_cast<__nv_bfloat16*>(intermediate.ptr), rows,
                                               kGateDGegluN, env.timing.stream),
                           "geglu_bf16");
                warp_check(
                    kernels::act_q8_g32_bf16(static_cast<const __nv_bfloat16*>(intermediate.ptr),
                                             static_cast<int8_t*>(codes_out.ptr),
                                             static_cast<float*>(scales_out.ptr), nullptr, rows,
                                             kGateDGegluN, env.timing.stream),
                    "act_q8_g32_bf16(geglu)");
            };
            auto run_fused = [&]() {
                warp_check(
                    kernels::geglu_q8_g32_bf16(static_cast<const __nv_bfloat16*>(gate_up.ptr),
                                               static_cast<int8_t*>(codes_out.ptr),
                                               static_cast<float*>(scales_out.ptr), rows,
                                               kGateDGegluN, env.timing.stream),
                    "geglu_q8_g32_bf16");
            };

            std::vector<double> unfused_ms;
            std::vector<double> fused_ms;
            CaseTelemetry telemetry;
            measure_interleaved_ab(env.timing, true, run_unfused, run_fused, unfused_ms, fused_ms,
                                   telemetry);

            const BenchStats fused_stats = compute_stats(fused_ms);
            const uint64_t fused_bytes =
                (m * static_cast<uint64_t>(2LL * kGateDGegluN) * 2ULL) +
                (m * static_cast<uint64_t>(kGateDGegluN)) +
                (m * static_cast<uint64_t>(kGateDGegluN / 32LL) * sizeof(float));
            const std::optional<double> mbu_pct =
                compute_bw_mbu_pct(fused_bytes, fused_stats.p50, env.roofline);

            const std::string suffix =
                "_n" + std::to_string(kGateDGegluN) + "_m" + std::to_string(m);
            cases_out.push_back(make_bench_case("gemm_int4_geglu_q8_fused" + suffix,
                                                "epilogue_latency", "ms", "lower_is_better",
                                                fused_stats, telemetry, mbu_pct));
            cases_out.push_back(
                make_paired_speedup_case(kSuiteName, "gemm_int4_geglu_q8_speedup" + suffix,
                                         "fusion_speedup", unfused_ms, fused_ms, telemetry));
        }
    }

    // Gate D(c): rmsnorm_q8_g32_f32 vs rmsnorm_f32_to_bf16 + act_q8_g32_bf16 (E = 3840).
    {
        const ScopedDeviceMem x_f32(static_cast<size_t>(kMaxM) *
                                    static_cast<size_t>(kGateDRmsNormE) * sizeof(float));
        const ScopedDeviceMem norm_w(static_cast<size_t>(kGateDRmsNormE) * sizeof(__nv_bfloat16));
        const ScopedDeviceMem intermediate(static_cast<size_t>(kMaxM) *
                                           static_cast<size_t>(kGateDRmsNormE) *
                                           sizeof(__nv_bfloat16));
        const ScopedDeviceMem codes_out(static_cast<size_t>(kMaxM) *
                                        static_cast<size_t>(kGateDRmsNormE));
        const ScopedDeviceMem scales_out(static_cast<size_t>(kMaxM) *
                                         static_cast<size_t>(kGateDRmsNormE / 32LL) *
                                         sizeof(float));

        fill_f32_device(static_cast<float*>(x_f32.ptr),
                        static_cast<size_t>(kMaxM) * static_cast<size_t>(kGateDRmsNormE), -1.0F,
                        2.0F, 401U, env.timing.stream);
        fill_bf16_device(static_cast<__nv_bfloat16*>(norm_w.ptr),
                         static_cast<size_t>(kGateDRmsNormE), 0.75F, 0.5F, 402U, env.timing.stream);
        cuda_check(cudaStreamSynchronize(env.timing.stream),
                   "cudaStreamSynchronize(gate d rmsnorm init)");

        for (const uint64_t m : kGateDMValues) {
            const auto rows = static_cast<int64_t>(m);
            auto run_unfused = [&]() {
                warp_check(kernels::rmsnorm_f32_to_bf16(
                               static_cast<const float*>(x_f32.ptr), norm_w.ptr,
                               kernels::WarpElemDType::BF16,
                               static_cast<__nv_bfloat16*>(intermediate.ptr), rows,
                               static_cast<int>(kGateDRmsNormE), kRmsNormEps, env.timing.stream),
                           "rmsnorm_f32_to_bf16");
                warp_check(
                    kernels::act_q8_g32_bf16(static_cast<const __nv_bfloat16*>(intermediate.ptr),
                                             static_cast<int8_t*>(codes_out.ptr),
                                             static_cast<float*>(scales_out.ptr), nullptr, rows,
                                             kGateDRmsNormE, env.timing.stream),
                    "act_q8_g32_bf16(rmsnorm)");
            };
            auto run_fused = [&]() {
                warp_check(kernels::rmsnorm_q8_g32_f32(
                               static_cast<const float*>(x_f32.ptr), norm_w.ptr,
                               kernels::WarpElemDType::BF16, static_cast<int8_t*>(codes_out.ptr),
                               static_cast<float*>(scales_out.ptr), rows, kGateDRmsNormE,
                               kRmsNormEps, env.timing.stream),
                           "rmsnorm_q8_g32_f32");
            };

            std::vector<double> unfused_ms;
            std::vector<double> fused_ms;
            CaseTelemetry telemetry;
            measure_interleaved_ab(env.timing, true, run_unfused, run_fused, unfused_ms, fused_ms,
                                   telemetry);

            const BenchStats fused_stats = compute_stats(fused_ms);
            const uint64_t fused_bytes =
                (m * static_cast<uint64_t>(kGateDRmsNormE) * sizeof(float)) +
                (static_cast<uint64_t>(kGateDRmsNormE) * sizeof(__nv_bfloat16)) +
                (m * static_cast<uint64_t>(kGateDRmsNormE)) +
                (m * static_cast<uint64_t>(kGateDRmsNormE / 32LL) * sizeof(float));
            const std::optional<double> mbu_pct =
                compute_bw_mbu_pct(fused_bytes, fused_stats.p50, env.roofline);

            const std::string suffix =
                "_e" + std::to_string(kGateDRmsNormE) + "_m" + std::to_string(m);
            cases_out.push_back(make_bench_case("gemm_int4_rmsnorm_q8_fused" + suffix,
                                                "epilogue_latency", "ms", "lower_is_better",
                                                fused_stats, telemetry, mbu_pct));
            cases_out.push_back(
                make_paired_speedup_case(kSuiteName, "gemm_int4_rmsnorm_q8_speedup" + suffix,
                                         "fusion_speedup", unfused_ms, fused_ms, telemetry));
        }
    }
}

void populate_lm_head_mxfp8_weights(const WarpFile& file, const WarpTensorDesc* desc, uint64_t n,
                                    uint64_t k, uint8_t* w_mxfp8_dev, uint8_t* w_scales_dev,
                                    cudaStream_t stream) {
    const uint64_t k_groups = k / static_cast<uint64_t>(kernels::kQuantGroupSize);
    const uint64_t padded_k_groups = round_up_u64(k_groups, kernels::kMxfp8ScaleTileCols);
    const SectionEntry* section = (desc != nullptr) ? file.find_section(desc->section) : nullptr;
    const bool read_bf16_from_file =
        (desc != nullptr && section != nullptr && desc->codec == WarpCodec::BF16 &&
         desc->data_size == (n * k * sizeof(__nv_bfloat16)));

    const uint64_t max_chunk_rows = std::min(n, kLmHeadQuantChunkRows);
    const ScopedDeviceMem stage_bf16(
        static_cast<size_t>(max_chunk_rows * k * sizeof(__nv_bfloat16)));
    std::vector<std::byte> host_chunk;
    if (read_bf16_from_file) {
        host_chunk.resize(stage_bf16.bytes);
    }

    for (uint64_t row = 0ULL; row < n; row += kLmHeadQuantChunkRows) {
        const uint64_t chunk_rows = std::min(kLmHeadQuantChunkRows, n - row);
        const size_t chunk_bf16_bytes = static_cast<size_t>(chunk_rows * k * sizeof(__nv_bfloat16));
        if (read_bf16_from_file) {
            const uint64_t file_off =
                section->offset + desc->data_offset + (row * k * sizeof(__nv_bfloat16));
            const auto rd = file.read_range_into(file_off, chunk_bf16_bytes, host_chunk.data(), 1U,
                                                 WarpReadMode::BufferedOnly);
            if (!rd.ok()) {
                throw std::runtime_error("failed to read lm_head BF16 chunk: " + rd.error);
            }
            cuda_check(cudaMemcpy(stage_bf16.ptr, host_chunk.data(), chunk_bf16_bytes,
                                  cudaMemcpyHostToDevice),
                       "cudaMemcpy(lm_head bf16 chunk)");
        } else {
            fill_bf16_device(static_cast<__nv_bfloat16*>(stage_bf16.ptr),
                             static_cast<size_t>(chunk_rows * k), -0.5F, 1.0F,
                             static_cast<uint32_t>(500U + (row / kLmHeadQuantChunkRows)), stream);
        }

        uint8_t* codes_dst = w_mxfp8_dev + static_cast<size_t>(row * k);
        uint8_t* scales_dst = w_scales_dev + static_cast<size_t>(row * padded_k_groups);
        warp_check(kernels::act_mxfp8_g32_bf16(
                       static_cast<const __nv_bfloat16*>(stage_bf16.ptr), codes_dst, scales_dst,
                       static_cast<int64_t>(chunk_rows), static_cast<int64_t>(k), stream),
                   "act_mxfp8_g32_bf16(lm_head weights)");
        cuda_check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(lm_head quant chunk)");
    }
}

void benchmark_lm_head_mxfp8(const Int4BenchEnv& env, const WarpFile& file,
                             const WarpTensorIndex& index, std::vector<BenchCase>& cases_out) {
    const std::optional<GemmShape> lm_head_shape = extract_lm_head_shape(index);
    if (!lm_head_shape.has_value() || (lm_head_shape->k % kCublasLtMxfp8GroupSize) != 0ULL) {
        return;
    }
    const CublasLtSession& lt = CublasLtSession::shared();
    if (!lt.available()) {
        return;
    }

    const uint64_t n = lm_head_shape->n;
    const uint64_t k = lm_head_shape->k;
    const WarpTensorDesc* lm_desc = find_lm_head_tensor(index);

    const ScopedDeviceMem w_mxfp8(static_cast<size_t>(n * k));
    const ScopedDeviceMem w_scales(
        kernels::mxfp8_scale_buffer_bytes(static_cast<int64_t>(n), static_cast<int64_t>(k)));
    populate_lm_head_mxfp8_weights(file, lm_desc, n, k, static_cast<uint8_t*>(w_mxfp8.ptr),
                                   static_cast<uint8_t*>(w_scales.ptr), env.timing.stream);

    TierBudget budget{};
    budget.cublaslt_workspaces_bytes = env.ctx.probe_res.cublaslt_workspaces_bytes;
    budget.green_ctx_enabled = (env.ctx.probe_res.green_ctx_enabled != 0U);
    budget.green_ctx_p0_sms = env.ctx.probe_res.green_ctx_p0_sms;
    const CublasLtWorkspaceLayout ws_layout = derive_cublaslt_workspace_layout(budget);
    const ScopedDeviceMem workspace(static_cast<size_t>(ws_layout.per_workspace_bytes));

    CublasLtPipelineState pipeline;
    warp_check(pipeline.init(lt, static_cast<std::byte*>(workspace.ptr), workspace.bytes),
               "CublasLtPipelineState::init(lm_head)");

    const CublasLtAlgoKey key{
        .precision = CublasLtPrecision::MXFP8,
        .n = n,
        .k = k,
        .regime = CublasLtRegime::Decode,
        .output_dtype = CublasLtOutputDtype::FP32,
        .output_layout = CublasLtOutputLayout::RowMajor,
    };
    const CublasLtPrepareSpec spec{
        .key = key,
        .weight_sample = static_cast<const std::byte*>(w_mxfp8.ptr),
        .weight_scale_sample = static_cast<const std::byte*>(w_scales.ptr),
    };

    CublasLtExecutor executor(lt);
    warp_check(executor.prepare_one(pipeline, spec, env.timing.stream),
               "CublasLtExecutor::prepare_one(lm_head MXFP8)");

    const ScopedDeviceMem act_bf16(static_cast<size_t>(k * sizeof(__nv_bfloat16)));
    const ScopedDeviceMem act_mxfp8(static_cast<size_t>(k));
    const ScopedDeviceMem act_scales(
        kernels::mxfp8_scale_buffer_bytes(1LL, static_cast<int64_t>(k)));
    const ScopedDeviceMem logits_f32(static_cast<size_t>(n * sizeof(float)));
    fill_bf16_device(static_cast<__nv_bfloat16*>(act_bf16.ptr), static_cast<size_t>(k), -0.5F, 1.0F,
                     601U, env.timing.stream);
    cuda_check(cudaMemsetAsync(logits_f32.ptr, 0, logits_f32.bytes, env.timing.stream),
               "cudaMemsetAsync(logits_f32)");
    cuda_check(cudaStreamSynchronize(env.timing.stream), "cudaStreamSynchronize(lm_head init)");

    const CublasLtOperands operands{
        .m = 1ULL,
        .weight = static_cast<const std::byte*>(w_mxfp8.ptr),
        .activation = static_cast<const std::byte*>(act_mxfp8.ptr),
        .output = static_cast<std::byte*>(logits_f32.ptr),
        .residual = nullptr,
        .weight_scales = static_cast<const std::byte*>(w_scales.ptr),
        .activation_scales = static_cast<const std::byte*>(act_scales.ptr),
        .alpha = 1.0F,
        .beta = 0.0F,
    };

    auto launch_lm_head = [&]() {
        warp_check(kernels::act_mxfp8_g32_bf16(static_cast<const __nv_bfloat16*>(act_bf16.ptr),
                                               static_cast<uint8_t*>(act_mxfp8.ptr),
                                               static_cast<uint8_t*>(act_scales.ptr), 1LL,
                                               static_cast<int64_t>(k), env.timing.stream),
                   "act_mxfp8_g32_bf16(lm_head act)");
        warp_check(executor.execute(pipeline, key, operands, env.timing.stream),
                   "CublasLtExecutor::execute(lm_head MXFP8)");
    };

    CaseTelemetry telemetry;
    const std::vector<double> samples =
        measure_timed_case(env.timing, true, launch_lm_head, telemetry);
    const BenchStats stats = compute_stats(samples);
    const uint64_t total_bytes = (n * k) + ((n + 1ULL) * (k / kCublasLtMxfp8GroupSize)) +
                                 (k * sizeof(__nv_bfloat16)) + (n * sizeof(float));
    const std::optional<double> mbu_pct = compute_bw_mbu_pct(total_bytes, stats.p50, env.roofline);
    std::optional<double> mfu_pct;
    if (stats.p50 > 0.0 && env.roofline.fp8_tflops > 0.0) {
        const double flops = 2.0 * static_cast<double>(n) * static_cast<double>(k);
        mfu_pct = ((flops / (stats.p50 * 1e9)) / env.roofline.fp8_tflops) * 100.0;
    }

    cases_out.push_back(make_bench_case("gemm_int4_lm_head_mxfp8_m1", "gemm_latency", "ms",
                                        "lower_is_better", stats, telemetry, mbu_pct, mfu_pct));

    const std::string ref_key =
        "gemm_ref_bf16_n" + std::to_string(n) + "_k" + std::to_string(k) + "_m1";
    if (const auto bf16_it = env.ref_p50.find(ref_key); bf16_it != env.ref_p50.end()) {
        cases_out.push_back(make_ref_speedup_case(kSuiteName, "gemm_int4_lm_head_mxfp8_vs_bf16_m1",
                                                  "speedup_vs_cublaslt_bf16", bf16_it->second,
                                                  samples, telemetry));
    }
}

} // namespace

BenchResult run_gemm_int4_bench(const GemmInt4BenchOptions& options) {
    const std::span<const uint64_t> m_values = options.m_values.empty()
                                                   ? std::span<const uint64_t>(kDefaultMValues)
                                                   : std::span<const uint64_t>(options.m_values);
    validate_l1_gemm_options(options.device_index, options.warmup, options.iters, options.file_path,
                             m_values);

    StringMap<double> ref_p50;
    if (!options.reference_path.empty()) {
        ref_p50 = load_gemm_ref_p50_map(options.reference_path);
    }

    const OpenedBenchWarp opened = open_bench_warp(options.file_path);
    const std::vector<GemmShape> shapes = extract_int4_gemm_shapes(opened.index);
    if (shapes.empty()) {
        throw std::runtime_error("no 2D dense INT4_SYM_G32 tensors found in .warp index");
    }

    const GpuBenchContext ctx(options.device_index);
    BenchResult result = ctx.make_result();
    result.model_id = opened.model_id;
    result.model_sha256 = opened.file.header_sha256_hex();

    const ProberRoofline roofline = result.prober_roofline.value_or(ProberRoofline{});
    const kernels::Int4GemmCalibration cal =
        kernels::default_int4_gemm_calibration(static_cast<int>(ctx.probe_res.sm_count));
    const ScopedCudaStream stream;
    const ScopedCudaEvent start_event;
    const ScopedCudaEvent stop_event;
    L2Flush l2_flush(ctx.probe_res.l2_cache_bytes);

    const Int4BenchEnv env{
        .ctx = ctx,
        .roofline = roofline,
        .cal = cal,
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
    };

    benchmark_int4_shape_sweep(env, opened.file, opened.index, shapes, m_values, result.cases);
    benchmark_pdl_decode_chain(env, opened.file, opened.index, shapes, result.cases);
    benchmark_gate_d_epilogues(env, result.cases);
    benchmark_lm_head_mxfp8(env, opened.file, opened.index, result.cases);

    if (result.cases.empty()) {
        throw std::runtime_error("gemm_int4 produced zero valid benchmark cases");
    }

    finalize_result_telemetry(result);
    return result;
}

} // namespace warp
