#include "eval_core.hpp"
#include "gemma4_12b/gemma4_12b_engine.hpp"
#include "gemma4_26b/gemma4_26b_runner.hpp"
#include "qwen4_35b/qwen4_35b_engine.hpp"
#include "warp.h"
#include "warp/core/pipeline_a_runtime.hpp"
#include "warp/warp_format.hpp"
#include "warp/warp_vocab.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr const char* kEvalModelId = "eval_model";
constexpr const char* kCandidateModelId = "candidate_model";
constexpr const char* kRefModelId = "ref_model";
constexpr double kTemperatureMatchTol = 1e-6;

struct WarpEngineDeleter {
    void operator()(warp_engine_t* engine) const noexcept { (void)warp_engine_destroy(engine); }
};
using UniqueWarpEngine = std::unique_ptr<warp_engine_t, WarpEngineDeleter>;

void log_cli_error(std::string_view message) {
    std::string clean;
    clean.reserve(message.size());
    for (const char ch : message) {
        const auto uc = static_cast<unsigned char>(ch);
        clean.push_back((uc < 0x20U || uc == 0x7FU) ? '_' : ch);
    }
    std::ranges::replace(clean, '\r', '_');
    std::ranges::replace(clean, '\n', '_');
    std::cerr << "error: " << clean << '\n';
}

int emit_summary(const warp::eval::EvalCliOptions& opts,
                 const warp::eval::EvalRunSummary& summary) {
    if (opts.json_output) {
        std::cout << warp::eval::eval_summary_to_json(summary) << '\n';
    } else if (summary.passed) {
        std::cout << warp::eval::eval_summary_to_text(summary);
    } else {
        std::cerr << warp::eval::eval_summary_to_text(summary);
    }
    return summary.passed ? 0 : 1;
}

struct ExtraEvalRuntimeFlags {
    warp_kv_codec_t kv_codec = WARP_KV_CODEC_AUTO;
    warp_ple_placement_t ple_placement = WARP_PLE_PLACEMENT_AUTO;
};

[[nodiscard]] std::optional<warp_kv_codec_t> parse_kv_codec(std::string_view text) noexcept {
    if (text == "auto") {
        return WARP_KV_CODEC_AUTO;
    }
    if (text == "bf16") {
        return WARP_KV_CODEC_BF16;
    }
    if (text == "int8") {
        return WARP_KV_CODEC_INT8;
    }
    if (text == "nvfp4_fwht256" || text == "nvfp4-fwht256") {
        return WARP_KV_CODEC_NVFP4_FWHT256;
    }
    return std::nullopt;
}

[[nodiscard]] std::optional<warp_ple_placement_t>
parse_ple_placement(std::string_view text) noexcept {
    if (text == "auto") {
        return WARP_PLE_PLACEMENT_AUTO;
    }
    if (text == "nvme_iouring" || text == "nvme-iouring") {
        return WARP_PLE_PLACEMENT_NVME_IOURING;
    }
    if (text == "host_ram" || text == "host-ram") {
        return WARP_PLE_PLACEMENT_HOST_RAM;
    }
    return std::nullopt;
}

[[nodiscard]] bool extract_extra_runtime_flags(std::span<const std::string_view> raw_args,
                                               std::vector<std::string_view>& filtered_args,
                                               ExtraEvalRuntimeFlags& extra, std::string& error) {
    filtered_args.reserve(raw_args.size());
    size_t i = 0U;
    while (i < raw_args.size()) {
        const std::string_view arg = raw_args[i];
        ++i;
        if (arg == "--kv-codec") {
            if (i >= raw_args.size() || raw_args[i].empty()) {
                error = "--kv-codec requires a value (auto|bf16|int8|nvfp4_fwht256)";
                return false;
            }
            const std::string_view val = raw_args[i];
            ++i;
            const auto parsed = parse_kv_codec(val);
            if (!parsed.has_value()) {
                error = "invalid --kv-codec '";
                error.append(val);
                error.append("' (expected auto|bf16|int8|nvfp4_fwht256)");
                return false;
            }
            extra.kv_codec = *parsed;
            continue;
        }
        if (arg == "--ple-placement") {
            if (i >= raw_args.size() || raw_args[i].empty()) {
                error = "--ple-placement requires a value (auto|nvme_iouring|host_ram)";
                return false;
            }
            const std::string_view val = raw_args[i];
            ++i;
            const auto parsed = parse_ple_placement(val);
            if (!parsed.has_value()) {
                error = "invalid --ple-placement '";
                error.append(val);
                error.append("' (expected auto|nvme_iouring|host_ram)");
                return false;
            }
            extra.ple_placement = *parsed;
            continue;
        }
        filtered_args.push_back(arg);
    }
    return true;
}

void print_full_usage(std::ostream& out) {
    out << warp::eval::eval_cli_usage()
        << "  --kv-codec <mode>              auto | bf16 | int8 | nvfp4_fwht256 (default: auto)\n"
        << "  --ple-placement <mode>         auto | nvme_iouring | host_ram (default: auto)\n";
}

int run_distribution_mode(const warp::eval::EvalCliOptions& opts,
                          const ExtraEvalRuntimeFlags& extra_flags,
                          const warp::WarpFile& warp_file) {
    const auto arch_id = static_cast<warp::WarpArchId>(warp_file.header().arch_id);
    if (arch_id != warp::WarpArchId::GEMMA4_UNIFIED && arch_id != warp::WarpArchId::GEMMA4 &&
        arch_id != warp::WarpArchId::QWEN4EXP) {
        const std::string_view arch_name = warp::warp_arch_name(arch_id);
        std::cerr << "error: unsupported .warp architecture '"
                  << (arch_name.empty() ? "unknown" : arch_name)
                  << "' (arch_id=" << warp_file.header().arch_id << ")\n";
        return 1;
    }

    warp_prober_options_t probe_opts{};
    probe_opts.struct_size = sizeof(warp_prober_options_t);
    probe_opts.device_index = opts.runtime.device_index;
    probe_opts.flags = WARP_PROBER_FLAG_NONE;
    warp_prober_result_t prober{};
    prober.struct_size = sizeof(warp_prober_result_t);
    if (const warp_status_t st = warp_prober_run(&probe_opts, &prober); st != WARP_OK) {
        std::cerr << "error: warp_prober_run failed: " << warp_status_message(st) << '\n';
        return 1;
    }

    auto rt_res = warp::core::PipelineARuntime::create(prober, opts.runtime.device_index);
    if (!rt_res.ok()) {
        log_cli_error(rt_res.error);
        return 1;
    }
    const std::unique_ptr<warp::core::PipelineARuntime> runtime = std::move(*rt_res.value);

    warp::Result<std::unique_ptr<warp::scheduler::PipeAEngineFacade>> engine_res =
        warp::Result<std::unique_ptr<warp::scheduler::PipeAEngineFacade>>::failure(
            "unsupported architecture");
    warp::scheduler::SchedulerConfig scheduler_cfg = warp::eval::make_scheduler_config(opts);
    // score_forced never invokes speculative decoding; avoid loading unused drafter/mtp weights.
    scheduler_cfg.speculative = WARP_SPECULATIVE_DISABLED;
    scheduler_cfg.kv_codec = extra_flags.kv_codec;
    scheduler_cfg.ple_placement = extra_flags.ple_placement;
    if (arch_id == warp::WarpArchId::GEMMA4_UNIFIED) {
        warp::models::gemma4_12b::Gemma4_12bOptions model_opts{};
        model_opts.warp_path = opts.warp_path;
        model_opts.force_tied_bf16_lm_head = opts.runtime.tied_bf16_lm_head;
        model_opts.scheduler = scheduler_cfg;
        model_opts.runtime = runtime.get();
        engine_res = warp::models::gemma4_12b::create_gemma4_12b_engine(model_opts);
    } else if (arch_id == warp::WarpArchId::GEMMA4) {
        warp::models::gemma4_26b::Gemma4_26bOptions model_opts{};
        model_opts.warp_path = opts.warp_path;
        model_opts.force_tied_bf16_lm_head = opts.runtime.tied_bf16_lm_head;
        model_opts.scheduler = scheduler_cfg;
        model_opts.runtime = runtime.get();
        engine_res = warp::models::gemma4_26b::create_gemma4_26b_engine(model_opts);
    } else {
        warp::models::qwen4_35b::Qwen4_35bOptions model_opts{};
        model_opts.warp_path = opts.warp_path;
        model_opts.scheduler = scheduler_cfg;
        model_opts.runtime = runtime.get();
        engine_res = warp::models::qwen4_35b::create_qwen4_35b_engine(model_opts);
    }
    if (!engine_res.ok()) {
        log_cli_error(engine_res.error);
        return 1;
    }

    const warp::eval::EvalRunSummary summary =
        warp::eval::run_distribution_agreement(opts, **engine_res.value);
    return emit_summary(opts, summary);
}

int run_c_abi_mode(const warp::eval::EvalCliOptions& opts, const ExtraEvalRuntimeFlags& extra_flags,
                   const warp::WarpVocabTable* vocab) {
    warp_engine_options_t eng_opts{};
    eng_opts.struct_size = sizeof(warp_engine_options_t);
    eng_opts.device_index = opts.runtime.device_index;
    eng_opts.flags = WARP_ENGINE_FLAG_NONE;

    warp_engine_t* raw_engine = nullptr;
    if (const warp_status_t st = warp_engine_create(&eng_opts, &raw_engine); st != WARP_OK) {
        std::cerr << "error: warp_engine_create failed: " << warp_status_message(st) << '\n';
        return 1;
    }
    const UniqueWarpEngine engine(raw_engine);

    const std::string model_path_str = opts.warp_path.string();
    warp_model_config_t model_cfg =
        warp::eval::make_model_config(opts, kEvalModelId, model_path_str.c_str());
    model_cfg.kv_codec = static_cast<uint32_t>(extra_flags.kv_codec);
    model_cfg.ple_placement = static_cast<uint32_t>(extra_flags.ple_placement);
    if (const warp_status_t st = warp_model_load(engine.get(), &model_cfg, nullptr);
        st != WARP_OK) {
        std::cerr << "error: warp_model_load failed: " << warp_status_message(st) << '\n';
        return 1;
    }

    const warp::eval::EvalRunSummary summary =
        warp::eval::run_eval_c_abi(opts, engine.get(), kEvalModelId, vocab);
    return emit_summary(opts, summary);
}

struct ClassifyPassResult {
    std::vector<std::vector<float>> logits;
    uint64_t vram_weights_bytes = 0ULL;
    std::string error;
    bool ok = false;
};

[[nodiscard]] ClassifyPassResult
run_classify_pass_and_unload(warp_engine_t* engine, const warp::eval::EvalCliOptions& opts,
                             const char* model_id, const std::filesystem::path& model_path,
                             const warp::eval::ClassifyDataset& dataset) {
    ClassifyPassResult result{};
    const std::string path_str = model_path.string();
    const warp_model_config_t model_cfg =
        warp::eval::make_model_config(opts, model_id, path_str.c_str());
    warp_model_load_result_t load_res{};
    load_res.struct_size = sizeof(warp_model_load_result_t);
    if (const warp_status_t st = warp_model_load(engine, &model_cfg, &load_res); st != WARP_OK) {
        result.error =
            std::string("warp_model_load('") + model_id + "') failed: " + warp_status_message(st);
        return result;
    }
    result.vram_weights_bytes = load_res.vram_weights_bytes;

    auto run_res = warp::eval::run_classify_dataset_c_abi(engine, model_id, dataset, result.logits);
    const warp_status_t unload_st =
        warp_model_set_residency(engine, model_id, WARP_RESIDENCY_UNLOADED);
    if (!run_res.ok()) {
        result.error = std::string(model_id) + " classify pass failed: " + run_res.error;
        return result;
    }
    if (unload_st != WARP_OK) {
        result.error = std::string("warp_model_set_residency('") + model_id +
                       "', UNLOADED) failed: " + warp_status_message(unload_st);
        return result;
    }
    result.ok = true;
    return result;
}

int run_ece_gate_mode(const warp::eval::EvalCliOptions& opts, const warp::WarpFile& warp_file) {
    auto dataset_res = warp::eval::load_classify_dataset(opts.dataset_path);
    if (!dataset_res.ok()) {
        log_cli_error(dataset_res.error);
        return 1;
    }
    const warp::eval::ClassifyDataset& dataset = *dataset_res.value;

    auto warp_temp_res = warp::eval::read_warp_readout_temperature(warp_file);
    if (!warp_temp_res.ok()) {
        log_cli_error(warp_temp_res.error);
        return 1;
    }
    if (warp_temp_res.value->has_value() &&
        std::abs(**warp_temp_res.value - dataset.temperature) > kTemperatureMatchTol) {
        std::cerr << "error: temperature mismatch: .warp meta readout_temperature="
                  << **warp_temp_res.value << " vs dataset=" << dataset.temperature << '\n';
        return 1;
    }

    warp_engine_options_t eng_opts{};
    eng_opts.struct_size = sizeof(warp_engine_options_t);
    eng_opts.device_index = opts.runtime.device_index;
    eng_opts.flags = WARP_ENGINE_FLAG_NONE;

    warp_engine_t* raw_engine = nullptr;
    if (const warp_status_t st = warp_engine_create(&eng_opts, &raw_engine); st != WARP_OK) {
        std::cerr << "error: warp_engine_create failed: " << warp_status_message(st) << '\n';
        return 1;
    }
    const UniqueWarpEngine engine(raw_engine);

    warp::eval::EvalRunSummary summary{};
    summary.mode = warp::eval::EvalMode::EceGate;
    for (const warp::eval::ClassifyEvalItem& item : dataset.items) {
        summary.prompt_token_count += item.tokens.size();
    }

    // Run candidate and reference sequentially on a single engine so peak VRAM stays bounded.
    ClassifyPassResult cand_pass = run_classify_pass_and_unload(
        engine.get(), opts, kCandidateModelId, opts.warp_path, dataset);
    summary.vram_weights_bytes = cand_pass.vram_weights_bytes;
    if (!cand_pass.ok) {
        summary.error = std::move(cand_pass.error);
        return emit_summary(opts, summary);
    }
    summary.passes_executed = 1;

    ClassifyPassResult ref_pass = run_classify_pass_and_unload(engine.get(), opts, kRefModelId,
                                                               opts.ref_safetensors_path, dataset);
    if (!ref_pass.ok) {
        summary.error = std::move(ref_pass.error);
        return emit_summary(opts, summary);
    }
    summary.passes_executed = 2;

    warp::eval::EceGateMetrics metrics = warp::eval::compute_ece_gate_metrics(
        dataset, cand_pass.logits, ref_pass.logits, opts.gates.ece_bins, opts.gates.ece_threshold);
    summary.passed = metrics.passed;
    summary.error = metrics.error;
    summary.ece_gate = std::move(metrics);
    return emit_summary(opts, summary);
}

} // namespace

int main(int argc, char** argv) {
    std::vector<std::string_view> raw_args;
    raw_args.reserve(argc > 1 ? static_cast<size_t>(argc - 1) : 0U);
    for (int i = 1; i < argc; ++i) {
        raw_args.emplace_back(argv[i]);
    }

    std::vector<std::string_view> filtered_args;
    ExtraEvalRuntimeFlags extra_flags{};
    if (std::string extra_err;
        !extract_extra_runtime_flags(raw_args, filtered_args, extra_flags, extra_err)) {
        log_cli_error(extra_err);
        return 1;
    }

    const warp::eval::EvalCliParseResult parsed = warp::eval::parse_eval_cli_args(filtered_args);
    if (!parsed.ok()) {
        log_cli_error(parsed.error);
        if (parsed.show_usage) {
            print_full_usage(std::cerr);
        }
        return 1;
    }
    if (parsed.options.show_help) {
        print_full_usage(std::cout);
        return 0;
    }

    const warp::eval::EvalCliOptions& opts = parsed.options;
    auto warp_file_res = warp::WarpFile::open(opts.warp_path);
    if (!warp_file_res.ok()) {
        log_cli_error(warp_file_res.error);
        return 1;
    }

    if (opts.mode == warp::eval::EvalMode::DistributionAgreement) {
        return run_distribution_mode(opts, extra_flags, *warp_file_res.value);
    }
    if (opts.mode == warp::eval::EvalMode::EceGate) {
        return run_ece_gate_mode(opts, *warp_file_res.value);
    }

    auto vocab_res = warp::WarpVocabTable::load_from_warp(*warp_file_res.value);
    if (!vocab_res.ok()) {
        log_cli_error(vocab_res.error);
        return 1;
    }
    return run_c_abi_mode(opts, extra_flags, &(*vocab_res.value));
}
