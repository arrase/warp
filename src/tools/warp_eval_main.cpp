#include "eval_core.hpp"
#include "gemma4_12b/gemma4_12b_engine.hpp"
#include "warp.h"
#include "warp/warp_format.hpp"
#include "warp/warp_vocab.hpp"

#include <algorithm>
#include <cstddef>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr const char* kEvalModelId = "eval_model";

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

int run_distribution_mode(const warp::eval::EvalCliOptions& opts, const warp::WarpFile& warp_file) {
    if (const auto arch_id = static_cast<warp::WarpArchId>(warp_file.header().arch_id);
        arch_id != warp::WarpArchId::GEMMA4_UNIFIED) {
        const std::string_view arch_name = warp::warp_arch_name(arch_id);
        std::cerr << "error: unsupported .warp architecture '"
                  << (arch_name.empty() ? "unknown" : arch_name)
                  << "' (arch_id=" << warp_file.header().arch_id << ")\n";
        return 1;
    }

    warp::models::gemma4_12b::Gemma4_12bOptions model_opts{};
    model_opts.warp_path = opts.warp_path;
    model_opts.device_index = opts.runtime.device_index;
    model_opts.force_tied_bf16_lm_head = opts.runtime.tied_bf16_lm_head;
    model_opts.scheduler = warp::eval::make_scheduler_config(opts);

    auto engine_res = warp::models::gemma4_12b::create_gemma4_12b_engine(model_opts);
    if (!engine_res.ok()) {
        log_cli_error(engine_res.error);
        return 1;
    }

    const warp::eval::EvalRunSummary summary =
        warp::eval::run_distribution_agreement(opts, **engine_res.value);
    return emit_summary(opts, summary);
}

int run_c_abi_mode(const warp::eval::EvalCliOptions& opts, const warp::WarpVocabTable* vocab) {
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
    const warp_model_config_t model_cfg =
        warp::eval::make_model_config(opts, kEvalModelId, model_path_str.c_str());
    if (const warp_status_t st = warp_model_load(engine.get(), &model_cfg, nullptr);
        st != WARP_OK) {
        std::cerr << "error: warp_model_load failed: " << warp_status_message(st) << '\n';
        return 1;
    }

    const warp::eval::EvalRunSummary summary =
        warp::eval::run_eval_c_abi(opts, engine.get(), kEvalModelId, vocab);
    return emit_summary(opts, summary);
}

} // namespace

int main(int argc, char** argv) {
    std::vector<std::string_view> args;
    args.reserve(argc > 1 ? static_cast<size_t>(argc - 1) : 0U);
    for (int i = 1; i < argc; ++i) {
        args.emplace_back(argv[i]);
    }

    const warp::eval::EvalCliParseResult parsed = warp::eval::parse_eval_cli_args(args);
    if (!parsed.ok()) {
        log_cli_error(parsed.error);
        if (parsed.show_usage) {
            std::cerr << warp::eval::eval_cli_usage();
        }
        return 1;
    }
    if (parsed.options.show_help) {
        std::cout << warp::eval::eval_cli_usage();
        return 0;
    }

    const warp::eval::EvalCliOptions& opts = parsed.options;
    auto warp_file_res = warp::WarpFile::open(opts.warp_path);
    if (!warp_file_res.ok()) {
        log_cli_error(warp_file_res.error);
        return 1;
    }

    if (opts.mode == warp::eval::EvalMode::DistributionAgreement) {
        return run_distribution_mode(opts, *warp_file_res.value);
    }

    auto vocab_res = warp::WarpVocabTable::load_from_warp(*warp_file_res.value);
    if (!vocab_res.ok()) {
        log_cli_error(vocab_res.error);
        return 1;
    }
    return run_c_abi_mode(opts, &(*vocab_res.value));
}
