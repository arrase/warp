#include "eval_core.hpp"
#include "gemma4_12b/gemma4_12b_engine.hpp"
#include "warp/warp_format.hpp"
#include "warp/warp_vocab.hpp"

#include <algorithm>
#include <cstddef>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {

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
    const warp::WarpFile& warp_file = *warp_file_res.value;

    if (const auto arch_id = static_cast<warp::WarpArchId>(warp_file.header().arch_id);
        arch_id != warp::WarpArchId::GEMMA4_UNIFIED) {
        const std::string_view arch_name = warp::warp_arch_name(arch_id);
        std::cerr << "error: unsupported .warp architecture '"
                  << (arch_name.empty() ? "unknown" : arch_name)
                  << "' (arch_id=" << warp_file.header().arch_id << ")\n";
        return 1;
    }

    auto vocab_res = warp::WarpVocabTable::load_from_warp(warp_file);
    if (!vocab_res.ok()) {
        log_cli_error(vocab_res.error);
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
        warp::eval::run_eval(opts, **engine_res.value, &(*vocab_res.value));
    if (opts.json_output) {
        std::cout << warp::eval::eval_summary_to_json(summary) << '\n';
    } else if (summary.passed) {
        std::cout << warp::eval::eval_summary_to_text(summary);
    } else {
        std::cerr << warp::eval::eval_summary_to_text(summary);
    }
    return summary.passed ? 0 : 1;
}
