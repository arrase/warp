#include "bench.hpp"

#include <exception>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {

bool write_json_output(const std::string& output_path, const std::string& json) {
    if (output_path.empty()) {
        std::cout << json << '\n';
        return true;
    }
    std::ofstream out(output_path, std::ios::binary | std::ios::trunc);
    if (!out) {
        std::cerr << "error: failed to open output file '" << output_path << "'\n";
        return false;
    }
    out << json << '\n';
    if (!out.good()) {
        std::cerr << "error: failed to write output file '" << output_path << "'\n";
        return false;
    }
    return true;
}

warp::BenchResult run_selected_bench(const warp::BenchCliOptions& opts) {
    if (opts.self_test) {
        return warp::run_self_test(opts.warmup, opts.iters, opts.device_index);
    }
    if (opts.level == "l2") {
        return warp::run_l2_bench(opts);
    }
    if (opts.suite == "prober") {
        return warp::run_prober_bench(warp::ProberBenchOptions{
            .device_index = opts.device_index,
            .warmup = opts.warmup,
            .iters = opts.iters,
        });
    }
    if (opts.suite == "vmm") {
        return warp::run_vmm_bench(warp::VmmBenchOptions{
            .device_index = opts.device_index,
            .warmup = opts.warmup,
            .iters = opts.iters,
        });
    }
    if (opts.suite == "attn") {
        return warp::run_attn_bench(warp::AttnBenchOptions{
            .device_index = opts.device_index,
            .warmup = opts.warmup,
            .iters = opts.iters,
        });
    }
    if (opts.suite == "gdn") {
        return warp::run_gdn_bench(warp::GdnBenchOptions{
            .device_index = opts.device_index,
            .warmup = opts.warmup,
            .iters = opts.iters,
        });
    }
    if (opts.suite == "moe_gpu") {
        return warp::run_moe_gpu_bench(warp::MoeGpuBenchOptions{
            .device_index = opts.device_index,
            .warmup = opts.warmup,
            .iters = opts.iters,
        });
    }
    if (opts.suite == "moe_cpu") {
        return warp::run_moe_cpu_bench(warp::MoeCpuBenchOptions{
            .device_index = opts.device_index,
            .warmup = opts.warmup,
            .iters = opts.iters,
        });
    }
    if (opts.suite == "gemm_ref") {
        return warp::run_gemm_ref_bench(warp::GemmRefBenchOptions{
            .file_path = opts.file_path,
            .device_index = opts.device_index,
            .warmup = opts.warmup,
            .iters = opts.iters,
            .m_values = {},
        });
    }
    if (opts.suite == "gemm_int4") {
        return warp::run_gemm_int4_bench(warp::GemmInt4BenchOptions{
            .file_path = opts.file_path,
            .reference_path = opts.reference_path,
            .device_index = opts.device_index,
            .warmup = opts.warmup,
            .iters = opts.iters,
            .m_values = {},
        });
    }
    if (opts.suite == "gemm_sm120a") {
        return warp::run_gemm_sm120a_bench(warp::GemmSm120aBenchOptions{
            .file_path = opts.file_path,
            .reference_path = opts.reference_path,
            .device_index = opts.device_index,
            .warmup = opts.warmup,
            .iters = opts.iters,
            .m_values = {},
        });
    }
    if (opts.suite == "vision") {
        return warp::run_vision_bench(warp::VisionBenchOptions{
            .file_path = opts.file_path,
            .device_index = opts.device_index,
            .warmup = opts.warmup,
            .iters = opts.iters,
        });
    }
    if (opts.suite == "unified_embedder") {
        return warp::run_unified_embedder_bench(warp::UnifiedEmbedderBenchOptions{
            .file_path = opts.file_path,
            .device_index = opts.device_index,
            .warmup = opts.warmup,
            .iters = opts.iters,
        });
    }
    if (opts.suite == "embgemma2_encoders") {
        return warp::run_embgemma2_encoders_bench(warp::Embgemma2EncodersBenchOptions{
            .file_path = opts.file_path,
            .case_filter = opts.case_filter,
            .device_index = opts.device_index,
            .warmup = opts.warmup,
            .iters = opts.iters,
        });
    }
    if (opts.suite == "qwen4_prims") {
        return warp::run_qwen4_prims_bench(warp::Qwen4PrimsBenchOptions{
            .file_path = opts.file_path,
            .case_filter = opts.case_filter,
            .device_index = opts.device_index,
            .warmup = opts.warmup,
            .iters = opts.iters,
        });
    }
    if (opts.suite == "qwen_vit") {
        return warp::run_qwen_vit_bench(warp::QwenViTBenchOptions{
            .file_path = opts.file_path,
            .embed_file_path = opts.embed_file_path,
            .case_filter = opts.case_filter,
            .device_index = opts.device_index,
            .warmup = opts.warmup,
            .iters = opts.iters,
        });
    }
    if (opts.suite == "dflash2") {
        return warp::run_dflash2_bench(warp::Dflash2BenchOptions{
            .file_path = opts.file_path,
            .case_filter = opts.case_filter,
            .device_index = opts.device_index,
            .warmup = opts.warmup,
            .iters = opts.iters,
        });
    }
    return warp::run_io_bench(warp::IoBenchOptions{
        .file_path = opts.file_path,
        .device_index = opts.device_index,
        .io_mib = opts.io_mib,
        .threads = opts.threads,
        .warmup = opts.warmup,
        .iters = opts.iters,
    });
}

} // namespace

int main(int argc, char** argv) {
    std::vector<std::string_view> args;
    args.reserve(argc > 1 ? static_cast<size_t>(argc - 1) : 0U);
    for (int i = 1; i < argc; ++i) {
        args.emplace_back(argv[i]);
    }

    const warp::BenchCliParseResult parsed = warp::parse_bench_cli_args(args);
    if (!parsed.ok()) {
        std::cerr << "error: " << parsed.error << '\n';
        if (parsed.show_usage) {
            std::cerr << warp::bench_cli_usage();
        }
        return 1;
    }
    if (parsed.options.show_help) {
        std::cout << warp::bench_cli_usage();
        return 0;
    }

    try {
        const warp::BenchResult result = run_selected_bench(parsed.options);
        if (!write_json_output(parsed.options.output_path, warp::to_json(result))) {
            return 1;
        }
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << '\n';
        return 1;
    }

    return 0;
}
