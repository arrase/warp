#include "warpinfer/bench.hpp"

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

} // namespace

int main(int argc, char** argv) {
    std::vector<std::string_view> args;
    args.reserve(argc > 1 ? static_cast<size_t>(argc - 1) : 0U);
    for (int i = 1; i < argc; ++i) {
        args.emplace_back(argv[i]);
    }

    const warpinfer::BenchCliParseResult parsed = warpinfer::parse_bench_cli_args(args);
    if (!parsed.ok()) {
        std::cerr << "error: " << parsed.error << '\n';
        if (parsed.show_usage) {
            std::cerr << warpinfer::bench_cli_usage();
        }
        return 1;
    }
    if (parsed.options.show_help) {
        std::cout << warpinfer::bench_cli_usage();
        return 0;
    }

    try {
        const warpinfer::BenchResult result =
            parsed.options.self_test
                ? warpinfer::run_self_test(parsed.options.warmup, parsed.options.iters)
                : warpinfer::run_io_bench(warpinfer::IoBenchOptions{
                      .file_path = parsed.options.file_path,
                      .io_mib = parsed.options.io_mib,
                      .threads = parsed.options.threads,
                      .warmup = parsed.options.warmup,
                      .iters = parsed.options.iters,
                  });
        if (!write_json_output(parsed.options.output_path, warpinfer::to_json(result))) {
            return 1;
        }
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << '\n';
        return 1;
    }

    return 0;
}
