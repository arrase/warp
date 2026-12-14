#include "warpinfer/bench.hpp"

#include <charconv>
#include <exception>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>

namespace {

void print_usage(std::ostream& os) {
    os << "Usage: warp-bench --self-test [--output <path>] [--warmup <N>] [--iters <N>]\n"
       << "\n"
       << "Options:\n"
       << "  --self-test        Run trivial CUDA self-test benchmark and emit "
          "bench_result.v1.json\n"
       << "  --output <path>    Write JSON output to file instead of stdout\n"
       << "  --warmup <N>       Warmup iterations (default: 10, minimum: 1)\n"
       << "  --iters <N>        Measured iterations (default: 50, minimum: 30)\n"
       << "  --help             Show this help message\n";
}

bool parse_int(std::string_view text, int& out) noexcept {
    if (text.empty()) {
        return false;
    }
    int value = 0;
    const char* begin = text.data();
    const char* end = begin + text.size();
    const auto [ptr, ec] = std::from_chars(begin, end, value);
    if (ec != std::errc{} || ptr != end) {
        return false;
    }
    out = value;
    return true;
}

} // namespace

int main(int argc, char** argv) {
    bool self_test = false;
    std::string output_path;
    int warmup = 10;
    int iters = 50;

    int i = 1;
    while (i < argc) {
        const std::string_view arg(argv[i]);
        ++i;
        if (arg == "--help" || arg == "-h") {
            print_usage(std::cout);
            return 0;
        }
        if (arg == "--self-test") {
            self_test = true;
            continue;
        }
        if (arg == "--output") {
            if (i >= argc || std::string_view(argv[i]).empty()) {
                std::cerr << "error: --output requires a non-empty file path\n";
                return 1;
            }
            output_path = argv[i];
            ++i;
            continue;
        }
        if (arg == "--warmup") {
            if (i >= argc || !parse_int(argv[i], warmup)) {
                std::cerr << "error: --warmup requires an integer value\n";
                return 1;
            }
            ++i;
            continue;
        }
        if (arg == "--iters") {
            if (i >= argc || !parse_int(argv[i], iters)) {
                std::cerr << "error: --iters requires an integer value\n";
                return 1;
            }
            ++i;
            continue;
        }
        std::cerr << "error: unknown argument '" << arg << "'\n";
        print_usage(std::cerr);
        return 1;
    }

    if (!self_test) {
        std::cerr << "error: missing mode flag; pass --self-test (see --help)\n";
        return 1;
    }
    if (warmup < warpinfer::kMinWarmupIters) {
        std::cerr << "error: --warmup must be >= " << warpinfer::kMinWarmupIters << '\n';
        return 1;
    }
    if (iters < warpinfer::kMinL1Iters) {
        std::cerr << "error: --iters must be >= " << warpinfer::kMinL1Iters << '\n';
        return 1;
    }

    try {
        const warpinfer::BenchResult result = warpinfer::run_self_test(warmup, iters);
        const std::string json = warpinfer::to_json(result);

        if (output_path.empty()) {
            std::cout << json << '\n';
        } else {
            std::ofstream out(output_path, std::ios::binary | std::ios::trunc);
            if (!out) {
                std::cerr << "error: failed to open output file '" << output_path << "'\n";
                return 1;
            }
            out << json << '\n';
            if (!out.good()) {
                std::cerr << "error: failed to write output file '" << output_path << "'\n";
                return 1;
            }
        }
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << '\n';
        return 1;
    }

    return 0;
}
