#include "warpinfer/warp_verify.hpp"

#include <iostream>
#include <string_view>
#include <vector>

int main(int argc, char** argv) {
    std::vector<std::string_view> args;
    args.reserve(argc > 1 ? static_cast<size_t>(argc - 1) : 0U);
    for (int i = 1; i < argc; ++i) {
        args.emplace_back(argv[i]);
    }

    const warpinfer::VerifyCliParseResult parsed = warpinfer::parse_verify_cli_args(args);
    if (!parsed.ok()) {
        std::cerr << "error: " << warpinfer::sanitize_log_text(parsed.error) << '\n';
        if (parsed.show_usage) {
            std::cerr << warpinfer::verify_cli_usage();
        }
        return 1;
    }
    if (parsed.options.show_help) {
        std::cout << warpinfer::verify_cli_usage();
        return 0;
    }

    const warpinfer::VerifyReport report =
        warpinfer::verify_warp_file(parsed.options.input_path, parsed.options.verify);
    if (parsed.options.json_output) {
        std::cout << warpinfer::verify_report_to_json(report) << '\n';
    } else if (report.valid) {
        std::cout << warpinfer::verify_report_to_text(report);
    } else {
        std::cerr << warpinfer::verify_report_to_text(report);
    }
    return report.valid ? 0 : 1;
}
