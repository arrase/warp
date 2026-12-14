#include "warpinfer/warp_convert.hpp"

#include <iomanip>
#include <iostream>
#include <string_view>
#include <vector>

int main(int argc, char** argv) {
    std::vector<std::string_view> args;
    args.reserve(argc > 1 ? static_cast<size_t>(argc - 1) : 0U);
    for (int i = 1; i < argc; ++i) {
        args.emplace_back(argv[i]);
    }

    const warpinfer::ConvertCliParseResult parsed = warpinfer::parse_convert_cli_args(args);
    if (!parsed.ok()) {
        std::cerr << "error: " << parsed.error << '\n';
        if (parsed.show_usage) {
            std::cerr << warpinfer::convert_cli_usage();
        }
        return 1;
    }
    if (parsed.options.show_help) {
        std::cout << warpinfer::convert_cli_usage();
        return 0;
    }

    const auto result = warpinfer::convert_hf_to_warp(parsed.options.convert);
    if (!result.ok()) {
        std::cerr << "error: " << result.error << '\n';
        return 1;
    }

    const warpinfer::ConvertSummary& summary = *result.value;
    std::cout << "Converted " << summary.output_path.string() << '\n'
              << "  model_id: " << summary.model_id << '\n'
              << "  arch: " << warpinfer::warp_arch_name(summary.arch_id) << '\n'
              << "  file_size: " << summary.file_size << " B\n"
              << "  sections: " << summary.section_count << ", tensors: " << summary.tensor_count
              << " (INT4_SYM_G32: " << summary.quantized_tensors << ")\n"
              << "  header_crc32c: 0x" << std::hex << std::setfill('0') << std::setw(8)
              << summary.header_crc32c << std::dec << '\n'
              << "  header_sha256: " << summary.header_sha256_hex << '\n';
    return 0;
}
