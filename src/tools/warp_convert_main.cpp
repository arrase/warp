#include "warpinfer/warp_convert.hpp"

#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {

std::string format_u32_hex(uint32_t value) {
    constexpr std::string_view kHex = "0123456789abcdef";
    std::string out = "0x00000000";
    for (size_t i = 0; i < 8U; ++i) {
        out[9U - i] = kHex[(value >> (4U * static_cast<unsigned>(i))) & 0xFU];
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    std::vector<std::string_view> args;
    args.reserve(argc > 1 ? static_cast<size_t>(argc - 1) : 0U);
    for (int i = 1; i < argc; ++i) {
        args.emplace_back(argv[i]);
    }

    const warpinfer::ConvertCliParseResult parsed = warpinfer::parse_convert_cli_args(args);
    if (!parsed.ok()) {
        std::cerr << "error: " << warpinfer::sanitize_log_text(parsed.error) << '\n';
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
        std::cerr << "error: " << warpinfer::sanitize_log_text(result.error) << '\n';
        return 1;
    }

    const warpinfer::ConvertSummary& summary = *result.value;
    std::cout << "Converted " << warpinfer::sanitize_log_text(summary.output_path.string()) << '\n'
              << "  model_id: " << warpinfer::sanitize_log_text(summary.model_id) << '\n'
              << "  arch: " << warpinfer::warp_arch_name(summary.arch_id) << '\n'
              << "  file_size: " << summary.file_size << " B\n"
              << "  sections: " << summary.section_count << ", tensors: " << summary.tensor_count
              << " (INT4_SYM_G32: " << summary.quantized_tensors << ")\n"
              << "  header_crc32c: " << format_u32_hex(summary.header_crc32c) << '\n'
              << "  header_sha256: " << warpinfer::sanitize_log_text(summary.header_sha256_hex)
              << '\n';
    return 0;
}
