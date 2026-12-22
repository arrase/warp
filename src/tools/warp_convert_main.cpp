#include "warp/warp_convert.hpp"
#include "warp/warp_convert_gpu.hpp"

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

    const warp::ConvertCliParseResult parsed = warp::parse_convert_cli_args(args);
    if (!parsed.ok()) {
        std::cerr << "error: " << warp::sanitize_log_text(parsed.error) << '\n';
        if (parsed.show_usage) {
            std::cerr << warp::convert_cli_usage();
        }
        return 1;
    }
    if (parsed.options.show_help) {
        std::cout << warp::convert_cli_usage();
        return 0;
    }

    warp::GpuQuantizerSession gpu_session(parsed.options.convert.device_index,
                                          parsed.options.convert.calibration_dir);
    const warp::ConvertQuantBackend quant_backend = gpu_session.backend();
    const auto result = warp::convert_hf_to_warp(parsed.options.convert, &quant_backend);
    if (!result.ok()) {
        std::cerr << "error: " << warp::sanitize_log_text(result.error) << '\n';
        return 1;
    }

    const warp::ConvertSummary& summary = *result.value;
    std::cout << "Converted " << warp::sanitize_log_text(summary.output_path.string()) << '\n'
              << "  model_id: " << warp::sanitize_log_text(summary.model_id) << '\n'
              << "  arch: " << warp::warp_arch_name(summary.arch_id) << '\n'
              << "  file_size: " << summary.file_size << " B\n"
              << "  sections: " << summary.section_count << ", tensors: " << summary.tensor_count
              << " (quantized: " << summary.quantized_tensors << ")\n"
              << "  header_crc32c: " << format_u32_hex(summary.header_crc32c) << '\n'
              << "  header_sha256: " << warp::sanitize_log_text(summary.header_sha256_hex) << '\n';
    return 0;
}
