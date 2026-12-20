#pragma once

#include "warp/warp_format.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>

namespace warp {

struct ConvertOptions {
    std::filesystem::path input_dir;
    std::filesystem::path output_path;
    std::string model_id;
    std::string upstream_repo;
    std::string upstream_revision;
    size_t num_threads = 0;
    bool mxfp8_lm_head = false;
};

struct ConvertSummary {
    std::filesystem::path output_path;
    std::string model_id;
    WarpArchId arch_id = WarpArchId::GEMMA4_UNIFIED;
    uint64_t file_size = 0;
    uint32_t header_crc32c = 0;
    std::string header_sha256_hex;
    uint32_t section_count = 0;
    size_t tensor_count = 0;
    size_t quantized_tensors = 0;
};

struct ConvertCliOptions {
    bool show_help = false;
    ConvertOptions convert;
};

struct ConvertCliParseResult {
    ConvertCliOptions options;
    std::string error;
    bool show_usage = false;

    [[nodiscard]] bool ok() const noexcept { return error.empty(); }
};

[[nodiscard]] ConvertCliParseResult parse_convert_cli_args(std::span<const std::string_view> args);
[[nodiscard]] std::string_view convert_cli_usage() noexcept;

[[nodiscard]] Result<ConvertSummary> convert_hf_to_warp(const ConvertOptions& options);

} // namespace warp
