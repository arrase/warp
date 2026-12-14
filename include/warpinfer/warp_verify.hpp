#pragma once

#include "warpinfer/warp_format.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace warpinfer {

struct VerifyOptions {
    bool quick = false;
    size_t num_threads = 0;
};

struct VerifySectionReport {
    std::string name;
    uint64_t offset = 0;
    uint64_t size = 0;
    uint64_t stored_size = 0;
    uint32_t alignment = 0;
    std::string sha256_hex;
    bool sha256_verified = false;
};

struct VerifyReport {
    bool valid = false;
    std::filesystem::path path;
    uint64_t file_size = 0;
    uint32_t arch_id = 0;
    std::string arch_name;
    uint32_t header_crc32c = 0;
    std::string header_sha256_hex;
    uint32_t section_count = 0;
    size_t tensor_count = 0;
    bool quick = false;
    std::vector<VerifySectionReport> sections;
    std::vector<std::string> errors;
};

struct VerifyCliOptions {
    bool show_help = false;
    bool json_output = false;
    std::filesystem::path input_path;
    VerifyOptions verify;
};

struct VerifyCliParseResult {
    VerifyCliOptions options;
    std::string error;
    bool show_usage = false;

    [[nodiscard]] bool ok() const noexcept { return error.empty(); }
};

[[nodiscard]] VerifyCliParseResult parse_verify_cli_args(std::span<const std::string_view> args);
[[nodiscard]] std::string_view verify_cli_usage() noexcept;

[[nodiscard]] VerifyReport verify_warp_file(const std::filesystem::path& path,
                                            const VerifyOptions& options = {});
[[nodiscard]] std::string verify_report_to_json(const VerifyReport& report);
[[nodiscard]] std::string verify_report_to_text(const VerifyReport& report);

} // namespace warpinfer
