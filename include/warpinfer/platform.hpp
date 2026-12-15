#pragma once

#include <filesystem>
#include <string>
#include <string_view>

namespace warpinfer {

[[nodiscard]] std::string parse_cpu_model(std::string_view cpuinfo_text);
[[nodiscard]] std::string detect_cpu_model(const std::filesystem::path& cpuinfo_path);
[[nodiscard]] std::string detect_cpu_model();

} // namespace warpinfer
