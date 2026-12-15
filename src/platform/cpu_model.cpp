#include "warpinfer/platform.hpp"

#include <cpuid.h>

#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>

namespace warpinfer {
namespace {

std::string trim_ascii(std::string_view sv) {
    size_t start = 0;
    while (start < sv.size() && std::isspace(static_cast<unsigned char>(sv[start])) != 0) {
        ++start;
    }
    size_t end = sv.size();
    while (end > start && std::isspace(static_cast<unsigned char>(sv[end - 1])) != 0) {
        --end;
    }
    return std::string(sv.substr(start, end - start));
}

std::optional<std::string> parse_cpu_model_line(std::string_view line) {
    if (!line.starts_with("model name")) {
        return std::nullopt;
    }
    const size_t colon = line.find(':');
    if (colon == std::string_view::npos) {
        return std::nullopt;
    }
    std::string model = trim_ascii(line.substr(colon + 1));
    if (model.empty()) {
        return std::nullopt;
    }
    return model;
}

std::string detect_cpu_model_cpuid() {
    unsigned int max_ext_leaf = 0;
    unsigned int ebx = 0;
    unsigned int ecx = 0;
    unsigned int edx = 0;
    __cpuid(0x80000000U, max_ext_leaf, ebx, ecx, edx);
    if (max_ext_leaf < 0x80000004U) {
        return {};
    }

    std::array<uint32_t, 12> words{};
    for (unsigned int i = 0; i < 3U; ++i) {
        unsigned int eax = 0;
        __cpuid(0x80000002U + i, eax, ebx, ecx, edx);
        const size_t base = static_cast<size_t>(i) * 4U;
        words[base] = eax;
        words[base + 1U] = ebx;
        words[base + 2U] = ecx;
        words[base + 3U] = edx;
    }

    std::array<char, 49> brand{};
    std::memcpy(brand.data(), words.data(), sizeof(words));
    brand.back() = '\0';
    return trim_ascii(std::string_view(brand.data()));
}

} // namespace

std::string parse_cpu_model(std::string_view cpuinfo_text) {
    size_t pos = 0;
    while (pos < cpuinfo_text.size()) {
        const size_t nl = cpuinfo_text.find('\n', pos);
        const std::string_view line = (nl == std::string_view::npos)
                                          ? cpuinfo_text.substr(pos)
                                          : cpuinfo_text.substr(pos, nl - pos);
        if (auto model = parse_cpu_model_line(line); model.has_value()) {
            return *model;
        }
        if (nl == std::string_view::npos) {
            break;
        }
        pos = nl + 1;
    }
    return "unknown";
}

std::string detect_cpu_model(const std::filesystem::path& cpuinfo_path) {
    std::ifstream cpuinfo(cpuinfo_path);
    std::string line;
    while (std::getline(cpuinfo, line)) {
        if (auto model = parse_cpu_model_line(line); model.has_value()) {
            return *model;
        }
    }
    return "unknown";
}

std::string detect_cpu_model() {
    if (std::string model = detect_cpu_model_cpuid(); !model.empty()) {
        return model;
    }
    return detect_cpu_model("/proc/cpuinfo");
}

} // namespace warpinfer
