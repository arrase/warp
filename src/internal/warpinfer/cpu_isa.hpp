#pragma once

#include <cstdint>
#include <string_view>

namespace warpinfer {

enum class CpuIsa : uint8_t {
    SSE2,
    AVX2,
    AVX2_VNNI,
};

struct CpuIdSnapshot {
    uint32_t max_basic_leaf = 0;
    uint32_t leaf1_ecx = 0;
    uint64_t xcr0 = 0;
    uint32_t leaf7_0_eax = 0;
    uint32_t leaf7_0_ebx = 0;
    uint32_t leaf7_1_eax = 0;
};

[[nodiscard]] CpuIsa detect_cpu_isa(const CpuIdSnapshot& snapshot) noexcept;
[[nodiscard]] CpuIsa detect_cpu_isa() noexcept;
[[nodiscard]] std::string_view cpu_isa_name(CpuIsa isa) noexcept;

} // namespace warpinfer
