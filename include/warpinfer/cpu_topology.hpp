#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace warpinfer {

enum class HybridCoreType : uint8_t {
    Unknown = 0,
    Atom = 0x20,
    Core = 0x40,
};

struct CpuTopologyHooks {
    std::filesystem::path sys_root = "/sys";
    std::optional<std::vector<uint32_t>> affinity_cpus;
    std::optional<bool> cpuid_has_hybrid;
    std::function<HybridCoreType(uint32_t cpu_id)> cpuid_core_type_fn;
};

struct CpuTopologyInfo {
    uint32_t physical_cores = 0;
    uint32_t p_cores = 0;
    uint32_t e_cores = 0;
    bool is_hybrid = false;
    uint32_t numa_node_count = 1;
    uint64_t cpu_llc_bytes = 0;
    std::vector<uint32_t> worker_cpu_ids;
};

[[nodiscard]] std::vector<uint32_t> parse_cpu_list(std::string_view text);
[[nodiscard]] uint64_t parse_sysfs_cache_size(std::string_view text) noexcept;
[[nodiscard]] CpuTopologyInfo probe_cpu_topology(const CpuTopologyHooks& hooks = {});
[[nodiscard]] int32_t read_pci_numa_node(std::string_view pci_bus_id,
                                         const std::filesystem::path& sys_root = "/sys");

[[nodiscard]] uint64_t
compute_ddr_bench_working_set_bytes(uint64_t cpu_llc_bytes,
                                    uint64_t effective_host_avail_bytes) noexcept;
[[nodiscard]] double measure_cpu_ddr_bw_gbs(std::span<const uint32_t> worker_cpu_ids,
                                            uint64_t cpu_llc_bytes,
                                            uint64_t effective_host_avail_bytes,
                                            uint64_t working_set_override_bytes = 0ULL,
                                            uint32_t numa_node_count = 1U);

} // namespace warpinfer
