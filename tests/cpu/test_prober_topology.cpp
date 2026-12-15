#include "prober_test_helpers.hpp"

#include "warpinfer/cpu_topology.hpp"
#include "warpinfer/host_memory.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace warpinfer {
namespace {

using prober_test::ScopedTempDir;
using prober_test::write_text_file;

void write_cache_index(const std::filesystem::path& sys_root, uint32_t cpu_id, uint32_t index,
                       std::string_view type, uint32_t level, std::string_view size,
                       std::optional<std::string_view> shared_cpu_list) {
    const auto dir = sys_root / "devices/system/cpu" / ("cpu" + std::to_string(cpu_id)) / "cache" /
                     ("index" + std::to_string(index));
    write_text_file(dir / "type", std::string(type) + "\n");
    write_text_file(dir / "level", std::to_string(level) + "\n");
    write_text_file(dir / "size", std::string(size) + "\n");
    if (shared_cpu_list.has_value()) {
        write_text_file(dir / "shared_cpu_list", std::string(*shared_cpu_list) + "\n");
    }
}

// ============================================================================
// Hybrid CPU Topology, Multi-CCD LLC, NUMA, and SSE2 DDR bench
// ============================================================================

TEST(CpuTopologyParsersTest, ParsesCpuListsAndSysfsCacheSizes) {
    EXPECT_EQ(parse_cpu_list("0-3,8,10-11\n"), (std::vector<uint32_t>{0, 1, 2, 3, 8, 10, 11}));
    EXPECT_EQ(parse_cpu_list(" 5, 2-4 , 3, 0, 2-2 "), (std::vector<uint32_t>{0, 2, 3, 4, 5}));
    EXPECT_TRUE(parse_cpu_list("").empty());
    EXPECT_TRUE(parse_cpu_list("   \t\n").empty());
    EXPECT_EQ(parse_cpu_list("abc, 1, 5-2, 7-x, 3, , 0-999999"), (std::vector<uint32_t>{1, 3}));

    EXPECT_EQ(parse_sysfs_cache_size("32K\n"), 32ULL * kKiB);
    EXPECT_EQ(parse_sysfs_cache_size("32k"), 32ULL * kKiB);
    EXPECT_EQ(parse_sysfs_cache_size("32M\n"), 32ULL * kMiB);
    EXPECT_EQ(parse_sysfs_cache_size("16m"), 16ULL * kMiB);
    EXPECT_EQ(parse_sysfs_cache_size("1G"), 1ULL * kGiB);
    EXPECT_EQ(parse_sysfs_cache_size("2g"), 2ULL * kGiB);
    EXPECT_EQ(parse_sysfs_cache_size("4096B"), 4096ULL);
    EXPECT_EQ(parse_sysfs_cache_size("4096b"), 4096ULL);
    EXPECT_EQ(parse_sysfs_cache_size("4096"), 4096ULL);
    EXPECT_EQ(parse_sysfs_cache_size(""), 0ULL);
    EXPECT_EQ(parse_sysfs_cache_size("   "), 0ULL);
    EXPECT_EQ(parse_sysfs_cache_size("M"), 0ULL);
    EXPECT_EQ(parse_sysfs_cache_size("abcM"), 0ULL);
    EXPECT_EQ(parse_sysfs_cache_size("99999999999999999G"), 0ULL);
}

TEST(CpuTopologyFixtureTest, HybridPmuSmtDedupAffinityAndUnderflowGuards) {
    ScopedTempDir tmp;
    const auto& sys = tmp.path();

    // 6 P-cores x 2 SMT = CPUs 0..11, 4 E-cores = CPUs 12..15.
    write_text_file(sys / "devices/system/cpu/online", "0-15\n");
    for (uint32_t core = 0; core < 6U; ++core) {
        const std::string sib =
            std::to_string(core * 2U) + "," + std::to_string(core * 2U + 1U) + "\n";
        write_text_file(sys / "devices/system/cpu" / ("cpu" + std::to_string(core * 2U)) /
                            "topology/core_cpus_list",
                        sib);
        write_text_file(sys / "devices/system/cpu" / ("cpu" + std::to_string(core * 2U + 1U)) /
                            "topology/core_cpus_list",
                        sib);
    }
    for (uint32_t cpu = 12U; cpu < 16U; ++cpu) {
        write_text_file(sys / "devices/system/cpu" / ("cpu" + std::to_string(cpu)) /
                            "topology/core_cpus_list",
                        std::to_string(cpu) + "\n");
    }
    write_text_file(sys / "devices/cpu_core/cpus", "0-11\n");
    write_text_file(sys / "devices/cpu_atom/cpus", "12-13\n");
    write_text_file(sys / "devices/cpu_lowpower/cpus", "14-15\n");

    // Full affinity: 6P + 4E -> 9 workers [2,4,6,8,10,12,13,14,15].
    CpuTopologyHooks hooks;
    hooks.sys_root = sys;
    hooks.affinity_cpus =
        std::vector<uint32_t>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    const auto full = probe_cpu_topology(hooks);
    EXPECT_EQ(full.p_cores, 6U);
    EXPECT_EQ(full.e_cores, 4U);
    EXPECT_EQ(full.physical_cores, 10U);
    EXPECT_TRUE(full.is_hybrid);
    EXPECT_EQ(full.worker_cpu_ids, (std::vector<uint32_t>{2, 4, 6, 8, 10, 12, 13, 14, 15}));

    // Affinity intersection (odd SMT threads only on P-cores 0..2 + E-cores 12,13).
    hooks.affinity_cpus = std::vector<uint32_t>{1, 3, 5, 12, 13};
    const auto odd = probe_cpu_topology(hooks);
    EXPECT_EQ(odd.p_cores, 3U);
    EXPECT_EQ(odd.e_cores, 2U);
    EXPECT_EQ(odd.physical_cores, 5U);
    EXPECT_TRUE(odd.is_hybrid);
    EXPECT_EQ(odd.worker_cpu_ids, (std::vector<uint32_t>{3, 5, 12, 13}));

    // Underflow guard: P=0, E=4 -> 3 workers (e_cores[1..3]).
    hooks.affinity_cpus = std::vector<uint32_t>{12, 13, 14, 15};
    const auto p0_e4 = probe_cpu_topology(hooks);
    EXPECT_EQ(p0_e4.p_cores, 0U);
    EXPECT_EQ(p0_e4.e_cores, 4U);
    EXPECT_EQ(p0_e4.worker_cpu_ids, (std::vector<uint32_t>{13, 14, 15}));

    // Underflow guard: P=0, E=1 -> 1 worker (e_cores[0]).
    hooks.affinity_cpus = std::vector<uint32_t>{12};
    const auto p0_e1 = probe_cpu_topology(hooks);
    EXPECT_EQ(p0_e1.p_cores, 0U);
    EXPECT_EQ(p0_e1.e_cores, 1U);
    EXPECT_EQ(p0_e1.worker_cpu_ids, (std::vector<uint32_t>{12}));

    // Underflow guard: P=1, E=0 -> 1 worker (p_cores[0]).
    hooks.affinity_cpus = std::vector<uint32_t>{0, 1};
    const auto p1_e0 = probe_cpu_topology(hooks);
    EXPECT_EQ(p1_e0.p_cores, 1U);
    EXPECT_EQ(p1_e0.e_cores, 0U);
    EXPECT_EQ(p1_e0.worker_cpu_ids, (std::vector<uint32_t>{0}));

    // Underflow guard: P=1, E=3 -> 3 workers (e_cores[0..2]).
    hooks.affinity_cpus = std::vector<uint32_t>{0, 12, 13, 14};
    const auto p1_e3 = probe_cpu_topology(hooks);
    EXPECT_EQ(p1_e3.p_cores, 1U);
    EXPECT_EQ(p1_e3.e_cores, 3U);
    EXPECT_EQ(p1_e3.worker_cpu_ids, (std::vector<uint32_t>{12, 13, 14}));
}

TEST(CpuTopologyFixtureTest, CpuidFallbackHomogeneousFallbackThreadSiblingsAndMultiCcdLlc) {
    ScopedTempDir tmp;
    const auto& sys = tmp.path();

    // 8 physical cores (0..7), no PMU sysfs, using thread_siblings_list fallback, 2 CCDs.
    write_text_file(sys / "devices/system/cpu/online", "0-7\n");
    for (uint32_t cpu = 0; cpu < 8U; ++cpu) {
        write_text_file(sys / "devices/system/cpu" / ("cpu" + std::to_string(cpu)) /
                            "topology/thread_siblings_list",
                        std::to_string(cpu) + "\n");

        // Per-core L1 Data, L1 Instruction, bogus L4 Instruction (must be ignored), L2, and
        // per-CCD shared 32M L3 Unified.
        write_cache_index(sys, cpu, 0U, "Data", 1U, "32K", std::to_string(cpu));
        write_cache_index(sys, cpu, 1U, "Instruction", 1U, "32K", std::to_string(cpu));
        write_cache_index(sys, cpu, 2U, "Unified", 2U, "1M", std::to_string(cpu));
        write_cache_index(sys, cpu, 3U, "Unified", 3U, "32M", (cpu < 4U) ? "0-3" : "4-7");
        write_cache_index(sys, cpu, 4U, "Instruction", 4U, "128M", "0-7");
    }
    // Add non-index dir and incomplete index dir on cpu1 to test cache scanner resilience.
    std::filesystem::create_directories(sys / "devices/system/cpu/cpu1/cache/other_dir");
    write_text_file(sys / "devices/system/cpu/cpu1/cache/index9/type", "Unified\n");

    // 1. CPUID hybrid fallback (no PMU sysfs).
    CpuTopologyHooks cpuid_hooks;
    cpuid_hooks.sys_root = sys;
    cpuid_hooks.affinity_cpus = std::vector<uint32_t>{0, 1, 2, 3, 4, 5, 6, 7};
    cpuid_hooks.cpuid_has_hybrid = true;
    cpuid_hooks.cpuid_core_type_fn = [](uint32_t cpu_id) {
        return (cpu_id < 4U) ? HybridCoreType::Core : HybridCoreType::Atom;
    };
    const auto cpuid_topo = probe_cpu_topology(cpuid_hooks);
    EXPECT_EQ(cpuid_topo.p_cores, 4U);
    EXPECT_EQ(cpuid_topo.e_cores, 4U);
    EXPECT_EQ(cpuid_topo.physical_cores, 8U);
    EXPECT_TRUE(cpuid_topo.is_hybrid);
    EXPECT_EQ(cpuid_topo.worker_cpu_ids, (std::vector<uint32_t>{1, 2, 3, 4, 5, 6, 7}));
    EXPECT_EQ(cpuid_topo.cpu_llc_bytes, 64ULL * kMiB);
    EXPECT_EQ(cpuid_topo.numa_node_count, 1U);

    // 2. Homogeneous fallback + 2 NUMA nodes.
    write_text_file(sys / "devices/system/node/online", "0-1\n");
    CpuTopologyHooks homo_hooks;
    homo_hooks.sys_root = sys;
    homo_hooks.affinity_cpus = std::vector<uint32_t>{0, 1, 2, 3, 4, 5, 6, 7};
    homo_hooks.cpuid_has_hybrid = false;
    const auto homo_topo = probe_cpu_topology(homo_hooks);
    EXPECT_EQ(homo_topo.p_cores, 8U);
    EXPECT_EQ(homo_topo.e_cores, 0U);
    EXPECT_FALSE(homo_topo.is_hybrid);
    EXPECT_EQ(homo_topo.cpu_llc_bytes, 64ULL * kMiB);
    EXPECT_EQ(homo_topo.numa_node_count, 2U);

    // 3. PCI NUMA node lookup (uppercase hex normalized to lowercase, UMA -1, traversal guard).
    write_text_file(sys / "bus/pci/devices/0000:0a:00.0/numa_node", "1\n");
    write_text_file(sys / "bus/pci/devices/0000:0b:00.0/numa_node", "-1\n");
    EXPECT_EQ(read_pci_numa_node("0000:0A:00.0", sys), 1);
    EXPECT_EQ(read_pci_numa_node(" 0000:0a:00.0 ", sys), 1);
    EXPECT_EQ(read_pci_numa_node("0000:0B:00.0", sys), -1);
    EXPECT_EQ(read_pci_numa_node("0000:ff:00.0", sys), -1);
    EXPECT_EQ(read_pci_numa_node("", sys), -1);
    EXPECT_EQ(read_pci_numa_node(".", sys), -1);
    EXPECT_EQ(read_pci_numa_node("../0000:0a:00.0", sys), -1);
    EXPECT_EQ(read_pci_numa_node("0000:0a:00.0/../../etc", sys), -1);
    EXPECT_EQ(read_pci_numa_node("0000:0a:00.0\\bad", sys), -1);
}

TEST(CpuTopologyFixtureTest, ExercisesLiveCpuidFallbackAndMissingSysfsFiles) {
    const CpuTopologyInfo live = probe_cpu_topology();
    ASSERT_FALSE(live.worker_cpu_ids.empty());
    const uint32_t live_cpu = live.worker_cpu_ids.front();

    // 1. Temp sysfs without PMU files and cpuid_has_hybrid == std::nullopt exercises
    //    query_cpuid_has_hybrid().
    {
        ScopedTempDir tmp;
        const auto& sys = tmp.path();
        write_text_file(sys / "devices/system/cpu/online", std::to_string(live_cpu) + "\n");

        CpuTopologyHooks hooks;
        hooks.sys_root = sys;
        hooks.affinity_cpus = std::vector<uint32_t>{live_cpu};
        const auto topo = probe_cpu_topology(hooks);
        EXPECT_EQ(topo.physical_cores, 1U);
        EXPECT_EQ(topo.p_cores + topo.e_cores, 1U);
        EXPECT_EQ(topo.worker_cpu_ids, std::vector<uint32_t>{live_cpu});
    }

    // 2. Temp sysfs without PMU files, cpuid_has_hybrid == true, empty cpuid_core_type_fn, and
    //    affinity_cpus = {live_cpu} exercises query_cpuid_core_type_on_cpu() and
    //    ScopedAffinityRestore cleanly on any Linux x86-64 host.
    {
        ScopedTempDir tmp;
        const auto& sys = tmp.path();
        write_text_file(sys / "devices/system/cpu/online", std::to_string(live_cpu) + "\n");

        CpuTopologyHooks hooks;
        hooks.sys_root = sys;
        hooks.affinity_cpus = std::vector<uint32_t>{live_cpu};
        hooks.cpuid_has_hybrid = true;
        const auto topo = probe_cpu_topology(hooks);
        EXPECT_EQ(topo.physical_cores, 1U);
        EXPECT_EQ(topo.p_cores + topo.e_cores, 1U);
        EXPECT_EQ(topo.worker_cpu_ids, std::vector<uint32_t>{live_cpu});
    }

    // 3. Temp sysfs missing online, topology, and shared_cpu_list (marks {cpu_id} only), plus a
    //    CPU missing cache directory altogether.
    {
        ScopedTempDir tmp;
        const auto& sys = tmp.path();
        write_cache_index(sys, 1U, 3U, "Unified", 3U, "16M", std::nullopt);
        write_cache_index(sys, 2U, 3U, "Unified", 3U, "16M", std::nullopt);

        CpuTopologyHooks hooks;
        hooks.sys_root = sys;
        hooks.affinity_cpus = std::vector<uint32_t>{0U, 1U, 2U, 3U};
        hooks.cpuid_has_hybrid = false;
        const auto topo = probe_cpu_topology(hooks);
        EXPECT_EQ(topo.physical_cores, 4U);
        EXPECT_EQ(topo.p_cores, 4U);
        EXPECT_EQ(topo.e_cores, 0U);
        EXPECT_EQ(topo.worker_cpu_ids, (std::vector<uint32_t>{1U, 2U, 3U}));
        EXPECT_EQ(topo.cpu_llc_bytes, 32ULL * kMiB);
    }
}

TEST(CpuTopologyLiveAndDdrBenchTest, LiveProbeWorkingSetAndFastSse2DdrBench) {
    const CpuTopologyInfo live = probe_cpu_topology();
    EXPECT_GE(live.physical_cores, 1U);
    EXPECT_EQ(live.p_cores + live.e_cores, live.physical_cores);
    EXPECT_FALSE(live.worker_cpu_ids.empty());
    EXPECT_GE(live.numa_node_count, 1U);

    // compute_ddr_bench_working_set_bytes edge cases.
    EXPECT_EQ(compute_ddr_bench_working_set_bytes(32ULL * kMiB, 32ULL * kGiB), 96ULL * kMiB);
    EXPECT_EQ(compute_ddr_bench_working_set_bytes(16ULL * kMiB, 32ULL * kGiB), 64ULL * kMiB);
    EXPECT_EQ(compute_ddr_bench_working_set_bytes(128ULL * kMiB, 64ULL * kGiB), 256ULL * kMiB);
    EXPECT_EQ(
        compute_ddr_bench_working_set_bytes(std::numeric_limits<uint64_t>::max(), 64ULL * kGiB),
        256ULL * kMiB);
    EXPECT_EQ(compute_ddr_bench_working_set_bytes(32ULL * kMiB, 256ULL * kMiB), 32ULL * kMiB);
    EXPECT_EQ(compute_ddr_bench_working_set_bytes(32ULL * kMiB, 8ULL * kMiB), 0ULL);

    // Degenerate measure_cpu_ddr_bw_gbs inputs.
    EXPECT_DOUBLE_EQ(measure_cpu_ddr_bw_gbs({}, 32ULL * kMiB, 32ULL * kGiB), 0.0);
    EXPECT_DOUBLE_EQ(measure_cpu_ddr_bw_gbs(live.worker_cpu_ids, 32ULL * kMiB, 0ULL, 64ULL), 0.0);
    EXPECT_DOUBLE_EQ(measure_cpu_ddr_bw_gbs(live.worker_cpu_ids, 32ULL * kMiB, 0ULL, 0ULL), 0.0);

    // Fast SSE2 DDR microbenchmark smoke tests exercising both single-NUMA dynamic work-stealing
    // and multi-NUMA static slice paths with small 4 MiB override (< 2 ms even under ASan).
    const size_t bench_threads = std::min<size_t>(live.worker_cpu_ids.size(), 2U);
    const std::span<const uint32_t> workers(live.worker_cpu_ids.data(), bench_threads);
    const double bw_dynamic_gbs = measure_cpu_ddr_bw_gbs(workers, 0ULL, 0ULL, 4ULL * kMiB, 1U);
    EXPECT_TRUE(std::isfinite(bw_dynamic_gbs));
    EXPECT_GT(bw_dynamic_gbs, 0.0);

    const double bw_static_gbs = measure_cpu_ddr_bw_gbs(workers, 0ULL, 0ULL, 4ULL * kMiB, 2U);
    EXPECT_TRUE(std::isfinite(bw_static_gbs));
    EXPECT_GT(bw_static_gbs, 0.0);
}

} // namespace
} // namespace warpinfer
