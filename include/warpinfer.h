#ifndef WARPINFER_H
#define WARPINFER_H

#include <stdint.h>

#ifdef __cplusplus
#define WI_INTERNAL_NOEXCEPT noexcept
extern "C" {
#else
#define WI_INTERNAL_NOEXCEPT
#endif

#define WI_PROBER_FLAG_NONE 0U
#define WI_PROBER_FLAG_SKIP_BENCHMARKS (1U << 0U)

#define WI_PROBER_MAX_WORKERS 256U
#define WI_PROBER_NAME_BUF_SIZE 128U
#define WI_PROBER_PCI_BUS_ID_SIZE 32U
#define WI_PROBER_VERSION_BUF_SIZE 64U

typedef enum wi_status_t {
    WI_OK = 0,
    WI_ERR_INVALID_ARG = 1,
    WI_ERR_STRUCT_SIZE = 2,
    WI_ERR_CUDA = 3,
    WI_ERR_UNSUPPORTED_GPU = 4,
    WI_ERR_OUT_OF_MEMORY = 5,
    WI_REFUSED_CAPACITY = 6,
    WI_ERR_INTERNAL = 7
} wi_status_t;

typedef enum wi_gpu_tier_t {
    WI_TIER_UNKNOWN = 0,
    WI_TIER_16G = 1,
    WI_TIER_24G = 2,
    WI_TIER_32G = 3,
    WI_TIER_48G = 4,
    WI_TIER_96G = 5
} wi_gpu_tier_t;

typedef enum wi_profile_t {
    WI_PROFILE_HYBRID_ELASTIC = 0,
    WI_PROFILE_FULL_RESIDENT = 1
} wi_profile_t;

typedef enum wi_cpu_isa_t {
    WI_CPU_ISA_SSE2 = 0,
    WI_CPU_ISA_AVX2 = 1,
    WI_CPU_ISA_AVX2_VNNI = 2
} wi_cpu_isa_t;

typedef struct wi_prober_options_t {
    uint32_t struct_size;
    int32_t device_index;
    uint64_t desktop_reserve_bytes;
    uint32_t flags;
    uint32_t reserved;
} wi_prober_options_t;

typedef struct wi_prober_result_t {
    uint32_t struct_size;
    int32_t device_index;
    char gpu_name[WI_PROBER_NAME_BUF_SIZE];
    char gpu_slug[WI_PROBER_NAME_BUF_SIZE];
    char pci_bus_id[WI_PROBER_PCI_BUS_ID_SIZE];
    char cuda_version[WI_PROBER_VERSION_BUF_SIZE];
    char driver_version[WI_PROBER_VERSION_BUF_SIZE];
    char cpu_model[WI_PROBER_NAME_BUF_SIZE];
    uint32_t compute_major;
    uint32_t compute_minor;
    uint32_t sm_count;
    uint32_t is_geforce;
    uint32_t is_desktop;
    uint32_t nvml_available;
    int32_t gpu_numa_node;
    uint32_t numa_node_count;
    uint32_t sm_clock_rated_mhz; /* cudaDevAttrClockRate / 1000 (telemetry only) */
    uint32_t sm_clock_mhz;       /* sustained SM clock under tensor-core load (0 if skipped) */
    uint32_t nvml_max_sm_clock_mhz;
    uint32_t nvml_active_sm_clock_mhz;
    uint32_t pcie_curr_gen;
    uint32_t pcie_curr_width;
    uint32_t pcie_max_gen;
    uint32_t pcie_max_width;
    uint32_t tier;
    uint32_t tier_default_profile;
    uint32_t cpu_moe_capable;
    uint32_t green_ctx_enabled;
    uint32_t green_ctx_p0_sms;
    uint32_t green_ctx_backfill_sms;
    uint32_t p2_quantum_us;
    uint32_t benchmarks_skipped;
    uint32_t cpu_isa;
    uint32_t cpu_physical_cores;
    uint32_t cpu_p_cores;
    uint32_t cpu_e_cores;
    uint32_t cpu_worker_count;
    uint32_t cpu_is_hybrid;
    uint32_t cma_nohugepage_required;
    uint32_t cgroup_limited;
    uint64_t l2_cache_bytes;
    uint64_t vram_total_bytes;
    uint64_t vram_free_bytes;
    uint64_t vram_usable_bytes;
    uint64_t desktop_reserve_bytes;
    uint64_t va_scratch_bytes;
    uint64_t cuda_graphs_pool_bytes;
    uint64_t cublaslt_workspaces_bytes;
    uint64_t base_runtime_overhead_bytes;
    uint64_t vram_budget_for_arenas_bytes;
    uint64_t cpu_llc_bytes;
    uint64_t host_mem_total_bytes;
    uint64_t host_mem_available_bytes;
    uint64_t cma_total_bytes;
    uint64_t cma_free_bytes;
    uint64_t cgroup_limit_bytes;
    uint64_t cgroup_current_bytes;
    uint64_t cgroup_inactive_file_bytes;
    uint64_t cgroup_available_bytes;
    uint64_t effective_host_total_bytes;
    uint64_t effective_host_avail_bytes;
    uint64_t os_ram_reserve_bytes;
    uint64_t max_pinned_ram_budget_bytes;
    uint64_t rlimit_memlock_bytes;
    uint64_t vm_lck_bytes;
    uint64_t rlimit_memlock_remaining_bytes;
    uint64_t max_mlock_budget_bytes;
    double gddr7_bw_gbs;
    double ddr_bw_gbs;
    double pcie_h2d_gbs;
    double pcie_d2h_gbs;
    double bf16_tflops;
    double fp8_tflops;
    double int8_tops;
    double nvfp4_tflops;
    double probe_duration_ms;
    uint32_t worker_cpu_ids[WI_PROBER_MAX_WORKERS];
} wi_prober_result_t;

wi_status_t wi_prober_run(const wi_prober_options_t* opts,
                          wi_prober_result_t* out) WI_INTERNAL_NOEXCEPT;

#undef WI_INTERNAL_NOEXCEPT

#ifdef __cplusplus
}
#endif

#endif /* WARPINFER_H */
