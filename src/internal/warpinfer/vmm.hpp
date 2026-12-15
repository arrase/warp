#pragma once

#include "warpinfer/vmm_reservoir.hpp"

namespace warpinfer {

struct VmmCudaDeviceInfo {
    int device_index = 0;
    size_t min_granularity_bytes = 0U;
    bool vmm_supported = false;
};

// Initializes the CUDA primary context (cudaSetDevice + cudaFree(nullptr)), lazily resolves and
// caches the 12 non-_v2 v10020 VMM Driver API symbols once via CudaDriverLoader, validates
// silicon VMM capability and 2 MiB granularity divisibility, and returns a live VmmDriverOps table.
[[nodiscard]] VmmOutcome<VmmDriverOps> make_cuda_vmm_driver_ops(int device_index = 0);

[[nodiscard]] VmmOutcome<VmmCudaDeviceInfo> query_cuda_vmm_device_info(int device_index = 0);

// Builds a PhysicalPageReservoirConfig wired to PinnedHostMemory::global()'s live pinned/512 MMU
// VRAM overhead guard.
[[nodiscard]] PhysicalPageReservoirConfig
make_cuda_reservoir_config(const TierBudget& budget, uint64_t desktop_reserve_bytes,
                           VmmStreamHandle init_stream = nullptr);

} // namespace warpinfer
