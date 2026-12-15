#include "warpinfer/pinned_host_memory.hpp"

#include <cuda_runtime.h>

#include <string>
#include <utility>

namespace warpinfer {

// ---- PinnedHostMemory::CudaPinned ----

PinnedHostMemory::CudaPinned::CudaPinned(HostPinnedBlock block) noexcept
    : block_(std::move(block)) {}

PinnedHostMemory::CudaPinned::~CudaPinned() noexcept {
    reset();
}

PinnedHostMemory::CudaPinned::CudaPinned(CudaPinned&& other) noexcept
    : block_(std::move(other.block_)), device_ptr_(other.device_ptr_),
      registered_(other.registered_) {
    other.device_ptr_ = nullptr;
    other.registered_ = false;
}

PinnedHostMemory::CudaPinned& PinnedHostMemory::CudaPinned::operator=(CudaPinned&& other) noexcept {
    if (this != &other) {
        reset();
        block_ = std::move(other.block_);
        device_ptr_ = other.device_ptr_;
        registered_ = other.registered_;
        other.device_ptr_ = nullptr;
        other.registered_ = false;
    }
    return *this;
}

void PinnedHostMemory::CudaPinned::reset() noexcept {
    if (registered_ && block_.data() != nullptr) {
        (void)cudaHostUnregister(block_.data());
    }
    device_ptr_ = nullptr;
    registered_ = false;
    block_.reset();
}

Result<bool> PinnedHostMemory::CudaPinned::pin_with_cuda(HostRegisterMode mode) {
    if (!block_ || block_.mapped_size() == 0U) {
        return Result<bool>::failure("cannot register empty CudaPinned block with CUDA");
    }
    if (registered_) {
        return Result<bool>::failure("CudaPinned block is already registered with CUDA");
    }

    unsigned int flags = cudaHostRegisterPortable;
    if (mode == HostRegisterMode::PortableMapped) {
        flags |= cudaHostRegisterMapped;
    }

    const cudaError_t reg_err = cudaHostRegister(block_.data(), block_.mapped_size(), flags);
    if (reg_err != cudaSuccess) {
        return Result<bool>::failure(std::string("cudaHostRegister failed: ") +
                                     cudaGetErrorString(reg_err));
    }

    if (mode == HostRegisterMode::PortableMapped) {
        void* dev_ptr = nullptr;
        const cudaError_t dev_err = cudaHostGetDevicePointer(&dev_ptr, block_.data(), 0U);
        if (dev_err != cudaSuccess) {
            (void)cudaHostUnregister(block_.data());
            return Result<bool>::failure(std::string("cudaHostGetDevicePointer failed: ") +
                                         cudaGetErrorString(dev_err));
        }
        device_ptr_ = dev_ptr;
    }

    registered_ = true;
    return Result<bool>::success(true);
}

// ---- PinnedHostMemory ----

PinnedHostMemory::PinnedHostMemory(uint64_t host_pinned_budget_bytes,
                                   uint64_t vram_mmu_budget_bytes,
                                   CmaFreeProvider cma_free_provider)
    : tracker_(host_pinned_budget_bytes, vram_mmu_budget_bytes, std::move(cma_free_provider)) {}

PinnedHostMemory& PinnedHostMemory::global(uint64_t initial_budget_hint) {
    static auto* const instance = new PinnedHostMemory(
        (initial_budget_hint > 0ULL) ? initial_budget_hint
                                     : probe_host_memory().max_pinned_ram_budget_bytes);
    return *instance;
}

PinnedHostMemory::ReserveOutcome PinnedHostMemory::reserve_unregistered(size_t logical_size) {
    HostReserveOutcome raw = tracker_.reserve(logical_size);
    if (!raw.ok()) {
        return ReserveOutcome{std::nullopt, raw.status, std::move(raw.error)};
    }
    return ReserveOutcome{CudaPinned(std::move(*raw.block)), WI_OK, {}};
}

} // namespace warpinfer
