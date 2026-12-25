#include "warp/pinned_host_memory.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <span>
#include <string>
#include <utility>

namespace warp {

namespace {

[[nodiscard]] Result<bool>
validate_pin_range_args(const HostPinnedBlock& block,
                        std::span<const std::span<std::byte>> registered_ranges, size_t offset,
                        size_t bytes) {
    if (!block || block.mapped_size() == 0U) {
        return Result<bool>::failure("cannot register empty CudaPinned block with CUDA");
    }
    if (bytes == 0U) {
        return Result<bool>::failure("pin_range bytes must be > 0");
    }
    const size_t mapped = block.mapped_size();
    if (offset > mapped || bytes > mapped - offset) {
        return Result<bool>::failure("pin_range extends past mapped CudaPinned block");
    }
    if ((offset % static_cast<size_t>(kHugePageAlign2M)) != 0U) {
        return Result<bool>::failure("pin_range offset must be 2 MiB aligned");
    }
    const size_t end = offset + bytes;
    if ((bytes % static_cast<size_t>(kHugePageAlign2M)) != 0U && end != mapped) {
        return Result<bool>::failure(
            "pin_range bytes must be 2 MiB aligned unless ending at mapped_size");
    }
    for (const std::span<std::byte> existing : registered_ranges) {
        const auto existing_start = static_cast<size_t>(existing.data() - block.data());
        const size_t existing_end = existing_start + existing.size();
        if (offset < existing_end && existing_start < end) {
            return Result<bool>::failure("pin_range overlaps an already-registered range");
        }
    }
    return Result<bool>::success(true);
}

[[nodiscard]] Result<bool> check_host_pointer_mapping_supported() {
    int device = 0;
    if (const cudaError_t dev_err = cudaGetDevice(&device); dev_err != cudaSuccess) {
        return Result<bool>::failure(std::string("cudaGetDevice failed: ") +
                                     cudaGetErrorString(dev_err));
    }
    int can_use_host_ptr = 0;
    if (const cudaError_t attr_err = cudaDeviceGetAttribute(
            &can_use_host_ptr, cudaDevAttrCanUseHostPointerForRegisteredMem, device);
        attr_err != cudaSuccess) {
        return Result<bool>::failure(std::string("cudaDeviceGetAttribute failed: ") +
                                     cudaGetErrorString(attr_err));
    }
    if (can_use_host_ptr != 1) {
        return Result<bool>::failure(
            "current CUDA device does not support direct host pointers for registered memory");
    }
    return Result<bool>::success(true);
}

[[nodiscard]] Result<bool> verify_contiguous_mapped_ptr(std::byte* slice_ptr) {
    void* dev_ptr = nullptr;
    if (const cudaError_t dev_err = cudaHostGetDevicePointer(&dev_ptr, slice_ptr, 0U);
        dev_err != cudaSuccess) {
        return Result<bool>::failure(std::string("cudaHostGetDevicePointer failed: ") +
                                     cudaGetErrorString(dev_err));
    }
    if (dev_ptr != slice_ptr) {
        return Result<bool>::failure(
            "cudaHostGetDevicePointer did not match host pointer; contiguous device_ptr "
            "unavailable");
    }
    return Result<bool>::success(true);
}

} // namespace

// ---- PinnedHostMemory::CudaPinned ----

PinnedHostMemory::CudaPinned::CudaPinned(HostPinnedBlock block) noexcept
    : block_(std::move(block)) {}

PinnedHostMemory::CudaPinned::~CudaPinned() noexcept {
    reset();
}

PinnedHostMemory::CudaPinned::CudaPinned(CudaPinned&& other) noexcept
    : block_(std::move(other.block_)), device_ptr_(other.device_ptr_),
      registered_ranges_(std::move(other.registered_ranges_)),
      registered_bytes_(other.registered_bytes_) {
    other.device_ptr_ = nullptr;
    other.registered_ranges_.clear();
    other.registered_bytes_ = 0U;
}

PinnedHostMemory::CudaPinned& PinnedHostMemory::CudaPinned::operator=(CudaPinned&& other) noexcept {
    if (this != &other) {
        reset();
        block_ = std::move(other.block_);
        device_ptr_ = other.device_ptr_;
        registered_ranges_ = std::move(other.registered_ranges_);
        registered_bytes_ = other.registered_bytes_;
        other.device_ptr_ = nullptr;
        other.registered_ranges_.clear();
        other.registered_bytes_ = 0U;
    }
    return *this;
}

void PinnedHostMemory::CudaPinned::reset() noexcept {
    for (const std::span<std::byte> range : registered_ranges_) {
        if (range.data() != nullptr) {
            (void)cudaHostUnregister(range.data());
        }
    }
    registered_ranges_.clear();
    registered_bytes_ = 0U;
    device_ptr_ = nullptr;
    block_.reset();
}

Result<bool> PinnedHostMemory::CudaPinned::pin_range(size_t offset, size_t bytes,
                                                     HostRegisterMode mode) {
    if (auto valid = validate_pin_range_args(block_, registered_ranges_, offset, bytes);
        !valid.ok()) {
        return valid;
    }
    const bool want_mapped = (mode == HostRegisterMode::PortableMapped);
    if (!registered_ranges_.empty() && (device_ptr_ != nullptr) != want_mapped) {
        return Result<bool>::failure(
            "cannot mix Portable and PortableMapped ranges in one CudaPinned block");
    }
    unsigned int flags = cudaHostRegisterPortable;
    if (want_mapped) {
        if (auto support = check_host_pointer_mapping_supported(); !support.ok()) {
            return support;
        }
        flags |= cudaHostRegisterMapped;
    }

    if (registered_ranges_.size() == registered_ranges_.capacity()) {
        registered_ranges_.reserve(std::max<size_t>(4U, registered_ranges_.capacity() * 2U));
    }

    std::byte* const slice_ptr = block_.data() + offset;
    if (const cudaError_t reg_err = cudaHostRegister(slice_ptr, bytes, flags);
        reg_err != cudaSuccess) {
        return Result<bool>::failure(std::string("cudaHostRegister failed: ") +
                                     cudaGetErrorString(reg_err));
    }

    if (want_mapped) {
        if (auto mapped_ok = verify_contiguous_mapped_ptr(slice_ptr); !mapped_ok.ok()) {
            (void)cudaHostUnregister(slice_ptr);
            return mapped_ok;
        }
        device_ptr_ = block_.data();
    }

    const auto insert_pos = std::ranges::upper_bound(
        registered_ranges_, slice_ptr, std::less<>{},
        [](const std::span<std::byte> range) noexcept { return range.data(); });
    registered_ranges_.insert(insert_pos, std::span<std::byte>(slice_ptr, bytes));
    registered_bytes_ += bytes;
    return Result<bool>::success(true);
}

Result<bool> PinnedHostMemory::CudaPinned::pin_with_cuda(HostRegisterMode mode) {
    if (!registered_ranges_.empty()) {
        return Result<bool>::failure("CudaPinned block is already registered with CUDA");
    }
    return pin_range(0U, block_.mapped_size(), mode);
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
    return ReserveOutcome{CudaPinned(std::move(*raw.block)), WARP_OK, {}};
}

HostMlockedOutcome PinnedHostMemory::reserve_mlocked(size_t logical_size, const HostMlockOps* ops) {
    return tracker_.reserve_mlocked(logical_size, ops);
}

} // namespace warp
