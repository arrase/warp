#pragma once

#include "warpinfer.h"
#include "warpinfer/host_memory.hpp"
#include "warpinfer/result.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace warpinfer {

enum class HostRegisterMode : uint8_t {
    Portable,       // cudaHostRegisterPortable (DMA-only host arena)
    PortableMapped, // cudaHostRegisterPortable | cudaHostRegisterMapped + cudaHostGetDevicePointer
};

class PinnedHostMemory {
  public:
    class CudaPinned {
      public:
        CudaPinned() = default;
        ~CudaPinned() noexcept;

        CudaPinned(const CudaPinned&) = delete;
        CudaPinned& operator=(const CudaPinned&) = delete;

        CudaPinned(CudaPinned&& other) noexcept;
        CudaPinned& operator=(CudaPinned&& other) noexcept;

        [[nodiscard]] Result<bool> pin_range(size_t offset, size_t bytes, HostRegisterMode mode);
        [[nodiscard]] Result<bool> pin_with_cuda(HostRegisterMode mode);
        void reset() noexcept;

        [[nodiscard]] std::byte* data() noexcept { return block_.data(); }
        [[nodiscard]] const std::byte* data() const noexcept { return block_.data(); }
        [[nodiscard]] size_t logical_size() const noexcept { return block_.logical_size(); }
        [[nodiscard]] size_t mapped_size() const noexcept { return block_.mapped_size(); }
        [[nodiscard]] uint64_t driver_ram_overhead_bytes() const noexcept {
            return block_.driver_ram_overhead_bytes();
        }
        [[nodiscard]] uint64_t mmu_vram_overhead_bytes() const noexcept {
            return block_.mmu_vram_overhead_bytes();
        }
        [[nodiscard]] void* device_ptr() const noexcept { return device_ptr_; }
        [[nodiscard]] std::span<const std::span<std::byte>> registered_ranges() const noexcept {
            return registered_ranges_;
        }
        [[nodiscard]] bool is_registered() const noexcept {
            return block_.mapped_size() > 0U && registered_bytes_ == block_.mapped_size();
        }
        [[nodiscard]] bool nohugepage_applied() const noexcept {
            return block_.nohugepage_applied();
        }
        [[nodiscard]] explicit operator bool() const noexcept { return static_cast<bool>(block_); }

      private:
        friend class PinnedHostMemory;

        explicit CudaPinned(HostPinnedBlock block) noexcept;

        HostPinnedBlock block_;
        void* device_ptr_ = nullptr;
        std::vector<std::span<std::byte>> registered_ranges_;
        size_t registered_bytes_ = 0U;
    };

    struct ReserveOutcome {
        std::optional<CudaPinned> block;
        wi_status_t status = WI_OK;
        std::string error;

        [[nodiscard]] bool ok() const noexcept { return status == WI_OK && block.has_value(); }
    };

    explicit PinnedHostMemory(uint64_t host_pinned_budget_bytes,
                              uint64_t vram_mmu_budget_bytes = 0ULL,
                              CmaFreeProvider cma_free_provider = {});
    ~PinnedHostMemory() = default;

    PinnedHostMemory(const PinnedHostMemory&) = delete;
    PinnedHostMemory& operator=(const PinnedHostMemory&) = delete;
    PinnedHostMemory(PinnedHostMemory&&) = delete;
    PinnedHostMemory& operator=(PinnedHostMemory&&) = delete;

    [[nodiscard]] static PinnedHostMemory& global(uint64_t initial_budget_hint = 0ULL);

    [[nodiscard]] ReserveOutcome reserve_unregistered(size_t logical_size);

    [[nodiscard]] uint64_t active_pinned_bytes() const noexcept {
        return tracker_.active_pinned_bytes();
    }
    [[nodiscard]] uint64_t peak_pinned_bytes() const noexcept {
        return tracker_.peak_pinned_bytes();
    }
    [[nodiscard]] uint64_t active_driver_ram_overhead_bytes() const noexcept {
        return tracker_.active_driver_ram_overhead_bytes();
    }
    [[nodiscard]] uint64_t active_mmu_vram_overhead_bytes() const noexcept {
        return tracker_.active_mmu_vram_overhead_bytes();
    }
    [[nodiscard]] uint64_t host_pinned_budget_bytes() const noexcept {
        return tracker_.host_pinned_budget_bytes();
    }
    [[nodiscard]] uint64_t vram_mmu_budget_bytes() const noexcept {
        return tracker_.vram_mmu_budget_bytes();
    }

    void reset_peak() noexcept { tracker_.reset_peak(); }
    void set_budgets(uint64_t host_pinned_budget_bytes,
                     uint64_t vram_mmu_budget_bytes = 0ULL) noexcept {
        tracker_.set_budgets(host_pinned_budget_bytes, vram_mmu_budget_bytes);
    }

  private:
    HostPinnedBudgetTracker tracker_;
};

} // namespace warpinfer
