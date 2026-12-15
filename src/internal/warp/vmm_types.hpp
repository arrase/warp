#pragma once

#include "warp.h"
#include "warp/host_memory.hpp"
#include "warp/prober_core.hpp"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <utility>
#include <vector>

namespace warp {

inline constexpr uint64_t kVmmPageBytes = kHugePageAlign2M;
inline constexpr uint32_t kVmmPageShift = 21U;
inline constexpr uint64_t kVmmDefaultEncoderRegionBytes = 2ULL * kGiB;
inline constexpr uint64_t kEstimatedBytesPerGraph = 22ULL * kMiB;

inline constexpr uint32_t kKvSubBlock16KiB = 16U * 1024U;
inline constexpr uint32_t kKvSubBlock32KiB = 32U * 1024U;
inline constexpr uint32_t kKvSubBlock64KiB = 64U * 1024U;

using VmmDevicePtr = uint64_t;
using VmmPhysHandle = uint64_t;

// Opaque handle tags (zero CUDA headers in core, avoids raw void* in public C++ interfaces).
struct VmmStream;
struct VmmDriverContext;
using VmmStreamHandle = VmmStream*;

enum class VmmAccessProt : uint8_t {
    None = 0U,
    Read = 1U,
    ReadWrite = 3U,
};

template <typename T> struct VmmOutcome {
    std::optional<T> value;
    warp_status_t status = WARP_OK;
    std::string error;

    [[nodiscard]] bool ok() const noexcept { return status == WARP_OK && value.has_value(); }
    [[nodiscard]] explicit operator bool() const noexcept { return ok(); }

    static VmmOutcome<T> success(T val) { return VmmOutcome<T>{std::move(val), WARP_OK, {}}; }

    static VmmOutcome<T> failure(warp_status_t st, std::string msg = {}) {
        return VmmOutcome<T>{std::nullopt, st, std::move(msg)};
    }
};

// Overflow-checked arithmetic and granularity helpers.
[[nodiscard]] bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept;
[[nodiscard]] bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept;
[[nodiscard]] bool is_valid_vmm_granularity(size_t granularity_bytes) noexcept;
[[nodiscard]] VmmOutcome<uint64_t> round_up_vmm_size(uint64_t requested_bytes,
                                                     uint64_t granularity_bytes) noexcept;
[[nodiscard]] uint64_t default_reservoir_max_pages(const TierBudget& budget) noexcept;

// Flat, injectable VMM Driver API function-pointer table (zero CUDA headers in core).
struct VmmDriverOps {
    VmmDriverContext* ctx = nullptr;
    int device_index = 0;

    warp_status_t (*query_vmm_support)(VmmDriverContext* ctx, int device,
                                       bool* out_supported) noexcept = nullptr;
    warp_status_t (*get_allocation_granularity)(VmmDriverContext* ctx, int device,
                                                size_t* out_granularity) noexcept = nullptr;
    warp_status_t (*mem_get_info)(VmmDriverContext* ctx, int device, uint64_t* out_free_bytes,
                                  uint64_t* out_total_bytes) noexcept = nullptr;
    warp_status_t (*mem_create)(VmmDriverContext* ctx, int device, size_t bytes,
                                VmmPhysHandle* out_handle) noexcept = nullptr;
    warp_status_t (*mem_release)(VmmDriverContext* ctx, VmmPhysHandle handle) noexcept = nullptr;
    warp_status_t (*mem_address_reserve)(VmmDriverContext* ctx, size_t bytes, size_t alignment,
                                         VmmDevicePtr* out_va) noexcept = nullptr;
    warp_status_t (*mem_address_free)(VmmDriverContext* ctx, VmmDevicePtr va,
                                      size_t bytes) noexcept = nullptr;
    warp_status_t (*mem_map)(VmmDriverContext* ctx, VmmDevicePtr va, size_t bytes, size_t offset,
                             VmmPhysHandle handle) noexcept = nullptr;
    warp_status_t (*mem_unmap)(VmmDriverContext* ctx, VmmDevicePtr va,
                               size_t bytes) noexcept = nullptr;
    warp_status_t (*mem_set_access)(VmmDriverContext* ctx, int device, VmmDevicePtr va,
                                    size_t bytes, VmmAccessProt prot) noexcept = nullptr;
    warp_status_t (*mem_get_access)(VmmDriverContext* ctx, int device, VmmDevicePtr va,
                                    VmmAccessProt* out_prot) noexcept = nullptr;
    warp_status_t (*mem_memset_async)(VmmDriverContext* ctx, VmmDevicePtr va, int value,
                                      size_t bytes, VmmStreamHandle stream) noexcept = nullptr;
    warp_status_t (*mem_memcpy_h2d_async)(VmmDriverContext* ctx, VmmDevicePtr dst_va,
                                          const std::byte* src_host, size_t bytes,
                                          VmmStreamHandle stream) noexcept = nullptr;
    warp_status_t (*stream_synchronize)(VmmDriverContext* ctx,
                                        VmmStreamHandle stream) noexcept = nullptr;

    [[nodiscard]] bool valid() const noexcept;
};

// Upfront VRAM budget tracker for CUDA Graphs (protects headroom without calling cuMemCreate).
class CudaGraphsPoolBudget {
  public:
    explicit CudaGraphsPoolBudget(uint64_t capacity_bytes) noexcept;
    ~CudaGraphsPoolBudget() noexcept = default;

    CudaGraphsPoolBudget(const CudaGraphsPoolBudget&) = delete;
    CudaGraphsPoolBudget& operator=(const CudaGraphsPoolBudget&) = delete;
    CudaGraphsPoolBudget(CudaGraphsPoolBudget&&) = delete;
    CudaGraphsPoolBudget& operator=(CudaGraphsPoolBudget&&) = delete;

    [[nodiscard]] static CudaGraphsPoolBudget from_tier_budget(const TierBudget& budget) noexcept;

    [[nodiscard]] warp_status_t try_reserve(uint64_t bytes = kEstimatedBytesPerGraph) noexcept;
    [[nodiscard]] warp_status_t release(uint64_t bytes = kEstimatedBytesPerGraph) noexcept;

    [[nodiscard]] uint64_t capacity_bytes() const noexcept;
    [[nodiscard]] uint64_t reserved_bytes() const noexcept;
    [[nodiscard]] uint64_t available_bytes() const noexcept;
    [[nodiscard]] uint64_t peak_reserved_bytes() const noexcept;
    [[nodiscard]] uint64_t estimated_remaining_graphs() const noexcept;

  private:
    mutable std::mutex mu_;
    uint64_t capacity_bytes_ = 0ULL;
    uint64_t reserved_bytes_ = 0ULL;
    uint64_t peak_reserved_bytes_ = 0ULL;
};

// Multi-stream / Green-Context-ready execution gate and synchronizer (never cudaDeviceSynchronize).
class StreamQuiescer {
  public:
    class ExecutionGuard {
      public:
        ExecutionGuard() noexcept = default;
        explicit ExecutionGuard(std::shared_mutex& mu) : lock_(mu) {}

        [[nodiscard]] bool owns_lock() const noexcept { return lock_.owns_lock(); }

      private:
        std::shared_lock<std::shared_mutex> lock_;
    };

    explicit StreamQuiescer(const VmmDriverOps& ops) noexcept;
    ~StreamQuiescer() noexcept = default;

    StreamQuiescer(const StreamQuiescer&) = delete;
    StreamQuiescer& operator=(const StreamQuiescer&) = delete;
    StreamQuiescer(StreamQuiescer&&) = delete;
    StreamQuiescer& operator=(StreamQuiescer&&) = delete;

    [[nodiscard]] warp_status_t register_stream(VmmStreamHandle stream);
    [[nodiscard]] warp_status_t unregister_stream(VmmStreamHandle stream) noexcept;
    [[nodiscard]] size_t registered_stream_count() const noexcept;

    [[nodiscard]] ExecutionGuard acquire_execution_guard() const;

    template <typename Fn> [[nodiscard]] warp_status_t quiesce_and_run(Fn&& fn) {
        const std::unique_lock gate_lock(gate_mu_);
        const std::scoped_lock stream_lock(streams_mu_);
        if (const warp_status_t st = sync_registered_streams_locked(); st != WARP_OK) {
            return st;
        }
        return std::forward<Fn>(fn)();
    }

  private:
    [[nodiscard]] warp_status_t sync_registered_streams_locked() const noexcept;

    VmmDriverOps ops_{};
    mutable std::shared_mutex gate_mu_;
    mutable std::mutex streams_mu_;
    std::vector<VmmStreamHandle> streams_;
};

} // namespace warp
