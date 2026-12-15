#include "warpinfer.h"
#include "warpinfer/host_memory.hpp"
#include "warpinfer/prober_core.hpp"
#include "warpinfer/vmm_core.hpp"

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <latch>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace warpinfer {
namespace {

enum class VmmOp : uint8_t {
    QueryVmmSupport = 0U,
    GetAllocationGranularity,
    MemGetInfo,
    MemCreate,
    MemRelease,
    MemAddressReserve,
    MemAddressFree,
    MemMap,
    MemUnmap,
    MemSetAccess,
    MemGetAccess,
    MemMemsetAsync,
    MemMemcpyH2dAsync,
    StreamSynchronize,
    Count,
};

constexpr size_t op_index(VmmOp op) noexcept {
    return static_cast<size_t>(op);
}

VmmStreamHandle make_stream(uintptr_t tag) noexcept {
    return reinterpret_cast<VmmStreamHandle>(tag);
}

template <typename T> T steal(T& src) noexcept {
    return std::move(src);
}

template <typename T> void move_assign(T& dst, T& src) noexcept {
    dst = std::move(src);
}

void expect_event_subsequence(const std::vector<std::string>& events,
                              std::span<const std::string_view> expected) {
    size_t pos = 0U;
    for (const std::string& ev : events) {
        if (pos < expected.size() && ev == expected[pos]) {
            ++pos;
        }
    }
    EXPECT_EQ(pos, expected.size()) << "missing expected event index " << pos;
}

class FakeVmmDriver {
  public:
    FakeVmmDriver() = default;
    ~FakeVmmDriver() = default;

    FakeVmmDriver(const FakeVmmDriver&) = delete;
    FakeVmmDriver& operator=(const FakeVmmDriver&) = delete;
    FakeVmmDriver(FakeVmmDriver&&) = delete;
    FakeVmmDriver& operator=(FakeVmmDriver&&) = delete;

    [[nodiscard]] VmmDriverOps make_ops(int device_index = 0) noexcept {
        VmmDriverOps ops;
        ops.ctx = reinterpret_cast<VmmDriverContext*>(this);
        ops.device_index = device_index;
        ops.query_vmm_support = &thunk_query_vmm_support;
        ops.get_allocation_granularity = &thunk_get_allocation_granularity;
        ops.mem_get_info = &thunk_mem_get_info;
        ops.mem_create = &thunk_mem_create;
        ops.mem_release = &thunk_mem_release;
        ops.mem_address_reserve = &thunk_mem_address_reserve;
        ops.mem_address_free = &thunk_mem_address_free;
        ops.mem_map = &thunk_mem_map;
        ops.mem_unmap = &thunk_mem_unmap;
        ops.mem_set_access = &thunk_mem_set_access;
        ops.mem_get_access = &thunk_mem_get_access;
        ops.mem_memset_async = &thunk_mem_memset_async;
        ops.mem_memcpy_h2d_async = &thunk_mem_memcpy_h2d_async;
        ops.stream_synchronize = &thunk_stream_synchronize;
        return ops;
    }

    void set_vmm_supported(bool supported) {
        const std::lock_guard<std::mutex> lock(mu_);
        vmm_supported_ = supported;
    }

    void set_min_granularity(size_t granularity_bytes) {
        const std::lock_guard<std::mutex> lock(mu_);
        min_granularity_ = granularity_bytes;
    }

    void set_vram_free_bytes(uint64_t bytes) {
        const std::lock_guard<std::mutex> lock(mu_);
        vram_free_bytes_ = bytes;
    }

    void override_next_reserve_va(VmmDevicePtr va) {
        const std::lock_guard<std::mutex> lock(mu_);
        next_reserve_va_override_ = va;
    }

    void override_next_create_handle(VmmPhysHandle handle) {
        const std::lock_guard<std::mutex> lock(mu_);
        next_create_handle_override_ = handle;
    }

    // Schedules a deterministic failure on the Nth subsequent invocation (1-based) of `op`.
    // Multiple faults may be queued on the same op (e.g., call 1 primary + call 2 rollback).
    void inject_fault(VmmOp op, uint64_t fail_on_call_number, wi_status_t status) {
        const std::lock_guard<std::mutex> lock(mu_);
        faults_[op_index(op)].push_back(
            FaultRule{.remaining_calls = fail_on_call_number, .status = status});
    }

    void clear_events() {
        const std::lock_guard<std::mutex> lock(mu_);
        events_.clear();
    }

    void clear_synced_streams() {
        const std::lock_guard<std::mutex> lock(mu_);
        synced_streams_.clear();
    }

    [[nodiscard]] std::vector<std::string> events() const {
        const std::lock_guard<std::mutex> lock(mu_);
        return events_;
    }

    [[nodiscard]] std::vector<VmmStreamHandle> synced_streams() const {
        const std::lock_guard<std::mutex> lock(mu_);
        return synced_streams_;
    }

    [[nodiscard]] uint64_t reserve_calls() const {
        const std::lock_guard<std::mutex> lock(mu_);
        return reserve_calls_;
    }
    [[nodiscard]] uint64_t free_calls() const {
        const std::lock_guard<std::mutex> lock(mu_);
        return free_calls_;
    }
    [[nodiscard]] uint64_t create_calls() const {
        const std::lock_guard<std::mutex> lock(mu_);
        return create_calls_;
    }
    [[nodiscard]] uint64_t release_calls() const {
        const std::lock_guard<std::mutex> lock(mu_);
        return release_calls_;
    }
    [[nodiscard]] uint64_t map_calls() const {
        const std::lock_guard<std::mutex> lock(mu_);
        return map_calls_;
    }
    [[nodiscard]] uint64_t unmap_calls() const {
        const std::lock_guard<std::mutex> lock(mu_);
        return unmap_calls_;
    }
    [[nodiscard]] uint64_t set_access_calls() const {
        const std::lock_guard<std::mutex> lock(mu_);
        return set_access_calls_;
    }
    [[nodiscard]] uint64_t get_access_calls() const {
        const std::lock_guard<std::mutex> lock(mu_);
        return get_access_calls_;
    }
    [[nodiscard]] uint64_t memset_calls() const {
        const std::lock_guard<std::mutex> lock(mu_);
        return memset_calls_;
    }
    [[nodiscard]] uint64_t memcpy_h2d_calls() const {
        const std::lock_guard<std::mutex> lock(mu_);
        return memcpy_h2d_calls_;
    }
    [[nodiscard]] uint64_t sync_calls() const {
        const std::lock_guard<std::mutex> lock(mu_);
        return sync_calls_;
    }

    [[nodiscard]] size_t last_reserve_alignment() const {
        const std::lock_guard<std::mutex> lock(mu_);
        return last_reserve_alignment_;
    }

    [[nodiscard]] VmmStreamHandle last_memset_stream() const {
        const std::lock_guard<std::mutex> lock(mu_);
        return last_memset_stream_;
    }

    [[nodiscard]] VmmStreamHandle last_memcpy_stream() const {
        const std::lock_guard<std::mutex> lock(mu_);
        return last_memcpy_stream_;
    }

    [[nodiscard]] size_t live_handle_count() const {
        const std::lock_guard<std::mutex> lock(mu_);
        return live_phys_handles_.size();
    }

    [[nodiscard]] size_t live_reservation_count() const {
        const std::lock_guard<std::mutex> lock(mu_);
        return live_va_reservations_.size();
    }

    [[nodiscard]] size_t active_mapping_count() const {
        const std::lock_guard<std::mutex> lock(mu_);
        return active_mappings_.size();
    }

    [[nodiscard]] bool is_handle_live(VmmPhysHandle handle) const {
        const std::lock_guard<std::mutex> lock(mu_);
        return live_phys_handles_.contains(handle);
    }

    [[nodiscard]] bool is_handle_zeroed(VmmPhysHandle handle) const {
        const std::lock_guard<std::mutex> lock(mu_);
        const auto it = live_phys_handles_.find(handle);
        return it != live_phys_handles_.end() && it->second.zeroed;
    }

    [[nodiscard]] std::optional<VmmAccessProt> mapping_prot(VmmDevicePtr va) const {
        const std::lock_guard<std::mutex> lock(mu_);
        const auto it = active_mappings_.find(va);
        if (it == active_mappings_.end()) {
            return std::nullopt;
        }
        return it->second.prot;
    }

    [[nodiscard]] std::optional<VmmPhysHandle> mapping_handle(VmmDevicePtr va) const {
        const std::lock_guard<std::mutex> lock(mu_);
        const auto it = active_mappings_.find(va);
        if (it == active_mappings_.end()) {
            return std::nullopt;
        }
        return it->second.handle;
    }

    [[nodiscard]] std::optional<size_t> reservation_size(VmmDevicePtr va) const {
        const std::lock_guard<std::mutex> lock(mu_);
        const auto it = live_va_reservations_.find(va);
        if (it == live_va_reservations_.end()) {
            return std::nullopt;
        }
        return it->second;
    }

    [[nodiscard]] std::optional<std::vector<std::byte>> h2d_copy_at(VmmDevicePtr dst_va) const {
        const std::lock_guard<std::mutex> lock(mu_);
        const auto it = h2d_copies_.find(dst_va);
        if (it == h2d_copies_.end()) {
            return std::nullopt;
        }
        return it->second;
    }

    void expect_zero_leaks() const {
        const std::lock_guard<std::mutex> lock(mu_);
        EXPECT_TRUE(live_phys_handles_.empty())
            << "leaked physical handles: " << live_phys_handles_.size();
        EXPECT_TRUE(live_va_reservations_.empty())
            << "leaked VA reservations: " << live_va_reservations_.size();
        EXPECT_TRUE(active_mappings_.empty())
            << "leaked active mappings: " << active_mappings_.size();
    }

  private:
    struct PhysAlloc {
        size_t size = 0U;
        bool zeroed = false;
    };

    struct Mapping {
        size_t size = 0U;
        VmmPhysHandle handle = 0ULL;
        VmmAccessProt prot = VmmAccessProt::None;
    };

    struct PendingZero {
        VmmStreamHandle stream = nullptr;
        VmmPhysHandle handle = 0ULL;
    };

    struct FaultRule {
        uint64_t remaining_calls = 0ULL;
        wi_status_t status = WI_ERR_CUDA;
    };

    static FakeVmmDriver* self_from(VmmDriverContext* ctx) noexcept {
        return reinterpret_cast<FakeVmmDriver*>(ctx);
    }

    template <typename Fn> static wi_status_t invoke_noexcept(Fn&& fn) noexcept {
        try {
            return fn();
        } catch (...) {
            return WI_ERR_INTERNAL;
        }
    }

    static wi_status_t thunk_query_vmm_support(VmmDriverContext* ctx, int device,
                                               bool* out_supported) noexcept {
        return invoke_noexcept([ctx, device, out_supported]() {
            return self_from(ctx)->query_vmm_support(device, out_supported);
        });
    }

    static wi_status_t thunk_get_allocation_granularity(VmmDriverContext* ctx, int device,
                                                        size_t* out_granularity) noexcept {
        return invoke_noexcept([ctx, device, out_granularity]() {
            return self_from(ctx)->get_allocation_granularity(device, out_granularity);
        });
    }

    static wi_status_t thunk_mem_get_info(VmmDriverContext* ctx, int device,
                                          uint64_t* out_free_bytes,
                                          uint64_t* out_total_bytes) noexcept {
        return invoke_noexcept([ctx, device, out_free_bytes, out_total_bytes]() {
            return self_from(ctx)->mem_get_info(device, out_free_bytes, out_total_bytes);
        });
    }

    static wi_status_t thunk_mem_create(VmmDriverContext* ctx, int device, size_t bytes,
                                        VmmPhysHandle* out_handle) noexcept {
        return invoke_noexcept([ctx, device, bytes, out_handle]() {
            return self_from(ctx)->mem_create(device, bytes, out_handle);
        });
    }

    static wi_status_t thunk_mem_release(VmmDriverContext* ctx, VmmPhysHandle handle) noexcept {
        return invoke_noexcept([ctx, handle]() { return self_from(ctx)->mem_release(handle); });
    }

    static wi_status_t thunk_mem_address_reserve(VmmDriverContext* ctx, size_t bytes,
                                                 size_t alignment, VmmDevicePtr* out_va) noexcept {
        return invoke_noexcept([ctx, bytes, alignment, out_va]() {
            return self_from(ctx)->mem_address_reserve(bytes, alignment, out_va);
        });
    }

    static wi_status_t thunk_mem_address_free(VmmDriverContext* ctx, VmmDevicePtr va,
                                              size_t bytes) noexcept {
        return invoke_noexcept(
            [ctx, va, bytes]() { return self_from(ctx)->mem_address_free(va, bytes); });
    }

    static wi_status_t thunk_mem_map(VmmDriverContext* ctx, VmmDevicePtr va, size_t bytes,
                                     size_t offset, VmmPhysHandle handle) noexcept {
        return invoke_noexcept([ctx, va, bytes, offset, handle]() {
            return self_from(ctx)->mem_map(va, bytes, offset, handle);
        });
    }

    static wi_status_t thunk_mem_unmap(VmmDriverContext* ctx, VmmDevicePtr va,
                                       size_t bytes) noexcept {
        return invoke_noexcept([ctx, va, bytes]() { return self_from(ctx)->mem_unmap(va, bytes); });
    }

    static wi_status_t thunk_mem_set_access(VmmDriverContext* ctx, int device, VmmDevicePtr va,
                                            size_t bytes, VmmAccessProt prot) noexcept {
        return invoke_noexcept([ctx, device, va, bytes, prot]() {
            return self_from(ctx)->mem_set_access(device, va, bytes, prot);
        });
    }

    static wi_status_t thunk_mem_get_access(VmmDriverContext* ctx, int device, VmmDevicePtr va,
                                            VmmAccessProt* out_prot) noexcept {
        return invoke_noexcept([ctx, device, va, out_prot]() {
            return self_from(ctx)->mem_get_access(device, va, out_prot);
        });
    }

    static wi_status_t thunk_mem_memset_async(VmmDriverContext* ctx, VmmDevicePtr va, int value,
                                              size_t bytes, VmmStreamHandle stream) noexcept {
        return invoke_noexcept([ctx, va, value, bytes, stream]() {
            return self_from(ctx)->mem_memset_async(va, value, bytes, stream);
        });
    }

    static wi_status_t thunk_mem_memcpy_h2d_async(VmmDriverContext* ctx, VmmDevicePtr dst_va,
                                                  const std::byte* src_host, size_t bytes,
                                                  VmmStreamHandle stream) noexcept {
        return invoke_noexcept([ctx, dst_va, src_host, bytes, stream]() {
            return self_from(ctx)->mem_memcpy_h2d_async(dst_va, src_host, bytes, stream);
        });
    }

    static wi_status_t thunk_stream_synchronize(VmmDriverContext* ctx,
                                                VmmStreamHandle stream) noexcept {
        return invoke_noexcept(
            [ctx, stream]() { return self_from(ctx)->stream_synchronize(stream); });
    }

    wi_status_t check_fault_locked(VmmOp op) {
        auto& rules = faults_[op_index(op)];
        wi_status_t triggered = WI_OK;
        std::vector<FaultRule> remaining;
        remaining.reserve(rules.size());
        for (FaultRule rule : rules) {
            if (rule.remaining_calls == 0ULL) {
                continue;
            }
            --rule.remaining_calls;
            if (rule.remaining_calls == 0ULL && triggered == WI_OK) {
                triggered = rule.status;
            } else if (rule.remaining_calls > 0ULL) {
                remaining.push_back(rule);
            }
        }
        rules = std::move(remaining);
        return triggered;
    }

    static bool ranges_overlap(uint64_t a_start, uint64_t a_len, uint64_t b_start,
                               uint64_t b_len) noexcept {
        const uint64_t a_end = a_start + a_len;
        const uint64_t b_end = b_start + b_len;
        return a_start < b_end && b_start < a_end;
    }

    [[nodiscard]] bool is_inside_live_reservation_locked(VmmDevicePtr va,
                                                         size_t bytes) const noexcept {
        const uint64_t end = va + bytes;
        for (const auto& [res_va, res_size] : live_va_reservations_) {
            if (va >= res_va && end <= res_va + res_size) {
                return true;
            }
        }
        return false;
    }

    [[nodiscard]] bool has_overlapping_mapping_locked(VmmDevicePtr va,
                                                      size_t bytes) const noexcept {
        if (all_single_page_mappings_ && bytes == kVmmPageBytes && (va % kVmmPageBytes) == 0ULL) {
            return active_mappings_.contains(va);
        }
        for (const auto& [m_va, m] : active_mappings_) {
            if (ranges_overlap(va, bytes, m_va, m.size)) {
                return true;
            }
        }
        return false;
    }

    wi_status_t query_vmm_support(int /*device*/, bool* out_supported) {
        const std::lock_guard<std::mutex> lock(mu_);
        events_.emplace_back("QueryVmmSupport");
        if (const wi_status_t st = check_fault_locked(VmmOp::QueryVmmSupport); st != WI_OK) {
            return st;
        }
        if (out_supported == nullptr) {
            return WI_ERR_INVALID_ARG;
        }
        *out_supported = vmm_supported_;
        return WI_OK;
    }

    wi_status_t get_allocation_granularity(int /*device*/, size_t* out_granularity) {
        const std::lock_guard<std::mutex> lock(mu_);
        events_.emplace_back("GetGranularity");
        if (const wi_status_t st = check_fault_locked(VmmOp::GetAllocationGranularity);
            st != WI_OK) {
            return st;
        }
        if (out_granularity == nullptr) {
            return WI_ERR_INVALID_ARG;
        }
        *out_granularity = min_granularity_;
        return WI_OK;
    }

    wi_status_t mem_get_info(int /*device*/, uint64_t* out_free_bytes, uint64_t* out_total_bytes) {
        const std::lock_guard<std::mutex> lock(mu_);
        events_.emplace_back("MemGetInfo");
        if (const wi_status_t st = check_fault_locked(VmmOp::MemGetInfo); st != WI_OK) {
            return st;
        }
        if (out_free_bytes == nullptr || out_total_bytes == nullptr) {
            return WI_ERR_INVALID_ARG;
        }
        *out_free_bytes = vram_free_bytes_;
        *out_total_bytes = vram_total_bytes_;
        return WI_OK;
    }

    wi_status_t mem_create(int /*device*/, size_t bytes, VmmPhysHandle* out_handle) {
        const std::lock_guard<std::mutex> lock(mu_);
        ++create_calls_;
        events_.emplace_back("Create");
        if (const wi_status_t st = check_fault_locked(VmmOp::MemCreate); st != WI_OK) {
            return st;
        }
        if (out_handle == nullptr || bytes == 0U || min_granularity_ == 0U ||
            (bytes % min_granularity_) != 0U) {
            return WI_ERR_INVALID_ARG;
        }
        if (next_create_handle_override_.has_value()) {
            const VmmPhysHandle forced = *next_create_handle_override_;
            next_create_handle_override_.reset();
            if (forced != 0ULL) {
                live_phys_handles_.try_emplace(forced, PhysAlloc{.size = bytes, .zeroed = false});
            }
            *out_handle = forced;
            return WI_OK;
        }
        const VmmPhysHandle handle = next_handle_++;
        live_phys_handles_.try_emplace(handle, PhysAlloc{.size = bytes, .zeroed = false});
        vram_free_bytes_ = sat_sub_u64(vram_free_bytes_, bytes);
        *out_handle = handle;
        return WI_OK;
    }

    wi_status_t mem_release(VmmPhysHandle handle) {
        const std::lock_guard<std::mutex> lock(mu_);
        ++release_calls_;
        events_.emplace_back("Release");
        if (const wi_status_t st = check_fault_locked(VmmOp::MemRelease); st != WI_OK) {
            return st;
        }
        const auto it = live_phys_handles_.find(handle);
        if (it == live_phys_handles_.end()) {
            return WI_ERR_INVALID_ARG;
        }
        vram_free_bytes_ += it->second.size;
        live_phys_handles_.erase(it);
        return WI_OK;
    }

    wi_status_t mem_address_reserve(size_t bytes, size_t alignment, VmmDevicePtr* out_va) {
        const std::lock_guard<std::mutex> lock(mu_);
        ++reserve_calls_;
        events_.emplace_back("Reserve");
        if (const wi_status_t st = check_fault_locked(VmmOp::MemAddressReserve); st != WI_OK) {
            return st;
        }
        if (out_va == nullptr || bytes == 0U || alignment == 0U ||
            !std::has_single_bit(alignment) || (bytes % kVmmPageBytes) != 0U) {
            return WI_ERR_INVALID_ARG;
        }
        if (next_reserve_va_override_.has_value()) {
            const VmmDevicePtr forced = *next_reserve_va_override_;
            next_reserve_va_override_.reset();
            last_reserve_alignment_ = alignment;
            if (forced != 0ULL) {
                live_va_reservations_.try_emplace(forced, bytes);
            }
            *out_va = forced;
            return WI_OK;
        }
        const uint64_t va = align_up_u64(next_va_cursor_, alignment);
        if (va > std::numeric_limits<uint64_t>::max() - bytes) {
            return WI_ERR_OUT_OF_MEMORY;
        }
        last_reserve_alignment_ = alignment;
        live_va_reservations_.try_emplace(va, bytes);
        // Leave a 2 MiB unreserved gap so distinct VA arenas are strictly non-adjacent.
        const uint64_t end = va + bytes;
        next_va_cursor_ = (end <= std::numeric_limits<uint64_t>::max() - kVmmPageBytes)
                              ? (end + kVmmPageBytes)
                              : end;
        *out_va = va;
        return WI_OK;
    }

    wi_status_t mem_address_free(VmmDevicePtr va, size_t bytes) {
        const std::lock_guard<std::mutex> lock(mu_);
        ++free_calls_;
        events_.emplace_back("Free");
        if (const wi_status_t st = check_fault_locked(VmmOp::MemAddressFree); st != WI_OK) {
            return st;
        }
        const auto it = live_va_reservations_.find(va);
        if (it == live_va_reservations_.end() || it->second != bytes) {
            return WI_ERR_INVALID_ARG;
        }
        if (has_overlapping_mapping_locked(va, bytes)) {
            return WI_ERR_CUDA;
        }
        live_va_reservations_.erase(it);
        return WI_OK;
    }

    wi_status_t mem_map(VmmDevicePtr va, size_t bytes, size_t offset, VmmPhysHandle handle) {
        const std::lock_guard<std::mutex> lock(mu_);
        ++map_calls_;
        events_.emplace_back("Map");
        if (const wi_status_t st = check_fault_locked(VmmOp::MemMap); st != WI_OK) {
            return st;
        }
        if (bytes == 0U || (va % kVmmPageBytes) != 0ULL || (bytes % kVmmPageBytes) != 0U ||
            va > std::numeric_limits<uint64_t>::max() - bytes) {
            return WI_ERR_INVALID_ARG;
        }
        const auto phys_it = live_phys_handles_.find(handle);
        if (phys_it == live_phys_handles_.end() || offset > phys_it->second.size ||
            bytes > phys_it->second.size - offset) {
            return WI_ERR_INVALID_ARG;
        }
        if (!is_inside_live_reservation_locked(va, bytes)) {
            return WI_ERR_INVALID_ARG;
        }
        if (has_overlapping_mapping_locked(va, bytes)) {
            return WI_ERR_CUDA;
        }
        if (bytes != kVmmPageBytes) {
            all_single_page_mappings_ = false;
        }
        active_mappings_.try_emplace(
            va, Mapping{.size = bytes, .handle = handle, .prot = VmmAccessProt::None});
        return WI_OK;
    }

    wi_status_t mem_unmap(VmmDevicePtr va, size_t bytes) {
        const std::lock_guard<std::mutex> lock(mu_);
        ++unmap_calls_;
        events_.emplace_back("Unmap");
        if (const wi_status_t st = check_fault_locked(VmmOp::MemUnmap); st != WI_OK) {
            return st;
        }
        const auto it = active_mappings_.find(va);
        if (it == active_mappings_.end() || it->second.size != bytes) {
            return WI_ERR_CUDA;
        }
        active_mappings_.erase(it);
        return WI_OK;
    }

    wi_status_t mem_set_access(int /*device*/, VmmDevicePtr va, size_t bytes, VmmAccessProt prot) {
        const std::lock_guard<std::mutex> lock(mu_);
        ++set_access_calls_;
        events_.emplace_back("SetAccess");
        if (const wi_status_t st = check_fault_locked(VmmOp::MemSetAccess); st != WI_OK) {
            return st;
        }
        if (bytes == 0U || (va % kVmmPageBytes) != 0ULL || (bytes % kVmmPageBytes) != 0U ||
            va > std::numeric_limits<uint64_t>::max() - bytes) {
            return WI_ERR_INVALID_ARG;
        }
        const size_t page_count = bytes / kVmmPageBytes;
        for (size_t i = 0U; i < page_count; ++i) {
            const VmmDevicePtr page_va = va + (static_cast<uint64_t>(i) * kVmmPageBytes);
            const auto it = active_mappings_.find(page_va);
            if (it == active_mappings_.end() || it->second.size != kVmmPageBytes) {
                return WI_ERR_CUDA;
            }
        }
        for (size_t i = 0U; i < page_count; ++i) {
            const VmmDevicePtr page_va = va + (static_cast<uint64_t>(i) * kVmmPageBytes);
            active_mappings_.at(page_va).prot = prot;
        }
        return WI_OK;
    }

    wi_status_t mem_get_access(int /*device*/, VmmDevicePtr va, VmmAccessProt* out_prot) {
        const std::lock_guard<std::mutex> lock(mu_);
        ++get_access_calls_;
        events_.emplace_back("GetAccess");
        if (const wi_status_t st = check_fault_locked(VmmOp::MemGetAccess); st != WI_OK) {
            return st;
        }
        if (out_prot == nullptr) {
            return WI_ERR_INVALID_ARG;
        }
        for (const auto& [m_va, m] : active_mappings_) {
            if (va >= m_va && va < m_va + m.size) {
                *out_prot = m.prot;
                return WI_OK;
            }
        }
        if (is_inside_live_reservation_locked(va, 1U)) {
            *out_prot = VmmAccessProt::None;
            return WI_OK;
        }
        return WI_ERR_INVALID_ARG;
    }

    wi_status_t mem_memset_async(VmmDevicePtr va, int value, size_t bytes, VmmStreamHandle stream) {
        const std::lock_guard<std::mutex> lock(mu_);
        ++memset_calls_;
        events_.emplace_back("Memset");
        if (const wi_status_t st = check_fault_locked(VmmOp::MemMemsetAsync); st != WI_OK) {
            return st;
        }
        if (bytes == 0U || va > std::numeric_limits<uint64_t>::max() - bytes) {
            return WI_ERR_INVALID_ARG;
        }
        const auto it = active_mappings_.find(va);
        if (it == active_mappings_.end() || it->second.size < bytes ||
            it->second.prot != VmmAccessProt::ReadWrite) {
            return WI_ERR_CUDA;
        }
        last_memset_stream_ = stream;
        if (value == 0 && bytes == it->second.size) {
            if (live_phys_handles_.contains(it->second.handle)) {
                pending_zero_fills_.push_back(
                    PendingZero{.stream = stream, .handle = it->second.handle});
            }
        }
        return WI_OK;
    }

    wi_status_t mem_memcpy_h2d_async(VmmDevicePtr dst_va, const std::byte* src_host, size_t bytes,
                                     VmmStreamHandle stream) {
        const std::lock_guard<std::mutex> lock(mu_);
        ++memcpy_h2d_calls_;
        events_.emplace_back("MemcpyH2D");
        if (const wi_status_t st = check_fault_locked(VmmOp::MemMemcpyH2dAsync); st != WI_OK) {
            return st;
        }
        if (dst_va == 0ULL || (bytes > 0U && src_host == nullptr)) {
            return WI_ERR_INVALID_ARG;
        }
        std::vector<std::byte> buf(bytes);
        if (bytes > 0U) {
            std::memcpy(buf.data(), src_host, bytes);
        }
        h2d_copies_[dst_va] = std::move(buf);
        last_memcpy_stream_ = stream;
        return WI_OK;
    }

    wi_status_t stream_synchronize(VmmStreamHandle stream) {
        const std::lock_guard<std::mutex> lock(mu_);
        ++sync_calls_;
        events_.emplace_back("StreamSync");
        synced_streams_.push_back(stream);
        if (const wi_status_t st = check_fault_locked(VmmOp::StreamSynchronize); st != WI_OK) {
            return st;
        }
        std::vector<PendingZero> remaining;
        remaining.reserve(pending_zero_fills_.size());
        for (const PendingZero& pz : pending_zero_fills_) {
            if (stream == nullptr || pz.stream == stream) {
                const auto phys_it = live_phys_handles_.find(pz.handle);
                if (phys_it != live_phys_handles_.end()) {
                    phys_it->second.zeroed = true;
                }
            } else {
                remaining.push_back(pz);
            }
        }
        pending_zero_fills_ = std::move(remaining);
        return WI_OK;
    }

    mutable std::mutex mu_;
    bool vmm_supported_ = true;
    size_t min_granularity_ = kVmmPageBytes;
    uint64_t vram_total_bytes_ = 16ULL * kGiB;
    uint64_t vram_free_bytes_ = 15ULL * kGiB;

    VmmPhysHandle next_handle_ = 1ULL;
    VmmDevicePtr next_va_cursor_ = 0x1000000000ULL;
    std::optional<VmmDevicePtr> next_reserve_va_override_;
    std::optional<VmmPhysHandle> next_create_handle_override_;
    bool all_single_page_mappings_ = true;
    size_t last_reserve_alignment_ = 0U;
    VmmStreamHandle last_memset_stream_ = nullptr;
    VmmStreamHandle last_memcpy_stream_ = nullptr;

    std::unordered_map<VmmPhysHandle, PhysAlloc> live_phys_handles_;
    std::unordered_map<VmmDevicePtr, size_t> live_va_reservations_;
    std::unordered_map<VmmDevicePtr, Mapping> active_mappings_;
    std::unordered_map<VmmDevicePtr, std::vector<std::byte>> h2d_copies_;
    std::vector<PendingZero> pending_zero_fills_;
    std::vector<std::string> events_;
    std::vector<VmmStreamHandle> synced_streams_;
    std::array<std::vector<FaultRule>, op_index(VmmOp::Count)> faults_{};

    uint64_t reserve_calls_ = 0ULL;
    uint64_t free_calls_ = 0ULL;
    uint64_t create_calls_ = 0ULL;
    uint64_t release_calls_ = 0ULL;
    uint64_t map_calls_ = 0ULL;
    uint64_t unmap_calls_ = 0ULL;
    uint64_t set_access_calls_ = 0ULL;
    uint64_t get_access_calls_ = 0ULL;
    uint64_t memset_calls_ = 0ULL;
    uint64_t memcpy_h2d_calls_ = 0ULL;
    uint64_t sync_calls_ = 0ULL;
};

std::unique_ptr<PhysicalPageReservoir> create_reservoir_or_fail(
    FakeVmmDriver& driver, uint64_t max_pages, uint64_t desktop_reserve_bytes = 0ULL,
    PinnedMmuBytesProvider pinned_provider = {}, VmmStreamHandle init_stream = nullptr) {
    PhysicalPageReservoirConfig cfg;
    cfg.max_pages = max_pages;
    cfg.desktop_reserve_bytes = desktop_reserve_bytes;
    cfg.pinned_mmu_vram_bytes_provider = std::move(pinned_provider);
    cfg.init_stream = init_stream;
    auto out = PhysicalPageReservoir::create(driver.make_ops(), std::move(cfg));
    EXPECT_TRUE(out.ok()) << "reservoir create failed: status=" << wi_status_name(out.status)
                          << " err=" << out.error;
    return out.ok() ? std::move(*out.value) : nullptr;
}

VirtualArenaConfig make_arena_cfg(uint64_t virtual_bytes, size_t trailing_guard_pages = 1U,
                                  std::vector<size_t> internal_guard_pages = {}) {
    return VirtualArenaConfig{.virtual_bytes = virtual_bytes,
                              .trailing_guard_pages = trailing_guard_pages,
                              .internal_guard_pages = std::move(internal_guard_pages)};
}

KvArenaConfig make_kv_cfg(uint64_t va_capacity_bytes, uint32_t sub_block_bytes = kKvSubBlock64KiB,
                          std::optional<size_t> max_pages = std::nullopt) {
    return KvArenaConfig{.va_capacity_bytes = va_capacity_bytes,
                         .sub_block_bytes = sub_block_bytes,
                         .max_pages = max_pages};
}

ScratchArenaConfig make_scratch_cfg(uint64_t slab_bytes,
                                    uint64_t encoder_region_bytes = kVmmDefaultEncoderRegionBytes) {
    return ScratchArenaConfig{.slab_bytes = slab_bytes,
                              .encoder_region_bytes = encoder_region_bytes};
}

// ============================================================================
// Positive Control: FakeVmmDriver enforces strict CUDA Driver VMM semantics
// ============================================================================

TEST(FakeVmmDriverTest, EnforcesStrictCudaVmmContractsAndGetAccess) {
    FakeVmmDriver driver;
    const VmmDriverOps ops = driver.make_ops();
    ASSERT_TRUE(ops.valid());

    VmmDevicePtr va = 0ULL;
    EXPECT_EQ(ops.mem_address_reserve(ops.ctx, 2U * kVmmPageBytes, 0U, &va), WI_ERR_INVALID_ARG);
    ASSERT_EQ(ops.mem_address_reserve(ops.ctx, 2U * kVmmPageBytes, kVmmPageBytes, &va), WI_OK);
    EXPECT_EQ(va % kVmmPageBytes, 0ULL);
    EXPECT_EQ(driver.reservation_size(va), 2U * kVmmPageBytes);

    VmmPhysHandle h1 = 0ULL;
    VmmPhysHandle h2 = 0ULL;
    ASSERT_EQ(ops.mem_create(ops.ctx, 0, kVmmPageBytes, &h1), WI_OK);
    ASSERT_EQ(ops.mem_create(ops.ctx, 0, kVmmPageBytes, &h2), WI_OK);
    EXPECT_EQ(h1, 1ULL);
    EXPECT_EQ(h2, 2ULL);

    // Reject unknown handle or outside reservation.
    EXPECT_EQ(ops.mem_map(ops.ctx, va, kVmmPageBytes, 0U, 999ULL), WI_ERR_INVALID_ARG);
    EXPECT_EQ(ops.mem_map(ops.ctx, va + (4ULL * kVmmPageBytes), kVmmPageBytes, 0U, h1),
              WI_ERR_INVALID_ARG);

    ASSERT_EQ(ops.mem_map(ops.ctx, va, kVmmPageBytes, 0U, h1), WI_OK);
    // Reject mapping over an already mapped page.
    EXPECT_EQ(ops.mem_map(ops.ctx, va, kVmmPageBytes, 0U, h2), WI_ERR_CUDA);
    // Reject freeing VA while sub-range is still mapped.
    EXPECT_EQ(ops.mem_address_free(ops.ctx, va, 2U * kVmmPageBytes), WI_ERR_CUDA);
    // Reject contiguous set_access spanning an unmapped gap (without mutating page 0).
    EXPECT_EQ(ops.mem_set_access(ops.ctx, 0, va, 2U * kVmmPageBytes, VmmAccessProt::Read),
              WI_ERR_CUDA);

    VmmAccessProt prot = VmmAccessProt::ReadWrite;
    ASSERT_EQ(ops.mem_get_access(ops.ctx, 0, va, &prot), WI_OK);
    EXPECT_EQ(prot, VmmAccessProt::None);
    EXPECT_EQ(driver.get_access_calls(), 1ULL);

    // Memset requires ReadWrite.
    EXPECT_EQ(ops.mem_memset_async(ops.ctx, va, 0, kVmmPageBytes, nullptr), WI_ERR_CUDA);
    ASSERT_EQ(ops.mem_set_access(ops.ctx, 0, va, kVmmPageBytes, VmmAccessProt::Read), WI_OK);
    EXPECT_EQ(ops.mem_memset_async(ops.ctx, va, 0, kVmmPageBytes, nullptr), WI_ERR_CUDA);

    ASSERT_EQ(ops.mem_map(ops.ctx, va + kVmmPageBytes, kVmmPageBytes, 0U, h2), WI_OK);
    ASSERT_EQ(ops.mem_set_access(ops.ctx, 0, va, 2U * kVmmPageBytes, VmmAccessProt::ReadWrite),
              WI_OK);
    ASSERT_EQ(ops.mem_get_access(ops.ctx, 0, va + kVmmPageBytes, &prot), WI_OK);
    EXPECT_EQ(prot, VmmAccessProt::ReadWrite);

    // Fault injection on mem_get_access.
    driver.inject_fault(VmmOp::MemGetAccess, 1ULL, WI_ERR_CUDA);
    EXPECT_EQ(ops.mem_get_access(ops.ctx, 0, va, &prot), WI_ERR_CUDA);

    // Pending zero-fill only commits on stream_synchronize.
    const VmmStreamHandle s1 = make_stream(0xA0U);
    ASSERT_EQ(ops.mem_memset_async(ops.ctx, va, 0, kVmmPageBytes, s1), WI_OK);
    EXPECT_FALSE(driver.is_handle_zeroed(h1));
    ASSERT_EQ(ops.stream_synchronize(ops.ctx, make_stream(0xB0U)), WI_OK);
    EXPECT_FALSE(driver.is_handle_zeroed(h1));
    ASSERT_EQ(ops.stream_synchronize(ops.ctx, s1), WI_OK);
    EXPECT_TRUE(driver.is_handle_zeroed(h1));

    // Reject unmap size mismatch or unmapped VA.
    EXPECT_EQ(ops.mem_unmap(ops.ctx, va, 2U * kVmmPageBytes), WI_ERR_CUDA);
    EXPECT_EQ(ops.mem_unmap(ops.ctx, va + (4ULL * kVmmPageBytes), kVmmPageBytes), WI_ERR_CUDA);

    ASSERT_EQ(ops.mem_unmap(ops.ctx, va, kVmmPageBytes), WI_OK);
    ASSERT_EQ(ops.mem_unmap(ops.ctx, va + kVmmPageBytes, kVmmPageBytes), WI_OK);
    ASSERT_EQ(ops.mem_address_free(ops.ctx, va, 2U * kVmmPageBytes), WI_OK);
    ASSERT_EQ(ops.mem_release(ops.ctx, h1), WI_OK);
    ASSERT_EQ(ops.mem_release(ops.ctx, h2), WI_OK);
    EXPECT_EQ(driver.reserve_calls(), 2ULL);
    EXPECT_EQ(driver.free_calls(), 2ULL);
    EXPECT_EQ(driver.create_calls(), 2ULL);
    EXPECT_EQ(driver.release_calls(), 2ULL);
    EXPECT_EQ(driver.map_calls(), 5ULL);
    EXPECT_EQ(driver.unmap_calls(), 4ULL);
    EXPECT_EQ(driver.set_access_calls(), 3ULL);
    EXPECT_EQ(driver.get_access_calls(), 3ULL);
    EXPECT_EQ(driver.memset_calls(), 3ULL);
    EXPECT_EQ(driver.sync_calls(), 2ULL);
    driver.expect_zero_leaks();
}

// ============================================================================
// 1. Granularity, alignment, overflow arithmetic, & VmmDriverOps validation
// ============================================================================

TEST(VmmArithmeticAndOpsTest, CheckedAddAndMulOverflow) {
    uint64_t out = 0ULL;
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();

    EXPECT_TRUE(checked_add_u64(0ULL, 0ULL, out));
    EXPECT_EQ(out, 0ULL);
    EXPECT_TRUE(checked_add_u64(kMax - 10ULL, 10ULL, out));
    EXPECT_EQ(out, kMax);
    EXPECT_TRUE(checked_add_u64(kMax, 0ULL, out));
    EXPECT_EQ(out, kMax);
    EXPECT_TRUE(checked_add_u64(0ULL, kMax, out));
    EXPECT_EQ(out, kMax);
    EXPECT_FALSE(checked_add_u64(kMax, 1ULL, out));
    EXPECT_FALSE(checked_add_u64(kMax - 5ULL, 6ULL, out));
    EXPECT_FALSE(checked_add_u64(kMax, kMax, out));

    EXPECT_TRUE(checked_mul_u64(0ULL, 0ULL, out));
    EXPECT_EQ(out, 0ULL);
    EXPECT_TRUE(checked_mul_u64(0ULL, kMax, out));
    EXPECT_EQ(out, 0ULL);
    EXPECT_TRUE(checked_mul_u64(kMax, 0ULL, out));
    EXPECT_EQ(out, 0ULL);
    EXPECT_TRUE(checked_mul_u64(1ULL, kMax, out));
    EXPECT_EQ(out, kMax);
    EXPECT_TRUE(checked_mul_u64(kMax, 1ULL, out));
    EXPECT_EQ(out, kMax);
    EXPECT_TRUE(checked_mul_u64(1ULL << 32U, 1ULL << 31U, out));
    EXPECT_EQ(out, 1ULL << 63U);
    EXPECT_FALSE(checked_mul_u64(1ULL << 32U, 1ULL << 32U, out));
    EXPECT_FALSE(checked_mul_u64(kMax, 2ULL, out));
    EXPECT_FALSE(checked_mul_u64(2ULL, kMax, out));
    EXPECT_FALSE(checked_mul_u64((kMax / 3ULL) + 1ULL, 3ULL, out));
}

TEST(VmmArithmeticAndOpsTest, GranularityValidationAndRounding) {
    EXPECT_FALSE(is_valid_vmm_granularity(0U));
    EXPECT_FALSE(is_valid_vmm_granularity(3U * kKiB));
    EXPECT_TRUE(is_valid_vmm_granularity(4U * kKiB));
    EXPECT_TRUE(is_valid_vmm_granularity(64U * kKiB));
    EXPECT_TRUE(is_valid_vmm_granularity(kVmmPageBytes));
    EXPECT_FALSE(is_valid_vmm_granularity(3U * kMiB));
    EXPECT_FALSE(is_valid_vmm_granularity(4U * kMiB));

    // Rounding with 64 KiB granularity.
    constexpr uint64_t kGran64K = 64ULL * kKiB;
    auto r = round_up_vmm_size(0ULL, kGran64K);
    ASSERT_TRUE(r.ok());
    EXPECT_EQ(*r.value, 0ULL);

    r = round_up_vmm_size(1ULL, kGran64K);
    ASSERT_TRUE(r.ok());
    EXPECT_EQ(*r.value, kGran64K);

    r = round_up_vmm_size(kGran64K - 1ULL, kGran64K);
    ASSERT_TRUE(r.ok());
    EXPECT_EQ(*r.value, kGran64K);

    r = round_up_vmm_size(kGran64K, kGran64K);
    ASSERT_TRUE(r.ok());
    EXPECT_EQ(*r.value, kGran64K);

    r = round_up_vmm_size(kGran64K + 1ULL, kGran64K);
    ASSERT_TRUE(r.ok());
    EXPECT_EQ(*r.value, 2ULL * kGran64K);

    // 2 MiB boundary crossings with both 64 KiB and 2 MiB granularities.
    r = round_up_vmm_size(kVmmPageBytes - 1ULL, kGran64K);
    ASSERT_TRUE(r.ok());
    EXPECT_EQ(*r.value, kVmmPageBytes);

    r = round_up_vmm_size(kVmmPageBytes, kGran64K);
    ASSERT_TRUE(r.ok());
    EXPECT_EQ(*r.value, kVmmPageBytes);

    r = round_up_vmm_size(kVmmPageBytes + 1ULL, kGran64K);
    ASSERT_TRUE(r.ok());
    EXPECT_EQ(*r.value, kVmmPageBytes + kGran64K);

    r = round_up_vmm_size(0ULL, kVmmPageBytes);
    ASSERT_TRUE(r.ok());
    EXPECT_EQ(*r.value, 0ULL);

    r = round_up_vmm_size(kVmmPageBytes - 1ULL, kVmmPageBytes);
    ASSERT_TRUE(r.ok());
    EXPECT_EQ(*r.value, kVmmPageBytes);

    r = round_up_vmm_size(kVmmPageBytes, kVmmPageBytes);
    ASSERT_TRUE(r.ok());
    EXPECT_EQ(*r.value, kVmmPageBytes);

    r = round_up_vmm_size(kVmmPageBytes + 1ULL, kVmmPageBytes);
    ASSERT_TRUE(r.ok());
    EXPECT_EQ(*r.value, 2ULL * kVmmPageBytes);

    // Zero granularity and overflow near UINT64_MAX.
    r = round_up_vmm_size(4096ULL, 0ULL);
    EXPECT_FALSE(r.ok());
    EXPECT_EQ(r.status, WI_ERR_INVALID_ARG);

    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    const uint64_t max_mult = align_down_u64(kMax, kVmmPageBytes);
    r = round_up_vmm_size(max_mult - 1ULL, kVmmPageBytes);
    ASSERT_TRUE(r.ok());
    EXPECT_EQ(*r.value, max_mult);

    r = round_up_vmm_size(max_mult, kVmmPageBytes);
    ASSERT_TRUE(r.ok());
    EXPECT_EQ(*r.value, max_mult);

    r = round_up_vmm_size(max_mult + 1ULL, kVmmPageBytes);
    EXPECT_FALSE(r.ok());
    EXPECT_EQ(r.status, WI_ERR_INVALID_ARG);

    r = round_up_vmm_size(kMax, kVmmPageBytes);
    EXPECT_FALSE(r.ok());
    EXPECT_EQ(r.status, WI_ERR_INVALID_ARG);

    // VmmOutcome helpers.
    const auto ok_out = VmmOutcome<int>::success(42);
    EXPECT_TRUE(ok_out.ok());
    EXPECT_TRUE(static_cast<bool>(ok_out));
    EXPECT_EQ(*ok_out.value, 42);
    const auto err_out = VmmOutcome<int>::failure(WI_ERR_CUDA, "failed");
    EXPECT_FALSE(err_out.ok());
    EXPECT_FALSE(static_cast<bool>(err_out));
    EXPECT_EQ(err_out.status, WI_ERR_CUDA);
    EXPECT_EQ(err_out.error, "failed");
}

TEST(VmmArithmeticAndOpsTest, DriverOpsValidationAndUnsupportedGpuRejection) {
    const VmmDriverOps empty_ops;
    EXPECT_FALSE(empty_ops.valid());

    FakeVmmDriver driver;
    const VmmDriverOps full_ops = driver.make_ops();
    EXPECT_TRUE(full_ops.valid());

    // Nulling out each of the 14 required function pointers must fail valid().
    const std::array<std::function<void(VmmDriverOps&)>, 14U> clearers = {
        [](VmmDriverOps& o) { o.query_vmm_support = nullptr; },
        [](VmmDriverOps& o) { o.get_allocation_granularity = nullptr; },
        [](VmmDriverOps& o) { o.mem_get_info = nullptr; },
        [](VmmDriverOps& o) { o.mem_create = nullptr; },
        [](VmmDriverOps& o) { o.mem_release = nullptr; },
        [](VmmDriverOps& o) { o.mem_address_reserve = nullptr; },
        [](VmmDriverOps& o) { o.mem_address_free = nullptr; },
        [](VmmDriverOps& o) { o.mem_map = nullptr; },
        [](VmmDriverOps& o) { o.mem_unmap = nullptr; },
        [](VmmDriverOps& o) { o.mem_set_access = nullptr; },
        [](VmmDriverOps& o) { o.mem_get_access = nullptr; },
        [](VmmDriverOps& o) { o.mem_memset_async = nullptr; },
        [](VmmDriverOps& o) { o.mem_memcpy_h2d_async = nullptr; },
        [](VmmDriverOps& o) { o.stream_synchronize = nullptr; },
    };
    for (const auto& clear_fn : clearers) {
        VmmDriverOps broken = full_ops;
        clear_fn(broken);
        EXPECT_FALSE(broken.valid());
    }
    {
        VmmDriverOps neg_dev = full_ops;
        neg_dev.device_index = -1;
        EXPECT_FALSE(neg_dev.valid());
    }

    // Invalid ops rejected cleanly by PhysicalPageReservoir::create.
    {
        PhysicalPageReservoirConfig cfg;
        cfg.max_pages = 4ULL;
        auto out = PhysicalPageReservoir::create(empty_ops, cfg);
        EXPECT_FALSE(out.ok());
        EXPECT_EQ(out.status, WI_ERR_INVALID_ARG);
    }

    // vmm_supported == false -> WI_ERR_UNSUPPORTED_GPU.
    {
        FakeVmmDriver unsupported_drv;
        unsupported_drv.set_vmm_supported(false);
        PhysicalPageReservoirConfig cfg;
        cfg.max_pages = 4ULL;
        auto out = PhysicalPageReservoir::create(unsupported_drv.make_ops(), cfg);
        EXPECT_FALSE(out.ok());
        EXPECT_EQ(out.status, WI_ERR_UNSUPPORTED_GPU);
        unsupported_drv.expect_zero_leaks();
    }

    // Invalid granularities (0, 3 MiB, 4 MiB) -> WI_ERR_UNSUPPORTED_GPU.
    for (const size_t bad_gran : std::array<size_t, 3U>{0U, 3U * kMiB, 4U * kMiB}) {
        FakeVmmDriver bad_gran_drv;
        bad_gran_drv.set_min_granularity(bad_gran);
        PhysicalPageReservoirConfig cfg;
        cfg.max_pages = 4ULL;
        auto out = PhysicalPageReservoir::create(bad_gran_drv.make_ops(), cfg);
        EXPECT_FALSE(out.ok()) << "bad_gran=" << bad_gran;
        EXPECT_EQ(out.status, WI_ERR_UNSUPPORTED_GPU) << "bad_gran=" << bad_gran;
        bad_gran_drv.expect_zero_leaks();
    }

    // Valid sub-2MiB divisor granularity (64 KiB) succeeds and is recorded.
    {
        FakeVmmDriver gran64_drv;
        gran64_drv.set_min_granularity(64U * kKiB);
        auto res = create_reservoir_or_fail(gran64_drv, 4ULL);
        ASSERT_NE(res, nullptr);
        EXPECT_EQ(res->min_granularity_bytes(), 64U * kKiB);
        res.reset();
        gran64_drv.expect_zero_leaks();
    }
}

// ============================================================================
// 2. TierBudget single-deduction & CudaGraphsPoolBudget
// ============================================================================

TEST(VmmTierBudgetAndGraphsPoolTest, SingleDeductionAcrossAllGpuTiers) {
    struct TierCase {
        uint64_t total_gib;
        uint64_t free_gib;
        uint64_t desktop_reserve;
        uint32_t sm_count;
        wi_gpu_tier_t expected_tier;
    };

    const std::array<TierCase, 5U> cases = {{
        {16ULL, 15ULL, kDesktopVramFallbackBytes, 36U, WI_TIER_16G},
        {24ULL, 23ULL, 0ULL, 64U, WI_TIER_24G},
        {32ULL, 31ULL, kDesktopVramFallbackBytes, 128U, WI_TIER_32G},
        {48ULL, 47ULL, 0ULL, 144U, WI_TIER_48G},
        {96ULL, 95ULL, 0ULL, 188U, WI_TIER_96G},
    }};

    for (const TierCase& tc : cases) {
        const TierBudgetInput input{
            .vram_total_bytes = tc.total_gib * kGiB,
            .vram_free_bytes = tc.free_gib * kGiB,
            .desktop_reserve_bytes = tc.desktop_reserve,
            .sm_count = tc.sm_count,
        };
        const TierBudgetOutcome outcome = compute_tier_budget(input);
        ASSERT_TRUE(outcome.ok()) << "tier_gib=" << tc.total_gib;
        const TierBudget& b = *outcome.budget;
        EXPECT_EQ(b.tier, tc.expected_tier);

        const uint64_t max_pages = default_reservoir_max_pages(b);
        const uint64_t arena_pages =
            align_down_u64(b.vram_budget_for_arenas_bytes, kVmmPageBytes) / kVmmPageBytes;
        const uint64_t expected_pages = (b.va_scratch_bytes / kVmmPageBytes) + arena_pages;
        EXPECT_EQ(max_pages, expected_pages);

        // Zero double deduction: reservoir + graphs + cublaslt fits vram_usable within < 2 MiB.
        const uint64_t accounted =
            (max_pages * kVmmPageBytes) + b.cuda_graphs_pool_bytes + b.cublaslt_workspaces_bytes;
        EXPECT_LE(accounted, b.vram_usable_bytes);
        EXPECT_LT(b.vram_usable_bytes - accounted, kVmmPageBytes);

        // make_reservoir_config wires cap, desktop reserve, pinned MMU provider, and init_stream.
        const VmmStreamHandle stream = make_stream(0x55U);
        const PhysicalPageReservoirConfig cfg = make_reservoir_config(
            b, tc.desktop_reserve, []() noexcept { return 12ULL * kMiB; }, stream);
        EXPECT_EQ(cfg.max_pages, expected_pages);
        EXPECT_EQ(cfg.desktop_reserve_bytes, tc.desktop_reserve);
        EXPECT_EQ(cfg.init_stream, stream);
        ASSERT_TRUE(static_cast<bool>(cfg.pinned_mmu_vram_bytes_provider));
        EXPECT_EQ(cfg.pinned_mmu_vram_bytes_provider(), 12ULL * kMiB);
    }

    // Non-2MiB-aligned vram_budget_for_arenas_bytes rounds down without double deduction.
    TierBudget custom_budget;
    custom_budget.va_scratch_bytes = kVaScratchBytes;
    custom_budget.vram_budget_for_arenas_bytes = (10ULL * kVmmPageBytes) + (kVmmPageBytes - 1ULL);
    EXPECT_EQ(default_reservoir_max_pages(custom_budget),
              (kVaScratchBytes / kVmmPageBytes) + 10ULL);
}

TEST(VmmTierBudgetAndGraphsPoolTest, CudaGraphsPoolBudgetLifecycleErrorsAndThreads) {
    const TierBudgetOutcome tier16 = compute_tier_budget(TierBudgetInput{
        .vram_total_bytes = 16ULL * kGiB,
        .vram_free_bytes = 15ULL * kGiB,
        .desktop_reserve_bytes = kDesktopVramFallbackBytes,
        .sm_count = 36U,
    });
    ASSERT_TRUE(tier16.ok());

    auto pool = CudaGraphsPoolBudget::from_tier_budget(*tier16.budget);
    const uint64_t cap = tier16.budget->cuda_graphs_pool_bytes;
    EXPECT_EQ(pool.capacity_bytes(), cap);
    EXPECT_EQ(pool.reserved_bytes(), 0ULL);
    EXPECT_EQ(pool.available_bytes(), cap);
    EXPECT_EQ(pool.peak_reserved_bytes(), 0ULL);
    EXPECT_EQ(pool.estimated_remaining_graphs(), cap / kEstimatedBytesPerGraph);

    // Reject 0-byte reserve and release.
    EXPECT_EQ(pool.try_reserve(0ULL), WI_ERR_INVALID_ARG);
    EXPECT_EQ(pool.release(0ULL), WI_ERR_INVALID_ARG);
    EXPECT_EQ(pool.release(kEstimatedBytesPerGraph), WI_ERR_INVALID_ARG);

    // Default reserve (22 MiB) & custom reserve.
    EXPECT_EQ(pool.try_reserve(), WI_OK);
    EXPECT_EQ(pool.reserved_bytes(), kEstimatedBytesPerGraph);
    EXPECT_EQ(pool.peak_reserved_bytes(), kEstimatedBytesPerGraph);
    EXPECT_EQ(pool.available_bytes(), cap - kEstimatedBytesPerGraph);
    EXPECT_EQ(pool.estimated_remaining_graphs(),
              (cap - kEstimatedBytesPerGraph) / kEstimatedBytesPerGraph);

    const uint64_t rem = pool.available_bytes();
    EXPECT_EQ(pool.try_reserve(rem + 1ULL), WI_REFUSED_CAPACITY);
    EXPECT_EQ(pool.try_reserve(std::numeric_limits<uint64_t>::max()), WI_REFUSED_CAPACITY);
    EXPECT_EQ(pool.reserved_bytes(), kEstimatedBytesPerGraph);

    // Exact fill to capacity.
    EXPECT_EQ(pool.try_reserve(rem), WI_OK);
    EXPECT_EQ(pool.available_bytes(), 0ULL);
    EXPECT_EQ(pool.peak_reserved_bytes(), cap);
    EXPECT_EQ(pool.estimated_remaining_graphs(), 0ULL);
    EXPECT_EQ(pool.try_reserve(1ULL), WI_REFUSED_CAPACITY);

    // Release preserves peak; underflow and double-release rejected.
    EXPECT_EQ(pool.release(rem), WI_OK);
    EXPECT_EQ(pool.reserved_bytes(), kEstimatedBytesPerGraph);
    EXPECT_EQ(pool.peak_reserved_bytes(), cap);
    EXPECT_EQ(pool.release(kEstimatedBytesPerGraph + 1ULL), WI_ERR_INVALID_ARG);
    EXPECT_EQ(pool.release(), WI_OK);
    EXPECT_EQ(pool.reserved_bytes(), 0ULL);
    EXPECT_EQ(pool.release(), WI_ERR_INVALID_ARG);
    EXPECT_EQ(pool.peak_reserved_bytes(), cap);

    // Multi-threaded contention under std::jthread.
    CudaGraphsPoolBudget mt_pool(64ULL * kMiB);
    constexpr size_t kThreads = 8U;
    constexpr size_t kIters = 200U;
    std::atomic<uint64_t> errors{0ULL};
    {
        std::vector<std::jthread> workers;
        workers.reserve(kThreads);
        for (size_t t = 0U; t < kThreads; ++t) {
            workers.emplace_back([&mt_pool, &errors]() {
                for (size_t i = 0U; i < kIters; ++i) {
                    if (mt_pool.try_reserve(1ULL * kMiB) != WI_OK) {
                        errors.fetch_add(1ULL);
                        continue;
                    }
                    if (mt_pool.release(1ULL * kMiB) != WI_OK) {
                        errors.fetch_add(1ULL);
                    }
                }
            });
        }
    }
    EXPECT_EQ(errors.load(), 0ULL);
    EXPECT_EQ(mt_pool.reserved_bytes(), 0ULL);
    EXPECT_EQ(mt_pool.available_bytes(), 64ULL * kMiB);
    EXPECT_GT(mt_pool.peak_reserved_bytes(), 0ULL);
    EXPECT_LE(mt_pool.peak_reserved_bytes(), 64ULL * kMiB);
}

// ============================================================================
// 3. PhysicalPageReservoir lifecycle, LIFO, headroom guard, & fault injection
// ============================================================================

TEST(PhysicalPageReservoirTest, ZeroPageInitSequenceAndCoherence) {
    FakeVmmDriver driver;
    const VmmStreamHandle init_stream = make_stream(0x1234U);

    {
        auto res = create_reservoir_or_fail(driver, 8ULL, 0ULL, {}, init_stream);
        ASSERT_NE(res, nullptr);

        EXPECT_NE(res->zero_page_handle(), 0ULL);
        EXPECT_EQ(res->zero_page_bytes(), kVmmPageBytes);
        EXPECT_EQ(res->max_pages(), 8ULL);
        EXPECT_EQ(res->created_pages(), 0U);
        EXPECT_EQ(res->free_pool_pages(), 0U);
        EXPECT_EQ(res->in_use_pages(), 0U);
        EXPECT_TRUE(driver.is_handle_zeroed(res->zero_page_handle()));
        EXPECT_EQ(driver.last_memset_stream(), init_stream);
        EXPECT_EQ(driver.last_reserve_alignment(), kVmmPageBytes);
        EXPECT_EQ(driver.live_handle_count(), 1U);
        EXPECT_EQ(driver.live_reservation_count(), 0U);
        EXPECT_EQ(driver.active_mapping_count(), 0U);
        EXPECT_EQ(driver.reserve_calls(), 1ULL);
        EXPECT_EQ(driver.free_calls(), 1ULL);
        EXPECT_EQ(driver.create_calls(), 1ULL);
        EXPECT_EQ(driver.map_calls(), 1ULL);
        EXPECT_EQ(driver.unmap_calls(), 1ULL);
        EXPECT_EQ(driver.set_access_calls(), 1ULL);
        EXPECT_EQ(driver.memset_calls(), 1ULL);
        EXPECT_EQ(driver.sync_calls(), 1ULL);

        // Verify strict Reserve -> Map -> SetAccess -> Memset -> StreamSync -> Unmap -> Free order.
        const std::array<std::string_view, 7U> expected_seq = {
            "Reserve", "Map", "SetAccess", "Memset", "StreamSync", "Unmap", "Free"};
        expect_event_subsequence(driver.events(), expected_seq);

        const auto streams = driver.synced_streams();
        ASSERT_FALSE(streams.empty());
        EXPECT_EQ(streams.back(), init_stream);
    }

    driver.expect_zero_leaks();
}

TEST(PhysicalPageReservoirTest, CreateFaultInjectionAtEveryStepZeroLeaks) {
    // Reject max_pages == 0.
    {
        FakeVmmDriver driver;
        PhysicalPageReservoirConfig cfg;
        cfg.max_pages = 0ULL;
        auto out = PhysicalPageReservoir::create(driver.make_ops(), cfg);
        EXPECT_FALSE(out.ok());
        EXPECT_EQ(out.status, WI_REFUSED_CAPACITY);
        driver.expect_zero_leaks();
    }

    // Reject headroom failure during Zero-Page creation.
    {
        FakeVmmDriver driver;
        driver.set_vram_free_bytes(kVmmPageBytes + (10ULL * kMiB) - 1ULL);
        PhysicalPageReservoirConfig cfg;
        cfg.max_pages = 4ULL;
        cfg.desktop_reserve_bytes = 6ULL * kMiB;
        cfg.pinned_mmu_vram_bytes_provider = []() noexcept { return 4ULL * kMiB; };
        auto out = PhysicalPageReservoir::create(driver.make_ops(), std::move(cfg));
        EXPECT_FALSE(out.ok());
        EXPECT_EQ(out.status, WI_REFUSED_CAPACITY);
        driver.expect_zero_leaks();
    }

    struct FaultCase {
        VmmOp op;
        wi_status_t status;
        const char* name;
    };

    const std::array<FaultCase, 11U> cases = {{
        {VmmOp::QueryVmmSupport, WI_ERR_CUDA, "query_vmm_support"},
        {VmmOp::GetAllocationGranularity, WI_ERR_CUDA, "get_allocation_granularity"},
        {VmmOp::MemGetInfo, WI_ERR_CUDA, "mem_get_info"},
        {VmmOp::MemCreate, WI_ERR_OUT_OF_MEMORY, "mem_create"},
        {VmmOp::MemAddressReserve, WI_ERR_OUT_OF_MEMORY, "mem_address_reserve"},
        {VmmOp::MemMap, WI_ERR_CUDA, "mem_map"},
        {VmmOp::MemSetAccess, WI_ERR_CUDA, "mem_set_access"},
        {VmmOp::MemMemsetAsync, WI_ERR_CUDA, "mem_memset_async"},
        {VmmOp::StreamSynchronize, WI_ERR_CUDA, "stream_synchronize"},
        {VmmOp::MemUnmap, WI_ERR_CUDA, "mem_unmap"},
        {VmmOp::MemAddressFree, WI_ERR_CUDA, "mem_address_free"},
    }};

    for (const FaultCase& fc : cases) {
        FakeVmmDriver driver;
        driver.inject_fault(fc.op, 1ULL, fc.status);
        PhysicalPageReservoirConfig cfg;
        cfg.max_pages = 4ULL;
        auto out = PhysicalPageReservoir::create(driver.make_ops(), cfg);
        EXPECT_FALSE(out.ok()) << "step=" << fc.name;
        EXPECT_EQ(out.status, fc.status) << "step=" << fc.name;
        if (fc.op == VmmOp::MemUnmap || fc.op == VmmOp::MemAddressFree) {
            // Driver refused teardown of temp VA, but Zero-Page physical handle MUST be released
            // and both teardown calls MUST have been attempted.
            EXPECT_EQ(driver.live_handle_count(), 0U) << "step=" << fc.name;
            EXPECT_GE(driver.unmap_calls(), 1ULL) << "step=" << fc.name;
            EXPECT_GE(driver.free_calls(), 1ULL) << "step=" << fc.name;
            EXPECT_EQ(driver.release_calls(), 1ULL) << "step=" << fc.name;
        } else {
            driver.expect_zero_leaks();
        }
    }
}

TEST(PhysicalPageReservoirTest, LazyCreationStaticCapSetMaxPagesAndLifo) {
    FakeVmmDriver driver;
    {
        // max_pages == 1 means only Zero-Page fits (0 allocatable pages).
        auto res1 = create_reservoir_or_fail(driver, 1ULL);
        ASSERT_NE(res1, nullptr);
        const auto fail_cap = res1->acquire_page();
        EXPECT_FALSE(fail_cap.ok());
        EXPECT_EQ(fail_cap.status, WI_REFUSED_CAPACITY);
    }
    driver.expect_zero_leaks();

    {
        // max_pages == 5 -> 4 allocatable pages (Zero-Page consumes 1).
        auto res = create_reservoir_or_fail(driver, 5ULL);
        ASSERT_NE(res, nullptr);
        const uint64_t creates_after_init = driver.create_calls();

        auto a1 = res->acquire_page();
        auto a2 = res->acquire_page();
        ASSERT_TRUE(a1.ok());
        ASSERT_TRUE(a2.ok());
        EXPECT_NE(*a1.value, *a2.value);
        EXPECT_NE(*a1.value, res->zero_page_handle());
        EXPECT_EQ(res->created_pages(), 2U);
        EXPECT_EQ(res->in_use_pages(), 2U);
        EXPECT_EQ(driver.create_calls(), creates_after_init + 2ULL);

        // Lower cap to 3 (2 allocatable pages): 3rd acquire must be refused.
        res->set_max_pages(3ULL);
        EXPECT_EQ(res->max_pages(), 3ULL);
        const auto refused_lowered = res->acquire_page();
        EXPECT_FALSE(refused_lowered.ok());
        EXPECT_EQ(refused_lowered.status, WI_REFUSED_CAPACITY);

        // Raise cap to 5 (4 allocatable pages): 3rd & 4th succeed, 5th refused.
        res->set_max_pages(5ULL);
        auto a3 = res->acquire_page();
        auto a4 = res->acquire_page();
        ASSERT_TRUE(a3.ok());
        ASSERT_TRUE(a4.ok());
        EXPECT_EQ(res->created_pages(), 4U);
        EXPECT_EQ(res->in_use_pages(), 4U);

        const auto refused_cap = res->acquire_page();
        EXPECT_FALSE(refused_cap.ok());
        EXPECT_EQ(refused_cap.status, WI_REFUSED_CAPACITY);

        // TLB-warm LIFO ordering without calling mem_release.
        const uint64_t releases_before = driver.release_calls();
        const uint64_t creates_before = driver.create_calls();
        EXPECT_EQ(res->release_page(*a1.value), WI_OK);
        EXPECT_EQ(res->release_page(*a2.value), WI_OK);
        EXPECT_EQ(res->release_page(*a3.value), WI_OK);
        EXPECT_EQ(res->release_page(*a4.value), WI_OK);
        EXPECT_EQ(driver.release_calls(), releases_before);
        EXPECT_EQ(res->in_use_pages(), 0U);
        EXPECT_EQ(res->free_pool_pages(), 4U);

        // Must pop in exact LIFO order: a4, a3, a2, a1, with zero new mem_create calls.
        auto r4 = res->acquire_page();
        auto r3 = res->acquire_page();
        auto r2 = res->acquire_page();
        auto r1 = res->acquire_page();
        ASSERT_TRUE(r4.ok() && r3.ok() && r2.ok() && r1.ok());
        EXPECT_EQ(*r4.value, *a4.value);
        EXPECT_EQ(*r3.value, *a3.value);
        EXPECT_EQ(*r2.value, *a2.value);
        EXPECT_EQ(*r1.value, *a1.value);
        EXPECT_EQ(driver.create_calls(), creates_before);

        EXPECT_EQ(res->release_page(*r1.value), WI_OK);
        EXPECT_EQ(res->release_page(*r2.value), WI_OK);
        EXPECT_EQ(res->release_page(*r3.value), WI_OK);
        EXPECT_EQ(res->release_page(*r4.value), WI_OK);
    }
    driver.expect_zero_leaks();
}

TEST(PhysicalPageReservoirTest, LiveHeadroomGuardOverflowAndDriverErrors) {
    FakeVmmDriver driver;
    std::atomic<uint64_t> pinned_mmu_bytes{10ULL * kMiB};
    constexpr uint64_t kDesktopReserve = 100ULL * kMiB;

    {
        auto res = create_reservoir_or_fail(
            driver, 16ULL, kDesktopReserve,
            [&pinned_mmu_bytes]() noexcept { return pinned_mmu_bytes.load(); });
        ASSERT_NE(res, nullptr);

        // Required free = 2 MiB + 100 MiB + 10 MiB = 112 MiB.
        driver.set_vram_free_bytes((112ULL * kMiB) - 1ULL);
        const uint64_t creates_before = driver.create_calls();
        auto fail_low = res->acquire_page();
        EXPECT_FALSE(fail_low.ok());
        EXPECT_EQ(fail_low.status, WI_REFUSED_CAPACITY);
        EXPECT_EQ(driver.create_calls(), creates_before);

        // Exact boundary passes.
        driver.set_vram_free_bytes(112ULL * kMiB);
        auto ok_exact = res->acquire_page();
        ASSERT_TRUE(ok_exact.ok());
        EXPECT_EQ(res->release_page(*ok_exact.value), WI_OK);

        // Growing dynamic pinned MMU provider triggers headroom refusal on next create.
        driver.set_vram_free_bytes(130ULL * kMiB);
        auto p1 = res->acquire_page();
        ASSERT_TRUE(p1.ok());
        pinned_mmu_bytes.store(30ULL * kMiB);
        auto fail_pinned = res->acquire_page();
        EXPECT_FALSE(fail_pinned.ok());
        EXPECT_EQ(fail_pinned.status, WI_REFUSED_CAPACITY);

        // Overflow in 2 MiB + desktop_reserve + pinned_mmu_bytes -> WI_REFUSED_CAPACITY.
        pinned_mmu_bytes.store(std::numeric_limits<uint64_t>::max() - (50ULL * kMiB));
        driver.set_vram_free_bytes(std::numeric_limits<uint64_t>::max());
        auto fail_overflow = res->acquire_page();
        EXPECT_FALSE(fail_overflow.ok());
        EXPECT_EQ(fail_overflow.status, WI_REFUSED_CAPACITY);

        // Driver error on mem_get_info and mem_create propagates cleanly.
        pinned_mmu_bytes.store(0ULL);
        driver.set_vram_free_bytes(10ULL * kGiB);
        driver.inject_fault(VmmOp::MemGetInfo, 1ULL, WI_ERR_CUDA);
        auto fail_info = res->acquire_page();
        EXPECT_FALSE(fail_info.ok());
        EXPECT_EQ(fail_info.status, WI_ERR_CUDA);

        driver.inject_fault(VmmOp::MemCreate, 1ULL, WI_ERR_OUT_OF_MEMORY);
        auto fail_create = res->acquire_page();
        EXPECT_FALSE(fail_create.ok());
        EXPECT_EQ(fail_create.status, WI_ERR_OUT_OF_MEMORY);

        EXPECT_EQ(res->release_page(*p1.value), WI_OK);
    }
    driver.expect_zero_leaks();
}

TEST(PhysicalPageReservoirTest, ReservePagesTrimColdestFirstAndFaultMidLoop) {
    FakeVmmDriver driver;
    {
        auto res = create_reservoir_or_fail(driver, 8ULL, 100ULL * kMiB);
        ASSERT_NE(res, nullptr);

        // Reserve 0 is a no-op; reserve > (max_pages - 1) fails capacity.
        EXPECT_EQ(res->reserve_pages(0U), WI_OK);
        EXPECT_EQ(res->created_pages(), 0U);
        EXPECT_EQ(res->reserve_pages(8U), WI_REFUSED_CAPACITY);
        EXPECT_EQ(res->created_pages(), 0U);

        // Normal reserve_pages(4) + idempotent smaller reserve_pages(2).
        EXPECT_EQ(res->reserve_pages(4U), WI_OK);
        EXPECT_EQ(res->created_pages(), 4U);
        EXPECT_EQ(res->free_pool_pages(), 4U);
        EXPECT_EQ(res->in_use_pages(), 0U);
        EXPECT_EQ(res->reserve_pages(2U), WI_OK);
        EXPECT_EQ(res->created_pages(), 4U);

        // Mid-loop headroom failure during reserve_pages(7): allows only 1 more page then refuses.
        driver.set_vram_free_bytes((100ULL * kMiB) + (2ULL * kVmmPageBytes) - 1ULL);
        EXPECT_EQ(res->reserve_pages(7U), WI_REFUSED_CAPACITY);
        EXPECT_EQ(res->created_pages(), 5U);
        EXPECT_EQ(res->free_pool_pages(), 5U);

        // Drain all 5 and trim to 0 so we can test exact LIFO coldest-first eviction.
        driver.set_vram_free_bytes(10ULL * kGiB);
        EXPECT_EQ(res->trim_free_pool(0U), WI_OK);
        EXPECT_EQ(res->created_pages(), 0U);
        EXPECT_EQ(res->free_pool_pages(), 0U);

        auto h1 = res->acquire_page();
        auto h2 = res->acquire_page();
        auto h3 = res->acquire_page();
        auto h4 = res->acquire_page();
        ASSERT_TRUE(h1.ok() && h2.ok() && h3.ok() && h4.ok());
        EXPECT_EQ(res->release_page(*h1.value), WI_OK); // coldest
        EXPECT_EQ(res->release_page(*h2.value), WI_OK);
        EXPECT_EQ(res->release_page(*h3.value), WI_OK);
        EXPECT_EQ(res->release_page(*h4.value), WI_OK); // hottest LIFO top

        // trim_free_pool(2) releases coldest h1, h2 and keeps warm top h3, h4.
        EXPECT_EQ(res->trim_free_pool(2U), WI_OK);
        EXPECT_EQ(res->created_pages(), 2U);
        EXPECT_EQ(res->free_pool_pages(), 2U);
        EXPECT_FALSE(driver.is_handle_live(*h1.value));
        EXPECT_FALSE(driver.is_handle_live(*h2.value));
        EXPECT_TRUE(driver.is_handle_live(*h3.value));
        EXPECT_TRUE(driver.is_handle_live(*h4.value));

        // Trim above current free pool is a no-op.
        EXPECT_EQ(res->trim_free_pool(10U), WI_OK);
        EXPECT_EQ(res->free_pool_pages(), 2U);

        // Verify warm LIFO top is preserved (h4 then h3).
        auto top1 = res->acquire_page();
        auto top2 = res->acquire_page();
        ASSERT_TRUE(top1.ok() && top2.ok());
        EXPECT_EQ(*top1.value, *h4.value);
        EXPECT_EQ(*top2.value, *h3.value);

        // Acquire 2 more and release all 4 to test mem_release fault mid-trim.
        auto h5 = res->acquire_page();
        auto h6 = res->acquire_page();
        ASSERT_TRUE(h5.ok() && h6.ok());
        EXPECT_EQ(res->release_page(*top2.value), WI_OK);
        EXPECT_EQ(res->release_page(*top1.value), WI_OK);
        EXPECT_EQ(res->release_page(*h5.value), WI_OK);
        EXPECT_EQ(res->release_page(*h6.value), WI_OK);
        EXPECT_EQ(res->free_pool_pages(), 4U);

        driver.inject_fault(VmmOp::MemRelease, 2ULL, WI_ERR_CUDA);
        EXPECT_EQ(res->trim_free_pool(0U), WI_ERR_CUDA);
        // 1st handle released, 2nd failed -> 3 remain live in free_pool_ (+ 1 Zero-Page).
        EXPECT_EQ(res->free_pool_pages(), 3U);
        EXPECT_EQ(res->created_pages(), 3U);
        EXPECT_EQ(driver.live_handle_count(), 4U);
    }
    driver.expect_zero_leaks();
}

TEST(PhysicalPageReservoirTest, RejectsInvalidDoubleZeroAndUnknownReleases) {
    FakeVmmDriver driver;
    {
        auto res = create_reservoir_or_fail(driver, 4ULL);
        ASSERT_NE(res, nullptr);

        EXPECT_EQ(res->release_page(0ULL), WI_ERR_INVALID_ARG);
        EXPECT_EQ(res->release_page(res->zero_page_handle()), WI_ERR_INVALID_ARG);
        EXPECT_EQ(res->release_page(999999ULL), WI_ERR_INVALID_ARG);

        auto h = res->acquire_page();
        ASSERT_TRUE(h.ok());
        EXPECT_EQ(res->release_page(*h.value), WI_OK);
        // Double release must fail deterministically.
        EXPECT_EQ(res->release_page(*h.value), WI_ERR_INVALID_ARG);
        EXPECT_EQ(res->in_use_pages(), 0U);
        EXPECT_EQ(res->free_pool_pages(), 1U);
    }
    driver.expect_zero_leaks();
}

TEST(PhysicalPageReservoirTest, MultithreadedAcquireReleaseContention) {
    FakeVmmDriver driver;
    {
        auto res = create_reservoir_or_fail(driver, 33ULL);
        ASSERT_NE(res, nullptr);

        constexpr size_t kThreads = 8U;
        constexpr size_t kIters = 100U;
        std::atomic<uint64_t> errors{0ULL};
        {
            std::vector<std::jthread> workers;
            workers.reserve(kThreads);
            for (size_t t = 0U; t < kThreads; ++t) {
                workers.emplace_back([&res, &errors, t]() {
                    for (size_t i = 0U; i < kIters; ++i) {
                        const size_t batch = (i + t) % 3U + 1U;
                        std::vector<VmmPhysHandle> held;
                        held.reserve(batch);
                        for (size_t b = 0U; b < batch; ++b) {
                            auto out = res->acquire_page();
                            if (!out.ok() || *out.value == 0ULL ||
                                *out.value == res->zero_page_handle()) {
                                errors.fetch_add(1ULL);
                                break;
                            }
                            held.push_back(*out.value);
                        }
                        for (const VmmPhysHandle h : held) {
                            if (res->release_page(h) != WI_OK) {
                                errors.fetch_add(1ULL);
                            }
                        }
                    }
                });
            }
        }
        EXPECT_EQ(errors.load(), 0ULL);
        EXPECT_EQ(res->in_use_pages(), 0U);
        EXPECT_EQ(res->free_pool_pages(), res->created_pages());
        EXPECT_LE(res->created_pages(), 32U);
    }
    driver.expect_zero_leaks();
}

TEST(PhysicalPageReservoirTest, InvalidDriverReturnValuesZeroLeaks) {
    // zero_handle == 0 returned by mem_create -> WI_ERR_INTERNAL, zero leaks.
    {
        FakeVmmDriver driver;
        driver.override_next_create_handle(0ULL);
        PhysicalPageReservoirConfig cfg;
        cfg.max_pages = 4ULL;
        const auto out = PhysicalPageReservoir::create(driver.make_ops(), cfg);
        EXPECT_FALSE(out.ok());
        EXPECT_EQ(out.status, WI_ERR_INTERNAL);
        driver.expect_zero_leaks();
    }

    // temp_va == 0 returned by mem_address_reserve -> WI_ERR_INTERNAL, zero leaks.
    {
        FakeVmmDriver driver;
        driver.override_next_reserve_va(0ULL);
        PhysicalPageReservoirConfig cfg;
        cfg.max_pages = 4ULL;
        const auto out = PhysicalPageReservoir::create(driver.make_ops(), cfg);
        EXPECT_FALSE(out.ok());
        EXPECT_EQ(out.status, WI_ERR_INTERNAL);
        driver.expect_zero_leaks();
    }

    // Misaligned temp_va returned by mem_address_reserve -> WI_ERR_INTERNAL, freed, zero leaks.
    {
        FakeVmmDriver driver;
        driver.override_next_reserve_va(0x1000001000ULL);
        PhysicalPageReservoirConfig cfg;
        cfg.max_pages = 4ULL;
        const auto out = PhysicalPageReservoir::create(driver.make_ops(), cfg);
        EXPECT_FALSE(out.ok());
        EXPECT_EQ(out.status, WI_ERR_INTERNAL);
        driver.expect_zero_leaks();
    }

    // acquire_page rejects null handle and handle colliding with zero_page_handle.
    {
        FakeVmmDriver driver;
        {
            auto res = create_reservoir_or_fail(driver, 4ULL);
            ASSERT_NE(res, nullptr);

            driver.override_next_create_handle(0ULL);
            const auto null_h = res->acquire_page();
            EXPECT_FALSE(null_h.ok());
            EXPECT_EQ(null_h.status, WI_ERR_INTERNAL);

            driver.override_next_create_handle(res->zero_page_handle());
            const auto zero_h = res->acquire_page();
            EXPECT_FALSE(zero_h.ok());
            EXPECT_EQ(zero_h.status, WI_ERR_INTERNAL);
            EXPECT_EQ(res->created_pages(), 0U);
            EXPECT_EQ(res->in_use_pages(), 0U);
        }
        driver.expect_zero_leaks();
    }
}

TEST(PhysicalPageReservoirTest, LoweredMaxPagesEnforcedWithFreePool) {
    // Regression (Major #3): lowered set_max_pages must cap in-use pages even when free_pool_ is
    // non-empty (both cap = 2 and cap = 0).
    FakeVmmDriver driver;
    {
        auto res = create_reservoir_or_fail(driver, 8ULL);
        ASSERT_NE(res, nullptr);

        std::array<VmmPhysHandle, 4U> pages{};
        for (VmmPhysHandle& h : pages) {
            const auto out = res->acquire_page();
            ASSERT_TRUE(out.ok());
            h = *out.value;
        }
        for (const VmmPhysHandle h : pages) {
            ASSERT_EQ(res->release_page(h), WI_OK);
        }
        ASSERT_EQ(res->free_pool_pages(), 4U);
        ASSERT_EQ(res->in_use_pages(), 0U);

        // Lower cap to 3 (allocatable cap = 2): 2 acquires succeed, 3rd MUST be refused even
        // though 2 idle pages remain in free_pool_.
        res->set_max_pages(3ULL);
        const auto a1 = res->acquire_page();
        const auto a2 = res->acquire_page();
        ASSERT_TRUE(a1.ok());
        ASSERT_TRUE(a2.ok());
        EXPECT_EQ(res->in_use_pages(), 2U);
        EXPECT_EQ(res->free_pool_pages(), 2U);

        const auto refused = res->acquire_page();
        EXPECT_FALSE(refused.ok());
        EXPECT_EQ(refused.status, WI_REFUSED_CAPACITY);
        EXPECT_EQ(res->in_use_pages(), 2U);
        EXPECT_EQ(res->free_pool_pages(), 2U);

        ASSERT_EQ(res->release_page(*a1.value), WI_OK);
        ASSERT_EQ(res->release_page(*a2.value), WI_OK);
        ASSERT_EQ(res->free_pool_pages(), 4U);
        ASSERT_EQ(res->in_use_pages(), 0U);

        // Lower cap to 1 (allocatable cap = 0) and 0: must refuse immediately with idle pages.
        res->set_max_pages(1ULL);
        const auto refused_cap1 = res->acquire_page();
        EXPECT_FALSE(refused_cap1.ok());
        EXPECT_EQ(refused_cap1.status, WI_REFUSED_CAPACITY);
        EXPECT_EQ(res->in_use_pages(), 0U);
        EXPECT_EQ(res->free_pool_pages(), 4U);

        res->set_max_pages(0ULL);
        const auto refused_cap0 = res->acquire_page();
        EXPECT_FALSE(refused_cap0.ok());
        EXPECT_EQ(refused_cap0.status, WI_REFUSED_CAPACITY);
    }
    driver.expect_zero_leaks();
}

TEST(PhysicalPageReservoirTest, HandleSetBackwardShiftEraseStress) {
    // HandleSet backward-shift erase stress: insert 32+ handles, erase alternating/colliding
    // handles, verify contains/double-release rejection, and re-insert across multiple rounds.
    FakeVmmDriver driver;
    {
        constexpr size_t kInitialHandles = 32U;
        constexpr size_t kPeakHandles = 48U;
        auto res = create_reservoir_or_fail(driver, kPeakHandles + 1ULL);
        ASSERT_NE(res, nullptr);

        std::vector<VmmPhysHandle> handles;
        handles.reserve(kPeakHandles);
        std::unordered_set<VmmPhysHandle> active;
        active.reserve(kPeakHandles);

        for (size_t i = 0U; i < kInitialHandles; ++i) {
            const auto out = res->acquire_page();
            ASSERT_TRUE(out.ok());
            EXPECT_TRUE(active.insert(*out.value).second);
            handles.push_back(*out.value);
        }
        EXPECT_EQ(res->in_use_pages(), kInitialHandles);

        // Erase alternating (even) handles to trigger backward-shift across probe clusters.
        for (size_t i = 0U; i < kInitialHandles; i += 2U) {
            ASSERT_EQ(res->release_page(handles[i]), WI_OK);
            active.erase(handles[i]);
        }
        EXPECT_EQ(res->in_use_pages(), kInitialHandles / 2U);

        // Erased handles must fail double-release; unknown handles also rejected.
        for (size_t i = 0U; i < kInitialHandles; i += 2U) {
            EXPECT_EQ(res->release_page(handles[i]), WI_ERR_INVALID_ARG);
        }
        EXPECT_EQ(res->release_page(0xDEADBEEFULL), WI_ERR_INVALID_ARG);

        // Re-insert the 16 released handles + grow to 48 (triggers rehash + new clusters).
        for (size_t i = 0U; i < kPeakHandles - (kInitialHandles / 2U); ++i) {
            const auto out = res->acquire_page();
            ASSERT_TRUE(out.ok());
            EXPECT_TRUE(active.insert(*out.value).second);
        }
        EXPECT_EQ(res->in_use_pages(), kPeakHandles);
        EXPECT_EQ(active.size(), kPeakHandles);

        // Release in reverse order, interleaved with re-acquires, then drain completely.
        const std::vector<VmmPhysHandle> ordered(active.begin(), active.end());
        for (size_t i = ordered.size(); i-- > 0U;) {
            if ((i % 3U) != 0U) {
                ASSERT_EQ(res->release_page(ordered[i]), WI_OK);
                active.erase(ordered[i]);
                EXPECT_EQ(res->release_page(ordered[i]), WI_ERR_INVALID_ARG);
            }
        }
        const size_t freed_now = kPeakHandles - active.size();
        for (size_t i = 0U; i < freed_now; ++i) {
            const auto out = res->acquire_page();
            ASSERT_TRUE(out.ok());
            EXPECT_TRUE(active.insert(*out.value).second);
        }
        EXPECT_EQ(res->in_use_pages(), kPeakHandles);

        for (const VmmPhysHandle h : active) {
            ASSERT_EQ(res->release_page(h), WI_OK);
        }
        EXPECT_EQ(res->in_use_pages(), 0U);
        for (const VmmPhysHandle h : active) {
            EXPECT_EQ(res->release_page(h), WI_ERR_INVALID_ARG);
        }
    }
    driver.expect_zero_leaks();
}

// ============================================================================
// 4. StreamQuiescer
// ============================================================================

TEST(StreamQuiescerTest, RegistrationSyncFailureAbortAndNullOps) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());

    EXPECT_EQ(quiescer.registered_stream_count(), 0U);

    // Quiesce with 0 registered streams invokes fn without driver sync calls.
    bool ran = false;
    EXPECT_EQ(quiescer.quiesce_and_run([&ran]() {
        ran = true;
        return WI_OK;
    }),
              WI_OK);
    EXPECT_TRUE(ran);
    EXPECT_EQ(driver.sync_calls(), 0ULL);

    const VmmStreamHandle s1 = make_stream(0x10U);
    const VmmStreamHandle s2 = make_stream(0x20U);
    EXPECT_EQ(quiescer.register_stream(nullptr), WI_OK);
    EXPECT_EQ(quiescer.register_stream(s1), WI_OK);
    EXPECT_EQ(quiescer.register_stream(s2), WI_OK);
    EXPECT_EQ(quiescer.registered_stream_count(), 3U);

    // Reject duplicate registrations and unknown unregistrations.
    EXPECT_EQ(quiescer.register_stream(nullptr), WI_ERR_INVALID_ARG);
    EXPECT_EQ(quiescer.register_stream(s1), WI_ERR_INVALID_ARG);
    EXPECT_EQ(quiescer.unregister_stream(make_stream(0x99U)), WI_ERR_INVALID_ARG);
    EXPECT_EQ(quiescer.registered_stream_count(), 3U);

    EXPECT_EQ(quiescer.unregister_stream(s1), WI_OK);
    EXPECT_EQ(quiescer.unregister_stream(s1), WI_ERR_INVALID_ARG);
    EXPECT_EQ(quiescer.registered_stream_count(), 2U);

    // Quiesce syncs remaining streams (nullptr and s2) and runs fn.
    driver.clear_synced_streams();
    ran = false;
    EXPECT_EQ(quiescer.quiesce_and_run([&ran]() {
        ran = true;
        return WI_OK;
    }),
              WI_OK);
    EXPECT_TRUE(ran);
    const auto synced = driver.synced_streams();
    ASSERT_EQ(synced.size(), 2U);
    EXPECT_EQ(synced[0], nullptr);
    EXPECT_EQ(synced[1], s2);

    // Failure on stream_synchronize #2 aborts immediately without calling fn.
    driver.inject_fault(VmmOp::StreamSynchronize, 2ULL, WI_ERR_CUDA);
    ran = false;
    EXPECT_EQ(quiescer.quiesce_and_run([&ran]() {
        ran = true;
        return WI_OK;
    }),
              WI_ERR_CUDA);
    EXPECT_FALSE(ran);

    // Null ops stream_synchronize fails cleanly without running fn.
    StreamQuiescer bad_quiescer(VmmDriverOps{});
    EXPECT_EQ(bad_quiescer.register_stream(s1), WI_OK);
    ran = false;
    EXPECT_EQ(bad_quiescer.quiesce_and_run([&ran]() {
        ran = true;
        return WI_OK;
    }),
              WI_ERR_INTERNAL);
    EXPECT_FALSE(ran);
}

TEST(StreamQuiescerTest, ExecutionGuardAndQuiesceMutualExclusionDeterministic) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x42U)), WI_OK);

    // Default-constructed and moved ExecutionGuard ownership.
    {
        const StreamQuiescer::ExecutionGuard empty_guard;
        EXPECT_FALSE(empty_guard.owns_lock());

        auto g1 = quiescer.acquire_execution_guard();
        EXPECT_TRUE(g1.owns_lock());
        auto g2 = steal(g1);
        EXPECT_FALSE(g1.owns_lock());
        EXPECT_TRUE(g2.owns_lock());

        StreamQuiescer::ExecutionGuard g3;
        move_assign(g3, g2);
        EXPECT_FALSE(g2.owns_lock());
        EXPECT_TRUE(g3.owns_lock());
    }

    // Direction 1: Multiple shared ExecutionGuards coexist and block quiesce_and_run.
    {
        std::latch guards_held(2);
        std::latch release_guards(1);
        std::latch quiescer_started(1);
        std::atomic<bool> guards_released{false};
        std::atomic<bool> quiesce_entered{false};
        std::atomic<bool> saw_guards_released{false};

        std::jthread holder1([&quiescer, &guards_held, &release_guards]() {
            const auto g = quiescer.acquire_execution_guard();
            guards_held.count_down();
            release_guards.wait();
        });
        std::jthread holder2([&quiescer, &guards_held, &release_guards]() {
            const auto g = quiescer.acquire_execution_guard();
            guards_held.count_down();
            release_guards.wait();
        });

        // Both shared guards acquired concurrently without deadlocking each other.
        guards_held.wait();

        std::jthread quiesce_thread([&quiescer, &quiescer_started, &guards_released,
                                     &quiesce_entered, &saw_guards_released]() {
            quiescer_started.count_down();
            const wi_status_t st = quiescer.quiesce_and_run(
                [&guards_released, &quiesce_entered, &saw_guards_released]() {
                    saw_guards_released.store(guards_released.load());
                    quiesce_entered.store(true);
                    return WI_OK;
                });
            EXPECT_EQ(st, WI_OK);
        });

        quiescer_started.wait();
        EXPECT_FALSE(quiesce_entered.load());
        guards_released.store(true);
        release_guards.count_down();
        holder1.join();
        holder2.join();
        quiesce_thread.join();

        EXPECT_TRUE(quiesce_entered.load());
        EXPECT_TRUE(saw_guards_released.load());
    }

    // Direction 2: Active quiesce_and_run (unique_lock) blocks new ExecutionGuards until done.
    {
        std::latch in_quiesce(1);
        std::latch allow_quiesce_exit(1);
        std::latch launcher_started(1);
        std::atomic<bool> quiesce_finished{false};
        std::atomic<bool> guard_acquired{false};
        std::atomic<bool> saw_quiesce_finished{false};

        std::jthread quiesce_thread([&quiescer, &in_quiesce, &allow_quiesce_exit,
                                     &quiesce_finished]() {
            const wi_status_t st =
                quiescer.quiesce_and_run([&in_quiesce, &allow_quiesce_exit, &quiesce_finished]() {
                    in_quiesce.count_down();
                    allow_quiesce_exit.wait();
                    quiesce_finished.store(true);
                    return WI_OK;
                });
            EXPECT_EQ(st, WI_OK);
        });

        in_quiesce.wait();

        std::jthread launcher_thread([&quiescer, &launcher_started, &quiesce_finished,
                                      &guard_acquired, &saw_quiesce_finished]() {
            launcher_started.count_down();
            const auto guard = quiescer.acquire_execution_guard();
            EXPECT_TRUE(guard.owns_lock());
            saw_quiesce_finished.store(quiesce_finished.load());
            guard_acquired.store(true);
        });

        launcher_started.wait();
        EXPECT_FALSE(guard_acquired.load());
        allow_quiesce_exit.count_down();
        quiesce_thread.join();
        launcher_thread.join();

        EXPECT_TRUE(guard_acquired.load());
        EXPECT_TRUE(saw_quiesce_finished.load());
    }
}

// ============================================================================
// 5. VirtualArena transitions, fault injection, rollback, & poisoned state
// ============================================================================

TEST(VirtualArenaTest, CreationLayoutContiguousSetAccessAndInvalidConfigs) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    auto res = create_reservoir_or_fail(driver, 16ULL);
    ASSERT_NE(res, nullptr);

    // Invalid configurations rejected without leaking.
    {
        auto out = VirtualArena::create(*res, quiescer, VirtualArenaConfig{});
        EXPECT_FALSE(out.ok());
        EXPECT_EQ(out.status, WI_ERR_INVALID_ARG);

        out = VirtualArena::create(*res, quiescer, make_arena_cfg(kVmmPageBytes + 4096ULL, 1U));
        EXPECT_FALSE(out.ok());
        EXPECT_EQ(out.status, WI_ERR_INVALID_ARG);

        out = VirtualArena::create(*res, quiescer, make_arena_cfg(kVmmPageBytes, 0U));
        EXPECT_FALSE(out.ok());
        EXPECT_EQ(out.status, WI_ERR_INVALID_ARG);

        out = VirtualArena::create(
            *res, quiescer,
            make_arena_cfg(align_down_u64(std::numeric_limits<uint64_t>::max(), kVmmPageBytes),
                           2U));
        EXPECT_FALSE(out.ok());
        EXPECT_EQ(out.status, WI_ERR_INVALID_ARG);

        out = VirtualArena::create(*res, quiescer, make_arena_cfg(2ULL * kVmmPageBytes, 1U, {2U}));
        EXPECT_FALSE(out.ok());
        EXPECT_EQ(out.status, WI_ERR_INVALID_ARG);

        out = VirtualArena::create(*res, quiescer,
                                   make_arena_cfg(4ULL * kVmmPageBytes, 1U, {1U, 1U}));
        EXPECT_FALSE(out.ok());
        EXPECT_EQ(out.status, WI_ERR_INVALID_ARG);
    }

    // Valid arena with internal + trailing guard pages issues 1 contiguous mem_set_access(Read).
    {
        const uint64_t set_access_before = driver.set_access_calls();
        auto out =
            VirtualArena::create(*res, quiescer, make_arena_cfg(4ULL * kVmmPageBytes, 2U, {1U}));
        ASSERT_TRUE(out.ok());
        VirtualArena arena = std::move(*out.value);

        EXPECT_TRUE(arena.valid());
        EXPECT_TRUE(static_cast<bool>(arena));
        EXPECT_EQ(driver.last_reserve_alignment(), kVmmPageBytes);
        EXPECT_EQ(driver.set_access_calls(), set_access_before + 1ULL);
        EXPECT_EQ(arena.usable_pages(), 4U);
        EXPECT_EQ(arena.usable_bytes(), 4U * kVmmPageBytes);
        EXPECT_EQ(arena.trailing_guard_pages(), 2U);
        EXPECT_EQ(arena.total_pages(), 6U);
        EXPECT_EQ(arena.reserved_bytes(), 6U * kVmmPageBytes);
        EXPECT_EQ(arena.mapped_pages(), 0U);
        EXPECT_FALSE(arena.is_poisoned());
        EXPECT_EQ(arena.poison_status(), WI_OK);

        EXPECT_FALSE(arena.is_guard_page(0U));
        EXPECT_TRUE(arena.is_guard_page(1U));
        EXPECT_FALSE(arena.is_guard_page(2U));
        EXPECT_FALSE(arena.is_guard_page(3U));
        EXPECT_TRUE(arena.is_guard_page(4U));
        EXPECT_TRUE(arena.is_guard_page(5U));
        EXPECT_FALSE(arena.is_guard_page(6U));

        for (size_t i = 0U; i < arena.total_pages(); ++i) {
            const VmmDevicePtr expected_va = arena.base_va() + (i * kVmmPageBytes);
            EXPECT_EQ(arena.page_va(i), expected_va);
            const auto checked = arena.checked_page_va(i);
            ASSERT_TRUE(checked.ok());
            EXPECT_EQ(*checked.value, expected_va);
            EXPECT_FALSE(arena.is_page_mapped(i));
            EXPECT_EQ(driver.mapping_handle(expected_va), res->zero_page_handle());
            EXPECT_EQ(driver.mapping_prot(expected_va), VmmAccessProt::Read);
        }
        EXPECT_EQ(arena.page_va(6U), 0ULL);
        EXPECT_EQ(arena.page_handle(6U), 0ULL);
        EXPECT_FALSE(arena.checked_page_va(6U).ok());
    }

    res.reset();
    driver.expect_zero_leaks();
}

TEST(VirtualArenaTest, CreationFaultInjectionZeroLeaks) {
    struct CreateFault {
        VmmOp op;
        uint64_t call_num;
        const char* label;
    };

    const std::array<CreateFault, 4U> faults = {{
        {VmmOp::MemAddressReserve, 1ULL, "reserve"},
        {VmmOp::MemMap, 1ULL, "map_slot_0"},
        {VmmOp::MemMap, 3ULL, "map_slot_2"},
        {VmmOp::MemSetAccess, 1ULL, "set_access"},
    }};

    for (const CreateFault& f : faults) {
        FakeVmmDriver driver;
        StreamQuiescer quiescer(driver.make_ops());
        {
            auto res = create_reservoir_or_fail(driver, 8ULL);
            ASSERT_NE(res, nullptr);
            driver.inject_fault(f.op, f.call_num, WI_ERR_CUDA);
            auto out = VirtualArena::create(*res, quiescer, make_arena_cfg(4ULL * kVmmPageBytes));
            EXPECT_FALSE(out.ok()) << f.label;
            EXPECT_EQ(out.status, WI_ERR_CUDA) << f.label;
            EXPECT_EQ(driver.live_reservation_count(), 0U) << f.label;
            EXPECT_EQ(driver.active_mapping_count(), 0U) << f.label;
        }
        driver.expect_zero_leaks();
    }
}

TEST(VirtualArenaTest, HappyPathTransitionsOrder) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x1U)), WI_OK);
    {
        auto res = create_reservoir_or_fail(driver, 16ULL);
        ASSERT_NE(res, nullptr);
        ASSERT_EQ(res->reserve_pages(4U), WI_OK);

        auto out = VirtualArena::create(*res, quiescer, make_arena_cfg(4ULL * kVmmPageBytes));
        ASSERT_TRUE(out.ok());
        VirtualArena arena = std::move(*out.value);

        const std::vector<std::string> exact_transition = {"StreamSync", "Unmap", "Map",
                                                           "SetAccess"};

        // Zero -> RW.
        driver.clear_events();
        ASSERT_EQ(arena.map_page(0U), WI_OK);
        EXPECT_EQ(driver.events(), exact_transition);
        EXPECT_TRUE(arena.is_page_mapped(0U));
        EXPECT_EQ(arena.mapped_pages(), 1U);
        const VmmPhysHandle handle_a = arena.page_handle(0U);
        EXPECT_NE(handle_a, 0ULL);
        EXPECT_NE(handle_a, res->zero_page_handle());
        EXPECT_EQ(driver.mapping_handle(arena.page_va(0U)), handle_a);
        EXPECT_EQ(driver.mapping_prot(arena.page_va(0U)), VmmAccessProt::ReadWrite);

        // RW_A -> RW_B (acquires B before releasing A so handle_B != handle_A).
        driver.clear_events();
        ASSERT_EQ(arena.replace_page(0U), WI_OK);
        EXPECT_EQ(driver.events(), exact_transition);
        const VmmPhysHandle handle_b = arena.page_handle(0U);
        EXPECT_NE(handle_b, 0ULL);
        EXPECT_NE(handle_b, res->zero_page_handle());
        EXPECT_NE(handle_b, handle_a);
        EXPECT_EQ(driver.mapping_handle(arena.page_va(0U)), handle_b);
        EXPECT_EQ(driver.mapping_prot(arena.page_va(0U)), VmmAccessProt::ReadWrite);
        EXPECT_EQ(res->in_use_pages(), 1U);

        // RW -> Zero.
        driver.clear_events();
        ASSERT_EQ(arena.unmap_page(0U), WI_OK);
        EXPECT_EQ(driver.events(), exact_transition);
        EXPECT_FALSE(arena.is_page_mapped(0U));
        EXPECT_EQ(arena.mapped_pages(), 0U);
        EXPECT_EQ(driver.mapping_handle(arena.page_va(0U)), res->zero_page_handle());
        EXPECT_EQ(driver.mapping_prot(arena.page_va(0U)), VmmAccessProt::Read);

        // Batched map_range and unsorted map_pages under single quiesce each.
        const uint64_t sync_before = driver.sync_calls();
        ASSERT_EQ(arena.map_range(1U, 2U), WI_OK);
        EXPECT_EQ(driver.sync_calls(), sync_before + 1ULL);
        EXPECT_EQ(arena.mapped_pages(), 2U);
        EXPECT_TRUE(arena.is_page_mapped(1U));
        EXPECT_TRUE(arena.is_page_mapped(2U));

        const std::array<size_t, 2U> sparse = {3U, 0U};
        ASSERT_EQ(arena.map_pages(sparse), WI_OK);
        EXPECT_EQ(driver.sync_calls(), sync_before + 2ULL);
        EXPECT_EQ(arena.mapped_pages(), 4U);

        ASSERT_EQ(arena.unmap_pages(sparse), WI_OK);
        EXPECT_EQ(arena.mapped_pages(), 2U);
        ASSERT_EQ(arena.unmap_range(1U, 2U), WI_OK);
        EXPECT_EQ(arena.mapped_pages(), 0U);
    }
    driver.expect_zero_leaks();
}

TEST(VirtualArenaTest, RecoverableMapFaultRollback) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x2U)), WI_OK);
    {
        auto res = create_reservoir_or_fail(driver, 16ULL);
        ASSERT_NE(res, nullptr);
        auto out = VirtualArena::create(*res, quiescer, make_arena_cfg(4ULL * kVmmPageBytes));
        ASSERT_TRUE(out.ok());
        VirtualArena arena = std::move(*out.value);

        // Multi-page MemCreate fault on 3rd page returns first 2 pages to LIFO without quiesce.
        driver.inject_fault(VmmOp::MemCreate, 3ULL, WI_ERR_OUT_OF_MEMORY);
        const uint64_t sync_before = driver.sync_calls();
        const std::array<size_t, 3U> batch = {0U, 1U, 2U};
        EXPECT_EQ(arena.map_pages(batch), WI_ERR_OUT_OF_MEMORY);
        EXPECT_EQ(driver.sync_calls(), sync_before);
        EXPECT_FALSE(arena.is_poisoned());
        EXPECT_EQ(arena.mapped_pages(), 0U);
        EXPECT_EQ(res->in_use_pages(), 0U);
        EXPECT_EQ(res->free_pool_pages(), 2U);

        // StreamSynchronize fault during map_pages and map_range releases all acquired handles.
        driver.inject_fault(VmmOp::StreamSynchronize, 1ULL, WI_ERR_CUDA);
        EXPECT_EQ(arena.map_pages(batch), WI_ERR_CUDA);
        EXPECT_FALSE(arena.is_poisoned());
        EXPECT_EQ(arena.mapped_pages(), 0U);
        EXPECT_EQ(res->in_use_pages(), 0U);

        driver.inject_fault(VmmOp::StreamSynchronize, 1ULL, WI_ERR_CUDA);
        EXPECT_EQ(arena.map_range(0U, 3U), WI_ERR_CUDA);
        EXPECT_FALSE(arena.is_poisoned());
        EXPECT_EQ(arena.mapped_pages(), 0U);
        EXPECT_EQ(res->in_use_pages(), 0U);

        // MemUnmap fault during map_page keeps ZeroPageRead, not poisoned.
        driver.inject_fault(VmmOp::MemUnmap, 1ULL, WI_ERR_CUDA);
        EXPECT_EQ(arena.map_page(0U), WI_ERR_CUDA);
        EXPECT_FALSE(arena.is_poisoned());
        EXPECT_FALSE(arena.is_page_mapped(0U));
        EXPECT_EQ(res->in_use_pages(), 0U);
        EXPECT_EQ(driver.mapping_handle(arena.page_va(0U)), res->zero_page_handle());
        EXPECT_EQ(driver.mapping_prot(arena.page_va(0U)), VmmAccessProt::Read);

        // MemMap fault during map_pages rolls back slot 0 and returns all handles.
        driver.inject_fault(VmmOp::MemMap, 1ULL, WI_ERR_CUDA);
        EXPECT_EQ(arena.map_pages(batch), WI_ERR_CUDA);
        EXPECT_FALSE(arena.is_poisoned());
        EXPECT_EQ(arena.mapped_pages(), 0U);
        EXPECT_EQ(res->in_use_pages(), 0U);
        for (const size_t idx : batch) {
            EXPECT_FALSE(arena.is_page_mapped(idx));
            EXPECT_EQ(driver.mapping_handle(arena.page_va(idx)), res->zero_page_handle());
            EXPECT_EQ(driver.mapping_prot(arena.page_va(idx)), VmmAccessProt::Read);
        }

        // MemSetAccess fault during map_page rolls back to ZeroPageRead.
        driver.inject_fault(VmmOp::MemSetAccess, 1ULL, WI_ERR_CUDA);
        EXPECT_EQ(arena.map_page(1U), WI_ERR_CUDA);
        EXPECT_FALSE(arena.is_poisoned());
        EXPECT_FALSE(arena.is_page_mapped(1U));
        EXPECT_EQ(res->in_use_pages(), 0U);
        EXPECT_EQ(driver.mapping_handle(arena.page_va(1U)), res->zero_page_handle());
        EXPECT_EQ(driver.mapping_prot(arena.page_va(1U)), VmmAccessProt::Read);

        // Mid-batch MemMap fault on 2nd page rolls back prefix cleanly in both map_pages &
        // map_range.
        driver.inject_fault(VmmOp::MemMap, 2ULL, WI_ERR_CUDA);
        EXPECT_EQ(arena.map_pages(batch), WI_ERR_CUDA);
        EXPECT_FALSE(arena.is_poisoned());
        EXPECT_EQ(arena.mapped_pages(), 0U);
        EXPECT_EQ(res->in_use_pages(), 0U);

        driver.inject_fault(VmmOp::MemMap, 2ULL, WI_ERR_CUDA);
        EXPECT_EQ(arena.map_range(0U, 3U), WI_ERR_CUDA);
        EXPECT_FALSE(arena.is_poisoned());
        EXPECT_EQ(arena.mapped_pages(), 0U);
        EXPECT_EQ(res->in_use_pages(), 0U);
        for (const size_t idx : batch) {
            EXPECT_FALSE(arena.is_page_mapped(idx));
            EXPECT_EQ(driver.mapping_handle(arena.page_va(idx)), res->zero_page_handle());
            EXPECT_EQ(driver.mapping_prot(arena.page_va(idx)), VmmAccessProt::Read);
        }
    }
    driver.expect_zero_leaks();
}

TEST(VirtualArenaTest, TerminalPoisonedRollbackPaths) {
    enum class RollbackFailKind : uint8_t {
        MapThenRollbackMapZero,
        MapThenRollbackSetAccessRead,
        SetAccessThenRollbackUnmap,
        SetAccessThenRollbackMapZero,
        SetAccessThenRollbackSetAccessRead,
    };

    for (const RollbackFailKind kind :
         std::array<RollbackFailKind, 5U>{RollbackFailKind::MapThenRollbackMapZero,
                                          RollbackFailKind::MapThenRollbackSetAccessRead,
                                          RollbackFailKind::SetAccessThenRollbackUnmap,
                                          RollbackFailKind::SetAccessThenRollbackMapZero,
                                          RollbackFailKind::SetAccessThenRollbackSetAccessRead}) {
        FakeVmmDriver driver;
        StreamQuiescer quiescer(driver.make_ops());
        {
            auto res = create_reservoir_or_fail(driver, 8ULL);
            ASSERT_NE(res, nullptr);
            auto out = VirtualArena::create(*res, quiescer, make_arena_cfg(2ULL * kVmmPageBytes));
            ASSERT_TRUE(out.ok());
            VirtualArena arena = std::move(*out.value);

            switch (kind) {
            case RollbackFailKind::MapThenRollbackMapZero:
                driver.inject_fault(VmmOp::MemMap, 1ULL, WI_ERR_CUDA);
                driver.inject_fault(VmmOp::MemMap, 2ULL, WI_ERR_INTERNAL);
                break;
            case RollbackFailKind::MapThenRollbackSetAccessRead:
                driver.inject_fault(VmmOp::MemMap, 1ULL, WI_ERR_CUDA);
                driver.inject_fault(VmmOp::MemSetAccess, 1ULL, WI_ERR_INTERNAL);
                break;
            case RollbackFailKind::SetAccessThenRollbackUnmap:
                driver.inject_fault(VmmOp::MemSetAccess, 1ULL, WI_ERR_CUDA);
                driver.inject_fault(VmmOp::MemUnmap, 2ULL, WI_ERR_INTERNAL);
                break;
            case RollbackFailKind::SetAccessThenRollbackMapZero:
                driver.inject_fault(VmmOp::MemSetAccess, 1ULL, WI_ERR_CUDA);
                driver.inject_fault(VmmOp::MemMap, 2ULL, WI_ERR_INTERNAL);
                break;
            case RollbackFailKind::SetAccessThenRollbackSetAccessRead:
                driver.inject_fault(VmmOp::MemSetAccess, 1ULL, WI_ERR_CUDA);
                driver.inject_fault(VmmOp::MemSetAccess, 2ULL, WI_ERR_INTERNAL);
                break;
            }

            EXPECT_EQ(arena.map_page(0U), WI_ERR_CUDA);
            EXPECT_TRUE(arena.is_poisoned());
            EXPECT_EQ(arena.poison_status(), WI_ERR_CUDA);

            // Poisoned arena must reject all subsequent operations with the original error.
            const uint64_t unmaps_before = driver.unmap_calls();
            EXPECT_EQ(arena.map_page(1U), WI_ERR_CUDA);
            EXPECT_EQ(arena.unmap_page(0U), WI_ERR_CUDA);
            EXPECT_EQ(arena.replace_page(0U), WI_ERR_CUDA);
            EXPECT_EQ(arena.map_range(0U, 1U), WI_ERR_CUDA);
            EXPECT_EQ(arena.unmap_range(0U, 1U), WI_ERR_CUDA);
            EXPECT_EQ(driver.unmap_calls(), unmaps_before);
        }
        driver.expect_zero_leaks();
    }
}

TEST(VirtualArenaTest, MultiPagePrefixRollbackPreservesOriginalError) {
    // Regression (Major #4): page 0 maps OK, page 1 fails with WI_ERR_CUDA, page 0 prefix rollback
    // fails with a distinct error (WI_ERR_OUT_OF_MEMORY) -> map_pages/map_range MUST return
    // WI_ERR_CUDA AND record poison_status() == WI_ERR_CUDA (never overwriting with OOM).
    enum class PrefixRollbackStep : uint8_t {
        RollbackUnmap,
        RollbackMapZero,
        RollbackSetAccessRead,
    };

    for (const bool use_range : std::array<bool, 2U>{false, true}) {
        for (const PrefixRollbackStep step : std::array<PrefixRollbackStep, 3U>{
                 PrefixRollbackStep::RollbackUnmap, PrefixRollbackStep::RollbackMapZero,
                 PrefixRollbackStep::RollbackSetAccessRead}) {
            FakeVmmDriver driver;
            StreamQuiescer quiescer(driver.make_ops());
            {
                auto res = create_reservoir_or_fail(driver, 8ULL);
                ASSERT_NE(res, nullptr);
                auto out =
                    VirtualArena::create(*res, quiescer, make_arena_cfg(3ULL * kVmmPageBytes));
                ASSERT_TRUE(out.ok());
                VirtualArena arena = std::move(*out.value);

                // Page 0 maps OK (MemMap #1); page 1 fails (MemMap #2) with WI_ERR_CUDA and rolls
                // back slot 1 cleanly (MemMap #3, MemSetAccess #2). Then page 0 prefix rollback
                // fails with distinct WI_ERR_OUT_OF_MEMORY.
                driver.inject_fault(VmmOp::MemMap, 2ULL, WI_ERR_CUDA);
                switch (step) {
                case PrefixRollbackStep::RollbackUnmap:
                    driver.inject_fault(VmmOp::MemUnmap, 3ULL, WI_ERR_OUT_OF_MEMORY);
                    break;
                case PrefixRollbackStep::RollbackMapZero:
                    driver.inject_fault(VmmOp::MemMap, 4ULL, WI_ERR_OUT_OF_MEMORY);
                    break;
                case PrefixRollbackStep::RollbackSetAccessRead:
                    driver.inject_fault(VmmOp::MemSetAccess, 3ULL, WI_ERR_OUT_OF_MEMORY);
                    break;
                }

                const std::array<size_t, 3U> batch = {0U, 1U, 2U};
                const wi_status_t st = use_range ? arena.map_range(0U, 3U) : arena.map_pages(batch);
                EXPECT_EQ(st, WI_ERR_CUDA);
                EXPECT_TRUE(arena.is_poisoned());
                EXPECT_EQ(arena.poison_status(), WI_ERR_CUDA);
            }
            driver.expect_zero_leaks();
        }
    }
}

TEST(VirtualArenaTest, InvalidDriverBaseVaUnsortedDuplicatesAndResetSyncFault) {
    // Driver returning base_va == 0, misaligned base_va, or overflowing base_va -> WI_ERR_INTERNAL
    // with zero leaks.
    const std::array<VmmDevicePtr, 3U> bad_vas = {
        0ULL,
        0x1000001000ULL,
        align_down_u64(std::numeric_limits<uint64_t>::max(), kVmmPageBytes),
    };
    for (const VmmDevicePtr bad_va : bad_vas) {
        FakeVmmDriver driver;
        StreamQuiescer quiescer(driver.make_ops());
        {
            auto res = create_reservoir_or_fail(driver, 8ULL);
            ASSERT_NE(res, nullptr);
            driver.override_next_reserve_va(bad_va);
            const auto out =
                VirtualArena::create(*res, quiescer, make_arena_cfg(2ULL * kVmmPageBytes));
            EXPECT_FALSE(out.ok()) << "bad_va=" << bad_va;
            EXPECT_EQ(out.status, WI_ERR_INTERNAL) << "bad_va=" << bad_va;
        }
        driver.expect_zero_leaks();
    }

    // Unsorted valid indices + unsorted non-adjacent duplicate indices + reset() fallback when
    // stream_synchronize faults during teardown.
    {
        FakeVmmDriver driver;
        StreamQuiescer quiescer(driver.make_ops());
        ASSERT_EQ(quiescer.register_stream(make_stream(0x88U)), WI_OK);
        {
            auto res = create_reservoir_or_fail(driver, 8ULL);
            ASSERT_NE(res, nullptr);
            auto out = VirtualArena::create(*res, quiescer, make_arena_cfg(4ULL * kVmmPageBytes));
            ASSERT_TRUE(out.ok());
            VirtualArena arena = std::move(*out.value);

            // Unsorted non-adjacent duplicates rejected cleanly.
            const std::array<size_t, 3U> unsorted_dup = {2U, 0U, 2U};
            EXPECT_EQ(arena.map_pages(unsorted_dup), WI_ERR_INVALID_ARG);
            EXPECT_EQ(arena.mapped_pages(), 0U);

            // Unsorted valid batch succeeds and unmaps in unsorted order cleanly.
            const std::array<size_t, 4U> unsorted_valid = {3U, 0U, 2U, 1U};
            ASSERT_EQ(arena.map_pages(unsorted_valid), WI_OK);
            EXPECT_EQ(arena.mapped_pages(), 4U);
            EXPECT_EQ(arena.unmap_pages(unsorted_dup), WI_ERR_INVALID_ARG);
            EXPECT_EQ(arena.mapped_pages(), 4U);
            const std::array<size_t, 4U> unsorted_unmap = {2U, 0U, 3U, 1U};
            ASSERT_EQ(arena.unmap_pages(unsorted_unmap), WI_OK);
            EXPECT_EQ(arena.mapped_pages(), 0U);

            // reset() when stream_synchronize faults during teardown must still unmap & free all.
            ASSERT_EQ(arena.map_page(1U), WI_OK);
            driver.inject_fault(VmmOp::StreamSynchronize, 1ULL, WI_ERR_CUDA);
            arena.reset();
            EXPECT_FALSE(arena.valid());
            EXPECT_EQ(res->in_use_pages(), 0U);
            EXPECT_EQ(driver.live_reservation_count(), 0U);
            EXPECT_EQ(driver.active_mapping_count(), 0U);
        }
        driver.expect_zero_leaks();
    }
}

TEST(VirtualArenaTest, UnmapAndReplaceFaultInjectionAndPoisonedTeardown) {
    // Unmap faults: StreamSync & MemUnmap keep PhysicalRw; MemMap & MemSetAccess poison.
    {
        FakeVmmDriver driver;
        StreamQuiescer quiescer(driver.make_ops());
        ASSERT_EQ(quiescer.register_stream(make_stream(0x3U)), WI_OK);
        {
            auto res = create_reservoir_or_fail(driver, 8ULL);
            ASSERT_NE(res, nullptr);
            auto out = VirtualArena::create(*res, quiescer, make_arena_cfg(2ULL * kVmmPageBytes));
            ASSERT_TRUE(out.ok());
            VirtualArena arena = std::move(*out.value);
            ASSERT_EQ(arena.map_page(0U), WI_OK);
            const VmmPhysHandle h0 = arena.page_handle(0U);

            driver.inject_fault(VmmOp::StreamSynchronize, 1ULL, WI_ERR_CUDA);
            EXPECT_EQ(arena.unmap_page(0U), WI_ERR_CUDA);
            EXPECT_FALSE(arena.is_poisoned());
            EXPECT_TRUE(arena.is_page_mapped(0U));
            EXPECT_EQ(arena.page_handle(0U), h0);

            driver.inject_fault(VmmOp::MemUnmap, 1ULL, WI_ERR_CUDA);
            EXPECT_EQ(arena.unmap_page(0U), WI_ERR_CUDA);
            EXPECT_FALSE(arena.is_poisoned());
            EXPECT_TRUE(arena.is_page_mapped(0U));
            EXPECT_EQ(arena.page_handle(0U), h0);
            EXPECT_EQ(res->in_use_pages(), 1U);

            // Fault on MemMap(Zero) during unmap_page poisons arena and returns physical handle.
            driver.inject_fault(VmmOp::MemMap, 1ULL, WI_ERR_INTERNAL);
            EXPECT_EQ(arena.unmap_page(0U), WI_ERR_INTERNAL);
            EXPECT_TRUE(arena.is_poisoned());
            EXPECT_EQ(arena.poison_status(), WI_ERR_INTERNAL);
            EXPECT_EQ(res->in_use_pages(), 0U);
        }
        driver.expect_zero_leaks();
    }

    // Unmap fault on MemSetAccess(Read) -> terminal poisoned, teardown zero leaks.
    {
        FakeVmmDriver driver;
        StreamQuiescer quiescer(driver.make_ops());
        {
            auto res = create_reservoir_or_fail(driver, 8ULL);
            ASSERT_NE(res, nullptr);
            auto out = VirtualArena::create(*res, quiescer, make_arena_cfg(2ULL * kVmmPageBytes));
            ASSERT_TRUE(out.ok());
            VirtualArena arena = std::move(*out.value);
            ASSERT_EQ(arena.map_page(0U), WI_OK);

            driver.inject_fault(VmmOp::MemSetAccess, 1ULL, WI_ERR_CUDA);
            EXPECT_EQ(arena.unmap_page(0U), WI_ERR_CUDA);
            EXPECT_TRUE(arena.is_poisoned());
            EXPECT_EQ(arena.poison_status(), WI_ERR_CUDA);
            EXPECT_EQ(res->in_use_pages(), 0U);
        }
        driver.expect_zero_leaks();
    }

    // replace_page faults at every step: Create, Sync, Unmap, Map, SetAccess, and rollback fail.
    {
        FakeVmmDriver driver;
        StreamQuiescer quiescer(driver.make_ops());
        ASSERT_EQ(quiescer.register_stream(make_stream(0x4U)), WI_OK);
        {
            auto res = create_reservoir_or_fail(driver, 8ULL);
            ASSERT_NE(res, nullptr);
            auto out = VirtualArena::create(*res, quiescer, make_arena_cfg(2ULL * kVmmPageBytes));
            ASSERT_TRUE(out.ok());
            VirtualArena arena = std::move(*out.value);
            ASSERT_EQ(arena.map_page(0U), WI_OK);
            const VmmPhysHandle h0 = arena.page_handle(0U);

            // MemCreate fails (free pool is empty).
            driver.inject_fault(VmmOp::MemCreate, 1ULL, WI_ERR_OUT_OF_MEMORY);
            EXPECT_EQ(arena.replace_page(0U), WI_ERR_OUT_OF_MEMORY);
            EXPECT_FALSE(arena.is_poisoned());
            EXPECT_EQ(arena.page_handle(0U), h0);

            // StreamSynchronize fails -> keeps h0, returns acquired B to pool.
            driver.inject_fault(VmmOp::StreamSynchronize, 1ULL, WI_ERR_CUDA);
            EXPECT_EQ(arena.replace_page(0U), WI_ERR_CUDA);
            EXPECT_FALSE(arena.is_poisoned());
            EXPECT_EQ(arena.page_handle(0U), h0);
            EXPECT_EQ(res->in_use_pages(), 1U);

            // MemUnmap fails -> keeps h0, returns B to pool.
            driver.inject_fault(VmmOp::MemUnmap, 1ULL, WI_ERR_CUDA);
            EXPECT_EQ(arena.replace_page(0U), WI_ERR_CUDA);
            EXPECT_FALSE(arena.is_poisoned());
            EXPECT_EQ(arena.page_handle(0U), h0);
            EXPECT_EQ(res->in_use_pages(), 1U);

            // MemMap(B) fails -> rolls back to ZeroPageRead, both A and B returned to pool.
            driver.inject_fault(VmmOp::MemMap, 1ULL, WI_ERR_CUDA);
            EXPECT_EQ(arena.replace_page(0U), WI_ERR_CUDA);
            EXPECT_FALSE(arena.is_poisoned());
            EXPECT_FALSE(arena.is_page_mapped(0U));
            EXPECT_EQ(arena.mapped_pages(), 0U);
            EXPECT_EQ(res->in_use_pages(), 0U);
            EXPECT_EQ(driver.mapping_handle(arena.page_va(0U)), res->zero_page_handle());
            EXPECT_EQ(driver.mapping_prot(arena.page_va(0U)), VmmAccessProt::Read);

            // Re-map and fail MemSetAccess(RW) -> rolls back to ZeroPageRead cleanly.
            ASSERT_EQ(arena.map_page(0U), WI_OK);
            driver.inject_fault(VmmOp::MemSetAccess, 1ULL, WI_ERR_CUDA);
            EXPECT_EQ(arena.replace_page(0U), WI_ERR_CUDA);
            EXPECT_FALSE(arena.is_poisoned());
            EXPECT_FALSE(arena.is_page_mapped(0U));
            EXPECT_EQ(res->in_use_pages(), 0U);

            // Re-map and fail both MemMap(B) and rollback MemMap(Zero) -> terminal poisoned.
            ASSERT_EQ(arena.map_page(0U), WI_OK);
            driver.inject_fault(VmmOp::MemMap, 1ULL, WI_ERR_CUDA);
            driver.inject_fault(VmmOp::MemMap, 2ULL, WI_ERR_INTERNAL);
            EXPECT_EQ(arena.replace_page(0U), WI_ERR_CUDA);
            EXPECT_TRUE(arena.is_poisoned());
            EXPECT_EQ(arena.poison_status(), WI_ERR_CUDA);
        }
        driver.expect_zero_leaks();
    }
}

TEST(VirtualArenaTest, NegativeControlsAndMoveSemantics) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    {
        auto res = create_reservoir_or_fail(driver, 16ULL);
        ASSERT_NE(res, nullptr);
        auto out = VirtualArena::create(*res, quiescer,
                                        VirtualArenaConfig{.virtual_bytes = 4ULL * kVmmPageBytes,
                                                           .trailing_guard_pages = 1U,
                                                           .internal_guard_pages = {2U}});
        ASSERT_TRUE(out.ok());
        VirtualArena arena = std::move(*out.value);

        // Guard pages (internal 2, trailing 4) and out-of-range page (5) rejected.
        EXPECT_EQ(arena.map_page(2U), WI_ERR_INVALID_ARG);
        EXPECT_EQ(arena.map_page(4U), WI_ERR_INVALID_ARG);
        EXPECT_EQ(arena.map_page(5U), WI_ERR_INVALID_ARG);
        EXPECT_EQ(arena.unmap_page(2U), WI_ERR_INVALID_ARG);
        EXPECT_EQ(arena.unmap_page(4U), WI_ERR_INVALID_ARG);
        EXPECT_EQ(arena.unmap_page(5U), WI_ERR_INVALID_ARG);
        EXPECT_EQ(arena.replace_page(0U), WI_ERR_INVALID_ARG);
        EXPECT_EQ(arena.replace_page(2U), WI_ERR_INVALID_ARG);
        EXPECT_EQ(arena.replace_page(5U), WI_ERR_INVALID_ARG);

        // Ranges crossing guard or overflowing rejected.
        EXPECT_EQ(arena.map_range(1U, 2U), WI_ERR_INVALID_ARG);
        EXPECT_EQ(arena.map_range(3U, 2U), WI_ERR_INVALID_ARG);
        EXPECT_EQ(arena.map_range(std::numeric_limits<size_t>::max(), 2U), WI_ERR_INVALID_ARG);
        EXPECT_EQ(arena.unmap_range(std::numeric_limits<size_t>::max(), 2U), WI_ERR_INVALID_ARG);

        // Empty batch/range is a valid no-op.
        EXPECT_EQ(arena.map_pages({}), WI_OK);
        EXPECT_EQ(arena.unmap_pages({}), WI_OK);
        EXPECT_EQ(arena.map_range(0U, 0U), WI_OK);
        EXPECT_EQ(arena.unmap_range(0U, 0U), WI_OK);

        // Duplicate indices in batch rejected.
        const std::array<size_t, 2U> dup = {0U, 0U};
        EXPECT_EQ(arena.map_pages(dup), WI_ERR_INVALID_ARG);

        // Map already-mapped and double-unmap rejected.
        ASSERT_EQ(arena.map_page(0U), WI_OK);
        EXPECT_EQ(arena.map_page(0U), WI_ERR_INVALID_ARG);
        EXPECT_EQ(arena.unmap_pages(dup), WI_ERR_INVALID_ARG);
        ASSERT_EQ(arena.unmap_page(0U), WI_OK);
        EXPECT_EQ(arena.unmap_page(0U), WI_ERR_INVALID_ARG);

        // Move constructor and move assignment (including overwriting a live arena).
        ASSERT_EQ(arena.map_page(1U), WI_OK);
        const VmmDevicePtr orig_va = arena.base_va();
        VirtualArena moved_ctor(steal(arena));
        EXPECT_FALSE(arena.valid());
        EXPECT_EQ(arena.base_va(), 0ULL);
        EXPECT_EQ(arena.map_page(0U), WI_ERR_INVALID_ARG);
        EXPECT_EQ(arena.unmap_page(0U), WI_ERR_INVALID_ARG);
        EXPECT_EQ(arena.replace_page(0U), WI_ERR_INVALID_ARG);
        EXPECT_TRUE(moved_ctor.valid());
        EXPECT_EQ(moved_ctor.base_va(), orig_va);
        EXPECT_EQ(moved_ctor.mapped_pages(), 1U);

        auto out2 = VirtualArena::create(*res, quiescer, make_arena_cfg(2ULL * kVmmPageBytes));
        ASSERT_TRUE(out2.ok());
        VirtualArena target = std::move(*out2.value);
        ASSERT_EQ(target.map_page(0U), WI_OK);
        EXPECT_EQ(res->in_use_pages(), 2U);

        move_assign(target, moved_ctor);
        EXPECT_FALSE(moved_ctor.valid());
        EXPECT_TRUE(target.valid());
        EXPECT_EQ(target.base_va(), orig_va);
        EXPECT_EQ(target.mapped_pages(), 1U);
        EXPECT_EQ(res->in_use_pages(), 1U);
    }
    driver.expect_zero_leaks();
}

// ============================================================================
// 6. KvArena / KvPageTable parameterized over {16 KiB, 32 KiB, 64 KiB}
// ============================================================================

class KvArenaParamTest : public ::testing::TestWithParam<uint32_t> {};

TEST_P(KvArenaParamTest, AntiPinningPackingHotPathSeparationAndRefCount) {
    const uint32_t sub_block_bytes = GetParam();
    const uint32_t expected_bpp = static_cast<uint32_t>(kVmmPageBytes / sub_block_bytes);

    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x10U)), WI_OK);
    {
        auto res = create_reservoir_or_fail(driver, 16ULL);
        ASSERT_NE(res, nullptr);

        auto out =
            KvArena::create(*res, quiescer, make_kv_cfg(4ULL * kVmmPageBytes, sub_block_bytes));
        ASSERT_TRUE(out.ok());
        KvArena kv = std::move(*out.value);

        EXPECT_TRUE(kv.valid());
        EXPECT_EQ(kv.sub_block_bytes(), sub_block_bytes);
        EXPECT_EQ(kv.blocks_per_page(), expected_bpp);
        EXPECT_EQ(kv.total_virtual_pages(), 4U);
        EXPECT_EQ(kv.total_blocks(), 4U * expected_bpp);
        EXPECT_EQ(kv.guard_block_id(), 4U * expected_bpp);
        EXPECT_EQ(kv.guard_page_va(), kv.base_va() + (4ULL * kVmmPageBytes));

        const auto guard_va = kv.block_va(kv.guard_block_id());
        ASSERT_TRUE(guard_va.ok());
        EXPECT_EQ(*guard_va.value, kv.guard_page_va());
        EXPECT_FALSE(kv.block_va(kv.guard_block_id() + 1U).ok());

        // Fill page 0, page 1, and 1 block in page 2.
        std::vector<uint32_t> allocated;
        allocated.reserve((2U * expected_bpp) + 1U);
        for (uint32_t i = 0U; i < (2U * expected_bpp) + 1U; ++i) {
            auto blk = kv.acquire_block();
            ASSERT_TRUE(blk.ok()) << "i=" << i;
            const auto va = kv.block_va(*blk.value);
            ASSERT_TRUE(va.ok());
            const uint64_t expected_va =
                kv.base_va() + (static_cast<uint64_t>(*blk.value) * sub_block_bytes);
            EXPECT_EQ(*va.value, expected_va);
            allocated.push_back(*blk.value);
        }
        EXPECT_EQ(kv.mapped_pages(), 3U);
        EXPECT_EQ(kv.page_live_blocks(0U), expected_bpp);
        EXPECT_EQ(kv.page_live_blocks(1U), expected_bpp);
        EXPECT_EQ(kv.page_live_blocks(2U), 1U);

        // Hot-path separation: retain/release/acquire on mapped pages never unmap or quiesce.
        const uint64_t unmaps_before = driver.unmap_calls();
        const uint64_t syncs_before = driver.sync_calls();

        // Prefix Cache ref_count transitions on block 0.
        const uint32_t b0 = allocated[0];
        EXPECT_EQ(kv.ref_count(b0), 1U);
        EXPECT_EQ(kv.retain_block(b0), WI_OK);
        EXPECT_EQ(kv.retain_block(b0), WI_OK);
        EXPECT_EQ(kv.ref_count(b0), 3U);
        EXPECT_EQ(kv.release_block(b0), WI_OK);
        EXPECT_EQ(kv.release_block(b0), WI_OK);
        EXPECT_EQ(kv.ref_count(b0), 1U);

        // Free 2 blocks in page 0 (slot 5 and slot B-1), 1 in page 1, and the sole block in page 2.
        const uint32_t p0_slot_a = allocated[5];
        const uint32_t p0_slot_b = allocated[expected_bpp - 1U];
        const uint32_t p1_slot = allocated[expected_bpp + 3U];
        const uint32_t p2_slot = allocated[2U * expected_bpp];
        ASSERT_EQ(kv.release_block(p0_slot_a), WI_OK);
        ASSERT_EQ(kv.release_block(p0_slot_b), WI_OK);
        ASSERT_EQ(kv.release_block(p1_slot), WI_OK);
        ASSERT_EQ(kv.release_block(p2_slot), WI_OK);
        EXPECT_EQ(kv.page_live_blocks(2U), 0U);

        // Double-free, retain-on-freed, guard_block_id, and OOB must fail with WI_ERR_INVALID_ARG.
        EXPECT_EQ(kv.release_block(p2_slot), WI_ERR_INVALID_ARG);
        EXPECT_EQ(kv.retain_block(p2_slot), WI_ERR_INVALID_ARG);
        EXPECT_EQ(kv.release_block(kv.guard_block_id()), WI_ERR_INVALID_ARG);
        EXPECT_EQ(kv.retain_block(kv.guard_block_id()), WI_ERR_INVALID_ARG);
        EXPECT_EQ(kv.release_block(std::numeric_limits<uint32_t>::max()), WI_ERR_INVALID_ARG);
        EXPECT_EQ(kv.ref_count(kv.guard_block_id()), 0U);
        EXPECT_EQ(kv.page_live_blocks(kv.total_virtual_pages()), 0U);
        EXPECT_EQ(kv.page_occupancy_mask(kv.total_virtual_pages()),
                  (std::array<uint64_t, 2U>{0ULL, 0ULL}));

        // Anti-pinning packing: next 2 blocks pack page 0, 3rd packs page 1 (NOT page 2!).
        auto r1 = kv.acquire_block();
        auto r2 = kv.acquire_block();
        auto r3 = kv.acquire_block();
        ASSERT_TRUE(r1.ok() && r2.ok() && r3.ok());
        EXPECT_EQ(*r1.value / expected_bpp, 0U);
        EXPECT_EQ(*r2.value / expected_bpp, 0U);
        EXPECT_EQ(*r3.value / expected_bpp, 1U);
        EXPECT_EQ(kv.page_live_blocks(0U), expected_bpp);
        EXPECT_EQ(kv.page_live_blocks(1U), expected_bpp);
        EXPECT_EQ(kv.page_live_blocks(2U), 0U);

        const auto mask0 = kv.page_occupancy_mask(0U);
        const uint32_t pop0 =
            static_cast<uint32_t>(std::popcount(mask0[0]) + std::popcount(mask0[1]));
        EXPECT_EQ(pop0, expected_bpp);

        // Zero unmaps and zero quiesces during all hot-path operations above!
        EXPECT_EQ(driver.unmap_calls(), unmaps_before);
        EXPECT_EQ(driver.sync_calls(), syncs_before);

        // Tail page 2 is empty and cleanly reclaimable.
        const auto reclaimed = kv.reclaim_empty_pages();
        ASSERT_TRUE(reclaimed.ok());
        EXPECT_EQ(*reclaimed.value, 1U);
        EXPECT_EQ(kv.mapped_pages(), 2U);
    }
    driver.expect_zero_leaks();
}

TEST_P(KvArenaParamTest, TailFirstBatchedReclaimFaultSyncUploadMaxPagesAndReplace) {
    const uint32_t sub_block_bytes = GetParam();
    const uint32_t bpp = static_cast<uint32_t>(kVmmPageBytes / sub_block_bytes);

    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x20U)), WI_OK);
    {
        auto res = create_reservoir_or_fail(driver, 16ULL);
        ASSERT_NE(res, nullptr);

        auto out = KvArena::create(*res, quiescer,
                                   KvArenaConfig{.va_capacity_bytes = 4ULL * kVmmPageBytes,
                                                 .sub_block_bytes = sub_block_bytes,
                                                 .max_pages = 2U});
        ASSERT_TRUE(out.ok());
        KvArena kv = std::move(*out.value);
        EXPECT_EQ(kv.max_pages(), 2U);

        // Fill 2 pages, then hit max_pages == 2 capacity limit.
        std::vector<uint32_t> blocks;
        blocks.reserve(4U * bpp);
        for (uint32_t i = 0U; i < 2U * bpp; ++i) {
            auto blk = kv.acquire_block();
            ASSERT_TRUE(blk.ok());
            blocks.push_back(*blk.value);
        }
        const auto over_cap = kv.acquire_block();
        EXPECT_FALSE(over_cap.ok());
        EXPECT_EQ(over_cap.status, WI_REFUSED_CAPACITY);

        // Raise max_pages to 4 and map pages 2 & 3.
        kv.set_max_pages(4U);
        EXPECT_EQ(kv.max_pages(), 4U);
        for (uint32_t i = 0U; i < 2U * bpp; ++i) {
            auto blk = kv.acquire_block();
            ASSERT_TRUE(blk.ok());
            blocks.push_back(*blk.value);
        }
        EXPECT_EQ(kv.mapped_pages(), 4U);

        // upload_block_table_async: valid live blocks + guard sentinel copied byte-for-byte.
        const VmmDevicePtr dst_va = 0x5000000000ULL;
        const VmmStreamHandle copy_stream = make_stream(0x77U);
        const std::array<uint32_t, 4U> table = {blocks[0], blocks[bpp], blocks[0],
                                                kv.guard_block_id()};
        const uint64_t h2d_before = driver.memcpy_h2d_calls();
        ASSERT_EQ(kv.upload_block_table_async(dst_va, 4U, table, copy_stream), WI_OK);
        EXPECT_EQ(driver.memcpy_h2d_calls(), h2d_before + 1ULL);
        EXPECT_EQ(driver.last_memcpy_stream(), copy_stream);
        const auto copied = driver.h2d_copy_at(dst_va);
        ASSERT_TRUE(copied.has_value());
        ASSERT_EQ(copied->size(), table.size() * sizeof(uint32_t));
        std::array<uint32_t, 4U> decoded{};
        std::memcpy(decoded.data(), copied->data(), copied->size());
        EXPECT_EQ(decoded, table);

        // Empty table upload is OK; invalid arguments, overflow, freed/OOB IDs, & fault rejected.
        EXPECT_EQ(kv.upload_block_table_async(dst_va, 4U, {}, copy_stream), WI_OK);
        EXPECT_EQ(kv.upload_block_table_async(0ULL, 4U, table, copy_stream), WI_ERR_INVALID_ARG);
        EXPECT_EQ(kv.upload_block_table_async(dst_va, 3U, table, copy_stream), WI_ERR_INVALID_ARG);
        EXPECT_EQ(kv.upload_block_table_async(std::numeric_limits<uint64_t>::max() - 4ULL, 4U,
                                              table, copy_stream),
                  WI_ERR_INVALID_ARG);
        const std::array<uint32_t, 1U> bad_id = {kv.guard_block_id() + 1U};
        EXPECT_EQ(kv.upload_block_table_async(dst_va, 4U, bad_id, copy_stream), WI_ERR_INVALID_ARG);

        driver.inject_fault(VmmOp::MemMemcpyH2dAsync, 1ULL, WI_ERR_CUDA);
        EXPECT_EQ(kv.upload_block_table_async(dst_va, 4U, table, copy_stream), WI_ERR_CUDA);

        // Replace mapped page 1; invalid page index rejected.
        const VmmPhysHandle old_p1 = kv.virtual_arena().page_handle(1U);
        ASSERT_EQ(kv.replace_mapped_page(1U), WI_OK);
        EXPECT_NE(kv.virtual_arena().page_handle(1U), old_p1);
        EXPECT_EQ(kv.replace_mapped_page(4U), WI_ERR_INVALID_ARG);

        // Release all blocks in pages 0, 2, 3 and keep 1 live block in page 1.
        for (uint32_t b : blocks) {
            if (b != blocks[bpp]) {
                ASSERT_EQ(kv.release_block(b), WI_OK);
            }
        }
        // Uploading table containing a freed block must fail.
        const std::array<uint32_t, 1U> freed_id = {blocks[0]};
        EXPECT_EQ(kv.upload_block_table_async(dst_va, 4U, freed_id, copy_stream),
                  WI_ERR_INVALID_ARG);

        // reclaim_empty_pages(0) is a no-op with 0 syncs.
        const uint64_t syncs0 = driver.sync_calls();
        const auto zero_rec = kv.reclaim_empty_pages(0U);
        ASSERT_TRUE(zero_rec.ok());
        EXPECT_EQ(*zero_rec.value, 0U);
        EXPECT_EQ(driver.sync_calls(), syncs0);

        // Tail-first batched reclaim with max_pages == 2 reclaims pages 3 and 2 under 1 quiesce.
        const auto rec2 = kv.reclaim_empty_pages(2U);
        ASSERT_TRUE(rec2.ok());
        EXPECT_EQ(*rec2.value, 2U);
        EXPECT_EQ(driver.sync_calls(), syncs0 + 1ULL);
        EXPECT_EQ(kv.mapped_pages(), 2U);
        EXPECT_FALSE(kv.virtual_arena().is_page_mapped(3U));
        EXPECT_FALSE(kv.virtual_arena().is_page_mapped(2U));
        EXPECT_TRUE(kv.virtual_arena().is_page_mapped(0U));
        EXPECT_TRUE(kv.virtual_arena().is_page_mapped(1U));

        // Unmapped page cannot be replaced.
        EXPECT_EQ(kv.replace_mapped_page(2U), WI_ERR_INVALID_ARG);

        // Fault injection on reclaim_empty_pages syncs metadata cleanly so page 0 remains usable.
        driver.inject_fault(VmmOp::MemUnmap, 1ULL, WI_ERR_CUDA);
        const auto rec_fail = kv.reclaim_empty_pages();
        EXPECT_FALSE(rec_fail.ok());
        EXPECT_EQ(rec_fail.status, WI_ERR_CUDA);
        EXPECT_TRUE(kv.virtual_arena().is_page_mapped(0U));

        // Page 0 is still synced as mapped & free -> acquires without extra map!
        auto reuse = kv.acquire_block();
        ASSERT_TRUE(reuse.ok());
        EXPECT_EQ(*reuse.value / bpp, 0U);
        ASSERT_EQ(kv.release_block(*reuse.value), WI_OK);

        // Now reclaim page 0 cleanly, then verify 0-empty no-op.
        const auto rec1 = kv.reclaim_empty_pages();
        ASSERT_TRUE(rec1.ok());
        EXPECT_EQ(*rec1.value, 1U);
        EXPECT_EQ(kv.mapped_pages(), 1U);

        const uint64_t syncs_empty = driver.sync_calls();
        const auto rec_none = kv.reclaim_empty_pages();
        ASSERT_TRUE(rec_none.ok());
        EXPECT_EQ(*rec_none.value, 0U);
        EXPECT_EQ(driver.sync_calls(), syncs_empty);

        // Free last live block, reclaim, then test live set_max_pages(0) & acquire fault recovery.
        ASSERT_EQ(kv.release_block(blocks[bpp]), WI_OK);
        const auto rec_last = kv.reclaim_empty_pages();
        ASSERT_TRUE(rec_last.ok());
        EXPECT_EQ(*rec_last.value, 1U);
        EXPECT_EQ(kv.mapped_pages(), 0U);

        kv.set_max_pages(0U);
        const auto cap0 = kv.acquire_block();
        EXPECT_FALSE(cap0.ok());
        EXPECT_EQ(cap0.status, WI_REFUSED_CAPACITY);

        kv.set_max_pages(2U);
        driver.inject_fault(VmmOp::MemMap, 1ULL, WI_ERR_CUDA);
        const auto map_fail = kv.acquire_block();
        EXPECT_FALSE(map_fail.ok());
        EXPECT_EQ(map_fail.status, WI_ERR_CUDA);
        EXPECT_EQ(kv.mapped_pages(), 0U);
        EXPECT_EQ(kv.live_blocks(), 0U);

        // Retry after transient map fault succeeds cleanly.
        const auto retry_ok = kv.acquire_block();
        ASSERT_TRUE(retry_ok.ok());
        EXPECT_EQ(kv.mapped_pages(), 1U);
        EXPECT_EQ(kv.live_blocks(), 1U);
    }
    driver.expect_zero_leaks();
}

INSTANTIATE_TEST_SUITE_P(SubBlockSizes, KvArenaParamTest,
                         ::testing::Values(kKvSubBlock16KiB, kKvSubBlock32KiB, kKvSubBlock64KiB));

TEST(KvArenaTest, InvalidConfigsMultiArenaSharingMultiWordBitsetAndMoveSemantics) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    {
        auto res = create_reservoir_or_fail(driver, 150ULL);
        ASSERT_NE(res, nullptr);

        // Invalid sub_block_bytes, zero/misaligned VA capacity, and total_blocks overflow.
        const std::array<uint32_t, 5U> bad_sub_blocks = {0U, 8U * 1024U, 24U * 1024U, 128U * 1024U,
                                                         static_cast<uint32_t>(kVmmPageBytes)};
        for (const uint32_t bad_sb : bad_sub_blocks) {
            auto out = KvArena::create(*res, quiescer, make_kv_cfg(2ULL * kVmmPageBytes, bad_sb));
            EXPECT_FALSE(out.ok()) << "bad_sb=" << bad_sb;
            EXPECT_EQ(out.status, WI_ERR_INVALID_ARG) << "bad_sb=" << bad_sb;
        }

        auto bad_zero = KvArena::create(*res, quiescer, make_kv_cfg(0ULL));
        EXPECT_FALSE(bad_zero.ok());
        EXPECT_EQ(bad_zero.status, WI_ERR_INVALID_ARG);

        auto bad_align = KvArena::create(*res, quiescer, make_kv_cfg(kVmmPageBytes + 4096ULL));
        EXPECT_FALSE(bad_align.ok());
        EXPECT_EQ(bad_align.status, WI_ERR_INVALID_ARG);

        // 16 KiB sub-blocks = 128/page -> 2^25 pages = 64 TiB -> total_blocks == 2^32 (overflow).
        const uint64_t overflow_va_16k = (1ULL << 25U) * kVmmPageBytes;
        const uint64_t reserves_before = driver.reserve_calls();
        auto bad_overflow =
            KvArena::create(*res, quiescer, make_kv_cfg(overflow_va_16k, kKvSubBlock16KiB));
        EXPECT_FALSE(bad_overflow.ok());
        EXPECT_EQ(bad_overflow.status, WI_ERR_INVALID_ARG);
        EXPECT_EQ(driver.reserve_calls(), reserves_before);

        // Two independent KvArenas (64 KiB SWA + 16 KiB Global) sharing one PhysicalPageReservoir.
        auto swa_out =
            KvArena::create(*res, quiescer, make_kv_cfg(4ULL * kVmmPageBytes, kKvSubBlock64KiB));
        auto glob_out =
            KvArena::create(*res, quiescer, make_kv_cfg(4ULL * kVmmPageBytes, kKvSubBlock16KiB));
        ASSERT_TRUE(swa_out.ok());
        ASSERT_TRUE(glob_out.ok());
        KvArena swa = std::move(*swa_out.value);
        KvArena glob = std::move(*glob_out.value);
        EXPECT_NE(swa.base_va(), glob.base_va());

        auto s_blk = swa.acquire_block();
        auto g_blk = glob.acquire_block();
        ASSERT_TRUE(s_blk.ok() && g_blk.ok());
        EXPECT_EQ(res->in_use_pages(), 2U);

        // Move ctor & move assign + moved-from rejection.
        KvArena swa_moved(steal(swa));
        EXPECT_FALSE(swa.valid());
        EXPECT_FALSE(swa.acquire_block().ok());
        EXPECT_EQ(swa.retain_block(0U), WI_ERR_INVALID_ARG);
        EXPECT_EQ(swa.release_block(0U), WI_ERR_INVALID_ARG);
        EXPECT_FALSE(swa.reclaim_empty_pages().ok());
        EXPECT_EQ(swa.upload_block_table_async(0x1000ULL, 1U, {}), WI_ERR_INVALID_ARG);
        EXPECT_EQ(swa.replace_mapped_page(0U), WI_ERR_INVALID_ARG);
        EXPECT_FALSE(swa.block_va(0U).ok());
        EXPECT_TRUE(swa_moved.valid());
        EXPECT_EQ(swa_moved.live_blocks(), 1U);

        move_assign(glob, swa_moved);
        EXPECT_FALSE(swa_moved.valid());
        EXPECT_EQ(res->in_use_pages(), 1U);
        glob.reset();
        EXPECT_FALSE(glob.valid());
        EXPECT_EQ(res->in_use_pages(), 0U);

        // Multi-word TwoLevelBitset exercise (> 128 virtual pages: 3 words in bitset!).
        constexpr size_t kManyPages = 130U;
        auto big_out = KvArena::create(*res, quiescer,
                                       make_kv_cfg(kManyPages * kVmmPageBytes, kKvSubBlock64KiB));
        ASSERT_TRUE(big_out.ok());
        KvArena big = std::move(*big_out.value);
        constexpr uint32_t kBpp64K = 32U;

        std::vector<uint32_t> many_ids;
        many_ids.reserve(kManyPages * kBpp64K);
        for (size_t i = 0U; i < kManyPages * kBpp64K; ++i) {
            auto blk = big.acquire_block();
            ASSERT_TRUE(blk.ok());
            many_ids.push_back(*blk.value);
        }
        EXPECT_EQ(big.mapped_pages(), kManyPages);

        // Free one slot in word 1 (page 70) and word 2 (page 129): acquire must pick page 70 first.
        ASSERT_EQ(big.release_block(many_ids[(70U * kBpp64K) + 3U]), WI_OK);
        ASSERT_EQ(big.release_block(many_ids[(129U * kBpp64K) + 1U]), WI_OK);
        auto picked = big.acquire_block();
        ASSERT_TRUE(picked.ok());
        EXPECT_EQ(*picked.value / kBpp64K, 70U);

        // Free all blocks in pages 64..129 and reclaim them (clears summary bits 1 and 2).
        for (size_t p = 64U; p < kManyPages; ++p) {
            for (uint32_t s = 0U; s < kBpp64K; ++s) {
                const uint32_t id = static_cast<uint32_t>((p * kBpp64K) + s);
                if (big.ref_count(id) > 0U) {
                    ASSERT_EQ(big.release_block(id), WI_OK);
                }
            }
        }
        const auto rec_tail = big.reclaim_empty_pages();
        ASSERT_TRUE(rec_tail.ok());
        EXPECT_EQ(*rec_tail.value, kManyPages - 64U);
        EXPECT_EQ(big.mapped_pages(), 64U);

        // Mid-batch reclaim fault (page 1 unmaps, page 0 MemUnmap fails -> metadata synced).
        for (size_t p = 0U; p < 64U; ++p) {
            for (uint32_t s = 0U; s < kBpp64K; ++s) {
                ASSERT_EQ(big.release_block(static_cast<uint32_t>((p * kBpp64K) + s)), WI_OK);
            }
        }
        driver.inject_fault(VmmOp::MemUnmap, 2ULL, WI_ERR_CUDA);
        const auto mid_fail = big.reclaim_empty_pages(3U);
        EXPECT_FALSE(mid_fail.ok());
        EXPECT_EQ(mid_fail.status, WI_ERR_CUDA);
        EXPECT_EQ(big.mapped_pages(), 63U);
        const auto rec_rest = big.reclaim_empty_pages();
        ASSERT_TRUE(rec_rest.ok());
        EXPECT_EQ(*rec_rest.value, 63U);
        EXPECT_EQ(big.mapped_pages(), 0U);
    }
    driver.expect_zero_leaks();
}

TEST(KvArenaTest, ReplaceMappedPageRollbackWithLiveBlocksAndReuse) {
    // Regression (Critical #1): MemMap failure during replace_mapped_page rolls slot 0 back to
    // ZeroPageRead (not poisoned). Live blocks on unmapped page 0 must be rejected by retain_block
    // and upload_block_table_async (never allowing GPU writes to RO Zero-Page), and once released
    // page 0 must return to unmapped_pages_ so it is cleanly reused rather than stranded.
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x21U)), WI_OK);
    {
        auto res = create_reservoir_or_fail(driver, 8ULL);
        ASSERT_NE(res, nullptr);
        auto out =
            KvArena::create(*res, quiescer, make_kv_cfg(4ULL * kVmmPageBytes, kKvSubBlock64KiB));
        ASSERT_TRUE(out.ok());
        KvArena kv = std::move(*out.value);

        const auto blk = kv.acquire_block();
        ASSERT_TRUE(blk.ok());
        const uint32_t b = *blk.value;
        ASSERT_EQ(b / kv.blocks_per_page(), 0U);
        ASSERT_EQ(kv.mapped_pages(), 1U);
        ASSERT_EQ(kv.live_blocks(), 1U);

        driver.inject_fault(VmmOp::MemMap, 1ULL, WI_ERR_CUDA);
        EXPECT_EQ(kv.replace_mapped_page(0U), WI_ERR_CUDA);
        EXPECT_FALSE(kv.virtual_arena().is_poisoned());
        EXPECT_FALSE(kv.virtual_arena().is_page_mapped(0U));
        EXPECT_EQ(kv.mapped_pages(), 0U);
        EXPECT_EQ(driver.mapping_handle(kv.virtual_arena().page_va(0U)), res->zero_page_handle());
        EXPECT_EQ(driver.mapping_prot(kv.virtual_arena().page_va(0U)), VmmAccessProt::Read);

        const std::array<uint32_t, 1U> tbl = {b};
        EXPECT_EQ(kv.retain_block(b), WI_ERR_INVALID_ARG);
        EXPECT_EQ(kv.upload_block_table_async(0x5000000000ULL, 1U, tbl, make_stream(0x77U)),
                  WI_ERR_INVALID_ARG);

        EXPECT_EQ(kv.release_block(b), WI_OK);
        EXPECT_EQ(kv.live_blocks(), 0U);
        EXPECT_EQ(kv.page_live_blocks(0U), 0U);
        EXPECT_EQ(kv.mapped_pages(), 0U);
        EXPECT_EQ(res->in_use_pages(), 0U);

        // Re-acquiring must reuse page 0 cleanly (not permanently stranded).
        const auto reacquired = kv.acquire_block();
        ASSERT_TRUE(reacquired.ok());
        EXPECT_EQ(*reacquired.value / kv.blocks_per_page(), 0U);
        EXPECT_EQ(kv.mapped_pages(), 1U);
        EXPECT_EQ(kv.live_blocks(), 1U);
        EXPECT_TRUE(kv.virtual_arena().is_page_mapped(0U));
        EXPECT_EQ(kv.retain_block(*reacquired.value), WI_OK);
        const std::array<uint32_t, 1U> ok_tbl = {*reacquired.value};
        EXPECT_EQ(kv.upload_block_table_async(0x5000000000ULL, 1U, ok_tbl, make_stream(0x77U)),
                  WI_OK);

        // Also test rollback when page 0 is mapped with 0 live blocks (must clear
        // empty_mapped_pages_ and immediately return page 0 to unmapped_pages_).
        ASSERT_EQ(kv.release_block(*reacquired.value), WI_OK);
        ASSERT_EQ(kv.release_block(*reacquired.value), WI_OK);
        ASSERT_EQ(kv.live_blocks(), 0U);
        ASSERT_EQ(kv.mapped_pages(), 1U);

        driver.inject_fault(VmmOp::MemMap, 1ULL, WI_ERR_CUDA);
        EXPECT_EQ(kv.replace_mapped_page(0U), WI_ERR_CUDA);
        EXPECT_FALSE(kv.virtual_arena().is_poisoned());
        EXPECT_EQ(kv.mapped_pages(), 0U);
        const auto rec_empty = kv.reclaim_empty_pages();
        ASSERT_TRUE(rec_empty.ok());
        EXPECT_EQ(*rec_empty.value, 0U);
        const auto reuse_empty = kv.acquire_block();
        ASSERT_TRUE(reuse_empty.ok());
        EXPECT_EQ(*reuse_empty.value / kv.blocks_per_page(), 0U);
    }
    driver.expect_zero_leaks();
}

TEST(KvArenaTest, PostPoisonEnforcementRejectsAllOperations) {
    // Regression (Major #5): once the underlying VirtualArena is poisoned, every mutating or
    // GPU-facing KvArena entry point must deterministically return arena.poison_status().
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    {
        auto res = create_reservoir_or_fail(driver, 8ULL);
        ASSERT_NE(res, nullptr);
        auto out =
            KvArena::create(*res, quiescer, make_kv_cfg(4ULL * kVmmPageBytes, kKvSubBlock64KiB));
        ASSERT_TRUE(out.ok());
        KvArena kv = std::move(*out.value);

        // Fill page 0 and acquire 1 live block on page 1 so page 1 remains mapped & valid prior
        // to poisoning page 0.
        for (uint32_t i = 0U; i < kv.blocks_per_page(); ++i) {
            ASSERT_TRUE(kv.acquire_block().ok());
        }
        const auto p1_blk = kv.acquire_block();
        ASSERT_TRUE(p1_blk.ok());
        const uint32_t b1 = *p1_blk.value;
        ASSERT_EQ(b1 / kv.blocks_per_page(), 1U);

        // Poison underlying arena with WI_ERR_OUT_OF_MEMORY via replace_mapped_page(0).
        driver.inject_fault(VmmOp::MemMap, 1ULL, WI_ERR_OUT_OF_MEMORY);
        driver.inject_fault(VmmOp::MemMap, 2ULL, WI_ERR_CUDA);
        EXPECT_EQ(kv.replace_mapped_page(0U), WI_ERR_OUT_OF_MEMORY);
        ASSERT_TRUE(kv.virtual_arena().is_poisoned());
        ASSERT_EQ(kv.virtual_arena().poison_status(), WI_ERR_OUT_OF_MEMORY);

        const wi_status_t expected = kv.virtual_arena().poison_status();
        const auto acq = kv.acquire_block();
        EXPECT_FALSE(acq.ok());
        EXPECT_EQ(acq.status, expected);
        EXPECT_EQ(kv.retain_block(b1), expected);
        EXPECT_EQ(kv.release_block(b1), expected);
        const auto rec = kv.reclaim_empty_pages();
        EXPECT_FALSE(rec.ok());
        EXPECT_EQ(rec.status, expected);
        const std::array<uint32_t, 1U> tbl = {b1};
        EXPECT_EQ(kv.upload_block_table_async(0x5000000000ULL, 1U, tbl), expected);
        EXPECT_EQ(kv.replace_mapped_page(1U), expected);
        EXPECT_EQ(kv.replace_mapped_page(0U), expected);
    }
    driver.expect_zero_leaks();
}

TEST(KvArenaTest, VirtualCapacityExhaustionCreateFailureAndMultiWordTailFirstReclaim) {
    // KvArena::create propagates VA reservation failures with zero leaks.
    {
        FakeVmmDriver driver;
        StreamQuiescer quiescer(driver.make_ops());
        {
            auto res = create_reservoir_or_fail(driver, 8ULL);
            ASSERT_NE(res, nullptr);
            driver.inject_fault(VmmOp::MemAddressReserve, 1ULL, WI_ERR_OUT_OF_MEMORY);
            const auto out = KvArena::create(*res, quiescer, make_kv_cfg(2ULL * kVmmPageBytes));
            EXPECT_FALSE(out.ok());
            EXPECT_EQ(out.status, WI_ERR_OUT_OF_MEMORY);
        }
        driver.expect_zero_leaks();
    }

    // Virtual capacity exhaustion when max_pages exceeds total_virtual_pages.
    {
        FakeVmmDriver driver;
        StreamQuiescer quiescer(driver.make_ops());
        {
            auto res = create_reservoir_or_fail(driver, 16ULL);
            ASSERT_NE(res, nullptr);
            auto out = KvArena::create(*res, quiescer,
                                       make_kv_cfg(2ULL * kVmmPageBytes, kKvSubBlock64KiB));
            ASSERT_TRUE(out.ok());
            KvArena kv = std::move(*out.value);
            kv.set_max_pages(kv.total_virtual_pages() + 4U);

            for (uint32_t i = 0U; i < kv.total_blocks(); ++i) {
                ASSERT_TRUE(kv.acquire_block().ok());
            }
            const auto exhausted = kv.acquire_block();
            EXPECT_FALSE(exhausted.ok());
            EXPECT_EQ(exhausted.status, WI_REFUSED_CAPACITY);
        }
        driver.expect_zero_leaks();
    }

    // Multi-word & multi-summary TwoLevelBitset exercise (4098 pages = 65 data words, 2 summary
    // words): verifies find_first_set and O(k) tail-first find_last_set_below across word AND
    // summary boundaries.
    {
        FakeVmmDriver driver;
        StreamQuiescer quiescer(driver.make_ops());
        {
            constexpr size_t kSummarySpanPages = 4098U;
            constexpr uint32_t kBpp64K = 32U;
            auto res = create_reservoir_or_fail(driver, kSummarySpanPages + 2ULL);
            ASSERT_NE(res, nullptr);

            auto out = KvArena::create(
                *res, quiescer, make_kv_cfg(kSummarySpanPages * kVmmPageBytes, kKvSubBlock64KiB));
            ASSERT_TRUE(out.ok());
            KvArena kv = std::move(*out.value);

            for (size_t i = 0U; i < kSummarySpanPages * kBpp64K; ++i) {
                ASSERT_TRUE(kv.acquire_block().ok());
            }
            ASSERT_EQ(kv.mapped_pages(), kSummarySpanPages);

            // Free 1 slot in word 1 (page 70, summary 0) and word 64 (page 4097, summary 1).
            ASSERT_EQ(kv.release_block(static_cast<uint32_t>((70U * kBpp64K) + 2U)), WI_OK);
            ASSERT_EQ(kv.release_block(static_cast<uint32_t>((4097U * kBpp64K) + 1U)), WI_OK);
            const auto first_pick = kv.acquire_block();
            ASSERT_TRUE(first_pick.ok());
            EXPECT_EQ(*first_pick.value / kBpp64K, 70U);
            const auto second_pick = kv.acquire_block();
            ASSERT_TRUE(second_pick.ok());
            EXPECT_EQ(*second_pick.value / kBpp64K, 4097U);

            // Empty sparse pages across words 0, 1, 2, 63 (summary 0) and word 64 (summary 1).
            const std::array<size_t, 6U> sparse_empty = {5U, 64U, 129U, 4095U, 4096U, 4097U};
            for (const size_t p : sparse_empty) {
                for (uint32_t s = 0U; s < kBpp64K; ++s) {
                    ASSERT_EQ(kv.release_block(static_cast<uint32_t>((p * kBpp64K) + s)), WI_OK);
                }
            }

            // Reclaim 2 at a time and verify strict tail-first order across summary/word bounds.
            const auto batch1 = kv.reclaim_empty_pages(2U);
            ASSERT_TRUE(batch1.ok());
            EXPECT_EQ(*batch1.value, 2U);
            EXPECT_FALSE(kv.virtual_arena().is_page_mapped(4097U));
            EXPECT_FALSE(kv.virtual_arena().is_page_mapped(4096U));
            EXPECT_TRUE(kv.virtual_arena().is_page_mapped(4095U));

            const auto batch2 = kv.reclaim_empty_pages(2U);
            ASSERT_TRUE(batch2.ok());
            EXPECT_EQ(*batch2.value, 2U);
            EXPECT_FALSE(kv.virtual_arena().is_page_mapped(4095U));
            EXPECT_FALSE(kv.virtual_arena().is_page_mapped(129U));
            EXPECT_TRUE(kv.virtual_arena().is_page_mapped(64U));

            const auto batch3 = kv.reclaim_empty_pages(2U);
            ASSERT_TRUE(batch3.ok());
            EXPECT_EQ(*batch3.value, 2U);
            EXPECT_FALSE(kv.virtual_arena().is_page_mapped(64U));
            EXPECT_FALSE(kv.virtual_arena().is_page_mapped(5U));

            const auto batch4 = kv.reclaim_empty_pages();
            ASSERT_TRUE(batch4.ok());
            EXPECT_EQ(*batch4.value, 0U);
            EXPECT_EQ(kv.mapped_pages(), kSummarySpanPages - sparse_empty.size());
        }
        driver.expect_zero_leaks();
    }
}

// ============================================================================
// 7. ScratchArena & ScratchSlice
// ============================================================================

TEST(ScratchArenaTest, DefaultLayoutZeroPhysicalEncoderAtRestAndInvalidConfigs) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    {
        auto res = create_reservoir_or_fail(driver, 160ULL);
        ASSERT_NE(res, nullptr);

        // Invalid configs rejected cleanly.
        EXPECT_FALSE(ScratchArena::create(*res, quiescer, make_scratch_cfg(0ULL)).ok());
        EXPECT_FALSE(
            ScratchArena::create(*res, quiescer, make_scratch_cfg(kVmmPageBytes + 1ULL)).ok());
        EXPECT_FALSE(ScratchArena::create(*res, quiescer,
                                          make_scratch_cfg(kVmmPageBytes, kVmmPageBytes + 64ULL))
                         .ok());
        const uint64_t max_aligned =
            align_down_u64(std::numeric_limits<uint64_t>::max(), kVmmPageBytes);
        EXPECT_FALSE(ScratchArena::create(*res, quiescer,
                                          make_scratch_cfg(max_aligned, 2ULL * kVmmPageBytes))
                         .ok());

        // Default: 224 MiB Slab (112 pages) | 2 MiB Guard | 2 GiB Encoder (0 phys) | 2 MiB Guard.
        auto out = ScratchArena::create(*res, quiescer);
        ASSERT_TRUE(out.ok());
        ScratchArena scratch = std::move(*out.value);

        EXPECT_TRUE(scratch.valid());
        EXPECT_EQ(scratch.slab_pages(), 112U);
        EXPECT_EQ(scratch.slab_bytes(), kVaScratchBytes);
        EXPECT_EQ(scratch.encoder_total_pages(), kVmmDefaultEncoderRegionBytes / kVmmPageBytes);
        EXPECT_EQ(scratch.encoder_region_bytes(), kVmmDefaultEncoderRegionBytes);
        EXPECT_EQ(scratch.encoder_mapped_pages(), 0U);
        EXPECT_EQ(scratch.virtual_arena().mapped_pages(), 112U);
        EXPECT_EQ(res->in_use_pages(), 112U);

        // Exact contiguous VA layout.
        EXPECT_EQ(scratch.internal_guard_va(), scratch.slab_base_va() + scratch.slab_bytes());
        EXPECT_EQ(scratch.encoder_base_va(), scratch.internal_guard_va() + kVmmPageBytes);
        EXPECT_EQ(scratch.trailing_guard_va(),
                  scratch.encoder_base_va() + scratch.encoder_region_bytes());

        // Verify protections: slab RW, internal guard RO, encoder RO at rest, trailing guard RO.
        EXPECT_EQ(driver.mapping_prot(scratch.slab_base_va()), VmmAccessProt::ReadWrite);
        EXPECT_EQ(driver.mapping_prot(scratch.slab_base_va() + (111ULL * kVmmPageBytes)),
                  VmmAccessProt::ReadWrite);
        EXPECT_EQ(driver.mapping_handle(scratch.internal_guard_va()), res->zero_page_handle());
        EXPECT_EQ(driver.mapping_prot(scratch.internal_guard_va()), VmmAccessProt::Read);
        EXPECT_EQ(driver.mapping_handle(scratch.encoder_base_va()), res->zero_page_handle());
        EXPECT_EQ(driver.mapping_prot(scratch.encoder_base_va()), VmmAccessProt::Read);
        EXPECT_EQ(driver.mapping_handle(scratch.trailing_guard_va()), res->zero_page_handle());
        EXPECT_EQ(driver.mapping_prot(scratch.trailing_guard_va()), VmmAccessProt::Read);
    }
    driver.expect_zero_leaks();

    // Create failure mid-slab (insufficient capacity / driver fault) leaves zero leaks.
    {
        FakeVmmDriver small_drv;
        StreamQuiescer small_q(small_drv.make_ops());
        {
            auto small_res = create_reservoir_or_fail(small_drv, 3ULL);
            ASSERT_NE(small_res, nullptr);
            auto cap_fail = ScratchArena::create(
                *small_res, small_q,
                ScratchArenaConfig{.slab_bytes = 4ULL * kVmmPageBytes,
                                   .encoder_region_bytes = 2ULL * kVmmPageBytes});
            EXPECT_FALSE(cap_fail.ok());
            EXPECT_EQ(cap_fail.status, WI_REFUSED_CAPACITY);
            EXPECT_EQ(small_res->in_use_pages(), 0U);
        }
        small_drv.expect_zero_leaks();
    }
}

TEST(ScratchArenaTest, LinearBumpMarkAllocatorAndScratchSlice) {
    // ScratchSlice standalone validation, overlaps, and subslice edge cases.
    {
        const ScratchSlice empty;
        EXPECT_FALSE(empty.valid());
        EXPECT_FALSE(empty.subslice(0ULL, 16ULL).ok());

        const ScratchSlice a{.va = 0x10000ULL, .offset_bytes = 0ULL, .size_bytes = 256ULL};
        const ScratchSlice b{.va = 0x10100ULL, .offset_bytes = 256ULL, .size_bytes = 256ULL};
        const ScratchSlice c{.va = 0x10080ULL, .offset_bytes = 128ULL, .size_bytes = 256ULL};
        const ScratchSlice other_arena{
            .va = 0x20000ULL, .offset_bytes = 0ULL, .size_bytes = 256ULL};
        const ScratchSlice overflow_va{.va = std::numeric_limits<uint64_t>::max() - 16ULL,
                                       .offset_bytes = 0ULL,
                                       .size_bytes = 128ULL};
        EXPECT_TRUE(a.valid());
        EXPECT_FALSE(a.overlaps(b));
        EXPECT_FALSE(b.overlaps(a));
        EXPECT_TRUE(a.overlaps(c));
        EXPECT_TRUE(c.overlaps(a));
        EXPECT_FALSE(a.overlaps(empty));
        EXPECT_FALSE(a.overlaps(other_arena));
        EXPECT_FALSE(other_arena.overlaps(a));
        EXPECT_FALSE(a.overlaps(overflow_va));

        const auto sub = a.subslice(64ULL, 192ULL);
        ASSERT_TRUE(sub.ok());
        EXPECT_EQ(sub.value->va, 0x10040ULL);
        EXPECT_EQ(sub.value->offset_bytes, 64ULL);
        EXPECT_EQ(sub.value->size_bytes, 192ULL);
        EXPECT_TRUE(a.overlaps(*sub.value));

        EXPECT_EQ(a.subslice(0ULL, 0ULL).status, WI_ERR_INVALID_ARG);
        EXPECT_EQ(a.subslice(257ULL, 1ULL).status, WI_ERR_INVALID_ARG);
        EXPECT_EQ(a.subslice(128ULL, 129ULL).status, WI_ERR_INVALID_ARG);
        EXPECT_EQ(a.subslice(std::numeric_limits<uint64_t>::max(), 16ULL).status,
                  WI_ERR_INVALID_ARG);
        EXPECT_EQ(overflow_va.subslice(32ULL, 16ULL).status, WI_ERR_INVALID_ARG);
        const ScratchSlice overflow_off{.va = 0x10000ULL,
                                        .offset_bytes =
                                            std::numeric_limits<uint64_t>::max() - 16ULL,
                                        .size_bytes = 128ULL};
        EXPECT_EQ(overflow_off.subslice(32ULL, 16ULL).status, WI_ERR_INVALID_ARG);
    }

    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    {
        auto res = create_reservoir_or_fail(driver, 16ULL);
        ASSERT_NE(res, nullptr);
        auto out =
            ScratchArena::create(*res, quiescer,
                                 ScratchArenaConfig{.slab_bytes = 4ULL * kVmmPageBytes,
                                                    .encoder_region_bytes = 4ULL * kVmmPageBytes});
        ASSERT_TRUE(out.ok());
        ScratchArena scratch = std::move(*out.value);

        // Alignment and disjointness checks.
        const auto s1 = scratch.alloc(13ULL, 1ULL);
        const auto s2 = scratch.alloc(100ULL, 16ULL);
        const auto s3 = scratch.alloc(500ULL); // default align = 256
        const auto s4 = scratch.alloc(1024ULL, 4096ULL);
        ASSERT_TRUE(s1.ok() && s2.ok() && s3.ok() && s4.ok());
        EXPECT_EQ(s2.value->offset_bytes % 16ULL, 0ULL);
        EXPECT_EQ(s3.value->offset_bytes % 256ULL, 0ULL);
        EXPECT_EQ(s4.value->offset_bytes % 4096ULL, 0ULL);
        EXPECT_EQ(s4.value->va, scratch.slab_base_va() + s4.value->offset_bytes);
        EXPECT_FALSE(s1.value->overlaps(*s2.value));
        EXPECT_FALSE(s2.value->overlaps(*s3.value));
        EXPECT_FALSE(s3.value->overlaps(*s4.value));
        EXPECT_EQ(scratch.remaining_bytes(), scratch.slab_bytes() - scratch.used_bytes());

        // Nested LIFO marks, double-reset, outer unwind invalidating inner mark, and forged mark.
        const ScratchMark m_outer = scratch.mark();
        ASSERT_TRUE(scratch.alloc(4096ULL, 256ULL).ok());
        const ScratchMark m_inner = scratch.mark();
        ASSERT_TRUE(scratch.alloc(8192ULL, 256ULL).ok());
        const uint64_t peak_after_inner = scratch.peak_used_bytes();
        EXPECT_EQ(peak_after_inner, scratch.used_bytes());

        // Forged and tampered marks rejected.
        EXPECT_EQ(scratch.reset(ScratchMark{.offset_bytes = 0ULL, .token = 0ULL}),
                  WI_ERR_INVALID_ARG);
        EXPECT_EQ(scratch.reset(ScratchMark{.offset_bytes = 0ULL, .token = 999999ULL}),
                  WI_ERR_INVALID_ARG);
        EXPECT_EQ(scratch.reset(ScratchMark{.offset_bytes = m_inner.offset_bytes + 1ULL,
                                            .token = m_inner.token}),
                  WI_ERR_INVALID_ARG);

        // Outer mark unwind succeeds, pops inner mark, preserves peak.
        ASSERT_EQ(scratch.reset(m_outer), WI_OK);
        EXPECT_EQ(scratch.used_bytes(), m_outer.offset_bytes);
        EXPECT_EQ(scratch.peak_used_bytes(), peak_after_inner);

        // Stale inner mark and double reset of outer mark rejected.
        EXPECT_EQ(scratch.reset(m_inner), WI_ERR_INVALID_ARG);
        EXPECT_EQ(scratch.reset(m_outer), WI_ERR_INVALID_ARG);

        // reset_all unwinds to 0, invalidates active marks, preserves peak.
        const ScratchMark m_before_all = scratch.mark();
        scratch.reset_all();
        EXPECT_EQ(scratch.used_bytes(), 0ULL);
        EXPECT_EQ(scratch.peak_used_bytes(), peak_after_inner);
        EXPECT_EQ(scratch.reset(m_before_all), WI_ERR_INVALID_ARG);

        // Invalid alloc arguments (including align > kVmmPageBytes), overflow, and over-capacity.
        EXPECT_EQ(scratch.alloc(0ULL, 256ULL).status, WI_ERR_INVALID_ARG);
        EXPECT_EQ(scratch.alloc(64ULL, 0ULL).status, WI_ERR_INVALID_ARG);
        EXPECT_EQ(scratch.alloc(64ULL, 3ULL).status, WI_ERR_INVALID_ARG);
        EXPECT_EQ(scratch.alloc(64ULL, 300ULL).status, WI_ERR_INVALID_ARG);
        EXPECT_EQ(scratch.alloc(1024ULL, 2ULL * kVmmPageBytes).status, WI_ERR_INVALID_ARG);
        EXPECT_EQ(scratch.alloc(64ULL, 1ULL << 63U).status, WI_ERR_INVALID_ARG);

        // Exact kVmmPageBytes alignment is valid because slab_base_va() is 2 MiB-aligned.
        const auto page_aligned = scratch.alloc(1024ULL, kVmmPageBytes);
        ASSERT_TRUE(page_aligned.ok());
        EXPECT_EQ(page_aligned.value->va % kVmmPageBytes, 0ULL);
        scratch.reset_all();

        EXPECT_EQ(scratch.alloc(scratch.slab_bytes() + 1ULL, 256ULL).status, WI_REFUSED_CAPACITY);
        ASSERT_TRUE(scratch.alloc(1ULL, 1ULL).ok());
        const auto overflow_bytes = scratch.alloc(std::numeric_limits<uint64_t>::max(), 256ULL);
        EXPECT_FALSE(overflow_bytes.ok());
        EXPECT_EQ(overflow_bytes.status, WI_REFUSED_CAPACITY);
        EXPECT_EQ(scratch.alloc(scratch.remaining_bytes() + 1ULL, 1ULL).status,
                  WI_REFUSED_CAPACITY);
    }
    driver.expect_zero_leaks();
}

TEST(ScratchArenaTest, EncoderRegionMappingReplaceSlabPageAndMoveSemantics) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x50U)), WI_OK);
    {
        auto res = create_reservoir_or_fail(driver, 16ULL);
        ASSERT_NE(res, nullptr);
        auto out =
            ScratchArena::create(*res, quiescer,
                                 ScratchArenaConfig{.slab_bytes = 4ULL * kVmmPageBytes,
                                                    .encoder_region_bytes = 6ULL * kVmmPageBytes});
        ASSERT_TRUE(out.ok());
        ScratchArena scratch = std::move(*out.value);

        // Map and unmap encoder page ranges.
        ASSERT_EQ(scratch.map_encoder_range(1U, 3U), WI_OK);
        EXPECT_EQ(scratch.encoder_mapped_pages(), 3U);
        EXPECT_EQ(scratch.virtual_arena().mapped_pages(), 7U);
        EXPECT_EQ(driver.mapping_prot(scratch.encoder_base_va()), VmmAccessProt::Read);
        EXPECT_EQ(driver.mapping_prot(scratch.encoder_base_va() + kVmmPageBytes),
                  VmmAccessProt::ReadWrite);
        EXPECT_EQ(driver.mapping_prot(scratch.encoder_base_va() + (3ULL * kVmmPageBytes)),
                  VmmAccessProt::ReadWrite);
        EXPECT_EQ(driver.mapping_prot(scratch.internal_guard_va()), VmmAccessProt::Read);
        EXPECT_EQ(driver.mapping_prot(scratch.trailing_guard_va()), VmmAccessProt::Read);

        // Bounds, zero page_count, overflow, and double-map/unmap rejections.
        EXPECT_EQ(scratch.map_encoder_range(0U, 0U), WI_ERR_INVALID_ARG);
        EXPECT_EQ(scratch.unmap_encoder_range(0U, 0U), WI_ERR_INVALID_ARG);
        EXPECT_EQ(scratch.map_encoder_range(1U, 1U), WI_ERR_INVALID_ARG);
        EXPECT_EQ(scratch.map_encoder_range(6U, 1U), WI_ERR_INVALID_ARG);
        EXPECT_EQ(scratch.map_encoder_range(5U, 2U), WI_ERR_INVALID_ARG);
        EXPECT_EQ(scratch.map_encoder_range(std::numeric_limits<size_t>::max(), 1U),
                  WI_ERR_INVALID_ARG);
        EXPECT_EQ(scratch.unmap_encoder_range(0U, 1U), WI_ERR_INVALID_ARG);
        EXPECT_EQ(scratch.unmap_encoder_range(6U, 1U), WI_ERR_INVALID_ARG);
        EXPECT_EQ(scratch.unmap_encoder_range(std::numeric_limits<size_t>::max(), 2U),
                  WI_ERR_INVALID_ARG);

        // Fault injection during unmap_encoder_range keeps encoder_mapped_pages accurate.
        driver.inject_fault(VmmOp::MemUnmap, 1ULL, WI_ERR_CUDA);
        EXPECT_EQ(scratch.unmap_encoder_range(1U, 2U), WI_ERR_CUDA);
        EXPECT_EQ(scratch.encoder_mapped_pages(), 3U);

        ASSERT_EQ(scratch.unmap_encoder_range(1U, 2U), WI_OK);
        EXPECT_EQ(scratch.encoder_mapped_pages(), 1U);
        ASSERT_EQ(scratch.unmap_encoder_range(3U, 1U), WI_OK);
        EXPECT_EQ(scratch.encoder_mapped_pages(), 0U);
        EXPECT_EQ(scratch.virtual_arena().mapped_pages(), 4U);

        // replace_slab_page valid + out-of-slab rejection.
        const VmmPhysHandle old_slab0 = scratch.virtual_arena().page_handle(0U);
        ASSERT_EQ(scratch.replace_slab_page(0U), WI_OK);
        EXPECT_NE(scratch.virtual_arena().page_handle(0U), old_slab0);
        EXPECT_EQ(scratch.replace_slab_page(4U), WI_ERR_INVALID_ARG);

        // Move constructor, move assignment, moved-from reset(mark), and reset_arena().
        const ScratchMark m_before_move = scratch.mark();
        const VmmDevicePtr orig_va = scratch.slab_base_va();
        ScratchArena moved(steal(scratch));
        EXPECT_FALSE(scratch.valid());
        EXPECT_FALSE(scratch.alloc(256ULL).ok());
        EXPECT_EQ(scratch.reset(m_before_move), WI_ERR_INVALID_ARG);
        EXPECT_EQ(scratch.map_encoder_range(0U, 1U), WI_ERR_INVALID_ARG);
        EXPECT_EQ(scratch.unmap_encoder_range(0U, 1U), WI_ERR_INVALID_ARG);
        EXPECT_EQ(scratch.replace_slab_page(0U), WI_ERR_INVALID_ARG);
        EXPECT_TRUE(moved.valid());
        EXPECT_EQ(moved.slab_base_va(), orig_va);
        EXPECT_EQ(moved.reset(m_before_move), WI_OK);

        ScratchArena assigned;
        move_assign(assigned, moved);
        EXPECT_FALSE(moved.valid());
        EXPECT_TRUE(assigned.valid());
        assigned.reset_arena();
        EXPECT_FALSE(assigned.valid());
        EXPECT_EQ(res->in_use_pages(), 0U);
    }
    driver.expect_zero_leaks();
}

TEST(ScratchArenaTest, ReplaceSlabPageRollbackBlocksAllOperations) {
    // Regression (Critical #2): MemMap failure during replace_slab_page(0) rolls slab page 0 back
    // to ZeroPageRead (not poisoned). All subsequent operations must fail with that exact fault
    // status rather than handing out slices backed by the read-only Zero-Page.
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x51U)), WI_OK);
    {
        auto res = create_reservoir_or_fail(driver, 16ULL);
        ASSERT_NE(res, nullptr);
        auto out =
            ScratchArena::create(*res, quiescer,
                                 ScratchArenaConfig{.slab_bytes = 2ULL * kVmmPageBytes,
                                                    .encoder_region_bytes = 2ULL * kVmmPageBytes});
        ASSERT_TRUE(out.ok());
        ScratchArena scratch = std::move(*out.value);

        ASSERT_TRUE(scratch.alloc(256ULL).ok());
        const ScratchMark saved_mark = scratch.mark();
        ASSERT_EQ(scratch.map_encoder_range(0U, 1U), WI_OK);

        driver.inject_fault(VmmOp::MemMap, 1ULL, WI_ERR_OUT_OF_MEMORY);
        EXPECT_EQ(scratch.replace_slab_page(0U), WI_ERR_OUT_OF_MEMORY);
        EXPECT_FALSE(scratch.virtual_arena().is_poisoned());
        EXPECT_FALSE(scratch.virtual_arena().is_page_mapped(0U));
        EXPECT_EQ(driver.mapping_handle(scratch.slab_base_va()), res->zero_page_handle());
        EXPECT_EQ(driver.mapping_prot(scratch.slab_base_va()), VmmAccessProt::Read);

        const auto alloc_out = scratch.alloc(256ULL);
        EXPECT_FALSE(alloc_out.ok());
        EXPECT_EQ(alloc_out.status, WI_ERR_OUT_OF_MEMORY);
        EXPECT_EQ(scratch.reset(saved_mark), WI_ERR_OUT_OF_MEMORY);
        EXPECT_EQ(scratch.map_encoder_range(1U, 1U), WI_ERR_OUT_OF_MEMORY);
        EXPECT_EQ(scratch.unmap_encoder_range(0U, 1U), WI_ERR_OUT_OF_MEMORY);
        EXPECT_EQ(scratch.replace_slab_page(1U), WI_ERR_OUT_OF_MEMORY);
        EXPECT_EQ(scratch.replace_slab_page(0U), WI_ERR_OUT_OF_MEMORY);
    }
    driver.expect_zero_leaks();
}

TEST(ScratchArenaTest, PostPoisonEnforcementCreateFailureAndCrossArenaOverlaps) {
    // ScratchArena::create VA reserve failure -> returns driver error with zero leaks.
    {
        FakeVmmDriver driver;
        StreamQuiescer quiescer(driver.make_ops());
        {
            auto res = create_reservoir_or_fail(driver, 16ULL);
            ASSERT_NE(res, nullptr);
            driver.inject_fault(VmmOp::MemAddressReserve, 1ULL, WI_ERR_OUT_OF_MEMORY);
            const auto out = ScratchArena::create(
                *res, quiescer, make_scratch_cfg(2ULL * kVmmPageBytes, 2ULL * kVmmPageBytes));
            EXPECT_FALSE(out.ok());
            EXPECT_EQ(out.status, WI_ERR_OUT_OF_MEMORY);
        }
        driver.expect_zero_leaks();
    }

    // Cross-arena ScratchSlice::overlaps (same offset_bytes, disjoint VAs -> false) + Regression
    // (Major #5): post-poison enforcement across all ScratchArena operations + mark() == {0, 0}.
    {
        FakeVmmDriver driver;
        StreamQuiescer quiescer(driver.make_ops());
        {
            auto res = create_reservoir_or_fail(driver, 16ULL);
            ASSERT_NE(res, nullptr);
            auto out_a = ScratchArena::create(
                *res, quiescer, make_scratch_cfg(2ULL * kVmmPageBytes, 2ULL * kVmmPageBytes));
            auto out_b = ScratchArena::create(
                *res, quiescer, make_scratch_cfg(2ULL * kVmmPageBytes, 2ULL * kVmmPageBytes));
            ASSERT_TRUE(out_a.ok());
            ASSERT_TRUE(out_b.ok());
            ScratchArena scratch_a = std::move(*out_a.value);
            ScratchArena scratch_b = std::move(*out_b.value);

            const auto slice_a = scratch_a.alloc(256ULL);
            const auto slice_b = scratch_b.alloc(256ULL);
            ASSERT_TRUE(slice_a.ok() && slice_b.ok());
            EXPECT_EQ(slice_a.value->offset_bytes, slice_b.value->offset_bytes);
            EXPECT_NE(slice_a.value->va, slice_b.value->va);
            EXPECT_FALSE(slice_a.value->overlaps(*slice_b.value));
            EXPECT_FALSE(slice_b.value->overlaps(*slice_a.value));

            const ScratchMark saved_mark = scratch_a.mark();
            ASSERT_EQ(scratch_a.map_encoder_range(0U, 1U), WI_OK);
            const uint64_t used_before = scratch_a.used_bytes();

            // Poison scratch_a via encoder unmap MemMap(Zero) fault (slab remains RW).
            driver.inject_fault(VmmOp::MemMap, 1ULL, WI_ERR_OUT_OF_MEMORY);
            EXPECT_EQ(scratch_a.unmap_encoder_range(0U, 1U), WI_ERR_OUT_OF_MEMORY);
            ASSERT_TRUE(scratch_a.virtual_arena().is_poisoned());
            ASSERT_EQ(scratch_a.virtual_arena().poison_status(), WI_ERR_OUT_OF_MEMORY);

            const wi_status_t expected = scratch_a.virtual_arena().poison_status();
            const auto alloc_out = scratch_a.alloc(256ULL);
            EXPECT_FALSE(alloc_out.ok());
            EXPECT_EQ(alloc_out.status, expected);

            const ScratchMark poisoned_mark = scratch_a.mark();
            EXPECT_EQ(poisoned_mark.offset_bytes, 0ULL);
            EXPECT_EQ(poisoned_mark.token, 0ULL);
            EXPECT_EQ(scratch_a.used_bytes(), used_before);

            EXPECT_EQ(scratch_a.reset(saved_mark), expected);
            EXPECT_EQ(scratch_a.used_bytes(), used_before);
            EXPECT_EQ(scratch_a.map_encoder_range(1U, 1U), expected);
            EXPECT_EQ(scratch_a.unmap_encoder_range(0U, 1U), expected);
            EXPECT_EQ(scratch_a.replace_slab_page(0U), expected);
        }
        driver.expect_zero_leaks();
    }
}

} // namespace
} // namespace warpinfer
