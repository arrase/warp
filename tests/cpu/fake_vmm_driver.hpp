#pragma once

#include "warp.h"
#include "warp/host_memory.hpp"
#include "warp/vmm_reservoir.hpp"

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace warp::vmm_test {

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

[[nodiscard]] constexpr size_t op_index(VmmOp op) noexcept {
    return static_cast<size_t>(op);
}

[[nodiscard]] inline VmmStreamHandle make_stream(uintptr_t tag) noexcept {
    return reinterpret_cast<VmmStreamHandle>(tag);
}

template <typename T> [[nodiscard]] inline T steal(T& src) noexcept {
    return std::move(src);
}

template <typename T> inline void move_assign(T& dst, T& src) noexcept {
    dst = std::move(src);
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
    void inject_fault(VmmOp op, uint64_t fail_on_call_number, warp_status_t status) {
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
        warp_status_t status = WARP_ERR_CUDA;
    };

    static FakeVmmDriver* self_from(VmmDriverContext* ctx) noexcept {
        return reinterpret_cast<FakeVmmDriver*>(ctx);
    }

    template <typename Fn> static warp_status_t invoke_noexcept(Fn&& fn) noexcept {
        try {
            return fn();
        } catch (...) {
            return WARP_ERR_INTERNAL;
        }
    }

    static warp_status_t thunk_query_vmm_support(VmmDriverContext* ctx, int device,
                                                 bool* out_supported) noexcept {
        return invoke_noexcept([ctx, device, out_supported]() {
            return self_from(ctx)->query_vmm_support(device, out_supported);
        });
    }

    static warp_status_t thunk_get_allocation_granularity(VmmDriverContext* ctx, int device,
                                                          size_t* out_granularity) noexcept {
        return invoke_noexcept([ctx, device, out_granularity]() {
            return self_from(ctx)->get_allocation_granularity(device, out_granularity);
        });
    }

    static warp_status_t thunk_mem_get_info(VmmDriverContext* ctx, int device,
                                            uint64_t* out_free_bytes,
                                            uint64_t* out_total_bytes) noexcept {
        return invoke_noexcept([ctx, device, out_free_bytes, out_total_bytes]() {
            return self_from(ctx)->mem_get_info(device, out_free_bytes, out_total_bytes);
        });
    }

    static warp_status_t thunk_mem_create(VmmDriverContext* ctx, int device, size_t bytes,
                                          VmmPhysHandle* out_handle) noexcept {
        return invoke_noexcept([ctx, device, bytes, out_handle]() {
            return self_from(ctx)->mem_create(device, bytes, out_handle);
        });
    }

    static warp_status_t thunk_mem_release(VmmDriverContext* ctx, VmmPhysHandle handle) noexcept {
        return invoke_noexcept([ctx, handle]() { return self_from(ctx)->mem_release(handle); });
    }

    static warp_status_t thunk_mem_address_reserve(VmmDriverContext* ctx, size_t bytes,
                                                   size_t alignment,
                                                   VmmDevicePtr* out_va) noexcept {
        return invoke_noexcept([ctx, bytes, alignment, out_va]() {
            return self_from(ctx)->mem_address_reserve(bytes, alignment, out_va);
        });
    }

    static warp_status_t thunk_mem_address_free(VmmDriverContext* ctx, VmmDevicePtr va,
                                                size_t bytes) noexcept {
        return invoke_noexcept(
            [ctx, va, bytes]() { return self_from(ctx)->mem_address_free(va, bytes); });
    }

    static warp_status_t thunk_mem_map(VmmDriverContext* ctx, VmmDevicePtr va, size_t bytes,
                                       size_t offset, VmmPhysHandle handle) noexcept {
        return invoke_noexcept([ctx, va, bytes, offset, handle]() {
            return self_from(ctx)->mem_map(va, bytes, offset, handle);
        });
    }

    static warp_status_t thunk_mem_unmap(VmmDriverContext* ctx, VmmDevicePtr va,
                                         size_t bytes) noexcept {
        return invoke_noexcept([ctx, va, bytes]() { return self_from(ctx)->mem_unmap(va, bytes); });
    }

    static warp_status_t thunk_mem_set_access(VmmDriverContext* ctx, int device, VmmDevicePtr va,
                                              size_t bytes, VmmAccessProt prot) noexcept {
        return invoke_noexcept([ctx, device, va, bytes, prot]() {
            return self_from(ctx)->mem_set_access(device, va, bytes, prot);
        });
    }

    static warp_status_t thunk_mem_get_access(VmmDriverContext* ctx, int device, VmmDevicePtr va,
                                              VmmAccessProt* out_prot) noexcept {
        return invoke_noexcept([ctx, device, va, out_prot]() {
            return self_from(ctx)->mem_get_access(device, va, out_prot);
        });
    }

    static warp_status_t thunk_mem_memset_async(VmmDriverContext* ctx, VmmDevicePtr va, int value,
                                                size_t bytes, VmmStreamHandle stream) noexcept {
        return invoke_noexcept([ctx, va, value, bytes, stream]() {
            return self_from(ctx)->mem_memset_async(va, value, bytes, stream);
        });
    }

    static warp_status_t thunk_mem_memcpy_h2d_async(VmmDriverContext* ctx, VmmDevicePtr dst_va,
                                                    const std::byte* src_host, size_t bytes,
                                                    VmmStreamHandle stream) noexcept {
        return invoke_noexcept([ctx, dst_va, src_host, bytes, stream]() {
            return self_from(ctx)->mem_memcpy_h2d_async(dst_va, src_host, bytes, stream);
        });
    }

    static warp_status_t thunk_stream_synchronize(VmmDriverContext* ctx,
                                                  VmmStreamHandle stream) noexcept {
        return invoke_noexcept(
            [ctx, stream]() { return self_from(ctx)->stream_synchronize(stream); });
    }

    warp_status_t check_fault_locked(VmmOp op) {
        auto& rules = faults_[op_index(op)];
        warp_status_t triggered = WARP_OK;
        std::vector<FaultRule> remaining;
        remaining.reserve(rules.size());
        for (FaultRule rule : rules) {
            if (rule.remaining_calls == 0ULL) {
                continue;
            }
            --rule.remaining_calls;
            if (rule.remaining_calls == 0ULL && triggered == WARP_OK) {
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

    warp_status_t query_vmm_support(int /*device*/, bool* out_supported) {
        const std::lock_guard<std::mutex> lock(mu_);
        events_.emplace_back("QueryVmmSupport");
        if (const warp_status_t st = check_fault_locked(VmmOp::QueryVmmSupport); st != WARP_OK) {
            return st;
        }
        if (out_supported == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }
        *out_supported = vmm_supported_;
        return WARP_OK;
    }

    warp_status_t get_allocation_granularity(int /*device*/, size_t* out_granularity) {
        const std::lock_guard<std::mutex> lock(mu_);
        events_.emplace_back("GetGranularity");
        if (const warp_status_t st = check_fault_locked(VmmOp::GetAllocationGranularity);
            st != WARP_OK) {
            return st;
        }
        if (out_granularity == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }
        *out_granularity = min_granularity_;
        return WARP_OK;
    }

    warp_status_t mem_get_info(int /*device*/, uint64_t* out_free_bytes,
                               uint64_t* out_total_bytes) {
        const std::lock_guard<std::mutex> lock(mu_);
        events_.emplace_back("MemGetInfo");
        if (const warp_status_t st = check_fault_locked(VmmOp::MemGetInfo); st != WARP_OK) {
            return st;
        }
        if (out_free_bytes == nullptr || out_total_bytes == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }
        *out_free_bytes = vram_free_bytes_;
        *out_total_bytes = vram_total_bytes_;
        return WARP_OK;
    }

    warp_status_t mem_create(int /*device*/, size_t bytes, VmmPhysHandle* out_handle) {
        const std::lock_guard<std::mutex> lock(mu_);
        ++create_calls_;
        events_.emplace_back("Create");
        if (const warp_status_t st = check_fault_locked(VmmOp::MemCreate); st != WARP_OK) {
            return st;
        }
        if (out_handle == nullptr || bytes == 0U || min_granularity_ == 0U ||
            (bytes % min_granularity_) != 0U) {
            return WARP_ERR_INVALID_ARG;
        }
        if (next_create_handle_override_.has_value()) {
            const VmmPhysHandle forced = *next_create_handle_override_;
            next_create_handle_override_.reset();
            if (forced != 0ULL) {
                live_phys_handles_.try_emplace(forced, PhysAlloc{.size = bytes, .zeroed = false});
            }
            *out_handle = forced;
            return WARP_OK;
        }
        const VmmPhysHandle handle = next_handle_++;
        live_phys_handles_.try_emplace(handle, PhysAlloc{.size = bytes, .zeroed = false});
        vram_free_bytes_ = sat_sub_u64(vram_free_bytes_, bytes);
        *out_handle = handle;
        return WARP_OK;
    }

    warp_status_t mem_release(VmmPhysHandle handle) {
        const std::lock_guard<std::mutex> lock(mu_);
        ++release_calls_;
        events_.emplace_back("Release");
        if (const warp_status_t st = check_fault_locked(VmmOp::MemRelease); st != WARP_OK) {
            return st;
        }
        const auto it = live_phys_handles_.find(handle);
        if (it == live_phys_handles_.end()) {
            return WARP_ERR_INVALID_ARG;
        }
        vram_free_bytes_ += it->second.size;
        live_phys_handles_.erase(it);
        return WARP_OK;
    }

    warp_status_t mem_address_reserve(size_t bytes, size_t alignment, VmmDevicePtr* out_va) {
        const std::lock_guard<std::mutex> lock(mu_);
        ++reserve_calls_;
        events_.emplace_back("Reserve");
        if (const warp_status_t st = check_fault_locked(VmmOp::MemAddressReserve); st != WARP_OK) {
            return st;
        }
        if (out_va == nullptr || bytes == 0U || alignment == 0U ||
            !std::has_single_bit(alignment) || (bytes % kVmmPageBytes) != 0U) {
            return WARP_ERR_INVALID_ARG;
        }
        if (next_reserve_va_override_.has_value()) {
            const VmmDevicePtr forced = *next_reserve_va_override_;
            next_reserve_va_override_.reset();
            last_reserve_alignment_ = alignment;
            if (forced != 0ULL) {
                live_va_reservations_.try_emplace(forced, bytes);
            }
            *out_va = forced;
            return WARP_OK;
        }
        const uint64_t va = align_up_u64(next_va_cursor_, alignment);
        if (va > std::numeric_limits<uint64_t>::max() - bytes) {
            return WARP_ERR_OUT_OF_MEMORY;
        }
        last_reserve_alignment_ = alignment;
        live_va_reservations_.try_emplace(va, bytes);
        // Leave a 2 MiB unreserved gap so distinct VA arenas are strictly non-adjacent.
        const uint64_t end = va + bytes;
        next_va_cursor_ = (end <= std::numeric_limits<uint64_t>::max() - kVmmPageBytes)
                              ? (end + kVmmPageBytes)
                              : end;
        *out_va = va;
        return WARP_OK;
    }

    warp_status_t mem_address_free(VmmDevicePtr va, size_t bytes) {
        const std::lock_guard<std::mutex> lock(mu_);
        ++free_calls_;
        events_.emplace_back("Free");
        if (const warp_status_t st = check_fault_locked(VmmOp::MemAddressFree); st != WARP_OK) {
            return st;
        }
        const auto it = live_va_reservations_.find(va);
        if (it == live_va_reservations_.end() || it->second != bytes) {
            return WARP_ERR_INVALID_ARG;
        }
        if (has_overlapping_mapping_locked(va, bytes)) {
            return WARP_ERR_CUDA;
        }
        live_va_reservations_.erase(it);
        return WARP_OK;
    }

    warp_status_t mem_map(VmmDevicePtr va, size_t bytes, size_t offset, VmmPhysHandle handle) {
        const std::lock_guard<std::mutex> lock(mu_);
        ++map_calls_;
        events_.emplace_back("Map");
        if (const warp_status_t st = check_fault_locked(VmmOp::MemMap); st != WARP_OK) {
            return st;
        }
        if (bytes == 0U || (va % kVmmPageBytes) != 0ULL || (bytes % kVmmPageBytes) != 0U ||
            va > std::numeric_limits<uint64_t>::max() - bytes) {
            return WARP_ERR_INVALID_ARG;
        }
        const auto phys_it = live_phys_handles_.find(handle);
        if (phys_it == live_phys_handles_.end() || offset > phys_it->second.size ||
            bytes > phys_it->second.size - offset) {
            return WARP_ERR_INVALID_ARG;
        }
        if (!is_inside_live_reservation_locked(va, bytes)) {
            return WARP_ERR_INVALID_ARG;
        }
        if (has_overlapping_mapping_locked(va, bytes)) {
            return WARP_ERR_CUDA;
        }
        if (bytes != kVmmPageBytes) {
            all_single_page_mappings_ = false;
        }
        active_mappings_.try_emplace(
            va, Mapping{.size = bytes, .handle = handle, .prot = VmmAccessProt::None});
        return WARP_OK;
    }

    warp_status_t mem_unmap(VmmDevicePtr va, size_t bytes) {
        const std::lock_guard<std::mutex> lock(mu_);
        ++unmap_calls_;
        events_.emplace_back("Unmap");
        if (const warp_status_t st = check_fault_locked(VmmOp::MemUnmap); st != WARP_OK) {
            return st;
        }
        const auto it = active_mappings_.find(va);
        if (it == active_mappings_.end() || it->second.size != bytes) {
            return WARP_ERR_CUDA;
        }
        active_mappings_.erase(it);
        return WARP_OK;
    }

    warp_status_t mem_set_access(int /*device*/, VmmDevicePtr va, size_t bytes,
                                 VmmAccessProt prot) {
        const std::lock_guard<std::mutex> lock(mu_);
        ++set_access_calls_;
        events_.emplace_back("SetAccess");
        if (const warp_status_t st = check_fault_locked(VmmOp::MemSetAccess); st != WARP_OK) {
            return st;
        }
        if (bytes == 0U || (va % kVmmPageBytes) != 0ULL || (bytes % kVmmPageBytes) != 0U ||
            va > std::numeric_limits<uint64_t>::max() - bytes) {
            return WARP_ERR_INVALID_ARG;
        }
        const size_t page_count = bytes / kVmmPageBytes;
        for (size_t i = 0U; i < page_count; ++i) {
            const VmmDevicePtr page_va = va + (static_cast<uint64_t>(i) * kVmmPageBytes);
            const auto it = active_mappings_.find(page_va);
            if (it == active_mappings_.end() || it->second.size != kVmmPageBytes) {
                return WARP_ERR_CUDA;
            }
        }
        for (size_t i = 0U; i < page_count; ++i) {
            const VmmDevicePtr page_va = va + (static_cast<uint64_t>(i) * kVmmPageBytes);
            active_mappings_.at(page_va).prot = prot;
        }
        return WARP_OK;
    }

    warp_status_t mem_get_access(int /*device*/, VmmDevicePtr va, VmmAccessProt* out_prot) {
        const std::lock_guard<std::mutex> lock(mu_);
        ++get_access_calls_;
        events_.emplace_back("GetAccess");
        if (const warp_status_t st = check_fault_locked(VmmOp::MemGetAccess); st != WARP_OK) {
            return st;
        }
        if (out_prot == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }
        for (const auto& [m_va, m] : active_mappings_) {
            if (va >= m_va && va < m_va + m.size) {
                *out_prot = m.prot;
                return WARP_OK;
            }
        }
        if (is_inside_live_reservation_locked(va, 1U)) {
            *out_prot = VmmAccessProt::None;
            return WARP_OK;
        }
        return WARP_ERR_INVALID_ARG;
    }

    warp_status_t mem_memset_async(VmmDevicePtr va, int value, size_t bytes,
                                   VmmStreamHandle stream) {
        const std::lock_guard<std::mutex> lock(mu_);
        ++memset_calls_;
        events_.emplace_back("Memset");
        if (const warp_status_t st = check_fault_locked(VmmOp::MemMemsetAsync); st != WARP_OK) {
            return st;
        }
        if (bytes == 0U || va > std::numeric_limits<uint64_t>::max() - bytes) {
            return WARP_ERR_INVALID_ARG;
        }
        const auto it = active_mappings_.find(va);
        if (it == active_mappings_.end() || it->second.size < bytes ||
            it->second.prot != VmmAccessProt::ReadWrite) {
            return WARP_ERR_CUDA;
        }
        last_memset_stream_ = stream;
        if (value == 0 && bytes == it->second.size) {
            if (live_phys_handles_.contains(it->second.handle)) {
                pending_zero_fills_.push_back(
                    PendingZero{.stream = stream, .handle = it->second.handle});
            }
        }
        return WARP_OK;
    }

    warp_status_t mem_memcpy_h2d_async(VmmDevicePtr dst_va, const std::byte* src_host, size_t bytes,
                                       VmmStreamHandle stream) {
        const std::lock_guard<std::mutex> lock(mu_);
        ++memcpy_h2d_calls_;
        events_.emplace_back("MemcpyH2D");
        if (const warp_status_t st = check_fault_locked(VmmOp::MemMemcpyH2dAsync); st != WARP_OK) {
            return st;
        }
        if (dst_va == 0ULL || (bytes > 0U && src_host == nullptr)) {
            return WARP_ERR_INVALID_ARG;
        }
        std::vector<std::byte> buf(bytes);
        if (bytes > 0U) {
            std::memcpy(buf.data(), src_host, bytes);
        }
        h2d_copies_[dst_va] = std::move(buf);
        last_memcpy_stream_ = stream;
        return WARP_OK;
    }

    warp_status_t stream_synchronize(VmmStreamHandle stream) {
        const std::lock_guard<std::mutex> lock(mu_);
        ++sync_calls_;
        events_.emplace_back("StreamSync");
        synced_streams_.push_back(stream);
        if (const warp_status_t st = check_fault_locked(VmmOp::StreamSynchronize); st != WARP_OK) {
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
        return WARP_OK;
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

[[nodiscard]] inline std::unique_ptr<PhysicalPageReservoir> create_reservoir_or_fail(
    FakeVmmDriver& driver, uint64_t max_pages, uint64_t desktop_reserve_bytes = 0ULL,
    PinnedMmuBytesProvider pinned_provider = {}, VmmStreamHandle init_stream = nullptr) {
    PhysicalPageReservoirConfig cfg;
    cfg.max_pages = max_pages;
    cfg.desktop_reserve_bytes = desktop_reserve_bytes;
    cfg.pinned_mmu_vram_bytes_provider = std::move(pinned_provider);
    cfg.init_stream = init_stream;
    auto out = PhysicalPageReservoir::create(driver.make_ops(), std::move(cfg));
    EXPECT_TRUE(out.ok()) << "reservoir create failed: status=" << warp_status_name(out.status)
                          << " err=" << out.error;
    return out.ok() ? std::move(*out.value) : nullptr;
}

} // namespace warp::vmm_test
