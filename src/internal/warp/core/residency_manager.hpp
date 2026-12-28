#pragma once

#include "warp.h"
#include "warp/host_memory.hpp"
#include "warp/noexcept_mutex_lock.hpp"
#include "warp/result.hpp"
#include "warp/vmm_arenas.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace warp::core {

class PipelineARuntime;

struct ResidencyOpsContext;

// Injectable transfer and host-memory ops table (zero CUDA headers in this interface).
struct ResidencyOps {
    ResidencyOpsContext* ctx = nullptr;

    warp_status_t (*quiesce_fn)(ResidencyOpsContext* ctx) noexcept = nullptr;
    warp_status_t (*copy_d2h_fn)(ResidencyOpsContext* ctx, std::byte* dst_host,
                                 VmmDevicePtr src_device_va, size_t bytes) noexcept = nullptr;
    warp_status_t (*copy_h2d_fn)(ResidencyOpsContext* ctx, VmmDevicePtr dst_device_va,
                                 const std::byte* src_host, size_t bytes) noexcept = nullptr;
    HostMlockedOutcome (*reserve_mlocked_fn)(ResidencyOpsContext* ctx, size_t bytes) = nullptr;
};

struct ResidencyCallbacks {
    std::function<warp_status_t()> on_before_park;
    std::function<void()> on_weights_parked;
    std::function<warp_status_t()> on_weights_reactivated;
};

// Safe unmap-only hook for elastic arenas (e.g., MoeArena) that manage their own VirtualArena
// metadata, slot tables, and in-flight promotions without double-parking into HostMlocked.
struct UnmapOnlyHook {
    std::function<size_t()> mapped_pages_fn;
    std::function<warp_status_t()> retract_all_fn;
};

struct ResidencyModelInfo {
    std::string model_id;
    warp_residency_t residency = WARP_RESIDENCY_UNLOADED;
    uint64_t vram_weights_bytes = 0ULL;
    uint64_t host_parked_bytes = 0ULL;
    uint64_t host_mlocked_bytes = 0ULL; // Non-zero only when is_mlocked == true.
    bool is_mlocked = false;
    bool parkable = false;
};

struct ResidencySummary {
    uint64_t active_host_parked_bytes = 0ULL;
    uint64_t peak_host_parked_bytes = 0ULL;
    uint64_t active_host_mlocked_bytes = 0ULL;
    uint64_t peak_host_mlocked_bytes = 0ULL;
};

// CUDA transfer engine backing ModelResidencyManager on GPU (implemented in residency_manager.cu).
// Uses direct cudaMemcpyAsync on unregistered HostMlocked buffers (Empirical Gate C winner:
// fastest unpark H2D, lowest L3 jitter, and 0 B extra CudaPinned staging overhead).
class CudaResidencyTransfer {
  public:
    [[nodiscard]] static Result<std::unique_ptr<CudaResidencyTransfer>>
    create(PipelineARuntime& runtime);

    [[nodiscard]] static Result<std::unique_ptr<CudaResidencyTransfer>>
    create(StreamQuiescer& quiescer, int device_index = 0);

    ~CudaResidencyTransfer() noexcept;

    CudaResidencyTransfer(const CudaResidencyTransfer&) = delete;
    CudaResidencyTransfer& operator=(const CudaResidencyTransfer&) = delete;
    CudaResidencyTransfer(CudaResidencyTransfer&&) = delete;
    CudaResidencyTransfer& operator=(CudaResidencyTransfer&&) = delete;

    [[nodiscard]] ResidencyOps make_ops() noexcept;

    [[nodiscard]] warp_status_t quiesce() noexcept;
    [[nodiscard]] warp_status_t copy_d2h(std::byte* dst_host, VmmDevicePtr src_device_va,
                                         size_t bytes) noexcept;
    [[nodiscard]] warp_status_t copy_h2d(VmmDevicePtr dst_device_va, const std::byte* src_host,
                                         size_t bytes) noexcept;

  private:
    struct Impl;
    struct ImplDeleter {
        void operator()(Impl* ptr) const noexcept;
    };

    explicit CudaResidencyTransfer(std::unique_ptr<Impl, ImplDeleter> impl) noexcept;

    std::unique_ptr<Impl, ImplDeleter> impl_;
};

namespace detail {

[[nodiscard]] inline warp_status_t retract_unmap_only_hooks(std::span<const UnmapOnlyHook> hooks) {
    for (const UnmapOnlyHook& hook : hooks) {
        if (const warp_status_t st = hook.retract_all_fn(); st != WARP_OK) {
            return st;
        }
    }
    return WARP_OK;
}

inline void retract_all_unmap_only_hooks_best_effort(std::span<const UnmapOnlyHook> hooks) {
    for (const UnmapOnlyHook& hook : hooks) {
        size_t prev = hook.mapped_pages_fn();
        while (prev > 0U) {
            const warp_status_t st = hook.retract_all_fn();
            const size_t cur = hook.mapped_pages_fn();
            if (st == WARP_OK || cur >= prev) {
                break;
            }
            prev = cur;
        }
    }
}

} // namespace detail

// Manages VRAM_ACTIVE <-> RAM_PARKED <-> UNLOADED transitions over one or more VirtualArenas
// packed contiguously into a single unregistered HostMlocked block per model.
// Thread-safe for concurrent state queries while transitions execute sequentially.
class ModelResidencyManager {
  public:
    explicit ModelResidencyManager(const ResidencyOps& ops = {}) noexcept : ops_(ops) {}
    ~ModelResidencyManager() noexcept { clear(); }

    ModelResidencyManager(const ModelResidencyManager&) = delete;
    ModelResidencyManager& operator=(const ModelResidencyManager&) = delete;
    ModelResidencyManager(ModelResidencyManager&&) = delete;
    ModelResidencyManager& operator=(ModelResidencyManager&&) = delete;

    [[nodiscard]] warp_status_t register_model(std::string model_id,
                                               std::vector<VirtualArena*> arenas,
                                               uint64_t vram_weights_bytes,
                                               ResidencyCallbacks callbacks = {},
                                               std::vector<UnmapOnlyHook> unmap_only_hooks = {}) {
        if (model_id.empty()) {
            return WARP_ERR_INVALID_ARG;
        }
        for (size_t i = 0U; i < arenas.size(); ++i) {
            if (arenas[i] == nullptr) {
                return WARP_ERR_INVALID_ARG;
            }
            for (size_t j = i + 1U; j < arenas.size(); ++j) {
                if (arenas[i] == arenas[j]) {
                    return WARP_ERR_INVALID_ARG;
                }
            }
        }
        for (const UnmapOnlyHook& hook : unmap_only_hooks) {
            if (!hook.mapped_pages_fn || !hook.retract_all_fn) {
                return WARP_ERR_INVALID_ARG;
            }
        }
        const std::scoped_lock locks(transition_mu_, state_mu_);
        if (entries_.contains(model_id)) {
            return WARP_ERR_INVALID_ARG;
        }
        ModelEntry entry{};
        entry.model_id = model_id;
        entry.arenas = std::move(arenas);
        entry.unmap_only_hooks = std::move(unmap_only_hooks);
        entry.vram_weights_bytes = vram_weights_bytes;
        entry.residency = WARP_RESIDENCY_VRAM_ACTIVE;
        entry.callbacks = std::move(callbacks);
        entries_.try_emplace(std::move(model_id), std::move(entry));
        return WARP_OK;
    }

    [[nodiscard]] warp_status_t register_model(std::string model_id, VirtualArena* arena,
                                               uint64_t vram_weights_bytes,
                                               ResidencyCallbacks callbacks = {}) {
        std::vector<VirtualArena*> arenas;
        if (arena != nullptr) {
            arenas.push_back(arena);
        }
        return register_model(std::move(model_id), std::move(arenas), vram_weights_bytes,
                              std::move(callbacks));
    }

    [[nodiscard]] warp_status_t update_model_arenas(std::string_view model_id,
                                                    std::vector<VirtualArena*> arenas) {
        for (size_t i = 0U; i < arenas.size(); ++i) {
            if (arenas[i] == nullptr) {
                return WARP_ERR_INVALID_ARG;
            }
            for (size_t j = i + 1U; j < arenas.size(); ++j) {
                if (arenas[i] == arenas[j]) {
                    return WARP_ERR_INVALID_ARG;
                }
            }
        }
        const std::scoped_lock locks(transition_mu_, state_mu_);
        const auto it = entries_.find(model_id);
        if (it == entries_.end()) {
            return WARP_ERR_NOT_FOUND;
        }
        if (it->second.residency != WARP_RESIDENCY_VRAM_ACTIVE) {
            return WARP_ERR_INVALID_ARG;
        }
        it->second.arenas = std::move(arenas);
        return WARP_OK;
    }

    [[nodiscard]] warp_status_t set_residency(std::string_view model_id,
                                              warp_residency_t target_residency,
                                              uint32_t in_flight_requests) {
        switch (target_residency) {
        case WARP_RESIDENCY_RAM_PARKED:
            return park(model_id, in_flight_requests);
        case WARP_RESIDENCY_VRAM_ACTIVE:
            return unpark(model_id);
        case WARP_RESIDENCY_UNLOADED:
            return prepare_unload(model_id, in_flight_requests);
        default:
            return WARP_ERR_INVALID_ARG;
        }
    }

    [[nodiscard]] warp_status_t park(std::string_view model_id, uint32_t in_flight_requests) {
        const std::scoped_lock transition_lock(transition_mu_);

        ParkSnapshot snap{};
        if (const warp_status_t st = snapshot_for_park(model_id, in_flight_requests, snap);
            st != WARP_OK) {
            return st;
        }
        if (snap.already_parked) {
            return WARP_OK;
        }

        std::vector<size_t> unmap_only_pages_before;
        unmap_only_pages_before.reserve(snap.unmap_only_hooks.size());
        for (const UnmapOnlyHook& hook : snap.unmap_only_hooks) {
            unmap_only_pages_before.push_back(hook.mapped_pages_fn());
        }

        HostMlockedBlock parked;
        if (const warp_status_t st = prepare_and_copy_park_backup(snap.arenas, parked);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t bp_st = snap.on_before_park ? snap.on_before_park() : WARP_OK;
            bp_st != WARP_OK) {
            parked.reset();
            return bp_st;
        }
        if (!snap.arenas.empty()) {
            if (const warp_status_t unmap_st = unmap_arenas_for_park(snap.arenas);
                unmap_st != WARP_OK) {
                return handle_park_unmap_failure(model_id, snap.arenas, snap.unmap_only_hooks,
                                                 snap.on_parked, std::move(parked), unmap_st);
            }
        }
        if (!snap.unmap_only_hooks.empty()) {
            if (const warp_status_t uo_st = detail::retract_unmap_only_hooks(snap.unmap_only_hooks);
                uo_st != WARP_OK) {
                return handle_unmap_only_park_failure(model_id, snap.arenas, snap.unmap_only_hooks,
                                                      unmap_only_pages_before, snap.on_parked,
                                                      std::move(parked), uo_st);
            }
        }

        if (snap.on_parked) {
            snap.on_parked();
        }
        if (!snap.arenas.empty()) {
            commit_parked_state(model_id, std::move(parked));
        } else {
            commit_unmap_only_parked_state(model_id);
        }
        return WARP_OK;
    }

    [[nodiscard]] warp_status_t unpark(std::string_view model_id) {
        const std::scoped_lock transition_lock(transition_mu_);

        std::vector<VirtualArena*> arenas;
        std::vector<UnmapOnlyHook> unmap_only_hooks;
        const std::byte* parked_data = nullptr;
        size_t parked_logical_bytes = 0U;
        std::function<warp_status_t()> on_reactivated;
        {
            const std::scoped_lock state_lock(state_mu_);
            const auto it = entries_.find(model_id);
            if (it == entries_.end()) {
                return WARP_ERR_NOT_FOUND;
            }
            const ModelEntry& entry = it->second;
            if (entry.residency == WARP_RESIDENCY_VRAM_ACTIVE) {
                return WARP_OK;
            }
            if (entry.residency != WARP_RESIDENCY_RAM_PARKED) {
                return WARP_ERR_INVALID_ARG;
            }
            if (entry.arenas.empty() && entry.unmap_only_hooks.empty()) {
                return WARP_ERR_INTERNAL;
            }
            if (!entry.arenas.empty() &&
                (!entry.parked_block.has_value() || !static_cast<bool>(*entry.parked_block))) {
                return WARP_ERR_INTERNAL;
            }
            arenas = entry.arenas;
            unmap_only_hooks = entry.unmap_only_hooks;
            if (!arenas.empty()) {
                parked_data = entry.parked_block->data();
                parked_logical_bytes = entry.parked_block->logical_size();
            }
            on_reactivated = entry.callbacks.on_weights_reactivated;
        }

        if (!arenas.empty()) {
            size_t total_bytes = 0U;
            if (const warp_status_t st =
                    compute_arenas_total_bytes(arenas, false, WARP_ERR_INTERNAL, total_bytes);
                st != WARP_OK) {
                return st;
            }
            if (parked_logical_bytes < total_bytes) {
                return WARP_ERR_INTERNAL;
            }
            if (ops_.copy_h2d_fn == nullptr) {
                return WARP_ERR_UNSUPPORTED;
            }

            if (const warp_status_t map_st = map_all_arenas(arenas); map_st != WARP_OK) {
                return map_st;
            }
            if (const warp_status_t copy_st = copy_arenas_h2d(arenas, parked_data);
                copy_st != WARP_OK) {
                return copy_st;
            }
        }
        if (const warp_status_t react_st = on_reactivated ? on_reactivated() : WARP_OK;
            react_st != WARP_OK) {
            unmap_all_mapped_pages(arenas);
            detail::retract_all_unmap_only_hooks_best_effort(unmap_only_hooks);
            return react_st;
        }

        release_parked_and_commit_active(model_id);
        return WARP_OK;
    }

    [[nodiscard]] warp_status_t prepare_unload(std::string_view model_id,
                                               uint32_t in_flight_requests) {
        const std::scoped_lock transition_lock(transition_mu_);
        {
            const std::scoped_lock state_lock(state_mu_);
            if (!entries_.contains(model_id)) {
                return WARP_ERR_NOT_FOUND;
            }
            if (in_flight_requests > 0U) {
                return WARP_ERR_BUSY;
            }
        }

        if (ops_.quiesce_fn != nullptr) {
            (void)ops_.quiesce_fn(ops_.ctx);
        }

        HostMlockedBlock to_release;
        {
            const std::scoped_lock state_lock(state_mu_);
            const auto it = entries_.find(model_id);
            if (it->second.parked_block.has_value()) {
                to_release = std::move(*it->second.parked_block);
                it->second.parked_block.reset();
            }
        }
        to_release.reset();

        {
            const std::scoped_lock state_lock(state_mu_);
            const auto it = entries_.find(model_id);
            active_host_parked_bytes_ =
                sat_sub_u64(active_host_parked_bytes_, it->second.host_parked_bytes);
            active_host_mlocked_bytes_ =
                sat_sub_u64(active_host_mlocked_bytes_, it->second.host_mlocked_bytes);
            entries_.erase(it);
        }
        return WARP_OK;
    }

    void clear() noexcept {
        const NoexceptMutexLock transition_lock(transition_mu_);
        EntryMap drained;
        {
            const NoexceptMutexLock state_lock(state_mu_);
            drained.swap(entries_);
            active_host_parked_bytes_ = 0ULL;
            active_host_mlocked_bytes_ = 0ULL;
        }
        for (auto& [id, entry] : drained) {
            (void)id;
            if (entry.parked_block.has_value()) {
                entry.parked_block->reset();
            }
        }
    }

    [[nodiscard]] std::optional<ResidencyModelInfo> query(std::string_view model_id) const {
        const std::scoped_lock state_lock(state_mu_);
        const auto it = entries_.find(model_id);
        if (it == entries_.end()) {
            return std::nullopt;
        }
        const ModelEntry& entry = it->second;
        return ResidencyModelInfo{
            .model_id = entry.model_id,
            .residency = entry.residency,
            .vram_weights_bytes =
                (entry.residency == WARP_RESIDENCY_VRAM_ACTIVE) ? entry.vram_weights_bytes : 0ULL,
            .host_parked_bytes = entry.host_parked_bytes,
            .host_mlocked_bytes = entry.host_mlocked_bytes,
            .is_mlocked = entry.is_mlocked,
            .parkable = !entry.arenas.empty() || !entry.unmap_only_hooks.empty(),
        };
    }

    [[nodiscard]] std::optional<warp_residency_t> residency(std::string_view model_id) const {
        const std::scoped_lock state_lock(state_mu_);
        const auto it = entries_.find(model_id);
        if (it == entries_.end()) {
            return std::nullopt;
        }
        return it->second.residency;
    }

    [[nodiscard]] ResidencySummary summary() const {
        const std::scoped_lock state_lock(state_mu_);
        return ResidencySummary{
            .active_host_parked_bytes = active_host_parked_bytes_,
            .peak_host_parked_bytes = peak_host_parked_bytes_,
            .active_host_mlocked_bytes = active_host_mlocked_bytes_,
            .peak_host_mlocked_bytes = peak_host_mlocked_bytes_,
        };
    }

    [[nodiscard]] size_t model_count() const {
        const std::scoped_lock state_lock(state_mu_);
        return entries_.size();
    }

  private:
    struct ParkSnapshot {
        std::vector<VirtualArena*> arenas;
        std::vector<UnmapOnlyHook> unmap_only_hooks;
        std::function<warp_status_t()> on_before_park;
        std::function<void()> on_parked;
        bool already_parked = false;
    };

    [[nodiscard]] warp_status_t snapshot_for_park(std::string_view model_id,
                                                  uint32_t in_flight_requests,
                                                  ParkSnapshot& out) const {
        const std::scoped_lock state_lock(state_mu_);
        const auto it = entries_.find(model_id);
        if (it == entries_.end()) {
            return WARP_ERR_NOT_FOUND;
        }
        const ModelEntry& entry = it->second;
        if (entry.residency == WARP_RESIDENCY_RAM_PARKED) {
            out.already_parked = true;
            return WARP_OK;
        }
        if (entry.residency != WARP_RESIDENCY_VRAM_ACTIVE) {
            return WARP_ERR_INVALID_ARG;
        }
        if (entry.arenas.empty() && entry.unmap_only_hooks.empty()) {
            return WARP_ERR_UNSUPPORTED;
        }
        if (in_flight_requests > 0U) {
            return WARP_ERR_BUSY;
        }
        out.arenas = entry.arenas;
        out.unmap_only_hooks = entry.unmap_only_hooks;
        out.on_before_park = entry.callbacks.on_before_park;
        out.on_parked = entry.callbacks.on_weights_parked;
        return WARP_OK;
    }

    [[nodiscard]] warp_status_t prepare_and_copy_park_backup(std::span<VirtualArena* const> arenas,
                                                             HostMlockedBlock& out_parked) const {
        size_t total_bytes = 0U;
        if (!arenas.empty()) {
            if (const warp_status_t st =
                    compute_arenas_total_bytes(arenas, true, WARP_ERR_INVALID_ARG, total_bytes);
                st != WARP_OK) {
                return st;
            }
            if (ops_.copy_d2h_fn == nullptr || ops_.reserve_mlocked_fn == nullptr) {
                return WARP_ERR_UNSUPPORTED;
            }
        }
        if (const warp_status_t q_st =
                (ops_.quiesce_fn != nullptr) ? ops_.quiesce_fn(ops_.ctx) : WARP_OK;
            q_st != WARP_OK) {
            return q_st;
        }
        if (arenas.empty()) {
            return WARP_OK;
        }
        if (const warp_status_t res_st = reserve_parked_block(total_bytes, out_parked);
            res_st != WARP_OK) {
            return res_st;
        }
        if (const warp_status_t copy_st = copy_arenas_d2h(arenas, out_parked.data());
            copy_st != WARP_OK) {
            out_parked.reset();
            return copy_st;
        }
        return WARP_OK;
    }

    [[nodiscard]] static warp_status_t
    compute_arenas_total_bytes(std::span<VirtualArena* const> arenas, bool require_fully_mapped,
                               warp_status_t invalid_status, size_t& out_total_bytes) noexcept {
        out_total_bytes = 0U;
        for (const VirtualArena* arena : arenas) {
            if (arena == nullptr || !arena->valid() || arena->usable_pages() == 0U) {
                return invalid_status;
            }
            if (require_fully_mapped && arena->mapped_pages() != arena->usable_pages()) {
                return invalid_status;
            }
            const size_t arena_bytes = arena->usable_bytes();
            if (arena_bytes > std::numeric_limits<size_t>::max() - out_total_bytes) {
                return invalid_status;
            }
            out_total_bytes += arena_bytes;
        }
        return WARP_OK;
    }

    [[nodiscard]] warp_status_t reserve_parked_block(size_t total_bytes,
                                                     HostMlockedBlock& out_block) const {
        HostMlockedOutcome reserve_out = ops_.reserve_mlocked_fn(ops_.ctx, total_bytes);
        if (!reserve_out.ok()) {
            return (reserve_out.status != WARP_OK) ? reserve_out.status : WARP_ERR_OUT_OF_MEMORY;
        }
        HostMlockedBlock parked = std::move(*reserve_out.block);
        if (!static_cast<bool>(parked) || parked.logical_size() < total_bytes) {
            parked.reset();
            return WARP_ERR_INTERNAL;
        }
        out_block = std::move(parked);
        return WARP_OK;
    }

    [[nodiscard]] warp_status_t copy_arenas_d2h(std::span<VirtualArena* const> arenas,
                                                std::byte* dst) const noexcept {
        size_t offset = 0U;
        for (const VirtualArena* arena : arenas) {
            const size_t arena_bytes = arena->usable_bytes();
            if (const warp_status_t copy_st =
                    ops_.copy_d2h_fn(ops_.ctx, dst + offset, arena->base_va(), arena_bytes);
                copy_st != WARP_OK) {
                return copy_st;
            }
            offset += arena_bytes;
        }
        return WARP_OK;
    }

    [[nodiscard]] static warp_status_t
    unmap_arenas_for_park(std::span<VirtualArena* const> arenas) {
        for (VirtualArena* arena : arenas) {
            if (const warp_status_t unmap_st = arena->unmap_range(0U, arena->usable_pages());
                unmap_st != WARP_OK) {
                return unmap_st;
            }
        }
        return WARP_OK;
    }

    [[nodiscard]] static warp_status_t map_arena_fully(VirtualArena& arena) {
        const size_t usable_pages = arena.usable_pages();
        const size_t mapped = arena.mapped_pages();
        if (mapped >= usable_pages) {
            return WARP_OK;
        }
        if (mapped == 0U) {
            return arena.map_range(0U, usable_pages);
        }
        std::vector<size_t> unmapped_pages;
        unmapped_pages.reserve(usable_pages - mapped);
        for (size_t p = 0U; p < usable_pages; ++p) {
            if (!arena.is_page_mapped(p)) {
                unmapped_pages.push_back(p);
            }
        }
        return arena.map_pages(unmapped_pages);
    }

    [[nodiscard]] static warp_status_t map_all_arenas(std::span<VirtualArena* const> arenas) {
        for (VirtualArena* arena : arenas) {
            if (const warp_status_t map_st = map_arena_fully(*arena); map_st != WARP_OK) {
                unmap_all_mapped_pages(arenas);
                return map_st;
            }
        }
        return WARP_OK;
    }

    [[nodiscard]] warp_status_t copy_arenas_h2d(std::span<VirtualArena* const> arenas,
                                                const std::byte* src) const {
        size_t offset = 0U;
        for (const VirtualArena* arena : arenas) {
            const size_t arena_bytes = arena->usable_bytes();
            if (const warp_status_t copy_st =
                    ops_.copy_h2d_fn(ops_.ctx, arena->base_va(), src + offset, arena_bytes);
                copy_st != WARP_OK) {
                unmap_all_mapped_pages(arenas);
                return copy_st;
            }
            offset += arena_bytes;
        }
        return WARP_OK;
    }

    void release_parked_and_commit_active(std::string_view model_id) {
        // Release HostMlocked (munlock strictly before munmap) before marking VRAM_ACTIVE so VmLck
        // reconciles to 0 before any caller observes the active state.
        HostMlockedBlock to_release;
        uint64_t released_parked_bytes = 0ULL;
        uint64_t released_mlocked_bytes = 0ULL;
        {
            const std::scoped_lock state_lock(state_mu_);
            ModelEntry& entry = entries_.find(model_id)->second;
            if (entry.parked_block.has_value()) {
                to_release = std::move(*entry.parked_block);
                entry.parked_block.reset();
            }
            released_parked_bytes = entry.host_parked_bytes;
            released_mlocked_bytes = entry.host_mlocked_bytes;
        }
        to_release.reset();

        {
            const std::scoped_lock state_lock(state_mu_);
            ModelEntry& entry = entries_.find(model_id)->second;
            entry.residency = WARP_RESIDENCY_VRAM_ACTIVE;
            entry.host_parked_bytes = 0ULL;
            entry.host_mlocked_bytes = 0ULL;
            entry.is_mlocked = false;
            active_host_parked_bytes_ =
                sat_sub_u64(active_host_parked_bytes_, released_parked_bytes);
            active_host_mlocked_bytes_ =
                sat_sub_u64(active_host_mlocked_bytes_, released_mlocked_bytes);
        }
    }

    static void unmap_all_mapped_pages(std::span<VirtualArena* const> arenas) {
        for (VirtualArena* arena : arenas) {
            if (arena == nullptr || !arena->valid() || arena->mapped_pages() == 0U) {
                continue;
            }
            if (arena->mapped_pages() == arena->usable_pages()) {
                (void)arena->unmap_range(0U, arena->usable_pages());
                continue;
            }
            std::vector<size_t> mapped_pages;
            mapped_pages.reserve(arena->mapped_pages());
            for (size_t p = 0U; p < arena->usable_pages(); ++p) {
                if (arena->is_page_mapped(p)) {
                    mapped_pages.push_back(p);
                }
            }
            if (!mapped_pages.empty()) {
                (void)arena->unmap_pages(mapped_pages);
            }
        }
    }

    [[nodiscard]] warp_status_t
    handle_park_unmap_failure(std::string_view model_id, std::span<VirtualArena* const> arenas,
                              std::span<const UnmapOnlyHook> unmap_only_hooks,
                              const std::function<void()>& on_parked, HostMlockedBlock parked,
                              warp_status_t unmap_st) {
        // Only discard the HostMlocked backup and remain VRAM_ACTIVE when zero pages were
        // unmapped across all arenas. If any page was already unmapped/zeroed, preserve the intact
        // HostMlocked backup, notify the model, best-effort unmap remaining pages, and transition
        // to RAM_PARKED so a subsequent unpark() can restore bit-exact weights cleanly.
        bool any_unmapped = false;
        for (const VirtualArena* arena : arenas) {
            if (arena->mapped_pages() < arena->usable_pages()) {
                any_unmapped = true;
                break;
            }
        }
        if (!any_unmapped) {
            parked.reset();
            return unmap_st;
        }
        if (on_parked) {
            on_parked();
        }
        unmap_all_mapped_pages(arenas);
        detail::retract_all_unmap_only_hooks_best_effort(unmap_only_hooks);
        commit_parked_state(model_id, std::move(parked));
        return unmap_st;
    }

    [[nodiscard]] warp_status_t handle_unmap_only_park_failure(
        std::string_view model_id, std::span<VirtualArena* const> arenas,
        std::span<const UnmapOnlyHook> unmap_only_hooks, std::span<const size_t> pages_before,
        const std::function<void()>& on_parked, HostMlockedBlock parked, warp_status_t uo_st) {
        bool any_unmapped = !arenas.empty();
        if (!any_unmapped) {
            for (size_t i = 0U; i < unmap_only_hooks.size(); ++i) {
                if (unmap_only_hooks[i].mapped_pages_fn() < pages_before[i]) {
                    any_unmapped = true;
                    break;
                }
            }
        }
        if (!any_unmapped) {
            return uo_st;
        }
        if (on_parked) {
            on_parked();
        }
        detail::retract_all_unmap_only_hooks_best_effort(unmap_only_hooks);
        if (!arenas.empty()) {
            commit_parked_state(model_id, std::move(parked));
        } else {
            commit_unmap_only_parked_state(model_id);
        }
        return uo_st;
    }

    void commit_unmap_only_parked_state(std::string_view model_id) {
        const std::scoped_lock state_lock(state_mu_);
        ModelEntry& entry = entries_.find(model_id)->second;
        entry.parked_block.reset();
        entry.residency = WARP_RESIDENCY_RAM_PARKED;
        entry.host_parked_bytes = 0ULL;
        entry.host_mlocked_bytes = 0ULL;
        entry.is_mlocked = false;
    }

    void commit_parked_state(std::string_view model_id, HostMlockedBlock parked) {
        const auto parked_bytes = static_cast<uint64_t>(parked.mapped_size());
        const bool locked = parked.is_mlocked();
        const uint64_t mlocked_bytes = locked ? parked_bytes : 0ULL;
        const std::scoped_lock state_lock(state_mu_);
        ModelEntry& entry = entries_.find(model_id)->second;
        entry.parked_block = std::move(parked);
        entry.residency = WARP_RESIDENCY_RAM_PARKED;
        entry.host_parked_bytes = parked_bytes;
        entry.host_mlocked_bytes = mlocked_bytes;
        entry.is_mlocked = locked;
        active_host_parked_bytes_ += parked_bytes;
        peak_host_parked_bytes_ = std::max(peak_host_parked_bytes_, active_host_parked_bytes_);
        active_host_mlocked_bytes_ += mlocked_bytes;
        peak_host_mlocked_bytes_ = std::max(peak_host_mlocked_bytes_, active_host_mlocked_bytes_);
    }

    struct StringViewHash {
        using is_transparent = void;

        [[nodiscard]] size_t operator()(std::string_view sv) const noexcept {
            return std::hash<std::string_view>{}(sv);
        }
    };

    struct ModelEntry {
        std::string model_id;
        std::vector<VirtualArena*> arenas;
        std::vector<UnmapOnlyHook> unmap_only_hooks;
        uint64_t vram_weights_bytes = 0ULL;
        warp_residency_t residency = WARP_RESIDENCY_VRAM_ACTIVE;
        uint64_t host_parked_bytes = 0ULL;
        uint64_t host_mlocked_bytes = 0ULL;
        bool is_mlocked = false;
        ResidencyCallbacks callbacks;
        std::optional<HostMlockedBlock> parked_block;
    };

    using EntryMap = std::unordered_map<std::string, ModelEntry, StringViewHash, std::equal_to<>>;

    ResidencyOps ops_{};
    mutable std::mutex transition_mu_;
    mutable std::mutex state_mu_;
    EntryMap entries_;
    uint64_t active_host_parked_bytes_ = 0ULL;
    uint64_t peak_host_parked_bytes_ = 0ULL;
    uint64_t active_host_mlocked_bytes_ = 0ULL;
    uint64_t peak_host_mlocked_bytes_ = 0ULL;
};

} // namespace warp::core
