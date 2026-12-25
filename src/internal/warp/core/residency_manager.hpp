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
#include <memory>
#include <mutex>
#include <optional>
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
    std::function<void()> on_weights_parked;
    std::function<warp_status_t()> on_weights_reactivated;
};

struct ResidencyModelInfo {
    std::string model_id;
    warp_residency_t residency = WARP_RESIDENCY_UNLOADED;
    uint64_t vram_weights_bytes = 0ULL;
    uint64_t host_mlocked_bytes = 0ULL;
    bool is_mlocked = false;
    bool parkable = false;
};

struct ResidencySummary {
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

// Manages VRAM_ACTIVE <-> RAM_PARKED <-> UNLOADED transitions over VirtualArena + HostMlocked.
// Thread-safe for concurrent state queries while transitions execute sequentially.
class ModelResidencyManager {
  public:
    explicit ModelResidencyManager(const ResidencyOps& ops = {}) noexcept : ops_(ops) {}
    ~ModelResidencyManager() noexcept { clear(); }

    ModelResidencyManager(const ModelResidencyManager&) = delete;
    ModelResidencyManager& operator=(const ModelResidencyManager&) = delete;
    ModelResidencyManager(ModelResidencyManager&&) = delete;
    ModelResidencyManager& operator=(ModelResidencyManager&&) = delete;

    [[nodiscard]] warp_status_t register_model(std::string model_id, VirtualArena* arena,
                                               uint64_t vram_weights_bytes,
                                               ResidencyCallbacks callbacks = {}) {
        if (model_id.empty()) {
            return WARP_ERR_INVALID_ARG;
        }
        const std::scoped_lock locks(transition_mu_, state_mu_);
        if (entries_.contains(model_id)) {
            return WARP_ERR_INVALID_ARG;
        }
        ModelEntry entry{};
        entry.model_id = model_id;
        entry.arena = arena;
        entry.vram_weights_bytes = vram_weights_bytes;
        entry.residency = WARP_RESIDENCY_VRAM_ACTIVE;
        entry.callbacks = std::move(callbacks);
        entries_.try_emplace(std::move(model_id), std::move(entry));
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

        VirtualArena* arena = nullptr;
        std::function<void()> on_parked;
        {
            const std::scoped_lock state_lock(state_mu_);
            const auto it = entries_.find(model_id);
            if (it == entries_.end()) {
                return WARP_ERR_NOT_FOUND;
            }
            const ModelEntry& entry = it->second;
            if (entry.residency == WARP_RESIDENCY_RAM_PARKED) {
                return WARP_OK;
            }
            if (entry.residency != WARP_RESIDENCY_VRAM_ACTIVE) {
                return WARP_ERR_INVALID_ARG;
            }
            if (entry.arena == nullptr) {
                return WARP_ERR_UNSUPPORTED;
            }
            if (in_flight_requests > 0U) {
                return WARP_ERR_BUSY;
            }
            arena = entry.arena;
            on_parked = entry.callbacks.on_weights_parked;
        }

        if (!arena->valid() || arena->usable_pages() == 0U ||
            arena->mapped_pages() != arena->usable_pages()) {
            return WARP_ERR_INVALID_ARG;
        }
        if (ops_.copy_d2h_fn == nullptr || ops_.reserve_mlocked_fn == nullptr) {
            return WARP_ERR_UNSUPPORTED;
        }

        if (ops_.quiesce_fn != nullptr) {
            if (const warp_status_t q_st = ops_.quiesce_fn(ops_.ctx); q_st != WARP_OK) {
                return q_st;
            }
        }

        const size_t arena_bytes = arena->usable_bytes();
        HostMlockedOutcome reserve_out = ops_.reserve_mlocked_fn(ops_.ctx, arena_bytes);
        if (!reserve_out.ok()) {
            return (reserve_out.status != WARP_OK) ? reserve_out.status : WARP_ERR_OUT_OF_MEMORY;
        }
        HostMlockedBlock parked = std::move(*reserve_out.block);

        if (const warp_status_t copy_st =
                ops_.copy_d2h_fn(ops_.ctx, parked.data(), arena->base_va(), arena_bytes);
            copy_st != WARP_OK) {
            parked.reset();
            return copy_st;
        }

        if (const warp_status_t unmap_st = arena->unmap_range(0U, arena->usable_pages());
            unmap_st != WARP_OK) {
            return handle_park_unmap_failure(model_id, *arena, on_parked, std::move(parked),
                                             unmap_st);
        }

        if (on_parked) {
            on_parked();
        }

        commit_parked_state(model_id, std::move(parked));
        return WARP_OK;
    }

    [[nodiscard]] warp_status_t unpark(std::string_view model_id) {
        const std::scoped_lock transition_lock(transition_mu_);

        VirtualArena* arena = nullptr;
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
            if (entry.arena == nullptr || !entry.parked_block.has_value() ||
                !static_cast<bool>(*entry.parked_block)) {
                return WARP_ERR_INTERNAL;
            }
            arena = entry.arena;
            parked_data = entry.parked_block->data();
            parked_logical_bytes = entry.parked_block->logical_size();
            on_reactivated = entry.callbacks.on_weights_reactivated;
        }

        if (!arena->valid() || arena->usable_pages() == 0U ||
            parked_logical_bytes < arena->usable_bytes()) {
            return WARP_ERR_INTERNAL;
        }
        if (ops_.copy_h2d_fn == nullptr) {
            return WARP_ERR_UNSUPPORTED;
        }

        const size_t usable_pages = arena->usable_pages();
        const size_t arena_bytes = arena->usable_bytes();

        if (arena->mapped_pages() == 0U) {
            if (const warp_status_t map_st = arena->map_range(0U, usable_pages);
                map_st != WARP_OK) {
                return map_st;
            }
        } else if (arena->mapped_pages() < usable_pages) {
            std::vector<size_t> unmapped_pages;
            unmapped_pages.reserve(usable_pages - arena->mapped_pages());
            for (size_t p = 0U; p < usable_pages; ++p) {
                if (!arena->is_page_mapped(p)) {
                    unmapped_pages.push_back(p);
                }
            }
            if (const warp_status_t map_st = arena->map_pages(unmapped_pages); map_st != WARP_OK) {
                return map_st;
            }
        }

        if (const warp_status_t copy_st =
                ops_.copy_h2d_fn(ops_.ctx, arena->base_va(), parked_data, arena_bytes);
            copy_st != WARP_OK) {
            (void)arena->unmap_range(0U, usable_pages);
            return copy_st;
        }

        if (on_reactivated) {
            if (const warp_status_t react_st = on_reactivated(); react_st != WARP_OK) {
                (void)arena->unmap_range(0U, usable_pages);
                return react_st;
            }
        }

        // Release HostMlocked (munlock strictly before munmap) before marking VRAM_ACTIVE so VmLck
        // reconciles to 0 before any caller observes the active state.
        HostMlockedBlock to_release;
        uint64_t released_bytes = 0ULL;
        {
            const std::scoped_lock state_lock(state_mu_);
            ModelEntry& entry = entries_.find(model_id)->second;
            if (entry.parked_block.has_value()) {
                to_release = std::move(*entry.parked_block);
                entry.parked_block.reset();
            }
            released_bytes = entry.host_mlocked_bytes;
        }
        to_release.reset();

        {
            const std::scoped_lock state_lock(state_mu_);
            ModelEntry& entry = entries_.find(model_id)->second;
            entry.residency = WARP_RESIDENCY_VRAM_ACTIVE;
            entry.host_mlocked_bytes = 0ULL;
            entry.is_mlocked = false;
            active_host_mlocked_bytes_ = sat_sub_u64(active_host_mlocked_bytes_, released_bytes);
        }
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
        uint64_t released_bytes = 0ULL;
        {
            const std::scoped_lock state_lock(state_mu_);
            const auto it = entries_.find(model_id);
            if (it == entries_.end()) {
                return WARP_ERR_NOT_FOUND;
            }
            if (it->second.parked_block.has_value()) {
                to_release = std::move(*it->second.parked_block);
                it->second.parked_block.reset();
            }
            released_bytes = it->second.host_mlocked_bytes;
            active_host_mlocked_bytes_ = sat_sub_u64(active_host_mlocked_bytes_, released_bytes);
            entries_.erase(it);
        }
        to_release.reset();
        return WARP_OK;
    }

    void clear() noexcept {
        const NoexceptMutexLock transition_lock(transition_mu_);
        EntryMap drained;
        {
            const NoexceptMutexLock state_lock(state_mu_);
            drained.swap(entries_);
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
            .host_mlocked_bytes = entry.host_mlocked_bytes,
            .is_mlocked = entry.is_mlocked,
            .parkable = (entry.arena != nullptr),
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
            .active_host_mlocked_bytes = active_host_mlocked_bytes_,
            .peak_host_mlocked_bytes = peak_host_mlocked_bytes_,
        };
    }

    [[nodiscard]] size_t model_count() const {
        const std::scoped_lock state_lock(state_mu_);
        return entries_.size();
    }

  private:
    [[nodiscard]] warp_status_t handle_park_unmap_failure(std::string_view model_id,
                                                          VirtualArena& arena,
                                                          const std::function<void()>& on_parked,
                                                          HostMlockedBlock parked,
                                                          warp_status_t unmap_st) {
        // Only discard the HostMlocked backup and remain VRAM_ACTIVE when zero pages were
        // unmapped. If any page was already unmapped/zeroed, preserve the intact HostMlocked
        // backup, notify the model, best-effort unmap remaining pages, and transition to
        // RAM_PARKED so a subsequent unpark() can restore bit-exact weights cleanly.
        if (arena.mapped_pages() == arena.usable_pages()) {
            parked.reset();
            return unmap_st;
        }
        if (on_parked) {
            on_parked();
        }
        std::vector<size_t> remaining_pages;
        remaining_pages.reserve(arena.mapped_pages());
        for (size_t p = 0U; p < arena.usable_pages(); ++p) {
            if (arena.is_page_mapped(p)) {
                remaining_pages.push_back(p);
            }
        }
        if (!remaining_pages.empty()) {
            (void)arena.unmap_pages(remaining_pages);
        }
        commit_parked_state(model_id, std::move(parked));
        return unmap_st;
    }

    void commit_parked_state(std::string_view model_id, HostMlockedBlock parked) {
        const auto parked_bytes = static_cast<uint64_t>(parked.mapped_size());
        const bool locked = parked.is_mlocked();
        const std::scoped_lock state_lock(state_mu_);
        ModelEntry& entry = entries_.find(model_id)->second;
        entry.parked_block = std::move(parked);
        entry.residency = WARP_RESIDENCY_RAM_PARKED;
        entry.host_mlocked_bytes = parked_bytes;
        entry.is_mlocked = locked;
        active_host_mlocked_bytes_ += parked_bytes;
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
        VirtualArena* arena = nullptr;
        uint64_t vram_weights_bytes = 0ULL;
        warp_residency_t residency = WARP_RESIDENCY_VRAM_ACTIVE;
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
    uint64_t active_host_mlocked_bytes_ = 0ULL;
    uint64_t peak_host_mlocked_bytes_ = 0ULL;
};

} // namespace warp::core
