#pragma once

#include "warp/gdn/gdn_types.hpp"
#include "warp/vmm_arenas.hpp"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace warp::gdn {

struct GdnStatePoolConfig {
    GdnConfig layer_cfg{};
    int n_layers = 0;
    int max_slots = 0;
    int initial_active_slots = 0;
    int max_spec_steps = kGdnMaxSpecWindow;
};

struct GdnStatePoolMetrics {
    int n_layers = 0;
    int max_slots = 0;
    int active_slots = 0;
    int in_use_slots = 0;
    int max_spec_steps = 0;
    uint64_t slot_bytes = 0ULL;
    size_t slot_pages = 0U;
    size_t commit_pages = 0U;
    size_t mapped_pages = 0U;
    uint64_t vram_bytes = 0ULL;
};

namespace detail {

// Metadata & arena snapshot guarded by GdnStatePool::mu_.
struct GdnPoolState {
    VmmDevicePtr base_va = 0ULL;
    size_t usable_pages = 0U;
    size_t mapped_pages = 0U;
    bool arena_poisoned = false;
    bool parked = false;
    warp_status_t arena_poison_status = WARP_OK;
    GdnStatePoolConfig cfg{};
    GdnLayerGeometry geom{};
    int active_slots = 0;
    int in_use_slots = 0;
    uint64_t slot_bytes = 0ULL;
    size_t slot_pages = 0U;
    size_t commit_start_page = 0U;
    size_t commit_pages = 0U;
    warp_status_t pool_fault_status = WARP_OK;
    std::vector<uint8_t> slot_in_use;
};

} // namespace detail

// Thread-safe GDN VMM slot pool over a single direct 2 MiB VirtualArena:
//   [0, slot_pages)                                   : 1 CheckpointDeferral slot (always RW)
//   [slot_pages, (1 + max_slots) * slot_pages)        : max_slots live slots (active_slots RW)
//   [commit_start_page, commit_start_page + commit_p) : commit-replay buffer [slot, layer, step]
//                                                       (RW if spec > 0; step innermost)
//   [usable_pages, usable_pages + 1)                  : PROT_READ Zero-Page trailing guard
//
// Lock hierarchy (strictly acyclic with StreamQuiescer::ExecutionGuard):
//   resize_mu_ -> StreamQuiescer::gate_mu_ -> mu_
// Hot-path acquire/release/VA lookups take only mu_ (never held across VMM quiesce calls).
class GdnStatePool {
  public:
    GdnStatePool() noexcept = default;
    ~GdnStatePool() noexcept;

    GdnStatePool(const GdnStatePool&) = delete;
    GdnStatePool& operator=(const GdnStatePool&) = delete;
    GdnStatePool(GdnStatePool&& other) noexcept;
    GdnStatePool& operator=(GdnStatePool&& other) noexcept;

    [[nodiscard]] static VmmOutcome<GdnStatePool> create(PhysicalPageReservoir& reservoir,
                                                         StreamQuiescer& quiescer,
                                                         const GdnStatePoolConfig& cfg);

    [[nodiscard]] VmmOutcome<int> acquire_slot();
    [[nodiscard]] warp_status_t release_slot(int slot_id) noexcept;
    [[nodiscard]] warp_status_t resize_slots(int new_active_slots);
    [[nodiscard]] warp_status_t park_all();
    [[nodiscard]] warp_status_t unpark_all();

    void reset() noexcept;

    [[nodiscard]] VmmOutcome<VmmDevicePtr> slot_state_va(int slot_id, int layer_idx) const noexcept;
    [[nodiscard]] VmmOutcome<VmmDevicePtr> slot_conv_va(int slot_id, int layer_idx) const noexcept;
    [[nodiscard]] VmmOutcome<VmmDevicePtr> deferral_state_va(int layer_idx) const noexcept;
    [[nodiscard]] VmmOutcome<VmmDevicePtr> deferral_conv_va(int layer_idx) const noexcept;
    [[nodiscard]] VmmOutcome<VmmDevicePtr> commit_row_va(int slot_id, int step_idx,
                                                         int layer_idx) const noexcept;

    [[nodiscard]] VmmDevicePtr deferral_base_va() const noexcept;
    [[nodiscard]] VmmDevicePtr slot_base_va(int slot_id) const noexcept;
    [[nodiscard]] VmmDevicePtr commit_base_va() const noexcept;
    [[nodiscard]] VmmDevicePtr guard_page_va() const noexcept;

    [[nodiscard]] int active_slots() const noexcept;
    [[nodiscard]] uint64_t slot_bytes() const noexcept;
    [[nodiscard]] GdnStatePoolMetrics metrics() const noexcept;
    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] explicit operator bool() const noexcept { return valid(); }
    [[nodiscard]] bool is_parked() const noexcept;
    [[nodiscard]] bool is_poisoned() const noexcept;
    [[nodiscard]] warp_status_t poison_status() const noexcept;
    [[nodiscard]] GdnConfig config() const noexcept;
    [[nodiscard]] GdnLayerGeometry geometry() const noexcept;

  private:
    mutable std::mutex resize_mu_;
    mutable std::mutex mu_;
    VirtualArena arena_; // Guarded exclusively by resize_mu_.
    detail::GdnPoolState state_{};
};

} // namespace warp::gdn
