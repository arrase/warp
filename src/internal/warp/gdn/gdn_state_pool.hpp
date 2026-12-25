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
    [[nodiscard]] int in_use_slots() const noexcept;
    [[nodiscard]] int max_slots() const noexcept;
    [[nodiscard]] int n_layers() const noexcept;
    [[nodiscard]] int max_spec_steps() const noexcept;
    [[nodiscard]] uint64_t slot_bytes() const noexcept;
    [[nodiscard]] size_t slot_pages() const noexcept;
    [[nodiscard]] size_t commit_pages() const noexcept;
    [[nodiscard]] size_t mapped_pages() const noexcept;
    [[nodiscard]] uint64_t vram_bytes() const noexcept;
    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] explicit operator bool() const noexcept { return valid(); }
    [[nodiscard]] bool is_poisoned() const noexcept;
    [[nodiscard]] warp_status_t poison_status() const noexcept;
    [[nodiscard]] GdnConfig config() const noexcept;
    [[nodiscard]] GdnLayerGeometry geometry() const noexcept;

  private:
    [[nodiscard]] warp_status_t check_ready_locked() const noexcept;
    [[nodiscard]] VmmDevicePtr page_va_locked(size_t page_idx) const noexcept;
    [[nodiscard]] VmmDevicePtr slot_base_va_locked(int slot_id) const noexcept;
    void sync_arena_snapshot_locked() noexcept;
    void move_fields_from_locked(GdnStatePool& other) noexcept;
    void clear_metadata_locked() noexcept;

    mutable std::mutex resize_mu_;
    mutable std::mutex mu_;
    VirtualArena arena_; // Guarded exclusively by resize_mu_.

    // Metadata & arena snapshot fields guarded by mu_.
    VmmDevicePtr base_va_ = 0ULL;
    size_t usable_pages_ = 0U;
    size_t mapped_pages_ = 0U;
    bool arena_poisoned_ = false;
    warp_status_t arena_poison_status_ = WARP_OK;
    GdnConfig layer_cfg_{};
    GdnLayerGeometry geom_{};
    int n_layers_ = 0;
    int max_slots_ = 0;
    int active_slots_ = 0;
    int in_use_slots_ = 0;
    int max_spec_steps_ = 0;
    uint64_t slot_bytes_ = 0ULL;
    size_t slot_pages_ = 0U;
    size_t commit_start_page_ = 0U;
    size_t commit_pages_ = 0U;
    warp_status_t pool_fault_status_ = WARP_OK;
    std::vector<uint8_t> slot_in_use_;
};

} // namespace warp::gdn
