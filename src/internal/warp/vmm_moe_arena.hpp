#pragma once

#include "warp/core/memory_governor.hpp"
#include "warp/vmm_arenas.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace warp {

enum class MoeBackingMode : uint8_t {
    FullResidentDirect = 0U,
    HybridPinned = 1U,
};

// Opaque handle tags (zero CUDA headers in libwarp_vmm_core.a).
struct MoeTransferContext;
struct MoeEvent;
using MoeEventHandle = MoeEvent*;

// Injectable transfer, slot-table upload, and completion-event hooks for MoeArena.
struct MoeTransferOps {
    MoeTransferContext* ctx = nullptr;

    warp_status_t (*copy_h2d_async)(MoeTransferContext* ctx, VmmDevicePtr dst_va,
                                    const std::byte* src_host, size_t bytes,
                                    VmmStreamHandle stream) noexcept = nullptr;
    warp_status_t (*copy_d2d_async)(MoeTransferContext* ctx, VmmDevicePtr dst_va,
                                    VmmDevicePtr src_va, size_t bytes,
                                    VmmStreamHandle stream) noexcept = nullptr;
    warp_status_t (*load_direct_to_vram)(MoeTransferContext* ctx, uint32_t layer, uint32_t expert,
                                         VmmDevicePtr dst_va, size_t bytes,
                                         VmmStreamHandle stream) noexcept = nullptr;
    warp_status_t (*upload_slot_table_async)(MoeTransferContext* ctx, VmmDevicePtr d_slot_table,
                                             const int32_t* host_slot_table, size_t count,
                                             VmmStreamHandle stream) noexcept = nullptr;
    warp_status_t (*record_event)(MoeTransferContext* ctx, VmmStreamHandle stream,
                                  MoeEventHandle* out_event) noexcept = nullptr;
    warp_status_t (*query_event)(MoeTransferContext* ctx, MoeEventHandle event,
                                 bool* out_done) noexcept = nullptr;
    warp_status_t (*destroy_event)(MoeTransferContext* ctx,
                                   MoeEventHandle event) noexcept = nullptr;
};

// Thin CUDA transfer/event adapter (implemented in libwarp_vmm.a / src/vmm/vmm_cuda.cu).
// Leaves `ctx` and `load_direct_to_vram` null so callers may attach an O_DIRECT loader hook.
[[nodiscard]] MoeTransferOps make_cuda_moe_transfer_ops() noexcept;

struct MoeArenaConfig {
    uint32_t num_layers = 0U;
    uint32_t num_experts = 0U;
    uint64_t blob_stride_bytes = 0ULL; // Must be > 0 and 4096-byte aligned (O_DIRECT invariant).
    MoeBackingMode backing_mode = MoeBackingMode::HybridPinned;
    const std::byte* host_experts_base = nullptr;
    uint64_t host_experts_bytes = 0ULL;
    VmmDevicePtr d_expert_slot_va = 0ULL;
    size_t min_pages = 0U;
    std::optional<size_t> max_pages = std::nullopt;
    float ewma_decay = 0.90F;
    float hysteresis_ratio = 1.15F;
    size_t max_in_flight_promotions = 4U;
    VmmStreamHandle default_compute_stream = nullptr;
    MoeTransferOps transfer_ops{};
};

// Compact hot-slot VA_MoE arena built over VirtualArena with keep_hottest() EWMA + hysteresis,
// tail retraction/expansion onto PROT_READ Zero-Page, async background promotion with quiesced
// step-boundary slot-table commits, and MemoryGovernor VramElasticMoE integration.
// Pure-CPU (zero CUDA linkage); non-movable for callback address stability.
class MoeArena {
    struct PrivateTag {};

  public:
    MoeArena(PrivateTag, VirtualArena arena, StreamQuiescer& quiescer, const MoeArenaConfig& config,
             size_t max_pages);
    ~MoeArena() noexcept;

    MoeArena(const MoeArena&) = delete;
    MoeArena& operator=(const MoeArena&) = delete;
    MoeArena(MoeArena&&) = delete;
    MoeArena& operator=(MoeArena&&) = delete;

    [[nodiscard]] static VmmOutcome<std::unique_ptr<MoeArena>>
    create(PhysicalPageReservoir& reservoir, StreamQuiescer& quiescer,
           const MoeArenaConfig& config);

    // Seeds hot slots from an offline [num_layers * num_experts] profile (or uniform when empty),
    // mapping `initial_pages` 2 MiB pages and populating the hottest slots [0 .. hot_count).
    [[nodiscard]] warp_status_t seed_from_profile(std::span<const float> frequencies,
                                                  size_t initial_pages,
                                                  VmmStreamHandle copy_stream = nullptr,
                                                  VmmStreamHandle compute_stream = nullptr);

    // Updates EWMA scores for BOTH hot and cold experts (thread-safe).
    [[nodiscard]] warp_status_t record_activations(std::span<const uint32_t> counts_per_expert);
    [[nodiscard]] warp_status_t
    record_layer_activations(uint32_t layer, std::span<const uint32_t> counts_per_expert);

    // Stages background promotions into free slots (or quiesced victim slots when
    // best_cold_score > worst_hot_score * hysteresis_ratio) on `copy_stream`.
    // Never publishes new experts in `expert_to_slot_` until `poll_and_commit_promotions()`.
    [[nodiscard]] VmmOutcome<size_t>
    submit_pending_promotions(VmmStreamHandle copy_stream,
                              VmmStreamHandle compute_stream = nullptr);

    // Polls completion events and atomically commits ready promotions into `expert_to_slot_` +
    // uploads `d_expert_slot` on `compute_stream` at a quiesced step/layer boundary.
    [[nodiscard]] VmmOutcome<size_t>
    poll_and_commit_promotions(VmmStreamHandle compute_stream = nullptr);

    // Tail retraction (evicts every slot >= cap_slots(target_pages) including boundary-straddling
    // slots, compacts hotter tail slots into interior holes when copy_d2d_async is provided,
    // cancels tail-targeting in-flight promotions, quiesces, and unmaps onto PROT_READ Zero-Page).
    [[nodiscard]] warp_status_t retract_tail_pages(size_t target_pages,
                                                   VmmStreamHandle compute_stream = nullptr);
    [[nodiscard]] warp_status_t expand_tail_pages(size_t target_pages);

    // GovernorArenaCallbacks targets (respects min_pages_ for borrow reclamation).
    [[nodiscard]] size_t reclaimable_pages() const noexcept;
    [[nodiscard]] size_t reclaim_pages(size_t max_pages);
    [[nodiscard]] warp_status_t set_page_cap(size_t new_cap_pages);

    [[nodiscard]] core::GovernorArenaDescriptor
    make_governor_descriptor(std::string arena_id, std::string owner_model_id);

    void set_d_expert_slot_va(VmmDevicePtr d_expert_slot_va) noexcept;
    void set_host_experts(const std::byte* base, uint64_t bytes) noexcept;

    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] VmmDevicePtr base_va() const noexcept;
    [[nodiscard]] size_t reserved_bytes() const noexcept;
    [[nodiscard]] size_t usable_bytes() const noexcept;
    [[nodiscard]] size_t total_virtual_pages() const noexcept;
    [[nodiscard]] size_t mapped_pages() const noexcept;
    [[nodiscard]] size_t min_pages() const noexcept;
    [[nodiscard]] size_t max_pages() const noexcept;

    [[nodiscard]] uint32_t num_layers() const noexcept { return num_layers_; }
    [[nodiscard]] uint32_t num_experts() const noexcept { return num_experts_; }
    [[nodiscard]] uint32_t total_experts() const noexcept { return total_experts_; }
    [[nodiscard]] uint64_t blob_stride_bytes() const noexcept { return blob_stride_bytes_; }
    [[nodiscard]] MoeBackingMode backing_mode() const noexcept { return backing_mode_; }
    [[nodiscard]] VmmDevicePtr d_expert_slot_va() const noexcept;
    [[nodiscard]] const MoeTransferOps& transfer_ops() const noexcept { return transfer_ops_; }

    [[nodiscard]] size_t cap_slots(size_t pages) const noexcept;
    [[nodiscard]] size_t slot_capacity() const noexcept;
    [[nodiscard]] size_t hot_expert_count() const noexcept;
    [[nodiscard]] size_t in_flight_promotion_count() const noexcept;
    [[nodiscard]] uint64_t eviction_count() const noexcept;
    [[nodiscard]] uint64_t promotion_commit_count() const noexcept;

    [[nodiscard]] int32_t expert_slot(uint32_t layer, uint32_t expert) const noexcept;
    [[nodiscard]] VmmDevicePtr expert_va(uint32_t layer, uint32_t expert) const noexcept;
    [[nodiscard]] VmmDevicePtr slot_va(size_t slot) const noexcept;
    [[nodiscard]] int32_t slot_expert(size_t slot) const noexcept;
    [[nodiscard]] float expert_score(uint32_t layer, uint32_t expert) const noexcept;
    [[nodiscard]] std::vector<int32_t> snapshot_slot_table() const;
    [[nodiscard]] const std::byte* host_expert_ptr(uint32_t layer, uint32_t expert) const noexcept;

    [[nodiscard]] const VirtualArena& virtual_arena() const noexcept { return arena_; }

  private:
    struct PendingPromotion {
        uint32_t expert_idx = 0U;
        size_t target_slot = 0U;
        MoeEventHandle event = nullptr;
    };

    [[nodiscard]] VmmStreamHandle resolve_compute_stream(VmmStreamHandle stream) const noexcept {
        return (stream != nullptr) ? stream : default_compute_stream_;
    }
    [[nodiscard]] bool is_slot_in_flight_transition(size_t slot) const noexcept;
    [[nodiscard]] bool is_expert_in_flight_transition(uint32_t expert_idx) const noexcept;
    [[nodiscard]] warp_status_t sync_stream_transition(VmmStreamHandle stream) const noexcept;
    [[nodiscard]] warp_status_t transfer_expert_to_slot_transition(uint32_t expert_idx, size_t slot,
                                                                   VmmStreamHandle stream) noexcept;
    [[nodiscard]] warp_status_t
    quiesced_upload_and_sync_transition(VmmDevicePtr d_slot_va,
                                        VmmStreamHandle compute_stream) noexcept;
    void cancel_promotions_transition(size_t min_slot_inclusive) noexcept;
    [[nodiscard]] warp_status_t retract_tail_pages_transition(size_t target_pages,
                                                              VmmStreamHandle compute_stream);

    // Guarded exclusively by transition_mu_ (never accessed by reader threads).
    VirtualArena arena_;
    StreamQuiescer* quiescer_ = nullptr;
    uint32_t num_layers_ = 0U;
    uint32_t num_experts_ = 0U;
    uint32_t total_experts_ = 0U;
    uint64_t blob_stride_bytes_ = 0ULL;
    MoeBackingMode backing_mode_ = MoeBackingMode::HybridPinned;
    float ewma_decay_ = 0.90F;
    float hysteresis_ratio_ = 1.15F;
    size_t max_in_flight_promotions_ = 4U;
    VmmStreamHandle default_compute_stream_ = nullptr;
    MoeTransferOps transfer_ops_{};
    VmmDevicePtr base_va_ = 0ULL;
    size_t reserved_bytes_ = 0U;
    size_t usable_bytes_ = 0U;
    size_t total_virtual_pages_ = 0U;

    // Lock order: transition_mu_ -> StreamQuiescer::gate_mu_ -> streams_mu_ -> reservoir.mu_.
    // state_mu_ is strictly a leaf mutex (never held across quiescer_, arena_, or transfer_ops_).
    mutable std::mutex transition_mu_;
    mutable std::mutex state_mu_;
    bool slot_table_dirty_ = false;
    std::vector<PendingPromotion> in_flight_;

    const std::byte* host_experts_base_ = nullptr;
    uint64_t host_experts_bytes_ = 0ULL;
    VmmDevicePtr d_expert_slot_va_ = 0ULL;
    size_t min_pages_ = 0U;
    size_t max_pages_ = 0U;
    size_t mapped_pages_ = 0U;
    size_t hot_expert_count_ = 0U;
    size_t in_flight_count_ = 0U;
    uint64_t eviction_count_ = 0ULL;
    uint64_t promotion_commit_count_ = 0ULL;
    std::vector<int32_t> expert_to_slot_;
    std::vector<int32_t> slot_to_expert_;
    std::vector<float> scores_;
};

// Double-buffered VA_Scratch prefill streaming helper (2 x batch_slots x blob_stride_bytes).
// Builds per-layer expert_ptrs[E] mixing resident VA_MoE VAs and transient streamed scratch VAs.
struct MoeStreamCopyItem {
    uint32_t layer = 0U;
    uint32_t expert = 0U;
    VmmDevicePtr dst_va = 0ULL;
    uint64_t host_byte_offset = 0ULL;
};

struct MoeStreamBatch {
    uint32_t bank = 0U; // 0 or 1
    std::vector<MoeStreamCopyItem> copies;
};

class MoePrefillStreamCoordinator {
  public:
    MoePrefillStreamCoordinator() noexcept = default;

    [[nodiscard]] static VmmOutcome<MoePrefillStreamCoordinator> create(VmmDevicePtr scratch_va,
                                                                        uint64_t scratch_bytes,
                                                                        uint64_t blob_stride_bytes,
                                                                        size_t batch_slots);

    [[nodiscard]] bool valid() const noexcept { return scratch_va_ != 0ULL && batch_slots_ > 0U; }
    [[nodiscard]] VmmDevicePtr bank_base_va(uint32_t bank) const noexcept;
    [[nodiscard]] VmmDevicePtr slot_va(uint32_t bank, size_t slot_in_bank) const noexcept;
    [[nodiscard]] size_t batch_slots() const noexcept { return batch_slots_; }
    [[nodiscard]] uint64_t blob_stride_bytes() const noexcept { return blob_stride_bytes_; }
    [[nodiscard]] uint64_t bank_bytes() const noexcept { return bank_bytes_; }

    // Partitions cold experts in `active_experts` (or all [0 .. num_experts) when empty) into
    // alternating bank 0/1 streaming batches of at most `batch_slots_` cold experts.
    [[nodiscard]] std::vector<MoeStreamBatch>
    plan_layer(const MoeArena& arena, uint32_t layer,
               std::span<const uint32_t> active_experts = {}) const;

    // Populates `out_expert_ptrs` (length == arena.num_experts()) with resident VA_MoE VAs and
    // transient streamed VA_Scratch VAs from `batch` (0ULL for experts neither resident nor in
    // `batch`).
    [[nodiscard]] warp_status_t
    build_expert_ptrs(const MoeArena& arena, uint32_t layer, const MoeStreamBatch& batch,
                      std::span<VmmDevicePtr> out_expert_ptrs) const noexcept;

    // Enqueues async copies (H2D for HybridPinned, O_DIRECT for FullResidentDirect) for `batch`.
    [[nodiscard]] warp_status_t enqueue_batch_copies(const MoeArena& arena,
                                                     const MoeStreamBatch& batch,
                                                     VmmStreamHandle copy_stream) const noexcept;

  private:
    VmmDevicePtr scratch_va_ = 0ULL;
    uint64_t blob_stride_bytes_ = 0ULL;
    uint64_t bank_bytes_ = 0ULL;
    size_t batch_slots_ = 0U;
};

} // namespace warp
