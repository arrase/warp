#include "warp/vmm_moe_arena.hpp"

#include "vmm_internal.hpp"
#include "warp/noexcept_mutex_lock.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace warp {

struct detail::MoeArenaTransitionAccess {
    struct Ctx {
        VirtualArena& arena;
        StreamQuiescer* quiescer;
        const detail::MoeArenaConfigState& cfg;
        std::mutex& state_mu;
        bool& slot_table_dirty;
        std::vector<detail::MoePendingPromotion>& in_flight;
        detail::MoeArenaRuntimeState& state;
    };

    [[nodiscard]] static Ctx make(MoeArena& self) noexcept {
        return Ctx{
            .arena = self.arena_,
            .quiescer = self.quiescer_,
            .cfg = self.cfg_,
            .state_mu = self.state_mu_,
            .slot_table_dirty = self.slot_table_dirty_,
            .in_flight = self.in_flight_,
            .state = self.state_,
        };
    }
};

namespace {

using TransitionCtx = detail::MoeArenaTransitionAccess::Ctx;

struct SlotRange {
    size_t begin = 0U;
    size_t end = 0U;
};

struct PlannedSwap {
    uint32_t cold_expert = 0U;
    uint32_t victim_expert = 0U;
    size_t slot = 0U;
};

struct PlannedReloc {
    size_t src_slot = 0U;
    size_t dst_slot = 0U;
};

[[nodiscard]] bool is_valid_moe_config(const MoeArenaConfig& cfg,
                                       uint64_t& out_virtual_bytes) noexcept {
    if (cfg.num_layers == 0U || cfg.num_experts == 0U || cfg.blob_stride_bytes == 0ULL ||
        (cfg.blob_stride_bytes % kPageAlign4K) != 0ULL) {
        return false;
    }
    if (!std::isfinite(cfg.ewma_decay) || cfg.ewma_decay <= 0.0F || cfg.ewma_decay > 1.0F) {
        return false;
    }
    if (!std::isfinite(cfg.hysteresis_ratio) || cfg.hysteresis_ratio < 1.0F) {
        return false;
    }
    if (cfg.max_in_flight_promotions == 0U) {
        return false;
    }
    uint64_t total_experts_u64 = 0ULL;
    if (!checked_mul_u64(cfg.num_layers, cfg.num_experts, total_experts_u64) ||
        total_experts_u64 == 0ULL ||
        total_experts_u64 > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return false;
    }
    uint64_t total_bytes = 0ULL;
    if (!checked_mul_u64(total_experts_u64, cfg.blob_stride_bytes, total_bytes)) {
        return false;
    }
    if (total_bytes > std::numeric_limits<uint64_t>::max() - (kVmmPageBytes - 1ULL)) {
        return false;
    }
    out_virtual_bytes = align_up_u64(total_bytes, kVmmPageBytes);
    return out_virtual_bytes > 0ULL;
}

[[nodiscard]] bool has_active_transfer_backend(const MoeTransferOps& ops,
                                               VmmDevicePtr d_expert_slot_va) noexcept {
    return d_expert_slot_va != 0ULL || ops.upload_slot_table_async != nullptr ||
           ops.copy_h2d_async != nullptr || ops.copy_d2d_async != nullptr ||
           ops.load_direct_to_vram != nullptr;
}

[[nodiscard]] size_t cap_slots_for_cfg(const detail::MoeArenaConfigState& cfg,
                                       size_t pages) noexcept {
    if (cfg.config.blob_stride_bytes == 0ULL || pages == 0U) {
        return 0U;
    }
    const uint64_t mapped_bytes = static_cast<uint64_t>(pages) * kVmmPageBytes;
    return static_cast<size_t>(
        std::min<uint64_t>(cfg.total_experts, mapped_bytes / cfg.config.blob_stride_bytes));
}

[[nodiscard]] VmmStreamHandle resolve_compute_stream(const MoeArenaConfig& cfg,
                                                     VmmStreamHandle stream) noexcept {
    return (stream != nullptr) ? stream : cfg.default_compute_stream;
}

[[nodiscard]] bool is_slot_in_flight(const TransitionCtx& ctx, size_t slot) noexcept {
    return std::ranges::any_of(
        ctx.in_flight,
        [slot](const detail::MoePendingPromotion& p) noexcept { return p.target_slot == slot; });
}

[[nodiscard]] bool is_expert_in_flight(const TransitionCtx& ctx, uint32_t expert_idx) noexcept {
    return std::ranges::any_of(ctx.in_flight,
                               [expert_idx](const detail::MoePendingPromotion& p) noexcept {
                                   return p.expert_idx == expert_idx;
                               });
}

[[nodiscard]] warp_status_t sync_stream_transition(const VirtualArena& arena,
                                                   VmmStreamHandle stream) noexcept {
    const PhysicalPageReservoir* res = arena.reservoir();
    if (res == nullptr || res->ops().stream_synchronize == nullptr) {
        return WARP_OK;
    }
    return res->ops().stream_synchronize(res->ops().ctx, stream);
}

// Unmaps strictly tail-first (descending indices) so a partial cuMemUnmap failure preserves the
// contiguous [0 .. arena.mapped_pages()) mapped prefix invariant.
[[nodiscard]] warp_status_t unmap_tail_descending(VirtualArena& arena, size_t cur_mapped,
                                                  size_t target_pages) {
    if (cur_mapped <= target_pages) {
        return WARP_OK;
    }
    std::vector<size_t> desc_indices;
    desc_indices.reserve(cur_mapped - target_pages);
    for (size_t p = cur_mapped; p-- > target_pages;) {
        desc_indices.push_back(p);
    }
    return arena.unmap_pages(desc_indices);
}

// Copies a single expert blob from host-pinned memory or direct storage into `slot`.
[[nodiscard]] warp_status_t transfer_expert_to_slot(TransitionCtx& ctx, uint32_t expert_idx,
                                                    size_t slot, VmmStreamHandle stream) noexcept {
    const std::byte* host_base = nullptr;
    uint64_t host_bytes = 0ULL;
    VmmDevicePtr d_slot_va = 0ULL;
    {
        const NoexceptMutexLock state_lock(ctx.state_mu);
        host_base = ctx.state.host_experts_base;
        host_bytes = ctx.state.host_experts_bytes;
        d_slot_va = ctx.state.d_expert_slot_va;
    }

    const MoeArenaConfig& config = ctx.cfg.config;
    const MoeTransferOps& ops = config.transfer_ops;
    const VmmDevicePtr dst_va =
        ctx.cfg.base_va + (static_cast<uint64_t>(slot) * config.blob_stride_bytes);
    if (config.backing_mode == MoeBackingMode::HybridPinned) {
        if (ops.copy_h2d_async == nullptr) {
            return has_active_transfer_backend(ops, d_slot_va) ? WARP_ERR_UNSUPPORTED : WARP_OK;
        }
        const uint64_t byte_off = static_cast<uint64_t>(expert_idx) * config.blob_stride_bytes;
        if (host_base == nullptr || (byte_off + config.blob_stride_bytes) > host_bytes) {
            return WARP_ERR_INVALID_ARG;
        }
        return ops.copy_h2d_async(ops.ctx, dst_va, host_base + byte_off,
                                  static_cast<size_t>(config.blob_stride_bytes), stream);
    }

    if (ops.load_direct_to_vram == nullptr) {
        return has_active_transfer_backend(ops, d_slot_va) ? WARP_ERR_UNSUPPORTED : WARP_OK;
    }
    const uint32_t layer = expert_idx / config.num_experts;
    const uint32_t expert = expert_idx % config.num_experts;
    return ops.load_direct_to_vram(ops.ctx, layer, expert, dst_va,
                                   static_cast<size_t>(config.blob_stride_bytes), stream);
}

[[nodiscard]] warp_status_t upload_slot_table_and_sync(TransitionCtx& ctx, VmmDevicePtr d_slot_va,
                                                       VmmStreamHandle compute_stream) noexcept {
    if (const MoeTransferOps& ops = ctx.cfg.config.transfer_ops;
        d_slot_va != 0ULL && ops.upload_slot_table_async != nullptr) {
        if (const warp_status_t up_st =
                ops.upload_slot_table_async(ops.ctx, d_slot_va, ctx.state.expert_to_slot.data(),
                                            ctx.state.expert_to_slot.size(), compute_stream);
            up_st != WARP_OK) {
            return up_st;
        }
        if (const warp_status_t sync_st = sync_stream_transition(ctx.arena, compute_stream);
            sync_st != WARP_OK) {
            return sync_st;
        }
    }
    ctx.slot_table_dirty = false;
    return WARP_OK;
}

[[nodiscard]] warp_status_t
quiesced_upload_and_sync_transition(TransitionCtx& ctx, VmmDevicePtr d_slot_va,
                                    VmmStreamHandle compute_stream) noexcept {
    if (ctx.quiescer != nullptr) {
        return ctx.quiescer->quiesce_and_run([&ctx, d_slot_va, compute_stream]() noexcept {
            return upload_slot_table_and_sync(ctx, d_slot_va, compute_stream);
        });
    }
    return upload_slot_table_and_sync(ctx, d_slot_va, compute_stream);
}

// Quiesces streams and destroys pending promotion events targeting slots >= `min_slot_inclusive`.
void cancel_promotions_transition(TransitionCtx& ctx, size_t min_slot_inclusive) noexcept {
    if (!std::ranges::any_of(ctx.in_flight,
                             [min_slot_inclusive](const detail::MoePendingPromotion& p) noexcept {
                                 return p.target_slot >= min_slot_inclusive;
                             })) {
        return;
    }
    if (ctx.quiescer != nullptr) {
        (void)ctx.quiescer->quiesce_and_run([]() noexcept { return WARP_OK; });
    }
    const MoeTransferOps& ops = ctx.cfg.config.transfer_ops;
    size_t write_idx = 0U;
    for (const detail::MoePendingPromotion p : ctx.in_flight) {
        if (p.target_slot >= min_slot_inclusive) {
            if (p.event != nullptr && ops.destroy_event != nullptr) {
                (void)ops.destroy_event(ops.ctx, p.event);
            }
        } else {
            ctx.in_flight[write_idx++] = p;
        }
    }
    while (ctx.in_flight.size() > write_idx) {
        ctx.in_flight.pop_back();
    }
    const NoexceptMutexLock state_lock(ctx.state_mu);
    ctx.state.in_flight_count = ctx.in_flight.size();
}

[[nodiscard]] bool validate_seed_frequencies(std::span<const float> frequencies,
                                             uint32_t total_experts) noexcept {
    if (frequencies.empty()) {
        return true;
    }
    if (frequencies.size() != total_experts) {
        return false;
    }
    return std::ranges::all_of(frequencies,
                               [](float f) noexcept { return std::isfinite(f) && f >= 0.0F; });
}

[[nodiscard]] warp_status_t
resize_mapped_pages_transition(TransitionCtx& ctx, size_t& cur_mapped_pages, size_t target_pages) {
    warp_status_t st = WARP_OK;
    if (cur_mapped_pages > target_pages) {
        st = unmap_tail_descending(ctx.arena, cur_mapped_pages, target_pages);
    } else if (cur_mapped_pages < target_pages) {
        st = ctx.arena.map_range(cur_mapped_pages, target_pages - cur_mapped_pages);
    } else {
        return WARP_OK;
    }
    cur_mapped_pages = ctx.arena.mapped_pages();
    {
        const std::scoped_lock state_lock(ctx.state_mu);
        ctx.state.mapped_pages = cur_mapped_pages;
    }
    return st;
}

[[nodiscard]] std::vector<float> build_seed_scores(std::span<const float> frequencies,
                                                   uint32_t total_experts) {
    if (!frequencies.empty()) {
        return std::vector<float>(frequencies.begin(), frequencies.end());
    }
    return std::vector<float>(total_experts, 1.0F / static_cast<float>(total_experts));
}

// Transfers the hottest experts into slots [0 .. hot_count) and enforces cross-stream ordering.
[[nodiscard]] warp_status_t stage_seed_slots(TransitionCtx& ctx, std::span<const uint32_t> order,
                                             size_t hot_count, VmmStreamHandle copy_stream,
                                             VmmStreamHandle compute_stream,
                                             VmmDevicePtr d_slot_va) noexcept {
    size_t seeded_count = 0U;
    for (size_t slot = 0U; slot < hot_count; ++slot) {
        if (const warp_status_t xfer_st =
                transfer_expert_to_slot(ctx, order[slot], slot, copy_stream);
            xfer_st != WARP_OK) {
            if (seeded_count > 0U && copy_stream != compute_stream) {
                (void)sync_stream_transition(ctx.arena, copy_stream);
            }
            (void)quiesced_upload_and_sync_transition(ctx, d_slot_va, compute_stream);
            return xfer_st;
        }
        ++seeded_count;
    }
    // Prevent cross-stream RAW race before exposing slots on compute_stream via d_expert_slot.
    if (seeded_count > 0U && copy_stream != compute_stream) {
        return sync_stream_transition(ctx.arena, copy_stream);
    }
    return WARP_OK;
}

[[nodiscard]] std::vector<uint32_t> collect_cold_candidates(const TransitionCtx& ctx,
                                                            std::span<const float> scores_snap) {
    std::vector<uint32_t> cold_cands;
    cold_cands.reserve(ctx.cfg.total_experts);
    for (uint32_t e = 0U; e < ctx.cfg.total_experts; ++e) {
        if (ctx.state.expert_to_slot[e] < 0 && !is_expert_in_flight(ctx, e) &&
            scores_snap[e] > 0.0F) {
            cold_cands.push_back(e);
        }
    }
    std::ranges::stable_sort(cold_cands, [scores_snap](uint32_t a, uint32_t b) noexcept {
        return scores_snap[a] > scores_snap[b];
    });
    return cold_cands;
}

[[nodiscard]] std::vector<size_t> collect_free_slots(const TransitionCtx& ctx, size_t cap) {
    std::vector<size_t> free_slots;
    free_slots.reserve(cap);
    for (size_t s = 0U; s < cap; ++s) {
        if (ctx.state.slot_to_expert[s] < 0 && !is_slot_in_flight(ctx, s)) {
            free_slots.push_back(s);
        }
    }
    return free_slots;
}

// Enqueues an async expert copy into `slot` and records a completion event for step-boundary commit.
[[nodiscard]] warp_status_t stage_one_promotion(TransitionCtx& ctx, uint32_t expert_idx,
                                                size_t slot, VmmStreamHandle copy_stream) {
    if (const warp_status_t xfer_st = transfer_expert_to_slot(ctx, expert_idx, slot, copy_stream);
        xfer_st != WARP_OK) {
        return xfer_st;
    }
    const MoeTransferOps& ops = ctx.cfg.config.transfer_ops;
    MoeEventHandle ev = nullptr;
    if (ops.record_event != nullptr) {
        if (const warp_status_t ev_st = ops.record_event(ops.ctx, copy_stream, &ev);
            ev_st != WARP_OK) {
            return ev_st;
        }
    }
    ctx.in_flight.push_back(detail::MoePendingPromotion{
        .expert_idx = expert_idx,
        .target_slot = slot,
        .event = ev,
    });
    const std::scoped_lock state_lock(ctx.state_mu);
    ctx.state.in_flight_count = ctx.in_flight.size();
    return WARP_OK;
}

// Phase 1 promotion: fill free slots immediately with zero quiesce overhead.
[[nodiscard]] VmmOutcome<size_t> stage_free_slot_promotions(TransitionCtx& ctx,
                                                            std::span<const uint32_t> cold_cands,
                                                            std::span<const size_t> free_slots,
                                                            size_t budget,
                                                            VmmStreamHandle copy_stream) {
    const size_t count = std::min({free_slots.size(), cold_cands.size(), budget});
    for (size_t i = 0U; i < count; ++i) {
        if (const warp_status_t st =
                stage_one_promotion(ctx, cold_cands[i], free_slots[i], copy_stream);
            st != WARP_OK) {
            return VmmOutcome<size_t>::failure(st, "MoeArena failed to stage free-slot promotion");
        }
    }
    return VmmOutcome<size_t>::success(count);
}

// Selects coldest resident victims whose scores are beaten by cold candidates above hysteresis.
[[nodiscard]] std::vector<PlannedSwap> plan_victim_swaps(const TransitionCtx& ctx,
                                                         std::span<const uint32_t> cold_remaining,
                                                         std::span<const float> scores_snap,
                                                         size_t cap, size_t max_swaps) {
    struct HotVictim {
        uint32_t expert_idx = 0U;
        size_t slot = 0U;
        float score = 0.0F;
    };
    std::vector<HotVictim> hot_victims;
    hot_victims.reserve(cap);
    for (size_t s = 0U; s < cap; ++s) {
        if (ctx.state.slot_to_expert[s] >= 0) {
            const auto e = static_cast<uint32_t>(ctx.state.slot_to_expert[s]);
            hot_victims.push_back(HotVictim{.expert_idx = e, .slot = s, .score = scores_snap[e]});
        }
    }
    std::ranges::sort(hot_victims, [](const HotVictim& a, const HotVictim& b) noexcept {
        if (a.score != b.score) {
            return a.score < b.score;
        }
        return a.slot > b.slot;
    });

    const float hysteresis = ctx.cfg.config.hysteresis_ratio;
    const size_t limit = std::min({hot_victims.size(), cold_remaining.size(), max_swaps});
    std::vector<PlannedSwap> swaps;
    swaps.reserve(limit);
    for (size_t i = 0U; i < limit; ++i) {
        const uint32_t cand = cold_remaining[i];
        if (scores_snap[cand] <= (hot_victims[i].score * hysteresis)) {
            break;
        }
        swaps.push_back(PlannedSwap{
            .cold_expert = cand,
            .victim_expert = hot_victims[i].expert_idx,
            .slot = hot_victims[i].slot,
        });
    }
    return swaps;
}

// Phase 2 promotion: evict victims to -1, quiesce compute_stream, then stage replacements.
[[nodiscard]] VmmOutcome<size_t>
execute_victim_swaps(TransitionCtx& ctx, std::span<const PlannedSwap> swaps, VmmDevicePtr d_slot_va,
                     VmmStreamHandle copy_stream, VmmStreamHandle compute_stream) {
    {
        const std::scoped_lock state_lock(ctx.state_mu);
        for (const PlannedSwap& sw : swaps) {
            ctx.state.expert_to_slot[sw.victim_expert] = -1;
            ctx.state.slot_to_expert[sw.slot] = -1;
            --ctx.state.hot_expert_count;
            ++ctx.state.eviction_count;
        }
    }
    ctx.slot_table_dirty = true;
    if (const warp_status_t q_st =
            quiesced_upload_and_sync_transition(ctx, d_slot_va, compute_stream);
        q_st != WARP_OK) {
        return VmmOutcome<size_t>::failure(
            q_st, "MoeArena failed to quiesce and upload slot table before victim eviction");
    }
    size_t staged = 0U;
    for (const PlannedSwap& sw : swaps) {
        if (const warp_status_t st = stage_one_promotion(ctx, sw.cold_expert, sw.slot, copy_stream);
            st != WARP_OK) {
            return VmmOutcome<size_t>::failure(
                st, "MoeArena failed to stage victim-replacement promotion");
        }
        ++staged;
    }
    return VmmOutcome<size_t>::success(staged);
}

[[nodiscard]] warp_status_t query_promotion_done(const MoeTransferOps& ops, MoeEventHandle event,
                                                 bool& out_done) noexcept {
    out_done = true;
    if (event != nullptr && ops.query_event != nullptr) {
        return ops.query_event(ops.ctx, event, &out_done);
    }
    return WARP_OK;
}

[[nodiscard]] bool commit_ready_promotion(TransitionCtx& ctx, const detail::MoePendingPromotion& p,
                                          size_t cap) {
    if (const MoeTransferOps& ops = ctx.cfg.config.transfer_ops;
        p.event != nullptr && ops.destroy_event != nullptr) {
        (void)ops.destroy_event(ops.ctx, p.event);
    }
    if (p.target_slot >= cap || ctx.state.slot_to_expert[p.target_slot] >= 0 ||
        ctx.state.expert_to_slot[p.expert_idx] >= 0) {
        return false;
    }
    {
        const std::scoped_lock state_lock(ctx.state_mu);
        ctx.state.expert_to_slot[p.expert_idx] = static_cast<int32_t>(p.target_slot);
        ctx.state.slot_to_expert[p.target_slot] = static_cast<int32_t>(p.expert_idx);
        ++ctx.state.hot_expert_count;
        ++ctx.state.promotion_commit_count;
    }
    ctx.slot_table_dirty = true;
    return true;
}

[[nodiscard]] std::vector<size_t>
collect_tail_occupied_slots(std::span<const int32_t> slot_to_expert, SlotRange tail_range) {
    std::vector<size_t> tail_occupied;
    tail_occupied.reserve(tail_range.end - tail_range.begin);
    for (size_t s = tail_range.begin; s < tail_range.end; ++s) {
        if (slot_to_expert[s] >= 0) {
            tail_occupied.push_back(s);
        }
    }
    return tail_occupied;
}

// Plans D2D compaction of the hottest tail experts into free interior slots before tail unmap.
[[nodiscard]] std::vector<PlannedReloc> plan_tail_relocations(const TransitionCtx& ctx,
                                                              std::vector<size_t> tail_occupied,
                                                              std::span<const float> scores_snap,
                                                              size_t new_cap) {
    if (ctx.cfg.config.transfer_ops.copy_d2d_async == nullptr || tail_occupied.empty() ||
        new_cap == 0U) {
        return {};
    }
    const auto& slot_to_expert = ctx.state.slot_to_expert;
    std::ranges::stable_sort(tail_occupied,
                             [&slot_to_expert, scores_snap](size_t sa, size_t sb) noexcept {
                                 return scores_snap[static_cast<size_t>(slot_to_expert[sa])] >
                                        scores_snap[static_cast<size_t>(slot_to_expert[sb])];
                             });
    std::vector<size_t> interior_free;
    for (size_t f = 0U; f < new_cap; ++f) {
        if (slot_to_expert[f] < 0 && !is_slot_in_flight(ctx, f)) {
            interior_free.push_back(f);
        }
    }
    const size_t reloc_count = std::min(tail_occupied.size(), interior_free.size());
    std::vector<PlannedReloc> relocs;
    relocs.reserve(reloc_count);
    for (size_t i = 0U; i < reloc_count; ++i) {
        relocs.push_back(PlannedReloc{.src_slot = tail_occupied[i], .dst_slot = interior_free[i]});
    }
    return relocs;
}

[[nodiscard]] size_t enqueue_tail_d2d_relocations(const TransitionCtx& ctx,
                                                  std::span<const PlannedReloc> relocs,
                                                  VmmStreamHandle compute_stream) noexcept {
    const MoeArenaConfig& config = ctx.cfg.config;
    const MoeTransferOps& ops = config.transfer_ops;
    size_t completed_relocs = 0U;
    for (const PlannedReloc& r : relocs) {
        if (ops.copy_d2d_async(
                ops.ctx,
                ctx.cfg.base_va + (static_cast<uint64_t>(r.dst_slot) * config.blob_stride_bytes),
                ctx.cfg.base_va + (static_cast<uint64_t>(r.src_slot) * config.blob_stride_bytes),
                static_cast<size_t>(config.blob_stride_bytes), compute_stream) != WARP_OK) {
            break;
        }
        ++completed_relocs;
    }
    return completed_relocs;
}

void commit_tail_relocs_and_evictions(TransitionCtx& ctx, std::span<const PlannedReloc> relocs,
                                      size_t completed_relocs, SlotRange tail_range) noexcept {
    const NoexceptMutexLock state_lock(ctx.state_mu);
    for (size_t i = 0U; i < completed_relocs; ++i) {
        const PlannedReloc& r = relocs[i];
        const int32_t expert_idx = ctx.state.slot_to_expert[r.src_slot];
        ctx.state.slot_to_expert[r.dst_slot] = expert_idx;
        ctx.state.expert_to_slot[static_cast<size_t>(expert_idx)] =
            static_cast<int32_t>(r.dst_slot);
        ctx.state.slot_to_expert[r.src_slot] = -1;
        ctx.slot_table_dirty = true;
    }
    for (size_t s = tail_range.begin; s < tail_range.end; ++s) {
        if (ctx.state.slot_to_expert[s] >= 0) {
            const auto expert_idx = static_cast<size_t>(ctx.state.slot_to_expert[s]);
            ctx.state.expert_to_slot[expert_idx] = -1;
            ctx.state.slot_to_expert[s] = -1;
            --ctx.state.hot_expert_count;
            ++ctx.state.eviction_count;
            ctx.slot_table_dirty = true;
        }
    }
}

[[nodiscard]] warp_status_t upload_and_sync_after_retract(TransitionCtx& ctx,
                                                          VmmDevicePtr d_slot_va,
                                                          VmmStreamHandle compute_stream,
                                                          size_t completed_relocs) noexcept {
    const MoeTransferOps& ops = ctx.cfg.config.transfer_ops;
    const bool has_upload = (d_slot_va != 0ULL && ops.upload_slot_table_async != nullptr);
    bool did_upload = false;
    if (ctx.slot_table_dirty && has_upload) {
        if (const warp_status_t up_st =
                ops.upload_slot_table_async(ops.ctx, d_slot_va, ctx.state.expert_to_slot.data(),
                                            ctx.state.expert_to_slot.size(), compute_stream);
            up_st != WARP_OK) {
            if (completed_relocs > 0U) {
                (void)sync_stream_transition(ctx.arena, compute_stream);
            }
            return up_st;
        }
        did_upload = true;
    }
    ctx.slot_table_dirty = false;
    if (completed_relocs > 0U || did_upload) {
        return sync_stream_transition(ctx.arena, compute_stream);
    }
    return WARP_OK;
}

// Runs D2D compaction, tail slot eviction, slot-table upload, and stream sync while quiesced.
[[nodiscard]] warp_status_t
run_relocations_and_evict_tail(TransitionCtx& ctx, std::span<const PlannedReloc> relocs,
                               SlotRange tail_range, VmmDevicePtr d_slot_va,
                               VmmStreamHandle compute_stream) noexcept {
    const size_t completed_relocs = enqueue_tail_d2d_relocations(ctx, relocs, compute_stream);
    commit_tail_relocs_and_evictions(ctx, relocs, completed_relocs, tail_range);
    return upload_and_sync_after_retract(ctx, d_slot_va, compute_stream, completed_relocs);
}

// Retracts mapped tail pages onto PROT_READ Zero-Page after quiescing and evicting tail slots.
[[nodiscard]] warp_status_t retract_tail_pages_transition(TransitionCtx& ctx, size_t target_pages,
                                                          VmmStreamHandle compute_stream) {
    compute_stream = resolve_compute_stream(ctx.cfg.config, compute_stream);
    if (const warp_status_t ready = detail::check_arena_ready(ctx.arena); ready != WARP_OK) {
        return ready;
    }

    size_t cur_mapped_pages = 0U;
    VmmDevicePtr d_slot_va = 0ULL;
    std::vector<float> scores_snap;
    {
        const std::scoped_lock state_lock(ctx.state_mu);
        cur_mapped_pages = ctx.state.mapped_pages;
        d_slot_va = ctx.state.d_expert_slot_va;
        scores_snap = ctx.state.scores;
    }
    if (target_pages >= cur_mapped_pages) {
        return WARP_OK;
    }

    const SlotRange tail_range{
        .begin = cap_slots_for_cfg(ctx.cfg, target_pages),
        .end = cap_slots_for_cfg(ctx.cfg, cur_mapped_pages),
    };
    cancel_promotions_transition(ctx, tail_range.begin);

    const std::vector<size_t> tail_occupied =
        collect_tail_occupied_slots(ctx.state.slot_to_expert, tail_range);
    const std::vector<PlannedReloc> relocs =
        plan_tail_relocations(ctx, tail_occupied, scores_snap, tail_range.begin);

    if (!tail_occupied.empty() || ctx.slot_table_dirty) {
        const std::span<const PlannedReloc> relocs_span(relocs);
        const warp_status_t q_st =
            (ctx.quiescer != nullptr)
                ? ctx.quiescer->quiesce_and_run(
                      [&ctx, relocs_span, tail_range, d_slot_va, compute_stream]() noexcept {
                          return run_relocations_and_evict_tail(ctx, relocs_span, tail_range,
                                                                d_slot_va, compute_stream);
                      })
                : run_relocations_and_evict_tail(ctx, relocs_span, tail_range, d_slot_va,
                                                 compute_stream);
        if (q_st != WARP_OK) {
            return q_st;
        }
    }

    const warp_status_t unmap_st = unmap_tail_descending(ctx.arena, cur_mapped_pages, target_pages);
    const size_t after_mapped = ctx.arena.mapped_pages();
    {
        const std::scoped_lock state_lock(ctx.state_mu);
        ctx.state.mapped_pages = after_mapped;
    }
    return unmap_st;
}

[[nodiscard]] warp_status_t enqueue_single_batch_copy(const MoeArena& arena,
                                                      const MoeStreamCopyItem& item,
                                                      uint64_t blob_stride_bytes,
                                                      bool backend_active,
                                                      VmmStreamHandle copy_stream) noexcept {
    const MoeArenaConfig& cfg = arena.config();
    if (item.layer >= cfg.num_layers || item.expert >= cfg.num_experts || item.dst_va == 0ULL) {
        return WARP_ERR_INVALID_ARG;
    }
    const MoeTransferOps& ops = cfg.transfer_ops;
    if (cfg.backing_mode == MoeBackingMode::HybridPinned) {
        if (ops.copy_h2d_async == nullptr) {
            return backend_active ? WARP_ERR_UNSUPPORTED : WARP_OK;
        }
        const std::byte* src = arena.host_expert_ptr(item.layer, item.expert);
        if (src == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }
        return ops.copy_h2d_async(ops.ctx, item.dst_va, src, static_cast<size_t>(blob_stride_bytes),
                                  copy_stream);
    }
    if (ops.load_direct_to_vram == nullptr) {
        return backend_active ? WARP_ERR_UNSUPPORTED : WARP_OK;
    }
    return ops.load_direct_to_vram(ops.ctx, item.layer, item.expert, item.dst_va,
                                   static_cast<size_t>(blob_stride_bytes), copy_stream);
}

} // namespace

// ---- MoeArena ----

MoeArena::MoeArena(PrivateTag, VirtualArena arena, StreamQuiescer& quiescer,
                   const MoeArenaConfig& config, size_t max_pages)
    : arena_(std::move(arena)), quiescer_(&quiescer),
      cfg_{
          .config = config,
          .total_experts = config.num_layers * config.num_experts,
          .base_va = arena_.base_va(),
      },
      state_{
          .host_experts_base = config.host_experts_base,
          .host_experts_bytes = config.host_experts_bytes,
          .d_expert_slot_va = config.d_expert_slot_va,
          .min_pages = config.min_pages,
          .max_pages = max_pages,
          .mapped_pages = 0U,
          .hot_expert_count = 0U,
          .in_flight_count = 0U,
          .eviction_count = 0ULL,
          .promotion_commit_count = 0ULL,
          .expert_to_slot = std::vector<int32_t>(cfg_.total_experts, -1),
          .slot_to_expert = std::vector<int32_t>(cfg_.total_experts, -1),
          .scores = std::vector<float>(cfg_.total_experts, 0.0F),
      } {
    in_flight_.reserve(cfg_.config.max_in_flight_promotions);
}

MoeArena::~MoeArena() noexcept {
    const NoexceptMutexLock transition_lock(transition_mu_);
    TransitionCtx ctx = detail::MoeArenaTransitionAccess::make(*this);
    cancel_promotions_transition(ctx, 0U);
    arena_.reset();
    const NoexceptMutexLock state_lock(state_mu_);
    state_.mapped_pages = 0U;
    state_.hot_expert_count = 0U;
    state_.in_flight_count = 0U;
}

VmmOutcome<std::unique_ptr<MoeArena>> MoeArena::create(PhysicalPageReservoir& reservoir,
                                                       StreamQuiescer& quiescer,
                                                       const MoeArenaConfig& config) {
    uint64_t virtual_bytes = 0ULL;
    if (!is_valid_moe_config(config, virtual_bytes)) {
        return VmmOutcome<std::unique_ptr<MoeArena>>::failure(
            WARP_ERR_INVALID_ARG, "invalid MoeArenaConfig dimensions or policy parameters");
    }

    VirtualArenaConfig arena_cfg{};
    arena_cfg.virtual_bytes = virtual_bytes;
    arena_cfg.trailing_guard_pages = 1U;
    auto arena_out = VirtualArena::create(reservoir, quiescer, arena_cfg);
    if (!arena_out.ok()) {
        return VmmOutcome<std::unique_ptr<MoeArena>>::failure(arena_out.status,
                                                              std::move(arena_out.error));
    }

    const size_t usable_pages = arena_out.value->usable_pages();
    const size_t max_pages = std::min(config.max_pages.value_or(usable_pages), usable_pages);
    if (config.min_pages > max_pages) {
        return VmmOutcome<std::unique_ptr<MoeArena>>::failure(
            WARP_ERR_INVALID_ARG, "MoeArenaConfig min_pages exceeds max_pages");
    }

    return VmmOutcome<std::unique_ptr<MoeArena>>::success(std::make_unique<MoeArena>(
        PrivateTag{}, std::move(*arena_out.value), quiescer, config, max_pages));
}

warp_status_t MoeArena::seed_from_profile(std::span<const float> frequencies, size_t initial_pages,
                                          VmmStreamHandle copy_stream,
                                          VmmStreamHandle compute_stream) {
    const std::scoped_lock transition_lock(transition_mu_);
    TransitionCtx ctx = detail::MoeArenaTransitionAccess::make(*this);
    compute_stream = resolve_compute_stream(cfg_.config, compute_stream);
    if (const warp_status_t ready = detail::check_arena_ready(arena_); ready != WARP_OK) {
        return ready;
    }

    size_t cur_max_pages = 0U;
    size_t cur_mapped_pages = 0U;
    size_t prev_hot_count = 0U;
    VmmDevicePtr d_slot_va = 0ULL;
    {
        const std::scoped_lock state_lock(state_mu_);
        cur_max_pages = state_.max_pages;
        cur_mapped_pages = state_.mapped_pages;
        prev_hot_count = state_.hot_expert_count;
        d_slot_va = state_.d_expert_slot_va;
    }

    if (initial_pages > cur_max_pages || initial_pages > arena_.usable_pages() ||
        !validate_seed_frequencies(frequencies, cfg_.total_experts)) {
        return WARP_ERR_INVALID_ARG;
    }

    cancel_promotions_transition(ctx, 0U);
    {
        const std::scoped_lock state_lock(state_mu_);
        std::ranges::fill(state_.expert_to_slot, -1);
        std::ranges::fill(state_.slot_to_expert, -1);
        state_.hot_expert_count = 0U;
    }
    slot_table_dirty_ = true;

    // On live re-seed or page shrink, upload cleared -1s and quiesce before overwriting/unmapping.
    if (prev_hot_count > 0U || cur_mapped_pages > initial_pages) {
        if (const warp_status_t q_st =
                quiesced_upload_and_sync_transition(ctx, d_slot_va, compute_stream);
            q_st != WARP_OK) {
            return q_st;
        }
    }

    if (const warp_status_t resize_st =
            resize_mapped_pages_transition(ctx, cur_mapped_pages, initial_pages);
        resize_st != WARP_OK) {
        return resize_st;
    }

    const std::vector<float> scores_snap = build_seed_scores(frequencies, cfg_.total_experts);
    {
        const std::scoped_lock state_lock(state_mu_);
        state_.scores = scores_snap;
    }

    std::vector<uint32_t> order(cfg_.total_experts);
    std::iota(order.begin(), order.end(), 0U);
    std::ranges::stable_sort(order, [&scores_snap](uint32_t a, uint32_t b) noexcept {
        return scores_snap[a] > scores_snap[b];
    });

    const size_t hot_count =
        std::min<size_t>(cfg_.total_experts, cap_slots_for_cfg(cfg_, cur_mapped_pages));
    if (const warp_status_t stage_st =
            stage_seed_slots(ctx, order, hot_count, copy_stream, compute_stream, d_slot_va);
        stage_st != WARP_OK) {
        return stage_st;
    }

    {
        const std::scoped_lock state_lock(state_mu_);
        for (size_t slot = 0U; slot < hot_count; ++slot) {
            const uint32_t expert_idx = order[slot];
            state_.expert_to_slot[expert_idx] = static_cast<int32_t>(slot);
            state_.slot_to_expert[slot] = static_cast<int32_t>(expert_idx);
        }
        state_.hot_expert_count = hot_count;
    }

    slot_table_dirty_ = true;
    return quiesced_upload_and_sync_transition(ctx, d_slot_va, compute_stream);
}

warp_status_t MoeArena::record_activations(std::span<const uint32_t> counts_per_expert) {
    if (counts_per_expert.size() != cfg_.total_experts) {
        return WARP_ERR_INVALID_ARG;
    }
    const float decay = cfg_.config.ewma_decay;
    const std::scoped_lock state_lock(state_mu_);
    for (size_t e = 0U; e < cfg_.total_experts; ++e) {
        state_.scores[e] = (decay * state_.scores[e]) + static_cast<float>(counts_per_expert[e]);
    }
    return WARP_OK;
}

warp_status_t MoeArena::record_layer_activations(uint32_t layer,
                                                 std::span<const uint32_t> counts_per_expert) {
    const uint32_t num_experts = cfg_.config.num_experts;
    if (layer >= cfg_.config.num_layers || counts_per_expert.size() != num_experts) {
        return WARP_ERR_INVALID_ARG;
    }
    const float decay = cfg_.config.ewma_decay;
    const std::scoped_lock state_lock(state_mu_);
    const size_t base = static_cast<size_t>(layer) * static_cast<size_t>(num_experts);
    for (size_t i = 0U; i < num_experts; ++i) {
        state_.scores[base + i] =
            (decay * state_.scores[base + i]) + static_cast<float>(counts_per_expert[i]);
    }
    return WARP_OK;
}

VmmOutcome<size_t> MoeArena::submit_pending_promotions(VmmStreamHandle copy_stream,
                                                       VmmStreamHandle compute_stream) {
    const std::scoped_lock transition_lock(transition_mu_);
    TransitionCtx ctx = detail::MoeArenaTransitionAccess::make(*this);
    compute_stream = resolve_compute_stream(cfg_.config, compute_stream);
    if (const warp_status_t ready = detail::check_arena_ready(arena_); ready != WARP_OK) {
        return VmmOutcome<size_t>::failure(ready, "MoeArena is not ready");
    }

    size_t cur_mapped_pages = 0U;
    VmmDevicePtr d_slot_va = 0ULL;
    std::vector<float> scores_snap;
    {
        const std::scoped_lock state_lock(state_mu_);
        cur_mapped_pages = state_.mapped_pages;
        d_slot_va = state_.d_expert_slot_va;
        scores_snap = state_.scores;
    }

    const size_t cap = cap_slots_for_cfg(cfg_, cur_mapped_pages);
    const size_t max_in_flight = cfg_.config.max_in_flight_promotions;
    if (cap == 0U || in_flight_.size() >= max_in_flight) {
        return VmmOutcome<size_t>::success(0U);
    }

    const std::vector<uint32_t> cold_cands = collect_cold_candidates(ctx, scores_snap);
    if (cold_cands.empty()) {
        return VmmOutcome<size_t>::success(0U);
    }

    const size_t budget = max_in_flight - in_flight_.size();
    const std::vector<size_t> free_slots = collect_free_slots(ctx, cap);
    VmmOutcome<size_t> free_out =
        stage_free_slot_promotions(ctx, cold_cands, free_slots, budget, copy_stream);
    if (!free_out.ok()) {
        return free_out;
    }
    size_t submitted = *free_out.value;

    if (submitted < budget && submitted < cold_cands.size()) {
        const auto cold_remaining = std::span<const uint32_t>(cold_cands).subspan(submitted);
        const std::vector<PlannedSwap> swaps =
            plan_victim_swaps(ctx, cold_remaining, scores_snap, cap, budget - submitted);
        if (!swaps.empty()) {
            VmmOutcome<size_t> swap_out =
                execute_victim_swaps(ctx, swaps, d_slot_va, copy_stream, compute_stream);
            if (!swap_out.ok()) {
                return swap_out;
            }
            submitted += *swap_out.value;
        }
    }

    return VmmOutcome<size_t>::success(submitted);
}

VmmOutcome<size_t> MoeArena::refill_free_slots_async(VmmStreamHandle copy_stream) {
    const std::scoped_lock transition_lock(transition_mu_);
    TransitionCtx ctx = detail::MoeArenaTransitionAccess::make(*this);
    if (const warp_status_t ready = detail::check_arena_ready(arena_); ready != WARP_OK) {
        return VmmOutcome<size_t>::failure(ready, "MoeArena is not ready");
    }

    size_t cur_mapped_pages = 0U;
    std::vector<float> scores_snap;
    {
        const std::scoped_lock state_lock(state_mu_);
        cur_mapped_pages = state_.mapped_pages;
        scores_snap = state_.scores;
    }

    const size_t cap = cap_slots_for_cfg(cfg_, cur_mapped_pages);
    if (cap == 0U) {
        return VmmOutcome<size_t>::success(0U);
    }
    const std::vector<size_t> free_slots = collect_free_slots(ctx, cap);
    if (free_slots.empty()) {
        return VmmOutcome<size_t>::success(0U);
    }

    std::vector<uint32_t> cold_cands;
    cold_cands.reserve(cfg_.total_experts);
    for (uint32_t e = 0U; e < cfg_.total_experts; ++e) {
        if (state_.expert_to_slot[e] < 0 && !is_expert_in_flight(ctx, e)) {
            cold_cands.push_back(e);
        }
    }
    if (cold_cands.empty()) {
        return VmmOutcome<size_t>::success(0U);
    }
    std::ranges::stable_sort(cold_cands, [&scores_snap](uint32_t a, uint32_t b) noexcept {
        return scores_snap[a] > scores_snap[b];
    });
    return stage_free_slot_promotions(ctx, cold_cands, free_slots, free_slots.size(), copy_stream);
}

VmmOutcome<size_t> MoeArena::poll_and_commit_promotions(VmmStreamHandle compute_stream) {
    const std::scoped_lock transition_lock(transition_mu_);
    TransitionCtx ctx = detail::MoeArenaTransitionAccess::make(*this);
    compute_stream = resolve_compute_stream(cfg_.config, compute_stream);
    if (const warp_status_t ready = detail::check_arena_ready(arena_); ready != WARP_OK) {
        return VmmOutcome<size_t>::failure(ready, "MoeArena is not ready");
    }

    size_t cur_mapped_pages = 0U;
    VmmDevicePtr d_slot_va = 0ULL;
    {
        const std::scoped_lock state_lock(state_mu_);
        cur_mapped_pages = state_.mapped_pages;
        d_slot_va = state_.d_expert_slot_va;
    }

    const size_t cap = cap_slots_for_cfg(cfg_, cur_mapped_pages);
    const MoeTransferOps& ops = cfg_.config.transfer_ops;
    size_t committed = 0U;
    std::vector<detail::MoePendingPromotion> still_pending;
    still_pending.reserve(in_flight_.size());

    for (size_t i = 0U; i < in_flight_.size(); ++i) {
        const detail::MoePendingPromotion& p = in_flight_[i];
        bool done = true;
        if (const warp_status_t q_st = query_promotion_done(ops, p.event, done); q_st != WARP_OK) {
            still_pending.insert(still_pending.end(),
                                 in_flight_.begin() + static_cast<std::ptrdiff_t>(i),
                                 in_flight_.end());
            in_flight_ = std::move(still_pending);
            const std::scoped_lock state_lock(state_mu_);
            state_.in_flight_count = in_flight_.size();
            return VmmOutcome<size_t>::failure(q_st, "MoeArena query_event failed");
        }
        if (!done) {
            still_pending.push_back(p);
            continue;
        }
        if (commit_ready_promotion(ctx, p, cap)) {
            ++committed;
        }
    }

    in_flight_ = std::move(still_pending);
    {
        const std::scoped_lock state_lock(state_mu_);
        state_.in_flight_count = in_flight_.size();
    }

    if (slot_table_dirty_) {
        if (const warp_status_t up_st =
                quiesced_upload_and_sync_transition(ctx, d_slot_va, compute_stream);
            up_st != WARP_OK) {
            return VmmOutcome<size_t>::failure(up_st,
                                               "MoeArena failed to upload committed slot table");
        }
    }
    return VmmOutcome<size_t>::success(committed);
}

warp_status_t MoeArena::retract_tail_pages(size_t target_pages, VmmStreamHandle compute_stream) {
    const std::scoped_lock transition_lock(transition_mu_);
    TransitionCtx ctx = detail::MoeArenaTransitionAccess::make(*this);
    return retract_tail_pages_transition(ctx, target_pages, compute_stream);
}

warp_status_t MoeArena::expand_tail_pages(size_t target_pages) {
    const std::scoped_lock transition_lock(transition_mu_);
    if (const warp_status_t ready = detail::check_arena_ready(arena_); ready != WARP_OK) {
        return ready;
    }
    size_t cur_max_pages = 0U;
    size_t cur_mapped_pages = 0U;
    {
        const std::scoped_lock state_lock(state_mu_);
        cur_max_pages = state_.max_pages;
        cur_mapped_pages = state_.mapped_pages;
    }
    if (target_pages > arena_.usable_pages()) {
        return WARP_ERR_INVALID_ARG;
    }
    if (target_pages > cur_max_pages) {
        return WARP_REFUSED_CAPACITY;
    }
    if (target_pages <= cur_mapped_pages) {
        return WARP_OK;
    }
    const warp_status_t map_st =
        arena_.map_range(cur_mapped_pages, target_pages - cur_mapped_pages);
    const size_t after_mapped = arena_.mapped_pages();
    {
        const std::scoped_lock state_lock(state_mu_);
        state_.mapped_pages = after_mapped;
    }
    return map_st;
}

size_t MoeArena::reclaimable_pages() const noexcept {
    const NoexceptMutexLock state_lock(state_mu_);
    return (state_.mapped_pages > state_.min_pages) ? (state_.mapped_pages - state_.min_pages) : 0U;
}

size_t MoeArena::reclaim_pages(size_t max_pages) {
    const std::scoped_lock transition_lock(transition_mu_);
    TransitionCtx ctx = detail::MoeArenaTransitionAccess::make(*this);
    size_t before = 0U;
    size_t cur_min = 0U;
    {
        const std::scoped_lock state_lock(state_mu_);
        before = state_.mapped_pages;
        cur_min = state_.min_pages;
    }
    if (max_pages == 0U || before <= cur_min) {
        return 0U;
    }
    const size_t to_reclaim = std::min(max_pages, before - cur_min);
    (void)retract_tail_pages_transition(ctx, before - to_reclaim,
                                        cfg_.config.default_compute_stream);
    size_t after = 0U;
    {
        const std::scoped_lock state_lock(state_mu_);
        after = state_.mapped_pages;
    }
    return (before > after) ? (before - after) : 0U;
}

warp_status_t MoeArena::set_page_cap(size_t new_cap_pages) {
    const std::scoped_lock transition_lock(transition_mu_);
    TransitionCtx ctx = detail::MoeArenaTransitionAccess::make(*this);
    if (const warp_status_t ready = detail::check_arena_ready(arena_); ready != WARP_OK) {
        return ready;
    }
    const size_t clamped = std::min(new_cap_pages, arena_.usable_pages());
    size_t cur_mapped = 0U;
    {
        const std::scoped_lock state_lock(state_mu_);
        cur_mapped = state_.mapped_pages;
    }
    if (cur_mapped > clamped) {
        if (const warp_status_t st =
                retract_tail_pages_transition(ctx, clamped, cfg_.config.default_compute_stream);
            st != WARP_OK) {
            return st;
        }
    }
    const std::scoped_lock state_lock(state_mu_);
    state_.max_pages = clamped;
    state_.min_pages = std::min(state_.min_pages, state_.max_pages);
    return WARP_OK;
}

warp_status_t MoeArena::set_min_pages(size_t new_min_pages) {
    const std::scoped_lock transition_lock(transition_mu_);
    if (const warp_status_t ready = detail::check_arena_ready(arena_); ready != WARP_OK) {
        return ready;
    }
    const std::scoped_lock state_lock(state_mu_);
    if (new_min_pages > state_.max_pages) {
        return WARP_ERR_INVALID_ARG;
    }
    state_.min_pages = new_min_pages;
    return WARP_OK;
}

core::GovernorArenaDescriptor MoeArena::make_governor_descriptor(std::string arena_id,
                                                                 std::string owner_model_id) {
    core::GovernorArenaDescriptor desc{};
    desc.arena_id = std::move(arena_id);
    desc.owner_model_id = std::move(owner_model_id);
    desc.accounting_class = core::ArenaAccountingClass::VramElasticMoE;
    desc.concurrency_scaled = false;
    desc.page_bytes = kVmmPageBytes;
    desc.callbacks.mapped_pages_fn = [this]() noexcept { return stats().mapped_pages; };
    desc.callbacks.reclaimable_pages_fn = [this]() noexcept { return reclaimable_pages(); };
    desc.callbacks.reclaim_pages_fn = [this](size_t max_pages) { return reclaim_pages(max_pages); };
    desc.callbacks.set_page_cap_fn = [this](size_t new_cap) { return set_page_cap(new_cap); };
    return desc;
}

void MoeArena::set_d_expert_slot_va(VmmDevicePtr d_expert_slot_va) noexcept {
    const NoexceptMutexLock state_lock(state_mu_);
    state_.d_expert_slot_va = d_expert_slot_va;
}

void MoeArena::set_host_experts(const std::byte* base, uint64_t bytes) noexcept {
    const NoexceptMutexLock state_lock(state_mu_);
    state_.host_experts_base = base;
    state_.host_experts_bytes = bytes;
}

MoeArenaStats MoeArena::stats() const noexcept {
    const NoexceptMutexLock state_lock(state_mu_);
    return MoeArenaStats{
        .mapped_pages = state_.mapped_pages,
        .min_pages = state_.min_pages,
        .max_pages = state_.max_pages,
        .slot_capacity = cap_slots_for_cfg(cfg_, state_.mapped_pages),
        .hot_expert_count = state_.hot_expert_count,
        .in_flight_promotion_count = state_.in_flight_count,
        .eviction_count = state_.eviction_count,
        .promotion_commit_count = state_.promotion_commit_count,
    };
}

VmmDevicePtr MoeArena::d_expert_slot_va() const noexcept {
    const NoexceptMutexLock state_lock(state_mu_);
    return state_.d_expert_slot_va;
}

size_t MoeArena::cap_slots(size_t pages) const noexcept {
    return cap_slots_for_cfg(cfg_, pages);
}

int32_t MoeArena::expert_slot(uint32_t layer, uint32_t expert) const noexcept {
    if (layer >= cfg_.config.num_layers || expert >= cfg_.config.num_experts) {
        return -1;
    }
    const NoexceptMutexLock state_lock(state_mu_);
    const size_t idx = (static_cast<size_t>(layer) * cfg_.config.num_experts) + expert;
    return state_.expert_to_slot[idx];
}

VmmDevicePtr MoeArena::expert_va(uint32_t layer, uint32_t expert) const noexcept {
    if (layer >= cfg_.config.num_layers || expert >= cfg_.config.num_experts) {
        return 0ULL;
    }
    const NoexceptMutexLock state_lock(state_mu_);
    const size_t idx = (static_cast<size_t>(layer) * cfg_.config.num_experts) + expert;
    const int32_t slot = state_.expert_to_slot[idx];
    if (slot < 0) {
        return 0ULL;
    }
    return cfg_.base_va + (static_cast<uint64_t>(slot) * cfg_.config.blob_stride_bytes);
}

VmmDevicePtr MoeArena::slot_va(size_t slot) const noexcept {
    if (slot >= cfg_.total_experts || cfg_.base_va == 0ULL) {
        return 0ULL;
    }
    return cfg_.base_va + (static_cast<uint64_t>(slot) * cfg_.config.blob_stride_bytes);
}

int32_t MoeArena::slot_expert(size_t slot) const noexcept {
    const NoexceptMutexLock state_lock(state_mu_);
    if (slot >= state_.slot_to_expert.size()) {
        return -1;
    }
    return state_.slot_to_expert[slot];
}

float MoeArena::expert_score(uint32_t layer, uint32_t expert) const noexcept {
    if (layer >= cfg_.config.num_layers || expert >= cfg_.config.num_experts) {
        return 0.0F;
    }
    const NoexceptMutexLock state_lock(state_mu_);
    const size_t idx = (static_cast<size_t>(layer) * cfg_.config.num_experts) + expert;
    return state_.scores[idx];
}

std::vector<int32_t> MoeArena::snapshot_slot_table() const {
    const std::scoped_lock state_lock(state_mu_);
    return state_.expert_to_slot;
}

const std::byte* MoeArena::host_expert_ptr(uint32_t layer, uint32_t expert) const noexcept {
    if (layer >= cfg_.config.num_layers || expert >= cfg_.config.num_experts) {
        return nullptr;
    }
    const NoexceptMutexLock state_lock(state_mu_);
    if (cfg_.config.backing_mode != MoeBackingMode::HybridPinned ||
        state_.host_experts_base == nullptr) {
        return nullptr;
    }
    const uint64_t flat = (static_cast<uint64_t>(layer) * cfg_.config.num_experts) + expert;
    const uint64_t byte_off = flat * cfg_.config.blob_stride_bytes;
    if (byte_off + cfg_.config.blob_stride_bytes > state_.host_experts_bytes) {
        return nullptr;
    }
    return state_.host_experts_base + byte_off;
}

// ---- MoePrefillStreamCoordinator ----

VmmOutcome<MoePrefillStreamCoordinator>
MoePrefillStreamCoordinator::create(VmmDevicePtr scratch_va, uint64_t scratch_bytes,
                                    uint64_t blob_stride_bytes, size_t batch_slots) {
    if (scratch_va == 0ULL || blob_stride_bytes == 0ULL || batch_slots == 0U) {
        return VmmOutcome<MoePrefillStreamCoordinator>::failure(
            WARP_ERR_INVALID_ARG, "invalid MoePrefillStreamCoordinator arguments");
    }
    uint64_t bank_bytes = 0ULL;
    uint64_t total_required = 0ULL;
    if (!checked_mul_u64(static_cast<uint64_t>(batch_slots), blob_stride_bytes, bank_bytes) ||
        !checked_mul_u64(2ULL, bank_bytes, total_required) || total_required > scratch_bytes) {
        return VmmOutcome<MoePrefillStreamCoordinator>::failure(
            WARP_ERR_INVALID_ARG, "scratch buffer too small for double-buffered MoE streaming");
    }
    if (uint64_t scratch_end = 0ULL; !checked_add_u64(scratch_va, total_required, scratch_end)) {
        return VmmOutcome<MoePrefillStreamCoordinator>::failure(
            WARP_ERR_INVALID_ARG, "scratch buffer too small for double-buffered MoE streaming");
    }

    MoePrefillStreamCoordinator coord;
    coord.scratch_va_ = scratch_va;
    coord.blob_stride_bytes_ = blob_stride_bytes;
    coord.bank_bytes_ = bank_bytes;
    coord.batch_slots_ = batch_slots;
    return VmmOutcome<MoePrefillStreamCoordinator>::success(coord);
}

VmmDevicePtr MoePrefillStreamCoordinator::bank_base_va(uint32_t bank) const noexcept {
    if (!valid() || bank > 1U) {
        return 0ULL;
    }
    return scratch_va_ + (static_cast<uint64_t>(bank) * bank_bytes_);
}

VmmDevicePtr MoePrefillStreamCoordinator::slot_va(uint32_t bank,
                                                  size_t slot_in_bank) const noexcept {
    if (!valid() || bank > 1U || slot_in_bank >= batch_slots_) {
        return 0ULL;
    }
    return bank_base_va(bank) + (static_cast<uint64_t>(slot_in_bank) * blob_stride_bytes_);
}

std::vector<MoeStreamBatch>
MoePrefillStreamCoordinator::plan_layer(const MoeArena& arena, uint32_t layer,
                                        std::span<const uint32_t> active_experts) const {
    const MoeArenaConfig& cfg = arena.config();
    std::vector<MoeStreamBatch> batches;
    if (!valid() || layer >= cfg.num_layers || cfg.blob_stride_bytes != blob_stride_bytes_) {
        return batches;
    }

    const uint32_t num_experts = cfg.num_experts;
    std::vector<uint32_t> cold;
    if (active_experts.empty()) {
        cold.reserve(num_experts);
        for (uint32_t e = 0U; e < num_experts; ++e) {
            if (arena.expert_slot(layer, e) < 0) {
                cold.push_back(e);
            }
        }
    } else {
        cold.reserve(active_experts.size());
        std::vector<uint8_t> seen(num_experts, 0U);
        for (const uint32_t e : active_experts) {
            if (e < num_experts && seen[e] == 0U && arena.expert_slot(layer, e) < 0) {
                seen[e] = 1U;
                cold.push_back(e);
            }
        }
    }

    uint32_t bank = 0U;
    for (size_t offset = 0U; offset < cold.size(); offset += batch_slots_) {
        const size_t count = std::min(batch_slots_, cold.size() - offset);
        MoeStreamBatch batch{};
        batch.bank = bank;
        batch.copies.reserve(count);
        for (size_t s = 0U; s < count; ++s) {
            const uint32_t e = cold[offset + s];
            const uint64_t flat = (static_cast<uint64_t>(layer) * num_experts) + e;
            batch.copies.push_back(MoeStreamCopyItem{
                .layer = layer,
                .expert = e,
                .dst_va = slot_va(bank, s),
                .host_byte_offset = flat * blob_stride_bytes_,
            });
        }
        batches.push_back(std::move(batch));
        bank ^= 1U;
    }
    return batches;
}

warp_status_t MoePrefillStreamCoordinator::build_expert_ptrs(
    const MoeArena& arena, uint32_t layer, const MoeStreamBatch& batch,
    std::span<VmmDevicePtr> out_expert_ptrs) const noexcept {
    const MoeArenaConfig& cfg = arena.config();
    if (!valid() || layer >= cfg.num_layers || cfg.blob_stride_bytes != blob_stride_bytes_ ||
        out_expert_ptrs.size() != cfg.num_experts) {
        return WARP_ERR_INVALID_ARG;
    }
    for (uint32_t e = 0U; e < cfg.num_experts; ++e) {
        out_expert_ptrs[e] = arena.expert_va(layer, e);
    }
    for (const MoeStreamCopyItem& item : batch.copies) {
        if (item.layer != layer || item.expert >= cfg.num_experts || item.dst_va == 0ULL) {
            return WARP_ERR_INVALID_ARG;
        }
        out_expert_ptrs[item.expert] = item.dst_va;
    }
    return WARP_OK;
}

warp_status_t
MoePrefillStreamCoordinator::enqueue_batch_copies(const MoeArena& arena,
                                                  const MoeStreamBatch& batch,
                                                  VmmStreamHandle copy_stream) const noexcept {
    const MoeArenaConfig& cfg = arena.config();
    if (!valid() || cfg.blob_stride_bytes != blob_stride_bytes_) {
        return WARP_ERR_INVALID_ARG;
    }
    const bool backend_active =
        has_active_transfer_backend(cfg.transfer_ops, arena.d_expert_slot_va());
    for (const MoeStreamCopyItem& item : batch.copies) {
        if (const warp_status_t st = enqueue_single_batch_copy(arena, item, blob_stride_bytes_,
                                                               backend_active, copy_stream);
            st != WARP_OK) {
            return st;
        }
    }
    return WARP_OK;
}

} // namespace warp
