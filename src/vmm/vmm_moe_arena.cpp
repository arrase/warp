#include "warp/vmm_moe_arena.hpp"

#include "vmm_internal.hpp"
#include "warp/noexcept_mutex_lock.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace warp {
namespace {

[[nodiscard]] bool is_valid_moe_config(const MoeArenaConfig& cfg, uint32_t& out_total_experts,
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
    out_total_experts = static_cast<uint32_t>(total_experts_u64);
    out_virtual_bytes = align_up_u64(total_bytes, kVmmPageBytes);
    return out_virtual_bytes > 0ULL;
}

[[nodiscard]] bool has_active_transfer_backend(const MoeTransferOps& ops,
                                               VmmDevicePtr d_expert_slot_va) noexcept {
    return d_expert_slot_va != 0ULL || ops.upload_slot_table_async != nullptr ||
           ops.copy_h2d_async != nullptr || ops.copy_d2d_async != nullptr ||
           ops.load_direct_to_vram != nullptr;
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

} // namespace

// ---- MoeArena ----

MoeArena::MoeArena(PrivateTag, VirtualArena arena, StreamQuiescer& quiescer,
                   const MoeArenaConfig& config, size_t max_pages)
    : arena_(std::move(arena)), quiescer_(&quiescer), num_layers_(config.num_layers),
      num_experts_(config.num_experts), total_experts_(config.num_layers * config.num_experts),
      blob_stride_bytes_(config.blob_stride_bytes), backing_mode_(config.backing_mode),
      ewma_decay_(config.ewma_decay), hysteresis_ratio_(config.hysteresis_ratio),
      max_in_flight_promotions_(config.max_in_flight_promotions),
      default_compute_stream_(config.default_compute_stream), transfer_ops_(config.transfer_ops),
      base_va_(arena_.base_va()), reserved_bytes_(arena_.reserved_bytes()),
      usable_bytes_(arena_.usable_bytes()), total_virtual_pages_(arena_.usable_pages()),
      host_experts_base_(config.host_experts_base), host_experts_bytes_(config.host_experts_bytes),
      d_expert_slot_va_(config.d_expert_slot_va), min_pages_(config.min_pages),
      max_pages_(max_pages), expert_to_slot_(total_experts_, -1),
      slot_to_expert_(total_experts_, -1), scores_(total_experts_, 0.0F) {
    in_flight_.reserve(max_in_flight_promotions_);
}

MoeArena::~MoeArena() noexcept {
    const NoexceptMutexLock transition_lock(transition_mu_);
    cancel_promotions_transition(0U);
    arena_.reset();
    const NoexceptMutexLock state_lock(state_mu_);
    mapped_pages_ = 0U;
    hot_expert_count_ = 0U;
    in_flight_count_ = 0U;
}

VmmOutcome<std::unique_ptr<MoeArena>> MoeArena::create(PhysicalPageReservoir& reservoir,
                                                       StreamQuiescer& quiescer,
                                                       const MoeArenaConfig& config) {
    uint32_t total_experts = 0U;
    uint64_t virtual_bytes = 0ULL;
    if (!is_valid_moe_config(config, total_experts, virtual_bytes)) {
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

    (void)total_experts;
    return VmmOutcome<std::unique_ptr<MoeArena>>::success(std::make_unique<MoeArena>(
        PrivateTag{}, std::move(*arena_out.value), quiescer, config, max_pages));
}

bool MoeArena::is_slot_in_flight_transition(size_t slot) const noexcept {
    return std::ranges::any_of(
        in_flight_, [slot](const PendingPromotion& p) noexcept { return p.target_slot == slot; });
}

bool MoeArena::is_expert_in_flight_transition(uint32_t expert_idx) const noexcept {
    return std::ranges::any_of(in_flight_, [expert_idx](const PendingPromotion& p) noexcept {
        return p.expert_idx == expert_idx;
    });
}

warp_status_t MoeArena::sync_stream_transition(VmmStreamHandle stream) const noexcept {
    const PhysicalPageReservoir* res = arena_.reservoir();
    if (res == nullptr || res->ops().stream_synchronize == nullptr) {
        return WARP_OK;
    }
    return res->ops().stream_synchronize(res->ops().ctx, stream);
}

warp_status_t MoeArena::transfer_expert_to_slot_transition(uint32_t expert_idx, size_t slot,
                                                           VmmStreamHandle stream) noexcept {
    const std::byte* host_base = nullptr;
    uint64_t host_bytes = 0ULL;
    VmmDevicePtr d_slot_va = 0ULL;
    {
        const NoexceptMutexLock state_lock(state_mu_);
        host_base = host_experts_base_;
        host_bytes = host_experts_bytes_;
        d_slot_va = d_expert_slot_va_;
    }

    const VmmDevicePtr dst_va = base_va_ + (static_cast<uint64_t>(slot) * blob_stride_bytes_);
    if (backing_mode_ == MoeBackingMode::HybridPinned) {
        if (transfer_ops_.copy_h2d_async == nullptr) {
            return has_active_transfer_backend(transfer_ops_, d_slot_va) ? WARP_ERR_UNSUPPORTED
                                                                         : WARP_OK;
        }
        const uint64_t byte_off = static_cast<uint64_t>(expert_idx) * blob_stride_bytes_;
        if (host_base == nullptr || (byte_off + blob_stride_bytes_) > host_bytes) {
            return WARP_ERR_INVALID_ARG;
        }
        return transfer_ops_.copy_h2d_async(transfer_ops_.ctx, dst_va, host_base + byte_off,
                                            static_cast<size_t>(blob_stride_bytes_), stream);
    }

    if (transfer_ops_.load_direct_to_vram == nullptr) {
        return has_active_transfer_backend(transfer_ops_, d_slot_va) ? WARP_ERR_UNSUPPORTED
                                                                     : WARP_OK;
    }
    const uint32_t layer = expert_idx / num_experts_;
    const uint32_t expert = expert_idx % num_experts_;
    return transfer_ops_.load_direct_to_vram(transfer_ops_.ctx, layer, expert, dst_va,
                                             static_cast<size_t>(blob_stride_bytes_), stream);
}

warp_status_t
MoeArena::quiesced_upload_and_sync_transition(VmmDevicePtr d_slot_va,
                                              VmmStreamHandle compute_stream) noexcept {
    const bool has_upload = (d_slot_va != 0ULL && transfer_ops_.upload_slot_table_async != nullptr);
    auto run_upload = [this, d_slot_va, compute_stream, has_upload]() noexcept -> warp_status_t {
        if (has_upload) {
            if (const warp_status_t up_st = transfer_ops_.upload_slot_table_async(
                    transfer_ops_.ctx, d_slot_va, expert_to_slot_.data(), expert_to_slot_.size(),
                    compute_stream);
                up_st != WARP_OK) {
                return up_st;
            }
            if (const warp_status_t sync_st = sync_stream_transition(compute_stream);
                sync_st != WARP_OK) {
                return sync_st;
            }
        }
        slot_table_dirty_ = false;
        return WARP_OK;
    };
    if (quiescer_ != nullptr) {
        return quiescer_->quiesce_and_run(run_upload);
    }
    return run_upload();
}

void MoeArena::cancel_promotions_transition(size_t min_slot_inclusive) noexcept {
    const bool any_cancelled =
        std::ranges::any_of(in_flight_, [min_slot_inclusive](const PendingPromotion& p) noexcept {
            return p.target_slot >= min_slot_inclusive;
        });
    if (!any_cancelled) {
        return;
    }
    if (quiescer_ != nullptr) {
        (void)quiescer_->quiesce_and_run([]() noexcept { return WARP_OK; });
    }
    size_t write_idx = 0U;
    for (const PendingPromotion p : in_flight_) {
        if (p.target_slot >= min_slot_inclusive) {
            if (p.event != nullptr && transfer_ops_.destroy_event != nullptr) {
                (void)transfer_ops_.destroy_event(transfer_ops_.ctx, p.event);
            }
        } else {
            in_flight_[write_idx++] = p;
        }
    }
    while (in_flight_.size() > write_idx) {
        in_flight_.pop_back();
    }
    const NoexceptMutexLock state_lock(state_mu_);
    in_flight_count_ = in_flight_.size();
}

warp_status_t MoeArena::seed_from_profile(std::span<const float> frequencies, size_t initial_pages,
                                          VmmStreamHandle copy_stream,
                                          VmmStreamHandle compute_stream) {
    const std::scoped_lock transition_lock(transition_mu_);
    compute_stream = resolve_compute_stream(compute_stream);
    if (const warp_status_t ready = detail::check_arena_ready(arena_); ready != WARP_OK) {
        return ready;
    }

    size_t cur_max_pages = 0U;
    size_t cur_mapped_pages = 0U;
    size_t prev_hot_count = 0U;
    VmmDevicePtr d_slot_va = 0ULL;
    {
        const std::scoped_lock state_lock(state_mu_);
        cur_max_pages = max_pages_;
        cur_mapped_pages = mapped_pages_;
        prev_hot_count = hot_expert_count_;
        d_slot_va = d_expert_slot_va_;
    }

    if (initial_pages > cur_max_pages || initial_pages > arena_.usable_pages()) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!frequencies.empty()) {
        if (frequencies.size() != total_experts_) {
            return WARP_ERR_INVALID_ARG;
        }
        for (const float f : frequencies) {
            if (!std::isfinite(f) || f < 0.0F) {
                return WARP_ERR_INVALID_ARG;
            }
        }
    }

    cancel_promotions_transition(0U);

    // Clear resident mappings before shrinking or overwriting live slots.
    {
        const std::scoped_lock state_lock(state_mu_);
        std::ranges::fill(expert_to_slot_, -1);
        std::ranges::fill(slot_to_expert_, -1);
        hot_expert_count_ = 0U;
    }
    slot_table_dirty_ = true;

    // On live re-seed or page shrink, upload cleared -1s and quiesce before overwriting/unmapping.
    if (prev_hot_count > 0U || cur_mapped_pages > initial_pages) {
        if (const warp_status_t q_st =
                quiesced_upload_and_sync_transition(d_slot_va, compute_stream);
            q_st != WARP_OK) {
            return q_st;
        }
    }

    if (cur_mapped_pages > initial_pages) {
        const warp_status_t unmap_st =
            unmap_tail_descending(arena_, cur_mapped_pages, initial_pages);
        cur_mapped_pages = arena_.mapped_pages();
        {
            const std::scoped_lock state_lock(state_mu_);
            mapped_pages_ = cur_mapped_pages;
        }
        if (unmap_st != WARP_OK) {
            return unmap_st;
        }
    } else if (cur_mapped_pages < initial_pages) {
        const warp_status_t map_st =
            arena_.map_range(cur_mapped_pages, initial_pages - cur_mapped_pages);
        cur_mapped_pages = arena_.mapped_pages();
        {
            const std::scoped_lock state_lock(state_mu_);
            mapped_pages_ = cur_mapped_pages;
        }
        if (map_st != WARP_OK) {
            return map_st;
        }
    }

    std::vector<float> scores_snap(total_experts_, 0.0F);
    if (!frequencies.empty()) {
        std::ranges::copy(frequencies, scores_snap.begin());
    } else {
        const float uniform = 1.0F / static_cast<float>(total_experts_);
        std::ranges::fill(scores_snap, uniform);
    }
    {
        const std::scoped_lock state_lock(state_mu_);
        scores_ = scores_snap;
    }

    std::vector<uint32_t> order(total_experts_);
    std::iota(order.begin(), order.end(), 0U);
    std::ranges::stable_sort(order, [&scores_snap](uint32_t a, uint32_t b) noexcept {
        return scores_snap[a] > scores_snap[b];
    });

    const size_t hot_count = std::min<size_t>(total_experts_, cap_slots(cur_mapped_pages));
    size_t seeded_count = 0U;
    for (size_t slot = 0U; slot < hot_count; ++slot) {
        const uint32_t expert_idx = order[slot];
        if (const warp_status_t xfer_st =
                transfer_expert_to_slot_transition(expert_idx, slot, copy_stream);
            xfer_st != WARP_OK) {
            if (seeded_count > 0U && copy_stream != compute_stream) {
                (void)sync_stream_transition(copy_stream);
            }
            (void)quiesced_upload_and_sync_transition(d_slot_va, compute_stream);
            return xfer_st;
        }
        ++seeded_count;
    }

    // Prevent cross-stream RAW race: finish seed DMAs on copy_stream before exposing slots on
    // compute_stream via d_expert_slot.
    if (seeded_count > 0U && copy_stream != compute_stream) {
        if (const warp_status_t sync_st = sync_stream_transition(copy_stream); sync_st != WARP_OK) {
            return sync_st;
        }
    }

    {
        const std::scoped_lock state_lock(state_mu_);
        for (size_t slot = 0U; slot < seeded_count; ++slot) {
            const uint32_t expert_idx = order[slot];
            expert_to_slot_[expert_idx] = static_cast<int32_t>(slot);
            slot_to_expert_[slot] = static_cast<int32_t>(expert_idx);
        }
        hot_expert_count_ = seeded_count;
    }

    slot_table_dirty_ = true;
    return quiesced_upload_and_sync_transition(d_slot_va, compute_stream);
}

warp_status_t MoeArena::record_activations(std::span<const uint32_t> counts_per_expert) {
    if (counts_per_expert.size() != total_experts_) {
        return WARP_ERR_INVALID_ARG;
    }
    const std::scoped_lock state_lock(state_mu_);
    for (size_t e = 0U; e < total_experts_; ++e) {
        scores_[e] = (ewma_decay_ * scores_[e]) + static_cast<float>(counts_per_expert[e]);
    }
    return WARP_OK;
}

warp_status_t MoeArena::record_layer_activations(uint32_t layer,
                                                 std::span<const uint32_t> counts_per_expert) {
    if (layer >= num_layers_ || counts_per_expert.size() != num_experts_) {
        return WARP_ERR_INVALID_ARG;
    }
    const std::scoped_lock state_lock(state_mu_);
    const size_t base = static_cast<size_t>(layer) * static_cast<size_t>(num_experts_);
    for (size_t i = 0U; i < num_experts_; ++i) {
        scores_[base + i] =
            (ewma_decay_ * scores_[base + i]) + static_cast<float>(counts_per_expert[i]);
    }
    return WARP_OK;
}

VmmOutcome<size_t> MoeArena::submit_pending_promotions(VmmStreamHandle copy_stream,
                                                       VmmStreamHandle compute_stream) {
    const std::scoped_lock transition_lock(transition_mu_);
    compute_stream = resolve_compute_stream(compute_stream);
    if (const warp_status_t ready = detail::check_arena_ready(arena_); ready != WARP_OK) {
        return VmmOutcome<size_t>::failure(ready, "MoeArena is not ready");
    }

    size_t cur_mapped_pages = 0U;
    size_t cur_hot_count = 0U;
    VmmDevicePtr d_slot_va = 0ULL;
    std::vector<float> scores_snap;
    {
        const std::scoped_lock state_lock(state_mu_);
        cur_mapped_pages = mapped_pages_;
        cur_hot_count = hot_expert_count_;
        d_slot_va = d_expert_slot_va_;
        scores_snap = scores_;
    }

    const size_t cap = cap_slots(cur_mapped_pages);
    if (cap == 0U || in_flight_.size() >= max_in_flight_promotions_) {
        return VmmOutcome<size_t>::success(0U);
    }

    const size_t budget = max_in_flight_promotions_ - in_flight_.size();

    std::vector<uint32_t> cold_cands;
    cold_cands.reserve(total_experts_);
    for (uint32_t e = 0U; e < total_experts_; ++e) {
        if (expert_to_slot_[e] < 0 && !is_expert_in_flight_transition(e) && scores_snap[e] > 0.0F) {
            cold_cands.push_back(e);
        }
    }
    if (cold_cands.empty()) {
        return VmmOutcome<size_t>::success(0U);
    }
    std::ranges::stable_sort(cold_cands, [&scores_snap](uint32_t a, uint32_t b) noexcept {
        return scores_snap[a] > scores_snap[b];
    });

    std::vector<size_t> free_slots;
    free_slots.reserve(cap);
    for (size_t s = 0U; s < cap; ++s) {
        if (slot_to_expert_[s] < 0 && !is_slot_in_flight_transition(s)) {
            free_slots.push_back(s);
        }
    }

    auto stage_one = [&](uint32_t expert_idx, size_t slot) -> warp_status_t {
        if (const warp_status_t xfer_st =
                transfer_expert_to_slot_transition(expert_idx, slot, copy_stream);
            xfer_st != WARP_OK) {
            return xfer_st;
        }
        MoeEventHandle ev = nullptr;
        if (transfer_ops_.record_event != nullptr) {
            if (const warp_status_t ev_st =
                    transfer_ops_.record_event(transfer_ops_.ctx, copy_stream, &ev);
                ev_st != WARP_OK) {
                return ev_st;
            }
        }
        in_flight_.push_back(PendingPromotion{
            .expert_idx = expert_idx,
            .target_slot = slot,
            .event = ev,
        });
        {
            const std::scoped_lock state_lock(state_mu_);
            in_flight_count_ = in_flight_.size();
        }
        return WARP_OK;
    };

    size_t submitted = 0U;
    size_t cold_cursor = 0U;

    // Phase 1: Fill free slots immediately with zero quiesce overhead.
    for (size_t fi = 0U;
         fi < free_slots.size() && cold_cursor < cold_cands.size() && submitted < budget; ++fi) {
        if (const warp_status_t st = stage_one(cold_cands[cold_cursor], free_slots[fi]);
            st != WARP_OK) {
            return VmmOutcome<size_t>::failure(st, "MoeArena failed to stage free-slot promotion");
        }
        ++cold_cursor;
        ++submitted;
    }

    // Phase 2: Replace coldest hot victims strictly above hysteresis_ratio_, uploading -1s and
    // quiescing compute_stream inside gate_mu_ before copy_stream writes into victim slots.
    if (submitted < budget && cold_cursor < cold_cands.size()) {
        struct HotVictim {
            uint32_t expert_idx = 0U;
            size_t slot = 0U;
            float score = 0.0F;
        };
        std::vector<HotVictim> hot_victims;
        hot_victims.reserve(cur_hot_count);
        for (size_t s = 0U; s < cap; ++s) {
            if (slot_to_expert_[s] >= 0) {
                const auto e = static_cast<uint32_t>(slot_to_expert_[s]);
                hot_victims.push_back(
                    HotVictim{.expert_idx = e, .slot = s, .score = scores_snap[e]});
            }
        }
        std::ranges::sort(hot_victims, [](const HotVictim& a, const HotVictim& b) noexcept {
            if (a.score != b.score) {
                return a.score < b.score;
            }
            return a.slot > b.slot;
        });

        struct PlannedSwap {
            uint32_t cold_expert = 0U;
            uint32_t victim_expert = 0U;
            size_t slot = 0U;
        };
        std::vector<PlannedSwap> swaps;
        for (size_t hi = 0U; hi < hot_victims.size() && cold_cursor < cold_cands.size() &&
                             (submitted + swaps.size()) < budget;
             ++hi) {
            const uint32_t cand = cold_cands[cold_cursor];
            if (scores_snap[cand] > (hot_victims[hi].score * hysteresis_ratio_)) {
                swaps.push_back(PlannedSwap{
                    .cold_expert = cand,
                    .victim_expert = hot_victims[hi].expert_idx,
                    .slot = hot_victims[hi].slot,
                });
                ++cold_cursor;
            } else {
                break;
            }
        }

        if (!swaps.empty()) {
            {
                const std::scoped_lock state_lock(state_mu_);
                for (const PlannedSwap& sw : swaps) {
                    expert_to_slot_[sw.victim_expert] = -1;
                    slot_to_expert_[sw.slot] = -1;
                    --hot_expert_count_;
                    ++eviction_count_;
                }
            }
            slot_table_dirty_ = true;
            if (const warp_status_t q_st =
                    quiesced_upload_and_sync_transition(d_slot_va, compute_stream);
                q_st != WARP_OK) {
                return VmmOutcome<size_t>::failure(
                    q_st,
                    "MoeArena failed to quiesce and upload slot table before victim eviction");
            }
            for (const PlannedSwap& sw : swaps) {
                if (const warp_status_t st = stage_one(sw.cold_expert, sw.slot); st != WARP_OK) {
                    return VmmOutcome<size_t>::failure(
                        st, "MoeArena failed to stage victim-replacement promotion");
                }
                ++submitted;
            }
        }
    }

    return VmmOutcome<size_t>::success(submitted);
}

VmmOutcome<size_t> MoeArena::poll_and_commit_promotions(VmmStreamHandle compute_stream) {
    const std::scoped_lock transition_lock(transition_mu_);
    compute_stream = resolve_compute_stream(compute_stream);
    if (const warp_status_t ready = detail::check_arena_ready(arena_); ready != WARP_OK) {
        return VmmOutcome<size_t>::failure(ready, "MoeArena is not ready");
    }

    size_t cur_mapped_pages = 0U;
    VmmDevicePtr d_slot_va = 0ULL;
    {
        const std::scoped_lock state_lock(state_mu_);
        cur_mapped_pages = mapped_pages_;
        d_slot_va = d_expert_slot_va_;
    }

    const size_t cap = cap_slots(cur_mapped_pages);
    size_t committed = 0U;
    std::vector<PendingPromotion> still_pending;
    still_pending.reserve(in_flight_.size());

    for (size_t i = 0U; i < in_flight_.size(); ++i) {
        const PendingPromotion& p = in_flight_[i];
        bool done = true;
        if (p.event != nullptr && transfer_ops_.query_event != nullptr) {
            if (const warp_status_t q_st =
                    transfer_ops_.query_event(transfer_ops_.ctx, p.event, &done);
                q_st != WARP_OK) {
                for (size_t j = i; j < in_flight_.size(); ++j) {
                    still_pending.push_back(in_flight_[j]);
                }
                in_flight_ = std::move(still_pending);
                {
                    const std::scoped_lock state_lock(state_mu_);
                    in_flight_count_ = in_flight_.size();
                }
                return VmmOutcome<size_t>::failure(q_st, "MoeArena query_event failed");
            }
        }
        if (!done) {
            still_pending.push_back(p);
            continue;
        }
        if (p.event != nullptr && transfer_ops_.destroy_event != nullptr) {
            (void)transfer_ops_.destroy_event(transfer_ops_.ctx, p.event);
        }
        if (p.target_slot < cap && slot_to_expert_[p.target_slot] < 0 &&
            expert_to_slot_[p.expert_idx] < 0) {
            {
                const std::scoped_lock state_lock(state_mu_);
                expert_to_slot_[p.expert_idx] = static_cast<int32_t>(p.target_slot);
                slot_to_expert_[p.target_slot] = static_cast<int32_t>(p.expert_idx);
                ++hot_expert_count_;
                ++promotion_commit_count_;
            }
            slot_table_dirty_ = true;
            ++committed;
        }
    }
    in_flight_ = std::move(still_pending);
    {
        const std::scoped_lock state_lock(state_mu_);
        in_flight_count_ = in_flight_.size();
    }

    if (slot_table_dirty_) {
        if (const warp_status_t up_st =
                quiesced_upload_and_sync_transition(d_slot_va, compute_stream);
            up_st != WARP_OK) {
            return VmmOutcome<size_t>::failure(up_st,
                                               "MoeArena failed to upload committed slot table");
        }
    }
    return VmmOutcome<size_t>::success(committed);
}

warp_status_t MoeArena::retract_tail_pages_transition(size_t target_pages,
                                                      VmmStreamHandle compute_stream) {
    compute_stream = resolve_compute_stream(compute_stream);
    if (const warp_status_t ready = detail::check_arena_ready(arena_); ready != WARP_OK) {
        return ready;
    }

    size_t cur_mapped_pages = 0U;
    VmmDevicePtr d_slot_va = 0ULL;
    std::vector<float> scores_snap;
    {
        const std::scoped_lock state_lock(state_mu_);
        cur_mapped_pages = mapped_pages_;
        d_slot_va = d_expert_slot_va_;
        scores_snap = scores_;
    }

    if (target_pages >= cur_mapped_pages) {
        return WARP_OK;
    }

    const size_t old_cap = cap_slots(cur_mapped_pages);
    const size_t new_cap = cap_slots(target_pages);

    cancel_promotions_transition(new_cap);

    std::vector<size_t> tail_occupied;
    tail_occupied.reserve(old_cap - new_cap);
    for (size_t s = new_cap; s < old_cap; ++s) {
        if (slot_to_expert_[s] >= 0) {
            tail_occupied.push_back(s);
        }
    }

    struct PlannedReloc {
        size_t src_slot = 0U;
        size_t dst_slot = 0U;
    };
    std::vector<PlannedReloc> relocs;
    if (transfer_ops_.copy_d2d_async != nullptr && !tail_occupied.empty() && new_cap > 0U) {
        std::ranges::stable_sort(tail_occupied,
                                 [this, &scores_snap](size_t sa, size_t sb) noexcept {
                                     return scores_snap[static_cast<size_t>(slot_to_expert_[sa])] >
                                            scores_snap[static_cast<size_t>(slot_to_expert_[sb])];
                                 });
        std::vector<size_t> interior_free;
        for (size_t f = 0U; f < new_cap; ++f) {
            if (slot_to_expert_[f] < 0 && !is_slot_in_flight_transition(f)) {
                interior_free.push_back(f);
            }
        }
        const size_t reloc_count = std::min(tail_occupied.size(), interior_free.size());
        relocs.reserve(reloc_count);
        for (size_t i = 0U; i < reloc_count; ++i) {
            relocs.push_back(
                PlannedReloc{.src_slot = tail_occupied[i], .dst_slot = interior_free[i]});
        }
    }

    // Execute D2D compaction + slot-table eviction/upload + compute_stream sync strictly inside
    // quiesce_and_run so no compute kernel can reference tail slots before arena_.unmap_pages().
    if (!tail_occupied.empty() || slot_table_dirty_) {
        const bool has_upload =
            (d_slot_va != 0ULL && transfer_ops_.upload_slot_table_async != nullptr);
        auto run_reloc_and_upload = [&]() noexcept -> warp_status_t {
            size_t completed_relocs = 0U;
            for (const PlannedReloc& r : relocs) {
                const VmmDevicePtr dst_va =
                    base_va_ + (static_cast<uint64_t>(r.dst_slot) * blob_stride_bytes_);
                const VmmDevicePtr src_va =
                    base_va_ + (static_cast<uint64_t>(r.src_slot) * blob_stride_bytes_);
                if (const warp_status_t d2d_st = transfer_ops_.copy_d2d_async(
                        transfer_ops_.ctx, dst_va, src_va, static_cast<size_t>(blob_stride_bytes_),
                        compute_stream);
                    d2d_st != WARP_OK) {
                    break;
                }
                ++completed_relocs;
            }

            {
                const NoexceptMutexLock state_lock(state_mu_);
                for (size_t i = 0U; i < completed_relocs; ++i) {
                    const PlannedReloc& r = relocs[i];
                    const int32_t expert_idx = slot_to_expert_[r.src_slot];
                    slot_to_expert_[r.dst_slot] = expert_idx;
                    expert_to_slot_[static_cast<size_t>(expert_idx)] =
                        static_cast<int32_t>(r.dst_slot);
                    slot_to_expert_[r.src_slot] = -1;
                    slot_table_dirty_ = true;
                }
                for (size_t s = new_cap; s < old_cap; ++s) {
                    if (slot_to_expert_[s] >= 0) {
                        const auto expert_idx = static_cast<size_t>(slot_to_expert_[s]);
                        expert_to_slot_[expert_idx] = -1;
                        slot_to_expert_[s] = -1;
                        --hot_expert_count_;
                        ++eviction_count_;
                        slot_table_dirty_ = true;
                    }
                }
            }

            bool did_upload = false;
            if (slot_table_dirty_) {
                if (has_upload) {
                    if (const warp_status_t up_st = transfer_ops_.upload_slot_table_async(
                            transfer_ops_.ctx, d_slot_va, expert_to_slot_.data(),
                            expert_to_slot_.size(), compute_stream);
                        up_st != WARP_OK) {
                        if (completed_relocs > 0U) {
                            (void)sync_stream_transition(compute_stream);
                        }
                        return up_st;
                    }
                    did_upload = true;
                }
                slot_table_dirty_ = false;
            }
            if (completed_relocs > 0U || did_upload) {
                if (const warp_status_t sync_st = sync_stream_transition(compute_stream);
                    sync_st != WARP_OK) {
                    return sync_st;
                }
            }
            return WARP_OK;
        };

        const warp_status_t q_st = (quiescer_ != nullptr)
                                       ? quiescer_->quiesce_and_run(run_reloc_and_upload)
                                       : run_reloc_and_upload();
        if (q_st != WARP_OK) {
            return q_st;
        }
    }

    const warp_status_t unmap_st = unmap_tail_descending(arena_, cur_mapped_pages, target_pages);
    const size_t after_mapped = arena_.mapped_pages();
    {
        const std::scoped_lock state_lock(state_mu_);
        mapped_pages_ = after_mapped;
    }
    return unmap_st;
}

warp_status_t MoeArena::retract_tail_pages(size_t target_pages, VmmStreamHandle compute_stream) {
    const std::scoped_lock transition_lock(transition_mu_);
    return retract_tail_pages_transition(target_pages, compute_stream);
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
        cur_max_pages = max_pages_;
        cur_mapped_pages = mapped_pages_;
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
        mapped_pages_ = after_mapped;
    }
    return map_st;
}

size_t MoeArena::reclaimable_pages() const noexcept {
    const NoexceptMutexLock state_lock(state_mu_);
    return (mapped_pages_ > min_pages_) ? (mapped_pages_ - min_pages_) : 0U;
}

size_t MoeArena::reclaim_pages(size_t max_pages) {
    const std::scoped_lock transition_lock(transition_mu_);
    size_t before = 0U;
    size_t cur_min = 0U;
    {
        const std::scoped_lock state_lock(state_mu_);
        before = mapped_pages_;
        cur_min = min_pages_;
    }
    if (max_pages == 0U || before <= cur_min) {
        return 0U;
    }
    const size_t to_reclaim = std::min(max_pages, before - cur_min);
    (void)retract_tail_pages_transition(before - to_reclaim, default_compute_stream_);
    size_t after = 0U;
    {
        const std::scoped_lock state_lock(state_mu_);
        after = mapped_pages_;
    }
    return (before > after) ? (before - after) : 0U;
}

warp_status_t MoeArena::set_page_cap(size_t new_cap_pages) {
    const std::scoped_lock transition_lock(transition_mu_);
    if (const warp_status_t ready = detail::check_arena_ready(arena_); ready != WARP_OK) {
        return ready;
    }
    const size_t clamped = std::min(new_cap_pages, arena_.usable_pages());
    size_t cur_mapped = 0U;
    {
        const std::scoped_lock state_lock(state_mu_);
        cur_mapped = mapped_pages_;
    }
    if (cur_mapped > clamped) {
        if (const warp_status_t st =
                retract_tail_pages_transition(clamped, default_compute_stream_);
            st != WARP_OK) {
            return st;
        }
    }
    const std::scoped_lock state_lock(state_mu_);
    max_pages_ = clamped;
    min_pages_ = std::min(min_pages_, max_pages_);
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
    desc.callbacks.mapped_pages_fn = [this]() noexcept { return mapped_pages(); };
    desc.callbacks.reclaimable_pages_fn = [this]() noexcept { return reclaimable_pages(); };
    desc.callbacks.reclaim_pages_fn = [this](size_t max_pages) { return reclaim_pages(max_pages); };
    desc.callbacks.set_page_cap_fn = [this](size_t new_cap) { return set_page_cap(new_cap); };
    return desc;
}

void MoeArena::set_d_expert_slot_va(VmmDevicePtr d_expert_slot_va) noexcept {
    const NoexceptMutexLock state_lock(state_mu_);
    d_expert_slot_va_ = d_expert_slot_va;
}

void MoeArena::set_host_experts(const std::byte* base, uint64_t bytes) noexcept {
    const NoexceptMutexLock state_lock(state_mu_);
    host_experts_base_ = base;
    host_experts_bytes_ = bytes;
}

bool MoeArena::valid() const noexcept {
    return base_va_ != 0ULL;
}

VmmDevicePtr MoeArena::base_va() const noexcept {
    return base_va_;
}

size_t MoeArena::reserved_bytes() const noexcept {
    return reserved_bytes_;
}

size_t MoeArena::usable_bytes() const noexcept {
    return usable_bytes_;
}

size_t MoeArena::total_virtual_pages() const noexcept {
    return total_virtual_pages_;
}

size_t MoeArena::mapped_pages() const noexcept {
    const NoexceptMutexLock state_lock(state_mu_);
    return mapped_pages_;
}

size_t MoeArena::min_pages() const noexcept {
    const NoexceptMutexLock state_lock(state_mu_);
    return min_pages_;
}

size_t MoeArena::max_pages() const noexcept {
    const NoexceptMutexLock state_lock(state_mu_);
    return max_pages_;
}

VmmDevicePtr MoeArena::d_expert_slot_va() const noexcept {
    const NoexceptMutexLock state_lock(state_mu_);
    return d_expert_slot_va_;
}

size_t MoeArena::cap_slots(size_t pages) const noexcept {
    if (blob_stride_bytes_ == 0ULL || pages == 0U) {
        return 0U;
    }
    const uint64_t mapped_bytes = static_cast<uint64_t>(pages) * kVmmPageBytes;
    return static_cast<size_t>(
        std::min<uint64_t>(total_experts_, mapped_bytes / blob_stride_bytes_));
}

size_t MoeArena::slot_capacity() const noexcept {
    const NoexceptMutexLock state_lock(state_mu_);
    return cap_slots(mapped_pages_);
}

size_t MoeArena::hot_expert_count() const noexcept {
    const NoexceptMutexLock state_lock(state_mu_);
    return hot_expert_count_;
}

size_t MoeArena::in_flight_promotion_count() const noexcept {
    const NoexceptMutexLock state_lock(state_mu_);
    return in_flight_count_;
}

uint64_t MoeArena::eviction_count() const noexcept {
    const NoexceptMutexLock state_lock(state_mu_);
    return eviction_count_;
}

uint64_t MoeArena::promotion_commit_count() const noexcept {
    const NoexceptMutexLock state_lock(state_mu_);
    return promotion_commit_count_;
}

int32_t MoeArena::expert_slot(uint32_t layer, uint32_t expert) const noexcept {
    if (layer >= num_layers_ || expert >= num_experts_) {
        return -1;
    }
    const NoexceptMutexLock state_lock(state_mu_);
    const size_t idx = (static_cast<size_t>(layer) * num_experts_) + expert;
    return expert_to_slot_[idx];
}

VmmDevicePtr MoeArena::expert_va(uint32_t layer, uint32_t expert) const noexcept {
    if (layer >= num_layers_ || expert >= num_experts_) {
        return 0ULL;
    }
    const NoexceptMutexLock state_lock(state_mu_);
    const size_t idx = (static_cast<size_t>(layer) * num_experts_) + expert;
    const int32_t slot = expert_to_slot_[idx];
    if (slot < 0) {
        return 0ULL;
    }
    return base_va_ + (static_cast<uint64_t>(slot) * blob_stride_bytes_);
}

VmmDevicePtr MoeArena::slot_va(size_t slot) const noexcept {
    if (slot >= total_experts_ || base_va_ == 0ULL) {
        return 0ULL;
    }
    return base_va_ + (static_cast<uint64_t>(slot) * blob_stride_bytes_);
}

int32_t MoeArena::slot_expert(size_t slot) const noexcept {
    const NoexceptMutexLock state_lock(state_mu_);
    if (slot >= slot_to_expert_.size()) {
        return -1;
    }
    return slot_to_expert_[slot];
}

float MoeArena::expert_score(uint32_t layer, uint32_t expert) const noexcept {
    if (layer >= num_layers_ || expert >= num_experts_) {
        return 0.0F;
    }
    const NoexceptMutexLock state_lock(state_mu_);
    const size_t idx = (static_cast<size_t>(layer) * num_experts_) + expert;
    return scores_[idx];
}

std::vector<int32_t> MoeArena::snapshot_slot_table() const {
    const std::scoped_lock state_lock(state_mu_);
    return expert_to_slot_;
}

const std::byte* MoeArena::host_expert_ptr(uint32_t layer, uint32_t expert) const noexcept {
    if (layer >= num_layers_ || expert >= num_experts_) {
        return nullptr;
    }
    const NoexceptMutexLock state_lock(state_mu_);
    if (backing_mode_ != MoeBackingMode::HybridPinned || host_experts_base_ == nullptr) {
        return nullptr;
    }
    const uint64_t flat = (static_cast<uint64_t>(layer) * num_experts_) + expert;
    const uint64_t byte_off = flat * blob_stride_bytes_;
    if (byte_off + blob_stride_bytes_ > host_experts_bytes_) {
        return nullptr;
    }
    return host_experts_base_ + byte_off;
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
    uint64_t scratch_end = 0ULL;
    if (!checked_mul_u64(static_cast<uint64_t>(batch_slots), blob_stride_bytes, bank_bytes) ||
        !checked_mul_u64(2ULL, bank_bytes, total_required) || total_required > scratch_bytes ||
        !checked_add_u64(scratch_va, total_required, scratch_end)) {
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
    std::vector<MoeStreamBatch> batches;
    if (!valid() || layer >= arena.num_layers() ||
        arena.blob_stride_bytes() != blob_stride_bytes_) {
        return batches;
    }

    const uint32_t num_experts = arena.num_experts();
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
    if (!valid() || layer >= arena.num_layers() ||
        arena.blob_stride_bytes() != blob_stride_bytes_ ||
        out_expert_ptrs.size() != arena.num_experts()) {
        return WARP_ERR_INVALID_ARG;
    }
    for (uint32_t e = 0U; e < arena.num_experts(); ++e) {
        out_expert_ptrs[e] = arena.expert_va(layer, e);
    }
    for (const MoeStreamCopyItem& item : batch.copies) {
        if (item.layer != layer || item.expert >= arena.num_experts() || item.dst_va == 0ULL) {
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
    if (!valid() || arena.blob_stride_bytes() != blob_stride_bytes_) {
        return WARP_ERR_INVALID_ARG;
    }
    const MoeTransferOps& ops = arena.transfer_ops();
    const bool backend_active = has_active_transfer_backend(ops, arena.d_expert_slot_va());
    for (const MoeStreamCopyItem& item : batch.copies) {
        if (item.layer >= arena.num_layers() || item.expert >= arena.num_experts() ||
            item.dst_va == 0ULL) {
            return WARP_ERR_INVALID_ARG;
        }
        if (arena.backing_mode() == MoeBackingMode::HybridPinned) {
            if (ops.copy_h2d_async == nullptr) {
                if (backend_active) {
                    return WARP_ERR_UNSUPPORTED;
                }
                continue;
            }
            const std::byte* src = arena.host_expert_ptr(item.layer, item.expert);
            if (src == nullptr) {
                return WARP_ERR_INVALID_ARG;
            }
            if (const warp_status_t st =
                    ops.copy_h2d_async(ops.ctx, item.dst_va, src,
                                       static_cast<size_t>(blob_stride_bytes_), copy_stream);
                st != WARP_OK) {
                return st;
            }
        } else {
            if (ops.load_direct_to_vram == nullptr) {
                if (backend_active) {
                    return WARP_ERR_UNSUPPORTED;
                }
                continue;
            }
            if (const warp_status_t st =
                    ops.load_direct_to_vram(ops.ctx, item.layer, item.expert, item.dst_va,
                                            static_cast<size_t>(blob_stride_bytes_), copy_stream);
                st != WARP_OK) {
                return st;
            }
        }
    }
    return WARP_OK;
}

} // namespace warp
