#include "warp/scheduler/scheduler_core.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace warp::scheduler {
namespace {

[[nodiscard]] constexpr bool is_kv_capacity_error(warp_status_t st) noexcept {
    return st == WARP_REFUSED_CAPACITY || st == WARP_ERR_OUT_OF_MEMORY;
}

[[nodiscard]] constexpr bool is_unstarted_prefill(const RequestSlot& slot) noexcept {
    return slot.phase == SlotPhase::Prefilling && slot.prefilled_tokens == slot.prefix_hit_tokens;
}

void fill_prefill_plan(size_t slot_idx, const RequestSlot& slot, int q_offset, int chunk_len,
                       int prompt_len, StepPlan& out_plan) {
    out_plan.kind = StepKind::PrefillChunk;
    out_plan.prefill.slot_idx = slot_idx;
    out_plan.prefill.request_id = slot.request_id;
    out_plan.prefill.q_offset = q_offset;
    out_plan.prefill.chunk_len = chunk_len;
    out_plan.prefill.kv_len_after = q_offset + chunk_len;
    const std::span<const int32_t> chunk_span =
        slot.prompt_span().subspan(static_cast<size_t>(q_offset), static_cast<size_t>(chunk_len));
    out_plan.prefill.chunk_tokens.assign(chunk_span.begin(), chunk_span.end());
    out_plan.prefill.is_final_prompt_chunk = (out_plan.prefill.kv_len_after == prompt_len);
}

void fill_decode_plan_rows(std::span<const RequestSlot> slots, DecodePlan& dec) noexcept {
    for (const DecodeSlotSlice& sl : dec.slot_slices) {
        const RequestSlot& slot = slots[sl.slot_idx];
        for (int j = 0; j < sl.row_count; ++j) {
            const size_t ru = static_cast<size_t>(sl.start_row) + static_cast<size_t>(j);
            if (j == 0) {
                dec.token_ids[ru] = slot.last_token_id;
            } else if (sl.is_speculative) {
                dec.token_ids[ru] = slot.spec.pending_draft_tokens[static_cast<size_t>(j - 1)];
            } else {
                dec.token_ids[ru] = slot.grammar.pending_ff_tokens[static_cast<size_t>(j - 1)];
            }
            dec.positions[ru] = slot.kv_len + j;
            dec.kv_lens[ru] = slot.kv_len + j + 1;
            dec.row_to_seq[ru] = static_cast<int32_t>(sl.slot_idx);
            dec.max_kv_len = std::max(dec.max_kv_len, dec.kv_lens[ru]);
        }
    }
}

void clear_slot_spec_state(RequestSlot& slot) noexcept {
    slot.spec = RequestSlot::SpecState{};
}

[[nodiscard]] std::vector<int> distribute_extra_row_budget(std::span<const int> desired,
                                                           int extra_budget) {
    std::vector granted(desired.size(), 0);
    if (extra_budget <= 0 || desired.empty()) {
        return granted;
    }
    int total_desired = 0;
    for (const int d : desired) {
        total_desired += d;
    }
    if (total_desired <= extra_budget) {
        granted.assign(desired.begin(), desired.end());
        return granted;
    }
    int remaining = extra_budget;
    int prev_remaining = -1;
    while (remaining > 0 && remaining != prev_remaining) {
        prev_remaining = remaining;
        for (size_t i = 0U; i < desired.size(); ++i) {
            if (remaining > 0 && granted[i] < desired[i]) {
                ++granted[i];
                --remaining;
            }
        }
    }
    return granted;
}

[[nodiscard]] bool
should_cut_after_reasoning_step(sampling::ReasoningPhase pre_phase,
                                sampling::ReasoningPhase post_phase, bool pre_in_tool_call,
                                const sampling::PhaseSamplerHost& sampler) noexcept {
    using enum sampling::ReasoningPhase;
    if (post_phase == Forcing || post_phase == WaitingUtf8 ||
        sampler.next_forced_token().has_value()) {
        return true;
    }
    if (post_phase != pre_phase && (pre_phase != Thought || post_phase != SoftStop)) {
        return true;
    }
    return !pre_in_tool_call && sampler.controller().in_tool_call();
}

[[nodiscard]] bool validate_commit_input(const RequestSlot& slot,
                                         const SpecSlotCommitInput& in) noexcept {
    if (slot.phase != SlotPhase::Decoding || !slot.spec.kv_snapshot.active) {
        return false;
    }
    const int alloc_span = slot.spec.allocated_kv_len - slot.spec.base_kv_len;
    const size_t n = in.accepted_tokens.size();
    if (alloc_span <= 0 || std::cmp_greater(n, alloc_span)) {
        return false;
    }
    if (const std::array optional_sizes =
            {
                in.token_logprobs.size(),
                in.top_counts.size(),
                in.top_logprobs.size(),
                in.token_grammar_mutated.size(),
                in.token_is_forced.size(),
                in.token_finish_reasons.size(),
            };
        std::ranges::any_of(optional_sizes,
                            [n](size_t sz) noexcept { return sz != 0U && sz != n; })) {
        return false;
    }
    if (!in.cancelled && in.error_status == WARP_OK && n > 0U &&
        (in.sampler == nullptr || !in.sampler->initialized())) {
        return false;
    }
    return true;
}

void classify_spec_commit_event(StepEvent& ev, warp_finish_reason_t ext_reason, bool was_forced,
                                bool hit_limit,
                                const sampling::PhaseSamplerHost& sampler) noexcept {
    if (ev.status != WARP_OK) {
        ev.is_finished = true;
        ev.finish_reason = WARP_FINISH_ERROR;
    } else if (ext_reason != WARP_FINISH_NONE) {
        ev.is_finished = true;
        ev.finish_reason = ext_reason;
    } else if (!was_forced && sampler.controller().is_stop_token(ev.token_id)) {
        ev.is_finished = true;
        ev.finish_reason = WARP_FINISH_STOP;
    } else if (ev.is_finished || hit_limit) {
        ev.is_finished = true;
        ev.finish_reason = WARP_FINISH_LENGTH;
    } else {
        ev.finish_reason = WARP_FINISH_NONE;
    }
}

[[nodiscard]] DecodeSlotSlice resolve_decode_slot_slice(const DecodePlan& plan, size_t s) noexcept {
    if (!plan.slot_slices.empty()) {
        return plan.slot_slices[s];
    }
    return DecodeSlotSlice{
        .slot_idx = plan.slot_indices[s],
        .start_row = static_cast<int>(s),
        .row_count = 1,
        .ff_token_count = 0,
        .sample_last_row = true,
    };
}

[[nodiscard]] sampling::SamplingTokenResult build_commit_token_result(const SpecSlotCommitInput& in,
                                                                      size_t idx) noexcept {
    sampling::SamplingTokenResult res{};
    res.sampled_id = in.accepted_tokens[idx];
    res.sampled_logprob = in.token_logprobs.empty() ? 0.0F : in.token_logprobs[idx];
    res.top_count = in.top_counts.empty() ? 0U : in.top_counts[idx];
    if (!in.top_logprobs.empty()) {
        res.top_entries = in.top_logprobs[idx];
    }
    return res;
}

[[nodiscard]] StepEvent make_spec_error_event(uint64_t request_id,
                                              const SpecSlotCommitInput& in) noexcept {
    StepEvent ev{};
    ev.request_id = request_id;
    ev.token_id = -1;
    ev.logprob = -std::numeric_limits<float>::infinity();
    ev.phase = (in.sampler != nullptr && in.sampler->initialized())
                   ? in.sampler->phase()
                   : sampling::ReasoningPhase::Answer;
    ev.is_finished = true;
    ev.status = in.error_status;
    ev.grammar_mutated = in.grammar_mutated;
    ev.finish_reason = WARP_FINISH_ERROR;
    return ev;
}

[[nodiscard]] bool validate_media_spans(std::span<const MediaSpanDesc> spans, size_t prompt_len,
                                        int max_chunk_tokens, bool vision_is_causal) noexcept {
    int64_t prev_end = 0;
    const auto prompt_len_i64 = static_cast<int64_t>(prompt_len);
    for (const MediaSpanDesc& span : spans) {
        if (span.token_offset < 0 || span.token_count <= 0 ||
            (is_bidir_media_span(span, vision_is_causal) && span.token_count > max_chunk_tokens)) {
            return false;
        }
        const auto s = static_cast<int64_t>(span.token_offset);
        const int64_t e = s + static_cast<int64_t>(span.token_count);
        if (e > prompt_len_i64 || s < prev_end) {
            return false;
        }
        prev_end = e;
    }
    return true;
}

[[nodiscard]] int align_prefill_chunk_for_media_spans(int q_offset, int chunk_len,
                                                      std::span<const MediaSpanDesc> spans,
                                                      bool vision_is_causal) noexcept {
    int aligned_len = chunk_len;
    for (const MediaSpanDesc& span : spans) {
        if (!is_bidir_media_span(span, vision_is_causal)) {
            continue;
        }
        const int s = span.token_offset;
        const int e = span.token_offset + span.token_count;
        if (s < q_offset + aligned_len && e > q_offset + aligned_len) {
            if (s > q_offset) {
                aligned_len = s - q_offset;
            } else {
                return 0;
            }
        }
    }
    return aligned_len;
}

[[nodiscard]] GenerationRequest request_from_slot(RequestSlot& slot) {
    GenerationRequest req{};
    req.request_id = slot.request_id;
    req.prompt_tokens = std::move(slot.prompt_tokens);
    req.prompt_tokens_view = slot.prompt_tokens_view;
    req.max_new_tokens = slot.max_new_tokens;
    req.sampling = std::move(slot.sampling);
    req.reasoning = slot.reasoning;
    req.grammar_matcher = slot.grammar.matcher;
    req.grammar_after_thought = slot.grammar.after_thought;
    req.grammar_lazy_tool_trigger = slot.grammar.lazy_tool_trigger;
    req.media_spans = std::move(slot.media.spans);
    req.on_media_consumed = std::move(slot.media.on_consumed);
    return req;
}

[[nodiscard]] bool can_use_graph_for_bucket(const SchedulerConfig& config,
                                            const std::unordered_set<int>& captured_buckets,
                                            const CudaGraphsPoolBudget& graphs_budget,
                                            int bucket_rows) noexcept {
    if (!config.enable_cuda_graphs || bucket_rows <= 0) {
        return false;
    }
    if (captured_buckets.contains(bucket_rows)) {
        return true;
    }
    return graphs_budget.available_bytes() >= kEstimatedBytesPerGraph;
}

} // namespace

struct SchedulerCoreOps {
    struct DeferredSlot {
        uint64_t admission_seq = 0ULL;
        GenerationRequest req{};
    };

    [[nodiscard]] static bool has_request_id(const SchedulerCore& core,
                                             uint64_t request_id) noexcept {
        return std::ranges::any_of(core.slots_,
                                   [request_id](const RequestSlot& slot) noexcept {
                                       return slot.phase != SlotPhase::Free &&
                                              slot.request_id == request_id;
                                   }) ||
               std::ranges::any_of(core.waiting_,
                                   [request_id](const GenerationRequest& req) noexcept {
                                       return req.request_id == request_id;
                                   });
    }

    static void release_slot(SchedulerCore& core, size_t slot_idx) {
        RequestSlot& slot = core.slots_[slot_idx];
        if (slot.media.on_consumed) {
            auto cb = std::move(slot.media.on_consumed);
            slot.media.on_consumed = nullptr;
            cb();
        }
        core.prefix_cache_.release_sequence(slot.kv_state);
        slot = RequestSlot{};
        core.kv_admission_blocked_ = false;
    }

    static void admit_waiting(SchedulerCore& core) {
        if (core.kv_admission_blocked_ && core.active_slot_count() > 0U) {
            return;
        }
        core.kv_admission_blocked_ = false;

        while (!core.waiting_.empty()) {
            size_t free_idx = core.slots_.size();
            for (size_t i = 0U; i < core.slots_.size(); ++i) {
                if (core.slots_[i].phase == SlotPhase::Free) {
                    free_idx = i;
                    break;
                }
            }
            if (free_idx == core.slots_.size()) {
                return;
            }

            GenerationRequest req = std::move(core.waiting_.front());
            core.waiting_.pop_front();

            RequestSlot& slot = core.slots_[free_idx];
            slot = RequestSlot{};
            slot.phase = SlotPhase::Prefilling;
            slot.request_id = req.request_id;
            slot.admission_seq = ++core.next_admission_seq_;
            slot.prompt_tokens = std::move(req.prompt_tokens);
            slot.prompt_tokens_view = req.prompt_tokens_view;
            slot.max_new_tokens = req.max_new_tokens;
            slot.sampling = std::move(req.sampling);
            slot.reasoning = req.reasoning;
            slot.grammar.matcher = req.grammar_matcher;
            slot.grammar.after_thought = req.grammar_after_thought;
            slot.grammar.lazy_tool_trigger = req.grammar_lazy_tool_trigger;
            slot.media.spans = std::move(req.media_spans);
            slot.media.on_consumed = std::move(req.on_media_consumed);

            const int hit_tokens = core.config_.enable_prefix_cache
                                       ? core.prefix_cache_.lookup_and_pin(
                                             slot.prompt_span(), slot.kv_state, slot.media.spans)
                                       : 0;
            if (hit_tokens > 0) {
                ++core.prefix_cache_hits_;
                core.prefix_cache_hit_tokens_ += static_cast<uint64_t>(hit_tokens);
            } else {
                ++core.prefix_cache_misses_;
            }

            slot.prefix_hit_tokens = hit_tokens;
            slot.prefilled_tokens = hit_tokens;
            slot.kv_len = hit_tokens;
        }
    }

    static void defer_slot(SchedulerCore& core, size_t slot_idx,
                           std::vector<DeferredSlot>& deferred) {
        RequestSlot& slot = core.slots_[slot_idx];
        if (slot.prefix_hit_tokens > 0) {
            --core.prefix_cache_hits_;
            core.prefix_cache_hit_tokens_ -= static_cast<uint64_t>(slot.prefix_hit_tokens);
        } else {
            --core.prefix_cache_misses_;
        }
        deferred.push_back(DeferredSlot{
            .admission_seq = slot.admission_seq,
            .req = request_from_slot(slot),
        });
        release_slot(core, slot_idx);
        core.kv_admission_blocked_ = true;
    }

    [[nodiscard]] static bool defer_unstarted_prefills(SchedulerCore& core, size_t exclude_idx,
                                                       uint64_t min_admission_seq,
                                                       std::vector<DeferredSlot>& deferred) {
        bool deferred_any = false;
        for (size_t j = 0U; j < core.slots_.size(); ++j) {
            if (j != exclude_idx && is_unstarted_prefill(core.slots_[j]) &&
                core.slots_[j].admission_seq >= min_admission_seq) {
                defer_slot(core, j, deferred);
                deferred_any = true;
            }
        }
        return deferred_any;
    }

    [[nodiscard]] static warp_status_t reject_slot_capacity(SchedulerCore& core, size_t slot_idx,
                                                            StepPlan& out_plan) {
        const uint64_t rejected_id = core.slots_[slot_idx].request_id;
        release_slot(core, slot_idx);
        core.kv_admission_blocked_ = (core.active_slot_count() > 0U);
        out_plan.kind = StepKind::CapacityReject;
        out_plan.reject = CapacityRejectPlan{
            .slot_idx = slot_idx,
            .request_id = rejected_id,
            .status = WARP_REFUSED_CAPACITY,
        };
        return WARP_OK;
    }

    [[nodiscard]] static int snap_chunk_len_for_recurrent_snapshot(const SchedulerCore& core,
                                                                   const RequestSlot& slot,
                                                                   int q_offset,
                                                                   int chunk_len) noexcept {
        if (!core.config_.enable_prefix_cache ||
            !core.prefix_cache_.config().require_recurrent_snapshot) {
            return chunk_len;
        }
        const int align = core.prefix_cache_.align_tokens();
        if (align <= 0) {
            return chunk_len;
        }
        const int chunk_end = q_offset + chunk_len;
        const int snapped_end = (chunk_end / align) * align;
        if (snapped_end <= q_offset || snapped_end >= chunk_end) {
            return chunk_len;
        }
        const int snapped_len =
            align_prefill_chunk_for_media_spans(q_offset, snapped_end - q_offset, slot.media.spans,
                                                core.prefix_cache_.config().vision_is_causal);
        return (snapped_len == snapped_end - q_offset) ? snapped_len : chunk_len;
    }

    [[nodiscard]] static std::optional<warp_status_t>
    try_plan_prefill_slot(SchedulerCore& core, size_t slot_idx, std::vector<DeferredSlot>& deferred,
                          StepPlan& out_plan) {
        RequestSlot& slot = core.slots_[slot_idx];
        const auto prompt_len = static_cast<int>(slot.prompt_span().size());
        const int remaining = prompt_len - slot.prefilled_tokens;
        const int base_chunk_len = std::min(remaining, std::max(1, core.config_.max_chunk_tokens));
        const int q_offset = slot.prefilled_tokens;
        int chunk_len =
            align_prefill_chunk_for_media_spans(q_offset, base_chunk_len, slot.media.spans,
                                                core.prefix_cache_.config().vision_is_causal);
        if (chunk_len <= 0) {
            return WARP_ERR_INVALID_ARG;
        }
        chunk_len = snap_chunk_len_for_recurrent_snapshot(core, slot, q_offset, chunk_len);

        warp_status_t st =
            core.prefix_cache_.allocate_blocks_for_range(slot.kv_state, q_offset, chunk_len);
        if (st != WARP_OK && is_kv_capacity_error(st)) {
            const uint64_t min_seq =
                is_unstarted_prefill(slot) ? (slot.admission_seq + 1ULL) : 0ULL;
            if (defer_unstarted_prefills(core, slot_idx, min_seq, deferred)) {
                st = core.prefix_cache_.allocate_blocks_for_range(slot.kv_state, q_offset,
                                                                  chunk_len);
            }
        }
        if (st != WARP_OK) {
            if (is_kv_capacity_error(st)) {
                if (is_unstarted_prefill(slot) && core.active_slot_count() > 1U) {
                    defer_slot(core, slot_idx, deferred);
                    return std::nullopt;
                }
                return reject_slot_capacity(core, slot_idx, out_plan);
            }
            return st;
        }

        fill_prefill_plan(slot_idx, slot, q_offset, chunk_len, prompt_len, out_plan);
        return WARP_OK;
    }

    [[nodiscard]] static std::optional<warp_status_t>
    try_plan_prefill_step(SchedulerCore& core, std::vector<DeferredSlot>& deferred,
                          StepPlan& out_plan) {
        // Strict P1/P2 separation: prioritize P1 chunked prefill before P2 decode batches.
        // Run already-started prefills first so an unstarted newcomer cannot starve a mid-prefill
        // request, then try unstarted prefills in admission FIFO order.
        std::vector<size_t> unstarted_prefills;
        for (size_t i = 0U; i < core.slots_.size(); ++i) {
            if (core.slots_[i].phase != SlotPhase::Prefilling) {
                continue;
            }
            if (is_unstarted_prefill(core.slots_[i])) {
                unstarted_prefills.push_back(i);
                continue;
            }
            if (const std::optional<warp_status_t> res =
                    try_plan_prefill_slot(core, i, deferred, out_plan);
                res.has_value()) {
                return res;
            }
        }

        std::ranges::sort(unstarted_prefills, [&core](size_t a, size_t b) noexcept {
            return core.slots_[a].admission_seq < core.slots_[b].admission_seq;
        });
        for (const size_t i : unstarted_prefills) {
            if (core.slots_[i].phase != SlotPhase::Prefilling) {
                continue;
            }
            if (const std::optional<warp_status_t> res =
                    try_plan_prefill_slot(core, i, deferred, out_plan);
                res.has_value()) {
                return res;
            }
        }
        return std::nullopt;
    }

    static void rollback_allocated_spec_slots(SchedulerCore& core,
                                              std::span<const size_t> slot_indices) noexcept {
        for (const size_t idx : slot_indices) {
            if (idx >= core.slots_.size()) {
                continue;
            }
            RequestSlot& slot = core.slots_[idx];
            if (slot.spec.kv_snapshot.active) {
                (void)core.prefix_cache_.rollback_range(slot.kv_state, slot.spec.kv_snapshot,
                                                        slot.spec.base_kv_len);
                clear_slot_spec_state(slot);
            }
        }
    }

    static void restore_deferred_fifo(SchedulerCore& core, std::vector<DeferredSlot>& deferred) {
        if (deferred.empty()) {
            return;
        }
        std::ranges::sort(deferred, [](const DeferredSlot& a, const DeferredSlot& b) noexcept {
            return a.admission_seq > b.admission_seq;
        });
        for (DeferredSlot& entry : deferred) {
            core.waiting_.push_front(std::move(entry.req));
        }
    }

    struct SpecRowGrant {
        bool ff_mode = false;
        int extra = 0;
    };

    struct SpecConsumeOutcome {
        int emitted = 0;
        bool finished = false;
        bool truncated = false;
        warp_finish_reason_t final_reason = WARP_FINISH_NONE;
    };

    // Compute per-slot desired extra rows (grammar fast-forward takes priority over speculative
    // drafts) bounded by remaining context, generation cap, and chunk limits.
    static void
    compute_spec_desired_extra(const SchedulerCore& core, std::span<const size_t> decode_slots,
                               std::span<const std::span<const int32_t>> per_slot_drafts,
                               std::vector<int>& desired_extra,
                               std::vector<uint8_t>& is_ff_slot) noexcept {
        const int chunk_extra = std::max(0, core.config_.max_chunk_tokens - 1);
        for (size_t s = 0U; s < decode_slots.size(); ++s) {
            const size_t idx = decode_slots[s];
            const RequestSlot& slot = core.slots_[idx];
            const int rem_ctx = std::max(0, core.config_.max_context_tokens - slot.kv_len);
            const int rem_gen = std::max(0, slot.max_new_tokens - slot.generated_tokens);
            if (!slot.grammar.pending_ff_tokens.empty()) {
                is_ff_slot[s] = 1U;
                desired_extra[s] = std::min({
                    static_cast<int>(slot.grammar.pending_ff_tokens.size()),
                    chunk_extra,
                    std::max(0, rem_ctx - 1),
                    rem_gen,
                });
            } else if (!per_slot_drafts.empty() && !per_slot_drafts[idx].empty() &&
                       !slot.grammar.stopped) {
                desired_extra[s] = std::min({
                    static_cast<int>(per_slot_drafts[idx].size()),
                    kMaxSpecDraftTokens,
                    chunk_extra,
                    std::max(0, rem_ctx - 1),
                    std::max(0, rem_gen - 1),
                });
            }
        }
    }

    // Reserve transactional KV blocks for one decode slot; on KV pressure, defer unstarted
    // prefills first and fall back from speculative multi-row to 1-row before rejecting.
    [[nodiscard]] static warp_status_t
    allocate_spec_slot_slice(SchedulerCore& core, size_t idx, SpecRowGrant grant,
                             std::span<const std::span<const int32_t>> per_slot_drafts,
                             std::vector<DeferredSlot>& deferred, DecodeSlotSlice& slice_out) {
        RequestSlot& slot = core.slots_[idx];
        const int ff_count = grant.ff_mode ? grant.extra : 0;
        int spec_draft_count = grant.ff_mode ? 0 : grant.extra;
        int row_count = 1 + grant.extra;

        warp_status_t st = core.prefix_cache_.allocate_speculative_range(
            slot.kv_state, slot.kv_len, row_count, slot.spec.kv_snapshot);
        if (st != WARP_OK && is_kv_capacity_error(st) &&
            defer_unstarted_prefills(core, idx, 0ULL, deferred)) {
            st = core.prefix_cache_.allocate_speculative_range(slot.kv_state, slot.kv_len,
                                                               row_count, slot.spec.kv_snapshot);
        }
        if (st != WARP_OK && is_kv_capacity_error(st) && !grant.ff_mode && spec_draft_count > 0) {
            spec_draft_count = 0;
            row_count = 1;
            st = core.prefix_cache_.allocate_speculative_range(slot.kv_state, slot.kv_len, 1,
                                                               slot.spec.kv_snapshot);
        }
        if (st != WARP_OK) {
            return st;
        }

        slot.spec.base_kv_len = slot.kv_len;
        slot.spec.allocated_kv_len = slot.kv_len + row_count;
        slot.spec.pending_draft_count = spec_draft_count;
        slot.spec.pending_draft_tokens.fill(0);
        for (int d = 0; d < spec_draft_count; ++d) {
            slot.spec.pending_draft_tokens[static_cast<size_t>(d)] =
                per_slot_drafts[idx][static_cast<size_t>(d)];
        }

        const bool sample_last =
            grant.ff_mode ? (std::cmp_equal(ff_count, slot.grammar.pending_ff_tokens.size()) &&
                             !slot.grammar.stopped &&
                             (slot.generated_tokens + ff_count < slot.max_new_tokens) &&
                             (slot.kv_len + row_count <= core.config_.max_context_tokens))
                          : true;

        slice_out = DecodeSlotSlice{
            .slot_idx = idx,
            .start_row = 0,
            .row_count = row_count,
            .ff_token_count = ff_count,
            .sample_last_row = sample_last,
            .spec_draft_count = spec_draft_count,
            .is_speculative = (spec_draft_count > 0),
        };
        return WARP_OK;
    }

    // Materializes the bucketed DecodePlan arrays and row mappings for a planned decode batch.
    static void finalize_decode_plan(const SchedulerCore& core, std::vector<size_t> decode_slots,
                                     std::vector<DecodeSlotSlice> slices, int total_live_rows,
                                     int bucket_cap, StepPlan& out_plan) {
        const int bucket_rows = select_decode_bucket(total_live_rows, bucket_cap);
        const auto bucket_u = static_cast<size_t>(bucket_rows);

        DecodePlan& dec = out_plan.decode;
        dec.live_rows = total_live_rows;
        dec.graph_bucket_rows = bucket_rows;
        dec.use_cuda_graph = can_use_graph_for_bucket(core.config_, core.captured_buckets_,
                                                      core.graphs_budget_, bucket_rows);
        dec.slot_indices = std::move(decode_slots);
        dec.slot_slices = std::move(slices);
        dec.token_ids.assign(bucket_u, -1);
        dec.positions.assign(bucket_u, -1);
        dec.kv_lens.assign(bucket_u, 0);
        dec.row_to_seq.assign(bucket_u, -1);
        dec.max_kv_len = 0;

        fill_decode_plan_rows(core.slots_, dec);
        out_plan.kind = StepKind::DecodeBatch;
    }

    // Plan a multi-row speculative / grammar-FF decode step with transactional KV snapshots and
    // atomic rollback if any slot hits unrecoverable KV capacity exhaustion.
    [[nodiscard]] static warp_status_t
    plan_speculative_decode_step(SchedulerCore& core, std::vector<size_t> decode_slots,
                                 std::span<const std::span<const int32_t>> per_slot_drafts,
                                 std::vector<DeferredSlot>& deferred, StepPlan& out_plan) {
        for (const size_t idx : decode_slots) {
            if (core.slots_[idx].spec.kv_snapshot.active) {
                return WARP_ERR_BUSY;
            }
        }

        const int max_decode_rows = std::max(core.config_.max_batch, kMaxSpecBatchRows);
        const int extra_budget =
            std::max(0, kMaxSpecBatchRows - static_cast<int>(decode_slots.size()));

        std::vector desired_extra(decode_slots.size(), 0);
        std::vector<uint8_t> is_ff_slot(decode_slots.size(), 0U);
        compute_spec_desired_extra(core, decode_slots, per_slot_drafts, desired_extra, is_ff_slot);

        const std::vector<int> granted_extra =
            distribute_extra_row_budget(desired_extra, extra_budget);

        std::vector<DecodeSlotSlice> slices;
        slices.reserve(decode_slots.size());
        std::vector<size_t> allocated_slots;
        allocated_slots.reserve(decode_slots.size());
        int total_live_rows = 0;
        bool any_multi_row = false;

        for (size_t s = 0U; s < decode_slots.size(); ++s) {
            const size_t idx = decode_slots[s];
            DecodeSlotSlice slice{};
            const SpecRowGrant grant{.ff_mode = (is_ff_slot[s] != 0U), .extra = granted_extra[s]};
            if (const warp_status_t st =
                    allocate_spec_slot_slice(core, idx, grant, per_slot_drafts, deferred, slice);
                st != WARP_OK) {
                rollback_allocated_spec_slots(core, allocated_slots);
                return is_kv_capacity_error(st) ? reject_slot_capacity(core, idx, out_plan) : st;
            }
            allocated_slots.push_back(idx);
            slice.start_row = total_live_rows;
            total_live_rows += slice.row_count;
            any_multi_row = any_multi_row || (slice.row_count > 1);
            slices.push_back(slice);
        }

        const int bucket_cap = any_multi_row ? max_decode_rows : core.config_.max_batch;
        finalize_decode_plan(core, std::move(decode_slots), std::move(slices), total_live_rows,
                             bucket_cap, out_plan);
        return WARP_OK;
    }

    // Roll back the entire speculative KV reservation when a slot errors, cancels, or commits zero
    // tokens, releasing the slot for terminal error/cancellation states.
    [[nodiscard]] static warp_status_t
    rollback_empty_or_failed_spec_slot(SchedulerCore& core, const SpecSlotCommitInput& in,
                                       std::vector<StepEvent>& events_out,
                                       SpecSlotCommitResult& res_out, bool& released_out) {
        RequestSlot& slot = core.slots_[in.slot_idx];
        const uint64_t req_id = slot.request_id;
        if (const warp_status_t st = core.prefix_cache_.rollback_range(
                slot.kv_state, slot.spec.kv_snapshot, slot.spec.base_kv_len);
            st != WARP_OK) {
            return st;
        }
        clear_slot_spec_state(slot);
        if (in.error_status != WARP_OK) {
            events_out.push_back(make_spec_error_event(req_id, in));
            slot.finished = true;
            release_slot(core, in.slot_idx);
            released_out = true;
            res_out.is_finished = true;
            res_out.slot_released = true;
            res_out.finish_reason = WARP_FINISH_ERROR;
        } else if (in.cancelled) {
            slot.cancelled = true;
            release_slot(core, in.slot_idx);
            released_out = true;
            res_out.is_finished = true;
            res_out.slot_released = true;
            res_out.finish_reason = WARP_FINISH_CANCELLED;
        }
        return WARP_OK;
    }

    // Feed accepted speculative tokens sequentially through the host PhaseSampler, cutting early
    // on stop/length/error or any reasoning/tool-call phase boundary that invalidates later drafts.
    [[nodiscard]] static SpecConsumeOutcome
    consume_spec_accepted_tokens(const SchedulerCore& core, const RequestSlot& slot,
                                 const SpecSlotCommitInput& in,
                                 std::vector<StepEvent>& events_out) {
        sampling::PhaseSamplerHost& sampler = *in.sampler;
        SpecConsumeOutcome out{};
        for (size_t j = 0U; j < in.accepted_tokens.size(); ++j) {
            const sampling::SamplingTokenResult tok_res = build_commit_token_result(in, j);
            const bool was_forced = !in.token_is_forced.empty() && (in.token_is_forced[j] != 0U);
            const sampling::ReasoningPhase pre_phase = sampler.phase();
            const bool pre_in_tool_call = sampler.controller().in_tool_call();

            StepEvent ev = sampler.consume_gpu_result(slot.request_id, tok_res, was_forced);
            if (in.sampling_step_idx != nullptr) {
                ++(*in.sampling_step_idx);
            }
            ev.grammar_mutated = !in.token_grammar_mutated.empty()
                                     ? (in.token_grammar_mutated[j] != 0U)
                                     : in.grammar_mutated;

            const bool hit_limit =
                (slot.spec.base_kv_len + out.emitted + 1 >= core.config_.max_context_tokens) ||
                (slot.generated_tokens + out.emitted + 1 >= slot.max_new_tokens);
            const warp_finish_reason_t ext_reason =
                !in.token_finish_reasons.empty() ? in.token_finish_reasons[j] : WARP_FINISH_NONE;
            classify_spec_commit_event(ev, ext_reason, was_forced, hit_limit, sampler);

            events_out.push_back(ev);
            ++out.emitted;

            const bool cut_reasoning =
                !ev.is_finished && should_cut_after_reasoning_step(pre_phase, sampler.phase(),
                                                                   pre_in_tool_call, sampler);
            if (ev.is_finished) {
                out.finished = true;
                out.final_reason = ev.finish_reason;
            }
            if (ev.is_finished || cut_reasoning) {
                out.truncated = (j + 1U < in.accepted_tokens.size());
                break;
            }
        }
        return out;
    }

    // Advance slot KV/generation counters, publish newly aligned prefix blocks, release terminal
    // slots, and populate the per-slot commit summary after KV rollback succeeds.
    [[nodiscard]] static warp_status_t
    finalize_committed_spec_slot(SchedulerCore& core, const DecodeSlotSlice& slice,
                                 const SpecSlotCommitInput& in, const SpecConsumeOutcome& outcome,
                                 SpecSlotCommitResult& res_out, bool& released_out) {
        RequestSlot& slot = core.slots_[in.slot_idx];
        const int base_kv = slot.spec.base_kv_len;
        const int alloc_kv = slot.spec.allocated_kv_len;
        const int prev_draft_count = slot.spec.pending_draft_count;
        const int32_t prev_last_token = slot.last_token_id;
        const int committed_kv_len = base_kv + outcome.emitted;

        slot.kv_len = committed_kv_len;
        slot.generated_tokens += outcome.emitted;
        if (outcome.emitted > 0) {
            if (core.config_.enable_prefix_cache) {
                slot.committed_kv_tokens.push_back(prev_last_token);
                for (int k = 0; k < outcome.emitted - 1; ++k) {
                    slot.committed_kv_tokens.push_back(in.accepted_tokens[static_cast<size_t>(k)]);
                }
            }
            slot.last_token_id = in.accepted_tokens[static_cast<size_t>(outcome.emitted - 1)];
        }

        if (slice.ff_token_count > 0 && !slot.grammar.pending_ff_tokens.empty()) {
            const int ff_to_pop = slice.sample_last_row
                                      ? std::min(outcome.emitted, slice.ff_token_count)
                                      : std::min(outcome.emitted, slice.ff_token_count + 1);
            const size_t pop_n =
                std::min(static_cast<size_t>(ff_to_pop), slot.grammar.pending_ff_tokens.size());
            for (size_t p = 0U; p < pop_n; ++p) {
                slot.grammar.pending_ff_tokens.pop_front();
            }
        }

        clear_slot_spec_state(slot);

        if (core.config_.enable_prefix_cache && outcome.emitted > 0) {
            if (const int align = core.prefix_cache_.align_tokens();
                align > 0 && (committed_kv_len / align) > (base_kv / align)) {
                if (const warp_status_t st = core.prefix_cache_.publish_prefix_blocks(
                        slot.kv_state, slot.committed_kv_tokens, committed_kv_len, slot.media.spans,
                        &res_out.published_prefix);
                    st != WARP_OK) {
                    return st;
                }
            }
        }

        const bool should_release = outcome.finished ||
                                    slot.generated_tokens >= slot.max_new_tokens ||
                                    slot.kv_len >= core.config_.max_context_tokens;
        if (should_release) {
            slot.finished = true;
            release_slot(core, in.slot_idx);
            released_out = true;
        }

        res_out.actual_committed_count = outcome.emitted;
        res_out.accepted_draft_count =
            (outcome.emitted > 0) ? std::min(outcome.emitted - 1, prev_draft_count) : 0;
        res_out.kv_len_after = committed_kv_len;
        res_out.rolled_back_kv_tokens = alloc_kv - committed_kv_len;
        res_out.truncated_by_stop_or_reasoning = outcome.truncated;
        res_out.is_finished = should_release;
        res_out.slot_released = should_release;
        res_out.finish_reason = outcome.final_reason;
        return WARP_OK;
    }

    // Commit one speculative decode slot atomically: either roll back completely on error/cancel/0
    // tokens, or consume verified tokens, roll back unused tail KV blocks, and finalize slot state.
    [[nodiscard]] static warp_status_t
    commit_one_spec_slot(SchedulerCore& core, const DecodeSlotSlice& slice,
                         const SpecSlotCommitInput& in, std::vector<StepEvent>& events_out,
                         SpecSlotCommitResult& res_out, bool& released_out) {
        RequestSlot& slot = core.slots_[in.slot_idx];
        res_out = SpecSlotCommitResult{
            .slot_idx = in.slot_idx,
            .request_id = slot.request_id,
            .actual_committed_count = 0,
            .accepted_draft_count = 0,
            .kv_len_after = slot.spec.base_kv_len,
            .rolled_back_kv_tokens = slot.spec.allocated_kv_len - slot.spec.base_kv_len,
            .truncated_by_stop_or_reasoning = false,
            .is_finished = false,
            .slot_released = false,
            .finish_reason = WARP_FINISH_NONE,
        };
        released_out = false;

        if (in.error_status != WARP_OK || in.cancelled || in.accepted_tokens.empty()) {
            return rollback_empty_or_failed_spec_slot(core, in, events_out, res_out, released_out);
        }

        const SpecConsumeOutcome outcome = consume_spec_accepted_tokens(core, slot, in, events_out);
        const int committed_kv_len = slot.spec.base_kv_len + outcome.emitted;
        if (const warp_status_t st = core.prefix_cache_.rollback_range(
                slot.kv_state, slot.spec.kv_snapshot, committed_kv_len);
            st != WARP_OK) {
            return st;
        }
        return finalize_committed_spec_slot(core, slice, in, outcome, res_out, released_out);
    }

    // Advances one decoding slot's KV/generation counters and grammar FF queue after a step.
    [[nodiscard]] static warp_status_t
    complete_one_decode_slot(SchedulerCore& core, const DecodeSlotSlice& sl, int32_t sampled_token,
                             bool is_finished, bool& released_out,
                             PublishedPrefixInfo* out_published = nullptr) {
        released_out = false;
        if (out_published != nullptr) {
            *out_published = PublishedPrefixInfo{};
        }
        if (sl.slot_idx >= core.slots_.size() ||
            core.slots_[sl.slot_idx].phase != SlotPhase::Decoding) {
            return WARP_ERR_INVALID_ARG;
        }
        RequestSlot& slot = core.slots_[sl.slot_idx];
        if (sl.ff_token_count < 0 ||
            std::cmp_greater(sl.ff_token_count, slot.grammar.pending_ff_tokens.size())) {
            return WARP_ERR_INVALID_ARG;
        }

        const int prev_kv_len = slot.kv_len;
        if (core.config_.enable_prefix_cache && !slot.committed_kv_tokens.empty()) {
            slot.committed_kv_tokens.push_back(slot.last_token_id);
            for (int j = 0; j < sl.ff_token_count; ++j) {
                slot.committed_kv_tokens.push_back(
                    slot.grammar.pending_ff_tokens[static_cast<size_t>(j)]);
            }
        }

        slot.kv_len += sl.row_count;
        for (int j = 0; j < sl.ff_token_count; ++j) {
            slot.grammar.pending_ff_tokens.pop_front();
        }
        slot.generated_tokens += sl.ff_token_count;

        if (sl.sample_last_row) {
            slot.last_token_id = sampled_token;
            ++slot.generated_tokens;
        } else if (!is_finished && !slot.grammar.pending_ff_tokens.empty()) {
            slot.grammar.pending_ff_tokens.pop_front();
            slot.last_token_id = sampled_token;
            ++slot.generated_tokens;
        }

        if (core.config_.enable_prefix_cache && !slot.committed_kv_tokens.empty()) {
            if (const int align = core.prefix_cache_.align_tokens();
                align > 0 && (slot.kv_len / align) > (prev_kv_len / align)) {
                if (const warp_status_t st = core.prefix_cache_.publish_prefix_blocks(
                        slot.kv_state, slot.committed_kv_tokens, slot.kv_len, slot.media.spans,
                        out_published);
                    st != WARP_OK) {
                    return st;
                }
            }
        }

        if (is_finished || slot.generated_tokens >= slot.max_new_tokens ||
            slot.kv_len >= core.config_.max_context_tokens) {
            slot.finished = true;
            release_slot(core, sl.slot_idx);
            released_out = true;
        }
        return WARP_OK;
    }

    [[nodiscard]] static warp_status_t plan_decode_step(SchedulerCore& core,
                                                        std::vector<size_t> decode_slots,
                                                        std::vector<DeferredSlot>& deferred,
                                                        StepPlan& out_plan) {
        for (const size_t idx : decode_slots) {
            if (core.slots_[idx].spec.kv_snapshot.active) {
                return WARP_ERR_BUSY;
            }
        }
        const int max_decode_rows = std::max(core.config_.max_batch, kMaxFfDecodeRows);
        int extra_budget = std::max(0, max_decode_rows - static_cast<int>(decode_slots.size()));

        std::vector<DecodeSlotSlice> slices;
        slices.reserve(decode_slots.size());
        int total_live_rows = 0;
        bool any_ff_packed = false;

        for (const size_t idx : decode_slots) {
            RequestSlot& slot = core.slots_[idx];
            int ff_count = 0;
            if (!slot.grammar.pending_ff_tokens.empty() && extra_budget > 0) {
                const int rem_ctx = std::max(0, core.config_.max_context_tokens - slot.kv_len);
                const int rem_gen = std::max(0, slot.max_new_tokens - slot.generated_tokens);
                ff_count = std::min({
                    static_cast<int>(slot.grammar.pending_ff_tokens.size()),
                    extra_budget,
                    std::max(0, core.config_.max_chunk_tokens - 1),
                    std::max(0, rem_ctx - 1),
                    rem_gen,
                });
                extra_budget -= ff_count;
                any_ff_packed = any_ff_packed || (ff_count > 0);
            }
            const int row_count = 1 + ff_count;
            warp_status_t st =
                core.prefix_cache_.allocate_blocks_for_range(slot.kv_state, slot.kv_len, row_count);
            if (st != WARP_OK && is_kv_capacity_error(st) &&
                defer_unstarted_prefills(core, idx, 0ULL, deferred)) {
                st = core.prefix_cache_.allocate_blocks_for_range(slot.kv_state, slot.kv_len,
                                                                  row_count);
            }
            if (st != WARP_OK) {
                if (is_kv_capacity_error(st)) {
                    return reject_slot_capacity(core, idx, out_plan);
                }
                return st;
            }

            const bool sample_last =
                std::cmp_equal(ff_count, slot.grammar.pending_ff_tokens.size()) &&
                !slot.grammar.stopped && (slot.generated_tokens + ff_count < slot.max_new_tokens) &&
                (slot.kv_len + row_count <= core.config_.max_context_tokens);

            slices.push_back(DecodeSlotSlice{
                .slot_idx = idx,
                .start_row = total_live_rows,
                .row_count = row_count,
                .ff_token_count = ff_count,
                .sample_last_row = sample_last,
            });
            total_live_rows += row_count;
        }

        const int bucket_cap = any_ff_packed ? max_decode_rows : core.config_.max_batch;
        finalize_decode_plan(core, std::move(decode_slots), std::move(slices), total_live_rows,
                             bucket_cap, out_plan);
        return WARP_OK;
    }

    [[nodiscard]] static warp_status_t plan_next_step_impl(SchedulerCore& core, StepPlan& out_plan,
                                                           std::vector<DeferredSlot>& deferred) {
        if (const std::optional<warp_status_t> res =
                try_plan_prefill_step(core, deferred, out_plan);
            res.has_value()) {
            return *res;
        }

        // Collect all active P2 decode slots.
        std::vector<size_t> decode_slots;
        decode_slots.reserve(core.slots_.size());
        for (size_t i = 0U; i < core.slots_.size(); ++i) {
            if (core.slots_[i].phase == SlotPhase::Decoding) {
                decode_slots.push_back(i);
            }
        }
        if (decode_slots.empty()) {
            out_plan.kind = StepKind::Idle;
            return WARP_OK;
        }
        return plan_decode_step(core, std::move(decode_slots), deferred, out_plan);
    }
};

int select_decode_bucket(int live_rows, int max_batch) noexcept {
    if (live_rows <= 0 || max_batch <= 0) {
        return 0;
    }
    for (const int bucket : kDecodeGraphBuckets) {
        if (bucket >= live_rows) {
            return std::min(bucket, max_batch);
        }
    }
    return std::min(live_rows, max_batch);
}

std::vector<ForcedScoreChunkPlan> plan_forced_score_chunks(int total_tokens, int chunk_size,
                                                           int lm_head_micro_batch) {
    std::vector<ForcedScoreChunkPlan> chunks;
    if (total_tokens <= 0 || chunk_size <= 0 || lm_head_micro_batch <= 0) {
        return chunks;
    }

    int q_offset = 0;
    while (q_offset < total_tokens) {
        const int chunk_len = std::min(chunk_size, total_tokens - q_offset);
        ForcedScoreChunkPlan chunk{};
        chunk.q_offset = q_offset;
        chunk.chunk_len = chunk_len;
        chunk.kv_len_after = q_offset + chunk_len;

        int local = 0;
        while (local < chunk_len) {
            const int count = std::min(lm_head_micro_batch, chunk_len - local);
            chunk.lm_head_micro_batches.push_back(MicroBatchRange{
                .local_offset = local,
                .global_offset = q_offset + local,
                .count = count,
            });
            local += count;
        }
        chunks.push_back(std::move(chunk));
        q_offset += chunk_len;
    }
    return chunks;
}

std::vector<ForcedScoreChunkPlan>
plan_media_aligned_score_chunks(int hit_tokens, int total_tokens, int chunk_size,
                                int lm_head_micro_batch, std::span<const MediaSpanDesc> spans,
                                bool vision_is_causal) {
    const int rem_tokens = total_tokens - hit_tokens;
    if (rem_tokens <= 0 || chunk_size <= 0 || lm_head_micro_batch <= 0) {
        return {};
    }
    if (spans.empty()) {
        return plan_forced_score_chunks(rem_tokens, chunk_size, lm_head_micro_batch);
    }
    std::vector<ForcedScoreChunkPlan> plans;
    int rel = 0;
    while (rel < rem_tokens) {
        const int abs_start = hit_tokens + rel;
        int len = std::min(chunk_size, rem_tokens - rel);
        for (const MediaSpanDesc& span : spans) {
            if (!is_bidir_media_span(span, vision_is_causal)) {
                continue;
            }
            const int s = span.token_offset;
            const int e = span.token_offset + span.token_count;
            if (s < abs_start + len && e > abs_start + len && s > abs_start) {
                len = s - abs_start;
            }
        }
        ForcedScoreChunkPlan p{};
        p.q_offset = rel;
        p.chunk_len = len;
        p.kv_len_after = rel + len;
        for (int local = 0; local < len; local += lm_head_micro_batch) {
            const int mb_count = std::min(lm_head_micro_batch, len - local);
            p.lm_head_micro_batches.push_back(MicroBatchRange{
                .local_offset = local,
                .global_offset = rel + local,
                .count = mb_count,
            });
        }
        plans.push_back(std::move(p));
        rel += len;
    }
    return plans;
}

std::vector<attn::AttnBidirSpan>
collect_chunk_bidir_spans(std::span<const MediaSpanDesc> media_spans, int chunk_beg, int chunk_end,
                          bool vision_is_causal) {
    std::vector<attn::AttnBidirSpan> out;
    if (media_spans.empty() || chunk_end <= chunk_beg) {
        return out;
    }
    out.reserve(media_spans.size());
    for (const MediaSpanDesc& span : media_spans) {
        if (!is_bidir_media_span(span, vision_is_causal)) {
            continue;
        }
        const int s = span.token_offset;
        const int e = span.token_offset + span.token_count;
        if (s < chunk_end && e > chunk_beg) {
            out.push_back(attn::AttnBidirSpan{.start = s, .end = e});
        }
    }
    return out;
}

bool consume_ff_burst_tokens(uint64_t request_id, std::span<const int32_t> ff_tokens,
                             sampling::PhaseSamplerHost& sampler, uint64_t& sampling_step_idx,
                             std::vector<StepEvent>& out_events) {
    for (const int32_t ff_tok : ff_tokens) {
        sampling::SamplingTokenResult syn{};
        syn.sampled_id = ff_tok;
        syn.sampled_logprob = 0.0F;
        StepEvent fev = sampler.consume_gpu_result(request_id, syn, false);
        ++sampling_step_idx;
        fev.is_forced = true;
        fev.grammar_mutated = true;
        fev.logprob = 0.0F;
        if (fev.status != WARP_OK) {
            fev.is_finished = true;
            fev.finish_reason = WARP_FINISH_ERROR;
        } else if (sampler.controller().is_stop_token(ff_tok)) {
            fev.is_finished = true;
            fev.finish_reason = WARP_FINISH_STOP;
        } else if (fev.is_finished) {
            fev.finish_reason = WARP_FINISH_LENGTH;
        } else {
            fev.finish_reason = WARP_FINISH_NONE;
        }
        out_events.push_back(fev);
        if (fev.is_finished) {
            return true;
        }
    }
    return false;
}

SchedulerCore::SchedulerCore(const SchedulerConfig& config, PrefixCache& prefix_cache,
                             CudaGraphsPoolBudget& graphs_budget)
    : config_(config), prefix_cache_(prefix_cache), graphs_budget_(graphs_budget),
      slots_(static_cast<size_t>(std::max(1, config.max_batch))) {}

SchedulerCore::~SchedulerCore() noexcept {
    while (!waiting_.empty()) {
        auto cb = std::move(waiting_.front().on_media_consumed);
        waiting_.pop_front();
        if (cb) {
            cb();
        }
    }
    for (RequestSlot& slot : slots_) {
        if (slot.phase != SlotPhase::Free) {
            if (slot.media.on_consumed) {
                auto cb = std::move(slot.media.on_consumed);
                slot.media.on_consumed = nullptr;
                cb();
            }
            prefix_cache_.release_sequence(slot.kv_state);
            slot.phase = SlotPhase::Free;
        }
    }
    clear_captured_graphs();
}

warp_status_t SchedulerCore::submit(const GenerationRequest& req) {
    if (const std::span<const int32_t> prompt = req.prompt_span();
        prompt.empty() || req.max_new_tokens < 0 ||
        std::cmp_greater(prompt.size(), config_.max_context_tokens) ||
        !validate_media_spans(req.media_spans, prompt.size(), config_.max_chunk_tokens,
                              prefix_cache_.config().vision_is_causal) ||
        SchedulerCoreOps::has_request_id(*this, req.request_id)) {
        return WARP_ERR_INVALID_ARG;
    }
    waiting_.push_back(req);
    SchedulerCoreOps::admit_waiting(*this);
    return WARP_OK;
}

warp_status_t SchedulerCore::plan_next_step(StepPlan& out_plan) {
    out_plan = StepPlan{};
    SchedulerCoreOps::admit_waiting(*this);

    std::vector<SchedulerCoreOps::DeferredSlot> deferred;
    const warp_status_t st = SchedulerCoreOps::plan_next_step_impl(*this, out_plan, deferred);
    SchedulerCoreOps::restore_deferred_fifo(*this, deferred);
    return st;
}

warp_status_t SchedulerCore::build_speculative_decode_step(
    std::span<const std::span<const int32_t>> per_slot_drafts, StepPlan& out_plan) {
    out_plan = StepPlan{};
    if (!per_slot_drafts.empty() && per_slot_drafts.size() != slots_.size()) {
        return WARP_ERR_INVALID_ARG;
    }
    SchedulerCoreOps::admit_waiting(*this);

    std::vector<SchedulerCoreOps::DeferredSlot> deferred;
    warp_status_t st = WARP_OK;
    if (const std::optional<warp_status_t> prefill_res =
            SchedulerCoreOps::try_plan_prefill_step(*this, deferred, out_plan);
        prefill_res.has_value()) {
        st = *prefill_res;
    } else {
        std::vector<size_t> decode_slots = active_decode_slots();
        if (decode_slots.empty()) {
            out_plan.kind = StepKind::Idle;
        } else {
            st = SchedulerCoreOps::plan_speculative_decode_step(
                *this, std::move(decode_slots), per_slot_drafts, deferred, out_plan);
        }
    }
    SchedulerCoreOps::restore_deferred_fifo(*this, deferred);
    return st;
}

warp_status_t SchedulerCore::complete_prefill_chunk(const PrefillPlan& plan,
                                                    std::optional<int32_t> sampled_token,
                                                    bool is_finished,
                                                    PublishedPrefixInfo* out_published) {
    if (out_published != nullptr) {
        *out_published = PublishedPrefixInfo{};
    }
    if (plan.slot_idx >= slots_.size()) {
        return WARP_ERR_INVALID_ARG;
    }
    RequestSlot& slot = slots_[plan.slot_idx];
    if (slot.phase != SlotPhase::Prefilling || slot.request_id != plan.request_id) {
        return WARP_ERR_INVALID_ARG;
    }

    slot.prefilled_tokens = plan.kv_len_after;
    slot.kv_len = plan.kv_len_after;

    if (config_.enable_prefix_cache) {
        if (const warp_status_t st = prefix_cache_.publish_prefix_blocks(
                slot.kv_state, slot.prompt_span(), slot.kv_len, slot.media.spans, out_published);
            st != WARP_OK) {
            return st;
        }
    }

    if (plan.is_final_prompt_chunk) {
        if (sampled_token.has_value()) {
            slot.last_token_id = *sampled_token;
            ++slot.generated_tokens;
        }
        const bool reached_limit = is_finished || slot.max_new_tokens == 0 ||
                                   slot.generated_tokens >= slot.max_new_tokens ||
                                   slot.kv_len >= config_.max_context_tokens;
        if (reached_limit) {
            slot.finished = true;
            SchedulerCoreOps::release_slot(*this, plan.slot_idx);
            SchedulerCoreOps::admit_waiting(*this);
        } else {
            if (config_.enable_prefix_cache) {
                const std::span<const int32_t> prompt = slot.prompt_span();
                slot.committed_kv_tokens.assign(prompt.begin(), prompt.end());
            }
            slot.phase = SlotPhase::Decoding;
        }
    }
    return WARP_OK;
}

warp_status_t SchedulerCore::complete_decode_step(const DecodePlan& plan,
                                                  std::span<const int32_t> sampled_tokens,
                                                  std::span<const bool> finished_flags,
                                                  std::vector<PublishedPrefixInfo>* out_published) {
    if (out_published != nullptr) {
        out_published->clear();
    }
    const size_t slot_count = plan.slot_indices.size();
    if (plan.live_rows <= 0 || slot_count == 0U || sampled_tokens.size() != slot_count ||
        finished_flags.size() != slot_count ||
        (!plan.slot_slices.empty() && plan.slot_slices.size() != slot_count)) {
        return WARP_ERR_INVALID_ARG;
    }

    ++decode_steps_;
    if (plan.use_cuda_graph) {
        ++graph_launches_;
    } else {
        ++eager_decode_launches_;
    }

    if (out_published != nullptr) {
        out_published->resize(slot_count);
    }

    bool any_released = false;
    for (size_t s = 0U; s < slot_count; ++s) {
        const DecodeSlotSlice sl = resolve_decode_slot_slice(plan, s);
        bool released = false;
        PublishedPrefixInfo* const pub_ptr =
            (out_published != nullptr) ? &(*out_published)[s] : nullptr;
        if (const warp_status_t st = SchedulerCoreOps::complete_one_decode_slot(
                *this, sl, sampled_tokens[s], finished_flags[s], released, pub_ptr);
            st != WARP_OK) {
            return st;
        }
        any_released = any_released || released;
    }
    if (any_released) {
        SchedulerCoreOps::admit_waiting(*this);
    }
    return WARP_OK;
}

warp_status_t SchedulerCore::commit_slots(const DecodePlan& plan,
                                          std::span<const SpecSlotCommitInput> inputs,
                                          const StepCallback& on_event,
                                          std::vector<SpecSlotCommitResult>& out_results) {
    out_results.clear();
    const size_t slot_count = plan.slot_indices.size();
    if (plan.live_rows <= 0 || slot_count == 0U || inputs.size() != slot_count ||
        (!plan.slot_slices.empty() && plan.slot_slices.size() != slot_count)) {
        return WARP_ERR_INVALID_ARG;
    }

    for (size_t s = 0U; s < slot_count; ++s) {
        const size_t slot_idx = plan.slot_indices[s];
        if (inputs[s].slot_idx != slot_idx || slot_idx >= slots_.size() ||
            !validate_commit_input(slots_[slot_idx], inputs[s])) {
            return WARP_ERR_INVALID_ARG;
        }
        for (size_t prev = 0U; prev < s; ++prev) {
            if (plan.slot_indices[prev] == slot_idx) {
                return WARP_ERR_INVALID_ARG;
            }
        }
    }

    ++decode_steps_;
    if (plan.use_cuda_graph) {
        ++graph_launches_;
    } else {
        ++eager_decode_launches_;
    }

    out_results.resize(slot_count);
    std::vector<StepEvent> all_events;
    bool any_released = false;

    for (size_t s = 0U; s < slot_count; ++s) {
        const DecodeSlotSlice slice = resolve_decode_slot_slice(plan, s);
        bool released = false;
        if (const warp_status_t st = SchedulerCoreOps::commit_one_spec_slot(
                *this, slice, inputs[s], all_events, out_results[s], released);
            st != WARP_OK) {
            return st;
        }
        any_released = any_released || released;
    }

    if (any_released) {
        SchedulerCoreOps::admit_waiting(*this);
    }
    if (on_event) {
        for (const StepEvent& ev : all_events) {
            on_event(ev);
        }
    }
    return WARP_OK;
}

void SchedulerCore::rollback_speculative_decode_step(const DecodePlan& plan) noexcept {
    SchedulerCoreOps::rollback_allocated_spec_slots(*this, plan.slot_indices);
}

warp_status_t SchedulerCore::cancel(uint64_t request_id) {
    for (auto it = waiting_.begin(); it != waiting_.end(); ++it) {
        if (it->request_id == request_id) {
            auto cb = std::move(it->on_media_consumed);
            waiting_.erase(it);
            if (cb) {
                cb();
            }
            return WARP_OK;
        }
    }
    for (size_t i = 0U; i < slots_.size(); ++i) {
        if (slots_[i].phase != SlotPhase::Free && slots_[i].request_id == request_id) {
            if (slots_[i].spec.kv_snapshot.active) {
                (void)prefix_cache_.rollback_range(slots_[i].kv_state, slots_[i].spec.kv_snapshot,
                                                   slots_[i].spec.base_kv_len);
                clear_slot_spec_state(slots_[i]);
            }
            slots_[i].cancelled = true;
            SchedulerCoreOps::release_slot(*this, i);
            SchedulerCoreOps::admit_waiting(*this);
            return WARP_OK;
        }
    }
    return WARP_ERR_INVALID_ARG;
}

void SchedulerCore::clear_cache() {
    prefix_cache_.clear();
    kv_admission_blocked_ = false;
}

warp_status_t SchedulerCore::reconfigure(const SchedulerConfig& new_cfg) {
    if (new_cfg.max_batch <= 0 || new_cfg.max_context_tokens <= 0 ||
        new_cfg.max_chunk_tokens <= 0 || new_cfg.eval_lm_head_micro_batch <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    if (active_slot_count() != 0U || !waiting_.empty()) {
        return WARP_ERR_BUSY;
    }
    slots_.assign(static_cast<size_t>(std::max(1, new_cfg.max_batch)), RequestSlot{});
    config_ = new_cfg;
    prefix_cache_.set_enabled(new_cfg.enable_prefix_cache);
    kv_admission_blocked_ = false;
    return WARP_OK;
}

void SchedulerCore::enqueue_ff_tokens(size_t slot_idx, std::span<const int32_t> tokens,
                                      bool grammar_stopped) {
    if (slot_idx >= slots_.size() || slots_[slot_idx].phase == SlotPhase::Free) {
        return;
    }
    RequestSlot& slot = slots_[slot_idx];
    for (const int32_t tok : tokens) {
        slot.grammar.pending_ff_tokens.push_back(tok);
    }
    slot.grammar.stopped = slot.grammar.stopped || grammar_stopped;
}

bool SchedulerCore::should_capture_graph(int bucket_rows) {
    if (!config_.enable_cuda_graphs || bucket_rows <= 0 ||
        captured_buckets_.contains(bucket_rows)) {
        return false;
    }
    if (graphs_budget_.try_reserve(kEstimatedBytesPerGraph) != WARP_OK) {
        return false;
    }
    captured_buckets_.insert(bucket_rows);
    return true;
}

bool SchedulerCore::is_graph_captured(int bucket_rows) const noexcept {
    return captured_buckets_.contains(bucket_rows);
}

void SchedulerCore::release_captured_graph(int bucket_rows) noexcept {
    if (captured_buckets_.erase(bucket_rows) > 0U) {
        (void)graphs_budget_.release(kEstimatedBytesPerGraph);
    }
}

void SchedulerCore::clear_captured_graphs() noexcept {
    for (const int bucket : captured_buckets_) {
        (void)bucket;
        (void)graphs_budget_.release(kEstimatedBytesPerGraph);
    }
    captured_buckets_.clear();
}

uint64_t SchedulerCore::graphs_reserved_bytes() const noexcept {
    return static_cast<uint64_t>(captured_buckets_.size()) * kEstimatedBytesPerGraph;
}

bool SchedulerCore::has_active_or_waiting() const noexcept {
    return !waiting_.empty() || std::ranges::any_of(slots_, [](const RequestSlot& slot) noexcept {
        return slot.phase != SlotPhase::Free;
    });
}

bool SchedulerCore::has_pending_prefill() const noexcept {
    if (std::ranges::any_of(slots_, [](const RequestSlot& slot) noexcept {
            return slot.phase == SlotPhase::Prefilling;
        })) {
        return true;
    }
    if (waiting_.empty()) {
        return false;
    }
    if (kv_admission_blocked_ && active_slot_count() > 0U) {
        return false;
    }
    return active_slot_count() < slots_.size();
}

std::vector<size_t> SchedulerCore::active_decode_slots() const {
    std::vector<size_t> out;
    out.reserve(slots_.size());
    for (size_t i = 0U; i < slots_.size(); ++i) {
        if (slots_[i].phase == SlotPhase::Decoding) {
            out.push_back(i);
        }
    }
    return out;
}

size_t SchedulerCore::active_slot_count() const noexcept {
    size_t count = 0U;
    for (const RequestSlot& slot : slots_) {
        if (slot.phase != SlotPhase::Free) {
            ++count;
        }
    }
    return count;
}

uint32_t SchedulerCore::available_slots() const noexcept {
    const size_t occupied = active_slot_count() + waiting_.size();
    if (occupied >= slots_.size()) {
        return 0U;
    }
    return static_cast<uint32_t>(slots_.size() - occupied);
}

std::pair<uint32_t, uint32_t> SchedulerCore::available_kv_blocks() const noexcept {
    auto arena_avail = [](const KvArena* arena, size_t reclaimable_unpinned) noexcept {
        if (arena == nullptr || !arena->valid()) {
            return uint32_t{0U};
        }
        const size_t cap = arena->capacity_blocks();
        const size_t free_blk = arena->free_blocks();
        const size_t avail =
            std::min(cap, free_blk + std::min(reclaimable_unpinned, cap - free_blk));
        return static_cast<uint32_t>(
            std::min<size_t>(avail, static_cast<size_t>(std::numeric_limits<uint32_t>::max())));
    };
    return {
        arena_avail(prefix_cache_.swa_arena(), prefix_cache_.reclaimable_unpinned_swa_blocks()),
        arena_avail(prefix_cache_.global_arena(),
                    prefix_cache_.reclaimable_unpinned_global_blocks()),
    };
}

bool SchedulerCore::can_admit_request(uint32_t prompt_tokens,
                                      uint32_t max_new_tokens) const noexcept {
    if (available_slots() == 0U || prompt_tokens == 0U ||
        std::cmp_greater(prompt_tokens, config_.max_context_tokens)) {
        return false;
    }
    const uint64_t total_tokens = std::min<uint64_t>(
        static_cast<uint64_t>(prompt_tokens) + static_cast<uint64_t>(max_new_tokens),
        static_cast<uint64_t>(config_.max_context_tokens));

    const PrefixCacheConfig& pc = prefix_cache_.config();
    uint64_t need_swa_blocks = 0ULL;
    if (pc.swa_layers > 0 && pc.swa_block_tokens > 0) {
        uint64_t blocks_per_layer =
            (total_tokens + static_cast<uint64_t>(pc.swa_block_tokens) - 1ULL) /
            static_cast<uint64_t>(pc.swa_block_tokens);
        if (prefix_cache_.swa_ring_blocks() > 0) {
            blocks_per_layer = std::min<uint64_t>(
                blocks_per_layer, static_cast<uint64_t>(prefix_cache_.swa_ring_blocks()));
        }
        need_swa_blocks = blocks_per_layer * static_cast<uint64_t>(pc.swa_layers);
    }

    uint64_t need_global_blocks = 0ULL;
    if (pc.global_layers > 0 && pc.global_block_tokens > 0) {
        const uint64_t blocks_per_layer =
            (total_tokens + static_cast<uint64_t>(pc.global_block_tokens) - 1ULL) /
            static_cast<uint64_t>(pc.global_block_tokens);
        need_global_blocks = blocks_per_layer * static_cast<uint64_t>(pc.global_layers);
    }

    const auto [avail_swa, avail_global] = available_kv_blocks();
    return need_swa_blocks <= static_cast<uint64_t>(avail_swa) &&
           need_global_blocks <= static_cast<uint64_t>(avail_global);
}

std::optional<size_t> SchedulerCore::find_slot(uint64_t request_id) const noexcept {
    for (size_t i = 0U; i < slots_.size(); ++i) {
        if (slots_[i].phase != SlotPhase::Free && slots_[i].request_id == request_id) {
            return i;
        }
    }
    return std::nullopt;
}

EngineMetrics SchedulerCore::metrics() const noexcept {
    EngineMetrics m{};
    m.decode_steps = decode_steps_;
    m.graph_launches = graph_launches_;
    m.eager_decode_launches = eager_decode_launches_;
    m.prefix_cache_hits = prefix_cache_hits_;
    m.prefix_cache_hit_tokens = prefix_cache_hit_tokens_;
    m.prefix_cache_misses = prefix_cache_misses_;
    m.captured_graph_count = captured_buckets_.size();
    m.kv_swa_live_blocks =
        (prefix_cache_.swa_arena() != nullptr) ? prefix_cache_.swa_arena()->live_blocks() : 0ULL;
    m.kv_global_live_blocks = (prefix_cache_.global_arena() != nullptr)
                                  ? prefix_cache_.global_arena()->live_blocks()
                                  : 0ULL;
    return m;
}

} // namespace warp::scheduler
