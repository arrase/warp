#include "warp/scheduler/scheduler_core.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace warp::scheduler {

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
    for (RequestSlot& slot : slots_) {
        if (slot.phase != SlotPhase::Free) {
            prefix_cache_.release_sequence(slot.kv_state);
            slot.phase = SlotPhase::Free;
        }
    }
    for (const int bucket : captured_buckets_) {
        (void)bucket;
        (void)graphs_budget_.release(kEstimatedBytesPerGraph);
    }
    captured_buckets_.clear();
}

bool SchedulerCore::has_request_id(uint64_t request_id) const noexcept {
    return std::ranges::any_of(slots_,
                               [request_id](const RequestSlot& slot) noexcept {
                                   return slot.phase != SlotPhase::Free &&
                                          slot.request_id == request_id;
                               }) ||
           std::ranges::any_of(waiting_, [request_id](const GenerationRequest& req) noexcept {
               return req.request_id == request_id;
           });
}

warp_status_t SchedulerCore::submit(const GenerationRequest& req) {
    if (req.prompt_tokens.empty() || req.max_new_tokens < 0 ||
        std::cmp_greater(req.prompt_tokens.size(), config_.max_context_tokens) ||
        has_request_id(req.request_id)) {
        return WARP_ERR_INVALID_ARG;
    }
    waiting_.push_back(req);
    admit_waiting();
    return WARP_OK;
}

void SchedulerCore::admit_waiting() {
    while (!waiting_.empty()) {
        size_t free_idx = slots_.size();
        for (size_t i = 0U; i < slots_.size(); ++i) {
            if (slots_[i].phase == SlotPhase::Free) {
                free_idx = i;
                break;
            }
        }
        if (free_idx == slots_.size()) {
            return;
        }

        GenerationRequest req = std::move(waiting_.front());
        waiting_.pop_front();

        RequestSlot& slot = slots_[free_idx];
        slot = RequestSlot{};
        slot.phase = SlotPhase::Prefilling;
        slot.request_id = req.request_id;
        slot.prompt_tokens = std::move(req.prompt_tokens);
        slot.max_new_tokens = req.max_new_tokens;
        slot.sampling = std::move(req.sampling);
        slot.reasoning = req.reasoning;
        slot.grammar_matcher = req.grammar_matcher;
        slot.grammar_after_thought = req.grammar_after_thought;
        slot.grammar_lazy_tool_trigger = req.grammar_lazy_tool_trigger;

        const int hit_tokens = config_.enable_prefix_cache
                                   ? prefix_cache_.lookup_and_pin(slot.prompt_tokens, slot.kv_state)
                                   : 0;
        if (hit_tokens > 0) {
            ++prefix_cache_hits_;
            prefix_cache_hit_tokens_ += static_cast<uint64_t>(hit_tokens);
        } else {
            ++prefix_cache_misses_;
        }

        slot.prefix_hit_tokens = hit_tokens;
        slot.prefilled_tokens = hit_tokens;
        slot.kv_len = hit_tokens;
    }
}

bool SchedulerCore::can_use_graph_for_bucket(int bucket_rows) const noexcept {
    if (!config_.enable_cuda_graphs || bucket_rows <= 0) {
        return false;
    }
    if (captured_buckets_.contains(bucket_rows)) {
        return true;
    }
    return graphs_budget_.available_bytes() >= kEstimatedBytesPerGraph;
}

warp_status_t SchedulerCore::plan_next_step(StepPlan& out_plan) {
    out_plan = StepPlan{};
    admit_waiting();

    // Strict P1/P2 separation: prioritize P1 chunked prefill before P2 decode batches.
    for (size_t i = 0U; i < slots_.size(); ++i) {
        RequestSlot& slot = slots_[i];
        if (slot.phase != SlotPhase::Prefilling) {
            continue;
        }
        const auto prompt_len = static_cast<int>(slot.prompt_tokens.size());
        const int remaining = prompt_len - slot.prefilled_tokens;
        const int chunk_len = std::min(remaining, std::max(1, config_.max_chunk_tokens));
        const int q_offset = slot.prefilled_tokens;

        if (const warp_status_t st =
                prefix_cache_.allocate_blocks_for_range(slot.kv_state, q_offset, chunk_len);
            st != WARP_OK) {
            return st;
        }

        out_plan.kind = StepKind::PrefillChunk;
        out_plan.prefill.slot_idx = i;
        out_plan.prefill.request_id = slot.request_id;
        out_plan.prefill.q_offset = q_offset;
        out_plan.prefill.chunk_len = chunk_len;
        out_plan.prefill.kv_len_after = q_offset + chunk_len;
        out_plan.prefill.chunk_tokens.assign(
            slot.prompt_tokens.begin() + static_cast<std::ptrdiff_t>(q_offset),
            slot.prompt_tokens.begin() + static_cast<std::ptrdiff_t>(q_offset) +
                static_cast<std::ptrdiff_t>(chunk_len));
        out_plan.prefill.is_final_prompt_chunk = (out_plan.prefill.kv_len_after == prompt_len);
        out_plan.prefill.is_ff_burst = false;
        out_plan.prefill.ff_token_count = 0;
        out_plan.prefill.sample_last_row = out_plan.prefill.is_final_prompt_chunk;
        return WARP_OK;
    }

    // Gate B (PrefillChunkBurst): feed pending fast-forward tokens via one prefill chunk.
    if (config_.ff_tokens_mode == FfTokensMode::PrefillChunkBurst) {
        for (size_t i = 0U; i < slots_.size(); ++i) {
            RequestSlot& slot = slots_[i];
            if (slot.phase != SlotPhase::Decoding || slot.pending_ff_tokens.empty()) {
                continue;
            }
            const int rem_ctx = std::max(0, config_.max_context_tokens - slot.kv_len);
            const int rem_gen = std::max(0, slot.max_new_tokens - slot.generated_tokens);
            const int max_ff = std::min({
                static_cast<int>(slot.pending_ff_tokens.size()),
                std::max(0, config_.max_chunk_tokens - 1),
                std::max(0, rem_ctx - 1),
                rem_gen,
            });
            const int chunk_len = 1 + max_ff;
            const int q_offset = slot.kv_len;

            if (const warp_status_t st =
                    prefix_cache_.allocate_blocks_for_range(slot.kv_state, q_offset, chunk_len);
                st != WARP_OK) {
                return st;
            }

            out_plan.kind = StepKind::PrefillChunk;
            out_plan.prefill.slot_idx = i;
            out_plan.prefill.request_id = slot.request_id;
            out_plan.prefill.q_offset = q_offset;
            out_plan.prefill.chunk_len = chunk_len;
            out_plan.prefill.kv_len_after = q_offset + chunk_len;
            out_plan.prefill.chunk_tokens.clear();
            out_plan.prefill.chunk_tokens.reserve(static_cast<size_t>(chunk_len));
            out_plan.prefill.chunk_tokens.push_back(slot.last_token_id);
            for (int j = 0; j < max_ff; ++j) {
                out_plan.prefill.chunk_tokens.push_back(
                    slot.pending_ff_tokens[static_cast<size_t>(j)]);
            }
            out_plan.prefill.is_final_prompt_chunk = false;
            out_plan.prefill.is_ff_burst = true;
            out_plan.prefill.ff_token_count = max_ff;
            out_plan.prefill.sample_last_row =
                std::cmp_equal(max_ff, slot.pending_ff_tokens.size()) && !slot.grammar_stopped &&
                (slot.generated_tokens + max_ff < slot.max_new_tokens) &&
                (out_plan.prefill.kv_len_after <= config_.max_context_tokens);
            return WARP_OK;
        }
    }

    // Collect all active P2 decode slots.
    std::vector<size_t> decode_slots;
    decode_slots.reserve(slots_.size());
    for (size_t i = 0U; i < slots_.size(); ++i) {
        if (slots_[i].phase == SlotPhase::Decoding) {
            decode_slots.push_back(i);
        }
    }
    if (decode_slots.empty()) {
        out_plan.kind = StepKind::Idle;
        return WARP_OK;
    }

    const bool pack_ff_rows = (config_.ff_tokens_mode == FfTokensMode::MultiRowDecodeGraph);
    const int max_decode_rows = std::max(config_.max_batch, kMaxFfDecodeRows);
    int extra_budget =
        pack_ff_rows ? std::max(0, max_decode_rows - static_cast<int>(decode_slots.size())) : 0;

    std::vector<DecodeSlotSlice> slices;
    slices.reserve(decode_slots.size());
    int total_live_rows = 0;
    bool any_ff_packed = false;

    for (const size_t idx : decode_slots) {
        RequestSlot& slot = slots_[idx];
        int ff_count = 0;
        if (pack_ff_rows && !slot.pending_ff_tokens.empty() && extra_budget > 0) {
            const int rem_ctx = std::max(0, config_.max_context_tokens - slot.kv_len);
            const int rem_gen = std::max(0, slot.max_new_tokens - slot.generated_tokens);
            ff_count = std::min({
                static_cast<int>(slot.pending_ff_tokens.size()),
                extra_budget,
                std::max(0, config_.max_chunk_tokens - 1),
                std::max(0, rem_ctx - 1),
                rem_gen,
            });
            extra_budget -= ff_count;
            any_ff_packed = any_ff_packed || (ff_count > 0);
        }
        const int row_count = 1 + ff_count;
        if (const warp_status_t st =
                prefix_cache_.allocate_blocks_for_range(slot.kv_state, slot.kv_len, row_count);
            st != WARP_OK) {
            return st;
        }

        const bool sample_last =
            !pack_ff_rows ||
            (std::cmp_equal(ff_count, slot.pending_ff_tokens.size()) && !slot.grammar_stopped &&
             (slot.generated_tokens + ff_count < slot.max_new_tokens) &&
             (slot.kv_len + row_count <= config_.max_context_tokens));

        slices.push_back(DecodeSlotSlice{
            .slot_idx = idx,
            .start_row = total_live_rows,
            .row_count = row_count,
            .ff_token_count = ff_count,
            .sample_last_row = sample_last,
        });
        total_live_rows += row_count;
    }

    const int bucket_cap = any_ff_packed ? max_decode_rows : config_.max_batch;
    const int bucket_rows = select_decode_bucket(total_live_rows, bucket_cap);
    const auto bucket_u = static_cast<size_t>(bucket_rows);

    DecodePlan& dec = out_plan.decode;
    dec.live_rows = total_live_rows;
    dec.graph_bucket_rows = bucket_rows;
    dec.use_cuda_graph = can_use_graph_for_bucket(bucket_rows);
    dec.slot_indices = std::move(decode_slots);
    dec.slot_slices = std::move(slices);
    dec.token_ids.assign(bucket_u, -1);
    dec.positions.assign(bucket_u, -1);
    dec.kv_lens.assign(bucket_u, 0);
    dec.row_to_seq.assign(bucket_u, -1);
    dec.max_kv_len = 0;

    for (const DecodeSlotSlice& sl : dec.slot_slices) {
        const RequestSlot& slot = slots_[sl.slot_idx];
        for (int j = 0; j < sl.row_count; ++j) {
            const size_t ru = static_cast<size_t>(sl.start_row) + static_cast<size_t>(j);
            dec.token_ids[ru] =
                (j == 0) ? slot.last_token_id : slot.pending_ff_tokens[static_cast<size_t>(j - 1)];
            dec.positions[ru] = slot.kv_len + j;
            dec.kv_lens[ru] = slot.kv_len + j + 1;
            dec.row_to_seq[ru] = static_cast<int32_t>(sl.slot_idx);
            dec.max_kv_len = std::max(dec.max_kv_len, dec.kv_lens[ru]);
        }
    }

    out_plan.kind = StepKind::DecodeBatch;
    return WARP_OK;
}

warp_status_t SchedulerCore::complete_prefill_chunk(const PrefillPlan& plan,
                                                    std::optional<int32_t> sampled_token,
                                                    bool is_finished) {
    if (plan.slot_idx >= slots_.size()) {
        return WARP_ERR_INVALID_ARG;
    }
    RequestSlot& slot = slots_[plan.slot_idx];
    const SlotPhase expected_phase = plan.is_ff_burst ? SlotPhase::Decoding : SlotPhase::Prefilling;
    if (slot.phase != expected_phase || slot.request_id != plan.request_id) {
        return WARP_ERR_INVALID_ARG;
    }

    if (plan.is_ff_burst) {
        if (plan.ff_token_count < 0 ||
            std::cmp_greater(plan.ff_token_count, slot.pending_ff_tokens.size())) {
            return WARP_ERR_INVALID_ARG;
        }
        slot.kv_len = plan.kv_len_after;
        for (int j = 0; j < plan.ff_token_count; ++j) {
            slot.pending_ff_tokens.pop_front();
        }
        slot.generated_tokens += plan.ff_token_count;

        if (plan.sample_last_row) {
            if (sampled_token.has_value()) {
                slot.last_token_id = *sampled_token;
                ++slot.generated_tokens;
            }
        } else if (!is_finished && sampled_token.has_value() && !slot.pending_ff_tokens.empty()) {
            slot.pending_ff_tokens.pop_front();
            slot.last_token_id = *sampled_token;
            ++slot.generated_tokens;
        }

        if (is_finished || slot.generated_tokens >= slot.max_new_tokens ||
            slot.kv_len >= config_.max_context_tokens) {
            slot.finished = true;
            release_slot(plan.slot_idx);
            admit_waiting();
        }
        return WARP_OK;
    }

    slot.prefilled_tokens = plan.kv_len_after;
    slot.kv_len = plan.kv_len_after;

    if (config_.enable_prefix_cache) {
        if (const warp_status_t st =
                prefix_cache_.publish_prefix_blocks(slot.kv_state, slot.prompt_tokens, slot.kv_len);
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
            release_slot(plan.slot_idx);
            admit_waiting();
        } else {
            slot.phase = SlotPhase::Decoding;
        }
    }
    return WARP_OK;
}

warp_status_t SchedulerCore::complete_decode_step(const DecodePlan& plan,
                                                  std::span<const int32_t> sampled_tokens,
                                                  std::span<const bool> finished_flags) {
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

    bool any_released = false;
    for (size_t s = 0U; s < slot_count; ++s) {
        const size_t slot_idx = plan.slot_indices[s];
        if (slot_idx >= slots_.size() || slots_[slot_idx].phase != SlotPhase::Decoding) {
            return WARP_ERR_INVALID_ARG;
        }
        RequestSlot& slot = slots_[slot_idx];
        const DecodeSlotSlice sl =
            plan.slot_slices.empty()
                ? DecodeSlotSlice{
                      .slot_idx = slot_idx,
                      .start_row = static_cast<int>(s),
                      .row_count = 1,
                      .ff_token_count = 0,
                      .sample_last_row = true,
                  }
                : plan.slot_slices[s];

        if (sl.ff_token_count < 0 ||
            std::cmp_greater(sl.ff_token_count, slot.pending_ff_tokens.size())) {
            return WARP_ERR_INVALID_ARG;
        }

        slot.kv_len += sl.row_count;
        for (int j = 0; j < sl.ff_token_count; ++j) {
            slot.pending_ff_tokens.pop_front();
        }
        slot.generated_tokens += sl.ff_token_count;

        if (sl.sample_last_row) {
            slot.last_token_id = sampled_tokens[s];
            ++slot.generated_tokens;
        } else if (!finished_flags[s] && !slot.pending_ff_tokens.empty()) {
            slot.pending_ff_tokens.pop_front();
            slot.last_token_id = sampled_tokens[s];
            ++slot.generated_tokens;
        }

        if (finished_flags[s] || slot.generated_tokens >= slot.max_new_tokens ||
            slot.kv_len >= config_.max_context_tokens) {
            slot.finished = true;
            release_slot(slot_idx);
            any_released = true;
        }
    }
    if (any_released) {
        admit_waiting();
    }
    return WARP_OK;
}

void SchedulerCore::release_slot(size_t slot_idx) {
    RequestSlot& slot = slots_[slot_idx];
    prefix_cache_.release_sequence(slot.kv_state);
    slot = RequestSlot{};
}

warp_status_t SchedulerCore::cancel(uint64_t request_id) {
    for (auto it = waiting_.begin(); it != waiting_.end(); ++it) {
        if (it->request_id == request_id) {
            waiting_.erase(it);
            return WARP_OK;
        }
    }
    for (size_t i = 0U; i < slots_.size(); ++i) {
        if (slots_[i].phase != SlotPhase::Free && slots_[i].request_id == request_id) {
            slots_[i].cancelled = true;
            release_slot(i);
            admit_waiting();
            return WARP_OK;
        }
    }
    return WARP_ERR_INVALID_ARG;
}

void SchedulerCore::clear_cache() {
    prefix_cache_.clear();
}

void SchedulerCore::enqueue_ff_tokens(size_t slot_idx, std::span<const int32_t> tokens,
                                      bool grammar_stopped) {
    if (slot_idx >= slots_.size() || slots_[slot_idx].phase == SlotPhase::Free) {
        return;
    }
    RequestSlot& slot = slots_[slot_idx];
    for (const int32_t tok : tokens) {
        slot.pending_ff_tokens.push_back(tok);
    }
    slot.grammar_stopped = slot.grammar_stopped || grammar_stopped;
}

void SchedulerCore::pop_front_ff_token(size_t slot_idx) noexcept {
    if (slot_idx < slots_.size() && !slots_[slot_idx].pending_ff_tokens.empty()) {
        slots_[slot_idx].pending_ff_tokens.pop_front();
    }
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

bool SchedulerCore::has_active_or_waiting() const noexcept {
    return !waiting_.empty() || std::ranges::any_of(slots_, [](const RequestSlot& slot) noexcept {
        return slot.phase != SlotPhase::Free;
    });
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
    m.kv_swa_live_blocks = prefix_cache_.swa_arena().live_blocks();
    m.kv_global_live_blocks = prefix_cache_.global_arena().live_blocks();
    return m;
}

} // namespace warp::scheduler
