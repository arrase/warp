#pragma once

#include "warp.h"
#include "warp/attn/attn_types.hpp"
#include "warp/sampling/phase_sampler.hpp"
#include "warp/scheduler/prefix_cache.hpp"
#include "warp/scheduler/scheduler_types.hpp"
#include "warp/vmm_types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <optional>
#include <span>
#include <unordered_set>
#include <utility>
#include <vector>

namespace warp::scheduler {

inline constexpr int kMaxSpecDraftTokens = 7;
inline constexpr int kMaxSpecVerifyRows = kMaxSpecDraftTokens + 1;
inline constexpr int kMaxSpecBatchRows = kMaxFfDecodeRows;

inline constexpr std::array<int, 6U> kDecodeGraphBuckets = {1, 2, 3, 4, 8, 16};

[[nodiscard]] int select_decode_bucket(int live_rows, int max_batch) noexcept;

enum class StepKind : uint8_t {
    Idle = 0U,
    PrefillChunk = 1U,
    DecodeBatch = 2U,
    CapacityReject = 3U,
};

struct PrefillPlan {
    size_t slot_idx = 0U;
    uint64_t request_id = 0ULL;
    int q_offset = 0;
    int chunk_len = 0;
    int kv_len_after = 0;
    std::vector<int32_t> chunk_tokens;
    bool is_final_prompt_chunk = false;
};

struct DecodeSlotSlice {
    size_t slot_idx = 0U;
    int start_row = 0;
    int row_count = 1;
    int ff_token_count = 0;
    bool sample_last_row = true;
    int spec_draft_count = 0;
    bool is_speculative = false;
};

struct DecodePlan {
    int live_rows = 0;
    int graph_bucket_rows = 0;
    bool use_cuda_graph = false;
    std::vector<size_t> slot_indices;
    std::vector<DecodeSlotSlice> slot_slices;
    std::vector<int32_t> token_ids;
    std::vector<int32_t> positions;
    std::vector<int32_t> kv_lens;
    std::vector<int32_t> row_to_seq;
    int max_kv_len = 0;
};

struct CapacityRejectPlan {
    size_t slot_idx = 0U;
    uint64_t request_id = 0ULL;
    warp_status_t status = WARP_REFUSED_CAPACITY;
};

struct StepPlan {
    StepKind kind = StepKind::Idle;
    PrefillPlan prefill{};
    DecodePlan decode{};
    CapacityRejectPlan reject{};
};

enum class SlotPhase : uint8_t {
    Free = 0U,
    Prefilling = 1U,
    Decoding = 2U,
};

struct RequestSlot {
    struct GrammarState {
        LlgMatcher* matcher = nullptr;
        bool after_thought = false;
        bool lazy_tool_trigger = false;
        std::deque<int32_t> pending_ff_tokens;
        bool stopped = false;
    };

    struct SpecState {
        int base_kv_len = 0;
        int allocated_kv_len = 0;
        std::array<int32_t, kMaxSpecDraftTokens> pending_draft_tokens{};
        int pending_draft_count = 0;
        SpeculativeKvSnapshot kv_snapshot{};
    };

    struct MediaState {
        std::vector<MediaSpanDesc> spans;
        std::function<void()> on_consumed;
    };

    SlotPhase phase = SlotPhase::Free;
    uint64_t request_id = 0ULL;
    uint64_t admission_seq = 0ULL;
    std::vector<int32_t> prompt_tokens;
    std::span<const int32_t> prompt_tokens_view;
    int32_t max_new_tokens = 0;
    sampling::SamplingParams sampling{};
    sampling::ReasoningConfig reasoning{};
    GrammarState grammar{};
    MediaState media{};
    int prefilled_tokens = 0;
    int generated_tokens = 0;
    int kv_len = 0;
    int prefix_hit_tokens = 0;
    int32_t last_token_id = -1;
    bool finished = false;
    bool cancelled = false;
    SpecState spec{};
    std::vector<int32_t> committed_kv_tokens;
    SequenceKvState kv_state{};

    [[nodiscard]] std::span<const int32_t> prompt_span() const noexcept {
        return !prompt_tokens_view.empty() ? prompt_tokens_view
                                           : std::span<const int32_t>(prompt_tokens);
    }
};

struct MicroBatchRange {
    int local_offset = 0;
    int global_offset = 0;
    int count = 0;
};

struct ForcedScoreChunkPlan {
    int q_offset = 0;
    int chunk_len = 0;
    int kv_len_after = 0;
    std::vector<MicroBatchRange> lm_head_micro_batches;
};

// Plans chunked forward ranges and lm_head micro-batches for teacher-forced scoring.
[[nodiscard]] std::vector<ForcedScoreChunkPlan>
plan_forced_score_chunks(int total_tokens, int chunk_size, int lm_head_micro_batch);

// Plans chunked forward ranges for multimodal teacher-forced scoring, keeping bidirectional
// vision spans atomic inside a single chunk while allowing causal media spans to split cleanly.
[[nodiscard]] std::vector<ForcedScoreChunkPlan>
plan_media_aligned_score_chunks(int hit_tokens, int total_tokens, int chunk_size,
                                int lm_head_micro_batch, std::span<const MediaSpanDesc> spans,
                                bool vision_is_causal = false);

// Filters media spans overlapping [chunk_beg, chunk_end) to strictly bidirectional spans
// (WARP_MEDIA_IMAGE_RGB8 when !vision_is_causal). Causal spans are never emitted into bidir masks.
[[nodiscard]] std::vector<attn::AttnBidirSpan>
collect_chunk_bidir_spans(std::span<const MediaSpanDesc> media_spans, int chunk_beg, int chunk_end,
                          bool vision_is_causal = false);

// Consumes fast-forward tokens through `sampler`, appending forced StepEvents to `out_events`.
// Stops immediately on error, EOS stop token, or max_new_tokens limit, returning true if finished.
[[nodiscard]] bool consume_ff_burst_tokens(uint64_t request_id, std::span<const int32_t> ff_tokens,
                                           sampling::PhaseSamplerHost& sampler,
                                           uint64_t& sampling_step_idx,
                                           std::vector<StepEvent>& out_events);

struct SpecSlotCommitInput {
    size_t slot_idx = 0U;
    sampling::PhaseSamplerHost* sampler = nullptr;
    uint64_t* sampling_step_idx = nullptr;
    std::span<const int32_t> accepted_tokens;
    std::span<const float> token_logprobs;
    std::span<const uint32_t> top_counts;
    std::span<const std::array<sampling::TopLogprobEntry, sampling::kMaxTopLogprobs>> top_logprobs;
    std::span<const uint8_t> token_grammar_mutated;
    std::span<const uint8_t> token_is_forced;
    std::span<const warp_finish_reason_t> token_finish_reasons;
    bool grammar_mutated = false;
    bool cancelled = false;
    warp_status_t error_status = WARP_OK;
};

struct SpecSlotCommitResult {
    size_t slot_idx = 0U;
    uint64_t request_id = 0ULL;
    int actual_committed_count = 0;
    int accepted_draft_count = 0;
    int kv_len_after = 0;
    int rolled_back_kv_tokens = 0;
    bool truncated_by_stop_or_reasoning = false;
    bool is_finished = false;
    bool slot_released = false;
    warp_finish_reason_t finish_reason = WARP_FINISH_NONE;
    PublishedPrefixInfo published_prefix{};
};

// Pure-CPU continuous batching planner enforcing strict P1/P2 separation and graph budgets.
class SchedulerCore {
  public:
    SchedulerCore(const SchedulerConfig& config, PrefixCache& prefix_cache,
                  CudaGraphsPoolBudget& graphs_budget);
    ~SchedulerCore() noexcept;

    SchedulerCore(const SchedulerCore&) = delete;
    SchedulerCore& operator=(const SchedulerCore&) = delete;
    SchedulerCore(SchedulerCore&&) = delete;
    SchedulerCore& operator=(SchedulerCore&&) = delete;

    [[nodiscard]] warp_status_t submit(const GenerationRequest& req);
    [[nodiscard]] warp_status_t plan_next_step(StepPlan& out_plan);

    // Plans the next step using per-slot speculative draft proposals indexed by slot_idx (pass
    // an empty span when proposing 0 drafts). Enforces strict P1/P2 separation, row_count_i <= 8
    // for speculative slots, sum_i row_count_i <= 16, and captures per-slot rollback snapshots.
    [[nodiscard]] warp_status_t
    build_speculative_decode_step(std::span<const std::span<const int32_t>> per_slot_drafts,
                                  StepPlan& out_plan);

    [[nodiscard]] warp_status_t
    complete_prefill_chunk(const PrefillPlan& plan,
                           std::optional<int32_t> sampled_token = std::nullopt,
                           bool is_finished = false, PublishedPrefixInfo* out_published = nullptr);

    [[nodiscard]] warp_status_t
    complete_decode_step(const DecodePlan& plan, std::span<const int32_t> sampled_tokens,
                         std::span<const bool> finished_flags,
                         std::vector<PublishedPrefixInfo>* out_published = nullptr);

    // Transactionally commits verified speculative tokens across every slot in `plan`:
    // walks tokens sequentially through each slot's PhaseSamplerHost / ReasoningController,
    // truncates immediately on stop/EOS/max_new_tokens/reasoning transitions, rolls back
    // uncommitted KV blocks via PrefixCache::rollback_range(), publishes newly completed prefix
    // super-blocks up to committed_kv_len, emits StepEvents, and returns per-slot commit stats.
    [[nodiscard]] warp_status_t commit_slots(const DecodePlan& plan,
                                             std::span<const SpecSlotCommitInput> inputs,
                                             const StepCallback& on_event,
                                             std::vector<SpecSlotCommitResult>& out_results);

    // Rolls back uncommitted speculative KV allocations for every active slot in `plan`.
    void rollback_speculative_decode_step(const DecodePlan& plan) noexcept;

    [[nodiscard]] warp_status_t cancel(uint64_t request_id);
    void clear_cache();
    [[nodiscard]] warp_status_t reconfigure(const SchedulerConfig& new_cfg);

    void enqueue_ff_tokens(size_t slot_idx, std::span<const int32_t> tokens, bool grammar_stopped);

    // Reserves kEstimatedBytesPerGraph upfront before lazily capturing a decode graph width.
    [[nodiscard]] bool should_capture_graph(int bucket_rows);
    [[nodiscard]] bool is_graph_captured(int bucket_rows) const noexcept;
    void release_captured_graph(int bucket_rows) noexcept;
    void clear_captured_graphs() noexcept;
    [[nodiscard]] uint64_t graphs_reserved_bytes() const noexcept;

    [[nodiscard]] bool has_active_or_waiting() const noexcept;
    [[nodiscard]] bool has_pending_prefill() const noexcept;
    [[nodiscard]] std::vector<size_t> active_decode_slots() const;
    [[nodiscard]] size_t active_slot_count() const noexcept;
    [[nodiscard]] uint32_t available_slots() const noexcept;
    [[nodiscard]] std::pair<uint32_t, uint32_t> available_kv_blocks() const noexcept;
    [[nodiscard]] bool can_admit_request(uint32_t prompt_tokens,
                                         uint32_t max_new_tokens) const noexcept;
    [[nodiscard]] size_t waiting_count() const noexcept { return waiting_.size(); }
    [[nodiscard]] std::optional<size_t> find_slot(uint64_t request_id) const noexcept;
    [[nodiscard]] const RequestSlot& slot(size_t slot_idx) const noexcept {
        return slots_[slot_idx];
    }
    [[nodiscard]] RequestSlot& mutable_slot(size_t slot_idx) noexcept { return slots_[slot_idx]; }
    [[nodiscard]] const SchedulerConfig& config() const noexcept { return config_; }
    [[nodiscard]] EngineMetrics metrics() const noexcept;

  private:
    friend struct SchedulerCoreOps;

    SchedulerConfig config_{};
    PrefixCache& prefix_cache_;
    CudaGraphsPoolBudget& graphs_budget_;

    std::vector<RequestSlot> slots_;
    std::deque<GenerationRequest> waiting_;
    std::unordered_set<int> captured_buckets_;
    uint64_t next_admission_seq_ = 0ULL;
    bool kv_admission_blocked_ = false;

    uint64_t decode_steps_ = 0ULL;
    uint64_t graph_launches_ = 0ULL;
    uint64_t eager_decode_launches_ = 0ULL;
    uint64_t prefix_cache_hits_ = 0ULL;
    uint64_t prefix_cache_hit_tokens_ = 0ULL;
    uint64_t prefix_cache_misses_ = 0ULL;
};

} // namespace warp::scheduler
