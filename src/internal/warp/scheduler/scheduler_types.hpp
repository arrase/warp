#pragma once

#include "warp.h"
#include "warp/sampling/sampling_types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

struct LlgMatcher;

namespace warp {
class MoeArena;
class VirtualArena;
namespace gdn {
class GdnStatePool;
} // namespace gdn
} // namespace warp

namespace warp::scheduler {

inline constexpr int kMaxFfDecodeRows = 16;
inline constexpr uint32_t kMaxMultimodalSpans = 64U;
inline constexpr uint32_t kAudioPcm16kSamplesPerToken = 640U;
inline constexpr uint32_t kMaxAudioPcm16kSamples = 1920000U;

struct PrefixHash {
    uint64_t lo = 0ULL;
    uint64_t hi = 0ULL;

    [[nodiscard]] bool operator==(const PrefixHash&) const noexcept = default;
};

struct PrefixHashHasher {
    [[nodiscard]] size_t operator()(const PrefixHash& hash) const noexcept {
        return static_cast<size_t>(hash.lo ^ (hash.hi * 0x9E3779B97F4A7C15ULL));
    }
};

struct SchedulerConfig {
    int max_batch = 4;
    int max_context_tokens = 32768;
    int max_chunk_tokens = 512;
    int eval_lm_head_micro_batch = 64;
    bool enable_prefix_cache = true;
    bool enable_cuda_graphs = true;
    warp_speculative_mode_t speculative = WARP_SPECULATIVE_AUTO;
    warp_vision_mode_t vision_mode = WARP_VISION_MODE_AUTO;
    warp_kv_codec_t kv_codec = WARP_KV_CODEC_AUTO;
    warp_ple_placement_t ple_placement = WARP_PLE_PLACEMENT_AUTO;
    uint64_t moe_vram_budget_bytes = 0ULL;
    size_t moe_max_pages = 0U;
    bool is_hybrid_elastic = false;
};

struct MediaSpanDesc {
    uint32_t kind = 0U;       // warp_media_kind_t
    int32_t token_offset = 0; // inclusive start index of placeholder tokens
    int32_t token_count = 0;  // N_i tokens (excluding causal boundary tokens)
    uint32_t dim0 = 0U;       // IMAGE_RGB8: height; AUDIO_PCM16K: samples
    uint32_t dim1 = 0U;       // IMAGE_RGB8: width; AUDIO_PCM16K: 1
    uint32_t dim2 = 0U;       // IMAGE_RGB8: 3; AUDIO_PCM16K: 4
    const std::byte* host_bytes = nullptr;
    size_t byte_length = 0U;
    uint64_t content_hash_lo = 0ULL;
    uint64_t content_hash_hi = 0ULL;
};

[[nodiscard]] constexpr bool is_bidir_media_span(const MediaSpanDesc& span,
                                                 bool vision_is_causal) noexcept {
    return span.kind == static_cast<uint32_t>(WARP_MEDIA_IMAGE_RGB8) && !vision_is_causal;
}

struct GenerationRequest {
    uint64_t request_id = 0ULL;
    std::vector<int32_t> prompt_tokens;
    std::span<const int32_t> prompt_tokens_view;
    int32_t max_new_tokens = 128;
    sampling::SamplingParams sampling{};
    sampling::ReasoningConfig reasoning{};
    LlgMatcher* grammar_matcher = nullptr;
    bool grammar_after_thought = false;
    bool grammar_lazy_tool_trigger = false;
    std::vector<MediaSpanDesc> media_spans;
    std::function<void()> on_media_consumed;

    [[nodiscard]] std::span<const int32_t> prompt_span() const noexcept {
        return !prompt_tokens_view.empty() ? prompt_tokens_view
                                           : std::span<const int32_t>(prompt_tokens);
    }
};

struct StepEvent {
    uint64_t request_id = 0ULL;
    int32_t token_id = -1;
    float logprob = 0.0F;
    uint32_t top_count = 0U;
    std::array<sampling::TopLogprobEntry, sampling::kMaxTopLogprobs> top_logprobs{};
    sampling::ReasoningPhase phase = sampling::ReasoningPhase::Answer;
    bool is_finished = false;
    bool is_forced = false;
    warp_status_t status = WARP_OK;
    bool grammar_mutated = false;
    warp_finish_reason_t finish_reason = WARP_FINISH_NONE;
};

struct ForcedScoreRequest {
    std::vector<int32_t> token_ids;
    int chunk_size = 512;
    int lm_head_micro_batch = 64;
    bool capture_full_logits = false;
    bool use_prefix_cache = false;
    uint64_t request_id = 0ULL;
    std::vector<MediaSpanDesc> media_spans;
    std::function<void()> on_media_consumed;
};

struct ForcedScoreResult {
    std::vector<double> target_logprobs;
    std::vector<int32_t> argmax_ids;
    std::vector<float> full_logits;
    double ppl = 0.0;
    uint64_t prefix_hit_tokens = 0ULL;
};

struct EngineModelInfo {
    std::string model_id;
    int32_t vocab_size = 0;
    int32_t hidden_size = 0;
    int32_t num_layers = 0;
    int32_t max_context_tokens = 0;
    bool uses_mxfp8_lm_head = false;
    uint64_t vram_weights_bytes = 0ULL;
    uint64_t active_weight_bytes_per_token = 0ULL;
    uint64_t kv_bytes_per_token_per_seq = 0ULL;
    uint64_t swa_active_kv_bytes_per_seq = 0ULL;
};

struct VisionCapabilities {
    bool supported = false;
    bool has_weights = false;
    warp_vision_mode_t active_mode = WARP_VISION_MODE_DISABLED;
    uint32_t side_multiple = 0U;
    uint32_t max_tokens_per_image = 0U;
    uint64_t media_embed_va_bytes = 0ULL;
    bool vision_is_causal = false;
};

struct AudioCapabilities {
    bool supported = false;
    bool has_weights = false;
};

struct MediaCapabilities {
    VisionCapabilities vision{};
    AudioCapabilities audio{};
};

struct VisionMetrics {
    uint64_t vision_images_total = 0ULL;
    uint64_t vision_encode_time_us = 0ULL;
    uint64_t encoder_borrow_count = 0ULL;
    uint64_t encoder_borrow_time_us = 0ULL;
    uint64_t audio_clips_total = 0ULL;
    uint64_t audio_encode_time_us = 0ULL;
};

struct GdnCacheMetrics {
    uint64_t evacuations = 0ULL;
    uint64_t restores = 0ULL;
    uint64_t live_snapshots = 0ULL;
    uint64_t evictions = 0ULL;
    uint64_t pinned_bytes = 0ULL;
};

struct EngineMetrics {
    using VisionMetrics = warp::scheduler::VisionMetrics;
    using GdnCacheMetrics = warp::scheduler::GdnCacheMetrics;

    struct LlgMetrics {
        uint64_t validate_count = 0ULL;
        uint64_t validate_p50_ns = 0ULL;
        uint64_t mask_count = 0ULL;
        uint64_t reject_count = 0ULL;
        uint64_t ff_tokens_total = 0ULL;
    };

    struct SpecMetrics {
        uint64_t draft_tokens_total = 0ULL;
        uint64_t accepted_tokens_total = 0ULL;
        uint64_t verify_steps_total = 0ULL;
        uint64_t suffix_hits_total = 0ULL;
        uint64_t drafter_time_us = 0ULL;
    };

    struct MoeMetrics {
        uint64_t gpu_time_us = 0ULL;
        uint64_t cpu_time_us = 0ULL;
        uint64_t cold_experts_total = 0ULL;
    };

    uint64_t decode_steps = 0ULL;
    uint64_t graph_launches = 0ULL;
    uint64_t eager_decode_launches = 0ULL;
    uint64_t prefix_cache_hits = 0ULL;
    uint64_t prefix_cache_hit_tokens = 0ULL;
    uint64_t prefix_cache_misses = 0ULL;
    uint64_t captured_graph_count = 0ULL;
    uint64_t kv_swa_live_blocks = 0ULL;
    uint64_t kv_global_live_blocks = 0ULL;
    uint64_t vram_weights_bytes = 0ULL;
    uint64_t vram_kv_bytes = 0ULL;
    LlgMetrics llg{};
    SpecMetrics spec{};
    MoeMetrics moe{};
    VisionMetrics vision{};
    GdnCacheMetrics gdn_cache{};
};

struct EngineMemorySnapshot {
    uint64_t kv_swa_mapped_bytes = 0ULL;
    uint64_t kv_global_mapped_bytes = 0ULL;
    uint64_t kv_budget_bytes = 0ULL;
    uint64_t graphs_reserved_bytes = 0ULL;
    uint64_t persistent_scratch_bytes = 0ULL;
    uint64_t pinned_staging_bytes = 0ULL;
    uint64_t vram_moe_bytes = 0ULL;
    uint64_t vram_drafter_bytes = 0ULL;
    uint64_t pinned_drafter_bytes = 0ULL;
    uint64_t vram_drafter_slot_bytes = 0ULL;
    uint64_t vram_vision_bytes = 0ULL;
    uint64_t pinned_vision_bytes = 0ULL;
    uint64_t vram_gdn_bytes = 0ULL;
    uint64_t pinned_gdn_snapshot_bytes = 0ULL;
    uint64_t host_ple_bytes = 0ULL;
    uint32_t moe_hot_experts = 0U;
    uint32_t moe_total_experts = 0U;
};

using StepCallback = std::function<void(const StepEvent&)>;
using ScoreChunkCallback =
    std::function<warp_status_t(uint32_t chunk_offset, std::span<const warp_score_entry_t> entries,
                                uint32_t prefix_hit_tokens, bool is_final)>;

struct EngineArenaHandles {
    warp::MoeArena* moe_arena = nullptr;
    warp::gdn::GdnStatePool* gdn_state_pool = nullptr;
};

struct EngineAvailability {
    uint32_t available_slots = 1U;
    uint32_t available_swa_kv_blocks = 0U;
    uint32_t available_global_kv_blocks = 0U;
    bool has_active_prefill = false;
};

class PipeAEngineFacade {
  public:
    virtual ~PipeAEngineFacade() = default;

    PipeAEngineFacade(const PipeAEngineFacade&) = delete;
    PipeAEngineFacade& operator=(const PipeAEngineFacade&) = delete;
    PipeAEngineFacade(PipeAEngineFacade&&) = delete;
    PipeAEngineFacade& operator=(PipeAEngineFacade&&) = delete;

    [[nodiscard]] virtual warp_status_t submit(const GenerationRequest& req) = 0;
    [[nodiscard]] virtual warp_status_t step(const StepCallback& on_event) = 0;
    [[nodiscard]] virtual warp_status_t run_until_idle(const StepCallback& on_event) = 0;
    [[nodiscard]] virtual warp_status_t cancel(uint64_t request_id) = 0;
    [[nodiscard]] virtual warp_status_t answer_now(uint64_t request_id) = 0;
    [[nodiscard]] virtual warp_status_t clear_cache() = 0;
    [[nodiscard]] virtual warp_status_t score_forced(const ForcedScoreRequest& req,
                                                     ForcedScoreResult& out) = 0;
    [[nodiscard]] virtual warp_status_t score_forced_chunks(const ForcedScoreRequest& req,
                                                            const ScoreChunkCallback& on_chunk) {
        (void)req;
        (void)on_chunk;
        return WARP_ERR_UNSUPPORTED;
    }
    [[nodiscard]] virtual EngineMetrics metrics() const = 0;
    [[nodiscard]] virtual const EngineModelInfo& model_info() const = 0;
    [[nodiscard]] virtual const sampling::ReasoningDialect& dialect() const = 0;
    [[nodiscard]] virtual int max_logits_rows() const noexcept { return 0; }

    [[nodiscard]] virtual warp_status_t reconfigure(const SchedulerConfig& new_cfg,
                                                    size_t new_swa_max_pages,
                                                    size_t new_global_max_pages) {
        (void)new_cfg;
        (void)new_swa_max_pages;
        (void)new_global_max_pages;
        return WARP_ERR_UNSUPPORTED;
    }
    virtual void invalidate_graphs() noexcept {
        // Default no-op for facades without captured CUDA graphs.
    }
    [[nodiscard]] virtual std::vector<VirtualArena*> weight_arenas() { return {}; }
    [[nodiscard]] virtual warp_status_t on_before_park() { return WARP_OK; }
    virtual void on_weights_parked() noexcept {
        // Default no-op hook for non-parkable facades.
    }
    [[nodiscard]] virtual warp_status_t on_weights_reactivated() noexcept { return WARP_OK; }
    [[nodiscard]] virtual size_t reclaimable_kv_pages() const noexcept { return 0U; }
    [[nodiscard]] virtual size_t evict_unpinned_kv_pages(size_t target_pages) {
        (void)target_pages;
        return 0U;
    }
    [[nodiscard]] virtual warp_status_t set_kv_max_pages(size_t new_swa_max_pages,
                                                         size_t new_global_max_pages) {
        (void)new_swa_max_pages;
        (void)new_global_max_pages;
        return WARP_ERR_UNSUPPORTED;
    }
    [[nodiscard]] virtual EngineMemorySnapshot memory_snapshot() const noexcept { return {}; }
    [[nodiscard]] virtual SchedulerConfig active_config() const noexcept { return {}; }
    [[nodiscard]] virtual EngineAvailability availability() const noexcept { return {}; }
    [[nodiscard]] virtual EngineArenaHandles arena_handles() noexcept { return {}; }
    [[nodiscard]] virtual size_t restore_borrowed_moe_pages(size_t max_pages) {
        (void)max_pages;
        return 0U;
    }
    [[nodiscard]] virtual MediaCapabilities media_capabilities() const noexcept { return {}; }
    [[nodiscard]] virtual warp_speculative_mode_t active_speculative_mode() const noexcept {
        return WARP_SPECULATIVE_DISABLED;
    }

  protected:
    PipeAEngineFacade() = default;
};

} // namespace warp::scheduler
