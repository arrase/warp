#pragma once

#include "warp.h"
#include "warp/sampling/sampling_types.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace warp::scheduler {

enum class SwaPagingMode : uint8_t {
    DynamicLinear = 0U,
    StaticRingCow = 1U,
};

enum class DecodeStagingMode : uint8_t {
    Sync = 0U,
    DoubleBufferedOverlap = 1U,
};

enum class SamplingTailMode : uint8_t {
    FusedInGraph = 0U,
    SplitInGraph = 1U,
    FusedPostGraph = 2U,
    SplitPostGraph = 3U,
};

struct SchedulerConfig {
    int max_batch = 4;
    int max_context_tokens = 32768;
    int max_chunk_tokens = 512;
    int eval_lm_head_micro_batch = 16;
    bool enable_prefix_cache = true;
    bool enable_cuda_graphs = true;
    SwaPagingMode swa_paging_mode = SwaPagingMode::DynamicLinear;
    DecodeStagingMode staging_mode = DecodeStagingMode::Sync;
    SamplingTailMode sampling_tail_mode = SamplingTailMode::FusedPostGraph;
};

struct GenerationRequest {
    uint64_t request_id = 0ULL;
    std::vector<int32_t> prompt_tokens;
    int32_t max_new_tokens = 128;
    sampling::SamplingParams sampling{};
    sampling::ReasoningConfig reasoning{};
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
};

struct ForcedScoreRequest {
    std::vector<int32_t> token_ids;
    int chunk_size = 512;
    int lm_head_micro_batch = 16;
    bool capture_full_logits = false;
    bool use_prefix_cache = false;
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

struct EngineMetrics {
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
};

using StepCallback = std::function<void(const StepEvent&)>;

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
    [[nodiscard]] virtual EngineMetrics metrics() const = 0;
    [[nodiscard]] virtual const EngineModelInfo& model_info() const = 0;
    [[nodiscard]] virtual const sampling::ReasoningDialect& dialect() const = 0;

  protected:
    PipeAEngineFacade() = default;
};

} // namespace warp::scheduler
