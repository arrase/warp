#pragma once

#include "warp.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

namespace warp::sampling {

inline constexpr uint32_t kMaxTopLogprobs = 20U;

struct LogitBiasEntry {
    int32_t token_id = 0;
    float bias = 0.0F;
};

struct SamplingParams {
    float temperature = 0.0F;
    int32_t top_k = 0;
    float top_p = 1.0F;
    float min_p = 0.0F;
    uint64_t seed = 0ULL;
    uint32_t top_logprobs = 0U;
    std::vector<LogitBiasEntry> logit_bias;
};

struct TopLogprobEntry {
    int32_t token_id = -1;
    float logprob = -std::numeric_limits<float>::infinity();
};

struct SamplingTokenResult {
    int32_t sampled_id = -1;
    float sampled_logprob = -std::numeric_limits<float>::infinity();
    uint32_t top_count = 0U;
    std::array<TopLogprobEntry, kMaxTopLogprobs> top_entries{};
};
static_assert(std::is_trivially_copyable_v<SamplingTokenResult>);

enum class ReasoningEffort : uint8_t {
    Default = 0U,
    Low = 1U,
    Medium = 2U,
    High = 3U,
    XHigh = 4U,
};

enum class ReasoningPhase : uint8_t {
    Idle = 0U,
    Thought = 1U,
    WaitingUtf8 = 2U,
    SoftStop = 3U,
    Forcing = 4U,
    Answer = 5U,
};

// Generic control-token and reasoning dialect populated exclusively by model-specific runners.
struct ReasoningDialect {
    int32_t bos_token_id = -1;
    int32_t pad_token_id = -1;
    std::vector<int32_t> eos_token_ids;
    std::vector<int32_t> suppress_token_ids;
    std::vector<int32_t> thought_start_seq;
    std::vector<int32_t> thought_end_seq;
    std::vector<int32_t> close_code_fence_seq;
    std::vector<int32_t> tool_call_start_seq;
    int32_t effort_low_budget = 128;
    int32_t effort_medium_budget = 512;
    int32_t effort_high_budget = 2048;
};

struct ReasoningConfig {
    bool enable_thinking = true;
    ReasoningEffort reasoning_effort = ReasoningEffort::Default;
    int32_t reasoning_budget_tokens = 0;
    int32_t answer_room = 0;
    int32_t soft_stop_tokens = 0;
    int32_t thinking_loop_tokens = 0;
    bool prompt_opens_thought = false;
};

struct VocabTokenFlags {
    uint8_t fence_count = 0U;
    uint8_t leading_backticks = 0U;
    uint8_t trailing_backticks = 0U;
    uint8_t is_all_backticks = 0U;
    uint8_t ends_sentence_or_newline = 0U;
    uint8_t utf8_incomplete_tail = 0U;
    uint8_t is_utf8_continuation_start = 0U;
    uint8_t is_all_utf8_continuation = 0U;
};
static_assert(sizeof(VocabTokenFlags) == 8U);

} // namespace warp::sampling
