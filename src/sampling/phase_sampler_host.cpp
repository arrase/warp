#include "warp/sampling/phase_sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace warp::sampling {

warp_status_t validate_sampling_params(const SamplingParams& params, int32_t vocab_size) noexcept {
    if (vocab_size <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!std::isfinite(params.temperature) || params.temperature < 0.0F) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.top_k < 0) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!std::isfinite(params.top_p) || params.top_p <= 0.0F || params.top_p > 1.0F) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!std::isfinite(params.min_p) || params.min_p < 0.0F || params.min_p > 1.0F) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.top_logprobs > kMaxTopLogprobs) {
        return WARP_ERR_INVALID_ARG;
    }
    for (const LogitBiasEntry& entry : params.logit_bias) {
        if (entry.token_id < 0 || entry.token_id >= vocab_size || !std::isfinite(entry.bias)) {
            return WARP_ERR_INVALID_ARG;
        }
    }
    return WARP_OK;
}

warp_status_t PhaseSamplerHost::init(int32_t vocab_size, const SamplingParams& params,
                                     ReasoningDialect dialect, const ReasoningConfig& reasoning,
                                     int32_t max_new_tokens,
                                     std::span<const VocabTokenFlags> vocab_flags) {
    if (max_new_tokens < 0) {
        return WARP_ERR_INVALID_ARG;
    }
    if (const warp_status_t st = validate_sampling_params(params, vocab_size); st != WARP_OK) {
        return st;
    }

    vocab_size_ = vocab_size;
    max_new_tokens_ = max_new_tokens;
    generated_tokens_ = 0;
    finished_ = (max_new_tokens == 0);
    params_ = params;
    controller_ = ReasoningController(std::move(dialect), reasoning, max_new_tokens, vocab_flags);
    initialized_ = true;
    return WARP_OK;
}

std::optional<int32_t> PhaseSamplerHost::next_forced_token() const noexcept {
    if (!initialized_ || finished_) {
        return std::nullopt;
    }
    return controller_.next_forced_token();
}

std::vector<LogitBiasEntry> PhaseSamplerHost::effective_logit_bias() const {
    std::map<int32_t, double> merged_user;
    for (const LogitBiasEntry& entry : params_.logit_bias) {
        merged_user[entry.token_id] += static_cast<double>(entry.bias);
    }

    const auto fmax = static_cast<double>(std::numeric_limits<float>::max());
    std::map<int32_t, float> merged;
    for (const auto& [token_id, sum] : merged_user) {
        merged[token_id] = static_cast<float>(std::clamp(sum, -fmax, fmax));
    }

    const float neg_inf = -std::numeric_limits<float>::infinity();
    const ReasoningDialect& dialect = controller_.dialect();
    for (const int32_t id : dialect.suppress_token_ids) {
        if (id >= 0 && id < vocab_size_) {
            merged[id] = neg_inf;
        }
    }

    // Suppress single-token thought re-entry in Answer phase or when thinking is disabled.
    if (dialect.thought_start_seq.size() == 1U &&
        (controller_.phase() == ReasoningPhase::Answer || !controller_.config().enable_thinking)) {
        const int32_t start_id = dialect.thought_start_seq[0];
        if (start_id >= 0 && start_id < vocab_size_) {
            merged[start_id] = neg_inf;
        }
    }

    std::vector<LogitBiasEntry> out;
    out.reserve(merged.size());
    for (const auto& [token_id, bias] : merged) {
        out.push_back(LogitBiasEntry{.token_id = token_id, .bias = bias});
    }
    return out;
}

scheduler::StepEvent PhaseSamplerHost::consume_gpu_result(uint64_t request_id,
                                                          const SamplingTokenResult& gpu_result,
                                                          bool was_forced) {
    if (gpu_result.sampled_id < 0 || gpu_result.sampled_id >= vocab_size_) {
        finished_ = true;
        return scheduler::StepEvent{
            .request_id = request_id,
            .token_id = -1,
            .logprob = -std::numeric_limits<float>::infinity(),
            .phase = controller_.phase(),
            .is_finished = true,
            .is_forced = was_forced,
            .status = WARP_ERR_INTERNAL,
        };
    }

    const ReasoningPhase prev_phase = controller_.phase();
    controller_.observe_emitted_token(gpu_result.sampled_id, was_forced);
    const ReasoningPhase new_phase = controller_.phase();

    ReasoningPhase event_phase = prev_phase;
    if (was_forced) {
        event_phase = ReasoningPhase::Forcing;
    } else if (prev_phase == ReasoningPhase::Idle) {
        event_phase = new_phase;
    }

    ++generated_tokens_;
    const bool hit_stop = !was_forced && controller_.is_stop_token(gpu_result.sampled_id);
    const bool hit_limit = generated_tokens_ >= max_new_tokens_;
    if (hit_stop || hit_limit) {
        finished_ = true;
    }

    scheduler::StepEvent event{};
    event.request_id = request_id;
    event.token_id = gpu_result.sampled_id;
    event.logprob = gpu_result.sampled_logprob;
    event.top_count = std::min(gpu_result.top_count, kMaxTopLogprobs);
    event.top_logprobs = gpu_result.top_entries;
    event.phase = event_phase;
    event.is_finished = finished_;
    event.is_forced = was_forced;
    event.status = WARP_OK;
    return event;
}

void PhaseSamplerHost::request_answer_now() noexcept {
    if (initialized_ && !finished_) {
        controller_.request_answer_now();
    }
}

} // namespace warp::sampling
