#pragma once

#include "golden.hpp"
#include "warp/result.hpp"
#include "warp/sampling/sampling_types.hpp"
#include "warp/scheduler/scheduler_types.hpp"
#include "warp/warp_vocab.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace warp::eval {

enum class EvalMode : uint8_t {
    Generate = 0U,
    PplGate = 1U,
    ForcedScore = 2U,
    DistributionAgreement = 3U,
};

[[nodiscard]] std::string_view eval_mode_name(EvalMode mode) noexcept;
[[nodiscard]] std::optional<EvalMode> parse_eval_mode(std::string_view text) noexcept;
[[nodiscard]] std::string_view
reasoning_effort_name(warp::sampling::ReasoningEffort effort) noexcept;
[[nodiscard]] std::optional<warp::sampling::ReasoningEffort>
parse_reasoning_effort(std::string_view text) noexcept;

struct EvalRuntimeConfig {
    std::vector<int> chunk_sizes = {512};
    int lm_head_micro_batch = 64;
    int max_context = 32768;
    int device_index = 0;
    bool tied_bf16_lm_head = false;
    std::optional<bool> prefix_cache_override = std::nullopt;
    bool no_cuda_graphs = false;
};

struct EvalGateThresholds {
    double max_nats = 0.05;
    std::optional<double> max_ppl = std::nullopt;
    std::optional<double> max_ppl_ratio = std::nullopt;
    double near_tie_tol = 1e-3;
};

struct EvalCliOptions {
    bool show_help = false;
    std::filesystem::path warp_path;
    EvalMode mode = EvalMode::Generate;
    std::filesystem::path golden_dir;
    std::string tokens_csv;
    std::filesystem::path tokens_json_path;
    int repeat = 1;
    int32_t max_tokens = 128;
    EvalRuntimeConfig runtime{};
    EvalGateThresholds gates{};
    warp::sampling::SamplingParams sampling{};
    warp::sampling::ReasoningConfig reasoning{};
    int answer_now_at = -1;
    bool json_output = false;

    [[nodiscard]] bool effective_prefix_cache() const noexcept {
        if (runtime.prefix_cache_override.has_value()) {
            return *runtime.prefix_cache_override;
        }
        return mode == EvalMode::Generate;
    }
};

struct EvalCliParseResult {
    EvalCliOptions options;
    std::string error;
    bool show_usage = false;

    [[nodiscard]] bool ok() const noexcept { return error.empty(); }
};

[[nodiscard]] std::string_view eval_cli_usage() noexcept;
[[nodiscard]] EvalCliParseResult parse_eval_cli_args(std::span<const std::string_view> args);
[[nodiscard]] warp::scheduler::SchedulerConfig
make_scheduler_config(const EvalCliOptions& opts) noexcept;

[[nodiscard]] Result<std::vector<int32_t>> parse_tokens_csv(std::string_view csv);
[[nodiscard]] Result<std::vector<int32_t>> load_tokens_json(const std::filesystem::path& path);
[[nodiscard]] Result<std::vector<int32_t>> load_eval_tokens(const EvalCliOptions& opts);

struct EvalRunSummary {
    EvalMode mode = EvalMode::Generate;
    bool passed = false;
    std::string error;
    int passes_executed = 0;
    bool repeat_matched = true;
    size_t prompt_token_count = 0U;
    std::optional<double> ref_ppl = std::nullopt;
    std::optional<double> got_ppl = std::nullopt;
    std::optional<ForcedScoreReport> forced_score = std::nullopt;
    std::optional<DistributionAgreementReport> distribution = std::nullopt;
    std::vector<int32_t> generated_tokens;
    std::vector<float> generated_logprobs;
    std::vector<warp::sampling::ReasoningPhase> generated_phases;
    std::string decoded_text;
    size_t forced_token_count = 0U;
    bool answer_now_triggered = false;
    double graph_hits_pct = 0.0;
    uint64_t vram_weights_bytes = 0ULL;
    warp::scheduler::EngineMetrics metrics{};
};

[[nodiscard]] EvalRunSummary run_eval(const EvalCliOptions& opts,
                                      warp::scheduler::PipeAEngineFacade& engine,
                                      const WarpVocabTable* vocab = nullptr);

[[nodiscard]] std::string eval_summary_to_json(const EvalRunSummary& summary);
[[nodiscard]] std::string eval_summary_to_text(const EvalRunSummary& summary);

} // namespace warp::eval
