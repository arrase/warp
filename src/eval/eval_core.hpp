#pragma once

#include "golden.hpp"
#include "warp.h"
#include "warp/result.hpp"
#include "warp/sampling/sampling_types.hpp"
#include "warp/scheduler/scheduler_types.hpp"
#include "warp/warp_vocab.hpp"

#include <chrono>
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
    EceGate = 4U,
};

enum class ClassifyQuestionType : uint8_t {
    Choice = 0U,
    Score = 1U,
    Noul = 2U,
};

[[nodiscard]] std::string_view eval_mode_name(EvalMode mode) noexcept;
[[nodiscard]] std::optional<EvalMode> parse_eval_mode(std::string_view text) noexcept;
[[nodiscard]] std::string_view classify_question_type_name(ClassifyQuestionType type) noexcept;
[[nodiscard]] std::optional<ClassifyQuestionType>
parse_classify_question_type(std::string_view text) noexcept;
[[nodiscard]] std::string_view
reasoning_effort_name(warp::sampling::ReasoningEffort effort) noexcept;
[[nodiscard]] std::optional<warp::sampling::ReasoningEffort>
parse_reasoning_effort(std::string_view text) noexcept;
[[nodiscard]] std::string_view speculative_mode_name(warp_speculative_mode_t mode) noexcept;
[[nodiscard]] std::optional<warp_speculative_mode_t>
parse_speculative_mode(std::string_view text) noexcept;
[[nodiscard]] std::optional<uint64_t> parse_byte_size(std::string_view text) noexcept;

struct EvalRuntimeConfig {
    std::vector<int> chunk_sizes = {512};
    int ref_chunk_size = 0;
    int lm_head_micro_batch = 64;
    int max_context = 32768;
    int device_index = 0;
    bool tied_bf16_lm_head = false;
    std::optional<bool> prefix_cache_override = std::nullopt;
    bool no_cuda_graphs = false;
    warp_speculative_mode_t speculative = WARP_SPECULATIVE_AUTO;
    uint64_t moe_vram_budget_bytes = 0ULL;
};

struct EvalGateThresholds {
    double max_nats = 0.05;
    std::optional<double> max_ppl = std::nullopt;
    std::optional<double> max_ppl_ratio = std::nullopt;
    double near_tie_tol = 1e-3;
    double ece_threshold = 0.015;
    uint32_t ece_bins = 15U;
};

struct EvalCliOptions {
    bool show_help = false;
    std::filesystem::path warp_path;
    EvalMode mode = EvalMode::Generate;
    std::filesystem::path golden_dir;
    std::string tokens_csv;
    std::filesystem::path tokens_json_path;
    std::filesystem::path ref_safetensors_path;
    std::filesystem::path dataset_path;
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
[[nodiscard]] warp_model_config_t make_model_config(const EvalCliOptions& opts,
                                                    const char* model_id,
                                                    const char* model_path) noexcept;

[[nodiscard]] Result<std::vector<int32_t>> parse_tokens_csv(std::string_view csv);
[[nodiscard]] Result<std::vector<int32_t>> load_tokens_json(const std::filesystem::path& path);
[[nodiscard]] Result<std::vector<int32_t>> load_eval_tokens(const EvalCliOptions& opts);

struct ClassifyEvalItem {
    std::string id;
    warp_classify_mode_t mode = WARP_CLASSIFY_MODE_SEPARATE;
    ClassifyQuestionType question_type = ClassifyQuestionType::Choice;
    uint32_t option_count = 0U;
    uint32_t label = 0U;
    std::vector<int32_t> tokens;
    std::vector<int32_t> seq_offsets;
    std::vector<int32_t> seg_lengths;
    std::vector<int32_t> markers;
};

struct ClassifyDataset {
    std::string dataset_id;
    double temperature = 0.0;
    std::vector<ClassifyEvalItem> items;
};

struct EceSliceMetrics {
    uint64_t items = 0ULL;
    double ece_cand = 0.0;
    double ece_ref = 0.0;
    double delta_ece = 0.0;
    double acc_cand = 0.0;
    double acc_ref = 0.0;
};

struct EceAgreementMetrics {
    double mean_abs_dp = 0.0;
    double max_abs_dp = 0.0;
    uint64_t top1_matches = 0ULL;
    double top1_agreement = 0.0;
};

struct EceBrierMetrics {
    double cand = 0.0;
    double ref = 0.0;
    double delta = 0.0;
};

struct EceGateMetrics {
    uint64_t total_items = 0ULL;
    uint32_t num_bins = 15U;
    double temperature = 0.0;
    double threshold = 0.015;

    double ece_cand = 0.0;
    double ece_ref = 0.0;
    double delta_ece = 0.0;
    double abs_delta_ece = 0.0;

    EceSliceMetrics choice{};
    EceSliceMetrics score{};
    EceSliceMetrics noul{};
    EceAgreementMetrics agreement{};

    double score_mae = 0.0;
    double noul_margin_spearman = 0.0;
    EceBrierMetrics brier{};

    bool passed = false;
    std::string error;
};

[[nodiscard]] Result<ClassifyDataset> load_classify_dataset(const std::filesystem::path& path);
[[nodiscard]] Result<std::optional<double>>
read_warp_readout_temperature(const WarpFile& warp_file);
[[nodiscard]] EceGateMetrics
compute_ece_gate_metrics(const ClassifyDataset& dataset,
                         std::span<const std::vector<float>> cand_logits,
                         std::span<const std::vector<float>> ref_logits, uint32_t num_bins = 15U,
                         double threshold = 0.015);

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
    std::optional<EceGateMetrics> ece_gate = std::nullopt;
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

struct WarpCApiOps {
    warp_status_t (*event_fd)(warp_engine_t*, warp_pipeline_t, int*) noexcept = nullptr;
    warp_status_t (*models_query)(warp_engine_t*, warp_model_info_t*, uint32_t,
                                  uint32_t*) noexcept = nullptr;
    warp_status_t (*staging_acquire)(warp_engine_t*, uint64_t,
                                     warp_staging_lease_t*) noexcept = nullptr;
    warp_status_t (*staging_release)(warp_engine_t*, uint64_t) noexcept = nullptr;
    warp_status_t (*submit)(warp_engine_t*, const warp_request_t*) noexcept = nullptr;
    warp_status_t (*drain_events)(warp_engine_t*, warp_pipeline_t, warp_event_t*, uint32_t,
                                  uint32_t*) noexcept = nullptr;
    warp_status_t (*output_release)(warp_engine_t*, uint64_t) noexcept = nullptr;
    warp_status_t (*cancel)(warp_engine_t*, uint64_t) noexcept = nullptr;
    warp_status_t (*answer_now)(warp_engine_t*, uint64_t) noexcept = nullptr;
    warp_status_t (*metrics)(warp_engine_t*, warp_engine_metrics_t*) noexcept = nullptr;
    warp_status_t (*cache_clear)(warp_engine_t*, const char*) noexcept = nullptr;
    const char* (*status_message)(warp_status_t) noexcept = nullptr;
};

inline constexpr std::chrono::milliseconds kDefaultClassifyWaitTimeout{120'000};

[[nodiscard]] inline WarpCApiOps live_warp_c_api_ops() noexcept {
    return WarpCApiOps{
        .event_fd = &warp_engine_event_fd,
        .models_query = &warp_models_query,
        .staging_acquire = &warp_staging_acquire,
        .staging_release = &warp_staging_release,
        .submit = &warp_submit,
        .drain_events = &warp_drain_events,
        .output_release = &warp_output_release,
        .cancel = &warp_cancel,
        .answer_now = &warp_answer_now,
        .metrics = &warp_engine_metrics,
        .cache_clear = &warp_cache_clear,
        .status_message = &warp_status_message,
    };
}

[[nodiscard]] Result<bool>
run_classify_dataset_c_abi(const WarpCApiOps& ops, warp_engine_t* engine, const char* model_id,
                           const ClassifyDataset& dataset,
                           std::vector<std::vector<float>>& out_logits,
                           std::chrono::milliseconds item_timeout = kDefaultClassifyWaitTimeout);

[[nodiscard]] inline Result<bool>
run_classify_dataset_c_abi(warp_engine_t* engine, const char* model_id,
                           const ClassifyDataset& dataset,
                           std::vector<std::vector<float>>& out_logits,
                           std::chrono::milliseconds item_timeout = kDefaultClassifyWaitTimeout) {
    return run_classify_dataset_c_abi(live_warp_c_api_ops(), engine, model_id, dataset, out_logits,
                                      item_timeout);
}

[[nodiscard]] EvalRunSummary run_eval_c_abi(const EvalCliOptions& opts, warp_engine_t* engine,
                                            std::string_view model_id, const WarpCApiOps& ops,
                                            const WarpVocabTable* vocab = nullptr);

[[nodiscard]] inline EvalRunSummary run_eval_c_abi(const EvalCliOptions& opts,
                                                   warp_engine_t* engine, std::string_view model_id,
                                                   const WarpVocabTable* vocab = nullptr) {
    return run_eval_c_abi(opts, engine, model_id, live_warp_c_api_ops(), vocab);
}

[[nodiscard]] EvalRunSummary run_distribution_agreement(const EvalCliOptions& opts,
                                                        warp::scheduler::PipeAEngineFacade& engine);

[[nodiscard]] std::string eval_summary_to_json(const EvalRunSummary& summary);
[[nodiscard]] std::string eval_summary_to_text(const EvalRunSummary& summary);

} // namespace warp::eval
