#include "eval_core.hpp"
#include "warp/hash.hpp"
#include "warp/warp_vocab.hpp"

#include <gtest/gtest.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace warp::eval {
namespace {

using scheduler::EngineMetrics;
using scheduler::EngineModelInfo;
using scheduler::ForcedScoreRequest;
using scheduler::ForcedScoreResult;
using scheduler::GenerationRequest;
using scheduler::PipeAEngineFacade;
using scheduler::StepCallback;
using scheduler::StepEvent;

struct ScopedTempDir {
    std::filesystem::path path;

    ScopedTempDir() {
        static std::atomic<uint64_t> counter{0ULL};
        const uint64_t id = counter.fetch_add(1ULL, std::memory_order_relaxed);
        path = std::filesystem::temp_directory_path() /
               ("warp_test_eval_core_" + std::to_string(::getpid()) + "_" + std::to_string(id));
        std::filesystem::create_directories(path);
    }

    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }

    ScopedTempDir(const ScopedTempDir&) = delete;
    ScopedTempDir& operator=(const ScopedTempDir&) = delete;
};

struct SyntheticTensor {
    std::string name;
    std::string dtype;
    std::vector<uint64_t> shape;
    std::vector<std::byte> bytes;
};

template <typename T>
SyntheticTensor make_tensor(std::string name, std::string dtype, std::vector<uint64_t> shape,
                            std::span<const T> values) {
    SyntheticTensor t;
    t.name = std::move(name);
    t.dtype = std::move(dtype);
    t.shape = std::move(shape);
    const auto raw = std::as_bytes(values);
    t.bytes.assign(raw.begin(), raw.end());
    return t;
}

std::string format_shape_json(std::span<const uint64_t> shape) {
    std::string out = "[";
    for (size_t i = 0U; i < shape.size(); ++i) {
        if (i > 0U) {
            out += ",";
        }
        out += std::to_string(shape[i]);
    }
    out += "]";
    return out;
}

void write_synthetic_golden_package(const std::filesystem::path& dir,
                                    const std::vector<SyntheticTensor>& tensors) {
    std::filesystem::create_directories(dir);
    std::string sf_header = "{";
    std::vector<std::byte> payload;
    uint64_t cursor = 0ULL;
    for (size_t i = 0U; i < tensors.size(); ++i) {
        const SyntheticTensor& t = tensors[i];
        const uint64_t end = cursor + static_cast<uint64_t>(t.bytes.size());
        if (i > 0U) {
            sf_header += ",";
        }
        sf_header += std::format(R"("{}":{{"dtype":"{}","shape":{},"data_offsets":[{},{}]}})",
                                 t.name, t.dtype, format_shape_json(t.shape), cursor, end);
        payload.insert(payload.end(), t.bytes.begin(), t.bytes.end());
        cursor = end;
    }
    sf_header += "}";

    const std::filesystem::path sf_path = dir / "tensors.safetensors";
    {
        std::ofstream out(sf_path, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(out.is_open());
        const auto hdr_len = static_cast<uint64_t>(sf_header.size());
        out.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
        out.write(sf_header.data(), static_cast<std::streamsize>(sf_header.size()));
        if (!payload.empty()) {
            out.write(reinterpret_cast<const char*>(payload.data()),
                      static_cast<std::streamsize>(payload.size()));
        }
    }

    const auto hash_res = sha256_file(sf_path);
    ASSERT_TRUE(hash_res.ok()) << hash_res.error;

    std::string tensors_json = "[";
    for (size_t i = 0U; i < tensors.size(); ++i) {
        if (i > 0U) {
            tensors_json += ",";
        }
        tensors_json +=
            std::format(R"({{"name":"{}","file":"tensors.safetensors","dtype":"{}","shape":{}}})",
                        tensors[i].name, tensors[i].dtype, format_shape_json(tensors[i].shape));
    }
    tensors_json += "]";

    const std::string manifest = std::format(
        R"({{"schema_version":1,"repo_id":"warp/synthetic-eval","revision":"v1","files_sha256":{{"tensors.safetensors":"{}"}},"tensors":{}}})",
        *hash_res.value, tensors_json);
    std::ofstream m_out(dir / "manifest.json", std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(m_out.is_open());
    m_out << manifest;
}

class FakePipeAEngine final : public PipeAEngineFacade {
  public:
    EngineModelInfo info{
        .model_id = "synthetic-test-model",
        .vocab_size = 16,
        .hidden_size = 32,
        .num_layers = 2,
        .max_context_tokens = 4096,
        .uses_mxfp8_lm_head = true,
        .vram_weights_bytes = 512ULL * 1024ULL * 1024ULL,
    };
    EngineMetrics current_metrics{
        .decode_steps = 10ULL,
        .graph_launches = 10ULL,
        .vram_weights_bytes = 512ULL * 1024ULL * 1024ULL,
        .vram_kv_bytes = 16ULL * 1024ULL * 1024ULL,
    };
    sampling::ReasoningDialect model_dialect{};

    // Generation scripting
    int silent_prefill_steps = 0;
    std::vector<StepEvent> scripted_events;
    std::function<std::vector<StepEvent>(int pass_idx, const GenerationRequest&)> gen_script_fn;
    std::vector<StepEvent> answer_now_override_events;

    // Score scripting
    std::function<warp_status_t(int pass_idx, const ForcedScoreRequest&, ForcedScoreResult&)>
        score_fn;

    // Recorded calls
    int submit_count = 0;
    int clear_cache_count = 0;
    int answer_now_count = 0;
    uint64_t last_answer_now_req_id = 0ULL;
    size_t answer_now_emitted_so_far = 0U;
    std::vector<int> seen_chunk_sizes;
    std::vector<int> seen_micro_batches;
    std::vector<bool> seen_capture_logits;
    std::vector<bool> seen_prefix_cache;

    [[nodiscard]] warp_status_t submit(const GenerationRequest& req) override {
        active_req_ = req;
        active_ = true;
        silent_remaining_ = silent_prefill_steps;
        event_cursor_ = 0U;
        emitted_in_pass_ = 0U;
        if (gen_script_fn) {
            active_events_ = gen_script_fn(submit_count, req);
        } else {
            active_events_ = scripted_events;
        }
        for (StepEvent& ev : active_events_) {
            ev.request_id = req.request_id;
        }
        ++submit_count;
        return WARP_OK;
    }

    [[nodiscard]] warp_status_t step(const StepCallback& on_event) override {
        if (!active_) {
            return WARP_OK;
        }
        if (silent_remaining_ > 0) {
            --silent_remaining_;
            return WARP_OK;
        }
        if (event_cursor_ >= active_events_.size()) {
            active_ = false;
            return WARP_OK;
        }
        const StepEvent ev = active_events_[event_cursor_++];
        ++emitted_in_pass_;
        if (ev.is_finished || event_cursor_ >= active_events_.size()) {
            active_ = false;
        }
        if (on_event) {
            on_event(ev);
        }
        return WARP_OK;
    }

    [[nodiscard]] warp_status_t run_until_idle(const StepCallback& on_event) override {
        while (active_) {
            if (const warp_status_t st = step(on_event); st != WARP_OK) {
                return st;
            }
        }
        return WARP_OK;
    }

    [[nodiscard]] warp_status_t cancel(uint64_t request_id) override {
        if (!active_ || active_req_.request_id != request_id) {
            return WARP_ERR_INVALID_ARG;
        }
        active_ = false;
        return WARP_OK;
    }

    [[nodiscard]] warp_status_t answer_now(uint64_t request_id) override {
        if (!active_ || active_req_.request_id != request_id) {
            return WARP_ERR_INVALID_ARG;
        }
        ++answer_now_count;
        last_answer_now_req_id = request_id;
        answer_now_emitted_so_far = emitted_in_pass_;
        if (!answer_now_override_events.empty()) {
            active_events_.resize(event_cursor_);
            for (StepEvent ev : answer_now_override_events) {
                ev.request_id = request_id;
                active_events_.push_back(ev);
            }
        }
        return WARP_OK;
    }

    [[nodiscard]] warp_status_t clear_cache() override {
        ++clear_cache_count;
        return WARP_OK;
    }

    [[nodiscard]] warp_status_t score_forced(const ForcedScoreRequest& req,
                                             ForcedScoreResult& out) override {
        const int pass_idx = static_cast<int>(seen_chunk_sizes.size());
        seen_chunk_sizes.push_back(req.chunk_size);
        seen_micro_batches.push_back(req.lm_head_micro_batch);
        seen_capture_logits.push_back(req.capture_full_logits);
        seen_prefix_cache.push_back(req.use_prefix_cache);
        if (!score_fn) {
            return WARP_ERR_INTERNAL;
        }
        return score_fn(pass_idx, req, out);
    }

    [[nodiscard]] EngineMetrics metrics() const override { return current_metrics; }
    [[nodiscard]] const EngineModelInfo& model_info() const override { return info; }
    [[nodiscard]] const sampling::ReasoningDialect& dialect() const override {
        return model_dialect;
    }

  private:
    GenerationRequest active_req_{};
    bool active_ = false;
    int silent_remaining_ = 0;
    size_t event_cursor_ = 0U;
    size_t emitted_in_pass_ = 0U;
    std::vector<StepEvent> active_events_;
};

TEST(EvalCoreCliTest, ParsesAllFlagsDefaultsAndPrefixCacheOverrides) {
    // Driverless --help / -h works with zero other flags.
    {
        const std::array<std::string_view, 1> args{"--help"};
        const EvalCliParseResult res = parse_eval_cli_args(args);
        ASSERT_TRUE(res.ok()) << res.error;
        EXPECT_TRUE(res.options.show_help);
        EXPECT_NE(eval_cli_usage().find("--file"), std::string_view::npos);
        EXPECT_NE(eval_cli_usage().find("--answer-now-at"), std::string_view::npos);
    }
    {
        const std::array<std::string_view, 1> args{"-h"};
        const EvalCliParseResult res = parse_eval_cli_args(args);
        ASSERT_TRUE(res.ok());
        EXPECT_TRUE(res.options.show_help);
    }

    // Minimal generate defaults: prefix cache defaults ON for generate.
    {
        const std::array<std::string_view, 4> args{"--file", "m.warp", "--tokens", "2,10,20"};
        const EvalCliParseResult res = parse_eval_cli_args(args);
        ASSERT_TRUE(res.ok()) << res.error;
        EXPECT_EQ(res.options.mode, EvalMode::Generate);
        EXPECT_EQ(res.options.repeat, 1);
        EXPECT_EQ(res.options.runtime.chunk_sizes, (std::vector<int>{512}));
        EXPECT_EQ(res.options.runtime.lm_head_micro_batch, 64);
        EXPECT_EQ(res.options.max_tokens, 128);
        EXPECT_EQ(res.options.runtime.max_context, 32768);
        EXPECT_EQ(res.options.runtime.device_index, 0);
        EXPECT_FALSE(res.options.runtime.tied_bf16_lm_head);
        EXPECT_TRUE(res.options.effective_prefix_cache());
        EXPECT_FALSE(res.options.runtime.no_cuda_graphs);
        EXPECT_DOUBLE_EQ(res.options.gates.max_nats, 0.05);
        EXPECT_DOUBLE_EQ(res.options.gates.near_tie_tol, 1e-3);
        EXPECT_EQ(res.options.answer_now_at, -1);
        EXPECT_TRUE(res.options.reasoning.enable_thinking);
    }

    // Scoring mode defaults: prefix cache defaults OFF unless --prefix-cache is passed.
    {
        const std::array<std::string_view, 6> args{"--file",   "m.warp",   "--mode",
                                                   "ppl-gate", "--tokens", "2,10,20"};
        const EvalCliParseResult res = parse_eval_cli_args(args);
        ASSERT_TRUE(res.ok()) << res.error;
        EXPECT_EQ(res.options.mode, EvalMode::PplGate);
        EXPECT_FALSE(res.options.effective_prefix_cache());
    }

    // Full flag exercise.
    {
        const auto args = std::to_array<std::string_view>({
            "--file",
            "model.warp",
            "--mode",
            "forced-score",
            "--golden",
            "/tmp/golden_dir",
            "--tokens",
            "2,4,6",
            "--tokens-json",
            "/tmp/toks.json",
            "--repeat",
            "3",
            "--chunk-sizes",
            "512,256",
            "--lm-head-micro-batch",
            "32",
            "--max-tokens",
            "64",
            "--max-context",
            "8192",
            "--device",
            "1",
            "--tied-bf16-lm-head",
            "--prefix-cache",
            "--no-cuda-graphs",
            "--max-nats",
            "0.04",
            "--max-ppl",
            "12.5",
            "--max-ppl-ratio",
            "1.02",
            "--near-tie-tol",
            "0.005",
            "--temperature",
            "0.7",
            "--top-k",
            "40",
            "--top-p",
            "0.95",
            "--min-p",
            "0.05",
            "--seed",
            "123456789",
            "--top-logprobs",
            "5",
            "--no-thinking",
            "--reasoning-effort",
            "high",
            "--reasoning-budget",
            "64",
            "--answer-room",
            "16",
            "--soft-stop",
            "8",
            "--thinking-loop-tokens",
            "24",
            "--answer-now-at",
            "4",
            "--prompt-opens-thought",
            "--json",
        });
        const EvalCliParseResult res = parse_eval_cli_args(args);
        ASSERT_TRUE(res.ok()) << res.error;
        const EvalCliOptions& o = res.options;
        EXPECT_EQ(o.warp_path, "model.warp");
        EXPECT_EQ(o.mode, EvalMode::ForcedScore);
        EXPECT_EQ(o.golden_dir, "/tmp/golden_dir");
        EXPECT_EQ(o.repeat, 3);
        EXPECT_EQ(o.runtime.chunk_sizes, (std::vector<int>{512, 256}));
        EXPECT_EQ(o.runtime.lm_head_micro_batch, 32);
        EXPECT_EQ(o.max_tokens, 64);
        EXPECT_EQ(o.runtime.max_context, 8192);
        EXPECT_EQ(o.runtime.device_index, 1);
        EXPECT_TRUE(o.runtime.tied_bf16_lm_head);
        EXPECT_TRUE(o.effective_prefix_cache());
        EXPECT_TRUE(o.runtime.no_cuda_graphs);
        EXPECT_DOUBLE_EQ(o.gates.max_nats, 0.04);
        ASSERT_TRUE(o.gates.max_ppl.has_value());
        EXPECT_DOUBLE_EQ(*o.gates.max_ppl, 12.5);
        ASSERT_TRUE(o.gates.max_ppl_ratio.has_value());
        EXPECT_DOUBLE_EQ(*o.gates.max_ppl_ratio, 1.02);
        EXPECT_DOUBLE_EQ(o.gates.near_tie_tol, 0.005);
        EXPECT_FLOAT_EQ(o.sampling.temperature, 0.7F);
        EXPECT_EQ(o.sampling.top_k, 40);
        EXPECT_FLOAT_EQ(o.sampling.top_p, 0.95F);
        EXPECT_FLOAT_EQ(o.sampling.min_p, 0.05F);
        EXPECT_EQ(o.sampling.seed, 123456789ULL);
        EXPECT_EQ(o.sampling.top_logprobs, 5U);
        EXPECT_FALSE(o.reasoning.enable_thinking);
        EXPECT_EQ(o.reasoning.reasoning_effort, sampling::ReasoningEffort::High);
        EXPECT_EQ(o.reasoning.reasoning_budget_tokens, 64);
        EXPECT_EQ(o.reasoning.answer_room, 16);
        EXPECT_EQ(o.reasoning.soft_stop_tokens, 8);
        EXPECT_EQ(o.reasoning.thinking_loop_tokens, 24);
        EXPECT_EQ(o.answer_now_at, 4);
        EXPECT_TRUE(o.reasoning.prompt_opens_thought);
        EXPECT_TRUE(o.json_output);

        const scheduler::SchedulerConfig scfg = make_scheduler_config(o);
        EXPECT_EQ(scfg.max_batch, 1);
        EXPECT_EQ(scfg.max_context_tokens, 8192);
        EXPECT_EQ(scfg.max_chunk_tokens, 512);
        EXPECT_EQ(scfg.eval_lm_head_micro_batch, 32);
        EXPECT_TRUE(scfg.enable_prefix_cache);
        EXPECT_FALSE(scfg.enable_cuda_graphs);
    }

    EXPECT_EQ(eval_mode_name(EvalMode::DistributionAgreement), "distribution-agreement");
    EXPECT_EQ(reasoning_effort_name(sampling::ReasoningEffort::Medium), "medium");
}

TEST(EvalCoreCliTest, RejectsInvalidFlagsMissingRequiredAndBadValues) {
    // Missing --file
    {
        const std::array<std::string_view, 2> args{"--tokens", "1,2"};
        EXPECT_FALSE(parse_eval_cli_args(args).ok());
    }
    // Missing token source
    {
        const std::array<std::string_view, 2> args{"--file", "m.warp"};
        EXPECT_FALSE(parse_eval_cli_args(args).ok());
    }
    // Unknown flag
    {
        const std::array<std::string_view, 5> args{"--file", "m.warp", "--tokens", "1,2",
                                                   "--bogus"};
        const EvalCliParseResult res = parse_eval_cli_args(args);
        EXPECT_FALSE(res.ok());
        EXPECT_TRUE(res.show_usage);
    }
    // Invalid mode
    {
        const std::array<std::string_view, 6> args{"--file", "m.warp", "--tokens",
                                                   "1,2",    "--mode", "bad-mode"};
        EXPECT_FALSE(parse_eval_cli_args(args).ok());
    }
    // Missing --golden for forced-score and distribution-agreement
    {
        const std::array<std::string_view, 6> args{"--file", "m.warp", "--tokens",
                                                   "1,2",    "--mode", "forced-score"};
        EXPECT_FALSE(parse_eval_cli_args(args).ok());
    }
    {
        const std::array<std::string_view, 6> args{"--file", "m.warp", "--tokens",
                                                   "1,2",    "--mode", "distribution-agreement"};
        EXPECT_FALSE(parse_eval_cli_args(args).ok());
    }
    // --max-ppl-ratio without --golden
    {
        const std::array<std::string_view, 8> args{"--file", "m.warp",   "--tokens",        "1,2",
                                                   "--mode", "ppl-gate", "--max-ppl-ratio", "1.05"};
        EXPECT_FALSE(parse_eval_cli_args(args).ok());
    }
    // Invalid numeric values
    {
        const std::array<std::string_view, 6> args{"--file", "m.warp",   "--tokens",
                                                   "1,2",    "--repeat", "0"};
        EXPECT_FALSE(parse_eval_cli_args(args).ok());
    }
    {
        const std::array<std::string_view, 6> args{"--file", "m.warp",        "--tokens",
                                                   "1,2",    "--chunk-sizes", "512,0"};
        EXPECT_FALSE(parse_eval_cli_args(args).ok());
    }
    {
        const std::array<std::string_view, 6> args{"--file", "m.warp",     "--tokens",
                                                   "1,2",    "--max-nats", "0"};
        EXPECT_FALSE(parse_eval_cli_args(args).ok());
    }
    {
        const std::array<std::string_view, 6> args{
            "--file", "m.warp", "--tokens", "1,2", "--reasoning-effort", "ultra"};
        EXPECT_FALSE(parse_eval_cli_args(args).ok());
    }
    {
        const std::array<std::string_view, 6> args{"--file", "m.warp",         "--tokens",
                                                   "1,2",    "--top-logprobs", "21"};
        EXPECT_FALSE(parse_eval_cli_args(args).ok());
    }
    {
        const std::array<std::string_view, 6> args{"--file", "m.warp",          "--tokens",
                                                   "1,2",    "--answer-now-at", "-1"};
        EXPECT_FALSE(parse_eval_cli_args(args).ok());
    }
}

TEST(EvalCoreTokenLoadTest, ParsesCsvJsonArrayObjectAndRespectsPriority) {
    // CSV parsing
    const auto csv_ok = parse_tokens_csv(" 2, 105 ,2364 ");
    ASSERT_TRUE(csv_ok.ok()) << csv_ok.error;
    EXPECT_EQ(*csv_ok.value, (std::vector<int32_t>{2, 105, 2364}));

    EXPECT_FALSE(parse_tokens_csv("").ok());
    EXPECT_FALSE(parse_tokens_csv("1,,2").ok());
    EXPECT_FALSE(parse_tokens_csv("1,-5").ok());
    EXPECT_FALSE(parse_tokens_csv("1,abc").ok());

    ScopedTempDir tmp;
    const auto arr_path = tmp.path / "arr.json";
    {
        std::ofstream out(arr_path);
        out << "[2, 7, 9]";
    }
    const auto arr_res = load_tokens_json(arr_path);
    ASSERT_TRUE(arr_res.ok()) << arr_res.error;
    EXPECT_EQ(*arr_res.value, (std::vector<int32_t>{2, 7, 9}));

    const auto obj_path = tmp.path / "obj.json";
    {
        std::ofstream out(obj_path);
        out << R"({"token_ids": [2, 11, 13, 17]})";
    }
    const auto obj_res = load_tokens_json(obj_path);
    ASSERT_TRUE(obj_res.ok()) << obj_res.error;
    EXPECT_EQ(*obj_res.value, (std::vector<int32_t>{2, 11, 13, 17}));

    const auto bad_path = tmp.path / "bad.json";
    {
        std::ofstream out(bad_path);
        out << R"({"token_ids": [2, true]})";
    }
    EXPECT_FALSE(load_tokens_json(bad_path).ok());
    EXPECT_FALSE(load_tokens_json(tmp.path / "missing.json").ok());

    const auto golden_dir = tmp.path / "golden";
    const std::array<int32_t, 3> golden_toks{2, 3, 4};
    write_synthetic_golden_package(
        golden_dir, {make_tensor<int32_t>("prompt_token_ids", "I32", {3ULL}, golden_toks)});

    // Priority: --tokens > --tokens-json > --golden
    EvalCliOptions opts{};
    opts.mode = EvalMode::PplGate;
    opts.golden_dir = golden_dir;
    EXPECT_EQ(*load_eval_tokens(opts).value, (std::vector<int32_t>{2, 3, 4}));

    opts.tokens_json_path = obj_path;
    EXPECT_EQ(*load_eval_tokens(opts).value, (std::vector<int32_t>{2, 11, 13, 17}));

    opts.tokens_csv = "5,6";
    EXPECT_EQ(*load_eval_tokens(opts).value, (std::vector<int32_t>{5, 6}));

    // Single token allowed in generate, rejected in scoring modes.
    EvalCliOptions single{};
    single.tokens_csv = "2";
    single.mode = EvalMode::Generate;
    EXPECT_TRUE(load_eval_tokens(single).ok());
    single.mode = EvalMode::PplGate;
    EXPECT_FALSE(load_eval_tokens(single).ok());
}

TEST(EvalCoreGenerateTest, GeneratesDecodesRepeatsAndHandlesAnswerNow) {
    const auto vocab_res = WarpVocabTable::parse_tokenizer_json(
        R"({"model":{"vocab":{"<bos>":2,"Hello":3,"\u2581world":4,"!":5,"<close>":6,"Done":7}}})");
    ASSERT_TRUE(vocab_res.ok()) << vocab_res.error;
    const WarpVocabTable& vocab = *vocab_res.value;

    // 1) --repeat 2 with --no-prefix-cache clears cache between passes and decodes vocab.
    {
        FakePipeAEngine eng;
        eng.scripted_events = {
            StepEvent{.token_id = 3, .logprob = -0.25F, .phase = sampling::ReasoningPhase::Answer},
            StepEvent{.token_id = 4, .logprob = -0.50F, .phase = sampling::ReasoningPhase::Answer},
            StepEvent{.token_id = 5,
                      .logprob = -0.10F,
                      .phase = sampling::ReasoningPhase::Answer,
                      .is_finished = true},
        };

        EvalCliOptions opts{};
        opts.mode = EvalMode::Generate;
        opts.tokens_csv = "2,3";
        opts.repeat = 2;
        opts.runtime.prefix_cache_override = false;

        const EvalRunSummary sum = run_eval(opts, eng, &vocab);
        EXPECT_TRUE(sum.passed) << sum.error;
        EXPECT_TRUE(sum.repeat_matched);
        EXPECT_EQ(sum.passes_executed, 2);
        EXPECT_EQ(eng.clear_cache_count, 1);
        EXPECT_EQ(sum.generated_tokens, (std::vector<int32_t>{3, 4, 5}));
        EXPECT_EQ(sum.decoded_text, "Hello world!");
        EXPECT_DOUBLE_EQ(sum.graph_hits_pct, 100.0);
        EXPECT_EQ(sum.vram_weights_bytes, eng.info.vram_weights_bytes);

        const std::string json = eval_summary_to_json(sum);
        EXPECT_NE(json.find("\"mode\": \"generate\""), std::string::npos);
        EXPECT_NE(json.find("\"passed\": true"), std::string::npos);
        EXPECT_NE(json.find("\"decoded_text\": \"Hello world!\""), std::string::npos);

        const std::string text = eval_summary_to_text(sum);
        EXPECT_NE(text.find("status=PASS"), std::string::npos);
        EXPECT_NE(text.find("Hello world!"), std::string::npos);
    }

    // 2) --answer-now-at 2 triggers deterministically after 2 emitted tokens even with silent
    //    prefill chunks beforehand.
    {
        FakePipeAEngine eng;
        eng.silent_prefill_steps = 2;
        eng.scripted_events = {
            StepEvent{.token_id = 3, .logprob = -0.2F, .phase = sampling::ReasoningPhase::Thought},
            StepEvent{.token_id = 4, .logprob = -0.3F, .phase = sampling::ReasoningPhase::Thought},
            StepEvent{.token_id = 5,
                      .logprob = -0.4F,
                      .phase = sampling::ReasoningPhase::Thought,
                      .is_finished = true},
        };
        eng.answer_now_override_events = {
            StepEvent{.token_id = 6,
                      .logprob = -0.05F,
                      .phase = sampling::ReasoningPhase::Forcing,
                      .is_forced = true},
            StepEvent{.token_id = 7,
                      .logprob = -0.15F,
                      .phase = sampling::ReasoningPhase::Answer,
                      .is_finished = true},
        };

        EvalCliOptions opts{};
        opts.mode = EvalMode::Generate;
        opts.tokens_csv = "2,3,4";
        opts.repeat = 1;
        opts.answer_now_at = 2;

        const EvalRunSummary sum = run_eval(opts, eng, &vocab);
        EXPECT_TRUE(sum.passed) << sum.error;
        EXPECT_TRUE(sum.answer_now_triggered);
        EXPECT_EQ(eng.answer_now_count, 1);
        EXPECT_EQ(eng.last_answer_now_req_id, 1ULL);
        EXPECT_EQ(eng.answer_now_emitted_so_far, 2U);
        EXPECT_EQ(sum.forced_token_count, 1U);
        EXPECT_EQ(sum.generated_tokens, (std::vector<int32_t>{3, 4, 6, 7}));
    }

    // 3) --answer-now-at 0 triggers before first token is emitted.
    {
        FakePipeAEngine eng;
        eng.scripted_events = {
            StepEvent{.token_id = 3, .logprob = -0.2F, .is_finished = true},
        };
        eng.answer_now_override_events = {
            StepEvent{.token_id = 6, .logprob = -0.1F, .is_finished = true, .is_forced = true},
        };
        EvalCliOptions opts{};
        opts.mode = EvalMode::Generate;
        opts.tokens_csv = "2,3";
        opts.answer_now_at = 0;

        const EvalRunSummary sum = run_eval(opts, eng, &vocab);
        EXPECT_TRUE(sum.passed) << sum.error;
        EXPECT_TRUE(sum.answer_now_triggered);
        EXPECT_EQ(eng.answer_now_count, 1);
        EXPECT_EQ(sum.generated_tokens, (std::vector<int32_t>{6}));
    }
}

TEST(EvalCoreGenerateTest, RedControlsRepeatMismatchAndNaNLogprob) {
    // 1-ULP logprob drift on pass 2 fails bit-exact check with exact index.
    {
        FakePipeAEngine eng;
        eng.gen_script_fn = [](int pass, const GenerationRequest&) {
            const float lp1 = (pass == 0) ? -0.5F : std::nextafter(-0.5F, 0.0F);
            return std::vector<StepEvent>{
                StepEvent{.token_id = 3, .logprob = -0.25F},
                StepEvent{.token_id = 4, .logprob = lp1, .is_finished = true},
            };
        };
        EvalCliOptions opts{};
        opts.mode = EvalMode::Generate;
        opts.tokens_csv = "2,3";
        opts.repeat = 2;

        const EvalRunSummary sum = run_eval(opts, eng);
        EXPECT_FALSE(sum.passed);
        EXPECT_FALSE(sum.repeat_matched);
        EXPECT_NE(sum.error.find("index 1"), std::string::npos) << sum.error;
    }

    // Token mismatch on pass 2 fails bit-exact check.
    {
        FakePipeAEngine eng;
        eng.gen_script_fn = [](int pass, const GenerationRequest&) {
            return std::vector<StepEvent>{
                StepEvent{.token_id = (pass == 0) ? 3 : 9, .logprob = -0.25F, .is_finished = true},
            };
        };
        EvalCliOptions opts{};
        opts.mode = EvalMode::Generate;
        opts.tokens_csv = "2,3";
        opts.repeat = 2;

        const EvalRunSummary sum = run_eval(opts, eng);
        EXPECT_FALSE(sum.passed);
        EXPECT_FALSE(sum.repeat_matched);
        EXPECT_NE(sum.error.find("index 0"), std::string::npos) << sum.error;
    }

    // NaN logprob fails strictly.
    {
        FakePipeAEngine eng;
        eng.scripted_events = {
            StepEvent{.token_id = 3,
                      .logprob = std::numeric_limits<float>::quiet_NaN(),
                      .is_finished = true},
        };
        EvalCliOptions opts{};
        opts.mode = EvalMode::Generate;
        opts.tokens_csv = "2,3";

        const EvalRunSummary sum = run_eval(opts, eng);
        EXPECT_FALSE(sum.passed);
        EXPECT_NE(sum.error.find("non-finite"), std::string::npos) << sum.error;
    }
}

TEST(EvalCorePplGateTest, PassesRepeatChunkSizesAndCatchesRedControls) {
    // 1) --repeat 2 with --chunk-sizes 512,256 bit-exact pass + FP64 PPL verification.
    {
        FakePipeAEngine eng;
        eng.score_fn = [](int, const ForcedScoreRequest&, ForcedScoreResult& out) {
            out.target_logprobs = {-0.5, -1.5, -1.0};
            out.argmax_ids = {3, 4, 5};
            return WARP_OK;
        };

        EvalCliOptions opts{};
        opts.mode = EvalMode::PplGate;
        opts.tokens_csv = "2,3,4,5";
        opts.repeat = 2;
        opts.runtime.chunk_sizes = {512, 256};
        opts.gates.max_ppl = 3.0;

        const EvalRunSummary sum = run_eval(opts, eng);
        EXPECT_TRUE(sum.passed) << sum.error;
        EXPECT_TRUE(sum.repeat_matched);
        EXPECT_EQ(sum.passes_executed, 2);
        EXPECT_EQ(eng.seen_chunk_sizes, (std::vector<int>{512, 256}));
        ASSERT_TRUE(sum.got_ppl.has_value());
        EXPECT_NEAR(*sum.got_ppl, std::exp(1.0), 1e-12);
    }

    // 2) 1-bit double mismatch on pass 2 fails strictly with exact index.
    {
        FakePipeAEngine eng;
        eng.score_fn = [](int pass, const ForcedScoreRequest&, ForcedScoreResult& out) {
            out.target_logprobs = {-0.5, (pass == 0) ? -1.5 : std::nextafter(-1.5, 0.0), -1.0};
            out.argmax_ids = {3, 4, 5};
            return WARP_OK;
        };
        EvalCliOptions opts{};
        opts.mode = EvalMode::PplGate;
        opts.tokens_csv = "2,3,4,5";
        opts.repeat = 2;

        const EvalRunSummary sum = run_eval(opts, eng);
        EXPECT_FALSE(sum.passed);
        EXPECT_FALSE(sum.repeat_matched);
        EXPECT_NE(sum.error.find("index 1"), std::string::npos) << sum.error;
    }

    // 3) argmax_ids mismatch on pass 2 fails strictly with exact index.
    {
        FakePipeAEngine eng;
        eng.score_fn = [](int pass, const ForcedScoreRequest&, ForcedScoreResult& out) {
            out.target_logprobs = {-0.5, -1.5, -1.0};
            out.argmax_ids = {3, 4, (pass == 0) ? 5 : 9};
            return WARP_OK;
        };
        EvalCliOptions opts{};
        opts.mode = EvalMode::PplGate;
        opts.tokens_csv = "2,3,4,5";
        opts.repeat = 2;

        const EvalRunSummary sum = run_eval(opts, eng);
        EXPECT_FALSE(sum.passed);
        EXPECT_FALSE(sum.repeat_matched);
        EXPECT_NE(sum.error.find("index 2"), std::string::npos) << sum.error;
    }

    // 4) NaN and Inf red controls.
    for (const double bad : std::array<double, 2>{std::numeric_limits<double>::quiet_NaN(),
                                                  -std::numeric_limits<double>::infinity()}) {
        FakePipeAEngine eng;
        eng.score_fn = [bad](int, const ForcedScoreRequest&, ForcedScoreResult& out) {
            out.target_logprobs = {-0.5, bad, -1.0};
            out.argmax_ids = {3, 4, 5};
            return WARP_OK;
        };
        EvalCliOptions opts{};
        opts.mode = EvalMode::PplGate;
        opts.tokens_csv = "2,3,4,5";

        const EvalRunSummary sum = run_eval(opts, eng);
        EXPECT_FALSE(sum.passed);
    }

    // 5) --max-ppl-ratio against golden ref_metrics: pass and failure red control.
    {
        ScopedTempDir tmp;
        const std::array<int32_t, 4> toks{2, 3, 4, 5};
        const std::array<float, 2> ref_metrics{1.0F, static_cast<float>(std::exp(1.0))};
        write_synthetic_golden_package(
            tmp.path, {make_tensor<int32_t>("prompt_token_ids", "I32", {4ULL}, toks),
                       make_tensor<float>("ref_metrics", "F32", {2ULL}, ref_metrics)});

        FakePipeAEngine eng;
        eng.score_fn = [](int, const ForcedScoreRequest&, ForcedScoreResult& out) {
            // mean NLL = 1.15 -> ppl = exp(1.15), ratio = exp(0.15) ~= 1.1618 > 1.05
            out.target_logprobs = {-1.15, -1.15, -1.15};
            out.argmax_ids = {3, 4, 5};
            return WARP_OK;
        };

        EvalCliOptions opts{};
        opts.mode = EvalMode::PplGate;
        opts.golden_dir = tmp.path;

        const EvalRunSummary fail_sum = run_eval(opts, eng);
        EXPECT_FALSE(fail_sum.passed);
        EXPECT_NE(fail_sum.error.find("max_ppl_ratio"), std::string::npos) << fail_sum.error;

        opts.gates.max_ppl_ratio = 1.20;
        const EvalRunSummary ok_sum = run_eval(opts, eng);
        EXPECT_TRUE(ok_sum.passed) << ok_sum.error;
        ASSERT_TRUE(ok_sum.ref_ppl.has_value());
        EXPECT_NEAR(*ok_sum.ref_ppl, std::exp(1.0), 1e-5);
    }
}

TEST(EvalCoreForcedScoreTest, PassesUnderGateAndCatchesDivergenceAndCorruption) {
    ScopedTempDir tmp;
    const std::array<int32_t, 6> toks{2, 3, 4, 5, 6, 7};
    const std::array<float, 5> ref_lp{-0.5F, -1.0F, -0.75F, -1.25F, -0.6F};
    write_synthetic_golden_package(
        tmp.path, {make_tensor<int32_t>("prompt_token_ids", "I32", {6ULL}, toks),
                   make_tensor<float>("ref_target_logprobs", "F32", {5ULL}, ref_lp)});

    // 1) Pass < 0.05 nats + --repeat 2 with --chunk-sizes 512,256 dispatch check.
    {
        FakePipeAEngine eng;
        eng.score_fn = [&](int, const ForcedScoreRequest&, ForcedScoreResult& out) {
            out.target_logprobs = {-0.51, -1.01, -0.76, -1.26, -0.61};
            out.argmax_ids = {3, 4, 5, 6, 7};
            return WARP_OK;
        };
        EvalCliOptions opts{};
        opts.mode = EvalMode::ForcedScore;
        opts.golden_dir = tmp.path;
        opts.repeat = 2;
        opts.runtime.chunk_sizes = {512, 256};
        opts.gates.max_nats = 0.05;

        const EvalRunSummary sum = run_eval(opts, eng);
        EXPECT_TRUE(sum.passed) << sum.error;
        EXPECT_TRUE(sum.repeat_matched);
        EXPECT_EQ(eng.seen_chunk_sizes, (std::vector<int>{512, 256}));
        ASSERT_TRUE(sum.forced_score.has_value());
        EXPECT_TRUE(sum.forced_score->passed);
        EXPECT_NEAR(sum.forced_score->abs_delta_nats.mean, 0.01, 1e-5);
        EXPECT_NE(eval_summary_to_json(sum).find("\"mean_abs_nats\""), std::string::npos);
        EXPECT_NE(eval_summary_to_text(sum).find("forced_score:"), std::string::npos);
    }

    // 2) Red control: mean delta >= 0.05 nats fails strictly.
    {
        FakePipeAEngine eng;
        eng.score_fn = [&](int, const ForcedScoreRequest&, ForcedScoreResult& out) {
            out.target_logprobs = {-0.56, -1.06, -0.81, -1.31, -0.66};
            out.argmax_ids = {3, 4, 5, 6, 7};
            return WARP_OK;
        };
        EvalCliOptions opts{};
        opts.mode = EvalMode::ForcedScore;
        opts.golden_dir = tmp.path;
        opts.gates.max_nats = 0.05;

        const EvalRunSummary sum = run_eval(opts, eng);
        EXPECT_FALSE(sum.passed);
        ASSERT_TRUE(sum.forced_score.has_value());
        EXPECT_FALSE(sum.forced_score->passed);
        EXPECT_GE(sum.forced_score->abs_delta_nats.mean, 0.05);
    }

    // 3) Red control: target length / shift corruption (5 tokens vs 5 ref_target_logprobs).
    {
        FakePipeAEngine eng;
        EvalCliOptions opts{};
        opts.mode = EvalMode::ForcedScore;
        opts.golden_dir = tmp.path;
        opts.tokens_csv = "2,3,4,5,6"; // 5 tokens -> expects 4 targets, golden has 5!

        const EvalRunSummary sum = run_eval(opts, eng);
        EXPECT_FALSE(sum.passed);
        EXPECT_NE(sum.error.find("does not match"), std::string::npos) << sum.error;
    }

    // 4) Red control: corrupted golden file (SHA-256 mismatch).
    {
        ScopedTempDir bad_dir;
        write_synthetic_golden_package(
            bad_dir.path, {make_tensor<int32_t>("prompt_token_ids", "I32", {6ULL}, toks),
                           make_tensor<float>("ref_target_logprobs", "F32", {5ULL}, ref_lp)});
        std::fstream f(bad_dir.path / "tensors.safetensors",
                       std::ios::in | std::ios::out | std::ios::binary);
        ASSERT_TRUE(f.is_open());
        f.seekg(-1, std::ios::end);
        char byte = 0;
        f.read(&byte, 1);
        byte ^= 0x01;
        f.seekp(-1, std::ios::end);
        f.write(&byte, 1);
        f.close();

        FakePipeAEngine eng;
        EvalCliOptions opts{};
        opts.mode = EvalMode::ForcedScore;
        opts.golden_dir = bad_dir.path;

        const EvalRunSummary sum = run_eval(opts, eng);
        EXPECT_FALSE(sum.passed);
        EXPECT_NE(sum.error.find("SHA-256"), std::string::npos) << sum.error;
    }
}

TEST(EvalCoreDistributionAgreementTest, SlicesTrailingRowsPassesAndCatchesKldFailure) {
    ScopedTempDir tmp;
    constexpr int32_t kVocab = 4;
    const std::array<int32_t, 6> toks{0, 1, 2, 3, 1, 2};
    // Golden stores trailing R = 3 rows of shape [3, 4].
    const std::array<float, 12> ref_logits{
        2.0F,  0.5F, -1.0F, 0.0F,  // row 3
        0.1F,  3.0F, 0.2F,  -0.5F, // row 4
        -0.4F, 0.0F, 2.5F,  1.0F,  // row 5
    };
    write_synthetic_golden_package(
        tmp.path, {make_tensor<int32_t>("prompt_token_ids", "I32", {6ULL}, toks),
                   make_tensor<float>("lm_head_logits", "F32", {3ULL, 4ULL}, ref_logits)});

    // 1) Pass: leading rows [0..2] differ wildly, trailing rows [3..5] match closely!
    {
        FakePipeAEngine eng;
        eng.info.vocab_size = kVocab;
        eng.score_fn = [&](int, const ForcedScoreRequest& req, ForcedScoreResult& out) {
            EXPECT_TRUE(req.capture_full_logits);
            out.target_logprobs = {-0.4, -0.5, -0.6, -0.3, -0.2};
            out.argmax_ids = {1, 2, 3, 1, 2};
            out.full_logits.assign(6U * static_cast<size_t>(kVocab), -25.0F);
            // Copy ref_logits into trailing 3 rows with tiny 0.01 perturbation.
            for (size_t i = 0U; i < ref_logits.size(); ++i) {
                out.full_logits[(3U * static_cast<size_t>(kVocab)) + i] = ref_logits[i] + 0.01F;
            }
            return WARP_OK;
        };

        EvalCliOptions opts{};
        opts.mode = EvalMode::DistributionAgreement;
        opts.golden_dir = tmp.path;
        opts.repeat = 2;
        opts.gates.max_nats = 0.05;

        const EvalRunSummary sum = run_eval(opts, eng);
        EXPECT_TRUE(sum.passed) << sum.error;
        EXPECT_TRUE(sum.repeat_matched);
        ASSERT_TRUE(sum.distribution.has_value());
        EXPECT_TRUE(sum.distribution->passed);
        EXPECT_EQ(sum.distribution->total_rows, 3ULL);
        EXPECT_EQ(sum.distribution->top1_matches, 3ULL);
        EXPECT_LT(sum.distribution->kld_nats.mean, 1e-6);
        EXPECT_NE(eval_summary_to_json(sum).find("\"mean_kld_nats\""), std::string::npos);
        EXPECT_NE(eval_summary_to_text(sum).find("distribution:"), std::string::npos);
    }

    // 2) Red control: corrupted trailing logits force KLD >= 0.05 -> passed == false.
    {
        FakePipeAEngine eng;
        eng.info.vocab_size = kVocab;
        eng.score_fn = [&](int, const ForcedScoreRequest&, ForcedScoreResult& out) {
            out.target_logprobs = {-0.4, -0.5, -0.6, -0.3, -0.2};
            out.argmax_ids = {1, 2, 3, 1, 2};
            out.full_logits.assign(6U * static_cast<size_t>(kVocab), 0.0F);
            // Invert row logits so KLD is large.
            for (size_t i = 0U; i < ref_logits.size(); ++i) {
                out.full_logits[(3U * static_cast<size_t>(kVocab)) + i] = -ref_logits[i];
            }
            return WARP_OK;
        };

        EvalCliOptions opts{};
        opts.mode = EvalMode::DistributionAgreement;
        opts.golden_dir = tmp.path;
        opts.gates.max_nats = 0.05;

        const EvalRunSummary sum = run_eval(opts, eng);
        EXPECT_FALSE(sum.passed);
        ASSERT_TRUE(sum.distribution.has_value());
        EXPECT_FALSE(sum.distribution->passed);
        EXPECT_GE(sum.distribution->kld_nats.mean, 0.05);
    }

    // 3) Red control: --repeat 2 full_logits 1-bit drift on pass 2 fails repeat check.
    {
        FakePipeAEngine eng;
        eng.info.vocab_size = kVocab;
        eng.score_fn = [&](int pass, const ForcedScoreRequest&, ForcedScoreResult& out) {
            out.target_logprobs = {-0.4, -0.5, -0.6, -0.3, -0.2};
            out.argmax_ids = {1, 2, 3, 1, 2};
            out.full_logits.assign(6U * static_cast<size_t>(kVocab), 0.0F);
            for (size_t i = 0U; i < ref_logits.size(); ++i) {
                out.full_logits[(3U * static_cast<size_t>(kVocab)) + i] = ref_logits[i];
            }
            if (pass == 1) {
                out.full_logits.back() = std::nextafter(out.full_logits.back(), 10.0F);
            }
            return WARP_OK;
        };

        EvalCliOptions opts{};
        opts.mode = EvalMode::DistributionAgreement;
        opts.golden_dir = tmp.path;
        opts.repeat = 2;

        const EvalRunSummary sum = run_eval(opts, eng);
        EXPECT_FALSE(sum.passed);
        EXPECT_FALSE(sum.repeat_matched);
        EXPECT_NE(sum.error.find("full_logits"), std::string::npos) << sum.error;
    }
}

TEST(EvalCoreRepeatAndJsonSafetyTest,
     RepeatClearsCacheEvenWithPrefixCacheAndJsonHandlesInvalidUtf8) {
    // 1) --repeat 3 clears cache before every pass > 0 even when prefix_cache_override == true
    //    (both Generate and ForcedScore modes).
    {
        FakePipeAEngine eng;
        eng.scripted_events = {
            StepEvent{.token_id = 3, .logprob = -0.25F, .is_finished = true},
        };
        EvalCliOptions opts{};
        opts.mode = EvalMode::Generate;
        opts.tokens_csv = "2,3";
        opts.repeat = 3;
        opts.runtime.prefix_cache_override = true;

        const EvalRunSummary sum = run_eval(opts, eng);
        EXPECT_TRUE(sum.passed) << sum.error;
        EXPECT_EQ(eng.clear_cache_count, 2);
    }
    {
        ScopedTempDir tmp;
        const std::array<int32_t, 4> toks{2, 3, 4, 5};
        const std::array<float, 3> ref_lp{-0.5F, -1.0F, -0.75F};
        write_synthetic_golden_package(
            tmp.path, {make_tensor<int32_t>("prompt_token_ids", "I32", {4ULL}, toks),
                       make_tensor<float>("ref_target_logprobs", "F32", {3ULL}, ref_lp)});

        FakePipeAEngine eng;
        eng.score_fn = [](int, const ForcedScoreRequest&, ForcedScoreResult& out) {
            out.target_logprobs = {-0.5, -1.0, -0.75};
            out.argmax_ids = {3, 4, 5};
            return WARP_OK;
        };
        EvalCliOptions opts{};
        opts.mode = EvalMode::ForcedScore;
        opts.golden_dir = tmp.path;
        opts.repeat = 3;
        opts.runtime.prefix_cache_override = true;

        const EvalRunSummary sum = run_eval(opts, eng);
        EXPECT_TRUE(sum.passed) << sum.error;
        EXPECT_EQ(eng.clear_cache_count, 2);
    }

    // 2) ppl-gate against golden ref_ppl clears cache before pass 0 when prefix cache is not
    //    explicitly enabled, and rejects a warm-cache hit when comparing against full ref_ppl.
    {
        ScopedTempDir tmp;
        const std::array<int32_t, 4> toks{2, 3, 4, 5};
        const std::array<float, 2> ref_metrics{1.0F, static_cast<float>(std::exp(1.0))};
        write_synthetic_golden_package(
            tmp.path, {make_tensor<int32_t>("prompt_token_ids", "I32", {4ULL}, toks),
                       make_tensor<float>("ref_metrics", "F32", {2ULL}, ref_metrics)});

        FakePipeAEngine eng;
        eng.score_fn = [](int, const ForcedScoreRequest&, ForcedScoreResult& out) {
            out.target_logprobs = {-1.0, -1.0, -1.0};
            out.argmax_ids = {3, 4, 5};
            return WARP_OK;
        };
        EvalCliOptions opts{};
        opts.mode = EvalMode::PplGate;
        opts.golden_dir = tmp.path;

        const EvalRunSummary ok_sum = run_eval(opts, eng);
        EXPECT_TRUE(ok_sum.passed) << ok_sum.error;
        EXPECT_EQ(eng.clear_cache_count, 1);

        // Warm prefix cache hit on ppl-gate with ref_ppl must fail cleanly.
        FakePipeAEngine warm_eng;
        warm_eng.score_fn = [](int, const ForcedScoreRequest&, ForcedScoreResult& out) {
            out.prefix_hit_tokens = 2ULL;
            out.target_logprobs = {-1.0};
            out.argmax_ids = {5};
            return WARP_OK;
        };
        opts.runtime.prefix_cache_override = true;
        const EvalRunSummary warm_sum = run_eval(opts, warm_eng);
        EXPECT_FALSE(warm_sum.passed);
        EXPECT_NE(warm_sum.error.find("prefix cache"), std::string::npos) << warm_sum.error;
    }

    // 3) Invalid UTF-8 bytes in decoded_text must serialize to valid JSON without throwing.
    {
        EvalRunSummary sum{};
        sum.mode = EvalMode::Generate;
        sum.passed = true;
        sum.decoded_text = std::string("ok\xFF\xFE\xC3!");

        const std::string json_out = eval_summary_to_json(sum);
        EXPECT_NE(json_out.find("\"decoded_text\""), std::string::npos);
        EXPECT_NE(json_out.find("\xEF\xBF\xBD"), std::string::npos);
    }
}

} // namespace
} // namespace warp::eval
