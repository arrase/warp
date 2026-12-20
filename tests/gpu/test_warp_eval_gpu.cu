#include "eval_core.hpp"
#include "gemma4_12b/gemma4_12b_engine.hpp"
#include "golden.hpp"
#include "warp/hash.hpp"
#include "warp/warp_format.hpp"
#include "warp/warp_vocab.hpp"

#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace warp::eval {
namespace {

using models::gemma4_12b::create_gemma4_12b_engine;
using models::gemma4_12b::Gemma4_12bOptions;
using scheduler::PipeAEngineFacade;

constexpr double kStrictNatsGate = 0.05;

struct ScopedTempDir {
    std::filesystem::path path;

    ScopedTempDir() {
        static std::atomic<uint64_t> counter{0ULL};
        const uint64_t id = counter.fetch_add(1ULL, std::memory_order_relaxed);
        path = std::filesystem::temp_directory_path() /
               ("warp_test_eval_gpu_" + std::to_string(::getpid()) + "_" + std::to_string(id));
        std::filesystem::create_directories(path);
    }

    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }

    ScopedTempDir(const ScopedTempDir&) = delete;
    ScopedTempDir& operator=(const ScopedTempDir&) = delete;
};

[[nodiscard]] std::filesystem::path source_root() {
    return std::filesystem::path(WARP_SOURCE_DIR);
}

[[nodiscard]] std::filesystem::path mxfp8_warp_path() {
    return source_root() / ".warp_golden" / "gemma4:12b-it-qat-mxfp8.warp";
}

[[nodiscard]] std::filesystem::path trace64_dir() {
    return source_root() / ".warp_golden" / "gemma4_12b_runner_trace_64";
}

[[nodiscard]] std::vector<int32_t> extend_tokens(const std::vector<int32_t>& base,
                                                 size_t target_len) {
    std::vector<int32_t> out = base;
    out.reserve(target_len);
    size_t idx = 1U;
    while (out.size() < target_len) {
        out.push_back(base[idx]);
        idx = (idx + 1U < base.size()) ? (idx + 1U) : 1U;
    }
    return out;
}

[[nodiscard]] std::string tokens_to_csv(std::span<const int32_t> ids) {
    std::string out;
    out.reserve(ids.size() * 7U);
    for (size_t i = 0U; i < ids.size(); ++i) {
        if (i > 0U) {
            out.push_back(',');
        }
        out += std::to_string(ids[i]);
    }
    return out;
}

[[nodiscard]] int32_t must_tok(const WarpVocabTable& vocab, std::string_view piece) {
    const auto id = vocab.find_token_id(piece);
    EXPECT_TRUE(id.has_value()) << "missing piece '" << piece << "'";
    return id.value_or(0);
}

[[nodiscard]] std::vector<int32_t> build_reasoning_prompt(const WarpVocabTable& vocab) {
    return {
        must_tok(vocab, "<bos>"),
        must_tok(vocab, "<|turn>"),
        must_tok(vocab, "system"),
        must_tok(vocab, "\n"),
        must_tok(vocab, "<|think|>"),
        must_tok(vocab, "\n"),
        must_tok(vocab, "<turn|>"),
        must_tok(vocab, "\n"),
        must_tok(vocab, "<|turn>"),
        must_tok(vocab, "user"),
        must_tok(vocab, "\n"),
        must_tok(vocab, "Solve"),
        must_tok(vocab, "\xE2\x96\x81"
                        "step"),
        must_tok(vocab, "\xE2\x96\x81"
                        "by"),
        must_tok(vocab, "\xE2\x96\x81"
                        "step"),
        must_tok(vocab, ":"),
        must_tok(vocab, "\xE2\x96\x81"
                        "what"),
        must_tok(vocab, "\xE2\x96\x81"
                        "is"),
        must_tok(vocab, "\xE2\x96\x81"),
        must_tok(vocab, "1"),
        must_tok(vocab, "3"),
        must_tok(vocab, "7"),
        must_tok(vocab, "\xE2\x96\x81"
                        "*"),
        must_tok(vocab, "\xE2\x96\x81"),
        must_tok(vocab, "2"),
        must_tok(vocab, "9"),
        must_tok(vocab, "\xE2\x96\x81"
                        "+"),
        must_tok(vocab, "\xE2\x96\x81"),
        must_tok(vocab, "4"),
        must_tok(vocab, "1"),
        must_tok(vocab, "8"),
        must_tok(vocab, "?"),
        must_tok(vocab, "<turn|>"),
        must_tok(vocab, "\n"),
        must_tok(vocab, "<|turn>"),
        must_tok(vocab, "model"),
        must_tok(vocab, "\n"),
        must_tok(vocab, "<|channel>"),
        must_tok(vocab, "thought"),
        must_tok(vocab, "\n"),
    };
}

void write_tampered_forced_score_package(const std::filesystem::path& dst_dir,
                                         std::span<const int32_t> prompt_ids,
                                         std::span<const float> ref_logprobs,
                                         float nll_shift_nats) {
    std::vector<float> tampered(ref_logprobs.begin(), ref_logprobs.end());
    for (float& lp : tampered) {
        // Shift NLL up by +nll_shift_nats (logprob -= nll_shift_nats) so all logprobs stay <= 0.
        lp -= nll_shift_nats;
    }

    const uint64_t tok_bytes = static_cast<uint64_t>(prompt_ids.size()) * sizeof(int32_t);
    const uint64_t lp_bytes = static_cast<uint64_t>(tampered.size()) * sizeof(float);
    const std::string sf_hdr = std::format(
        R"({{"prompt_token_ids":{{"dtype":"I32","shape":[{}],"data_offsets":[0,{}]}},"ref_target_logprobs":{{"dtype":"F32","shape":[{}],"data_offsets":[{},{}]}} }})",
        prompt_ids.size(), tok_bytes, tampered.size(), tok_bytes, tok_bytes + lp_bytes);

    const std::filesystem::path sf_path = dst_dir / "tensors.safetensors";
    {
        std::ofstream out(sf_path, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(out.is_open());
        const auto hdr_len = static_cast<uint64_t>(sf_hdr.size());
        out.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
        out.write(sf_hdr.data(), static_cast<std::streamsize>(sf_hdr.size()));
        out.write(reinterpret_cast<const char*>(prompt_ids.data()),
                  static_cast<std::streamsize>(tok_bytes));
        out.write(reinterpret_cast<const char*>(tampered.data()),
                  static_cast<std::streamsize>(lp_bytes));
    }

    const auto hash_res = sha256_file(sf_path);
    ASSERT_TRUE(hash_res.ok()) << hash_res.error;

    const std::string manifest = std::format(
        R"({{"schema_version":1,"repo_id":"warp/tamper-red-control","revision":"v1","files_sha256":{{"tensors.safetensors":"{}"}},"tensors":[{{"name":"prompt_token_ids","file":"tensors.safetensors","dtype":"I32","shape":[{}]}},{{"name":"ref_target_logprobs","file":"tensors.safetensors","dtype":"F32","shape":[{}]}}]}})",
        *hash_res.value, prompt_ids.size(), tampered.size());
    std::ofstream m_out(dst_dir / "manifest.json", std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(m_out.is_open());
    m_out << manifest;
}

TEST(WarpEvalGpuTest, EndToEndPplGateDistributionGenerateAndTamperRedControl) {
    ASSERT_TRUE(std::filesystem::exists(mxfp8_warp_path())) << "missing " << mxfp8_warp_path();
    ASSERT_TRUE(std::filesystem::exists(trace64_dir())) << "missing " << trace64_dir();

    auto wf_res = WarpFile::open(mxfp8_warp_path());
    ASSERT_TRUE(wf_res.ok()) << wf_res.error;
    auto vocab_res = WarpVocabTable::load_from_warp(*wf_res.value);
    ASSERT_TRUE(vocab_res.ok()) << vocab_res.error;
    const WarpVocabTable& vocab = *vocab_res.value;

    auto pkg_res = GoldenPackage::open(trace64_dir());
    ASSERT_TRUE(pkg_res.ok()) << pkg_res.error;
    const GoldenPackage& pkg = *pkg_res.value;

    auto prompt64_res = pkg.read_i32("prompt_token_ids");
    ASSERT_TRUE(prompt64_res.ok()) << prompt64_res.error;
    const std::vector<int32_t>& prompt64 = *prompt64_res.value;
    ASSERT_EQ(prompt64.size(), 64U);

    auto ref_lp_res = pkg.read_f32("ref_target_logprobs");
    ASSERT_TRUE(ref_lp_res.ok()) << ref_lp_res.error;

    const int32_t channel_close_tok = must_tok(vocab, "<channel|>");
    const std::vector<int32_t> reasoning_prompt = build_reasoning_prompt(vocab);
    const std::string reasoning_csv = tokens_to_csv(reasoning_prompt);

    // ------------------------------------------------------------------------
    // Part 1: MXFP8 lm_head engine (ppl-gate repeat-2, distribution-agreement,
    //         generate with --reasoning-budget 6 and --answer-now-at 4)
    // ------------------------------------------------------------------------
    {
        Gemma4_12bOptions m_opts{};
        m_opts.warp_path = mxfp8_warp_path();
        m_opts.force_tied_bf16_lm_head = false;
        m_opts.scheduler.max_batch = 1;
        m_opts.scheduler.max_context_tokens = 2048;
        m_opts.scheduler.max_chunk_tokens = 512;
        m_opts.scheduler.eval_lm_head_micro_batch = 16;
        m_opts.scheduler.enable_prefix_cache = false;
        m_opts.scheduler.enable_cuda_graphs = true;

        auto eng_res = create_gemma4_12b_engine(m_opts);
        ASSERT_TRUE(eng_res.ok()) << eng_res.error;
        std::unique_ptr<PipeAEngineFacade> engine = std::move(*eng_res.value);
        EXPECT_TRUE(engine->model_info().uses_mxfp8_lm_head);

        // 1a) ppl-gate --repeat 2 with --chunk-sizes 512,256 on 1024-token prompt -> bit-exact!
        const std::vector<int32_t> prompt1024 = extend_tokens(prompt64, 1024U);
        EvalCliOptions ppl_opts{};
        ppl_opts.warp_path = mxfp8_warp_path();
        ppl_opts.mode = EvalMode::PplGate;
        ppl_opts.tokens_csv = tokens_to_csv(prompt1024);
        ppl_opts.repeat = 2;
        ppl_opts.runtime.chunk_sizes = {512, 256};
        ppl_opts.runtime.lm_head_micro_batch = 16;
        ppl_opts.runtime.prefix_cache_override = false;

        const EvalRunSummary ppl_sum = run_eval(ppl_opts, *engine, &vocab);
        std::cout << "[MXFP8 ppl-gate 1024]\n" << eval_summary_to_text(ppl_sum);
        EXPECT_TRUE(ppl_sum.passed) << ppl_sum.error;
        EXPECT_TRUE(ppl_sum.repeat_matched);
        EXPECT_EQ(ppl_sum.passes_executed, 2);
        ASSERT_TRUE(ppl_sum.got_ppl.has_value());
        EXPECT_TRUE(std::isfinite(*ppl_sum.got_ppl));
        EXPECT_GT(*ppl_sum.got_ppl, 1.0);

        // 1b) distribution-agreement on trace64_dir() -> KLD < 0.05 nats (MXFP8)!
        EvalCliOptions dist_opts{};
        dist_opts.warp_path = mxfp8_warp_path();
        dist_opts.mode = EvalMode::DistributionAgreement;
        dist_opts.golden_dir = trace64_dir();
        dist_opts.repeat = 1;
        dist_opts.runtime.chunk_sizes = {512};
        dist_opts.runtime.lm_head_micro_batch = 16;
        dist_opts.gates.max_nats = kStrictNatsGate;
        dist_opts.runtime.prefix_cache_override = false;

        const EvalRunSummary dist_sum = run_eval(dist_opts, *engine, &vocab);
        std::cout << "[MXFP8 distribution-agreement]\n" << eval_summary_to_text(dist_sum);
        EXPECT_TRUE(dist_sum.passed) << dist_sum.error;
        ASSERT_TRUE(dist_sum.distribution.has_value());
        EXPECT_LT(dist_sum.distribution->kld_nats.mean, kStrictNatsGate);
        EXPECT_GE(dist_sum.distribution->top1_match_rate, 0.85);

        // 1c) generate with --reasoning-budget 6 confirming clean <channel|> closure + answer.
        EvalCliOptions budget_opts{};
        budget_opts.warp_path = mxfp8_warp_path();
        budget_opts.mode = EvalMode::Generate;
        budget_opts.tokens_csv = reasoning_csv;
        budget_opts.max_tokens = 32;
        budget_opts.sampling.temperature = 0.0F;
        budget_opts.reasoning.enable_thinking = true;
        budget_opts.reasoning.prompt_opens_thought = true;
        budget_opts.reasoning.reasoning_budget_tokens = 6;
        budget_opts.runtime.prefix_cache_override = false;

        const EvalRunSummary budget_sum = run_eval(budget_opts, *engine, &vocab);
        std::cout << "[MXFP8 generate budget=6]\n" << eval_summary_to_text(budget_sum);
        EXPECT_TRUE(budget_sum.passed) << budget_sum.error;
        EXPECT_GE(budget_sum.forced_token_count, 1U);
        const auto budget_close_it =
            std::ranges::find(budget_sum.generated_tokens, channel_close_tok);
        ASSERT_NE(budget_close_it, budget_sum.generated_tokens.end());
        const auto close_idx =
            static_cast<size_t>(budget_close_it - budget_sum.generated_tokens.begin());
        EXPECT_LT(close_idx + 1U, budget_sum.generated_tokens.size());
        bool saw_answer_after_budget_close = false;
        for (size_t i = close_idx + 1U; i < budget_sum.generated_phases.size(); ++i) {
            if (budget_sum.generated_phases[i] == sampling::ReasoningPhase::Answer) {
                saw_answer_after_budget_close = true;
                break;
            }
        }
        EXPECT_TRUE(saw_answer_after_budget_close);
        EXPECT_FALSE(budget_sum.decoded_text.empty());

        // 1d) generate with --answer-now-at 4 confirming clean <channel|> closure + answer.
        EvalCliOptions an_opts{};
        an_opts.warp_path = mxfp8_warp_path();
        an_opts.mode = EvalMode::Generate;
        an_opts.tokens_csv = reasoning_csv;
        an_opts.max_tokens = 32;
        an_opts.sampling.temperature = 0.0F;
        an_opts.reasoning.enable_thinking = true;
        an_opts.reasoning.prompt_opens_thought = true;
        an_opts.reasoning.reasoning_budget_tokens = 64;
        an_opts.answer_now_at = 4;
        an_opts.runtime.prefix_cache_override = false;

        const EvalRunSummary an_sum = run_eval(an_opts, *engine, &vocab);
        std::cout << "[MXFP8 generate answer-now@4]\n" << eval_summary_to_text(an_sum);
        EXPECT_TRUE(an_sum.passed) << an_sum.error;
        EXPECT_TRUE(an_sum.answer_now_triggered);
        EXPECT_GE(an_sum.forced_token_count, 1U);
        const auto an_close_it = std::ranges::find(an_sum.generated_tokens, channel_close_tok);
        ASSERT_NE(an_close_it, an_sum.generated_tokens.end());
        const auto an_close_idx =
            static_cast<size_t>(an_close_it - an_sum.generated_tokens.begin());
        EXPECT_GE(an_close_idx, 4U);
        bool saw_answer_after_an_close = false;
        for (size_t i = an_close_idx + 1U; i < an_sum.generated_phases.size(); ++i) {
            if (an_sum.generated_phases[i] == sampling::ReasoningPhase::Answer) {
                saw_answer_after_an_close = true;
                break;
            }
        }
        EXPECT_TRUE(saw_answer_after_an_close);
        EXPECT_FALSE(an_sum.decoded_text.empty());
    }

    // ------------------------------------------------------------------------
    // Part 2: Tied BF16 lm_head (--tied-bf16-lm-head on MXFP8 .warp):
    //         distribution-agreement (< 0.05 nats), forced-score (< 0.05 nats),
    //         and +0.10 nats negative tamper red control (passed == false)!
    // ------------------------------------------------------------------------
    {
        Gemma4_12bOptions bf_opts{};
        bf_opts.warp_path = mxfp8_warp_path();
        bf_opts.force_tied_bf16_lm_head = true;
        bf_opts.scheduler.max_batch = 1;
        bf_opts.scheduler.max_context_tokens = 2048;
        bf_opts.scheduler.max_chunk_tokens = 512;
        bf_opts.scheduler.eval_lm_head_micro_batch = 16;
        bf_opts.scheduler.enable_prefix_cache = false;
        bf_opts.scheduler.enable_cuda_graphs = false;

        auto eng_res = create_gemma4_12b_engine(bf_opts);
        ASSERT_TRUE(eng_res.ok()) << eng_res.error;
        std::unique_ptr<PipeAEngineFacade> engine = std::move(*eng_res.value);
        EXPECT_FALSE(engine->model_info().uses_mxfp8_lm_head);

        // 2a) Tied BF16 distribution-agreement on trace64_dir() -> KLD < 0.05 nats!
        EvalCliOptions dist_opts{};
        dist_opts.warp_path = mxfp8_warp_path();
        dist_opts.mode = EvalMode::DistributionAgreement;
        dist_opts.golden_dir = trace64_dir();
        dist_opts.runtime.chunk_sizes = {512};
        dist_opts.runtime.lm_head_micro_batch = 16;
        dist_opts.gates.max_nats = kStrictNatsGate;
        dist_opts.runtime.tied_bf16_lm_head = true;
        dist_opts.runtime.prefix_cache_override = false;

        const EvalRunSummary dist_sum = run_eval(dist_opts, *engine, &vocab);
        std::cout << "[TiedBF16 distribution-agreement]\n" << eval_summary_to_text(dist_sum);
        EXPECT_TRUE(dist_sum.passed) << dist_sum.error;
        ASSERT_TRUE(dist_sum.distribution.has_value());
        EXPECT_LT(dist_sum.distribution->kld_nats.mean, kStrictNatsGate);
        EXPECT_GE(dist_sum.distribution->top1_match_rate, 0.85);

        // 2b) Untampered forced-score baseline (W4A16 C=16) -> passes < 0.05 nats!
        EvalCliOptions fs_opts{};
        fs_opts.warp_path = mxfp8_warp_path();
        fs_opts.mode = EvalMode::ForcedScore;
        fs_opts.golden_dir = trace64_dir();
        fs_opts.runtime.chunk_sizes = {16};
        fs_opts.runtime.lm_head_micro_batch = 16;
        fs_opts.gates.max_nats = kStrictNatsGate;
        fs_opts.runtime.tied_bf16_lm_head = true;
        fs_opts.runtime.prefix_cache_override = false;

        const EvalRunSummary fs_ok = run_eval(fs_opts, *engine, &vocab);
        std::cout << "[TiedBF16 forced-score untampered]\n" << eval_summary_to_text(fs_ok);
        EXPECT_TRUE(fs_ok.passed) << fs_ok.error;
        ASSERT_TRUE(fs_ok.forced_score.has_value());
        EXPECT_LT(fs_ok.forced_score->abs_delta_nats.mean, kStrictNatsGate);

        // 2c) Negative tamper red control: shift ref_target_logprobs NLL by +0.10 nats ->
        //     must force passed == false (exit 1 path) on the strict 0.05 nats gate!
        ScopedTempDir tamper_dir;
        ASSERT_NO_FATAL_FAILURE(write_tampered_forced_score_package(tamper_dir.path, prompt64,
                                                                    *ref_lp_res.value, 0.10F));

        EvalCliOptions tamper_opts = fs_opts;
        tamper_opts.golden_dir = tamper_dir.path;

        const EvalRunSummary fs_tampered = run_eval(tamper_opts, *engine, &vocab);
        std::cout << "[TiedBF16 forced-score tampered +0.10 nats]\n"
                  << eval_summary_to_text(fs_tampered);
        EXPECT_FALSE(fs_tampered.passed);
        ASSERT_TRUE(fs_tampered.forced_score.has_value());
        EXPECT_FALSE(fs_tampered.forced_score->passed);
        EXPECT_GE(fs_tampered.forced_score->abs_delta_nats.mean, kStrictNatsGate);
        EXPECT_FALSE(fs_tampered.error.empty());
    }
}

} // namespace
} // namespace warp::eval
