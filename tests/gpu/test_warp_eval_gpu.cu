#include "eval_core.hpp"
#include "gemma4_12b/gemma4_12b_engine.hpp"
#include "gemma4_26b/gemma4_26b_runner.hpp"
#include "golden.hpp"
#include "warp.h"
#include "warp/core/pipeline_a_runtime.hpp"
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
using models::gemma4_26b::create_gemma4_26b_engine;
using models::gemma4_26b::Gemma4_26bOptions;
using scheduler::PipeAEngineFacade;

constexpr double kStrictNatsGate = 0.05;
constexpr const char* kEvalModelId = "eval_gpu_model";

struct WarpEngineDeleter {
    void operator()(warp_engine_t* engine) const noexcept { (void)warp_engine_destroy(engine); }
};
using UniqueWarpEngine = std::unique_ptr<warp_engine_t, WarpEngineDeleter>;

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

[[nodiscard]] std::filesystem::path gemma4_26b_warp_path() {
    return source_root() / ".warp_golden" / "gemma4:26b-a4b-it-qat.warp";
}

[[nodiscard]] std::filesystem::path gemma4_26b_trace64_dir() {
    return source_root() / ".warp_golden" / "gemma4_26b_runner_trace_64";
}

[[nodiscard]] std::filesystem::path gemma4_26b_eval1280_dir() {
    return source_root() / ".warp_golden" / "gemma4_26b_runner_eval_1280";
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

[[nodiscard]] std::vector<int32_t> build_prose_prompt(const WarpVocabTable& vocab) {
    return {
        must_tok(vocab, "<bos>"),
        must_tok(vocab, "<|turn>"),
        must_tok(vocab, "user"),
        must_tok(vocab, "\n"),
        must_tok(vocab, "Explain"),
        must_tok(vocab, "\xE2\x96\x81"
                        "why"),
        must_tok(vocab, "\xE2\x96\x81"
                        "the"),
        must_tok(vocab, "\xE2\x96\x81"
                        "sky"),
        must_tok(vocab, "\xE2\x96\x81"
                        "is"),
        must_tok(vocab, "\xE2\x96\x81"
                        "blue"),
        must_tok(vocab, "."),
        must_tok(vocab, "<turn|>"),
        must_tok(vocab, "\n"),
        must_tok(vocab, "<|turn>"),
        must_tok(vocab, "model"),
        must_tok(vocab, "\n"),
        must_tok(vocab, "<|channel>"),
        must_tok(vocab, "thought"),
        must_tok(vocab, "\n"),
        must_tok(vocab, "<channel|>"),
    };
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

[[nodiscard]] UniqueWarpEngine
create_c_abi_eval_engine(const warp_prober_result_t& prober,
                         const std::filesystem::path& model_path, bool tied_bf16_lm_head,
                         bool enable_cuda_graphs,
                         warp_speculative_mode_t speculative = WARP_SPECULATIVE_AUTO,
                         uint64_t moe_vram_budget_bytes = 0ULL) {
    warp_engine_options_t e_opts{};
    e_opts.struct_size = sizeof(warp_engine_options_t);
    e_opts.device_index = prober.device_index;
    e_opts.flags = WARP_ENGINE_FLAG_NONE;
    e_opts.preprobed_result = &prober;

    warp_engine_t* raw = nullptr;
    EXPECT_EQ(warp_engine_create(&e_opts, &raw), WARP_OK);
    UniqueWarpEngine engine(raw);
    if (engine == nullptr) {
        return engine;
    }

    const std::string path_str = model_path.string();
    warp_model_config_t cfg{};
    cfg.struct_size = sizeof(warp_model_config_t);
    cfg.flags = WARP_MODEL_FLAG_DISABLE_PREFIX_CACHE;
    if (!enable_cuda_graphs) {
        cfg.flags |= WARP_MODEL_FLAG_DISABLE_CUDA_GRAPHS;
    }
    if (tied_bf16_lm_head) {
        cfg.flags |= WARP_MODEL_FLAG_FORCE_TIED_BF16_LM_HEAD;
    }
    cfg.model_id = kEvalModelId;
    cfg.model_path = path_str.c_str();
    cfg.max_batch = 1U;
    cfg.max_context_tokens = 2048U;
    cfg.max_chunk_tokens = 512U;
    cfg.eval_lm_head_micro_batch = 16U;
    cfg.target_residency = static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE);
    cfg.speculative = static_cast<uint32_t>(speculative);
    cfg.moe_vram_budget_bytes = moe_vram_budget_bytes;
    EXPECT_EQ(warp_model_load(engine.get(), &cfg, nullptr), WARP_OK);
    return engine;
}

TEST(WarpEvalGpuTest, EndToEndCApiPplGateGenerateForcedScoreAndDistributionAgreement) {
    ASSERT_TRUE(std::filesystem::exists(mxfp8_warp_path())) << "missing " << mxfp8_warp_path();
    ASSERT_TRUE(std::filesystem::exists(trace64_dir())) << "missing " << trace64_dir();

    warp_prober_options_t p_opts{};
    p_opts.struct_size = sizeof(warp_prober_options_t);
    p_opts.device_index = 0;
    p_opts.flags = WARP_PROBER_FLAG_NONE;
    warp_prober_result_t prober{};
    prober.struct_size = sizeof(warp_prober_result_t);
    ASSERT_EQ(warp_prober_run(&p_opts, &prober), WARP_OK);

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
    // Part 1: MXFP8 lm_head over Public 17-Function C-ABI:
    //         ppl-gate (--repeat 2, --chunk-sizes 512,256), generate (--repeat 2,
    //         --reasoning-budget 6, and --answer-now-at 4)
    // ------------------------------------------------------------------------
    {
        UniqueWarpEngine engine = create_c_abi_eval_engine(prober, mxfp8_warp_path(),
                                                           /*tied_bf16_lm_head=*/false,
                                                           /*enable_cuda_graphs=*/true);
        ASSERT_NE(engine, nullptr);

        warp_model_info_t info{};
        info.struct_size = sizeof(warp_model_info_t);
        uint32_t model_count = 0U;
        ASSERT_EQ(warp_models_query(engine.get(), &info, 1U, &model_count), WARP_OK);
        ASSERT_EQ(model_count, 1U);
        EXPECT_EQ(info.uses_mxfp8_lm_head, 1U);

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

        const EvalRunSummary ppl_sum = run_eval_c_abi(ppl_opts, engine.get(), kEvalModelId, &vocab);
        std::cout << "[C-ABI MXFP8 ppl-gate 1024]\n" << eval_summary_to_text(ppl_sum);
        EXPECT_TRUE(ppl_sum.passed) << ppl_sum.error;
        EXPECT_TRUE(ppl_sum.repeat_matched);
        EXPECT_EQ(ppl_sum.passes_executed, 2);
        ASSERT_TRUE(ppl_sum.got_ppl.has_value());
        EXPECT_TRUE(std::isfinite(*ppl_sum.got_ppl));
        EXPECT_GT(*ppl_sum.got_ppl, 1.0);

        // 1b) generate --repeat 2 with --reasoning-budget 6 confirming bit-exact determinism +
        //     clean <channel|> closure + answer.
        EvalCliOptions budget_opts{};
        budget_opts.warp_path = mxfp8_warp_path();
        budget_opts.mode = EvalMode::Generate;
        budget_opts.tokens_csv = reasoning_csv;
        budget_opts.repeat = 2;
        budget_opts.max_tokens = 32;
        budget_opts.sampling.temperature = 0.0F;
        budget_opts.reasoning.enable_thinking = true;
        budget_opts.reasoning.prompt_opens_thought = true;
        budget_opts.reasoning.reasoning_budget_tokens = 6;
        budget_opts.runtime.prefix_cache_override = false;

        const EvalRunSummary budget_sum =
            run_eval_c_abi(budget_opts, engine.get(), kEvalModelId, &vocab);
        std::cout << "[C-ABI MXFP8 generate repeat=2 budget=6]\n"
                  << eval_summary_to_text(budget_sum);
        EXPECT_TRUE(budget_sum.passed) << budget_sum.error;
        EXPECT_TRUE(budget_sum.repeat_matched);
        EXPECT_EQ(budget_sum.passes_executed, 2);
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

        // 1c) generate with --answer-now-at 4 confirming async warp_answer_now closure + answer.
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

        const EvalRunSummary an_sum = run_eval_c_abi(an_opts, engine.get(), kEvalModelId, &vocab);
        std::cout << "[C-ABI MXFP8 generate answer-now@4]\n" << eval_summary_to_text(an_sum);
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

        warp_engine_metrics_t m{};
        m.struct_size = sizeof(warp_engine_metrics_t);
        ASSERT_EQ(warp_engine_metrics(engine.get(), &m), WARP_OK);
        EXPECT_EQ(m.staging_leases_live, 0ULL);
        EXPECT_EQ(m.output_slabs_live, 0ULL);
    }

    // ------------------------------------------------------------------------
    // Part 1d: MXFP8 distribution-agreement on scoped internal diagnostic seam
    // ------------------------------------------------------------------------
    {
        auto rt_res = core::PipelineARuntime::create(prober, prober.device_index);
        ASSERT_TRUE(rt_res.ok()) << rt_res.error;
        const std::unique_ptr<core::PipelineARuntime> runtime = std::move(*rt_res.value);

        Gemma4_12bOptions m_opts{};
        m_opts.warp_path = mxfp8_warp_path();
        m_opts.force_tied_bf16_lm_head = false;
        m_opts.runtime = runtime.get();
        m_opts.scheduler.max_batch = 1;
        m_opts.scheduler.max_context_tokens = 2048;
        m_opts.scheduler.max_chunk_tokens = 512;
        m_opts.scheduler.eval_lm_head_micro_batch = 16;
        m_opts.scheduler.enable_prefix_cache = false;
        m_opts.scheduler.enable_cuda_graphs = false;

        auto eng_res = create_gemma4_12b_engine(m_opts);
        ASSERT_TRUE(eng_res.ok()) << eng_res.error;
        std::unique_ptr<PipeAEngineFacade> engine = std::move(*eng_res.value);
        EXPECT_TRUE(engine->model_info().uses_mxfp8_lm_head);

        EvalCliOptions dist_opts{};
        dist_opts.warp_path = mxfp8_warp_path();
        dist_opts.mode = EvalMode::DistributionAgreement;
        dist_opts.golden_dir = trace64_dir();
        dist_opts.repeat = 1;
        dist_opts.runtime.chunk_sizes = {512};
        dist_opts.runtime.lm_head_micro_batch = 16;
        dist_opts.gates.max_nats = kStrictNatsGate;
        dist_opts.runtime.prefix_cache_override = false;

        const EvalRunSummary dist_sum = run_distribution_agreement(dist_opts, *engine);
        std::cout << "[MXFP8 distribution-agreement]\n" << eval_summary_to_text(dist_sum);
        EXPECT_TRUE(dist_sum.passed) << dist_sum.error;
        ASSERT_TRUE(dist_sum.distribution.has_value());
        EXPECT_LT(dist_sum.distribution->kld_nats.mean, kStrictNatsGate);
        EXPECT_GE(dist_sum.distribution->top1_match_rate, 0.85);
    }

    // ------------------------------------------------------------------------
    // Part 2a: Tied BF16 lm_head forced-score (< 0.05 nats, --repeat 2) +
    //          +0.10 nats negative tamper red control over Public C-ABI!
    // ------------------------------------------------------------------------
    {
        UniqueWarpEngine engine = create_c_abi_eval_engine(prober, mxfp8_warp_path(),
                                                           /*tied_bf16_lm_head=*/true,
                                                           /*enable_cuda_graphs=*/false);
        ASSERT_NE(engine, nullptr);

        warp_model_info_t info{};
        info.struct_size = sizeof(warp_model_info_t);
        uint32_t model_count = 0U;
        ASSERT_EQ(warp_models_query(engine.get(), &info, 1U, &model_count), WARP_OK);
        ASSERT_EQ(model_count, 1U);
        EXPECT_EQ(info.uses_mxfp8_lm_head, 0U);

        EvalCliOptions fs_opts{};
        fs_opts.warp_path = mxfp8_warp_path();
        fs_opts.mode = EvalMode::ForcedScore;
        fs_opts.golden_dir = trace64_dir();
        fs_opts.repeat = 2;
        fs_opts.runtime.chunk_sizes = {16};
        fs_opts.runtime.lm_head_micro_batch = 16;
        fs_opts.gates.max_nats = kStrictNatsGate;
        fs_opts.runtime.tied_bf16_lm_head = true;
        fs_opts.runtime.prefix_cache_override = false;

        const EvalRunSummary fs_ok = run_eval_c_abi(fs_opts, engine.get(), kEvalModelId, &vocab);
        std::cout << "[C-ABI TiedBF16 forced-score untampered repeat=2]\n"
                  << eval_summary_to_text(fs_ok);
        EXPECT_TRUE(fs_ok.passed) << fs_ok.error;
        EXPECT_TRUE(fs_ok.repeat_matched);
        EXPECT_EQ(fs_ok.passes_executed, 2);
        ASSERT_TRUE(fs_ok.forced_score.has_value());
        EXPECT_LT(fs_ok.forced_score->abs_delta_nats.mean, kStrictNatsGate);

        ScopedTempDir tamper_dir;
        ASSERT_NO_FATAL_FAILURE(write_tampered_forced_score_package(tamper_dir.path, prompt64,
                                                                    *ref_lp_res.value, 0.10F));

        EvalCliOptions tamper_opts = fs_opts;
        tamper_opts.repeat = 1;
        tamper_opts.golden_dir = tamper_dir.path;

        const EvalRunSummary fs_tampered =
            run_eval_c_abi(tamper_opts, engine.get(), kEvalModelId, &vocab);
        std::cout << "[C-ABI TiedBF16 forced-score tampered +0.10 nats]\n"
                  << eval_summary_to_text(fs_tampered);
        EXPECT_FALSE(fs_tampered.passed);
        ASSERT_TRUE(fs_tampered.forced_score.has_value());
        EXPECT_FALSE(fs_tampered.forced_score->passed);
        EXPECT_GE(fs_tampered.forced_score->abs_delta_nats.mean, kStrictNatsGate);
        EXPECT_FALSE(fs_tampered.error.empty());

        warp_engine_metrics_t m{};
        m.struct_size = sizeof(warp_engine_metrics_t);
        ASSERT_EQ(warp_engine_metrics(engine.get(), &m), WARP_OK);
        EXPECT_EQ(m.staging_leases_live, 0ULL);
        EXPECT_EQ(m.output_slabs_live, 0ULL);
    }

    // ------------------------------------------------------------------------
    // Part 2b: Tied BF16 distribution-agreement on scoped internal seam
    // ------------------------------------------------------------------------
    {
        auto rt_res = core::PipelineARuntime::create(prober, prober.device_index);
        ASSERT_TRUE(rt_res.ok()) << rt_res.error;
        const std::unique_ptr<core::PipelineARuntime> runtime = std::move(*rt_res.value);

        Gemma4_12bOptions bf_opts{};
        bf_opts.warp_path = mxfp8_warp_path();
        bf_opts.force_tied_bf16_lm_head = true;
        bf_opts.runtime = runtime.get();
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

        EvalCliOptions dist_opts{};
        dist_opts.warp_path = mxfp8_warp_path();
        dist_opts.mode = EvalMode::DistributionAgreement;
        dist_opts.golden_dir = trace64_dir();
        dist_opts.runtime.chunk_sizes = {512};
        dist_opts.runtime.lm_head_micro_batch = 16;
        dist_opts.gates.max_nats = kStrictNatsGate;
        dist_opts.runtime.tied_bf16_lm_head = true;
        dist_opts.runtime.prefix_cache_override = false;

        const EvalRunSummary dist_sum = run_distribution_agreement(dist_opts, *engine);
        std::cout << "[TiedBF16 distribution-agreement]\n" << eval_summary_to_text(dist_sum);
        EXPECT_TRUE(dist_sum.passed) << dist_sum.error;
        ASSERT_TRUE(dist_sum.distribution.has_value());
        EXPECT_LT(dist_sum.distribution->kld_nats.mean, kStrictNatsGate);
        EXPECT_GE(dist_sum.distribution->top1_match_rate, 0.85);
    }
}

TEST(WarpEvalGpuTest, Gemma4_26bHybridForcedScoreAndDistributionAgreement) {
    if (!std::filesystem::exists(gemma4_26b_warp_path()) ||
        !std::filesystem::exists(gemma4_26b_trace64_dir()) ||
        !std::filesystem::exists(gemma4_26b_eval1280_dir())) {
        GTEST_SKIP() << "missing 26B .warp or golden directories";
    }

    warp_prober_options_t p_opts{};
    p_opts.struct_size = sizeof(warp_prober_options_t);
    p_opts.device_index = 0;
    p_opts.flags = WARP_PROBER_FLAG_SKIP_BENCHMARKS;
    warp_prober_result_t prober{};
    prober.struct_size = sizeof(warp_prober_result_t);
    ASSERT_EQ(warp_prober_run(&p_opts, &prober), WARP_OK);

    auto wf_res = WarpFile::open(gemma4_26b_warp_path());
    ASSERT_TRUE(wf_res.ok()) << wf_res.error;
    auto vocab_res = WarpVocabTable::load_from_warp(*wf_res.value);
    ASSERT_TRUE(vocab_res.ok()) << vocab_res.error;
    const WarpVocabTable& vocab = *vocab_res.value;

    auto e1280_res = GoldenPackage::open(gemma4_26b_eval1280_dir());
    ASSERT_TRUE(e1280_res.ok()) << e1280_res.error;
    auto eval_toks_res = e1280_res.value->read_i32("prompt_token_ids");
    ASSERT_TRUE(eval_toks_res.ok()) << eval_toks_res.error;
    auto eval_ref_lp_res = e1280_res.value->read_f32("ref_target_logprobs");
    ASSERT_TRUE(eval_ref_lp_res.ok()) << eval_ref_lp_res.error;

    constexpr uint64_t kForcedBudget5GiB = 5ULL * 1024ULL * 1024ULL * 1024ULL;

    // 1) Public C-ABI forced-score on 26B HYBRID_ELASTIC (forced 5 GiB MoE budget):
    //    - 100% GPU prefill streaming (chunk=512, --repeat 2 bit-exact) vs HF BF16 eval_1280
    //    - HYBRID_ELASTIC decode (chunk=1, GPU+CPU ExpertPool) vs HF BF16 eval_1280
    //    - Cross-regime self-reference (chunk=1 vs ref_chunk=512) on natural prose
    //    - Tampered golden (+0.10 nats) negative red control
    {
        UniqueWarpEngine engine = create_c_abi_eval_engine(
            prober, gemma4_26b_warp_path(),
            /*tied_bf16_lm_head=*/false,
            /*enable_cuda_graphs=*/false, WARP_SPECULATIVE_DISABLED, kForcedBudget5GiB);
        ASSERT_NE(engine, nullptr);

        warp_model_info_t info{};
        info.struct_size = sizeof(warp_model_info_t);
        uint32_t model_count = 0U;
        ASSERT_EQ(warp_models_query(engine.get(), &info, 1U, &model_count), WARP_OK);
        ASSERT_EQ(model_count, 1U);
        EXPECT_GT(info.moe_total_experts, 0U);
        EXPECT_GT(info.moe_hot_experts, 0U);
        EXPECT_LT(info.moe_hot_experts, info.moe_total_experts);
        EXPECT_LE(info.vram_moe_bytes, kForcedBudget5GiB);

        // 1a) 100% GPU prefill streaming (chunk=512, repeat=2) vs HF BF16 eval_1280.
        EvalCliOptions gpu_fs_opts{};
        gpu_fs_opts.warp_path = gemma4_26b_warp_path();
        gpu_fs_opts.mode = EvalMode::ForcedScore;
        gpu_fs_opts.golden_dir = gemma4_26b_eval1280_dir();
        gpu_fs_opts.repeat = 2;
        gpu_fs_opts.runtime.chunk_sizes = {512};
        gpu_fs_opts.runtime.lm_head_micro_batch = 16;
        gpu_fs_opts.runtime.prefix_cache_override = false;
        gpu_fs_opts.runtime.speculative = WARP_SPECULATIVE_DISABLED;
        gpu_fs_opts.runtime.moe_vram_budget_bytes = kForcedBudget5GiB;
        gpu_fs_opts.gates.max_nats = kStrictNatsGate;

        const EvalRunSummary gpu_fs_sum =
            run_eval_c_abi(gpu_fs_opts, engine.get(), kEvalModelId, &vocab);
        std::cout << "[C-ABI 26B GPU512 forced-score eval_1280 repeat=2]\n"
                  << eval_summary_to_text(gpu_fs_sum);
        EXPECT_TRUE(gpu_fs_sum.passed) << gpu_fs_sum.error;
        EXPECT_TRUE(gpu_fs_sum.repeat_matched);
        EXPECT_EQ(gpu_fs_sum.passes_executed, 2);
        ASSERT_TRUE(gpu_fs_sum.forced_score.has_value());
        EXPECT_LT(gpu_fs_sum.forced_score->abs_delta_nats.mean, kStrictNatsGate);

        // 1b) HYBRID_ELASTIC decode (chunk=1, GPU+CPU ExpertPool) vs HF BF16 eval_1280.
        EvalCliOptions hyb_fs_opts = gpu_fs_opts;
        hyb_fs_opts.repeat = 1;
        hyb_fs_opts.runtime.chunk_sizes = {1};
        const EvalRunSummary hyb_fs_sum =
            run_eval_c_abi(hyb_fs_opts, engine.get(), kEvalModelId, &vocab);
        std::cout << "[C-ABI 26B HYBRID 5GiB chunk=1 forced-score eval_1280]\n"
                  << eval_summary_to_text(hyb_fs_sum);
        EXPECT_TRUE(hyb_fs_sum.passed) << hyb_fs_sum.error;
        ASSERT_TRUE(hyb_fs_sum.forced_score.has_value());
        EXPECT_LT(hyb_fs_sum.forced_score->abs_delta_nats.mean, kStrictNatsGate);
        EXPECT_GT(hyb_fs_sum.metrics.moe_cpu_time_us, 0ULL);
        EXPECT_GT(hyb_fs_sum.metrics.moe_gpu_time_us, 0ULL);

        // 1c) Cross-regime self-reference (--chunk-sizes 1 --ref-chunk-size 512) on natural prose.
        const std::vector<int32_t> base_prompt = build_prose_prompt(vocab);
        EvalCliOptions gen_opts{};
        gen_opts.warp_path = gemma4_26b_warp_path();
        gen_opts.mode = EvalMode::Generate;
        gen_opts.tokens_csv = tokens_to_csv(base_prompt);
        gen_opts.max_tokens = 128;
        gen_opts.sampling.temperature = 0.0F;
        gen_opts.reasoning.enable_thinking = false;
        gen_opts.runtime.prefix_cache_override = false;
        const EvalRunSummary gen_sum = run_eval_c_abi(gen_opts, engine.get(), kEvalModelId, &vocab);
        ASSERT_TRUE(gen_sum.passed) << gen_sum.error;
        ASSERT_GE(gen_sum.generated_tokens.size(), 64U);

        std::vector<int32_t> full_prose = base_prompt;
        full_prose.insert(full_prose.end(), gen_sum.generated_tokens.begin(),
                          gen_sum.generated_tokens.end());

        EvalCliOptions cross_opts{};
        cross_opts.warp_path = gemma4_26b_warp_path();
        cross_opts.mode = EvalMode::ForcedScore;
        cross_opts.tokens_csv = tokens_to_csv(full_prose);
        cross_opts.repeat = 1;
        cross_opts.runtime.chunk_sizes = {1};
        cross_opts.runtime.ref_chunk_size = 512;
        cross_opts.runtime.lm_head_micro_batch = 16;
        cross_opts.runtime.prefix_cache_override = false;
        cross_opts.gates.max_nats = kStrictNatsGate;
        const EvalRunSummary cross_sum =
            run_eval_c_abi(cross_opts, engine.get(), kEvalModelId, &vocab);
        std::cout << "[C-ABI 26B HYBRID 5GiB cross-regime chunk=1 vs ref=512]\n"
                  << eval_summary_to_text(cross_sum);
        EXPECT_TRUE(cross_sum.passed) << cross_sum.error;
        ASSERT_TRUE(cross_sum.forced_score.has_value());
        EXPECT_LT(cross_sum.forced_score->abs_delta_nats.mean, kStrictNatsGate);

        // 1d) Red control: tampered eval_1280 golden (+0.10 nats) must fail strictly.
        ScopedTempDir tamper_dir;
        ASSERT_NO_FATAL_FAILURE(write_tampered_forced_score_package(
            tamper_dir.path, *eval_toks_res.value, *eval_ref_lp_res.value, 0.10F));
        EvalCliOptions tamper_opts = gpu_fs_opts;
        tamper_opts.repeat = 1;
        tamper_opts.golden_dir = tamper_dir.path;
        const EvalRunSummary tamper_sum =
            run_eval_c_abi(tamper_opts, engine.get(), kEvalModelId, &vocab);
        EXPECT_FALSE(tamper_sum.passed);
        ASSERT_TRUE(tamper_sum.forced_score.has_value());
        EXPECT_GE(tamper_sum.forced_score->abs_delta_nats.mean, kStrictNatsGate);

        warp_engine_metrics_t m{};
        m.struct_size = sizeof(warp_engine_metrics_t);
        ASSERT_EQ(warp_engine_metrics(engine.get(), &m), WARP_OK);
        EXPECT_EQ(m.staging_leases_live, 0ULL);
        EXPECT_EQ(m.output_slabs_live, 0ULL);
    }

    // 2) Distribution agreement on 26B HYBRID_ELASTIC (5 GiB MoE budget) vs HF BF16 lm_head_logits.
    {
        auto rt_res = core::PipelineARuntime::create(prober, prober.device_index);
        ASSERT_TRUE(rt_res.ok()) << rt_res.error;
        const std::unique_ptr<core::PipelineARuntime> runtime = std::move(*rt_res.value);

        Gemma4_26bOptions m_opts{};
        m_opts.warp_path = gemma4_26b_warp_path();
        m_opts.force_tied_bf16_lm_head = false;
        m_opts.runtime = runtime.get();
        m_opts.scheduler.max_batch = 1;
        m_opts.scheduler.max_context_tokens = 2048;
        m_opts.scheduler.max_chunk_tokens = 512;
        m_opts.scheduler.eval_lm_head_micro_batch = 16;
        m_opts.scheduler.enable_prefix_cache = false;
        m_opts.scheduler.enable_cuda_graphs = false;
        m_opts.scheduler.speculative = WARP_SPECULATIVE_DISABLED;
        m_opts.scheduler.moe_vram_budget_bytes = kForcedBudget5GiB;

        auto eng_res = create_gemma4_26b_engine(m_opts);
        ASSERT_TRUE(eng_res.ok()) << eng_res.error;
        std::unique_ptr<PipeAEngineFacade> engine = std::move(*eng_res.value);

        EvalCliOptions dist_opts{};
        dist_opts.warp_path = gemma4_26b_warp_path();
        dist_opts.mode = EvalMode::DistributionAgreement;
        dist_opts.golden_dir = gemma4_26b_trace64_dir();
        dist_opts.runtime.chunk_sizes = {512};
        dist_opts.runtime.lm_head_micro_batch = 16;
        dist_opts.runtime.prefix_cache_override = false;
        dist_opts.gates.max_nats = kStrictNatsGate;

        const EvalRunSummary dist_sum = run_distribution_agreement(dist_opts, *engine);
        std::cout << "[26B HYBRID 5GiB distribution-agreement]\n" << eval_summary_to_text(dist_sum);
        EXPECT_TRUE(dist_sum.passed) << dist_sum.error;
        ASSERT_TRUE(dist_sum.distribution.has_value());
        EXPECT_LT(dist_sum.distribution->kld_nats.mean, kStrictNatsGate);
        EXPECT_GE(dist_sum.distribution->top1_match_rate, 0.85);
    }
}

} // namespace
} // namespace warp::eval
