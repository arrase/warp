#include "gemma4_12b/gemma4_12b_engine.hpp"
#include "golden.hpp"
#include "warp/core/pipeline_a_runtime.hpp"
#include "warp/warp_format.hpp"
#include "warp/warp_vocab.hpp"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace warp::models::gemma4_12b {
namespace {

using scheduler::EngineMetrics;
using scheduler::ForcedScoreRequest;
using scheduler::ForcedScoreResult;
using scheduler::GenerationRequest;
using scheduler::PipeAEngineFacade;
using scheduler::RunnerTraceHooks;
using scheduler::SchedulerConfig;
using scheduler::StepEvent;

constexpr int kHiddenSize = 3840;
constexpr int kVocabSize = 262144;
constexpr double kStrictNatsGate = 0.05;

[[nodiscard]] std::filesystem::path source_root() {
    return std::filesystem::path(WARP_SOURCE_DIR);
}

[[nodiscard]] std::filesystem::path mxfp8_warp_path() {
    return source_root() / ".warp_golden" / "gemma4:12b-it-qat-mxfp8.warp";
}

[[nodiscard]] std::filesystem::path bf16_warp_path() {
    return source_root() / ".warp_golden" / "gemma4:12b-it-qat.warp";
}

[[nodiscard]] std::filesystem::path trace64_dir() {
    return source_root() / ".warp_golden" / "gemma4_12b_runner_trace_64";
}

[[nodiscard]] std::vector<double> to_f64(const std::vector<float>& src) {
    std::vector<double> out(src.size());
    for (size_t i = 0U; i < src.size(); ++i) {
        out[i] = static_cast<double>(src[i]);
    }
    return out;
}

[[nodiscard]] std::vector<float> download_f32(const float* d_ptr, size_t count) {
    std::vector<float> host(count);
    EXPECT_EQ(cudaMemcpy(host.data(), d_ptr, count * sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);
    return host;
}

struct CapturedStageTraces {
    std::vector<float> embed_out;
    std::unordered_map<int, std::vector<float>> layer_outs;
};

[[nodiscard]] RunnerTraceHooks make_stage_hooks(CapturedStageTraces& dst) {
    RunnerTraceHooks hooks{};
    hooks.on_embed = [&dst](const float* d_res, int64_t rows) {
        auto v = download_f32(d_res, static_cast<size_t>(rows) * static_cast<size_t>(kHiddenSize));
        dst.embed_out.insert(dst.embed_out.end(), v.begin(), v.end());
    };
    hooks.on_layer_out = [&dst](int layer_idx, const float* d_res, int64_t rows) {
        if (layer_idx == 0 || layer_idx == 5 || layer_idx == 47) {
            auto v =
                download_f32(d_res, static_cast<size_t>(rows) * static_cast<size_t>(kHiddenSize));
            auto& out = dst.layer_outs[layer_idx];
            out.insert(out.end(), v.begin(), v.end());
        }
    };
    return hooks;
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

[[nodiscard]] int32_t must_tok(const WarpVocabTable& vocab, std::string_view piece) {
    const auto id = vocab.find_token_id(piece);
    EXPECT_TRUE(id.has_value()) << "missing piece '" << piece << "'";
    return id.value_or(0);
}

[[nodiscard]] std::vector<int32_t> build_simple_chat_prompt(const WarpVocabTable& vocab) {
    return {
        must_tok(vocab, "<bos>"),
        must_tok(vocab, "<|turn>"),
        must_tok(vocab, "user"),
        must_tok(vocab, "\n"),
        must_tok(vocab, "What"),
        must_tok(vocab, "\xE2\x96\x81"
                        "is"),
        must_tok(vocab, "\xE2\x96\x81"),
        must_tok(vocab, "2"),
        must_tok(vocab, "\xE2\x96\x81"
                        "+"),
        must_tok(vocab, "\xE2\x96\x81"),
        must_tok(vocab, "2"),
        must_tok(vocab, "?"),
        must_tok(vocab, "<turn|>"),
        must_tok(vocab, "\n"),
        must_tok(vocab, "<|turn>"),
        must_tok(vocab, "model"),
        must_tok(vocab, "\n"),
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

void expect_logprobs_bit_equal(const std::vector<double>& a, const std::vector<double>& b,
                               const char* ctx) {
    ASSERT_EQ(a.size(), b.size()) << ctx;
    for (size_t i = 0U; i < a.size(); ++i) {
        EXPECT_EQ(std::memcmp(&a[i], &b[i], sizeof(double)), 0)
            << ctx << " mismatch at idx=" << i << " a=" << a[i] << " b=" << b[i];
    }
}

[[nodiscard]] const warp_prober_result_t& cached_gpu_prober() {
    static const warp_prober_result_t kProber = [] {
        warp_prober_options_t p_opts{};
        p_opts.struct_size = sizeof(warp_prober_options_t);
        p_opts.device_index = 0;
        p_opts.flags = WARP_PROBER_FLAG_NONE;
        warp_prober_result_t res{};
        res.struct_size = sizeof(warp_prober_result_t);
        EXPECT_EQ(warp_prober_run(&p_opts, &res), WARP_OK);
        return res;
    }();
    return kProber;
}

[[nodiscard]] std::unique_ptr<core::PipelineARuntime> create_test_runtime() {
    auto rt_res = core::PipelineARuntime::create(cached_gpu_prober(), 0);
    EXPECT_TRUE(rt_res.ok()) << rt_res.error;
    return rt_res.ok() ? std::move(*rt_res.value) : nullptr;
}

void check_stage_traces_and_logits(core::PipelineARuntime& runtime, const GoldenPackage& pkg,
                                   const std::vector<int32_t>& prompt,
                                   const std::filesystem::path& warp_path, bool force_tied_bf16,
                                   int chunk_size, const char* label, double max_l47_rel_l2,
                                   bool enforce_strict_forced_score_on_prompt,
                                   ForcedScoreResult& out_res) {
    CapturedStageTraces traces;
    RunnerTraceHooks hooks = make_stage_hooks(traces);

    Gemma4_12bOptions opts{};
    opts.warp_path = warp_path;
    opts.force_tied_bf16_lm_head = force_tied_bf16;
    opts.scheduler.max_batch = 4;
    opts.scheduler.max_context_tokens = 4096;
    opts.scheduler.max_chunk_tokens = 512;
    opts.scheduler.eval_lm_head_micro_batch = 16;
    opts.scheduler.enable_prefix_cache = false;
    opts.scheduler.enable_cuda_graphs = false;
    opts.runtime = &runtime;

    auto eng_res = create_gemma4_12b_engine(opts, &hooks);
    ASSERT_TRUE(eng_res.ok()) << eng_res.error;
    std::unique_ptr<PipeAEngineFacade> engine = std::move(*eng_res.value);
    EXPECT_EQ(engine->model_info().uses_mxfp8_lm_head, !force_tied_bf16);

    ForcedScoreRequest freq{};
    freq.token_ids = prompt;
    freq.chunk_size = chunk_size;
    freq.lm_head_micro_batch = 16;
    freq.capture_full_logits = true;
    freq.use_prefix_cache = false;

    ASSERT_EQ(engine->score_forced(freq, out_res), WARP_OK);
    ASSERT_EQ(out_res.target_logprobs.size(), prompt.size() - 1U);
    ASSERT_EQ(out_res.argmax_ids.size(), prompt.size() - 1U);
    ASSERT_EQ(out_res.full_logits.size(), prompt.size() * static_cast<size_t>(kVocabSize));

    const std::array<uint64_t, 2U> act_shape{prompt.size(), static_cast<uint64_t>(kHiddenSize)};
    auto check_stage = [&](const char* name, const std::vector<float>& got_f32, double max_rel_l2,
                           double min_cos) {
        auto ref_res = pkg.read_f64(name);
        ASSERT_TRUE(ref_res.ok()) << name << ": " << ref_res.error;
        const std::vector<double> got_f64 = to_f64(got_f32);
        const CompareReport rep = compare_tensors(*ref_res.value, got_f64, act_shape,
                                                  Tolerances{.max_abs_err = 1.0e6,
                                                             .max_rel_l2_err = max_rel_l2,
                                                             .min_cosine_similarity = min_cos});
        std::cout << "[" << label << "] " << name << ": rel_l2=" << rep.metrics.rel_l2_err
                  << " cosine=" << rep.metrics.cosine_similarity
                  << " max_abs=" << rep.metrics.max_abs_err << "\n";
        EXPECT_TRUE(rep.passed) << name << ": " << rep.error;
    };

    ASSERT_NO_FATAL_FAILURE(check_stage("embed_out", traces.embed_out, 1.0e-5, 0.999999));
    ASSERT_NO_FATAL_FAILURE(check_stage("layers.0.out", traces.layer_outs.at(0), 0.015, 0.9998));
    ASSERT_NO_FATAL_FAILURE(check_stage("layers.5.out", traces.layer_outs.at(5), 0.025, 0.9995));
    ASSERT_NO_FATAL_FAILURE(
        check_stage("layers.47.out", traces.layer_outs.at(47), max_l47_rel_l2, 0.9990));

    auto ref_lp_res = pkg.read_f64("ref_target_logprobs");
    ASSERT_TRUE(ref_lp_res.ok()) << ref_lp_res.error;
    const ForcedScoreReport fs_rep =
        forced_score_agreement(*ref_lp_res.value, out_res.target_logprobs, kStrictNatsGate);

    auto ref_top1_res = pkg.read_i32("ref_top1_ids");
    ASSERT_TRUE(ref_top1_res.ok()) << ref_top1_res.error;
    size_t top1_matches = 0U;
    for (size_t i = 0U; i < ref_top1_res.value->size(); ++i) {
        if (out_res.argmax_ids[i] == (*ref_top1_res.value)[i]) {
            ++top1_matches;
        }
    }
    const double top1_rate =
        static_cast<double>(top1_matches) / static_cast<double>(ref_top1_res.value->size());

    auto ref_logits_res = pkg.read_f32("lm_head_logits");
    ASSERT_TRUE(ref_logits_res.ok()) << ref_logits_res.error;
    constexpr int64_t kLogitRows = 8LL;
    const size_t tail_off =
        (prompt.size() - static_cast<size_t>(kLogitRows)) * static_cast<size_t>(kVocabSize);
    const std::span<const float> got_tail_logits(out_res.full_logits.data() + tail_off,
                                                 static_cast<size_t>(kLogitRows) *
                                                     static_cast<size_t>(kVocabSize));
    const DistributionAgreementReport dist_rep = distribution_agreement(
        *ref_logits_res.value, got_tail_logits, kLogitRows, kVocabSize, kStrictNatsGate);

    const EngineMetrics m = engine->metrics();
    std::cout << "[" << label << "] forced_score: mean=" << fs_rep.abs_delta_nats.mean
              << " p95=" << fs_rep.abs_delta_nats.p95 << " p99=" << fs_rep.abs_delta_nats.p99
              << " max=" << fs_rep.abs_delta_nats.max
              << " signed_mean=" << fs_rep.mean_signed_delta_nats << " ref_ppl=" << fs_rep.ref_ppl
              << " got_ppl=" << fs_rep.got_ppl << " top1=" << top1_matches << "/"
              << ref_top1_res.value->size() << " (" << (top1_rate * 100.0) << "%)"
              << " tail8_kld_mean=" << dist_rep.kld_nats.mean
              << " tail8_kld_max=" << dist_rep.kld_nats.max
              << " tail8_top1=" << (dist_rep.top1_match_rate * 100.0) << "%"
              << " vram_weights_mib="
              << (static_cast<double>(m.vram_weights_bytes) / (1024.0 * 1024.0)) << "\n";

    EXPECT_TRUE(dist_rep.passed) << label << " tail8 KLD: " << dist_rep.error;
    EXPECT_GT(top1_rate, 0.95);
    if (enforce_strict_forced_score_on_prompt) {
        EXPECT_TRUE(fs_rep.passed) << label << ": " << fs_rep.error;
    }
}

TEST(Gemma4_12bRunnerGpuTest, StageTracesAndGoldenParityBf16AndMxfp8) {
    ASSERT_TRUE(std::filesystem::exists(bf16_warp_path())) << "missing " << bf16_warp_path();
    ASSERT_TRUE(std::filesystem::exists(mxfp8_warp_path())) << "missing " << mxfp8_warp_path();
    ASSERT_TRUE(std::filesystem::exists(trace64_dir())) << "missing " << trace64_dir();

    auto pkg_res = GoldenPackage::open(trace64_dir());
    ASSERT_TRUE(pkg_res.ok()) << pkg_res.error;
    const GoldenPackage& pkg = *pkg_res.value;
    auto tok_res = pkg.read_i32("prompt_token_ids");
    ASSERT_TRUE(tok_res.ok()) << tok_res.error;
    const std::vector<int32_t>& prompt64 = *tok_res.value;
    ASSERT_EQ(prompt64.size(), 64U);

    auto runtime = create_test_runtime();
    ASSERT_NE(runtime, nullptr);

    // 1) Tied BF16 W4A16 (C=16 & C=1 Decode): strict < 0.05 nats forced_score_agreement AND
    //    strict < 0.05 nats distribution_agreement against Google's BF16 golden oracle!
    ForcedScoreResult bf16_w4a16_c16{};
    ASSERT_NO_FATAL_FAILURE(check_stage_traces_and_logits(*runtime, pkg, prompt64, bf16_warp_path(),
                                                          true, 16, "TiedBF16_W4A16_C16", 0.015,
                                                          true, bf16_w4a16_c16));

    ForcedScoreResult bf16_w4a16_dec{};
    ASSERT_NO_FATAL_FAILURE(check_stage_traces_and_logits(*runtime, pkg, prompt64, bf16_warp_path(),
                                                          true, 1, "TiedBF16_W4A16_C1_Dec", 0.015,
                                                          true, bf16_w4a16_dec));

    const ForcedScoreReport c16_vs_dec = forced_score_agreement(
        bf16_w4a16_c16.target_logprobs, bf16_w4a16_dec.target_logprobs, kStrictNatsGate);
    std::cout << "[TiedBF16 W4A16 C=16 vs C=1 Decode] mean=" << c16_vs_dec.abs_delta_nats.mean
              << " p95=" << c16_vs_dec.abs_delta_nats.p95
              << " max=" << c16_vs_dec.abs_delta_nats.max << "\n";
    EXPECT_TRUE(c16_vs_dec.passed) << c16_vs_dec.error;

    // 2) Tied BF16 W4A8 (C=512) and MXFP8 W4A8 (C=512): strict < 0.05 nats KLD on golden tail8
    //    and strict < 0.05 nats KLD between full 64x262144 BF16 vs MXFP8 lm_head distributions.
    ForcedScoreResult bf16_w4a8{};
    ASSERT_NO_FATAL_FAILURE(check_stage_traces_and_logits(*runtime, pkg, prompt64, bf16_warp_path(),
                                                          true, 512, "TiedBF16_W4A8_C512", 0.035,
                                                          false, bf16_w4a8));

    ForcedScoreResult mxfp8_w4a8{};
    ASSERT_NO_FATAL_FAILURE(
        check_stage_traces_and_logits(*runtime, pkg, prompt64, mxfp8_warp_path(), false, 512,
                                      "MXFP8_W4A8_C512", 0.035, false, mxfp8_w4a8));

    const DistributionAgreementReport lm_head_dist = distribution_agreement(
        bf16_w4a8.full_logits, mxfp8_w4a8.full_logits, 64LL, kVocabSize, kStrictNatsGate);
    std::cout << "[LM_HEAD 64x262144 BF16 vs MXFP8] kld_mean=" << lm_head_dist.kld_nats.mean
              << " p95=" << lm_head_dist.kld_nats.p95 << " max=" << lm_head_dist.kld_nats.max
              << " top1=" << lm_head_dist.top1_matches << "/" << lm_head_dist.total_rows << "\n";
    EXPECT_TRUE(lm_head_dist.passed) << lm_head_dist.error;
    EXPECT_GT(lm_head_dist.top1_match_rate, 0.95);
}

TEST(Gemma4_12bRunnerGpuTest, NaturalProseStrictForcedScoreAgreementMxfp8AndCrossRegime) {
    ASSERT_TRUE(std::filesystem::exists(mxfp8_warp_path()));
    auto wf_res = WarpFile::open(mxfp8_warp_path());
    ASSERT_TRUE(wf_res.ok()) << wf_res.error;
    auto vocab_res = WarpVocabTable::load_from_warp(*wf_res.value);
    ASSERT_TRUE(vocab_res.ok()) << vocab_res.error;

    const std::vector<int32_t> prose_prompt = build_prose_prompt(*vocab_res.value);

    auto runtime = create_test_runtime();
    ASSERT_NE(runtime, nullptr);

    Gemma4_12bOptions opts{};
    opts.warp_path = mxfp8_warp_path();
    opts.scheduler.max_batch = 4;
    opts.scheduler.max_context_tokens = 2048;
    opts.scheduler.max_chunk_tokens = 512;
    opts.scheduler.enable_prefix_cache = false;
    opts.scheduler.enable_cuda_graphs = true;
    opts.runtime = runtime.get();

    // Generate 128 in-distribution prose tokens with MXFP8 engine, then score across both
    // MXFP8 vs Tied BF16 lm_head AND Prefill (W4A8 C=512) vs Decode (W4A16 C=1).
    std::vector<int32_t> nat_seq = prose_prompt;
    ForcedScoreResult mx_w4a8{};
    ForcedScoreResult mx_w4a16{};
    {
        auto eng_res = create_gemma4_12b_engine(opts);
        ASSERT_TRUE(eng_res.ok()) << eng_res.error;
        std::unique_ptr<PipeAEngineFacade> eng = std::move(*eng_res.value);

        GenerationRequest greq{};
        greq.request_id = 501ULL;
        greq.prompt_tokens = prose_prompt;
        greq.max_new_tokens = 128;
        greq.sampling.temperature = 0.0F;
        greq.reasoning.enable_thinking = false;
        ASSERT_EQ(eng->submit(greq), WARP_OK);
        ASSERT_EQ(eng->run_until_idle([&](const StepEvent& ev) { nat_seq.push_back(ev.token_id); }),
                  WARP_OK);
        ASSERT_GE(nat_seq.size(), prose_prompt.size() + 64U);

        ASSERT_EQ(
            eng->score_forced(ForcedScoreRequest{.token_ids = nat_seq, .chunk_size = 512}, mx_w4a8),
            WARP_OK);
        ASSERT_EQ(
            eng->score_forced(ForcedScoreRequest{.token_ids = nat_seq, .chunk_size = 1}, mx_w4a16),
            WARP_OK);
    }

    ForcedScoreResult bf_w4a8{};
    ForcedScoreResult bf_w4a16{};
    {
        Gemma4_12bOptions bf_opts = opts;
        bf_opts.force_tied_bf16_lm_head = true;
        auto eng_res = create_gemma4_12b_engine(bf_opts);
        ASSERT_TRUE(eng_res.ok()) << eng_res.error;
        std::unique_ptr<PipeAEngineFacade> eng = std::move(*eng_res.value);

        ASSERT_EQ(
            eng->score_forced(ForcedScoreRequest{.token_ids = nat_seq, .chunk_size = 512}, bf_w4a8),
            WARP_OK);
        ASSERT_EQ(
            eng->score_forced(ForcedScoreRequest{.token_ids = nat_seq, .chunk_size = 1}, bf_w4a16),
            WARP_OK);
    }

    const size_t body_lo = prose_prompt.size();
    const size_t body_len = bf_w4a16.target_logprobs.size() - body_lo;
    const std::span<const double> b16(bf_w4a16.target_logprobs.data() + body_lo, body_len);
    const std::span<const double> b8(bf_w4a8.target_logprobs.data() + body_lo, body_len);
    const std::span<const double> m16(mx_w4a16.target_logprobs.data() + body_lo, body_len);
    const std::span<const double> m8(mx_w4a8.target_logprobs.data() + body_lo, body_len);

    const ForcedScoreReport lm16_rep = forced_score_agreement(b16, m16, kStrictNatsGate);
    const ForcedScoreReport lm8_rep = forced_score_agreement(b8, m8, kStrictNatsGate);
    const ForcedScoreReport pre_dec_bf16 = forced_score_agreement(b16, b8, kStrictNatsGate);
    const ForcedScoreReport pre_dec_mxfp8 = forced_score_agreement(m16, m8, kStrictNatsGate);

    std::cout << "[NaturalProse len=" << body_len << " bf16_ppl=" << lm16_rep.ref_ppl
              << " mxfp8_ppl=" << lm16_rep.got_ppl << "]\n"
              << "  BF16-vs-MXFP8(W4A16): mean=" << lm16_rep.abs_delta_nats.mean
              << " p95=" << lm16_rep.abs_delta_nats.p95 << " max=" << lm16_rep.abs_delta_nats.max
              << "\n"
              << "  BF16-vs-MXFP8(W4A8):  mean=" << lm8_rep.abs_delta_nats.mean
              << " p95=" << lm8_rep.abs_delta_nats.p95 << " max=" << lm8_rep.abs_delta_nats.max
              << "\n"
              << "  W4A16-vs-W4A8(BF16):  mean=" << pre_dec_bf16.abs_delta_nats.mean
              << " p95=" << pre_dec_bf16.abs_delta_nats.p95
              << " max=" << pre_dec_bf16.abs_delta_nats.max << "\n"
              << "  W4A16-vs-W4A8(MXFP8): mean=" << pre_dec_mxfp8.abs_delta_nats.mean
              << " p95=" << pre_dec_mxfp8.abs_delta_nats.p95
              << " max=" << pre_dec_mxfp8.abs_delta_nats.max << "\n";

    EXPECT_TRUE(lm16_rep.passed) << lm16_rep.error;
    EXPECT_TRUE(lm8_rep.passed) << lm8_rep.error;
    EXPECT_TRUE(pre_dec_bf16.passed) << pre_dec_bf16.error;
    EXPECT_TRUE(pre_dec_mxfp8.passed) << pre_dec_mxfp8.error;
}

TEST(Gemma4_12bRunnerGpuTest, GenerationCudaGraphsReasoningAndPaddedBucket) {
    ASSERT_TRUE(std::filesystem::exists(mxfp8_warp_path()));
    auto wf_res = WarpFile::open(mxfp8_warp_path());
    ASSERT_TRUE(wf_res.ok()) << wf_res.error;
    auto vocab_res = WarpVocabTable::load_from_warp(*wf_res.value);
    ASSERT_TRUE(vocab_res.ok()) << vocab_res.error;
    const WarpVocabTable& vocab = *vocab_res.value;

    auto runtime = create_test_runtime();
    ASSERT_NE(runtime, nullptr);

    // 1) Engine with max_batch=8 so B_live=5 exercises bucket M=8 (3 padded dummy rows!).
    Gemma4_12bOptions opts{};
    opts.warp_path = mxfp8_warp_path();
    opts.scheduler.max_batch = 8;
    opts.scheduler.max_context_tokens = 2048;
    opts.scheduler.max_chunk_tokens = 512;
    opts.scheduler.enable_prefix_cache = true;
    opts.scheduler.enable_cuda_graphs = true;
    opts.runtime = runtime.get();

    auto eng_res = create_gemma4_12b_engine(opts);
    ASSERT_TRUE(eng_res.ok()) << eng_res.error;
    std::unique_ptr<PipeAEngineFacade> engine = std::move(*eng_res.value);

    const std::vector<int32_t> chat_prompt = build_simple_chat_prompt(vocab);
    const std::vector<int32_t> reasoning_prompt = build_reasoning_prompt(vocab);

    // 1a) Solo B=1 generation with CUDA Graphs active.
    std::vector<int32_t> solo_tokens;
    std::vector<float> solo_logprobs;
    {
        GenerationRequest req{};
        req.request_id = 101ULL;
        req.prompt_tokens = chat_prompt;
        req.max_new_tokens = 32;
        req.sampling.temperature = 0.0F;
        req.reasoning.enable_thinking = true;
        ASSERT_EQ(engine->submit(req), WARP_OK);
        ASSERT_EQ(engine->run_until_idle([&](const StepEvent& ev) {
            ASSERT_EQ(ev.request_id, 101ULL);
            EXPECT_TRUE(std::isfinite(ev.logprob));
            solo_tokens.push_back(ev.token_id);
            solo_logprobs.push_back(ev.logprob);
        }),
                  WARP_OK);
    }
    ASSERT_FALSE(solo_tokens.empty());
    const std::string solo_text = vocab.decode_tokens(solo_tokens);
    const EngineMetrics m1 = engine->metrics();
    const double hit_pct = (m1.decode_steps > 0ULL)
                               ? (100.0 * static_cast<double>(m1.graph_launches) /
                                  static_cast<double>(m1.decode_steps))
                               : 0.0;
    std::cout << "[Gen B=1] tokens=" << solo_tokens.size() << " decode_steps=" << m1.decode_steps
              << " graph_launches=" << m1.graph_launches << " graph_hits=" << hit_pct << "% text=\""
              << sanitize_log_text(solo_text) << "\"\n";
    EXPECT_GT(m1.graph_launches, 0ULL);
    EXPECT_GT(hit_pct, 99.0);

    // 1b) Batched B=2 and padded bucket B_live=5 -> bucket M=8 (3 dummy rows on PROT_READ
    //     Zero-Page). Verify request 200 matches solo B=1 bit-for-bit!
    std::unordered_map<uint64_t, std::vector<int32_t>> batch_tokens;
    std::unordered_map<uint64_t, std::vector<float>> batch_logprobs;
    for (uint64_t i = 0ULL; i < 5ULL; ++i) {
        GenerationRequest req{};
        req.request_id = 200ULL + i;
        req.prompt_tokens = (i == 0ULL) ? chat_prompt : reasoning_prompt;
        req.max_new_tokens = (i == 0ULL) ? 32 : 12;
        req.sampling.temperature = 0.0F;
        req.reasoning.enable_thinking = true;
        req.reasoning.prompt_opens_thought = (i != 0ULL);
        ASSERT_EQ(engine->submit(req), WARP_OK);
    }
    ASSERT_EQ(engine->run_until_idle([&](const StepEvent& ev) {
        EXPECT_TRUE(std::isfinite(ev.logprob));
        batch_tokens[ev.request_id].push_back(ev.token_id);
        batch_logprobs[ev.request_id].push_back(ev.logprob);
    }),
              WARP_OK);

    ASSERT_EQ(batch_tokens[200ULL], solo_tokens);
    ASSERT_EQ(batch_logprobs[200ULL].size(), solo_logprobs.size());
    for (size_t i = 0U; i < solo_logprobs.size(); ++i) {
        EXPECT_EQ(std::memcmp(&batch_logprobs[200ULL][i], &solo_logprobs[i], sizeof(float)), 0)
            << "B=5 padded-bucket logprob drift at token " << i;
    }

    // 1c) Reasoning budget enforcement + KV-sync on forced <channel|> (101).
    {
        GenerationRequest req{};
        req.request_id = 301ULL;
        req.prompt_tokens = reasoning_prompt;
        req.max_new_tokens = 32;
        req.sampling.temperature = 0.0F;
        req.reasoning.enable_thinking = true;
        req.reasoning.prompt_opens_thought = true;
        req.reasoning.reasoning_budget_tokens = 6;
        ASSERT_EQ(engine->submit(req), WARP_OK);

        bool saw_forced_close = false;
        bool saw_answer_after_close = false;
        std::vector<int32_t> budget_tokens;
        ASSERT_EQ(engine->run_until_idle([&](const StepEvent& ev) {
            budget_tokens.push_back(ev.token_id);
            if (ev.is_forced && ev.token_id == 101) {
                saw_forced_close = true;
            }
            if (saw_forced_close && !ev.is_forced && ev.phase == sampling::ReasoningPhase::Answer) {
                saw_answer_after_close = true;
            }
        }),
                  WARP_OK);
        EXPECT_TRUE(saw_forced_close);
        EXPECT_TRUE(saw_answer_after_close);
        std::cout << "[Budget=6] text=\"" << sanitize_log_text(vocab.decode_tokens(budget_tokens))
                  << "\"\n";
    }

    // 1d) Answer Now mid-thought interruption.
    {
        GenerationRequest req{};
        req.request_id = 302ULL;
        req.prompt_tokens = reasoning_prompt;
        req.max_new_tokens = 32;
        req.sampling.temperature = 0.0F;
        req.reasoning.enable_thinking = true;
        req.reasoning.prompt_opens_thought = true;
        req.reasoning.reasoning_budget_tokens = 64;
        ASSERT_EQ(engine->submit(req), WARP_OK);

        int emitted = 0;
        bool triggered_answer_now = false;
        bool saw_forced_close = false;
        bool saw_answer = false;
        std::vector<int32_t> an_tokens;
        while (true) {
            bool got_any = false;
            bool finished = false;
            ASSERT_EQ(engine->step([&](const StepEvent& ev) {
                got_any = true;
                ++emitted;
                an_tokens.push_back(ev.token_id);
                if (ev.is_forced && ev.token_id == 101) {
                    saw_forced_close = true;
                }
                if (saw_forced_close && !ev.is_forced &&
                    ev.phase == sampling::ReasoningPhase::Answer) {
                    saw_answer = true;
                }
                if (ev.is_finished) {
                    finished = true;
                }
            }),
                      WARP_OK);
            if (emitted == 4 && !triggered_answer_now && !finished) {
                ASSERT_EQ(engine->answer_now(302ULL), WARP_OK);
                triggered_answer_now = true;
            }
            if (finished || (!got_any && emitted > 0)) {
                break;
            }
        }
        EXPECT_TRUE(triggered_answer_now);
        EXPECT_TRUE(saw_forced_close);
        EXPECT_TRUE(saw_answer);
        std::cout << "[AnswerNow@4] text=\"" << sanitize_log_text(vocab.decode_tokens(an_tokens))
                  << "\"\n";
    }

    // Release first engine before spinning up the eager parity engine.
    engine.reset();

    // 2) Eager decode (enable_cuda_graphs = false) with locked Gate A-E production defaults
    //    must match CUDA Graph solo_tokens & solo_logprobs bit-for-bit!
    Gemma4_12bOptions opts2{};
    opts2.warp_path = mxfp8_warp_path();
    opts2.scheduler.max_batch = 4;
    opts2.scheduler.max_context_tokens = 2048;
    opts2.scheduler.max_chunk_tokens = 512;
    opts2.scheduler.enable_prefix_cache = true;
    opts2.scheduler.enable_cuda_graphs = false;
    opts2.runtime = runtime.get();

    auto eng2_res = create_gemma4_12b_engine(opts2);
    ASSERT_TRUE(eng2_res.ok()) << eng2_res.error;
    std::unique_ptr<PipeAEngineFacade> eng2 = std::move(*eng2_res.value);

    std::vector<int32_t> eager_tokens;
    std::vector<float> eager_logprobs;
    {
        GenerationRequest req{};
        req.request_id = 401ULL;
        req.prompt_tokens = chat_prompt;
        req.max_new_tokens = 32;
        req.sampling.temperature = 0.0F;
        req.reasoning.enable_thinking = true;
        ASSERT_EQ(eng2->submit(req), WARP_OK);
        ASSERT_EQ(eng2->run_until_idle([&](const StepEvent& ev) {
            eager_tokens.push_back(ev.token_id);
            eager_logprobs.push_back(ev.logprob);
        }),
                  WARP_OK);
    }
    EXPECT_EQ(eager_tokens, solo_tokens);
    ASSERT_EQ(eager_logprobs.size(), solo_logprobs.size());
    for (size_t i = 0U; i < solo_logprobs.size(); ++i) {
        EXPECT_EQ(std::memcmp(&eager_logprobs[i], &solo_logprobs[i], sizeof(float)), 0)
            << "Eager vs CUDA Graph decode drift at token " << i;
    }
    EXPECT_EQ(eng2->metrics().graph_launches, 0ULL);
    EXPECT_GT(eng2->metrics().eager_decode_launches, 0ULL);
}

TEST(Gemma4_12bRunnerGpuTest, DeterminismCrossChunkIsolationHybridPrefixCacheAndNegatives) {
    ASSERT_TRUE(std::filesystem::exists(mxfp8_warp_path()));
    ASSERT_TRUE(std::filesystem::exists(trace64_dir()));

    auto pkg_res = GoldenPackage::open(trace64_dir());
    ASSERT_TRUE(pkg_res.ok()) << pkg_res.error;
    auto tok_res = pkg_res.value->read_i32("prompt_token_ids");
    ASSERT_TRUE(tok_res.ok()) << tok_res.error;
    const std::vector<int32_t>& prompt64 = *tok_res.value;

    // Negative check: null PipelineARuntime must be rejected cleanly.
    {
        Gemma4_12bOptions null_rt_opts{};
        null_rt_opts.warp_path = mxfp8_warp_path();
        EXPECT_FALSE(create_gemma4_12b_engine(null_rt_opts).ok());
    }

    auto runtime = create_test_runtime();
    ASSERT_NE(runtime, nullptr);

    Gemma4_12bOptions opts{};
    opts.warp_path = mxfp8_warp_path();
    opts.scheduler.max_batch = 4;
    opts.scheduler.max_context_tokens = 4096;
    opts.scheduler.max_chunk_tokens = 512;
    opts.scheduler.eval_lm_head_micro_batch = 64;
    opts.scheduler.enable_prefix_cache = true;
    opts.scheduler.enable_cuda_graphs = true;
    opts.runtime = runtime.get();

    auto eng_res = create_gemma4_12b_engine(opts);
    ASSERT_TRUE(eng_res.ok()) << eng_res.error;
    std::unique_ptr<PipeAEngineFacade> engine = std::move(*eng_res.value);

    // 1) --repeat 2 bit-exact determinism.
    ForcedScoreResult r1{};
    ForcedScoreResult r2{};
    const ForcedScoreRequest req64{
        .token_ids = prompt64,
        .chunk_size = 512,
        .lm_head_micro_batch = 64,
        .capture_full_logits = false,
        .use_prefix_cache = false,
    };
    ASSERT_EQ(engine->score_forced(req64, r1), WARP_OK);
    ASSERT_EQ(engine->score_forced(req64, r2), WARP_OK);
    expect_logprobs_bit_equal(r1.target_logprobs, r2.target_logprobs, "repeat-2");
    EXPECT_EQ(r1.argmax_ids, r2.argmax_ids);

    // 2) Cross-chunk bit-exact invariance: C=512 vs C=256 vs C=128 on a 1024-token prompt.
    const std::vector<int32_t> prompt1024 = extend_tokens(prompt64, 1024U);
    ForcedScoreResult c512{};
    ForcedScoreResult c256{};
    ForcedScoreResult c128{};
    ASSERT_EQ(
        engine->score_forced(ForcedScoreRequest{.token_ids = prompt1024, .chunk_size = 512}, c512),
        WARP_OK);
    ASSERT_EQ(
        engine->score_forced(ForcedScoreRequest{.token_ids = prompt1024, .chunk_size = 256}, c256),
        WARP_OK);
    ASSERT_EQ(
        engine->score_forced(ForcedScoreRequest{.token_ids = prompt1024, .chunk_size = 128}, c128),
        WARP_OK);
    expect_logprobs_bit_equal(c512.target_logprobs, c256.target_logprobs, "C512-vs-C256");
    EXPECT_EQ(c512.argmax_ids, c256.argmax_ids);
    expect_logprobs_bit_equal(c512.target_logprobs, c128.target_logprobs, "C512-vs-C128");
    EXPECT_EQ(c512.argmax_ids, c128.argmax_ids);

    // 3) Cross-request isolation (A -> long B > 1024 -> A) with Prefix Cache OFF.
    const std::vector<int32_t> prompt_a = extend_tokens(prompt64, 192U);
    std::vector<int32_t> prompt_b = extend_tokens(prompt64, 1536U);
    prompt_b[1] = (prompt_b[1] == 1000) ? 1001 : 1000;

    ForcedScoreResult iso_a1{};
    ForcedScoreResult iso_b{};
    ForcedScoreResult iso_a2{};
    ASSERT_EQ(
        engine->score_forced(
            ForcedScoreRequest{.token_ids = prompt_a, .chunk_size = 512, .use_prefix_cache = false},
            iso_a1),
        WARP_OK);
    ASSERT_EQ(
        engine->score_forced(
            ForcedScoreRequest{.token_ids = prompt_b, .chunk_size = 512, .use_prefix_cache = false},
            iso_b),
        WARP_OK);
    ASSERT_EQ(
        engine->score_forced(
            ForcedScoreRequest{.token_ids = prompt_a, .chunk_size = 512, .use_prefix_cache = false},
            iso_a2),
        WARP_OK);
    expect_logprobs_bit_equal(iso_a1.target_logprobs, iso_a2.target_logprobs, "isolation-A-B-A");
    EXPECT_EQ(iso_a1.argmax_ids, iso_a2.argmax_ids);

    // 4) Hybrid Prefix Cache: A -> A hits cache, A -> B (1536 tok > W=1024) -> A matches A -> A
    //    bit-for-bit and agrees with cold A suffix within < 0.05 nats.
    ASSERT_EQ(engine->clear_cache(), WARP_OK);

    ForcedScoreResult pc_a_cold{};
    ForcedScoreResult pc_a_warm1{};
    ForcedScoreResult pc_b_long{};
    ForcedScoreResult pc_a_warm2{};
    ASSERT_EQ(
        engine->score_forced(
            ForcedScoreRequest{.token_ids = prompt_a, .chunk_size = 512, .use_prefix_cache = true},
            pc_a_cold),
        WARP_OK);
    EXPECT_EQ(pc_a_cold.prefix_hit_tokens, 0ULL);

    ASSERT_EQ(
        engine->score_forced(
            ForcedScoreRequest{.token_ids = prompt_a, .chunk_size = 512, .use_prefix_cache = true},
            pc_a_warm1),
        WARP_OK);
    EXPECT_EQ(pc_a_warm1.prefix_hit_tokens, 128ULL);

    ASSERT_EQ(
        engine->score_forced(
            ForcedScoreRequest{.token_ids = prompt_b, .chunk_size = 512, .use_prefix_cache = true},
            pc_b_long),
        WARP_OK);
    EXPECT_EQ(pc_b_long.prefix_hit_tokens, 0ULL);

    ASSERT_EQ(
        engine->score_forced(
            ForcedScoreRequest{.token_ids = prompt_a, .chunk_size = 512, .use_prefix_cache = true},
            pc_a_warm2),
        WARP_OK);
    EXPECT_EQ(pc_a_warm2.prefix_hit_tokens, 128ULL);

    expect_logprobs_bit_equal(pc_a_warm1.target_logprobs, pc_a_warm2.target_logprobs,
                              "prefix-cache-ABA-vs-AA");
    EXPECT_EQ(pc_a_warm1.argmax_ids, pc_a_warm2.argmax_ids);

    const std::span<const double> cold_suffix(pc_a_cold.target_logprobs.data() + 128U,
                                              pc_a_warm1.target_logprobs.size());
    const ForcedScoreReport pc_rep =
        forced_score_agreement(cold_suffix, pc_a_warm1.target_logprobs, kStrictNatsGate);
    std::cout << "[PrefixCache A->B->A] hit_tokens=" << pc_a_warm2.prefix_hit_tokens
              << " suffix_delta_mean=" << pc_rep.abs_delta_nats.mean
              << " max=" << pc_rep.abs_delta_nats.max << "\n";
    EXPECT_TRUE(pc_rep.passed) << pc_rep.error;

    // 5) Negative / red-control validation + clean KV reclamation.
    GenerationRequest bad_temp{};
    bad_temp.request_id = 900ULL;
    bad_temp.prompt_tokens = {2, 10};
    bad_temp.sampling.temperature = -0.5F;
    EXPECT_EQ(engine->submit(bad_temp), WARP_ERR_INVALID_ARG);

    GenerationRequest bad_tok{};
    bad_tok.request_id = 901ULL;
    bad_tok.prompt_tokens = {2, kVocabSize};
    EXPECT_EQ(engine->submit(bad_tok), WARP_ERR_INVALID_ARG);

    ForcedScoreResult bad_fs{};
    EXPECT_EQ(engine->score_forced(ForcedScoreRequest{.token_ids = {2}, .chunk_size = 512}, bad_fs),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(
        engine->score_forced(ForcedScoreRequest{.token_ids = {2, 10}, .chunk_size = 1024}, bad_fs),
        WARP_ERR_INVALID_ARG);
    EXPECT_EQ(engine->cancel(999999ULL), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(engine->answer_now(999999ULL), WARP_ERR_INVALID_ARG);

    ASSERT_EQ(engine->clear_cache(), WARP_OK);
    const EngineMetrics m_end = engine->metrics();
    EXPECT_EQ(m_end.kv_swa_live_blocks, 0ULL);
    EXPECT_EQ(m_end.kv_global_live_blocks, 0ULL);

    // Unloading the model must release 100% of persistent scratch, graphs budget, streams,
    // and weight/KV physical pages back to the shared PipelineARuntime.
    engine.reset();
    EXPECT_EQ(runtime->scratch_arena().persistent_used_bytes(), 0ULL);
    EXPECT_EQ(runtime->reservoir().in_use_pages(), runtime->scratch_arena().slab_pages());
    EXPECT_EQ(runtime->graphs_budget().reserved_bytes(), 0ULL);
    EXPECT_EQ(runtime->quiescer().registered_stream_count(), 1U);
}

} // namespace
} // namespace warp::models::gemma4_12b
