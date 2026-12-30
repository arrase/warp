#include "gemma4_26b/gemma4_26b_runner.hpp"
#include "golden.hpp"
#include "warp/core/pipeline_a_runtime.hpp"
#include "warp/scheduler/scheduler_pipe_a.hpp"
#include "warp/warp_format.hpp"
#include "warp/warp_vocab.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace warp::models::gemma4_26b {
namespace {

using scheduler::DecodeRunArgs;
using scheduler::EngineMetrics;
using scheduler::ForcedScoreRequest;
using scheduler::ForcedScoreResult;
using scheduler::GenerationRequest;
using scheduler::PipeAEngineFacade;
using scheduler::PrefillRunArgs;
using scheduler::RunnerTraceHooks;
using scheduler::SchedulerConfig;
using scheduler::SchedulerPipeA;
using scheduler::StepEvent;
using scheduler::TargetFrozenKvViews;

constexpr int kHiddenSize = 2816;
constexpr int kVocabSize = 262144;
constexpr int kNumLayers = 30;
constexpr int kNumExperts = 128;
constexpr int kTopK = 8;
constexpr double kStrictNatsGate = 0.05;
constexpr uint64_t kMiB = 1024ULL * 1024ULL;
constexpr size_t kMoePages70Pct = 4290U;
constexpr size_t kMoePages60Pct = 3677U;
constexpr size_t kMoePages40Pct = 2452U;
constexpr size_t kMinRetractablePages = 180U; // >= 360 MiB (>= 0.35 GiB)

[[nodiscard]] std::filesystem::path source_root() {
    return std::filesystem::path(WARP_SOURCE_DIR);
}

[[nodiscard]] std::filesystem::path gemma4_26b_warp_path() {
    return source_root() / ".warp_golden" / "gemma4:26b-a4b-it-qat.warp";
}

[[nodiscard]] std::filesystem::path trace64_dir() {
    return source_root() / ".warp_golden" / "gemma4_26b_runner_trace_64";
}

[[nodiscard]] std::filesystem::path eval1280_dir() {
    return source_root() / ".warp_golden" / "gemma4_26b_runner_eval_1280";
}

[[nodiscard]] int32_t must_tok(const WarpVocabTable& vocab, std::string_view piece) {
    const std::optional<int32_t> id = vocab.find_token_id(piece);
    EXPECT_TRUE(id.has_value()) << "missing vocab piece: " << piece;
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

[[nodiscard]] std::vector<double> to_f64(std::span<const float> src) {
    std::vector<double> out(src.size());
    for (size_t i = 0U; i < src.size(); ++i) {
        out[i] = static_cast<double>(src[i]);
    }
    return out;
}

[[nodiscard]] std::vector<double> bf16_bits_to_f64(std::span<const uint16_t> src) {
    std::vector<double> out(src.size());
    for (size_t i = 0U; i < src.size(); ++i) {
        out[i] = static_cast<double>(__bfloat162float(__ushort_as_bfloat16(src[i])));
    }
    return out;
}

template <typename T> [[nodiscard]] std::vector<T> download_device(const T* d_ptr, size_t count) {
    std::vector<T> host(count);
    EXPECT_EQ(cudaMemcpy(host.data(), d_ptr, count * sizeof(T), cudaMemcpyDeviceToHost),
              cudaSuccess);
    return host;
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

void expect_logprobs_bit_equal(const std::vector<double>& a, const std::vector<double>& b,
                               const char* ctx) {
    ASSERT_EQ(a.size(), b.size()) << ctx;
    for (size_t i = 0U; i < a.size(); ++i) {
        EXPECT_EQ(std::memcmp(&a[i], &b[i], sizeof(double)), 0)
            << ctx << " mismatch at idx=" << i << " a=" << a[i] << " b=" << b[i];
    }
}

[[nodiscard]] double compute_tail_logits_cosine(std::span<const float> ref_all,
                                                std::span<const float> got_all, size_t tail_rows) {
    const size_t n = tail_rows * static_cast<size_t>(kVocabSize);
    EXPECT_GE(ref_all.size(), n);
    EXPECT_GE(got_all.size(), n);
    const std::vector<double> ref_f64 = to_f64(ref_all.last(n));
    const std::vector<double> got_f64 = to_f64(got_all.last(n));
    const auto cos_res = cosine_similarity(ref_f64, got_f64);
    EXPECT_TRUE(cos_res.ok()) << cos_res.error;
    return cos_res.ok() ? *cos_res.value : -1.0;
}

[[nodiscard]] double compute_topk_overlap_rate(std::span<const int32_t> ref_ids,
                                               std::span<const int32_t> got_ids, size_t rows) {
    EXPECT_EQ(ref_ids.size(), rows * static_cast<size_t>(kTopK));
    EXPECT_EQ(got_ids.size(), rows * static_cast<size_t>(kTopK));
    size_t overlap = 0U;
    for (size_t r = 0U; r < rows; ++r) {
        const size_t base = r * static_cast<size_t>(kTopK);
        std::unordered_set<int32_t> ref_set(ref_ids.begin() + static_cast<ptrdiff_t>(base),
                                            ref_ids.begin() + static_cast<ptrdiff_t>(base + kTopK));
        for (int k = 0; k < kTopK; ++k) {
            if (ref_set.contains(got_ids[base + static_cast<size_t>(k)])) {
                ++overlap;
            }
        }
    }
    return static_cast<double>(overlap) / static_cast<double>(rows * static_cast<size_t>(kTopK));
}

struct BackendEnginePair {
    std::unique_ptr<PipeAEngineFacade> engine;
    Gemma4_26bBackend* backend = nullptr;
};

[[nodiscard]] BackendEnginePair create_test_engine(const Gemma4_26bOptions& opts,
                                                   const RunnerTraceHooks* hooks = nullptr) {
    auto backend_res = Gemma4_26bBackend::create(opts);
    EXPECT_TRUE(backend_res.ok()) << backend_res.error;
    if (!backend_res.ok()) {
        return {};
    }
    Gemma4_26bBackend* raw = backend_res.value->get();
    auto eng_res = SchedulerPipeA::create(std::move(*backend_res.value), opts.scheduler, hooks);
    EXPECT_TRUE(eng_res.ok()) << eng_res.error;
    if (!eng_res.ok()) {
        return {};
    }
    return BackendEnginePair{.engine = std::move(*eng_res.value), .backend = raw};
}

struct Captured26bTraces {
    std::vector<float> embed_out;
    std::array<std::vector<float>, kNumLayers> layer_outs;
    std::array<std::vector<float>, kNumLayers> router_logits;
    std::array<std::vector<int32_t>, kNumLayers> router_topk_indices;
    std::array<std::vector<float>, kNumLayers> router_topk_weights;
    std::vector<uint16_t> final_norm_bf16;
};

struct DeviceBufferGuard {
    void* ptr = nullptr;
    ~DeviceBufferGuard() noexcept {
        if (ptr != nullptr) {
            (void)cudaFree(ptr);
        }
    }
};

struct ScopedKvBlocks {
    KvArena* swa = nullptr;
    KvArena* global = nullptr;
    std::vector<uint32_t> swa_ids;
    std::vector<uint32_t> global_ids;

    ~ScopedKvBlocks() noexcept {
        if (swa != nullptr) {
            for (const uint32_t id : swa_ids) {
                (void)swa->release_block(id);
            }
            (void)swa->reclaim_empty_pages();
        }
        if (global != nullptr) {
            for (const uint32_t id : global_ids) {
                (void)global->release_block(id);
            }
            (void)global->reclaim_empty_pages();
        }
    }
};

TEST(Gemma4_26bRunnerGpuTest, StageTracesGoldenParityAndScratchBudget) {
    ASSERT_TRUE(std::filesystem::exists(gemma4_26b_warp_path()))
        << "missing " << gemma4_26b_warp_path();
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

    Captured26bTraces traces;
    RunnerTraceHooks runner_hooks{};
    runner_hooks.on_embed = [&traces](const float* d_res, int64_t rows) {
        auto v =
            download_device(d_res, static_cast<size_t>(rows) * static_cast<size_t>(kHiddenSize));
        traces.embed_out.insert(traces.embed_out.end(), v.begin(), v.end());
    };
    runner_hooks.on_layer_out = [&traces](int layer_idx, const float* d_res, int64_t rows) {
        ASSERT_GE(layer_idx, 0);
        ASSERT_LT(layer_idx, kNumLayers);
        auto v =
            download_device(d_res, static_cast<size_t>(rows) * static_cast<size_t>(kHiddenSize));
        auto& dst = traces.layer_outs[static_cast<size_t>(layer_idx)];
        dst.insert(dst.end(), v.begin(), v.end());
    };

    Gemma4_26bMoeTraceHooks moe_hooks{};
    moe_hooks.on_router = [&traces](int layer_idx, const float* d_logits, const int32_t* d_idx,
                                    const float* d_weights, int64_t rows) {
        ASSERT_GE(layer_idx, 0);
        ASSERT_LT(layer_idx, kNumLayers);
        const auto u_l = static_cast<size_t>(layer_idx);
        auto logits =
            download_device(d_logits, static_cast<size_t>(rows) * static_cast<size_t>(kNumExperts));
        auto idx = download_device(d_idx, static_cast<size_t>(rows) * static_cast<size_t>(kTopK));
        auto w = download_device(d_weights, static_cast<size_t>(rows) * static_cast<size_t>(kTopK));
        traces.router_logits[u_l].insert(traces.router_logits[u_l].end(), logits.begin(),
                                         logits.end());
        traces.router_topk_indices[u_l].insert(traces.router_topk_indices[u_l].end(), idx.begin(),
                                               idx.end());
        traces.router_topk_weights[u_l].insert(traces.router_topk_weights[u_l].end(), w.begin(),
                                               w.end());
    };
    moe_hooks.on_final_norm = [&traces](const uint16_t* d_norm, int64_t rows) {
        auto v =
            download_device(d_norm, static_cast<size_t>(rows) * static_cast<size_t>(kHiddenSize));
        traces.final_norm_bf16.insert(traces.final_norm_bf16.end(), v.begin(), v.end());
    };

    Gemma4_26bOptions opts{};
    opts.warp_path = gemma4_26b_warp_path();
    opts.runtime = runtime.get();
    opts.scheduler.max_batch = 4;
    opts.scheduler.max_context_tokens = 4096;
    opts.scheduler.max_chunk_tokens = 512;
    opts.scheduler.eval_lm_head_micro_batch = 64;
    opts.scheduler.enable_prefix_cache = false;
    opts.scheduler.enable_cuda_graphs = false;
    opts.scheduler.speculative = WARP_SPECULATIVE_DISABLED;
    opts.scheduler.moe_max_pages = kMoePages70Pct;
    opts.moe_trace_hooks = &moe_hooks;

    BackendEnginePair pair = create_test_engine(opts, &runner_hooks);
    ASSERT_NE(pair.engine, nullptr);
    ASSERT_NE(pair.backend, nullptr);

    // 1) Verify VA_Scratch stage aliasing budget & persistent metadata separation.
    const Gemma4_26bScratchBudget sb = scratch_budget(*pair.backend);
    std::cout << "[VA_Scratch] cap=" << (sb.transient_capacity_bytes / kMiB) << "MiB"
              << " slab0=" << (static_cast<double>(sb.slab0_bytes) / static_cast<double>(kMiB))
              << "MiB stg1_attn="
              << (static_cast<double>(sb.stage1_attn_end_bytes) / static_cast<double>(kMiB))
              << "MiB stg2a_ffn="
              << (static_cast<double>(sb.stage2a_ffn_end_bytes) / static_cast<double>(kMiB))
              << "MiB stg2b_moe="
              << (static_cast<double>(sb.stage2b_moe_end_bytes) / static_cast<double>(kMiB))
              << "MiB stg3_lm="
              << (static_cast<double>(sb.stage3_lm_head_end_bytes) / static_cast<double>(kMiB))
              << "MiB peak=" << (static_cast<double>(sb.peak_bytes) / static_cast<double>(kMiB))
              << "MiB margin="
              << (static_cast<double>(sb.remaining_margin_bytes) / static_cast<double>(kMiB))
              << "MiB stream_slots=" << sb.prefill_stream_batch_slots
              << " persistent_scratch=" << pair.backend->memory_stats().persistent_scratch_bytes
              << "B\n";

    EXPECT_GE(sb.transient_capacity_bytes, kVaScratchBytes - kDefaultPersistentScratchBytes);
    EXPECT_LE(sb.peak_bytes, sb.transient_capacity_bytes);
    EXPECT_GE(sb.remaining_margin_bytes, 16ULL * kMiB);
    EXPECT_GE(sb.prefill_stream_batch_slots, 16U);
    EXPECT_GT(pair.backend->memory_stats().persistent_scratch_bytes, 0ULL);
    EXPECT_LT(pair.backend->memory_stats().persistent_scratch_bytes, 4ULL * kMiB);

    // 2) Verify TargetFrozenKvViews for Phase 16 MTP drafter seam.
    const TargetFrozenKvViews tv = pair.backend->target_frozen_kv_views();
    EXPECT_NE(tv.d_embed_table, nullptr);
    EXPECT_FLOAT_EQ(tv.embed_scale, 53.0F);
    EXPECT_EQ(tv.vocab_size, kVocabSize);
    EXPECT_EQ(tv.hidden_size, kHiddenSize);
    EXPECT_EQ(tv.last_swa_group_idx, 24);
    EXPECT_EQ(tv.last_global_group_idx, 4);
    EXPECT_NE(tv.d_last_global_k_norm_w, nullptr);
    EXPECT_NE(tv.swa_rope_tab.lo, nullptr);
    EXPECT_NE(tv.global_rope_tab.lo, nullptr);

    // 3) Run 100% GPU prefill streaming (M = 64) over prompt64 and bisect against golden oracle.
    ForcedScoreRequest freq{};
    freq.token_ids = prompt64;
    freq.chunk_size = 64;
    freq.lm_head_micro_batch = 64;
    freq.capture_full_logits = true;
    freq.use_prefix_cache = false;

    ForcedScoreResult res{};
    ASSERT_EQ(pair.engine->score_forced(freq, res), WARP_OK);
    ASSERT_EQ(res.target_logprobs.size(), 63U);
    ASSERT_EQ(res.argmax_ids.size(), 63U);
    ASSERT_EQ(res.full_logits.size(), 64U * static_cast<size_t>(kVocabSize));

    const std::array<uint64_t, 2U> act_shape{64ULL, static_cast<uint64_t>(kHiddenSize)};
    const std::array<uint64_t, 2U> router_shape{64ULL, static_cast<uint64_t>(kNumExperts)};

    // 3a) Embedding check.
    {
        auto ref_res = pkg.read_f64("embed_out");
        ASSERT_TRUE(ref_res.ok()) << ref_res.error;
        const std::vector<double> got_f64 = to_f64(traces.embed_out);
        const CompareReport rep = compare_tensors(*ref_res.value, got_f64, act_shape,
                                                  Tolerances{.max_abs_err = 1.0e6,
                                                             .max_rel_l2_err = 1.0e-4,
                                                             .min_cosine_similarity = 0.99999});
        std::cout << "[Golden64] embed_out: rel_l2=" << rep.metrics.rel_l2_err
                  << " cos=" << rep.metrics.cosine_similarity << "\n";
        EXPECT_TRUE(rep.passed) << rep.error;
    }

    // 3b) All 30 layers: router logits/top-8 indices/weights + layer output activations.
    double min_router_cos = 1.0;
    double min_topk_overlap = 1.0;
    double min_layer_cos = 1.0;
    double max_layer_rel_l2 = 0.0;
    int worst_router_layer = -1;
    int worst_out_layer = -1;

    for (int l = 0; l < kNumLayers; ++l) {
        const auto u_l = static_cast<size_t>(l);
        const std::string rlog_name = std::format("layers.{}.router_logits", l);
        const std::string ridx_name = std::format("layers.{}.router_topk_indices", l);
        const std::string rw_name = std::format("layers.{}.router_topk_weights", l);
        const std::string out_name = std::format("layers.{}.out", l);

        auto ref_rlog = pkg.read_f64(rlog_name);
        ASSERT_TRUE(ref_rlog.ok()) << rlog_name << ": " << ref_rlog.error;
        const std::vector<double> got_rlog = to_f64(traces.router_logits[u_l]);
        const CompareReport rlog_rep = compare_tensors(*ref_rlog.value, got_rlog, router_shape,
                                                       Tolerances{.max_abs_err = 1.0e6,
                                                                  .max_rel_l2_err = 0.15,
                                                                  .min_cosine_similarity = 0.990});
        if (rlog_rep.metrics.cosine_similarity < min_router_cos) {
            min_router_cos = rlog_rep.metrics.cosine_similarity;
            worst_router_layer = l;
        }
        EXPECT_TRUE(rlog_rep.passed) << rlog_name << ": " << rlog_rep.error;

        auto ref_ridx = pkg.read_i32(ridx_name);
        ASSERT_TRUE(ref_ridx.ok()) << ridx_name << ": " << ref_ridx.error;
        const double overlap =
            compute_topk_overlap_rate(*ref_ridx.value, traces.router_topk_indices[u_l], 64U);
        min_topk_overlap = std::min(min_topk_overlap, overlap);
        EXPECT_GT(overlap, 0.85) << ridx_name << " overlap=" << overlap;

        auto ref_rw = pkg.read_f64(rw_name);
        ASSERT_TRUE(ref_rw.ok()) << rw_name << ": " << ref_rw.error;
        for (const float w : traces.router_topk_weights[u_l]) {
            EXPECT_TRUE(std::isfinite(w)) << rw_name;
        }

        auto ref_out = pkg.read_f64(out_name);
        ASSERT_TRUE(ref_out.ok()) << out_name << ": " << ref_out.error;
        const std::vector<double> got_out = to_f64(traces.layer_outs[u_l]);
        // W4A8 Q8_G32 activation quantization across 30L peaks at L27 (~0.093 even on unquantized
        // BF16 weights due to high-dynamic-range parallel FFN norms); enforce tight depth tiers.
        const double layer_rel_tol = (l == 0) ? 0.015 : ((l <= 5) ? 0.025 : 0.095);
        const double layer_cos_tol = (l == 0) ? 0.9998 : ((l <= 5) ? 0.9995 : 0.9950);
        const CompareReport out_rep =
            compare_tensors(*ref_out.value, got_out, act_shape,
                            Tolerances{.max_abs_err = 1.0e6,
                                       .max_rel_l2_err = layer_rel_tol,
                                       .min_cosine_similarity = layer_cos_tol});
        if (out_rep.metrics.cosine_similarity < min_layer_cos) {
            min_layer_cos = out_rep.metrics.cosine_similarity;
            worst_out_layer = l;
        }
        max_layer_rel_l2 = std::max(max_layer_rel_l2, out_rep.metrics.rel_l2_err);
        EXPECT_TRUE(out_rep.passed) << out_name << ": " << out_rep.error;

        if (l == 0 || l == 5 || l == 14 || l == 29) {
            std::cout << "[Golden64] L" << l
                      << ": router_cos=" << rlog_rep.metrics.cosine_similarity
                      << " top8_overlap=" << (overlap * 100.0) << "%"
                      << " out_rel_l2=" << out_rep.metrics.rel_l2_err
                      << " out_cos=" << out_rep.metrics.cosine_similarity << "\n";
        }
    }
    std::cout << "[Golden64 Summary 30L] min_router_cos=" << min_router_cos << " (L"
              << worst_router_layer << ") min_top8_overlap=" << (min_topk_overlap * 100.0) << "%"
              << " min_out_cos=" << min_layer_cos << " (L" << worst_out_layer
              << ") max_out_rel_l2=" << max_layer_rel_l2 << "\n";

    // 3c) Final RMSNorm check (final_norm.weight spans 0.65..588 [900x], amplifying W4A8 L29 L2).
    {
        auto ref_fn = pkg.read_f64("final_norm_out");
        ASSERT_TRUE(ref_fn.ok()) << ref_fn.error;
        const std::vector<double> got_fn = bf16_bits_to_f64(traces.final_norm_bf16);
        const CompareReport fn_rep = compare_tensors(*ref_fn.value, got_fn, act_shape,
                                                     Tolerances{.max_abs_err = 1.0e6,
                                                                .max_rel_l2_err = 0.12,
                                                                .min_cosine_similarity = 0.992});
        std::cout << "[Golden64] final_norm_out: rel_l2=" << fn_rep.metrics.rel_l2_err
                  << " cos=" << fn_rep.metrics.cosine_similarity << "\n";
        EXPECT_TRUE(fn_rep.passed) << fn_rep.error;
    }

    // 3d) lm_head tail-8 distribution & W4A16 C=16 top-1 check against golden64 oracle.
    auto ref_logits_res = pkg.read_f32("lm_head_logits");
    ASSERT_TRUE(ref_logits_res.ok()) << ref_logits_res.error;
    constexpr int64_t kLogitRows = 8LL;
    const size_t tail_off =
        (prompt64.size() - static_cast<size_t>(kLogitRows)) * static_cast<size_t>(kVocabSize);
    const std::span<const float> got_tail(res.full_logits.data() + tail_off,
                                          static_cast<size_t>(kLogitRows) *
                                              static_cast<size_t>(kVocabSize));
    const DistributionAgreementReport dist_rep = distribution_agreement(
        *ref_logits_res.value, got_tail, kLogitRows, kVocabSize, kStrictNatsGate);

    auto ref_lp_res = pkg.read_f64("ref_target_logprobs");
    ASSERT_TRUE(ref_lp_res.ok()) << ref_lp_res.error;
    const ForcedScoreReport fs_rep =
        forced_score_agreement(*ref_lp_res.value, res.target_logprobs, kStrictNatsGate);

    auto ref_top1_res = pkg.read_i32("ref_top1_ids");
    ASSERT_TRUE(ref_top1_res.ok()) << ref_top1_res.error;
    size_t top1_matches = 0U;
    for (size_t i = 0U; i < ref_top1_res.value->size(); ++i) {
        if (res.argmax_ids[i] == (*ref_top1_res.value)[i]) {
            ++top1_matches;
        }
    }
    const double top1_rate =
        static_cast<double>(top1_matches) / static_cast<double>(ref_top1_res.value->size());
    std::cout << "[Golden64 W4A8_C64] tail8_kld_mean=" << dist_rep.kld_nats.mean
              << " tail8_kld_max=" << dist_rep.kld_nats.max
              << " tail8_top1=" << (dist_rep.top1_match_rate * 100.0) << "%"
              << " forced_delta_mean=" << fs_rep.abs_delta_nats.mean
              << " p95=" << fs_rep.abs_delta_nats.p95 << " ref_ppl=" << fs_rep.ref_ppl
              << " got_ppl=" << fs_rep.got_ppl << " top1=" << top1_matches << "/"
              << ref_top1_res.value->size() << " (" << (top1_rate * 100.0) << "%)\n";
    EXPECT_TRUE(dist_rep.passed) << dist_rep.error;

    // W4A16 C=16 (Hybrid70 Ovl_E2) on prompt64: strict >95% top-1 and <0.05 nats tail-8 KLD.
    set_moe_trace_hooks(*pair.backend, nullptr);
    ForcedScoreRequest freq16 = freq;
    freq16.chunk_size = 16;
    ForcedScoreResult res16{};
    ASSERT_EQ(pair.engine->score_forced(freq16, res16), WARP_OK);
    const std::span<const float> got_tail16(res16.full_logits.data() + tail_off,
                                            static_cast<size_t>(kLogitRows) *
                                                static_cast<size_t>(kVocabSize));
    const DistributionAgreementReport dist16_rep = distribution_agreement(
        *ref_logits_res.value, got_tail16, kLogitRows, kVocabSize, kStrictNatsGate);
    size_t top1_16 = 0U;
    for (size_t i = 0U; i < ref_top1_res.value->size(); ++i) {
        if (res16.argmax_ids[i] == (*ref_top1_res.value)[i]) {
            ++top1_16;
        }
    }
    const double top1_16_rate =
        static_cast<double>(top1_16) / static_cast<double>(ref_top1_res.value->size());
    std::cout << "[Golden64 W4A16_C16] tail8_kld_mean=" << dist16_rep.kld_nats.mean
              << " tail8_top1=" << (dist16_rep.top1_match_rate * 100.0) << "% top1=" << top1_16
              << "/" << ref_top1_res.value->size() << " (" << (top1_16_rate * 100.0) << "%)\n";
    EXPECT_TRUE(dist16_rep.passed) << dist16_rep.error;
    EXPECT_GT(top1_16_rate, 0.95);

    // 3e) Strict < 0.05 nats forced_score_agreement against independent 1280-token HF BF16 oracle.
    ASSERT_TRUE(std::filesystem::exists(eval1280_dir())) << "missing " << eval1280_dir();
    auto e1280_res = GoldenPackage::open(eval1280_dir());
    ASSERT_TRUE(e1280_res.ok()) << e1280_res.error;
    auto e_toks_res = e1280_res.value->read_i32("prompt_token_ids");
    auto e_ref_lp_res = e1280_res.value->read_f64("ref_target_logprobs");
    auto e_ref_t1_res = e1280_res.value->read_i32("ref_top1_ids");
    ASSERT_TRUE(e_toks_res.ok() && e_ref_lp_res.ok() && e_ref_t1_res.ok());

    ForcedScoreResult e_gpu{};
    ASSERT_EQ(pair.engine->score_forced(ForcedScoreRequest{.token_ids = *e_toks_res.value,
                                                           .chunk_size = 512,
                                                           .lm_head_micro_batch = 64,
                                                           .capture_full_logits = false,
                                                           .use_prefix_cache = false},
                                        e_gpu),
              WARP_OK);
    const ForcedScoreReport e_fs_rep =
        forced_score_agreement(*e_ref_lp_res.value, e_gpu.target_logprobs, kStrictNatsGate);
    size_t e_top1 = 0U;
    for (size_t i = 0U; i < e_ref_t1_res.value->size(); ++i) {
        if (e_gpu.argmax_ids[i] == (*e_ref_t1_res.value)[i]) {
            ++e_top1;
        }
    }
    const double e_top1_rate =
        static_cast<double>(e_top1) / static_cast<double>(e_ref_t1_res.value->size());
    std::cout << "[Golden1280 GPU512] forced_delta_mean=" << e_fs_rep.abs_delta_nats.mean
              << " p95=" << e_fs_rep.abs_delta_nats.p95 << " ref_ppl=" << e_fs_rep.ref_ppl
              << " got_ppl=" << e_fs_rep.got_ppl << " top1=" << e_top1 << "/"
              << e_ref_t1_res.value->size() << " (" << (e_top1_rate * 100.0) << "%)\n";
    EXPECT_TRUE(e_fs_rep.passed) << e_fs_rep.error;
    EXPECT_GT(e_top1_rate, 0.95);
    EXPECT_LT(e_fs_rep.got_ppl / e_fs_rep.ref_ppl, 1.05);
}

TEST(Gemma4_26bRunnerGpuTest, CrossRegimeParityDeterminismAndSentinelFinalNorm) {
    ASSERT_TRUE(std::filesystem::exists(gemma4_26b_warp_path()));
    ASSERT_TRUE(std::filesystem::exists(trace64_dir()));

    auto pkg_res = GoldenPackage::open(trace64_dir());
    ASSERT_TRUE(pkg_res.ok()) << pkg_res.error;
    auto tok_res = pkg_res.value->read_i32("prompt_token_ids");
    ASSERT_TRUE(tok_res.ok()) << tok_res.error;
    const std::vector<int32_t>& prompt64 = *tok_res.value;

    auto runtime = create_test_runtime();
    ASSERT_NE(runtime, nullptr);

    Gemma4_26bOptions opts{};
    opts.warp_path = gemma4_26b_warp_path();
    opts.runtime = runtime.get();
    opts.scheduler.max_batch = 4;
    opts.scheduler.max_context_tokens = 2048;
    opts.scheduler.max_chunk_tokens = 512;
    opts.scheduler.eval_lm_head_micro_batch = 64;
    opts.scheduler.enable_prefix_cache = false;
    opts.scheduler.enable_cuda_graphs = false;
    opts.scheduler.speculative = WARP_SPECULATIVE_DISABLED;
    opts.scheduler.moe_max_pages = kMoePages70Pct;

    BackendEnginePair pair = create_test_engine(opts);
    ASSERT_NE(pair.engine, nullptr);
    ASSERT_NE(pair.backend, nullptr);

    // 1) 100% GPU prefill streaming (M = 64).
    ForcedScoreResult res_gpu64{};
    ASSERT_EQ(pair.engine->score_forced(ForcedScoreRequest{.token_ids = prompt64,
                                                           .chunk_size = 64,
                                                           .lm_head_micro_batch = 64,
                                                           .capture_full_logits = true,
                                                           .use_prefix_cache = false},
                                        res_gpu64),
              WARP_OK);

    // 2) HYBRID_ELASTIC decode (M = 1) at 70% hot in EagerOvlE2 + Fused, --repeat 2 bit-exact.
    EngineMetrics m_before_70{};
    pair.backend->fill_backend_metrics(m_before_70);

    ForcedScoreResult res_dec70_r1{};
    ForcedScoreResult res_dec70_r2{};
    const ForcedScoreRequest dec_req_logits{
        .token_ids = prompt64,
        .chunk_size = 1,
        .lm_head_micro_batch = 64,
        .capture_full_logits = true,
        .use_prefix_cache = false,
    };
    const ForcedScoreRequest dec_req_fast{
        .token_ids = prompt64,
        .chunk_size = 1,
        .lm_head_micro_batch = 64,
        .capture_full_logits = false,
        .use_prefix_cache = false,
    };
    ASSERT_EQ(pair.engine->score_forced(dec_req_logits, res_dec70_r1), WARP_OK);
    ASSERT_EQ(pair.engine->score_forced(dec_req_fast, res_dec70_r2), WARP_OK);

    expect_logprobs_bit_equal(res_dec70_r1.target_logprobs, res_dec70_r2.target_logprobs,
                              "hybrid-70-eager-repeat-2");
    EXPECT_EQ(res_dec70_r1.argmax_ids, res_dec70_r2.argmax_ids);

    EngineMetrics m_after_70{};
    pair.backend->fill_backend_metrics(m_after_70);
    const uint64_t cold_70_delta =
        (m_after_70.moe.cold_experts_total - m_before_70.moe.cold_experts_total) / 2ULL;
    EXPECT_GT(cold_70_delta, 0ULL);
    EXPECT_GT(m_after_70.moe.cpu_time_us - m_before_70.moe.cpu_time_us, 0ULL);
    EXPECT_GT(m_after_70.moe.gpu_time_us - m_before_70.moe.gpu_time_us, 0ULL);

    constexpr int64_t kTailRows = 8LL;
    const size_t tail_elems = static_cast<size_t>(kTailRows) * static_cast<size_t>(kVocabSize);
    auto tail_span = [&](const ForcedScoreResult& r) {
        return std::span<const float>(r.full_logits.data() + (r.full_logits.size() - tail_elems),
                                      tail_elems);
    };

    const DistributionAgreementReport dist_pre_vs_dec70 = distribution_agreement(
        tail_span(res_gpu64), tail_span(res_dec70_r1), kTailRows, kVocabSize, kStrictNatsGate);
    const double cos_pre_vs_dec70 =
        compute_tail_logits_cosine(res_gpu64.full_logits, res_dec70_r1.full_logits, 8U);
    std::cout << "[CrossRegime64 GPU64 vs Hybrid70] tail8_kld_mean="
              << dist_pre_vs_dec70.kld_nats.mean << " tail8_cos=" << cos_pre_vs_dec70
              << " cold_experts=" << cold_70_delta << "\n";
    EXPECT_TRUE(dist_pre_vs_dec70.passed) << dist_pre_vs_dec70.error;
    EXPECT_GT(cos_pre_vs_dec70, 0.999);

    // 3) Strict < 0.05 nats forced_score_agreement on in-distribution Natural Prose (128 tok,
    //    matching 12B's NaturalProseStrictForcedScoreAgreementMxfp8AndCrossRegime): compares
    //    100% GPU W4A8 streaming vs Hybrid70 vs Hybrid40.
    auto wf_res = WarpFile::open(gemma4_26b_warp_path());
    ASSERT_TRUE(wf_res.ok()) << wf_res.error;
    auto vocab_res = WarpVocabTable::load_from_warp(*wf_res.value);
    ASSERT_TRUE(vocab_res.ok()) << vocab_res.error;
    const std::vector<int32_t> prose_prompt = build_prose_prompt(*vocab_res.value);
    std::vector<int32_t> nat_seq = prose_prompt;
    {
        GenerationRequest greq{};
        greq.request_id = 601ULL;
        greq.prompt_tokens = prose_prompt;
        greq.max_new_tokens = 128;
        greq.sampling.temperature = 0.0F;
        greq.reasoning.enable_thinking = false;
        ASSERT_EQ(pair.engine->submit(greq), WARP_OK);
        ASSERT_EQ(pair.engine->run_until_idle(
                      [&](const StepEvent& ev) { nat_seq.push_back(ev.token_id); }),
                  WARP_OK);
        ASSERT_GE(nat_seq.size(), prose_prompt.size() + 64U);
    }

    ForcedScoreResult np_gpu{};
    ForcedScoreResult np_h70{};
    ASSERT_EQ(pair.engine->score_forced(ForcedScoreRequest{.token_ids = nat_seq, .chunk_size = 512},
                                        np_gpu),
              WARP_OK);
    ASSERT_EQ(pair.engine->score_forced(ForcedScoreRequest{.token_ids = nat_seq, .chunk_size = 1},
                                        np_h70),
              WARP_OK);

    // 4) Retract VA_MoE 70% -> 40% hot and re-verify cross-regime parity (GPU vs Hybrid40)
    //    AND bit-exact GPU prefill streaming invariance across VA_MoE budgets (70% vs 40% vs 16MiB).
    const uint32_t hot_70 = pair.backend->memory_stats().moe_hot_experts;
    SchedulerConfig cfg40 = opts.scheduler;
    cfg40.moe_max_pages = kMoePages40Pct;
    ASSERT_EQ(pair.engine->reconfigure(cfg40,
                                       pair.backend->runtime_refs().swa_kv_arena->max_pages(),
                                       pair.backend->runtime_refs().global_kv_arena->max_pages()),
              WARP_OK);
    const uint32_t hot_40 = pair.backend->memory_stats().moe_hot_experts;
    EXPECT_LT(hot_40, hot_70);

    ForcedScoreResult res_gpu64_40{};
    ASSERT_EQ(pair.engine->score_forced(ForcedScoreRequest{.token_ids = prompt64,
                                                           .chunk_size = 64,
                                                           .lm_head_micro_batch = 64,
                                                           .capture_full_logits = true,
                                                           .use_prefix_cache = false},
                                        res_gpu64_40),
              WARP_OK);
    expect_logprobs_bit_equal(res_gpu64.target_logprobs, res_gpu64_40.target_logprobs,
                              "gpu64-70pct-vs-40pct");
    EXPECT_EQ(res_gpu64.argmax_ids, res_gpu64_40.argmax_ids);
    ASSERT_EQ(res_gpu64.full_logits.size(), res_gpu64_40.full_logits.size());
    EXPECT_EQ(std::memcmp(res_gpu64.full_logits.data(), res_gpu64_40.full_logits.data(),
                          res_gpu64.full_logits.size() * sizeof(float)),
              0)
        << "gpu64 full_logits diverged between 70% and 40% VA_MoE budget";

    ForcedScoreResult np_gpu_40{};
    ASSERT_EQ(pair.engine->score_forced(ForcedScoreRequest{.token_ids = nat_seq, .chunk_size = 512},
                                        np_gpu_40),
              WARP_OK);
    expect_logprobs_bit_equal(np_gpu.target_logprobs, np_gpu_40.target_logprobs,
                              "gpu512-70pct-vs-40pct");
    EXPECT_EQ(np_gpu.argmax_ids, np_gpu_40.argmax_ids);

    EngineMetrics m_before_40{};
    pair.backend->fill_backend_metrics(m_before_40);
    ForcedScoreResult res_dec40{};
    ASSERT_EQ(pair.engine->score_forced(dec_req_logits, res_dec40), WARP_OK);
    EngineMetrics m_after_40{};
    pair.backend->fill_backend_metrics(m_after_40);
    const uint64_t cold_40_delta =
        m_after_40.moe.cold_experts_total - m_before_40.moe.cold_experts_total;
    EXPECT_GT(cold_40_delta, cold_70_delta);

    const DistributionAgreementReport dist_pre_vs_dec40 = distribution_agreement(
        tail_span(res_gpu64), tail_span(res_dec40), kTailRows, kVocabSize, kStrictNatsGate);
    const DistributionAgreementReport dist_70_vs_40 = distribution_agreement(
        tail_span(res_dec70_r1), tail_span(res_dec40), kTailRows, kVocabSize, kStrictNatsGate);
    const double cos_pre_vs_dec40 =
        compute_tail_logits_cosine(res_gpu64.full_logits, res_dec40.full_logits, 8U);
    const double cos_70_vs_40 =
        compute_tail_logits_cosine(res_dec70_r1.full_logits, res_dec40.full_logits, 8U);
    std::cout << "[CrossRegime64 GPU64 vs Hybrid40] hot=" << hot_40 << "/"
              << pair.backend->memory_stats().moe_total_experts << " cold_experts=" << cold_40_delta
              << " tail8_kld=" << dist_pre_vs_dec40.kld_nats.mean
              << " tail8_cos=" << cos_pre_vs_dec40
              << " h70_vs_h40_kld=" << dist_70_vs_40.kld_nats.mean
              << " h70_vs_h40_cos=" << cos_70_vs_40 << "\n";
    EXPECT_TRUE(dist_pre_vs_dec40.passed) << dist_pre_vs_dec40.error;
    EXPECT_TRUE(dist_70_vs_40.passed) << dist_70_vs_40.error;
    EXPECT_GT(cos_pre_vs_dec40, 0.999);
    EXPECT_GT(cos_70_vs_40, 0.999);

    ForcedScoreResult np_h40{};
    ASSERT_EQ(pair.engine->score_forced(ForcedScoreRequest{.token_ids = nat_seq, .chunk_size = 1},
                                        np_h40),
              WARP_OK);

    // 5b) Retract VA_MoE down to 16 MiB (8 pages -> heavy multi-batch GPU prefill streaming)
    //     and assert BIT-EXACT parity vs 70% budget on both chunk=64 and chunk=512.
    SchedulerConfig cfg16m = opts.scheduler;
    cfg16m.moe_max_pages = 8U;
    ASSERT_EQ(pair.engine->reconfigure(cfg16m,
                                       pair.backend->runtime_refs().swa_kv_arena->max_pages(),
                                       pair.backend->runtime_refs().global_kv_arena->max_pages()),
              WARP_OK);
    EXPECT_LT(pair.backend->memory_stats().moe_hot_experts, hot_40);

    ForcedScoreResult res_gpu64_16m{};
    ASSERT_EQ(pair.engine->score_forced(ForcedScoreRequest{.token_ids = prompt64,
                                                           .chunk_size = 64,
                                                           .lm_head_micro_batch = 64,
                                                           .capture_full_logits = true,
                                                           .use_prefix_cache = false},
                                        res_gpu64_16m),
              WARP_OK);
    expect_logprobs_bit_equal(res_gpu64.target_logprobs, res_gpu64_16m.target_logprobs,
                              "gpu64-70pct-vs-16MiB");
    EXPECT_EQ(res_gpu64.argmax_ids, res_gpu64_16m.argmax_ids);
    ASSERT_EQ(res_gpu64.full_logits.size(), res_gpu64_16m.full_logits.size());
    EXPECT_EQ(std::memcmp(res_gpu64.full_logits.data(), res_gpu64_16m.full_logits.data(),
                          res_gpu64.full_logits.size() * sizeof(float)),
              0)
        << "gpu64 full_logits diverged between 70% and 16MiB VA_MoE budget";

    ForcedScoreResult np_gpu_16m{};
    ASSERT_EQ(pair.engine->score_forced(ForcedScoreRequest{.token_ids = nat_seq, .chunk_size = 512},
                                        np_gpu_16m),
              WARP_OK);
    expect_logprobs_bit_equal(np_gpu.target_logprobs, np_gpu_16m.target_logprobs,
                              "gpu512-70pct-vs-16MiB");
    EXPECT_EQ(np_gpu.argmax_ids, np_gpu_16m.argmax_ids);

    const size_t body_lo = prose_prompt.size();
    const size_t body_len = np_gpu.target_logprobs.size() - body_lo;
    const std::span<const double> b_gpu(np_gpu.target_logprobs.data() + body_lo, body_len);
    const std::span<const double> b_h70(np_h70.target_logprobs.data() + body_lo, body_len);
    const std::span<const double> b_h40(np_h40.target_logprobs.data() + body_lo, body_len);

    const ForcedScoreReport np_gpu_vs_h70 = forced_score_agreement(b_gpu, b_h70, kStrictNatsGate);
    const ForcedScoreReport np_gpu_vs_h40 = forced_score_agreement(b_gpu, b_h40, kStrictNatsGate);
    const ForcedScoreReport np_h70_vs_h40 = forced_score_agreement(b_h70, b_h40, kStrictNatsGate);
    std::cout << "[NaturalProse Strict <0.05 nats len=" << body_len
              << " ppl=" << np_gpu_vs_h70.ref_ppl << "]\n"
              << "  GPU512 vs Hybrid70:    mean=" << np_gpu_vs_h70.abs_delta_nats.mean
              << " p95=" << np_gpu_vs_h70.abs_delta_nats.p95
              << " max=" << np_gpu_vs_h70.abs_delta_nats.max << "\n"
              << "  GPU512 vs Hybrid40:    mean=" << np_gpu_vs_h40.abs_delta_nats.mean
              << " p95=" << np_gpu_vs_h40.abs_delta_nats.p95
              << " max=" << np_gpu_vs_h40.abs_delta_nats.max << "\n"
              << "  Hybrid70 vs Hybrid40:  mean=" << np_h70_vs_h40.abs_delta_nats.mean
              << " p95=" << np_h70_vs_h40.abs_delta_nats.p95
              << " max=" << np_h70_vs_h40.abs_delta_nats.max << "\n";
    EXPECT_TRUE(np_gpu_vs_h70.passed) << np_gpu_vs_h70.error;
    EXPECT_TRUE(np_gpu_vs_h40.passed) << np_gpu_vs_h40.error;
    EXPECT_TRUE(np_h70_vs_h40.passed) << np_h70_vs_h40.error;

    // 6) Sentinel pre-fill check on d_final_norm_out_optional + d_logits_out.
    {
        ScopedKvBlocks kv_blocks{};
        kv_blocks.swa = pair.backend->runtime_refs().swa_kv_arena;
        kv_blocks.global = pair.backend->runtime_refs().global_kv_arena;
        kv_blocks.swa_ids.reserve(25U);
        kv_blocks.global_ids.reserve(5U);
        for (int i = 0; i < 25; ++i) {
            auto blk = kv_blocks.swa->acquire_block();
            ASSERT_TRUE(blk.ok());
            kv_blocks.swa_ids.push_back(*blk.value);
        }
        for (int i = 0; i < 5; ++i) {
            auto blk = kv_blocks.global->acquire_block();
            ASSERT_TRUE(blk.ok());
            kv_blocks.global_ids.push_back(*blk.value);
        }

        DeviceBufferGuard d_meta{};
        DeviceBufferGuard d_swa_tbl{};
        DeviceBufferGuard d_glob_tbl{};
        DeviceBufferGuard d_final_norm_opt{};
        DeviceBufferGuard d_logits_tmp{};
        ASSERT_EQ(cudaMalloc(&d_meta.ptr, 4U * sizeof(int32_t)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_swa_tbl.ptr, 25U * sizeof(uint32_t)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_glob_tbl.ptr, 5U * sizeof(uint32_t)), cudaSuccess);
        ASSERT_EQ(
            cudaMalloc(&d_final_norm_opt.ptr, static_cast<size_t>(kHiddenSize) * sizeof(uint16_t)),
            cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_logits_tmp.ptr, static_cast<size_t>(kVocabSize) * sizeof(float)),
                  cudaSuccess);

        const std::array<int32_t, 4U> host_meta{prompt64[0], 0, 1, 0}; // tok, pos, kv_len, seq
        ASSERT_EQ(
            cudaMemcpy(d_meta.ptr, host_meta.data(), sizeof(host_meta), cudaMemcpyHostToDevice),
            cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_swa_tbl.ptr, kv_blocks.swa_ids.data(), 25U * sizeof(uint32_t),
                             cudaMemcpyHostToDevice),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_glob_tbl.ptr, kv_blocks.global_ids.data(), 5U * sizeof(uint32_t),
                             cudaMemcpyHostToDevice),
                  cudaSuccess);

        constexpr uint16_t kNormSentinel = 0xBEEFU;
        constexpr float kLogitSentinel = -9999.25F;
        const std::vector<uint16_t> norm_sentinel(static_cast<size_t>(kHiddenSize), kNormSentinel);
        const std::vector<float> logit_sentinel(static_cast<size_t>(kVocabSize), kLogitSentinel);
        ASSERT_EQ(cudaMemcpy(d_final_norm_opt.ptr, norm_sentinel.data(),
                             norm_sentinel.size() * sizeof(uint16_t), cudaMemcpyHostToDevice),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_logits_tmp.ptr, logit_sentinel.data(),
                             logit_sentinel.size() * sizeof(float), cudaMemcpyHostToDevice),
                  cudaSuccess);

        std::vector<uint16_t> hook_final_norm;
        Gemma4_26bMoeTraceHooks fn_hook{};
        fn_hook.on_final_norm = [&hook_final_norm](const uint16_t* d_fn, int64_t rows) {
            hook_final_norm =
                download_device(d_fn, static_cast<size_t>(rows) * static_cast<size_t>(kHiddenSize));
        };
        set_moe_trace_hooks(*pair.backend, &fn_hook);

        const auto* d_i32 = static_cast<const int32_t*>(d_meta.ptr);
        const DecodeRunArgs dargs{
            .d_token_ids = d_i32 + 0,
            .d_positions = d_i32 + 1,
            .d_kv_lens = d_i32 + 2,
            .d_row_to_seq = d_i32 + 3,
            .d_swa_block_tables = static_cast<const uint32_t*>(d_swa_tbl.ptr),
            .d_global_block_tables = static_cast<const uint32_t*>(d_glob_tbl.ptr),
            .max_swa_blocks_per_seq = 1,
            .max_global_blocks_per_seq = 1,
            .swa_layer_stride_entries = 1,
            .global_layer_stride_entries = 1,
            .total_rows = 1,
            .max_kv_len = 1,
            .d_final_norm_out_optional = static_cast<uint16_t*>(d_final_norm_opt.ptr),
            .trace_hooks = nullptr,
        };
        const cudaStream_t stream = runtime->compute_stream();
        ASSERT_EQ(pair.backend->forward_decode_batch(dargs, static_cast<float*>(d_logits_tmp.ptr),
                                                     stream),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        const std::array<scheduler::SlotCommitDesc, 1U> commit_one = {
            scheduler::SlotCommitDesc{.committed_tokens = 1},
        };
        ASSERT_EQ(pair.backend->on_slots_committed(commit_one, stream), WARP_OK);
        set_moe_trace_hooks(*pair.backend, nullptr);

        const std::vector<uint16_t> got_fn_opt = download_device(
            static_cast<const uint16_t*>(d_final_norm_opt.ptr), static_cast<size_t>(kHiddenSize));
        const std::vector<float> got_logits = download_device(
            static_cast<const float*>(d_logits_tmp.ptr), static_cast<size_t>(kVocabSize));

        ASSERT_EQ(got_fn_opt.size(), hook_final_norm.size());
        EXPECT_EQ(std::memcmp(got_fn_opt.data(), hook_final_norm.data(),
                              got_fn_opt.size() * sizeof(uint16_t)),
                  0);
        size_t norm_sentinel_hits = 0U;
        for (const uint16_t bits : got_fn_opt) {
            if (bits == kNormSentinel) {
                ++norm_sentinel_hits;
            }
            EXPECT_TRUE(std::isfinite(__bfloat162float(__ushort_as_bfloat16(bits))));
        }
        EXPECT_LT(norm_sentinel_hits, 4U);

        size_t logit_sentinel_hits = 0U;
        for (const float v : got_logits) {
            EXPECT_TRUE(std::isfinite(v));
            if (v == kLogitSentinel) {
                ++logit_sentinel_hits;
            }
        }
        EXPECT_EQ(logit_sentinel_hits, 0U);
    }
}

TEST(Gemma4_26bRunnerGpuTest, IsolationVaMoeLifecycleParkUnparkAndNegatives) {
    ASSERT_TRUE(std::filesystem::exists(gemma4_26b_warp_path()));
    ASSERT_TRUE(std::filesystem::exists(trace64_dir()));

    auto pkg_res = GoldenPackage::open(trace64_dir());
    ASSERT_TRUE(pkg_res.ok()) << pkg_res.error;
    auto tok_res = pkg_res.value->read_i32("prompt_token_ids");
    ASSERT_TRUE(tok_res.ok()) << tok_res.error;
    const std::vector<int32_t>& prompt64 = *tok_res.value;

    auto runtime = create_test_runtime();
    ASSERT_NE(runtime, nullptr);

    // 1) Creation negative controls.
    {
        Gemma4_26bOptions bad_null_rt{};
        bad_null_rt.warp_path = gemma4_26b_warp_path();
        EXPECT_FALSE(Gemma4_26bBackend::create(bad_null_rt).ok());

        Gemma4_26bOptions bad_missing{};
        bad_missing.warp_path = source_root() / ".warp_golden" / "does_not_exist_26b.warp";
        bad_missing.runtime = runtime.get();
        EXPECT_FALSE(Gemma4_26bBackend::create(bad_missing).ok());

        Gemma4_26bOptions bad_ctx{};
        bad_ctx.warp_path = gemma4_26b_warp_path();
        bad_ctx.runtime = runtime.get();
        bad_ctx.scheduler.max_context_tokens = 0;
        EXPECT_FALSE(Gemma4_26bBackend::create(bad_ctx).ok());
    }

    Gemma4_26bOptions opts{};
    opts.warp_path = gemma4_26b_warp_path();
    opts.runtime = runtime.get();
    opts.scheduler.max_batch = 4;
    opts.scheduler.max_context_tokens = 2048;
    opts.scheduler.max_chunk_tokens = 512;
    opts.scheduler.eval_lm_head_micro_batch = 64;
    opts.scheduler.enable_prefix_cache = true;
    opts.scheduler.enable_cuda_graphs = false;
    opts.scheduler.speculative = WARP_SPECULATIVE_DISABLED;
    opts.scheduler.moe_max_pages = kMoePages70Pct;

    BackendEnginePair pair = create_test_engine(opts);
    ASSERT_NE(pair.engine, nullptr);
    ASSERT_NE(pair.backend, nullptr);

    // 2) Verify >= 0.35 GiB retractable VA_MoE tail and zero VA_MoE in weight_arenas().
    auto* const moe_arena = pair.backend->arena_handles().moe_arena;
    ASSERT_NE(moe_arena, nullptr);
    EXPECT_GE(moe_arena->reclaimable_pages(), kMinRetractablePages);
    const VmmDevicePtr moe_va = moe_arena->virtual_arena().base_va();
    for (VirtualArena* a : pair.engine->weight_arenas()) {
        ASSERT_NE(a, nullptr);
        EXPECT_NE(a->base_va(), moe_va);
    }

    // 3) Cross-request isolation: Request A (192 tok) -> long Request B (1280 tok > W=1024) -> A.
    const std::vector<int32_t> prompt_a = extend_tokens(prompt64, 192U);
    std::vector<int32_t> prompt_b = extend_tokens(prompt64, 1280U);
    prompt_b[1] = (prompt_b[1] == 1000) ? 1001 : 1000;

    ForcedScoreResult iso_a1{};
    ForcedScoreResult iso_b{};
    ForcedScoreResult iso_a2{};
    ASSERT_EQ(
        pair.engine->score_forced(
            ForcedScoreRequest{.token_ids = prompt_a, .chunk_size = 512, .use_prefix_cache = false},
            iso_a1),
        WARP_OK);
    ASSERT_EQ(
        pair.engine->score_forced(
            ForcedScoreRequest{.token_ids = prompt_b, .chunk_size = 512, .use_prefix_cache = false},
            iso_b),
        WARP_OK);
    ASSERT_EQ(
        pair.engine->score_forced(
            ForcedScoreRequest{.token_ids = prompt_a, .chunk_size = 512, .use_prefix_cache = false},
            iso_a2),
        WARP_OK);
    expect_logprobs_bit_equal(iso_a1.target_logprobs, iso_a2.target_logprobs,
                              "isolation-ABA-cache-off");
    EXPECT_EQ(iso_a1.argmax_ids, iso_a2.argmax_ids);

    // Prefix Cache ON: A (cold) -> A (warm1) -> B (1280 > W=1024) -> A (warm2).
    ASSERT_EQ(pair.engine->clear_cache(), WARP_OK);
    ForcedScoreResult pc_a_cold{};
    ForcedScoreResult pc_a_warm1{};
    ForcedScoreResult pc_b{};
    ForcedScoreResult pc_a_warm2{};
    ASSERT_EQ(
        pair.engine->score_forced(
            ForcedScoreRequest{.token_ids = prompt_a, .chunk_size = 512, .use_prefix_cache = true},
            pc_a_cold),
        WARP_OK);
    EXPECT_EQ(pc_a_cold.prefix_hit_tokens, 0ULL);
    // 26B KV alignment is lcm(8 SWA tok/blk, 32 Global tok/blk) = 32 -> floor(191/32)*32 = 160.
    constexpr uint64_t kExpectedPrefixHit = 160ULL;
    ASSERT_EQ(
        pair.engine->score_forced(
            ForcedScoreRequest{.token_ids = prompt_a, .chunk_size = 512, .use_prefix_cache = true},
            pc_a_warm1),
        WARP_OK);
    EXPECT_EQ(pc_a_warm1.prefix_hit_tokens, kExpectedPrefixHit);
    ASSERT_EQ(
        pair.engine->score_forced(
            ForcedScoreRequest{.token_ids = prompt_b, .chunk_size = 512, .use_prefix_cache = true},
            pc_b),
        WARP_OK);
    EXPECT_EQ(pc_b.prefix_hit_tokens, 0ULL);
    ASSERT_EQ(
        pair.engine->score_forced(
            ForcedScoreRequest{.token_ids = prompt_a, .chunk_size = 512, .use_prefix_cache = true},
            pc_a_warm2),
        WARP_OK);
    EXPECT_EQ(pc_a_warm2.prefix_hit_tokens, kExpectedPrefixHit);
    expect_logprobs_bit_equal(pc_a_warm1.target_logprobs, pc_a_warm2.target_logprobs,
                              "isolation-ABA-prefix-cache");
    EXPECT_EQ(pc_a_warm1.argmax_ids, pc_a_warm2.argmax_ids);
    const std::span<const double> cold_suffix(pc_a_cold.target_logprobs.data() + kExpectedPrefixHit,
                                              pc_a_warm1.target_logprobs.size());
    const ForcedScoreReport pc_rep =
        forced_score_agreement(cold_suffix, pc_a_warm1.target_logprobs, kStrictNatsGate);
    EXPECT_TRUE(pc_rep.passed) << pc_rep.error;

    // 4) VA_MoE retraction (70% -> 40%), re-expansion (40% -> 60%), and online promotion under
    //    StreamQuiescer.
    const size_t swa_max = pair.backend->runtime_refs().swa_kv_arena->max_pages();
    const size_t glob_max = pair.backend->runtime_refs().global_kv_arena->max_pages();
    const uint64_t moe_bytes_70 = pair.backend->memory_stats().vram_moe_bytes;

    SchedulerConfig cfg40 = opts.scheduler;
    cfg40.moe_max_pages = kMoePages40Pct;
    ASSERT_EQ(pair.engine->reconfigure(cfg40, swa_max, glob_max), WARP_OK);
    EXPECT_EQ(moe_arena->stats().mapped_pages, kMoePages40Pct);
    EXPECT_GE(moe_arena->reclaimable_pages(), kMinRetractablePages);
    EXPECT_LT(pair.backend->memory_stats().vram_moe_bytes, moe_bytes_70);

    SchedulerConfig cfg60 = opts.scheduler;
    cfg60.moe_max_pages = kMoePages60Pct;
    ASSERT_EQ(pair.engine->reconfigure(cfg60, swa_max, glob_max), WARP_OK);
    EXPECT_EQ(moe_arena->stats().mapped_pages, kMoePages60Pct);
    EXPECT_GE(moe_arena->reclaimable_pages(), kMinRetractablePages);
    EXPECT_EQ(pair.backend->memory_stats().moe_hot_experts,
              static_cast<uint32_t>(moe_arena->stats().slot_capacity));
    EXPECT_GT(pair.backend->memory_stats().vram_moe_bytes,
              static_cast<uint64_t>(kMoePages40Pct) * kVmmPageBytes);

    // Run greedy generation + exercise online EWMA & promotion pipeline under StreamQuiescer.
    {
        GenerationRequest greq{};
        greq.request_id = 701ULL;
        greq.prompt_tokens = prompt64;
        greq.max_new_tokens = 12;
        greq.sampling.temperature = 0.0F;
        ASSERT_EQ(pair.engine->submit(greq), WARP_OK);

        std::vector<int32_t> gen_tokens;
        ASSERT_EQ(pair.engine->run_until_idle([&](const StepEvent& ev) {
            EXPECT_TRUE(std::isfinite(ev.logprob));
            gen_tokens.push_back(ev.token_id);
        }),
                  WARP_OK);
        EXPECT_FALSE(gen_tokens.empty());
        const std::array<scheduler::SlotCommitDesc, 1U> commit_one = {
            scheduler::SlotCommitDesc{.committed_tokens = 1},
        };
        ASSERT_EQ(pair.backend->on_slots_committed(commit_one, runtime->compute_stream()), WARP_OK);
        ASSERT_EQ(pair.backend->on_slots_committed(commit_one, runtime->compute_stream()), WARP_OK);
    }

    // 5) Mandatory runtime negative / red-control checks.
    {
        // 5a) Invalid DecodeRunArgs rejected deterministically.
        DecodeRunArgs bad_args{};
        bad_args.total_rows = 1;
        bad_args.max_kv_len = 1;
        EXPECT_EQ(pair.backend->forward_decode_batch(bad_args,
                                                     pair.backend->output_buffers().d_decode_logits,
                                                     runtime->compute_stream()),
                  WARP_ERR_INVALID_ARG);

        // 5b) Attempting full-graph capture in HYBRID_ELASTIC must fail with WARP_ERR_UNSUPPORTED.
        int32_t* d_dummy_i32 = nullptr;
        ASSERT_EQ(cudaMalloc(&d_dummy_i32, sizeof(int32_t)), cudaSuccess);
        DeviceBufferGuard dummy_guard{d_dummy_i32};
        const DecodeRunArgs cap_args{
            .d_token_ids = d_dummy_i32,
            .d_positions = d_dummy_i32,
            .total_rows = 1,
            .max_kv_len = 1,
        };
        const cudaStream_t stream = runtime->compute_stream();
        ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), cudaSuccess);
        EXPECT_EQ(pair.backend->forward_decode_batch(
                      cap_args, pair.backend->output_buffers().d_decode_logits, stream),
                  WARP_ERR_UNSUPPORTED);
        cudaGraph_t cap_graph = nullptr;
        (void)cudaStreamEndCapture(stream, &cap_graph);
        if (cap_graph != nullptr) {
            (void)cudaGraphDestroy(cap_graph);
        }
    }

    // 6) Park / Unpark lifecycle + Parked-access red control (WARP_ERR_BUSY).
    ForcedScoreResult pre_park{};
    ASSERT_EQ(
        pair.engine->score_forced(
            ForcedScoreRequest{.token_ids = prompt64, .chunk_size = 64, .use_prefix_cache = false},
            pre_park),
        WARP_OK);

    ASSERT_EQ(pair.engine->clear_cache(), WARP_OK);
    ASSERT_EQ(pair.engine->on_before_park(), WARP_OK);
    pair.engine->on_weights_parked();
    EXPECT_EQ(pair.backend->memory_stats().vram_moe_bytes, 0ULL);
    EXPECT_EQ(pair.backend->memory_stats().moe_hot_experts, 0U);

    // Red control: any forward entry point while parked MUST return WARP_ERR_BUSY.
    EXPECT_EQ(
        pair.backend->forward_decode_batch(DecodeRunArgs{}, nullptr, runtime->compute_stream()),
        WARP_ERR_BUSY);
    EXPECT_EQ(pair.backend->forward_prefill_chunk(PrefillRunArgs{}, nullptr, false,
                                                  runtime->compute_stream()),
              WARP_ERR_BUSY);
    EXPECT_EQ(pair.backend->forward_lm_head_rows(nullptr, 1LL, nullptr, runtime->compute_stream()),
              WARP_ERR_BUSY);

    ASSERT_EQ(pair.engine->on_weights_reactivated(), WARP_OK);
    EXPECT_GT(pair.backend->memory_stats().vram_moe_bytes, 0ULL);
    EXPECT_GT(pair.backend->memory_stats().moe_hot_experts, 0U);

    ForcedScoreResult post_park{};
    ASSERT_EQ(
        pair.engine->score_forced(
            ForcedScoreRequest{.token_ids = prompt64, .chunk_size = 64, .use_prefix_cache = false},
            post_park),
        WARP_OK);
    expect_logprobs_bit_equal(pre_park.target_logprobs, post_park.target_logprobs,
                              "park-unpark-roundtrip");
    EXPECT_EQ(pre_park.argmax_ids, post_park.argmax_ids);

    // 7) Clean teardown: 100% of persistent scratch, graphs budget, streams, and physical pages
    //    returned to PipelineARuntime.
    ASSERT_EQ(pair.engine->clear_cache(), WARP_OK);
    pair.backend = nullptr;
    pair.engine.reset();
    EXPECT_EQ(runtime->scratch_arena().persistent_used_bytes(), 0ULL);
    EXPECT_EQ(runtime->reservoir().in_use_pages(), runtime->scratch_arena().slab_pages());
    EXPECT_EQ(runtime->graphs_budget().reserved_bytes(), 0ULL);
    EXPECT_EQ(runtime->quiescer().registered_stream_count(), 1U);
}

TEST(Gemma4_26bRunnerGpuTest, HybridEagerDecodeThroughputAndDeterminism) {
    ASSERT_TRUE(std::filesystem::exists(gemma4_26b_warp_path()));
    ASSERT_TRUE(std::filesystem::exists(trace64_dir()));

    auto pkg_res = GoldenPackage::open(trace64_dir());
    ASSERT_TRUE(pkg_res.ok()) << pkg_res.error;
    auto tok_res = pkg_res.value->read_i32("prompt_token_ids");
    ASSERT_TRUE(tok_res.ok()) << tok_res.error;
    const std::vector<int32_t>& prompt64 = *tok_res.value;

    auto runtime = create_test_runtime();
    ASSERT_NE(runtime, nullptr);

    Gemma4_26bOptions opts{};
    opts.warp_path = gemma4_26b_warp_path();
    opts.runtime = runtime.get();
    opts.scheduler.max_batch = 4;
    opts.scheduler.max_context_tokens = 2048;
    opts.scheduler.max_chunk_tokens = 512;
    opts.scheduler.eval_lm_head_micro_batch = 64;
    opts.scheduler.enable_prefix_cache = false;
    opts.scheduler.enable_cuda_graphs = false;
    opts.scheduler.speculative = WARP_SPECULATIVE_DISABLED;
    opts.scheduler.moe_max_pages = kMoePages70Pct;

    BackendEnginePair pair = create_test_engine(opts);
    ASSERT_NE(pair.engine, nullptr);
    ASSERT_NE(pair.backend, nullptr);

    constexpr int kDecodeSteps = 16;
    uint64_t next_req_id = 1000ULL;

    for (const int batch_m : {1, 4}) {
        // Warmup ExpertPool before timing pure EagerOvlE2 decode steps.
        {
            for (int b = 0; b < batch_m; ++b) {
                GenerationRequest wreq{};
                wreq.request_id = next_req_id++;
                wreq.prompt_tokens = prompt64;
                wreq.max_new_tokens = 4;
                wreq.sampling.temperature = 0.0F;
                ASSERT_EQ(pair.engine->submit(wreq), WARP_OK);
            }
            ASSERT_EQ(pair.engine->run_until_idle([](const StepEvent&) {}), WARP_OK);
        }

        // Submit batch_m identical requests and complete prefill before timing decode steps.
        const uint64_t slot0_id = next_req_id;
        std::unordered_map<uint64_t, std::vector<int32_t>> emitted;
        int prefill_events = 0;
        for (int b = 0; b < batch_m; ++b) {
            GenerationRequest req{};
            req.request_id = next_req_id++;
            req.prompt_tokens = prompt64;
            req.max_new_tokens = kDecodeSteps + 1;
            req.sampling.temperature = 0.0F;
            ASSERT_EQ(pair.engine->submit(req), WARP_OK);
        }
        while (prefill_events < batch_m) {
            ASSERT_EQ(pair.engine->step([&](const StepEvent& ev) {
                EXPECT_TRUE(std::isfinite(ev.logprob));
                emitted[ev.request_id].push_back(ev.token_id);
                ++prefill_events;
            }),
                      WARP_OK);
        }

        EngineMetrics m0{};
        pair.backend->fill_backend_metrics(m0);
        const auto t0 = std::chrono::steady_clock::now();
        int timed_steps = 0;
        int timed_tokens = 0;
        while (true) {
            int step_tokens = 0;
            ASSERT_EQ(pair.engine->step([&](const StepEvent& ev) {
                EXPECT_TRUE(std::isfinite(ev.logprob));
                emitted[ev.request_id].push_back(ev.token_id);
                ++step_tokens;
            }),
                      WARP_OK);
            if (step_tokens == 0) {
                break;
            }
            ++timed_steps;
            timed_tokens += step_tokens;
        }
        const auto t1 = std::chrono::steady_clock::now();
        EngineMetrics m1{};
        pair.backend->fill_backend_metrics(m1);

        ASSERT_GT(timed_steps, 0);
        EXPECT_GT(timed_tokens, 0);
        EXPECT_GT(m1.moe.gpu_time_us - m0.moe.gpu_time_us, 0ULL);
        EXPECT_GT(m1.moe.cpu_time_us - m0.moe.cpu_time_us, 0ULL);

        const double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double itl_ms = total_ms / static_cast<double>(timed_steps);
        const double tok_s =
            (static_cast<double>(timed_tokens) * 1000.0) / std::max(total_ms, 1e-6);
        const double gpu_us_step = static_cast<double>(m1.moe.gpu_time_us - m0.moe.gpu_time_us) /
                                   static_cast<double>(timed_steps);
        const double cpu_us_step = static_cast<double>(m1.moe.cpu_time_us - m0.moe.cpu_time_us) /
                                   static_cast<double>(timed_steps);
        const double cold_step =
            static_cast<double>(m1.moe.cold_experts_total - m0.moe.cold_experts_total) /
            static_cast<double>(timed_steps);

        std::cout << "[EagerOvlE2 Bench M=" << batch_m << "] steps=" << timed_steps
                  << " ITL=" << itl_ms << "ms tok/s=" << tok_s << " moe_gpu_us/step=" << gpu_us_step
                  << " moe_cpu_us/step=" << cpu_us_step << " cold/step=" << cold_step << "\n";

        // Within a single batch, every slot sees the exact same VA_MoE residency snapshot at
        // every step -> all batch slots MUST emit identical greedy tokens.
        for (int b = 1; b < batch_m; ++b) {
            EXPECT_EQ(emitted[slot0_id + static_cast<uint64_t>(b)], emitted[slot0_id])
                << "M=" << batch_m << " slot " << b << " diverged from slot 0";
        }
    }

    // Fixed-residency EagerOvlE2 decode determinism (--repeat 2 bit-exact with zero promotions).
    ASSERT_EQ(cudaStreamSynchronize(pair.backend->weights().moe().copy_stream), cudaSuccess);
    ASSERT_EQ(pair.backend->on_slots_committed({}, runtime->compute_stream()), WARP_OK);
    const std::vector<int32_t> slot_table_before =
        pair.backend->arena_handles().moe_arena->snapshot_slot_table();
    ForcedScoreResult r1{};
    ForcedScoreResult r2{};
    const ForcedScoreRequest dec_req{
        .token_ids = prompt64,
        .chunk_size = 1,
        .lm_head_micro_batch = 64,
        .capture_full_logits = false,
        .use_prefix_cache = false,
    };
    ASSERT_EQ(pair.engine->score_forced(dec_req, r1), WARP_OK);
    ASSERT_EQ(pair.engine->score_forced(dec_req, r2), WARP_OK);
    EXPECT_EQ(pair.backend->arena_handles().moe_arena->snapshot_slot_table(), slot_table_before);
    expect_logprobs_bit_equal(r1.target_logprobs, r2.target_logprobs,
                              "fixed-residency-eager-decode-repeat-2");
    EXPECT_EQ(r1.argmax_ids, r2.argmax_ids);
    EXPECT_EQ(runtime->graphs_budget().reserved_bytes(), 0ULL);
}

} // namespace
} // namespace warp::models::gemma4_26b
