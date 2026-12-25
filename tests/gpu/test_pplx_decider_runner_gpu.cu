#include "golden.hpp"
#include "pplx_decider/pplx_decider_engine.hpp"
#include "pplx_decider/pplx_decider_runner.hpp"
#include "warp/core/pipeline_a_runtime.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace warp::models::pplx_decider {
namespace {

constexpr int kHiddenSize = 2560;
constexpr int kNumClasses = 255;
constexpr double kEceGateLimit = 0.015;
constexpr const char* kHfSnapshotDir =
    "/home/arrase/.cache/huggingface/hub/models--perplexity-ai--pplx-decider-flash-v1.3/snapshots/"
    "3df8d577c17facbdc995536bfb65785f1582a1e6";

[[nodiscard]] std::filesystem::path source_root() {
    return std::filesystem::path(WARP_SOURCE_DIR);
}

[[nodiscard]] std::filesystem::path hf_snapshot_dir() {
    if (const char* env = std::getenv("WARP_PPLX_HF_DIR"); env != nullptr && env[0] != '\0') {
        return std::filesystem::path(env);
    }
    return std::filesystem::path(kHfSnapshotDir);
}

[[nodiscard]] std::filesystem::path warp_model_path() {
    return source_root() / ".warp_golden" / "pplx-decider:4b.warp";
}

[[nodiscard]] std::filesystem::path golden_runner_dir() {
    return source_root() / ".warp_golden" / "phase12_pplx_runner_golden";
}

[[nodiscard]] std::filesystem::path ece_dataset_path() {
    return source_root() / ".warp_golden" / "phase12_ece_dataset.json";
}

[[nodiscard]] bool run_bench_enabled() noexcept {
    const char* env = std::getenv("WARP_RUN_PPLX_BENCH");
    return env != nullptr && std::strcmp(env, "1") == 0;
}

[[nodiscard]] const warp_prober_result_t& cached_gpu_prober() {
    static const warp_prober_result_t kProber = [] {
        warp_prober_options_t p_opts{};
        p_opts.struct_size = sizeof(warp_prober_options_t);
        p_opts.device_index = 0;
        p_opts.flags = WARP_PROBER_FLAG_SKIP_BENCHMARKS;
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

// Anti-zeroing sentinel: fill the GPU transient scratch arena with non-zero garbage bytes before
// running inference so any uninitialized read or skipped tail fails deterministically.
void poison_transient_scratch(core::PipelineARuntime& rt, uint8_t pattern = 0xCDU) {
    ScratchArena& scratch = rt.scratch_arena();
    const size_t bytes = std::min<size_t>(scratch.remaining_bytes(), 64ULL * 1024ULL * 1024ULL);
    if (bytes > 0U) {
        auto sl = scratch.alloc(bytes, 256ULL);
        ASSERT_TRUE(sl.ok()) << sl.error;
        ASSERT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(sl.value->va), static_cast<int>(pattern),
                                  bytes, rt.compute_stream()),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(rt.compute_stream()), cudaSuccess);
        scratch.reset_all();
    }
}

[[nodiscard]] std::vector<double> download_bf16_f64(const __nv_bfloat16* d_ptr, size_t count) {
    std::vector<__nv_bfloat16> tmp(count);
    EXPECT_EQ(cudaMemcpy(tmp.data(), d_ptr, count * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost),
              cudaSuccess);
    std::vector<double> out(count);
    for (size_t i = 0U; i < count; ++i) {
        out[i] = static_cast<double>(__bfloat162float(tmp[i]));
    }
    return out;
}

[[nodiscard]] std::vector<double> f32_to_f64(std::span<const float> src) {
    std::vector<double> out(src.size());
    for (size_t i = 0U; i < src.size(); ++i) {
        out[i] = static_cast<double>(src[i]);
    }
    return out;
}

[[nodiscard]] CompareMetrics compute_metrics(std::span<const double> ref,
                                             std::span<const double> got) {
    const std::array<uint64_t, 1U> shape{static_cast<uint64_t>(ref.size())};
    const Tolerances loose{
        .max_abs_err = 1.0e9, .max_rel_l2_err = 1.0e9, .min_cosine_similarity = -1.0};
    return compare_tensors(ref, got, shape, loose).metrics;
}

[[nodiscard]] int argmax_k(std::span<const float> logits, int k) {
    int best = 0;
    float best_v = logits[0];
    for (int i = 1; i < k; ++i) {
        if (logits[static_cast<size_t>(i)] > best_v) {
            best_v = logits[static_cast<size_t>(i)];
            best = i;
        }
    }
    return best;
}

[[nodiscard]] int argmax_k_f64(std::span<const double> logits, int k) {
    int best = 0;
    double best_v = logits[0];
    for (int i = 1; i < k; ++i) {
        if (logits[static_cast<size_t>(i)] > best_v) {
            best_v = logits[static_cast<size_t>(i)];
            best = i;
        }
    }
    return best;
}

struct GoldenCaseData {
    std::string prefix;
    bool is_isolated = false;
    std::vector<int32_t> tokens;
    std::vector<int32_t> seq_offsets;
    std::vector<int32_t> seg_lengths;
    std::vector<int32_t> markers;
    std::vector<int32_t> option_counts;
    std::vector<double> embed_out;
    std::vector<double> l0_out;
    std::vector<double> l3_out;
    std::vector<double> l30_out;
    std::vector<double> prune_norm_out;
    std::vector<double> unpruned_norm_out;
    std::vector<double> prune_logits;
    std::vector<double> unpruned_logits;

    [[nodiscard]] core::ClassifyRunInput as_input() const noexcept {
        return core::ClassifyRunInput{
            .mode = is_isolated ? WARP_CLASSIFY_MODE_ISOLATED : WARP_CLASSIFY_MODE_SEPARATE,
            .tokens = tokens,
            .seq_offsets = seq_offsets,
            .seg_lengths = seg_lengths,
            .markers = markers,
        };
    }
};

[[nodiscard]] GoldenCaseData load_golden_case(const GoldenPackage& pkg, const std::string& pfx,
                                              bool is_isolated) {
    GoldenCaseData c;
    c.prefix = pfx;
    c.is_isolated = is_isolated;
    auto must_i32 = [&](std::string_view suffix) {
        auto r = pkg.read_i32(pfx + "." + std::string(suffix));
        EXPECT_TRUE(r.ok()) << pfx << "." << suffix << ": " << r.error;
        return r.ok() ? std::move(*r.value) : std::vector<int32_t>{};
    };
    auto must_f64 = [&](std::string_view suffix) {
        auto r = pkg.read_f64(pfx + "." + std::string(suffix));
        EXPECT_TRUE(r.ok()) << pfx << "." << suffix << ": " << r.error;
        return r.ok() ? std::move(*r.value) : std::vector<double>{};
    };
    c.tokens = must_i32("input_ids");
    if (is_isolated) {
        c.seq_offsets = must_i32("unit_seg_offsets");
        c.seg_lengths = must_i32("seg_lengths");
    } else {
        c.seq_offsets = must_i32("cu_seqlens");
    }
    c.markers = must_i32("marker_offsets");
    c.option_counts = must_i32("option_counts");
    c.embed_out = must_f64("embed_out");
    c.l0_out = must_f64("l0_out");
    c.l3_out = must_f64("l3_out");
    c.l30_out = must_f64("l30_out");
    c.prune_norm_out = must_f64("prune_last_norm_out");
    c.unpruned_norm_out = must_f64("unpruned_norm_out");
    c.prune_logits = must_f64("prune_last_readout_logits");
    c.unpruned_logits = must_f64("unpruned_readout_logits");
    return c;
}

struct EceItem {
    std::string id;
    std::string question_type;
    int option_count = 2;
    int label = 0;
    std::vector<int32_t> tokens;
    std::vector<int32_t> cu_seqlens;
    std::vector<int32_t> markers;
};

struct EceDataset {
    double temperature = 1.3302962111834522;
    std::vector<EceItem> items;
};

[[nodiscard]] EceDataset load_ece_dataset(const std::filesystem::path& path) {
    EceDataset ds;
    std::ifstream ifs(path);
    EXPECT_TRUE(ifs.is_open()) << "Failed to open ECE dataset: " << path;
    if (!ifs.is_open()) {
        return ds;
    }
    const nlohmann::json doc = nlohmann::json::parse(ifs);
    ds.temperature = doc.at("temperature").get<double>();
    for (const auto& it : doc.at("items")) {
        EceItem item;
        item.id = it.at("id").get<std::string>();
        item.question_type = it.at("question_type").get<std::string>();
        item.option_count = it.at("option_count").get<int>();
        item.label = it.at("label").get<int>();
        item.tokens = it.at("tokens").get<std::vector<int32_t>>();
        item.cu_seqlens = it.at("cu_seqlens").get<std::vector<int32_t>>();
        item.markers = it.at("marker_offsets").get<std::vector<int32_t>>();
        ds.items.push_back(std::move(item));
    }
    return ds;
}

[[nodiscard]] std::vector<double> calibrated_probs(std::span<const float> logits, int k,
                                                   double temp) {
    double max_s = -1.0e300;
    std::vector<double> p(static_cast<size_t>(k));
    for (int i = 0; i < k; ++i) {
        const double s = static_cast<double>(logits[static_cast<size_t>(i)]) / temp;
        p[static_cast<size_t>(i)] = s;
        max_s = std::max(max_s, s);
    }
    double sum = 0.0;
    for (int i = 0; i < k; ++i) {
        p[static_cast<size_t>(i)] = std::exp(p[static_cast<size_t>(i)] - max_s);
        sum += p[static_cast<size_t>(i)];
    }
    for (int i = 0; i < k; ++i) {
        p[static_cast<size_t>(i)] /= sum;
    }
    return p;
}

struct EceReport {
    double ece_ref = 0.0;
    double ece_got = 0.0;
    double delta_ece = 0.0;
    double mean_abs_dp = 0.0;
    double max_abs_dp = 0.0;
    double top1_agreement = 0.0;
    double score_mae = 0.0;
    double delta_brier = 0.0;
};

[[nodiscard]] EceReport compute_ece_report(const EceDataset& ds,
                                           const std::vector<std::vector<float>>& ref_logits,
                                           const std::vector<std::vector<float>>& got_logits) {
    constexpr int kBins = 15;
    auto calc_ece_and_brier = [&](const std::vector<std::vector<float>>& all_logits,
                                  double& out_brier) {
        std::array<double, kBins> bin_conf{};
        std::array<double, kBins> bin_acc{};
        std::array<int, kBins> bin_cnt{};
        double brier_sum = 0.0;
        const size_t n = ds.items.size();
        for (size_t i = 0U; i < n; ++i) {
            const EceItem& item = ds.items[i];
            const auto probs = calibrated_probs(all_logits[i], item.option_count, ds.temperature);
            double conf = 0.0;
            double acc = 0.0;
            if (item.question_type == "noul") {
                conf = probs[1];
                acc = (item.label == 1) ? 1.0 : 0.0;
                const double diff = conf - acc;
                brier_sum += diff * diff;
            } else {
                int pred = 0;
                for (int c = 1; c < item.option_count; ++c) {
                    if (probs[static_cast<size_t>(c)] > probs[static_cast<size_t>(pred)]) {
                        pred = c;
                    }
                }
                conf = probs[static_cast<size_t>(pred)];
                acc = (pred == item.label) ? 1.0 : 0.0;
                for (int c = 0; c < item.option_count; ++c) {
                    const double y = (c == item.label) ? 1.0 : 0.0;
                    const double d = probs[static_cast<size_t>(c)] - y;
                    brier_sum += d * d;
                }
            }
            int b = static_cast<int>(conf * static_cast<double>(kBins));
            b = std::clamp(b, 0, kBins - 1);
            bin_conf[static_cast<size_t>(b)] += conf;
            bin_acc[static_cast<size_t>(b)] += acc;
            bin_cnt[static_cast<size_t>(b)] += 1;
        }
        double ece = 0.0;
        for (int b = 0; b < kBins; ++b) {
            const int cnt = bin_cnt[static_cast<size_t>(b)];
            if (cnt > 0) {
                ece += (static_cast<double>(cnt) / static_cast<double>(n)) *
                       std::fabs((bin_acc[static_cast<size_t>(b)] / cnt) -
                                 (bin_conf[static_cast<size_t>(b)] / cnt));
            }
        }
        out_brier = brier_sum / static_cast<double>(n);
        return ece;
    };

    EceReport rep{};
    double brier_ref = 0.0;
    double brier_got = 0.0;
    rep.ece_ref = calc_ece_and_brier(ref_logits, brier_ref);
    rep.ece_got = calc_ece_and_brier(got_logits, brier_got);
    rep.delta_ece = std::fabs(rep.ece_got - rep.ece_ref);
    rep.delta_brier = brier_got - brier_ref;

    double abs_dp_sum = 0.0;
    size_t prob_count = 0U;
    size_t top1_ok = 0U;
    double score_err_sum = 0.0;
    size_t score_cnt = 0U;

    for (size_t i = 0U; i < ds.items.size(); ++i) {
        const EceItem& item = ds.items[i];
        const auto pr = calibrated_probs(ref_logits[i], item.option_count, ds.temperature);
        const auto pg = calibrated_probs(got_logits[i], item.option_count, ds.temperature);
        for (int c = 0; c < item.option_count; ++c) {
            const double d = std::fabs(pg[static_cast<size_t>(c)] - pr[static_cast<size_t>(c)]);
            abs_dp_sum += d;
            rep.max_abs_dp = std::max(rep.max_abs_dp, d);
            ++prob_count;
        }
        if (argmax_k(ref_logits[i], item.option_count) ==
            argmax_k(got_logits[i], item.option_count)) {
            ++top1_ok;
        }
        if (item.question_type == "score") {
            double sr = 0.0;
            double sg = 0.0;
            for (int c = 0; c < item.option_count; ++c) {
                sr += static_cast<double>(c) * pr[static_cast<size_t>(c)];
                sg += static_cast<double>(c) * pg[static_cast<size_t>(c)];
            }
            score_err_sum += std::fabs(sg - sr);
            ++score_cnt;
        }
    }
    rep.mean_abs_dp = abs_dp_sum / static_cast<double>(std::max<size_t>(1U, prob_count));
    rep.top1_agreement =
        100.0 * static_cast<double>(top1_ok) / static_cast<double>(ds.items.size());
    rep.score_mae = score_err_sum / static_cast<double>(std::max<size_t>(1U, score_cnt));
    return rep;
}

[[nodiscard]] std::pair<double, double> benchmark_p50_p95_ms(PplxDecider4bRunner& runner,
                                                             const core::ClassifyRunInput& input,
                                                             int warmup = 3, int iters = 15,
                                                             bool prune_last = true) {
    std::vector<float> logits;
    for (int i = 0; i < warmup; ++i) {
        const warp_status_t st = prune_last
                                     ? runner.run_classify(input, logits)
                                     : runner.run_classify_ext(input, logits, nullptr, false);
        EXPECT_EQ(st, WARP_OK);
    }
    std::vector<double> times_ms;
    times_ms.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        const warp_status_t st = prune_last
                                     ? runner.run_classify(input, logits)
                                     : runner.run_classify_ext(input, logits, nullptr, false);
        const auto t1 = std::chrono::steady_clock::now();
        EXPECT_EQ(st, WARP_OK);
        times_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(times_ms.begin(), times_ms.end());
    const double p50 = times_ms[times_ms.size() / 2U];
    const size_t p95_idx =
        std::min(times_ms.size() - 1U, static_cast<size_t>(std::ceil(0.95 * times_ms.size())) - 1U);
    return {p50, times_ms[p95_idx]};
}

// =========================================================================
// 1. Negative Controls & Input Bounds Validation
// =========================================================================
TEST(PplxDeciderRunnerGpu, NegativeControlsAndBoundsValidation) {
    PplxDecider4bOptions null_opts{};
    null_opts.model_path = warp_model_path().string();
    null_opts.runtime = nullptr;
    EXPECT_FALSE(create_pplx_decider_4b_engine(null_opts).ok());

    auto rt = create_test_runtime();
    ASSERT_NE(rt, nullptr);

    PplxDecider4bOptions missing_opts{};
    missing_opts.model_path = "/nonexistent/pplx-decider-missing.warp";
    missing_opts.runtime = rt.get();
    EXPECT_FALSE(create_pplx_decider_4b_engine(missing_opts).ok());

    PplxDecider4bOptions opts{};
    opts.model_path = warp_model_path().string();
    opts.runtime = rt.get();
    opts.max_context_tokens = 1024U;
    opts.disable_cuda_graphs = true;
    auto runner_res = PplxDecider4bRunner::create(opts);
    ASSERT_TRUE(runner_res.ok()) << runner_res.error;
    PplxDecider4bRunner& runner = **runner_res.value;

    EXPECT_EQ(runner.weights().loaded_visual_tensors(), 0U);
    EXPECT_NE(runner.weight_arena(), nullptr);

    std::vector<float> logits;
    const std::array<int32_t, 4U> good_toks = {1, 2, 3, 4};
    const std::array<int32_t, 4U> oob_toks = {1, 2, 248320, 4};
    const std::array<int32_t, 2U> good_cu = {0, 4};
    const std::array<int32_t, 1U> good_m = {3};

    // Empty tokens / OOB token ID
    EXPECT_EQ(runner.run_classify({.mode = WARP_CLASSIFY_MODE_SEPARATE,
                                   .tokens = {},
                                   .seq_offsets = good_cu,
                                   .seg_lengths = {},
                                   .markers = good_m},
                                  logits),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(runner.run_classify({.mode = WARP_CLASSIFY_MODE_SEPARATE,
                                   .tokens = oob_toks,
                                   .seq_offsets = good_cu,
                                   .seg_lengths = {},
                                   .markers = good_m},
                                  logits),
              WARP_ERR_INVALID_ARG);

    // OOB marker (< 0, >= T, empty)
    const std::array<int32_t, 1U> oob_hi = {4};
    const std::array<int32_t, 1U> oob_lo = {-1};
    EXPECT_EQ(runner.run_classify({.mode = WARP_CLASSIFY_MODE_SEPARATE,
                                   .tokens = good_toks,
                                   .seq_offsets = good_cu,
                                   .seg_lengths = {},
                                   .markers = oob_hi},
                                  logits),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(runner.run_classify({.mode = WARP_CLASSIFY_MODE_SEPARATE,
                                   .tokens = good_toks,
                                   .seq_offsets = good_cu,
                                   .seg_lengths = {},
                                   .markers = oob_lo},
                                  logits),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(runner.run_classify({.mode = WARP_CLASSIFY_MODE_SEPARATE,
                                   .tokens = good_toks,
                                   .seq_offsets = good_cu,
                                   .seg_lengths = {},
                                   .markers = {}},
                                  logits),
              WARP_ERR_INVALID_ARG);

    // Non-monotonic / zero-length cu_seqlens
    const std::array<int32_t, 3U> non_mono = {0, 3, 2};
    const std::array<int32_t, 3U> zero_seq = {0, 2, 2};
    EXPECT_EQ(runner.run_classify({.mode = WARP_CLASSIFY_MODE_SEPARATE,
                                   .tokens = good_toks,
                                   .seq_offsets = non_mono,
                                   .seg_lengths = {},
                                   .markers = good_m},
                                  logits),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(runner.run_classify({.mode = WARP_CLASSIFY_MODE_SEPARATE,
                                   .tokens = good_toks,
                                   .seq_offsets = zero_seq,
                                   .seg_lengths = {},
                                   .markers = good_m},
                                  logits),
              WARP_ERR_INVALID_ARG);

    // T > max_context_tokens (1025 > 1024)
    const std::vector<int32_t> too_long(1025U, 1);
    const std::array<int32_t, 2U> long_cu = {0, 1025};
    EXPECT_EQ(runner.run_classify({.mode = WARP_CLASSIFY_MODE_SEPARATE,
                                   .tokens = too_long,
                                   .seq_offsets = long_cu,
                                   .seg_lengths = {},
                                   .markers = good_m},
                                  logits),
              WARP_ERR_INVALID_ARG);

    // Invalid isolated segments (sum != T, zero segment, unit with < 2 segments)
    const std::array<int32_t, 2U> iso_off = {0, 2};
    const std::array<int32_t, 2U> iso_bad_sum = {2, 3};
    const std::array<int32_t, 2U> iso_zero = {4, 0};
    const std::array<int32_t, 2U> iso_one_off = {0, 1};
    const std::array<int32_t, 1U> iso_one_seg = {4};
    EXPECT_EQ(runner.run_classify({.mode = WARP_CLASSIFY_MODE_ISOLATED,
                                   .tokens = good_toks,
                                   .seq_offsets = iso_off,
                                   .seg_lengths = iso_bad_sum,
                                   .markers = good_m},
                                  logits),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(runner.run_classify({.mode = WARP_CLASSIFY_MODE_ISOLATED,
                                   .tokens = good_toks,
                                   .seq_offsets = iso_off,
                                   .seg_lengths = iso_zero,
                                   .markers = good_m},
                                  logits),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(runner.run_classify({.mode = WARP_CLASSIFY_MODE_ISOLATED,
                                   .tokens = good_toks,
                                   .seq_offsets = iso_one_off,
                                   .seg_lengths = iso_one_seg,
                                   .markers = good_m},
                                  logits),
              WARP_ERR_INVALID_ARG);

    // Parked weights guard
    runner.on_weights_parked();
    EXPECT_EQ(runner.run_classify({.mode = WARP_CLASSIFY_MODE_SEPARATE,
                                   .tokens = good_toks,
                                   .seq_offsets = good_cu,
                                   .seg_lengths = {},
                                   .markers = good_m},
                                  logits),
              WARP_ERR_BUSY);
    EXPECT_EQ(runner.on_weights_reactivated(), WARP_OK);
    EXPECT_EQ(rt->scratch_arena().used_bytes(), 0ULL);
    EXPECT_EQ(rt->scratch_arena().encoder_mapped_pages(), 0U);
}

// =========================================================================
// 2. Full Golden Parity (All 5 Cases): Safetensors BF16 & .warp NVFP4+FP8
// =========================================================================
TEST(PplxDeciderRunnerGpu, GoldenParityAllFiveCasesDualLoadersAndPruneLast) {
    auto pkg_res = GoldenPackage::open(golden_runner_dir());
    ASSERT_TRUE(pkg_res.ok()) << pkg_res.error;
    const GoldenPackage& pkg = *pkg_res.value;

    const std::vector<GoldenCaseData> cases = {
        load_golden_case(pkg, "case1_short_sep", false),
        load_golden_case(pkg, "case1b_noul_sep", false),
        load_golden_case(pkg, "case2_multi_sep", false),
        load_golden_case(pkg, "case3_multi_iso", true),
        load_golden_case(pkg, "case4_choice_255", false),
    };
    ASSERT_FALSE(HasFailure());

    auto rt = create_test_runtime();
    ASSERT_NE(rt, nullptr);

    // ---- A. .warp NVFP4_PLANES + FP8 runner parity vs HF golden ----
    {
        PplxDecider4bOptions opts{};
        opts.model_path = warp_model_path().string();
        opts.runtime = rt.get();
        opts.max_context_tokens = 8192U;
        opts.disable_cuda_graphs = false;
        auto runner_res = PplxDecider4bRunner::create(opts);
        ASSERT_TRUE(runner_res.ok()) << runner_res.error;
        PplxDecider4bRunner& runner = **runner_res.value;
        EXPECT_EQ(runner.weights().loaded_visual_tensors(), 0U);
        EXPECT_NEAR(runner.spec().readout_temperature, 1.3302962111834522, 1.0e-12);

        for (const GoldenCaseData& tc : cases) {
            poison_transient_scratch(*rt, 0x5AU);
            std::vector<float> logits_warp(tc.markers.size() * kNumClasses,
                                           std::numeric_limits<float>::quiet_NaN());
            ASSERT_EQ(runner.run_classify(tc.as_input(), logits_warp), WARP_OK)
                << ".warp failed on " << tc.prefix;
            for (const float v : logits_warp) {
                ASSERT_TRUE(std::isfinite(v)) << tc.prefix;
            }

            const auto m_log = compute_metrics(tc.prune_logits, f32_to_f64(logits_warp));
            std::cout << "[.warp Golden] " << tc.prefix << " logits_rel=" << m_log.rel_l2_err
                      << " logits_cos=" << std::setprecision(7) << m_log.cosine_similarity << "\n";
            EXPECT_GT(m_log.cosine_similarity, 0.998) << tc.prefix;

            for (size_t q = 0U; q < tc.markers.size(); ++q) {
                const int k = tc.option_counts[q];
                const auto ref_slice =
                    std::span<const double>(tc.prune_logits).subspan(q * kNumClasses, kNumClasses);
                const auto got_slice =
                    std::span<const float>(logits_warp).subspan(q * kNumClasses, kNumClasses);
                EXPECT_EQ(argmax_k(got_slice, k), argmax_k_f64(ref_slice, k))
                    << ".warp top-1 mismatch on " << tc.prefix << " q=" << q;
            }
        }
        EXPECT_GT(runner.captured_graph_count(), 0U);
        EXPECT_EQ(rt->scratch_arena().used_bytes(), 0ULL);
        EXPECT_EQ(rt->scratch_arena().encoder_mapped_pages(), 0U);
    }

    // ---- B. Safetensors BF16 runner parity vs HF golden ----
    const std::filesystem::path hf_dir = hf_snapshot_dir();
    std::error_code ec;
    if (!std::filesystem::is_directory(hf_dir, ec)) {
        GTEST_SKIP() << "HF snapshot directory not found: " << hf_dir
                     << " (set WARP_PPLX_HF_DIR to override)";
    }
    {
        PplxDecider4bOptions opts{};
        opts.model_path = hf_dir.string();
        opts.runtime = rt.get();
        opts.max_context_tokens = 8192U;
        opts.disable_cuda_graphs = false;
        auto runner_res = PplxDecider4bRunner::create(opts);
        ASSERT_TRUE(runner_res.ok()) << runner_res.error;
        PplxDecider4bRunner& runner = **runner_res.value;
        EXPECT_EQ(runner.weights().loaded_visual_tensors(), 0U);
        EXPECT_NEAR(runner.spec().readout_temperature, 1.3302962111834522, 1.0e-12);

        for (const GoldenCaseData& tc : cases) {
            poison_transient_scratch(*rt);
            std::vector<double> got_embed;
            std::unordered_map<int, std::vector<double>> got_layers;
            std::vector<double> got_norm;
            PplxTraceHooks hooks{};
            hooks.on_embed = [&](const __nv_bfloat16* hbf16, int64_t r) {
                got_embed = download_bf16_f64(hbf16, static_cast<size_t>(r * kHiddenSize));
            };
            hooks.on_layer_out = [&](int l, const __nv_bfloat16* hbf16, int64_t r) {
                if (l == 0 || l == 3 || l == 30) {
                    got_layers[l] = download_bf16_f64(hbf16, static_cast<size_t>(r * kHiddenSize));
                }
            };
            hooks.on_final_norm = [&](const __nv_bfloat16* norm_bf16, int64_t nq) {
                got_norm = download_bf16_f64(norm_bf16, static_cast<size_t>(nq * kHiddenSize));
            };

            // Anti-zeroing sentinel on output host buffer.
            std::vector<float> logits_pruned(tc.markers.size() * kNumClasses,
                                             std::numeric_limits<float>::quiet_NaN());
            ASSERT_EQ(runner.run_classify_ext(tc.as_input(), logits_pruned, &hooks, true), WARP_OK)
                << "BF16 failed on " << tc.prefix;
            for (const float v : logits_pruned) {
                ASSERT_TRUE(std::isfinite(v)) << tc.prefix;
            }

            const auto m_emb = compute_metrics(tc.embed_out, got_embed);
            const auto m_l0 = compute_metrics(tc.l0_out, got_layers[0]);
            const auto m_l3 = compute_metrics(tc.l3_out, got_layers[3]);
            const auto m_l30 = compute_metrics(tc.l30_out, got_layers[30]);
            const auto m_norm = compute_metrics(tc.prune_norm_out, got_norm);
            const auto m_log = compute_metrics(tc.prune_logits, f32_to_f64(logits_pruned));

            std::cout << "[BF16 Golden] " << tc.prefix << " embed_rel=" << m_emb.rel_l2_err
                      << " l0_rel=" << m_l0.rel_l2_err << " l3_rel=" << m_l3.rel_l2_err
                      << " l30_rel=" << m_l30.rel_l2_err << " norm_rel=" << m_norm.rel_l2_err
                      << " logits_rel=" << m_log.rel_l2_err
                      << " logits_cos=" << std::setprecision(7) << m_log.cosine_similarity << "\n";

            EXPECT_LT(m_emb.rel_l2_err, 1.0e-5) << tc.prefix;
            EXPECT_GT(m_l0.cosine_similarity, 0.9999) << tc.prefix;
            EXPECT_GT(m_l3.cosine_similarity, 0.9999) << tc.prefix;
            // On case4_choice_255 (T=4690, 255 repetitive boilerplate options), even PyTorch's
            // own SDPA backends (sdpa_math vs sdpa_eff) exhibit BF16 rounding amplification on
            // non-marker boilerplate rows at l30 (444 rows > 0.05 rel_l2, worst row 2845 = 0.973),
            // while the decision marker row and 255-class readout logits stay rock-solid.
            for (const int32_t mk : tc.markers) {
                const auto m_l30_mk = compute_metrics(
                    std::span<const double>(tc.l30_out)
                        .subspan(static_cast<size_t>(mk) * kHiddenSize, kHiddenSize),
                    std::span<const double>(got_layers[30])
                        .subspan(static_cast<size_t>(mk) * kHiddenSize, kHiddenSize));
                EXPECT_GT(m_l30_mk.cosine_similarity, 0.9998) << tc.prefix << " marker=" << mk;
                EXPECT_LT(m_l30_mk.rel_l2_err, 0.025) << tc.prefix << " marker=" << mk;
            }
            if (tc.tokens.size() <= 1024U) {
                EXPECT_GT(m_l30.cosine_similarity, 0.9995) << tc.prefix;
            } else {
                EXPECT_GT(m_l30.cosine_similarity, 0.995) << tc.prefix;
            }
            EXPECT_GT(m_norm.cosine_similarity, 0.9998) << tc.prefix;
            EXPECT_GT(m_log.cosine_similarity, 0.9999) << tc.prefix;
            EXPECT_LT(m_log.rel_l2_err, 0.015) << tc.prefix;

            for (size_t q = 0U; q < tc.markers.size(); ++q) {
                const int k = tc.option_counts[q];
                const auto ref_slice =
                    std::span<const double>(tc.prune_logits).subspan(q * kNumClasses, kNumClasses);
                const auto got_slice =
                    std::span<const float>(logits_pruned).subspan(q * kNumClasses, kNumClasses);
                EXPECT_EQ(argmax_k(got_slice, k), argmax_k_f64(ref_slice, k))
                    << "BF16 top-1 mismatch on " << tc.prefix << " q=" << q;
            }

            // Layer-31 prune_last vs unpruned equivalence.
            std::vector<float> logits_unpruned(tc.markers.size() * kNumClasses,
                                               std::numeric_limits<float>::quiet_NaN());
            ASSERT_EQ(runner.run_classify_ext(tc.as_input(), logits_unpruned, nullptr, false),
                      WARP_OK);
            const auto m_pvsu =
                compute_metrics(f32_to_f64(logits_unpruned), f32_to_f64(logits_pruned));
            EXPECT_LT(m_pvsu.rel_l2_err, 1.0e-3)
                << "prune_last vs unpruned diverged on " << tc.prefix;

            // CUDA Graph replay vs eager parity (short single-question cases).
            poison_transient_scratch(*rt, 0xABU);
            std::vector<float> logits_graph(tc.markers.size() * kNumClasses,
                                            std::numeric_limits<float>::quiet_NaN());
            ASSERT_EQ(runner.run_classify(tc.as_input(), logits_graph), WARP_OK);
            const auto m_g = compute_metrics(f32_to_f64(logits_pruned), f32_to_f64(logits_graph));
            EXPECT_LT(m_g.rel_l2_err, 1.0e-5) << "BF16 graph vs eager diverged on " << tc.prefix;
        }
        EXPECT_EQ(rt->scratch_arena().used_bytes(), 0ULL);
        EXPECT_EQ(rt->scratch_arena().encoder_mapped_pages(), 0U);
    }
}

// =========================================================================
// 3. Calibration Gate |ΔECE| < 0.015 on 360-Question Dataset
// =========================================================================
TEST(PplxDeciderRunnerGpu, CalibrationDeltaEceGate360Questions) {
    const std::filesystem::path hf_dir = hf_snapshot_dir();
    std::error_code ec;
    if (!std::filesystem::is_directory(hf_dir, ec)) {
        GTEST_SKIP() << "HF snapshot directory not found: " << hf_dir
                     << " (set WARP_PPLX_HF_DIR to override)";
    }

    const EceDataset ds = load_ece_dataset(ece_dataset_path());
    ASSERT_EQ(ds.items.size(), 360U);

    auto rt = create_test_runtime();
    ASSERT_NE(rt, nullptr);

    std::vector<std::vector<float>> bf16_logits(ds.items.size());
    {
        PplxDecider4bOptions opts{};
        opts.model_path = hf_dir.string();
        opts.runtime = rt.get();
        opts.max_context_tokens = 4096U;
        auto runner_res = PplxDecider4bRunner::create(opts);
        ASSERT_TRUE(runner_res.ok()) << runner_res.error;
        PplxDecider4bRunner& runner = **runner_res.value;
        for (size_t i = 0U; i < ds.items.size(); ++i) {
            const EceItem& item = ds.items[i];
            ASSERT_EQ(runner.run_classify({.mode = WARP_CLASSIFY_MODE_SEPARATE,
                                           .tokens = item.tokens,
                                           .seq_offsets = item.cu_seqlens,
                                           .seg_lengths = {},
                                           .markers = item.markers},
                                          bf16_logits[i]),
                      WARP_OK)
                << "BF16 failed on item " << item.id;
        }
    }

    std::vector<std::vector<float>> warp_logits(ds.items.size());
    {
        PplxDecider4bOptions opts{};
        opts.model_path = warp_model_path().string();
        opts.runtime = rt.get();
        opts.max_context_tokens = 4096U;
        auto runner_res = PplxDecider4bRunner::create(opts);
        ASSERT_TRUE(runner_res.ok()) << runner_res.error;
        PplxDecider4bRunner& runner = **runner_res.value;
        for (size_t i = 0U; i < ds.items.size(); ++i) {
            const EceItem& item = ds.items[i];
            ASSERT_EQ(runner.run_classify({.mode = WARP_CLASSIFY_MODE_SEPARATE,
                                           .tokens = item.tokens,
                                           .seq_offsets = item.cu_seqlens,
                                           .seg_lengths = {},
                                           .markers = item.markers},
                                          warp_logits[i]),
                      WARP_OK)
                << ".warp failed on item " << item.id;
        }
    }

    const EceReport rep = compute_ece_report(ds, bf16_logits, warp_logits);
    std::cout << "[ECE 360-Q Gate] ece_bf16=" << rep.ece_ref << " ece_warp=" << rep.ece_got
              << " |dECE|=" << rep.delta_ece << " mean|dp|=" << rep.mean_abs_dp
              << " max|dp|=" << rep.max_abs_dp << " top1_agree=" << rep.top1_agreement << "%"
              << " score_mae=" << rep.score_mae << " dBrier=" << rep.delta_brier << "\n";

    EXPECT_LT(rep.delta_ece, kEceGateLimit);
    EXPECT_GT(rep.top1_agreement, 95.0);
}

// =========================================================================
// 4. Stateless Isolation Across 32K Context + Multi-Unit Isolated + 255 Opts
// =========================================================================
TEST(PplxDeciderRunnerGpu, StatelessIsolation32kAndZeroLeakAccounting) {
    auto pkg_res = GoldenPackage::open(golden_runner_dir());
    ASSERT_TRUE(pkg_res.ok()) << pkg_res.error;
    const GoldenCaseData case_a = load_golden_case(*pkg_res.value, "case1_short_sep", false);
    const GoldenCaseData case_iso = load_golden_case(*pkg_res.value, "case3_multi_iso", true);
    const GoldenCaseData case_255 = load_golden_case(*pkg_res.value, "case4_choice_255", false);

    auto rt = create_test_runtime();
    ASSERT_NE(rt, nullptr);

    PplxDecider4bOptions opts{};
    opts.model_path = warp_model_path().string();
    opts.runtime = rt.get();
    opts.max_context_tokens = 32768U;
    auto facade_res = create_pplx_decider_4b_engine(opts);
    ASSERT_TRUE(facade_res.ok()) << facade_res.error;
    core::ClassifyModelFacade& engine = **facade_res.value;

    const size_t pages_before = rt->reservoir().in_use_pages();
    EXPECT_EQ(rt->scratch_arena().encoder_mapped_pages(), 0U);
    EXPECT_EQ(rt->scratch_arena().used_bytes(), 0ULL);

    // 1. Request A (initial, with sentinel-poisoned scratch)
    poison_transient_scratch(*rt, 0xA5U);
    std::vector<float> logits_a1(kNumClasses, std::numeric_limits<float>::quiet_NaN());
    ASSERT_EQ(engine.run_classify(case_a.as_input(), logits_a1), WARP_OK);
    EXPECT_EQ(rt->scratch_arena().used_bytes(), 0ULL);
    EXPECT_EQ(rt->scratch_arena().encoder_mapped_pages(), 0U);
    EXPECT_EQ(rt->reservoir().in_use_pages(), pages_before);

    // 2. Request B0: Multi-unit isolated batch (2 units concatenated)
    std::vector<int32_t> multi_iso_toks = case_iso.tokens;
    multi_iso_toks.insert(multi_iso_toks.end(), case_iso.tokens.begin(), case_iso.tokens.end());
    const int32_t unit_segs = static_cast<int32_t>(case_iso.seg_lengths.size());
    const std::array<int32_t, 3U> multi_iso_off = {0, unit_segs, 2 * unit_segs};
    std::vector<int32_t> multi_iso_segs = case_iso.seg_lengths;
    multi_iso_segs.insert(multi_iso_segs.end(), case_iso.seg_lengths.begin(),
                          case_iso.seg_lengths.end());
    std::vector<int32_t> multi_iso_mk = case_iso.markers;
    for (const int32_t m : case_iso.markers) {
        multi_iso_mk.push_back(m + static_cast<int32_t>(case_iso.tokens.size()));
    }
    std::vector<float> logits_miso;
    ASSERT_EQ(engine.run_classify({.mode = WARP_CLASSIFY_MODE_ISOLATED,
                                   .tokens = multi_iso_toks,
                                   .seq_offsets = multi_iso_off,
                                   .seg_lengths = multi_iso_segs,
                                   .markers = multi_iso_mk},
                                  logits_miso),
              WARP_OK);
    ASSERT_EQ(logits_miso.size(), multi_iso_mk.size() * kNumClasses);
    // Both identical isolated units must agree closely (unit 0 vs unit 1).
    const size_t unit_logits = case_iso.markers.size() * kNumClasses;
    const auto m_units = compute_metrics(
        f32_to_f64(std::span<const float>(logits_miso).subspan(0U, unit_logits)),
        f32_to_f64(std::span<const float>(logits_miso).subspan(unit_logits, unit_logits)));
    EXPECT_LT(m_units.rel_l2_err, 1.0e-4);

    // 3. Request B1: 255-option prompt (T = 4690)
    std::vector<float> logits_255;
    ASSERT_EQ(engine.run_classify(case_255.as_input(), logits_255), WARP_OK);
    EXPECT_EQ(rt->scratch_arena().used_bytes(), 0ULL);
    EXPECT_EQ(rt->scratch_arena().encoder_mapped_pages(), 0U);
    EXPECT_EQ(rt->reservoir().in_use_pages(), pages_before);

    // 4. Request B2: Full 32,768-token context exercising elastic ScopedEncoderBorrow overflow.
    std::vector<int32_t> tok_32k(32768U);
    for (size_t i = 0U; i < tok_32k.size(); ++i) {
        tok_32k[i] = case_a.tokens[i % case_a.tokens.size()];
    }
    const std::array<int32_t, 2U> cu_32k = {0, 32768};
    const std::array<int32_t, 1U> m_32k = {32767};
    std::vector<float> logits_32k(kNumClasses, std::numeric_limits<float>::quiet_NaN());
    ASSERT_EQ(engine.run_classify({.mode = WARP_CLASSIFY_MODE_SEPARATE,
                                   .tokens = tok_32k,
                                   .seq_offsets = cu_32k,
                                   .seg_lengths = {},
                                   .markers = m_32k},
                                  logits_32k),
              WARP_OK);
    ASSERT_EQ(logits_32k.size(), static_cast<size_t>(kNumClasses));
    for (const float v : logits_32k) {
        EXPECT_TRUE(std::isfinite(v));
    }
    EXPECT_EQ(rt->scratch_arena().used_bytes(), 0ULL);
    EXPECT_EQ(rt->scratch_arena().encoder_mapped_pages(), 0U);
    EXPECT_EQ(rt->reservoir().in_use_pages(), pages_before);

    // 5. Request A (repeat, with different scratch poison) -> BIT-IDENTICAL (0.0 diff) FP32 logits.
    poison_transient_scratch(*rt, 0x3CU);
    std::vector<float> logits_a2(kNumClasses, std::numeric_limits<float>::quiet_NaN());
    ASSERT_EQ(engine.run_classify(case_a.as_input(), logits_a2), WARP_OK);
    ASSERT_EQ(logits_a1.size(), logits_a2.size());
    if (std::memcmp(logits_a1.data(), logits_a2.data(), logits_a1.size() * sizeof(float)) != 0) {
        const auto m_iso = compute_metrics(f32_to_f64(logits_a1), f32_to_f64(logits_a2));
        std::cout << "[StatelessIso DIFF] rel_l2=" << m_iso.rel_l2_err
                  << " max_abs=" << m_iso.max_abs_err << " a1[0]=" << logits_a1[0]
                  << " a2[0]=" << logits_a2[0] << "\n";
    }
    EXPECT_EQ(std::memcmp(logits_a1.data(), logits_a2.data(), logits_a1.size() * sizeof(float)), 0)
        << "Stateless isolation violated: Request A changed after 32K + 255-opt requests";
    EXPECT_EQ(rt->scratch_arena().used_bytes(), 0ULL);
    EXPECT_EQ(rt->scratch_arena().encoder_mapped_pages(), 0U);
    EXPECT_EQ(rt->reservoir().in_use_pages(), pages_before);
}

// =========================================================================
// 5. Fast All-Path Smoke Test (Exercises Graph, Eager, Isolated, Chunked,
//    and PruneLast for compute-sanitizer memcheck / initcheck)
// =========================================================================
TEST(PplxDeciderRunnerGpu, SanitizerSmokeSeparateIsolatedGraphAndPruneLast) {
    auto pkg_res = GoldenPackage::open(golden_runner_dir());
    ASSERT_TRUE(pkg_res.ok()) << pkg_res.error;
    const GoldenCaseData case_noul = load_golden_case(*pkg_res.value, "case1b_noul_sep", false);
    const GoldenCaseData case_iso = load_golden_case(*pkg_res.value, "case3_multi_iso", true);

    auto rt = create_test_runtime();
    ASSERT_NE(rt, nullptr);

    PplxDecider4bOptions opts{};
    opts.model_path = warp_model_path().string();
    opts.runtime = rt.get();
    opts.max_context_tokens = 2048U;
    auto runner_res = PplxDecider4bRunner::create(opts);
    ASSERT_TRUE(runner_res.ok()) << runner_res.error;
    PplxDecider4bRunner& runner = **runner_res.value;

    // 1. Short prompt CUDA Graph capture + replay (with poisoned scratch + NaN output sentinel)
    poison_transient_scratch(*rt, 0xC3U);
    std::vector<float> logits_g1(kNumClasses, std::numeric_limits<float>::quiet_NaN());
    ASSERT_EQ(runner.run_classify(case_noul.as_input(), logits_g1), WARP_OK);
    poison_transient_scratch(*rt, 0x5AU);
    std::vector<float> logits_g2(kNumClasses, std::numeric_limits<float>::quiet_NaN());
    ASSERT_EQ(runner.run_classify(case_noul.as_input(), logits_g2), WARP_OK);
    EXPECT_EQ(std::memcmp(logits_g1.data(), logits_g2.data(), logits_g1.size() * sizeof(float)), 0);

    // 2. Eager unpruned Layer 31 check (pruned uses W8A16/W4A16 on num_q=1 vs W8A8/W4A4 on T=82,
    //    so verify high cosine and identical top-1; exact BF16 equivalence < 1e-3 is checked above).
    std::vector<float> logits_unpruned(kNumClasses, std::numeric_limits<float>::quiet_NaN());
    ASSERT_EQ(runner.run_classify_ext(case_noul.as_input(), logits_unpruned, nullptr, false),
              WARP_OK);
    const auto m_wp = compute_metrics(f32_to_f64(logits_g1), f32_to_f64(logits_unpruned));
    EXPECT_GT(m_wp.cosine_similarity, 0.9995);
    EXPECT_EQ(argmax_k(logits_g1, case_noul.option_counts[0]),
              argmax_k(logits_unpruned, case_noul.option_counts[0]));

    // 3. Single-unit isolated fast path (zero-copy d_prev_idx)
    std::vector<float> logits_iso;
    ASSERT_EQ(runner.run_classify(case_iso.as_input(), logits_iso), WARP_OK);
    ASSERT_EQ(logits_iso.size(), case_iso.markers.size() * kNumClasses);

    // 4. Multi-unit isolated chunked path (exercises chunked GDN, Full Attn, MLP, and L31)
    std::vector<int32_t> multi_toks = case_iso.tokens;
    multi_toks.insert(multi_toks.end(), case_iso.tokens.begin(), case_iso.tokens.end());
    const int32_t nsegs = static_cast<int32_t>(case_iso.seg_lengths.size());
    const std::array<int32_t, 3U> multi_off = {0, nsegs, 2 * nsegs};
    std::vector<int32_t> multi_segs = case_iso.seg_lengths;
    multi_segs.insert(multi_segs.end(), case_iso.seg_lengths.begin(), case_iso.seg_lengths.end());
    std::vector<int32_t> multi_mk = case_iso.markers;
    for (const int32_t m : case_iso.markers) {
        multi_mk.push_back(m + static_cast<int32_t>(case_iso.tokens.size()));
    }
    std::vector<float> logits_miso;
    ASSERT_EQ(runner.run_classify({.mode = WARP_CLASSIFY_MODE_ISOLATED,
                                   .tokens = multi_toks,
                                   .seq_offsets = multi_off,
                                   .seg_lengths = multi_segs,
                                   .markers = multi_mk},
                                  logits_miso),
              WARP_OK);
    ASSERT_EQ(logits_miso.size(), multi_mk.size() * kNumClasses);
    EXPECT_EQ(rt->scratch_arena().used_bytes(), 0ULL);
    EXPECT_EQ(rt->scratch_arena().encoder_mapped_pages(), 0U);
}

// =========================================================================
// 6. Optional Silicon Performance Summary (WARP_RUN_PPLX_BENCH=1)
// =========================================================================
TEST(PplxDeciderRunnerGpu, PerformanceSummaryBench) {
    if (!run_bench_enabled()) {
        GTEST_SKIP() << "Set WARP_RUN_PPLX_BENCH=1 to run silicon latency benchmarks.";
    }

    auto pkg_res = GoldenPackage::open(golden_runner_dir());
    ASSERT_TRUE(pkg_res.ok()) << pkg_res.error;
    const GoldenCaseData case_short = load_golden_case(*pkg_res.value, "case1_short_sep", false);
    const GoldenCaseData case_msep = load_golden_case(*pkg_res.value, "case2_multi_sep", false);
    const GoldenCaseData case_miso = load_golden_case(*pkg_res.value, "case3_multi_iso", true);
    const GoldenCaseData case_255 = load_golden_case(*pkg_res.value, "case4_choice_255", false);

    auto rt = create_test_runtime();
    ASSERT_NE(rt, nullptr);

    PplxDecider4bOptions opts{};
    opts.model_path = warp_model_path().string();
    opts.runtime = rt.get();
    opts.max_context_tokens = 32768U;
    auto runner_res = PplxDecider4bRunner::create(opts);
    ASSERT_TRUE(runner_res.ok()) << runner_res.error;
    PplxDecider4bRunner& runner = **runner_res.value;

    auto make_synth = [&](int m) {
        std::vector<int32_t> toks(static_cast<size_t>(m));
        for (int i = 0; i < m; ++i) {
            toks[static_cast<size_t>(i)] =
                case_short.tokens[static_cast<size_t>(i) % case_short.tokens.size()];
        }
        return toks;
    };

    std::cout << "\n=== FINAL PRUNED .warp SHORT-PROMPT LATENCY (RTX 5060 Ti 16 GB) ===\n";
    for (const int m : {32, 64, 82, 117, 128}) {
        const auto toks = make_synth(m);
        const std::array<int32_t, 2U> cu = {0, m};
        const std::array<int32_t, 1U> mk = {m - 1};
        const auto [p50, p95] = benchmark_p50_p95_ms(runner,
                                                     {.mode = WARP_CLASSIFY_MODE_SEPARATE,
                                                      .tokens = toks,
                                                      .seq_offsets = cu,
                                                      .seg_lengths = {},
                                                      .markers = mk},
                                                     5, 25);
        std::cout << "  M=" << std::setw(3) << m << ": p50=" << std::fixed << std::setprecision(2)
                  << p50 << "ms p95=" << p95 << "ms\n";
    }

    const auto [p50_255_on, _a] = benchmark_p50_p95_ms(runner, case_255.as_input(), 2, 6, true);
    const auto [p50_255_off, _b] = benchmark_p50_p95_ms(runner, case_255.as_input(), 2, 6, false);
    const auto [p50_sep, _c] = benchmark_p50_p95_ms(runner, case_msep.as_input(), 2, 10, true);
    const auto [p50_iso, _d] = benchmark_p50_p95_ms(runner, case_miso.as_input(), 2, 10, true);
    std::cout << "  K=255 prune_last ON/OFF: " << p50_255_on << "ms / " << p50_255_off << "ms\n";
    std::cout << "  3-Q separate/isolated: " << p50_sep << "ms / " << p50_iso << "ms\n";
}

} // namespace
} // namespace warp::models::pplx_decider
