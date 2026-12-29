#include "embeddinggemma2/embgemma2_engine.hpp"
#include "embeddinggemma2/embgemma2_runner.hpp"
#include "golden.hpp"
#include "warp.h"
#include "warp/core/embed_facade.hpp"
#include "warp/core/pipeline_b_runtime.hpp"
#include "warp/vmm.hpp"
#include "warp/vmm_arenas.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace warp::models::embeddinggemma2 {
namespace {

constexpr uint32_t kSentinelF32Bits = 0x7FA01234U; // Quiet NaN sentinel (anti-zeroing)
constexpr std::array<uint32_t, 4U> kMrlDims = {768U, 512U, 256U, 128U};
constexpr double kL2NormTol = 1.0e-5;
constexpr double kGoldenMinCosine = 0.9995;
constexpr double kParityMinCosine = 0.99999;

[[nodiscard]] float sentinel_f32() noexcept {
    return std::bit_cast<float>(kSentinelF32Bits);
}

[[nodiscard]] uint32_t f32_bits(float v) noexcept {
    return std::bit_cast<uint32_t>(v);
}

void prefill_sentinel(std::vector<float>& buf, size_t count) {
    buf.assign(count, sentinel_f32());
}

void assert_valid_unit_embeddings(std::span<const float> embeds, size_t batch_size, uint32_t dim,
                                  std::string_view label) {
    ASSERT_EQ(embeds.size(), batch_size * static_cast<size_t>(dim)) << label;
    for (size_t b = 0U; b < batch_size; ++b) {
        double ss = 0.0;
        for (uint32_t c = 0U; c < dim; ++c) {
            const float v = embeds[(b * static_cast<size_t>(dim)) + c];
            ASSERT_NE(f32_bits(v), kSentinelF32Bits)
                << label << " sentinel untouched at seq=" << b << " col=" << c;
            ASSERT_TRUE(std::isfinite(v))
                << label << " non-finite value at seq=" << b << " col=" << c;
            ss += static_cast<double>(v) * static_cast<double>(v);
        }
        const double norm = std::sqrt(ss);
        EXPECT_NEAR(norm, 1.0, kL2NormTol) << label << " seq=" << b;
    }
}

[[nodiscard]] double vec_cosine_f64(std::span<const float> a, std::span<const float> b) {
    EXPECT_EQ(a.size(), b.size());
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (size_t i = 0U; i < a.size(); ++i) {
        const auto av = static_cast<double>(a[i]);
        const auto bv = static_cast<double>(b[i]);
        dot += av * bv;
        na += av * av;
        nb += bv * bv;
    }
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

[[nodiscard]] std::vector<double> to_f64(std::span<const float> v) {
    std::vector<double> out(v.size());
    for (size_t i = 0U; i < v.size(); ++i) {
        out[i] = static_cast<double>(v[i]);
    }
    return out;
}

[[nodiscard]] std::vector<double> download_tensor_f64(const void* d_ptr, int rows, int cols,
                                                      bool is_f32, cudaStream_t stream) {
    const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    std::vector<double> out(n);
    if (is_f32) {
        std::vector<float> tmp(n);
        EXPECT_EQ(
            cudaMemcpyAsync(tmp.data(), d_ptr, n * sizeof(float), cudaMemcpyDeviceToHost, stream),
            cudaSuccess);
        EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        for (size_t i = 0U; i < n; ++i) {
            out[i] = static_cast<double>(tmp[i]);
        }
        return out;
    }
    std::vector<__nv_bfloat16> tmp(n);
    EXPECT_EQ(cudaMemcpyAsync(tmp.data(), d_ptr, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost,
                              stream),
              cudaSuccess);
    EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    for (size_t i = 0U; i < n; ++i) {
        out[i] = static_cast<double>(__bfloat162float(tmp[i]));
    }
    return out;
}

[[nodiscard]] double check_golden_tensor(const GoldenPackage& pkg, std::string_view golden_name,
                                         std::span<const double> got, double min_cosine,
                                         std::string_view tag, bool strict = true) {
    const GoldenTensorEntry* entry = pkg.find_tensor(golden_name);
    EXPECT_NE(entry, nullptr) << "missing golden tensor " << golden_name;
    if (entry == nullptr) {
        return 0.0;
    }
    auto ref_res = pkg.read_f64(golden_name);
    EXPECT_TRUE(ref_res.ok()) << ref_res.error;
    if (!ref_res.ok()) {
        return 0.0;
    }
    const Tolerances tol{
        .max_abs_err = 1.0e9,
        .max_rel_l2_err = 1.0e9,
        .min_cosine_similarity = min_cosine,
    };
    const CompareReport rep = compare_tensors(*ref_res.value, got, entry->shape, tol);
    if (strict) {
        EXPECT_TRUE(rep.passed) << tag << " " << golden_name
                                << " cosine=" << rep.metrics.cosine_similarity << ": " << rep.error;
    }
    return rep.metrics.cosine_similarity;
}

[[nodiscard]] double compute_ndcg_at_k(std::span<const double> rels, size_t k) {
    const size_t lim = std::min(k, rels.size());
    double dcg = 0.0;
    for (size_t i = 0U; i < lim; ++i) {
        dcg += (std::pow(2.0, rels[i]) - 1.0) / std::log2(static_cast<double>(i) + 2.0);
    }
    std::vector<double> ideal(rels.begin(), rels.end());
    std::ranges::sort(ideal, std::greater<>{});
    double idcg = 0.0;
    for (size_t i = 0U; i < lim; ++i) {
        idcg += (std::pow(2.0, ideal[i]) - 1.0) / std::log2(static_cast<double>(i) + 2.0);
    }
    return (idcg > 0.0) ? (dcg / idcg) : 0.0;
}

[[nodiscard]] double evaluate_mean_ndcg(const std::vector<std::vector<float>>& q_embeds,
                                        const std::vector<std::vector<float>>& d_embeds,
                                        const std::vector<std::vector<int>>& qrels, size_t k) {
    double sum = 0.0;
    const size_t nq = q_embeds.size();
    const size_t nd = d_embeds.size();
    for (size_t qi = 0U; qi < nq; ++qi) {
        std::vector<std::pair<double, size_t>> scored(nd);
        for (size_t di = 0U; di < nd; ++di) {
            scored[di] = {vec_cosine_f64(q_embeds[qi], d_embeds[di]), di};
        }
        std::ranges::sort(scored, [](const auto& a, const auto& b) {
            if (a.first != b.first) {
                return a.first > b.first;
            }
            return a.second < b.second;
        });
        std::vector<double> ordered_rels(nd);
        for (size_t r = 0U; r < nd; ++r) {
            ordered_rels[r] = static_cast<double>(qrels[qi][scored[r].second]);
        }
        sum += compute_ndcg_at_k(ordered_rels, k);
    }
    return (nq > 0U) ? (sum / static_cast<double>(nq)) : 0.0;
}

[[nodiscard]] std::pair<uint32_t, uint32_t> find_contiguous_token_span(std::span<const int32_t> ids,
                                                                       int32_t target_id) {
    uint32_t start = 0U;
    uint32_t count = 0U;
    bool found = false;
    for (uint32_t i = 0U; i < static_cast<uint32_t>(ids.size()); ++i) {
        if (ids[i] == target_id) {
            if (!found) {
                start = i;
                found = true;
            }
            ++count;
        }
    }
    return {start, count};
}

[[nodiscard]] double measure_wall_ms(int warmup, int iters, const std::function<void()>& fn) {
    for (int i = 0; i < warmup; ++i) {
        fn();
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        fn();
    }
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(iters);
}

[[nodiscard]] std::filesystem::path golden_dir() {
    return std::filesystem::path(WARP_SOURCE_DIR) / ".warp_golden" / "embeddinggemma2";
}

[[nodiscard]] std::filesystem::path warp_path(std::string_view filename) {
    return std::filesystem::path(WARP_SOURCE_DIR) / ".warp_golden" / std::string(filename);
}

class EmbeddingGemma2GpuTest : public ::testing::Test {
  protected:
    static void SetUpTestSuite() {
        auto pkg_res = GoldenPackage::open(golden_dir());
        ASSERT_TRUE(pkg_res.ok()) << pkg_res.error;
        golden_ = std::make_unique<GoldenPackage>(std::move(*pkg_res.value));

        const auto fixture_path = golden_dir() / "retrieval_fixture.json";
        std::ifstream ifs(fixture_path);
        ASSERT_TRUE(ifs.is_open()) << "missing " << fixture_path;
        retrieval_json_ = nlohmann::json::parse(ifs);

        warp_prober_options_t popts{};
        popts.struct_size = sizeof(popts);
        popts.device_index = 0;
        popts.flags = WARP_PROBER_FLAG_SKIP_BENCHMARKS;
        prober_.struct_size = sizeof(prober_);
        ASSERT_EQ(warp_prober_run(&popts, &prober_), WARP_OK);

        auto ops_res = make_cuda_vmm_driver_ops(0);
        ASSERT_TRUE(ops_res.ok()) << ops_res.error;
        quiescer_ = std::make_unique<StreamQuiescer>(*ops_res.value);

        // 1280 pages = 2.56 GiB reservoir (covers full VRAM BF16 + local_act + EncoderRegion).
        PhysicalPageReservoirConfig res_cfg{};
        res_cfg.max_pages = 1280ULL;
        res_cfg.desktop_reserve_bytes = 0ULL;
        auto res_out = PhysicalPageReservoir::create(*ops_res.value, res_cfg);
        ASSERT_TRUE(res_out.ok()) << res_out.error;
        reservoir_ = std::move(*res_out.value);

        graphs_budget_ = std::make_unique<CudaGraphsPoolBudget>(320ULL * kMiB);

        ScratchArenaConfig enc_cfg{};
        enc_cfg.slab_bytes = 16ULL * kMiB;
        enc_cfg.encoder_region_bytes = 512ULL * kMiB;
        auto enc_out = ScratchArena::create(*reservoir_, *quiescer_, enc_cfg);
        ASSERT_TRUE(enc_out.ok()) << enc_out.error;
        encoder_scratch_ = std::make_unique<ScratchArena>(std::move(*enc_out.value));

        core::PipelineBRuntimeConfig rt_cfg{};
        rt_cfg.device_index = 0;
        rt_cfg.reservoir = reservoir_.get();
        rt_cfg.quiescer = quiescer_.get();
        rt_cfg.graphs_budget = graphs_budget_.get();
        rt_cfg.encoder_region_scratch = encoder_scratch_.get();
        rt_cfg.green_ctx_partition = nullptr;
        auto rt_out = core::PipelineBRuntime::create(prober_, rt_cfg);
        ASSERT_TRUE(rt_out.ok()) << rt_out.error;
        runtime_ = std::move(*rt_out.value);
    }

    static void TearDownTestSuite() {
        runtime_.reset();
        encoder_scratch_.reset();
        graphs_budget_.reset();
        reservoir_.reset();
        quiescer_.reset();
        golden_.reset();
    }

    static std::unique_ptr<EmbeddingGemma2Runner> create_runner(std::string_view warp_filename,
                                                                warp_vision_mode_t vis_mode,
                                                                warp_audio_mode_t aud_mode,
                                                                bool disable_graphs = false) {
        EmbeddingGemma2Options opts{};
        opts.model_path = warp_path(warp_filename).string();
        opts.runtime = runtime_.get();
        opts.max_context_tokens = 2048U;
        opts.max_batch = 64U;
        opts.vision_mode = vis_mode;
        opts.audio_mode = aud_mode;
        opts.disable_cuda_graphs = disable_graphs;
        auto res = EmbeddingGemma2Runner::create(opts);
        EXPECT_TRUE(res.ok()) << res.error;
        return res.ok() ? std::move(*res.value) : nullptr;
    }

    static std::unique_ptr<GoldenPackage> golden_;
    static nlohmann::json retrieval_json_;
    static warp_prober_result_t prober_;
    static std::unique_ptr<StreamQuiescer> quiescer_;
    static std::unique_ptr<PhysicalPageReservoir> reservoir_;
    static std::unique_ptr<CudaGraphsPoolBudget> graphs_budget_;
    static std::unique_ptr<ScratchArena> encoder_scratch_;
    static std::unique_ptr<core::PipelineBRuntime> runtime_;
};

std::unique_ptr<GoldenPackage> EmbeddingGemma2GpuTest::golden_;
nlohmann::json EmbeddingGemma2GpuTest::retrieval_json_;
warp_prober_result_t EmbeddingGemma2GpuTest::prober_{};
std::unique_ptr<StreamQuiescer> EmbeddingGemma2GpuTest::quiescer_;
std::unique_ptr<PhysicalPageReservoir> EmbeddingGemma2GpuTest::reservoir_;
std::unique_ptr<CudaGraphsPoolBudget> EmbeddingGemma2GpuTest::graphs_budget_;
std::unique_ptr<ScratchArena> EmbeddingGemma2GpuTest::encoder_scratch_;
std::unique_ptr<core::PipelineBRuntime> EmbeddingGemma2GpuTest::runtime_;

TEST_F(EmbeddingGemma2GpuTest, PureTextBisectionAndMrl) {
    auto runner =
        create_runner("embeddinggemma-2.warp", WARP_VISION_MODE_DISABLED, WARP_AUDIO_MODE_DISABLED);
    ASSERT_NE(runner, nullptr);

    // 1. Short text cases with full intermediate bisection hooks.
    for (const std::string_view cid : {"text_query", "text_doc"}) {
        const std::string pfx = std::format("text.{}", cid);
        auto ids_res = golden_->read_i32(pfx + ".input_ids");
        ASSERT_TRUE(ids_res.ok()) << ids_res.error;
        const std::vector<int32_t>& ids = *ids_res.value;
        const std::array<uint32_t, 2U> offsets{0U, static_cast<uint32_t>(ids.size())};

        bool saw_inputs = false;
        bool saw_ple = false;
        bool saw_l0 = false;
        bool saw_l5 = false;
        bool saw_fnorm = false;
        bool saw_proj = false;

        EmbeddingGemma2TraceHooks hooks{};
        hooks.on_inputs_embeds = [&](const void* d, int r, int c, bool f32, cudaStream_t s) {
            saw_inputs = true;
            const auto got = download_tensor_f64(d, r, c, f32, s);
            (void)check_golden_tensor(*golden_, pfx + ".inputs_embeds", got, 0.9999, cid);
        };
        hooks.on_ple_all = [&](const void* d, int r, int c, bool f32, cudaStream_t s) {
            saw_ple = true;
            const auto got = download_tensor_f64(d, r, c, f32, s);
            (void)check_golden_tensor(*golden_, pfx + ".ple_all", got, 0.9999, cid);
        };
        hooks.on_layer_out = [&](int l, const void* d, int r, int c, bool f32, cudaStream_t s) {
            if (l == 0) {
                saw_l0 = true;
                const auto got = download_tensor_f64(d, r, c, f32, s);
                (void)check_golden_tensor(*golden_, pfx + ".layer0_out", got, kGoldenMinCosine,
                                          cid);
            } else if (l == 5) {
                saw_l5 = true;
                const auto got = download_tensor_f64(d, r, c, f32, s);
                (void)check_golden_tensor(*golden_, pfx + ".layer5_out", got, kGoldenMinCosine,
                                          cid);
            }
        };
        hooks.on_final_norm = [&](const void* d, int r, int c, bool f32, cudaStream_t s) {
            saw_fnorm = true;
            const auto got = download_tensor_f64(d, r, c, f32, s);
            (void)check_golden_tensor(*golden_, pfx + ".final_norm", got, kGoldenMinCosine, cid);
        };
        hooks.on_projected_tokens = [&](const void* d, int r, int c, bool f32, cudaStream_t s) {
            saw_proj = true;
            const auto got = download_tensor_f64(d, r, c, f32, s);
            (void)check_golden_tensor(*golden_, pfx + ".projected_tokens", got, kGoldenMinCosine,
                                      cid);
        };

        std::vector<float> out;
        prefill_sentinel(out, 768U);
        const core::EmbedRunInput inp{
            .tokens = ids,
            .seq_offsets = offsets,
            .media_spans = {},
            .dimensions = 768U,
        };
        const EmbeddingGemma2DebugOptions dbg{
            .force_eager = true, .unfused_ple_ablation = false, .uncommuted_pool_ablation = true};
        ASSERT_EQ(runner->run_embed_ext(inp, out, nullptr, dbg, &hooks), WARP_OK);
        EXPECT_TRUE(saw_inputs && saw_ple && saw_l0 && saw_l5 && saw_fnorm && saw_proj);
        assert_valid_unit_embeddings(out, 1U, 768U, cid);

        // Verify all 4 MRL dims on default production path.
        for (const uint32_t dim : kMrlDims) {
            prefill_sentinel(out, dim);
            core::EmbedRunInput mrl_inp = inp;
            mrl_inp.dimensions = dim;
            ASSERT_EQ(runner->run_embed(mrl_inp, out), WARP_OK);
            assert_valid_unit_embeddings(out, 1U, dim, cid);
            (void)check_golden_tensor(*golden_, std::format("{}.embed_{}", pfx, dim), to_f64(out),
                                      kGoldenMinCosine, cid);
        }
    }

    // 2. SWA boundary case (S=640 > W=512; also exercises per-layer PLE path).
    {
        auto ids_res = golden_->read_i32("text.text_swa_boundary.input_ids");
        ASSERT_TRUE(ids_res.ok()) << ids_res.error;
        const std::vector<int32_t>& ids = *ids_res.value;
        ASSERT_EQ(ids.size(), 640U);
        const std::array<uint32_t, 2U> offsets{0U, 640U};

        bool saw_l0 = false;
        bool saw_l5 = false;
        EmbeddingGemma2TraceHooks hooks{};
        hooks.on_layer_out = [&](int l, const void* d, int r, int c, bool f32, cudaStream_t s) {
            if (l == 0) {
                saw_l0 = true;
                (void)check_golden_tensor(*golden_, "text.text_swa_boundary.layer0_out",
                                          download_tensor_f64(d, r, c, f32, s), kGoldenMinCosine,
                                          "swa640");
            } else if (l == 5) {
                saw_l5 = true;
                (void)check_golden_tensor(*golden_, "text.text_swa_boundary.layer5_out",
                                          download_tensor_f64(d, r, c, f32, s), kGoldenMinCosine,
                                          "swa640");
            }
        };

        std::vector<float> out;
        for (const uint32_t dim : kMrlDims) {
            prefill_sentinel(out, dim);
            const core::EmbedRunInput inp{
                .tokens = ids,
                .seq_offsets = offsets,
                .media_spans = {},
                .dimensions = dim,
            };
            const EmbeddingGemma2TraceHooks* const active_hooks = (dim == 768U) ? &hooks : nullptr;
            ASSERT_EQ(runner->run_embed_ext(inp, out, nullptr, {}, active_hooks), WARP_OK);
            assert_valid_unit_embeddings(out, 1U, dim, "text_swa_boundary");
            (void)check_golden_tensor(*golden_, std::format("text.text_swa_boundary.embed_{}", dim),
                                      to_f64(out), kGoldenMinCosine, "swa640");
        }
        EXPECT_TRUE(saw_l0 && saw_l5);
    }

    // 3. Batched varlen B = 8 across all 4 MRL dims.
    {
        std::vector<int32_t> batch_tokens;
        std::vector<uint32_t> batch_offsets = {0U};
        std::vector<std::vector<int32_t>> seqs;
        seqs.push_back(*golden_->read_i32("text.text_query.input_ids").value);
        seqs.push_back(*golden_->read_i32("text.text_doc.input_ids").value);
        seqs.push_back(*golden_->read_i32("text.text_swa_boundary.input_ids").value);
        for (size_t qi = 0U; qi < 5U; ++qi) {
            seqs.push_back(retrieval_json_["text_retrieval"]["queries"][qi]["input_ids"]
                               .get<std::vector<int32_t>>());
        }
        ASSERT_EQ(seqs.size(), 8U);
        for (const auto& s : seqs) {
            batch_tokens.insert(batch_tokens.end(), s.begin(), s.end());
            batch_offsets.push_back(static_cast<uint32_t>(batch_tokens.size()));
        }

        for (const uint32_t dim : kMrlDims) {
            std::vector<float> batch_out;
            prefill_sentinel(batch_out, 8U * dim);
            const core::EmbedRunInput inp{
                .tokens = batch_tokens,
                .seq_offsets = batch_offsets,
                .media_spans = {},
                .dimensions = dim,
            };
            ASSERT_EQ(runner->run_embed(inp, batch_out), WARP_OK);
            assert_valid_unit_embeddings(batch_out, 8U, dim, "varlen_b8");

            // Check golden match on first 3 sequences and B=1 parity on all 8.
            const std::array<std::string_view, 3U> g_names = {"text.text_query", "text.text_doc",
                                                              "text.text_swa_boundary"};
            for (size_t s = 0U; s < 3U; ++s) {
                const auto row = std::span(batch_out).subspan(s * dim, dim);
                (void)check_golden_tensor(*golden_, std::format("{}.embed_{}", g_names[s], dim),
                                          to_f64(row), kGoldenMinCosine, "varlen_b8");
            }
            for (size_t s = 0U; s < 8U; ++s) {
                std::vector<float> single_out;
                prefill_sentinel(single_out, dim);
                const std::array<uint32_t, 2U> so{0U, static_cast<uint32_t>(seqs[s].size())};
                ASSERT_EQ(runner->run_embed(core::EmbedRunInput{.tokens = seqs[s],
                                                                .seq_offsets = so,
                                                                .media_spans = {},
                                                                .dimensions = dim},
                                            single_out),
                          WARP_OK);
                const auto row = std::span(batch_out).subspan(s * dim, dim);
                EXPECT_GT(vec_cosine_f64(row, single_out), 0.9999)
                    << "B=8 vs B=1 drift at seq=" << s << " dim=" << dim;
            }
        }
    }
}

TEST_F(EmbeddingGemma2GpuTest, TrimodalE2EVramAndEncoderRegion) {
    struct ModeOutputs {
        std::vector<float> vis_tex_768;
        std::vector<float> aud_short_768;
        std::vector<float> trimodal_768;
    };

    auto run_all_modalities = [&](warp_vision_mode_t vmode, warp_audio_mode_t amode,
                                  std::string_view tag, ModeOutputs& saved) {
        auto runner = create_runner("embeddinggemma-2.warp", vmode, amode);
        ASSERT_NE(runner, nullptr);
        const core::EmbedModelSpec sp = runner->spec();
        EXPECT_EQ(sp.vision_mode, vmode);
        EXPECT_EQ(sp.audio_mode, amode);
        if (vmode == WARP_VISION_MODE_VRAM) {
            EXPECT_GT(sp.vram_vision_bytes, 0ULL);
            EXPECT_EQ(sp.pinned_vision_bytes, 0ULL);
        } else {
            EXPECT_EQ(sp.vram_vision_bytes, 0ULL);
            EXPECT_GT(sp.pinned_vision_bytes, 0ULL);
        }
        if (amode == WARP_AUDIO_MODE_VRAM) {
            EXPECT_GT(sp.vram_audio_bytes, 0ULL);
            EXPECT_EQ(sp.pinned_audio_bytes, 0ULL);
        } else {
            EXPECT_EQ(sp.vram_audio_bytes, 0ULL);
            EXPECT_GT(sp.pinned_audio_bytes, 0ULL);
        }

        // 1. Image-only cases.
        for (const std::string_view cid : {"vis_textured", "vis_smooth_lowvar"}) {
            const std::string pfx = std::format("vision.{}", cid);
            auto ids = *golden_->read_i32(pfx + ".input_ids").value;
            auto rgb = *golden_->read_u8(pfx + ".rgb8").value;
            const GoldenTensorEntry* rgb_e = golden_->find_tensor(pfx + ".rgb8");
            ASSERT_NE(rgb_e, nullptr);
            const auto [tok_off, tok_cnt] =
                find_contiguous_token_span(ids, runner->config().vision.tokens.image_token_id);
            const std::array<uint32_t, 2U> offs{0U, static_cast<uint32_t>(ids.size())};
            const core::EmbedMediaSpan span{
                .kind = WARP_MEDIA_IMAGE_RGB8,
                .seq_index = 0U,
                .token_offset = tok_off,
                .token_count = tok_cnt,
                .dim0 = static_cast<uint32_t>(rgb_e->shape[0]),
                .dim1 = static_cast<uint32_t>(rgb_e->shape[1]),
                .dim2 = 3U,
                .host_bytes = std::as_bytes(std::span(rgb)),
            };
            for (const uint32_t dim : kMrlDims) {
                std::vector<float> out;
                prefill_sentinel(out, dim);
                core::EmbedRunTelemetry tel{};
                const core::EmbedRunInput inp{
                    .tokens = ids,
                    .seq_offsets = offs,
                    .media_spans = std::span(&span, 1U),
                    .dimensions = dim,
                };
                ASSERT_EQ(runner->run_embed(inp, out, &tel), WARP_OK);
                EXPECT_EQ(tel.vision_images, 1ULL);
                EXPECT_EQ(tel.audio_clips, 0ULL);
                if (vmode == WARP_VISION_MODE_ENCODER_REGION) {
                    EXPECT_GE(tel.encoder_borrow_count, 1ULL);
                } else {
                    EXPECT_EQ(tel.encoder_borrow_count, 0ULL);
                }
                assert_valid_unit_embeddings(out, 1U, dim, tag);
                (void)check_golden_tensor(*golden_, std::format("{}.embed_{}", pfx, dim),
                                          to_f64(out), kGoldenMinCosine, tag);
                if (cid == "vis_textured" && dim == 768U) {
                    saved.vis_tex_768 = out;
                }
            }
        }

        // 2. Audio-only cases (including 30s max 750 soft tokens!).
        for (const std::string_view cid :
             {"aud_short_44k", "aud_medium_48k", "aud_silence", "aud_long_30s"}) {
            const std::string pfx = std::format("audio.{}", cid);
            auto ids = *golden_->read_i32(pfx + ".input_ids").value;
            auto mel = *golden_->read_f32(pfx + ".mel128_f32").value;
            const GoldenTensorEntry* mel_e = golden_->find_tensor(pfx + ".mel128_f32");
            ASSERT_NE(mel_e, nullptr);
            const auto [tok_off, tok_cnt] =
                find_contiguous_token_span(ids, runner->config().audio.tokens.audio_token_id);
            const std::array<uint32_t, 2U> offs{0U, static_cast<uint32_t>(ids.size())};
            const core::EmbedMediaSpan span{
                .kind = WARP_MEDIA_AUDIO_MEL128,
                .seq_index = 0U,
                .token_offset = tok_off,
                .token_count = tok_cnt,
                .dim0 = static_cast<uint32_t>(mel_e->shape[0]),
                .dim1 = 128U,
                .dim2 = sizeof(float),
                .host_bytes = std::as_bytes(std::span(mel)),
            };
            const std::vector<uint32_t> dims =
                (cid == "aud_long_30s") ? std::vector<uint32_t>{768U, 128U}
                                        : std::vector<uint32_t>(kMrlDims.begin(), kMrlDims.end());
            // HF SDPA FP32 vs BF16 long 30s audio (750 soft tokens) baseline cosine is 0.99923;
            // all shorter audio & MRL cases remain strictly >= kGoldenMinCosine (0.9995).
            const double min_aud_cos = (cid == "aud_long_30s") ? 0.9992 : kGoldenMinCosine;
            bool saw_long_audio_out = false;
            encoders::usm_conformer::UsmConformerTraceHooks aud_trace{};
            aud_trace.on_embed_audio_out = [&](const void* d, int r, int c, bool f32,
                                               cudaStream_t s) {
                saw_long_audio_out = true;
                (void)check_golden_tensor(*golden_, "audio.aud_long_30s.embed_audio_out",
                                          download_tensor_f64(d, r, c, f32, s), 0.9990, tag);
            };
            EmbeddingGemma2TraceHooks long_aud_hooks{};
            long_aud_hooks.audio_trace = &aud_trace;

            for (const uint32_t dim : dims) {
                std::vector<float> out;
                prefill_sentinel(out, dim);
                core::EmbedRunTelemetry tel{};
                const core::EmbedRunInput inp{
                    .tokens = ids,
                    .seq_offsets = offs,
                    .media_spans = std::span(&span, 1U),
                    .dimensions = dim,
                };
                const EmbeddingGemma2TraceHooks* const active_hooks =
                    (cid == "aud_long_30s" && dim == 768U) ? &long_aud_hooks : nullptr;
                ASSERT_EQ(runner->run_embed_ext(inp, out, &tel, {}, active_hooks), WARP_OK);
                EXPECT_EQ(tel.audio_clips, 1ULL);
                EXPECT_EQ(tel.vision_images, 0ULL);
                if (amode == WARP_AUDIO_MODE_ENCODER_REGION) {
                    EXPECT_GE(tel.encoder_borrow_count, 1ULL);
                }
                assert_valid_unit_embeddings(out, 1U, dim, tag);
                (void)check_golden_tensor(*golden_, std::format("{}.embed_{}", pfx, dim),
                                          to_f64(out), min_aud_cos, tag);
                if (cid == "aud_short_44k" && dim == 768U) {
                    saved.aud_short_768 = out;
                }
            }
            if (cid == "aud_long_30s") {
                EXPECT_TRUE(saw_long_audio_out);
            }
        }

        // 3. Interleaved trimodal (text + image + audio) with inputs_embeds verification.
        {
            const std::string pfx = "e2e.e2e_trimodal";
            auto ids = *golden_->read_i32(pfx + ".input_ids").value;
            auto spans_raw = *golden_->read_i32(pfx + ".media_spans").value;
            auto rgb = *golden_->read_u8(pfx + ".image_rgb8").value;
            auto mel = *golden_->read_f32(pfx + ".audio_mel128_f32").value;
            const GoldenTensorEntry* rgb_e = golden_->find_tensor(pfx + ".image_rgb8");
            const GoldenTensorEntry* mel_e = golden_->find_tensor(pfx + ".audio_mel128_f32");
            ASSERT_NE(rgb_e, nullptr);
            ASSERT_NE(mel_e, nullptr);
            ASSERT_EQ(spans_raw.size(), 6U);

            const std::array<uint32_t, 2U> offs{0U, static_cast<uint32_t>(ids.size())};
            const std::array<core::EmbedMediaSpan, 2U> mspans = {
                core::EmbedMediaSpan{
                    .kind = static_cast<warp_media_kind_t>(spans_raw[0]),
                    .seq_index = 0U,
                    .token_offset = static_cast<uint32_t>(spans_raw[1]),
                    .token_count = static_cast<uint32_t>(spans_raw[2]),
                    .dim0 = static_cast<uint32_t>(rgb_e->shape[0]),
                    .dim1 = static_cast<uint32_t>(rgb_e->shape[1]),
                    .dim2 = 3U,
                    .host_bytes = std::as_bytes(std::span(rgb)),
                },
                core::EmbedMediaSpan{
                    .kind = static_cast<warp_media_kind_t>(spans_raw[3]),
                    .seq_index = 0U,
                    .token_offset = static_cast<uint32_t>(spans_raw[4]),
                    .token_count = static_cast<uint32_t>(spans_raw[5]),
                    .dim0 = static_cast<uint32_t>(mel_e->shape[0]),
                    .dim1 = 128U,
                    .dim2 = sizeof(float),
                    .host_bytes = std::as_bytes(std::span(mel)),
                },
            };

            bool saw_inputs_embeds = false;
            EmbeddingGemma2TraceHooks hooks{};
            hooks.on_inputs_embeds = [&](const void* d, int r, int c, bool f32, cudaStream_t s) {
                saw_inputs_embeds = true;
                // Matching test_gemma4_vit.cu: HF FP32 vs BF16 vision tokens baseline = 0.99825,
                // yielding combined trimodal inputs_embeds >= 0.9990 while final embed_768 stays
                // strictly >= kGoldenMinCosine (0.9995).
                (void)check_golden_tensor(*golden_, pfx + ".inputs_embeds",
                                          download_tensor_f64(d, r, c, f32, s), 0.9990, tag);
            };

            for (const uint32_t dim : kMrlDims) {
                std::vector<float> out;
                prefill_sentinel(out, dim);
                core::EmbedRunTelemetry tel{};
                const core::EmbedRunInput inp{
                    .tokens = ids,
                    .seq_offsets = offs,
                    .media_spans = mspans,
                    .dimensions = dim,
                };
                ASSERT_EQ(
                    runner->run_embed_ext(inp, out, &tel, {}, (dim == 768U) ? &hooks : nullptr),
                    WARP_OK);
                EXPECT_EQ(tel.vision_images, 1ULL);
                EXPECT_EQ(tel.audio_clips, 1ULL);
                assert_valid_unit_embeddings(out, 1U, dim, tag);
                (void)check_golden_tensor(*golden_, std::format("{}.embed_{}", pfx, dim),
                                          to_f64(out), kGoldenMinCosine, tag);
                if (dim == 768U) {
                    saved.trimodal_768 = out;
                }
            }
            EXPECT_TRUE(saw_inputs_embeds);
        }
    };

    ModeOutputs vram_out{};
    run_all_modalities(WARP_VISION_MODE_VRAM, WARP_AUDIO_MODE_VRAM, "VRAM", vram_out);

    ModeOutputs enc_out{};
    run_all_modalities(WARP_VISION_MODE_ENCODER_REGION, WARP_AUDIO_MODE_ENCODER_REGION,
                       "ENCODER_REGION", enc_out);

    EXPECT_GT(vec_cosine_f64(vram_out.vis_tex_768, enc_out.vis_tex_768), kParityMinCosine);
    EXPECT_GT(vec_cosine_f64(vram_out.aud_short_768, enc_out.aud_short_768), kParityMinCosine);
    EXPECT_GT(vec_cosine_f64(vram_out.trimodal_768, enc_out.trimodal_768), kParityMinCosine);
}

TEST_F(EmbeddingGemma2GpuTest, NegativeAndRedControl) {
    // 1. Disabled modalities occupy 0 B and reject media spans with WARP_ERR_UNSUPPORTED.
    {
        auto disabled_runner = create_runner("embeddinggemma-2.warp", WARP_VISION_MODE_DISABLED,
                                             WARP_AUDIO_MODE_DISABLED);
        ASSERT_NE(disabled_runner, nullptr);
        const core::EmbedModelSpec sp = disabled_runner->spec();
        EXPECT_EQ(sp.vram_vision_bytes, 0ULL);
        EXPECT_EQ(sp.pinned_vision_bytes, 0ULL);
        EXPECT_EQ(sp.vram_audio_bytes, 0ULL);
        EXPECT_EQ(sp.pinned_audio_bytes, 0ULL);

        auto vis_ids = *golden_->read_i32("vision.vis_smooth_lowvar.input_ids").value;
        auto vis_rgb = *golden_->read_u8("vision.vis_smooth_lowvar.rgb8").value;
        const std::array<uint32_t, 2U> vis_offs{0U, static_cast<uint32_t>(vis_ids.size())};
        const core::EmbedMediaSpan vis_span{
            .kind = WARP_MEDIA_IMAGE_RGB8,
            .seq_index = 0U,
            .token_offset = 2U,
            .token_count = 9U,
            .dim0 = 144U,
            .dim1 = 144U,
            .dim2 = 3U,
            .host_bytes = std::as_bytes(std::span(vis_rgb)),
        };
        std::vector<float> out;
        EXPECT_EQ(
            disabled_runner->run_embed(core::EmbedRunInput{.tokens = vis_ids,
                                                           .seq_offsets = vis_offs,
                                                           .media_spans = std::span(&vis_span, 1U),
                                                           .dimensions = 768U},
                                       out),
            WARP_ERR_UNSUPPORTED);

        auto aud_ids = *golden_->read_i32("audio.aud_silence.input_ids").value;
        auto aud_mel = *golden_->read_f32("audio.aud_silence.mel128_f32").value;
        const std::array<uint32_t, 2U> aud_offs{0U, static_cast<uint32_t>(aud_ids.size())};
        const core::EmbedMediaSpan aud_span{
            .kind = WARP_MEDIA_AUDIO_MEL128,
            .seq_index = 0U,
            .token_offset = 2U,
            .token_count = 13U,
            .dim0 = 49U,
            .dim1 = 128U,
            .dim2 = sizeof(float),
            .host_bytes = std::as_bytes(std::span(aud_mel)),
        };
        EXPECT_EQ(
            disabled_runner->run_embed(core::EmbedRunInput{.tokens = aud_ids,
                                                           .seq_offsets = aud_offs,
                                                           .media_spans = std::span(&aud_span, 1U),
                                                           .dimensions = 768U},
                                       out),
            WARP_ERR_UNSUPPORTED);
    }

    // 2. Argument validation, park state guard, and positive red-control corruption check.
    {
        auto runner = create_runner("embeddinggemma-2.warp", WARP_VISION_MODE_ENCODER_REGION,
                                    WARP_AUDIO_MODE_ENCODER_REGION);
        ASSERT_NE(runner, nullptr);

        auto ids = *golden_->read_i32("text.text_query.input_ids").value;
        const std::array<uint32_t, 2U> offs{0U, static_cast<uint32_t>(ids.size())};
        std::vector<float> out;

        // Invalid MRL dimensions.
        EXPECT_EQ(runner->run_embed(core::EmbedRunInput{.tokens = ids,
                                                        .seq_offsets = offs,
                                                        .media_spans = {},
                                                        .dimensions = 384U},
                                    out),
                  WARP_ERR_INVALID_ARG);
        EXPECT_EQ(runner->run_embed(core::EmbedRunInput{.tokens = ids,
                                                        .seq_offsets = offs,
                                                        .media_spans = {},
                                                        .dimensions = 1024U},
                                    out),
                  WARP_ERR_INVALID_ARG);

        // Empty tokens / empty sequence.
        const std::array<uint32_t, 2U> zero_offs{0U, 0U};
        EXPECT_EQ(runner->run_embed(core::EmbedRunInput{.tokens = {},
                                                        .seq_offsets = zero_offs,
                                                        .media_spans = {},
                                                        .dimensions = 0U},
                                    out),
                  WARP_ERR_INVALID_ARG);
        const std::array<uint32_t, 3U> empty_mid{0U, 0U, static_cast<uint32_t>(ids.size())};
        EXPECT_EQ(runner->run_embed(core::EmbedRunInput{.tokens = ids,
                                                        .seq_offsets = empty_mid,
                                                        .media_spans = {},
                                                        .dimensions = 0U},
                                    out),
                  WARP_ERR_INVALID_ARG);

        // Out-of-vocab token.
        std::vector<int32_t> bad_tok = ids;
        bad_tok[0] = 262144;
        EXPECT_EQ(runner->run_embed(core::EmbedRunInput{.tokens = bad_tok,
                                                        .seq_offsets = offs,
                                                        .media_spans = {},
                                                        .dimensions = 0U},
                                    out),
                  WARP_ERR_INVALID_ARG);

        // Out-of-bounds media span & mismatched soft token count.
        auto vis_rgb = *golden_->read_u8("vision.vis_smooth_lowvar.rgb8").value;
        const core::EmbedMediaSpan oob_span{
            .kind = WARP_MEDIA_IMAGE_RGB8,
            .seq_index = 0U,
            .token_offset = static_cast<uint32_t>(ids.size() - 2U),
            .token_count = 9U,
            .dim0 = 144U,
            .dim1 = 144U,
            .dim2 = 3U,
            .host_bytes = std::as_bytes(std::span(vis_rgb)),
        };
        EXPECT_EQ(runner->run_embed(core::EmbedRunInput{.tokens = ids,
                                                        .seq_offsets = offs,
                                                        .media_spans = std::span(&oob_span, 1U),
                                                        .dimensions = 0U},
                                    out),
                  WARP_ERR_INVALID_ARG);

        const core::EmbedMediaSpan bad_cnt_span{
            .kind = WARP_MEDIA_IMAGE_RGB8,
            .seq_index = 0U,
            .token_offset = 1U,
            .token_count = 8U, // actual is 9
            .dim0 = 144U,
            .dim1 = 144U,
            .dim2 = 3U,
            .host_bytes = std::as_bytes(std::span(vis_rgb)),
        };
        EXPECT_EQ(runner->run_embed(core::EmbedRunInput{.tokens = ids,
                                                        .seq_offsets = offs,
                                                        .media_spans = std::span(&bad_cnt_span, 1U),
                                                        .dimensions = 0U},
                                    out),
                  WARP_ERR_INVALID_ARG);

        // Parked state guard.
        EXPECT_EQ(runner->on_before_park(), WARP_OK);
        runner->on_weights_parked();
        EXPECT_EQ(runner->run_embed(
                      core::EmbedRunInput{
                          .tokens = ids, .seq_offsets = offs, .media_spans = {}, .dimensions = 0U},
                      out),
                  WARP_ERR_BUSY);
        EXPECT_EQ(runner->on_weights_reactivated(), WARP_OK);

        // Red-control positive check: corrupting 2 tokens must decisively fail golden check.
        std::vector<int32_t> corrupted = ids;
        corrupted[1] = (corrupted[1] + 137) % 10000;
        corrupted[2] = (corrupted[2] + 521) % 10000;
        prefill_sentinel(out, 768U);
        ASSERT_EQ(runner->run_embed(core::EmbedRunInput{.tokens = corrupted,
                                                        .seq_offsets = offs,
                                                        .media_spans = {},
                                                        .dimensions = 0U},
                                    out),
                  WARP_OK);
        const double bad_cos = check_golden_tensor(*golden_, "text.text_query.embed_768",
                                                   to_f64(out), 0.9995, "red_control", false);
        EXPECT_LT(bad_cos, 0.995) << "red-control failed to detect corrupted token input!";
    }
}

TEST_F(EmbeddingGemma2GpuTest, GateA2FusedVsUnfusedPleEpilogue) {
    auto runner =
        create_runner("embeddinggemma-2.warp", WARP_VISION_MODE_DISABLED, WARP_AUDIO_MODE_DISABLED);
    ASSERT_NE(runner, nullptr);

    auto base_ids = *golden_->read_i32("text.text_swa_boundary.input_ids").value;
    struct Shape {
        int b;
        int s;
    };
    const std::array<Shape, 3U> shapes = {{{1, 64}, {1, 512}, {32, 64}}};

    std::cout << "\n=== Empirical A/B Gate A2: Fused vs Unfused PLE Epilogue + LayerScalar ===\n";
    for (const Shape sh : shapes) {
        std::vector<int32_t> tokens;
        std::vector<uint32_t> offs = {0U};
        tokens.reserve(static_cast<size_t>(sh.b * sh.s));
        for (int i = 0; i < sh.b; ++i) {
            tokens.insert(tokens.end(), base_ids.begin(), base_ids.begin() + sh.s);
            offs.push_back(static_cast<uint32_t>(tokens.size()));
        }
        const core::EmbedRunInput inp{
            .tokens = tokens, .seq_offsets = offs, .media_spans = {}, .dimensions = 768U};
        const EmbeddingGemma2DebugOptions fused_dbg{
            .force_eager = true, .unfused_ple_ablation = false, .uncommuted_pool_ablation = false};
        const EmbeddingGemma2DebugOptions unfused_dbg{
            .force_eager = true, .unfused_ple_ablation = true, .uncommuted_pool_ablation = false};

        std::vector<float> fused_out;
        std::vector<float> unfused_out;
        prefill_sentinel(fused_out, static_cast<size_t>(sh.b) * 768U);
        prefill_sentinel(unfused_out, static_cast<size_t>(sh.b) * 768U);
        ASSERT_EQ(runner->run_embed_ext(inp, fused_out, nullptr, fused_dbg), WARP_OK);
        ASSERT_EQ(runner->run_embed_ext(inp, unfused_out, nullptr, unfused_dbg), WARP_OK);

        const double cos = vec_cosine_f64(fused_out, unfused_out);
        EXPECT_GT(cos, kParityMinCosine);

        const double fused_ms = measure_wall_ms(3, 15, [&]() {
            ASSERT_EQ(runner->run_embed_ext(inp, fused_out, nullptr, fused_dbg), WARP_OK);
        });
        const double unfused_ms = measure_wall_ms(3, 15, [&]() {
            ASSERT_EQ(runner->run_embed_ext(inp, unfused_out, nullptr, unfused_dbg), WARP_OK);
        });
        std::cout << std::format(
            "[Gate A2] B={:2d} S={:3d} | fused={:.3f} ms | unfused={:.3f} ms | speedup={:.3f}x | "
            "cos={:.7f}\n",
            sh.b, sh.s, fused_ms, unfused_ms, unfused_ms / fused_ms, cos);
    }
}

TEST_F(EmbeddingGemma2GpuTest, GateA3CommutedVsUncommutedPooling) {
    auto runner =
        create_runner("embeddinggemma-2.warp", WARP_VISION_MODE_DISABLED, WARP_AUDIO_MODE_DISABLED);
    ASSERT_NE(runner, nullptr);

    auto base_ids = *golden_->read_i32("text.text_swa_boundary.input_ids").value;
    const std::array<int, 3U> seq_lens = {32, 128, 640};

    std::cout << "\n=== Empirical A/B Gate A3: Commuted (MeanPool->Proj) vs Uncommuted ===\n";
    for (const int s : seq_lens) {
        std::vector<int32_t> tokens(base_ids.begin(), base_ids.begin() + s);
        const std::array<uint32_t, 2U> offs{0U, static_cast<uint32_t>(s)};
        const EmbeddingGemma2DebugOptions comm_dbg{
            .force_eager = true, .unfused_ple_ablation = false, .uncommuted_pool_ablation = false};
        const EmbeddingGemma2DebugOptions uncomm_dbg{
            .force_eager = true, .unfused_ple_ablation = false, .uncommuted_pool_ablation = true};

        double min_cos = 1.0;
        for (const uint32_t dim : kMrlDims) {
            const core::EmbedRunInput inp{
                .tokens = tokens, .seq_offsets = offs, .media_spans = {}, .dimensions = dim};
            std::vector<float> comm_out;
            std::vector<float> uncomm_out;
            prefill_sentinel(comm_out, dim);
            prefill_sentinel(uncomm_out, dim);
            ASSERT_EQ(runner->run_embed_ext(inp, comm_out, nullptr, comm_dbg), WARP_OK);
            ASSERT_EQ(runner->run_embed_ext(inp, uncomm_out, nullptr, uncomm_dbg), WARP_OK);
            const double cos = vec_cosine_f64(comm_out, uncomm_out);
            min_cos = std::min(min_cos, cos);
            EXPECT_GT(cos, kParityMinCosine) << "S=" << s << " dim=" << dim;
        }

        const core::EmbedRunInput inp768{
            .tokens = tokens, .seq_offsets = offs, .media_spans = {}, .dimensions = 768U};
        std::vector<float> buf;
        const double comm_ms = measure_wall_ms(3, 20, [&]() {
            ASSERT_EQ(runner->run_embed_ext(inp768, buf, nullptr, comm_dbg), WARP_OK);
        });
        const double uncomm_ms = measure_wall_ms(3, 20, [&]() {
            ASSERT_EQ(runner->run_embed_ext(inp768, buf, nullptr, uncomm_dbg), WARP_OK);
        });
        std::cout << std::format(
            "[Gate A3] B=1 S={:3d} | commuted={:.3f} ms | uncommuted={:.3f} ms | "
            "speedup={:.3f}x | min_mrl_cos={:.7f}\n",
            s, comm_ms, uncomm_ms, uncomm_ms / comm_ms, min_cos);
    }
}

TEST_F(EmbeddingGemma2GpuTest, GateA4CudaGraphVsEager) {
    auto runner =
        create_runner("embeddinggemma-2.warp", WARP_VISION_MODE_DISABLED, WARP_AUDIO_MODE_DISABLED);
    ASSERT_NE(runner, nullptr);

    auto base_ids = *golden_->read_i32("text.text_swa_boundary.input_ids").value;
    const std::array<int, 6U> seq_lens = {16, 32, 64, 128, 256, 512};

    std::cout << "\n=== Empirical A/B Gate A4: Bucketed B=1 CUDA Graph vs Eager ===\n";
    for (const int s : seq_lens) {
        std::vector<int32_t> tokens(base_ids.begin(), base_ids.begin() + s);
        const std::array<uint32_t, 2U> offs{0U, static_cast<uint32_t>(s)};

        double min_cos = 1.0;
        const EmbeddingGemma2DebugOptions eager_dbg{
            .force_eager = true, .unfused_ple_ablation = false, .uncommuted_pool_ablation = false};
        for (const uint32_t dim : kMrlDims) {
            const core::EmbedRunInput inp{
                .tokens = tokens, .seq_offsets = offs, .media_spans = {}, .dimensions = dim};
            std::vector<float> graph_out;
            std::vector<float> eager_out;
            prefill_sentinel(graph_out, dim);
            prefill_sentinel(eager_out, dim);

            core::EmbedRunTelemetry g_tel{};
            core::EmbedRunTelemetry e_tel{};
            ASSERT_EQ(runner->run_embed(inp, graph_out, &g_tel), WARP_OK);
            ASSERT_EQ(runner->run_embed_ext(inp, eager_out, &e_tel, eager_dbg), WARP_OK);
            EXPECT_EQ(g_tel.graph_launches, 1ULL);
            EXPECT_EQ(g_tel.eager_launches, 0ULL);
            EXPECT_EQ(e_tel.graph_launches, 0ULL);
            EXPECT_EQ(e_tel.eager_launches, 1ULL);
            assert_valid_unit_embeddings(graph_out, 1U, dim, "gate_a4_graph");

            const double cos = vec_cosine_f64(graph_out, eager_out);
            min_cos = std::min(min_cos, cos);
            EXPECT_GT(cos, kParityMinCosine) << "S=" << s << " dim=" << dim;
        }

        const core::EmbedRunInput inp768{
            .tokens = tokens, .seq_offsets = offs, .media_spans = {}, .dimensions = 768U};
        std::vector<float> buf;
        const double graph_ms =
            measure_wall_ms(5, 40, [&]() { ASSERT_EQ(runner->run_embed(inp768, buf), WARP_OK); });
        const double eager_ms = measure_wall_ms(5, 40, [&]() {
            ASSERT_EQ(runner->run_embed_ext(inp768, buf, nullptr, eager_dbg), WARP_OK);
        });
        std::cout << std::format(
            "[Gate A4] B=1 S={:3d} | graph={:.3f} ms | eager={:.3f} ms | speedup={:.3f}x | "
            "min_mrl_cos={:.7f}\n",
            s, graph_ms, eager_ms, eager_ms / graph_ms, min_cos);
    }

    EXPECT_EQ(runner->captured_graph_count(), 6U);
    EXPECT_EQ(runner->graphs_reserved_bytes(), 6ULL * kEstimatedBytesPerGraph);
    runner->clear_graph_cache();
    EXPECT_EQ(runner->captured_graph_count(), 0U);
    EXPECT_EQ(runner->graphs_reserved_bytes(), 0ULL);
}

TEST_F(EmbeddingGemma2GpuTest, GateA5PrecisionAblationAndRetrievalNdcg) {
    struct VariantSpec {
        std::string_view label;
        std::string_view filename;
        bool strict_bf16_tol;
    };
    const std::array<VariantSpec, 3U> variants = {{
        {"BF16", "embeddinggemma-2.warp", true},
        {"FP8", "embeddinggemma-2-fp8.warp", false},
        {"MXFP8", "embeddinggemma-2-mxfp8.warp", false},
    }};

    const auto& tr = retrieval_json_["text_retrieval"];
    std::vector<std::vector<int32_t>> q_ids;
    for (const auto& q : tr["queries"]) {
        q_ids.push_back(q["input_ids"].get<std::vector<int32_t>>());
    }
    std::vector<std::vector<int32_t>> d_ids;
    for (const auto& d : tr["documents"]) {
        d_ids.push_back(d["input_ids"].get<std::vector<int32_t>>());
    }
    const auto text_qrels = tr["qrels"].get<std::vector<std::vector<int>>>();

    const auto& mm = retrieval_json_["multimodal_retrieval"];
    const auto mm_qrels = mm["qrels"].get<std::vector<std::vector<int>>>();
    auto base_ids = *golden_->read_i32("text.text_swa_boundary.input_ids").value;

    std::cout << "\n=== Empirical A/B Gate A5: BF16 vs FP8 vs MXFP8 Latency, Throughput, Cosine & "
                 "nDCG@10 ===\n";

    for (const VariantSpec& vs : variants) {
        ASSERT_TRUE(std::filesystem::exists(warp_path(vs.filename)))
            << "missing .warp variant: " << vs.filename;

        auto runner = create_runner(vs.filename, WARP_VISION_MODE_ENCODER_REGION,
                                    WARP_AUDIO_MODE_ENCODER_REGION);
        ASSERT_NE(runner, nullptr);

        // 1. B=1 CUDA Graph latency (S=32, 128, 512) & B=64 throughput (S=64, S=128).
        auto bench_b1 = [&](int s) -> double {
            std::vector<int32_t> toks(base_ids.begin(), base_ids.begin() + s);
            const std::array<uint32_t, 2U> offs{0U, static_cast<uint32_t>(s)};
            const core::EmbedRunInput inp{
                .tokens = toks, .seq_offsets = offs, .media_spans = {}, .dimensions = 768U};
            std::vector<float> buf;
            return measure_wall_ms(5, 30,
                                   [&]() { ASSERT_EQ(runner->run_embed(inp, buf), WARP_OK); });
        };
        auto bench_b64_eps = [&](int s) -> double {
            std::vector<int32_t> toks;
            std::vector<uint32_t> offs = {0U};
            toks.reserve(static_cast<size_t>(64 * s));
            for (int i = 0; i < 64; ++i) {
                toks.insert(toks.end(), base_ids.begin(), base_ids.begin() + s);
                offs.push_back(static_cast<uint32_t>(toks.size()));
            }
            const core::EmbedRunInput inp{
                .tokens = toks, .seq_offsets = offs, .media_spans = {}, .dimensions = 768U};
            std::vector<float> buf;
            const double ms =
                measure_wall_ms(3, 10, [&]() { ASSERT_EQ(runner->run_embed(inp, buf), WARP_OK); });
            return 64000.0 / ms;
        };

        const double lat_s32 = bench_b1(32);
        const double lat_s128 = bench_b1(128);
        const double lat_s512 = bench_b1(512);
        const double eps_b64_s64 = bench_b64_eps(64);
        const double eps_b64_s128 = bench_b64_eps(128);

        // 2. Per-modality & per-MRL cosine vs HF BF16 golden.
        auto eval_text_case = [&](std::string_view pfx) -> double {
            auto ids = *golden_->read_i32(std::format("{}.input_ids", pfx)).value;
            const std::array<uint32_t, 2U> offs{0U, static_cast<uint32_t>(ids.size())};
            double min_c = 1.0;
            for (const uint32_t dim : kMrlDims) {
                std::vector<float> out;
                prefill_sentinel(out, dim);
                const warp_status_t st = runner->run_embed(
                    core::EmbedRunInput{
                        .tokens = ids, .seq_offsets = offs, .media_spans = {}, .dimensions = dim},
                    out);
                EXPECT_EQ(st, WARP_OK);
                if (st != WARP_OK) {
                    return 0.0;
                }
                assert_valid_unit_embeddings(out, 1U, dim, vs.label);
                const double c =
                    check_golden_tensor(*golden_, std::format("{}.embed_{}", pfx, dim), to_f64(out),
                                        kGoldenMinCosine, vs.label, vs.strict_bf16_tol);
                min_c = std::min(min_c, c);
            }
            return min_c;
        };

        const double cos_text_q = eval_text_case("text.text_query");
        const double cos_text_d = eval_text_case("text.text_doc");
        const double cos_swa = eval_text_case("text.text_swa_boundary");

        // Vision, audio, trimodal cosine at 768.
        double cos_vis = 0.0;
        {
            auto ids = *golden_->read_i32("vision.vis_textured.input_ids").value;
            auto rgb = *golden_->read_u8("vision.vis_textured.rgb8").value;
            const GoldenTensorEntry* e = golden_->find_tensor("vision.vis_textured.rgb8");
            const auto [off, cnt] =
                find_contiguous_token_span(ids, runner->config().vision.tokens.image_token_id);
            const std::array<uint32_t, 2U> offs{0U, static_cast<uint32_t>(ids.size())};
            const core::EmbedMediaSpan sp{
                .kind = WARP_MEDIA_IMAGE_RGB8,
                .seq_index = 0U,
                .token_offset = off,
                .token_count = cnt,
                .dim0 = static_cast<uint32_t>(e->shape[0]),
                .dim1 = static_cast<uint32_t>(e->shape[1]),
                .dim2 = 3U,
                .host_bytes = std::as_bytes(std::span(rgb)),
            };
            std::vector<float> out;
            prefill_sentinel(out, 768U);
            ASSERT_EQ(runner->run_embed(core::EmbedRunInput{.tokens = ids,
                                                            .seq_offsets = offs,
                                                            .media_spans = std::span(&sp, 1U),
                                                            .dimensions = 768U},
                                        out),
                      WARP_OK);
            assert_valid_unit_embeddings(out, 1U, 768U, vs.label);
            cos_vis = check_golden_tensor(*golden_, "vision.vis_textured.embed_768", to_f64(out),
                                          kGoldenMinCosine, vs.label, vs.strict_bf16_tol);
        }

        double cos_aud = 0.0;
        {
            auto ids = *golden_->read_i32("audio.aud_short_44k.input_ids").value;
            auto mel = *golden_->read_f32("audio.aud_short_44k.mel128_f32").value;
            const GoldenTensorEntry* e = golden_->find_tensor("audio.aud_short_44k.mel128_f32");
            const auto [off, cnt] =
                find_contiguous_token_span(ids, runner->config().audio.tokens.audio_token_id);
            const std::array<uint32_t, 2U> offs{0U, static_cast<uint32_t>(ids.size())};
            const core::EmbedMediaSpan sp{
                .kind = WARP_MEDIA_AUDIO_MEL128,
                .seq_index = 0U,
                .token_offset = off,
                .token_count = cnt,
                .dim0 = static_cast<uint32_t>(e->shape[0]),
                .dim1 = 128U,
                .dim2 = sizeof(float),
                .host_bytes = std::as_bytes(std::span(mel)),
            };
            std::vector<float> out;
            prefill_sentinel(out, 768U);
            ASSERT_EQ(runner->run_embed(core::EmbedRunInput{.tokens = ids,
                                                            .seq_offsets = offs,
                                                            .media_spans = std::span(&sp, 1U),
                                                            .dimensions = 768U},
                                        out),
                      WARP_OK);
            assert_valid_unit_embeddings(out, 1U, 768U, vs.label);
            cos_aud = check_golden_tensor(*golden_, "audio.aud_short_44k.embed_768", to_f64(out),
                                          kGoldenMinCosine, vs.label, vs.strict_bf16_tol);
        }

        double cos_tri = 0.0;
        {
            auto ids = *golden_->read_i32("e2e.e2e_trimodal.input_ids").value;
            auto spans_raw = *golden_->read_i32("e2e.e2e_trimodal.media_spans").value;
            auto rgb = *golden_->read_u8("e2e.e2e_trimodal.image_rgb8").value;
            auto mel = *golden_->read_f32("e2e.e2e_trimodal.audio_mel128_f32").value;
            const GoldenTensorEntry* re = golden_->find_tensor("e2e.e2e_trimodal.image_rgb8");
            const GoldenTensorEntry* me = golden_->find_tensor("e2e.e2e_trimodal.audio_mel128_f32");
            const std::array<uint32_t, 2U> offs{0U, static_cast<uint32_t>(ids.size())};
            const std::array<core::EmbedMediaSpan, 2U> mspans = {
                core::EmbedMediaSpan{
                    .kind = static_cast<warp_media_kind_t>(spans_raw[0]),
                    .seq_index = 0U,
                    .token_offset = static_cast<uint32_t>(spans_raw[1]),
                    .token_count = static_cast<uint32_t>(spans_raw[2]),
                    .dim0 = static_cast<uint32_t>(re->shape[0]),
                    .dim1 = static_cast<uint32_t>(re->shape[1]),
                    .dim2 = 3U,
                    .host_bytes = std::as_bytes(std::span(rgb)),
                },
                core::EmbedMediaSpan{
                    .kind = static_cast<warp_media_kind_t>(spans_raw[3]),
                    .seq_index = 0U,
                    .token_offset = static_cast<uint32_t>(spans_raw[4]),
                    .token_count = static_cast<uint32_t>(spans_raw[5]),
                    .dim0 = static_cast<uint32_t>(me->shape[0]),
                    .dim1 = 128U,
                    .dim2 = sizeof(float),
                    .host_bytes = std::as_bytes(std::span(mel)),
                },
            };
            std::vector<float> out;
            prefill_sentinel(out, 768U);
            ASSERT_EQ(runner->run_embed(core::EmbedRunInput{.tokens = ids,
                                                            .seq_offsets = offs,
                                                            .media_spans = mspans,
                                                            .dimensions = 768U},
                                        out),
                      WARP_OK);
            assert_valid_unit_embeddings(out, 1U, 768U, vs.label);
            cos_tri = check_golden_tensor(*golden_, "e2e.e2e_trimodal.embed_768", to_f64(out),
                                          kGoldenMinCosine, vs.label, vs.strict_bf16_tol);
        }

        // 3. Retrieval nDCG@10 (text) & nDCG@4 (multimodal) across all 4 MRL dims.
        std::array<double, 4U> text_ndcg{};
        std::array<double, 4U> mm_ndcg{};
        for (size_t di = 0U; di < kMrlDims.size(); ++di) {
            const uint32_t dim = kMrlDims[di];
            std::vector<std::vector<float>> q_emb(q_ids.size());
            std::vector<std::vector<float>> d_emb(d_ids.size());
            for (size_t i = 0U; i < q_ids.size(); ++i) {
                const std::array<uint32_t, 2U> offs{0U, static_cast<uint32_t>(q_ids[i].size())};
                prefill_sentinel(q_emb[i], dim);
                ASSERT_EQ(runner->run_embed(core::EmbedRunInput{.tokens = q_ids[i],
                                                                .seq_offsets = offs,
                                                                .media_spans = {},
                                                                .dimensions = dim},
                                            q_emb[i]),
                          WARP_OK);
            }
            for (size_t i = 0U; i < d_ids.size(); ++i) {
                const std::array<uint32_t, 2U> offs{0U, static_cast<uint32_t>(d_ids[i].size())};
                prefill_sentinel(d_emb[i], dim);
                ASSERT_EQ(runner->run_embed(core::EmbedRunInput{.tokens = d_ids[i],
                                                                .seq_offsets = offs,
                                                                .media_spans = {},
                                                                .dimensions = dim},
                                            d_emb[i]),
                          WARP_OK);
            }
            text_ndcg[di] = evaluate_mean_ndcg(q_emb, d_emb, text_qrels, 10U);

            const auto& pairs = mm["pairs"];
            std::vector<std::vector<float>> t_emb(pairs.size());
            std::vector<std::vector<float>> m_emb(pairs.size());
            for (size_t i = 0U; i < pairs.size(); ++i) {
                const std::string pid = pairs[i]["id"].get<std::string>();
                const std::string mod = pairs[i]["modality"].get<std::string>();
                auto tids =
                    *golden_->read_i32(std::format("retrieval.{}.text_input_ids", pid)).value;
                const std::array<uint32_t, 2U> toffs{0U, static_cast<uint32_t>(tids.size())};
                prefill_sentinel(t_emb[i], dim);
                ASSERT_EQ(runner->run_embed(core::EmbedRunInput{.tokens = tids,
                                                                .seq_offsets = toffs,
                                                                .media_spans = {},
                                                                .dimensions = dim},
                                            t_emb[i]),
                          WARP_OK);

                auto mids =
                    *golden_->read_i32(std::format("retrieval.{}.media_input_ids", pid)).value;
                const std::array<uint32_t, 2U> moffs{0U, static_cast<uint32_t>(mids.size())};
                prefill_sentinel(m_emb[i], dim);
                if (mod == "image") {
                    auto rgb = *golden_->read_u8(std::format("retrieval.{}.rgb8", pid)).value;
                    const auto [off, cnt] = find_contiguous_token_span(
                        mids, runner->config().vision.tokens.image_token_id);
                    const core::EmbedMediaSpan sp{
                        .kind = WARP_MEDIA_IMAGE_RGB8,
                        .seq_index = 0U,
                        .token_offset = off,
                        .token_count = cnt,
                        .dim0 = pairs[i]["height"].get<uint32_t>(),
                        .dim1 = pairs[i]["width"].get<uint32_t>(),
                        .dim2 = 3U,
                        .host_bytes = std::as_bytes(std::span(rgb)),
                    };
                    ASSERT_EQ(
                        runner->run_embed(core::EmbedRunInput{.tokens = mids,
                                                              .seq_offsets = moffs,
                                                              .media_spans = std::span(&sp, 1U),
                                                              .dimensions = dim},
                                          m_emb[i]),
                        WARP_OK);
                } else {
                    auto mel =
                        *golden_->read_f32(std::format("retrieval.{}.mel128_f32", pid)).value;
                    const auto [off, cnt] = find_contiguous_token_span(
                        mids, runner->config().audio.tokens.audio_token_id);
                    const core::EmbedMediaSpan sp{
                        .kind = WARP_MEDIA_AUDIO_MEL128,
                        .seq_index = 0U,
                        .token_offset = off,
                        .token_count = cnt,
                        .dim0 = pairs[i]["mel_frames"].get<uint32_t>(),
                        .dim1 = 128U,
                        .dim2 = sizeof(float),
                        .host_bytes = std::as_bytes(std::span(mel)),
                    };
                    ASSERT_EQ(
                        runner->run_embed(core::EmbedRunInput{.tokens = mids,
                                                              .seq_offsets = moffs,
                                                              .media_spans = std::span(&sp, 1U),
                                                              .dimensions = dim},
                                          m_emb[i]),
                        WARP_OK);
                }
            }
            mm_ndcg[di] = evaluate_mean_ndcg(t_emb, m_emb, mm_qrels, 4U);
        }

        const double ref_text_768 = tr["by_dim"]["768"]["mean_ndcg_at_10"].get<double>();
        const double ref_mm_768 = mm["by_dim"]["768"]["mean_ndcg_at_4"].get<double>();
        std::cout << std::format(
            "[Gate A5] {:5s} | B1(32/128/512)={:.3f}/{:.3f}/{:.3f} ms | "
            "B64(64/128)={:.1f}/{:.1f} emb/s\n"
            "          cos(q/d/swa/vis/aud/tri)={:.5f}/{:.5f}/{:.5f}/{:.5f}/{:.5f}/{:.5f}\n"
            "          text nDCG@10 (768/512/256/128)={:.4f}/{:.4f}/{:.4f}/{:.4f} (ref768={:.4f}, "
            "delta={:+.4f})\n"
            "          mm   nDCG@4  (768/512/256/128)={:.4f}/{:.4f}/{:.4f}/{:.4f} "
            "(ref768={:.4f})\n",
            vs.label, lat_s32, lat_s128, lat_s512, eps_b64_s64, eps_b64_s128, cos_text_q,
            cos_text_d, cos_swa, cos_vis, cos_aud, cos_tri, text_ndcg[0], text_ndcg[1],
            text_ndcg[2], text_ndcg[3], ref_text_768, text_ndcg[0] - ref_text_768, mm_ndcg[0],
            mm_ndcg[1], mm_ndcg[2], mm_ndcg[3], ref_mm_768);

        if (vs.strict_bf16_tol) {
            EXPECT_NEAR(text_ndcg[0], ref_text_768, 0.01);
            EXPECT_NEAR(mm_ndcg[0], ref_mm_768, 0.01);
        } else {
            EXPECT_GT(text_ndcg[0], 0.85) << vs.label << " retrieval nDCG@10 collapsed";
        }
    }
}

} // namespace
} // namespace warp::models::embeddinggemma2
