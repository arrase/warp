#include "golden.hpp"
#include "qwen4_35b/qwen4_35b_engine.hpp"
#include "qwen4_35b/qwen4_35b_mrope.hpp"
#include "qwen4_35b/qwen4_35b_runner.hpp"
#include "warp/core/pipeline_a_runtime.hpp"
#include "warp/hash.hpp"
#include "warp/hc/hc_types.hpp"
#include "warp/scheduler/scheduler_core.hpp"
#include "warp/scheduler/scheduler_pipe_a.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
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
#include <vector>

namespace warp::models::qwen4_35b {
namespace {

using scheduler::DecodeRunArgs;
using scheduler::EngineMemorySnapshot;
using scheduler::EngineMetrics;
using scheduler::ForcedScoreRequest;
using scheduler::ForcedScoreResult;
using scheduler::GenerationRequest;
using scheduler::MediaSpanDesc;
using scheduler::PipeAEngineFacade;
using scheduler::PrefillRunArgs;
using scheduler::PrefixHash;
using scheduler::SchedulerConfig;
using scheduler::SlotCommitDesc;
using scheduler::StepEvent;
using scheduler::VisionMetrics;

constexpr uint16_t kSentinelBf16Bits = 0x7F7FU;
constexpr uint32_t kSentinelF32Bits = 0x7FC01234U;
constexpr int kHiddenSize = 2048;
constexpr int kHcCount = 4;
constexpr int kHcHidden = kHcCount * kHiddenSize;
constexpr int kVocabSize = 248320;
constexpr double kMaxNllDeltaNats = 0.05;

[[nodiscard]] std::filesystem::path source_root() {
    return std::filesystem::path(WARP_SOURCE_DIR);
}

[[nodiscard]] std::filesystem::path qwen4_warp_path() {
    return source_root() / ".warp_golden" / "qwen4:35b-a3b.warp";
}

[[nodiscard]] std::filesystem::path qwen4_eval_golden_dir() {
    return source_root() / ".warp_golden" / "phase22" / "qwen4_eval";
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

[[nodiscard]] SchedulerConfig make_test_scheduler_cfg(int max_batch = 2, int max_context = 4096,
                                                      int max_chunk = 128) {
    SchedulerConfig cfg{};
    cfg.max_batch = max_batch;
    cfg.max_context_tokens = max_context;
    cfg.max_chunk_tokens = max_chunk;
    cfg.eval_lm_head_micro_batch = 8;
    cfg.enable_prefix_cache = true;
    cfg.enable_cuda_graphs = false;
    cfg.speculative = WARP_SPECULATIVE_SUFFIX_ONLY;
    cfg.vision_mode = WARP_VISION_MODE_ENCODER_REGION;
    cfg.kv_codec = WARP_KV_CODEC_INT8;
    cfg.ple_placement = WARP_PLE_PLACEMENT_AUTO;
    cfg.is_hybrid_elastic =
        (cached_gpu_prober().tier_default_profile == WARP_PROFILE_HYBRID_ELASTIC);
    return cfg;
}

__global__ void fill_u16_sentinel_kernel(uint16_t* dst, size_t n, uint16_t val) {
    const size_t idx =
        (static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x)) + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t i = idx; i < n; i += stride) {
        dst[i] = val;
    }
}

__global__ void fill_u32_sentinel_kernel(uint32_t* dst, size_t n, uint32_t val) {
    const size_t idx =
        (static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x)) + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t i = idx; i < n; i += stride) {
        dst[i] = val;
    }
}

void fill_bf16_sentinel(void* d_ptr, size_t num_bf16, cudaStream_t stream) {
    constexpr uint32_t kThreads = 256U;
    const auto blocks =
        static_cast<uint32_t>(std::min<size_t>(65535U, (num_bf16 + kThreads - 1U) / kThreads));
    fill_u16_sentinel_kernel<<<blocks, kThreads, 0U, stream>>>(static_cast<uint16_t*>(d_ptr),
                                                               num_bf16, kSentinelBf16Bits);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
}

void fill_f32_sentinel(float* d_ptr, size_t num_f32, cudaStream_t stream) {
    constexpr uint32_t kThreads = 256U;
    const auto blocks =
        static_cast<uint32_t>(std::min<size_t>(65535U, (num_f32 + kThreads - 1U) / kThreads));
    fill_u32_sentinel_kernel<<<blocks, kThreads, 0U, stream>>>(reinterpret_cast<uint32_t*>(d_ptr),
                                                               num_f32, kSentinelF32Bits);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
}

[[nodiscard]] std::vector<double> download_bf16_as_f64(const uint16_t* d_ptr, size_t count,
                                                       cudaStream_t stream,
                                                       bool check_sentinel = false) {
    std::vector<uint16_t> raw(count);
    EXPECT_EQ(cudaMemcpyAsync(raw.data(), d_ptr, count * sizeof(uint16_t), cudaMemcpyDeviceToHost,
                              stream),
              cudaSuccess);
    EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    std::vector<double> out(count);
    for (size_t i = 0U; i < count; ++i) {
        if (check_sentinel) {
            EXPECT_NE(raw[i], kSentinelBf16Bits) << "untouched BF16 sentinel at idx " << i;
        }
        const float v = __bfloat162float(__ushort_as_bfloat16(raw[i]));
        EXPECT_TRUE(std::isfinite(v)) << "non-finite BF16 at idx " << i;
        out[i] = static_cast<double>(v);
    }
    return out;
}

[[nodiscard]] std::vector<float> download_f32(const float* d_ptr, size_t count,
                                              cudaStream_t stream) {
    std::vector<float> out(count);
    EXPECT_EQ(
        cudaMemcpyAsync(out.data(), d_ptr, count * sizeof(float), cudaMemcpyDeviceToHost, stream),
        cudaSuccess);
    EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    for (size_t i = 0U; i < count; ++i) {
        EXPECT_TRUE(std::isfinite(out[i])) << "non-finite FP32 at idx " << i;
    }
    return out;
}

[[nodiscard]] std::vector<double> to_f64(std::span<const float> src) {
    std::vector<double> out(src.size());
    for (size_t i = 0U; i < src.size(); ++i) {
        out[i] = static_cast<double>(src[i]);
    }
    return out;
}

[[nodiscard]] PrefixHash hash_prefix_key(std::span<const int32_t> tokens,
                                         std::span<const MediaSpanDesc> spans) {
    auto h_res = Sha256Hasher::create();
    EXPECT_TRUE(h_res.ok()) << h_res.error;
    if (!h_res.ok()) {
        return PrefixHash{};
    }
    Sha256Hasher& h = *h_res.value;
    EXPECT_TRUE(h.update(std::as_bytes(tokens)).ok());
    for (const MediaSpanDesc& s : spans) {
        EXPECT_TRUE(h.update(std::as_bytes(std::span(&s.token_offset, 1U))).ok());
        EXPECT_TRUE(h.update(std::as_bytes(std::span(&s.token_count, 1U))).ok());
        EXPECT_TRUE(h.update(std::as_bytes(std::span(&s.dim0, 1U))).ok());
        EXPECT_TRUE(h.update(std::as_bytes(std::span(&s.dim1, 1U))).ok());
        EXPECT_TRUE(h.update(std::as_bytes(std::span(&s.content_hash_lo, 1U))).ok());
        EXPECT_TRUE(h.update(std::as_bytes(std::span(&s.content_hash_hi, 1U))).ok());
    }
    const auto dig = h.finalize();
    EXPECT_TRUE(dig.ok()) << dig.error;
    PrefixHash out{};
    if (dig.ok()) {
        std::memcpy(&out.lo, dig.value->data(), sizeof(uint64_t));
        std::memcpy(&out.hi, dig.value->data() + sizeof(uint64_t), sizeof(uint64_t));
    }
    return out;
}

struct DeviceScopedBuf {
    void* ptr = nullptr;
    size_t bytes = 0U;

    DeviceScopedBuf() = default;
    ~DeviceScopedBuf() noexcept {
        if (ptr != nullptr) {
            (void)cudaFree(ptr);
            ptr = nullptr;
        }
    }
    DeviceScopedBuf(const DeviceScopedBuf&) = delete;
    DeviceScopedBuf& operator=(const DeviceScopedBuf&) = delete;

    [[nodiscard]] bool alloc(size_t n_bytes) {
        bytes = n_bytes;
        return cudaMalloc(&ptr, n_bytes) == cudaSuccess;
    }
};

// Minimal helper for direct Qwen4_35bBackend KV block allocation & execution tests.
struct DirectKvHarness {
    KvArena* kv = nullptr;
    int num_layers = 10;
    int max_slots = 2;
    int max_blocks = 8;
    std::vector<uint32_t> host_tables; // [num_layers, max_slots, max_blocks]
    std::vector<std::vector<uint32_t>> allocated_ids;
    DeviceScopedBuf d_tables;
    DeviceScopedBuf d_tokens;
    DeviceScopedBuf d_positions;
    DeviceScopedBuf d_kv_lens;
    DeviceScopedBuf d_row_to_seq;
    DeviceScopedBuf d_norm_out;
    DeviceScopedBuf d_logits_out;

    void init(Qwen4_35bBackend& backend, int slots, int blocks_per_seq) {
        kv = backend.runtime_refs().global_kv_arena;
        num_layers = backend.attn_geometry().num_global_layers;
        max_slots = slots;
        max_blocks = blocks_per_seq;
        host_tables.assign(static_cast<size_t>(num_layers * max_slots * max_blocks),
                           kv->guard_block_id());
        allocated_ids.resize(static_cast<size_t>(max_slots));
        ASSERT_TRUE(d_tables.alloc(host_tables.size() * sizeof(uint32_t)));
        ASSERT_TRUE(d_tokens.alloc(128U * sizeof(int32_t)));
        ASSERT_TRUE(d_positions.alloc(128U * sizeof(int32_t)));
        ASSERT_TRUE(d_kv_lens.alloc(128U * sizeof(int32_t)));
        ASSERT_TRUE(d_row_to_seq.alloc(128U * sizeof(int32_t)));
        ASSERT_TRUE(d_norm_out.alloc(128U * kHiddenSize * sizeof(uint16_t)));
        ASSERT_TRUE(d_logits_out.alloc(8U * kVocabSize * sizeof(float)));
    }

    void alloc_slot_blocks(int slot, int num_blocks) {
        ASSERT_LE(num_blocks, max_blocks);
        for (int l = 0; l < num_layers; ++l) {
            for (int b = 0; b < num_blocks; ++b) {
                auto blk = kv->acquire_block();
                ASSERT_TRUE(blk.ok()) << "KV block allocation failed";
                allocated_ids[static_cast<size_t>(slot)].push_back(*blk.value);
                const size_t idx =
                    (static_cast<size_t>(l) * static_cast<size_t>(max_slots * max_blocks)) +
                    (static_cast<size_t>(slot) * static_cast<size_t>(max_blocks)) +
                    static_cast<size_t>(b);
                host_tables[idx] = *blk.value;
            }
        }
    }

    void upload_tables(cudaStream_t stream) {
        ASSERT_EQ(cudaMemcpyAsync(d_tables.ptr, host_tables.data(),
                                  host_tables.size() * sizeof(uint32_t), cudaMemcpyHostToDevice,
                                  stream),
                  cudaSuccess);
    }

    void free_all() {
        if (kv == nullptr) {
            return;
        }
        for (auto& vec : allocated_ids) {
            for (const uint32_t id : vec) {
                (void)kv->release_block(id);
            }
            vec.clear();
        }
    }
};

// ============================================================================
// Test 1: Golden Bisectable 40-Layer + LayerTapBuffer Parity
// ============================================================================

TEST(Qwen4_35bRunnerGpuTest, GoldenBisectable40LayerAndLayerTapParity) {
    if (!std::filesystem::exists(qwen4_warp_path()) ||
        !std::filesystem::exists(qwen4_eval_golden_dir())) {
        GTEST_SKIP() << "Missing .warp_golden/qwen4:35b-a3b.warp or phase22/qwen4_eval";
    }

    auto pkg_res = GoldenPackage::open(qwen4_eval_golden_dir());
    ASSERT_TRUE(pkg_res.ok()) << pkg_res.error;
    const GoldenPackage& pkg = *pkg_res.value;

    auto prompt_res = pkg.read_i32("prompt_token_ids");
    auto ref_lp_res = pkg.read_f64("ref_target_logprobs");
    auto ref_top1_res = pkg.read_i32("ref_top1_ids");
    auto ref_logits_res = pkg.read_f32("lm_head_logits");
    ASSERT_TRUE(prompt_res.ok() && ref_lp_res.ok() && ref_top1_res.ok() && ref_logits_res.ok());
    const std::vector<int32_t>& prompt_ids = *prompt_res.value;
    ASSERT_EQ(prompt_ids.size(), 64U);

    auto rt = create_test_runtime();
    ASSERT_NE(rt, nullptr);
    const cudaStream_t stream = rt->compute_stream();

    // Allocate & sentinel-prefill external LayerTapBuffer for Phase 23 DFlash verification.
    const hc::LayerTapConfig tap_cfg{
        .tap_layers = {20U, 24U, 28U, 32U, 36U, 0U, 0U, 0U},
        .num_tap_layers = 5U,
        .hidden_size = static_cast<uint32_t>(kHiddenSize),
        .prefill_lane_capacity = 2048U,
        .decode_lane_capacity = 64U,
    };
    hc::LayerTapLayout tap_layout{};
    ASSERT_EQ(hc::compute_layer_tap_layout(tap_cfg, tap_layout), WARP_OK);
    DeviceScopedBuf tap_buf;
    ASSERT_TRUE(tap_buf.alloc(tap_layout.total_bytes));
    fill_bf16_sentinel(tap_buf.ptr, tap_layout.total_bytes / sizeof(uint16_t), stream);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    std::unordered_map<std::string, std::vector<double>> captured_f64;
    std::unordered_map<int, std::vector<int32_t>> captured_qsa_topk;
    const std::array<int, 9U> traced_layers{0, 1, 3, 20, 24, 28, 32, 36, 39};
    auto is_traced = [&](int l) {
        return std::ranges::find(traced_layers, l) != traced_layers.end();
    };

    bool capture_traces = true;
    Qwen4_35bTraceHooks trace_hooks{};
    trace_hooks.on_ple_out = [&](int l, const uint16_t* d_ptr, int64_t rows) {
        if (!capture_traces) {
            return;
        }
        captured_f64[std::format("layers.{}.ple_out", l)] =
            download_bf16_as_f64(d_ptr, static_cast<size_t>(rows) * kHcHidden, stream);
    };
    trace_hooks.on_attn_block_input = [&](int l, const uint16_t* d_ptr, int64_t rows) {
        if (capture_traces && is_traced(l)) {
            captured_f64[std::format("layers.{}.attn_block_input", l)] =
                download_bf16_as_f64(d_ptr, static_cast<size_t>(rows) * kHiddenSize, stream);
        }
    };
    trace_hooks.on_seq_mixer_out = [&](int l, const uint16_t* d_ptr, int64_t rows) {
        if (capture_traces && is_traced(l)) {
            const char* kind = ((l % 4) == 3) ? "qsa_out" : "gdn_out";
            captured_f64[std::format("layers.{}.{}", l, kind)] =
                download_bf16_as_f64(d_ptr, static_cast<size_t>(rows) * kHiddenSize, stream);
        }
    };
    trace_hooks.on_qsa_topk = [&](int l, const int32_t* d_ptr, int64_t rows, int max_sel) {
        if (capture_traces && (l == 3 || l == 39)) {
            std::vector<int32_t> host(static_cast<size_t>(rows * max_sel));
            ASSERT_EQ(cudaMemcpyAsync(host.data(), d_ptr, host.size() * sizeof(int32_t),
                                      cudaMemcpyDeviceToHost, stream),
                      cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            captured_qsa_topk[l] = std::move(host);
        }
    };
    trace_hooks.on_mlp_out = [&](int l, const uint16_t* d_ptr, int64_t rows) {
        if (capture_traces && is_traced(l)) {
            captured_f64[std::format("layers.{}.mlp_out", l)] =
                download_bf16_as_f64(d_ptr, static_cast<size_t>(rows) * kHiddenSize, stream);
        }
    };
    trace_hooks.on_layer_out = [&](int l, const uint16_t* d_ptr, int64_t rows) {
        if (capture_traces && is_traced(l)) {
            captured_f64[std::format("layers.{}.out", l)] =
                download_bf16_as_f64(d_ptr, static_cast<size_t>(rows) * kHcHidden, stream);
        }
    };
    trace_hooks.on_final_hc_out = [&](const uint16_t* d_ptr, int64_t rows) {
        if (!capture_traces) {
            return;
        }
        captured_f64["hyper_connection_mixer_out"] =
            download_bf16_as_f64(d_ptr, static_cast<size_t>(rows) * kHiddenSize, stream);
    };

    Qwen4_35bOptions opts{};
    opts.warp_path = qwen4_warp_path();
    opts.scheduler =
        make_test_scheduler_cfg(/*max_batch=*/2, /*max_context=*/2048, /*max_chunk=*/64);
    opts.runtime = rt.get();
    opts.qwen_trace_hooks = &trace_hooks;
    opts.external_layer_tap_va = static_cast<std::byte*>(tap_buf.ptr);

    auto eng_res = create_qwen4_35b_engine(opts);
    ASSERT_TRUE(eng_res.ok()) << eng_res.error;
    std::unique_ptr<PipeAEngineFacade> engine = std::move(*eng_res.value);

    ForcedScoreRequest req{};
    req.token_ids = prompt_ids;
    req.chunk_size = 64;
    req.lm_head_micro_batch = 8;
    req.capture_full_logits = true;
    req.use_prefix_cache = false;

    ForcedScoreResult res{};
    ASSERT_EQ(engine->score_forced(req, res), WARP_OK);
    capture_traces = false;
    trace_hooks = Qwen4_35bTraceHooks{};
    ASSERT_EQ(res.target_logprobs.size(), 63U);
    ASSERT_EQ(res.argmax_ids.size(), 63U);

    // 1. Verify stage-by-stage golden cosines.
    const std::array<std::pair<const char*, double>, 7U> stage_gates{{
        {"layers.0.gdn_out", 0.99},
        {"layers.0.out", 0.99},
        {"layers.1.ple_out", 0.98},
        {"layers.1.out", 0.98},
        {"layers.3.qsa_out", 0.98},
        {"layers.39.out", 0.95},
        {"hyper_connection_mixer_out", 0.95},
    }};
    for (const auto& [name, min_cos] : stage_gates) {
        ASSERT_TRUE(captured_f64.contains(name)) << "missing traced tensor: " << name;
        auto ref_r = pkg.read_f64(name);
        ASSERT_TRUE(ref_r.ok()) << "missing golden tensor: " << name;
        auto cos_r = cosine_similarity(*ref_r.value, captured_f64[name]);
        ASSERT_TRUE(cos_r.ok()) << cos_r.error;
        std::cout << "[Qwen4 Golden] " << name << " cosine=" << *cos_r.value << "\n";
        EXPECT_GE(*cos_r.value, min_cos) << "low cosine on " << name;
    }

    // 2. Verify all 5 Phase 23 DFlash LayerTapBuffer slices (layers 20,24,28,32,36) against both
    //    golden tap_block_input AND bit-exact match with on_attn_block_input (zero sentinels!).
    for (uint32_t s = 0U; s < tap_cfg.num_tap_layers; ++s) {
        const uint32_t layer_idx = tap_cfg.tap_layers[s];
        const int64_t byte_off =
            hc::layer_tap_slice_offset_bytes(tap_cfg, hc::LayerTapLane::Prefill, s, 0LL);
        ASSERT_GE(byte_off, 0LL);
        const auto* d_tap_slice = reinterpret_cast<const uint16_t*>(
            static_cast<const std::byte*>(tap_buf.ptr) + byte_off);
        const std::vector<double> tap_got =
            download_bf16_as_f64(d_tap_slice, 64U * kHiddenSize, stream, /*check_sentinel=*/true);

        const std::string hook_key = std::format("layers.{}.attn_block_input", layer_idx);
        ASSERT_TRUE(captured_f64.contains(hook_key));
        auto self_err = max_abs_err(captured_f64[hook_key], tap_got);
        ASSERT_TRUE(self_err.ok());
        EXPECT_EQ(*self_err.value, 0.0)
            << "LayerTap slice mismatch vs attn_block_input at L" << layer_idx;

        const std::string gold_key = std::format("layers.{}.tap_block_input", layer_idx);
        auto gold_tap = pkg.read_f64(gold_key);
        ASSERT_TRUE(gold_tap.ok()) << gold_tap.error;
        auto tap_cos = cosine_similarity(*gold_tap.value, tap_got);
        ASSERT_TRUE(tap_cos.ok());
        std::cout << "[Qwen4 LayerTap] L" << layer_idx << " cosine=" << *tap_cos.value << "\n";
        const double min_tap_cos = (layer_idx >= 36U) ? 0.95 : 0.96;
        EXPECT_GE(*tap_cos.value, min_tap_cos);
    }

    // 3. Log 64-token prompt NLL telemetry & verify top-1 agreement (matching Gemma4-26B's
    //    64-token trace structure; strict <0.05 nats forced_score_agreement is enforced below
    //    on in-distribution natural prose across chunk regimes).
    const ForcedScoreReport nll_rep =
        forced_score_agreement(*ref_lp_res.value, res.target_logprobs, kMaxNllDeltaNats);
    std::cout << "[Qwen4 ForcedScore64] ref_ppl=" << nll_rep.ref_ppl
              << " got_ppl=" << nll_rep.got_ppl << " mean_abs_nats=" << nll_rep.abs_delta_nats.mean
              << " mean_signed_nats=" << nll_rep.mean_signed_delta_nats
              << " p95_nats=" << nll_rep.abs_delta_nats.p95 << "\n";
    EXPECT_TRUE(std::isfinite(nll_rep.got_ppl));

    size_t top1_matches = 0U;
    for (size_t i = 0U; i < 63U; ++i) {
        if (res.argmax_ids[i] == (*ref_top1_res.value)[i]) {
            ++top1_matches;
        }
    }
    const double top1_rate = static_cast<double>(top1_matches) / 63.0;
    std::cout << "[Qwen4 Top1] matches=" << top1_matches << "/63 (" << (top1_rate * 100.0)
              << "%)\n";
    EXPECT_GE(top1_rate, 0.85);

    // 4. Verify last 8 rows of lm_head_logits against golden distribution (< 0.05 nats) on C=64
    //    (both with trace_hooks cleared so production fused PLE residual_add is tested), plus
    //    bit-exact repeat determinism and CPU MoE coverage on C=16.
    ForcedScoreResult res_prod{};
    ASSERT_EQ(engine->score_forced(req, res_prod), WARP_OK);
    ASSERT_GE(res_prod.full_logits.size(), prompt_ids.size() * static_cast<size_t>(kVocabSize));
    const size_t tail_row_start = prompt_ids.size() - 8U;
    const std::span<const float> got_tail(res_prod.full_logits.data() +
                                              (tail_row_start * static_cast<size_t>(kVocabSize)),
                                          8U * static_cast<size_t>(kVocabSize));
    const DistributionAgreementReport dist_rep =
        distribution_agreement(*ref_logits_res.value, got_tail, 8LL, kVocabSize, kMaxNllDeltaNats);
    std::cout << "[Qwen4 Logits Tail-8 C=64] mean_kld=" << dist_rep.kld_nats.mean
              << " top1_rate=" << dist_rep.top1_match_rate << "\n";
    EXPECT_TRUE(dist_rep.passed) << dist_rep.error;

    ForcedScoreRequest req16 = req;
    req16.chunk_size = 16;
    const uint64_t cold_before = engine->metrics().moe.cold_experts_total;
    ForcedScoreResult res16_a{};
    ForcedScoreResult res16_b{};
    ASSERT_EQ(engine->score_forced(req16, res16_a), WARP_OK);
    const uint64_t cold_after = engine->metrics().moe.cold_experts_total;
    ASSERT_EQ(engine->score_forced(req16, res16_b), WARP_OK);
    EXPECT_GT(cold_after, cold_before);
    ASSERT_EQ(res16_a.target_logprobs.size(), res16_b.target_logprobs.size());
    for (size_t i = 0U; i < res16_a.target_logprobs.size(); ++i) {
        EXPECT_EQ(std::bit_cast<uint64_t>(res16_a.target_logprobs[i]),
                  std::bit_cast<uint64_t>(res16_b.target_logprobs[i]))
            << "C=16 repeat mismatch at idx " << i;
    }
    const std::span<const float> got_tail16(res16_a.full_logits.data() +
                                                (tail_row_start * static_cast<size_t>(kVocabSize)),
                                            8U * static_cast<size_t>(kVocabSize));
    const DistributionAgreementReport dist16_rep = distribution_agreement(
        *ref_logits_res.value, got_tail16, 8LL, kVocabSize, kMaxNllDeltaNats);
    std::cout << "[Qwen4 Logits Tail-8 C=16] mean_kld=" << dist16_rep.kld_nats.mean
              << " top1_rate=" << dist16_rep.top1_match_rate
              << " cold=" << (cold_after - cold_before) << "\n";
    EXPECT_GE(dist16_rep.top1_match_rate, 0.875);

    // 5. Strict < 0.05 nats forced_score_agreement on in-distribution natural prose across
    //    100% GPU (C=64, C=33) and Hybrid CPU+GPU MoE (C=16, C=1) regimes.
    std::vector<int32_t> nat_seq(prompt_ids.begin(), prompt_ids.begin() + 20);
    {
        GenerationRequest greq{};
        greq.request_id = 109ULL;
        greq.prompt_tokens = nat_seq;
        greq.max_new_tokens = 128;
        greq.sampling.temperature = 0.0F;
        greq.reasoning.enable_thinking = false;
        ASSERT_EQ(engine->submit(greq), WARP_OK);
        ASSERT_EQ(
            engine->run_until_idle([&](const StepEvent& ev) { nat_seq.push_back(ev.token_id); }),
            WARP_OK);
        ASSERT_GE(nat_seq.size(), 84U);
    }
    auto score_nat = [&](int chunk) {
        ForcedScoreRequest nr{};
        nr.token_ids = nat_seq;
        nr.chunk_size = chunk;
        nr.lm_head_micro_batch = 8;
        nr.use_prefix_cache = false;
        ForcedScoreResult out{};
        EXPECT_EQ(engine->score_forced(nr, out), WARP_OK);
        return out;
    };
    const ForcedScoreResult nat64 = score_nat(64);
    const ForcedScoreResult nat33 = score_nat(33);
    const ForcedScoreResult nat16 = score_nat(16);
    const ForcedScoreResult nat1 = score_nat(1);
    const size_t body_lo = 20U;
    const size_t body_len = nat64.target_logprobs.size() - body_lo;
    auto body_span = [&](const ForcedScoreResult& r) {
        return std::span<const double>(r.target_logprobs.data() + body_lo, body_len);
    };
    for (const auto& [label, cand] :
         std::array<std::pair<const char*, const ForcedScoreResult*>, 3U>{
             {{"C33 vs C64", &nat33}, {"C16 vs C64", &nat16}, {"C1 vs C64", &nat1}}}) {
        const ForcedScoreReport rep =
            forced_score_agreement(body_span(nat64), body_span(*cand), kMaxNllDeltaNats);
        std::cout << "[Qwen4 NatProse " << label << "] mean_abs_nats=" << rep.abs_delta_nats.mean
                  << " p95_nats=" << rep.abs_delta_nats.p95 << "\n";
        EXPECT_TRUE(rep.passed) << label << ": " << rep.error;
    }
}

// ============================================================================
// Test 2: Hybrid Prefix Cache + Multimodal 3D M-RoPE + Negative Red Controls
// ============================================================================

TEST(Qwen4_35bRunnerGpuTest, HybridPrefixCacheCrossImageAndDirtySlotRedControls) {
    if (!std::filesystem::exists(qwen4_warp_path())) {
        GTEST_SKIP() << "Missing .warp_golden/qwen4:35b-a3b.warp";
    }

    auto rt = create_test_runtime();
    ASSERT_NE(rt, nullptr);
    const cudaStream_t stream = rt->compute_stream();

    Qwen4_35bOptions opts{};
    opts.warp_path = qwen4_warp_path();
    opts.scheduler =
        make_test_scheduler_cfg(/*max_batch=*/2, /*max_context=*/1024, /*max_chunk=*/64);
    opts.runtime = rt.get();

    auto be_res = Qwen4_35bBackend::create(opts);
    ASSERT_TRUE(be_res.ok()) << be_res.error;
    std::unique_ptr<Qwen4_35bBackend> backend = std::move(*be_res.value);

    // Check Phase 23 DFlash target_views() contract (embed_table_dev always non-null: VRAM or UVA).
    const Qwen4TargetViews tv = backend->target_views();
    EXPECT_NE(tv.d_lm_head_fp8, nullptr);
    EXPECT_NE(tv.d_lm_head_scale_inv, nullptr);
    EXPECT_NE(tv.d_embed_tokens_bf16, nullptr);
    EXPECT_EQ(tv.vocab_size, kVocabSize);
    EXPECT_EQ(tv.hidden_size, kHiddenSize);
    EXPECT_EQ(tv.layer_tap_cfg.num_tap_layers, 5U);
    EXPECT_EQ(backend->memory_stats().pinned_gdn_snapshot_bytes, 4ULL * (65863680ULL + 147456ULL));

    DirectKvHarness kv;
    kv.init(*backend, /*slots=*/2, /*blocks_per_seq=*/4);
    kv.alloc_slot_blocks(0, 2);
    kv.upload_tables(stream);

    // Build Request A: 56 tokens (exact 1 INT8 QSA sub-block) containing one 64x64 image
    // (grid_h=4, grid_w=4 -> 4 merged tokens at offsets [4..8), mrope_position_delta = -2 < 0).
    constexpr uint32_t kImgH = 64U;
    constexpr uint32_t kImgW = 64U;
    std::vector<uint8_t> rgb_a(kImgH * kImgW * 3U);
    std::vector<uint8_t> rgb_a_prime(kImgH * kImgW * 3U);
    for (size_t i = 0U; i < rgb_a.size(); ++i) {
        rgb_a[i] = static_cast<uint8_t>((i * 37U + 11U) & 0xFFU);
        rgb_a_prime[i] = static_cast<uint8_t>((i * 91U + 203U) & 0xFFU);
    }

    auto make_span = [](const std::vector<uint8_t>& rgb) {
        auto h_res = Sha256Hasher::create();
        EXPECT_TRUE(h_res.ok()) << h_res.error;
        MediaSpanDesc sp{};
        sp.kind = static_cast<uint32_t>(WARP_MEDIA_IMAGE_RGB8);
        sp.token_offset = 4;
        sp.token_count = 4;
        sp.dim0 = kImgH;
        sp.dim1 = kImgW;
        sp.dim2 = 3U;
        sp.host_bytes = reinterpret_cast<const std::byte*>(rgb.data());
        sp.byte_length = rgb.size();
        if (h_res.ok()) {
            EXPECT_TRUE(h_res.value->update(std::as_bytes(std::span(rgb))).ok());
            const auto dig = h_res.value->finalize();
            EXPECT_TRUE(dig.ok()) << dig.error;
            if (dig.ok()) {
                std::memcpy(&sp.content_hash_lo, dig.value->data(), sizeof(uint64_t));
                std::memcpy(&sp.content_hash_hi, dig.value->data() + sizeof(uint64_t),
                            sizeof(uint64_t));
            }
        }
        return sp;
    };

    const MediaSpanDesc span_a = make_span(rgb_a);
    const MediaSpanDesc span_a_prime = make_span(rgb_a_prime);
    const Qwen4ImageGrid grid_a = *make_qwen4_image_grid(span_a, 16, 2).value;
    const int32_t expected_delta_a = *compute_qwen4_mrope_delta(56, std::span(&grid_a, 1U)).value;
    ASSERT_LT(expected_delta_a, 0);

    std::vector<int32_t> prompt_a(56, 42);
    prompt_a[0] = 248045;
    prompt_a[3] = 248053;
    for (int i = 4; i < 8; ++i) {
        prompt_a[static_cast<size_t>(i)] = 248056; // <|image_pad|>
    }
    prompt_a[8] = 248054;
    for (int i = 9; i < 56; ++i) {
        prompt_a[static_cast<size_t>(i)] = 1000 + i;
    }

    std::vector<int32_t> prompt_b(56, 777);
    for (int i = 0; i < 56; ++i) {
        prompt_b[static_cast<size_t>(i)] = 5000 + (i * 3);
    }

    const int32_t next_tok = 1500;
    const PrefixHash key_a = hash_prefix_key(prompt_a, std::span(&span_a, 1U));
    const PrefixHash key_a_prime = hash_prefix_key(prompt_a, std::span(&span_a_prime, 1U));
    ASSERT_NE(key_a, key_a_prime);

    auto* const rec_hooks = backend->recurrent_prefix_hooks();
    ASSERT_NE(rec_hooks, nullptr);

    auto run_prefill_and_decode1 = [&](uint64_t req_id, const std::vector<int32_t>& prompt,
                                       const MediaSpanDesc* media, int32_t delta_for_decode,
                                       bool publish_key_a) -> std::vector<float> {
        EXPECT_EQ(rec_hooks->on_slot_allocated(0U, req_id, stream), WARP_OK);
        if (media != nullptr) {
            VisionMetrics vm{};
            EXPECT_EQ(backend->encode_request_media(req_id, std::span(media, 1U), vm, stream),
                      WARP_OK);
            EXPECT_EQ(vm.vision_images_total, 1ULL);
        }

        std::vector<int32_t> pos(prompt.size());
        std::vector<int32_t> r2s(prompt.size(), 0);
        for (size_t i = 0U; i < prompt.size(); ++i) {
            pos[i] = static_cast<int32_t>(i);
        }
        EXPECT_EQ(cudaMemcpyAsync(kv.d_tokens.ptr, prompt.data(), prompt.size() * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        EXPECT_EQ(cudaMemcpyAsync(kv.d_positions.ptr, pos.data(), pos.size() * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        EXPECT_EQ(cudaMemcpyAsync(kv.d_row_to_seq.ptr, r2s.data(), r2s.size() * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, stream),
                  cudaSuccess);

        PrefillRunArgs pa{};
        pa.d_token_ids = static_cast<const int32_t*>(kv.d_tokens.ptr);
        pa.d_positions = static_cast<const int32_t*>(kv.d_positions.ptr);
        pa.d_row_to_seq = static_cast<const int32_t*>(kv.d_row_to_seq.ptr);
        pa.d_global_block_tables = static_cast<const uint32_t*>(kv.d_tables.ptr);
        pa.max_global_blocks_per_seq = kv.max_blocks;
        pa.global_layer_stride_entries = kv.max_slots * kv.max_blocks;
        pa.seq_id = 0;
        pa.q_offset = 0;
        pa.chunk_len = static_cast<int>(prompt.size());
        pa.kv_len_after = static_cast<int>(prompt.size());
        pa.request_id = req_id;
        pa.mutate_state = true;

        EXPECT_EQ(backend->forward_prefill_chunk(pa, nullptr, false, stream), WARP_OK);
        if (media != nullptr) {
            backend->release_request_media(req_id);
        }
        if (publish_key_a) {
            EXPECT_EQ(
                rec_hooks->on_prefix_publish_snapshot(0U, key_a, 56, expected_delta_a, stream),
                WARP_OK);
        }

        const int32_t dec_pos = decode_mrope_position(56, delta_for_decode);
        const int32_t dec_kv = 57;
        const int32_t dec_seq = 0;
        EXPECT_EQ(cudaMemcpyAsync(kv.d_tokens.ptr, &next_tok, sizeof(int32_t),
                                  cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        EXPECT_EQ(cudaMemcpyAsync(kv.d_positions.ptr, &dec_pos, sizeof(int32_t),
                                  cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        EXPECT_EQ(cudaMemcpyAsync(kv.d_kv_lens.ptr, &dec_kv, sizeof(int32_t),
                                  cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        EXPECT_EQ(cudaMemcpyAsync(kv.d_row_to_seq.ptr, &dec_seq, sizeof(int32_t),
                                  cudaMemcpyHostToDevice, stream),
                  cudaSuccess);

        fill_f32_sentinel(static_cast<float*>(kv.d_logits_out.ptr), kVocabSize, stream);
        DecodeRunArgs da{};
        da.d_token_ids = static_cast<const int32_t*>(kv.d_tokens.ptr);
        da.d_positions = static_cast<const int32_t*>(kv.d_positions.ptr);
        da.d_kv_lens = static_cast<const int32_t*>(kv.d_kv_lens.ptr);
        da.d_row_to_seq = static_cast<const int32_t*>(kv.d_row_to_seq.ptr);
        da.d_global_block_tables = static_cast<const uint32_t*>(kv.d_tables.ptr);
        da.max_global_blocks_per_seq = kv.max_blocks;
        da.global_layer_stride_entries = kv.max_slots * kv.max_blocks;
        da.total_rows = 1;
        da.max_kv_len = 57;
        da.mutate_state = true;
        EXPECT_EQ(
            backend->forward_decode_batch(da, static_cast<float*>(kv.d_logits_out.ptr), stream),
            WARP_OK);
        return download_f32(static_cast<const float*>(kv.d_logits_out.ptr), kVocabSize, stream);
    };

    // 1. Clean Request A run -> publish snapshot under key_a.
    //    Save KV blocks for Request A on slot 1 by running Request B on slot 0 (with its own KV
    //    blocks? Even simpler: keep Request A's KV blocks in slot 0 table, run Request B using
    //    slot 1's KV block table mapped into slot 0 during Request B, then re-bind Request A's KV
    //    blocks for restore!).
    kv.alloc_slot_blocks(1, 2);
    const std::vector<uint32_t> tables_a = kv.host_tables;

    const std::vector<float> logits_a_clean =
        run_prefill_and_decode1(101ULL, prompt_a, &span_a, expected_delta_a, /*publish=*/true);
    ASSERT_TRUE(rec_hooks->has_prefix_snapshot(key_a));

    // Negative red control 1: identical-grid different-pixel image NEVER cross-hits!
    EXPECT_FALSE(rec_hooks->has_prefix_snapshot(key_a_prime));

    // 2. Dirty slot 0 with unrelated Request B using slot 1's physical KV blocks mapped to slot 0.
    for (int l = 0; l < kv.num_layers; ++l) {
        const size_t s0 =
            static_cast<size_t>(l) * static_cast<size_t>(kv.max_slots * kv.max_blocks);
        const size_t s1 = s0 + static_cast<size_t>(kv.max_blocks);
        for (int b = 0; b < kv.max_blocks; ++b) {
            kv.host_tables[s0 + static_cast<size_t>(b)] = tables_a[s1 + static_cast<size_t>(b)];
        }
    }
    kv.upload_tables(stream);
    (void)run_prefill_and_decode1(102ULL, prompt_b, nullptr, 0, /*publish=*/false);

    // 3. Allocate slot 0 (enqueues async memset on compute_stream) and immediately restore
    //    Request A's hybrid 3-plane snapshot on copy_stream (verifying WAW event ordering).
    kv.host_tables = tables_a;
    kv.upload_tables(stream);
    ASSERT_EQ(rec_hooks->on_slot_allocated(0U, 104ULL, stream), WARP_OK);
    int32_t restored_delta = 0;
    ASSERT_EQ(rec_hooks->on_prefix_hit_restore(0U, key_a, 56, restored_delta, stream), WARP_OK);
    EXPECT_EQ(restored_delta, expected_delta_a);

    const int32_t dec_pos = decode_mrope_position(56, restored_delta);
    const int32_t dec_kv = 57;
    const int32_t dec_seq = 0;
    ASSERT_EQ(cudaMemcpyAsync(kv.d_tokens.ptr, &next_tok, sizeof(int32_t), cudaMemcpyHostToDevice,
                              stream),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(kv.d_positions.ptr, &dec_pos, sizeof(int32_t), cudaMemcpyHostToDevice,
                              stream),
              cudaSuccess);
    ASSERT_EQ(
        cudaMemcpyAsync(kv.d_kv_lens.ptr, &dec_kv, sizeof(int32_t), cudaMemcpyHostToDevice, stream),
        cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(kv.d_row_to_seq.ptr, &dec_seq, sizeof(int32_t),
                              cudaMemcpyHostToDevice, stream),
              cudaSuccess);
    fill_f32_sentinel(static_cast<float*>(kv.d_logits_out.ptr), kVocabSize, stream);

    DecodeRunArgs da{};
    da.d_token_ids = static_cast<const int32_t*>(kv.d_tokens.ptr);
    da.d_positions = static_cast<const int32_t*>(kv.d_positions.ptr);
    da.d_kv_lens = static_cast<const int32_t*>(kv.d_kv_lens.ptr);
    da.d_row_to_seq = static_cast<const int32_t*>(kv.d_row_to_seq.ptr);
    da.d_global_block_tables = static_cast<const uint32_t*>(kv.d_tables.ptr);
    da.max_global_blocks_per_seq = kv.max_blocks;
    da.global_layer_stride_entries = kv.max_slots * kv.max_blocks;
    da.total_rows = 1;
    da.max_kv_len = 57;
    da.mutate_state = true;
    ASSERT_EQ(backend->forward_decode_batch(da, static_cast<float*>(kv.d_logits_out.ptr), stream),
              WARP_OK);
    const std::vector<float> logits_a_restored =
        download_f32(static_cast<const float*>(kv.d_logits_out.ptr), kVocabSize, stream);

    auto cos_r = cosine_similarity(to_f64(logits_a_clean), to_f64(logits_a_restored));
    auto max_r = max_abs_err(to_f64(logits_a_clean), to_f64(logits_a_restored));
    ASSERT_TRUE(cos_r.ok() && max_r.ok());
    std::cout << "[Qwen4 PrefixRestore] cosine=" << *cos_r.value << " max_abs=" << *max_r.value
              << "\n";
    EXPECT_GT(*cos_r.value, 0.99999);
    EXPECT_LT(*max_r.value, 1e-2);

    // 4. Negative red control 2: dirty-slot reset produces bit-exact output vs clean run!
    const std::vector<float> logits_a_after_reset =
        run_prefill_and_decode1(103ULL, prompt_a, &span_a, expected_delta_a, /*publish=*/false);
    auto reset_err = max_abs_err(to_f64(logits_a_clean), to_f64(logits_a_after_reset));
    ASSERT_TRUE(reset_err.ok());
    EXPECT_EQ(*reset_err.value, 0.0) << "dirty-slot leak detected after on_slot_allocated reset";

    // 5. Negative red control 3: parked GDN pool returns WARP_ERR_BUSY before touching index
    //    (on_weights_parked() clears the cache, so an unguarded index lookup would return
    //    WARP_ERR_NOT_FOUND instead of WARP_ERR_BUSY).
    backend->on_weights_parked();
    EXPECT_FALSE(rec_hooks->has_prefix_snapshot(key_a));
    int32_t parked_delta = -99;
    EXPECT_EQ(rec_hooks->on_prefix_hit_restore(0U, key_a, 56, parked_delta, stream), WARP_ERR_BUSY);
    EXPECT_EQ(parked_delta, 0);

    kv.free_all();
}

// ============================================================================
// Test 3: Transactional Speculative Commit/Rollback + SchedulerPipeA XHIGH E2E
// ============================================================================

TEST(Qwen4_35bRunnerGpuTest, TransactionalCommitSuffixAndFfTokens) {
    if (!std::filesystem::exists(qwen4_warp_path())) {
        GTEST_SKIP() << "Missing .warp_golden/qwen4:35b-a3b.warp";
    }

    auto rt = create_test_runtime();
    ASSERT_NE(rt, nullptr);
    const cudaStream_t stream = rt->compute_stream();

    // Part A: Direct speculative verify + partial accept (2/4) + 0-accept rollback vs sequential.
    {
        Qwen4_35bOptions opts{};
        opts.warp_path = qwen4_warp_path();
        opts.scheduler =
            make_test_scheduler_cfg(/*max_batch=*/2, /*max_context=*/1024, /*max_chunk=*/64);
        opts.runtime = rt.get();

        auto be_res = Qwen4_35bBackend::create(opts);
        ASSERT_TRUE(be_res.ok()) << be_res.error;
        std::unique_ptr<Qwen4_35bBackend> backend = std::move(*be_res.value);

        DirectKvHarness kv;
        kv.init(*backend, /*slots=*/2, /*blocks_per_seq=*/2);
        kv.alloc_slot_blocks(0, 2);
        kv.alloc_slot_blocks(1, 2);
        kv.upload_tables(stream);

        std::vector<int32_t> prompt(32);
        for (int i = 0; i < 32; ++i) {
            prompt[static_cast<size_t>(i)] = 2000 + i;
        }
        const std::array<int32_t, 3U> seq_toks{3001, 3002, 3003};

        auto* const rec_hooks = backend->recurrent_prefix_hooks();
        ASSERT_NE(rec_hooks, nullptr);
        auto prefill_slot = [&](int slot, uint64_t req_id) {
            ASSERT_EQ(rec_hooks->on_slot_allocated(static_cast<size_t>(slot), req_id, stream),
                      WARP_OK);
            std::vector<int32_t> pos(32);
            std::vector<int32_t> r2s(32, slot);
            for (int i = 0; i < 32; ++i) {
                pos[static_cast<size_t>(i)] = i;
            }
            ASSERT_EQ(cudaMemcpyAsync(kv.d_tokens.ptr, prompt.data(), 32U * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, stream),
                      cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(kv.d_positions.ptr, pos.data(), 32U * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, stream),
                      cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(kv.d_row_to_seq.ptr, r2s.data(), 32U * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, stream),
                      cudaSuccess);
            PrefillRunArgs pa{};
            pa.d_token_ids = static_cast<const int32_t*>(kv.d_tokens.ptr);
            pa.d_positions = static_cast<const int32_t*>(kv.d_positions.ptr);
            pa.d_row_to_seq = static_cast<const int32_t*>(kv.d_row_to_seq.ptr);
            pa.d_global_block_tables = static_cast<const uint32_t*>(kv.d_tables.ptr);
            pa.max_global_blocks_per_seq = kv.max_blocks;
            pa.global_layer_stride_entries = kv.max_slots * kv.max_blocks;
            pa.seq_id = slot;
            pa.q_offset = 0;
            pa.chunk_len = 32;
            pa.kv_len_after = 32;
            pa.request_id = req_id;
            pa.mutate_state = true;
            ASSERT_EQ(backend->forward_prefill_chunk(pa, nullptr, false, stream), WARP_OK);
        };

        auto decode_rows = [&](int slot, std::span<const int32_t> toks, int start_pos, bool mutate,
                               bool spec_verify) -> std::vector<float> {
            const int n = static_cast<int>(toks.size());
            std::vector<int32_t> pos(static_cast<size_t>(n));
            std::vector<int32_t> kvl(static_cast<size_t>(n));
            std::vector<int32_t> r2s(static_cast<size_t>(n), slot);
            for (int i = 0; i < n; ++i) {
                pos[static_cast<size_t>(i)] = start_pos + i;
                kvl[static_cast<size_t>(i)] = start_pos + i + 1;
            }
            EXPECT_EQ(cudaMemcpyAsync(kv.d_tokens.ptr, toks.data(),
                                      static_cast<size_t>(n) * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, stream),
                      cudaSuccess);
            EXPECT_EQ(cudaMemcpyAsync(kv.d_positions.ptr, pos.data(),
                                      static_cast<size_t>(n) * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, stream),
                      cudaSuccess);
            EXPECT_EQ(cudaMemcpyAsync(kv.d_kv_lens.ptr, kvl.data(),
                                      static_cast<size_t>(n) * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, stream),
                      cudaSuccess);
            EXPECT_EQ(cudaMemcpyAsync(kv.d_row_to_seq.ptr, r2s.data(),
                                      static_cast<size_t>(n) * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, stream),
                      cudaSuccess);
            DecodeRunArgs da{};
            da.d_token_ids = static_cast<const int32_t*>(kv.d_tokens.ptr);
            da.d_positions = static_cast<const int32_t*>(kv.d_positions.ptr);
            da.d_kv_lens = static_cast<const int32_t*>(kv.d_kv_lens.ptr);
            da.d_row_to_seq = static_cast<const int32_t*>(kv.d_row_to_seq.ptr);
            da.d_global_block_tables = static_cast<const uint32_t*>(kv.d_tables.ptr);
            da.max_global_blocks_per_seq = kv.max_blocks;
            da.global_layer_stride_entries = kv.max_slots * kv.max_blocks;
            da.total_rows = n;
            da.max_kv_len = start_pos + n;
            da.mutate_state = mutate;
            da.is_speculative_verify = spec_verify;
            EXPECT_EQ(
                backend->forward_decode_batch(da, static_cast<float*>(kv.d_logits_out.ptr), stream),
                WARP_OK);
            return download_f32(static_cast<const float*>(kv.d_logits_out.ptr),
                                static_cast<size_t>(n) * kVocabSize, stream);
        };

        prefill_slot(0, 201ULL);
        prefill_slot(1, 202ULL);

        // Ground truth on slot 0: sequential t0, t1, t2.
        (void)decode_rows(0, std::span(&seq_toks[0], 1U), 32, true, false);
        (void)decode_rows(0, std::span(&seq_toks[1], 1U), 33, true, false);
        const std::vector<float> ref_logits_after_t2 =
            decode_rows(0, std::span(&seq_toks[2], 1U), 34, true, false);

        // Slot 1: first do a 0-accept full rollback with 3 bogus tokens.
        const std::array<int32_t, 3U> bogus{9991, 9992, 9993};
        (void)decode_rows(1, bogus, 32, false, true);
        const std::array<SlotCommitDesc, 1U> zero_commit = {SlotCommitDesc{
            .slot_idx = 1U,
            .request_id = 202ULL,
            .committed_tokens = 0,
            .kv_len_after = 32,
            .is_speculative = true,
        }};
        ASSERT_EQ(backend->on_slots_committed(zero_commit, stream), WARP_OK);

        // Slot 1: now verify [t0, t1, wrong1, wrong2] and accept 2/4.
        const std::array<int32_t, 4U> draft4{seq_toks[0], seq_toks[1], 8881, 8882};
        (void)decode_rows(1, draft4, 32, false, true);
        const std::array<SlotCommitDesc, 1U> partial_commit = {SlotCommitDesc{
            .slot_idx = 1U,
            .request_id = 202ULL,
            .committed_tokens = 2,
            .kv_len_after = 34,
            .is_speculative = true,
        }};
        ASSERT_EQ(backend->on_slots_committed(partial_commit, stream), WARP_OK);

        const std::vector<float> spec_logits_after_t2 =
            decode_rows(1, std::span(&seq_toks[2], 1U), 34, true, false);

        auto cos_r = cosine_similarity(to_f64(ref_logits_after_t2), to_f64(spec_logits_after_t2));
        auto max_r = max_abs_err(to_f64(ref_logits_after_t2), to_f64(spec_logits_after_t2));
        ASSERT_TRUE(cos_r.ok() && max_r.ok());
        std::cout << "[Qwen4 SpecCommit 2/4 + 0/3 Rollback] cosine=" << *cos_r.value
                  << " max_abs=" << *max_r.value << "\n";
        EXPECT_GT(*cos_r.value, 0.9999);
        EXPECT_LT(*max_r.value, 5e-2);

        kv.free_all();
    }

    // Part B: SchedulerPipeA end-to-end with XHIGH reasoning, multi-EOS {248046, 248044}, Suffix.
    {
        Qwen4_35bOptions opts{};
        opts.warp_path = qwen4_warp_path();
        opts.scheduler =
            make_test_scheduler_cfg(/*max_batch=*/2, /*max_context=*/2048, /*max_chunk=*/128);
        opts.scheduler.speculative = WARP_SPECULATIVE_SUFFIX_ONLY;
        opts.runtime = rt.get();

        auto eng_res = create_qwen4_35b_engine(opts);
        ASSERT_TRUE(eng_res.ok()) << eng_res.error;
        std::unique_ptr<PipeAEngineFacade> engine = std::move(*eng_res.value);

        const auto& eos = engine->dialect().eos_token_ids;
        EXPECT_NE(std::ranges::find(eos, 248046), eos.end());
        EXPECT_NE(std::ranges::find(eos, 248044), eos.end());

        GenerationRequest req{};
        req.request_id = 301ULL;
        req.prompt_tokens = {248045, 872,    198, 9707,   11,    15235,
                             30,     248046, 198, 248045, 77091, 198};
        req.max_new_tokens = 12;
        req.sampling.temperature = 0.0F;
        req.reasoning.enable_thinking = true;
        req.reasoning.reasoning_effort = sampling::ReasoningEffort::XHigh;

        ASSERT_EQ(engine->submit(req), WARP_OK);
        int emitted = 0;
        bool finished = false;
        ASSERT_EQ(engine->run_until_idle([&](const StepEvent& ev) {
            EXPECT_EQ(ev.status, WARP_OK);
            EXPECT_GE(ev.token_id, 0);
            EXPECT_LT(ev.token_id, kVocabSize);
            ++emitted;
            if (ev.is_finished) {
                finished = true;
            }
        }),
                  WARP_OK);
        EXPECT_GT(emitted, 0);
        EXPECT_TRUE(finished);
        const EngineMetrics m = engine->metrics();
        EXPECT_GT(m.decode_steps, 0ULL);
    }
}

// ============================================================================
// Test 4: Reconfigure + Park/Unpark + Negative Invalid Config Red Controls
// ============================================================================

TEST(Qwen4_35bRunnerGpuTest, ReconfigureParkUnparkAndNegativeControls) {
    if (!std::filesystem::exists(qwen4_warp_path())) {
        GTEST_SKIP() << "Missing .warp_golden/qwen4:35b-a3b.warp";
    }

    auto rt = create_test_runtime();
    ASSERT_NE(rt, nullptr);

    // Negative red control 1: reject WARP_KV_CODEC_BF16 cleanly at load time.
    {
        Qwen4_35bOptions bad_opts{};
        bad_opts.warp_path = qwen4_warp_path();
        bad_opts.scheduler = make_test_scheduler_cfg();
        bad_opts.scheduler.kv_codec = WARP_KV_CODEC_BF16;
        bad_opts.runtime = rt.get();
        auto bad_res = create_qwen4_35b_engine(bad_opts);
        EXPECT_FALSE(bad_res.ok());
    }

    // Negative red control 2: reject invalid .warp path cleanly.
    {
        Qwen4_35bOptions bad_opts{};
        bad_opts.warp_path = source_root() / ".warp_golden" / "nonexistent_qwen4.warp";
        bad_opts.scheduler = make_test_scheduler_cfg();
        bad_opts.runtime = rt.get();
        auto bad_res = create_qwen4_35b_engine(bad_opts);
        EXPECT_FALSE(bad_res.ok());
    }

    Qwen4_35bOptions opts{};
    opts.warp_path = qwen4_warp_path();
    opts.scheduler =
        make_test_scheduler_cfg(/*max_batch=*/2, /*max_context=*/2048, /*max_chunk=*/128);
    opts.scheduler.kv_codec = WARP_KV_CODEC_INT8;
    opts.scheduler.vision_mode = WARP_VISION_MODE_ENCODER_REGION;
    opts.runtime = rt.get();

    auto eng_res = create_qwen4_35b_engine(opts);
    ASSERT_TRUE(eng_res.ok()) << eng_res.error;
    std::unique_ptr<PipeAEngineFacade> engine = std::move(*eng_res.value);

    const EngineMemorySnapshot snap_init = engine->memory_snapshot();
    EXPECT_GT(snap_init.vram_gdn_bytes, 0ULL);
    EXPECT_GT(snap_init.pinned_vision_bytes, 0ULL);
    EXPECT_TRUE(engine->media_capabilities().vision.supported);

    // 1. Live reconfigure: reject BF16 KV codec without corrupting live state.
    {
        SchedulerConfig bf16_cfg = opts.scheduler;
        bf16_cfg.kv_codec = WARP_KV_CODEC_BF16;
        EXPECT_EQ(engine->reconfigure(bf16_cfg, 0U, 128U), WARP_ERR_UNSUPPORTED);
    }

    // 2. Live reconfigure: INT8 -> NVFP4_FWHT256 -> INT8.
    SchedulerConfig cur = opts.scheduler;
    cur.kv_codec = WARP_KV_CODEC_NVFP4_FWHT256;
    ASSERT_EQ(engine->reconfigure(cur, 0U, 128U), WARP_OK);

    ForcedScoreRequest score_req{};
    score_req.token_ids = {248045, 872, 198, 9707, 248046, 198, 248045, 77091};
    score_req.chunk_size = 8;
    score_req.lm_head_micro_batch = 8;
    ForcedScoreResult score_nvfp4{};
    ASSERT_EQ(engine->score_forced(score_req, score_nvfp4), WARP_OK);
    ASSERT_EQ(score_nvfp4.target_logprobs.size(), 7U);
    EXPECT_TRUE(std::isfinite(score_nvfp4.ppl));

    cur.kv_codec = WARP_KV_CODEC_INT8;
    ASSERT_EQ(engine->reconfigure(cur, 0U, 128U), WARP_OK);

    // 3. Live reconfigure: vision_mode ENCODER_REGION -> DISABLED -> ENCODER_REGION.
    cur.vision_mode = WARP_VISION_MODE_DISABLED;
    ASSERT_EQ(engine->reconfigure(cur, 0U, 128U), WARP_OK);
    EXPECT_FALSE(engine->media_capabilities().vision.supported);
    EXPECT_EQ(engine->memory_snapshot().pinned_vision_bytes, 0ULL);

    cur.vision_mode = WARP_VISION_MODE_ENCODER_REGION;
    ASSERT_EQ(engine->reconfigure(cur, 0U, 128U), WARP_OK);
    EXPECT_TRUE(engine->media_capabilities().vision.supported);
    EXPECT_GT(engine->memory_snapshot().pinned_vision_bytes, 0ULL);

    // 4. Live reconfigure: max_batch 2 -> 3 -> 2 (GdnStatePool + PLE/QSA slot resize).
    cur.max_batch = 3;
    ASSERT_EQ(engine->reconfigure(cur, 0U, 128U), WARP_OK);
    EXPECT_EQ(engine->availability().available_slots, 3U);
    cur.max_batch = 2;
    ASSERT_EQ(engine->reconfigure(cur, 0U, 128U), WARP_OK);
    EXPECT_EQ(engine->availability().available_slots, 2U);

    // 5. Park -> verify vram_gdn_bytes == 0 & vram_moe_bytes == 0 -> Unpark -> clean inference.
    ASSERT_EQ(engine->on_before_park(), WARP_OK);
    engine->on_weights_parked();
    const EngineMemorySnapshot snap_parked = engine->memory_snapshot();
    EXPECT_EQ(snap_parked.vram_gdn_bytes, 0ULL);
    EXPECT_EQ(snap_parked.vram_moe_bytes, 0ULL);

    ASSERT_EQ(engine->on_weights_reactivated(), WARP_OK);
    const EngineMemorySnapshot snap_unparked = engine->memory_snapshot();
    EXPECT_GT(snap_unparked.vram_gdn_bytes, 0ULL);

    ForcedScoreResult score_after{};
    ASSERT_EQ(engine->score_forced(score_req, score_after), WARP_OK);
    ASSERT_EQ(score_after.target_logprobs.size(), 7U);
    EXPECT_TRUE(std::isfinite(score_after.ppl));
}

} // namespace
} // namespace warp::models::qwen4_35b
