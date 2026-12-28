#include "embeddinggemma2/embgemma2_engine.hpp"
#include "gemma4_12b/gemma4_12b_engine.hpp"
#include "warp.h"
#include "warp/core/embed_facade.hpp"
#include "warp/core/pipeline_a_runtime.hpp"
#include "warp/core/pipeline_b_runtime.hpp"
#include "warp/host_memory.hpp"
#include "warp/scheduler/scheduler_pipe_a.hpp"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <poll.h>
#include <span>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace warp::core {
namespace {

constexpr uint32_t kDefaultSpscCap = 128U;
constexpr uint64_t kDefaultStagingPoolBytes = 4ULL * kMiB;

constexpr std::array<int32_t, 32U> kShortEmbedTokens = {
    2,   105, 2364, 107,  1200, 1450, 2301, 4096, 8192, 512,  777,  888,  999,  1234, 2345, 3456,
    456, 789, 1024, 2048, 3072, 4097, 5000, 6000, 7000, 8000, 9000, 1111, 2222, 3333, 4444, 106,
};

constexpr std::array<warp_logit_bias_t, 3U> kGemmaEosSuppress = {{
    {1, -100.0F},
    {50, -100.0F},
    {106, -100.0F},
}};

[[nodiscard]] std::filesystem::path source_root() {
    return std::filesystem::path(WARP_SOURCE_DIR);
}

[[nodiscard]] std::filesystem::path embgemma2_warp_path() {
    return source_root() / ".warp_golden" / "embeddinggemma-2.warp";
}

[[nodiscard]] std::filesystem::path gemma12b_warp_path() {
    return source_root() / ".warp_golden" / "gemma4:12b-it-qat.warp";
}

[[nodiscard]] std::filesystem::path gemma26b_warp_path() {
    return source_root() / ".warp_golden" / "gemma4:26b-a4b-it-qat.warp";
}

[[nodiscard]] bool file_readable(const std::filesystem::path& p) noexcept {
    std::error_code ec;
    return std::filesystem::is_regular_file(p, ec) && !ec && access(p.c_str(), R_OK) == 0;
}

[[nodiscard]] const warp_prober_result_t& cached_gpu_prober() {
    static const warp_prober_result_t kProber = [] {
        warp_prober_options_t opts{};
        opts.struct_size = static_cast<uint32_t>(sizeof(opts));
        opts.device_index = 0;
        opts.flags = WARP_PROBER_FLAG_SKIP_BENCHMARKS;
        warp_prober_result_t res{};
        res.struct_size = static_cast<uint32_t>(sizeof(res));
        EXPECT_EQ(warp_prober_run(&opts, &res), WARP_OK);
        return res;
    }();
    return kProber;
}

struct LatencySummary {
    double p50_ms = 0.0;
    double p95_ms = 0.0;
    double max_ms = 0.0;
};

[[nodiscard]] LatencySummary summarize_latencies(std::vector<double> samples_ms) {
    if (samples_ms.empty()) {
        return {};
    }
    std::ranges::sort(samples_ms);
    const size_t n = samples_ms.size();
    return LatencySummary{
        .p50_ms = samples_ms[(n - 1U) / 2U],
        .p95_ms = samples_ms[std::min(n - 1U, ((n * 95U) + 99U) / 100U - 1U)],
        .max_ms = samples_ms.back(),
    };
}

[[nodiscard]] double l2_norm(std::span<const float> v) noexcept {
    double acc = 0.0;
    for (const float x : v) {
        acc += static_cast<double>(x) * static_cast<double>(x);
    }
    return std::sqrt(acc);
}

[[nodiscard]] double cosine_sim(std::span<const float> a, std::span<const float> b) noexcept {
    if (a.size() != b.size() || a.empty()) {
        return 0.0;
    }
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (size_t i = 0U; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
}

struct EngineDeleter {
    void operator()(warp_engine_t* eng) const noexcept { (void)warp_engine_destroy(eng); }
};
using UniqueEngine = std::unique_ptr<warp_engine_t, EngineDeleter>;

struct ThreadJoinGuard {
    std::atomic<bool>* stop = nullptr;
    std::thread* thread = nullptr;
    ~ThreadJoinGuard() noexcept {
        if (stop != nullptr) {
            stop->store(true, std::memory_order_release);
        }
        if (thread != nullptr && thread->joinable()) {
            thread->join();
        }
    }
};

void pack_embed_lease(void* lease_data, uint64_t capacity_bytes, std::span<const int32_t> tokens,
                      std::span<const uint32_t> seq_offsets,
                      std::span<const warp_media_item_desc_t> raw_items = {},
                      std::span<const uint32_t> item_seq_indices = {},
                      std::span<const std::span<const std::byte>> media_payloads = {}) {
    auto* base = static_cast<std::byte*>(lease_data);
    std::memset(base, 0, static_cast<size_t>(capacity_bytes));

    const uint32_t batch_size =
        (seq_offsets.size() >= 2U) ? static_cast<uint32_t>(seq_offsets.size() - 1U) : 0U;
    uint64_t cursor = sizeof(warp_embed_payload_header_t);

    const uint32_t tokens_off = static_cast<uint32_t>(cursor);
    std::memcpy(base + cursor, tokens.data(), tokens.size() * sizeof(int32_t));
    cursor += tokens.size() * sizeof(int32_t);

    const uint32_t offsets_off = static_cast<uint32_t>(cursor);
    std::memcpy(base + cursor, seq_offsets.data(), seq_offsets.size() * sizeof(uint32_t));
    cursor += seq_offsets.size() * sizeof(uint32_t);

    uint32_t items_off = 0U;
    uint32_t seq_idx_off = 0U;
    if (!raw_items.empty()) {
        cursor = round_up_u64(cursor, alignof(warp_media_item_desc_t));
        items_off = static_cast<uint32_t>(cursor);
        cursor += raw_items.size() * sizeof(warp_media_item_desc_t);

        cursor = round_up_u64(cursor, alignof(uint32_t));
        seq_idx_off = static_cast<uint32_t>(cursor);
        std::memcpy(base + cursor, item_seq_indices.data(),
                    item_seq_indices.size() * sizeof(uint32_t));
        cursor += item_seq_indices.size() * sizeof(uint32_t);

        for (size_t i = 0U; i < raw_items.size(); ++i) {
            cursor = round_up_u64(cursor, 64ULL);
            warp_media_item_desc_t desc = raw_items[i];
            desc.byte_offset = cursor;
            ASSERT_LE(cursor + desc.byte_length, capacity_bytes);
            if (i < media_payloads.size() && !media_payloads[i].empty()) {
                std::memcpy(base + cursor, media_payloads[i].data(),
                            std::min<size_t>(static_cast<size_t>(desc.byte_length),
                                             media_payloads[i].size()));
            }
            cursor += desc.byte_length;
            std::memcpy(base + items_off + (i * sizeof(warp_media_item_desc_t)), &desc,
                        sizeof(desc));
        }
    }

    warp_embed_payload_header_t hdr{};
    hdr.struct_size = sizeof(warp_embed_payload_header_t);
    hdr.magic = WARP_EMBED_PAYLOAD_MAGIC;
    hdr.batch_size = batch_size;
    hdr.total_tokens = static_cast<uint32_t>(tokens.size());
    hdr.item_count = static_cast<uint32_t>(raw_items.size());
    hdr.tokens_byte_offset = tokens_off;
    hdr.seq_offsets_byte_offset = offsets_off;
    hdr.items_byte_offset = items_off;
    hdr.item_seq_indices_byte_offset = seq_idx_off;
    hdr.total_payload_bytes = cursor;
    std::memcpy(base, &hdr, sizeof(hdr));
}

[[nodiscard]] std::vector<float>
submit_and_collect_single_embed(warp_engine_t* engine, int efd_b, const char* model_id,
                                uint64_t req_id, std::span<const int32_t> tokens,
                                uint32_t dimensions, double& elapsed_ms_out,
                                std::span<const warp_media_item_desc_t> raw_items = {},
                                std::span<const uint32_t> item_seq_indices = {},
                                std::span<const std::span<const std::byte>> media_payloads = {}) {
    uint64_t lease_bytes = 4096ULL + (tokens.size() * sizeof(int32_t));
    for (const auto& it : raw_items) {
        lease_bytes += it.byte_length + 128ULL;
    }
    warp_staging_lease_t lease{};
    lease.struct_size = sizeof(lease);
    EXPECT_EQ(warp_staging_acquire(engine, lease_bytes, &lease), WARP_OK);

    const std::array<uint32_t, 2> seq_offs = {0U, static_cast<uint32_t>(tokens.size())};
    pack_embed_lease(lease.data, lease.capacity_bytes, tokens, seq_offs, raw_items,
                     item_seq_indices, media_payloads);

    warp_request_t req{};
    req.struct_size = sizeof(req);
    req.task_kind = WARP_TASK_EMBED;
    req.request_id = req_id;
    req.model_id = model_id;
    req.staging_lease_handle = lease.handle;
    req.priority = WARP_PRIORITY_P0_ULTRA;
    req.embed_dimensions = dimensions;

    const auto t0 = std::chrono::steady_clock::now();
    EXPECT_EQ(warp_submit(engine, &req), WARP_OK);

    std::vector<float> out_vec;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (std::chrono::steady_clock::now() < deadline) {
        std::array<warp_event_t, 16> evs{};
        uint32_t got = 0U;
        EXPECT_EQ(warp_drain_events(engine, WARP_PIPELINE_B, evs.data(), 16U, &got), WARP_OK);
        for (uint32_t i = 0U; i < got; ++i) {
            if (evs[i].request_id != req_id) {
                if (evs[i].output_slab_handle != 0ULL) {
                    (void)warp_output_release(engine, evs[i].output_slab_handle);
                }
                continue;
            }
            const auto t1 = std::chrono::steady_clock::now();
            elapsed_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
            EXPECT_EQ(evs[i].status, static_cast<uint32_t>(WARP_OK));
            EXPECT_EQ(evs[i].event_kind, static_cast<uint8_t>(WARP_EVENT_EMBED));
            if (evs[i].output_slab_data != nullptr && evs[i].output_slab_bytes > 0U) {
                const size_t n_floats = evs[i].output_slab_bytes / sizeof(float);
                out_vec.resize(n_floats);
                std::memcpy(out_vec.data(), evs[i].output_slab_data, evs[i].output_slab_bytes);
            }
            if (evs[i].output_slab_handle != 0ULL) {
                EXPECT_EQ(warp_output_release(engine, evs[i].output_slab_handle), WARP_OK);
            }
            if ((evs[i].flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                return out_vec;
            }
        }
        if (got == 0U) {
            pollfd pfd{.fd = efd_b, .events = POLLIN, .revents = 0};
            if (::poll(&pfd, 1U, 10) > 0) {
                uint64_t cnt = 0ULL;
                while (::read(efd_b, &cnt, sizeof(cnt)) > 0) {
                }
            }
        }
    }
    return out_vec;
}

void run_c_abi_coexistence_test(const std::filesystem::path& chat_path, const char* chat_id,
                                uint32_t chat_max_batch, uint32_t chat_max_ctx,
                                warp_vision_mode_t chat_vis_mode) {
    if (!file_readable(chat_path) || !file_readable(embgemma2_warp_path())) {
        GTEST_SKIP() << "Missing required .warp golden files: " << chat_path << " or "
                     << embgemma2_warp_path();
    }

    const warp_prober_result_t& prober = cached_gpu_prober();
    warp_engine_options_t opts{};
    opts.struct_size = sizeof(opts);
    opts.device_index = prober.device_index;
    opts.spsc_ring_capacity = kDefaultSpscCap;
    opts.staging_pool_bytes = kDefaultStagingPoolBytes;
    opts.preprobed_result = &prober;

    warp_engine_t* raw_eng = nullptr;
    ASSERT_EQ(warp_engine_create(&opts, &raw_eng), WARP_OK);
    UniqueEngine engine(raw_eng);

    int efd_a = -1;
    int efd_b = -1;
    ASSERT_EQ(warp_engine_event_fd(engine.get(), WARP_PIPELINE_A, &efd_a), WARP_OK);
    ASSERT_EQ(warp_engine_event_fd(engine.get(), WARP_PIPELINE_B, &efd_b), WARP_OK);
    ASSERT_NE(efd_a, efd_b);

    // Load Pipeline A chat model.
    const std::string chat_path_str = chat_path.string();
    warp_model_config_t chat_cfg{};
    chat_cfg.struct_size = sizeof(chat_cfg);
    chat_cfg.model_id = chat_id;
    chat_cfg.model_path = chat_path_str.c_str();
    chat_cfg.max_batch = chat_max_batch;
    chat_cfg.max_context_tokens = chat_max_ctx;
    chat_cfg.max_chunk_tokens = 256U;
    chat_cfg.vision_mode = static_cast<uint32_t>(chat_vis_mode);
    chat_cfg.speculative = WARP_SPECULATIVE_DISABLED;
    warp_model_load_result_t chat_res{};
    chat_res.struct_size = sizeof(chat_res);
    ASSERT_EQ(warp_model_load(engine.get(), &chat_cfg, &chat_res), WARP_OK);
    EXPECT_EQ(chat_res.residency, static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE));

    // Load Pipeline B EmbeddingGemma 2 with ENCODER_REGION vision & audio.
    const std::string emb_path_str = embgemma2_warp_path().string();
    warp_model_config_t emb_cfg{};
    emb_cfg.struct_size = sizeof(emb_cfg);
    emb_cfg.model_id = "embeddinggemma-2";
    emb_cfg.model_path = emb_path_str.c_str();
    emb_cfg.max_batch = 8U;
    emb_cfg.max_context_tokens = 2048U;
    emb_cfg.vision_mode = WARP_VISION_MODE_ENCODER_REGION;
    emb_cfg.audio_mode = WARP_AUDIO_MODE_ENCODER_REGION;
    warp_model_load_result_t emb_res{};
    emb_res.struct_size = sizeof(emb_res);
    ASSERT_EQ(warp_model_load(engine.get(), &emb_cfg, &emb_res), WARP_OK);
    EXPECT_EQ(emb_res.residency, static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE));
    EXPECT_EQ(emb_res.vision_mode, static_cast<uint32_t>(WARP_VISION_MODE_ENCODER_REGION));
    EXPECT_EQ(emb_res.audio_mode, static_cast<uint32_t>(WARP_AUDIO_MODE_ENCODER_REGION));

    // Capture standalone baseline short-text embedding for parity verification under load.
    double warmup_ms = 0.0;
    const std::vector<float> ref_vec = submit_and_collect_single_embed(
        engine.get(), efd_b, "embeddinggemma-2", 50000ULL, kShortEmbedTokens, 768U, warmup_ms);
    ASSERT_EQ(ref_vec.size(), 768U);
    EXPECT_NEAR(l2_norm(ref_vec), 1.0, 1e-4);

    // Saturate Pipeline A continuously on a background thread.
    std::atomic<bool> stop_pipe_a{false};
    std::atomic<uint64_t> pipe_a_tokens{0ULL};
    std::thread pipe_a_thread([&]() {
        std::vector<int32_t> prompt(128U, 1000);
        prompt[0] = 2;
        uint64_t next_id = 1000ULL;
        while (!stop_pipe_a.load(std::memory_order_acquire)) {
            const uint64_t req_id = next_id++;
            warp_request_t req{};
            req.struct_size = sizeof(req);
            req.task_kind = WARP_TASK_GENERATE;
            req.request_id = req_id;
            req.model_id = chat_id;
            req.prompt_tokens = prompt.data();
            req.prompt_token_count = static_cast<uint32_t>(prompt.size());
            req.max_new_tokens = 24U;
            req.logit_biases = kGemmaEosSuppress.data();
            req.logit_bias_count = static_cast<uint32_t>(kGemmaEosSuppress.size());
            if (warp_submit(engine.get(), &req) != WARP_OK) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                continue;
            }
            bool finished = false;
            while (!finished) {
                std::array<warp_event_t, 32> evs{};
                uint32_t got = 0U;
                if (warp_drain_events(engine.get(), WARP_PIPELINE_A, evs.data(), 32U, &got) !=
                    WARP_OK) {
                    break;
                }
                for (uint32_t i = 0U; i < got; ++i) {
                    if (evs[i].output_slab_handle != 0ULL) {
                        (void)warp_output_release(engine.get(), evs[i].output_slab_handle);
                    }
                    if (evs[i].event_kind == static_cast<uint8_t>(WARP_EVENT_TOKEN)) {
                        pipe_a_tokens.fetch_add(1ULL, std::memory_order_relaxed);
                    }
                    if (evs[i].request_id == req_id &&
                        (evs[i].flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                        finished = true;
                    }
                }
                if (!finished && got == 0U) {
                    pollfd pfd{.fd = efd_a, .events = POLLIN, .revents = 0};
                    if (::poll(&pfd, 1U, 10) > 0) {
                        uint64_t cnt = 0ULL;
                        while (::read(efd_a, &cnt, sizeof(cnt)) > 0) {
                        }
                    }
                }
            }
        }
    });
    ThreadJoinGuard join_guard{&stop_pipe_a, &pipe_a_thread};

    // Wait for Pipeline A to actively produce tokens before firing Pipeline B traffic.
    const auto active_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (pipe_a_tokens.load(std::memory_order_relaxed) < 8ULL &&
           std::chrono::steady_clock::now() < active_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    ASSERT_GT(pipe_a_tokens.load(std::memory_order_relaxed), 0ULL);

    // 1. Measure 16 P0-Ultra short-text B=1 embeds under live Pipeline A saturation.
    std::vector<double> p0_latencies_ms;
    p0_latencies_ms.reserve(16U);
    for (uint32_t i = 0U; i < 16U; ++i) {
        double ms = 0.0;
        const std::vector<float> vec = submit_and_collect_single_embed(
            engine.get(), efd_b, "embeddinggemma-2", 60000ULL + i, kShortEmbedTokens, 768U, ms);
        ASSERT_EQ(vec.size(), 768U);
        EXPECT_NEAR(l2_norm(vec), 1.0, 1e-4);
        EXPECT_GT(cosine_sim(vec, ref_vec), 0.9999);
        p0_latencies_ms.push_back(ms);
        std::this_thread::sleep_for(std::chrono::milliseconds(4));
    }
    const LatencySummary lat = summarize_latencies(p0_latencies_ms);

    // 2. Multimodal Vision + Audio EncoderRegion borrows concurrently with active Pipeline A!
    std::vector<uint8_t> rgb8(96U * 96U * 3U, 0x5AU);
    for (size_t i = 0U; i < rgb8.size(); ++i) {
        rgb8[i] = static_cast<uint8_t>((i * 37U + 13U) & 0xFFU);
    }
    warp_media_item_desc_t img_desc{};
    img_desc.kind = WARP_MEDIA_IMAGE_RGB8;
    img_desc.token_offset = 1U;
    img_desc.token_count = 4U; // (96/48)*(96/48)
    img_desc.dim0 = 96U;
    img_desc.dim1 = 96U;
    img_desc.dim2 = 3U;
    img_desc.byte_length = rgb8.size();

    std::vector<float> mel128(40U * 128U, 0.25F);
    for (size_t i = 0U; i < mel128.size(); ++i) {
        mel128[i] = std::sin(static_cast<float>(i) * 0.01F);
    }
    warp_media_item_desc_t aud_desc{};
    aud_desc.kind = WARP_MEDIA_AUDIO_MEL128;
    aud_desc.token_offset = 6U;
    aud_desc.token_count = 10U; // ceil(40 / 4)
    aud_desc.dim0 = 40U;
    aud_desc.dim1 = 128U;
    aud_desc.dim2 = sizeof(float);
    aud_desc.byte_length = mel128.size() * sizeof(float);

    std::array<int32_t, 20U> mm_tokens{};
    std::ranges::fill(mm_tokens, 100);
    mm_tokens[0] = 2;
    const std::array<warp_media_item_desc_t, 2U> mm_items = {img_desc, aud_desc};
    const std::array<uint32_t, 2U> mm_seqs = {0U, 0U};
    const std::array<std::span<const std::byte>, 2U> mm_bytes = {
        std::as_bytes(std::span<const uint8_t>(rgb8)),
        std::as_bytes(std::span<const float>(mel128)),
    };
    double mm_ms = 0.0;
    const std::vector<float> mm_vec =
        submit_and_collect_single_embed(engine.get(), efd_b, "embeddinggemma-2", 70001ULL,
                                        mm_tokens, 256U, mm_ms, mm_items, mm_seqs, mm_bytes);
    ASSERT_EQ(mm_vec.size(), 256U);
    EXPECT_NEAR(l2_norm(mm_vec), 1.0, 1e-4);

    // Stop Pipeline A background loop and join before verifying clean zero-leak metrics.
    stop_pipe_a.store(true, std::memory_order_release);
    pipe_a_thread.join();

    warp_engine_metrics_t m{};
    m.struct_size = sizeof(m);
    ASSERT_EQ(warp_engine_metrics(engine.get(), &m), WARP_OK);

    std::cout << "[COEXIST " << chat_id << "+embeddinggemma-2] "
              << "P0-Ultra p50=" << lat.p50_ms << " ms, p95=" << lat.p95_ms
              << " ms, max=" << lat.max_ms << " ms, mm_embed=" << mm_ms
              << " ms, yields=" << m.pipe_a_preempt_yields_total
              << ", borrows=" << m.encoder_borrow_count
              << ", pipe_a_tokens=" << pipe_a_tokens.load() << "\n";

    EXPECT_GE(m.embed_requests_total, 18ULL);
    EXPECT_GE(m.vision_images_total, 1ULL);
    EXPECT_GE(m.audio_clips_total, 1ULL);
    EXPECT_GE(m.encoder_borrow_count, 1ULL);
    EXPECT_EQ(m.staging_leases_live, 0ULL);
    EXPECT_EQ(m.output_slabs_live, 0ULL);
}

// ============================================================================
// Gate C1: Pipeline B cuBLASLt Workspace Sweep (8 / 16 / 32 MiB)
// ============================================================================
TEST(PipeBCoexistenceGpuTest, GateC1WorkspaceSweep8_16_32MiB) {
    if (!file_readable(embgemma2_warp_path())) {
        GTEST_SKIP() << "Missing " << embgemma2_warp_path();
    }
    const warp_prober_result_t& prober = cached_gpu_prober();
    auto pipe_a_res = PipelineARuntime::create(prober, prober.device_index);
    ASSERT_TRUE(pipe_a_res.ok()) << pipe_a_res.error;
    auto& rt_a = **pipe_a_res.value;

    std::vector<float> ref_embedding;
    const std::array<uint32_t, 2> seq_offs = {0U, static_cast<uint32_t>(kShortEmbedTokens.size())};
    const EmbedRunInput input{
        .tokens = kShortEmbedTokens,
        .seq_offsets = seq_offs,
        .media_spans = {},
        .dimensions = 768U,
    };

    for (const uint64_t ws_mib : {8ULL, 16ULL, 32ULL}) {
        PipelineBRuntimeConfig cfg_b{};
        cfg_b.device_index = prober.device_index;
        cfg_b.reservoir = &rt_a.reservoir();
        cfg_b.quiescer = &rt_a.quiescer();
        cfg_b.graphs_budget = &rt_a.graphs_budget();
        cfg_b.encoder_region_scratch = &rt_a.scratch_arena();
        cfg_b.cublaslt_workspace_bytes = ws_mib * kMiB;

        auto pipe_b_res = PipelineBRuntime::create(prober, cfg_b);
        ASSERT_TRUE(pipe_b_res.ok()) << pipe_b_res.error;
        auto& rt_b = **pipe_b_res.value;
        EXPECT_EQ(rt_b.cublaslt_allocated_workspace_bytes(), ws_mib * kMiB);

        models::embeddinggemma2::EmbeddingGemma2Options opts{};
        opts.model_path = embgemma2_warp_path().string();
        opts.runtime = &rt_b;
        opts.vision_mode = WARP_VISION_MODE_DISABLED;
        opts.audio_mode = WARP_AUDIO_MODE_DISABLED;
        auto emb_res = models::embeddinggemma2::create_embedding_gemma2_engine(opts);
        ASSERT_TRUE(emb_res.ok()) << emb_res.error;
        EmbedModelFacade& emb = **emb_res.value;

        std::vector<float> out;
        EmbedRunTelemetry tel{};
        // Warmup graph capture.
        ASSERT_EQ(emb.run_embed(input, out, &tel), WARP_OK);
        ASSERT_EQ(out.size(), 768U);
        EXPECT_NEAR(l2_norm(out), 1.0, 1e-4);
        if (ref_embedding.empty()) {
            ref_embedding = out;
        } else {
            EXPECT_GT(cosine_sim(out, ref_embedding), 0.99999);
        }

        std::vector<double> samples_ms;
        samples_ms.reserve(30U);
        for (int i = 0; i < 30; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            ASSERT_EQ(emb.run_embed(input, out, &tel), WARP_OK);
            const auto t1 = std::chrono::steady_clock::now();
            samples_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        const LatencySummary s = summarize_latencies(samples_ms);
        std::cout << "[GATE C1] workspace=" << ws_mib << " MiB -> P0-Ultra B=1 p50=" << s.p50_ms
                  << " ms, p95=" << s.p95_ms << " ms, max=" << s.max_ms << " ms\n";
    }
}

// ============================================================================
// Gate D: < 64 SM Preemption A/B (D1 SegmentedGraph vs D2 Monolithic vs D3 AdaptiveEager)
// ============================================================================
TEST(PipeBCoexistenceGpuTest, GateDPreemptionModeABOn12bDecodeAndPrefill) {
    if (!file_readable(gemma12b_warp_path()) || !file_readable(embgemma2_warp_path())) {
        GTEST_SKIP() << "Missing 12b or embeddinggemma-2 .warp golden files";
    }
    const warp_prober_result_t& prober = cached_gpu_prober();
    auto pipe_a_res = PipelineARuntime::create(prober, prober.device_index);
    ASSERT_TRUE(pipe_a_res.ok()) << pipe_a_res.error;
    auto& rt_a = **pipe_a_res.value;

    std::atomic<uint32_t> pipe_b_pending{0U};
    std::atomic<uint64_t> preempt_yields{0ULL};
    std::atomic<bool> safe_point_pending{false};
    std::mutex yield_mu;
    std::condition_variable yield_cv;
    rt_a.set_pipe_b_preempt_hooks(&pipe_b_pending, &preempt_yields, &safe_point_pending, &yield_mu,
                                  &yield_cv);

    PipelineBRuntimeConfig cfg_b{};
    cfg_b.device_index = prober.device_index;
    cfg_b.reservoir = &rt_a.reservoir();
    cfg_b.quiescer = &rt_a.quiescer();
    cfg_b.graphs_budget = &rt_a.graphs_budget();
    cfg_b.encoder_region_scratch = &rt_a.scratch_arena();
    auto pipe_b_res = PipelineBRuntime::create(prober, cfg_b);
    ASSERT_TRUE(pipe_b_res.ok()) << pipe_b_res.error;
    auto& rt_b = **pipe_b_res.value;

    models::gemma4_12b::Gemma4_12bOptions chat_opts{};
    chat_opts.warp_path = gemma12b_warp_path();
    chat_opts.runtime = &rt_a;
    chat_opts.scheduler.max_batch = 1;
    chat_opts.scheduler.max_context_tokens = 2048;
    chat_opts.scheduler.max_chunk_tokens = 256;
    chat_opts.scheduler.enable_cuda_graphs = true;
    chat_opts.scheduler.speculative = WARP_SPECULATIVE_DISABLED;
    chat_opts.scheduler.vision_mode = WARP_VISION_MODE_DISABLED;
    auto chat_res = models::gemma4_12b::create_gemma4_12b_engine(chat_opts);
    ASSERT_TRUE(chat_res.ok()) << chat_res.error;
    auto* sched_a = static_cast<scheduler::SchedulerPipeA*>(chat_res.value->get());

    models::embeddinggemma2::EmbeddingGemma2Options emb_opts{};
    emb_opts.model_path = embgemma2_warp_path().string();
    emb_opts.runtime = &rt_b;
    emb_opts.vision_mode = WARP_VISION_MODE_DISABLED;
    emb_opts.audio_mode = WARP_AUDIO_MODE_DISABLED;
    auto emb_res = models::embeddinggemma2::create_embedding_gemma2_engine(emb_opts);
    ASSERT_TRUE(emb_res.ok()) << emb_res.error;
    EmbedModelFacade& emb = **emb_res.value;

    const std::array<uint32_t, 2> seq_offs = {0U, static_cast<uint32_t>(kShortEmbedTokens.size())};
    const EmbedRunInput emb_in{
        .tokens = kShortEmbedTokens,
        .seq_offsets = seq_offs,
        .media_spans = {},
        .dimensions = 768U,
    };
    std::vector<float> ref_vec;
    ASSERT_EQ(emb.run_embed(emb_in, ref_vec, nullptr), WARP_OK);

    struct ModeSpec {
        const char* name;
        scheduler::PreemptDecodeMode mode;
        uint32_t segments;
        uint32_t pace_depth;
        bool assert_gate_d_sla;
    };
    const std::array<ModeSpec, 3> modes = {{
        {"D2_MonolithicGraph", scheduler::PreemptDecodeMode::MonolithicGraph, 1U, 0U, false},
        {"D1_SegmentedGraph", scheduler::PreemptDecodeMode::SegmentedGraph, 48U, 0U, true},
        {"D3_AdaptiveEager", scheduler::PreemptDecodeMode::AdaptiveEager, 48U, 0U, false},
    }};

    double monolithic_idle_tps = 0.0;
    uint64_t next_req_id = 1ULL;
    for (const ModeSpec& ms : modes) {
        preempt_yields.store(0ULL, std::memory_order_relaxed);
        scheduler::PreemptConfig pcfg{};
        pcfg.pipe_b_pending = &pipe_b_pending;
        pcfg.preempt_yields_out = &preempt_yields;
        pcfg.safe_point_pending = &safe_point_pending;
        pcfg.yield_mu = &yield_mu;
        pcfg.yield_cv = &yield_cv;
        pcfg.decode_graph_segments = ms.segments;
        pcfg.pace_depth = ms.pace_depth;
        pcfg.decode_mode = ms.mode;
        sched_a->set_preempt_config(pcfg);
        ASSERT_EQ(sched_a->clear_cache(), WARP_OK);

        // 1. Measure idle decode throughput (Pipeline B quiet).
        auto run_idle_gen = [&](int gen_tokens) -> double {
            scheduler::GenerationRequest req{};
            req.request_id = next_req_id++;
            req.prompt_tokens = {2, 105, 2364, 107, 1000, 106, 107, 105};
            req.max_new_tokens = gen_tokens;
            req.sampling.logit_bias = {{1, -100.0F}, {50, -100.0F}, {106, -100.0F}};
            EXPECT_EQ(sched_a->submit(req), WARP_OK);
            // Step 1 prefill (warmup + graph capture).
            int produced = 0;
            EXPECT_EQ(sched_a->step([&](const scheduler::StepEvent&) { ++produced; }), WARP_OK);
            const auto t0 = std::chrono::steady_clock::now();
            while (produced < gen_tokens) {
                EXPECT_EQ(sched_a->step([&](const scheduler::StepEvent&) { ++produced; }), WARP_OK);
            }
            const auto t1 = std::chrono::steady_clock::now();
            const double sec = std::chrono::duration<double>(t1 - t0).count();
            return static_cast<double>(std::max(1, gen_tokens - 1)) / std::max(1e-6, sec);
        };
        (void)run_idle_gen(4); // Warmup graph capture.
        const double idle_tps = run_idle_gen(32);
        if (ms.mode == scheduler::PreemptDecodeMode::MonolithicGraph) {
            monolithic_idle_tps = idle_tps;
        }
        const double delta_pct =
            (monolithic_idle_tps > 0.0)
                ? (((idle_tps - monolithic_idle_tps) / monolithic_idle_tps) * 100.0)
                : 0.0;

        // 2. Measure P0-Ultra latency under concurrent Pipeline A prefill + decode saturation.
        std::atomic<bool> stop_a{false};
        std::atomic<int> steps_a{0};
        std::thread thr_a([&]() {
            (void)cudaSetDevice(prober.device_index);
            std::vector<int32_t> prompt(256U, 1000);
            prompt[0] = 2;
            while (!stop_a.load(std::memory_order_acquire)) {
                scheduler::GenerationRequest req{};
                req.request_id = next_req_id++;
                req.prompt_tokens = prompt;
                req.max_new_tokens = 24;
                req.sampling.logit_bias = {{1, -100.0F}, {50, -100.0F}, {106, -100.0F}};
                if (sched_a->submit(req) != WARP_OK) {
                    break;
                }
                bool finished = false;
                while (!finished && !stop_a.load(std::memory_order_acquire)) {
                    const warp_status_t st = sched_a->step([&](const scheduler::StepEvent& ev) {
                        if (ev.is_finished) {
                            finished = true;
                        }
                    });
                    steps_a.fetch_add(1, std::memory_order_relaxed);
                    if (st != WARP_OK) {
                        finished = true;
                    }
                }
                if (!finished) {
                    (void)sched_a->cancel(req.request_id);
                }
            }
        });
        ThreadJoinGuard jg{&stop_a, &thr_a};
        while (steps_a.load(std::memory_order_relaxed) < 2) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }

        std::vector<double> p0_ms;
        p0_ms.reserve(20U);
        std::vector<float> out_vec;
        for (int i = 0; i < 20; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            pipe_b_pending.fetch_add(1U, std::memory_order_release);
            const warp_status_t st = emb.run_embed(emb_in, out_vec, nullptr);
            if (pipe_b_pending.fetch_sub(1U, std::memory_order_acq_rel) == 1U) {
                {
                    const std::scoped_lock lk(yield_mu);
                }
                yield_cv.notify_all();
            }
            const auto t1 = std::chrono::steady_clock::now();
            ASSERT_EQ(st, WARP_OK);
            EXPECT_GT(cosine_sim(out_vec, ref_vec), 0.9999);
            p0_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        stop_a.store(true, std::memory_order_release);
        thr_a.join();

        const LatencySummary lat = summarize_latencies(p0_ms);
        std::cout << "[GATE D] " << ms.name << ": idle=" << idle_tps << " tok/s (" << delta_pct
                  << "% vs mono), P0-Ultra p50=" << lat.p50_ms << " ms, p95=" << lat.p95_ms
                  << " ms, max=" << lat.max_ms << " ms, yields=" << preempt_yields.load() << "\n";
        if (ms.assert_gate_d_sla && prober.sm_count < kGreenCtxMinSmCount) {
            EXPECT_GT(preempt_yields.load(), 0ULL);
            EXPECT_GT(delta_pct, -2.0);
            EXPECT_LT(lat.p50_ms, 2.0);
            EXPECT_LT(lat.p95_ms, 2.0);
        }
    }
}

TEST(PipeBCoexistenceGpuTest, Coexistence12bVaKvAndEmbedGemma2MultimodalEncoderRegion) {
    run_c_abi_coexistence_test(gemma12b_warp_path(), "gemma4:12b-it-qat", /*max_batch=*/2U,
                               /*max_ctx=*/4096U, WARP_VISION_MODE_DISABLED);
}

TEST(PipeBCoexistenceGpuTest, Coexistence26bVaMoeAndEmbedGemma2MultimodalEncoderRegion) {
    run_c_abi_coexistence_test(gemma26b_warp_path(), "gemma4:26b-a4b-it-qat", /*max_batch=*/1U,
                               /*max_ctx=*/4096U, WARP_VISION_MODE_DISABLED);
}

} // namespace
} // namespace warp::core
