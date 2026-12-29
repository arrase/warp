#include "fake_vmm_driver.hpp"
#include "warp.h"
#include "warp/scheduler/scheduler_core.hpp"
#include "warp/vmm_arenas.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <optional>
#include <unordered_set>
#include <utility>
#include <vector>

namespace warp::scheduler {
namespace {

using vmm_test::create_reservoir_or_fail;
using vmm_test::FakeVmmDriver;
using vmm_test::make_stream;

GenerationRequest make_request(uint64_t id, int prompt_len, int32_t max_new_tokens,
                               int32_t seed = 100) {
    GenerationRequest req{};
    req.request_id = id;
    req.max_new_tokens = max_new_tokens;
    req.prompt_tokens.resize(static_cast<size_t>(prompt_len));
    for (int i = 0; i < prompt_len; ++i) {
        req.prompt_tokens[static_cast<size_t>(i)] = seed + i;
    }
    return req;
}

KvArena make_arena_or_fail(PhysicalPageReservoir& res, StreamQuiescer& quiescer, size_t pages) {
    auto out = KvArena::create(res, quiescer,
                               KvArenaConfig{
                                   .va_capacity_bytes = pages * kVmmPageBytes,
                                   .sub_block_bytes = kKvSubBlock64KiB,
                                   .max_pages = pages,
                               });
    EXPECT_TRUE(out.ok());
    return std::move(*out.value);
}

TEST(SchedulerCoreTest, StrictP1P2SeparationAndChunkedPrefillQOffset) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x20U)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 32ULL);
        ASSERT_NE(res, nullptr);
        KvArena swa = make_arena_or_fail(*res, quiescer, 16U);
        KvArena glob = make_arena_or_fail(*res, quiescer, 8U);

        PrefixCacheConfig pc_cfg{};
        pc_cfg.swa_layers = 1;
        pc_cfg.global_layers = 1;
        pc_cfg.swa_window_size = 1024;
        pc_cfg.swa_block_tokens = 8;
        pc_cfg.global_block_tokens = 64;
        PrefixCache cache(pc_cfg, &swa, &glob);

        SchedulerConfig sc_cfg{};
        sc_cfg.max_batch = 4;
        sc_cfg.max_context_tokens = 4096;
        sc_cfg.max_chunk_tokens = 128;
        sc_cfg.enable_prefix_cache = true;
        sc_cfg.enable_cuda_graphs = true;

        CudaGraphsPoolBudget graphs_budget(4ULL * kEstimatedBytesPerGraph);
        SchedulerCore sched(sc_cfg, cache, graphs_budget);

        // Idle when empty.
        StepPlan plan{};
        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        EXPECT_EQ(plan.kind, StepKind::Idle);

        // Submit Request 1 (prompt = 300 tokens -> 3 chunks: 128, 128, 44).
        ASSERT_EQ(sched.submit(make_request(1ULL, 300, 3, 1000)), WARP_OK);

        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::PrefillChunk);
        EXPECT_EQ(plan.prefill.request_id, 1ULL);
        EXPECT_EQ(plan.prefill.q_offset, 0);
        EXPECT_EQ(plan.prefill.chunk_len, 128);
        EXPECT_EQ(plan.prefill.kv_len_after, 128);
        EXPECT_FALSE(plan.prefill.is_final_prompt_chunk);
        EXPECT_EQ(plan.prefill.chunk_tokens.front(), 1000);
        EXPECT_EQ(plan.prefill.chunk_tokens.back(), 1127);
        ASSERT_EQ(sched.complete_prefill_chunk(plan.prefill), WARP_OK);

        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::PrefillChunk);
        EXPECT_EQ(plan.prefill.q_offset, 128);
        EXPECT_EQ(plan.prefill.chunk_len, 128);
        EXPECT_EQ(plan.prefill.kv_len_after, 256);
        EXPECT_FALSE(plan.prefill.is_final_prompt_chunk);
        ASSERT_EQ(sched.complete_prefill_chunk(plan.prefill), WARP_OK);

        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::PrefillChunk);
        EXPECT_EQ(plan.prefill.q_offset, 256);
        EXPECT_EQ(plan.prefill.chunk_len, 44);
        EXPECT_EQ(plan.prefill.kv_len_after, 300);
        EXPECT_TRUE(plan.prefill.is_final_prompt_chunk);
        ASSERT_EQ(sched.complete_prefill_chunk(plan.prefill, 42, false), WARP_OK);

        // Request 1 is now in Decoding. Submit Request 2 (prompt = 100) while Req 1 is decoding!
        // Strict P1/P2 separation: next plan MUST be pure PrefillChunk for Req 2 (never mixed).
        ASSERT_EQ(sched.submit(make_request(2ULL, 100, 2, 5000)), WARP_OK);
        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::PrefillChunk);
        EXPECT_EQ(plan.prefill.request_id, 2ULL);
        EXPECT_EQ(plan.prefill.q_offset, 0);
        EXPECT_EQ(plan.prefill.chunk_len, 100);
        EXPECT_TRUE(plan.prefill.is_final_prompt_chunk);
        ASSERT_EQ(sched.complete_prefill_chunk(plan.prefill, 99, false), WARP_OK);

        // Now BOTH Request 1 and Request 2 are in Decoding -> pure DecodeBatch with live_rows == 2.
        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::DecodeBatch);
        EXPECT_EQ(plan.decode.live_rows, 2);
        EXPECT_EQ(plan.decode.graph_bucket_rows, 2);
        EXPECT_TRUE(plan.decode.use_cuda_graph);
        EXPECT_EQ(plan.decode.token_ids[0], 42);
        EXPECT_EQ(plan.decode.token_ids[1], 99);
        EXPECT_EQ(plan.decode.positions[0], 300);
        EXPECT_EQ(plan.decode.positions[1], 100);
        EXPECT_EQ(plan.decode.kv_lens[0], 301);
        EXPECT_EQ(plan.decode.kv_lens[1], 101);
        EXPECT_EQ(plan.decode.max_kv_len, 301);

        const std::array<int32_t, 2U> next_toks = {43, 100};
        const std::array<bool, 2U> fin_flags = {false, true};
        ASSERT_EQ(sched.complete_decode_step(plan.decode, next_toks, fin_flags), WARP_OK);
        EXPECT_EQ(sched.active_slot_count(), 1U); // Req 2 finished

        // Req 1 finishes on next decode step (generated_tokens reaches max_new_tokens == 3).
        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::DecodeBatch);
        EXPECT_EQ(plan.decode.live_rows, 1);
        const std::array<int32_t, 1U> last_tok = {44};
        const std::array<bool, 1U> last_fin = {false};
        ASSERT_EQ(sched.complete_decode_step(plan.decode, last_tok, last_fin), WARP_OK);
        EXPECT_FALSE(sched.has_active_or_waiting());

        // Req 3 shares Req 1's 300-token prefix -> prefix cache hit skips q_offset to 256!
        ASSERT_EQ(sched.submit(make_request(3ULL, 300, 1, 1000)), WARP_OK);
        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::PrefillChunk);
        EXPECT_EQ(plan.prefill.q_offset, 256);
        EXPECT_EQ(plan.prefill.chunk_len, 44);
        EXPECT_TRUE(plan.prefill.is_final_prompt_chunk);
        ASSERT_EQ(sched.complete_prefill_chunk(plan.prefill, 77, true), WARP_OK);
        EXPECT_EQ(sched.metrics().prefix_cache_hits, 1ULL);
        EXPECT_EQ(sched.metrics().prefix_cache_hit_tokens, 256ULL);

        sched.clear_cache();
        EXPECT_EQ(swa.live_blocks(), 0U);
        EXPECT_EQ(glob.live_blocks(), 0U);
    }
    driver.expect_zero_leaks();
}

TEST(SchedulerCoreTest, DecodeBucketPaddingDummyRowsAndGraphBudgetExhaustion) {
    // Unit-check bucket selection across {1, 2, 3, 4, 8, 16} + max_batch clamping.
    EXPECT_EQ(select_decode_bucket(1, 16), 1);
    EXPECT_EQ(select_decode_bucket(2, 16), 2);
    EXPECT_EQ(select_decode_bucket(3, 16), 3);
    EXPECT_EQ(select_decode_bucket(4, 16), 4);
    EXPECT_EQ(select_decode_bucket(5, 16), 8);
    EXPECT_EQ(select_decode_bucket(8, 16), 8);
    EXPECT_EQ(select_decode_bucket(9, 16), 16);
    EXPECT_EQ(select_decode_bucket(5, 6), 6); // clamped to max_batch

    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x21U)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 32ULL);
        ASSERT_NE(res, nullptr);
        KvArena swa = make_arena_or_fail(*res, quiescer, 16U);
        KvArena glob = make_arena_or_fail(*res, quiescer, 8U);

        PrefixCacheConfig pc_cfg{};
        pc_cfg.swa_layers = 1;
        pc_cfg.global_layers = 1;
        PrefixCache cache(pc_cfg, &swa, &glob);

        SchedulerConfig sc_cfg{};
        sc_cfg.max_batch = 8;
        sc_cfg.max_context_tokens = 2048;
        sc_cfg.max_chunk_tokens = 512;
        sc_cfg.enable_cuda_graphs = true;

        // Budget allows ONLY 1 captured graph (22 MiB)!
        CudaGraphsPoolBudget graphs_budget(kEstimatedBytesPerGraph);
        SchedulerCore sched(sc_cfg, cache, graphs_budget);

        // Capture bucket 1 -> succeeds, consuming the full 22 MiB budget.
        EXPECT_TRUE(sched.should_capture_graph(1));
        EXPECT_TRUE(sched.is_graph_captured(1));
        EXPECT_FALSE(sched.should_capture_graph(1)); // already captured
        EXPECT_EQ(graphs_budget.available_bytes(), 0ULL);

        // Trying to capture bucket 8 -> fails cleanly (budget exhausted -> eager fallback).
        EXPECT_FALSE(sched.should_capture_graph(8));
        EXPECT_FALSE(sched.is_graph_captured(8));

        // Submit 5 requests and finish their prefills -> live_rows == 5, bucket == 8.
        for (uint64_t id = 1ULL; id <= 5ULL; ++id) {
            ASSERT_EQ(sched.submit(make_request(id, 16, 4, static_cast<int32_t>(id * 100ULL))),
                      WARP_OK);
        }
        StepPlan plan{};
        for (int i = 0; i < 5; ++i) {
            ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
            ASSERT_EQ(plan.kind, StepKind::PrefillChunk);
            ASSERT_EQ(sched.complete_prefill_chunk(plan.prefill, 10 + i, false), WARP_OK);
        }

        // Decode plan pads 5 live rows to bucket 8 with dummy rows [5..8) zeroed,
        // and falls back to eager (use_cuda_graph == false) because bucket 8 wasn't captured
        // and budget is exhausted!
        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::DecodeBatch);
        EXPECT_EQ(plan.decode.live_rows, 5);
        EXPECT_EQ(plan.decode.graph_bucket_rows, 8);
        EXPECT_FALSE(plan.decode.use_cuda_graph);
        ASSERT_EQ(plan.decode.kv_lens.size(), 8U);
        for (size_t r = 0U; r < 5U; ++r) {
            EXPECT_EQ(plan.decode.kv_lens[r], 17);
            EXPECT_EQ(plan.decode.positions[r], 16);
        }
        for (size_t r = 5U; r < 8U; ++r) {
            EXPECT_EQ(plan.decode.kv_lens[r], 0);
            EXPECT_EQ(plan.decode.positions[r], -1);
            EXPECT_EQ(plan.decode.row_to_seq[r], -1);
            EXPECT_EQ(plan.decode.token_ids[r], -1);
        }

        // Cancel 4 requests -> 1 active slot remaining -> bucket 1 WAS captured, so graph resumes!
        for (uint64_t id = 2ULL; id <= 5ULL; ++id) {
            ASSERT_EQ(sched.cancel(id), WARP_OK);
        }
        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::DecodeBatch);
        EXPECT_EQ(plan.decode.live_rows, 1);
        EXPECT_EQ(plan.decode.graph_bucket_rows, 1);
        EXPECT_TRUE(plan.decode.use_cuda_graph);

        // Releasing captured bucket 1 restores budget.
        sched.release_captured_graph(1);
        EXPECT_FALSE(sched.is_graph_captured(1));
        EXPECT_EQ(graphs_budget.available_bytes(), kEstimatedBytesPerGraph);

        ASSERT_EQ(sched.cancel(1ULL), WARP_OK);
        sched.clear_cache();
        EXPECT_EQ(swa.live_blocks(), 0U);
        EXPECT_EQ(glob.live_blocks(), 0U);
    }
    driver.expect_zero_leaks();
}

TEST(SchedulerCoreTest, QueueAdmissionCancellationAndValidation) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x22U)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 16ULL);
        ASSERT_NE(res, nullptr);
        KvArena swa = make_arena_or_fail(*res, quiescer, 8U);
        KvArena glob = make_arena_or_fail(*res, quiescer, 4U);

        PrefixCacheConfig pc_cfg{};
        pc_cfg.swa_layers = 1;
        pc_cfg.global_layers = 1;
        pc_cfg.enabled = false;
        PrefixCache cache(pc_cfg, &swa, &glob);

        SchedulerConfig sc_cfg{};
        sc_cfg.max_batch = 2;
        sc_cfg.max_context_tokens = 256;
        sc_cfg.max_chunk_tokens = 64;
        sc_cfg.enable_prefix_cache = false;

        CudaGraphsPoolBudget graphs_budget(2ULL * kEstimatedBytesPerGraph);
        SchedulerCore sched(sc_cfg, cache, graphs_budget);

        // Negative validation checks.
        GenerationRequest empty_req{};
        empty_req.request_id = 10ULL;
        EXPECT_EQ(sched.submit(empty_req), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(sched.submit(make_request(11ULL, 300, 4)), WARP_ERR_INVALID_ARG); // > max_ctx
        EXPECT_EQ(sched.submit(make_request(12ULL, 16, -1)), WARP_ERR_INVALID_ARG); // neg tokens

        // Submit 3 requests with max_batch == 2 -> 2 active, 1 waiting.
        ASSERT_EQ(sched.submit(make_request(1ULL, 32, 4)), WARP_OK);
        ASSERT_EQ(sched.submit(make_request(2ULL, 32, 4)), WARP_OK);
        EXPECT_EQ(sched.submit(make_request(2ULL, 32, 4)), WARP_ERR_INVALID_ARG); // duplicate ID
        ASSERT_EQ(sched.submit(make_request(3ULL, 32, 4)), WARP_OK);
        EXPECT_EQ(sched.active_slot_count(), 2U);
        EXPECT_EQ(sched.waiting_count(), 1U);

        // Cancel waiting request 3 cleanly.
        EXPECT_EQ(sched.cancel(3ULL), WARP_OK);
        EXPECT_EQ(sched.waiting_count(), 0U);
        EXPECT_EQ(sched.cancel(999ULL), WARP_ERR_INVALID_ARG);

        // Submit request 4 (queued), allocate blocks for request 1, then cancel request 1 ->
        // request 1's KV blocks are released and request 4 is immediately admitted!
        ASSERT_EQ(sched.submit(make_request(4ULL, 32, 4)), WARP_OK);
        StepPlan plan{};
        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_GT(swa.live_blocks(), 0U);

        EXPECT_EQ(sched.cancel(1ULL), WARP_OK);
        EXPECT_FALSE(sched.find_slot(1ULL).has_value());
        EXPECT_TRUE(sched.find_slot(4ULL).has_value());
        EXPECT_EQ(sched.waiting_count(), 0U);

        EXPECT_EQ(sched.cancel(2ULL), WARP_OK);
        EXPECT_EQ(sched.cancel(4ULL), WARP_OK);
        EXPECT_FALSE(sched.has_active_or_waiting());
        EXPECT_EQ(swa.live_blocks(), 0U);
        EXPECT_EQ(glob.live_blocks(), 0U);
    }
    driver.expect_zero_leaks();
}

TEST(SchedulerCoreTest, PlanForcedScoreChunksExactTilingAndInvalidInputs) {
    EXPECT_TRUE(plan_forced_score_chunks(0, 512, 16).empty());
    EXPECT_TRUE(plan_forced_score_chunks(100, 0, 16).empty());
    EXPECT_TRUE(plan_forced_score_chunks(100, 64, 0).empty());

    const auto chunks = plan_forced_score_chunks(100, 64, 16);
    ASSERT_EQ(chunks.size(), 2U);

    EXPECT_EQ(chunks[0].q_offset, 0);
    EXPECT_EQ(chunks[0].chunk_len, 64);
    EXPECT_EQ(chunks[0].kv_len_after, 64);
    ASSERT_EQ(chunks[0].lm_head_micro_batches.size(), 4U);
    for (int i = 0; i < 4; ++i) {
        const MicroBatchRange& mb = chunks[0].lm_head_micro_batches[static_cast<size_t>(i)];
        EXPECT_EQ(mb.local_offset, i * 16);
        EXPECT_EQ(mb.global_offset, i * 16);
        EXPECT_EQ(mb.count, 16);
    }

    EXPECT_EQ(chunks[1].q_offset, 64);
    EXPECT_EQ(chunks[1].chunk_len, 36);
    EXPECT_EQ(chunks[1].kv_len_after, 100);
    ASSERT_EQ(chunks[1].lm_head_micro_batches.size(), 3U);
    EXPECT_EQ(chunks[1].lm_head_micro_batches[0].local_offset, 0);
    EXPECT_EQ(chunks[1].lm_head_micro_batches[0].global_offset, 64);
    EXPECT_EQ(chunks[1].lm_head_micro_batches[0].count, 16);
    EXPECT_EQ(chunks[1].lm_head_micro_batches[1].local_offset, 16);
    EXPECT_EQ(chunks[1].lm_head_micro_batches[1].global_offset, 80);
    EXPECT_EQ(chunks[1].lm_head_micro_batches[1].count, 16);
    EXPECT_EQ(chunks[1].lm_head_micro_batches[2].local_offset, 32);
    EXPECT_EQ(chunks[1].lm_head_micro_batches[2].global_offset, 96);
    EXPECT_EQ(chunks[1].lm_head_micro_batches[2].count, 4);
}

TEST(SchedulerCoreTest, MultiRowDecodeGraphPacksFfTokensAndHandlesOverflow) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x23U)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 32ULL);
        ASSERT_NE(res, nullptr);
        KvArena swa = make_arena_or_fail(*res, quiescer, 16U);
        KvArena glob = make_arena_or_fail(*res, quiescer, 8U);

        PrefixCacheConfig pc_cfg{};
        pc_cfg.swa_layers = 1;
        pc_cfg.global_layers = 1;
        pc_cfg.enabled = false;
        PrefixCache cache(pc_cfg, &swa, &glob);

        SchedulerConfig sc_cfg{};
        sc_cfg.max_batch = 2;
        sc_cfg.max_context_tokens = 2048;
        sc_cfg.max_chunk_tokens = 128;
        sc_cfg.enable_prefix_cache = false;
        sc_cfg.enable_cuda_graphs = true;

        CudaGraphsPoolBudget graphs_budget(8ULL * kEstimatedBytesPerGraph);
        SchedulerCore sched(sc_cfg, cache, graphs_budget);

        ASSERT_EQ(sched.submit(make_request(1ULL, 16, 40)), WARP_OK);
        StepPlan plan{};
        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::PrefillChunk);
        ASSERT_EQ(sched.complete_prefill_chunk(plan.prefill, 100, false), WARP_OK);

        // Enqueue 18 ff_tokens -> exceeds kMaxFfDecodeRows (16), so step 1 packs 15 ff_tokens
        // (16 total rows, sample_last_row == false), and step 2 packs the remaining 2 ff_tokens!
        std::vector<int32_t> ff(18U);
        for (size_t i = 0U; i < ff.size(); ++i) {
            ff[i] = 200 + static_cast<int32_t>(i);
        }
        sched.enqueue_ff_tokens(0U, ff, false);

        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::DecodeBatch);
        EXPECT_EQ(plan.decode.live_rows, 16);
        EXPECT_EQ(plan.decode.graph_bucket_rows, 16);
        ASSERT_EQ(plan.decode.slot_slices.size(), 1U);
        EXPECT_EQ(plan.decode.slot_slices[0].row_count, 16);
        EXPECT_EQ(plan.decode.slot_slices[0].ff_token_count, 15);
        EXPECT_FALSE(plan.decode.slot_slices[0].sample_last_row);
        EXPECT_EQ(plan.decode.token_ids[0], 100);
        EXPECT_EQ(plan.decode.token_ids[1], 200);
        EXPECT_EQ(plan.decode.token_ids[15], 214);
        EXPECT_EQ(plan.decode.positions[0], 16);
        EXPECT_EQ(plan.decode.positions[15], 31);
        EXPECT_EQ(plan.decode.kv_lens[0], 17);
        EXPECT_EQ(plan.decode.kv_lens[15], 32);

        // Complete step 1 by advancing last_token_id to ff[15] (215), leaving ff[16..17] pending.
        const std::array<int32_t, 1U> step1_next = {215};
        const std::array<bool, 1U> step1_fin = {false};
        ASSERT_EQ(sched.complete_decode_step(plan.decode, step1_next, step1_fin), WARP_OK);
        EXPECT_EQ(sched.slot(0U).kv_len, 32);
        EXPECT_EQ(sched.slot(0U).last_token_id, 215);
        EXPECT_EQ(sched.slot(0U).grammar.pending_ff_tokens.size(), 2U);

        // Step 2 packs [215, 216, 217] -> 3 live rows, bucket 3, sample_last_row == true!
        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::DecodeBatch);
        EXPECT_EQ(plan.decode.live_rows, 3);
        EXPECT_EQ(plan.decode.graph_bucket_rows, 3);
        ASSERT_EQ(plan.decode.slot_slices.size(), 1U);
        EXPECT_EQ(plan.decode.slot_slices[0].ff_token_count, 2);
        EXPECT_TRUE(plan.decode.slot_slices[0].sample_last_row);
        EXPECT_EQ(plan.decode.token_ids[0], 215);
        EXPECT_EQ(plan.decode.token_ids[1], 216);
        EXPECT_EQ(plan.decode.token_ids[2], 217);
        EXPECT_EQ(plan.decode.positions[0], 32);
        EXPECT_EQ(plan.decode.positions[2], 34);

        const std::array<int32_t, 1U> step2_next = {300};
        const std::array<bool, 1U> step2_fin = {true};
        ASSERT_EQ(sched.complete_decode_step(plan.decode, step2_next, step2_fin), WARP_OK);
        EXPECT_FALSE(sched.has_active_or_waiting());
        EXPECT_EQ(swa.live_blocks(), 0U);
        EXPECT_EQ(glob.live_blocks(), 0U);
    }
    driver.expect_zero_leaks();
}

TEST(SchedulerCoreTest, MultiRowDecodeGraphHitsMaxContextWithoutHang) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x25U)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 32ULL);
        ASSERT_NE(res, nullptr);
        KvArena swa = make_arena_or_fail(*res, quiescer, 16U);
        KvArena glob = make_arena_or_fail(*res, quiescer, 8U);

        PrefixCacheConfig pc_cfg{};
        pc_cfg.swa_layers = 1;
        pc_cfg.global_layers = 1;
        pc_cfg.enabled = false;
        PrefixCache cache(pc_cfg, &swa, &glob);

        // 1. Unconstrained MultiRowDecodeGraph reaching kv_len_after == max_context_tokens.
        SchedulerConfig sc_cfg{};
        sc_cfg.max_batch = 2;
        sc_cfg.max_context_tokens = 10;
        sc_cfg.max_chunk_tokens = 16;
        sc_cfg.enable_prefix_cache = false;

        CudaGraphsPoolBudget graphs_budget(4ULL * kEstimatedBytesPerGraph);
        SchedulerCore sched(sc_cfg, cache, graphs_budget);

        ASSERT_EQ(sched.submit(make_request(1ULL, 8, 10)), WARP_OK);
        StepPlan plan{};
        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::PrefillChunk);
        ASSERT_EQ(sched.complete_prefill_chunk(plan.prefill, 50, false), WARP_OK);

        // Decode step 1: pos 8 -> kv_len 9, sample_last_row == true.
        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::DecodeBatch);
        ASSERT_EQ(plan.decode.slot_slices.size(), 1U);
        EXPECT_TRUE(plan.decode.slot_slices[0].sample_last_row);
        EXPECT_EQ(plan.decode.kv_lens[0], 9);
        const std::array<int32_t, 1U> tok1 = {51};
        const std::array<bool, 1U> fin1 = {false};
        ASSERT_EQ(sched.complete_decode_step(plan.decode, tok1, fin1), WARP_OK);

        // Decode step 2: pos 9 -> kv_len_after == 10 == max_context_tokens -> MUST still sample!
        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::DecodeBatch);
        ASSERT_EQ(plan.decode.slot_slices.size(), 1U);
        EXPECT_EQ(plan.decode.positions[0], 9);
        EXPECT_EQ(plan.decode.kv_lens[0], 10);
        EXPECT_TRUE(plan.decode.slot_slices[0].sample_last_row);
        const std::array<int32_t, 1U> tok2 = {52};
        const std::array<bool, 1U> fin2 = {true};
        ASSERT_EQ(sched.complete_decode_step(plan.decode, tok2, fin2), WARP_OK);
        EXPECT_FALSE(sched.has_active_or_waiting());

        // 2. MultiRowDecodeGraph with ff_tokens reaching kv_len_after == max_context_tokens.
        ASSERT_EQ(sched.submit(make_request(2ULL, 8, 10)), WARP_OK);
        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(sched.complete_prefill_chunk(plan.prefill, 60, false), WARP_OK);
        const std::array<int32_t, 1U> ff1 = {61};
        sched.enqueue_ff_tokens(0U, ff1, false);

        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::DecodeBatch);
        ASSERT_EQ(plan.decode.slot_slices.size(), 1U);
        EXPECT_EQ(plan.decode.slot_slices[0].row_count, 2);
        EXPECT_EQ(plan.decode.slot_slices[0].ff_token_count, 1);
        EXPECT_EQ(plan.decode.kv_lens[1], 10);
        EXPECT_TRUE(plan.decode.slot_slices[0].sample_last_row);
        ASSERT_EQ(sched.complete_decode_step(plan.decode, tok2, fin2), WARP_OK);
        EXPECT_FALSE(sched.has_active_or_waiting());
        EXPECT_EQ(swa.live_blocks(), 0U);
        EXPECT_EQ(glob.live_blocks(), 0U);
    }
    driver.expect_zero_leaks();
}

TEST(SchedulerCoreTest, MultiRowDecodeGraphRespectsMaxChunkTokensCap) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x26U)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 32ULL);
        ASSERT_NE(res, nullptr);
        KvArena swa = make_arena_or_fail(*res, quiescer, 16U);
        KvArena glob = make_arena_or_fail(*res, quiescer, 8U);

        PrefixCacheConfig pc_cfg{};
        pc_cfg.swa_layers = 1;
        pc_cfg.global_layers = 1;
        pc_cfg.enabled = false;
        PrefixCache cache(pc_cfg, &swa, &glob);

        SchedulerConfig sc_cfg{};
        sc_cfg.max_batch = 2;
        sc_cfg.max_context_tokens = 2048;
        sc_cfg.max_chunk_tokens = 4; // Strictly < kMaxFfDecodeRows (16)
        sc_cfg.enable_prefix_cache = false;

        CudaGraphsPoolBudget graphs_budget(4ULL * kEstimatedBytesPerGraph);
        SchedulerCore sched(sc_cfg, cache, graphs_budget);

        ASSERT_EQ(sched.submit(make_request(1ULL, 4, 32)), WARP_OK);
        StepPlan plan{};
        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(sched.complete_prefill_chunk(plan.prefill, 100, false), WARP_OK);

        const std::array<int32_t, 10U> ff = {200, 201, 202, 203, 204, 205, 206, 207, 208, 209};
        sched.enqueue_ff_tokens(0U, ff, false);

        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::DecodeBatch);
        ASSERT_EQ(plan.decode.slot_slices.size(), 1U);
        // row_count = 1 + ff_count must be capped at max_chunk_tokens (4) -> ff_count == 3.
        EXPECT_EQ(plan.decode.slot_slices[0].row_count, 4);
        EXPECT_EQ(plan.decode.slot_slices[0].ff_token_count, 3);
        EXPECT_EQ(plan.decode.live_rows, 4);
        EXPECT_FALSE(plan.decode.slot_slices[0].sample_last_row);

        ASSERT_EQ(sched.cancel(1ULL), WARP_OK);
        EXPECT_EQ(swa.live_blocks(), 0U);
        EXPECT_EQ(glob.live_blocks(), 0U);
    }
    driver.expect_zero_leaks();
}

TEST(SchedulerCoreTest, KvExhaustionDefersNewArrivalWithoutKillingActive) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x27U)), WARP_OK);
    {
        // Reservoir of 4 pages: 1 trailing guard page + 1 data page (32 blocks) per arena.
        auto res = create_reservoir_or_fail(driver, 4ULL);
        ASSERT_NE(res, nullptr);
        KvArena swa = make_arena_or_fail(*res, quiescer, 1U);
        KvArena glob = make_arena_or_fail(*res, quiescer, 1U);

        PrefixCacheConfig pc_cfg{};
        pc_cfg.swa_layers = 1;
        pc_cfg.global_layers = 1;
        pc_cfg.swa_window_size = 1024;
        pc_cfg.swa_block_tokens = 8;
        pc_cfg.global_block_tokens = 64;
        pc_cfg.enabled = false;
        PrefixCache cache(pc_cfg, &swa, &glob);

        SchedulerConfig sc_cfg{};
        sc_cfg.max_batch = 2;
        sc_cfg.max_context_tokens = 512;
        sc_cfg.max_chunk_tokens = 256;
        sc_cfg.enable_prefix_cache = false;

        CudaGraphsPoolBudget graphs_budget(2ULL * kEstimatedBytesPerGraph);
        SchedulerCore sched(sc_cfg, cache, graphs_budget);

        // Req 1 uses 25 SWA blocks (200 tokens -> ceil(200/8)=25 out of 32 data blocks).
        // That leaves 7 SWA blocks free (enough for Req 1 to decode 1 step, NOT enough for Req 2's
        // 160-token / 20-block prefill).
        ASSERT_EQ(sched.submit(make_request(1ULL, 200, 2, 100)), WARP_OK);
        StepPlan plan{};
        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::PrefillChunk);
        ASSERT_EQ(plan.prefill.request_id, 1ULL);
        ASSERT_EQ(sched.complete_prefill_chunk(plan.prefill, 50, false), WARP_OK);

        // Req 2 arrives while Req 1 is Decoding. It gets admitted to slot 1, but its 160-token
        // prefill needs 20 SWA blocks while only 7 remain -> must be deferred back to waiting_
        // while Req 1 continues decoding undisturbed!
        ASSERT_EQ(sched.submit(make_request(2ULL, 160, 1, 500)), WARP_OK);
        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::DecodeBatch);
        ASSERT_EQ(plan.decode.slot_indices.size(), 1U);
        EXPECT_EQ(sched.slot(plan.decode.slot_indices[0]).request_id, 1ULL);
        EXPECT_EQ(sched.waiting_count(), 1U);

        // Complete Req 1 -> frees Req 1's blocks and unblocks admission of Req 2!
        const std::array<int32_t, 1U> tok1 = {51};
        const std::array<bool, 1U> fin1 = {true};
        ASSERT_EQ(sched.complete_decode_step(plan.decode, tok1, fin1), WARP_OK);
        EXPECT_EQ(sched.waiting_count(), 0U);
        EXPECT_EQ(sched.active_slot_count(), 1U);

        // Now Req 2 prefills and completes cleanly!
        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::PrefillChunk);
        EXPECT_EQ(plan.prefill.request_id, 2ULL);
        ASSERT_EQ(sched.complete_prefill_chunk(plan.prefill, 60, true), WARP_OK);
        EXPECT_FALSE(sched.has_active_or_waiting());
        EXPECT_EQ(swa.live_blocks(), 0U);
        EXPECT_EQ(glob.live_blocks(), 0U);
    }
    driver.expect_zero_leaks();
}

TEST(SchedulerCoreTest, KvExhaustionRejectsOnlyUnadmittableSlotAndPreservesHealthy) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x28U)), WARP_OK);
    {
        // Reservoir of 4 pages: 1 trailing guard page + 1 data page (32 blocks) per arena.
        auto res = create_reservoir_or_fail(driver, 4ULL);
        ASSERT_NE(res, nullptr);
        KvArena swa = make_arena_or_fail(*res, quiescer, 1U);
        KvArena glob = make_arena_or_fail(*res, quiescer, 1U);

        PrefixCacheConfig pc_cfg{};
        pc_cfg.swa_layers = 1;
        pc_cfg.global_layers = 1;
        pc_cfg.swa_window_size = 1024;
        pc_cfg.swa_block_tokens = 8;
        pc_cfg.global_block_tokens = 64;
        pc_cfg.enabled = false;
        PrefixCache cache(pc_cfg, &swa, &glob);

        SchedulerConfig sc_cfg{};
        sc_cfg.max_batch = 2;
        sc_cfg.max_context_tokens = 512;
        sc_cfg.max_chunk_tokens = 300;
        sc_cfg.enable_prefix_cache = false;

        CudaGraphsPoolBudget graphs_budget(2ULL * kEstimatedBytesPerGraph);
        SchedulerCore sched(sc_cfg, cache, graphs_budget);

        // 1. Sole request needing 300 tokens (38 SWA blocks > 32 available) emits CapacityReject.
        ASSERT_EQ(sched.submit(make_request(10ULL, 300, 2, 100)), WARP_OK);
        StepPlan plan{};
        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::CapacityReject);
        EXPECT_EQ(plan.reject.request_id, 10ULL);
        EXPECT_EQ(plan.reject.status, WARP_REFUSED_CAPACITY);
        EXPECT_FALSE(sched.has_active_or_waiting());
        EXPECT_EQ(swa.live_blocks(), 0U);
        EXPECT_EQ(glob.live_blocks(), 0U);

        // 2. Two decoding requests fill all 32 usable SWA blocks:
        // Req 20 = 124 tokens (16 blocks, has 4 token slots left in block 15)
        // Req 21 = 128 tokens (16 blocks, exact boundary -> needs block 16 on first decode token).
        ASSERT_EQ(sched.submit(make_request(20ULL, 124, 3, 200)), WARP_OK);
        ASSERT_EQ(sched.submit(make_request(21ULL, 128, 3, 400)), WARP_OK);

        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::PrefillChunk);
        ASSERT_EQ(plan.prefill.request_id, 20ULL);
        ASSERT_EQ(sched.complete_prefill_chunk(plan.prefill, 70, false), WARP_OK);

        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::PrefillChunk);
        ASSERT_EQ(plan.prefill.request_id, 21ULL);
        ASSERT_EQ(sched.complete_prefill_chunk(plan.prefill, 80, false), WARP_OK);
        EXPECT_EQ(swa.live_blocks(), 32U);

        // Next step: Req 20 fits in existing block 15 (pos 124), Req 21 needs block 16 (pos 128) ->
        // ONLY Req 21 gets CapacityReject; Req 20 stays healthy and finishes cleanly!
        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::CapacityReject);
        EXPECT_EQ(plan.reject.request_id, 21ULL);
        EXPECT_EQ(plan.reject.status, WARP_REFUSED_CAPACITY);
        EXPECT_EQ(sched.active_slot_count(), 1U);

        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::DecodeBatch);
        ASSERT_EQ(plan.decode.slot_indices.size(), 1U);
        EXPECT_EQ(sched.slot(plan.decode.slot_indices[0]).request_id, 20ULL);
        const std::array<int32_t, 1U> tok = {71};
        const std::array<bool, 1U> fin = {true};
        ASSERT_EQ(sched.complete_decode_step(plan.decode, tok, fin), WARP_OK);
        EXPECT_FALSE(sched.has_active_or_waiting());
        EXPECT_EQ(swa.live_blocks(), 0U);
        EXPECT_EQ(glob.live_blocks(), 0U);
    }
    driver.expect_zero_leaks();
}

TEST(SchedulerCoreTest, UnstartedPrefixPinningNewcomerDeferredToProtectStartedPrefillAndFifo) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x29U)), WARP_OK);
    {
        // Reservoir of 4 pages: 1 trailing guard page + 1 data page (32 blocks) per arena.
        auto res = create_reservoir_or_fail(driver, 4ULL);
        ASSERT_NE(res, nullptr);
        KvArena swa = make_arena_or_fail(*res, quiescer, 1U);
        KvArena glob = make_arena_or_fail(*res, quiescer, 1U);

        PrefixCacheConfig pc_cfg{};
        pc_cfg.swa_layers = 1;
        pc_cfg.global_layers = 1;
        pc_cfg.swa_window_size = 1024;
        pc_cfg.swa_block_tokens = 8;
        pc_cfg.global_block_tokens = 64;
        pc_cfg.enabled = true;
        PrefixCache cache(pc_cfg, &swa, &glob);

        SchedulerConfig sc_cfg{};
        sc_cfg.max_batch = 3;
        sc_cfg.max_context_tokens = 512;
        sc_cfg.max_chunk_tokens = 64;
        sc_cfg.enable_prefix_cache = true;

        CudaGraphsPoolBudget graphs_budget(2ULL * kEstimatedBytesPerGraph);
        SchedulerCore sched(sc_cfg, cache, graphs_budget);

        // 1. Warm the prefix cache with Req 1 (129 tokens -> publishes 2 super-blocks = 128 tokens
        //    = 16 unpinned SWA blocks in LRU once Req 1 finishes).
        ASSERT_EQ(sched.submit(make_request(1ULL, 129, 1, 1000)), WARP_OK);
        StepPlan plan{};
        for (int chunk = 0; chunk < 3; ++chunk) {
            ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
            ASSERT_EQ(plan.kind, StepKind::PrefillChunk);
            ASSERT_EQ(plan.prefill.request_id, 1ULL);
            const bool is_final = (chunk == 2);
            ASSERT_EQ(sched.complete_prefill_chunk(plan.prefill, is_final ? 10 : -1, is_final),
                      WARP_OK);
        }
        EXPECT_EQ(swa.live_blocks(), 16U);
        EXPECT_EQ(sched.metrics().prefix_cache_hits, 0ULL);
        EXPECT_EQ(sched.metrics().prefix_cache_misses, 1ULL);

        // 2. Start Req 2 (192 tokens = 3 chunks of 64, distinct prompt). Complete chunks 1 and 2
        //    so Req 2 is mid-prefill holding 16 SWA blocks while 16 cached blocks sit in LRU.
        ASSERT_EQ(sched.submit(make_request(2ULL, 192, 1, 2000)), WARP_OK);
        for (int chunk = 0; chunk < 2; ++chunk) {
            ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
            ASSERT_EQ(plan.kind, StepKind::PrefillChunk);
            ASSERT_EQ(plan.prefill.request_id, 2ULL);
            ASSERT_FALSE(plan.prefill.is_final_prompt_chunk);
            ASSERT_EQ(sched.complete_prefill_chunk(plan.prefill), WARP_OK);
        }
        EXPECT_EQ(swa.live_blocks(), 32U);
        EXPECT_EQ(sched.metrics().prefix_cache_hits, 0ULL);
        EXPECT_EQ(sched.metrics().prefix_cache_misses, 2ULL);

        // 3. While Req 2 is mid-prefill, admit newcomer Req 3 (shares Req 1's 128-token prefix and
        //    pins all 16 cached SWA blocks), newcomer Req 4 (miss), and queued Req 5 (waiting_).
        ASSERT_EQ(sched.submit(make_request(3ULL, 140, 1, 1000)), WARP_OK);
        ASSERT_EQ(sched.submit(make_request(4ULL, 140, 1, 3000)), WARP_OK);
        ASSERT_EQ(sched.submit(make_request(5ULL, 140, 1, 4000)), WARP_OK);
        EXPECT_EQ(sched.active_slot_count(), 3U);
        EXPECT_EQ(sched.waiting_count(), 1U);

        // 4. Req 2's final chunk needs 8 SWA blocks: scheduler MUST defer unstarted Req 3 and Req 4
        //    (unpinning Req 3's 16 cached blocks and rolling back their hit/miss counters) so
        //    already-started Req 2 finishes instead of suffering CapacityReject.
        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::PrefillChunk);
        EXPECT_EQ(plan.prefill.request_id, 2ULL);
        EXPECT_EQ(plan.prefill.q_offset, 128);
        EXPECT_EQ(plan.prefill.chunk_len, 64);
        EXPECT_TRUE(plan.prefill.is_final_prompt_chunk);
        EXPECT_EQ(sched.active_slot_count(), 1U);
        EXPECT_EQ(sched.waiting_count(), 3U);
        EXPECT_EQ(sched.metrics().prefix_cache_hits, 0ULL);
        EXPECT_EQ(sched.metrics().prefix_cache_hit_tokens, 0ULL);
        EXPECT_EQ(sched.metrics().prefix_cache_misses, 2ULL);

        ASSERT_EQ(sched.complete_prefill_chunk(plan.prefill, 20, true), WARP_OK);

        // 5. Remaining deferred + queued requests MUST execute in exact FIFO order: 3, 4, 5.
        std::vector<uint64_t> first_scheduled_order;
        while (sched.has_active_or_waiting()) {
            ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
            ASSERT_EQ(plan.kind, StepKind::PrefillChunk);
            if (first_scheduled_order.empty() ||
                first_scheduled_order.back() != plan.prefill.request_id) {
                first_scheduled_order.push_back(plan.prefill.request_id);
            }
            ASSERT_EQ(sched.complete_prefill_chunk(plan.prefill,
                                                   plan.prefill.is_final_prompt_chunk ? 30 : -1,
                                                   plan.prefill.is_final_prompt_chunk),
                      WARP_OK);
        }
        EXPECT_EQ(first_scheduled_order, (std::vector<uint64_t>{3ULL, 4ULL, 5ULL}));

        // Total admissions counted once per completed request (no double-counting).
        const EngineMetrics final_metrics = sched.metrics();
        EXPECT_EQ(final_metrics.prefix_cache_hits + final_metrics.prefix_cache_misses, 5ULL);
        EXPECT_EQ(final_metrics.prefix_cache_hits, 0ULL);
        EXPECT_EQ(final_metrics.prefix_cache_hit_tokens, 0ULL);
        EXPECT_EQ(final_metrics.prefix_cache_misses, 5ULL);

        sched.clear_cache();
        EXPECT_EQ(swa.live_blocks(), 0U);
        EXPECT_EQ(glob.live_blocks(), 0U);
    }
    driver.expect_zero_leaks();
}

TEST(SchedulerCoreTest, MultipleDeferredUnstartedSlotsPreserveFifoAndExactPrefixStats) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x2AU)), WARP_OK);
    {
        // Reservoir of 4 pages: 1 trailing guard page + 1 data page (32 blocks) per arena.
        auto res = create_reservoir_or_fail(driver, 4ULL);
        ASSERT_NE(res, nullptr);
        KvArena swa = make_arena_or_fail(*res, quiescer, 1U);
        KvArena glob = make_arena_or_fail(*res, quiescer, 1U);

        PrefixCacheConfig pc_cfg{};
        pc_cfg.swa_layers = 1;
        pc_cfg.global_layers = 1;
        pc_cfg.swa_window_size = 1024;
        pc_cfg.swa_block_tokens = 8;
        pc_cfg.global_block_tokens = 64;
        pc_cfg.enabled = true;
        PrefixCache cache(pc_cfg, &swa, &glob);

        SchedulerConfig sc_cfg{};
        sc_cfg.max_batch = 3;
        sc_cfg.max_context_tokens = 512;
        sc_cfg.max_chunk_tokens = 256;
        sc_cfg.enable_prefix_cache = true;

        CudaGraphsPoolBudget graphs_budget(2ULL * kEstimatedBytesPerGraph);
        SchedulerCore sched(sc_cfg, cache, graphs_budget);

        // Req 1 occupies 25 SWA blocks (200 tokens, publishing 3 super-blocks = 192 tokens = 24
        // SWA blocks pinned by Req 1), leaving 7 free SWA blocks while Decoding.
        ASSERT_EQ(sched.submit(make_request(1ULL, 200, 2, 1000)), WARP_OK);
        StepPlan plan{};
        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::PrefillChunk);
        ASSERT_EQ(sched.complete_prefill_chunk(plan.prefill, 50, false), WARP_OK);
        EXPECT_EQ(sched.metrics().prefix_cache_hits, 0ULL);
        EXPECT_EQ(sched.metrics().prefix_cache_misses, 1ULL);

        // Submit Req 2 (hits Req 1's 192-token prefix, needs 8 more SWA blocks for 64 tail tokens
        // > 7 free), Req 3 (miss, needs 20 SWA blocks > 7 free), and Req 4 (queued in waiting_).
        ASSERT_EQ(sched.submit(make_request(2ULL, 256, 1, 1000)), WARP_OK);
        ASSERT_EQ(sched.submit(make_request(3ULL, 160, 1, 5000)), WARP_OK);
        ASSERT_EQ(sched.submit(make_request(4ULL, 160, 1, 6000)), WARP_OK);

        // Both unstarted slots (Req 2 hit + Req 3 miss) fail in the same pass, roll back their
        // prefix-cache counters, and return to waiting_ in FIFO order [2, 3, 4] while Req 1
        // continues decoding undisturbed.
        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::DecodeBatch);
        ASSERT_EQ(plan.decode.slot_indices.size(), 1U);
        EXPECT_EQ(sched.slot(plan.decode.slot_indices[0]).request_id, 1ULL);
        EXPECT_EQ(sched.waiting_count(), 3U);
        EXPECT_EQ(sched.metrics().prefix_cache_hits, 0ULL);
        EXPECT_EQ(sched.metrics().prefix_cache_hit_tokens, 0ULL);
        EXPECT_EQ(sched.metrics().prefix_cache_misses, 1ULL);

        // Complete Req 1 -> frees Req 1's blocks and unblocks admission in FIFO order.
        const std::array<int32_t, 1U> tok1 = {51};
        const std::array<bool, 1U> fin1 = {true};
        ASSERT_EQ(sched.complete_decode_step(plan.decode, tok1, fin1), WARP_OK);

        // Req 2 runs first with its 192-token prefix hit, then Req 3, then Req 4.
        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::PrefillChunk);
        EXPECT_EQ(plan.prefill.request_id, 2ULL);
        EXPECT_EQ(plan.prefill.q_offset, 192);
        EXPECT_EQ(plan.prefill.chunk_len, 64);
        ASSERT_EQ(sched.complete_prefill_chunk(plan.prefill, 60, true), WARP_OK);

        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::PrefillChunk);
        EXPECT_EQ(plan.prefill.request_id, 3ULL);
        EXPECT_EQ(plan.prefill.q_offset, 0);
        ASSERT_EQ(sched.complete_prefill_chunk(plan.prefill, 70, true), WARP_OK);

        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::PrefillChunk);
        EXPECT_EQ(plan.prefill.request_id, 4ULL);
        EXPECT_EQ(plan.prefill.q_offset, 0);
        ASSERT_EQ(sched.complete_prefill_chunk(plan.prefill, 80, true), WARP_OK);

        EXPECT_FALSE(sched.has_active_or_waiting());
        const EngineMetrics final_metrics = sched.metrics();
        EXPECT_EQ(final_metrics.prefix_cache_hits, 1ULL);
        EXPECT_EQ(final_metrics.prefix_cache_hit_tokens, 192ULL);
        EXPECT_EQ(final_metrics.prefix_cache_misses, 3ULL);

        sched.clear_cache();
        EXPECT_EQ(swa.live_blocks(), 0U);
        EXPECT_EQ(glob.live_blocks(), 0U);
    }
    driver.expect_zero_leaks();
}

TEST(SchedulerCoreTest, ReconfigureResizesSlotsTogglesCacheAndRejectsWhenBusy) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x2BU)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 32ULL);
        ASSERT_NE(res, nullptr);
        KvArena swa = make_arena_or_fail(*res, quiescer, 16U);
        KvArena glob = make_arena_or_fail(*res, quiescer, 8U);

        PrefixCacheConfig pc_cfg{};
        pc_cfg.swa_layers = 1;
        pc_cfg.global_layers = 1;
        pc_cfg.swa_window_size = 1024;
        pc_cfg.swa_block_tokens = 8;
        pc_cfg.global_block_tokens = 64;
        pc_cfg.enabled = true;
        PrefixCache cache(pc_cfg, &swa, &glob);

        SchedulerConfig cfg{};
        cfg.max_batch = 2;
        cfg.max_context_tokens = 2048;
        cfg.max_chunk_tokens = 256;
        cfg.enable_prefix_cache = true;
        cfg.enable_cuda_graphs = true;

        CudaGraphsPoolBudget graphs_budget(4ULL * kEstimatedBytesPerGraph);
        SchedulerCore sched(cfg, cache, graphs_budget);
        EXPECT_EQ(sched.available_slots(), 2U);

        // Red control 1: invalid dimensions rejected.
        SchedulerConfig bad = cfg;
        bad.max_batch = 0;
        EXPECT_EQ(sched.reconfigure(bad), WARP_ERR_INVALID_ARG);

        // Submit 1 request -> active_slot_count() == 1 -> reconfigure MUST reject with BUSY.
        ASSERT_EQ(sched.submit(make_request(1ULL, 128, 1, 100)), WARP_OK);
        EXPECT_EQ(sched.available_slots(), 1U);
        SchedulerConfig grow = cfg;
        grow.max_batch = 4;
        grow.max_context_tokens = 4096;
        EXPECT_EQ(sched.reconfigure(grow), WARP_ERR_BUSY);
        EXPECT_EQ(sched.config().max_batch, 2);

        // Complete request 1 so prefix cache holds unpinned entries and scheduler is idle.
        StepPlan plan{};
        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(sched.complete_prefill_chunk(plan.prefill, 42, true), WARP_OK);
        EXPECT_EQ(sched.available_slots(), 2U);
        ASSERT_GT(cache.reclaimable_unpinned_blocks(), 0U);

        // Grow max_batch 2 -> 4 and disable prefix_cache (must drain unpinned LRU & reclaim pages).
        grow.enable_prefix_cache = false;
        ASSERT_EQ(sched.reconfigure(grow), WARP_OK);
        EXPECT_EQ(sched.config().max_batch, 4);
        EXPECT_EQ(sched.config().max_context_tokens, 4096);
        EXPECT_EQ(sched.available_slots(), 4U);
        EXPECT_FALSE(cache.config().enabled);
        EXPECT_EQ(swa.mapped_pages(), 0U);
        EXPECT_EQ(glob.mapped_pages(), 0U);

        // Verify all 4 slots can be occupied concurrently, then cancel and shrink 4 -> 1.
        for (uint64_t id = 10ULL; id < 14ULL; ++id) {
            ASSERT_EQ(sched.submit(make_request(id, 32, 2, static_cast<int32_t>(id * 100ULL))),
                      WARP_OK);
        }
        EXPECT_EQ(sched.available_slots(), 0U);
        for (uint64_t id = 10ULL; id < 14ULL; ++id) {
            ASSERT_EQ(sched.cancel(id), WARP_OK);
        }
        SchedulerConfig shrink = grow;
        shrink.max_batch = 1;
        ASSERT_EQ(sched.reconfigure(shrink), WARP_OK);
        EXPECT_EQ(sched.available_slots(), 1U);
    }
    driver.expect_zero_leaks();
}

TEST(SchedulerCoreTest, CanAdmitRequestNeverCountsPinnedPrefixCacheAndClearsGraphsBudget) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x2CU)), WARP_OK);
    {
        // Tight SWA arena: 1 page = 32 blocks (256 tokens). Global: 1 page = 32 blocks.
        auto res = create_reservoir_or_fail(driver, 4ULL);
        ASSERT_NE(res, nullptr);
        KvArena swa = make_arena_or_fail(*res, quiescer, 1U);
        KvArena glob = make_arena_or_fail(*res, quiescer, 1U);

        PrefixCacheConfig pc_cfg{};
        pc_cfg.swa_layers = 1;
        pc_cfg.global_layers = 1;
        pc_cfg.swa_window_size = 1024;
        pc_cfg.swa_block_tokens = 8;
        pc_cfg.global_block_tokens = 64;
        pc_cfg.enabled = true;
        PrefixCache cache(pc_cfg, &swa, &glob);

        SchedulerConfig cfg{};
        cfg.max_batch = 2;
        cfg.max_context_tokens = 512;
        cfg.max_chunk_tokens = 256;
        cfg.enable_prefix_cache = true;
        cfg.enable_cuda_graphs = true;

        CudaGraphsPoolBudget graphs_budget(4ULL * kEstimatedBytesPerGraph);
        SchedulerCore sched(cfg, cache, graphs_budget);

        // Warm cache with 192-token prompt (24 SWA blocks, 3 Global blocks -> unpinned after done).
        ASSERT_EQ(sched.submit(make_request(1ULL, 192, 1, 1000)), WARP_OK);
        StepPlan plan{};
        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(sched.complete_prefill_chunk(plan.prefill, 10, true), WARP_OK);

        // Unpinned cached blocks ARE counted as reclaimable -> full 32 SWA blocks available!
        const auto [avail_swa_unpinned, avail_glob_unpinned] = sched.available_kv_blocks();
        EXPECT_EQ(avail_swa_unpinned, 32U);
        EXPECT_EQ(avail_glob_unpinned, 32U);
        EXPECT_TRUE(sched.can_admit_request(200U, 56U)); // 256 tokens = 32 SWA blocks -> fits!
        EXPECT_FALSE(sched.can_admit_request(0U, 10U));  // empty prompt invalid
        EXPECT_FALSE(sched.can_admit_request(600U, 1U)); // > max_context_tokens

        // Red control: Request 2 hits and PINS the 128-token prefix (16 SWA blocks pinned!),
        // leaving only 16 free/reclaimable SWA blocks (128 tokens). A newcomer needing 160 tokens
        // (20 SWA blocks) MUST be rejected by can_admit_request even though 16 free + 16 pinned
        // == 32 >= 20!
        ASSERT_EQ(sched.submit(make_request(2ULL, 192, 4, 1000)), WARP_OK);
        EXPECT_EQ(sched.available_slots(), 1U);
        const auto [avail_swa_pinned, avail_glob_pinned] = sched.available_kv_blocks();
        EXPECT_EQ(avail_swa_pinned, 16U);
        EXPECT_LT(avail_glob_pinned, 32U);
        EXPECT_FALSE(sched.can_admit_request(160U, 0U)); // 20 SWA blocks > 16 avail
        EXPECT_TRUE(sched.can_admit_request(120U, 8U));  // 16 SWA blocks <= 16 avail

        // Saturate both slots -> available_slots() == 0 -> even 1-token request rejected!
        ASSERT_EQ(sched.submit(make_request(3ULL, 8, 1, 9000)), WARP_OK);
        EXPECT_EQ(sched.available_slots(), 0U);
        EXPECT_FALSE(sched.can_admit_request(1U, 1U));

        ASSERT_EQ(sched.cancel(3ULL), WARP_OK);
        ASSERT_EQ(sched.cancel(2ULL), WARP_OK);
        EXPECT_EQ(sched.available_slots(), 2U);
        EXPECT_TRUE(sched.can_admit_request(200U, 56U));

        // Verify clear_captured_graphs() reconciles graphs_reserved_bytes and CudaGraphsPoolBudget.
        EXPECT_TRUE(sched.should_capture_graph(1));
        EXPECT_TRUE(sched.should_capture_graph(2));
        EXPECT_TRUE(sched.should_capture_graph(4));
        EXPECT_EQ(sched.graphs_reserved_bytes(), 3ULL * kEstimatedBytesPerGraph);
        EXPECT_EQ(graphs_budget.available_bytes(), kEstimatedBytesPerGraph);

        sched.clear_captured_graphs();
        EXPECT_EQ(sched.graphs_reserved_bytes(), 0ULL);
        EXPECT_FALSE(sched.is_graph_captured(1));
        EXPECT_FALSE(sched.is_graph_captured(2));
        EXPECT_FALSE(sched.is_graph_captured(4));
        EXPECT_EQ(graphs_budget.available_bytes(), 4ULL * kEstimatedBytesPerGraph);

        sched.clear_cache();
        EXPECT_EQ(swa.live_blocks(), 0U);
        EXPECT_EQ(glob.live_blocks(), 0U);
    }
    driver.expect_zero_leaks();
}

sampling::ReasoningDialect make_generic_test_dialect() {
    sampling::ReasoningDialect dialect{};
    dialect.eos_token_ids = {1, 2};
    dialect.thought_start_seq = {899};
    dialect.thought_end_seq = {900};
    dialect.tool_call_start_seq = {901};
    return dialect;
}

TEST(SchedulerCoreTest, Compact6SpecDecodeBuckets) {
    // Compact6 buckets: {1, 2, 3, 4, 8, 16}.
    EXPECT_EQ(select_decode_bucket(1, 16), 1);
    EXPECT_EQ(select_decode_bucket(2, 16), 2);
    EXPECT_EQ(select_decode_bucket(3, 16), 3);
    EXPECT_EQ(select_decode_bucket(4, 16), 4);
    EXPECT_EQ(select_decode_bucket(5, 16), 8);
    EXPECT_EQ(select_decode_bucket(6, 16), 8);
    EXPECT_EQ(select_decode_bucket(7, 16), 8);
    EXPECT_EQ(select_decode_bucket(8, 16), 8);
    EXPECT_EQ(select_decode_bucket(9, 16), 16);
    EXPECT_EQ(select_decode_bucket(6, 5), 5);
}

TEST(SchedulerCoreTest, SpeculativeCommitSlotsZeroAndFullAcceptanceStreaksAndPrefixPublish) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x2DU)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 48ULL);
        ASSERT_NE(res, nullptr);
        KvArena swa = make_arena_or_fail(*res, quiescer, 24U);
        KvArena glob = make_arena_or_fail(*res, quiescer, 8U);

        PrefixCacheConfig pc_cfg{};
        pc_cfg.swa_layers = 2;
        pc_cfg.global_layers = 1;
        pc_cfg.swa_window_size = 1024;
        pc_cfg.swa_block_tokens = 8;
        pc_cfg.global_block_tokens = 64;
        pc_cfg.swa_ring_capacity_tokens = 1600;
        pc_cfg.enabled = true;
        PrefixCache cache(pc_cfg, &swa, &glob);

        SchedulerConfig sc_cfg{};
        sc_cfg.max_batch = 2;
        sc_cfg.max_context_tokens = 4096;
        sc_cfg.max_chunk_tokens = 256;
        sc_cfg.enable_prefix_cache = true;
        sc_cfg.enable_cuda_graphs = true;

        CudaGraphsPoolBudget graphs_budget(8ULL * kEstimatedBytesPerGraph);
        SchedulerCore sched(sc_cfg, cache, graphs_budget);

        // Request 1: 60-token prompt (just shy of 64-token Global/prefix boundary).
        GenerationRequest req1 = make_request(1ULL, 60, 40, 100);
        req1.reasoning.enable_thinking = false;
        ASSERT_EQ(sched.submit(req1), WARP_OK);

        StepPlan plan{};
        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::PrefillChunk);
        ASSERT_EQ(sched.complete_prefill_chunk(plan.prefill, 500, false), WARP_OK);
        EXPECT_FALSE(sched.has_pending_prefill());
        EXPECT_EQ(sched.active_decode_slots(), (std::vector<size_t>{0U}));

        sampling::PhaseSamplerHost sampler;
        ASSERT_EQ(sampler.init(2048, req1.sampling, make_generic_test_dialect(), req1.reasoning,
                               req1.max_new_tokens, {}),
                  WARP_OK);
        // Mirror the 1 token emitted at end of prefill.
        (void)sampler.consume_gpu_result(1ULL, sampling::SamplingTokenResult{.sampled_id = 500});
        uint64_t step_idx = 1ULL;

        const size_t swa_before_streak = swa.live_blocks();
        const size_t glob_before_streak = glob.live_blocks();
        ASSERT_EQ(swa_before_streak, 16U); // 8 blocks * 2 SWA layers
        ASSERT_EQ(glob_before_streak, 1U); // 1 Global block
        EXPECT_EQ(cache.stats().global_cached_groups, 0U);

        // 0% acceptance streak (3 steps proposing K=7 drafts crossing pos 64 each time,
        // committing only 1 bonus token per step -> kv_len 60 -> 61 -> 62 -> 63).
        const std::array<int32_t, 7U> drafts = {600, 601, 602, 603, 604, 605, 606};
        for (int step = 0; step < 3; ++step) {
            const std::array<std::span<const int32_t>, 2U> per_slot = {
                std::span<const int32_t>(drafts),
                {},
            };
            ASSERT_EQ(sched.build_speculative_decode_step(per_slot, plan), WARP_OK);
            ASSERT_EQ(plan.kind, StepKind::DecodeBatch);
            EXPECT_EQ(plan.decode.live_rows, 8);
            EXPECT_EQ(plan.decode.graph_bucket_rows, 8);
            ASSERT_EQ(plan.decode.slot_slices.size(), 1U);
            EXPECT_TRUE(plan.decode.slot_slices[0].is_speculative);
            EXPECT_EQ(plan.decode.slot_slices[0].spec_draft_count, 7);
            EXPECT_EQ(plan.decode.slot_slices[0].row_count, 8);
            // Global block 1 and SWA block 8 were speculatively allocated.
            EXPECT_EQ(glob.live_blocks(), glob_before_streak + 1U);
            EXPECT_EQ(swa.live_blocks(), swa_before_streak + 2U);

            const std::array<int32_t, 1U> accepted = {501 + step};
            const std::array<float, 1U> lps = {-0.25F};
            const std::array<SpecSlotCommitInput, 1U> inputs = {SpecSlotCommitInput{
                .slot_idx = 0U,
                .sampler = &sampler,
                .sampling_step_idx = &step_idx,
                .accepted_tokens = accepted,
                .token_logprobs = lps,
                .grammar_mutated = false,
            }};
            std::vector<StepEvent> events;
            std::vector<SpecSlotCommitResult> results;
            ASSERT_EQ(sched.commit_slots(
                          plan.decode, inputs, [&](const StepEvent& ev) { events.push_back(ev); },
                          results),
                      WARP_OK);
            ASSERT_EQ(results.size(), 1U);
            EXPECT_EQ(results[0].actual_committed_count, 1);
            EXPECT_EQ(results[0].accepted_draft_count, 0);
            EXPECT_EQ(results[0].kv_len_after, 61 + step);
            EXPECT_EQ(results[0].rolled_back_kv_tokens, 7);
            EXPECT_FALSE(results[0].is_finished);
            ASSERT_EQ(events.size(), 1U);
            EXPECT_EQ(events[0].token_id, 501 + step);
            EXPECT_FLOAT_EQ(events[0].logprob, -0.25F);

            // Rollback freed speculative Global block 1 and SWA block 8 back to exact pre-spec!
            EXPECT_EQ(glob.live_blocks(), glob_before_streak);
            EXPECT_EQ(swa.live_blocks(), swa_before_streak);
            EXPECT_EQ(cache.stats().global_cached_groups, 0U);
        }

        // 100% acceptance step (base=63, K=7 -> commits all 8 tokens -> kv_len=71, crossing 64!).
        const std::array<std::span<const int32_t>, 2U> per_slot_full = {
            std::span<const int32_t>(drafts),
            {},
        };
        ASSERT_EQ(sched.build_speculative_decode_step(per_slot_full, plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::DecodeBatch);
        EXPECT_EQ(plan.decode.token_ids[0], 503);
        EXPECT_EQ(plan.decode.token_ids[1], 600);
        EXPECT_EQ(plan.decode.token_ids[7], 606);
        EXPECT_EQ(plan.decode.positions[0], 63);
        EXPECT_EQ(plan.decode.positions[7], 70);
        EXPECT_EQ(plan.decode.kv_lens[7], 71);

        const std::array<int32_t, 8U> full_accepted = {600, 601, 602, 603, 604, 605, 606, 607};
        const std::array<float, 8U> full_lps = {-0.1F, -0.2F, -0.3F, -0.4F,
                                                -0.5F, -0.6F, -0.7F, -0.8F};
        const std::array<SpecSlotCommitInput, 1U> full_inputs = {SpecSlotCommitInput{
            .slot_idx = 0U,
            .sampler = &sampler,
            .sampling_step_idx = &step_idx,
            .accepted_tokens = full_accepted,
            .token_logprobs = full_lps,
            .grammar_mutated = true,
        }};
        std::vector<StepEvent> full_events;
        std::vector<SpecSlotCommitResult> full_results;
        ASSERT_EQ(sched.commit_slots(
                      plan.decode, full_inputs,
                      [&](const StepEvent& ev) { full_events.push_back(ev); }, full_results),
                  WARP_OK);
        ASSERT_EQ(full_results.size(), 1U);
        EXPECT_EQ(full_results[0].actual_committed_count, 8);
        EXPECT_EQ(full_results[0].accepted_draft_count, 7);
        EXPECT_EQ(full_results[0].kv_len_after, 71);
        EXPECT_EQ(full_results[0].rolled_back_kv_tokens, 0);
        EXPECT_EQ(sched.slot(0U).last_token_id, 607);
        ASSERT_EQ(full_events.size(), 8U);
        for (size_t i = 0U; i < 8U; ++i) {
            EXPECT_EQ(full_events[i].token_id, full_accepted[i]);
            EXPECT_FLOAT_EQ(full_events[i].logprob, full_lps[i]);
            EXPECT_TRUE(full_events[i].grammar_mutated);
        }

        // Crossing committed_kv_len=64 published super-block 0 (prompt[0..59] + 500..503)!
        EXPECT_EQ(cache.stats().global_cached_groups, 1U);
        EXPECT_EQ(cache.stats().swa_cached_groups, 1U);

        // Request 2 shares the exact 64 committed tokens + 1 new token -> hits 64 in PrefixCache!
        GenerationRequest req2{};
        req2.request_id = 2ULL;
        req2.max_new_tokens = 1;
        req2.prompt_tokens = req1.prompt_tokens;
        req2.prompt_tokens.push_back(500);
        req2.prompt_tokens.push_back(501);
        req2.prompt_tokens.push_back(502);
        req2.prompt_tokens.push_back(503);
        req2.prompt_tokens.push_back(777);
        ASSERT_EQ(sched.submit(req2), WARP_OK);
        EXPECT_TRUE(sched.has_pending_prefill());
        ASSERT_EQ(sched.build_speculative_decode_step({}, plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::PrefillChunk);
        EXPECT_EQ(plan.prefill.request_id, 2ULL);
        EXPECT_EQ(plan.prefill.q_offset, 64);
        EXPECT_EQ(plan.prefill.chunk_len, 1);
        ASSERT_EQ(sched.complete_prefill_chunk(plan.prefill, 778, true), WARP_OK);

        ASSERT_EQ(sched.cancel(1ULL), WARP_OK);
        sched.clear_cache();
        EXPECT_EQ(swa.live_blocks(), 0U);
        EXPECT_EQ(glob.live_blocks(), 0U);
    }
    driver.expect_zero_leaks();
}

TEST(SchedulerCoreTest, SpeculativeCommitSlotsMidWindowTruncationAndReasoningCuts) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x2EU)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 48ULL);
        ASSERT_NE(res, nullptr);
        KvArena swa = make_arena_or_fail(*res, quiescer, 24U);
        KvArena glob = make_arena_or_fail(*res, quiescer, 8U);

        PrefixCacheConfig pc_cfg{};
        pc_cfg.swa_layers = 1;
        pc_cfg.global_layers = 1;
        pc_cfg.swa_window_size = 1024;
        pc_cfg.swa_block_tokens = 8;
        pc_cfg.global_block_tokens = 64;
        pc_cfg.swa_ring_capacity_tokens = 1600;
        pc_cfg.enabled = false;
        PrefixCache cache(pc_cfg, &swa, &glob);

        SchedulerConfig sc_cfg{};
        sc_cfg.max_batch = 1;
        sc_cfg.max_context_tokens = 4096;
        sc_cfg.max_chunk_tokens = 256;
        sc_cfg.enable_prefix_cache = false;
        sc_cfg.enable_cuda_graphs = false;

        CudaGraphsPoolBudget graphs_budget(2ULL * kEstimatedBytesPerGraph);
        SchedulerCore sched(sc_cfg, cache, graphs_budget);
        const sampling::ReasoningDialect dialect = make_generic_test_dialect();

        auto start_decoding_req = [&](uint64_t id, int prompt_len, int32_t max_new,
                                      const sampling::ReasoningConfig& rcfg,
                                      int32_t sampler_max_new,
                                      sampling::PhaseSamplerHost& sampler_out) {
            GenerationRequest req = make_request(id, prompt_len, max_new, 100);
            req.reasoning = rcfg;
            ASSERT_EQ(sched.submit(req), WARP_OK);
            StepPlan p{};
            ASSERT_EQ(sched.plan_next_step(p), WARP_OK);
            ASSERT_EQ(p.kind, StepKind::PrefillChunk);
            ASSERT_EQ(sched.complete_prefill_chunk(p.prefill, 42, false), WARP_OK);
            ASSERT_EQ(sampler_out.init(2048, req.sampling, dialect, rcfg, sampler_max_new, {}),
                      WARP_OK);
            (void)sampler_out.consume_gpu_result(id,
                                                 sampling::SamplingTokenResult{.sampled_id = 42});
        };

        // (a) Mid-window EOS truncation: tokens past EOS (id=1) are NEVER emitted and KV is rolled
        //     back cleanly.
        {
            sampling::ReasoningConfig rcfg{};
            rcfg.enable_thinking = false;
            sampling::PhaseSamplerHost sampler;
            start_decoding_req(10ULL, 62, 20, rcfg, 20, sampler);

            const std::array<int32_t, 6U> drafts = {10, 11, 1, 12, 13, 14};
            const std::array<std::span<const int32_t>, 1U> ps = {drafts};
            StepPlan plan{};
            ASSERT_EQ(sched.build_speculative_decode_step(ps, plan), WARP_OK);

            const std::array<int32_t, 5U> accepted = {10, 11, 1, 12, 13};
            const std::array<SpecSlotCommitInput, 1U> in = {SpecSlotCommitInput{
                .slot_idx = 0U,
                .sampler = &sampler,
                .accepted_tokens = accepted,
            }};
            std::vector<StepEvent> events;
            std::vector<SpecSlotCommitResult> results;
            ASSERT_EQ(
                sched.commit_slots(
                    plan.decode, in, [&](const StepEvent& ev) { events.push_back(ev); }, results),
                WARP_OK);
            ASSERT_EQ(results.size(), 1U);
            EXPECT_EQ(results[0].actual_committed_count, 3);
            EXPECT_EQ(results[0].kv_len_after, 65);
            EXPECT_EQ(results[0].rolled_back_kv_tokens, 4);
            EXPECT_TRUE(results[0].truncated_by_stop_or_reasoning);
            EXPECT_TRUE(results[0].is_finished);
            EXPECT_EQ(results[0].finish_reason, WARP_FINISH_STOP);
            ASSERT_EQ(events.size(), 3U);
            EXPECT_EQ(events[2].token_id, 1);
            EXPECT_TRUE(events[2].is_finished);
            EXPECT_EQ(events[2].finish_reason, WARP_FINISH_STOP);
            EXPECT_FALSE(sched.has_active_or_waiting());
            EXPECT_EQ(swa.live_blocks(), 0U);
            EXPECT_EQ(glob.live_blocks(), 0U);
        }

        // (b) Mid-window max_new_tokens truncation (sampler hits max_new_tokens=3 at index 1).
        {
            sampling::ReasoningConfig rcfg{};
            rcfg.enable_thinking = false;
            sampling::PhaseSamplerHost sampler;
            start_decoding_req(11ULL, 62, 10, rcfg, 3, sampler);

            const std::array<int32_t, 4U> drafts = {20, 21, 22, 23};
            const std::array<std::span<const int32_t>, 1U> ps = {drafts};
            StepPlan plan{};
            ASSERT_EQ(sched.build_speculative_decode_step(ps, plan), WARP_OK);

            const std::array<int32_t, 5U> accepted = {20, 21, 22, 23, 24};
            const std::array<SpecSlotCommitInput, 1U> in = {SpecSlotCommitInput{
                .slot_idx = 0U,
                .sampler = &sampler,
                .accepted_tokens = accepted,
            }};
            std::vector<StepEvent> events;
            std::vector<SpecSlotCommitResult> results;
            ASSERT_EQ(
                sched.commit_slots(
                    plan.decode, in, [&](const StepEvent& ev) { events.push_back(ev); }, results),
                WARP_OK);
            ASSERT_EQ(results.size(), 1U);
            EXPECT_EQ(results[0].actual_committed_count, 2);
            EXPECT_EQ(results[0].kv_len_after, 64);
            EXPECT_EQ(results[0].rolled_back_kv_tokens, 3);
            EXPECT_TRUE(results[0].truncated_by_stop_or_reasoning);
            EXPECT_TRUE(results[0].is_finished);
            EXPECT_EQ(results[0].finish_reason, WARP_FINISH_LENGTH);
            ASSERT_EQ(events.size(), 2U);
            EXPECT_EQ(events[1].token_id, 21);
            EXPECT_EQ(events[1].finish_reason, WARP_FINISH_LENGTH);
            EXPECT_EQ(swa.live_blocks(), 0U);
            EXPECT_EQ(glob.live_blocks(), 0U);
        }

        // (c) Thought-end delimiter (Thought -> Answer) cuts immediately and rolls back tail KV.
        {
            sampling::ReasoningConfig rcfg{};
            rcfg.enable_thinking = true;
            rcfg.prompt_opens_thought = true;
            rcfg.reasoning_budget_tokens = 100;
            sampling::PhaseSamplerHost sampler;
            start_decoding_req(12ULL, 62, 20, rcfg, 20, sampler);
            ASSERT_EQ(sampler.phase(), sampling::ReasoningPhase::Thought);

            const size_t pre_swa = swa.live_blocks();
            const size_t pre_glob = glob.live_blocks();
            const std::array<int32_t, 5U> drafts = {30, 900, 31, 32, 33};
            const std::array<std::span<const int32_t>, 1U> ps = {drafts};
            StepPlan plan{};
            ASSERT_EQ(sched.build_speculative_decode_step(ps, plan), WARP_OK);
            EXPECT_EQ(glob.live_blocks(), pre_glob + 1U);

            const std::array<int32_t, 4U> accepted = {30, 900, 31, 32};
            const std::array<SpecSlotCommitInput, 1U> in = {SpecSlotCommitInput{
                .slot_idx = 0U,
                .sampler = &sampler,
                .accepted_tokens = accepted,
            }};
            std::vector<StepEvent> events;
            std::vector<SpecSlotCommitResult> results;
            ASSERT_EQ(
                sched.commit_slots(
                    plan.decode, in, [&](const StepEvent& ev) { events.push_back(ev); }, results),
                WARP_OK);
            ASSERT_EQ(results.size(), 1U);
            EXPECT_EQ(results[0].actual_committed_count, 2);
            EXPECT_EQ(results[0].kv_len_after, 64);
            EXPECT_EQ(results[0].rolled_back_kv_tokens, 4);
            EXPECT_TRUE(results[0].truncated_by_stop_or_reasoning);
            EXPECT_FALSE(results[0].is_finished);
            EXPECT_EQ(sampler.phase(), sampling::ReasoningPhase::Answer);
            EXPECT_TRUE(sampler.controller().thought_closed());
            // Rolled back Global block 1 & SWA block 8!
            EXPECT_EQ(swa.live_blocks(), pre_swa);
            EXPECT_EQ(glob.live_blocks(), pre_glob);
            ASSERT_EQ(events.size(), 2U);
            EXPECT_EQ(events[1].token_id, 900);

            ASSERT_EQ(sched.cancel(12ULL), WARP_OK);
            EXPECT_EQ(swa.live_blocks(), 0U);
            EXPECT_EQ(glob.live_blocks(), 0U);
        }

        // (d) reasoning_budget_tokens cut (Thought -> Forcing) rolls back past-budget drafts.
        {
            sampling::ReasoningConfig rcfg{};
            rcfg.enable_thinking = true;
            rcfg.prompt_opens_thought = true;
            rcfg.reasoning_budget_tokens = 3; // 1 already consumed at prefill -> 2 remaining
            sampling::PhaseSamplerHost sampler;
            start_decoding_req(13ULL, 62, 20, rcfg, 20, sampler);

            const size_t pre_glob = glob.live_blocks();
            const std::array<int32_t, 5U> drafts = {40, 41, 42, 43, 44};
            const std::array<std::span<const int32_t>, 1U> ps = {drafts};
            StepPlan plan{};
            ASSERT_EQ(sched.build_speculative_decode_step(ps, plan), WARP_OK);

            const std::array<int32_t, 5U> accepted = {40, 41, 42, 43, 44};
            const std::array<SpecSlotCommitInput, 1U> in = {SpecSlotCommitInput{
                .slot_idx = 0U,
                .sampler = &sampler,
                .accepted_tokens = accepted,
            }};
            std::vector<SpecSlotCommitResult> results;
            ASSERT_EQ(sched.commit_slots(plan.decode, in, {}, results), WARP_OK);
            ASSERT_EQ(results.size(), 1U);
            EXPECT_EQ(results[0].actual_committed_count, 2);
            EXPECT_EQ(results[0].kv_len_after, 64);
            EXPECT_TRUE(results[0].truncated_by_stop_or_reasoning);
            EXPECT_FALSE(results[0].is_finished);
            EXPECT_EQ(sampler.phase(), sampling::ReasoningPhase::Forcing);
            EXPECT_EQ(sampler.next_forced_token(), std::optional<int32_t>(900));
            EXPECT_EQ(glob.live_blocks(), pre_glob);

            ASSERT_EQ(sched.cancel(13ULL), WARP_OK);
            EXPECT_EQ(swa.live_blocks(), 0U);
            EXPECT_EQ(glob.live_blocks(), 0U);
        }

        // (e) thinking_loop_tokens cut (Thought -> Forcing) on repeating pattern.
        {
            sampling::ReasoningConfig rcfg{};
            rcfg.enable_thinking = true;
            rcfg.prompt_opens_thought = true;
            rcfg.reasoning_budget_tokens = 100;
            rcfg.thinking_loop_tokens = 4;
            sampling::PhaseSamplerHost sampler;
            start_decoding_req(14ULL, 60, 20, rcfg, 20, sampler);

            const std::array<int32_t, 6U> drafts = {70, 71, 70, 71, 72, 73};
            const std::array<std::span<const int32_t>, 1U> ps = {drafts};
            StepPlan plan{};
            ASSERT_EQ(sched.build_speculative_decode_step(ps, plan), WARP_OK);

            const std::array<int32_t, 6U> accepted = {70, 71, 70, 71, 72, 73};
            const std::array<SpecSlotCommitInput, 1U> in = {SpecSlotCommitInput{
                .slot_idx = 0U,
                .sampler = &sampler,
                .accepted_tokens = accepted,
            }};
            std::vector<SpecSlotCommitResult> results;
            ASSERT_EQ(sched.commit_slots(plan.decode, in, {}, results), WARP_OK);
            ASSERT_EQ(results.size(), 1U);
            EXPECT_EQ(results[0].actual_committed_count, 4);
            EXPECT_EQ(results[0].kv_len_after, 64);
            EXPECT_TRUE(results[0].truncated_by_stop_or_reasoning);
            EXPECT_TRUE(sampler.controller().loop_detected());
            EXPECT_EQ(sampler.phase(), sampling::ReasoningPhase::Forcing);
            EXPECT_EQ(sampler.next_forced_token(), std::optional<int32_t>(900));

            ASSERT_EQ(sched.cancel(14ULL), WARP_OK);
            EXPECT_EQ(swa.live_blocks(), 0U);
            EXPECT_EQ(glob.live_blocks(), 0U);
        }

        // (f) Answer Now triggered mid-speculation cuts immediately after token 0 and rolls back.
        {
            sampling::ReasoningConfig rcfg{};
            rcfg.enable_thinking = true;
            rcfg.prompt_opens_thought = true;
            rcfg.reasoning_budget_tokens = 100;
            sampling::PhaseSamplerHost sampler;
            start_decoding_req(15ULL, 63, 20, rcfg, 20, sampler);

            const size_t pre_glob = glob.live_blocks();
            const std::array<int32_t, 4U> drafts = {50, 51, 52, 53};
            const std::array<std::span<const int32_t>, 1U> ps = {drafts};
            StepPlan plan{};
            ASSERT_EQ(sched.build_speculative_decode_step(ps, plan), WARP_OK);

            // Answer Now arrives before commit_slots.
            sampler.request_answer_now();
            ASSERT_EQ(sampler.phase(), sampling::ReasoningPhase::Forcing);

            const std::array<int32_t, 5U> accepted = {50, 51, 52, 53, 54};
            const std::array<SpecSlotCommitInput, 1U> in = {SpecSlotCommitInput{
                .slot_idx = 0U,
                .sampler = &sampler,
                .accepted_tokens = accepted,
            }};
            std::vector<SpecSlotCommitResult> results;
            ASSERT_EQ(sched.commit_slots(plan.decode, in, {}, results), WARP_OK);
            ASSERT_EQ(results.size(), 1U);
            EXPECT_EQ(results[0].actual_committed_count, 1);
            EXPECT_EQ(results[0].kv_len_after, 64);
            EXPECT_EQ(results[0].rolled_back_kv_tokens, 4);
            EXPECT_TRUE(results[0].truncated_by_stop_or_reasoning);
            EXPECT_EQ(sampler.next_forced_token(), std::optional<int32_t>(900));
            EXPECT_EQ(glob.live_blocks(), pre_glob);

            ASSERT_EQ(sched.cancel(15ULL), WARP_OK);
            EXPECT_EQ(swa.live_blocks(), 0U);
            EXPECT_EQ(glob.live_blocks(), 0U);
        }
    }
    driver.expect_zero_leaks();
}

TEST(SchedulerCoreTest, SpeculativeBatchCap16MidStepCancelAndRedControls) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x2FU)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 64ULL);
        ASSERT_NE(res, nullptr);
        KvArena swa = make_arena_or_fail(*res, quiescer, 32U);
        KvArena glob = make_arena_or_fail(*res, quiescer, 8U);

        PrefixCacheConfig pc_cfg{};
        pc_cfg.swa_layers = 1;
        pc_cfg.global_layers = 1;
        pc_cfg.swa_window_size = 1024;
        pc_cfg.swa_block_tokens = 8;
        pc_cfg.global_block_tokens = 64;
        pc_cfg.swa_ring_capacity_tokens = 1600;
        pc_cfg.enabled = false;
        PrefixCache cache(pc_cfg, &swa, &glob);

        SchedulerConfig sc_cfg{};
        sc_cfg.max_batch = 4;
        sc_cfg.max_context_tokens = 4096;
        sc_cfg.max_chunk_tokens = 256;
        sc_cfg.enable_prefix_cache = false;
        sc_cfg.enable_cuda_graphs = true;

        CudaGraphsPoolBudget graphs_budget(8ULL * kEstimatedBytesPerGraph);
        SchedulerCore sched(sc_cfg, cache, graphs_budget);

        // Submit 4 active slots (each proposing 7 drafts -> naive total 32 rows > 16 cap!).
        StepPlan plan{};
        for (uint64_t id = 1ULL; id <= 4ULL; ++id) {
            ASSERT_EQ(sched.submit(make_request(id, 63, 20, static_cast<int32_t>(id * 100ULL))),
                      WARP_OK);
        }
        for (int i = 0; i < 4; ++i) {
            ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
            ASSERT_EQ(plan.kind, StepKind::PrefillChunk);
            ASSERT_EQ(sched.complete_prefill_chunk(plan.prefill, 100 + i, false), WARP_OK);
        }

        const size_t pre_swa = swa.live_blocks();
        const size_t pre_glob = glob.live_blocks();
        const std::array<int32_t, 7U> d7 = {10, 11, 12, 13, 14, 15, 16};
        const std::array<std::span<const int32_t>, 4U> all_d7 = {d7, d7, d7, d7};

        ASSERT_EQ(sched.build_speculative_decode_step(all_d7, plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::DecodeBatch);
        EXPECT_EQ(plan.decode.live_rows, kMaxSpecBatchRows);
        EXPECT_EQ(plan.decode.graph_bucket_rows, kMaxSpecBatchRows);
        ASSERT_EQ(plan.decode.slot_slices.size(), 4U);
        int sum_rows = 0;
        for (const DecodeSlotSlice& sl : plan.decode.slot_slices) {
            EXPECT_TRUE(sl.is_speculative);
            EXPECT_EQ(sl.row_count, 4);
            EXPECT_EQ(sl.spec_draft_count, 3);
            EXPECT_LE(sl.row_count, kMaxSpecVerifyRows);
            sum_rows += sl.row_count;
        }
        EXPECT_EQ(sum_rows, kMaxSpecBatchRows);

        // Red control: attempting a second decode step before committing MUST fail with BUSY.
        StepPlan dup_plan{};
        EXPECT_EQ(sched.build_speculative_decode_step(all_d7, dup_plan), WARP_ERR_BUSY);
        EXPECT_EQ(sched.plan_next_step(dup_plan), WARP_ERR_BUSY);

        // Rollback full speculative step cleanly returns arenas to exact pre-spec counts.
        sched.rollback_speculative_decode_step(plan.decode);
        EXPECT_EQ(swa.live_blocks(), pre_swa);
        EXPECT_EQ(glob.live_blocks(), pre_glob);

        // Cancel 3 slots so only slot 0 remains, then verify Compact6 rounds 5 live rows to 8.
        ASSERT_EQ(sched.cancel(2ULL), WARP_OK);
        ASSERT_EQ(sched.cancel(3ULL), WARP_OK);
        ASSERT_EQ(sched.cancel(4ULL), WARP_OK);

        const std::array<int32_t, 4U> d4 = {20, 21, 22, 23};
        const std::array<std::span<const int32_t>, 4U> slot0_d4 = {d4, {}, {}, {}};
        ASSERT_EQ(sched.build_speculative_decode_step(slot0_d4, plan), WARP_OK);
        EXPECT_EQ(plan.decode.live_rows, 5);
        EXPECT_EQ(plan.decode.graph_bucket_rows, 8);

        // Mid-speculation cancel() rolls back uncommitted speculative KV and frees slot cleanly!
        ASSERT_EQ(sched.cancel(1ULL), WARP_OK);
        EXPECT_FALSE(sched.has_active_or_waiting());
        EXPECT_EQ(swa.live_blocks(), 0U);
        EXPECT_EQ(glob.live_blocks(), 0U);

        // Test commit_slots cancel & error paths (0 accepted tokens, zero leaked blocks).
        ASSERT_EQ(sched.submit(make_request(5ULL, 63, 10, 500)), WARP_OK);
        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(sched.complete_prefill_chunk(plan.prefill, 60, false), WARP_OK);
        ASSERT_EQ(sched.build_speculative_decode_step(slot0_d4, plan), WARP_OK);
        const std::array<SpecSlotCommitInput, 1U> err_in = {SpecSlotCommitInput{
            .slot_idx = 0U,
            .grammar_mutated = true,
            .error_status = WARP_ERR_GRAMMAR,
        }};
        std::vector<StepEvent> err_events;
        std::vector<SpecSlotCommitResult> err_results;
        ASSERT_EQ(sched.commit_slots(
                      plan.decode, err_in, [&](const StepEvent& ev) { err_events.push_back(ev); },
                      err_results),
                  WARP_OK);
        ASSERT_EQ(err_results.size(), 1U);
        EXPECT_EQ(err_results[0].actual_committed_count, 0);
        EXPECT_EQ(err_results[0].finish_reason, WARP_FINISH_ERROR);
        ASSERT_EQ(err_events.size(), 1U);
        EXPECT_EQ(err_events[0].status, WARP_ERR_GRAMMAR);
        EXPECT_EQ(swa.live_blocks(), 0U);
        EXPECT_EQ(glob.live_blocks(), 0U);

        // Red control: tight SWA ring (< W + nt + B) rejects speculative step with INVALID_ARG
        // and leaks 0 blocks!
        PrefixCacheConfig tight_pc = pc_cfg;
        tight_pc.swa_ring_capacity_tokens = 1032;
        ASSERT_EQ(cache.reconfigure(tight_pc), WARP_OK);

        ASSERT_EQ(sched.submit(make_request(6ULL, 63, 10, 600)), WARP_OK);
        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(sched.complete_prefill_chunk(plan.prefill, 70, false), WARP_OK);
        const size_t tight_swa_before = swa.live_blocks();
        const size_t tight_glob_before = glob.live_blocks();
        EXPECT_EQ(sched.build_speculative_decode_step(slot0_d4, plan), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(swa.live_blocks(), tight_swa_before);
        EXPECT_EQ(glob.live_blocks(), tight_glob_before);
        ASSERT_EQ(sched.cancel(6ULL), WARP_OK);
        EXPECT_EQ(swa.live_blocks(), 0U);
        EXPECT_EQ(glob.live_blocks(), 0U);
    }
    driver.expect_zero_leaks();
}

TEST(SchedulerCoreTest, SpeculativeLookaheadKvExhaustionClampsToSingleRowInsteadOfAborting) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x30U)), WARP_OK);
    {
        // Reservoir of 4 pages: 1 trailing guard page + 1 data page (32 blocks) per arena.
        auto res = create_reservoir_or_fail(driver, 4ULL);
        ASSERT_NE(res, nullptr);
        KvArena swa = make_arena_or_fail(*res, quiescer, 1U);
        KvArena glob = make_arena_or_fail(*res, quiescer, 1U);

        PrefixCacheConfig pc_cfg{};
        pc_cfg.swa_layers = 1;
        pc_cfg.global_layers = 1;
        pc_cfg.swa_window_size = 256;
        pc_cfg.swa_block_tokens = 8;
        pc_cfg.global_block_tokens = 64;
        pc_cfg.swa_ring_capacity_tokens = 512;
        pc_cfg.enabled = false;
        PrefixCache cache(pc_cfg, &swa, &glob);

        SchedulerConfig sc_cfg{};
        sc_cfg.max_batch = 2;
        sc_cfg.max_context_tokens = 512;
        sc_cfg.max_chunk_tokens = 256;
        sc_cfg.enable_prefix_cache = false;
        sc_cfg.enable_cuda_graphs = true;

        CudaGraphsPoolBudget graphs_budget(8ULL * kEstimatedBytesPerGraph);
        SchedulerCore sched(sc_cfg, cache, graphs_budget);

        // Two requests fill all 32 SWA blocks (16 blocks each), leaving 0 free SWA blocks:
        // Req 1: 125 tokens (3 slots left in SWA block 15: pos 125, 126, 127).
        // Req 2: 127 tokens (1 slot left in SWA block 15: pos 127).
        GenerationRequest req1 = make_request(1ULL, 125, 10, 100);
        req1.reasoning.enable_thinking = false;
        GenerationRequest req2 = make_request(2ULL, 127, 10, 400);
        req2.reasoning.enable_thinking = false;
        ASSERT_EQ(sched.submit(req1), WARP_OK);
        ASSERT_EQ(sched.submit(req2), WARP_OK);

        StepPlan plan{};
        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::PrefillChunk);
        ASSERT_EQ(plan.prefill.request_id, 1ULL);
        ASSERT_EQ(sched.complete_prefill_chunk(plan.prefill, 50, false), WARP_OK);

        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::PrefillChunk);
        ASSERT_EQ(plan.prefill.request_id, 2ULL);
        ASSERT_EQ(sched.complete_prefill_chunk(plan.prefill, 60, false), WARP_OK);
        ASSERT_EQ(swa.live_blocks(), 32U);

        sampling::PhaseSamplerHost sampler1;
        sampling::PhaseSamplerHost sampler2;
        ASSERT_EQ(sampler1.init(2048, req1.sampling, make_generic_test_dialect(), req1.reasoning,
                                req1.max_new_tokens, {}),
                  WARP_OK);
        ASSERT_EQ(sampler2.init(2048, req2.sampling, make_generic_test_dialect(), req2.reasoning,
                                req2.max_new_tokens, {}),
                  WARP_OK);
        (void)sampler1.consume_gpu_result(1ULL, sampling::SamplingTokenResult{.sampled_id = 50});
        (void)sampler2.consume_gpu_result(2ULL, sampling::SamplingTokenResult{.sampled_id = 60});

        // Proposing 4 drafts (row_count = 5) crosses SWA block 16 for both slots with 0 free
        // blocks. Both must smoothly clamp to spec_draft_count = 0, row_count = 1 (fitting inside
        // existing block 15) instead of aborting with WARP_REFUSED_CAPACITY.
        const std::array<int32_t, 4U> d4 = {20, 21, 22, 23};
        const std::array<std::span<const int32_t>, 2U> both_d4 = {d4, d4};
        ASSERT_EQ(sched.build_speculative_decode_step(both_d4, plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::DecodeBatch);
        EXPECT_EQ(plan.decode.live_rows, 2);
        EXPECT_EQ(plan.decode.graph_bucket_rows, 2);
        ASSERT_EQ(plan.decode.slot_slices.size(), 2U);
        for (const DecodeSlotSlice& sl : plan.decode.slot_slices) {
            EXPECT_EQ(sl.row_count, 1);
            EXPECT_EQ(sl.spec_draft_count, 0);
            EXPECT_FALSE(sl.is_speculative);
            EXPECT_EQ(sched.slot(sl.slot_idx).spec.pending_draft_count, 0);
        }

        const std::array<int32_t, 1U> tok1 = {51};
        const std::array<int32_t, 1U> tok2 = {61};
        const std::array<SpecSlotCommitInput, 2U> commit_in = {
            SpecSlotCommitInput{.slot_idx = 0U, .sampler = &sampler1, .accepted_tokens = tok1},
            SpecSlotCommitInput{.slot_idx = 1U, .sampler = &sampler2, .accepted_tokens = tok2},
        };
        std::vector<SpecSlotCommitResult> commit_res;
        ASSERT_EQ(sched.commit_slots(plan.decode, commit_in, {}, commit_res), WARP_OK);
        ASSERT_EQ(commit_res.size(), 2U);
        EXPECT_EQ(sched.slot(0U).kv_len, 126);
        EXPECT_EQ(sched.slot(1U).kv_len, 128);

        // Next step: Req 1 (kv_len=126) still fits in block 15 on row_count=1, but Req 2
        // (kv_len=128) needs block 16 even after clamping to row_count=1 -> Req 1's speculative
        // range rolls back and ONLY Req 2 is rejected with WARP_REFUSED_CAPACITY.
        ASSERT_EQ(sched.build_speculative_decode_step(both_d4, plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::CapacityReject);
        EXPECT_EQ(plan.reject.request_id, 2ULL);
        EXPECT_EQ(plan.reject.status, WARP_REFUSED_CAPACITY);
        EXPECT_EQ(sched.active_slot_count(), 1U);
        EXPECT_FALSE(sched.slot(0U).spec.kv_snapshot.active);
        EXPECT_EQ(swa.live_blocks(), 16U);

        // With Req 2's 16 SWA blocks reclaimed, Req 1 now speculates all 4 drafts (5 rows ->
        // Compact6 bucket 8).
        const std::array<std::span<const int32_t>, 2U> slot0_d4 = {d4, {}};
        ASSERT_EQ(sched.build_speculative_decode_step(slot0_d4, plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::DecodeBatch);
        ASSERT_EQ(plan.decode.slot_slices.size(), 1U);
        EXPECT_EQ(plan.decode.slot_slices[0].row_count, 5);
        EXPECT_EQ(plan.decode.slot_slices[0].spec_draft_count, 4);
        EXPECT_TRUE(plan.decode.slot_slices[0].is_speculative);
        EXPECT_EQ(plan.decode.graph_bucket_rows, 8);

        ASSERT_EQ(sched.cancel(1ULL), WARP_OK);
        EXPECT_FALSE(sched.has_active_or_waiting());
        EXPECT_EQ(swa.live_blocks(), 0U);
        EXPECT_EQ(glob.live_blocks(), 0U);
    }
    driver.expect_zero_leaks();
}

TEST(SchedulerCoreTest, ChunkedPrefillAlignsAroundSingleMediaSpanWithoutBisection) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x31U)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 48ULL);
        ASSERT_NE(res, nullptr);
        KvArena swa = make_arena_or_fail(*res, quiescer, 24U);
        KvArena glob = make_arena_or_fail(*res, quiescer, 8U);

        PrefixCacheConfig pc_cfg{};
        pc_cfg.swa_layers = 1;
        pc_cfg.global_layers = 1;
        pc_cfg.swa_window_size = 1024;
        pc_cfg.swa_block_tokens = 8;
        pc_cfg.global_block_tokens = 64;
        pc_cfg.swa_ring_capacity_tokens = 1600;
        pc_cfg.enabled = true;
        PrefixCache cache(pc_cfg, &swa, &glob);

        SchedulerConfig sc_cfg{};
        sc_cfg.max_batch = 2;
        sc_cfg.max_context_tokens = 4096;
        sc_cfg.max_chunk_tokens = 512;
        sc_cfg.enable_prefix_cache = true;

        CudaGraphsPoolBudget graphs_budget(4ULL * kEstimatedBytesPerGraph);
        SchedulerCore sched(sc_cfg, cache, graphs_budget);

        // Red control: reject invalid media spans at admission (> max_chunk_tokens, out of bounds,
        // non-positive count, negative offset, overlapping spans).
        {
            GenerationRequest oversized = make_request(90ULL, 800, 1, 100);
            oversized.media_spans.push_back(MediaSpanDesc{
                .kind = WARP_MEDIA_IMAGE_RGB8,
                .token_offset = 10,
                .token_count = 513,
            });
            EXPECT_EQ(sched.submit(oversized), WARP_ERR_INVALID_ARG);

            GenerationRequest oob = make_request(91ULL, 500, 1, 100);
            oob.media_spans.push_back(MediaSpanDesc{
                .kind = WARP_MEDIA_IMAGE_RGB8,
                .token_offset = 400,
                .token_count = 101,
            });
            EXPECT_EQ(sched.submit(oob), WARP_ERR_INVALID_ARG);

            GenerationRequest overlap = make_request(92ULL, 800, 1, 100);
            overlap.media_spans.push_back(MediaSpanDesc{
                .kind = WARP_MEDIA_IMAGE_RGB8,
                .token_offset = 100,
                .token_count = 200,
            });
            overlap.media_spans.push_back(MediaSpanDesc{
                .kind = WARP_MEDIA_IMAGE_RGB8,
                .token_offset = 250,
                .token_count = 100,
            });
            EXPECT_EQ(sched.submit(overlap), WARP_ERR_INVALID_ARG);
        }

        // Prompt of 800 tokens with image span [400, 680) under max_chunk_tokens == 512:
        // Chunk 1 MUST shorten to [0, 400) so [400, 680) runs intact inside Chunk 2 [400, 800)!
        GenerationRequest req1 = make_request(1ULL, 800, 1, 1000);
        req1.media_spans.push_back(MediaSpanDesc{
            .kind = WARP_MEDIA_IMAGE_RGB8,
            .token_offset = 400,
            .token_count = 280,
            .content_hash_lo = 0xAA11223344556677ULL,
            .content_hash_hi = 0xBB8899AABBCCDDEEULL,
        });
        ASSERT_EQ(sched.submit(req1), WARP_OK);

        StepPlan plan{};
        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::PrefillChunk);
        EXPECT_EQ(plan.prefill.request_id, 1ULL);
        EXPECT_EQ(plan.prefill.q_offset, 0);
        EXPECT_EQ(plan.prefill.chunk_len, 400);
        EXPECT_EQ(plan.prefill.kv_len_after, 400);
        EXPECT_FALSE(plan.prefill.is_final_prompt_chunk);
        ASSERT_EQ(sched.complete_prefill_chunk(plan.prefill), WARP_OK);

        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::PrefillChunk);
        EXPECT_EQ(plan.prefill.request_id, 1ULL);
        EXPECT_EQ(plan.prefill.q_offset, 400);
        EXPECT_EQ(plan.prefill.chunk_len, 400);
        EXPECT_EQ(plan.prefill.kv_len_after, 800);
        EXPECT_TRUE(plan.prefill.is_final_prompt_chunk);
        ASSERT_EQ(sched.complete_prefill_chunk(plan.prefill, 42, true), WARP_OK);
        EXPECT_FALSE(sched.has_active_or_waiting());

        // Same prompt + SAME image hash hits PrefixCache past the image (hit == 768).
        GenerationRequest req2 = make_request(2ULL, 800, 1, 1000);
        req2.media_spans = req1.media_spans;
        ASSERT_EQ(sched.submit(req2), WARP_OK);
        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::PrefillChunk);
        EXPECT_EQ(plan.prefill.q_offset, 768);
        EXPECT_EQ(plan.prefill.chunk_len, 32);
        EXPECT_TRUE(plan.prefill.is_final_prompt_chunk);
        ASSERT_EQ(sched.complete_prefill_chunk(plan.prefill, 43, true), WARP_OK);

        // Same prompt + DIFFERENT image hash hits ONLY text prefix [0..384) before [400, 680),
        // then prefills [384, 800) in one chunk containing [400, 680) intact!
        GenerationRequest req3 = make_request(3ULL, 800, 1, 1000);
        req3.media_spans = req1.media_spans;
        req3.media_spans[0].content_hash_lo ^= 1ULL;
        ASSERT_EQ(sched.submit(req3), WARP_OK);
        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::PrefillChunk);
        EXPECT_EQ(plan.prefill.q_offset, 384);
        EXPECT_EQ(plan.prefill.chunk_len, 416);
        EXPECT_TRUE(plan.prefill.is_final_prompt_chunk);
        ASSERT_EQ(sched.complete_prefill_chunk(plan.prefill, 44, true), WARP_OK);

        // Cancellation fires on_media_consumed exactly once for both active and waiting requests.
        int consumed_active = 0;
        int consumed_waiting = 0;
        GenerationRequest r_hold = make_request(4ULL, 64, 1, 2000);
        GenerationRequest r_act = make_request(5ULL, 64, 1, 3000);
        r_act.on_media_consumed = [&]() { ++consumed_active; };
        GenerationRequest r_wait = make_request(6ULL, 64, 1, 4000);
        r_wait.on_media_consumed = [&]() { ++consumed_waiting; };
        ASSERT_EQ(sched.submit(r_hold), WARP_OK);
        ASSERT_EQ(sched.submit(r_act), WARP_OK);
        ASSERT_EQ(sched.submit(r_wait), WARP_OK);
        EXPECT_EQ(sched.waiting_count(), 1U);
        ASSERT_EQ(sched.cancel(6ULL), WARP_OK);
        EXPECT_EQ(consumed_waiting, 1);
        ASSERT_EQ(sched.cancel(5ULL), WARP_OK);
        EXPECT_EQ(consumed_active, 1);
        ASSERT_EQ(sched.cancel(4ULL), WARP_OK);

        sched.clear_cache();
        EXPECT_EQ(swa.live_blocks(), 0U);
        EXPECT_EQ(glob.live_blocks(), 0U);
    }
    driver.expect_zero_leaks();
}

TEST(SchedulerCoreTest, ChunkedPrefillPreservesMultiImageSpansAcross1024Tokens) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x32U)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 48ULL);
        ASSERT_NE(res, nullptr);
        KvArena swa = make_arena_or_fail(*res, quiescer, 24U);
        KvArena glob = make_arena_or_fail(*res, quiescer, 8U);

        PrefixCacheConfig pc_cfg{};
        pc_cfg.swa_layers = 1;
        pc_cfg.global_layers = 1;
        pc_cfg.swa_window_size = 1024;
        pc_cfg.swa_block_tokens = 8;
        pc_cfg.global_block_tokens = 64;
        pc_cfg.swa_ring_capacity_tokens = 1600;
        pc_cfg.enabled = false;
        PrefixCache cache(pc_cfg, &swa, &glob);

        SchedulerConfig sc_cfg{};
        sc_cfg.max_batch = 2;
        sc_cfg.max_context_tokens = 4096;
        sc_cfg.max_chunk_tokens = 512;
        sc_cfg.enable_prefix_cache = false;

        CudaGraphsPoolBudget graphs_budget(4ULL * kEstimatedBytesPerGraph);
        SchedulerCore sched(sc_cfg, cache, graphs_budget);

        // Multi-image prompt (1024 tokens) with 2 spans: [200, 480) and [490, 770).
        // Chunk 1: [0, 490)    -> preserves [200, 480), breaks cleanly before [490, 770).
        // Chunk 2: [490, 1002) -> preserves [490, 770).
        // Chunk 3: [1002, 1024)-> final tail.
        GenerationRequest req = make_request(1ULL, 1024, 1, 5000);
        req.media_spans = {
            MediaSpanDesc{
                .kind = WARP_MEDIA_IMAGE_RGB8,
                .token_offset = 200,
                .token_count = 280,
                .content_hash_lo = 0x1111ULL,
                .content_hash_hi = 0x2222ULL,
            },
            MediaSpanDesc{
                .kind = WARP_MEDIA_IMAGE_RGB8,
                .token_offset = 490,
                .token_count = 280,
                .content_hash_lo = 0x3333ULL,
                .content_hash_hi = 0x4444ULL,
            },
        };
        const std::vector<MediaSpanDesc> expected_spans = req.media_spans;
        ASSERT_EQ(sched.submit(req), WARP_OK);

        std::vector<std::pair<int, int>> chunks;
        StepPlan plan{};
        while (sched.has_active_or_waiting()) {
            ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
            ASSERT_EQ(plan.kind, StepKind::PrefillChunk);
            chunks.emplace_back(plan.prefill.q_offset, plan.prefill.kv_len_after);
            const bool fin = plan.prefill.is_final_prompt_chunk;
            ASSERT_EQ(sched.complete_prefill_chunk(
                          plan.prefill, fin ? std::optional<int32_t>(99) : std::nullopt, fin),
                      WARP_OK);
        }

        ASSERT_EQ(chunks.size(), 3U);
        EXPECT_EQ(chunks[0], std::make_pair(0, 490));
        EXPECT_EQ(chunks[1], std::make_pair(490, 1002));
        EXPECT_EQ(chunks[2], std::make_pair(1002, 1024));

        // Universal non-bisection invariant: every span is completely inside exactly one chunk.
        for (const MediaSpanDesc& span : expected_spans) {
            const int s = span.token_offset;
            const int e = span.token_offset + span.token_count;
            int containing_chunks = 0;
            for (const auto& [c_beg, c_end] : chunks) {
                const bool disjoint = (e <= c_beg || s >= c_end);
                const bool contained = (c_beg <= s && e <= c_end);
                EXPECT_TRUE(disjoint || contained);
                if (contained) {
                    ++containing_chunks;
                }
            }
            EXPECT_EQ(containing_chunks, 1);
        }

        EXPECT_EQ(swa.live_blocks(), 0U);
        EXPECT_EQ(glob.live_blocks(), 0U);
    }
    driver.expect_zero_leaks();
}

TEST(SchedulerCoreTest, TeardownInvokesOnMediaConsumedForAdmittedAndWaitingRequests) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x33U)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 32ULL);
        ASSERT_NE(res, nullptr);
        KvArena swa = make_arena_or_fail(*res, quiescer, 16U);
        KvArena glob = make_arena_or_fail(*res, quiescer, 8U);

        PrefixCacheConfig pc_cfg{};
        pc_cfg.swa_layers = 1;
        pc_cfg.global_layers = 1;
        pc_cfg.swa_window_size = 1024;
        pc_cfg.swa_block_tokens = 8;
        pc_cfg.global_block_tokens = 64;
        pc_cfg.swa_ring_capacity_tokens = 1600;
        pc_cfg.enabled = true;
        PrefixCache cache(pc_cfg, &swa, &glob);

        SchedulerConfig sc_cfg{};
        sc_cfg.max_batch = 2;
        sc_cfg.max_context_tokens = 4096;
        sc_cfg.max_chunk_tokens = 512;
        sc_cfg.enable_prefix_cache = true;

        CudaGraphsPoolBudget graphs_budget(4ULL * kEstimatedBytesPerGraph);

        int consumed_slot0 = 0;
        int consumed_slot1 = 0;
        int consumed_wait0 = 0;
        int consumed_wait1 = 0;
        {
            SchedulerCore sched(sc_cfg, cache, graphs_budget);

            GenerationRequest r1 = make_request(101ULL, 64, 4, 100);
            r1.on_media_consumed = [&]() { ++consumed_slot0; };
            GenerationRequest r2 = make_request(102ULL, 64, 4, 200);
            r2.on_media_consumed = [&]() { ++consumed_slot1; };
            GenerationRequest r3 = make_request(103ULL, 64, 4, 300);
            r3.on_media_consumed = [&]() { ++consumed_wait0; };
            GenerationRequest r4 = make_request(104ULL, 64, 4, 400);
            r4.on_media_consumed = [&]() { ++consumed_wait1; };

            ASSERT_EQ(sched.submit(r1), WARP_OK);
            ASSERT_EQ(sched.submit(r2), WARP_OK);
            ASSERT_EQ(sched.submit(r3), WARP_OK);
            ASSERT_EQ(sched.submit(r4), WARP_OK);

            ASSERT_EQ(sched.active_slot_count(), 2U);
            ASSERT_EQ(sched.waiting_count(), 2U);
            EXPECT_EQ(consumed_slot0, 0);
            EXPECT_EQ(consumed_slot1, 0);
            EXPECT_EQ(consumed_wait0, 0);
            EXPECT_EQ(consumed_wait1, 0);
        }

        EXPECT_EQ(consumed_slot0, 1);
        EXPECT_EQ(consumed_slot1, 1);
        EXPECT_EQ(consumed_wait0, 1);
        EXPECT_EQ(consumed_wait1, 1);
        EXPECT_EQ(swa.live_blocks(), 0U);
        EXPECT_EQ(glob.live_blocks(), 0U);
    }
    driver.expect_zero_leaks();
}

TEST(SchedulerCoreTest, CausalAudioSplitsAcrossChunksWhileVisionStaysAtomicAndBidirExcludesAudio) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x34U)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 64ULL);
        ASSERT_NE(res, nullptr);
        KvArena swa = make_arena_or_fail(*res, quiescer, 32U);
        KvArena glob = make_arena_or_fail(*res, quiescer, 16U);

        PrefixCacheConfig pc_cfg{};
        pc_cfg.swa_layers = 1;
        pc_cfg.global_layers = 1;
        pc_cfg.swa_window_size = 1024;
        pc_cfg.swa_block_tokens = 8;
        pc_cfg.global_block_tokens = 64;
        pc_cfg.swa_ring_capacity_tokens = 1600;
        pc_cfg.enabled = false;
        PrefixCache cache(pc_cfg, &swa, &glob);

        SchedulerConfig sc_cfg{};
        sc_cfg.max_batch = 2;
        sc_cfg.max_context_tokens = 4096;
        sc_cfg.max_chunk_tokens = 512;
        sc_cfg.enable_prefix_cache = false;

        CudaGraphsPoolBudget graphs_budget(4ULL * kEstimatedBytesPerGraph);
        SchedulerCore sched(sc_cfg, cache, graphs_budget);

        // Red controls: oversized vision (> 512) and OOB/overlapping audio are still rejected.
        {
            GenerationRequest bad_vis = make_request(901ULL, 1000, 1, 100);
            bad_vis.media_spans.push_back(MediaSpanDesc{
                .kind = WARP_MEDIA_IMAGE_RGB8,
                .token_offset = 10,
                .token_count = 513,
            });
            EXPECT_EQ(sched.submit(bad_vis), WARP_ERR_INVALID_ARG);

            GenerationRequest oob_aud = make_request(902ULL, 700, 1, 100);
            oob_aud.media_spans.push_back(MediaSpanDesc{
                .kind = WARP_MEDIA_AUDIO_PCM16K,
                .token_offset = 10,
                .token_count = 750,
            });
            EXPECT_EQ(sched.submit(oob_aud), WARP_ERR_INVALID_ARG);

            GenerationRequest overlap_aud = make_request(903ULL, 1200, 1, 100);
            overlap_aud.media_spans.push_back(MediaSpanDesc{
                .kind = WARP_MEDIA_AUDIO_PCM16K,
                .token_offset = 100,
                .token_count = 750,
            });
            overlap_aud.media_spans.push_back(MediaSpanDesc{
                .kind = WARP_MEDIA_IMAGE_RGB8,
                .token_offset = 800,
                .token_count = 280,
            });
            EXPECT_EQ(sched.submit(overlap_aud), WARP_ERR_INVALID_ARG);
        }

        // Case 1: Standalone 750-token causal audio span [0, 750) splits cleanly across two
        // 512-token chunks (512 + 238) and NEVER emits bidirectional mask spans!
        {
            GenerationRequest audio_req = make_request(1ULL, 750, 1, 1000);
            audio_req.media_spans.push_back(MediaSpanDesc{
                .kind = WARP_MEDIA_AUDIO_PCM16K,
                .token_offset = 0,
                .token_count = 750,
                .dim0 = 480000U,
                .dim1 = 1U,
                .dim2 = 4U,
                .content_hash_lo = 0xAA01ULL,
                .content_hash_hi = 0xBB02ULL,
            });
            const std::vector<MediaSpanDesc> spans = audio_req.media_spans;
            ASSERT_EQ(sched.submit(audio_req), WARP_OK);

            StepPlan plan{};
            ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
            ASSERT_EQ(plan.kind, StepKind::PrefillChunk);
            EXPECT_EQ(plan.prefill.q_offset, 0);
            EXPECT_EQ(plan.prefill.chunk_len, 512);
            EXPECT_FALSE(plan.prefill.is_final_prompt_chunk);
            EXPECT_TRUE(collect_chunk_bidir_spans(spans, 0, 512).empty());
            ASSERT_EQ(sched.complete_prefill_chunk(plan.prefill), WARP_OK);

            ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
            ASSERT_EQ(plan.kind, StepKind::PrefillChunk);
            EXPECT_EQ(plan.prefill.q_offset, 512);
            EXPECT_EQ(plan.prefill.chunk_len, 238);
            EXPECT_TRUE(plan.prefill.is_final_prompt_chunk);
            EXPECT_TRUE(collect_chunk_bidir_spans(spans, 512, 750).empty());
            ASSERT_EQ(sched.complete_prefill_chunk(plan.prefill, 42, true), WARP_OK);
            EXPECT_FALSE(sched.has_active_or_waiting());

            const std::vector<ForcedScoreChunkPlan> score_chunks =
                plan_media_aligned_score_chunks(0, 750, 512, 64, spans);
            ASSERT_EQ(score_chunks.size(), 2U);
            EXPECT_EQ(score_chunks[0].q_offset, 0);
            EXPECT_EQ(score_chunks[0].chunk_len, 512);
            EXPECT_EQ(score_chunks[1].q_offset, 512);
            EXPECT_EQ(score_chunks[1].chunk_len, 238);
        }

        // Case 2: Interleaved trimodal image (280) + audio (750) + image (280):
        //   img1  = [10, 290)    (atomic bidir)
        //   audio = [300, 1050)  (causal, splits cleanly across 512 boundary)
        //   img2  = [1060, 1340) (atomic bidir, straddles 1536 if unaligned -> stays intact!)
        //   Plus variant where img2 = [900, 1180) after audio [300, 890) forces chunk 2 to break
        //   cleanly at 900 before img2 while splitting audio across [0, 512) and [512, 900)!
        {
            GenerationRequest tri_req = make_request(2ULL, 1400, 1, 2000);
            tri_req.media_spans = {
                MediaSpanDesc{
                    .kind = WARP_MEDIA_IMAGE_RGB8,
                    .token_offset = 10,
                    .token_count = 280,
                    .content_hash_lo = 0x1111ULL,
                    .content_hash_hi = 0x2222ULL,
                },
                MediaSpanDesc{
                    .kind = WARP_MEDIA_AUDIO_PCM16K,
                    .token_offset = 300,
                    .token_count = 750,
                    .content_hash_lo = 0x3333ULL,
                    .content_hash_hi = 0x4444ULL,
                },
                MediaSpanDesc{
                    .kind = WARP_MEDIA_IMAGE_RGB8,
                    .token_offset = 1060,
                    .token_count = 280,
                    .content_hash_lo = 0x5555ULL,
                    .content_hash_hi = 0x6666ULL,
                },
            };
            const std::vector<MediaSpanDesc> spans = tri_req.media_spans;
            ASSERT_EQ(sched.submit(tri_req), WARP_OK);

            std::vector<std::pair<int, int>> chunks;
            StepPlan plan{};
            while (sched.has_active_or_waiting()) {
                ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
                ASSERT_EQ(plan.kind, StepKind::PrefillChunk);
                chunks.emplace_back(plan.prefill.q_offset, plan.prefill.kv_len_after);
                const bool fin = plan.prefill.is_final_prompt_chunk;
                ASSERT_EQ(sched.complete_prefill_chunk(
                              plan.prefill, fin ? std::optional<int32_t>(77) : std::nullopt, fin),
                          WARP_OK);
            }
            ASSERT_EQ(chunks.size(), 3U);
            EXPECT_EQ(chunks[0], std::make_pair(0, 512));
            EXPECT_EQ(chunks[1], std::make_pair(512, 1024));
            EXPECT_EQ(chunks[2], std::make_pair(1024, 1400));

            // Critical bidir mask filter check: ONLY image spans appear; audio NEVER appears!
            const auto b0 = collect_chunk_bidir_spans(spans, 0, 512);
            ASSERT_EQ(b0.size(), 1U);
            EXPECT_EQ(b0[0].start, 10);
            EXPECT_EQ(b0[0].end, 290);

            const auto b1 = collect_chunk_bidir_spans(spans, 512, 1024);
            EXPECT_TRUE(b1.empty());

            const auto b2 = collect_chunk_bidir_spans(spans, 1024, 1400);
            ASSERT_EQ(b2.size(), 1U);
            EXPECT_EQ(b2[0].start, 1060);
            EXPECT_EQ(b2[0].end, 1340);

            // Forced-score chunking matches prefill chunking identically.
            const std::vector<ForcedScoreChunkPlan> score_chunks =
                plan_media_aligned_score_chunks(0, 1400, 512, 64, spans);
            ASSERT_EQ(score_chunks.size(), 3U);
            EXPECT_EQ(score_chunks[0].q_offset, 0);
            EXPECT_EQ(score_chunks[0].chunk_len, 512);
            EXPECT_EQ(score_chunks[1].q_offset, 512);
            EXPECT_EQ(score_chunks[1].chunk_len, 512);
            EXPECT_EQ(score_chunks[2].q_offset, 1024);
            EXPECT_EQ(score_chunks[2].chunk_len, 376);
        }

        // Case 3: Audio [100, 850) (750 tok) + straddling Image [860, 1140) (280 tok):
        // Chunk 1: [0, 512)   (splits audio)
        // Chunk 2: [512, 860) (finishes audio, breaks cleanly before img2 at 860!)
        // Chunk 3: [860, 1200) (keeps img2 [860, 1140) completely atomic!)
        {
            GenerationRequest straddle_req = make_request(3ULL, 1200, 1, 3000);
            straddle_req.media_spans = {
                MediaSpanDesc{
                    .kind = WARP_MEDIA_AUDIO_PCM16K,
                    .token_offset = 100,
                    .token_count = 750,
                    .content_hash_lo = 0xAAAAULL,
                    .content_hash_hi = 0xBBBBULL,
                },
                MediaSpanDesc{
                    .kind = WARP_MEDIA_IMAGE_RGB8,
                    .token_offset = 860,
                    .token_count = 280,
                    .content_hash_lo = 0xCCCCULL,
                    .content_hash_hi = 0xDDDDULL,
                },
            };
            const std::vector<MediaSpanDesc> spans = straddle_req.media_spans;
            ASSERT_EQ(sched.submit(straddle_req), WARP_OK);

            std::vector<std::pair<int, int>> chunks;
            StepPlan plan{};
            while (sched.has_active_or_waiting()) {
                ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
                ASSERT_EQ(plan.kind, StepKind::PrefillChunk);
                chunks.emplace_back(plan.prefill.q_offset, plan.prefill.kv_len_after);
                const bool fin = plan.prefill.is_final_prompt_chunk;
                ASSERT_EQ(sched.complete_prefill_chunk(
                              plan.prefill, fin ? std::optional<int32_t>(88) : std::nullopt, fin),
                          WARP_OK);
            }
            ASSERT_EQ(chunks.size(), 3U);
            EXPECT_EQ(chunks[0], std::make_pair(0, 512));
            EXPECT_EQ(chunks[1], std::make_pair(512, 860));
            EXPECT_EQ(chunks[2], std::make_pair(860, 1200));

            EXPECT_TRUE(collect_chunk_bidir_spans(spans, 0, 512).empty());
            EXPECT_TRUE(collect_chunk_bidir_spans(spans, 512, 860).empty());
            const auto b_last = collect_chunk_bidir_spans(spans, 860, 1200);
            ASSERT_EQ(b_last.size(), 1U);
            EXPECT_EQ(b_last[0].start, 860);
            EXPECT_EQ(b_last[0].end, 1140);
        }

        EXPECT_EQ(swa.live_blocks(), 0U);
        EXPECT_EQ(glob.live_blocks(), 0U);
    }
    driver.expect_zero_leaks();
}

TEST(SchedulerCoreTest, ZeroSwaNullableArenaLifecycleAndMetrics) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x35U)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 32ULL);
        ASSERT_NE(res, nullptr);
        KvArena glob = make_arena_or_fail(*res, quiescer, 8U);

        PrefixCacheConfig pc_cfg{};
        pc_cfg.swa_layers = 0;
        pc_cfg.global_layers = 2;
        pc_cfg.swa_window_size = 0;
        pc_cfg.swa_block_tokens = 0;
        pc_cfg.global_block_tokens = 56;
        pc_cfg.swa_ring_capacity_tokens = 0;
        pc_cfg.enabled = true;
        PrefixCache cache(pc_cfg, nullptr, &glob);

        SchedulerConfig sc_cfg{};
        sc_cfg.max_batch = 2;
        sc_cfg.max_context_tokens = 2048;
        sc_cfg.max_chunk_tokens = 128;
        sc_cfg.enable_prefix_cache = true;
        sc_cfg.enable_cuda_graphs = false;

        CudaGraphsPoolBudget graphs_budget(4ULL * kEstimatedBytesPerGraph);
        SchedulerCore sched(sc_cfg, cache, graphs_budget);

        const auto [swa_avail, glob_avail] = sched.available_kv_blocks();
        EXPECT_EQ(swa_avail, 0U);
        EXPECT_GT(glob_avail, 0U);
        EXPECT_TRUE(sched.can_admit_request(120U, 4U));

        ASSERT_EQ(sched.submit(make_request(11ULL, 120, 4, 3000)), WARP_OK);

        StepPlan plan{};
        ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::PrefillChunk);
        EXPECT_EQ(plan.prefill.chunk_len, 120);
        EXPECT_TRUE(plan.prefill.is_final_prompt_chunk);

        PublishedPrefixInfo prefill_pub{};
        ASSERT_EQ(sched.complete_prefill_chunk(plan.prefill, 42, false, &prefill_pub), WARP_OK);
        EXPECT_TRUE(prefill_pub.valid);
        EXPECT_EQ(prefill_pub.published_tokens, 112);

        const EngineMetrics live_m = sched.metrics();
        EXPECT_EQ(live_m.kv_swa_live_blocks, 0ULL);
        EXPECT_GT(live_m.kv_global_live_blocks, 0ULL);

        for (int step = 0; step < 3; ++step) {
            ASSERT_EQ(sched.plan_next_step(plan), WARP_OK);
            ASSERT_EQ(plan.kind, StepKind::DecodeBatch);
            const std::array<int32_t, 1U> tok = {100 + step};
            const std::array<bool, 1U> fin = {step == 2};
            std::vector<PublishedPrefixInfo> dec_pub;
            ASSERT_EQ(sched.complete_decode_step(plan.decode, tok, fin, &dec_pub), WARP_OK);
            EXPECT_EQ(dec_pub.size(), 1U);
        }

        EXPECT_FALSE(sched.has_active_or_waiting());
        sched.clear_cache();
        const EngineMetrics clear_m = sched.metrics();
        EXPECT_EQ(clear_m.kv_swa_live_blocks, 0ULL);
        EXPECT_EQ(clear_m.kv_global_live_blocks, 0ULL);
        EXPECT_EQ(glob.live_blocks(), 0U);
    }
    driver.expect_zero_leaks();
}

TEST(SchedulerCoreTest, CausalVision16384TokenImageChunkingAcross512Boundary) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x36U)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 32ULL);
        ASSERT_NE(res, nullptr);
        KvArena glob = make_arena_or_fail(*res, quiescer, 16U);

        PrefixCacheConfig causal_pc{};
        causal_pc.swa_layers = 0;
        causal_pc.global_layers = 1;
        causal_pc.global_block_tokens = 64;
        causal_pc.enabled = false;
        causal_pc.vision_is_causal = true;
        PrefixCache causal_cache(causal_pc, nullptr, &glob);

        SchedulerConfig sc_cfg{};
        sc_cfg.max_batch = 1;
        sc_cfg.max_context_tokens = 32768;
        sc_cfg.max_chunk_tokens = 512;
        sc_cfg.enable_prefix_cache = false;
        sc_cfg.enable_cuda_graphs = false;

        CudaGraphsPoolBudget graphs_budget(4ULL * kEstimatedBytesPerGraph);
        SchedulerCore causal_sched(sc_cfg, causal_cache, graphs_budget);

        // 16,500-token prompt containing a 16,384-token (4096x4096) causal image span [16, 16400).
        GenerationRequest big_img_req = make_request(21ULL, 16500, 1, 5000);
        big_img_req.media_spans.push_back(MediaSpanDesc{
            .kind = WARP_MEDIA_IMAGE_RGB8,
            .token_offset = 16,
            .token_count = 16384,
            .dim0 = 4096U,
            .dim1 = 4096U,
            .dim2 = 3U,
            .content_hash_lo = 0xCAFEBABE12345678ULL,
            .content_hash_hi = 0xDEADBEEF87654321ULL,
        });
        const std::vector<MediaSpanDesc> spans = big_img_req.media_spans;
        ASSERT_EQ(causal_sched.submit(big_img_req), WARP_OK);

        std::vector<std::pair<int, int>> chunks;
        StepPlan plan{};
        while (causal_sched.has_active_or_waiting()) {
            ASSERT_EQ(causal_sched.plan_next_step(plan), WARP_OK);
            ASSERT_EQ(plan.kind, StepKind::PrefillChunk);
            chunks.emplace_back(plan.prefill.q_offset, plan.prefill.chunk_len);
            EXPECT_TRUE(collect_chunk_bidir_spans(spans, plan.prefill.q_offset,
                                                  plan.prefill.kv_len_after,
                                                  /*vision_is_causal=*/true)
                            .empty());
            const bool fin = plan.prefill.is_final_prompt_chunk;
            ASSERT_EQ(causal_sched.complete_prefill_chunk(
                          plan.prefill, fin ? std::optional<int32_t>(99) : std::nullopt, fin),
                      WARP_OK);
        }

        // 16500 = 32 * 512 + 116 -> exactly 33 chunks.
        ASSERT_EQ(chunks.size(), 33U);
        for (size_t i = 0U; i < 32U; ++i) {
            EXPECT_EQ(chunks[i].first, static_cast<int>(i * 512U));
            EXPECT_EQ(chunks[i].second, 512);
        }
        EXPECT_EQ(chunks[32].first, 16384);
        EXPECT_EQ(chunks[32].second, 116);

        const std::vector<ForcedScoreChunkPlan> score_chunks =
            plan_media_aligned_score_chunks(0, 16500, 512, 64, spans, /*vision_is_causal=*/true);
        ASSERT_EQ(score_chunks.size(), 33U);
        EXPECT_EQ(score_chunks.front().chunk_len, 512);
        EXPECT_EQ(score_chunks.back().q_offset, 16384);
        EXPECT_EQ(score_chunks.back().chunk_len, 116);

        // Red control: with vision_is_causal = false, the exact same 16,384-token image MUST be
        // rejected at submit() because bidirectional spans cannot exceed max_chunk_tokens (512).
        PrefixCacheConfig bidir_pc = causal_pc;
        bidir_pc.vision_is_causal = false;
        PrefixCache bidir_cache(bidir_pc, nullptr, &glob);
        SchedulerCore bidir_sched(sc_cfg, bidir_cache, graphs_budget);
        EXPECT_EQ(bidir_sched.submit(big_img_req), WARP_ERR_INVALID_ARG);

        EXPECT_EQ(glob.live_blocks(), 0U);
    }
    driver.expect_zero_leaks();
}

TEST(SchedulerCoreTest, RecurrentSnapshotPrefillSnapsToAlignedSuperBlockBoundary) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x37U)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 32ULL);
        ASSERT_NE(res, nullptr);
        KvArena glob = make_arena_or_fail(*res, quiescer, 16U);

        std::unordered_set<PrefixHash, PrefixHashHasher> live_snapshots;
        PrefixCacheConfig rec_pc{};
        rec_pc.swa_layers = 0;
        rec_pc.global_layers = 1;
        rec_pc.global_block_tokens = 64;
        rec_pc.enabled = true;
        rec_pc.require_recurrent_snapshot = true;
        rec_pc.snapshot_ops.has_snapshot = [&live_snapshots](PrefixHash h) noexcept {
            return live_snapshots.contains(h);
        };
        rec_pc.snapshot_ops.on_evicted = [&live_snapshots](PrefixHash h) noexcept {
            live_snapshots.erase(h);
        };
        PrefixCache rec_cache(rec_pc, nullptr, &glob);

        SchedulerConfig sc_cfg{};
        sc_cfg.max_batch = 2;
        sc_cfg.max_context_tokens = 4096;
        sc_cfg.max_chunk_tokens = 512;
        sc_cfg.enable_prefix_cache = true;
        sc_cfg.enable_cuda_graphs = false;

        CudaGraphsPoolBudget graphs_budget(4ULL * kEstimatedBytesPerGraph);
        SchedulerCore rec_sched(sc_cfg, rec_cache, graphs_budget);

        // 1. Arbitrary-length 150-token prompt (not a multiple of align=64) snaps chunk 1 to 128
        //    so live recurrent state matches pub.published_tokens == plan.kv_len_after == 128.
        ASSERT_EQ(rec_sched.submit(make_request(1ULL, 150, 1, 700)), WARP_OK);

        StepPlan plan{};
        ASSERT_EQ(rec_sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::PrefillChunk);
        EXPECT_EQ(plan.prefill.q_offset, 0);
        EXPECT_EQ(plan.prefill.chunk_len, 128);
        EXPECT_EQ(plan.prefill.kv_len_after, 128);
        EXPECT_FALSE(plan.prefill.is_final_prompt_chunk);

        PublishedPrefixInfo pub{};
        ASSERT_EQ(rec_sched.complete_prefill_chunk(plan.prefill, std::nullopt, false, &pub),
                  WARP_OK);
        ASSERT_TRUE(pub.valid);
        EXPECT_EQ(pub.published_tokens, plan.prefill.kv_len_after);
        live_snapshots.insert(pub.hash);

        ASSERT_EQ(rec_sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::PrefillChunk);
        EXPECT_EQ(plan.prefill.q_offset, 128);
        EXPECT_EQ(plan.prefill.chunk_len, 22);
        EXPECT_EQ(plan.prefill.kv_len_after, 150);
        EXPECT_TRUE(plan.prefill.is_final_prompt_chunk);
        ASSERT_EQ(rec_sched.complete_prefill_chunk(plan.prefill, 42, true, &pub), WARP_OK);

        // 2. Follow-up 170-token turn sharing the 150-token prefix hits the snapped 128 snapshot.
        ASSERT_EQ(rec_sched.submit(make_request(2ULL, 170, 1, 700)), WARP_OK);
        ASSERT_EQ(rec_sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::PrefillChunk);
        EXPECT_EQ(plan.prefill.q_offset, 128);
        EXPECT_EQ(plan.prefill.chunk_len, 42);
        EXPECT_EQ(plan.prefill.kv_len_after, 170);
        EXPECT_TRUE(plan.prefill.is_final_prompt_chunk);
        ASSERT_EQ(rec_sched.complete_prefill_chunk(plan.prefill, 43, true, &pub), WARP_OK);
        EXPECT_EQ(rec_sched.metrics().prefix_cache_hits, 1ULL);
        EXPECT_EQ(rec_sched.metrics().prefix_cache_hit_tokens, 128ULL);

        // 3. Prompt shorter than align (40 < 64) completes in 1 chunk; multi-chunk 600-token
        //    prompt splits as [0, 512), [512, 576), [576, 600).
        ASSERT_EQ(rec_sched.submit(make_request(3ULL, 40, 1, 900)), WARP_OK);
        ASSERT_EQ(rec_sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::PrefillChunk);
        EXPECT_EQ(plan.prefill.q_offset, 0);
        EXPECT_EQ(plan.prefill.chunk_len, 40);
        EXPECT_TRUE(plan.prefill.is_final_prompt_chunk);
        ASSERT_EQ(rec_sched.complete_prefill_chunk(plan.prefill, 44, true), WARP_OK);

        ASSERT_EQ(rec_sched.submit(make_request(4ULL, 600, 1, 1200)), WARP_OK);
        std::vector<std::pair<int, int>> multi_chunks;
        while (rec_sched.has_active_or_waiting()) {
            ASSERT_EQ(rec_sched.plan_next_step(plan), WARP_OK);
            ASSERT_EQ(plan.kind, StepKind::PrefillChunk);
            multi_chunks.emplace_back(plan.prefill.q_offset, plan.prefill.chunk_len);
            const bool fin = plan.prefill.is_final_prompt_chunk;
            ASSERT_EQ(rec_sched.complete_prefill_chunk(
                          plan.prefill, fin ? std::optional<int32_t>(45) : std::nullopt, fin),
                      WARP_OK);
        }
        ASSERT_EQ(multi_chunks.size(), 3U);
        EXPECT_EQ(multi_chunks[0], (std::pair<int, int>{0, 512}));
        EXPECT_EQ(multi_chunks[1], (std::pair<int, int>{512, 64}));
        EXPECT_EQ(multi_chunks[2], (std::pair<int, int>{576, 24}));

        // 4. Control: non-recurrent cache (require_recurrent_snapshot = false) does NOT split 150.
        rec_sched.clear_cache();
        PrefixCacheConfig plain_pc{};
        plain_pc.swa_layers = 0;
        plain_pc.global_layers = 1;
        plain_pc.global_block_tokens = 64;
        plain_pc.enabled = true;
        plain_pc.require_recurrent_snapshot = false;
        PrefixCache plain_cache(plain_pc, nullptr, &glob);
        SchedulerCore plain_sched(sc_cfg, plain_cache, graphs_budget);
        ASSERT_EQ(plain_sched.submit(make_request(5ULL, 150, 1, 2000)), WARP_OK);
        ASSERT_EQ(plain_sched.plan_next_step(plan), WARP_OK);
        ASSERT_EQ(plan.kind, StepKind::PrefillChunk);
        EXPECT_EQ(plan.prefill.q_offset, 0);
        EXPECT_EQ(plan.prefill.chunk_len, 150);
        EXPECT_TRUE(plan.prefill.is_final_prompt_chunk);
        ASSERT_EQ(plain_sched.complete_prefill_chunk(plan.prefill, 46, true), WARP_OK);
        plain_sched.clear_cache();

        EXPECT_EQ(glob.live_blocks(), 0U);
    }
    driver.expect_zero_leaks();
}

} // namespace
} // namespace warp::scheduler
