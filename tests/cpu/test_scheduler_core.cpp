#include "fake_vmm_driver.hpp"
#include "warp.h"
#include "warp/scheduler/scheduler_core.hpp"
#include "warp/vmm_arenas.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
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
        PrefixCache cache(pc_cfg, swa, glob);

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
        PrefixCache cache(pc_cfg, swa, glob);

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
        PrefixCache cache(pc_cfg, swa, glob);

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
        PrefixCache cache(pc_cfg, swa, glob);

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
        PrefixCache cache(pc_cfg, swa, glob);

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
        PrefixCache cache(pc_cfg, swa, glob);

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
        PrefixCache cache(pc_cfg, swa, glob);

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
        PrefixCache cache(pc_cfg, swa, glob);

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
        PrefixCache cache(pc_cfg, swa, glob);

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
        PrefixCache cache(pc_cfg, swa, glob);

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
        PrefixCache cache(pc_cfg, swa, glob);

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
        PrefixCache cache(pc_cfg, swa, glob);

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

} // namespace
} // namespace warp::scheduler
