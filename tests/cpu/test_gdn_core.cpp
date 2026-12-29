#include "fake_vmm_driver.hpp"
#include "warp/gdn/gdn.hpp"
#include "warp/gdn/gdn_state_pool.hpp"
#include "warp/gdn/gdn_types.hpp"

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <thread>
#include <utility>
#include <vector>

namespace warp::gdn {
namespace {

using vmm_test::create_reservoir_or_fail;
using vmm_test::FakeVmmDriver;
using vmm_test::make_stream;
using vmm_test::move_assign;
using vmm_test::steal;
using vmm_test::VmmOp;

TEST(GdnCoreTest, ConfigValidationAndLayerGeometry) {
    // Gate B canonical defaults: [HV, V, K] FP32 state + CompactKvRaw (57,600 B/layer/row).
    const GdnConfig cfg{};
    EXPECT_EQ(validate_gdn_config(cfg), WARP_OK);

    GdnLayerGeometry geom{};
    ASSERT_EQ(compute_gdn_layer_geometry(cfg, geom), WARP_OK);
    EXPECT_EQ(geom.key_dim, 2048);
    EXPECT_EQ(geom.value_dim, 4096);
    EXPECT_EQ(geom.conv_dim, 8192);
    EXPECT_EQ(geom.conv_history_taps, 3);
    EXPECT_EQ(geom.group_size, 2);
    EXPECT_EQ(geom.state_elems_per_layer, 524288ULL);
    EXPECT_EQ(geom.state_bytes_per_layer, 2097152ULL);
    EXPECT_EQ(geom.conv_history_elems_per_layer, 24576ULL);
    EXPECT_EQ(geom.conv_history_bytes_per_layer, 98304ULL);
    EXPECT_EQ(geom.conv_offset_in_layer_bytes, 2097152ULL);
    EXPECT_EQ(geom.conv_offset_in_layer_bytes % kGdnScratchAlignBytes, 0ULL);
    EXPECT_EQ(geom.slot_bytes_per_layer, 2195456ULL);
    EXPECT_EQ(geom.slot_bytes_per_layer % kGdnScratchAlignBytes, 0ULL);
    EXPECT_EQ(geom.commit_row_bytes_per_layer, 57600ULL);
    EXPECT_EQ(geom.commit_row_bytes_per_layer % kGdnScratchAlignBytes, 0ULL);
    EXPECT_EQ(geom.commit_row_bytes_per_layer * 30ULL, 1728000ULL);

    // Sigmoid gate preserves identical geometry.
    GdnConfig sigmoid_cfg{};
    sigmoid_cfg.gate = GdnGate::Sigmoid;
    EXPECT_EQ(validate_gdn_config(sigmoid_cfg), WARP_OK);
    GdnLayerGeometry sigmoid_geom{};
    ASSERT_EQ(compute_gdn_layer_geometry(sigmoid_cfg, sigmoid_geom), WARP_OK);
    EXPECT_EQ(sigmoid_geom.slot_bytes_per_layer, geom.slot_bytes_per_layer);
    EXPECT_EQ(sigmoid_geom.commit_row_bytes_per_layer, geom.commit_row_bytes_per_layer);

    // Non-default valid head ratio with non-256-aligned raw commit row triggers alignment pad.
    GdnConfig small_cfg{};
    small_cfg.n_k_heads = 4;
    small_cfg.n_v_heads = 4;
    GdnLayerGeometry small_geom{};
    ASSERT_EQ(compute_gdn_layer_geometry(small_cfg, small_geom), WARP_OK);
    EXPECT_EQ(small_geom.group_size, 1);
    EXPECT_EQ(small_geom.conv_dim, 1536);
    // Raw CompactKvRaw: (1536 + 512 + 512 + 8) * 4 = 10272 B -> aligned up to 256 B = 10496 B.
    EXPECT_EQ(small_geom.commit_row_bytes_per_layer, 10496ULL);
    EXPECT_EQ(small_geom.commit_row_bytes_per_layer % kGdnScratchAlignBytes, 0ULL);

    // Invalid configs must fail and zero the output struct.
    const auto expect_invalid = [](const GdnConfig& bad) {
        EXPECT_EQ(validate_gdn_config(bad), WARP_ERR_INVALID_ARG);
        GdnLayerGeometry out{.key_dim = 99, .slot_bytes_per_layer = 1234ULL};
        EXPECT_EQ(compute_gdn_layer_geometry(bad, out), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(out.key_dim, 0);
        EXPECT_EQ(out.slot_bytes_per_layer, 0ULL);
    };

    {
        GdnConfig bad = cfg;
        bad.n_k_heads = 0;
        expect_invalid(bad);
    }
    {
        GdnConfig bad = cfg;
        bad.n_v_heads = 0;
        expect_invalid(bad);
    }
    {
        GdnConfig bad = cfg;
        bad.n_k_heads = 16;
        bad.n_v_heads = 24;
        expect_invalid(bad);
    }
    {
        GdnConfig bad = cfg;
        bad.head_k_dim = 64;
        expect_invalid(bad);
    }
    {
        GdnConfig bad = cfg;
        bad.head_v_dim = 256;
        expect_invalid(bad);
    }
    {
        GdnConfig bad = cfg;
        bad.conv_kernel = 3;
        expect_invalid(bad);
    }
    for (const float bad_eps :
         {0.0F, -1.0e-6F, std::numeric_limits<float>::quiet_NaN(),
          std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()}) {
        GdnConfig bad = cfg;
        bad.eps = bad_eps;
        expect_invalid(bad);
    }
    {
        GdnConfig bad = cfg;
        bad.gate = static_cast<GdnGate>(99U);
        expect_invalid(bad);
    }
    {
        // Overflow in key_dim / conv_dim -> rejected cleanly.
        GdnConfig bad = cfg;
        bad.n_k_heads = std::numeric_limits<int>::max() / 16;
        bad.n_v_heads = bad.n_k_heads;
        expect_invalid(bad);
    }
}

TEST(GdnCoreTest, VmmPagesVramPinnedScratchAndDecodeActiveBytes) {
    const GdnConfig cfg{};

    // 24L -> 26 pages (52 MiB); 30L -> 32 pages (64 MiB).
    EXPECT_EQ(gdn_slot_vmm_pages(24, cfg), 26U);
    EXPECT_EQ(gdn_slot_vmm_pages(30, cfg), 32U);
    EXPECT_EQ(gdn_slot_vmm_pages(0, cfg), 0U);
    EXPECT_EQ(gdn_slot_vmm_pages(-1, cfg), 0U);
    EXPECT_EQ(gdn_slot_vmm_pages(24, GdnConfig{.head_k_dim = 64}), 0U);

    // Canonical CompactKvRaw commit buffer pages (57,600 B/layer/row):
    //   30L, 1 slot, 8 steps: 8  * 1,728,000 = 13,824,000 B -> 7 pages (14 MiB)
    //   30L, 4 slots, 8 steps: 32 * 1,728,000 = 55,296,000 B -> 27 pages (54 MiB)
    //   24L, 4 slots, 8 steps: 32 * 1,382,400 = 44,236,800 B -> 22 pages (44 MiB)
    EXPECT_EQ(gdn_commit_buffer_vmm_pages(30, 1, 8, cfg), 7U);
    EXPECT_EQ(gdn_commit_buffer_vmm_pages(30, 4, 8, cfg), 27U);
    EXPECT_EQ(gdn_commit_buffer_vmm_pages(24, 4, 8, cfg), 22U);
    EXPECT_EQ(gdn_commit_buffer_vmm_pages(30, 1, 0, cfg), 0U);
    EXPECT_EQ(gdn_commit_buffer_vmm_pages(30, 1, kGdnMaxSpecWindow + 1, cfg), 0U);
    EXPECT_EQ(gdn_commit_buffer_vmm_pages(0, 1, 8, cfg), 0U);
    EXPECT_EQ(gdn_commit_buffer_vmm_pages(30, 0, 8, cfg), 0U);
    EXPECT_EQ(gdn_commit_buffer_vmm_pages(30, 1, -1, cfg), 0U);

    // Total 2 MiB-aligned VRAM = ((max_slots + 1) * slot_pages + commit_pages) * 2 MiB.
    EXPECT_EQ(gdn_vram_bytes(30, 1, 8, cfg), (64ULL + 7ULL) * kVmmPageBytes);
    EXPECT_EQ(gdn_vram_bytes(30, 1, 0, cfg), 64ULL * kVmmPageBytes);
    EXPECT_EQ(gdn_vram_bytes(30, 4, 8, cfg), ((5ULL * 32ULL) + 27ULL) * kVmmPageBytes);
    EXPECT_EQ(gdn_vram_bytes(24, 4, 8, cfg), ((5ULL * 26ULL) + 22ULL) * kVmmPageBytes);
    EXPECT_EQ(gdn_vram_bytes(30, 1, 8, cfg) % kVmmPageBytes, 0ULL);

    // Invalid args and overflow guards on gdn_vram_bytes.
    EXPECT_EQ(gdn_vram_bytes(0, 1, 8, cfg), 0ULL);
    EXPECT_EQ(gdn_vram_bytes(30, 0, 8, cfg), 0ULL);
    EXPECT_EQ(gdn_vram_bytes(30, 1, -1, cfg), 0ULL);
    EXPECT_EQ(gdn_vram_bytes(30, 1, kGdnMaxSpecWindow + 1, cfg), 0ULL);
    EXPECT_EQ(
        gdn_vram_bytes(std::numeric_limits<int>::max(), std::numeric_limits<int>::max(), 8, cfg),
        0ULL);

    // Pinned host snapshot bytes (exact 256 B-aligned).
    EXPECT_EQ(gdn_snapshot_pinned_bytes(24, 1, cfg), 52690944ULL);
    EXPECT_EQ(gdn_snapshot_pinned_bytes(30, 1, cfg), 65863680ULL);
    EXPECT_EQ(gdn_snapshot_pinned_bytes(30, 4, cfg), 4ULL * 65863680ULL);
    EXPECT_EQ(gdn_snapshot_pinned_bytes(30, 1, cfg) % kGdnScratchAlignBytes, 0ULL);
    EXPECT_EQ(gdn_snapshot_pinned_bytes(0, 1, cfg), 0ULL);
    EXPECT_EQ(gdn_snapshot_pinned_bytes(30, 0, cfg), 0ULL);
    EXPECT_EQ(gdn_snapshot_pinned_bytes(std::numeric_limits<int>::max(),
                                        std::numeric_limits<int>::max(), cfg),
              0ULL);

    // CK=16 chunked prefill scratch bytes must fit cleanly inside 224 MiB VA_Scratch up to 32K,
    // including double-buffered carry_state[0..1] (2 * state_bytes_per_layer) above kGdnMacroChunks.
    GdnLayerGeometry geom{};
    ASSERT_EQ(compute_gdn_layer_geometry(cfg, geom), WARP_OK);
    for (const int tokens : {16, 64, 512, 2048, 4096, 32768}) {
        const size_t base_scratch = gdn_prefill_scratch_bytes(cfg, tokens, 1, false);
        const size_t trans_scratch = gdn_prefill_scratch_bytes(cfg, tokens, 1, true);
        EXPECT_GT(base_scratch, 0U) << "tokens=" << tokens;
        EXPECT_EQ(base_scratch % kGdnScratchAlignBytes, 0U);
        EXPECT_EQ(trans_scratch - base_scratch, geom.slot_bytes_per_layer);
        EXPECT_LT(trans_scratch, kVaScratchBytes) << "tokens=" << tokens;
    }
    const size_t at_macro_cap =
        gdn_prefill_scratch_bytes(cfg, kGdnMacroChunks * kGdnChunkSize, 1, false);
    const size_t over_macro_cap =
        gdn_prefill_scratch_bytes(cfg, (kGdnMacroChunks + 1) * kGdnChunkSize, 1, false);
    EXPECT_EQ(over_macro_cap - at_macro_cap,
              (2ULL * geom.state_bytes_per_layer) + kGdnScratchAlignBytes);

    const size_t scratch_32k_256seq = gdn_prefill_scratch_bytes(cfg, 32768, 256, true);
    EXPECT_GT(scratch_32k_256seq, gdn_prefill_scratch_bytes(cfg, 32768, 1, true));
    EXPECT_LT(scratch_32k_256seq, kVaScratchBytes);
    // Larger num_seqs accounts for per-sequence metadata while capping macro-chunk packets.
    EXPECT_GT(gdn_prefill_scratch_bytes(cfg, 10, 100, false),
              gdn_prefill_scratch_bytes(cfg, 10, 10, false));
    EXPECT_EQ(gdn_prefill_scratch_bytes(cfg, 0, 1, false), 0U);
    EXPECT_EQ(gdn_prefill_scratch_bytes(cfg, 64, 0, false), 0U);
    EXPECT_EQ(gdn_prefill_scratch_bytes(GdnConfig{.conv_kernel = 2}, 64, 1, false), 0U);

    // Decode active bytes per layer:
    //   per-slot: 2 * 2,097,152 (state) + 2 * 98,304 (conv) +
    //             (8192 + 2*4096 + 2*32) * 2 (BF16 qkv, z, y, a, b) = 4,423,808 B
    //   shared:   (32 + 32) * 4 (FP32 a_log, dt_bias) +
    //             (8192*4 + 128) * 2 (BF16 conv_w, norm_w) = 66,048 B
    constexpr uint64_t kPerSlot = 4423808ULL;
    constexpr uint64_t kShared = 66048ULL;
    EXPECT_EQ(gdn_decode_active_bytes(cfg, 1), kPerSlot + kShared);
    EXPECT_EQ(gdn_decode_active_bytes(cfg, 4), (4ULL * kPerSlot) + kShared);
    EXPECT_EQ(gdn_decode_active_bytes(cfg, 0), 0ULL);
    EXPECT_EQ(gdn_decode_active_bytes(cfg, -2), 0ULL);
    EXPECT_EQ(gdn_decode_active_bytes(GdnConfig{.head_v_dim = 64}, 1), 0ULL);
}

TEST(GdnCoreTest, ValidationHelpersPositiveAndNegative) {
    // cu_seqlens validation.
    EXPECT_EQ(validate_gdn_cu_seqlens(std::array<int32_t, 2>{0, 16}, 16), WARP_OK);
    EXPECT_EQ(validate_gdn_cu_seqlens(std::array<int32_t, 4>{0, 5, 5, 12}, 12), WARP_OK);
    EXPECT_EQ(validate_gdn_cu_seqlens(std::array<int32_t, 2>{0, 16}, 0), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(validate_gdn_cu_seqlens(std::array<int32_t, 1>{0}, 0), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(validate_gdn_cu_seqlens(std::span<const int32_t>{}, 4), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(validate_gdn_cu_seqlens(std::array<int32_t, 2>{1, 16}, 16), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(validate_gdn_cu_seqlens(std::array<int32_t, 3>{0, 8, 7}, 7), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(validate_gdn_cu_seqlens(std::array<int32_t, 3>{0, 8, 15}, 16), WARP_ERR_INVALID_ARG);

    // isolated prev_idx [conv_taps=3, total_tokens=8]:
    //   context tokens [0..3], question0 [4..5] forked from context tail (3, 2, 1),
    //   question1 [6..7] forked from context tail (3, 2, 1).
    const std::array<int32_t, 24> valid_prev = {
        // tap 0 (t - 1)
        -1,
        0,
        1,
        2,
        3,
        4,
        3,
        6,
        // tap 1 (t - 2)
        -1,
        -1,
        0,
        1,
        2,
        3,
        2,
        3,
        // tap 2 (t - 3)
        -1,
        -1,
        -1,
        0,
        1,
        2,
        1,
        2,
    };
    EXPECT_EQ(validate_gdn_isolated_prev_idx(valid_prev, 8, 3), WARP_OK);

    // Non-causal self-reference (v == t) rejected.
    {
        auto bad = valid_prev;
        bad[4] = 4;
        EXPECT_EQ(validate_gdn_isolated_prev_idx(bad, 8, 3), WARP_ERR_INVALID_ARG);
    }
    // Non-causal future reference (v > t) rejected.
    {
        auto bad = valid_prev;
        bad[8 + 2] = 5;
        EXPECT_EQ(validate_gdn_isolated_prev_idx(bad, 8, 3), WARP_ERR_INVALID_ARG);
    }
    // Invalid negative value (< -1) rejected.
    {
        auto bad = valid_prev;
        bad[0] = -2;
        EXPECT_EQ(validate_gdn_isolated_prev_idx(bad, 8, 3), WARP_ERR_INVALID_ARG);
    }
    // Non-(-1) entry at token 0 rejected.
    {
        auto bad = valid_prev;
        bad[0] = 0;
        EXPECT_EQ(validate_gdn_isolated_prev_idx(bad, 8, 3), WARP_ERR_INVALID_ARG);
    }
    // Wrong size or invalid dims rejected.
    EXPECT_EQ(validate_gdn_isolated_prev_idx(valid_prev, 7, 3), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(validate_gdn_isolated_prev_idx(valid_prev, 0, 3), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(validate_gdn_isolated_prev_idx(valid_prev, 8, 0), WARP_ERR_INVALID_ARG);

    // accept_counts validation.
    EXPECT_EQ(validate_gdn_accept_counts(std::array<int32_t, 4>{0, 1, 5, 8}, 8), WARP_OK);
    EXPECT_EQ(validate_gdn_accept_counts(std::array<int32_t, 1>{0}, 0), WARP_OK);
    EXPECT_EQ(validate_gdn_accept_counts(std::span<const int32_t>{}, 8), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(validate_gdn_accept_counts(std::array<int32_t, 2>{0, -1}, 8), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(validate_gdn_accept_counts(std::array<int32_t, 2>{0, 9}, 8), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(validate_gdn_accept_counts(std::array<int32_t, 1>{0}, -1), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(validate_gdn_accept_counts(std::array<int32_t, 1>{0}, kGdnMaxSpecWindow + 1),
              WARP_ERR_INVALID_ARG);
}

TEST(GdnCoreTest, StatePoolLifecycleVaLayoutAndResize) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x10U)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 256ULL);
        ASSERT_NE(res, nullptr);

        // 30L, max 4 slots, 2 initially active, K=8 CompactKvRaw.
        const GdnStatePoolConfig cfg{
            .layer_cfg = GdnConfig{},
            .n_layers = 30,
            .max_slots = 4,
            .initial_active_slots = 2,
            .max_spec_steps = 8,
        };
        auto out = GdnStatePool::create(*res, quiescer, cfg);
        ASSERT_TRUE(out.ok()) << out.error;
        GdnStatePool pool = std::move(*out.value);

        EXPECT_TRUE(pool.valid());
        EXPECT_TRUE(static_cast<bool>(pool));
        EXPECT_FALSE(pool.is_poisoned());
        EXPECT_EQ(pool.poison_status(), WARP_OK);
        const GdnStatePoolMetrics initial_metrics = pool.metrics();
        EXPECT_EQ(initial_metrics.n_layers, 30);
        EXPECT_EQ(initial_metrics.max_slots, 4);
        EXPECT_EQ(initial_metrics.active_slots, 2);
        EXPECT_EQ(pool.active_slots(), 2);
        EXPECT_EQ(initial_metrics.in_use_slots, 0);
        EXPECT_EQ(initial_metrics.max_spec_steps, 8);
        EXPECT_EQ(initial_metrics.slot_pages, 32U);
        EXPECT_EQ(pool.slot_bytes(), 65863680ULL);
        EXPECT_EQ(initial_metrics.slot_bytes, 65863680ULL);
        EXPECT_EQ(initial_metrics.commit_pages, 27U);
        // Mapped = deferral (32) + 2 active slots (64) + commit (27) = 123 pages.
        EXPECT_EQ(initial_metrics.mapped_pages, 123U);
        EXPECT_EQ(initial_metrics.vram_bytes, 123ULL * kVmmPageBytes);
        EXPECT_EQ(res->in_use_pages(), 123U);

        // Exact VA & protection verification across deferral, active, inactive, commit, and guard.
        const VmmDevicePtr def_base = pool.deferral_base_va();
        EXPECT_NE(def_base, 0ULL);
        EXPECT_EQ(def_base % kVmmPageBytes, 0ULL);
        EXPECT_EQ(driver.mapping_prot(def_base), VmmAccessProt::ReadWrite);
        EXPECT_EQ(pool.slot_base_va(0), def_base + (32ULL * kVmmPageBytes));
        EXPECT_EQ(pool.slot_base_va(1), def_base + (64ULL * kVmmPageBytes));
        EXPECT_EQ(pool.slot_base_va(2), def_base + (96ULL * kVmmPageBytes));
        EXPECT_EQ(pool.slot_base_va(3), def_base + (128ULL * kVmmPageBytes));
        EXPECT_EQ(pool.slot_base_va(-1), 0ULL);
        EXPECT_EQ(pool.slot_base_va(4), 0ULL);

        EXPECT_EQ(driver.mapping_prot(pool.slot_base_va(0)), VmmAccessProt::ReadWrite);
        EXPECT_EQ(driver.mapping_prot(pool.slot_base_va(1)), VmmAccessProt::ReadWrite);
        EXPECT_EQ(driver.mapping_prot(pool.slot_base_va(2)), VmmAccessProt::Read);
        EXPECT_EQ(driver.mapping_handle(pool.slot_base_va(2)), res->zero_page_handle());
        EXPECT_EQ(driver.mapping_prot(pool.slot_base_va(3)), VmmAccessProt::Read);
        EXPECT_EQ(driver.mapping_prot(pool.commit_base_va()), VmmAccessProt::ReadWrite);
        EXPECT_EQ(pool.commit_base_va(), def_base + (160ULL * kVmmPageBytes));
        EXPECT_EQ(pool.guard_page_va(), def_base + (187ULL * kVmmPageBytes));
        EXPECT_EQ(driver.mapping_prot(pool.guard_page_va()), VmmAccessProt::Read);
        EXPECT_EQ(driver.mapping_handle(pool.guard_page_va()), res->zero_page_handle());

        // Per-layer VA offsets and bounds checks.
        const GdnLayerGeometry geom = pool.geometry();
        const auto d_s0 = pool.deferral_state_va(0);
        const auto d_c29 = pool.deferral_conv_va(29);
        ASSERT_TRUE(d_s0.ok() && d_c29.ok());
        EXPECT_EQ(*d_s0.value, def_base);
        EXPECT_EQ(*d_c29.value,
                  def_base + (29ULL * geom.slot_bytes_per_layer) + geom.conv_offset_in_layer_bytes);
        EXPECT_EQ(pool.deferral_state_va(-1).status, WARP_ERR_INVALID_ARG);
        EXPECT_EQ(pool.deferral_conv_va(30).status, WARP_ERR_INVALID_ARG);

        const auto s1_l5 = pool.slot_state_va(1, 5);
        const auto c1_l5 = pool.slot_conv_va(1, 5);
        ASSERT_TRUE(s1_l5.ok() && c1_l5.ok());
        EXPECT_EQ(*s1_l5.value, pool.slot_base_va(1) + (5ULL * geom.slot_bytes_per_layer));
        EXPECT_EQ(*c1_l5.value, *s1_l5.value + geom.conv_offset_in_layer_bytes);
        EXPECT_EQ(*s1_l5.value % kGdnScratchAlignBytes, 0ULL);
        EXPECT_EQ(*c1_l5.value % kGdnScratchAlignBytes, 0ULL);
        // Inactive slot 2 rejected until grown.
        EXPECT_EQ(pool.slot_state_va(2, 0).status, WARP_ERR_INVALID_ARG);
        EXPECT_EQ(pool.slot_conv_va(2, 0).status, WARP_ERR_INVALID_ARG);
        EXPECT_EQ(pool.slot_state_va(-1, 0).status, WARP_ERR_INVALID_ARG);
        EXPECT_EQ(pool.slot_state_va(0, 30).status, WARP_ERR_INVALID_ARG);

        // Commit row VA math ([slot_id, layer_idx, step_idx], step innermost) and bounds.
        const auto cr0 = pool.commit_row_va(0, 0, 0);
        const auto cr_step = pool.commit_row_va(1, 3, 5);
        const auto cr_step_base = pool.commit_row_va(1, 0, 5);
        const auto cr_layer1 = pool.commit_row_va(0, 0, 1);
        const auto cr_slot1 = pool.commit_row_va(1, 0, 0);
        const auto cr_last = pool.commit_row_va(3, 7, 29);
        ASSERT_TRUE(cr0.ok() && cr_step.ok() && cr_step_base.ok() && cr_layer1.ok() &&
                    cr_slot1.ok() && cr_last.ok());
        EXPECT_EQ(*cr0.value, pool.commit_base_va());
        EXPECT_EQ(*cr_step.value, *cr_step_base.value + (3ULL * geom.commit_row_bytes_per_layer));
        EXPECT_EQ(*cr_layer1.value,
                  pool.commit_base_va() + (8ULL * geom.commit_row_bytes_per_layer));
        EXPECT_EQ(*cr_slot1.value,
                  pool.commit_base_va() + (30ULL * 8ULL * geom.commit_row_bytes_per_layer));
        EXPECT_EQ(*cr_last.value,
                  pool.commit_base_va() +
                      ((((3ULL * 30ULL) + 29ULL) * 8ULL) + 7ULL) * geom.commit_row_bytes_per_layer);
        EXPECT_LT(*cr_last.value + geom.commit_row_bytes_per_layer, pool.guard_page_va());
        EXPECT_EQ(pool.commit_row_va(4, 0, 0).status, WARP_ERR_INVALID_ARG);
        EXPECT_EQ(pool.commit_row_va(0, 8, 0).status, WARP_ERR_INVALID_ARG);
        EXPECT_EQ(pool.commit_row_va(0, 0, 30).status, WARP_ERR_INVALID_ARG);

        // Acquire & release slots (lowest-index packing, capacity refusal, double-release guard).
        const auto a0 = pool.acquire_slot();
        const auto a1 = pool.acquire_slot();
        ASSERT_TRUE(a0.ok() && a1.ok());
        EXPECT_EQ(*a0.value, 0);
        EXPECT_EQ(*a1.value, 1);
        EXPECT_EQ(pool.metrics().in_use_slots, 2);
        EXPECT_EQ(pool.acquire_slot().status, WARP_REFUSED_CAPACITY);

        // No-op resize touches 0 VMM ops.
        const uint64_t maps_before = driver.map_calls();
        const uint64_t syncs_before = driver.sync_calls();
        EXPECT_EQ(pool.resize_slots(2), WARP_OK);
        EXPECT_EQ(driver.map_calls(), maps_before);
        EXPECT_EQ(driver.sync_calls(), syncs_before);

        // Grow to max_slots (4): VRAM matches authoritative gdn_vram_bytes formula.
        ASSERT_EQ(pool.resize_slots(4), WARP_OK);
        EXPECT_EQ(pool.active_slots(), 4);
        EXPECT_EQ(pool.metrics().vram_bytes, gdn_vram_bytes(30, 4, 8, cfg.layer_cfg));
        EXPECT_TRUE(pool.slot_state_va(3, 29).ok());

        const auto a2 = pool.acquire_slot();
        ASSERT_TRUE(a2.ok());
        EXPECT_EQ(*a2.value, 2);

        // Release slots 0 and 1, leaving ONLY slot 2 in use -> shrinking to 2 must refuse!
        ASSERT_EQ(pool.release_slot(0), WARP_OK);
        ASSERT_EQ(pool.release_slot(1), WARP_OK);
        EXPECT_EQ(pool.metrics().in_use_slots, 1);
        EXPECT_EQ(pool.release_slot(0), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(pool.release_slot(-1), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(pool.release_slot(4), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(pool.resize_slots(2), WARP_REFUSED_CAPACITY);
        EXPECT_EQ(pool.resize_slots(0), WARP_REFUSED_CAPACITY);
        EXPECT_EQ(pool.resize_slots(-1), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(pool.resize_slots(5), WARP_ERR_INVALID_ARG);

        // Shrinking to 3 succeeds (slot 3 is free, slot 2 remains active & in use).
        ASSERT_EQ(pool.resize_slots(3), WARP_OK);
        EXPECT_EQ(pool.active_slots(), 3);
        EXPECT_EQ(driver.mapping_prot(pool.slot_base_va(3)), VmmAccessProt::Read);
        EXPECT_EQ(pool.slot_state_va(3, 0).status, WARP_ERR_INVALID_ARG);

        // Releasing slot 2 allows shrinking all the way down to 0 active slots.
        ASSERT_EQ(pool.release_slot(2), WARP_OK);
        ASSERT_EQ(pool.resize_slots(0), WARP_OK);
        EXPECT_EQ(pool.active_slots(), 0);
        EXPECT_EQ(pool.metrics().mapped_pages, 32U + 27U);
        EXPECT_EQ(pool.acquire_slot().status, WARP_REFUSED_CAPACITY);

        // Move ctor, move assign, moved-from rejections, and explicit reset.
        GdnStatePool moved(steal(pool));
        EXPECT_FALSE(pool.valid());
        EXPECT_EQ(pool.acquire_slot().status, WARP_ERR_INVALID_ARG);
        EXPECT_EQ(pool.release_slot(0), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(pool.resize_slots(1), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(pool.slot_state_va(0, 0).status, WARP_ERR_INVALID_ARG);
        EXPECT_EQ(pool.deferral_base_va(), 0ULL);
        EXPECT_EQ(pool.guard_page_va(), 0ULL);

        GdnStatePool assigned;
        move_assign(assigned, moved);
        EXPECT_FALSE(moved.valid());
        EXPECT_TRUE(assigned.valid());
        ASSERT_EQ(assigned.resize_slots(1), WARP_OK);
        assigned.reset();
        EXPECT_FALSE(assigned.valid());
        EXPECT_EQ(res->in_use_pages(), 0U);

        // 24L pool with max_spec_steps == 0 (no commit buffer mapped).
        const GdnStatePoolConfig no_spec_cfg{
            .layer_cfg = GdnConfig{},
            .n_layers = 24,
            .max_slots = 2,
            .initial_active_slots = 2,
            .max_spec_steps = 0,
        };
        auto no_spec_out = GdnStatePool::create(*res, quiescer, no_spec_cfg);
        ASSERT_TRUE(no_spec_out.ok());
        const GdnStatePool& no_spec = *no_spec_out.value;
        const GdnStatePoolMetrics no_spec_metrics = no_spec.metrics();
        EXPECT_EQ(no_spec_metrics.slot_pages, 26U);
        EXPECT_EQ(no_spec_metrics.commit_pages, 0U);
        EXPECT_EQ(no_spec.commit_base_va(), 0ULL);
        EXPECT_EQ(no_spec_metrics.mapped_pages, 78U);
        EXPECT_EQ(no_spec_metrics.vram_bytes, gdn_vram_bytes(24, 2, 0, no_spec_cfg.layer_cfg));
        EXPECT_EQ(no_spec.commit_row_va(0, 0, 0).status, WARP_ERR_INVALID_ARG);
    }
    driver.expect_zero_leaks();
}

TEST(GdnCoreTest, StatePoolInitialActiveBoundariesAndNonEmptyMoveAssign) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x18U)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 64ULL);
        ASSERT_NE(res, nullptr);

        // (a) initial_active_slots == max_slots && max_spec_steps > 0
        //     exercises the contiguous prefix_pages == commit_start_page fast path.
        const GdnStatePoolConfig full_init_cfg{
            .layer_cfg = GdnConfig{},
            .n_layers = 2, // 3 pages/slot
            .max_slots = 2,
            .initial_active_slots = 2,
            .max_spec_steps = 4, // 1 commit page
        };
        auto full_out = GdnStatePool::create(*res, quiescer, full_init_cfg);
        ASSERT_TRUE(full_out.ok()) << full_out.error;
        GdnStatePool full_pool = std::move(*full_out.value);
        const GdnStatePoolMetrics full_metrics = full_pool.metrics();
        EXPECT_EQ(full_pool.active_slots(), 2);
        EXPECT_EQ(full_metrics.slot_pages, 3U);
        EXPECT_EQ(full_metrics.commit_pages, 1U);
        // Mapped = deferral (3) + 2 active slots (6) + commit (1) = 10 pages.
        EXPECT_EQ(full_metrics.mapped_pages, 10U);
        EXPECT_EQ(full_metrics.vram_bytes, gdn_vram_bytes(2, 2, 4, full_init_cfg.layer_cfg));
        EXPECT_EQ(driver.mapping_prot(full_pool.deferral_base_va()), VmmAccessProt::ReadWrite);
        EXPECT_EQ(driver.mapping_prot(full_pool.slot_base_va(0)), VmmAccessProt::ReadWrite);
        EXPECT_EQ(driver.mapping_prot(full_pool.slot_base_va(1)), VmmAccessProt::ReadWrite);
        EXPECT_EQ(driver.mapping_prot(full_pool.commit_base_va()), VmmAccessProt::ReadWrite);
        EXPECT_EQ(driver.mapping_prot(full_pool.guard_page_va()), VmmAccessProt::Read);
        EXPECT_EQ(res->in_use_pages(), 10U);

        // (b) initial_active_slots == 0 maps only deferral + commit buffer; slots stay Zero-Page.
        const GdnStatePoolConfig zero_init_cfg{
            .layer_cfg = GdnConfig{},
            .n_layers = 2, // 3 pages/slot
            .max_slots = 2,
            .initial_active_slots = 0,
            .max_spec_steps = 4, // 1 commit page
        };
        auto zero_out = GdnStatePool::create(*res, quiescer, zero_init_cfg);
        ASSERT_TRUE(zero_out.ok()) << zero_out.error;
        GdnStatePool zero_pool = std::move(*zero_out.value);
        EXPECT_EQ(zero_pool.active_slots(), 0);
        EXPECT_EQ(zero_pool.metrics().mapped_pages, 4U);
        EXPECT_EQ(driver.mapping_prot(zero_pool.deferral_base_va()), VmmAccessProt::ReadWrite);
        EXPECT_EQ(driver.mapping_prot(zero_pool.slot_base_va(0)), VmmAccessProt::Read);
        EXPECT_EQ(driver.mapping_handle(zero_pool.slot_base_va(0)), res->zero_page_handle());
        EXPECT_EQ(driver.mapping_prot(zero_pool.slot_base_va(1)), VmmAccessProt::Read);
        EXPECT_EQ(driver.mapping_prot(zero_pool.commit_base_va()), VmmAccessProt::ReadWrite);
        EXPECT_EQ(zero_pool.acquire_slot().status, WARP_REFUSED_CAPACITY);
        EXPECT_EQ(zero_pool.slot_state_va(0, 0).status, WARP_ERR_INVALID_ARG);
        EXPECT_EQ(res->in_use_pages(), 14U);

        // (c) Move-assign onto a non-empty GdnStatePool releases the replaced pool's pages cleanly.
        const VmmDevicePtr zero_pool_va = zero_pool.deferral_base_va();
        move_assign(full_pool, zero_pool);
        EXPECT_FALSE(zero_pool.valid());
        EXPECT_TRUE(full_pool.valid());
        EXPECT_EQ(full_pool.deferral_base_va(), zero_pool_va);
        EXPECT_EQ(full_pool.active_slots(), 0);
        EXPECT_EQ(full_pool.metrics().mapped_pages, 4U);
        EXPECT_EQ(res->in_use_pages(), 4U);

        // Growing the moved-in zero-init pool activates slot 0 cleanly.
        ASSERT_EQ(full_pool.resize_slots(1), WARP_OK);
        EXPECT_EQ(full_pool.active_slots(), 1);
        EXPECT_EQ(full_pool.metrics().mapped_pages, 7U);
        EXPECT_EQ(driver.mapping_prot(full_pool.slot_base_va(0)), VmmAccessProt::ReadWrite);
        const auto s0 = full_pool.acquire_slot();
        ASSERT_TRUE(s0.ok());
        EXPECT_EQ(*s0.value, 0);
        ASSERT_EQ(full_pool.release_slot(*s0.value), WARP_OK);

        full_pool.reset();
        EXPECT_EQ(res->in_use_pages(), 0U);
    }
    driver.expect_zero_leaks();
}

TEST(GdnCoreTest, StatePoolDeterministicVmmFaultInjection) {
    // 1. Invalid configs rejected before touching driver.
    {
        FakeVmmDriver driver;
        StreamQuiescer quiescer(driver.make_ops());
        {
            auto res = create_reservoir_or_fail(driver, 64ULL);
            ASSERT_NE(res, nullptr);
            const uint64_t reserves_before = driver.reserve_calls();

            EXPECT_EQ(GdnStatePool::create(*res, quiescer,
                                           GdnStatePoolConfig{.n_layers = 0, .max_slots = 1})
                          .status,
                      WARP_ERR_INVALID_ARG);
            EXPECT_EQ(GdnStatePool::create(*res, quiescer,
                                           GdnStatePoolConfig{.n_layers = 2, .max_slots = 0})
                          .status,
                      WARP_ERR_INVALID_ARG);
            EXPECT_EQ(
                GdnStatePool::create(
                    *res, quiescer,
                    GdnStatePoolConfig{.n_layers = 2, .max_slots = 2, .initial_active_slots = 3})
                    .status,
                WARP_ERR_INVALID_ARG);
            EXPECT_EQ(
                GdnStatePool::create(
                    *res, quiescer,
                    GdnStatePoolConfig{.n_layers = 2, .max_slots = 2, .initial_active_slots = -1})
                    .status,
                WARP_ERR_INVALID_ARG);
            EXPECT_EQ(GdnStatePool::create(
                          *res, quiescer,
                          GdnStatePoolConfig{.n_layers = 2, .max_slots = 2, .max_spec_steps = -1})
                          .status,
                      WARP_ERR_INVALID_ARG);
            EXPECT_EQ(
                GdnStatePool::create(*res, quiescer,
                                     GdnStatePoolConfig{.n_layers = 2,
                                                        .max_slots = 2,
                                                        .max_spec_steps = kGdnMaxSpecWindow + 1})
                    .status,
                WARP_ERR_INVALID_ARG);
            EXPECT_EQ(
                GdnStatePool::create(*res, quiescer,
                                     GdnStatePoolConfig{.layer_cfg = GdnConfig{.head_k_dim = 64},
                                                        .n_layers = 2,
                                                        .max_slots = 1})
                    .status,
                WARP_ERR_INVALID_ARG);
            EXPECT_EQ(driver.reserve_calls(), reserves_before);
        }
        driver.expect_zero_leaks();
    }

    // 2. Create failures (VA reserve, reservoir OOM, MemMap, StreamSync) -> 0 leaks.
    const GdnStatePoolConfig small_cfg{
        .layer_cfg = GdnConfig{},
        .n_layers = 2, // 2 * 2.09375 MiB = 4.1875 MiB -> 3 pages/slot
        .max_slots = 3,
        .initial_active_slots = 1,
        .max_spec_steps = 4, // 3*4*2*57600 = 1.318 MiB -> 1 commit page
    };
    {
        FakeVmmDriver driver;
        StreamQuiescer quiescer(driver.make_ops());
        ASSERT_EQ(quiescer.register_stream(make_stream(0x20U)), WARP_OK);
        {
            auto res = create_reservoir_or_fail(driver, 6ULL); // needs 3+3+1 = 7 pages!
            ASSERT_NE(res, nullptr);
            EXPECT_EQ(GdnStatePool::create(*res, quiescer, small_cfg).status,
                      WARP_REFUSED_CAPACITY);
            EXPECT_EQ(res->in_use_pages(), 0U);
        }
        driver.expect_zero_leaks();
    }
    for (const VmmOp op :
         {VmmOp::MemAddressReserve, VmmOp::MemSetAccess, VmmOp::StreamSynchronize}) {
        FakeVmmDriver driver;
        StreamQuiescer quiescer(driver.make_ops());
        ASSERT_EQ(quiescer.register_stream(make_stream(0x21U)), WARP_OK);
        {
            auto res = create_reservoir_or_fail(driver, 32ULL);
            ASSERT_NE(res, nullptr);
            driver.inject_fault(op, 1ULL, WARP_ERR_CUDA);
            EXPECT_EQ(GdnStatePool::create(*res, quiescer, small_cfg).status, WARP_ERR_CUDA);
            EXPECT_EQ(res->in_use_pages(), 0U);
        }
        driver.expect_zero_leaks();
    }

    // 3. Grow & shrink faults: capacity refusal, quiesce fail, mid-slot unmap rollback,
    //    double-fault lockdown, and arena poison enforcement -> 0 leaked pages!
    {
        FakeVmmDriver driver;
        StreamQuiescer quiescer(driver.make_ops());
        ASSERT_EQ(quiescer.register_stream(make_stream(0x30U)), WARP_OK);
        {
            // Reservoir cap = 12 pages: create uses 3 (deferral) + 3 (slot 0) + 1 (commit) = 7.
            // Growing to 3 slots needs +6 pages (total 13 > 12 -> WARP_REFUSED_CAPACITY).
            auto res = create_reservoir_or_fail(driver, 12ULL);
            ASSERT_NE(res, nullptr);

            auto out = GdnStatePool::create(*res, quiescer, small_cfg);
            ASSERT_TRUE(out.ok());
            GdnStatePool pool = std::move(*out.value);
            ASSERT_EQ(pool.metrics().slot_pages, 3U);
            ASSERT_EQ(pool.metrics().mapped_pages, 7U);

            EXPECT_EQ(pool.resize_slots(3), WARP_REFUSED_CAPACITY);
            EXPECT_EQ(pool.active_slots(), 1);
            EXPECT_EQ(pool.metrics().mapped_pages, 7U);

            // Raise reservoir cap and inject mid-grow MemMap fault -> clean rollback.
            res->set_max_pages(32ULL);
            driver.inject_fault(VmmOp::MemMap, 2ULL, WARP_ERR_CUDA);
            EXPECT_EQ(pool.resize_slots(3), WARP_ERR_CUDA);
            EXPECT_EQ(pool.active_slots(), 1);
            EXPECT_EQ(pool.metrics().mapped_pages, 7U);
            EXPECT_FALSE(pool.is_poisoned());

            // Retry grow succeeds.
            ASSERT_EQ(pool.resize_slots(3), WARP_OK);
            EXPECT_EQ(pool.active_slots(), 3);
            EXPECT_EQ(pool.metrics().mapped_pages, 13U);

            // Shrink fault on StreamSynchronize -> 0 pages unmapped.
            driver.inject_fault(VmmOp::StreamSynchronize, 1ULL, WARP_ERR_CUDA);
            EXPECT_EQ(pool.resize_slots(1), WARP_ERR_CUDA);
            EXPECT_EQ(pool.active_slots(), 3);
            EXPECT_EQ(pool.metrics().mapped_pages, 13U);

            // Mid-shrink MemUnmap fault on 5th page (slot 2's 3 pages unmapped cleanly;
            // slot 1's 1st tail page unmapped, 2nd fails -> slot 2 retires, slot 1 rolls back!).
            driver.inject_fault(VmmOp::MemUnmap, 5ULL, WARP_ERR_CUDA);
            EXPECT_EQ(pool.resize_slots(1), WARP_ERR_CUDA);
            EXPECT_FALSE(pool.is_poisoned());
            EXPECT_EQ(pool.active_slots(), 2);
            EXPECT_EQ(pool.metrics().mapped_pages, 10U);
            EXPECT_TRUE(pool.slot_state_va(1, 0).ok());
            EXPECT_EQ(pool.slot_state_va(2, 0).status, WARP_ERR_INVALID_ARG);

            // Retry shrink to 1 succeeds cleanly.
            ASSERT_EQ(pool.resize_slots(1), WARP_OK);
            EXPECT_EQ(pool.active_slots(), 1);
            EXPECT_EQ(pool.metrics().mapped_pages, 7U);

            // Poisoning fault during shrink (MemMap restoring Zero-Page fails) locks down pool.
            ASSERT_EQ(pool.resize_slots(2), WARP_OK);
            driver.inject_fault(VmmOp::MemMap, 1ULL, WARP_ERR_OUT_OF_MEMORY);
            EXPECT_EQ(pool.resize_slots(1), WARP_ERR_OUT_OF_MEMORY);
            EXPECT_TRUE(pool.is_poisoned());
            EXPECT_EQ(pool.poison_status(), WARP_ERR_OUT_OF_MEMORY);
            EXPECT_EQ(pool.acquire_slot().status, WARP_ERR_OUT_OF_MEMORY);
            EXPECT_EQ(pool.release_slot(0), WARP_ERR_OUT_OF_MEMORY);
            EXPECT_EQ(pool.resize_slots(2), WARP_ERR_OUT_OF_MEMORY);
            EXPECT_EQ(pool.slot_state_va(0, 0).status, WARP_ERR_OUT_OF_MEMORY);
            EXPECT_EQ(pool.deferral_state_va(0).status, WARP_ERR_OUT_OF_MEMORY);
            EXPECT_EQ(pool.commit_row_va(0, 0, 0).status, WARP_ERR_OUT_OF_MEMORY);
        }
        driver.expect_zero_leaks();
    }

    // 4. Mid-slot unmap fault + rollback map fault sets pool_fault_status_ cleanly with 0 leaks.
    {
        FakeVmmDriver driver;
        StreamQuiescer quiescer(driver.make_ops());
        {
            auto res = create_reservoir_or_fail(driver, 32ULL);
            ASSERT_NE(res, nullptr);
            auto out = GdnStatePool::create(*res, quiescer, small_cfg);
            ASSERT_TRUE(out.ok());
            GdnStatePool pool = std::move(*out.value);
            ASSERT_EQ(pool.resize_slots(2), WARP_OK);

            // Unmap page 1 of slot 1 succeeds (1 Zero-Page map call), 2nd unmap fails,
            // then rollback map_range fails on MemMap call 2 -> pool_fault_status_ = WARP_ERR_CUDA.
            driver.inject_fault(VmmOp::MemUnmap, 2ULL, WARP_ERR_CUDA);
            driver.inject_fault(VmmOp::MemMap, 2ULL, WARP_ERR_OUT_OF_MEMORY);
            EXPECT_EQ(pool.resize_slots(1), WARP_ERR_CUDA);
            EXPECT_TRUE(pool.is_poisoned());
            EXPECT_EQ(pool.poison_status(), WARP_ERR_CUDA);
            EXPECT_EQ(pool.acquire_slot().status, WARP_ERR_CUDA);
        }
        driver.expect_zero_leaks();
    }
}

TEST(GdnCoreTest, StatePoolConcurrentAcquireReleaseResizeAndQuiescerStress) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x40U)), WARP_OK);
    ASSERT_EQ(quiescer.register_stream(make_stream(0x41U)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 128ULL);
        ASSERT_NE(res, nullptr);

        const GdnStatePoolConfig cfg{
            .layer_cfg = GdnConfig{},
            .n_layers = 2,
            .max_slots = 8,
            .initial_active_slots = 4,
            .max_spec_steps = 4,
        };
        auto out = GdnStatePool::create(*res, quiescer, cfg);
        ASSERT_TRUE(out.ok());
        GdnStatePool pool = std::move(*out.value);

        std::atomic<bool> stop{false};
        std::atomic<uint64_t> successful_acquires{0ULL};
        std::atomic<uint64_t> unexpected_errors{0ULL};

        constexpr int kWorkers = 4;
        std::vector<std::thread> workers;
        workers.reserve(kWorkers);
        for (int w = 0; w < kWorkers; ++w) {
            workers.emplace_back([&]() {
                while (!stop.load(std::memory_order_acquire)) {
                    const auto slot = pool.acquire_slot();
                    if (!slot.ok()) {
                        if (slot.status != WARP_REFUSED_CAPACITY) {
                            unexpected_errors.fetch_add(1ULL, std::memory_order_relaxed);
                        }
                        continue;
                    }
                    successful_acquires.fetch_add(1ULL, std::memory_order_relaxed);
                    {
                        const StreamQuiescer::ExecutionGuard guard =
                            quiescer.acquire_execution_guard();
                        if (!guard.owns_lock() || !pool.slot_state_va(*slot.value, 0).ok() ||
                            !pool.slot_conv_va(*slot.value, 1).ok() ||
                            !pool.deferral_state_va(0).ok() ||
                            !pool.commit_row_va(*slot.value, 0, 0).ok()) {
                            unexpected_errors.fetch_add(1ULL, std::memory_order_relaxed);
                        }
                    }
                    if (pool.release_slot(*slot.value) != WARP_OK) {
                        unexpected_errors.fetch_add(1ULL, std::memory_order_relaxed);
                    }
                }
            });
        }

        // Controller thread exercises concurrent grow/shrink + introspection under live traffic.
        for (int iter = 0; iter < 60; ++iter) {
            const int target = (iter % 2 == 0) ? 8 : 2;
            const warp_status_t st = pool.resize_slots(target);
            if (st != WARP_OK && st != WARP_REFUSED_CAPACITY) {
                unexpected_errors.fetch_add(1ULL, std::memory_order_relaxed);
            }
            const GdnStatePoolMetrics snap = pool.metrics();
            if (snap.active_slots < 0 || snap.active_slots > snap.max_slots ||
                snap.in_use_slots < 0 || snap.in_use_slots > snap.active_slots) {
                unexpected_errors.fetch_add(1ULL, std::memory_order_relaxed);
            }
        }

        stop.store(true, std::memory_order_release);
        for (std::thread& t : workers) {
            t.join();
        }

        EXPECT_EQ(unexpected_errors.load(), 0ULL);
        EXPECT_GT(successful_acquires.load(), 0ULL);
        EXPECT_EQ(pool.metrics().in_use_slots, 0);
        EXPECT_FALSE(pool.is_poisoned());
    }
    driver.expect_zero_leaks();
}

TEST(GdnCoreTest, StatePoolParkUnparkResizeAndBusyGuards) {
    // Default-constructed pool rejects park/unpark cleanly.
    {
        GdnStatePool empty;
        EXPECT_FALSE(empty.is_parked());
        EXPECT_EQ(empty.park_all(), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(empty.unpark_all(), WARP_ERR_INVALID_ARG);
    }

    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x50U)), WARP_OK);
    {
        auto res = create_reservoir_or_fail(driver, 256ULL);
        ASSERT_NE(res, nullptr);

        const GdnStatePoolConfig cfg{
            .layer_cfg = GdnConfig{},
            .n_layers = 30,
            .max_slots = 4,
            .initial_active_slots = 2,
            .max_spec_steps = 8,
        };
        auto out = GdnStatePool::create(*res, quiescer, cfg);
        ASSERT_TRUE(out.ok()) << out.error;
        GdnStatePool pool = std::move(*out.value);

        EXPECT_FALSE(pool.is_parked());
        ASSERT_EQ(pool.metrics().mapped_pages, 123U);

        // Idempotent unpark_all() when already active performs 0 VMM ops.
        const uint64_t maps_before_noop = driver.map_calls();
        const uint64_t syncs_before_noop = driver.sync_calls();
        EXPECT_EQ(pool.unpark_all(), WARP_OK);
        EXPECT_EQ(driver.map_calls(), maps_before_noop);
        EXPECT_EQ(driver.sync_calls(), syncs_before_noop);

        // Checked-out slot rejects park_all() with WARP_ERR_BUSY and touches 0 pages.
        const auto s0 = pool.acquire_slot();
        ASSERT_TRUE(s0.ok());
        const uint64_t unmaps_before_busy = driver.unmap_calls();
        const uint64_t syncs_before_busy = driver.sync_calls();
        EXPECT_EQ(pool.park_all(), WARP_ERR_BUSY);
        EXPECT_FALSE(pool.is_parked());
        EXPECT_EQ(pool.metrics().mapped_pages, 123U);
        EXPECT_EQ(driver.unmap_calls(), unmaps_before_busy);
        EXPECT_EQ(driver.sync_calls(), syncs_before_busy);
        ASSERT_EQ(pool.release_slot(*s0.value), WARP_OK);

        // Park when idle -> single quiesce unmaps deferral + active slots + commit buffer -> 0 B.
        const uint64_t syncs_before_park = driver.sync_calls();
        ASSERT_EQ(pool.park_all(), WARP_OK);
        EXPECT_EQ(driver.sync_calls(), syncs_before_park + 1ULL);
        EXPECT_TRUE(pool.is_parked());
        EXPECT_TRUE(pool.valid());
        EXPECT_FALSE(pool.is_poisoned());
        EXPECT_EQ(pool.active_slots(), 2);
        EXPECT_EQ(pool.metrics().mapped_pages, 0U);
        EXPECT_EQ(pool.metrics().vram_bytes, 0ULL);
        EXPECT_EQ(res->in_use_pages(), 0U);

        EXPECT_EQ(driver.mapping_prot(pool.deferral_base_va()), VmmAccessProt::Read);
        EXPECT_EQ(driver.mapping_handle(pool.deferral_base_va()), res->zero_page_handle());
        EXPECT_EQ(driver.mapping_prot(pool.slot_base_va(0)), VmmAccessProt::Read);
        EXPECT_EQ(driver.mapping_prot(pool.slot_base_va(1)), VmmAccessProt::Read);
        EXPECT_EQ(driver.mapping_prot(pool.commit_base_va()), VmmAccessProt::Read);
        EXPECT_EQ(driver.mapping_handle(pool.commit_base_va()), res->zero_page_handle());

        // Idempotent park_all() while parked performs 0 VMM ops.
        const uint64_t unmaps_while_parked = driver.unmap_calls();
        const uint64_t syncs_while_parked = driver.sync_calls();
        EXPECT_EQ(pool.park_all(), WARP_OK);
        EXPECT_EQ(driver.unmap_calls(), unmaps_while_parked);
        EXPECT_EQ(driver.sync_calls(), syncs_while_parked);

        // All slot acquisitions, releases, and VA dereferences are rejected with WARP_ERR_BUSY.
        EXPECT_EQ(pool.acquire_slot().status, WARP_ERR_BUSY);
        EXPECT_EQ(pool.release_slot(0), WARP_ERR_BUSY);
        EXPECT_EQ(pool.slot_state_va(0, 0).status, WARP_ERR_BUSY);
        EXPECT_EQ(pool.slot_conv_va(0, 0).status, WARP_ERR_BUSY);
        EXPECT_EQ(pool.deferral_state_va(0).status, WARP_ERR_BUSY);
        EXPECT_EQ(pool.deferral_conv_va(0).status, WARP_ERR_BUSY);
        EXPECT_EQ(pool.commit_row_va(0, 0, 0).status, WARP_ERR_BUSY);

        // resize_slots() while parked validates bounds and updates metadata without mapping VRAM.
        EXPECT_EQ(pool.resize_slots(-1), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(pool.resize_slots(5), WARP_ERR_INVALID_ARG);
        const uint64_t maps_before_resize = driver.map_calls();
        const uint64_t syncs_before_resize = driver.sync_calls();
        ASSERT_EQ(pool.resize_slots(3), WARP_OK);
        EXPECT_EQ(pool.active_slots(), 3);
        EXPECT_EQ(pool.metrics().mapped_pages, 0U);
        EXPECT_EQ(pool.metrics().vram_bytes, 0ULL);
        EXPECT_EQ(res->in_use_pages(), 0U);
        ASSERT_EQ(pool.resize_slots(0), WARP_OK);
        EXPECT_EQ(pool.active_slots(), 0);
        ASSERT_EQ(pool.resize_slots(3), WARP_OK);
        EXPECT_EQ(pool.active_slots(), 3);
        EXPECT_EQ(driver.map_calls(), maps_before_resize);
        EXPECT_EQ(driver.sync_calls(), syncs_before_resize);

        // Move preserves parked state cleanly; moved-from rejects park/unpark.
        GdnStatePool moved(steal(pool));
        EXPECT_FALSE(pool.is_parked());
        EXPECT_EQ(pool.unpark_all(), WARP_ERR_INVALID_ARG);
        EXPECT_TRUE(moved.is_parked());

        // unpark_all() restores deferral (32) + 3 active slots (96) + commit (27) = 155 pages.
        ASSERT_EQ(moved.unpark_all(), WARP_OK);
        EXPECT_FALSE(moved.is_parked());
        EXPECT_EQ(moved.active_slots(), 3);
        EXPECT_EQ(moved.metrics().mapped_pages, 155U);
        EXPECT_EQ(moved.metrics().vram_bytes, 155ULL * kVmmPageBytes);
        EXPECT_EQ(res->in_use_pages(), 155U);
        EXPECT_EQ(driver.mapping_prot(moved.deferral_base_va()), VmmAccessProt::ReadWrite);
        EXPECT_EQ(driver.mapping_prot(moved.slot_base_va(2)), VmmAccessProt::ReadWrite);
        EXPECT_EQ(driver.mapping_prot(moved.slot_base_va(3)), VmmAccessProt::Read);
        EXPECT_EQ(driver.mapping_prot(moved.commit_base_va()), VmmAccessProt::ReadWrite);

        const auto a0 = moved.acquire_slot();
        const auto a1 = moved.acquire_slot();
        const auto a2 = moved.acquire_slot();
        ASSERT_TRUE(a0.ok() && a1.ok() && a2.ok());
        EXPECT_EQ(*a0.value, 0);
        EXPECT_EQ(*a1.value, 1);
        EXPECT_EQ(*a2.value, 2);
        EXPECT_EQ(moved.acquire_slot().status, WARP_REFUSED_CAPACITY);
        EXPECT_TRUE(moved.slot_state_va(2, 29).ok());
        EXPECT_TRUE(moved.commit_row_va(2, 7, 29).ok());
        ASSERT_EQ(moved.release_slot(*a0.value), WARP_OK);
        ASSERT_EQ(moved.release_slot(*a1.value), WARP_OK);
        ASSERT_EQ(moved.release_slot(*a2.value), WARP_OK);

        // Park -> resize to max_slots (contiguous prefix == commit_start) -> unpark.
        ASSERT_EQ(moved.park_all(), WARP_OK);
        ASSERT_EQ(moved.resize_slots(4), WARP_OK);
        ASSERT_EQ(moved.unpark_all(), WARP_OK);
        EXPECT_EQ(moved.metrics().vram_bytes, gdn_vram_bytes(30, 4, 8, cfg.layer_cfg));

        // Park -> resize to 0 active slots -> unpark (deferral + commit only).
        ASSERT_EQ(moved.park_all(), WARP_OK);
        ASSERT_EQ(moved.resize_slots(0), WARP_OK);
        ASSERT_EQ(moved.unpark_all(), WARP_OK);
        EXPECT_EQ(moved.active_slots(), 0);
        EXPECT_EQ(moved.metrics().mapped_pages, 32U + 27U);
        EXPECT_EQ(moved.acquire_slot().status, WARP_REFUSED_CAPACITY);

        moved.reset();
        EXPECT_EQ(res->in_use_pages(), 0U);

        // Pool with max_spec_steps == 0 (no commit buffer) parks to 0 B and unparks cleanly.
        const GdnStatePoolConfig no_spec_cfg{
            .layer_cfg = GdnConfig{},
            .n_layers = 2,
            .max_slots = 2,
            .initial_active_slots = 1,
            .max_spec_steps = 0,
        };
        auto ns_out = GdnStatePool::create(*res, quiescer, no_spec_cfg);
        ASSERT_TRUE(ns_out.ok());
        GdnStatePool ns_pool = std::move(*ns_out.value);
        ASSERT_EQ(ns_pool.metrics().mapped_pages, 6U);
        ASSERT_EQ(ns_pool.park_all(), WARP_OK);
        EXPECT_EQ(ns_pool.metrics().mapped_pages, 0U);
        EXPECT_EQ(res->in_use_pages(), 0U);
        ASSERT_EQ(ns_pool.unpark_all(), WARP_OK);
        EXPECT_EQ(ns_pool.metrics().mapped_pages, 6U);
    }
    driver.expect_zero_leaks();
}

TEST(GdnCoreTest, StatePoolParkUnparkDeterministicFaultInjection) {
    const GdnStatePoolConfig small_cfg{
        .layer_cfg = GdnConfig{},
        .n_layers = 2, // 3 pages/slot
        .max_slots = 3,
        .initial_active_slots = 2,
        .max_spec_steps = 4, // 1 commit page -> 3 + 6 + 1 = 10 initial pages
    };

    // 1. StreamSynchronize fault during park_all reverts parked=false with 0 pages unmapped;
    //    unpark_all OOM & mid-map rollback keep parked=true and allow retry after resize_slots.
    {
        FakeVmmDriver driver;
        StreamQuiescer quiescer(driver.make_ops());
        ASSERT_EQ(quiescer.register_stream(make_stream(0x51U)), WARP_OK);
        {
            auto res = create_reservoir_or_fail(driver, 32ULL);
            ASSERT_NE(res, nullptr);
            auto out = GdnStatePool::create(*res, quiescer, small_cfg);
            ASSERT_TRUE(out.ok());
            GdnStatePool pool = std::move(*out.value);
            ASSERT_EQ(pool.metrics().mapped_pages, 10U);

            driver.inject_fault(VmmOp::StreamSynchronize, 1ULL, WARP_ERR_CUDA);
            EXPECT_EQ(pool.park_all(), WARP_ERR_CUDA);
            EXPECT_FALSE(pool.is_parked());
            EXPECT_FALSE(pool.is_poisoned());
            EXPECT_EQ(pool.metrics().mapped_pages, 10U);

            // Retry park succeeds cleanly.
            ASSERT_EQ(pool.park_all(), WARP_OK);
            EXPECT_TRUE(pool.is_parked());
            EXPECT_EQ(pool.metrics().mapped_pages, 0U);

            // Reservoir OOM during unpark keeps pool cleanly parked.
            res->set_max_pages(8ULL);
            EXPECT_EQ(pool.unpark_all(), WARP_REFUSED_CAPACITY);
            EXPECT_TRUE(pool.is_parked());
            EXPECT_FALSE(pool.is_poisoned());
            EXPECT_EQ(pool.metrics().mapped_pages, 0U);

            // Shrinking active_slots while parked (1 slot -> 7 pages <= 8) lets retry succeed,
            // after first testing a mid-map rollback fault during unpark_all.
            ASSERT_EQ(pool.resize_slots(1), WARP_OK);
            driver.inject_fault(VmmOp::MemMap, 2ULL, WARP_ERR_CUDA);
            EXPECT_EQ(pool.unpark_all(), WARP_ERR_CUDA);
            EXPECT_TRUE(pool.is_parked());
            EXPECT_FALSE(pool.is_poisoned());
            EXPECT_EQ(pool.metrics().mapped_pages, 0U);

            ASSERT_EQ(pool.unpark_all(), WARP_OK);
            EXPECT_FALSE(pool.is_parked());
            EXPECT_EQ(pool.active_slots(), 1);
            EXPECT_EQ(pool.metrics().mapped_pages, 7U);
        }
        driver.expect_zero_leaks();
    }

    // 2. Mid-unmap MemUnmap fault during park_all flags pool_fault_status cleanly with 0 leaks.
    {
        FakeVmmDriver driver;
        StreamQuiescer quiescer(driver.make_ops());
        {
            auto res = create_reservoir_or_fail(driver, 32ULL);
            ASSERT_NE(res, nullptr);
            auto out = GdnStatePool::create(*res, quiescer, small_cfg);
            ASSERT_TRUE(out.ok());
            GdnStatePool pool = std::move(*out.value);

            driver.inject_fault(VmmOp::MemUnmap, 2ULL, WARP_ERR_CUDA);
            EXPECT_EQ(pool.park_all(), WARP_ERR_CUDA);
            EXPECT_FALSE(pool.is_parked());
            EXPECT_TRUE(pool.is_poisoned());
            EXPECT_EQ(pool.poison_status(), WARP_ERR_CUDA);
            EXPECT_EQ(pool.acquire_slot().status, WARP_ERR_CUDA);
            EXPECT_EQ(pool.park_all(), WARP_ERR_CUDA);
            EXPECT_EQ(pool.unpark_all(), WARP_ERR_CUDA);
            EXPECT_EQ(pool.resize_slots(1), WARP_ERR_CUDA);
        }
        driver.expect_zero_leaks();
    }

    // 3. Zero-Page restore MemMap fault during park_all poisons arena cleanly with 0 leaks.
    {
        FakeVmmDriver driver;
        StreamQuiescer quiescer(driver.make_ops());
        {
            auto res = create_reservoir_or_fail(driver, 32ULL);
            ASSERT_NE(res, nullptr);
            auto out = GdnStatePool::create(*res, quiescer, small_cfg);
            ASSERT_TRUE(out.ok());
            GdnStatePool pool = std::move(*out.value);

            driver.inject_fault(VmmOp::MemMap, 1ULL, WARP_ERR_OUT_OF_MEMORY);
            EXPECT_EQ(pool.park_all(), WARP_ERR_OUT_OF_MEMORY);
            EXPECT_FALSE(pool.is_parked());
            EXPECT_TRUE(pool.is_poisoned());
            EXPECT_EQ(pool.poison_status(), WARP_ERR_OUT_OF_MEMORY);
            EXPECT_EQ(pool.unpark_all(), WARP_ERR_OUT_OF_MEMORY);
        }
        driver.expect_zero_leaks();
    }
}

} // namespace
} // namespace warp::gdn
