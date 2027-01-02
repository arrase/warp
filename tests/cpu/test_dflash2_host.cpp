#include "dflash2_types.hpp"

#include "warp/warp_convert.hpp"
#include "warp/warp_format.hpp"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_set>
#include <vector>

namespace warp::speculative_dflash2 {
namespace {

std::vector<uint8_t> make_vocab_blob(uint32_t vocab_size, std::span<const uint32_t> ids,
                                     uint32_t ctx_ring_rows = kDflash2CtxRingRows,
                                     uint32_t padded_rows_override = 0U) {
    const auto shortlist_count = static_cast<uint32_t>(ids.size());
    const uint32_t computed_padded = static_cast<uint32_t>(
        round_up_u64(static_cast<uint64_t>(shortlist_count) + ctx_ring_rows, kDflash2HeadRowAlign));
    const Dflash2VocabHeader hdr{
        .magic = kDflash2VocabMagic,
        .version = kDflash2VocabVersion,
        .vocab_size = vocab_size,
        .shortlist_count = shortlist_count,
        .ctx_ring_rows = ctx_ring_rows,
        .padded_rows = (padded_rows_override != 0U) ? padded_rows_override : computed_padded,
        .reserved = 0U,
    };

    std::vector<uint8_t> blob(sizeof(Dflash2VocabHeader) + (ids.size() * sizeof(uint32_t)));
    std::memcpy(blob.data(), &hdr, sizeof(hdr));
    if (!ids.empty()) {
        std::memcpy(blob.data() + sizeof(hdr), ids.data(), ids.size() * sizeof(uint32_t));
    }
    return blob;
}

nlohmann::json make_valid_qwen4_dflash2_meta_json() {
    return nlohmann::json{
        {"schema_version", 1},
        {"capabilities", {{"dflash", true}, {"mtp", false}}},
        {"drafter",
         {
             {"type", "dflash2"},
             {"block_size", 8},
             {"is_causal", true},
             {"sliding_window", 2048},
             {"num_layers", 5},
             {"hidden_size", 2048},
             {"vocab_size", 248320},
             {"num_heads", 16},
             {"num_kv_heads", 2},
             {"head_dim", 128},
             {"intermediate_size", 6144},
             {"rms_norm_eps", 1.0e-6},
             {"use_gemma_norm", false},
             {"rope_theta", 10000000.0},
             {"partial_rotary_factor", 1.0},
             {"mask_token_id", 248077},
             {"target_layer_ids", nlohmann::json::array({19, 23, 27, 31, 35})},
             {"conv_kernel_size", 2},
             {"conv_group_size", 16},
             {"selector_rank", 256},
             {"selector_top_k", 16},
             {"vocab_shortlist_size", 24000},
             {"ctx_ring_rows", 1024},
             {"padded_head_rows", 25088},
             {"body_codec", "NVFP4_PLANES"},
             {"fused_qkv", false},
             {"fused_gate_up", true},
             {"vram_body_bytes", 166899712ULL},
             {"pinned_codebook_bytes", 254279680ULL},
             {"vram_base_codebook_bytes", 24576000ULL},
             {"vram_slot_ring_bytes", 10813440ULL},
             {"drafter_repo", "RadixArk/Qwen4-35B-A3B-Dflash2"},
             {"drafter_revision", "162f0a55c9d0649a"},
         }},
    };
}

struct CtxRowsStressState {
    Dflash2CtxRows* ctx = nullptr;
    uint32_t vocab_size = 0U;
    uint32_t shortlist = 0U;
    uint32_t padded = 0U;
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> stages_completed{0ULL};
    std::atomic<uint64_t> mutation_violations{0ULL};
};

// Writer thread loop exercising prompt scans, token appends, row builds, and resets under load.
void run_ctx_rows_writer_loop(CtxRowsStressState& state, int tid, int iters) {
    std::vector<int32_t> prompt(96U);
    std::vector row_buf(state.padded, int32_t{0});
    uint64_t prev_gen = 0ULL;
    for (int iter = 0; iter < iters; ++iter) {
        for (size_t k = 0U; k < prompt.size(); ++k) {
            const uint32_t mixed = (static_cast<uint32_t>(tid) * 997U) +
                                   (static_cast<uint32_t>(iter) * 131U) +
                                   (static_cast<uint32_t>(k) * 17U);
            const uint32_t raw = state.shortlist + (mixed % (state.vocab_size - state.shortlist));
            prompt[k] = static_cast<int32_t>(raw);
        }
        state.ctx->note_prompt(prompt, 64U);
        state.ctx->note_token(static_cast<int32_t>(state.shortlist + ((iter * 31 + tid) % 4096)));

        const uint64_t cur_gen = state.ctx->generation();
        if (cur_gen < prev_gen) {
            state.mutation_violations.fetch_add(1ULL, std::memory_order_relaxed);
        }
        prev_gen = cur_gen;

        if ((iter % 25) == 0 && state.ctx->build_padded_row_ids(row_buf) != WARP_OK) {
            state.mutation_violations.fetch_add(1ULL, std::memory_order_relaxed);
        }
        if (tid == 0 && (iter % 50) == 49) {
            state.ctx->reset();
        }
    }
}

// Stager thread loop asserting lock-free staging snapshots stay immutable while in flight.
void run_ctx_rows_stager_loop(CtxRowsStressState& state) {
    uint64_t last_committed = 0ULL;
    uint64_t iter = 0ULL;
    while (!state.stop.load(std::memory_order_acquire) ||
           state.ctx->generation() != state.ctx->committed_generation()) {
        const std::optional<uint64_t> gen = state.ctx->try_begin_stage();
        if (!gen.has_value()) {
            std::this_thread::yield();
            continue;
        }
        const std::span<const int32_t> view = state.ctx->staged_ctx_rows();
        const std::vector<int32_t> first_copy(view.begin(), view.end());
        for (const int32_t id : first_copy) {
            if (id != -1 && (id < static_cast<int32_t>(state.shortlist) ||
                             static_cast<uint32_t>(id) >= state.vocab_size)) {
                state.mutation_violations.fetch_add(1ULL, std::memory_order_relaxed);
            }
        }
        std::this_thread::yield();
        if (!std::ranges::equal(first_copy, view)) {
            state.mutation_violations.fetch_add(1ULL, std::memory_order_relaxed);
        }

        const bool abort_turn = (iter % 7ULL) == 0ULL;
        if (const warp_status_t st =
                abort_turn ? state.ctx->abort_stage(*gen) : state.ctx->complete_stage(*gen);
            st != WARP_OK || (!abort_turn && *gen < last_committed)) {
            state.mutation_violations.fetch_add(1ULL, std::memory_order_relaxed);
        }
        if (!abort_turn) {
            last_committed = *gen;
            state.stages_completed.fetch_add(1ULL, std::memory_order_relaxed);
        }
        ++iter;
    }
}

TEST(Dflash2HostTest, GpuSlotMetaPodInvariants) {
    static_assert(std::is_trivially_copyable_v<Dflash2GpuSlotMeta>);
    static_assert(alignof(Dflash2GpuSlotMeta) == 16U);
    static_assert(sizeof(Dflash2GpuSlotMeta) == 32U);

    const Dflash2GpuSlotMeta meta{};
    EXPECT_EQ(meta.pos0, 0);
    EXPECT_EQ(meta.min_pos, 0);
    EXPECT_EQ(meta.keep, 0);
    EXPECT_EQ(meta.anchor_token_id, 0);
    EXPECT_EQ(meta.commit_src_row, 0);
    EXPECT_EQ(meta.commit_pos0, 0);
    EXPECT_EQ(meta.reserved[0], 0);
    EXPECT_EQ(meta.reserved[1], 0);
}

TEST(Dflash2HostTest, ValidateConfigValidAndNegativeControls) {
    // Baseline default config and alternative FP8/non-causal/fused-QKV config both validate.
    const Dflash2Config base{};
    EXPECT_EQ(validate_dflash2_config(base), WARP_OK);

    {
        Dflash2Config alt = base;
        alt.is_causal = false;
        alt.body_codec = Dflash2BodyCodec::Fp8;
        alt.fused_qkv = true;
        alt.fused_gate_up = false;
        alt.selector.conv_group_size = 32U;
        alt.artifact.vram_body_bytes = 166899712ULL;
        alt.artifact.pinned_codebook_bytes = 254279680ULL;
        EXPECT_EQ(validate_dflash2_config(alt), WARP_OK);
    }

    // Negative controls: each single-field invariant violation must return WARP_ERR_INVALID_ARG.
    auto expect_bad = [&base](const char* label, const auto& mutate) {
        Dflash2Config bad = base;
        mutate(bad);
        EXPECT_EQ(validate_dflash2_config(bad), WARP_ERR_INVALID_ARG) << label;
    };

    expect_bad("block_size != 8", [](Dflash2Config& c) { c.block_size = 4U; });
    expect_bad("conv_kernel_size != 2", [](Dflash2Config& c) { c.selector.conv_kernel_size = 4U; });
    expect_bad("conv_group_size == 0", [](Dflash2Config& c) { c.selector.conv_group_size = 0U; });
    expect_bad("hidden_size % conv_group_size != 0",
               [](Dflash2Config& c) { c.selector.conv_group_size = 3U; });
    expect_bad("selector_rank == 0", [](Dflash2Config& c) { c.selector.selector_rank = 0U; });
    expect_bad("selector_top_k != 16", [](Dflash2Config& c) { c.selector.selector_top_k = 8U; });
    expect_bad("shortlist < 16", [](Dflash2Config& c) { c.shortlist.vocab_shortlist_size = 15U; });
    expect_bad("shortlist > vocab_size",
               [](Dflash2Config& c) { c.shortlist.vocab_shortlist_size = c.vocab_size + 1U; });
    expect_bad("padded_head_rows % 128 != 0",
               [](Dflash2Config& c) { c.shortlist.padded_head_rows = 25024U; });
    expect_bad("padded_head_rows < shortlist + ctx",
               [](Dflash2Config& c) { c.shortlist.padded_head_rows = 24960U; });
    expect_bad("use_gemma_norm == true",
               [](Dflash2Config& c) { c.norm_rope.use_gemma_norm = true; });
    expect_bad("partial_rotary_factor != 1.0f",
               [](Dflash2Config& c) { c.norm_rope.partial_rotary_factor = 0.25F; });
    expect_bad("duplicate target_layer_ids", [](Dflash2Config& c) {
        c.taps.target_layer_ids = {19U, 23U, 23U, 31U, 35U, 0U, 0U, 0U};
    });
    expect_bad("descending target_layer_ids", [](Dflash2Config& c) {
        c.taps.target_layer_ids = {19U, 27U, 23U, 31U, 35U, 0U, 0U, 0U};
    });
    expect_bad("num_target_layers == 0", [](Dflash2Config& c) { c.taps.num_target_layers = 0U; });
    expect_bad("num_target_layers > 8",
               [](Dflash2Config& c) { c.taps.num_target_layers = kDflash2MaxTargetLayers + 1U; });
    expect_bad("mask_token_id >= vocab_size",
               [](Dflash2Config& c) { c.shortlist.mask_token_id = c.vocab_size; });
    expect_bad("sliding_window ring overflow", [](Dflash2Config& c) {
        c.sliding_window = static_cast<uint32_t>(std::numeric_limits<int32_t>::max());
    });
    expect_bad("vram_body_bytes align overflow", [](Dflash2Config& c) {
        c.artifact.vram_body_bytes = std::numeric_limits<uint64_t>::max();
    });
    expect_bad("mismatched pinned_codebook_bytes",
               [](Dflash2Config& c) { c.artifact.pinned_codebook_bytes = 12345ULL; });
    expect_bad("NaN rms_norm_eps", [](Dflash2Config& c) {
        c.norm_rope.rms_norm_eps = std::numeric_limits<float>::quiet_NaN();
    });
    expect_bad("zero rope_theta", [](Dflash2Config& c) { c.norm_rope.rope_theta = 0.0F; });
}

TEST(Dflash2HostTest, ParseConfigFromMetaJsonValidAndNegativeControls) {
    const nlohmann::json meta = make_valid_qwen4_dflash2_meta_json();
    Dflash2Config parsed{};
    ASSERT_EQ(parse_dflash2_config_from_meta_json(meta.dump(), parsed), WARP_OK);

    EXPECT_EQ(parsed.num_layers, 5U);
    EXPECT_EQ(parsed.hidden_size, 2048U);
    EXPECT_EQ(parsed.intermediate_size, 6144U);
    EXPECT_EQ(parsed.num_heads, 16U);
    EXPECT_EQ(parsed.num_kv_heads, 2U);
    EXPECT_EQ(parsed.head_dim, 128U);
    EXPECT_EQ(parsed.sliding_window, 2048U);
    EXPECT_EQ(parsed.block_size, 8U);
    EXPECT_EQ(parsed.selector.conv_kernel_size, 2U);
    EXPECT_EQ(parsed.selector.conv_group_size, 16U);
    EXPECT_EQ(parsed.selector.selector_rank, 256U);
    EXPECT_EQ(parsed.selector.selector_top_k, 16U);
    EXPECT_EQ(parsed.shortlist.mask_token_id, 248077U);
    EXPECT_EQ(parsed.vocab_size, 248320U);
    EXPECT_EQ(parsed.shortlist.vocab_shortlist_size, 24000U);
    EXPECT_EQ(parsed.shortlist.ctx_ring_rows, 1024U);
    EXPECT_EQ(parsed.shortlist.padded_head_rows, 25088U);
    EXPECT_TRUE(parsed.is_causal);
    EXPECT_FALSE(parsed.norm_rope.use_gemma_norm);
    EXPECT_FALSE(parsed.fused_qkv);
    EXPECT_TRUE(parsed.fused_gate_up);
    EXPECT_FLOAT_EQ(parsed.norm_rope.rms_norm_eps, 1.0e-6F);
    EXPECT_FLOAT_EQ(parsed.norm_rope.rope_theta, 1.0e7F);
    EXPECT_FLOAT_EQ(parsed.norm_rope.partial_rotary_factor, 1.0F);
    EXPECT_EQ(parsed.body_codec, Dflash2BodyCodec::Nvfp4Planes);
    EXPECT_EQ(parsed.taps.num_target_layers, 5U);
    EXPECT_EQ(parsed.taps.target_layer_ids[0], 19U);
    EXPECT_EQ(parsed.taps.target_layer_ids[4], 35U);
    EXPECT_EQ(parsed.artifact.vram_body_bytes, 166899712ULL);
    EXPECT_EQ(parsed.artifact.pinned_codebook_bytes, 254279680ULL);

    // FP8 + non-causal + fused QKV variant.
    {
        nlohmann::json fp8_meta = meta;
        fp8_meta["drafter"]["body_codec"] = "FP8";
        fp8_meta["drafter"]["is_causal"] = false;
        fp8_meta["drafter"]["fused_qkv"] = true;
        fp8_meta["drafter"]["fused_gate_up"] = false;
        Dflash2Config fp8_cfg{};
        ASSERT_EQ(parse_dflash2_config_from_meta_json(fp8_meta.dump(), fp8_cfg), WARP_OK);
        EXPECT_EQ(fp8_cfg.body_codec, Dflash2BodyCodec::Fp8);
        EXPECT_FALSE(fp8_cfg.is_causal);
        EXPECT_TRUE(fp8_cfg.fused_qkv);
        EXPECT_FALSE(fp8_cfg.fused_gate_up);
    }

    // Negative controls.
    Dflash2Config bad_out{};
    EXPECT_EQ(parse_dflash2_config_from_meta_json("{not json", bad_out), WARP_ERR_FORMAT);
    EXPECT_EQ(parse_dflash2_config_from_meta_json(R"({"schema_version":1})", bad_out),
              WARP_ERR_NOT_FOUND);
    {
        nlohmann::json bad = meta;
        bad["drafter"]["type"] = "frozen_kv_mtp";
        EXPECT_EQ(parse_dflash2_config_from_meta_json(bad.dump(), bad_out), WARP_ERR_FORMAT);
    }
    {
        nlohmann::json bad = meta;
        bad["drafter"]["body_codec"] = "INT4_SYM_G32";
        EXPECT_EQ(parse_dflash2_config_from_meta_json(bad.dump(), bad_out), WARP_ERR_FORMAT);
    }
    {
        nlohmann::json bad = meta;
        bad["drafter"]["vram_body_bytes"] = 166899713ULL; // not 4 KiB aligned
        EXPECT_EQ(parse_dflash2_config_from_meta_json(bad.dump(), bad_out), WARP_ERR_FORMAT);
    }
    {
        nlohmann::json bad = meta;
        bad["drafter"]["target_layer_ids"] = nlohmann::json::array({19, 27, 23, 31, 35});
        EXPECT_EQ(parse_dflash2_config_from_meta_json(bad.dump(), bad_out), WARP_ERR_INVALID_ARG);
    }
    {
        nlohmann::json bad = meta;
        bad["drafter"]["target_layer_ids"] = nlohmann::json::array({-1, 23, 27, 31, 35});
        EXPECT_EQ(parse_dflash2_config_from_meta_json(bad.dump(), bad_out), WARP_ERR_FORMAT);
    }
}

TEST(Dflash2HostTest, ComputeFootprintExactQwen4NumbersAndOverflow) {
    constexpr uint64_t kMiB = 1024ULL * 1024ULL;
    Dflash2Config cfg{};
    cfg.artifact.vram_body_bytes =
        166899713ULL; // deliberately unaligned by 1 B -> rounds up to +4095 B
    cfg.artifact.pinned_codebook_bytes = 254279680ULL;

    Dflash2Footprint fp1{};
    ASSERT_EQ(compute_dflash2_footprint(cfg, 1U, fp1), WARP_OK);
    EXPECT_EQ(fp1.ring_capacity_cells, 2112ULL);
    EXPECT_EQ(fp1.vram_body_bytes, round_up_u64(166899713ULL, kWarpAlign4K));
    EXPECT_EQ(fp1.vram_body_bytes % kWarpAlign4K, 0ULL);
    EXPECT_EQ(fp1.vram_base_codebook_bytes, 24576000ULL);    // 23.4375 MiB (~23.44 MiB)
    EXPECT_EQ(fp1.vram_col_of_bytes, 993280ULL);             // 0.947265625 MiB (~0.95 MiB)
    EXPECT_EQ(fp1.vram_slot_ring_bytes, 10813440ULL);        // 10.3125 MiB/slot
    EXPECT_EQ(fp1.vram_tap_staging_bytes, 10813440ULL);      // 5 * (512 + 16) * 2048 * 2
    EXPECT_EQ(fp1.vram_working_scratch_bytes, 4ULL * kMiB);  // 4 MiB fixed working scratch
    EXPECT_EQ(fp1.pinned_full_codebook_bytes, 254279680ULL); // 242.50 MiB exact

    const uint64_t expected_fixed_raw = fp1.vram_body_bytes + fp1.vram_base_codebook_bytes +
                                        fp1.vram_col_of_bytes + fp1.vram_tap_staging_bytes +
                                        kDflash2WorkingScratchBytes;
    const uint64_t expected_fixed_vmm = round_up_u64(expected_fixed_raw, kWarpAlign2M);
    EXPECT_EQ(expected_fixed_vmm, 198ULL * kMiB);

    struct BatchCase {
        size_t max_batch;
        uint64_t expected_slots_vmm;
        uint64_t expected_total_vmm;
    };
    const std::array<BatchCase, 3> cases = {{
        {1U, 12ULL * kMiB, 210ULL * kMiB},
        {2U, 22ULL * kMiB, 220ULL * kMiB},
        {4U, 42ULL * kMiB, 240ULL * kMiB},
    }};
    for (const BatchCase& c : cases) {
        Dflash2Footprint fp{};
        ASSERT_EQ(compute_dflash2_footprint(cfg, c.max_batch, fp), WARP_OK);
        EXPECT_EQ(fp.vram_working_scratch_bytes, kDflash2WorkingScratchBytes);
        EXPECT_EQ(fp.vram_fixed_vmm_bytes, expected_fixed_vmm);
        EXPECT_EQ(fp.vram_slots_vmm_bytes,
                  round_up_u64(c.max_batch * fp.vram_slot_ring_bytes, kWarpAlign2M));
        EXPECT_EQ(fp.vram_slots_vmm_bytes, c.expected_slots_vmm);
        EXPECT_EQ(fp.vram_total_vmm_bytes, c.expected_total_vmm);
        EXPECT_EQ(fp.vram_fixed_vmm_bytes % kWarpAlign2M, 0ULL);
        EXPECT_EQ(fp.vram_slots_vmm_bytes % kWarpAlign2M, 0ULL);
        EXPECT_EQ(fp.vram_total_vmm_bytes % kWarpAlign2M, 0ULL);
    }

    // Separate 2-arena rounding check: a single combined round_up_2m would yield 208 MiB instead of
    // 198 MiB (fixed) + 12 MiB (slots) = 210 MiB.
    {
        Dflash2Config two_arena_cfg = cfg;
        two_arena_cfg.artifact.vram_body_bytes = 165675008ULL;
        Dflash2Footprint fp_split{};
        ASSERT_EQ(compute_dflash2_footprint(two_arena_cfg, 1U, fp_split), WARP_OK);
        EXPECT_EQ(fp_split.vram_fixed_vmm_bytes, 198ULL * kMiB);
        EXPECT_EQ(fp_split.vram_slots_vmm_bytes, 12ULL * kMiB);
        EXPECT_EQ(fp_split.vram_total_vmm_bytes, 210ULL * kMiB);
    }

    // Negative controls.
    Dflash2Footprint bad{
        .vram_fixed_vmm_bytes = 777ULL,
        .vram_slots_vmm_bytes = 888ULL,
        .vram_total_vmm_bytes = 999ULL,
    };
    EXPECT_EQ(compute_dflash2_footprint(cfg, 0U, bad), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(bad.vram_fixed_vmm_bytes, 0ULL);
    EXPECT_EQ(bad.vram_slots_vmm_bytes, 0ULL);
    EXPECT_EQ(bad.vram_total_vmm_bytes, 0ULL);

    EXPECT_EQ(compute_dflash2_footprint(cfg, std::numeric_limits<size_t>::max(), bad),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(compute_dflash2_footprint(cfg, 1U, bad, 0U, 16U), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(compute_dflash2_footprint(cfg, 1U, bad, 512U, 0U), WARP_ERR_INVALID_ARG);
}

TEST(Dflash2HostTest, ParseVocabSectionValidAndTamperControls) {
    constexpr uint32_t kVocab = 248320U;
    std::vector<uint32_t> shortlist(kDflash2DefaultShortlistCount);
    for (uint32_t i = 0U; i < kDflash2DefaultShortlistCount; ++i) {
        shortlist[i] = i * 5U; // strictly ascending, leaves gaps for unlisted tokens
    }

    const std::vector<uint8_t> valid_blob = make_vocab_blob(kVocab, shortlist);
    Dflash2VocabTable table{};
    ASSERT_EQ(parse_dflash2_vocab_section(valid_blob, table), WARP_OK);
    EXPECT_EQ(table.vocab_size, kVocab);
    EXPECT_EQ(table.shortlist_count, kDflash2DefaultShortlistCount);
    EXPECT_EQ(table.ctx_ring_rows, kDflash2CtxRingRows);
    EXPECT_EQ(table.padded_rows, 25088U);
    ASSERT_EQ(table.base_ids.size(), kDflash2DefaultShortlistCount);
    ASSERT_EQ(table.col_of.size(), kVocab);

    for (uint32_t i = 0U; i < kDflash2DefaultShortlistCount; ++i) {
        EXPECT_EQ(table.base_ids[i], i * 5U);
        EXPECT_EQ(table.col_of[i * 5U], static_cast<int32_t>(i));
        EXPECT_EQ(table.col_of[(i * 5U) + 1U], -1);
    }
    EXPECT_EQ(table.col_of[kVocab - 1U], -1);

    // Tamper / negative controls.
    Dflash2VocabTable bad_out{};
    EXPECT_EQ(
        parse_dflash2_vocab_section(std::span<const uint8_t>(valid_blob).subspan(0U, 16U), bad_out),
        WARP_ERR_FORMAT);

    {
        std::vector<uint8_t> bad = valid_blob;
        bad[7] = '2'; // corrupt magic
        EXPECT_EQ(parse_dflash2_vocab_section(bad, bad_out), WARP_ERR_FORMAT);
    }
    {
        std::vector<uint8_t> bad = valid_blob;
        Dflash2VocabHeader hdr{};
        std::memcpy(&hdr, bad.data(), sizeof(hdr));
        hdr.version = 2U;
        std::memcpy(bad.data(), &hdr, sizeof(hdr));
        EXPECT_EQ(parse_dflash2_vocab_section(bad, bad_out), WARP_ERR_FORMAT);
    }
    {
        std::vector<uint8_t> bad = valid_blob;
        Dflash2VocabHeader hdr{};
        std::memcpy(&hdr, bad.data(), sizeof(hdr));
        hdr.reserved = 1U;
        std::memcpy(bad.data(), &hdr, sizeof(hdr));
        EXPECT_EQ(parse_dflash2_vocab_section(bad, bad_out), WARP_ERR_FORMAT);
    }
    {
        const std::array<uint32_t, 15> too_few = {0U, 1U, 2U,  3U,  4U,  5U,  6U, 7U,
                                                  8U, 9U, 10U, 11U, 12U, 13U, 14U};
        const std::vector<uint8_t> bad = make_vocab_blob(256U, too_few);
        EXPECT_EQ(parse_dflash2_vocab_section(bad, bad_out), WARP_ERR_FORMAT);
    }
    {
        const std::vector<uint8_t> bad = make_vocab_blob(kVocab, shortlist, kDflash2CtxRingRows,
                                                         25024U); // not multiple of 128
        EXPECT_EQ(parse_dflash2_vocab_section(bad, bad_out), WARP_ERR_FORMAT);
    }
    {
        std::vector<uint8_t> bad = valid_blob;
        bad.push_back(0U); // trailing byte mismatch
        EXPECT_EQ(parse_dflash2_vocab_section(bad, bad_out), WARP_ERR_FORMAT);
    }
    {
        std::vector<uint32_t> dup = shortlist;
        dup[100] = dup[99];
        const std::vector<uint8_t> bad = make_vocab_blob(kVocab, dup);
        EXPECT_EQ(parse_dflash2_vocab_section(bad, bad_out), WARP_ERR_FORMAT);
    }
    {
        std::vector<uint32_t> desc = shortlist;
        std::swap(desc[10], desc[11]);
        const std::vector<uint8_t> bad = make_vocab_blob(kVocab, desc);
        EXPECT_EQ(parse_dflash2_vocab_section(bad, bad_out), WARP_ERR_FORMAT);
    }
    {
        std::vector<uint32_t> oob = shortlist;
        oob.back() = kVocab;
        const std::vector<uint8_t> bad = make_vocab_blob(kVocab, oob);
        EXPECT_EQ(parse_dflash2_vocab_section(bad, bad_out), WARP_ERR_FORMAT);
    }
}

TEST(Dflash2HostTest, CtxRowsPromptScanFifoWrapDeduplicationAndPadding) {
    constexpr uint32_t kVocab = 248320U;
    std::vector<uint32_t> shortlist(kDflash2DefaultShortlistCount);
    for (uint32_t i = 0U; i < kDflash2DefaultShortlistCount; ++i) {
        shortlist[i] = i; // [0..23999] listed; [24000..248319] unlisted
    }

    Dflash2VocabTable vocab{};
    ASSERT_EQ(parse_dflash2_vocab_section(make_vocab_blob(kVocab, shortlist), vocab), WARP_OK);

    Dflash2CtxRows ctx;
    ASSERT_EQ(ctx.init(vocab), WARP_OK);
    EXPECT_TRUE(ctx.is_initialized());
    EXPECT_EQ(ctx.generation(), 0ULL);
    EXPECT_EQ(ctx.try_begin_stage(), std::nullopt);

    // Listed and out-of-bounds tokens are ignored.
    EXPECT_FALSE(ctx.note_token(0));
    EXPECT_FALSE(ctx.note_token(23999));
    EXPECT_FALSE(ctx.note_token(-1));
    EXPECT_FALSE(ctx.note_token(static_cast<int32_t>(kVocab)));
    EXPECT_EQ(ctx.generation(), 0ULL);
    EXPECT_EQ(ctx.active_ctx_count(), 0U);

    // Backward prompt scan with 1,000 distinct unlisted tokens interleaved with listed and
    // duplicate IDs: must keep strictly the latest 768 distinct unlisted tokens in prompt order.
    std::vector<int32_t> prompt_a;
    for (int32_t i = 0; i < 1000; ++i) {
        prompt_a.push_back(30000 + i);
        if ((i % 7) == 0) {
            prompt_a.push_back(42); // listed
        }
        if ((i % 11) == 0) {
            prompt_a.push_back(30000 + (i / 2)); // duplicate
        }
    }
    EXPECT_EQ(ctx.note_prompt(prompt_a), kDflash2DefaultPromptCtxCap);
    EXPECT_EQ(ctx.active_ctx_count(), kDflash2DefaultPromptCtxCap);
    EXPECT_EQ(ctx.generation(), kDflash2DefaultPromptCtxCap);
    EXPECT_TRUE(ctx.is_active_ctx_token(30999));
    EXPECT_FALSE(ctx.is_active_ctx_token(30000));
    EXPECT_FALSE(ctx.note_token(30999)); // deduplicated

    // Build 25,088-entry padded row table into a sentinel-prefilled buffer.
    std::vector<int32_t> rows(25088U, 0x5A5A5A5A);
    ASSERT_EQ(ctx.build_padded_row_ids(rows), WARP_OK);
    for (uint32_t i = 0U; i < kDflash2DefaultShortlistCount; ++i) {
        EXPECT_EQ(rows[i], static_cast<int32_t>(i));
    }
    for (uint32_t i = 0U; i < kDflash2DefaultPromptCtxCap; ++i) {
        EXPECT_GE(rows[kDflash2DefaultShortlistCount + i], 30000);
    }
    for (uint32_t i = kDflash2DefaultPromptCtxCap; i < kDflash2CtxRingRows; ++i) {
        EXPECT_EQ(rows[kDflash2DefaultShortlistCount + i], -1);
    }
    for (uint32_t i = kDflash2DefaultShortlistCount + kDflash2CtxRingRows; i < 25088U; ++i) {
        EXPECT_EQ(rows[i], -1);
    }
    EXPECT_EQ(ctx.build_padded_row_ids(std::span<int32_t>(rows).subspan(0U, 25024U)),
              WARP_ERR_INVALID_ARG);

    // Stage snapshot, then wrap ring > 1,024 while stage is in flight: staging buffer must NOT
    // change until complete_stage(gen).
    const std::optional<uint64_t> gen1 = ctx.try_begin_stage();
    ASSERT_TRUE(gen1.has_value());
    EXPECT_EQ(*gen1, kDflash2DefaultPromptCtxCap);
    EXPECT_TRUE(ctx.stage_in_flight());
    EXPECT_EQ(ctx.try_begin_stage(), std::nullopt);
    const std::vector<int32_t> snap1(ctx.staged_ctx_rows().begin(), ctx.staged_ctx_rows().end());

    std::vector<int32_t> prompt_b;
    for (int32_t i = 0; i < 900; ++i) {
        prompt_b.push_back(40000 + i);
    }
    EXPECT_EQ(ctx.note_prompt(prompt_b), kDflash2DefaultPromptCtxCap);
    EXPECT_EQ(ctx.active_ctx_count(), kDflash2CtxRingRows);
    EXPECT_EQ(ctx.generation(), 2ULL * kDflash2DefaultPromptCtxCap);
    // In-flight staging snapshot remained untouched during concurrent prompt wrap!
    EXPECT_TRUE(std::ranges::equal(snap1, ctx.staged_ctx_rows()));

    // Wrong generation rejected; matching generation commits and unlocks staging.
    EXPECT_EQ(ctx.complete_stage(*gen1 + 1ULL), WARP_ERR_INVALID_ARG);
    ASSERT_EQ(ctx.complete_stage(*gen1), WARP_OK);
    EXPECT_FALSE(ctx.stage_in_flight());
    EXPECT_EQ(ctx.committed_generation(), *gen1);

    // Abort semantics: retryable without advancing committed_generation.
    std::vector<int32_t> external_stage(kDflash2CtxRingRows, 0x7777);
    const std::optional<uint64_t> gen2 = ctx.try_begin_stage(external_stage);
    ASSERT_TRUE(gen2.has_value());
    EXPECT_EQ(*gen2, ctx.generation());
    ASSERT_EQ(ctx.abort_stage(*gen2), WARP_OK);
    EXPECT_EQ(ctx.committed_generation(), *gen1);

    const std::optional<uint64_t> gen2_retry = ctx.try_begin_stage();
    ASSERT_TRUE(gen2_retry.has_value());
    EXPECT_EQ(*gen2_retry, *gen2);
    ASSERT_EQ(ctx.complete_stage(*gen2_retry), WARP_OK);
    EXPECT_EQ(ctx.try_begin_stage(), std::nullopt);

    // Verify uniqueness across all 1,024 active ring entries after wrap.
    ASSERT_EQ(ctx.build_padded_row_ids(rows), WARP_OK);
    std::unordered_set<int32_t> unique_ctx;
    for (uint32_t i = 0U; i < kDflash2CtxRingRows; ++i) {
        const int32_t tid = rows[kDflash2DefaultShortlistCount + i];
        ASSERT_GE(tid, static_cast<int32_t>(kDflash2DefaultShortlistCount));
        ASSERT_TRUE(unique_ctx.insert(tid).second);
        EXPECT_TRUE(ctx.is_active_ctx_token(tid));
    }
    EXPECT_EQ(unique_ctx.size(), kDflash2CtxRingRows);

    // Evicted tokens can be re-inserted cleanly.
    const int32_t evicted_tok = snap1[0];
    EXPECT_FALSE(ctx.is_active_ctx_token(evicted_tok));
    EXPECT_TRUE(ctx.note_token(evicted_tok));
    EXPECT_TRUE(ctx.is_active_ctx_token(evicted_tok));

    // Mixed prompt regression (new tokens followed by tokens already resident at entry):
    // all 768 new tokens survive and trailing resident tokens do not evict them.
    ctx.reset();
    const uint64_t gen_after_reset = ctx.generation();
    EXPECT_EQ(ctx.active_ctx_count(), 0U);
    for (int32_t t = 50000; t < 50000 + static_cast<int32_t>(kDflash2CtxRingRows); ++t) {
        ASSERT_TRUE(ctx.note_token(t));
    }
    std::vector<int32_t> mixed_prompt;
    for (int32_t t = 60000; t < 60000 + static_cast<int32_t>(kDflash2DefaultPromptCtxCap); ++t) {
        mixed_prompt.push_back(t);
    }
    for (int32_t t = 50000; t < 50000 + static_cast<int32_t>(kDflash2CtxRingRows); ++t) {
        mixed_prompt.push_back(t);
    }
    EXPECT_EQ(ctx.note_prompt(mixed_prompt), kDflash2DefaultPromptCtxCap);
    for (int32_t t = 60000; t < 60000 + static_cast<int32_t>(kDflash2DefaultPromptCtxCap); ++t) {
        EXPECT_TRUE(ctx.is_active_ctx_token(t));
    }
    EXPECT_GT(ctx.generation(), gen_after_reset);

    // Reset clears dynamic ring cleanly and bumps generation monotonically.
    const uint64_t pre_reset_gen = ctx.generation();
    ctx.reset();
    EXPECT_GT(ctx.generation(), pre_reset_gen);
    EXPECT_EQ(ctx.active_ctx_count(), 0U);
    EXPECT_TRUE(ctx.is_listed_token(10));
    ASSERT_EQ(ctx.build_padded_row_ids(rows), WARP_OK);
    for (uint32_t i = kDflash2DefaultShortlistCount; i < 25088U; ++i) {
        EXPECT_EQ(rows[i], -1);
    }
}

TEST(Dflash2HostTest, CtxRowsConcurrentMultiThreadedTsanStress) {
    constexpr uint32_t kVocab = 16384U;
    constexpr uint32_t kShortlist = 256U;
    constexpr int kWriterThreads = 4;
    constexpr int kItersPerWriter = 150;

    std::vector<uint32_t> shortlist(kShortlist);
    for (uint32_t i = 0U; i < kShortlist; ++i) {
        shortlist[i] = i;
    }

    Dflash2VocabTable vocab{};
    ASSERT_EQ(parse_dflash2_vocab_section(make_vocab_blob(kVocab, shortlist), vocab), WARP_OK);

    Dflash2CtxRows ctx(vocab);
    ASSERT_TRUE(ctx.is_initialized());

    // Run concurrent writers against a lock-free stager thread and assert zero snapshot races.
    CtxRowsStressState state{
        .ctx = &ctx,
        .vocab_size = kVocab,
        .shortlist = kShortlist,
        .padded = ctx.padded_rows(),
    };
    std::vector<std::thread> writers;
    writers.reserve(kWriterThreads);
    for (int tid = 0; tid < kWriterThreads; ++tid) {
        writers.emplace_back(
            [&state, tid]() { run_ctx_rows_writer_loop(state, tid, kItersPerWriter); });
    }
    std::thread stager([&state]() { run_ctx_rows_stager_loop(state); });

    for (std::thread& t : writers) {
        t.join();
    }
    state.stop.store(true, std::memory_order_release);
    stager.join();

    EXPECT_EQ(state.mutation_violations.load(), 0ULL);
    EXPECT_GT(state.stages_completed.load(), 0ULL);
    EXPECT_EQ(ctx.committed_generation(), ctx.generation());
    EXPECT_FALSE(ctx.stage_in_flight());
}

TEST(Dflash2HostTest, PrefillTailPlanArithmeticAndBoundaries) {
    constexpr uint32_t kWindow = 2048U;
    int64_t tail_start = -1LL;
    int32_t tail_len = -1;
    int32_t min_pos = -1;

    ASSERT_EQ(compute_dflash2_prefill_tail_plan(0LL, kWindow, tail_start, tail_len, min_pos),
              WARP_OK);
    EXPECT_EQ(tail_start, 0LL);
    EXPECT_EQ(tail_len, 0);
    EXPECT_EQ(min_pos, 0);

    ASSERT_EQ(compute_dflash2_prefill_tail_plan(512LL, kWindow, tail_start, tail_len, min_pos),
              WARP_OK);
    EXPECT_EQ(tail_start, 0LL);
    EXPECT_EQ(tail_len, 512);
    EXPECT_EQ(min_pos, 0);

    ASSERT_EQ(compute_dflash2_prefill_tail_plan(2048LL, kWindow, tail_start, tail_len, min_pos),
              WARP_OK);
    EXPECT_EQ(tail_start, 0LL);
    EXPECT_EQ(tail_len, 2048);
    EXPECT_EQ(min_pos, 0);

    ASSERT_EQ(compute_dflash2_prefill_tail_plan(2049LL, kWindow, tail_start, tail_len, min_pos),
              WARP_OK);
    EXPECT_EQ(tail_start, 1LL);
    EXPECT_EQ(tail_len, 2048);
    EXPECT_EQ(min_pos, 1);

    ASSERT_EQ(compute_dflash2_prefill_tail_plan(100000LL, kWindow, tail_start, tail_len, min_pos),
              WARP_OK);
    EXPECT_EQ(tail_start, 97952LL);
    EXPECT_EQ(tail_len, 2048);
    EXPECT_EQ(min_pos, 97952);

    ASSERT_EQ(compute_dflash2_prefill_tail_plan(1048576LL, kWindow, tail_start, tail_len, min_pos),
              WARP_OK);
    EXPECT_EQ(tail_start, 1046528LL);
    EXPECT_EQ(tail_len, 2048);
    EXPECT_EQ(min_pos, 1046528);

    constexpr int64_t kInt32Max = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    constexpr int64_t kMaxValidPromptLen = kInt32Max - static_cast<int64_t>(kDflash2BlockSize);
    ASSERT_EQ(compute_dflash2_prefill_tail_plan(kMaxValidPromptLen, kWindow, tail_start, tail_len,
                                                min_pos),
              WARP_OK);
    EXPECT_EQ(tail_start, kMaxValidPromptLen - static_cast<int64_t>(kWindow));
    EXPECT_EQ(tail_len, 2048);
    EXPECT_EQ(min_pos, static_cast<int32_t>(kMaxValidPromptLen - static_cast<int64_t>(kWindow)));

    // Negative controls.
    EXPECT_EQ(compute_dflash2_prefill_tail_plan(-1LL, kWindow, tail_start, tail_len, min_pos),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(tail_start, 0LL);
    EXPECT_EQ(tail_len, 0);
    EXPECT_EQ(min_pos, 0);

    EXPECT_EQ(compute_dflash2_prefill_tail_plan(128LL, 0U, tail_start, tail_len, min_pos),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(compute_dflash2_prefill_tail_plan(kMaxValidPromptLen + 1LL, kWindow, tail_start,
                                                tail_len, min_pos),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(compute_dflash2_prefill_tail_plan(kInt32Max, kWindow, tail_start, tail_len, min_pos),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(tail_start, 0LL);
    EXPECT_EQ(tail_len, 0);
    EXPECT_EQ(min_pos, 0);
    EXPECT_EQ(
        compute_dflash2_prefill_tail_plan(kInt32Max + 1LL, kWindow, tail_start, tail_len, min_pos),
        WARP_ERR_INVALID_ARG);
    EXPECT_EQ(compute_dflash2_prefill_tail_plan(std::numeric_limits<int64_t>::max(), kWindow,
                                                tail_start, tail_len, min_pos),
              WARP_ERR_INVALID_ARG);
}

} // namespace
} // namespace warp::speculative_dflash2
