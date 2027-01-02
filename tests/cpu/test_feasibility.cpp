#include "warp/core/memory_governor.hpp"

#include "warp/attn/attn_types.hpp"
#include "warp/gdn/gdn_types.hpp"
#include "warp/moe_layout.hpp"
#include "warp/ple/ple_types.hpp"
#include "warp/qsa/qsa_types.hpp"
#include "warp/warp_convert.hpp"
#include "warp/warp_feasibility_c.h"
#include "warp/warp_format.hpp"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace warp::core {
namespace {

constexpr uint64_t mib(uint64_t n) noexcept {
    return n * kMiB;
}

constexpr uint64_t gib(uint64_t n) noexcept {
    return n * kGiB;
}

[[nodiscard]] BudgetSnapshot make_budget(uint64_t usable_mib, uint64_t overhead_mib,
                                         uint64_t host_avail_gib = 48ULL,
                                         uint64_t pinned_budget_gib = 24ULL,
                                         uint64_t host_total_gib = 0ULL) noexcept {
    BudgetSnapshot b{};
    b.gpu_tier = WARP_TIER_16G;
    b.sm_count = 36U;
    b.vram_total_bytes = usable_mib * kMiB + gib(1ULL);
    b.vram_usable_bytes = usable_mib * kMiB;
    b.va_scratch_bytes = kVaScratchBytes;
    b.cuda_graphs_pool_bytes = (overhead_mib > 256ULL) ? mib(overhead_mib - 256ULL) : mib(320ULL);
    b.cublaslt_reserved_bytes = mib(32ULL);
    b.cublaslt_allocated_bytes = mib(32ULL);
    b.vram_reserved_runtime_overhead_bytes = overhead_mib * kMiB;
    b.vram_allocated_runtime_overhead_bytes = overhead_mib * kMiB;
    b.vram_budget_for_arenas_bytes =
        sat_sub_u64(b.vram_usable_bytes, b.vram_reserved_runtime_overhead_bytes);
    b.host.pinned_budget_bytes = gib(pinned_budget_gib);
    b.host.ram_available_bytes = gib(host_avail_gib);
    b.host.rlimit_memlock_remaining_bytes = gib(host_avail_gib);
    b.host.effective_host_total_bytes =
        gib((host_total_gib > 0ULL) ? host_total_gib : host_avail_gib);
    b.persistent_scratch_capacity_bytes =
        default_persistent_scratch_bytes_for_vram(b.vram_usable_bytes);
    return b;
}

[[nodiscard]] ModelFootprintSpec make_gemma4_spec() noexcept {
    ModelFootprintSpec s{};
    s.arch_id = static_cast<uint32_t>(WarpArchId::GEMMA4_UNIFIED);
    s.pipeline_kind = WARP_PIPELINE_A;
    s.kv_codec_mask = WARP_KV_CODEC_MASK_BF16;
    s.supported_speculative_mask = WARP_SPEC_MASK_NONE;
    s.default_priority = WARP_MODEL_PRIORITY_P1;
    s.native_context_tokens = 262144U;
    s.vocab_size = 262144U;
    s.hidden_size = 3840U;
    s.kv.swa_layers = 40U;
    s.kv.global_layers = 8U;
    s.kv.swa_kv_heads = 8U;
    s.kv.swa_head_dim = 256U;
    s.kv.swa_window_size = 1024U;
    s.kv.swa_rotary_pairs = 128U;
    s.kv.global_kv_heads = 1U;
    s.kv.global_head_dim = 512U;
    s.kv.global_k_eq_v = true;
    s.kv.global_rotary_pairs = 64U;
    s.default_max_batch = 4U;
    s.weights.vram_bytes = 7172259840ULL;           // 6.680 GiB
    s.weights.vram_tied_bf16_bytes = 8147435520ULL; // 7.588 GiB
    s.weights.pinned_embed_bytes = 2013265920ULL;   // 1.875 GiB
    return s;
}

[[nodiscard]] ModelFootprintSpec make_qwen4exp_qsa_spec() noexcept {
    ModelFootprintSpec s{};
    s.arch_id = static_cast<uint32_t>(WarpArchId::QWEN4EXP);
    s.pipeline_kind = WARP_PIPELINE_A;
    s.kv_codec_mask = WARP_KV_CODEC_MASK_INT8 | WARP_KV_CODEC_MASK_NVFP4_FWHT256;
    s.supported_speculative_mask = WARP_SPEC_MASK_NONE;
    s.default_priority = WARP_MODEL_PRIORITY_P1;
    s.native_context_tokens = 1048576U; // 1 MiB tokens
    s.vocab_size = 248320U;
    s.hidden_size = 2048U;
    s.kv.global_layers = 10U;
    s.kv.global_kv_heads = 2U;
    s.kv.global_head_dim = 256U;
    s.kv.global_k_eq_v = false;
    s.kv.global_rotary_pairs = 32U;
    s.kv.qsa_indexer_head_dim = 128U;
    s.kv.qsa_indexer_compress_ratio = 4U;
    s.gdn.layers = 30U;
    s.gdn.k_heads = 16U;
    s.gdn.v_heads = 32U;
    s.gdn.head_dim = 128U;
    s.gdn.conv_kernel = 4U;
    s.moe.layers = 40U;
    s.moe.num_experts = 256U;
    s.moe.blob_stride_bytes = 1769472ULL; // 432 * 4096 B
    s.moe.vram_experts_bytes = round_up_u64(static_cast<uint64_t>(s.moe.layers) *
                                                s.moe.num_experts * s.moe.blob_stride_bytes,
                                            kVmmPageBytes); // 16.875 GiB
    s.ple.table_bytes =
        ple::compute_ple_section_bytes(160003584ULL); // 2,857,207 * 4 KiB (~10.90 GiB)
    s.ple.iouring_ram_bytes = ple::compute_ple_iouring_host_ram_bytes();
    s.default_max_batch = 2U;
    s.weights.vram_bytes = align_up_u64(mib(4400ULL), kVmmPageBytes);
    return s;
}

void write_minimal_safetensors(const std::filesystem::path& path,
                               const std::vector<std::pair<std::string, uint64_t>>& tensors) {
    nlohmann::json hdr = nlohmann::json::object();
    uint64_t offset = 0ULL;
    for (const auto& [name, nbytes] : tensors) {
        const uint64_t elems = nbytes / 2ULL;
        hdr[name] = {
            {"dtype", "BF16"},
            {"shape", nlohmann::json::array({elems})},
            {"data_offsets", nlohmann::json::array({offset, offset + nbytes})},
        };
        offset += nbytes;
    }
    const std::string hdr_str = hdr.dump();
    const uint64_t hdr_len = hdr_str.size();
    std::ofstream ofs(path, std::ios::binary);
    ASSERT_TRUE(ofs.is_open());
    ofs.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
    ofs.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
    std::vector<char> zeros(static_cast<size_t>(offset), '\0');
    if (!zeros.empty()) {
        ofs.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
    }
    ASSERT_TRUE(ofs.good());
}

TEST(FeasibilityCodecAndSpeculativeTest, MatrixAcrossGemma4Qwen35AndQwen4ExpQsa) {
    const BudgetSnapshot b = make_budget(15000ULL, 732ULL);
    const ModelFootprintSpec gemma = make_gemma4_spec();

    // GEMMA4_UNIFIED: AUTO -> BF16, BF16 OK, INT8 & NVFP4 rejected.
    const auto g_auto = MemoryGovernorCore::validate_kv_codec(gemma, WARP_KV_CODEC_AUTO);
    ASSERT_TRUE(g_auto.ok());
    EXPECT_EQ(*g_auto.value, WARP_KV_CODEC_BF16);
    EXPECT_TRUE(MemoryGovernorCore::validate_kv_codec(gemma, WARP_KV_CODEC_BF16).ok());
    EXPECT_FALSE(MemoryGovernorCore::validate_kv_codec(gemma, WARP_KV_CODEC_INT8).ok());
    EXPECT_FALSE(MemoryGovernorCore::validate_kv_codec(gemma, WARP_KV_CODEC_NVFP4_FWHT256).ok());

    warp_model_config_t bad_codec_cfg{};
    bad_codec_cfg.struct_size = sizeof(bad_codec_cfg);
    bad_codec_cfg.kv_codec = WARP_KV_CODEC_INT8;
    const warp_feasibility_t bad_codec_f =
        MemoryGovernorCore::evaluate_feasibility(gemma, b, &bad_codec_cfg);
    EXPECT_EQ(bad_codec_f.feasible, 0U);
    EXPECT_EQ(bad_codec_f.infeasible_reason,
              static_cast<uint32_t>(WARP_INFEASIBLE_UNSUPPORTED_KV_CODEC));
    EXPECT_EQ(bad_codec_f.recommended_kv_codec, static_cast<uint32_t>(WARP_KV_CODEC_BF16));
    EXPECT_EQ(bad_codec_f.vram_gdn_slot_bytes, 0ULL);

    // GEMMA4 & QWEN3_5 also BF16-only.
    ModelFootprintSpec q35 = gemma;
    q35.arch_id = static_cast<uint32_t>(WarpArchId::QWEN3_5);
    EXPECT_TRUE(MemoryGovernorCore::validate_kv_codec(q35, WARP_KV_CODEC_BF16).ok());
    EXPECT_FALSE(MemoryGovernorCore::validate_kv_codec(q35, WARP_KV_CODEC_INT8).ok());
    EXPECT_FALSE(MemoryGovernorCore::validate_kv_codec(q35, WARP_KV_CODEC_NVFP4_FWHT256).ok());

    // QWEN4EXP QSA: supports ONLY INT8 | NVFP4_FWHT256 (rejects BF16).
    const ModelFootprintSpec q4 = make_qwen4exp_qsa_spec();
    const auto q4_auto = MemoryGovernorCore::validate_kv_codec(q4, WARP_KV_CODEC_AUTO);
    ASSERT_TRUE(q4_auto.ok());
    EXPECT_EQ(*q4_auto.value, WARP_KV_CODEC_INT8);
    EXPECT_TRUE(MemoryGovernorCore::validate_kv_codec(q4, WARP_KV_CODEC_INT8).ok());
    EXPECT_TRUE(MemoryGovernorCore::validate_kv_codec(q4, WARP_KV_CODEC_NVFP4_FWHT256).ok());
    EXPECT_FALSE(MemoryGovernorCore::validate_kv_codec(q4, WARP_KV_CODEC_BF16).ok());

    warp_model_config_t q4_bf16_cfg{};
    q4_bf16_cfg.struct_size = sizeof(q4_bf16_cfg);
    q4_bf16_cfg.kv_codec = WARP_KV_CODEC_BF16;
    const warp_feasibility_t q4_bf16_f =
        MemoryGovernorCore::evaluate_feasibility(q4, b, &q4_bf16_cfg);
    EXPECT_EQ(q4_bf16_f.feasible, 0U);
    EXPECT_EQ(q4_bf16_f.infeasible_reason,
              static_cast<uint32_t>(WARP_INFEASIBLE_UNSUPPORTED_KV_CODEC));
    EXPECT_EQ(q4_bf16_f.vram_gdn_slot_bytes, 64ULL * kMiB);

    // When AUTO on QWEN4EXP overflows VRAM at INT8 (11.43 GiB @ 1Mi x 10L) on 16 GB GPU but fits
    // at NVFP4_FWHT256 (6.67 GiB @ 1Mi x 10L), AUTO automatically recommends NVFP4!
    const BudgetSnapshot tight_q4_budget = make_budget(14856ULL, 732ULL, 40ULL, 24ULL, 48ULL);
    warp_model_config_t q4_auto_cfg{};
    q4_auto_cfg.struct_size = sizeof(q4_auto_cfg);
    q4_auto_cfg.max_batch = 1U;
    q4_auto_cfg.max_context_tokens = 1048576U;
    q4_auto_cfg.flags = WARP_MODEL_FLAG_DISABLE_PREFIX_CACHE;
    q4_auto_cfg.kv_codec = WARP_KV_CODEC_INT8;
    const warp_feasibility_t int8_f =
        MemoryGovernorCore::evaluate_feasibility(q4, tight_q4_budget, &q4_auto_cfg);
    q4_auto_cfg.kv_codec = WARP_KV_CODEC_NVFP4_FWHT256;
    const warp_feasibility_t fp4_f =
        MemoryGovernorCore::evaluate_feasibility(q4, tight_q4_budget, &q4_auto_cfg);
    q4_auto_cfg.kv_codec = WARP_KV_CODEC_AUTO;
    const warp_feasibility_t auto_f =
        MemoryGovernorCore::evaluate_feasibility(q4, tight_q4_budget, &q4_auto_cfg);
    EXPECT_EQ(int8_f.feasible, 0U);
    EXPECT_EQ(int8_f.infeasible_reason, static_cast<uint32_t>(WARP_INFEASIBLE_VRAM_BUDGET));
    EXPECT_EQ(fp4_f.feasible, 1U);
    EXPECT_EQ(auto_f.feasible, 1U);
    EXPECT_EQ(auto_f.recommended_kv_codec, static_cast<uint32_t>(WARP_KV_CODEC_NVFP4_FWHT256));

    // Speculative mode: drafter-less accepts AUTO/DISABLED, rejects ENABLED/SUFFIX_ONLY.
    EXPECT_EQ(*MemoryGovernorCore::validate_speculative(gemma, WARP_SPECULATIVE_AUTO).value,
              WARP_SPECULATIVE_DISABLED);
    EXPECT_EQ(*MemoryGovernorCore::validate_speculative(gemma, WARP_SPECULATIVE_DISABLED).value,
              WARP_SPECULATIVE_DISABLED);
    EXPECT_FALSE(MemoryGovernorCore::validate_speculative(gemma, WARP_SPECULATIVE_ENABLED).ok());
    EXPECT_FALSE(
        MemoryGovernorCore::validate_speculative(gemma, WARP_SPECULATIVE_SUFFIX_ONLY).ok());

    warp_model_config_t spec_cfg{};
    spec_cfg.struct_size = sizeof(spec_cfg);
    spec_cfg.speculative = WARP_SPECULATIVE_ENABLED;
    MemoryGovernorCore gov(b);
    const LoadPlanOutcome spec_plan = gov.plan_load_or_reconfig(gemma, spec_cfg);
    EXPECT_EQ(spec_plan.status, WARP_ERR_UNSUPPORTED);
    EXPECT_EQ(spec_plan.feasibility.infeasible_reason,
              static_cast<uint32_t>(WARP_INFEASIBLE_UNSUPPORTED_SPECULATIVE));
}

TEST(FeasibilityExactLayoutTest, ZeroDriftKvPagesGdnBytesAndPersistentScratchOverflow) {
    const BudgetSnapshot b = make_budget(15000ULL, 732ULL);
    const ModelFootprintSpec gemma = make_gemma4_spec();

    // Verify exact Gemma4_12bWeights KV pages @ B=4, ctx=32768, chunk=512, prefix_cache=true
    // directly against Phase 06 attn::estimate_model_kv_bytes:
    // SWA: ring=1600 -> 200 blk/seq * 40L * 4 * 64 KiB = 1000 pages + max(2, 125, 81) = 1125 pages.
    // Global: 32768/64 = 512 blk/seq * 8L * 4 * 64 KiB = 512 pages + max(2, 64, 3) = 576 pages.
    const attn::AttnLayerConfig swa_cfg{
        .n_head = 16,
        .n_kv = 8,
        .head_dim = 256,
        .window_size = 1024,
        .attn_scale = 1.0F,
        .k_eq_v = false,
        .kv_layout = attn::kDefaultSwaKvLayout,
        .sub_block_bytes = attn::kDefaultSwaSubBlockBytes,
        .ring_capacity_tokens = 1600,
        .max_chunk_tokens = 512,
    };
    const attn::AttnLayerConfig global_cfg{
        .n_head = 16,
        .n_kv = 1,
        .head_dim = 512,
        .window_size = 0,
        .attn_scale = 1.0F,
        .k_eq_v = true,
        .kv_layout = attn::kDefaultGlobalKvLayout,
        .sub_block_bytes = attn::kDefaultGlobalSubBlockBytes,
        .ring_capacity_tokens = 0,
        .max_chunk_tokens = 512,
    };
    const uint64_t oracle_swa_req_pages =
        attn::estimate_model_kv_bytes(40, swa_cfg, 0, global_cfg, 32768, 4) / kVmmPageBytes;
    const uint64_t oracle_global_req_pages =
        attn::estimate_model_kv_bytes(0, swa_cfg, 8, global_cfg, 32768, 4) / kVmmPageBytes;
    ASSERT_EQ(oracle_swa_req_pages, 1000ULL);
    ASSERT_EQ(oracle_global_req_pages, 512ULL);

    warp_model_config_t cfg{};
    cfg.struct_size = sizeof(cfg);
    cfg.max_batch = 4U;
    cfg.max_context_tokens = 32768U;
    cfg.max_chunk_tokens = 512U;
    uint64_t swa_pages = 0ULL;
    uint64_t global_pages = 0ULL;
    const warp_feasibility_t f =
        MemoryGovernorCore::evaluate_feasibility(gemma, b, &cfg, &swa_pages, &global_pages);
    EXPECT_EQ(f.feasible, 1U);
    EXPECT_EQ(swa_pages, 1125ULL);
    EXPECT_EQ(global_pages, 576ULL);
    EXPECT_EQ(f.vram_kv_budget_bytes, (1125ULL + 576ULL) * kVmmPageBytes);
    EXPECT_EQ(f.vram_gdn_slot_bytes, 0ULL);

    // Verify exact GDN VRAM + pinned snapshot bytes and 0 B drift QSA KV geometry on QWEN4EXP.
    const ModelFootprintSpec q4 = make_qwen4exp_qsa_spec();
    const gdn::GdnConfig gdn_cfg{
        .n_k_heads = 16,
        .n_v_heads = 32,
        .head_k_dim = 128,
        .head_v_dim = 128,
        .conv_kernel = 4,
        .eps = 1.0e-6F,
        .gate = gdn::GdnGate::Silu,
    };
    warp_model_config_t q4_cfg{};
    q4_cfg.struct_size = sizeof(q4_cfg);
    q4_cfg.max_batch = 2U;
    q4_cfg.max_context_tokens = 16384U;
    const warp_feasibility_t q4_f = MemoryGovernorCore::evaluate_feasibility(q4, b, &q4_cfg);
    EXPECT_EQ(q4_f.vram_gdn_bytes, gdn::gdn_vram_bytes(30, 2, 0, gdn_cfg));
    const uint64_t expected_gdn_slot_bytes =
        static_cast<uint64_t>(gdn::gdn_slot_vmm_pages(30, gdn_cfg)) * kVmmPageBytes;
    EXPECT_EQ(expected_gdn_slot_bytes, 64ULL * kMiB);
    EXPECT_EQ(q4_f.vram_gdn_slot_bytes, expected_gdn_slot_bytes);
    warp_model_config_t q4_parked_cfg = q4_cfg;
    q4_parked_cfg.target_residency = WARP_TARGET_RESIDENCY_RAM_PARKED;
    EXPECT_EQ(MemoryGovernorCore::evaluate_feasibility(q4, b, &q4_parked_cfg).vram_gdn_slot_bytes,
              expected_gdn_slot_bytes);
    warp_model_config_t q4_unloaded_cfg = q4_cfg;
    q4_unloaded_cfg.target_residency = WARP_TARGET_RESIDENCY_UNLOADED;
    EXPECT_EQ(MemoryGovernorCore::evaluate_feasibility(q4, b, &q4_unloaded_cfg).vram_gdn_slot_bytes,
              expected_gdn_slot_bytes);
    const int q4_snap_slots = gdn::gdn_snapshot_pool_slots(2);
    const uint64_t expected_gdn_snap = gdn::gdn_snapshot_pinned_bytes(30, q4_snap_slots, gdn_cfg);
    ple::PleConfig q4_ple_cfg{};
    q4_ple_cfg.vocab_size = q4.vocab_size;
    q4_ple_cfg.hidden_size = q4.hidden_size;
    const uint64_t expected_ple_snap =
        ple::compute_ple_conv_state_bytes(q4_ple_cfg, static_cast<uint32_t>(q4_snap_slots));
    EXPECT_EQ(expected_ple_snap, static_cast<uint64_t>(q4_snap_slots) * 147456ULL);

    warp_model_config_t q4_no_pc_cfg = q4_cfg;
    q4_no_pc_cfg.flags = WARP_MODEL_FLAG_DISABLE_PREFIX_CACHE;
    const warp_feasibility_t q4_f_no_pc =
        MemoryGovernorCore::evaluate_feasibility(q4, b, &q4_no_pc_cfg);
    EXPECT_EQ(q4_f.pinned_ram_bytes - q4_f_no_pc.pinned_ram_bytes,
              expected_gdn_snap + expected_ple_snap);

    ModelFootprintSpec q4_no_ple = q4;
    q4_no_ple.ple = PleSpec{};
    const warp_feasibility_t q4_no_ple_pc =
        MemoryGovernorCore::evaluate_feasibility(q4_no_ple, b, &q4_cfg);
    const warp_feasibility_t q4_no_ple_no_pc =
        MemoryGovernorCore::evaluate_feasibility(q4_no_ple, b, &q4_no_pc_cfg);
    EXPECT_EQ(q4_no_ple_pc.pinned_ram_bytes - q4_no_ple_no_pc.pinned_ram_bytes, expected_gdn_snap);

    // 0 B drift against libwarp_qsa_host.a (INT8 = 56 tok/blk -> 11.43 GiB @ 1Mi x 10L;
    // NVFP4+FWHT256 = 96 tok/blk -> 6.67 GiB @ 1Mi x 10L).
    uint32_t int8_bt = 0U;
    uint32_t int8_ids = 0U;
    ASSERT_TRUE(compute_codec_block_tokens(CodecBlockQuery{.kv_heads = 2U,
                                                           .head_dim = 256U,
                                                           .k_eq_v = false,
                                                           .codec = WARP_KV_CODEC_INT8,
                                                           .qsa_indexer_head_dim = 128U,
                                                           .qsa_indexer_compress_ratio = 4U},
                                           int8_bt, int8_ids));
    EXPECT_EQ(int8_bt, 56U);
    EXPECT_EQ(int8_ids, 1U);
    uint32_t fp4_bt = 0U;
    uint32_t fp4_ids = 0U;
    ASSERT_TRUE(compute_codec_block_tokens(CodecBlockQuery{.kv_heads = 2U,
                                                           .head_dim = 256U,
                                                           .k_eq_v = false,
                                                           .codec = WARP_KV_CODEC_NVFP4_FWHT256,
                                                           .qsa_indexer_head_dim = 128U,
                                                           .qsa_indexer_compress_ratio = 4U},
                                           fp4_bt, fp4_ids));
    EXPECT_EQ(fp4_bt, 96U);
    EXPECT_EQ(fp4_ids, 1U);

    qsa::QsaConfig qsa_int8_cfg{};
    qsa_int8_cfg.kv_codec = qsa::QsaKvCodec::Int8;
    qsa::QsaConfig qsa_fp4_cfg{};
    qsa_fp4_cfg.kv_codec = qsa::QsaKvCodec::Nvfp4Fwht256;

    const BudgetSnapshot b96_qsa = make_budget(94000ULL, 1376ULL, 128ULL, 64ULL, 128ULL);
    warp_model_config_t qsa_1m_cfg{};
    qsa_1m_cfg.struct_size = sizeof(qsa_1m_cfg);
    qsa_1m_cfg.max_batch = 1U;
    qsa_1m_cfg.max_context_tokens = 1048576U;
    qsa_1m_cfg.flags = WARP_MODEL_FLAG_DISABLE_PREFIX_CACHE;

    qsa_1m_cfg.kv_codec = WARP_KV_CODEC_INT8;
    uint64_t qsa_swa_pages = 0ULL;
    uint64_t qsa_int8_pages = 0ULL;
    const warp_feasibility_t f_qsa_int8 = MemoryGovernorCore::evaluate_feasibility(
        q4, b96_qsa, &qsa_1m_cfg, &qsa_swa_pages, &qsa_int8_pages);
    ASSERT_EQ(f_qsa_int8.feasible, 1U);
    EXPECT_EQ(qsa_swa_pages, 0ULL);
    const uint64_t oracle_int8_req_pages =
        qsa::compute_qsa_kv_vmm_pages(qsa_int8_cfg, 10U, 1048576ULL, 1U);
    EXPECT_EQ(qsa_int8_pages, oracle_int8_req_pages + 2ULL);
    EXPECT_EQ(f_qsa_int8.vram_kv_budget_bytes,
              qsa::compute_qsa_kv_vram_bytes(qsa_int8_cfg, 10U, 1048576ULL, 1U) +
                  (2ULL * kVmmPageBytes));

    qsa_1m_cfg.kv_codec = WARP_KV_CODEC_NVFP4_FWHT256;
    uint64_t qsa_fp4_pages = 0ULL;
    const warp_feasibility_t f_qsa_fp4 = MemoryGovernorCore::evaluate_feasibility(
        q4, b96_qsa, &qsa_1m_cfg, &qsa_swa_pages, &qsa_fp4_pages);
    ASSERT_EQ(f_qsa_fp4.feasible, 1U);
    EXPECT_EQ(qsa_swa_pages, 0ULL);
    const uint64_t oracle_fp4_req_pages =
        qsa::compute_qsa_kv_vmm_pages(qsa_fp4_cfg, 10U, 1048576ULL, 1U);
    EXPECT_EQ(qsa_fp4_pages, oracle_fp4_req_pages + 2ULL);
    EXPECT_EQ(f_qsa_fp4.vram_kv_budget_bytes,
              qsa::compute_qsa_kv_vram_bytes(qsa_fp4_cfg, 10U, 1048576ULL, 1U) +
                  (2ULL * kVmmPageBytes));

    // Verify 24 MiB persistent VA_Scratch overflow rejection (B=128, ctx=262144 on 96 GB GPU!).
    const BudgetSnapshot b96 = make_budget(94000ULL, 1376ULL, 128ULL, 64ULL);
    EXPECT_EQ(b96.persistent_scratch_capacity_bytes, kHighVramPersistentScratchBytes);
    EXPECT_EQ(b.persistent_scratch_capacity_bytes, kDefaultPersistentScratchBytes);
    warp_model_config_t overflow_cfg{};
    overflow_cfg.struct_size = sizeof(overflow_cfg);
    overflow_cfg.max_batch = 128U;
    overflow_cfg.max_context_tokens = 262144U;
    const uint64_t pers_bytes =
        MemoryGovernorCore::estimate_persistent_scratch_bytes(gemma, 128U, 262144U, 512U, 64U);
    EXPECT_GT(pers_bytes, b96.persistent_scratch_capacity_bytes);
    const warp_feasibility_t ov_f =
        MemoryGovernorCore::evaluate_feasibility(gemma, b96, &overflow_cfg);
    EXPECT_EQ(ov_f.feasible, 0U);
    EXPECT_EQ(ov_f.infeasible_reason, static_cast<uint32_t>(WARP_INFEASIBLE_PERSISTENT_SCRATCH));
    EXPECT_GT(ov_f.max_achievable_context_tokens, 0U);
    EXPECT_LT(ov_f.max_achievable_context_tokens, 262144U);

    // Native context overflow returns WARP_INFEASIBLE_CONTEXT_EXCEEDS_NATIVE.
    warp_model_config_t ctx_ov{};
    ctx_ov.struct_size = sizeof(ctx_ov);
    ctx_ov.max_batch = 1U;
    ctx_ov.max_context_tokens = gemma.native_context_tokens + 1U;
    const warp_feasibility_t ctx_f = MemoryGovernorCore::evaluate_feasibility(gemma, b96, &ctx_ov);
    EXPECT_EQ(ctx_f.feasible, 0U);
    EXPECT_EQ(ctx_f.infeasible_reason,
              static_cast<uint32_t>(WARP_INFEASIBLE_CONTEXT_EXCEEDS_NATIVE));
}

TEST(FeasibilityInspectTest, SafetensorsDirectoryReadoutFastPathAndNonReadout) {
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / "warp_test_feas_st_readout";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    ASSERT_TRUE(std::filesystem::create_directories(tmp_dir, ec));

    const nlohmann::json cfg_json = {
        {"model_type", "qwen3_5"},
        {"text_config",
         {
             {"vocab_size", 248320},
             {"hidden_size", 2560},
             {"num_hidden_layers", 32},
             {"num_attention_heads", 16},
             {"num_key_value_heads", 4},
             {"head_dim", 256},
             {"full_attention_interval", 4},
             {"linear_num_key_heads", 16},
             {"linear_num_value_heads", 32},
             {"linear_key_head_dim", 128},
             {"linear_value_head_dim", 128},
             {"linear_conv_kernel_dim", 4},
             {"max_position_embeddings", 262144},
             {"partial_rotary_factor", 0.25},
         }},
    };
    {
        std::ofstream ofs(tmp_dir / "config.json");
        ofs << cfg_json.dump(2);
    }
    {
        std::ofstream ofs(tmp_dir / "decision_config.json");
        ofs << R"({"codes":["A","B"],"token_ids":[32,33]})";
    }
    write_minimal_safetensors(tmp_dir / "model.safetensors",
                              {
                                  {"language_model.embed_tokens.weight", 8192ULL},
                                  {"language_model.layers.0.weight", 65536ULL},
                                  {"visual.patch_embed.weight", 131072ULL},
                                  {"model.visual.pos_embed.weight", 65536ULL},
                                  {"mtp.layers.0.weight", 65536ULL},
                                  {"language_model.lm_head.weight", 32768ULL},
                              });
    write_minimal_safetensors(tmp_dir / "readout.safetensors", {{"weight", 4096ULL}});

    const auto res = ModelFootprintSpec::from_path(tmp_dir);
    ASSERT_TRUE(res.ok()) << res.error;
    const ModelFootprintSpec& spec = *res.value;
    EXPECT_EQ(spec.arch_id, static_cast<uint32_t>(WarpArchId::QWEN3_5));
    EXPECT_TRUE(spec.stateless_readout);
    EXPECT_FALSE(spec.has_kv_cache());
    EXPECT_FALSE(spec.has_gdn_state());
    EXPECT_EQ(spec.default_priority, WARP_MODEL_PRIORITY_P0_SYSTEM1);
    EXPECT_EQ(spec.weights.pinned_embed_bytes, align_up_u64(8192ULL, kPageAlign4K));
    // Visual, MTP, and lm_head excluded; only layers.0 (65536) + readout (4096) aligned up to 2 MiB.
    EXPECT_EQ(spec.weights.vram_bytes, kVmmPageBytes);
    EXPECT_EQ(spec.vision.bytes, 0ULL);
    EXPECT_EQ(spec.vision.encoder_borrow_pages, 0U);
    EXPECT_EQ(spec.kv.global_layers, 8U);
    EXPECT_EQ(spec.gdn.layers, 24U);
    EXPECT_EQ(spec.kv.global_rotary_pairs, 32U);

    // Evaluate stateless readout -> 0 B persistent KV and 0 B persistent GDN, 4096 B graph_io_pinned,
    // and 0 B FP8 device scales for BF16 Safetensors dir (dev_scales_scratch_ is not allocated).
    EXPECT_FALSE(spec.uses_quantized_scales);
    const uint64_t st_staging =
        MemoryGovernorCore::estimate_pinned_staging_bytes(spec, 1U, 32768U, 512U);
    EXPECT_EQ(st_staging, kPageAlign4K);
    const uint64_t st_pers =
        MemoryGovernorCore::estimate_persistent_scratch_bytes(spec, 1U, 32768U, 512U);
    // 24L GDN FP32 params (24 * 2 * 256) + partial RoPE lo (256 * 32 * 8) + hi (128 * 32 * 8)
    const uint64_t expected_bf16_pers =
        (24ULL * 2ULL * 256ULL) + (256ULL * 32ULL * 8ULL) + (128ULL * 32ULL * 8ULL);
    EXPECT_EQ(st_pers, expected_bf16_pers);

    const BudgetSnapshot b = make_budget(14000ULL, 732ULL);
    const warp_feasibility_t f = MemoryGovernorCore::evaluate_feasibility(spec, b);
    EXPECT_EQ(f.feasible, 1U);
    EXPECT_EQ(f.vram_kv_budget_bytes, 0ULL);
    EXPECT_EQ(f.vram_gdn_bytes, 0ULL);
    EXPECT_EQ(f.vram_gdn_slot_bytes, 0ULL);
    EXPECT_EQ(f.pinned_ram_bytes, spec.weights.pinned_embed_bytes + kPageAlign4K);

    // Quantized .warp metadata for the same geometry adds (24*3 + 8*4 + 1) * 256 = 26880 B
    // FP8 device scales, and round-trips through warp_feasibility_model_spec_t unchanged in ABI.
    const nlohmann::json warp_meta = {
        {"arch", "qwen3_5"},
        {"pipeline", "A_system1"},
        {"readout_codes", nlohmann::json::array({"A", "B"})},
        {"hf_config", cfg_json},
        {"footprint", {{"dense", 65536}, {"embeddings", 8192}, {"readout", 4096}}},
    };
    const auto warp_res = ModelFootprintSpec::from_warp_meta_json(
        static_cast<uint32_t>(WarpArchId::QWEN3_5), warp_meta.dump());
    ASSERT_TRUE(warp_res.ok()) << warp_res.error;
    EXPECT_TRUE(warp_res.value->stateless_readout);
    EXPECT_TRUE(warp_res.value->uses_quantized_scales);
    const uint64_t warp_pers =
        MemoryGovernorCore::estimate_persistent_scratch_bytes(*warp_res.value, 1U, 32768U, 512U);
    EXPECT_EQ(warp_pers, expected_bf16_pers + (105ULL * 256ULL));
    EXPECT_EQ(MemoryGovernorCore::estimate_pinned_staging_bytes(*warp_res.value, 1U, 32768U, 512U),
              kPageAlign4K);

    // Verify C ABI round-trip preserves uses_quantized_scales for both BF16 dir and quantized .warp.
    const ModelFootprintSpec st_rt = ModelFootprintSpec::from_c(spec.to_c());
    EXPECT_TRUE(st_rt.stateless_readout);
    EXPECT_FALSE(st_rt.uses_quantized_scales);
    const ModelFootprintSpec warp_rt = ModelFootprintSpec::from_c(warp_res.value->to_c());
    EXPECT_TRUE(warp_rt.stateless_readout);
    EXPECT_TRUE(warp_rt.uses_quantized_scales);

    std::filesystem::remove_all(tmp_dir, ec);
}

// Independent clean-room binary-search oracle over single-context feasibility queries (Phase 13
// Gate D reference validating the pruned production O(1) analytical solver).
[[nodiscard]] uint32_t binary_search_reference_solver(const ModelFootprintSpec& spec,
                                                      const BudgetSnapshot& budget,
                                                      const warp_model_config_t& base_cfg,
                                                      uint32_t resolved_codec) {
    const uint32_t native_ctx =
        (spec.native_context_tokens > 0U) ? spec.native_context_tokens : 32768U;
    auto fits_at = [&](uint32_t ctx) -> bool {
        warp_model_config_t trial = base_cfg;
        trial.max_context_tokens = ctx;
        trial.kv_codec = resolved_codec;
        return MemoryGovernorCore::evaluate_feasibility(spec, budget, &trial).feasible != 0U;
    };
    if (native_ctx == 0U || !fits_at(1U)) {
        return 0U;
    }
    if (fits_at(native_ctx)) {
        return native_ctx;
    }
    uint32_t lo = 1U;
    uint32_t hi = native_ctx;
    while ((lo + 1U) < hi) {
        const uint32_t mid = lo + ((hi - lo) / 2U);
        if (fits_at(mid)) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

TEST(FeasibilityGateDTest, AnalyticalMatchesBinarySearchBitForBitAcrossSweep) {
    const std::vector<ModelFootprintSpec> specs = {
        make_gemma4_spec(),
        make_qwen4exp_qsa_spec(),
        []() {
            // SWA-only spec
            ModelFootprintSpec s = make_gemma4_spec();
            s.kv.global_layers = 0U;
            return s;
        }(),
        []() {
            // Global-only spec
            ModelFootprintSpec s = make_gemma4_spec();
            s.kv.swa_layers = 0U;
            return s;
        }(),
        []() {
            // Stateless readout spec
            ModelFootprintSpec s = make_gemma4_spec();
            s.stateless_readout = true;
            return s;
        }(),
    };

    const std::vector<uint64_t> vram_mibs = {7200ULL,  8200ULL,  9000ULL,  10000ULL,
                                             12000ULL, 15000ULL, 24000ULL, 90000ULL};
    const std::vector<uint32_t> batches = {1U, 2U, 4U, 8U, 32U};
    const std::vector<bool> prefix_flags = {true, false};

    int cases_checked = 0;
    for (const ModelFootprintSpec& spec : specs) {
        for (const uint64_t vmib : vram_mibs) {
            const BudgetSnapshot b = make_budget(vmib, 732ULL, 64ULL, 32ULL);
            for (const uint32_t batch : batches) {
                for (const bool pc : prefix_flags) {
                    warp_model_config_t cfg{};
                    cfg.struct_size = sizeof(cfg);
                    cfg.max_batch = batch;
                    cfg.max_context_tokens = 32768U;
                    cfg.flags = pc ? WARP_MODEL_FLAG_NONE : WARP_MODEL_FLAG_DISABLE_PREFIX_CACHE;

                    const warp_feasibility_t a =
                        MemoryGovernorCore::evaluate_feasibility(spec, b, &cfg);
                    const uint32_t oracle_max_ctx =
                        binary_search_reference_solver(spec, b, cfg, a.recommended_kv_codec);

                    ASSERT_EQ(a.max_achievable_context_tokens, oracle_max_ctx)
                        << "arch=" << spec.arch_id << " vmib=" << vmib << " B=" << batch
                        << " pc=" << pc;
                    ++cases_checked;
                }
            }
        }
    }
    EXPECT_GE(cases_checked, 200);
}

TEST(FeasibilityGateDTest, GoldenWarpFilesExactZeroDriftAndSubMillisecondBenchmark) {
    const std::filesystem::path repo_root(WARP_SOURCE_DIR);
    const std::filesystem::path p_gemma_tied = repo_root / ".warp_golden/gemma4:12b-it-qat.warp";
    const std::filesystem::path p_gemma_mxfp8 =
        repo_root / ".warp_golden/gemma4:12b-it-qat-mxfp8.warp";
    const std::filesystem::path p_pplx = repo_root / ".warp_golden/pplx-decider:4b.warp";

    const BudgetSnapshot b16 = make_budget(14856ULL, 732ULL, 64ULL, 32ULL);
    warp_model_config_t cfg{};
    cfg.struct_size = sizeof(cfg);
    cfg.max_batch = 4U;
    cfg.max_context_tokens = 32768U;

    auto bench_file = [&](const std::filesystem::path& path, const char* label) {
        if (!std::filesystem::is_regular_file(path)) {
            return;
        }
        // Cold pass (open + read meta + solve).
        const auto t_cold0 = std::chrono::steady_clock::now();
        const auto spec_res = ModelFootprintSpec::from_path(path);
        ASSERT_TRUE(spec_res.ok()) << spec_res.error;
        const warp_feasibility_t fa_cold =
            MemoryGovernorCore::evaluate_feasibility(*spec_res.value, b16, &cfg);
        const auto t_cold1 = std::chrono::steady_clock::now();

        const uint32_t oracle_max_ctx =
            binary_search_reference_solver(*spec_res.value, b16, cfg, fa_cold.recommended_kv_codec);
        EXPECT_EQ(fa_cold.max_achievable_context_tokens, oracle_max_ctx);

        // Warm pass (1000 solver iterations).
        constexpr int kWarmIters = 1000;
        const auto t_warm0 = std::chrono::steady_clock::now();
        uint64_t sink = 0ULL;
        for (int i = 0; i < kWarmIters; ++i) {
            sink += MemoryGovernorCore::evaluate_feasibility(*spec_res.value, b16, &cfg)
                        .max_achievable_context_tokens;
        }
        const auto t_warm1 = std::chrono::steady_clock::now();
        EXPECT_EQ(sink, static_cast<uint64_t>(oracle_max_ctx) * kWarmIters);

        const double cold_us = std::chrono::duration<double, std::micro>(t_cold1 - t_cold0).count();
        const double warm_us =
            std::chrono::duration<double, std::micro>(t_warm1 - t_warm0).count() / kWarmIters;

        std::cout << "[Gate D] " << label << ": cold=" << cold_us << " us, warm=" << warm_us
                  << " us, max_ctx=" << fa_cold.max_achievable_context_tokens << "\n";

        EXPECT_LT(warm_us, 1000.0);
    };

    if (std::filesystem::is_regular_file(p_gemma_mxfp8)) {
        const auto s = ModelFootprintSpec::from_path(p_gemma_mxfp8);
        ASSERT_TRUE(s.ok());
        EXPECT_EQ(s.value->weights.vram_bytes, 7172259840ULL);
        EXPECT_EQ(s.value->weights.pinned_embed_bytes, 2013265920ULL);
        EXPECT_EQ(s.value->weights.vram_tied_bf16_bytes, 8147435520ULL);
        EXPECT_EQ(s.value->effective_vram_weights_bytes(WARP_MODEL_FLAG_FORCE_TIED_BF16_LM_HEAD),
                  8147435520ULL);
        EXPECT_EQ(s.value->effective_pinned_embed_bytes(WARP_MODEL_FLAG_FORCE_TIED_BF16_LM_HEAD),
                  0ULL);
        bench_file(p_gemma_mxfp8, "gemma4:12b-it-qat-mxfp8.warp");
    }
    if (std::filesystem::is_regular_file(p_gemma_tied)) {
        const auto s = ModelFootprintSpec::from_path(p_gemma_tied);
        ASSERT_TRUE(s.ok());
        EXPECT_EQ(s.value->weights.vram_bytes, 8147435520ULL);
        EXPECT_EQ(s.value->weights.pinned_embed_bytes, 0ULL);
        bench_file(p_gemma_tied, "gemma4:12b-it-qat.warp");
    }
    if (std::filesystem::is_regular_file(p_pplx)) {
        const auto s = ModelFootprintSpec::from_path(p_pplx);
        ASSERT_TRUE(s.ok());
        EXPECT_EQ(s.value->weights.vram_bytes, 2585788416ULL);
        EXPECT_EQ(s.value->weights.pinned_embed_bytes, 1271398400ULL);
        EXPECT_TRUE(s.value->stateless_readout);
        EXPECT_TRUE(s.value->uses_quantized_scales);
        EXPECT_EQ(s.value->default_priority, WARP_MODEL_PRIORITY_P0_SYSTEM1);
        EXPECT_EQ(MemoryGovernorCore::estimate_pinned_staging_bytes(*s.value, 1U, 32768U, 512U),
                  kPageAlign4K);
        const warp_feasibility_t pf = MemoryGovernorCore::evaluate_feasibility(*s.value, b16);
        EXPECT_EQ(pf.pinned_ram_bytes, s.value->weights.pinned_embed_bytes + kPageAlign4K);
        bench_file(p_pplx, "pplx-decider:4b.warp");
    }
}

TEST(FeasibilityC99ShimTest, ValidationNullableConfigAndRoundTrip) {
    warp_feasibility_model_spec_t bad_spec{};
    bad_spec.struct_size = static_cast<uint32_t>(sizeof(bad_spec) - 1U);
    EXPECT_EQ(warp_feasibility_inspect_path("/tmp/x.warp", &bad_spec), WARP_ERR_STRUCT_SIZE);

    warp_feasibility_model_spec_t spec{};
    spec.struct_size = static_cast<uint32_t>(sizeof(spec));
    EXPECT_EQ(warp_feasibility_inspect_path(nullptr, &spec), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(warp_feasibility_inspect_path("", &spec), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(warp_feasibility_inspect_path("/nonexistent_warp_file_12345.warp", &spec),
              WARP_ERR_NOT_FOUND);
    EXPECT_EQ(warp_feasibility_inspect_path("/dev/null", &spec), WARP_ERR_IO);

    {
        const std::filesystem::path bad_warp =
            std::filesystem::temp_directory_path() / "warp_bad_feasibility_shim.warp";
        {
            std::ofstream ofs(bad_warp, std::ios::binary | std::ios::trunc);
            ofs << "not-a-warp-file";
        }
        EXPECT_EQ(warp_feasibility_inspect_path(bad_warp.c_str(), &spec), WARP_ERR_FORMAT);
        std::error_code ec;
        std::filesystem::remove(bad_warp, ec);
    }

    warp_prober_result_t prober{};
    prober.struct_size = static_cast<uint32_t>(sizeof(prober));
    prober.sm_count = 36U;
    prober.tier = static_cast<uint32_t>(WARP_TIER_16G);
    prober.vram_total_bytes = mib(15852ULL);
    prober.vram_free_bytes = mib(15200ULL);
    prober.vram_usable_bytes = mib(14856ULL);
    prober.va_scratch_bytes = kVaScratchBytes;
    prober.cuda_graphs_pool_bytes = mib(476ULL);
    prober.cublaslt_workspaces_bytes = mib(32ULL);
    prober.base_runtime_overhead_bytes = mib(732ULL);
    prober.vram_budget_for_arenas_bytes = mib(14856ULL - 732ULL);
    prober.effective_host_avail_bytes = gib(48ULL);
    prober.max_pinned_ram_budget_bytes = gib(24ULL);

    warp_feasibility_budget_t budget{};
    EXPECT_EQ(warp_feasibility_budget_from_prober(nullptr, &budget), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(warp_feasibility_budget_from_prober(&prober, &budget), WARP_ERR_STRUCT_SIZE);
    budget.struct_size = static_cast<uint32_t>(sizeof(budget));
    ASSERT_EQ(warp_feasibility_budget_from_prober(&prober, &budget), WARP_OK);
    EXPECT_EQ(budget.base_runtime_overhead_bytes, mib(732ULL));

    spec = make_gemma4_spec().to_c();
    warp_feasibility_t out{};

    EXPECT_EQ(warp_feasibility_evaluate(nullptr, &budget, nullptr, &out), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(warp_feasibility_evaluate(&bad_spec, &budget, nullptr, &out), WARP_ERR_STRUCT_SIZE);

    // req_cfg == nullptr allowed.
    ASSERT_EQ(warp_feasibility_evaluate(&spec, &budget, nullptr, &out), WARP_OK);
    EXPECT_EQ(out.feasible, 1U);

    // req_cfg with model_id == nullptr and model_path == nullptr allowed.
    warp_model_config_t cfg{};
    EXPECT_EQ(warp_feasibility_evaluate(&spec, &budget, &cfg, &out), WARP_ERR_STRUCT_SIZE);
    cfg.struct_size = static_cast<uint32_t>(sizeof(cfg));
    cfg.model_id = nullptr;
    cfg.model_path = nullptr;
    cfg.max_batch = 2U;
    cfg.max_context_tokens = 16384U;
    ASSERT_EQ(warp_feasibility_evaluate(&spec, &budget, &cfg, &out), WARP_OK);
    EXPECT_EQ(out.feasible, 1U);
    EXPECT_GT(out.vram_kv_budget_bytes, 0ULL);

    // Invalid enum returns WARP_ERR_INVALID_ARG.
    cfg.kv_codec = 99U;
    EXPECT_EQ(warp_feasibility_evaluate(&spec, &budget, &cfg, &out), WARP_ERR_INVALID_ARG);
}

TEST(FeasibilityRamParkedTest, ContextValidationMemlockSoftDegradationAndRetainedResources) {
    const ModelFootprintSpec gemma = make_gemma4_spec();
    BudgetSnapshot b = make_budget(15000ULL, 732ULL, 48ULL, 24ULL);

    warp_model_config_t cfg{};
    cfg.struct_size = sizeof(cfg);
    cfg.max_batch = 2U;
    cfg.max_context_tokens = 32768U;
    cfg.target_residency = WARP_TARGET_RESIDENCY_RAM_PARKED;

    // 1. req_ctx > native_ctx MUST be rejected with WARP_INFEASIBLE_CONTEXT_EXCEEDS_NATIVE even
    //    when target_residency == RAM_PARKED.
    warp_model_config_t bad_ctx = cfg;
    bad_ctx.max_context_tokens = gemma.native_context_tokens + 1U;
    const warp_feasibility_t bad_f = MemoryGovernorCore::evaluate_feasibility(gemma, b, &bad_ctx);
    EXPECT_EQ(bad_f.feasible, 0U);
    EXPECT_EQ(bad_f.infeasible_reason,
              static_cast<uint32_t>(WARP_INFEASIBLE_CONTEXT_EXCEEDS_NATIVE));

    // 2. Sufficient RLIMIT_MEMLOCK locks full weights_vram with 0 extra unlocked host RAM, and
    //    pinned_ram_bytes includes retained pinned_staging_bytes.
    const uint64_t expected_staging =
        MemoryGovernorCore::estimate_pinned_staging_bytes(gemma, 2U, 32768U, 512U);
    EXPECT_GT(expected_staging, 0ULL);
    b.host.rlimit_memlock_remaining_bytes = gemma.weights.vram_bytes;
    const warp_feasibility_t mlock_f = MemoryGovernorCore::evaluate_feasibility(gemma, b, &cfg);
    EXPECT_EQ(mlock_f.feasible, 1U);
    EXPECT_EQ(mlock_f.vram_weights_bytes, 0ULL);
    EXPECT_EQ(mlock_f.host_mlocked_bytes, gemma.weights.vram_bytes);
    EXPECT_EQ(mlock_f.host_ram_bytes, gemma.weights.host_ram_bytes);
    EXPECT_EQ(mlock_f.pinned_ram_bytes, gemma.weights.pinned_embed_bytes + expected_staging);
    EXPECT_EQ(mlock_f.vram_mmu_overhead_bytes,
              pinned_mmu_vram_overhead_bytes(gemma.weights.pinned_embed_bytes + expected_staging));

    // 3. RLIMIT_MEMLOCK below weights_vram matches HostPinnedBudgetTracker::reserve_mlocked
    //    all-or-nothing soft degradation: 0 B mlocked, full weights_vram in host_ram_bytes.
    b.host.rlimit_memlock_remaining_bytes = gemma.weights.vram_bytes - kPageAlign4K;
    const warp_feasibility_t degraded_f = MemoryGovernorCore::evaluate_feasibility(gemma, b, &cfg);
    EXPECT_EQ(degraded_f.feasible, 1U);
    EXPECT_EQ(degraded_f.host_mlocked_bytes, 0ULL);
    EXPECT_EQ(degraded_f.host_ram_bytes, gemma.weights.host_ram_bytes + gemma.weights.vram_bytes);
    EXPECT_EQ(degraded_f.ram_deficit_bytes, 0ULL);

    // 4. Retained persistent scratch overflow is caught even for RAM_PARKED.
    BudgetSnapshot tight_scratch = b;
    const uint64_t expected_pers =
        MemoryGovernorCore::estimate_persistent_scratch_bytes(gemma, 2U, 32768U, 512U);
    tight_scratch.persistent_scratch_used_bytes =
        tight_scratch.persistent_scratch_capacity_bytes - (expected_pers / 2ULL);
    const warp_feasibility_t pers_f =
        MemoryGovernorCore::evaluate_feasibility(gemma, tight_scratch, &cfg);
    EXPECT_EQ(pers_f.feasible, 0U);
    EXPECT_EQ(pers_f.infeasible_reason, static_cast<uint32_t>(WARP_INFEASIBLE_PERSISTENT_SCRATCH));
}

TEST(FeasibilityCodecAndSpeculativeTest, CodecAwarePersistentScratchAndPinnedStagingEstimators) {
    const ModelFootprintSpec q4 = make_qwen4exp_qsa_spec();
    const uint64_t int8_pers = MemoryGovernorCore::estimate_persistent_scratch_bytes(
        q4, 4U, 262144U, 512U, 64U, WARP_KV_CODEC_INT8);
    const uint64_t fp4_pers = MemoryGovernorCore::estimate_persistent_scratch_bytes(
        q4, 4U, 262144U, 512U, 64U, WARP_KV_CODEC_NVFP4_FWHT256);
    const uint64_t int8_stage = MemoryGovernorCore::estimate_pinned_staging_bytes(
        q4, 4U, 262144U, 512U, WARP_KV_CODEC_INT8);
    const uint64_t fp4_stage = MemoryGovernorCore::estimate_pinned_staging_bytes(
        q4, 4U, 262144U, 512U, WARP_KV_CODEC_NVFP4_FWHT256);

    EXPECT_LT(fp4_pers, int8_pers);
    EXPECT_LT(fp4_stage, int8_stage);

    const BudgetSnapshot b96 = make_budget(94000ULL, 1376ULL, 128ULL, 64ULL);
    warp_model_config_t cfg{};
    cfg.struct_size = sizeof(cfg);
    cfg.max_batch = 4U;
    cfg.max_context_tokens = 262144U;
    cfg.flags = WARP_MODEL_FLAG_DISABLE_PREFIX_CACHE;
    cfg.kv_codec = WARP_KV_CODEC_NVFP4_FWHT256;
    const warp_feasibility_t fp4_f = MemoryGovernorCore::evaluate_feasibility(q4, b96, &cfg);
    EXPECT_EQ(fp4_f.feasible, 1U);
    EXPECT_EQ(fp4_f.pinned_ram_bytes, fp4_stage);
}

[[nodiscard]] ModelFootprintSpec make_elastic_moe_26b_spec() noexcept {
    ModelFootprintSpec s{};
    s.arch_id = static_cast<uint32_t>(WarpArchId::GEMMA4);
    s.pipeline_kind = WARP_PIPELINE_A;
    s.kv_codec_mask = WARP_KV_CODEC_MASK_BF16;
    s.supported_speculative_mask = WARP_SPEC_MASK_NONE;
    s.default_priority = WARP_MODEL_PRIORITY_P1;
    s.native_context_tokens = 262144U;
    s.vocab_size = 262144U;
    s.hidden_size = 2816U;
    s.kv.swa_layers = 25U;
    s.kv.global_layers = 5U;
    s.kv.swa_kv_heads = 8U;
    s.kv.swa_head_dim = 256U;
    s.kv.swa_window_size = 1024U;
    s.kv.swa_rotary_pairs = 128U;
    s.kv.global_kv_heads = 2U;
    s.kv.global_head_dim = 512U;
    s.kv.global_k_eq_v = true;
    s.kv.global_rotary_pairs = 256U;
    s.default_max_batch = 4U;
    s.weights.vram_bytes = align_up_u64(mib(2336ULL), kVmmPageBytes); // 2.28 GiB fixed base
    s.moe.layers = 30U;
    s.moe.num_experts = 128U;
    s.moe.blob_stride_bytes = 3346432ULL; // 817 * 4096 B
    s.moe.vram_experts_bytes = round_up_u64(static_cast<uint64_t>(s.moe.layers) *
                                                s.moe.num_experts * s.moe.blob_stride_bytes,
                                            kVmmPageBytes); // ~11.97 GiB
    return s;
}

TEST(FeasibilityElasticMoETest, SixteenGHybridElasticTwentyFourToNinetySixGFullResidentAndBudget) {
    const ModelFootprintSpec moe = make_elastic_moe_26b_spec();

    // 1. 16 GB tier (14,856 MiB usable, 732 MiB overhead) @ B=4, ctx=32768 -> HYBRID_ELASTIC
    //    with VA_MoE in [8.15, 8.95] GiB, >= 1.0 GiB KV, and CudaPinned pinned/36 + pinned/512!
    const BudgetSnapshot b16 = make_budget(14856ULL, 732ULL, 48ULL, 24ULL);
    warp_model_config_t cfg{};
    cfg.struct_size = static_cast<uint32_t>(sizeof(cfg));
    cfg.max_batch = 4U;
    cfg.max_context_tokens = 32768U;
    cfg.max_chunk_tokens = 512U;

    const warp_feasibility_t f16 = MemoryGovernorCore::evaluate_feasibility(moe, b16, &cfg);
    EXPECT_EQ(f16.feasible, 1U);
    EXPECT_EQ(f16.recommended_profile, static_cast<uint32_t>(WARP_PROFILE_HYBRID_ELASTIC));
    EXPECT_EQ(f16.vram_weights_bytes, moe.weights.vram_bytes);
    EXPECT_EQ(f16.vram_moe_budget_bytes % kVmmPageBytes, 0ULL);
    EXPECT_GE(f16.vram_moe_budget_bytes, static_cast<uint64_t>(8.15 * static_cast<double>(kGiB)));
    EXPECT_LE(f16.vram_moe_budget_bytes, static_cast<uint64_t>(8.95 * static_cast<double>(kGiB)));
    EXPECT_GE(f16.vram_kv_budget_bytes, kGiB);
    EXPECT_GE(f16.pinned_ram_bytes, moe.moe.vram_experts_bytes);
    EXPECT_EQ(f16.pinned_driver_ram_overhead_bytes,
              pinned_driver_ram_overhead_bytes(f16.pinned_ram_bytes));
    EXPECT_EQ(f16.vram_mmu_overhead_bytes, pinned_mmu_vram_overhead_bytes(f16.pinned_ram_bytes));
    EXPECT_EQ(f16.vram_total_required_bytes, f16.vram_weights_bytes + f16.vram_moe_budget_bytes +
                                                 f16.vram_kv_budget_bytes + f16.vram_gdn_bytes +
                                                 f16.vram_runtime_overhead_bytes +
                                                 f16.vram_mmu_overhead_bytes);
    EXPECT_EQ(f16.vram_deficit_bytes, 0ULL);
    EXPECT_EQ(f16.ram_deficit_bytes, 0ULL);

    // 1b. Tighter 16 GB desktop with small requested KV (< 1.0 GiB @ B=1, ctx=32768) still reserves
    //     >= 1.0 GiB KV headroom!
    warp_model_config_t cfg_b1 = cfg;
    cfg_b1.max_batch = 1U;
    const warp_feasibility_t f16_b1 = MemoryGovernorCore::evaluate_feasibility(moe, b16, &cfg_b1);
    EXPECT_EQ(f16_b1.feasible, 1U);
    EXPECT_EQ(f16_b1.recommended_profile, static_cast<uint32_t>(WARP_PROFILE_HYBRID_ELASTIC));
    const uint64_t non_kv_vram = f16_b1.vram_weights_bytes + f16_b1.vram_moe_budget_bytes +
                                 f16_b1.vram_gdn_bytes + f16_b1.vram_runtime_overhead_bytes +
                                 f16_b1.vram_mmu_overhead_bytes;
    EXPECT_GE(sat_sub_u64(f16_b1.vram_available_bytes, non_kv_vram), kGiB);

    // 1c. Insufficient host pinned RAM (< 11.97 GiB + driver overhead) fails cleanly.
    const BudgetSnapshot b16_tight_pin = make_budget(14856ULL, 732ULL, 48ULL, 8ULL);
    const warp_feasibility_t f16_pin_fail =
        MemoryGovernorCore::evaluate_feasibility(moe, b16_tight_pin, &cfg);
    EXPECT_EQ(f16_pin_fail.feasible, 0U);
    EXPECT_EQ(f16_pin_fail.infeasible_reason,
              static_cast<uint32_t>(WARP_INFEASIBLE_HOST_PINNED_BUDGET));
    EXPECT_GT(f16_pin_fail.ram_deficit_bytes, 0ULL);

    // 2. 24 GB - 96 GB tiers -> FULL_RESIDENT with 0 B host expert mirror!
    for (const uint64_t usable_mib : {22000ULL, 30000ULL, 46000ULL, 92000ULL}) {
        const BudgetSnapshot b_hi = make_budget(usable_mib, 1272ULL, 64ULL, 32ULL);
        const warp_feasibility_t f_hi = MemoryGovernorCore::evaluate_feasibility(moe, b_hi, &cfg);
        EXPECT_EQ(f_hi.feasible, 1U) << "usable_mib=" << usable_mib;
        EXPECT_EQ(f_hi.recommended_profile, static_cast<uint32_t>(WARP_PROFILE_FULL_RESIDENT));
        EXPECT_EQ(f_hi.vram_moe_budget_bytes, moe.moe.vram_experts_bytes);
        EXPECT_LT(f_hi.pinned_ram_bytes, mib(64ULL)); // Staging only, 0 B expert mirror!
    }

    // 3. Explicit moe_vram_budget_bytes on 24 GB forces HYBRID_ELASTIC at exact 2 MiB-aligned cap.
    const BudgetSnapshot b24 = make_budget(22000ULL, 1026ULL, 64ULL, 32ULL);
    warp_model_config_t explicit_cfg = cfg;
    explicit_cfg.moe_vram_budget_bytes = gib(6ULL);
    const warp_feasibility_t f_exp =
        MemoryGovernorCore::evaluate_feasibility(moe, b24, &explicit_cfg);
    EXPECT_EQ(f_exp.feasible, 1U);
    EXPECT_EQ(f_exp.recommended_profile, static_cast<uint32_t>(WARP_PROFILE_HYBRID_ELASTIC));
    EXPECT_EQ(f_exp.vram_moe_budget_bytes, gib(6ULL));
    EXPECT_GE(f_exp.pinned_ram_bytes, moe.moe.vram_experts_bytes);

    // Negative control: explicit moe_vram_budget_bytes < align_up_2m(blob_stride) (= 4 MiB) fails!
    warp_model_config_t too_small_cfg = cfg;
    too_small_cfg.moe_vram_budget_bytes = mib(2ULL);
    const warp_feasibility_t f_small =
        MemoryGovernorCore::evaluate_feasibility(moe, b24, &too_small_cfg);
    EXPECT_EQ(f_small.feasible, 0U);
    EXPECT_EQ(f_small.infeasible_reason, static_cast<uint32_t>(WARP_INFEASIBLE_VRAM_BUDGET));
    EXPECT_GE(f_small.vram_deficit_bytes, mib(2ULL));
    EXPECT_EQ(f_small.max_achievable_context_tokens, 0U);

    // 4. Analytical max_achievable_context_tokens matches binary search oracle bit-for-bit on MoE.
    EXPECT_EQ(f16.max_achievable_context_tokens,
              binary_search_reference_solver(moe, b16, cfg, f16.recommended_kv_codec));
    EXPECT_EQ(f_exp.max_achievable_context_tokens,
              binary_search_reference_solver(moe, b24, explicit_cfg, f_exp.recommended_kv_codec));

    // 5. RAM_PARKED on HYBRID_ELASTIC MoE does not double-park experts into HostMlocked.
    warp_model_config_t park_cfg = cfg;
    park_cfg.target_residency = WARP_TARGET_RESIDENCY_RAM_PARKED;
    const warp_feasibility_t f_park = MemoryGovernorCore::evaluate_feasibility(moe, b16, &park_cfg);
    EXPECT_EQ(f_park.feasible, 1U);
    EXPECT_EQ(f_park.vram_moe_budget_bytes, 0ULL);
    EXPECT_EQ(f_park.host_mlocked_bytes, moe.weights.vram_bytes);
    EXPECT_GE(f_park.pinned_ram_bytes, moe.moe.vram_experts_bytes);

    // 6. C-ABI round-trip preserves all 4 MoE spec fields.
    const ModelFootprintSpec rt = ModelFootprintSpec::from_c(moe.to_c());
    EXPECT_EQ(rt.moe.vram_experts_bytes, moe.moe.vram_experts_bytes);
    EXPECT_EQ(rt.moe.layers, moe.moe.layers);
    EXPECT_EQ(rt.moe.num_experts, moe.moe.num_experts);
    EXPECT_EQ(rt.moe.blob_stride_bytes, moe.moe.blob_stride_bytes);

    // 7. Exact 26B MoE persistent scratch metadata accounting (2,129,920 B = 2.03125 MiB):
    //    d_expert_slot (15360) + d_online_counts (15360) + d_stream_ptrs[2] (2048) +
    //    d_tma_bank[2] (131072) + d_tma_slots (1966080).
    ModelFootprintSpec non_moe = moe;
    non_moe.moe = MoeSpec{};
    const uint64_t moe_pers =
        MemoryGovernorCore::estimate_persistent_scratch_bytes(moe, 4U, 32768U, 512U, 64U);
    const uint64_t non_moe_pers =
        MemoryGovernorCore::estimate_persistent_scratch_bytes(non_moe, 4U, 32768U, 512U, 64U);
    EXPECT_EQ(moe_pers - non_moe_pers, 2129920ULL);
}

TEST(FeasibilityElasticMoETest, AutoMoeTightPinnedHostRecommendsFullResidentAndB1Fallback) {
    const ModelFootprintSpec moe = make_elastic_moe_26b_spec();

    // 1. Tight-pinned host (8 GiB < 11.97 GiB experts) on ~17.5 GiB usable VRAM:
    //    FULL_RESIDENT fits smaller context (full_ctx > 0) while requested B=4, ctx=262144 exceeds
    //    VRAM and HYBRID_ELASTIC fails host pinned budget (hybrid_ctx == 0).
    //    MUST report recommended_profile == FULL_RESIDENT with FULL_RESIDENT's VRAM deficit!
    const BudgetSnapshot b_tight_pin = make_budget(17500ULL, 732ULL, 48ULL, 8ULL);
    warp_model_config_t cfg{};
    cfg.struct_size = static_cast<uint32_t>(sizeof(cfg));
    cfg.max_batch = 4U;
    cfg.max_context_tokens = 262144U;
    cfg.max_chunk_tokens = 512U;

    const warp_feasibility_t f = MemoryGovernorCore::evaluate_feasibility(moe, b_tight_pin, &cfg);
    EXPECT_EQ(f.feasible, 0U);
    EXPECT_EQ(f.recommended_profile, static_cast<uint32_t>(WARP_PROFILE_FULL_RESIDENT));
    EXPECT_EQ(f.infeasible_reason, static_cast<uint32_t>(WARP_INFEASIBLE_VRAM_BUDGET));
    EXPECT_GT(f.vram_deficit_bytes, 0ULL);
    EXPECT_EQ(f.ram_deficit_bytes, 0ULL);
    EXPECT_GT(f.max_achievable_context_tokens, 0U);
    EXPECT_EQ(f.recommended_residency, static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE));
    EXPECT_EQ(f.recommended_max_batch, 4U);
    EXPECT_EQ(f.recommended_context_tokens, f.max_achievable_context_tokens);

    warp_model_config_t rec_cfg = cfg;
    rec_cfg.max_context_tokens = f.recommended_context_tokens;
    const warp_feasibility_t f_rec =
        MemoryGovernorCore::evaluate_feasibility(moe, b_tight_pin, &rec_cfg);
    EXPECT_EQ(f_rec.feasible, 1U);
    EXPECT_EQ(f_rec.recommended_profile, static_cast<uint32_t>(WARP_PROFILE_FULL_RESIDENT));

    // 2. B=1 recommendation fallback tries BOTH FULL_RESIDENT and HYBRID_ELASTIC:
    //    With GDN state, B=4 fails FULL_RESIDENT VRAM even at ctx=1 (full_ctx == 0) AND tight
    //    pinned RAM blocks HYBRID_ELASTIC at all batches (hybrid_ctx == 0), while B=1 FULL_RESIDENT
    //    fits cleanly!
    ModelFootprintSpec moe_gdn = moe;
    moe_gdn.kv = make_qwen4exp_qsa_spec().kv;
    moe_gdn.gdn = make_qwen4exp_qsa_spec().gdn;

    const gdn::GdnConfig gdn_cfg{
        .n_k_heads = static_cast<int>(moe_gdn.gdn.k_heads),
        .n_v_heads = static_cast<int>(moe_gdn.gdn.v_heads),
        .head_k_dim = static_cast<int>(moe_gdn.gdn.head_dim),
        .head_v_dim = static_cast<int>(moe_gdn.gdn.head_dim),
        .conv_kernel = static_cast<int>(moe_gdn.gdn.conv_kernel),
    };
    const uint64_t gdn_b1 =
        gdn::gdn_vram_bytes(static_cast<int>(moe_gdn.gdn.layers), 1, 0, gdn_cfg);
    const uint64_t gdn_b4 =
        gdn::gdn_vram_bytes(static_cast<int>(moe_gdn.gdn.layers), 4, 0, gdn_cfg);
    ASSERT_GT(gdn_b4, gdn_b1 + mib(128ULL));

    const uint64_t arena_target_bytes =
        moe_gdn.weights.vram_bytes + moe_gdn.moe.vram_experts_bytes + gdn_b1 + mib(128ULL);
    const uint64_t overhead_mib = 732ULL;
    const uint64_t usable_mib = (arena_target_bytes / kMiB) + overhead_mib;
    const BudgetSnapshot b_b1_only = make_budget(usable_mib, overhead_mib, 48ULL, 8ULL);

    warp_model_config_t cfg_gdn{};
    cfg_gdn.struct_size = static_cast<uint32_t>(sizeof(cfg_gdn));
    cfg_gdn.max_batch = 4U;
    cfg_gdn.max_context_tokens = 32768U;
    cfg_gdn.max_chunk_tokens = 512U;
    cfg_gdn.flags = WARP_MODEL_FLAG_DISABLE_PREFIX_CACHE;

    const warp_feasibility_t f_b4 =
        MemoryGovernorCore::evaluate_feasibility(moe_gdn, b_b1_only, &cfg_gdn);
    EXPECT_EQ(f_b4.feasible, 0U);
    EXPECT_EQ(f_b4.max_achievable_context_tokens, 0U);
    EXPECT_EQ(f_b4.recommended_residency, static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE));
    EXPECT_EQ(f_b4.recommended_max_batch, 1U);
    EXPECT_EQ(f_b4.recommended_profile, static_cast<uint32_t>(WARP_PROFILE_FULL_RESIDENT));
    EXPECT_GT(f_b4.recommended_context_tokens, 0U);

    warp_model_config_t cfg_b1_rec = cfg_gdn;
    cfg_b1_rec.max_batch = f_b4.recommended_max_batch;
    cfg_b1_rec.max_context_tokens = f_b4.recommended_context_tokens;
    const warp_feasibility_t f_b1_ok =
        MemoryGovernorCore::evaluate_feasibility(moe_gdn, b_b1_only, &cfg_b1_rec);
    EXPECT_EQ(f_b1_ok.feasible, 1U);
    EXPECT_EQ(f_b1_ok.recommended_profile, static_cast<uint32_t>(WARP_PROFILE_FULL_RESIDENT));
}

TEST(FeasibilityElasticMoETest, InspectWarpFileParsesExpertsSectionAndExpertsLayout) {
    const std::filesystem::path tmp_warp =
        std::filesystem::temp_directory_path() / "warp_test_feas_moe_inspect.warp";
    std::error_code ec;
    std::filesystem::remove(tmp_warp, ec);

    const auto layout_res = compute_moe_blob_layout(MoeBlobLayoutSpec{
        .codec = WarpCodec::INT4_SYM_G32,
        .activation = MoeActivation::GeGlu,
        .router_policy = MoeRouterPolicy::PreNormScaledSoftmax,
        .num_layers = 2U,
        .num_experts = 4U,
        .top_k = 2U,
        .hidden_size = 256U,
        .intermediate_size = 128U,
        .norm_topk_prob = true,
    });
    ASSERT_TRUE(layout_res.ok()) << layout_res.error;
    const MoeExpertBlobLayout& layout = *layout_res.value;
    const std::string layout_json = serialize_moe_layout_json(layout);

    const nlohmann::json meta = {
        {"arch", "gemma4"},
        {"pipeline", "A"},
        {"embed_placement", "vram"},
        {"hf_config",
         {
             {"model_type", "gemma4"},
             {"vocab_size", 4096},
             {"hidden_size", 256},
             {"num_hidden_layers", 2},
             {"num_attention_heads", 4},
             {"num_key_value_heads", 2},
             {"head_dim", 64},
             {"max_position_embeddings", 32768},
         }},
        {"footprint",
         {
             {"dense", 4096},
             {"experts", layout.total_experts_bytes},
         }},
    };
    const std::string meta_str = meta.dump();
    const std::vector<std::byte> dense_payload(4096U, std::byte{0x11});
    const std::vector<std::byte> experts_payload(static_cast<size_t>(layout.total_experts_bytes),
                                                 std::byte{0x22});

    {
        auto writer_res = WarpWriter::create(tmp_warp, WarpArchId::GEMMA4);
        ASSERT_TRUE(writer_res.ok()) << writer_res.error;
        WarpWriter& w = *writer_res.value;
        ASSERT_TRUE(
            w.write_section("meta", kWarpAlign4K,
                            std::as_bytes(std::span<const char>(meta_str.data(), meta_str.size())))
                .ok());
        ASSERT_TRUE(w.write_section(kSectionExpertsLayout, kWarpAlign4K,
                                    std::as_bytes(std::span<const char>(layout_json.data(),
                                                                        layout_json.size())))
                        .ok());
        ASSERT_TRUE(w.write_section("dense", kWarpAlign2M, dense_payload).ok());
        ASSERT_TRUE(w.write_section(kSectionExperts, kWarpAlign2M, experts_payload).ok());
        ASSERT_TRUE(w.finalize().ok());
    }

    warp_feasibility_model_spec_t c_spec{};
    c_spec.struct_size = static_cast<uint32_t>(sizeof(c_spec));
    ASSERT_EQ(warp_feasibility_inspect_path(tmp_warp.c_str(), &c_spec), WARP_OK);
    EXPECT_EQ(c_spec.vram_weights_bytes, kVmmPageBytes); // Fixed dense only!
    EXPECT_EQ(c_spec.vram_experts_bytes, round_up_u64(layout.total_experts_bytes, kVmmPageBytes));
    EXPECT_EQ(c_spec.moe_layers, layout.num_layers);
    EXPECT_EQ(c_spec.moe_num_experts, layout.num_experts);
    EXPECT_EQ(c_spec.moe_blob_stride_bytes, layout.blob_stride_bytes);
    EXPECT_EQ(c_spec.vram_drafter_bytes, 0ULL);

    std::filesystem::remove(tmp_warp, ec);
}

TEST(FeasibilityDrafterMtpTest, InspectsDrafterExcludesUnknownAlign2MAndChargesOnlyWhenEnabled) {
    const std::filesystem::path tmp_warp =
        std::filesystem::temp_directory_path() / "warp_test_feas_drafter_mtp.warp";
    std::error_code ec;
    std::filesystem::remove(tmp_warp, ec);

    // Build a .warp containing dense (4 KiB -> 2 MiB), drafter/mtp (3 MiB -> 4 MiB), vision
    // (16 MiB), AND an unknown ALIGN_2M section "audio" (8 MiB). inspect_warp_file() MUST
    // capture drafter/mtp into vram_drafter_bytes and vision into vision_bytes, and NEVER leak
    // vision or unknown ALIGN_2M sections into fixed VRAM!
    constexpr uint64_t kDrafterRawBytes = mib(3ULL);
    constexpr uint64_t kVisionRawBytes = mib(16ULL);
    constexpr uint64_t kAudioRawBytes = mib(8ULL);
    const nlohmann::json meta = {
        {"arch", "gemma4_unified"},
        {"pipeline", "A"},
        {"embed_placement", "vram"},
        {"capabilities",
         {
             {"chat", true},
             {"mtp", true},
             {"suffix_drafter", true},
             {"vision", true},
         }},
        {"hf_config",
         {
             {"model_type", "gemma4_unified"},
             {"vocab_size", 4096},
             {"hidden_size", 256},
             {"num_hidden_layers", 2},
             {"num_attention_heads", 4},
             {"num_key_value_heads", 2},
             {"head_dim", 64},
             {"max_position_embeddings", 32768},
             {"layer_types", {"sliding_attention", "full_attention"}},
         }},
        {"footprint",
         {
             {"dense", 4096},
             {std::string(kSectionDrafterMtp), kDrafterRawBytes},
             {"vision", kVisionRawBytes},
             {"audio", kAudioRawBytes},
         }},
    };
    const std::string meta_str = meta.dump();
    const std::vector<std::byte> dense_payload(4096U, std::byte{0x11});
    const std::vector<std::byte> drafter_payload(static_cast<size_t>(kDrafterRawBytes),
                                                 std::byte{0x22});
    const std::vector<std::byte> vision_payload(static_cast<size_t>(kVisionRawBytes),
                                                std::byte{0x33});
    const std::vector<std::byte> audio_payload(static_cast<size_t>(kAudioRawBytes),
                                               std::byte{0x44});

    {
        auto writer_res = WarpWriter::create(tmp_warp, WarpArchId::GEMMA4_UNIFIED);
        ASSERT_TRUE(writer_res.ok()) << writer_res.error;
        WarpWriter& w = *writer_res.value;
        ASSERT_TRUE(
            w.write_section("meta", kWarpAlign4K,
                            std::as_bytes(std::span<const char>(meta_str.data(), meta_str.size())))
                .ok());
        ASSERT_TRUE(w.write_section("dense", kWarpAlign2M, dense_payload).ok());
        ASSERT_TRUE(w.write_section(kSectionDrafterMtp, kWarpAlign2M, drafter_payload).ok());
        ASSERT_TRUE(w.write_section("vision", kWarpAlign2M, vision_payload).ok());
        ASSERT_TRUE(w.write_section("audio", kWarpAlign2M, audio_payload).ok());
        ASSERT_TRUE(w.finalize().ok());
    }

    warp_feasibility_model_spec_t c_spec{};
    c_spec.struct_size = static_cast<uint32_t>(sizeof(c_spec));
    ASSERT_EQ(warp_feasibility_inspect_path(tmp_warp.c_str(), &c_spec), WARP_OK);
    // Fixed dense only; excludes drafter/mtp, vision, and unknown ALIGN_2M ("audio") sections!
    EXPECT_EQ(c_spec.vram_weights_bytes, kVmmPageBytes);
    EXPECT_EQ(c_spec.vram_drafter_bytes, round_up_u64(kDrafterRawBytes, kVmmPageBytes));
    EXPECT_EQ(c_spec.vision_bytes, round_up_u64(kVisionRawBytes, kVmmPageBytes));
    EXPECT_EQ(c_spec.vision_encoder_borrow_pages, 180U);
    EXPECT_EQ(c_spec.supported_speculative_mask,
              WARP_SPEC_MASK_ENABLED | WARP_SPEC_MASK_SUFFIX_ONLY);

    const ModelFootprintSpec rt = ModelFootprintSpec::from_c(c_spec);
    EXPECT_EQ(rt.weights.vram_drafter_bytes, c_spec.vram_drafter_bytes);
    EXPECT_EQ(rt.vision.bytes, c_spec.vision_bytes);
    EXPECT_EQ(rt.vision.encoder_borrow_pages, c_spec.vision_encoder_borrow_pages);
    EXPECT_EQ(rt.to_c().vram_drafter_bytes, c_spec.vram_drafter_bytes);
    EXPECT_EQ(rt.to_c().vision_bytes, c_spec.vision_bytes);
    EXPECT_EQ(rt.to_c().vision_encoder_borrow_pages, c_spec.vision_encoder_borrow_pages);
    std::filesystem::remove(tmp_warp, ec);

    // Suffix-only capabilities without MTP set WARP_SPEC_MASK_SUFFIX_ONLY and 0 B drafter VRAM.
    {
        nlohmann::json suffix_meta = meta;
        suffix_meta["capabilities"]["mtp"] = false;
        suffix_meta["footprint"].erase(std::string(kSectionDrafterMtp));
        const auto s_res = ModelFootprintSpec::from_warp_meta_json(
            static_cast<uint32_t>(WarpArchId::GEMMA4_UNIFIED), suffix_meta.dump());
        ASSERT_TRUE(s_res.ok()) << s_res.error;
        EXPECT_EQ(s_res.value->supported_speculative_mask, WARP_SPEC_MASK_SUFFIX_ONLY);
        EXPECT_EQ(s_res.value->weights.vram_drafter_bytes, 0ULL);
        EXPECT_EQ(
            *MemoryGovernorCore::validate_speculative(*s_res.value, WARP_SPECULATIVE_AUTO).value,
            WARP_SPECULATIVE_SUFFIX_ONLY);
        EXPECT_FALSE(
            MemoryGovernorCore::validate_speculative(*s_res.value, WARP_SPECULATIVE_ENABLED).ok());
    }

    // Dense 12B + 348 MiB MTP drafter: charged ONLY when resolved_spec == WARP_SPECULATIVE_ENABLED.
    ModelFootprintSpec gemma = make_gemma4_spec();
    gemma.supported_speculative_mask = WARP_SPEC_MASK_ENABLED | WARP_SPEC_MASK_SUFFIX_ONLY;
    gemma.weights.vram_drafter_bytes = mib(348ULL);

    const BudgetSnapshot b16 = make_budget(14856ULL, 732ULL, 48ULL, 24ULL);
    warp_model_config_t cfg{};
    cfg.struct_size = static_cast<uint32_t>(sizeof(cfg));
    cfg.max_batch = 4U;
    cfg.max_context_tokens = 32768U;
    cfg.max_chunk_tokens = 512U;

    cfg.speculative = WARP_SPECULATIVE_DISABLED;
    const warp_feasibility_t f_off = MemoryGovernorCore::evaluate_feasibility(gemma, b16, &cfg);
    cfg.speculative = WARP_SPECULATIVE_SUFFIX_ONLY;
    const warp_feasibility_t f_suf = MemoryGovernorCore::evaluate_feasibility(gemma, b16, &cfg);
    cfg.speculative = WARP_SPECULATIVE_ENABLED;
    const warp_feasibility_t f_on = MemoryGovernorCore::evaluate_feasibility(gemma, b16, &cfg);
    cfg.speculative = WARP_SPECULATIVE_AUTO;
    const warp_feasibility_t f_auto = MemoryGovernorCore::evaluate_feasibility(gemma, b16, &cfg);

    EXPECT_EQ(f_off.feasible, 1U);
    EXPECT_EQ(f_suf.feasible, 1U);
    EXPECT_EQ(f_on.feasible, 1U);
    EXPECT_EQ(f_auto.feasible, 1U);
    EXPECT_EQ(f_off.vram_weights_bytes, gemma.weights.vram_bytes);
    EXPECT_EQ(f_suf.vram_weights_bytes, gemma.weights.vram_bytes);
    EXPECT_EQ(f_on.vram_weights_bytes, gemma.weights.vram_bytes + gemma.weights.vram_drafter_bytes);
    EXPECT_EQ(f_auto.vram_weights_bytes,
              gemma.weights.vram_bytes + gemma.weights.vram_drafter_bytes);
    EXPECT_EQ(f_on.vram_total_required_bytes,
              f_off.vram_total_required_bytes + gemma.weights.vram_drafter_bytes);
    EXPECT_EQ(f_suf.vram_total_required_bytes, f_off.vram_total_required_bytes);

    // Tight VRAM boundary: fits without drafter (DISABLED/SUFFIX_ONLY), fails with ENABLED/AUTO.
    const uint64_t tight_usable_mib =
        (f_off.vram_total_required_bytes / kMiB) + 64ULL; // > f_off, < f_off + 348 MiB
    const BudgetSnapshot b_tight = make_budget(tight_usable_mib, 732ULL, 48ULL, 24ULL);
    cfg.speculative = WARP_SPECULATIVE_DISABLED;
    EXPECT_EQ(MemoryGovernorCore::evaluate_feasibility(gemma, b_tight, &cfg).feasible, 1U);
    cfg.speculative = WARP_SPECULATIVE_SUFFIX_ONLY;
    EXPECT_EQ(MemoryGovernorCore::evaluate_feasibility(gemma, b_tight, &cfg).feasible, 1U);
    cfg.speculative = WARP_SPECULATIVE_ENABLED;
    const warp_feasibility_t f_tight_on =
        MemoryGovernorCore::evaluate_feasibility(gemma, b_tight, &cfg);
    EXPECT_EQ(f_tight_on.feasible, 0U);
    EXPECT_EQ(f_tight_on.infeasible_reason, static_cast<uint32_t>(WARP_INFEASIBLE_VRAM_BUDGET));
    EXPECT_GT(f_tight_on.vram_deficit_bytes, 0ULL);

    // RAM_PARKED accounts vram_drafter_bytes in host_mlocked_bytes iff ENABLED.
    warp_model_config_t park_cfg = cfg;
    park_cfg.target_residency = WARP_TARGET_RESIDENCY_RAM_PARKED;
    park_cfg.speculative = WARP_SPECULATIVE_DISABLED;
    const warp_feasibility_t p_off =
        MemoryGovernorCore::evaluate_feasibility(gemma, b16, &park_cfg);
    park_cfg.speculative = WARP_SPECULATIVE_ENABLED;
    const warp_feasibility_t p_on = MemoryGovernorCore::evaluate_feasibility(gemma, b16, &park_cfg);
    EXPECT_EQ(p_off.host_mlocked_bytes, gemma.weights.vram_bytes);
    EXPECT_EQ(p_on.host_mlocked_bytes, gemma.weights.vram_bytes + gemma.weights.vram_drafter_bytes);

    // Elastic 26B MoE + 348 MiB MTP drafter on 16 GB: VA_MoE shrinks by drafter bytes when
    // ENABLED, stays unchanged when DISABLED/SUFFIX_ONLY, and matches binary-search oracle!
    ModelFootprintSpec moe = make_elastic_moe_26b_spec();
    moe.supported_speculative_mask = WARP_SPEC_MASK_ENABLED | WARP_SPEC_MASK_SUFFIX_ONLY;
    moe.weights.vram_drafter_bytes = mib(348ULL);

    cfg.speculative = WARP_SPECULATIVE_DISABLED;
    const warp_feasibility_t m_off = MemoryGovernorCore::evaluate_feasibility(moe, b16, &cfg);
    cfg.speculative = WARP_SPECULATIVE_ENABLED;
    const warp_feasibility_t m_on = MemoryGovernorCore::evaluate_feasibility(moe, b16, &cfg);
    EXPECT_EQ(m_off.feasible, 1U);
    EXPECT_EQ(m_on.feasible, 1U);
    EXPECT_EQ(m_on.vram_weights_bytes, m_off.vram_weights_bytes + moe.weights.vram_drafter_bytes);
    EXPECT_EQ(m_on.vram_moe_budget_bytes + moe.weights.vram_drafter_bytes,
              m_off.vram_moe_budget_bytes);
    EXPECT_GE(m_on.vram_kv_budget_bytes, kGiB);
    EXPECT_EQ(m_on.max_achievable_context_tokens,
              binary_search_reference_solver(moe, b16, cfg, m_on.recommended_kv_codec));
}

TEST(FeasibilityVisionModeTest, ZeroDriftAccountingAcrossTiersModesAndTextOnlyRejection) {
    ModelFootprintSpec moe_vis = make_elastic_moe_26b_spec();
    moe_vis.vision.bytes = round_up_u64(1145594880ULL, kVmmPageBytes); // 1,147,142,144 B (547*2MiB)
    moe_vis.vision.encoder_borrow_pages = 172U;

    const ModelFootprintSpec moe_text = make_elastic_moe_26b_spec();

    warp_model_config_t cfg{};
    cfg.struct_size = static_cast<uint32_t>(sizeof(cfg));
    cfg.max_batch = 4U;
    cfg.max_context_tokens = 32768U;
    cfg.max_chunk_tokens = 512U;

    // 1. 16 GB tier: AUTO -> ENCODER_REGION (0 B VRAM at rest, +vision_bytes pinned RAM with
    //    pinned/36 driver RAM + pinned/512 VRAM MMU tax, 0 B drift).
    BudgetSnapshot b16 = make_budget(14856ULL, 732ULL, 48ULL, 24ULL);
    b16.gpu_tier = WARP_TIER_16G;
    const warp_feasibility_t f16 = MemoryGovernorCore::evaluate_feasibility(moe_vis, b16, &cfg);
    EXPECT_EQ(f16.feasible, 1U);
    EXPECT_EQ(f16.recommended_profile, static_cast<uint32_t>(WARP_PROFILE_HYBRID_ELASTIC));
    EXPECT_EQ(f16.recommended_vision_mode, static_cast<uint32_t>(WARP_VISION_MODE_ENCODER_REGION));
    EXPECT_EQ(f16.vram_vision_bytes, 0ULL);
    EXPECT_EQ(f16.pinned_vision_bytes, moe_vis.vision.bytes);
    EXPECT_GE(f16.pinned_ram_bytes, moe_vis.moe.vram_experts_bytes + moe_vis.vision.bytes);
    EXPECT_EQ(f16.pinned_driver_ram_overhead_bytes,
              pinned_driver_ram_overhead_bytes(f16.pinned_ram_bytes));
    EXPECT_EQ(f16.vram_mmu_overhead_bytes, pinned_mmu_vram_overhead_bytes(f16.pinned_ram_bytes));
    EXPECT_EQ(f16.vram_total_required_bytes,
              f16.vram_weights_bytes + f16.vram_moe_budget_bytes + f16.vram_vision_bytes +
                  f16.vram_kv_budget_bytes + f16.vram_gdn_bytes + f16.vram_runtime_overhead_bytes +
                  f16.vram_mmu_overhead_bytes);
    EXPECT_EQ(f16.max_achievable_context_tokens,
              binary_search_reference_solver(moe_vis, b16, cfg, f16.recommended_kv_codec));

    // 2. 24 GB tier: AUTO -> ENCODER_REGION by default (for co-residency), while explicit VRAM
    //    succeeds in FULL_RESIDENT with +vision_bytes VRAM and 0 B pinned vision.
    BudgetSnapshot b24 = make_budget(22000ULL, 1026ULL, 64ULL, 32ULL);
    b24.gpu_tier = WARP_TIER_24G;
    const warp_feasibility_t f24_auto =
        MemoryGovernorCore::evaluate_feasibility(moe_vis, b24, &cfg);
    EXPECT_EQ(f24_auto.feasible, 1U);
    EXPECT_EQ(f24_auto.recommended_profile, static_cast<uint32_t>(WARP_PROFILE_FULL_RESIDENT));
    EXPECT_EQ(f24_auto.recommended_vision_mode,
              static_cast<uint32_t>(WARP_VISION_MODE_ENCODER_REGION));
    EXPECT_EQ(f24_auto.vram_vision_bytes, 0ULL);
    EXPECT_EQ(f24_auto.pinned_vision_bytes, moe_vis.vision.bytes);
    EXPECT_EQ(f24_auto.pinned_driver_ram_overhead_bytes,
              pinned_driver_ram_overhead_bytes(f24_auto.pinned_ram_bytes));
    EXPECT_EQ(f24_auto.vram_mmu_overhead_bytes,
              pinned_mmu_vram_overhead_bytes(f24_auto.pinned_ram_bytes));

    warp_model_config_t cfg_vram = cfg;
    cfg_vram.vision_mode = WARP_VISION_MODE_VRAM;
    const warp_feasibility_t f24_vram =
        MemoryGovernorCore::evaluate_feasibility(moe_vis, b24, &cfg_vram);
    EXPECT_EQ(f24_vram.feasible, 1U);
    EXPECT_EQ(f24_vram.recommended_profile, static_cast<uint32_t>(WARP_PROFILE_FULL_RESIDENT));
    EXPECT_EQ(f24_vram.recommended_vision_mode, static_cast<uint32_t>(WARP_VISION_MODE_VRAM));
    EXPECT_EQ(f24_vram.vram_vision_bytes, moe_vis.vision.bytes);
    EXPECT_EQ(f24_vram.pinned_vision_bytes, 0ULL);
    EXPECT_EQ(f24_vram.vram_total_required_bytes,
              f24_vram.vram_weights_bytes + f24_vram.vram_moe_budget_bytes +
                  f24_vram.vram_vision_bytes + f24_vram.vram_kv_budget_bytes +
                  f24_vram.vram_gdn_bytes + f24_vram.vram_runtime_overhead_bytes +
                  f24_vram.vram_mmu_overhead_bytes);

    // 3. 32 GB tier: AUTO -> VRAM default with FULL_RESIDENT and 0 B pinned vision.
    BudgetSnapshot b32 = make_budget(30000ULL, 1272ULL, 64ULL, 32ULL);
    b32.gpu_tier = WARP_TIER_32G;
    const warp_feasibility_t f32_auto =
        MemoryGovernorCore::evaluate_feasibility(moe_vis, b32, &cfg);
    EXPECT_EQ(f32_auto.feasible, 1U);
    EXPECT_EQ(f32_auto.recommended_profile, static_cast<uint32_t>(WARP_PROFILE_FULL_RESIDENT));
    EXPECT_EQ(f32_auto.recommended_vision_mode, static_cast<uint32_t>(WARP_VISION_MODE_VRAM));
    EXPECT_EQ(f32_auto.vram_vision_bytes, moe_vis.vision.bytes);
    EXPECT_EQ(f32_auto.pinned_vision_bytes, 0ULL);
    EXPECT_EQ(f32_auto.max_achievable_context_tokens,
              binary_search_reference_solver(moe_vis, b32, cfg, f32_auto.recommended_kv_codec));

    // 4. DISABLED mode: exact 0 B vision VRAM & pinned RAM, bit-identical to text-only spec!
    warp_model_config_t cfg_dis = cfg;
    cfg_dis.vision_mode = WARP_VISION_MODE_DISABLED;
    const warp_feasibility_t f16_dis =
        MemoryGovernorCore::evaluate_feasibility(moe_vis, b16, &cfg_dis);
    const warp_feasibility_t f16_text =
        MemoryGovernorCore::evaluate_feasibility(moe_text, b16, &cfg);
    EXPECT_EQ(f16_dis.feasible, 1U);
    EXPECT_EQ(f16_dis.recommended_vision_mode, static_cast<uint32_t>(WARP_VISION_MODE_DISABLED));
    EXPECT_EQ(f16_dis.vram_vision_bytes, 0ULL);
    EXPECT_EQ(f16_dis.pinned_vision_bytes, 0ULL);
    EXPECT_EQ(f16_dis.vram_total_required_bytes, f16_text.vram_total_required_bytes);
    EXPECT_EQ(f16_dis.pinned_ram_bytes, f16_text.pinned_ram_bytes);
    EXPECT_EQ(f16_dis.vram_moe_budget_bytes, f16_text.vram_moe_budget_bytes);

    // 5. Negative red control: explicit VRAM / ENCODER_REGION on text-only model returns
    //    WARP_INFEASIBLE_UNSUPPORTED_VISION_MODE!
    for (const warp_vision_mode_t bad_mode :
         {WARP_VISION_MODE_VRAM, WARP_VISION_MODE_ENCODER_REGION}) {
        warp_model_config_t bad_cfg = cfg;
        bad_cfg.vision_mode = static_cast<uint32_t>(bad_mode);
        const warp_feasibility_t bad_f =
            MemoryGovernorCore::evaluate_feasibility(moe_text, b32, &bad_cfg);
        EXPECT_EQ(bad_f.feasible, 0U);
        EXPECT_EQ(bad_f.infeasible_reason,
                  static_cast<uint32_t>(WARP_INFEASIBLE_UNSUPPORTED_VISION_MODE));
        EXPECT_EQ(bad_f.recommended_vision_mode, static_cast<uint32_t>(WARP_VISION_MODE_DISABLED));
    }

    // 6. C-ABI shim rejects out-of-range vision_mode enum with WARP_ERR_INVALID_ARG.
    {
        const warp_feasibility_model_spec_t c_spec = moe_vis.to_c();
        const warp_feasibility_budget_t c_budget = b32.to_c();
        warp_model_config_t bad_enum_cfg = cfg;
        bad_enum_cfg.vision_mode = 99U;
        warp_feasibility_t out{};
        EXPECT_EQ(warp_feasibility_evaluate(&c_spec, &c_budget, &bad_enum_cfg, &out),
                  WARP_ERR_INVALID_ARG);
    }

    // 7. RAM_PARKED with ENCODER_REGION keeps vision in pinned RAM (not double-parked into
    //    host_mlocked_bytes); RAM_PARKED with VRAM parks vision into host_mlocked_bytes.
    {
        warp_model_config_t park_enc = cfg;
        park_enc.target_residency = WARP_TARGET_RESIDENCY_RAM_PARKED;
        park_enc.vision_mode = WARP_VISION_MODE_ENCODER_REGION;
        const warp_feasibility_t p_enc =
            MemoryGovernorCore::evaluate_feasibility(moe_vis, b16, &park_enc);
        EXPECT_EQ(p_enc.feasible, 1U);
        EXPECT_EQ(p_enc.vram_vision_bytes, 0ULL);
        EXPECT_EQ(p_enc.pinned_vision_bytes, moe_vis.vision.bytes);
        EXPECT_EQ(p_enc.host_mlocked_bytes, moe_vis.weights.vram_bytes);

        warp_model_config_t park_vram = cfg;
        park_vram.target_residency = WARP_TARGET_RESIDENCY_RAM_PARKED;
        park_vram.vision_mode = WARP_VISION_MODE_VRAM;
        const warp_feasibility_t p_vram =
            MemoryGovernorCore::evaluate_feasibility(moe_vis, b32, &park_vram);
        EXPECT_EQ(p_vram.feasible, 1U);
        EXPECT_EQ(p_vram.vram_vision_bytes, 0ULL);
        EXPECT_EQ(p_vram.pinned_vision_bytes, 0ULL);
        EXPECT_EQ(p_vram.host_mlocked_bytes, moe_vis.weights.vram_bytes +
                                                 moe_vis.moe.vram_experts_bytes +
                                                 moe_vis.vision.bytes);
    }

    // 8. Parsing meta["vision_config"] computes bounded vision_encoder_borrow_pages <= 180.
    {
        const nlohmann::json vis_meta = {
            {"arch", "gemma4"},
            {"pipeline", "A"},
            {"embed_placement", "vram"},
            {"capabilities", {{"chat", true}, {"vision", true}, {"moe", true}}},
            {"hf_config",
             {
                 {"model_type", "gemma4"},
                 {"vocab_size", 262144},
                 {"hidden_size", 2816},
                 {"num_hidden_layers", 30},
                 {"num_attention_heads", 16},
                 {"num_key_value_heads", 8},
                 {"head_dim", 256},
                 {"max_position_embeddings", 262144},
             }},
            {"footprint", {{"dense", 4096}, {"vision", 1145594880ULL}}},
            {"vision_config",
             {
                 {"num_layers", 27U},
                 {"hidden_size", 1152U},
                 {"intermediate_size", 4304U},
                 {"pooling_kernel_size", 3U},
                 {"max_soft_tokens", 280U},
                 {"non_layer_bytes", 55448064ULL},
                 {"max_layer_bytes", 40375808ULL},
             }},
        };
        const auto parsed = ModelFootprintSpec::from_warp_meta_json(
            static_cast<uint32_t>(WarpArchId::GEMMA4), vis_meta.dump());
        ASSERT_TRUE(parsed.ok()) << parsed.error;
        EXPECT_EQ(parsed.value->vision.bytes, round_up_u64(1145594880ULL, kVmmPageBytes));
        EXPECT_GE(parsed.value->vision.encoder_borrow_pages, 1U);
        EXPECT_LE(parsed.value->vision.encoder_borrow_pages, 180U);
    }
}

TEST(FeasibilityAlwaysResidentUnifiedTest, ZeroDriftMxfp8AndTiedBf16AllTiersAndModeContract) {
    // 1. Inspect a synthetic .warp containing gemma4_unified (ALIGN_4K, placed before ALIGN_2M
    //    embeddings & dense). Verify 0 B double-counting, always_resident + has_audio flags,
    //    0 borrow pages, and exact C-ABI round-trip.
    const std::filesystem::path tmp_warp =
        std::filesystem::temp_directory_path() / "warp_test_feas_gemma4_unified.warp";
    std::error_code ec;
    std::filesystem::remove(tmp_warp, ec);

    constexpr uint64_t kUnifiedRawBytes = 3ULL * kMiB + 4096ULL; // rounds to 4 MiB (2 VMM pages)
    constexpr uint64_t kEmbedRawBytes = 4ULL * kMiB;
    constexpr uint64_t kDenseRawBytes = 6ULL * kMiB;
    const nlohmann::json meta = {
        {"arch", "gemma4_unified"},
        {"pipeline", "A"},
        {"embed_placement", "pinned_ram"},
        {"capabilities",
         {
             {"chat", true},
             {"vision", true},
             {"audio", true},
             {"tie_word_embeddings", true},
         }},
        {"hf_config",
         {
             {"model_type", "gemma4_unified"},
             {"vocab_size", 4096},
             {"hidden_size", 256},
             {"num_hidden_layers", 2},
             {"num_attention_heads", 4},
             {"num_key_value_heads", 2},
             {"head_dim", 64},
             {"max_position_embeddings", 262144},
             {"tie_word_embeddings", true},
             {"layer_types", {"sliding_attention", "full_attention"}},
         }},
        {"footprint",
         {
             {"dense", kDenseRawBytes},
             {"embeddings", kEmbedRawBytes},
             {std::string(kSectionGemma4Unified), kUnifiedRawBytes},
         }},
    };
    const std::string meta_str = meta.dump();
    const std::vector<std::byte> unified_payload(static_cast<size_t>(kUnifiedRawBytes),
                                                 std::byte{0x5A});
    const std::vector<std::byte> embed_payload(static_cast<size_t>(kEmbedRawBytes),
                                               std::byte{0x11});
    const std::vector<std::byte> dense_payload(static_cast<size_t>(kDenseRawBytes),
                                               std::byte{0x22});

    {
        auto writer_res = WarpWriter::create(tmp_warp, WarpArchId::GEMMA4_UNIFIED);
        ASSERT_TRUE(writer_res.ok()) << writer_res.error;
        WarpWriter& w = *writer_res.value;
        ASSERT_TRUE(
            w.write_section("meta", kWarpAlign4K,
                            std::as_bytes(std::span<const char>(meta_str.data(), meta_str.size())))
                .ok());
        ASSERT_TRUE(w.write_section(kSectionGemma4Unified, kWarpAlign4K, unified_payload).ok());
        ASSERT_TRUE(w.write_section("embeddings", kWarpAlign2M, embed_payload).ok());
        ASSERT_TRUE(w.write_section("dense", kWarpAlign2M, dense_payload).ok());
        ASSERT_TRUE(w.finalize().ok());
    }

    warp_feasibility_model_spec_t c_spec{};
    c_spec.struct_size = static_cast<uint32_t>(sizeof(c_spec));
    ASSERT_EQ(warp_feasibility_inspect_path(tmp_warp.c_str(), &c_spec), WARP_OK);
    EXPECT_EQ(c_spec.vram_weights_bytes, round_up_u64(kDenseRawBytes, kVmmPageBytes));
    EXPECT_EQ(c_spec.pinned_embed_bytes, kEmbedRawBytes);
    EXPECT_EQ(c_spec.vision_bytes, round_up_u64(kUnifiedRawBytes, kVmmPageBytes));
    EXPECT_EQ(c_spec.vision_encoder_borrow_pages, 0U);
    EXPECT_EQ(c_spec.media_flags, WARP_MEDIA_SPEC_ALWAYS_RESIDENT | WARP_MEDIA_SPEC_HAS_AUDIO);

    const ModelFootprintSpec rt = ModelFootprintSpec::from_c(c_spec);
    EXPECT_TRUE(rt.vision.always_resident);
    EXPECT_TRUE(rt.vision.has_audio);
    EXPECT_EQ(rt.vision.bytes, c_spec.vision_bytes);
    EXPECT_EQ(rt.vision.encoder_borrow_pages, 0U);
    EXPECT_EQ(rt.to_c().media_flags, c_spec.media_flags);
    std::filesystem::remove(tmp_warp, ec);

    // Negative red control: reject unknown media_flags bit at C-ABI shim.
    {
        warp_feasibility_model_spec_t bad_flags_spec = c_spec;
        bad_flags_spec.media_flags |= (1U << 7U);
        const warp_feasibility_budget_t c_budget =
            make_budget(14856ULL, 732ULL, 48ULL, 24ULL).to_c();
        warp_feasibility_t out{};
        EXPECT_EQ(warp_feasibility_evaluate(&bad_flags_spec, &c_budget, nullptr, &out),
                  WARP_ERR_INVALID_ARG);
    }

    // Negative red control: reject meta declaring both 'vision' and 'gemma4_unified'.
    {
        nlohmann::json dual_meta = meta;
        dual_meta["footprint"][std::string(kSectionVision)] = mib(16ULL);
        const auto dual_res = ModelFootprintSpec::from_warp_meta_json(
            static_cast<uint32_t>(WarpArchId::GEMMA4_UNIFIED), dual_meta.dump());
        EXPECT_FALSE(dual_res.ok());
    }

    // 2. Real 12B UnifiedEmbedder footprint (104,759,808 B -> 50 * 2 MiB = 100 MiB VMM):
    //    exact 0 B drift in BOTH default MXFP8 and tied-BF16 modes, plus exact +512 B
    //    persistent d_bidir_spans scratch accounting.
    constexpr uint64_t kUnified12bRawBytes = 104759808ULL;
    constexpr uint64_t kUnified12bVmmBytes = round_up_u64(kUnified12bRawBytes, kVmmPageBytes);
    ASSERT_EQ(kUnified12bVmmBytes, 100ULL * kMiB);

    const ModelFootprintSpec text_12b = make_gemma4_spec();
    ModelFootprintSpec unified_12b = text_12b;
    unified_12b.vision.bytes = kUnified12bVmmBytes;
    unified_12b.vision.encoder_borrow_pages = 0U;
    unified_12b.vision.always_resident = true;
    unified_12b.vision.has_audio = true;

    const uint64_t text_pers =
        MemoryGovernorCore::estimate_persistent_scratch_bytes(text_12b, 4U, 32768U, 512U, 64U);
    const uint64_t unified_pers =
        MemoryGovernorCore::estimate_persistent_scratch_bytes(unified_12b, 4U, 32768U, 512U, 64U);
    EXPECT_EQ(unified_pers - text_pers, 64ULL * sizeof(attn::AttnBidirSpan));
    EXPECT_EQ(unified_pers - text_pers, 512ULL);

    warp_model_config_t cfg{};
    cfg.struct_size = static_cast<uint32_t>(sizeof(cfg));
    cfg.max_batch = 4U;
    cfg.max_context_tokens = 32768U;
    cfg.max_chunk_tokens = 512U;

    // 3. AUTO -> VRAM across ALL 16 / 24 / 32 / 48 / 96 GB tiers (never demoting to ENCODER_REGION).
    struct TierCase {
        warp_gpu_tier_t tier;
        uint64_t usable_mib;
        uint64_t overhead_mib;
    };
    const std::array<TierCase, 5U> tiers{{
        {WARP_TIER_16G, 14856ULL, 732ULL},
        {WARP_TIER_24G, 22000ULL, 1026ULL},
        {WARP_TIER_32G, 30000ULL, 1272ULL},
        {WARP_TIER_48G, 45000ULL, 1376ULL},
        {WARP_TIER_96G, 92000ULL, 1376ULL},
    }};
    for (const TierCase& tc : tiers) {
        BudgetSnapshot b = make_budget(tc.usable_mib, tc.overhead_mib, 64ULL, 32ULL);
        b.gpu_tier = tc.tier;
        const warp_feasibility_t f_mxfp8 =
            MemoryGovernorCore::evaluate_feasibility(unified_12b, b, &cfg);
        EXPECT_EQ(f_mxfp8.feasible, 1U);
        EXPECT_EQ(f_mxfp8.recommended_vision_mode, static_cast<uint32_t>(WARP_VISION_MODE_VRAM));
        EXPECT_EQ(f_mxfp8.vram_weights_bytes, text_12b.weights.vram_bytes);
        EXPECT_EQ(f_mxfp8.vram_vision_bytes, kUnified12bVmmBytes);
        EXPECT_EQ(f_mxfp8.pinned_vision_bytes, 0ULL);
        EXPECT_EQ(f_mxfp8.vram_total_required_bytes,
                  f_mxfp8.vram_weights_bytes + f_mxfp8.vram_vision_bytes +
                      f_mxfp8.vram_kv_budget_bytes + f_mxfp8.vram_runtime_overhead_bytes +
                      f_mxfp8.vram_mmu_overhead_bytes);
        EXPECT_EQ(
            f_mxfp8.max_achievable_context_tokens,
            binary_search_reference_solver(unified_12b, b, cfg, f_mxfp8.recommended_kv_codec));

        warp_model_config_t tied_cfg = cfg;
        tied_cfg.flags = WARP_MODEL_FLAG_FORCE_TIED_BF16_LM_HEAD;
        const warp_feasibility_t f_tied =
            MemoryGovernorCore::evaluate_feasibility(unified_12b, b, &tied_cfg);
        EXPECT_EQ(f_tied.feasible, 1U);
        EXPECT_EQ(f_tied.recommended_vision_mode, static_cast<uint32_t>(WARP_VISION_MODE_VRAM));
        EXPECT_EQ(f_tied.vram_weights_bytes, text_12b.weights.vram_tied_bf16_bytes);
        EXPECT_EQ(f_tied.vram_vision_bytes, kUnified12bVmmBytes);
        EXPECT_EQ(f_tied.pinned_vision_bytes, 0ULL);
        EXPECT_EQ(f_tied.vram_total_required_bytes,
                  f_tied.vram_weights_bytes + f_tied.vram_vision_bytes +
                      f_tied.vram_kv_budget_bytes + f_tied.vram_runtime_overhead_bytes +
                      f_tied.vram_mmu_overhead_bytes);
        EXPECT_EQ(
            f_tied.max_achievable_context_tokens,
            binary_search_reference_solver(unified_12b, b, tied_cfg, f_tied.recommended_kv_codec));
    }

    // 4. Explicit ENCODER_REGION is rejected cleanly with WARP_INFEASIBLE_UNSUPPORTED_VISION_MODE
    //    and MemoryGovernorCore::plan_load_or_reconfig returns WARP_ERR_UNSUPPORTED.
    const BudgetSnapshot b16 = make_budget(14856ULL, 732ULL, 64ULL, 32ULL);
    {
        warp_model_config_t enc_cfg = cfg;
        enc_cfg.vision_mode = WARP_VISION_MODE_ENCODER_REGION;
        const warp_feasibility_t f_enc =
            MemoryGovernorCore::evaluate_feasibility(unified_12b, b16, &enc_cfg);
        EXPECT_EQ(f_enc.feasible, 0U);
        EXPECT_EQ(f_enc.infeasible_reason,
                  static_cast<uint32_t>(WARP_INFEASIBLE_UNSUPPORTED_VISION_MODE));
        EXPECT_EQ(f_enc.recommended_vision_mode, static_cast<uint32_t>(WARP_VISION_MODE_VRAM));

        MemoryGovernorCore gov(b16);
        const LoadPlanOutcome plan = gov.plan_load_or_reconfig(unified_12b, enc_cfg);
        EXPECT_EQ(plan.status, WARP_ERR_UNSUPPORTED);
        EXPECT_EQ(plan.feasibility.infeasible_reason,
                  static_cast<uint32_t>(WARP_INFEASIBLE_UNSUPPORTED_VISION_MODE));
    }

    // 5. Explicit DISABLED skips loading gemma4_unified (0 B vision VRAM & 0 B pinned vision),
    //    and RAM_PARKED accounts the 100 MiB projector iff enabled.
    {
        warp_model_config_t dis_cfg = cfg;
        dis_cfg.vision_mode = WARP_VISION_MODE_DISABLED;
        const warp_feasibility_t f_dis =
            MemoryGovernorCore::evaluate_feasibility(unified_12b, b16, &dis_cfg);
        const warp_feasibility_t f_text =
            MemoryGovernorCore::evaluate_feasibility(text_12b, b16, &cfg);
        EXPECT_EQ(f_dis.feasible, 1U);
        EXPECT_EQ(f_dis.recommended_vision_mode, static_cast<uint32_t>(WARP_VISION_MODE_DISABLED));
        EXPECT_EQ(f_dis.vram_vision_bytes, 0ULL);
        EXPECT_EQ(f_dis.pinned_vision_bytes, 0ULL);
        EXPECT_EQ(f_dis.vram_total_required_bytes, f_text.vram_total_required_bytes);

        warp_model_config_t park_vram = cfg;
        park_vram.target_residency = WARP_TARGET_RESIDENCY_RAM_PARKED;
        const warp_feasibility_t p_vram =
            MemoryGovernorCore::evaluate_feasibility(unified_12b, b16, &park_vram);
        EXPECT_EQ(p_vram.feasible, 1U);
        EXPECT_EQ(p_vram.vram_vision_bytes, 0ULL);
        EXPECT_EQ(p_vram.pinned_vision_bytes, 0ULL);
        EXPECT_EQ(p_vram.host_mlocked_bytes, text_12b.weights.vram_bytes + kUnified12bVmmBytes);

        warp_model_config_t park_dis = park_vram;
        park_dis.vision_mode = WARP_VISION_MODE_DISABLED;
        const warp_feasibility_t p_dis =
            MemoryGovernorCore::evaluate_feasibility(unified_12b, b16, &park_dis);
        EXPECT_EQ(p_dis.feasible, 1U);
        EXPECT_EQ(p_dis.host_mlocked_bytes, text_12b.weights.vram_bytes);
    }
}

TEST(FeasibilityAudioModeAndPipelineBTest, FullResidency24GbVs16GbEncoderRegionAndModeMatrix) {
    // 1. Inspect a synthetic Pipeline B trimodal .warp with independent vision + audio sections.
    const std::filesystem::path tmp_warp =
        std::filesystem::temp_directory_path() / "warp_test_feas_pipeline_b.warp";
    std::error_code ec;
    std::filesystem::remove(tmp_warp, ec);

    constexpr uint64_t kEmbRaw = 2ULL * kMiB;
    constexpr uint64_t kDenseRaw = 4ULL * kMiB;
    constexpr uint64_t kVisRaw = 3ULL * kMiB;
    constexpr uint64_t kAudRaw = 5ULL * kMiB;
    const nlohmann::json meta = {
        {"arch", "embedding_gemma2"},
        {"pipeline", "B"},
        {"embed_placement", "vram"},
        {"capabilities",
         {
             {"embed", true},
             {"embedding_dim", 768U},
             {"vision", true},
             {"audio", true},
         }},
        {"hf_config",
         {
             {"model_type", "embedding_gemma2"},
             {"text_config",
              {
                  {"vocab_size", 262144},
                  {"hidden_size", 512},
                  {"embedding_dim", 768},
                  {"num_hidden_layers", 24},
                  {"num_attention_heads", 4},
                  {"num_key_value_heads", 2},
                  {"head_dim", 256},
                  {"max_position_embeddings", 8192},
                  {"layer_types", nlohmann::json::array({"sliding_attention", "full_attention"})},
              }},
         }},
        {"vision_config",
         {
             {"num_layers", 16U},
             {"hidden_size", 768U},
             {"intermediate_size", 3072U},
             {"pooling_kernel_size", 3U},
             {"max_soft_tokens", 280U},
             {"non_layer_bytes", 16ULL * kMiB},
             {"max_layer_bytes", 18ULL * kMiB},
         }},
        {"audio_config",
         {
             {"kind", "mel128"},
             {"num_layers", 12U},
             {"hidden_size", 1024U},
             {"intermediate_size", 4096U},
             {"max_soft_tokens", 750U},
             {"non_layer_bytes", 12ULL * kMiB},
             {"max_layer_bytes", 48ULL * kMiB},
         }},
        {"footprint",
         {
             {"embeddings", kEmbRaw},
             {"dense", kDenseRaw},
             {"vision", kVisRaw},
             {"audio", kAudRaw},
         }},
    };
    const std::string meta_str = meta.dump();
    {
        auto writer_res = WarpWriter::create(tmp_warp, WarpArchId::EMBEDDING_GEMMA2);
        ASSERT_TRUE(writer_res.ok()) << writer_res.error;
        WarpWriter& w = *writer_res.value;
        ASSERT_TRUE(
            w.write_section("meta", kWarpAlign4K,
                            std::as_bytes(std::span<const char>(meta_str.data(), meta_str.size())))
                .ok());
        ASSERT_TRUE(w.write_section("embeddings", kWarpAlign2M,
                                    std::vector<std::byte>(kEmbRaw, std::byte{0x11}))
                        .ok());
        ASSERT_TRUE(w.write_section("dense", kWarpAlign2M,
                                    std::vector<std::byte>(kDenseRaw, std::byte{0x22}))
                        .ok());
        ASSERT_TRUE(w.write_section(kSectionVision, kWarpAlign2M,
                                    std::vector<std::byte>(kVisRaw, std::byte{0x33}))
                        .ok());
        ASSERT_TRUE(w.write_section(kSectionAudio, kWarpAlign2M,
                                    std::vector<std::byte>(kAudRaw, std::byte{0x44}))
                        .ok());
        ASSERT_TRUE(w.finalize().ok());
    }

    warp_feasibility_model_spec_t c_spec{};
    c_spec.struct_size = static_cast<uint32_t>(sizeof(c_spec));
    ASSERT_EQ(warp_feasibility_inspect_path(tmp_warp.c_str(), &c_spec), WARP_OK);
    EXPECT_EQ(c_spec.pipeline_kind, static_cast<uint32_t>(WARP_PIPELINE_B));
    EXPECT_EQ(c_spec.default_priority, static_cast<uint32_t>(WARP_MODEL_PRIORITY_P0_ULTRA));
    EXPECT_EQ(c_spec.default_max_batch, 64U);
    EXPECT_EQ(c_spec.embedding_dim, 768U);
    EXPECT_EQ(c_spec.vram_weights_bytes, kEmbRaw + kDenseRaw);
    EXPECT_EQ(c_spec.vision_bytes, round_up_u64(kVisRaw, kVmmPageBytes));
    EXPECT_EQ(c_spec.audio_bytes, round_up_u64(kAudRaw, kVmmPageBytes));
    EXPECT_GE(c_spec.audio_encoder_borrow_pages, 1U);
    EXPECT_EQ(c_spec.media_flags, WARP_MEDIA_SPEC_HAS_AUDIO);
    const ModelFootprintSpec rt = ModelFootprintSpec::from_c(c_spec);
    EXPECT_EQ(rt.to_c().audio_bytes, c_spec.audio_bytes);
    EXPECT_EQ(rt.to_c().audio_encoder_borrow_pages, c_spec.audio_encoder_borrow_pages);
    EXPECT_EQ(rt.to_c().embedding_dim, 768U);
    EXPECT_FALSE(rt.has_kv_cache());
    EXPECT_FALSE(rt.has_gdn_state());
    std::filesystem::remove(tmp_warp, ec);

    // 2. Real embeddinggemma-2 BF16 scale footprints (518 MiB text + 320 MiB vision + 584 MiB audio
    //    = 1422 MiB ~= 1.39 GiB FULL, 0 B KV cache).
    ModelFootprintSpec emb{};
    emb.arch_id = static_cast<uint32_t>(WarpArchId::EMBEDDING_GEMMA2);
    emb.pipeline_kind = WARP_PIPELINE_B;
    emb.default_priority = WARP_MODEL_PRIORITY_P0_ULTRA;
    emb.native_context_tokens = 8192U;
    emb.vocab_size = 262144U;
    emb.hidden_size = 512U;
    emb.embedding_dim = 768U;
    emb.default_max_batch = 16U;
    emb.weights.vram_bytes = mib(518ULL);
    emb.vision.bytes = mib(320ULL);
    emb.vision.encoder_borrow_pages = 32U;
    emb.audio.bytes = mib(584ULL);
    emb.audio.encoder_borrow_pages = 40U;

    warp_model_config_t cfg{};
    cfg.struct_size = static_cast<uint32_t>(sizeof(cfg));

    // 16 GB tier: AUTO -> vision=ENCODER_REGION, audio=ENCODER_REGION (0 B VRAM at rest for both).
    BudgetSnapshot b16 = make_budget(14856ULL, 732ULL, 48ULL, 24ULL);
    b16.gpu_tier = WARP_TIER_16G;
    const warp_feasibility_t f16 = MemoryGovernorCore::evaluate_feasibility(emb, b16, &cfg);
    EXPECT_EQ(f16.feasible, 1U);
    EXPECT_EQ(f16.vram_kv_budget_bytes, 0ULL);
    EXPECT_EQ(f16.recommended_vision_mode, static_cast<uint32_t>(WARP_VISION_MODE_ENCODER_REGION));
    EXPECT_EQ(f16.recommended_audio_mode, static_cast<uint32_t>(WARP_AUDIO_MODE_ENCODER_REGION));
    EXPECT_EQ(f16.vram_vision_bytes, 0ULL);
    EXPECT_EQ(f16.pinned_vision_bytes, mib(320ULL));
    EXPECT_EQ(f16.vram_audio_bytes, 0ULL);
    EXPECT_EQ(f16.pinned_audio_bytes, mib(584ULL));
    EXPECT_EQ(f16.pinned_ram_bytes, mib(320ULL + 584ULL));
    EXPECT_EQ(f16.vram_mmu_overhead_bytes, pinned_mmu_vram_overhead_bytes(f16.pinned_ram_bytes));
    EXPECT_EQ(f16.pinned_driver_ram_overhead_bytes,
              pinned_driver_ram_overhead_bytes(f16.pinned_ram_bytes));
    EXPECT_EQ(f16.vram_total_required_bytes,
              f16.vram_weights_bytes + f16.vram_vision_bytes + f16.vram_audio_bytes +
                  f16.vram_runtime_overhead_bytes + f16.vram_mmu_overhead_bytes);

    // 24 GB tier: AUTO -> FULL residency (vision=VRAM, audio=VRAM, 0 B pinned)!
    BudgetSnapshot b24 = make_budget(22000ULL, 1026ULL, 64ULL, 32ULL);
    b24.gpu_tier = WARP_TIER_24G;
    const warp_feasibility_t f24 = MemoryGovernorCore::evaluate_feasibility(emb, b24, &cfg);
    EXPECT_EQ(f24.feasible, 1U);
    EXPECT_EQ(f24.recommended_vision_mode, static_cast<uint32_t>(WARP_VISION_MODE_VRAM));
    EXPECT_EQ(f24.recommended_audio_mode, static_cast<uint32_t>(WARP_AUDIO_MODE_VRAM));
    EXPECT_EQ(f24.vram_vision_bytes, mib(320ULL));
    EXPECT_EQ(f24.vram_audio_bytes, mib(584ULL));
    EXPECT_EQ(f24.pinned_vision_bytes, 0ULL);
    EXPECT_EQ(f24.pinned_audio_bytes, 0ULL);
    EXPECT_EQ(f24.vram_total_required_bytes,
              mib(518ULL + 320ULL + 584ULL) + f24.vram_runtime_overhead_bytes);

    // Tight 24 GB: 1100 MiB free -> text+vision (518+320=838 MiB) fits in VRAM, while
    // text+vision+audio (1422 MiB) overflows -> audio automatically demotes to ENCODER_REGION!
    BudgetSnapshot b24_tight = b24;
    b24_tight.vram_occupied_by_other_models_bytes =
        b24_tight.vram_budget_for_arenas_bytes - mib(1100ULL);
    const warp_feasibility_t f24_tight =
        MemoryGovernorCore::evaluate_feasibility(emb, b24_tight, &cfg);
    EXPECT_EQ(f24_tight.feasible, 1U);
    EXPECT_EQ(f24_tight.recommended_vision_mode, static_cast<uint32_t>(WARP_VISION_MODE_VRAM));
    EXPECT_EQ(f24_tight.recommended_audio_mode,
              static_cast<uint32_t>(WARP_AUDIO_MODE_ENCODER_REGION));
    EXPECT_EQ(f24_tight.vram_vision_bytes, mib(320ULL));
    EXPECT_EQ(f24_tight.vram_audio_bytes, 0ULL);
    EXPECT_EQ(f24_tight.pinned_audio_bytes, mib(584ULL));

    // Very tight 24 GB: 700 MiB free -> both vision and audio demote to ENCODER_REGION.
    BudgetSnapshot b24_very_tight = b24;
    b24_very_tight.vram_occupied_by_other_models_bytes =
        b24_very_tight.vram_budget_for_arenas_bytes - mib(700ULL);
    const warp_feasibility_t f24_vt =
        MemoryGovernorCore::evaluate_feasibility(emb, b24_very_tight, &cfg);
    EXPECT_EQ(f24_vt.feasible, 1U);
    EXPECT_EQ(f24_vt.recommended_vision_mode,
              static_cast<uint32_t>(WARP_VISION_MODE_ENCODER_REGION));
    EXPECT_EQ(f24_vt.recommended_audio_mode, static_cast<uint32_t>(WARP_AUDIO_MODE_ENCODER_REGION));
    EXPECT_EQ(f24_vt.vram_vision_bytes, 0ULL);
    EXPECT_EQ(f24_vt.vram_audio_bytes, 0ULL);
    EXPECT_EQ(f24_vt.pinned_vision_bytes, mib(320ULL));
    EXPECT_EQ(f24_vt.pinned_audio_bytes, mib(584ULL));

    // Explicit DISABLED audio: 0 B audio VRAM & 0 B audio pinned.
    warp_model_config_t cfg_aud_dis = cfg;
    cfg_aud_dis.audio_mode = WARP_AUDIO_MODE_DISABLED;
    const warp_feasibility_t f24_aud_dis =
        MemoryGovernorCore::evaluate_feasibility(emb, b24, &cfg_aud_dis);
    EXPECT_EQ(f24_aud_dis.feasible, 1U);
    EXPECT_EQ(f24_aud_dis.recommended_audio_mode, static_cast<uint32_t>(WARP_AUDIO_MODE_DISABLED));
    EXPECT_EQ(f24_aud_dis.vram_audio_bytes, 0ULL);
    EXPECT_EQ(f24_aud_dis.pinned_audio_bytes, 0ULL);

    // RAM_PARKED with VRAM vs ENCODER_REGION audio: zero double-parking.
    {
        warp_model_config_t park_vram = cfg;
        park_vram.target_residency = WARP_TARGET_RESIDENCY_RAM_PARKED;
        park_vram.vision_mode = WARP_VISION_MODE_VRAM;
        park_vram.audio_mode = WARP_AUDIO_MODE_VRAM;
        const warp_feasibility_t p_vram =
            MemoryGovernorCore::evaluate_feasibility(emb, b24, &park_vram);
        EXPECT_EQ(p_vram.feasible, 1U);
        EXPECT_EQ(p_vram.host_mlocked_bytes, mib(518ULL + 320ULL + 584ULL));
        EXPECT_EQ(p_vram.pinned_audio_bytes, 0ULL);

        warp_model_config_t park_enc = park_vram;
        park_enc.audio_mode = WARP_AUDIO_MODE_ENCODER_REGION;
        const warp_feasibility_t p_enc =
            MemoryGovernorCore::evaluate_feasibility(emb, b16, &park_enc);
        EXPECT_EQ(p_enc.feasible, 1U);
        EXPECT_EQ(p_enc.host_mlocked_bytes, mib(518ULL + 320ULL));
        EXPECT_EQ(p_enc.pinned_audio_bytes, mib(584ULL));
    }

    // 3. Red controls: text-only model rejects VRAM/ENCODER_REGION audio_mode; coupled always-
    //    resident multimodal rejects ENCODER_REGION audio_mode and follows vision_mode otherwise;
    //    C-ABI shim rejects out-of-range audio_mode enum.
    const ModelFootprintSpec text_only = make_gemma4_spec();
    for (const warp_audio_mode_t bad_am : {WARP_AUDIO_MODE_VRAM, WARP_AUDIO_MODE_ENCODER_REGION}) {
        warp_model_config_t bad_cfg = cfg;
        bad_cfg.audio_mode = static_cast<uint32_t>(bad_am);
        const warp_feasibility_t bad_f =
            MemoryGovernorCore::evaluate_feasibility(text_only, b24, &bad_cfg);
        EXPECT_EQ(bad_f.feasible, 0U);
        EXPECT_EQ(bad_f.infeasible_reason,
                  static_cast<uint32_t>(WARP_INFEASIBLE_UNSUPPORTED_AUDIO_MODE));
    }

    ModelFootprintSpec coupled = text_only;
    coupled.vision.bytes = mib(100ULL);
    coupled.vision.always_resident = true;
    coupled.vision.has_audio = true;
    {
        const warp_feasibility_t f_auto =
            MemoryGovernorCore::evaluate_feasibility(coupled, b16, &cfg);
        EXPECT_EQ(f_auto.feasible, 1U);
        EXPECT_EQ(f_auto.recommended_vision_mode, static_cast<uint32_t>(WARP_VISION_MODE_VRAM));
        EXPECT_EQ(f_auto.recommended_audio_mode, static_cast<uint32_t>(WARP_AUDIO_MODE_VRAM));
        EXPECT_EQ(f_auto.vram_audio_bytes, 0ULL); // No double-counting with vram_vision_bytes.

        warp_model_config_t enc_cfg = cfg;
        enc_cfg.audio_mode = WARP_AUDIO_MODE_ENCODER_REGION;
        const warp_feasibility_t f_enc =
            MemoryGovernorCore::evaluate_feasibility(coupled, b16, &enc_cfg);
        EXPECT_EQ(f_enc.feasible, 0U);
        EXPECT_EQ(f_enc.infeasible_reason,
                  static_cast<uint32_t>(WARP_INFEASIBLE_UNSUPPORTED_AUDIO_MODE));

        // Coupled projector with vision DISABLED: AUTO/DISABLED auto-disables audio, whereas
        // explicit audio_mode == VRAM is rejected instead of silently downgrading.
        warp_model_config_t vis_dis_auto = cfg;
        vis_dis_auto.vision_mode = WARP_VISION_MODE_DISABLED;
        vis_dis_auto.audio_mode = WARP_AUDIO_MODE_AUTO;
        const warp_feasibility_t f_dis_auto =
            MemoryGovernorCore::evaluate_feasibility(coupled, b16, &vis_dis_auto);
        EXPECT_EQ(f_dis_auto.feasible, 1U);
        EXPECT_EQ(f_dis_auto.recommended_vision_mode,
                  static_cast<uint32_t>(WARP_VISION_MODE_DISABLED));
        EXPECT_EQ(f_dis_auto.recommended_audio_mode,
                  static_cast<uint32_t>(WARP_AUDIO_MODE_DISABLED));

        warp_model_config_t vis_dis_dis = vis_dis_auto;
        vis_dis_dis.audio_mode = WARP_AUDIO_MODE_DISABLED;
        const warp_feasibility_t f_dis_dis =
            MemoryGovernorCore::evaluate_feasibility(coupled, b16, &vis_dis_dis);
        EXPECT_EQ(f_dis_dis.feasible, 1U);
        EXPECT_EQ(f_dis_dis.recommended_audio_mode,
                  static_cast<uint32_t>(WARP_AUDIO_MODE_DISABLED));

        warp_model_config_t vis_dis_vram = vis_dis_auto;
        vis_dis_vram.audio_mode = WARP_AUDIO_MODE_VRAM;
        const warp_feasibility_t f_dis_vram =
            MemoryGovernorCore::evaluate_feasibility(coupled, b16, &vis_dis_vram);
        EXPECT_EQ(f_dis_vram.feasible, 0U);
        EXPECT_EQ(f_dis_vram.infeasible_reason,
                  static_cast<uint32_t>(WARP_INFEASIBLE_UNSUPPORTED_AUDIO_MODE));
        EXPECT_EQ(f_dis_vram.recommended_audio_mode,
                  static_cast<uint32_t>(WARP_AUDIO_MODE_DISABLED));
    }
    {
        const warp_feasibility_model_spec_t c_emb = emb.to_c();
        const warp_feasibility_budget_t c_b24 = b24.to_c();
        warp_model_config_t bad_enum = cfg;
        bad_enum.audio_mode = 99U;
        warp_feasibility_t out{};
        EXPECT_EQ(warp_feasibility_evaluate(&c_emb, &c_b24, &bad_enum, &out), WARP_ERR_INVALID_ARG);
    }
}

TEST(FeasibilityElasticMoeTest, AutoHybridMoeCoexistsWithResidentPipelineBWithoutParking) {
    const ModelFootprintSpec moe = make_elastic_moe_26b_spec();
    const BudgetSnapshot b16_empty = make_budget(14856ULL, 732ULL, 48ULL, 24ULL);

    warp_model_config_t cfg{};
    cfg.struct_size = static_cast<uint32_t>(sizeof(cfg));
    cfg.max_batch = 2U;
    cfg.max_context_tokens = 4096U;
    cfg.flags = WARP_MODEL_FLAG_DISABLE_PREFIX_CACHE;
    cfg.moe_vram_budget_bytes = 0ULL; // AUTO

    const warp_feasibility_t f_empty =
        MemoryGovernorCore::evaluate_feasibility(moe, b16_empty, &cfg);
    ASSERT_EQ(f_empty.feasible, 1U);
    ASSERT_EQ(f_empty.recommended_profile, static_cast<uint32_t>(WARP_PROFILE_HYBRID_ELASTIC));
    EXPECT_EQ(f_empty.models_to_park_count, 0U);

    // 1. Resident Pipeline B model occupies 520 MiB (parkable): auto elastic MoE MUST shrink
    //    VA_MoE to arena_avail_no_park and coexist without parking Pipeline B.
    BudgetSnapshot b16_with_pipe_b = b16_empty;
    b16_with_pipe_b.vram_occupied_by_other_models_bytes = mib(520ULL);
    b16_with_pipe_b.vram_reclaimable_by_parking_bytes = mib(520ULL);

    const uint64_t vram_avail_no_park =
        (b16_with_pipe_b.vram_budget_for_arenas_bytes - mib(520ULL)) +
        b16_with_pipe_b.vram_reserved_runtime_overhead_bytes;
    const warp_feasibility_t f_coexist =
        MemoryGovernorCore::evaluate_feasibility(moe, b16_with_pipe_b, &cfg);
    ASSERT_EQ(f_coexist.feasible, 1U);
    EXPECT_EQ(f_coexist.recommended_profile, static_cast<uint32_t>(WARP_PROFILE_HYBRID_ELASTIC));
    EXPECT_EQ(f_coexist.models_to_park_count, 0U);
    EXPECT_LE(f_coexist.vram_total_required_bytes, vram_avail_no_park);
    EXPECT_GT(f_coexist.vram_moe_budget_bytes, 0ULL);
    EXPECT_LT(f_coexist.vram_moe_budget_bytes, f_empty.vram_moe_budget_bytes);

    // Verify full MemoryGovernorCore ledger planning produces zero parking victims.
    MemoryGovernorCore gov(b16_empty);
    ModelFootprintSpec emb{};
    emb.arch_id = static_cast<uint32_t>(WarpArchId::EMBEDDING_GEMMA2);
    emb.pipeline_kind = WARP_PIPELINE_B;
    emb.default_priority = WARP_MODEL_PRIORITY_P0_ULTRA;
    emb.default_max_batch = 64U;
    emb.native_context_tokens = 2048U;
    emb.weights.vram_bytes = mib(520ULL);

    RegisteredModelRecord pipe_b_rec{};
    pipe_b_rec.model_id = "embeddinggemma-2";
    pipe_b_rec.spec = emb;
    pipe_b_rec.active_config.max_batch = 64U;
    pipe_b_rec.active_config.max_context_tokens = 2048U;
    pipe_b_rec.active_config.priority = WARP_MODEL_PRIORITY_P0_ULTRA;
    pipe_b_rec.state = ModelLifecycleState::VramActive;
    pipe_b_rec.parkable = true;
    pipe_b_rec.vram_weights_bytes = mib(520ULL);
    ASSERT_EQ(gov.register_model(pipe_b_rec), WARP_OK);

    cfg.model_id = "gemma4:26b";
    const LoadPlanOutcome plan = gov.plan_load_or_reconfig(moe, cfg);
    ASSERT_TRUE(plan.ok()) << plan.error;
    EXPECT_EQ(plan.feasibility.models_to_park_count, 0U);
    EXPECT_TRUE(plan.parking_plan.victims_to_park.empty());
    EXPECT_TRUE(plan.parking_plan.victims_to_unload.empty());
    EXPECT_EQ(plan.feasibility.vram_moe_budget_bytes, f_coexist.vram_moe_budget_bytes);

    // 2. Fallback to parking when arena_avail_no_park genuinely cannot fit moe_min_bytes.
    BudgetSnapshot b16_crowded = b16_empty;
    b16_crowded.vram_occupied_by_other_models_bytes = mib(12500ULL);
    b16_crowded.vram_reclaimable_by_parking_bytes = mib(12500ULL);
    const warp_feasibility_t f_park =
        MemoryGovernorCore::evaluate_feasibility(moe, b16_crowded, &cfg);
    ASSERT_EQ(f_park.feasible, 1U);
    EXPECT_EQ(f_park.recommended_profile, static_cast<uint32_t>(WARP_PROFILE_HYBRID_ELASTIC));
    EXPECT_EQ(f_park.models_to_park_count, 1U);
    EXPECT_EQ(f_park.vram_moe_budget_bytes, f_empty.vram_moe_budget_bytes);

    // 3. Verify Pipeline B AUTO max_batch resolves to 64 and AUTO max_context_tokens resolves
    //    to 2048 even when native_context_tokens (max_position_embeddings) is 262144.
    ModelFootprintSpec emb_262k = emb;
    emb_262k.native_context_tokens = 262144U;
    warp_model_config_t emb_cfg{};
    emb_cfg.struct_size = static_cast<uint32_t>(sizeof(emb_cfg));
    emb_cfg.max_batch = 0U;
    emb_cfg.max_context_tokens = 0U;
    const warp_feasibility_t f_emb =
        MemoryGovernorCore::evaluate_feasibility(emb_262k, b16_empty, &emb_cfg);
    ASSERT_EQ(f_emb.feasible, 1U);
    EXPECT_EQ(f_emb.recommended_max_batch, 64U);
    EXPECT_EQ(f_emb.recommended_context_tokens, 2048U);
}

TEST(FeasibilityPlePlacementAndQwen4MetaTest,
     PlacementMatrix32G48G64GForcedOverridesIndexedAttentionAndCAbi) {
    const ModelFootprintSpec q4 = make_qwen4exp_qsa_spec();
    const uint64_t expected_iouring_ram = ple::compute_ple_iouring_host_ram_bytes();
    ASSERT_EQ(expected_iouring_ram, 84942848ULL); // ~81 MiB
    ASSERT_EQ(q4.ple.table_bytes, 11703119872ULL);

    warp_model_config_t cfg{};
    cfg.struct_size = static_cast<uint32_t>(sizeof(cfg));
    cfg.max_batch = 1U;
    cfg.max_context_tokens = 32768U;
    cfg.max_chunk_tokens = 512U;

    // 1. 32 GiB host (< 60 GiB): AUTO -> NVME_IOURING (~81 MiB, fits with 16.875 GiB HYBRID MoE).
    const BudgetSnapshot b32 = make_budget(14856ULL, 732ULL, 24ULL, 20ULL, 32ULL);
    const warp_feasibility_t f32 = MemoryGovernorCore::evaluate_feasibility(q4, b32, &cfg);
    EXPECT_EQ(f32.feasible, 1U);
    EXPECT_EQ(f32.recommended_ple_placement,
              static_cast<uint32_t>(WARP_PLE_PLACEMENT_NVME_IOURING));
    EXPECT_EQ(f32.host_ple_bytes, expected_iouring_ram);
    EXPECT_EQ(f32.host_ram_bytes, expected_iouring_ram);
    EXPECT_EQ(f32.ram_deficit_bytes, 0ULL);
    EXPECT_EQ(f32.max_achievable_context_tokens,
              binary_search_reference_solver(q4, b32, cfg, f32.recommended_kv_codec));

    // 2. 48 GiB host (< 60 GiB): AUTO -> NVME_IOURING (~81 MiB).
    const BudgetSnapshot b48 = make_budget(14856ULL, 732ULL, 40ULL, 24ULL, 48ULL);
    const warp_feasibility_t f48 = MemoryGovernorCore::evaluate_feasibility(q4, b48, &cfg);
    EXPECT_EQ(f48.feasible, 1U);
    EXPECT_EQ(f48.recommended_ple_placement,
              static_cast<uint32_t>(WARP_PLE_PLACEMENT_NVME_IOURING));
    EXPECT_EQ(f48.host_ple_bytes, expected_iouring_ram);
    EXPECT_EQ(f48.host_ram_bytes, expected_iouring_ram);

    // 3. 64 GiB host (>= 60 GiB with headroom): AUTO -> HOST_RAM (10.90 GiB).
    const BudgetSnapshot b64 = make_budget(14856ULL, 732ULL, 52ULL, 24ULL, 64ULL);
    const warp_feasibility_t f64 = MemoryGovernorCore::evaluate_feasibility(q4, b64, &cfg);
    EXPECT_EQ(f64.feasible, 1U);
    EXPECT_EQ(f64.recommended_ple_placement, static_cast<uint32_t>(WARP_PLE_PLACEMENT_HOST_RAM));
    EXPECT_EQ(f64.host_ple_bytes, q4.ple.table_bytes);
    EXPECT_EQ(f64.host_ram_bytes, q4.ple.table_bytes);
    EXPECT_EQ(f64.max_achievable_context_tokens,
              binary_search_reference_solver(q4, b64, cfg, f64.recommended_kv_codec));

    // 4. 64 GiB host under live RAM pressure (20 GiB free < 17.34 GiB MoE + 10.90 GiB PLE):
    //    AUTO falls back cleanly to NVME_IOURING and remains feasible!
    const BudgetSnapshot b64_tight_ram = make_budget(14856ULL, 732ULL, 20ULL, 20ULL, 64ULL);
    const warp_feasibility_t f64_tight =
        MemoryGovernorCore::evaluate_feasibility(q4, b64_tight_ram, &cfg);
    EXPECT_EQ(f64_tight.feasible, 1U);
    EXPECT_EQ(f64_tight.recommended_ple_placement,
              static_cast<uint32_t>(WARP_PLE_PLACEMENT_NVME_IOURING));
    EXPECT_EQ(f64_tight.host_ple_bytes, expected_iouring_ram);

    // 5. Forced NVME_IOURING on 64 GiB host overrides AUTO cleanly.
    warp_model_config_t cfg_iouring = cfg;
    cfg_iouring.ple_placement = WARP_PLE_PLACEMENT_NVME_IOURING;
    const warp_feasibility_t f64_forced_io =
        MemoryGovernorCore::evaluate_feasibility(q4, b64, &cfg_iouring);
    EXPECT_EQ(f64_forced_io.feasible, 1U);
    EXPECT_EQ(f64_forced_io.recommended_ple_placement,
              static_cast<uint32_t>(WARP_PLE_PLACEMENT_NVME_IOURING));
    EXPECT_EQ(f64_forced_io.host_ple_bytes, expected_iouring_ram);
    EXPECT_EQ(f64_forced_io.host_ram_bytes, expected_iouring_ram);

    // 6. Forced HOST_RAM on 32 GiB host (24 GiB avail < 17.34 GiB MoE + 10.90 GiB PLE) triggers
    //    WARP_INFEASIBLE_HOST_RAM_BUDGET with nonzero ram_deficit_bytes.
    warp_model_config_t cfg_host_ram = cfg;
    cfg_host_ram.ple_placement = WARP_PLE_PLACEMENT_HOST_RAM;
    const warp_feasibility_t f32_forced_hr =
        MemoryGovernorCore::evaluate_feasibility(q4, b32, &cfg_host_ram);
    EXPECT_EQ(f32_forced_hr.feasible, 0U);
    EXPECT_EQ(f32_forced_hr.infeasible_reason,
              static_cast<uint32_t>(WARP_INFEASIBLE_HOST_RAM_BUDGET));
    EXPECT_EQ(f32_forced_hr.recommended_ple_placement,
              static_cast<uint32_t>(WARP_PLE_PLACEMENT_HOST_RAM));
    EXPECT_EQ(f32_forced_hr.host_ple_bytes, q4.ple.table_bytes);
    EXPECT_EQ(f32_forced_hr.host_ram_bytes, q4.ple.table_bytes);
    EXPECT_GT(f32_forced_hr.ram_deficit_bytes, 0ULL);

    // 7. RAM_PARKED charges host_ple_bytes into host_ram_bytes identically (0 B drift).
    warp_model_config_t cfg_park = cfg;
    cfg_park.target_residency = WARP_TARGET_RESIDENCY_RAM_PARKED;
    const warp_feasibility_t f64_park =
        MemoryGovernorCore::evaluate_feasibility(q4, b64, &cfg_park);
    EXPECT_EQ(f64_park.feasible, 1U);
    EXPECT_EQ(f64_park.recommended_ple_placement,
              static_cast<uint32_t>(WARP_PLE_PLACEMENT_HOST_RAM));
    EXPECT_EQ(f64_park.host_ple_bytes, q4.ple.table_bytes);
    EXPECT_EQ(f64_park.host_ram_bytes, q4.ple.table_bytes);

    // 8. Non-PLE model: AUTO -> AUTO (0 B), explicit NVME_IOURING / HOST_RAM -> UNSUPPORTED!
    const ModelFootprintSpec gemma = make_gemma4_spec();
    const warp_feasibility_t gemma_auto =
        MemoryGovernorCore::evaluate_feasibility(gemma, b64, &cfg);
    EXPECT_EQ(gemma_auto.feasible, 1U);
    EXPECT_EQ(gemma_auto.recommended_ple_placement, static_cast<uint32_t>(WARP_PLE_PLACEMENT_AUTO));
    EXPECT_EQ(gemma_auto.host_ple_bytes, 0ULL);

    for (const warp_ple_placement_t bad_ple :
         {WARP_PLE_PLACEMENT_NVME_IOURING, WARP_PLE_PLACEMENT_HOST_RAM}) {
        warp_model_config_t bad_cfg = cfg;
        bad_cfg.ple_placement = static_cast<uint32_t>(bad_ple);
        const warp_feasibility_t bad_f =
            MemoryGovernorCore::evaluate_feasibility(gemma, b64, &bad_cfg);
        EXPECT_EQ(bad_f.feasible, 0U);
        EXPECT_EQ(bad_f.infeasible_reason,
                  static_cast<uint32_t>(WARP_INFEASIBLE_UNSUPPORTED_PLE_PLACEMENT));
        EXPECT_EQ(bad_f.recommended_ple_placement, static_cast<uint32_t>(WARP_PLE_PLACEMENT_AUTO));
        EXPECT_EQ(bad_f.host_ple_bytes, 0ULL);

        MemoryGovernorCore gov(b64);
        const LoadPlanOutcome plan = gov.plan_load_or_reconfig(gemma, bad_cfg);
        EXPECT_EQ(plan.status, WARP_ERR_UNSUPPORTED);
        EXPECT_EQ(plan.feasibility.infeasible_reason,
                  static_cast<uint32_t>(WARP_INFEASIBLE_UNSUPPORTED_PLE_PLACEMENT));
    }

    // 9. Parse meta JSON & .warp with "qwen4_moe"/"qwen4_exp", "indexed_attention",
    //    indexer_head_dim/compress_ratio, and "ple" section without charging ple into host_ram!
    nlohmann::json layer_types = nlohmann::json::array();
    for (int i = 0; i < 40; ++i) {
        layer_types.push_back((i % 4 == 3) ? "indexed_attention" : "linear_attention");
    }
    for (const char* arch_str : {"qwen4_moe", "qwen4_exp", "qwen4exp"}) {
        const nlohmann::json meta = {
            {"arch", arch_str},
            {"pipeline", "A"},
            {"embed_placement", "vram"},
            {"hf_config",
             {
                 {"model_type", arch_str},
                 {"text_config",
                  {
                      {"vocab_size", 248320},
                      {"hidden_size", 2048},
                      {"num_hidden_layers", 40},
                      {"num_attention_heads", 16},
                      {"num_key_value_heads", 2},
                      {"head_dim", 256},
                      {"indexer_head_dim", 128},
                      {"indexer_compress_ratio", 4},
                      {"linear_num_key_heads", 16},
                      {"linear_num_value_heads", 32},
                      {"linear_key_head_dim", 128},
                      {"linear_value_head_dim", 128},
                      {"linear_conv_kernel_dim", 4},
                      {"max_position_embeddings", 1048576},
                      {"partial_rotary_factor", 0.25},
                      {"layer_types", layer_types},
                  }},
             }},
            {"footprint",
             {
                 {"dense", 4613734400ULL},
                 {"experts", 18119393280ULL},
                 {"ple", 11703119872ULL},
             }},
        };
        const auto parsed = ModelFootprintSpec::from_warp_meta_json(0U, meta.dump());
        ASSERT_TRUE(parsed.ok()) << arch_str << ": " << parsed.error;
        EXPECT_EQ(parsed.value->arch_id, static_cast<uint32_t>(WarpArchId::QWEN4EXP));
        EXPECT_EQ(parsed.value->kv.global_layers, 10U);
        EXPECT_EQ(parsed.value->gdn.layers, 30U);
        EXPECT_EQ(parsed.value->kv.qsa_indexer_head_dim, 128U);
        EXPECT_EQ(parsed.value->kv.qsa_indexer_compress_ratio, 4U);
        EXPECT_EQ(parsed.value->weights.host_ram_bytes, 0ULL);
        EXPECT_EQ(parsed.value->ple.table_bytes, 11703119872ULL);
        EXPECT_EQ(parsed.value->ple.iouring_ram_bytes, expected_iouring_ram);

        // C-ABI round-trip preserves all PLE + QSA indexer fields.
        const ModelFootprintSpec rt = ModelFootprintSpec::from_c(parsed.value->to_c());
        EXPECT_EQ(rt.ple.table_bytes, 11703119872ULL);
        EXPECT_EQ(rt.ple.iouring_ram_bytes, expected_iouring_ram);
        EXPECT_EQ(rt.kv.qsa_indexer_head_dim, 128U);
        EXPECT_EQ(rt.kv.qsa_indexer_compress_ratio, 4U);
    }

    // 10. inspect_warp_file inspects "ple" section as fallback even without footprint.ple.
    {
        const std::filesystem::path tmp_warp =
            std::filesystem::temp_directory_path() / "warp_test_feas_ple_section.warp";
        std::error_code ec;
        std::filesystem::remove(tmp_warp, ec);

        constexpr uint64_t kPleRawBytes = 65536ULL;
        const nlohmann::json meta = {
            {"arch", "qwen4_moe"},
            {"pipeline", "A"},
            {"embed_placement", "vram"},
            {"hf_config",
             {
                 {"model_type", "qwen4_moe"},
                 {"vocab_size", 248320},
                 {"hidden_size", 2048},
                 {"num_hidden_layers", 40},
                 {"num_attention_heads", 16},
                 {"num_key_value_heads", 2},
                 {"head_dim", 256},
                 {"indexer_head_dim", 128},
                 {"indexer_compress_ratio", 4},
                 {"linear_num_key_heads", 16},
                 {"linear_num_value_heads", 32},
                 {"linear_key_head_dim", 128},
                 {"linear_value_head_dim", 128},
                 {"max_position_embeddings", 1048576},
                 {"layer_types", layer_types},
             }},
            {"footprint", {{"dense", 4096}}},
        };
        const std::string meta_str = meta.dump();
        {
            auto writer_res = WarpWriter::create(tmp_warp, WarpArchId::QWEN4EXP);
            ASSERT_TRUE(writer_res.ok()) << writer_res.error;
            WarpWriter& w = *writer_res.value;
            ASSERT_TRUE(w.write_section(
                             "meta", kWarpAlign4K,
                             std::as_bytes(std::span<const char>(meta_str.data(), meta_str.size())))
                            .ok());
            ASSERT_TRUE(w.write_section("dense", kWarpAlign2M,
                                        std::vector<std::byte>(4096U, std::byte{0x11}))
                            .ok());
            ASSERT_TRUE(w.write_section("ple", kWarpAlign2M,
                                        std::vector<std::byte>(kPleRawBytes, std::byte{0x22}))
                            .ok());
            ASSERT_TRUE(w.finalize().ok());
        }

        warp_feasibility_model_spec_t c_spec{};
        c_spec.struct_size = static_cast<uint32_t>(sizeof(c_spec));
        ASSERT_EQ(warp_feasibility_inspect_path(tmp_warp.c_str(), &c_spec), WARP_OK);
        EXPECT_EQ(c_spec.host_ram_bytes, 0ULL);
        EXPECT_EQ(c_spec.ple_bytes, kPleRawBytes);
        EXPECT_EQ(c_spec.ple_iouring_ram_bytes, expected_iouring_ram);
        EXPECT_EQ(c_spec.global_layers, 10U);
        EXPECT_EQ(c_spec.gdn_layers, 30U);
        EXPECT_EQ(c_spec.qsa_indexer_head_dim, 128U);
        EXPECT_EQ(c_spec.qsa_indexer_compress_ratio, 4U);
        std::filesystem::remove(tmp_warp, ec);
    }

    // 11. BudgetSnapshot::from_prober, from_tier_and_host, and C-ABI shim propagate
    //     effective_host_total_bytes and reject invalid ple_placement / reserved_ple.
    {
        warp_prober_result_t prober{};
        prober.struct_size = static_cast<uint32_t>(sizeof(prober));
        prober.tier = static_cast<uint32_t>(WARP_TIER_16G);
        prober.sm_count = 36U;
        prober.vram_total_bytes = gib(16ULL);
        prober.vram_usable_bytes = mib(14856ULL);
        prober.base_runtime_overhead_bytes = mib(732ULL);
        prober.vram_budget_for_arenas_bytes = mib(14856ULL - 732ULL);
        prober.effective_host_total_bytes = gib(64ULL);
        prober.effective_host_avail_bytes = gib(52ULL);
        prober.max_pinned_ram_budget_bytes = gib(24ULL);

        warp_feasibility_budget_t c_budget{};
        c_budget.struct_size = static_cast<uint32_t>(sizeof(c_budget));
        ASSERT_EQ(warp_feasibility_budget_from_prober(&prober, &c_budget), WARP_OK);
        EXPECT_EQ(c_budget.effective_host_total_bytes, gib(64ULL));

        const BudgetSnapshot b_from_c = BudgetSnapshot::from_c(c_budget);
        EXPECT_EQ(b_from_c.host.effective_host_total_bytes, gib(64ULL));
        EXPECT_EQ(b_from_c.persistent_scratch_capacity_bytes, kDefaultPersistentScratchBytes);

        warp_prober_result_t prober96 = prober;
        prober96.tier = static_cast<uint32_t>(WARP_TIER_96G);
        prober96.vram_total_bytes = gib(96ULL);
        prober96.vram_usable_bytes = mib(94000ULL);
        prober96.vram_budget_for_arenas_bytes = mib(94000ULL - 1376ULL);
        const BudgetSnapshot b96_prober = BudgetSnapshot::from_prober(prober96);
        EXPECT_EQ(b96_prober.persistent_scratch_capacity_bytes, kHighVramPersistentScratchBytes);
        warp_feasibility_budget_t c_budget96 = b96_prober.to_c();
        c_budget96.persistent_scratch_capacity_bytes = 0ULL;
        EXPECT_EQ(BudgetSnapshot::from_c(c_budget96).persistent_scratch_capacity_bytes,
                  kHighVramPersistentScratchBytes);

        TierBudget tier{};
        tier.tier = WARP_TIER_16G;
        tier.vram_usable_bytes = mib(14856ULL);
        tier.base_runtime_overhead_bytes = mib(732ULL);
        tier.vram_budget_for_arenas_bytes = mib(14856ULL - 732ULL);
        HostMemorySnapshot hms{};
        hms.effective_host_total_bytes = gib(48ULL);
        hms.effective_host_avail_bytes = gib(40ULL);
        hms.max_pinned_ram_budget_bytes = gib(24ULL);
        const BudgetSnapshot b_th =
            BudgetSnapshot::from_tier_and_host(tier, hms, 36U, gib(16ULL), gib(1ULL));
        EXPECT_EQ(b_th.host.effective_host_total_bytes, gib(48ULL));
        EXPECT_EQ(b_th.persistent_scratch_capacity_bytes, kDefaultPersistentScratchBytes);
        TierBudget tier96 = tier;
        tier96.tier = WARP_TIER_96G;
        tier96.vram_usable_bytes = mib(94000ULL);
        EXPECT_EQ(BudgetSnapshot::from_tier_and_host(tier96, hms, 128U, gib(96ULL), gib(1ULL))
                      .persistent_scratch_capacity_bytes,
                  kHighVramPersistentScratchBytes);

        const warp_feasibility_model_spec_t c_q4 = q4.to_c();
        warp_feasibility_t out{};
        warp_model_config_t bad_enum = cfg;
        bad_enum.ple_placement = 3U;
        EXPECT_EQ(warp_feasibility_evaluate(&c_q4, &c_budget, &bad_enum, &out),
                  WARP_ERR_INVALID_ARG);
        warp_model_config_t bad_res = cfg;
        bad_res.reserved_ple = 1U;
        EXPECT_EQ(warp_feasibility_evaluate(&c_q4, &c_budget, &bad_res, &out),
                  WARP_ERR_INVALID_ARG);
    }
}

TEST(FeasibilityQwen4Phase22FixesTest,
     OneMillionContextBatch1To16ZeroFalseScratchQwenVitBorrowAndSafetensorsVisual) {
    const ModelFootprintSpec q4 = make_qwen4exp_qsa_spec();

    // 1. Bug 1: QWEN4EXP persistent scratch omits INT4 d_tma_slots (~5.25 MiB) and rope_hi
    //    (1 MiB @ 1M), accurately accounts QSA tail states + PLE conv state/stage, and NEVER trips
    //    false WARP_INFEASIBLE_PERSISTENT_SCRATCH across B=1,4,8,16 at 1M ctx (INT8 & NVFP4).
    {
        ModelFootprintSpec q4_no_moe = q4;
        q4_no_moe.moe = MoeSpec{};
        const uint64_t pers_with_moe = MemoryGovernorCore::estimate_persistent_scratch_bytes(
            q4, 1U, 1048576U, 512U, 64U, WARP_KV_CODEC_INT8);
        const uint64_t pers_no_moe = MemoryGovernorCore::estimate_persistent_scratch_bytes(
            q4_no_moe, 1U, 1048576U, 512U, 64U, WARP_KV_CODEC_INT8);
        // NVFP4_PLANES MoE metadata only: d_expert_slot (40960) + d_online_counts (40960) +
        // d_stream_ptrs[2] (4096) = 86,016 B (NO 5.25 MiB INT4 d_tma_slots!).
        EXPECT_EQ(pers_with_moe - pers_no_moe, 86016ULL);

        // Verify PLE conv_state + conv_stage delta matches libwarp_ple_host.a bit-for-bit.
        ModelFootprintSpec q4_no_ple = q4;
        q4_no_ple.ple = PleSpec{};
        const uint64_t pers_no_ple = MemoryGovernorCore::estimate_persistent_scratch_bytes(
            q4_no_ple, 4U, 1048576U, 512U, 64U, WARP_KV_CODEC_INT8);
        const uint64_t pers_with_ple = MemoryGovernorCore::estimate_persistent_scratch_bytes(
            q4, 4U, 1048576U, 512U, 64U, WARP_KV_CODEC_INT8);
        ple::PleConfig ple_cfg{};
        const uint64_t expected_ple_delta =
            ple::compute_ple_conv_state_bytes(ple_cfg, 4U) +
            ple::compute_ple_conv_stage_bytes(ple_cfg, 4U, ple::kPleMaxSpecWindow);
        EXPECT_EQ(pers_with_ple - pers_no_ple, expected_ple_delta);

        // Verify QSA tail state delta matches libwarp_qsa_host.a bit-for-bit (via 1-block ctx=1).
        qsa::QsaConfig qsa_cfg{};
        qsa_cfg.kv_codec = qsa::QsaKvCodec::Int8;
        const uint64_t expected_qsa_tail_b4 =
            qsa::compute_qsa_tail_state_bytes(qsa_cfg, 4U, 10U, qsa::kQsaMaxSpecWindow);
        EXPECT_EQ(expected_qsa_tail_b4, 4ULL * 10ULL * 11008ULL);

        // Verify 1M ctx across B={1, 4, 8, 16} for BOTH INT8 (56 tok/blk) and NVFP4+FWHT256
        // (96 tok/blk) on 96 GB GPU AND ample-VRAM budget: zero false PERSISTENT_SCRATCH!
        const BudgetSnapshot b96 = make_budget(94000ULL, 1376ULL, 128ULL, 64ULL, 128ULL);
        const BudgetSnapshot b256 = make_budget(250000ULL, 1376ULL, 256ULL, 128ULL, 256ULL);
        for (const uint32_t batch : {1U, 4U, 8U, 16U}) {
            for (const warp_kv_codec_t codec : {WARP_KV_CODEC_INT8, WARP_KV_CODEC_NVFP4_FWHT256}) {
                warp_model_config_t cfg{};
                cfg.struct_size = static_cast<uint32_t>(sizeof(cfg));
                cfg.max_batch = batch;
                cfg.max_context_tokens = 1048576U;
                cfg.max_chunk_tokens = 512U;
                cfg.kv_codec = static_cast<uint32_t>(codec);
                cfg.flags = WARP_MODEL_FLAG_DISABLE_PREFIX_CACHE;

                const warp_feasibility_t f256 =
                    MemoryGovernorCore::evaluate_feasibility(q4, b256, &cfg);
                EXPECT_EQ(f256.feasible, 1U)
                    << "B=" << batch << " codec=" << static_cast<uint32_t>(codec)
                    << " reason=" << f256.infeasible_reason;
                EXPECT_EQ(f256.infeasible_reason, static_cast<uint32_t>(WARP_INFEASIBLE_NONE));

                const warp_feasibility_t f96 =
                    MemoryGovernorCore::evaluate_feasibility(q4, b96, &cfg);
                EXPECT_NE(f96.infeasible_reason,
                          static_cast<uint32_t>(WARP_INFEASIBLE_PERSISTENT_SCRATCH))
                    << "B=" << batch << " codec=" << static_cast<uint32_t>(codec);
                EXPECT_EQ(f96.max_achievable_context_tokens,
                          binary_search_reference_solver(q4, b96, cfg, f96.recommended_kv_codec))
                    << "B=" << batch << " codec=" << static_cast<uint32_t>(codec);
            }
        }

        // On 96 GB GPU @ B=8, 1M ctx, AUTO must cleanly fall through INT8 (113 GiB VRAM) ->
        // NVFP4_FWHT256 (75 GiB VRAM) and succeed!
        warp_model_config_t auto_b8{};
        auto_b8.struct_size = static_cast<uint32_t>(sizeof(auto_b8));
        auto_b8.max_batch = 8U;
        auto_b8.max_context_tokens = 1048576U;
        auto_b8.kv_codec = WARP_KV_CODEC_AUTO;
        auto_b8.flags = WARP_MODEL_FLAG_DISABLE_PREFIX_CACHE;
        const warp_feasibility_t f_auto_b8 =
            MemoryGovernorCore::evaluate_feasibility(q4, b96, &auto_b8);
        EXPECT_EQ(f_auto_b8.feasible, 1U);
        EXPECT_EQ(f_auto_b8.recommended_kv_codec,
                  static_cast<uint32_t>(WARP_KV_CODEC_NVFP4_FWHT256));

        // Strict monotonic explicit cap: passing an explicit 8 MiB cap MUST reject a > 8 MiB
        // QWEN4EXP config (zero arch-specific override).
        BudgetSnapshot explicit_8m = b256;
        explicit_8m.persistent_scratch_capacity_bytes = 8ULL * kMiB;
        warp_model_config_t int8_b16{};
        int8_b16.struct_size = static_cast<uint32_t>(sizeof(int8_b16));
        int8_b16.max_batch = 16U;
        int8_b16.max_context_tokens = 1048576U;
        int8_b16.kv_codec = WARP_KV_CODEC_INT8;
        int8_b16.flags = WARP_MODEL_FLAG_DISABLE_PREFIX_CACHE;
        EXPECT_GT(MemoryGovernorCore::estimate_persistent_scratch_bytes(q4, 16U, 1048576U, 512U,
                                                                        64U, WARP_KV_CODEC_INT8),
                  8ULL * kMiB);
        const warp_feasibility_t f_8m =
            MemoryGovernorCore::evaluate_feasibility(q4, explicit_8m, &int8_b16);
        EXPECT_EQ(f_8m.feasible, 0U);
        EXPECT_EQ(f_8m.infeasible_reason,
                  static_cast<uint32_t>(WARP_INFEASIBLE_PERSISTENT_SCRATCH));
    }

    // 2. Bug 2: qwen_vit vision_config borrow pages support up to 680 pages (exact 456 pages for
    //    production Qwen4-35B-A3B QwenViT), while Gemma 4 remains capped at 180 pages.
    {
        const nlohmann::json qwen_vis_meta = {
            {"arch", "qwen4_moe"},
            {"pipeline", "A"},
            {"embed_placement", "pinned_ram"},
            {"capabilities", {{"chat", true}, {"vision", true}, {"moe", true}, {"ple", true}}},
            {"hf_config",
             {
                 {"model_type", "qwen4_moe"},
                 {"text_config",
                  {
                      {"vocab_size", 248320},
                      {"hidden_size", 2048},
                      {"num_hidden_layers", 40},
                      {"num_attention_heads", 16},
                      {"num_key_value_heads", 2},
                      {"head_dim", 256},
                      {"max_position_embeddings", 1048576},
                  }},
             }},
            {"footprint", {{"dense", 4096}, {"vision", 893145088ULL}}},
            {"vision_config",
             {
                 {"vision_arch", "qwen_vit"},
                 {"num_layers", 27U},
                 {"hidden_size", 1152U},
                 {"num_heads", 16U},
                 {"head_dim", 72U},
                 {"intermediate_size", 4304U},
                 {"out_hidden_size", 2048U},
                 {"patch_size", 16U},
                 {"spatial_merge_size", 2U},
                 {"temporal_patch_size", 2U},
                 {"num_position_embeddings", 2304U},
                 {"longest_edge", 16777216ULL},
                 {"non_layer_bytes", 8849664ULL},
                 {"max_layer_bytes", 30479104ULL},
                 {"merger_offset", 831785472ULL},
                 {"merger_bytes", 61359616ULL},
             }},
        };

        // Computed fallback without explicit encoder_borrow_pages -> exact 456 pages!
        const auto parsed_calc = ModelFootprintSpec::from_warp_meta_json(
            static_cast<uint32_t>(WarpArchId::QWEN4EXP), qwen_vis_meta.dump());
        ASSERT_TRUE(parsed_calc.ok()) << parsed_calc.error;
        EXPECT_EQ(parsed_calc.value->vision.bytes, round_up_u64(893145088ULL, kVmmPageBytes));
        EXPECT_EQ(parsed_calc.value->vision.encoder_borrow_pages, 456U);

        // Explicit encoder_borrow_pages honored up to 680 and clamped above 680.
        nlohmann::json explicit_meta = qwen_vis_meta;
        explicit_meta["vision_config"]["encoder_borrow_pages"] = 512U;
        const auto parsed_512 = ModelFootprintSpec::from_warp_meta_json(
            static_cast<uint32_t>(WarpArchId::QWEN4EXP), explicit_meta.dump());
        ASSERT_TRUE(parsed_512.ok()) << parsed_512.error;
        EXPECT_EQ(parsed_512.value->vision.encoder_borrow_pages, 512U);

        explicit_meta["vision_config"]["encoder_borrow_pages"] = 999U;
        const auto parsed_clamped = ModelFootprintSpec::from_warp_meta_json(
            static_cast<uint32_t>(WarpArchId::QWEN4EXP), explicit_meta.dump());
        ASSERT_TRUE(parsed_clamped.ok()) << parsed_clamped.error;
        EXPECT_EQ(parsed_clamped.value->vision.encoder_borrow_pages, 680U);

        // Overflow guard: near-UINT64_MAX head_dim in qwen_vit clamps cleanly to 680 pages.
        nlohmann::json overflow_hd_meta = qwen_vis_meta;
        overflow_hd_meta["vision_config"]["head_dim"] = std::numeric_limits<uint64_t>::max() - 4ULL;
        const auto parsed_ov = ModelFootprintSpec::from_warp_meta_json(
            static_cast<uint32_t>(WarpArchId::QWEN4EXP), overflow_hd_meta.dump());
        ASSERT_TRUE(parsed_ov.ok()) << parsed_ov.error;
        EXPECT_EQ(parsed_ov.value->vision.encoder_borrow_pages, 680U);

        // Gemma 4 vision borrow pages remain clamped at 180 even with encoder_borrow_pages = 500
        // or huge activation dimensions.
        const nlohmann::json gemma_huge_vis_meta = {
            {"arch", "gemma4"},
            {"pipeline", "A"},
            {"embed_placement", "vram"},
            {"capabilities", {{"chat", true}, {"vision", true}, {"moe", true}}},
            {"hf_config",
             {
                 {"model_type", "gemma4"},
                 {"vocab_size", 262144},
                 {"hidden_size", 2816},
                 {"num_hidden_layers", 30},
                 {"num_attention_heads", 16},
                 {"num_key_value_heads", 8},
                 {"head_dim", 256},
                 {"max_position_embeddings", 262144},
             }},
            {"footprint", {{"dense", 4096}, {"vision", 1145594880ULL}}},
            {"vision_config",
             {
                 {"num_layers", 27U},
                 {"hidden_size", 65536U},
                 {"intermediate_size", 131072U},
                 {"pooling_kernel_size", 4U},
                 {"max_soft_tokens", 100000U},
                 {"non_layer_bytes", 512ULL * kMiB},
                 {"max_layer_bytes", 512ULL * kMiB},
                 {"encoder_borrow_pages", 500U},
             }},
        };
        const auto parsed_gemma_huge = ModelFootprintSpec::from_warp_meta_json(
            static_cast<uint32_t>(WarpArchId::GEMMA4), gemma_huge_vis_meta.dump());
        ASSERT_TRUE(parsed_gemma_huge.ok()) << parsed_gemma_huge.error;
        EXPECT_EQ(parsed_gemma_huge.value->vision.encoder_borrow_pages, 180U);
    }

    // 3. Bug 3: Safetensors directory inspection for QWEN4EXP routes model.visual.* / visual.*
    //    into vision_bytes (with 456 borrow pages) while still skipping mtp.*.
    {
        const std::filesystem::path tmp_dir =
            std::filesystem::temp_directory_path() / "warp_test_feas_st_qwen4_visual";
        std::error_code ec;
        std::filesystem::remove_all(tmp_dir, ec);
        ASSERT_TRUE(std::filesystem::create_directories(tmp_dir, ec));

        const nlohmann::json cfg_json = {
            {"model_type", "qwen4_moe"},
            {"text_config",
             {
                 {"vocab_size", 248320},
                 {"hidden_size", 2048},
                 {"num_hidden_layers", 4},
                 {"num_attention_heads", 16},
                 {"num_key_value_heads", 2},
                 {"head_dim", 256},
                 {"linear_num_key_heads", 16},
                 {"linear_num_value_heads", 32},
                 {"linear_key_head_dim", 128},
                 {"linear_value_head_dim", 128},
                 {"linear_conv_kernel_dim", 4},
                 {"max_position_embeddings", 1048576},
                 {"layer_types",
                  {"linear_attention", "linear_attention", "linear_attention", "full_attention"}},
             }},
        };
        {
            std::ofstream ofs(tmp_dir / "config.json");
            ofs << cfg_json.dump(2);
        }
        write_minimal_safetensors(tmp_dir / "model.safetensors",
                                  {
                                      {"model.language_model.embed_tokens.weight", 8192ULL},
                                      {"model.language_model.layers.0.weight", 65536ULL},
                                      {"model.visual.patch_embed.proj.weight", 131072ULL},
                                      {"visual.pos_embed.weight", 65536ULL},
                                      {"mtp.fc_hidden.weight", 32768ULL},
                                      {"model.mtp.norm.weight", 32768ULL},
                                  });

        const auto res = ModelFootprintSpec::from_path(tmp_dir);
        std::filesystem::remove_all(tmp_dir, ec);
        ASSERT_TRUE(res.ok()) << res.error;
        EXPECT_EQ(res.value->arch_id, static_cast<uint32_t>(WarpArchId::QWEN4EXP));
        EXPECT_EQ(res.value->vision.bytes, kVmmPageBytes);
        EXPECT_EQ(res.value->vision.encoder_borrow_pages, 456U);
        EXPECT_EQ(res.value->weights.vram_bytes, kVmmPageBytes);
        EXPECT_EQ(res.value->weights.pinned_embed_bytes, 8192ULL);
    }

    // 4. Regression: qwen3_5 Safetensors inspection still skips visual.* and model.visual.*.
    {
        const std::filesystem::path tmp_dir =
            std::filesystem::temp_directory_path() / "warp_test_feas_st_qwen35_skip_visual";
        std::error_code ec;
        std::filesystem::remove_all(tmp_dir, ec);
        ASSERT_TRUE(std::filesystem::create_directories(tmp_dir, ec));

        const nlohmann::json cfg_json = {
            {"model_type", "qwen3_5"},
            {"text_config",
             {
                 {"vocab_size", 248320},
                 {"hidden_size", 2560},
                 {"num_hidden_layers", 4},
                 {"num_attention_heads", 16},
                 {"num_key_value_heads", 4},
                 {"head_dim", 256},
                 {"full_attention_interval", 4},
                 {"linear_num_key_heads", 16},
                 {"linear_num_value_heads", 32},
                 {"linear_key_head_dim", 128},
                 {"linear_value_head_dim", 128},
                 {"linear_conv_kernel_dim", 4},
                 {"max_position_embeddings", 262144},
             }},
        };
        {
            std::ofstream ofs(tmp_dir / "config.json");
            ofs << cfg_json.dump(2);
        }
        write_minimal_safetensors(tmp_dir / "model.safetensors",
                                  {
                                      {"model.language_model.embed_tokens.weight", 8192ULL},
                                      {"model.language_model.layers.0.weight", 65536ULL},
                                      {"model.visual.patch_embed.proj.weight", 131072ULL},
                                      {"visual.pos_embed.weight", 65536ULL},
                                  });

        const auto res = ModelFootprintSpec::from_path(tmp_dir);
        std::filesystem::remove_all(tmp_dir, ec);
        ASSERT_TRUE(res.ok()) << res.error;
        EXPECT_EQ(res.value->arch_id, static_cast<uint32_t>(WarpArchId::QWEN3_5));
        EXPECT_EQ(res.value->vision.bytes, 0ULL);
        EXPECT_EQ(res.value->vision.encoder_borrow_pages, 0U);
        EXPECT_EQ(res.value->weights.vram_bytes, kVmmPageBytes);
    }
}

[[nodiscard]] ModelFootprintSpec make_qwen4_dflash2_spec() noexcept {
    constexpr uint64_t kVramBodyBytes = 166723584ULL;         // 159.0 MiB (NVFP4_PLANES + BF16)
    constexpr uint64_t kVramBaseCodebookBytes = 24576000ULL;  // 23.4375 MiB (24k * 256 * 2 * 2)
    constexpr uint64_t kPinnedCodebookBytes = 254279680ULL;   // 242.50 MiB (248320 * 256 * 2 * 2)
    constexpr uint64_t kVramSlotRingBytes = 10813440ULL;      // 10.3125 MiB/slot (5L * 2112 * 1024)
    constexpr uint64_t kColOfBytes = 248320ULL * sizeof(int32_t);
    constexpr uint64_t kTapStagingBytes = 5ULL * (512ULL + 16ULL) * 2048ULL * sizeof(uint16_t);
    constexpr uint64_t kWorkingScratchBytes = 4ULL * kMiB;

    ModelFootprintSpec s = make_qwen4exp_qsa_spec();
    s.supported_speculative_mask = WARP_SPEC_MASK_ENABLED | WARP_SPEC_MASK_SUFFIX_ONLY;
    s.weights.vram_bytes = align_up_u64(mib(2238ULL), kVmmPageBytes); // ~2.185 GiB dense
    s.weights.pinned_embed_bytes = align_up_u64(248320ULL * 2048ULL * 2ULL, kPageAlign4K);
    s.weights.vram_drafter_bytes = round_up_u64(kVramBodyBytes + kVramBaseCodebookBytes +
                                                    kColOfBytes + kTapStagingBytes +
                                                    kWorkingScratchBytes,
                                                kVmmPageBytes); // 198 MiB
    s.weights.pinned_drafter_bytes = kPinnedCodebookBytes;
    s.weights.vram_drafter_slot_bytes = kVramSlotRingBytes;
    s.vision.bytes = round_up_u64(893145088ULL, kVmmPageBytes); // 0.832 GiB QwenViT
    s.vision.encoder_borrow_pages = 456U;
    return s;
}

TEST(FeasibilityDflash2Test, InspectsWarpAndMetaJsonRoundTripsCAbiAndRejectsMalformed) {
    constexpr uint64_t kVramBodyBytes = 166723584ULL;
    constexpr uint64_t kVramBaseCodebookBytes = 24576000ULL;
    constexpr uint64_t kPinnedCodebookBytes = 254279680ULL;
    constexpr uint64_t kVramSlotRingBytes = 10813440ULL;
    constexpr uint64_t kVocabSize = 248320ULL;
    constexpr uint64_t kHiddenSize = 2048ULL;
    constexpr uint64_t kTapStagingBytes = 5ULL * (512ULL + 16ULL) * kHiddenSize * sizeof(uint16_t);
    constexpr uint64_t kWorkingScratchBytes = 4ULL * kMiB;
    const uint64_t expected_vram_drafter =
        round_up_u64(kVramBodyBytes + kVramBaseCodebookBytes + (kVocabSize * sizeof(int32_t)) +
                         kTapStagingBytes + kWorkingScratchBytes,
                     kVmmPageBytes);
    ASSERT_EQ(expected_vram_drafter, mib(198ULL));

    nlohmann::json layer_types = nlohmann::json::array();
    for (int i = 0; i < 40; ++i) {
        layer_types.push_back((i % 4 == 3) ? "indexed_attention" : "linear_attention");
    }
    const nlohmann::json meta = {
        {"arch", "qwen4exp"},
        {"pipeline", "A"},
        {"embed_placement", "pinned_ram"},
        {"capabilities",
         {
             {"chat", true},
             {"dflash", true},
             {"suffix_drafter", true},
             {"moe", true},
             {"ple", true},
         }},
        {"hf_config",
         {
             {"model_type", "qwen4exp"},
             {"text_config",
              {
                  {"vocab_size", kVocabSize},
                  {"hidden_size", kHiddenSize},
                  {"num_hidden_layers", 40},
                  {"num_attention_heads", 16},
                  {"num_key_value_heads", 2},
                  {"head_dim", 256},
                  {"indexer_head_dim", 128},
                  {"indexer_compress_ratio", 4},
                  {"linear_num_key_heads", 16},
                  {"linear_num_value_heads", 32},
                  {"linear_key_head_dim", 128},
                  {"linear_value_head_dim", 128},
                  {"linear_conv_kernel_dim", 4},
                  {"max_position_embeddings", 1048576},
                  {"partial_rotary_factor", 0.25},
                  {"layer_types", layer_types},
              }},
         }},
        {"drafter",
         {
             {"type", "dflash2"},
             {"block_size", 8U},
             {"is_causal", true},
             {"sliding_window", 2048U},
             {"num_layers", 5U},
             {"hidden_size", kHiddenSize},
             {"vocab_size", kVocabSize},
             {"target_layer_ids", {19U, 23U, 27U, 31U, 35U}},
             {"vram_body_bytes", kVramBodyBytes},
             {"vram_base_codebook_bytes", kVramBaseCodebookBytes},
             {"pinned_codebook_bytes", kPinnedCodebookBytes},
             {"vram_slot_ring_bytes", kVramSlotRingBytes},
         }},
        {"footprint",
         {
             {"dense", 4096ULL},
             {std::string(kSectionDrafterVocab), 96032ULL},
             {std::string(kSectionDrafterDflash2), kVramBodyBytes + kPinnedCodebookBytes},
         }},
    };

    // 1. from_warp_meta_json accurately parses DFlash 2 VRAM, slot-ring, and pinned footprints.
    const auto from_json = ModelFootprintSpec::from_warp_meta_json(
        static_cast<uint32_t>(WarpArchId::QWEN4EXP), meta.dump());
    ASSERT_TRUE(from_json.ok()) << from_json.error;
    EXPECT_EQ(from_json.value->weights.vram_bytes, kVmmPageBytes);
    EXPECT_EQ(from_json.value->weights.vram_drafter_bytes, expected_vram_drafter);
    EXPECT_EQ(from_json.value->weights.vram_drafter_slot_bytes, kVramSlotRingBytes);
    EXPECT_EQ(from_json.value->weights.pinned_drafter_bytes, kPinnedCodebookBytes);
    EXPECT_EQ(from_json.value->supported_speculative_mask,
              WARP_SPEC_MASK_ENABLED | WARP_SPEC_MASK_SUFFIX_ONLY);

    // 2. Real .warp container inspection via C-ABI (ALIGN_4K drafter/vocab before ALIGN_2M).
    const std::filesystem::path tmp_warp =
        std::filesystem::temp_directory_path() / "warp_test_feas_drafter_dflash2.warp";
    std::error_code ec;
    std::filesystem::remove(tmp_warp, ec);
    const std::string meta_str = meta.dump();
    {
        auto writer_res = WarpWriter::create(tmp_warp, WarpArchId::QWEN4EXP);
        ASSERT_TRUE(writer_res.ok()) << writer_res.error;
        WarpWriter& w = *writer_res.value;
        ASSERT_TRUE(
            w.write_section("meta", kWarpAlign4K,
                            std::as_bytes(std::span<const char>(meta_str.data(), meta_str.size())))
                .ok());
        ASSERT_TRUE(w.write_section(kSectionDrafterVocab, kWarpAlign4K,
                                    std::vector<std::byte>(4096U, std::byte{0x12}))
                        .ok());
        ASSERT_TRUE(w.write_section("dense", kWarpAlign2M,
                                    std::vector<std::byte>(4096U, std::byte{0x34}))
                        .ok());
        ASSERT_TRUE(w.write_section(kSectionDrafterDflash2, kWarpAlign2M,
                                    std::vector<std::byte>(4096U, std::byte{0x56}))
                        .ok());
        ASSERT_TRUE(w.finalize().ok());
    }

    warp_feasibility_model_spec_t c_spec{};
    c_spec.struct_size = static_cast<uint32_t>(sizeof(c_spec));
    ASSERT_EQ(warp_feasibility_inspect_path(tmp_warp.c_str(), &c_spec), WARP_OK);
    std::filesystem::remove(tmp_warp, ec);

    EXPECT_EQ(c_spec.vram_weights_bytes, kVmmPageBytes);
    EXPECT_EQ(c_spec.vram_drafter_bytes, expected_vram_drafter);
    EXPECT_EQ(c_spec.vram_drafter_slot_bytes, kVramSlotRingBytes);
    EXPECT_EQ(c_spec.pinned_drafter_bytes, kPinnedCodebookBytes);
    EXPECT_EQ(c_spec.supported_speculative_mask,
              WARP_SPEC_MASK_ENABLED | WARP_SPEC_MASK_SUFFIX_ONLY);

    const ModelFootprintSpec rt = ModelFootprintSpec::from_c(c_spec);
    EXPECT_EQ(rt.weights.vram_drafter_bytes, expected_vram_drafter);
    EXPECT_EQ(rt.weights.vram_drafter_slot_bytes, kVramSlotRingBytes);
    EXPECT_EQ(rt.weights.pinned_drafter_bytes, kPinnedCodebookBytes);
    const warp_feasibility_model_spec_t rt_c = rt.to_c();
    EXPECT_EQ(rt_c.vram_drafter_bytes, expected_vram_drafter);
    EXPECT_EQ(rt_c.vram_drafter_slot_bytes, kVramSlotRingBytes);
    EXPECT_EQ(rt_c.pinned_drafter_bytes, kPinnedCodebookBytes);

    // 3. Negative controls: missing drafter/vocab, missing meta.drafter, mixed MTP+DFlash2,
    //    and uint64 overflow in meta.drafter must fail cleanly.
    {
        nlohmann::json no_vocab = meta;
        no_vocab["footprint"].erase(std::string(kSectionDrafterVocab));
        EXPECT_FALSE(ModelFootprintSpec::from_warp_meta_json(
                         static_cast<uint32_t>(WarpArchId::QWEN4EXP), no_vocab.dump())
                         .ok());

        nlohmann::json no_meta = meta;
        no_meta.erase("drafter");
        EXPECT_FALSE(ModelFootprintSpec::from_warp_meta_json(
                         static_cast<uint32_t>(WarpArchId::QWEN4EXP), no_meta.dump())
                         .ok());

        nlohmann::json both_drafters = meta;
        both_drafters["footprint"][std::string(kSectionDrafterMtp)] = 4096ULL;
        EXPECT_FALSE(ModelFootprintSpec::from_warp_meta_json(
                         static_cast<uint32_t>(WarpArchId::QWEN4EXP), both_drafters.dump())
                         .ok());

        nlohmann::json overflow_meta = meta;
        overflow_meta["drafter"]["vocab_size"] = std::numeric_limits<uint64_t>::max();
        EXPECT_FALSE(ModelFootprintSpec::from_warp_meta_json(
                         static_cast<uint32_t>(WarpArchId::QWEN4EXP), overflow_meta.dump())
                         .ok());
    }

    // 4. Tap staging bytes align up to kWarpPlaneAlign (256 B) before 2 MiB VMM rounding,
    //    matching dflash2_host.cpp byte-for-byte even when raw tap bytes are non-256 B multiples.
    {
        nlohmann::json aligned_tap_meta = meta;
        aligned_tap_meta["drafter"]["target_layer_ids"] = nlohmann::json::array({19U});
        aligned_tap_meta["drafter"]["hidden_size"] = 1ULL;
        aligned_tap_meta["drafter"]["vocab_size"] = 65ULL;
        aligned_tap_meta["drafter"]["vram_body_bytes"] = 2093056ULL;
        aligned_tap_meta["drafter"]["vram_base_codebook_bytes"] = 2560ULL;
        aligned_tap_meta["drafter"]["pinned_codebook_bytes"] = 4096ULL;
        aligned_tap_meta["drafter"]["vram_slot_ring_bytes"] = 4096ULL;
        // Raw tap = 1 * 528 * 1 * 2 = 1056 B (would stay <= 6 MiB); aligned = 1280 B (> 6 MiB).
        const auto res = ModelFootprintSpec::from_warp_meta_json(
            static_cast<uint32_t>(WarpArchId::QWEN4EXP), aligned_tap_meta.dump());
        ASSERT_TRUE(res.ok()) << res.error;
        EXPECT_EQ(res.value->weights.vram_drafter_bytes, mib(8ULL));
    }
}

TEST(FeasibilityDflash2Test, ZeroDriftActiveDisabledSuffixParkedAndGraphPoolAccounting) {
    const ModelFootprintSpec q4 = make_qwen4_dflash2_spec();
    const BudgetSnapshot b32 = make_budget(30500ULL, 1272ULL, 56ULL, 28ULL, 64ULL);

    warp_model_config_t cfg{};
    cfg.struct_size = static_cast<uint32_t>(sizeof(cfg));
    cfg.max_batch = 4U;
    cfg.max_context_tokens = 32768U;
    cfg.max_chunk_tokens = 512U;
    cfg.flags = WARP_MODEL_FLAG_DISABLE_PREFIX_CACHE;
    cfg.vision_mode = WARP_VISION_MODE_DISABLED;
    cfg.ple_placement = WARP_PLE_PLACEMENT_NVME_IOURING;

    cfg.speculative = WARP_SPECULATIVE_DISABLED;
    const warp_feasibility_t f_off = MemoryGovernorCore::evaluate_feasibility(q4, b32, &cfg);
    cfg.speculative = WARP_SPECULATIVE_SUFFIX_ONLY;
    const warp_feasibility_t f_suf = MemoryGovernorCore::evaluate_feasibility(q4, b32, &cfg);
    cfg.speculative = WARP_SPECULATIVE_ENABLED;
    const warp_feasibility_t f_on = MemoryGovernorCore::evaluate_feasibility(q4, b32, &cfg);
    cfg.speculative = WARP_SPECULATIVE_AUTO;
    const warp_feasibility_t f_auto = MemoryGovernorCore::evaluate_feasibility(q4, b32, &cfg);

    ASSERT_EQ(f_off.feasible, 1U);
    ASSERT_EQ(f_suf.feasible, 1U);
    ASSERT_EQ(f_on.feasible, 1U);
    ASSERT_EQ(f_auto.feasible, 1U);

    // 1. DISABLED and SUFFIX_ONLY charge strictly 0 B drafter VRAM and 0 B drafter Pinned RAM.
    EXPECT_EQ(f_off.vram_weights_bytes, q4.weights.vram_bytes);
    EXPECT_EQ(f_off.pinned_drafter_bytes, 0ULL);
    EXPECT_EQ(f_off.vram_drafter_slot_bytes, 0ULL);
    EXPECT_EQ(f_suf.vram_weights_bytes, q4.weights.vram_bytes);
    EXPECT_EQ(f_suf.pinned_drafter_bytes, 0ULL);
    EXPECT_EQ(f_suf.vram_drafter_slot_bytes, 0ULL);
    EXPECT_EQ(f_suf.pinned_ram_bytes, f_off.pinned_ram_bytes);

    // 2. ENABLED and AUTO charge vram_drafter_bytes + round_up_2m(B * 10,813,440) VRAM and
    //    exact 254,279,680 B pinned (+ pinned/36 kernel RAM + pinned/512 GPU MMU VRAM).
    const uint64_t expected_slot_vram_b4 =
        round_up_u64(4ULL * q4.weights.vram_drafter_slot_bytes, kVmmPageBytes);
    ASSERT_EQ(expected_slot_vram_b4, mib(42ULL));
    const uint64_t expected_weights_on =
        q4.weights.vram_bytes + q4.weights.vram_drafter_bytes + expected_slot_vram_b4;
    EXPECT_EQ(f_on.vram_weights_bytes, expected_weights_on);
    EXPECT_EQ(f_auto.vram_weights_bytes, expected_weights_on);
    EXPECT_EQ(f_on.vram_drafter_slot_bytes, q4.weights.vram_drafter_slot_bytes);
    EXPECT_EQ(f_auto.vram_drafter_slot_bytes, q4.weights.vram_drafter_slot_bytes);
    EXPECT_EQ(f_on.pinned_drafter_bytes, q4.weights.pinned_drafter_bytes);
    EXPECT_EQ(f_auto.pinned_drafter_bytes, q4.weights.pinned_drafter_bytes);
    EXPECT_EQ(f_on.pinned_ram_bytes, f_off.pinned_ram_bytes + q4.weights.pinned_drafter_bytes);
    EXPECT_EQ(f_on.pinned_driver_ram_overhead_bytes,
              pinned_driver_ram_overhead_bytes(f_on.pinned_ram_bytes));
    EXPECT_EQ(f_on.vram_mmu_overhead_bytes, pinned_mmu_vram_overhead_bytes(f_on.pinned_ram_bytes));
    EXPECT_EQ(f_on.vram_runtime_overhead_bytes, b32.vram_reserved_runtime_overhead_bytes);
    EXPECT_EQ(f_on.vram_total_required_bytes, f_on.vram_weights_bytes + f_on.vram_moe_budget_bytes +
                                                  f_on.vram_vision_bytes + f_on.vram_audio_bytes +
                                                  f_on.vram_kv_budget_bytes + f_on.vram_gdn_bytes +
                                                  f_on.vram_runtime_overhead_bytes +
                                                  f_on.vram_mmu_overhead_bytes);
    EXPECT_EQ(f_on.max_achievable_context_tokens,
              binary_search_reference_solver(q4, b32, cfg, f_on.recommended_kv_codec));

    // 3. RAM_PARKED charges strictly 0 B VRAM, 0 B Pinned RAM, and 0 B weight parking
    //    (host_mlocked_bytes / host_ram_bytes) for DFlash 2.
    warp_model_config_t park_cfg = cfg;
    park_cfg.target_residency = WARP_TARGET_RESIDENCY_RAM_PARKED;
    park_cfg.speculative = WARP_SPECULATIVE_DISABLED;
    const warp_feasibility_t p_off = MemoryGovernorCore::evaluate_feasibility(q4, b32, &park_cfg);
    park_cfg.speculative = WARP_SPECULATIVE_ENABLED;
    const warp_feasibility_t p_on = MemoryGovernorCore::evaluate_feasibility(q4, b32, &park_cfg);
    EXPECT_EQ(p_on.feasible, 1U);
    EXPECT_EQ(p_on.vram_weights_bytes, 0ULL);
    EXPECT_EQ(p_on.vram_drafter_slot_bytes, 0ULL);
    EXPECT_EQ(p_on.pinned_drafter_bytes, 0ULL);
    EXPECT_EQ(p_on.pinned_ram_bytes, p_off.pinned_ram_bytes);
    EXPECT_EQ(p_on.pinned_driver_ram_overhead_bytes, p_off.pinned_driver_ram_overhead_bytes);
    EXPECT_EQ(p_on.vram_mmu_overhead_bytes, p_off.vram_mmu_overhead_bytes);
    EXPECT_EQ(p_on.vram_total_required_bytes, p_off.vram_total_required_bytes);
    EXPECT_EQ(p_on.host_mlocked_bytes, p_off.host_mlocked_bytes);
    EXPECT_EQ(p_on.host_ram_bytes, p_off.host_ram_bytes);
    EXPECT_EQ(p_on.host_mlocked_bytes, q4.weights.vram_bytes + q4.moe.vram_experts_bytes);

    BudgetSnapshot b32_no_mlock = b32;
    b32_no_mlock.host.rlimit_memlock_remaining_bytes = 0ULL;
    park_cfg.speculative = WARP_SPECULATIVE_DISABLED;
    const warp_feasibility_t p_deg_off =
        MemoryGovernorCore::evaluate_feasibility(q4, b32_no_mlock, &park_cfg);
    park_cfg.speculative = WARP_SPECULATIVE_ENABLED;
    const warp_feasibility_t p_deg_on =
        MemoryGovernorCore::evaluate_feasibility(q4, b32_no_mlock, &park_cfg);
    EXPECT_EQ(p_deg_on.feasible, 1U);
    EXPECT_EQ(p_deg_on.host_mlocked_bytes, 0ULL);
    EXPECT_EQ(p_deg_on.host_ram_bytes, p_deg_off.host_ram_bytes);

    // 4. Negative control: overflowing vram_drafter_slot_bytes saturates and fails VRAM budget
    //    instead of wrapping uint64_t into a false feasible == 1.
    {
        ModelFootprintSpec overflow_moe = q4;
        overflow_moe.weights.vram_drafter_slot_bytes = std::numeric_limits<uint64_t>::max() / 2ULL;
        cfg.max_batch = 4U;
        cfg.speculative = WARP_SPECULATIVE_ENABLED;
        const warp_feasibility_t f_ov_moe =
            MemoryGovernorCore::evaluate_feasibility(overflow_moe, b32, &cfg);
        EXPECT_EQ(f_ov_moe.feasible, 0U);
        EXPECT_EQ(f_ov_moe.infeasible_reason,
                  static_cast<uint32_t>(WARP_INFEASIBLE_VRAM_BUDGET));
        EXPECT_GT(f_ov_moe.vram_deficit_bytes, 0ULL);
        EXPECT_EQ(f_ov_moe.max_achievable_context_tokens, 0U);

        ModelFootprintSpec overflow_dense = overflow_moe;
        overflow_dense.moe = {};
        const warp_feasibility_t f_ov_dense =
            MemoryGovernorCore::evaluate_feasibility(overflow_dense, b32, &cfg);
        EXPECT_EQ(f_ov_dense.feasible, 0U);
        EXPECT_EQ(f_ov_dense.infeasible_reason,
                  static_cast<uint32_t>(WARP_INFEASIBLE_VRAM_BUDGET));
        EXPECT_GT(f_ov_dense.vram_deficit_bytes, 0ULL);
        EXPECT_EQ(f_ov_dense.max_achievable_context_tokens, 0U);
    }

    // 5. Negative control: tight host pinned budget passes DISABLED/SUFFIX_ONLY but rejects
    //    ENABLED when the extra 242.50 MiB (+ pinned/36) overflows max_pinned_ram_budget_bytes.
    BudgetSnapshot b_tight_pin = b32;
    const uint64_t off_pinned_with_tax =
        f_off.pinned_ram_bytes + f_off.pinned_driver_ram_overhead_bytes;
    b_tight_pin.host.pinned_budget_bytes = off_pinned_with_tax + mib(128ULL);
    cfg.speculative = WARP_SPECULATIVE_DISABLED;
    EXPECT_EQ(MemoryGovernorCore::evaluate_feasibility(q4, b_tight_pin, &cfg).feasible, 1U);
    cfg.speculative = WARP_SPECULATIVE_SUFFIX_ONLY;
    EXPECT_EQ(MemoryGovernorCore::evaluate_feasibility(q4, b_tight_pin, &cfg).feasible, 1U);
    cfg.speculative = WARP_SPECULATIVE_ENABLED;
    const warp_feasibility_t f_pin_fail =
        MemoryGovernorCore::evaluate_feasibility(q4, b_tight_pin, &cfg);
    EXPECT_EQ(f_pin_fail.feasible, 0U);
    EXPECT_EQ(f_pin_fail.infeasible_reason,
              static_cast<uint32_t>(WARP_INFEASIBLE_HOST_PINNED_BUDGET));
    EXPECT_GT(f_pin_fail.ram_deficit_bytes, 0ULL);

    // 6. CudaGraphsPoolBudget: never double-counts when pool >= 22 MiB, and charges exact
    //    shortfall when 0 < pool < 22 MiB unless CUDA graphs or speculative are disabled.
    BudgetSnapshot b_small_graph = b32;
    b_small_graph.cuda_graphs_pool_bytes = mib(16ULL);
    cfg.speculative = WARP_SPECULATIVE_ENABLED;
    const warp_feasibility_t f_small_g =
        MemoryGovernorCore::evaluate_feasibility(q4, b_small_graph, &cfg);
    EXPECT_EQ(f_small_g.vram_runtime_overhead_bytes,
              b_small_graph.vram_reserved_runtime_overhead_bytes + mib(6ULL));
    EXPECT_EQ(f_small_g.max_achievable_context_tokens,
              binary_search_reference_solver(q4, b_small_graph, cfg,
                                             f_small_g.recommended_kv_codec));

    warp_model_config_t no_graph_cfg = cfg;
    no_graph_cfg.flags |= WARP_MODEL_FLAG_DISABLE_CUDA_GRAPHS;
    EXPECT_EQ(MemoryGovernorCore::evaluate_feasibility(q4, b_small_graph, &no_graph_cfg)
                  .vram_runtime_overhead_bytes,
              b_small_graph.vram_reserved_runtime_overhead_bytes);
}

TEST(FeasibilityDflash2Test, Qwen4Tiers16G24G32G96GStayFeasibleIncludingTight32GiBHost) {
    const ModelFootprintSpec q4 = make_qwen4_dflash2_spec();

    // 1. 16 GB GPU + tight 32 GiB host RAM (~20.22 GiB baseline pinned + 242.50 MiB DFlash 2 +
    //    pinned/36 <= 22 GiB pinned budget): stays feasible at B=4, ctx=32768 with prefix cache!
    BudgetSnapshot b16 = make_budget(14856ULL, 732ULL, 25ULL, 22ULL, 32ULL);
    b16.gpu_tier = WARP_TIER_16G;
    warp_model_config_t cfg{};
    cfg.struct_size = static_cast<uint32_t>(sizeof(cfg));
    cfg.max_batch = 4U;
    cfg.max_context_tokens = 32768U;
    cfg.max_chunk_tokens = 512U;
    cfg.speculative = WARP_SPECULATIVE_ENABLED;

    const warp_feasibility_t f16 = MemoryGovernorCore::evaluate_feasibility(q4, b16, &cfg);
    EXPECT_EQ(f16.feasible, 1U);
    EXPECT_EQ(f16.recommended_profile, static_cast<uint32_t>(WARP_PROFILE_HYBRID_ELASTIC));
    EXPECT_EQ(f16.recommended_vision_mode, static_cast<uint32_t>(WARP_VISION_MODE_ENCODER_REGION));
    EXPECT_EQ(f16.recommended_ple_placement,
              static_cast<uint32_t>(WARP_PLE_PLACEMENT_NVME_IOURING));
    EXPECT_EQ(f16.pinned_drafter_bytes, q4.weights.pinned_drafter_bytes);
    EXPECT_EQ(f16.vram_drafter_slot_bytes, q4.weights.vram_drafter_slot_bytes);
    EXPECT_GT(f16.pinned_ram_bytes, gib(19ULL));
    EXPECT_LE(f16.pinned_ram_bytes + f16.pinned_driver_ram_overhead_bytes,
              b16.host.pinned_budget_bytes);
    EXPECT_EQ(f16.vram_deficit_bytes, 0ULL);
    EXPECT_EQ(f16.ram_deficit_bytes, 0ULL);
    EXPECT_EQ(f16.max_achievable_context_tokens,
              binary_search_reference_solver(q4, b16, cfg, f16.recommended_kv_codec));

    // Also verify tight 32 GiB host with ~20.22 GiB baseline pinned + 242.50 MiB DFlash 2 +
    // pinned/36 fits cleanly within a 22 GiB pinned budget.
    BudgetSnapshot b16_tight_host = b16;
    b16_tight_host.host.pinned_used_bytes = mib(1100ULL);
    const warp_feasibility_t f16_tight_host =
        MemoryGovernorCore::evaluate_feasibility(q4, b16_tight_host, &cfg);
    EXPECT_EQ(f16_tight_host.feasible, 1U);
    EXPECT_GT(b16_tight_host.host.pinned_used_bytes + f16_tight_host.pinned_ram_bytes,
              static_cast<uint64_t>(20.4 * static_cast<double>(kGiB)));
    EXPECT_LE(b16_tight_host.host.pinned_used_bytes + f16_tight_host.pinned_ram_bytes +
                  f16_tight_host.pinned_driver_ram_overhead_bytes,
              b16_tight_host.host.pinned_budget_bytes);

    // Verify HYBRID VA_MoE shrinks by exact DFlash 2 VRAM + slot rings + MMU overhead on 16 GB.
    warp_model_config_t cfg_off = cfg;
    cfg_off.speculative = WARP_SPECULATIVE_DISABLED;
    const warp_feasibility_t f16_off = MemoryGovernorCore::evaluate_feasibility(q4, b16, &cfg_off);
    ASSERT_EQ(f16_off.feasible, 1U);
    EXPECT_LT(f16.vram_moe_budget_bytes, f16_off.vram_moe_budget_bytes);
    EXPECT_EQ(f16.pinned_ram_bytes, f16_off.pinned_ram_bytes + q4.weights.pinned_drafter_bytes);

    // 2. 24 GB GPU + 32 GiB host RAM: stays feasible with DFlash 2 enabled!
    BudgetSnapshot b24 = make_budget(22500ULL, 1026ULL, 25ULL, 22ULL, 32ULL);
    b24.gpu_tier = WARP_TIER_24G;
    const warp_feasibility_t f24 = MemoryGovernorCore::evaluate_feasibility(q4, b24, &cfg);
    EXPECT_EQ(f24.feasible, 1U);
    EXPECT_EQ(f24.pinned_drafter_bytes, q4.weights.pinned_drafter_bytes);
    EXPECT_EQ(f24.vram_drafter_slot_bytes, q4.weights.vram_drafter_slot_bytes);
    EXPECT_EQ(f24.max_achievable_context_tokens,
              binary_search_reference_solver(q4, b24, cfg, f24.recommended_kv_codec));

    // 3. 32 GB GPU + 64 GiB host RAM: FULL_RESIDENT + Vision VRAM + PLE HOST_RAM + DFlash 2!
    BudgetSnapshot b32 = make_budget(30500ULL, 1272ULL, 52ULL, 24ULL, 64ULL);
    b32.gpu_tier = WARP_TIER_32G;
    const warp_feasibility_t f32 = MemoryGovernorCore::evaluate_feasibility(q4, b32, &cfg);
    EXPECT_EQ(f32.feasible, 1U);
    EXPECT_EQ(f32.recommended_profile, static_cast<uint32_t>(WARP_PROFILE_FULL_RESIDENT));
    EXPECT_EQ(f32.recommended_vision_mode, static_cast<uint32_t>(WARP_VISION_MODE_VRAM));
    EXPECT_EQ(f32.recommended_ple_placement, static_cast<uint32_t>(WARP_PLE_PLACEMENT_HOST_RAM));
    EXPECT_EQ(f32.pinned_drafter_bytes, q4.weights.pinned_drafter_bytes);
    EXPECT_EQ(f32.vram_drafter_slot_bytes, q4.weights.vram_drafter_slot_bytes);
    EXPECT_EQ(f32.max_achievable_context_tokens,
              binary_search_reference_solver(q4, b32, cfg, f32.recommended_kv_codec));

    // 4. 96 GB GPU + 128 GiB host RAM @ 256K ctx: FULL_RESIDENT + DFlash 2 feasible!
    BudgetSnapshot b96 = make_budget(94000ULL, 1376ULL, 112ULL, 64ULL, 128ULL);
    b96.gpu_tier = WARP_TIER_96G;
    warp_model_config_t cfg_96 = cfg;
    cfg_96.max_context_tokens = 262144U;
    const warp_feasibility_t f96 = MemoryGovernorCore::evaluate_feasibility(q4, b96, &cfg_96);
    EXPECT_EQ(f96.feasible, 1U);
    EXPECT_EQ(f96.recommended_profile, static_cast<uint32_t>(WARP_PROFILE_FULL_RESIDENT));
    EXPECT_EQ(f96.pinned_drafter_bytes, q4.weights.pinned_drafter_bytes);
    EXPECT_EQ(f96.vram_drafter_slot_bytes, q4.weights.vram_drafter_slot_bytes);
    EXPECT_EQ(f96.max_achievable_context_tokens,
              binary_search_reference_solver(q4, b96, cfg_96, f96.recommended_kv_codec));
}

} // namespace
} // namespace warp::core
