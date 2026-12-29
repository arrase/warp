#include "warp/core/memory_governor.hpp"

#include "warp/warp_format.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace warp::core {
namespace {

constexpr uint64_t mib(uint64_t n) noexcept {
    return n * kMiB;
}

constexpr uint64_t gib(uint64_t n) noexcept {
    return n * kGiB;
}

[[nodiscard]] HostMemorySnapshot
make_host_snapshot(uint64_t total_gib, uint64_t avail_gib,
                   uint64_t rlimit_memlock = std::numeric_limits<uint64_t>::max()) {
    const ProcMemInfo meminfo{
        .mem_total_bytes = gib(total_gib),
        .mem_available_bytes = gib(avail_gib),
        .cma_total_bytes = 0ULL,
        .cma_free_bytes = 0ULL,
        .valid = true,
    };
    const CgroupMemoryInfo cgroup{};
    return compute_host_memory_budget(meminfo, cgroup, rlimit_memlock, 0ULL);
}

[[nodiscard]] BudgetSnapshot
make_tier_budget_snapshot(uint64_t vram_total_bytes, uint64_t vram_free_bytes,
                          uint64_t desktop_reserve_bytes, uint32_t sm_count,
                          uint64_t host_total_gib = 64ULL, uint64_t host_avail_gib = 52ULL) {
    const TierBudgetOutcome tb = compute_tier_budget(TierBudgetInput{
        .vram_total_bytes = vram_total_bytes,
        .vram_free_bytes = vram_free_bytes,
        .desktop_reserve_bytes = desktop_reserve_bytes,
        .sm_count = sm_count,
    });
    EXPECT_TRUE(tb.ok());
    const HostMemorySnapshot host = make_host_snapshot(host_total_gib, host_avail_gib);
    return BudgetSnapshot::from_tier_and_host(*tb.budget, host, sm_count, vram_total_bytes,
                                              desktop_reserve_bytes);
}

[[nodiscard]] ModelFootprintSpec make_gemma4_12b_v02_spec() noexcept {
    ModelFootprintSpec spec{};
    spec.arch_id = static_cast<uint32_t>(WarpArchId::GEMMA4_UNIFIED);
    spec.pipeline_kind = WARP_PIPELINE_A;
    spec.kv_codec_mask = WARP_KV_CODEC_MASK_BF16;
    spec.supported_speculative_mask = WARP_SPEC_MASK_NONE;
    spec.default_priority = WARP_MODEL_PRIORITY_P1;
    spec.native_context_tokens = 262144U;
    spec.vocab_size = 262144U;
    spec.hidden_size = 3840U;
    spec.kv.swa_layers = 40U;
    spec.kv.global_layers = 8U;
    spec.kv.swa_kv_heads = 8U;
    spec.kv.swa_head_dim = 256U;
    spec.kv.swa_window_size = 1024U;
    spec.kv.swa_rotary_pairs = 128U;
    spec.kv.global_kv_heads = 1U;
    spec.kv.global_head_dim = 512U;
    spec.kv.global_k_eq_v = true;
    spec.kv.global_rotary_pairs = 64U;
    spec.default_max_batch = 4U;
    spec.weights.vram_bytes = 7172259840ULL;           // 6.680 GiB (MXFP8 lm_head)
    spec.weights.vram_tied_bf16_bytes = 8147435520ULL; // 7.588 GiB (tied BF16)
    spec.weights.pinned_embed_bytes = 2013265920ULL;   // 1.875 GiB
    return spec;
}

[[nodiscard]] ModelFootprintSpec make_pplx_decider_v02_spec() noexcept {
    ModelFootprintSpec spec{};
    spec.arch_id = static_cast<uint32_t>(WarpArchId::QWEN3_5);
    spec.pipeline_kind = WARP_PIPELINE_A;
    spec.kv_codec_mask = WARP_KV_CODEC_MASK_BF16;
    spec.supported_speculative_mask = WARP_SPEC_MASK_NONE;
    spec.default_priority = WARP_MODEL_PRIORITY_P0_SYSTEM1;
    spec.native_context_tokens = 262144U;
    spec.vocab_size = 248320U;
    spec.hidden_size = 2560U;
    spec.kv.global_layers = 8U;
    spec.kv.global_kv_heads = 4U;
    spec.kv.global_head_dim = 256U;
    spec.kv.global_rotary_pairs = 32U;
    spec.gdn.layers = 24U;
    spec.gdn.k_heads = 16U;
    spec.gdn.v_heads = 32U;
    spec.gdn.head_dim = 128U;
    spec.gdn.conv_kernel = 4U;
    spec.stateless_readout = true;
    spec.uses_quantized_scales = true;
    spec.default_max_batch = 1U;
    spec.weights.vram_bytes = 2585788416ULL;         // 2.408 GiB
    spec.weights.pinned_embed_bytes = 1271398400ULL; // 1.184 GiB
    return spec;
}

[[nodiscard]] ModelFootprintSpec make_emb_g2_spec(bool full_multimodal) noexcept {
    ModelFootprintSpec spec{};
    spec.arch_id = 0U;
    spec.pipeline_kind = WARP_PIPELINE_B;
    spec.kv_codec_mask = WARP_KV_CODEC_MASK_BF16;
    spec.default_priority = WARP_MODEL_PRIORITY_P0_ULTRA;
    spec.native_context_tokens = 8192U;
    spec.stateless_readout = true;
    spec.uses_quantized_scales = true;
    spec.default_max_batch = 1U;
    spec.weights.vram_bytes = full_multimodal
                                  ? align_up_u64(1492501135ULL, kVmmPageBytes) // ~1.39 GiB
                                  : align_up_u64(542239621ULL, kVmmPageBytes); // ~0.505 GiB
    return spec;
}

[[nodiscard]] ModelFootprintSpec make_synthetic_moe_spec(uint32_t arch_id, uint64_t vram_bytes,
                                                         uint32_t gdn_layers = 0U) noexcept {
    ModelFootprintSpec spec{};
    spec.arch_id = arch_id;
    spec.pipeline_kind = WARP_PIPELINE_A;
    spec.kv_codec_mask = (arch_id == static_cast<uint32_t>(WarpArchId::QWEN4EXP))
                             ? (WARP_KV_CODEC_MASK_INT8 | WARP_KV_CODEC_MASK_NVFP4_FWHT256)
                             : WARP_KV_CODEC_MASK_BF16;
    spec.default_priority = WARP_MODEL_PRIORITY_P1;
    spec.native_context_tokens = 262144U;
    spec.vocab_size = 262144U;
    spec.hidden_size = 3840U;
    spec.kv.global_layers = 8U;
    spec.kv.global_kv_heads = 2U;
    spec.kv.global_head_dim = 256U;
    spec.kv.global_rotary_pairs = 64U;
    spec.gdn.layers = gdn_layers;
    if (gdn_layers > 0U) {
        spec.gdn.k_heads = 16U;
        spec.gdn.v_heads = 32U;
        spec.gdn.head_dim = 128U;
        spec.gdn.conv_kernel = 4U;
    }
    spec.default_max_batch = 2U;
    spec.weights.vram_bytes = align_up_u64(vram_bytes, kVmmPageBytes);
    return spec;
}

[[nodiscard]] warp_model_config_t make_model_cfg(const char* model_id, uint32_t batch = 0U,
                                                 uint32_t ctx = 0U, uint32_t flags = 0U,
                                                 uint32_t priority = WARP_MODEL_PRIORITY_AUTO,
                                                 uint32_t residency = WARP_TARGET_RESIDENCY_AUTO) {
    warp_model_config_t cfg{};
    cfg.struct_size = static_cast<uint32_t>(sizeof(warp_model_config_t));
    cfg.flags = flags;
    cfg.model_id = model_id;
    cfg.max_batch = batch;
    cfg.max_context_tokens = ctx;
    cfg.priority = priority;
    cfg.target_residency = residency;
    return cfg;
}

[[nodiscard]] RegisteredModelRecord
make_record(std::string id, const ModelFootprintSpec& spec, warp_model_priority_t priority,
            ModelLifecycleState state, bool parkable, uint64_t last_active_ns,
            uint64_t kv_budget_bytes = 0ULL, uint64_t gdn_bytes = 0ULL,
            uint32_t flags = WARP_MODEL_FLAG_NONE) {
    RegisteredModelRecord rec{};
    rec.model_id = std::move(id);
    rec.spec = spec;
    rec.active_config.flags = flags;
    rec.active_config.max_batch = spec.default_max_batch;
    rec.active_config.max_context_tokens = 32768U;
    rec.active_config.max_chunk_tokens = 512U;
    rec.active_config.eval_lm_head_micro_batch = 64U;
    rec.active_config.target_residency = lifecycle_to_residency(state);
    rec.active_config.kv_codec = (spec.arch_id == static_cast<uint32_t>(WarpArchId::QWEN4EXP))
                                     ? WARP_KV_CODEC_INT8
                                     : WARP_KV_CODEC_BF16;
    rec.active_config.speculative = WARP_SPECULATIVE_DISABLED;
    rec.active_config.priority = priority;
    rec.active_config.profile = WARP_PROFILE_FULL_RESIDENT;
    rec.state = state;
    rec.parkable = parkable;
    rec.last_active_ns = last_active_ns;
    const uint64_t w_bytes = spec.effective_vram_weights_bytes(flags);
    if (state == ModelLifecycleState::VramActive || is_draining_state(state)) {
        rec.vram_weights_bytes = w_bytes;
        rec.vram_kv_budget_bytes = kv_budget_bytes;
        rec.vram_gdn_bytes = gdn_bytes;
    } else if (state == ModelLifecycleState::RamParked) {
        rec.host.parked_bytes = w_bytes;
        rec.host.mlocked_bytes = w_bytes;
        rec.host.is_mlocked = true;
    }
    rec.host.pinned_ram_bytes = spec.effective_pinned_embed_bytes(flags);
    rec.host.ram_bytes = spec.weights.host_ram_bytes;
    return rec;
}

TEST(MemoryGovernorTierMatrixTest, ReservedVsAllocatedRuntimeOverheadsAcrossAllTiers) {
    // 16 GB RTX 5060 Ti (36 SMs): real carveout (15,852 MiB -> 732 MiB) & nominal (16 GiB -> 748 MiB)
    const BudgetSnapshot rtx5060ti_real =
        make_tier_budget_snapshot(mib(15852ULL), mib(15400ULL), mib(1024ULL), 36U);
    EXPECT_EQ(rtx5060ti_real.gpu_tier, WARP_TIER_16G);
    EXPECT_EQ(rtx5060ti_real.vram_reserved_runtime_overhead_bytes, mib(732ULL));
    EXPECT_EQ(rtx5060ti_real.vram_allocated_runtime_overhead_bytes, mib(732ULL));
    EXPECT_EQ(rtx5060ti_real.cublaslt_reserved_bytes, mib(32ULL));
    EXPECT_EQ(rtx5060ti_real.cublaslt_allocated_bytes, mib(32ULL));

    const BudgetSnapshot rtx5060ti_nom =
        make_tier_budget_snapshot(gib(16ULL), mib(15514ULL), 0ULL, 36U);
    EXPECT_EQ(rtx5060ti_nom.vram_reserved_runtime_overhead_bytes, mib(748ULL));
    EXPECT_EQ(rtx5060ti_nom.vram_allocated_runtime_overhead_bytes, mib(748ULL));

    // 16 GB RTX 5070 Ti (70 SMs) / 5080 (84 SMs): dual cuBLASLt reserved (64 MiB) vs allocated (32 MiB)
    const BudgetSnapshot rtx5070ti_real =
        make_tier_budget_snapshot(mib(15852ULL), mib(15400ULL), mib(1024ULL), 70U);
    EXPECT_EQ(rtx5070ti_real.vram_reserved_runtime_overhead_bytes, mib(764ULL));
    EXPECT_EQ(rtx5070ti_real.vram_allocated_runtime_overhead_bytes, mib(732ULL));
    EXPECT_EQ(rtx5070ti_real.cublaslt_reserved_bytes, mib(64ULL));
    EXPECT_EQ(rtx5070ti_real.cublaslt_allocated_bytes, mib(32ULL));

    const BudgetSnapshot rtx5080_nom =
        make_tier_budget_snapshot(gib(16ULL), mib(15514ULL), 0ULL, 84U);
    EXPECT_EQ(rtx5080_nom.vram_reserved_runtime_overhead_bytes, mib(780ULL));
    EXPECT_EQ(rtx5080_nom.vram_allocated_runtime_overhead_bytes, mib(748ULL));

    // 24 GB RTX PRO 4000 (70 SMs): 224 + 738 + 64 = 1026 MiB reserved
    const BudgetSnapshot tier24 =
        make_tier_budget_snapshot(gib(24ULL), mib(23756ULL), mib(2048ULL), 70U);
    EXPECT_EQ(tier24.gpu_tier, WARP_TIER_24G);
    EXPECT_EQ(tier24.vram_reserved_runtime_overhead_bytes, mib(1026ULL));
    EXPECT_EQ(tier24.vram_allocated_runtime_overhead_bytes, mib(994ULL));

    // 32 GB RTX 5090 (170 SMs): 224 + 984 + 64 = 1272 MiB reserved
    const BudgetSnapshot tier32 =
        make_tier_budget_snapshot(gib(32ULL), mib(31846ULL), mib(2048ULL), 170U);
    EXPECT_EQ(tier32.gpu_tier, WARP_TIER_32G);
    EXPECT_EQ(tier32.vram_reserved_runtime_overhead_bytes, mib(1272ULL));
    EXPECT_EQ(tier32.vram_allocated_runtime_overhead_bytes, mib(1240ULL));

    // 48 GB PRO 5000 (110 SMs) & 96 GB PRO 6000 (188 SMs): 224 + 1024 + 128 = 1376 MiB reserved
    const BudgetSnapshot tier48 =
        make_tier_budget_snapshot(gib(48ULL), mib(47923ULL), mib(2048ULL), 110U);
    EXPECT_EQ(tier48.gpu_tier, WARP_TIER_48G);
    EXPECT_EQ(tier48.vram_reserved_runtime_overhead_bytes, mib(1376ULL));
    EXPECT_EQ(tier48.vram_allocated_runtime_overhead_bytes, mib(1312ULL));

    const BudgetSnapshot tier96 =
        make_tier_budget_snapshot(gib(96ULL), mib(96768ULL), mib(2048ULL), 188U, 128ULL, 110ULL);
    EXPECT_EQ(tier96.gpu_tier, WARP_TIER_96G);
    EXPECT_EQ(tier96.vram_reserved_runtime_overhead_bytes, mib(1376ULL));
    EXPECT_EQ(tier96.vram_allocated_runtime_overhead_bytes, mib(1312ULL));
}

TEST(MemoryGovernorTierMatrixTest, V02ActualAndV10SpecSection51CoexistenceRows) {
    // 1. Live v0.2 actual coexistence on 16 GB RTX 5060 Ti desktop (13.8 GiB usable, 732 MiB ovh).
    const BudgetSnapshot b16_v02 =
        make_tier_budget_snapshot(mib(15852ULL), mib(14856ULL), mib(724ULL), 36U);
    MemoryGovernorCore gov_v02(b16_v02);

    const ModelFootprintSpec pplx = make_pplx_decider_v02_spec();
    const ModelFootprintSpec gemma12 = make_gemma4_12b_v02_spec();

    ASSERT_EQ(
        gov_v02.register_model(make_record("pplx-decider:4b", pplx, WARP_MODEL_PRIORITY_P0_SYSTEM1,
                                           ModelLifecycleState::VramActive, true, 100ULL)),
        WARP_OK);

    // Co-resident MXFP8 gemma4:12b-it-qat (6.68 GiB) + pplx (2.408 GiB) fits cleanly @ B=4, 32K.
    const warp_model_config_t cfg_mxfp8 = make_model_cfg("gemma4:12b-it-qat", 4U, 32768U);
    const LoadPlanOutcome mxfp8_plan = gov_v02.plan_load_or_reconfig(gemma12, cfg_mxfp8);
    EXPECT_TRUE(mxfp8_plan.ok());
    EXPECT_EQ(mxfp8_plan.feasibility.feasible, 1U);
    EXPECT_EQ(mxfp8_plan.feasibility.vram_weights_bytes, 7172259840ULL);
    EXPECT_EQ(mxfp8_plan.feasibility.models_to_park_count, 0U);
    EXPECT_EQ(mxfp8_plan.resolved.profile, WARP_PROFILE_FULL_RESIDENT);

    // Tied-BF16 check (7.59 GiB) + pplx (2.408 GiB) fits co-resident @ B=1, 32K without parking.
    const warp_model_config_t cfg_tied =
        make_model_cfg("gemma4:12b-it-qat", 1U, 32768U, WARP_MODEL_FLAG_FORCE_TIED_BF16_LM_HEAD);
    const LoadPlanOutcome tied_plan = gov_v02.plan_load_or_reconfig(gemma12, cfg_tied);
    EXPECT_TRUE(tied_plan.ok());
    EXPECT_EQ(tied_plan.feasibility.vram_weights_bytes, 8147435520ULL);
    EXPECT_EQ(tied_plan.feasibility.pinned_ram_bytes, tied_plan.planned_pinned_staging_bytes);

    // 2. Full §5.1 v1.0-reserved row on 16 GB desktop (13.8 GiB usable):
    //    8.02 (12b+MTP) + 0.505 (emb-g2 text+PLE) + 2.41 (pplx) + 0.73 = 11.67 GiB -> ~2.13 GiB KV.
    MemoryGovernorCore gov_16_v10(b16_v02);
    const ModelFootprintSpec emb_small = make_emb_g2_spec(false);
    ModelFootprintSpec gemma12_v10 = gemma12;
    gemma12_v10.weights.vram_bytes = align_up_u64(8611409428ULL, kVmmPageBytes); // 8.02 GiB

    ASSERT_EQ(
        gov_16_v10.register_model(make_record("emb-g2", emb_small, WARP_MODEL_PRIORITY_P0_ULTRA,
                                              ModelLifecycleState::VramActive, false, 10ULL)),
        WARP_OK);
    ASSERT_EQ(gov_16_v10.register_model(make_record("pplx-decider:4b", pplx,
                                                    WARP_MODEL_PRIORITY_P0_SYSTEM1,
                                                    ModelLifecycleState::VramActive, true, 20ULL)),
              WARP_OK);
    const warp_model_config_t cfg_v10_16 = make_model_cfg("gemma4:12b-v10", 1U, 32768U);
    const LoadPlanOutcome plan_v10_16 = gov_16_v10.plan_load_or_reconfig(gemma12_v10, cfg_v10_16);
    EXPECT_TRUE(plan_v10_16.ok());
    EXPECT_EQ(plan_v10_16.feasibility.models_to_park_count, 0U);
    EXPECT_GT(plan_v10_16.feasibility.max_achievable_context_tokens, 65536U);

    // 3. 24 GB tier model-dependent profile resolution decoupled from tier_default_profile:
    //    26b (14.58 GiB) -> FULL_RESIDENT; 35b (21.18 GiB) -> HYBRID_ELASTIC.
    const BudgetSnapshot b24 =
        make_tier_budget_snapshot(gib(24ULL), mib(22528ULL), mib(1024ULL), 70U);
    const ModelFootprintSpec moe26 =
        make_synthetic_moe_spec(static_cast<uint32_t>(WarpArchId::GEMMA4), 15655155794ULL);
    const ModelFootprintSpec moe35 =
        make_synthetic_moe_spec(static_cast<uint32_t>(WarpArchId::QWEN4EXP), 22741851832ULL, 24U);
    EXPECT_EQ(MemoryGovernorCore::resolve_profile(moe26, b24), WARP_PROFILE_FULL_RESIDENT);
    EXPECT_EQ(MemoryGovernorCore::resolve_profile(moe35, b24), WARP_PROFILE_HYBRID_ELASTIC);

    // 4. 32 GB tier: 35b (22.08 GiB) is FULL_RESIDENT and can park idle pplx when high KV requested.
    const BudgetSnapshot b32 =
        make_tier_budget_snapshot(gib(32ULL), mib(30720ULL), mib(1024ULL), 170U);
    EXPECT_EQ(MemoryGovernorCore::resolve_profile(moe35, b32), WARP_PROFILE_FULL_RESIDENT);

    // 5. 96 GB tier: all 5 MVP models fit simultaneously in VRAM.
    const BudgetSnapshot b96 =
        make_tier_budget_snapshot(gib(96ULL), mib(96256ULL), mib(2048ULL), 188U, 128ULL, 110ULL);
    MemoryGovernorCore gov96(b96);
    const ModelFootprintSpec emb_full = make_emb_g2_spec(true);
    const ModelFootprintSpec moe35_mxfp8 =
        make_synthetic_moe_spec(static_cast<uint32_t>(WarpArchId::QWEN4EXP), gib(36ULL), 24U);
    ASSERT_EQ(gov96.register_model(make_record("emb-g2", emb_full, WARP_MODEL_PRIORITY_P0_ULTRA,
                                               ModelLifecycleState::VramActive, false, 1ULL)),
              WARP_OK);
    ASSERT_EQ(gov96.register_model(make_record("pplx", pplx, WARP_MODEL_PRIORITY_P0_SYSTEM1,
                                               ModelLifecycleState::VramActive, true, 2ULL)),
              WARP_OK);
    ASSERT_EQ(
        gov96.register_model(make_record("12b", gemma12_v10, WARP_MODEL_PRIORITY_P1,
                                         ModelLifecycleState::VramActive, true, 3ULL, gib(2ULL))),
        WARP_OK);
    ASSERT_EQ(
        gov96.register_model(make_record("26b", moe26, WARP_MODEL_PRIORITY_P1,
                                         ModelLifecycleState::VramActive, true, 4ULL, gib(2ULL))),
        WARP_OK);
    const warp_model_config_t cfg_35b_96 = make_model_cfg("35b", 4U, 65536U);
    const LoadPlanOutcome plan_35b_96 = gov96.plan_load_or_reconfig(moe35_mxfp8, cfg_35b_96);
    EXPECT_TRUE(plan_35b_96.ok());
    EXPECT_EQ(plan_35b_96.feasibility.models_to_park_count, 0U);
}

TEST(MemoryGovernorPolicyTest, PriorityDecoupledParkingOrderAndLruTieBreak) {
    const BudgetSnapshot b16 =
        make_tier_budget_snapshot(mib(15852ULL), mib(14856ULL), mib(724ULL), 36U);
    MemoryGovernorCore gov(b16);

    const ModelFootprintSpec small_gen =
        make_synthetic_moe_spec(static_cast<uint32_t>(WarpArchId::GEMMA4), gib(3ULL));
    const ModelFootprintSpec pplx = make_pplx_decider_v02_spec();
    const ModelFootprintSpec emb = make_emb_g2_spec(false);

    ASSERT_EQ(gov.register_model(make_record("p0_ultra", emb, WARP_MODEL_PRIORITY_P0_ULTRA,
                                             ModelLifecycleState::VramActive, true, 10ULL)),
              WARP_OK);
    ASSERT_EQ(gov.register_model(make_record("p0_sys1", pplx, WARP_MODEL_PRIORITY_P0_SYSTEM1,
                                             ModelLifecycleState::VramActive, true, 20ULL)),
              WARP_OK);
    ASSERT_EQ(gov.register_model(make_record("p1_new", small_gen, WARP_MODEL_PRIORITY_P1,
                                             ModelLifecycleState::VramActive, true, 500ULL)),
              WARP_OK);
    ASSERT_EQ(gov.register_model(make_record("p1_old", small_gen, WARP_MODEL_PRIORITY_P1,
                                             ModelLifecycleState::VramActive, true, 100ULL)),
              WARP_OK);
    ASSERT_EQ(gov.register_model(make_record("p2_busy", small_gen, WARP_MODEL_PRIORITY_P2,
                                             ModelLifecycleState::VramActive, true, 1ULL)),
              WARP_OK);
    ASSERT_EQ(gov.register_model(make_record("p2_idle", small_gen, WARP_MODEL_PRIORITY_P2,
                                             ModelLifecycleState::VramActive, true, 300ULL)),
              WARP_OK);
    ASSERT_EQ(gov.set_model_in_flight("p2_busy", 1U), WARP_OK);

    // Order must be: p2_idle -> p1_old -> p1_new -> p0_sys1 -> p0_ultra (skipping busy p2_busy).
    EXPECT_EQ(gov.pick_victim(), std::optional<std::string>("p2_idle"));

    const ParkingPlan plan = gov.plan_evictions(gib(11ULL));
    EXPECT_TRUE(plan.sufficient);
    ASSERT_EQ(plan.victims_to_park.size(), 4U);
    EXPECT_EQ(plan.victims_to_park[0], "p2_idle");
    EXPECT_EQ(plan.victims_to_park[1], "p1_old");
    EXPECT_EQ(plan.victims_to_park[2], "p1_new");
    EXPECT_EQ(plan.victims_to_park[3], "p0_sys1");

    // Verify P2 load explicitly parks idle P0_SYSTEM1 when VRAM is tight (priority-decoupled).
    MemoryGovernorCore gov_sys1(b16);
    ASSERT_EQ(
        gov_sys1.register_model(make_record("pplx-decider:4b", pplx, WARP_MODEL_PRIORITY_P0_SYSTEM1,
                                            ModelLifecycleState::VramActive, true, 50ULL)),
        WARP_OK);
    const ModelFootprintSpec big_p2 =
        make_synthetic_moe_spec(static_cast<uint32_t>(WarpArchId::GEMMA4), gib(11ULL));
    const warp_model_config_t p2_cfg =
        make_model_cfg("big_p2", 1U, 4096U, WARP_MODEL_FLAG_NONE, WARP_MODEL_PRIORITY_P2);
    const LoadPlanOutcome p2_plan = gov_sys1.plan_load_or_reconfig(big_p2, p2_cfg);
    EXPECT_TRUE(p2_plan.ok());
    ASSERT_EQ(p2_plan.parking_plan.victims_to_park.size(), 1U);
    EXPECT_EQ(p2_plan.parking_plan.victims_to_park[0], "pplx-decider:4b");
    EXPECT_EQ(p2_plan.feasibility.models_to_park_count, 1U);
}

TEST(MemoryGovernorPolicyTest, HostRamPressureUnloadsOldestIdleRamParkedModels) {
    // Tight host RAM (10 GiB available) with two 4 GiB RAM_PARKED models and one 5 GiB VRAM_ACTIVE.
    BudgetSnapshot tight =
        make_tier_budget_snapshot(mib(15852ULL), mib(14856ULL), mib(724ULL), 36U, 16ULL, 12ULL);
    tight.host.ram_available_bytes = gib(10ULL);
    tight.host.pinned_budget_bytes = gib(10ULL);
    MemoryGovernorCore gov(tight);

    const ModelFootprintSpec m4 =
        make_synthetic_moe_spec(static_cast<uint32_t>(WarpArchId::GEMMA4), gib(4ULL));
    const ModelFootprintSpec m6 =
        make_synthetic_moe_spec(static_cast<uint32_t>(WarpArchId::GEMMA4), gib(6ULL));

    ASSERT_EQ(gov.register_model(make_record("parked_old", m4, WARP_MODEL_PRIORITY_P1,
                                             ModelLifecycleState::RamParked, true, 100ULL)),
              WARP_OK);
    ASSERT_EQ(gov.register_model(make_record("parked_new", m4, WARP_MODEL_PRIORITY_P1,
                                             ModelLifecycleState::RamParked, true, 900ULL)),
              WARP_OK);
    ASSERT_EQ(gov.register_model(make_record("active_6g", m6, WARP_MODEL_PRIORITY_P1,
                                             ModelLifecycleState::VramActive, true, 500ULL)),
              WARP_OK);

    EXPECT_EQ(gov.pick_victim({}, /*from_ram_parked=*/true),
              std::optional<std::string>("parked_old"));

    // Need 5 GiB VRAM -> parks active_6g (needs 6 GiB RAM), headroom is only 2 GiB ->
    // cascades to unloading parked_old (frees 4 GiB RAM)!
    const ParkingPlan plan = gov.plan_evictions(gib(5ULL), 0ULL);
    EXPECT_TRUE(plan.sufficient);
    ASSERT_EQ(plan.victims_to_park.size(), 1U);
    EXPECT_EQ(plan.victims_to_park[0], "active_6g");
    ASSERT_EQ(plan.victims_to_unload.size(), 1U);
    EXPECT_EQ(plan.victims_to_unload[0], "parked_old");
    EXPECT_GE(plan.ram_freed_bytes, gib(4ULL));
}

TEST(MemoryGovernorPolicyTest, ReconfigureRejectsTiedBf16ToggleAndInheritsUnspecifiedFields) {
    const BudgetSnapshot b16 =
        make_tier_budget_snapshot(mib(15852ULL), mib(15200ULL), mib(0ULL), 36U);
    MemoryGovernorCore gov(b16);
    const ModelFootprintSpec gemma12 = make_gemma4_12b_v02_spec();

    ASSERT_EQ(
        gov.register_model(make_record("gemma4:12b-it-qat", gemma12, WARP_MODEL_PRIORITY_P1,
                                       ModelLifecycleState::VramActive, true, 42ULL, gib(2ULL))),
        WARP_OK);

    // Toggling WARP_MODEL_FLAG_FORCE_TIED_BF16_LM_HEAD must fail with WARP_ERR_INVALID_ARG.
    const warp_model_config_t bad_toggle =
        make_model_cfg("gemma4:12b-it-qat", 0U, 16384U, WARP_MODEL_FLAG_FORCE_TIED_BF16_LM_HEAD);
    const LoadPlanOutcome toggle_out = gov.plan_load_or_reconfig(gemma12, bad_toggle);
    EXPECT_EQ(toggle_out.status, WARP_ERR_INVALID_ARG);
    EXPECT_TRUE(toggle_out.is_reconfigure);
    EXPECT_EQ(toggle_out.feasibility.feasible, 0U);

    // Valid in-place reconfigure inherits batch=4, chunk=512, priority=P1 when fields are 0.
    const warp_model_config_t valid_reconfig = make_model_cfg("gemma4:12b-it-qat", 0U, 16384U);
    const LoadPlanOutcome ok_out = gov.plan_load_or_reconfig(gemma12, valid_reconfig);
    EXPECT_TRUE(ok_out.ok());
    EXPECT_TRUE(ok_out.is_reconfigure);
    EXPECT_EQ(ok_out.resolved.max_batch, 4U);
    EXPECT_EQ(ok_out.resolved.max_context_tokens, 16384U);
    EXPECT_EQ(ok_out.resolved.max_chunk_tokens, 512U);
    EXPECT_EQ(ok_out.resolved.priority, WARP_MODEL_PRIORITY_P1);
    EXPECT_EQ(ok_out.resolved.target_residency, WARP_RESIDENCY_VRAM_ACTIVE);
}

TEST(MemoryGovernorAccountingTest, ReconcileAccountsMmuZeroForMlockedAndAdjustsReservoirCap) {
    const BudgetSnapshot b16 =
        make_tier_budget_snapshot(mib(15852ULL), mib(15200ULL), mib(0ULL), 36U);
    MemoryGovernorCore gov(b16);

    const ModelFootprintSpec gemma12 = make_gemma4_12b_v02_spec();
    const ModelFootprintSpec pplx = make_pplx_decider_v02_spec();

    // gemma12 active in VRAM, pplx parked in HostMlocked (soft degraded: parked > mlocked).
    ASSERT_EQ(
        gov.register_model(make_record("gemma12", gemma12, WARP_MODEL_PRIORITY_P1,
                                       ModelLifecycleState::VramActive, true, 10ULL, gib(2ULL))),
        WARP_OK);
    RegisteredModelRecord pplx_parked = make_record("pplx", pplx, WARP_MODEL_PRIORITY_P0_SYSTEM1,
                                                    ModelLifecycleState::RamParked, true, 20ULL);
    pplx_parked.host.mlocked_bytes = 0ULL; // Simulated RLIMIT_MEMLOCK soft degradation
    pplx_parked.host.is_mlocked = false;
    ASSERT_EQ(gov.register_model(pplx_parked), WARP_OK);

    // Register elastic KV arena callback reporting 64 mapped pages (128 MiB).
    GovernorArenaDescriptor kv_arena{};
    kv_arena.arena_id = "gemma12:kv_swa";
    kv_arena.owner_model_id = "gemma12";
    kv_arena.accounting_class = ArenaAccountingClass::VramElasticKv;
    kv_arena.callbacks.mapped_pages_fn = []() noexcept -> size_t { return 64U; };
    ASSERT_EQ(gov.register_arena(std::move(kv_arena)), WARP_OK);

    const VramAccountingSnapshot snap = gov.reconcile_vram_accounting();
    const uint64_t expected_pinned =
        gemma12.weights.pinned_embed_bytes + pplx.weights.pinned_embed_bytes;
    EXPECT_EQ(snap.host.pinned_ram_bytes, expected_pinned);
    EXPECT_EQ(snap.vram_mmu_overhead_bytes, pinned_mmu_vram_overhead_bytes(expected_pinned));
    EXPECT_EQ(snap.host.pinned_driver_ram_overhead_bytes,
              pinned_driver_ram_overhead_bytes(expected_pinned));
    EXPECT_EQ(snap.host.parked_bytes, pplx.weights.vram_bytes);
    EXPECT_EQ(snap.host.mlocked_bytes, 0ULL);
    EXPECT_EQ(snap.kv.vram_mapped_bytes, 64ULL * kVmmPageBytes);

    // Reservoir cap must deduct pinned MMU overhead relative to zero-pinned baseline.
    const uint64_t zero_mmu_pages =
        (b16.va_scratch_bytes / kVmmPageBytes) +
        (align_down_u64(b16.vram_budget_for_arenas_bytes, kVmmPageBytes) / kVmmPageBytes);
    EXPECT_LT(snap.recommended_reservoir_max_pages, zero_mmu_pages);
}

TEST(MemoryGovernorConcurrencyTest, ReclaimCallbacksRunOutsideGovernorMutexLockOrderSafe) {
    const BudgetSnapshot b16 =
        make_tier_budget_snapshot(mib(15852ULL), mib(15200ULL), mib(0ULL), 36U);
    MemoryGovernorCore gov(b16);

    std::mutex arena_mu;
    std::atomic<size_t> available_pages{12U};
    std::atomic<bool> callback_started{false};

    GovernorArenaDescriptor lock_arena{};
    lock_arena.arena_id = "model_a:kv";
    lock_arena.owner_model_id = "model_a";
    lock_arena.accounting_class = ArenaAccountingClass::VramElasticKv;
    lock_arena.callbacks.reclaimable_pages_fn = [&]() {
        const std::scoped_lock lk(arena_mu);
        return available_pages.load();
    };
    lock_arena.callbacks.reclaim_pages_fn = [&](size_t max_pages) {
        callback_started.store(true, std::memory_order_release);
        // Acquires arena_mu AND re-enters gov.current_budget() ->
        // would deadlock immediately if gov held mu_ across callback!
        const std::scoped_lock lk(arena_mu);
        (void)gov.current_budget();
        const size_t cur = available_pages.load();
        const size_t take = std::min(cur, max_pages);
        available_pages.store(cur - take);
        return take;
    };
    ASSERT_EQ(gov.register_arena(std::move(lock_arena)), WARP_OK);

    std::atomic<bool> stop{false};
    std::thread peer([&]() {
        while (!stop.load(std::memory_order_acquire)) {
            const std::scoped_lock lk(arena_mu);
            (void)gov.reconcile_vram_accounting();
        }
    });

    const size_t reclaimed = gov.reclaim_unpinned_pages_for_borrow(8U, "model_b");
    stop.store(true, std::memory_order_release);
    peer.join();

    EXPECT_TRUE(callback_started.load());
    EXPECT_EQ(reclaimed, 8U);
    EXPECT_EQ(available_pages.load(), 4U);
}

TEST(ModelAdmissionSlotTest, AtomicDrainGateNegativeControlsAndTsanStress) {
    // Negative controls: saturation, RamParked reactivation, draining rejection, non-zero drain.
    ModelAdmissionSlot slot(ModelLifecycleState::VramActive, /*avail_slots=*/2U, 10U, 10U);
    const auto r1 = slot.try_admit();
    const auto r2 = slot.try_admit();
    const auto r3 = slot.try_admit();
    EXPECT_EQ(r1.status, WARP_OK);
    EXPECT_TRUE(r1.slot_acquired);
    EXPECT_EQ(r2.status, WARP_OK);
    EXPECT_TRUE(r2.slot_acquired);
    EXPECT_EQ(r3.status, WARP_REFUSED_CAPACITY);
    EXPECT_FALSE(r3.slot_acquired);
    EXPECT_EQ(slot.in_flight(), 2U);

    // Begin drain while 2 requests are active -> closes admission gate immediately.
    ModelLifecycleState prev = ModelLifecycleState::Unloaded;
    uint32_t observed_inflight = 0U;
    ASSERT_TRUE(
        slot.try_begin_drain(ModelLifecycleState::DrainingForReconfig, prev, &observed_inflight));
    EXPECT_EQ(prev, ModelLifecycleState::VramActive);
    EXPECT_EQ(observed_inflight, 2U);

    // Release one slot: even though avail_slots > 0, draining gate MUST reject new admissions!
    slot.release_admitted();
    const auto r_during_drain = slot.try_admit();
    EXPECT_EQ(r_during_drain.status, WARP_ERR_BUSY);
    EXPECT_FALSE(r_during_drain.slot_acquired);
    EXPECT_FALSE(r_during_drain.needs_reactivation);
    EXPECT_FALSE(slot.finish_transition(ModelLifecycleState::VramActive, 4U));

    // Release second slot -> in_flight == 0 -> transition succeeds.
    slot.release_admitted();
    ASSERT_TRUE(slot.finish_transition(ModelLifecycleState::RamParked, 0U, 0U, 0U));
    const auto r_parked = slot.try_admit();
    EXPECT_EQ(r_parked.status, WARP_ERR_BUSY);
    EXPECT_TRUE(r_parked.needs_reactivation);
    EXPECT_FALSE(r_parked.slot_acquired);

    // Open VramActive gate MUST reject finish_transition even when in_flight == 0, leaving
    // state, capacity, and reserved_kv_blocks_ untouched (eliminates lost-update race).
    ASSERT_TRUE(slot.finish_transition(ModelLifecycleState::VramActive, 4U, 32U, 32U));
    ASSERT_TRUE(slot.try_reserve_kv_blocks(5U, 7U));
    EXPECT_EQ(slot.in_flight(), 0U);
    EXPECT_FALSE(slot.finish_transition(ModelLifecycleState::VramActive, 8U, 64U, 64U));
    EXPECT_FALSE(slot.finish_transition(ModelLifecycleState::RamParked, 0U));
    EXPECT_EQ(slot.state(), ModelLifecycleState::VramActive);
    EXPECT_EQ(slot.avail_slots(), 4U);
    EXPECT_EQ(slot.kv_capacity_blocks(), (std::pair<uint32_t, uint32_t>{32U, 32U}));
    EXPECT_EQ(slot.reserved_kv_blocks(), (std::pair<uint32_t, uint32_t>{5U, 7U}));
    slot.release_kv_blocks(5U, 7U);

    // Multi-threaded TSan stress: submitters racing KV block reservation & drain transitions.
    std::atomic<bool> done{false};
    std::atomic<uint64_t> admitted_ok{0ULL};
    std::vector<std::thread> submitters;
    submitters.reserve(4U);
    for (int t = 0; t < 4; ++t) {
        submitters.emplace_back([&]() {
            while (!done.load(std::memory_order_acquire)) {
                const auto res = slot.try_admit();
                if (res.slot_acquired) {
                    const bool kv_ok = slot.try_reserve_kv_blocks(4U, 4U);
                    if (kv_ok) {
                        admitted_ok.fetch_add(1ULL, std::memory_order_relaxed);
                        slot.release_kv_blocks(4U, 4U);
                    }
                    slot.release_admitted();
                }
            }
        });
    }

    for (int iter = 0; iter < 50; ++iter) {
        ModelLifecycleState p = ModelLifecycleState::Unloaded;
        ASSERT_TRUE(slot.try_begin_drain(ModelLifecycleState::DrainingForReconfig, p));
        uint32_t last_inf = slot.in_flight();
        while (slot.in_flight() > 0U) {
            const uint32_t cur_inf = slot.in_flight();
            // Monotonically non-increasing after drain gate closes!
            ASSERT_LE(cur_inf, last_inf);
            last_inf = cur_inf;
            std::this_thread::yield();
        }
        ASSERT_TRUE(slot.finish_transition(ModelLifecycleState::VramActive, 4U, 32U, 32U));
    }

    done.store(true, std::memory_order_release);
    for (std::thread& th : submitters) {
        th.join();
    }
    EXPECT_EQ(slot.in_flight(), 0U);
    EXPECT_EQ(slot.reserved_kv_blocks(), (std::pair<uint32_t, uint32_t>{0U, 0U}));
}

TEST(MemoryGovernorPolicyTest, NonDoubleCountedRamHeadroomAndNonZeroParkingRamDeficit) {
    // 12 GiB arena VRAM, 10 GiB host RAM:
    // - parked_2g occupies 2 GiB host RAM -> ram_headroom = 8 GiB.
    // - active_6g occupies 6 GiB VRAM (parkable, 0 pinned).
    // - incoming needs 8 GiB VRAM (must park active_6g -> parking_ram_cost = 6 GiB) AND
    //   5 GiB host RAM (model_ram_req <= 8 GiB headroom alone, but 5 + 6 = 11 GiB > 8 GiB
    //   headroom!). Unloading parked_2g only frees 2 GiB -> must fail with non-zero deficit!
    BudgetSnapshot tight =
        make_tier_budget_snapshot(mib(15852ULL), mib(14856ULL), mib(724ULL), 36U, 16ULL, 12ULL);
    tight.vram_budget_for_arenas_bytes = gib(12ULL);
    tight.vram_usable_bytes = gib(12ULL) + tight.vram_reserved_runtime_overhead_bytes;
    tight.host.ram_available_bytes = gib(10ULL);
    tight.host.pinned_budget_bytes = gib(10ULL);

    const ModelFootprintSpec m2 =
        make_synthetic_moe_spec(static_cast<uint32_t>(WarpArchId::GEMMA4), gib(2ULL));
    const ModelFootprintSpec m6 =
        make_synthetic_moe_spec(static_cast<uint32_t>(WarpArchId::GEMMA4), gib(6ULL));
    ModelFootprintSpec incoming =
        make_synthetic_moe_spec(static_cast<uint32_t>(WarpArchId::GEMMA4), gib(8ULL));
    incoming.weights.host_ram_bytes = gib(5ULL);

    MemoryGovernorCore gov_fail(tight);
    ASSERT_EQ(gov_fail.register_model(make_record("parked_2g", m2, WARP_MODEL_PRIORITY_P1,
                                                  ModelLifecycleState::RamParked, true, 100ULL)),
              WARP_OK);
    ASSERT_EQ(gov_fail.register_model(make_record("active_6g", m6, WARP_MODEL_PRIORITY_P1,
                                                  ModelLifecycleState::VramActive, true, 200ULL)),
              WARP_OK);

    const warp_model_config_t cfg = make_model_cfg("incoming", 1U, 4096U);
    const LoadPlanOutcome fail_out = gov_fail.plan_load_or_reconfig(incoming, cfg);
    EXPECT_EQ(fail_out.status, WARP_REFUSED_CAPACITY);
    EXPECT_EQ(fail_out.feasibility.feasible, 0U);
    EXPECT_EQ(fail_out.feasibility.infeasible_reason,
              static_cast<uint32_t>(WARP_INFEASIBLE_HOST_RAM_BUDGET));
    EXPECT_FALSE(fail_out.parking_plan.sufficient);
    EXPECT_GT(fail_out.feasibility.ram_deficit_bytes, gib(1ULL));
    EXPECT_EQ(fail_out.feasibility.ram_deficit_bytes,
              sat_sub_u64(fail_out.parking_plan.total_ram_needed_bytes,
                          fail_out.parking_plan.ram_freed_bytes));

    // When parked victim is 4 GiB (with 12 GiB host RAM -> same 8 GiB headroom), unloading
    // parked_4g covers the >3 GiB RAM deficit so the plan succeeds.
    BudgetSnapshot enough = tight;
    enough.host.ram_available_bytes = gib(12ULL);
    enough.host.pinned_budget_bytes = gib(12ULL);
    const ModelFootprintSpec m4 =
        make_synthetic_moe_spec(static_cast<uint32_t>(WarpArchId::GEMMA4), gib(4ULL));
    MemoryGovernorCore gov_ok(enough);
    ASSERT_EQ(gov_ok.register_model(make_record("parked_4g", m4, WARP_MODEL_PRIORITY_P1,
                                                ModelLifecycleState::RamParked, true, 100ULL)),
              WARP_OK);
    ASSERT_EQ(gov_ok.register_model(make_record("active_6g", m6, WARP_MODEL_PRIORITY_P1,
                                                ModelLifecycleState::VramActive, true, 200ULL)),
              WARP_OK);

    const LoadPlanOutcome ok_out = gov_ok.plan_load_or_reconfig(incoming, cfg);
    EXPECT_TRUE(ok_out.ok());
    EXPECT_EQ(ok_out.feasibility.feasible, 1U);
    ASSERT_EQ(ok_out.parking_plan.victims_to_park.size(), 1U);
    EXPECT_EQ(ok_out.parking_plan.victims_to_park[0], "active_6g");
    ASSERT_EQ(ok_out.parking_plan.victims_to_unload.size(), 1U);
    EXPECT_EQ(ok_out.parking_plan.victims_to_unload[0], "parked_4g");

    // Parking-only RAM overflow (incoming model_ram_req small, no parked victims) must also
    // report exact non-zero ram_deficit_bytes (never 0!).
    BudgetSnapshot park_only_tight = tight;
    park_only_tight.host.ram_available_bytes = gib(4ULL);
    MemoryGovernorCore gov_no_parked(park_only_tight);
    ASSERT_EQ(
        gov_no_parked.register_model(make_record("active_6g", m6, WARP_MODEL_PRIORITY_P1,
                                                 ModelLifecycleState::VramActive, true, 200ULL)),
        WARP_OK);
    ModelFootprintSpec incoming_no_ram = incoming;
    incoming_no_ram.weights.host_ram_bytes = 0ULL;
    const LoadPlanOutcome park_fail = gov_no_parked.plan_load_or_reconfig(incoming_no_ram, cfg);
    EXPECT_EQ(park_fail.status, WARP_REFUSED_CAPACITY);
    EXPECT_EQ(park_fail.feasibility.infeasible_reason,
              static_cast<uint32_t>(WARP_INFEASIBLE_HOST_RAM_BUDGET));
    EXPECT_GT(park_fail.feasibility.ram_deficit_bytes, gib(2ULL));
}

TEST(MemoryGovernorPolicyTest, HostPinnedBudgetRecoveryUnloadsRamParkedThenVramActiveVictims) {
    // Ample VRAM (32 GB) and ample total host RAM (64 GiB), but tight host_pinned_budget (3 GiB).
    BudgetSnapshot tight_pinned =
        make_tier_budget_snapshot(gib(32ULL), mib(30720ULL), mib(1024ULL), 170U, 64ULL, 52ULL);
    tight_pinned.host.pinned_budget_bytes = gib(3ULL);

    const ModelFootprintSpec gemma = make_gemma4_12b_v02_spec(); // 1.875 GiB pinned embeddings
    const warp_model_config_t cfg = make_model_cfg("incoming", 1U, 4096U);

    // 1. Recover HOST_PINNED_BUDGET by unloading an idle RAM_PARKED victim (vram_needed == 0,
    //    ram_needed == 0, pinned_needed > 0).
    {
        MemoryGovernorCore gov(tight_pinned);
        ASSERT_EQ(gov.register_model(make_record("parked_pinned", gemma, WARP_MODEL_PRIORITY_P1,
                                                 ModelLifecycleState::RamParked, true, 100ULL)),
                  WARP_OK);
        const LoadPlanOutcome out = gov.plan_load_or_reconfig(gemma, cfg);
        EXPECT_TRUE(out.ok());
        EXPECT_EQ(out.feasibility.feasible, 1U);
        EXPECT_EQ(out.feasibility.ram_deficit_bytes, 0ULL);
        EXPECT_TRUE(out.parking_plan.victims_to_park.empty());
        ASSERT_EQ(out.parking_plan.victims_to_unload.size(), 1U);
        EXPECT_EQ(out.parking_plan.victims_to_unload[0], "parked_pinned");
        EXPECT_GT(out.parking_plan.pinned_freed_bytes, gemma.weights.pinned_embed_bytes);
    }

    // 2. When no RAM_PARKED victims have pinned RAM, unload an idle VRAM_ACTIVE victim.
    {
        MemoryGovernorCore gov(tight_pinned);
        ASSERT_EQ(gov.register_model(make_record("active_pinned", gemma, WARP_MODEL_PRIORITY_P1,
                                                 ModelLifecycleState::VramActive, true, 100ULL)),
                  WARP_OK);
        const LoadPlanOutcome out = gov.plan_load_or_reconfig(gemma, cfg);
        EXPECT_TRUE(out.ok());
        EXPECT_EQ(out.feasibility.feasible, 1U);
        EXPECT_TRUE(out.parking_plan.victims_to_park.empty());
        ASSERT_EQ(out.parking_plan.victims_to_unload.size(), 1U);
        EXPECT_EQ(out.parking_plan.victims_to_unload[0], "active_pinned");
    }

    // 3. When BOTH VRAM and pinned are tight, a VRAM_ACTIVE victim initially selected for parking
    //    must be promoted cleanly to victims_to_unload without duplicating it in victims_to_park.
    {
        BudgetSnapshot tight_both =
            make_tier_budget_snapshot(mib(15852ULL), mib(14856ULL), mib(724ULL), 36U, 64ULL, 52ULL);
        tight_both.host.pinned_budget_bytes = gib(3ULL);
        MemoryGovernorCore gov(tight_both);
        ASSERT_EQ(gov.register_model(make_record("active_pinned", gemma, WARP_MODEL_PRIORITY_P1,
                                                 ModelLifecycleState::VramActive, true, 100ULL)),
                  WARP_OK);
        const LoadPlanOutcome out = gov.plan_load_or_reconfig(gemma, cfg);
        EXPECT_TRUE(out.ok());
        EXPECT_EQ(out.feasibility.feasible, 1U);
        EXPECT_TRUE(out.parking_plan.victims_to_park.empty());
        EXPECT_EQ(out.feasibility.models_to_park_count, 0U);
        ASSERT_EQ(out.parking_plan.victims_to_unload.size(), 1U);
        EXPECT_EQ(out.parking_plan.victims_to_unload[0], "active_pinned");
    }
}

TEST(MemoryGovernorAccountingTest, ReactivatingIsVramResidentAndNotReclaimableByParking) {
    const BudgetSnapshot b16 =
        make_tier_budget_snapshot(mib(15852ULL), mib(15200ULL), mib(0ULL), 36U);
    MemoryGovernorCore gov(b16);

    const ModelFootprintSpec pplx = make_pplx_decider_v02_spec();
    RegisteredModelRecord rec =
        make_record("pplx-reactivating", pplx, WARP_MODEL_PRIORITY_P0_SYSTEM1,
                    ModelLifecycleState::VramActive, /*parkable=*/true, 10ULL);
    rec.state = ModelLifecycleState::Reactivating;
    ASSERT_EQ(gov.register_model(rec), WARP_OK);

    const BudgetSnapshot cur = gov.current_budget();
    const uint64_t expected_vram =
        pplx.weights.vram_bytes + pinned_mmu_vram_overhead_bytes(pplx.weights.pinned_embed_bytes);
    EXPECT_EQ(cur.vram_occupied_by_other_models_bytes, expected_vram);
    EXPECT_EQ(cur.vram_reclaimable_by_parking_bytes, 0ULL);
    EXPECT_EQ(gov.pick_victim(), std::nullopt);

    const VramAccountingSnapshot snap = gov.reconcile_vram_accounting();
    EXPECT_EQ(snap.vram_weights_bytes, pplx.weights.vram_bytes);
}

TEST(MemoryGovernorAccountingTest, ReconcileLiveZeroOverridesReplaceStaleLedgerValues) {
    const BudgetSnapshot b16 =
        make_tier_budget_snapshot(mib(15852ULL), mib(15200ULL), mib(0ULL), 36U);
    MemoryGovernorCore gov(b16);

    const ModelFootprintSpec pplx = make_pplx_decider_v02_spec();
    RegisteredModelRecord active = make_record("active", pplx, WARP_MODEL_PRIORITY_P0_SYSTEM1,
                                               ModelLifecycleState::VramActive, true, 10ULL);
    active.vram_graphs_bytes = mib(128ULL);
    ASSERT_EQ(gov.register_model(active), WARP_OK);

    RegisteredModelRecord parked = make_record("parked", pplx, WARP_MODEL_PRIORITY_P1,
                                               ModelLifecycleState::RamParked, true, 20ULL);
    ASSERT_EQ(gov.register_model(parked), WARP_OK);

    // Omitted (std::nullopt) overrides fall back to ledger sums.
    const VramAccountingSnapshot ledger_snap = gov.reconcile_vram_accounting();
    EXPECT_EQ(ledger_snap.host.pinned_ram_bytes, 2ULL * pplx.weights.pinned_embed_bytes);
    EXPECT_EQ(ledger_snap.vram_graphs_reserved_bytes, mib(128ULL));
    EXPECT_EQ(ledger_snap.host.parked_bytes, pplx.weights.vram_bytes);
    EXPECT_EQ(ledger_snap.host.mlocked_bytes, pplx.weights.vram_bytes);

    // Explicit live 0ULL overrides MUST replace stale non-zero ledger entries.
    const VramAccountingSnapshot zero_snap = gov.reconcile_vram_accounting(0ULL, 0ULL, 0ULL, 0ULL);
    EXPECT_EQ(zero_snap.host.pinned_ram_bytes, 0ULL);
    EXPECT_EQ(zero_snap.vram_mmu_overhead_bytes, 0ULL);
    EXPECT_EQ(zero_snap.host.pinned_driver_ram_overhead_bytes, 0ULL);
    EXPECT_EQ(zero_snap.vram_graphs_reserved_bytes, 0ULL);
    EXPECT_EQ(zero_snap.host.parked_bytes, 0ULL);
    EXPECT_EQ(zero_snap.host.mlocked_bytes, 0ULL);

    // Mixed overrides replace only the provided optional fields.
    const VramAccountingSnapshot mixed_snap =
        gov.reconcile_vram_accounting(std::nullopt, 0ULL, std::nullopt, 0ULL);
    EXPECT_EQ(mixed_snap.host.pinned_ram_bytes, 2ULL * pplx.weights.pinned_embed_bytes);
    EXPECT_EQ(mixed_snap.vram_graphs_reserved_bytes, 0ULL);
    EXPECT_EQ(mixed_snap.host.parked_bytes, pplx.weights.vram_bytes);
    EXPECT_EQ(mixed_snap.host.mlocked_bytes, 0ULL);
}

TEST(MemoryGovernorPolicyTest, PlanLoadUsesResolvedKvCodecAndAccountsRetainedRamParkedResources) {
    // 1. QWEN4EXP with NVFP4_FWHT256: planned_*_bytes must use outcome.resolved.kv_codec (not
    //    default INT8) so planned_pinned_staging_bytes matches feasibility with 0 B drift.
    const BudgetSnapshot b32 =
        make_tier_budget_snapshot(gib(32ULL), mib(30720ULL), mib(1024ULL), 170U);
    MemoryGovernorCore gov32(b32);
    const ModelFootprintSpec q4 =
        make_synthetic_moe_spec(static_cast<uint32_t>(WarpArchId::QWEN4EXP), gib(6ULL), 24U);
    warp_model_config_t fp4_cfg = make_model_cfg("qwen4exp", 2U, 262144U);
    fp4_cfg.kv_codec = WARP_KV_CODEC_NVFP4_FWHT256;
    fp4_cfg.flags = WARP_MODEL_FLAG_DISABLE_PREFIX_CACHE;

    const LoadPlanOutcome fp4_plan = gov32.plan_load_or_reconfig(q4, fp4_cfg);
    ASSERT_TRUE(fp4_plan.ok());
    EXPECT_EQ(fp4_plan.resolved.kv_codec, WARP_KV_CODEC_NVFP4_FWHT256);
    EXPECT_EQ(fp4_plan.planned_persistent_scratch_bytes,
              MemoryGovernorCore::estimate_persistent_scratch_bytes(q4, 2U, 262144U, 512U, 64U,
                                                                    WARP_KV_CODEC_NVFP4_FWHT256));
    EXPECT_EQ(fp4_plan.planned_pinned_staging_bytes,
              MemoryGovernorCore::estimate_pinned_staging_bytes(q4, 2U, 262144U, 512U,
                                                                WARP_KV_CODEC_NVFP4_FWHT256));
    EXPECT_LT(fp4_plan.planned_persistent_scratch_bytes,
              MemoryGovernorCore::estimate_persistent_scratch_bytes(q4, 2U, 262144U, 512U, 64U,
                                                                    WARP_KV_CODEC_INT8));
    EXPECT_EQ(fp4_plan.feasibility.pinned_ram_bytes, fp4_plan.planned_pinned_staging_bytes);

    // 2. Transitioning an already-loaded model to RAM_PARKED accounts for retained persistent
    //    scratch & pinned staging and rejects req_ctx > native_ctx.
    const ModelFootprintSpec gemma = make_gemma4_12b_v02_spec();
    ASSERT_EQ(gov32.register_model(make_record("gemma12", gemma, WARP_MODEL_PRIORITY_P1,
                                               ModelLifecycleState::VramActive, true, 10ULL)),
              WARP_OK);

    const warp_model_config_t park_cfg =
        make_model_cfg("gemma12", 0U, 0U, WARP_MODEL_FLAG_NONE, WARP_MODEL_PRIORITY_AUTO,
                       WARP_TARGET_RESIDENCY_RAM_PARKED);
    const LoadPlanOutcome park_plan = gov32.plan_load_or_reconfig(gemma, park_cfg);
    ASSERT_TRUE(park_plan.ok());
    EXPECT_TRUE(park_plan.is_reconfigure);
    EXPECT_EQ(park_plan.resolved.target_residency, WARP_RESIDENCY_RAM_PARKED);
    EXPECT_GT(park_plan.planned_persistent_scratch_bytes, 0ULL);
    EXPECT_GT(park_plan.planned_pinned_staging_bytes, 0ULL);
    EXPECT_EQ(park_plan.feasibility.pinned_ram_bytes,
              gemma.weights.pinned_embed_bytes + park_plan.planned_pinned_staging_bytes);

    const warp_model_config_t bad_ctx_park =
        make_model_cfg("gemma12", 0U, gemma.native_context_tokens + 1U, WARP_MODEL_FLAG_NONE,
                       WARP_MODEL_PRIORITY_AUTO, WARP_TARGET_RESIDENCY_RAM_PARKED);
    const LoadPlanOutcome bad_ctx_out = gov32.plan_load_or_reconfig(gemma, bad_ctx_park);
    EXPECT_EQ(bad_ctx_out.status, WARP_ERR_INVALID_ARG);
    EXPECT_EQ(bad_ctx_out.feasibility.feasible, 0U);
    EXPECT_EQ(bad_ctx_out.feasibility.infeasible_reason,
              static_cast<uint32_t>(WARP_INFEASIBLE_CONTEXT_EXCEEDS_NATIVE));
}

TEST(MemoryGovernorMoETest, ReclaimOrderPrioritizesVramElasticMoEBeforeVramElasticKv) {
    const BudgetSnapshot b16 =
        make_tier_budget_snapshot(mib(15852ULL), mib(15200ULL), mib(0ULL), 36U);
    MemoryGovernorCore gov(b16);

    const ModelFootprintSpec spec =
        make_synthetic_moe_spec(static_cast<uint32_t>(WarpArchId::GEMMA4), gib(2ULL));
    ASSERT_EQ(gov.register_model(make_record("m_p1", spec, WARP_MODEL_PRIORITY_P1,
                                             ModelLifecycleState::VramActive, true, 500ULL)),
              WARP_OK);
    ASSERT_EQ(gov.register_model(make_record("m_p1_older_kv", spec, WARP_MODEL_PRIORITY_P1,
                                             ModelLifecycleState::VramActive, true, 100ULL)),
              WARP_OK);
    ASSERT_EQ(gov.register_model(make_record("m_p2_kv", spec, WARP_MODEL_PRIORITY_P2,
                                             ModelLifecycleState::VramActive, true, 900ULL)),
              WARP_OK);

    std::vector<std::string> reclaim_order;
    auto make_arena = [&](std::string arena_id, std::string owner, ArenaAccountingClass cls,
                          size_t& pages_avail) {
        GovernorArenaDescriptor d{};
        d.arena_id = std::move(arena_id);
        d.owner_model_id = std::move(owner);
        d.accounting_class = cls;
        d.callbacks.mapped_pages_fn = [&pages_avail]() noexcept { return pages_avail; };
        d.callbacks.reclaimable_pages_fn = [&pages_avail]() noexcept { return pages_avail; };
        d.callbacks.reclaim_pages_fn = [&pages_avail, &reclaim_order,
                                        tag = d.arena_id](size_t max_p) {
            const size_t take = std::min(pages_avail, max_p);
            pages_avail -= take;
            if (take > 0U) {
                reclaim_order.push_back(tag);
            }
            return take;
        };
        return d;
    };

    size_t p1_kv_pages = 4U;
    size_t p1_moe_pages = 4U;
    size_t p1_older_kv_pages = 4U;
    size_t p2_kv_pages = 3U;

    // Deliberately register ":va_kv" (alphabetically < ":va_moe") first!
    ASSERT_EQ(gov.register_arena(make_arena("m_p1:va_kv", "m_p1",
                                            ArenaAccountingClass::VramElasticKv, p1_kv_pages)),
              WARP_OK);
    ASSERT_EQ(gov.register_arena(make_arena("m_p1:va_moe", "m_p1",
                                            ArenaAccountingClass::VramElasticMoE, p1_moe_pages)),
              WARP_OK);
    ASSERT_EQ(
        gov.register_arena(make_arena("m_p1_older_kv:va_kv", "m_p1_older_kv",
                                      ArenaAccountingClass::VramElasticKv, p1_older_kv_pages)),
        WARP_OK);
    ASSERT_EQ(gov.register_arena(make_arena("m_p2_kv:va_kv", "m_p2_kv",
                                            ArenaAccountingClass::VramElasticKv, p2_kv_pages)),
              WARP_OK);

    // Request 7 pages: P2 KV (3 pages) first by rank, then P1 MoE (4 pages) strictly ahead of BOTH
    // m_p1:va_kv (same model) and m_p1_older_kv:va_kv (older P1 KV)!
    const size_t reclaimed = gov.reclaim_unpinned_pages_for_borrow(7U);
    EXPECT_EQ(reclaimed, 7U);
    ASSERT_EQ(reclaim_order.size(), 2U);
    EXPECT_EQ(reclaim_order[0], "m_p2_kv:va_kv");
    EXPECT_EQ(reclaim_order[1], "m_p1:va_moe");
    EXPECT_EQ(p2_kv_pages, 0U);
    EXPECT_EQ(p1_moe_pages, 0U);
    EXPECT_EQ(p1_kv_pages, 4U);
    EXPECT_EQ(p1_older_kv_pages, 4U);

    // Reconcile includes live VramElasticMoE mapped pages in moe.vram_bytes & total committed.
    p1_moe_pages = 50U;
    const VramAccountingSnapshot acct = gov.reconcile_vram_accounting();
    EXPECT_EQ(acct.moe.vram_bytes, 50ULL * kVmmPageBytes);
    EXPECT_EQ(acct.kv.vram_mapped_bytes, 8ULL * kVmmPageBytes);
    EXPECT_GE(acct.vram_total_committed_bytes, b16.vram_reserved_runtime_overhead_bytes +
                                                   acct.vram_weights_bytes + acct.moe.vram_bytes);
}

TEST(MemoryGovernorMoETest, PlanEvictionsSkipsHostBackedMoEInParkingRamCost) {
    BudgetSnapshot tight =
        make_tier_budget_snapshot(mib(15852ULL), mib(14856ULL), mib(724ULL), 36U, 32ULL, 18ULL);
    tight.host.ram_available_bytes = gib(16ULL);
    tight.host.pinned_budget_bytes = gib(16ULL);

    const ModelFootprintSpec moe_spec =
        make_synthetic_moe_spec(static_cast<uint32_t>(WarpArchId::GEMMA4), mib(2336ULL));

    // HYBRID_ELASTIC MoE victim: 2.28 GiB fixed weights, 8.5 GiB elastic VA_MoE, 11.97 GiB
    // CudaPinned expert mirror already counted in host RAM (~12.30 GiB used -> ~3.70 GiB headroom).
    RegisteredModelRecord hybrid_rec =
        make_record("moe-hybrid", moe_spec, WARP_MODEL_PRIORITY_P1, ModelLifecycleState::VramActive,
                    /*parkable=*/true, 100ULL, gib(1ULL));
    hybrid_rec.active_config.profile = WARP_PROFILE_HYBRID_ELASTIC;
    hybrid_rec.vram_weights_bytes = mib(2336ULL);
    hybrid_rec.moe.vram_budget_bytes = mib(8704ULL);  // 8.5 GiB
    hybrid_rec.host.pinned_ram_bytes = mib(12258ULL); // 11.97 GiB CudaPinned mirror

    MemoryGovernorCore gov_hybrid(tight);
    ASSERT_EQ(gov_hybrid.register_model(hybrid_rec), WARP_OK);

    // Parking frees 2.28 + 8.5 + 1.0 = 11.78 GiB VRAM while charging ONLY 2.28 GiB fixed weights
    // into parking_ram_cost (fits inside ~3.70 GiB RAM headroom without double-charging MoE!).
    const ParkingPlan plan_hybrid = gov_hybrid.plan_evictions(gib(10ULL), 0ULL);
    EXPECT_TRUE(plan_hybrid.sufficient);
    ASSERT_EQ(plan_hybrid.victims_to_park.size(), 1U);
    EXPECT_EQ(plan_hybrid.victims_to_park[0], "moe-hybrid");
    EXPECT_GE(plan_hybrid.vram_freed_bytes, mib(2336ULL + 8704ULL + 1024ULL));
    EXPECT_EQ(plan_hybrid.total_ram_needed_bytes, 0ULL);

    // Negative control: FULL_RESIDENT model with 0 B pinned mirror under 6 GiB RAM headroom MUST
    // charge full (fixed + MoE = 10.78 GiB) parking RAM cost and report insufficient!
    BudgetSnapshot full_tight = tight;
    full_tight.host.ram_available_bytes = gib(6ULL);
    RegisteredModelRecord full_rec = hybrid_rec;
    full_rec.model_id = "moe-full";
    full_rec.active_config.profile = WARP_PROFILE_FULL_RESIDENT;
    full_rec.host.pinned_ram_bytes = 0ULL;
    MemoryGovernorCore gov_full(full_tight);
    ASSERT_EQ(gov_full.register_model(full_rec), WARP_OK);

    const ParkingPlan plan_full = gov_full.plan_evictions(gib(10ULL), 0ULL);
    EXPECT_FALSE(plan_full.sufficient);
    EXPECT_GT(plan_full.total_ram_needed_bytes, gib(4ULL));
}

TEST(MemoryGovernorMoETest, SubMinimumExplicitMoeBudgetNeverFlipsFeasibleViaEviction) {
    BudgetSnapshot b24 =
        make_tier_budget_snapshot(gib(24ULL), mib(22000ULL), mib(1026ULL), 84U, 32ULL, 16ULL);
    MemoryGovernorCore gov(b24);

    // Register an idle RAM_PARKED model occupying 10 GiB pinned RAM (0 B VRAM), so the incoming
    // MoE load has deficits.vram_needed == 0ULL while deficits.pinned_needed > 0ULL.
    const ModelFootprintSpec gemma = make_gemma4_12b_v02_spec();
    RegisteredModelRecord pinned_victim = make_record("idle_pinned", gemma, WARP_MODEL_PRIORITY_P2,
                                                      ModelLifecycleState::RamParked, true, 10ULL);
    pinned_victim.host.pinned_ram_bytes = gib(10ULL);
    ASSERT_EQ(gov.register_model(pinned_victim), WARP_OK);

    ModelFootprintSpec moe =
        make_synthetic_moe_spec(static_cast<uint32_t>(WarpArchId::GEMMA4), gib(2ULL));
    moe.moe.layers = 30U;
    moe.moe.num_experts = 128U;
    moe.moe.blob_stride_bytes = 3346432ULL; // align_up_2m = 4 MiB minimum VA_MoE
    moe.moe.vram_experts_bytes = gib(12ULL);

    warp_model_config_t cfg = make_model_cfg("moe_submin", 2U, 32768U);
    cfg.moe_vram_budget_bytes = mib(2ULL); // Below 4 MiB minimum -> unrecoverable by eviction!

    const LoadPlanOutcome plan = gov.plan_load_or_reconfig(moe, cfg);
    EXPECT_FALSE(plan.ok());
    EXPECT_EQ(plan.status, WARP_REFUSED_CAPACITY);
    EXPECT_EQ(plan.feasibility.feasible, 0U);
    EXPECT_EQ(plan.feasibility.infeasible_reason,
              static_cast<uint32_t>(WARP_INFEASIBLE_VRAM_BUDGET));
    EXPECT_GE(plan.feasibility.vram_deficit_bytes, mib(2ULL));
    EXPECT_TRUE(plan.parking_plan.victims_to_park.empty());
    EXPECT_TRUE(plan.parking_plan.victims_to_unload.empty());
}

TEST(MemoryGovernorMoETest, PostBorrowRestorePrioritizesMoEHandlesPartialZeroAndUnregister) {
    const BudgetSnapshot b16 =
        make_tier_budget_snapshot(mib(15852ULL), mib(15200ULL), mib(0ULL), 36U);
    MemoryGovernorCore gov(b16);

    const ModelFootprintSpec spec =
        make_synthetic_moe_spec(static_cast<uint32_t>(WarpArchId::GEMMA4), gib(2ULL));
    ASSERT_EQ(gov.register_model(make_record("m_p1", spec, WARP_MODEL_PRIORITY_P1,
                                             ModelLifecycleState::VramActive, true, 500ULL)),
              WARP_OK);
    ASSERT_EQ(gov.register_model(make_record("m_p2", spec, WARP_MODEL_PRIORITY_P2,
                                             ModelLifecycleState::VramActive, true, 100ULL)),
              WARP_OK);

    size_t p1_moe_pages = 6U;
    size_t p2_moe_pages = 4U;
    size_t p2_kv_pages = 4U;
    size_t p1_restore_limit = 2U; // Force partial restore on first release!
    size_t p2_moe_restore_calls = 0U;
    std::vector<std::string> restore_order;

    auto make_arena = [&](std::string arena_id, std::string owner, ArenaAccountingClass cls,
                          size_t& mapped, size_t max_cap, size_t* restore_limit = nullptr,
                          size_t* call_counter = nullptr) {
        GovernorArenaDescriptor d{};
        d.arena_id = std::move(arena_id);
        d.owner_model_id = std::move(owner);
        d.accounting_class = cls;
        d.callbacks.mapped_pages_fn = [&mapped]() noexcept { return mapped; };
        d.callbacks.reclaimable_pages_fn = [&mapped]() noexcept { return mapped; };
        d.callbacks.reclaim_pages_fn = [&mapped](size_t max_p) {
            const size_t take = std::min(mapped, max_p);
            mapped -= take;
            return take;
        };
        d.callbacks.restore_pages_fn = [&mapped, &restore_order, tag = d.arena_id, max_cap,
                                        restore_limit, call_counter](size_t max_p) {
            if (call_counter != nullptr) {
                ++(*call_counter);
            }
            const size_t cap_headroom = (max_cap > mapped) ? (max_cap - mapped) : 0U;
            size_t give = std::min(max_p, cap_headroom);
            if (restore_limit != nullptr) {
                give = std::min(give, *restore_limit);
            }
            mapped += give;
            if (give > 0U) {
                restore_order.push_back(tag);
            }
            return give;
        };
        return d;
    };

    ASSERT_EQ(
        gov.register_arena(make_arena("m_p1:va_moe", "m_p1", ArenaAccountingClass::VramElasticMoE,
                                      p1_moe_pages, 6U, &p1_restore_limit)),
        WARP_OK);
    ASSERT_EQ(
        gov.register_arena(make_arena("m_p2:va_moe", "m_p2", ArenaAccountingClass::VramElasticMoE,
                                      p2_moe_pages, 4U, nullptr, &p2_moe_restore_calls)),
        WARP_OK);
    ASSERT_EQ(gov.register_arena(make_arena("m_p2:va_kv", "m_p2",
                                            ArenaAccountingClass::VramElasticKv, p2_kv_pages, 4U)),
              WARP_OK);

    // Reclaim 12 pages: P2 MoE (4) + P2 KV (4) + P1 MoE (4).
    ASSERT_EQ(gov.reclaim_unpinned_pages_for_borrow(12U), 12U);
    EXPECT_EQ(gov.borrowed_deficit_pages("m_p1:va_moe"), 4U);
    EXPECT_EQ(gov.borrowed_deficit_pages("m_p2:va_moe"), 4U);
    EXPECT_EQ(gov.borrowed_deficit_pages("m_p2:va_kv"), 4U);
    EXPECT_EQ(gov.borrowed_deficit_pages(), 12U);

    // 0 released pages is a strict no-op.
    EXPECT_EQ(gov.on_encoder_borrow_released(0U), 0U);
    EXPECT_TRUE(restore_order.empty());

    // Release 6 pages: restores P1 MoE FIRST (higher priority than P2 MoE, and MoE before KV).
    // P1 MoE claims 4, partially restores 2 (2 returned to deficit); P2 MoE claims 2, restores 2.
    EXPECT_EQ(gov.on_encoder_borrow_released(6U), 4U);
    ASSERT_EQ(restore_order.size(), 2U);
    EXPECT_EQ(restore_order[0], "m_p1:va_moe");
    EXPECT_EQ(restore_order[1], "m_p2:va_moe");
    EXPECT_EQ(p1_moe_pages, 4U); // 2 + 2
    EXPECT_EQ(p2_moe_pages, 2U); // 0 + 2
    EXPECT_EQ(p2_kv_pages, 0U);
    EXPECT_EQ(gov.borrowed_deficit_pages("m_p1:va_moe"), 2U);
    EXPECT_EQ(gov.borrowed_deficit_pages("m_p2:va_moe"), 2U);

    // Unregistering m_p2:va_moe cleanly removes both its restore hook and its deficit.
    const size_t calls_before_unreg = p2_moe_restore_calls;
    ASSERT_EQ(gov.unregister_arena("m_p2:va_moe"), WARP_OK);
    EXPECT_EQ(gov.borrowed_deficit_pages("m_p2:va_moe"), 0U);
    EXPECT_EQ(gov.set_arena_restore_callback("m_p2:va_moe", {}), WARP_ERR_NOT_FOUND);
    EXPECT_EQ(gov.set_arena_restore_callback("", {}), WARP_ERR_INVALID_ARG);

    // Remove partial limit on P1 MoE and release 6 pages -> restores remaining 2 on P1 MoE + 4 KV.
    p1_restore_limit = 10U;
    EXPECT_EQ(gov.on_encoder_borrow_released(6U), 6U);
    EXPECT_EQ(p2_moe_restore_calls, calls_before_unreg);
    EXPECT_EQ(p1_moe_pages, 6U);
    EXPECT_EQ(p2_kv_pages, 4U);
    EXPECT_EQ(gov.borrowed_deficit_pages(), 0U);
}

TEST(MemoryGovernorConcurrencyTest, PostBorrowRestoreCallbacksRunOutsideGovernorMutexTsan) {
    const BudgetSnapshot b16 =
        make_tier_budget_snapshot(mib(15852ULL), mib(15200ULL), mib(0ULL), 36U);
    MemoryGovernorCore gov(b16);

    std::mutex arena_mu;
    size_t mapped_pages = 16U;
    constexpr size_t kMaxPages = 16U;

    GovernorArenaDescriptor moe{};
    moe.arena_id = "model_moe:va_moe";
    moe.owner_model_id = "model_moe";
    moe.accounting_class = ArenaAccountingClass::VramElasticMoE;
    moe.callbacks.mapped_pages_fn = [&]() {
        const std::scoped_lock lk(arena_mu);
        return mapped_pages;
    };
    moe.callbacks.reclaimable_pages_fn = [&]() {
        const std::scoped_lock lk(arena_mu);
        return mapped_pages;
    };
    moe.callbacks.reclaim_pages_fn = [&](size_t max_p) {
        const std::scoped_lock lk(arena_mu);
        (void)gov.current_budget();
        const size_t take = std::min(mapped_pages, max_p);
        mapped_pages -= take;
        return take;
    };
    ASSERT_EQ(gov.register_arena(std::move(moe)), WARP_OK);

    // Attach restore callback via set_arena_restore_callback; re-entering gov.current_budget()
    // under arena_mu proves restore callbacks run strictly outside mu_.
    ASSERT_EQ(gov.set_arena_restore_callback("model_moe:va_moe",
                                             [&](size_t max_p) {
                                                 const std::scoped_lock lk(arena_mu);
                                                 (void)gov.current_budget();
                                                 const size_t give =
                                                     std::min(max_p, kMaxPages - mapped_pages);
                                                 mapped_pages += give;
                                                 return give;
                                             }),
              WARP_OK);

    std::atomic<bool> stop{false};
    std::thread observer([&]() {
        while (!stop.load(std::memory_order_acquire)) {
            (void)gov.reconcile_vram_accounting();
            (void)gov.borrowed_deficit_pages();
        }
    });

    std::vector<std::thread> borrowers;
    borrowers.reserve(4U);
    for (int t = 0; t < 4; ++t) {
        borrowers.emplace_back([&]() {
            for (int iter = 0; iter < 50; ++iter) {
                const size_t got = gov.reclaim_unpinned_pages_for_borrow(3U);
                std::this_thread::yield();
                if (got > 0U) {
                    (void)gov.on_encoder_borrow_released(got);
                }
            }
        });
    }

    for (std::thread& th : borrowers) {
        th.join();
    }
    stop.store(true, std::memory_order_release);
    observer.join();

    // Flush any deficit that raced between concurrent threads (at most 16 pages).
    (void)gov.on_encoder_borrow_released(kMaxPages);
    EXPECT_EQ(gov.borrowed_deficit_pages(), 0U);
    EXPECT_EQ(mapped_pages, kMaxPages);
}

TEST(MemoryGovernorAccountingTest, VisionVramAccountingAndInvalidVisionModeRejection) {
    const BudgetSnapshot b24 =
        make_tier_budget_snapshot(gib(24ULL), mib(22528ULL), mib(1024ULL), 70U);
    MemoryGovernorCore gov(b24);

    ModelFootprintSpec spec =
        make_synthetic_moe_spec(static_cast<uint32_t>(WarpArchId::GEMMA4), gib(4ULL));
    spec.vision.bytes = mib(1092ULL);
    spec.vision.encoder_borrow_pages = 180U;
    EXPECT_TRUE(spec.has_vision());

    RegisteredModelRecord rec = make_record("vision_vram", spec, WARP_MODEL_PRIORITY_P1,
                                            ModelLifecycleState::VramActive, true, 100ULL);
    rec.vision.vram_bytes = mib(1092ULL);
    ASSERT_EQ(gov.register_model(rec), WARP_OK);

    const BudgetSnapshot cur = gov.current_budget();
    EXPECT_EQ(cur.vram_occupied_by_other_models_bytes, gib(4ULL) + mib(1092ULL));
    EXPECT_EQ(cur.vram_reclaimable_by_parking_bytes, gib(4ULL) + mib(1092ULL));

    const VramAccountingSnapshot acct = gov.reconcile_vram_accounting();
    EXPECT_EQ(acct.vram_vision_bytes, mib(1092ULL));
    EXPECT_EQ(acct.vram_total_committed_bytes,
              b24.vram_reserved_runtime_overhead_bytes + gib(4ULL) + mib(1092ULL));

    // Invalid vision_mode enum rejected cleanly.
    warp_model_config_t bad_cfg = make_model_cfg("incoming_bad_vision", 1U, 4096U);
    bad_cfg.vision_mode = static_cast<uint32_t>(WARP_VISION_MODE_DISABLED) + 1U;
    const LoadPlanOutcome bad_out = gov.plan_load_or_reconfig(spec, bad_cfg);
    EXPECT_EQ(bad_out.status, WARP_ERR_INVALID_ARG);
}

TEST(MemoryGovernorAccountingTest, AudioVramAccountingZeroDriftAndInvalidAudioModeRejection) {
    const BudgetSnapshot b24 =
        make_tier_budget_snapshot(gib(24ULL), mib(22528ULL), mib(1026ULL), 70U);
    MemoryGovernorCore gov(b24);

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
    EXPECT_TRUE(emb.has_audio());
    EXPECT_TRUE(emb.has_independent_audio());

    // 1. Plan on 24 GB tier resolves AUTO -> FULL residency (vision=VRAM, audio=VRAM, P0_ULTRA).
    warp_model_config_t cfg = make_model_cfg("embg2", 0U, 0U);
    const LoadPlanOutcome plan = gov.plan_load_or_reconfig(emb, cfg);
    ASSERT_TRUE(plan.ok()) << plan.error;
    EXPECT_EQ(plan.resolved.priority, WARP_MODEL_PRIORITY_P0_ULTRA);
    EXPECT_EQ(plan.resolved.vision_mode, WARP_VISION_MODE_VRAM);
    EXPECT_EQ(plan.resolved.audio_mode, WARP_AUDIO_MODE_VRAM);
    EXPECT_EQ(plan.feasibility.vram_vision_bytes, mib(320ULL));
    EXPECT_EQ(plan.feasibility.vram_audio_bytes, mib(584ULL));
    EXPECT_EQ(plan.feasibility.pinned_audio_bytes, 0ULL);

    // 2. Registering resident audio accounts vram_audio_bytes cleanly with 0 B drift.
    RegisteredModelRecord rec = make_record("embg2", emb, WARP_MODEL_PRIORITY_P0_ULTRA,
                                            ModelLifecycleState::VramActive, true, 100ULL);
    rec.vision.vram_bytes = mib(320ULL);
    rec.audio.vram_bytes = mib(584ULL);
    ASSERT_EQ(gov.register_model(rec), WARP_OK);

    const BudgetSnapshot cur = gov.current_budget();
    EXPECT_EQ(cur.vram_occupied_by_other_models_bytes, mib(518ULL + 320ULL + 584ULL));

    const VramAccountingSnapshot acct = gov.reconcile_vram_accounting();
    EXPECT_EQ(acct.vram_vision_bytes, mib(320ULL));
    EXPECT_EQ(acct.vram_audio_bytes, mib(584ULL));
    EXPECT_EQ(acct.vram_total_committed_bytes,
              b24.vram_reserved_runtime_overhead_bytes + mib(518ULL + 320ULL + 584ULL));

    // 3. Invalid audio_mode enum rejected cleanly with WARP_ERR_INVALID_ARG.
    warp_model_config_t bad_cfg = make_model_cfg("incoming_bad_audio", 1U, 4096U);
    bad_cfg.audio_mode = static_cast<uint32_t>(WARP_AUDIO_MODE_DISABLED) + 1U;
    const LoadPlanOutcome bad_out = gov.plan_load_or_reconfig(emb, bad_cfg);
    EXPECT_EQ(bad_out.status, WARP_ERR_INVALID_ARG);

    // 4. Unsupported audio_mode on audio-less model rejected with WARP_ERR_UNSUPPORTED.
    const ModelFootprintSpec text_spec = make_gemma4_12b_v02_spec();
    warp_model_config_t unsup_cfg = make_model_cfg("text_bad_audio", 1U, 4096U);
    unsup_cfg.audio_mode = WARP_AUDIO_MODE_VRAM;
    const LoadPlanOutcome unsup_out = gov.plan_load_or_reconfig(text_spec, unsup_cfg);
    EXPECT_EQ(unsup_out.status, WARP_ERR_UNSUPPORTED);
    EXPECT_EQ(unsup_out.feasibility.infeasible_reason,
              static_cast<uint32_t>(WARP_INFEASIBLE_UNSUPPORTED_AUDIO_MODE));
}

} // namespace
} // namespace warp::core
