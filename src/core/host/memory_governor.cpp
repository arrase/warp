#include "warp/core/memory_governor.hpp"

#include "warp/checked_math.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace warp::core {
namespace {

constexpr uint32_t kDefaultMaxContextTokens = 32768U;
constexpr uint32_t kDefaultPipeBMaxContextTokens = 2048U;
constexpr uint32_t kDefaultMaxChunkTokens = 512U;
constexpr uint32_t kDefaultEvalLmHeadMicroBatch = 64U;

// Strict eviction priority rank: smaller rank is evicted FIRST (P2 -> P1 -> P0_SYSTEM1 -> P0_ULTRA).
[[nodiscard]] constexpr uint8_t eviction_rank(warp_model_priority_t priority) noexcept {
    switch (priority) {
    case WARP_MODEL_PRIORITY_P2:
        return 0U;
    case WARP_MODEL_PRIORITY_P1:
    case WARP_MODEL_PRIORITY_AUTO:
        return 1U;
    case WARP_MODEL_PRIORITY_P0_SYSTEM1:
        return 2U;
    case WARP_MODEL_PRIORITY_P0_ULTRA:
        return 3U;
    }
    return 1U;
}

[[nodiscard]] constexpr bool is_vram_resident_state(ModelLifecycleState state) noexcept {
    return state == ModelLifecycleState::VramActive || state == ModelLifecycleState::Reactivating ||
           is_draining_state(state);
}

[[nodiscard]] constexpr warp_target_residency_t
residency_to_target(warp_residency_t residency) noexcept {
    switch (residency) {
    case WARP_RESIDENCY_VRAM_ACTIVE:
        return WARP_TARGET_RESIDENCY_VRAM_ACTIVE;
    case WARP_RESIDENCY_RAM_PARKED:
        return WARP_TARGET_RESIDENCY_RAM_PARKED;
    case WARP_RESIDENCY_UNLOADED:
        return WARP_TARGET_RESIDENCY_UNLOADED;
    }
    return WARP_TARGET_RESIDENCY_VRAM_ACTIVE;
}

[[nodiscard]] constexpr warp_status_t
infeasible_reason_to_status(uint32_t infeasible_reason) noexcept {
    switch (static_cast<warp_infeasible_reason_t>(infeasible_reason)) {
    case WARP_INFEASIBLE_NONE:
        return WARP_OK;
    case WARP_INFEASIBLE_UNSUPPORTED_KV_CODEC:
    case WARP_INFEASIBLE_CONTEXT_EXCEEDS_NATIVE:
        return WARP_ERR_INVALID_ARG;
    case WARP_INFEASIBLE_UNSUPPORTED_SPECULATIVE:
    case WARP_INFEASIBLE_UNSUPPORTED_VISION_MODE:
    case WARP_INFEASIBLE_UNSUPPORTED_AUDIO_MODE:
    case WARP_INFEASIBLE_UNSUPPORTED_PLE_PLACEMENT:
        return WARP_ERR_UNSUPPORTED;
    case WARP_INFEASIBLE_VRAM_BUDGET:
    case WARP_INFEASIBLE_HOST_PINNED_BUDGET:
    case WARP_INFEASIBLE_HOST_RAM_BUDGET:
    case WARP_INFEASIBLE_PERSISTENT_SCRATCH:
        return WARP_REFUSED_CAPACITY;
    }
    return WARP_REFUSED_CAPACITY;
}

struct VictimCandidate {
    std::string model_id;
    uint8_t rank = 1U;
    bool parkable = false;
    uint64_t last_active_ns = 0ULL;
    uint64_t parking_ram_cost_bytes = 0ULL;
    uint64_t vram_freed_bytes = 0ULL;
    uint64_t ram_freed_bytes = 0ULL;
    uint64_t pinned_freed_bytes = 0ULL;
    uint64_t mmu_freed_bytes = 0ULL;
};

[[nodiscard]] constexpr uint8_t
borrow_reclaim_class_order(ArenaAccountingClass accounting_class) noexcept {
    return (accounting_class == ArenaAccountingClass::VramElasticMoE) ? 0U : 1U;
}

struct BorrowOrderKey {
    ArenaAccountingClass accounting_class = ArenaAccountingClass::VramElasticKv;
    uint8_t rank = 1U;
    uint64_t last_active_ns = 0ULL;
    std::string_view arena_id;
};

[[nodiscard]] bool borrow_reclaim_comes_first(const BorrowOrderKey& a,
                                              const BorrowOrderKey& b) noexcept {
    if (a.rank != b.rank) {
        return a.rank < b.rank;
    }
    if (const auto [cls_a, cls_b] = std::pair{borrow_reclaim_class_order(a.accounting_class),
                                              borrow_reclaim_class_order(b.accounting_class)};
        cls_a != cls_b) {
        return cls_a < cls_b;
    }
    if (a.last_active_ns != b.last_active_ns) {
        return a.last_active_ns < b.last_active_ns;
    }
    return a.arena_id < b.arena_id;
}

[[nodiscard]] bool borrow_restore_comes_first(const BorrowOrderKey& a,
                                              const BorrowOrderKey& b) noexcept {
    if (const auto [cls_a, cls_b] = std::pair{borrow_reclaim_class_order(a.accounting_class),
                                              borrow_reclaim_class_order(b.accounting_class)};
        cls_a != cls_b) {
        return cls_a < cls_b;
    }
    if (a.rank != b.rank) {
        return a.rank > b.rank;
    }
    if (a.last_active_ns != b.last_active_ns) {
        return a.last_active_ns > b.last_active_ns;
    }
    return a.arena_id < b.arena_id;
}

[[nodiscard]] bool victim_comes_first(const VictimCandidate& a, const VictimCandidate& b) noexcept {
    if (a.rank != b.rank) {
        return a.rank < b.rank;
    }
    if (a.last_active_ns != b.last_active_ns) {
        return a.last_active_ns < b.last_active_ns;
    }
    return a.model_id < b.model_id;
}

[[nodiscard]] constexpr uint32_t value_or_default(uint32_t value, uint32_t fallback) noexcept {
    return (value > 0U) ? value : fallback;
}

[[nodiscard]] constexpr warp_residency_t resolve_target_residency(uint32_t raw_target) noexcept {
    switch (static_cast<warp_target_residency_t>(raw_target)) {
    case WARP_TARGET_RESIDENCY_RAM_PARKED:
        return WARP_RESIDENCY_RAM_PARKED;
    case WARP_TARGET_RESIDENCY_UNLOADED:
        return WARP_RESIDENCY_UNLOADED;
    case WARP_TARGET_RESIDENCY_AUTO:
    case WARP_TARGET_RESIDENCY_VRAM_ACTIVE:
        return WARP_RESIDENCY_VRAM_ACTIVE;
    }
    return WARP_RESIDENCY_VRAM_ACTIVE;
}

[[nodiscard]] constexpr bool is_hard_policy_failure(uint32_t infeasible_reason) noexcept {
    switch (static_cast<warp_infeasible_reason_t>(infeasible_reason)) {
    case WARP_INFEASIBLE_UNSUPPORTED_KV_CODEC:
    case WARP_INFEASIBLE_UNSUPPORTED_SPECULATIVE:
    case WARP_INFEASIBLE_UNSUPPORTED_VISION_MODE:
    case WARP_INFEASIBLE_UNSUPPORTED_AUDIO_MODE:
    case WARP_INFEASIBLE_UNSUPPORTED_PLE_PLACEMENT:
    case WARP_INFEASIBLE_CONTEXT_EXCEEDS_NATIVE:
    case WARP_INFEASIBLE_PERSISTENT_SCRATCH:
        return true;
    case WARP_INFEASIBLE_NONE:
    case WARP_INFEASIBLE_VRAM_BUDGET:
    case WARP_INFEASIBLE_HOST_PINNED_BUDGET:
    case WARP_INFEASIBLE_HOST_RAM_BUDGET:
        return false;
    }
    return false;
}

[[nodiscard]] constexpr warp_infeasible_reason_t
classify_budget_deficit(uint64_t vram_def, uint64_t pinned_def) noexcept {
    if (vram_def > 0ULL) {
        return WARP_INFEASIBLE_VRAM_BUDGET;
    }
    if (pinned_def > 0ULL) {
        return WARP_INFEASIBLE_HOST_PINNED_BUDGET;
    }
    return WARP_INFEASIBLE_HOST_RAM_BUDGET;
}

struct EvictionRamBudget {
    uint64_t host_ram_available_bytes = 0ULL;
    uint64_t remaining_headroom = 0ULL;
    uint64_t direct_ram_needed = 0ULL;

    [[nodiscard]] uint64_t total_ram_needed(uint64_t park_cost) const noexcept {
        if (host_ram_available_bytes == 0ULL) {
            return 0ULL;
        }
        const uint64_t park_ram_needed = sat_sub_u64(park_cost, remaining_headroom);
        uint64_t total = 0ULL;
        if (!checked_add_u64(direct_ram_needed, park_ram_needed, total)) {
            return std::numeric_limits<uint64_t>::max();
        }
        return total;
    }
};

// Consume host RAM headroom ONCE across both incoming model_ram_req_bytes and parking_ram_cost.
[[nodiscard]] EvictionRamBudget make_eviction_ram_budget(uint64_t host_ram_available_bytes,
                                                         uint64_t current_host_ram_used,
                                                         uint64_t model_ram_req_bytes) noexcept {
    const uint64_t ram_headroom = (host_ram_available_bytes > 0ULL)
                                      ? sat_sub_u64(host_ram_available_bytes, current_host_ram_used)
                                      : std::numeric_limits<uint64_t>::max();
    return EvictionRamBudget{
        .host_ram_available_bytes = host_ram_available_bytes,
        .remaining_headroom = sat_sub_u64(ram_headroom, model_ram_req_bytes),
        .direct_ram_needed = sat_sub_u64(model_ram_req_bytes, ram_headroom),
    };
}

[[nodiscard]] uint64_t
select_active_victims_to_park(const std::vector<VictimCandidate>& active_victims,
                              uint64_t vram_needed_bytes, ParkingPlan& plan) {
    uint64_t parking_ram_cost = 0ULL;
    for (const VictimCandidate& v : active_victims) {
        if (plan.vram_freed_bytes >= vram_needed_bytes) {
            break;
        }
        if (!v.parkable || v.vram_freed_bytes == 0ULL) {
            continue;
        }
        plan.victims_to_park.push_back(v.model_id);
        plan.vram_freed_bytes += v.vram_freed_bytes;
        parking_ram_cost += v.parking_ram_cost_bytes;
    }
    return parking_ram_cost;
}

void select_parked_victims_to_unload(const std::vector<VictimCandidate>& parked_victims,
                                     uint64_t total_ram_needed, uint64_t pinned_needed_bytes,
                                     ParkingPlan& plan) {
    for (const VictimCandidate& v : parked_victims) {
        const bool need_ram = plan.ram_freed_bytes < total_ram_needed;
        const bool need_pinned = plan.pinned_freed_bytes < pinned_needed_bytes;
        if (!need_ram && !need_pinned) {
            break;
        }
        if ((!need_ram || v.ram_freed_bytes == 0ULL) &&
            (!need_pinned || v.pinned_freed_bytes == 0ULL)) {
            continue;
        }
        plan.victims_to_unload.push_back(v.model_id);
        plan.ram_freed_bytes += v.ram_freed_bytes;
        plan.pinned_freed_bytes += v.pinned_freed_bytes;
        plan.vram_freed_bytes += v.mmu_freed_bytes;
    }
}

// Parking does not release pinned RAM; unload idle VRAM_ACTIVE victims if pinned budget is
// still short after checking RAM_PARKED victims.
[[nodiscard]] uint64_t
unload_active_victims_for_pinned(const std::vector<VictimCandidate>& active_victims,
                                 uint64_t pinned_needed_bytes, const EvictionRamBudget& ram_budget,
                                 uint64_t& parking_ram_cost, ParkingPlan& plan) {
    uint64_t total_ram_needed = ram_budget.total_ram_needed(parking_ram_cost);
    for (const VictimCandidate& v : active_victims) {
        if (plan.pinned_freed_bytes >= pinned_needed_bytes) {
            break;
        }
        if (v.pinned_freed_bytes == 0ULL) {
            continue;
        }
        if (const auto park_it = std::ranges::find(plan.victims_to_park, v.model_id);
            park_it != plan.victims_to_park.end()) {
            plan.victims_to_park.erase(park_it);
            parking_ram_cost = sat_sub_u64(parking_ram_cost, v.parking_ram_cost_bytes);
            total_ram_needed = ram_budget.total_ram_needed(parking_ram_cost);
            plan.vram_freed_bytes += v.mmu_freed_bytes;
        } else {
            plan.vram_freed_bytes += v.vram_freed_bytes + v.mmu_freed_bytes;
        }
        plan.victims_to_unload.push_back(v.model_id);
        plan.ram_freed_bytes += v.ram_freed_bytes;
        plan.pinned_freed_bytes += v.pinned_freed_bytes;
    }
    return total_ram_needed;
}

[[nodiscard]] warp_model_config_t
merge_reconfig_defaults(const warp_model_config_t& req_cfg,
                        const RegisteredModelRecord& existing) noexcept {
    warp_model_config_t eff = req_cfg;
    const ResolvedModelConfig& cur = existing.active_config;
    eff.max_batch = value_or_default(eff.max_batch, cur.max_batch);
    eff.max_context_tokens = value_or_default(eff.max_context_tokens, cur.max_context_tokens);
    eff.max_chunk_tokens = value_or_default(eff.max_chunk_tokens, cur.max_chunk_tokens);
    eff.eval_lm_head_micro_batch =
        value_or_default(eff.eval_lm_head_micro_batch, cur.eval_lm_head_micro_batch);
    if (eff.kv_codec == static_cast<uint32_t>(WARP_KV_CODEC_AUTO)) {
        eff.kv_codec = static_cast<uint32_t>(cur.kv_codec);
    }
    if (eff.speculative == static_cast<uint32_t>(WARP_SPECULATIVE_AUTO)) {
        eff.speculative = static_cast<uint32_t>(cur.speculative);
    }
    if (eff.priority == static_cast<uint32_t>(WARP_MODEL_PRIORITY_AUTO)) {
        eff.priority = static_cast<uint32_t>(cur.priority);
    }
    if (eff.target_residency == static_cast<uint32_t>(WARP_TARGET_RESIDENCY_AUTO)) {
        eff.target_residency =
            static_cast<uint32_t>(residency_to_target(lifecycle_to_residency(existing.state)));
    }
    if (eff.moe_vram_budget_bytes == 0ULL) {
        eff.moe_vram_budget_bytes = cur.moe_vram_budget_bytes;
    }
    if (eff.vision_mode == static_cast<uint32_t>(WARP_VISION_MODE_AUTO)) {
        eff.vision_mode = static_cast<uint32_t>(cur.vision_mode);
    }
    if (const bool coupled_vision_toggled =
            (existing.spec.audio.bytes == 0ULL) && existing.spec.vision.has_audio &&
            (eff.vision_mode != static_cast<uint32_t>(cur.vision_mode));
        eff.audio_mode == static_cast<uint32_t>(WARP_AUDIO_MODE_AUTO) && !coupled_vision_toggled) {
        eff.audio_mode = static_cast<uint32_t>(cur.audio_mode);
    }
    if (eff.ple_placement == static_cast<uint32_t>(WARP_PLE_PLACEMENT_AUTO)) {
        eff.ple_placement = static_cast<uint32_t>(cur.ple_placement);
    }
    return eff;
}

[[nodiscard]] ResolvedModelConfig
build_resolved_model_config(const ModelFootprintSpec& spec, const warp_model_config_t& eff,
                            const warp_feasibility_t& feas,
                            const Result<warp_kv_codec_t>& codec_res,
                            const Result<warp_speculative_mode_t>& spec_res) noexcept {
    const uint32_t default_batch =
        spec.stateless_readout ? 1U : std::max(1U, spec.default_max_batch);
    const uint32_t native_ctx =
        value_or_default(spec.native_context_tokens, kDefaultMaxContextTokens);
    const warp_kv_codec_t fallback_codec = codec_res.ok() ? *codec_res.value : WARP_KV_CODEC_BF16;

    ResolvedModelConfig resolved{};
    resolved.flags = eff.flags;
    resolved.max_batch = value_or_default(eff.max_batch, default_batch);
    const uint32_t default_ctx_cap = (spec.pipeline_kind == WARP_PIPELINE_B)
                                         ? kDefaultPipeBMaxContextTokens
                                         : kDefaultMaxContextTokens;
    resolved.max_context_tokens =
        value_or_default(eff.max_context_tokens, std::min(default_ctx_cap, native_ctx));
    resolved.max_chunk_tokens = value_or_default(eff.max_chunk_tokens, kDefaultMaxChunkTokens);
    resolved.eval_lm_head_micro_batch =
        value_or_default(eff.eval_lm_head_micro_batch, kDefaultEvalLmHeadMicroBatch);
    resolved.target_residency = resolve_target_residency(eff.target_residency);
    resolved.kv_codec = (feas.recommended_kv_codec != 0U)
                            ? static_cast<warp_kv_codec_t>(feas.recommended_kv_codec)
                            : fallback_codec;
    resolved.speculative = spec_res.ok() ? *spec_res.value : WARP_SPECULATIVE_DISABLED;
    resolved.priority = MemoryGovernorCore::resolve_priority(spec, eff.priority);
    resolved.profile = static_cast<warp_profile_t>(feas.recommended_profile);
    if (feas.recommended_vision_mode != static_cast<uint32_t>(WARP_VISION_MODE_AUTO) &&
        feas.recommended_vision_mode <= static_cast<uint32_t>(WARP_VISION_MODE_DISABLED)) {
        resolved.vision_mode = static_cast<warp_vision_mode_t>(feas.recommended_vision_mode);
    } else if (eff.vision_mode != static_cast<uint32_t>(WARP_VISION_MODE_AUTO) &&
               eff.vision_mode <= static_cast<uint32_t>(WARP_VISION_MODE_DISABLED)) {
        resolved.vision_mode = static_cast<warp_vision_mode_t>(eff.vision_mode);
    } else {
        resolved.vision_mode = WARP_VISION_MODE_DISABLED;
    }
    if (feas.recommended_audio_mode != static_cast<uint32_t>(WARP_AUDIO_MODE_AUTO) &&
        feas.recommended_audio_mode <= static_cast<uint32_t>(WARP_AUDIO_MODE_DISABLED)) {
        resolved.audio_mode = static_cast<warp_audio_mode_t>(feas.recommended_audio_mode);
    } else if (eff.audio_mode != static_cast<uint32_t>(WARP_AUDIO_MODE_AUTO) &&
               eff.audio_mode <= static_cast<uint32_t>(WARP_AUDIO_MODE_DISABLED)) {
        resolved.audio_mode = static_cast<warp_audio_mode_t>(eff.audio_mode);
    } else {
        resolved.audio_mode = WARP_AUDIO_MODE_DISABLED;
    }
    if (feas.recommended_ple_placement <= static_cast<uint32_t>(WARP_PLE_PLACEMENT_HOST_RAM)) {
        resolved.ple_placement = static_cast<warp_ple_placement_t>(feas.recommended_ple_placement);
    } else {
        resolved.ple_placement = WARP_PLE_PLACEMENT_AUTO;
    }
    resolved.moe_vram_budget_bytes = eff.moe_vram_budget_bytes;
    resolved.prefix_cache_enabled = (eff.flags & WARP_MODEL_FLAG_DISABLE_PREFIX_CACHE) == 0U;
    resolved.cuda_graphs_enabled = (eff.flags & WARP_MODEL_FLAG_DISABLE_CUDA_GRAPHS) == 0U;
    return resolved;
}

struct EvictionDeficits {
    uint64_t vram_needed = 0ULL;
    uint64_t model_ram_req = 0ULL;
    uint64_t ram_needed = 0ULL;
    uint64_t pinned_needed = 0ULL;

    [[nodiscard]] bool any_needed() const noexcept {
        return vram_needed > 0ULL || ram_needed > 0ULL || pinned_needed > 0ULL;
    }
};

[[nodiscard]] EvictionDeficits compute_eviction_deficits(const BudgetSnapshot& budget,
                                                         const warp_feasibility_t& feas) noexcept {
    const uint64_t vram_avail_no_park = sat_sub_u64(budget.vram_budget_for_arenas_bytes,
                                                    budget.vram_occupied_by_other_models_bytes) +
                                        budget.vram_reserved_runtime_overhead_bytes;
    const uint64_t model_ram_req = feas.pinned_ram_bytes + feas.pinned_driver_ram_overhead_bytes +
                                   feas.host_mlocked_bytes + feas.host_ram_bytes;
    const uint64_t ram_avail_no_unload =
        (budget.host.ram_available_bytes > 0ULL)
            ? sat_sub_u64(budget.host.ram_available_bytes, budget.host.ram_used_by_models_bytes)
            : std::numeric_limits<uint64_t>::max();
    const uint64_t model_pinned_req = feas.pinned_ram_bytes + feas.pinned_driver_ram_overhead_bytes;
    const uint64_t pinned_avail_no_unload =
        (budget.host.pinned_budget_bytes > 0ULL)
            ? sat_sub_u64(budget.host.pinned_budget_bytes, budget.host.pinned_used_bytes)
            : std::numeric_limits<uint64_t>::max();
    return EvictionDeficits{
        .vram_needed = sat_sub_u64(feas.vram_total_required_bytes, vram_avail_no_park),
        .model_ram_req = model_ram_req,
        .ram_needed = sat_sub_u64(model_ram_req, ram_avail_no_unload),
        .pinned_needed = sat_sub_u64(model_pinned_req, pinned_avail_no_unload),
    };
}

void apply_eviction_plan_outcome(LoadPlanOutcome& outcome, const EvictionDeficits& deficits,
                                 uint32_t eval_ctx) noexcept {
    outcome.feasibility.models_to_park_count =
        static_cast<uint32_t>(outcome.parking_plan.victims_to_park.size());
    if (!outcome.parking_plan.sufficient) {
        const uint64_t vram_def =
            sat_sub_u64(deficits.vram_needed, outcome.parking_plan.vram_freed_bytes);
        const uint64_t ram_def = sat_sub_u64(outcome.parking_plan.total_ram_needed_bytes,
                                             outcome.parking_plan.ram_freed_bytes);
        const uint64_t pinned_def =
            sat_sub_u64(deficits.pinned_needed, outcome.parking_plan.pinned_freed_bytes);

        if (outcome.feasibility.feasible != 0U) {
            outcome.feasibility.feasible = 0U;
            outcome.feasibility.infeasible_reason =
                static_cast<uint32_t>(classify_budget_deficit(vram_def, pinned_def));
        }
        outcome.feasibility.vram_deficit_bytes = vram_def;
        outcome.feasibility.ram_deficit_bytes = std::max(ram_def, pinned_def);
        return;
    }

    if (outcome.feasibility.feasible == 0U && !outcome.parking_plan.victims_to_unload.empty()) {
        // Eviction planning confirmed VRAM, host RAM (including parking cost), and host
        // pinned budget are all satisfied after unloading selected victims.
        outcome.feasibility.feasible = 1U;
        outcome.feasibility.infeasible_reason = static_cast<uint32_t>(WARP_INFEASIBLE_NONE);
        outcome.feasibility.vram_deficit_bytes = 0ULL;
        outcome.feasibility.ram_deficit_bytes = 0ULL;
        outcome.feasibility.recommended_residency =
            static_cast<uint32_t>(outcome.resolved.target_residency);
        outcome.feasibility.recommended_context_tokens = eval_ctx;
        outcome.feasibility.recommended_max_batch = outcome.resolved.max_batch;
        if (outcome.feasibility.recommended_vision_mode ==
            static_cast<uint32_t>(WARP_VISION_MODE_AUTO)) {
            outcome.feasibility.recommended_vision_mode =
                static_cast<uint32_t>(outcome.resolved.vision_mode);
        }
        if (outcome.feasibility.recommended_audio_mode ==
            static_cast<uint32_t>(WARP_AUDIO_MODE_AUTO)) {
            outcome.feasibility.recommended_audio_mode =
                static_cast<uint32_t>(outcome.resolved.audio_mode);
        }
        outcome.feasibility.max_achievable_context_tokens =
            std::max(outcome.feasibility.max_achievable_context_tokens, eval_ctx);
    }
}

void finalize_load_plan_status(LoadPlanOutcome& outcome, const Result<warp_kv_codec_t>& codec_res,
                               const Result<warp_speculative_mode_t>& spec_res) {
    outcome.status = (outcome.feasibility.feasible != 0U)
                         ? WARP_OK
                         : infeasible_reason_to_status(outcome.feasibility.infeasible_reason);
    if (outcome.ok()) {
        return;
    }
    if (!codec_res.ok()) {
        outcome.error = codec_res.error;
    } else if (!spec_res.ok()) {
        outcome.error = spec_res.error;
    } else if (outcome.feasibility.infeasible_reason ==
               static_cast<uint32_t>(WARP_INFEASIBLE_UNSUPPORTED_VISION_MODE)) {
        outcome.error = "requested vision_mode is unsupported by this model";
    } else if (outcome.feasibility.infeasible_reason ==
               static_cast<uint32_t>(WARP_INFEASIBLE_UNSUPPORTED_AUDIO_MODE)) {
        outcome.error = "requested audio_mode is unsupported by this model";
    } else if (outcome.feasibility.infeasible_reason ==
               static_cast<uint32_t>(WARP_INFEASIBLE_UNSUPPORTED_PLE_PLACEMENT)) {
        outcome.error = "requested ple_placement is unsupported by this model";
    } else {
        outcome.error = "model configuration failed feasibility check";
    }
}

struct LedgerTotals {
    uint64_t vram_weights = 0ULL;
    uint64_t vram_moe_budget = 0ULL;
    uint64_t vram_moe_mapped = 0ULL;
    uint64_t vram_kv_budget = 0ULL;
    uint64_t vram_kv_mapped = 0ULL;
    uint64_t vram_gdn = 0ULL;
    uint64_t vram_vision = 0ULL;
    uint64_t vram_audio = 0ULL;
    uint64_t vram_graphs = 0ULL;
    uint64_t persistent_used = 0ULL;
    uint64_t pinned_ram = 0ULL;
    uint64_t host_parked = 0ULL;
    uint64_t host_mlocked = 0ULL;
    uint64_t host_ram = 0ULL;
};

struct LiveAccountingOverrides {
    std::optional<uint64_t> pinned_ram;
    std::optional<uint64_t> graphs_reserved;
    std::optional<uint64_t> host_parked;
    std::optional<uint64_t> host_mlocked;
};

[[nodiscard]] VramAccountingSnapshot
build_vram_accounting_snapshot(const BudgetSnapshot& base, const LedgerTotals& ledger,
                               uint64_t vram_kv_mapped, uint64_t vram_moe_mapped,
                               const LiveAccountingOverrides& live) noexcept {
    const uint64_t pinned_ram = live.pinned_ram.value_or(ledger.pinned_ram);
    const uint64_t graphs_reserved = live.graphs_reserved.value_or(ledger.vram_graphs);
    const uint64_t host_parked = live.host_parked.value_or(ledger.host_parked);
    const uint64_t host_mlocked = live.host_mlocked.value_or(ledger.host_mlocked);

    const uint64_t vram_mmu = pinned_mmu_vram_overhead_bytes(pinned_ram);
    const uint64_t driver_ram = pinned_driver_ram_overhead_bytes(pinned_ram);

    const uint64_t moe_committed = std::max(ledger.vram_moe_budget, vram_moe_mapped);
    const uint64_t arena_committed = ledger.vram_weights + moe_committed + ledger.vram_kv_budget +
                                     ledger.vram_gdn + ledger.vram_vision + ledger.vram_audio +
                                     vram_mmu;
    const uint64_t total_committed = base.vram_reserved_runtime_overhead_bytes + arena_committed;
    const uint64_t headroom = (base.vram_usable_bytes > 0ULL)
                                  ? sat_sub_u64(base.vram_usable_bytes, total_committed)
                                  : sat_sub_u64(base.vram_budget_for_arenas_bytes, arena_committed);

    const uint64_t arena_vmm_budget = sat_sub_u64(base.vram_budget_for_arenas_bytes, vram_mmu);
    const uint64_t recommended_pages =
        (base.va_scratch_bytes / kVmmPageBytes) +
        (align_down_u64(arena_vmm_budget, kVmmPageBytes) / kVmmPageBytes);

    return VramAccountingSnapshot{
        .vram_usable_bytes = base.vram_usable_bytes,
        .vram_reserved_runtime_overhead_bytes = base.vram_reserved_runtime_overhead_bytes,
        .vram_allocated_runtime_overhead_bytes = base.vram_allocated_runtime_overhead_bytes,
        .vram_budget_for_arenas_bytes = base.vram_budget_for_arenas_bytes,
        .vram_weights_bytes = ledger.vram_weights,
        .moe =
            MoeAccountingSnapshot{
                .vram_bytes = vram_moe_mapped,
                .vram_budget_bytes = ledger.vram_moe_budget,
            },
        .kv =
            KvAccountingSnapshot{
                .vram_budget_bytes = ledger.vram_kv_budget,
                .vram_mapped_bytes = vram_kv_mapped,
            },
        .vram_gdn_bytes = ledger.vram_gdn,
        .vram_vision_bytes = ledger.vram_vision,
        .vram_audio_bytes = ledger.vram_audio,
        .vram_graphs_reserved_bytes = graphs_reserved,
        .vram_mmu_overhead_bytes = vram_mmu,
        .vram_total_committed_bytes = total_committed,
        .vram_free_headroom_bytes = headroom,
        .persistent_scratch =
            ScratchAccountingSnapshot{
                .used_bytes = ledger.persistent_used,
                .capacity_bytes = base.persistent_scratch_capacity_bytes,
            },
        .host =
            HostAccountingSnapshot{
                .pinned_ram_bytes = pinned_ram,
                .pinned_driver_ram_overhead_bytes = driver_ram,
                .parked_bytes = host_parked,
                .mlocked_bytes = host_mlocked,
                .ram_bytes = ledger.host_ram,
            },
        .recommended_reservoir_max_pages = recommended_pages,
    };
}

} // namespace

struct MemoryGovernorOps {
    [[nodiscard]] static BudgetSnapshot
    current_budget_locked(const MemoryGovernorCore& gov, std::string_view exclude_model_id,
                          const BudgetSnapshot* base_budget_override = nullptr) {
        BudgetSnapshot snap =
            (base_budget_override != nullptr) ? *base_budget_override : gov.base_budget_;
        snap.vram_occupied_by_other_models_bytes = 0ULL;
        snap.vram_reclaimable_by_parking_bytes = 0ULL;
        snap.host.pinned_used_bytes = 0ULL;
        snap.host.ram_used_by_models_bytes = 0ULL;
        snap.persistent_scratch_used_bytes = 0ULL;

        uint64_t mlocked_used = 0ULL;
        for (const auto& [id, rec] : gov.models_) {
            if ((!exclude_model_id.empty() && id == exclude_model_id) ||
                rec.state == ModelLifecycleState::Unloaded) {
                continue;
            }
            const uint64_t driver_ram = pinned_driver_ram_overhead_bytes(rec.host.pinned_ram_bytes);
            const uint64_t vram_mmu = pinned_mmu_vram_overhead_bytes(rec.host.pinned_ram_bytes);

            snap.host.pinned_used_bytes += rec.host.pinned_ram_bytes + driver_ram;
            snap.host.ram_used_by_models_bytes += rec.host.pinned_ram_bytes + driver_ram +
                                                  rec.host.parked_bytes + rec.host.ram_bytes +
                                                  rec.host.ple_bytes;
            mlocked_used += rec.host.mlocked_bytes;
            snap.persistent_scratch_used_bytes += rec.persistent_scratch_bytes;

            if (is_vram_resident_state(rec.state)) {
                const uint64_t arena_vram = rec.vram_weights_bytes + rec.moe.vram_budget_bytes +
                                            rec.vram_kv_budget_bytes + rec.vram_gdn_bytes +
                                            rec.vision.vram_bytes + rec.audio.vram_bytes;
                snap.vram_occupied_by_other_models_bytes += arena_vram + vram_mmu;
                if (rec.state == ModelLifecycleState::VramActive && rec.parkable &&
                    rec.in_flight_requests == 0U) {
                    snap.vram_reclaimable_by_parking_bytes += arena_vram;
                }
            } else {
                // Parked models keep 0 B weights/KV/GDN in VRAM and 0 B MMU for HostMlocked, while
                // any still-pinned embeddings retain their pinned/512 MMU table entries.
                snap.vram_occupied_by_other_models_bytes += vram_mmu;
            }
        }

        if (gov.base_budget_.host.rlimit_memlock_remaining_bytes !=
            std::numeric_limits<uint64_t>::max()) {
            snap.host.rlimit_memlock_remaining_bytes =
                sat_sub_u64(gov.base_budget_.host.rlimit_memlock_remaining_bytes, mlocked_used);
        }
        return snap;
    }

    static void add_borrowed_deficits(MemoryGovernorCore& gov,
                                      const std::vector<std::pair<std::string, size_t>>& updates) {
        if (updates.empty()) {
            return;
        }
        const std::scoped_lock lock(gov.mu_);
        for (const auto& [arena_id, pages] : updates) {
            if (const auto it = gov.arenas_.find(arena_id); it != gov.arenas_.end()) {
                it->second.borrowed_deficit_pages += pages;
            }
        }
    }

    [[nodiscard]] static ParkingPlan plan_evictions_locked(const MemoryGovernorCore& gov,
                                                           uint64_t vram_needed_bytes,
                                                           uint64_t model_ram_req_bytes,
                                                           uint64_t pinned_needed_bytes,
                                                           std::string_view exclude_model_id) {
        ParkingPlan plan{};
        std::vector<VictimCandidate> active_victims;
        std::vector<VictimCandidate> parked_victims;
        active_victims.reserve(gov.models_.size());
        parked_victims.reserve(gov.models_.size());

        uint64_t current_host_ram_used = 0ULL;
        for (const auto& [id, rec] : gov.models_) {
            if ((!exclude_model_id.empty() && id == exclude_model_id) ||
                rec.state == ModelLifecycleState::Unloaded) {
                continue;
            }
            const uint64_t driver_ram = pinned_driver_ram_overhead_bytes(rec.host.pinned_ram_bytes);
            const uint64_t vram_mmu = pinned_mmu_vram_overhead_bytes(rec.host.pinned_ram_bytes);
            const uint64_t pinned_total = rec.host.pinned_ram_bytes + driver_ram;
            current_host_ram_used +=
                pinned_total + rec.host.parked_bytes + rec.host.ram_bytes + rec.host.ple_bytes;

            if (rec.in_flight_requests != 0U) {
                continue;
            }
            if (rec.state == ModelLifecycleState::VramActive) {
                // HYBRID_ELASTIC MoE experts are already host-backed in CudaPinned; parking unmaps
                // VA_MoE with 0 B extra HostMlocked cost and parks only fixed non-MoE weights (plus
                // any VRAM-resident vision weights).
                const uint64_t park_ram_cost =
                    (rec.active_config.profile == WARP_PROFILE_HYBRID_ELASTIC)
                        ? (rec.vram_weights_bytes + rec.vision.vram_bytes + rec.audio.vram_bytes)
                        : (rec.vram_weights_bytes + rec.moe.vram_budget_bytes +
                           rec.vision.vram_bytes + rec.audio.vram_bytes);
                active_victims.push_back(VictimCandidate{
                    .model_id = id,
                    .rank = eviction_rank(rec.active_config.priority),
                    .parkable = rec.parkable,
                    .last_active_ns = rec.last_active_ns,
                    .parking_ram_cost_bytes = park_ram_cost,
                    .vram_freed_bytes = rec.vram_weights_bytes + rec.moe.vram_budget_bytes +
                                        rec.vram_kv_budget_bytes + rec.vram_gdn_bytes +
                                        rec.vision.vram_bytes + rec.audio.vram_bytes,
                    .ram_freed_bytes = pinned_total + rec.host.ram_bytes + rec.host.ple_bytes,
                    .pinned_freed_bytes = pinned_total,
                    .mmu_freed_bytes = vram_mmu,
                });
            } else if (rec.state == ModelLifecycleState::RamParked) {
                parked_victims.push_back(VictimCandidate{
                    .model_id = id,
                    .rank = eviction_rank(rec.active_config.priority),
                    .parkable = false,
                    .last_active_ns = rec.last_active_ns,
                    .ram_freed_bytes = rec.host.parked_bytes + pinned_total + rec.host.ram_bytes +
                                       rec.host.ple_bytes,
                    .pinned_freed_bytes = pinned_total,
                    .mmu_freed_bytes = vram_mmu,
                });
            }
        }

        std::ranges::sort(active_victims, victim_comes_first);
        std::ranges::sort(parked_victims, victim_comes_first);

        uint64_t parking_ram_cost =
            select_active_victims_to_park(active_victims, vram_needed_bytes, plan);
        const EvictionRamBudget ram_budget = make_eviction_ram_budget(
            gov.base_budget_.host.ram_available_bytes, current_host_ram_used, model_ram_req_bytes);
        uint64_t total_ram_needed = ram_budget.total_ram_needed(parking_ram_cost);

        select_parked_victims_to_unload(parked_victims, total_ram_needed, pinned_needed_bytes,
                                        plan);
        if (plan.pinned_freed_bytes < pinned_needed_bytes) {
            total_ram_needed = unload_active_victims_for_pinned(active_victims, pinned_needed_bytes,
                                                                ram_budget, parking_ram_cost, plan);
        }
        plan.total_ram_needed_bytes = total_ram_needed;
        plan.sufficient = (plan.vram_freed_bytes >= vram_needed_bytes) &&
                          (plan.ram_freed_bytes >= total_ram_needed) &&
                          (plan.pinned_freed_bytes >= pinned_needed_bytes);
        return plan;
    }
};

MemoryGovernorCore::MemoryGovernorCore(const BudgetSnapshot& base_budget) noexcept
    : base_budget_(base_budget) {}

void MemoryGovernorCore::set_base_budget(const BudgetSnapshot& base_budget) {
    const std::scoped_lock lock(mu_);
    base_budget_ = base_budget;
}

BudgetSnapshot MemoryGovernorCore::base_budget() const {
    const std::scoped_lock lock(mu_);
    return base_budget_;
}

BudgetSnapshot MemoryGovernorCore::current_budget(std::string_view exclude_model_id) const {
    const std::scoped_lock lock(mu_);
    return MemoryGovernorOps::current_budget_locked(*this, exclude_model_id);
}

warp_status_t MemoryGovernorCore::register_model(const RegisteredModelRecord& record) {
    if (record.model_id.empty()) {
        return WARP_ERR_INVALID_ARG;
    }
    const std::scoped_lock lock(mu_);
    const bool inserted = models_.try_emplace(record.model_id, record).second;
    return inserted ? WARP_OK : WARP_ERR_BUSY;
}

warp_status_t MemoryGovernorCore::unregister_model(std::string_view model_id) {
    if (model_id.empty()) {
        return WARP_ERR_INVALID_ARG;
    }
    const std::scoped_lock lock(mu_);
    const auto it = models_.find(model_id);
    if (it == models_.end()) {
        return WARP_ERR_NOT_FOUND;
    }
    models_.erase(it);
    return WARP_OK;
}

warp_status_t MemoryGovernorCore::update_model_state(std::string_view model_id,
                                                     ModelLifecycleState state) {
    if (model_id.empty()) {
        return WARP_ERR_INVALID_ARG;
    }
    const std::scoped_lock lock(mu_);
    const auto it = models_.find(model_id);
    if (it == models_.end()) {
        return WARP_ERR_NOT_FOUND;
    }
    it->second.state = state;
    return WARP_OK;
}

warp_status_t MemoryGovernorCore::update_model_footprint(std::string_view model_id,
                                                         const RegisteredModelRecord& updated) {
    if (model_id.empty()) {
        return WARP_ERR_INVALID_ARG;
    }
    const std::scoped_lock lock(mu_);
    const auto it = models_.find(model_id);
    if (it == models_.end()) {
        return WARP_ERR_NOT_FOUND;
    }
    const uint64_t prev_last_active = it->second.last_active_ns;
    it->second = updated;
    it->second.model_id = it->first;
    if (it->second.last_active_ns == 0ULL) {
        it->second.last_active_ns = prev_last_active;
    }
    return WARP_OK;
}

warp_status_t MemoryGovernorCore::set_model_in_flight(std::string_view model_id,
                                                      uint32_t in_flight) {
    if (model_id.empty()) {
        return WARP_ERR_INVALID_ARG;
    }
    const std::scoped_lock lock(mu_);
    const auto it = models_.find(model_id);
    if (it == models_.end()) {
        return WARP_ERR_NOT_FOUND;
    }
    it->second.in_flight_requests = in_flight;
    return WARP_OK;
}

warp_status_t MemoryGovernorCore::touch_last_active(std::string_view model_id, uint64_t now_ns) {
    if (model_id.empty()) {
        return WARP_ERR_INVALID_ARG;
    }
    const std::scoped_lock lock(mu_);
    const auto it = models_.find(model_id);
    if (it == models_.end()) {
        return WARP_ERR_NOT_FOUND;
    }
    it->second.last_active_ns = now_ns;
    return WARP_OK;
}

std::optional<RegisteredModelRecord>
MemoryGovernorCore::find_model(std::string_view model_id) const {
    const std::scoped_lock lock(mu_);
    const auto it = models_.find(model_id);
    if (it == models_.end()) {
        return std::nullopt;
    }
    return it->second;
}

std::vector<RegisteredModelRecord> MemoryGovernorCore::list_models() const {
    std::vector<RegisteredModelRecord> out;
    {
        const std::scoped_lock lock(mu_);
        out.reserve(models_.size());
        for (const auto& [id, rec] : models_) {
            (void)id;
            out.push_back(rec);
        }
    }
    std::ranges::sort(out, {}, &RegisteredModelRecord::model_id);
    return out;
}

warp_status_t MemoryGovernorCore::register_arena(const GovernorArenaDescriptor& desc) {
    if (desc.arena_id.empty()) {
        return WARP_ERR_INVALID_ARG;
    }
    const std::scoped_lock lock(mu_);
    const bool inserted =
        arenas_.try_emplace(desc.arena_id, ArenaEntry{.desc = desc, .borrowed_deficit_pages = 0U})
            .second;
    return inserted ? WARP_OK : WARP_ERR_BUSY;
}

warp_status_t MemoryGovernorCore::unregister_arena(std::string_view arena_id) {
    if (arena_id.empty()) {
        return WARP_ERR_INVALID_ARG;
    }
    ArenaEntry removed{};
    {
        const std::scoped_lock lock(mu_);
        const auto it = arenas_.find(arena_id);
        if (it == arenas_.end()) {
            return WARP_ERR_NOT_FOUND;
        }
        removed = std::move(it->second);
        arenas_.erase(it);
    }
    return WARP_OK;
}

warp_status_t MemoryGovernorCore::set_arena_restore_callback(std::string_view arena_id,
                                                             BorrowRestoreFn restore_pages_fn) {
    if (arena_id.empty()) {
        return WARP_ERR_INVALID_ARG;
    }
    BorrowRestoreFn old_cb{};
    {
        const std::scoped_lock lock(mu_);
        const auto it = arenas_.find(arena_id);
        if (it == arenas_.end()) {
            return WARP_ERR_NOT_FOUND;
        }
        old_cb = std::move(it->second.desc.callbacks.restore_pages_fn);
        it->second.desc.callbacks.restore_pages_fn = std::move(restore_pages_fn);
    }
    return WARP_OK;
}

std::vector<GovernorArenaDescriptor>
MemoryGovernorCore::list_arenas(std::string_view owner_model_id) const {
    std::vector<GovernorArenaDescriptor> out;
    {
        const std::scoped_lock lock(mu_);
        out.reserve(arenas_.size());
        for (const auto& [id, entry] : arenas_) {
            (void)id;
            if (!owner_model_id.empty() && entry.desc.owner_model_id != owner_model_id) {
                continue;
            }
            out.push_back(entry.desc);
        }
    }
    std::ranges::sort(out, {}, &GovernorArenaDescriptor::arena_id);
    return out;
}

size_t MemoryGovernorCore::reclaim_unpinned_pages_for_borrow(size_t needed_pages,
                                                             std::string_view exclude_model_id) {
    if (needed_pages == 0U) {
        return 0U;
    }

    struct ReclaimCandidate {
        std::string arena_id;
        ArenaAccountingClass accounting_class = ArenaAccountingClass::VramElasticKv;
        uint8_t rank = 1U;
        uint64_t last_active_ns = 0ULL;
        GovernorArenaCallbacks callbacks{};
    };

    // Snapshot callbacks under mu_ and invoke them strictly outside mu_ to avoid lock-order
    // inversion with StreamQuiescer or arena-internal locks.
    std::vector<ReclaimCandidate> candidates;
    {
        const std::scoped_lock lock(mu_);
        candidates.reserve(arenas_.size());
        for (const auto& [id, entry] : arenas_) {
            const GovernorArenaDescriptor& desc = entry.desc;
            if (desc.accounting_class != ArenaAccountingClass::VramElasticKv &&
                desc.accounting_class != ArenaAccountingClass::VramElasticMoE) {
                continue;
            }
            if (!exclude_model_id.empty() && desc.owner_model_id == exclude_model_id) {
                continue;
            }
            if (!desc.callbacks.reclaim_pages_fn) {
                continue;
            }
            uint8_t rank = 1U;
            uint64_t last_active = 0ULL;
            if (const auto m_it = models_.find(desc.owner_model_id); m_it != models_.end()) {
                rank = eviction_rank(m_it->second.active_config.priority);
                last_active = m_it->second.last_active_ns;
            }
            candidates.push_back(ReclaimCandidate{
                .arena_id = id,
                .accounting_class = desc.accounting_class,
                .rank = rank,
                .last_active_ns = last_active,
                .callbacks = desc.callbacks,
            });
        }
    }

    std::ranges::sort(candidates,
                      [](const ReclaimCandidate& a, const ReclaimCandidate& b) noexcept {
                          return borrow_reclaim_comes_first(
                              BorrowOrderKey{
                                  .accounting_class = a.accounting_class,
                                  .rank = a.rank,
                                  .last_active_ns = a.last_active_ns,
                                  .arena_id = a.arena_id,
                              },
                              BorrowOrderKey{
                                  .accounting_class = b.accounting_class,
                                  .rank = b.rank,
                                  .last_active_ns = b.last_active_ns,
                                  .arena_id = b.arena_id,
                              });
                      });

    size_t reclaimed = 0U;
    std::vector<std::pair<std::string, size_t>> deficit_updates;
    for (const ReclaimCandidate& cand : candidates) {
        if (reclaimed >= needed_pages) {
            break;
        }
        const size_t remaining = needed_pages - reclaimed;
        if (cand.callbacks.reclaimable_pages_fn && cand.callbacks.reclaimable_pages_fn() == 0U) {
            continue;
        }
        const size_t got = cand.callbacks.reclaim_pages_fn(remaining);
        reclaimed += got;
        if (got > 0U && (cand.accounting_class == ArenaAccountingClass::VramElasticMoE ||
                         cand.callbacks.restore_pages_fn)) {
            deficit_updates.emplace_back(cand.arena_id, got);
        }
    }

    MemoryGovernorOps::add_borrowed_deficits(*this, deficit_updates);
    return reclaimed;
}

size_t MemoryGovernorCore::on_encoder_borrow_released(size_t released_pages) {
    if (released_pages == 0U) {
        return 0U;
    }

    struct RestoreCandidate {
        std::string arena_id;
        ArenaAccountingClass accounting_class = ArenaAccountingClass::VramElasticMoE;
        uint8_t rank = 1U;
        uint64_t last_active_ns = 0ULL;
    };

    struct RestoreWork {
        std::string arena_id;
        size_t claimed_pages = 0U;
        BorrowRestoreFn restore_pages_fn;
    };

    // Prioritize VramElasticMoE arenas with pending deficits, claim their budgets atomically
    // under mu_, and invoke restore callbacks strictly outside mu_.
    std::vector<RestoreWork> work;
    {
        const std::scoped_lock lock(mu_);
        std::vector<RestoreCandidate> candidates;
        candidates.reserve(arenas_.size());
        for (const auto& [id, entry] : arenas_) {
            if (entry.borrowed_deficit_pages == 0U || !entry.desc.callbacks.restore_pages_fn) {
                continue;
            }
            uint8_t rank = 1U;
            uint64_t last_active = 0ULL;
            if (const auto m_it = models_.find(entry.desc.owner_model_id); m_it != models_.end()) {
                rank = eviction_rank(m_it->second.active_config.priority);
                last_active = m_it->second.last_active_ns;
            }
            candidates.push_back(RestoreCandidate{
                .arena_id = id,
                .accounting_class = entry.desc.accounting_class,
                .rank = rank,
                .last_active_ns = last_active,
            });
        }

        std::ranges::sort(candidates,
                          [](const RestoreCandidate& a, const RestoreCandidate& b) noexcept {
                              return borrow_restore_comes_first(
                                  BorrowOrderKey{
                                      .accounting_class = a.accounting_class,
                                      .rank = a.rank,
                                      .last_active_ns = a.last_active_ns,
                                      .arena_id = a.arena_id,
                                  },
                                  BorrowOrderKey{
                                      .accounting_class = b.accounting_class,
                                      .rank = b.rank,
                                      .last_active_ns = b.last_active_ns,
                                      .arena_id = b.arena_id,
                                  });
                          });

        size_t remaining = released_pages;
        work.reserve(candidates.size());
        for (const RestoreCandidate& cand : candidates) {
            if (remaining == 0U) {
                break;
            }
            ArenaEntry& entry = arenas_.at(cand.arena_id);
            const size_t claim = std::min(remaining, entry.borrowed_deficit_pages);
            if (claim == 0U) {
                continue;
            }
            entry.borrowed_deficit_pages -= claim;
            remaining -= claim;
            work.push_back(RestoreWork{
                .arena_id = cand.arena_id,
                .claimed_pages = claim,
                .restore_pages_fn = entry.desc.callbacks.restore_pages_fn,
            });
        }
    }

    size_t total_restored = 0U;
    std::vector<std::pair<std::string, size_t>> unrestored;
    for (const RestoreWork& item : work) {
        const size_t restored =
            std::min(item.restore_pages_fn(item.claimed_pages), item.claimed_pages);
        total_restored += restored;
        if (restored < item.claimed_pages) {
            unrestored.emplace_back(item.arena_id, item.claimed_pages - restored);
        }
    }

    MemoryGovernorOps::add_borrowed_deficits(*this, unrestored);
    return total_restored;
}

size_t MemoryGovernorCore::borrowed_deficit_pages(std::string_view arena_id) const {
    const std::scoped_lock lock(mu_);
    if (!arena_id.empty()) {
        const auto it = arenas_.find(arena_id);
        return (it != arenas_.end()) ? it->second.borrowed_deficit_pages : 0U;
    }
    size_t total = 0U;
    for (const auto& [id, entry] : arenas_) {
        (void)id;
        total += entry.borrowed_deficit_pages;
    }
    return total;
}

bool MemoryGovernorCore::try_claim(uint64_t vram_bytes, uint64_t pinned_ram_bytes,
                                   uint64_t host_ram_bytes,
                                   std::string_view exclude_model_id) const {
    const std::scoped_lock lock(mu_);
    const BudgetSnapshot snap = MemoryGovernorOps::current_budget_locked(*this, exclude_model_id);

    const uint64_t vram_mmu = pinned_mmu_vram_overhead_bytes(pinned_ram_bytes);
    const uint64_t driver_ram = pinned_driver_ram_overhead_bytes(pinned_ram_bytes);

    if (uint64_t total_vram = 0ULL;
        !checked_add_u64(snap.vram_occupied_by_other_models_bytes, vram_bytes, total_vram) ||
        !checked_add_u64(total_vram, vram_mmu, total_vram) ||
        total_vram > snap.vram_budget_for_arenas_bytes) {
        return false;
    }

    if (snap.host.pinned_budget_bytes > 0ULL) {
        if (uint64_t total_pinned = 0ULL;
            !checked_add_u64(snap.host.pinned_used_bytes, pinned_ram_bytes, total_pinned) ||
            !checked_add_u64(total_pinned, driver_ram, total_pinned) ||
            total_pinned > snap.host.pinned_budget_bytes) {
            return false;
        }
    }

    if (snap.host.ram_available_bytes > 0ULL) {
        if (uint64_t total_ram = 0ULL;
            !checked_add_u64(snap.host.ram_used_by_models_bytes, pinned_ram_bytes, total_ram) ||
            !checked_add_u64(total_ram, driver_ram, total_ram) ||
            !checked_add_u64(total_ram, host_ram_bytes, total_ram) ||
            total_ram > snap.host.ram_available_bytes) {
            return false;
        }
    }

    return true;
}

std::optional<std::string> MemoryGovernorCore::pick_victim(std::string_view exclude_model_id,
                                                           bool from_ram_parked) const {
    const std::scoped_lock lock(mu_);
    std::optional<VictimCandidate> best;
    for (const auto& [id, rec] : models_) {
        if ((!exclude_model_id.empty() && id == exclude_model_id) || rec.in_flight_requests != 0U) {
            continue;
        }
        if (!from_ram_parked) {
            if (rec.state != ModelLifecycleState::VramActive || !rec.parkable) {
                continue;
            }
        } else {
            if (rec.state != ModelLifecycleState::RamParked) {
                continue;
            }
        }
        const VictimCandidate cand{
            .model_id = id,
            .rank = eviction_rank(rec.active_config.priority),
            .last_active_ns = rec.last_active_ns,
        };
        if (!best.has_value() || victim_comes_first(cand, *best)) {
            best = cand;
        }
    }
    if (!best.has_value()) {
        return std::nullopt;
    }
    return best->model_id;
}

ParkingPlan MemoryGovernorCore::plan_evictions(uint64_t vram_needed_bytes,
                                               uint64_t model_ram_req_bytes,
                                               std::string_view exclude_model_id,
                                               uint64_t pinned_needed_bytes) const {
    const std::scoped_lock lock(mu_);
    return MemoryGovernorOps::plan_evictions_locked(*this, vram_needed_bytes, model_ram_req_bytes,
                                                    pinned_needed_bytes, exclude_model_id);
}

LoadPlanOutcome
MemoryGovernorCore::plan_load_or_reconfig(const ModelFootprintSpec& spec,
                                          const warp_model_config_t& req_cfg,
                                          const BudgetSnapshot* base_budget_override) const {
    LoadPlanOutcome outcome{};
    const std::scoped_lock lock(mu_);

    const std::string_view model_id =
        (req_cfg.model_id != nullptr) ? std::string_view(req_cfg.model_id) : std::string_view{};
    const RegisteredModelRecord* existing = nullptr;
    if (!model_id.empty()) {
        if (const auto it = models_.find(model_id);
            it != models_.end() && it->second.state != ModelLifecycleState::Unloaded) {
            existing = &it->second;
        }
    }
    outcome.is_reconfigure = (existing != nullptr);

    if (req_cfg.target_residency > static_cast<uint32_t>(WARP_TARGET_RESIDENCY_UNLOADED) ||
        req_cfg.priority > static_cast<uint32_t>(WARP_MODEL_PRIORITY_P2) ||
        req_cfg.vision_mode > static_cast<uint32_t>(WARP_VISION_MODE_DISABLED) ||
        req_cfg.audio_mode > static_cast<uint32_t>(WARP_AUDIO_MODE_DISABLED) ||
        req_cfg.ple_placement > static_cast<uint32_t>(WARP_PLE_PLACEMENT_HOST_RAM) ||
        req_cfg.reserved_ple != 0U) {
        outcome.status = WARP_ERR_INVALID_ARG;
        outcome.error =
            "invalid target_residency, priority, vision_mode, audio_mode, or ple_placement value";
        return outcome;
    }

    // Reject toggling tied-BF16 lm_head placement on an already-loaded model.
    if (existing != nullptr &&
        ((req_cfg.flags & WARP_MODEL_FLAG_FORCE_TIED_BF16_LM_HEAD) !=
         (existing->active_config.flags & WARP_MODEL_FLAG_FORCE_TIED_BF16_LM_HEAD))) {
        outcome.status = WARP_ERR_INVALID_ARG;
        outcome.error =
            "cannot toggle WARP_MODEL_FLAG_FORCE_TIED_BF16_LM_HEAD during in-place reconfiguration";
        outcome.feasibility.feasible = 0U;
        return outcome;
    }

    const warp_model_config_t eff =
        (existing != nullptr) ? merge_reconfig_defaults(req_cfg, *existing) : req_cfg;
    const std::string_view exclude_id = (existing != nullptr) ? model_id : std::string_view{};
    const BudgetSnapshot budget =
        MemoryGovernorOps::current_budget_locked(*this, exclude_id, base_budget_override);

    outcome.feasibility = evaluate_feasibility(spec, budget, &eff, &outcome.planned_swa_kv_pages,
                                               &outcome.planned_global_kv_pages);
    outcome.planned_moe_pages = outcome.feasibility.vram_moe_budget_bytes / kVmmPageBytes;
    outcome.planned_vram_vision_bytes = outcome.feasibility.vram_vision_bytes;
    outcome.planned_pinned_vision_bytes = outcome.feasibility.pinned_vision_bytes;
    outcome.planned_vram_audio_bytes = outcome.feasibility.vram_audio_bytes;
    outcome.planned_pinned_audio_bytes = outcome.feasibility.pinned_audio_bytes;
    outcome.planned_host_ple_bytes = outcome.feasibility.host_ple_bytes;

    const auto codec_res = validate_kv_codec(spec, eff.kv_codec);
    const auto spec_res = validate_speculative(spec, eff.speculative);
    outcome.resolved =
        build_resolved_model_config(spec, eff, outcome.feasibility, codec_res, spec_res);

    const uint32_t native_ctx =
        value_or_default(spec.native_context_tokens, kDefaultMaxContextTokens);
    const uint32_t eval_ctx = std::min(outcome.resolved.max_context_tokens, native_ctx);
    if (outcome.resolved.target_residency == WARP_RESIDENCY_VRAM_ACTIVE ||
        outcome.resolved.target_residency == WARP_RESIDENCY_RAM_PARKED) {
        outcome.planned_persistent_scratch_bytes = estimate_persistent_scratch_bytes(
            spec, outcome.resolved.max_batch, eval_ctx, outcome.resolved.max_chunk_tokens,
            outcome.resolved.eval_lm_head_micro_batch, outcome.resolved.kv_codec);
        outcome.planned_pinned_staging_bytes = estimate_pinned_staging_bytes(
            spec, outcome.resolved.max_batch, eval_ctx, outcome.resolved.max_chunk_tokens,
            outcome.resolved.kv_codec);
    }

    // Plan concrete VRAM parking and RAM_PARKED/VRAM_ACTIVE -> UNLOADED evictions against the live
    // ledger. Skip eviction planning for unrecoverable hard policy failures and explicit
    // sub-minimum MoE VRAM caps (unrecoverable by evicting other models).
    if (!is_hard_policy_failure(outcome.feasibility.infeasible_reason)) {
        const EvictionDeficits deficits = compute_eviction_deficits(budget, outcome.feasibility);
        const bool sub_min_explicit_moe_cap =
            spec.is_moe() && outcome.resolved.target_residency == WARP_RESIDENCY_VRAM_ACTIVE &&
            eff.moe_vram_budget_bytes > 0ULL &&
            align_down_u64(std::min(eff.moe_vram_budget_bytes, spec.moe.vram_experts_bytes),
                           kVmmPageBytes) <
                std::min((spec.moe.blob_stride_bytes > 0ULL)
                             ? align_up_u64(spec.moe.blob_stride_bytes, kVmmPageBytes)
                             : kVmmPageBytes,
                         spec.moe.vram_experts_bytes);
        const bool unrecoverable_vram_cap =
            sub_min_explicit_moe_cap ||
            (outcome.feasibility.infeasible_reason ==
                 static_cast<uint32_t>(WARP_INFEASIBLE_VRAM_BUDGET) &&
             deficits.vram_needed == 0ULL && outcome.feasibility.vram_deficit_bytes > 0ULL);
        if (!unrecoverable_vram_cap) {
            if (deficits.any_needed()) {
                outcome.parking_plan = MemoryGovernorOps::plan_evictions_locked(
                    *this, deficits.vram_needed, deficits.model_ram_req, deficits.pinned_needed,
                    exclude_id);
                apply_eviction_plan_outcome(outcome, deficits, eval_ctx);
            } else {
                outcome.parking_plan.sufficient = true;
                outcome.feasibility.models_to_park_count = 0U;
            }
        }
    }

    finalize_load_plan_status(outcome, codec_res, spec_res);
    return outcome;
}

VramAccountingSnapshot MemoryGovernorCore::reconcile_vram_accounting(
    std::optional<uint64_t> live_pinned_ram_bytes,
    std::optional<uint64_t> live_graphs_reserved_bytes,
    std::optional<uint64_t> live_host_parked_bytes,
    std::optional<uint64_t> live_host_mlocked_bytes) const {
    BudgetSnapshot base{};
    LedgerTotals ledger{};

    struct MappedQuery {
        ArenaAccountingClass accounting_class = ArenaAccountingClass::VramElasticKv;
        uint64_t page_bytes = kVmmPageBytes;
        std::function<size_t()> mapped_pages_fn;
    };
    std::vector<MappedQuery> queries;

    {
        const std::scoped_lock lock(mu_);
        base = base_budget_;
        for (const auto& [id, rec] : models_) {
            (void)id;
            if (rec.state == ModelLifecycleState::Unloaded) {
                continue;
            }
            if (is_vram_resident_state(rec.state)) {
                ledger.vram_weights += rec.vram_weights_bytes;
                ledger.vram_moe_budget += rec.moe.vram_budget_bytes;
                ledger.vram_moe_mapped += rec.moe.vram_mapped_bytes;
                ledger.vram_kv_budget += rec.vram_kv_budget_bytes;
                ledger.vram_kv_mapped += rec.vram_kv_mapped_bytes;
                ledger.vram_gdn += rec.vram_gdn_bytes;
                ledger.vram_vision += rec.vision.vram_bytes;
                ledger.vram_audio += rec.audio.vram_bytes;
                ledger.vram_graphs += rec.vram_graphs_bytes;
            }
            ledger.persistent_used += rec.persistent_scratch_bytes;
            ledger.pinned_ram += rec.host.pinned_ram_bytes;
            ledger.host_parked += rec.host.parked_bytes;
            ledger.host_mlocked += rec.host.mlocked_bytes;
            ledger.host_ram += rec.host.ram_bytes + rec.host.ple_bytes;
        }
        queries.reserve(arenas_.size());
        for (const auto& [id, entry] : arenas_) {
            (void)id;
            const GovernorArenaDescriptor& desc = entry.desc;
            if ((desc.accounting_class == ArenaAccountingClass::VramElasticKv ||
                 desc.accounting_class == ArenaAccountingClass::VramElasticMoE) &&
                desc.callbacks.mapped_pages_fn) {
                queries.push_back(MappedQuery{
                    .accounting_class = desc.accounting_class,
                    .page_bytes = (desc.page_bytes > 0ULL) ? desc.page_bytes : kVmmPageBytes,
                    .mapped_pages_fn = desc.callbacks.mapped_pages_fn,
                });
            }
        }
    }

    // Invoke snapshotted arena callbacks strictly outside mu_.
    bool has_kv_arena = false;
    bool has_moe_arena = false;
    uint64_t live_kv_mapped = 0ULL;
    uint64_t live_moe_mapped = 0ULL;
    for (const MappedQuery& q : queries) {
        const uint64_t bytes = static_cast<uint64_t>(q.mapped_pages_fn()) * q.page_bytes;
        if (q.accounting_class == ArenaAccountingClass::VramElasticMoE) {
            has_moe_arena = true;
            live_moe_mapped += bytes;
        } else {
            has_kv_arena = true;
            live_kv_mapped += bytes;
        }
    }
    const uint64_t vram_kv_mapped = has_kv_arena ? live_kv_mapped : ledger.vram_kv_mapped;
    const uint64_t vram_moe_mapped = has_moe_arena ? live_moe_mapped : ledger.vram_moe_mapped;

    return build_vram_accounting_snapshot(base, ledger, vram_kv_mapped, vram_moe_mapped,
                                          LiveAccountingOverrides{
                                              .pinned_ram = live_pinned_ram_bytes,
                                              .graphs_reserved = live_graphs_reserved_bytes,
                                              .host_parked = live_host_parked_bytes,
                                              .host_mlocked = live_host_mlocked_bytes,
                                          });
}

} // namespace warp::core
