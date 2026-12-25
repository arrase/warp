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
    uint64_t vram_weights_bytes = 0ULL;
    uint64_t vram_freed_bytes = 0ULL;
    uint64_t ram_freed_bytes = 0ULL;
    uint64_t pinned_freed_bytes = 0ULL;
    uint64_t mmu_freed_bytes = 0ULL;
};

[[nodiscard]] bool victim_comes_first(const VictimCandidate& a, const VictimCandidate& b) noexcept {
    if (a.rank != b.rank) {
        return a.rank < b.rank;
    }
    if (a.last_active_ns != b.last_active_ns) {
        return a.last_active_ns < b.last_active_ns;
    }
    return a.model_id < b.model_id;
}

} // namespace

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
    return current_budget_locked(exclude_model_id);
}

BudgetSnapshot MemoryGovernorCore::current_budget_locked(std::string_view exclude_model_id) const {
    BudgetSnapshot snap = base_budget_;
    snap.vram_occupied_by_other_models_bytes = 0ULL;
    snap.vram_reclaimable_by_parking_bytes = 0ULL;
    snap.host_pinned_used_bytes = 0ULL;
    snap.host_ram_used_by_models_bytes = 0ULL;
    snap.persistent_scratch_used_bytes = 0ULL;

    uint64_t mlocked_used = 0ULL;
    for (const auto& [id, rec] : models_) {
        if ((!exclude_model_id.empty() && id == exclude_model_id) ||
            rec.state == ModelLifecycleState::Unloaded) {
            continue;
        }
        const uint64_t driver_ram = pinned_driver_ram_overhead_bytes(rec.pinned_ram_bytes);
        const uint64_t vram_mmu = pinned_mmu_vram_overhead_bytes(rec.pinned_ram_bytes);

        snap.host_pinned_used_bytes += rec.pinned_ram_bytes + driver_ram;
        snap.host_ram_used_by_models_bytes +=
            rec.pinned_ram_bytes + driver_ram + rec.host_parked_bytes + rec.host_ram_bytes;
        mlocked_used += rec.host_mlocked_bytes;
        snap.persistent_scratch_used_bytes += rec.persistent_scratch_bytes;

        if (is_vram_resident_state(rec.state)) {
            const uint64_t arena_vram =
                rec.vram_weights_bytes + rec.vram_kv_budget_bytes + rec.vram_gdn_bytes;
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

    if (base_budget_.rlimit_memlock_remaining_bytes != std::numeric_limits<uint64_t>::max()) {
        snap.rlimit_memlock_remaining_bytes =
            sat_sub_u64(base_budget_.rlimit_memlock_remaining_bytes, mlocked_used);
    }
    return snap;
}

warp_status_t MemoryGovernorCore::register_model(const RegisteredModelRecord& record) {
    if (record.model_id.empty()) {
        return WARP_ERR_INVALID_ARG;
    }
    const std::scoped_lock lock(mu_);
    const auto [it, inserted] = models_.try_emplace(record.model_id, record);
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
    const auto [it, inserted] = arenas_.try_emplace(desc.arena_id, desc);
    return inserted ? WARP_OK : WARP_ERR_BUSY;
}

warp_status_t MemoryGovernorCore::unregister_arena(std::string_view arena_id) {
    if (arena_id.empty()) {
        return WARP_ERR_INVALID_ARG;
    }
    const std::scoped_lock lock(mu_);
    const auto it = arenas_.find(arena_id);
    if (it == arenas_.end()) {
        return WARP_ERR_NOT_FOUND;
    }
    arenas_.erase(it);
    return WARP_OK;
}

std::vector<GovernorArenaDescriptor>
MemoryGovernorCore::list_arenas(std::string_view owner_model_id) const {
    std::vector<GovernorArenaDescriptor> out;
    {
        const std::scoped_lock lock(mu_);
        out.reserve(arenas_.size());
        for (const auto& [id, desc] : arenas_) {
            (void)id;
            if (!owner_model_id.empty() && desc.owner_model_id != owner_model_id) {
                continue;
            }
            out.push_back(desc);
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
        for (const auto& [id, desc] : arenas_) {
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
                .rank = rank,
                .last_active_ns = last_active,
                .callbacks = desc.callbacks,
            });
        }
    }

    std::ranges::sort(candidates,
                      [](const ReclaimCandidate& a, const ReclaimCandidate& b) noexcept {
                          if (a.rank != b.rank) {
                              return a.rank < b.rank;
                          }
                          if (a.last_active_ns != b.last_active_ns) {
                              return a.last_active_ns < b.last_active_ns;
                          }
                          return a.arena_id < b.arena_id;
                      });

    size_t reclaimed = 0U;
    for (const ReclaimCandidate& cand : candidates) {
        if (reclaimed >= needed_pages) {
            break;
        }
        const size_t remaining = needed_pages - reclaimed;
        if (cand.callbacks.reclaimable_pages_fn && cand.callbacks.reclaimable_pages_fn() == 0U) {
            continue;
        }
        reclaimed += cand.callbacks.reclaim_pages_fn(remaining);
    }
    return reclaimed;
}

bool MemoryGovernorCore::try_claim(uint64_t vram_bytes, uint64_t pinned_ram_bytes,
                                   uint64_t host_ram_bytes,
                                   std::string_view exclude_model_id) const {
    const std::scoped_lock lock(mu_);
    const BudgetSnapshot snap = current_budget_locked(exclude_model_id);

    const uint64_t vram_mmu = pinned_mmu_vram_overhead_bytes(pinned_ram_bytes);
    const uint64_t driver_ram = pinned_driver_ram_overhead_bytes(pinned_ram_bytes);

    uint64_t total_vram = 0ULL;
    if (!checked_add_u64(snap.vram_occupied_by_other_models_bytes, vram_bytes, total_vram) ||
        !checked_add_u64(total_vram, vram_mmu, total_vram) ||
        total_vram > snap.vram_budget_for_arenas_bytes) {
        return false;
    }

    if (snap.host_pinned_budget_bytes > 0ULL) {
        uint64_t total_pinned = 0ULL;
        if (!checked_add_u64(snap.host_pinned_used_bytes, pinned_ram_bytes, total_pinned) ||
            !checked_add_u64(total_pinned, driver_ram, total_pinned) ||
            total_pinned > snap.host_pinned_budget_bytes) {
            return false;
        }
    }

    if (snap.host_ram_available_bytes > 0ULL) {
        uint64_t total_ram = 0ULL;
        if (!checked_add_u64(snap.host_ram_used_by_models_bytes, pinned_ram_bytes, total_ram) ||
            !checked_add_u64(total_ram, driver_ram, total_ram) ||
            !checked_add_u64(total_ram, host_ram_bytes, total_ram) ||
            total_ram > snap.host_ram_available_bytes) {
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
    return plan_evictions_locked(vram_needed_bytes, model_ram_req_bytes, pinned_needed_bytes,
                                 exclude_model_id);
}

ParkingPlan MemoryGovernorCore::plan_evictions_locked(uint64_t vram_needed_bytes,
                                                      uint64_t model_ram_req_bytes,
                                                      uint64_t pinned_needed_bytes,
                                                      std::string_view exclude_model_id) const {
    ParkingPlan plan{};
    std::vector<VictimCandidate> active_victims;
    std::vector<VictimCandidate> parked_victims;
    active_victims.reserve(models_.size());
    parked_victims.reserve(models_.size());

    uint64_t current_host_ram_used = 0ULL;
    for (const auto& [id, rec] : models_) {
        if ((!exclude_model_id.empty() && id == exclude_model_id) ||
            rec.state == ModelLifecycleState::Unloaded) {
            continue;
        }
        const uint64_t driver_ram = pinned_driver_ram_overhead_bytes(rec.pinned_ram_bytes);
        const uint64_t vram_mmu = pinned_mmu_vram_overhead_bytes(rec.pinned_ram_bytes);
        const uint64_t pinned_total = rec.pinned_ram_bytes + driver_ram;
        current_host_ram_used += pinned_total + rec.host_parked_bytes + rec.host_ram_bytes;

        if (rec.in_flight_requests != 0U) {
            continue;
        }
        if (rec.state == ModelLifecycleState::VramActive) {
            active_victims.push_back(VictimCandidate{
                .model_id = id,
                .rank = eviction_rank(rec.active_config.priority),
                .parkable = rec.parkable,
                .last_active_ns = rec.last_active_ns,
                .vram_weights_bytes = rec.vram_weights_bytes,
                .vram_freed_bytes =
                    rec.vram_weights_bytes + rec.vram_kv_budget_bytes + rec.vram_gdn_bytes,
                .ram_freed_bytes = pinned_total + rec.host_ram_bytes,
                .pinned_freed_bytes = pinned_total,
                .mmu_freed_bytes = vram_mmu,
            });
        } else if (rec.state == ModelLifecycleState::RamParked) {
            parked_victims.push_back(VictimCandidate{
                .model_id = id,
                .rank = eviction_rank(rec.active_config.priority),
                .parkable = false,
                .last_active_ns = rec.last_active_ns,
                .ram_freed_bytes = rec.host_parked_bytes + pinned_total + rec.host_ram_bytes,
                .pinned_freed_bytes = pinned_total,
                .mmu_freed_bytes = vram_mmu,
            });
        }
    }

    std::ranges::sort(active_victims, victim_comes_first);
    std::ranges::sort(parked_victims, victim_comes_first);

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
        parking_ram_cost += v.vram_weights_bytes;
    }

    // Consume host RAM headroom ONCE across both incoming model_ram_req_bytes and parking_ram_cost.
    const uint64_t ram_headroom =
        (base_budget_.host_ram_available_bytes > 0ULL)
            ? sat_sub_u64(base_budget_.host_ram_available_bytes, current_host_ram_used)
            : std::numeric_limits<uint64_t>::max();
    const uint64_t remaining_headroom = sat_sub_u64(ram_headroom, model_ram_req_bytes);
    const uint64_t direct_ram_needed = sat_sub_u64(model_ram_req_bytes, ram_headroom);
    const auto compute_total_ram_needed = [&](uint64_t park_cost) noexcept -> uint64_t {
        if (base_budget_.host_ram_available_bytes == 0ULL) {
            return 0ULL;
        }
        const uint64_t park_ram_needed = sat_sub_u64(park_cost, remaining_headroom);
        uint64_t total = 0ULL;
        if (!checked_add_u64(direct_ram_needed, park_ram_needed, total)) {
            return std::numeric_limits<uint64_t>::max();
        }
        return total;
    };
    uint64_t total_ram_needed = compute_total_ram_needed(parking_ram_cost);

    for (const VictimCandidate& v : parked_victims) {
        const bool need_ram = plan.ram_freed_bytes < total_ram_needed;
        const bool need_pinned = plan.pinned_freed_bytes < pinned_needed_bytes;
        if (!need_ram && !need_pinned) {
            break;
        }
        const bool helps_ram = need_ram && (v.ram_freed_bytes > 0ULL);
        const bool helps_pinned = need_pinned && (v.pinned_freed_bytes > 0ULL);
        if (!helps_ram && !helps_pinned) {
            continue;
        }
        plan.victims_to_unload.push_back(v.model_id);
        plan.ram_freed_bytes += v.ram_freed_bytes;
        plan.pinned_freed_bytes += v.pinned_freed_bytes;
        plan.vram_freed_bytes += v.mmu_freed_bytes;
    }

    // Parking does not release pinned RAM; unload idle VRAM_ACTIVE victims if pinned budget is
    // still short after checking RAM_PARKED victims.
    if (plan.pinned_freed_bytes < pinned_needed_bytes) {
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
                parking_ram_cost = sat_sub_u64(parking_ram_cost, v.vram_weights_bytes);
                total_ram_needed = compute_total_ram_needed(parking_ram_cost);
                plan.vram_freed_bytes += v.mmu_freed_bytes;
            } else {
                plan.vram_freed_bytes += v.vram_freed_bytes + v.mmu_freed_bytes;
            }
            plan.victims_to_unload.push_back(v.model_id);
            plan.ram_freed_bytes += v.ram_freed_bytes;
            plan.pinned_freed_bytes += v.pinned_freed_bytes;
        }
    }

    plan.total_ram_needed_bytes = total_ram_needed;
    plan.sufficient = (plan.vram_freed_bytes >= vram_needed_bytes) &&
                      (plan.ram_freed_bytes >= total_ram_needed) &&
                      (plan.pinned_freed_bytes >= pinned_needed_bytes);
    return plan;
}

LoadPlanOutcome
MemoryGovernorCore::plan_load_or_reconfig(const ModelFootprintSpec& spec,
                                          const warp_model_config_t& req_cfg) const {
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
        req_cfg.priority > static_cast<uint32_t>(WARP_MODEL_PRIORITY_P2)) {
        outcome.status = WARP_ERR_INVALID_ARG;
        outcome.error = "invalid target_residency or priority enum value";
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

    warp_model_config_t eff = req_cfg;
    if (existing != nullptr) {
        if (eff.max_batch == 0U) {
            eff.max_batch = existing->active_config.max_batch;
        }
        if (eff.max_context_tokens == 0U) {
            eff.max_context_tokens = existing->active_config.max_context_tokens;
        }
        if (eff.max_chunk_tokens == 0U) {
            eff.max_chunk_tokens = existing->active_config.max_chunk_tokens;
        }
        if (eff.eval_lm_head_micro_batch == 0U) {
            eff.eval_lm_head_micro_batch = existing->active_config.eval_lm_head_micro_batch;
        }
        if (eff.kv_codec == static_cast<uint32_t>(WARP_KV_CODEC_AUTO)) {
            eff.kv_codec = static_cast<uint32_t>(existing->active_config.kv_codec);
        }
        if (eff.speculative == static_cast<uint32_t>(WARP_SPECULATIVE_AUTO)) {
            eff.speculative = static_cast<uint32_t>(existing->active_config.speculative);
        }
        if (eff.priority == static_cast<uint32_t>(WARP_MODEL_PRIORITY_AUTO)) {
            eff.priority = static_cast<uint32_t>(existing->active_config.priority);
        }
        if (eff.target_residency == static_cast<uint32_t>(WARP_TARGET_RESIDENCY_AUTO)) {
            eff.target_residency =
                static_cast<uint32_t>(residency_to_target(lifecycle_to_residency(existing->state)));
        }
    }

    const std::string_view exclude_id = (existing != nullptr) ? model_id : std::string_view{};
    const BudgetSnapshot budget = current_budget_locked(exclude_id);

    uint64_t swa_pages = 0ULL;
    uint64_t global_pages = 0ULL;
    outcome.feasibility = evaluate_feasibility(spec, budget, &eff, &swa_pages, &global_pages);
    outcome.planned_swa_kv_pages = swa_pages;
    outcome.planned_global_kv_pages = global_pages;

    const uint32_t default_batch =
        spec.stateless_readout ? 1U : std::max(1U, spec.default_max_batch);
    const uint32_t native_ctx =
        (spec.native_context_tokens > 0U) ? spec.native_context_tokens : kDefaultMaxContextTokens;
    const uint32_t resolved_batch = (eff.max_batch > 0U) ? eff.max_batch : default_batch;
    const uint32_t resolved_ctx = (eff.max_context_tokens > 0U)
                                      ? eff.max_context_tokens
                                      : std::min(kDefaultMaxContextTokens, native_ctx);
    const uint32_t resolved_chunk =
        (eff.max_chunk_tokens > 0U) ? eff.max_chunk_tokens : kDefaultMaxChunkTokens;
    const uint32_t resolved_eval_mb = (eff.eval_lm_head_micro_batch > 0U)
                                          ? eff.eval_lm_head_micro_batch
                                          : kDefaultEvalLmHeadMicroBatch;

    warp_residency_t target_residency = WARP_RESIDENCY_VRAM_ACTIVE;
    if (eff.target_residency == static_cast<uint32_t>(WARP_TARGET_RESIDENCY_RAM_PARKED)) {
        target_residency = WARP_RESIDENCY_RAM_PARKED;
    } else if (eff.target_residency == static_cast<uint32_t>(WARP_TARGET_RESIDENCY_UNLOADED)) {
        target_residency = WARP_RESIDENCY_UNLOADED;
    }

    const auto codec_res = validate_kv_codec(spec, eff.kv_codec);
    const auto spec_res = validate_speculative(spec, eff.speculative);

    outcome.resolved.flags = eff.flags;
    outcome.resolved.max_batch = resolved_batch;
    outcome.resolved.max_context_tokens = resolved_ctx;
    outcome.resolved.max_chunk_tokens = resolved_chunk;
    outcome.resolved.eval_lm_head_micro_batch = resolved_eval_mb;
    outcome.resolved.target_residency = target_residency;
    const warp_kv_codec_t fallback_codec = codec_res.ok() ? *codec_res.value : WARP_KV_CODEC_BF16;
    outcome.resolved.kv_codec =
        (outcome.feasibility.recommended_kv_codec != 0U)
            ? static_cast<warp_kv_codec_t>(outcome.feasibility.recommended_kv_codec)
            : fallback_codec;
    outcome.resolved.speculative = spec_res.ok() ? *spec_res.value : WARP_SPECULATIVE_DISABLED;
    outcome.resolved.priority = resolve_priority(spec, eff.priority);
    outcome.resolved.profile = static_cast<warp_profile_t>(outcome.feasibility.recommended_profile);
    outcome.resolved.prefix_cache_enabled =
        (eff.flags & WARP_MODEL_FLAG_DISABLE_PREFIX_CACHE) == 0U;
    outcome.resolved.cuda_graphs_enabled = (eff.flags & WARP_MODEL_FLAG_DISABLE_CUDA_GRAPHS) == 0U;

    if (target_residency == WARP_RESIDENCY_VRAM_ACTIVE ||
        target_residency == WARP_RESIDENCY_RAM_PARKED) {
        const uint32_t eval_ctx = std::min(resolved_ctx, native_ctx);
        outcome.planned_persistent_scratch_bytes =
            estimate_persistent_scratch_bytes(spec, resolved_batch, eval_ctx, resolved_chunk,
                                              resolved_eval_mb, outcome.resolved.kv_codec);
        outcome.planned_pinned_staging_bytes = estimate_pinned_staging_bytes(
            spec, resolved_batch, eval_ctx, resolved_chunk, outcome.resolved.kv_codec);
    }

    // Plan concrete VRAM parking and RAM_PARKED/VRAM_ACTIVE -> UNLOADED evictions against the live
    // ledger.
    const bool hard_policy_failure =
        outcome.feasibility.infeasible_reason ==
            static_cast<uint32_t>(WARP_INFEASIBLE_UNSUPPORTED_KV_CODEC) ||
        outcome.feasibility.infeasible_reason ==
            static_cast<uint32_t>(WARP_INFEASIBLE_UNSUPPORTED_SPECULATIVE) ||
        outcome.feasibility.infeasible_reason ==
            static_cast<uint32_t>(WARP_INFEASIBLE_CONTEXT_EXCEEDS_NATIVE) ||
        outcome.feasibility.infeasible_reason ==
            static_cast<uint32_t>(WARP_INFEASIBLE_PERSISTENT_SCRATCH);

    if (!hard_policy_failure) {
        const uint64_t vram_avail_no_park =
            sat_sub_u64(budget.vram_budget_for_arenas_bytes,
                        budget.vram_occupied_by_other_models_bytes) +
            budget.vram_reserved_runtime_overhead_bytes;
        const uint64_t vram_needed =
            sat_sub_u64(outcome.feasibility.vram_total_required_bytes, vram_avail_no_park);

        const uint64_t model_ram_req = outcome.feasibility.pinned_ram_bytes +
                                       outcome.feasibility.pinned_driver_ram_overhead_bytes +
                                       outcome.feasibility.host_mlocked_bytes +
                                       outcome.feasibility.host_ram_bytes;
        const uint64_t ram_avail_no_unload =
            (budget.host_ram_available_bytes > 0ULL)
                ? sat_sub_u64(budget.host_ram_available_bytes, budget.host_ram_used_by_models_bytes)
                : std::numeric_limits<uint64_t>::max();
        const uint64_t ram_needed = sat_sub_u64(model_ram_req, ram_avail_no_unload);

        const uint64_t model_pinned_req = outcome.feasibility.pinned_ram_bytes +
                                          outcome.feasibility.pinned_driver_ram_overhead_bytes;
        const uint64_t pinned_avail_no_unload =
            (budget.host_pinned_budget_bytes > 0ULL)
                ? sat_sub_u64(budget.host_pinned_budget_bytes, budget.host_pinned_used_bytes)
                : std::numeric_limits<uint64_t>::max();
        const uint64_t pinned_needed = sat_sub_u64(model_pinned_req, pinned_avail_no_unload);

        if (vram_needed > 0ULL || ram_needed > 0ULL || pinned_needed > 0ULL) {
            outcome.parking_plan =
                plan_evictions_locked(vram_needed, model_ram_req, pinned_needed, exclude_id);
            outcome.feasibility.models_to_park_count =
                static_cast<uint32_t>(outcome.parking_plan.victims_to_park.size());

            if (!outcome.parking_plan.sufficient) {
                const uint64_t vram_def =
                    sat_sub_u64(vram_needed, outcome.parking_plan.vram_freed_bytes);
                const uint64_t ram_def = sat_sub_u64(outcome.parking_plan.total_ram_needed_bytes,
                                                     outcome.parking_plan.ram_freed_bytes);
                const uint64_t pinned_def =
                    sat_sub_u64(pinned_needed, outcome.parking_plan.pinned_freed_bytes);

                if (outcome.feasibility.feasible != 0U) {
                    outcome.feasibility.feasible = 0U;
                    if (vram_def > 0ULL) {
                        outcome.feasibility.infeasible_reason =
                            static_cast<uint32_t>(WARP_INFEASIBLE_VRAM_BUDGET);
                    } else if (pinned_def > 0ULL) {
                        outcome.feasibility.infeasible_reason =
                            static_cast<uint32_t>(WARP_INFEASIBLE_HOST_PINNED_BUDGET);
                    } else {
                        outcome.feasibility.infeasible_reason =
                            static_cast<uint32_t>(WARP_INFEASIBLE_HOST_RAM_BUDGET);
                    }
                }
                outcome.feasibility.vram_deficit_bytes = vram_def;
                outcome.feasibility.ram_deficit_bytes = std::max(ram_def, pinned_def);
            } else if (outcome.feasibility.feasible == 0U &&
                       !outcome.parking_plan.victims_to_unload.empty()) {
                // Eviction planning confirmed VRAM, host RAM (including parking cost), and host
                // pinned budget are all satisfied after unloading selected victims.
                const uint32_t eval_ctx = std::min(resolved_ctx, native_ctx);
                outcome.feasibility.feasible = 1U;
                outcome.feasibility.infeasible_reason = static_cast<uint32_t>(WARP_INFEASIBLE_NONE);
                outcome.feasibility.vram_deficit_bytes = 0ULL;
                outcome.feasibility.ram_deficit_bytes = 0ULL;
                outcome.feasibility.recommended_residency = static_cast<uint32_t>(target_residency);
                outcome.feasibility.recommended_context_tokens = eval_ctx;
                outcome.feasibility.recommended_max_batch = resolved_batch;
                outcome.feasibility.max_achievable_context_tokens =
                    std::max(outcome.feasibility.max_achievable_context_tokens, eval_ctx);
            }
        } else {
            outcome.parking_plan.sufficient = true;
            outcome.feasibility.models_to_park_count = 0U;
        }
    }

    outcome.status = (outcome.feasibility.feasible != 0U)
                         ? WARP_OK
                         : infeasible_reason_to_status(outcome.feasibility.infeasible_reason);
    if (!outcome.ok()) {
        if (!codec_res.ok()) {
            outcome.error = codec_res.error;
        } else if (!spec_res.ok()) {
            outcome.error = spec_res.error;
        } else {
            outcome.error = "model configuration failed feasibility check";
        }
    }
    return outcome;
}

VramAccountingSnapshot MemoryGovernorCore::reconcile_vram_accounting(
    std::optional<uint64_t> live_pinned_ram_bytes,
    std::optional<uint64_t> live_graphs_reserved_bytes,
    std::optional<uint64_t> live_host_parked_bytes,
    std::optional<uint64_t> live_host_mlocked_bytes) const {
    BudgetSnapshot base{};
    uint64_t vram_weights = 0ULL;
    uint64_t vram_kv_budget = 0ULL;
    uint64_t vram_kv_mapped_ledger = 0ULL;
    uint64_t vram_gdn = 0ULL;
    uint64_t vram_graphs_ledger = 0ULL;
    uint64_t persistent_used = 0ULL;
    uint64_t pinned_ledger = 0ULL;
    uint64_t parked_ledger = 0ULL;
    uint64_t mlocked_ledger = 0ULL;
    uint64_t host_ram = 0ULL;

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
                vram_weights += rec.vram_weights_bytes;
                vram_kv_budget += rec.vram_kv_budget_bytes;
                vram_kv_mapped_ledger += rec.vram_kv_mapped_bytes;
                vram_gdn += rec.vram_gdn_bytes;
                vram_graphs_ledger += rec.vram_graphs_bytes;
            }
            persistent_used += rec.persistent_scratch_bytes;
            pinned_ledger += rec.pinned_ram_bytes;
            parked_ledger += rec.host_parked_bytes;
            mlocked_ledger += rec.host_mlocked_bytes;
            host_ram += rec.host_ram_bytes;
        }
        queries.reserve(arenas_.size());
        for (const auto& [id, desc] : arenas_) {
            (void)id;
            if (desc.accounting_class == ArenaAccountingClass::VramElasticKv &&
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
    uint64_t vram_kv_mapped = vram_kv_mapped_ledger;
    if (!queries.empty()) {
        uint64_t live_kv_mapped = 0ULL;
        for (const MappedQuery& q : queries) {
            live_kv_mapped += static_cast<uint64_t>(q.mapped_pages_fn()) * q.page_bytes;
        }
        vram_kv_mapped = live_kv_mapped;
    }

    const uint64_t pinned_ram = live_pinned_ram_bytes.value_or(pinned_ledger);
    const uint64_t graphs_reserved = live_graphs_reserved_bytes.value_or(vram_graphs_ledger);
    const uint64_t host_parked = live_host_parked_bytes.value_or(parked_ledger);
    const uint64_t host_mlocked = live_host_mlocked_bytes.value_or(mlocked_ledger);

    const uint64_t vram_mmu = pinned_mmu_vram_overhead_bytes(pinned_ram);
    const uint64_t driver_ram = pinned_driver_ram_overhead_bytes(pinned_ram);

    const uint64_t arena_committed = vram_weights + vram_kv_budget + vram_gdn + vram_mmu;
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
        .vram_weights_bytes = vram_weights,
        .vram_kv_budget_bytes = vram_kv_budget,
        .vram_kv_mapped_bytes = vram_kv_mapped,
        .vram_gdn_bytes = vram_gdn,
        .vram_graphs_reserved_bytes = graphs_reserved,
        .vram_mmu_overhead_bytes = vram_mmu,
        .vram_total_committed_bytes = total_committed,
        .vram_free_headroom_bytes = headroom,
        .persistent_scratch_used_bytes = persistent_used,
        .persistent_scratch_capacity_bytes = base.persistent_scratch_capacity_bytes,
        .pinned_ram_bytes = pinned_ram,
        .pinned_driver_ram_overhead_bytes = driver_ram,
        .host_parked_bytes = host_parked,
        .host_mlocked_bytes = host_mlocked,
        .host_ram_bytes = host_ram,
        .recommended_reservoir_max_pages = recommended_pages,
    };
}

} // namespace warp::core
