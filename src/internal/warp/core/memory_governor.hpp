#pragma once

#include "warp.h"
#include "warp/host_memory.hpp"
#include "warp/prober_core.hpp"
#include "warp/result.hpp"
#include "warp/vmm_arenas.hpp"
#include "warp/vmm_types.hpp"
#include "warp/warp_feasibility_c.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace warp::core {

enum class ModelLifecycleState : uint8_t {
    Unloaded = 0U,
    RamParked = 1U,
    VramActive = 2U,
    DrainingForReconfig = 3U,
    DrainingForPark = 4U,
    DrainingForUnload = 5U,
    Reactivating = 6U,
};

[[nodiscard]] constexpr bool is_draining_state(ModelLifecycleState state) noexcept {
    using enum ModelLifecycleState;
    return state == DrainingForReconfig || state == DrainingForPark || state == DrainingForUnload;
}

[[nodiscard]] constexpr warp_residency_t
lifecycle_to_residency(ModelLifecycleState state) noexcept {
    using enum ModelLifecycleState;
    switch (state) {
    case Unloaded:
        return WARP_RESIDENCY_UNLOADED;
    case RamParked:
    case Reactivating:
        return WARP_RESIDENCY_RAM_PARKED;
    case VramActive:
    case DrainingForReconfig:
    case DrainingForPark:
    case DrainingForUnload:
        return WARP_RESIDENCY_VRAM_ACTIVE;
    }
    return WARP_RESIDENCY_UNLOADED;
}

struct CodecBlockQuery {
    uint32_t kv_heads = 0U;
    uint32_t head_dim = 0U;
    bool k_eq_v = false;
    warp_kv_codec_t codec = WARP_KV_CODEC_BF16;
    uint32_t qsa_indexer_head_dim = 0U;
    uint32_t qsa_indexer_compress_ratio = 0U;
};

[[nodiscard]] bool compute_codec_block_tokens(const CodecBlockQuery& query,
                                              uint32_t& out_block_tokens,
                                              uint32_t& out_ids_per_logical) noexcept;

enum class ArenaAccountingClass : uint8_t {
    VramFixed = 0U,
    VramElasticKv = 1U,
    VramElasticMoE = 2U,
    VramEncoderBorrow = 3U,
    VramGdnState = 4U,
    HostCudaPinned = 5U,
    HostMlocked = 6U,
    HostUnpinnedRam = 7U,
};

struct GovernorArenaCallbacks {
    std::function<size_t()> mapped_pages_fn;
    std::function<size_t()> reclaimable_pages_fn;
    std::function<size_t(size_t max_pages)> reclaim_pages_fn;
    std::function<warp_status_t(size_t new_cap_pages)> set_page_cap_fn;
    std::function<size_t(size_t max_pages)> restore_pages_fn;
};

struct GovernorArenaDescriptor {
    std::string arena_id;
    std::string owner_model_id;
    ArenaAccountingClass accounting_class = ArenaAccountingClass::VramFixed;
    bool concurrency_scaled = false;
    uint64_t fixed_bytes = 0ULL;
    uint64_t page_bytes = kVmmPageBytes;
    GovernorArenaCallbacks callbacks{};
};

struct KvAttentionSpec {
    uint32_t swa_layers = 0U;
    uint32_t global_layers = 0U;
    uint32_t swa_kv_heads = 0U;
    uint32_t swa_head_dim = 0U;
    uint32_t swa_window_size = 0U;
    uint32_t swa_rotary_pairs = 0U; // 0 = swa_head_dim / 2
    uint32_t global_kv_heads = 0U;
    uint32_t global_head_dim = 0U;
    bool global_k_eq_v = false;
    uint32_t global_rotary_pairs = 0U; // 0 = global_head_dim / 2
    uint32_t qsa_indexer_head_dim = 0U;
    uint32_t qsa_indexer_compress_ratio = 0U;
};

struct GdnSpec {
    uint32_t layers = 0U;
    uint32_t v_heads = 0U;
    uint32_t k_heads = 0U;
    uint32_t head_dim = 0U;
    uint32_t conv_kernel = 0U;
};

struct MoeSpec {
    uint64_t vram_experts_bytes = 0ULL;
    uint32_t layers = 0U;
    uint32_t num_experts = 0U;
    uint64_t blob_stride_bytes = 0ULL;
};

struct VisionSpec {
    uint64_t bytes = 0ULL;
    uint32_t encoder_borrow_pages = 0U;
    bool always_resident = false;
    bool has_audio = false;
};

struct AudioSpec {
    uint64_t bytes = 0ULL;
    uint32_t encoder_borrow_pages = 0U;
};

struct PleSpec {
    uint64_t table_bytes = 0ULL;
    uint64_t iouring_ram_bytes = 0ULL;
};

struct ModelWeightBytes {
    uint64_t vram_bytes = 0ULL;
    uint64_t vram_tied_bf16_bytes = 0ULL;
    uint64_t pinned_embed_bytes = 0ULL;
    uint64_t host_ram_bytes = 0ULL;
    uint64_t vram_drafter_bytes = 0ULL;
    uint64_t pinned_drafter_bytes = 0ULL;
    uint64_t vram_drafter_slot_bytes = 0ULL;
};

struct ModelFootprintSpec {
    uint32_t arch_id = 0U;
    warp_pipeline_t pipeline_kind = WARP_PIPELINE_A;
    uint32_t kv_codec_mask = WARP_KV_CODEC_MASK_BF16;
    uint32_t supported_speculative_mask = WARP_SPEC_MASK_NONE;
    warp_model_priority_t default_priority = WARP_MODEL_PRIORITY_P1;
    uint32_t native_context_tokens = 32768U;
    uint32_t vocab_size = 0U;
    uint32_t hidden_size = 0U;
    uint32_t embedding_dim = 0U;
    KvAttentionSpec kv{};
    GdnSpec gdn{};
    MoeSpec moe{};
    VisionSpec vision{};
    AudioSpec audio{};
    PleSpec ple{};
    bool stateless_readout = false;
    bool uses_quantized_scales = false;
    uint32_t default_max_batch = 4U;
    ModelWeightBytes weights{};

    [[nodiscard]] static ModelFootprintSpec
    from_c(const warp_feasibility_model_spec_t& spec) noexcept;
    [[nodiscard]] warp_feasibility_model_spec_t to_c() const noexcept;

    [[nodiscard]] static Result<ModelFootprintSpec> from_path(const std::filesystem::path& path);
    [[nodiscard]] static Result<ModelFootprintSpec>
    from_warp_meta_json(uint32_t arch_id, std::string_view meta_json,
                        uint64_t weights_section_bytes = 0ULL, uint64_t embed_section_bytes = 0ULL,
                        uint64_t lm_head_section_bytes = 0ULL,
                        uint64_t drafter_section_bytes = 0ULL);

    [[nodiscard]] uint64_t effective_vram_weights_bytes(uint32_t model_flags) const noexcept;
    [[nodiscard]] uint64_t effective_vram_drafter_bytes(warp_speculative_mode_t resolved_spec,
                                                        uint32_t max_batch = 0U) const noexcept;
    [[nodiscard]] uint64_t
    effective_pinned_drafter_bytes(warp_speculative_mode_t resolved_spec) const noexcept;
    [[nodiscard]] uint64_t effective_vram_weights_bytes(uint32_t model_flags,
                                                        warp_speculative_mode_t resolved_spec,
                                                        uint32_t max_batch = 0U) const noexcept;
    [[nodiscard]] uint64_t effective_pinned_embed_bytes(uint32_t model_flags) const noexcept;
    [[nodiscard]] bool is_moe() const noexcept { return moe.vram_experts_bytes > 0ULL; }
    [[nodiscard]] bool has_kv_cache() const noexcept {
        return pipeline_kind != WARP_PIPELINE_B && !stateless_readout &&
               (kv.swa_layers > 0U || kv.global_layers > 0U);
    }
    [[nodiscard]] bool has_gdn_state() const noexcept {
        return pipeline_kind != WARP_PIPELINE_B && !stateless_readout && gdn.layers > 0U;
    }
    [[nodiscard]] bool has_vision() const noexcept { return vision.bytes > 0ULL; }
    [[nodiscard]] bool has_independent_audio() const noexcept { return audio.bytes > 0ULL; }
    [[nodiscard]] bool has_audio() const noexcept { return audio.bytes > 0ULL || vision.has_audio; }
    [[nodiscard]] bool has_ple() const noexcept { return ple.table_bytes > 0ULL; }
};

struct HostBudget {
    uint64_t pinned_budget_bytes = 0ULL;
    uint64_t pinned_used_bytes = 0ULL;
    uint64_t ram_available_bytes = 0ULL;
    uint64_t ram_used_by_models_bytes = 0ULL;
    uint64_t rlimit_memlock_remaining_bytes = 0ULL;
    uint64_t effective_host_total_bytes = 0ULL;
};

struct BudgetSnapshot {
    warp_gpu_tier_t gpu_tier = WARP_TIER_UNKNOWN;
    uint32_t sm_count = 0U;
    bool cpu_moe_capable = false;
    uint64_t vram_total_bytes = 0ULL;
    uint64_t vram_usable_bytes = 0ULL;
    uint64_t desktop_reserve_bytes = 0ULL;
    uint64_t va_scratch_bytes = kVaScratchBytes;
    uint64_t cuda_graphs_pool_bytes = 0ULL;
    uint64_t cublaslt_reserved_bytes = 0ULL;
    uint64_t cublaslt_allocated_bytes = 0ULL;
    uint64_t vram_reserved_runtime_overhead_bytes = 0ULL;
    uint64_t vram_allocated_runtime_overhead_bytes = 0ULL;
    uint64_t vram_budget_for_arenas_bytes = 0ULL;
    uint64_t vram_occupied_by_other_models_bytes = 0ULL;
    uint64_t vram_reclaimable_by_parking_bytes = 0ULL;
    HostBudget host{};
    uint64_t persistent_scratch_capacity_bytes = kDefaultPersistentScratchBytes;
    uint64_t persistent_scratch_used_bytes = 0ULL;

    [[nodiscard]] static BudgetSnapshot
    from_prober(const warp_prober_result_t& prober,
                uint64_t cublaslt_allocated_bytes = 0ULL) noexcept;
    [[nodiscard]] static BudgetSnapshot
    from_tier_and_host(const TierBudget& tier, const HostMemorySnapshot& host, uint32_t sm_count,
                       uint64_t vram_total_bytes, uint64_t desktop_reserve_bytes,
                       uint64_t cublaslt_allocated_bytes = 0ULL) noexcept;
    [[nodiscard]] static BudgetSnapshot from_c(const warp_feasibility_budget_t& c_budget) noexcept;
    [[nodiscard]] warp_feasibility_budget_t to_c() const noexcept;
};

struct ParkingPlan {
    std::vector<std::string> victims_to_park;
    std::vector<std::string> victims_to_unload;
    uint64_t vram_freed_bytes = 0ULL;
    uint64_t ram_freed_bytes = 0ULL;
    uint64_t pinned_freed_bytes = 0ULL;
    uint64_t total_ram_needed_bytes = 0ULL;
    bool sufficient = false;
};

struct ResolvedModelConfig {
    uint32_t flags = WARP_MODEL_FLAG_NONE;
    uint32_t max_batch = 1U;
    uint32_t max_context_tokens = 0U;
    uint32_t max_chunk_tokens = 512U;
    uint32_t eval_lm_head_micro_batch = 64U;
    warp_residency_t target_residency = WARP_RESIDENCY_VRAM_ACTIVE;
    warp_kv_codec_t kv_codec = WARP_KV_CODEC_BF16;
    warp_speculative_mode_t speculative = WARP_SPECULATIVE_DISABLED;
    warp_model_priority_t priority = WARP_MODEL_PRIORITY_P1;
    warp_profile_t profile = WARP_PROFILE_HYBRID_ELASTIC;
    warp_vision_mode_t vision_mode = WARP_VISION_MODE_AUTO;
    warp_audio_mode_t audio_mode = WARP_AUDIO_MODE_AUTO;
    warp_ple_placement_t ple_placement = WARP_PLE_PLACEMENT_AUTO;
    uint64_t moe_vram_budget_bytes = 0ULL;
    bool prefix_cache_enabled = true;
    bool cuda_graphs_enabled = true;
};

struct LoadPlanOutcome {
    warp_status_t status = WARP_OK;
    bool is_reconfigure = false;
    ResolvedModelConfig resolved{};
    warp_feasibility_t feasibility{};
    ParkingPlan parking_plan{};
    uint64_t planned_swa_kv_pages = 0ULL;
    uint64_t planned_global_kv_pages = 0ULL;
    uint64_t planned_moe_pages = 0ULL;
    uint64_t planned_vram_vision_bytes = 0ULL;
    uint64_t planned_pinned_vision_bytes = 0ULL;
    uint64_t planned_vram_audio_bytes = 0ULL;
    uint64_t planned_pinned_audio_bytes = 0ULL;
    uint64_t planned_host_ple_bytes = 0ULL;
    uint64_t planned_persistent_scratch_bytes = 0ULL;
    uint64_t planned_pinned_staging_bytes = 0ULL;
    std::string error;

    [[nodiscard]] bool ok() const noexcept { return status == WARP_OK; }
};

struct RegisteredMoeStats {
    uint64_t vram_budget_bytes = 0ULL;
    uint64_t vram_mapped_bytes = 0ULL;
    uint32_t hot_experts = 0U;
    uint32_t total_experts = 0U;
};

struct RegisteredVisionStats {
    uint64_t vram_bytes = 0ULL;
    uint64_t pinned_bytes = 0ULL;
};

struct RegisteredAudioStats {
    uint64_t vram_bytes = 0ULL;
    uint64_t pinned_bytes = 0ULL;
};

struct RegisteredHostStats {
    uint64_t pinned_ram_bytes = 0ULL;
    uint64_t parked_bytes = 0ULL;
    uint64_t mlocked_bytes = 0ULL;
    uint64_t ram_bytes = 0ULL;
    uint64_t ple_bytes = 0ULL;
    bool is_mlocked = false;
};

struct RegisteredModelRecord {
    std::string model_id;
    ModelFootprintSpec spec{};
    ResolvedModelConfig active_config{};
    ModelLifecycleState state = ModelLifecycleState::VramActive;
    bool parkable = false;
    uint32_t in_flight_requests = 0U;
    uint64_t last_active_ns = 0ULL;
    uint64_t vram_weights_bytes = 0ULL;
    RegisteredMoeStats moe{};
    RegisteredVisionStats vision{};
    RegisteredAudioStats audio{};
    uint64_t vram_kv_budget_bytes = 0ULL;
    uint64_t vram_kv_mapped_bytes = 0ULL;
    uint64_t vram_gdn_bytes = 0ULL;
    uint64_t vram_graphs_bytes = 0ULL;
    uint64_t persistent_scratch_bytes = 0ULL;
    RegisteredHostStats host{};
};

struct MoeAccountingSnapshot {
    uint64_t vram_bytes = 0ULL;
    uint64_t vram_budget_bytes = 0ULL;
};

struct KvAccountingSnapshot {
    uint64_t vram_budget_bytes = 0ULL;
    uint64_t vram_mapped_bytes = 0ULL;
};

struct ScratchAccountingSnapshot {
    uint64_t used_bytes = 0ULL;
    uint64_t capacity_bytes = 0ULL;
};

struct HostAccountingSnapshot {
    uint64_t pinned_ram_bytes = 0ULL;
    uint64_t pinned_driver_ram_overhead_bytes = 0ULL;
    uint64_t parked_bytes = 0ULL;
    uint64_t mlocked_bytes = 0ULL;
    uint64_t ram_bytes = 0ULL;
};

struct VramAccountingSnapshot {
    uint64_t vram_usable_bytes = 0ULL;
    uint64_t vram_reserved_runtime_overhead_bytes = 0ULL;
    uint64_t vram_allocated_runtime_overhead_bytes = 0ULL;
    uint64_t vram_budget_for_arenas_bytes = 0ULL;
    uint64_t vram_weights_bytes = 0ULL;
    MoeAccountingSnapshot moe{};
    KvAccountingSnapshot kv{};
    uint64_t vram_gdn_bytes = 0ULL;
    uint64_t vram_vision_bytes = 0ULL;
    uint64_t vram_audio_bytes = 0ULL;
    uint64_t vram_graphs_reserved_bytes = 0ULL;
    uint64_t vram_mmu_overhead_bytes = 0ULL;
    uint64_t vram_total_committed_bytes = 0ULL;
    uint64_t vram_free_headroom_bytes = 0ULL;
    ScratchAccountingSnapshot persistent_scratch{};
    HostAccountingSnapshot host{};
    uint64_t recommended_reservoir_max_pages = 0ULL;
};

// Lock-free per-model admission gate packing [state:8 | in_flight:24 | avail_slots:32] into one
// 64-bit atomic word so warp_submit() closes draining gates atomically without taking state_mu_.
class ModelAdmissionSlot {
  public:
    static constexpr uint32_t kMaxInFlight = 0x00FFFFFFU;

    struct TryAdmitResult {
        warp_status_t status = WARP_OK;
        ModelLifecycleState observed_state = ModelLifecycleState::Unloaded;
        bool needs_reactivation = false;
        bool slot_acquired = false;
    };

    ModelAdmissionSlot() noexcept = default;
    ModelAdmissionSlot(ModelLifecycleState state, uint32_t avail_slots, uint32_t swa_kv_cap = 0U,
                       uint32_t global_kv_cap = 0U) noexcept
        : packed_(pack(state, 0U, avail_slots)),
          kv_capacity_blocks_(pack_u32_pair(swa_kv_cap, global_kv_cap)) {}

    [[nodiscard]] static constexpr uint64_t pack(ModelLifecycleState state, uint32_t in_flight,
                                                 uint32_t avail_slots) noexcept {
        return (static_cast<uint64_t>(static_cast<uint8_t>(state)) << 56U) |
               (static_cast<uint64_t>(in_flight & kMaxInFlight) << 32U) |
               static_cast<uint64_t>(avail_slots);
    }

    [[nodiscard]] static constexpr ModelLifecycleState unpack_state(uint64_t word) noexcept {
        return static_cast<ModelLifecycleState>((word >> 56U) & 0xFFULL);
    }

    [[nodiscard]] static constexpr uint32_t unpack_in_flight(uint64_t word) noexcept {
        return static_cast<uint32_t>((word >> 32U) & 0x00FFFFFFULL);
    }

    [[nodiscard]] static constexpr uint32_t unpack_avail_slots(uint64_t word) noexcept {
        return static_cast<uint32_t>(word & 0xFFFFFFFFULL);
    }

    void reset(ModelLifecycleState state, uint32_t avail_slots) noexcept {
        reserved_kv_blocks_.store(0ULL);
        packed_.store(pack(state, 0U, avail_slots));
    }

    void reset(ModelLifecycleState state, uint32_t avail_slots, uint32_t swa_kv_cap,
               uint32_t global_kv_cap) noexcept {
        kv_capacity_blocks_.store(pack_u32_pair(swa_kv_cap, global_kv_cap));
        reserved_kv_blocks_.store(0ULL);
        packed_.store(pack(state, 0U, avail_slots));
    }

    [[nodiscard]] TryAdmitResult try_admit() noexcept {
        using enum ModelLifecycleState;
        uint64_t cur = packed_.load();
        for (;;) {
            const ModelLifecycleState st = unpack_state(cur);
            if (st == RamParked || st == Reactivating) {
                return TryAdmitResult{
                    .status = WARP_ERR_BUSY,
                    .observed_state = st,
                    .needs_reactivation = true,
                    .slot_acquired = false,
                };
            }
            if (is_draining_state(st)) {
                return TryAdmitResult{
                    .status = WARP_ERR_BUSY,
                    .observed_state = st,
                    .needs_reactivation = false,
                    .slot_acquired = false,
                };
            }
            if (st != VramActive) {
                return TryAdmitResult{
                    .status = WARP_ERR_NOT_FOUND,
                    .observed_state = st,
                    .needs_reactivation = false,
                    .slot_acquired = false,
                };
            }
            const uint32_t inflight = unpack_in_flight(cur);
            const uint32_t avail = unpack_avail_slots(cur);
            if (avail == 0U || inflight >= kMaxInFlight) {
                return TryAdmitResult{
                    .status = WARP_REFUSED_CAPACITY,
                    .observed_state = st,
                    .needs_reactivation = false,
                    .slot_acquired = false,
                };
            }
            const uint64_t next = pack(st, inflight + 1U, avail - 1U);
            if (packed_.compare_exchange_weak(cur, next)) {
                return TryAdmitResult{
                    .status = WARP_OK,
                    .observed_state = st,
                    .needs_reactivation = false,
                    .slot_acquired = true,
                };
            }
        }
    }

    void release_admitted() noexcept {
        uint64_t cur = packed_.load();
        for (;;) {
            const uint32_t inflight = unpack_in_flight(cur);
            if (inflight == 0U) {
                return;
            }
            const ModelLifecycleState st = unpack_state(cur);
            const uint32_t avail = unpack_avail_slots(cur);
            const uint32_t next_avail =
                (avail < std::numeric_limits<uint32_t>::max()) ? (avail + 1U) : avail;
            const uint64_t next = pack(st, inflight - 1U, next_avail);
            if (packed_.compare_exchange_weak(cur, next)) {
                return;
            }
        }
    }

    // Atomically closes admission into a draining state while preserving in_flight & avail_slots.
    // Returns false (leaving packed_ unmodified) if the transition is invalid or already draining.
    [[nodiscard]] bool try_begin_drain(ModelLifecycleState draining_state,
                                       ModelLifecycleState& out_prev,
                                       uint32_t* out_in_flight = nullptr) noexcept {
        using enum ModelLifecycleState;
        uint64_t cur = packed_.load();
        if (!is_draining_state(draining_state)) {
            out_prev = unpack_state(cur);
            if (out_in_flight != nullptr) {
                *out_in_flight = unpack_in_flight(cur);
            }
            return false;
        }
        for (;;) {
            const ModelLifecycleState prev = unpack_state(cur);
            const uint32_t inflight = unpack_in_flight(cur);
            if (is_draining_state(prev) || prev == Reactivating || prev == Unloaded ||
                (draining_state == DrainingForPark && prev == RamParked)) {
                out_prev = prev;
                if (out_in_flight != nullptr) {
                    *out_in_flight = inflight;
                }
                return false;
            }
            const uint64_t next = pack(draining_state, inflight, unpack_avail_slots(cur));
            if (packed_.compare_exchange_weak(cur, next)) {
                out_prev = prev;
                if (out_in_flight != nullptr) {
                    *out_in_flight = inflight;
                }
                return true;
            }
        }
    }

    // Atomically transitions expected -> desired while preserving in_flight & avail_slots.
    [[nodiscard]] bool try_transition_state(ModelLifecycleState expected,
                                            ModelLifecycleState desired,
                                            uint32_t* out_in_flight = nullptr) noexcept {
        uint64_t cur = packed_.load();
        for (;;) {
            const uint32_t inflight = unpack_in_flight(cur);
            if (unpack_state(cur) != expected) {
                if (out_in_flight != nullptr) {
                    *out_in_flight = inflight;
                }
                return false;
            }
            const uint64_t next = pack(desired, inflight, unpack_avail_slots(cur));
            if (packed_.compare_exchange_weak(cur, next)) {
                if (out_in_flight != nullptr) {
                    *out_in_flight = inflight;
                }
                return true;
            }
        }
    }

    // Completes a transition only when the admission gate is closed (state != VramActive) and
    // in_flight == 0, updating slot capacity and resetting reserved_kv_blocks_ to 0.
    [[nodiscard]] bool finish_transition(ModelLifecycleState new_state,
                                         uint32_t new_avail_slots) noexcept {
        return finish_transition_impl(new_state, new_avail_slots, false, 0U, 0U);
    }

    [[nodiscard]] bool finish_transition(ModelLifecycleState new_state, uint32_t new_avail_slots,
                                         uint32_t new_swa_kv_cap,
                                         uint32_t new_global_kv_cap) noexcept {
        return finish_transition_impl(new_state, new_avail_slots, true, new_swa_kv_cap,
                                      new_global_kv_cap);
    }

    [[nodiscard]] std::pair<uint32_t, uint32_t> kv_capacity_blocks() const noexcept {
        return unpack_u32_pair(kv_capacity_blocks_.load());
    }

    [[nodiscard]] std::pair<uint32_t, uint32_t> reserved_kv_blocks() const noexcept {
        return unpack_u32_pair(reserved_kv_blocks_.load());
    }

    [[nodiscard]] bool try_reserve_kv_blocks(uint32_t swa_blocks, uint32_t global_blocks) noexcept {
        const auto [swa_cap, global_cap] = unpack_u32_pair(kv_capacity_blocks_.load());
        uint64_t cur = reserved_kv_blocks_.load();
        for (;;) {
            const auto [swa_res, global_res] = unpack_u32_pair(cur);
            if (swa_blocks > std::numeric_limits<uint32_t>::max() - swa_res ||
                global_blocks > std::numeric_limits<uint32_t>::max() - global_res) {
                return false;
            }
            const uint32_t next_swa = swa_res + swa_blocks;
            const uint32_t next_global = global_res + global_blocks;
            if (next_swa > swa_cap || next_global > global_cap) {
                return false;
            }
            if (swa_blocks == 0U && global_blocks == 0U) {
                return true;
            }
            const uint64_t next = pack_u32_pair(next_swa, next_global);
            if (reserved_kv_blocks_.compare_exchange_weak(cur, next)) {
                return true;
            }
        }
    }

    void release_kv_blocks(uint32_t swa_blocks, uint32_t global_blocks) noexcept {
        if (swa_blocks == 0U && global_blocks == 0U) {
            return;
        }
        uint64_t cur = reserved_kv_blocks_.load();
        for (;;) {
            const auto [swa_res, global_res] = unpack_u32_pair(cur);
            const uint32_t next_swa = (swa_res > swa_blocks) ? (swa_res - swa_blocks) : 0U;
            const uint32_t next_global =
                (global_res > global_blocks) ? (global_res - global_blocks) : 0U;
            const uint64_t next = pack_u32_pair(next_swa, next_global);
            if (reserved_kv_blocks_.compare_exchange_weak(cur, next)) {
                return;
            }
        }
    }

    [[nodiscard]] uint64_t load_raw() const noexcept { return packed_.load(); }
    [[nodiscard]] ModelLifecycleState state() const noexcept { return unpack_state(load_raw()); }
    [[nodiscard]] uint32_t in_flight() const noexcept { return unpack_in_flight(load_raw()); }
    [[nodiscard]] uint32_t avail_slots() const noexcept { return unpack_avail_slots(load_raw()); }

  private:
    [[nodiscard]] static constexpr uint64_t pack_u32_pair(uint32_t hi, uint32_t lo) noexcept {
        return (static_cast<uint64_t>(hi) << 32U) | static_cast<uint64_t>(lo);
    }

    [[nodiscard]] static constexpr std::pair<uint32_t, uint32_t>
    unpack_u32_pair(uint64_t word) noexcept {
        return {static_cast<uint32_t>(word >> 32U), static_cast<uint32_t>(word & 0xFFFFFFFFULL)};
    }

    [[nodiscard]] bool finish_transition_impl(ModelLifecycleState new_state,
                                              uint32_t new_avail_slots, bool update_kv_cap,
                                              uint32_t new_swa_kv_cap,
                                              uint32_t new_global_kv_cap) noexcept {
        uint64_t cur = packed_.load();
        for (;;) {
            if (unpack_in_flight(cur) != 0U ||
                unpack_state(cur) == ModelLifecycleState::VramActive) {
                return false;
            }
            if (update_kv_cap) {
                kv_capacity_blocks_.store(pack_u32_pair(new_swa_kv_cap, new_global_kv_cap));
            }
            reserved_kv_blocks_.store(0ULL);
            const uint64_t next = pack(new_state, 0U, new_avail_slots);
            if (packed_.compare_exchange_weak(cur, next)) {
                return true;
            }
        }
    }

    std::atomic<uint64_t> packed_{0ULL};
    std::atomic<uint64_t> kv_capacity_blocks_{0ULL};
    std::atomic<uint64_t> reserved_kv_blocks_{0ULL};
};

// Pure-CPU single-owner memory accounting, victim selection, and feasibility core.
// Zero CUDA headers or GPU wake-ups; shared identically by offline inspection, dry_run, and
// live WarpEngine model lifecycle orchestration.
class MemoryGovernorCore {
  public:
    explicit MemoryGovernorCore(const BudgetSnapshot& base_budget = {}) noexcept;

    void set_base_budget(const BudgetSnapshot& base_budget);
    [[nodiscard]] BudgetSnapshot base_budget() const;
    [[nodiscard]] BudgetSnapshot current_budget(std::string_view exclude_model_id = {}) const;

    // Pure policy, validation, and no-alloc sizing helpers.
    [[nodiscard]] static Result<warp_kv_codec_t>
    validate_kv_codec(const ModelFootprintSpec& spec, uint32_t requested_kv_codec) noexcept;

    [[nodiscard]] static Result<warp_speculative_mode_t>
    validate_speculative(const ModelFootprintSpec& spec, uint32_t requested_speculative) noexcept;

    [[nodiscard]] static warp_model_priority_t
    resolve_priority(const ModelFootprintSpec& spec, uint32_t requested_priority) noexcept;

    [[nodiscard]] static warp_profile_t
    resolve_profile(const ModelFootprintSpec& spec, const BudgetSnapshot& budget,
                    uint32_t model_flags = WARP_MODEL_FLAG_NONE,
                    warp_speculative_mode_t resolved_spec = WARP_SPECULATIVE_DISABLED) noexcept;

    [[nodiscard]] static uint64_t
    estimate_persistent_scratch_bytes(const ModelFootprintSpec& spec, uint32_t max_batch,
                                      uint32_t max_context_tokens, uint32_t max_chunk_tokens,
                                      uint32_t eval_lm_head_micro_batch = 64U,
                                      warp_kv_codec_t kv_codec = WARP_KV_CODEC_AUTO) noexcept;

    [[nodiscard]] static uint64_t
    estimate_pinned_staging_bytes(const ModelFootprintSpec& spec, uint32_t max_batch,
                                  uint32_t max_context_tokens, uint32_t max_chunk_tokens,
                                  warp_kv_codec_t kv_codec = WARP_KV_CODEC_AUTO) noexcept;

    [[nodiscard]] static warp_feasibility_t
    evaluate_feasibility(const ModelFootprintSpec& spec, const BudgetSnapshot& budget,
                         const warp_model_config_t* req_cfg = nullptr,
                         uint64_t* out_swa_pages = nullptr,
                         uint64_t* out_global_pages = nullptr) noexcept;

    // Stateful model & arena ledger.
    [[nodiscard]] warp_status_t register_model(const RegisteredModelRecord& record);
    [[nodiscard]] warp_status_t unregister_model(std::string_view model_id);
    [[nodiscard]] warp_status_t update_model_state(std::string_view model_id,
                                                   ModelLifecycleState state);
    [[nodiscard]] warp_status_t update_model_footprint(std::string_view model_id,
                                                       const RegisteredModelRecord& updated);
    [[nodiscard]] warp_status_t set_model_in_flight(std::string_view model_id, uint32_t in_flight);
    [[nodiscard]] warp_status_t touch_last_active(std::string_view model_id, uint64_t now_ns);
    [[nodiscard]] std::optional<RegisteredModelRecord> find_model(std::string_view model_id) const;
    [[nodiscard]] std::vector<RegisteredModelRecord> list_models() const;

    using BorrowRestoreFn = std::function<size_t(size_t max_pages)>;

    [[nodiscard]] warp_status_t register_arena(const GovernorArenaDescriptor& desc);
    [[nodiscard]] warp_status_t unregister_arena(std::string_view arena_id);
    [[nodiscard]] warp_status_t set_arena_restore_callback(std::string_view arena_id,
                                                           BorrowRestoreFn restore_pages_fn);
    [[nodiscard]] std::vector<GovernorArenaDescriptor>
    list_arenas(std::string_view owner_model_id = {}) const;

    // Slow-path page reclamation across registered elastic arenas (e.g., for encoder borrows).
    [[nodiscard]] size_t reclaim_unpinned_pages_for_borrow(size_t needed_pages,
                                                           std::string_view exclude_model_id = {});

    // Post-borrow restoration invoked when ScopedEncoderBorrow returns pages to the reservoir.
    // Prioritizes VramElasticMoE arenas with pending borrowed_deficit_pages outside mu_.
    [[nodiscard]] size_t on_encoder_borrow_released(size_t released_pages);

    [[nodiscard]] size_t borrowed_deficit_pages(std::string_view arena_id = {}) const;

    // Capacity claim & victim selection (P2 -> P1 -> P0_SYSTEM1 -> P0_ULTRA, LRU tie-break,
    // independent of incoming model priority).
    [[nodiscard]] bool try_claim(uint64_t vram_bytes, uint64_t pinned_ram_bytes = 0ULL,
                                 uint64_t host_ram_bytes = 0ULL,
                                 std::string_view exclude_model_id = {}) const;

    [[nodiscard]] std::optional<std::string> pick_victim(std::string_view exclude_model_id = {},
                                                         bool from_ram_parked = false) const;

    [[nodiscard]] ParkingPlan plan_evictions(uint64_t vram_needed_bytes,
                                             uint64_t model_ram_req_bytes = 0ULL,
                                             std::string_view exclude_model_id = {},
                                             uint64_t pinned_needed_bytes = 0ULL) const;

    [[nodiscard]] LoadPlanOutcome
    plan_load_or_reconfig(const ModelFootprintSpec& spec, const warp_model_config_t& req_cfg,
                          const BudgetSnapshot* base_budget_override = nullptr) const;

    [[nodiscard]] VramAccountingSnapshot
    reconcile_vram_accounting(std::optional<uint64_t> live_pinned_ram_bytes = std::nullopt,
                              std::optional<uint64_t> live_graphs_reserved_bytes = std::nullopt,
                              std::optional<uint64_t> live_host_parked_bytes = std::nullopt,
                              std::optional<uint64_t> live_host_mlocked_bytes = std::nullopt) const;

  private:
    struct StringViewHash {
        using is_transparent = void;

        [[nodiscard]] size_t operator()(std::string_view sv) const noexcept {
            return std::hash<std::string_view>{}(sv);
        }
    };

    struct ArenaEntry {
        GovernorArenaDescriptor desc{};
        size_t borrowed_deficit_pages = 0U;
    };

    friend struct MemoryGovernorOps;

    using ModelMap =
        std::unordered_map<std::string, RegisteredModelRecord, StringViewHash, std::equal_to<>>;
    using ArenaMap = std::unordered_map<std::string, ArenaEntry, StringViewHash, std::equal_to<>>;

    mutable std::mutex mu_;
    BudgetSnapshot base_budget_{};
    ModelMap models_;
    ArenaMap arenas_;
};

} // namespace warp::core
