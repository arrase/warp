#include "warp_engine.hpp"

#include "embeddinggemma2/embgemma2_engine.hpp"
#include "gemma4_12b/gemma4_12b_engine.hpp"
#include "gemma4_26b/gemma4_26b_runner.hpp"
#include "pplx_decider/pplx_decider_engine.hpp"
#include "qwen4_35b/qwen4_35b_engine.hpp"
#include "warp/checked_math.hpp"
#include "warp/core/pipeline_a_runtime.hpp"
#include "warp/core/pipeline_b_runtime.hpp"
#include "warp/gdn/gdn_state_pool.hpp"
#include "warp/host_memory.hpp"
#include "warp/noexcept_mutex_lock.hpp"
#include "warp/pinned_host_memory.hpp"
#include "warp/vmm_green_ctx.hpp"
#include "warp/vmm_moe_arena.hpp"
#include "warp/warp_format.hpp"

#include <cuda_runtime_api.h>
#include <llguidance.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <optional>
#include <shared_mutex>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_set>
#include <utility>
#include <vector>

namespace warp::core {
namespace {

constexpr uint32_t kDefaultMaxBatch = 4U;
constexpr uint32_t kDefaultMaxContextTokens = 32768U;
constexpr uint32_t kDefaultMaxChunkTokens = 512U;
constexpr uint32_t kDefaultEvalLmHeadMicroBatch = 64U;
constexpr uint32_t kDefaultVisionSideMultiple = 48U;
constexpr uint32_t kDefaultVisionMaxTokensPerImage = 280U;
constexpr uint64_t kDefaultMediaEmbedVaBytes = 32ULL * kMiB;
constexpr uint32_t kMaxAutoReactivationRetries = 4U;
constexpr auto kMaxI32 = static_cast<uint32_t>(std::numeric_limits<int32_t>::max());
constexpr std::chrono::milliseconds kBackpressureWaitTimeout{50};
constexpr std::chrono::milliseconds kIdleWaitTimeout{250};
constexpr std::chrono::milliseconds kDrainWaitTimeout{1};

[[nodiscard]] uint64_t monotonic_ns() noexcept {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

template <size_t N> void copy_cstr(char (&dst)[N], std::string_view src) noexcept {
    static_assert(N > 0U);
    const size_t n = src.copy(dst, N - 1U);
    dst[n] = '\0';
}

[[nodiscard]] warp_status_t classify_inspect_error(std::string_view err) noexcept {
    if (err.starts_with("model path does not exist")) {
        return WARP_ERR_NOT_FOUND;
    }
    if (err.starts_with("failed to ") || err.starts_with(".warp path is not a regular file") ||
        err.starts_with("model path is neither")) {
        return WARP_ERR_IO;
    }
    return WARP_ERR_FORMAT;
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

[[nodiscard]] uint32_t clamp_u64_to_u32(uint64_t val) noexcept {
    return static_cast<uint32_t>(
        std::min<uint64_t>(val, static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())));
}

[[nodiscard]] detail::KvAdmissionGeometry
compute_kv_admission_geometry(const ModelFootprintSpec& spec, uint32_t max_chunk_tokens,
                              warp_kv_codec_t kv_codec) noexcept {
    detail::KvAdmissionGeometry out{};
    if (!spec.has_kv_cache()) {
        return out;
    }
    const uint32_t chunk = std::max(1U, max_chunk_tokens);

    if (spec.kv.swa_layers > 0U) {
        uint32_t bt = 0U;
        uint32_t ids = 1U;
        if (compute_codec_block_tokens(
                CodecBlockQuery{
                    .kv_heads = spec.kv.swa_kv_heads,
                    .head_dim = spec.kv.swa_head_dim,
                    .k_eq_v = false,
                    .codec = kv_codec,
                },
                bt, ids)) {
            out.swa_layers = spec.kv.swa_layers;
            out.swa_block_tokens = bt;
            out.swa_ids_per_logical = ids;
        }
    }
    if (spec.kv.global_layers > 0U) {
        uint32_t bt = 0U;
        uint32_t ids = 1U;
        if (compute_codec_block_tokens(
                CodecBlockQuery{
                    .kv_heads = spec.kv.global_kv_heads,
                    .head_dim = spec.kv.global_head_dim,
                    .k_eq_v = spec.kv.global_k_eq_v,
                    .codec = kv_codec,
                    .qsa_indexer_head_dim = spec.kv.qsa_indexer_head_dim,
                    .qsa_indexer_compress_ratio = spec.kv.qsa_indexer_compress_ratio,
                },
                bt, ids)) {
            out.global_layers = spec.kv.global_layers;
            out.global_block_tokens = bt;
            out.global_ids_per_logical = ids;
        }
    }
    if (out.swa_layers > 0U && out.swa_block_tokens > 0U && spec.kv.swa_window_size > 0U) {
        const uint64_t align_tok = (out.global_layers > 0U && out.global_block_tokens > 0U)
                                       ? std::lcm(static_cast<uint64_t>(out.swa_block_tokens),
                                                  static_cast<uint64_t>(out.global_block_tokens))
                                       : static_cast<uint64_t>(out.swa_block_tokens);
        const uint64_t min_ring = static_cast<uint64_t>(spec.kv.swa_window_size - 1U) +
                                  static_cast<uint64_t>(chunk) +
                                  static_cast<uint64_t>(out.swa_block_tokens - 1U);
        const uint64_t ring_cap = ceil_div_u64(min_ring, align_tok) * align_tok;
        out.swa_ring_blocks =
            clamp_u64_to_u32(ring_cap / static_cast<uint64_t>(out.swa_block_tokens));
    }
    return out;
}

[[nodiscard]] uint32_t compute_group_kv_blocks(uint32_t layers, uint32_t block_tokens,
                                               uint32_t ids_per_logical, uint32_t ring_blocks,
                                               uint64_t total_tokens) noexcept {
    if (layers == 0U || block_tokens == 0U || total_tokens == 0ULL) {
        return 0U;
    }
    uint64_t blocks_per_layer = ceil_div_u64(total_tokens, block_tokens);
    if (ring_blocks > 0U) {
        blocks_per_layer = std::min<uint64_t>(blocks_per_layer, ring_blocks);
    }
    return clamp_u64_to_u32(blocks_per_layer * static_cast<uint64_t>(ids_per_logical) *
                            static_cast<uint64_t>(layers));
}

[[nodiscard]] std::pair<uint32_t, uint32_t>
compute_request_kv_blocks(const detail::ModelAdmissionRecord& rec, warp_task_kind_t task_kind,
                          uint32_t prompt_tokens, uint32_t max_new_tokens) noexcept {
    if (task_kind == WARP_TASK_CLASSIFY || task_kind == WARP_TASK_EMBED) {
        return {0U, 0U};
    }
    const uint32_t max_ctx = rec.max_context_tokens.load();
    const uint64_t added =
        (task_kind == WARP_TASK_GENERATE) ? static_cast<uint64_t>(max_new_tokens) : 0ULL;
    const uint64_t total_tokens = std::min<uint64_t>(static_cast<uint64_t>(prompt_tokens) + added,
                                                     static_cast<uint64_t>(max_ctx));
    return {
        compute_group_kv_blocks(rec.kv.swa_layers.load(), rec.kv.swa_block_tokens.load(),
                                rec.kv.swa_ids_per_logical.load(), rec.kv.swa_ring_blocks.load(),
                                total_tokens),
        compute_group_kv_blocks(rec.kv.global_layers.load(), rec.kv.global_block_tokens.load(),
                                rec.kv.global_ids_per_logical.load(), 0U, total_tokens),
    };
}

struct LoadResultOverrides {
    std::optional<warp_residency_t> residency = std::nullopt;
    std::optional<uint64_t> vram_weights = std::nullopt;
    std::optional<uint64_t> vram_kv_budget = std::nullopt;
    std::optional<uint64_t> vram_gdn = std::nullopt;
    std::optional<uint64_t> vram_gdn_slot = std::nullopt;
    std::optional<uint64_t> pinned_ram = std::nullopt;
    std::optional<warp_vision_mode_t> vision_mode = std::nullopt;
    std::optional<uint64_t> vram_vision = std::nullopt;
    std::optional<uint64_t> pinned_vision = std::nullopt;
    std::optional<warp_audio_mode_t> audio_mode = std::nullopt;
    std::optional<uint64_t> vram_audio = std::nullopt;
    std::optional<uint64_t> pinned_audio = std::nullopt;
    std::optional<warp_ple_placement_t> ple_placement = std::nullopt;
    std::optional<uint64_t> host_ple_bytes = std::nullopt;
};

[[nodiscard]] warp_model_load_result_t
make_load_result_from_plan(const LoadPlanOutcome& plan,
                           const LoadResultOverrides& actual = {}) noexcept {
    const warp_residency_t res = actual.residency.value_or(
        (plan.feasibility.feasible != 0U)
            ? plan.resolved.target_residency
            : static_cast<warp_residency_t>(plan.feasibility.recommended_residency));
    const uint64_t vram_weights = actual.vram_weights.value_or(
        (res == WARP_RESIDENCY_VRAM_ACTIVE) ? plan.feasibility.vram_weights_bytes : 0ULL);
    const uint64_t vram_kv_budget = actual.vram_kv_budget.value_or(
        (res == WARP_RESIDENCY_VRAM_ACTIVE) ? plan.feasibility.vram_kv_budget_bytes : 0ULL);
    const uint64_t pinned_ram = actual.pinned_ram.value_or(plan.feasibility.pinned_ram_bytes);
    const warp_vision_mode_t vis_mode = actual.vision_mode.value_or(plan.resolved.vision_mode);
    const uint64_t vram_vision = actual.vram_vision.value_or(
        (res == WARP_RESIDENCY_VRAM_ACTIVE) ? plan.feasibility.vram_vision_bytes : 0ULL);
    const uint64_t pinned_vision =
        actual.pinned_vision.value_or(plan.feasibility.pinned_vision_bytes);
    const warp_audio_mode_t aud_mode = actual.audio_mode.value_or(plan.resolved.audio_mode);
    const uint64_t vram_audio = actual.vram_audio.value_or(
        (res == WARP_RESIDENCY_VRAM_ACTIVE) ? plan.feasibility.vram_audio_bytes : 0ULL);
    const uint64_t pinned_audio = actual.pinned_audio.value_or(plan.feasibility.pinned_audio_bytes);
    const warp_ple_placement_t ple_mode =
        actual.ple_placement.value_or(plan.resolved.ple_placement);
    const uint64_t host_ple = actual.host_ple_bytes.value_or(
        (res == WARP_RESIDENCY_UNLOADED) ? 0ULL : plan.feasibility.host_ple_bytes);
    warp_feasibility_t feasibility = plan.feasibility;
    if (actual.vram_gdn.has_value()) {
        feasibility.vram_gdn_bytes = *actual.vram_gdn;
    }
    if (actual.vram_gdn_slot.has_value() && *actual.vram_gdn_slot > 0ULL) {
        feasibility.vram_gdn_slot_bytes = *actual.vram_gdn_slot;
    }

    return warp_model_load_result_t{
        .struct_size = sizeof(warp_model_load_result_t),
        .residency = static_cast<uint32_t>(res),
        .profile = static_cast<uint32_t>(plan.resolved.profile),
        .kv_codec = static_cast<uint32_t>(plan.resolved.kv_codec),
        .speculative = static_cast<uint32_t>(plan.resolved.speculative),
        .priority = static_cast<uint32_t>(plan.resolved.priority),
        .max_context_tokens = plan.resolved.max_context_tokens,
        .max_batch = plan.resolved.max_batch,
        .feasible = plan.feasibility.feasible,
        .reserved = 0U,
        .vram_weights_bytes = vram_weights,
        .vram_kv_budget_bytes = vram_kv_budget,
        .pinned_ram_bytes = pinned_ram,
        .feasibility = feasibility,
        .vision_mode = static_cast<uint32_t>(vis_mode),
        .audio_mode = static_cast<uint32_t>(aud_mode),
        .vram_vision_bytes = vram_vision,
        .pinned_vision_bytes = pinned_vision,
        .vram_audio_bytes = vram_audio,
        .pinned_audio_bytes = pinned_audio,
        .ple_placement = static_cast<uint32_t>(ple_mode),
        .reserved_ple = 0U,
        .host_ple_bytes = host_ple,
    };
}

[[nodiscard]] warp_model_config_t
make_c_config_from_payload(const detail::ModelLoadPayload& payload,
                           const ResolvedModelConfig* resolved = nullptr) noexcept {
    warp_model_config_t cfg{};
    cfg.struct_size = sizeof(warp_model_config_t);
    cfg.model_id = payload.model_id.c_str();
    cfg.model_path = payload.has_model_path ? payload.model_path.c_str() : nullptr;
    if (resolved != nullptr) {
        cfg.flags = resolved->flags;
        cfg.max_batch = resolved->max_batch;
        cfg.max_context_tokens = resolved->max_context_tokens;
        cfg.max_chunk_tokens = resolved->max_chunk_tokens;
        cfg.eval_lm_head_micro_batch = resolved->eval_lm_head_micro_batch;
        cfg.target_residency =
            static_cast<uint32_t>(residency_to_target(resolved->target_residency));
        cfg.kv_codec = static_cast<uint32_t>(resolved->kv_codec);
        cfg.speculative = static_cast<uint32_t>(resolved->speculative);
        cfg.priority = static_cast<uint32_t>(resolved->priority);
        cfg.moe_vram_budget_bytes = resolved->moe_vram_budget_bytes;
        cfg.vision_mode = static_cast<uint32_t>(resolved->vision_mode);
        cfg.audio_mode = static_cast<uint32_t>(resolved->audio_mode);
        cfg.ple_placement = static_cast<uint32_t>(resolved->ple_placement);
    } else {
        cfg.flags = payload.flags;
        cfg.max_batch = payload.max_batch;
        cfg.max_context_tokens = payload.max_context_tokens;
        cfg.max_chunk_tokens = payload.max_chunk_tokens;
        cfg.eval_lm_head_micro_batch = payload.eval_lm_head_micro_batch;
        cfg.target_residency = payload.target_residency;
        cfg.kv_codec = payload.kv_codec;
        cfg.speculative = payload.speculative;
        cfg.priority = payload.priority;
        cfg.moe_vram_budget_bytes = payload.moe_vram_budget_bytes;
        cfg.vision_mode = payload.vision_mode;
        cfg.audio_mode = payload.audio_mode;
        cfg.ple_placement = payload.ple_placement;
    }
    return cfg;
}

[[nodiscard]] warp_model_config_t
make_c_config_from_resolved(const std::string& model_id, const ResolvedModelConfig& cfg_in,
                            warp_target_residency_t target_override) noexcept {
    warp_model_config_t cfg{};
    cfg.struct_size = sizeof(warp_model_config_t);
    cfg.flags = cfg_in.flags;
    cfg.model_id = model_id.c_str();
    cfg.model_path = nullptr;
    cfg.max_batch = cfg_in.max_batch;
    cfg.max_context_tokens = cfg_in.max_context_tokens;
    cfg.max_chunk_tokens = cfg_in.max_chunk_tokens;
    cfg.eval_lm_head_micro_batch = cfg_in.eval_lm_head_micro_batch;
    cfg.target_residency = static_cast<uint32_t>(target_override);
    cfg.kv_codec = static_cast<uint32_t>(cfg_in.kv_codec);
    cfg.speculative = static_cast<uint32_t>(cfg_in.speculative);
    cfg.priority = static_cast<uint32_t>(cfg_in.priority);
    cfg.moe_vram_budget_bytes = cfg_in.moe_vram_budget_bytes;
    cfg.vision_mode = static_cast<uint32_t>(cfg_in.vision_mode);
    cfg.audio_mode = static_cast<uint32_t>(cfg_in.audio_mode);
    cfg.ple_placement = static_cast<uint32_t>(cfg_in.ple_placement);
    return cfg;
}

[[nodiscard]] uint64_t facade_vram_moe_bytes(const scheduler::EngineMemorySnapshot& mem,
                                             const MoeArena* moe) noexcept {
    if (mem.vram_moe_bytes > 0ULL) {
        return mem.vram_moe_bytes;
    }
    if (moe != nullptr) {
        return static_cast<uint64_t>(moe->stats().mapped_pages) * kVmmPageBytes;
    }
    return 0ULL;
}

[[nodiscard]] uint32_t facade_moe_hot_experts(const scheduler::EngineMemorySnapshot& mem,
                                              const MoeArena* moe) noexcept {
    if (mem.moe_hot_experts > 0U) {
        return mem.moe_hot_experts;
    }
    if (moe != nullptr) {
        return static_cast<uint32_t>(moe->stats().hot_expert_count);
    }
    return 0U;
}

[[nodiscard]] uint32_t facade_moe_total_experts(const scheduler::EngineMemorySnapshot& mem,
                                                const MoeArena* moe) noexcept {
    if (mem.moe_total_experts > 0U) {
        return mem.moe_total_experts;
    }
    if (moe != nullptr) {
        return moe->config().num_layers * moe->config().num_experts;
    }
    return 0U;
}

[[nodiscard]] uint64_t facade_vram_gdn_bytes(const scheduler::EngineMemorySnapshot& mem,
                                             const gdn::GdnStatePool* gdn) noexcept {
    if (gdn != nullptr && gdn->valid()) {
        return gdn->metrics().vram_bytes;
    }
    return mem.vram_gdn_bytes;
}

[[nodiscard]] uint64_t facade_vram_gdn_slot_bytes(const gdn::GdnStatePool* gdn) noexcept {
    if (gdn != nullptr && gdn->valid()) {
        return static_cast<uint64_t>(gdn->metrics().slot_pages) * kVmmPageBytes;
    }
    return 0ULL;
}

[[nodiscard]] uint64_t
facade_total_vram_weights_bytes(const scheduler::PipeAEngineFacade& facade,
                                const scheduler::EngineMemorySnapshot& mem) noexcept {
    return facade.model_info().vram_weights_bytes + mem.vram_drafter_bytes;
}

void populate_spec_from_classify_facade(const ClassifyModelFacade& facade,
                                        uint64_t outcome_pinned_ram_bytes,
                                        const warp_model_config_t& cfg,
                                        ModelFootprintSpec& spec) noexcept {
    const ClassifyModelSpec cs = facade.spec();
    spec.arch_id = static_cast<uint32_t>(WarpArchId::QWEN3_5);
    spec.stateless_readout = true;
    spec.default_priority = WARP_MODEL_PRIORITY_P0_SYSTEM1;
    spec.default_max_batch = (cfg.max_batch > 0U) ? cfg.max_batch : 1U;
    spec.native_context_tokens = std::max<uint32_t>(
        (cs.max_context_tokens > 0U) ? cs.max_context_tokens : 32768U, cfg.max_context_tokens);
    spec.vocab_size = cs.vocab_size;
    spec.hidden_size = cs.hidden_size;
    spec.weights.vram_bytes = cs.vram_weights_bytes;
    spec.weights.pinned_embed_bytes =
        (outcome_pinned_ram_bytes > 0ULL) ? outcome_pinned_ram_bytes : cs.pinned_ram_bytes;
}

void populate_spec_moe_footprint(const scheduler::EngineModelInfo& info, const MoeArena* moe,
                                 uint64_t live_moe_bytes, uint32_t live_moe_total,
                                 ModelFootprintSpec& spec) noexcept {
    if (moe != nullptr) {
        const MoeArenaConfig& mcfg = moe->config();
        spec.moe.layers = mcfg.num_layers;
        spec.moe.num_experts = mcfg.num_experts;
        spec.moe.blob_stride_bytes = mcfg.blob_stride_bytes;
        const uint64_t total_exp_bytes = static_cast<uint64_t>(mcfg.num_layers) *
                                         static_cast<uint64_t>(mcfg.num_experts) *
                                         mcfg.blob_stride_bytes;
        const uint64_t fallback_bytes =
            static_cast<uint64_t>(moe->stats().max_pages) * kVmmPageBytes;
        spec.moe.vram_experts_bytes = (total_exp_bytes > 0ULL)
                                          ? round_up_u64(total_exp_bytes, kVmmPageBytes)
                                          : round_up_u64(fallback_bytes, kVmmPageBytes);
    } else if (live_moe_total > 0U || live_moe_bytes > 0ULL) {
        spec.moe.layers = static_cast<uint32_t>(std::max(1, info.num_layers));
        spec.moe.num_experts = (live_moe_total >= spec.moe.layers)
                                   ? (live_moe_total / spec.moe.layers)
                                   : live_moe_total;
        spec.moe.vram_experts_bytes = round_up_u64(live_moe_bytes, kVmmPageBytes);
    }
}

void populate_spec_from_generate_facade(scheduler::PipeAEngineFacade& facade,
                                        uint64_t outcome_pinned_ram_bytes,
                                        const warp_model_config_t& cfg,
                                        ModelFootprintSpec& spec) noexcept {
    const scheduler::EngineModelInfo& info = facade.model_info();
    const scheduler::EngineMemorySnapshot mem = facade.memory_snapshot();
    const scheduler::EngineArenaHandles arenas = facade.arena_handles();
    const MoeArena* moe = arenas.moe_arena;
    const gdn::GdnStatePool* gdn = arenas.gdn_state_pool;
    const uint64_t live_moe_bytes = facade_vram_moe_bytes(mem, moe);
    const uint32_t live_moe_total = facade_moe_total_experts(mem, moe);
    const bool is_moe = (moe != nullptr || live_moe_total > 0U || live_moe_bytes > 0ULL);

    if (gdn != nullptr && gdn->valid()) {
        spec.arch_id = static_cast<uint32_t>(WarpArchId::QWEN4EXP);
        spec.kv_codec_mask = WARP_KV_CODEC_MASK_INT8 | WARP_KV_CODEC_MASK_NVFP4_FWHT256;
        const gdn::GdnConfig gcfg = gdn->config();
        spec.gdn.layers = static_cast<uint32_t>(std::max(0, gdn->metrics().n_layers));
        spec.gdn.k_heads = static_cast<uint32_t>(std::max(0, gcfg.n_k_heads));
        spec.gdn.v_heads = static_cast<uint32_t>(std::max(0, gcfg.n_v_heads));
        spec.gdn.head_dim = static_cast<uint32_t>(std::max(0, gcfg.head_v_dim));
        spec.gdn.conv_kernel = static_cast<uint32_t>(std::max(0, gcfg.conv_kernel));
    } else {
        spec.arch_id =
            static_cast<uint32_t>(is_moe ? WarpArchId::GEMMA4 : WarpArchId::GEMMA4_UNIFIED);
    }
    spec.stateless_readout = false;
    spec.default_priority = WARP_MODEL_PRIORITY_P1;
    spec.default_max_batch = (cfg.max_batch > 0U) ? cfg.max_batch : kDefaultMaxBatch;
    spec.native_context_tokens = std::max<uint32_t>({
        static_cast<uint32_t>(std::max(0, info.max_context_tokens)),
        cfg.max_context_tokens,
        kDefaultMaxContextTokens,
    });
    spec.vocab_size = static_cast<uint32_t>(std::max(0, info.vocab_size));
    spec.hidden_size = static_cast<uint32_t>(std::max(0, info.hidden_size));
    spec.weights.vram_bytes = info.vram_weights_bytes;
    spec.weights.pinned_embed_bytes =
        sat_sub_u64(outcome_pinned_ram_bytes, mem.pinned_drafter_bytes);
    const uint64_t cur_slot_vram =
        (mem.vram_drafter_slot_bytes > 0ULL)
            ? round_up_u64(static_cast<uint64_t>(std::max(1U, spec.default_max_batch)) *
                               mem.vram_drafter_slot_bytes,
                           kVmmPageBytes)
            : 0ULL;
    spec.weights.vram_drafter_bytes = (mem.vram_drafter_bytes >= cur_slot_vram)
                                          ? (mem.vram_drafter_bytes - cur_slot_vram)
                                          : mem.vram_drafter_bytes;
    spec.weights.pinned_drafter_bytes = mem.pinned_drafter_bytes;
    spec.weights.vram_drafter_slot_bytes = mem.vram_drafter_slot_bytes;
    const scheduler::MediaCapabilities media_caps = facade.media_capabilities();
    if (media_caps.audio.has_weights || media_caps.audio.supported) {
        spec.vision.has_audio = true;
    }
    if (media_caps.vision.has_weights || media_caps.vision.supported ||
        mem.vram_vision_bytes > 0ULL || mem.pinned_vision_bytes > 0ULL) {
        spec.vision.bytes =
            std::max({mem.vram_vision_bytes, mem.pinned_vision_bytes, kVmmPageBytes});
        spec.vision.always_resident = media_caps.audio.has_weights ||
                                      (media_caps.vision.active_mode == WARP_VISION_MODE_VRAM &&
                                       spec.vision.encoder_borrow_pages == 0U);
    }

    if (const warp_speculative_mode_t active_spec = facade.active_speculative_mode();
        spec.weights.vram_drafter_bytes > 0ULL || spec.weights.pinned_drafter_bytes > 0ULL ||
        active_spec == WARP_SPECULATIVE_ENABLED) {
        spec.supported_speculative_mask = WARP_SPEC_MASK_ENABLED | WARP_SPEC_MASK_SUFFIX_ONLY;
    } else if (active_spec == WARP_SPECULATIVE_SUFFIX_ONLY) {
        spec.supported_speculative_mask = WARP_SPEC_MASK_SUFFIX_ONLY;
    }

    populate_spec_moe_footprint(info, moe, live_moe_bytes, live_moe_total, spec);
}

void populate_spec_from_embed_facade(const EmbedModelFacade& facade,
                                     uint64_t outcome_pinned_ram_bytes,
                                     const warp_model_config_t& cfg,
                                     ModelFootprintSpec& spec) noexcept {
    const EmbedModelSpec es = facade.spec();
    spec.arch_id = static_cast<uint32_t>(WarpArchId::EMBEDDING_GEMMA2);
    spec.pipeline_kind = WARP_PIPELINE_B;
    spec.stateless_readout = true;
    spec.default_priority = WARP_MODEL_PRIORITY_P0_SYSTEM1;
    spec.default_max_batch = (cfg.max_batch > 0U) ? cfg.max_batch : std::max(1U, es.max_batch);
    spec.native_context_tokens = std::max<uint32_t>(
        (es.max_context_tokens > 0U) ? es.max_context_tokens : 2048U, cfg.max_context_tokens);
    spec.vocab_size = es.vocab_size;
    spec.hidden_size = es.hidden_size;
    spec.embedding_dim = es.embedding_dim;
    spec.weights.vram_bytes = es.vram_weights_bytes;
    spec.weights.pinned_embed_bytes =
        (outcome_pinned_ram_bytes > 0ULL) ? outcome_pinned_ram_bytes : es.pinned_ram_bytes;
    if (es.supports_vision || es.vram_vision_bytes > 0ULL || es.pinned_vision_bytes > 0ULL) {
        spec.vision.bytes = std::max({es.vram_vision_bytes, es.pinned_vision_bytes, kVmmPageBytes});
        spec.vision.always_resident = false;
    }
    if (es.supports_audio || es.vram_audio_bytes > 0ULL || es.pinned_audio_bytes > 0ULL) {
        spec.audio.bytes = std::max({es.vram_audio_bytes, es.pinned_audio_bytes, kVmmPageBytes});
    }
}

[[nodiscard]] ModelFootprintSpec spec_from_loaded_outcome(const ModelLoadOutcome& outcome,
                                                          const warp_model_config_t& cfg) noexcept {
    ModelFootprintSpec spec{};
    spec.pipeline_kind = WARP_PIPELINE_A;
    spec.kv_codec_mask = WARP_KV_CODEC_MASK_BF16;
    spec.supported_speculative_mask = WARP_SPEC_MASK_NONE;
    if (outcome.embed_facade != nullptr) {
        populate_spec_from_embed_facade(*outcome.embed_facade, outcome.pinned_ram_bytes, cfg, spec);
    } else if (outcome.classify_facade != nullptr) {
        populate_spec_from_classify_facade(*outcome.classify_facade, outcome.pinned_ram_bytes, cfg,
                                           spec);
    } else if (outcome.facade != nullptr) {
        populate_spec_from_generate_facade(*outcome.facade, outcome.pinned_ram_bytes, cfg, spec);
    }
    return spec;
}

[[nodiscard]] std::pair<uint32_t, uint32_t>
resolve_kv_block_caps(const detail::LoadedModelEntry& entry, uint64_t planned_swa_pages,
                      uint64_t planned_global_pages) noexcept {
    if (entry.kind != ModelKind::Generate || entry.chat_facade == nullptr) {
        return {0U, 0U};
    }
    const scheduler::EngineAvailability avail = entry.chat_facade->availability();
    uint32_t swa_cap = avail.available_swa_kv_blocks;
    uint32_t global_cap = avail.available_global_kv_blocks;
    constexpr uint64_t kBlocksPer2MiBPage = kVmmPageBytes / kKvSubBlock64KiB;
    if (swa_cap == 0U && planned_swa_pages > 0ULL) {
        swa_cap = clamp_u64_to_u32(planned_swa_pages * kBlocksPer2MiBPage);
    }
    if (global_cap == 0U && planned_global_pages > 0ULL) {
        global_cap = clamp_u64_to_u32(planned_global_pages * kBlocksPer2MiBPage);
    }
    return {swa_cap, global_cap};
}

void sync_residency_from_manager(const ModelResidencyManager* mgr,
                                 detail::LoadedModelEntry& entry) noexcept {
    if (mgr == nullptr) {
        return;
    }
    if (const std::optional<ResidencyModelInfo> rinfo = mgr->query(entry.model_id);
        rinfo.has_value()) {
        entry.residency = rinfo->residency;
        entry.mem.host.parked_bytes = rinfo->host_parked_bytes;
        entry.mem.host.mlocked_bytes = rinfo->host_mlocked_bytes;
        entry.mem.host.is_mlocked = rinfo->is_mlocked;
    }
}

[[nodiscard]] constexpr ModelLifecycleState
residency_to_settled_lifecycle(warp_residency_t residency) noexcept {
    return (residency == WARP_RESIDENCY_RAM_PARKED) ? ModelLifecycleState::RamParked
                                                    : ModelLifecycleState::VramActive;
}

[[nodiscard]] scheduler::SchedulerConfig
make_scheduler_config_from_plan(const LoadPlanOutcome& plan) noexcept {
    scheduler::SchedulerConfig cfg{};
    cfg.max_batch = static_cast<int>(plan.resolved.max_batch);
    cfg.max_context_tokens = static_cast<int>(plan.resolved.max_context_tokens);
    cfg.max_chunk_tokens = static_cast<int>(plan.resolved.max_chunk_tokens);
    cfg.eval_lm_head_micro_batch = static_cast<int>(plan.resolved.eval_lm_head_micro_batch);
    cfg.enable_prefix_cache = plan.resolved.prefix_cache_enabled;
    cfg.enable_cuda_graphs = plan.resolved.cuda_graphs_enabled;
    cfg.speculative = plan.resolved.speculative;
    cfg.vision_mode = plan.resolved.vision_mode;
    cfg.kv_codec = plan.resolved.kv_codec;
    cfg.ple_placement = plan.resolved.ple_placement;
    cfg.moe_vram_budget_bytes = plan.feasibility.vram_moe_budget_bytes;
    cfg.moe_max_pages = static_cast<size_t>(plan.planned_moe_pages);
    cfg.is_hybrid_elastic = (plan.resolved.profile == WARP_PROFILE_HYBRID_ELASTIC);
    return cfg;
}

[[nodiscard]] scheduler::SchedulerConfig
make_scheduler_config_from_entry(const detail::LoadedModelEntry& entry) noexcept {
    scheduler::SchedulerConfig cfg{};
    cfg.max_batch = static_cast<int>(entry.max_batch);
    cfg.max_context_tokens = static_cast<int>(entry.max_context_tokens);
    cfg.max_chunk_tokens = static_cast<int>(entry.max_chunk_tokens);
    cfg.eval_lm_head_micro_batch = static_cast<int>(entry.eval_lm_head_micro_batch);
    cfg.enable_prefix_cache = entry.active_config.prefix_cache_enabled;
    cfg.enable_cuda_graphs = entry.active_config.cuda_graphs_enabled;
    cfg.speculative = entry.active_config.speculative;
    cfg.vision_mode = entry.active_config.vision_mode;
    cfg.kv_codec = entry.active_config.kv_codec;
    cfg.ple_placement = entry.active_config.ple_placement;
    cfg.moe_vram_budget_bytes = entry.mem.moe.vram_budget_bytes;
    cfg.moe_max_pages = static_cast<size_t>(entry.planned_moe_pages);
    cfg.is_hybrid_elastic = (entry.active_config.profile == WARP_PROFILE_HYBRID_ELASTIC);
    return cfg;
}

[[nodiscard]] uint64_t compute_vram_scratch_bytes(const GovernorRuntimeBindings& bindings,
                                                  const warp_prober_result_t& prober) noexcept {
    if (bindings.scratch_arena != nullptr) {
        return bindings.scratch_arena->slab_bytes() +
               (static_cast<uint64_t>(bindings.scratch_arena->encoder_mapped_pages()) *
                kVmmPageBytes);
    }
    return prober.va_scratch_bytes;
}

void sync_admission_media_caps(detail::ModelAdmissionRecord& rec,
                               const detail::LoadedModelEntry& entry) noexcept {
    using enum ModelKind;
    if (entry.kind == Generate && entry.chat_facade != nullptr) {
        const scheduler::MediaCapabilities media_caps = entry.chat_facade->media_capabilities();
        rec.media.supports_vision.store(media_caps.vision.supported);
        rec.media.supports_audio.store(media_caps.audio.supported);
        rec.media.vision_side_multiple.store(media_caps.vision.side_multiple > 0U
                                                 ? media_caps.vision.side_multiple
                                                 : kDefaultVisionSideMultiple);
        rec.media.vision_max_tokens_per_image.store(media_caps.vision.max_tokens_per_image > 0U
                                                        ? media_caps.vision.max_tokens_per_image
                                                        : kDefaultVisionMaxTokensPerImage);
        rec.media.vision_media_embed_va_bytes.store(media_caps.vision.media_embed_va_bytes > 0ULL
                                                        ? media_caps.vision.media_embed_va_bytes
                                                        : kDefaultMediaEmbedVaBytes);
        rec.media.vision_is_causal.store(media_caps.vision.vision_is_causal);
    } else if (entry.kind == Embed && entry.embed_facade != nullptr) {
        const EmbedModelSpec es = entry.embed_facade->spec();
        rec.media.supports_vision.store(es.supports_vision &&
                                        es.vision_mode != WARP_VISION_MODE_DISABLED);
        rec.media.supports_audio.store(es.supports_audio &&
                                       es.audio_mode != WARP_AUDIO_MODE_DISABLED);
        rec.media.vision_side_multiple.store(kDefaultVisionSideMultiple);
        rec.media.vision_max_tokens_per_image.store(kDefaultVisionMaxTokensPerImage);
        rec.media.vision_media_embed_va_bytes.store(kDefaultMediaEmbedVaBytes);
        rec.media.vision_is_causal.store(false);
    } else {
        rec.media.supports_vision.store(false);
        rec.media.supports_audio.store(false);
        rec.media.vision_side_multiple.store(0U);
        rec.media.vision_max_tokens_per_image.store(0U);
        rec.media.vision_media_embed_va_bytes.store(0ULL);
        rec.media.vision_is_causal.store(false);
    }
}

void sync_admission_record_metadata(detail::ModelAdmissionRecord& rec,
                                    const detail::LoadedModelEntry& entry,
                                    int32_t vocab_size) noexcept {
    using enum ModelKind;
    rec.max_context_tokens.store(entry.max_context_tokens);
    rec.max_batch.store(entry.max_batch);
    rec.max_chunk_tokens.store(entry.max_chunk_tokens);
    rec.eval_lm_head_micro_batch.store(entry.eval_lm_head_micro_batch);
    rec.max_logits_rows.store(entry.max_logits_rows);
    rec.vocab_size.store(vocab_size);
    rec.embedding_dim.store(entry.embedding_dim);
    const bool is_gen = (entry.kind == Generate && entry.chat_facade != nullptr);
    const bool is_embed = (entry.kind == Embed && entry.embed_facade != nullptr);
    uint32_t hidden_sz = entry.spec.hidden_size;
    if (is_gen && entry.chat_facade->model_info().hidden_size > 0) {
        hidden_sz = static_cast<uint32_t>(entry.chat_facade->model_info().hidden_size);
    } else if (is_embed) {
        hidden_sz = entry.embed_facade->spec().hidden_size;
    }
    rec.hidden_size.store(hidden_sz);
    sync_admission_media_caps(rec, entry);
    if (entry.kind == Generate) {
        rec.store_geometry(compute_kv_admission_geometry(entry.spec, entry.max_chunk_tokens,
                                                         entry.active_config.kv_codec));
    } else {
        rec.store_geometry(detail::KvAdmissionGeometry{});
    }
}

[[nodiscard]] RegisteredModelRecord build_governor_record(const detail::LoadedModelEntry& entry,
                                                          ModelLifecycleState state,
                                                          uint64_t last_active_ns) {
    using enum ModelLifecycleState;
    RegisteredModelRecord rec{};
    rec.model_id = entry.model_id;
    rec.spec = entry.spec;
    rec.active_config = entry.active_config;
    rec.state = state;
    rec.parkable = entry.parkable;
    rec.in_flight_requests = (entry.admission != nullptr) ? entry.admission->slot.in_flight() : 0U;
    rec.last_active_ns = last_active_ns;
    rec.vram_weights_bytes = entry.mem.vram_weights_bytes;
    rec.moe.vram_budget_bytes = (state != RamParked) ? entry.mem.moe.vram_budget_bytes : 0ULL;
    rec.moe.vram_mapped_bytes = (state != RamParked) ? entry.mem.moe.vram_bytes : 0ULL;
    rec.moe.hot_experts = (state != RamParked) ? entry.mem.moe.hot_experts : 0U;
    rec.moe.total_experts = entry.mem.moe.total_experts;
    rec.vram_kv_budget_bytes = entry.mem.vram_kv_budget_bytes;
    if (entry.kind == ModelKind::Generate && entry.chat_facade != nullptr && state != RamParked) {
        const scheduler::EngineMemorySnapshot mem = entry.chat_facade->memory_snapshot();
        rec.vram_kv_mapped_bytes = mem.kv_swa_mapped_bytes + mem.kv_global_mapped_bytes;
    }
    rec.vram_gdn_bytes = (state != RamParked) ? entry.mem.vram_gdn_bytes : 0ULL;
    rec.vram_graphs_bytes = entry.mem.vram_graphs_bytes;
    rec.vision.vram_bytes = (state != RamParked) ? entry.mem.vision.vram_bytes : 0ULL;
    rec.audio.vram_bytes = (state != RamParked) ? entry.mem.audio.vram_bytes : 0ULL;
    rec.persistent_scratch_bytes = entry.mem.persistent_scratch_bytes;
    rec.vision.pinned_bytes = entry.mem.vision.pinned_bytes;
    rec.audio.pinned_bytes = entry.mem.audio.pinned_bytes;
    rec.host.pinned_ram_bytes = entry.mem.host.pinned_ram_bytes;
    rec.host.parked_bytes = entry.mem.host.parked_bytes;
    rec.host.mlocked_bytes = entry.mem.host.mlocked_bytes;
    rec.host.ram_bytes = entry.spec.weights.host_ram_bytes;
    rec.host.ple_bytes = entry.mem.host.ple_bytes;
    rec.host.is_mlocked = entry.mem.host.is_mlocked;
    return rec;
}

void clear_reactivation_state(const std::shared_ptr<detail::ModelAdmissionRecord>& rec) noexcept {
    if (rec == nullptr) {
        return;
    }
    const NoexceptMutexLock lock(rec->reactivate_mu);
    rec->reactivation_in_progress = false;
    rec->active_reactivation = {};
}

// GPU pinned staging backing over Phase 03's PinnedHostMemory::CudaPinned.
class CudaPinnedStagingBacking final : public StagingBacking {
  public:
    explicit CudaPinnedStagingBacking(uint64_t host_pinned_budget_bytes) noexcept
        : host_pinned_budget_bytes_(host_pinned_budget_bytes) {}

    ~CudaPinnedStagingBacking() noexcept override { release(); }

    CudaPinnedStagingBacking(const CudaPinnedStagingBacking&) = delete;
    CudaPinnedStagingBacking& operator=(const CudaPinnedStagingBacking&) = delete;
    CudaPinnedStagingBacking(CudaPinnedStagingBacking&&) = delete;
    CudaPinnedStagingBacking& operator=(CudaPinnedStagingBacking&&) = delete;

    [[nodiscard]] StagingBackingAllocation allocate(uint64_t size_bytes) noexcept override {
        release();
        if (size_bytes == 0ULL) {
            return StagingBackingAllocation{
                .data = nullptr,
                .size_bytes = 0ULL,
                .status = WARP_ERR_INVALID_ARG,
            };
        }
        try {
            PinnedHostMemory& mgr = PinnedHostMemory::global(host_pinned_budget_bytes_);
            PinnedHostMemory::ReserveOutcome outcome =
                mgr.reserve_unregistered(static_cast<size_t>(size_bytes));
            if (!outcome.ok()) {
                return StagingBackingAllocation{
                    .data = nullptr,
                    .size_bytes = 0ULL,
                    .status = (outcome.status != WARP_OK) ? outcome.status : WARP_ERR_INTERNAL,
                };
            }
            if (const Result<bool> pin_res =
                    outcome.block->pin_with_cuda(HostRegisterMode::Portable);
                !pin_res.ok()) {
                return StagingBackingAllocation{
                    .data = nullptr,
                    .size_bytes = 0ULL,
                    .status = WARP_ERR_CUDA,
                };
            }
            block_.emplace(std::move(*outcome.block));
            return StagingBackingAllocation{
                .data = block_->data(),
                .size_bytes = static_cast<uint64_t>(block_->logical_size()),
                .status = WARP_OK,
            };
        } catch (const std::bad_alloc&) {
            return StagingBackingAllocation{
                .data = nullptr,
                .size_bytes = 0ULL,
                .status = WARP_ERR_OUT_OF_MEMORY,
            };
        } catch (...) {
            return StagingBackingAllocation{
                .data = nullptr,
                .size_bytes = 0ULL,
                .status = WARP_ERR_INTERNAL,
            };
        }
    }

    void release() noexcept override { block_.reset(); }

    [[nodiscard]] std::unique_ptr<StagingBacking> create_sibling() const noexcept override {
        try {
            return std::make_unique<CudaPinnedStagingBacking>(host_pinned_budget_bytes_);
        } catch (...) {
            return nullptr;
        }
    }

  private:
    uint64_t host_pinned_budget_bytes_ = 0ULL;
    std::optional<PinnedHostMemory::CudaPinned> block_;
};

[[nodiscard]] ModelLoadOutcome load_pplx_decider_model(const warp_model_config_t& cfg,
                                                       const warp_prober_result_t& prober,
                                                       PipelineARuntime& runtime) {
    models::pplx_decider::PplxDecider4bOptions opts{};
    opts.model_path = cfg.model_path;
    opts.runtime = &runtime;
    opts.max_context_tokens =
        (cfg.max_context_tokens > 0U) ? cfg.max_context_tokens : kDefaultMaxContextTokens;
    opts.disable_cuda_graphs = (cfg.flags & WARP_MODEL_FLAG_DISABLE_CUDA_GRAPHS) != 0U;

    const uint64_t pinned_before =
        PinnedHostMemory::global(prober.max_pinned_ram_budget_bytes).active_pinned_bytes();
    Result<std::unique_ptr<ClassifyModelFacade>> engine_res =
        models::pplx_decider::create_pplx_decider_4b_engine(opts);
    if (!engine_res.ok()) {
        return ModelLoadOutcome::failure(WARP_ERR_CUDA, std::move(engine_res.error));
    }
    const uint64_t pinned_after =
        PinnedHostMemory::global(prober.max_pinned_ram_budget_bytes).active_pinned_bytes();
    const uint64_t spec_pinned = (*engine_res.value)->spec().pinned_ram_bytes;
    const uint64_t measured_pinned = sat_sub_u64(pinned_after, pinned_before);

    return ModelLoadOutcome{
        .facade = nullptr,
        .classify_facade = std::move(*engine_res.value),
        .embed_facade = nullptr,
        .vram_kv_budget_bytes = 0ULL,
        .pinned_ram_bytes = (spec_pinned > 0ULL) ? spec_pinned : measured_pinned,
        .status = WARP_OK,
        .error = {},
    };
}

template <typename CreateFn>
[[nodiscard]] ModelLoadOutcome run_pipe_a_generate_loader(const warp_prober_result_t& prober,
                                                          const CreateFn& create_engine) {
    const uint64_t pinned_before =
        PinnedHostMemory::global(prober.max_pinned_ram_budget_bytes).active_pinned_bytes();
    Result<std::unique_ptr<scheduler::PipeAEngineFacade>> engine_res = create_engine();
    if (!engine_res.ok()) {
        return ModelLoadOutcome::failure(WARP_ERR_CUDA, std::move(engine_res.error));
    }
    const uint64_t pinned_after =
        PinnedHostMemory::global(prober.max_pinned_ram_budget_bytes).active_pinned_bytes();

    const uint64_t kv_budget_bytes = (*engine_res.value)->memory_snapshot().kv_budget_bytes;
    return ModelLoadOutcome{
        .facade = std::move(*engine_res.value),
        .classify_facade = nullptr,
        .embed_facade = nullptr,
        .vram_kv_budget_bytes = kv_budget_bytes,
        .pinned_ram_bytes = sat_sub_u64(pinned_after, pinned_before),
        .status = WARP_OK,
        .error = {},
    };
}

template <typename OptionsT, typename CreateFn>
[[nodiscard]] ModelLoadOutcome
load_pipe_a_gemma4_model(const std::filesystem::path& model_path, const warp_model_config_t& cfg,
                         const scheduler::SchedulerConfig& sched_cfg,
                         const warp_prober_result_t& prober, PipelineARuntime& runtime,
                         const CreateFn& create_engine) {
    OptionsT opts{};
    opts.warp_path = model_path;
    opts.force_tied_bf16_lm_head = (cfg.flags & WARP_MODEL_FLAG_FORCE_TIED_BF16_LM_HEAD) != 0U;
    opts.scheduler = sched_cfg;
    opts.runtime = &runtime;
    return run_pipe_a_generate_loader(prober,
                                      [&opts, &create_engine] { return create_engine(opts); });
}

template <typename GetPipeBRuntimeFn>
[[nodiscard]] ModelLoadOutcome load_embedding_gemma2_model(const warp_model_config_t& cfg,
                                                           const warp_prober_result_t& prober,
                                                           GetPipeBRuntimeFn&& get_pipe_b_runtime) {
    Result<PipelineBRuntime*> rt_res = std::forward<GetPipeBRuntimeFn>(get_pipe_b_runtime)();
    if (!rt_res.ok() || *rt_res.value == nullptr) {
        return ModelLoadOutcome::failure(WARP_ERR_CUDA,
                                         rt_res.ok() ? std::string("PipelineBRuntime unavailable")
                                                     : std::move(rt_res.error));
    }

    models::embeddinggemma2::EmbeddingGemma2Options opts{};
    opts.model_path = cfg.model_path;
    opts.runtime = *rt_res.value;
    opts.max_context_tokens = (cfg.max_context_tokens > 0U) ? cfg.max_context_tokens : 2048U;
    opts.max_batch = (cfg.max_batch > 0U) ? cfg.max_batch : 64U;
    opts.vision_mode = static_cast<warp_vision_mode_t>(cfg.vision_mode);
    opts.audio_mode = static_cast<warp_audio_mode_t>(cfg.audio_mode);
    opts.disable_cuda_graphs = (cfg.flags & WARP_MODEL_FLAG_DISABLE_CUDA_GRAPHS) != 0U;

    const uint64_t pinned_before =
        PinnedHostMemory::global(prober.max_pinned_ram_budget_bytes).active_pinned_bytes();
    Result<std::unique_ptr<EmbedModelFacade>> engine_res =
        models::embeddinggemma2::create_embedding_gemma2_engine(opts);
    if (!engine_res.ok()) {
        return ModelLoadOutcome::failure(WARP_ERR_CUDA, std::move(engine_res.error));
    }
    const uint64_t pinned_after =
        PinnedHostMemory::global(prober.max_pinned_ram_budget_bytes).active_pinned_bytes();
    const uint64_t spec_pinned = (*engine_res.value)->spec().pinned_ram_bytes;
    const uint64_t measured_pinned = sat_sub_u64(pinned_after, pinned_before);

    return ModelLoadOutcome{
        .facade = nullptr,
        .classify_facade = nullptr,
        .embed_facade = std::move(*engine_res.value),
        .vram_kv_budget_bytes = 0ULL,
        .pinned_ram_bytes = (spec_pinned > 0ULL) ? spec_pinned : measured_pinned,
        .status = WARP_OK,
        .error = {},
    };
}

template <typename GetPipeBRuntimeFn>
[[nodiscard]] ModelLoadOutcome
default_model_loader(const warp_model_config_t& cfg, const scheduler::SchedulerConfig& sched_cfg,
                     const warp_prober_result_t& prober, PipelineARuntime& runtime,
                     GetPipeBRuntimeFn&& get_pipe_b_runtime) {
    const std::filesystem::path model_path(cfg.model_path);
    std::error_code ec;
    if (!std::filesystem::exists(model_path, ec) || ec) {
        return ModelLoadOutcome::failure(WARP_ERR_IO, "model path does not exist");
    }

    if (std::filesystem::is_directory(model_path, ec) && !ec) {
        const std::filesystem::path canon_cfg =
            std::filesystem::canonical(model_path / "config.json", ec);
        if (ec) {
            return ModelLoadOutcome::failure(WARP_ERR_IO, "model directory missing config.json");
        }
        const std::optional<std::string> cfg_text = read_small_regular_file(canon_cfg);
        if (!cfg_text.has_value()) {
            return ModelLoadOutcome::failure(WARP_ERR_IO, "model directory missing config.json");
        }
        const nlohmann::json parsed = nlohmann::json::parse(*cfg_text, nullptr, false);
        if (parsed.is_discarded() || !parsed.is_object()) {
            return ModelLoadOutcome::failure(WARP_ERR_FORMAT,
                                             "invalid config.json in model directory");
        }
        const auto type_it = parsed.find("model_type");
        if (type_it == parsed.end() || !type_it->is_string()) {
            return ModelLoadOutcome::failure(WARP_ERR_FORMAT,
                                             "config.json missing string model_type");
        }
        if (type_it->get_ref<const std::string&>() == "qwen3_5") {
            return load_pplx_decider_model(cfg, prober, runtime);
        }
        return ModelLoadOutcome::failure(WARP_ERR_UNSUPPORTED,
                                         "unsupported Safetensors directory model_type");
    }

    if (!std::filesystem::is_regular_file(model_path, ec) || ec) {
        return ModelLoadOutcome::failure(WARP_ERR_IO,
                                         "model path is neither a regular file nor a directory");
    }

    Result<WarpFile> opened = WarpFile::open(model_path);
    if (!opened.ok()) {
        return ModelLoadOutcome::failure(WARP_ERR_FORMAT, std::move(opened.error));
    }

    const uint32_t arch_id = opened.value->header().arch_id;
    if (!is_valid_warp_arch_id(arch_id)) {
        return ModelLoadOutcome::failure(WARP_ERR_FORMAT, "unknown .warp arch_id");
    }
    if (arch_id == static_cast<uint32_t>(WarpArchId::EMBEDDING_GEMMA2)) {
        return load_embedding_gemma2_model(cfg, prober,
                                           std::forward<GetPipeBRuntimeFn>(get_pipe_b_runtime));
    }
    if (arch_id == static_cast<uint32_t>(WarpArchId::QWEN3_5)) {
        return load_pplx_decider_model(cfg, prober, runtime);
    }
    if (arch_id == static_cast<uint32_t>(WarpArchId::GEMMA4)) {
        return load_pipe_a_gemma4_model<models::gemma4_26b::Gemma4_26bOptions>(
            model_path, cfg, sched_cfg, prober, runtime,
            [](const auto& opts) { return models::gemma4_26b::create_gemma4_26b_engine(opts); });
    }
    if (arch_id == static_cast<uint32_t>(WarpArchId::QWEN4EXP)) {
        models::qwen4_35b::Qwen4_35bOptions opts{};
        opts.warp_path = model_path;
        opts.scheduler = sched_cfg;
        opts.runtime = &runtime;
        return run_pipe_a_generate_loader(
            prober, [&opts] { return models::qwen4_35b::create_qwen4_35b_engine(opts); });
    }
    if (arch_id != static_cast<uint32_t>(WarpArchId::GEMMA4_UNIFIED)) {
        return ModelLoadOutcome::failure(WARP_ERR_UNSUPPORTED,
                                         "model architecture is not supported");
    }

    return load_pipe_a_gemma4_model<models::gemma4_12b::Gemma4_12bOptions>(
        model_path, cfg, sched_cfg, prober, runtime,
        [](const auto& opts) { return models::gemma4_12b::create_gemma4_12b_engine(opts); });
}

[[nodiscard]] sampling::ReasoningEffort to_reasoning_effort(uint32_t raw) noexcept {
    using enum sampling::ReasoningEffort;
    switch (raw) {
    case WARP_REASONING_EFFORT_LOW:
        return Low;
    case WARP_REASONING_EFFORT_MEDIUM:
        return Medium;
    case WARP_REASONING_EFFORT_HIGH:
        return High;
    case WARP_REASONING_EFFORT_XHIGH:
        return XHigh;
    case WARP_REASONING_EFFORT_NONE:
    default:
        return Default;
    }
}

[[nodiscard]] uint64_t compute_staging_pool_bytes(const warp_engine_options_t* opts,
                                                  const warp_prober_result_t& prober) noexcept {
    const uint64_t requested = (opts != nullptr && opts->staging_pool_bytes > 0ULL)
                                   ? opts->staging_pool_bytes
                                   : kDefaultStagingPoolBytes;
    const uint64_t quarter_budget = prober.max_pinned_ram_budget_bytes / 4ULL;
    if (quarter_budget == 0ULL) {
        return requested;
    }
    return std::min(requested, quarter_budget);
}

[[nodiscard]] uint64_t compute_staging_max_pool_bytes(const warp_engine_options_t* opts,
                                                      const warp_prober_result_t& prober,
                                                      uint64_t pool_bytes) noexcept {
    if (opts != nullptr && opts->staging_pool_bytes > 0ULL) {
        return pool_bytes;
    }
    constexpr uint64_t kMaxAutoStagingPoolBytes = 256ULL * kMiB;
    const uint64_t quarter_budget = prober.max_pinned_ram_budget_bytes / 4ULL;
    if (quarter_budget == 0ULL) {
        return std::max(pool_bytes, kMaxAutoStagingPoolBytes);
    }
    return std::max(pool_bytes, std::min(kMaxAutoStagingPoolBytes, quarter_budget));
}

void free_matcher_if_present(LlgMatcher*& matcher) noexcept {
    if (matcher != nullptr) {
        llg_free_matcher(matcher);
        matcher = nullptr;
    }
}

[[nodiscard]] bool is_structural_control(ControlCommandKind kind) noexcept {
    using enum ControlCommandKind;
    return kind == CacheClear || kind == ModelLoad || kind == SetResidency ||
           kind == ExecuteParkingPlan;
}

void complete_command(const ControlCommand& cmd, warp_status_t status) {
    if (cmd.completion != nullptr) {
        cmd.completion->set_value(status);
    }
}

void cancel_command_completion(const ControlCommand& cmd) noexcept {
    if (cmd.kind == ControlCommandKind::SetResidency &&
        cmd.target_residency == WARP_RESIDENCY_VRAM_ACTIVE && cmd.payload != nullptr) {
        auto rec = std::static_pointer_cast<detail::ModelAdmissionRecord>(cmd.payload);
        clear_reactivation_state(rec);
    }
    if (cmd.kind == ControlCommandKind::ModelLoad && cmd.payload != nullptr) {
        auto load_payload = std::static_pointer_cast<detail::ModelLoadPayload>(cmd.payload);
        load_payload->pipe_b_install.reset();
    }
    if (cmd.completion != nullptr) {
        try {
            cmd.completion->set_value(WARP_ERR_CANCELLED);
        } catch (const std::future_error& ex) {
            record_last_error(ex.what());
        }
    }
}

[[nodiscard]] warp_event_t make_terminal_event(uint64_t request_id, warp_status_t status,
                                               warp_event_kind_t kind,
                                               warp_finish_reason_t reason) noexcept {
    warp_event_t ev{};
    ev.request_id = request_id;
    ev.timestamp_ns = monotonic_ns();
    ev.token_id = -1;
    ev.status = static_cast<uint32_t>(status);
    ev.flags = WARP_EVENT_FLAG_FINISHED;
    ev.event_kind = static_cast<uint8_t>(kind);
    ev.output_slab_kind = static_cast<uint8_t>(WARP_SLAB_NONE);
    ev.reasoning_phase = static_cast<uint8_t>(WARP_PHASE_ANSWER);
    ev.finish_reason = static_cast<uint8_t>(reason);
    return ev;
}

[[nodiscard]] bool prompt_is_inside_staging_lease(const warp_request_t& req,
                                                  const StagingLeaseView& lease) noexcept {
    if (lease.data == nullptr || req.prompt_tokens == nullptr || req.prompt_token_count == 0U) {
        return false;
    }
    const uint64_t byte_len = static_cast<uint64_t>(req.prompt_token_count) * sizeof(int32_t);
    const auto base = std::bit_cast<uintptr_t>(lease.data);
    const auto ptr = std::bit_cast<uintptr_t>(req.prompt_tokens);
    if (ptr < base) {
        return false;
    }
    const auto offset = static_cast<uint64_t>(ptr - base);
    if ((offset % alignof(int32_t)) != 0U) {
        return false;
    }
    return offset <= lease.capacity_bytes && byte_len <= (lease.capacity_bytes - offset);
}

void populate_generation_request(const warp_request_t& req, scheduler::GenerationRequest& gen,
                                 bool staged_zero_copy) {
    gen.request_id = req.request_id;
    if (staged_zero_copy) {
        gen.prompt_tokens_view =
            std::span<const int32_t>(req.prompt_tokens, req.prompt_token_count);
    } else {
        gen.prompt_tokens.assign(req.prompt_tokens, req.prompt_tokens + req.prompt_token_count);
    }
    gen.max_new_tokens = static_cast<int32_t>(req.max_new_tokens);
    gen.sampling.temperature = req.temperature;
    gen.sampling.top_k = req.top_k;
    gen.sampling.top_p = (req.top_p == 0.0F) ? 1.0F : req.top_p;
    gen.sampling.min_p = req.min_p;
    gen.sampling.seed = req.seed;
    gen.sampling.top_logprobs = req.top_logprobs;
    if (req.logit_bias_count > 0U) {
        gen.sampling.logit_bias.reserve(req.logit_bias_count);
        for (uint32_t i = 0U; i < req.logit_bias_count; ++i) {
            gen.sampling.logit_bias.push_back(sampling::LogitBiasEntry{
                .token_id = req.logit_biases[i].token_id,
                .bias = req.logit_biases[i].bias,
            });
        }
    }
    gen.reasoning.enable_thinking = (req.flags & WARP_REQ_FLAG_ENABLE_THINKING) != 0U;
    gen.reasoning.reasoning_effort = to_reasoning_effort(req.reasoning_effort);
    gen.reasoning.reasoning_budget_tokens = req.reasoning_budget_tokens;
    gen.reasoning.answer_room = req.answer_room;
    gen.reasoning.soft_stop_tokens = req.soft_stop_tokens;
    gen.reasoning.thinking_loop_tokens = req.thinking_loop_tokens;
    gen.reasoning.prompt_opens_thought = (req.flags & WARP_REQ_FLAG_PROMPT_OPENS_THOUGHT) != 0U;
    gen.grammar_after_thought = (req.flags & WARP_REQ_FLAG_GRAMMAR_AFTER_THOUGHT) != 0U;
    gen.grammar_lazy_tool_trigger = (req.flags & WARP_REQ_FLAG_GRAMMAR_LAZY_TOOL_TRIGGER) != 0U;
}

[[nodiscard]] bool validate_prompt_tokens(std::span<const int32_t> tokens, uint32_t max_context,
                                          int32_t vocab_size) noexcept {
    if (tokens.size() > max_context) {
        return false;
    }
    return std::ranges::all_of(tokens,
                               [vocab_size](int32_t tok) { return tok >= 0 && tok < vocab_size; });
}

[[nodiscard]] bool validate_logit_biases(std::span<const warp_logit_bias_t> biases,
                                         int32_t vocab_size) noexcept {
    return std::ranges::all_of(biases, [vocab_size](const warp_logit_bias_t& lb) {
        return lb.token_id >= 0 && lb.token_id < vocab_size && std::isfinite(lb.bias);
    });
}

[[nodiscard]] bool extract_staged_i32_span(const StagingLeaseView& lease, uint32_t byte_offset,
                                           uint64_t elem_count,
                                           std::span<const int32_t>& out) noexcept {
    if (lease.data == nullptr || byte_offset < sizeof(warp_classify_payload_header_t) ||
        (std::bit_cast<uintptr_t>(lease.data) % alignof(int32_t)) != 0U ||
        (byte_offset % alignof(int32_t)) != 0U) {
        return false;
    }
    if (elem_count > (std::numeric_limits<uint64_t>::max() / sizeof(int32_t))) {
        return false;
    }
    if (const uint64_t byte_len = elem_count * sizeof(int32_t);
        static_cast<uint64_t>(byte_offset) > lease.capacity_bytes ||
        byte_len > (lease.capacity_bytes - static_cast<uint64_t>(byte_offset))) {
        return false;
    }
    static_assert(alignof(int32_t) == sizeof(int32_t));
    const auto* base_i32 = static_cast<const int32_t*>(lease.data);
    out = std::span<const int32_t>(base_i32 + (byte_offset / sizeof(int32_t)),
                                   static_cast<size_t>(elem_count));
    return true;
}

[[nodiscard]] bool validate_classify_markers(std::span<const int32_t> markers,
                                             int32_t total_tokens) noexcept {
    int32_t prev = -1;
    for (const int32_t m : markers) {
        if (m < 0 || m >= total_tokens || m <= prev) {
            return false;
        }
        prev = m;
    }
    return true;
}

[[nodiscard]] bool validate_separate_classify_layout(const warp_classify_payload_header_t& hdr,
                                                     ClassifyRunInput& parsed,
                                                     uint32_t max_context_tokens,
                                                     int32_t total_tokens_i32) noexcept {
    if (hdr.num_segments != 0U || hdr.seg_lengths_byte_offset != 0U || parsed.seq_offsets[0] != 0) {
        return false;
    }
    for (uint32_t i = 0U; i < hdr.num_seqs_or_units; ++i) {
        const int32_t start = parsed.seq_offsets[i];
        const int32_t end = parsed.seq_offsets[i + 1U];
        if (end <= start || std::cmp_greater(end - start, max_context_tokens)) {
            return false;
        }
    }
    if (parsed.seq_offsets[hdr.num_seqs_or_units] != total_tokens_i32) {
        return false;
    }
    parsed.seg_lengths = {};
    return true;
}

[[nodiscard]] bool validate_isolated_classify_layout(const warp_classify_payload_header_t& hdr,
                                                     const StagingLeaseView& lease,
                                                     ClassifyRunInput& parsed,
                                                     uint32_t max_context_tokens) noexcept {
    if (hdr.num_segments <= hdr.num_seqs_or_units || hdr.num_segments > kMaxI32 ||
        !extract_staged_i32_span(lease, hdr.seg_lengths_byte_offset, hdr.num_segments,
                                 parsed.seg_lengths) ||
        parsed.seq_offsets[0] != 0) {
        return false;
    }
    const auto num_segments_i32 = static_cast<int32_t>(hdr.num_segments);
    uint64_t total_seg_tokens = 0ULL;
    for (uint32_t u = 0U; u < hdr.num_seqs_or_units; ++u) {
        const int32_t seg_begin = parsed.seq_offsets[u];
        const int32_t seg_end = parsed.seq_offsets[u + 1U];
        if (seg_begin < 0 || seg_end <= seg_begin || (seg_end - seg_begin) < 2 ||
            seg_end > num_segments_i32) {
            return false;
        }
        uint64_t unit_tokens = 0ULL;
        for (int32_t s = seg_begin; s < seg_end; ++s) {
            const int32_t slen = parsed.seg_lengths[static_cast<size_t>(s)];
            if (slen <= 0) {
                return false;
            }
            unit_tokens += static_cast<uint64_t>(slen);
        }
        if (unit_tokens > static_cast<uint64_t>(max_context_tokens)) {
            return false;
        }
        total_seg_tokens += unit_tokens;
    }
    return parsed.seq_offsets[hdr.num_seqs_or_units] == num_segments_i32 &&
           total_seg_tokens == static_cast<uint64_t>(hdr.total_tokens);
}

// Validates the binary classify payload header and its staged int32 arrays before worker dispatch.
[[nodiscard]] warp_status_t validate_classify_payload(const warp_request_t& req,
                                                      const StagingLeaseView& lease,
                                                      uint32_t max_context_tokens,
                                                      int32_t vocab_size,
                                                      ClassifyRunInput& out) noexcept {
    if (lease.data == nullptr || lease.capacity_bytes < sizeof(warp_classify_payload_header_t) ||
        (std::bit_cast<uintptr_t>(lease.data) % alignof(int32_t)) != 0U) {
        return WARP_ERR_INVALID_ARG;
    }

    warp_classify_payload_header_t hdr{};
    std::memcpy(&hdr, lease.data, sizeof(hdr));
    if (hdr.struct_size != sizeof(warp_classify_payload_header_t) ||
        hdr.magic != WARP_CLASSIFY_PAYLOAD_MAGIC || hdr.reserved != 0U) {
        return WARP_ERR_INVALID_ARG;
    }
    if (hdr.mode != static_cast<uint32_t>(WARP_CLASSIFY_MODE_SEPARATE) &&
        hdr.mode != static_cast<uint32_t>(WARP_CLASSIFY_MODE_ISOLATED)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (hdr.total_tokens == 0U || hdr.total_tokens > kMaxI32 ||
        hdr.total_tokens > max_context_tokens || hdr.num_questions == 0U ||
        hdr.num_questions > kMaxI32 || hdr.num_seqs_or_units == 0U ||
        hdr.num_seqs_or_units >= kMaxI32) {
        return WARP_ERR_INVALID_ARG;
    }
    if (req.prompt_token_count != 0U && req.prompt_token_count != hdr.total_tokens) {
        return WARP_ERR_INVALID_ARG;
    }

    ClassifyRunInput parsed{};
    parsed.mode = static_cast<warp_classify_mode_t>(hdr.mode);
    if (!extract_staged_i32_span(lease, hdr.tokens_byte_offset, hdr.total_tokens, parsed.tokens) ||
        !extract_staged_i32_span(lease, hdr.seq_offsets_byte_offset,
                                 static_cast<uint64_t>(hdr.num_seqs_or_units) + 1ULL,
                                 parsed.seq_offsets) ||
        !extract_staged_i32_span(lease, hdr.markers_byte_offset, hdr.num_questions,
                                 parsed.markers)) {
        return WARP_ERR_INVALID_ARG;
    }

    for (const int32_t tok : parsed.tokens) {
        if (tok < 0 || tok >= vocab_size) {
            return WARP_ERR_INVALID_ARG;
        }
    }

    const auto total_tokens_i32 = static_cast<int32_t>(hdr.total_tokens);
    if (!validate_classify_markers(parsed.markers, total_tokens_i32)) {
        return WARP_ERR_INVALID_ARG;
    }

    if (const bool layout_ok =
            (parsed.mode == WARP_CLASSIFY_MODE_SEPARATE)
                ? validate_separate_classify_layout(hdr, parsed, max_context_tokens,
                                                    total_tokens_i32)
                : validate_isolated_classify_layout(hdr, lease, parsed, max_context_tokens);
        !layout_ok) {
        return WARP_ERR_INVALID_ARG;
    }

    out = parsed;
    return WARP_OK;
}

void release_lease_once(StagingLeasePool& pool,
                        const std::shared_ptr<std::atomic<uint64_t>>& shared_lease,
                        uint64_t& raw_handle) noexcept {
    if (shared_lease != nullptr) {
        const uint64_t h = shared_lease->exchange(kInvalidHandle);
        raw_handle = kInvalidHandle;
        if (h != kInvalidHandle) {
            (void)pool.release_from_engine(h);
        }
        return;
    }
    if (raw_handle != kInvalidHandle) {
        const uint64_t h = std::exchange(raw_handle, kInvalidHandle);
        (void)pool.release_from_engine(h);
    }
}

[[nodiscard]] warp_status_t validate_multimodal_header(const warp_request_t& req,
                                                       const StagingLeaseView& lease,
                                                       warp_media_payload_header_t& out_hdr,
                                                       uint64_t& out_items_end) noexcept {
    if (lease.data == nullptr || lease.capacity_bytes < sizeof(warp_media_payload_header_t) ||
        (std::bit_cast<uintptr_t>(lease.data) % alignof(warp_media_payload_header_t)) != 0U) {
        return WARP_ERR_INVALID_ARG;
    }

    std::memcpy(&out_hdr, lease.data, sizeof(out_hdr));
    if (out_hdr.struct_size != sizeof(warp_media_payload_header_t) ||
        out_hdr.magic != WARP_MEDIA_PAYLOAD_MAGIC || out_hdr.token_count == 0U ||
        out_hdr.token_count != req.prompt_token_count || out_hdr.item_count == 0U ||
        out_hdr.item_count > scheduler::kMaxMultimodalSpans ||
        out_hdr.tokens_byte_offset != sizeof(warp_media_payload_header_t) ||
        out_hdr.total_payload_bytes > lease.capacity_bytes) {
        return WARP_ERR_INVALID_ARG;
    }

    const auto* const lease_bytes = static_cast<const std::byte*>(lease.data);
    if (const auto expected_tokens_ptr =
            std::bit_cast<uintptr_t>(lease_bytes + out_hdr.tokens_byte_offset);
        std::bit_cast<uintptr_t>(req.prompt_tokens) != expected_tokens_ptr) {
        return WARP_ERR_INVALID_ARG;
    }

    uint64_t tokens_bytes = 0ULL;
    uint64_t tokens_end = 0ULL;
    uint64_t expected_items_off = 0ULL;
    if (uint64_t items_bytes = 0ULL;
        !checked_mul_u64(static_cast<uint64_t>(out_hdr.token_count), sizeof(int32_t),
                         tokens_bytes) ||
        !checked_add_u64(static_cast<uint64_t>(out_hdr.tokens_byte_offset), tokens_bytes,
                         tokens_end) ||
        !checked_align_up_pow2(tokens_end, static_cast<uint64_t>(alignof(warp_media_item_desc_t)),
                               expected_items_off) ||
        out_hdr.items_byte_offset != expected_items_off ||
        !checked_mul_u64(static_cast<uint64_t>(out_hdr.item_count), sizeof(warp_media_item_desc_t),
                         items_bytes) ||
        !checked_add_u64(static_cast<uint64_t>(out_hdr.items_byte_offset), items_bytes,
                         out_items_end) ||
        out_items_end > out_hdr.total_payload_bytes) {
        return WARP_ERR_INVALID_ARG;
    }
    return WARP_OK;
}

struct MultimodalValidationLimits {
    uint32_t max_context_tokens = 0U;
    uint32_t max_chunk_tokens = 0U;
    uint32_t hidden_size = 0U;
    uint32_t vision_side_multiple = 0U;
    uint32_t vision_max_tokens_per_image = 0U;
    uint64_t vision_media_embed_va_bytes = 0ULL;
    bool supports_vision = false;
    bool supports_audio = false;
    bool vision_is_causal = false;
};

struct ImageValidationLimits {
    uint32_t max_chunk_tokens = 0U;
    uint32_t side_multiple = 0U;
    uint32_t max_tokens_per_image = 0U;
    bool supports_vision = false;
    bool vision_is_causal = false;
};

[[nodiscard]] warp_status_t validate_image_rgb8_desc(const warp_media_item_desc_t& desc,
                                                     const ImageValidationLimits& limits) noexcept {
    if (!limits.supports_vision) {
        return WARP_ERR_UNSUPPORTED;
    }
    if (limits.side_multiple == 0U || limits.max_tokens_per_image == 0U ||
        desc.token_count > limits.max_tokens_per_image ||
        (!limits.vision_is_causal && limits.max_chunk_tokens > 0U &&
         desc.token_count > limits.max_chunk_tokens)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (uint64_t expected_soft_tokens = 0ULL;
        desc.dim0 == 0U || desc.dim1 == 0U || desc.dim2 != 3U ||
        (desc.dim0 % limits.side_multiple) != 0U || (desc.dim1 % limits.side_multiple) != 0U ||
        !checked_mul_u64(desc.dim0 / limits.side_multiple, desc.dim1 / limits.side_multiple,
                         expected_soft_tokens) ||
        expected_soft_tokens != desc.token_count) {
        return WARP_ERR_INVALID_ARG;
    }
    uint64_t hw = 0ULL;
    if (!checked_mul_u64(desc.dim0, desc.dim1, hw)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (uint64_t expected_bytes = 0ULL;
        !checked_mul_u64(hw, desc.dim2, expected_bytes) || desc.byte_length != expected_bytes) {
        return WARP_ERR_INVALID_ARG;
    }
    return WARP_OK;
}

[[nodiscard]] warp_status_t validate_audio_pcm16k_desc(const warp_media_item_desc_t& desc,
                                                       uint32_t max_context_tokens,
                                                       bool supports_audio) noexcept {
    if (!supports_audio) {
        return WARP_ERR_UNSUPPORTED;
    }
    if (desc.dim0 == 0U || desc.dim0 > scheduler::kMaxAudioPcm16kSamples || desc.dim1 != 1U ||
        desc.dim2 != static_cast<uint32_t>(sizeof(float)) ||
        (max_context_tokens > 0U && desc.token_count > max_context_tokens)) {
        return WARP_ERR_INVALID_ARG;
    }
    const uint64_t expected_soft_tokens =
        (static_cast<uint64_t>(desc.dim0) +
         static_cast<uint64_t>(scheduler::kAudioPcm16kSamplesPerToken) - 1ULL) /
        static_cast<uint64_t>(scheduler::kAudioPcm16kSamplesPerToken);
    if (uint64_t expected_bytes = 0ULL;
        desc.token_count != expected_soft_tokens ||
        !checked_mul_u64(desc.dim0, sizeof(float), expected_bytes) ||
        desc.byte_length != expected_bytes) {
        return WARP_ERR_INVALID_ARG;
    }
    return WARP_OK;
}

[[nodiscard]] warp_status_t validate_multimodal_item_desc(const warp_media_item_desc_t& desc,
                                                          const warp_media_payload_header_t& hdr,
                                                          const MultimodalValidationLimits& limits,
                                                          uint64_t items_end,
                                                          uint64_t& prev_tok_end,
                                                          uint64_t& total_soft_tokens) noexcept {
    uint64_t tok_end = 0ULL;
    if (desc.token_count == 0U || desc.token_offset > kMaxI32 || desc.token_count > kMaxI32 ||
        !checked_add_u64(desc.token_offset, desc.token_count, tok_end) ||
        tok_end > hdr.token_count || desc.token_offset < prev_tok_end) {
        return WARP_ERR_INVALID_ARG;
    }

    warp_status_t kind_st = WARP_ERR_INVALID_ARG;
    if (desc.kind == static_cast<uint32_t>(WARP_MEDIA_IMAGE_RGB8)) {
        kind_st = validate_image_rgb8_desc(
            desc, ImageValidationLimits{
                      .max_chunk_tokens = limits.max_chunk_tokens,
                      .side_multiple = limits.vision_side_multiple,
                      .max_tokens_per_image = limits.vision_max_tokens_per_image,
                      .supports_vision = limits.supports_vision,
                      .vision_is_causal = limits.vision_is_causal,
                  });
    } else if (desc.kind == static_cast<uint32_t>(WARP_MEDIA_AUDIO_PCM16K)) {
        kind_st =
            validate_audio_pcm16k_desc(desc, limits.max_context_tokens, limits.supports_audio);
    } else if (desc.kind == static_cast<uint32_t>(WARP_MEDIA_AUDIO_MEL128)) {
        kind_st = WARP_ERR_UNSUPPORTED;
    }
    if (kind_st != WARP_OK) {
        return kind_st;
    }

    if (uint64_t byte_end = 0ULL;
        (desc.byte_offset % 64ULL) != 0ULL || desc.byte_offset < items_end ||
        !checked_add_u64(desc.byte_offset, desc.byte_length, byte_end) ||
        byte_end > hdr.total_payload_bytes ||
        !checked_add_u64(total_soft_tokens, desc.token_count, total_soft_tokens)) {
        return WARP_ERR_INVALID_ARG;
    }

    prev_tok_end = tok_end;
    return WARP_OK;
}

// Validates a staged multimodal payload header, item spans, and media embedding VA capacity.
[[nodiscard]] warp_status_t
validate_multimodal_payload(const warp_request_t& req, const StagingLeaseView& lease,
                            const MultimodalValidationLimits& limits,
                            std::vector<scheduler::MediaSpanDesc>& out_spans) {
    out_spans.clear();
    warp_media_payload_header_t hdr{};
    uint64_t items_end = 0ULL;
    if (const warp_status_t st = validate_multimodal_header(req, lease, hdr, items_end);
        st != WARP_OK) {
        return st;
    }

    const auto* const lease_bytes = static_cast<const std::byte*>(lease.data);
    out_spans.reserve(hdr.item_count);
    uint64_t prev_tok_end = 0ULL;
    uint64_t total_soft_tokens = 0ULL;
    for (uint32_t i = 0U; i < hdr.item_count; ++i) {
        warp_media_item_desc_t desc{};
        const uint64_t desc_off = static_cast<uint64_t>(hdr.items_byte_offset) +
                                  (static_cast<uint64_t>(i) * sizeof(warp_media_item_desc_t));
        std::memcpy(&desc, lease_bytes + desc_off, sizeof(desc));

        if (const warp_status_t item_st = validate_multimodal_item_desc(
                desc, hdr, limits, items_end, prev_tok_end, total_soft_tokens);
            item_st != WARP_OK) {
            out_spans.clear();
            return item_st;
        }
        out_spans.push_back(scheduler::MediaSpanDesc{
            .kind = desc.kind,
            .token_offset = static_cast<int32_t>(desc.token_offset),
            .token_count = static_cast<int32_t>(desc.token_count),
            .dim0 = desc.dim0,
            .dim1 = desc.dim1,
            .dim2 = desc.dim2,
            .host_bytes = lease_bytes + desc.byte_offset,
            .byte_length = static_cast<size_t>(desc.byte_length),
            .content_hash_lo = desc.content_hash_lo,
            .content_hash_hi = desc.content_hash_hi,
        });
    }

    uint64_t embed_elems = 0ULL;
    if (limits.hidden_size == 0U ||
        !checked_mul_u64(total_soft_tokens, limits.hidden_size, embed_elems)) {
        out_spans.clear();
        return WARP_ERR_INVALID_ARG;
    }
    if (uint64_t embed_bytes = 0ULL; !checked_mul_u64(embed_elems, sizeof(uint16_t), embed_bytes) ||
                                     limits.vision_media_embed_va_bytes == 0ULL ||
                                     embed_bytes > limits.vision_media_embed_va_bytes) {
        out_spans.clear();
        return WARP_ERR_INVALID_ARG;
    }
    return WARP_OK;
}

[[nodiscard]] warp_status_t validate_audio_mel128_desc(const warp_media_item_desc_t& desc,
                                                       bool supports_audio) noexcept {
    constexpr uint32_t kMaxMelFrames = 2999U;
    constexpr uint32_t kMelBins = 128U;
    if (!supports_audio) {
        return WARP_ERR_UNSUPPORTED;
    }
    if (desc.dim0 == 0U || desc.dim0 > kMaxMelFrames || desc.dim1 != kMelBins ||
        desc.dim2 != static_cast<uint32_t>(sizeof(float))) {
        return WARP_ERR_INVALID_ARG;
    }
    if (uint64_t expected_bytes = 0ULL;
        desc.token_count != ((desc.dim0 + 3U) / 4U) ||
        !checked_mul_u64(static_cast<uint64_t>(desc.dim0) * kMelBins, sizeof(float),
                         expected_bytes) ||
        desc.byte_length != expected_bytes) {
        return WARP_ERR_INVALID_ARG;
    }
    return WARP_OK;
}

template <typename T>
[[nodiscard]] bool extract_embed_staged_span(const StagingLeaseView& lease,
                                             uint64_t total_payload_bytes, uint32_t byte_offset,
                                             uint64_t elem_count, std::span<const T>& out,
                                             uint64_t* out_end = nullptr) noexcept {
    static_assert(std::is_trivially_copyable_v<T> && alignof(T) == sizeof(T));
    if (lease.data == nullptr || byte_offset < sizeof(warp_embed_payload_header_t) ||
        (std::bit_cast<uintptr_t>(lease.data) % alignof(T)) != 0U ||
        (byte_offset % alignof(T)) != 0U) {
        return false;
    }
    uint64_t byte_len = 0ULL;
    uint64_t byte_end = 0ULL;
    if (!checked_mul_u64(elem_count, sizeof(T), byte_len) ||
        !checked_add_u64(byte_offset, byte_len, byte_end) || byte_end > total_payload_bytes) {
        return false;
    }
    const auto* base = static_cast<const T*>(lease.data);
    out = std::span(base + (byte_offset / sizeof(T)), static_cast<size_t>(elem_count));
    if (out_end != nullptr) {
        *out_end = byte_end;
    }
    return true;
}

[[nodiscard]] bool validate_embed_token_sequences(std::span<const int32_t> tokens,
                                                  std::span<const uint32_t> seq_offsets,
                                                  uint32_t batch_size, uint32_t total_tokens,
                                                  uint32_t max_ctx, int32_t vocab_size) noexcept {
    if (vocab_size > 0 && !std::ranges::all_of(tokens, [vocab_size](int32_t tok) {
            return tok >= 0 && tok < vocab_size;
        })) {
        return false;
    }
    if (seq_offsets[0] != 0U || seq_offsets[batch_size] != total_tokens) {
        return false;
    }
    for (uint32_t b = 0U; b < batch_size; ++b) {
        const uint32_t start = seq_offsets[b];
        const uint32_t end = seq_offsets[b + 1U];
        if (end <= start || (max_ctx > 0U && (end - start) > max_ctx)) {
            return false;
        }
    }
    return true;
}

struct EmbedMediaPayloadCtx {
    uint64_t min_media_offset = 0ULL;
    uint64_t total_payload_bytes = 0ULL;
    uint32_t vision_side_multiple = 0U;
    uint32_t vision_max_tokens_per_image = 0U;
    bool supports_vision = false;
    bool supports_audio = false;
    const std::byte* base_bytes = nullptr;
};

[[nodiscard]] warp_status_t validate_embed_media_item(const warp_media_item_desc_t& desc,
                                                      uint32_t seq_idx, uint32_t seq_len,
                                                      const EmbedMediaPayloadCtx& ctx,
                                                      uint32_t& prev_end,
                                                      EmbedMediaSpan& out_span) noexcept {
    uint64_t tok_end = 0ULL;
    if (desc.token_count == 0U || !checked_add_u64(desc.token_offset, desc.token_count, tok_end) ||
        tok_end > seq_len || desc.token_offset < prev_end) {
        return WARP_ERR_INVALID_ARG;
    }

    warp_status_t kind_st = WARP_ERR_INVALID_ARG;
    if (desc.kind == static_cast<uint32_t>(WARP_MEDIA_IMAGE_RGB8)) {
        kind_st = validate_image_rgb8_desc(
            desc, ImageValidationLimits{
                      .max_chunk_tokens = 0U,
                      .side_multiple = ctx.vision_side_multiple,
                      .max_tokens_per_image = ctx.vision_max_tokens_per_image,
                      .supports_vision = ctx.supports_vision,
                      .vision_is_causal = false,
                  });
    } else if (desc.kind == static_cast<uint32_t>(WARP_MEDIA_AUDIO_MEL128)) {
        kind_st = validate_audio_mel128_desc(desc, ctx.supports_audio);
    } else if (desc.kind == static_cast<uint32_t>(WARP_MEDIA_AUDIO_PCM16K)) {
        kind_st = WARP_ERR_UNSUPPORTED;
    }
    if (kind_st != WARP_OK) {
        return kind_st;
    }

    if (uint64_t byte_end = 0ULL; (desc.byte_offset % 64ULL) != 0ULL ||
                                  desc.byte_offset < ctx.min_media_offset ||
                                  !checked_add_u64(desc.byte_offset, desc.byte_length, byte_end) ||
                                  byte_end > ctx.total_payload_bytes) {
        return WARP_ERR_INVALID_ARG;
    }

    prev_end = static_cast<uint32_t>(tok_end);
    out_span = EmbedMediaSpan{
        .kind = static_cast<warp_media_kind_t>(desc.kind),
        .seq_index = seq_idx,
        .token_offset = desc.token_offset,
        .token_count = desc.token_count,
        .dim0 = desc.dim0,
        .dim1 = desc.dim1,
        .dim2 = desc.dim2,
        .host_bytes =
            std::span(ctx.base_bytes + desc.byte_offset, static_cast<size_t>(desc.byte_length)),
    };
    return WARP_OK;
}

// Validates optional multimodal media item descriptors and raw payload ranges inside a staged
// Pipeline B embed lease, ensuring strictly non-overlapping per-sequence token spans.
[[nodiscard]] warp_status_t validate_embed_media_items(const warp_embed_payload_header_t& hdr,
                                                       const StagingLeaseView& lease,
                                                       const detail::ModelAdmissionRecord& rec,
                                                       std::span<const uint32_t> seq_offsets,
                                                       std::vector<EmbedMediaSpan>& out_spans) {
    if (hdr.item_count == 0U) {
        return (hdr.items_byte_offset == 0U && hdr.item_seq_indices_byte_offset == 0U)
                   ? WARP_OK
                   : WARP_ERR_INVALID_ARG;
    }
    if (hdr.item_count > scheduler::kMaxMultimodalSpans) {
        return WARP_ERR_INVALID_ARG;
    }

    uint64_t items_bytes = 0ULL;
    uint64_t items_end = 0ULL;
    uint64_t seq_idx_end = 0ULL;
    std::span<const uint32_t> item_seq_indices;
    if (hdr.items_byte_offset < sizeof(warp_embed_payload_header_t) ||
        (hdr.items_byte_offset % alignof(warp_media_item_desc_t)) != 0U ||
        !checked_mul_u64(hdr.item_count, sizeof(warp_media_item_desc_t), items_bytes) ||
        !checked_add_u64(hdr.items_byte_offset, items_bytes, items_end) ||
        items_end > hdr.total_payload_bytes ||
        !extract_embed_staged_span(lease, hdr.total_payload_bytes, hdr.item_seq_indices_byte_offset,
                                   hdr.item_count, item_seq_indices, &seq_idx_end)) {
        return WARP_ERR_INVALID_ARG;
    }

    const auto* const base_bytes = static_cast<const std::byte*>(lease.data);
    const uint64_t min_media_offset = std::max(items_end, seq_idx_end);
    const bool supports_vision = rec.media.supports_vision.load();
    const bool supports_audio = rec.media.supports_audio.load();
    std::vector prev_end_per_seq(static_cast<size_t>(hdr.batch_size), 0U);
    out_spans.reserve(hdr.item_count);

    for (uint32_t i = 0U; i < hdr.item_count; ++i) {
        const uint32_t seq_idx = item_seq_indices[i];
        if (seq_idx >= hdr.batch_size) {
            out_spans.clear();
            return WARP_ERR_INVALID_ARG;
        }
        warp_media_item_desc_t desc{};
        const uint64_t desc_off = static_cast<uint64_t>(hdr.items_byte_offset) +
                                  (static_cast<uint64_t>(i) * sizeof(warp_media_item_desc_t));
        std::memcpy(&desc, base_bytes + desc_off, sizeof(desc));

        const uint32_t seq_len = seq_offsets[seq_idx + 1U] - seq_offsets[seq_idx];
        const EmbedMediaPayloadCtx media_ctx{
            .min_media_offset = min_media_offset,
            .total_payload_bytes = hdr.total_payload_bytes,
            .vision_side_multiple = rec.media.vision_side_multiple.load(),
            .vision_max_tokens_per_image = rec.media.vision_max_tokens_per_image.load(),
            .supports_vision = supports_vision,
            .supports_audio = supports_audio,
            .base_bytes = base_bytes,
        };
        EmbedMediaSpan span{};
        if (const warp_status_t st = validate_embed_media_item(desc, seq_idx, seq_len, media_ctx,
                                                               prev_end_per_seq[seq_idx], span);
            st != WARP_OK) {
            out_spans.clear();
            return st;
        }
        out_spans.push_back(span);
    }
    return WARP_OK;
}

// Validates the staged Pipeline B embed payload header, packed token/offset arrays, and optional
// multimodal spans before transferring ownership to Worker B.
[[nodiscard]] warp_status_t validate_embed_payload(const warp_request_t& req,
                                                   const StagingLeaseView& lease,
                                                   const detail::ModelAdmissionRecord& rec,
                                                   EmbedRunInput& out_input,
                                                   std::vector<EmbedMediaSpan>& out_spans) {
    out_input = EmbedRunInput{};
    out_spans.clear();

    if (lease.data == nullptr || lease.capacity_bytes < sizeof(warp_embed_payload_header_t) ||
        (std::bit_cast<uintptr_t>(lease.data) % alignof(warp_embed_payload_header_t)) != 0U) {
        return WARP_ERR_INVALID_ARG;
    }

    warp_embed_payload_header_t hdr{};
    std::memcpy(&hdr, lease.data, sizeof(hdr));
    if (hdr.struct_size != sizeof(warp_embed_payload_header_t) ||
        hdr.magic != WARP_EMBED_PAYLOAD_MAGIC || hdr.reserved != 0U ||
        hdr.total_payload_bytes < sizeof(warp_embed_payload_header_t) ||
        hdr.total_payload_bytes > lease.capacity_bytes) {
        return WARP_ERR_INVALID_ARG;
    }

    const uint32_t max_batch = std::max(1U, rec.max_batch.load());
    if (const uint32_t embedding_dim = rec.embedding_dim.load();
        hdr.batch_size == 0U || hdr.batch_size > max_batch || hdr.total_tokens < hdr.batch_size ||
        hdr.total_tokens > kMaxI32 ||
        (req.embed_dimensions != 0U && embedding_dim > 0U &&
         req.embed_dimensions > embedding_dim)) {
        return WARP_ERR_INVALID_ARG;
    }

    std::span<const int32_t> tokens_span;
    std::span<const uint32_t> seq_offsets_span;
    if (!extract_embed_staged_span(lease, hdr.total_payload_bytes, hdr.tokens_byte_offset,
                                   hdr.total_tokens, tokens_span) ||
        !extract_embed_staged_span(lease, hdr.total_payload_bytes, hdr.seq_offsets_byte_offset,
                                   static_cast<uint64_t>(hdr.batch_size) + 1ULL,
                                   seq_offsets_span) ||
        !validate_embed_token_sequences(tokens_span, seq_offsets_span, hdr.batch_size,
                                        hdr.total_tokens, rec.max_context_tokens.load(),
                                        rec.vocab_size.load())) {
        return WARP_ERR_INVALID_ARG;
    }

    if (const warp_status_t media_st =
            validate_embed_media_items(hdr, lease, rec, seq_offsets_span, out_spans);
        media_st != WARP_OK) {
        return media_st;
    }

    out_input.tokens = tokens_span;
    out_input.seq_offsets = seq_offsets_span;
    out_input.dimensions = req.embed_dimensions;
    return WARP_OK;
}

struct EngineFactoryConfig {
    const warp_engine_options_t* opts = nullptr;
    warp_prober_result_t prober{};
    BudgetSnapshot base_budget{};
    GovernorRuntimeBindings runtime_bindings{};
    std::unique_ptr<StagingBacking> backing;
    std::unique_ptr<GreenCtxPartition> green_ctx_partition;
    std::unique_ptr<PipelineARuntime> pipe_a_runtime;
    std::unique_ptr<CudaResidencyTransfer> cuda_residency_transfer;
    std::unique_ptr<ModelResidencyManager> residency_manager;
    ModelLoaderFn loader;
    FootprintInspectorFn footprint_inspector;
    std::optional<OutputSlabPoolConfig> slab_override;
    uint64_t pipe_b_cublaslt_workspace_bytes = 0ULL;
    bool using_cuda_pinned = false;
    bool allow_synthetic_test_loader_fallback = false;
};

struct ActiveScopedRequestGuard {
    std::optional<uint64_t>& req_id_slot;
    bool& cancelled_slot;

    ActiveScopedRequestGuard(std::optional<uint64_t>& req_slot, bool& cancel_slot) noexcept
        : req_id_slot(req_slot), cancelled_slot(cancel_slot) {}
    ~ActiveScopedRequestGuard() noexcept {
        req_id_slot.reset();
        cancelled_slot = false;
    }

    ActiveScopedRequestGuard(const ActiveScopedRequestGuard&) = delete;
    ActiveScopedRequestGuard& operator=(const ActiveScopedRequestGuard&) = delete;
    ActiveScopedRequestGuard(ActiveScopedRequestGuard&&) = delete;
    ActiveScopedRequestGuard& operator=(ActiveScopedRequestGuard&&) = delete;
};

struct ScoreChunkState {
    uint64_t req_id = 0ULL;
    bool& stop_requested;
    bool& emitted_any;
};

void populate_classify_model_entry(const ResolvedModelConfig& resolved,
                                   std::unique_ptr<ClassifyModelFacade> classify_facade,
                                   detail::LoadedModelEntry& entry, detail::ModelSnapshot& snap,
                                   std::vector<VirtualArena*>& parkable_arenas,
                                   ResidencyCallbacks& callbacks) {
    entry.kind = ModelKind::Classify;
    entry.classify_facade = std::move(classify_facade);
    const ClassifyModelSpec spec = entry.classify_facade->spec();
    entry.mem.vram_weights_bytes = spec.vram_weights_bytes;
    entry.mem.vram_kv_budget_bytes = 0ULL;
    entry.mem.vram_gdn_bytes = 0ULL;
    entry.mem.vram_graphs_bytes = entry.classify_facade->graphs_reserved_bytes();
    entry.mem.persistent_scratch_bytes = entry.classify_facade->persistent_scratch_bytes();
    entry.max_batch = std::max(1U, resolved.max_batch);
    entry.max_context_tokens =
        (spec.max_context_tokens > 0U) ? spec.max_context_tokens : resolved.max_context_tokens;
    entry.max_chunk_tokens = 0U;
    entry.eval_lm_head_micro_batch = 0U;
    entry.max_logits_rows = 0U;

    snap.kind = ModelKind::Classify;
    snap.info.model_id = entry.model_id;
    snap.info.vocab_size = static_cast<int32_t>(spec.vocab_size);
    snap.info.hidden_size = static_cast<int32_t>(spec.hidden_size);
    snap.info.num_layers = static_cast<int32_t>(spec.num_layers);
    snap.info.max_context_tokens = static_cast<int32_t>(entry.max_context_tokens);
    snap.info.uses_mxfp8_lm_head = false;
    snap.info.vram_weights_bytes = spec.vram_weights_bytes;
    snap.info.active_weight_bytes_per_token = spec.active_weight_bytes_per_token;
    snap.num_readout_classes = spec.num_readout_classes;
    snap.max_batch = entry.max_batch;
    snap.max_context_tokens = entry.max_context_tokens;
    snap.mem.vram_weights_bytes = spec.vram_weights_bytes;
    snap.mem.vram_kv_budget_bytes = 0ULL;
    snap.mem.vram_kv_bytes = 0ULL;
    snap.mem.vram_gdn_bytes = 0ULL;
    snap.mem.vram_graphs_bytes = entry.mem.vram_graphs_bytes;

    ClassifyModelFacade* raw_cls = entry.classify_facade.get();
    parkable_arenas = raw_cls->weight_arenas();
    callbacks.on_before_park = [raw_cls] { return raw_cls->on_before_park(); };
    callbacks.on_weights_parked = [raw_cls]() noexcept { raw_cls->on_weights_parked(); };
    callbacks.on_weights_reactivated = [raw_cls]() noexcept {
        return raw_cls->on_weights_reactivated();
    };
}

void populate_embed_model_entry(const ResolvedModelConfig& resolved,
                                std::unique_ptr<EmbedModelFacade> embed_facade,
                                detail::LoadedModelEntry& entry, detail::ModelSnapshot& snap,
                                std::vector<VirtualArena*>& parkable_arenas,
                                ResidencyCallbacks& callbacks) {
    entry.kind = ModelKind::Embed;
    entry.embed_facade = std::move(embed_facade);
    const EmbedModelSpec spec = entry.embed_facade->spec();
    entry.embedding_dim = spec.embedding_dim;
    entry.active_config.vision_mode = spec.vision_mode;
    entry.active_config.audio_mode = spec.audio_mode;
    entry.mem.vram_weights_bytes = spec.vram_weights_bytes;
    entry.mem.vision.vram_bytes = spec.vram_vision_bytes;
    entry.mem.vision.pinned_bytes = spec.pinned_vision_bytes;
    entry.mem.audio.vram_bytes = spec.vram_audio_bytes;
    entry.mem.audio.pinned_bytes = spec.pinned_audio_bytes;
    entry.mem.vram_kv_budget_bytes = 0ULL;
    entry.mem.vram_gdn_bytes = 0ULL;
    entry.mem.vram_graphs_bytes = entry.embed_facade->graphs_reserved_bytes();
    entry.mem.persistent_scratch_bytes = entry.embed_facade->persistent_scratch_bytes();
    entry.mem.vision.present = spec.supports_vision;
    entry.mem.audio.present = spec.supports_audio;
    if (entry.mem.host.pinned_ram_bytes == 0ULL && spec.pinned_ram_bytes > 0ULL) {
        entry.mem.host.pinned_ram_bytes = spec.pinned_ram_bytes;
    }
    entry.max_batch = std::max(1U, (resolved.max_batch > 0U) ? resolved.max_batch : spec.max_batch);
    entry.max_context_tokens =
        (spec.max_context_tokens > 0U) ? spec.max_context_tokens : resolved.max_context_tokens;
    entry.max_chunk_tokens = 0U;
    entry.eval_lm_head_micro_batch = 0U;
    entry.max_logits_rows = 0U;

    snap.kind = ModelKind::Embed;
    snap.embedding_dim = spec.embedding_dim;
    snap.active_config = entry.active_config;
    snap.info.model_id = entry.model_id;
    snap.info.vocab_size = static_cast<int32_t>(spec.vocab_size);
    snap.info.hidden_size = static_cast<int32_t>(spec.hidden_size);
    snap.info.num_layers = static_cast<int32_t>(spec.num_layers);
    snap.info.max_context_tokens = static_cast<int32_t>(entry.max_context_tokens);
    snap.info.uses_mxfp8_lm_head = false;
    snap.info.vram_weights_bytes = spec.vram_weights_bytes;
    snap.max_batch = entry.max_batch;
    snap.max_context_tokens = entry.max_context_tokens;
    snap.mem = entry.mem;

    EmbedModelFacade* raw_emb = entry.embed_facade.get();
    parkable_arenas = raw_emb->weight_arenas();
    callbacks.on_before_park = [raw_emb] { return raw_emb->on_before_park(); };
    callbacks.on_weights_parked = [raw_emb]() noexcept { raw_emb->on_weights_parked(); };
    callbacks.on_weights_reactivated = [raw_emb]() noexcept {
        return raw_emb->on_weights_reactivated();
    };
}

void sync_entry_media_presence(detail::LoadedModelEntry& entry,
                               const scheduler::MediaCapabilities& media_caps) noexcept {
    if (media_caps.vision.has_weights) {
        entry.active_config.vision_mode = media_caps.vision.active_mode;
    }
    const bool always_res_disabled = entry.spec.vision.always_resident &&
                                     (entry.active_config.vision_mode == WARP_VISION_MODE_DISABLED);
    entry.mem.vision.present =
        always_res_disabled ? false : (media_caps.vision.has_weights || entry.spec.has_vision());
    entry.mem.audio.present =
        always_res_disabled ? false : (media_caps.audio.has_weights || entry.spec.vision.has_audio);
    if (!entry.mem.vision.present) {
        entry.active_config.vision_mode = WARP_VISION_MODE_DISABLED;
    }
}

void populate_generate_model_entry(std::unique_ptr<scheduler::PipeAEngineFacade> chat_facade,
                                   const LoadPlanOutcome& plan, detail::LoadedModelEntry& entry,
                                   detail::ModelSnapshot& snap,
                                   std::vector<VirtualArena*>& parkable_arenas,
                                   std::vector<UnmapOnlyHook>& unmap_only_hooks,
                                   ResidencyCallbacks& callbacks) {
    entry.kind = ModelKind::Generate;
    entry.chat_facade = std::move(chat_facade);

    if (plan.planned_swa_kv_pages > 0ULL || plan.planned_global_kv_pages > 0ULL) {
        if (const warp_status_t cap_st = entry.chat_facade->set_kv_max_pages(
                static_cast<size_t>(plan.planned_swa_kv_pages),
                static_cast<size_t>(plan.planned_global_kv_pages));
            cap_st != WARP_OK && cap_st != WARP_ERR_UNSUPPORTED) {
            record_last_error("failed to align initial KvArena max_pages to governor plan");
        }
    }

    const scheduler::EngineModelInfo& info = entry.chat_facade->model_info();
    const scheduler::EngineMetrics init_metrics = entry.chat_facade->metrics();
    const scheduler::EngineMemorySnapshot mem = entry.chat_facade->memory_snapshot();
    const scheduler::EngineArenaHandles arenas = entry.chat_facade->arena_handles();
    const MoeArena* moe = arenas.moe_arena;
    entry.mem.vram_weights_bytes = facade_total_vram_weights_bytes(*entry.chat_facade, mem);
    entry.mem.moe.vram_bytes = facade_vram_moe_bytes(mem, moe);
    entry.mem.moe.hot_experts = facade_moe_hot_experts(mem, moe);
    if (const uint32_t total_exp = facade_moe_total_experts(mem, moe); total_exp > 0U) {
        entry.mem.moe.total_experts = total_exp;
    }
    entry.active_config.speculative = entry.chat_facade->active_speculative_mode();
    const scheduler::MediaCapabilities media_caps = entry.chat_facade->media_capabilities();
    entry.mem.vision.vram_bytes = mem.vram_vision_bytes;
    entry.mem.vision.pinned_bytes = mem.pinned_vision_bytes;
    sync_entry_media_presence(entry, media_caps);
    if (mem.kv_budget_bytes > 0ULL) {
        entry.mem.vram_kv_budget_bytes = mem.kv_budget_bytes;
    } else if (plan.feasibility.vram_kv_budget_bytes > 0ULL) {
        entry.mem.vram_kv_budget_bytes = plan.feasibility.vram_kv_budget_bytes;
    }
    const gdn::GdnStatePool* gdn = arenas.gdn_state_pool;
    const uint64_t live_gdn_vram = facade_vram_gdn_bytes(mem, gdn);
    entry.mem.vram_gdn_bytes =
        (live_gdn_vram > 0ULL || gdn != nullptr) ? live_gdn_vram : plan.feasibility.vram_gdn_bytes;
    entry.mem.host.pinned_gdn_snapshot_bytes = mem.pinned_gdn_snapshot_bytes;
    entry.mem.host.pinned_drafter_bytes = mem.pinned_drafter_bytes;
    if (mem.host_ple_bytes > 0ULL) {
        entry.mem.host.ple_bytes = mem.host_ple_bytes;
    }
    entry.mem.vram_graphs_bytes = mem.graphs_reserved_bytes;
    entry.mem.persistent_scratch_bytes = (mem.persistent_scratch_bytes > 0ULL)
                                             ? mem.persistent_scratch_bytes
                                             : plan.planned_persistent_scratch_bytes;

    const int facade_max_logits = entry.chat_facade->max_logits_rows();
    entry.max_logits_rows = (facade_max_logits > 0)
                                ? static_cast<uint32_t>(facade_max_logits)
                                : std::max({
                                      entry.max_batch,
                                      static_cast<uint32_t>(scheduler::kMaxFfDecodeRows),
                                      entry.eval_lm_head_micro_batch,
                                  });

    snap.kind = ModelKind::Generate;
    snap.info = info;
    snap.active_config = entry.active_config;
    snap.max_batch = entry.max_batch;
    snap.max_context_tokens = entry.max_context_tokens;
    snap.max_chunk_tokens = entry.max_chunk_tokens;
    snap.eval_lm_head_micro_batch = entry.eval_lm_head_micro_batch;
    snap.max_logits_rows = entry.max_logits_rows;
    snap.mem.vram_weights_bytes = entry.mem.vram_weights_bytes;
    snap.mem.moe.vram_bytes = entry.mem.moe.vram_bytes;
    snap.mem.moe.hot_experts = entry.mem.moe.hot_experts;
    snap.mem.moe.total_experts = entry.mem.moe.total_experts;
    snap.mem.vram_kv_budget_bytes = entry.mem.vram_kv_budget_bytes;
    snap.mem.vram_kv_bytes = init_metrics.vram_kv_bytes;
    snap.mem.vram_gdn_bytes = entry.mem.vram_gdn_bytes;
    snap.mem.host.pinned_gdn_snapshot_bytes = entry.mem.host.pinned_gdn_snapshot_bytes;
    snap.mem.host.pinned_drafter_bytes = entry.mem.host.pinned_drafter_bytes;
    snap.mem.host.ple_bytes = entry.mem.host.ple_bytes;
    snap.mem.vram_graphs_bytes = entry.mem.vram_graphs_bytes;
    snap.mem.vision.vram_bytes = entry.mem.vision.vram_bytes;
    snap.mem.vision.pinned_bytes = entry.mem.vision.pinned_bytes;
    snap.mem.vision.present = entry.mem.vision.present;
    snap.mem.audio.present = entry.mem.audio.present;

    scheduler::PipeAEngineFacade* raw_chat = entry.chat_facade.get();
    parkable_arenas = raw_chat->weight_arenas();
    if (MoeArena* raw_moe = raw_chat->arena_handles().moe_arena; raw_moe != nullptr) {
        unmap_only_hooks.push_back(UnmapOnlyHook{
            .mapped_pages_fn = [raw_moe]() noexcept { return raw_moe->stats().mapped_pages; },
            .retract_all_fn =
                [raw_moe] {
                    return raw_moe->retract_tail_pages(0U,
                                                       raw_moe->config().default_compute_stream);
                },
        });
    }
    callbacks.on_before_park = [raw_chat] { return raw_chat->on_before_park(); };
    callbacks.on_weights_parked = [raw_chat]() noexcept { raw_chat->on_weights_parked(); };
    callbacks.on_weights_reactivated = [raw_chat]() noexcept {
        return raw_chat->on_weights_reactivated();
    };
}

[[nodiscard]] detail::ModelSnapshot*
find_snapshot_locked(std::vector<detail::ModelSnapshot>& snapshots,
                     std::string_view model_id) noexcept {
    for (detail::ModelSnapshot& snap : snapshots) {
        if (snap.model_id == model_id) {
            return &snap;
        }
    }
    return nullptr;
}

[[nodiscard]] warp_status_t clear_all_generate_caches(detail::LoadedModelMap& models) {
    warp_status_t status = WARP_OK;
    for (auto& [id, entry] : models) {
        (void)id;
        if (entry.kind != ModelKind::Generate || entry.chat_facade == nullptr) {
            continue;
        }
        if (const warp_status_t st = entry.chat_facade->clear_cache();
            st != WARP_OK && status == WARP_OK) {
            status = st;
        }
    }
    return status;
}

void sync_snapshot_from_entry_locked(detail::ModelSnapshot& snap,
                                     const detail::LoadedModelEntry& entry,
                                     ModelLifecycleState state) noexcept {
    snap.lifecycle_state = state;
    snap.residency = entry.residency;
    snap.active_config = entry.active_config;
    snap.max_batch = entry.max_batch;
    snap.max_context_tokens = entry.max_context_tokens;
    snap.max_chunk_tokens = entry.max_chunk_tokens;
    snap.eval_lm_head_micro_batch = entry.eval_lm_head_micro_batch;
    snap.max_logits_rows = entry.max_logits_rows;
    const bool active = (entry.residency == WARP_RESIDENCY_VRAM_ACTIVE);
    snap.mem.vram_weights_bytes = active ? entry.mem.vram_weights_bytes : 0ULL;
    snap.mem.moe.vram_budget_bytes = active ? entry.mem.moe.vram_budget_bytes : 0ULL;
    snap.mem.moe.vram_bytes = active ? entry.mem.moe.vram_bytes : 0ULL;
    snap.mem.moe.hot_experts = active ? entry.mem.moe.hot_experts : 0U;
    snap.mem.moe.total_experts = entry.mem.moe.total_experts;
    snap.mem.vram_kv_budget_bytes = active ? entry.mem.vram_kv_budget_bytes : 0ULL;
    snap.mem.vram_gdn_bytes = active ? entry.mem.vram_gdn_bytes : 0ULL;
    snap.mem.vram_graphs_bytes = active ? entry.mem.vram_graphs_bytes : 0ULL;
    snap.mem.vision.vram_bytes = active ? entry.mem.vision.vram_bytes : 0ULL;
    snap.mem.audio.vram_bytes = active ? entry.mem.audio.vram_bytes : 0ULL;
    snap.mem.host.pinned_ram_bytes = entry.mem.host.pinned_ram_bytes;
    snap.mem.host.pinned_gdn_snapshot_bytes = entry.mem.host.pinned_gdn_snapshot_bytes;
    snap.mem.host.pinned_drafter_bytes = entry.mem.host.pinned_drafter_bytes;
    snap.mem.vision.pinned_bytes = entry.mem.vision.pinned_bytes;
    snap.mem.audio.pinned_bytes = entry.mem.audio.pinned_bytes;
    snap.mem.vision.present = entry.mem.vision.present;
    snap.mem.audio.present = entry.mem.audio.present;
    snap.mem.host.has_ple = entry.mem.host.has_ple;
    snap.mem.host.ple_bytes = entry.mem.host.ple_bytes;
    snap.embedding_dim = entry.embedding_dim;
    snap.mem.host.mlocked_bytes = entry.mem.host.mlocked_bytes;
    snap.mem.host.parked_bytes = entry.mem.host.parked_bytes;
    snap.mem.host.is_mlocked = entry.mem.host.is_mlocked;
    if (!active) {
        snap.mem.vram_kv_bytes = 0ULL;
    }
    if (entry.kind == ModelKind::Generate && entry.chat_facade != nullptr) {
        snap.info = entry.chat_facade->model_info();
    } else {
        snap.info.max_context_tokens = static_cast<int32_t>(entry.max_context_tokens);
    }
}

struct ReconfigFacadeSnapshot {
    scheduler::SchedulerConfig sched{};
    uint64_t swa_pages = 0ULL;
    uint64_t global_pages = 0ULL;
    uint32_t max_context_tokens = 0U;
    bool cuda_graphs_enabled = true;
};

[[nodiscard]] ReconfigFacadeSnapshot
capture_reconfig_snapshot(const detail::LoadedModelEntry& entry) noexcept {
    return ReconfigFacadeSnapshot{
        .sched = make_scheduler_config_from_entry(entry),
        .swa_pages = entry.planned_swa_kv_pages,
        .global_pages = entry.planned_global_kv_pages,
        .max_context_tokens = entry.max_context_tokens,
        .cuda_graphs_enabled = entry.active_config.cuda_graphs_enabled,
    };
}

[[nodiscard]] warp_status_t apply_facade_reconfigure(detail::LoadedModelEntry& entry,
                                                     const LoadPlanOutcome& plan,
                                                     uint64_t swa_pages, uint64_t global_pages,
                                                     bool using_cuda_pinned) {
    if (entry.kind == ModelKind::Generate && entry.chat_facade != nullptr) {
        const scheduler::SchedulerConfig new_sched = make_scheduler_config_from_plan(plan);

        warp_status_t st = entry.chat_facade->reconfigure(new_sched, static_cast<size_t>(swa_pages),
                                                          static_cast<size_t>(global_pages));
        if (st == WARP_ERR_UNSUPPORTED && !using_cuda_pinned && entry.spec.kv.swa_layers == 0U &&
            entry.spec.kv.global_layers == 0U && !entry.spec.is_moe()) {
            // Allow minimal fake CPU facades without a reconfigure override to update metadata.
            st = WARP_OK;
        }
        return st;
    }
    if (entry.kind == ModelKind::Classify && entry.classify_facade != nullptr) {
        return entry.classify_facade->reconfigure(plan.resolved.max_context_tokens,
                                                  plan.resolved.cuda_graphs_enabled);
    }
    if (entry.kind == ModelKind::Embed && entry.embed_facade != nullptr) {
        return entry.embed_facade->reconfigure(plan.resolved.max_context_tokens,
                                               plan.resolved.max_batch,
                                               plan.resolved.cuda_graphs_enabled);
    }
    return WARP_OK;
}

void sync_gdn_pinned_ram_delta(detail::HostMemoryUsage& host, uint64_t live_gdn_pinned) noexcept {
    if (const uint64_t prev_gdn_pinned = host.pinned_gdn_snapshot_bytes;
        live_gdn_pinned >= prev_gdn_pinned) {
        host.pinned_ram_bytes += (live_gdn_pinned - prev_gdn_pinned);
    } else {
        host.pinned_ram_bytes =
            sat_sub_u64(host.pinned_ram_bytes, prev_gdn_pinned - live_gdn_pinned);
    }
    host.pinned_gdn_snapshot_bytes = live_gdn_pinned;
}

void sync_drafter_pinned_ram_delta(detail::HostMemoryUsage& host,
                                   uint64_t new_pinned_drafter_bytes) noexcept {
    if (const uint64_t prev_drafter_pinned = host.pinned_drafter_bytes;
        new_pinned_drafter_bytes >= prev_drafter_pinned) {
        host.pinned_ram_bytes += (new_pinned_drafter_bytes - prev_drafter_pinned);
    } else {
        host.pinned_ram_bytes =
            sat_sub_u64(host.pinned_ram_bytes, prev_drafter_pinned - new_pinned_drafter_bytes);
    }
    host.pinned_drafter_bytes = new_pinned_drafter_bytes;
}

void sync_active_generate_facade_stats(detail::LoadedModelEntry& entry) noexcept {
    scheduler::PipeAEngineFacade& facade = *entry.chat_facade;
    const scheduler::EngineMemorySnapshot mem = facade.memory_snapshot();
    const scheduler::EngineArenaHandles arenas = facade.arena_handles();
    const MoeArena* moe = arenas.moe_arena;
    entry.mem.vram_weights_bytes = facade_total_vram_weights_bytes(facade, mem);
    entry.mem.moe.vram_bytes = facade_vram_moe_bytes(mem, moe);
    entry.mem.moe.hot_experts = facade_moe_hot_experts(mem, moe);
    if (const uint32_t total_exp = facade_moe_total_experts(mem, moe); total_exp > 0U) {
        entry.mem.moe.total_experts = total_exp;
    }
    entry.active_config.speculative = facade.active_speculative_mode();
    const scheduler::MediaCapabilities media_caps = facade.media_capabilities();
    entry.mem.vision.vram_bytes = mem.vram_vision_bytes;
    entry.mem.vision.pinned_bytes = mem.pinned_vision_bytes;
    const gdn::GdnStatePool* gdn = arenas.gdn_state_pool;
    if (const uint64_t live_gdn_vram = facade_vram_gdn_bytes(mem, gdn);
        live_gdn_vram > 0ULL || gdn != nullptr) {
        entry.mem.vram_gdn_bytes = live_gdn_vram;
    }
    sync_gdn_pinned_ram_delta(entry.mem.host, mem.pinned_gdn_snapshot_bytes);
    sync_drafter_pinned_ram_delta(entry.mem.host, mem.pinned_drafter_bytes);
    if (mem.host_ple_bytes > 0ULL) {
        entry.mem.host.ple_bytes = mem.host_ple_bytes;
    }
    sync_entry_media_presence(entry, media_caps);
}

void rollback_facade_reconfigure(detail::LoadedModelEntry& entry,
                                 const ReconfigFacadeSnapshot& old_snap,
                                 bool allow_parked = false) {
    if (const bool can_rollback = (entry.residency == WARP_RESIDENCY_VRAM_ACTIVE) ||
                                  (allow_parked && entry.residency == WARP_RESIDENCY_RAM_PARKED);
        !can_rollback) {
        return;
    }
    if (entry.kind == ModelKind::Generate && entry.chat_facade != nullptr) {
        (void)entry.chat_facade->reconfigure(old_snap.sched,
                                             static_cast<size_t>(old_snap.swa_pages),
                                             static_cast<size_t>(old_snap.global_pages));
    } else if (entry.kind == ModelKind::Classify && entry.classify_facade != nullptr) {
        (void)entry.classify_facade->reconfigure(old_snap.max_context_tokens,
                                                 old_snap.cuda_graphs_enabled);
    } else if (entry.kind == ModelKind::Embed && entry.embed_facade != nullptr) {
        (void)entry.embed_facade->reconfigure(old_snap.max_context_tokens,
                                              static_cast<uint32_t>(old_snap.sched.max_batch),
                                              old_snap.cuda_graphs_enabled);
    }
}

[[nodiscard]] uint64_t
compute_generate_pinned_moe_bytes(const detail::LoadedModelEntry& entry) noexcept {
    if (const MoeArena* moe = entry.chat_facade->arena_handles().moe_arena; moe != nullptr) {
        return (moe->config().backing_mode == MoeBackingMode::HybridPinned)
                   ? round_up_u64(moe->config().host_experts_bytes, 4096ULL)
                   : 0ULL;
    }
    if (entry.spec.is_moe() && entry.active_config.profile == WARP_PROFILE_HYBRID_ELASTIC) {
        return entry.spec.moe.vram_experts_bytes;
    }
    return 0ULL;
}

void sync_generate_entry_after_reconfig(detail::LoadedModelEntry& entry,
                                        const LoadPlanOutcome& plan, bool active) noexcept {
    const scheduler::PipeAEngineFacade& facade = *entry.chat_facade;
    const scheduler::EngineMemorySnapshot mem = facade.memory_snapshot();
    const uint64_t prev_drafter_pin = entry.mem.host.pinned_drafter_bytes;
    if (active) {
        sync_active_generate_facade_stats(entry);
        if (entry.mem.vram_gdn_bytes == 0ULL &&
            entry.chat_facade->arena_handles().gdn_state_pool == nullptr) {
            entry.mem.vram_gdn_bytes = plan.feasibility.vram_gdn_bytes;
        }
        entry.mem.vram_kv_budget_bytes = (mem.kv_budget_bytes > 0ULL)
                                             ? mem.kv_budget_bytes
                                             : plan.feasibility.vram_kv_budget_bytes;
        entry.mem.vram_graphs_bytes = mem.graphs_reserved_bytes;
    } else {
        entry.mem.vram_kv_budget_bytes = 0ULL;
        entry.mem.vram_gdn_bytes = 0ULL;
        entry.mem.vram_graphs_bytes = 0ULL;
        entry.mem.vision.vram_bytes = 0ULL;
        entry.mem.vision.pinned_bytes = mem.pinned_vision_bytes;
        sync_gdn_pinned_ram_delta(entry.mem.host, mem.pinned_gdn_snapshot_bytes);
        sync_drafter_pinned_ram_delta(entry.mem.host, 0ULL);
        if (mem.host_ple_bytes > 0ULL) {
            entry.mem.host.ple_bytes = mem.host_ple_bytes;
        }
        sync_entry_media_presence(entry, facade.media_capabilities());
    }

    entry.mem.persistent_scratch_bytes = (mem.persistent_scratch_bytes > 0ULL)
                                             ? mem.persistent_scratch_bytes
                                             : plan.planned_persistent_scratch_bytes;
    const uint64_t staging_pin = mem.pinned_staging_bytes;
    const uint64_t embed_pin = entry.spec.effective_pinned_embed_bytes(entry.active_config.flags);
    uint64_t drafter_pin = 0ULL;
    if (active) {
        drafter_pin =
            (mem.pinned_drafter_bytes > 0ULL)
                ? mem.pinned_drafter_bytes
                : entry.spec.effective_pinned_drafter_bytes(entry.active_config.speculative);
    }
    sync_drafter_pinned_ram_delta(entry.mem.host, drafter_pin);
    if (const uint64_t moe_pin = compute_generate_pinned_moe_bytes(entry);
        staging_pin > 0ULL || embed_pin > 0ULL || moe_pin > 0ULL || drafter_pin > 0ULL ||
        prev_drafter_pin > 0ULL || entry.mem.vision.pinned_bytes > 0ULL ||
        entry.mem.host.pinned_gdn_snapshot_bytes > 0ULL) {
        entry.mem.host.pinned_ram_bytes = embed_pin + moe_pin + drafter_pin +
                                          entry.mem.vision.pinned_bytes +
                                          entry.mem.host.pinned_gdn_snapshot_bytes + staging_pin;
    }
    if (const int facade_logits = facade.max_logits_rows(); facade_logits > 0) {
        entry.max_logits_rows = static_cast<uint32_t>(facade_logits);
    }
}

void commit_reconfigured_entry(detail::LoadedModelEntry& entry, const LoadPlanOutcome& plan) {
    entry.active_config = plan.resolved;
    entry.max_batch = plan.resolved.max_batch;
    entry.max_context_tokens = plan.resolved.max_context_tokens;
    entry.max_chunk_tokens = plan.resolved.max_chunk_tokens;
    entry.eval_lm_head_micro_batch = plan.resolved.eval_lm_head_micro_batch;
    entry.mem.host.has_ple = entry.spec.has_ple();
    entry.mem.host.ple_bytes = plan.planned_host_ple_bytes;
    const bool active = (entry.residency == WARP_RESIDENCY_VRAM_ACTIVE);
    if (active) {
        entry.planned_swa_kv_pages = plan.planned_swa_kv_pages;
        entry.planned_global_kv_pages = plan.planned_global_kv_pages;
        entry.planned_moe_pages = plan.planned_moe_pages;
        entry.mem.moe.vram_budget_bytes = plan.feasibility.vram_moe_budget_bytes;
    } else {
        entry.mem.moe.vram_budget_bytes = 0ULL;
        entry.mem.moe.vram_bytes = 0ULL;
        entry.mem.moe.hot_experts = 0U;
    }

    if (entry.kind == ModelKind::Generate && entry.chat_facade != nullptr) {
        sync_generate_entry_after_reconfig(entry, plan, active);
    } else if (entry.kind == ModelKind::Classify && entry.classify_facade != nullptr) {
        entry.mem.vram_graphs_bytes =
            active ? entry.classify_facade->graphs_reserved_bytes() : 0ULL;
        entry.mem.persistent_scratch_bytes = entry.classify_facade->persistent_scratch_bytes();
    } else if (entry.kind == ModelKind::Embed && entry.embed_facade != nullptr) {
        const EmbedModelSpec es = entry.embed_facade->spec();
        entry.mem.vram_graphs_bytes = active ? entry.embed_facade->graphs_reserved_bytes() : 0ULL;
        entry.mem.vision.vram_bytes = active ? es.vram_vision_bytes : 0ULL;
        entry.mem.audio.vram_bytes = active ? es.vram_audio_bytes : 0ULL;
        entry.mem.vision.pinned_bytes = es.pinned_vision_bytes;
        entry.mem.audio.pinned_bytes = es.pinned_audio_bytes;
        entry.mem.persistent_scratch_bytes = entry.embed_facade->persistent_scratch_bytes();
        entry.active_config.vision_mode = es.vision_mode;
        entry.active_config.audio_mode = es.audio_mode;
    }

    const int32_t vocab_size = (entry.kind == ModelKind::Generate && entry.chat_facade != nullptr)
                                   ? entry.chat_facade->model_info().vocab_size
                                   : static_cast<int32_t>(entry.spec.vocab_size);
    if (entry.admission != nullptr) {
        sync_admission_record_metadata(*entry.admission, entry, vocab_size);
    }
}

struct LoadedModelInitRecords {
    detail::LoadedModelEntry entry{};
    detail::ModelSnapshot snap{};
    std::vector<VirtualArena*> parkable_arenas;
    std::vector<UnmapOnlyHook> unmap_only_hooks;
    ResidencyCallbacks callbacks{};
};

[[nodiscard]] LoadedModelInitRecords init_loaded_model_records(std::string_view model_id,
                                                               const ModelFootprintSpec& spec,
                                                               const LoadPlanOutcome& plan,
                                                               ModelLoadOutcome outcome) {
    LoadedModelInitRecords out{};
    out.entry.model_id = std::string(model_id);
    out.entry.spec = spec;
    out.entry.active_config = plan.resolved;
    out.entry.residency = WARP_RESIDENCY_VRAM_ACTIVE;
    out.entry.mem.moe.vram_budget_bytes = plan.feasibility.vram_moe_budget_bytes;
    out.entry.mem.moe.total_experts = spec.moe.layers * spec.moe.num_experts;
    out.entry.mem.vram_kv_budget_bytes = outcome.vram_kv_budget_bytes;
    out.entry.mem.host.pinned_ram_bytes = outcome.pinned_ram_bytes;
    out.entry.mem.host.has_ple = spec.has_ple();
    out.entry.mem.host.ple_bytes = plan.planned_host_ple_bytes;
    out.entry.planned_swa_kv_pages = plan.planned_swa_kv_pages;
    out.entry.planned_global_kv_pages = plan.planned_global_kv_pages;
    out.entry.planned_moe_pages = plan.planned_moe_pages;
    out.entry.max_batch = plan.resolved.max_batch;
    out.entry.max_context_tokens = plan.resolved.max_context_tokens;
    out.entry.max_chunk_tokens = plan.resolved.max_chunk_tokens;
    out.entry.eval_lm_head_micro_batch = plan.resolved.eval_lm_head_micro_batch;

    out.snap.model_id = out.entry.model_id;
    out.snap.lifecycle_state = ModelLifecycleState::VramActive;
    out.snap.residency = WARP_RESIDENCY_VRAM_ACTIVE;
    out.snap.active_config = plan.resolved;
    out.snap.mem.moe.vram_budget_bytes = out.entry.mem.moe.vram_budget_bytes;
    out.snap.mem.moe.total_experts = out.entry.mem.moe.total_experts;
    out.snap.mem.vram_kv_budget_bytes = outcome.vram_kv_budget_bytes;
    out.snap.mem.host.pinned_ram_bytes = outcome.pinned_ram_bytes;
    out.snap.mem.host.has_ple = out.entry.mem.host.has_ple;
    out.snap.mem.host.ple_bytes = out.entry.mem.host.ple_bytes;

    if (outcome.embed_facade != nullptr) {
        populate_embed_model_entry(plan.resolved, std::move(outcome.embed_facade), out.entry,
                                   out.snap, out.parkable_arenas, out.callbacks);
    } else if (outcome.classify_facade != nullptr) {
        populate_classify_model_entry(plan.resolved, std::move(outcome.classify_facade), out.entry,
                                      out.snap, out.parkable_arenas, out.callbacks);
    } else {
        populate_generate_model_entry(std::move(outcome.facade), plan, out.entry, out.snap,
                                      out.parkable_arenas, out.unmap_only_hooks, out.callbacks);
    }
    out.entry.parkable = !out.parkable_arenas.empty() || !out.unmap_only_hooks.empty();
    return out;
}

[[nodiscard]] std::optional<warp_status_t>
ensure_reactivating_slot(ModelAdmissionSlot& slot) noexcept {
    using enum ModelLifecycleState;
    if (slot.state() == Reactivating || slot.try_transition_state(RamParked, Reactivating)) {
        return std::nullopt;
    }
    return (slot.state() == VramActive) ? WARP_OK : WARP_ERR_BUSY;
}

[[nodiscard]] std::optional<warp_status_t>
acquire_unpark_slot_transition(const std::shared_ptr<detail::ModelAdmissionRecord>& admission,
                               bool caller_owns_reactivation,
                               std::shared_ptr<std::promise<warp_status_t>>& out_worker_promise,
                               std::shared_ptr<detail::ModelAdmissionRecord>& active_react_rec) {
    using enum ModelLifecycleState;
    if (caller_owns_reactivation) {
        return ensure_reactivating_slot(admission->slot);
    }

    const std::scoped_lock react_lock(admission->reactivate_mu);
    if (admission->reactivation_in_progress) {
        return ensure_reactivating_slot(admission->slot);
    }
    if (admission->slot.try_transition_state(RamParked, Reactivating)) {
        try {
            out_worker_promise = std::make_shared<std::promise<warp_status_t>>();
            admission->active_reactivation = out_worker_promise->get_future().share();
        } catch (...) {
            (void)admission->slot.try_transition_state(Reactivating, RamParked);
            out_worker_promise.reset();
            throw;
        }
        admission->reactivation_in_progress = true;
        active_react_rec = admission;
        return std::nullopt;
    }
    if (admission->slot.state() == VramActive) {
        return WARP_OK;
    }
    if (admission->slot.state() == Reactivating) {
        return std::nullopt;
    }
    return WARP_ERR_BUSY;
}

[[nodiscard]] warp_status_t
map_reactivation_failure(warp_status_t react_st,
                         std::atomic<uint64_t>& refused_capacity_total) noexcept {
    if (react_st == WARP_REFUSED_CAPACITY || react_st == WARP_ERR_OUT_OF_MEMORY) {
        refused_capacity_total.fetch_add(1ULL);
        return WARP_REFUSED_CAPACITY;
    }
    return react_st;
}

[[nodiscard]] BudgetSnapshot make_unbounded_test_budget() noexcept {
    BudgetSnapshot snap{};
    snap.gpu_tier = WARP_TIER_96G;
    snap.sm_count = 64U;
    snap.vram_total_bytes = 64ULL * kGiB;
    snap.vram_usable_bytes = 64ULL * kGiB;
    snap.va_scratch_bytes = kVaScratchBytes;
    snap.vram_reserved_runtime_overhead_bytes = kVaScratchBytes;
    snap.vram_allocated_runtime_overhead_bytes = kVaScratchBytes;
    snap.vram_budget_for_arenas_bytes = 63ULL * kGiB;
    snap.host.pinned_budget_bytes = 0ULL;
    snap.host.ram_available_bytes = 0ULL;
    snap.host.rlimit_memlock_remaining_bytes = std::numeric_limits<uint64_t>::max();
    snap.persistent_scratch_capacity_bytes = 0ULL;
    return snap;
}

void populate_model_info_from_snapshot(const detail::ModelSnapshot& snap,
                                       warp_model_info_t& dst) noexcept {
    std::memset(&dst, 0, sizeof(dst));
    dst.struct_size = sizeof(warp_model_info_t);
    dst.residency = static_cast<uint32_t>(snap.residency);
    copy_cstr(dst.model_id, snap.model_id);
    dst.vocab_size = static_cast<uint32_t>(std::max(0, snap.info.vocab_size));
    dst.hidden_size = static_cast<uint32_t>(std::max(0, snap.info.hidden_size));
    dst.num_layers = static_cast<uint32_t>(std::max(0, snap.info.num_layers));
    dst.max_context_tokens = snap.max_context_tokens;
    dst.max_batch = snap.max_batch;
    dst.max_chunk_tokens = snap.max_chunk_tokens;
    dst.uses_mxfp8_lm_head = snap.info.uses_mxfp8_lm_head ? 1U : 0U;
    dst.in_flight_requests = (snap.admission != nullptr) ? snap.admission->slot.in_flight() : 0U;
    dst.active_flags = snap.active_config.flags;
    dst.kv_codec = static_cast<uint32_t>(snap.active_config.kv_codec);
    dst.speculative = static_cast<uint32_t>(snap.active_config.speculative);
    dst.priority = static_cast<uint32_t>(snap.active_config.priority);
    dst.profile = static_cast<uint32_t>(snap.active_config.profile);
    dst.prefix_cache_enabled = snap.active_config.prefix_cache_enabled ? 1U : 0U;
    dst.cuda_graphs_enabled = snap.active_config.cuda_graphs_enabled ? 1U : 0U;
    dst.is_mlocked = snap.mem.host.is_mlocked ? 1U : 0U;

    if (snap.residency == WARP_RESIDENCY_VRAM_ACTIVE) {
        dst.vram_weights_bytes = (snap.mem.vram_weights_bytes > 0ULL)
                                     ? snap.mem.vram_weights_bytes
                                     : snap.info.vram_weights_bytes;
        dst.vram_kv_bytes = snap.mem.vram_kv_bytes;
        dst.vram_kv_budget_bytes = snap.mem.vram_kv_budget_bytes;
        dst.vram_gdn_bytes = snap.mem.vram_gdn_bytes;
        dst.vram_graphs_bytes = snap.mem.vram_graphs_bytes;
        dst.vram_moe_bytes = snap.mem.moe.vram_bytes;
        dst.moe_hot_experts = snap.mem.moe.hot_experts;
        dst.vram_vision_bytes = snap.mem.vision.vram_bytes;
    }

    dst.vram_mmu_overhead_bytes = pinned_mmu_vram_overhead_bytes(snap.mem.host.pinned_ram_bytes);
    dst.pinned_ram_bytes = snap.mem.host.pinned_ram_bytes;
    dst.pinned_driver_ram_overhead_bytes =
        pinned_driver_ram_overhead_bytes(snap.mem.host.pinned_ram_bytes);
    dst.active_weight_bytes_per_token = snap.info.active_weight_bytes_per_token;
    dst.kv_bytes_per_token_per_seq = snap.info.kv_bytes_per_token_per_seq;
    dst.swa_active_kv_bytes_per_seq = snap.info.swa_active_kv_bytes_per_seq;
    dst.host_mlocked_bytes = snap.mem.host.mlocked_bytes;
    dst.host_parked_bytes = snap.mem.host.parked_bytes;
    dst.moe_total_experts = snap.mem.moe.total_experts;
    dst.vision_mode = static_cast<uint32_t>(snap.active_config.vision_mode);
    dst.has_vision = snap.mem.vision.present ? 1U : 0U;
    dst.pinned_vision_bytes = snap.mem.vision.pinned_bytes;
    dst.has_audio = snap.mem.audio.present ? 1U : 0U;
    dst.audio_mode = static_cast<uint32_t>(snap.active_config.audio_mode);
    dst.vram_audio_bytes =
        (snap.residency == WARP_RESIDENCY_VRAM_ACTIVE) ? snap.mem.audio.vram_bytes : 0ULL;
    dst.pinned_audio_bytes = snap.mem.audio.pinned_bytes;
    dst.pipeline =
        static_cast<uint32_t>((snap.kind == ModelKind::Embed) ? WARP_PIPELINE_B : WARP_PIPELINE_A);
    dst.embedding_dim = snap.embedding_dim;
    dst.ple_placement = static_cast<uint32_t>(snap.active_config.ple_placement);
    dst.has_ple = snap.mem.host.has_ple ? 1U : 0U;
    dst.host_ple_bytes = snap.mem.host.ple_bytes;
}

struct MediaTelemetry {
    uint64_t vram_vision_bytes = 0ULL;
    uint64_t pinned_vision_bytes = 0ULL;
    uint64_t vram_audio_bytes = 0ULL;
    uint64_t pinned_audio_bytes = 0ULL;
    warp_vision_mode_t vision_mode = WARP_VISION_MODE_DISABLED;
    warp_audio_mode_t audio_mode = WARP_AUDIO_MODE_DISABLED;
    bool has_vision_mode = false;
    bool has_audio_mode = false;
    bool has_vision = false;
    bool has_audio = false;
};

struct ModelTelemetry {
    std::string model_id;
    uint64_t vram_weights_bytes = 0ULL;
    uint64_t vram_kv_bytes = 0ULL;
    uint64_t vram_gdn_bytes = 0ULL;
    uint64_t pinned_ram_bytes = 0ULL;
    uint64_t pinned_gdn_snapshot_bytes = 0ULL;
    uint64_t host_ple_bytes = 0ULL;
    uint64_t vram_graphs_bytes = 0ULL;
    uint64_t vram_moe_bytes = 0ULL;
    MediaTelemetry media{};
    uint32_t moe_hot_experts = 0U;
    uint32_t moe_total_experts = 0U;
    warp_speculative_mode_t speculative = WARP_SPECULATIVE_DISABLED;
    bool has_speculative = false;
    bool has_gdn_ple = false;
};

void accumulate_generate_metrics(scheduler::EngineMetrics& agg,
                                 const scheduler::EngineMetrics& m) noexcept {
    agg.decode_steps += m.decode_steps;
    agg.graph_launches += m.graph_launches;
    agg.eager_decode_launches += m.eager_decode_launches;
    agg.captured_graph_count += m.captured_graph_count;
    agg.prefix_cache_hits += m.prefix_cache_hits;
    agg.prefix_cache_hit_tokens += m.prefix_cache_hit_tokens;
    agg.prefix_cache_misses += m.prefix_cache_misses;
    agg.kv_swa_live_blocks += m.kv_swa_live_blocks;
    agg.kv_global_live_blocks += m.kv_global_live_blocks;
    agg.vram_kv_bytes += m.vram_kv_bytes;
    agg.llg.validate_count += m.llg.validate_count;
    agg.llg.validate_p50_ns = std::max(agg.llg.validate_p50_ns, m.llg.validate_p50_ns);
    agg.llg.mask_count += m.llg.mask_count;
    agg.llg.reject_count += m.llg.reject_count;
    agg.llg.ff_tokens_total += m.llg.ff_tokens_total;
    agg.spec.draft_tokens_total += m.spec.draft_tokens_total;
    agg.spec.accepted_tokens_total += m.spec.accepted_tokens_total;
    agg.spec.verify_steps_total += m.spec.verify_steps_total;
    agg.spec.suffix_hits_total += m.spec.suffix_hits_total;
    agg.spec.drafter_time_us += m.spec.drafter_time_us;
    agg.moe.gpu_time_us += m.moe.gpu_time_us;
    agg.moe.cpu_time_us += m.moe.cpu_time_us;
    agg.moe.cold_experts_total += m.moe.cold_experts_total;
    agg.vision.vision_images_total += m.vision.vision_images_total;
    agg.vision.vision_encode_time_us += m.vision.vision_encode_time_us;
    agg.vision.encoder_borrow_count += m.vision.encoder_borrow_count;
    agg.vision.encoder_borrow_time_us += m.vision.encoder_borrow_time_us;
    agg.vision.audio_clips_total += m.vision.audio_clips_total;
    agg.vision.audio_encode_time_us += m.vision.audio_encode_time_us;
    agg.gdn_cache.evacuations += m.gdn_cache.evacuations;
    agg.gdn_cache.restores += m.gdn_cache.restores;
    agg.gdn_cache.live_snapshots += m.gdn_cache.live_snapshots;
    agg.gdn_cache.evictions += m.gdn_cache.evictions;
    agg.gdn_cache.pinned_bytes += m.gdn_cache.pinned_bytes;
}

void apply_model_telemetry_locked(std::vector<detail::ModelSnapshot>& snapshots,
                                  const ModelTelemetry& tel) noexcept {
    detail::ModelSnapshot* snap = find_snapshot_locked(snapshots, tel.model_id);
    if (snap == nullptr) {
        return;
    }
    snap->mem.vram_weights_bytes = tel.vram_weights_bytes;
    snap->mem.vram_kv_bytes = tel.vram_kv_bytes;
    snap->mem.vram_graphs_bytes = tel.vram_graphs_bytes;
    snap->mem.moe.vram_bytes = tel.vram_moe_bytes;
    snap->mem.vision.vram_bytes = tel.media.vram_vision_bytes;
    snap->mem.vision.pinned_bytes = tel.media.pinned_vision_bytes;
    snap->mem.moe.hot_experts = tel.moe_hot_experts;
    snap->mem.moe.total_experts = tel.moe_total_experts;
    if (tel.has_gdn_ple) {
        snap->mem.vram_gdn_bytes = tel.vram_gdn_bytes;
        snap->mem.host.pinned_ram_bytes = tel.pinned_ram_bytes;
        snap->mem.host.pinned_gdn_snapshot_bytes = tel.pinned_gdn_snapshot_bytes;
        snap->mem.host.ple_bytes = tel.host_ple_bytes;
    }
    if (tel.has_speculative) {
        snap->active_config.speculative = tel.speculative;
    }
    if (tel.media.has_vision_mode) {
        snap->active_config.vision_mode = tel.media.vision_mode;
        snap->mem.vision.present = tel.media.has_vision;
        snap->mem.audio.present = tel.media.has_audio;
    }
    if (tel.media.has_audio_mode) {
        snap->mem.audio.vram_bytes = tel.media.vram_audio_bytes;
        snap->mem.audio.pinned_bytes = tel.media.pinned_audio_bytes;
        snap->active_config.audio_mode = tel.media.audio_mode;
    }
}

void apply_pipe_b_runtime_budget(BudgetSnapshot& budget, uint64_t pipe_b_scratch,
                                 uint64_t pipe_b_cublas) noexcept {
    const uint64_t prev_cublas_reserved = budget.cublaslt_reserved_bytes;
    budget.cublaslt_allocated_bytes += pipe_b_cublas;
    budget.cublaslt_reserved_bytes =
        std::max(prev_cublas_reserved, budget.cublaslt_allocated_bytes);
    const uint64_t extra_cublas_reserved =
        sat_sub_u64(budget.cublaslt_reserved_bytes, prev_cublas_reserved);
    const uint64_t extra_runtime_reserved = pipe_b_scratch + extra_cublas_reserved;
    budget.va_scratch_bytes += pipe_b_scratch;
    budget.vram_allocated_runtime_overhead_bytes += pipe_b_scratch + pipe_b_cublas;
    budget.vram_reserved_runtime_overhead_bytes += extra_runtime_reserved;
    budget.vram_budget_for_arenas_bytes =
        sat_sub_u64(budget.vram_budget_for_arenas_bytes, extra_runtime_reserved);
}

[[nodiscard]] MoeArena* apply_planned_moe_cap(detail::LoadedModelEntry& entry,
                                              uint64_t planned_moe_pages, size_t& old_cap_out) {
    old_cap_out = 0U;
    if (entry.kind != ModelKind::Generate || entry.chat_facade == nullptr ||
        planned_moe_pages == 0ULL) {
        return nullptr;
    }
    MoeArena* moe = entry.chat_facade->arena_handles().moe_arena;
    if (moe != nullptr) {
        old_cap_out = moe->stats().max_pages;
        (void)moe->set_page_cap(static_cast<size_t>(planned_moe_pages));
    }
    return moe;
}

[[nodiscard]] warp_status_t apply_unparked_kv_caps(detail::LoadedModelEntry& entry,
                                                   const LoadPlanOutcome& plan) {
    if (entry.kind != ModelKind::Generate || entry.chat_facade == nullptr ||
        (plan.planned_swa_kv_pages == 0ULL && plan.planned_global_kv_pages == 0ULL)) {
        return WARP_OK;
    }
    if (const warp_status_t cap_st =
            entry.chat_facade->set_kv_max_pages(static_cast<size_t>(plan.planned_swa_kv_pages),
                                                static_cast<size_t>(plan.planned_global_kv_pages));
        cap_st != WARP_OK && cap_st != WARP_ERR_UNSUPPORTED) {
        return cap_st;
    }
    if (const uint64_t facade_kv = entry.chat_facade->memory_snapshot().kv_budget_bytes;
        facade_kv > 0ULL) {
        entry.mem.vram_kv_budget_bytes = facade_kv;
    } else if (plan.feasibility.vram_kv_budget_bytes > 0ULL) {
        entry.mem.vram_kv_budget_bytes = plan.feasibility.vram_kv_budget_bytes;
    }
    return WARP_OK;
}

} // namespace

// Shared Pipeline A / Pipeline B lifecycle and worker helpers (eliminates cross-pipeline code
// duplication while preserving strict per-worker ownership of models_ vs models_b_).
struct PipelineSharedOps {
    struct VictimEvictSpec {
        bool skip_already_parked = false;
        bool remote_is_embed = false;
        ModelLifecycleState draining_state = ModelLifecycleState::DrainingForUnload;
    };

    struct DrainTransitionSpec {
        WarpEngine::PendingTransitionKind kind = WarpEngine::PendingTransitionKind::Unload;
        ModelLifecycleState draining_state = ModelLifecycleState::DrainingForUnload;
        const ControlCommand* cmd = nullptr;
    };

    struct SlabWaitTarget {
        WarpEngine& eng;
        WarpEngine::PipelineChannels& ch;
        const std::deque<WarpEngine::PendingEvent>& pending_events;
        uint32_t bytes = 0U;
        const bool& cancelled_flag;
        bool& stop_requested;
    };

    template <typename LifecycleOps, typename ActionFn>
    [[nodiscard]] static bool
    try_evict_local_victim(LifecycleOps& ops, WarpEngine::LoadedModelEntry& entry,
                           ModelLifecycleState draining_state, const ActionFn& action) {
        using enum ModelLifecycleState;
        if (entry.admission == nullptr || ops.has_pending_transition_for(entry.model_id)) {
            return false;
        }
        ModelLifecycleState prev = Unloaded;
        uint32_t inflight = 0U;
        if (!entry.admission->slot.try_begin_drain(draining_state, prev, &inflight)) {
            return false;
        }
        if (inflight > 0U) {
            (void)entry.admission->slot.try_transition_state(draining_state, prev);
            return false;
        }
        return action(entry);
    }

    template <typename LifecycleOps, typename ActionFn>
    [[nodiscard]] static bool partition_and_evict_victims(LifecycleOps& ops, const WarpEngine& eng,
                                                          detail::LoadedModelMap& local,
                                                          const std::vector<std::string>& victims,
                                                          const VictimEvictSpec& spec,
                                                          std::vector<std::string>& remote_out,
                                                          const ActionFn& action) {
        for (const std::string& victim_id : victims) {
            const auto it = local.find(victim_id);
            if (it == local.end()) {
                if (const auto rec = eng.lookup_admission_record(victim_id);
                    rec != nullptr && ((rec->kind == ModelKind::Embed) == spec.remote_is_embed)) {
                    remote_out.push_back(victim_id);
                }
                continue;
            }
            if (spec.skip_already_parked && it->second.residency == WARP_RESIDENCY_RAM_PARKED) {
                continue;
            }
            if (!try_evict_local_victim(ops, it->second, spec.draining_state, action)) {
                return false;
            }
        }
        return true;
    }

    // Executes make_room with one re-plan retry in case a chosen victim became active between
    // planning and try_begin_drain.
    template <typename LifecycleOps>
    [[nodiscard]] static bool
    make_room_for_plan(LifecycleOps& ops, WarpEngine& eng, const ModelFootprintSpec& spec,
                       const warp_model_config_t& cfg, LoadPlanOutcome& plan) {
        if (plan.parking_plan.victims_to_park.empty() &&
            plan.parking_plan.victims_to_unload.empty()) {
            return true;
        }
        if (ops.execute_parking_plan_once(plan.parking_plan)) {
            return true;
        }
        eng.sync_governor_live_stats();
        plan = eng.rt_.governor.plan_load_or_reconfig(spec, cfg);
        if (!plan.ok()) {
            return false;
        }
        if (plan.parking_plan.victims_to_park.empty() &&
            plan.parking_plan.victims_to_unload.empty()) {
            return true;
        }
        return ops.execute_parking_plan_once(plan.parking_plan);
    }

    template <typename LifecycleOps>
    static void process_ready_transitions(LifecycleOps& ops, detail::LoadedModelMap& models,
                                          std::deque<WarpEngine::PendingTransition>& q) {
        size_t idx = 0U;
        while (idx < q.size()) {
            if (const auto model_it = models.find(q[idx].model_id);
                model_it != models.end() && model_it->second.admission != nullptr &&
                model_it->second.admission->slot.in_flight() != 0U) {
                ++idx;
                continue;
            }
            const WarpEngine::PendingTransition tr = std::move(q[idx]);
            q.erase(q.begin() + static_cast<std::ptrdiff_t>(idx));
            execute_ready_transition(ops, models, tr);
        }
    }

    template <typename LifecycleOps>
    static void execute_ready_transition(LifecycleOps& ops, detail::LoadedModelMap& models,
                                         const WarpEngine::PendingTransition& tr) {
        const auto model_it = models.find(tr.model_id);
        if (model_it == models.end()) {
            complete_command(tr.cmd, WARP_ERR_NOT_FOUND);
            return;
        }
        if (tr.kind == WarpEngine::PendingTransitionKind::Unload) {
            ops.execute_unload_now(tr.model_id);
            if (tr.cmd.kind == ControlCommandKind::ModelLoad && tr.cmd.payload != nullptr) {
                auto payload =
                    std::static_pointer_cast<WarpEngine::ModelLoadPayload>(tr.cmd.payload);
                warp_model_load_result_t unload_res{};
                unload_res.struct_size = sizeof(warp_model_load_result_t);
                unload_res.residency = static_cast<uint32_t>(WARP_RESIDENCY_UNLOADED);
                unload_res.feasible = 1U;
                unload_res.feasibility.feasible = 1U;
                unload_res.feasibility.recommended_residency =
                    static_cast<uint32_t>(WARP_RESIDENCY_UNLOADED);
                payload->result = unload_res;
            }
            complete_command(tr.cmd, WARP_OK);
            return;
        }
        if (tr.kind == WarpEngine::PendingTransitionKind::Park) {
            const warp_status_t st = ops.execute_park_now(model_it->second);
            complete_command(tr.cmd, st);
            return;
        }
        ops.execute_reconfig_transition(model_it->second, tr);
    }

    template <typename LifecycleOps>
    static void
    fail_reconfig_transition(LifecycleOps& ops, const WarpEngine::LoadedModelEntry& entry,
                             const WarpEngine::PendingTransition& tr,
                             WarpEngine::ModelLoadPayload& payload, LoadPlanOutcome& plan,
                             ModelLifecycleState restored_state, warp_status_t err_st) {
        plan.feasibility.feasible = 0U;
        payload.result = make_load_result_from_plan(plan);
        ops.publish_settled_state(entry, restored_state);
        complete_command(tr.cmd, err_st);
    }

    template <typename LifecycleOps>
    [[nodiscard]] static warp_status_t
    prepare_reconfig_plan(LifecycleOps& ops, WarpEngine& eng,
                          const WarpEngine::LoadedModelEntry& entry,
                          const WarpEngine::PendingTransition& tr,
                          WarpEngine::ModelLoadPayload& payload, LoadPlanOutcome& out_plan) {
        warp_model_config_t req_cfg = make_c_config_from_payload(payload);
        if (req_cfg.target_residency == static_cast<uint32_t>(WARP_TARGET_RESIDENCY_AUTO)) {
            req_cfg.target_residency =
                static_cast<uint32_t>(residency_to_target(lifecycle_to_residency(tr.prev_state)));
        }
        eng.sync_governor_live_stats();
        out_plan = eng.rt_.governor.plan_load_or_reconfig(entry.spec, req_cfg);
        if (!out_plan.ok()) {
            payload.result = make_load_result_from_plan(out_plan);
            return out_plan.status;
        }
        if (out_plan.resolved.target_residency == WARP_RESIDENCY_RAM_PARKED && !entry.parkable) {
            payload.result = make_load_result_from_plan(out_plan);
            payload.result.feasible = 0U;
            return WARP_ERR_UNSUPPORTED;
        }
        if (!make_room_for_plan(ops, eng, entry.spec, req_cfg, out_plan)) {
            out_plan.feasibility.feasible = 0U;
            out_plan.feasibility.infeasible_reason =
                static_cast<uint32_t>(WARP_INFEASIBLE_VRAM_BUDGET);
            payload.result = make_load_result_from_plan(out_plan);
            return WARP_REFUSED_CAPACITY;
        }
        ops.sync_accounting();
        return WARP_OK;
    }

    template <typename LifecycleOps>
    [[nodiscard]] static bool begin_drain_transition(LifecycleOps& ops, WarpEngine& eng,
                                                     detail::LoadedModelMap& models,
                                                     std::deque<WarpEngine::PendingTransition>& q,
                                                     const WarpEngine::LoadedModelEntry& entry,
                                                     const DrainTransitionSpec& spec) {
        ModelLifecycleState prev_state = ModelLifecycleState::VramActive;
        uint32_t inflight = 0U;
        if (entry.admission == nullptr ||
            !entry.admission->slot.try_begin_drain(spec.draining_state, prev_state, &inflight)) {
            return false;
        }
        (void)eng.rt_.governor.update_model_state(entry.model_id, spec.draining_state);
        {
            const std::scoped_lock lock(eng.state_mu_);
            if (WarpEngine::ModelSnapshot* snap =
                    find_snapshot_locked(eng.shared_.model_snapshots, entry.model_id);
                snap != nullptr) {
                snap->lifecycle_state = spec.draining_state;
            }
        }
        WarpEngine::PendingTransition tr{
            .kind = spec.kind,
            .model_id = entry.model_id,
            .prev_state = prev_state,
            .draining_state = spec.draining_state,
            .cmd = *spec.cmd,
        };
        if (inflight == 0U) {
            execute_ready_transition(ops, models, tr);
        } else {
            q.push_back(std::move(tr));
        }
        return true;
    }

    template <typename LifecycleOps>
    static void handle_existing_model_reconfig(LifecycleOps& ops, WarpEngine& eng,
                                               const WarpEngine::LoadedModelEntry& entry,
                                               WarpEngine::ModelLoadPayload& payload,
                                               const ControlCommand& cmd) {
        if (ops.has_pending_transition_for(entry.model_id)) {
            complete_command(cmd, WARP_ERR_BUSY);
            return;
        }
        const warp_model_config_t req_cfg = make_c_config_from_payload(payload);
        eng.sync_governor_live_stats();
        const LoadPlanOutcome plan = eng.rt_.governor.plan_load_or_reconfig(entry.spec, req_cfg);
        if (!plan.ok()) {
            payload.result = make_load_result_from_plan(plan);
            complete_command(cmd, plan.status);
            return;
        }
        if (plan.resolved.target_residency == WARP_RESIDENCY_RAM_PARKED && !entry.parkable) {
            payload.result = make_load_result_from_plan(plan);
            payload.result.feasible = 0U;
            complete_command(cmd, WARP_ERR_UNSUPPORTED);
            return;
        }
        const bool is_unload = (plan.resolved.target_residency == WARP_RESIDENCY_UNLOADED);
        const auto kind = is_unload ? WarpEngine::PendingTransitionKind::Unload
                                    : WarpEngine::PendingTransitionKind::Reconfig;
        const ModelLifecycleState draining = is_unload ? ModelLifecycleState::DrainingForUnload
                                                       : ModelLifecycleState::DrainingForReconfig;
        if (!ops.begin_drain_transition(entry, kind, draining, cmd)) {
            complete_command(cmd, WARP_ERR_BUSY);
        }
    }

    template <typename LifecycleOps, typename UnparkFn>
    static void
    handle_set_residency_active(LifecycleOps& ops, WarpEngine& eng,
                                WarpEngine::LoadedModelEntry& entry, const ControlCommand& cmd,
                                const std::shared_ptr<WarpEngine::ModelAdmissionRecord>& react_rec,
                                UnparkFn&& unpark_fn) {
        auto active_react_rec = react_rec;
        std::shared_ptr<std::promise<warp_status_t>> worker_react_promise;
        auto finish_cmd = [&active_react_rec, &worker_react_promise, &cmd](warp_status_t st) {
            clear_reactivation_state(active_react_rec);
            if (worker_react_promise != nullptr) {
                worker_react_promise->set_value(st);
                worker_react_promise.reset();
            }
            complete_command(cmd, st);
        };

        if (entry.residency == WARP_RESIDENCY_VRAM_ACTIVE) {
            finish_cmd(WARP_OK);
            return;
        }
        if (entry.admission == nullptr) {
            finish_cmd(WARP_ERR_INTERNAL);
            return;
        }
        if (const std::optional<warp_status_t> early_status = acquire_unpark_slot_transition(
                entry.admission, react_rec != nullptr, worker_react_promise, active_react_rec);
            early_status.has_value()) {
            finish_cmd(*early_status);
            return;
        }

        (void)eng.rt_.governor.update_model_state(entry.model_id,
                                                  ModelLifecycleState::Reactivating);
        const warp_model_config_t active_cfg = make_c_config_from_resolved(
            entry.model_id, entry.active_config, WARP_TARGET_RESIDENCY_VRAM_ACTIVE);
        if (const warp_status_t st = unpark_fn(active_cfg); st != WARP_OK) {
            sync_residency_from_manager(eng.rt_.residency_manager.get(), entry);
            ops.publish_settled_state(entry, residency_to_settled_lifecycle(entry.residency));
            finish_cmd(st);
            return;
        }

        entry.admission->last_active_ns.store(monotonic_ns());
        ops.publish_settled_state(entry, ModelLifecycleState::VramActive);
        finish_cmd(WARP_OK);
    }

    template <typename LifecycleOps>
    static void dispatch_set_residency_for_entry(
        LifecycleOps& ops, WarpEngine::LoadedModelEntry& entry, const ControlCommand& cmd,
        const std::shared_ptr<WarpEngine::ModelAdmissionRecord>& react_rec) {
        auto fail_early = [&react_rec, &cmd](warp_status_t st) {
            clear_reactivation_state(react_rec);
            complete_command(cmd, st);
        };
        if (cmd.target_residency != WARP_RESIDENCY_UNLOADED &&
            cmd.target_residency != WARP_RESIDENCY_VRAM_ACTIVE &&
            cmd.target_residency != WARP_RESIDENCY_RAM_PARKED) {
            fail_early(WARP_ERR_INVALID_ARG);
            return;
        }
        if (ops.has_pending_transition_for(entry.model_id)) {
            fail_early(WARP_ERR_BUSY);
            return;
        }
        if (cmd.target_residency == WARP_RESIDENCY_VRAM_ACTIVE) {
            ops.handle_set_residency_active(entry, cmd, react_rec);
            return;
        }
        if (cmd.target_residency == WARP_RESIDENCY_RAM_PARKED) {
            if (entry.residency == WARP_RESIDENCY_RAM_PARKED) {
                complete_command(cmd, WARP_OK);
                return;
            }
            if (!entry.parkable) {
                complete_command(cmd, WARP_ERR_UNSUPPORTED);
                return;
            }
            if (!ops.begin_drain_transition(entry, WarpEngine::PendingTransitionKind::Park,
                                            ModelLifecycleState::DrainingForPark, cmd)) {
                complete_command(cmd, WARP_ERR_BUSY);
            }
            return;
        }
        if (!ops.begin_drain_transition(entry, WarpEngine::PendingTransitionKind::Unload,
                                        ModelLifecycleState::DrainingForUnload, cmd)) {
            complete_command(cmd, WARP_ERR_BUSY);
        }
    }

    template <typename HandleCmdFn>
    static void drain_and_handle_controls(std::deque<ControlCommand>& deferred,
                                          ControlChannel<WarpEngine::SubmitItem>& channel,
                                          bool& stop_requested, bool defer_structural,
                                          HandleCmdFn&& handle_cmd) {
        if (!defer_structural) {
            while (!deferred.empty()) {
                const ControlCommand cmd = std::move(deferred.front());
                deferred.pop_front();
                if (stop_requested) {
                    cancel_command_completion(cmd);
                } else {
                    handle_cmd(cmd, stop_requested);
                }
            }
        }
        std::vector<ControlCommand> controls;
        (void)channel.drain_controls(controls);
        for (ControlCommand& cmd : controls) {
            if (stop_requested) {
                cancel_command_completion(cmd);
                continue;
            }
            if (defer_structural && is_structural_control(cmd.kind)) {
                deferred.push_back(std::move(cmd));
                continue;
            }
            handle_cmd(cmd, stop_requested);
        }
        if (stop_requested) {
            while (!deferred.empty()) {
                const ControlCommand cmd = std::move(deferred.front());
                deferred.pop_front();
                cancel_command_completion(cmd);
            }
        }
    }

    template <typename FlushFn, typename DrainControlsFn>
    static void finalize_slab_request_events(uint64_t req_id, warp_status_t emit_st,
                                             bool was_cancelled, bool& stop_requested,
                                             std::deque<WarpEngine::PendingEvent>& pending_events,
                                             FlushFn&& flush_events,
                                             DrainControlsFn&& drain_controls) {
        if (stop_requested) {
            drain_controls(stop_requested, /*defer_structural=*/false);
            return;
        }
        if (was_cancelled || emit_st == WARP_ERR_CANCELLED) {
            pending_events.push_back(WarpEngine::PendingEvent{
                .event = make_terminal_event(req_id, WARP_ERR_CANCELLED, WARP_EVENT_COMPLETE,
                                             WARP_FINISH_CANCELLED),
            });
        } else if (emit_st != WARP_OK) {
            pending_events.push_back(WarpEngine::PendingEvent{
                .event = make_terminal_event(req_id, emit_st, WARP_EVENT_ERROR, WARP_FINISH_ERROR),
            });
        }
        (void)flush_events();
        drain_controls(stop_requested, /*defer_structural=*/false);
    }

    template <typename PreSpinFn, typename DrainControlsFn, typename FlushFn>
    [[nodiscard]] static warp_status_t
    wait_for_slab_event_space(const SlabWaitTarget& target, const PreSpinFn& pre_spin,
                              const DrainControlsFn& drain_controls, const FlushFn& flush_events) {
        const auto has_space = [&target] {
            return target.pending_events.empty() &&
                   target.ch.spsc_ring.free_space_producer(1ULL) >= 1ULL &&
                   target.ch.output_slabs.has_available(target.bytes);
        };
        while (true) {
            pre_spin();
            drain_controls(target.stop_requested, /*defer_structural=*/true);
            if (target.stop_requested || target.cancelled_flag) {
                return WARP_ERR_CANCELLED;
            }
            (void)flush_events();
            if (has_space()) {
                return WARP_OK;
            }
            target.ch.control_channel.clear_space_pending();
            (void)flush_events();
            if (has_space()) {
                return WARP_OK;
            }
            target.eng.counters_.spsc_backpressure_stalls.fetch_add(1ULL);
            (void)target.ch.control_channel.wait_for_work_or_space(kBackpressureWaitTimeout,
                                                                   /*wake_on_submit=*/false);
        }
    }
};

// Model lifecycle controller owning load, hot reconfig, parking/unparking, unload,
// MemoryGovernor accounting reconciliation, and cached telemetry snapshots.
struct ModelLifecycleOps {
    WarpEngine& eng;

    struct SafePointChatLookup {
        WarpEngine* engine = nullptr;
        std::string model_id;

        template <typename Fn, typename Fallback>
        auto with_entry(Fn&& fn, Fallback fallback) const {
            return engine->run_on_worker_a_safepoint(
                [engine = engine, &model_id = model_id, &fn, fallback] {
                    const auto it = engine->models_.find(model_id);
                    if (it == engine->models_.end() || it->second.chat_facade == nullptr) {
                        return fallback;
                    }
                    return fn(it->second);
                });
        }

        template <typename Fn, typename Fallback> auto with_chat(Fn&& fn, Fallback fallback) const {
            return with_entry(
                [&fn](const detail::LoadedModelEntry& entry) { return fn(*entry.chat_facade); },
                fallback);
        }

        template <typename Fn, typename Fallback> auto with_moe(Fn&& fn, Fallback fallback) const {
            return with_chat(
                [&fn, fallback](scheduler::PipeAEngineFacade& chat) {
                    MoeArena* const moe = chat.arena_handles().moe_arena;
                    if (moe == nullptr) {
                        return fallback;
                    }
                    return fn(*moe);
                },
                fallback);
        }
    };

    void sync_accounting() { reconcile_and_sync_accounting(); }

    void publish_settled_state(const WarpEngine::LoadedModelEntry& entry,
                               ModelLifecycleState settled_state) {
        publish_settled_model_state(entry, settled_state);
    }

    void reconcile_and_sync_accounting() {
        const std::scoped_lock acct_lock(eng.accounting_mu_);
        std::optional<uint64_t> live_pinned;
        std::optional<uint64_t> live_graphs;
        std::optional<uint64_t> live_parked;
        std::optional<uint64_t> live_mlocked;

        if (eng.rt_.bindings.pinned_host_memory != nullptr) {
            const PinnedHostMemory& pinned = *eng.rt_.bindings.pinned_host_memory;
            live_pinned = pinned.active_pinned_bytes();
            live_parked = pinned.active_parked_bytes();
            live_mlocked = pinned.active_mlocked_bytes();
        } else if (eng.rt_.residency_manager != nullptr) {
            const ResidencySummary rsum = eng.rt_.residency_manager->summary();
            live_parked = rsum.active_host_parked_bytes;
            live_mlocked = rsum.active_host_mlocked_bytes;
        }
        if (eng.rt_.bindings.graphs_budget != nullptr) {
            live_graphs = eng.rt_.bindings.graphs_budget->reserved_bytes();
        }

        const VramAccountingSnapshot acct = eng.rt_.governor.reconcile_vram_accounting(
            live_pinned, live_graphs, live_parked, live_mlocked);

        if (eng.rt_.bindings.reservoir != nullptr && acct.recommended_reservoir_max_pages > 0ULL) {
            // PhysicalPageReservoir::max_pages includes the 1 dedicated 2 MiB Zero-Page.
            const uint64_t min_pages =
                static_cast<uint64_t>(eng.rt_.bindings.reservoir->in_use_pages()) + 1ULL;
            eng.rt_.bindings.reservoir->set_max_pages(
                std::max<uint64_t>(min_pages, acct.recommended_reservoir_max_pages + 1ULL));
        }

        const uint64_t scratch_bytes =
            compute_vram_scratch_bytes(eng.rt_.bindings, eng.config_.prober_result);
        const std::scoped_lock lock(eng.state_mu_);
        eng.shared_.last_accounting = acct;
        eng.shared_.vram_scratch_bytes = scratch_bytes;
    }

    void sync_governor_live_generate_footprint(std::string_view id,
                                               const detail::LoadedModelEntry& entry, bool active) {
        std::optional<RegisteredModelRecord> gov_rec = eng.rt_.governor.find_model(id);
        if (!gov_rec.has_value()) {
            return;
        }
        gov_rec->active_config.speculative = entry.active_config.speculative;
        gov_rec->active_config.vision_mode = entry.active_config.vision_mode;
        gov_rec->vram_weights_bytes = entry.mem.vram_weights_bytes;
        gov_rec->vision.vram_bytes = active ? entry.mem.vision.vram_bytes : 0ULL;
        gov_rec->vision.pinned_bytes = entry.mem.vision.pinned_bytes;
        gov_rec->moe.vram_mapped_bytes = active ? entry.mem.moe.vram_bytes : 0ULL;
        gov_rec->moe.hot_experts = active ? entry.mem.moe.hot_experts : 0U;
        gov_rec->moe.total_experts = entry.mem.moe.total_experts;
        gov_rec->vram_gdn_bytes = active ? entry.mem.vram_gdn_bytes : 0ULL;
        gov_rec->host.pinned_ram_bytes = entry.mem.host.pinned_ram_bytes;
        gov_rec->host.ple_bytes = entry.mem.host.ple_bytes;
        if (entry.admission != nullptr) {
            gov_rec->in_flight_requests = entry.admission->slot.in_flight();
        }
        (void)eng.rt_.governor.update_model_footprint(id, *gov_rec);
    }

    [[nodiscard]] ModelTelemetry collect_generate_telemetry(std::string_view id,
                                                            detail::LoadedModelEntry& entry,
                                                            scheduler::EngineMetrics& agg,
                                                            uint64_t& agg_vram_moe_bytes) {
        scheduler::PipeAEngineFacade& facade = *entry.chat_facade;
        const scheduler::EngineMetrics m = facade.metrics();
        const scheduler::EngineMemorySnapshot mem = facade.memory_snapshot();
        const scheduler::EngineArenaHandles arenas = facade.arena_handles();
        const MoeArena* moe = arenas.moe_arena;
        const bool active = (entry.residency == WARP_RESIDENCY_VRAM_ACTIVE);
        const uint32_t facade_moe_total = facade_moe_total_experts(mem, moe);
        const uint32_t live_moe_total =
            (facade_moe_total > 0U) ? facade_moe_total : entry.mem.moe.total_experts;

        uint64_t graphs_bytes = 0ULL;
        uint64_t live_weights = entry.mem.vram_weights_bytes;
        uint64_t live_moe_bytes = 0ULL;
        uint64_t live_vision_vram = 0ULL;
        uint64_t live_gdn_vram = 0ULL;
        const uint64_t live_vision_pinned = mem.pinned_vision_bytes;
        const uint64_t live_gdn_pinned = mem.pinned_gdn_snapshot_bytes;
        const uint64_t live_ple_host =
            (mem.host_ple_bytes > 0ULL) ? mem.host_ple_bytes : entry.mem.host.ple_bytes;
        uint32_t live_moe_hot = 0U;
        warp_speculative_mode_t live_spec = entry.active_config.speculative;
        const scheduler::MediaCapabilities media_caps = facade.media_capabilities();
        const warp_vision_mode_t live_vis_mode = media_caps.vision.has_weights
                                                     ? media_caps.vision.active_mode
                                                     : entry.active_config.vision_mode;
        if (active) {
            graphs_bytes = mem.graphs_reserved_bytes;
            live_weights = facade_total_vram_weights_bytes(facade, mem);
            live_moe_bytes = facade_vram_moe_bytes(mem, moe);
            live_vision_vram = mem.vram_vision_bytes;
            const gdn::GdnStatePool* gdn = arenas.gdn_state_pool;
            const uint64_t facade_gdn_vram = facade_vram_gdn_bytes(mem, gdn);
            live_gdn_vram = (facade_gdn_vram > 0ULL || gdn != nullptr) ? facade_gdn_vram
                                                                       : entry.mem.vram_gdn_bytes;
            live_moe_hot = facade_moe_hot_experts(mem, moe);
            live_spec = facade.active_speculative_mode();
            agg.vram_weights_bytes += live_weights;
            agg_vram_moe_bytes += live_moe_bytes;
        }

        const bool gdn_vram_changed = (entry.mem.vram_gdn_bytes != live_gdn_vram);
        const bool live_changed = (entry.mem.moe.vram_bytes != live_moe_bytes) ||
                                  (entry.mem.moe.hot_experts != live_moe_hot) ||
                                  (entry.mem.moe.total_experts != live_moe_total) ||
                                  (entry.mem.vram_weights_bytes != live_weights) ||
                                  gdn_vram_changed ||
                                  (entry.mem.host.pinned_gdn_snapshot_bytes != live_gdn_pinned) ||
                                  (entry.mem.host.ple_bytes != live_ple_host) ||
                                  (entry.mem.vision.vram_bytes != live_vision_vram) ||
                                  (entry.mem.vision.pinned_bytes != live_vision_pinned) ||
                                  (entry.active_config.speculative != live_spec) ||
                                  (entry.active_config.vision_mode != live_vis_mode);

        entry.mem.vram_graphs_bytes = graphs_bytes;
        entry.mem.moe.vram_bytes = live_moe_bytes;
        entry.mem.vram_gdn_bytes = live_gdn_vram;
        sync_gdn_pinned_ram_delta(entry.mem.host, live_gdn_pinned);
        entry.mem.host.ple_bytes = live_ple_host;
        entry.mem.vision.vram_bytes = live_vision_vram;
        entry.mem.vision.pinned_bytes = live_vision_pinned;
        entry.mem.moe.hot_experts = live_moe_hot;
        entry.mem.moe.total_experts = live_moe_total;
        entry.mem.vram_weights_bytes = live_weights;
        entry.active_config.speculative = live_spec;
        entry.active_config.vision_mode = live_vis_mode;
        sync_entry_media_presence(entry, media_caps);
        if (gdn_vram_changed) {
            sync_va_gdn_arena(entry);
        }
        if (live_changed) {
            sync_governor_live_generate_footprint(id, entry, active);
        }
        accumulate_generate_metrics(agg, m);

        return ModelTelemetry{
            .model_id = std::string(id),
            .vram_weights_bytes = active ? live_weights : 0ULL,
            .vram_kv_bytes = m.vram_kv_bytes,
            .vram_gdn_bytes = live_gdn_vram,
            .pinned_ram_bytes = entry.mem.host.pinned_ram_bytes,
            .pinned_gdn_snapshot_bytes = live_gdn_pinned,
            .host_ple_bytes = live_ple_host,
            .vram_graphs_bytes = graphs_bytes,
            .vram_moe_bytes = live_moe_bytes,
            .media =
                MediaTelemetry{
                    .vram_vision_bytes = live_vision_vram,
                    .pinned_vision_bytes = live_vision_pinned,
                    .vision_mode = entry.active_config.vision_mode,
                    .has_vision_mode = true,
                    .has_vision = entry.mem.vision.present,
                    .has_audio = entry.mem.audio.present,
                },
            .moe_hot_experts = live_moe_hot,
            .moe_total_experts = live_moe_total,
            .speculative = entry.active_config.speculative,
            .has_speculative = true,
            .has_gdn_ple = true,
        };
    }

    [[nodiscard]] static ModelTelemetry collect_classify_telemetry(std::string_view id,
                                                                   detail::LoadedModelEntry& entry,
                                                                   scheduler::EngineMetrics& agg) {
        const bool active = (entry.residency == WARP_RESIDENCY_VRAM_ACTIVE);
        const uint64_t graphs_bytes =
            active ? entry.classify_facade->graphs_reserved_bytes() : 0ULL;
        entry.mem.vram_graphs_bytes = graphs_bytes;
        if (active) {
            agg.vram_weights_bytes += entry.mem.vram_weights_bytes;
        }
        return ModelTelemetry{
            .model_id = std::string(id),
            .vram_weights_bytes = active ? entry.mem.vram_weights_bytes : 0ULL,
            .vram_kv_bytes = 0ULL,
            .vram_graphs_bytes = graphs_bytes,
        };
    }

    void refresh_cached_metrics() {
        scheduler::EngineMetrics agg{};
        uint64_t agg_vram_moe_bytes = 0ULL;
        std::vector<ModelTelemetry> per_model;
        per_model.reserve(eng.models_.size());

        for (auto& [id, entry] : eng.models_) {
            if (entry.kind == ModelKind::Generate && entry.chat_facade != nullptr) {
                per_model.push_back(collect_generate_telemetry(id, entry, agg, agg_vram_moe_bytes));
            } else if (entry.kind == ModelKind::Classify && entry.classify_facade != nullptr) {
                per_model.push_back(collect_classify_telemetry(id, entry, agg));
            }
        }

        const uint64_t scratch_bytes =
            compute_vram_scratch_bytes(eng.rt_.bindings, eng.config_.prober_result);
        const std::scoped_lock lock(eng.state_mu_);
        eng.shared_.cached_metrics = agg;
        eng.shared_.vram_moe_bytes = agg_vram_moe_bytes;
        eng.shared_.vram_scratch_bytes = scratch_bytes;
        for (const ModelTelemetry& tel : per_model) {
            apply_model_telemetry_locked(eng.shared_.model_snapshots, tel);
        }
    }

    void register_admission_record(const std::shared_ptr<WarpEngine::ModelAdmissionRecord>& rec) {
        const std::unique_lock lock(eng.admission_dir_mu_);
        eng.admission_dir_.push_back(rec);
    }

    void unregister_admission_record(std::string_view model_id) {
        const std::unique_lock lock(eng.admission_dir_mu_);
        std::erase_if(eng.admission_dir_,
                      [model_id](const std::shared_ptr<WarpEngine::ModelAdmissionRecord>& r) {
                          return r->model_id == model_id;
                      });
    }

    [[nodiscard]] bool has_pending_transition_for(std::string_view model_id) const noexcept {
        return std::ranges::any_of(eng.worker_state_.pending_transitions,
                                   [model_id](const WarpEngine::PendingTransition& tr) noexcept {
                                       return tr.model_id == model_id;
                                   });
    }

    void register_va_moe_arena(const detail::LoadedModelEntry& stored) {
        if (stored.kind != ModelKind::Generate || stored.chat_facade == nullptr) {
            return;
        }
        MoeArena* const initial_moe = stored.chat_facade->arena_handles().moe_arena;
        if (initial_moe == nullptr) {
            return;
        }
        GovernorArenaDescriptor desc =
            initial_moe->make_governor_descriptor(stored.model_id + ":va_moe", stored.model_id);
        auto ctx = std::make_shared<SafePointChatLookup>(
            SafePointChatLookup{.engine = &eng, .model_id = stored.model_id});
        desc.callbacks.mapped_pages_fn = [ctx] {
            return ctx->with_moe([](const MoeArena& moe) { return moe.stats().mapped_pages; },
                                 size_t{0U});
        };
        desc.callbacks.reclaimable_pages_fn = [ctx] {
            return ctx->with_moe([](const MoeArena& moe) { return moe.reclaimable_pages(); },
                                 size_t{0U});
        };
        desc.callbacks.reclaim_pages_fn = [ctx](size_t max_pages) {
            return ctx->with_moe(
                [max_pages](MoeArena& moe) { return moe.reclaim_pages(max_pages); }, size_t{0U});
        };
        desc.callbacks.set_page_cap_fn = [ctx](size_t new_cap) {
            return ctx->with_moe([new_cap](MoeArena& moe) { return moe.set_page_cap(new_cap); },
                                 WARP_ERR_NOT_FOUND);
        };
        desc.callbacks.restore_pages_fn = [ctx](size_t max_pages) {
            return ctx->with_chat(
                [max_pages](scheduler::PipeAEngineFacade& chat) {
                    return (chat.arena_handles().moe_arena != nullptr)
                               ? chat.restore_borrowed_moe_pages(max_pages)
                               : size_t{0U};
                },
                size_t{0U});
        };
        (void)eng.rt_.governor.register_arena(desc);
    }

    void register_va_kv_arena(const detail::LoadedModelEntry& stored) {
        if (stored.kind != ModelKind::Generate || stored.chat_facade == nullptr) {
            return;
        }
        auto ctx = std::make_shared<SafePointChatLookup>(
            SafePointChatLookup{.engine = &eng, .model_id = stored.model_id});

        GovernorArenaDescriptor kv_desc{};
        kv_desc.arena_id = stored.model_id + ":va_kv";
        kv_desc.owner_model_id = stored.model_id;
        kv_desc.accounting_class = ArenaAccountingClass::VramElasticKv;
        kv_desc.concurrency_scaled = true;
        kv_desc.page_bytes = kVmmPageBytes;
        kv_desc.callbacks.mapped_pages_fn = [ctx] {
            return ctx->with_chat(
                [](const scheduler::PipeAEngineFacade& chat) {
                    const scheduler::EngineMemorySnapshot mem = chat.memory_snapshot();
                    return static_cast<size_t>(
                        (mem.kv_swa_mapped_bytes + mem.kv_global_mapped_bytes) / kVmmPageBytes);
                },
                size_t{0U});
        };
        kv_desc.callbacks.reclaimable_pages_fn = [ctx] {
            return ctx->with_chat(
                [](const scheduler::PipeAEngineFacade& chat) {
                    return chat.reclaimable_kv_pages();
                },
                size_t{0U});
        };
        kv_desc.callbacks.reclaim_pages_fn = [ctx](size_t max_pages) {
            return ctx->with_chat(
                [max_pages](scheduler::PipeAEngineFacade& chat) {
                    return chat.evict_unpinned_kv_pages(max_pages);
                },
                size_t{0U});
        };
        (void)eng.rt_.governor.register_arena(kv_desc);
    }

    void sync_va_gdn_arena(const detail::LoadedModelEntry& stored) {
        if (stored.kind != ModelKind::Generate || stored.chat_facade == nullptr) {
            return;
        }
        const std::string arena_id = stored.model_id + ":va_gdn";
        (void)eng.rt_.governor.unregister_arena(arena_id);

        const gdn::GdnStatePool* pool = stored.chat_facade->arena_handles().gdn_state_pool;
        const uint64_t facade_gdn_bytes =
            facade_vram_gdn_bytes(stored.chat_facade->memory_snapshot(), pool);
        if (const bool has_gdn = (pool != nullptr) || (facade_gdn_bytes > 0ULL) ||
                                 (stored.mem.vram_gdn_bytes > 0ULL) || stored.spec.has_gdn_state();
            !has_gdn) {
            return;
        }

        const bool active = (stored.residency == WARP_RESIDENCY_VRAM_ACTIVE);
        const uint64_t active_gdn_bytes = (facade_gdn_bytes > 0ULL || pool != nullptr)
                                              ? facade_gdn_bytes
                                              : stored.mem.vram_gdn_bytes;
        auto ctx = std::make_shared<SafePointChatLookup>(
            SafePointChatLookup{.engine = &eng, .model_id = stored.model_id});

        GovernorArenaDescriptor gdn_desc{};
        gdn_desc.arena_id = arena_id;
        gdn_desc.owner_model_id = stored.model_id;
        gdn_desc.accounting_class = ArenaAccountingClass::VramGdnState;
        gdn_desc.concurrency_scaled = true;
        gdn_desc.fixed_bytes = active ? active_gdn_bytes : 0ULL;
        gdn_desc.page_bytes = kVmmPageBytes;
        gdn_desc.callbacks.mapped_pages_fn = [ctx] {
            return ctx->with_entry(
                [](const detail::LoadedModelEntry& entry) {
                    if (const gdn::GdnStatePool* gdn =
                            entry.chat_facade->arena_handles().gdn_state_pool;
                        gdn != nullptr && gdn->valid()) {
                        return gdn->metrics().mapped_pages;
                    }
                    if (entry.residency != WARP_RESIDENCY_VRAM_ACTIVE) {
                        return size_t{0U};
                    }
                    const uint64_t bytes = entry.chat_facade->memory_snapshot().vram_gdn_bytes;
                    return static_cast<size_t>((bytes > 0ULL ? bytes : entry.mem.vram_gdn_bytes) /
                                               kVmmPageBytes);
                },
                size_t{0U});
        };
        (void)eng.rt_.governor.register_arena(gdn_desc);
    }

    void publish_settled_model_state(const WarpEngine::LoadedModelEntry& entry,
                                     ModelLifecycleState settled_state) {
        using enum ModelLifecycleState;
        if (entry.kind == ModelKind::Generate) {
            sync_va_gdn_arena(entry);
            maybe_grow_staging_pool_for_vision(entry);
        }
        const uint64_t ts =
            (entry.admission != nullptr) ? entry.admission->last_active_ns.load() : monotonic_ns();
        (void)eng.rt_.governor.update_model_footprint(
            entry.model_id, build_governor_record(entry, settled_state, ts));
        {
            const std::scoped_lock lock(eng.state_mu_);
            if (WarpEngine::ModelSnapshot* snap =
                    find_snapshot_locked(eng.shared_.model_snapshots, entry.model_id);
                snap != nullptr) {
                sync_snapshot_from_entry_locked(*snap, entry, settled_state);
            }
        }
        if (entry.admission != nullptr) {
            if (settled_state == VramActive) {
                sync_admission_media_caps(*entry.admission, entry);
                const auto [swa_cap, global_cap] = resolve_kv_block_caps(
                    entry, entry.planned_swa_kv_pages, entry.planned_global_kv_pages);
                (void)entry.admission->slot.finish_transition(VramActive, entry.max_batch, swa_cap,
                                                              global_cap);
            } else {
                (void)entry.admission->slot.finish_transition(settled_state, 0U, 0U, 0U);
            }
        }
        reconcile_and_sync_accounting();
        if (entry.kind != ModelKind::Embed) {
            refresh_cached_metrics();
        }
    }

    // Executes an immediate unload of a model already in DrainingForUnload with in_flight == 0.
    void execute_unload_now(std::string_view model_id) {
        const auto model_it = eng.models_.find(model_id);
        if (model_it == eng.models_.end()) {
            return;
        }
        const std::string owned_id = model_it->second.model_id;
        const std::shared_ptr<WarpEngine::ModelAdmissionRecord> rec = model_it->second.admission;

        if (eng.rt_.residency_manager != nullptr) {
            (void)eng.rt_.residency_manager->prepare_unload(owned_id, 0U);
        }
        (void)eng.rt_.governor.unregister_arena(owned_id + ":va_gdn");
        (void)eng.rt_.governor.unregister_arena(owned_id + ":va_moe");
        (void)eng.rt_.governor.unregister_arena(owned_id + ":va_kv");
        (void)eng.rt_.governor.unregister_model(owned_id);

        if (rec != nullptr) {
            (void)rec->slot.finish_transition(ModelLifecycleState::Unloaded, 0U, 0U, 0U);
            clear_reactivation_state(rec);
        }
        unregister_admission_record(owned_id);
        {
            const std::scoped_lock lock(eng.state_mu_);
            std::erase_if(eng.shared_.model_snapshots,
                          [&owned_id](const auto& snap) { return snap.model_id == owned_id; });
        }
        eng.models_.erase(model_it);
        reconcile_and_sync_accounting();
        refresh_cached_metrics();
    }

    // Executes an immediate park of a model already in DrainingForPark with in_flight == 0.
    // Retains freed 2 MiB physical handles in LIFO PhysicalPageReservoir (Gate C1 winner).
    [[nodiscard]] warp_status_t execute_park_now(WarpEngine::LoadedModelEntry& entry) {
        const warp_status_t st = eng.rt_.residency_manager->park(entry.model_id, 0U);
        sync_residency_from_manager(eng.rt_.residency_manager.get(), entry);

        const ModelLifecycleState final_state = residency_to_settled_lifecycle(entry.residency);
        if (final_state == ModelLifecycleState::RamParked) {
            entry.mem.vram_graphs_bytes = 0ULL;
            entry.mem.vram_gdn_bytes = 0ULL;
            entry.mem.moe.vram_bytes = 0ULL;
            entry.mem.vision.vram_bytes = 0ULL;
            entry.mem.audio.vram_bytes = 0ULL;
            entry.mem.moe.hot_experts = 0U;
            sync_drafter_pinned_ram_delta(entry.mem.host, 0ULL);
        }
        publish_settled_model_state(entry, final_state);
        return st;
    }

    // Attempts to execute a ParkingPlan by atomically verifying each idle victim via
    // try_begin_drain (in_flight == 0) before unloading/parking it. Partitioned across Pipeline A
    // (`eng.models_`) and Pipeline B (`eng.models_b_`), delegating Pipeline B victims synchronously
    // to `workers_.b` while pumping Worker A safe-point requests to guarantee zero deadlock.
    [[nodiscard]] bool execute_parking_plan_once(const ParkingPlan& plan) {
        using enum ModelLifecycleState;
        ParkingPlan pipe_b_plan{};
        if (!PipelineSharedOps::partition_and_evict_victims(
                *this, eng, eng.models_, plan.victims_to_unload,
                PipelineSharedOps::VictimEvictSpec{
                    .skip_already_parked = false,
                    .remote_is_embed = true,
                    .draining_state = DrainingForUnload,
                },
                pipe_b_plan.victims_to_unload, [this](const WarpEngine::LoadedModelEntry& entry) {
                    execute_unload_now(entry.model_id);
                    return true;
                })) {
            return false;
        }
        if (!PipelineSharedOps::partition_and_evict_victims(
                *this, eng, eng.models_, plan.victims_to_park,
                PipelineSharedOps::VictimEvictSpec{
                    .skip_already_parked = true,
                    .remote_is_embed = true,
                    .draining_state = DrainingForPark,
                },
                pipe_b_plan.victims_to_park, [this](WarpEngine::LoadedModelEntry& entry) {
                    return execute_park_now(entry) == WARP_OK;
                })) {
            return false;
        }
        if (pipe_b_plan.victims_to_unload.empty() && pipe_b_plan.victims_to_park.empty()) {
            return true;
        }
        if (eng.pipe_b_.control_channel.is_shutdown_requested()) {
            return false;
        }
        auto promise = std::make_shared<std::promise<warp_status_t>>();
        std::future<warp_status_t> fut = promise->get_future();
        ControlCommand b_cmd{};
        b_cmd.kind = ControlCommandKind::ExecuteParkingPlan;
        b_cmd.payload = std::make_shared<ParkingPlan>(std::move(pipe_b_plan));
        b_cmd.completion = std::move(promise);
        eng.pipe_b_.control_channel.push_control(std::move(b_cmd));
        while (fut.wait_for(std::chrono::microseconds(100)) != std::future_status::ready) {
            eng.process_safe_point_requests_from_worker_a();
        }
        return fut.get() == WARP_OK;
    }

    // Unparks a RAM_PARKED model after making room without calling slot.finish_transition so
    // callers like Reconfig can run facade->reconfigure() before reopening admission.
    [[nodiscard]] warp_status_t make_room_and_unpark(WarpEngine::LoadedModelEntry& entry,
                                                     const warp_model_config_t& active_cfg,
                                                     LoadPlanOutcome& out_plan) {
        eng.sync_governor_live_stats();
        out_plan = eng.rt_.governor.plan_load_or_reconfig(entry.spec, active_cfg);
        if (!out_plan.ok()) {
            return out_plan.status;
        }
        if (!PipelineSharedOps::make_room_for_plan(*this, eng, entry.spec, active_cfg, out_plan)) {
            return WARP_REFUSED_CAPACITY;
        }
        reconcile_and_sync_accounting();

        size_t old_moe_cap = 0U;
        MoeArena* moe_for_cap =
            apply_planned_moe_cap(entry, out_plan.planned_moe_pages, old_moe_cap);

        if (const warp_status_t st = eng.rt_.residency_manager->unpark(entry.model_id);
            st != WARP_OK) {
            if (moe_for_cap != nullptr) {
                (void)moe_for_cap->set_page_cap(old_moe_cap);
            }
            sync_residency_from_manager(eng.rt_.residency_manager.get(), entry);
            return st;
        }
        entry.residency = WARP_RESIDENCY_VRAM_ACTIVE;
        sync_residency_model_arenas(entry);

        if (const warp_status_t cap_st = apply_unparked_kv_caps(entry, out_plan);
            cap_st != WARP_OK) {
            (void)eng.rt_.residency_manager->park(entry.model_id, 0U);
            if (moe_for_cap != nullptr) {
                (void)moe_for_cap->set_page_cap(old_moe_cap);
            }
            sync_residency_from_manager(eng.rt_.residency_manager.get(), entry);
            return cap_st;
        }

        entry.planned_swa_kv_pages = out_plan.planned_swa_kv_pages;
        entry.planned_global_kv_pages = out_plan.planned_global_kv_pages;
        entry.planned_moe_pages = out_plan.planned_moe_pages;
        entry.mem.moe.vram_budget_bytes = out_plan.feasibility.vram_moe_budget_bytes;
        if (entry.kind == ModelKind::Generate && entry.chat_facade != nullptr) {
            sync_active_generate_facade_stats(entry);
            if (entry.mem.vram_gdn_bytes == 0ULL &&
                entry.chat_facade->arena_handles().gdn_state_pool == nullptr) {
                entry.mem.vram_gdn_bytes = out_plan.feasibility.vram_gdn_bytes;
            }
        }

        const std::optional<ResidencyModelInfo> rinfo =
            eng.rt_.residency_manager->query(entry.model_id);
        entry.residency = WARP_RESIDENCY_VRAM_ACTIVE;
        entry.mem.host.parked_bytes = rinfo.has_value() ? rinfo->host_parked_bytes : 0ULL;
        entry.mem.host.mlocked_bytes = rinfo.has_value() ? rinfo->host_mlocked_bytes : 0ULL;
        entry.mem.host.is_mlocked = rinfo.has_value() && rinfo->is_mlocked;
        return WARP_OK;
    }

    void process_ready_transitions() {
        PipelineSharedOps::process_ready_transitions(*this, eng.models_,
                                                     eng.worker_state_.pending_transitions);
    }

    void sync_residency_model_arenas(const WarpEngine::LoadedModelEntry& entry) const {
        if (eng.rt_.residency_manager == nullptr || entry.residency != WARP_RESIDENCY_VRAM_ACTIVE ||
            entry.kind != ModelKind::Generate || entry.chat_facade == nullptr) {
            return;
        }
        (void)eng.rt_.residency_manager->update_model_arenas(entry.model_id,
                                                             entry.chat_facade->weight_arenas());
    }

    [[nodiscard]] static size_t
    current_moe_page_cap(const WarpEngine::LoadedModelEntry& entry) noexcept {
        if (entry.kind != ModelKind::Generate || entry.chat_facade == nullptr) {
            return 0U;
        }
        const MoeArena* moe = entry.chat_facade->arena_handles().moe_arena;
        return (moe != nullptr) ? moe->stats().max_pages : 0U;
    }

    [[nodiscard]] static warp_model_load_result_t
    build_reconfig_load_result(const WarpEngine::LoadedModelEntry& entry,
                               const LoadPlanOutcome& plan) noexcept {
        const bool active = (entry.residency == WARP_RESIDENCY_VRAM_ACTIVE);
        const uint64_t gdn_slot_bytes =
            (entry.kind == ModelKind::Generate && entry.chat_facade != nullptr)
                ? facade_vram_gdn_slot_bytes(entry.chat_facade->arena_handles().gdn_state_pool)
                : 0ULL;
        return make_load_result_from_plan(
            plan, LoadResultOverrides{
                      .residency = entry.residency,
                      .vram_weights = active ? entry.mem.vram_weights_bytes : 0ULL,
                      .vram_kv_budget = active ? entry.mem.vram_kv_budget_bytes : 0ULL,
                      .vram_gdn = active ? entry.mem.vram_gdn_bytes : 0ULL,
                      .vram_gdn_slot = gdn_slot_bytes,
                      .pinned_ram = entry.mem.host.pinned_ram_bytes,
                      .vision_mode = entry.active_config.vision_mode,
                      .vram_vision = active ? entry.mem.vision.vram_bytes : 0ULL,
                      .pinned_vision = entry.mem.vision.pinned_bytes,
                      .ple_placement = entry.active_config.ple_placement,
                      .host_ple_bytes = entry.mem.host.ple_bytes,
                  });
    }

    [[nodiscard]] bool unpark_reconfig_entry(WarpEngine::LoadedModelEntry& entry,
                                             const WarpEngine::PendingTransition& tr,
                                             WarpEngine::ModelLoadPayload& payload,
                                             LoadPlanOutcome& plan,
                                             const ReconfigFacadeSnapshot& old_snap,
                                             size_t old_moe_cap) {
        MoeArena* moe_for_cap = (entry.kind == ModelKind::Generate && entry.chat_facade != nullptr)
                                    ? entry.chat_facade->arena_handles().moe_arena
                                    : nullptr;
        if (moe_for_cap != nullptr && plan.planned_moe_pages > 0ULL &&
            plan.planned_moe_pages < moe_for_cap->stats().max_pages) {
            (void)moe_for_cap->set_page_cap(static_cast<size_t>(plan.planned_moe_pages));
        }
        if (const warp_status_t up_st = eng.rt_.residency_manager->unpark(entry.model_id);
            up_st != WARP_OK) {
            sync_residency_from_manager(eng.rt_.residency_manager.get(), entry);
            rollback_facade_reconfigure(entry, old_snap, true);
            if (moe_for_cap != nullptr) {
                (void)moe_for_cap->set_page_cap(old_moe_cap);
            }
            PipelineSharedOps::fail_reconfig_transition(
                *this, entry, tr, payload, plan, residency_to_settled_lifecycle(entry.residency),
                up_st);
            return false;
        }
        entry.residency = WARP_RESIDENCY_VRAM_ACTIVE;
        entry.mem.host.parked_bytes = 0ULL;
        entry.mem.host.mlocked_bytes = 0ULL;
        entry.mem.host.is_mlocked = false;
        sync_residency_model_arenas(entry);
        return true;
    }

    void execute_reconfig_transition(WarpEngine::LoadedModelEntry& entry,
                                     const WarpEngine::PendingTransition& tr) {
        auto payload = std::static_pointer_cast<WarpEngine::ModelLoadPayload>(tr.cmd.payload);
        if (payload == nullptr) {
            publish_settled_model_state(entry, tr.prev_state);
            complete_command(tr.cmd, WARP_ERR_INVALID_ARG);
            return;
        }

        LoadPlanOutcome plan{};
        if (const warp_status_t prep_st =
                PipelineSharedOps::prepare_reconfig_plan(*this, eng, entry, tr, *payload, plan);
            prep_st != WARP_OK) {
            publish_settled_model_state(entry, tr.prev_state);
            complete_command(tr.cmd, prep_st);
            return;
        }

        // Keep existing KV arena caps while still VRAM_ACTIVE before park() succeeds so
        // on_before_park() reclaims empty KV pages cleanly and a failed park() leaves KV intact.
        const ReconfigFacadeSnapshot old_snap = capture_reconfig_snapshot(entry);
        const bool unparking_from_parked =
            (tr.prev_state == ModelLifecycleState::RamParked &&
             plan.resolved.target_residency == WARP_RESIDENCY_VRAM_ACTIVE);
        const bool parking_from_active =
            (entry.residency == WARP_RESIDENCY_VRAM_ACTIVE &&
             plan.resolved.target_residency == WARP_RESIDENCY_RAM_PARKED);
        const uint64_t swa_pages =
            parking_from_active ? old_snap.swa_pages : plan.planned_swa_kv_pages;
        const uint64_t global_pages =
            parking_from_active ? old_snap.global_pages : plan.planned_global_kv_pages;
        const size_t old_moe_cap = current_moe_page_cap(entry);

        // Run facade reconfigure before unpark() on RAM_PARKED -> VRAM_ACTIVE so
        // on_weights_reactivated() never maps a newly disabled MTP drafter under tight VRAM.
        if (const warp_status_t reconfig_st = apply_facade_reconfigure(
                entry, plan, swa_pages, global_pages, eng.config_.using_cuda_pinned);
            reconfig_st != WARP_OK) {
            PipelineSharedOps::fail_reconfig_transition(*this, entry, tr, *payload, plan,
                                                        tr.prev_state, reconfig_st);
            return;
        }
        sync_residency_model_arenas(entry);

        if (unparking_from_parked &&
            !unpark_reconfig_entry(entry, tr, *payload, plan, old_snap, old_moe_cap)) {
            return;
        }
        if (parking_from_active) {
            if (const warp_status_t pk_st = eng.rt_.residency_manager->park(entry.model_id, 0U);
                pk_st != WARP_OK) {
                sync_residency_from_manager(eng.rt_.residency_manager.get(), entry);
                rollback_facade_reconfigure(entry, old_snap);
                sync_residency_model_arenas(entry);
                PipelineSharedOps::fail_reconfig_transition(
                    *this, entry, tr, *payload, plan,
                    residency_to_settled_lifecycle(entry.residency), pk_st);
                return;
            }
            sync_residency_from_manager(eng.rt_.residency_manager.get(), entry);
        }

        commit_reconfigured_entry(entry, plan);
        publish_settled_model_state(entry, residency_to_settled_lifecycle(entry.residency));
        payload->result = build_reconfig_load_result(entry, plan);
        complete_command(tr.cmd, WARP_OK);
    }

    void handle_model_load(const ControlCommand& cmd) {
        auto payload = std::static_pointer_cast<WarpEngine::ModelLoadPayload>(cmd.payload);
        if (payload == nullptr) {
            complete_command(cmd, WARP_ERR_INVALID_ARG);
            return;
        }

        // Branch 1: In-place reconfiguration of an already-loaded model_id.
        if (const auto existing_it = eng.models_.find(payload->model_id);
            existing_it != eng.models_.end()) {
            PipelineSharedOps::handle_existing_model_reconfig(*this, eng, existing_it->second,
                                                              *payload, cmd);
            return;
        }
        // Forward late-arriving duplicate/reconfig load commands for an already-installed
        // Pipeline B model so Pipeline B handles them as an in-place reconfig.
        if (const auto existing_rec = eng.lookup_admission_record(payload->model_id);
            existing_rec != nullptr && existing_rec->kind == ModelKind::Embed) {
            if (eng.pipe_b_.control_channel.is_shutdown_requested()) {
                complete_command(cmd, WARP_ERR_CANCELLED);
                return;
            }
            eng.pipe_b_.control_channel.push_control(cmd);
            return;
        }

        // Branch 2: New model load (model_path is strictly required).
        if (!payload->has_model_path || payload->model_path.empty()) {
            complete_command(cmd, WARP_ERR_INVALID_ARG);
            return;
        }

        eng.sync_governor_live_stats();
        const warp_model_config_t req_cfg = make_c_config_from_payload(*payload);

        Result<ModelFootprintSpec> spec_res =
            eng.config_.footprint_inspector
                ? eng.config_.footprint_inspector(req_cfg)
                : ModelFootprintSpec::from_path(std::filesystem::path(payload->model_path));

        if (!spec_res.ok()) {
            if (!eng.config_.allow_synthetic_test_loader_fallback ||
                static_cast<bool>(eng.config_.footprint_inspector)) {
                complete_command(cmd, classify_inspect_error(spec_res.error));
                return;
            }
            handle_synthetic_test_model_load(payload, cmd);
            return;
        }

        // Reserve lazy PipelineBRuntime overhead (64 MiB local ScratchArena + any extra cuBLASLt
        // workspace on < 64 SM GPUs) before feasibility planning so VRAM is never over-committed.
        struct ScopedPipeBBudgetReservation {
            WarpEngine& engine;
            BudgetSnapshot prev_budget{};
            bool active = false;

            explicit ScopedPipeBBudgetReservation(WarpEngine& e) noexcept : engine(e) {}
            ~ScopedPipeBBudgetReservation() noexcept {
                if (active && engine.rt_.pipe_b_runtime == nullptr) {
                    engine.rt_.governor.set_base_budget(prev_budget);
                    engine.pipe_b_stats_.budget_accounted.store(false);
                }
            }
            ScopedPipeBBudgetReservation(const ScopedPipeBBudgetReservation&) = delete;
            ScopedPipeBBudgetReservation& operator=(const ScopedPipeBBudgetReservation&) = delete;
            ScopedPipeBBudgetReservation(ScopedPipeBBudgetReservation&&) = delete;
            ScopedPipeBBudgetReservation& operator=(ScopedPipeBBudgetReservation&&) = delete;
        };
        ScopedPipeBBudgetReservation pipe_b_budget_guard(eng);

        if (spec_res.value->pipeline_kind == WARP_PIPELINE_B && eng.rt_.pipe_a_runtime != nullptr &&
            !eng.pipe_b_stats_.budget_accounted.load()) {
            pipe_b_budget_guard.prev_budget = eng.rt_.governor.base_budget();
            BudgetSnapshot adj_budget = pipe_b_budget_guard.prev_budget;
            const auto [est_scratch, est_cublas] = eng.estimate_pipe_b_runtime_overhead();
            apply_pipe_b_runtime_budget(adj_budget, est_scratch, est_cublas);
            eng.rt_.governor.set_base_budget(adj_budget);
            eng.pipe_b_stats_.budget_accounted.store(true);
            pipe_b_budget_guard.active = true;
        }

        LoadPlanOutcome plan = eng.rt_.governor.plan_load_or_reconfig(*spec_res.value, req_cfg);
        if (!plan.ok()) {
            payload->result = make_load_result_from_plan(plan);
            complete_command(cmd, plan.status);
            return;
        }

        if (plan.resolved.target_residency == WARP_RESIDENCY_UNLOADED) {
            payload->result =
                make_load_result_from_plan(plan, LoadResultOverrides{
                                                     .residency = WARP_RESIDENCY_UNLOADED,
                                                     .vram_weights = 0ULL,
                                                     .vram_kv_budget = 0ULL,
                                                     .pinned_ram = 0ULL,
                                                 });
            complete_command(cmd, WARP_OK);
            return;
        }

        if (!PipelineSharedOps::make_room_for_plan(*this, eng, *spec_res.value, req_cfg, plan)) {
            plan.feasibility.feasible = 0U;
            plan.feasibility.infeasible_reason = static_cast<uint32_t>(WARP_INFEASIBLE_VRAM_BUDGET);
            payload->result = make_load_result_from_plan(plan);
            complete_command(cmd, WARP_REFUSED_CAPACITY);
            return;
        }
        reconcile_and_sync_accounting();

        warp_model_config_t loader_cfg = make_c_config_from_payload(*payload, &plan.resolved);
        if (loader_cfg.moe_vram_budget_bytes == 0ULL &&
            plan.feasibility.vram_moe_budget_bytes > 0ULL) {
            loader_cfg.moe_vram_budget_bytes = plan.feasibility.vram_moe_budget_bytes;
        }
        const scheduler::SchedulerConfig sched_cfg = make_scheduler_config_from_plan(plan);

        try {
            ModelLoadOutcome outcome =
                eng.config_.model_loader(loader_cfg, sched_cfg, eng.config_.prober_result);
            if (!outcome.ok()) {
                plan.feasibility.feasible = 0U;
                payload->result = make_load_result_from_plan(plan);
                complete_command(cmd,
                                 outcome.status != WARP_OK ? outcome.status : WARP_ERR_INTERNAL);
                return;
            }
            const warp_status_t install_st =
                install_loaded_model(payload, *spec_res.value, plan, std::move(outcome));
            complete_command(cmd, install_st);
        } catch (const std::bad_alloc&) {
            plan.feasibility.feasible = 0U;
            payload->result = make_load_result_from_plan(plan);
            complete_command(cmd, WARP_ERR_OUT_OF_MEMORY);
        } catch (const std::system_error&) {
            plan.feasibility.feasible = 0U;
            payload->result = make_load_result_from_plan(plan);
            complete_command(cmd, WARP_ERR_INTERNAL);
        }
    }

    void
    handle_synthetic_test_model_load(const std::shared_ptr<WarpEngine::ModelLoadPayload>& payload,
                                     const ControlCommand& cmd) {
        warp_model_config_t loader_cfg = make_c_config_from_payload(*payload);
        if (loader_cfg.max_batch == 0U) {
            loader_cfg.max_batch = kDefaultMaxBatch;
        }
        if (loader_cfg.max_context_tokens == 0U) {
            loader_cfg.max_context_tokens = kDefaultMaxContextTokens;
        }
        if (loader_cfg.max_chunk_tokens == 0U) {
            loader_cfg.max_chunk_tokens = kDefaultMaxChunkTokens;
        }
        if (loader_cfg.eval_lm_head_micro_batch == 0U) {
            loader_cfg.eval_lm_head_micro_batch = kDefaultEvalLmHeadMicroBatch;
        }

        scheduler::SchedulerConfig sched_cfg{};
        sched_cfg.max_batch = static_cast<int>(loader_cfg.max_batch);
        sched_cfg.max_context_tokens = static_cast<int>(loader_cfg.max_context_tokens);
        sched_cfg.max_chunk_tokens = static_cast<int>(loader_cfg.max_chunk_tokens);
        sched_cfg.eval_lm_head_micro_batch = static_cast<int>(loader_cfg.eval_lm_head_micro_batch);
        sched_cfg.enable_prefix_cache =
            (loader_cfg.flags & WARP_MODEL_FLAG_DISABLE_PREFIX_CACHE) == 0U;
        sched_cfg.enable_cuda_graphs =
            (loader_cfg.flags & WARP_MODEL_FLAG_DISABLE_CUDA_GRAPHS) == 0U;
        sched_cfg.speculative = static_cast<warp_speculative_mode_t>(loader_cfg.speculative);
        sched_cfg.vision_mode = static_cast<warp_vision_mode_t>(loader_cfg.vision_mode);
        sched_cfg.kv_codec = static_cast<warp_kv_codec_t>(loader_cfg.kv_codec);
        sched_cfg.ple_placement = static_cast<warp_ple_placement_t>(loader_cfg.ple_placement);
        sched_cfg.moe_vram_budget_bytes = loader_cfg.moe_vram_budget_bytes;
        sched_cfg.moe_max_pages =
            static_cast<size_t>(loader_cfg.moe_vram_budget_bytes / kVmmPageBytes);

        try {
            ModelLoadOutcome outcome =
                eng.config_.model_loader(loader_cfg, sched_cfg, eng.config_.prober_result);
            if (!outcome.ok()) {
                complete_command(cmd,
                                 outcome.status != WARP_OK ? outcome.status : WARP_ERR_INTERNAL);
                return;
            }
            const ModelFootprintSpec spec = spec_from_loaded_outcome(outcome, loader_cfg);
            const warp_model_config_t req_cfg = make_c_config_from_payload(*payload);
            LoadPlanOutcome plan = eng.rt_.governor.plan_load_or_reconfig(spec, req_cfg);
            if (!plan.ok()) {
                payload->result = make_load_result_from_plan(plan);
                complete_command(cmd, plan.status);
                return;
            }
            if (!PipelineSharedOps::make_room_for_plan(*this, eng, spec, req_cfg, plan)) {
                plan.feasibility.feasible = 0U;
                payload->result = make_load_result_from_plan(plan);
                complete_command(cmd, WARP_REFUSED_CAPACITY);
                return;
            }
            const warp_status_t install_st =
                install_loaded_model(payload, spec, plan, std::move(outcome));
            complete_command(cmd, install_st);
        } catch (const std::bad_alloc&) {
            complete_command(cmd, WARP_ERR_OUT_OF_MEMORY);
        } catch (const std::system_error&) {
            complete_command(cmd, WARP_ERR_INTERNAL);
        }
    }

    [[nodiscard]] bool begin_drain_transition(const WarpEngine::LoadedModelEntry& entry,
                                              WarpEngine::PendingTransitionKind kind,
                                              ModelLifecycleState draining_state,
                                              const ControlCommand& cmd) {
        return PipelineSharedOps::begin_drain_transition(
            *this, eng, eng.models_, eng.worker_state_.pending_transitions, entry,
            PipelineSharedOps::DrainTransitionSpec{
                .kind = kind,
                .draining_state = draining_state,
                .cmd = &cmd,
            });
    }

    [[nodiscard]] warp_status_t finalize_installed_residency(WarpEngine::LoadedModelEntry& stored,
                                                             const LoadPlanOutcome& plan,
                                                             ModelLifecycleState& out_state) const {
        using enum ModelLifecycleState;
        if (plan.resolved.target_residency == WARP_RESIDENCY_RAM_PARKED) {
            if (const warp_status_t park_st = eng.rt_.residency_manager->park(stored.model_id, 0U);
                park_st != WARP_OK) {
                return park_st;
            }
            const std::optional<ResidencyModelInfo> rinfo =
                eng.rt_.residency_manager->query(stored.model_id);
            stored.residency = WARP_RESIDENCY_RAM_PARKED;
            stored.mem.host.parked_bytes = rinfo.has_value() ? rinfo->host_parked_bytes : 0ULL;
            stored.mem.host.mlocked_bytes = rinfo.has_value() ? rinfo->host_mlocked_bytes : 0ULL;
            stored.mem.host.is_mlocked = rinfo.has_value() && rinfo->is_mlocked;
            stored.mem.vram_graphs_bytes = 0ULL;
            stored.mem.vram_gdn_bytes = 0ULL;
            stored.mem.moe.vram_bytes = 0ULL;
            stored.mem.vision.vram_bytes = 0ULL;
            stored.mem.audio.vram_bytes = 0ULL;
            stored.mem.moe.hot_experts = 0U;
            sync_drafter_pinned_ram_delta(stored.mem.host, 0ULL);
            out_state = RamParked;
            stored.admission->slot.reset(RamParked, 0U, 0U, 0U);
            return WARP_OK;
        }

        out_state = VramActive;
        const auto [swa_cap, global_cap] = resolve_kv_block_caps(
            stored, stored.planned_swa_kv_pages, stored.planned_global_kv_pages);
        stored.admission->slot.reset(VramActive, stored.max_batch, swa_cap, global_cap);
        return WARP_OK;
    }

    void maybe_grow_staging_pool_for_vision(const detail::LoadedModelEntry& entry) noexcept {
        if (entry.kind != ModelKind::Generate || entry.chat_facade == nullptr ||
            eng.staging_pool_ == nullptr) {
            return;
        }
        const scheduler::VisionCapabilities vis = entry.chat_facade->media_capabilities().vision;
        if (!vis.supported || vis.side_multiple == 0U || vis.max_tokens_per_image == 0U) {
            return;
        }
        uint64_t side_sq = 0ULL;
        uint64_t px = 0ULL;
        uint64_t max_image_rgb8_bytes = 0ULL;
        if (!checked_mul_u64(vis.side_multiple, vis.side_multiple, side_sq) ||
            !checked_mul_u64(vis.max_tokens_per_image, side_sq, px) ||
            !checked_mul_u64(px, 3ULL, max_image_rgb8_bytes)) {
            return;
        }
        constexpr uint64_t kHighResVisionThresholdBytes = 16ULL * kMiB;
        constexpr uint64_t kHighResTargetStagingBytes = 192ULL * kMiB;
        if (max_image_rgb8_bytes > kHighResVisionThresholdBytes) {
            const uint64_t target =
                std::min(kHighResTargetStagingBytes, eng.config_.staging_max_pool_bytes);
            if (target > eng.staging_pool_->capacity_bytes()) {
                (void)eng.staging_pool_->ensure_capacity_bytes(target);
            }
        }
    }

    // Registers a loaded generate, classify, or embed model, optionally parks it in RAM, wires
    // MemoryGovernor + ModelAdmissionSlot, and publishes its snapshot. Pipeline B models are
    // handed off synchronously to workers_.b (pumping safe-point requests while waiting) so
    // models_b_, residency_manager, governor, and admission_dir_ install atomically with zero
    // dangling VirtualArena* pointers on shutdown or concurrent load races.
    [[nodiscard]] warp_status_t
    install_loaded_model(const std::shared_ptr<WarpEngine::ModelLoadPayload>& payload,
                         const ModelFootprintSpec& spec, const LoadPlanOutcome& plan,
                         ModelLoadOutcome outcome) {
        auto [entry, snap, parkable_arenas, unmap_only_hooks, callbacks] =
            init_loaded_model_records(payload->model_id, spec, plan, std::move(outcome));
        const uint64_t now_ns = monotonic_ns();

        if (entry.kind == ModelKind::Embed) {
            if (eng.pipe_b_.control_channel.is_shutdown_requested()) {
                return WARP_ERR_CANCELLED;
            }
            auto install = std::make_shared<detail::PipeBInstallPayload>();
            install->entry = std::move(entry);
            install->snap = std::move(snap);
            install->plan = plan;
            install->parkable_arenas = std::move(parkable_arenas);
            install->unmap_only_hooks = std::move(unmap_only_hooks);
            install->callbacks = std::move(callbacks);
            install->loaded_at_ns = now_ns;
            payload->pipe_b_install = std::move(install);

            auto install_promise = std::make_shared<std::promise<warp_status_t>>();
            std::future<warp_status_t> install_fut = install_promise->get_future();

            ControlCommand b_cmd{};
            b_cmd.kind = ControlCommandKind::ModelLoad;
            b_cmd.model_id = payload->model_id;
            b_cmd.payload = payload;
            b_cmd.completion = std::move(install_promise);
            eng.pipe_b_.control_channel.push_control(std::move(b_cmd));

            while (install_fut.wait_for(std::chrono::microseconds(100)) !=
                   std::future_status::ready) {
                eng.process_safe_point_requests_from_worker_a();
            }
            return install_fut.get();
        }

        if (const warp_status_t reg_st = eng.rt_.residency_manager->register_model(
                entry.model_id, std::move(parkable_arenas), entry.mem.vram_weights_bytes,
                std::move(callbacks), std::move(unmap_only_hooks));
            reg_st != WARP_OK) {
            return reg_st;
        }

        auto admission = std::make_shared<WarpEngine::ModelAdmissionRecord>();
        admission->model_id = entry.model_id;
        admission->kind = entry.kind;
        admission->last_active_ns.store(now_ns);
        sync_admission_record_metadata(*admission, entry, snap.info.vocab_size);
        entry.admission = admission;
        snap.admission = admission;

        auto [inserted_it, inserted] = eng.models_.try_emplace(entry.model_id, std::move(entry));
        (void)inserted;
        WarpEngine::LoadedModelEntry& stored = inserted_it->second;
        register_va_kv_arena(stored);
        register_va_moe_arena(stored);
        sync_va_gdn_arena(stored);

        ModelLifecycleState initial_state = ModelLifecycleState::VramActive;
        if (const warp_status_t res_st = finalize_installed_residency(stored, plan, initial_state);
            res_st != WARP_OK) {
            (void)eng.rt_.governor.unregister_arena(stored.model_id + ":va_gdn");
            (void)eng.rt_.governor.unregister_arena(stored.model_id + ":va_moe");
            (void)eng.rt_.governor.unregister_arena(stored.model_id + ":va_kv");
            (void)eng.rt_.residency_manager->prepare_unload(stored.model_id, 0U);
            eng.models_.erase(inserted_it);
            return res_st;
        }
        if (initial_state == ModelLifecycleState::RamParked) {
            sync_va_gdn_arena(stored);
        }

        sync_snapshot_from_entry_locked(snap, stored, initial_state);
        maybe_grow_staging_pool_for_vision(stored);
        (void)eng.rt_.governor.register_model(build_governor_record(stored, initial_state, now_ns));
        register_admission_record(admission);
        {
            const std::scoped_lock lock(eng.state_mu_);
            eng.shared_.model_snapshots.push_back(std::move(snap));
        }
        reconcile_and_sync_accounting();
        refresh_cached_metrics();

        const bool active = (stored.residency == WARP_RESIDENCY_VRAM_ACTIVE);
        const uint64_t gdn_slot_bytes =
            (stored.kind == ModelKind::Generate && stored.chat_facade != nullptr)
                ? facade_vram_gdn_slot_bytes(stored.chat_facade->arena_handles().gdn_state_pool)
                : 0ULL;
        payload->result = make_load_result_from_plan(
            plan, LoadResultOverrides{
                      .residency = stored.residency,
                      .vram_weights = active ? stored.mem.vram_weights_bytes : 0ULL,
                      .vram_kv_budget = active ? stored.mem.vram_kv_budget_bytes : 0ULL,
                      .vram_gdn = active ? stored.mem.vram_gdn_bytes : 0ULL,
                      .vram_gdn_slot = gdn_slot_bytes,
                      .pinned_ram = stored.mem.host.pinned_ram_bytes,
                      .vision_mode = stored.active_config.vision_mode,
                      .vram_vision = active ? stored.mem.vision.vram_bytes : 0ULL,
                      .pinned_vision = stored.mem.vision.pinned_bytes,
                      .ple_placement = stored.active_config.ple_placement,
                      .host_ple_bytes = stored.mem.host.ple_bytes,
                  });
        return WARP_OK;
    }

    void handle_set_residency_active(
        WarpEngine::LoadedModelEntry& entry, const ControlCommand& cmd,
        const std::shared_ptr<WarpEngine::ModelAdmissionRecord>& react_rec) {
        PipelineSharedOps::handle_set_residency_active(
            *this, eng, entry, cmd, react_rec,
            [this, &entry](const warp_model_config_t& active_cfg) {
                LoadPlanOutcome plan{};
                return make_room_and_unpark(entry, active_cfg, plan);
            });
    }

    void handle_set_residency(const ControlCommand& cmd) {
        const auto react_rec =
            (cmd.target_residency == WARP_RESIDENCY_VRAM_ACTIVE && cmd.payload != nullptr)
                ? std::static_pointer_cast<WarpEngine::ModelAdmissionRecord>(cmd.payload)
                : nullptr;
        const auto model_it = eng.models_.find(cmd.model_id);
        if (model_it == eng.models_.end()) {
            if (const auto rec = eng.lookup_admission_record(cmd.model_id);
                rec != nullptr && rec->kind == ModelKind::Embed) {
                if (eng.pipe_b_.control_channel.is_shutdown_requested()) {
                    clear_reactivation_state(react_rec);
                    complete_command(cmd, WARP_ERR_CANCELLED);
                    return;
                }
                eng.pipe_b_.control_channel.push_control(cmd);
                return;
            }
            clear_reactivation_state(react_rec);
            complete_command(cmd, WARP_ERR_NOT_FOUND);
            return;
        }
        PipelineSharedOps::dispatch_set_residency_for_entry(*this, model_it->second, cmd,
                                                            react_rec);
    }

    void handle_cache_clear(const ControlCommand& cmd) {
        warp_status_t status = WARP_OK;
        if (cmd.model_id.empty()) {
            status = clear_all_generate_caches(eng.models_);
            refresh_cached_metrics();
        } else {
            const auto it = eng.models_.find(cmd.model_id);
            if (it == eng.models_.end()) {
                status = WARP_ERR_NOT_FOUND;
            } else if (it->second.kind == ModelKind::Generate &&
                       it->second.chat_facade != nullptr) {
                status = it->second.chat_facade->clear_cache();
                refresh_cached_metrics();
            }
        }
        complete_command(cmd, status);
    }
};

struct ScopedEncoderOwnerLockA {
    WarpEngine& eng;
    std::unique_lock<std::mutex> lock;

    ScopedEncoderOwnerLockA(WarpEngine& e, bool needed)
        : eng(e), lock(e.sync_.encoder_owner_mu, std::defer_lock) {
        if (!needed) {
            return;
        }
        while (!lock.try_lock()) {
            eng.process_safe_point_requests_from_worker_a();
            std::unique_lock lk(eng.sync_.mu);
            (void)eng.sync_.cv.wait_for(lk, std::chrono::microseconds(100),
                                        [this] { return eng.sync_.pending.load(); });
        }
    }

    ~ScopedEncoderOwnerLockA() noexcept = default;
    ScopedEncoderOwnerLockA(const ScopedEncoderOwnerLockA&) = delete;
    ScopedEncoderOwnerLockA& operator=(const ScopedEncoderOwnerLockA&) = delete;
    ScopedEncoderOwnerLockA(ScopedEncoderOwnerLockA&&) = delete;
    ScopedEncoderOwnerLockA& operator=(ScopedEncoderOwnerLockA&&) = delete;
};

struct PipeBModelLifecycleOps {
    WarpEngine& eng;

    void sync_accounting() { ModelLifecycleOps{eng}.reconcile_and_sync_accounting(); }

    [[nodiscard]] static ModelTelemetry collect_embed_telemetry(std::string_view id,
                                                                detail::LoadedModelEntry& entry,
                                                                uint64_t& active_weights,
                                                                uint32_t& active_models) {
        const bool active = (entry.residency == WARP_RESIDENCY_VRAM_ACTIVE);
        const EmbedModelSpec es = entry.embed_facade->spec();
        const uint64_t graphs_bytes = active ? entry.embed_facade->graphs_reserved_bytes() : 0ULL;
        entry.mem.vram_graphs_bytes = graphs_bytes;
        entry.mem.vision.vram_bytes = active ? es.vram_vision_bytes : 0ULL;
        entry.mem.audio.vram_bytes = active ? es.vram_audio_bytes : 0ULL;
        entry.mem.vision.pinned_bytes = es.pinned_vision_bytes;
        entry.mem.audio.pinned_bytes = es.pinned_audio_bytes;
        if (active) {
            active_weights += entry.mem.vram_weights_bytes;
            ++active_models;
        }
        return ModelTelemetry{
            .model_id = std::string(id),
            .vram_weights_bytes = active ? entry.mem.vram_weights_bytes : 0ULL,
            .vram_kv_bytes = 0ULL,
            .vram_graphs_bytes = graphs_bytes,
            .media =
                MediaTelemetry{
                    .vram_vision_bytes = entry.mem.vision.vram_bytes,
                    .pinned_vision_bytes = entry.mem.vision.pinned_bytes,
                    .vram_audio_bytes = entry.mem.audio.vram_bytes,
                    .pinned_audio_bytes = entry.mem.audio.pinned_bytes,
                    .vision_mode = es.vision_mode,
                    .audio_mode = entry.active_config.audio_mode,
                    .has_vision_mode = true,
                    .has_audio_mode = true,
                    .has_vision = es.supports_vision,
                    .has_audio = es.supports_audio,
                },
        };
    }

    void invalidate_pipe_a_graphs() {
        eng.run_on_worker_a_safepoint([this] {
            for (auto& [id, entry] : eng.models_) {
                (void)id;
                if (entry.kind == ModelKind::Generate && entry.chat_facade != nullptr) {
                    entry.chat_facade->invalidate_graphs();
                }
            }
        });
    }

    void refresh_pipe_b_metrics() {
        uint64_t active_weights = 0ULL;
        uint32_t active_models = 0U;
        std::vector<ModelTelemetry> per_model;
        per_model.reserve(eng.models_b_.size());

        for (auto& [id, entry] : eng.models_b_) {
            if (entry.kind == ModelKind::Embed && entry.embed_facade != nullptr) {
                per_model.push_back(
                    collect_embed_telemetry(id, entry, active_weights, active_models));
            }
        }

        {
            const std::scoped_lock lock(eng.state_mu_);
            eng.shared_.pipe_b_vram_weights_bytes = active_weights;
            for (const ModelTelemetry& tel : per_model) {
                apply_model_telemetry_locked(eng.shared_.model_snapshots, tel);
            }
        }

        if (const uint32_t prev_active = eng.pipe_b_stats_.active_models.exchange(active_models);
            (prev_active == 0U) != (active_models == 0U)) {
            invalidate_pipe_a_graphs();
        }
    }

    [[nodiscard]] bool has_pending_transition_for(std::string_view model_id) const noexcept {
        return std::ranges::any_of(eng.worker_b_state_.pending_transitions,
                                   [model_id](const WarpEngine::PendingTransition& tr) noexcept {
                                       return tr.model_id == model_id;
                                   });
    }

    void publish_settled_state(const WarpEngine::LoadedModelEntry& entry,
                               ModelLifecycleState settled_state) {
        ModelLifecycleOps{eng}.publish_settled_model_state(entry, settled_state);
        refresh_pipe_b_metrics();
    }

    void execute_unload_now(std::string_view model_id) {
        const auto model_it = eng.models_b_.find(model_id);
        if (model_it == eng.models_b_.end()) {
            return;
        }
        const std::string owned_id = model_it->second.model_id;
        const std::shared_ptr<WarpEngine::ModelAdmissionRecord> rec = model_it->second.admission;

        if (eng.rt_.residency_manager != nullptr) {
            (void)eng.rt_.residency_manager->prepare_unload(owned_id, 0U);
        }
        (void)eng.rt_.governor.unregister_model(owned_id);

        if (rec != nullptr) {
            (void)rec->slot.finish_transition(ModelLifecycleState::Unloaded, 0U, 0U, 0U);
            clear_reactivation_state(rec);
        }
        ModelLifecycleOps{eng}.unregister_admission_record(owned_id);
        {
            const std::scoped_lock lock(eng.state_mu_);
            std::erase_if(eng.shared_.model_snapshots,
                          [&owned_id](const auto& snap) { return snap.model_id == owned_id; });
        }
        eng.models_b_.erase(model_it);
        sync_accounting();
        refresh_pipe_b_metrics();
    }

    [[nodiscard]] warp_status_t execute_park_now(WarpEngine::LoadedModelEntry& entry) {
        const warp_status_t st = eng.rt_.residency_manager->park(entry.model_id, 0U);
        sync_residency_from_manager(eng.rt_.residency_manager.get(), entry);
        const ModelLifecycleState final_state = residency_to_settled_lifecycle(entry.residency);
        if (final_state == ModelLifecycleState::RamParked) {
            entry.mem.vram_graphs_bytes = 0ULL;
            entry.mem.vision.vram_bytes = 0ULL;
            entry.mem.audio.vram_bytes = 0ULL;
        }
        publish_settled_state(entry, final_state);
        return st;
    }

    [[nodiscard]] bool execute_parking_plan_once(const ParkingPlan& plan) {
        using enum ModelLifecycleState;
        ParkingPlan pipe_a_plan{};
        if (!PipelineSharedOps::partition_and_evict_victims(
                *this, eng, eng.models_b_, plan.victims_to_unload,
                PipelineSharedOps::VictimEvictSpec{
                    .skip_already_parked = false,
                    .remote_is_embed = false,
                    .draining_state = DrainingForUnload,
                },
                pipe_a_plan.victims_to_unload, [this](const WarpEngine::LoadedModelEntry& entry) {
                    execute_unload_now(entry.model_id);
                    return true;
                })) {
            return false;
        }
        if (!PipelineSharedOps::partition_and_evict_victims(
                *this, eng, eng.models_b_, plan.victims_to_park,
                PipelineSharedOps::VictimEvictSpec{
                    .skip_already_parked = true,
                    .remote_is_embed = false,
                    .draining_state = DrainingForPark,
                },
                pipe_a_plan.victims_to_park, [this](WarpEngine::LoadedModelEntry& entry) {
                    return execute_park_now(entry) == WARP_OK;
                })) {
            return false;
        }
        if (!pipe_a_plan.victims_to_unload.empty() || !pipe_a_plan.victims_to_park.empty()) {
            return eng.run_on_worker_a_safepoint([this, &pipe_a_plan] {
                return ModelLifecycleOps{eng}.execute_parking_plan_once(pipe_a_plan);
            });
        }
        return true;
    }

    void process_ready_transitions() {
        PipelineSharedOps::process_ready_transitions(*this, eng.models_b_,
                                                     eng.worker_b_state_.pending_transitions);
    }

    // Applies an in-place Pipeline B reconfiguration after draining in-flight requests, rolling
    // back facade metadata if residency unpark/park fails.
    void execute_reconfig_transition(WarpEngine::LoadedModelEntry& entry,
                                     const WarpEngine::PendingTransition& tr) {
        auto payload = std::static_pointer_cast<WarpEngine::ModelLoadPayload>(tr.cmd.payload);
        if (payload == nullptr) {
            publish_settled_state(entry, tr.prev_state);
            complete_command(tr.cmd, WARP_ERR_INVALID_ARG);
            return;
        }

        LoadPlanOutcome plan{};
        if (const warp_status_t prep_st =
                PipelineSharedOps::prepare_reconfig_plan(*this, eng, entry, tr, *payload, plan);
            prep_st != WARP_OK) {
            publish_settled_state(entry, tr.prev_state);
            complete_command(tr.cmd, prep_st);
            return;
        }

        const ReconfigFacadeSnapshot old_snap = capture_reconfig_snapshot(entry);
        const bool unparking = (tr.prev_state == ModelLifecycleState::RamParked &&
                                plan.resolved.target_residency == WARP_RESIDENCY_VRAM_ACTIVE);
        const bool parking = (entry.residency == WARP_RESIDENCY_VRAM_ACTIVE &&
                              plan.resolved.target_residency == WARP_RESIDENCY_RAM_PARKED);

        if (const warp_status_t reconfig_st =
                apply_facade_reconfigure(entry, plan, 0ULL, 0ULL, eng.config_.using_cuda_pinned);
            reconfig_st != WARP_OK) {
            PipelineSharedOps::fail_reconfig_transition(*this, entry, tr, *payload, plan,
                                                        tr.prev_state, reconfig_st);
            return;
        }

        // Apply residency transition (unpark or park) and roll back facade metadata on failure.
        if (unparking) {
            if (const warp_status_t up_st = eng.rt_.residency_manager->unpark(entry.model_id);
                up_st != WARP_OK) {
                sync_residency_from_manager(eng.rt_.residency_manager.get(), entry);
                rollback_facade_reconfigure(entry, old_snap, true);
                PipelineSharedOps::fail_reconfig_transition(
                    *this, entry, tr, *payload, plan,
                    residency_to_settled_lifecycle(entry.residency), up_st);
                return;
            }
            entry.residency = WARP_RESIDENCY_VRAM_ACTIVE;
            entry.mem.host.parked_bytes = 0ULL;
            entry.mem.host.mlocked_bytes = 0ULL;
            entry.mem.host.is_mlocked = false;
        } else if (parking) {
            if (const warp_status_t pk_st = eng.rt_.residency_manager->park(entry.model_id, 0U);
                pk_st != WARP_OK) {
                sync_residency_from_manager(eng.rt_.residency_manager.get(), entry);
                rollback_facade_reconfigure(entry, old_snap);
                PipelineSharedOps::fail_reconfig_transition(
                    *this, entry, tr, *payload, plan,
                    residency_to_settled_lifecycle(entry.residency), pk_st);
                return;
            }
            sync_residency_from_manager(eng.rt_.residency_manager.get(), entry);
        }

        commit_reconfigured_entry(entry, plan);
        publish_settled_state(entry, residency_to_settled_lifecycle(entry.residency));
        const bool active = (entry.residency == WARP_RESIDENCY_VRAM_ACTIVE);
        payload->result = make_load_result_from_plan(
            plan, LoadResultOverrides{
                      .residency = entry.residency,
                      .vram_weights = active ? entry.mem.vram_weights_bytes : 0ULL,
                      .vram_kv_budget = 0ULL,
                      .pinned_ram = entry.mem.host.pinned_ram_bytes,
                      .vision_mode = entry.active_config.vision_mode,
                      .vram_vision = active ? entry.mem.vision.vram_bytes : 0ULL,
                      .pinned_vision = entry.mem.vision.pinned_bytes,
                      .audio_mode = entry.active_config.audio_mode,
                      .vram_audio = active ? entry.mem.audio.vram_bytes : 0ULL,
                      .pinned_audio = entry.mem.audio.pinned_bytes,
                  });
        complete_command(tr.cmd, WARP_OK);
    }

    [[nodiscard]] bool begin_drain_transition(const WarpEngine::LoadedModelEntry& entry,
                                              WarpEngine::PendingTransitionKind kind,
                                              ModelLifecycleState draining_state,
                                              const ControlCommand& cmd) {
        return PipelineSharedOps::begin_drain_transition(
            *this, eng, eng.models_b_, eng.worker_b_state_.pending_transitions, entry,
            PipelineSharedOps::DrainTransitionSpec{
                .kind = kind,
                .draining_state = draining_state,
                .cmd = &cmd,
            });
    }

    // Installs a newly loaded Pipeline B model onto Worker B, wiring residency tracking,
    // MemoryGovernor registration, admission slot, and model snapshot publication atomically.
    void install_pipe_b_model(WarpEngine::ModelLoadPayload& payload,
                              const std::shared_ptr<detail::PipeBInstallPayload>& install,
                              const ControlCommand& cmd) {
        const std::string id = install->entry.model_id;
        if (eng.models_b_.contains(id)) {
            complete_command(cmd, WARP_ERR_BUSY);
            return;
        }
        if (const warp_status_t reg_st = eng.rt_.residency_manager->register_model(
                id, std::move(install->parkable_arenas), install->entry.mem.vram_weights_bytes,
                std::move(install->callbacks), std::move(install->unmap_only_hooks));
            reg_st != WARP_OK) {
            complete_command(cmd, reg_st);
            return;
        }

        auto admission = std::make_shared<WarpEngine::ModelAdmissionRecord>();
        admission->model_id = id;
        admission->kind = ModelKind::Embed;
        admission->last_active_ns.store(install->loaded_at_ns);
        sync_admission_record_metadata(*admission, install->entry, install->snap.info.vocab_size);
        install->entry.admission = admission;
        install->snap.admission = admission;

        auto [inserted_it, inserted] = eng.models_b_.try_emplace(id, std::move(install->entry));
        (void)inserted;
        WarpEngine::LoadedModelEntry& stored = inserted_it->second;

        ModelLifecycleState initial_state = ModelLifecycleState::VramActive;
        if (const warp_status_t res_st = ModelLifecycleOps{eng}.finalize_installed_residency(
                stored, install->plan, initial_state);
            res_st != WARP_OK) {
            (void)eng.rt_.residency_manager->prepare_unload(id, 0U);
            eng.models_b_.erase(inserted_it);
            complete_command(cmd, res_st);
            return;
        }

        sync_snapshot_from_entry_locked(install->snap, stored, initial_state);
        (void)eng.rt_.governor.register_model(
            build_governor_record(stored, initial_state, install->loaded_at_ns));
        ModelLifecycleOps{eng}.register_admission_record(admission);
        {
            const std::scoped_lock lock(eng.state_mu_);
            eng.shared_.model_snapshots.push_back(std::move(install->snap));
        }
        sync_accounting();
        refresh_pipe_b_metrics();

        const bool active = (stored.residency == WARP_RESIDENCY_VRAM_ACTIVE);
        payload.result = make_load_result_from_plan(
            install->plan, LoadResultOverrides{
                               .residency = stored.residency,
                               .vram_weights = active ? stored.mem.vram_weights_bytes : 0ULL,
                               .vram_kv_budget = 0ULL,
                               .pinned_ram = stored.mem.host.pinned_ram_bytes,
                               .vision_mode = stored.active_config.vision_mode,
                               .vram_vision = active ? stored.mem.vision.vram_bytes : 0ULL,
                               .pinned_vision = stored.mem.vision.pinned_bytes,
                               .audio_mode = stored.active_config.audio_mode,
                               .vram_audio = active ? stored.mem.audio.vram_bytes : 0ULL,
                               .pinned_audio = stored.mem.audio.pinned_bytes,
                           });
        complete_command(cmd, WARP_OK);
    }

    void handle_model_load(const ControlCommand& cmd) {
        auto payload = std::static_pointer_cast<WarpEngine::ModelLoadPayload>(cmd.payload);
        if (payload == nullptr) {
            complete_command(cmd, WARP_ERR_INVALID_ARG);
            return;
        }
        if (payload->pipe_b_install != nullptr) {
            install_pipe_b_model(*payload, payload->pipe_b_install, cmd);
            return;
        }
        const auto existing_it = eng.models_b_.find(payload->model_id);
        if (existing_it == eng.models_b_.end()) {
            complete_command(cmd, WARP_ERR_NOT_FOUND);
            return;
        }
        PipelineSharedOps::handle_existing_model_reconfig(*this, eng, existing_it->second, *payload,
                                                          cmd);
    }

    void handle_set_residency_active(
        WarpEngine::LoadedModelEntry& entry, const ControlCommand& cmd,
        const std::shared_ptr<WarpEngine::ModelAdmissionRecord>& react_rec) {
        PipelineSharedOps::handle_set_residency_active(
            *this, eng, entry, cmd, react_rec,
            [this, &entry](const warp_model_config_t& active_cfg) {
                eng.sync_governor_live_stats();
                if (LoadPlanOutcome plan =
                        eng.rt_.governor.plan_load_or_reconfig(entry.spec, active_cfg);
                    !plan.ok() || !PipelineSharedOps::make_room_for_plan(*this, eng, entry.spec,
                                                                         active_cfg, plan)) {
                    return plan.ok() ? WARP_REFUSED_CAPACITY : plan.status;
                }
                sync_accounting();
                if (const warp_status_t st = eng.rt_.residency_manager->unpark(entry.model_id);
                    st != WARP_OK) {
                    return st;
                }
                entry.residency = WARP_RESIDENCY_VRAM_ACTIVE;
                sync_residency_from_manager(eng.rt_.residency_manager.get(), entry);
                return WARP_OK;
            });
    }

    void handle_set_residency(const ControlCommand& cmd) {
        const auto react_rec =
            (cmd.target_residency == WARP_RESIDENCY_VRAM_ACTIVE && cmd.payload != nullptr)
                ? std::static_pointer_cast<WarpEngine::ModelAdmissionRecord>(cmd.payload)
                : nullptr;
        const auto model_it = eng.models_b_.find(cmd.model_id);
        if (model_it == eng.models_b_.end()) {
            clear_reactivation_state(react_rec);
            complete_command(cmd, WARP_ERR_NOT_FOUND);
            return;
        }
        PipelineSharedOps::dispatch_set_residency_for_entry(*this, model_it->second, cmd,
                                                            react_rec);
    }
};

struct EngineWorkerB {
    WarpEngine& eng;

    void run() noexcept {
        if (eng.config_.using_cuda_pinned) {
            (void)cudaSetDevice(eng.config_.prober_result.device_index);
        }
        bool stop_requested = false;
        while (!stop_requested) {
            try {
                run_iteration(stop_requested);
            } catch (...) {
                record_last_error("internal error in Pipeline B worker");
            }
        }
        cleanup_on_exit();
    }

    void release_pipe_b_pending(bool& counted_flag) noexcept {
        if (std::exchange(counted_flag, false) && eng.pipe_b_stats_.pending.fetch_sub(1U) == 1U) {
            eng.notify_pipe_b_yield_waiters();
        }
    }

    void remove_known_request_id(uint64_t request_id) noexcept {
        WarpEngine::RequestTrackEntry tracked{};
        {
            const NoexceptMutexLock lock(eng.state_mu_);
            const auto it = eng.shared_.known_requests.find(request_id);
            if (it == eng.shared_.known_requests.end()) {
                return;
            }
            tracked = std::move(it->second);
            eng.shared_.known_requests.erase(it);
        }
        if (tracked.admission != nullptr) {
            tracked.admission->slot.release_admitted();
            if (is_draining_state(tracked.admission->slot.state())) {
                eng.pipe_b_.control_channel.notify_space_available();
            }
        }
    }

    [[nodiscard]] bool flush_pending_events() noexcept {
        bool pushed_any = false;
        auto& queue = eng.worker_b_state_.pending_events;
        while (!queue.empty() && eng.pipe_b_.spsc_ring.free_space_producer(1ULL) >= 1ULL) {
            (void)eng.pipe_b_.spsc_ring.try_push(queue.front().event);
            queue.pop_front();
            pushed_any = true;
        }
        if (pushed_any) {
            eng.pipe_b_.eventfd.notify_after_push();
        }
        return queue.empty();
    }

    void drain_fresh_submits() {
        std::vector<WarpEngine::SubmitItem> fresh;
        (void)eng.pipe_b_.control_channel.drain_submits(fresh);
        for (WarpEngine::SubmitItem& item : fresh) {
            eng.worker_b_state_.pending_submits.push_back(std::move(item));
        }
    }

    void drain_and_handle_controls(bool& stop_requested, bool defer_structural = false) {
        PipelineSharedOps::drain_and_handle_controls(
            eng.worker_b_state_.deferred_controls, eng.pipe_b_.control_channel, stop_requested,
            defer_structural,
            [this](const ControlCommand& cmd, bool& stop) { handle_control_command(cmd, stop); });
    }

    void handle_control_command(const ControlCommand& cmd, bool& stop_requested) {
        using enum ControlCommandKind;
        switch (cmd.kind) {
        case Shutdown:
            stop_requested = true;
            return;
        case Cancel:
            handle_cancel(cmd.request_id);
            return;
        case ModelLoad:
            PipeBModelLifecycleOps{eng}.handle_model_load(cmd);
            return;
        case SetResidency:
            PipeBModelLifecycleOps{eng}.handle_set_residency(cmd);
            return;
        case CacheClear:
            complete_command(cmd, WARP_OK);
            return;
        case ExecuteParkingPlan: {
            const auto plan = std::static_pointer_cast<ParkingPlan>(cmd.payload);
            const bool ok =
                (plan != nullptr) && PipeBModelLifecycleOps{eng}.execute_parking_plan_once(*plan);
            complete_command(cmd, ok ? WARP_OK : WARP_REFUSED_CAPACITY);
            return;
        }
        case AnswerNow:
            return;
        }
    }

    void handle_cancel(uint64_t request_id) {
        auto& ws = eng.worker_b_state_;
        if (ws.active_embed_request_id.has_value() && *ws.active_embed_request_id == request_id) {
            ws.active_embed_cancelled = true;
            return;
        }
        drain_fresh_submits();
        const auto it = std::ranges::find_if(
            ws.pending_submits, [request_id](const WarpEngine::SubmitItem& item) noexcept {
                return item.request_id == request_id;
            });
        if (it == ws.pending_submits.end()) {
            return;
        }
        release_lease_once(*eng.staging_pool_, it->shared_lease, it->staging_lease_handle);
        release_pipe_b_pending(it->counted_in_pipe_b_pending);
        ws.pending_submits.erase(it);
        remove_known_request_id(request_id);
        ws.pending_events.push_back(WarpEngine::PendingEvent{
            .event = make_terminal_event(request_id, WARP_ERR_CANCELLED, WARP_EVENT_COMPLETE,
                                         WARP_FINISH_CANCELLED),
        });
        (void)flush_pending_events();
    }

    [[nodiscard]] warp_status_t
    wait_for_slab_event_space(uint32_t bytes, const bool& cancelled_flag, bool& stop_requested) {
        const PipelineSharedOps::SlabWaitTarget target{
            .eng = eng,
            .ch = eng.pipe_b_,
            .pending_events = eng.worker_b_state_.pending_events,
            .bytes = bytes,
            .cancelled_flag = cancelled_flag,
            .stop_requested = stop_requested,
        };
        return PipelineSharedOps::wait_for_slab_event_space(
            target, [] { /* Pipeline B does not pump Worker A safe-point tasks. */ },
            [this](bool& stop, bool defer) { drain_and_handle_controls(stop, defer); },
            [this] { return flush_pending_events(); });
    }

    struct InFlightEmbedCleanupGuard {
        EngineWorkerB* worker = nullptr;
        uint64_t req_id = 0ULL;
        uint64_t lease_handle = kInvalidHandle;
        bool counted_pending = false;
        bool known_active = true;

        InFlightEmbedCleanupGuard(EngineWorkerB* w, uint64_t id, uint64_t lease,
                                  bool counted) noexcept
            : worker(w), req_id(id), lease_handle(lease), counted_pending(counted) {}
        ~InFlightEmbedCleanupGuard() noexcept {
            release_lease();
            release_pending();
            finish_known();
        }
        InFlightEmbedCleanupGuard(const InFlightEmbedCleanupGuard&) = delete;
        InFlightEmbedCleanupGuard& operator=(const InFlightEmbedCleanupGuard&) = delete;
        InFlightEmbedCleanupGuard(InFlightEmbedCleanupGuard&&) = delete;
        InFlightEmbedCleanupGuard& operator=(InFlightEmbedCleanupGuard&&) = delete;

        void release_lease() noexcept {
            if (lease_handle != kInvalidHandle) {
                const uint64_t h = std::exchange(lease_handle, kInvalidHandle);
                (void)worker->eng.staging_pool_->release_from_engine(h);
            }
        }
        void acquire_pending() noexcept {
            if (!counted_pending) {
                worker->eng.pipe_b_stats_.pending.fetch_add(1U);
                counted_pending = true;
            }
        }
        void release_pending() noexcept { worker->release_pipe_b_pending(counted_pending); }
        void finish_known() noexcept {
            if (known_active) {
                worker->remove_known_request_id(req_id);
                known_active = false;
            }
        }
    };

    [[nodiscard]] warp_status_t emit_embed_events(uint64_t req_id, uint32_t batch_size,
                                                  uint32_t resolved_dim, uint32_t slab_bytes,
                                                  bool& stop_requested) {
        const auto& ws = eng.worker_b_state_;
        for (uint32_t b = 0U; b < batch_size; ++b) {
            if (const warp_status_t wait_st = wait_for_slab_event_space(
                    slab_bytes, ws.active_embed_cancelled, stop_requested);
                wait_st != WARP_OK) {
                return wait_st;
            }
            const OutputSlabLease slab =
                eng.pipe_b_.output_slabs.acquire(slab_bytes, WARP_SLAB_EMBED);
            if (!slab.valid()) {
                return WARP_ERR_INTERNAL;
            }
            std::memcpy(slab.data,
                        ws.embed_output_scratch.data() + (static_cast<size_t>(b) * resolved_dim),
                        slab_bytes);

            const bool is_final = (b + 1U == batch_size);
            warp_event_t ev{};
            ev.request_id = req_id;
            ev.output_slab_handle = slab.handle;
            ev.output_slab_data = slab.data;
            ev.timestamp_ns = monotonic_ns();
            ev.token_id = -1;
            ev.logprob = 0.0F;
            ev.step_index = b;
            ev.output_slab_bytes = slab_bytes;
            ev.status = static_cast<uint32_t>(WARP_OK);
            ev.aux_u32 = resolved_dim;
            ev.flags = is_final ? WARP_EVENT_FLAG_FINISHED : WARP_EVENT_FLAG_NONE;
            ev.top_logprobs_count = 0U;
            ev.event_kind = static_cast<uint8_t>(WARP_EVENT_EMBED);
            ev.output_slab_kind = static_cast<uint8_t>(WARP_SLAB_EMBED);
            ev.reasoning_phase = static_cast<uint8_t>(WARP_PHASE_ANSWER);
            ev.finish_reason = static_cast<uint8_t>(is_final ? WARP_FINISH_STOP : WARP_FINISH_NONE);

            (void)eng.pipe_b_.spsc_ring.try_push(ev);
            eng.pipe_b_.eventfd.notify_after_push();
        }
        return WARP_OK;
    }

    void execute_embed(WarpEngine::SubmitItem& item, bool& stop_requested) {
        const uint64_t req_id = item.request_id;
        auto& ws = eng.worker_b_state_;
        InFlightEmbedCleanupGuard cleanup(this, req_id, item.staging_lease_handle,
                                          std::exchange(item.counted_in_pipe_b_pending, false));
        item.staging_lease_handle = kInvalidHandle;

        const auto model_it = eng.models_b_.find(item.model_id);
        if (model_it == eng.models_b_.end() || model_it->second.kind != ModelKind::Embed ||
            model_it->second.residency != WARP_RESIDENCY_VRAM_ACTIVE ||
            model_it->second.embed_facade == nullptr) {
            cleanup.release_lease();
            cleanup.release_pending();
            cleanup.finish_known();
            ws.pending_events.push_back(WarpEngine::PendingEvent{
                .event = make_terminal_event(req_id, WARP_ERR_NOT_FOUND, WARP_EVENT_ERROR,
                                             WARP_FINISH_ERROR),
            });
            (void)flush_pending_events();
            return;
        }

        ws.active_embed_request_id = req_id;
        ws.active_embed_cancelled = false;
        const ActiveScopedRequestGuard guard(ws.active_embed_request_id, ws.active_embed_cancelled);

        EmbedModelFacade& facade = *model_it->second.embed_facade;
        const EmbedModelSpec spec = facade.spec();
        const uint32_t batch_size = (item.embed.seq_offsets.size() >= 2U)
                                        ? static_cast<uint32_t>(item.embed.seq_offsets.size() - 1U)
                                        : 0U;
        const uint32_t resolved_dim =
            (item.embed.dimensions > 0U) ? item.embed.dimensions : spec.embedding_dim;
        item.embed.media_spans = item.embed_media_spans;

        EmbedRunTelemetry tel{};
        ws.embed_output_scratch.clear();
        warp_status_t run_st = WARP_OK;
        // Serialize shared EncoderRegion access ONLY for multimodal embed requests; text-only
        // P0-Ultra requests stay 100% mutex-free and already incremented pipe_b_stats_.pending on
        // submit. Multimodal requests increment pipe_b_stats_.pending only AFTER acquiring
        // encoder_owner_mu to prevent priority inversion if Worker A currently holds it.
        if (!item.embed_media_spans.empty()) {
            const std::scoped_lock enc_lock(eng.sync_.encoder_owner_mu);
            cleanup.acquire_pending();
            run_st = facade.run_embed(item.embed, ws.embed_output_scratch, &tel);
        } else {
            run_st = facade.run_embed(item.embed, ws.embed_output_scratch, &tel);
        }

        // Release host staging lease and preemption signal immediately once GPU forward completes.
        cleanup.release_lease();
        cleanup.release_pending();

        if (run_st != WARP_OK) {
            ws.active_embed_request_id.reset();
            ws.active_embed_cancelled = false;
            cleanup.finish_known();
            ws.pending_events.push_back(WarpEngine::PendingEvent{
                .event = make_terminal_event(req_id, run_st, WARP_EVENT_ERROR, WARP_FINISH_ERROR),
            });
            (void)flush_pending_events();
            drain_and_handle_controls(stop_requested, /*defer_structural=*/false);
            return;
        }

        auto& b_stats = eng.pipe_b_stats_;
        b_stats.embed_requests_total.fetch_add(1ULL);
        b_stats.embed_items_total.fetch_add(batch_size);
        b_stats.embed_graph_launches.fetch_add(tel.graph_launches);
        b_stats.embed_eager_launches.fetch_add(tel.eager_launches);
        b_stats.vision_images_total.fetch_add(tel.vision_images);
        b_stats.vision_encode_time_us.fetch_add(tel.vision_encode_time_us);
        b_stats.audio_clips_total.fetch_add(tel.audio_clips);
        b_stats.audio_encode_time_us.fetch_add(tel.audio_encode_time_us);
        b_stats.encoder_borrow_count.fetch_add(tel.encoder_borrow_count);
        b_stats.encoder_borrow_time_us.fetch_add(tel.encoder_borrow_time_us);

        const uint64_t expected_floats =
            static_cast<uint64_t>(batch_size) * static_cast<uint64_t>(resolved_dim);
        const uint64_t slab_bytes_u64 = static_cast<uint64_t>(resolved_dim) * sizeof(float);
        if (batch_size == 0U || resolved_dim == 0U || slab_bytes_u64 > kOutputSlabMaxBytes ||
            ws.embed_output_scratch.size() != expected_floats) {
            ws.active_embed_request_id.reset();
            ws.active_embed_cancelled = false;
            cleanup.finish_known();
            ws.pending_events.push_back(WarpEngine::PendingEvent{
                .event = make_terminal_event(req_id, WARP_ERR_INTERNAL, WARP_EVENT_ERROR,
                                             WARP_FINISH_ERROR),
            });
            (void)flush_pending_events();
            drain_and_handle_controls(stop_requested, /*defer_structural=*/false);
            return;
        }

        const warp_status_t emit_st =
            emit_embed_events(req_id, batch_size, resolved_dim,
                              static_cast<uint32_t>(slab_bytes_u64), stop_requested);

        const bool was_cancelled = ws.active_embed_cancelled;
        ws.active_embed_request_id.reset();
        ws.active_embed_cancelled = false;
        cleanup.finish_known();

        PipelineSharedOps::finalize_slab_request_events(
            req_id, emit_st, was_cancelled, stop_requested, ws.pending_events,
            [this] { return flush_pending_events(); },
            [this](bool& stop, bool defer) { drain_and_handle_controls(stop, defer); });
    }

    void run_iteration(bool& stop_requested) {
        drain_and_handle_controls(stop_requested);
        if (stop_requested) {
            return;
        }
        PipeBModelLifecycleOps{eng}.process_ready_transitions();
        (void)flush_pending_events();
        drain_fresh_submits();

        if (auto& submits = eng.worker_b_state_.pending_submits; !submits.empty()) {
            WarpEngine::SubmitItem item = std::move(submits.front());
            submits.pop_front();
            execute_embed(item, stop_requested);
            PipeBModelLifecycleOps{eng}.process_ready_transitions();
            PipeBModelLifecycleOps{eng}.refresh_pipe_b_metrics();
            return;
        }

        const auto& ws = eng.worker_b_state_;
        if (!ws.pending_events.empty()) {
            eng.pipe_b_.control_channel.clear_space_pending();
            (void)flush_pending_events();
            if (!ws.pending_events.empty()) {
                eng.counters_.spsc_backpressure_stalls.fetch_add(1ULL);
                (void)eng.pipe_b_.control_channel.wait_for_work_or_space(kBackpressureWaitTimeout,
                                                                         /*wake_on_submit=*/false);
            }
            return;
        }
        if (!ws.pending_transitions.empty()) {
            PipeBModelLifecycleOps{eng}.process_ready_transitions();
            if (!ws.pending_transitions.empty()) {
                (void)eng.pipe_b_.control_channel.wait_for_work_or_space(kDrainWaitTimeout,
                                                                         /*wake_on_submit=*/true);
            }
            return;
        }
        (void)eng.pipe_b_.control_channel.wait_for_work_or_space(kIdleWaitTimeout,
                                                                 /*wake_on_submit=*/true);
    }

    void cleanup_on_exit() noexcept {
        auto& ws = eng.worker_b_state_;
        while (!ws.pending_transitions.empty()) {
            const WarpEngine::PendingTransition tr = std::move(ws.pending_transitions.front());
            ws.pending_transitions.pop_front();
            cancel_command_completion(tr.cmd);
        }
        while (!ws.deferred_controls.empty()) {
            const ControlCommand cmd = std::move(ws.deferred_controls.front());
            ws.deferred_controls.pop_front();
            cancel_command_completion(cmd);
        }
        std::vector<ControlCommand> leftover_controls;
        (void)eng.pipe_b_.control_channel.drain_controls(leftover_controls);
        for (const ControlCommand& cmd : leftover_controls) {
            cancel_command_completion(cmd);
        }
        std::vector<WarpEngine::SubmitItem> leftover_submits;
        (void)eng.pipe_b_.control_channel.drain_submits(leftover_submits);
        for (WarpEngine::SubmitItem& item : leftover_submits) {
            release_lease_once(*eng.staging_pool_, item.shared_lease, item.staging_lease_handle);
            release_pipe_b_pending(item.counted_in_pipe_b_pending);
        }
        for (WarpEngine::SubmitItem& item : ws.pending_submits) {
            release_lease_once(*eng.staging_pool_, item.shared_lease, item.staging_lease_handle);
            release_pipe_b_pending(item.counted_in_pipe_b_pending);
        }
        ws.pending_submits.clear();

        for (const auto& [id, entry] : eng.models_b_) {
            (void)entry;
            if (eng.rt_.residency_manager != nullptr) {
                (void)eng.rt_.residency_manager->prepare_unload(id, 0U);
            }
            (void)eng.rt_.governor.unregister_model(id);
            ModelLifecycleOps{eng}.unregister_admission_record(id);
            const NoexceptMutexLock lock(eng.state_mu_);
            std::erase_if(eng.shared_.model_snapshots,
                          [&id](const auto& snap) { return snap.model_id == id; });
        }
        eng.models_b_.clear();
        eng.pipe_b_stats_.active_models.store(0U);
        ws.pending_events.clear();
        ws.active_embed_request_id.reset();
        ws.active_embed_cancelled = false;
        {
            const NoexceptMutexLock lock(eng.state_mu_);
            eng.shared_.pipe_b_vram_weights_bytes = 0ULL;
        }
    }
};

// Worker-thread controller owning scheduler loop, P0-System1 priority, control handling,
// request execution, and outbound event flushing.
struct EngineWorker {
    WarpEngine& eng;

    [[nodiscard]] static warp_status_t create_impl(EngineFactoryConfig cfg,
                                                   std::unique_ptr<WarpEngine>& out) {
        out.reset();
        const uint64_t spsc_cap = (cfg.opts != nullptr && cfg.opts->spsc_ring_capacity > 0U)
                                      ? static_cast<uint64_t>(cfg.opts->spsc_ring_capacity)
                                      : SpscRing::kDefaultCapacity;

        const uint64_t pool_bytes = compute_staging_pool_bytes(cfg.opts, cfg.prober);
        const uint64_t max_pool_bytes =
            compute_staging_max_pool_bytes(cfg.opts, cfg.prober, pool_bytes);
        StagingPoolConfig spool_cfg{};
        spool_cfg.pool_bytes = pool_bytes;
        spool_cfg.max_pool_bytes = max_pool_bytes;
        spool_cfg.max_slots = kDefaultStagingMaxSlots;
        spool_cfg.pool_id = 0U;
        auto staging_pool = std::make_unique<StagingLeasePool>(spool_cfg, std::move(cfg.backing));
        if (!staging_pool->valid()) {
            return staging_pool->init_status();
        }

        WarpEngine::EngineCreateParams params{
            .prober = cfg.prober,
            .base_budget = cfg.base_budget,
            .runtime_bindings = cfg.runtime_bindings,
            .spsc_capacity = spsc_cap,
            .staging_pool = std::move(staging_pool),
            .slab_cfg = cfg.slab_override.value_or(OutputSlabPoolConfig{}),
            .green_ctx_partition = std::move(cfg.green_ctx_partition),
            .pipe_a_runtime = std::move(cfg.pipe_a_runtime),
            .cuda_residency_transfer = std::move(cfg.cuda_residency_transfer),
            .residency_manager = std::move(cfg.residency_manager),
            .model_loader = std::move(cfg.loader),
            .footprint_inspector = std::move(cfg.footprint_inspector),
            .pipe_b_cublaslt_workspace_bytes = cfg.pipe_b_cublaslt_workspace_bytes,
            .staging_max_pool_bytes = max_pool_bytes,
            .using_cuda_pinned = cfg.using_cuda_pinned,
            .allow_synthetic_test_loader_fallback = cfg.allow_synthetic_test_loader_fallback,
        };
        auto engine = std::make_unique<WarpEngine>(WarpEngine::PrivateTag{}, std::move(params));
        if (!engine->pipe_a_.eventfd.valid() || !engine->pipe_b_.eventfd.valid()) {
            return WARP_ERR_IO;
        }
        if (!engine->config_.model_loader && engine->rt_.pipe_a_runtime != nullptr) {
            WarpEngine* const raw_eng = engine.get();
            engine->config_.model_loader = [raw_eng](const warp_model_config_t& mcfg,
                                                     const scheduler::SchedulerConfig& sched_cfg,
                                                     const warp_prober_result_t& probe) {
                return default_model_loader(mcfg, sched_cfg, probe, *raw_eng->rt_.pipe_a_runtime,
                                            [raw_eng] { return raw_eng->ensure_pipe_b_runtime(); });
            };
        }

        {
            const std::scoped_lock lk(engine->sync_.mu);
            engine->workers_.a =
                std::jthread([raw = engine.get()]() noexcept { EngineWorker{*raw}.run(); });
            engine->sync_.worker_a_thread_id = engine->workers_.a.get_id();
            engine->sync_.worker_a_alive.store(true);
        }
        engine->workers_.b =
            std::jthread([raw = engine.get()]() noexcept { EngineWorkerB{*raw}.run(); });
        out = std::move(engine);
        return WARP_OK;
    }

    void run() noexcept {
        if (eng.config_.using_cuda_pinned) {
            (void)cudaSetDevice(eng.config_.prober_result.device_index);
        }

        bool stop_requested = false;
        while (!stop_requested) {
            try {
                run_iteration(stop_requested);
            } catch (const std::bad_alloc&) {
                report_active_failure_guarded(
                    WARP_ERR_OUT_OF_MEMORY,
                    "out of memory while reporting active generation failure");
            } catch (...) {
                report_active_failure_guarded(
                    WARP_ERR_INTERNAL, "internal error while reporting active generation failure");
            }
        }
        cleanup_on_exit();
    }

    void report_active_failure_guarded(warp_status_t err_status,
                                       const char* fallback_msg) noexcept {
        try {
            fail_active_generation_for_model({}, err_status);
            (void)flush_pending_events();
        } catch (...) {
            record_last_error(fallback_msg);
        }
    }

    void run_iteration(bool& stop_requested) {
        // 0. Service any cross-pipeline safe-point arena requests (e.g., Pipeline B EncoderRegion).
        eng.process_safe_point_requests_from_worker_a();

        // 1. Always drain high-priority control commands first, even under SPSC backpressure.
        drain_and_handle_controls(stop_requested);
        if (stop_requested) {
            return;
        }

        // 1b. Complete any draining transitions whose in_flight has reached 0.
        ModelLifecycleOps{eng}.process_ready_transitions();

        // 2. Try to flush any previously backpressured outbound events.
        (void)flush_pending_events();

        // 3. Drain fresh submissions, routing P0-System1 / classify requests to head-of-line queue.
        drain_fresh_submits();

        // 4. P0-System1 step-boundary dispatch strictly BEFORE queued generation or chat step().
        if (auto& p0_queue = eng.worker_state_.pending_p0_system1; !p0_queue.empty()) {
            const WarpEngine::SubmitItem classify_item = std::move(p0_queue.front());
            p0_queue.pop_front();
            execute_classify(classify_item, stop_requested);
            ModelLifecycleOps{eng}.process_ready_transitions();
            ModelLifecycleOps{eng}.refresh_cached_metrics();
            return;
        }

        // 5. Ingest queued generation submissions into their target generative facades.
        ingest_pending_submits();

        // 6. Execute queued forced-score task if present at head of pending_submits, deferring
        //    while the target model has an active mid-prefill (e.g. holding vision_embed_arena_)
        //    or zero available slots (so score_forced never collides with an active recurrent slot).
        if (auto& submits = eng.worker_state_.pending_submits;
            !submits.empty() && submits.front().task_kind == WARP_TASK_SCORE_FORCED) {
            const auto target_it = eng.models_.find(submits.front().model_id);
            if (const scheduler::EngineAvailability avail =
                    (target_it != eng.models_.end() && target_it->second.chat_facade != nullptr)
                        ? target_it->second.chat_facade->availability()
                        : scheduler::EngineAvailability{};
                !avail.has_active_prefill && avail.available_slots > 0U) {
                const WarpEngine::SubmitItem score_item = std::move(submits.front());
                submits.pop_front();
                execute_score_forced(score_item, stop_requested);
                ModelLifecycleOps{eng}.process_ready_transitions();
                ModelLifecycleOps{eng}.refresh_cached_metrics();
                return;
            }
        }

        // 7. Retry any queued answer_now commands for newly admitted requests.
        if (!eng.worker_state_.pending_answer_now.empty()) {
            std::erase_if(eng.worker_state_.pending_answer_now, [this](uint64_t req_id) {
                const auto active_it = eng.worker_state_.active_requests.find(req_id);
                if (active_it == eng.worker_state_.active_requests.end()) {
                    return true;
                }
                const auto model_it = eng.models_.find(active_it->second.model_id);
                return model_it == eng.models_.end() || model_it->second.chat_facade == nullptr ||
                       model_it->second.chat_facade->answer_now(req_id) == WARP_OK;
            });
        }

        // 8. Step generation (submission depth = 1) or sleep on idle / lossless backpressure.
        step_or_wait_generation();
    }

    void wait_when_idle() {
        eng.process_safe_point_requests_from_worker_a();
        if (const auto& ws = eng.worker_state_; !ws.pending_transitions.empty()) {
            ModelLifecycleOps{eng}.process_ready_transitions();
            if (!ws.pending_transitions.empty()) {
                (void)eng.pipe_a_.control_channel.wait_for_work_or_space(kDrainWaitTimeout,
                                                                         /*wake_on_submit=*/true);
            }
            return;
        }
        (void)eng.pipe_a_.control_channel.wait_for_work_or_space(kIdleWaitTimeout,
                                                                 /*wake_on_submit=*/true);
        eng.process_safe_point_requests_from_worker_a();
    }

    [[nodiscard]] std::vector<std::string> collect_active_generate_models() const {
        std::vector<std::string> models_to_step;
        models_to_step.reserve(eng.models_.size());
        for (const auto& [req_id, state] : eng.worker_state_.active_requests) {
            (void)req_id;
            if (!state.is_score_forced &&
                std::ranges::find(models_to_step, state.model_id) == models_to_step.end()) {
                models_to_step.push_back(state.model_id);
            }
        }
        return models_to_step;
    }

    void step_or_wait_generation() {
        const auto& ws = eng.worker_state_;
        const bool has_active_gen = !ws.active_requests.empty();
        const bool has_pending_out = !ws.pending_events.empty();

        if (!has_active_gen && !has_pending_out && ws.pending_submits.empty() &&
            ws.pending_p0_system1.empty()) {
            wait_when_idle();
            return;
        }

        // Enforce lossless backpressure before stepping generation.
        if (has_pending_out || (has_active_gen && !can_step_generation())) {
            eng.pipe_a_.control_channel.clear_space_pending();
            (void)flush_pending_events();
            if (!ws.pending_events.empty() || (has_active_gen && !can_step_generation())) {
                eng.counters_.spsc_backpressure_stalls.fetch_add(1ULL);
                (void)eng.pipe_a_.control_channel.wait_for_work_or_space(kBackpressureWaitTimeout,
                                                                         /*wake_on_submit=*/false);
                return;
            }
        }
        if (!has_active_gen) {
            return;
        }

        for (const std::string& model_id : collect_active_generate_models()) {
            const auto it = eng.models_.find(model_id);
            if (it == eng.models_.end() || it->second.kind != ModelKind::Generate ||
                it->second.residency != WARP_RESIDENCY_VRAM_ACTIVE ||
                it->second.chat_facade == nullptr) {
                continue;
            }
            bool has_unencoded_media = false;
            for (const auto& [req_id, state] : eng.worker_state_.active_requests) {
                (void)req_id;
                if (state.model_id == model_id && state.is_multimodal &&
                    state.shared_lease != nullptr && state.shared_lease->load() != kInvalidHandle) {
                    has_unencoded_media = true;
                    break;
                }
            }
            const ScopedEncoderOwnerLockA enc_lock(eng, has_unencoded_media);
            if (const warp_status_t st = it->second.chat_facade->step(
                    [this](const scheduler::StepEvent& ev) { emit_step_event(ev); });
                st != WARP_OK) {
                fail_active_generation_for_model(model_id, st);
            }
        }
        eng.process_safe_point_requests_from_worker_a();
        ModelLifecycleOps{eng}.process_ready_transitions();
        ModelLifecycleOps{eng}.refresh_cached_metrics();
        (void)flush_pending_events();
    }

    void cleanup_on_exit() noexcept {
        {
            const NoexceptMutexLock lk(eng.sync_.mu);
            eng.sync_.worker_a_alive.store(false);
            eng.sync_.pending.store(false);
            while (!eng.sync_.queue.empty()) {
                auto task = std::move(eng.sync_.queue.front());
                eng.sync_.queue.pop_front();
                try {
                    task->done.set_value();
                } catch (...) {
                    record_last_error("safe-point cancellation failed");
                }
            }
        }
        eng.sync_.cv.notify_all();

        auto& ws = eng.worker_state_;
        while (!ws.pending_transitions.empty()) {
            const WarpEngine::PendingTransition tr = std::move(ws.pending_transitions.front());
            ws.pending_transitions.pop_front();
            cancel_command_completion(tr.cmd);
        }
        while (!ws.deferred_controls.empty()) {
            const ControlCommand cmd = std::move(ws.deferred_controls.front());
            ws.deferred_controls.pop_front();
            cancel_command_completion(cmd);
        }
        std::vector<ControlCommand> leftover_controls;
        (void)eng.pipe_a_.control_channel.drain_controls(leftover_controls);
        for (const ControlCommand& cmd : leftover_controls) {
            cancel_command_completion(cmd);
        }

        std::vector<WarpEngine::SubmitItem> leftover_submits;
        (void)eng.pipe_a_.control_channel.drain_submits(leftover_submits);
        for (WarpEngine::SubmitItem& item : leftover_submits) {
            release_unadmitted_resources(item);
        }
        for (WarpEngine::SubmitItem& item : ws.pending_p0_system1) {
            release_unadmitted_resources(item);
        }
        ws.pending_p0_system1.clear();
        for (WarpEngine::SubmitItem& item : ws.pending_submits) {
            release_unadmitted_resources(item);
        }
        ws.pending_submits.clear();

        // Unregister all governor arenas and models BEFORE destroying facades so no arena callback
        // can ever dangle during shutdown.
        for (const auto& [id, entry] : eng.models_) {
            (void)entry;
            (void)eng.rt_.governor.unregister_arena(id + ":va_gdn");
            (void)eng.rt_.governor.unregister_arena(id + ":va_moe");
            (void)eng.rt_.governor.unregister_arena(id + ":va_kv");
            (void)eng.rt_.governor.unregister_model(id);
        }

        {
            const std::unique_lock dir_lock(eng.admission_dir_mu_);
            for (const auto& rec : eng.admission_dir_) {
                clear_reactivation_state(rec);
                rec->slot.reset(ModelLifecycleState::Unloaded, 0U, 0U, 0U);
            }
            eng.admission_dir_.clear();
        }

        if (eng.rt_.residency_manager != nullptr) {
            eng.rt_.residency_manager->clear();
        }
        eng.models_.clear();

        for (auto& [req_id, state] : ws.active_requests) {
            (void)req_id;
            release_lease_once(*eng.staging_pool_, state.shared_lease, state.staging_lease_handle);
        }
        ws.active_requests.clear();
        ws.pending_answer_now.clear();
        ws.pending_events.clear();
        ws.active_score_request_id.reset();
        ws.active_classify_request_id.reset();
        ws.active_score_cancelled = false;
        ws.active_classify_cancelled = false;
        {
            const std::scoped_lock lock(eng.state_mu_);
            eng.shared_.model_snapshots.clear();
            eng.shared_.known_requests.clear();
            eng.shared_.cached_metrics = scheduler::EngineMetrics{};
            eng.shared_.last_accounting = VramAccountingSnapshot{};
            eng.shared_.vram_moe_bytes = 0ULL;
            eng.shared_.vram_scratch_bytes =
                compute_vram_scratch_bytes(eng.rt_.bindings, eng.config_.prober_result);
        }
    }

    void release_unadmitted_resources(WarpEngine::SubmitItem& item) noexcept {
        free_matcher_if_present(item.gen.grammar_matcher);
        release_lease_once(*eng.staging_pool_, item.shared_lease, item.staging_lease_handle);
    }

    void drain_fresh_submits() {
        std::vector<WarpEngine::SubmitItem> fresh;
        (void)eng.pipe_a_.control_channel.drain_submits(fresh);
        for (WarpEngine::SubmitItem& item : fresh) {
            if (item.task_kind == WARP_TASK_CLASSIFY) {
                eng.worker_state_.pending_p0_system1.push_back(std::move(item));
            } else {
                eng.worker_state_.pending_submits.push_back(std::move(item));
            }
        }
    }

    void drain_and_handle_controls(bool& stop_requested, bool defer_structural = false) {
        PipelineSharedOps::drain_and_handle_controls(
            eng.worker_state_.deferred_controls, eng.pipe_a_.control_channel, stop_requested,
            defer_structural,
            [this](const ControlCommand& cmd, bool& stop) { handle_control_command(cmd, stop); });
    }

    void handle_control_command(const ControlCommand& cmd, bool& stop_requested) {
        using enum ControlCommandKind;
        switch (cmd.kind) {
        case Shutdown:
            stop_requested = true;
            return;
        case Cancel:
            handle_cancel(cmd.request_id);
            return;
        case AnswerNow:
            handle_answer_now(cmd.request_id);
            return;
        case CacheClear:
            ModelLifecycleOps{eng}.handle_cache_clear(cmd);
            return;
        case ModelLoad:
            ModelLifecycleOps{eng}.handle_model_load(cmd);
            return;
        case SetResidency:
            ModelLifecycleOps{eng}.handle_set_residency(cmd);
            return;
        case ExecuteParkingPlan:
            complete_command(cmd, WARP_ERR_UNSUPPORTED);
            return;
        }
    }

    [[nodiscard]] bool cancel_from_queue(std::deque<WarpEngine::SubmitItem>& queue,
                                         uint64_t request_id) {
        const auto it =
            std::ranges::find_if(queue, [request_id](const WarpEngine::SubmitItem& item) noexcept {
                return item.request_id == request_id;
            });
        if (it == queue.end()) {
            return false;
        }
        auto& ws = eng.worker_state_;
        release_unadmitted_resources(*it);
        queue.erase(it);
        ws.pending_answer_now.erase(request_id);
        remove_known_request_id(request_id);
        ws.pending_events.push_back(WarpEngine::PendingEvent{
            .event = make_terminal_event(request_id, WARP_ERR_CANCELLED, WARP_EVENT_COMPLETE,
                                         WARP_FINISH_CANCELLED),
        });
        (void)flush_pending_events();
        return true;
    }

    void handle_cancel(uint64_t request_id) {
        auto& ws = eng.worker_state_;
        if (ws.active_score_request_id.has_value() && *ws.active_score_request_id == request_id) {
            ws.active_score_cancelled = true;
            return;
        }
        if (ws.active_classify_request_id.has_value() &&
            *ws.active_classify_request_id == request_id) {
            ws.active_classify_cancelled = true;
            return;
        }

        // Drain any not-yet-ingested submits first so cancel matches immediately queued requests.
        drain_fresh_submits();

        if (cancel_from_queue(ws.pending_p0_system1, request_id) ||
            cancel_from_queue(ws.pending_submits, request_id)) {
            return;
        }

        if (const auto active_it = ws.active_requests.find(request_id);
            active_it != ws.active_requests.end()) {
            if (!active_it->second.is_score_forced) {
                if (const auto model_it = eng.models_.find(active_it->second.model_id);
                    model_it != eng.models_.end() && model_it->second.chat_facade != nullptr) {
                    (void)model_it->second.chat_facade->cancel(request_id);
                }
            }
            release_request_resources(request_id);
            ws.pending_answer_now.erase(request_id);
            remove_known_request_id(request_id);
            ws.pending_events.push_back(WarpEngine::PendingEvent{
                .event = make_terminal_event(request_id, WARP_ERR_CANCELLED, WARP_EVENT_COMPLETE,
                                             WARP_FINISH_CANCELLED),
            });
            ModelLifecycleOps{eng}.refresh_cached_metrics();
            (void)flush_pending_events();
        }
    }

    void handle_answer_now(uint64_t request_id) {
        drain_fresh_submits();
        auto& ws = eng.worker_state_;
        for (WarpEngine::SubmitItem& item : ws.pending_submits) {
            if (item.request_id == request_id) {
                item.pending_answer_now = true;
                return;
            }
        }
        if (const auto active_it = ws.active_requests.find(request_id);
            active_it != ws.active_requests.end()) {
            const auto model_it = eng.models_.find(active_it->second.model_id);
            if (model_it != eng.models_.end() && model_it->second.chat_facade != nullptr &&
                model_it->second.chat_facade->answer_now(request_id) != WARP_OK) {
                ws.pending_answer_now.insert(request_id);
            }
        }
    }

    void finish_unadmitted_submit(WarpEngine::SubmitItem& item, warp_status_t status,
                                  warp_event_kind_t kind, warp_finish_reason_t reason) {
        release_unadmitted_resources(item);
        remove_known_request_id(item.request_id);
        eng.worker_state_.pending_events.push_back(WarpEngine::PendingEvent{
            .event = make_terminal_event(item.request_id, status, kind, reason),
        });
    }

    void ingest_pending_submits() {
        auto& ws = eng.worker_state_;

        while (!ws.pending_submits.empty()) {
            WarpEngine::SubmitItem& front = ws.pending_submits.front();
            if (front.task_kind == WARP_TASK_SCORE_FORCED) {
                // Forced-score items execute directly in the main loop.
                return;
            }

            WarpEngine::SubmitItem item = std::move(front);
            ws.pending_submits.pop_front();

            const auto model_it = eng.models_.find(item.model_id);
            if (model_it == eng.models_.end() || model_it->second.kind != ModelKind::Generate ||
                model_it->second.residency != WARP_RESIDENCY_VRAM_ACTIVE ||
                model_it->second.chat_facade == nullptr) {
                finish_unadmitted_submit(item, WARP_ERR_NOT_FOUND, WARP_EVENT_ERROR,
                                         WARP_FINISH_ERROR);
                continue;
            }
            if (item.gen.max_new_tokens == 0) {
                finish_unadmitted_submit(item, WARP_OK, WARP_EVENT_COMPLETE, WARP_FINISH_LENGTH);
                continue;
            }
            scheduler::PipeAEngineFacade& facade = *model_it->second.chat_facade;
            if (const warp_status_t st = facade.submit(item.gen); st != WARP_OK) {
                finish_unadmitted_submit(item, st, WARP_EVENT_ERROR, WARP_FINISH_ERROR);
                continue;
            }

            // Ownership of item.gen.grammar_matcher transferred into facade.
            item.gen.grammar_matcher = nullptr;
            ws.active_requests.try_emplace(item.request_id,
                                           WarpEngine::ActiveRequestState{
                                               .model_id = item.model_id,
                                               .staging_lease_handle = item.staging_lease_handle,
                                               .shared_lease = item.shared_lease,
                                               .step_index = 0U,
                                               .needs_top_logprobs = item.needs_top_logprobs,
                                               .is_score_forced = false,
                                               .is_multimodal = item.is_multimodal,
                                           });
            if (item.pending_answer_now || ws.pending_answer_now.contains(item.request_id)) {
                if (facade.answer_now(item.request_id) == WARP_OK) {
                    ws.pending_answer_now.erase(item.request_id);
                } else {
                    ws.pending_answer_now.insert(item.request_id);
                }
            }
        }
    }

    [[nodiscard]] warp_status_t
    wait_for_slab_event_space(uint32_t bytes, const bool& cancelled_flag, bool& stop_requested) {
        const PipelineSharedOps::SlabWaitTarget target{
            .eng = eng,
            .ch = eng.pipe_a_,
            .pending_events = eng.worker_state_.pending_events,
            .bytes = bytes,
            .cancelled_flag = cancelled_flag,
            .stop_requested = stop_requested,
        };
        return PipelineSharedOps::wait_for_slab_event_space(
            target, [this] { eng.process_safe_point_requests_from_worker_a(); },
            [this](bool& stop, bool defer) { drain_and_handle_controls(stop, defer); },
            [this] { return flush_pending_events(); });
    }

    struct InFlightRequestCleanupGuard {
        EngineWorker* worker = nullptr;
        uint64_t req_id = 0ULL;
        uint64_t lease_handle = kInvalidHandle;
        std::shared_ptr<std::atomic<uint64_t>> shared_lease;
        bool known_active = true;

        InFlightRequestCleanupGuard(
            EngineWorker* w, uint64_t id, uint64_t lease,
            std::shared_ptr<std::atomic<uint64_t>> shared = nullptr) noexcept
            : worker(w), req_id(id), lease_handle(lease), shared_lease(std::move(shared)) {}
        ~InFlightRequestCleanupGuard() noexcept {
            release_lease();
            finish_known();
        }

        InFlightRequestCleanupGuard(const InFlightRequestCleanupGuard&) = delete;
        InFlightRequestCleanupGuard& operator=(const InFlightRequestCleanupGuard&) = delete;
        InFlightRequestCleanupGuard(InFlightRequestCleanupGuard&&) = delete;
        InFlightRequestCleanupGuard& operator=(InFlightRequestCleanupGuard&&) = delete;

        void release_lease() noexcept {
            release_lease_once(*worker->eng.staging_pool_, shared_lease, lease_handle);
        }

        void finish_known() noexcept {
            if (known_active) {
                worker->remove_known_request_id(req_id);
                known_active = false;
            }
        }
    };

    [[nodiscard]] warp_status_t emit_classify_logits_events(uint64_t req_id, uint32_t num_questions,
                                                            uint32_t num_classes,
                                                            uint32_t slab_bytes,
                                                            bool& stop_requested) {
        const auto& ws = eng.worker_state_;
        for (uint32_t q = 0U; q < num_questions; ++q) {
            if (const warp_status_t wait_st = wait_for_slab_event_space(
                    slab_bytes, ws.active_classify_cancelled, stop_requested);
                wait_st != WARP_OK) {
                return wait_st;
            }
            const OutputSlabLease slab =
                eng.pipe_a_.output_slabs.acquire(slab_bytes, WARP_SLAB_CLASSIFY);
            if (!slab.valid()) {
                return WARP_ERR_INTERNAL;
            }
            std::memcpy(slab.data,
                        ws.classify_logits_scratch.data() + (static_cast<size_t>(q) * num_classes),
                        slab_bytes);

            const bool is_final = (q + 1U == num_questions);
            warp_event_t ev{};
            ev.request_id = req_id;
            ev.output_slab_handle = slab.handle;
            ev.output_slab_data = slab.data;
            ev.timestamp_ns = monotonic_ns();
            ev.token_id = -1;
            ev.logprob = 0.0F;
            ev.step_index = q;
            ev.output_slab_bytes = slab_bytes;
            ev.status = static_cast<uint32_t>(WARP_OK);
            ev.aux_u32 = num_classes;
            ev.flags = is_final ? WARP_EVENT_FLAG_FINISHED : WARP_EVENT_FLAG_NONE;
            ev.top_logprobs_count = 0U;
            ev.event_kind = static_cast<uint8_t>(WARP_EVENT_CLASSIFY);
            ev.output_slab_kind = static_cast<uint8_t>(WARP_SLAB_CLASSIFY);
            ev.reasoning_phase = static_cast<uint8_t>(WARP_PHASE_ANSWER);
            ev.finish_reason = static_cast<uint8_t>(is_final ? WARP_FINISH_STOP : WARP_FINISH_NONE);

            (void)eng.pipe_a_.spsc_ring.try_push(ev);
            eng.pipe_a_.eventfd.notify_after_push();
        }
        return WARP_OK;
    }

    void execute_classify(const WarpEngine::SubmitItem& item, bool& stop_requested) {
        const uint64_t req_id = item.request_id;
        auto& ws = eng.worker_state_;
        InFlightRequestCleanupGuard cleanup(this, req_id, item.staging_lease_handle);

        const auto model_it = eng.models_.find(item.model_id);
        if (model_it == eng.models_.end() || model_it->second.kind != ModelKind::Classify ||
            model_it->second.residency != WARP_RESIDENCY_VRAM_ACTIVE ||
            model_it->second.classify_facade == nullptr) {
            cleanup.release_lease();
            cleanup.finish_known();
            ws.pending_events.push_back(WarpEngine::PendingEvent{
                .event = make_terminal_event(req_id, WARP_ERR_NOT_FOUND, WARP_EVENT_ERROR,
                                             WARP_FINISH_ERROR),
            });
            (void)flush_pending_events();
            return;
        }

        ws.active_classify_request_id = req_id;
        ws.active_classify_cancelled = false;
        const ActiveScopedRequestGuard guard(ws.active_classify_request_id,
                                             ws.active_classify_cancelled);

        ClassifyModelFacade& facade = *model_it->second.classify_facade;
        const ClassifyModelSpec spec = facade.spec();
        const uint32_t num_classes = spec.num_readout_classes;
        const auto num_questions = static_cast<uint32_t>(item.classify.markers.size());

        ws.classify_logits_scratch.clear();
        warp_status_t run_st = WARP_OK;
        {
            constexpr size_t kClassifyEncoderBorrowTokenThreshold = 1024U;
            const ScopedEncoderOwnerLockA enc_lock(eng, item.classify.tokens.size() >
                                                            kClassifyEncoderBorrowTokenThreshold);
            run_st = facade.run_classify(item.classify, ws.classify_logits_scratch);
        }

        // Staging lease is no longer needed once run_classify finishes reading staged arrays.
        cleanup.release_lease();

        if (run_st != WARP_OK) {
            ws.active_classify_request_id.reset();
            ws.active_classify_cancelled = false;
            cleanup.finish_known();
            ws.pending_events.push_back(WarpEngine::PendingEvent{
                .event = make_terminal_event(req_id, run_st, WARP_EVENT_ERROR, WARP_FINISH_ERROR),
            });
            (void)flush_pending_events();
            drain_and_handle_controls(stop_requested, /*defer_structural=*/false);
            return;
        }

        const uint64_t expected_floats =
            static_cast<uint64_t>(num_questions) * static_cast<uint64_t>(num_classes);
        const uint64_t slab_bytes_u64 = static_cast<uint64_t>(num_classes) * sizeof(float);
        if (num_classes == 0U || slab_bytes_u64 > kOutputSlabMaxBytes ||
            ws.classify_logits_scratch.size() != expected_floats) {
            ws.active_classify_request_id.reset();
            ws.active_classify_cancelled = false;
            cleanup.finish_known();
            ws.pending_events.push_back(WarpEngine::PendingEvent{
                .event = make_terminal_event(req_id, WARP_ERR_INTERNAL, WARP_EVENT_ERROR,
                                             WARP_FINISH_ERROR),
            });
            (void)flush_pending_events();
            drain_and_handle_controls(stop_requested, /*defer_structural=*/false);
            return;
        }

        const warp_status_t emit_st =
            emit_classify_logits_events(req_id, num_questions, num_classes,
                                        static_cast<uint32_t>(slab_bytes_u64), stop_requested);

        const bool was_cancelled = ws.active_classify_cancelled;
        ws.active_classify_request_id.reset();
        ws.active_classify_cancelled = false;
        cleanup.finish_known();

        PipelineSharedOps::finalize_slab_request_events(
            req_id, emit_st, was_cancelled, stop_requested, ws.pending_events,
            [this] { return flush_pending_events(); },
            [this](bool& stop, bool defer) { drain_and_handle_controls(stop, defer); });
    }

    [[nodiscard]] warp_status_t handle_score_chunk(ScoreChunkState& state, uint32_t chunk_offset,
                                                   std::span<const warp_score_entry_t> entries,
                                                   uint32_t prefix_hit_tokens, bool is_final) {
        if (entries.empty()) {
            return WARP_OK;
        }
        const auto bytes = static_cast<uint32_t>(entries.size() * sizeof(warp_score_entry_t));
        if (bytes > kOutputSlabMaxBytes) {
            return WARP_ERR_INTERNAL;
        }
        if (const warp_status_t wait_st = wait_for_slab_event_space(
                bytes, eng.worker_state_.active_score_cancelled, state.stop_requested);
            wait_st != WARP_OK) {
            return wait_st;
        }

        const OutputSlabLease slab = eng.pipe_a_.output_slabs.acquire(bytes, WARP_SLAB_SCORE_CHUNK);
        if (!slab.valid()) {
            return WARP_ERR_INTERNAL;
        }
        std::memcpy(slab.data, entries.data(), bytes);

        warp_event_t ev{};
        ev.request_id = state.req_id;
        ev.output_slab_handle = slab.handle;
        ev.output_slab_data = slab.data;
        ev.timestamp_ns = monotonic_ns();
        ev.token_id = -1;
        ev.logprob = 0.0F;
        ev.step_index = chunk_offset;
        ev.output_slab_bytes = bytes;
        ev.status = static_cast<uint32_t>(WARP_OK);
        ev.aux_u32 = prefix_hit_tokens;
        ev.flags = is_final ? WARP_EVENT_FLAG_FINISHED : WARP_EVENT_FLAG_NONE;
        ev.top_logprobs_count = static_cast<uint16_t>(entries.size());
        ev.event_kind = static_cast<uint8_t>(WARP_EVENT_SCORE_CHUNK);
        ev.output_slab_kind = static_cast<uint8_t>(WARP_SLAB_SCORE_CHUNK);
        ev.reasoning_phase = static_cast<uint8_t>(WARP_PHASE_ANSWER);
        ev.finish_reason = static_cast<uint8_t>(is_final ? WARP_FINISH_STOP : WARP_FINISH_NONE);

        if (is_final) {
            ModelLifecycleOps{eng}.refresh_cached_metrics();
        }
        (void)eng.pipe_a_.spsc_ring.try_push(ev);
        eng.pipe_a_.eventfd.notify_after_push();
        state.emitted_any = true;
        return WARP_OK;
    }

    void execute_score_forced(const WarpEngine::SubmitItem& item, bool& stop_requested) {
        const uint64_t req_id = item.request_id;
        auto& ws = eng.worker_state_;
        InFlightRequestCleanupGuard cleanup(this, req_id, item.staging_lease_handle,
                                            item.shared_lease);

        const auto model_it = eng.models_.find(item.model_id);
        if (model_it == eng.models_.end() || model_it->second.kind != ModelKind::Generate ||
            model_it->second.residency != WARP_RESIDENCY_VRAM_ACTIVE ||
            model_it->second.chat_facade == nullptr) {
            cleanup.release_lease();
            cleanup.finish_known();
            ws.pending_events.push_back(WarpEngine::PendingEvent{
                .event = make_terminal_event(req_id, WARP_ERR_NOT_FOUND, WARP_EVENT_ERROR,
                                             WARP_FINISH_ERROR),
            });
            (void)flush_pending_events();
            return;
        }

        ws.active_score_request_id = req_id;
        ws.active_score_cancelled = false;
        const ActiveScopedRequestGuard score_guard(ws.active_score_request_id,
                                                   ws.active_score_cancelled);
        bool emitted_any = false;
        ScoreChunkState chunk_state{
            .req_id = req_id,
            .stop_requested = stop_requested,
            .emitted_any = emitted_any,
        };
        const auto on_chunk = [this, &chunk_state](uint32_t chunk_offset,
                                                   std::span<const warp_score_entry_t> entries,
                                                   uint32_t prefix_hit_tokens, bool is_final) {
            return handle_score_chunk(chunk_state, chunk_offset, entries, prefix_hit_tokens,
                                      is_final);
        };

        warp_status_t st = WARP_OK;
        {
            const ScopedEncoderOwnerLockA enc_lock(eng, !item.score.media_spans.empty());
            st = model_it->second.chat_facade->score_forced_chunks(item.score, on_chunk);
        }

        const bool was_cancelled = ws.active_score_cancelled;
        ws.active_score_request_id.reset();
        ws.active_score_cancelled = false;

        cleanup.release_lease();
        cleanup.finish_known();

        if (stop_requested) {
            drain_and_handle_controls(stop_requested, /*defer_structural=*/false);
            return;
        }

        if (was_cancelled || st == WARP_ERR_CANCELLED) {
            ws.pending_events.push_back(WarpEngine::PendingEvent{
                .event = make_terminal_event(req_id, WARP_ERR_CANCELLED, WARP_EVENT_COMPLETE,
                                             WARP_FINISH_CANCELLED),
            });
        } else if (st != WARP_OK) {
            ws.pending_events.push_back(WarpEngine::PendingEvent{
                .event = make_terminal_event(req_id, st, WARP_EVENT_ERROR, WARP_FINISH_ERROR),
            });
        } else if (!emitted_any) {
            ws.pending_events.push_back(WarpEngine::PendingEvent{
                .event =
                    make_terminal_event(req_id, WARP_OK, WARP_EVENT_COMPLETE, WARP_FINISH_STOP),
            });
        }
        (void)flush_pending_events();
        drain_and_handle_controls(stop_requested, /*defer_structural=*/false);
    }

    void emit_step_event(const scheduler::StepEvent& step_ev) {
        auto& ws = eng.worker_state_;
        uint32_t step_idx = 0U;
        if (const auto it = ws.active_requests.find(step_ev.request_id);
            it != ws.active_requests.end()) {
            step_idx = it->second.step_index++;
        }

        WarpEngine::PendingEvent pe{};
        warp_event_t& ev = pe.event;
        ev.request_id = step_ev.request_id;
        ev.output_slab_handle = kInvalidHandle;
        ev.output_slab_data = nullptr;
        ev.timestamp_ns = monotonic_ns();
        ev.token_id = step_ev.token_id;
        ev.logprob = step_ev.logprob;
        ev.step_index = step_idx;
        ev.output_slab_bytes = 0U;
        ev.status = static_cast<uint32_t>(step_ev.status);
        ev.aux_u32 = 0U;

        uint16_t flags = WARP_EVENT_FLAG_NONE;
        if (step_ev.is_finished) {
            flags |= WARP_EVENT_FLAG_FINISHED;
        }
        if (step_ev.is_forced) {
            flags |= WARP_EVENT_FLAG_FORCED;
        }
        if (step_ev.grammar_mutated) {
            flags |= WARP_EVENT_FLAG_GRAMMAR_MUTATED;
        }
        ev.flags = flags;

        const uint32_t top_n = std::min<uint32_t>(step_ev.top_count, WARP_MAX_TOP_LOGPROBS);
        ev.top_logprobs_count = static_cast<uint16_t>(top_n);
        warp_event_kind_t event_kind = WARP_EVENT_TOKEN;
        if (step_ev.status != WARP_OK) {
            event_kind = WARP_EVENT_ERROR;
        } else if (step_ev.token_id < 0 && step_ev.is_finished) {
            event_kind = WARP_EVENT_COMPLETE;
        }
        ev.event_kind = static_cast<uint8_t>(event_kind);
        ev.output_slab_kind = static_cast<uint8_t>(WARP_SLAB_NONE);
        ev.reasoning_phase = static_cast<uint8_t>(step_ev.phase);

        warp_finish_reason_t reason = step_ev.finish_reason;
        if (step_ev.is_finished && reason == WARP_FINISH_NONE) {
            reason = (step_ev.status != WARP_OK) ? WARP_FINISH_ERROR : WARP_FINISH_STOP;
        }
        ev.finish_reason = static_cast<uint8_t>(reason);

        if (top_n > 0U) {
            pe.slab_kind = WARP_SLAB_TOP_LOGPROBS;
            pe.slab_bytes = top_n * static_cast<uint32_t>(sizeof(warp_top_logprob_t));
            for (uint32_t i = 0U; i < top_n; ++i) {
                pe.top_logprobs[i] = warp_top_logprob_t{
                    .token_id = step_ev.top_logprobs[i].token_id,
                    .logprob = step_ev.top_logprobs[i].logprob,
                };
            }
        }

        ws.pending_events.push_back(pe);

        if (step_ev.is_finished) {
            release_request_resources(step_ev.request_id);
            ws.pending_answer_now.erase(step_ev.request_id);
            remove_known_request_id(step_ev.request_id);
        }
    }

    void fail_active_generation_for_model(std::string_view model_id, warp_status_t err_status) {
        auto& ws = eng.worker_state_;
        std::vector<uint64_t> ids;
        ids.reserve(ws.active_requests.size());
        for (const auto& [req_id, state] : ws.active_requests) {
            if (!state.is_score_forced && (model_id.empty() || state.model_id == model_id)) {
                ids.push_back(req_id);
            }
        }
        for (const uint64_t req_id : ids) {
            if (const auto active_it = ws.active_requests.find(req_id);
                active_it != ws.active_requests.end()) {
                if (const auto model_it = eng.models_.find(active_it->second.model_id);
                    model_it != eng.models_.end() && model_it->second.chat_facade != nullptr) {
                    (void)model_it->second.chat_facade->cancel(req_id);
                }
            }
            release_request_resources(req_id);
            ws.pending_answer_now.erase(req_id);
            remove_known_request_id(req_id);
            ws.pending_events.push_back(WarpEngine::PendingEvent{
                .event =
                    make_terminal_event(req_id, err_status, WARP_EVENT_ERROR, WARP_FINISH_ERROR),
            });
        }
    }

    [[nodiscard]] bool try_flush_front_event() noexcept {
        if (eng.pipe_a_.spsc_ring.free_space_producer(1ULL) == 0ULL) {
            return false;
        }
        auto& queue = eng.worker_state_.pending_events;
        WarpEngine::PendingEvent& front = queue.front();
        if (front.slab_bytes > 0U) {
            if (!eng.pipe_a_.output_slabs.has_available(front.slab_bytes)) {
                return false;
            }
            const OutputSlabLease slab =
                eng.pipe_a_.output_slabs.acquire(front.slab_bytes, front.slab_kind);
            if (!slab.valid()) {
                return false;
            }
            std::memcpy(slab.data, front.top_logprobs.data(), front.slab_bytes);
            front.event.output_slab_handle = slab.handle;
            front.event.output_slab_data = slab.data;
            front.event.output_slab_bytes = front.slab_bytes;
            front.event.output_slab_kind = static_cast<uint8_t>(front.slab_kind);
        }

        (void)eng.pipe_a_.spsc_ring.try_push(front.event);
        queue.pop_front();
        return true;
    }

    [[nodiscard]] bool flush_pending_events() noexcept {
        bool pushed_any = false;
        const auto& queue = eng.worker_state_.pending_events;
        while (!queue.empty() && try_flush_front_event()) {
            pushed_any = true;
        }
        if (pushed_any) {
            eng.pipe_a_.eventfd.notify_after_push();
        }
        return queue.empty();
    }

    [[nodiscard]] bool can_step_generation() noexcept {
        uint32_t max_batch_sum = 0U;
        for (const auto& [id, entry] : eng.models_) {
            (void)id;
            if (entry.kind == ModelKind::Generate &&
                entry.residency == WARP_RESIDENCY_VRAM_ACTIVE) {
                max_batch_sum += entry.max_batch;
            }
        }
        if (max_batch_sum == 0U) {
            max_batch_sum = kDefaultMaxBatch;
        }

        const uint64_t ring_cap = eng.pipe_a_.spsc_ring.capacity();
        const uint64_t cancel_headroom = std::min<uint64_t>(
            static_cast<uint64_t>(max_batch_sum) + 4ULL, std::max<uint64_t>(1ULL, ring_cap / 4ULL));
        const uint64_t active_batch = std::max<uint64_t>(
            1ULL, std::min<uint64_t>(eng.worker_state_.active_requests.size(), max_batch_sum));
        if (const uint64_t needed = std::min<uint64_t>(ring_cap, active_batch + cancel_headroom);
            eng.pipe_a_.spsc_ring.free_space_producer(needed) < needed) {
            return false;
        }

        for (const auto& [req_id, state] : eng.worker_state_.active_requests) {
            (void)req_id;
            if (!state.needs_top_logprobs) {
                continue;
            }
            if (constexpr uint32_t kMaxTopBytes =
                    WARP_MAX_TOP_LOGPROBS * static_cast<uint32_t>(sizeof(warp_top_logprob_t));
                !eng.pipe_a_.output_slabs.has_available(kMaxTopBytes)) {
                return false;
            }
            break;
        }
        return true;
    }

    void release_request_resources(uint64_t request_id) noexcept {
        auto& active = eng.worker_state_.active_requests;
        if (const auto it = active.find(request_id); it != active.end()) {
            release_lease_once(*eng.staging_pool_, it->second.shared_lease,
                               it->second.staging_lease_handle);
            active.erase(it);
        }
    }

    void remove_known_request_id(uint64_t request_id) noexcept {
        WarpEngine::RequestTrackEntry tracked{};
        {
            const NoexceptMutexLock lock(eng.state_mu_);
            const auto it = eng.shared_.known_requests.find(request_id);
            if (it == eng.shared_.known_requests.end()) {
                return;
            }
            tracked = std::move(it->second);
            eng.shared_.known_requests.erase(it);
        }
        if (tracked.admission != nullptr) {
            tracked.admission->slot.release_kv_blocks(tracked.reserved_swa_blocks,
                                                      tracked.reserved_global_blocks);
            tracked.admission->slot.release_admitted();
        }
    }

    [[nodiscard]] static warp_status_t
    try_commit_admitted_submit(WarpEngine& eng, const warp_request_t& req,
                               WarpEngine::SubmitItem& item,
                               const std::shared_ptr<WarpEngine::ModelAdmissionRecord>& rec,
                               const std::optional<StagingLeaseView>& lease_view) {
        auto release_slot_and_wake = [&eng, &rec](bool release_kv, uint32_t swa_blocks,
                                                  uint32_t global_blocks) noexcept {
            if (release_kv) {
                rec->slot.release_kv_blocks(swa_blocks, global_blocks);
            }
            rec->slot.release_admitted();
            if (is_draining_state(rec->slot.state())) {
                if (rec->kind == ModelKind::Embed) {
                    eng.pipe_b_.control_channel.notify_space_available();
                } else {
                    eng.pipe_a_.control_channel.notify_space_available();
                }
            }
        };

        if (const warp_status_t reval_st =
                WarpEngine::validate_submit_against_admission(req, *rec, lease_view, item);
            reval_st != WARP_OK) {
            release_slot_and_wake(/*release_kv=*/false, 0U, 0U);
            return reval_st;
        }
        const auto [req_swa_blocks, req_global_blocks] = compute_request_kv_blocks(
            *rec, item.task_kind, req.prompt_token_count, req.max_new_tokens);
        if (!rec->slot.try_reserve_kv_blocks(req_swa_blocks, req_global_blocks)) {
            release_slot_and_wake(/*release_kv=*/false, 0U, 0U);
            eng.counters_.refused_capacity_total.fetch_add(1ULL);
            return WARP_REFUSED_CAPACITY;
        }

        rec->last_active_ns.store(monotonic_ns());

        warp_status_t commit_st = WARP_OK;
        try {
            const std::scoped_lock lock(eng.state_mu_);
            commit_st =
                eng.commit_submitted_item_locked(req, item, rec, req_swa_blocks, req_global_blocks);
        } catch (...) {
            release_slot_and_wake(/*release_kv=*/true, req_swa_blocks, req_global_blocks);
            throw;
        }
        if (commit_st != WARP_OK) {
            release_slot_and_wake(/*release_kv=*/true, req_swa_blocks, req_global_blocks);
        }
        return commit_st;
    }
};

namespace {

[[nodiscard]] OutputSlabPoolConfig make_pipe_b_slab_config(OutputSlabPoolConfig base) noexcept {
    base.class_id_base = 4U;
    return base;
}

} // namespace

WarpEngine::RuntimeSubsystems::RuntimeSubsystems(
    const BudgetSnapshot& base_budget, const GovernorRuntimeBindings& runtime_bindings,
    std::unique_ptr<GreenCtxPartition> green_ctx, std::unique_ptr<PipelineARuntime> pipe_a,
    std::unique_ptr<CudaResidencyTransfer> transfer,
    std::unique_ptr<ModelResidencyManager> residency) noexcept
    : governor(base_budget), bindings(runtime_bindings), green_ctx_partition(std::move(green_ctx)),
      pipe_a_runtime(std::move(pipe_a)), cuda_residency_transfer(std::move(transfer)),
      residency_manager(std::move(residency)) {}

WarpEngine::RuntimeSubsystems::~RuntimeSubsystems() noexcept = default;

WarpEngine::WarpEngine(PrivateTag, EngineCreateParams params)
    : pipe_a_(params.spsc_capacity, params.slab_cfg),
      pipe_b_(params.spsc_capacity, make_pipe_b_slab_config(params.slab_cfg)),
      staging_pool_(std::move(params.staging_pool)),
      rt_(params.base_budget, params.runtime_bindings, std::move(params.green_ctx_partition),
          std::move(params.pipe_a_runtime), std::move(params.cuda_residency_transfer),
          std::move(params.residency_manager)),
      config_(EngineConfig{
          .model_loader = std::move(params.model_loader),
          .footprint_inspector = std::move(params.footprint_inspector),
          .prober_result = params.prober,
          .pipe_b_cublaslt_workspace_bytes = params.pipe_b_cublaslt_workspace_bytes,
          .staging_max_pool_bytes = params.staging_max_pool_bytes,
          .using_cuda_pinned = params.using_cuda_pinned,
          .allow_synthetic_test_loader_fallback = params.allow_synthetic_test_loader_fallback,
      }) {
    if (rt_.pipe_a_runtime != nullptr) {
        rt_.pipe_a_runtime->set_pipe_b_preempt_hooks(
            &pipe_b_stats_.pending, &pipe_b_stats_.pipe_a_preempt_yields, &sync_.pending,
            &sync_.pipe_b_yield_mu, &sync_.pipe_b_yield_cv, &pipe_b_stats_.active_models);
    }
    shared_.vram_scratch_bytes = compute_vram_scratch_bytes(rt_.bindings, config_.prober_result);
    if (rt_.bindings.scratch_arena != nullptr) {
        rt_.bindings.scratch_arena->set_encoder_borrow_reclaim_callback([this](
                                                                            size_t needed_pages) {
            if (needed_pages == 0U) {
                return WARP_OK;
            }
            const size_t reclaimed = rt_.governor.reclaim_unpinned_pages_for_borrow(needed_pages);
            return (reclaimed >= needed_pages) ? WARP_OK : WARP_REFUSED_CAPACITY;
        });
        rt_.bindings.scratch_arena->set_encoder_borrow_release_callback(
            [this](size_t released_pages) {
                (void)rt_.governor.on_encoder_borrow_released(released_pages);
            });
    }
}

std::pair<uint64_t, uint64_t> WarpEngine::estimate_pipe_b_runtime_overhead() const noexcept {
    const uint64_t scratch_bytes = PipelineBRuntimeConfig{}.local_scratch_slab_bytes;
    uint64_t cublas_bytes = config_.pipe_b_cublaslt_workspace_bytes;
    if (cublas_bytes == 0ULL) {
        if (config_.prober_result.sm_count >= kGreenCtxMinSmCount) {
            const TierBudgetOutcome tb_out = compute_tier_budget(TierBudgetInput{
                .vram_total_bytes = config_.prober_result.vram_total_bytes,
                .vram_free_bytes = config_.prober_result.vram_free_bytes,
                .desktop_reserve_bytes = config_.prober_result.desktop_reserve_bytes,
                .sm_count = config_.prober_result.sm_count,
            });
            cublas_bytes =
                tb_out.ok() ? derive_cublaslt_workspace_layout(*tb_out.budget).per_workspace_bytes
                            : (config_.prober_result.cublaslt_workspaces_bytes / 2ULL);
        } else {
            cublas_bytes = kDefaultSmallSmPipeBCublasLtWorkspaceBytes;
        }
    }
    return {scratch_bytes, cublas_bytes};
}

Result<PipelineBRuntime*> WarpEngine::ensure_pipe_b_runtime() {
    if (rt_.pipe_b_runtime != nullptr) {
        return Result<PipelineBRuntime*>::success(rt_.pipe_b_runtime.get());
    }
    if (rt_.pipe_a_runtime == nullptr) {
        return Result<PipelineBRuntime*>::failure(
            "PipelineARuntime unavailable for PipelineBRuntime");
    }
    PipelineBRuntimeConfig cfg{};
    cfg.device_index = config_.prober_result.device_index;
    cfg.reservoir = &rt_.pipe_a_runtime->reservoir();
    cfg.quiescer = &rt_.pipe_a_runtime->quiescer();
    cfg.graphs_budget = &rt_.pipe_a_runtime->graphs_budget();
    cfg.encoder_region_scratch = &rt_.pipe_a_runtime->scratch_arena();
    cfg.green_ctx_partition = rt_.green_ctx_partition.get();
    cfg.cublaslt_workspace_bytes = config_.pipe_b_cublaslt_workspace_bytes;

    auto rt_res = PipelineBRuntime::create(config_.prober_result, cfg);
    if (!rt_res.ok()) {
        return Result<PipelineBRuntime*>::failure(std::move(rt_res.error));
    }
    rt_.pipe_b_runtime = std::move(*rt_res.value);
    const uint64_t pipe_b_cublas = rt_.pipe_b_runtime->cublaslt_allocated_workspace_bytes();
    const uint64_t pipe_b_scratch = rt_.pipe_b_runtime->local_act_scratch().slab_bytes();
    pipe_b_stats_.cublaslt_allocated_bytes.store(pipe_b_cublas);
    pipe_b_stats_.local_scratch_bytes.store(pipe_b_scratch);

    // Account for Pipeline B's fixed runtime footprint (64 MiB local ScratchArena inside the
    // reservoir + any cuBLASLt workspace beyond Pipeline A's upfront reservation) in MemoryGovernor
    // unless handle_model_load() already reserved it prior to planning.
    if (!pipe_b_stats_.budget_accounted.exchange(true)) {
        BudgetSnapshot updated_budget = rt_.governor.base_budget();
        apply_pipe_b_runtime_budget(updated_budget, pipe_b_scratch, pipe_b_cublas);
        rt_.governor.set_base_budget(updated_budget);
    }
    ModelLifecycleOps{*this}.reconcile_and_sync_accounting();

    return Result<PipelineBRuntime*>::success(rt_.pipe_b_runtime.get());
}

void WarpEngine::process_safe_point_requests_from_worker_a() noexcept {
    if (!sync_.pending.load()) {
        return;
    }
    while (true) {
        std::shared_ptr<SafePointTask> task;
        {
            const NoexceptMutexLock lk(sync_.mu);
            if (sync_.queue.empty()) {
                sync_.pending.store(false);
                return;
            }
            task = std::move(sync_.queue.front());
            sync_.queue.pop_front();
        }
        try {
            if (task->fn) {
                task->fn();
            }
        } catch (...) {
            record_last_error("exception while executing safe-point arena operation");
        }
        try {
            task->done.set_value();
        } catch (...) {
            record_last_error("failed to signal safe-point completion");
        }
    }
}

WarpEngine::~WarpEngine() noexcept {
    shutdown();
    if (rt_.bindings.scratch_arena != nullptr) {
        rt_.bindings.scratch_arena->set_encoder_borrow_reclaim_callback({});
        rt_.bindings.scratch_arena->set_encoder_borrow_release_callback({});
    }
}

warp_status_t WarpEngine::create(const warp_engine_options_t* opts,
                                 std::unique_ptr<WarpEngine>& out) {
    warp_prober_result_t prober{};
    if (opts != nullptr && opts->preprobed_result != nullptr) {
        prober = *opts->preprobed_result;
    } else {
        warp_prober_options_t probe_opts{};
        probe_opts.struct_size = sizeof(warp_prober_options_t);
        probe_opts.device_index = (opts != nullptr) ? opts->device_index : 0;
        probe_opts.desktop_reserve_bytes = (opts != nullptr) ? opts->desktop_reserve_bytes : 0ULL;
        probe_opts.flags = WARP_PROBER_FLAG_NONE;
        probe_opts.reserved = 0U;
        prober.struct_size = sizeof(warp_prober_result_t);
        if (const warp_status_t st = warp_prober_run(&probe_opts, &prober); st != WARP_OK) {
            return st;
        }
    }

    if (cudaSetDevice(prober.device_index) != cudaSuccess) {
        return WARP_ERR_CUDA;
    }

    // Immortal CUDA 13.1 Green Contexts spatial partition (>= 64 SMs, opt-in via flag).
    std::unique_ptr<GreenCtxPartition> green_ctx_partition;
    if (const bool enable_green_ctx =
            (opts != nullptr && (opts->flags & WARP_ENGINE_FLAG_ENABLE_GREEN_CTX) != 0U);
        enable_green_ctx && prober.sm_count >= kGreenCtxMinSmCount) {
        auto ops_res = make_cuda_green_ctx_driver_ops(prober.device_index);
        if (!ops_res.ok()) {
            record_last_error(ops_res.error.c_str());
            return ops_res.status;
        }
        auto part_res = GreenCtxPartition::create(
            *ops_res.value, GreenCtxPartitionConfig{.device_index = prober.device_index});
        if (!part_res.ok()) {
            record_last_error(part_res.error.c_str());
            return part_res.status;
        }
        green_ctx_partition = std::move(*part_res.value);
    }

    // Initialize Pipeline A CUDA runtime, residency DMA transfer bridge, and live VRAM budget.
    auto runtime_res =
        PipelineARuntime::create(prober, prober.device_index, green_ctx_partition.get());
    if (!runtime_res.ok()) {
        record_last_error(runtime_res.error.c_str());
        return WARP_ERR_CUDA;
    }
    PipelineARuntime* const raw_runtime = runtime_res.value->get();

    auto transfer_res = CudaResidencyTransfer::create(*raw_runtime);
    if (!transfer_res.ok()) {
        record_last_error(transfer_res.error.c_str());
        return WARP_ERR_CUDA;
    }
    auto residency_mgr = std::make_unique<ModelResidencyManager>((*transfer_res.value)->make_ops());

    // Clamp governor arena budget to the actual live VMM reservoir capacity on this GPU.
    BudgetSnapshot base_budget =
        BudgetSnapshot::from_prober(prober, raw_runtime->cublaslt_allocated_workspace_bytes());
    if (raw_runtime->live_vram_arena_budget_bytes() < base_budget.vram_budget_for_arenas_bytes) {
        base_budget.vram_budget_for_arenas_bytes = raw_runtime->live_vram_arena_budget_bytes();
        base_budget.vram_usable_bytes = base_budget.vram_budget_for_arenas_bytes +
                                        base_budget.vram_reserved_runtime_overhead_bytes;
    }

    GovernorRuntimeBindings bindings{
        .reservoir = &raw_runtime->reservoir(),
        .quiescer = &raw_runtime->quiescer(),
        .graphs_budget = &raw_runtime->graphs_budget(),
        .scratch_arena = &raw_runtime->scratch_arena(),
        .pinned_host_memory = &PinnedHostMemory::global(prober.max_pinned_ram_budget_bytes),
        .cublaslt_allocated_bytes = raw_runtime->cublaslt_allocated_workspace_bytes(),
        .cublaslt_reserved_bytes = raw_runtime->cublaslt_reserved_workspace_bytes(),
    };

    return EngineWorker::create_impl(
        EngineFactoryConfig{
            .opts = opts,
            .prober = prober,
            .base_budget = base_budget,
            .runtime_bindings = bindings,
            .backing =
                std::make_unique<CudaPinnedStagingBacking>(prober.max_pinned_ram_budget_bytes),
            .green_ctx_partition = std::move(green_ctx_partition),
            .pipe_a_runtime = std::move(*runtime_res.value),
            .cuda_residency_transfer = std::move(*transfer_res.value),
            .residency_manager = std::move(residency_mgr),
            .loader = {},
            .footprint_inspector = {},
            .slab_override = std::nullopt,
            .pipe_b_cublaslt_workspace_bytes = 0ULL,
            .using_cuda_pinned = true,
            .allow_synthetic_test_loader_fallback = false,
        },
        out);
}

warp_status_t WarpEngine::create_for_test(const warp_engine_options_t* opts, EngineTestHooks hooks,
                                          std::unique_ptr<WarpEngine>& out) {
    warp_prober_result_t prober = hooks.prober_result;
    if (opts != nullptr && opts->preprobed_result != nullptr) {
        prober = *opts->preprobed_result;
    }
    if (prober.struct_size == 0U) {
        prober.struct_size = sizeof(warp_prober_result_t);
    }
    if (prober.max_pinned_ram_budget_bytes == 0ULL) {
        prober.max_pinned_ram_budget_bytes = 256ULL * kMiB;
    }

    BudgetSnapshot base_budget{};
    if (hooks.base_budget_override.has_value()) {
        base_budget = *hooks.base_budget_override;
    } else if (prober.vram_total_bytes > 0ULL || prober.vram_usable_bytes > 0ULL ||
               prober.vram_budget_for_arenas_bytes > 0ULL) {
        base_budget = BudgetSnapshot::from_prober(prober);
    } else {
        base_budget = make_unbounded_test_budget();
    }

    std::unique_ptr<StagingBacking> backing = std::move(hooks.staging_backing);
    if (backing == nullptr) {
        backing = std::make_unique<HostStagingBacking>(prober.max_pinned_ram_budget_bytes);
    }

    const auto has_custom_loader = static_cast<bool>(hooks.model_loader);
    ModelLoaderFn loader = std::move(hooks.model_loader);
    if (!loader) {
        loader = [](const warp_model_config_t&, const scheduler::SchedulerConfig&,
                    const warp_prober_result_t&) {
            return ModelLoadOutcome::failure(WARP_ERR_UNSUPPORTED, "no test loader");
        };
    }

    auto residency_mgr = std::make_unique<ModelResidencyManager>(hooks.residency_ops);

    GovernorRuntimeBindings bindings{
        .reservoir = hooks.reservoir,
        .quiescer = hooks.quiescer,
        .graphs_budget = hooks.graphs_budget,
        .scratch_arena = hooks.scratch_arena,
        .pinned_host_memory = nullptr,
        .cublaslt_allocated_bytes = base_budget.cublaslt_allocated_bytes,
        .cublaslt_reserved_bytes = base_budget.cublaslt_reserved_bytes,
    };

    return EngineWorker::create_impl(
        EngineFactoryConfig{
            .opts = opts,
            .prober = prober,
            .base_budget = base_budget,
            .runtime_bindings = bindings,
            .backing = std::move(backing),
            .green_ctx_partition = nullptr,
            .pipe_a_runtime = nullptr,
            .cuda_residency_transfer = nullptr,
            .residency_manager = std::move(residency_mgr),
            .loader = std::move(loader),
            .footprint_inspector = std::move(hooks.footprint_inspector),
            .slab_override =
                hooks.override_slab_config ? std::optional(hooks.slab_config) : std::nullopt,
            .pipe_b_cublaslt_workspace_bytes = hooks.pipe_b_cublaslt_workspace_bytes,
            .using_cuda_pinned = false,
            .allow_synthetic_test_loader_fallback = has_custom_loader,
        },
        out);
}

void WarpEngine::shutdown() noexcept {
    bool already_shutting_down = false;
    {
        const std::scoped_lock lock(state_mu_);
        already_shutting_down = std::exchange(shared_.shutting_down, true);
    }
    // Shut down and join Pipeline B worker FIRST while Pipeline A worker is still alive to
    // service any final safe-point EncoderRegion release callbacks, then stop Pipeline A worker.
    if (!already_shutting_down) {
        pipe_b_.control_channel.request_shutdown();
        pipe_b_.eventfd.force_wake();
    }
    if (workers_.b.joinable()) {
        workers_.b.join();
    }
    if (!already_shutting_down) {
        pipe_a_.control_channel.request_shutdown();
        pipe_a_.eventfd.force_wake();
        sync_.cv.notify_all();
    }
    if (workers_.a.joinable()) {
        workers_.a.join();
    }
}

std::shared_ptr<WarpEngine::ModelAdmissionRecord>
WarpEngine::lookup_admission_record(std::string_view model_id) const {
    const std::shared_lock lock(admission_dir_mu_);
    for (const auto& rec : admission_dir_) {
        if (rec->model_id == model_id) {
            return rec;
        }
    }
    return nullptr;
}

void WarpEngine::sync_governor_live_stats() {
    std::vector<std::shared_ptr<ModelAdmissionRecord>> dir_copy;
    {
        const std::shared_lock lock(admission_dir_mu_);
        dir_copy = admission_dir_;
    }
    for (const auto& rec : dir_copy) {
        (void)rt_.governor.set_model_in_flight(rec->model_id, rec->slot.in_flight());
        if (const uint64_t ts = rec->last_active_ns.load(); ts > 0ULL) {
            (void)rt_.governor.touch_last_active(rec->model_id, ts);
        }
    }
}

warp_status_t WarpEngine::model_load_dry_run(const warp_model_config_t& cfg,
                                             warp_model_load_result_t* out_result) {
    // Pure-CPU side-effect-free fast path: ZERO CUDA calls and bypasses the GPU worker completely.
    sync_governor_live_stats();

    ModelFootprintSpec spec{};
    if (const std::optional<RegisteredModelRecord> existing = rt_.governor.find_model(cfg.model_id);
        existing.has_value()) {
        spec = existing->spec;
    } else {
        if (cfg.model_path == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }
        Result<ModelFootprintSpec> spec_res =
            config_.footprint_inspector
                ? config_.footprint_inspector(cfg)
                : ModelFootprintSpec::from_path(std::filesystem::path(cfg.model_path));
        if (!spec_res.ok()) {
            return classify_inspect_error(spec_res.error);
        }
        spec = *spec_res.value;
    }

    std::optional<BudgetSnapshot> adj_budget;
    if (spec.pipeline_kind == WARP_PIPELINE_B && rt_.pipe_a_runtime != nullptr &&
        !pipe_b_stats_.budget_accounted.load()) {
        adj_budget = rt_.governor.base_budget();
        const auto [est_scratch, est_cublas] = estimate_pipe_b_runtime_overhead();
        apply_pipe_b_runtime_budget(*adj_budget, est_scratch, est_cublas);
    }
    const LoadPlanOutcome plan =
        rt_.governor.plan_load_or_reconfig(spec, cfg, adj_budget ? &*adj_budget : nullptr);
    if (out_result != nullptr) {
        *out_result = make_load_result_from_plan(plan);
    }
    return plan.status;
}

warp_status_t WarpEngine::model_load(const warp_model_config_t& cfg,
                                     warp_model_load_result_t* out_result) {
    if ((cfg.flags & WARP_MODEL_FLAG_DRY_RUN) != 0U) {
        return model_load_dry_run(cfg, out_result);
    }

    auto payload = std::make_shared<ModelLoadPayload>();
    payload->model_id = cfg.model_id;
    payload->has_model_path = (cfg.model_path != nullptr);
    if (cfg.model_path != nullptr) {
        payload->model_path = cfg.model_path;
    }
    payload->flags = cfg.flags;
    payload->max_batch = cfg.max_batch;
    payload->max_context_tokens = cfg.max_context_tokens;
    payload->max_chunk_tokens = cfg.max_chunk_tokens;
    payload->eval_lm_head_micro_batch = cfg.eval_lm_head_micro_batch;
    payload->target_residency = cfg.target_residency;
    payload->kv_codec = cfg.kv_codec;
    payload->speculative = cfg.speculative;
    payload->priority = cfg.priority;
    payload->moe_vram_budget_bytes = cfg.moe_vram_budget_bytes;
    payload->vision_mode = cfg.vision_mode;
    payload->audio_mode = cfg.audio_mode;
    payload->ple_placement = cfg.ple_placement;
    payload->result.struct_size = sizeof(warp_model_load_result_t);

    auto promise = std::make_shared<std::promise<warp_status_t>>();
    std::future<warp_status_t> future = promise->get_future();

    ControlCommand cmd{};
    cmd.kind = ControlCommandKind::ModelLoad;
    cmd.model_id = payload->model_id;
    cmd.model_path = payload->model_path;
    cmd.payload = payload;
    cmd.completion = std::move(promise);

    const std::shared_ptr<ModelAdmissionRecord> existing = lookup_admission_record(cfg.model_id);
    const bool route_to_pipe_b = (existing != nullptr && existing->kind == ModelKind::Embed);
    {
        const std::scoped_lock lock(state_mu_);
        if (shared_.shutting_down) {
            return WARP_ERR_CANCELLED;
        }
        if (route_to_pipe_b) {
            pipe_b_.control_channel.push_control(std::move(cmd));
        } else {
            pipe_a_.control_channel.push_control(std::move(cmd));
        }
    }

    const warp_status_t st = future.get();
    if (out_result != nullptr) {
        *out_result = payload->result;
    }
    return st;
}

warp_status_t WarpEngine::model_set_residency(std::string_view model_id,
                                              warp_residency_t target_residency) {
    auto promise = std::make_shared<std::promise<warp_status_t>>();
    std::future<warp_status_t> future = promise->get_future();

    ControlCommand cmd{};
    cmd.kind = ControlCommandKind::SetResidency;
    cmd.model_id = std::string(model_id);
    cmd.target_residency = target_residency;
    cmd.completion = std::move(promise);

    const std::shared_ptr<ModelAdmissionRecord> existing = lookup_admission_record(model_id);
    const bool route_to_pipe_b = (existing != nullptr && existing->kind == ModelKind::Embed);
    {
        const std::scoped_lock lock(state_mu_);
        if (shared_.shutting_down) {
            return WARP_ERR_CANCELLED;
        }
        if (route_to_pipe_b) {
            pipe_b_.control_channel.push_control(std::move(cmd));
        } else {
            pipe_a_.control_channel.push_control(std::move(cmd));
        }
    }

    return future.get();
}

warp_status_t WarpEngine::models_query(warp_model_info_t* out_models, uint32_t capacity,
                                       uint32_t& out_count) const {
    const std::scoped_lock lock(state_mu_);
    const auto total = static_cast<uint32_t>(shared_.model_snapshots.size());
    if (total == 0U || capacity == 0U) {
        out_count = total;
        return WARP_OK;
    }

    const uint32_t to_write = std::min(capacity, total);
    for (uint32_t i = 0U; i < to_write; ++i) {
        populate_model_info_from_snapshot(shared_.model_snapshots[i], out_models[i]);
    }

    out_count = to_write;
    return WARP_OK;
}

warp_status_t WarpEngine::staging_acquire(uint64_t size_bytes, warp_staging_lease_t& out_lease) {
    return staging_pool_->acquire(size_bytes, out_lease);
}

warp_status_t WarpEngine::staging_release(uint64_t lease_handle) {
    return staging_pool_->release_from_host(lease_handle);
}

WarpEngine::SubmitItem WarpEngine::build_submit_item(const warp_request_t& req,
                                                     bool staged_zero_copy) {
    SubmitItem item{};
    item.task_kind = static_cast<warp_task_kind_t>(req.task_kind);
    item.priority = static_cast<warp_priority_t>(req.priority);
    item.request_id = req.request_id;
    item.model_id = req.model_id;
    item.staging_lease_handle = req.staging_lease_handle;
    item.is_multimodal = (req.flags & WARP_REQ_FLAG_MULTIMODAL_PAYLOAD) != 0U;
    item.needs_top_logprobs = (req.top_logprobs > 0U);
    if (item.task_kind == WARP_TASK_GENERATE) {
        // Multimodal requests release their staging lease right after encode_request_media(),
        // so always copy the small prompt token vector instead of pinning a view into the lease.
        populate_generation_request(req, item.gen, staged_zero_copy && !item.is_multimodal);
    } else if (item.task_kind == WARP_TASK_SCORE_FORCED) {
        item.score.request_id = req.request_id;
        item.score.token_ids.assign(req.prompt_tokens, req.prompt_tokens + req.prompt_token_count);
        item.score.use_prefix_cache = (req.flags & WARP_REQ_FLAG_USE_PREFIX_CACHE) != 0U;
        item.score.capture_full_logits = false;
    }
    return item;
}

namespace {

[[nodiscard]] warp_status_t
validate_submit_multimodal(const warp_request_t& req, const detail::ModelAdmissionRecord& rec,
                           const std::optional<StagingLeaseView>& lease_view, uint32_t max_ctx,
                           uint32_t max_chunk, warp_task_kind_t task_kind,
                           std::vector<scheduler::MediaSpanDesc>& spans_out) {
    const bool supports_vision = rec.media.supports_vision.load();
    const bool supports_audio = rec.media.supports_audio.load();
    if (!supports_vision && !supports_audio) {
        return WARP_ERR_UNSUPPORTED;
    }
    if (!lease_view.has_value()) {
        return WARP_ERR_INVALID_ARG;
    }
    const uint32_t effective_chunk =
        (task_kind == WARP_TASK_SCORE_FORCED && req.score_chunk_size > 0U) ? req.score_chunk_size
                                                                           : max_chunk;
    const MultimodalValidationLimits limits{
        .max_context_tokens = max_ctx,
        .max_chunk_tokens = effective_chunk,
        .hidden_size = rec.hidden_size.load(),
        .vision_side_multiple = rec.media.vision_side_multiple.load(),
        .vision_max_tokens_per_image = rec.media.vision_max_tokens_per_image.load(),
        .vision_media_embed_va_bytes = rec.media.vision_media_embed_va_bytes.load(),
        .supports_vision = supports_vision,
        .supports_audio = supports_audio,
        .vision_is_causal = rec.media.vision_is_causal.load(),
    };
    return validate_multimodal_payload(req, *lease_view, limits, spans_out);
}

[[nodiscard]] warp_status_t
validate_score_forced_submit(const warp_request_t& req, const detail::ModelAdmissionRecord& rec,
                             uint32_t max_chunk, bool is_multimodal,
                             scheduler::ForcedScoreRequest& score) noexcept {
    const uint32_t eval_mb = rec.eval_lm_head_micro_batch.load();
    const uint32_t max_logits = rec.max_logits_rows.load();
    const uint32_t chunk_sz = (req.score_chunk_size > 0U) ? req.score_chunk_size : max_chunk;
    const uint32_t micro_b =
        (req.score_lm_head_micro_batch > 0U) ? req.score_lm_head_micro_batch : eval_mb;
    if (chunk_sz > max_chunk || micro_b == 0U || micro_b > max_logits ||
        (is_multimodal && chunk_sz == 1U)) {
        return WARP_ERR_INVALID_ARG;
    }
    score.chunk_size = static_cast<int>(chunk_sz);
    score.lm_head_micro_batch = static_cast<int>(micro_b);
    return WARP_OK;
}

[[nodiscard]] std::shared_ptr<std::atomic<uint64_t>>
attach_multimodal_release_callback(StagingLeasePool& pool, bool is_multimodal, uint64_t lease,
                                   warp_task_kind_t task_kind, scheduler::GenerationRequest& gen,
                                   scheduler::ForcedScoreRequest& score) {
    if (!is_multimodal || lease == kInvalidHandle) {
        return nullptr;
    }
    auto holder = std::make_shared<std::atomic<uint64_t>>(lease);
    auto release_cb = [raw_pool = &pool, holder]() noexcept {
        if (const uint64_t h = holder->exchange(kInvalidHandle); h != kInvalidHandle) {
            (void)raw_pool->release_from_engine(h);
        }
    };
    if (task_kind == WARP_TASK_GENERATE) {
        gen.on_media_consumed = std::move(release_cb);
    } else if (task_kind == WARP_TASK_SCORE_FORCED) {
        score.on_media_consumed = std::move(release_cb);
    }
    return holder;
}

void rollback_commit_resources(StagingLeasePool& pool, uint64_t lease,
                               const std::shared_ptr<std::atomic<uint64_t>>& multimodal_holder,
                               std::unordered_map<uint64_t, detail::RequestTrackEntry>& known,
                               uint64_t req_id) noexcept {
    if (multimodal_holder != nullptr) {
        multimodal_holder->store(kInvalidHandle);
    }
    if (lease != kInvalidHandle) {
        (void)pool.revert_submitted(lease);
    }
    known.erase(req_id);
}

void populate_scheduler_metrics(warp_engine_metrics_t& out, const scheduler::EngineMetrics& snap,
                                uint64_t pipe_b_vram_weights_bytes, uint64_t vram_moe_bytes,
                                const GreenCtxPartition* green_ctx) noexcept {
    // Core scheduler, KV, and weight footprint metrics from Pipeline A + Pipeline B weights.
    out.decode_steps = snap.decode_steps;
    out.graph_launches = snap.graph_launches;
    out.eager_decode_launches = snap.eager_decode_launches;
    out.captured_graph_count = snap.captured_graph_count;
    out.prefix_cache_hits = snap.prefix_cache_hits;
    out.prefix_cache_hit_tokens = snap.prefix_cache_hit_tokens;
    out.prefix_cache_misses = snap.prefix_cache_misses;
    out.kv_swa_live_blocks = snap.kv_swa_live_blocks;
    out.kv_global_live_blocks = snap.kv_global_live_blocks;
    out.vram_weights_bytes = snap.vram_weights_bytes + pipe_b_vram_weights_bytes;
    out.vram_kv_bytes = snap.vram_kv_bytes;
    out.vram_moe_bytes = vram_moe_bytes;

    // Grammar, speculative decoding, MoE, and Green Contexts telemetry.
    out.llg_validate_count = snap.llg.validate_count;
    out.llg_validate_p50_ns = snap.llg.validate_p50_ns;
    out.llg_mask_count = snap.llg.mask_count;
    out.llg_reject_count = snap.llg.reject_count;
    out.llg_ff_tokens_total = snap.llg.ff_tokens_total;
    out.spec_draft_tokens_total = snap.spec.draft_tokens_total;
    out.spec_accepted_tokens_total = snap.spec.accepted_tokens_total;
    out.spec_verify_steps_total = snap.spec.verify_steps_total;
    out.spec_suffix_hits_total = snap.spec.suffix_hits_total;
    out.spec_drafter_time_us = snap.spec.drafter_time_us;
    out.moe_gpu_time_us = snap.moe.gpu_time_us;
    out.moe_cpu_time_us = snap.moe.cpu_time_us;
    out.moe_cold_experts_total = snap.moe.cold_experts_total;
    out.gdn_snapshots_evacuated_total = snap.gdn_cache.evacuations;
    out.gdn_snapshots_restored_total = snap.gdn_cache.restores;
    out.gdn_snapshots_live = snap.gdn_cache.live_snapshots;
    out.gdn_snapshots_evicted_total = snap.gdn_cache.evictions;
    out.gdn_snapshots_pinned_bytes = snap.gdn_cache.pinned_bytes;
    out.green_ctx_active = (green_ctx != nullptr) ? 1ULL : 0ULL;
    out.green_ctx_p0_sms = (green_ctx != nullptr) ? green_ctx->p0_sms() : 0ULL;
    out.green_ctx_backfill_sms = (green_ctx != nullptr) ? green_ctx->backfill_sms() : 0ULL;
}

struct RuntimeScratchMetrics {
    uint64_t pipe_a_scratch_bytes = 0ULL;
    uint64_t pipe_b_scratch_bytes = 0ULL;
    uint64_t pipe_b_cublas_bytes = 0ULL;
};

void populate_memory_metrics(warp_engine_metrics_t& out, const GovernorRuntimeBindings& bindings,
                             const StagingLeasePool& staging_pool,
                             const ModelResidencyManager* residency_mgr,
                             const VramAccountingSnapshot& acct,
                             const RuntimeScratchMetrics& scratch) noexcept {
    // Host pinned/mlocked/parked accounting: live CUDA tracker in production, fallback in host tests.
    if (bindings.pinned_host_memory != nullptr) {
        const PinnedHostMemory& pinned = *bindings.pinned_host_memory;
        out.pinned_ram_current_bytes = pinned.active_pinned_bytes();
        out.pinned_ram_peak_bytes = pinned.peak_pinned_bytes();
        out.host_mlocked_current_bytes = pinned.active_mlocked_bytes();
        out.host_mlocked_peak_bytes = pinned.peak_mlocked_bytes();
        out.host_parked_current_bytes = pinned.active_parked_bytes();
        out.host_parked_peak_bytes = pinned.peak_parked_bytes();
        out.vram_mmu_overhead_bytes = pinned.active_mmu_vram_overhead_bytes();
        out.pinned_driver_ram_overhead_bytes = pinned.active_driver_ram_overhead_bytes();
    } else {
        out.pinned_ram_current_bytes = staging_pool.used_bytes();
        out.pinned_ram_peak_bytes = staging_pool.peak_used_bytes();
        const ResidencySummary res_sum =
            (residency_mgr != nullptr) ? residency_mgr->summary() : ResidencySummary{};
        out.host_mlocked_current_bytes = res_sum.active_host_mlocked_bytes;
        out.host_mlocked_peak_bytes = res_sum.peak_host_mlocked_bytes;
        out.host_parked_current_bytes = res_sum.active_host_parked_bytes;
        out.host_parked_peak_bytes = res_sum.peak_host_parked_bytes;
        out.vram_mmu_overhead_bytes = acct.vram_mmu_overhead_bytes;
        out.pinned_driver_ram_overhead_bytes = acct.host.pinned_driver_ram_overhead_bytes;
    }

    // VRAM runtime overhead (scratch arenas, CUDA graphs budget, cuBLASLt workspaces, VMM reservoir).
    out.vram_scratch_bytes = scratch.pipe_a_scratch_bytes + scratch.pipe_b_scratch_bytes;
    out.vram_cuda_graphs_reserved_bytes = (bindings.graphs_budget != nullptr)
                                              ? bindings.graphs_budget->reserved_bytes()
                                              : acct.vram_graphs_reserved_bytes;
    out.vram_cublaslt_workspace_bytes =
        bindings.cublaslt_allocated_bytes + scratch.pipe_b_cublas_bytes;
    out.vram_cublaslt_reserved_bytes =
        std::max(bindings.cublaslt_reserved_bytes, out.vram_cublaslt_workspace_bytes);
    if (bindings.reservoir != nullptr) {
        out.vram_reservoir_used_bytes =
            static_cast<uint64_t>(bindings.reservoir->in_use_pages()) * kVmmPageBytes;
        out.vram_reservoir_free_bytes =
            static_cast<uint64_t>(bindings.reservoir->free_pool_pages()) * kVmmPageBytes;
    }
}

} // namespace

warp_status_t WarpEngine::validate_submit_against_admission(
    const warp_request_t& req, const ModelAdmissionRecord& rec,
    const std::optional<StagingLeaseView>& lease_view, SubmitItem& item) {
    const uint32_t max_ctx = rec.max_context_tokens.load();
    const int32_t vocab_size = rec.vocab_size.load();

    if (item.task_kind == WARP_TASK_EMBED) {
        if (rec.kind != ModelKind::Embed) {
            return WARP_ERR_UNSUPPORTED;
        }
        if (!lease_view.has_value()) {
            return WARP_ERR_INVALID_ARG;
        }
        return validate_embed_payload(req, *lease_view, rec, item.embed, item.embed_media_spans);
    }
    if (item.task_kind == WARP_TASK_CLASSIFY) {
        if (rec.kind != ModelKind::Classify) {
            return WARP_ERR_UNSUPPORTED;
        }
        if (!lease_view.has_value()) {
            return WARP_ERR_INVALID_ARG;
        }
        return validate_classify_payload(req, *lease_view, max_ctx, vocab_size, item.classify);
    }

    if (rec.kind != ModelKind::Generate) {
        return WARP_ERR_UNSUPPORTED;
    }
    if (!validate_prompt_tokens(std::span<const int32_t>(req.prompt_tokens, req.prompt_token_count),
                                max_ctx, vocab_size)) {
        return WARP_ERR_INVALID_ARG;
    }

    const uint32_t max_chunk = rec.max_chunk_tokens.load();
    if (item.is_multimodal) {
        auto& spans_out =
            (item.task_kind == WARP_TASK_GENERATE) ? item.gen.media_spans : item.score.media_spans;
        if (const warp_status_t vst = validate_submit_multimodal(
                req, rec, lease_view, max_ctx, max_chunk, item.task_kind, spans_out);
            vst != WARP_OK) {
            return vst;
        }
    }

    if (item.task_kind == WARP_TASK_GENERATE) {
        if (req.logit_bias_count > 0U &&
            !validate_logit_biases(
                std::span<const warp_logit_bias_t>(req.logit_biases, req.logit_bias_count),
                vocab_size)) {
            return WARP_ERR_INVALID_ARG;
        }
        return WARP_OK;
    }

    return validate_score_forced_submit(req, rec, max_chunk, item.is_multimodal, item.score);
}

warp_status_t
WarpEngine::reactivate_model_if_parked(const std::shared_ptr<ModelAdmissionRecord>& rec) {
    using enum ModelLifecycleState;
    std::shared_future<warp_status_t> wait_future;
    bool i_am_leader = false;
    std::shared_ptr<std::promise<warp_status_t>> leader_promise;

    {
        const std::scoped_lock lock(rec->reactivate_mu);
        if (rec->reactivation_in_progress) {
            wait_future = rec->active_reactivation;
        } else if (rec->slot.try_transition_state(RamParked, Reactivating)) {
            try {
                leader_promise = std::make_shared<std::promise<warp_status_t>>();
                wait_future = leader_promise->get_future().share();
            } catch (...) {
                (void)rec->slot.try_transition_state(Reactivating, RamParked);
                throw;
            }
            i_am_leader = true;
            rec->active_reactivation = wait_future;
            rec->reactivation_in_progress = true;
        } else {
            return WARP_OK;
        }
    }

    if (i_am_leader) {
        bool enqueued = false;
        try {
            ControlCommand cmd{};
            cmd.kind = ControlCommandKind::SetResidency;
            cmd.model_id = rec->model_id;
            cmd.target_residency = WARP_RESIDENCY_VRAM_ACTIVE;
            cmd.payload = rec;
            cmd.completion = leader_promise;

            const std::scoped_lock lock(state_mu_);
            if (!shared_.shutting_down) {
                if (rec->kind == ModelKind::Embed) {
                    pipe_b_.control_channel.push_control(std::move(cmd));
                } else {
                    pipe_a_.control_channel.push_control(std::move(cmd));
                }
                enqueued = true;
            }
        } catch (...) {
            (void)rec->slot.try_transition_state(Reactivating, RamParked);
            clear_reactivation_state(rec);
            leader_promise->set_value(WARP_ERR_OUT_OF_MEMORY);
            throw;
        }
        if (!enqueued) {
            (void)rec->slot.try_transition_state(Reactivating, RamParked);
            clear_reactivation_state(rec);
            leader_promise->set_value(WARP_ERR_CANCELLED);
            return WARP_ERR_CANCELLED;
        }
    }

    return wait_future.get();
}

warp_status_t
WarpEngine::commit_submitted_item_locked(const warp_request_t& req, SubmitItem& item,
                                         const std::shared_ptr<ModelAdmissionRecord>& rec,
                                         uint32_t swa_blocks, uint32_t global_blocks) {
    if (shared_.shutting_down) {
        return WARP_ERR_CANCELLED;
    }
    if (shared_.known_requests.contains(req.request_id)) {
        return WARP_ERR_INVALID_ARG;
    }

    const uint64_t lease = req.staging_lease_handle;
    shared_.known_requests.try_emplace(req.request_id, RequestTrackEntry{
                                                           .admission = rec,
                                                           .reserved_swa_blocks = swa_blocks,
                                                           .reserved_global_blocks = global_blocks,
                                                       });

    if (lease != kInvalidHandle) {
        if (const warp_status_t st = staging_pool_->mark_submitted(lease); st != WARP_OK) {
            shared_.known_requests.erase(req.request_id);
            return st;
        }
    }
    const std::shared_ptr<std::atomic<uint64_t>> multimodal_holder =
        attach_multimodal_release_callback(*staging_pool_, item.is_multimodal, lease,
                                           item.task_kind, item.gen, item.score);
    item.shared_lease = multimodal_holder;
    if (item.task_kind == WARP_TASK_GENERATE) {
        item.gen.grammar_matcher = static_cast<LlgMatcher*>(req.grammar_matcher);
    }

    const bool is_pipe_b_embed = (item.task_kind == WARP_TASK_EMBED);
    const bool count_pending_now = is_pipe_b_embed && item.embed_media_spans.empty();
    if (count_pending_now) {
        pipe_b_stats_.pending.fetch_add(1U);
        item.counted_in_pipe_b_pending = true;
    }

    auto rollback_commit = [this, lease, multimodal_holder, req_id = req.request_id,
                            count_pending_now] {
        if (count_pending_now && pipe_b_stats_.pending.fetch_sub(1U) == 1U) {
            notify_pipe_b_yield_waiters();
        }
        rollback_commit_resources(*staging_pool_, lease, multimodal_holder, shared_.known_requests,
                                  req_id);
    };

    bool pushed = false;
    try {
        pushed = is_pipe_b_embed ? pipe_b_.control_channel.push_submit(std::move(item))
                                 : pipe_a_.control_channel.push_submit(std::move(item));
    } catch (...) {
        rollback_commit();
        throw;
    }
    if (!pushed) {
        rollback_commit();
        return WARP_ERR_CANCELLED;
    }
    return WARP_OK;
}

warp_status_t WarpEngine::submit(const warp_request_t& req) {
    // Validate staging lease handle read-only before allocating or transferring ownership.
    std::optional<StagingLeaseView> lease_view;
    if (req.staging_lease_handle != kInvalidHandle) {
        lease_view = staging_pool_->lookup_leased(req.staging_lease_handle);
        if (!lease_view.has_value()) {
            return WARP_ERR_INVALID_HANDLE;
        }
    }

    const bool staged_zero_copy = (req.task_kind != static_cast<uint32_t>(WARP_TASK_CLASSIFY)) &&
                                  (req.task_kind != static_cast<uint32_t>(WARP_TASK_EMBED)) &&
                                  lease_view.has_value() &&
                                  prompt_is_inside_staging_lease(req, *lease_view);

    // Build SubmitItem before touching ownership state so std::bad_alloc leaves caller intact.
    SubmitItem item = build_submit_item(req, staged_zero_copy);

    const std::shared_ptr<ModelAdmissionRecord> rec = lookup_admission_record(req.model_id);
    if (rec == nullptr) {
        return WARP_ERR_NOT_FOUND;
    }

    // Validate request geometry and payload BEFORE attempting auto-reactivation or slot claim so
    // malformed requests never trigger spurious unpark or consume caller ownership.
    if (const warp_status_t val_st = validate_submit_against_admission(req, *rec, lease_view, item);
        val_st != WARP_OK) {
        return val_st;
    }

    for (uint32_t attempt = 0U; attempt < kMaxAutoReactivationRetries; ++attempt) {
        // Lock-free ModelAdmissionSlot CAS fast-path (Gate B2 winner: zero mutexes on capacity
        // refusal and atomic drain-gate closure before in_flight++).
        const ModelAdmissionSlot::TryAdmitResult admit = rec->slot.try_admit();
        if (admit.needs_reactivation) {
            if (const warp_status_t react_st = reactivate_model_if_parked(rec);
                react_st != WARP_OK) {
                return map_reactivation_failure(react_st, counters_.refused_capacity_total);
            }
            continue;
        }
        if (admit.status != WARP_OK) {
            if (admit.status == WARP_REFUSED_CAPACITY) {
                counters_.refused_capacity_total.fetch_add(1ULL);
            }
            return admit.status;
        }
        return EngineWorker::try_commit_admitted_submit(*this, req, item, rec, lease_view);
    }

    return WARP_ERR_BUSY;
}

warp_status_t WarpEngine::drain_events(warp_pipeline_t pipeline, warp_event_t* out_events,
                                       uint32_t capacity, uint32_t& out_count) {
    out_count = 0U;
    if (capacity == 0U) {
        return WARP_OK;
    }

    PipelineChannels& pipe = (pipeline == WARP_PIPELINE_B) ? pipe_b_ : pipe_a_;

    // Disarm Dekker consumer flag while actively draining to suppress write(efd) syscalls.
    pipe.eventfd.disarm();
    size_t drained = pipe.spsc_ring.drain_batch(std::span<warp_event_t>(out_events, capacity));
    if (drained == 0U) {
        // Clear any stale counter before arming so poll()/AsyncFd sleeps cleanly, then fence and
        // re-check the ring once to close the Dekker StoreLoad race window.
        (void)pipe.eventfd.drain_fd();
        pipe.eventfd.arm_and_fence();
        drained = pipe.spsc_ring.drain_batch(std::span<warp_event_t>(out_events, capacity));
        if (drained > 0U) {
            pipe.eventfd.disarm();
        }
    }

    if (drained > 0U) {
        pipe.control_channel.notify_space_available();
    }
    out_count = static_cast<uint32_t>(drained);
    return WARP_OK;
}

warp_status_t WarpEngine::output_release(uint64_t slab_handle) {
    if (pipe_b_.output_slabs.owns_handle(slab_handle)) {
        const warp_status_t st = pipe_b_.output_slabs.release(slab_handle);
        if (st == WARP_OK) {
            pipe_b_.control_channel.notify_space_available();
        }
        return st;
    }
    const warp_status_t st = pipe_a_.output_slabs.release(slab_handle);
    if (st == WARP_OK) {
        pipe_a_.control_channel.notify_space_available();
    }
    return st;
}

warp_status_t WarpEngine::cancel(uint64_t request_id) {
    bool is_pipe_b = false;
    {
        const std::scoped_lock lock(state_mu_);
        if (const auto it = shared_.known_requests.find(request_id);
            it != shared_.known_requests.end() && it->second.admission != nullptr) {
            is_pipe_b = (it->second.admission->kind == ModelKind::Embed);
        }
    }
    if (is_pipe_b) {
        pipe_b_.control_channel.push_control(ControlCommand::make_cancel(request_id));
    } else {
        pipe_a_.control_channel.push_control(ControlCommand::make_cancel(request_id));
    }
    return WARP_OK;
}

warp_status_t WarpEngine::answer_now(uint64_t request_id) {
    pipe_a_.control_channel.push_control(ControlCommand::make_answer_now(request_id));
    return WARP_OK;
}

warp_status_t WarpEngine::metrics(warp_engine_metrics_t& out_metrics) const {
    // Snapshot worker-owned cached state under state_mu_ so metrics reads never stall GPU loops,
    // then overlay lock-free Pipeline A/B atomic counters.
    scheduler::EngineMetrics snap{};
    VramAccountingSnapshot acct{};
    uint64_t vram_scratch_bytes = 0ULL;
    uint64_t vram_moe_bytes = 0ULL;
    uint64_t pipe_b_vram_weights_bytes = 0ULL;
    {
        const std::scoped_lock lock(state_mu_);
        snap = shared_.cached_metrics;
        acct = shared_.last_accounting;
        vram_scratch_bytes = shared_.vram_scratch_bytes;
        vram_moe_bytes = shared_.vram_moe_bytes;
        pipe_b_vram_weights_bytes = shared_.pipe_b_vram_weights_bytes;
    }

    std::memset(&out_metrics, 0, sizeof(out_metrics));
    out_metrics.struct_size = sizeof(warp_engine_metrics_t);
    populate_scheduler_metrics(out_metrics, snap, pipe_b_vram_weights_bytes, vram_moe_bytes,
                               rt_.green_ctx_partition.get());
    populate_memory_metrics(
        out_metrics, rt_.bindings, *staging_pool_, rt_.residency_manager.get(), acct,
        RuntimeScratchMetrics{
            .pipe_a_scratch_bytes = vram_scratch_bytes,
            .pipe_b_scratch_bytes = pipe_b_stats_.local_scratch_bytes.load(),
            .pipe_b_cublas_bytes = pipe_b_stats_.cublaslt_allocated_bytes.load(),
        });

    // Combine lock-free host ring/slab counters with Pipeline B embed and media telemetry.
    out_metrics.staging_leases_live = staging_pool_->live_leases();
    out_metrics.output_slabs_live =
        pipe_a_.output_slabs.live_count() + pipe_b_.output_slabs.live_count();
    out_metrics.spsc_occupancy =
        pipe_a_.spsc_ring.occupancy_approx() + pipe_b_.spsc_ring.occupancy_approx();
    out_metrics.spsc_backpressure_stalls = counters_.spsc_backpressure_stalls.load();
    out_metrics.eventfd_writes_total =
        pipe_a_.eventfd.writes_total() + pipe_b_.eventfd.writes_total();
    out_metrics.refused_capacity_total = counters_.refused_capacity_total.load();
    out_metrics.vision_images_total =
        snap.vision.vision_images_total + pipe_b_stats_.vision_images_total.load();
    out_metrics.vision_encode_time_us =
        snap.vision.vision_encode_time_us + pipe_b_stats_.vision_encode_time_us.load();
    out_metrics.encoder_borrow_count =
        snap.vision.encoder_borrow_count + pipe_b_stats_.encoder_borrow_count.load();
    out_metrics.encoder_borrow_time_us =
        snap.vision.encoder_borrow_time_us + pipe_b_stats_.encoder_borrow_time_us.load();
    out_metrics.audio_clips_total =
        snap.vision.audio_clips_total + pipe_b_stats_.audio_clips_total.load();
    out_metrics.audio_encode_time_us =
        snap.vision.audio_encode_time_us + pipe_b_stats_.audio_encode_time_us.load();
    out_metrics.embed_requests_total = pipe_b_stats_.embed_requests_total.load();
    out_metrics.embed_items_total = pipe_b_stats_.embed_items_total.load();
    out_metrics.embed_graph_launches = pipe_b_stats_.embed_graph_launches.load();
    out_metrics.embed_eager_launches = pipe_b_stats_.embed_eager_launches.load();
    out_metrics.pipe_a_preempt_yields_total = pipe_b_stats_.pipe_a_preempt_yields.load();
    return WARP_OK;
}

warp_status_t WarpEngine::cache_clear(const char* model_id) {
    auto promise = std::make_shared<std::promise<warp_status_t>>();
    std::future<warp_status_t> future = promise->get_future();

    ControlCommand cmd = ControlCommand::make_cache_clear(
        (model_id != nullptr) ? std::string(model_id) : std::string{}, std::move(promise));

    const std::shared_ptr<ModelAdmissionRecord> rec =
        (model_id != nullptr) ? lookup_admission_record(model_id) : nullptr;
    const bool route_to_pipe_b = (rec != nullptr && rec->kind == ModelKind::Embed);
    {
        const std::scoped_lock lock(state_mu_);
        if (shared_.shutting_down) {
            return WARP_ERR_CANCELLED;
        }
        if (route_to_pipe_b) {
            pipe_b_.control_channel.push_control(std::move(cmd));
        } else {
            pipe_a_.control_channel.push_control(std::move(cmd));
        }
    }

    return future.get();
}

} // namespace warp::core
