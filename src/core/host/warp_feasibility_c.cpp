#include "warp/warp_feasibility_c.h"

#include "warp/core/memory_governor.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <new>
#include <string_view>
#include <type_traits>
#include <utility>

namespace {

static_assert(std::is_standard_layout_v<warp_feasibility_model_spec_t>);
static_assert(std::is_trivially_copyable_v<warp_feasibility_model_spec_t>);
static_assert(sizeof(warp_feasibility_model_spec_t) == 240U);
static_assert(offsetof(warp_feasibility_model_spec_t, struct_size) == 0U);
static_assert(offsetof(warp_feasibility_model_spec_t, arch_id) == 4U);
static_assert(offsetof(warp_feasibility_model_spec_t, pipeline_kind) == 8U);
static_assert(offsetof(warp_feasibility_model_spec_t, kv_codec_mask) == 12U);
static_assert(offsetof(warp_feasibility_model_spec_t, supported_speculative_mask) == 16U);
static_assert(offsetof(warp_feasibility_model_spec_t, default_priority) == 20U);
static_assert(offsetof(warp_feasibility_model_spec_t, native_context_tokens) == 24U);
static_assert(offsetof(warp_feasibility_model_spec_t, default_max_batch) == 100U);
static_assert(offsetof(warp_feasibility_model_spec_t, vram_weights_bytes) == 104U);
static_assert(offsetof(warp_feasibility_model_spec_t, vram_weights_tied_bf16_bytes) == 112U);
static_assert(offsetof(warp_feasibility_model_spec_t, pinned_embed_bytes) == 120U);
static_assert(offsetof(warp_feasibility_model_spec_t, host_ram_bytes) == 128U);
static_assert(offsetof(warp_feasibility_model_spec_t, vram_experts_bytes) == 136U);
static_assert(offsetof(warp_feasibility_model_spec_t, moe_layers) == 144U);
static_assert(offsetof(warp_feasibility_model_spec_t, moe_num_experts) == 148U);
static_assert(offsetof(warp_feasibility_model_spec_t, moe_blob_stride_bytes) == 152U);
static_assert(offsetof(warp_feasibility_model_spec_t, vram_drafter_bytes) == 160U);
static_assert(offsetof(warp_feasibility_model_spec_t, vision_bytes) == 168U);
static_assert(offsetof(warp_feasibility_model_spec_t, vision_encoder_borrow_pages) == 176U);
static_assert(offsetof(warp_feasibility_model_spec_t, media_flags) == 180U);
static_assert(offsetof(warp_feasibility_model_spec_t, audio_bytes) == 184U);
static_assert(offsetof(warp_feasibility_model_spec_t, audio_encoder_borrow_pages) == 192U);
static_assert(offsetof(warp_feasibility_model_spec_t, embedding_dim) == 196U);
static_assert(offsetof(warp_feasibility_model_spec_t, ple_bytes) == 200U);
static_assert(offsetof(warp_feasibility_model_spec_t, ple_iouring_ram_bytes) == 208U);
static_assert(offsetof(warp_feasibility_model_spec_t, qsa_indexer_head_dim) == 216U);
static_assert(offsetof(warp_feasibility_model_spec_t, qsa_indexer_compress_ratio) == 220U);
static_assert(offsetof(warp_feasibility_model_spec_t, pinned_drafter_bytes) == 224U);
static_assert(offsetof(warp_feasibility_model_spec_t, vram_drafter_slot_bytes) == 232U);

static_assert(std::is_standard_layout_v<warp_feasibility_budget_t>);
static_assert(std::is_trivially_copyable_v<warp_feasibility_budget_t>);
static_assert(sizeof(warp_feasibility_budget_t) == 168U);
static_assert(offsetof(warp_feasibility_budget_t, struct_size) == 0U);
static_assert(offsetof(warp_feasibility_budget_t, gpu_tier) == 4U);
static_assert(offsetof(warp_feasibility_budget_t, sm_count) == 8U);
static_assert(offsetof(warp_feasibility_budget_t, cpu_moe_capable) == 12U);
static_assert(offsetof(warp_feasibility_budget_t, vram_total_bytes) == 16U);
static_assert(offsetof(warp_feasibility_budget_t, base_runtime_overhead_bytes) == 72U);
static_assert(offsetof(warp_feasibility_budget_t, vram_budget_for_arenas_bytes) == 80U);
static_assert(offsetof(warp_feasibility_budget_t, persistent_scratch_capacity_bytes) == 144U);
static_assert(offsetof(warp_feasibility_budget_t, persistent_scratch_used_bytes) == 152U);
static_assert(offsetof(warp_feasibility_budget_t, effective_host_total_bytes) == 160U);

static_assert(std::is_standard_layout_v<warp_feasibility_t>);
static_assert(std::is_trivially_copyable_v<warp_feasibility_t>);
static_assert(sizeof(warp_feasibility_t) == 232U);
static_assert(alignof(warp_feasibility_t) == 8U);
static_assert(offsetof(warp_feasibility_t, feasible) == 0U);
static_assert(offsetof(warp_feasibility_t, infeasible_reason) == 4U);
static_assert(offsetof(warp_feasibility_t, max_achievable_context_tokens) == 8U);
static_assert(offsetof(warp_feasibility_t, models_to_park_count) == 32U);
static_assert(offsetof(warp_feasibility_t, vram_weights_bytes) == 40U);
static_assert(offsetof(warp_feasibility_t, vram_deficit_bytes) == 96U);
static_assert(offsetof(warp_feasibility_t, ram_deficit_bytes) == 136U);
static_assert(offsetof(warp_feasibility_t, vram_moe_budget_bytes) == 144U);
static_assert(offsetof(warp_feasibility_t, vram_vision_bytes) == 152U);
static_assert(offsetof(warp_feasibility_t, pinned_vision_bytes) == 160U);
static_assert(offsetof(warp_feasibility_t, recommended_vision_mode) == 168U);
static_assert(offsetof(warp_feasibility_t, recommended_audio_mode) == 172U);
static_assert(offsetof(warp_feasibility_t, vram_audio_bytes) == 176U);
static_assert(offsetof(warp_feasibility_t, pinned_audio_bytes) == 184U);
static_assert(offsetof(warp_feasibility_t, recommended_ple_placement) == 192U);
static_assert(offsetof(warp_feasibility_t, reserved_ple) == 196U);
static_assert(offsetof(warp_feasibility_t, host_ple_bytes) == 200U);
static_assert(offsetof(warp_feasibility_t, vram_gdn_slot_bytes) == 208U);
static_assert(offsetof(warp_feasibility_t, pinned_drafter_bytes) == 216U);
static_assert(offsetof(warp_feasibility_t, vram_drafter_slot_bytes) == 224U);

static_assert(std::is_standard_layout_v<warp_model_config_t>);
static_assert(std::is_trivially_copyable_v<warp_model_config_t>);
static_assert(sizeof(warp_model_config_t) == 80U);
static_assert(alignof(warp_model_config_t) == 8U);
static_assert(offsetof(warp_model_config_t, target_residency) == 40U);
static_assert(offsetof(warp_model_config_t, kv_codec) == 44U);
static_assert(offsetof(warp_model_config_t, speculative) == 48U);
static_assert(offsetof(warp_model_config_t, priority) == 52U);
static_assert(offsetof(warp_model_config_t, moe_vram_budget_bytes) == 56U);
static_assert(offsetof(warp_model_config_t, vision_mode) == 64U);
static_assert(offsetof(warp_model_config_t, audio_mode) == 68U);
static_assert(offsetof(warp_model_config_t, ple_placement) == 72U);
static_assert(offsetof(warp_model_config_t, reserved_ple) == 76U);

static_assert(std::is_standard_layout_v<warp_model_load_result_t>);
static_assert(std::is_trivially_copyable_v<warp_model_load_result_t>);
static_assert(sizeof(warp_model_load_result_t) == 352U);
static_assert(alignof(warp_model_load_result_t) == 8U);
static_assert(offsetof(warp_model_load_result_t, vram_weights_bytes) == 40U);
static_assert(offsetof(warp_model_load_result_t, feasibility) == 64U);
static_assert(offsetof(warp_model_load_result_t, vision_mode) == 296U);
static_assert(offsetof(warp_model_load_result_t, audio_mode) == 300U);
static_assert(offsetof(warp_model_load_result_t, vram_vision_bytes) == 304U);
static_assert(offsetof(warp_model_load_result_t, pinned_vision_bytes) == 312U);
static_assert(offsetof(warp_model_load_result_t, vram_audio_bytes) == 320U);
static_assert(offsetof(warp_model_load_result_t, pinned_audio_bytes) == 328U);
static_assert(offsetof(warp_model_load_result_t, ple_placement) == 336U);
static_assert(offsetof(warp_model_load_result_t, reserved_ple) == 340U);
static_assert(offsetof(warp_model_load_result_t, host_ple_bytes) == 344U);

template <typename Fn> [[nodiscard]] warp_status_t feasibility_ffi_guard(Fn&& fn) noexcept {
    try {
        return std::forward<Fn>(fn)();
    } catch (const std::bad_alloc&) {
        return WARP_ERR_OUT_OF_MEMORY;
    } catch (...) {
        return WARP_ERR_INTERNAL;
    }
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

[[nodiscard]] warp_status_t evaluate_feasibility_impl(const warp_feasibility_model_spec_t* spec,
                                                      const warp_feasibility_budget_t* budget,
                                                      const warp_model_config_t* req_cfg,
                                                      warp_feasibility_t* out_result) {
    if (spec == nullptr || budget == nullptr || out_result == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    if (spec->struct_size != sizeof(warp_feasibility_model_spec_t) ||
        budget->struct_size != sizeof(warp_feasibility_budget_t)) {
        return WARP_ERR_STRUCT_SIZE;
    }
    if (constexpr uint32_t kValidMediaFlags =
            WARP_MEDIA_SPEC_ALWAYS_RESIDENT | WARP_MEDIA_SPEC_HAS_AUDIO;
        (spec->media_flags & ~kValidMediaFlags) != 0U) {
        return WARP_ERR_INVALID_ARG;
    }
    if (req_cfg != nullptr) {
        if (req_cfg->struct_size != sizeof(warp_model_config_t)) {
            return WARP_ERR_STRUCT_SIZE;
        }
        if (req_cfg->kv_codec > static_cast<uint32_t>(WARP_KV_CODEC_NVFP4_FWHT256) ||
            req_cfg->speculative > static_cast<uint32_t>(WARP_SPECULATIVE_DISABLED) ||
            req_cfg->priority > static_cast<uint32_t>(WARP_MODEL_PRIORITY_P2) ||
            req_cfg->target_residency > static_cast<uint32_t>(WARP_TARGET_RESIDENCY_UNLOADED) ||
            req_cfg->vision_mode > static_cast<uint32_t>(WARP_VISION_MODE_DISABLED) ||
            req_cfg->audio_mode > static_cast<uint32_t>(WARP_AUDIO_MODE_DISABLED) ||
            req_cfg->ple_placement > static_cast<uint32_t>(WARP_PLE_PLACEMENT_HOST_RAM) ||
            req_cfg->reserved_ple != 0U) {
            return WARP_ERR_INVALID_ARG;
        }
    }

    const warp::core::ModelFootprintSpec cpp_spec = warp::core::ModelFootprintSpec::from_c(*spec);
    const warp::core::BudgetSnapshot cpp_budget = warp::core::BudgetSnapshot::from_c(*budget);
    *out_result =
        warp::core::MemoryGovernorCore::evaluate_feasibility(cpp_spec, cpp_budget, req_cfg);
    return WARP_OK;
}

} // namespace

extern "C" {

warp_status_t warp_feasibility_inspect_path(const char* model_path,
                                            warp_feasibility_model_spec_t* out_spec) noexcept {
    return feasibility_ffi_guard([model_path, out_spec] {
        if (model_path == nullptr || model_path[0] == '\0' || out_spec == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }
        if (out_spec->struct_size != sizeof(warp_feasibility_model_spec_t)) {
            return WARP_ERR_STRUCT_SIZE;
        }

        const auto res =
            warp::core::ModelFootprintSpec::from_path(std::filesystem::path(model_path));
        if (!res.ok()) {
            return classify_inspect_error(res.error);
        }
        *out_spec = res.value->to_c();
        return WARP_OK;
    });
}

warp_status_t warp_feasibility_budget_from_prober(const warp_prober_result_t* prober,
                                                  warp_feasibility_budget_t* out_budget) noexcept {
    return feasibility_ffi_guard([prober, out_budget] {
        if (prober == nullptr || out_budget == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }
        if (prober->struct_size != sizeof(warp_prober_result_t) ||
            out_budget->struct_size != sizeof(warp_feasibility_budget_t)) {
            return WARP_ERR_STRUCT_SIZE;
        }

        *out_budget = warp::core::BudgetSnapshot::from_prober(*prober).to_c();
        return WARP_OK;
    });
}

warp_status_t warp_feasibility_evaluate(const warp_feasibility_model_spec_t* spec,
                                        const warp_feasibility_budget_t* budget,
                                        const warp_model_config_t* req_cfg,
                                        warp_feasibility_t* out_result) noexcept {
    return feasibility_ffi_guard([spec, budget, req_cfg, out_result] {
        return evaluate_feasibility_impl(spec, budget, req_cfg, out_result);
    });
}

} // extern "C"
