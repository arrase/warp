#include "warp.h"
#include "warp_engine.hpp"

#include "warp/core/spsc_ring.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <type_traits>
#include <utility>

namespace warp::core {
namespace {

constexpr size_t kLastErrBytes = 512U;
constexpr auto kMaxI32 = static_cast<uint32_t>(std::numeric_limits<int32_t>::max());

[[nodiscard]] std::array<char, kLastErrBytes>& last_error_buffer() noexcept {
    thread_local std::array<char, kLastErrBytes> buf{};
    return buf;
}

constexpr uint32_t kValidEngineFlags = WARP_ENGINE_FLAG_ENABLE_GREEN_CTX;

constexpr uint32_t kValidModelFlags =
    WARP_MODEL_FLAG_DRY_RUN | WARP_MODEL_FLAG_DISABLE_PREFIX_CACHE |
    WARP_MODEL_FLAG_DISABLE_CUDA_GRAPHS | WARP_MODEL_FLAG_FORCE_TIED_BF16_LM_HEAD;

constexpr uint32_t kValidReqFlags =
    WARP_REQ_FLAG_ENABLE_THINKING | WARP_REQ_FLAG_PROMPT_OPENS_THOUGHT |
    WARP_REQ_FLAG_GRAMMAR_AFTER_THOUGHT | WARP_REQ_FLAG_USE_PREFIX_CACHE |
    WARP_REQ_FLAG_GRAMMAR_LAZY_TOOL_TRIGGER | WARP_REQ_FLAG_MULTIMODAL_PAYLOAD;

static_assert(sizeof(warp_event_t) == WARP_EVENT_SIZE_BYTES);
static_assert(alignof(warp_event_t) == WARP_EVENT_SIZE_BYTES);
static_assert(sizeof(warp_classify_payload_header_t) == 48U);
static_assert(sizeof(warp_media_payload_header_t) == 32U);
static_assert(alignof(warp_media_payload_header_t) == 8U);
static_assert(sizeof(warp_media_item_desc_t) == 56U);
static_assert(alignof(warp_media_item_desc_t) == 8U);
static_assert(sizeof(warp_embed_payload_header_t) == 48U);
static_assert(alignof(warp_embed_payload_header_t) == 8U);
static_assert(offsetof(warp_embed_payload_header_t, total_payload_bytes) == 40U);
static_assert(sizeof(warp_request_t) == 136U);
static_assert(offsetof(warp_request_t, embed_dimensions) == 132U);
static_assert(sizeof(warp_feasibility_t) == 208U);
static_assert(alignof(warp_feasibility_t) == 8U);
static_assert(sizeof(warp_model_config_t) == 80U);
static_assert(alignof(warp_model_config_t) == 8U);
static_assert(sizeof(warp_model_load_result_t) == 328U);
static_assert(alignof(warp_model_load_result_t) == 8U);
static_assert(sizeof(warp_model_info_t) == 392U);
static_assert(alignof(warp_model_info_t) == 8U);
static_assert(sizeof(warp_engine_metrics_t) == 480U);
static_assert(alignof(warp_engine_metrics_t) == 8U);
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
static_assert(offsetof(warp_model_config_t, target_residency) == 40U);
static_assert(offsetof(warp_model_config_t, kv_codec) == 44U);
static_assert(offsetof(warp_model_config_t, speculative) == 48U);
static_assert(offsetof(warp_model_config_t, priority) == 52U);
static_assert(offsetof(warp_model_config_t, moe_vram_budget_bytes) == 56U);
static_assert(offsetof(warp_model_config_t, vision_mode) == 64U);
static_assert(offsetof(warp_model_config_t, audio_mode) == 68U);
static_assert(offsetof(warp_model_config_t, ple_placement) == 72U);
static_assert(offsetof(warp_model_config_t, reserved_ple) == 76U);
static_assert(offsetof(warp_model_load_result_t, vram_weights_bytes) == 40U);
static_assert(offsetof(warp_model_load_result_t, feasibility) == 64U);
static_assert(offsetof(warp_model_load_result_t, vision_mode) == 272U);
static_assert(offsetof(warp_model_load_result_t, audio_mode) == 276U);
static_assert(offsetof(warp_model_load_result_t, vram_vision_bytes) == 280U);
static_assert(offsetof(warp_model_load_result_t, pinned_vision_bytes) == 288U);
static_assert(offsetof(warp_model_load_result_t, vram_audio_bytes) == 296U);
static_assert(offsetof(warp_model_load_result_t, pinned_audio_bytes) == 304U);
static_assert(offsetof(warp_model_load_result_t, ple_placement) == 312U);
static_assert(offsetof(warp_model_load_result_t, reserved_ple) == 316U);
static_assert(offsetof(warp_model_load_result_t, host_ple_bytes) == 320U);
static_assert(offsetof(warp_model_info_t, is_mlocked) == 196U);
static_assert(offsetof(warp_model_info_t, vram_weights_bytes) == 200U);
static_assert(offsetof(warp_model_info_t, host_parked_bytes) == 296U);
static_assert(offsetof(warp_model_info_t, vram_moe_bytes) == 304U);
static_assert(offsetof(warp_model_info_t, moe_hot_experts) == 312U);
static_assert(offsetof(warp_model_info_t, moe_total_experts) == 316U);
static_assert(offsetof(warp_model_info_t, vision_mode) == 320U);
static_assert(offsetof(warp_model_info_t, has_vision) == 324U);
static_assert(offsetof(warp_model_info_t, vram_vision_bytes) == 328U);
static_assert(offsetof(warp_model_info_t, pinned_vision_bytes) == 336U);
static_assert(offsetof(warp_model_info_t, has_audio) == 344U);
static_assert(offsetof(warp_model_info_t, audio_mode) == 348U);
static_assert(offsetof(warp_model_info_t, vram_audio_bytes) == 352U);
static_assert(offsetof(warp_model_info_t, pinned_audio_bytes) == 360U);
static_assert(offsetof(warp_model_info_t, pipeline) == 368U);
static_assert(offsetof(warp_model_info_t, embedding_dim) == 372U);
static_assert(offsetof(warp_model_info_t, ple_placement) == 376U);
static_assert(offsetof(warp_model_info_t, has_ple) == 380U);
static_assert(offsetof(warp_model_info_t, host_ple_bytes) == 384U);
static_assert(offsetof(warp_engine_metrics_t, vram_scratch_bytes) == 208U);
static_assert(offsetof(warp_engine_metrics_t, refused_capacity_total) == 288U);
static_assert(offsetof(warp_engine_metrics_t, vram_moe_bytes) == 296U);
static_assert(offsetof(warp_engine_metrics_t, spec_draft_tokens_total) == 304U);
static_assert(offsetof(warp_engine_metrics_t, spec_accepted_tokens_total) == 312U);
static_assert(offsetof(warp_engine_metrics_t, spec_verify_steps_total) == 320U);
static_assert(offsetof(warp_engine_metrics_t, spec_suffix_hits_total) == 328U);
static_assert(offsetof(warp_engine_metrics_t, spec_drafter_time_us) == 336U);
static_assert(offsetof(warp_engine_metrics_t, moe_gpu_time_us) == 344U);
static_assert(offsetof(warp_engine_metrics_t, moe_cpu_time_us) == 352U);
static_assert(offsetof(warp_engine_metrics_t, moe_cold_experts_total) == 360U);
static_assert(offsetof(warp_engine_metrics_t, vision_images_total) == 368U);
static_assert(offsetof(warp_engine_metrics_t, vision_encode_time_us) == 376U);
static_assert(offsetof(warp_engine_metrics_t, encoder_borrow_count) == 384U);
static_assert(offsetof(warp_engine_metrics_t, encoder_borrow_time_us) == 392U);
static_assert(offsetof(warp_engine_metrics_t, audio_clips_total) == 400U);
static_assert(offsetof(warp_engine_metrics_t, audio_encode_time_us) == 408U);
static_assert(offsetof(warp_engine_metrics_t, embed_requests_total) == 416U);
static_assert(offsetof(warp_engine_metrics_t, embed_items_total) == 424U);
static_assert(offsetof(warp_engine_metrics_t, embed_graph_launches) == 432U);
static_assert(offsetof(warp_engine_metrics_t, embed_eager_launches) == 440U);
static_assert(offsetof(warp_engine_metrics_t, pipe_a_preempt_yields_total) == 448U);
static_assert(offsetof(warp_engine_metrics_t, green_ctx_active) == 456U);
static_assert(offsetof(warp_engine_metrics_t, green_ctx_p0_sms) == 464U);
static_assert(offsetof(warp_engine_metrics_t, green_ctx_backfill_sms) == 472U);
static_assert(std::is_standard_layout_v<warp_engine_options_t>);
static_assert(std::is_standard_layout_v<warp_feasibility_t>);
static_assert(std::is_standard_layout_v<warp_model_config_t>);
static_assert(std::is_standard_layout_v<warp_model_load_result_t>);
static_assert(std::is_standard_layout_v<warp_model_info_t>);
static_assert(std::is_standard_layout_v<warp_staging_lease_t>);
static_assert(std::is_standard_layout_v<warp_classify_payload_header_t>);
static_assert(std::is_standard_layout_v<warp_media_payload_header_t>);
static_assert(std::is_standard_layout_v<warp_media_item_desc_t>);
static_assert(std::is_standard_layout_v<warp_embed_payload_header_t>);
static_assert(std::is_standard_layout_v<warp_request_t>);
static_assert(std::is_standard_layout_v<warp_event_t>);
static_assert(std::is_standard_layout_v<warp_engine_metrics_t>);

template <typename EnumT> [[nodiscard]] int raw_enum_value(const EnumT& val) noexcept {
    static_assert(sizeof(EnumT) == sizeof(int));
    int raw = 0;
    std::memcpy(&raw, &val, sizeof(raw));
    return raw;
}

[[nodiscard]] size_t bounded_strlen(std::span<const char> buf) noexcept {
    size_t len = 0U;
    while (len < buf.size() && buf[len] != '\0') {
        ++len;
    }
    return len;
}

[[nodiscard]] warp_status_t validate_engine_options(const warp_engine_options_t* opts) noexcept {
    if (opts == nullptr) {
        return WARP_OK;
    }
    if (opts->struct_size != sizeof(warp_engine_options_t)) {
        return WARP_ERR_STRUCT_SIZE;
    }
    if (opts->reserved0 != 0U || opts->reserved1 != 0U) {
        return WARP_ERR_INVALID_ARG;
    }
    if ((opts->flags & ~kValidEngineFlags) != 0U) {
        return WARP_ERR_INVALID_ARG;
    }
    if (opts->device_index < 0) {
        return WARP_ERR_INVALID_ARG;
    }
    if (opts->spsc_ring_capacity != 0U && !SpscRing::is_valid_capacity(opts->spsc_ring_capacity)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (opts->preprobed_result != nullptr &&
        opts->preprobed_result->struct_size != sizeof(warp_prober_result_t)) {
        return WARP_ERR_STRUCT_SIZE;
    }
    return WARP_OK;
}

[[nodiscard]] warp_status_t
validate_model_config(const warp_model_config_t* cfg,
                      const warp_model_load_result_t* out_result) noexcept {
    if (cfg == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    if (cfg->struct_size != sizeof(warp_model_config_t)) {
        return WARP_ERR_STRUCT_SIZE;
    }
    if (out_result != nullptr && out_result->struct_size != sizeof(warp_model_load_result_t)) {
        return WARP_ERR_STRUCT_SIZE;
    }
    if ((cfg->flags & ~kValidModelFlags) != 0U) {
        return WARP_ERR_INVALID_ARG;
    }
    if (cfg->target_residency > static_cast<uint32_t>(WARP_TARGET_RESIDENCY_UNLOADED)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (cfg->kv_codec > static_cast<uint32_t>(WARP_KV_CODEC_NVFP4_FWHT256)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (cfg->speculative > static_cast<uint32_t>(WARP_SPECULATIVE_DISABLED)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (cfg->priority > static_cast<uint32_t>(WARP_MODEL_PRIORITY_P2)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (cfg->vision_mode > static_cast<uint32_t>(WARP_VISION_MODE_DISABLED) ||
        cfg->audio_mode > static_cast<uint32_t>(WARP_AUDIO_MODE_DISABLED) ||
        cfg->ple_placement > static_cast<uint32_t>(WARP_PLE_PLACEMENT_HOST_RAM) ||
        cfg->reserved_ple != 0U) {
        return WARP_ERR_INVALID_ARG;
    }
    if (cfg->model_id == nullptr || cfg->model_id[0] == '\0' ||
        bounded_strlen(std::span<const char>(cfg->model_id, WARP_MODEL_ID_MAX_LEN)) >=
            WARP_MODEL_ID_MAX_LEN) {
        return WARP_ERR_INVALID_ARG;
    }
    // model_path may be nullptr when reconfiguring an already-loaded model_id (validated inside
    // WarpEngine); a non-null empty string is always invalid.
    if (cfg->model_path != nullptr && cfg->model_path[0] == '\0') {
        return WARP_ERR_INVALID_ARG;
    }
    if (cfg->max_batch > kMaxI32 || cfg->max_context_tokens > kMaxI32 ||
        cfg->max_chunk_tokens > kMaxI32 || cfg->eval_lm_head_micro_batch > kMaxI32) {
        return WARP_ERR_INVALID_ARG;
    }
    return WARP_OK;
}

[[nodiscard]] warp_status_t validate_pipeline(int pipeline_raw) noexcept {
    if (pipeline_raw != static_cast<int>(WARP_PIPELINE_A) &&
        pipeline_raw != static_cast<int>(WARP_PIPELINE_B)) {
        return WARP_ERR_INVALID_ARG;
    }
    return WARP_OK;
}

[[nodiscard]] warp_status_t validate_generate_request(const warp_request_t& req) noexcept {
    if (req.max_new_tokens > kMaxI32) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!std::isfinite(req.temperature) || req.temperature < 0.0F) {
        return WARP_ERR_INVALID_ARG;
    }
    if (req.top_k < 0) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!std::isfinite(req.top_p) || req.top_p < 0.0F || req.top_p > 1.0F) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!std::isfinite(req.min_p) || req.min_p < 0.0F || req.min_p > 1.0F) {
        return WARP_ERR_INVALID_ARG;
    }
    return WARP_OK;
}

[[nodiscard]] warp_status_t validate_score_request(const warp_request_t& req) noexcept {
    if (req.prompt_token_count < 2U || req.grammar_matcher != nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    if (req.score_chunk_size > kMaxI32 || req.score_lm_head_micro_batch > kMaxI32) {
        return WARP_ERR_INVALID_ARG;
    }
    return WARP_OK;
}

[[nodiscard]] warp_status_t validate_classify_request(const warp_request_t& req) noexcept {
    if (req.staging_lease_handle == 0ULL) {
        return WARP_ERR_INVALID_ARG;
    }
    if ((req.flags & WARP_REQ_FLAG_MULTIMODAL_PAYLOAD) != 0U) {
        return WARP_ERR_INVALID_ARG;
    }
    if (req.grammar_matcher != nullptr || req.logit_bias_count != 0U || req.max_new_tokens != 0U ||
        req.top_logprobs != 0U) {
        return WARP_ERR_INVALID_ARG;
    }
    return WARP_OK;
}

[[nodiscard]] warp_status_t validate_embed_request(const warp_request_t& req) noexcept {
    if (req.staging_lease_handle == 0ULL) {
        return WARP_ERR_INVALID_ARG;
    }
    if (req.prompt_tokens != nullptr || req.prompt_token_count != 0U ||
        req.flags != WARP_REQ_FLAG_NONE) {
        return WARP_ERR_INVALID_ARG;
    }
    if (req.grammar_matcher != nullptr || req.logit_bias_count != 0U || req.max_new_tokens != 0U ||
        req.top_logprobs != 0U) {
        return WARP_ERR_INVALID_ARG;
    }
    if (req.embed_dimensions != 0U && req.embed_dimensions != 128U &&
        req.embed_dimensions != 256U && req.embed_dimensions != 512U &&
        req.embed_dimensions != 768U) {
        return WARP_ERR_INVALID_ARG;
    }
    return WARP_OK;
}

[[nodiscard]] warp_status_t validate_request(const warp_request_t* req) noexcept {
    if (req == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    if (req->struct_size != sizeof(warp_request_t)) {
        return WARP_ERR_STRUCT_SIZE;
    }
    if (req->task_kind != static_cast<uint32_t>(WARP_TASK_GENERATE) &&
        req->task_kind != static_cast<uint32_t>(WARP_TASK_SCORE_FORCED) &&
        req->task_kind != static_cast<uint32_t>(WARP_TASK_CLASSIFY) &&
        req->task_kind != static_cast<uint32_t>(WARP_TASK_EMBED)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (req->task_kind != static_cast<uint32_t>(WARP_TASK_EMBED) && req->embed_dimensions != 0U) {
        return WARP_ERR_INVALID_ARG;
    }
    if (req->priority > static_cast<uint32_t>(WARP_PRIORITY_P2)) {
        return WARP_ERR_INVALID_ARG;
    }
    if ((req->flags & ~kValidReqFlags) != 0U) {
        return WARP_ERR_INVALID_ARG;
    }
    if (req->reasoning_effort > static_cast<uint32_t>(WARP_REASONING_EFFORT_HIGH)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (req->model_id == nullptr || req->model_id[0] == '\0') {
        return WARP_ERR_INVALID_ARG;
    }
    if (req->logit_bias_count > 0U && req->logit_biases == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    if (req->top_logprobs > WARP_MAX_TOP_LOGPROBS) {
        return WARP_ERR_INVALID_ARG;
    }
    if (req->task_kind == static_cast<uint32_t>(WARP_TASK_CLASSIFY)) {
        return validate_classify_request(*req);
    }
    if (req->task_kind == static_cast<uint32_t>(WARP_TASK_EMBED)) {
        return validate_embed_request(*req);
    }
    if (req->prompt_tokens == nullptr || req->prompt_token_count == 0U) {
        return WARP_ERR_INVALID_ARG;
    }
    if ((req->flags & WARP_REQ_FLAG_MULTIMODAL_PAYLOAD) != 0U &&
        req->staging_lease_handle == 0ULL) {
        return WARP_ERR_INVALID_ARG;
    }
    return (req->task_kind == static_cast<uint32_t>(WARP_TASK_GENERATE))
               ? validate_generate_request(*req)
               : validate_score_request(*req);
}

} // namespace

void record_last_error(const char* msg) noexcept {
    auto& buf = last_error_buffer();
    if (msg == nullptr) {
        buf[0] = '\0';
        return;
    }
    const size_t n = bounded_strlen(std::span<const char>(msg, kLastErrBytes - 1U));
    if (n > 0U) {
        std::memcpy(buf.data(), msg, n);
    }
    buf[n] = '\0';
}

const char* last_error_message() noexcept {
    return last_error_buffer().data();
}

warp_status_t create_test_engine(const warp_engine_options_t* opts, EngineTestHooks hooks,
                                 warp_engine_t** out_engine) noexcept {
    return ffi_guard([opts, &hooks, out_engine] {
        if (out_engine == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }
        *out_engine = nullptr;
        if (const warp_status_t st = validate_engine_options(opts); st != WARP_OK) {
            return st;
        }
        std::unique_ptr<WarpEngine> impl;
        if (const warp_status_t st = WarpEngine::create_for_test(opts, std::move(hooks), impl);
            st != WARP_OK) {
            return st;
        }
        auto handle = std::make_unique<warp_engine_t>(warp_engine_t{.impl = std::move(impl)});
        *out_engine = handle.release();
        return WARP_OK;
    });
}

} // namespace warp::core

extern "C" {

warp_status_t warp_engine_create(const warp_engine_options_t* opts,
                                 warp_engine_t** out_engine) noexcept {
    return warp::core::ffi_guard([opts, out_engine] {
        if (out_engine == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }
        *out_engine = nullptr;
        if (const warp_status_t st = warp::core::validate_engine_options(opts); st != WARP_OK) {
            return st;
        }
        std::unique_ptr<warp::core::WarpEngine> impl;
        if (const warp_status_t st = warp::core::WarpEngine::create(opts, impl); st != WARP_OK) {
            return st;
        }
        auto handle = std::make_unique<warp_engine_t>(warp_engine_t{.impl = std::move(impl)});
        *out_engine = handle.release();
        return WARP_OK;
    });
}

warp_status_t warp_engine_destroy(warp_engine_t* engine) noexcept {
    return warp::core::ffi_guard([engine] {
        std::unique_ptr<warp_engine_t> owned(engine);
        owned.reset();
        return WARP_OK;
    });
}

warp_status_t warp_engine_event_fd(warp_engine_t* engine, warp_pipeline_t pipeline,
                                   int* out_fd) noexcept {
    const int pipeline_raw = warp::core::raw_enum_value(pipeline);
    return warp::core::ffi_guard([engine, pipeline_raw, out_fd] {
        if (out_fd == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }
        *out_fd = -1;
        if (const warp_status_t st = warp::core::validate_pipeline(pipeline_raw); st != WARP_OK) {
            return st;
        }
        if (engine == nullptr || engine->impl == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }
        *out_fd = engine->impl->event_fd(static_cast<warp_pipeline_t>(pipeline_raw));
        return (*out_fd >= 0) ? WARP_OK : WARP_ERR_IO;
    });
}

warp_status_t warp_model_load(warp_engine_t* engine, const warp_model_config_t* cfg,
                              warp_model_load_result_t* out_result) noexcept {
    return warp::core::ffi_guard([engine, cfg, out_result] {
        if (const warp_status_t st = warp::core::validate_model_config(cfg, out_result);
            st != WARP_OK) {
            return st;
        }
        if (engine == nullptr || engine->impl == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }
        return engine->impl->model_load(*cfg, out_result);
    });
}

warp_status_t warp_model_set_residency(warp_engine_t* engine, const char* model_id,
                                       warp_residency_t target_residency) noexcept {
    const int residency_raw = warp::core::raw_enum_value(target_residency);
    return warp::core::ffi_guard([engine, model_id, residency_raw] {
        if (model_id == nullptr || model_id[0] == '\0') {
            return WARP_ERR_INVALID_ARG;
        }
        if (residency_raw != static_cast<int>(WARP_RESIDENCY_UNLOADED) &&
            residency_raw != static_cast<int>(WARP_RESIDENCY_VRAM_ACTIVE) &&
            residency_raw != static_cast<int>(WARP_RESIDENCY_RAM_PARKED)) {
            return WARP_ERR_INVALID_ARG;
        }
        if (engine == nullptr || engine->impl == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }
        return engine->impl->model_set_residency(model_id,
                                                 static_cast<warp_residency_t>(residency_raw));
    });
}

warp_status_t warp_models_query(warp_engine_t* engine, warp_model_info_t* out_models,
                                uint32_t capacity, uint32_t* out_count) noexcept {
    return warp::core::ffi_guard([engine, out_models, capacity, out_count] {
        if (out_count == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }
        *out_count = 0U;
        if (capacity > 0U && out_models == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }
        for (uint32_t i = 0U; i < capacity; ++i) {
            if (out_models[i].struct_size != sizeof(warp_model_info_t)) {
                return WARP_ERR_STRUCT_SIZE;
            }
        }
        if (engine == nullptr || engine->impl == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }
        return engine->impl->models_query(out_models, capacity, *out_count);
    });
}

warp_status_t warp_staging_acquire(warp_engine_t* engine, uint64_t size_bytes,
                                   warp_staging_lease_t* out_lease) noexcept {
    return warp::core::ffi_guard([engine, size_bytes, out_lease] {
        if (out_lease == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }
        if (out_lease->struct_size != sizeof(warp_staging_lease_t)) {
            return WARP_ERR_STRUCT_SIZE;
        }
        if (size_bytes == 0ULL) {
            return WARP_ERR_INVALID_ARG;
        }
        if (engine == nullptr || engine->impl == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }
        return engine->impl->staging_acquire(size_bytes, *out_lease);
    });
}

warp_status_t warp_staging_release(warp_engine_t* engine, uint64_t lease_handle) noexcept {
    return warp::core::ffi_guard([engine, lease_handle] {
        if (engine == nullptr || engine->impl == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }
        return engine->impl->staging_release(lease_handle);
    });
}

warp_status_t warp_submit(warp_engine_t* engine, const warp_request_t* req) noexcept {
    return warp::core::ffi_guard([engine, req] {
        if (const warp_status_t st = warp::core::validate_request(req); st != WARP_OK) {
            return st;
        }
        if (engine == nullptr || engine->impl == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }
        return engine->impl->submit(*req);
    });
}

warp_status_t warp_drain_events(warp_engine_t* engine, warp_pipeline_t pipeline,
                                warp_event_t* out_events, uint32_t capacity,
                                uint32_t* out_count) noexcept {
    const int pipeline_raw = warp::core::raw_enum_value(pipeline);
    return warp::core::ffi_guard([engine, pipeline_raw, out_events, capacity, out_count] {
        if (out_count == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }
        *out_count = 0U;
        if (capacity > 0U && out_events == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }
        if (const warp_status_t st = warp::core::validate_pipeline(pipeline_raw); st != WARP_OK) {
            return st;
        }
        if (engine == nullptr || engine->impl == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }
        return engine->impl->drain_events(static_cast<warp_pipeline_t>(pipeline_raw), out_events,
                                          capacity, *out_count);
    });
}

warp_status_t warp_output_release(warp_engine_t* engine, uint64_t slab_handle) noexcept {
    return warp::core::ffi_guard([engine, slab_handle] {
        if (engine == nullptr || engine->impl == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }
        return engine->impl->output_release(slab_handle);
    });
}

warp_status_t warp_cancel(warp_engine_t* engine, uint64_t request_id) noexcept {
    return warp::core::ffi_guard([engine, request_id] {
        if (engine == nullptr || engine->impl == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }
        return engine->impl->cancel(request_id);
    });
}

warp_status_t warp_answer_now(warp_engine_t* engine, uint64_t request_id) noexcept {
    return warp::core::ffi_guard([engine, request_id] {
        if (engine == nullptr || engine->impl == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }
        return engine->impl->answer_now(request_id);
    });
}

const char* warp_status_message(warp_status_t status) noexcept {
    switch (warp::core::raw_enum_value(status)) {
    case WARP_OK:
        return "WARP_OK";
    case WARP_ERR_INVALID_ARG:
        return "WARP_ERR_INVALID_ARG";
    case WARP_ERR_STRUCT_SIZE:
        return "WARP_ERR_STRUCT_SIZE";
    case WARP_ERR_CUDA:
        return "WARP_ERR_CUDA";
    case WARP_ERR_UNSUPPORTED_GPU:
        return "WARP_ERR_UNSUPPORTED_GPU";
    case WARP_ERR_OUT_OF_MEMORY:
        return "WARP_ERR_OUT_OF_MEMORY";
    case WARP_REFUSED_CAPACITY:
        return "WARP_REFUSED_CAPACITY";
    case WARP_ERR_INTERNAL:
        return "WARP_ERR_INTERNAL";
    case WARP_ERR_NOT_FOUND:
        return "WARP_ERR_NOT_FOUND";
    case WARP_ERR_UNSUPPORTED:
        return "WARP_ERR_UNSUPPORTED";
    case WARP_ERR_CANCELLED:
        return "WARP_ERR_CANCELLED";
    case WARP_ERR_GRAMMAR:
        return "WARP_ERR_GRAMMAR";
    case WARP_ERR_BUSY:
        return "WARP_ERR_BUSY";
    case WARP_ERR_IO:
        return "WARP_ERR_IO";
    case WARP_ERR_FORMAT:
        return "WARP_ERR_FORMAT";
    case WARP_ERR_INVALID_HANDLE:
        return "WARP_ERR_INVALID_HANDLE";
    default:
        return "WARP_ERR_UNKNOWN";
    }
}

warp_status_t warp_engine_metrics(warp_engine_t* engine,
                                  warp_engine_metrics_t* out_metrics) noexcept {
    return warp::core::ffi_guard([engine, out_metrics] {
        if (out_metrics == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }
        if (out_metrics->struct_size != sizeof(warp_engine_metrics_t)) {
            return WARP_ERR_STRUCT_SIZE;
        }
        if (engine == nullptr || engine->impl == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }
        return engine->impl->metrics(*out_metrics);
    });
}

warp_status_t warp_cache_clear(warp_engine_t* engine, const char* model_id) noexcept {
    return warp::core::ffi_guard([engine, model_id] {
        if (model_id != nullptr && model_id[0] == '\0') {
            return WARP_ERR_INVALID_ARG;
        }
        if (engine == nullptr || engine->impl == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }
        return engine->impl->cache_clear(model_id);
    });
}

} // extern "C"
