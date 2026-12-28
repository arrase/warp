#pragma once

#include "gemma4_12b_engine.hpp"
#include "gemma4_12b_weights.hpp"

#include "warp/result.hpp"
#include "warp/scheduler/model_backend.hpp"
#include "warp/scheduler/scheduler_types.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace warp::models::gemma4_12b {

class Gemma4_12bBackend final : public scheduler::PipeAModelBackend {
  public:
    [[nodiscard]] static Result<std::unique_ptr<Gemma4_12bBackend>>
    create(const Gemma4_12bOptions& options);

    ~Gemma4_12bBackend() noexcept override;

    Gemma4_12bBackend(const Gemma4_12bBackend&) = delete;
    Gemma4_12bBackend& operator=(const Gemma4_12bBackend&) = delete;
    Gemma4_12bBackend(Gemma4_12bBackend&&) = delete;
    Gemma4_12bBackend& operator=(Gemma4_12bBackend&&) = delete;

    [[nodiscard]] const scheduler::EngineModelInfo& model_info() const noexcept override {
        return weights_->model_info();
    }
    [[nodiscard]] const sampling::ReasoningDialect& dialect() const noexcept override {
        return weights_->config().dialect;
    }
    [[nodiscard]] const WarpVocabTable& vocab_table() const noexcept override {
        return weights_->vocab();
    }
    [[nodiscard]] scheduler::BackendAttnGeometry attn_geometry() const noexcept override;
    [[nodiscard]] scheduler::BackendRuntimeRefs runtime_refs() noexcept override;
    [[nodiscard]] scheduler::BackendOutputBuffers output_buffers() noexcept override;
    [[nodiscard]] scheduler::BackendMemoryStats memory_stats() const noexcept override;
    [[nodiscard]] scheduler::VisionCapabilities vision_capabilities() const noexcept override;
    [[nodiscard]] scheduler::AudioCapabilities audio_capabilities() const noexcept override;
    [[nodiscard]] std::vector<std::pair<int32_t, int32_t>>
    suffix_drafter_ignored_token_ranges() const override;
    [[nodiscard]] warp_status_t
    encode_request_media(uint64_t request_id, std::span<const scheduler::MediaSpanDesc> media_spans,
                         scheduler::VisionMetrics& metrics_out, cudaStream_t stream) override;
    void release_request_media(uint64_t request_id) noexcept override;

    [[nodiscard]] warp_status_t prepare_for_capture(int max_decode_rows, int max_kv_len,
                                                    cudaStream_t stream) override;

    [[nodiscard]] int num_transformer_layers() const noexcept override {
        return weights_->config().dims.num_hidden_layers;
    }

    [[nodiscard]] warp_status_t forward_prefill_chunk(const scheduler::PrefillRunArgs& args,
                                                      uint16_t* d_final_norm_bf16_out,
                                                      bool compute_all_norm_rows,
                                                      cudaStream_t stream) override;

    [[nodiscard]] warp_status_t forward_prefill_chunk_layers(const scheduler::PrefillRunArgs& args,
                                                             int layer_begin, int layer_end,
                                                             bool run_embed, bool run_final_norm,
                                                             uint16_t* d_final_norm_bf16_out,
                                                             bool compute_all_norm_rows,
                                                             cudaStream_t stream) override;

    [[nodiscard]] warp_status_t forward_decode_batch(const scheduler::DecodeRunArgs& args,
                                                     float* d_logits_out,
                                                     cudaStream_t stream) override;

    [[nodiscard]] warp_status_t forward_decode_batch_layers(const scheduler::DecodeRunArgs& args,
                                                            int layer_begin, int layer_end,
                                                            bool run_embed, bool run_final_norm,
                                                            float* d_logits_out,
                                                            cudaStream_t stream) override;

    [[nodiscard]] warp_status_t forward_lm_head_rows(const uint16_t* d_norm_bf16, int64_t rows,
                                                     float* d_logits_f32_out,
                                                     cudaStream_t stream) override;

    [[nodiscard]] int lm_head_vocab_slices() const noexcept override {
        return weights_->lm_head_vocab_slices();
    }

    [[nodiscard]] warp_status_t forward_lm_head_rows_slice(const uint16_t* d_norm_bf16,
                                                           int64_t rows, int slice_idx,
                                                           float* d_logits_f32_out,
                                                           cudaStream_t stream) override;

    [[nodiscard]] warp_status_t reconfigure(const scheduler::SchedulerConfig& new_cfg,
                                            size_t new_swa_max_pages,
                                            size_t new_global_max_pages) override;
    [[nodiscard]] std::vector<VirtualArena*> weight_arenas() override {
        return weights_->weight_arenas();
    }
    void invalidate_graphs() noexcept override {
        if (auto* d = weights_->drafter(); d != nullptr) {
            d->invalidate_graphs();
        }
    }
    void on_weights_parked() noexcept override {
        weights_parked_ = true;
        active_media_request_id_.reset();
        encoded_media_scatters_.clear();
        d_active_media_embeds_ = nullptr;
        active_media_uses_arena_ = false;
        VirtualArena& emb_arena = weights_->media_embed_arena();
        if (emb_arena.valid() && emb_arena.mapped_pages() > 0U) {
            (void)emb_arena.unmap_range(0U, emb_arena.mapped_pages());
        }
        if (auto* d = weights_->drafter(); d != nullptr && d->is_ready()) {
            drafter_was_enabled_before_park_ = true;
            (void)d->set_enabled(false);
        }
    }
    [[nodiscard]] warp_status_t on_weights_reactivated() noexcept override {
        if (const warp_status_t st = weights_->on_weights_reactivated(); st != WARP_OK) {
            return st;
        }
        if (drafter_was_enabled_before_park_) {
            if (auto* d = weights_->drafter(); d != nullptr) {
                if (const warp_status_t st = d->set_enabled(true); st != WARP_OK) {
                    weights_->unmap_unified_for_rollback();
                    return st;
                }
            }
        }
        drafter_was_enabled_before_park_ = false;
        weights_parked_ = false;
        return WARP_OK;
    }
    [[nodiscard]] scheduler::TargetFrozenKvViews target_frozen_kv_views() const noexcept override {
        return weights_->target_frozen_kv_views();
    }
    [[nodiscard]] speculative::NeuralDrafter* neural_drafter() noexcept override {
        return weights_->drafter();
    }

  private:
    struct PrivateTag {};

  public:
    Gemma4_12bBackend(PrivateTag, std::unique_ptr<Gemma4_12bWeights> weights) noexcept
        : weights_(std::move(weights)) {}

  private:
    [[nodiscard]] warp_status_t init_multimodal_resources();
    [[nodiscard]] warp_status_t alloc_scratch_buffers(const scheduler::SchedulerConfig& cfg);

    std::unique_ptr<Gemma4_12bWeights> weights_;
    scheduler::SchedulerConfig current_cfg_{};
    bool weights_parked_ = false;
    bool drafter_was_enabled_before_park_ = false;

    int max_chunk_tokens_ = 512;
    int max_decode_rows_ = 4;
    int max_logits_rows_ = 16;
    int64_t max_w4a16_m_ = 16;
    int max_context_tokens_ = 32768;
    bool attn_prepared_ = false;
    int64_t prepared_w4a16_m_ = 0;

    // Fixed-VA buffers allocated once inside VA_Scratch (zero runtime aliasing).
    float* d_residual_ = nullptr;
    __nv_bfloat16* d_norm_bf16_ = nullptr;
    __nv_bfloat16* d_qkv_ = nullptr;
    __nv_bfloat16* d_q_rot_ = nullptr;
    __nv_bfloat16* d_attn_out_ = nullptr;
    __nv_bfloat16* d_o_out_ = nullptr;
    __nv_bfloat16* d_gate_up_ = nullptr;
    __nv_bfloat16* d_geglu_bf16_ = nullptr;
    int8_t* d_q8_codes_ = nullptr;
    float* d_q8_scales_ = nullptr;
    void* d_w4a16_scratch_ = nullptr;
    size_t d_w4a16_scratch_bytes_ = 0U;
    void* d_attn_split_scratch_ = nullptr;
    size_t d_attn_split_scratch_bytes_ = 0U;
    uint8_t* d_lm_mxfp8_codes_ = nullptr;
    uint8_t* d_lm_mxfp8_scales_ = nullptr;
    float* d_decode_logits_ = nullptr;
    const uint16_t* last_decode_norm_in_ = nullptr;

    // VA_Scratch partitioning for UnifiedEmbedder transient scratch & single-chunk media outputs.
    std::byte* d_unified_scratch_base_ = nullptr;
    size_t d_unified_scratch_prefix_bytes_ = 0U;
    size_t d_unified_scratch_full_bytes_ = 0U;
    __nv_bfloat16* d_media_scratch_out_ = nullptr;
    size_t d_media_scratch_out_bytes_ = 0U;

    // Multimodal synchronization & host-pinned bidir span staging (cudaHostAlloc -> 0 B drift).
    attn::AttnBidirSpan* h_bidir_spans_pinned_ = nullptr;
    cudaEvent_t ev_vision_dma_done_ = nullptr;
    cudaEvent_t ev_audio_dma_done_ = nullptr;
    cudaEvent_t ev_scratch_ready_ = nullptr;

    // Active per-request multimodal scatter state.
    std::optional<uint64_t> active_media_request_id_;
    std::vector<scheduler::EncodedMediaScatter> encoded_media_scatters_;
    const __nv_bfloat16* d_active_media_embeds_ = nullptr;
    bool active_media_uses_arena_ = false;
};

} // namespace warp::models::gemma4_12b
