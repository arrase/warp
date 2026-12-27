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
#include <vector>

namespace warp::models::gemma4_12b {

class Gemma4_12bBackend final : public scheduler::PipeAModelBackend {
  public:
    [[nodiscard]] static Result<std::unique_ptr<Gemma4_12bBackend>>
    create(const Gemma4_12bOptions& options);

    ~Gemma4_12bBackend() noexcept override = default;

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
    [[nodiscard]] int num_swa_layers() const noexcept override {
        return weights_->config().num_swa_layers;
    }
    [[nodiscard]] int num_global_layers() const noexcept override {
        return weights_->config().num_global_layers;
    }
    [[nodiscard]] const attn::AttnLayerConfig& swa_attn_config() const noexcept override {
        return weights_->swa_attn_cfg();
    }
    [[nodiscard]] const attn::AttnLayerConfig& global_attn_config() const noexcept override {
        return weights_->global_attn_cfg();
    }
    [[nodiscard]] KvArena& swa_kv_arena() noexcept override { return weights_->swa_kv_arena(); }
    [[nodiscard]] KvArena& global_kv_arena() noexcept override {
        return weights_->global_kv_arena();
    }
    [[nodiscard]] ScratchArena& scratch_arena() noexcept override {
        return weights_->scratch_arena();
    }
    [[nodiscard]] PhysicalPageReservoir& reservoir() noexcept override {
        return weights_->reservoir();
    }
    [[nodiscard]] StreamQuiescer& quiescer() noexcept override { return weights_->quiescer(); }
    [[nodiscard]] CudaGraphsPoolBudget& graphs_budget() noexcept override {
        return weights_->graphs_budget();
    }
    [[nodiscard]] const warp_prober_result_t& prober_result() const noexcept override {
        return weights_->prober_result();
    }
    [[nodiscard]] float final_logit_softcap() const noexcept override {
        return weights_->config().final_logit_softcapping;
    }
    [[nodiscard]] bool supports_full_resident_graphs() const noexcept override { return true; }
    [[nodiscard]] float* d_decode_logits_buffer() noexcept override { return d_decode_logits_; }
    [[nodiscard]] int max_logits_rows() const noexcept override { return max_logits_rows_; }
    [[nodiscard]] uint16_t* d_prefill_norm_buffer() noexcept override {
        return reinterpret_cast<uint16_t*>(d_norm_bf16_);
    }

    [[nodiscard]] warp_status_t prepare_for_capture(int max_decode_rows, int max_kv_len,
                                                    cudaStream_t stream) override;

    [[nodiscard]] warp_status_t forward_prefill_chunk(const scheduler::PrefillRunArgs& args,
                                                      uint16_t* d_final_norm_bf16_out,
                                                      bool compute_all_norm_rows,
                                                      cudaStream_t stream) override;

    [[nodiscard]] warp_status_t forward_decode_batch(const scheduler::DecodeRunArgs& args,
                                                     float* d_logits_out,
                                                     cudaStream_t stream) override;

    [[nodiscard]] warp_status_t forward_lm_head_rows(const uint16_t* d_norm_bf16, int64_t rows,
                                                     float* d_logits_f32_out,
                                                     cudaStream_t stream) override;

    [[nodiscard]] warp_status_t reconfigure(const scheduler::SchedulerConfig& new_cfg,
                                            size_t new_swa_max_pages,
                                            size_t new_global_max_pages) override;
    [[nodiscard]] std::vector<VirtualArena*> weight_arenas() override {
        return weights_->weight_arenas();
    }
    [[nodiscard]] uint64_t persistent_scratch_bytes() const noexcept override {
        return weights_->persistent_scratch_bytes();
    }
    void invalidate_graphs() noexcept override {
        if (auto* d = weights_->drafter(); d != nullptr) {
            d->invalidate_graphs();
        }
    }
    void on_weights_parked() noexcept override {
        weights_parked_ = true;
        if (auto* d = weights_->drafter(); d != nullptr && d->is_ready()) {
            drafter_was_enabled_before_park_ = true;
            (void)d->set_enabled(false);
        }
    }
    [[nodiscard]] warp_status_t on_weights_reactivated() noexcept override {
        if (drafter_was_enabled_before_park_) {
            if (auto* d = weights_->drafter(); d != nullptr) {
                if (const warp_status_t st = d->set_enabled(true); st != WARP_OK) {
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
    [[nodiscard]] uint64_t vram_drafter_bytes() const noexcept override {
        return (weights_->drafter() != nullptr) ? weights_->drafter()->vram_bytes() : 0ULL;
    }

  private:
    struct PrivateTag {};

  public:
    Gemma4_12bBackend(PrivateTag, std::unique_ptr<Gemma4_12bWeights> weights) noexcept
        : weights_(std::move(weights)) {}

  private:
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
};

} // namespace warp::models::gemma4_12b
