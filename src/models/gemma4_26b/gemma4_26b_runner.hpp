#pragma once

#include "gemma4_26b_weights.hpp"

#include "warp/kernels/cpu_moe.hpp"
#include "warp/result.hpp"
#include "warp/scheduler/model_backend.hpp"
#include "warp/scheduler/scheduler_types.hpp"
#include "warp/vmm_moe_arena.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace warp::speculative::mtp {
class Gemma4MtpDrafter;
} // namespace warp::speculative::mtp

namespace warp::models::gemma4_26b {

// Transient VA_Scratch stage budget breakdown (for runtime verification & diagnostics).
struct Gemma4_26bScratchBudget {
    uint64_t transient_capacity_bytes = 0ULL;
    uint64_t slab0_bytes = 0ULL;
    uint64_t stage1_attn_end_bytes = 0ULL;
    uint64_t stage2a_ffn_end_bytes = 0ULL;
    uint64_t stage2b_moe_end_bytes = 0ULL;
    uint64_t stage3_lm_head_end_bytes = 0ULL;
    uint64_t peak_bytes = 0ULL;
    uint64_t remaining_margin_bytes = 0ULL;
    size_t prefill_stream_batch_slots = 0U;
};

class Gemma4_26bBackend final : public scheduler::PipeAModelBackend {
  public:
    [[nodiscard]] static Result<std::unique_ptr<Gemma4_26bBackend>>
    create(const Gemma4_26bOptions& options);

    ~Gemma4_26bBackend() noexcept override;

    Gemma4_26bBackend(const Gemma4_26bBackend&) = delete;
    Gemma4_26bBackend& operator=(const Gemma4_26bBackend&) = delete;
    Gemma4_26bBackend(Gemma4_26bBackend&&) = delete;
    Gemma4_26bBackend& operator=(Gemma4_26bBackend&&) = delete;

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
    [[nodiscard]] bool supports_full_resident_graphs() const noexcept override {
        return !weights_->is_hybrid_elastic();
    }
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
    [[nodiscard]] std::vector<VirtualArena*> weight_arenas() override;
    [[nodiscard]] uint64_t persistent_scratch_bytes() const noexcept override {
        return weights_->persistent_scratch_bytes();
    }
    void invalidate_graphs() noexcept override;
    void on_weights_parked() noexcept override;
    [[nodiscard]] warp_status_t on_weights_reactivated() noexcept override;
    [[nodiscard]] scheduler::TargetFrozenKvViews target_frozen_kv_views() const noexcept override;
    [[nodiscard]] speculative::NeuralDrafter* neural_drafter() noexcept override;
    [[nodiscard]] warp_status_t on_slots_committed(int committed_tokens_total,
                                                   cudaStream_t stream) noexcept override;
    [[nodiscard]] MoeArena* moe_arena() noexcept override { return weights_->moe_arena(); }
    [[nodiscard]] uint64_t vram_moe_bytes() const noexcept override;
    [[nodiscard]] uint32_t moe_hot_experts() const noexcept override;
    [[nodiscard]] uint32_t moe_total_experts() const noexcept override;
    [[nodiscard]] uint64_t vram_drafter_bytes() const noexcept override;
    void fill_moe_metrics(scheduler::EngineMetrics& out) const noexcept override;

    // Diagnostics and debug trace hooks (callable from tests & benchmarks).
    void set_moe_trace_hooks(const Gemma4_26bMoeTraceHooks* hooks) noexcept {
        moe_trace_hooks_ = hooks;
    }
    [[nodiscard]] const Gemma4_26bScratchBudget& scratch_budget() const noexcept {
        return scratch_budget_;
    }
    [[nodiscard]] const Gemma4_26bWeights& weights() const noexcept { return *weights_; }
    [[nodiscard]] Gemma4_26bWeights& weights() noexcept { return *weights_; }

  private:
    struct PrivateTag {};

  public:
    Gemma4_26bBackend(PrivateTag, std::unique_ptr<Gemma4_26bWeights> weights) noexcept;

  private:
    [[nodiscard]] warp_status_t init_runtime_resources();
    [[nodiscard]] warp_status_t alloc_scratch_buffers(const scheduler::SchedulerConfig& cfg);

    // Phase 17 multimodal seam: embed gather factored outside the 30-layer transformer loop.
    [[nodiscard]] warp_status_t embed_gather_tokens(const int32_t* d_token_ids, int64_t rows,
                                                    cudaStream_t stream) noexcept;

    [[nodiscard]] warp_status_t
    forward_transformer_layers_prefill(const scheduler::PrefillRunArgs& args, bool use_w4a8,
                                       cudaStream_t stream);

    [[nodiscard]] warp_status_t
    forward_transformer_layers_decode_eager(const scheduler::DecodeRunArgs& args,
                                            cudaStream_t stream);

    [[nodiscard]] warp_status_t run_layer_ffn_entry(int layer_idx, int64_t rows, bool use_w4a8,
                                                    CublasLtRegime router_regime,
                                                    cudaStream_t stream);

    [[nodiscard]] warp_status_t run_layer_dense_mlp(int layer_idx, int64_t rows, bool use_w4a8,
                                                    cudaStream_t stream);

    [[nodiscard]] warp_status_t run_layer_moe_prefill_streaming(int layer_idx, int64_t rows,
                                                                cudaStream_t stream);

    [[nodiscard]] warp_status_t run_layer_moe_hybrid_ovl_e2(int layer_idx, int64_t rows,
                                                            cudaStream_t stream);

    [[nodiscard]] warp_status_t run_layer_ffn_exit(int layer_idx, int64_t rows, bool fuse_next_norm,
                                                   cudaStream_t stream);

    void drain_pending_moe_gpu_timing() const noexcept;

    // Teardown order: drafter -> CUDA events -> ExpertPool -> host IPC -> weights.
    std::unique_ptr<Gemma4_26bWeights> weights_;
    PinnedWarpArena host_ipc_pinned_;
    std::unique_ptr<kernels::ExpertPool> expert_pool_;
    std::unique_ptr<speculative::mtp::Gemma4MtpDrafter> drafter_;

    scheduler::SchedulerConfig current_cfg_{};
    const Gemma4_26bMoeTraceHooks* moe_trace_hooks_ = nullptr;
    Gemma4_26bScratchBudget scratch_budget_{};
    bool weights_parked_ = false;
    bool drafter_was_enabled_before_park_ = false;

    int max_chunk_tokens_ = 512;
    int max_decode_rows_ = 16;
    int max_logits_rows_ = 64;
    int64_t max_w4a16_m_ = 16;
    int max_context_tokens_ = 32768;
    bool attn_prepared_ = false;
    int64_t prepared_w4a16_m_ = 0;
    int64_t prepared_moe_m_ = 0;

    // Slab 0: cross-stage fixed-VA buffers in transient VA_Scratch.
    float* d_residual_f32_ = nullptr;
    __nv_bfloat16* d_norm_bf16_ = nullptr;
    __nv_bfloat16* d_branch_bf16_ = nullptr;

    // Stage 1 (Attention): aliased at stage_base.
    __nv_bfloat16* d_qkv_bf16_ = nullptr;
    __nv_bfloat16* d_q_rot_bf16_ = nullptr;
    __nv_bfloat16* d_attn_out_bf16_ = nullptr;
    int8_t* d_attn_q8_codes_ = nullptr;
    float* d_attn_q8_scales_ = nullptr;
    void* d_attn_w4a16_scratch_ = nullptr;
    size_t d_attn_w4a16_scratch_bytes_ = 0U;
    void* d_attn_split_scratch_ = nullptr;
    size_t d_attn_split_scratch_bytes_ = 0U;

    // Stage 2 (Parallel Dense MLP + MoE + Prefill Streaming): aliased at stage_base.
    __nv_bfloat16* d_pre_ffw2_bf16_ = nullptr;
    int32_t* d_topk_indices_ = nullptr;
    float* d_topk_weights_ = nullptr;
    __nv_bfloat16* d_moe_out_bf16_ = nullptr;
    float* d_moe_accum_f32_ = nullptr;

    // Sub-Stage 2A (Dense MLP + Router): aliased after Stage 2 common prefix.
    __nv_bfloat16* d_router_in_bf16_ = nullptr;
    __nv_bfloat16* d_gate_up_bf16_ = nullptr;
    __nv_bfloat16* d_geglu_bf16_ = nullptr;
    int8_t* d_ffn_q8_codes_ = nullptr;
    float* d_ffn_q8_scales_ = nullptr;
    void* d_ffn_w4a16_scratch_ = nullptr;
    size_t d_ffn_w4a16_scratch_bytes_ = 0U;
    void* d_router_scratch_ = nullptr;
    size_t d_router_scratch_bytes_ = 0U;

    // Sub-Stage 2B (MoE Dispatch + Double-Buffered Streaming): aliased with Sub-Stage 2A.
    void* d_moe_dispatch_scratch_ = nullptr;
    size_t d_moe_dispatch_scratch_bytes_ = 0U;
    MoePrefillStreamCoordinator prefill_stream_coord_;

    // Stage 3 (Post-L29 lm_head & Sampling): aliased at stage_base.
    float* d_decode_logits_ = nullptr;
    uint8_t* d_lm_mxfp8_codes_ = nullptr;
    uint8_t* d_lm_mxfp8_scales_ = nullptr;

    // PortableMapped Pinned Host IPC slices (0 B inside transient VA_Scratch).
    uint16_t* h_x_moe_bf16_host_ = nullptr;
    float* h_y_cpu_f32_host_ = nullptr;
    float* h_y_cpu_f32_dev_ = nullptr;
    kernels::CpuColdWorklist* h_worklist_host_ = nullptr;
    kernels::CpuColdWorklist* h_worklist_dev_ = nullptr;
    std::array<const void**, 2U> h_stream_ptrs_pinned_{nullptr, nullptr};
    uint32_t* h_online_counts_pinned_ = nullptr;

    // Synchronization & timing events.
    cudaEvent_t ev_cold_worklist_ready_ = nullptr;
    cudaEvent_t ev_stage2b_ready_ = nullptr;
    std::array<cudaEvent_t, 2U> ev_bank_ready_{nullptr, nullptr};
    std::array<cudaEvent_t, 2U> ev_bank_done_{nullptr, nullptr};
    std::array<bool, 2U> bank_used_{false, false};
    std::vector<cudaEvent_t> ev_moe_start_;
    std::vector<cudaEvent_t> ev_moe_end_;
    mutable int pending_moe_timing_layers_ = 0;

    // Telemetry accumulators & online promotion tracking.
    bool online_counts_dirty_ = false;
    mutable uint64_t moe_gpu_time_us_ = 0ULL;
    uint64_t moe_cpu_time_us_ = 0ULL;
    uint64_t moe_cold_experts_total_ = 0ULL;
};

[[nodiscard]] Result<std::unique_ptr<scheduler::PipeAEngineFacade>>
create_gemma4_26b_engine(const Gemma4_26bOptions& options,
                         const scheduler::RunnerTraceHooks* trace_hooks = nullptr);

} // namespace warp::models::gemma4_26b
