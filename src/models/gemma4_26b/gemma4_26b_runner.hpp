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
#include <optional>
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

    // Execution and MoE commit entry points.
    [[nodiscard]] int num_transformer_layers() const noexcept override {
        return weights_->meta().config.dims.num_hidden_layers;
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

    [[nodiscard]] warp_status_t on_slots_committed(int committed_tokens_total,
                                                   cudaStream_t stream) noexcept override;

    [[nodiscard]] warp_status_t forward_lm_head_rows(const uint16_t* d_norm_bf16, int64_t rows,
                                                     float* d_logits_f32_out,
                                                     cudaStream_t stream) override;

    [[nodiscard]] int lm_head_vocab_slices() const noexcept override {
        return weights_->meta().lm_head_vocab_slices;
    }

    [[nodiscard]] warp_status_t forward_lm_head_rows_slice(const uint16_t* d_norm_bf16,
                                                           int64_t rows, int slice_idx,
                                                           float* d_logits_f32_out,
                                                           cudaStream_t stream) override;

    [[nodiscard]] warp_status_t prepare_for_capture(int max_decode_rows, int max_kv_len,
                                                    cudaStream_t stream) override;

    // Memory, MoE arenas, and residency lifecycle.
    [[nodiscard]] MoeArena* moe_arena() noexcept override {
        return weights_->moe().moe_arena.get();
    }
    [[nodiscard]] size_t restore_borrowed_moe_pages(size_t max_pages) override {
        return weights_->restore_borrowed_moe_pages(max_pages);
    }
    [[nodiscard]] scheduler::VisionCapabilities vision_capabilities() const noexcept override {
        return scheduler::VisionCapabilities{
            .supported = weights_->vision_enabled(),
            .has_weights = weights_->has_vision_weights(),
            .active_mode = weights_->vision().mode,
        };
    }
    [[nodiscard]] std::vector<std::pair<int32_t, int32_t>>
    suffix_drafter_ignored_token_ranges() const override;
    [[nodiscard]] warp_status_t
    encode_request_media(uint64_t request_id, std::span<const scheduler::MediaSpanDesc> media_spans,
                         scheduler::VisionMetrics& metrics_out, cudaStream_t stream) override;
    void release_request_media(uint64_t request_id) noexcept override;
    [[nodiscard]] scheduler::BackendMemoryStats memory_stats() const noexcept override;
    void fill_moe_metrics(scheduler::EngineMetrics& out) const noexcept override;
    [[nodiscard]] warp_status_t reconfigure(const scheduler::SchedulerConfig& new_cfg,
                                            size_t new_swa_max_pages,
                                            size_t new_global_max_pages) override;
    [[nodiscard]] std::vector<VirtualArena*> weight_arenas() override;
    void invalidate_graphs() noexcept override;
    void on_weights_parked() noexcept override;
    [[nodiscard]] warp_status_t on_weights_reactivated() noexcept override;

    // Model metadata, attention geometry, runtime references, and speculative views.
    [[nodiscard]] scheduler::BackendAttnGeometry attn_geometry() const noexcept override;
    [[nodiscard]] scheduler::BackendRuntimeRefs runtime_refs() noexcept override;
    [[nodiscard]] scheduler::BackendOutputBuffers output_buffers() noexcept override;
    [[nodiscard]] scheduler::TargetFrozenKvViews target_frozen_kv_views() const noexcept override;
    [[nodiscard]] speculative::NeuralDrafter* neural_drafter() noexcept override;
    [[nodiscard]] const scheduler::EngineModelInfo& model_info() const noexcept override {
        return weights_->meta().model_info;
    }
    [[nodiscard]] const sampling::ReasoningDialect& dialect() const noexcept override {
        return weights_->meta().config.dialect;
    }
    [[nodiscard]] const WarpVocabTable& vocab_table() const noexcept override {
        return weights_->meta().vocab;
    }

    // Diagnostics access (callable from tests & benchmarks).
    [[nodiscard]] Gemma4_26bWeights& weights() noexcept { return *weights_; }

  private:
    struct PrivateTag {};

  public:
    Gemma4_26bBackend(PrivateTag, std::unique_ptr<Gemma4_26bWeights> weights) noexcept;

  private:
    friend struct Gemma4_26bBackendOps;

    struct RuntimeLimits {
        int64_t max_w4a16_m = 16;
        int64_t prepared_w4a16_m = 0;
        int64_t prepared_moe_m = 0;
        int max_chunk_tokens = 512;
        int max_decode_rows = 16;
        int max_logits_rows = 64;
        int max_context_tokens = 32768;
        bool attn_prepared = false;
    };

    // Slab 0 (cross-stage fixed-VA) + Stage 3 (Post-L29 lm_head & sampling).
    struct CoreScratch {
        float* d_residual_f32 = nullptr;
        __nv_bfloat16* d_norm_bf16 = nullptr;
        __nv_bfloat16* d_branch_bf16 = nullptr;
        float* d_decode_logits = nullptr;
        uint8_t* d_lm_mxfp8_codes = nullptr;
        uint8_t* d_lm_mxfp8_scales = nullptr;
    };

    // Stage 1 (Attention): aliased at stage_base.
    struct AttnScratch {
        __nv_bfloat16* d_qkv_bf16 = nullptr;
        __nv_bfloat16* d_q_rot_bf16 = nullptr;
        __nv_bfloat16* d_attn_out_bf16 = nullptr;
        int8_t* d_attn_q8_codes = nullptr;
        float* d_attn_q8_scales = nullptr;
        std::byte* d_attn_w4a16_scratch = nullptr;
        size_t d_attn_w4a16_scratch_bytes = 0U;
        std::byte* d_attn_split_scratch = nullptr;
        size_t d_attn_split_scratch_bytes = 0U;
    };

    // Stage 2 (Parallel Dense MLP + Router + MoE Dispatch & Double-Buffered Streaming).
    struct FfnMoeScratch {
        __nv_bfloat16* d_pre_ffw2_bf16 = nullptr;
        int32_t* d_topk_indices = nullptr;
        float* d_topk_weights = nullptr;
        __nv_bfloat16* d_moe_out_bf16 = nullptr;
        float* d_moe_accum_f32 = nullptr;
        __nv_bfloat16* d_router_in_bf16 = nullptr;
        __nv_bfloat16* d_gate_up_bf16 = nullptr;
        __nv_bfloat16* d_geglu_bf16 = nullptr;
        int8_t* d_ffn_q8_codes = nullptr;
        float* d_ffn_q8_scales = nullptr;
        std::byte* d_ffn_w4a16_scratch = nullptr;
        size_t d_ffn_w4a16_scratch_bytes = 0U;
        std::byte* d_router_scratch = nullptr;
        size_t d_router_scratch_bytes = 0U;
        std::byte* d_moe_dispatch_scratch = nullptr;
        size_t d_moe_dispatch_scratch_bytes = 0U;
        MoePrefillStreamCoordinator prefill_stream_coord;
    };

    struct ScratchBuffers {
        CoreScratch core{};
        AttnScratch attn{};
        FfnMoeScratch ffn_moe{};
    };

    // PortableMapped Pinned Host IPC slices (0 B inside transient VA_Scratch).
    struct HostIpcBuffers {
        uint16_t* h_x_moe_bf16_host = nullptr;
        float* h_y_cpu_f32_host = nullptr;
        float* h_y_cpu_f32_dev = nullptr;
        kernels::CpuColdWorklist* h_worklist_host = nullptr;
        kernels::CpuColdWorklist* h_worklist_dev = nullptr;
        std::array<const void**, 2U> h_stream_ptrs_pinned{nullptr, nullptr};
        uint32_t* h_online_counts_pinned = nullptr;
        attn::AttnBidirSpan* h_bidir_spans_pinned = nullptr;
    };

    // Synchronization & timing events.
    struct SyncEvents {
        cudaEvent_t ev_cold_worklist_ready = nullptr;
        cudaEvent_t ev_stage2b_ready = nullptr;
        cudaEvent_t ev_rgb8_dma_done = nullptr;
        std::array<cudaEvent_t, 2U> ev_bank_ready{nullptr, nullptr};
        std::array<cudaEvent_t, 2U> ev_bank_done{nullptr, nullptr};
        std::vector<cudaEvent_t> ev_moe_start;
        std::vector<cudaEvent_t> ev_moe_end;
        std::array<bool, 2U> bank_used{false, false};
    };

    // Telemetry accumulators & online promotion tracking.
    struct MoeTelemetry {
        uint64_t moe_cpu_time_us = 0ULL;
        uint64_t moe_cold_experts_total = 0ULL;
        bool online_counts_dirty = false;
    };

    // Teardown order: drafter -> CUDA events -> ExpertPool -> host IPC -> weights.
    std::unique_ptr<Gemma4_26bWeights> weights_;
    PinnedWarpArena host_ipc_pinned_;
    std::unique_ptr<kernels::ExpertPool> expert_pool_;
    std::unique_ptr<speculative::mtp::Gemma4MtpDrafter> drafter_;

    scheduler::SchedulerConfig current_cfg_{};
    const Gemma4_26bMoeTraceHooks* moe_trace_hooks_ = nullptr;
    Gemma4_26bScratchBudget scratch_budget_{};
    RuntimeLimits limits_{};
    ScratchBuffers scratch_{};
    HostIpcBuffers host_ipc_{};
    SyncEvents events_{};
    MoeTelemetry telemetry_{};
    mutable uint64_t moe_gpu_time_us_ = 0ULL;
    mutable int pending_moe_timing_layers_ = 0;
    std::optional<uint64_t> active_media_request_id_;
    std::vector<scheduler::EncodedMediaScatter> encoded_media_scatters_;
    bool weights_parked_ = false;
    bool drafter_was_enabled_before_park_ = false;
};

void set_moe_trace_hooks(Gemma4_26bBackend& backend, const Gemma4_26bMoeTraceHooks* hooks) noexcept;
[[nodiscard]] const Gemma4_26bScratchBudget&
scratch_budget(const Gemma4_26bBackend& backend) noexcept;

[[nodiscard]] Result<std::unique_ptr<scheduler::PipeAEngineFacade>>
create_gemma4_26b_engine(const Gemma4_26bOptions& options,
                         const scheduler::RunnerTraceHooks* trace_hooks = nullptr);

} // namespace warp::models::gemma4_26b
