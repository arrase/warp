#pragma once

#include "qwen4_35b_engine.hpp"
#include "qwen4_35b_mrope.hpp"
#include "qwen4_35b_snapshot_cache.hpp"
#include "qwen4_35b_weights.hpp"
#include "warp/hc/hc_types.hpp"
#include "warp/kernels/cpu_moe.hpp"
#include "warp/kernels/moe_gemm.hpp"
#include "warp/pinned_host_memory.hpp"
#include "warp/ple/ple_host.hpp"
#include "warp/result.hpp"
#include "warp/scheduler/model_backend.hpp"
#include "warp/scheduler/scheduler_types.hpp"
#include "warp/vmm_moe_arena.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace warp::speculative_dflash2 {
class DFlash2Drafter;
} // namespace warp::speculative_dflash2

namespace warp::models::qwen4_35b {

// Phase 23 DFlash target-view accessor exposed directly by Qwen4_35bBackend.
struct Qwen4TargetViews {
    const uint8_t* d_lm_head_fp8 = nullptr;
    const float* d_lm_head_scale_inv = nullptr;
    const __nv_bfloat16* d_embed_tokens_bf16 = nullptr;
    bool embed_is_uva = false;
    int32_t vocab_size = 0;
    int32_t hidden_size = 0;
    std::byte* layer_tap_va = nullptr;
    hc::LayerTapConfig layer_tap_cfg{};
};

struct Qwen4_35bScratchBudget {
    uint64_t transient_capacity_bytes = 0ULL;
    uint64_t slab0_bytes = 0ULL;
    uint64_t stage1_hc_ple_end_bytes = 0ULL;
    uint64_t stage1_gdn_end_bytes = 0ULL;
    uint64_t stage1_qsa_end_bytes = 0ULL;
    uint64_t stage2_moe_end_bytes = 0ULL;
    uint64_t stage3_lm_head_end_bytes = 0ULL;
    uint64_t peak_bytes = 0ULL;
    uint64_t remaining_margin_bytes = 0ULL;
    uint32_t prefill_stream_batch_slots = 0U;
};

struct Qwen4_35bBackendOps;

class Qwen4_35bBackend final : public scheduler::PipeAModelBackend {
  public:
    [[nodiscard]] static Result<std::unique_ptr<Qwen4_35bBackend>>
    create(const Qwen4_35bOptions& options);

    ~Qwen4_35bBackend() noexcept override;

    Qwen4_35bBackend(const Qwen4_35bBackend&) = delete;
    Qwen4_35bBackend& operator=(const Qwen4_35bBackend&) = delete;
    Qwen4_35bBackend(Qwen4_35bBackend&&) = delete;
    Qwen4_35bBackend& operator=(Qwen4_35bBackend&&) = delete;

    // Lifecycle & residency control.
    [[nodiscard]] warp_status_t reconfigure(const scheduler::SchedulerConfig& new_cfg,
                                            size_t new_swa_max_pages,
                                            size_t new_global_max_pages) override;
    [[nodiscard]] warp_status_t prepare_for_capture(int max_decode_rows, int max_kv_len,
                                                    cudaStream_t stream) override;
    void invalidate_graphs() noexcept override;
    void on_weights_parked() noexcept override;
    [[nodiscard]] warp_status_t on_weights_reactivated() noexcept override;

    // Recurrent prefix hooks, arenas, and metrics.
    [[nodiscard]] scheduler::RecurrentPrefixHooks* recurrent_prefix_hooks() noexcept override {
        return &recurrent_hooks_;
    }
    [[nodiscard]] scheduler::EngineArenaHandles arena_handles() noexcept override {
        return scheduler::EngineArenaHandles{
            .moe_arena = weights_->moe().moe_arena.get(),
            .gdn_state_pool = &weights_->recurrent().gdn_pool,
        };
    }
    [[nodiscard]] size_t restore_borrowed_moe_pages(size_t max_pages) override {
        return weights_->restore_borrowed_moe_pages(max_pages);
    }
    [[nodiscard]] std::vector<VirtualArena*> weight_arenas() override {
        return weights_->weight_arenas();
    }
    [[nodiscard]] scheduler::BackendMemoryStats memory_stats() const noexcept override;
    void fill_backend_metrics(scheduler::EngineMetrics& out) const noexcept override;

    // Forward execution & slot commit entry points.
    [[nodiscard]] warp_status_t forward_decode_batch(const scheduler::DecodeRunArgs& args,
                                                     float* d_logits_out,
                                                     cudaStream_t stream) override;
    [[nodiscard]] warp_status_t forward_prefill_chunk(const scheduler::PrefillRunArgs& args,
                                                      uint16_t* d_final_norm_bf16_out,
                                                      bool compute_all_norm_rows,
                                                      cudaStream_t stream) override;
    [[nodiscard]] warp_status_t
    on_slots_committed(std::span<const scheduler::SlotCommitDesc> commits,
                       cudaStream_t stream) noexcept override;
    [[nodiscard]] warp_status_t forward_lm_head_rows_slice(const uint16_t* d_norm_bf16,
                                                           int64_t rows, int slice_idx,
                                                           float* d_logits_f32_out,
                                                           cudaStream_t stream) override;
    [[nodiscard]] warp_status_t forward_lm_head_rows(const uint16_t* d_norm_bf16, int64_t rows,
                                                     float* d_logits_f32_out,
                                                     cudaStream_t stream) override;

    // Multimodal vision hooks.
    [[nodiscard]] scheduler::BackendMediaInfo media_info() const noexcept override;
    [[nodiscard]] warp_status_t
    encode_request_media(uint64_t request_id, std::span<const scheduler::MediaSpanDesc> media_spans,
                         scheduler::VisionMetrics& metrics_out, cudaStream_t stream) override;
    void release_request_media(uint64_t request_id) noexcept override;

    // Model metadata, attention geometry, runtime references, and Phase 23 DFlash diagnostics.
    [[nodiscard]] scheduler::BackendAttnGeometry attn_geometry() const noexcept override;
    [[nodiscard]] scheduler::BackendRuntimeRefs runtime_refs() noexcept override;
    [[nodiscard]] scheduler::BackendOutputBuffers output_buffers() noexcept override;
    [[nodiscard]] speculative::NeuralDrafter* neural_drafter() noexcept override;
    [[nodiscard]] speculative_dflash2::DFlash2Drafter* dflash2_drafter() noexcept {
        return drafter_.get();
    }
    [[nodiscard]] const scheduler::EngineModelInfo& model_info() const noexcept override {
        return weights_->meta().model_info;
    }
    [[nodiscard]] const sampling::ReasoningDialect& dialect() const noexcept override {
        return weights_->meta().config.dialect;
    }
    [[nodiscard]] const WarpVocabTable& vocab_table() const noexcept override {
        return weights_->meta().vocab;
    }
    [[nodiscard]] Qwen4TargetViews target_views() const noexcept;
    [[nodiscard]] const Qwen4_35bScratchBudget& scratch_budget() const noexcept {
        return scratch_budget_;
    }
    [[nodiscard]] const Qwen4_35bWeights& weights() const noexcept { return *weights_; }
    void set_qwen_trace_hooks(const Qwen4_35bTraceHooks* hooks) noexcept {
        qwen_trace_hooks_ = hooks;
    }

  private:
    friend struct Qwen4_35bBackendOps;

    class RecurrentHooks final : public scheduler::RecurrentPrefixHooks {
      public:
        explicit RecurrentHooks(Qwen4_35bBackend& owner) noexcept : owner_(owner) {}

        [[nodiscard]] warp_status_t on_slot_allocated(size_t slot_idx, uint64_t request_id,
                                                      cudaStream_t stream) noexcept override;
        void on_slot_released(size_t slot_idx, uint64_t request_id) noexcept override;
        [[nodiscard]] warp_status_t on_prefix_hit_restore(size_t slot_idx,
                                                          scheduler::PrefixHash key, int hit_tokens,
                                                          int32_t& out_mrope_delta,
                                                          cudaStream_t stream) noexcept override;
        [[nodiscard]] warp_status_t
        on_prefix_publish_snapshot(size_t slot_idx, scheduler::PrefixHash key, int published_tokens,
                                   int32_t mrope_delta, cudaStream_t stream) noexcept override;
        [[nodiscard]] bool has_prefix_snapshot(scheduler::PrefixHash key) const noexcept override;
        void on_prefix_snapshot_evicted(scheduler::PrefixHash key) noexcept override;
        void clear_cache() noexcept override;

      private:
        Qwen4_35bBackend& owner_;
    };

    struct PrivateTag {};

    struct Limits {
        int max_batch = 0;
        int max_chunk_tokens = 0;
        int max_decode_rows = 0;
        int max_rows = 0;
        int max_logits_rows = 0;
        int max_context_tokens = 0;
        bool enable_prefix_cache = true;
    };

    struct ScratchCore {
        __nv_bfloat16* d_streams = nullptr;      // [max_rows, 8192]
        __nv_bfloat16* d_block_in = nullptr;     // [max_rows, 2048]
        __nv_bfloat16* d_sublayer_out = nullptr; // [max_rows, 2048]
        float* d_inject_w = nullptr;             // [max_rows, 4]
        __nv_bfloat16* d_final_hidden = nullptr; // [max_rows, 2048]
        float* d_mrope_cos = nullptr;            // [max_rows, 32]
        float* d_mrope_sin = nullptr;            // [max_rows, 32]
        int32_t* d_logical_pos = nullptr;        // [max_rows]
        int32_t* d_positions_3d = nullptr;       // [3 * max_rows]
        std::byte* d_step_meta = nullptr;        // per-step pointer/cu_seqlen staging
        size_t step_meta_bytes = 0U;

        // Stage 3 (lm_head)
        float* d_decode_logits = nullptr;
        uint8_t* d_lm_act_fp8 = nullptr;
        float* d_lm_act_scale = nullptr;
        void* d_lm_act_amax = nullptr;
    };

    struct ScratchHcPle {
        void* d_hc_scratch = nullptr;
        size_t hc_scratch_bytes = 0U;
        void* d_ple_scratch = nullptr;
        size_t ple_scratch_bytes = 0U;
        void* d_fp8_w8a16_scratch = nullptr;
        size_t fp8_w8a16_scratch_bytes = 0U;
        __nv_bfloat16* d_ple_delta = nullptr; // [max_rows, 8192] for trace hook
    };

    struct ScratchSeqMixer {
        uint8_t* d_act_fp8 = nullptr;
        float* d_act_scale = nullptr;
        void* d_act_amax = nullptr;
        void* d_fp8_w8a16_scratch = nullptr;
        size_t fp8_w8a16_scratch_bytes = 0U;

        // GDN sub-stage
        __nv_bfloat16* d_gdn_qkv = nullptr;
        __nv_bfloat16* d_gdn_z = nullptr;
        __nv_bfloat16* d_gdn_a = nullptr;
        __nv_bfloat16* d_gdn_b = nullptr;
        __nv_bfloat16* d_gdn_out = nullptr;
        void* d_gdn_scratch = nullptr;
        size_t gdn_scratch_bytes = 0U;

        // QSA sub-stage (overlays GDN)
        __nv_bfloat16* d_qsa_q_proj = nullptr;
        __nv_bfloat16* d_qsa_k_proj = nullptr;
        __nv_bfloat16* d_qsa_v_proj = nullptr;
        __nv_bfloat16* d_qsa_idx_qk = nullptr;
        __nv_bfloat16* d_qsa_q_rot = nullptr;
        __nv_bfloat16* d_qsa_attn_out = nullptr;
        void* d_qsa_scratch = nullptr;
        size_t qsa_scratch_bytes = 0U;
        void* d_qsa_tail_scratch = nullptr;
        size_t qsa_tail_scratch_bytes = 0U;
    };

    struct ScratchMoe {
        int32_t* d_topk_indices = nullptr;
        float* d_topk_weights = nullptr;
        std::byte* d_router_scratch = nullptr;
        size_t router_scratch_bytes = 0U;
        __nv_bfloat16* d_shared_gate_up = nullptr;
        __nv_bfloat16* d_shared_mid = nullptr;
        __nv_bfloat16* d_shared_out = nullptr;
        __nv_bfloat16* d_moe_routed_bf16 = nullptr;
        float* d_moe_accum_f32 = nullptr;
        uint8_t* d_act_fp8 = nullptr;
        float* d_act_scale = nullptr;
        void* d_act_amax = nullptr;
        void* d_fp8_w8a16_scratch = nullptr;
        size_t fp8_w8a16_scratch_bytes = 0U;
        std::byte* d_moe_dispatch_scratch = nullptr;
        size_t moe_dispatch_scratch_bytes = 0U;
        MoePrefillStreamCoordinator prefill_stream_coord{};
    };

    struct ScratchState {
        ScratchCore core{};
        ScratchHcPle hc_ple{};
        ScratchSeqMixer seq{};
        ScratchMoe moe{};
    };

    struct HostIpcState {
        PinnedHostMemory::CudaPinned pinned_buf; // PortableMapped for UVA PLE + CPU MoE + IPC
        kernels::CpuColdWorklist* h_worklist_host = nullptr;
        kernels::CpuColdWorklist* h_worklist_dev = nullptr;
        uint16_t* h_x_moe_bf16_host = nullptr;
        float* h_y_cpu_f32_host = nullptr;
        float* h_y_cpu_f32_dev = nullptr;
        uint32_t* h_online_counts_pinned = nullptr;
        std::array<const uint8_t**, 2U> h_stream_ptrs_pinned{nullptr, nullptr};

        // PLE packed rows + 4 KiB PortableMapped sync flag
        uint8_t* h_ple_packed_host = nullptr;
        const uint8_t* d_ple_packed_dev = nullptr;
        std::atomic<uint32_t>* h_ple_sync_flag = nullptr;
        const uint32_t* d_ple_sync_flag = nullptr;

        // Per-step small D2H/H2D staging (token_ids, row_to_seq, positions_3d,
        // and device pointer/index staging)
        int32_t* h_step_tokens = nullptr;
        int32_t* h_step_row_to_seq = nullptr;
        int32_t* h_step_positions_3d = nullptr;
        std::byte* h_step_meta = nullptr;
    };

    struct ActiveDecodeSlice {
        int slot_idx = 0;
        int row_start = 0;
        int row_count = 0;
    };

    struct StepPlan {
        bool is_prefill = false;
        int active_rows = 0;
        int prefill_slot = 0;
        int prefill_q_offset = 0;
        int prefill_kv_len_after = 0;
        bool ple_wait_sync = false;
        uint32_t ple_expected_seq = 0U;
        bool mrope_ready = false;
        bool mrope_is_3d = false;
        std::vector<ActiveDecodeSlice> decode_slices;
        std::vector<uint64_t> ple_row_ids;
        std::vector<int64_t> token_ids_i64;
        // Byte offsets inside d_step_meta / h_step_meta:
        size_t off_gdn_state_ptrs = 0U;  // [30][max_slices]
        size_t off_gdn_conv_ptrs = 0U;   // [30][max_slices]
        size_t off_gdn_commit_ptrs = 0U; // [30][max_slices]
        size_t off_ple_conv_ptrs = 0U;   // [max_slices]
        size_t off_ple_stage_ptrs = 0U;  // [max_slices]
        size_t off_cu_seqlens = 0U;      // [max_slices + 1]
        size_t off_qsa_slot_ids = 0U;    // [max_slices]
        size_t off_commit_meta = 0U;     // commit replay pointer/accept arrays
        size_t max_slices = 0U;
    };

    struct CudaEvents {
        cudaEvent_t ev_cold_worklist_ready = nullptr;
        cudaEvent_t ev_stage2_ready = nullptr;
        cudaEvent_t ev_rgb8_dma_done = nullptr;
        std::array<cudaEvent_t, 2U> ev_bank_ready{nullptr, nullptr};
        std::array<cudaEvent_t, 2U> ev_bank_done{nullptr, nullptr};
        std::array<bool, 2U> bank_used{false, false};
        std::vector<cudaEvent_t> ev_moe_start;
        std::vector<cudaEvent_t> ev_moe_end;
    };

    struct Telemetry {
        uint64_t moe_cpu_time_us = 0ULL;
        uint64_t moe_cold_experts_total = 0ULL;
        bool online_counts_dirty = false;
    };

  public:
    explicit Qwen4_35bBackend(PrivateTag) noexcept;

  private:
    std::unique_ptr<Qwen4_35bWeights> weights_;
    std::unique_ptr<kernels::ExpertPool> expert_pool_;
    std::unique_ptr<Qwen4SnapshotCache> snapshot_cache_;
    std::unique_ptr<speculative_dflash2::DFlash2Drafter> drafter_;
    const Qwen4_35bTraceHooks* qwen_trace_hooks_ = nullptr;
    std::byte* external_layer_tap_va_ = nullptr;
    Limits limits_{};
    scheduler::SchedulerConfig last_cfg_{};
    ScratchState scratch_{};
    Qwen4_35bScratchBudget scratch_budget_{};
    HostIpcState host_ipc_{};
    StepPlan step_plan_{};
    CudaEvents events_{};
    Telemetry telemetry_{};
    mutable uint64_t moe_gpu_time_us_ = 0ULL;
    mutable int pending_moe_timing_layers_ = 0;
    uint32_t ple_sync_seq_ = 0U;
    bool weights_parked_ = false;
    bool drafter_was_enabled_before_park_ = false;
    bool lm_head_act_quantized_ = false;

    std::vector<Qwen4SlotRecurrentState> slot_states_;
    std::vector<ple::PleNGramSlotTracker> ple_trackers_;

    std::optional<uint64_t> active_media_request_id_;
    std::vector<scheduler::EncodedMediaScatter> encoded_media_scatters_;
    std::vector<Qwen4ImageGrid> active_image_grids_;
    RecurrentHooks recurrent_hooks_{*this};
};

} // namespace warp::models::qwen4_35b
