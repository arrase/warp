#pragma once

#include "dflash2_types.hpp"
#include "dflash2_weights.hpp"
#include "warp.h"
#include "warp/cublaslt_executor.hpp"
#include "warp/hc/hc_types.hpp"
#include "warp/result.hpp"
#include "warp/speculative/neural_drafter.hpp"
#include "warp/vmm_arenas.hpp"
#include "warp/vmm_types.hpp"
#include "warp/warp_format.hpp"
#include "warp/warp_loader.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace warp::speculative_dflash2 {

struct Dflash2TargetViews {
    const uint8_t* d_lm_head_fp8 = nullptr;
    const float* d_lm_head_scale_inv = nullptr;
    const __nv_bfloat16* d_embed_tokens_bf16 = nullptr;
    bool embed_is_uva = false;
    int32_t vocab_size = 0;
    int32_t hidden_size = 0;
};

struct Dflash2Options {
    const WarpFile* warp_file = nullptr;
    PhysicalPageReservoir* reservoir = nullptr;
    StreamQuiescer* quiescer = nullptr;
    CudaGraphsPoolBudget* graphs_budget = nullptr;
    CublasLtExecutor* cublaslt = nullptr;
    CublasLtPipelineState* cublaslt_pipeline = nullptr; // optional shared pipeline state
    cudaStream_t compute_stream = nullptr;
    Dflash2TargetViews target_views{};
    uint32_t sm_count = 36U;
    size_t max_batch = 1U;
    bool start_enabled = true;
    float draft_temp_scale = 0.4F;
};

class DFlash2Drafter final : public warp::speculative::NeuralDrafter {
  public:
    [[nodiscard]] static Result<std::unique_ptr<DFlash2Drafter>> create(const Dflash2Options& opts);
    ~DFlash2Drafter() noexcept override;

    DFlash2Drafter(const DFlash2Drafter&) = delete;
    DFlash2Drafter& operator=(const DFlash2Drafter&) = delete;
    DFlash2Drafter(DFlash2Drafter&&) = delete;
    DFlash2Drafter& operator=(DFlash2Drafter&&) = delete;

    // SpeculativeDrafter / NeuralDrafter overrides:
    [[nodiscard]] int max_draft_tokens() const noexcept override;
    [[nodiscard]] bool is_ready() const noexcept override;
    [[nodiscard]] bool provides_draft_distributions() const noexcept override { return false; }
    [[nodiscard]] bool provides_sparse_topk_distributions() const noexcept override { return true; }
    [[nodiscard]] speculative::DraftCostModel cost_model() const noexcept override {
        return speculative::DraftCostModel::FixedBlock;
    }
    [[nodiscard]] bool requires_target_x_norm() const noexcept override { return false; }
    [[nodiscard]] bool uses_layer_taps() const noexcept override { return true; }
    [[nodiscard]] uint64_t vram_bytes() const noexcept override;
    [[nodiscard]] uint64_t pinned_bytes() const noexcept override;
    [[nodiscard]] warp_status_t set_enabled(bool enabled) noexcept override;
    void invalidate_graphs() noexcept override;

    [[nodiscard]] warp_status_t prepare_for_capture(int max_kv_len, cudaStream_t stream) override;
    [[nodiscard]] warp_status_t draft_tokens(const speculative::NeuralDraftRequest& request,
                                             speculative::NeuralDraftResult& out,
                                             cudaStream_t stream) override;
    [[nodiscard]] warp_status_t
    draft_batch(std::span<const speculative::NeuralDraftRequest> requests,
                std::span<speculative::NeuralDraftResult> outs, cudaStream_t stream) override;

    [[nodiscard]] warp_status_t note_prompt(int slot_idx,
                                            std::span<const int32_t> tokens) noexcept override;
    [[nodiscard]] warp_status_t commit_prefill_taps(int slot_idx, int prompt_len,
                                                    int chunk_offset, int chunk_len,
                                                    cudaStream_t stream) noexcept override;
    [[nodiscard]] warp_status_t on_prefix_hit_restore(int slot_idx, int hit_tokens,
                                                      cudaStream_t stream) noexcept override;
    [[nodiscard]] warp_status_t on_slot_reset(int slot_idx, cudaStream_t stream) noexcept override;
    [[nodiscard]] warp_status_t
    on_slots_committed_taps(std::span<const speculative::NeuralCommitTapDesc> commits,
                            cudaStream_t stream) noexcept override;
    [[nodiscard]] warp_status_t flush_pending_taps(cudaStream_t stream) noexcept override;

    // Qwen4 runner integration & runtime controls:
    [[nodiscard]] std::byte* layer_tap_va() const noexcept;
    [[nodiscard]] hc::LayerTapConfig layer_tap_config() const noexcept;
    [[nodiscard]] warp_status_t resize_slots(size_t new_max_batch) noexcept;
    [[nodiscard]] uint64_t vram_slot_ring_bytes() const noexcept;
    void update_target_views(const Dflash2TargetViews& views) noexcept;
    [[nodiscard]] const Dflash2Config& config() const noexcept;
    [[nodiscard]] bool has_captured_graph(size_t batch_size = 1U) const noexcept;
    void set_cuda_graphs_enabled(bool enabled) noexcept;
    void note_decode_tap_valid(bool valid) noexcept { decode_tap_valid_ = valid; }
    // Direct test/benchmark hook for L1 dflash2 suite:
    [[nodiscard]] warp_status_t run_commit_and_draft_step(
        std::span<const Dflash2GpuSlotMeta> host_meta, float temperature, uint64_t seed,
        bool use_graph, cudaStream_t stream) noexcept;

    // Read-only device output & weight accessors for GPU parity tests and L1 benchmarks:
    [[nodiscard]] const int32_t* d_draft_tokens_out() const noexcept { return d_draft_tokens_out_; }
    [[nodiscard]] const int32_t* d_draft_topk_ids_out() const noexcept {
        return d_draft_topk_ids_out_;
    }
    [[nodiscard]] const float* d_draft_topk_probs_out() const noexcept {
        return d_draft_topk_probs_out_;
    }
    [[nodiscard]] const float* d_draft_conf_out() const noexcept { return d_draft_conf_out_; }
    [[nodiscard]] DFlash2Weights* weights() noexcept { return weights_.get(); }
    [[nodiscard]] const DFlash2Weights* weights() const noexcept { return weights_.get(); }

  private:
    struct PrivateTag {};

    static constexpr size_t kMaxSupportedSlots = 64U;
    static constexpr size_t kStageRingDepth = 8U;

    struct alignas(256) StepControlBlock {
        Dflash2GpuSlotMeta meta[kMaxSupportedSlots];
        uint64_t seeds[kMaxSupportedSlots];
        float temperatures[kMaxSupportedSlots];
    };

    struct SlotState {
        bool active = false;
        int32_t min_pos = 0;
        bool has_pending_commit = false;
        int32_t pending_commit_src_row = 0;
        int32_t pending_commit_pos0 = 0;
        int32_t pending_commit_keep = 0;
    };

    struct CapturedGraph {
        size_t batch_size = 0U;
        cudaGraphExec_t exec = nullptr;
        bool budget_reserved = false;
    };

    struct TransientPlan {
        // Commit overlay (Overlay 1)
        __nv_bfloat16* d_packed_tap = nullptr;
        __nv_bfloat16* d_fc_out = nullptr;
        __nv_bfloat16* d_fc_norm = nullptr;
        __nv_bfloat16* d_ctx_k = nullptr;
        __nv_bfloat16* d_ctx_v = nullptr;
        __nv_bfloat16* d_ctx_qkv = nullptr;
        std::byte* d_commit_gemm_scratch = nullptr;
        size_t commit_gemm_scratch_bytes = 0U;

        // Draft transformer overlay (Overlay 2; d_xn doubles as d_final_norm for Overlay 3)
        __nv_bfloat16* d_xn = nullptr;
        float* d_x_res = nullptr;
        float* d_dyn = nullptr;
        __nv_bfloat16* d_conv_in = nullptr;
        __nv_bfloat16* d_sub_out = nullptr;
        std::byte* d_body_gemm_scratch = nullptr;
        size_t body_gemm_scratch_bytes = 0U;

        // Sub-Overlay 2A: Attention
        __nv_bfloat16* d_q = nullptr;
        __nv_bfloat16* d_k = nullptr;
        __nv_bfloat16* d_v = nullptr;
        __nv_bfloat16* d_qkv = nullptr;
        __nv_bfloat16* d_q_rot = nullptr;
        __nv_bfloat16* d_attn_out = nullptr;
        float* d_attn_partial_scratch = nullptr;
        uint32_t attn_num_splits = 0U;

        // Sub-Overlay 2B: MLP
        __nv_bfloat16* d_gate_up = nullptr;
        __nv_bfloat16* d_gate = nullptr;
        __nv_bfloat16* d_up = nullptr;
        __nv_bfloat16* d_swiglu = nullptr;

        // Final Head + Candidate Selector overlay (Overlay 3, disjoint from d_xn == d_final_norm)
        float* d_topk_logits = nullptr;
        float* d_h_proj = nullptr;
        void* d_head_topk_scratch = nullptr;
        size_t head_topk_scratch_bytes = 0U;
        float* d_pairs_scratch = nullptr;
    };

  public:
    explicit DFlash2Drafter(PrivateTag) noexcept {}

  private:
    [[nodiscard]] bool target_views_valid() const noexcept;
    [[nodiscard]] warp_status_t alloc_runtime_resources() noexcept;
    void release_runtime_resources() noexcept;
    void append_base_cublaslt_specs(std::vector<CublasLtPrepareSpec>& specs) const;
    [[nodiscard]] warp_status_t ensure_kernels_prepared(bool need_prefill_cublaslt,
                                                        cudaStream_t stream) noexcept;
    [[nodiscard]] warp_status_t ensure_graph_warmed(cudaStream_t stream) noexcept;
    [[nodiscard]] warp_status_t ensure_mask_embed_cached(cudaStream_t stream) noexcept;
    [[nodiscard]] bool build_transient_plan(size_t batch_size, TransientPlan& out) const noexcept;
    [[nodiscard]] size_t max_prefill_sub_rows(size_t cap_rows) const noexcept;

    [[nodiscard]] warp_status_t run_body_linear_bf16(const __nv_bfloat16* x,
                                                     const Dflash2LinearWeight& w,
                                                     __nv_bfloat16* out, int64_t m,
                                                     bool allow_window_gemm,
                                                     std::byte* gemm_scratch,
                                                     size_t gemm_scratch_bytes,
                                                     cudaStream_t stream) const noexcept;

    [[nodiscard]] warp_status_t run_bf16_to_f32_proj(const __nv_bfloat16* x,
                                                     const __nv_bfloat16* w, float* out, int64_t m,
                                                     int64_t n, int64_t k,
                                                     cudaStream_t stream) const noexcept;

    [[nodiscard]] warp_status_t run_commit_slots_body(size_t batch_size,
                                                      const Dflash2GpuSlotMeta* d_meta,
                                                      size_t ring_slot_offset,
                                                      const TransientPlan& plan,
                                                      cudaStream_t stream) const noexcept;

    [[nodiscard]] warp_status_t run_draft_body(size_t batch_size, const Dflash2GpuSlotMeta* d_meta,
                                               const uint64_t* d_seeds, const float* d_temps,
                                               size_t ring_slot_offset, size_t out_lane_offset,
                                               const TransientPlan& plan,
                                               cudaStream_t stream) const noexcept;

    [[nodiscard]] warp_status_t ensure_captured_graph(size_t batch_size, cudaStream_t stream,
                                                      cudaGraphExec_t& out_exec) noexcept;

    [[nodiscard]] warp_status_t stage_control_block(const StepControlBlock& host_blk,
                                                    cudaStream_t stream) noexcept;

    std::unique_ptr<DFlash2Weights> weights_;

    StreamQuiescer* quiescer_ = nullptr;
    CudaGraphsPoolBudget* graphs_budget_ = nullptr;
    CublasLtExecutor* cublaslt_ = nullptr;
    CublasLtPipelineState* shared_cublaslt_pipeline_ = nullptr;
    CublasLtPipelineState* active_cublaslt_pipeline_ = nullptr;
    cudaStream_t compute_stream_ = nullptr;
    cudaStream_t graph_warmed_stream_ = nullptr;

    Dflash2TargetViews target_views_{};
    uint32_t sm_count_ = 36U;
    size_t max_batch_ = 1U;
    bool cuda_graphs_enabled_ = true;
    float draft_temp_scale_ = 0.4F;

    bool base_kernels_prepared_ = false;
    bool prefill_cublaslt_prepared_ = false;
    bool graph_warmed_ = false;
    bool decode_tap_valid_ = true;

    // Optional private cuBLASLt pipeline used only when opts.cublaslt_pipeline == nullptr.
    CudaDeviceArena own_cublaslt_workspace_;
    CublasLtPipelineState own_cublaslt_pipeline_;

    // Fixed slices inside weights_->drafter_scratch_va() (0 B external VRAM).
    StepControlBlock* d_ctrl_ = nullptr;
    int32_t* d_draft_tokens_out_ = nullptr;
    int32_t* d_draft_topk_ids_out_ = nullptr;
    float* d_draft_topk_probs_out_ = nullptr;
    float* d_draft_conf_out_ = nullptr;
    std::byte* d_overlay_base_ = nullptr;
    size_t overlay_bytes_ = 0U;

    // Tiny pinned host staging ring for async H2D control block + end-of-batch D2H outputs.
    StepControlBlock* h_ctrl_ring_ = nullptr;
    std::array<cudaEvent_t, kStageRingDepth> ev_ctrl_ring_done_{};
    size_t ctrl_ring_cursor_ = 0U;
    int32_t* h_draft_tokens_ = nullptr;
    float* h_draft_conf_ = nullptr;

    std::vector<SlotState> slots_;
    std::vector<CapturedGraph> captured_graphs_;
};

} // namespace warp::speculative_dflash2
