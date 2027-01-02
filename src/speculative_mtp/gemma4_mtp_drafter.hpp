#pragma once

#include "gemma4_mtp_weights.hpp"

#include "warp/attn/attn_types.hpp"
#include "warp/cublaslt_executor.hpp"
#include "warp/result.hpp"
#include "warp/scheduler/model_backend.hpp"
#include "warp/speculative/neural_drafter.hpp"
#include "warp/vmm_arenas.hpp"
#include "warp/warp_format.hpp"
#include "warp/warp_loader.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>

namespace warp::speculative::mtp {

struct Gemma4MtpOptions {
    const WarpFile* warp_file = nullptr;
    PhysicalPageReservoir* reservoir = nullptr;
    StreamQuiescer* quiescer = nullptr;
    CublasLtExecutor* cublaslt = nullptr;
    KvArena* swa_kv_arena = nullptr;
    KvArena* global_kv_arena = nullptr;
    attn::AttnLayerConfig swa_attn_cfg{};
    attn::AttnLayerConfig global_attn_cfg{};
    scheduler::TargetFrozenKvViews target_views{};
    int sm_count = 0;
    int max_context_tokens = 32768;
    bool start_enabled = true;
    CublasLtPipelineState* cublaslt_pipeline = nullptr; // optional shared Pipeline A state
};

// Optional stage-by-stage trace hooks for golden numerical verification (nullptr in production).
struct MtpTraceHooks {
    std::function<void(int step, const float* d_pre_proj_f32, int hidden_size)> on_pre_proj;
    std::function<void(int step, int layer_idx, const float* d_layer_f32, int hidden_size)>
        on_layer_out;
    std::function<void(int step, const uint16_t* d_final_norm_bf16, int hidden_size)> on_final_norm;
    std::function<void(int step, const uint16_t* d_post_proj_bf16, int backbone_hidden_size)>
        on_post_proj;
};

// Official Gemma 4 FROZEN_KV_MTP QAT drafter (0 B extra KV, dedicated VirtualArena).
//
// NeuralDraftRequest::kv block table convention (matching AttnKvTableDeviceView):
//   - kv.d_swa_block_table points to the target's last SWA layer table
//     (seq_id * kv.max_swa_blocks_per_seq + b), or a single-sequence table when request.seq_id ==
//     0.
//   - kv.d_global_block_table points to the target's last Global layer table
//     (seq_id * kv.max_global_blocks_per_seq + b), or a single-sequence table when request.seq_id
//     == 0.
class Gemma4MtpDrafter final : public NeuralDrafter {
  public:
    [[nodiscard]] static Result<std::unique_ptr<Gemma4MtpDrafter>>
    create(const Gemma4MtpOptions& opts);

    ~Gemma4MtpDrafter() noexcept override;

    Gemma4MtpDrafter(const Gemma4MtpDrafter&) = delete;
    Gemma4MtpDrafter& operator=(const Gemma4MtpDrafter&) = delete;
    Gemma4MtpDrafter(Gemma4MtpDrafter&&) = delete;
    Gemma4MtpDrafter& operator=(Gemma4MtpDrafter&&) = delete;

    [[nodiscard]] int max_draft_tokens() const noexcept override { return kMaxSpecDraftTokens; }
    [[nodiscard]] bool is_ready() const noexcept override;
    [[nodiscard]] bool provides_draft_distributions() const noexcept override { return true; }
    [[nodiscard]] uint64_t vram_bytes() const noexcept override;
    [[nodiscard]] warp_status_t set_enabled(bool enabled) noexcept override;
    void invalidate_graphs() noexcept override;

    [[nodiscard]] warp_status_t prepare_for_capture(int max_kv_len, cudaStream_t stream) override;

    [[nodiscard]] warp_status_t draft_tokens(const NeuralDraftRequest& request,
                                             NeuralDraftResult& out, cudaStream_t stream) override;

    [[nodiscard]] warp_status_t draft_batch(std::span<const NeuralDraftRequest> requests,
                                            std::span<NeuralDraftResult> outs,
                                            cudaStream_t stream) override;

    [[nodiscard]] VirtualArena* weight_arena() noexcept;
    [[nodiscard]] const MtpConfig& config() const noexcept { return weights_->config(); }
    void set_trace_hooks(const MtpTraceHooks* hooks) noexcept { trace_hooks_ = hooks; }

    // Updates target RoPE tables / KV config after target backend reconfigure().
    [[nodiscard]] warp_status_t
    update_target_context(const scheduler::TargetFrozenKvViews& target_views,
                          const attn::AttnLayerConfig& swa_attn_cfg,
                          const attn::AttnLayerConfig& global_attn_cfg,
                          int max_context_tokens) noexcept;

  private:
    struct PrivateTag {};

    struct HostScalarStage {
        int32_t anchor_token = 0;
        int32_t position = 0;
        int32_t kv_len = 0;
        int32_t pad = 0;
    };

    struct alignas(16) MtpDraftSampleState {
        uint64_t seed = 0ULL;
        uint64_t step_idx = 0ULL;
        float temperature = 0.0F;
        uint32_t pad0 = 0U;
        uint64_t pad1 = 0ULL;
    };
    static_assert(sizeof(MtpDraftSampleState) == 32U);

  public:
    explicit Gemma4MtpDrafter(PrivateTag) noexcept {}

  private:
    [[nodiscard]] warp_status_t compute_kv_capacities() noexcept;
    [[nodiscard]] warp_status_t alloc_runtime_resources() noexcept;
    void release_runtime_resources() noexcept;
    [[nodiscard]] warp_status_t ensure_draft_logits_buffer() noexcept;
    [[nodiscard]] warp_status_t ensure_kernels_prepared(cudaStream_t stream) noexcept;
    [[nodiscard]] warp_status_t stage_request_inputs(const NeuralDraftRequest& request,
                                                     cudaStream_t stream) noexcept;
    [[nodiscard]] warp_status_t run_draft_loop_body(int draft_len, bool output_draft_probs,
                                                    bool stochastic, cudaStream_t stream) noexcept;

    std::unique_ptr<Gemma4MtpWeights> weights_;

    StreamQuiescer* quiescer_ = nullptr;
    CublasLtExecutor* cublaslt_ = nullptr;
    CublasLtPipelineState* shared_cublaslt_pipeline_ = nullptr;
    CublasLtPipelineState* active_cublaslt_pipeline_ = nullptr;
    KvArena* swa_kv_arena_ = nullptr;
    KvArena* global_kv_arena_ = nullptr;

    attn::AttnLayerConfig swa_attn_cfg_{};
    attn::AttnLayerConfig global_attn_cfg_{};
    attn::KvBlockGeometry swa_geom_{};
    attn::KvBlockGeometry global_geom_{};
    scheduler::TargetFrozenKvViews target_views_{};

    int sm_count_ = 0;
    int requested_max_context_tokens_ = 32768;
    int effective_max_kv_len_ = 32768;
    int max_swa_blocks_cap_ = 0;
    int max_global_blocks_cap_ = 0;
    bool has_swa_layers_ = false;
    bool has_global_layers_ = false;

    const MtpTraceHooks* trace_hooks_ = nullptr;

    CublasLtAlgoKey lm_head_key_{};
    bool kernels_prepared_ = false;

    // Optional private cuBLASLt pipeline used only when opts.cublaslt_pipeline == nullptr.
    CudaDeviceArena own_cublaslt_workspace_;
    CublasLtPipelineState own_cublaslt_pipeline_;

    // Isolated drafter workspace (0 B when disabled; never aliases target VA_Scratch).
    CudaDeviceArena workspace_;
    CudaDeviceArena draft_logits_arena_;

    int32_t* d_in_anchor_token_ = nullptr;
    int32_t* d_in_position_ = nullptr;
    int32_t* d_in_kv_len_ = nullptr;
    int32_t* d_cur_token_ = nullptr;
    int32_t* d_out_draft_tokens_ = nullptr;
    MtpDraftSampleState* d_in_sample_state_ = nullptr;
    __nv_bfloat16* d_in_target_x_norm_ = nullptr;
    uint32_t* d_in_swa_block_table_ = nullptr;
    uint32_t* d_in_global_block_table_ = nullptr;

    __nv_bfloat16* d_concat_bf16_ = nullptr;
    __nv_bfloat16* d_pre_out_bf16_ = nullptr;
    float* d_residual_f32_ = nullptr;
    __nv_bfloat16* d_norm_bf16_ = nullptr;
    __nv_bfloat16* d_q_bf16_ = nullptr;
    __nv_bfloat16* d_q_rot_bf16_ = nullptr;
    __nv_bfloat16* d_attn_out_bf16_ = nullptr;
    __nv_bfloat16* d_o_out_bf16_ = nullptr;
    __nv_bfloat16* d_gate_up_bf16_ = nullptr;
    __nv_bfloat16* d_geglu_bf16_ = nullptr;
    __nv_bfloat16* d_post_proj_bf16_ = nullptr;
    uint8_t* d_mxfp8_codes_ = nullptr;
    uint8_t* d_mxfp8_scales_ = nullptr;
    void* d_gemm_split_scratch_ = nullptr;
    size_t d_gemm_split_scratch_bytes_ = 0U;
    void* d_attn_split_scratch_ = nullptr;
    size_t d_attn_split_scratch_bytes_ = 0U;
    void* d_argmax_scratch_ = nullptr;
    float* d_logits_row_f32_ = nullptr;
    float* d_draft_logits_f32_ = nullptr;

    alignas(16) HostScalarStage host_scalars_{};
    alignas(16) MtpDraftSampleState host_sample_state_{};
    alignas(16) std::array<int32_t, static_cast<size_t>(kMaxSpecDraftTokens)> host_draft_tokens_{};
};

} // namespace warp::speculative::mtp
