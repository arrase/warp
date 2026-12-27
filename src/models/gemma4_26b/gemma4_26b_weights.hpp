#pragma once

#include "warp/attn/attn_types.hpp"
#include "warp/core/pipeline_a_runtime.hpp"
#include "warp/cublaslt_executor.hpp"
#include "warp/kernels/cpu_moe.hpp"
#include "warp/kernels/elementwise.hpp"
#include "warp/kernels/int4_gemm.hpp"
#include "warp/kernels/moe_dispatch.hpp"
#include "warp/kernels/moe_gemm.hpp"
#include "warp/kernels/moe_int4_gemm.hpp"
#include "warp/moe_layout.hpp"
#include "warp/result.hpp"
#include "warp/sampling/sampling_types.hpp"
#include "warp/scheduler/scheduler_types.hpp"
#include "warp/vmm_arenas.hpp"
#include "warp/vmm_moe_arena.hpp"
#include "warp/warp_format.hpp"
#include "warp/warp_loader.hpp"
#include "warp/warp_vocab.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace warp::models::gemma4_26b {

// Optional MoE & final-norm debug trace hooks (nullptr in production; zero hot-path overhead).
struct Gemma4_26bMoeTraceHooks {
    std::function<void(int layer_idx, const float* d_logits_f32, const int32_t* d_topk_indices,
                       const float* d_topk_weights, int64_t rows)>
        on_router;
    std::function<void(const uint16_t* d_final_norm_bf16, int64_t rows)> on_final_norm;
};

struct Gemma4_26bOptions {
    std::filesystem::path warp_path;
    bool force_tied_bf16_lm_head = false;
    warp::scheduler::SchedulerConfig scheduler{};
    warp::core::PipelineARuntime* runtime = nullptr;
    const Gemma4_26bMoeTraceHooks* moe_trace_hooks = nullptr;
};

struct ModelDims {
    int32_t vocab_size = 262144;
    int32_t hidden_size = 2816;
    int32_t intermediate_size = 2112;
    int32_t moe_intermediate_size = 704;
    int32_t num_experts = 128;
    int32_t top_k_experts = 8;
    int32_t num_hidden_layers = 30;
    int32_t num_attention_heads = 16;
    int32_t max_position_embeddings = 262144;
};

struct RotaryConfig {
    double sliding_theta = 10000.0;
    double sliding_partial_factor = 1.0;
    double full_theta = 1000000.0;
    double full_partial_factor = 0.25;
};

struct NormEmbedConfig {
    float rms_norm_eps = 1.0e-6F;
    float embed_scale = 53.0F;
    bool tie_word_embeddings = true;
};

struct LayerSchedule {
    std::vector<bool> is_global;
    std::vector<int> group_index;
};

struct Gemma4_26bConfig {
    std::string model_id;
    ModelDims dims{};
    int32_t num_key_value_heads = 8;
    int32_t num_global_key_value_heads = 2;
    int32_t head_dim = 256;
    int32_t global_head_dim = 512;
    int32_t sliding_window = 1024;
    float final_logit_softcapping = 30.0F;
    bool attention_k_eq_v = true;
    int num_swa_layers = 25;
    int num_global_layers = 5;
    int last_global_layer_idx = 29;
    RotaryConfig rope{};
    NormEmbedConfig norm{};
    LayerSchedule layers{};
    sampling::ReasoningDialect dialect{};
};

[[nodiscard]] Result<Gemma4_26bConfig> parse_gemma4_26b_config(std::string_view meta_json_text,
                                                               const WarpVocabTable& vocab);

struct Int4WeightView {
    const uint8_t* codes = nullptr;
    const uint16_t* scales = nullptr;
    int64_t n = 0;
    int64_t k = 0;
};

struct Mxfp8WeightView {
    const std::byte* codes = nullptr;
    const std::byte* scales = nullptr;
    uint64_t n = 0;
    uint64_t k = 0;
};

struct Gemma4_26bLayerWeights {
    const void* input_layernorm_w = nullptr;
    const __nv_bfloat16* q_norm_w = nullptr;
    const __nv_bfloat16* k_norm_w = nullptr;
    const void* post_attn_norm_w = nullptr;
    const void* pre_ffw_norm_w = nullptr;
    const void* post_ffw_1_norm_w = nullptr;
    const __nv_bfloat16* router_proj_bf16 = nullptr;
    const void* router_scale = nullptr;
    const void* router_per_expert_scale = nullptr;
    const void* pre_ffw_2_norm_w = nullptr;
    const void* post_ffw_2_norm_w = nullptr;
    const void* post_ffw_norm_w = nullptr;
    const void* layer_scalar = nullptr;
    Int4WeightView qkv_or_qk_proj{};
    Int4WeightView o_proj{};
    Int4WeightView gate_up_proj{};
    Int4WeightView down_proj{};
    int group_idx = 0;
    bool is_global = false;
    kernels::WarpElemDType input_layernorm_dtype = kernels::WarpElemDType::BF16;
    kernels::WarpElemDType post_attn_norm_dtype = kernels::WarpElemDType::BF16;
    kernels::WarpElemDType pre_ffw_norm_dtype = kernels::WarpElemDType::BF16;
    kernels::WarpElemDType post_ffw_1_norm_dtype = kernels::WarpElemDType::BF16;
    kernels::WarpElemDType router_scale_elem_dtype = kernels::WarpElemDType::BF16;
    kernels::MoeScaleDtype router_scale_moe_dtype = kernels::MoeScaleDtype::BF16;
    kernels::MoeScaleDtype router_per_expert_scale_dtype = kernels::MoeScaleDtype::BF16;
    kernels::WarpElemDType pre_ffw_2_norm_dtype = kernels::WarpElemDType::BF16;
    kernels::WarpElemDType post_ffw_2_norm_dtype = kernels::WarpElemDType::BF16;
    kernels::WarpElemDType post_ffw_norm_dtype = kernels::WarpElemDType::BF16;
    kernels::WarpElemDType layer_scalar_dtype = kernels::WarpElemDType::BF16;
};

struct DirectExpertsLoaderCtx;

class Gemma4_26bWeights {
  public:
    [[nodiscard]] static Result<std::unique_ptr<Gemma4_26bWeights>>
    load(const Gemma4_26bOptions& options);

    ~Gemma4_26bWeights() noexcept;

    Gemma4_26bWeights(const Gemma4_26bWeights&) = delete;
    Gemma4_26bWeights& operator=(const Gemma4_26bWeights&) = delete;
    Gemma4_26bWeights(Gemma4_26bWeights&&) = delete;
    Gemma4_26bWeights& operator=(Gemma4_26bWeights&&) = delete;

    [[nodiscard]] const WarpFile& warp_file() const noexcept { return warp_file_; }
    [[nodiscard]] const Gemma4_26bConfig& config() const noexcept { return config_; }
    [[nodiscard]] const scheduler::EngineModelInfo& model_info() const noexcept {
        return model_info_;
    }
    [[nodiscard]] const WarpVocabTable& vocab() const noexcept { return vocab_; }
    [[nodiscard]] const warp_prober_result_t& prober_result() const noexcept {
        return runtime_->prober_result();
    }
    [[nodiscard]] const kernels::Int4GemmCalibration& int4_cal() const noexcept {
        return int4_cal_;
    }
    [[nodiscard]] const kernels::MoeDispatchCalibration& moe_cal() const noexcept {
        return moe_cal_;
    }
    [[nodiscard]] const kernels::MoeLayerGeometry& moe_geom() const noexcept { return moe_geom_; }
    [[nodiscard]] const MoeExpertBlobLayout& moe_blob_layout() const noexcept {
        return moe_blob_layout_;
    }
    [[nodiscard]] const attn::AttnLayerConfig& swa_attn_cfg() const noexcept {
        return swa_attn_cfg_;
    }
    [[nodiscard]] const attn::AttnLayerConfig& global_attn_cfg() const noexcept {
        return global_attn_cfg_;
    }
    [[nodiscard]] const kernels::RopeTab& swa_rope_tab() const noexcept { return swa_rope_tab_; }
    [[nodiscard]] const kernels::RopeTab& global_rope_tab() const noexcept {
        return global_rope_tab_;
    }

    [[nodiscard]] core::PipelineARuntime& runtime() noexcept { return *runtime_; }
    [[nodiscard]] PhysicalPageReservoir& reservoir() noexcept { return runtime_->reservoir(); }
    [[nodiscard]] StreamQuiescer& quiescer() noexcept { return runtime_->quiescer(); }
    [[nodiscard]] CudaGraphsPoolBudget& graphs_budget() noexcept {
        return runtime_->graphs_budget();
    }
    [[nodiscard]] KvArena& swa_kv_arena() noexcept { return swa_kv_arena_; }
    [[nodiscard]] const KvArena& swa_kv_arena() const noexcept { return swa_kv_arena_; }
    [[nodiscard]] KvArena& global_kv_arena() noexcept { return global_kv_arena_; }
    [[nodiscard]] const KvArena& global_kv_arena() const noexcept { return global_kv_arena_; }
    [[nodiscard]] ScratchArena& scratch_arena() noexcept { return runtime_->scratch_arena(); }

    [[nodiscard]] CublasLtPipelineState& cublaslt_pipeline() noexcept {
        return runtime_->cublaslt_pipeline();
    }
    [[nodiscard]] CublasLtExecutor& cublaslt_executor() noexcept {
        return runtime_->cublaslt_executor();
    }
    [[nodiscard]] const CublasLtAlgoKey& lm_head_key() const noexcept { return lm_head_key_; }
    [[nodiscard]] const CublasLtAlgoKey& router_decode_key() const noexcept {
        return router_decode_key_;
    }
    [[nodiscard]] const CublasLtAlgoKey& router_prefill_key() const noexcept {
        return router_prefill_key_;
    }

    [[nodiscard]] const __nv_bfloat16* embed_table() const noexcept { return embed_table_; }
    [[nodiscard]] const void* final_norm_w() const noexcept { return final_norm_w_; }
    [[nodiscard]] kernels::WarpElemDType final_norm_dtype() const noexcept {
        return final_norm_dtype_;
    }
    [[nodiscard]] bool uses_mxfp8_lm_head() const noexcept { return uses_mxfp8_lm_head_; }
    [[nodiscard]] const Mxfp8WeightView& lm_head_mxfp8() const noexcept { return lm_head_mxfp8_; }
    [[nodiscard]] const std::byte* lm_head_bf16() const noexcept { return lm_head_bf16_; }
    [[nodiscard]] const std::vector<Gemma4_26bLayerWeights>& layers() const noexcept {
        return layers_;
    }
    [[nodiscard]] int max_context_tokens() const noexcept { return max_context_tokens_; }

    // MoE residency, streams, and persistent metadata views.
    [[nodiscard]] bool is_hybrid_elastic() const noexcept { return is_hybrid_elastic_; }
    [[nodiscard]] MoeArena* moe_arena() noexcept { return moe_arena_.get(); }
    [[nodiscard]] const MoeArena* moe_arena() const noexcept { return moe_arena_.get(); }
    [[nodiscard]] cudaStream_t copy_stream() const noexcept { return copy_stream_; }
    [[nodiscard]] const void* va_moe_base() const noexcept {
        if (!moe_arena_) {
            return nullptr;
        }
        // NOLINTNEXTLINE(performance-no-int-to-ptr)
        return reinterpret_cast<const void*>(
            static_cast<uintptr_t>(moe_arena_->virtual_arena().base_va()));
    }
    [[nodiscard]] int32_t* d_expert_slot_all() const noexcept { return d_expert_slot_; }
    [[nodiscard]] const int32_t* d_expert_slot_layer(int layer) const noexcept {
        return d_expert_slot_ +
               (static_cast<size_t>(layer) * static_cast<size_t>(config_.dims.num_experts));
    }
    [[nodiscard]] uint32_t* d_online_counts_all() const noexcept { return d_online_counts_; }
    [[nodiscard]] uint32_t* d_online_counts_layer(int layer) const noexcept {
        return d_online_counts_ +
               (static_cast<size_t>(layer) * static_cast<size_t>(config_.dims.num_experts));
    }
    [[nodiscard]] const void** d_stream_ptrs_bank(uint32_t bank) const noexcept {
        return d_stream_ptrs_ +
               (static_cast<size_t>(bank) * static_cast<size_t>(config_.dims.num_experts));
    }
    [[nodiscard]] kernels::MoeInt4SlotTmaDescs* d_tma_bank(uint32_t bank) const noexcept {
        return d_tma_bank_ +
               (static_cast<size_t>(bank) * static_cast<size_t>(config_.dims.num_experts));
    }
    [[nodiscard]] const kernels::MoeInt4SlotTmaDescs* d_tma_slots() const noexcept {
        return d_tma_slots_;
    }
    [[nodiscard]] kernels::CpuMoeLayerView cpu_layer_view(int layer) const noexcept {
        return kernels::CpuMoeLayerView{
            .layout = moe_blob_layout_,
            .host_experts_base = moe_arena_
                                     ? moe_arena_->host_expert_ptr(static_cast<uint32_t>(layer), 0U)
                                     : nullptr,
            .host_experts_scales = nullptr,
        };
    }

    // Returns fixed VRAM arenas only (dense + optional VRAM embed); NEVER VA_MoE (avoids double
    // parking Phase 14 Gate A CudaPinned host experts).
    [[nodiscard]] std::vector<VirtualArena*> weight_arenas();
    [[nodiscard]] uint64_t persistent_scratch_bytes() const noexcept;
    [[nodiscard]] warp_status_t reconfigure(int new_max_context_tokens, size_t new_swa_max_pages,
                                            size_t new_global_max_pages,
                                            int new_max_chunk_tokens = 0,
                                            size_t new_moe_max_pages = 0U,
                                            uint64_t new_moe_vram_budget_bytes = 0ULL);
    void on_weights_parked() noexcept;
    [[nodiscard]] warp_status_t on_weights_reactivated() noexcept;

  private:
    struct PrivateTag {};

  public:
    explicit Gemma4_26bWeights(PrivateTag) noexcept;

  private:
    core::PipelineARuntime* runtime_ = nullptr;
    WarpFile warp_file_;
    std::unique_ptr<DirectExpertsLoaderCtx> direct_loader_ctx_;

    VirtualArena dense_arena_;
    VirtualArena embed_vram_arena_;
    PinnedWarpArena embed_pinned_arena_;
    PinnedWarpArena experts_pinned_arena_;
    KvArena swa_kv_arena_;
    KvArena global_kv_arena_;

    ScopedPersistentScratch swa_rope_lo_scratch_;
    ScopedPersistentScratch swa_rope_hi_scratch_;
    ScopedPersistentScratch global_rope_lo_scratch_;
    ScopedPersistentScratch global_rope_hi_scratch_;
    ScopedPersistentScratch d_expert_slot_scratch_;
    ScopedPersistentScratch d_online_counts_scratch_;
    ScopedPersistentScratch d_stream_ptrs_scratch_;
    ScopedPersistentScratch d_tma_bank_scratch_;
    ScopedPersistentScratch d_tma_slots_scratch_;

    cudaStream_t copy_stream_ = nullptr;
    bool copy_stream_registered_ = false;
    std::unique_ptr<MoeArena> moe_arena_;

    CublasLtAlgoKey lm_head_key_{};
    CublasLtAlgoKey router_decode_key_{};
    CublasLtAlgoKey router_prefill_key_{};

    WarpVocabTable vocab_;
    Gemma4_26bConfig config_{};
    scheduler::EngineModelInfo model_info_{};
    kernels::Int4GemmCalibration int4_cal_{};
    kernels::MoeDispatchCalibration moe_cal_{};
    kernels::MoeLayerGeometry moe_geom_{};
    MoeExpertBlobLayout moe_blob_layout_{};
    attn::AttnLayerConfig swa_attn_cfg_{};
    attn::AttnLayerConfig global_attn_cfg_{};
    kernels::RopeTab swa_rope_tab_{};
    kernels::RopeTab global_rope_tab_{};

    const __nv_bfloat16* embed_table_ = nullptr;
    const void* final_norm_w_ = nullptr;
    kernels::WarpElemDType final_norm_dtype_ = kernels::WarpElemDType::BF16;
    bool uses_mxfp8_lm_head_ = false;
    Mxfp8WeightView lm_head_mxfp8_{};
    const std::byte* lm_head_bf16_ = nullptr;
    std::vector<Gemma4_26bLayerWeights> layers_;
    std::vector<float> seed_frequencies_;

    int32_t* d_expert_slot_ = nullptr;
    uint32_t* d_online_counts_ = nullptr;
    const void** d_stream_ptrs_ = nullptr;
    kernels::MoeInt4SlotTmaDescs* d_tma_bank_ = nullptr;
    kernels::MoeInt4SlotTmaDescs* d_tma_slots_ = nullptr;

    int max_context_tokens_ = 0;
    bool is_hybrid_elastic_ = true;
    size_t full_moe_pages_ = 0U;
    size_t active_moe_pages_ = 0U;
};

} // namespace warp::models::gemma4_26b
