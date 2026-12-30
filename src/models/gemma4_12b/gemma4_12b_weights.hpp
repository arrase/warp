#pragma once

#include "gemma4_12b_config.hpp"
#include "gemma4_12b_engine.hpp"
#include "gemma4_mtp_drafter.hpp"
#include "unified_embedder/unified_embedder.hpp"

#include "warp/attn/attn_types.hpp"
#include "warp/core/pipeline_a_runtime.hpp"
#include "warp/cublaslt_executor.hpp"
#include "warp/kernels/elementwise.hpp"
#include "warp/kernels/int4_gemm.hpp"
#include "warp/result.hpp"
#include "warp/vmm_arenas.hpp"
#include "warp/warp_loader.hpp"
#include "warp/warp_vocab.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

namespace warp::models::gemma4_12b {

inline constexpr uint64_t kMediaEmbedArenaVaBytes = 32ULL * 1024ULL * 1024ULL;
inline constexpr uint32_t kVisionSideMultiple = 48U;
inline constexpr uint32_t kMaxVisionSoftTokensPerImage = 280U;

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

struct Gemma4LayerWeights {
    bool is_global = false;
    int group_idx = 0;
    const void* input_layernorm_w = nullptr;
    kernels::WarpElemDType input_layernorm_dtype = kernels::WarpElemDType::BF16;
    Int4WeightView qkv_or_qk_proj{};
    const __nv_bfloat16* q_norm_w = nullptr;
    const __nv_bfloat16* k_norm_w = nullptr;
    Int4WeightView o_proj{};
    const void* post_attn_norm_w = nullptr;
    kernels::WarpElemDType post_attn_norm_dtype = kernels::WarpElemDType::BF16;
    const void* pre_ffw_norm_w = nullptr;
    kernels::WarpElemDType pre_ffw_norm_dtype = kernels::WarpElemDType::BF16;
    Int4WeightView gate_up_proj{};
    Int4WeightView down_proj{};
    const void* post_ffw_norm_w = nullptr;
    kernels::WarpElemDType post_ffw_norm_dtype = kernels::WarpElemDType::BF16;
    const void* layer_scalar = nullptr;
    kernels::WarpElemDType layer_scalar_dtype = kernels::WarpElemDType::BF16;
};

class Gemma4_12bWeights {
  public:
    [[nodiscard]] static Result<std::unique_ptr<Gemma4_12bWeights>>
    load(const Gemma4_12bOptions& options);

    ~Gemma4_12bWeights() noexcept;

    Gemma4_12bWeights(const Gemma4_12bWeights&) = delete;
    Gemma4_12bWeights& operator=(const Gemma4_12bWeights&) = delete;
    Gemma4_12bWeights(Gemma4_12bWeights&&) = delete;
    Gemma4_12bWeights& operator=(Gemma4_12bWeights&&) = delete;

    [[nodiscard]] const Gemma4_12bConfig& config() const noexcept { return config_; }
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
    [[nodiscard]] const CublasLtAlgoKey& lm_head_slice_key() const noexcept {
        return lm_head_slice_key_;
    }
    [[nodiscard]] int lm_head_vocab_slices() const noexcept { return lm_head_vocab_slices_; }

    [[nodiscard]] const __nv_bfloat16* embed_table() const noexcept { return embed_table_; }
    [[nodiscard]] const void* final_norm_w() const noexcept { return final_norm_w_; }
    [[nodiscard]] kernels::WarpElemDType final_norm_dtype() const noexcept {
        return final_norm_dtype_;
    }
    [[nodiscard]] bool uses_mxfp8_lm_head() const noexcept { return uses_mxfp8_lm_head_; }
    [[nodiscard]] const Mxfp8WeightView& lm_head_mxfp8() const noexcept { return lm_head_mxfp8_; }
    [[nodiscard]] const std::byte* lm_head_bf16() const noexcept { return lm_head_bf16_; }
    [[nodiscard]] const std::vector<Gemma4LayerWeights>& layers() const noexcept { return layers_; }
    [[nodiscard]] int max_context_tokens() const noexcept { return max_context_tokens_; }
    [[nodiscard]] scheduler::TargetFrozenKvViews target_frozen_kv_views() const noexcept;
    [[nodiscard]] speculative::mtp::Gemma4MtpDrafter* drafter() noexcept { return drafter_.get(); }
    [[nodiscard]] const speculative::mtp::Gemma4MtpDrafter* drafter() const noexcept {
        return drafter_.get();
    }

    [[nodiscard]] std::vector<VirtualArena*> weight_arenas();
    [[nodiscard]] uint64_t persistent_scratch_bytes() const noexcept;
    [[nodiscard]] uint64_t vram_vision_bytes() const noexcept;
    [[nodiscard]] bool has_unified_weights() const noexcept { return config_.unified.present; }
    [[nodiscard]] bool unified_enabled() const noexcept {
        return config_.unified.present && unified_mode_ != WARP_VISION_MODE_DISABLED;
    }
    [[nodiscard]] warp_vision_mode_t unified_mode() const noexcept { return unified_mode_; }
    [[nodiscard]] const encoders::unified_embedder::UnifiedEmbedderConfig&
    unified_vision_cfg() const noexcept {
        return unified_vision_cfg_;
    }
    [[nodiscard]] const encoders::unified_embedder::UnifiedEmbedderConfig&
    unified_audio_cfg() const noexcept {
        return unified_audio_cfg_;
    }
    [[nodiscard]] const encoders::unified_embedder::UnifiedVisionWeights&
    unified_vision_weights() const noexcept {
        return unified_vision_weights_;
    }
    [[nodiscard]] const encoders::unified_embedder::UnifiedAudioWeights&
    unified_audio_weights() const noexcept {
        return unified_audio_weights_;
    }
    [[nodiscard]] attn::AttnBidirSpan* d_bidir_spans() const noexcept { return d_bidir_spans_; }
    [[nodiscard]] VirtualArena& media_embed_arena() noexcept { return media_embed_arena_; }
    [[nodiscard]] const VirtualArena& media_embed_arena() const noexcept {
        return media_embed_arena_;
    }
    [[nodiscard]] cudaStream_t copy_stream() const noexcept { return copy_stream_; }
    [[nodiscard]] warp_status_t set_unified_mode(warp_vision_mode_t target_mode,
                                                 bool is_parked = false);
    [[nodiscard]] warp_status_t on_weights_reactivated() noexcept;
    void unmap_unified_for_rollback() noexcept;
    [[nodiscard]] warp_status_t
    reconfigure(int new_max_context_tokens, size_t new_swa_max_pages, size_t new_global_max_pages,
                int new_max_chunk_tokens = 0,
                warp_vision_mode_t new_vision_mode = WARP_VISION_MODE_AUTO, bool is_parked = false);

  private:
    struct PrivateTag {};

  public:
    explicit Gemma4_12bWeights(PrivateTag) noexcept {}

  private:
    [[nodiscard]] warp_status_t load_unified_into_vram(const WarpFile* open_file,
                                                       const WarpTensorIndex* open_index);

    // Non-owning shared Pipeline A runtime (must outlive Gemma4_12bWeights).
    // Model-owned arenas and persistent scratch handles release cleanly back to runtime_.
    core::PipelineARuntime* runtime_ = nullptr;
    std::filesystem::path warp_path_;

    VirtualArena dense_arena_;
    VirtualArena embed_vram_arena_;
    VirtualArena unified_arena_;
    VirtualArena media_embed_arena_;
    PinnedWarpArena embed_pinned_arena_;
    KvArena swa_kv_arena_;
    KvArena global_kv_arena_;

    ScopedPersistentScratch swa_rope_lo_scratch_;
    ScopedPersistentScratch swa_rope_hi_scratch_;
    ScopedPersistentScratch global_rope_lo_scratch_;
    ScopedPersistentScratch global_rope_hi_scratch_;
    ScopedPersistentScratch d_bidir_spans_scratch_;

    CublasLtAlgoKey lm_head_key_{};
    CublasLtAlgoKey lm_head_slice_key_{};
    int lm_head_vocab_slices_ = 1;
    cudaStream_t copy_stream_ = nullptr;
    bool copy_stream_registered_ = false;
    bool unified_prepared_ = false;
    warp_vision_mode_t unified_mode_ = WARP_VISION_MODE_DISABLED;
    encoders::unified_embedder::UnifiedEmbedderConfig unified_vision_cfg_{};
    encoders::unified_embedder::UnifiedEmbedderConfig unified_audio_cfg_{};
    encoders::unified_embedder::UnifiedVisionWeights unified_vision_weights_{};
    encoders::unified_embedder::UnifiedAudioWeights unified_audio_weights_{};
    attn::AttnBidirSpan* d_bidir_spans_ = nullptr;

    WarpVocabTable vocab_;
    Gemma4_12bConfig config_{};
    scheduler::EngineModelInfo model_info_{};
    kernels::Int4GemmCalibration int4_cal_{};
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
    std::vector<Gemma4LayerWeights> layers_;
    int last_swa_group_idx_ = -1;
    int last_global_group_idx_ = -1;
    const __nv_bfloat16* last_global_k_norm_w_ = nullptr;
    int max_context_tokens_ = 0;
    std::unique_ptr<speculative::mtp::Gemma4MtpDrafter> drafter_;
};

} // namespace warp::models::gemma4_12b
