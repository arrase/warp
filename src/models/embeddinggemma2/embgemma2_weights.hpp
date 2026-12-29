#pragma once

#include "embgemma2_config.hpp"
#include "embgemma2_engine.hpp"

#include "gemma4_vit/gemma4_vit.hpp"
#include "usm_conformer/usm_conformer.hpp"
#include "warp/attn/attn_types.hpp"
#include "warp/core/embed_facade.hpp"
#include "warp/core/pipeline_b_runtime.hpp"
#include "warp/cublaslt_executor.hpp"
#include "warp/result.hpp"
#include "warp/vmm_arenas.hpp"
#include "warp/warp_loader.hpp"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace warp::models::embeddinggemma2 {

struct LinearWeightRef {
    const std::byte* data = nullptr;
    const std::byte* scales = nullptr; // FP8: 256B dev float; MXFP8: UE8M0 tiled; BF16: nullptr
    float global_scale = 0.0F;
    uint64_t n = 0ULL;
    uint64_t k = 0ULL;
    CublasLtPrecision precision = CublasLtPrecision::BF16;
};

struct TextLayerWeights {
    bool is_global = false;
    int head_dim = 256;
    int num_kv_heads = 2;

    const __nv_bfloat16* input_layernorm_w = nullptr;
    LinearWeightRef qkv_proj{};
    const __nv_bfloat16* q_norm_w = nullptr;
    const __nv_bfloat16* k_norm_w = nullptr;
    LinearWeightRef o_proj{};
    const __nv_bfloat16* post_attention_layernorm_w = nullptr;
    const __nv_bfloat16* pre_feedforward_layernorm_w = nullptr;

    bool has_fused_gate_up = true;
    LinearWeightRef gate_up_proj{};
    LinearWeightRef gate_proj{};
    LinearWeightRef up_proj{};
    LinearWeightRef down_proj{};
    const __nv_bfloat16* post_feedforward_layernorm_w = nullptr;

    const std::byte* ple_input_gate_w = nullptr; // BF16 [512, 512]
    const std::byte* ple_projection_w = nullptr; // BF16 [512, 512]
    const __nv_bfloat16* post_ple_norm_w = nullptr;
    const __nv_bfloat16* layer_scalar = nullptr;
};

struct TextCublasLtKeys {
    // Always-BF16 keys
    CublasLtAlgoKey ple_upfront_decode{};
    CublasLtAlgoKey ple_upfront_prefill{};
    CublasLtAlgoKey ple_512_decode{};
    CublasLtAlgoKey ple_512_prefill{};
    CublasLtAlgoKey emb_proj_decode{};
    CublasLtAlgoKey emb_proj_prefill{};

    // Text linear keys (BF16 / FP8 / MXFP8 per .warp variant)
    CublasLtAlgoKey swa_qkv_decode{};
    CublasLtAlgoKey swa_qkv_prefill{};
    CublasLtAlgoKey swa_o_decode{};
    CublasLtAlgoKey swa_o_prefill{};
    CublasLtAlgoKey global_qkv_decode{};
    CublasLtAlgoKey global_qkv_prefill{};
    CublasLtAlgoKey global_o_decode{}; // Also MLP down_proj [512, 2048]
    CublasLtAlgoKey global_o_prefill{};
    CublasLtAlgoKey mlp_gu_decode{};
    CublasLtAlgoKey mlp_gu_prefill{};
    CublasLtAlgoKey mlp_gate_or_up_decode{};
    CublasLtAlgoKey mlp_gate_or_up_prefill{};
};

class EmbeddingGemma2Weights {
  private:
    struct PrivateTag {};

  public:
    explicit EmbeddingGemma2Weights(PrivateTag) noexcept {}
    ~EmbeddingGemma2Weights() noexcept = default;

    EmbeddingGemma2Weights(const EmbeddingGemma2Weights&) = delete;
    EmbeddingGemma2Weights& operator=(const EmbeddingGemma2Weights&) = delete;
    EmbeddingGemma2Weights(EmbeddingGemma2Weights&&) = delete;
    EmbeddingGemma2Weights& operator=(EmbeddingGemma2Weights&&) = delete;

    [[nodiscard]] static Result<std::unique_ptr<EmbeddingGemma2Weights>>
    load(const EmbeddingGemma2Options& options);

    [[nodiscard]] const EmbeddingGemma2Config& config() const noexcept { return config_; }
    [[nodiscard]] core::PipelineBRuntime& runtime() noexcept { return *runtime_; }
    [[nodiscard]] const core::PipelineBRuntime& runtime() const noexcept { return *runtime_; }

    [[nodiscard]] core::EmbedModelSpec spec() const noexcept;
    [[nodiscard]] std::vector<VirtualArena*> weight_arenas();
    [[nodiscard]] uint64_t persistent_scratch_bytes() const noexcept {
        return static_cast<uint64_t>(fp8_scales_scratch_.size_bytes());
    }

    [[nodiscard]] const __nv_bfloat16* embed_table() const noexcept { return embed_table_; }
    [[nodiscard]] const std::byte* ple_model_proj_w() const noexcept { return ple_model_proj_w_; }
    [[nodiscard]] const __nv_bfloat16* ple_proj_norm_w() const noexcept { return ple_proj_norm_w_; }
    [[nodiscard]] const __nv_bfloat16* final_norm_w() const noexcept { return final_norm_w_; }
    [[nodiscard]] const __nv_bfloat16* embedding_proj_w() const noexcept {
        return embedding_proj_w_;
    }
    [[nodiscard]] const std::vector<TextLayerWeights>& layers() const noexcept { return layers_; }
    [[nodiscard]] const TextCublasLtKeys& cublaslt_keys() const noexcept { return cublaslt_keys_; }
    [[nodiscard]] const attn::AttnNonPagedConfig& swa_attn_cfg() const noexcept {
        return swa_attn_cfg_;
    }
    [[nodiscard]] const attn::AttnNonPagedConfig& global_attn_cfg() const noexcept {
        return global_attn_cfg_;
    }

    [[nodiscard]] warp_vision_mode_t vision_mode() const noexcept { return vision_mode_; }
    [[nodiscard]] warp_audio_mode_t audio_mode() const noexcept { return audio_mode_; }
    [[nodiscard]] const encoders::gemma4_vit::Gemma4ViTConfig& vit_config() const noexcept {
        return vit_cfg_;
    }
    [[nodiscard]] const encoders::gemma4_vit::VisionWeightSource& vision_weights() const noexcept {
        return vision_weights_;
    }
    [[nodiscard]] const encoders::usm_conformer::UsmConformerConfig& audio_config() const noexcept {
        return audio_cfg_;
    }
    [[nodiscard]] const encoders::usm_conformer::AudioWeightSource& audio_weights() const noexcept {
        return audio_weights_;
    }

  private:
    core::PipelineBRuntime* runtime_ = nullptr;
    EmbeddingGemma2Config config_{};
    uint32_t max_context_tokens_ = 2048U;
    uint32_t max_batch_ = 64U;

    VirtualArena embed_arena_;
    VirtualArena dense_arena_;
    ScopedPersistentScratch fp8_scales_scratch_;

    const __nv_bfloat16* embed_table_ = nullptr;
    const std::byte* ple_model_proj_w_ = nullptr;
    const __nv_bfloat16* ple_proj_norm_w_ = nullptr;
    const __nv_bfloat16* final_norm_w_ = nullptr;
    const __nv_bfloat16* embedding_proj_w_ = nullptr;
    std::vector<TextLayerWeights> layers_;

    TextCublasLtKeys cublaslt_keys_{};
    attn::AttnNonPagedConfig swa_attn_cfg_{};
    attn::AttnNonPagedConfig global_attn_cfg_{};

    warp_vision_mode_t vision_mode_ = WARP_VISION_MODE_DISABLED;
    VirtualArena vision_vram_arena_;
    PinnedWarpArena vision_pinned_arena_;
    encoders::gemma4_vit::Gemma4ViTConfig vit_cfg_{};
    encoders::gemma4_vit::VisionWeightSource vision_weights_{};

    warp_audio_mode_t audio_mode_ = WARP_AUDIO_MODE_DISABLED;
    VirtualArena audio_vram_arena_;
    PinnedWarpArena audio_pinned_arena_;
    encoders::usm_conformer::UsmConformerConfig audio_cfg_{};
    encoders::usm_conformer::AudioWeightSource audio_weights_{};
};

} // namespace warp::models::embeddinggemma2
