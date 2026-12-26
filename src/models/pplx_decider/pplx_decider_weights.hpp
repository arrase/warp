#pragma once

#include "pplx_decider_engine.hpp"

#include "warp/attn/attn_types.hpp"
#include "warp/core/classify_facade.hpp"
#include "warp/core/pipeline_a_runtime.hpp"
#include "warp/cublaslt_executor.hpp"
#include "warp/gdn/gdn_types.hpp"
#include "warp/kernels/elementwise.hpp"
#include "warp/kernels/nvfp4_gemm.hpp"
#include "warp/result.hpp"
#include "warp/vmm_arenas.hpp"
#include "warp/warp_loader.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace warp::models::pplx_decider {

enum class PplxWeightFormat : uint8_t {
    WarpNvfp4Fp8 = 0U,
    SafetensorsBf16 = 1U,
};

struct PplxDecider4bConfig {
    std::string model_id = "pplx-decider:4b";
    int vocab_size = 248320;
    int hidden_size = 2560;
    int intermediate_size = 9216;
    int num_hidden_layers = 32;
    int num_attention_heads = 16;
    int num_key_value_heads = 4;
    int head_dim = 256;
    double partial_rotary_factor = 0.25;
    double rope_theta = 1.0e7;
    int linear_num_key_heads = 16;
    int linear_num_value_heads = 32;
    int linear_key_head_dim = 128;
    int linear_value_head_dim = 128;
    int linear_conv_kernel_dim = 4;
    float rms_norm_eps = 1.0e-6F;
    int max_position_embeddings = 262144;
    int num_readout_classes = 255;
    double readout_temperature = 1.3302962111834522;
    std::vector<bool> is_full_attention;
    std::vector<std::string> readout_codes;
};

struct Fp8OrBf16Weight {
    const std::byte* data = nullptr;
    const std::byte* dev_scale = nullptr; // 256 B-aligned device float* for FP8; nullptr for BF16
    float global_scale = 0.0F;
    int64_t n = 0LL;
    int64_t k = 0LL;
};

struct Nvfp4OrBf16Weight {
    const std::byte* codes = nullptr;  // Packed E2M1 for NVFP4, BF16 weights for Safetensors
    const std::byte* scales = nullptr; // 128x4 UE4M3 scales for NVFP4; nullptr for BF16
    float global_scale = 0.0F;
    int64_t n = 0LL;
    int64_t k = 0LL;
};

struct PplxLayerWeights {
    bool is_full_attention = false;

    const __nv_bfloat16* input_layernorm_w = nullptr;
    const __nv_bfloat16* post_attention_layernorm_w = nullptr;

    // GDN (linear_attention) weights
    Fp8OrBf16Weight in_proj_qkv{};
    Fp8OrBf16Weight in_proj_z{};
    const __nv_bfloat16* in_proj_a_w = nullptr;
    const __nv_bfloat16* in_proj_b_w = nullptr;
    const __nv_bfloat16* conv1d_w = nullptr;
    const float* a_log_f32 = nullptr;   // Persistent scratch FP32 [n_v_heads]
    const float* dt_bias_f32 = nullptr; // Persistent scratch FP32 [n_v_heads]
    const __nv_bfloat16* gdn_norm_w = nullptr;
    Fp8OrBf16Weight gdn_out_proj{};

    // Full Gated Attention weights
    Fp8OrBf16Weight q_proj{};
    Fp8OrBf16Weight k_proj{};
    Fp8OrBf16Weight v_proj{};
    const __nv_bfloat16* q_norm_w = nullptr;
    const __nv_bfloat16* k_norm_w = nullptr;
    Fp8OrBf16Weight o_proj{};

    // MLP weights
    bool has_fused_gate_up = false;
    Nvfp4OrBf16Weight gate_up_proj{};
    Nvfp4OrBf16Weight gate_proj{};
    Nvfp4OrBf16Weight up_proj{};
    Nvfp4OrBf16Weight down_proj{};
};

struct PplxCublasLtKeys {
    CublasLtAlgoKey readout_decode{};
    CublasLtAlgoKey readout_prefill{};
    bool has_readout_prefill = false;

    // FP8 (or BF16 in Safetensors mode) projection keys (Decode + Prefill)
    CublasLtAlgoKey proj_8192_2560_decode{};
    CublasLtAlgoKey proj_8192_2560_prefill{};
    CublasLtAlgoKey proj_4096_2560_decode{};
    CublasLtAlgoKey proj_4096_2560_prefill{};
    CublasLtAlgoKey proj_1024_2560_decode{};
    CublasLtAlgoKey proj_1024_2560_prefill{};
    CublasLtAlgoKey proj_2560_4096_decode{};
    CublasLtAlgoKey proj_2560_4096_prefill{};

    // MLP keys (NVFP4 in .warp, BF16 in Safetensors)
    CublasLtAlgoKey mlp_down_decode{}; // Used for BF16 small-M; NVFP4 always uses Prefill
    CublasLtAlgoKey mlp_down_prefill{};
    bool has_mlp_down_decode = false;
    CublasLtAlgoKey mlp_split_decode{};
    CublasLtAlgoKey mlp_split_prefill{};
    bool has_mlp_split = false;
};

class PplxDecider4bWeights {
  public:
    [[nodiscard]] static Result<std::unique_ptr<PplxDecider4bWeights>>
    load(const PplxDecider4bOptions& options);

    ~PplxDecider4bWeights() noexcept = default;

    PplxDecider4bWeights(const PplxDecider4bWeights&) = delete;
    PplxDecider4bWeights& operator=(const PplxDecider4bWeights&) = delete;
    PplxDecider4bWeights(PplxDecider4bWeights&&) = delete;
    PplxDecider4bWeights& operator=(PplxDecider4bWeights&&) = delete;

    [[nodiscard]] PplxWeightFormat format() const noexcept { return format_; }
    [[nodiscard]] bool is_quantized() const noexcept {
        return format_ == PplxWeightFormat::WarpNvfp4Fp8;
    }
    [[nodiscard]] const PplxDecider4bConfig& config() const noexcept { return config_; }
    [[nodiscard]] const core::ClassifyModelSpec& spec() const noexcept { return spec_; }
    [[nodiscard]] core::PipelineARuntime& runtime() noexcept { return *runtime_; }
    [[nodiscard]] const core::PipelineARuntime& runtime() const noexcept { return *runtime_; }
    [[nodiscard]] VirtualArena& weight_arena() noexcept { return weight_arena_; }
    [[nodiscard]] const VirtualArena& weight_arena() const noexcept { return weight_arena_; }

    [[nodiscard]] const gdn::GdnConfig& gdn_cfg() const noexcept { return gdn_cfg_; }
    [[nodiscard]] const gdn::GdnLayerGeometry& gdn_geom() const noexcept { return gdn_geom_; }
    [[nodiscard]] const attn::AttnNonPagedConfig& attn_cfg_varlen() const noexcept {
        return attn_cfg_varlen_;
    }
    [[nodiscard]] const attn::AttnNonPagedConfig& attn_cfg_isolated() const noexcept {
        return attn_cfg_isolated_;
    }
    [[nodiscard]] const kernels::RopeTab& rope_tab() const noexcept { return rope_tab_; }
    [[nodiscard]] const kernels::Fp8GemmCalibration& fp8_cal() const noexcept { return fp8_cal_; }
    [[nodiscard]] const kernels::Nvfp4GemmCalibration& nvfp4_cal() const noexcept {
        return nvfp4_cal_;
    }
    [[nodiscard]] const PplxCublasLtKeys& cublaslt_keys() const noexcept { return keys_; }

    [[nodiscard]] const __nv_bfloat16* embed_table() const noexcept { return embed_table_; }
    [[nodiscard]] const __nv_bfloat16* final_norm_w() const noexcept { return final_norm_w_; }
    [[nodiscard]] const std::byte* readout_w() const noexcept { return readout_w_; }
    [[nodiscard]] const float* d_beta_zero() const noexcept { return d_beta_zero_; }
    [[nodiscard]] const std::vector<PplxLayerWeights>& layers() const noexcept { return layers_; }
    [[nodiscard]] size_t loaded_visual_tensors() const noexcept { return loaded_visual_tensors_; }
    [[nodiscard]] uint64_t persistent_scratch_bytes() const noexcept;
    [[nodiscard]] warp_status_t reconfigure_rope(int new_max_context_tokens, cudaStream_t stream);

  private:
    struct PrivateTag {};

  public:
    explicit PplxDecider4bWeights(PrivateTag) noexcept {}

  private:
    [[nodiscard]] Result<bool> load_from_warp(const std::string& model_path,
                                              uint32_t max_context_tokens);
    [[nodiscard]] Result<bool> load_from_safetensors(const std::string& model_path,
                                                     uint32_t max_context_tokens);
    [[nodiscard]] Result<bool> finish_common_setup(uint32_t max_context_tokens,
                                                   uint64_t active_weight_bytes);

    core::PipelineARuntime* runtime_ = nullptr;

    VirtualArena weight_arena_;
    PinnedWarpArena embed_pinned_arena_;

    ScopedPersistentScratch rope_lo_scratch_;
    ScopedPersistentScratch rope_hi_scratch_;
    ScopedPersistentScratch gdn_params_f32_scratch_;
    ScopedPersistentScratch dev_scales_scratch_;

    PplxWeightFormat format_ = PplxWeightFormat::WarpNvfp4Fp8;
    PplxDecider4bConfig config_{};
    core::ClassifyModelSpec spec_{};
    gdn::GdnConfig gdn_cfg_{};
    gdn::GdnLayerGeometry gdn_geom_{};
    attn::AttnNonPagedConfig attn_cfg_varlen_{};
    attn::AttnNonPagedConfig attn_cfg_isolated_{};
    kernels::RopeTab rope_tab_{};
    kernels::Fp8GemmCalibration fp8_cal_{};
    kernels::Nvfp4GemmCalibration nvfp4_cal_{};
    PplxCublasLtKeys keys_{};

    const __nv_bfloat16* embed_table_ = nullptr;
    const __nv_bfloat16* final_norm_w_ = nullptr;
    const std::byte* readout_w_ = nullptr;
    const float* d_beta_zero_ = nullptr;
    std::vector<PplxLayerWeights> layers_;
    size_t loaded_visual_tensors_ = 0U;
};

} // namespace warp::models::pplx_decider
