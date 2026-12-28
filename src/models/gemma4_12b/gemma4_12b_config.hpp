#pragma once

#include "warp/result.hpp"
#include "warp/sampling/sampling_types.hpp"
#include "warp/warp_vocab.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace warp::models::gemma4_12b {

struct ModelDims {
    int32_t vocab_size = 262144;
    int32_t hidden_size = 3840;
    int32_t intermediate_size = 15360;
    int32_t num_hidden_layers = 48;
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
    float embed_scale = 62.0F;
    bool tie_word_embeddings = true;
};

struct LayerSchedule {
    std::vector<bool> is_global;
    std::vector<int> group_index;
};

struct Gemma4_12bUnifiedConfig {
    bool present = false;
    int32_t patch_size = 16;
    int32_t pooling_kernel_size = 3;
    int32_t max_soft_tokens = 280;
    int32_t mm_embed_dim = 3840;
    int32_t mm_posemb_size = 1120;
    int32_t output_proj_dims = 3840;
    float layer_norm_eps = 1.0e-5F;
    float vision_rms_norm_eps = 1.0e-6F;
    int32_t boi_token_id = 255999;
    int32_t image_token_id = 258880;
    int32_t eoi_token_id = 258882;

    int32_t audio_embed_dim = 640;
    int32_t audio_samples_per_token = 640;
    int32_t audio_seq_length = 750;
    int32_t sampling_rate = 16000;
    float audio_rms_norm_eps = 1.0e-6F;
    int32_t boa_token_id = 256000;
    int32_t audio_token_id = 258881;
    int32_t eoa_token_id = 258883;
};

struct Gemma4_12bConfig {
    std::string model_id;
    ModelDims dims{};
    int32_t num_key_value_heads = 8;
    int32_t num_global_key_value_heads = 1;
    int32_t head_dim = 256;
    int32_t global_head_dim = 512;
    int32_t sliding_window = 1024;
    float final_logit_softcapping = 30.0F;
    bool attention_k_eq_v = true;
    int num_swa_layers = 40;
    int num_global_layers = 8;
    RotaryConfig rope{};
    NormEmbedConfig norm{};
    LayerSchedule layers{};
    sampling::ReasoningDialect dialect{};
    Gemma4_12bUnifiedConfig unified{};
};

[[nodiscard]] Result<Gemma4_12bConfig> parse_gemma4_12b_config(std::string_view meta_json_text,
                                                               const WarpVocabTable& vocab);

} // namespace warp::models::gemma4_12b
