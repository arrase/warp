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
};

[[nodiscard]] Result<Gemma4_12bConfig> parse_gemma4_12b_config(std::string_view meta_json_text,
                                                               const WarpVocabTable& vocab);

} // namespace warp::models::gemma4_12b
