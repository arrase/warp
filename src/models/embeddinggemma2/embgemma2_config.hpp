#pragma once

#include "warp/result.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace warp::models::embeddinggemma2 {

enum class EmbeddingGemma2LinearPrecision : uint8_t {
    BF16 = 0U,
    FP8 = 1U,
    MXFP8 = 2U,
};

struct TextLayerConfig {
    bool is_global = false;
    int head_dim = 256;
    int num_kv_heads = 2;
};

struct MediaSlabLayout {
    uint64_t non_layer_bytes = 0ULL;
    uint64_t max_layer_bytes = 0ULL;
    std::vector<uint64_t> layer_offsets;
    std::vector<uint64_t> layer_sizes;
};

struct VisionSpecialTokens {
    int32_t boi_token_id = 0;
    int32_t image_token_id = 0;
    int32_t eoi_token_id = 0;
};

struct VisionMetaConfig {
    bool present = false;
    int num_layers = 16;
    int hidden_size = 768;
    int num_heads = 12;
    int num_kv_heads = 12;
    int head_dim = 64;
    int intermediate_size = 3072;
    int patch_size = 16;
    int pooling_kernel_size = 3;
    int position_embedding_size = 10240;
    int max_soft_tokens = 280;
    int vision_out_dim = 512;
    float rope_theta = 100.0F;
    float rms_norm_eps = 1.0e-6F;
    bool standardize = false;
    VisionSpecialTokens tokens{};
    MediaSlabLayout slabs{};
};

struct AudioDspConfig {
    int feature_size = 128;
    int subsampling_c0 = 128;
    int subsampling_c1 = 32;
    int conv_kernel_size = 5;
    int max_mel_frames = 2999;
    int max_soft_tokens = 750;
};

struct AudioAttnConfig {
    int chunk_size = 12;
    int context_left = 13;
    int context_right = 0;
    float logit_cap = 50.0F;
    float invalid_logits_value = -1.0e9F;
    float gradient_clipping = 1.0e10F;
    float residual_weight = 0.5F;
    float rms_norm_eps = 1.0e-6F;
};

struct AudioSpecialTokens {
    int32_t boa_token_id = 0;
    int32_t audio_token_id = 0;
    int32_t eoa_token_id = 0;
};

struct AudioMetaConfig {
    bool present = false;
    int num_layers = 12;
    int hidden_size = 1024;
    int num_heads = 8;
    int head_dim = 128;
    int intermediate_size = 4096;
    int output_proj_dims = 1536;
    int audio_out_dim = 512;
    AudioDspConfig dsp{};
    AudioAttnConfig attn{};
    AudioSpecialTokens tokens{};
    MediaSlabLayout slabs{};
};

struct TextAttnConfig {
    int num_attention_heads = 4;
    int swa_num_kv_heads = 2;
    int swa_head_dim = 256;
    int global_num_kv_heads = 1;
    int global_head_dim = 512;
    int sliding_window = 512;
    float swa_rope_theta = 10000.0F;
    float global_rope_theta = 1000000.0F;
};

struct TextNormScales {
    float rms_norm_eps = 1.0e-6F;
    float embed_scale = 22.625F;
    float ple_proj_scale = 0.0441941738F;
};

struct EmbeddingGemma2Config {
    std::string model_id;
    EmbeddingGemma2LinearPrecision linear_precision = EmbeddingGemma2LinearPrecision::BF16;

    int vocab_size = 262144;
    int hidden_size = 512;
    int hidden_size_per_layer_input = 512;
    int intermediate_size = 2048;
    int embedding_dim = 768;
    int num_hidden_layers = 24;
    int max_position_embeddings = 262144;

    TextAttnConfig attn{};
    TextNormScales norm{};
    std::vector<TextLayerConfig> layers;
    VisionMetaConfig vision{};
    AudioMetaConfig audio{};
};

[[nodiscard]] Result<EmbeddingGemma2Config>
parse_embedding_gemma2_config(std::string_view meta_json_text);

[[nodiscard]] bool is_supported_mrl_dim(uint32_t dim, uint32_t embedding_dim) noexcept;

} // namespace warp::models::embeddinggemma2
