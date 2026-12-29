#include "embeddinggemma2/embgemma2_config.hpp"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <format>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace warp::models::embeddinggemma2 {
namespace {

[[nodiscard]] nlohmann::json make_valid_text_config() {
    nlohmann::json layer_types = nlohmann::json::array();
    nlohmann::json per_layer = nlohmann::json::object();
    for (int l = 0; l < 24; ++l) {
        const bool is_global = ((l % 6) == 5);
        layer_types.push_back(is_global ? "full_attention" : "sliding_attention");
        if (is_global) {
            const std::string key = (l == 5) ? "5" : std::format("{:02}", l);
            per_layer[key] = {{"head_dim", 512}, {"num_key_value_heads", 1}};
        }
    }
    per_layer["00"] = nullptr;

    return nlohmann::json{
        {"vocab_size", 262144},
        {"hidden_size", 512},
        {"hidden_size_per_layer_input", 512},
        {"intermediate_size", 2048},
        {"embedding_dim", 768},
        {"num_hidden_layers", 24},
        {"num_attention_heads", 4},
        {"num_key_value_heads", 2},
        {"head_dim", 256},
        {"sliding_window", 512},
        {"max_position_embeddings", 262144},
        {"rms_norm_eps", 1.0e-6},
        {"rope_parameters",
         {
             {"sliding_attention", {{"rope_theta", 10000.0}}},
             {"full_attention", {{"rope_theta", 1000000.0}}},
         }},
        {"layer_types", std::move(layer_types)},
        {"per_layer_config", std::move(per_layer)},
    };
}

[[nodiscard]] nlohmann::json make_valid_vision_config() {
    nlohmann::json offsets = nlohmann::json::array();
    nlohmann::json sizes = nlohmann::json::array();
    for (uint64_t l = 0U; l < 16U; ++l) {
        offsets.push_back(4096ULL + (l * 8192ULL));
        sizes.push_back(8192ULL);
    }
    return nlohmann::json{
        {"num_layers", 16},
        {"hidden_size", 768},
        {"num_heads", 12},
        {"num_kv_heads", 12},
        {"head_dim", 64},
        {"intermediate_size", 3072},
        {"patch_size", 16},
        {"pooling_kernel_size", 3},
        {"position_embedding_size", 10240},
        {"max_soft_tokens", 280},
        {"vision_out_dim", 512},
        {"boi_token_id", 255999},
        {"image_token_id", 258880},
        {"eoi_token_id", 258882},
        {"rope_theta", 100.0},
        {"rms_norm_eps", 1.0e-6},
        {"standardize", false},
        {"use_clipped_linears", false},
        {"fused_projections", true},
        {"non_layer_bytes", 4096ULL},
        {"max_layer_bytes", 8192ULL},
        {"layer_offsets", std::move(offsets)},
        {"layer_sizes", std::move(sizes)},
    };
}

[[nodiscard]] nlohmann::json make_valid_audio_config() {
    nlohmann::json offsets = nlohmann::json::array();
    nlohmann::json sizes = nlohmann::json::array();
    for (uint64_t l = 0U; l < 12U; ++l) {
        offsets.push_back(2048ULL + (l * 4096ULL));
        sizes.push_back(4096ULL);
    }
    return nlohmann::json{
        {"num_layers", 12},
        {"hidden_size", 1024},
        {"num_heads", 8},
        {"head_dim", 128},
        {"intermediate_size", 4096},
        {"output_proj_dims", 1536},
        {"audio_out_dim", 512},
        {"feature_size", 128},
        {"subsampling_conv_channels", nlohmann::json::array({128, 32})},
        {"conv_kernel_size", 5},
        {"attention_chunk_size", 12},
        {"attention_context_left", 13},
        {"attention_context_right", 0},
        {"max_soft_tokens", 750},
        {"boa_token_id", 256000},
        {"audio_token_id", 258881},
        {"eoa_token_id", 258883},
        {"attention_logit_cap", 50.0},
        {"attention_invalid_logits_value", -1.0e9},
        {"gradient_clipping", 1.0e10},
        {"residual_weight", 0.5},
        {"rms_norm_eps", 1.0e-6},
        {"use_clipped_linears", true},
        {"non_layer_bytes", 2048ULL},
        {"max_layer_bytes", 4096ULL},
        {"layer_offsets", std::move(offsets)},
        {"layer_sizes", std::move(sizes)},
    };
}

[[nodiscard]] nlohmann::json make_valid_meta(bool include_vision = true, bool include_audio = true,
                                             std::string_view variant_codec = "bf16") {
    nlohmann::json meta{
        {"arch", "embedding_gemma2"},
        {"model_id", "embeddinggemma-2:custom"},
        {"variant_codec", variant_codec},
        {"hf_config", {{"text_config", make_valid_text_config()}}},
    };
    if (include_vision) {
        meta["vision_config"] = make_valid_vision_config();
    }
    if (include_audio) {
        meta["audio_config"] = make_valid_audio_config();
    }
    return meta;
}

TEST(EmbeddingGemma2ConfigTest, ParsesValidTrimodalVariantsAndFlatHfConfig) {
    using enum EmbeddingGemma2LinearPrecision;

    for (const auto& [codec_str, expected_prec] :
         std::vector<std::pair<std::string_view, EmbeddingGemma2LinearPrecision>>{
             {"bf16", BF16},
             {"fp8", FP8},
             {"mxfp8", MXFP8},
         }) {
        const auto res =
            parse_embedding_gemma2_config(make_valid_meta(true, true, codec_str).dump());
        ASSERT_TRUE(res.ok()) << res.error;
        const EmbeddingGemma2Config& cfg = *res.value;
        EXPECT_EQ(cfg.model_id, "embeddinggemma-2:custom");
        EXPECT_EQ(cfg.linear_precision, expected_prec);
        EXPECT_EQ(cfg.vocab_size, 262144);
        EXPECT_EQ(cfg.hidden_size, 512);
        EXPECT_EQ(cfg.hidden_size_per_layer_input, 512);
        EXPECT_EQ(cfg.intermediate_size, 2048);
        EXPECT_EQ(cfg.embedding_dim, 768);
        EXPECT_EQ(cfg.num_hidden_layers, 24);
        EXPECT_EQ(cfg.attn.num_attention_heads, 4);
        EXPECT_EQ(cfg.attn.swa_num_kv_heads, 2);
        EXPECT_EQ(cfg.attn.swa_head_dim, 256);
        EXPECT_EQ(cfg.attn.global_num_kv_heads, 1);
        EXPECT_EQ(cfg.attn.global_head_dim, 512);
        EXPECT_EQ(cfg.attn.sliding_window, 512);
        EXPECT_FLOAT_EQ(cfg.attn.swa_rope_theta, 10000.0F);
        EXPECT_FLOAT_EQ(cfg.attn.global_rope_theta, 1000000.0F);
        EXPECT_FLOAT_EQ(cfg.norm.rms_norm_eps, 1.0e-6F);
        EXPECT_FLOAT_EQ(cfg.norm.embed_scale, 22.625F);
        EXPECT_NEAR(cfg.norm.ple_proj_scale, static_cast<float>(1.0 / std::sqrt(512.0)), 1.0e-7F);
        ASSERT_EQ(cfg.layers.size(), 24U);
        EXPECT_FALSE(cfg.layers[0].is_global);
        EXPECT_EQ(cfg.layers[0].head_dim, 256);
        EXPECT_EQ(cfg.layers[0].num_kv_heads, 2);
        EXPECT_TRUE(cfg.layers[5].is_global);
        EXPECT_EQ(cfg.layers[5].head_dim, 512);
        EXPECT_EQ(cfg.layers[5].num_kv_heads, 1);

        EXPECT_TRUE(cfg.vision.present);
        EXPECT_EQ(cfg.vision.num_layers, 16);
        EXPECT_EQ(cfg.vision.tokens.image_token_id, 258880);
        EXPECT_EQ(cfg.vision.slabs.layer_offsets.size(), 16U);
        EXPECT_EQ(cfg.vision.slabs.layer_sizes.size(), 16U);

        EXPECT_TRUE(cfg.audio.present);
        EXPECT_EQ(cfg.audio.num_layers, 12);
        EXPECT_EQ(cfg.audio.dsp.subsampling_c0, 128);
        EXPECT_EQ(cfg.audio.dsp.subsampling_c1, 32);
        EXPECT_EQ(cfg.audio.attn.chunk_size, 12);
        EXPECT_EQ(cfg.audio.tokens.audio_token_id, 258881);
        EXPECT_EQ(cfg.audio.slabs.layer_offsets.size(), 12U);
        EXPECT_EQ(cfg.audio.slabs.layer_sizes.size(), 12U);
    }

    // Flat hf_config without text_config wrapper, omitted model_id/variant_codec/ple_hidden/media.
    nlohmann::json text_only{
        {"arch", "embedding_gemma2"},
        {"variant_codec", nullptr},
        {"hf_config", make_valid_text_config()},
        {"vision_config", nullptr},
        {"audio_config", nullptr},
    };
    text_only["hf_config"].erase("hidden_size_per_layer_input");
    const auto res = parse_embedding_gemma2_config(text_only.dump());
    ASSERT_TRUE(res.ok()) << res.error;
    EXPECT_EQ(res.value->model_id, "embeddinggemma-2:latest");
    EXPECT_EQ(res.value->linear_precision, BF16);
    EXPECT_EQ(res.value->hidden_size_per_layer_input, 512);
    EXPECT_FALSE(res.value->vision.present);
    EXPECT_FALSE(res.value->audio.present);
}

TEST(EmbeddingGemma2ConfigTest, SupportedMrlDimensions) {
    EXPECT_TRUE(is_supported_mrl_dim(0U, 768U));
    EXPECT_TRUE(is_supported_mrl_dim(128U, 768U));
    EXPECT_TRUE(is_supported_mrl_dim(256U, 768U));
    EXPECT_TRUE(is_supported_mrl_dim(512U, 768U));
    EXPECT_TRUE(is_supported_mrl_dim(768U, 768U));
    EXPECT_FALSE(is_supported_mrl_dim(64U, 768U));
    EXPECT_FALSE(is_supported_mrl_dim(384U, 768U));
    EXPECT_FALSE(is_supported_mrl_dim(1024U, 768U));

    EXPECT_TRUE(is_supported_mrl_dim(0U, 512U));
    EXPECT_TRUE(is_supported_mrl_dim(512U, 512U));
    EXPECT_FALSE(is_supported_mrl_dim(256U, 512U));
}

TEST(EmbeddingGemma2ConfigTest, RejectsInvalidTopLevelFields) {
    EXPECT_FALSE(parse_embedding_gemma2_config("{bad json").ok());
    EXPECT_FALSE(parse_embedding_gemma2_config("[]").ok());

    nlohmann::json bad_arch = make_valid_meta(false, false);
    bad_arch["arch"] = "gemma4";
    EXPECT_FALSE(parse_embedding_gemma2_config(bad_arch.dump()).ok());

    nlohmann::json bad_vc_type = make_valid_meta(false, false);
    bad_vc_type["variant_codec"] = 42;
    EXPECT_FALSE(parse_embedding_gemma2_config(bad_vc_type.dump()).ok());

    nlohmann::json bad_vc_val = make_valid_meta(false, false);
    bad_vc_val["variant_codec"] = "int4";
    EXPECT_FALSE(parse_embedding_gemma2_config(bad_vc_val.dump()).ok());

    nlohmann::json missing_hf = make_valid_meta(false, false);
    missing_hf.erase("hf_config");
    EXPECT_FALSE(parse_embedding_gemma2_config(missing_hf.dump()).ok());
}

TEST(EmbeddingGemma2ConfigTest, RejectsInvalidTextConfigBranches) {
    auto expect_text_fail = [](const auto& mutator) {
        nlohmann::json meta = make_valid_meta(false, false);
        mutator(meta["hf_config"]["text_config"]);
        EXPECT_FALSE(parse_embedding_gemma2_config(meta.dump()).ok());
    };

    expect_text_fail([](nlohmann::json& tc) { tc.erase("vocab_size"); });
    expect_text_fail([](nlohmann::json& tc) { tc["vocab_size"] = true; });
    expect_text_fail([](nlohmann::json& tc) {
        tc["vocab_size"] = static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1LL;
    });
    expect_text_fail([](nlohmann::json& tc) { tc["hidden_size"] = 0; });
    expect_text_fail([](nlohmann::json& tc) { tc["rms_norm_eps"] = 0.0; });
    expect_text_fail([](nlohmann::json& tc) { tc["rms_norm_eps"] = "1e-6"; });
    expect_text_fail([](nlohmann::json& tc) { tc.erase("rope_parameters"); });
    expect_text_fail([](nlohmann::json& tc) {
        tc["rope_parameters"]["sliding_attention"]["rope_theta"] = -1.0;
    });
    expect_text_fail([](nlohmann::json& tc) { tc["rope_parameters"].erase("full_attention"); });
    expect_text_fail([](nlohmann::json& tc) {
        tc["layer_types"] = nlohmann::json::array({"sliding_attention"});
    });
    expect_text_fail([](nlohmann::json& tc) { tc["layer_types"][0] = 123; });
    expect_text_fail([](nlohmann::json& tc) { tc["layer_types"][0] = "linear_attention"; });
    expect_text_fail([](nlohmann::json& tc) { tc["per_layer_config"] = nlohmann::json::array(); });
    expect_text_fail([](nlohmann::json& tc) { tc["per_layer_config"]["05"] = 7; });
    expect_text_fail([](nlohmann::json& tc) { tc["per_layer_config"]["5"]["head_dim"] = 0; });
    expect_text_fail(
        [](nlohmann::json& tc) { tc["per_layer_config"]["5"]["num_key_value_heads"] = -2; });
    expect_text_fail([](nlohmann::json& tc) { tc["vocab_size"] = 1024; });
    expect_text_fail(
        [](nlohmann::json& tc) { tc["per_layer_config"]["01"] = {{"head_dim", 128}}; });
    expect_text_fail([](nlohmann::json& tc) { tc.erase("per_layer_config"); });
}

TEST(EmbeddingGemma2ConfigTest, RejectsInvalidVisionAndAudioConfigs) {
    // Vision non-object and bad fields.
    {
        nlohmann::json meta = make_valid_meta(true, false);
        meta["vision_config"] = 99;
        EXPECT_FALSE(parse_embedding_gemma2_config(meta.dump()).ok());
    }
    auto expect_vis_fail = [](const auto& mutator) {
        nlohmann::json meta = make_valid_meta(true, false);
        mutator(meta["vision_config"]);
        EXPECT_FALSE(parse_embedding_gemma2_config(meta.dump()).ok());
    };
    expect_vis_fail([](nlohmann::json& v) { v.erase("num_layers"); });
    expect_vis_fail([](nlohmann::json& v) { v["standardize"] = "no"; });
    expect_vis_fail([](nlohmann::json& v) { v["non_layer_bytes"] = -1; });
    expect_vis_fail([](nlohmann::json& v) { v["non_layer_bytes"] = true; });
    expect_vis_fail([](nlohmann::json& v) { v["standardize"] = true; });
    expect_vis_fail([](nlohmann::json& v) { v["use_clipped_linears"] = true; });
    expect_vis_fail([](nlohmann::json& v) { v["fused_projections"] = false; });
    expect_vis_fail([](nlohmann::json& v) { v["vision_out_dim"] = 768; });
    expect_vis_fail([](nlohmann::json& v) { v["layer_offsets"] = nlohmann::json::array({0ULL}); });
    expect_vis_fail([](nlohmann::json& v) { v["layer_sizes"][0] = -4; });
    expect_vis_fail([](nlohmann::json& v) { v["layer_sizes"][0] = false; });

    // Audio non-object and bad fields.
    {
        nlohmann::json meta = make_valid_meta(false, true);
        meta["audio_config"] = "bad";
        EXPECT_FALSE(parse_embedding_gemma2_config(meta.dump()).ok());
    }
    auto expect_aud_fail = [](const auto& mutator) {
        nlohmann::json meta = make_valid_meta(false, true);
        mutator(meta["audio_config"]);
        EXPECT_FALSE(parse_embedding_gemma2_config(meta.dump()).ok());
    };
    expect_aud_fail([](nlohmann::json& a) { a.erase("num_layers"); });
    expect_aud_fail([](nlohmann::json& a) { a["attention_context_right"] = -1; });
    expect_aud_fail(
        [](nlohmann::json& a) { a["subsampling_conv_channels"] = nlohmann::json::array({128}); });
    expect_aud_fail([](nlohmann::json& a) {
        a["subsampling_conv_channels"] = nlohmann::json::array({128, "32"});
    });
    expect_aud_fail([](nlohmann::json& a) { a["use_clipped_linears"] = false; });
    expect_aud_fail([](nlohmann::json& a) { a["audio_out_dim"] = 256; });
    expect_aud_fail([](nlohmann::json& a) { a["attention_logit_cap"] = 0.0; });
    expect_aud_fail([](nlohmann::json& a) { a["layer_offsets"] = nlohmann::json::array(); });
    expect_aud_fail([](nlohmann::json& a) { a["layer_sizes"][0] = "bad"; });
}

} // namespace
} // namespace warp::models::embeddinggemma2
