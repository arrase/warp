#include "embgemma2_config.hpp"

#include <nlohmann/json.hpp>

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <string>
#include <string_view>

namespace warp::models::embeddinggemma2 {
namespace {

inline constexpr int kExpectedVocab = 262144;
inline constexpr int kExpectedHidden = 512;
inline constexpr int kExpectedHiddenPle = 512;
inline constexpr int kExpectedIntermediate = 2048;
inline constexpr int kExpectedEmbedDim = 768;
inline constexpr int kExpectedLayers = 24;
inline constexpr int kExpectedSwaLayers = 20;
inline constexpr int kExpectedGlobalLayers = 4;
inline constexpr int kExpectedHeads = 4;
inline constexpr int kExpectedSwaKvHeads = 2;
inline constexpr int kExpectedSwaHeadDim = 256;
inline constexpr int kExpectedGlobalKvHeads = 1;
inline constexpr int kExpectedGlobalHeadDim = 512;
inline constexpr int kExpectedSlidingWindow = 512;

inline constexpr int kExpectedVisionLayers = 16;
inline constexpr int kExpectedVisionHidden = 768;
inline constexpr int kExpectedVisionHeads = 12;
inline constexpr int kExpectedVisionHeadDim = 64;
inline constexpr int kExpectedVisionFfn = 3072;
inline constexpr int kExpectedVisionPatch = 16;
inline constexpr int kExpectedVisionPool = 3;

inline constexpr int kExpectedAudioLayers = 12;
inline constexpr int kExpectedAudioHidden = 1024;
inline constexpr int kExpectedAudioHeads = 8;
inline constexpr int kExpectedAudioHeadDim = 128;
inline constexpr int kExpectedAudioFfn = 4096;
inline constexpr int kExpectedAudioOutProj = 1536;
inline constexpr int kExpectedAudioConvK = 5;
inline constexpr int kExpectedAudioChunk = 12;
inline constexpr int kExpectedAudioCtxLeft = 13;
inline constexpr int kExpectedAudioCtxRight = 0;
inline constexpr int kExpectedAudioSubC0 = 128;
inline constexpr int kExpectedAudioSubC1 = 32;
inline constexpr int kExpectedAudioFeat = 128;

// Exact IEEE-754 RNE FP32 -> BF16 -> FP32 rounding (sqrt(512) -> 22.625f).
[[nodiscard]] float round_f32_to_bf16_as_f32(float val) noexcept {
    const auto bits = std::bit_cast<uint32_t>(val);
    const uint32_t lsb = (bits >> 16U) & 1U;
    const uint32_t rounded = (bits + 0x7FFFU + lsb) & 0xFFFF0000U;
    return std::bit_cast<float>(rounded);
}

[[nodiscard]] bool read_i32(const nlohmann::json& obj, std::string_view key, int32_t& out) {
    const auto it = obj.find(key);
    if (it == obj.end() || it->is_boolean() || !it->is_number_integer()) {
        return false;
    }
    const int64_t val = it->get<int64_t>();
    if (val < static_cast<int64_t>(std::numeric_limits<int32_t>::min()) ||
        val > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
        return false;
    }
    out = static_cast<int32_t>(val);
    return true;
}

[[nodiscard]] bool read_pos_int(const nlohmann::json& obj, std::string_view key, int& out) {
    int32_t v = 0;
    if (!read_i32(obj, key, v) || v <= 0) {
        return false;
    }
    out = static_cast<int>(v);
    return true;
}

[[nodiscard]] bool read_non_neg_int(const nlohmann::json& obj, std::string_view key, int& out) {
    int32_t v = 0;
    if (!read_i32(obj, key, v) || v < 0) {
        return false;
    }
    out = static_cast<int>(v);
    return true;
}

[[nodiscard]] bool read_u64(const nlohmann::json& obj, std::string_view key, uint64_t& out) {
    const auto it = obj.find(key);
    if (it == obj.end() || it->is_boolean() || !it->is_number_unsigned()) {
        return false;
    }
    out = it->get<uint64_t>();
    return true;
}

[[nodiscard]] bool read_f64(const nlohmann::json& obj, std::string_view key, double& out) {
    const auto it = obj.find(key);
    if (it == obj.end() || it->is_boolean() || !it->is_number()) {
        return false;
    }
    const double val = it->get<double>();
    if (!std::isfinite(val)) {
        return false;
    }
    out = val;
    return true;
}

[[nodiscard]] bool read_bool(const nlohmann::json& obj, std::string_view key, bool& out) {
    const auto it = obj.find(key);
    if (it == obj.end() || !it->is_boolean()) {
        return false;
    }
    out = it->get<bool>();
    return true;
}

[[nodiscard]] bool read_u64_array(const nlohmann::json& obj, std::string_view key,
                                  size_t expected_len, std::vector<uint64_t>& out) {
    out.clear();
    const auto it = obj.find(key);
    if (it == obj.end() || !it->is_array() || it->size() != expected_len) {
        return false;
    }
    out.reserve(expected_len);
    for (const nlohmann::json& item : *it) {
        if (item.is_boolean() || !item.is_number_unsigned()) {
            return false;
        }
        out.push_back(item.get<uint64_t>());
    }
    return true;
}

[[nodiscard]] Result<bool> parse_text_config(const nlohmann::json& tc, EmbeddingGemma2Config& out) {
    if (!read_pos_int(tc, "vocab_size", out.vocab_size) ||
        !read_pos_int(tc, "hidden_size", out.hidden_size) ||
        !read_pos_int(tc, "intermediate_size", out.intermediate_size) ||
        !read_pos_int(tc, "embedding_dim", out.embedding_dim) ||
        !read_pos_int(tc, "num_hidden_layers", out.num_hidden_layers) ||
        !read_pos_int(tc, "num_attention_heads", out.num_attention_heads) ||
        !read_pos_int(tc, "num_key_value_heads", out.swa_num_kv_heads) ||
        !read_pos_int(tc, "head_dim", out.swa_head_dim) ||
        !read_pos_int(tc, "sliding_window", out.sliding_window) ||
        !read_pos_int(tc, "max_position_embeddings", out.max_position_embeddings)) {
        return Result<bool>::failure(
            "embedding_gemma2 text_config missing required positive geometry fields");
    }
    if (!read_pos_int(tc, "hidden_size_per_layer_input", out.hidden_size_per_layer_input)) {
        out.hidden_size_per_layer_input = out.hidden_size;
    }

    double eps = 0.0;
    if (!read_f64(tc, "rms_norm_eps", eps) || eps <= 0.0) {
        return Result<bool>::failure("embedding_gemma2 text_config missing valid rms_norm_eps");
    }
    out.rms_norm_eps = static_cast<float>(eps);

    const auto rope_it = tc.find("rope_parameters");
    if (rope_it == tc.end() || !rope_it->is_object()) {
        return Result<bool>::failure("embedding_gemma2 text_config missing rope_parameters");
    }
    const auto swa_r = rope_it->find("sliding_attention");
    const auto full_r = rope_it->find("full_attention");
    double swa_theta = 0.0;
    double full_theta = 0.0;
    if (swa_r == rope_it->end() || !swa_r->is_object() ||
        !read_f64(*swa_r, "rope_theta", swa_theta) || swa_theta <= 0.0 ||
        full_r == rope_it->end() || !full_r->is_object() ||
        !read_f64(*full_r, "rope_theta", full_theta) || full_theta <= 0.0) {
        return Result<bool>::failure(
            "embedding_gemma2 rope_parameters missing valid sliding/full rope_theta");
    }
    out.swa_rope_theta = static_cast<float>(swa_theta);
    out.global_rope_theta = static_cast<float>(full_theta);

    const auto lt_it = tc.find("layer_types");
    if (lt_it == tc.end() || !lt_it->is_array() ||
        lt_it->size() != static_cast<size_t>(out.num_hidden_layers)) {
        return Result<bool>::failure("embedding_gemma2 text_config missing valid layer_types");
    }

    out.layers.clear();
    out.layers.reserve(lt_it->size());
    int swa_count = 0;
    int global_count = 0;
    for (const nlohmann::json& item : *lt_it) {
        if (!item.is_string()) {
            return Result<bool>::failure("layer_types entry must be a string");
        }
        const std::string_view kind = item.get_ref<const std::string&>();
        if (kind == "sliding_attention") {
            out.layers.push_back(TextLayerConfig{
                .is_global = false,
                .head_dim = out.swa_head_dim,
                .num_kv_heads = out.swa_num_kv_heads,
            });
            ++swa_count;
        } else if (kind == "full_attention") {
            out.layers.push_back(TextLayerConfig{
                .is_global = true,
                .head_dim = out.swa_head_dim,
                .num_kv_heads = out.swa_num_kv_heads,
            });
            ++global_count;
        } else {
            return Result<bool>::failure(
                std::format("unsupported embedding_gemma2 layer_type '{}'", kind));
        }
    }

    if (const auto plc_it = tc.find("per_layer_config"); plc_it != tc.end() && !plc_it->is_null()) {
        if (!plc_it->is_object()) {
            return Result<bool>::failure("text_config.per_layer_config must be a JSON object");
        }
        for (int l = 0; l < out.num_hidden_layers; ++l) {
            auto it = plc_it->find(std::format("{:02}", l));
            if (it == plc_it->end()) {
                it = plc_it->find(std::to_string(l));
            }
            if (it == plc_it->end() || it->is_null()) {
                continue;
            }
            if (!it->is_object()) {
                return Result<bool>::failure("per_layer_config entry must be an object");
            }
            TextLayerConfig& lc = out.layers[static_cast<size_t>(l)];
            if (it->contains("head_dim") && !(*it)["head_dim"].is_null() &&
                !read_pos_int(*it, "head_dim", lc.head_dim)) {
                return Result<bool>::failure("invalid per_layer_config.head_dim");
            }
            if (it->contains("num_key_value_heads") && !(*it)["num_key_value_heads"].is_null() &&
                !read_pos_int(*it, "num_key_value_heads", lc.num_kv_heads)) {
                return Result<bool>::failure("invalid per_layer_config.num_key_value_heads");
            }
        }
    }

    for (const TextLayerConfig& lc : out.layers) {
        if (lc.is_global) {
            out.global_head_dim = lc.head_dim;
            out.global_num_kv_heads = lc.num_kv_heads;
        }
    }

    if (out.vocab_size != kExpectedVocab || out.hidden_size != kExpectedHidden ||
        out.hidden_size_per_layer_input != kExpectedHiddenPle ||
        out.intermediate_size != kExpectedIntermediate || out.embedding_dim != kExpectedEmbedDim ||
        out.num_hidden_layers != kExpectedLayers || swa_count != kExpectedSwaLayers ||
        global_count != kExpectedGlobalLayers || out.num_attention_heads != kExpectedHeads ||
        out.swa_num_kv_heads != kExpectedSwaKvHeads || out.swa_head_dim != kExpectedSwaHeadDim ||
        out.global_num_kv_heads != kExpectedGlobalKvHeads ||
        out.global_head_dim != kExpectedGlobalHeadDim ||
        out.sliding_window != kExpectedSlidingWindow) {
        return Result<bool>::failure(
            "embedding_gemma2 text geometry mismatch against 24L/512H/2048FFN/768D specification");
    }

    for (int l = 0; l < out.num_hidden_layers; ++l) {
        const TextLayerConfig& lc = out.layers[static_cast<size_t>(l)];
        const int exp_hd = lc.is_global ? kExpectedGlobalHeadDim : kExpectedSwaHeadDim;
        const int exp_kv = lc.is_global ? kExpectedGlobalKvHeads : kExpectedSwaKvHeads;
        if (lc.head_dim != exp_hd || lc.num_kv_heads != exp_kv) {
            return Result<bool>::failure(
                std::format("embedding_gemma2 layer {} head geometry mismatch", l));
        }
    }

    const auto h_f64 = static_cast<double>(out.hidden_size);
    out.embed_scale = round_f32_to_bf16_as_f32(static_cast<float>(std::sqrt(h_f64)));
    out.ple_proj_scale = static_cast<float>(1.0 / std::sqrt(h_f64));
    return Result<bool>::success(true);
}

[[nodiscard]] Result<bool> parse_optional_vision(const nlohmann::json& meta, int text_hidden,
                                                 VisionMetaConfig& out) {
    out = VisionMetaConfig{};
    const auto it = meta.find("vision_config");
    if (it == meta.end() || it->is_null()) {
        return Result<bool>::success(true);
    }
    if (!it->is_object()) {
        return Result<bool>::failure(".warp meta vision_config must be a JSON object");
    }
    const nlohmann::json& v = *it;

    double rope_theta = 0.0;
    double eps = 0.0;
    bool use_clipped = false;
    bool fused = false;
    if (!read_pos_int(v, "num_layers", out.num_layers) ||
        !read_pos_int(v, "hidden_size", out.hidden_size) ||
        !read_pos_int(v, "num_heads", out.num_heads) ||
        !read_pos_int(v, "num_kv_heads", out.num_kv_heads) ||
        !read_pos_int(v, "head_dim", out.head_dim) ||
        !read_pos_int(v, "intermediate_size", out.intermediate_size) ||
        !read_pos_int(v, "patch_size", out.patch_size) ||
        !read_pos_int(v, "pooling_kernel_size", out.pooling_kernel_size) ||
        !read_pos_int(v, "position_embedding_size", out.position_embedding_size) ||
        !read_pos_int(v, "max_soft_tokens", out.max_soft_tokens) ||
        !read_pos_int(v, "vision_out_dim", out.vision_out_dim) ||
        !read_i32(v, "boi_token_id", out.boi_token_id) ||
        !read_i32(v, "image_token_id", out.image_token_id) ||
        !read_i32(v, "eoi_token_id", out.eoi_token_id) || !read_f64(v, "rope_theta", rope_theta) ||
        !read_f64(v, "rms_norm_eps", eps) || !read_bool(v, "standardize", out.standardize) ||
        !read_bool(v, "use_clipped_linears", use_clipped) ||
        !read_bool(v, "fused_projections", fused) ||
        !read_u64(v, "non_layer_bytes", out.non_layer_bytes) ||
        !read_u64(v, "max_layer_bytes", out.max_layer_bytes)) {
        return Result<bool>::failure("embedding_gemma2 vision_config missing required fields");
    }

    if (out.num_layers != kExpectedVisionLayers || out.hidden_size != kExpectedVisionHidden ||
        out.num_heads != kExpectedVisionHeads || out.num_kv_heads != kExpectedVisionHeads ||
        out.head_dim != kExpectedVisionHeadDim || out.intermediate_size != kExpectedVisionFfn ||
        out.patch_size != kExpectedVisionPatch || out.pooling_kernel_size != kExpectedVisionPool ||
        out.vision_out_dim != text_hidden || rope_theta <= 0.0 || eps <= 0.0 || out.standardize ||
        use_clipped || !fused) {
        return Result<bool>::failure(
            "embedding_gemma2 vision_config geometry mismatch against 16L/768H/12x64/3072FFN ViT");
    }

    if (!read_u64_array(v, "layer_offsets", static_cast<size_t>(out.num_layers),
                        out.layer_offsets) ||
        !read_u64_array(v, "layer_sizes", static_cast<size_t>(out.num_layers), out.layer_sizes)) {
        return Result<bool>::failure(
            "embedding_gemma2 vision_config missing 16-entry layer_offsets/layer_sizes");
    }

    out.rope_theta = static_cast<float>(rope_theta);
    out.rms_norm_eps = static_cast<float>(eps);
    out.present = true;
    return Result<bool>::success(true);
}

[[nodiscard]] Result<bool> parse_optional_audio(const nlohmann::json& meta, int text_hidden,
                                                AudioMetaConfig& out) {
    out = AudioMetaConfig{};
    const auto it = meta.find("audio_config");
    if (it == meta.end() || it->is_null()) {
        return Result<bool>::success(true);
    }
    if (!it->is_object()) {
        return Result<bool>::failure(".warp meta audio_config must be a JSON object");
    }
    const nlohmann::json& a = *it;

    double logit_cap = 0.0;
    double invalid_val = 0.0;
    double grad_clip = 0.0;
    double res_weight = 0.0;
    double eps = 0.0;
    bool use_clipped = false;
    if (!read_pos_int(a, "num_layers", out.num_layers) ||
        !read_pos_int(a, "hidden_size", out.hidden_size) ||
        !read_pos_int(a, "num_heads", out.num_heads) ||
        !read_pos_int(a, "head_dim", out.head_dim) ||
        !read_pos_int(a, "intermediate_size", out.intermediate_size) ||
        !read_pos_int(a, "output_proj_dims", out.output_proj_dims) ||
        !read_pos_int(a, "audio_out_dim", out.audio_out_dim) ||
        !read_pos_int(a, "feature_size", out.feature_size) ||
        !read_pos_int(a, "conv_kernel_size", out.conv_kernel_size) ||
        !read_pos_int(a, "attention_chunk_size", out.attention_chunk_size) ||
        !read_pos_int(a, "attention_context_left", out.attention_context_left) ||
        !read_non_neg_int(a, "attention_context_right", out.attention_context_right) ||
        !read_pos_int(a, "max_soft_tokens", out.max_soft_tokens) ||
        !read_i32(a, "boa_token_id", out.boa_token_id) ||
        !read_i32(a, "audio_token_id", out.audio_token_id) ||
        !read_i32(a, "eoa_token_id", out.eoa_token_id) ||
        !read_f64(a, "attention_logit_cap", logit_cap) ||
        !read_f64(a, "attention_invalid_logits_value", invalid_val) ||
        !read_f64(a, "gradient_clipping", grad_clip) ||
        !read_f64(a, "residual_weight", res_weight) || !read_f64(a, "rms_norm_eps", eps) ||
        !read_bool(a, "use_clipped_linears", use_clipped) ||
        !read_u64(a, "non_layer_bytes", out.non_layer_bytes) ||
        !read_u64(a, "max_layer_bytes", out.max_layer_bytes)) {
        return Result<bool>::failure("embedding_gemma2 audio_config missing required fields");
    }

    const auto sc_it = a.find("subsampling_conv_channels");
    if (sc_it == a.end() || !sc_it->is_array() || sc_it->size() != 2U ||
        !(*sc_it)[0].is_number_integer() || !(*sc_it)[1].is_number_integer()) {
        return Result<bool>::failure("audio_config missing 2-element subsampling_conv_channels");
    }
    out.subsampling_c0 = (*sc_it)[0].get<int>();
    out.subsampling_c1 = (*sc_it)[1].get<int>();

    if (out.num_layers != kExpectedAudioLayers || out.hidden_size != kExpectedAudioHidden ||
        out.num_heads != kExpectedAudioHeads || out.head_dim != kExpectedAudioHeadDim ||
        out.intermediate_size != kExpectedAudioFfn ||
        out.output_proj_dims != kExpectedAudioOutProj || out.audio_out_dim != text_hidden ||
        out.feature_size != kExpectedAudioFeat || out.subsampling_c0 != kExpectedAudioSubC0 ||
        out.subsampling_c1 != kExpectedAudioSubC1 || out.conv_kernel_size != kExpectedAudioConvK ||
        out.attention_chunk_size != kExpectedAudioChunk ||
        out.attention_context_left != kExpectedAudioCtxLeft ||
        out.attention_context_right != kExpectedAudioCtxRight || logit_cap <= 0.0 ||
        grad_clip <= 0.0 || res_weight <= 0.0 || eps <= 0.0 || !use_clipped) {
        return Result<bool>::failure(
            "embedding_gemma2 audio_config geometry mismatch against 12L USM Conformer");
    }

    if (!read_u64_array(a, "layer_offsets", static_cast<size_t>(out.num_layers),
                        out.layer_offsets) ||
        !read_u64_array(a, "layer_sizes", static_cast<size_t>(out.num_layers), out.layer_sizes)) {
        return Result<bool>::failure(
            "embedding_gemma2 audio_config missing 12-entry layer_offsets/layer_sizes");
    }

    out.attention_logit_cap = static_cast<float>(logit_cap);
    out.attention_invalid_logits_value = static_cast<float>(invalid_val);
    out.gradient_clipping = static_cast<float>(grad_clip);
    out.residual_weight = static_cast<float>(res_weight);
    out.rms_norm_eps = static_cast<float>(eps);
    out.present = true;
    return Result<bool>::success(true);
}

} // namespace

Result<EmbeddingGemma2Config> parse_embedding_gemma2_config(std::string_view meta_json_text) {
    const nlohmann::json meta = nlohmann::json::parse(meta_json_text, nullptr, false);
    if (meta.is_discarded() || !meta.is_object()) {
        return Result<EmbeddingGemma2Config>::failure("failed to parse .warp meta JSON object");
    }

    const auto arch_it = meta.find("arch");
    if (arch_it == meta.end() || !arch_it->is_string() ||
        arch_it->get_ref<const std::string&>() != "embedding_gemma2") {
        return Result<EmbeddingGemma2Config>::failure(".warp meta arch must be 'embedding_gemma2'");
    }

    EmbeddingGemma2Config out{};
    if (const auto id_it = meta.find("model_id"); id_it != meta.end() && id_it->is_string()) {
        out.model_id = id_it->get<std::string>();
    } else {
        out.model_id = "embeddinggemma-2:latest";
    }

    if (const auto vc_it = meta.find("variant_codec"); vc_it != meta.end() && !vc_it->is_null()) {
        if (!vc_it->is_string()) {
            return Result<EmbeddingGemma2Config>::failure(
                ".warp meta variant_codec must be a string");
        }
        const std::string_view vc = vc_it->get_ref<const std::string&>();
        if (vc == "bf16") {
            out.linear_precision = EmbeddingGemma2LinearPrecision::BF16;
        } else if (vc == "fp8") {
            out.linear_precision = EmbeddingGemma2LinearPrecision::FP8;
        } else if (vc == "mxfp8") {
            out.linear_precision = EmbeddingGemma2LinearPrecision::MXFP8;
        } else {
            return Result<EmbeddingGemma2Config>::failure(
                std::format("unsupported embedding_gemma2 variant_codec '{}'", vc));
        }
    }

    const auto hf_it = meta.find("hf_config");
    if (hf_it == meta.end() || !hf_it->is_object()) {
        return Result<EmbeddingGemma2Config>::failure(".warp meta missing hf_config object");
    }
    const nlohmann::json& hf_cfg = *hf_it;
    const nlohmann::json& text_cfg =
        (hf_cfg.contains("text_config") && hf_cfg["text_config"].is_object())
            ? hf_cfg["text_config"]
            : hf_cfg;

    if (auto r = parse_text_config(text_cfg, out); !r.ok()) {
        return Result<EmbeddingGemma2Config>::failure(std::move(r.error));
    }
    if (auto r = parse_optional_vision(meta, out.hidden_size, out.vision); !r.ok()) {
        return Result<EmbeddingGemma2Config>::failure(std::move(r.error));
    }
    if (auto r = parse_optional_audio(meta, out.hidden_size, out.audio); !r.ok()) {
        return Result<EmbeddingGemma2Config>::failure(std::move(r.error));
    }
    return Result<EmbeddingGemma2Config>::success(std::move(out));
}

bool is_supported_mrl_dim(uint32_t dim, uint32_t embedding_dim) noexcept {
    if (dim == 0U || dim == embedding_dim) {
        return true;
    }
    if (embedding_dim == static_cast<uint32_t>(kExpectedEmbedDim)) {
        return dim == 128U || dim == 256U || dim == 512U || dim == 768U;
    }
    return false;
}

} // namespace warp::models::embeddinggemma2
