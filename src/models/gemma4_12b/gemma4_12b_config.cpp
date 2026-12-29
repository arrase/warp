#include "gemma4_12b_config.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <format>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace warp::models::gemma4_12b {
namespace {

inline constexpr int32_t kExpectedLayers = 48;
inline constexpr int32_t kExpectedSwaLayers = 40;
inline constexpr int32_t kExpectedGlobalLayers = 8;
inline constexpr int32_t kExpectedHidden = 3840;
inline constexpr int32_t kExpectedIntermediate = 15360;
inline constexpr int32_t kExpectedHeads = 16;
inline constexpr int32_t kExpectedSwaKvHeads = 8;
inline constexpr int32_t kExpectedGlobalKvHeads = 1;
inline constexpr int32_t kExpectedSwaHeadDim = 256;
inline constexpr int32_t kExpectedGlobalHeadDim = 512;
inline constexpr int32_t kExpectedVocab = 262144;
inline constexpr int32_t kExpectedSlidingWindow = 1024;

// Exact IEEE-754 round-to-nearest-even from FP32 to BF16, returned as FP32.
[[nodiscard]] float round_f32_to_bf16_as_f32(float val) noexcept {
    const auto bits = std::bit_cast<uint32_t>(val);
    const uint32_t lsb = (bits >> 16U) & 1U;
    const uint32_t rounded = (bits + 0x7FFFU + lsb) & 0xFFFF0000U;
    return std::bit_cast<float>(rounded);
}

[[nodiscard]] bool read_i32_field(const nlohmann::json& obj, std::string_view key, int32_t& out) {
    const auto it = obj.find(key);
    if (it == obj.end() || !it->is_number_integer()) {
        return false;
    }
    const int64_t val = it->get<int64_t>();
    if (val < static_cast<int64_t>(INT32_MIN) || val > static_cast<int64_t>(INT32_MAX)) {
        return false;
    }
    out = static_cast<int32_t>(val);
    return true;
}

[[nodiscard]] bool read_f64_field(const nlohmann::json& obj, std::string_view key, double& out) {
    const auto it = obj.find(key);
    if (it == obj.end() || !it->is_number()) {
        return false;
    }
    const double val = it->get<double>();
    if (!std::isfinite(val)) {
        return false;
    }
    out = val;
    return true;
}

[[nodiscard]] bool read_i32_list(const nlohmann::json& obj, std::string_view key,
                                 std::vector<int32_t>& out) {
    out.clear();
    const auto it = obj.find(key);
    if (it == obj.end() || it->is_null()) {
        return true;
    }
    if (it->is_number_integer()) {
        const int64_t val = it->get<int64_t>();
        if (val < static_cast<int64_t>(INT32_MIN) || val > static_cast<int64_t>(INT32_MAX)) {
            return false;
        }
        out.push_back(static_cast<int32_t>(val));
        return true;
    }
    if (!it->is_array()) {
        return false;
    }
    out.reserve(it->size());
    for (const nlohmann::json& item : *it) {
        if (!item.is_number_integer()) {
            return false;
        }
        const int64_t val = item.get<int64_t>();
        if (val < static_cast<int64_t>(INT32_MIN) || val > static_cast<int64_t>(INT32_MAX)) {
            return false;
        }
        out.push_back(static_cast<int32_t>(val));
    }
    return true;
}

[[nodiscard]] Result<int32_t> require_vocab_token(const WarpVocabTable& vocab,
                                                  std::string_view piece) {
    const std::optional<int32_t> id = vocab.find_token_id(piece);
    if (!id.has_value()) {
        return Result<int32_t>::failure(
            std::format("Gemma 4 tokenizer missing required token piece '{}'", piece));
    }
    return Result<int32_t>::success(*id);
}

[[nodiscard]] Result<bool> parse_rope_entry(const nlohmann::json& rope_obj, std::string_view key,
                                            double& theta, double& factor) {
    const auto it = rope_obj.find(key);
    if (it == rope_obj.end() || !it->is_object()) {
        return Result<bool>::failure(std::format("rope_parameters missing {}", key));
    }
    if (!read_f64_field(*it, "rope_theta", theta) || theta <= 0.0) {
        return Result<bool>::failure(std::format("invalid {}.rope_theta", key));
    }
    double parsed_factor = 1.0;
    if (it->contains("partial_rotary_factor") &&
        (!read_f64_field(*it, "partial_rotary_factor", parsed_factor) || parsed_factor <= 0.0 ||
         parsed_factor > 1.0)) {
        return Result<bool>::failure(std::format("invalid {}.partial_rotary_factor", key));
    }
    factor = parsed_factor;
    return Result<bool>::success(true);
}

[[nodiscard]] Result<bool> parse_rope_section(const nlohmann::json& text_cfg, RotaryConfig& out) {
    const auto rope_it = text_cfg.find("rope_parameters");
    if (rope_it == text_cfg.end() || !rope_it->is_object()) {
        return Result<bool>::failure("Gemma 4 hf_config.text_config missing rope_parameters");
    }
    if (auto swa_res = parse_rope_entry(*rope_it, "sliding_attention", out.sliding_theta,
                                        out.sliding_partial_factor);
        !swa_res.ok()) {
        return swa_res;
    }
    return parse_rope_entry(*rope_it, "full_attention", out.full_theta, out.full_partial_factor);
}

[[nodiscard]] Result<bool> parse_geometry_and_norms(const nlohmann::json& hf_cfg,
                                                    const nlohmann::json& text_cfg,
                                                    Gemma4_12bConfig& out) {
    if (!read_i32_field(text_cfg, "vocab_size", out.dims.vocab_size) ||
        !read_i32_field(text_cfg, "hidden_size", out.dims.hidden_size) ||
        !read_i32_field(text_cfg, "intermediate_size", out.dims.intermediate_size) ||
        !read_i32_field(text_cfg, "num_hidden_layers", out.dims.num_hidden_layers) ||
        !read_i32_field(text_cfg, "num_attention_heads", out.dims.num_attention_heads) ||
        !read_i32_field(text_cfg, "num_key_value_heads", out.num_key_value_heads) ||
        !read_i32_field(text_cfg, "num_global_key_value_heads", out.num_global_key_value_heads) ||
        !read_i32_field(text_cfg, "head_dim", out.head_dim) ||
        !read_i32_field(text_cfg, "global_head_dim", out.global_head_dim) ||
        !read_i32_field(text_cfg, "sliding_window", out.sliding_window) ||
        !read_i32_field(text_cfg, "max_position_embeddings", out.dims.max_position_embeddings)) {
        return Result<bool>::failure(
            "Gemma 4 12B text_config missing required integer geometry fields");
    }

    double eps = 0.0;
    double softcap = 0.0;
    if (!read_f64_field(text_cfg, "rms_norm_eps", eps) || eps <= 0.0 ||
        !read_f64_field(text_cfg, "final_logit_softcapping", softcap) || softcap < 0.0) {
        return Result<bool>::failure(
            "Gemma 4 12B text_config missing valid rms_norm_eps or final_logit_softcapping");
    }
    out.norm.rms_norm_eps = static_cast<float>(eps);
    out.final_logit_softcapping = static_cast<float>(softcap);
    out.norm.embed_scale = round_f32_to_bf16_as_f32(
        static_cast<float>(std::sqrt(static_cast<double>(out.dims.hidden_size))));

    if (const auto keqv_it = text_cfg.find("attention_k_eq_v");
        keqv_it != text_cfg.end() && keqv_it->is_boolean()) {
        out.attention_k_eq_v = keqv_it->get<bool>();
    } else {
        return Result<bool>::failure("Gemma 4 12B text_config missing attention_k_eq_v");
    }

    if (const auto tie_it = text_cfg.find("tie_word_embeddings");
        tie_it != text_cfg.end() && tie_it->is_boolean()) {
        out.norm.tie_word_embeddings = tie_it->get<bool>();
    } else if (const auto root_tie = hf_cfg.find("tie_word_embeddings");
               root_tie != hf_cfg.end() && root_tie->is_boolean()) {
        out.norm.tie_word_embeddings = root_tie->get<bool>();
    }

    return Result<bool>::success(true);
}

[[nodiscard]] Result<bool> validate_expected_geometry(const Gemma4_12bConfig& cfg) {
    if (cfg.dims.num_hidden_layers != kExpectedLayers || cfg.dims.hidden_size != kExpectedHidden ||
        cfg.dims.intermediate_size != kExpectedIntermediate ||
        cfg.dims.num_attention_heads != kExpectedHeads ||
        cfg.num_key_value_heads != kExpectedSwaKvHeads ||
        cfg.num_global_key_value_heads != kExpectedGlobalKvHeads ||
        cfg.head_dim != kExpectedSwaHeadDim || cfg.global_head_dim != kExpectedGlobalHeadDim ||
        cfg.dims.vocab_size != kExpectedVocab || cfg.sliding_window != kExpectedSlidingWindow ||
        !cfg.attention_k_eq_v) {
        return Result<bool>::failure(
            "Gemma 4 12B geometry mismatch against expected 48L/3840H/15360FFN/262144V topology");
    }
    return Result<bool>::success(true);
}

[[nodiscard]] Result<bool> parse_layer_types(const nlohmann::json& text_cfg,
                                             Gemma4_12bConfig& out) {
    const auto lt_it = text_cfg.find("layer_types");
    if (lt_it == text_cfg.end() || !lt_it->is_array() ||
        lt_it->size() != static_cast<size_t>(out.dims.num_hidden_layers)) {
        return Result<bool>::failure("Gemma 4 12B text_config missing 48-entry layer_types array");
    }

    out.layers.is_global.reserve(lt_it->size());
    out.layers.group_index.reserve(lt_it->size());
    int swa_count = 0;
    int global_count = 0;
    for (const nlohmann::json& item : *lt_it) {
        if (!item.is_string()) {
            return Result<bool>::failure("layer_types entries must be strings");
        }
        if (const auto kind = item.get<std::string_view>(); kind == "sliding_attention") {
            out.layers.is_global.push_back(false);
            out.layers.group_index.push_back(swa_count++);
        } else if (kind == "full_attention") {
            out.layers.is_global.push_back(true);
            out.layers.group_index.push_back(global_count++);
        } else {
            return Result<bool>::failure(std::format("unsupported Gemma 4 layer_type '{}'", kind));
        }
    }
    if (swa_count != kExpectedSwaLayers || global_count != kExpectedGlobalLayers) {
        return Result<bool>::failure(std::format(
            "expected 40 SWA + 8 Global layers, got {} SWA + {} Global", swa_count, global_count));
    }
    out.num_swa_layers = swa_count;
    out.num_global_layers = global_count;
    return Result<bool>::success(true);
}

[[nodiscard]] Result<sampling::ReasoningDialect>
build_gemma4_dialect(const nlohmann::json& text_cfg, const nlohmann::json& gen_cfg,
                     const WarpVocabTable& vocab) {
    sampling::ReasoningDialect dialect{};

    if (!read_i32_field(gen_cfg, "bos_token_id", dialect.bos_token_id) &&
        !read_i32_field(text_cfg, "bos_token_id", dialect.bos_token_id)) {
        return Result<sampling::ReasoningDialect>::failure("Gemma 4 config missing bos_token_id");
    }
    if (!read_i32_field(gen_cfg, "pad_token_id", dialect.pad_token_id) &&
        !read_i32_field(text_cfg, "pad_token_id", dialect.pad_token_id)) {
        return Result<sampling::ReasoningDialect>::failure("Gemma 4 config missing pad_token_id");
    }

    if (!read_i32_list(gen_cfg, "eos_token_id", dialect.eos_token_ids)) {
        return Result<sampling::ReasoningDialect>::failure(
            "Gemma 4 generation_config has invalid eos_token_id");
    }
    if (dialect.eos_token_ids.empty() &&
        (!read_i32_list(text_cfg, "eos_token_id", dialect.eos_token_ids) ||
         dialect.eos_token_ids.empty())) {
        return Result<sampling::ReasoningDialect>::failure("Gemma 4 config missing eos_token_id");
    }

    if (!read_i32_list(gen_cfg, "suppress_tokens", dialect.suppress_token_ids)) {
        return Result<sampling::ReasoningDialect>::failure(
            "Gemma 4 generation_config has invalid suppress_tokens");
    }

    const auto channel_open = require_vocab_token(vocab, "<|channel>");
    if (!channel_open.ok()) {
        return Result<sampling::ReasoningDialect>::failure(channel_open.error);
    }
    const auto thought_tok = require_vocab_token(vocab, "thought");
    if (!thought_tok.ok()) {
        return Result<sampling::ReasoningDialect>::failure(thought_tok.error);
    }
    const auto newline_tok = require_vocab_token(vocab, "\n");
    if (!newline_tok.ok()) {
        return Result<sampling::ReasoningDialect>::failure(newline_tok.error);
    }
    const auto channel_close = require_vocab_token(vocab, "<channel|>");
    if (!channel_close.ok()) {
        return Result<sampling::ReasoningDialect>::failure(channel_close.error);
    }
    const auto fence_tok = require_vocab_token(vocab, "```");
    if (!fence_tok.ok()) {
        return Result<sampling::ReasoningDialect>::failure(fence_tok.error);
    }
    const auto tool_call_tok = require_vocab_token(vocab, "<|tool_call>");
    if (!tool_call_tok.ok()) {
        return Result<sampling::ReasoningDialect>::failure(tool_call_tok.error);
    }

    dialect.thought_start_seq = {*channel_open.value, *thought_tok.value, *newline_tok.value};
    dialect.thought_end_seq = {*channel_close.value};
    if (const std::optional<int32_t> fenced_nl = vocab.find_token_id("\n```\n");
        fenced_nl.has_value()) {
        dialect.close_code_fence_seq = {*fenced_nl};
    } else {
        dialect.close_code_fence_seq = {*newline_tok.value, *fence_tok.value, *newline_tok.value};
    }
    dialect.tool_call_start_seq = {*tool_call_tok.value};
    return Result<sampling::ReasoningDialect>::success(std::move(dialect));
}

[[nodiscard]] Result<bool> parse_optional_unified_config(const nlohmann::json& meta,
                                                         int32_t text_hidden_size,
                                                         Gemma4_12bUnifiedConfig& out) {
    const auto vis_it = meta.find("vision_config");
    const auto aud_it = meta.find("audio_config");
    const bool has_vis = (vis_it != meta.end() && !vis_it->is_null());
    const bool has_aud = (aud_it != meta.end() && !aud_it->is_null());
    if (!has_vis && !has_aud) {
        out.present = false;
        return Result<bool>::success(true);
    }
    if (!has_vis || !has_aud || !vis_it->is_object() || !aud_it->is_object()) {
        return Result<bool>::failure(
            "Gemma 4 12B .warp meta requires both vision_config and audio_config objects");
    }

    const nlohmann::json& vc = *vis_it;
    const nlohmann::json& ac = *aud_it;

    if (!read_i32_field(vc, "patch_size", out.patch_size) || out.patch_size <= 0 ||
        !read_i32_field(vc, "pooling_kernel_size", out.pooling_kernel_size) ||
        out.pooling_kernel_size <= 0 ||
        !read_i32_field(vc, "max_soft_tokens", out.max_soft_tokens) || out.max_soft_tokens <= 0 ||
        !read_i32_field(vc, "mm_embed_dim", out.mm_embed_dim) || out.mm_embed_dim <= 0 ||
        !read_i32_field(vc, "mm_posemb_size", out.mm_posemb_size) || out.mm_posemb_size <= 0 ||
        !read_i32_field(vc, "output_proj_dims", out.output_proj_dims) ||
        out.output_proj_dims != text_hidden_size ||
        !read_i32_field(vc, "boi_token_id", out.boi_token_id) || out.boi_token_id < 0 ||
        !read_i32_field(vc, "image_token_id", out.image_token_id) || out.image_token_id < 0 ||
        !read_i32_field(vc, "eoi_token_id", out.eoi_token_id) || out.eoi_token_id < 0) {
        return Result<bool>::failure(
            "Gemma 4 12B .warp meta vision_config missing or invalid integer fields");
    }

    double ln_eps = 0.0;
    double vis_rms_eps = 0.0;
    if (!read_f64_field(vc, "layer_norm_eps", ln_eps) || ln_eps <= 0.0 ||
        !read_f64_field(vc, "rms_norm_eps", vis_rms_eps) || vis_rms_eps <= 0.0) {
        return Result<bool>::failure(
            "Gemma 4 12B .warp meta vision_config missing valid layer_norm_eps or rms_norm_eps");
    }
    out.layer_norm_eps = static_cast<float>(ln_eps);
    out.vision_rms_norm_eps = static_cast<float>(vis_rms_eps);

    if (!read_i32_field(ac, "audio_embed_dim", out.audio_embed_dim) || out.audio_embed_dim <= 0 ||
        !read_i32_field(ac, "audio_samples_per_token", out.audio_samples_per_token) ||
        out.audio_samples_per_token != out.audio_embed_dim ||
        !read_i32_field(ac, "audio_seq_length", out.audio_seq_length) ||
        out.audio_seq_length <= 0 || !read_i32_field(ac, "sampling_rate", out.sampling_rate) ||
        out.sampling_rate <= 0 || !read_i32_field(ac, "boa_token_id", out.boa_token_id) ||
        out.boa_token_id < 0 || !read_i32_field(ac, "audio_token_id", out.audio_token_id) ||
        out.audio_token_id < 0 || !read_i32_field(ac, "eoa_token_id", out.eoa_token_id) ||
        out.eoa_token_id < 0) {
        return Result<bool>::failure(
            "Gemma 4 12B .warp meta audio_config missing or invalid integer fields");
    }

    double aud_rms_eps = 0.0;
    if (!read_f64_field(ac, "rms_norm_eps", aud_rms_eps) || aud_rms_eps <= 0.0) {
        return Result<bool>::failure(
            "Gemma 4 12B .warp meta audio_config missing valid rms_norm_eps");
    }
    out.audio_rms_norm_eps = static_cast<float>(aud_rms_eps);
    out.present = true;
    return Result<bool>::success(true);
}

} // namespace

Result<Gemma4_12bConfig> parse_gemma4_12b_config(std::string_view meta_json_text,
                                                 const WarpVocabTable& vocab) {
    const nlohmann::json meta = nlohmann::json::parse(meta_json_text, nullptr, false);
    if (meta.is_discarded() || !meta.is_object()) {
        return Result<Gemma4_12bConfig>::failure("failed to parse .warp meta JSON object");
    }

    if (const auto arch_it = meta.find("arch");
        arch_it == meta.end() || !arch_it->is_string() ||
        arch_it->get<std::string_view>() != "gemma4_unified") {
        return Result<Gemma4_12bConfig>::failure(
            "expected .warp arch 'gemma4_unified' for Gemma 4 12B runner");
    }

    const auto hf_it = meta.find("hf_config");
    if (hf_it == meta.end() || !hf_it->is_object()) {
        return Result<Gemma4_12bConfig>::failure(".warp meta missing hf_config object");
    }
    const nlohmann::json& hf_cfg = *hf_it;
    const nlohmann::json& text_cfg =
        (hf_cfg.contains("text_config") && hf_cfg["text_config"].is_object())
            ? hf_cfg["text_config"]
            : hf_cfg;

    Gemma4_12bConfig out{};
    if (const auto id_it = meta.find("model_id"); id_it != meta.end() && id_it->is_string()) {
        out.model_id = id_it->get<std::string>();
    } else {
        out.model_id = "gemma4:12b";
    }

    if (auto geom_res = parse_geometry_and_norms(hf_cfg, text_cfg, out); !geom_res.ok()) {
        return Result<Gemma4_12bConfig>::failure(std::move(geom_res.error));
    }
    if (auto val_res = validate_expected_geometry(out); !val_res.ok()) {
        return Result<Gemma4_12bConfig>::failure(std::move(val_res.error));
    }
    if (auto lt_res = parse_layer_types(text_cfg, out); !lt_res.ok()) {
        return Result<Gemma4_12bConfig>::failure(std::move(lt_res.error));
    }
    if (auto rope_res = parse_rope_section(text_cfg, out.rope); !rope_res.ok()) {
        return Result<Gemma4_12bConfig>::failure(std::move(rope_res.error));
    }
    if (auto uni_res = parse_optional_unified_config(meta, out.dims.hidden_size, out.unified);
        !uni_res.ok()) {
        return Result<Gemma4_12bConfig>::failure(std::move(uni_res.error));
    }

    const nlohmann::json empty_obj = nlohmann::json::object();
    const nlohmann::json& gen_cfg =
        (meta.contains("generation_config") && meta["generation_config"].is_object())
            ? meta["generation_config"]
            : empty_obj;
    auto dialect_res = build_gemma4_dialect(text_cfg, gen_cfg, vocab);
    if (!dialect_res.ok()) {
        return Result<Gemma4_12bConfig>::failure(std::move(dialect_res.error));
    }
    out.dialect = std::move(*dialect_res.value);

    return Result<Gemma4_12bConfig>::success(std::move(out));
}

} // namespace warp::models::gemma4_12b
