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

[[nodiscard]] Result<bool> parse_rope_section(const nlohmann::json& text_cfg,
                                              Gemma4_12bConfig& out) {
    const auto rope_it = text_cfg.find("rope_parameters");
    if (rope_it == text_cfg.end() || !rope_it->is_object()) {
        return Result<bool>::failure("Gemma 4 hf_config.text_config missing rope_parameters");
    }

    if (const auto swa_it = rope_it->find("sliding_attention");
        swa_it != rope_it->end() && swa_it->is_object()) {
        if (!read_f64_field(*swa_it, "rope_theta", out.sliding_rope_theta) ||
            out.sliding_rope_theta <= 0.0) {
            return Result<bool>::failure("invalid sliding_attention.rope_theta");
        }
        double factor = 1.0;
        if (swa_it->contains("partial_rotary_factor") &&
            (!read_f64_field(*swa_it, "partial_rotary_factor", factor) || factor <= 0.0 ||
             factor > 1.0)) {
            return Result<bool>::failure("invalid sliding_attention.partial_rotary_factor");
        }
        out.sliding_partial_rotary_factor = factor;
    } else {
        return Result<bool>::failure("rope_parameters missing sliding_attention");
    }

    if (const auto full_it = rope_it->find("full_attention");
        full_it != rope_it->end() && full_it->is_object()) {
        if (!read_f64_field(*full_it, "rope_theta", out.full_rope_theta) ||
            out.full_rope_theta <= 0.0) {
            return Result<bool>::failure("invalid full_attention.rope_theta");
        }
        double factor = 1.0;
        if (full_it->contains("partial_rotary_factor") &&
            (!read_f64_field(*full_it, "partial_rotary_factor", factor) || factor <= 0.0 ||
             factor > 1.0)) {
            return Result<bool>::failure("invalid full_attention.partial_rotary_factor");
        }
        out.full_partial_rotary_factor = factor;
    } else {
        return Result<bool>::failure("rope_parameters missing full_attention");
    }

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

} // namespace

Result<Gemma4_12bConfig> parse_gemma4_12b_config(std::string_view meta_json_text,
                                                 const WarpVocabTable& vocab) {
    const nlohmann::json meta = nlohmann::json::parse(meta_json_text, nullptr, false);
    if (meta.is_discarded() || !meta.is_object()) {
        return Result<Gemma4_12bConfig>::failure("failed to parse .warp meta JSON object");
    }

    const auto arch_it = meta.find("arch");
    if (arch_it == meta.end() || !arch_it->is_string() ||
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

    if (!read_i32_field(text_cfg, "vocab_size", out.vocab_size) ||
        !read_i32_field(text_cfg, "hidden_size", out.hidden_size) ||
        !read_i32_field(text_cfg, "intermediate_size", out.intermediate_size) ||
        !read_i32_field(text_cfg, "num_hidden_layers", out.num_hidden_layers) ||
        !read_i32_field(text_cfg, "num_attention_heads", out.num_attention_heads) ||
        !read_i32_field(text_cfg, "num_key_value_heads", out.num_key_value_heads) ||
        !read_i32_field(text_cfg, "num_global_key_value_heads", out.num_global_key_value_heads) ||
        !read_i32_field(text_cfg, "head_dim", out.head_dim) ||
        !read_i32_field(text_cfg, "global_head_dim", out.global_head_dim) ||
        !read_i32_field(text_cfg, "sliding_window", out.sliding_window) ||
        !read_i32_field(text_cfg, "max_position_embeddings", out.max_position_embeddings)) {
        return Result<Gemma4_12bConfig>::failure(
            "Gemma 4 12B text_config missing required integer geometry fields");
    }

    double eps = 0.0;
    double softcap = 0.0;
    if (!read_f64_field(text_cfg, "rms_norm_eps", eps) || eps <= 0.0 ||
        !read_f64_field(text_cfg, "final_logit_softcapping", softcap) || softcap < 0.0) {
        return Result<Gemma4_12bConfig>::failure(
            "Gemma 4 12B text_config missing valid rms_norm_eps or final_logit_softcapping");
    }
    out.rms_norm_eps = static_cast<float>(eps);
    out.final_logit_softcapping = static_cast<float>(softcap);
    out.embed_scale = round_f32_to_bf16_as_f32(
        static_cast<float>(std::sqrt(static_cast<double>(out.hidden_size))));

    if (const auto keqv_it = text_cfg.find("attention_k_eq_v");
        keqv_it != text_cfg.end() && keqv_it->is_boolean()) {
        out.attention_k_eq_v = keqv_it->get<bool>();
    } else {
        return Result<Gemma4_12bConfig>::failure(
            "Gemma 4 12B text_config missing attention_k_eq_v");
    }

    if (const auto tie_it = text_cfg.find("tie_word_embeddings");
        tie_it != text_cfg.end() && tie_it->is_boolean()) {
        out.tie_word_embeddings = tie_it->get<bool>();
    } else if (const auto root_tie = hf_cfg.find("tie_word_embeddings");
               root_tie != hf_cfg.end() && root_tie->is_boolean()) {
        out.tie_word_embeddings = root_tie->get<bool>();
    }

    if (out.num_hidden_layers != kExpectedLayers || out.hidden_size != kExpectedHidden ||
        out.intermediate_size != kExpectedIntermediate ||
        out.num_attention_heads != kExpectedHeads ||
        out.num_key_value_heads != kExpectedSwaKvHeads ||
        out.num_global_key_value_heads != kExpectedGlobalKvHeads ||
        out.head_dim != kExpectedSwaHeadDim || out.global_head_dim != kExpectedGlobalHeadDim ||
        out.vocab_size != kExpectedVocab || out.sliding_window != kExpectedSlidingWindow ||
        !out.attention_k_eq_v) {
        return Result<Gemma4_12bConfig>::failure(
            "Gemma 4 12B geometry mismatch against expected 48L/3840H/15360FFN/262144V topology");
    }

    const auto lt_it = text_cfg.find("layer_types");
    if (lt_it == text_cfg.end() || !lt_it->is_array() ||
        lt_it->size() != static_cast<size_t>(out.num_hidden_layers)) {
        return Result<Gemma4_12bConfig>::failure(
            "Gemma 4 12B text_config missing 48-entry layer_types array");
    }

    out.layer_is_global.reserve(lt_it->size());
    out.layer_group_index.reserve(lt_it->size());
    int swa_count = 0;
    int global_count = 0;
    for (const nlohmann::json& item : *lt_it) {
        if (!item.is_string()) {
            return Result<Gemma4_12bConfig>::failure("layer_types entries must be strings");
        }
        const std::string_view kind = item.get<std::string_view>();
        if (kind == "sliding_attention") {
            out.layer_is_global.push_back(false);
            out.layer_group_index.push_back(swa_count++);
        } else if (kind == "full_attention") {
            out.layer_is_global.push_back(true);
            out.layer_group_index.push_back(global_count++);
        } else {
            return Result<Gemma4_12bConfig>::failure(
                std::format("unsupported Gemma 4 layer_type '{}'", kind));
        }
    }
    if (swa_count != kExpectedSwaLayers || global_count != kExpectedGlobalLayers) {
        return Result<Gemma4_12bConfig>::failure(std::format(
            "expected 40 SWA + 8 Global layers, got {} SWA + {} Global", swa_count, global_count));
    }
    out.num_swa_layers = swa_count;
    out.num_global_layers = global_count;

    if (auto rope_res = parse_rope_section(text_cfg, out); !rope_res.ok()) {
        return Result<Gemma4_12bConfig>::failure(std::move(rope_res.error));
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
