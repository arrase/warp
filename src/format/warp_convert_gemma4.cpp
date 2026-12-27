#include "warp_convert_internal.hpp"

#include "format_internal.hpp"
#include "json_parse.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <format>
#include <nlohmann/json.hpp>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace warp::detail {

namespace {

constexpr std::string_view kDefaultGemma4ModelId = "gemma4:12b-it-qat";
constexpr std::string_view kDefaultGemma4Repo = "google/gemma-4-12B-it-qat-q4_0-unquantized";
constexpr std::string_view kDefaultGemma4DrafterRepo =
    "google/gemma-4-12B-it-qat-q4_0-unquantized-assistant";
constexpr std::string_view kDefaultGemma4MoeDrafterRepo =
    "google/gemma-4-26B-A4B-it-qat-q4_0-unquantized-assistant";
constexpr std::string_view kDefaultDrafterRevision = "local";
constexpr double kDefaultRmsNormEps = 1.0e-6;

struct Gemma4Config {
    uint64_t num_hidden_layers = 0;
    bool attention_k_eq_v = false;
    bool tie_word_embeddings = true;
    std::vector<std::string> layer_types;
};

Result<Gemma4Config> parse_gemma4_config(const nlohmann::json& config) {
    auto text_cfg_res = resolve_text_config(config);
    if (!text_cfg_res.ok()) {
        return Result<Gemma4Config>::failure(std::move(text_cfg_res.error));
    }
    const nlohmann::json& text_cfg = **text_cfg_res.value;

    Gemma4Config out;
    if (const auto nlayers_it = text_cfg.find("num_hidden_layers");
        nlayers_it == text_cfg.end() || !parse_u64(*nlayers_it, out.num_hidden_layers) ||
        out.num_hidden_layers == 0ULL || out.num_hidden_layers > kMaxHiddenLayers) {
        return Result<Gemma4Config>::failure(
            "config.json missing valid positive integer num_hidden_layers");
    }

    auto keqv_res = parse_optional_json_bool(text_cfg, "attention_k_eq_v");
    if (!keqv_res.ok()) {
        return Result<Gemma4Config>::failure(std::move(keqv_res.error));
    }
    out.attention_k_eq_v = keqv_res.value->value_or(false);

    auto lt_res = parse_layer_types(text_cfg, out.num_hidden_layers);
    if (!lt_res.ok()) {
        return Result<Gemma4Config>::failure(std::move(lt_res.error));
    }
    out.layer_types = std::move(*lt_res.value);

    auto tie_res = parse_optional_json_bool(text_cfg, "tie_word_embeddings");
    if (!tie_res.ok()) {
        return Result<Gemma4Config>::failure(std::move(tie_res.error));
    }
    if (!tie_res.value->has_value()) {
        tie_res = parse_optional_json_bool(config, "tie_word_embeddings");
        if (!tie_res.ok()) {
            return Result<Gemma4Config>::failure(std::move(tie_res.error));
        }
    }
    out.tie_word_embeddings = tie_res.value->value_or(true);

    if (!out.tie_word_embeddings) {
        return Result<Gemma4Config>::failure(
            "untied lm_head (tie_word_embeddings=false) is not yet supported for gemma4_unified");
    }

    return Result<Gemma4Config>::success(std::move(out));
}

Result<bool> plan_gemma4_layer_qkv(const SafetensorsCheckpoint& ckpt, bool attention_k_eq_v,
                                   std::span<const std::string> layer_types, uint64_t layer_idx,
                                   const std::string& prefix, LayoutPlan& plan) {
    const auto layer_i32 = static_cast<int32_t>(layer_idx);
    const std::string q_name = prefix + "self_attn.q_proj.weight";
    const std::string k_name = prefix + "self_attn.k_proj.weight";
    const std::string v_name = prefix + "self_attn.v_proj.weight";
    if (ckpt.contains(v_name)) {
        return append_dense_int4(ckpt, prefix + "self_attn.qkv_proj.weight",
                                 {
                                     {.label = "q_proj", .src_name = q_name},
                                     {.label = "k_proj", .src_name = k_name},
                                     {.label = "v_proj", .src_name = v_name},
                                 },
                                 plan, layer_i32);
    }

    if (const bool is_full_attn =
            (layer_idx < layer_types.size() && layer_types[layer_idx] == "full_attention");
        attention_k_eq_v && is_full_attn) {
        return append_dense_int4(ckpt, prefix + "self_attn.qk_proj.weight",
                                 {
                                     {.label = "q_proj", .src_name = q_name},
                                     {.label = "k_proj", .src_name = k_name},
                                 },
                                 plan, layer_i32);
    }
    return Result<bool>::failure("missing required tensor '" + v_name + "'");
}

Result<bool> plan_gemma4_layer(const SafetensorsCheckpoint& ckpt, const Gemma4Config& cfg,
                               uint64_t layer_idx, LayoutPlan& plan) {
    const auto layer_i32 = static_cast<int32_t>(layer_idx);
    const std::string prefix = std::format("model.language_model.layers.{}.", layer_idx);
    constexpr std::array<std::string_view, 2> kTailWeights = {
        "post_feedforward_layernorm.weight",
        "layer_scalar",
    };

    if (auto r = plan_gemma4_layer_attention(ckpt, cfg.attention_k_eq_v, cfg.layer_types, layer_idx,
                                             prefix, plan);
        !r.ok()) {
        return r;
    }
    if (auto r = append_dense_int4(
            ckpt, prefix + "mlp.gate_up_proj.weight",
            {
                {.label = "gate_proj", .src_name = prefix + "mlp.gate_proj.weight"},
                {.label = "up_proj", .src_name = prefix + "mlp.up_proj.weight"},
            },
            plan, layer_i32);
        !r.ok()) {
        return r;
    }
    if (auto r = append_dense_int4(
            ckpt, prefix + "mlp.down_proj.weight",
            {{.label = "down_proj", .src_name = prefix + "mlp.down_proj.weight"}}, plan, layer_i32);
        !r.ok()) {
        return r;
    }
    return append_dense_passthroughs(ckpt, prefix, prefix, kTailWeights, plan, layer_i32);
}

} // namespace

Result<bool> plan_gemma4_layer_attention(const SafetensorsCheckpoint& ckpt, bool attention_k_eq_v,
                                         std::span<const std::string> layer_types,
                                         uint64_t layer_idx, const std::string& prefix,
                                         LayoutPlan& plan) {
    const auto layer_i32 = static_cast<int32_t>(layer_idx);
    constexpr std::array<std::string_view, 2> kQkNorms = {
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
    };
    constexpr std::array<std::string_view, 2> kMidNorms = {
        "post_attention_layernorm.weight",
        "pre_feedforward_layernorm.weight",
    };

    if (auto r = append_dense_passthrough(ckpt, prefix + "input_layernorm.weight",
                                          prefix + "input_layernorm.weight", plan, layer_i32);
        !r.ok()) {
        return r;
    }
    if (auto r =
            plan_gemma4_layer_qkv(ckpt, attention_k_eq_v, layer_types, layer_idx, prefix, plan);
        !r.ok()) {
        return r;
    }
    if (auto r = append_dense_passthroughs(ckpt, prefix, prefix, kQkNorms, plan, layer_i32);
        !r.ok()) {
        return r;
    }
    if (auto r = append_dense_int4(
            ckpt, prefix + "self_attn.o_proj.weight",
            {{.label = "o_proj", .src_name = prefix + "self_attn.o_proj.weight"}}, plan, layer_i32);
        !r.ok()) {
        return r;
    }
    return append_dense_passthroughs(ckpt, prefix, prefix, kMidNorms, plan, layer_i32);
}

Result<bool> append_gemma4_tail_norm_and_lm_head(const ConvertOptions& options,
                                                 const SafetensorsCheckpoint& ckpt,
                                                 LayoutPlan& plan) {
    if (auto r = append_dense_passthrough(ckpt, "model.language_model.norm.weight",
                                          "model.language_model.norm.weight", plan);
        !r.ok()) {
        return r;
    }
    if (options.mxfp8_lm_head) {
        auto lm_res =
            plan_mxfp8_tensor(ckpt, "model.language_model.lm_head.weight",
                              "model.language_model.embed_tokens.weight", plan.dense_size);
        if (!lm_res.ok()) {
            return Result<bool>::failure(std::move(lm_res.error));
        }
        plan.dense_plan.push_back(std::move(*lm_res.value));
        ++plan.quantized_tensors;
    }
    return Result<bool>::success(true);
}

Result<LayoutPlan> plan_gemma4(const ConvertOptions& options, const SafetensorsCheckpoint& ckpt,
                               CommonMetaInputs& meta_inputs) {
    auto cfg_res = parse_gemma4_config(meta_inputs.hf_config);
    if (!cfg_res.ok()) {
        return Result<LayoutPlan>::failure(std::move(cfg_res.error));
    }
    const Gemma4Config& cfg = *cfg_res.value;

    meta_inputs.default_model_id = std::string(kDefaultGemma4ModelId);
    meta_inputs.default_upstream_repo = std::string(kDefaultGemma4Repo);
    meta_inputs.embed_placement = options.mxfp8_lm_head ? "pinned_ram" : "vram";
    meta_inputs.capabilities = nlohmann::json{
        {"chat", true},
        {"tools", true},
        {"thinking", true},
        {"structured_outputs", true},
        {"vision", false},
        {"audio", false},
        {"mtp", !options.drafter_dir.empty()},
        {"suffix_drafter", true},
        {"tie_word_embeddings", cfg.tie_word_embeddings},
    };

    LayoutPlan plan;
    auto embed_res = plan_passthrough_tensor(ckpt, "model.language_model.embed_tokens.weight",
                                             "model.language_model.embed_tokens.weight",
                                             "embeddings", plan.embeddings_size);
    if (!embed_res.ok()) {
        return Result<LayoutPlan>::failure(std::move(embed_res.error));
    }
    plan.embed_plan = std::move(*embed_res.value);
    plan.dense_plan.reserve(static_cast<size_t>((cfg.num_hidden_layers * 11ULL) +
                                                (options.mxfp8_lm_head ? 2ULL : 1ULL)));

    for (uint64_t i = 0; i < cfg.num_hidden_layers; ++i) {
        if (auto r = plan_gemma4_layer(ckpt, cfg, i, plan); !r.ok()) {
            return Result<LayoutPlan>::failure(std::move(r.error));
        }
    }
    if (auto r = append_gemma4_tail_norm_and_lm_head(options, ckpt, plan); !r.ok()) {
        return Result<LayoutPlan>::failure(std::move(r.error));
    }
    return Result<LayoutPlan>::success(std::move(plan));
}

namespace {

struct DrafterTargetGeom {
    uint64_t hidden_size = 0;
    uint64_t vocab_size = 0;
    uint64_t num_hidden_layers = 0;
    uint64_t num_kv_heads = 0;
    uint64_t num_global_kv_heads = 0;
    uint64_t head_dim = 0;
    uint64_t global_head_dim = 0;
    std::optional<uint64_t> sliding_window;
    std::optional<uint64_t> last_swa_layer;
    std::optional<uint64_t> last_global_layer;
};

struct DrafterMtpConfig {
    std::string model_type;
    uint64_t hidden_size = 0;
    uint64_t intermediate_size = 0;
    uint64_t num_layers = 0;
    uint64_t backbone_hidden_size = 0;
    uint64_t vocab_size = 0;
    uint64_t head_dim = 0;
    uint64_t global_head_dim = 0;
    uint64_t num_attention_heads = 0;
    uint64_t num_key_value_heads = 0;
    uint64_t num_global_key_value_heads = 0;
    uint64_t sliding_window = 0;
    uint64_t target_swa_layer = 0;
    uint64_t target_global_layer = 0;
    double rms_norm_eps = kDefaultRmsNormEps;
    double final_logit_softcapping = 0.0;
    std::vector<std::string> layer_types;
};

bool read_pos_u64(const nlohmann::json& obj, std::string_view key, uint64_t& out) {
    const auto it = obj.find(key);
    return it != obj.end() && parse_u64(*it, out) && out > 0ULL;
}

bool read_opt_pos_u64(const nlohmann::json& obj, std::string_view key, uint64_t fallback,
                      uint64_t& out) {
    const auto it = obj.find(key);
    if (it == obj.end() || it->is_null()) {
        out = fallback;
        return true;
    }
    return parse_u64(*it, out) && out > 0ULL;
}

Result<DrafterTargetGeom> parse_drafter_target_geom(const nlohmann::json& hf_config) {
    auto tc_res = resolve_text_config(hf_config);
    if (!tc_res.ok()) {
        return Result<DrafterTargetGeom>::failure(std::move(tc_res.error));
    }
    const nlohmann::json& tc = **tc_res.value;

    DrafterTargetGeom out;
    if (!read_pos_u64(tc, "hidden_size", out.hidden_size) ||
        !read_pos_u64(tc, "vocab_size", out.vocab_size) ||
        !read_pos_u64(tc, "num_hidden_layers", out.num_hidden_layers) ||
        !read_pos_u64(tc, "num_key_value_heads", out.num_kv_heads) ||
        !read_pos_u64(tc, "head_dim", out.head_dim)) {
        return Result<DrafterTargetGeom>::failure(
            "target config.json missing required text geometry fields for drafter validation");
    }
    if (!read_opt_pos_u64(tc, "num_global_key_value_heads", out.num_kv_heads,
                          out.num_global_kv_heads) ||
        !read_opt_pos_u64(tc, "global_head_dim", out.head_dim, out.global_head_dim)) {
        return Result<DrafterTargetGeom>::failure(
            "target config.json has invalid global attention geometry");
    }
    if (const auto sw_it = tc.find("sliding_window"); sw_it != tc.end() && !sw_it->is_null()) {
        uint64_t sw = 0ULL;
        if (!parse_u64(*sw_it, sw) || sw == 0ULL) {
            return Result<DrafterTargetGeom>::failure("target config.json invalid sliding_window");
        }
        out.sliding_window = sw;
    }

    auto lt_res = parse_layer_types(tc, out.num_hidden_layers);
    if (!lt_res.ok()) {
        return Result<DrafterTargetGeom>::failure(std::move(lt_res.error));
    }
    for (uint64_t i = 0ULL; i < lt_res.value->size(); ++i) {
        if ((*lt_res.value)[i] == "sliding_attention") {
            out.last_swa_layer = i;
        } else if ((*lt_res.value)[i] == "full_attention") {
            out.last_global_layer = i;
        }
    }
    return Result<DrafterTargetGeom>::success(out);
}

Result<double> parse_drafter_softcap(const nlohmann::json& text_cfg) {
    const auto it = text_cfg.find("final_logit_softcapping");
    if (it == text_cfg.end() || it->is_null()) {
        return Result<double>::success(0.0);
    }
    if (it->is_boolean() || !it->is_number()) {
        return Result<double>::failure(
            "drafter config.json final_logit_softcapping must be null or a finite number");
    }
    const double val = it->get<double>();
    if (!std::isfinite(val) || val < 0.0) {
        return Result<double>::failure(
            "drafter config.json final_logit_softcapping must be finite and non-negative");
    }
    return Result<double>::success(val);
}

Result<double> parse_drafter_rms_eps(const nlohmann::json& text_cfg) {
    const auto it = text_cfg.find("rms_norm_eps");
    if (it == text_cfg.end() || it->is_null()) {
        return Result<double>::success(kDefaultRmsNormEps);
    }
    if (it->is_boolean() || !it->is_number()) {
        return Result<double>::failure(
            "drafter config.json rms_norm_eps must be a finite positive number");
    }
    const double val = it->get<double>();
    if (!std::isfinite(val) || val <= 0.0) {
        return Result<double>::failure(
            "drafter config.json rms_norm_eps must be a finite positive number");
    }
    return Result<double>::success(val);
}

Result<bool> reject_ordered_drafter_embeddings(const nlohmann::json& cfg,
                                               const nlohmann::json& tc) {
    auto ordered_res = parse_optional_json_bool(cfg, "use_ordered_embeddings");
    if (!ordered_res.ok()) {
        return Result<bool>::failure("drafter " + ordered_res.error);
    }
    if (!ordered_res.value->has_value()) {
        ordered_res = parse_optional_json_bool(tc, "use_ordered_embeddings");
        if (!ordered_res.ok()) {
            return Result<bool>::failure("drafter " + ordered_res.error);
        }
    }
    if (ordered_res.value->value_or(false)) {
        return Result<bool>::failure("drafter use_ordered_embeddings=true is not supported");
    }
    return Result<bool>::success(true);
}

// Verify that the FROZEN_KV_MTP drafter shares the target backbone's exact hidden size, vocab,
// KV-head counts, head dims, and sliding window so it can read the target's frozen KV cache.
Result<bool> validate_drafter_target_compat(const DrafterMtpConfig& out,
                                            const DrafterTargetGeom& target) {
    if (out.backbone_hidden_size != target.hidden_size) {
        return Result<bool>::failure(
            std::format("drafter backbone_hidden_size ({}) does not match target hidden_size ({})",
                        out.backbone_hidden_size, target.hidden_size));
    }
    if (out.vocab_size != target.vocab_size) {
        return Result<bool>::failure(
            std::format("drafter vocab_size ({}) does not match target vocab_size ({})",
                        out.vocab_size, target.vocab_size));
    }
    if (out.num_key_value_heads != target.num_kv_heads) {
        return Result<bool>::failure(std::format(
            "drafter num_key_value_heads ({}) does not match target num_key_value_heads ({})",
            out.num_key_value_heads, target.num_kv_heads));
    }
    if (out.num_global_key_value_heads != target.num_global_kv_heads) {
        return Result<bool>::failure(
            std::format("drafter num_global_key_value_heads ({}) does not match target "
                        "num_global_key_value_heads ({})",
                        out.num_global_key_value_heads, target.num_global_kv_heads));
    }
    if (out.head_dim != target.head_dim || out.global_head_dim != target.global_head_dim) {
        return Result<bool>::failure(std::format(
            "drafter head_dim/global_head_dim ({}/{}) does not match target ({}/{})", out.head_dim,
            out.global_head_dim, target.head_dim, target.global_head_dim));
    }
    if (target.sliding_window.has_value() && out.sliding_window != *target.sliding_window) {
        return Result<bool>::failure(
            std::format("drafter sliding_window ({}) does not match target sliding_window ({})",
                        out.sliding_window, *target.sliding_window));
    }
    return Result<bool>::success(true);
}

// Parse drafter layer_types and bind each attention flavor to the target's final matching KV layer.
Result<bool> parse_drafter_layer_types(const nlohmann::json& tc, const DrafterTargetGeom& target,
                                       DrafterMtpConfig& out) {
    auto lt_res = parse_layer_types(tc, out.num_layers);
    if (!lt_res.ok()) {
        return Result<bool>::failure("drafter " + lt_res.error);
    }
    if (lt_res.value->empty()) {
        return Result<bool>::failure("drafter config.json missing required layer_types array");
    }
    out.layer_types = std::move(*lt_res.value);

    bool uses_swa = false;
    bool uses_global = false;
    for (uint64_t i = 0ULL; i < out.layer_types.size(); ++i) {
        if (out.layer_types[i] == "sliding_attention") {
            uses_swa = true;
        } else if (out.layer_types[i] == "full_attention") {
            uses_global = true;
        } else {
            return Result<bool>::failure(std::format(
                "unsupported drafter layer_types[{}] '{}' (expected 'sliding_attention' or "
                "'full_attention')",
                i, out.layer_types[i]));
        }
    }
    if (uses_swa && !target.last_swa_layer.has_value()) {
        return Result<bool>::failure(
            "drafter uses sliding_attention but target model has no sliding_attention layers");
    }
    if (uses_global && !target.last_global_layer.has_value()) {
        return Result<bool>::failure(
            "drafter uses full_attention but target model has no full_attention layers");
    }
    out.target_swa_layer = target.last_swa_layer.value_or(0ULL);
    out.target_global_layer = target.last_global_layer.value_or(0ULL);
    return Result<bool>::success(true);
}

// Parse and validate the HF assistant config.json against the target Gemma 4 backbone geometry.
Result<DrafterMtpConfig> parse_drafter_mtp_config(const nlohmann::json& cfg,
                                                  const DrafterTargetGeom& target) {
    auto tc_res = resolve_text_config(cfg);
    if (!tc_res.ok()) {
        return Result<DrafterMtpConfig>::failure("drafter " + tc_res.error);
    }
    const nlohmann::json& tc = **tc_res.value;

    const std::string_view model_type = find_json_string(cfg, "model_type");
    if (model_type != "gemma4_unified_assistant" && model_type != "gemma4_assistant") {
        return Result<DrafterMtpConfig>::failure(std::format(
            "unsupported drafter model_type '{}' (expected 'gemma4_unified_assistant' or "
            "'gemma4_assistant')",
            model_type));
    }
    if (auto ord = reject_ordered_drafter_embeddings(cfg, tc); !ord.ok()) {
        return Result<DrafterMtpConfig>::failure(std::move(ord.error));
    }

    DrafterMtpConfig out;
    out.model_type = std::string(model_type);
    if (!read_pos_u64(cfg, "backbone_hidden_size", out.backbone_hidden_size) &&
        !read_pos_u64(tc, "backbone_hidden_size", out.backbone_hidden_size)) {
        return Result<DrafterMtpConfig>::failure(
            "drafter config.json missing valid positive integer backbone_hidden_size");
    }
    if (!read_pos_u64(tc, "hidden_size", out.hidden_size) ||
        !read_pos_u64(tc, "intermediate_size", out.intermediate_size) ||
        !read_pos_u64(tc, "num_hidden_layers", out.num_layers) ||
        out.num_layers > kMaxHiddenLayers || !read_pos_u64(tc, "vocab_size", out.vocab_size) ||
        !read_pos_u64(tc, "num_attention_heads", out.num_attention_heads) ||
        !read_pos_u64(tc, "num_key_value_heads", out.num_key_value_heads) ||
        !read_pos_u64(tc, "head_dim", out.head_dim)) {
        return Result<DrafterMtpConfig>::failure(
            "drafter config.json missing required positive integer text_config fields");
    }
    if (!read_opt_pos_u64(tc, "num_global_key_value_heads", out.num_key_value_heads,
                          out.num_global_key_value_heads) ||
        !read_opt_pos_u64(tc, "global_head_dim", out.head_dim, out.global_head_dim)) {
        return Result<DrafterMtpConfig>::failure(
            "drafter config.json has invalid global attention geometry");
    }
    if (!read_pos_u64(tc, "sliding_window", out.sliding_window)) {
        if (!target.sliding_window.has_value()) {
            return Result<DrafterMtpConfig>::failure(
                "drafter config.json missing valid positive integer sliding_window");
        }
        out.sliding_window = *target.sliding_window;
    }

    auto eps_res = parse_drafter_rms_eps(tc);
    if (!eps_res.ok()) {
        return Result<DrafterMtpConfig>::failure(std::move(eps_res.error));
    }
    out.rms_norm_eps = *eps_res.value;

    auto sc_res = parse_drafter_softcap(tc);
    if (!sc_res.ok()) {
        return Result<DrafterMtpConfig>::failure(std::move(sc_res.error));
    }
    out.final_logit_softcapping = *sc_res.value;

    if (auto compat = validate_drafter_target_compat(out, target); !compat.ok()) {
        return Result<DrafterMtpConfig>::failure(std::move(compat.error));
    }
    if (auto lt = parse_drafter_layer_types(tc, target, out); !lt.ok()) {
        return Result<DrafterMtpConfig>::failure(std::move(lt.error));
    }
    return Result<DrafterMtpConfig>::success(std::move(out));
}

Result<bool> append_drafter_passthrough_1d(const SafetensorsCheckpoint& ckpt, std::string_view name,
                                           std::string_view src_name, uint64_t expected_len,
                                           DrafterPlan& drafter, int32_t layer_idx = -1) {
    auto pt = plan_passthrough_tensor(ckpt, name, src_name, kSectionDrafterMtp,
                                      drafter.section_size, layer_idx);
    if (!pt.ok()) {
        return Result<bool>::failure(std::move(pt.error));
    }
    if (pt.value->desc.shape.size() != 1U || pt.value->desc.shape[0] != expected_len) {
        return Result<bool>::failure(
            std::format("drafter tensor '{}' must have shape [{}]", src_name, expected_len));
    }
    drafter.tensors.push_back(std::move(*pt.value));
    return Result<bool>::success(true);
}

struct DrafterLinearTarget {
    std::string name;
    uint64_t expected_rows = 0ULL;
    uint64_t expected_cols = 0ULL;
    int32_t layer_idx = -1;
};

Result<bool> append_drafter_linear(const SafetensorsCheckpoint& ckpt,
                                   const DrafterLinearTarget& target,
                                   const std::vector<SliceSpec>& slices, DrafterPlan& drafter,
                                   size_t& out_quantized) {
    auto pt = plan_int4_tensor(ckpt, target.name, slices, drafter.section_size, target.layer_idx,
                               kSectionDrafterMtp);
    if (!pt.ok()) {
        return Result<bool>::failure(std::move(pt.error));
    }
    if (pt.value->desc.shape.size() != 2U || pt.value->desc.shape[0] != target.expected_rows ||
        pt.value->desc.shape[1] != target.expected_cols) {
        return Result<bool>::failure(std::format("drafter linear '{}' must have shape [{}, {}]",
                                                 target.name, target.expected_rows,
                                                 target.expected_cols));
    }
    drafter.tensors.push_back(std::move(*pt.value));
    ++out_quantized;
    return Result<bool>::success(true);
}

struct DrafterLayerCtx {
    const DrafterMtpConfig* cfg = nullptr;
    std::string dst_pfx;
    std::string src_pfx;
    uint64_t hd = 0ULL;
    uint64_t q_dim = 0ULL;
    uint64_t gate_up_rows = 0ULL;
    int32_t layer_idx = 0;
};

// Plan attention norms and Q/O INT4 projections for one FROZEN_KV_MTP drafter layer.
Result<bool> plan_drafter_mtp_attn(const SafetensorsCheckpoint& ckpt, const DrafterLayerCtx& ctx,
                                   DrafterPlan& drafter, size_t& out_quantized) {
    const DrafterMtpConfig& cfg = *ctx.cfg;
    if (auto r = append_drafter_passthrough_1d(ckpt, ctx.dst_pfx + "input_layernorm.weight",
                                               ctx.src_pfx + "input_layernorm.weight",
                                               cfg.hidden_size, drafter, ctx.layer_idx);
        !r.ok()) {
        return r;
    }
    if (auto r = append_drafter_linear(
            ckpt,
            {
                .name = ctx.dst_pfx + "self_attn.q_proj.weight",
                .expected_rows = ctx.q_dim,
                .expected_cols = cfg.hidden_size,
                .layer_idx = ctx.layer_idx,
            },
            {{.label = "q_proj", .src_name = ctx.src_pfx + "self_attn.q_proj.weight"}}, drafter,
            out_quantized);
        !r.ok()) {
        return r;
    }
    if (auto r = append_drafter_passthrough_1d(ckpt, ctx.dst_pfx + "self_attn.q_norm.weight",
                                               ctx.src_pfx + "self_attn.q_norm.weight", ctx.hd,
                                               drafter, ctx.layer_idx);
        !r.ok()) {
        return r;
    }
    if (auto r = append_drafter_linear(
            ckpt,
            {
                .name = ctx.dst_pfx + "self_attn.o_proj.weight",
                .expected_rows = cfg.hidden_size,
                .expected_cols = ctx.q_dim,
                .layer_idx = ctx.layer_idx,
            },
            {{.label = "o_proj", .src_name = ctx.src_pfx + "self_attn.o_proj.weight"}}, drafter,
            out_quantized);
        !r.ok()) {
        return r;
    }
    return append_drafter_passthrough_1d(ckpt, ctx.dst_pfx + "post_attention_layernorm.weight",
                                         ctx.src_pfx + "post_attention_layernorm.weight",
                                         cfg.hidden_size, drafter, ctx.layer_idx);
}

// Plan feedforward norms, fused gate_up/down INT4 projections, and layer_scalar for one MTP layer.
Result<bool> plan_drafter_mtp_mlp(const SafetensorsCheckpoint& ckpt, const DrafterLayerCtx& ctx,
                                  DrafterPlan& drafter, size_t& out_quantized) {
    const DrafterMtpConfig& cfg = *ctx.cfg;
    if (auto r =
            append_drafter_passthrough_1d(ckpt, ctx.dst_pfx + "pre_feedforward_layernorm.weight",
                                          ctx.src_pfx + "pre_feedforward_layernorm.weight",
                                          cfg.hidden_size, drafter, ctx.layer_idx);
        !r.ok()) {
        return r;
    }
    if (auto r = append_drafter_linear(
            ckpt,
            {
                .name = ctx.dst_pfx + "mlp.gate_up_proj.weight",
                .expected_rows = ctx.gate_up_rows,
                .expected_cols = cfg.hidden_size,
                .layer_idx = ctx.layer_idx,
            },
            {
                {.label = "gate_proj", .src_name = ctx.src_pfx + "mlp.gate_proj.weight"},
                {.label = "up_proj", .src_name = ctx.src_pfx + "mlp.up_proj.weight"},
            },
            drafter, out_quantized);
        !r.ok()) {
        return r;
    }
    if (auto r = append_drafter_linear(
            ckpt,
            {
                .name = ctx.dst_pfx + "mlp.down_proj.weight",
                .expected_rows = cfg.hidden_size,
                .expected_cols = cfg.intermediate_size,
                .layer_idx = ctx.layer_idx,
            },
            {{.label = "down_proj", .src_name = ctx.src_pfx + "mlp.down_proj.weight"}}, drafter,
            out_quantized);
        !r.ok()) {
        return r;
    }
    if (auto r =
            append_drafter_passthrough_1d(ckpt, ctx.dst_pfx + "post_feedforward_layernorm.weight",
                                          ctx.src_pfx + "post_feedforward_layernorm.weight",
                                          cfg.hidden_size, drafter, ctx.layer_idx);
        !r.ok()) {
        return r;
    }
    return append_drafter_passthrough_1d(ckpt, ctx.dst_pfx + "layer_scalar",
                                         ctx.src_pfx + "layer_scalar", 1ULL, drafter,
                                         ctx.layer_idx);
}

// Plan all attention and MLP tensors for one FROZEN_KV_MTP drafter transformer layer.
Result<bool> plan_drafter_mtp_layer(const SafetensorsCheckpoint& ckpt, const DrafterMtpConfig& cfg,
                                    uint64_t layer_idx, DrafterPlan& drafter,
                                    size_t& out_quantized) {
    const bool is_full = (cfg.layer_types[layer_idx] == "full_attention");
    const uint64_t hd = is_full ? cfg.global_head_dim : cfg.head_dim;
    uint64_t q_dim = 0ULL;
    uint64_t gate_up_rows = 0ULL;
    if (!checked_mul_u64(cfg.num_attention_heads, hd, q_dim) ||
        !checked_mul_u64(cfg.intermediate_size, 2ULL, gate_up_rows)) {
        return Result<bool>::failure("drafter layer dimension overflow");
    }

    const DrafterLayerCtx ctx{
        .cfg = &cfg,
        .dst_pfx = std::format("drafter.mtp.layers.{}.", layer_idx),
        .src_pfx = std::format("model.layers.{}.", layer_idx),
        .hd = hd,
        .q_dim = q_dim,
        .gate_up_rows = gate_up_rows,
        .layer_idx = static_cast<int32_t>(layer_idx),
    };
    if (auto r = plan_drafter_mtp_attn(ckpt, ctx, drafter, out_quantized); !r.ok()) {
        return r;
    }
    return plan_drafter_mtp_mlp(ckpt, ctx, drafter, out_quantized);
}

Result<bool> append_drafter_lm_head(const SafetensorsCheckpoint& ckpt, const DrafterMtpConfig& cfg,
                                    DrafterPlan& drafter, size_t& out_quantized) {
    auto lm_res = plan_mxfp8_tensor(ckpt, "drafter.mtp.lm_head.weight", "model.embed_tokens.weight",
                                    drafter.section_size, -1, kSectionDrafterMtp);
    if (!lm_res.ok()) {
        return Result<bool>::failure(std::move(lm_res.error));
    }
    if (lm_res.value->desc.shape.size() != 2U || lm_res.value->desc.shape[0] != cfg.vocab_size ||
        lm_res.value->desc.shape[1] != cfg.hidden_size) {
        return Result<bool>::failure(
            std::format("drafter model.embed_tokens.weight must have shape [{}, {}]",
                        cfg.vocab_size, cfg.hidden_size));
    }
    drafter.tensors.push_back(std::move(*lm_res.value));
    ++out_quantized;
    return Result<bool>::success(true);
}

nlohmann::json build_drafter_mtp_meta(const ConvertOptions& options, WarpArchId arch_id,
                                      const DrafterMtpConfig& cfg) {
    std::string detected_repo;
    std::string detected_rev;
    detect_hf_cache_provenance(options.drafter_dir, detected_repo, detected_rev);

    const std::string_view default_repo =
        (arch_id == WarpArchId::GEMMA4) ? kDefaultGemma4MoeDrafterRepo : kDefaultGemma4DrafterRepo;
    std::string repo = options.drafter_repo;
    if (repo.empty()) {
        repo = detected_repo.empty() ? std::string(default_repo) : detected_repo;
    }
    std::string revision = options.drafter_revision;
    if (revision.empty()) {
        revision = detected_rev.empty() ? std::string(kDefaultDrafterRevision) : detected_rev;
    }

    return nlohmann::json{
        {"type", "frozen_kv_mtp"},
        {"model_type", cfg.model_type},
        {"hidden_size", cfg.hidden_size},
        {"intermediate_size", cfg.intermediate_size},
        {"num_layers", cfg.num_layers},
        {"layer_types", cfg.layer_types},
        {"backbone_hidden_size", cfg.backbone_hidden_size},
        {"target_swa_layer", cfg.target_swa_layer},
        {"target_global_layer", cfg.target_global_layer},
        {"head_dim", cfg.head_dim},
        {"global_head_dim", cfg.global_head_dim},
        {"num_attention_heads", cfg.num_attention_heads},
        {"num_key_value_heads", cfg.num_key_value_heads},
        {"num_global_key_value_heads", cfg.num_global_key_value_heads},
        {"sliding_window", cfg.sliding_window},
        {"rms_norm_eps", cfg.rms_norm_eps},
        {"final_logit_softcapping", cfg.final_logit_softcapping},
        {"use_ordered_embeddings", false},
        {"body_codec", warp_codec_name(WarpCodec::INT4_SYM_G32)},
        {"lm_head_codec", warp_codec_name(WarpCodec::MXFP8)},
        {"repo", std::move(repo)},
        {"revision", std::move(revision)},
    };
}

} // namespace

// Plan the optional drafter/mtp binary section (INT4_SYM_G32 body + MXFP8 lm_head) and metadata.
Result<DrafterPlan> plan_drafter_mtp(const ConvertOptions& options, WarpArchId arch_id,
                                     const SafetensorsCheckpoint& drafter_ckpt,
                                     const CommonMetaInputs& meta_inputs,
                                     size_t& out_quantized_tensors) {
    out_quantized_tensors = 0U;
    if (arch_id != WarpArchId::GEMMA4_UNIFIED && arch_id != WarpArchId::GEMMA4) {
        return Result<DrafterPlan>::failure(
            "drafter/mtp is only supported for gemma4_unified and gemma4 architectures");
    }

    auto target_res = parse_drafter_target_geom(meta_inputs.hf_config);
    if (!target_res.ok()) {
        return Result<DrafterPlan>::failure(std::move(target_res.error));
    }
    auto drafter_cfg_json = read_json_file(options.drafter_dir / "config.json");
    if (!drafter_cfg_json.ok()) {
        return Result<DrafterPlan>::failure(std::move(drafter_cfg_json.error));
    }
    auto cfg_res = parse_drafter_mtp_config(*drafter_cfg_json.value, *target_res.value);
    if (!cfg_res.ok()) {
        return Result<DrafterPlan>::failure(std::move(cfg_res.error));
    }
    const DrafterMtpConfig& cfg = *cfg_res.value;

    uint64_t pre_in_cols = 0ULL;
    if (!checked_mul_u64(cfg.backbone_hidden_size, 2ULL, pre_in_cols)) {
        return Result<DrafterPlan>::failure("drafter pre_projection dimension overflow");
    }

    DrafterPlan drafter;
    drafter.tensors.reserve(static_cast<size_t>((cfg.num_layers * 10ULL) + 4ULL));

    if (auto r = append_drafter_linear(
            drafter_ckpt,
            {
                .name = "drafter.mtp.pre_projection.weight",
                .expected_rows = cfg.hidden_size,
                .expected_cols = pre_in_cols,
            },
            {{.label = "pre_projection", .src_name = "pre_projection.weight"}}, drafter,
            out_quantized_tensors);
        !r.ok()) {
        return Result<DrafterPlan>::failure(std::move(r.error));
    }

    for (uint64_t i = 0ULL; i < cfg.num_layers; ++i) {
        if (auto r = plan_drafter_mtp_layer(drafter_ckpt, cfg, i, drafter, out_quantized_tensors);
            !r.ok()) {
            return Result<DrafterPlan>::failure(std::move(r.error));
        }
    }

    if (auto r = append_drafter_passthrough_1d(drafter_ckpt, "drafter.mtp.norm.weight",
                                               "model.norm.weight", cfg.hidden_size, drafter);
        !r.ok()) {
        return Result<DrafterPlan>::failure(std::move(r.error));
    }
    if (auto r = append_drafter_linear(
            drafter_ckpt,
            {
                .name = "drafter.mtp.post_projection.weight",
                .expected_rows = cfg.backbone_hidden_size,
                .expected_cols = cfg.hidden_size,
            },
            {{.label = "post_projection", .src_name = "post_projection.weight"}}, drafter,
            out_quantized_tensors);
        !r.ok()) {
        return Result<DrafterPlan>::failure(std::move(r.error));
    }
    if (auto r = append_drafter_lm_head(drafter_ckpt, cfg, drafter, out_quantized_tensors);
        !r.ok()) {
        return Result<DrafterPlan>::failure(std::move(r.error));
    }

    drafter.meta_json = build_drafter_mtp_meta(options, arch_id, cfg);
    return Result<DrafterPlan>::success(std::move(drafter));
}

} // namespace warp::detail
