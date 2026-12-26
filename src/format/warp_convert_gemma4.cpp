#include "warp_convert_internal.hpp"

#include "json_parse.hpp"

#include <array>
#include <cstdint>
#include <format>
#include <nlohmann/json.hpp>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace warp::detail {

namespace {

constexpr std::string_view kDefaultGemma4ModelId = "gemma4:12b-it-qat";
constexpr std::string_view kDefaultGemma4Repo = "google/gemma-4-12B-it-qat-q4_0-unquantized";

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

} // namespace warp::detail
