#include "warp_convert_internal.hpp"

#include "json_parse.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <format>
#include <limits>
#include <nlohmann/json.hpp>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace warp::detail {

namespace {

constexpr std::string_view kDefaultGemma4MoeModelId = "gemma4:26b-a4b-it-qat";
constexpr std::string_view kDefaultGemma4MoeRepo = "google/gemma-4-26B-A4B-it-qat-q4_0-unquantized";

struct Gemma4MoeConfig {
    uint32_t num_hidden_layers = 0U;
    uint32_t hidden_size = 0U;
    uint32_t num_experts = 0U;
    uint32_t top_k_experts = 0U;
    uint32_t moe_intermediate_size = 0U;
    bool attention_k_eq_v = false;
    bool tie_word_embeddings = true;
    std::vector<std::string> layer_types;
};

bool read_positive_u32(const nlohmann::json& obj, std::string_view key, uint32_t& out) {
    const auto it = obj.find(key);
    uint64_t raw = 0ULL;
    if (it == obj.end() || !parse_u64(*it, raw) || raw == 0ULL ||
        raw > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    out = static_cast<uint32_t>(raw);
    return true;
}

Result<Gemma4MoeConfig> parse_gemma4_moe_config(const nlohmann::json& config) {
    auto text_cfg_res = resolve_text_config(config);
    if (!text_cfg_res.ok()) {
        return Result<Gemma4MoeConfig>::failure(std::move(text_cfg_res.error));
    }
    const nlohmann::json& text_cfg = **text_cfg_res.value;

    auto enable_moe_res = parse_optional_json_bool(text_cfg, "enable_moe_block");
    if (!enable_moe_res.ok()) {
        return Result<Gemma4MoeConfig>::failure(std::move(enable_moe_res.error));
    }
    if (!enable_moe_res.value->has_value()) {
        enable_moe_res = parse_optional_json_bool(config, "enable_moe_block");
        if (!enable_moe_res.ok()) {
            return Result<Gemma4MoeConfig>::failure(std::move(enable_moe_res.error));
        }
    }
    if (!enable_moe_res.value->value_or(false)) {
        return Result<Gemma4MoeConfig>::failure(
            "gemma4 config.json requires enable_moe_block=true");
    }

    Gemma4MoeConfig out;
    if (!read_positive_u32(text_cfg, "num_hidden_layers", out.num_hidden_layers) ||
        out.num_hidden_layers > kMaxHiddenLayers) {
        return Result<Gemma4MoeConfig>::failure(
            "config.json missing valid positive integer num_hidden_layers");
    }
    if (!read_positive_u32(text_cfg, "hidden_size", out.hidden_size)) {
        return Result<Gemma4MoeConfig>::failure(
            "config.json missing valid positive integer hidden_size");
    }
    if (!read_positive_u32(text_cfg, "num_experts", out.num_experts)) {
        return Result<Gemma4MoeConfig>::failure(
            "config.json missing valid positive integer num_experts");
    }
    if (!read_positive_u32(text_cfg, "top_k_experts", out.top_k_experts) ||
        out.top_k_experts > out.num_experts) {
        return Result<Gemma4MoeConfig>::failure(
            "config.json missing valid top_k_experts in [1, num_experts]");
    }
    if (!read_positive_u32(text_cfg, "moe_intermediate_size", out.moe_intermediate_size)) {
        return Result<Gemma4MoeConfig>::failure(
            "config.json missing valid positive integer moe_intermediate_size");
    }

    auto keqv_res = parse_optional_json_bool(text_cfg, "attention_k_eq_v");
    if (!keqv_res.ok()) {
        return Result<Gemma4MoeConfig>::failure(std::move(keqv_res.error));
    }
    out.attention_k_eq_v = keqv_res.value->value_or(false);

    auto lt_res = parse_layer_types(text_cfg, out.num_hidden_layers);
    if (!lt_res.ok()) {
        return Result<Gemma4MoeConfig>::failure(std::move(lt_res.error));
    }
    out.layer_types = std::move(*lt_res.value);

    auto tie_res = parse_optional_json_bool(text_cfg, "tie_word_embeddings");
    if (!tie_res.ok()) {
        return Result<Gemma4MoeConfig>::failure(std::move(tie_res.error));
    }
    if (!tie_res.value->has_value()) {
        tie_res = parse_optional_json_bool(config, "tie_word_embeddings");
        if (!tie_res.ok()) {
            return Result<Gemma4MoeConfig>::failure(std::move(tie_res.error));
        }
    }
    out.tie_word_embeddings = tie_res.value->value_or(true);
    if (!out.tie_word_embeddings) {
        return Result<Gemma4MoeConfig>::failure(
            "untied lm_head (tie_word_embeddings=false) is not yet supported for gemma4");
    }

    return Result<Gemma4MoeConfig>::success(std::move(out));
}

Result<bool> plan_gemma4_moe_layer_qkv(const SafetensorsCheckpoint& ckpt,
                                       const Gemma4MoeConfig& cfg, uint32_t layer_idx,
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
            (layer_idx < cfg.layer_types.size() && cfg.layer_types[layer_idx] == "full_attention");
        cfg.attention_k_eq_v && is_full_attn) {
        return append_dense_int4(ckpt, prefix + "self_attn.qk_proj.weight",
                                 {
                                     {.label = "q_proj", .src_name = q_name},
                                     {.label = "k_proj", .src_name = k_name},
                                 },
                                 plan, layer_i32);
    }
    return Result<bool>::failure("missing required tensor '" + v_name + "'");
}

Result<bool> plan_gemma4_moe_layer_router(const SafetensorsCheckpoint& ckpt,
                                          const Gemma4MoeConfig& cfg, const std::string& prefix,
                                          int32_t layer_i32, LayoutPlan& plan) {
    const std::string proj_name = prefix + "router.proj.weight";
    const std::string scale_name = prefix + "router.scale";
    const std::string per_exp_name = prefix + "router.per_expert_scale";

    auto validate_shape = [&](const std::string& name,
                              std::span<const uint64_t> expected) -> Result<bool> {
        const TensorInfo* info = ckpt.find(name);
        if (info == nullptr) {
            return Result<bool>::failure(std::format("missing required tensor '{}'", name));
        }
        if (info->shape.size() != expected.size() ||
            !std::equal(info->shape.begin(), info->shape.end(), expected.begin())) {
            return Result<bool>::failure(
                std::format("unexpected shape for router tensor '{}'", name));
        }
        return Result<bool>::success(true);
    };

    const std::array<uint64_t, 2> proj_shape{cfg.num_experts, cfg.hidden_size};
    const std::array<uint64_t, 1> scale_shape{cfg.hidden_size};
    const std::array<uint64_t, 1> per_exp_shape{cfg.num_experts};
    if (auto r = validate_shape(proj_name, proj_shape); !r.ok()) {
        return r;
    }
    if (auto r = validate_shape(scale_name, scale_shape); !r.ok()) {
        return r;
    }
    if (auto r = validate_shape(per_exp_name, per_exp_shape); !r.ok()) {
        return r;
    }

    constexpr std::array<std::string_view, 3> kRouterTensors = {
        "router.proj.weight",
        "router.scale",
        "router.per_expert_scale",
    };
    return append_dense_passthroughs(ckpt, prefix, prefix, kRouterTensors, plan, layer_i32);
}

Result<MoeLayerPlan> validate_gemma4_moe_layer_experts(const SafetensorsCheckpoint& ckpt,
                                                       const Gemma4MoeConfig& cfg,
                                                       uint32_t layer_idx,
                                                       const std::string& prefix) {
    const std::string gate_up_name = prefix + "experts.gate_up_proj";
    const std::string down_name = prefix + "experts.down_proj";

    const TensorInfo* gu_info = ckpt.find(gate_up_name);
    if (gu_info == nullptr) {
        return Result<MoeLayerPlan>::failure(
            std::format("missing required 3D expert tensor '{}'", gate_up_name));
    }
    if (!float_dtype_to_codec(gu_info->dtype).has_value()) {
        return Result<MoeLayerPlan>::failure(
            std::format("3D expert tensor '{}' has unsupported dtype '{}' (expected BF16/F16/F32)",
                        gate_up_name, dtype_name(gu_info->dtype)));
    }
    const uint64_t gate_up_rows = static_cast<uint64_t>(cfg.moe_intermediate_size) * 2ULL;
    if (gu_info->shape.size() != 3U || gu_info->shape[0] != cfg.num_experts ||
        gu_info->shape[1] != gate_up_rows || gu_info->shape[2] != cfg.hidden_size) {
        return Result<MoeLayerPlan>::failure(
            std::format("3D expert tensor '{}' must have shape [{}, {}, {}]", gate_up_name,
                        cfg.num_experts, gate_up_rows, cfg.hidden_size));
    }

    const TensorInfo* down_info = ckpt.find(down_name);
    if (down_info == nullptr) {
        return Result<MoeLayerPlan>::failure(
            std::format("missing required 3D expert tensor '{}'", down_name));
    }
    if (!float_dtype_to_codec(down_info->dtype).has_value()) {
        return Result<MoeLayerPlan>::failure(
            std::format("3D expert tensor '{}' has unsupported dtype '{}' (expected BF16/F16/F32)",
                        down_name, dtype_name(down_info->dtype)));
    }
    if (down_info->shape.size() != 3U || down_info->shape[0] != cfg.num_experts ||
        down_info->shape[1] != cfg.hidden_size ||
        down_info->shape[2] != cfg.moe_intermediate_size) {
        return Result<MoeLayerPlan>::failure(
            std::format("3D expert tensor '{}' must have shape [{}, {}, {}]", down_name,
                        cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size));
    }

    return Result<MoeLayerPlan>::success(MoeLayerPlan{
        .layer_index = static_cast<int32_t>(layer_idx),
        .gate_up_src_name = gate_up_name,
        .down_src_name = down_name,
        .gate_up_dtype = gu_info->dtype,
        .down_dtype = down_info->dtype,
    });
}

Result<bool> plan_gemma4_moe_layer(const SafetensorsCheckpoint& ckpt, const ConvertOptions& options,
                                   const Gemma4MoeConfig& cfg, uint32_t layer_idx, LayoutPlan& plan,
                                   MoePlan& moe_plan) {
    const auto layer_i32 = static_cast<int32_t>(layer_idx);
    const std::string prefix = std::format("model.language_model.layers.{}.", layer_idx);

    constexpr std::array<std::string_view, 2> kQkNorms = {
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
    };
    constexpr std::array<std::string_view, 2> kPostAttnNorms = {
        "post_attention_layernorm.weight",
        "pre_feedforward_layernorm.weight",
    };
    constexpr std::array<std::string_view, 4> kTailWeights = {
        "pre_feedforward_layernorm_2.weight",
        "post_feedforward_layernorm_2.weight",
        "post_feedforward_layernorm.weight",
        "layer_scalar",
    };

    if (auto r = append_dense_passthrough(ckpt, prefix + "input_layernorm.weight",
                                          prefix + "input_layernorm.weight", plan, layer_i32);
        !r.ok()) {
        return r;
    }
    if (auto r = plan_gemma4_moe_layer_qkv(ckpt, cfg, layer_idx, prefix, plan); !r.ok()) {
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
    if (auto r = append_dense_passthroughs(ckpt, prefix, prefix, kPostAttnNorms, plan, layer_i32);
        !r.ok()) {
        return r;
    }

    if (options.fuse_gate_up) {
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
    } else {
        if (auto r = append_dense_int4(
                ckpt, prefix + "mlp.gate_proj.weight",
                {{.label = "gate_proj", .src_name = prefix + "mlp.gate_proj.weight"}}, plan,
                layer_i32);
            !r.ok()) {
            return r;
        }
        if (auto r = append_dense_int4(
                ckpt, prefix + "mlp.up_proj.weight",
                {{.label = "up_proj", .src_name = prefix + "mlp.up_proj.weight"}}, plan, layer_i32);
            !r.ok()) {
            return r;
        }
    }

    if (auto r = append_dense_int4(
            ckpt, prefix + "mlp.down_proj.weight",
            {{.label = "down_proj", .src_name = prefix + "mlp.down_proj.weight"}}, plan, layer_i32);
        !r.ok()) {
        return r;
    }
    if (auto r = append_dense_passthrough(ckpt, prefix + "post_feedforward_layernorm_1.weight",
                                          prefix + "post_feedforward_layernorm_1.weight", plan,
                                          layer_i32);
        !r.ok()) {
        return r;
    }
    if (auto r = plan_gemma4_moe_layer_router(ckpt, cfg, prefix, layer_i32, plan); !r.ok()) {
        return r;
    }
    if (auto r = append_dense_passthroughs(ckpt, prefix, prefix, kTailWeights, plan, layer_i32);
        !r.ok()) {
        return r;
    }

    auto exp_res = validate_gemma4_moe_layer_experts(ckpt, cfg, layer_idx, prefix);
    if (!exp_res.ok()) {
        return Result<bool>::failure(std::move(exp_res.error));
    }
    moe_plan.layers.push_back(std::move(*exp_res.value));
    return Result<bool>::success(true);
}

} // namespace

Result<LayoutPlan> plan_gemma4_moe(const ConvertOptions& options, const SafetensorsCheckpoint& ckpt,
                                   CommonMetaInputs& meta_inputs) {
    auto cfg_res = parse_gemma4_moe_config(meta_inputs.hf_config);
    if (!cfg_res.ok()) {
        return Result<LayoutPlan>::failure(std::move(cfg_res.error));
    }
    const Gemma4MoeConfig& cfg = *cfg_res.value;

    auto moe_layout_res = compute_moe_blob_layout(
        WarpCodec::INT4_SYM_G32, MoeActivation::GeGlu, MoeRouterPolicy::PreNormScaledSoftmax,
        cfg.num_hidden_layers, cfg.num_experts, cfg.top_k_experts, cfg.hidden_size,
        cfg.moe_intermediate_size, true);
    if (!moe_layout_res.ok()) {
        return Result<LayoutPlan>::failure(std::move(moe_layout_res.error));
    }

    Result<MoeExpertProfile> prof_res =
        options.expert_profile_path.empty()
            ? make_uniform_moe_profile(cfg.num_hidden_layers, cfg.num_experts)
            : load_moe_profile_file(options.expert_profile_path, cfg.num_hidden_layers,
                                    cfg.num_experts);
    if (!prof_res.ok()) {
        return Result<LayoutPlan>::failure(std::move(prof_res.error));
    }
    auto prof_bytes_res = serialize_moe_prof(*prof_res.value);
    if (!prof_bytes_res.ok()) {
        return Result<LayoutPlan>::failure(std::move(prof_bytes_res.error));
    }

    meta_inputs.default_model_id = std::string(kDefaultGemma4MoeModelId);
    meta_inputs.default_upstream_repo = std::string(kDefaultGemma4MoeRepo);
    meta_inputs.pipeline = "A";
    meta_inputs.embed_placement = options.mxfp8_lm_head ? "pinned_ram" : "vram";
    meta_inputs.capabilities = nlohmann::json{
        {"chat", true},     {"tools", true},
        {"thinking", true}, {"structured_outputs", true},
        {"vision", false},  {"audio", false},
        {"moe", true},      {"tie_word_embeddings", cfg.tie_word_embeddings},
    };

    LayoutPlan plan;
    auto embed_res = plan_passthrough_tensor(ckpt, "model.language_model.embed_tokens.weight",
                                             "model.language_model.embed_tokens.weight",
                                             "embeddings", plan.embeddings_size);
    if (!embed_res.ok()) {
        return Result<LayoutPlan>::failure(std::move(embed_res.error));
    }
    if (embed_res.value->desc.shape.size() != 2U ||
        embed_res.value->desc.shape[1] != cfg.hidden_size) {
        return Result<LayoutPlan>::failure(
            std::format("embed_tokens.weight must be 2D with hidden_size={} (got rank {})",
                        cfg.hidden_size, embed_res.value->desc.shape.size()));
    }
    plan.embed_plan = std::move(*embed_res.value);

    const uint64_t per_layer_tensors = options.fuse_gate_up ? 17ULL : 18ULL;
    plan.dense_plan.reserve(static_cast<size_t>((cfg.num_hidden_layers * per_layer_tensors) +
                                                (options.mxfp8_lm_head ? 2ULL : 1ULL)));

    MoePlan moe_plan;
    moe_plan.layout = std::move(*moe_layout_res.value);
    moe_plan.layout_json_text = serialize_moe_layout_json(moe_plan.layout);
    moe_plan.prof_bytes = std::move(*prof_bytes_res.value);
    moe_plan.layers.reserve(cfg.num_hidden_layers);

    for (uint32_t i = 0U; i < cfg.num_hidden_layers; ++i) {
        if (auto r = plan_gemma4_moe_layer(ckpt, options, cfg, i, plan, moe_plan); !r.ok()) {
            return Result<LayoutPlan>::failure(std::move(r.error));
        }
    }

    if (auto r = append_dense_passthrough(ckpt, "model.language_model.norm.weight",
                                          "model.language_model.norm.weight", plan);
        !r.ok()) {
        return Result<LayoutPlan>::failure(std::move(r.error));
    }
    if (options.mxfp8_lm_head) {
        auto lm_res =
            plan_mxfp8_tensor(ckpt, "model.language_model.lm_head.weight",
                              "model.language_model.embed_tokens.weight", plan.dense_size);
        if (!lm_res.ok()) {
            return Result<LayoutPlan>::failure(std::move(lm_res.error));
        }
        plan.dense_plan.push_back(std::move(*lm_res.value));
        ++plan.quantized_tensors;
    }

    plan.moe_plan = std::move(moe_plan);
    return Result<LayoutPlan>::success(std::move(plan));
}

} // namespace warp::detail
