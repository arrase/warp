#include "warp_convert_internal.hpp"

#include "format_internal.hpp"
#include "json_parse.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <format>
#include <limits>
#include <nlohmann/json.hpp>
#include <optional>
#include <span>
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

Result<bool> plan_gemma4_moe_layer_router(const SafetensorsCheckpoint& ckpt,
                                          const Gemma4MoeConfig& cfg, const std::string& prefix,
                                          int32_t layer_i32, LayoutPlan& plan) {
    const std::string proj_name = prefix + "router.proj.weight";
    const std::string scale_name = prefix + "router.scale";
    const std::string per_exp_name = prefix + "router.per_expert_scale";

    auto validate_shape = [&](const std::string& name, std::span<const uint64_t> expected) {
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
    if (const uint64_t gate_up_rows = static_cast<uint64_t>(cfg.moe_intermediate_size) * 2ULL;
        gu_info->shape.size() != 3U || gu_info->shape[0] != cfg.num_experts ||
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

    constexpr std::array<std::string_view, 4> kTailWeights = {
        "pre_feedforward_layernorm_2.weight",
        "post_feedforward_layernorm_2.weight",
        "post_feedforward_layernorm.weight",
        "layer_scalar",
    };

    if (auto r = plan_gemma4_layer_attention(ckpt, cfg.attention_k_eq_v, cfg.layer_types, layer_idx,
                                             prefix, plan);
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

struct Gemma4VisionConfig {
    uint32_t num_layers = 0U;
    uint32_t hidden_size = 0U;
    uint32_t num_heads = 0U;
    uint32_t num_kv_heads = 0U;
    uint32_t head_dim = 0U;
    uint32_t intermediate_size = 0U;
    uint32_t patch_size = 0U;
    uint32_t pooling_kernel_size = 0U;
    uint32_t position_embedding_size = 0U;
    uint32_t max_soft_tokens = 0U;
    uint32_t vision_out_dim = 0U;
    uint32_t boi_token_id = 0U;
    uint32_t image_token_id = 0U;
    uint32_t eoi_token_id = 0U;
    double rope_theta = 0.0;
    double rms_norm_eps = 1.0e-6;
    bool standardize = false;
    bool use_clipped_linears = false;
};

bool read_non_neg_u32(const nlohmann::json& obj, std::string_view key, uint32_t& out) {
    const auto it = obj.find(key);
    uint64_t raw = 0ULL;
    if (it == obj.end() || !parse_u64(*it, raw) || raw > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    out = static_cast<uint32_t>(raw);
    return true;
}

bool read_positive_f64(const nlohmann::json& obj, std::string_view key, double& out) {
    const auto it = obj.find(key);
    if (it == obj.end() || it->is_boolean() || !it->is_number()) {
        return false;
    }
    const double val = it->get<double>();
    if (!std::isfinite(val) || val <= 0.0) {
        return false;
    }
    out = val;
    return true;
}

bool checkpoint_has_vision_tower(const SafetensorsCheckpoint& ckpt) {
    return std::ranges::any_of(ckpt.tensor_names(), [](const std::string& name) noexcept {
        return name.starts_with("model.vision_tower.");
    });
}

Result<double> parse_vision_rope_theta(const nlohmann::json& vis_cfg) {
    if (const auto rp_it = vis_cfg.find("rope_parameters");
        rp_it != vis_cfg.end() && !rp_it->is_null()) {
        if (!rp_it->is_object()) {
            return Result<double>::failure("vision_config.rope_parameters must be a JSON object");
        }
        if (const auto rt_it = rp_it->find("rope_type");
            rt_it != rp_it->end() && !rt_it->is_null()) {
            if (!rt_it->is_string()) {
                return Result<double>::failure("vision_config.rope_parameters.rope_type must be a "
                                               "string");
            }
            const std::string_view rt = rt_it->get_ref<const std::string&>();
            if (rt != "default" && rt != "axial") {
                return Result<double>::failure(std::format(
                    "unsupported vision_config.rope_parameters.rope_type '{}' (expected 'default' "
                    "or 'axial')",
                    rt));
            }
        }
        double theta = 0.0;
        if (!read_positive_f64(*rp_it, "rope_theta", theta)) {
            return Result<double>::failure(
                "vision_config.rope_parameters missing valid positive rope_theta");
        }
        return Result<double>::success(theta);
    }

    double theta = 0.0;
    if (!read_positive_f64(vis_cfg, "rope_theta", theta)) {
        return Result<double>::failure("vision_config missing valid positive rope_theta");
    }
    return Result<double>::success(theta);
}

Result<Gemma4VisionConfig> parse_gemma4_vision_config(const nlohmann::json& hf_config,
                                                      const nlohmann::json& vis_cfg,
                                                      uint32_t text_hidden_size) {
    Gemma4VisionConfig out;
    out.vision_out_dim = text_hidden_size;

    if (!read_positive_u32(vis_cfg, "num_hidden_layers", out.num_layers) ||
        out.num_layers > kMaxHiddenLayers) {
        return Result<Gemma4VisionConfig>::failure(
            "vision_config missing valid positive integer num_hidden_layers");
    }
    if (!read_positive_u32(vis_cfg, "hidden_size", out.hidden_size) ||
        !read_positive_u32(vis_cfg, "num_attention_heads", out.num_heads) ||
        !read_positive_u32(vis_cfg, "head_dim", out.head_dim) ||
        !read_positive_u32(vis_cfg, "intermediate_size", out.intermediate_size) ||
        !read_positive_u32(vis_cfg, "patch_size", out.patch_size) ||
        !read_positive_u32(vis_cfg, "pooling_kernel_size", out.pooling_kernel_size)) {
        return Result<Gemma4VisionConfig>::failure(
            "vision_config missing required positive integer geometry fields");
    }
    out.num_kv_heads = out.num_heads;
    if (const auto kv_it = vis_cfg.find("num_key_value_heads");
        kv_it != vis_cfg.end() && !kv_it->is_null()) {
        if (!read_positive_u32(vis_cfg, "num_key_value_heads", out.num_kv_heads)) {
            return Result<Gemma4VisionConfig>::failure(
                "vision_config.num_key_value_heads must be a positive integer");
        }
        if (out.num_kv_heads != out.num_heads) {
            return Result<Gemma4VisionConfig>::failure(std::format(
                "vision_config.num_key_value_heads ({}) must equal num_attention_heads ({})",
                out.num_kv_heads, out.num_heads));
        }
    }
    if (const auto pos_it = vis_cfg.find("position_embedding_size");
        pos_it != vis_cfg.end() && !pos_it->is_null() &&
        !read_positive_u32(vis_cfg, "position_embedding_size", out.position_embedding_size)) {
        return Result<Gemma4VisionConfig>::failure(
            "vision_config.position_embedding_size must be a positive integer");
    }
    if (!read_positive_u32(vis_cfg, "max_soft_tokens", out.max_soft_tokens) &&
        !read_positive_u32(hf_config, "vision_soft_tokens_per_image", out.max_soft_tokens) &&
        !read_positive_u32(vis_cfg, "default_output_length", out.max_soft_tokens)) {
        return Result<Gemma4VisionConfig>::failure(
            "config.json missing valid positive vision_soft_tokens_per_image / "
            "default_output_length");
    }
    if (!read_non_neg_u32(hf_config, "boi_token_id", out.boi_token_id) ||
        !read_non_neg_u32(hf_config, "image_token_id", out.image_token_id) ||
        !read_non_neg_u32(hf_config, "eoi_token_id", out.eoi_token_id)) {
        return Result<Gemma4VisionConfig>::failure(
            "config.json missing required boi_token_id / image_token_id / eoi_token_id");
    }

    auto rope_res = parse_vision_rope_theta(vis_cfg);
    if (!rope_res.ok()) {
        return Result<Gemma4VisionConfig>::failure(std::move(rope_res.error));
    }
    out.rope_theta = *rope_res.value;

    if (const auto eps_it = vis_cfg.find("rms_norm_eps");
        eps_it != vis_cfg.end() && !eps_it->is_null() &&
        !read_positive_f64(vis_cfg, "rms_norm_eps", out.rms_norm_eps)) {
        return Result<Gemma4VisionConfig>::failure(
            "vision_config.rms_norm_eps must be a finite positive number");
    }

    auto std_res = parse_optional_json_bool(vis_cfg, "standardize");
    if (!std_res.ok()) {
        return Result<Gemma4VisionConfig>::failure("vision_config." + std_res.error);
    }
    out.standardize = std_res.value->value_or(false);

    auto clip_res = parse_optional_json_bool(vis_cfg, "use_clipped_linears");
    if (!clip_res.ok()) {
        return Result<Gemma4VisionConfig>::failure("vision_config." + clip_res.error);
    }
    out.use_clipped_linears = clip_res.value->value_or(false);
    if (out.use_clipped_linears) {
        return Result<Gemma4VisionConfig>::failure(
            "vision_config.use_clipped_linears=true is not supported");
    }

    return Result<Gemma4VisionConfig>::success(out);
}

Result<bool> append_vision_bf16_tensor(const SafetensorsCheckpoint& ckpt, std::string_view name,
                                       std::string_view src_name,
                                       std::span<const uint64_t> expected_shape, VisionPlan& vis,
                                       int32_t layer_index = -1) {
    const TensorInfo* info = ckpt.find(src_name);
    if (info == nullptr) {
        return Result<bool>::failure(std::format("missing required vision tensor '{}'", src_name));
    }
    if (info->dtype != DType::BF16) {
        return Result<bool>::failure(std::format("vision tensor '{}' must be BF16 (got '{}')",
                                                 src_name, dtype_name(info->dtype)));
    }
    if (info->shape.size() != expected_shape.size() ||
        !std::equal(info->shape.begin(), info->shape.end(), expected_shape.begin())) {
        return Result<bool>::failure(
            std::format("unexpected shape for vision tensor '{}'", src_name));
    }

    auto pt = plan_passthrough_tensor(ckpt, name, src_name, kSectionVision, vis.section_size,
                                      layer_index);
    if (!pt.ok()) {
        return Result<bool>::failure(std::move(pt.error));
    }
    vis.tensors.push_back(std::move(*pt.value));
    return Result<bool>::success(true);
}

struct VisionFusedSliceSpec {
    std::string label;
    std::string src_name;
    uint64_t expected_rows = 0ULL;
};

Result<bool> append_vision_fused_bf16_tensor(const SafetensorsCheckpoint& ckpt,
                                             const std::string& name,
                                             std::span<const VisionFusedSliceSpec> slices,
                                             uint64_t expected_k, VisionPlan& vis,
                                             int32_t layer_index) {
    uint64_t total_n = 0ULL;
    std::vector<WarpFusedSlice> fused_slices;
    std::vector<std::string> src_names;
    src_names.reserve(slices.size());
    if (slices.size() > 1U) {
        fused_slices.reserve(slices.size());
    }

    for (const VisionFusedSliceSpec& slice : slices) {
        const TensorInfo* info = ckpt.find(slice.src_name);
        if (info == nullptr) {
            return Result<bool>::failure(
                std::format("missing required vision tensor '{}'", slice.src_name));
        }
        if (info->dtype != DType::BF16) {
            return Result<bool>::failure(std::format("vision tensor '{}' must be BF16 (got '{}')",
                                                     slice.src_name, dtype_name(info->dtype)));
        }
        if (info->shape.size() != 2U || info->shape[0] != slice.expected_rows ||
            info->shape[1] != expected_k) {
            return Result<bool>::failure(
                std::format("unexpected shape for vision linear tensor '{}' (expected [{}, {}])",
                            slice.src_name, slice.expected_rows, expected_k));
        }
        if (!checked_add_u64(total_n, info->shape[0], total_n)) {
            return Result<bool>::failure(
                std::format("row count overflow for vision tensor '{}'", name));
        }
        src_names.push_back(slice.src_name);
        if (slices.size() > 1U) {
            fused_slices.push_back(WarpFusedSlice{.name = slice.label, .rows = info->shape[0]});
        }
    }

    uint64_t numel = 0ULL;
    uint64_t total_bytes = 0ULL;
    uint64_t offset = 0ULL;
    uint64_t next_cursor = 0ULL;
    if (!checked_mul_u64(total_n, expected_k, numel) ||
        !checked_mul_u64(numel, sizeof(uint16_t), total_bytes) ||
        !checked_round_up_u64(vis.section_size, kWarpPlaneAlign, offset) ||
        !checked_add_u64(offset, total_bytes, next_cursor)) {
        return Result<bool>::failure(
            std::format("section size overflow planning vision tensor '{}'", name));
    }
    vis.section_size = next_cursor;

    PlannedTensor planned;
    planned.desc.name = name;
    planned.desc.section = std::string(kSectionVision);
    planned.desc.codec = WarpCodec::BF16;
    planned.desc.shape = {total_n, expected_k};
    planned.desc.data_offset = offset;
    planned.desc.data_size = total_bytes;
    planned.desc.fused_slices = std::move(fused_slices);
    planned.src_names = std::move(src_names);
    planned.layer_index = layer_index;
    vis.tensors.push_back(std::move(planned));
    return Result<bool>::success(true);
}

Result<bool> plan_gemma4_vision_non_layer(const SafetensorsCheckpoint& ckpt,
                                          Gemma4VisionConfig& vcfg, VisionPlan& vis) {
    uint64_t patch_area = 0ULL;
    uint64_t patch_dim = 0ULL;
    if (!checked_mul_u64(vcfg.patch_size, vcfg.patch_size, patch_area) ||
        !checked_mul_u64(patch_area, 3ULL, patch_dim)) {
        return Result<bool>::failure("vision patch dimension overflow");
    }

    const std::array<uint64_t, 2> input_proj_shape{vcfg.hidden_size, patch_dim};
    if (auto r = append_vision_bf16_tensor(
            ckpt, "model.vision_tower.patch_embedder.input_proj.weight",
            "model.vision_tower.patch_embedder.input_proj.weight", input_proj_shape, vis);
        !r.ok()) {
        return r;
    }

    const std::string_view pos_name = "model.vision_tower.patch_embedder.position_embedding_table";
    const TensorInfo* pos_info = ckpt.find(pos_name);
    if (pos_info == nullptr) {
        return Result<bool>::failure(std::format("missing required vision tensor '{}'", pos_name));
    }
    if (pos_info->shape.size() != 3U || pos_info->shape[0] != 2ULL || pos_info->shape[1] == 0ULL ||
        pos_info->shape[1] > std::numeric_limits<uint32_t>::max() ||
        pos_info->shape[2] != vcfg.hidden_size) {
        return Result<bool>::failure(std::format("vision tensor '{}' must have shape [2, P, {}]",
                                                 pos_name, vcfg.hidden_size));
    }
    if (vcfg.position_embedding_size == 0U) {
        vcfg.position_embedding_size = static_cast<uint32_t>(pos_info->shape[1]);
    } else if (pos_info->shape[1] != vcfg.position_embedding_size) {
        return Result<bool>::failure(std::format("vision tensor '{}' dim 1 ({}) does not match "
                                                 "vision_config.position_embedding_size ({})",
                                                 pos_name, pos_info->shape[1],
                                                 vcfg.position_embedding_size));
    }
    const std::array<uint64_t, 3> pos_shape{2ULL, vcfg.position_embedding_size, vcfg.hidden_size};
    if (auto r = append_vision_bf16_tensor(ckpt, pos_name, pos_name, pos_shape, vis); !r.ok()) {
        return r;
    }

    if (vcfg.standardize) {
        const std::array<uint64_t, 1> hidden_shape{vcfg.hidden_size};
        if (auto r = append_vision_bf16_tensor(ckpt, "model.vision_tower.std_bias",
                                               "model.vision_tower.std_bias", hidden_shape, vis);
            !r.ok()) {
            return r;
        }
        if (auto r = append_vision_bf16_tensor(ckpt, "model.vision_tower.std_scale",
                                               "model.vision_tower.std_scale", hidden_shape, vis);
            !r.ok()) {
            return r;
        }
    }

    const std::array<uint64_t, 2> embed_proj_shape{vcfg.vision_out_dim, vcfg.hidden_size};
    return append_vision_bf16_tensor(ckpt, "model.embed_vision.embedding_projection.weight",
                                     "model.embed_vision.embedding_projection.weight",
                                     embed_proj_shape, vis);
}

Result<bool> plan_gemma4_vision_layer_attn(const SafetensorsCheckpoint& ckpt,
                                           const Gemma4VisionConfig& vcfg, const std::string& p,
                                           int32_t layer_i32, VisionPlan& vis) {
    uint64_t q_dim = 0ULL;
    uint64_t kv_dim = 0ULL;
    if (!checked_mul_u64(vcfg.num_heads, vcfg.head_dim, q_dim) ||
        !checked_mul_u64(vcfg.num_kv_heads, vcfg.head_dim, kv_dim)) {
        return Result<bool>::failure("vision layer dimension overflow");
    }

    const std::array<uint64_t, 1> hidden_shape{vcfg.hidden_size};
    const std::array<uint64_t, 1> head_shape{vcfg.head_dim};

    if (auto r =
            append_vision_bf16_tensor(ckpt, p + "input_layernorm.weight",
                                      p + "input_layernorm.weight", hidden_shape, vis, layer_i32);
        !r.ok()) {
        return r;
    }

    const std::array<VisionFusedSliceSpec, 3> qkv_slices{
        VisionFusedSliceSpec{
            .label = "q_proj",
            .src_name = p + "self_attn.q_proj.linear.weight",
            .expected_rows = q_dim,
        },
        VisionFusedSliceSpec{
            .label = "k_proj",
            .src_name = p + "self_attn.k_proj.linear.weight",
            .expected_rows = kv_dim,
        },
        VisionFusedSliceSpec{
            .label = "v_proj",
            .src_name = p + "self_attn.v_proj.linear.weight",
            .expected_rows = kv_dim,
        },
    };
    if (auto r = append_vision_fused_bf16_tensor(ckpt, p + "self_attn.qkv_proj.weight", qkv_slices,
                                                 vcfg.hidden_size, vis, layer_i32);
        !r.ok()) {
        return r;
    }

    if (auto r =
            append_vision_bf16_tensor(ckpt, p + "self_attn.q_norm.weight",
                                      p + "self_attn.q_norm.weight", head_shape, vis, layer_i32);
        !r.ok()) {
        return r;
    }
    if (auto r =
            append_vision_bf16_tensor(ckpt, p + "self_attn.k_norm.weight",
                                      p + "self_attn.k_norm.weight", head_shape, vis, layer_i32);
        !r.ok()) {
        return r;
    }

    const std::array<uint64_t, 2> o_shape{vcfg.hidden_size, q_dim};
    if (auto r = append_vision_bf16_tensor(ckpt, p + "self_attn.o_proj.weight",
                                           p + "self_attn.o_proj.linear.weight", o_shape, vis,
                                           layer_i32);
        !r.ok()) {
        return r;
    }
    return append_vision_bf16_tensor(ckpt, p + "post_attention_layernorm.weight",
                                     p + "post_attention_layernorm.weight", hidden_shape, vis,
                                     layer_i32);
}

Result<bool> plan_gemma4_vision_layer_mlp(const SafetensorsCheckpoint& ckpt,
                                          const Gemma4VisionConfig& vcfg, const std::string& p,
                                          int32_t layer_i32, VisionPlan& vis) {
    const std::array<uint64_t, 1> hidden_shape{vcfg.hidden_size};
    if (auto r = append_vision_bf16_tensor(ckpt, p + "pre_feedforward_layernorm.weight",
                                           p + "pre_feedforward_layernorm.weight", hidden_shape,
                                           vis, layer_i32);
        !r.ok()) {
        return r;
    }

    const std::array<VisionFusedSliceSpec, 2> gu_slices{
        VisionFusedSliceSpec{
            .label = "gate_proj",
            .src_name = p + "mlp.gate_proj.linear.weight",
            .expected_rows = vcfg.intermediate_size,
        },
        VisionFusedSliceSpec{
            .label = "up_proj",
            .src_name = p + "mlp.up_proj.linear.weight",
            .expected_rows = vcfg.intermediate_size,
        },
    };
    if (auto r = append_vision_fused_bf16_tensor(ckpt, p + "mlp.gate_up_proj.weight", gu_slices,
                                                 vcfg.hidden_size, vis, layer_i32);
        !r.ok()) {
        return r;
    }

    const std::array<uint64_t, 2> down_shape{vcfg.hidden_size, vcfg.intermediate_size};
    if (auto r = append_vision_bf16_tensor(ckpt, p + "mlp.down_proj.weight",
                                           p + "mlp.down_proj.linear.weight", down_shape, vis,
                                           layer_i32);
        !r.ok()) {
        return r;
    }
    return append_vision_bf16_tensor(ckpt, p + "post_feedforward_layernorm.weight",
                                     p + "post_feedforward_layernorm.weight", hidden_shape, vis,
                                     layer_i32);
}

// Plans all 10 per-layer vision encoder tensors (attention + MLP) in packed slab order.
Result<bool> plan_gemma4_vision_layer(const SafetensorsCheckpoint& ckpt,
                                      const Gemma4VisionConfig& vcfg, uint32_t layer_idx,
                                      VisionPlan& vis) {
    const auto layer_i32 = static_cast<int32_t>(layer_idx);
    const std::string p = std::format("model.vision_tower.encoder.layers.{}.", layer_idx);
    if (auto r = plan_gemma4_vision_layer_attn(ckpt, vcfg, p, layer_i32, vis); !r.ok()) {
        return r;
    }
    return plan_gemma4_vision_layer_mlp(ckpt, vcfg, p, layer_i32, vis);
}

Result<std::optional<VisionPlan>> plan_optional_gemma4_vision(const SafetensorsCheckpoint& ckpt,
                                                              const Gemma4MoeConfig& text_cfg,
                                                              const nlohmann::json& hf_config) {
    const auto vis_it = hf_config.find("vision_config");
    if (vis_it == hf_config.end() || vis_it->is_null()) {
        return Result<std::optional<VisionPlan>>::success(std::nullopt);
    }
    if (!vis_it->is_object()) {
        return Result<std::optional<VisionPlan>>::failure(
            "config.json vision_config must be a JSON object");
    }
    if (!checkpoint_has_vision_tower(ckpt)) {
        return Result<std::optional<VisionPlan>>::success(std::nullopt);
    }

    auto vcfg_res = parse_gemma4_vision_config(hf_config, *vis_it, text_cfg.hidden_size);
    if (!vcfg_res.ok()) {
        return Result<std::optional<VisionPlan>>::failure(std::move(vcfg_res.error));
    }
    Gemma4VisionConfig vcfg = *vcfg_res.value;

    VisionPlan vis;
    const size_t non_layer_count = vcfg.standardize ? 5U : 3U;
    constexpr size_t kPerLayerCount = 10U;
    vis.tensors.reserve(non_layer_count + (static_cast<size_t>(vcfg.num_layers) * kPerLayerCount));

    if (auto r = plan_gemma4_vision_non_layer(ckpt, vcfg, vis); !r.ok()) {
        return Result<std::optional<VisionPlan>>::failure(std::move(r.error));
    }
    uint64_t non_layer_bytes = 0ULL;
    if (!checked_round_up_u64(vis.section_size, kWarpPlaneAlign, non_layer_bytes)) {
        return Result<std::optional<VisionPlan>>::failure(
            "vision section non_layer_bytes overflow");
    }
    vis.section_size = non_layer_bytes;

    std::vector<uint64_t> layer_offsets;
    std::vector<uint64_t> layer_sizes;
    layer_offsets.reserve(vcfg.num_layers);
    layer_sizes.reserve(vcfg.num_layers);
    uint64_t max_layer_bytes = 0ULL;

    for (uint32_t l = 0U; l < vcfg.num_layers; ++l) {
        const uint64_t layer_start = vis.section_size;
        if (auto r = plan_gemma4_vision_layer(ckpt, vcfg, l, vis); !r.ok()) {
            return Result<std::optional<VisionPlan>>::failure(std::move(r.error));
        }
        uint64_t layer_end = 0ULL;
        if (!checked_round_up_u64(vis.section_size, kWarpPlaneAlign, layer_end)) {
            return Result<std::optional<VisionPlan>>::failure("vision layer alignment overflow");
        }
        vis.section_size = layer_end;
        const uint64_t layer_size = layer_end - layer_start;
        layer_offsets.push_back(layer_start);
        layer_sizes.push_back(layer_size);
        max_layer_bytes = std::max(max_layer_bytes, layer_size);
    }

    vis.vision_meta = nlohmann::json{
        {"num_layers", vcfg.num_layers},
        {"hidden_size", vcfg.hidden_size},
        {"num_heads", vcfg.num_heads},
        {"num_kv_heads", vcfg.num_kv_heads},
        {"head_dim", vcfg.head_dim},
        {"intermediate_size", vcfg.intermediate_size},
        {"patch_size", vcfg.patch_size},
        {"pooling_kernel_size", vcfg.pooling_kernel_size},
        {"position_embedding_size", vcfg.position_embedding_size},
        {"max_soft_tokens", vcfg.max_soft_tokens},
        {"rope_theta", vcfg.rope_theta},
        {"rms_norm_eps", vcfg.rms_norm_eps},
        {"standardize", vcfg.standardize},
        {"use_clipped_linears", vcfg.use_clipped_linears},
        {"vision_out_dim", vcfg.vision_out_dim},
        {"boi_token_id", vcfg.boi_token_id},
        {"image_token_id", vcfg.image_token_id},
        {"eoi_token_id", vcfg.eoi_token_id},
        {"fused_projections", true},
        {"non_layer_bytes", non_layer_bytes},
        {"layer_offsets", std::move(layer_offsets)},
        {"layer_sizes", std::move(layer_sizes)},
        {"max_layer_bytes", max_layer_bytes},
    };
    return Result<std::optional<VisionPlan>>::success(std::move(vis));
}

} // namespace

Result<LayoutPlan> plan_gemma4_moe(const ConvertOptions& options, const SafetensorsCheckpoint& ckpt,
                                   CommonMetaInputs& meta_inputs) {
    auto cfg_res = parse_gemma4_moe_config(meta_inputs.hf_config);
    if (!cfg_res.ok()) {
        return Result<LayoutPlan>::failure(std::move(cfg_res.error));
    }
    const Gemma4MoeConfig& cfg = *cfg_res.value;

    auto moe_layout_res = compute_moe_blob_layout(MoeBlobLayoutSpec{
        .codec = WarpCodec::INT4_SYM_G32,
        .activation = MoeActivation::GeGlu,
        .router_policy = MoeRouterPolicy::PreNormScaledSoftmax,
        .num_layers = cfg.num_hidden_layers,
        .num_experts = cfg.num_experts,
        .top_k = cfg.top_k_experts,
        .hidden_size = cfg.hidden_size,
        .intermediate_size = cfg.moe_intermediate_size,
        .norm_topk_prob = true,
    });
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
        {"chat", true},
        {"tools", true},
        {"thinking", true},
        {"structured_outputs", true},
        {"vision", false},
        {"audio", false},
        {"moe", true},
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

    if (auto r = append_gemma4_tail_norm_and_lm_head(options, ckpt, plan); !r.ok()) {
        return Result<LayoutPlan>::failure(std::move(r.error));
    }

    auto vis_res = plan_optional_gemma4_vision(ckpt, cfg, meta_inputs.hf_config);
    if (!vis_res.ok()) {
        return Result<LayoutPlan>::failure(std::move(vis_res.error));
    }
    if (vis_res.value->has_value()) {
        meta_inputs.capabilities["vision"] = true;
        plan.vision_plan = std::move(**vis_res.value);
    }

    plan.moe_plan = std::move(moe_plan);
    return Result<LayoutPlan>::success(std::move(plan));
}

} // namespace warp::detail
