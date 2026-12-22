#include "warp_convert_internal.hpp"

#include "format_internal.hpp"
#include "json_parse.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <nlohmann/json.hpp>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace warp::detail {

namespace {

constexpr std::string_view kDefaultQwen35DeciderModelId = "pplx-decider:4b";
constexpr std::string_view kDefaultQwen35TextModelId = "qwen3_5";
constexpr std::string_view kDefaultQwen35Repo = "perplexity-ai/pplx-decider-flash-v1.3";

struct Qwen35Config {
    uint64_t num_hidden_layers = 0;
    bool tie_word_embeddings = false;
    std::vector<std::string> layer_types;
};

bool parse_positive_finite_double(const nlohmann::json& j, double& out) {
    if (j.is_boolean() || !j.is_number()) {
        return false;
    }
    const double v = j.get<double>();
    if (!std::isfinite(v) || v <= 0.0) {
        return false;
    }
    out = v;
    return true;
}

std::string extract_protocol_template(const nlohmann::json& obj) {
    if (!obj.is_object()) {
        return {};
    }
    if (const auto jp_it = obj.find("joint_protocol"); jp_it != obj.end() && jp_it->is_object()) {
        if (const std::string_view tpl = find_json_string(*jp_it, "template"); !tpl.empty()) {
            return std::string(tpl);
        }
    }
    if (const std::string_view tpl = find_json_string(obj, "template"); !tpl.empty()) {
        return std::string(tpl);
    }
    return {};
}

Result<Qwen35Config> parse_qwen3_5_config(const nlohmann::json& config) {
    auto text_cfg_res = resolve_text_config(config);
    if (!text_cfg_res.ok()) {
        return Result<Qwen35Config>::failure(std::move(text_cfg_res.error));
    }
    const nlohmann::json& text_cfg = **text_cfg_res.value;

    Qwen35Config out;
    if (const auto nlayers_it = text_cfg.find("num_hidden_layers");
        nlayers_it == text_cfg.end() || !parse_u64(*nlayers_it, out.num_hidden_layers) ||
        out.num_hidden_layers == 0ULL || out.num_hidden_layers > kMaxHiddenLayers) {
        return Result<Qwen35Config>::failure(
            "config.json missing valid positive integer num_hidden_layers");
    }

    auto lt_res = parse_layer_types(text_cfg, out.num_hidden_layers);
    if (!lt_res.ok()) {
        return Result<Qwen35Config>::failure(std::move(lt_res.error));
    }
    out.layer_types = std::move(*lt_res.value);

    if (out.layer_types.empty()) {
        uint64_t interval = 0;
        if (const auto iv_it = text_cfg.find("full_attention_interval");
            iv_it == text_cfg.end() || !parse_u64(*iv_it, interval) || interval == 0ULL) {
            return Result<Qwen35Config>::failure(
                "qwen3_5 config.json missing layer_types and valid full_attention_interval");
        }
        out.layer_types.reserve(static_cast<size_t>(out.num_hidden_layers));
        for (uint64_t i = 0; i < out.num_hidden_layers; ++i) {
            out.layer_types.emplace_back(((i + 1ULL) % interval == 0ULL) ? "full_attention"
                                                                         : "linear_attention");
        }
    }

    for (uint64_t i = 0; i < out.layer_types.size(); ++i) {
        if (out.layer_types[i] != "linear_attention" && out.layer_types[i] != "full_attention") {
            return Result<Qwen35Config>::failure(std::format(
                "unsupported qwen3_5 layer_types[{}] '{}' (expected 'linear_attention' or "
                "'full_attention')",
                i, out.layer_types[i]));
        }
    }

    auto tie_res = parse_optional_json_bool(text_cfg, "tie_word_embeddings");
    if (!tie_res.ok()) {
        return Result<Qwen35Config>::failure(std::move(tie_res.error));
    }
    if (!tie_res.value->has_value()) {
        tie_res = parse_optional_json_bool(config, "tie_word_embeddings");
        if (!tie_res.ok()) {
            return Result<Qwen35Config>::failure(std::move(tie_res.error));
        }
    }
    out.tie_word_embeddings = tie_res.value->value_or(false);
    return Result<Qwen35Config>::success(std::move(out));
}

Result<std::string_view> detect_qwen3_5_src_prefix(const SafetensorsCheckpoint& ckpt) {
    if (ckpt.contains("model.language_model.embed_tokens.weight")) {
        return Result<std::string_view>::success("model.language_model.");
    }
    if (ckpt.contains("language_model.embed_tokens.weight")) {
        return Result<std::string_view>::success("language_model.");
    }
    return Result<std::string_view>::failure(
        "missing required tensor 'language_model.embed_tokens.weight' (or "
        "'model.language_model.embed_tokens.weight')");
}

struct ReadoutManifest {
    double temperature = 0.0;
    std::string protocol;
    nlohmann::json release_manifest{nullptr};
};

void extract_readout_fields(const nlohmann::json& obj, ReadoutManifest& out) {
    if (const auto t_it = obj.find("temperature"); out.temperature <= 0.0 && t_it != obj.end()) {
        (void)parse_positive_finite_double(*t_it, out.temperature);
    }
    if (out.protocol.empty()) {
        out.protocol = extract_protocol_template(obj);
    }
}

Result<ReadoutManifest> parse_fallback_readout_configs(const std::filesystem::path& input_dir) {
    auto dec_res = read_optional_json_file(input_dir / "decision_config.json");
    if (!dec_res.ok()) {
        return Result<ReadoutManifest>::failure(std::move(dec_res.error));
    }
    auto jnt_res = read_optional_json_file(input_dir / "joint_config.json");
    if (!jnt_res.ok()) {
        return Result<ReadoutManifest>::failure(std::move(jnt_res.error));
    }

    ReadoutManifest out;
    nlohmann::json combined = nlohmann::json::object();
    if (dec_res.value->is_object()) {
        extract_readout_fields(*dec_res.value, out);
        combined["decision_config"] = std::move(*dec_res.value);
    }
    if (jnt_res.value->is_object()) {
        extract_readout_fields(*jnt_res.value, out);
        combined["joint_config"] = std::move(*jnt_res.value);
    }
    if (!combined.empty()) {
        out.release_manifest = std::move(combined);
    }
    return Result<ReadoutManifest>::success(std::move(out));
}

Result<ReadoutManifest> parse_readout_manifest(const std::filesystem::path& input_dir) {
    const std::filesystem::path manifest_path = input_dir / "release-manifest.json";
    std::error_code ec;
    const bool has_manifest = std::filesystem::exists(manifest_path, ec);
    if (ec) {
        return Result<ReadoutManifest>::failure(
            std::format("failed to inspect '{}': {}", manifest_path.string(), ec.message()));
    }
    if (!has_manifest) {
        return parse_fallback_readout_configs(input_dir);
    }

    auto man_res = read_json_file(manifest_path);
    if (!man_res.ok()) {
        return Result<ReadoutManifest>::failure(std::move(man_res.error));
    }
    if (!man_res.value->is_object()) {
        return Result<ReadoutManifest>::failure("release-manifest.json must be a JSON object");
    }

    ReadoutManifest out;
    extract_readout_fields(*man_res.value, out);
    out.release_manifest = std::move(*man_res.value);
    return Result<ReadoutManifest>::success(std::move(out));
}

Result<TensorInfo> load_and_validate_readout_tensor(const std::filesystem::path& readout_path,
                                                    uint64_t expected_hidden_size) {
    auto st_res = SafetensorsFile::open(readout_path);
    if (!st_res.ok()) {
        return Result<TensorInfo>::failure(std::move(st_res.error));
    }
    const SafetensorsFile& st = *st_res.value;
    const TensorInfo* info = st.find("weight");
    if (info == nullptr) {
        info = st.find("readout.weight");
    }
    if (info == nullptr) {
        return Result<TensorInfo>::failure(
            "readout.safetensors missing required 'weight' (or 'readout.weight') tensor");
    }
    if (info->dtype != DType::BF16) {
        return Result<TensorInfo>::failure(std::format(
            "readout tensor '{}' must be BF16 (got '{}')", info->name, dtype_name(info->dtype)));
    }
    if (info->shape.size() != 2U || info->shape[0] == 0ULL || info->shape[1] == 0ULL) {
        return Result<TensorInfo>::failure(
            std::format("readout tensor '{}' must be a non-empty 2D matrix", info->name));
    }
    if (info->shape[1] != expected_hidden_size) {
        return Result<TensorInfo>::failure(std::format(
            "readout tensor '{}' hidden dim ({}) does not match embed_tokens hidden dim ({})",
            info->name, info->shape[1], expected_hidden_size));
    }
    return Result<TensorInfo>::success(*info);
}

// Plans the optional BF16 readout head section when readout.safetensors exists inside input_dir.
Result<std::optional<ReadoutPlan>> plan_qwen3_5_readout(const std::filesystem::path& input_dir,
                                                        uint64_t expected_hidden_size) {
    auto resolved_res = resolve_checkpoint_file(input_dir, "readout.safetensors");
    if (!resolved_res.ok()) {
        return Result<std::optional<ReadoutPlan>>::failure(std::move(resolved_res.error));
    }
    const std::filesystem::path& readout_path = *resolved_res.value;
    std::error_code ec;
    const bool has_readout = std::filesystem::exists(readout_path, ec);
    if (ec) {
        return Result<std::optional<ReadoutPlan>>::failure(
            std::format("failed to inspect '{}': {}", readout_path.string(), ec.message()));
    }
    if (!has_readout) {
        return Result<std::optional<ReadoutPlan>>::success(std::nullopt);
    }

    auto info_res = load_and_validate_readout_tensor(readout_path, expected_hidden_size);
    if (!info_res.ok()) {
        return Result<std::optional<ReadoutPlan>>::failure(std::move(info_res.error));
    }
    const TensorInfo& info = *info_res.value;

    auto manifest_res = parse_readout_manifest(input_dir);
    if (!manifest_res.ok()) {
        return Result<std::optional<ReadoutPlan>>::failure(std::move(manifest_res.error));
    }
    ReadoutManifest& manifest = *manifest_res.value;
    if (!std::isfinite(manifest.temperature) || manifest.temperature <= 0.0) {
        return Result<std::optional<ReadoutPlan>>::failure(
            "readout.safetensors requires finite positive temperature in release-manifest.json "
            "(or fallback decision_config.json)");
    }
    if (manifest.protocol.empty()) {
        return Result<std::optional<ReadoutPlan>>::failure(
            "readout.safetensors requires joint_protocol.template in release-manifest.json "
            "(or fallback joint_config.json)");
    }

    ReadoutPlan readout;
    readout.tensor.desc.name = "readout.weight";
    readout.tensor.desc.section = "readout";
    readout.tensor.desc.codec = WarpCodec::BF16;
    readout.tensor.desc.shape = info.shape;
    readout.tensor.desc.data_offset = 0ULL;
    readout.tensor.desc.data_size = info.nbytes;
    readout.tensor.src_names.push_back(info.name);
    readout.tensor.layer_index = -1;
    readout.source_path = readout_path;
    readout.source_tensor_name = info.name;
    readout.temperature = manifest.temperature;
    readout.protocol = std::move(manifest.protocol);
    readout.release_manifest = std::move(manifest.release_manifest);
    return Result<std::optional<ReadoutPlan>>::success(std::move(readout));
}

Result<bool> plan_qwen3_5_mlp(const SafetensorsCheckpoint& ckpt, const ConvertOptions& options,
                              const std::string& dst_prefix, const std::string& src_prefix,
                              int32_t layer_i32, LayoutPlan& plan) {
    if (options.fuse_gate_up) {
        if (auto r = append_dense_nvfp4(
                ckpt, dst_prefix + "mlp.gate_up_proj.weight",
                {
                    {.label = "gate_proj", .src_name = src_prefix + "mlp.gate_proj.weight"},
                    {.label = "up_proj", .src_name = src_prefix + "mlp.up_proj.weight"},
                },
                plan, layer_i32);
            !r.ok()) {
            return r;
        }
    } else {
        if (auto r = append_dense_nvfp4(
                ckpt, dst_prefix + "mlp.gate_proj.weight",
                {{.label = "gate_proj", .src_name = src_prefix + "mlp.gate_proj.weight"}}, plan,
                layer_i32);
            !r.ok()) {
            return r;
        }
        if (auto r = append_dense_nvfp4(
                ckpt, dst_prefix + "mlp.up_proj.weight",
                {{.label = "up_proj", .src_name = src_prefix + "mlp.up_proj.weight"}}, plan,
                layer_i32);
            !r.ok()) {
            return r;
        }
    }
    return append_dense_nvfp4(
        ckpt, dst_prefix + "mlp.down_proj.weight",
        {{.label = "down_proj", .src_name = src_prefix + "mlp.down_proj.weight"}}, plan, layer_i32);
}

struct Fp8ProjSpec {
    std::string_view rel_name;
    std::string_view label;
};

struct Qwen35AttnLayout {
    std::span<const Fp8ProjSpec> pre_projs;
    std::span<const std::string_view> mid_passthroughs;
    Fp8ProjSpec out_proj;
};

Result<bool> append_single_fp8(const SafetensorsCheckpoint& ckpt, std::string_view dst_prefix,
                               std::string_view src_prefix, const Fp8ProjSpec& spec,
                               int32_t layer_i32, LayoutPlan& plan) {
    const SliceSpec slice{
        .label = std::string(spec.label),
        .src_name = std::format("{}{}", src_prefix, spec.rel_name),
    };
    return append_dense_fp8(ckpt, std::format("{}{}", dst_prefix, spec.rel_name), {slice}, plan,
                            layer_i32);
}

Result<bool> plan_qwen3_5_layer(const SafetensorsCheckpoint& ckpt, const ConvertOptions& options,
                                const Qwen35AttnLayout& attn, const std::string& dst_prefix,
                                const std::string& src_prefix, int32_t layer_i32,
                                LayoutPlan& plan) {
    if (auto r = append_dense_passthrough(ckpt, dst_prefix + "input_layernorm.weight",
                                          src_prefix + "input_layernorm.weight", plan, layer_i32);
        !r.ok()) {
        return r;
    }
    for (const Fp8ProjSpec& spec : attn.pre_projs) {
        if (auto r = append_single_fp8(ckpt, dst_prefix, src_prefix, spec, layer_i32, plan);
            !r.ok()) {
            return r;
        }
    }
    if (auto r = append_dense_passthroughs(ckpt, dst_prefix, src_prefix, attn.mid_passthroughs,
                                           plan, layer_i32);
        !r.ok()) {
        return r;
    }
    if (auto r = append_single_fp8(ckpt, dst_prefix, src_prefix, attn.out_proj, layer_i32, plan);
        !r.ok()) {
        return r;
    }
    if (auto r = append_dense_passthrough(ckpt, dst_prefix + "post_attention_layernorm.weight",
                                          src_prefix + "post_attention_layernorm.weight", plan,
                                          layer_i32);
        !r.ok()) {
        return r;
    }
    return plan_qwen3_5_mlp(ckpt, options, dst_prefix, src_prefix, layer_i32, plan);
}

constexpr auto kGdnPreProjs = std::to_array<Fp8ProjSpec>({
    {.rel_name = "linear_attn.in_proj_qkv.weight", .label = "in_proj_qkv"},
    {.rel_name = "linear_attn.in_proj_z.weight", .label = "in_proj_z"},
});

constexpr std::array<std::string_view, 6> kGdnPassthroughs{
    "linear_attn.in_proj_a.weight", "linear_attn.in_proj_b.weight",
    "linear_attn.conv1d.weight",    "linear_attn.A_log",
    "linear_attn.dt_bias",          "linear_attn.norm.weight",
};

constexpr Qwen35AttnLayout kLinearAttnLayout{
    .pre_projs = kGdnPreProjs,
    .mid_passthroughs = kGdnPassthroughs,
    .out_proj = {.rel_name = "linear_attn.out_proj.weight", .label = "out_proj"},
};

constexpr auto kFullAttnPreProjs = std::to_array<Fp8ProjSpec>({
    {.rel_name = "self_attn.q_proj.weight", .label = "q_proj"},
    {.rel_name = "self_attn.k_proj.weight", .label = "k_proj"},
    {.rel_name = "self_attn.v_proj.weight", .label = "v_proj"},
});

constexpr std::array<std::string_view, 2> kFullAttnQkNorms{
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
};

constexpr Qwen35AttnLayout kFullAttnLayout{
    .pre_projs = kFullAttnPreProjs,
    .mid_passthroughs = kFullAttnQkNorms,
    .out_proj = {.rel_name = "self_attn.o_proj.weight", .label = "o_proj"},
};

} // namespace

Result<LayoutPlan> plan_qwen3_5(const ConvertOptions& options, const SafetensorsCheckpoint& ckpt,
                                CommonMetaInputs& meta_inputs) {
    auto cfg_res = parse_qwen3_5_config(meta_inputs.hf_config);
    if (!cfg_res.ok()) {
        return Result<LayoutPlan>::failure(std::move(cfg_res.error));
    }
    const Qwen35Config& cfg = *cfg_res.value;

    auto prefix_res = detect_qwen3_5_src_prefix(ckpt);
    if (!prefix_res.ok()) {
        return Result<LayoutPlan>::failure(std::move(prefix_res.error));
    }
    const std::string_view src_root = *prefix_res.value;

    LayoutPlan plan;
    auto embed_res = plan_passthrough_tensor(ckpt, "model.language_model.embed_tokens.weight",
                                             std::format("{}embed_tokens.weight", src_root),
                                             "embeddings", plan.embeddings_size);
    if (!embed_res.ok()) {
        return Result<LayoutPlan>::failure(std::move(embed_res.error));
    }
    if (embed_res.value->desc.shape.size() != 2U) {
        return Result<LayoutPlan>::failure("embed_tokens.weight must be a 2D tensor");
    }
    const uint64_t hidden_size = embed_res.value->desc.shape[1];
    plan.embed_plan = std::move(*embed_res.value);

    auto readout_res = plan_qwen3_5_readout(options.input_dir, hidden_size);
    if (!readout_res.ok()) {
        return Result<LayoutPlan>::failure(std::move(readout_res.error));
    }
    if (readout_res.value->has_value()) {
        plan.readout_size = (*readout_res.value)->tensor.desc.data_size;
        plan.readout_plan = std::move(**readout_res.value);
    }

    const bool has_readout = plan.readout_plan.has_value();
    meta_inputs.default_model_id =
        std::string(has_readout ? kDefaultQwen35DeciderModelId : kDefaultQwen35TextModelId);
    meta_inputs.default_upstream_repo = std::string(kDefaultQwen35Repo);
    meta_inputs.embed_placement = "pinned_ram";
    meta_inputs.capabilities = nlohmann::json{
        {"chat", !has_readout},
        {"tools", !has_readout},
        {"thinking", !has_readout},
        {"structured_outputs", !has_readout},
        {"vision", false},
        {"audio", false},
        {"classify", has_readout},
        {"readout_fast_path", has_readout},
        {"tie_word_embeddings", has_readout ? false : cfg.tie_word_embeddings},
    };

    plan.dense_plan.reserve(static_cast<size_t>((cfg.num_hidden_layers * 14ULL) + 1ULL));

    for (uint64_t i = 0; i < cfg.num_hidden_layers; ++i) {
        const auto layer_i32 = static_cast<int32_t>(i);
        const std::string dst_prefix = std::format("model.language_model.layers.{}.", i);
        const std::string src_prefix = std::format("{}layers.{}.", src_root, i);
        const Qwen35AttnLayout& attn =
            (cfg.layer_types[i] == "linear_attention") ? kLinearAttnLayout : kFullAttnLayout;
        if (auto r =
                plan_qwen3_5_layer(ckpt, options, attn, dst_prefix, src_prefix, layer_i32, plan);
            !r.ok()) {
            return Result<LayoutPlan>::failure(std::move(r.error));
        }
    }

    if (auto r = append_dense_passthrough(ckpt, "model.language_model.norm.weight",
                                          std::format("{}norm.weight", src_root), plan);
        !r.ok()) {
        return Result<LayoutPlan>::failure(std::move(r.error));
    }

    return Result<LayoutPlan>::success(std::move(plan));
}

} // namespace warp::detail
