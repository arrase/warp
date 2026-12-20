#include "warp_convert_internal.hpp"

#include "format_internal.hpp"
#include "json_parse.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <format>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace warp::detail {

namespace {

constexpr uint64_t kMaxHiddenLayers = 4096ULL;
constexpr std::string_view kDefaultGemma4Repo = "google/gemma-4-12B-it-qat-q4_0-unquantized";
constexpr std::string_view kDefaultRevision = "local";

std::optional<WarpCodec> float_dtype_to_codec(DType dtype) noexcept {
    using enum DType;
    switch (dtype) {
    case BF16:
        return WarpCodec::BF16;
    case F16:
        return WarpCodec::F16;
    case F32:
        return WarpCodec::F32;
    default:
        return std::nullopt;
    }
}

Result<const nlohmann::json*> resolve_text_config(const nlohmann::json& config) {
    if (!config.is_object()) {
        return Result<const nlohmann::json*>::failure("config.json root must be a JSON object");
    }
    if (const auto tc_it = config.find("text_config"); tc_it != config.end()) {
        if (tc_it->is_object()) {
            return Result<const nlohmann::json*>::success(std::to_address(tc_it));
        }
        if (!tc_it->is_null()) {
            return Result<const nlohmann::json*>::failure(
                "config.json text_config must be a JSON object");
        }
    }
    return Result<const nlohmann::json*>::success(&config);
}

std::string_view find_json_string(const nlohmann::json& obj, std::string_view key) {
    if (const auto it = obj.find(key); it != obj.end() && it->is_string()) {
        return it->get_ref<const std::string&>();
    }
    return {};
}

Result<std::optional<bool>> parse_optional_json_bool(const nlohmann::json& obj,
                                                     std::string_view key) {
    if (const auto it = obj.find(key); it != obj.end() && !it->is_null()) {
        if (!it->is_boolean()) {
            return Result<std::optional<bool>>::failure(std::format("{} must be a boolean", key));
        }
        return Result<std::optional<bool>>::success(it->get<bool>());
    }
    return Result<std::optional<bool>>::success(std::nullopt);
}

Result<std::vector<std::string>> parse_layer_types(const nlohmann::json& text_cfg,
                                                   uint64_t num_hidden_layers) {
    const auto lt_it = text_cfg.find("layer_types");
    if (lt_it == text_cfg.end() || lt_it->is_null()) {
        return Result<std::vector<std::string>>::success({});
    }
    if (!lt_it->is_array() || lt_it->size() != num_hidden_layers) {
        return Result<std::vector<std::string>>::failure(
            "layer_types must be an array of length num_hidden_layers");
    }
    std::vector<std::string> layer_types;
    layer_types.reserve(lt_it->size());
    for (const nlohmann::json& item : *lt_it) {
        if (!item.is_string()) {
            return Result<std::vector<std::string>>::failure("layer_types entries must be strings");
        }
        layer_types.push_back(item.get<std::string>());
    }
    return Result<std::vector<std::string>>::success(std::move(layer_types));
}

Result<WarpArchId> arch_id_from_hf_config(const nlohmann::json& config,
                                          const nlohmann::json& text_cfg) {
    const std::string_view root_type = find_json_string(config, "model_type");
    const std::string_view text_type = find_json_string(text_cfg, "model_type");
    const std::string_view model_type = !root_type.empty() ? root_type : text_type;
    if (model_type == "gemma4_unified" || model_type == "gemma4_unified_text") {
        return Result<WarpArchId>::success(WarpArchId::GEMMA4_UNIFIED);
    }
    if (model_type.empty()) {
        return Result<WarpArchId>::failure(
            "config.json missing model_type (expected 'gemma4_unified' or 'gemma4_unified_text')");
    }
    return Result<WarpArchId>::failure(std::format("unsupported model_type '{}' (expected "
                                                   "'gemma4_unified' or 'gemma4_unified_text')",
                                                   model_type));
}

Result<Gemma4Config> parse_gemma4_config(const nlohmann::json& config) {
    auto text_cfg_res = resolve_text_config(config);
    if (!text_cfg_res.ok()) {
        return Result<Gemma4Config>::failure(std::move(text_cfg_res.error));
    }
    const nlohmann::json& text_cfg = **text_cfg_res.value;

    auto arch_res = arch_id_from_hf_config(config, text_cfg);
    if (!arch_res.ok()) {
        return Result<Gemma4Config>::failure(std::move(arch_res.error));
    }

    Gemma4Config out;
    out.arch_id = *arch_res.value;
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

Result<PlannedTensor> plan_passthrough_tensor(const SafetensorsCheckpoint& ckpt,
                                              std::string_view name, std::string_view section,
                                              uint64_t& cursor) {
    const TensorInfo* info = ckpt.find(name);
    if (info == nullptr) {
        return Result<PlannedTensor>::failure(std::format("missing required tensor '{}'", name));
    }
    const auto codec = float_dtype_to_codec(info->dtype);
    if (!codec.has_value()) {
        return Result<PlannedTensor>::failure(
            std::format("tensor '{}' has unsupported dtype '{}' (expected BF16/F16/F32)", name,
                        dtype_name(info->dtype)));
    }
    if (info->nbytes == 0ULL) {
        return Result<PlannedTensor>::failure(std::format("tensor '{}' is empty", name));
    }

    std::vector<uint64_t> shape = info->shape;
    if (shape.empty()) {
        shape.push_back(1ULL);
    } else {
        for (uint64_t dim : shape) {
            if (dim == 0ULL) {
                return Result<PlannedTensor>::failure(
                    std::format("tensor '{}' has zero dimension in shape", name));
            }
        }
    }

    uint64_t offset = 0;
    uint64_t next_cursor = 0;
    if (!checked_round_up_u64(cursor, kWarpPlaneAlign, offset) ||
        !checked_add_u64(offset, info->nbytes, next_cursor)) {
        return Result<PlannedTensor>::failure(
            std::format("section size overflow planning tensor '{}'", name));
    }
    cursor = next_cursor;

    PlannedTensor planned;
    planned.desc.name = name;
    planned.desc.section = section;
    planned.desc.codec = *codec;
    planned.desc.shape = std::move(shape);
    planned.desc.data_offset = offset;
    planned.desc.data_size = info->nbytes;
    planned.src_names.emplace_back(name);
    return Result<PlannedTensor>::success(std::move(planned));
}

Result<PlannedTensor> plan_int4_tensor(const SafetensorsCheckpoint& ckpt, const std::string& name,
                                       const std::vector<SliceSpec>& slices, uint64_t& cursor) {
    if (slices.empty()) {
        return Result<PlannedTensor>::failure("internal error: empty slice list for '" + name +
                                              "'");
    }

    uint64_t total_n = 0;
    uint64_t shared_k = 0;
    std::vector<WarpFusedSlice> fused_slices;
    std::vector<std::string> src_names;
    src_names.reserve(slices.size());
    if (slices.size() > 1U) {
        fused_slices.reserve(slices.size());
    }

    for (size_t i = 0; i < slices.size(); ++i) {
        const SliceSpec& slice = slices[i];
        const TensorInfo* info = ckpt.find(slice.src_name);
        if (info == nullptr) {
            return Result<PlannedTensor>::failure("missing required tensor '" + slice.src_name +
                                                  "'");
        }
        if (!float_dtype_to_codec(info->dtype).has_value()) {
            return Result<PlannedTensor>::failure(
                "linear tensor '" + slice.src_name + "' has unsupported dtype '" +
                std::string(dtype_name(info->dtype)) + "' (expected BF16/F16/F32)");
        }
        if (info->shape.size() != 2U || info->shape[0] == 0ULL || info->shape[1] == 0ULL) {
            return Result<PlannedTensor>::failure("linear tensor '" + slice.src_name +
                                                  "' must be a non-empty 2D matrix");
        }
        if (i == 0U) {
            shared_k = info->shape[1];
        } else if (info->shape[1] != shared_k) {
            return Result<PlannedTensor>::failure(
                std::format("fused tensor '{}' slice '{}' K dimension ({}) does not match ({})",
                            name, slice.src_name, info->shape[1], shared_k));
        }
        if (!checked_add_u64(total_n, info->shape[0], total_n)) {
            return Result<PlannedTensor>::failure("row count overflow for fused tensor '" + name +
                                                  "'");
        }
        src_names.push_back(slice.src_name);
        if (slices.size() > 1U) {
            fused_slices.push_back(WarpFusedSlice{.name = slice.label, .rows = info->shape[0]});
        }
    }

    if ((total_n % kWarpInt4ScaleTileN) != 0ULL || (shared_k % kWarpInt4GroupSize) != 0ULL) {
        return Result<PlannedTensor>::failure(std::format(
            "INT4_SYM_G32 tensor '{}' requires N % 64 == 0 and K % 32 == 0 (got [{}, {}])", name,
            total_n, shared_k));
    }

    uint64_t codes_size = 0;
    uint64_t scales_size = 0;
    if (!checked_mul_u64(total_n, shared_k / 2ULL, codes_size) ||
        !checked_mul_u64(total_n, (shared_k / kWarpInt4GroupSize) * sizeof(uint16_t),
                         scales_size)) {
        return Result<PlannedTensor>::failure("INT4_SYM_G32 size overflow for '" + name + "'");
    }

    uint64_t codes_offset = 0;
    uint64_t codes_end = 0;
    if (!checked_round_up_u64(cursor, kWarpPlaneAlign, codes_offset) ||
        !checked_add_u64(codes_offset, codes_size, codes_end)) {
        return Result<PlannedTensor>::failure("section overflow on codes for '" + name + "'");
    }
    uint64_t scales_offset = 0;
    uint64_t scales_end = 0;
    if (!checked_round_up_u64(codes_end, kWarpPlaneAlign, scales_offset) ||
        !checked_add_u64(scales_offset, scales_size, scales_end)) {
        return Result<PlannedTensor>::failure("section overflow on scales for '" + name + "'");
    }
    cursor = scales_end;

    PlannedTensor planned;
    planned.desc.name = name;
    planned.desc.section = "dense";
    planned.desc.codec = WarpCodec::INT4_SYM_G32;
    planned.desc.shape = {total_n, shared_k};
    planned.desc.data_offset = codes_offset;
    planned.desc.data_size = codes_size;
    planned.desc.fused_slices = std::move(fused_slices);
    planned.desc.scales_offset = scales_offset;
    planned.desc.scales_size = scales_size;
    planned.desc.scales_dtype = std::string(kWarpInt4ScalesDtype);
    planned.desc.scale_layout = std::string(kWarpInt4ScaleLayout);
    planned.desc.codes_layout = std::string(kWarpInt4CodesLayout);
    planned.desc.group_size = kWarpInt4GroupSize;
    planned.src_names = std::move(src_names);
    return Result<PlannedTensor>::success(std::move(planned));
}

Result<PlannedTensor> plan_mxfp8_tensor(const SafetensorsCheckpoint& ckpt, const std::string& name,
                                        std::string_view src_name, uint64_t& cursor) {
    const TensorInfo* info = ckpt.find(src_name);
    if (info == nullptr) {
        return Result<PlannedTensor>::failure(
            std::format("missing required tensor '{}' for MXFP8 '{}'", src_name, name));
    }
    if (info->dtype != DType::BF16) {
        return Result<PlannedTensor>::failure(
            std::format("MXFP8 tensor '{}' requires BF16 source '{}' (got '{}')", name, src_name,
                        dtype_name(info->dtype)));
    }
    if (info->shape.size() != 2U || info->shape[0] == 0ULL || info->shape[1] == 0ULL) {
        return Result<PlannedTensor>::failure(
            std::format("MXFP8 source tensor '{}' must be a non-empty 2D matrix", src_name));
    }
    const uint64_t rows = info->shape[0];
    const uint64_t cols = info->shape[1];
    if ((cols % kWarpMxfp8GroupSize) != 0ULL) {
        return Result<PlannedTensor>::failure(std::format(
            "MXFP8 tensor '{}' requires cols % 32 == 0 (got [{}, {}])", name, rows, cols));
    }

    uint64_t codes_size = 0;
    const uint64_t scales_size = warp_mxfp8_scale_bytes(rows, cols);
    if (!checked_mul_u64(rows, cols, codes_size) || scales_size == 0ULL) {
        return Result<PlannedTensor>::failure("MXFP8 size overflow for '" + name + "'");
    }

    uint64_t codes_offset = 0;
    uint64_t codes_end = 0;
    if (!checked_round_up_u64(cursor, kWarpPlaneAlign, codes_offset) ||
        !checked_add_u64(codes_offset, codes_size, codes_end)) {
        return Result<PlannedTensor>::failure("section overflow on codes for '" + name + "'");
    }
    uint64_t scales_offset = 0;
    uint64_t scales_end = 0;
    if (!checked_round_up_u64(codes_end, kWarpPlaneAlign, scales_offset) ||
        !checked_add_u64(scales_offset, scales_size, scales_end)) {
        return Result<PlannedTensor>::failure("section overflow on scales for '" + name + "'");
    }
    cursor = scales_end;

    PlannedTensor planned;
    planned.desc.name = name;
    planned.desc.section = "dense";
    planned.desc.codec = WarpCodec::MXFP8;
    planned.desc.shape = {rows, cols};
    planned.desc.data_offset = codes_offset;
    planned.desc.data_size = codes_size;
    planned.desc.scales_offset = scales_offset;
    planned.desc.scales_size = scales_size;
    planned.desc.scales_dtype = std::string(kWarpMxfp8ScalesDtype);
    planned.desc.scale_layout = std::string(kWarpMxfp8ScaleLayout);
    planned.desc.group_size = kWarpMxfp8GroupSize;
    planned.src_names.emplace_back(src_name);
    return Result<PlannedTensor>::success(std::move(planned));
}

Result<bool> append_dense_passthrough(const SafetensorsCheckpoint& ckpt, std::string_view name,
                                      LayoutPlan& plan) {
    auto pt = plan_passthrough_tensor(ckpt, name, "dense", plan.dense_size);
    if (!pt.ok()) {
        return Result<bool>::failure(std::move(pt.error));
    }
    plan.dense_plan.push_back(std::move(*pt.value));
    return Result<bool>::success(true);
}

Result<bool> append_dense_passthroughs(const SafetensorsCheckpoint& ckpt, std::string_view prefix,
                                       std::span<const std::string_view> suffixes,
                                       LayoutPlan& plan) {
    for (const std::string_view suffix : suffixes) {
        if (auto r = append_dense_passthrough(ckpt, std::format("{}{}", prefix, suffix), plan);
            !r.ok()) {
            return r;
        }
    }
    return Result<bool>::success(true);
}

Result<bool> append_dense_int4(const SafetensorsCheckpoint& ckpt, const std::string& name,
                               const std::vector<SliceSpec>& slices, LayoutPlan& plan) {
    auto pt = plan_int4_tensor(ckpt, name, slices, plan.dense_size);
    if (!pt.ok()) {
        return Result<bool>::failure(std::move(pt.error));
    }
    plan.dense_plan.push_back(std::move(*pt.value));
    ++plan.quantized_tensors;
    return Result<bool>::success(true);
}

Result<bool> plan_gemma4_layer_qkv(const SafetensorsCheckpoint& ckpt, const Gemma4Config& cfg,
                                   uint64_t layer_idx, const std::string& prefix,
                                   LayoutPlan& plan) {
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
                                 plan);
    }

    if (const bool is_full_attn =
            (layer_idx < cfg.layer_types.size() && cfg.layer_types[layer_idx] == "full_attention");
        cfg.attention_k_eq_v && is_full_attn) {
        return append_dense_int4(ckpt, prefix + "self_attn.qk_proj.weight",
                                 {
                                     {.label = "q_proj", .src_name = q_name},
                                     {.label = "k_proj", .src_name = k_name},
                                 },
                                 plan);
    }
    return Result<bool>::failure("missing required tensor '" + v_name + "'");
}

Result<bool> plan_gemma4_layer(const SafetensorsCheckpoint& ckpt, const Gemma4Config& cfg,
                               uint64_t layer_idx, LayoutPlan& plan) {
    const std::string prefix = std::format("model.language_model.layers.{}.", layer_idx);
    constexpr std::array<std::string_view, 2> kQkNorms = {
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
    };
    constexpr std::array<std::string_view, 2> kMidNorms = {
        "post_attention_layernorm.weight",
        "pre_feedforward_layernorm.weight",
    };
    constexpr std::array<std::string_view, 2> kTailWeights = {
        "post_feedforward_layernorm.weight",
        "layer_scalar",
    };

    if (auto r = append_dense_passthrough(ckpt, prefix + "input_layernorm.weight", plan); !r.ok()) {
        return r;
    }
    if (auto r = plan_gemma4_layer_qkv(ckpt, cfg, layer_idx, prefix, plan); !r.ok()) {
        return r;
    }
    if (auto r = append_dense_passthroughs(ckpt, prefix, kQkNorms, plan); !r.ok()) {
        return r;
    }
    if (auto r = append_dense_int4(
            ckpt, prefix + "self_attn.o_proj.weight",
            {{.label = "o_proj", .src_name = prefix + "self_attn.o_proj.weight"}}, plan);
        !r.ok()) {
        return r;
    }
    if (auto r = append_dense_passthroughs(ckpt, prefix, kMidNorms, plan); !r.ok()) {
        return r;
    }
    if (auto r = append_dense_int4(
            ckpt, prefix + "mlp.gate_up_proj.weight",
            {
                {.label = "gate_proj", .src_name = prefix + "mlp.gate_proj.weight"},
                {.label = "up_proj", .src_name = prefix + "mlp.up_proj.weight"},
            },
            plan);
        !r.ok()) {
        return r;
    }
    if (auto r = append_dense_int4(
            ckpt, prefix + "mlp.down_proj.weight",
            {{.label = "down_proj", .src_name = prefix + "mlp.down_proj.weight"}}, plan);
        !r.ok()) {
        return r;
    }
    return append_dense_passthroughs(ckpt, prefix, kTailWeights, plan);
}

} // namespace

Result<Gemma4MetaInputs> load_gemma4_inputs(const std::filesystem::path& input_dir) {
    auto config_res = read_json_file(input_dir / "config.json");
    if (!config_res.ok()) {
        return Result<Gemma4MetaInputs>::failure(std::move(config_res.error));
    }
    auto cfg_res = parse_gemma4_config(*config_res.value);
    if (!cfg_res.ok()) {
        return Result<Gemma4MetaInputs>::failure(std::move(cfg_res.error));
    }

    auto tokenizer_bytes = read_file_bytes(input_dir / "tokenizer.json");
    if (!tokenizer_bytes.ok()) {
        return Result<Gemma4MetaInputs>::failure(std::move(tokenizer_bytes.error));
    }
    if (tokenizer_bytes.value->empty()) {
        return Result<Gemma4MetaInputs>::failure("tokenizer.json must not be empty");
    }

    auto gen_cfg_res = read_optional_json_file(input_dir / "generation_config.json");
    if (!gen_cfg_res.ok()) {
        return Result<Gemma4MetaInputs>::failure(std::move(gen_cfg_res.error));
    }
    auto tok_cfg_res = read_optional_json_file(input_dir / "tokenizer_config.json");
    if (!tok_cfg_res.ok()) {
        return Result<Gemma4MetaInputs>::failure(std::move(tok_cfg_res.error));
    }
    auto chat_tpl_res = read_optional_text_file(input_dir / "chat_template.jinja");
    if (!chat_tpl_res.ok()) {
        return Result<Gemma4MetaInputs>::failure(std::move(chat_tpl_res.error));
    }

    Gemma4MetaInputs out;
    out.parsed_config = std::move(*cfg_res.value);
    out.hf_config = std::move(*config_res.value);
    out.generation_config = std::move(*gen_cfg_res.value);
    out.tokenizer_config = std::move(*tok_cfg_res.value);
    out.chat_template = std::move(*chat_tpl_res.value);
    out.tokenizer_bytes = std::move(*tokenizer_bytes.value);
    return Result<Gemma4MetaInputs>::success(std::move(out));
}

Result<LayoutPlan> plan_gemma4_layout(const SafetensorsCheckpoint& ckpt, const Gemma4Config& cfg,
                                      bool mxfp8_lm_head) {
    LayoutPlan plan;
    auto embed_res = plan_passthrough_tensor(ckpt, "model.language_model.embed_tokens.weight",
                                             "embeddings", plan.embeddings_size);
    if (!embed_res.ok()) {
        return Result<LayoutPlan>::failure(std::move(embed_res.error));
    }
    plan.embed_plan = std::move(*embed_res.value);
    plan.dense_plan.reserve(
        static_cast<size_t>((cfg.num_hidden_layers * 11ULL) + (mxfp8_lm_head ? 2ULL : 1ULL)));

    for (uint64_t i = 0; i < cfg.num_hidden_layers; ++i) {
        if (auto r = plan_gemma4_layer(ckpt, cfg, i, plan); !r.ok()) {
            return Result<LayoutPlan>::failure(std::move(r.error));
        }
    }
    if (auto r = append_dense_passthrough(ckpt, "model.language_model.norm.weight", plan);
        !r.ok()) {
        return Result<LayoutPlan>::failure(std::move(r.error));
    }
    if (mxfp8_lm_head) {
        auto lm_res =
            plan_mxfp8_tensor(ckpt, "model.language_model.lm_head.weight",
                              "model.language_model.embed_tokens.weight", plan.dense_size);
        if (!lm_res.ok()) {
            return Result<LayoutPlan>::failure(std::move(lm_res.error));
        }
        plan.dense_plan.push_back(std::move(*lm_res.value));
        ++plan.quantized_tensors;
    }
    return Result<LayoutPlan>::success(std::move(plan));
}

Result<std::string> build_gemma4_meta_json(const ConvertOptions& options, WarpArchId arch_id,
                                           const std::string& model_id, Gemma4MetaInputs& inputs) {
    std::string detected_repo;
    std::string detected_rev;
    detect_hf_cache_provenance(options.input_dir, detected_repo, detected_rev);

    std::string upstream_repo = options.upstream_repo;
    if (upstream_repo.empty()) {
        upstream_repo = detected_repo.empty() ? std::string(kDefaultGemma4Repo) : detected_repo;
    }
    std::string upstream_revision = options.upstream_revision;
    if (upstream_revision.empty()) {
        upstream_revision = detected_rev.empty() ? std::string(kDefaultRevision) : detected_rev;
    }

    nlohmann::json meta_json{
        {"schema_version", 1},
        {"model_id", model_id},
        {"arch", warp_arch_name(arch_id)},
        {"pipeline", "A"},
        {"upstream_repo", upstream_repo},
        {"upstream_revision", upstream_revision},
        {"modalities", nlohmann::json::array({"text"})},
        {
            "capabilities",
            {
                {"chat", true},
                {"tools", true},
                {"thinking", true},
                {"structured_outputs", true},
                {"vision", false},
                {"audio", false},
                {"tie_word_embeddings", inputs.parsed_config.tie_word_embeddings},
            },
        },
        {"tokenizer_format", "hf_tokenizer_json"},
        {
            "footprint",
            {
                {"meta", 0ULL},
                {"tokenizer", static_cast<uint64_t>(inputs.tokenizer_bytes.size())},
                {"tensors.index", inputs.tensor_index_size},
                {"embeddings", inputs.embeddings_size},
                {"dense", inputs.dense_size},
            },
        },
        {"hf_config", std::move(inputs.hf_config)},
        {"generation_config", std::move(inputs.generation_config)},
        {"tokenizer_config", std::move(inputs.tokenizer_config)},
        {"chat_template", std::move(inputs.chat_template)},
    };

    std::string meta_text;
    uint64_t meta_size = 0;
    for (int iter = 0; iter < 8; ++iter) {
        meta_json["footprint"]["meta"] = meta_size;
        meta_text = meta_json.dump(2) + "\n";
        if (meta_text.size() == meta_size) {
            return Result<std::string>::success(std::move(meta_text));
        }
        meta_size = meta_text.size();
    }
    return Result<std::string>::failure(
        "failed to converge meta footprint byte size to fixed point");
}

} // namespace warp::detail
