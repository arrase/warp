#include "warp_convert_internal.hpp"

#include "format_internal.hpp"
#include "json_parse.hpp"
#include "warp/json_parse_helpers.hpp"
#include "warp/ple/ple_types.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <filesystem>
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

constexpr std::string_view kDefaultQwen4ModelId = "qwen4:35b-a3b";
constexpr std::string_view kDefaultQwen4Repo = "Qwen/Qwen4-35B-A3B";
constexpr uint32_t kDefaultHcCount = 4U;
constexpr uint32_t kDefaultHcLowrank = 320U;
constexpr uint32_t kDefaultPleConvKernel = 4U;
constexpr uint32_t kDefaultNgramSize = 3U;
constexpr uint32_t kDefaultHeadsPerNgram = 8U;
constexpr uint64_t kDefaultNgramVocabBase = 10000000ULL;
constexpr uint32_t kDefaultNgramDivisor = 512U;
constexpr uint64_t kDefaultPleSeed = 1234ULL;
constexpr uint32_t kDefaultQwenVisInChannels = 3U;
constexpr double kDefaultQwenVisRopeTheta = 10000.0;
constexpr uint64_t kDefaultQwenVisShortestEdge = 65536ULL;
constexpr uint64_t kDefaultQwenVisLongestEdge = 16777216ULL;
constexpr uint32_t kDefaultQwenVisionStartTokenId = 248053U;
constexpr uint32_t kDefaultQwenVisionEndTokenId = 248054U;
constexpr uint32_t kDefaultQwenImageTokenId = 248056U;
constexpr uint64_t kQwenVisActChunkPatches = 4096ULL;
constexpr uint64_t kQwenVisDpAlign = 16ULL;
constexpr uint64_t kQwenVisMaxBorrowPages = 680ULL;

struct Qwen4VisionConfig {
    uint32_t num_layers = 0U;
    uint32_t hidden_size = 0U;
    uint32_t num_heads = 0U;
    uint32_t head_dim = 0U;
    uint32_t intermediate_size = 0U;
    uint32_t out_hidden_size = 0U;
    uint32_t in_channels = kDefaultQwenVisInChannels;
    uint32_t patch_size = 0U;
    uint32_t spatial_merge_size = 0U;
    uint32_t temporal_patch_size = 0U;
    uint32_t num_position_embeddings = 0U;
    double rope_theta = kDefaultQwenVisRopeTheta;
    uint64_t shortest_edge = kDefaultQwenVisShortestEdge;
    uint64_t longest_edge = kDefaultQwenVisLongestEdge;
    uint32_t vision_start_token_id = kDefaultQwenVisionStartTokenId;
    uint32_t vision_end_token_id = kDefaultQwenVisionEndTokenId;
    uint32_t image_token_id = kDefaultQwenImageTokenId;
};

struct Qwen4PleConfig {
    std::vector<uint32_t> ple_layer_ids; // 1-indexed as in HF config.json
    uint32_t ple_embed_dim = 0U;
    uint32_t ple_conv_kernel_size = kDefaultPleConvKernel;
    uint32_t ngram_size = kDefaultNgramSize;
    uint32_t heads_per_ngram = kDefaultHeadsPerNgram;
    uint64_t ngram_vocab_size_base = kDefaultNgramVocabBase;
    uint32_t make_ngram_vocab_size_divisible_by = kDefaultNgramDivisor;
    uint64_t seed = kDefaultPleSeed;
    uint64_t eos_token_id = 0ULL;
    uint32_t split_ngram_parts = 0U; // 0 if unspecified

    [[nodiscard]] uint32_t ngram_heads() const noexcept {
        return (ngram_size >= 2U) ? ((ngram_size - 1U) * heads_per_ngram) : 0U;
    }

    [[nodiscard]] uint32_t head_dim() const noexcept {
        const uint32_t heads = ngram_heads();
        return (heads > 0U && (ple_embed_dim % heads) == 0U) ? (ple_embed_dim / heads) : 0U;
    }
};

struct Qwen4Config {
    uint32_t num_hidden_layers = 0U;
    uint32_t hidden_size = 0U;
    uint32_t vocab_size = 0U;
    uint32_t num_experts = 0U;
    uint32_t num_experts_per_tok = 0U;
    uint32_t moe_intermediate_size = 0U;
    uint32_t shared_expert_intermediate_size = 0U;
    uint32_t hc_count = kDefaultHcCount;
    uint32_t hc_lowrank = kDefaultHcLowrank;
    bool tie_word_embeddings = false;
    bool norm_topk_prob = true;
    std::vector<std::string> layer_types;
    Qwen4PleConfig ple{};
};

Result<uint64_t> parse_eos_token_id(const nlohmann::json& text_cfg, const nlohmann::json& root) {
    auto try_from = [](const nlohmann::json& obj) -> std::optional<Result<uint64_t>> {
        const auto it = obj.find("eos_token_id");
        if (it == obj.end() || it->is_null()) {
            return std::nullopt;
        }
        uint64_t val = 0ULL;
        if (it->is_array()) {
            if (it->empty() || !parse_u64((*it)[0], val)) {
                return Result<uint64_t>::failure(
                    "qwen4 config.json eos_token_id array must start with a non-negative integer");
            }
            return Result<uint64_t>::success(val);
        }
        if (!parse_u64(*it, val)) {
            return Result<uint64_t>::failure(
                "qwen4 config.json eos_token_id must be a non-negative integer");
        }
        return Result<uint64_t>::success(val);
    };
    if (auto res = try_from(text_cfg); res.has_value()) {
        return std::move(*res);
    }
    if (auto res = try_from(root); res.has_value()) {
        return std::move(*res);
    }
    return Result<uint64_t>::failure("qwen4 config.json missing required eos_token_id");
}

Result<bool> read_optional_pos_u32(const nlohmann::json& obj, std::string_view key, uint32_t& out) {
    if (const auto it = obj.find(key); it == obj.end() || it->is_null()) {
        return Result<bool>::success(true);
    }
    if (!read_pos_u32(obj, key, out)) {
        return Result<bool>::failure(
            std::format("qwen4 text_config.{} must be a positive integer", key));
    }
    return Result<bool>::success(true);
}

Result<bool> parse_qwen4_ple_layer_ids(const nlohmann::json& text_cfg, uint32_t num_hidden_layers,
                                       std::vector<uint32_t>& out_ids) {
    const auto ids_it = text_cfg.find("ple_layer_ids");
    if (ids_it == text_cfg.end() || !ids_it->is_array() || ids_it->empty()) {
        return Result<bool>::failure(
            "qwen4 text_config missing required non-empty ple_layer_ids array");
    }
    if (ids_it->size() != 1U) {
        return Result<bool>::failure(
            "qwen4 Phase 21 currently supports exactly 1 PLE layer in ple_layer_ids");
    }
    out_ids.reserve(ids_it->size());
    for (const nlohmann::json& item : *ids_it) {
        uint64_t lid = 0ULL;
        if (!parse_u64(item, lid) || lid == 0ULL || lid > num_hidden_layers) {
            return Result<bool>::failure(
                "qwen4 ple_layer_ids entries must be 1-indexed integers in [1, num_hidden_layers]");
        }
        out_ids.push_back(static_cast<uint32_t>(lid));
    }
    return Result<bool>::success(true);
}

Result<bool> parse_qwen4_ple_config(const nlohmann::json& text_cfg, const nlohmann::json& root,
                                    uint32_t num_hidden_layers, Qwen4PleConfig& out) {
    if (auto r = parse_qwen4_ple_layer_ids(text_cfg, num_hidden_layers, out.ple_layer_ids);
        !r.ok()) {
        return r;
    }

    if (!read_pos_u32(text_cfg, "ple_embed_dim", out.ple_embed_dim)) {
        return Result<bool>::failure("qwen4 text_config missing valid positive ple_embed_dim");
    }
    if (auto r = read_optional_pos_u32(text_cfg, "ple_conv_kernel_size", out.ple_conv_kernel_size);
        !r.ok()) {
        return r;
    }
    if (const auto it = text_cfg.find("ngram_size");
        it != text_cfg.end() && !it->is_null() &&
        (!read_pos_u32(text_cfg, "ngram_size", out.ngram_size) || out.ngram_size < 2U)) {
        return Result<bool>::failure("qwen4 text_config.ngram_size must be an integer >= 2");
    }
    if (auto r = read_optional_pos_u32(text_cfg, "heads_per_ngram", out.heads_per_ngram); !r.ok()) {
        return r;
    }
    if (const auto it = text_cfg.find("ngram_vocab_size_base");
        it != text_cfg.end() && !it->is_null() &&
        (!parse_u64(*it, out.ngram_vocab_size_base) || out.ngram_vocab_size_base == 0ULL)) {
        return Result<bool>::failure(
            "qwen4 text_config.ngram_vocab_size_base must be a positive integer");
    }
    if (auto r = read_optional_pos_u32(text_cfg, "make_ngram_vocab_size_divisible_by",
                                       out.make_ngram_vocab_size_divisible_by);
        !r.ok()) {
        return r;
    }
    if (const auto it = text_cfg.find("seed");
        it != text_cfg.end() && !it->is_null() && !parse_u64(*it, out.seed)) {
        return Result<bool>::failure("qwen4 text_config.seed must be a non-negative integer");
    }
    if (auto r = read_optional_pos_u32(text_cfg, "split_ngram_parts", out.split_ngram_parts);
        !r.ok()) {
        return r;
    }

    auto eos_res = parse_eos_token_id(text_cfg, root);
    if (!eos_res.ok()) {
        return Result<bool>::failure(std::move(eos_res.error));
    }
    out.eos_token_id = *eos_res.value;

    if (out.head_dim() != ple::kPleRowDim) {
        return Result<bool>::failure(
            std::format("qwen4 PLE head_dim ({}) must equal IQ4_NL_ROW kPleRowDim ({})",
                        out.head_dim(), ple::kPleRowDim));
    }
    return Result<bool>::success(true);
}

Result<bool> parse_qwen4_layer_types(const nlohmann::json& text_cfg, uint32_t num_hidden_layers,
                                     std::vector<std::string>& out) {
    auto lt_res = parse_layer_types(text_cfg, num_hidden_layers);
    if (!lt_res.ok()) {
        return Result<bool>::failure(std::move(lt_res.error));
    }
    out = std::move(*lt_res.value);
    if (out.empty()) {
        uint64_t interval = 0ULL;
        if (const auto iv_it = text_cfg.find("full_attention_interval");
            iv_it == text_cfg.end() || !parse_u64(*iv_it, interval) || interval == 0ULL) {
            return Result<bool>::failure(
                "qwen4 config.json missing layer_types and valid full_attention_interval");
        }
        out.reserve(num_hidden_layers);
        for (uint32_t i = 0U; i < num_hidden_layers; ++i) {
            out.emplace_back((((i + 1ULL) % interval) == 0ULL) ? "full_attention"
                                                               : "linear_attention");
        }
    }
    for (uint32_t i = 0U; i < out.size(); ++i) {
        if (out[i] != "linear_attention" && out[i] != "full_attention" &&
            out[i] != "indexed_attention") {
            return Result<bool>::failure(
                std::format("unsupported qwen4 layer_types[{}] '{}' (expected 'linear_attention', "
                            "'full_attention', or 'indexed_attention')",
                            i, out[i]));
        }
    }
    return Result<bool>::success(true);
}

Result<Qwen4Config> parse_qwen4_config(const nlohmann::json& config) {
    auto text_cfg_res = resolve_text_config(config);
    if (!text_cfg_res.ok()) {
        return Result<Qwen4Config>::failure(std::move(text_cfg_res.error));
    }
    const nlohmann::json& tc = **text_cfg_res.value;

    Qwen4Config out;
    if (!read_pos_u32(tc, "num_hidden_layers", out.num_hidden_layers) ||
        out.num_hidden_layers > kMaxHiddenLayers) {
        return Result<Qwen4Config>::failure(
            "qwen4 config.json missing valid positive integer num_hidden_layers");
    }
    if (!read_pos_u32(tc, "hidden_size", out.hidden_size)) {
        return Result<Qwen4Config>::failure(
            "qwen4 config.json missing valid positive integer hidden_size");
    }
    if (!read_pos_u32(tc, "vocab_size", out.vocab_size)) {
        return Result<Qwen4Config>::failure(
            "qwen4 config.json missing valid positive integer vocab_size");
    }
    if (!read_pos_u32(tc, "num_experts", out.num_experts) &&
        !read_pos_u32(tc, "num_local_experts", out.num_experts)) {
        return Result<Qwen4Config>::failure(
            "qwen4 config.json missing valid positive integer num_experts");
    }
    if ((!read_pos_u32(tc, "num_experts_per_tok", out.num_experts_per_tok) &&
         !read_pos_u32(tc, "top_k_experts", out.num_experts_per_tok)) ||
        out.num_experts_per_tok > out.num_experts) {
        return Result<Qwen4Config>::failure(
            "qwen4 config.json missing valid num_experts_per_tok in [1, num_experts]");
    }
    if (!read_pos_u32(tc, "moe_intermediate_size", out.moe_intermediate_size)) {
        return Result<Qwen4Config>::failure(
            "qwen4 config.json missing valid positive integer moe_intermediate_size");
    }
    if (!read_pos_u32(tc, "shared_expert_intermediate_size", out.shared_expert_intermediate_size)) {
        out.shared_expert_intermediate_size = out.moe_intermediate_size;
    }
    if (const auto it = tc.find("hc_count");
        it != tc.end() && !it->is_null() && !read_pos_u32(tc, "hc_count", out.hc_count)) {
        return Result<Qwen4Config>::failure("qwen4 text_config.hc_count must be positive");
    }
    if (const auto it = tc.find("hc_lowrank");
        it != tc.end() && !it->is_null() && !read_pos_u32(tc, "hc_lowrank", out.hc_lowrank)) {
        return Result<Qwen4Config>::failure("qwen4 text_config.hc_lowrank must be positive");
    }

    auto tie_res = parse_optional_json_bool(tc, "tie_word_embeddings");
    if (!tie_res.ok()) {
        return Result<Qwen4Config>::failure(std::move(tie_res.error));
    }
    if (!tie_res.value->has_value()) {
        tie_res = parse_optional_json_bool(config, "tie_word_embeddings");
        if (!tie_res.ok()) {
            return Result<Qwen4Config>::failure(std::move(tie_res.error));
        }
    }
    out.tie_word_embeddings = tie_res.value->value_or(false);

    auto norm_res = parse_optional_json_bool(tc, "norm_topk_prob");
    if (!norm_res.ok()) {
        return Result<Qwen4Config>::failure(std::move(norm_res.error));
    }
    out.norm_topk_prob = norm_res.value->value_or(true);

    if (auto lt_ok = parse_qwen4_layer_types(tc, out.num_hidden_layers, out.layer_types);
        !lt_ok.ok()) {
        return Result<Qwen4Config>::failure(std::move(lt_ok.error));
    }
    if (auto ple_ok = parse_qwen4_ple_config(tc, config, out.num_hidden_layers, out.ple);
        !ple_ok.ok()) {
        return Result<Qwen4Config>::failure(std::move(ple_ok.error));
    }
    return Result<Qwen4Config>::success(std::move(out));
}

Result<std::string_view> detect_qwen4_src_prefix(const SafetensorsCheckpoint& ckpt) {
    if (ckpt.contains("model.language_model.embed_tokens.weight")) {
        return Result<std::string_view>::success("model.language_model.");
    }
    if (ckpt.contains("language_model.embed_tokens.weight")) {
        return Result<std::string_view>::success("language_model.");
    }
    if (ckpt.contains("model.embed_tokens.weight")) {
        return Result<std::string_view>::success("model.");
    }
    return Result<std::string_view>::failure(
        "missing required tensor 'model.language_model.embed_tokens.weight' (or "
        "'language_model.embed_tokens.weight' / 'model.embed_tokens.weight')");
}

Result<bool> append_qwen4_single_linear(const SafetensorsCheckpoint& ckpt,
                                        std::string_view dst_prefix, std::string_view src_prefix,
                                        std::string_view rel_name, std::string_view label,
                                        LayoutPlan& plan, int32_t layer_i32) {
    const SliceSpec slice{
        .label = std::string(label),
        .src_name = std::format("{}{}", src_prefix, rel_name),
    };
    return append_dense_fp8(ckpt, std::format("{}{}", dst_prefix, rel_name), {slice}, plan,
                            layer_i32);
}

Result<bool> plan_qwen4_hc_block(const SafetensorsCheckpoint& ckpt, std::string_view dst_prefix,
                                 std::string_view src_prefix, std::string_view hc_name,
                                 bool has_combine, LayoutPlan& plan, int32_t layer_i32) {
    const std::string dst_hc = std::format("{}{}.", dst_prefix, hc_name);
    const std::string src_hc = std::format("{}{}.", src_prefix, hc_name);
    if (auto r = append_dense_passthrough(ckpt, dst_hc + "hc_norm.weight",
                                          src_hc + "hc_norm.weight", plan, layer_i32);
        !r.ok()) {
        return r;
    }
    if (auto r = append_qwen4_single_linear(ckpt, dst_hc, src_hc, "input_mix_weight_down.weight",
                                            "input_mix_weight_down", plan, layer_i32);
        !r.ok()) {
        return r;
    }
    if (auto r = append_qwen4_single_linear(ckpt, dst_hc, src_hc, "input_mix_weight_up.weight",
                                            "input_mix_weight_up", plan, layer_i32);
        !r.ok()) {
        return r;
    }
    if (has_combine) {
        if (auto r =
                append_dense_passthrough(ckpt, dst_hc + "block_inject_weight.weight",
                                         src_hc + "block_inject_weight.weight", plan, layer_i32);
            !r.ok()) {
            return r;
        }
    }
    return Result<bool>::success(true);
}

Result<bool> plan_qwen4_gdn_attn(const SafetensorsCheckpoint& ckpt, const std::string& dst_prefix,
                                 const std::string& src_prefix, int32_t layer_i32,
                                 LayoutPlan& plan) {
    if (auto r = append_qwen4_single_linear(ckpt, dst_prefix, src_prefix,
                                            "linear_attn.in_proj_qkv.weight", "in_proj_qkv", plan,
                                            layer_i32);
        !r.ok()) {
        return r;
    }
    if (auto r =
            append_qwen4_single_linear(ckpt, dst_prefix, src_prefix, "linear_attn.in_proj_z.weight",
                                       "in_proj_z", plan, layer_i32);
        !r.ok()) {
        return r;
    }
    constexpr std::array<std::string_view, 6> kGdnPassthroughs{
        "linear_attn.in_proj_a.weight", "linear_attn.in_proj_b.weight",
        "linear_attn.conv1d.weight",    "linear_attn.A_log",
        "linear_attn.dt_bias",          "linear_attn.norm.weight",
    };
    if (auto r = append_dense_passthroughs(ckpt, dst_prefix, src_prefix, kGdnPassthroughs, plan,
                                           layer_i32);
        !r.ok()) {
        return r;
    }
    return append_qwen4_single_linear(ckpt, dst_prefix, src_prefix, "linear_attn.out_proj.weight",
                                      "out_proj", plan, layer_i32);
}

Result<bool> plan_qwen4_qsa_attn(const SafetensorsCheckpoint& ckpt, const std::string& dst_prefix,
                                 const std::string& src_prefix, int32_t layer_i32,
                                 LayoutPlan& plan) {
    constexpr std::array<std::pair<std::string_view, std::string_view>, 3> kQkvProjs{
        {
            {"self_attn.q_proj.weight", "q_proj"},
            {"self_attn.k_proj.weight", "k_proj"},
            {"self_attn.v_proj.weight", "v_proj"},
        },
    };
    for (const auto& [rel, label] : kQkvProjs) {
        if (auto r = append_qwen4_single_linear(ckpt, dst_prefix, src_prefix, rel, label, plan,
                                                layer_i32);
            !r.ok()) {
            return r;
        }
    }
    constexpr std::array<std::string_view, 2> kQkNorms{
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
    };
    if (auto r = append_dense_passthroughs(ckpt, dst_prefix, src_prefix, kQkNorms, plan, layer_i32);
        !r.ok()) {
        return r;
    }
    if (auto r = append_qwen4_single_linear(ckpt, dst_prefix, src_prefix, "self_attn.o_proj.weight",
                                            "o_proj", plan, layer_i32);
        !r.ok()) {
        return r;
    }
    if (auto r = append_qwen4_single_linear(ckpt, dst_prefix, src_prefix,
                                            "self_attn.indexer.index_qk_proj.weight",
                                            "index_qk_proj", plan, layer_i32);
        !r.ok()) {
        return r;
    }
    constexpr std::array<std::string_view, 2> kIndexerNorms{
        "self_attn.indexer.q_layernorm.weight",
        "self_attn.indexer.k_layernorm.weight",
    };
    return append_dense_passthroughs(ckpt, dst_prefix, src_prefix, kIndexerNorms, plan, layer_i32);
}

Result<bool> plan_qwen4_shared_mlp_and_router(const SafetensorsCheckpoint& ckpt,
                                              const ConvertOptions& options,
                                              const std::string& dst_prefix,
                                              const std::string& src_prefix, int32_t layer_i32,
                                              LayoutPlan& plan) {
    if (auto r = append_dense_passthrough(ckpt, dst_prefix + "mlp.gate.weight",
                                          src_prefix + "mlp.gate.weight", plan, layer_i32);
        !r.ok()) {
        return r;
    }
    if (auto r =
            append_dense_passthrough(ckpt, dst_prefix + "mlp.shared_expert_gate.weight",
                                     src_prefix + "mlp.shared_expert_gate.weight", plan, layer_i32);
        !r.ok()) {
        return r;
    }
    if (options.fuse_gate_up) {
        if (auto r = append_dense_fp8(
                ckpt, dst_prefix + "mlp.shared_expert.gate_up_proj.weight",
                {
                    {
                        .label = "gate_proj",
                        .src_name = src_prefix + "mlp.shared_expert.gate_proj.weight",
                    },
                    {
                        .label = "up_proj",
                        .src_name = src_prefix + "mlp.shared_expert.up_proj.weight",
                    },
                },
                plan, layer_i32);
            !r.ok()) {
            return r;
        }
    } else {
        if (auto r = append_qwen4_single_linear(ckpt, dst_prefix, src_prefix,
                                                "mlp.shared_expert.gate_proj.weight", "gate_proj",
                                                plan, layer_i32);
            !r.ok()) {
            return r;
        }
        if (auto r = append_qwen4_single_linear(ckpt, dst_prefix, src_prefix,
                                                "mlp.shared_expert.up_proj.weight", "up_proj", plan,
                                                layer_i32);
            !r.ok()) {
            return r;
        }
    }
    return append_qwen4_single_linear(ckpt, dst_prefix, src_prefix,
                                      "mlp.shared_expert.down_proj.weight", "down_proj", plan,
                                      layer_i32);
}

Result<MoeLayerPlan> validate_qwen4_moe_layer_2d(const SafetensorsCheckpoint& ckpt,
                                                 const Qwen4Config& cfg, uint32_t layer_idx,
                                                 const std::string& src_prefix,
                                                 const std::string& gate_up_name) {
    MoeLayerPlan layer_plan;
    layer_plan.layer_index = static_cast<int32_t>(layer_idx);
    layer_plan.per_expert_src_names.reserve(cfg.num_experts);

    for (uint32_t e = 0U; e < cfg.num_experts; ++e) {
        const std::string ep = std::format("{}mlp.experts.{}.", src_prefix, e);
        const std::string g_name = ep + "gate_proj.weight";
        const std::string u_name = ep + "up_proj.weight";
        const std::string d_name = ep + "down_proj.weight";

        const TensorInfo* g_info = ckpt.find(g_name);
        const TensorInfo* u_info = ckpt.find(u_name);
        const TensorInfo* d_info = ckpt.find(d_name);
        if (g_info == nullptr || u_info == nullptr || d_info == nullptr) {
            return Result<MoeLayerPlan>::failure(std::format(
                "missing required expert tensors on layer {} (expected 3D '{}' or 2D '{}')",
                layer_idx, gate_up_name, g_name));
        }
        if (!float_dtype_to_codec(g_info->dtype).has_value() ||
            !float_dtype_to_codec(u_info->dtype).has_value() ||
            !float_dtype_to_codec(d_info->dtype).has_value()) {
            return Result<MoeLayerPlan>::failure(std::format(
                "2D expert tensor on layer {} expert {} has unsupported dtype", layer_idx, e));
        }
        if (g_info->dtype != u_info->dtype) {
            return Result<MoeLayerPlan>::failure(std::format(
                "2D expert gate/up dtype mismatch on layer {} expert {}", layer_idx, e));
        }
        if (e == 0U) {
            layer_plan.gate_up_dtype = g_info->dtype;
            layer_plan.down_dtype = d_info->dtype;
        } else if (g_info->dtype != layer_plan.gate_up_dtype ||
                   d_info->dtype != layer_plan.down_dtype) {
            return Result<MoeLayerPlan>::failure(
                std::format("inconsistent expert dtypes across layer {}", layer_idx));
        }
        if (g_info->shape.size() != 2U || g_info->shape[0] != cfg.moe_intermediate_size ||
            g_info->shape[1] != cfg.hidden_size || u_info->shape.size() != 2U ||
            u_info->shape[0] != cfg.moe_intermediate_size || u_info->shape[1] != cfg.hidden_size ||
            d_info->shape.size() != 2U || d_info->shape[0] != cfg.hidden_size ||
            d_info->shape[1] != cfg.moe_intermediate_size) {
            return Result<MoeLayerPlan>::failure(
                std::format("2D expert shape mismatch on layer {} expert {}", layer_idx, e));
        }

        layer_plan.per_expert_src_names.push_back(MoePerExpertNames{
            .gate_src_name = g_name,
            .up_src_name = u_name,
            .down_src_name = d_name,
        });
    }
    return Result<MoeLayerPlan>::success(std::move(layer_plan));
}

Result<MoeLayerPlan> validate_qwen4_moe_layer_experts(const SafetensorsCheckpoint& ckpt,
                                                      const Qwen4Config& cfg, uint32_t layer_idx,
                                                      const std::string& src_prefix) {
    const std::string gate_up_name = src_prefix + "mlp.experts.gate_up_proj";
    const std::string down_name = src_prefix + "mlp.experts.down_proj";
    if (ckpt.contains(gate_up_name)) {
        return validate_moe_layer_3d_experts(ckpt,
                                             Moe3DLayerSpec{
                                                 .layer_index = layer_idx,
                                                 .num_experts = cfg.num_experts,
                                                 .hidden_size = cfg.hidden_size,
                                                 .moe_intermediate_size = cfg.moe_intermediate_size,
                                                 .gate_up_name = gate_up_name,
                                                 .down_name = down_name,
                                             });
    }
    return validate_qwen4_moe_layer_2d(ckpt, cfg, layer_idx, src_prefix, gate_up_name);
}

struct IndexedPleShard {
    uint64_t index = 0ULL;
    std::string name;
};

Result<std::vector<IndexedPleShard>> collect_qwen4_ple_shards(const SafetensorsCheckpoint& ckpt,
                                                              const std::string& shard_prefix) {
    constexpr std::string_view kWeightSuffix = ".weight";
    std::vector<IndexedPleShard> shards;
    for (const std::string& name : ckpt.tensor_names()) {
        if (!name.starts_with(shard_prefix) || !name.ends_with(kWeightSuffix)) {
            continue;
        }
        const std::string_view idx_sv = std::string_view(name).substr(
            shard_prefix.size(), name.size() - shard_prefix.size() - kWeightSuffix.size());
        if (idx_sv.empty()) {
            return Result<std::vector<IndexedPleShard>>::failure(
                std::format("invalid PLE shard tensor name '{}'", name));
        }
        uint64_t shard_idx = 0ULL;
        const char* begin = idx_sv.data();
        const char* end = begin + idx_sv.size();
        const auto [ptr, ec] = std::from_chars(begin, end, shard_idx);
        if (ec != std::errc{} || ptr != end) {
            return Result<std::vector<IndexedPleShard>>::failure(
                std::format("non-numeric PLE shard index in '{}'", name));
        }
        shards.push_back(IndexedPleShard{.index = shard_idx, .name = name});
    }
    return Result<std::vector<IndexedPleShard>>::success(std::move(shards));
}

Result<bool> populate_qwen4_sharded_ple(const SafetensorsCheckpoint& ckpt,
                                        const Qwen4PleConfig& ple_cfg,
                                        std::vector<IndexedPleShard>& shards, PlePlan& ple_plan) {
    std::ranges::sort(shards, [](const IndexedPleShard& a, const IndexedPleShard& b) {
        return a.index < b.index;
    });
    for (size_t i = 0U; i < shards.size(); ++i) {
        if (shards[i].index != i) {
            return Result<bool>::failure(std::format(
                "PLE shards must be contiguous 0..N-1 (missing or duplicate index {})", i));
        }
    }
    if (ple_cfg.split_ngram_parts > 0U && shards.size() != ple_cfg.split_ngram_parts) {
        return Result<bool>::failure(
            std::format("PLE shard count ({}) does not match config split_ngram_parts ({})",
                        shards.size(), ple_cfg.split_ngram_parts));
    }
    ple_plan.sources.reserve(shards.size());
    for (const IndexedPleShard& s : shards) {
        const TensorInfo* info = ckpt.find(s.name);
        if (info == nullptr || !float_dtype_to_codec(info->dtype).has_value()) {
            return Result<bool>::failure(
                std::format("PLE shard '{}' must be BF16/F16/F32", s.name));
        }
        if (info->shape.size() != 2U || info->shape[0] == 0ULL ||
            info->shape[1] != ple::kPleRowDim) {
            return Result<bool>::failure(std::format("PLE shard '{}' must have 2D shape [rows, {}]",
                                                     s.name, ple::kPleRowDim));
        }
        if (!checked_add_u64(ple_plan.row_count, info->shape[0], ple_plan.row_count)) {
            return Result<bool>::failure("PLE total row_count overflow");
        }
        ple_plan.sources.push_back(PleShardSource{
            .src_name = s.name,
            .dtype = info->dtype,
            .row_count = info->shape[0],
        });
    }
    return Result<bool>::success(true);
}

Result<bool> populate_qwen4_unsharded_ple(const SafetensorsCheckpoint& ckpt,
                                          const std::string& src_prefix,
                                          const std::string& shard_prefix, PlePlan& ple_plan) {
    const std::string unsharded = src_prefix + "ple.ple_embedding.ngram_embedding.weight";
    const TensorInfo* info = ckpt.find(unsharded);
    if (info == nullptr) {
        return Result<bool>::failure(
            std::format("missing PLE embedding table (expected '{}' or '{}0.weight')", unsharded,
                        shard_prefix));
    }
    if (!float_dtype_to_codec(info->dtype).has_value()) {
        return Result<bool>::failure(std::format("PLE table '{}' must be BF16/F16/F32", unsharded));
    }
    if (info->shape.size() != 2U || info->shape[0] == 0ULL || info->shape[1] != ple::kPleRowDim) {
        return Result<bool>::failure(std::format("PLE table '{}' must have 2D shape [rows, {}]",
                                                 unsharded, ple::kPleRowDim));
    }
    ple_plan.row_count = info->shape[0];
    ple_plan.sources.push_back(PleShardSource{
        .src_name = unsharded,
        .dtype = info->dtype,
        .row_count = info->shape[0],
    });
    return Result<bool>::success(true);
}

Result<PlePlan> plan_qwen4_ple_embedding_table(const SafetensorsCheckpoint& ckpt,
                                               const Qwen4PleConfig& ple_cfg,
                                               const std::string& src_prefix) {
    const std::string shard_prefix = src_prefix + "ple.ple_embedding.ngram_embedding.shard_";
    auto shards_res = collect_qwen4_ple_shards(ckpt, shard_prefix);
    if (!shards_res.ok()) {
        return Result<PlePlan>::failure(std::move(shards_res.error));
    }

    PlePlan ple_plan;
    ple_plan.row_dim = ple::kPleRowDim;
    if (auto pop_res = !shards_res.value->empty()
                           ? populate_qwen4_sharded_ple(ckpt, ple_cfg, *shards_res.value, ple_plan)
                           : populate_qwen4_unsharded_ple(ckpt, src_prefix, shard_prefix, ple_plan);
        !pop_res.ok()) {
        return Result<PlePlan>::failure(std::move(pop_res.error));
    }

    ple_plan.section_size = ple::compute_ple_section_bytes(ple_plan.row_count);
    if (ple_plan.section_size == 0ULL) {
        return Result<PlePlan>::failure("PLE section byte size overflow");
    }

    ple_plan.ple_meta = nlohmann::json{
        {"ple_layer_ids", ple_cfg.ple_layer_ids},
        {"ple_embed_dim", ple_cfg.ple_embed_dim},
        {"ple_conv_kernel_size", ple_cfg.ple_conv_kernel_size},
        {"ngram_size", ple_cfg.ngram_size},
        {"heads_per_ngram", ple_cfg.heads_per_ngram},
        {"ngram_vocab_size_base", ple_cfg.ngram_vocab_size_base},
        {"make_ngram_vocab_size_divisible_by", ple_cfg.make_ngram_vocab_size_divisible_by},
        {"seed", ple_cfg.seed},
        {"eos_token_id", ple_cfg.eos_token_id},
        {"ple_layout", kWarpPleDiskLayout},
        {"row_count", ple_plan.row_count},
        {"row_dim", ple_plan.row_dim},
        {"codec", warp_codec_name(WarpCodec::IQ4_NL_ROW)},
        {"iq4_nl_scale_method", kWarpPleScaleMethod},
    };
    return Result<PlePlan>::success(std::move(ple_plan));
}

Result<bool> plan_qwen4_ple_layer_dense(const SafetensorsCheckpoint& ckpt, const Qwen4Config& cfg,
                                        const std::string& dst_prefix,
                                        const std::string& src_prefix, int32_t layer_i32,
                                        LayoutPlan& plan) {
    if (auto r = append_qwen4_single_linear(ckpt, dst_prefix, src_prefix, "ple.key_proj.weight",
                                            "key_proj", plan, layer_i32);
        !r.ok()) {
        return r;
    }
    if (auto r = append_qwen4_single_linear(ckpt, dst_prefix, src_prefix, "ple.value_proj.weight",
                                            "value_proj", plan, layer_i32);
        !r.ok()) {
        return r;
    }

    constexpr std::array<std::string_view, 4> kPleDensePassthroughs{
        "ple.norm_key.weight",
        "ple.norm_query.weight",
        "ple.norm_conv.weight",
        "ple.conv1d.weight",
    };
    if (auto r = append_dense_passthroughs(ckpt, dst_prefix, src_prefix, kPleDensePassthroughs,
                                           plan, layer_i32);
        !r.ok()) {
        return r;
    }

    const std::array<uint64_t, 1> mult_shape{cfg.ple.ngram_size};
    const std::array<uint64_t, 1> heads_shape{cfg.ple.ngram_heads()};
    if (auto r = append_dense_i64_checked_tensor(
            ckpt, dst_prefix + "ple.ple_embedding.layer_multipliers",
            src_prefix + "ple.ple_embedding.layer_multipliers", mult_shape, plan, layer_i32);
        !r.ok()) {
        return r;
    }
    if (auto r = append_dense_i64_checked_tensor(
            ckpt, dst_prefix + "ple.ple_embedding.ngram_heads_offsets",
            src_prefix + "ple.ple_embedding.ngram_heads_offsets", heads_shape, plan, layer_i32);
        !r.ok()) {
        return r;
    }
    return append_dense_i64_checked_tensor(
        ckpt, dst_prefix + "ple.ple_embedding.ngram_heads_vocab_sizes",
        src_prefix + "ple.ple_embedding.ngram_heads_vocab_sizes", heads_shape, plan, layer_i32);
}

Result<PlannedTensor> plan_qwen4_embeddings(const SafetensorsCheckpoint& ckpt,
                                            const ConvertOptions& options, const Qwen4Config& cfg,
                                            std::string_view src_root, LayoutPlan& plan) {
    const std::string src_embed = std::format("{}embed_tokens.weight", src_root);
    const TensorInfo* info = ckpt.find(src_embed);
    if (info == nullptr) {
        return Result<PlannedTensor>::failure(
            std::format("missing required tensor '{}'", src_embed));
    }
    if (info->shape.size() != 2U || info->shape[1] != cfg.hidden_size) {
        return Result<PlannedTensor>::failure(
            std::format("embed_tokens.weight must be 2D with hidden_size={}", cfg.hidden_size));
    }

    if (options.embedding_precision == EmbeddingPrecision::FP8) {
        auto pt = plan_fp8_tensor(ckpt, "model.language_model.embed_tokens.weight",
                                  {{.label = "embed_tokens", .src_name = src_embed}},
                                  plan.embeddings_size, -1, "embeddings");
        if (pt.ok()) {
            ++plan.quantized_tensors;
        }
        return pt;
    }
    if (options.embedding_precision == EmbeddingPrecision::MXFP8) {
        auto pt = plan_mxfp8_tensor(ckpt, "model.language_model.embed_tokens.weight", src_embed,
                                    plan.embeddings_size, -1, "embeddings");
        if (pt.ok()) {
            ++plan.quantized_tensors;
        }
        return pt;
    }
    return plan_passthrough_tensor(ckpt, "model.language_model.embed_tokens.weight", src_embed,
                                   "embeddings", plan.embeddings_size);
}

Result<bool> plan_qwen4_tail(const SafetensorsCheckpoint& ckpt, const Qwen4Config& cfg,
                             std::string_view src_root, LayoutPlan& plan) {
    // Qwen4 has hyper_connection_mixer (use_combine = false) and NO final model.language_model.norm.
    if (auto r = plan_qwen4_hc_block(ckpt, "model.language_model.", src_root,
                                     "hyper_connection_mixer", false, plan, -1);
        !r.ok()) {
        return r;
    }

    std::string lm_head_src;
    if (ckpt.contains("lm_head.weight")) {
        lm_head_src = "lm_head.weight";
    } else if (const std::string rooted = std::format("{}lm_head.weight", src_root);
               ckpt.contains(rooted)) {
        lm_head_src = rooted;
    } else if (cfg.tie_word_embeddings) {
        lm_head_src = std::format("{}embed_tokens.weight", src_root);
    } else {
        return Result<bool>::failure(
            "missing required untied tensor 'lm_head.weight' (tie_word_embeddings=false)");
    }

    const SliceSpec lm_slice{.label = "lm_head", .src_name = lm_head_src};
    return append_dense_fp8(ckpt, "model.language_model.lm_head.weight", {lm_slice}, plan, -1);
}

void populate_qwen4_meta_inputs(const ConvertOptions& options, const Qwen4Config& cfg,
                                CommonMetaInputs& meta_inputs) {
    meta_inputs.default_model_id = std::string(kDefaultQwen4ModelId);
    meta_inputs.default_upstream_repo = std::string(kDefaultQwen4Repo);
    meta_inputs.pipeline = "A";
    meta_inputs.embed_placement = "pinned_ram";
    meta_inputs.variant_codec = "NVFP4_FP8_IQ4_NL_ROW";
    meta_inputs.capabilities = nlohmann::json{
        {"chat", true},
        {"tools", true},
        {"thinking", true},
        {"structured_outputs", true},
        {"vision", false},
        {"audio", false},
        {"moe", true},
        {"ple", true},
        {"mtp", false},
        {"dflash", !options.drafter_dir.empty()},
        {"suffix_drafter", true},
        {"tie_word_embeddings", cfg.tie_word_embeddings},
        {"kv_codecs", nlohmann::json::array({"int8", "nvfp4_fwht256"})},
    };
}

Result<std::optional<std::string_view>>
detect_qwen4_vision_src_prefix(const SafetensorsCheckpoint& ckpt) {
    bool has_model_visual = false;
    bool has_visual = false;
    for (const std::string& name : ckpt.tensor_names()) {
        if (name.starts_with("model.visual.")) {
            has_model_visual = true;
        } else if (name.starts_with("visual.")) {
            has_visual = true;
        }
        if (has_model_visual && has_visual) {
            return Result<std::optional<std::string_view>>::failure(
                "qwen4 checkpoint mixes 'model.visual.' and 'visual.' tensor prefixes");
        }
    }
    if (has_model_visual) {
        return Result<std::optional<std::string_view>>::success("model.visual.");
    }
    if (has_visual) {
        return Result<std::optional<std::string_view>>::success("visual.");
    }
    return Result<std::optional<std::string_view>>::success(std::nullopt);
}

Result<bool> read_optional_token_id(const nlohmann::json& hf_config, std::string_view key,
                                    uint32_t& out) {
    if (const auto it = hf_config.find(key); it == hf_config.end() || it->is_null()) {
        return Result<bool>::success(true);
    }
    if (!read_non_neg_u32(hf_config, key, out)) {
        return Result<bool>::failure(
            std::format("qwen4 config.json {} must be a non-negative integer", key));
    }
    return Result<bool>::success(true);
}

Result<bool> parse_qwen4_preprocessor_edges(const std::filesystem::path& input_dir,
                                            uint64_t& out_shortest_edge,
                                            uint64_t& out_longest_edge) {
    auto pre_res = read_optional_json_file(input_dir / "preprocessor_config.json");
    if (!pre_res.ok()) {
        return Result<bool>::failure(std::move(pre_res.error));
    }
    const nlohmann::json& pre = *pre_res.value;
    if (pre.is_null()) {
        return Result<bool>::success(true);
    }
    if (!pre.is_object()) {
        return Result<bool>::failure("preprocessor_config.json root must be a JSON object");
    }
    const auto size_it = pre.find("size");
    if (size_it == pre.end() || size_it->is_null()) {
        return Result<bool>::success(true);
    }
    if (!size_it->is_object()) {
        return Result<bool>::failure("preprocessor_config.json size must be a JSON object");
    }
    const nlohmann::json& sz = *size_it;
    if (const auto it = sz.find("shortest_edge");
        it != sz.end() && !it->is_null() &&
        (!parse_u64(*it, out_shortest_edge) || out_shortest_edge == 0ULL)) {
        return Result<bool>::failure(
            "preprocessor_config.json size.shortest_edge must be a positive integer");
    }
    if (const auto it = sz.find("longest_edge");
        it != sz.end() && !it->is_null() &&
        (!parse_u64(*it, out_longest_edge) || out_longest_edge == 0ULL)) {
        return Result<bool>::failure(
            "preprocessor_config.json size.longest_edge must be a positive integer");
    }
    if (out_shortest_edge > out_longest_edge) {
        return Result<bool>::failure(
            "preprocessor_config.json size.shortest_edge must be <= size.longest_edge");
    }
    return Result<bool>::success(true);
}

Result<bool> parse_qwen4_vision_head_dim(const nlohmann::json& vc, Qwen4VisionConfig& out) {
    if (const auto hd_it = vc.find("head_dim"); hd_it != vc.end() && !hd_it->is_null()) {
        if (!read_pos_u32(vc, "head_dim", out.head_dim)) {
            return Result<bool>::failure("qwen4 vision_config.head_dim must be a positive integer");
        }
    } else if ((out.hidden_size % out.num_heads) == 0U) {
        out.head_dim = out.hidden_size / out.num_heads;
    }
    if (uint64_t expected_hidden = 0ULL;
        out.head_dim == 0U || !checked_mul_u64(out.num_heads, out.head_dim, expected_hidden) ||
        expected_hidden != out.hidden_size || (out.head_dim % 4U) != 0U) {
        return Result<bool>::failure(
            "qwen4 vision_config requires num_heads * head_dim == hidden_size and head_dim % 4 == "
            "0");
    }
    return Result<bool>::success(true);
}

Result<bool> parse_qwen4_vision_optional_attrs(const nlohmann::json& vc, uint32_t text_hidden_size,
                                               Qwen4VisionConfig& out) {
    if (const auto oh_it = vc.find("out_hidden_size"); oh_it != vc.end() && !oh_it->is_null()) {
        if (!read_pos_u32(vc, "out_hidden_size", out.out_hidden_size)) {
            return Result<bool>::failure(
                "qwen4 vision_config.out_hidden_size must be a positive integer");
        }
    } else {
        out.out_hidden_size = text_hidden_size;
    }
    if (out.out_hidden_size != text_hidden_size) {
        return Result<bool>::failure(
            std::format("qwen4 vision_config.out_hidden_size ({}) must match text hidden_size ({})",
                        out.out_hidden_size, text_hidden_size));
    }
    if (const auto ch_it = vc.find("in_channels");
        ch_it != vc.end() && !ch_it->is_null() &&
        !read_pos_u32(vc, "in_channels", out.in_channels)) {
        return Result<bool>::failure("qwen4 vision_config.in_channels must be a positive integer");
    }
    if (const auto rt_it = vc.find("rope_theta"); rt_it != vc.end() && !rt_it->is_null()) {
        if (!read_pos_f64(vc, "rope_theta", out.rope_theta)) {
            return Result<bool>::failure(
                "qwen4 vision_config.rope_theta must be a finite positive number");
        }
        return Result<bool>::success(true);
    }
    if (const auto rp_it = vc.find("rope_parameters"); rp_it != vc.end() && !rp_it->is_null()) {
        if (!rp_it->is_object()) {
            return Result<bool>::failure(
                "qwen4 vision_config.rope_parameters must be a JSON object");
        }
        if (const auto rpt_it = rp_it->find("rope_theta");
            rpt_it != rp_it->end() && !rpt_it->is_null() &&
            !read_pos_f64(*rp_it, "rope_theta", out.rope_theta)) {
            return Result<bool>::failure(
                "qwen4 vision_config.rope_parameters.rope_theta must be a finite positive number");
        }
    }
    return Result<bool>::success(true);
}

Result<Qwen4VisionConfig> parse_qwen4_vision_config(const nlohmann::json& hf_config,
                                                    const nlohmann::json& vc,
                                                    const std::filesystem::path& input_dir,
                                                    uint32_t text_hidden_size) {
    Qwen4VisionConfig out;
    if ((!read_pos_u32(vc, "depth", out.num_layers) &&
         !read_pos_u32(vc, "num_hidden_layers", out.num_layers)) ||
        out.num_layers > kMaxHiddenLayers) {
        return Result<Qwen4VisionConfig>::failure(
            "qwen4 vision_config missing valid positive integer depth");
    }
    if (!read_pos_u32(vc, "hidden_size", out.hidden_size) ||
        (!read_pos_u32(vc, "num_heads", out.num_heads) &&
         !read_pos_u32(vc, "num_attention_heads", out.num_heads)) ||
        !read_pos_u32(vc, "intermediate_size", out.intermediate_size) ||
        !read_pos_u32(vc, "patch_size", out.patch_size) ||
        !read_pos_u32(vc, "spatial_merge_size", out.spatial_merge_size) ||
        !read_pos_u32(vc, "temporal_patch_size", out.temporal_patch_size) ||
        !read_pos_u32(vc, "num_position_embeddings", out.num_position_embeddings)) {
        return Result<Qwen4VisionConfig>::failure(
            "qwen4 vision_config missing required positive integer geometry fields");
    }
    if (!json_helpers::is_positive_perfect_square(out.num_position_embeddings)) {
        return Result<Qwen4VisionConfig>::failure(std::format(
            "qwen4 vision_config.num_position_embeddings ({}) must be a positive perfect square",
            out.num_position_embeddings));
    }

    if (auto r = parse_qwen4_vision_head_dim(vc, out); !r.ok()) {
        return Result<Qwen4VisionConfig>::failure(std::move(r.error));
    }
    if (auto r = parse_qwen4_vision_optional_attrs(vc, text_hidden_size, out); !r.ok()) {
        return Result<Qwen4VisionConfig>::failure(std::move(r.error));
    }
    if (auto r =
            read_optional_token_id(hf_config, "vision_start_token_id", out.vision_start_token_id);
        !r.ok()) {
        return Result<Qwen4VisionConfig>::failure(std::move(r.error));
    }
    if (auto r = read_optional_token_id(hf_config, "vision_end_token_id", out.vision_end_token_id);
        !r.ok()) {
        return Result<Qwen4VisionConfig>::failure(std::move(r.error));
    }
    if (auto r = read_optional_token_id(hf_config, "image_token_id", out.image_token_id); !r.ok()) {
        return Result<Qwen4VisionConfig>::failure(std::move(r.error));
    }
    if (auto r = parse_qwen4_preprocessor_edges(input_dir, out.shortest_edge, out.longest_edge);
        !r.ok()) {
        return Result<Qwen4VisionConfig>::failure(std::move(r.error));
    }
    return Result<Qwen4VisionConfig>::success(out);
}

uint32_t compute_qwen_vit_borrow_pages(const Qwen4VisionConfig& vcfg, uint64_t non_layer_bytes,
                                       uint64_t max_layer_bytes, uint64_t merger_bytes) noexcept {
    uint64_t working_bytes = 0ULL;
    if (uint64_t two_layers = 0ULL;
        !checked_mul_u64(max_layer_bytes, 2ULL, two_layers) ||
        !checked_add_u64(non_layer_bytes, std::max(two_layers, merger_bytes), working_bytes)) {
        return static_cast<uint32_t>(kQwenVisMaxBorrowPages);
    }

    if (uint64_t patch_area = 0ULL;
        checked_mul_u64(vcfg.patch_size, vcfg.patch_size, patch_area) && patch_area > 0ULL) {
        const uint64_t max_patches = std::max<uint64_t>(1ULL, vcfg.longest_edge / patch_area);
        const uint64_t dp = round_up_u64(vcfg.head_dim, kQwenVisDpAlign);
        const uint64_t m_chunk = std::min<uint64_t>(max_patches, kQwenVisActChunkPatches);

        uint64_t x_bytes = 0ULL;
        uint64_t qkv_o_dp_bytes = 0ULL;
        uint64_t qkv_chunk_bytes = 0ULL;
        uint64_t mlp_chunk_bytes = 0ULL;
        uint64_t act_bytes = 0ULL;
        if (!checked_mul_u64(max_patches, static_cast<uint64_t>(vcfg.hidden_size) * 2ULL,
                             x_bytes) ||
            !checked_mul_u64(max_patches, 4ULL * static_cast<uint64_t>(vcfg.num_heads) * dp * 2ULL,
                             qkv_o_dp_bytes) ||
            !checked_mul_u64(m_chunk, 3ULL * static_cast<uint64_t>(vcfg.hidden_size) * 2ULL,
                             qkv_chunk_bytes) ||
            !checked_mul_u64(m_chunk, static_cast<uint64_t>(vcfg.intermediate_size) * 2ULL,
                             mlp_chunk_bytes) ||
            !checked_add_u64(x_bytes, qkv_o_dp_bytes, act_bytes) ||
            !checked_add_u64(act_bytes, qkv_chunk_bytes, act_bytes) ||
            !checked_add_u64(act_bytes, mlp_chunk_bytes, act_bytes) ||
            !checked_add_u64(working_bytes, act_bytes, working_bytes)) {
            return static_cast<uint32_t>(kQwenVisMaxBorrowPages);
        }
    }

    const uint64_t pages =
        (working_bytes + static_cast<uint64_t>(kWarpAlign2M) - 1ULL) / kWarpAlign2M;
    return static_cast<uint32_t>(std::clamp<uint64_t>(pages, 1ULL, kQwenVisMaxBorrowPages));
}

Result<bool> plan_qwen4_vision_non_layer(const SafetensorsCheckpoint& ckpt,
                                         std::string_view src_prefix, const Qwen4VisionConfig& vcfg,
                                         VisionPlan& vis) {
    const SectionTensorSink sink{
        .section = kSectionVision,
        .cursor = &vis.section_size,
        .tensors = &vis.tensors,
    };
    const std::array<uint64_t, 5> patch_w_shape{
        vcfg.hidden_size, vcfg.in_channels, vcfg.temporal_patch_size,
        vcfg.patch_size,  vcfg.patch_size,
    };
    const std::array<uint64_t, 1> hidden_1d{vcfg.hidden_size};
    const std::array<uint64_t, 2> pos_shape{vcfg.num_position_embeddings, vcfg.hidden_size};

    if (auto r = append_bf16_checked_tensor(ckpt, "model.visual.patch_embed.proj.weight",
                                            std::format("{}patch_embed.proj.weight", src_prefix),
                                            patch_w_shape, sink);
        !r.ok()) {
        return r;
    }
    if (auto r = append_bf16_checked_tensor(ckpt, "model.visual.patch_embed.proj.bias",
                                            std::format("{}patch_embed.proj.bias", src_prefix),
                                            hidden_1d, sink);
        !r.ok()) {
        return r;
    }
    return append_bf16_checked_tensor(ckpt, "model.visual.pos_embed.weight",
                                      std::format("{}pos_embed.weight", src_prefix), pos_shape,
                                      sink);
}

Result<bool> plan_qwen4_vision_block(const SafetensorsCheckpoint& ckpt, std::string_view src_prefix,
                                     const Qwen4VisionConfig& vcfg, uint32_t block_idx,
                                     VisionPlan& vis) {
    uint64_t qkv_rows = 0ULL;
    if (!checked_mul_u64(vcfg.hidden_size, 3ULL, qkv_rows)) {
        return Result<bool>::failure("qwen4 vision block qkv dimension overflow");
    }

    const SectionTensorSink sink{
        .section = kSectionVision,
        .cursor = &vis.section_size,
        .tensors = &vis.tensors,
    };
    const auto layer_i32 = static_cast<int32_t>(block_idx);
    const std::string dst_p = std::format("model.visual.blocks.{}.", block_idx);
    const std::string src_p = std::format("{}blocks.{}.", src_prefix, block_idx);

    const std::array<uint64_t, 1> hidden_1d{vcfg.hidden_size};
    const std::array<uint64_t, 2> qkv_w{qkv_rows, vcfg.hidden_size};
    const std::array<uint64_t, 1> qkv_b{qkv_rows};
    const std::array<uint64_t, 2> proj_w{vcfg.hidden_size, vcfg.hidden_size};
    const std::array<uint64_t, 2> fc1_w{vcfg.intermediate_size, vcfg.hidden_size};
    const std::array<uint64_t, 1> fc1_b{vcfg.intermediate_size};
    const std::array<uint64_t, 2> fc2_w{vcfg.hidden_size, vcfg.intermediate_size};

    const std::array<std::pair<std::string_view, std::span<const uint64_t>>, 12> kSpecs{
        {
            {"norm1.weight", hidden_1d},
            {"norm1.bias", hidden_1d},
            {"attn.qkv.weight", qkv_w},
            {"attn.qkv.bias", qkv_b},
            {"attn.proj.weight", proj_w},
            {"attn.proj.bias", hidden_1d},
            {"norm2.weight", hidden_1d},
            {"norm2.bias", hidden_1d},
            {"mlp.linear_fc1.weight", fc1_w},
            {"mlp.linear_fc1.bias", fc1_b},
            {"mlp.linear_fc2.weight", fc2_w},
            {"mlp.linear_fc2.bias", hidden_1d},
        },
    };
    for (const auto& [suffix, shape] : kSpecs) {
        if (auto r =
                append_bf16_checked_tensor(ckpt, dst_p + std::string(suffix),
                                           src_p + std::string(suffix), shape, sink, layer_i32);
            !r.ok()) {
            return r;
        }
    }
    return Result<bool>::success(true);
}

Result<bool> plan_qwen4_vision_merger(const SafetensorsCheckpoint& ckpt,
                                      std::string_view src_prefix, const Qwen4VisionConfig& vcfg,
                                      VisionPlan& vis) {
    uint64_t merge_area = 0ULL;
    uint64_t merged_hidden = 0ULL;
    if (!checked_mul_u64(vcfg.spatial_merge_size, vcfg.spatial_merge_size, merge_area) ||
        !checked_mul_u64(vcfg.hidden_size, merge_area, merged_hidden)) {
        return Result<bool>::failure("qwen4 vision merger dimension overflow");
    }

    const SectionTensorSink sink{
        .section = kSectionVision,
        .cursor = &vis.section_size,
        .tensors = &vis.tensors,
    };
    const std::string src_p = std::format("{}merger.", src_prefix);
    const std::array<uint64_t, 1> hidden_1d{vcfg.hidden_size};
    const std::array<uint64_t, 2> fc1_w{merged_hidden, merged_hidden};
    const std::array<uint64_t, 1> fc1_b{merged_hidden};
    const std::array<uint64_t, 2> fc2_w{vcfg.out_hidden_size, merged_hidden};
    const std::array<uint64_t, 1> fc2_b{vcfg.out_hidden_size};

    const std::array<std::pair<std::string_view, std::span<const uint64_t>>, 6> kSpecs{
        {
            {"norm.weight", hidden_1d},
            {"norm.bias", hidden_1d},
            {"linear_fc1.weight", fc1_w},
            {"linear_fc1.bias", fc1_b},
            {"linear_fc2.weight", fc2_w},
            {"linear_fc2.bias", fc2_b},
        },
    };
    for (const auto& [suffix, shape] : kSpecs) {
        if (auto r = append_bf16_checked_tensor(ckpt, "model.visual.merger." + std::string(suffix),
                                                src_p + std::string(suffix), shape, sink);
            !r.ok()) {
            return r;
        }
    }
    return Result<bool>::success(true);
}

Result<std::optional<VisionPlan>> plan_optional_qwen4_vision(const ConvertOptions& options,
                                                             const SafetensorsCheckpoint& ckpt,
                                                             const Qwen4Config& text_cfg,
                                                             const nlohmann::json& hf_config) {
    auto src_prefix_res = detect_qwen4_vision_src_prefix(ckpt);
    if (!src_prefix_res.ok()) {
        return Result<std::optional<VisionPlan>>::failure(std::move(src_prefix_res.error));
    }
    const std::optional<std::string_view> src_prefix = *src_prefix_res.value;

    const auto vis_it = hf_config.find("vision_config");
    if (!src_prefix.has_value()) {
        if (vis_it != hf_config.end() && !vis_it->is_null() && !vis_it->is_object()) {
            return Result<std::optional<VisionPlan>>::failure(
                "qwen4 config.json vision_config must be a JSON object");
        }
        return Result<std::optional<VisionPlan>>::success(std::nullopt);
    }
    if (vis_it == hf_config.end() || !vis_it->is_object()) {
        return Result<std::optional<VisionPlan>>::failure(
            "qwen4 checkpoint contains visual tensors but config.json is missing a valid "
            "vision_config object");
    }

    auto vcfg_res =
        parse_qwen4_vision_config(hf_config, *vis_it, options.input_dir, text_cfg.hidden_size);
    if (!vcfg_res.ok()) {
        return Result<std::optional<VisionPlan>>::failure(std::move(vcfg_res.error));
    }
    const Qwen4VisionConfig& vcfg = *vcfg_res.value;

    VisionPlan vis;
    vis.tensors.reserve(3U + (static_cast<size_t>(vcfg.num_layers) * 12U) + 6U);

    if (auto r = plan_qwen4_vision_non_layer(ckpt, *src_prefix, vcfg, vis); !r.ok()) {
        return Result<std::optional<VisionPlan>>::failure(std::move(r.error));
    }
    uint64_t non_layer_bytes = 0ULL;
    if (!checked_round_up_u64(vis.section_size, kWarpPlaneAlign, non_layer_bytes)) {
        return Result<std::optional<VisionPlan>>::failure(
            "qwen4 vision section non_layer_bytes overflow");
    }
    vis.section_size = non_layer_bytes;

    std::vector<uint64_t> layer_offsets;
    std::vector<uint64_t> layer_sizes;
    layer_offsets.reserve(vcfg.num_layers);
    layer_sizes.reserve(vcfg.num_layers);
    uint64_t max_layer_bytes = 0ULL;

    for (uint32_t l = 0U; l < vcfg.num_layers; ++l) {
        const uint64_t layer_start = vis.section_size;
        if (auto r = plan_qwen4_vision_block(ckpt, *src_prefix, vcfg, l, vis); !r.ok()) {
            return Result<std::optional<VisionPlan>>::failure(std::move(r.error));
        }
        uint64_t layer_end = 0ULL;
        if (!checked_round_up_u64(vis.section_size, kWarpPlaneAlign, layer_end)) {
            return Result<std::optional<VisionPlan>>::failure(
                "qwen4 vision block alignment overflow");
        }
        vis.section_size = layer_end;
        const uint64_t layer_size = layer_end - layer_start;
        layer_offsets.push_back(layer_start);
        layer_sizes.push_back(layer_size);
        max_layer_bytes = std::max(max_layer_bytes, layer_size);
    }

    const uint64_t merger_offset = vis.section_size;
    if (auto r = plan_qwen4_vision_merger(ckpt, *src_prefix, vcfg, vis); !r.ok()) {
        return Result<std::optional<VisionPlan>>::failure(std::move(r.error));
    }
    uint64_t merger_end = 0ULL;
    if (!checked_round_up_u64(vis.section_size, kWarpPlaneAlign, merger_end)) {
        return Result<std::optional<VisionPlan>>::failure("qwen4 vision merger alignment overflow");
    }
    vis.section_size = merger_end;
    const uint64_t merger_bytes = merger_end - merger_offset;

    const uint32_t encoder_borrow_pages =
        compute_qwen_vit_borrow_pages(vcfg, non_layer_bytes, max_layer_bytes, merger_bytes);

    vis.vision_meta = nlohmann::json{
        {"vision_arch", "qwen_vit"},
        {"num_layers", vcfg.num_layers},
        {"hidden_size", vcfg.hidden_size},
        {"num_heads", vcfg.num_heads},
        {"head_dim", vcfg.head_dim},
        {"intermediate_size", vcfg.intermediate_size},
        {"out_hidden_size", vcfg.out_hidden_size},
        {"in_channels", vcfg.in_channels},
        {"patch_size", vcfg.patch_size},
        {"spatial_merge_size", vcfg.spatial_merge_size},
        {"temporal_patch_size", vcfg.temporal_patch_size},
        {"num_position_embeddings", vcfg.num_position_embeddings},
        {"rope_theta", vcfg.rope_theta},
        {"shortest_edge", vcfg.shortest_edge},
        {"longest_edge", vcfg.longest_edge},
        {"vision_start_token_id", vcfg.vision_start_token_id},
        {"vision_end_token_id", vcfg.vision_end_token_id},
        {"image_token_id", vcfg.image_token_id},
        {"non_layer_bytes", non_layer_bytes},
        {"max_layer_bytes", max_layer_bytes},
        {"merger_offset", merger_offset},
        {"merger_bytes", merger_bytes},
        {"layer_offsets", std::move(layer_offsets)},
        {"layer_sizes", std::move(layer_sizes)},
        {"encoder_borrow_pages", encoder_borrow_pages},
    };
    return Result<std::optional<VisionPlan>>::success(std::move(vis));
}

Result<bool> plan_qwen4_layer(const SafetensorsCheckpoint& ckpt, const ConvertOptions& options,
                              const Qwen4Config& cfg, std::string_view src_root, uint32_t i,
                              LayoutPlan& plan, MoePlan& moe_plan) {
    const auto layer_i32 = static_cast<int32_t>(i);
    const std::string dst_prefix = std::format("model.language_model.layers.{}.", i);
    const std::string src_prefix = std::format("{}layers.{}.", src_root, i);

    if (std::ranges::find(cfg.ple.ple_layer_ids, i + 1U) != cfg.ple.ple_layer_ids.end()) {
        if (auto r = plan_qwen4_ple_layer_dense(ckpt, cfg, dst_prefix, src_prefix, layer_i32, plan);
            !r.ok()) {
            return r;
        }
        auto ple_res = plan_qwen4_ple_embedding_table(ckpt, cfg.ple, src_prefix);
        if (!ple_res.ok()) {
            return Result<bool>::failure(std::move(ple_res.error));
        }
        plan.ple_plan = std::move(*ple_res.value);
    }

    if (auto r = plan_qwen4_hc_block(ckpt, dst_prefix, src_prefix, "attn_hyper_connection", true,
                                     plan, layer_i32);
        !r.ok()) {
        return r;
    }

    if (auto attn_res = (cfg.layer_types[i] == "linear_attention")
                            ? plan_qwen4_gdn_attn(ckpt, dst_prefix, src_prefix, layer_i32, plan)
                            : plan_qwen4_qsa_attn(ckpt, dst_prefix, src_prefix, layer_i32, plan);
        !attn_res.ok()) {
        return attn_res;
    }

    if (auto r = plan_qwen4_hc_block(ckpt, dst_prefix, src_prefix, "mlp_hyper_connection", true,
                                     plan, layer_i32);
        !r.ok()) {
        return r;
    }

    if (auto r = plan_qwen4_shared_mlp_and_router(ckpt, options, dst_prefix, src_prefix, layer_i32,
                                                  plan);
        !r.ok()) {
        return r;
    }

    auto exp_res = validate_qwen4_moe_layer_experts(ckpt, cfg, i, src_prefix);
    if (!exp_res.ok()) {
        return Result<bool>::failure(std::move(exp_res.error));
    }
    moe_plan.layers.push_back(std::move(*exp_res.value));
    return Result<bool>::success(true);
}

} // namespace

Result<LayoutPlan> plan_qwen4(const ConvertOptions& options, const SafetensorsCheckpoint& ckpt,
                              CommonMetaInputs& meta_inputs) {
    auto cfg_res = parse_qwen4_config(meta_inputs.hf_config);
    if (!cfg_res.ok()) {
        return Result<LayoutPlan>::failure(std::move(cfg_res.error));
    }
    const Qwen4Config& cfg = *cfg_res.value;

    auto prefix_res = detect_qwen4_src_prefix(ckpt);
    if (!prefix_res.ok()) {
        return Result<LayoutPlan>::failure(std::move(prefix_res.error));
    }
    const std::string_view src_root = *prefix_res.value;

    auto moe_plan_res = init_moe_plan(options, MoeBlobLayoutSpec{
                                                   .codec = WarpCodec::NVFP4_PLANES,
                                                   .activation = MoeActivation::SwiGlu,
                                                   .router_policy = MoeRouterPolicy::SoftmaxTopK,
                                                   .num_layers = cfg.num_hidden_layers,
                                                   .num_experts = cfg.num_experts,
                                                   .top_k = cfg.num_experts_per_tok,
                                                   .hidden_size = cfg.hidden_size,
                                                   .intermediate_size = cfg.moe_intermediate_size,
                                                   .norm_topk_prob = cfg.norm_topk_prob,
                                               });
    if (!moe_plan_res.ok()) {
        return Result<LayoutPlan>::failure(std::move(moe_plan_res.error));
    }
    MoePlan& moe_plan = *moe_plan_res.value;

    populate_qwen4_meta_inputs(options, cfg, meta_inputs);

    LayoutPlan plan;
    auto embed_res = plan_qwen4_embeddings(ckpt, options, cfg, src_root, plan);
    if (!embed_res.ok()) {
        return Result<LayoutPlan>::failure(std::move(embed_res.error));
    }
    plan.embed_plan = std::move(*embed_res.value);
    plan.dense_plan.reserve(static_cast<size_t>((cfg.num_hidden_layers * 24ULL) + 16ULL));

    for (uint32_t i = 0U; i < cfg.num_hidden_layers; ++i) {
        if (auto r = plan_qwen4_layer(ckpt, options, cfg, src_root, i, plan, moe_plan); !r.ok()) {
            return Result<LayoutPlan>::failure(std::move(r.error));
        }
    }

    if (!plan.ple_plan.has_value()) {
        return Result<LayoutPlan>::failure("qwen4 checkpoint missing planned PLE table");
    }
    if (auto r = plan_qwen4_tail(ckpt, cfg, src_root, plan); !r.ok()) {
        return Result<LayoutPlan>::failure(std::move(r.error));
    }

    auto vis_res = plan_optional_qwen4_vision(options, ckpt, cfg, meta_inputs.hf_config);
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
