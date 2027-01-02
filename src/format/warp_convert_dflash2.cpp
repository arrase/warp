#include "warp_convert_internal.hpp"

#include "format_internal.hpp"
#include "json_parse.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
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

constexpr std::string_view kDefaultDflash2Repo = "RadixArk/Qwen4-35B-A3B-Dflash2";
constexpr std::string_view kDefaultDflash2Revision = "local";
constexpr std::string_view kDflash2TensorPrefix = "drafter.dflash2.";
constexpr double kDefaultDflash2RmsEps = 1.0e-6;
constexpr uint32_t kDflash2BlockSize = 8U;
constexpr uint32_t kDflash2ConvKernelSize = 2U;
constexpr uint32_t kDflash2ConvGroupSize = 16U;
constexpr uint32_t kDflash2SelectorTopK = 16U;

struct Dflash2TargetGeom {
    uint32_t num_hidden_layers = 0U;
    uint32_t hidden_size = 0U;
    uint32_t vocab_size = 0U;
};

struct Dflash2Config {
    uint32_t num_layers = 0U;
    uint32_t hidden_size = 0U;
    uint32_t intermediate_size = 0U;
    uint32_t vocab_size = 0U;
    uint32_t num_heads = 0U;
    uint32_t num_kv_heads = 0U;
    uint32_t head_dim = 0U;
    uint32_t sliding_window = 0U;
    uint32_t block_size = kDflash2BlockSize;
    uint32_t conv_kernel_size = kDflash2ConvKernelSize;
    uint32_t conv_group_size = kDflash2ConvGroupSize;
    uint32_t selector_rank = 0U;
    uint32_t selector_top_k = kDflash2SelectorTopK;
    uint32_t mask_token_id = 0U;
    bool is_causal = true;
    bool use_gemma_norm = false;
    double rms_norm_eps = kDefaultDflash2RmsEps;
    double rope_theta = 0.0;
    double partial_rotary_factor = 1.0;
    std::vector<uint32_t> target_layer_ids;
};

Result<Dflash2TargetGeom> parse_dflash2_target_geom(const nlohmann::json& hf_config) {
    auto tc_res = resolve_text_config(hf_config);
    if (!tc_res.ok()) {
        return Result<Dflash2TargetGeom>::failure(std::move(tc_res.error));
    }
    const nlohmann::json& tc = **tc_res.value;

    Dflash2TargetGeom out;
    if (!read_pos_u32(tc, "num_hidden_layers", out.num_hidden_layers) ||
        !read_pos_u32(tc, "hidden_size", out.hidden_size) ||
        !read_pos_u32(tc, "vocab_size", out.vocab_size)) {
        return Result<Dflash2TargetGeom>::failure(
            "target qwen4 config.json missing required num_hidden_layers/hidden_size/vocab_size");
    }
    if (out.num_hidden_layers < 2U) {
        return Result<Dflash2TargetGeom>::failure(
            "target qwen4 num_hidden_layers must be >= 2 for DFlash 2 layer taps");
    }
    return Result<Dflash2TargetGeom>::success(out);
}

Result<bool> validate_dflash2_architectures(const nlohmann::json& cfg) {
    const auto arch_it = cfg.find("architectures");
    if (arch_it == cfg.end() || !arch_it->is_array()) {
        return Result<bool>::failure(
            "DFlash 2 config.json missing required architectures array containing "
            "'DFlash2DraftModel'");
    }
    if (const bool matched = std::ranges::any_of(*arch_it,
                                                 [](const nlohmann::json& item) {
                                                     return item.is_string() &&
                                                            item.get_ref<const std::string&>() ==
                                                                "DFlash2DraftModel";
                                                 });
        !matched) {
        return Result<bool>::failure(
            "DFlash 2 config.json architectures must contain 'DFlash2DraftModel'");
    }
    return Result<bool>::success(true);
}

Result<std::optional<double>> read_optional_dflash2_pos_f64(const nlohmann::json& obj,
                                                            std::string_view key,
                                                            std::string_view label) {
    if (const auto it = obj.find(key); it == obj.end() || it->is_null()) {
        return Result<std::optional<double>>::success(std::nullopt);
    }
    double val = 0.0;
    if (!read_pos_f64(obj, key, val)) {
        return Result<std::optional<double>>::failure(
            std::format("DFlash 2 config.json {} must be a finite positive number", label));
    }
    return Result<std::optional<double>>::success(val);
}

Result<bool> parse_dflash2_rope_params(const nlohmann::json& cfg, double& out_theta,
                                       double& out_partial_rotary) {
    const nlohmann::json* rope_params = nullptr;
    if (const auto rp_it = cfg.find("rope_parameters"); rp_it != cfg.end() && !rp_it->is_null()) {
        if (!rp_it->is_object()) {
            return Result<bool>::failure("DFlash 2 config.json rope_parameters must be an object");
        }
        rope_params = std::to_address(rp_it);
    }

    auto top_theta = read_optional_dflash2_pos_f64(cfg, "rope_theta", "rope_theta");
    if (!top_theta.ok()) {
        return Result<bool>::failure(std::move(top_theta.error));
    }

    std::optional<double> nested_theta;
    if (rope_params != nullptr) {
        auto res =
            read_optional_dflash2_pos_f64(*rope_params, "rope_theta", "rope_parameters.rope_theta");
        if (!res.ok()) {
            return Result<bool>::failure(std::move(res.error));
        }
        nested_theta = *res.value;
    }

    if (top_theta.value->has_value() && nested_theta.has_value() &&
        std::fabs(**top_theta.value - *nested_theta) >
            1.0e-6 * std::max(**top_theta.value, *nested_theta)) {
        return Result<bool>::failure(
            "DFlash 2 config.json rope_theta disagrees with rope_parameters.rope_theta");
    }
    if (!top_theta.value->has_value() && !nested_theta.has_value()) {
        return Result<bool>::failure(
            "DFlash 2 config.json missing required rope_theta (or rope_parameters.rope_theta)");
    }
    out_theta = top_theta.value->value_or(nested_theta.value_or(0.0));

    auto top_prf =
        read_optional_dflash2_pos_f64(cfg, "partial_rotary_factor", "partial_rotary_factor");
    if (!top_prf.ok()) {
        return Result<bool>::failure(std::move(top_prf.error));
    }
    std::optional<double> prf = *top_prf.value;
    if (!prf.has_value() && rope_params != nullptr) {
        auto res = read_optional_dflash2_pos_f64(*rope_params, "partial_rotary_factor",
                                                 "rope_parameters.partial_rotary_factor");
        if (!res.ok()) {
            return Result<bool>::failure(std::move(res.error));
        }
        prf = *res.value;
    }
    out_partial_rotary = prf.value_or(1.0);
    if (out_partial_rotary != 1.0) {
        return Result<bool>::failure(std::format(
            "DFlash 2 requires full-head 1D NeoX RoPE (partial_rotary_factor == 1.0, got {})",
            out_partial_rotary));
    }
    return Result<bool>::success(true);
}

Result<bool> parse_dflash2_target_layer_ids(const nlohmann::json& df_cfg,
                                            uint32_t target_num_layers,
                                            std::vector<uint32_t>& out_ids) {
    const auto ids_it = df_cfg.find("target_layer_ids");
    if (ids_it == df_cfg.end() || !ids_it->is_array() || ids_it->empty()) {
        return Result<bool>::failure(
            "DFlash 2 dflash_config missing required non-empty target_layer_ids array");
    }

    out_ids.clear();
    out_ids.reserve(ids_it->size());
    const uint32_t max_exclusive = target_num_layers - 1U;
    for (size_t i = 0U; i < ids_it->size(); ++i) {
        uint64_t raw = 0ULL;
        if (!parse_u64((*ids_it)[i], raw) || raw >= max_exclusive) {
            return Result<bool>::failure(std::format(
                "DFlash 2 target_layer_ids[{}] must be an integer in [0, {}) (target has {} "
                "layers)",
                i, max_exclusive, target_num_layers));
        }
        const auto id = static_cast<uint32_t>(raw);
        if (!out_ids.empty() && id <= out_ids.back()) {
            return Result<bool>::failure(
                "DFlash 2 dflash_config.target_layer_ids must be strictly ascending");
        }
        out_ids.push_back(id);
    }
    return Result<bool>::success(true);
}

Result<bool> parse_dflash2_subconfig(const nlohmann::json& cfg, const Dflash2TargetGeom& target,
                                     Dflash2Config& out) {
    const auto df_it = cfg.find("dflash_config");
    if (df_it == cfg.end() || !df_it->is_object()) {
        return Result<bool>::failure("DFlash 2 config.json missing required dflash_config object");
    }
    const nlohmann::json& df = *df_it;

    uint32_t sub_block_size = 0U;
    const bool has_sub_bs = read_pos_u32(df, "block_size", sub_block_size);
    uint32_t top_block_size = 0U;
    const bool has_top_bs = read_pos_u32(cfg, "block_size", top_block_size);
    if (!has_sub_bs && !has_top_bs) {
        return Result<bool>::failure("DFlash 2 config.json missing positive integer block_size");
    }
    if (has_sub_bs && has_top_bs && sub_block_size != top_block_size) {
        return Result<bool>::failure(
            "DFlash 2 config.json top-level block_size disagrees with dflash_config.block_size");
    }
    out.block_size = has_sub_bs ? sub_block_size : top_block_size;
    if (out.block_size != kDflash2BlockSize) {
        return Result<bool>::failure(std::format("DFlash 2 requires block_size == {} (got {})",
                                                 kDflash2BlockSize, out.block_size));
    }

    if (!read_pos_u32(df, "conv_kernel_size", out.conv_kernel_size) ||
        out.conv_kernel_size != kDflash2ConvKernelSize) {
        return Result<bool>::failure(std::format(
            "DFlash 2 requires dflash_config.conv_kernel_size == {}", kDflash2ConvKernelSize));
    }
    if (!read_pos_u32(df, "conv_group_size", out.conv_group_size) ||
        out.conv_group_size != kDflash2ConvGroupSize ||
        (out.hidden_size % out.conv_group_size) != 0U) {
        return Result<bool>::failure(
            std::format("DFlash 2 requires dflash_config.conv_group_size == {} dividing "
                        "hidden_size ({})",
                        kDflash2ConvGroupSize, out.hidden_size));
    }
    if (!read_pos_u32(df, "selector_rank", out.selector_rank)) {
        return Result<bool>::failure(
            "DFlash 2 dflash_config missing valid positive integer selector_rank");
    }
    if (!read_pos_u32(df, "selector_top_k", out.selector_top_k) ||
        out.selector_top_k != kDflash2SelectorTopK) {
        return Result<bool>::failure(std::format(
            "DFlash 2 requires dflash_config.selector_top_k == {}", kDflash2SelectorTopK));
    }
    if (!read_non_neg_u32(df, "mask_token_id", out.mask_token_id) ||
        out.mask_token_id >= out.vocab_size) {
        return Result<bool>::failure(
            std::format("DFlash 2 dflash_config.mask_token_id must be in [0, {})", out.vocab_size));
    }

    if (const auto om_it = df.find("output_multiplier"); om_it != df.end() && !om_it->is_null()) {
        double mult = 0.0;
        if (!read_pos_f64(df, "output_multiplier", mult) || mult != 1.0) {
            return Result<bool>::failure(
                "DFlash 2 requires dflash_config.output_multiplier == 1.0");
        }
    }
    if (const auto sc_it = df.find("final_logit_softcapping");
        sc_it != df.end() && !sc_it->is_null() &&
        (sc_it->is_boolean() || !sc_it->is_number() || sc_it->get<double>() != 0.0)) {
        return Result<bool>::failure(
            "DFlash 2 requires dflash_config.final_logit_softcapping to be null or 0");
    }

    return parse_dflash2_target_layer_ids(df, target.num_hidden_layers, out.target_layer_ids);
}

Result<bool> parse_dflash2_core_dims(const nlohmann::json& cfg, const Dflash2TargetGeom& target,
                                     Dflash2Config& out) {
    if (!read_pos_u32(cfg, "num_hidden_layers", out.num_layers) ||
        out.num_layers > kMaxHiddenLayers || !read_pos_u32(cfg, "hidden_size", out.hidden_size) ||
        !read_pos_u32(cfg, "intermediate_size", out.intermediate_size) ||
        !read_pos_u32(cfg, "vocab_size", out.vocab_size) ||
        !read_pos_u32(cfg, "num_attention_heads", out.num_heads) ||
        !read_pos_u32(cfg, "num_key_value_heads", out.num_kv_heads) ||
        !read_pos_u32(cfg, "head_dim", out.head_dim) ||
        !read_pos_u32(cfg, "sliding_window", out.sliding_window)) {
        return Result<bool>::failure(
            "DFlash 2 config.json missing required positive integer geometry fields");
    }
    if (out.hidden_size != target.hidden_size) {
        return Result<bool>::failure(
            std::format("DFlash 2 hidden_size ({}) does not match target hidden_size ({})",
                        out.hidden_size, target.hidden_size));
    }
    if (out.vocab_size != target.vocab_size) {
        return Result<bool>::failure(
            std::format("DFlash 2 vocab_size ({}) does not match target vocab_size ({})",
                        out.vocab_size, target.vocab_size));
    }
    if (const auto dv_it = cfg.find("draft_vocab_size"); dv_it != cfg.end() && !dv_it->is_null()) {
        uint32_t draft_vocab = 0U;
        if (!read_pos_u32(cfg, "draft_vocab_size", draft_vocab) || draft_vocab != out.vocab_size) {
            return Result<bool>::failure(
                "DFlash 2 config.json draft_vocab_size must match vocab_size");
        }
    }
    if (uint64_t q_dim = 0ULL; (out.num_heads % out.num_kv_heads) != 0U ||
                               !checked_mul_u64(out.num_heads, out.head_dim, q_dim) ||
                               q_dim != out.hidden_size) {
        return Result<bool>::failure(
            "DFlash 2 config.json requires num_attention_heads % num_key_value_heads == 0 and "
            "num_attention_heads * head_dim == hidden_size");
    }
    return Result<bool>::success(true);
}

Result<Dflash2Config> parse_dflash2_config(const nlohmann::json& cfg,
                                           const Dflash2TargetGeom& target) {
    if (!cfg.is_object()) {
        return Result<Dflash2Config>::failure("DFlash 2 config.json root must be a JSON object");
    }
    if (auto r = validate_dflash2_architectures(cfg); !r.ok()) {
        return Result<Dflash2Config>::failure(std::move(r.error));
    }

    Dflash2Config out;
    if (auto r = parse_dflash2_core_dims(cfg, target, out); !r.ok()) {
        return Result<Dflash2Config>::failure(std::move(r.error));
    }

    auto causal_res = parse_optional_json_bool(cfg, "is_causal");
    if (!causal_res.ok() || !causal_res.value->has_value()) {
        return Result<Dflash2Config>::failure(
            "DFlash 2 config.json missing required boolean is_causal");
    }
    out.is_causal = **causal_res.value;

    auto gemma_norm_res = parse_optional_json_bool(cfg, "use_gemma_norm");
    if (!gemma_norm_res.ok()) {
        return Result<Dflash2Config>::failure("DFlash 2 " + gemma_norm_res.error);
    }
    out.use_gemma_norm = gemma_norm_res.value->value_or(false);
    if (out.use_gemma_norm) {
        return Result<Dflash2Config>::failure("DFlash 2 use_gemma_norm=true is not supported");
    }

    auto has_emb_res = parse_optional_json_bool(cfg, "has_embed_tokens");
    if (!has_emb_res.ok()) {
        return Result<Dflash2Config>::failure("DFlash 2 " + has_emb_res.error);
    }
    if (has_emb_res.value->value_or(false)) {
        return Result<Dflash2Config>::failure("DFlash 2 has_embed_tokens=true is not supported");
    }

    if (const auto act_it = cfg.find("hidden_act");
        act_it != cfg.end() && !act_it->is_null() &&
        (!act_it->is_string() || act_it->get_ref<const std::string&>() != "silu")) {
        return Result<Dflash2Config>::failure("DFlash 2 config.json hidden_act must be 'silu'");
    }

    if (const auto eps_it = cfg.find("rms_norm_eps");
        eps_it != cfg.end() && !eps_it->is_null() &&
        !read_pos_f64(cfg, "rms_norm_eps", out.rms_norm_eps)) {
        return Result<Dflash2Config>::failure(
            "DFlash 2 config.json rms_norm_eps must be a finite positive number");
    }

    auto lt_res = parse_layer_types(cfg, out.num_layers);
    if (!lt_res.ok()) {
        return Result<Dflash2Config>::failure("DFlash 2 " + lt_res.error);
    }
    for (size_t i = 0U; i < lt_res.value->size(); ++i) {
        if ((*lt_res.value)[i] != "sliding_attention") {
            return Result<Dflash2Config>::failure(
                std::format("DFlash 2 layer_types[{}] must be 'sliding_attention' (got '{}')", i,
                            (*lt_res.value)[i]));
        }
    }

    if (auto r = parse_dflash2_rope_params(cfg, out.rope_theta, out.partial_rotary_factor);
        !r.ok()) {
        return Result<Dflash2Config>::failure(std::move(r.error));
    }
    if (auto r = parse_dflash2_subconfig(cfg, target, out); !r.ok()) {
        return Result<Dflash2Config>::failure(std::move(r.error));
    }
    return Result<Dflash2Config>::success(std::move(out));
}

Result<std::string_view> detect_dflash2_src_prefix(const SafetensorsCheckpoint& ckpt) {
    if (ckpt.contains("fc.weight")) {
        return Result<std::string_view>::success("");
    }
    if (ckpt.contains("model.fc.weight")) {
        return Result<std::string_view>::success("model.");
    }
    return Result<std::string_view>::failure(
        "missing required DFlash 2 tensor 'fc.weight' (or 'model.fc.weight')");
}

bool is_ascii_space(char c) noexcept {
    return std::isspace(static_cast<unsigned char>(c)) != 0;
}

bool is_ascii_ident(char c) noexcept {
    const auto uc = static_cast<unsigned char>(c);
    return std::isalnum(uc) != 0 || c == '_';
}

bool is_ascii_digit(char c) noexcept {
    return std::isdigit(static_cast<unsigned char>(c)) != 0;
}

Result<bool> validate_n_vocab_at(std::string_view comment, size_t val_start, uint32_t vocab_size) {
    size_t val_end = val_start;
    while (val_end < comment.size() && is_ascii_digit(comment[val_end])) {
        ++val_end;
    }
    const bool bad_boundary = val_end < comment.size() && is_ascii_ident(comment[val_end]);
    const std::string_view val_sv = comment.substr(val_start, val_end - val_start);
    uint64_t parsed = 0ULL;
    bool parse_ok = !val_sv.empty() && !bad_boundary;
    if (parse_ok) {
        const auto [ptr, ec] =
            std::from_chars(val_sv.data(), val_sv.data() + val_sv.size(), parsed);
        parse_ok = (ec == std::errc{}) && (ptr == val_sv.data() + val_sv.size());
    }
    if (!parse_ok) {
        size_t token_end = val_end;
        while (token_end < comment.size() && !is_ascii_space(comment[token_end])) {
            ++token_end;
        }
        return Result<bool>::failure(
            std::format("malformed 'n_vocab=' header in drafter_vocab file: '{}'",
                        comment.substr(val_start, token_end - val_start)));
    }
    if (parsed != vocab_size) {
        return Result<bool>::failure(std::format(
            "drafter_vocab 'n_vocab={}' does not match model vocab_size ({})", parsed, vocab_size));
    }
    return Result<bool>::success(true);
}

Result<bool> validate_vocab_comment_n_vocab(std::string_view comment, uint32_t vocab_size) {
    constexpr std::string_view kKey = "n_vocab=";
    for (size_t pos = comment.find(kKey); pos != std::string_view::npos;
         pos = comment.find(kKey, pos + kKey.size())) {
        if (pos > 0U && is_ascii_ident(comment[pos - 1U])) {
            continue;
        }
        if (auto r = validate_n_vocab_at(comment, pos + kKey.size(), vocab_size); !r.ok()) {
            return r;
        }
    }
    return Result<bool>::success(true);
}

Result<bool> parse_vocab_shortlist_line(std::string_view line, std::string_view path,
                                        uint32_t vocab_size, std::vector<uint32_t>& ids) {
    if (const size_t hash = line.find('#'); hash != std::string_view::npos) {
        if (auto chk = validate_vocab_comment_n_vocab(line.substr(hash + 1U), vocab_size);
            !chk.ok()) {
            return chk;
        }
        line = line.substr(0U, hash);
    }

    size_t pos = 0U;
    while (pos < line.size()) {
        while (pos < line.size() && is_ascii_space(line[pos])) {
            ++pos;
        }
        if (pos >= line.size()) {
            break;
        }
        const size_t tok_start = pos;
        while (pos < line.size() && !is_ascii_space(line[pos])) {
            ++pos;
        }
        const std::string_view tok = line.substr(tok_start, pos - tok_start);
        uint64_t raw_id = 0ULL;
        if (const auto [ptr, ec] = std::from_chars(tok.data(), tok.data() + tok.size(), raw_id);
            ec != std::errc{} || ptr != tok.data() + tok.size()) {
            return Result<bool>::failure(
                std::format("invalid token ID '{}' in drafter_vocab file '{}'", tok, path));
        }
        if (raw_id >= vocab_size) {
            return Result<bool>::failure(
                std::format("drafter_vocab token ID {} out of bounds [0, {})", raw_id, vocab_size));
        }
        ids.push_back(static_cast<uint32_t>(raw_id));
    }
    return Result<bool>::success(true);
}

Result<std::vector<uint32_t>> load_dflash2_shortlist_ids(const ConvertOptions& options,
                                                         uint32_t vocab_size,
                                                         uint32_t min_shortlist_count) {
    if (options.drafter_vocab_path.empty()) {
        const uint32_t count = std::min<uint32_t>(kDflash2DefaultShortlistCount, vocab_size);
        if (count < min_shortlist_count) {
            return Result<std::vector<uint32_t>>::failure(std::format(
                "DFlash 2 default vocab shortlist size ({}) must be >= selector_top_k ({})", count,
                min_shortlist_count));
        }
        std::vector<uint32_t> ids(count);
        for (uint32_t i = 0U; i < count; ++i) {
            ids[i] = i;
        }
        return Result<std::vector<uint32_t>>::success(std::move(ids));
    }

    auto text_res = read_file_text(std::filesystem::path(options.drafter_vocab_path));
    if (!text_res.ok()) {
        return Result<std::vector<uint32_t>>::failure(std::move(text_res.error));
    }
    const std::string_view text = *text_res.value;

    std::vector<uint32_t> ids;
    size_t line_start = 0U;
    while (line_start < text.size()) {
        const size_t nl = text.find('\n', line_start);
        const size_t line_end = (nl == std::string_view::npos) ? text.size() : nl;
        const std::string_view line = text.substr(line_start, line_end - line_start);
        line_start = (nl == std::string_view::npos) ? text.size() : (nl + 1U);
        if (auto r = parse_vocab_shortlist_line(line, options.drafter_vocab_path, vocab_size, ids);
            !r.ok()) {
            return Result<std::vector<uint32_t>>::failure(std::move(r.error));
        }
    }

    if (ids.empty()) {
        return Result<std::vector<uint32_t>>::failure(std::format(
            "drafter_vocab file '{}' contains no token IDs", options.drafter_vocab_path));
    }

    std::ranges::sort(ids);
    if (const auto dup = std::ranges::adjacent_find(ids); dup != ids.end()) {
        return Result<std::vector<uint32_t>>::failure(std::format(
            "duplicate token ID {} in drafter_vocab file '{}'", *dup, options.drafter_vocab_path));
    }
    if (ids.size() < min_shortlist_count) {
        return Result<std::vector<uint32_t>>::failure(std::format(
            "drafter_vocab file '{}' shortlist size ({}) must be >= selector_top_k ({})",
            options.drafter_vocab_path, ids.size(), min_shortlist_count));
    }
    return Result<std::vector<uint32_t>>::success(std::move(ids));
}

Result<std::vector<uint8_t>> pack_dflash2_vocab_section(uint32_t vocab_size,
                                                        std::span<const uint32_t> sorted_ids,
                                                        uint32_t& out_padded_rows) {
    const auto shortlist_count = static_cast<uint32_t>(sorted_ids.size());
    uint64_t total_rows = 0ULL;
    uint64_t padded_u64 = 0ULL;
    if (!checked_add_u64(shortlist_count, kDflash2CtxRingRows, total_rows) ||
        !checked_round_up_u64(total_rows, kDflash2HeadRowAlign, padded_u64) ||
        padded_u64 > std::numeric_limits<uint32_t>::max()) {
        return Result<std::vector<uint8_t>>::failure("DFlash 2 drafter/vocab padded_rows overflow");
    }
    out_padded_rows = static_cast<uint32_t>(padded_u64);

    const Dflash2VocabHeader header{
        .magic = kDflash2VocabMagic,
        .version = kDflash2VocabVersion,
        .vocab_size = vocab_size,
        .shortlist_count = shortlist_count,
        .ctx_ring_rows = kDflash2CtxRingRows,
        .padded_rows = out_padded_rows,
        .reserved = 0U,
    };

    uint64_t payload_bytes = 0ULL;
    uint64_t total_bytes = 0ULL;
    if (!checked_mul_u64(shortlist_count, sizeof(uint32_t), payload_bytes) ||
        !checked_add_u64(sizeof(Dflash2VocabHeader), payload_bytes, total_bytes)) {
        return Result<std::vector<uint8_t>>::failure(
            "DFlash 2 drafter/vocab section size overflow");
    }

    std::vector<uint8_t> blob(static_cast<size_t>(total_bytes));
    std::memcpy(blob.data(), &header, sizeof(Dflash2VocabHeader));
    if (payload_bytes > 0ULL) {
        std::memcpy(blob.data() + sizeof(Dflash2VocabHeader), sorted_ids.data(),
                    static_cast<size_t>(payload_bytes));
    }
    return Result<std::vector<uint8_t>>::success(std::move(blob));
}

struct Dflash2PlanCtx {
    const ConvertOptions* options = nullptr;
    const SafetensorsCheckpoint* ckpt = nullptr;
    DrafterPlan* drafter = nullptr;
    size_t* out_quantized = nullptr;
};

Result<bool> append_dflash2_linear(const Dflash2PlanCtx& ctx, const std::string& dst_name,
                                   const std::vector<SliceSpec>& slices, uint64_t expected_rows,
                                   uint64_t expected_cols) {
    const SafetensorsCheckpoint& ckpt = *ctx.ckpt;
    DrafterPlan& drafter = *ctx.drafter;
    for (const SliceSpec& slice : slices) {
        const TensorInfo* info = ckpt.find(slice.src_name);
        if (info == nullptr) {
            return Result<bool>::failure(
                std::format("missing required DFlash 2 tensor '{}'", slice.src_name));
        }
        if (info->dtype != DType::BF16) {
            return Result<bool>::failure(std::format("DFlash 2 tensor '{}' must be BF16 (got '{}')",
                                                     slice.src_name, dtype_name(info->dtype)));
        }
    }

    // DFlash 2 tensors always use layer_index = -1 so target Qwen4 --calibration-dir shards are
    // never misapplied to DFlash 2 layers.
    auto pt = (ctx.options->dflash2_body_codec == Dflash2BodyCodec::Nvfp4Planes)
                  ? plan_nvfp4_tensor(ckpt, dst_name, slices, drafter.section_size, -1,
                                      kSectionDrafterDflash2)
                  : plan_fp8_tensor(ckpt, dst_name, slices, drafter.section_size, -1,
                                    kSectionDrafterDflash2);
    if (!pt.ok()) {
        return Result<bool>::failure(std::move(pt.error));
    }
    if (pt.value->desc.shape.size() != 2U || pt.value->desc.shape[0] != expected_rows ||
        pt.value->desc.shape[1] != expected_cols) {
        return Result<bool>::failure(std::format("DFlash 2 linear '{}' must have shape [{}, {}]",
                                                 dst_name, expected_rows, expected_cols));
    }
    drafter.tensors.push_back(std::move(*pt.value));
    ++(*ctx.out_quantized);
    return Result<bool>::success(true);
}

Result<bool> plan_dflash2_layer_attention(const Dflash2PlanCtx& ctx, const Dflash2Config& cfg,
                                          const std::string& dst_p, const std::string& src_p,
                                          SectionTensorSink sink) {
    const SafetensorsCheckpoint& ckpt = *ctx.ckpt;
    const uint64_t hidden = cfg.hidden_size;
    const uint64_t q_dim = static_cast<uint64_t>(cfg.num_heads) * cfg.head_dim;
    const uint64_t kv_dim = static_cast<uint64_t>(cfg.num_kv_heads) * cfg.head_dim;
    const uint64_t conv_proj_rows =
        static_cast<uint64_t>(cfg.conv_kernel_size) * 2ULL * (hidden / cfg.conv_group_size);

    const std::array<uint64_t, 1> hidden_1d{hidden};
    const std::array<uint64_t, 1> head_1d{cfg.head_dim};
    const std::array<uint64_t, 3> base_k_3d{2ULL, cfg.conv_kernel_size, hidden};
    const std::array<uint64_t, 2> kproj_2d{conv_proj_rows, hidden};

    if (auto r = append_bf16_checked_tensor(ckpt, dst_p + "input_layernorm.weight",
                                            src_p + "input_layernorm.weight", hidden_1d, sink);
        !r.ok()) {
        return r;
    }
    if (auto r = append_bf16_checked_tensor(ckpt, dst_p + "attention_conv.base_kernel",
                                            src_p + "attention_conv.base_kernel", base_k_3d, sink);
        !r.ok()) {
        return r;
    }
    if (auto r = append_bf16_checked_tensor(ckpt, dst_p + "attention_conv.kernel_projection.weight",
                                            src_p + "attention_conv.kernel_projection.weight",
                                            kproj_2d, sink);
        !r.ok()) {
        return r;
    }

    if (ctx.options->dflash2_fuse_qkv) {
        if (auto r = append_dflash2_linear(
                ctx, dst_p + "self_attn.qkv_proj.weight",
                {
                    {.label = "q_proj", .src_name = src_p + "self_attn.q_proj.weight"},
                    {.label = "k_proj", .src_name = src_p + "self_attn.k_proj.weight"},
                    {.label = "v_proj", .src_name = src_p + "self_attn.v_proj.weight"},
                },
                q_dim + (2ULL * kv_dim), hidden);
            !r.ok()) {
            return r;
        }
    } else {
        if (auto r = append_dflash2_linear(
                ctx, dst_p + "self_attn.q_proj.weight",
                {{.label = "q_proj", .src_name = src_p + "self_attn.q_proj.weight"}}, q_dim,
                hidden);
            !r.ok()) {
            return r;
        }
        if (auto r = append_dflash2_linear(
                ctx, dst_p + "self_attn.k_proj.weight",
                {{.label = "k_proj", .src_name = src_p + "self_attn.k_proj.weight"}}, kv_dim,
                hidden);
            !r.ok()) {
            return r;
        }
        if (auto r = append_dflash2_linear(
                ctx, dst_p + "self_attn.v_proj.weight",
                {{.label = "v_proj", .src_name = src_p + "self_attn.v_proj.weight"}}, kv_dim,
                hidden);
            !r.ok()) {
            return r;
        }
    }

    if (auto r = append_bf16_checked_tensor(ckpt, dst_p + "self_attn.q_norm.weight",
                                            src_p + "self_attn.q_norm.weight", head_1d, sink);
        !r.ok()) {
        return r;
    }
    if (auto r = append_bf16_checked_tensor(ckpt, dst_p + "self_attn.k_norm.weight",
                                            src_p + "self_attn.k_norm.weight", head_1d, sink);
        !r.ok()) {
        return r;
    }
    return append_dflash2_linear(
        ctx, dst_p + "self_attn.o_proj.weight",
        {{.label = "o_proj", .src_name = src_p + "self_attn.o_proj.weight"}}, hidden, q_dim);
}

Result<bool> plan_dflash2_layer_mlp(const Dflash2PlanCtx& ctx, const Dflash2Config& cfg,
                                    const std::string& dst_p, const std::string& src_p,
                                    SectionTensorSink sink) {
    const SafetensorsCheckpoint& ckpt = *ctx.ckpt;
    const uint64_t hidden = cfg.hidden_size;
    const uint64_t inter = cfg.intermediate_size;
    const uint64_t conv_proj_rows =
        static_cast<uint64_t>(cfg.conv_kernel_size) * 2ULL * (hidden / cfg.conv_group_size);

    const std::array<uint64_t, 1> hidden_1d{hidden};
    const std::array<uint64_t, 3> base_k_3d{2ULL, cfg.conv_kernel_size, hidden};
    const std::array<uint64_t, 2> kproj_2d{conv_proj_rows, hidden};

    if (auto r =
            append_bf16_checked_tensor(ckpt, dst_p + "post_attention_layernorm.weight",
                                       src_p + "post_attention_layernorm.weight", hidden_1d, sink);
        !r.ok()) {
        return r;
    }
    if (auto r = append_bf16_checked_tensor(ckpt, dst_p + "mlp_conv.base_kernel",
                                            src_p + "mlp_conv.base_kernel", base_k_3d, sink);
        !r.ok()) {
        return r;
    }
    if (auto r =
            append_bf16_checked_tensor(ckpt, dst_p + "mlp_conv.kernel_projection.weight",
                                       src_p + "mlp_conv.kernel_projection.weight", kproj_2d, sink);
        !r.ok()) {
        return r;
    }

    if (ctx.options->fuse_gate_up) {
        if (auto r = append_dflash2_linear(
                ctx, dst_p + "mlp.gate_up_proj.weight",
                {
                    {.label = "gate_proj", .src_name = src_p + "mlp.gate_proj.weight"},
                    {.label = "up_proj", .src_name = src_p + "mlp.up_proj.weight"},
                },
                inter * 2ULL, hidden);
            !r.ok()) {
            return r;
        }
    } else {
        if (auto r = append_dflash2_linear(
                ctx, dst_p + "mlp.gate_proj.weight",
                {{.label = "gate_proj", .src_name = src_p + "mlp.gate_proj.weight"}}, inter,
                hidden);
            !r.ok()) {
            return r;
        }
        if (auto r = append_dflash2_linear(
                ctx, dst_p + "mlp.up_proj.weight",
                {{.label = "up_proj", .src_name = src_p + "mlp.up_proj.weight"}}, inter, hidden);
            !r.ok()) {
            return r;
        }
    }

    return append_dflash2_linear(
        ctx, dst_p + "mlp.down_proj.weight",
        {{.label = "down_proj", .src_name = src_p + "mlp.down_proj.weight"}}, hidden, inter);
}

Result<bool> plan_dflash2_layer(const Dflash2PlanCtx& ctx, const Dflash2Config& cfg,
                                std::string_view src_root, uint32_t layer_idx) {
    const std::string dst_p = std::format("{}layers.{}.", kDflash2TensorPrefix, layer_idx);
    const std::string src_p = std::format("{}layers.{}.", src_root, layer_idx);
    const SectionTensorSink sink{
        .section = kSectionDrafterDflash2,
        .cursor = &ctx.drafter->section_size,
        .tensors = &ctx.drafter->tensors,
    };

    if (auto r = plan_dflash2_layer_attention(ctx, cfg, dst_p, src_p, sink); !r.ok()) {
        return r;
    }
    return plan_dflash2_layer_mlp(ctx, cfg, dst_p, src_p, sink);
}

struct Dflash2MetaFootprints {
    uint32_t shortlist_count = 0U;
    uint32_t padded_head_rows = 0U;
    uint64_t vram_body_bytes = 0ULL;
    uint64_t pinned_codebook_bytes = 0ULL;
    uint64_t vram_base_codebook_bytes = 0ULL;
    uint64_t vram_slot_ring_bytes = 0ULL;
};

nlohmann::json build_dflash2_meta(const ConvertOptions& options, const Dflash2Config& cfg,
                                  const Dflash2MetaFootprints& fp) {
    std::string detected_repo;
    std::string detected_rev;
    detect_hf_cache_provenance(options.drafter_dir, detected_repo, detected_rev);

    std::string repo = options.drafter_repo;
    if (repo.empty()) {
        repo = detected_repo.empty() ? std::string(kDefaultDflash2Repo) : detected_repo;
    }
    std::string revision = options.drafter_revision;
    if (revision.empty()) {
        revision = detected_rev.empty() ? std::string(kDefaultDflash2Revision) : detected_rev;
    }

    const WarpCodec body_codec = (options.dflash2_body_codec == Dflash2BodyCodec::Nvfp4Planes)
                                     ? WarpCodec::NVFP4_PLANES
                                     : WarpCodec::FP8;

    return nlohmann::json{
        {"type", "dflash2"},
        {"block_size", cfg.block_size},
        {"is_causal", cfg.is_causal},
        {"sliding_window", cfg.sliding_window},
        {"num_layers", cfg.num_layers},
        {"hidden_size", cfg.hidden_size},
        {"vocab_size", cfg.vocab_size},
        {"num_heads", cfg.num_heads},
        {"num_kv_heads", cfg.num_kv_heads},
        {"head_dim", cfg.head_dim},
        {"intermediate_size", cfg.intermediate_size},
        {"rms_norm_eps", cfg.rms_norm_eps},
        {"use_gemma_norm", cfg.use_gemma_norm},
        {"rope_theta", cfg.rope_theta},
        {"partial_rotary_factor", cfg.partial_rotary_factor},
        {"mask_token_id", cfg.mask_token_id},
        {"target_layer_ids", cfg.target_layer_ids},
        {"conv_kernel_size", cfg.conv_kernel_size},
        {"conv_group_size", cfg.conv_group_size},
        {"selector_rank", cfg.selector_rank},
        {"selector_top_k", cfg.selector_top_k},
        {"vocab_shortlist_size", fp.shortlist_count},
        {"ctx_ring_rows", kDflash2CtxRingRows},
        {"padded_head_rows", fp.padded_head_rows},
        {"body_codec", warp_codec_name(body_codec)},
        {"fused_qkv", options.dflash2_fuse_qkv},
        {"fused_gate_up", options.fuse_gate_up},
        {"vram_body_bytes", fp.vram_body_bytes},
        {"pinned_codebook_bytes", fp.pinned_codebook_bytes},
        {"vram_base_codebook_bytes", fp.vram_base_codebook_bytes},
        {"vram_slot_ring_bytes", fp.vram_slot_ring_bytes},
        {"drafter_repo", std::move(repo)},
        {"drafter_revision", std::move(revision)},
    };
}

} // namespace

Result<DrafterPlan> plan_drafter_dflash2(const ConvertOptions& options,
                                         const SafetensorsCheckpoint& drafter_ckpt,
                                         const CommonMetaInputs& meta_inputs,
                                         size_t& out_quantized_tensors) {
    out_quantized_tensors = 0U;

    auto target_res = parse_dflash2_target_geom(meta_inputs.hf_config);
    if (!target_res.ok()) {
        return Result<DrafterPlan>::failure(std::move(target_res.error));
    }
    auto drafter_cfg_json = read_json_file(options.drafter_dir / "config.json");
    if (!drafter_cfg_json.ok()) {
        return Result<DrafterPlan>::failure(std::move(drafter_cfg_json.error));
    }
    auto cfg_res = parse_dflash2_config(*drafter_cfg_json.value, *target_res.value);
    if (!cfg_res.ok()) {
        return Result<DrafterPlan>::failure(std::move(cfg_res.error));
    }
    const Dflash2Config& cfg = *cfg_res.value;

    auto src_prefix_res = detect_dflash2_src_prefix(drafter_ckpt);
    if (!src_prefix_res.ok()) {
        return Result<DrafterPlan>::failure(std::move(src_prefix_res.error));
    }
    const std::string_view src_root = *src_prefix_res.value;

    auto shortlist_res = load_dflash2_shortlist_ids(options, cfg.vocab_size, cfg.selector_top_k);
    if (!shortlist_res.ok()) {
        return Result<DrafterPlan>::failure(std::move(shortlist_res.error));
    }
    uint32_t padded_head_rows = 0U;
    auto vocab_blob_res =
        pack_dflash2_vocab_section(cfg.vocab_size, *shortlist_res.value, padded_head_rows);
    if (!vocab_blob_res.ok()) {
        return Result<DrafterPlan>::failure(std::move(vocab_blob_res.error));
    }

    uint64_t fc_in_cols = 0ULL;
    if (!checked_mul_u64(cfg.target_layer_ids.size(), cfg.hidden_size, fc_in_cols)) {
        return Result<DrafterPlan>::failure("DFlash 2 fc.weight input dimension overflow");
    }

    DrafterPlan drafter;
    drafter.section_name = std::string(kSectionDrafterDflash2);
    drafter.vocab_section_bytes = std::move(*vocab_blob_res.value);
    drafter.use_quant_backend = true;
    drafter.validate_finite_bf16 = true;
    drafter.tensors.reserve((static_cast<size_t>(cfg.num_layers) * 15U) + 6U);

    const SectionTensorSink sink{
        .section = kSectionDrafterDflash2,
        .cursor = &drafter.section_size,
        .tensors = &drafter.tensors,
    };
    const std::array<uint64_t, 1> hidden_1d{cfg.hidden_size};
    const std::array<uint64_t, 2> sel_proj_2d{cfg.selector_rank, cfg.hidden_size};
    const std::array<uint64_t, 2> codebook_2d{cfg.vocab_size, cfg.selector_rank};

    const Dflash2PlanCtx plan_ctx{
        .options = &options,
        .ckpt = &drafter_ckpt,
        .drafter = &drafter,
        .out_quantized = &out_quantized_tensors,
    };

    // 1. VRAM-resident body tensors placed contiguously in [0, vram_body_bytes).
    if (auto r = append_dflash2_linear(
            plan_ctx, std::format("{}fc.weight", kDflash2TensorPrefix),
            {{.label = "fc", .src_name = std::format("{}fc.weight", src_root)}}, cfg.hidden_size,
            fc_in_cols);
        !r.ok()) {
        return Result<DrafterPlan>::failure(std::move(r.error));
    }
    if (auto r = append_bf16_checked_tensor(
            drafter_ckpt, std::format("{}hidden_norm.weight", kDflash2TensorPrefix),
            std::format("{}hidden_norm.weight", src_root), hidden_1d, sink);
        !r.ok()) {
        return Result<DrafterPlan>::failure(std::move(r.error));
    }

    for (uint32_t i = 0U; i < cfg.num_layers; ++i) {
        if (auto r = plan_dflash2_layer(plan_ctx, cfg, src_root, i); !r.ok()) {
            return Result<DrafterPlan>::failure(std::move(r.error));
        }
    }

    if (auto r = append_bf16_checked_tensor(
            drafter_ckpt, std::format("{}norm.weight", kDflash2TensorPrefix),
            std::format("{}norm.weight", src_root), hidden_1d, sink);
        !r.ok()) {
        return Result<DrafterPlan>::failure(std::move(r.error));
    }
    if (auto r = append_bf16_checked_tensor(
            drafter_ckpt,
            std::format("{}candidate_selector.hidden_projection.weight", kDflash2TensorPrefix),
            std::format("{}candidate_selector.hidden_projection.weight", src_root), sel_proj_2d,
            sink);
        !r.ok()) {
        return Result<DrafterPlan>::failure(std::move(r.error));
    }

    const auto shortlist_count = static_cast<uint32_t>(shortlist_res.value->size());
    uint64_t single_codebook_bytes = 0ULL;
    uint64_t pinned_codebook_bytes = 0ULL;
    uint64_t single_base_bytes = 0ULL;
    uint64_t vram_base_codebook_bytes = 0ULL;
    uint64_t ring_cap = 0ULL;
    uint64_t ring_kv_elems = 0ULL;
    uint64_t ring_per_layer_bytes = 0ULL;
    uint64_t vram_slot_ring_bytes = 0ULL;
    if (!checked_mul_u64(cfg.vocab_size, static_cast<uint64_t>(cfg.selector_rank) * 2ULL,
                         single_codebook_bytes) ||
        !checked_mul_u64(single_codebook_bytes, 2ULL, pinned_codebook_bytes) ||
        !checked_mul_u64(shortlist_count, static_cast<uint64_t>(cfg.selector_rank) * 2ULL,
                         single_base_bytes) ||
        !checked_mul_u64(single_base_bytes, 2ULL, vram_base_codebook_bytes) ||
        !checked_add_u64(cfg.sliding_window, kDflash2RingSlack, ring_cap) ||
        !checked_mul_u64(
            ring_cap, static_cast<uint64_t>(cfg.num_kv_heads) * static_cast<uint64_t>(cfg.head_dim),
            ring_kv_elems) ||
        !checked_mul_u64(ring_kv_elems, 4ULL, ring_per_layer_bytes) ||
        !checked_mul_u64(ring_per_layer_bytes, cfg.num_layers, vram_slot_ring_bytes)) {
        return Result<DrafterPlan>::failure("DFlash 2 footprint calculation overflow");
    }
    if ((single_codebook_bytes % kWarpPlaneAlign) != 0ULL) {
        return Result<DrafterPlan>::failure(std::format(
            "DFlash 2 single codebook byte size ({}) must be a multiple of {} for contiguous "
            "codebook layout",
            single_codebook_bytes, kWarpPlaneAlign));
    }

    // Align the split between VRAM-resident body weights and pinned full codebooks to 4 KiB
    // so both ranges can be read independently via O_DIRECT at load time.
    uint64_t vram_body_bytes = 0ULL;
    if (!checked_round_up_u64(drafter.section_size, kWarpAlign4K, vram_body_bytes)) {
        return Result<DrafterPlan>::failure("DFlash 2 vram_body_bytes alignment overflow");
    }
    drafter.section_size = vram_body_bytes;

    // 2. Full codebooks placed at the tail of drafter/dflash2 for PortableMapped Pinned RAM load.
    if (auto r = append_bf16_checked_tensor(
            drafter_ckpt,
            std::format("{}candidate_selector.predecessor_codebook", kDflash2TensorPrefix),
            std::format("{}candidate_selector.predecessor_codebook", src_root), codebook_2d, sink);
        !r.ok()) {
        return Result<DrafterPlan>::failure(std::move(r.error));
    }
    if (auto r = append_bf16_checked_tensor(
            drafter_ckpt,
            std::format("{}candidate_selector.successor_codebook", kDflash2TensorPrefix),
            std::format("{}candidate_selector.successor_codebook", src_root), codebook_2d, sink);
        !r.ok()) {
        return Result<DrafterPlan>::failure(std::move(r.error));
    }

    if (uint64_t expected_section_size = 0ULL;
        !checked_add_u64(vram_body_bytes, pinned_codebook_bytes, expected_section_size) ||
        drafter.section_size != expected_section_size) {
        return Result<DrafterPlan>::failure(
            std::format("DFlash 2 section size ({}) does not equal vram_body_bytes ({}) + "
                        "pinned_codebook_bytes ({})",
                        drafter.section_size, vram_body_bytes, pinned_codebook_bytes));
    }

    drafter.meta_json = build_dflash2_meta(options, cfg,
                                           Dflash2MetaFootprints{
                                               .shortlist_count = shortlist_count,
                                               .padded_head_rows = padded_head_rows,
                                               .vram_body_bytes = vram_body_bytes,
                                               .pinned_codebook_bytes = pinned_codebook_bytes,
                                               .vram_base_codebook_bytes = vram_base_codebook_bytes,
                                               .vram_slot_ring_bytes = vram_slot_ring_bytes,
                                           });
    return Result<DrafterPlan>::success(std::move(drafter));
}

} // namespace warp::detail
