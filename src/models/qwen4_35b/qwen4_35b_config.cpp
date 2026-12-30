#include "qwen4_35b_config.hpp"

#include "warp/checked_math.hpp"
#include "warp/ple/ple_host.hpp"
#include "warp/warp_format.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <format>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace warp::models::qwen4_35b {
namespace {

constexpr uint32_t kQwen4VisionDpAlign = 16U;
constexpr uint32_t kMaxHiddenLayers = 256U;

[[nodiscard]] bool read_i32(const nlohmann::json& obj, std::string_view key, int32_t& out) {
    const auto it = obj.find(key);
    if (it == obj.end() || it->is_boolean() || !it->is_number_integer()) {
        return false;
    }
    const int64_t val = it->get<int64_t>();
    if (val < static_cast<int64_t>(std::numeric_limits<int32_t>::min()) ||
        val > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
        return false;
    }
    out = static_cast<int32_t>(val);
    return true;
}

[[nodiscard]] bool read_pos_i32(const nlohmann::json& obj, std::string_view key, int32_t& out) {
    int32_t val = 0;
    if (!read_i32(obj, key, val) || val <= 0) {
        return false;
    }
    out = val;
    return true;
}

[[nodiscard]] bool read_non_neg_i32(const nlohmann::json& obj, std::string_view key, int32_t& out) {
    int32_t val = 0;
    if (!read_i32(obj, key, val) || val < 0) {
        return false;
    }
    out = val;
    return true;
}

[[nodiscard]] bool read_u64(const nlohmann::json& obj, std::string_view key, uint64_t& out) {
    const auto it = obj.find(key);
    if (it == obj.end() || it->is_boolean() || !it->is_number_integer()) {
        return false;
    }
    if (it->is_number_unsigned()) {
        out = it->get<uint64_t>();
        return true;
    }
    const int64_t val = it->get<int64_t>();
    if (val < 0LL) {
        return false;
    }
    out = static_cast<uint64_t>(val);
    return true;
}

[[nodiscard]] bool read_pos_u64(const nlohmann::json& obj, std::string_view key, uint64_t& out) {
    uint64_t val = 0ULL;
    if (!read_u64(obj, key, val) || val == 0ULL) {
        return false;
    }
    out = val;
    return true;
}

[[nodiscard]] bool read_pos_u32(const nlohmann::json& obj, std::string_view key, uint32_t& out) {
    uint64_t val = 0ULL;
    if (!read_pos_u64(obj, key, val) || val > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    out = static_cast<uint32_t>(val);
    return true;
}

[[nodiscard]] bool read_f64(const nlohmann::json& obj, std::string_view key, double& out) {
    const auto it = obj.find(key);
    if (it == obj.end() || it->is_boolean() || !it->is_number()) {
        return false;
    }
    const double val = it->get<double>();
    if (!std::isfinite(val)) {
        return false;
    }
    out = val;
    return true;
}

[[nodiscard]] bool read_bool(const nlohmann::json& obj, std::string_view key, bool& out) {
    const auto it = obj.find(key);
    if (it == obj.end() || !it->is_boolean()) {
        return false;
    }
    out = it->get<bool>();
    return true;
}

[[nodiscard]] bool read_u64_array(const nlohmann::json& obj, std::string_view key,
                                  size_t expected_len, std::vector<uint64_t>& out) {
    out.clear();
    const auto it = obj.find(key);
    if (it == obj.end() || !it->is_array() || it->size() != expected_len) {
        return false;
    }
    out.reserve(expected_len);
    for (const nlohmann::json& item : *it) {
        if (item.is_boolean() || !item.is_number_integer()) {
            return false;
        }
        if (item.is_number_unsigned()) {
            out.push_back(item.get<uint64_t>());
        } else {
            const int64_t v = item.get<int64_t>();
            if (v < 0LL) {
                return false;
            }
            out.push_back(static_cast<uint64_t>(v));
        }
    }
    return true;
}

[[nodiscard]] bool read_i32_list(const nlohmann::json& obj, std::string_view key,
                                 std::vector<int32_t>& out) {
    out.clear();
    const auto it = obj.find(key);
    if (it == obj.end() || it->is_null()) {
        return true;
    }
    if (it->is_number_integer() && !it->is_boolean()) {
        const int64_t val = it->get<int64_t>();
        if (val < 0LL || val > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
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
        if (item.is_boolean() || !item.is_number_integer()) {
            return false;
        }
        const int64_t val = item.get<int64_t>();
        if (val < 0LL || val > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
            return false;
        }
        out.push_back(static_cast<int32_t>(val));
    }
    return true;
}

[[nodiscard]] bool is_positive_perfect_square(uint64_t n) noexcept {
    if (n == 0ULL) {
        return false;
    }
    uint64_t lo = 1ULL;
    uint64_t hi = std::min<uint64_t>(n, 4294967295ULL);
    while (lo <= hi) {
        const uint64_t mid = lo + ((hi - lo) / 2ULL);
        const uint64_t sq = mid * mid;
        if (sq == n) {
            return true;
        }
        if (sq < n) {
            lo = mid + 1ULL;
        } else {
            hi = mid - 1ULL;
        }
    }
    return false;
}

[[nodiscard]] Result<bool> parse_rope_parameters(const nlohmann::json& tc, Qwen4_35bConfig& out) {
    const auto rp_it = tc.find("rope_parameters");
    if (rp_it == tc.end() || !rp_it->is_object()) {
        return Result<bool>::failure("qwen4 text_config missing required rope_parameters object");
    }
    const nlohmann::json& rp = *rp_it;

    double rope_theta = 0.0;
    if (!read_f64(rp, "rope_theta", rope_theta) || rope_theta <= 0.0) {
        return Result<bool>::failure(
            "qwen4 rope_parameters missing valid positive finite rope_theta");
    }
    out.rope_theta = static_cast<float>(rope_theta);

    double prf = 0.0;
    const bool has_tc_prf = read_f64(tc, "partial_rotary_factor", prf);
    double rp_prf = 0.0;
    const bool has_rp_prf = read_f64(rp, "partial_rotary_factor", rp_prf);
    if (!has_tc_prf && !has_rp_prf) {
        return Result<bool>::failure("qwen4 text_config missing required partial_rotary_factor");
    }
    if (has_tc_prf && has_rp_prf && std::abs(prf - rp_prf) > 1.0e-6) {
        return Result<bool>::failure(
            "qwen4 text_config and rope_parameters partial_rotary_factor disagree");
    }
    const double eff_prf = has_tc_prf ? prf : rp_prf;
    if (eff_prf <= 0.0 || eff_prf > 1.0) {
        return Result<bool>::failure("qwen4 partial_rotary_factor must be in (0, 1]");
    }
    out.partial_rotary_factor = static_cast<float>(eff_prf);

    const auto rot_dim_i64 =
        static_cast<int64_t>(std::llround(static_cast<double>(out.head_dim) * eff_prf));
    if (rot_dim_i64 <= 0LL || (rot_dim_i64 % 2LL) != 0LL || rot_dim_i64 > out.head_dim) {
        return Result<bool>::failure(std::format(
            "qwen4 rotary_dim ({}) must be an even integer in [2, head_dim]", rot_dim_i64));
    }
    out.rotary_dim = static_cast<uint32_t>(rot_dim_i64);

    if (!read_bool(rp, "mrope_interleaved", out.mrope_interleaved)) {
        return Result<bool>::failure(
            "qwen4 rope_parameters missing required boolean mrope_interleaved");
    }

    const auto ms_it = rp.find("mrope_section");
    if (ms_it == rp.end() || !ms_it->is_array() || ms_it->size() != qsa::kQsaMaxMropeSections) {
        return Result<bool>::failure(
            "qwen4 rope_parameters missing 3-element mrope_section integer array");
    }
    uint64_t section_sum = 0ULL;
    for (size_t i = 0U; i < qsa::kQsaMaxMropeSections; ++i) {
        const nlohmann::json& item = (*ms_it)[i];
        if (item.is_boolean() || !item.is_number_integer()) {
            return Result<bool>::failure("qwen4 mrope_section entries must be integers");
        }
        const int64_t v = item.get<int64_t>();
        if (v < 0LL || std::cmp_greater(v, std::numeric_limits<uint32_t>::max())) {
            return Result<bool>::failure("qwen4 mrope_section entries must be non-negative");
        }
        out.mrope_section[i] = static_cast<uint32_t>(v);
        section_sum += static_cast<uint64_t>(v);
    }
    if (section_sum != static_cast<uint64_t>(out.rotary_dim / 2U)) {
        return Result<bool>::failure(
            std::format("qwen4 mrope_section sum ({}) must equal rotary_dim / 2 ({})", section_sum,
                        out.rotary_dim / 2U));
    }
    return Result<bool>::success(true);
}

[[nodiscard]] Result<bool> parse_layer_schedule(const nlohmann::json& tc, Qwen4_35bConfig& out) {
    const auto lt_it = tc.find("layer_types");
    if (lt_it == tc.end() || !lt_it->is_array() ||
        lt_it->size() != static_cast<size_t>(out.num_hidden_layers)) {
        return Result<bool>::failure(
            "qwen4 text_config missing layer_types array matching num_hidden_layers");
    }

    const auto n_layers = static_cast<size_t>(out.num_hidden_layers);
    out.is_qsa_layer.assign(n_layers, false);
    out.gdn_layer_index.assign(n_layers, -1);
    out.qsa_layer_index.assign(n_layers, -1);
    out.is_ple_layer.assign(n_layers, false);
    out.num_gdn_layers = 0;
    out.num_qsa_layers = 0;

    for (size_t i = 0U; i < n_layers; ++i) {
        if (!(*lt_it)[i].is_string()) {
            return Result<bool>::failure("qwen4 layer_types entries must be strings");
        }
        const std::string_view kind = (*lt_it)[i].get_ref<const std::string&>();
        if (kind == "linear_attention") {
            out.is_qsa_layer[i] = false;
            out.gdn_layer_index[i] = out.num_gdn_layers++;
        } else if (kind == "full_attention" || kind == "indexed_attention") {
            out.is_qsa_layer[i] = true;
            out.qsa_layer_index[i] = out.num_qsa_layers++;
        } else {
            return Result<bool>::failure(
                std::format("unsupported qwen4 layer_types[{}] '{}'", i, kind));
        }
    }
    if (out.num_gdn_layers == 0 || out.num_qsa_layers == 0) {
        return Result<bool>::failure(
            "qwen4 requires at least one linear_attention (GDN) and one full_attention (QSA) "
            "layer");
    }
    return Result<bool>::success(true);
}

[[nodiscard]] Result<bool> parse_ple_section(const nlohmann::json& meta, const nlohmann::json& tc,
                                             Qwen4_35bConfig& out) {
    const auto ids_it = tc.find("ple_layer_ids");
    if (ids_it == tc.end() || !ids_it->is_array() || ids_it->empty()) {
        return Result<bool>::failure(
            "qwen4 text_config missing required non-empty ple_layer_ids array");
    }
    if (ids_it->size() != 1U) {
        return Result<bool>::failure("qwen4 currently supports exactly one PLE layer");
    }
    out.ple.ple_layer_ids.clear();
    out.ple.ple_zero_based_layers.clear();
    for (const nlohmann::json& item : *ids_it) {
        if (item.is_boolean() || !item.is_number_integer()) {
            return Result<bool>::failure("qwen4 ple_layer_ids entries must be integers");
        }
        const int64_t one_based = item.get<int64_t>();
        if (one_based < 1LL || one_based > static_cast<int64_t>(out.num_hidden_layers)) {
            return Result<bool>::failure(
                "qwen4 ple_layer_ids entries must be 1-based in [1, num_hidden_layers]");
        }
        const auto id_1 = static_cast<uint32_t>(one_based);
        const uint32_t id_0 = id_1 - 1U;
        out.ple.ple_layer_ids.push_back(id_1);
        out.ple.ple_zero_based_layers.push_back(id_0);
        out.is_ple_layer[id_0] = true;
    }

    if (!read_pos_u32(tc, "ple_embed_dim", out.ple.ple_embed_dim) ||
        !read_pos_u32(tc, "ple_conv_kernel_size", out.ple.ple_conv_kernel_size) ||
        !read_pos_u32(tc, "ngram_size", out.ple.ngram_size) ||
        !read_pos_u32(tc, "heads_per_ngram", out.ple.heads_per_ngram) ||
        !read_pos_u64(tc, "ngram_vocab_size_base", out.ple.ngram_vocab_size_base) ||
        !read_pos_u32(tc, "make_ngram_vocab_size_divisible_by",
                      out.ple.make_ngram_vocab_size_divisible_by)) {
        return Result<bool>::failure("qwen4 text_config missing required PLE geometry fields");
    }
    if (tc.contains("split_ngram_parts") && !tc["split_ngram_parts"].is_null() &&
        !read_pos_u32(tc, "split_ngram_parts", out.ple.split_ngram_parts)) {
        return Result<bool>::failure("qwen4 text_config.split_ngram_parts must be positive");
    }

    // Critical invariant: PLE ngram_ctx initializes strictly from text_config.eos_token_id
    // (248044 <|endoftext|>), NEVER from generation_config.eos_token_id[0] (248046 <|im_end|>).
    out.ple.eos_token_id = static_cast<int64_t>(out.eos_token_id);
    out.ple.seed = 1234ULL;
    out.ple.row_count = 0ULL;

    if (const auto ple_it = meta.find("ple"); ple_it != meta.end() && !ple_it->is_null()) {
        if (!ple_it->is_object()) {
            return Result<bool>::failure("qwen4 .warp meta.ple must be a JSON object");
        }
        const nlohmann::json& ple_obj = *ple_it;
        if (ple_obj.contains("seed") && !read_u64(ple_obj, "seed", out.ple.seed)) {
            return Result<bool>::failure("qwen4 meta.ple.seed must be a non-negative integer");
        }
        if (ple_obj.contains("row_count") &&
            !read_pos_u64(ple_obj, "row_count", out.ple.row_count)) {
            return Result<bool>::failure("qwen4 meta.ple.row_count must be a positive integer");
        }
        if (int32_t meta_ple_eos = -1;
            ple_obj.contains("eos_token_id") &&
            (!read_non_neg_i32(ple_obj, "eos_token_id", meta_ple_eos) ||
             static_cast<int64_t>(meta_ple_eos) != out.ple.eos_token_id)) {
            return Result<bool>::failure(
                "qwen4 meta.ple.eos_token_id mismatches text_config.eos_token_id");
        }
    }

    const ple::PleConfig ple_cfg = out.to_ple_config();
    if (ple::validate_ple_config(ple_cfg) != WARP_OK) {
        return Result<bool>::failure("qwen4 PLE configuration failed validate_ple_config");
    }
    ple::PleNGramTables tables{};
    if (ple::PleNGramHasher::compute_tables(ple_cfg, tables) != WARP_OK) {
        return Result<bool>::failure("qwen4 PLE configuration failed n-gram table computation");
    }
    if (out.ple.row_count == 0ULL) {
        out.ple.row_count = tables.padded_vocab_size;
    } else if (out.ple.row_count < tables.padded_vocab_size) {
        return Result<bool>::failure(
            std::format("qwen4 meta.ple.row_count ({}) is smaller than computed table size ({})",
                        out.ple.row_count, tables.padded_vocab_size));
    }
    return Result<bool>::success(true);
}

[[nodiscard]] Result<bool> parse_text_geometry(const nlohmann::json& hf_cfg,
                                               const nlohmann::json& tc, Qwen4_35bConfig& out) {
    if (!read_pos_i32(tc, "num_hidden_layers", out.num_hidden_layers) ||
        std::cmp_greater(out.num_hidden_layers, kMaxHiddenLayers) ||
        !read_pos_i32(tc, "hidden_size", out.hidden_size) ||
        !read_pos_u32(tc, "hc_count", out.hc_count) ||
        !read_pos_u32(tc, "hc_lowrank", out.hc_lowrank) ||
        !read_pos_i32(tc, "num_attention_heads", out.num_attention_heads) ||
        !read_pos_i32(tc, "num_key_value_heads", out.num_key_value_heads) ||
        !read_pos_i32(tc, "head_dim", out.head_dim) ||
        !read_pos_i32(tc, "linear_num_key_heads", out.linear_num_key_heads) ||
        !read_pos_i32(tc, "linear_num_value_heads", out.linear_num_value_heads) ||
        !read_pos_i32(tc, "linear_key_head_dim", out.linear_key_head_dim) ||
        !read_pos_i32(tc, "linear_value_head_dim", out.linear_value_head_dim) ||
        !read_pos_i32(tc, "linear_conv_kernel_dim", out.linear_conv_kernel_dim) ||
        !read_pos_u32(tc, "indexer_n_heads", out.indexer_n_heads) ||
        !read_pos_u32(tc, "indexer_kv_heads", out.indexer_kv_heads) ||
        !read_pos_u32(tc, "indexer_head_dim", out.indexer_head_dim) ||
        !read_pos_u32(tc, "indexer_budget", out.indexer_budget) ||
        !read_pos_u32(tc, "indexer_compress_ratio", out.indexer_compress_ratio) ||
        !read_pos_i32(tc, "num_experts", out.num_experts) ||
        !read_pos_i32(tc, "num_experts_per_tok", out.num_experts_per_tok) ||
        !read_pos_i32(tc, "moe_intermediate_size", out.moe_intermediate_size) ||
        !read_pos_i32(tc, "shared_expert_intermediate_size", out.shared_expert_intermediate_size) ||
        !read_pos_i32(tc, "vocab_size", out.vocab_size) ||
        !read_pos_i32(tc, "max_position_embeddings", out.max_position_embeddings) ||
        !read_non_neg_i32(tc, "bos_token_id", out.bos_token_id) ||
        !read_non_neg_i32(tc, "eos_token_id", out.eos_token_id)) {
        return Result<bool>::failure(
            "qwen4 hf_config.text_config missing required integer geometry fields");
    }

    if (out.num_experts_per_tok > out.num_experts || out.bos_token_id >= out.vocab_size ||
        out.eos_token_id >= out.vocab_size) {
        return Result<bool>::failure(
            "qwen4 hf_config.text_config has out-of-range expert or special token IDs");
    }

    double rms_eps = 0.0;
    if (!read_f64(tc, "rms_norm_eps", rms_eps) || rms_eps <= 0.0) {
        return Result<bool>::failure("qwen4 text_config missing valid positive rms_norm_eps");
    }
    out.rms_norm_eps = static_cast<float>(rms_eps);

    const auto gate_it = tc.find("output_gate_type");
    if (gate_it == tc.end() || !gate_it->is_string() ||
        gate_it->get_ref<const std::string&>() != "sigmoid") {
        return Result<bool>::failure("qwen4 text_config requires output_gate_type == \"sigmoid\"");
    }
    out.output_gate = gdn::GdnGate::Sigmoid;

    if (!read_bool(tc, "tie_word_embeddings", out.tie_word_embeddings) &&
        !read_bool(hf_cfg, "tie_word_embeddings", out.tie_word_embeddings)) {
        return Result<bool>::failure("qwen4 config missing required boolean tie_word_embeddings");
    }

    if (tc.contains("norm_topk_prob") && !tc["norm_topk_prob"].is_null() &&
        !read_bool(tc, "norm_topk_prob", out.norm_topk_prob)) {
        return Result<bool>::failure("qwen4 text_config.norm_topk_prob must be a boolean");
    }

    if (auto r = parse_rope_parameters(tc, out); !r.ok()) {
        return r;
    }
    if (auto r = parse_layer_schedule(tc, out); !r.ok()) {
        return r;
    }

    if (gdn::validate_gdn_config(out.to_gdn_config()) != WARP_OK) {
        return Result<bool>::failure("qwen4 GDN configuration failed validate_gdn_config");
    }
    if (qsa::validate_qsa_config(out.to_qsa_config(qsa::QsaKvCodec::Int8)) != WARP_OK ||
        qsa::validate_qsa_config(out.to_qsa_config(qsa::QsaKvCodec::Nvfp4Fwht256)) != WARP_OK) {
        return Result<bool>::failure("qwen4 QSA configuration failed validate_qsa_config");
    }
    if (hc::validate_hc_config(out.to_hc_config()) != WARP_OK) {
        return Result<bool>::failure("qwen4 4-HC configuration failed validate_hc_config");
    }
    return Result<bool>::success(true);
}

[[nodiscard]] Result<bool> parse_special_tokens_and_dialect(const nlohmann::json& meta,
                                                            const nlohmann::json& hf_cfg,
                                                            const nlohmann::json& tc,
                                                            const WarpVocabTable* vocab,
                                                            Qwen4_35bConfig& out) {
    const auto tok_it = meta.find("tokenizer_config");
    if (tok_it == meta.end() || !tok_it->is_object()) {
        return Result<bool>::failure("qwen4 .warp meta missing tokenizer_config object");
    }
    const nlohmann::json& tok_cfg = *tok_it;
    const auto dec_it = tok_cfg.find("added_tokens_decoder");
    if (dec_it == tok_cfg.end() || !dec_it->is_object()) {
        return Result<bool>::failure("qwen4 tokenizer_config missing added_tokens_decoder object");
    }

    std::unordered_map<std::string_view, int32_t> content_to_id;
    content_to_id.reserve(dec_it->size());
    for (const auto& [id_str, entry] : dec_it->items()) {
        if (!entry.is_object()) {
            return Result<bool>::failure("qwen4 added_tokens_decoder entries must be JSON objects");
        }
        int64_t parsed_id = -1LL;
        const char* begin = id_str.data();
        const char* end = begin + id_str.size();
        const auto [ptr, ec] = std::from_chars(begin, end, parsed_id);
        if (ec != std::errc{} || ptr != end || parsed_id < 0LL ||
            parsed_id >= static_cast<int64_t>(out.vocab_size)) {
            return Result<bool>::failure(
                std::format("qwen4 added_tokens_decoder has invalid token key '{}'", id_str));
        }
        const auto content_it = entry.find("content");
        if (content_it == entry.end() || !content_it->is_string()) {
            return Result<bool>::failure(
                std::format("qwen4 added_tokens_decoder[{}] missing string content", id_str));
        }
        content_to_id.emplace(content_it->get_ref<const std::string&>(),
                              static_cast<int32_t>(parsed_id));
    }

    auto require_special = [&](std::string_view token_str, int32_t& dst) -> Result<bool> {
        const auto it = content_to_id.find(token_str);
        if (it == content_to_id.end()) {
            return Result<bool>::failure(std::format(
                "qwen4 added_tokens_decoder missing required special token '{}'", token_str));
        }
        dst = it->second;
        return Result<bool>::success(true);
    };

    if (auto r = require_special("<|endoftext|>", out.specials.endoftext); !r.ok()) {
        return r;
    }
    if (auto r = require_special("<|im_start|>", out.specials.im_start); !r.ok()) {
        return r;
    }
    if (auto r = require_special("<|im_end|>", out.specials.im_end); !r.ok()) {
        return r;
    }
    if (auto r = require_special("<|vision_start|>", out.specials.vision_start); !r.ok()) {
        return r;
    }
    if (auto r = require_special("<|vision_end|>", out.specials.vision_end); !r.ok()) {
        return r;
    }
    if (auto r = require_special("<|image_pad|>", out.specials.image_pad); !r.ok()) {
        return r;
    }
    if (auto r = require_special("<|video_pad|>", out.specials.video_pad); !r.ok()) {
        return r;
    }
    if (auto r = require_special("<tool_call>", out.specials.tool_call_open); !r.ok()) {
        return r;
    }
    if (auto r = require_special("</tool_call>", out.specials.tool_call_close); !r.ok()) {
        return r;
    }
    if (auto r = require_special("<think>", out.specials.think_open); !r.ok()) {
        return r;
    }
    if (auto r = require_special("</think>", out.specials.think_close); !r.ok()) {
        return r;
    }

    if (const auto extra_it = tok_cfg.find("extra_special_tokens");
        extra_it != tok_cfg.end() && !extra_it->is_null()) {
        if (!extra_it->is_object()) {
            return Result<bool>::failure(
                "qwen4 tokenizer_config.extra_special_tokens must be a JSON object");
        }
        auto check_extra = [&](std::string_view key, int32_t expected_id) -> Result<bool> {
            const auto it = extra_it->find(key);
            if (it == extra_it->end() || it->is_null()) {
                return Result<bool>::success(true);
            }
            if (!it->is_string()) {
                return Result<bool>::failure(
                    std::format("qwen4 extra_special_tokens.{} must be a string", key));
            }
            const auto id_it = content_to_id.find(it->get_ref<const std::string&>());
            if (id_it == content_to_id.end() || id_it->second != expected_id) {
                return Result<bool>::failure(std::format(
                    "qwen4 extra_special_tokens.{} mismatches added_tokens_decoder", key));
            }
            return Result<bool>::success(true);
        };
        if (auto r = check_extra("vision_bos_token", out.specials.vision_start); !r.ok()) {
            return r;
        }
        if (auto r = check_extra("vision_eos_token", out.specials.vision_end); !r.ok()) {
            return r;
        }
        if (auto r = check_extra("image_token", out.specials.image_pad); !r.ok()) {
            return r;
        }
        if (auto r = check_extra("video_token", out.specials.video_pad); !r.ok()) {
            return r;
        }
    }

    auto check_hf_tok = [&](std::string_view key, int32_t expected_id) -> Result<bool> {
        if (!hf_cfg.contains(key) || hf_cfg[key].is_null()) {
            return Result<bool>::success(true);
        }
        int32_t v = -1;
        if (!read_non_neg_i32(hf_cfg, key, v) || v != expected_id) {
            return Result<bool>::failure(
                std::format("qwen4 hf_config.{} mismatches tokenizer special token ID", key));
        }
        return Result<bool>::success(true);
    };
    if (auto r = check_hf_tok("vision_start_token_id", out.specials.vision_start); !r.ok()) {
        return r;
    }
    if (auto r = check_hf_tok("vision_end_token_id", out.specials.vision_end); !r.ok()) {
        return r;
    }
    if (auto r = check_hf_tok("image_token_id", out.specials.image_pad); !r.ok()) {
        return r;
    }
    if (auto r = check_hf_tok("video_token_id", out.specials.video_pad); !r.ok()) {
        return r;
    }

    const nlohmann::json empty_obj = nlohmann::json::object();
    const nlohmann::json* gen_cfg = &empty_obj;
    if (const auto gen_it = meta.find("generation_config");
        gen_it != meta.end() && !gen_it->is_null()) {
        if (!gen_it->is_object()) {
            return Result<bool>::failure("qwen4 .warp meta.generation_config must be an object");
        }
        gen_cfg = &(*gen_it);
    }

    if (!read_non_neg_i32(*gen_cfg, "pad_token_id", out.pad_token_id) &&
        !read_non_neg_i32(tc, "pad_token_id", out.pad_token_id)) {
        out.pad_token_id = out.bos_token_id;
    }
    if (double temp = 0.0; read_f64(*gen_cfg, "temperature", temp) && temp >= 0.0) {
        out.default_temperature = static_cast<float>(temp);
    }
    if (double top_p = 0.0; read_f64(*gen_cfg, "top_p", top_p) && top_p > 0.0 && top_p <= 1.0) {
        out.default_top_p = static_cast<float>(top_p);
    }
    if (int32_t top_k = 0; read_non_neg_i32(*gen_cfg, "top_k", top_k)) {
        out.default_top_k = top_k;
    }

    sampling::ReasoningDialect dialect{};
    dialect.bos_token_id = out.bos_token_id;
    dialect.pad_token_id = out.pad_token_id;
    if (!read_i32_list(*gen_cfg, "eos_token_id", dialect.eos_token_ids)) {
        return Result<bool>::failure("qwen4 generation_config has invalid eos_token_id");
    }
    if (dialect.eos_token_ids.empty()) {
        dialect.eos_token_ids = {out.specials.im_end, out.specials.endoftext};
    }
    for (const int32_t eos : dialect.eos_token_ids) {
        if (eos < 0 || eos >= out.vocab_size) {
            return Result<bool>::failure("qwen4 generation_config eos_token_id out of vocab range");
        }
    }
    if (!read_i32_list(*gen_cfg, "suppress_tokens", dialect.suppress_token_ids)) {
        return Result<bool>::failure("qwen4 generation_config has invalid suppress_tokens");
    }

    dialect.thought_start_seq = {out.specials.think_open};
    dialect.thought_end_seq = {out.specials.think_close};
    dialect.tool_call_start_seq = {out.specials.tool_call_open};

    if (vocab != nullptr) {
        if (const std::optional<int32_t> fenced_nl = vocab->find_token_id("\n```\n");
            fenced_nl.has_value()) {
            dialect.close_code_fence_seq = {*fenced_nl};
        } else {
            const std::optional<int32_t> nl_tok = vocab->find_token_id("\n");
            const std::optional<int32_t> fence_tok = vocab->find_token_id("```");
            if (nl_tok.has_value() && fence_tok.has_value()) {
                dialect.close_code_fence_seq = {*nl_tok, *fence_tok, *nl_tok};
            }
        }
    }

    out.dialect = std::move(dialect);
    return Result<bool>::success(true);
}

[[nodiscard]] Result<bool> parse_optional_vision(const nlohmann::json& meta, Qwen4_35bConfig& out) {
    out.vision = Qwen4VisionMetaConfig{};
    const auto vis_it = meta.find("vision_config");
    if (vis_it == meta.end() || vis_it->is_null()) {
        return Result<bool>::success(true);
    }
    if (!vis_it->is_object()) {
        return Result<bool>::failure("qwen4 .warp meta.vision_config must be a JSON object");
    }
    const nlohmann::json& vc = *vis_it;

    const auto arch_it = vc.find("vision_arch");
    if (arch_it == vc.end() || !arch_it->is_string() ||
        arch_it->get_ref<const std::string&>() != "qwen_vit") {
        return Result<bool>::failure(
            "qwen4 meta.vision_config requires vision_arch == \"qwen_vit\"");
    }

    Qwen4VisionMetaConfig v{};
    double rope_theta = 0.0;
    if (!read_pos_u32(vc, "num_layers", v.num_layers) || v.num_layers > kMaxHiddenLayers ||
        !read_pos_u32(vc, "hidden_size", v.hidden_size) ||
        !read_pos_u32(vc, "num_heads", v.num_heads) || !read_pos_u32(vc, "head_dim", v.head_dim) ||
        !read_pos_u32(vc, "intermediate_size", v.intermediate_size) ||
        !read_pos_u32(vc, "out_hidden_size", v.out_hidden_size) ||
        !read_pos_u32(vc, "patch_size", v.patch_size) ||
        !read_pos_u32(vc, "spatial_merge_size", v.spatial_merge_size) ||
        !read_pos_u32(vc, "temporal_patch_size", v.temporal_patch_size) ||
        !read_pos_u32(vc, "num_position_embeddings", v.num_position_embeddings) ||
        !read_f64(vc, "rope_theta", rope_theta) || rope_theta <= 0.0 ||
        !read_pos_u64(vc, "non_layer_bytes", v.non_layer_bytes) ||
        !read_pos_u64(vc, "max_layer_bytes", v.max_layer_bytes) ||
        !read_pos_u64(vc, "merger_offset", v.merger_offset) ||
        !read_pos_u64(vc, "merger_bytes", v.merger_bytes) ||
        !read_pos_u32(vc, "encoder_borrow_pages", v.encoder_borrow_pages) ||
        !read_pos_u64(vc, "shortest_edge", v.shortest_edge) ||
        !read_pos_u64(vc, "longest_edge", v.longest_edge) ||
        !read_non_neg_i32(vc, "image_token_id", v.image_token_id) ||
        !read_non_neg_i32(vc, "vision_start_token_id", v.vision_start_token_id) ||
        !read_non_neg_i32(vc, "vision_end_token_id", v.vision_end_token_id)) {
        return Result<bool>::failure(
            "qwen4 meta.vision_config missing required QwenViT geometry or layout fields");
    }

    if (vc.contains("in_channels") && !vc["in_channels"].is_null() &&
        !read_pos_u32(vc, "in_channels", v.in_channels)) {
        return Result<bool>::failure("qwen4 vision_config.in_channels must be positive");
    }
    if (vc.contains("padded_head_dim") && !vc["padded_head_dim"].is_null()) {
        if (!read_pos_u32(vc, "padded_head_dim", v.padded_head_dim) ||
            v.padded_head_dim < v.head_dim || (v.padded_head_dim % kQwen4VisionDpAlign) != 0U) {
            return Result<bool>::failure(
                "qwen4 vision_config.padded_head_dim must be a 16-aligned multiple >= head_dim");
        }
    } else {
        v.padded_head_dim = static_cast<uint32_t>(round_up_u64(v.head_dim, kQwen4VisionDpAlign));
    }
    if (vc.contains("ln_eps") && !vc["ln_eps"].is_null()) {
        double eps = 0.0;
        if (!read_f64(vc, "ln_eps", eps) || eps <= 0.0) {
            return Result<bool>::failure("qwen4 vision_config.ln_eps must be positive");
        }
        v.ln_eps = static_cast<float>(eps);
    }

    uint64_t expected_hidden = 0ULL;
    if (!checked_mul(static_cast<uint64_t>(v.num_heads), static_cast<uint64_t>(v.head_dim),
                     expected_hidden) ||
        expected_hidden != v.hidden_size || (v.head_dim % 4U) != 0U ||
        std::cmp_not_equal(v.out_hidden_size, out.hidden_size) ||
        !is_positive_perfect_square(v.num_position_embeddings) ||
        v.shortest_edge > v.longest_edge || v.max_patches() == 0U ||
        v.max_tokens_per_image() == 0U) {
        return Result<bool>::failure("qwen4 meta.vision_config has inconsistent QwenViT geometry");
    }

    if (v.image_token_id != out.specials.image_pad ||
        v.vision_start_token_id != out.specials.vision_start ||
        v.vision_end_token_id != out.specials.vision_end) {
        return Result<bool>::failure(
            "qwen4 meta.vision_config token IDs mismatch tokenizer special token IDs");
    }

    if (!read_u64_array(vc, "layer_offsets", v.num_layers, v.layer_offsets) ||
        !read_u64_array(vc, "layer_sizes", v.num_layers, v.layer_sizes)) {
        return Result<bool>::failure(
            "qwen4 meta.vision_config missing layer_offsets/layer_sizes matching num_layers");
    }
    for (size_t i = 0U; i < v.num_layers; ++i) {
        if (v.layer_sizes[i] == 0ULL || v.layer_sizes[i] > v.max_layer_bytes) {
            return Result<bool>::failure(
                std::format("qwen4 vision_config.layer_sizes[{}] out of bounds", i));
        }
    }

    v.rope_theta = static_cast<float>(rope_theta);
    v.present = true;
    out.vision = std::move(v);
    return Result<bool>::success(true);
}

} // namespace

gdn::GdnConfig Qwen4_35bConfig::to_gdn_config() const noexcept {
    return gdn::GdnConfig{
        .n_k_heads = linear_num_key_heads,
        .n_v_heads = linear_num_value_heads,
        .head_k_dim = linear_key_head_dim,
        .head_v_dim = linear_value_head_dim,
        .conv_kernel = linear_conv_kernel_dim,
        .eps = rms_norm_eps,
        .gate = output_gate,
    };
}

qsa::QsaConfig Qwen4_35bConfig::to_qsa_config(qsa::QsaKvCodec kv_codec) const noexcept {
    return qsa::QsaConfig{
        .num_q_heads = static_cast<uint32_t>(num_attention_heads),
        .num_kv_heads = static_cast<uint32_t>(num_key_value_heads),
        .head_dim = static_cast<uint32_t>(head_dim),
        .rotary_dim = rotary_dim,
        .mrope_section = mrope_section,
        .rope_theta = rope_theta,
        .mrope_interleaved = mrope_interleaved,
        .attn_scale = 1.0F / std::sqrt(static_cast<float>(head_dim)),
        .rms_norm_eps = rms_norm_eps,
        .indexer_q_heads = indexer_n_heads,
        .indexer_kv_heads = indexer_kv_heads,
        .indexer_head_dim = indexer_head_dim,
        .indexer_budget = indexer_budget,
        .indexer_compress_ratio = indexer_compress_ratio,
        .kv_codec = kv_codec,
        .sub_block_bytes = warp::kKvSubBlock64KiB,
    };
}

Result<qsa::QsaConfig> Qwen4_35bConfig::to_qsa_config(warp_kv_codec_t kv_codec) const {
    qsa::QsaKvCodec qsa_codec = qsa::QsaKvCodec::Int8;
    if (!qsa::qsa_kv_codec_from_c(kv_codec, qsa_codec)) {
        return Result<qsa::QsaConfig>::failure(
            "qwen4 supports only INT8 and NVFP4_FWHT256 KV codecs (BF16 is unsupported)");
    }
    return Result<qsa::QsaConfig>::success(to_qsa_config(qsa_codec));
}

hc::HcConfig Qwen4_35bConfig::to_hc_config() const noexcept {
    return hc::HcConfig{
        .hc_count = hc_count,
        .hidden_size = static_cast<uint32_t>(hidden_size),
        .hc_lowrank = hc_lowrank,
        .rms_norm_eps = rms_norm_eps,
        .small_m_max_tokens = hc::kHcDefaultSmallMMaxTokens,
    };
}

ple::PleConfig Qwen4_35bConfig::to_ple_config() const noexcept {
    return ple::PleConfig{
        .vocab_size = static_cast<uint32_t>(vocab_size),
        .hidden_size = static_cast<uint32_t>(hidden_size),
        .hc_count = hc_count,
        .ple_embed_dim = ple.ple_embed_dim,
        .ple_conv_kernel_size = ple.ple_conv_kernel_size,
        .ngram_size = ple.ngram_size,
        .heads_per_ngram = ple.heads_per_ngram,
        .ngram_vocab_size_base = ple.ngram_vocab_size_base,
        .make_ngram_vocab_size_divisible_by = ple.make_ngram_vocab_size_divisible_by,
        .seed = ple.seed,
        .eos_token_id = ple.eos_token_id,
        .ple_layer_index = 0U,
        .row_count = ple.row_count,
        .rms_norm_eps = rms_norm_eps,
    };
}

scheduler::EngineModelInfo
Qwen4_35bConfig::make_engine_model_info(int32_t max_context_tokens, uint64_t vram_weights_bytes,
                                        qsa::QsaKvCodec kv_codec,
                                        uint64_t active_weight_bytes_per_token) const noexcept {
    uint64_t kv_bytes_per_token = 0ULL;
    qsa::QsaKvBlockGeometry qsa_geom{};
    if (qsa::compute_qsa_kv_block_geometry(to_qsa_config(kv_codec), qsa_geom) == WARP_OK &&
        indexer_compress_ratio > 0U) {
        const uint64_t per_layer =
            static_cast<uint64_t>(qsa_geom.kv_bytes_per_token) +
            (static_cast<uint64_t>(qsa_geom.indexer_k_bytes_per_group) / indexer_compress_ratio);
        kv_bytes_per_token = per_layer * static_cast<uint64_t>(num_qsa_layers);
    }

    return scheduler::EngineModelInfo{
        .model_id = model_id,
        .vocab_size = vocab_size,
        .hidden_size = hidden_size,
        .num_layers = num_hidden_layers,
        .max_context_tokens =
            (max_context_tokens > 0) ? max_context_tokens : max_position_embeddings,
        .uses_mxfp8_lm_head = false,
        .vram_weights_bytes = vram_weights_bytes,
        .active_weight_bytes_per_token = active_weight_bytes_per_token,
        .kv_bytes_per_token_per_seq = kv_bytes_per_token,
        .swa_active_kv_bytes_per_seq = 0ULL,
    };
}

scheduler::MediaCapabilities
Qwen4_35bConfig::make_media_capabilities(warp_vision_mode_t active_mode) const noexcept {
    scheduler::MediaCapabilities caps{};
    if (vision.present) {
        const uint32_t max_tokens = vision.max_tokens_per_image();
        const uint64_t single_image_embed_bytes = static_cast<uint64_t>(max_tokens) *
                                                  static_cast<uint64_t>(hidden_size) *
                                                  sizeof(uint16_t);
        const uint64_t va_bytes = std::max<uint64_t>(
            kQwen4DefaultMediaEmbedVaBytes, round_up_u64(single_image_embed_bytes, kVmmPageBytes));
        caps.vision = scheduler::VisionCapabilities{
            .supported = (active_mode != WARP_VISION_MODE_DISABLED),
            .has_weights = true,
            .active_mode = active_mode,
            .side_multiple = vision.side_multiple(),
            .max_tokens_per_image = max_tokens,
            .media_embed_va_bytes = va_bytes,
            .vision_is_causal = true,
        };
    }
    caps.audio = scheduler::AudioCapabilities{
        .supported = false,
        .has_weights = false,
    };
    return caps;
}

Qwen4MediaInfo Qwen4_35bConfig::make_media_info(warp_vision_mode_t active_mode) const noexcept {
    Qwen4MediaInfo info{};
    info.capabilities = make_media_capabilities(active_mode);
    if (info.capabilities.vision.supported) {
        info.ignored_token_ranges[0] = {vision.image_token_id, vision.image_token_id};
        info.ignored_token_range_count = 1U;
    }
    return info;
}

Result<Qwen4_35bConfig> parse_qwen4_35b_config(std::string_view meta_json_text,
                                               const WarpVocabTable* vocab) {
    const nlohmann::json meta = nlohmann::json::parse(meta_json_text, nullptr, false);
    if (meta.is_discarded() || !meta.is_object()) {
        return Result<Qwen4_35bConfig>::failure("failed to parse .warp meta JSON object");
    }

    const auto arch_it = meta.find("arch");
    if (arch_it == meta.end() || !arch_it->is_string() ||
        arch_it->get_ref<const std::string&>() != "qwen4_moe") {
        return Result<Qwen4_35bConfig>::failure(
            "expected .warp arch == \"qwen4_moe\" for Qwen4-35B-A3B runner");
    }

    const auto hf_it = meta.find("hf_config");
    if (hf_it == meta.end() || !hf_it->is_object()) {
        return Result<Qwen4_35bConfig>::failure("qwen4 .warp meta missing hf_config object");
    }
    const nlohmann::json& hf_cfg = *hf_it;
    const nlohmann::json* text_cfg = &hf_cfg;
    if (const auto tc_it = hf_cfg.find("text_config"); tc_it != hf_cfg.end()) {
        if (!tc_it->is_object()) {
            return Result<Qwen4_35bConfig>::failure(
                "qwen4 hf_config.text_config must be a JSON object");
        }
        text_cfg = &(*tc_it);
    }

    Qwen4_35bConfig out{};
    if (const auto id_it = meta.find("model_id"); id_it != meta.end() && id_it->is_string()) {
        out.model_id = id_it->get<std::string>();
    } else {
        out.model_id = "qwen4:35b-a3b";
    }

    if (auto r = parse_text_geometry(hf_cfg, *text_cfg, out); !r.ok()) {
        return Result<Qwen4_35bConfig>::failure(std::move(r.error));
    }
    if (auto r = parse_ple_section(meta, *text_cfg, out); !r.ok()) {
        return Result<Qwen4_35bConfig>::failure(std::move(r.error));
    }
    if (auto r = parse_special_tokens_and_dialect(meta, hf_cfg, *text_cfg, vocab, out); !r.ok()) {
        return Result<Qwen4_35bConfig>::failure(std::move(r.error));
    }
    if (auto r = parse_optional_vision(meta, out); !r.ok()) {
        return Result<Qwen4_35bConfig>::failure(std::move(r.error));
    }

    return Result<Qwen4_35bConfig>::success(std::move(out));
}

} // namespace warp::models::qwen4_35b
