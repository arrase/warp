#include "warp_convert_internal.hpp"

#include "format_internal.hpp"
#include "json_parse.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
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

constexpr std::string_view kDefaultEmbeddingGemma2ModelId = "embeddinggemma-2:latest";
constexpr std::string_view kDefaultEmbeddingGemma2Repo = "google/embeddinggemma-2";

constexpr double kDefaultRmsNormEps = 1.0e-6;
constexpr double kDefaultAudioLogitCap = 50.0;
constexpr double kDefaultAudioInvalidLogits = -1.0e9;
constexpr double kDefaultAudioGradientClipping = 1.0e10;
constexpr double kDefaultAudioResidualWeight = 0.5;
constexpr uint32_t kDefaultAudioSamplingRate = 16000U;
constexpr uint32_t kDefaultAudioFeatureSize = 128U;
constexpr uint32_t kDefaultAudioFrameLength = 320U;
constexpr uint32_t kDefaultAudioHopLength = 160U;
constexpr uint32_t kDefaultAudioFftLength = 512U;
constexpr uint32_t kDefaultAudioMaxSamples16k = 480000U;
constexpr uint32_t kDefaultAudioMaxSoftTokens = 750U;
constexpr uint32_t kDefaultAudioMsPerToken = 40U;

struct TextLayerGeom {
    uint32_t head_dim = 0U;
    uint32_t num_kv_heads = 0U;
};

struct EmbeddingGemma2TextConfig {
    uint32_t vocab_size = 0U;
    uint32_t hidden_size = 0U;
    uint32_t hidden_size_per_layer_input = 0U;
    uint32_t intermediate_size = 0U;
    uint32_t embedding_dim = 0U;
    uint32_t num_hidden_layers = 0U;
    uint32_t num_attention_heads = 0U;
    uint32_t num_key_value_heads = 0U;
    uint32_t head_dim = 0U;
    std::vector<TextLayerGeom> layers;
};

struct EmbeddingGemma2VisionConfig {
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
    double rms_norm_eps = kDefaultRmsNormEps;
    bool standardize = false;
    bool use_clipped_linears = false;
};

struct EmbeddingGemma2AudioConfig {
    uint32_t num_layers = 0U;
    uint32_t hidden_size = 0U;
    uint32_t num_heads = 0U;
    uint32_t head_dim = 0U;
    uint32_t intermediate_size = 0U;
    uint32_t output_proj_dims = 0U;
    uint32_t audio_out_dim = 0U;
    uint32_t conv_kernel_size = 0U;
    uint32_t subsampling_c0 = 0U;
    uint32_t subsampling_c1 = 0U;
    uint32_t attention_chunk_size = 0U;
    uint32_t attention_context_left = 0U;
    uint32_t attention_context_right = 0U;
    double attention_logit_cap = kDefaultAudioLogitCap;
    double attention_invalid_logits_value = kDefaultAudioInvalidLogits;
    double gradient_clipping = kDefaultAudioGradientClipping;
    double residual_weight = kDefaultAudioResidualWeight;
    double rms_norm_eps = kDefaultRmsNormEps;
    bool use_clipped_linears = true;
    uint32_t sampling_rate = kDefaultAudioSamplingRate;
    uint32_t feature_size = kDefaultAudioFeatureSize;
    uint32_t frame_length = kDefaultAudioFrameLength;
    uint32_t hop_length = kDefaultAudioHopLength;
    uint32_t fft_length = kDefaultAudioFftLength;
    uint32_t max_samples_16k = kDefaultAudioMaxSamples16k;
    uint32_t max_soft_tokens = kDefaultAudioMaxSoftTokens;
    uint32_t audio_ms_per_token = kDefaultAudioMsPerToken;
    uint32_t boa_token_id = 0U;
    uint32_t audio_token_id = 0U;
    uint32_t eoa_token_id = 0U;
};

struct FusedBf16SliceSpec {
    std::string label;
    std::string src_name;
    uint64_t expected_rows = 0ULL;
};

[[nodiscard]] bool read_pos_u32(const nlohmann::json& obj, std::string_view key, uint32_t& out) {
    const auto it = obj.find(key);
    uint64_t raw = 0ULL;
    if (it == obj.end() || !parse_u64(*it, raw) || raw == 0ULL ||
        raw > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    out = static_cast<uint32_t>(raw);
    return true;
}

[[nodiscard]] bool read_non_neg_u32(const nlohmann::json& obj, std::string_view key,
                                    uint32_t& out) {
    const auto it = obj.find(key);
    uint64_t raw = 0ULL;
    if (it == obj.end() || !parse_u64(*it, raw) || raw > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    out = static_cast<uint32_t>(raw);
    return true;
}

[[nodiscard]] bool read_pos_f64(const nlohmann::json& obj, std::string_view key, double& out) {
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

[[nodiscard]] bool read_finite_f64(const nlohmann::json& obj, std::string_view key, double& out) {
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

[[nodiscard]] float bf16_bits_to_f32(uint16_t raw) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(raw) << 16U);
}

[[nodiscard]] Result<std::string_view> detect_src_root_prefix(const SafetensorsCheckpoint& ckpt) {
    if (ckpt.contains("language_model.embed_tokens.weight")) {
        return Result<std::string_view>::success("");
    }
    if (ckpt.contains("model.language_model.embed_tokens.weight")) {
        return Result<std::string_view>::success("model.");
    }
    return Result<std::string_view>::failure(
        "missing required tensor 'language_model.embed_tokens.weight' (or "
        "'model.language_model.embed_tokens.weight')");
}

[[nodiscard]] bool checkpoint_has_tower(const SafetensorsCheckpoint& ckpt,
                                        std::string_view src_root, std::string_view tower_prefix) {
    const std::string full_prefix = std::format("{}{}", src_root, tower_prefix);
    return std::ranges::any_of(ckpt.tensor_names(), [&full_prefix](std::string_view name) noexcept {
        return name.starts_with(full_prefix);
    });
}

[[nodiscard]] Result<uint32_t> parse_eoa_token_id(const nlohmann::json& hf_config) {
    if (const auto it = hf_config.find("eoa_token_index");
        it != hf_config.end() && !it->is_null()) {
        uint32_t val = 0U;
        if (!read_non_neg_u32(hf_config, "eoa_token_index", val)) {
            return Result<uint32_t>::failure(
                "config.json eoa_token_index must be a non-negative integer");
        }
        return Result<uint32_t>::success(val);
    }
    if (const auto it = hf_config.find("eoa_token_id"); it != hf_config.end() && !it->is_null()) {
        uint32_t val = 0U;
        if (!read_non_neg_u32(hf_config, "eoa_token_id", val)) {
            return Result<uint32_t>::failure(
                "config.json eoa_token_id must be a non-negative integer");
        }
        return Result<uint32_t>::success(val);
    }
    return Result<uint32_t>::failure("config.json missing required eoa_token_index / eoa_token_id");
}

[[nodiscard]] Result<EmbeddingGemma2TextConfig> parse_text_config(const nlohmann::json& hf_config) {
    auto tc_res = resolve_text_config(hf_config);
    if (!tc_res.ok()) {
        return Result<EmbeddingGemma2TextConfig>::failure(std::move(tc_res.error));
    }
    const nlohmann::json& tc = **tc_res.value;

    EmbeddingGemma2TextConfig out;
    if (!read_pos_u32(tc, "vocab_size", out.vocab_size) ||
        !read_pos_u32(tc, "hidden_size", out.hidden_size) ||
        !read_pos_u32(tc, "intermediate_size", out.intermediate_size) ||
        !read_pos_u32(tc, "num_hidden_layers", out.num_hidden_layers) ||
        out.num_hidden_layers > kMaxHiddenLayers ||
        !read_pos_u32(tc, "num_attention_heads", out.num_attention_heads) ||
        !read_pos_u32(tc, "num_key_value_heads", out.num_key_value_heads) ||
        !read_pos_u32(tc, "head_dim", out.head_dim) ||
        !read_pos_u32(tc, "embedding_dim", out.embedding_dim)) {
        return Result<EmbeddingGemma2TextConfig>::failure(
            "embedding_gemma2 text_config missing required positive geometry fields");
    }
    if (!read_pos_u32(tc, "hidden_size_per_layer_input", out.hidden_size_per_layer_input)) {
        out.hidden_size_per_layer_input = out.hidden_size;
    }

    auto lt_res = parse_layer_types(tc, out.num_hidden_layers);
    if (!lt_res.ok()) {
        return Result<EmbeddingGemma2TextConfig>::failure(std::move(lt_res.error));
    }

    out.layers.assign(out.num_hidden_layers, TextLayerGeom{
                                                 .head_dim = out.head_dim,
                                                 .num_kv_heads = out.num_key_value_heads,
                                             });

    if (const auto plc_it = tc.find("per_layer_config"); plc_it != tc.end() && !plc_it->is_null()) {
        if (!plc_it->is_object()) {
            return Result<EmbeddingGemma2TextConfig>::failure(
                "text_config.per_layer_config must be a JSON object");
        }
        for (uint32_t l = 0U; l < out.num_hidden_layers; ++l) {
            const std::string padded_key = std::format("{:02}", l);
            const std::string plain_key = std::to_string(l);
            auto it = plc_it->find(padded_key);
            if (it == plc_it->end()) {
                it = plc_it->find(plain_key);
            }
            if (it == plc_it->end() || it->is_null()) {
                continue;
            }
            if (!it->is_object()) {
                return Result<EmbeddingGemma2TextConfig>::failure(std::format(
                    "text_config.per_layer_config['{}'] must be a JSON object", plain_key));
            }
            if (const auto hd_it = it->find("head_dim");
                hd_it != it->end() && !hd_it->is_null() &&
                !read_pos_u32(*it, "head_dim", out.layers[l].head_dim)) {
                return Result<EmbeddingGemma2TextConfig>::failure(std::format(
                    "text_config.per_layer_config['{}'].head_dim must be a positive integer",
                    plain_key));
            }
            if (const auto kv_it = it->find("num_key_value_heads");
                kv_it != it->end() && !kv_it->is_null() &&
                !read_pos_u32(*it, "num_key_value_heads", out.layers[l].num_kv_heads)) {
                return Result<EmbeddingGemma2TextConfig>::failure(std::format(
                    "text_config.per_layer_config['{}'].num_key_value_heads must be a positive "
                    "integer",
                    plain_key));
            }
        }
    }
    return Result<EmbeddingGemma2TextConfig>::success(std::move(out));
}

[[nodiscard]] Result<bool>
append_bf16_checked_tensor(const SafetensorsCheckpoint& ckpt, std::string_view dst_name,
                           std::string_view src_name, std::string_view section,
                           std::span<const uint64_t> expected_shape, uint64_t& cursor,
                           std::vector<PlannedTensor>& out_tensors, int32_t layer_index = -1) {
    const TensorInfo* info = ckpt.find(src_name);
    if (info == nullptr) {
        return Result<bool>::failure(std::format("missing required tensor '{}'", src_name));
    }
    if (info->dtype != DType::BF16) {
        return Result<bool>::failure(
            std::format("tensor '{}' must be BF16 (got '{}')", src_name, dtype_name(info->dtype)));
    }
    const bool scalar_match =
        expected_shape.size() == 1U && expected_shape[0] == 1ULL && info->shape.empty();
    if (!scalar_match &&
        (info->shape.size() != expected_shape.size() ||
         !std::equal(info->shape.begin(), info->shape.end(), expected_shape.begin()))) {
        return Result<bool>::failure(std::format("unexpected shape for tensor '{}'", src_name));
    }

    auto pt = plan_passthrough_tensor(ckpt, dst_name, src_name, section, cursor, layer_index);
    if (!pt.ok()) {
        return Result<bool>::failure(std::move(pt.error));
    }
    out_tensors.push_back(std::move(*pt.value));
    return Result<bool>::success(true);
}

[[nodiscard]] Result<bool>
append_fused_bf16_tensor(const SafetensorsCheckpoint& ckpt, const std::string& dst_name,
                         std::string_view section, std::span<const FusedBf16SliceSpec> slices,
                         uint64_t expected_k, uint64_t& cursor,
                         std::vector<PlannedTensor>& out_tensors, int32_t layer_index) {
    uint64_t total_n = 0ULL;
    std::vector<WarpFusedSlice> fused_slices;
    std::vector<std::string> src_names;
    src_names.reserve(slices.size());
    if (slices.size() > 1U) {
        fused_slices.reserve(slices.size());
    }

    for (const FusedBf16SliceSpec& slice : slices) {
        const TensorInfo* info = ckpt.find(slice.src_name);
        if (info == nullptr) {
            return Result<bool>::failure(
                std::format("missing required tensor '{}'", slice.src_name));
        }
        if (info->dtype != DType::BF16) {
            return Result<bool>::failure(std::format("tensor '{}' must be BF16 (got '{}')",
                                                     slice.src_name, dtype_name(info->dtype)));
        }
        if (info->shape.size() != 2U || info->shape[0] != slice.expected_rows ||
            info->shape[1] != expected_k) {
            return Result<bool>::failure(
                std::format("unexpected shape for linear tensor '{}' (expected [{}, {}])",
                            slice.src_name, slice.expected_rows, expected_k));
        }
        if (!checked_add_u64(total_n, info->shape[0], total_n)) {
            return Result<bool>::failure(
                std::format("row count overflow for fused tensor '{}'", dst_name));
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
        !checked_round_up_u64(cursor, kWarpPlaneAlign, offset) ||
        !checked_add_u64(offset, total_bytes, next_cursor)) {
        return Result<bool>::failure(
            std::format("section size overflow planning tensor '{}'", dst_name));
    }
    cursor = next_cursor;

    PlannedTensor planned;
    planned.desc.name = dst_name;
    planned.desc.section = std::string(section);
    planned.desc.codec = WarpCodec::BF16;
    planned.desc.shape = {total_n, expected_k};
    planned.desc.data_offset = offset;
    planned.desc.data_size = total_bytes;
    planned.desc.fused_slices = std::move(fused_slices);
    planned.src_names = std::move(src_names);
    planned.layer_index = layer_index;
    out_tensors.push_back(std::move(planned));
    return Result<bool>::success(true);
}

[[nodiscard]] Result<bool>
append_text_linear(const SafetensorsCheckpoint& ckpt, EmbeddingPrecision precision,
                   const std::string& dst_name, std::span<const FusedBf16SliceSpec> slices,
                   uint64_t expected_k, int32_t layer_i32, LayoutPlan& plan) {
    if (precision == EmbeddingPrecision::BF16) {
        return append_fused_bf16_tensor(ckpt, dst_name, "dense", slices, expected_k,
                                        plan.dense_size, plan.dense_plan, layer_i32);
    }

    std::vector<SliceSpec> quant_slices;
    quant_slices.reserve(slices.size());
    for (const FusedBf16SliceSpec& s : slices) {
        const TensorInfo* info = ckpt.find(s.src_name);
        if (info == nullptr) {
            return Result<bool>::failure(std::format("missing required tensor '{}'", s.src_name));
        }
        if (info->dtype != DType::BF16) {
            return Result<bool>::failure(std::format("tensor '{}' must be BF16 (got '{}')",
                                                     s.src_name, dtype_name(info->dtype)));
        }
        if (info->shape.size() != 2U || info->shape[0] != s.expected_rows ||
            info->shape[1] != expected_k) {
            return Result<bool>::failure(
                std::format("unexpected shape for text linear '{}' (expected [{}, {}])", s.src_name,
                            s.expected_rows, expected_k));
        }
        quant_slices.push_back(SliceSpec{.label = s.label, .src_name = s.src_name});
    }

    if (precision == EmbeddingPrecision::FP8) {
        return append_dense_fp8(ckpt, dst_name, quant_slices, plan, layer_i32);
    }
    return append_dense_mxfp8(ckpt, dst_name, quant_slices, plan, layer_i32);
}

[[nodiscard]] Result<bool> plan_text_layer(const SafetensorsCheckpoint& ckpt,
                                           const ConvertOptions& options,
                                           const EmbeddingGemma2TextConfig& cfg,
                                           std::string_view src_root, uint32_t layer_idx,
                                           LayoutPlan& plan) {
    const auto layer_i32 = static_cast<int32_t>(layer_idx);
    const std::string dst_p = std::format("model.language_model.layers.{}.", layer_idx);
    const std::string src_p = std::format("{}language_model.layers.{}.", src_root, layer_idx);
    const TextLayerGeom& lg = cfg.layers[layer_idx];

    uint64_t q_dim = 0ULL;
    uint64_t kv_dim = 0ULL;
    if (!checked_mul_u64(cfg.num_attention_heads, lg.head_dim, q_dim) ||
        !checked_mul_u64(lg.num_kv_heads, lg.head_dim, kv_dim)) {
        return Result<bool>::failure("text attention dimension overflow");
    }

    const std::array<uint64_t, 1> hidden_1d{cfg.hidden_size};
    const std::array<uint64_t, 1> head_1d{lg.head_dim};
    const std::array<uint64_t, 1> scalar_1d{1ULL};
    const std::array<uint64_t, 2> ple_gate_2d{cfg.hidden_size_per_layer_input, cfg.hidden_size};
    const std::array<uint64_t, 2> ple_proj_2d{cfg.hidden_size, cfg.hidden_size_per_layer_input};

    auto append_dense_bf16 = [&](std::string_view rel, std::span<const uint64_t> shape) {
        return append_bf16_checked_tensor(ckpt, std::format("{}{}", dst_p, rel),
                                          std::format("{}{}", src_p, rel), "dense", shape,
                                          plan.dense_size, plan.dense_plan, layer_i32);
    };

    if (auto r = append_dense_bf16("input_layernorm.weight", hidden_1d); !r.ok()) {
        return r;
    }

    const std::array<FusedBf16SliceSpec, 3> qkv_slices{
        FusedBf16SliceSpec{
            .label = "q_proj",
            .src_name = src_p + "self_attn.q_proj.weight",
            .expected_rows = q_dim,
        },
        FusedBf16SliceSpec{
            .label = "k_proj",
            .src_name = src_p + "self_attn.k_proj.weight",
            .expected_rows = kv_dim,
        },
        FusedBf16SliceSpec{
            .label = "v_proj",
            .src_name = src_p + "self_attn.v_proj.weight",
            .expected_rows = kv_dim,
        },
    };
    if (auto r = append_text_linear(ckpt, options.embedding_precision,
                                    dst_p + "self_attn.qkv_proj.weight", qkv_slices,
                                    cfg.hidden_size, layer_i32, plan);
        !r.ok()) {
        return r;
    }

    if (auto r = append_dense_bf16("self_attn.q_norm.weight", head_1d); !r.ok()) {
        return r;
    }
    if (auto r = append_dense_bf16("self_attn.k_norm.weight", head_1d); !r.ok()) {
        return r;
    }

    const std::array<FusedBf16SliceSpec, 1> o_slice{
        FusedBf16SliceSpec{
            .label = "o_proj",
            .src_name = src_p + "self_attn.o_proj.weight",
            .expected_rows = cfg.hidden_size,
        },
    };
    if (auto r =
            append_text_linear(ckpt, options.embedding_precision, dst_p + "self_attn.o_proj.weight",
                               o_slice, q_dim, layer_i32, plan);
        !r.ok()) {
        return r;
    }

    if (auto r = append_dense_bf16("post_attention_layernorm.weight", hidden_1d); !r.ok()) {
        return r;
    }
    if (auto r = append_dense_bf16("pre_feedforward_layernorm.weight", hidden_1d); !r.ok()) {
        return r;
    }

    if (options.fuse_gate_up) {
        const std::array<FusedBf16SliceSpec, 2> gu_slices{
            FusedBf16SliceSpec{
                .label = "gate_proj",
                .src_name = src_p + "mlp.gate_proj.weight",
                .expected_rows = cfg.intermediate_size,
            },
            FusedBf16SliceSpec{
                .label = "up_proj",
                .src_name = src_p + "mlp.up_proj.weight",
                .expected_rows = cfg.intermediate_size,
            },
        };
        if (auto r = append_text_linear(ckpt, options.embedding_precision,
                                        dst_p + "mlp.gate_up_proj.weight", gu_slices,
                                        cfg.hidden_size, layer_i32, plan);
            !r.ok()) {
            return r;
        }
    } else {
        const std::array<FusedBf16SliceSpec, 1> gate_slice{
            FusedBf16SliceSpec{
                .label = "gate_proj",
                .src_name = src_p + "mlp.gate_proj.weight",
                .expected_rows = cfg.intermediate_size,
            },
        };
        const std::array<FusedBf16SliceSpec, 1> up_slice{
            FusedBf16SliceSpec{
                .label = "up_proj",
                .src_name = src_p + "mlp.up_proj.weight",
                .expected_rows = cfg.intermediate_size,
            },
        };
        if (auto r = append_text_linear(ckpt, options.embedding_precision,
                                        dst_p + "mlp.gate_proj.weight", gate_slice, cfg.hidden_size,
                                        layer_i32, plan);
            !r.ok()) {
            return r;
        }
        if (auto r =
                append_text_linear(ckpt, options.embedding_precision, dst_p + "mlp.up_proj.weight",
                                   up_slice, cfg.hidden_size, layer_i32, plan);
            !r.ok()) {
            return r;
        }
    }

    const std::array<FusedBf16SliceSpec, 1> down_slice{
        FusedBf16SliceSpec{
            .label = "down_proj",
            .src_name = src_p + "mlp.down_proj.weight",
            .expected_rows = cfg.hidden_size,
        },
    };
    if (auto r =
            append_text_linear(ckpt, options.embedding_precision, dst_p + "mlp.down_proj.weight",
                               down_slice, cfg.intermediate_size, layer_i32, plan);
        !r.ok()) {
        return r;
    }

    if (auto r = append_dense_bf16("post_feedforward_layernorm.weight", hidden_1d); !r.ok()) {
        return r;
    }
    if (auto r = append_dense_bf16("ple_block.per_layer_input_gate.weight", ple_gate_2d); !r.ok()) {
        return r;
    }
    if (auto r = append_dense_bf16("ple_block.per_layer_projection.weight", ple_proj_2d); !r.ok()) {
        return r;
    }
    if (auto r = append_dense_bf16("ple_block.post_per_layer_input_norm.weight", hidden_1d);
        !r.ok()) {
        return r;
    }
    return append_dense_bf16("layer_scalar", scalar_1d);
}

[[nodiscard]] Result<double> parse_vision_rope_theta(const nlohmann::json& vis_cfg) {
    if (const auto rp_it = vis_cfg.find("rope_parameters");
        rp_it != vis_cfg.end() && !rp_it->is_null()) {
        if (!rp_it->is_object()) {
            return Result<double>::failure("vision_config.rope_parameters must be a JSON object");
        }
        if (const auto rt_it = rp_it->find("rope_type");
            rt_it != rp_it->end() && !rt_it->is_null()) {
            if (!rt_it->is_string()) {
                return Result<double>::failure(
                    "vision_config.rope_parameters.rope_type must be a string");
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
        if (!read_pos_f64(*rp_it, "rope_theta", theta)) {
            return Result<double>::failure(
                "vision_config.rope_parameters missing valid positive rope_theta");
        }
        return Result<double>::success(theta);
    }

    double theta = 0.0;
    if (!read_pos_f64(vis_cfg, "rope_theta", theta)) {
        return Result<double>::failure("vision_config missing valid positive rope_theta");
    }
    return Result<double>::success(theta);
}

[[nodiscard]] Result<EmbeddingGemma2VisionConfig>
parse_vision_config(const nlohmann::json& hf_config, const nlohmann::json& vis_cfg,
                    uint32_t text_hidden_size) {
    EmbeddingGemma2VisionConfig out;
    out.vision_out_dim = text_hidden_size;

    if (!read_pos_u32(vis_cfg, "num_hidden_layers", out.num_layers) ||
        out.num_layers > kMaxHiddenLayers) {
        return Result<EmbeddingGemma2VisionConfig>::failure(
            "vision_config missing valid positive integer num_hidden_layers");
    }
    if (!read_pos_u32(vis_cfg, "hidden_size", out.hidden_size) ||
        !read_pos_u32(vis_cfg, "num_attention_heads", out.num_heads) ||
        !read_pos_u32(vis_cfg, "head_dim", out.head_dim) ||
        !read_pos_u32(vis_cfg, "intermediate_size", out.intermediate_size) ||
        !read_pos_u32(vis_cfg, "patch_size", out.patch_size) ||
        !read_pos_u32(vis_cfg, "pooling_kernel_size", out.pooling_kernel_size)) {
        return Result<EmbeddingGemma2VisionConfig>::failure(
            "vision_config missing required positive integer geometry fields");
    }
    out.num_kv_heads = out.num_heads;
    if (const auto kv_it = vis_cfg.find("num_key_value_heads");
        kv_it != vis_cfg.end() && !kv_it->is_null() &&
        (!read_pos_u32(vis_cfg, "num_key_value_heads", out.num_kv_heads) ||
         out.num_kv_heads != out.num_heads)) {
        return Result<EmbeddingGemma2VisionConfig>::failure(
            "vision_config.num_key_value_heads must equal num_attention_heads");
    }
    if (const auto pos_it = vis_cfg.find("position_embedding_size");
        pos_it != vis_cfg.end() && !pos_it->is_null() &&
        !read_pos_u32(vis_cfg, "position_embedding_size", out.position_embedding_size)) {
        return Result<EmbeddingGemma2VisionConfig>::failure(
            "vision_config.position_embedding_size must be a positive integer");
    }
    if (!read_pos_u32(vis_cfg, "max_soft_tokens", out.max_soft_tokens) &&
        !read_pos_u32(hf_config, "vision_soft_tokens_per_image", out.max_soft_tokens) &&
        !read_pos_u32(vis_cfg, "default_output_length", out.max_soft_tokens)) {
        return Result<EmbeddingGemma2VisionConfig>::failure(
            "config.json missing valid positive vision_soft_tokens_per_image / "
            "default_output_length");
    }
    if (!read_non_neg_u32(hf_config, "boi_token_id", out.boi_token_id) ||
        !read_non_neg_u32(hf_config, "image_token_id", out.image_token_id) ||
        !read_non_neg_u32(hf_config, "eoi_token_id", out.eoi_token_id)) {
        return Result<EmbeddingGemma2VisionConfig>::failure(
            "config.json missing required boi_token_id / image_token_id / eoi_token_id");
    }

    auto rope_res = parse_vision_rope_theta(vis_cfg);
    if (!rope_res.ok()) {
        return Result<EmbeddingGemma2VisionConfig>::failure(std::move(rope_res.error));
    }
    out.rope_theta = *rope_res.value;

    if (const auto eps_it = vis_cfg.find("rms_norm_eps");
        eps_it != vis_cfg.end() && !eps_it->is_null() &&
        !read_pos_f64(vis_cfg, "rms_norm_eps", out.rms_norm_eps)) {
        return Result<EmbeddingGemma2VisionConfig>::failure(
            "vision_config.rms_norm_eps must be a finite positive number");
    }

    auto std_res = parse_optional_json_bool(vis_cfg, "standardize");
    if (!std_res.ok()) {
        return Result<EmbeddingGemma2VisionConfig>::failure("vision_config." + std_res.error);
    }
    out.standardize = std_res.value->value_or(false);

    auto clip_res = parse_optional_json_bool(vis_cfg, "use_clipped_linears");
    if (!clip_res.ok()) {
        return Result<EmbeddingGemma2VisionConfig>::failure("vision_config." + clip_res.error);
    }
    out.use_clipped_linears = clip_res.value->value_or(false);
    if (out.use_clipped_linears) {
        return Result<EmbeddingGemma2VisionConfig>::failure(
            "vision_config.use_clipped_linears=true is not supported");
    }
    return Result<EmbeddingGemma2VisionConfig>::success(out);
}

[[nodiscard]] Result<bool> plan_vision_non_layer(const SafetensorsCheckpoint& ckpt,
                                                 std::string_view src_root,
                                                 EmbeddingGemma2VisionConfig& vcfg,
                                                 VisionPlan& vis) {
    uint64_t patch_area = 0ULL;
    uint64_t patch_dim = 0ULL;
    if (!checked_mul_u64(vcfg.patch_size, vcfg.patch_size, patch_area) ||
        !checked_mul_u64(patch_area, 3ULL, patch_dim)) {
        return Result<bool>::failure("vision patch dimension overflow");
    }

    const std::array<uint64_t, 2> input_proj_shape{vcfg.hidden_size, patch_dim};
    if (auto r = append_bf16_checked_tensor(
            ckpt, "model.vision_tower.patch_embedder.input_proj.weight",
            std::format("{}vision_tower.patch_embedder.input_proj.weight", src_root),
            kSectionVision, input_proj_shape, vis.section_size, vis.tensors);
        !r.ok()) {
        return r;
    }

    const std::string pos_src =
        std::format("{}vision_tower.patch_embedder.position_embedding_table", src_root);
    const TensorInfo* pos_info = ckpt.find(pos_src);
    if (pos_info == nullptr) {
        return Result<bool>::failure(std::format("missing required vision tensor '{}'", pos_src));
    }
    if (pos_info->shape.size() != 3U || pos_info->shape[0] != 2ULL || pos_info->shape[1] == 0ULL ||
        pos_info->shape[1] > std::numeric_limits<uint32_t>::max() ||
        pos_info->shape[2] != vcfg.hidden_size) {
        return Result<bool>::failure(std::format("vision tensor '{}' must have shape [2, P, {}]",
                                                 pos_src, vcfg.hidden_size));
    }
    if (vcfg.position_embedding_size == 0U) {
        vcfg.position_embedding_size = static_cast<uint32_t>(pos_info->shape[1]);
    } else if (pos_info->shape[1] != vcfg.position_embedding_size) {
        return Result<bool>::failure(std::format("vision tensor '{}' dim 1 ({}) does not match "
                                                 "vision_config.position_embedding_size ({})",
                                                 pos_src, pos_info->shape[1],
                                                 vcfg.position_embedding_size));
    }
    const std::array<uint64_t, 3> pos_shape{2ULL, vcfg.position_embedding_size, vcfg.hidden_size};
    if (auto r = append_bf16_checked_tensor(
            ckpt, "model.vision_tower.patch_embedder.position_embedding_table", pos_src,
            kSectionVision, pos_shape, vis.section_size, vis.tensors);
        !r.ok()) {
        return r;
    }

    if (vcfg.standardize) {
        const std::array<uint64_t, 1> hidden_shape{vcfg.hidden_size};
        if (auto r = append_bf16_checked_tensor(ckpt, "model.vision_tower.std_bias",
                                                std::format("{}vision_tower.std_bias", src_root),
                                                kSectionVision, hidden_shape, vis.section_size,
                                                vis.tensors);
            !r.ok()) {
            return r;
        }
        if (auto r = append_bf16_checked_tensor(ckpt, "model.vision_tower.std_scale",
                                                std::format("{}vision_tower.std_scale", src_root),
                                                kSectionVision, hidden_shape, vis.section_size,
                                                vis.tensors);
            !r.ok()) {
            return r;
        }
    }

    const std::array<uint64_t, 2> embed_proj_shape{vcfg.vision_out_dim, vcfg.hidden_size};
    return append_bf16_checked_tensor(
        ckpt, "model.embed_vision.embedding_projection.weight",
        std::format("{}embed_vision.embedding_projection.weight", src_root), kSectionVision,
        embed_proj_shape, vis.section_size, vis.tensors);
}

[[nodiscard]] Result<bool> plan_vision_layer(const SafetensorsCheckpoint& ckpt,
                                             std::string_view src_root,
                                             const EmbeddingGemma2VisionConfig& vcfg,
                                             uint32_t layer_idx, VisionPlan& vis) {
    const auto layer_i32 = static_cast<int32_t>(layer_idx);
    const std::string dst_p = std::format("model.vision_tower.encoder.layers.{}.", layer_idx);
    const std::string src_p = std::format("{}vision_tower.encoder.layers.{}.", src_root, layer_idx);

    uint64_t q_dim = 0ULL;
    uint64_t kv_dim = 0ULL;
    if (!checked_mul_u64(vcfg.num_heads, vcfg.head_dim, q_dim) ||
        !checked_mul_u64(vcfg.num_kv_heads, vcfg.head_dim, kv_dim)) {
        return Result<bool>::failure("vision layer dimension overflow");
    }

    const std::array<uint64_t, 1> hidden_1d{vcfg.hidden_size};
    const std::array<uint64_t, 1> head_1d{vcfg.head_dim};
    const std::array<uint64_t, 2> o_shape{vcfg.hidden_size, q_dim};
    const std::array<uint64_t, 2> down_shape{vcfg.hidden_size, vcfg.intermediate_size};

    if (auto r = append_bf16_checked_tensor(ckpt, dst_p + "input_layernorm.weight",
                                            src_p + "input_layernorm.weight", kSectionVision,
                                            hidden_1d, vis.section_size, vis.tensors, layer_i32);
        !r.ok()) {
        return r;
    }

    const std::array<FusedBf16SliceSpec, 3> qkv_slices{
        FusedBf16SliceSpec{
            .label = "q_proj",
            .src_name = src_p + "self_attn.q_proj.linear.weight",
            .expected_rows = q_dim,
        },
        FusedBf16SliceSpec{
            .label = "k_proj",
            .src_name = src_p + "self_attn.k_proj.linear.weight",
            .expected_rows = kv_dim,
        },
        FusedBf16SliceSpec{
            .label = "v_proj",
            .src_name = src_p + "self_attn.v_proj.linear.weight",
            .expected_rows = kv_dim,
        },
    };
    if (auto r = append_fused_bf16_tensor(ckpt, dst_p + "self_attn.qkv_proj.weight", kSectionVision,
                                          qkv_slices, vcfg.hidden_size, vis.section_size,
                                          vis.tensors, layer_i32);
        !r.ok()) {
        return r;
    }

    if (auto r = append_bf16_checked_tensor(ckpt, dst_p + "self_attn.q_norm.weight",
                                            src_p + "self_attn.q_norm.weight", kSectionVision,
                                            head_1d, vis.section_size, vis.tensors, layer_i32);
        !r.ok()) {
        return r;
    }
    if (auto r = append_bf16_checked_tensor(ckpt, dst_p + "self_attn.k_norm.weight",
                                            src_p + "self_attn.k_norm.weight", kSectionVision,
                                            head_1d, vis.section_size, vis.tensors, layer_i32);
        !r.ok()) {
        return r;
    }
    if (auto r = append_bf16_checked_tensor(
            ckpt, dst_p + "self_attn.o_proj.weight", src_p + "self_attn.o_proj.linear.weight",
            kSectionVision, o_shape, vis.section_size, vis.tensors, layer_i32);
        !r.ok()) {
        return r;
    }
    if (auto r =
            append_bf16_checked_tensor(ckpt, dst_p + "post_attention_layernorm.weight",
                                       src_p + "post_attention_layernorm.weight", kSectionVision,
                                       hidden_1d, vis.section_size, vis.tensors, layer_i32);
        !r.ok()) {
        return r;
    }
    if (auto r =
            append_bf16_checked_tensor(ckpt, dst_p + "pre_feedforward_layernorm.weight",
                                       src_p + "pre_feedforward_layernorm.weight", kSectionVision,
                                       hidden_1d, vis.section_size, vis.tensors, layer_i32);
        !r.ok()) {
        return r;
    }

    const std::array<FusedBf16SliceSpec, 2> gu_slices{
        FusedBf16SliceSpec{
            .label = "gate_proj",
            .src_name = src_p + "mlp.gate_proj.linear.weight",
            .expected_rows = vcfg.intermediate_size,
        },
        FusedBf16SliceSpec{
            .label = "up_proj",
            .src_name = src_p + "mlp.up_proj.linear.weight",
            .expected_rows = vcfg.intermediate_size,
        },
    };
    if (auto r = append_fused_bf16_tensor(ckpt, dst_p + "mlp.gate_up_proj.weight", kSectionVision,
                                          gu_slices, vcfg.hidden_size, vis.section_size,
                                          vis.tensors, layer_i32);
        !r.ok()) {
        return r;
    }

    if (auto r = append_bf16_checked_tensor(ckpt, dst_p + "mlp.down_proj.weight",
                                            src_p + "mlp.down_proj.linear.weight", kSectionVision,
                                            down_shape, vis.section_size, vis.tensors, layer_i32);
        !r.ok()) {
        return r;
    }
    return append_bf16_checked_tensor(ckpt, dst_p + "post_feedforward_layernorm.weight",
                                      src_p + "post_feedforward_layernorm.weight", kSectionVision,
                                      hidden_1d, vis.section_size, vis.tensors, layer_i32);
}

[[nodiscard]] Result<std::optional<VisionPlan>>
plan_optional_vision(const SafetensorsCheckpoint& ckpt, std::string_view src_root,
                     const nlohmann::json& hf_config, uint32_t text_hidden_size) {
    const bool has_tensors = checkpoint_has_tower(ckpt, src_root, "vision_tower.");
    const auto vis_it = hf_config.find("vision_config");
    if (!has_tensors) {
        return Result<std::optional<VisionPlan>>::success(std::nullopt);
    }
    if (vis_it == hf_config.end() || !vis_it->is_object()) {
        return Result<std::optional<VisionPlan>>::failure(
            "checkpoint contains vision_tower tensors but config.json is missing vision_config");
    }

    auto vcfg_res = parse_vision_config(hf_config, *vis_it, text_hidden_size);
    if (!vcfg_res.ok()) {
        return Result<std::optional<VisionPlan>>::failure(std::move(vcfg_res.error));
    }
    EmbeddingGemma2VisionConfig vcfg = *vcfg_res.value;

    VisionPlan vis;
    const size_t non_layer_count = vcfg.standardize ? 5U : 3U;
    vis.tensors.reserve(non_layer_count + (static_cast<size_t>(vcfg.num_layers) * 10U));

    if (auto r = plan_vision_non_layer(ckpt, src_root, vcfg, vis); !r.ok()) {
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
        if (auto r = plan_vision_layer(ckpt, src_root, vcfg, l, vis); !r.ok()) {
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

[[nodiscard]] Result<bool> parse_audio_processor_fields(const nlohmann::json& processor_config,
                                                        EmbeddingGemma2AudioConfig& out) {
    if (processor_config.is_null()) {
        return Result<bool>::success(true);
    }
    if (!processor_config.is_object()) {
        return Result<bool>::failure("processor_config.json root must be a JSON object");
    }
    if (const auto ms_it = processor_config.find("audio_ms_per_token");
        ms_it != processor_config.end() && !ms_it->is_null() &&
        !read_pos_u32(processor_config, "audio_ms_per_token", out.audio_ms_per_token)) {
        return Result<bool>::failure(
            "processor_config.json audio_ms_per_token must be a positive integer");
    }
    if (const auto fe_it = processor_config.find("feature_extractor");
        fe_it != processor_config.end() && !fe_it->is_null()) {
        if (!fe_it->is_object()) {
            return Result<bool>::failure(
                "processor_config.json feature_extractor must be a JSON object");
        }
        if (const auto it = fe_it->find("sampling_rate");
            it != fe_it->end() && !it->is_null() &&
            !read_pos_u32(*fe_it, "sampling_rate", out.sampling_rate)) {
            return Result<bool>::failure("feature_extractor.sampling_rate must be positive");
        }
        if (const auto it = fe_it->find("feature_size");
            it != fe_it->end() && !it->is_null() &&
            !read_pos_u32(*fe_it, "feature_size", out.feature_size)) {
            return Result<bool>::failure("feature_extractor.feature_size must be positive");
        }
        if (const auto it = fe_it->find("frame_length");
            it != fe_it->end() && !it->is_null() &&
            !read_pos_u32(*fe_it, "frame_length", out.frame_length)) {
            return Result<bool>::failure("feature_extractor.frame_length must be positive");
        }
        if (const auto it = fe_it->find("hop_length");
            it != fe_it->end() && !it->is_null() &&
            !read_pos_u32(*fe_it, "hop_length", out.hop_length)) {
            return Result<bool>::failure("feature_extractor.hop_length must be positive");
        }
        if (const auto it = fe_it->find("fft_length");
            it != fe_it->end() && !it->is_null() &&
            !read_pos_u32(*fe_it, "fft_length", out.fft_length)) {
            return Result<bool>::failure("feature_extractor.fft_length must be positive");
        }
    }
    return Result<bool>::success(true);
}

[[nodiscard]] Result<EmbeddingGemma2AudioConfig>
parse_audio_config(const nlohmann::json& hf_config, const nlohmann::json& aud_cfg,
                   const nlohmann::json& processor_config, uint32_t text_hidden_size) {
    EmbeddingGemma2AudioConfig out;
    out.audio_out_dim = text_hidden_size;

    if (!read_pos_u32(aud_cfg, "num_hidden_layers", out.num_layers) ||
        out.num_layers > kMaxHiddenLayers ||
        !read_pos_u32(aud_cfg, "hidden_size", out.hidden_size) ||
        !read_pos_u32(aud_cfg, "num_attention_heads", out.num_heads) ||
        !read_pos_u32(aud_cfg, "output_proj_dims", out.output_proj_dims) ||
        !read_pos_u32(aud_cfg, "conv_kernel_size", out.conv_kernel_size) ||
        !read_pos_u32(aud_cfg, "attention_chunk_size", out.attention_chunk_size) ||
        !read_pos_u32(aud_cfg, "attention_context_left", out.attention_context_left)) {
        return Result<EmbeddingGemma2AudioConfig>::failure(
            "audio_config missing required positive integer geometry fields");
    }
    if ((out.hidden_size % out.num_heads) != 0U) {
        return Result<EmbeddingGemma2AudioConfig>::failure(
            "audio_config.hidden_size must be divisible by num_attention_heads");
    }
    out.head_dim = out.hidden_size / out.num_heads;
    if (!read_pos_u32(aud_cfg, "intermediate_size", out.intermediate_size)) {
        uint64_t ffn = 0ULL;
        if (!checked_mul_u64(out.hidden_size, 4ULL, ffn) ||
            ffn > std::numeric_limits<uint32_t>::max()) {
            return Result<EmbeddingGemma2AudioConfig>::failure(
                "audio_config intermediate_size overflow");
        }
        out.intermediate_size = static_cast<uint32_t>(ffn);
    }
    if (const auto r_it = aud_cfg.find("attention_context_right");
        r_it != aud_cfg.end() && !r_it->is_null() &&
        !read_non_neg_u32(aud_cfg, "attention_context_right", out.attention_context_right)) {
        return Result<EmbeddingGemma2AudioConfig>::failure(
            "audio_config.attention_context_right must be a non-negative integer");
    }

    const auto sc_it = aud_cfg.find("subsampling_conv_channels");
    if (sc_it == aud_cfg.end() || !sc_it->is_array() || sc_it->size() != 2U) {
        return Result<EmbeddingGemma2AudioConfig>::failure(
            "audio_config.subsampling_conv_channels must be a 2-element positive integer array");
    }
    uint64_t c0 = 0ULL;
    uint64_t c1 = 0ULL;
    if (!parse_u64((*sc_it)[0], c0) || c0 == 0ULL || c0 > std::numeric_limits<uint32_t>::max() ||
        !parse_u64((*sc_it)[1], c1) || c1 == 0ULL || c1 > std::numeric_limits<uint32_t>::max()) {
        return Result<EmbeddingGemma2AudioConfig>::failure(
            "audio_config.subsampling_conv_channels entries must be positive uint32 integers");
    }
    out.subsampling_c0 = static_cast<uint32_t>(c0);
    out.subsampling_c1 = static_cast<uint32_t>(c1);

    if (const auto it = aud_cfg.find("attention_logit_cap");
        it != aud_cfg.end() && !it->is_null() &&
        !read_pos_f64(aud_cfg, "attention_logit_cap", out.attention_logit_cap)) {
        return Result<EmbeddingGemma2AudioConfig>::failure(
            "audio_config.attention_logit_cap must be a finite positive number");
    }
    if (const auto it = aud_cfg.find("attention_invalid_logits_value");
        it != aud_cfg.end() && !it->is_null() &&
        !read_finite_f64(aud_cfg, "attention_invalid_logits_value",
                         out.attention_invalid_logits_value)) {
        return Result<EmbeddingGemma2AudioConfig>::failure(
            "audio_config.attention_invalid_logits_value must be a finite number");
    }
    if (const auto it = aud_cfg.find("gradient_clipping");
        it != aud_cfg.end() && !it->is_null() &&
        !read_pos_f64(aud_cfg, "gradient_clipping", out.gradient_clipping)) {
        return Result<EmbeddingGemma2AudioConfig>::failure(
            "audio_config.gradient_clipping must be a finite positive number");
    }
    if (const auto it = aud_cfg.find("residual_weight");
        it != aud_cfg.end() && !it->is_null() &&
        !read_pos_f64(aud_cfg, "residual_weight", out.residual_weight)) {
        return Result<EmbeddingGemma2AudioConfig>::failure(
            "audio_config.residual_weight must be a finite positive number");
    }
    if (const auto it = aud_cfg.find("rms_norm_eps");
        it != aud_cfg.end() && !it->is_null() &&
        !read_pos_f64(aud_cfg, "rms_norm_eps", out.rms_norm_eps)) {
        return Result<EmbeddingGemma2AudioConfig>::failure(
            "audio_config.rms_norm_eps must be a finite positive number");
    }

    auto clip_res = parse_optional_json_bool(aud_cfg, "use_clipped_linears");
    if (!clip_res.ok()) {
        return Result<EmbeddingGemma2AudioConfig>::failure("audio_config." + clip_res.error);
    }
    out.use_clipped_linears = clip_res.value->value_or(true);
    if (!out.use_clipped_linears) {
        return Result<EmbeddingGemma2AudioConfig>::failure(
            "audio_config.use_clipped_linears=false is not supported for embedding_gemma2");
    }

    if (!read_non_neg_u32(hf_config, "boa_token_id", out.boa_token_id) ||
        !read_non_neg_u32(hf_config, "audio_token_id", out.audio_token_id)) {
        return Result<EmbeddingGemma2AudioConfig>::failure(
            "config.json missing required boa_token_id / audio_token_id");
    }
    auto eoa_res = parse_eoa_token_id(hf_config);
    if (!eoa_res.ok()) {
        return Result<EmbeddingGemma2AudioConfig>::failure(std::move(eoa_res.error));
    }
    out.eoa_token_id = *eoa_res.value;

    if (auto proc_res = parse_audio_processor_fields(processor_config, out); !proc_res.ok()) {
        return Result<EmbeddingGemma2AudioConfig>::failure(std::move(proc_res.error));
    }
    return Result<EmbeddingGemma2AudioConfig>::success(out);
}

[[nodiscard]] Result<float> read_bf16_scalar_checked(const SafetensorsCheckpoint& ckpt,
                                                     std::string_view src_name) {
    auto bytes_res = ckpt.tensor_bytes(src_name);
    if (!bytes_res.ok()) {
        return Result<float>::failure(std::move(bytes_res.error));
    }
    if (bytes_res.value->size() != sizeof(uint16_t)) {
        return Result<float>::failure(
            std::format("audio clamp scalar '{}' must be 2 bytes BF16", src_name));
    }
    uint16_t raw = 0U;
    std::memcpy(&raw, bytes_res.value->data(), sizeof(raw));
    if ((raw & 0x7F80U) == 0x7F80U) {
        return Result<float>::failure(
            std::format("non-finite BF16 audio clamp scalar '{}' (0x{:04X})", src_name, raw));
    }
    return Result<float>::success(bf16_bits_to_f32(raw));
}

[[nodiscard]] Result<bool> append_audio_clipped_linear(const SafetensorsCheckpoint& ckpt,
                                                       std::string_view dst_base,
                                                       std::string_view src_base, uint64_t rows,
                                                       uint64_t cols, int32_t layer_i32,
                                                       AudioPlan& aud) {
    const std::array<uint64_t, 2> weight_shape{rows, cols};
    const std::array<uint64_t, 1> scalar_shape{1ULL};

    if (auto r =
            append_bf16_checked_tensor(ckpt, std::format("{}.linear.weight", dst_base),
                                       std::format("{}.linear.weight", src_base), kSectionAudio,
                                       weight_shape, aud.section_size, aud.tensors, layer_i32);
        !r.ok()) {
        return r;
    }

    const std::string in_min_src = std::format("{}.input_min", src_base);
    const std::string in_max_src = std::format("{}.input_max", src_base);
    const std::string out_min_src = std::format("{}.output_min", src_base);
    const std::string out_max_src = std::format("{}.output_max", src_base);

    const auto check_and_append_pair = [&](std::string_view min_suffix, std::string_view max_suffix,
                                           std::string_view min_src,
                                           std::string_view max_src) -> Result<bool> {
        if (auto r = append_bf16_checked_tensor(ckpt, std::format("{}.{}", dst_base, min_suffix),
                                                min_src, kSectionAudio, scalar_shape,
                                                aud.section_size, aud.tensors, layer_i32);
            !r.ok()) {
            return r;
        }
        if (auto r = append_bf16_checked_tensor(ckpt, std::format("{}.{}", dst_base, max_suffix),
                                                max_src, kSectionAudio, scalar_shape,
                                                aud.section_size, aud.tensors, layer_i32);
            !r.ok()) {
            return r;
        }
        auto min_v = read_bf16_scalar_checked(ckpt, min_src);
        if (!min_v.ok()) {
            return Result<bool>::failure(std::move(min_v.error));
        }
        auto max_v = read_bf16_scalar_checked(ckpt, max_src);
        if (!max_v.ok()) {
            return Result<bool>::failure(std::move(max_v.error));
        }
        if (*min_v.value > *max_v.value) {
            return Result<bool>::failure(std::format("audio clamp pair '{}' has {} ({}) > {} ({})",
                                                     src_base, min_suffix, *min_v.value, max_suffix,
                                                     *max_v.value));
        }
        return Result<bool>::success(true);
    };

    if (auto r = check_and_append_pair("input_min", "input_max", in_min_src, in_max_src); !r.ok()) {
        return r;
    }
    return check_and_append_pair("output_min", "output_max", out_min_src, out_max_src);
}

[[nodiscard]] Result<bool> plan_audio_non_layer(const SafetensorsCheckpoint& ckpt,
                                                std::string_view src_root,
                                                const EmbeddingGemma2AudioConfig& acfg,
                                                AudioPlan& aud) {
    const uint64_t f_after_l0 = (static_cast<uint64_t>(acfg.feature_size) + 1ULL) / 2ULL;
    const uint64_t f_after_l1 = (f_after_l0 + 1ULL) / 2ULL;
    uint64_t sscp_in_dim = 0ULL;
    if (!checked_mul_u64(acfg.subsampling_c1, f_after_l1, sscp_in_dim)) {
        return Result<bool>::failure("audio subsample_conv_projection dimension overflow");
    }

    const std::string dst_sscp = "model.audio_tower.subsample_conv_projection.";
    const std::string src_sscp = std::format("{}audio_tower.subsample_conv_projection.", src_root);

    const std::array<uint64_t, 4> c0_shape{acfg.subsampling_c0, 1ULL, 3ULL, 3ULL};
    const std::array<uint64_t, 1> n0_shape{acfg.subsampling_c0};
    const std::array<uint64_t, 4> c1_shape{acfg.subsampling_c1, acfg.subsampling_c0, 3ULL, 3ULL};
    const std::array<uint64_t, 1> n1_shape{acfg.subsampling_c1};
    const std::array<uint64_t, 2> in_proj_shape{acfg.hidden_size, sscp_in_dim};
    const std::array<uint64_t, 2> out_proj_w_shape{acfg.output_proj_dims, acfg.hidden_size};
    const std::array<uint64_t, 1> out_proj_b_shape{acfg.output_proj_dims};
    const std::array<uint64_t, 2> emb_proj_shape{acfg.audio_out_dim, acfg.output_proj_dims};

    if (auto r = append_bf16_checked_tensor(ckpt, dst_sscp + "layer0.conv.weight",
                                            src_sscp + "layer0.conv.weight", kSectionAudio,
                                            c0_shape, aud.section_size, aud.tensors);
        !r.ok()) {
        return r;
    }
    if (auto r = append_bf16_checked_tensor(ckpt, dst_sscp + "layer0.norm.weight",
                                            src_sscp + "layer0.norm.weight", kSectionAudio,
                                            n0_shape, aud.section_size, aud.tensors);
        !r.ok()) {
        return r;
    }
    if (auto r = append_bf16_checked_tensor(ckpt, dst_sscp + "layer1.conv.weight",
                                            src_sscp + "layer1.conv.weight", kSectionAudio,
                                            c1_shape, aud.section_size, aud.tensors);
        !r.ok()) {
        return r;
    }
    if (auto r = append_bf16_checked_tensor(ckpt, dst_sscp + "layer1.norm.weight",
                                            src_sscp + "layer1.norm.weight", kSectionAudio,
                                            n1_shape, aud.section_size, aud.tensors);
        !r.ok()) {
        return r;
    }
    if (auto r = append_bf16_checked_tensor(ckpt, dst_sscp + "input_proj_linear.weight",
                                            src_sscp + "input_proj_linear.weight", kSectionAudio,
                                            in_proj_shape, aud.section_size, aud.tensors);
        !r.ok()) {
        return r;
    }
    if (auto r = append_bf16_checked_tensor(
            ckpt, "model.audio_tower.output_proj.weight",
            std::format("{}audio_tower.output_proj.weight", src_root), kSectionAudio,
            out_proj_w_shape, aud.section_size, aud.tensors);
        !r.ok()) {
        return r;
    }
    if (auto r = append_bf16_checked_tensor(ckpt, "model.audio_tower.output_proj.bias",
                                            std::format("{}audio_tower.output_proj.bias", src_root),
                                            kSectionAudio, out_proj_b_shape, aud.section_size,
                                            aud.tensors);
        !r.ok()) {
        return r;
    }
    return append_bf16_checked_tensor(
        ckpt, "model.embed_audio.embedding_projection.weight",
        std::format("{}embed_audio.embedding_projection.weight", src_root), kSectionAudio,
        emb_proj_shape, aud.section_size, aud.tensors);
}

[[nodiscard]] Result<bool> plan_audio_ffn(const SafetensorsCheckpoint& ckpt,
                                          const EmbeddingGemma2AudioConfig& acfg,
                                          std::string_view dst_p, std::string_view src_p,
                                          std::string_view ff_name, int32_t layer_i32,
                                          AudioPlan& aud) {
    const std::array<uint64_t, 1> hidden_1d{acfg.hidden_size};
    const std::string dst_ff = std::format("{}{}", dst_p, ff_name);
    const std::string src_ff = std::format("{}{}", src_p, ff_name);

    if (auto r = append_bf16_checked_tensor(ckpt, dst_ff + ".pre_layer_norm.weight",
                                            src_ff + ".pre_layer_norm.weight", kSectionAudio,
                                            hidden_1d, aud.section_size, aud.tensors, layer_i32);
        !r.ok()) {
        return r;
    }
    if (auto r =
            append_audio_clipped_linear(ckpt, dst_ff + ".ffw_layer_1", src_ff + ".ffw_layer_1",
                                        acfg.intermediate_size, acfg.hidden_size, layer_i32, aud);
        !r.ok()) {
        return r;
    }
    if (auto r =
            append_audio_clipped_linear(ckpt, dst_ff + ".ffw_layer_2", src_ff + ".ffw_layer_2",
                                        acfg.hidden_size, acfg.intermediate_size, layer_i32, aud);
        !r.ok()) {
        return r;
    }
    return append_bf16_checked_tensor(ckpt, dst_ff + ".post_layer_norm.weight",
                                      src_ff + ".post_layer_norm.weight", kSectionAudio, hidden_1d,
                                      aud.section_size, aud.tensors, layer_i32);
}

[[nodiscard]] Result<bool> plan_audio_layer(const SafetensorsCheckpoint& ckpt,
                                            std::string_view src_root,
                                            const EmbeddingGemma2AudioConfig& acfg,
                                            uint32_t layer_idx, AudioPlan& aud) {
    const auto layer_i32 = static_cast<int32_t>(layer_idx);
    const std::string dst_p = std::format("model.audio_tower.layers.{}.", layer_idx);
    const std::string src_p = std::format("{}audio_tower.layers.{}.", src_root, layer_idx);

    const std::array<uint64_t, 1> hidden_1d{acfg.hidden_size};
    const std::array<uint64_t, 1> head_1d{acfg.head_dim};
    const std::array<uint64_t, 2> sq_2d{acfg.hidden_size, acfg.hidden_size};
    const std::array<uint64_t, 3> dw_3d{acfg.hidden_size, 1ULL, acfg.conv_kernel_size};

    // 1. feed_forward1
    if (auto r = plan_audio_ffn(ckpt, acfg, dst_p, src_p, "feed_forward1", layer_i32, aud);
        !r.ok()) {
        return r;
    }
    // 2. norm_pre_attn
    if (auto r = append_bf16_checked_tensor(ckpt, dst_p + "norm_pre_attn.weight",
                                            src_p + "norm_pre_attn.weight", kSectionAudio,
                                            hidden_1d, aud.section_size, aud.tensors, layer_i32);
        !r.ok()) {
        return r;
    }
    // 3. self_attn (per_dim_scale, q_proj, k_proj, v_proj, relative_k_proj, post)
    if (auto r = append_bf16_checked_tensor(ckpt, dst_p + "self_attn.per_dim_scale",
                                            src_p + "self_attn.per_dim_scale", kSectionAudio,
                                            head_1d, aud.section_size, aud.tensors, layer_i32);
        !r.ok()) {
        return r;
    }
    for (const std::string_view proj : {"q_proj", "k_proj", "v_proj"}) {
        if (auto r =
                append_audio_clipped_linear(ckpt, std::format("{}self_attn.{}", dst_p, proj),
                                            std::format("{}self_attn.{}", src_p, proj),
                                            acfg.hidden_size, acfg.hidden_size, layer_i32, aud);
            !r.ok()) {
            return r;
        }
    }
    if (auto r =
            append_bf16_checked_tensor(ckpt, dst_p + "self_attn.relative_k_proj.weight",
                                       src_p + "self_attn.relative_k_proj.weight", kSectionAudio,
                                       sq_2d, aud.section_size, aud.tensors, layer_i32);
        !r.ok()) {
        return r;
    }
    if (auto r =
            append_audio_clipped_linear(ckpt, dst_p + "self_attn.post", src_p + "self_attn.post",
                                        acfg.hidden_size, acfg.hidden_size, layer_i32, aud);
        !r.ok()) {
        return r;
    }
    // 4. norm_post_attn
    if (auto r = append_bf16_checked_tensor(ckpt, dst_p + "norm_post_attn.weight",
                                            src_p + "norm_post_attn.weight", kSectionAudio,
                                            hidden_1d, aud.section_size, aud.tensors, layer_i32);
        !r.ok()) {
        return r;
    }
    // 5. lconv1d
    if (auto r = append_bf16_checked_tensor(ckpt, dst_p + "lconv1d.pre_layer_norm.weight",
                                            src_p + "lconv1d.pre_layer_norm.weight", kSectionAudio,
                                            hidden_1d, aud.section_size, aud.tensors, layer_i32);
        !r.ok()) {
        return r;
    }
    uint64_t lconv_start_rows = 0ULL;
    if (!checked_mul_u64(acfg.hidden_size, 2ULL, lconv_start_rows)) {
        return Result<bool>::failure("audio lconv1d dimension overflow");
    }
    if (auto r = append_audio_clipped_linear(ckpt, dst_p + "lconv1d.linear_start",
                                             src_p + "lconv1d.linear_start", lconv_start_rows,
                                             acfg.hidden_size, layer_i32, aud);
        !r.ok()) {
        return r;
    }
    if (auto r =
            append_bf16_checked_tensor(ckpt, dst_p + "lconv1d.depthwise_conv1d.weight",
                                       src_p + "lconv1d.depthwise_conv1d.weight", kSectionAudio,
                                       dw_3d, aud.section_size, aud.tensors, layer_i32);
        !r.ok()) {
        return r;
    }
    if (auto r = append_bf16_checked_tensor(ckpt, dst_p + "lconv1d.conv_norm.weight",
                                            src_p + "lconv1d.conv_norm.weight", kSectionAudio,
                                            hidden_1d, aud.section_size, aud.tensors, layer_i32);
        !r.ok()) {
        return r;
    }
    if (auto r = append_audio_clipped_linear(ckpt, dst_p + "lconv1d.linear_end",
                                             src_p + "lconv1d.linear_end", acfg.hidden_size,
                                             acfg.hidden_size, layer_i32, aud);
        !r.ok()) {
        return r;
    }
    // 6. feed_forward2
    if (auto r = plan_audio_ffn(ckpt, acfg, dst_p, src_p, "feed_forward2", layer_i32, aud);
        !r.ok()) {
        return r;
    }
    // 7. norm_out
    return append_bf16_checked_tensor(ckpt, dst_p + "norm_out.weight", src_p + "norm_out.weight",
                                      kSectionAudio, hidden_1d, aud.section_size, aud.tensors,
                                      layer_i32);
}

[[nodiscard]] Result<std::optional<AudioPlan>>
plan_optional_audio(const SafetensorsCheckpoint& ckpt, std::string_view src_root,
                    const nlohmann::json& hf_config, const nlohmann::json& processor_config,
                    uint32_t text_hidden_size) {
    const bool has_tensors = checkpoint_has_tower(ckpt, src_root, "audio_tower.");
    const auto aud_it = hf_config.find("audio_config");
    if (!has_tensors) {
        return Result<std::optional<AudioPlan>>::success(std::nullopt);
    }
    if (aud_it == hf_config.end() || !aud_it->is_object()) {
        return Result<std::optional<AudioPlan>>::failure(
            "checkpoint contains audio_tower tensors but config.json is missing audio_config");
    }

    auto acfg_res = parse_audio_config(hf_config, *aud_it, processor_config, text_hidden_size);
    if (!acfg_res.ok()) {
        return Result<std::optional<AudioPlan>>::failure(std::move(acfg_res.error));
    }
    const EmbeddingGemma2AudioConfig& acfg = *acfg_res.value;

    AudioPlan aud;
    aud.tensors.reserve(8U + (static_cast<size_t>(acfg.num_layers) * 62U));

    if (auto r = plan_audio_non_layer(ckpt, src_root, acfg, aud); !r.ok()) {
        return Result<std::optional<AudioPlan>>::failure(std::move(r.error));
    }
    uint64_t non_layer_bytes = 0ULL;
    if (!checked_round_up_u64(aud.section_size, kWarpPlaneAlign, non_layer_bytes)) {
        return Result<std::optional<AudioPlan>>::failure("audio section non_layer_bytes overflow");
    }
    aud.section_size = non_layer_bytes;

    std::vector<uint64_t> layer_offsets;
    std::vector<uint64_t> layer_sizes;
    layer_offsets.reserve(acfg.num_layers);
    layer_sizes.reserve(acfg.num_layers);
    uint64_t max_layer_bytes = 0ULL;

    for (uint32_t l = 0U; l < acfg.num_layers; ++l) {
        const uint64_t layer_start = aud.section_size;
        if (auto r = plan_audio_layer(ckpt, src_root, acfg, l, aud); !r.ok()) {
            return Result<std::optional<AudioPlan>>::failure(std::move(r.error));
        }
        uint64_t layer_end = 0ULL;
        if (!checked_round_up_u64(aud.section_size, kWarpPlaneAlign, layer_end)) {
            return Result<std::optional<AudioPlan>>::failure("audio layer alignment overflow");
        }
        aud.section_size = layer_end;
        const uint64_t layer_size = layer_end - layer_start;
        layer_offsets.push_back(layer_start);
        layer_sizes.push_back(layer_size);
        max_layer_bytes = std::max(max_layer_bytes, layer_size);
    }

    nlohmann::json subsampling_channels =
        nlohmann::json::array({acfg.subsampling_c0, acfg.subsampling_c1});
    aud.audio_meta = nlohmann::json{
        {"kind", "mel128"},
        {"num_layers", acfg.num_layers},
        {"hidden_size", acfg.hidden_size},
        {"num_heads", acfg.num_heads},
        {"head_dim", acfg.head_dim},
        {"intermediate_size", acfg.intermediate_size},
        {"output_proj_dims", acfg.output_proj_dims},
        {"audio_out_dim", acfg.audio_out_dim},
        {"conv_kernel_size", acfg.conv_kernel_size},
        {"subsampling_conv_channels", std::move(subsampling_channels)},
        {"attention_chunk_size", acfg.attention_chunk_size},
        {"attention_context_left", acfg.attention_context_left},
        {"attention_context_right", acfg.attention_context_right},
        {"attention_logit_cap", acfg.attention_logit_cap},
        {"attention_invalid_logits_value", acfg.attention_invalid_logits_value},
        {"gradient_clipping", acfg.gradient_clipping},
        {"residual_weight", acfg.residual_weight},
        {"rms_norm_eps", acfg.rms_norm_eps},
        {"use_clipped_linears", acfg.use_clipped_linears},
        {"sampling_rate", acfg.sampling_rate},
        {"feature_size", acfg.feature_size},
        {"frame_length", acfg.frame_length},
        {"hop_length", acfg.hop_length},
        {"fft_length", acfg.fft_length},
        {"max_samples_16k", acfg.max_samples_16k},
        {"max_soft_tokens", acfg.max_soft_tokens},
        {"audio_ms_per_token", acfg.audio_ms_per_token},
        {"boa_token_id", acfg.boa_token_id},
        {"audio_token_id", acfg.audio_token_id},
        {"eoa_token_id", acfg.eoa_token_id},
        {"non_layer_bytes", non_layer_bytes},
        {"layer_offsets", std::move(layer_offsets)},
        {"layer_sizes", std::move(layer_sizes)},
        {"max_layer_bytes", max_layer_bytes},
    };
    return Result<std::optional<AudioPlan>>::success(std::move(aud));
}

[[nodiscard]] nlohmann::json build_mrl_dims_json(uint32_t embedding_dim) {
    nlohmann::json dims = nlohmann::json::array();
    if (embedding_dim == 768U) {
        dims = nlohmann::json::array({768U, 512U, 256U, 128U});
        return dims;
    }
    dims.push_back(embedding_dim);
    return dims;
}

[[nodiscard]] Result<nlohmann::json> extract_task_prompts(const nlohmann::json& st_cfg) {
    if (st_cfg.is_null()) {
        return Result<nlohmann::json>::success(nlohmann::json(nullptr));
    }
    if (!st_cfg.is_object()) {
        return Result<nlohmann::json>::failure(
            "config_sentence_transformers.json root must be a JSON object");
    }
    const auto p_it = st_cfg.find("prompts");
    if (p_it == st_cfg.end() || p_it->is_null()) {
        return Result<nlohmann::json>::success(nlohmann::json(nullptr));
    }
    if (!p_it->is_object()) {
        return Result<nlohmann::json>::failure(
            "config_sentence_transformers.json prompts must be a JSON object");
    }
    for (const auto& [k, v] : p_it->items()) {
        if (!v.is_string()) {
            return Result<nlohmann::json>::failure(
                std::format("config_sentence_transformers.json prompts['{}'] must be a string", k));
        }
    }
    return Result<nlohmann::json>::success(*p_it);
}

} // namespace

Result<LayoutPlan> plan_embedding_gemma2(const ConvertOptions& options,
                                         const SafetensorsCheckpoint& ckpt,
                                         CommonMetaInputs& meta_inputs) {
    auto cfg_res = parse_text_config(meta_inputs.hf_config);
    if (!cfg_res.ok()) {
        return Result<LayoutPlan>::failure(std::move(cfg_res.error));
    }
    const EmbeddingGemma2TextConfig& cfg = *cfg_res.value;

    auto root_res = detect_src_root_prefix(ckpt);
    if (!root_res.ok()) {
        return Result<LayoutPlan>::failure(std::move(root_res.error));
    }
    const std::string_view src_root = *root_res.value;

    auto prompts_res = extract_task_prompts(meta_inputs.sentence_transformers_config);
    if (!prompts_res.ok()) {
        return Result<LayoutPlan>::failure(std::move(prompts_res.error));
    }

    std::string pooling_mode = "mean";
    bool include_prompt = true;
    if (meta_inputs.pooling_config.is_object()) {
        if (const auto pm = meta_inputs.pooling_config.find("pooling_mode");
            pm != meta_inputs.pooling_config.end() && pm->is_string()) {
            pooling_mode = pm->get<std::string>();
        }
        auto ip_res = parse_optional_json_bool(meta_inputs.pooling_config, "include_prompt");
        if (!ip_res.ok()) {
            return Result<LayoutPlan>::failure("1_Pooling/config.json " + ip_res.error);
        }
        include_prompt = ip_res.value->value_or(true);
    }

    LayoutPlan plan;
    const std::string embed_src = std::format("{}language_model.embed_tokens.weight", src_root);
    auto embed_res = plan_passthrough_tensor(ckpt, "model.language_model.embed_tokens.weight",
                                             embed_src, "embeddings", plan.embeddings_size);
    if (!embed_res.ok()) {
        return Result<LayoutPlan>::failure(std::move(embed_res.error));
    }
    if (embed_res.value->desc.codec != WarpCodec::BF16 ||
        embed_res.value->desc.shape.size() != 2U ||
        embed_res.value->desc.shape[0] != cfg.vocab_size ||
        embed_res.value->desc.shape[1] != cfg.hidden_size) {
        return Result<LayoutPlan>::failure(std::format("embed_tokens.weight must be BF16 [{}, {}]",
                                                       cfg.vocab_size, cfg.hidden_size));
    }
    plan.embed_plan = std::move(*embed_res.value);

    const uint64_t per_layer_tensors = options.fuse_gate_up ? 14ULL : 15ULL;
    plan.dense_plan.reserve(
        static_cast<size_t>(4ULL + (cfg.num_hidden_layers * per_layer_tensors)));

    // 1. PLE projection header (always BF16)
    uint64_t ple_rows = 0ULL;
    if (!checked_mul_u64(cfg.num_hidden_layers, cfg.hidden_size_per_layer_input, ple_rows)) {
        return Result<LayoutPlan>::failure("PLE projection rows overflow");
    }
    const std::array<uint64_t, 2> ple_proj_shape{ple_rows, cfg.hidden_size};
    const std::array<uint64_t, 1> ple_norm_shape{cfg.hidden_size_per_layer_input};
    if (auto r = append_bf16_checked_tensor(
            ckpt, "model.language_model.ple.per_layer_model_projection.weight",
            std::format("{}language_model.ple.per_layer_model_projection.weight", src_root),
            "dense", ple_proj_shape, plan.dense_size, plan.dense_plan);
        !r.ok()) {
        return Result<LayoutPlan>::failure(std::move(r.error));
    }
    if (auto r = append_bf16_checked_tensor(
            ckpt, "model.language_model.ple.per_layer_projection_norm.weight",
            std::format("{}language_model.ple.per_layer_projection_norm.weight", src_root), "dense",
            ple_norm_shape, plan.dense_size, plan.dense_plan);
        !r.ok()) {
        return Result<LayoutPlan>::failure(std::move(r.error));
    }

    // 2. 24 execution-ordered text layers
    for (uint32_t l = 0U; l < cfg.num_hidden_layers; ++l) {
        if (auto r = plan_text_layer(ckpt, options, cfg, src_root, l, plan); !r.ok()) {
            return Result<LayoutPlan>::failure(std::move(r.error));
        }
    }

    // 3. Final norm + embedding_projection (always BF16)
    const std::array<uint64_t, 1> hidden_1d{cfg.hidden_size};
    const std::array<uint64_t, 2> emb_proj_2d{cfg.embedding_dim, cfg.hidden_size};
    if (auto r = append_bf16_checked_tensor(ckpt, "model.language_model.norm.weight",
                                            std::format("{}language_model.norm.weight", src_root),
                                            "dense", hidden_1d, plan.dense_size, plan.dense_plan);
        !r.ok()) {
        return Result<LayoutPlan>::failure(std::move(r.error));
    }
    if (auto r = append_bf16_checked_tensor(
            ckpt, "model.language_model.embedding_projection.weight",
            std::format("{}language_model.embedding_projection.weight", src_root), "dense",
            emb_proj_2d, plan.dense_size, plan.dense_plan);
        !r.ok()) {
        return Result<LayoutPlan>::failure(std::move(r.error));
    }

    // 4. Optional vision tower (ALIGN_2M, strict BF16, identical Gemma4ViT streamer contract)
    auto vis_res = plan_optional_vision(ckpt, src_root, meta_inputs.hf_config, cfg.hidden_size);
    if (!vis_res.ok()) {
        return Result<LayoutPlan>::failure(std::move(vis_res.error));
    }
    if (vis_res.value->has_value()) {
        plan.vision_plan = std::move(**vis_res.value);
    }

    // 5. Optional audio tower (ALIGN_2M, strict BF16, slab-aligned for EncoderRegion streaming)
    auto aud_res = plan_optional_audio(ckpt, src_root, meta_inputs.hf_config,
                                       meta_inputs.processor_config, cfg.hidden_size);
    if (!aud_res.ok()) {
        return Result<LayoutPlan>::failure(std::move(aud_res.error));
    }
    if (aud_res.value->has_value()) {
        plan.audio_plan = std::move(**aud_res.value);
    }

    meta_inputs.default_model_id = std::string(kDefaultEmbeddingGemma2ModelId);
    meta_inputs.default_upstream_repo = std::string(kDefaultEmbeddingGemma2Repo);
    meta_inputs.pipeline = "B";
    meta_inputs.embed_placement = "vram";
    meta_inputs.variant_codec = std::string(embedding_precision_name(options.embedding_precision));
    meta_inputs.task_prompts = std::move(*prompts_res.value);
    meta_inputs.capabilities = nlohmann::json{
        {"chat", false},
        {"tools", false},
        {"thinking", false},
        {"structured_outputs", false},
        {"embed", true},
        {"embedding_dim", cfg.embedding_dim},
        {"mrl_dims", build_mrl_dims_json(cfg.embedding_dim)},
        {"pooling_mode", std::move(pooling_mode)},
        {"include_prompt", include_prompt},
        {"vision", plan.vision_plan.has_value()},
        {"audio", plan.audio_plan.has_value()},
    };

    return Result<LayoutPlan>::success(std::move(plan));
}

} // namespace warp::detail
