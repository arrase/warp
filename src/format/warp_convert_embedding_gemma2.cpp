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

struct AudioEncoderGeom {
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
};

struct AudioAttnParams {
    uint32_t chunk_size = 0U;
    uint32_t context_left = 0U;
    uint32_t context_right = 0U;
    double logit_cap = kDefaultAudioLogitCap;
    double invalid_logits_value = kDefaultAudioInvalidLogits;
    double gradient_clipping = kDefaultAudioGradientClipping;
    double residual_weight = kDefaultAudioResidualWeight;
    double rms_norm_eps = kDefaultRmsNormEps;
    bool use_clipped_linears = true;
};

struct AudioFrontendParams {
    uint32_t sampling_rate = kDefaultAudioSamplingRate;
    uint32_t feature_size = kDefaultAudioFeatureSize;
    uint32_t frame_length = kDefaultAudioFrameLength;
    uint32_t hop_length = kDefaultAudioHopLength;
    uint32_t fft_length = kDefaultAudioFftLength;
    uint32_t max_samples_16k = kDefaultAudioMaxSamples16k;
    uint32_t max_soft_tokens = kDefaultAudioMaxSoftTokens;
    uint32_t audio_ms_per_token = kDefaultAudioMsPerToken;
};

struct AudioSpecialTokens {
    uint32_t boa_token_id = 0U;
    uint32_t audio_token_id = 0U;
    uint32_t eoa_token_id = 0U;
};

struct EmbeddingGemma2AudioConfig {
    AudioEncoderGeom geom{};
    AudioAttnParams attn{};
    AudioFrontendParams frontend{};
    AudioSpecialTokens tokens{};
};

struct ClampPairSpec {
    std::string_view dst_base;
    std::string_view src_base;
    std::string_view min_suffix;
    std::string_view max_suffix;
    int32_t layer_i32 = -1;
};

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

[[nodiscard]] SectionTensorSink dense_sink(LayoutPlan& plan) noexcept {
    return SectionTensorSink{
        .section = "dense",
        .cursor = &plan.dense_size,
        .tensors = &plan.dense_plan,
    };
}

[[nodiscard]] SectionTensorSink audio_sink(AudioPlan& aud) noexcept {
    return SectionTensorSink{
        .section = kSectionAudio,
        .cursor = &aud.section_size,
        .tensors = &aud.tensors,
    };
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

[[nodiscard]] Result<bool> parse_single_layer_override(const nlohmann::json& entry,
                                                       std::string_view plain_key,
                                                       TextLayerGeom& layer) {
    if (!entry.is_object()) {
        return Result<bool>::failure(
            std::format("text_config.per_layer_config['{}'] must be a JSON object", plain_key));
    }
    if (const auto hd_it = entry.find("head_dim");
        hd_it != entry.end() && !hd_it->is_null() &&
        !read_pos_u32(entry, "head_dim", layer.head_dim)) {
        return Result<bool>::failure(std::format(
            "text_config.per_layer_config['{}'].head_dim must be a positive integer", plain_key));
    }
    if (const auto kv_it = entry.find("num_key_value_heads");
        kv_it != entry.end() && !kv_it->is_null() &&
        !read_pos_u32(entry, "num_key_value_heads", layer.num_kv_heads)) {
        return Result<bool>::failure(std::format(
            "text_config.per_layer_config['{}'].num_key_value_heads must be a positive integer",
            plain_key));
    }
    return Result<bool>::success(true);
}

[[nodiscard]] Result<bool> parse_text_per_layer_overrides(const nlohmann::json& tc,
                                                          EmbeddingGemma2TextConfig& out) {
    const auto plc_it = tc.find("per_layer_config");
    if (plc_it == tc.end() || plc_it->is_null()) {
        return Result<bool>::success(true);
    }
    if (!plc_it->is_object()) {
        return Result<bool>::failure("text_config.per_layer_config must be a JSON object");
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
        if (auto r = parse_single_layer_override(*it, plain_key, out.layers[l]); !r.ok()) {
            return r;
        }
    }
    return Result<bool>::success(true);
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

    if (auto lt_res = parse_layer_types(tc, out.num_hidden_layers); !lt_res.ok()) {
        return Result<EmbeddingGemma2TextConfig>::failure(std::move(lt_res.error));
    }

    out.layers.assign(out.num_hidden_layers, TextLayerGeom{
                                                 .head_dim = out.head_dim,
                                                 .num_kv_heads = out.num_key_value_heads,
                                             });

    if (auto r = parse_text_per_layer_overrides(tc, out); !r.ok()) {
        return Result<EmbeddingGemma2TextConfig>::failure(std::move(r.error));
    }
    return Result<EmbeddingGemma2TextConfig>::success(std::move(out));
}

[[nodiscard]] Result<bool>
append_text_linear(const SafetensorsCheckpoint& ckpt, EmbeddingPrecision precision,
                   const std::string& dst_name, std::span<const FusedBf16SliceSpec> slices,
                   uint64_t expected_k, int32_t layer_i32, LayoutPlan& plan) {
    if (precision == EmbeddingPrecision::BF16) {
        return append_fused_bf16_tensor(ckpt, dst_name, slices, expected_k, dense_sink(plan),
                                        layer_i32);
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
    const SectionTensorSink sink = dense_sink(plan);

    auto append_dense_bf16 = [&](std::string_view rel, std::span<const uint64_t> shape) {
        return append_bf16_checked_tensor(ckpt, std::format("{}{}", dst_p, rel),
                                          std::format("{}{}", src_p, rel), shape, sink, layer_i32);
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

[[nodiscard]] Result<std::optional<VisionPlan>>
plan_optional_vision(const SafetensorsCheckpoint& ckpt, std::string_view src_root,
                     const nlohmann::json& hf_config, uint32_t text_hidden_size) {
    if (!checkpoint_has_tower(ckpt, src_root, "vision_tower.")) {
        return Result<std::optional<VisionPlan>>::success(std::nullopt);
    }
    const auto vis_it = hf_config.find("vision_config");
    if (vis_it == hf_config.end() || !vis_it->is_object()) {
        return Result<std::optional<VisionPlan>>::failure(
            "checkpoint contains vision_tower tensors but config.json is missing vision_config");
    }
    auto vis_res = plan_gemma4_vision_section(ckpt, src_root, hf_config, *vis_it, text_hidden_size);
    if (!vis_res.ok()) {
        return Result<std::optional<VisionPlan>>::failure(std::move(vis_res.error));
    }
    return Result<std::optional<VisionPlan>>::success(std::move(vis_res.value));
}

[[nodiscard]] Result<bool> parse_audio_processor_fields(const nlohmann::json& processor_config,
                                                        AudioFrontendParams& out) {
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
    const auto fe_it = processor_config.find("feature_extractor");
    if (fe_it == processor_config.end() || fe_it->is_null()) {
        return Result<bool>::success(true);
    }
    if (!fe_it->is_object()) {
        return Result<bool>::failure(
            "processor_config.json feature_extractor must be a JSON object");
    }
    const auto fe_fields = std::to_array<std::pair<std::string_view, uint32_t*>>({
        {"sampling_rate", &out.sampling_rate},
        {"feature_size", &out.feature_size},
        {"frame_length", &out.frame_length},
        {"hop_length", &out.hop_length},
        {"fft_length", &out.fft_length},
    });
    for (const auto& [key, dst] : fe_fields) {
        if (const auto it = fe_it->find(key);
            it != fe_it->end() && !it->is_null() && !read_pos_u32(*fe_it, key, *dst)) {
            return Result<bool>::failure(std::format("feature_extractor.{} must be positive", key));
        }
    }
    return Result<bool>::success(true);
}

[[nodiscard]] Result<bool> parse_audio_geometry(const nlohmann::json& aud_cfg,
                                                AudioEncoderGeom& geom, AudioAttnParams& attn) {
    if (!read_pos_u32(aud_cfg, "num_hidden_layers", geom.num_layers) ||
        geom.num_layers > kMaxHiddenLayers ||
        !read_pos_u32(aud_cfg, "hidden_size", geom.hidden_size) ||
        !read_pos_u32(aud_cfg, "num_attention_heads", geom.num_heads) ||
        !read_pos_u32(aud_cfg, "output_proj_dims", geom.output_proj_dims) ||
        !read_pos_u32(aud_cfg, "conv_kernel_size", geom.conv_kernel_size) ||
        !read_pos_u32(aud_cfg, "attention_chunk_size", attn.chunk_size) ||
        !read_pos_u32(aud_cfg, "attention_context_left", attn.context_left)) {
        return Result<bool>::failure(
            "audio_config missing required positive integer geometry fields");
    }
    if ((geom.hidden_size % geom.num_heads) != 0U) {
        return Result<bool>::failure(
            "audio_config.hidden_size must be divisible by num_attention_heads");
    }
    geom.head_dim = geom.hidden_size / geom.num_heads;
    if (!read_pos_u32(aud_cfg, "intermediate_size", geom.intermediate_size)) {
        uint64_t ffn = 0ULL;
        if (!checked_mul_u64(geom.hidden_size, 4ULL, ffn) ||
            ffn > std::numeric_limits<uint32_t>::max()) {
            return Result<bool>::failure("audio_config intermediate_size overflow");
        }
        geom.intermediate_size = static_cast<uint32_t>(ffn);
    }
    if (const auto r_it = aud_cfg.find("attention_context_right");
        r_it != aud_cfg.end() && !r_it->is_null() &&
        !read_non_neg_u32(aud_cfg, "attention_context_right", attn.context_right)) {
        return Result<bool>::failure(
            "audio_config.attention_context_right must be a non-negative integer");
    }

    const auto sc_it = aud_cfg.find("subsampling_conv_channels");
    if (sc_it == aud_cfg.end() || !sc_it->is_array() || sc_it->size() != 2U) {
        return Result<bool>::failure(
            "audio_config.subsampling_conv_channels must be a 2-element positive integer array");
    }
    uint64_t c0 = 0ULL;
    uint64_t c1 = 0ULL;
    if (!parse_u64((*sc_it)[0], c0) || c0 == 0ULL || c0 > std::numeric_limits<uint32_t>::max() ||
        !parse_u64((*sc_it)[1], c1) || c1 == 0ULL || c1 > std::numeric_limits<uint32_t>::max()) {
        return Result<bool>::failure(
            "audio_config.subsampling_conv_channels entries must be positive uint32 integers");
    }
    geom.subsampling_c0 = static_cast<uint32_t>(c0);
    geom.subsampling_c1 = static_cast<uint32_t>(c1);
    return Result<bool>::success(true);
}

[[nodiscard]] Result<bool> parse_audio_attn_floats_and_flags(const nlohmann::json& aud_cfg,
                                                             AudioAttnParams& attn) {
    const auto pos_floats = std::to_array<std::pair<std::string_view, double*>>({
        {"attention_logit_cap", &attn.logit_cap},
        {"gradient_clipping", &attn.gradient_clipping},
        {"residual_weight", &attn.residual_weight},
        {"rms_norm_eps", &attn.rms_norm_eps},
    });
    for (const auto& [key, dst] : pos_floats) {
        if (const auto it = aud_cfg.find(key);
            it != aud_cfg.end() && !it->is_null() && !read_pos_f64(aud_cfg, key, *dst)) {
            return Result<bool>::failure(
                std::format("audio_config.{} must be a finite positive number", key));
        }
    }
    if (const auto it = aud_cfg.find("attention_invalid_logits_value");
        it != aud_cfg.end() && !it->is_null() &&
        !read_finite_f64(aud_cfg, "attention_invalid_logits_value", attn.invalid_logits_value)) {
        return Result<bool>::failure(
            "audio_config.attention_invalid_logits_value must be a finite number");
    }

    auto clip_res = parse_optional_json_bool(aud_cfg, "use_clipped_linears");
    if (!clip_res.ok()) {
        return Result<bool>::failure("audio_config." + clip_res.error);
    }
    attn.use_clipped_linears = clip_res.value->value_or(true);
    if (!attn.use_clipped_linears) {
        return Result<bool>::failure(
            "audio_config.use_clipped_linears=false is not supported for embedding_gemma2");
    }
    return Result<bool>::success(true);
}

[[nodiscard]] Result<EmbeddingGemma2AudioConfig>
parse_audio_config(const nlohmann::json& hf_config, const nlohmann::json& aud_cfg,
                   const nlohmann::json& processor_config, uint32_t text_hidden_size) {
    EmbeddingGemma2AudioConfig out;
    out.geom.audio_out_dim = text_hidden_size;

    if (auto r = parse_audio_geometry(aud_cfg, out.geom, out.attn); !r.ok()) {
        return Result<EmbeddingGemma2AudioConfig>::failure(std::move(r.error));
    }
    if (auto r = parse_audio_attn_floats_and_flags(aud_cfg, out.attn); !r.ok()) {
        return Result<EmbeddingGemma2AudioConfig>::failure(std::move(r.error));
    }
    if (!read_non_neg_u32(hf_config, "boa_token_id", out.tokens.boa_token_id) ||
        !read_non_neg_u32(hf_config, "audio_token_id", out.tokens.audio_token_id)) {
        return Result<EmbeddingGemma2AudioConfig>::failure(
            "config.json missing required boa_token_id / audio_token_id");
    }
    auto eoa_res = parse_eoa_token_id(hf_config);
    if (!eoa_res.ok()) {
        return Result<EmbeddingGemma2AudioConfig>::failure(std::move(eoa_res.error));
    }
    out.tokens.eoa_token_id = *eoa_res.value;

    if (auto proc_res = parse_audio_processor_fields(processor_config, out.frontend);
        !proc_res.ok()) {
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

[[nodiscard]] Result<bool> append_audio_clamp_pair(const SafetensorsCheckpoint& ckpt,
                                                   const ClampPairSpec& spec, AudioPlan& aud) {
    const std::array<uint64_t, 1> scalar_shape{1ULL};
    const std::string min_src = std::format("{}.{}", spec.src_base, spec.min_suffix);
    const std::string max_src = std::format("{}.{}", spec.src_base, spec.max_suffix);
    const SectionTensorSink sink = audio_sink(aud);

    if (auto r =
            append_bf16_checked_tensor(ckpt, std::format("{}.{}", spec.dst_base, spec.min_suffix),
                                       min_src, scalar_shape, sink, spec.layer_i32);
        !r.ok()) {
        return r;
    }
    if (auto r =
            append_bf16_checked_tensor(ckpt, std::format("{}.{}", spec.dst_base, spec.max_suffix),
                                       max_src, scalar_shape, sink, spec.layer_i32);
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
                                                 spec.src_base, spec.min_suffix, *min_v.value,
                                                 spec.max_suffix, *max_v.value));
    }
    return Result<bool>::success(true);
}

[[nodiscard]] Result<bool> append_audio_clipped_linear(const SafetensorsCheckpoint& ckpt,
                                                       std::string_view dst_base,
                                                       std::string_view src_base, uint64_t rows,
                                                       uint64_t cols, int32_t layer_i32,
                                                       AudioPlan& aud) {
    const std::array<uint64_t, 2> weight_shape{rows, cols};
    if (auto r = append_bf16_checked_tensor(ckpt, std::format("{}.linear.weight", dst_base),
                                            std::format("{}.linear.weight", src_base), weight_shape,
                                            audio_sink(aud), layer_i32);
        !r.ok()) {
        return r;
    }
    if (auto r = append_audio_clamp_pair(ckpt,
                                         ClampPairSpec{
                                             .dst_base = dst_base,
                                             .src_base = src_base,
                                             .min_suffix = "input_min",
                                             .max_suffix = "input_max",
                                             .layer_i32 = layer_i32,
                                         },
                                         aud);
        !r.ok()) {
        return r;
    }
    return append_audio_clamp_pair(ckpt,
                                   ClampPairSpec{
                                       .dst_base = dst_base,
                                       .src_base = src_base,
                                       .min_suffix = "output_min",
                                       .max_suffix = "output_max",
                                       .layer_i32 = layer_i32,
                                   },
                                   aud);
}

[[nodiscard]] Result<bool> plan_audio_non_layer(const SafetensorsCheckpoint& ckpt,
                                                std::string_view src_root,
                                                const EmbeddingGemma2AudioConfig& acfg,
                                                AudioPlan& aud) {
    const AudioEncoderGeom& g = acfg.geom;
    const uint64_t f_after_l0 = (static_cast<uint64_t>(acfg.frontend.feature_size) + 1ULL) / 2ULL;
    const uint64_t f_after_l1 = (f_after_l0 + 1ULL) / 2ULL;
    uint64_t sscp_in_dim = 0ULL;
    if (!checked_mul_u64(g.subsampling_c1, f_after_l1, sscp_in_dim)) {
        return Result<bool>::failure("audio subsample_conv_projection dimension overflow");
    }

    const std::string dst_sscp = "model.audio_tower.subsample_conv_projection.";
    const std::string src_sscp = std::format("{}audio_tower.subsample_conv_projection.", src_root);
    const SectionTensorSink sink = audio_sink(aud);

    const std::array<uint64_t, 4> c0_shape{g.subsampling_c0, 1ULL, 3ULL, 3ULL};
    const std::array<uint64_t, 1> n0_shape{g.subsampling_c0};
    const std::array<uint64_t, 4> c1_shape{g.subsampling_c1, g.subsampling_c0, 3ULL, 3ULL};
    const std::array<uint64_t, 1> n1_shape{g.subsampling_c1};
    const std::array<uint64_t, 2> in_proj_shape{g.hidden_size, sscp_in_dim};
    const std::array<uint64_t, 2> out_proj_w_shape{g.output_proj_dims, g.hidden_size};
    const std::array<uint64_t, 1> out_proj_b_shape{g.output_proj_dims};
    const std::array<uint64_t, 2> emb_proj_shape{g.audio_out_dim, g.output_proj_dims};

    if (auto r = append_bf16_checked_tensor(ckpt, dst_sscp + "layer0.conv.weight",
                                            src_sscp + "layer0.conv.weight", c0_shape, sink);
        !r.ok()) {
        return r;
    }
    if (auto r = append_bf16_checked_tensor(ckpt, dst_sscp + "layer0.norm.weight",
                                            src_sscp + "layer0.norm.weight", n0_shape, sink);
        !r.ok()) {
        return r;
    }
    if (auto r = append_bf16_checked_tensor(ckpt, dst_sscp + "layer1.conv.weight",
                                            src_sscp + "layer1.conv.weight", c1_shape, sink);
        !r.ok()) {
        return r;
    }
    if (auto r = append_bf16_checked_tensor(ckpt, dst_sscp + "layer1.norm.weight",
                                            src_sscp + "layer1.norm.weight", n1_shape, sink);
        !r.ok()) {
        return r;
    }
    if (auto r =
            append_bf16_checked_tensor(ckpt, dst_sscp + "input_proj_linear.weight",
                                       src_sscp + "input_proj_linear.weight", in_proj_shape, sink);
        !r.ok()) {
        return r;
    }
    if (auto r = append_bf16_checked_tensor(
            ckpt, "model.audio_tower.output_proj.weight",
            std::format("{}audio_tower.output_proj.weight", src_root), out_proj_w_shape, sink);
        !r.ok()) {
        return r;
    }
    if (auto r = append_bf16_checked_tensor(ckpt, "model.audio_tower.output_proj.bias",
                                            std::format("{}audio_tower.output_proj.bias", src_root),
                                            out_proj_b_shape, sink);
        !r.ok()) {
        return r;
    }
    return append_bf16_checked_tensor(
        ckpt, "model.embed_audio.embedding_projection.weight",
        std::format("{}embed_audio.embedding_projection.weight", src_root), emb_proj_shape, sink);
}

[[nodiscard]] Result<bool> plan_audio_ffn(const SafetensorsCheckpoint& ckpt,
                                          const AudioEncoderGeom& g, std::string_view dst_p,
                                          std::string_view src_p, std::string_view ff_name,
                                          int32_t layer_i32, AudioPlan& aud) {
    const std::array<uint64_t, 1> hidden_1d{g.hidden_size};
    const std::string dst_ff = std::format("{}{}", dst_p, ff_name);
    const std::string src_ff = std::format("{}{}", src_p, ff_name);
    const SectionTensorSink sink = audio_sink(aud);

    if (auto r = append_bf16_checked_tensor(ckpt, dst_ff + ".pre_layer_norm.weight",
                                            src_ff + ".pre_layer_norm.weight", hidden_1d, sink,
                                            layer_i32);
        !r.ok()) {
        return r;
    }
    if (auto r = append_audio_clipped_linear(ckpt, dst_ff + ".ffw_layer_1", src_ff + ".ffw_layer_1",
                                             g.intermediate_size, g.hidden_size, layer_i32, aud);
        !r.ok()) {
        return r;
    }
    if (auto r = append_audio_clipped_linear(ckpt, dst_ff + ".ffw_layer_2", src_ff + ".ffw_layer_2",
                                             g.hidden_size, g.intermediate_size, layer_i32, aud);
        !r.ok()) {
        return r;
    }
    return append_bf16_checked_tensor(ckpt, dst_ff + ".post_layer_norm.weight",
                                      src_ff + ".post_layer_norm.weight", hidden_1d, sink,
                                      layer_i32);
}

[[nodiscard]] Result<bool> plan_audio_layer(const SafetensorsCheckpoint& ckpt,
                                            std::string_view src_root, const AudioEncoderGeom& g,
                                            uint32_t layer_idx, AudioPlan& aud) {
    const auto layer_i32 = static_cast<int32_t>(layer_idx);
    const std::string dst_p = std::format("model.audio_tower.layers.{}.", layer_idx);
    const std::string src_p = std::format("{}audio_tower.layers.{}.", src_root, layer_idx);
    const SectionTensorSink sink = audio_sink(aud);

    const std::array<uint64_t, 1> hidden_1d{g.hidden_size};
    const std::array<uint64_t, 1> head_1d{g.head_dim};
    const std::array<uint64_t, 2> sq_2d{g.hidden_size, g.hidden_size};
    const std::array<uint64_t, 3> dw_3d{g.hidden_size, 1ULL, g.conv_kernel_size};

    if (auto r = plan_audio_ffn(ckpt, g, dst_p, src_p, "feed_forward1", layer_i32, aud); !r.ok()) {
        return r;
    }
    if (auto r =
            append_bf16_checked_tensor(ckpt, dst_p + "norm_pre_attn.weight",
                                       src_p + "norm_pre_attn.weight", hidden_1d, sink, layer_i32);
        !r.ok()) {
        return r;
    }
    if (auto r =
            append_bf16_checked_tensor(ckpt, dst_p + "self_attn.per_dim_scale",
                                       src_p + "self_attn.per_dim_scale", head_1d, sink, layer_i32);
        !r.ok()) {
        return r;
    }
    for (const std::string_view proj : {"q_proj", "k_proj", "v_proj"}) {
        if (auto r = append_audio_clipped_linear(ckpt, std::format("{}self_attn.{}", dst_p, proj),
                                                 std::format("{}self_attn.{}", src_p, proj),
                                                 g.hidden_size, g.hidden_size, layer_i32, aud);
            !r.ok()) {
            return r;
        }
    }
    if (auto r = append_bf16_checked_tensor(ckpt, dst_p + "self_attn.relative_k_proj.weight",
                                            src_p + "self_attn.relative_k_proj.weight", sq_2d, sink,
                                            layer_i32);
        !r.ok()) {
        return r;
    }
    if (auto r =
            append_audio_clipped_linear(ckpt, dst_p + "self_attn.post", src_p + "self_attn.post",
                                        g.hidden_size, g.hidden_size, layer_i32, aud);
        !r.ok()) {
        return r;
    }
    if (auto r =
            append_bf16_checked_tensor(ckpt, dst_p + "norm_post_attn.weight",
                                       src_p + "norm_post_attn.weight", hidden_1d, sink, layer_i32);
        !r.ok()) {
        return r;
    }
    if (auto r = append_bf16_checked_tensor(ckpt, dst_p + "lconv1d.pre_layer_norm.weight",
                                            src_p + "lconv1d.pre_layer_norm.weight", hidden_1d,
                                            sink, layer_i32);
        !r.ok()) {
        return r;
    }
    uint64_t lconv_start_rows = 0ULL;
    if (!checked_mul_u64(g.hidden_size, 2ULL, lconv_start_rows)) {
        return Result<bool>::failure("audio lconv1d dimension overflow");
    }
    if (auto r = append_audio_clipped_linear(ckpt, dst_p + "lconv1d.linear_start",
                                             src_p + "lconv1d.linear_start", lconv_start_rows,
                                             g.hidden_size, layer_i32, aud);
        !r.ok()) {
        return r;
    }
    if (auto r = append_bf16_checked_tensor(ckpt, dst_p + "lconv1d.depthwise_conv1d.weight",
                                            src_p + "lconv1d.depthwise_conv1d.weight", dw_3d, sink,
                                            layer_i32);
        !r.ok()) {
        return r;
    }
    if (auto r = append_bf16_checked_tensor(ckpt, dst_p + "lconv1d.conv_norm.weight",
                                            src_p + "lconv1d.conv_norm.weight", hidden_1d, sink,
                                            layer_i32);
        !r.ok()) {
        return r;
    }
    if (auto r = append_audio_clipped_linear(ckpt, dst_p + "lconv1d.linear_end",
                                             src_p + "lconv1d.linear_end", g.hidden_size,
                                             g.hidden_size, layer_i32, aud);
        !r.ok()) {
        return r;
    }
    if (auto r = plan_audio_ffn(ckpt, g, dst_p, src_p, "feed_forward2", layer_i32, aud); !r.ok()) {
        return r;
    }
    return append_bf16_checked_tensor(ckpt, dst_p + "norm_out.weight", src_p + "norm_out.weight",
                                      hidden_1d, sink, layer_i32);
}

[[nodiscard]] Result<std::optional<AudioPlan>>
plan_optional_audio(const SafetensorsCheckpoint& ckpt, std::string_view src_root,
                    const nlohmann::json& hf_config, const nlohmann::json& processor_config,
                    uint32_t text_hidden_size) {
    if (!checkpoint_has_tower(ckpt, src_root, "audio_tower.")) {
        return Result<std::optional<AudioPlan>>::success(std::nullopt);
    }
    const auto aud_it = hf_config.find("audio_config");
    if (aud_it == hf_config.end() || !aud_it->is_object()) {
        return Result<std::optional<AudioPlan>>::failure(
            "checkpoint contains audio_tower tensors but config.json is missing audio_config");
    }

    auto acfg_res = parse_audio_config(hf_config, *aud_it, processor_config, text_hidden_size);
    if (!acfg_res.ok()) {
        return Result<std::optional<AudioPlan>>::failure(std::move(acfg_res.error));
    }
    const EmbeddingGemma2AudioConfig& acfg = *acfg_res.value;
    const AudioEncoderGeom& g = acfg.geom;

    AudioPlan aud;
    aud.tensors.reserve(8U + (static_cast<size_t>(g.num_layers) * 62U));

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
    layer_offsets.reserve(g.num_layers);
    layer_sizes.reserve(g.num_layers);
    uint64_t max_layer_bytes = 0ULL;

    for (uint32_t l = 0U; l < g.num_layers; ++l) {
        const uint64_t layer_start = aud.section_size;
        if (auto r = plan_audio_layer(ckpt, src_root, g, l, aud); !r.ok()) {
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
        nlohmann::json::array({g.subsampling_c0, g.subsampling_c1});
    aud.audio_meta = nlohmann::json{
        {"kind", "mel128"},
        {"num_layers", g.num_layers},
        {"hidden_size", g.hidden_size},
        {"num_heads", g.num_heads},
        {"head_dim", g.head_dim},
        {"intermediate_size", g.intermediate_size},
        {"output_proj_dims", g.output_proj_dims},
        {"audio_out_dim", g.audio_out_dim},
        {"conv_kernel_size", g.conv_kernel_size},
        {"subsampling_conv_channels", std::move(subsampling_channels)},
        {"attention_chunk_size", acfg.attn.chunk_size},
        {"attention_context_left", acfg.attn.context_left},
        {"attention_context_right", acfg.attn.context_right},
        {"attention_logit_cap", acfg.attn.logit_cap},
        {"attention_invalid_logits_value", acfg.attn.invalid_logits_value},
        {"gradient_clipping", acfg.attn.gradient_clipping},
        {"residual_weight", acfg.attn.residual_weight},
        {"rms_norm_eps", acfg.attn.rms_norm_eps},
        {"use_clipped_linears", acfg.attn.use_clipped_linears},
        {"sampling_rate", acfg.frontend.sampling_rate},
        {"feature_size", acfg.frontend.feature_size},
        {"frame_length", acfg.frontend.frame_length},
        {"hop_length", acfg.frontend.hop_length},
        {"fft_length", acfg.frontend.fft_length},
        {"max_samples_16k", acfg.frontend.max_samples_16k},
        {"max_soft_tokens", acfg.frontend.max_soft_tokens},
        {"audio_ms_per_token", acfg.frontend.audio_ms_per_token},
        {"boa_token_id", acfg.tokens.boa_token_id},
        {"audio_token_id", acfg.tokens.audio_token_id},
        {"eoa_token_id", acfg.tokens.eoa_token_id},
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
    const SectionTensorSink sink = dense_sink(plan);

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
            ple_proj_shape, sink);
        !r.ok()) {
        return Result<LayoutPlan>::failure(std::move(r.error));
    }
    if (auto r = append_bf16_checked_tensor(
            ckpt, "model.language_model.ple.per_layer_projection_norm.weight",
            std::format("{}language_model.ple.per_layer_projection_norm.weight", src_root),
            ple_norm_shape, sink);
        !r.ok()) {
        return Result<LayoutPlan>::failure(std::move(r.error));
    }

    // 2. Execution-ordered text layers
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
                                            hidden_1d, sink);
        !r.ok()) {
        return Result<LayoutPlan>::failure(std::move(r.error));
    }
    if (auto r = append_bf16_checked_tensor(
            ckpt, "model.language_model.embedding_projection.weight",
            std::format("{}language_model.embedding_projection.weight", src_root), emb_proj_2d,
            sink);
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
