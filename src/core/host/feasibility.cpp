#include "warp/core/memory_governor.hpp"

#include "warp/attn/attn_types.hpp"
#include "warp/checked_math.hpp"
#include "warp/gdn/gdn_types.hpp"
#include "warp/moe_layout.hpp"
#include "warp/ple/ple_types.hpp"
#include "warp/qsa/qsa_types.hpp"
#include "warp/safetensors.hpp"
#include "warp/sampling/sampling_gpu.hpp"
#include "warp/sampling/sampling_types.hpp"
#include "warp/scheduler/scheduler_types.hpp"
#include "warp/warp_convert.hpp"
#include "warp/warp_format.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

namespace warp::core {
namespace {

constexpr uint32_t kDefaultMaxContextTokens = 32768U;
constexpr uint32_t kDefaultPipeBMaxContextTokens = 2048U;
constexpr uint32_t kDefaultMaxChunkTokens = 512U;
constexpr uint32_t kDefaultEvalLmHeadMicroBatch = 64U;
constexpr uint32_t kDefaultPipeBMaxBatch = 64U;
constexpr uint32_t kMaxFfDecodeRows = 16U;
constexpr uint64_t kStageFieldAlign = 256ULL;
constexpr uint64_t kBiasEntriesPerRowCap = 256ULL;
constexpr uint64_t kRopeLoEntries = 256ULL;
constexpr uint64_t kSamplingScratchBytesPerRow = 192ULL * 32ULL;
constexpr uint64_t kKvMinHeadroomPages = 2ULL;
constexpr uint64_t kMinKvVaCapacityBytes = 4ULL * kGiB;
constexpr uint32_t kGreenCtxSmThreshold = 64U;
constexpr uint32_t kStatelessReadoutBit = 1U << 0U;
constexpr uint32_t kStatelessQuantizedScalesBit = 1U << 1U;
constexpr uint32_t kDefaultVisionEncoderBorrowPages = 180U;
constexpr uint32_t kMaxVisionEncoderBorrowPages = 180U;
constexpr uint32_t kDefaultQwenVisionEncoderBorrowPages = 456U;
constexpr uint32_t kMaxQwenVisionEncoderBorrowPages = 680U;
constexpr uint64_t kDefaultQwenVisLongestEdge = 16777216ULL;
constexpr uint64_t kQwenVisActChunkPatches = 4096ULL;
constexpr uint64_t kQwenVisDpAlign = 16ULL;
constexpr uint32_t kDefaultAudioEncoderBorrowPages = 180U;
constexpr uint32_t kMaxAudioEncoderBorrowPages = 180U;
constexpr uint64_t kAutoVisionVramMinKvCushionBytes = 2ULL * kGiB;
constexpr uint64_t kDflash2TapPrefillRows = 512ULL;
constexpr uint64_t kDflash2TapDecodeRows = 16ULL;
// Fixed GPU working scratch inside the DFlash 2 drafter VirtualArena (device control metadata,
// dynamic context-row map, cached mask embedding, and working head_topk/selector buffers).
constexpr uint64_t kDflash2WorkingScratchBytes = 4ULL * kMiB;

constexpr std::array<uint32_t, 6U> kDecodeGraphBuckets = {1U, 2U, 3U, 4U, 8U, 16U};

[[nodiscard]] constexpr uint64_t sat_add_u64(uint64_t a, uint64_t b) noexcept {
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    return (b > (kMax - a)) ? kMax : (a + b);
}

[[nodiscard]] constexpr uint64_t sat_add_u64(std::initializer_list<uint64_t> values) noexcept {
    uint64_t acc = 0ULL;
    for (const uint64_t v : values) {
        acc = sat_add_u64(acc, v);
    }
    return acc;
}

[[nodiscard]] uint32_t select_decode_bucket_u32(uint32_t live_rows, uint32_t max_batch) noexcept {
    if (live_rows == 0U || max_batch == 0U) {
        return 0U;
    }
    for (const uint32_t bucket : kDecodeGraphBuckets) {
        if (bucket >= live_rows) {
            return std::min(bucket, max_batch);
        }
    }
    return std::min(live_rows, max_batch);
}

[[nodiscard]] bool is_valid_kv_codec_enum(uint32_t raw) noexcept {
    return raw <= static_cast<uint32_t>(WARP_KV_CODEC_NVFP4_FWHT256);
}

[[nodiscard]] bool is_valid_speculative_enum(uint32_t raw) noexcept {
    return raw <= static_cast<uint32_t>(WARP_SPECULATIVE_DISABLED);
}

[[nodiscard]] bool is_valid_vision_mode_enum(uint32_t raw) noexcept {
    return raw <= static_cast<uint32_t>(WARP_VISION_MODE_DISABLED);
}

[[nodiscard]] bool is_valid_audio_mode_enum(uint32_t raw) noexcept {
    return raw <= static_cast<uint32_t>(WARP_AUDIO_MODE_DISABLED);
}

[[nodiscard]] bool is_valid_ple_placement_enum(uint32_t raw) noexcept {
    return raw <= static_cast<uint32_t>(WARP_PLE_PLACEMENT_HOST_RAM);
}

[[nodiscard]] warp_gpu_tier_t effective_gpu_tier(const BudgetSnapshot& budget) noexcept {
    if (budget.gpu_tier != WARP_TIER_UNKNOWN) {
        return budget.gpu_tier;
    }
    if (budget.vram_total_bytes > 0ULL) {
        return classify_gpu_tier(budget.vram_total_bytes);
    }
    return WARP_TIER_UNKNOWN;
}

[[nodiscard]] uint32_t effective_kv_codec_mask(const ModelFootprintSpec& spec) noexcept {
    using enum warp::WarpArchId;
    if (spec.arch_id == static_cast<uint32_t>(QWEN4EXP)) {
        const uint32_t masked =
            spec.kv_codec_mask & (WARP_KV_CODEC_MASK_INT8 | WARP_KV_CODEC_MASK_NVFP4_FWHT256);
        return (masked != 0U) ? masked
                              : (WARP_KV_CODEC_MASK_INT8 | WARP_KV_CODEC_MASK_NVFP4_FWHT256);
    }
    if (spec.arch_id == static_cast<uint32_t>(GEMMA4_UNIFIED) ||
        spec.arch_id == static_cast<uint32_t>(GEMMA4) ||
        spec.arch_id == static_cast<uint32_t>(QWEN3_5)) {
        return WARP_KV_CODEC_MASK_BF16;
    }
    return (spec.kv_codec_mask != 0U) ? spec.kv_codec_mask : WARP_KV_CODEC_MASK_BF16;
}

[[nodiscard]] warp_kv_codec_t default_codec_for_mask(uint32_t mask) noexcept {
    if ((mask & WARP_KV_CODEC_MASK_BF16) != 0U) {
        return WARP_KV_CODEC_BF16;
    }
    if ((mask & WARP_KV_CODEC_MASK_INT8) != 0U) {
        return WARP_KV_CODEC_INT8;
    }
    if ((mask & WARP_KV_CODEC_MASK_NVFP4_FWHT256) != 0U) {
        return WARP_KV_CODEC_NVFP4_FWHT256;
    }
    return WARP_KV_CODEC_BF16;
}

[[nodiscard]] uint32_t codec_to_mask(warp_kv_codec_t codec) noexcept {
    switch (codec) {
    case WARP_KV_CODEC_BF16:
        return WARP_KV_CODEC_MASK_BF16;
    case WARP_KV_CODEC_INT8:
        return WARP_KV_CODEC_MASK_INT8;
    case WARP_KV_CODEC_NVFP4_FWHT256:
        return WARP_KV_CODEC_MASK_NVFP4_FWHT256;
    case WARP_KV_CODEC_AUTO:
        break;
    }
    return 0U;
}

[[nodiscard]] uint32_t arch_id_from_string(std::string_view name) noexcept {
    for (uint32_t id = 1U; warp::is_valid_warp_arch_id(id); ++id) {
        const std::string_view canonical = warp::warp_arch_name(static_cast<warp::WarpArchId>(id));
        if (canonical.empty()) {
            continue;
        }
        if (name == canonical || (name.size() == canonical.size() + 5U &&
                                  name.starts_with(canonical) && name.ends_with("_text"))) {
            return id;
        }
    }
    if (name == "qwen4_moe" || name == "qwen4_moe_text" || name == "qwen4_exp" ||
        name == "qwen4_exp_text" || name == "qwen4exp" || name == "qwen4exp_text") {
        return static_cast<uint32_t>(warp::WarpArchId::QWEN4EXP);
    }
    return 0U;
}

[[nodiscard]] bool read_json_u64(const nlohmann::json& obj, std::string_view key, uint64_t& out) {
    const auto it = obj.find(key);
    if (it == obj.end() || it->is_boolean() || !it->is_number_integer()) {
        return false;
    }
    if (it->is_number_unsigned()) {
        out = it->get<uint64_t>();
        return true;
    }
    const int64_t v = it->get<int64_t>();
    if (v < 0LL) {
        return false;
    }
    out = static_cast<uint64_t>(v);
    return true;
}

[[nodiscard]] bool read_json_u32(const nlohmann::json& obj, std::string_view key, uint32_t& out) {
    uint64_t v = 0ULL;
    if (!read_json_u64(obj, key, v) || v > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    out = static_cast<uint32_t>(v);
    return true;
}

[[nodiscard]] bool read_json_f64(const nlohmann::json& obj, std::string_view key, double& out) {
    const auto it = obj.find(key);
    if (it == obj.end() || it->is_boolean() || !it->is_number()) {
        return false;
    }
    const double v = it->get<double>();
    if (!std::isfinite(v)) {
        return false;
    }
    out = v;
    return true;
}

[[nodiscard]] bool read_json_bool(const nlohmann::json& obj, std::string_view key, bool& out) {
    const auto it = obj.find(key);
    if (it == obj.end() || !it->is_boolean()) {
        return false;
    }
    out = it->get<bool>();
    return true;
}

[[nodiscard]] bool read_json_bool_eq(const nlohmann::json& obj, std::string_view key,
                                     bool expected) {
    bool value = false;
    return read_json_bool(obj, key, value) && value == expected;
}

void read_unit_interval_f64(const nlohmann::json& obj, std::string_view key, double& out) {
    if (double v = 0.0; read_json_f64(obj, key, v) && v > 0.0 && v <= 1.0) {
        out = v;
    }
}

[[nodiscard]] bool is_existing_regular_file(const std::filesystem::path& path) noexcept {
    std::error_code ec;
    return std::filesystem::is_regular_file(path, ec) && !ec;
}

[[nodiscard]] bool is_qwen_visual_tensor(std::string_view name) noexcept {
    return name.starts_with("visual.") || name.starts_with("model.visual.");
}

[[nodiscard]] bool is_mtp_tensor(std::string_view name) noexcept {
    return name.starts_with("mtp.") || name.starts_with("model.mtp.");
}

[[nodiscard]] bool is_vision_tower_tensor(std::string_view name) noexcept {
    return name.starts_with("vision_tower.") || name.starts_with("model.vision_tower.") ||
           name.starts_with("embed_vision.") || name.starts_with("model.embed_vision.");
}

[[nodiscard]] bool is_audio_tower_tensor(std::string_view name) noexcept {
    return name.starts_with("audio_tower.") || name.starts_with("model.audio_tower.") ||
           name.starts_with("embed_audio.") || name.starts_with("model.embed_audio.");
}

[[nodiscard]] bool is_embed_tokens_tensor(std::string_view name) noexcept {
    return name == "embed_tokens.weight" || name.ends_with(".embed_tokens.weight");
}

[[nodiscard]] bool is_lm_head_tensor(std::string_view name) noexcept {
    return name == "lm_head.weight" || name.ends_with(".lm_head.weight");
}

void parse_layer_type_counts(const nlohmann::json& tc, uint32_t num_layers,
                             ModelFootprintSpec& spec) {
    uint32_t swa_layers = 0U;
    uint32_t global_layers = 0U;
    uint32_t gdn_layers = 0U;
    if (const auto lt_it = tc.find("layer_types"); lt_it != tc.end() && lt_it->is_array()) {
        for (const nlohmann::json& item : *lt_it) {
            if (!item.is_string()) {
                continue;
            }
            const std::string_view kind = item.get<std::string_view>();
            if (kind == "sliding_attention") {
                ++swa_layers;
            } else if (kind == "full_attention" || kind == "indexed_attention") {
                ++global_layers;
            } else if (kind == "linear_attention") {
                ++gdn_layers;
            }
        }
    } else if (num_layers > 0U) {
        uint32_t interval = 0U;
        uint32_t linear_k = 0U;
        if (read_json_u32(tc, "full_attention_interval", interval) && interval > 0U &&
            read_json_u32(tc, "linear_num_key_heads", linear_k) && linear_k > 0U) {
            global_layers = num_layers / interval;
            gdn_layers = num_layers - global_layers;
        } else {
            global_layers = num_layers;
        }
    }
    spec.kv.swa_layers = swa_layers;
    spec.kv.global_layers = global_layers;
    spec.gdn.layers = gdn_layers;
}

void parse_rotary_partial_factors(const nlohmann::json& tc, double& swa_partial,
                                  double& global_partial) {
    read_unit_interval_f64(tc, "partial_rotary_factor", global_partial);
    const auto rp = tc.find("rope_parameters");
    if (rp == tc.end() || !rp->is_object()) {
        return;
    }
    read_unit_interval_f64(*rp, "partial_rotary_factor", global_partial);
    if (const auto sa = rp->find("sliding_attention"); sa != rp->end() && sa->is_object()) {
        read_unit_interval_f64(*sa, "partial_rotary_factor", swa_partial);
    }
    if (const auto fa = rp->find("full_attention"); fa != rp->end() && fa->is_object()) {
        read_unit_interval_f64(*fa, "partial_rotary_factor", global_partial);
    }
    if (const auto ia = rp->find("indexed_attention"); ia != rp->end() && ia->is_object()) {
        read_unit_interval_f64(*ia, "partial_rotary_factor", global_partial);
    }
}

void parse_gdn_geometry(const nlohmann::json& tc, ModelFootprintSpec& spec) {
    (void)read_json_u32(tc, "linear_num_key_heads", spec.gdn.k_heads);
    (void)read_json_u32(tc, "linear_num_value_heads", spec.gdn.v_heads);
    if (!read_json_u32(tc, "linear_value_head_dim", spec.gdn.head_dim)) {
        (void)read_json_u32(tc, "linear_key_head_dim", spec.gdn.head_dim);
    }
    if (!read_json_u32(tc, "linear_conv_kernel_dim", spec.gdn.conv_kernel)) {
        spec.gdn.conv_kernel = static_cast<uint32_t>(gdn::kGdnDefaultConvKernel);
    }
}

void parse_text_config_geometry(const nlohmann::json& hf_cfg, ModelFootprintSpec& spec,
                                bool& tie_word_embeddings) {
    const nlohmann::json& tc = (hf_cfg.contains("text_config") && hf_cfg["text_config"].is_object())
                                   ? hf_cfg["text_config"]
                                   : hf_cfg;

    (void)read_json_u32(tc, "vocab_size", spec.vocab_size);
    (void)read_json_u32(tc, "hidden_size", spec.hidden_size);
    (void)read_json_u32(tc, "embedding_dim", spec.embedding_dim);
    if (uint32_t max_pos = 0U;
        read_json_u32(tc, "max_position_embeddings", max_pos) && max_pos > 0U) {
        spec.native_context_tokens = max_pos;
    }

    uint32_t num_layers = 0U;
    uint32_t num_heads = 0U;
    uint32_t num_kv_heads = 0U;
    uint32_t num_global_kv_heads = 0U;
    uint32_t head_dim = 0U;
    uint32_t global_head_dim = 0U;
    uint32_t sliding_window = 0U;
    (void)read_json_u32(tc, "num_hidden_layers", num_layers);
    (void)read_json_u32(tc, "num_attention_heads", num_heads);
    if (!read_json_u32(tc, "num_key_value_heads", num_kv_heads)) {
        num_kv_heads = num_heads;
    }
    if (!read_json_u32(tc, "num_global_key_value_heads", num_global_kv_heads)) {
        num_global_kv_heads = num_kv_heads;
    }
    if (!read_json_u32(tc, "head_dim", head_dim) && num_heads > 0U && spec.hidden_size > 0U) {
        head_dim = spec.hidden_size / num_heads;
    }
    if (!read_json_u32(tc, "global_head_dim", global_head_dim)) {
        global_head_dim = head_dim;
    }
    (void)read_json_u32(tc, "sliding_window", sliding_window);
    (void)read_json_bool(tc, "attention_k_eq_v", spec.kv.global_k_eq_v);
    if (!read_json_bool(tc, "tie_word_embeddings", tie_word_embeddings)) {
        (void)read_json_bool(hf_cfg, "tie_word_embeddings", tie_word_embeddings);
    }

    parse_layer_type_counts(tc, num_layers, spec);

    double swa_partial = 1.0;
    double global_partial = 1.0;
    parse_rotary_partial_factors(tc, swa_partial, global_partial);

    if (spec.kv.swa_layers > 0U) {
        const uint32_t full_swa_pairs = head_dim / 2U;
        spec.kv.swa_kv_heads = num_kv_heads;
        spec.kv.swa_head_dim = head_dim;
        spec.kv.swa_window_size = sliding_window;
        spec.kv.swa_rotary_pairs =
            static_cast<uint32_t>(std::llround(static_cast<double>(full_swa_pairs) * swa_partial));
    }
    if (spec.kv.global_layers > 0U) {
        const uint32_t full_global_pairs = global_head_dim / 2U;
        spec.kv.global_kv_heads = num_global_kv_heads;
        spec.kv.global_head_dim = global_head_dim;
        spec.kv.global_rotary_pairs = static_cast<uint32_t>(
            std::llround(static_cast<double>(full_global_pairs) * global_partial));
        (void)read_json_u32(tc, "indexer_head_dim", spec.kv.qsa_indexer_head_dim);
        (void)read_json_u32(tc, "indexer_compress_ratio", spec.kv.qsa_indexer_compress_ratio);
    }
    if (spec.gdn.layers > 0U) {
        parse_gdn_geometry(tc, spec);
    }
}

[[nodiscard]] uint32_t parse_kv_codec_mask_from_caps(const nlohmann::json& caps,
                                                     uint32_t default_mask) {
    if (uint32_t explicit_mask = 0U;
        read_json_u32(caps, "kv_codec_mask", explicit_mask) && explicit_mask != 0U) {
        return explicit_mask;
    }
    const auto kc_it = caps.find("kv_codecs");
    if (kc_it == caps.end() || !kc_it->is_array() || kc_it->empty()) {
        return default_mask;
    }
    uint32_t mask = 0U;
    for (const nlohmann::json& item : *kc_it) {
        if (!item.is_string()) {
            continue;
        }
        const std::string_view s = item.get<std::string_view>();
        if (s == "bf16") {
            mask |= WARP_KV_CODEC_MASK_BF16;
        } else if (s == "int8") {
            mask |= WARP_KV_CODEC_MASK_INT8;
        } else if (s == "nvfp4_fwht256") {
            mask |= WARP_KV_CODEC_MASK_NVFP4_FWHT256;
        }
    }
    return (mask != 0U) ? mask : default_mask;
}

[[nodiscard]] uint32_t parse_speculative_mask_from_caps(const nlohmann::json& caps) {
    if (uint32_t spec_mask = 0U; read_json_u32(caps, "supported_speculative_mask", spec_mask)) {
        return spec_mask;
    }
    const bool has_mtp = read_json_bool_eq(caps, "mtp", true);
    const bool has_dflash = read_json_bool_eq(caps, "dflash", true);
    const bool has_suffix = read_json_bool_eq(caps, "suffix_drafter", true);
    if (has_mtp || has_dflash) {
        return WARP_SPEC_MASK_ENABLED | WARP_SPEC_MASK_SUFFIX_ONLY;
    }
    return has_suffix ? WARP_SPEC_MASK_SUFFIX_ONLY : WARP_SPEC_MASK_NONE;
}

void parse_capabilities_and_codecs(const nlohmann::json& meta, ModelFootprintSpec& spec,
                                   bool& tie_word_embeddings) {
    spec.kv_codec_mask = effective_kv_codec_mask(spec);
    spec.supported_speculative_mask = WARP_SPEC_MASK_NONE;

    const auto caps_it = meta.find("capabilities");
    if (caps_it == meta.end() || !caps_it->is_object()) {
        return;
    }
    const nlohmann::json& caps = *caps_it;

    if (read_json_bool_eq(caps, "readout_fast_path", true) ||
        (read_json_bool_eq(caps, "classify", true) && read_json_bool_eq(caps, "chat", false))) {
        spec.stateless_readout = true;
    }
    if (read_json_bool_eq(caps, "audio", true)) {
        spec.vision.has_audio = true;
    }
    if (spec.embedding_dim == 0U) {
        (void)read_json_u32(caps, "embedding_dim", spec.embedding_dim);
    }
    (void)read_json_bool(caps, "tie_word_embeddings", tie_word_embeddings);

    spec.kv_codec_mask = parse_kv_codec_mask_from_caps(caps, spec.kv_codec_mask);
    spec.kv_codec_mask = effective_kv_codec_mask(spec);
    spec.supported_speculative_mask = parse_speculative_mask_from_caps(caps);
}

struct MetaFootprintBytes {
    uint64_t dense = 0ULL;
    uint64_t embed = 0ULL;
    uint64_t lm_head = 0ULL;
    uint64_t readout = 0ULL;
    uint64_t experts = 0ULL;
    uint64_t drafter_mtp = 0ULL;
    uint64_t drafter_dflash2 = 0ULL;
    uint64_t drafter_vocab = 0ULL;
    uint64_t vision = 0ULL;
    uint64_t audio = 0ULL;
    uint64_t unified_media = 0ULL;
    uint64_t host_ram = 0ULL;
    uint64_t ple = 0ULL;
};

void apply_pipeline_metadata(const nlohmann::json& meta, ModelFootprintSpec& spec) {
    std::string_view pipeline_str = "A";
    if (const auto p_it = meta.find("pipeline"); p_it != meta.end() && p_it->is_string()) {
        pipeline_str = p_it->get<std::string_view>();
    }
    if (pipeline_str == "B") {
        spec.pipeline_kind = WARP_PIPELINE_B;
        spec.default_priority = WARP_MODEL_PRIORITY_P0_ULTRA;
    } else if (pipeline_str == "A_system1") {
        spec.pipeline_kind = WARP_PIPELINE_A;
        spec.default_priority = WARP_MODEL_PRIORITY_P0_SYSTEM1;
    } else {
        spec.pipeline_kind = WARP_PIPELINE_A;
        spec.default_priority = WARP_MODEL_PRIORITY_P1;
    }
}

void parse_meta_geometry(const nlohmann::json& meta, ModelFootprintSpec& spec,
                         bool& tie_word_embeddings) {
    if (const auto hf_it = meta.find("hf_config"); hf_it != meta.end() && hf_it->is_object()) {
        if (spec.arch_id == 0U) {
            if (const auto mt = hf_it->find("model_type"); mt != hf_it->end() && mt->is_string()) {
                spec.arch_id = arch_id_from_string(mt->get<std::string_view>());
            }
        }
        parse_text_config_geometry(*hf_it, spec, tie_word_embeddings);
    } else if (meta.contains("num_hidden_layers") || meta.contains("text_config")) {
        parse_text_config_geometry(meta, spec, tie_word_embeddings);
    }
}

void read_footprint_bytes(const nlohmann::json& meta, MetaFootprintBytes& out) {
    const auto fp_it = meta.find("footprint");
    if (fp_it == meta.end() || !fp_it->is_object()) {
        return;
    }
    const nlohmann::json& fp = *fp_it;
    if (out.dense == 0ULL) {
        (void)read_json_u64(fp, "dense", out.dense);
    }
    if (out.embed == 0ULL) {
        (void)read_json_u64(fp, "embeddings", out.embed);
    }
    if (out.lm_head == 0ULL) {
        (void)read_json_u64(fp, "lm_head", out.lm_head);
    }
    if (out.readout == 0ULL) {
        (void)read_json_u64(fp, "readout", out.readout);
    }
    if (out.experts == 0ULL) {
        (void)read_json_u64(fp, "experts", out.experts);
    }
    if (out.drafter_mtp == 0ULL) {
        (void)read_json_u64(fp, kSectionDrafterMtp, out.drafter_mtp);
    }
    if (out.drafter_dflash2 == 0ULL) {
        (void)read_json_u64(fp, kSectionDrafterDflash2, out.drafter_dflash2);
    }
    if (out.drafter_vocab == 0ULL) {
        (void)read_json_u64(fp, kSectionDrafterVocab, out.drafter_vocab);
    }
    if (out.vision == 0ULL) {
        (void)read_json_u64(fp, kSectionVision, out.vision);
    }
    if (out.audio == 0ULL) {
        (void)read_json_u64(fp, kSectionAudio, out.audio);
    }
    if (out.unified_media == 0ULL) {
        (void)read_json_u64(fp, kSectionGemma4Unified, out.unified_media);
    }
    if (uint64_t hr = 0ULL; read_json_u64(fp, "host_ram", hr)) {
        out.host_ram += hr;
    }
    if (out.ple == 0ULL) {
        (void)read_json_u64(fp, "ple", out.ple);
    }
}

[[nodiscard]] uint64_t compute_tied_bf16_vram_weights(const ModelFootprintSpec& spec,
                                                      const MetaFootprintBytes& fp,
                                                      uint64_t embed_vram) noexcept {
    uint64_t dense_without_lm = fp.dense;
    if (fp.lm_head > 0ULL && fp.dense > fp.lm_head) {
        dense_without_lm = fp.dense - fp.lm_head;
    } else if (spec.vocab_size > 0U && spec.hidden_size > 0U) {
        const auto v = static_cast<uint64_t>(spec.vocab_size);
        const auto h = static_cast<uint64_t>(spec.hidden_size);
        const uint64_t codes = round_up_u64(v * h, kWarpPlaneAlign);
        const uint64_t scales = round_up_u64(warp_mxfp8_scale_bytes(v, h), kWarpPlaneAlign);
        if (const uint64_t est_mxfp8_lm_head = codes + scales; fp.dense > est_mxfp8_lm_head) {
            dense_without_lm = fp.dense - est_mxfp8_lm_head;
        }
    }
    const uint64_t dense_tied_vram =
        (dense_without_lm > 0ULL) ? round_up_u64(dense_without_lm, kVmmPageBytes) : 0ULL;
    return dense_tied_vram + embed_vram;
}

[[nodiscard]] uint32_t parse_qwen_vision_borrow_pages(const nlohmann::json& vc) {
    if (uint64_t explicit_pages = 0ULL;
        read_json_u64(vc, "encoder_borrow_pages", explicit_pages) && explicit_pages > 0ULL) {
        return static_cast<uint32_t>(std::clamp<uint64_t>(
            explicit_pages, 1ULL, static_cast<uint64_t>(kMaxQwenVisionEncoderBorrowPages)));
    }

    uint64_t max_layer_bytes = 0ULL;
    uint64_t non_layer_bytes = 0ULL;
    if (!read_json_u64(vc, "max_layer_bytes", max_layer_bytes) || max_layer_bytes == 0ULL ||
        !read_json_u64(vc, "non_layer_bytes", non_layer_bytes) || non_layer_bytes == 0ULL) {
        return kDefaultQwenVisionEncoderBorrowPages;
    }

    uint64_t merger_bytes = 0ULL;
    (void)read_json_u64(vc, "merger_bytes", merger_bytes);
    uint64_t two_layers = 0ULL;
    uint64_t working_bytes = 0ULL;
    if (!checked_mul_u64(max_layer_bytes, 2ULL, two_layers) ||
        !checked_add_u64(non_layer_bytes, std::max(two_layers, merger_bytes), working_bytes)) {
        return kMaxQwenVisionEncoderBorrowPages;
    }

    struct QwenVisDims {
        uint64_t hidden_size = 0ULL;
        uint64_t num_heads = 0ULL;
        uint64_t intermediate_size = 0ULL;
        uint64_t patch_size = 0ULL;
    };
    if (QwenVisDims dims{};
        read_json_u64(vc, "hidden_size", dims.hidden_size) && dims.hidden_size > 0ULL &&
        read_json_u64(vc, "num_heads", dims.num_heads) && dims.num_heads > 0ULL &&
        read_json_u64(vc, "intermediate_size", dims.intermediate_size) &&
        dims.intermediate_size > 0ULL && read_json_u64(vc, "patch_size", dims.patch_size) &&
        dims.patch_size > 0ULL) {
        uint64_t head_dim = 0ULL;
        if (!read_json_u64(vc, "head_dim", head_dim) || head_dim == 0ULL) {
            head_dim = dims.hidden_size / dims.num_heads;
        }
        uint64_t longest_edge = kDefaultQwenVisLongestEdge;
        if (uint64_t le = 0ULL; read_json_u64(vc, "longest_edge", le) && le > 0ULL) {
            longest_edge = le;
        }
        if (uint64_t patch_area = 0ULL;
            head_dim > 0ULL && checked_mul_u64(dims.patch_size, dims.patch_size, patch_area) &&
            patch_area > 0ULL) {
            if (head_dim > std::numeric_limits<uint64_t>::max() - (kQwenVisDpAlign - 1ULL)) {
                return kMaxQwenVisionEncoderBorrowPages;
            }
            const uint64_t max_patches = std::max<uint64_t>(1ULL, longest_edge / patch_area);
            const uint64_t dp = round_up_u64(head_dim, kQwenVisDpAlign);
            const uint64_t m_chunk = std::min<uint64_t>(max_patches, kQwenVisActChunkPatches);
            uint64_t x_stride = 0ULL;
            uint64_t qkv_o_stride = 0ULL;
            uint64_t qkv_c_stride = 0ULL;
            uint64_t mlp_c_stride = 0ULL;
            uint64_t x_bytes = 0ULL;
            uint64_t qkv_o_dp_bytes = 0ULL;
            uint64_t qkv_chunk_bytes = 0ULL;
            uint64_t mlp_chunk_bytes = 0ULL;
            uint64_t act_bytes = 0ULL;
            if (!checked_mul_u64(dims.hidden_size, 2ULL, x_stride) ||
                !checked_mul_u64(max_patches, x_stride, x_bytes) ||
                !checked_mul_u64(dims.num_heads, dp, qkv_o_stride) ||
                !checked_mul_u64(qkv_o_stride, 8ULL, qkv_o_stride) ||
                !checked_mul_u64(max_patches, qkv_o_stride, qkv_o_dp_bytes) ||
                !checked_mul_u64(dims.hidden_size, 6ULL, qkv_c_stride) ||
                !checked_mul_u64(m_chunk, qkv_c_stride, qkv_chunk_bytes) ||
                !checked_mul_u64(dims.intermediate_size, 2ULL, mlp_c_stride) ||
                !checked_mul_u64(m_chunk, mlp_c_stride, mlp_chunk_bytes) ||
                !checked_add_u64(x_bytes, qkv_o_dp_bytes, act_bytes) ||
                !checked_add_u64(act_bytes, qkv_chunk_bytes, act_bytes) ||
                !checked_add_u64(act_bytes, mlp_chunk_bytes, act_bytes) ||
                !checked_add_u64(working_bytes, act_bytes, working_bytes)) {
                return kMaxQwenVisionEncoderBorrowPages;
            }
        }
    }

    const uint64_t pages = ceil_div_u64(working_bytes, kVmmPageBytes);
    return static_cast<uint32_t>(
        std::clamp<uint64_t>(pages, 1ULL, static_cast<uint64_t>(kMaxQwenVisionEncoderBorrowPages)));
}

[[nodiscard]] uint32_t parse_vision_encoder_borrow_pages(const nlohmann::json& meta,
                                                         uint64_t vision_bytes, uint32_t arch_id) {
    if (vision_bytes == 0ULL) {
        return 0U;
    }
    const bool is_qwen4_arch = (arch_id == static_cast<uint32_t>(warp::WarpArchId::QWEN4EXP));
    const auto vc_it = meta.find("vision_config");
    if (vc_it == meta.end() || !vc_it->is_object()) {
        return is_qwen4_arch ? kDefaultQwenVisionEncoderBorrowPages
                             : kDefaultVisionEncoderBorrowPages;
    }
    const nlohmann::json& vc = *vc_it;
    const auto va_it = vc.find("vision_arch");
    if (const bool is_qwen_vit =
            is_qwen4_arch || (va_it != vc.end() && va_it->is_string() &&
                              va_it->get_ref<const std::string&>() == "qwen_vit");
        is_qwen_vit) {
        return parse_qwen_vision_borrow_pages(vc);
    }

    uint64_t max_layer_bytes = 0ULL;
    uint64_t non_layer_bytes = 0ULL;
    if (!read_json_u64(vc, "max_layer_bytes", max_layer_bytes) || max_layer_bytes == 0ULL ||
        !read_json_u64(vc, "non_layer_bytes", non_layer_bytes) || non_layer_bytes == 0ULL) {
        return kDefaultVisionEncoderBorrowPages;
    }

    uint64_t working_bytes = 0ULL;
    if (!checked_mul_u64(max_layer_bytes, 2ULL, working_bytes) ||
        !checked_add_u64(working_bytes, non_layer_bytes, working_bytes)) {
        return kMaxVisionEncoderBorrowPages;
    }

    uint64_t hidden_size = 0ULL;
    uint64_t intermediate_size = 0ULL;
    uint64_t max_soft_tokens = 0ULL;
    if (uint64_t pooling_kernel = 0ULL;
        read_json_u64(vc, "hidden_size", hidden_size) && hidden_size > 0ULL &&
        read_json_u64(vc, "intermediate_size", intermediate_size) && intermediate_size > 0ULL &&
        read_json_u64(vc, "max_soft_tokens", max_soft_tokens) && max_soft_tokens > 0ULL &&
        read_json_u64(vc, "pooling_kernel_size", pooling_kernel) && pooling_kernel > 0ULL) {
        uint64_t pool_area = 0ULL;
        uint64_t max_patches = 0ULL;
        uint64_t hidden_act = 0ULL;
        uint64_t inter_act = 0ULL;
        uint64_t per_patch = 0ULL;
        if (uint64_t act_bytes = 0ULL; checked_mul_u64(pooling_kernel, pooling_kernel, pool_area) &&
                                       checked_mul_u64(max_soft_tokens, pool_area, max_patches) &&
                                       checked_mul_u64(hidden_size, 16ULL, hidden_act) &&
                                       checked_mul_u64(intermediate_size, 6ULL, inter_act) &&
                                       checked_add_u64(hidden_act, inter_act, per_patch) &&
                                       checked_mul_u64(max_patches, per_patch, act_bytes) &&
                                       checked_mul_u64(act_bytes, 2ULL, act_bytes) &&
                                       !checked_add_u64(working_bytes, act_bytes, working_bytes)) {
            return kMaxVisionEncoderBorrowPages;
        }
    }

    const uint64_t pages = ceil_div_u64(working_bytes, kVmmPageBytes);
    return static_cast<uint32_t>(
        std::clamp<uint64_t>(pages, 1ULL, static_cast<uint64_t>(kMaxVisionEncoderBorrowPages)));
}

[[nodiscard]] uint32_t parse_audio_encoder_borrow_pages(const nlohmann::json& meta,
                                                        uint64_t audio_bytes) {
    if (audio_bytes == 0ULL) {
        return 0U;
    }
    const auto ac_it = meta.find("audio_config");
    if (ac_it == meta.end() || !ac_it->is_object()) {
        return kDefaultAudioEncoderBorrowPages;
    }
    const nlohmann::json& ac = *ac_it;
    uint64_t max_layer_bytes = 0ULL;
    uint64_t non_layer_bytes = 0ULL;
    if (!read_json_u64(ac, "max_layer_bytes", max_layer_bytes) || max_layer_bytes == 0ULL ||
        !read_json_u64(ac, "non_layer_bytes", non_layer_bytes) || non_layer_bytes == 0ULL) {
        return kDefaultAudioEncoderBorrowPages;
    }

    uint64_t working_bytes = 0ULL;
    if (!checked_mul_u64(max_layer_bytes, 2ULL, working_bytes) ||
        !checked_add_u64(working_bytes, non_layer_bytes, working_bytes)) {
        return kMaxAudioEncoderBorrowPages;
    }

    uint64_t hidden_size = 0ULL;
    uint64_t intermediate_size = 0ULL;
    if (uint64_t max_soft_tokens = 0ULL;
        read_json_u64(ac, "hidden_size", hidden_size) && hidden_size > 0ULL &&
        read_json_u64(ac, "intermediate_size", intermediate_size) && intermediate_size > 0ULL &&
        read_json_u64(ac, "max_soft_tokens", max_soft_tokens) && max_soft_tokens > 0ULL) {
        uint64_t hidden_act = 0ULL;
        uint64_t inter_act = 0ULL;
        uint64_t per_tok = 0ULL;
        if (uint64_t act_bytes = 0ULL; checked_mul_u64(hidden_size, 16ULL, hidden_act) &&
                                       checked_mul_u64(intermediate_size, 4ULL, inter_act) &&
                                       checked_add_u64(hidden_act, inter_act, per_tok) &&
                                       checked_mul_u64(max_soft_tokens, per_tok, act_bytes) &&
                                       checked_mul_u64(act_bytes, 2ULL, act_bytes) &&
                                       !checked_add_u64(working_bytes, act_bytes, working_bytes)) {
            return kMaxAudioEncoderBorrowPages;
        }
    }

    const uint64_t pages = ceil_div_u64(working_bytes, kVmmPageBytes);
    return static_cast<uint32_t>(
        std::clamp<uint64_t>(pages, 1ULL, static_cast<uint64_t>(kMaxAudioEncoderBorrowPages)));
}

[[nodiscard]] bool is_dflash2_meta_object(const nlohmann::json& meta) {
    const auto dr_it = meta.find("drafter");
    if (dr_it == meta.end() || !dr_it->is_object()) {
        return false;
    }
    const auto type_it = dr_it->find("type");
    return type_it != dr_it->end() && type_it->is_string() &&
           type_it->get_ref<const std::string&>() == "dflash2";
}

[[nodiscard]] Result<bool> populate_drafter_layout(const nlohmann::json& meta,
                                                   const MetaFootprintBytes& fp,
                                                   ModelFootprintSpec& spec) {
    const bool has_mtp = fp.drafter_mtp > 0ULL;
    const bool has_dflash2 = fp.drafter_dflash2 > 0ULL;
    const bool has_vocab = fp.drafter_vocab > 0ULL;
    if (has_mtp && (has_dflash2 || has_vocab)) {
        return Result<bool>::failure("file cannot contain both MTP and DFlash 2 drafter sections");
    }
    if (has_dflash2 != has_vocab) {
        return Result<bool>::failure(
            "DFlash 2 requires both drafter/dflash2 and drafter/vocab sections");
    }
    if (has_mtp) {
        spec.weights.vram_drafter_bytes = round_up_u64(fp.drafter_mtp, kVmmPageBytes);
        spec.weights.pinned_drafter_bytes = 0ULL;
        spec.weights.vram_drafter_slot_bytes = 0ULL;
        return Result<bool>::success(true);
    }
    if (!has_dflash2) {
        spec.weights.vram_drafter_bytes = 0ULL;
        spec.weights.pinned_drafter_bytes = 0ULL;
        spec.weights.vram_drafter_slot_bytes = 0ULL;
        return Result<bool>::success(true);
    }
    if (!is_dflash2_meta_object(meta)) {
        return Result<bool>::failure(
            "drafter/dflash2 section requires meta.drafter with type 'dflash2'");
    }

    const nlohmann::json& dr = meta.at("drafter");
    uint64_t vram_body_bytes = 0ULL;
    uint64_t vram_base_codebook_bytes = 0ULL;
    uint64_t pinned_codebook_bytes = 0ULL;
    uint64_t vram_slot_ring_bytes = 0ULL;
    uint64_t vocab_size = 0ULL;
    uint64_t hidden_size = 0ULL;
    const auto tl_it = dr.find("target_layer_ids");
    if (!read_json_u64(dr, "vram_body_bytes", vram_body_bytes) || vram_body_bytes == 0ULL ||
        !read_json_u64(dr, "vram_base_codebook_bytes", vram_base_codebook_bytes) ||
        !read_json_u64(dr, "pinned_codebook_bytes", pinned_codebook_bytes) ||
        !read_json_u64(dr, "vram_slot_ring_bytes", vram_slot_ring_bytes) ||
        vram_slot_ring_bytes == 0ULL || !read_json_u64(dr, "vocab_size", vocab_size) ||
        vocab_size == 0ULL || !read_json_u64(dr, "hidden_size", hidden_size) ||
        hidden_size == 0ULL || tl_it == dr.end() || !tl_it->is_array() || tl_it->empty()) {
        return Result<bool>::failure("incomplete or invalid meta.drafter fields for DFlash 2");
    }

    const auto num_target_layers = static_cast<uint64_t>(tl_it->size());
    uint64_t col_of_bytes = 0ULL;
    uint64_t tap_rows_total = 0ULL;
    uint64_t tap_elems = 0ULL;
    uint64_t tap_raw_bytes = 0ULL;
    uint64_t tap_staging_bytes = 0ULL;
    uint64_t raw_vram = 0ULL;
    if (!checked_mul_u64(vocab_size, sizeof(int32_t), col_of_bytes) ||
        !checked_mul_u64(num_target_layers, kDflash2TapPrefillRows + kDflash2TapDecodeRows,
                         tap_rows_total) ||
        !checked_mul_u64(tap_rows_total, hidden_size, tap_elems) ||
        !checked_mul_u64(tap_elems, sizeof(uint16_t), tap_raw_bytes) ||
        !checked_align_up_pow2(tap_raw_bytes, kWarpPlaneAlign, tap_staging_bytes) ||
        !checked_add_u64(vram_body_bytes, vram_base_codebook_bytes, raw_vram) ||
        !checked_add_u64(raw_vram, col_of_bytes, raw_vram) ||
        !checked_add_u64(raw_vram, tap_staging_bytes, raw_vram) ||
        !checked_add_u64(raw_vram, kDflash2WorkingScratchBytes, raw_vram) ||
        raw_vram > std::numeric_limits<uint64_t>::max() - (kVmmPageBytes - 1ULL)) {
        return Result<bool>::failure("overflow computing DFlash 2 VRAM drafter footprint");
    }

    spec.weights.vram_drafter_bytes = round_up_u64(raw_vram, kVmmPageBytes);
    spec.weights.vram_drafter_slot_bytes = vram_slot_ring_bytes;
    spec.weights.pinned_drafter_bytes = pinned_codebook_bytes;
    return Result<bool>::success(true);
}

[[nodiscard]] bool populate_footprint_vram_layout(const MetaFootprintBytes& fp,
                                                  std::string_view embed_placement,
                                                  bool tie_word_embeddings,
                                                  ModelFootprintSpec& spec) noexcept {
    // Match live VirtualArena packing with 0 B drift:
    // - dense + readout share one contiguous 2 MiB-aligned VirtualArena (readout aligned to 4 KiB).
    // - experts live in their own elastic VA_MoE arena (stored in spec.moe.vram_experts_bytes, kept
    //   strictly separate from fixed spec.vram_weights_bytes).
    // - vision lives either in its own 2 MiB VirtualArena (VRAM mode) or in Pinned RAM
    //   (ENCODER_REGION mode), kept strictly separate from fixed spec.vram_weights_bytes.
    // - embeddings live either in PortableMapped pinned RAM (4 KiB aligned) or their own 2 MiB
    //   VirtualArena when embed_placement == "vram" or FORCE_TIED_BF16_LM_HEAD is active.
    uint64_t dense_arena_raw = fp.dense;
    if (fp.readout > 0ULL) {
        const uint64_t readout_off = round_up_u64(fp.dense, kWarpAlign4K);
        if (!checked_add_u64(readout_off, fp.readout, dense_arena_raw)) {
            return false;
        }
    }
    const uint64_t dense_arena_vram =
        (dense_arena_raw > 0ULL) ? round_up_u64(dense_arena_raw, kVmmPageBytes) : 0ULL;
    const uint64_t embed_vram = (fp.embed > 0ULL) ? round_up_u64(fp.embed, kVmmPageBytes) : 0ULL;
    spec.moe.vram_experts_bytes =
        (fp.experts > 0ULL) ? round_up_u64(fp.experts, kVmmPageBytes) : 0ULL;
    if (fp.unified_media > 0ULL) {
        spec.vision.bytes = round_up_u64(fp.unified_media, kVmmPageBytes);
        spec.vision.always_resident = true;
        spec.vision.has_audio = true;
    } else {
        spec.vision.bytes = (fp.vision > 0ULL) ? round_up_u64(fp.vision, kVmmPageBytes) : 0ULL;
        spec.audio.bytes = (fp.audio > 0ULL) ? round_up_u64(fp.audio, kVmmPageBytes) : 0ULL;
    }

    if (embed_placement == "vram") {
        spec.weights.vram_bytes = dense_arena_vram + embed_vram;
        spec.weights.vram_tied_bf16_bytes = spec.weights.vram_bytes;
        spec.weights.pinned_embed_bytes = 0ULL;
        return true;
    }

    spec.weights.vram_bytes = dense_arena_vram;
    spec.weights.pinned_embed_bytes =
        (fp.embed > 0ULL) ? align_up_u64(fp.embed, kPageAlign4K) : 0ULL;
    if (!spec.stateless_readout && tie_word_embeddings && fp.embed > 0ULL) {
        spec.weights.vram_tied_bf16_bytes = compute_tied_bf16_vram_weights(spec, fp, embed_vram);
    }
    return true;
}

void apply_readout_and_batch_defaults(const nlohmann::json& meta, const MetaFootprintBytes& fp,
                                      ModelFootprintSpec& spec) {
    if (spec.embedding_dim == 0U) {
        if (const auto pc_it = meta.find("pooling_config");
            pc_it != meta.end() && pc_it->is_object()) {
            (void)read_json_u32(*pc_it, "embedding_dimension", spec.embedding_dim);
        }
    }

    if (fp.readout > 0ULL || meta.contains("readout_codes")) {
        spec.stateless_readout = true;
    }
    if (spec.stateless_readout && (spec.gdn.layers > 0U || spec.kv.global_layers > 0U)) {
        spec.uses_quantized_scales = true;
    }
    if (spec.pipeline_kind == WARP_PIPELINE_B) {
        spec.default_max_batch = kDefaultPipeBMaxBatch;
    } else if (spec.stateless_readout) {
        spec.default_max_batch = 1U;
    } else {
        spec.default_max_batch = 4U;
    }
}

[[nodiscard]] Result<ModelFootprintSpec>
parse_warp_meta_impl(uint32_t arch_id, std::string_view meta_json, MetaFootprintBytes fp,
                     uint64_t drafter_override_bytes = 0ULL) {
    const nlohmann::json meta = nlohmann::json::parse(meta_json, nullptr, false);
    if (meta.is_discarded() || !meta.is_object()) {
        return Result<ModelFootprintSpec>::failure("invalid .warp meta JSON object");
    }

    if (drafter_override_bytes > 0ULL) {
        if (is_dflash2_meta_object(meta)) {
            fp.drafter_dflash2 = drafter_override_bytes;
        } else {
            fp.drafter_mtp = drafter_override_bytes;
        }
    }

    ModelFootprintSpec spec{};
    spec.arch_id = arch_id;
    if (spec.arch_id == 0U) {
        if (const auto a_it = meta.find("arch"); a_it != meta.end() && a_it->is_string()) {
            spec.arch_id = arch_id_from_string(a_it->get<std::string_view>());
        }
    }

    apply_pipeline_metadata(meta, spec);

    bool tie_word_embeddings = false;
    parse_meta_geometry(meta, spec, tie_word_embeddings);
    parse_capabilities_and_codecs(meta, spec, tie_word_embeddings);

    read_footprint_bytes(meta, fp);
    if ((fp.vision > 0ULL || fp.audio > 0ULL) && fp.unified_media > 0ULL) {
        return Result<ModelFootprintSpec>::failure(
            "file cannot contain both independent vision/audio and unified media sections");
    }
    apply_readout_and_batch_defaults(meta, fp, spec);

    std::string_view embed_placement = "pinned_ram";
    if (const auto ep_it = meta.find("embed_placement");
        ep_it != meta.end() && ep_it->is_string()) {
        embed_placement = ep_it->get<std::string_view>();
    }
    if (!populate_footprint_vram_layout(fp, embed_placement, tie_word_embeddings, spec)) {
        return Result<ModelFootprintSpec>::failure("overflow computing dense + readout bytes");
    }
    if (const Result<bool> dr_res = populate_drafter_layout(meta, fp, spec); !dr_res.ok()) {
        return Result<ModelFootprintSpec>::failure(dr_res.error);
    }

    spec.vision.encoder_borrow_pages =
        spec.vision.always_resident
            ? 0U
            : parse_vision_encoder_borrow_pages(meta, spec.vision.bytes, spec.arch_id);
    spec.audio.encoder_borrow_pages = parse_audio_encoder_borrow_pages(meta, spec.audio.bytes);
    spec.weights.host_ram_bytes = fp.host_ram;
    spec.ple.table_bytes = fp.ple;
    spec.ple.iouring_ram_bytes = (fp.ple > 0ULL) ? ple::compute_ple_iouring_host_ram_bytes() : 0ULL;
    return Result<ModelFootprintSpec>::success(spec);
}

struct KvGroupPlan {
    bool active = false;
    uint32_t num_layers = 0U;
    uint32_t block_tokens = 0U;
    uint32_t block_ids_per_logical = 1U;
    uint32_t ring_capacity_tokens = 0U;
    uint64_t cow_pages = 0ULL;
};

struct ModelKvGeometry {
    KvGroupPlan swa{};
    KvGroupPlan global{};
    uint64_t va_max_pages = kMinKvVaCapacityBytes / kVmmPageBytes;
    bool valid = true;
};

[[nodiscard]] ModelKvGeometry build_model_kv_geometry(const ModelFootprintSpec& spec,
                                                      uint32_t max_chunk_tokens,
                                                      warp_kv_codec_t codec,
                                                      uint64_t vram_usable_bytes) noexcept {
    ModelKvGeometry geom{};
    const uint64_t va_bytes =
        std::max(kMinKvVaCapacityBytes, align_up_u64(vram_usable_bytes, kVmmPageBytes));
    geom.va_max_pages = va_bytes / kVmmPageBytes;

    if (!spec.has_kv_cache()) {
        return geom;
    }

    const uint32_t chunk = std::max(1U, max_chunk_tokens);

    if (spec.kv.swa_layers > 0U) {
        uint32_t bt = 0U;
        uint32_t ids = 1U;
        if (!compute_codec_block_tokens(
                CodecBlockQuery{
                    .kv_heads = spec.kv.swa_kv_heads,
                    .head_dim = spec.kv.swa_head_dim,
                    .k_eq_v = false,
                    .codec = codec,
                },
                bt, ids)) {
            geom.valid = false;
            return geom;
        }
        geom.swa.active = true;
        geom.swa.num_layers = spec.kv.swa_layers;
        geom.swa.block_tokens = bt;
        geom.swa.block_ids_per_logical = ids;
        const uint64_t cow_bytes = ceil_div_u64(chunk, bt) *
                                   static_cast<uint64_t>(spec.kv.swa_layers) *
                                   static_cast<uint64_t>(kKvSubBlock64KiB);
        geom.swa.cow_pages = (round_up_u64(cow_bytes, kVmmPageBytes) / kVmmPageBytes) + 1ULL;
    }

    if (spec.kv.global_layers > 0U) {
        uint32_t bt = 0U;
        uint32_t ids = 1U;
        if (!compute_codec_block_tokens(
                CodecBlockQuery{
                    .kv_heads = spec.kv.global_kv_heads,
                    .head_dim = spec.kv.global_head_dim,
                    .k_eq_v = spec.kv.global_k_eq_v,
                    .codec = codec,
                    .qsa_indexer_head_dim = spec.kv.qsa_indexer_head_dim,
                    .qsa_indexer_compress_ratio = spec.kv.qsa_indexer_compress_ratio,
                },
                bt, ids)) {
            geom.valid = false;
            return geom;
        }
        geom.global.active = true;
        geom.global.num_layers = spec.kv.global_layers;
        geom.global.block_tokens = bt;
        geom.global.block_ids_per_logical = ids;
        const uint64_t cow_bytes = ceil_div_u64(chunk, bt) *
                                   static_cast<uint64_t>(spec.kv.global_layers) *
                                   static_cast<uint64_t>(kKvSubBlock64KiB);
        geom.global.cow_pages = (round_up_u64(cow_bytes, kVmmPageBytes) / kVmmPageBytes) + 1ULL;
    }

    // Match Gemma4_12bWeights ring_capacity_tokens alignment identically.
    if (geom.swa.active && spec.kv.swa_window_size > 0U) {
        const uint64_t align_tok = geom.global.active
                                       ? std::lcm(static_cast<uint64_t>(geom.swa.block_tokens),
                                                  static_cast<uint64_t>(geom.global.block_tokens))
                                       : static_cast<uint64_t>(geom.swa.block_tokens);
        const uint64_t min_ring = static_cast<uint64_t>(spec.kv.swa_window_size - 1U) +
                                  static_cast<uint64_t>(chunk) +
                                  static_cast<uint64_t>(geom.swa.block_tokens - 1U);
        const uint64_t ring_cap = ceil_div_u64(min_ring, align_tok) * align_tok;
        geom.swa.ring_capacity_tokens = static_cast<uint32_t>(
            std::min<uint64_t>(ring_cap, std::numeric_limits<uint32_t>::max()));
    }

    return geom;
}

[[nodiscard]] uint64_t bounded_kv_pages_from_req_pages(uint64_t req_pages, uint64_t cow_pages,
                                                       bool enable_prefix_cache,
                                                       uint64_t va_max_pages) noexcept {
    if (req_pages == 0ULL) {
        return 0ULL;
    }
    const uint64_t headroom =
        enable_prefix_cache
            ? std::max<uint64_t>({kKvMinHeadroomPages, req_pages / uint64_t{8}, cow_pages})
            : kKvMinHeadroomPages;
    uint64_t total = 0ULL;
    if (!checked_add_u64(req_pages, headroom, total)) {
        return va_max_pages;
    }
    return std::min(va_max_pages, total);
}

[[nodiscard]] uint64_t group_bounded_kv_pages(const KvGroupPlan& grp, uint32_t context_tokens,
                                              uint32_t batch_size, bool enable_prefix_cache,
                                              uint64_t va_max_pages) noexcept {
    if (!grp.active || context_tokens == 0U || batch_size == 0U) {
        return 0ULL;
    }
    const uint64_t stored_tokens =
        (grp.ring_capacity_tokens > 0U)
            ? std::min<uint64_t>(context_tokens, grp.ring_capacity_tokens)
            : static_cast<uint64_t>(context_tokens);
    const uint64_t logical_blocks = ceil_div_u64(stored_tokens, grp.block_tokens);

    uint64_t total_bytes = logical_blocks;
    if (!checked_mul_u64(total_bytes, grp.block_ids_per_logical, total_bytes) ||
        !checked_mul_u64(total_bytes, grp.num_layers, total_bytes) ||
        !checked_mul_u64(total_bytes, batch_size, total_bytes) ||
        !checked_mul_u64(total_bytes, kKvSubBlock64KiB, total_bytes)) {
        return va_max_pages;
    }
    const uint64_t aligned_bytes = round_up_u64(total_bytes, kVmmPageBytes);
    const uint64_t req_pages = std::max<uint64_t>(1ULL, aligned_bytes / kVmmPageBytes);
    return bounded_kv_pages_from_req_pages(req_pages, grp.cow_pages, enable_prefix_cache,
                                           va_max_pages);
}

// Exact O(1) inversion of bounded_kv_pages_from_req_pages(r, cow, pc, va_max) <= max_bounded_pages.
[[nodiscard]] uint64_t max_req_pages_for_bounded(uint64_t max_bounded_pages, uint64_t cow_pages,
                                                 bool enable_prefix_cache) noexcept {
    if (!enable_prefix_cache) {
        return (max_bounded_pages > kKvMinHeadroomPages) ? (max_bounded_pages - kKvMinHeadroomPages)
                                                         : 0ULL;
    }
    const uint64_t h_min = std::max(kKvMinHeadroomPages, cow_pages);
    if (max_bounded_pages <= h_min) {
        return 0ULL;
    }
    const uint64_t r1 =
        std::min<uint64_t>(max_bounded_pages - h_min, (uint64_t{8} * h_min) + uint64_t{7});
    const uint64_t r2 = ((max_bounded_pages / uint64_t{9}) * uint64_t{8}) +
                        std::min<uint64_t>(max_bounded_pages % uint64_t{9}, uint64_t{7});
    return (r2 / 8ULL > h_min) ? std::max(r1, r2) : r1;
}

[[nodiscard]] uint32_t max_ctx_for_group_pages(const KvGroupPlan& grp, uint64_t max_bounded_pages,
                                               uint32_t batch_size, bool enable_prefix_cache,
                                               uint32_t native_ctx) noexcept {
    if (!grp.active || batch_size == 0U) {
        return native_ctx;
    }
    const uint64_t max_req =
        max_req_pages_for_bounded(max_bounded_pages, grp.cow_pages, enable_prefix_cache);
    if (max_req == 0ULL) {
        return 0U;
    }
    uint64_t bytes_per_logical_block = grp.block_ids_per_logical;
    if (!checked_mul_u64(bytes_per_logical_block, grp.num_layers, bytes_per_logical_block) ||
        !checked_mul_u64(bytes_per_logical_block, batch_size, bytes_per_logical_block) ||
        !checked_mul_u64(bytes_per_logical_block, kKvSubBlock64KiB, bytes_per_logical_block) ||
        bytes_per_logical_block == 0ULL) {
        return 0U;
    }
    uint64_t budget_bytes = 0ULL;
    if (!checked_mul_u64(max_req, kVmmPageBytes, budget_bytes)) {
        return native_ctx;
    }
    const uint64_t max_logical_blocks = budget_bytes / bytes_per_logical_block;
    if (max_logical_blocks == 0ULL) {
        return 0U;
    }
    uint64_t max_tokens = 0ULL;
    if (!checked_mul_u64(max_logical_blocks, grp.block_tokens, max_tokens)) {
        return native_ctx;
    }
    if (grp.ring_capacity_tokens > 0U && max_tokens >= grp.ring_capacity_tokens) {
        return native_ctx;
    }
    return static_cast<uint32_t>(std::min<uint64_t>(max_tokens, native_ctx));
}

[[nodiscard]] gdn::GdnConfig make_gdn_config(const ModelFootprintSpec& spec) noexcept {
    return gdn::GdnConfig{
        .n_k_heads = static_cast<int>(spec.gdn.k_heads),
        .n_v_heads = static_cast<int>(spec.gdn.v_heads),
        .head_k_dim = static_cast<int>(spec.gdn.head_dim),
        .head_v_dim = static_cast<int>(spec.gdn.head_dim),
        .conv_kernel = static_cast<int>((spec.gdn.conv_kernel > 0U) ? spec.gdn.conv_kernel
                                                                    : gdn::kGdnDefaultConvKernel),
        .eps = 1.0e-6F,
        .gate = gdn::GdnGate::Silu,
    };
}

[[nodiscard]] uint64_t compute_gdn_slot_vram_bytes(const ModelFootprintSpec& spec) noexcept {
    if (!spec.has_gdn_state()) {
        return 0ULL;
    }
    const gdn::GdnConfig gdn_cfg = make_gdn_config(spec);
    return static_cast<uint64_t>(
               gdn::gdn_slot_vmm_pages(static_cast<int>(spec.gdn.layers), gdn_cfg)) *
           kVmmPageBytes;
}

struct PersistentAndStagingSizes {
    uint64_t persistent_scratch_bytes = 0ULL;
    uint64_t pinned_staging_bytes = 0ULL;
    uint64_t stage_fixed_bytes = 0ULL;
    uint64_t persistent_fixed_bytes = 0ULL;
    uint64_t pinned_fixed_bytes = 0ULL;
    uint32_t swa_rotary_pairs = 0U;
    uint32_t global_rotary_pairs = 0U;
    uint32_t global_block_tokens = 0U;
};

[[nodiscard]] uint64_t rope_lo_aligned_bytes(uint32_t rotary_pairs) noexcept {
    if (rotary_pairs == 0U) {
        return 0ULL;
    }
    const uint64_t raw =
        kRopeLoEntries * static_cast<uint64_t>(rotary_pairs) * 2ULL * sizeof(float);
    return align_up_u64(raw, kStageFieldAlign);
}

[[nodiscard]] uint64_t rope_hi_aligned_bytes(uint32_t rotary_pairs,
                                             uint32_t max_context_tokens) noexcept {
    if (rotary_pairs == 0U || max_context_tokens == 0U) {
        return 0ULL;
    }
    const uint64_t hi_rows = ceil_div_u64(max_context_tokens, kRopeLoEntries);
    const uint64_t raw = hi_rows * static_cast<uint64_t>(rotary_pairs) * 2ULL * sizeof(float);
    return align_up_u64(raw, kStageFieldAlign);
}

[[nodiscard]] uint64_t compute_qwen4_qsa_tail_persistent_bytes(const ModelFootprintSpec& spec,
                                                               uint32_t batch) noexcept {
    if (spec.kv.global_layers == 0U) {
        return 0ULL;
    }
    qsa::QsaConfig qsa_cfg{};
    qsa_cfg.num_q_heads = std::max(1U, spec.kv.global_kv_heads);
    qsa_cfg.num_kv_heads = std::max(1U, spec.kv.global_kv_heads);
    qsa_cfg.head_dim = (spec.kv.global_head_dim > 0U) ? spec.kv.global_head_dim : qsa_cfg.head_dim;
    qsa_cfg.indexer_head_dim = (spec.kv.qsa_indexer_head_dim > 0U) ? spec.kv.qsa_indexer_head_dim
                                                                   : qsa_cfg.indexer_head_dim;
    qsa_cfg.indexer_compress_ratio = (spec.kv.qsa_indexer_compress_ratio > 0U)
                                         ? spec.kv.qsa_indexer_compress_ratio
                                         : qsa::kQsaDefaultCompressRatio;
    qsa_cfg.indexer_budget = qsa_cfg.indexer_compress_ratio * qsa::kQsaDefaultTopKGroups;
    const uint32_t raw_rotary = (spec.kv.global_rotary_pairs > 0U)
                                    ? (spec.kv.global_rotary_pairs * 2U)
                                    : qsa_cfg.rotary_dim;
    const uint32_t min_dim = std::min(qsa_cfg.head_dim, qsa_cfg.indexer_head_dim);
    qsa_cfg.rotary_dim = std::min(raw_rotary, min_dim);
    qsa_cfg.mrope_section = {qsa_cfg.rotary_dim / 2U, 0U, 0U};
    qsa_cfg.mrope_interleaved = false;
    qsa_cfg.kv_codec = qsa::QsaKvCodec::Int8;
    return align_up_u64(static_cast<uint64_t>(qsa::compute_qsa_tail_state_bytes(
                            qsa_cfg, batch, spec.kv.global_layers, qsa::kQsaMaxSpecWindow)),
                        kStageFieldAlign);
}

[[nodiscard]] ple::PleConfig make_ple_config(const ModelFootprintSpec& spec) noexcept {
    ple::PleConfig ple_cfg{};
    if (spec.vocab_size > 0U) {
        ple_cfg.vocab_size = spec.vocab_size;
    }
    if (spec.hidden_size > 0U) {
        ple_cfg.hidden_size = spec.hidden_size;
    }
    return ple_cfg;
}

[[nodiscard]] uint64_t compute_qwen4_ple_conv_persistent_bytes(const ModelFootprintSpec& spec,
                                                               uint32_t batch) noexcept {
    if (!spec.has_ple()) {
        return 0ULL;
    }
    const ple::PleConfig ple_cfg = make_ple_config(spec);
    return align_up_u64(ple::compute_ple_conv_state_bytes(ple_cfg, batch), kStageFieldAlign) +
           align_up_u64(ple::compute_ple_conv_stage_bytes(ple_cfg, batch, ple::kPleMaxSpecWindow),
                        kStageFieldAlign);
}

void fill_stateless_readout_persistent_and_staging(const ModelFootprintSpec& spec,
                                                   uint32_t global_rp, uint32_t ctx,
                                                   PersistentAndStagingSizes& out) noexcept {
    // Match PplxDecider4bWeights persistent scratch (FP8 device scales for quantized .warp
    // only + GDN FP32 params + partial RoPE lo/hi tables) and PplxDecider4bRunner::create's
    // 4 KiB graph_io_pinned_ buffer when GDN layers are present.
    uint64_t fp8_scales_bytes = 0ULL;
    if (spec.uses_quantized_scales && (spec.gdn.layers > 0U || spec.kv.global_layers > 0U)) {
        const uint64_t fp8_scale_slots = (static_cast<uint64_t>(spec.gdn.layers) * 3ULL) +
                                         (static_cast<uint64_t>(spec.kv.global_layers) * 4ULL) +
                                         1ULL;
        fp8_scales_bytes = fp8_scale_slots * kStageFieldAlign;
    }
    const uint64_t gdn_vec_stride =
        align_up_u64(static_cast<uint64_t>(spec.gdn.v_heads) * sizeof(float), kStageFieldAlign);
    const uint64_t gdn_params_bytes =
        static_cast<uint64_t>(spec.gdn.layers) * 2ULL * gdn_vec_stride;
    const uint64_t rope_lo = rope_lo_aligned_bytes(global_rp);
    const uint64_t rope_hi = rope_hi_aligned_bytes(global_rp, ctx);

    out.persistent_fixed_bytes = fp8_scales_bytes + gdn_params_bytes + rope_lo;
    out.persistent_scratch_bytes = out.persistent_fixed_bytes + rope_hi;
    out.pinned_fixed_bytes = (spec.gdn.layers > 0U) ? kPageAlign4K : 0ULL;
    out.pinned_staging_bytes = out.pinned_fixed_bytes;
}

[[nodiscard]] uint64_t compute_moe_persistent_bytes(const ModelFootprintSpec& spec,
                                                    bool is_qwen4) noexcept {
    if (!spec.is_moe() || spec.moe.layers == 0U || spec.moe.num_experts == 0U) {
        return 0ULL;
    }
    // Match persistent MoE metadata in ScopedPersistentScratch:
    // d_expert_slot + d_online_counts + d_stream_ptrs[2]; INT4_SYM_G32 MoE (non-QWEN4EXP)
    // additionally allocates d_tma_bank[2] + d_tma_slots.
    constexpr uint64_t kMoeSlotTmaDescBytes = 512ULL;
    const auto num_experts = static_cast<uint64_t>(spec.moe.num_experts);
    const uint64_t total_experts = static_cast<uint64_t>(spec.moe.layers) * num_experts;
    uint64_t bytes = align_up_u64(total_experts * sizeof(int32_t), kStageFieldAlign) +
                     align_up_u64(total_experts * sizeof(uint32_t), kStageFieldAlign) +
                     align_up_u64(2ULL * num_experts * sizeof(uint64_t), kStageFieldAlign);
    if (!is_qwen4) {
        bytes += align_up_u64(2ULL * num_experts * kMoeSlotTmaDescBytes, kStageFieldAlign) +
                 align_up_u64(total_experts * kMoeSlotTmaDescBytes, kStageFieldAlign);
    }
    return bytes;
}

[[nodiscard]] PersistentAndStagingSizes
compute_persistent_and_staging(const ModelFootprintSpec& spec, const ModelKvGeometry& kv_geom,
                               uint32_t max_batch, uint32_t max_context_tokens,
                               uint32_t max_chunk_tokens,
                               uint32_t eval_lm_head_micro_batch) noexcept {
    PersistentAndStagingSizes out{};
    const uint32_t batch = std::max(1U, max_batch);
    const uint32_t ctx = std::max(1U, max_context_tokens);
    const uint32_t chunk = std::max(1U, max_chunk_tokens);
    const uint32_t eval_mb = std::max(1U, eval_lm_head_micro_batch);
    const bool is_qwen4 = (spec.arch_id == static_cast<uint32_t>(warp::WarpArchId::QWEN4EXP));

    uint32_t swa_rp = 0U;
    if (spec.kv.swa_layers > 0U) {
        swa_rp = (spec.kv.swa_rotary_pairs > 0U) ? spec.kv.swa_rotary_pairs
                                                 : (spec.kv.swa_head_dim / 2U);
    }
    uint32_t global_rp = 0U;
    if (!is_qwen4 && spec.kv.global_layers > 0U) {
        global_rp = (spec.kv.global_rotary_pairs > 0U) ? spec.kv.global_rotary_pairs
                                                       : (spec.kv.global_head_dim / 2U);
    }
    out.swa_rotary_pairs = swa_rp;
    out.global_rotary_pairs = global_rp;
    out.global_block_tokens = kv_geom.global.block_tokens;

    if (spec.pipeline_kind == WARP_PIPELINE_B) {
        return out;
    }

    if (spec.stateless_readout) {
        fill_stateless_readout_persistent_and_staging(spec, global_rp, ctx, out);
        return out;
    }

    // Match Gemma4_12bWeights (RoPE) + SchedulerPipeA::init_gpu_resources() exact persistent
    // VA_Scratch & pinned host staging layout (256 B field alignment, 4 KiB host page mapping).
    const uint64_t rope_lo = rope_lo_aligned_bytes(swa_rp) + rope_lo_aligned_bytes(global_rp);
    const uint64_t rope_hi =
        rope_hi_aligned_bytes(swa_rp, ctx) + rope_hi_aligned_bytes(global_rp, ctx);

    const uint32_t max_bucket =
        std::max({batch, select_decode_bucket_u32(batch, batch), kMaxFfDecodeRows});
    const uint32_t max_meta_rows = std::max(chunk, max_bucket);
    const uint64_t max_bias_entries = static_cast<uint64_t>(max_bucket) * kBiasEntriesPerRowCap;

    uint64_t swa_table_entries = 0ULL;
    if (kv_geom.swa.active && kv_geom.swa.block_tokens > 0U) {
        const uint64_t ring_cap =
            (kv_geom.swa.ring_capacity_tokens > 0U) ? kv_geom.swa.ring_capacity_tokens : ctx;
        const uint64_t max_swa_blocks = ceil_div_u64(ring_cap, kv_geom.swa.block_tokens);
        swa_table_entries = static_cast<uint64_t>(kv_geom.swa.num_layers) * batch * max_swa_blocks;
    }

    uint64_t global_table_entries = 0ULL;
    if (kv_geom.global.active && kv_geom.global.block_tokens > 0U) {
        const uint64_t max_global_blocks = ceil_div_u64(ctx, kv_geom.global.block_tokens);
        global_table_entries =
            static_cast<uint64_t>(kv_geom.global.num_layers) * batch * max_global_blocks;
    }

    uint64_t cursor = 0ULL;
    auto push_field = [&](uint64_t bytes) noexcept {
        cursor = align_up_u64(cursor, kStageFieldAlign);
        cursor += bytes;
    };
    push_field(static_cast<uint64_t>(max_meta_rows) * sizeof(int32_t));
    push_field(static_cast<uint64_t>(max_meta_rows) * sizeof(int32_t));
    push_field(static_cast<uint64_t>(max_meta_rows) * sizeof(int32_t));
    push_field(static_cast<uint64_t>(max_meta_rows) * sizeof(int32_t));
    push_field(static_cast<uint64_t>(max_bucket) * sizeof(sampling::DeviceSamplingRowParams));
    push_field(max_bias_entries * sizeof(sampling::LogitBiasEntry));
    push_field(std::max<uint64_t>(1ULL, swa_table_entries) * sizeof(uint32_t));
    const uint64_t stage_before_global = align_up_u64(cursor, kStageFieldAlign);
    push_field(std::max<uint64_t>(1ULL, global_table_entries) * sizeof(uint32_t));
    const uint64_t stage_total = align_up_u64(cursor, kStageFieldAlign);

    uint64_t total_mask_bytes = 0ULL;
    if (spec.vocab_size > 0U) {
        const uint64_t mask_words = (static_cast<uint64_t>(spec.vocab_size) + 31ULL) / 32ULL;
        const uint64_t mask_stride = align_up_u64(mask_words * sizeof(uint32_t), kStageFieldAlign);
        total_mask_bytes = static_cast<uint64_t>(batch) * mask_stride;
    }

    const uint64_t res_bytes =
        static_cast<uint64_t>(max_bucket) * sizeof(sampling::SamplingTokenResult);
    const uint64_t res_scratch_aligned = align_up_u64(res_bytes, kStageFieldAlign);

    const uint32_t max_logits_rows = std::max(max_bucket, eval_mb);
    const uint64_t samp_scratch_bytes =
        static_cast<uint64_t>(max_logits_rows) * kSamplingScratchBytesPerRow;
    const uint64_t forced_targets_bytes =
        align_up_u64(static_cast<uint64_t>(max_logits_rows) * sizeof(int32_t), kStageFieldAlign);
    const uint64_t forced_outputs_bytes = align_up_u64(static_cast<uint64_t>(max_logits_rows) *
                                                           sizeof(sampling::ForcedScoreRowOutput),
                                                       kStageFieldAlign);

    const uint64_t moe_persistent_bytes = compute_moe_persistent_bytes(spec, is_qwen4);

    uint64_t qsa_ple_persistent_bytes = 0ULL;
    if (is_qwen4) {
        qsa_ple_persistent_bytes = compute_qwen4_qsa_tail_persistent_bytes(spec, batch) +
                                   compute_qwen4_ple_conv_persistent_bytes(spec, batch);
    }

    uint64_t vision_persistent_bytes = 0ULL;
    if (!is_qwen4 && spec.has_vision()) {
        vision_persistent_bytes = align_up_u64(
            static_cast<uint64_t>(scheduler::kMaxMultimodalSpans) * sizeof(attn::AttnBidirSpan),
            kStageFieldAlign);
    }

    const uint64_t fixed_non_stage_persistent =
        rope_lo + moe_persistent_bytes + qsa_ple_persistent_bytes + vision_persistent_bytes +
        total_mask_bytes + res_scratch_aligned + samp_scratch_bytes + forced_targets_bytes +
        forced_outputs_bytes;
    out.stage_fixed_bytes = stage_before_global;
    out.persistent_fixed_bytes = fixed_non_stage_persistent + stage_before_global;
    out.persistent_scratch_bytes = fixed_non_stage_persistent + rope_hi + stage_total;

    const uint64_t host_stage = align_up_u64(stage_total, kPageAlign4K);
    const uint64_t host_results = align_up_u64(res_bytes, kPageAlign4K);
    const uint64_t host_bitmasks =
        (total_mask_bytes > 0ULL) ? align_up_u64(total_mask_bytes, kPageAlign4K) : 0ULL;
    out.pinned_fixed_bytes = host_results + host_bitmasks;
    out.pinned_staging_bytes = host_stage + out.pinned_fixed_bytes;
    return out;
}

struct EvalContextCheck {
    bool fits = false;
    bool vram_ok = false;
    bool persistent_ok = false;
    bool pinned_ok = false;
    bool host_ram_ok = false;
    uint64_t swa_pages = 0ULL;
    uint64_t global_pages = 0ULL;
    uint64_t vram_kv_bytes = 0ULL;
    uint64_t persistent_scratch_bytes = 0ULL;
    uint64_t pinned_total_bytes = 0ULL;
    uint64_t vram_mmu_bytes = 0ULL;
    uint64_t driver_ram_bytes = 0ULL;
    uint64_t vram_total_required = 0ULL;
    uint64_t vram_deficit = 0ULL;
    uint64_t pinned_deficit = 0ULL;
    uint64_t ram_deficit = 0ULL;
};

struct ActiveVramBytes {
    uint64_t weights = 0ULL;
    uint64_t moe = 0ULL;
    uint64_t vision = 0ULL;
    uint64_t audio = 0ULL;
    uint64_t gdn = 0ULL;
};

struct ActivePinnedBytes {
    uint64_t embed = 0ULL;
    uint64_t gdn_snap = 0ULL;
    uint64_t moe = 0ULL;
    uint64_t vision = 0ULL;
    uint64_t audio = 0ULL;
    uint64_t drafter = 0ULL;
};

struct ActiveEvalParams {
    const ModelFootprintSpec& spec;
    const BudgetSnapshot& budget;
    const ModelKvGeometry& kv_geom;
    uint32_t max_batch = 1U;
    uint32_t max_chunk_tokens = kDefaultMaxChunkTokens;
    uint32_t eval_lm_head_micro_batch = kDefaultEvalLmHeadMicroBatch;
    bool prefix_cache = true;
    ActiveVramBytes vram{};
    ActivePinnedBytes pinned{};
    uint64_t extra_runtime_overhead_bytes = 0ULL;
    uint64_t host_ple_bytes = 0ULL;
    uint64_t arena_avail_no_park = 0ULL;
    uint64_t arena_avail_with_park = 0ULL;
    uint64_t vram_available = 0ULL;
};

[[nodiscard]] uint64_t
compute_drafter_graph_overflow_bytes(const ModelFootprintSpec& spec, const BudgetSnapshot& budget,
                                     uint32_t model_flags,
                                     warp_speculative_mode_t resolved_spec) noexcept {
    // DFlash 2's 1-CUDA-Graph commit+draft reserves kEstimatedBytesPerGraph (22 MiB) from the
    // engine-wide CudaGraphsPoolBudget already counted in base_runtime_overhead_bytes. Charge only
    // any shortfall below kEstimatedBytesPerGraph so the global pool is never double-counted.
    if (resolved_spec != WARP_SPECULATIVE_ENABLED || spec.weights.vram_drafter_slot_bytes == 0ULL ||
        (model_flags & WARP_MODEL_FLAG_DISABLE_CUDA_GRAPHS) != 0U ||
        budget.cuda_graphs_pool_bytes == 0ULL) {
        return 0ULL;
    }
    return sat_sub_u64(kEstimatedBytesPerGraph, budget.cuda_graphs_pool_bytes);
}

[[nodiscard]] EvalContextCheck evaluate_active_at_ctx(const ActiveEvalParams& p,
                                                      uint32_t ctx) noexcept {
    EvalContextCheck res{};
    res.swa_pages = group_bounded_kv_pages(p.kv_geom.swa, ctx, p.max_batch, p.prefix_cache,
                                           p.kv_geom.va_max_pages);
    res.global_pages = group_bounded_kv_pages(p.kv_geom.global, ctx, p.max_batch, p.prefix_cache,
                                              p.kv_geom.va_max_pages);
    res.vram_kv_bytes = (res.swa_pages + res.global_pages) * kVmmPageBytes;

    const PersistentAndStagingSizes ps = compute_persistent_and_staging(
        p.spec, p.kv_geom, p.max_batch, ctx, p.max_chunk_tokens, p.eval_lm_head_micro_batch);
    res.persistent_scratch_bytes = ps.persistent_scratch_bytes;
    res.pinned_total_bytes = sat_add_u64({
        p.pinned.embed,
        p.pinned.gdn_snap,
        p.pinned.moe,
        p.pinned.vision,
        p.pinned.audio,
        p.pinned.drafter,
        ps.pinned_staging_bytes,
    });
    res.vram_mmu_bytes = pinned_mmu_vram_overhead_bytes(res.pinned_total_bytes);
    res.driver_ram_bytes = pinned_driver_ram_overhead_bytes(res.pinned_total_bytes);

    res.vram_total_required = sat_add_u64({
        p.vram.weights,
        p.vram.moe,
        p.vram.vision,
        p.vram.audio,
        res.vram_kv_bytes,
        p.vram.gdn,
        p.budget.vram_reserved_runtime_overhead_bytes,
        p.extra_runtime_overhead_bytes,
        res.vram_mmu_bytes,
    });
    res.vram_deficit = sat_sub_u64(res.vram_total_required, p.vram_available);
    res.vram_ok = (res.vram_deficit == 0ULL);

    const uint64_t pers_cap = p.budget.persistent_scratch_capacity_bytes;
    res.persistent_ok =
        (pers_cap == 0ULL) || (sat_add_u64(p.budget.persistent_scratch_used_bytes,
                                           res.persistent_scratch_bytes) <= pers_cap);

    if (p.budget.host.pinned_budget_bytes > 0ULL) {
        const uint64_t total_pinned = sat_add_u64(
            {p.budget.host.pinned_used_bytes, res.pinned_total_bytes, res.driver_ram_bytes});
        res.pinned_deficit = sat_sub_u64(total_pinned, p.budget.host.pinned_budget_bytes);
    }
    res.pinned_ok = (res.pinned_deficit == 0ULL);

    if (p.budget.host.ram_available_bytes > 0ULL) {
        const uint64_t total_host = sat_add_u64({
            p.budget.host.ram_used_by_models_bytes,
            res.pinned_total_bytes,
            res.driver_ram_bytes,
            p.spec.weights.host_ram_bytes,
            p.host_ple_bytes,
        });
        res.ram_deficit = sat_sub_u64(total_host, p.budget.host.ram_available_bytes);
    }
    res.host_ram_ok = (res.ram_deficit == 0ULL);

    res.fits = res.vram_ok && res.persistent_ok && res.pinned_ok && res.host_ram_ok;
    return res;
}

// Next step boundary <= native_ctx where none of ceil(c/swa_bt), ceil(c/global_bt), or
// ceil(c/256) increases; evaluate_active_at_ctx is constant across [c, next_same_bucket_end(c)].
[[nodiscard]] uint32_t next_same_bucket_end(const ModelKvGeometry& kv_geom, uint32_t c,
                                            uint32_t native_ctx) noexcept {
    uint64_t cap = native_ctx;
    cap = std::min(cap, ceil_div_u64(c, kRopeLoEntries) * kRopeLoEntries);
    if (kv_geom.swa.active && kv_geom.swa.block_tokens > 0U &&
        (kv_geom.swa.ring_capacity_tokens == 0U || c < kv_geom.swa.ring_capacity_tokens)) {
        uint64_t swa_end = ceil_div_u64(c, kv_geom.swa.block_tokens) * kv_geom.swa.block_tokens;
        if (kv_geom.swa.ring_capacity_tokens > 0U) {
            swa_end = std::min<uint64_t>(swa_end, kv_geom.swa.ring_capacity_tokens);
        }
        cap = std::min(cap, swa_end);
    }
    if (kv_geom.global.active && kv_geom.global.block_tokens > 0U) {
        cap = std::min(cap,
                       ceil_div_u64(c, kv_geom.global.block_tokens) * kv_geom.global.block_tokens);
    }
    return static_cast<uint32_t>(std::max<uint64_t>(c, cap));
}

[[nodiscard]] uint32_t prev_bucket_boundary(const ModelKvGeometry& kv_geom, uint32_t c) noexcept {
    if (c <= 1U) {
        return 0U;
    }
    uint64_t best = 1ULL;
    const auto consider = [&](uint64_t stride) noexcept {
        if (stride == 0U) {
            return;
        }
        const uint64_t rem = c % stride;
        const uint64_t prev = (rem == 0ULL) ? (c - stride) : (c - rem);
        if (prev >= 1ULL && prev < c) {
            best = std::max(best, prev);
        }
    };
    consider(kRopeLoEntries);
    if (kv_geom.swa.active && kv_geom.swa.block_tokens > 0U &&
        (kv_geom.swa.ring_capacity_tokens == 0U || c <= kv_geom.swa.ring_capacity_tokens)) {
        consider(kv_geom.swa.block_tokens);
    }
    if (kv_geom.global.active && kv_geom.global.block_tokens > 0U) {
        consider(kv_geom.global.block_tokens);
    }
    return static_cast<uint32_t>(best);
}

// Invert total + ceil(total/36) <= rem -> total <= floor(rem * 36 / 37).
[[nodiscard]] constexpr uint64_t invert_pinned_overhead_limit(uint64_t rem) noexcept {
    return ((rem / 37ULL) * 36ULL) + (((rem % 37ULL) * 36ULL) / 37ULL);
}

[[nodiscard]] uint32_t solve_scratch_ctx_upper_bound(const ActiveEvalParams& p,
                                                     const PersistentAndStagingSizes& ps1,
                                                     uint32_t native_ctx) noexcept {
    const uint64_t pers_cap = p.budget.persistent_scratch_capacity_bytes;
    if (pers_cap == 0ULL) {
        return native_ctx;
    }
    const uint64_t avail_pers = sat_sub_u64(
        pers_cap, sat_add_u64(p.budget.persistent_scratch_used_bytes, ps1.persistent_fixed_bytes));
    const uint64_t rope_bytes_per_hi_row =
        static_cast<uint64_t>(ps1.swa_rotary_pairs + ps1.global_rotary_pairs) * 2ULL *
        sizeof(float);
    const uint64_t global_tbl_bytes_per_blk =
        (!p.spec.stateless_readout && p.kv_geom.global.active)
            ? (static_cast<uint64_t>(p.kv_geom.global.num_layers) * p.max_batch * sizeof(uint32_t))
            : 0ULL;
    const double rope_rate =
        static_cast<double>(rope_bytes_per_hi_row) / static_cast<double>(kRopeLoEntries);
    const double tbl_rate = (global_tbl_bytes_per_blk > 0ULL && p.kv_geom.global.block_tokens > 0U)
                                ? (static_cast<double>(global_tbl_bytes_per_blk) /
                                   static_cast<double>(p.kv_geom.global.block_tokens))
                                : 0.0;
    const double rate = rope_rate + tbl_rate;
    if (rate <= 0.0) {
        return native_ctx;
    }
    const auto est = static_cast<uint64_t>(std::floor(static_cast<double>(avail_pers) / rate));
    return static_cast<uint32_t>(std::clamp<uint64_t>(est, 1ULL, native_ctx));
}

[[nodiscard]] uint32_t solve_host_ctx_upper_bound(const ActiveEvalParams& p,
                                                  const PersistentAndStagingSizes& ps1,
                                                  uint32_t native_ctx) noexcept {
    if (p.spec.stateless_readout || !p.kv_geom.global.active ||
        p.kv_geom.global.block_tokens == 0U) {
        return native_ctx;
    }
    uint64_t max_stage_bytes = std::numeric_limits<uint64_t>::max();
    const uint64_t base_pinned = sat_add_u64({
        p.pinned.embed,
        p.pinned.gdn_snap,
        p.pinned.moe,
        p.pinned.vision,
        p.pinned.audio,
        p.pinned.drafter,
        ps1.pinned_fixed_bytes,
    });
    if (p.budget.host.pinned_budget_bytes > 0ULL) {
        const uint64_t pinned_rem =
            sat_sub_u64(p.budget.host.pinned_budget_bytes, p.budget.host.pinned_used_bytes);
        max_stage_bytes = std::min(
            max_stage_bytes, sat_sub_u64(invert_pinned_overhead_limit(pinned_rem), base_pinned));
    }
    if (p.budget.host.ram_available_bytes > 0ULL) {
        const uint64_t ram_rem = sat_sub_u64(p.budget.host.ram_available_bytes,
                                             sat_add_u64({
                                                 p.budget.host.ram_used_by_models_bytes,
                                                 p.spec.weights.host_ram_bytes,
                                                 p.host_ple_bytes,
                                             }));
        max_stage_bytes = std::min(max_stage_bytes,
                                   sat_sub_u64(invert_pinned_overhead_limit(ram_rem), base_pinned));
    }
    if (max_stage_bytes == std::numeric_limits<uint64_t>::max()) {
        return native_ctx;
    }
    const uint64_t global_tbl_avail = sat_sub_u64(max_stage_bytes, ps1.stage_fixed_bytes);
    const uint64_t bytes_per_blk =
        static_cast<uint64_t>(p.kv_geom.global.num_layers) * p.max_batch * sizeof(uint32_t);
    const uint64_t max_blks = (bytes_per_blk > 0ULL) ? (global_tbl_avail / bytes_per_blk) : 0ULL;
    uint64_t max_toks = 0ULL;
    if (!checked_mul_u64(max_blks, p.kv_geom.global.block_tokens, max_toks)) {
        return native_ctx;
    }
    return static_cast<uint32_t>(std::clamp<uint64_t>(max_toks, 1ULL, native_ctx));
}

[[nodiscard]] uint32_t search_dual_kv_below_ring(const ActiveEvalParams& p, uint64_t total_kv_pages,
                                                 uint32_t ring_lim, uint64_t g_lo,
                                                 uint64_t g_hi) noexcept {
    const double swa_bpt = (static_cast<double>(p.kv_geom.swa.num_layers) * p.max_batch *
                            kKvSubBlock64KiB * p.kv_geom.swa.block_ids_per_logical) /
                           static_cast<double>(p.kv_geom.swa.block_tokens);
    const double glob_bpt = (static_cast<double>(p.kv_geom.global.num_layers) * p.max_batch *
                             kKvSubBlock64KiB * p.kv_geom.global.block_ids_per_logical) /
                            static_cast<double>(p.kv_geom.global.block_tokens);
    const double eff_bytes = static_cast<double>(total_kv_pages) *
                             static_cast<double>(kVmmPageBytes) *
                             (p.prefix_cache ? (8.0 / 9.0) : 1.0);
    const auto est_c = static_cast<uint32_t>(std::clamp<uint64_t>(
        static_cast<uint64_t>(eff_bytes / std::max(1.0, swa_bpt + glob_bpt)), 1ULL, ring_lim));
    const uint64_t g0 = group_bounded_kv_pages(p.kv_geom.global, est_c, p.max_batch, p.prefix_cache,
                                               p.kv_geom.va_max_pages);
    uint32_t best = 1U;
    for (int delta = -2; delta <= 2; ++delta) {
        const int64_t cand_g_i64 = static_cast<int64_t>(g0) + delta;
        if (std::cmp_less(cand_g_i64, g_lo) || std::cmp_greater(cand_g_i64, g_hi)) {
            continue;
        }
        const auto cand_g = static_cast<uint64_t>(cand_g_i64);
        const uint32_t c_g = max_ctx_for_group_pages(p.kv_geom.global, cand_g, p.max_batch,
                                                     p.prefix_cache, ring_lim);
        const uint32_t c_s =
            max_ctx_for_group_pages(p.kv_geom.swa, sat_sub_u64(total_kv_pages, cand_g), p.max_batch,
                                    p.prefix_cache, ring_lim);
        const uint32_t cand = std::min(c_g, c_s);
        if (cand > best && evaluate_active_at_ctx(p, cand).vram_ok) {
            best = cand;
        }
    }
    return best;
}

[[nodiscard]] uint32_t solve_vram_ctx_below_swa_ring(const ActiveEvalParams& p,
                                                     uint64_t total_kv_pages) noexcept {
    const uint32_t ring_lim = p.kv_geom.swa.ring_capacity_tokens - 1U;
    if (!p.kv_geom.global.active) {
        return max_ctx_for_group_pages(p.kv_geom.swa, total_kv_pages, p.max_batch, p.prefix_cache,
                                       ring_lim);
    }
    const uint64_t g_lo = group_bounded_kv_pages(p.kv_geom.global, 1U, p.max_batch, p.prefix_cache,
                                                 p.kv_geom.va_max_pages);
    const uint64_t g_hi = group_bounded_kv_pages(p.kv_geom.global, ring_lim, p.max_batch,
                                                 p.prefix_cache, p.kv_geom.va_max_pages);
    if (g_lo == g_hi) {
        const uint64_t swa_avail = sat_sub_u64(total_kv_pages, g_lo);
        return max_ctx_for_group_pages(p.kv_geom.swa, swa_avail, p.max_batch, p.prefix_cache,
                                       ring_lim);
    }
    return search_dual_kv_below_ring(p, total_kv_pages, ring_lim, g_lo, g_hi);
}

[[nodiscard]] uint32_t solve_vram_ctx_upper_bound(const ActiveEvalParams& p,
                                                  uint32_t native_ctx) noexcept {
    if (!p.spec.has_kv_cache()) {
        return native_ctx;
    }
    const EvalContextCheck check1 = evaluate_active_at_ctx(p, 1U);
    const uint64_t kv_vram_avail =
        sat_sub_u64(p.arena_avail_with_park, sat_add_u64({
                                                 p.vram.weights,
                                                 p.vram.moe,
                                                 p.vram.vision,
                                                 p.vram.audio,
                                                 p.vram.gdn,
                                                 p.extra_runtime_overhead_bytes,
                                                 check1.vram_mmu_bytes,
                                             }));
    const uint64_t total_kv_pages = kv_vram_avail / kVmmPageBytes;

    const bool has_swa_ring = p.kv_geom.swa.active && p.kv_geom.swa.ring_capacity_tokens > 0U &&
                              p.kv_geom.swa.ring_capacity_tokens < native_ctx;
    if (has_swa_ring && !evaluate_active_at_ctx(p, p.kv_geom.swa.ring_capacity_tokens).vram_ok) {
        return solve_vram_ctx_below_swa_ring(p, total_kv_pages);
    }

    // Regime A: SWA is saturated at ring_capacity_tokens (or absent).
    const uint32_t swa_eval_ctx = has_swa_ring ? p.kv_geom.swa.ring_capacity_tokens : native_ctx;
    const uint64_t swa_fixed_pages =
        p.kv_geom.swa.active ? group_bounded_kv_pages(p.kv_geom.swa, swa_eval_ctx, p.max_batch,
                                                      p.prefix_cache, p.kv_geom.va_max_pages)
                             : 0ULL;
    if (p.kv_geom.global.active) {
        const uint64_t global_pages_avail = sat_sub_u64(total_kv_pages, swa_fixed_pages);
        return max_ctx_for_group_pages(p.kv_geom.global, global_pages_avail, p.max_batch,
                                       p.prefix_cache, native_ctx);
    }
    if (p.kv_geom.swa.active && !has_swa_ring) {
        return max_ctx_for_group_pages(p.kv_geom.swa, total_kv_pages, p.max_batch, p.prefix_cache,
                                       native_ctx);
    }
    return native_ctx;
}

// Exact boundary snap: step down across discrete alignment boundaries if slightly over, or up
// to the exact highest feasible boundary (bounded O(1) discrete rounding adjustment).
[[nodiscard]] uint32_t snap_ctx_to_feasible_boundary(const ActiveEvalParams& p,
                                                     uint32_t initial_ctx,
                                                     uint32_t native_ctx) noexcept {
    uint32_t c = initial_ctx;
    while (c > 1U && !evaluate_active_at_ctx(p, c).fits) {
        const uint32_t prev = prev_bucket_boundary(p.kv_geom, c);
        c = (prev < c && prev >= 1U) ? prev : (c - 1U);
    }
    if (!evaluate_active_at_ctx(p, c).fits) {
        return 0U;
    }

    c = next_same_bucket_end(p.kv_geom, c, native_ctx);
    while (c < native_ctx) {
        const uint32_t next_c = next_same_bucket_end(p.kv_geom, c + 1U, native_ctx);
        if (!evaluate_active_at_ctx(p, next_c).fits) {
            break;
        }
        c = next_c;
    }
    return c;
}

[[nodiscard]] uint32_t solve_max_ctx_analytical(const ActiveEvalParams& p,
                                                uint32_t native_ctx) noexcept {
    if (native_ctx == 0U || !evaluate_active_at_ctx(p, 1U).fits) {
        return 0U;
    }
    if (evaluate_active_at_ctx(p, native_ctx).fits) {
        return native_ctx;
    }

    const PersistentAndStagingSizes ps1 = compute_persistent_and_staging(
        p.spec, p.kv_geom, p.max_batch, 1U, p.max_chunk_tokens, p.eval_lm_head_micro_batch);

    const uint32_t ctx_scratch = solve_scratch_ctx_upper_bound(p, ps1, native_ctx);
    const uint32_t ctx_host = solve_host_ctx_upper_bound(p, ps1, native_ctx);
    const uint32_t ctx_vram = solve_vram_ctx_upper_bound(p, native_ctx);
    const uint32_t initial_ctx = std::min({
        native_ctx,
        std::max(1U, ctx_vram),
        std::max(1U, ctx_scratch),
        std::max(1U, ctx_host),
    });
    return snap_ctx_to_feasible_boundary(p, initial_ctx, native_ctx);
}

struct FeasibilityRequest {
    uint32_t flags = WARP_MODEL_FLAG_NONE;
    uint32_t max_batch = 1U;
    uint32_t req_ctx = kDefaultMaxContextTokens;
    uint32_t native_ctx = kDefaultMaxContextTokens;
    uint32_t max_chunk = kDefaultMaxChunkTokens;
    uint32_t eval_mb = kDefaultEvalLmHeadMicroBatch;
    uint32_t req_codec = static_cast<uint32_t>(WARP_KV_CODEC_AUTO);
    uint32_t req_spec = static_cast<uint32_t>(WARP_SPECULATIVE_AUTO);
    uint32_t req_vision_mode = static_cast<uint32_t>(WARP_VISION_MODE_AUTO);
    uint32_t req_audio_mode = static_cast<uint32_t>(WARP_AUDIO_MODE_AUTO);
    uint32_t req_ple_placement = static_cast<uint32_t>(WARP_PLE_PLACEMENT_AUTO);
    uint64_t moe_vram_budget_bytes = 0ULL;
    warp_residency_t target_residency = WARP_RESIDENCY_VRAM_ACTIVE;
    warp_kv_codec_t resolved_codec = WARP_KV_CODEC_BF16;
    warp_speculative_mode_t resolved_spec = WARP_SPECULATIVE_DISABLED;
    warp_vision_mode_t resolved_vision_mode = WARP_VISION_MODE_DISABLED;
    warp_audio_mode_t resolved_audio_mode = WARP_AUDIO_MODE_DISABLED;
    warp_ple_placement_t resolved_ple_placement = WARP_PLE_PLACEMENT_AUTO;
    uint64_t resolved_host_ple_bytes = 0ULL;
};

struct KvPageCounts {
    uint64_t swa = 0ULL;
    uint64_t global = 0ULL;
};

struct VramAvailability {
    uint64_t arena_avail_no_park = 0ULL;
    uint64_t arena_avail_with_park = 0ULL;
    uint64_t vram_avail_with_park = 0ULL;
    uint64_t vram_avail_no_park = 0ULL;
};

[[nodiscard]] VramAvailability compute_vram_availability(const BudgetSnapshot& budget) noexcept {
    const uint64_t other_after_park = sat_sub_u64(budget.vram_occupied_by_other_models_bytes,
                                                  budget.vram_reclaimable_by_parking_bytes);
    const uint64_t arena_avail_no_park = sat_sub_u64(budget.vram_budget_for_arenas_bytes,
                                                     budget.vram_occupied_by_other_models_bytes);
    const uint64_t arena_avail_with_park =
        sat_sub_u64(budget.vram_budget_for_arenas_bytes, other_after_park);
    return VramAvailability{
        .arena_avail_no_park = arena_avail_no_park,
        .arena_avail_with_park = arena_avail_with_park,
        .vram_avail_with_park =
            sat_add_u64(arena_avail_with_park, budget.vram_reserved_runtime_overhead_bytes),
        .vram_avail_no_park =
            sat_add_u64(arena_avail_no_park, budget.vram_reserved_runtime_overhead_bytes),
    };
}

[[nodiscard]] FeasibilityRequest
normalize_feasibility_request(const ModelFootprintSpec& spec,
                              const warp_model_config_t* req_cfg) noexcept {
    FeasibilityRequest req{};
    req.flags = (req_cfg != nullptr) ? req_cfg->flags : WARP_MODEL_FLAG_NONE;
    const uint32_t default_batch =
        spec.stateless_readout ? 1U : std::max(1U, spec.default_max_batch);
    req.native_ctx =
        (spec.native_context_tokens > 0U) ? spec.native_context_tokens : kDefaultMaxContextTokens;
    req.max_batch =
        (req_cfg != nullptr && req_cfg->max_batch > 0U) ? req_cfg->max_batch : default_batch;
    const uint32_t default_ctx_cap = (spec.pipeline_kind == WARP_PIPELINE_B)
                                         ? kDefaultPipeBMaxContextTokens
                                         : kDefaultMaxContextTokens;
    req.req_ctx = (req_cfg != nullptr && req_cfg->max_context_tokens > 0U)
                      ? req_cfg->max_context_tokens
                      : std::min(default_ctx_cap, req.native_ctx);
    req.max_chunk = (req_cfg != nullptr && req_cfg->max_chunk_tokens > 0U)
                        ? req_cfg->max_chunk_tokens
                        : kDefaultMaxChunkTokens;
    req.eval_mb = (req_cfg != nullptr && req_cfg->eval_lm_head_micro_batch > 0U)
                      ? req_cfg->eval_lm_head_micro_batch
                      : kDefaultEvalLmHeadMicroBatch;
    if (req_cfg == nullptr) {
        return req;
    }
    req.req_codec = req_cfg->kv_codec;
    req.req_spec = req_cfg->speculative;
    req.req_vision_mode = req_cfg->vision_mode;
    req.req_audio_mode = req_cfg->audio_mode;
    req.req_ple_placement = req_cfg->ple_placement;
    req.moe_vram_budget_bytes = req_cfg->moe_vram_budget_bytes;
    if (req_cfg->target_residency == static_cast<uint32_t>(WARP_TARGET_RESIDENCY_RAM_PARKED)) {
        req.target_residency = WARP_RESIDENCY_RAM_PARKED;
    } else if (req_cfg->target_residency == static_cast<uint32_t>(WARP_TARGET_RESIDENCY_UNLOADED)) {
        req.target_residency = WARP_RESIDENCY_UNLOADED;
    }
    return req;
}

struct PolicyInfeasibleDetail {
    warp_infeasible_reason_t reason = WARP_INFEASIBLE_NONE;
    warp_kv_codec_t recommended_codec = WARP_KV_CODEC_BF16;
    warp_vision_mode_t recommended_vision_mode = WARP_VISION_MODE_DISABLED;
    warp_audio_mode_t recommended_audio_mode = WARP_AUDIO_MODE_DISABLED;
    warp_ple_placement_t recommended_ple_placement = WARP_PLE_PLACEMENT_AUTO;
};

[[nodiscard]] warp_feasibility_t
make_policy_infeasible(const ModelFootprintSpec& spec, const BudgetSnapshot& budget,
                       const FeasibilityRequest& req,
                       const PolicyInfeasibleDetail& detail) noexcept {
    const VramAvailability avail = compute_vram_availability(budget);
    warp_feasibility_t out{};
    out.feasible = 0U;
    out.infeasible_reason = static_cast<uint32_t>(detail.reason);
    out.recommended_kv_codec = static_cast<uint32_t>(detail.recommended_codec);
    out.recommended_profile =
        static_cast<uint32_t>(MemoryGovernorCore::resolve_profile(spec, budget, req.flags));
    out.recommended_max_batch = req.max_batch;
    out.recommended_residency = static_cast<uint32_t>(req.target_residency);
    out.vram_weights_bytes = spec.effective_vram_weights_bytes(req.flags);
    out.vram_runtime_overhead_bytes = budget.vram_reserved_runtime_overhead_bytes;
    out.vram_available_bytes = avail.vram_avail_with_park;
    out.vram_gdn_slot_bytes = compute_gdn_slot_vram_bytes(spec);
    out.pinned_ram_bytes = spec.effective_pinned_embed_bytes(req.flags);
    out.vram_mmu_overhead_bytes = pinned_mmu_vram_overhead_bytes(out.pinned_ram_bytes);
    out.pinned_driver_ram_overhead_bytes = pinned_driver_ram_overhead_bytes(out.pinned_ram_bytes);
    out.host_ram_bytes = spec.weights.host_ram_bytes;
    out.recommended_vision_mode = static_cast<uint32_t>(detail.recommended_vision_mode);
    out.recommended_audio_mode = static_cast<uint32_t>(detail.recommended_audio_mode);
    out.recommended_ple_placement = static_cast<uint32_t>(detail.recommended_ple_placement);
    out.reserved_ple = 0U;
    out.host_ple_bytes = 0ULL;
    return out;
}

void compute_gdn_vram_and_pinned(const ModelFootprintSpec& spec, uint32_t max_batch,
                                 warp_speculative_mode_t resolved_spec, bool prefix_cache,
                                 uint64_t& out_gdn_vram, uint64_t& out_gdn_pinned) noexcept {
    out_gdn_vram = 0ULL;
    out_gdn_pinned = 0ULL;
    if (!spec.has_gdn_state()) {
        return;
    }
    const gdn::GdnConfig gdn_cfg = make_gdn_config(spec);
    const int spec_steps =
        (resolved_spec == WARP_SPECULATIVE_DISABLED) ? 0 : gdn::kGdnMaxSpecWindow;
    out_gdn_vram = gdn::gdn_vram_bytes(static_cast<int>(spec.gdn.layers),
                                       static_cast<int>(max_batch), spec_steps, gdn_cfg);
    if (prefix_cache) {
        const int snap_slots = gdn::gdn_snapshot_pool_slots(static_cast<int>(max_batch));
        out_gdn_pinned =
            gdn::gdn_snapshot_pinned_bytes(static_cast<int>(spec.gdn.layers), snap_slots, gdn_cfg);
        if (spec.has_ple() && snap_slots > 0) {
            out_gdn_pinned += ple::compute_ple_conv_state_bytes(make_ple_config(spec),
                                                                static_cast<uint32_t>(snap_slots));
        }
    }
}

[[nodiscard]] bool auto_media_fits_vram_cushion(const ModelFootprintSpec& spec,
                                                const BudgetSnapshot& budget,
                                                const FeasibilityRequest& req,
                                                uint64_t vram_media_bytes,
                                                uint64_t extra_vram_media_bytes,
                                                uint64_t pinned_media_bytes) noexcept {
    if (const warp_gpu_tier_t min_vram_tier =
            (spec.pipeline_kind == WARP_PIPELINE_B) ? WARP_TIER_24G : WARP_TIER_32G;
        effective_gpu_tier(budget) < min_vram_tier) {
        return false;
    }
    if (const bool explicit_partial_moe =
            spec.is_moe() && req.moe_vram_budget_bytes > 0ULL &&
            align_down_u64(req.moe_vram_budget_bytes, kVmmPageBytes) < spec.moe.vram_experts_bytes;
        explicit_partial_moe) {
        return false;
    }

    const bool prefix_cache = (req.flags & WARP_MODEL_FLAG_DISABLE_PREFIX_CACHE) == 0U;
    uint64_t gdn_vram = 0ULL;
    uint64_t gdn_snap_pinned = 0ULL;
    compute_gdn_vram_and_pinned(spec, req.max_batch, req.resolved_spec, prefix_cache, gdn_vram,
                                gdn_snap_pinned);

    const uint64_t fixed_weights =
        spec.effective_vram_weights_bytes(req.flags, req.resolved_spec, req.max_batch);
    const uint64_t pinned_embed = spec.effective_pinned_embed_bytes(req.flags);
    const uint64_t pinned_drafter = spec.effective_pinned_drafter_bytes(req.resolved_spec);
    const uint64_t extra_runtime_overhead =
        compute_drafter_graph_overflow_bytes(spec, budget, req.flags, req.resolved_spec);
    const uint64_t mmu = pinned_mmu_vram_overhead_bytes(
        sat_add_u64({pinned_embed, gdn_snap_pinned, pinned_media_bytes, pinned_drafter}));
    const uint64_t kv_cushion = spec.has_kv_cache() ? kAutoVisionVramMinKvCushionBytes : 0ULL;

    uint64_t required = 0ULL;
    if (!checked_add_u64(fixed_weights, spec.moe.vram_experts_bytes, required) ||
        !checked_add_u64(required, vram_media_bytes, required) ||
        !checked_add_u64(required, extra_vram_media_bytes, required) ||
        !checked_add_u64(required, gdn_vram, required) ||
        !checked_add_u64(required, extra_runtime_overhead, required) ||
        !checked_add_u64(required, mmu, required) ||
        !checked_add_u64(required, kv_cushion, required)) {
        return false;
    }

    const VramAvailability avail = compute_vram_availability(budget);
    return required <= avail.arena_avail_with_park;
}

[[nodiscard]] Result<warp_vision_mode_t>
resolve_vision_mode(const ModelFootprintSpec& spec, const BudgetSnapshot& budget,
                    const FeasibilityRequest& req) noexcept {
    if (!is_valid_vision_mode_enum(req.req_vision_mode)) {
        return Result<warp_vision_mode_t>::failure("invalid vision_mode enum value");
    }
    const auto mode = static_cast<warp_vision_mode_t>(req.req_vision_mode);
    if (spec.vision.bytes == 0ULL) {
        if (mode == WARP_VISION_MODE_AUTO || mode == WARP_VISION_MODE_DISABLED) {
            return Result<warp_vision_mode_t>::success(WARP_VISION_MODE_DISABLED);
        }
        return Result<warp_vision_mode_t>::failure(
            "vision_mode VRAM/ENCODER_REGION is unsupported by text-only model");
    }
    if (spec.vision.always_resident) {
        if (mode == WARP_VISION_MODE_ENCODER_REGION) {
            return Result<warp_vision_mode_t>::failure(
                "vision_mode ENCODER_REGION is unsupported by always-resident multimodal "
                "projector");
        }
        if (mode == WARP_VISION_MODE_DISABLED) {
            return Result<warp_vision_mode_t>::success(WARP_VISION_MODE_DISABLED);
        }
        return Result<warp_vision_mode_t>::success(WARP_VISION_MODE_VRAM);
    }
    if (mode == WARP_VISION_MODE_DISABLED || mode == WARP_VISION_MODE_VRAM ||
        mode == WARP_VISION_MODE_ENCODER_REGION) {
        return Result<warp_vision_mode_t>::success(mode);
    }
    return Result<warp_vision_mode_t>::success(
        auto_media_fits_vram_cushion(spec, budget, req, spec.vision.bytes, 0ULL, 0ULL)
            ? WARP_VISION_MODE_VRAM
            : WARP_VISION_MODE_ENCODER_REGION);
}

[[nodiscard]] Result<warp_audio_mode_t> resolve_audio_mode(const ModelFootprintSpec& spec,
                                                           const BudgetSnapshot& budget,
                                                           const FeasibilityRequest& req) noexcept {
    if (!is_valid_audio_mode_enum(req.req_audio_mode)) {
        return Result<warp_audio_mode_t>::failure("invalid audio_mode enum value");
    }
    const auto mode = static_cast<warp_audio_mode_t>(req.req_audio_mode);
    if (spec.audio.bytes > 0ULL) {
        if (mode == WARP_AUDIO_MODE_DISABLED || mode == WARP_AUDIO_MODE_VRAM ||
            mode == WARP_AUDIO_MODE_ENCODER_REGION) {
            return Result<warp_audio_mode_t>::success(mode);
        }
        const uint64_t vram_vision =
            (req.resolved_vision_mode == WARP_VISION_MODE_VRAM) ? spec.vision.bytes : 0ULL;
        const uint64_t pinned_vision = (req.resolved_vision_mode == WARP_VISION_MODE_ENCODER_REGION)
                                           ? spec.vision.bytes
                                           : 0ULL;
        return Result<warp_audio_mode_t>::success(
            auto_media_fits_vram_cushion(spec, budget, req, vram_vision, spec.audio.bytes,
                                         pinned_vision)
                ? WARP_AUDIO_MODE_VRAM
                : WARP_AUDIO_MODE_ENCODER_REGION);
    }
    if (spec.vision.has_audio) {
        if (mode == WARP_AUDIO_MODE_ENCODER_REGION) {
            return Result<warp_audio_mode_t>::failure(
                "audio_mode ENCODER_REGION is unsupported by coupled multimodal projector");
        }
        if (mode == WARP_AUDIO_MODE_VRAM && req.resolved_vision_mode == WARP_VISION_MODE_DISABLED) {
            return Result<warp_audio_mode_t>::failure(
                "audio_mode VRAM requires coupled multimodal projector to remain enabled");
        }
        if (mode == WARP_AUDIO_MODE_DISABLED ||
            req.resolved_vision_mode == WARP_VISION_MODE_DISABLED) {
            return Result<warp_audio_mode_t>::success(WARP_AUDIO_MODE_DISABLED);
        }
        return Result<warp_audio_mode_t>::success(WARP_AUDIO_MODE_VRAM);
    }
    if (mode == WARP_AUDIO_MODE_AUTO || mode == WARP_AUDIO_MODE_DISABLED) {
        return Result<warp_audio_mode_t>::success(WARP_AUDIO_MODE_DISABLED);
    }
    return Result<warp_audio_mode_t>::failure(
        "audio_mode VRAM/ENCODER_REGION is unsupported by model without audio tower");
}

struct ResolvedPlePlacement {
    warp_ple_placement_t placement = WARP_PLE_PLACEMENT_AUTO;
    uint64_t host_ple_bytes = 0ULL;
};

[[nodiscard]] uint64_t effective_ple_iouring_ram_bytes(const ModelFootprintSpec& spec) noexcept {
    if (spec.ple.table_bytes == 0ULL) {
        return 0ULL;
    }
    return (spec.ple.iouring_ram_bytes > 0ULL) ? spec.ple.iouring_ram_bytes
                                               : ple::compute_ple_iouring_host_ram_bytes();
}

[[nodiscard]] Result<ResolvedPlePlacement>
resolve_ple_placement(const ModelFootprintSpec& spec, const BudgetSnapshot& budget,
                      uint32_t req_ple_placement) noexcept {
    if (!is_valid_ple_placement_enum(req_ple_placement)) {
        return Result<ResolvedPlePlacement>::failure("invalid ple_placement enum value");
    }
    const auto requested = static_cast<warp_ple_placement_t>(req_ple_placement);
    if (spec.ple.table_bytes == 0ULL) {
        if (requested == WARP_PLE_PLACEMENT_AUTO) {
            return Result<ResolvedPlePlacement>::success(ResolvedPlePlacement{
                .placement = WARP_PLE_PLACEMENT_AUTO,
                .host_ple_bytes = 0ULL,
            });
        }
        return Result<ResolvedPlePlacement>::failure(
            "ple_placement NVME_IOURING/HOST_RAM is unsupported by model without PLE table");
    }

    const uint64_t iouring_ram = effective_ple_iouring_ram_bytes(spec);
    const uint64_t live_ram_headroom =
        (budget.host.ram_available_bytes > 0ULL)
            ? sat_sub_u64(
                  budget.host.ram_available_bytes,
                  sat_add_u64(budget.host.ram_used_by_models_bytes, spec.weights.host_ram_bytes))
            : std::numeric_limits<uint64_t>::max();
    ple::PlePlacement ple_resolved = ple::PlePlacement::NvmeIoUring;
    uint64_t host_ple_bytes = 0ULL;
    if (ple::resolve_ple_placement(static_cast<ple::PlePlacement>(requested), spec.ple.table_bytes,
                                   iouring_ram, budget.host.effective_host_total_bytes,
                                   live_ram_headroom, ple_resolved, host_ple_bytes) != WARP_OK) {
        return Result<ResolvedPlePlacement>::failure("invalid ple_placement enum value");
    }
    return Result<ResolvedPlePlacement>::success(ResolvedPlePlacement{
        .placement = static_cast<warp_ple_placement_t>(ple_resolved),
        .host_ple_bytes = host_ple_bytes,
    });
}

void classify_ram_parked_feasibility(bool ctx_exceeds_native, bool persistent_ok,
                                     uint64_t pinned_deficit, uint64_t ram_deficit,
                                     warp_feasibility_t& out) noexcept {
    if (ctx_exceeds_native) {
        out.feasible = 0U;
        out.infeasible_reason = static_cast<uint32_t>(WARP_INFEASIBLE_CONTEXT_EXCEEDS_NATIVE);
        return;
    }
    if (!persistent_ok) {
        out.infeasible_reason = static_cast<uint32_t>(WARP_INFEASIBLE_PERSISTENT_SCRATCH);
    } else if (out.vram_deficit_bytes > 0ULL) {
        out.infeasible_reason = static_cast<uint32_t>(WARP_INFEASIBLE_VRAM_BUDGET);
    } else if (pinned_deficit > 0ULL) {
        out.infeasible_reason = static_cast<uint32_t>(WARP_INFEASIBLE_HOST_PINNED_BUDGET);
    } else if (ram_deficit > 0ULL) {
        out.infeasible_reason = static_cast<uint32_t>(WARP_INFEASIBLE_HOST_RAM_BUDGET);
    } else {
        out.feasible = 1U;
        out.infeasible_reason = static_cast<uint32_t>(WARP_INFEASIBLE_NONE);
        return;
    }
    out.feasible = 0U;
    out.recommended_residency = static_cast<uint32_t>(WARP_RESIDENCY_UNLOADED);
}

// DFlash 2 tears down its dedicated VirtualArena to 0 B on park rather than parking to
// HostMlocked, whereas MTP drafter weights remain part of the parked weight block.
[[nodiscard]] warp_speculative_mode_t
park_spec_for_weights(const ModelFootprintSpec& spec,
                      warp_speculative_mode_t resolved_spec) noexcept {
    return (spec.weights.vram_drafter_slot_bytes > 0ULL) ? WARP_SPECULATIVE_DISABLED
                                                         : resolved_spec;
}

void evaluate_ram_parked_feasibility(const ModelFootprintSpec& spec, const BudgetSnapshot& budget,
                                     const FeasibilityRequest& req, const VramAvailability& avail,
                                     warp_feasibility_t& out) noexcept {
    const uint32_t eval_ctx = std::min(req.req_ctx, req.native_ctx);
    const uint64_t fixed_weights = spec.effective_vram_weights_bytes(
        req.flags, park_spec_for_weights(spec, req.resolved_spec));
    const uint64_t pinned_embed = spec.effective_pinned_embed_bytes(req.flags);
    const ModelKvGeometry kv_geom =
        build_model_kv_geometry(spec, req.max_chunk, req.resolved_codec, budget.vram_usable_bytes);
    const PersistentAndStagingSizes ps = compute_persistent_and_staging(
        spec, kv_geom, req.max_batch, eval_ctx, req.max_chunk, req.eval_mb);

    const bool explicit_partial_moe =
        spec.is_moe() && req.moe_vram_budget_bytes > 0ULL &&
        align_down_u64(req.moe_vram_budget_bytes, kVmmPageBytes) < spec.moe.vram_experts_bytes;
    const bool hybrid_moe =
        spec.is_moe() &&
        (explicit_partial_moe ||
         out.recommended_profile == static_cast<uint32_t>(WARP_PROFILE_HYBRID_ELASTIC));
    if (hybrid_moe) {
        out.recommended_profile = static_cast<uint32_t>(WARP_PROFILE_HYBRID_ELASTIC);
    }
    const uint64_t pinned_moe = hybrid_moe ? spec.moe.vram_experts_bytes : 0ULL;
    const uint64_t vram_vision =
        (req.resolved_vision_mode == WARP_VISION_MODE_VRAM) ? spec.vision.bytes : 0ULL;
    const uint64_t pinned_vision =
        (req.resolved_vision_mode == WARP_VISION_MODE_ENCODER_REGION) ? spec.vision.bytes : 0ULL;
    const uint64_t vram_audio =
        (req.resolved_audio_mode == WARP_AUDIO_MODE_VRAM) ? spec.audio.bytes : 0ULL;
    const uint64_t pinned_audio =
        (req.resolved_audio_mode == WARP_AUDIO_MODE_ENCODER_REGION) ? spec.audio.bytes : 0ULL;
    const uint64_t weights_to_park = sat_add_u64(
        {fixed_weights, hybrid_moe ? 0ULL : spec.moe.vram_experts_bytes, vram_vision, vram_audio});
    const uint64_t pinned_total = sat_add_u64(
        {pinned_embed, pinned_moe, pinned_vision, pinned_audio, ps.pinned_staging_bytes});

    // Unregistered HostMlocked parking incurs 0 B VRAM MMU and 0 B pinned/36 kernel RAM.
    // Match HostPinnedBudgetTracker::reserve_mlocked() all-or-nothing mlock soft degradation:
    // lock the full weight block only if rlimit_memlock_remaining_bytes >= weights_to_park;
    // otherwise degrade cleanly to unlocked host RAM (0 B mlocked, full weights_to_park in RAM).
    const bool can_mlock =
        (weights_to_park > 0ULL) && (weights_to_park <= budget.host.rlimit_memlock_remaining_bytes);
    out.vram_moe_budget_bytes = 0ULL;
    out.vram_vision_bytes = 0ULL;
    out.pinned_vision_bytes = pinned_vision;
    out.vram_audio_bytes = 0ULL;
    out.pinned_audio_bytes = pinned_audio;
    out.pinned_drafter_bytes = 0ULL;
    out.vram_drafter_slot_bytes = 0ULL;
    out.pinned_ram_bytes = pinned_total;
    out.vram_mmu_overhead_bytes = pinned_mmu_vram_overhead_bytes(pinned_total);
    out.pinned_driver_ram_overhead_bytes = pinned_driver_ram_overhead_bytes(pinned_total);
    out.host_mlocked_bytes = can_mlock ? weights_to_park : 0ULL;
    out.host_ple_bytes = req.resolved_host_ple_bytes;
    out.host_ram_bytes = sat_add_u64({
        spec.weights.host_ram_bytes,
        req.resolved_host_ple_bytes,
        can_mlock ? 0ULL : weights_to_park,
    });
    out.vram_total_required_bytes =
        sat_add_u64(budget.vram_reserved_runtime_overhead_bytes, out.vram_mmu_overhead_bytes);
    out.vram_deficit_bytes = sat_sub_u64(out.vram_total_required_bytes, avail.vram_avail_with_park);

    const uint64_t pers_cap = budget.persistent_scratch_capacity_bytes;
    const bool persistent_ok =
        (pers_cap == 0ULL) || (sat_add_u64(budget.persistent_scratch_used_bytes,
                                           ps.persistent_scratch_bytes) <= pers_cap);
    uint64_t pinned_deficit = 0ULL;
    if (budget.host.pinned_budget_bytes > 0ULL) {
        const uint64_t need_pinned = sat_add_u64({
            budget.host.pinned_used_bytes,
            out.pinned_ram_bytes,
            out.pinned_driver_ram_overhead_bytes,
        });
        pinned_deficit = sat_sub_u64(need_pinned, budget.host.pinned_budget_bytes);
    }
    uint64_t ram_deficit = 0ULL;
    if (budget.host.ram_available_bytes > 0ULL) {
        const uint64_t need_ram = sat_add_u64({
            budget.host.ram_used_by_models_bytes,
            out.pinned_ram_bytes,
            out.pinned_driver_ram_overhead_bytes,
            out.host_mlocked_bytes,
            out.host_ram_bytes,
        });
        ram_deficit = sat_sub_u64(need_ram, budget.host.ram_available_bytes);
    }
    out.ram_deficit_bytes = std::max(pinned_deficit, ram_deficit);
    out.max_achievable_context_tokens = req.native_ctx;
    out.recommended_context_tokens = eval_ctx;

    classify_ram_parked_feasibility(req.req_ctx > req.native_ctx, persistent_ok, pinned_deficit,
                                    ram_deficit, out);
}

void classify_active_feasibility(bool ctx_exceeds_native, const EvalContextCheck& req_eval,
                                 warp_feasibility_t& out) noexcept {
    if (ctx_exceeds_native) {
        out.feasible = 0U;
        out.infeasible_reason = static_cast<uint32_t>(WARP_INFEASIBLE_CONTEXT_EXCEEDS_NATIVE);
    } else if (!req_eval.persistent_ok) {
        out.feasible = 0U;
        out.infeasible_reason = static_cast<uint32_t>(WARP_INFEASIBLE_PERSISTENT_SCRATCH);
    } else if (!req_eval.vram_ok) {
        out.feasible = 0U;
        out.infeasible_reason = static_cast<uint32_t>(WARP_INFEASIBLE_VRAM_BUDGET);
    } else if (!req_eval.pinned_ok) {
        out.feasible = 0U;
        out.infeasible_reason = static_cast<uint32_t>(WARP_INFEASIBLE_HOST_PINNED_BUDGET);
    } else if (!req_eval.host_ram_ok) {
        out.feasible = 0U;
        out.infeasible_reason = static_cast<uint32_t>(WARP_INFEASIBLE_HOST_RAM_BUDGET);
    } else {
        out.feasible = 1U;
        out.infeasible_reason = static_cast<uint32_t>(WARP_INFEASIBLE_NONE);
    }
}

void apply_active_infeasible_recommendation(
    const ActiveEvalParams& params, const FeasibilityRequest& req, bool kv_valid,
    warp_feasibility_t& out, const ActiveEvalParams* alt_full_params = nullptr) noexcept {
    if (out.max_achievable_context_tokens > 0U) {
        out.recommended_context_tokens = std::min(req.req_ctx, out.max_achievable_context_tokens);
        out.recommended_max_batch = req.max_batch;
        out.recommended_residency = static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE);
        return;
    }

    // Check if lowering max_batch to 1 makes VRAM_ACTIVE feasible.
    if (req.max_batch > 1U && kv_valid) {
        auto solve_b1 = [&req](const ActiveEvalParams& base) noexcept {
            ActiveEvalParams b1 = base;
            b1.max_batch = 1U;
            b1.vram.weights =
                base.spec.effective_vram_weights_bytes(req.flags, req.resolved_spec, 1U);
            compute_gdn_vram_and_pinned(base.spec, 1U, req.resolved_spec, base.prefix_cache,
                                        b1.vram.gdn, b1.pinned.gdn_snap);
            return solve_max_ctx_analytical(b1, req.native_ctx);
        };
        const uint32_t b1_primary = solve_b1(params);
        const uint32_t b1_full = (alt_full_params != nullptr) ? solve_b1(*alt_full_params) : 0U;
        if (const uint32_t best_b1 = std::max(b1_primary, b1_full); best_b1 > 0U) {
            if (alt_full_params != nullptr) {
                out.recommended_profile =
                    static_cast<uint32_t>((b1_full >= b1_primary) ? WARP_PROFILE_FULL_RESIDENT
                                                                  : WARP_PROFILE_HYBRID_ELASTIC);
            }
            out.recommended_max_batch = 1U;
            out.recommended_context_tokens = std::min(req.req_ctx, best_b1);
            out.recommended_residency = static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE);
            return;
        }
    }

    // Recommend RAM_PARKED if weights fit in host RAM, otherwise UNLOADED.
    const uint64_t park_fixed_weights = params.spec.effective_vram_weights_bytes(
        req.flags, park_spec_for_weights(params.spec, req.resolved_spec));
    const uint64_t park_weights = sat_add_u64({
        park_fixed_weights,
        (params.pinned.moe > 0ULL) ? 0ULL : params.vram.moe,
        params.vram.vision,
        params.vram.audio,
    });
    const uint64_t park_pinned = sat_add_u64(
        {params.pinned.embed, params.pinned.moe, params.pinned.vision, params.pinned.audio});
    const uint64_t park_ram_need = sat_add_u64({
        params.budget.host.ram_used_by_models_bytes,
        park_weights,
        park_pinned,
        pinned_driver_ram_overhead_bytes(park_pinned),
        params.spec.weights.host_ram_bytes,
        params.host_ple_bytes,
    });
    const bool fits_parked = (params.budget.host.ram_available_bytes == 0ULL) ||
                             (park_ram_need <= params.budget.host.ram_available_bytes);
    out.recommended_context_tokens = 0U;
    out.recommended_residency =
        static_cast<uint32_t>(fits_parked ? WARP_RESIDENCY_RAM_PARKED : WARP_RESIDENCY_UNLOADED);
}

[[nodiscard]] uint64_t min_moe_vram_bytes(const ModelFootprintSpec& spec) noexcept {
    if (!spec.is_moe()) {
        return 0ULL;
    }
    const uint64_t raw = (spec.moe.blob_stride_bytes > 0ULL)
                             ? align_up_u64(spec.moe.blob_stride_bytes, kVmmPageBytes)
                             : kVmmPageBytes;
    return std::min(raw, spec.moe.vram_experts_bytes);
}

struct ActiveMoePlan {
    ActiveEvalParams full_params;
    ActiveEvalParams hybrid_min_params;
    uint64_t moe_min_bytes = 0ULL;
    bool auto_moe_mode = false;
    bool explicit_moe_below_min = false;
};

[[nodiscard]] uint64_t size_auto_hybrid_moe_vram(const ActiveEvalParams& base_params,
                                                 uint64_t moe_min_bytes, uint32_t eval_ctx,
                                                 uint64_t arena_budget_bytes) noexcept {
    // HYBRID_ELASTIC (Gate A winner = CudaPinned): host-pin full experts (charging pinned/36
    // driver RAM + pinned/512 VRAM MMU) and size VA_MoE to remaining headroom after fixed
    // weights, GDN, MMU, and >= 1 GiB KV.
    ActiveEvalParams probe_params = base_params;
    probe_params.vram.moe = 0ULL;
    probe_params.pinned.moe = base_params.spec.moe.vram_experts_bytes;
    const EvalContextCheck probe_eval = evaluate_active_at_ctx(probe_params, eval_ctx);
    const uint64_t kv_floor = base_params.spec.has_kv_cache() ? kGiB : 0ULL;
    const uint64_t kv_reserve = std::max(probe_eval.vram_kv_bytes, kv_floor);
    const uint64_t non_moe_vram = sat_add_u64({
        base_params.vram.weights,
        base_params.vram.vision,
        base_params.vram.audio,
        base_params.vram.gdn,
        base_params.extra_runtime_overhead_bytes,
        probe_eval.vram_mmu_bytes,
        kv_reserve,
    });
    const uint64_t raw_moe_headroom = sat_sub_u64(arena_budget_bytes, non_moe_vram);
    return align_down_u64(std::min(base_params.spec.moe.vram_experts_bytes,
                                   std::max(moe_min_bytes, raw_moe_headroom)),
                          kVmmPageBytes);
}

[[nodiscard]] ActiveMoePlan configure_active_moe_plan(const ModelFootprintSpec& spec,
                                                      const FeasibilityRequest& req,
                                                      uint32_t eval_ctx, ActiveEvalParams& params,
                                                      warp_feasibility_t& out) noexcept {
    ActiveMoePlan plan{.full_params = params, .hybrid_min_params = params};
    if (!spec.is_moe()) {
        return plan;
    }

    const uint64_t experts_bytes = spec.moe.vram_experts_bytes;
    plan.moe_min_bytes = min_moe_vram_bytes(spec);
    plan.full_params.vram.moe = experts_bytes;
    plan.full_params.pinned.moe = 0ULL;
    plan.hybrid_min_params.vram.moe = plan.moe_min_bytes;
    plan.hybrid_min_params.pinned.moe = experts_bytes;

    if (req.moe_vram_budget_bytes > 0ULL) {
        if (const uint64_t capped_moe =
                align_down_u64(std::min(req.moe_vram_budget_bytes, experts_bytes), kVmmPageBytes);
            capped_moe >= experts_bytes) {
            params.vram.moe = experts_bytes;
            params.pinned.moe = 0ULL;
            out.recommended_profile = static_cast<uint32_t>(WARP_PROFILE_FULL_RESIDENT);
        } else {
            plan.explicit_moe_below_min = (capped_moe < plan.moe_min_bytes);
            params.vram.moe = capped_moe;
            params.pinned.moe = experts_bytes;
            out.recommended_profile = static_cast<uint32_t>(WARP_PROFILE_HYBRID_ELASTIC);
        }
        return plan;
    }

    plan.auto_moe_mode = true;
    const uint64_t vram_avail_no_park =
        sat_add_u64(params.arena_avail_no_park, params.budget.vram_reserved_runtime_overhead_bytes);
    const EvalContextCheck full_eval = evaluate_active_at_ctx(plan.full_params, eval_ctx);
    if (full_eval.vram_total_required <= vram_avail_no_park) {
        params.vram.moe = experts_bytes;
        params.pinned.moe = 0ULL;
        out.recommended_profile = static_cast<uint32_t>(WARP_PROFILE_FULL_RESIDENT);
        return plan;
    }

    if (const EvalContextCheck hybrid_min_eval =
            evaluate_active_at_ctx(plan.hybrid_min_params, eval_ctx);
        hybrid_min_eval.vram_total_required <= vram_avail_no_park && hybrid_min_eval.pinned_ok &&
        hybrid_min_eval.host_ram_ok) {
        params.vram.moe = size_auto_hybrid_moe_vram(params, plan.moe_min_bytes, eval_ctx,
                                                    params.arena_avail_no_park);
        params.pinned.moe = experts_bytes;
        out.recommended_profile = static_cast<uint32_t>(WARP_PROFILE_HYBRID_ELASTIC);
        return plan;
    }

    if (full_eval.vram_ok) {
        params.vram.moe = experts_bytes;
        params.pinned.moe = 0ULL;
        out.recommended_profile = static_cast<uint32_t>(WARP_PROFILE_FULL_RESIDENT);
    } else {
        params.vram.moe = size_auto_hybrid_moe_vram(params, plan.moe_min_bytes, eval_ctx,
                                                    params.arena_avail_with_park);
        params.pinned.moe = experts_bytes;
        out.recommended_profile = static_cast<uint32_t>(WARP_PROFILE_HYBRID_ELASTIC);
    }
    return plan;
}

void evaluate_vram_active_feasibility(const ModelFootprintSpec& spec, const BudgetSnapshot& budget,
                                      const FeasibilityRequest& req, const VramAvailability& avail,
                                      warp_feasibility_t& out, KvPageCounts* out_pages) noexcept {
    const bool prefix_cache = (req.flags & WARP_MODEL_FLAG_DISABLE_PREFIX_CACHE) == 0U;
    const ModelKvGeometry kv_geom =
        build_model_kv_geometry(spec, req.max_chunk, req.resolved_codec, budget.vram_usable_bytes);

    uint64_t gdn_vram = 0ULL;
    uint64_t gdn_snap_pinned = 0ULL;
    compute_gdn_vram_and_pinned(spec, req.max_batch, req.resolved_spec, prefix_cache, gdn_vram,
                                gdn_snap_pinned);

    const uint64_t fixed_weights =
        spec.effective_vram_weights_bytes(req.flags, req.resolved_spec, req.max_batch);
    const uint64_t pinned_embed = spec.effective_pinned_embed_bytes(req.flags);
    const uint64_t pinned_drafter = spec.effective_pinned_drafter_bytes(req.resolved_spec);
    const uint64_t vram_drafter_slot = (req.resolved_spec == WARP_SPECULATIVE_ENABLED)
                                           ? spec.weights.vram_drafter_slot_bytes
                                           : 0ULL;
    const uint64_t extra_runtime_overhead =
        compute_drafter_graph_overflow_bytes(spec, budget, req.flags, req.resolved_spec);
    const uint64_t vram_vision =
        (req.resolved_vision_mode == WARP_VISION_MODE_VRAM) ? spec.vision.bytes : 0ULL;
    const uint64_t pinned_vision =
        (req.resolved_vision_mode == WARP_VISION_MODE_ENCODER_REGION) ? spec.vision.bytes : 0ULL;
    const uint64_t vram_audio =
        (req.resolved_audio_mode == WARP_AUDIO_MODE_VRAM) ? spec.audio.bytes : 0ULL;
    const uint64_t pinned_audio =
        (req.resolved_audio_mode == WARP_AUDIO_MODE_ENCODER_REGION) ? spec.audio.bytes : 0ULL;
    const uint32_t eval_ctx = std::min(req.req_ctx, req.native_ctx);

    ActiveEvalParams params{
        .spec = spec,
        .budget = budget,
        .kv_geom = kv_geom,
        .max_batch = req.max_batch,
        .max_chunk_tokens = req.max_chunk,
        .eval_lm_head_micro_batch = req.eval_mb,
        .prefix_cache = prefix_cache,
        .vram =
            ActiveVramBytes{
                .weights = fixed_weights,
                .moe = 0ULL,
                .vision = vram_vision,
                .audio = vram_audio,
                .gdn = gdn_vram,
            },
        .pinned =
            ActivePinnedBytes{
                .embed = pinned_embed,
                .gdn_snap = gdn_snap_pinned,
                .moe = 0ULL,
                .vision = pinned_vision,
                .audio = pinned_audio,
                .drafter = pinned_drafter,
            },
        .extra_runtime_overhead_bytes = extra_runtime_overhead,
        .host_ple_bytes = req.resolved_host_ple_bytes,
        .arena_avail_no_park = avail.arena_avail_no_park,
        .arena_avail_with_park = avail.arena_avail_with_park,
        .vram_available = avail.vram_avail_with_park,
    };

    const ActiveMoePlan moe_plan = configure_active_moe_plan(spec, req, eval_ctx, params, out);

    EvalContextCheck req_eval = evaluate_active_at_ctx(params, eval_ctx);
    if (moe_plan.explicit_moe_below_min) {
        req_eval.vram_ok = false;
        req_eval.fits = false;
        req_eval.vram_deficit =
            std::max(req_eval.vram_deficit, sat_sub_u64(moe_plan.moe_min_bytes, params.vram.moe));
    }

    if (!kv_geom.valid || moe_plan.explicit_moe_below_min) {
        out.max_achievable_context_tokens = 0U;
    } else if (moe_plan.auto_moe_mode) {
        const uint32_t full_ctx = solve_max_ctx_analytical(moe_plan.full_params, req.native_ctx);
        const uint32_t hybrid_ctx =
            solve_max_ctx_analytical(moe_plan.hybrid_min_params, req.native_ctx);
        out.max_achievable_context_tokens = std::max(full_ctx, hybrid_ctx);
        if (params.pinned.moe > 0ULL && (!req_eval.pinned_ok || !req_eval.host_ram_ok) &&
            full_ctx > hybrid_ctx) {
            params.vram.moe = moe_plan.full_params.vram.moe;
            params.pinned.moe = moe_plan.full_params.pinned.moe;
            req_eval = evaluate_active_at_ctx(params, eval_ctx);
            out.recommended_profile = static_cast<uint32_t>(WARP_PROFILE_FULL_RESIDENT);
        }
    } else {
        out.max_achievable_context_tokens = solve_max_ctx_analytical(params, req.native_ctx);
    }

    out.vram_weights_bytes = params.vram.weights;
    out.vram_moe_budget_bytes = params.vram.moe;
    out.vram_vision_bytes = params.vram.vision;
    out.pinned_vision_bytes = params.pinned.vision;
    out.vram_audio_bytes = params.vram.audio;
    out.pinned_audio_bytes = params.pinned.audio;
    out.vram_kv_budget_bytes = req_eval.vram_kv_bytes;
    out.vram_gdn_bytes = gdn_vram;
    out.vram_runtime_overhead_bytes = sat_add_u64(budget.vram_reserved_runtime_overhead_bytes,
                                                  params.extra_runtime_overhead_bytes);
    out.vram_mmu_overhead_bytes = req_eval.vram_mmu_bytes;
    out.vram_total_required_bytes = req_eval.vram_total_required;
    out.vram_deficit_bytes = req_eval.vram_deficit;
    out.pinned_ram_bytes = req_eval.pinned_total_bytes;
    out.pinned_driver_ram_overhead_bytes = req_eval.driver_ram_bytes;
    out.host_ple_bytes = req.resolved_host_ple_bytes;
    out.host_ram_bytes = sat_add_u64(spec.weights.host_ram_bytes, req.resolved_host_ple_bytes);
    out.ram_deficit_bytes = std::max(req_eval.pinned_deficit, req_eval.ram_deficit);
    out.pinned_drafter_bytes = pinned_drafter;
    out.vram_drafter_slot_bytes = vram_drafter_slot;
    if (out_pages != nullptr) {
        out_pages->swa = req_eval.swa_pages;
        out_pages->global = req_eval.global_pages;
    }

    classify_active_feasibility(req.req_ctx > req.native_ctx, req_eval, out);

    if (req_eval.vram_total_required > avail.vram_avail_no_park &&
        budget.vram_reclaimable_by_parking_bytes > 0ULL) {
        out.models_to_park_count = 1U;
    }
    if (out.feasible != 0U) {
        out.recommended_context_tokens = req.req_ctx;
        out.recommended_max_batch = req.max_batch;
        out.recommended_residency = static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE);
        return;
    }
    if (moe_plan.auto_moe_mode) {
        apply_active_infeasible_recommendation(moe_plan.hybrid_min_params, req, kv_geom.valid, out,
                                               &moe_plan.full_params);
    } else {
        apply_active_infeasible_recommendation(params, req, kv_geom.valid, out);
    }
}

[[nodiscard]] warp_feasibility_t evaluate_feasibility_for_codec(const ModelFootprintSpec& spec,
                                                                const BudgetSnapshot& budget,
                                                                const FeasibilityRequest& req,
                                                                KvPageCounts* out_pages) noexcept {
    const VramAvailability avail = compute_vram_availability(budget);
    warp_feasibility_t out{};
    out.recommended_kv_codec = static_cast<uint32_t>(req.resolved_codec);
    out.recommended_vision_mode = static_cast<uint32_t>(req.resolved_vision_mode);
    out.recommended_audio_mode = static_cast<uint32_t>(req.resolved_audio_mode);
    out.recommended_ple_placement = static_cast<uint32_t>(req.resolved_ple_placement);
    out.reserved_ple = 0U;
    out.recommended_profile = static_cast<uint32_t>(
        MemoryGovernorCore::resolve_profile(spec, budget, req.flags, req.resolved_spec));
    out.recommended_max_batch = req.max_batch;
    out.recommended_residency = static_cast<uint32_t>(req.target_residency);
    out.vram_runtime_overhead_bytes = budget.vram_reserved_runtime_overhead_bytes;
    out.vram_available_bytes = avail.vram_avail_with_park;
    out.vram_gdn_slot_bytes = compute_gdn_slot_vram_bytes(spec);

    if (req.target_residency == WARP_RESIDENCY_UNLOADED) {
        out.feasible = 1U;
        out.infeasible_reason = static_cast<uint32_t>(WARP_INFEASIBLE_NONE);
        out.max_achievable_context_tokens = req.native_ctx;
        out.recommended_context_tokens = std::min(req.req_ctx, req.native_ctx);
        if (out_pages != nullptr) {
            *out_pages = {};
        }
        return out;
    }

    if (req.target_residency == WARP_RESIDENCY_RAM_PARKED) {
        evaluate_ram_parked_feasibility(spec, budget, req, avail, out);
        if (out_pages != nullptr) {
            *out_pages = {};
        }
        return out;
    }

    evaluate_vram_active_feasibility(spec, budget, req, avail, out, out_pages);
    return out;
}

[[nodiscard]] warp_audio_mode_t
recommended_audio_mode_on_failure(const ModelFootprintSpec& spec,
                                  warp_vision_mode_t resolved_vision_mode) noexcept {
    if (spec.audio.bytes > 0ULL) {
        return WARP_AUDIO_MODE_ENCODER_REGION;
    }
    if (spec.vision.has_audio && resolved_vision_mode != WARP_VISION_MODE_DISABLED) {
        return WARP_AUDIO_MODE_VRAM;
    }
    return WARP_AUDIO_MODE_DISABLED;
}

[[nodiscard]] std::optional<warp_feasibility_t>
resolve_feasibility_request_modes(const ModelFootprintSpec& spec, const BudgetSnapshot& budget,
                                  uint32_t codec_mask, FeasibilityRequest& req) noexcept {
    const Result<warp_kv_codec_t> codec_res =
        MemoryGovernorCore::validate_kv_codec(spec, req.req_codec);
    if (!codec_res.ok()) {
        return make_policy_infeasible(spec, budget, req,
                                      {
                                          .reason = WARP_INFEASIBLE_UNSUPPORTED_KV_CODEC,
                                          .recommended_codec = default_codec_for_mask(codec_mask),
                                      });
    }

    const Result<warp_speculative_mode_t> spec_res =
        MemoryGovernorCore::validate_speculative(spec, req.req_spec);
    if (!spec_res.ok()) {
        return make_policy_infeasible(spec, budget, req,
                                      {
                                          .reason = WARP_INFEASIBLE_UNSUPPORTED_SPECULATIVE,
                                          .recommended_codec = *codec_res.value,
                                      });
    }

    req.resolved_codec = *codec_res.value;
    req.resolved_spec = *spec_res.value;

    const Result<warp_vision_mode_t> vis_res = resolve_vision_mode(spec, budget, req);
    if (!vis_res.ok()) {
        const warp_vision_mode_t rec_mode =
            (spec.vision.bytes > 0ULL && spec.vision.always_resident) ? WARP_VISION_MODE_VRAM
                                                                      : WARP_VISION_MODE_DISABLED;
        return make_policy_infeasible(spec, budget, req,
                                      {
                                          .reason = WARP_INFEASIBLE_UNSUPPORTED_VISION_MODE,
                                          .recommended_codec = req.resolved_codec,
                                          .recommended_vision_mode = rec_mode,
                                      });
    }
    req.resolved_vision_mode = *vis_res.value;

    const Result<warp_audio_mode_t> aud_res = resolve_audio_mode(spec, budget, req);
    if (!aud_res.ok()) {
        const warp_audio_mode_t rec_audio =
            recommended_audio_mode_on_failure(spec, req.resolved_vision_mode);
        return make_policy_infeasible(spec, budget, req,
                                      {
                                          .reason = WARP_INFEASIBLE_UNSUPPORTED_AUDIO_MODE,
                                          .recommended_codec = req.resolved_codec,
                                          .recommended_vision_mode = req.resolved_vision_mode,
                                          .recommended_audio_mode = rec_audio,
                                      });
    }
    req.resolved_audio_mode = *aud_res.value;

    const Result<ResolvedPlePlacement> ple_res =
        resolve_ple_placement(spec, budget, req.req_ple_placement);
    if (!ple_res.ok()) {
        return make_policy_infeasible(spec, budget, req,
                                      {
                                          .reason = WARP_INFEASIBLE_UNSUPPORTED_PLE_PLACEMENT,
                                          .recommended_codec = req.resolved_codec,
                                          .recommended_vision_mode = req.resolved_vision_mode,
                                          .recommended_audio_mode = req.resolved_audio_mode,
                                          .recommended_ple_placement = WARP_PLE_PLACEMENT_AUTO,
                                      });
    }
    req.resolved_ple_placement = ple_res.value->placement;
    req.resolved_host_ple_bytes = ple_res.value->host_ple_bytes;
    return std::nullopt;
}

[[nodiscard]] bool is_better_auto_ple_result(const warp_feasibility_t& current,
                                             const warp_feasibility_t& candidate) noexcept {
    return candidate.feasible != 0U ||
           candidate.max_achievable_context_tokens > current.max_achievable_context_tokens ||
           (current.infeasible_reason == static_cast<uint32_t>(WARP_INFEASIBLE_HOST_RAM_BUDGET) &&
            candidate.infeasible_reason != static_cast<uint32_t>(WARP_INFEASIBLE_HOST_RAM_BUDGET));
}

[[nodiscard]] warp_feasibility_t
evaluate_feasibility_with_auto_ple(const ModelFootprintSpec& spec, const BudgetSnapshot& budget,
                                   const FeasibilityRequest& base_req, uint64_t iouring_ram,
                                   KvPageCounts* pages_out) noexcept {
    KvPageCounts p0{};
    warp_feasibility_t res = evaluate_feasibility_for_codec(spec, budget, base_req, &p0);
    if (base_req.req_ple_placement == static_cast<uint32_t>(WARP_PLE_PLACEMENT_AUTO) &&
        base_req.resolved_ple_placement == WARP_PLE_PLACEMENT_HOST_RAM && res.feasible == 0U &&
        res.ram_deficit_bytes > 0ULL) {
        FeasibilityRequest io_req = base_req;
        io_req.resolved_ple_placement = WARP_PLE_PLACEMENT_NVME_IOURING;
        io_req.resolved_host_ple_bytes = iouring_ram;
        KvPageCounts p1{};
        if (const warp_feasibility_t io_res =
                evaluate_feasibility_for_codec(spec, budget, io_req, &p1);
            is_better_auto_ple_result(res, io_res)) {
            res = io_res;
            p0 = p1;
        }
    }
    if (pages_out != nullptr) {
        *pages_out = p0;
    }
    return res;
}

[[nodiscard]] Result<ModelFootprintSpec> inspect_warp_file(const std::filesystem::path& path) {
    auto opened = WarpFile::open(path);
    if (!opened.ok()) {
        return Result<ModelFootprintSpec>::failure(std::move(opened.error));
    }
    const WarpFile& wf = *opened.value;
    auto meta_res = wf.read_section_text("meta");
    if (!meta_res.ok()) {
        return Result<ModelFootprintSpec>::failure(std::move(meta_res.error));
    }
    const SectionEntry* dense_sec = wf.find_section("dense");
    const SectionEntry* emb_sec = wf.find_section("embeddings");
    const SectionEntry* lm_sec = wf.find_section("lm_head");
    const SectionEntry* ro_sec = wf.find_section("readout");
    const SectionEntry* exp_sec = wf.find_section(kSectionExperts);
    const SectionEntry* drafter_mtp_sec = wf.find_section(kSectionDrafterMtp);
    const SectionEntry* drafter_dflash2_sec = wf.find_section(kSectionDrafterDflash2);
    const SectionEntry* drafter_vocab_sec = wf.find_section(kSectionDrafterVocab);
    const SectionEntry* vision_sec = wf.find_section(kSectionVision);
    const SectionEntry* audio_sec = wf.find_section(kSectionAudio);
    const SectionEntry* unified_sec = wf.find_section(kSectionGemma4Unified);
    const SectionEntry* ple_sec = wf.find_section("ple");
    auto spec_res = parse_warp_meta_impl(
        wf.header().arch_id, *meta_res.value,
        MetaFootprintBytes{
            .dense = (dense_sec != nullptr) ? dense_sec->size : 0ULL,
            .embed = (emb_sec != nullptr) ? emb_sec->size : 0ULL,
            .lm_head = (lm_sec != nullptr) ? lm_sec->size : 0ULL,
            .readout = (ro_sec != nullptr) ? ro_sec->size : 0ULL,
            .experts = (exp_sec != nullptr) ? exp_sec->size : 0ULL,
            .drafter_mtp = (drafter_mtp_sec != nullptr) ? drafter_mtp_sec->size : 0ULL,
            .drafter_dflash2 = (drafter_dflash2_sec != nullptr) ? drafter_dflash2_sec->size : 0ULL,
            .drafter_vocab = (drafter_vocab_sec != nullptr) ? drafter_vocab_sec->size : 0ULL,
            .vision = (vision_sec != nullptr) ? vision_sec->size : 0ULL,
            .audio = (audio_sec != nullptr) ? audio_sec->size : 0ULL,
            .unified_media = (unified_sec != nullptr) ? unified_sec->size : 0ULL,
            .ple = (ple_sec != nullptr) ? ple_sec->size : 0ULL,
        });
    if (!spec_res.ok()) {
        return spec_res;
    }
    if (wf.find_section(kSectionExpertsLayout) != nullptr) {
        auto layout_text = wf.read_section_text(kSectionExpertsLayout);
        if (!layout_text.ok()) {
            return Result<ModelFootprintSpec>::failure(std::move(layout_text.error));
        }
        auto layout_res = parse_moe_layout_json(*layout_text.value);
        if (!layout_res.ok()) {
            return Result<ModelFootprintSpec>::failure(std::move(layout_res.error));
        }
        spec_res.value->moe.layers = layout_res.value->num_layers;
        spec_res.value->moe.num_experts = layout_res.value->num_experts;
        spec_res.value->moe.blob_stride_bytes = layout_res.value->blob_stride_bytes;
        if (spec_res.value->moe.vram_experts_bytes == 0ULL &&
            layout_res.value->total_experts_bytes > 0ULL) {
            spec_res.value->moe.vram_experts_bytes =
                round_up_u64(layout_res.value->total_experts_bytes, kVmmPageBytes);
        }
    }
    return spec_res;
}

[[nodiscard]] uint32_t detect_safetensors_arch_id(const nlohmann::json& hf_cfg) {
    if (const auto mt = hf_cfg.find("model_type"); mt != hf_cfg.end() && mt->is_string()) {
        if (const uint32_t id = arch_id_from_string(mt->get<std::string_view>()); id != 0U) {
            return id;
        }
    }
    if (const auto tc = hf_cfg.find("text_config"); tc != hf_cfg.end() && tc->is_object()) {
        if (const auto mt = tc->find("model_type"); mt != tc->end() && mt->is_string()) {
            return arch_id_from_string(mt->get<std::string_view>());
        }
    }
    return 0U;
}

[[nodiscard]] Result<uint64_t> detect_safetensors_readout_bytes(const std::filesystem::path& dir,
                                                                ModelFootprintSpec& spec) {
    const std::filesystem::path readout_path = dir / "readout.safetensors";
    if (!is_existing_regular_file(readout_path) ||
        !is_existing_regular_file(dir / "decision_config.json")) {
        spec.pipeline_kind = WARP_PIPELINE_A;
        spec.default_priority = WARP_MODEL_PRIORITY_P1;
        return Result<uint64_t>::success(0ULL);
    }
    spec.stateless_readout = true;
    spec.pipeline_kind = WARP_PIPELINE_A;
    spec.default_priority = WARP_MODEL_PRIORITY_P0_SYSTEM1;
    auto ro_file = SafetensorsFile::open(readout_path);
    if (!ro_file.ok()) {
        return Result<uint64_t>::failure(std::move(ro_file.error));
    }
    const TensorInfo* ro_info = ro_file.value->find("weight");
    if (ro_info == nullptr) {
        ro_info = ro_file.value->find("readout.weight");
    }
    return Result<uint64_t>::success((ro_info != nullptr) ? ro_info->nbytes : 0ULL);
}

struct SafetensorsSum {
    uint64_t vram_running = 0ULL;
    uint64_t embed_bytes = 0ULL;
    uint64_t vision_bytes = 0ULL;
    uint64_t audio_bytes = 0ULL;
};

[[nodiscard]] bool add_aligned_plane_bytes(uint64_t& total, uint64_t nbytes) noexcept {
    total = round_up_u64(total, kWarpPlaneAlign);
    return checked_add_u64(total, nbytes, total);
}

[[nodiscard]] bool accumulate_safetensors_tensor(std::string_view name, uint64_t nbytes,
                                                 bool is_qwen4, SafetensorsSum& out) noexcept {
    if (is_qwen_visual_tensor(name)) {
        return !is_qwen4 || add_aligned_plane_bytes(out.vision_bytes, nbytes);
    }
    if (is_embed_tokens_tensor(name)) {
        out.embed_bytes += nbytes;
        return true;
    }
    if (is_vision_tower_tensor(name)) {
        return add_aligned_plane_bytes(out.vision_bytes, nbytes);
    }
    if (is_audio_tower_tensor(name)) {
        return add_aligned_plane_bytes(out.audio_bytes, nbytes);
    }
    return add_aligned_plane_bytes(out.vram_running, nbytes);
}

[[nodiscard]] bool sum_safetensors_weights(const SafetensorsCheckpoint& ckpt, uint32_t arch_id,
                                           bool stateless_readout, SafetensorsSum& out) noexcept {
    out = {};
    const bool is_qwen4 = (arch_id == static_cast<uint32_t>(warp::WarpArchId::QWEN4EXP));
    for (const std::string& name : ckpt.tensor_names()) {
        if (is_mtp_tensor(name) || (stateless_readout && is_lm_head_tensor(name))) {
            continue;
        }
        const TensorInfo* info = ckpt.find(name);
        if (info == nullptr) {
            continue;
        }
        if (!accumulate_safetensors_tensor(name, info->nbytes, is_qwen4, out)) {
            return false;
        }
    }
    return true;
}

void detect_pooling_embedding_dim(const std::filesystem::path& path, uint32_t& embedding_dim) {
    if (embedding_dim != 0U) {
        return;
    }
    const std::filesystem::path pooling_cfg_path = path / "1_Pooling" / "config.json";
    if (!is_existing_regular_file(pooling_cfg_path)) {
        return;
    }
    const auto pool_text = read_small_regular_file(pooling_cfg_path);
    if (!pool_text.has_value()) {
        return;
    }
    if (const nlohmann::json pool_cfg = nlohmann::json::parse(*pool_text, nullptr, false);
        !pool_cfg.is_discarded() && pool_cfg.is_object()) {
        (void)read_json_u32(pool_cfg, "embedding_dimension", embedding_dim);
    }
}

void populate_safetensors_footprint_bytes(const SafetensorsSum& sum, bool tie_word_embeddings,
                                          ModelFootprintSpec& spec) noexcept {
    if (spec.pipeline_kind == WARP_PIPELINE_B) {
        spec.default_max_batch = kDefaultPipeBMaxBatch;
    } else if (spec.stateless_readout) {
        spec.default_max_batch = 1U;
    } else {
        spec.default_max_batch = 4U;
    }

    const uint64_t dense_vram =
        (sum.vram_running > 0ULL) ? round_up_u64(sum.vram_running, kVmmPageBytes) : 0ULL;
    const uint64_t embed_vram =
        (sum.embed_bytes > 0ULL) ? round_up_u64(sum.embed_bytes, kVmmPageBytes) : 0ULL;
    if (spec.pipeline_kind == WARP_PIPELINE_B) {
        spec.weights.vram_bytes = dense_vram + embed_vram;
        spec.weights.vram_tied_bf16_bytes = spec.weights.vram_bytes;
        spec.weights.pinned_embed_bytes = 0ULL;
    } else {
        spec.weights.vram_bytes = dense_vram;
        spec.weights.pinned_embed_bytes =
            (sum.embed_bytes > 0ULL) ? align_up_u64(sum.embed_bytes, kPageAlign4K) : 0ULL;
        if (!spec.stateless_readout && tie_word_embeddings && sum.embed_bytes > 0ULL) {
            spec.weights.vram_tied_bf16_bytes = dense_vram + embed_vram;
        }
    }
    if (sum.vision_bytes > 0ULL) {
        spec.vision.bytes = round_up_u64(sum.vision_bytes, kVmmPageBytes);
        spec.vision.encoder_borrow_pages =
            (spec.arch_id == static_cast<uint32_t>(warp::WarpArchId::QWEN4EXP))
                ? kDefaultQwenVisionEncoderBorrowPages
                : kDefaultVisionEncoderBorrowPages;
    }
    if (sum.audio_bytes > 0ULL) {
        spec.audio.bytes = round_up_u64(sum.audio_bytes, kVmmPageBytes);
        spec.audio.encoder_borrow_pages = kDefaultAudioEncoderBorrowPages;
    }
}

[[nodiscard]] Result<ModelFootprintSpec>
inspect_safetensors_dir(const std::filesystem::path& path) {
    const auto cfg_text = read_small_regular_file(path / "config.json");
    if (!cfg_text.has_value()) {
        return Result<ModelFootprintSpec>::failure("failed to read config.json in " +
                                                   path.string());
    }
    const nlohmann::json hf_cfg = nlohmann::json::parse(*cfg_text, nullptr, false);
    if (hf_cfg.is_discarded() || !hf_cfg.is_object()) {
        return Result<ModelFootprintSpec>::failure("invalid config.json in " + path.string());
    }

    auto ckpt_res = SafetensorsCheckpoint::open(path);
    if (!ckpt_res.ok()) {
        return Result<ModelFootprintSpec>::failure(std::move(ckpt_res.error));
    }

    ModelFootprintSpec spec{};
    spec.arch_id = detect_safetensors_arch_id(hf_cfg);

    bool tie_word_embeddings = false;
    parse_text_config_geometry(hf_cfg, spec, tie_word_embeddings);
    detect_pooling_embedding_dim(path, spec.embedding_dim);
    spec.kv_codec_mask = effective_kv_codec_mask(spec);
    spec.supported_speculative_mask = WARP_SPEC_MASK_NONE;

    auto readout_res = detect_safetensors_readout_bytes(path, spec);
    if (!readout_res.ok()) {
        return Result<ModelFootprintSpec>::failure(std::move(readout_res.error));
    }
    if (!spec.stateless_readout && spec.embedding_dim > 0U) {
        spec.pipeline_kind = WARP_PIPELINE_B;
        spec.default_priority = WARP_MODEL_PRIORITY_P0_ULTRA;
    }

    SafetensorsSum sum{};
    if (!sum_safetensors_weights(*ckpt_res.value, spec.arch_id, spec.stateless_readout, sum)) {
        return Result<ModelFootprintSpec>::failure("overflow summing Safetensors VRAM bytes");
    }
    if (*readout_res.value > 0ULL) {
        sum.vram_running = round_up_u64(sum.vram_running, kWarpPlaneAlign);
        if (!checked_add_u64(sum.vram_running, *readout_res.value, sum.vram_running)) {
            return Result<ModelFootprintSpec>::failure("overflow adding readout bytes");
        }
    }

    populate_safetensors_footprint_bytes(sum, tie_word_embeddings, spec);
    return Result<ModelFootprintSpec>::success(spec);
}

} // namespace

bool compute_codec_block_tokens(const CodecBlockQuery& query, uint32_t& out_block_tokens,
                                uint32_t& out_ids_per_logical) noexcept {
    if (query.kv_heads == 0U || query.head_dim == 0U) {
        return false;
    }
    if (query.codec == WARP_KV_CODEC_BF16 || query.codec == WARP_KV_CODEC_AUTO) {
        const attn::AttnLayerConfig cfg{
            .n_head = static_cast<int>(query.kv_heads),
            .n_kv = static_cast<int>(query.kv_heads),
            .head_dim = static_cast<int>(query.head_dim),
            .window_size = 0,
            .attn_scale = 1.0F,
            .k_eq_v = query.k_eq_v,
            .kv_layout =
                query.k_eq_v ? attn::KvStorageLayout::VOnly : attn::KvStorageLayout::UnifiedKV,
            .sub_block_bytes = kKvSubBlock64KiB,
            .ring_capacity_tokens = 0,
            .max_chunk_tokens = 1,
        };
        attn::KvBlockGeometry geom{};
        if (attn::compute_kv_block_geometry(cfg, geom) != WARP_OK || geom.block_tokens <= 0) {
            return false;
        }
        out_block_tokens = static_cast<uint32_t>(geom.block_tokens);
        out_ids_per_logical = static_cast<uint32_t>(geom.block_ids_per_logical_block);
        return true;
    }

    if (query.k_eq_v) {
        return false;
    }
    qsa::QsaKvCodec qsa_codec = qsa::QsaKvCodec::Int8;
    if (!qsa::qsa_kv_codec_from_c(query.codec, qsa_codec)) {
        return false;
    }
    qsa::QsaConfig qsa_cfg{};
    qsa_cfg.num_q_heads = query.kv_heads;
    qsa_cfg.num_kv_heads = query.kv_heads;
    qsa_cfg.head_dim = query.head_dim;
    qsa_cfg.indexer_head_dim =
        (query.qsa_indexer_head_dim > 0U) ? query.qsa_indexer_head_dim : qsa_cfg.indexer_head_dim;
    qsa_cfg.indexer_compress_ratio = (query.qsa_indexer_compress_ratio > 0U)
                                         ? query.qsa_indexer_compress_ratio
                                         : qsa::kQsaDefaultCompressRatio;
    qsa_cfg.indexer_budget = qsa_cfg.indexer_compress_ratio * qsa::kQsaDefaultTopKGroups;
    if (const uint32_t min_dim = std::min(qsa_cfg.head_dim, qsa_cfg.indexer_head_dim);
        min_dim < qsa_cfg.rotary_dim) {
        qsa_cfg.rotary_dim = min_dim;
        qsa_cfg.mrope_section[0] = min_dim / 2U;
        qsa_cfg.mrope_section[1] = 0U;
        qsa_cfg.mrope_section[2] = 0U;
        qsa_cfg.mrope_interleaved = false;
    }
    qsa_cfg.kv_codec = qsa_codec;
    qsa_cfg.sub_block_bytes = kKvSubBlock64KiB;

    qsa::QsaKvBlockGeometry qsa_geom{};
    if (qsa::compute_qsa_kv_block_geometry(qsa_cfg, qsa_geom) != WARP_OK ||
        qsa_geom.tokens_per_kv_block == 0U) {
        return false;
    }
    out_block_tokens = qsa_geom.tokens_per_kv_block;
    out_ids_per_logical = qsa_geom.block_ids_per_logical_block;
    return true;
}

// ---- ModelFootprintSpec ----

ModelFootprintSpec ModelFootprintSpec::from_c(const warp_feasibility_model_spec_t& spec) noexcept {
    ModelFootprintSpec out{};
    out.arch_id = spec.arch_id;
    out.pipeline_kind = static_cast<warp_pipeline_t>(spec.pipeline_kind);
    out.kv_codec_mask = spec.kv_codec_mask;
    out.supported_speculative_mask = spec.supported_speculative_mask;
    out.default_priority = static_cast<warp_model_priority_t>(spec.default_priority);
    out.native_context_tokens = spec.native_context_tokens;
    out.vocab_size = spec.vocab_size;
    out.hidden_size = spec.hidden_size;
    out.kv.swa_layers = spec.swa_layers;
    out.kv.global_layers = spec.global_layers;
    out.kv.swa_kv_heads = spec.swa_kv_heads;
    out.kv.swa_head_dim = spec.swa_head_dim;
    out.kv.swa_window_size = spec.swa_window_size;
    out.kv.swa_rotary_pairs = spec.swa_rotary_pairs;
    out.kv.global_kv_heads = spec.global_kv_heads;
    out.kv.global_head_dim = spec.global_head_dim;
    out.kv.global_k_eq_v = (spec.global_k_eq_v != 0U);
    out.kv.global_rotary_pairs = spec.global_rotary_pairs;
    out.gdn.layers = spec.gdn_layers;
    out.gdn.v_heads = spec.gdn_v_heads;
    out.gdn.k_heads = spec.gdn_k_heads;
    out.gdn.head_dim = spec.gdn_head_dim;
    out.gdn.conv_kernel = spec.gdn_conv_kernel;
    out.stateless_readout = (spec.stateless_readout != 0U);
    out.uses_quantized_scales = (spec.stateless_readout & kStatelessQuantizedScalesBit) != 0U;
    out.default_max_batch = spec.default_max_batch;
    out.weights.vram_bytes = spec.vram_weights_bytes;
    out.weights.vram_tied_bf16_bytes = spec.vram_weights_tied_bf16_bytes;
    out.weights.pinned_embed_bytes = spec.pinned_embed_bytes;
    out.weights.host_ram_bytes = spec.host_ram_bytes;
    out.moe.vram_experts_bytes = spec.vram_experts_bytes;
    out.moe.layers = spec.moe_layers;
    out.moe.num_experts = spec.moe_num_experts;
    out.moe.blob_stride_bytes = spec.moe_blob_stride_bytes;
    out.weights.vram_drafter_bytes = spec.vram_drafter_bytes;
    out.vision.bytes = spec.vision_bytes;
    out.vision.encoder_borrow_pages = spec.vision_encoder_borrow_pages;
    out.vision.always_resident = (spec.media_flags & WARP_MEDIA_SPEC_ALWAYS_RESIDENT) != 0U;
    out.vision.has_audio = (spec.media_flags & WARP_MEDIA_SPEC_HAS_AUDIO) != 0U;
    out.audio.bytes = spec.audio_bytes;
    out.audio.encoder_borrow_pages = spec.audio_encoder_borrow_pages;
    out.embedding_dim = spec.embedding_dim;
    out.ple.table_bytes = spec.ple_bytes;
    out.ple.iouring_ram_bytes = spec.ple_iouring_ram_bytes;
    out.kv.qsa_indexer_head_dim = spec.qsa_indexer_head_dim;
    out.kv.qsa_indexer_compress_ratio = spec.qsa_indexer_compress_ratio;
    out.weights.pinned_drafter_bytes = spec.pinned_drafter_bytes;
    out.weights.vram_drafter_slot_bytes = spec.vram_drafter_slot_bytes;
    return out;
}

warp_feasibility_model_spec_t ModelFootprintSpec::to_c() const noexcept {
    warp_feasibility_model_spec_t out{};
    out.struct_size = static_cast<uint32_t>(sizeof(warp_feasibility_model_spec_t));
    out.arch_id = arch_id;
    out.pipeline_kind = static_cast<uint32_t>(pipeline_kind);
    out.kv_codec_mask = kv_codec_mask;
    out.supported_speculative_mask = supported_speculative_mask;
    out.default_priority = static_cast<uint32_t>(default_priority);
    out.native_context_tokens = native_context_tokens;
    out.vocab_size = vocab_size;
    out.hidden_size = hidden_size;
    out.swa_layers = kv.swa_layers;
    out.global_layers = kv.global_layers;
    out.swa_kv_heads = kv.swa_kv_heads;
    out.swa_head_dim = kv.swa_head_dim;
    out.swa_window_size = kv.swa_window_size;
    out.swa_rotary_pairs = kv.swa_rotary_pairs;
    out.global_kv_heads = kv.global_kv_heads;
    out.global_head_dim = kv.global_head_dim;
    out.global_k_eq_v = kv.global_k_eq_v ? 1U : 0U;
    out.global_rotary_pairs = kv.global_rotary_pairs;
    out.gdn_layers = gdn.layers;
    out.gdn_v_heads = gdn.v_heads;
    out.gdn_k_heads = gdn.k_heads;
    out.gdn_head_dim = gdn.head_dim;
    out.gdn_conv_kernel = gdn.conv_kernel;
    out.stateless_readout =
        (stateless_readout ? kStatelessReadoutBit : 0U) |
        ((stateless_readout && uses_quantized_scales) ? kStatelessQuantizedScalesBit : 0U);
    out.default_max_batch = default_max_batch;
    out.vram_weights_bytes = weights.vram_bytes;
    out.vram_weights_tied_bf16_bytes = weights.vram_tied_bf16_bytes;
    out.pinned_embed_bytes = weights.pinned_embed_bytes;
    out.host_ram_bytes = weights.host_ram_bytes;
    out.vram_experts_bytes = moe.vram_experts_bytes;
    out.moe_layers = moe.layers;
    out.moe_num_experts = moe.num_experts;
    out.moe_blob_stride_bytes = moe.blob_stride_bytes;
    out.vram_drafter_bytes = weights.vram_drafter_bytes;
    out.vision_bytes = vision.bytes;
    out.vision_encoder_borrow_pages = vision.encoder_borrow_pages;
    out.media_flags = WARP_MEDIA_SPEC_NONE;
    if (vision.always_resident) {
        out.media_flags |= WARP_MEDIA_SPEC_ALWAYS_RESIDENT;
    }
    if (vision.has_audio) {
        out.media_flags |= WARP_MEDIA_SPEC_HAS_AUDIO;
    }
    out.audio_bytes = audio.bytes;
    out.audio_encoder_borrow_pages = audio.encoder_borrow_pages;
    out.embedding_dim = embedding_dim;
    out.ple_bytes = ple.table_bytes;
    out.ple_iouring_ram_bytes = ple.iouring_ram_bytes;
    out.qsa_indexer_head_dim = kv.qsa_indexer_head_dim;
    out.qsa_indexer_compress_ratio = kv.qsa_indexer_compress_ratio;
    out.pinned_drafter_bytes = weights.pinned_drafter_bytes;
    out.vram_drafter_slot_bytes = weights.vram_drafter_slot_bytes;
    return out;
}

uint64_t ModelFootprintSpec::effective_vram_weights_bytes(uint32_t model_flags) const noexcept {
    if ((model_flags & WARP_MODEL_FLAG_FORCE_TIED_BF16_LM_HEAD) != 0U) {
        if (weights.vram_tied_bf16_bytes > 0ULL) {
            return weights.vram_tied_bf16_bytes;
        }
        if (!stateless_readout && weights.pinned_embed_bytes > 0ULL && weights.vram_bytes > 0ULL) {
            return sat_add_u64(align_up_u64(weights.vram_bytes, kVmmPageBytes),
                               align_up_u64(weights.pinned_embed_bytes, kVmmPageBytes));
        }
    }
    return weights.vram_bytes;
}

uint64_t ModelFootprintSpec::effective_vram_drafter_bytes(warp_speculative_mode_t resolved_spec,
                                                          uint32_t max_batch) const noexcept {
    if (resolved_spec != WARP_SPECULATIVE_ENABLED) {
        return 0ULL;
    }
    uint64_t slot_vram = 0ULL;
    if (weights.vram_drafter_slot_bytes > 0ULL && max_batch > 0U) {
        uint64_t raw_slots = 0ULL;
        if (!checked_mul_u64(static_cast<uint64_t>(max_batch), weights.vram_drafter_slot_bytes,
                             raw_slots) ||
            raw_slots > std::numeric_limits<uint64_t>::max() - (kVmmPageBytes - 1ULL)) {
            return std::numeric_limits<uint64_t>::max();
        }
        slot_vram = round_up_u64(raw_slots, kVmmPageBytes);
    }
    uint64_t total = 0ULL;
    return checked_add_u64(weights.vram_drafter_bytes, slot_vram, total)
               ? total
               : std::numeric_limits<uint64_t>::max();
}

uint64_t ModelFootprintSpec::effective_pinned_drafter_bytes(
    warp_speculative_mode_t resolved_spec) const noexcept {
    return (resolved_spec == WARP_SPECULATIVE_ENABLED) ? weights.pinned_drafter_bytes : 0ULL;
}

uint64_t ModelFootprintSpec::effective_vram_weights_bytes(uint32_t model_flags,
                                                          warp_speculative_mode_t resolved_spec,
                                                          uint32_t max_batch) const noexcept {
    const uint64_t base = effective_vram_weights_bytes(model_flags);
    const uint64_t drafter = effective_vram_drafter_bytes(resolved_spec, max_batch);
    uint64_t total = 0ULL;
    return checked_add_u64(base, drafter, total) ? total : std::numeric_limits<uint64_t>::max();
}

uint64_t ModelFootprintSpec::effective_pinned_embed_bytes(uint32_t model_flags) const noexcept {
    if ((model_flags & WARP_MODEL_FLAG_FORCE_TIED_BF16_LM_HEAD) != 0U && !stateless_readout &&
        (weights.vram_tied_bf16_bytes > 0ULL || weights.pinned_embed_bytes > 0ULL)) {
        return 0ULL;
    }
    return weights.pinned_embed_bytes;
}

Result<ModelFootprintSpec> ModelFootprintSpec::from_warp_meta_json(
    uint32_t arch_id, std::string_view meta_json, uint64_t weights_section_bytes,
    uint64_t embed_section_bytes, uint64_t lm_head_section_bytes, uint64_t drafter_section_bytes) {
    return parse_warp_meta_impl(arch_id, meta_json,
                                MetaFootprintBytes{
                                    .dense = weights_section_bytes,
                                    .embed = embed_section_bytes,
                                    .lm_head = lm_head_section_bytes,
                                },
                                drafter_section_bytes);
}

Result<ModelFootprintSpec> ModelFootprintSpec::from_path(const std::filesystem::path& path) {
    if (path.empty()) {
        return Result<ModelFootprintSpec>::failure("model path is empty");
    }
    std::error_code ec;
    if (!std::filesystem::exists(path, ec) || ec) {
        return Result<ModelFootprintSpec>::failure("model path does not exist: " + path.string());
    }
    if (is_existing_regular_file(path)) {
        return inspect_warp_file(path);
    }
    if (!std::filesystem::is_directory(path, ec) || ec) {
        return Result<ModelFootprintSpec>::failure(
            "model path is neither a regular file nor a directory: " + path.string());
    }
    return inspect_safetensors_dir(path);
}

// ---- BudgetSnapshot ----

BudgetSnapshot BudgetSnapshot::from_prober(const warp_prober_result_t& prober,
                                           uint64_t cublaslt_allocated_bytes) noexcept {
    BudgetSnapshot snap{};
    if (prober.tier != static_cast<uint32_t>(WARP_TIER_UNKNOWN)) {
        snap.gpu_tier = static_cast<warp_gpu_tier_t>(prober.tier);
    } else if (prober.vram_total_bytes > 0ULL) {
        snap.gpu_tier = classify_gpu_tier(prober.vram_total_bytes);
    } else {
        snap.gpu_tier = WARP_TIER_UNKNOWN;
    }
    snap.sm_count = prober.sm_count;
    snap.cpu_moe_capable = (prober.cpu_moe_capable != 0U);
    snap.vram_total_bytes = prober.vram_total_bytes;
    snap.desktop_reserve_bytes = prober.desktop_reserve_bytes;
    snap.vram_usable_bytes =
        (prober.vram_usable_bytes > 0ULL)
            ? prober.vram_usable_bytes
            : sat_sub_u64(prober.vram_free_bytes, prober.desktop_reserve_bytes);
    snap.va_scratch_bytes =
        (prober.va_scratch_bytes > 0ULL) ? prober.va_scratch_bytes : kVaScratchBytes;
    snap.cuda_graphs_pool_bytes = prober.cuda_graphs_pool_bytes;
    snap.cublaslt_reserved_bytes = prober.cublaslt_workspaces_bytes;

    const bool dual_cublaslt =
        (prober.green_ctx_enabled != 0U) || (prober.sm_count >= kGreenCtxSmThreshold);
    const uint64_t default_cublaslt_alloc =
        dual_cublaslt ? (snap.cublaslt_reserved_bytes / 2ULL) : snap.cublaslt_reserved_bytes;
    snap.cublaslt_allocated_bytes =
        (cublaslt_allocated_bytes > 0ULL) ? cublaslt_allocated_bytes : default_cublaslt_alloc;

    snap.vram_reserved_runtime_overhead_bytes =
        (prober.base_runtime_overhead_bytes > 0ULL)
            ? prober.base_runtime_overhead_bytes
            : (snap.va_scratch_bytes + snap.cuda_graphs_pool_bytes + snap.cublaslt_reserved_bytes);
    snap.vram_allocated_runtime_overhead_bytes =
        snap.va_scratch_bytes + snap.cuda_graphs_pool_bytes + snap.cublaslt_allocated_bytes;
    snap.vram_budget_for_arenas_bytes =
        (prober.vram_budget_for_arenas_bytes > 0ULL)
            ? prober.vram_budget_for_arenas_bytes
            : sat_sub_u64(snap.vram_usable_bytes, snap.vram_reserved_runtime_overhead_bytes);

    const uint64_t net_host_avail =
        (prober.effective_host_avail_bytes > 0ULL)
            ? sat_sub_u64(prober.effective_host_avail_bytes, prober.os_ram_reserve_bytes)
            : prober.max_pinned_ram_budget_bytes;
    snap.host.pinned_budget_bytes = prober.max_pinned_ram_budget_bytes;
    snap.host.ram_available_bytes = std::max(net_host_avail, prober.max_pinned_ram_budget_bytes);
    snap.host.rlimit_memlock_remaining_bytes = prober.rlimit_memlock_remaining_bytes;
    snap.host.effective_host_total_bytes = (prober.effective_host_total_bytes > 0ULL)
                                               ? prober.effective_host_total_bytes
                                               : prober.host_mem_total_bytes;
    snap.persistent_scratch_capacity_bytes =
        default_persistent_scratch_bytes_for_vram(snap.vram_usable_bytes);
    return snap;
}

BudgetSnapshot BudgetSnapshot::from_tier_and_host(const TierBudget& tier,
                                                  const HostMemorySnapshot& host, uint32_t sm_count,
                                                  uint64_t vram_total_bytes,
                                                  uint64_t desktop_reserve_bytes,
                                                  uint64_t cublaslt_allocated_bytes) noexcept {
    BudgetSnapshot snap{};
    snap.gpu_tier = tier.tier;
    snap.sm_count = sm_count;
    snap.cpu_moe_capable = tier.cpu_moe_capable;
    snap.vram_total_bytes = vram_total_bytes;
    snap.vram_usable_bytes = tier.vram_usable_bytes;
    snap.desktop_reserve_bytes = desktop_reserve_bytes;
    snap.va_scratch_bytes = tier.va_scratch_bytes;
    snap.cuda_graphs_pool_bytes = tier.cuda_graphs_pool_bytes;
    snap.cublaslt_reserved_bytes = tier.cublaslt_workspaces_bytes;
    const bool dual_cublaslt = tier.green_ctx_enabled || (sm_count >= kGreenCtxSmThreshold);
    const uint64_t default_tier_cublaslt_alloc =
        dual_cublaslt ? (tier.cublaslt_workspaces_bytes / 2ULL) : tier.cublaslt_workspaces_bytes;
    snap.cublaslt_allocated_bytes =
        (cublaslt_allocated_bytes > 0ULL) ? cublaslt_allocated_bytes : default_tier_cublaslt_alloc;
    snap.vram_reserved_runtime_overhead_bytes = tier.base_runtime_overhead_bytes;
    snap.vram_allocated_runtime_overhead_bytes =
        snap.va_scratch_bytes + snap.cuda_graphs_pool_bytes + snap.cublaslt_allocated_bytes;
    snap.vram_budget_for_arenas_bytes = tier.vram_budget_for_arenas_bytes;

    const uint64_t net_host_avail =
        (host.effective_host_avail_bytes > 0ULL)
            ? sat_sub_u64(host.effective_host_avail_bytes, host.os_ram_reserve_bytes)
            : host.max_pinned_ram_budget_bytes;
    snap.host.pinned_budget_bytes = host.max_pinned_ram_budget_bytes;
    snap.host.ram_available_bytes = std::max(net_host_avail, host.max_pinned_ram_budget_bytes);
    snap.host.rlimit_memlock_remaining_bytes = host.rlimit_memlock_remaining_bytes;
    snap.host.effective_host_total_bytes = (host.effective_host_total_bytes > 0ULL)
                                               ? host.effective_host_total_bytes
                                               : host.meminfo.mem_total_bytes;
    snap.persistent_scratch_capacity_bytes =
        default_persistent_scratch_bytes_for_vram(snap.vram_usable_bytes);
    return snap;
}

BudgetSnapshot BudgetSnapshot::from_c(const warp_feasibility_budget_t& c_budget) noexcept {
    BudgetSnapshot snap{};
    snap.gpu_tier = static_cast<warp_gpu_tier_t>(c_budget.gpu_tier);
    snap.sm_count = c_budget.sm_count;
    snap.cpu_moe_capable = (c_budget.cpu_moe_capable != 0U);
    snap.vram_total_bytes = c_budget.vram_total_bytes;
    snap.vram_usable_bytes = c_budget.vram_usable_bytes;
    snap.desktop_reserve_bytes = c_budget.desktop_reserve_bytes;
    snap.va_scratch_bytes =
        (c_budget.va_scratch_bytes > 0ULL) ? c_budget.va_scratch_bytes : kVaScratchBytes;
    snap.cuda_graphs_pool_bytes = c_budget.cuda_graphs_pool_bytes;
    snap.cublaslt_reserved_bytes = c_budget.cublaslt_reserved_bytes;
    snap.cublaslt_allocated_bytes = (c_budget.cublaslt_allocated_bytes > 0ULL)
                                        ? c_budget.cublaslt_allocated_bytes
                                        : c_budget.cublaslt_reserved_bytes;
    snap.vram_reserved_runtime_overhead_bytes =
        (c_budget.base_runtime_overhead_bytes > 0ULL)
            ? c_budget.base_runtime_overhead_bytes
            : (snap.va_scratch_bytes + snap.cuda_graphs_pool_bytes + snap.cublaslt_reserved_bytes);
    snap.vram_allocated_runtime_overhead_bytes =
        snap.va_scratch_bytes + snap.cuda_graphs_pool_bytes + snap.cublaslt_allocated_bytes;
    snap.vram_budget_for_arenas_bytes =
        (c_budget.vram_budget_for_arenas_bytes > 0ULL)
            ? c_budget.vram_budget_for_arenas_bytes
            : sat_sub_u64(snap.vram_usable_bytes, snap.vram_reserved_runtime_overhead_bytes);
    snap.vram_occupied_by_other_models_bytes = c_budget.vram_occupied_by_other_models_bytes;
    snap.vram_reclaimable_by_parking_bytes = c_budget.vram_reclaimable_by_parking_bytes;
    snap.host.pinned_budget_bytes = c_budget.host_pinned_budget_bytes;
    snap.host.pinned_used_bytes = c_budget.host_pinned_used_bytes;
    snap.host.ram_available_bytes = c_budget.host_ram_available_bytes;
    snap.host.ram_used_by_models_bytes = c_budget.host_ram_used_by_models_bytes;
    snap.host.rlimit_memlock_remaining_bytes = c_budget.rlimit_memlock_remaining_bytes;
    snap.host.effective_host_total_bytes = c_budget.effective_host_total_bytes;
    snap.persistent_scratch_capacity_bytes =
        (c_budget.persistent_scratch_capacity_bytes > 0ULL)
            ? c_budget.persistent_scratch_capacity_bytes
            : default_persistent_scratch_bytes_for_vram(snap.vram_usable_bytes);
    snap.persistent_scratch_used_bytes = c_budget.persistent_scratch_used_bytes;
    return snap;
}

warp_feasibility_budget_t BudgetSnapshot::to_c() const noexcept {
    warp_feasibility_budget_t out{};
    out.struct_size = static_cast<uint32_t>(sizeof(warp_feasibility_budget_t));
    out.gpu_tier = static_cast<uint32_t>(gpu_tier);
    out.sm_count = sm_count;
    out.cpu_moe_capable = cpu_moe_capable ? 1U : 0U;
    out.vram_total_bytes = vram_total_bytes;
    out.vram_usable_bytes = vram_usable_bytes;
    out.desktop_reserve_bytes = desktop_reserve_bytes;
    out.va_scratch_bytes = va_scratch_bytes;
    out.cuda_graphs_pool_bytes = cuda_graphs_pool_bytes;
    out.cublaslt_reserved_bytes = cublaslt_reserved_bytes;
    out.cublaslt_allocated_bytes = cublaslt_allocated_bytes;
    out.base_runtime_overhead_bytes = vram_reserved_runtime_overhead_bytes;
    out.vram_budget_for_arenas_bytes = vram_budget_for_arenas_bytes;
    out.vram_occupied_by_other_models_bytes = vram_occupied_by_other_models_bytes;
    out.vram_reclaimable_by_parking_bytes = vram_reclaimable_by_parking_bytes;
    out.host_pinned_budget_bytes = host.pinned_budget_bytes;
    out.host_pinned_used_bytes = host.pinned_used_bytes;
    out.host_ram_available_bytes = host.ram_available_bytes;
    out.host_ram_used_by_models_bytes = host.ram_used_by_models_bytes;
    out.rlimit_memlock_remaining_bytes = host.rlimit_memlock_remaining_bytes;
    out.persistent_scratch_capacity_bytes = persistent_scratch_capacity_bytes;
    out.persistent_scratch_used_bytes = persistent_scratch_used_bytes;
    out.effective_host_total_bytes = host.effective_host_total_bytes;
    return out;
}

// ---- MemoryGovernorCore Pure Policy & Feasibility Methods ----

Result<warp_kv_codec_t>
MemoryGovernorCore::validate_kv_codec(const ModelFootprintSpec& spec,
                                      uint32_t requested_kv_codec) noexcept {
    if (!is_valid_kv_codec_enum(requested_kv_codec)) {
        return Result<warp_kv_codec_t>::failure("invalid kv_codec enum value");
    }
    const uint32_t mask = effective_kv_codec_mask(spec);
    if (requested_kv_codec == static_cast<uint32_t>(WARP_KV_CODEC_AUTO)) {
        return Result<warp_kv_codec_t>::success(default_codec_for_mask(mask));
    }
    const auto codec = static_cast<warp_kv_codec_t>(requested_kv_codec);
    if ((mask & codec_to_mask(codec)) == 0U) {
        return Result<warp_kv_codec_t>::failure("requested kv_codec is unsupported by model arch");
    }
    return Result<warp_kv_codec_t>::success(codec);
}

Result<warp_speculative_mode_t>
MemoryGovernorCore::validate_speculative(const ModelFootprintSpec& spec,
                                         uint32_t requested_speculative) noexcept {
    if (!is_valid_speculative_enum(requested_speculative)) {
        return Result<warp_speculative_mode_t>::failure("invalid speculative mode enum value");
    }
    if (requested_speculative == static_cast<uint32_t>(WARP_SPECULATIVE_DISABLED)) {
        return Result<warp_speculative_mode_t>::success(WARP_SPECULATIVE_DISABLED);
    }
    if (requested_speculative == static_cast<uint32_t>(WARP_SPECULATIVE_AUTO)) {
        if ((spec.supported_speculative_mask & WARP_SPEC_MASK_ENABLED) != 0U) {
            return Result<warp_speculative_mode_t>::success(WARP_SPECULATIVE_ENABLED);
        }
        if ((spec.supported_speculative_mask & WARP_SPEC_MASK_SUFFIX_ONLY) != 0U) {
            return Result<warp_speculative_mode_t>::success(WARP_SPECULATIVE_SUFFIX_ONLY);
        }
        return Result<warp_speculative_mode_t>::success(WARP_SPECULATIVE_DISABLED);
    }
    if (requested_speculative == static_cast<uint32_t>(WARP_SPECULATIVE_ENABLED)) {
        if ((spec.supported_speculative_mask & WARP_SPEC_MASK_ENABLED) == 0U) {
            return Result<warp_speculative_mode_t>::failure(
                "speculative decoding is unsupported by this model");
        }
        return Result<warp_speculative_mode_t>::success(WARP_SPECULATIVE_ENABLED);
    }
    if ((spec.supported_speculative_mask & WARP_SPEC_MASK_SUFFIX_ONLY) == 0U) {
        return Result<warp_speculative_mode_t>::failure(
            "suffix speculative decoding is unsupported by this model");
    }
    return Result<warp_speculative_mode_t>::success(WARP_SPECULATIVE_SUFFIX_ONLY);
}

warp_model_priority_t MemoryGovernorCore::resolve_priority(const ModelFootprintSpec& spec,
                                                           uint32_t requested_priority) noexcept {
    if (requested_priority >= static_cast<uint32_t>(WARP_MODEL_PRIORITY_P0_ULTRA) &&
        requested_priority <= static_cast<uint32_t>(WARP_MODEL_PRIORITY_P2)) {
        return static_cast<warp_model_priority_t>(requested_priority);
    }
    if (spec.default_priority >= WARP_MODEL_PRIORITY_P0_ULTRA &&
        spec.default_priority <= WARP_MODEL_PRIORITY_P2) {
        return spec.default_priority;
    }
    if (spec.pipeline_kind == WARP_PIPELINE_B) {
        return WARP_MODEL_PRIORITY_P0_ULTRA;
    }
    if (spec.stateless_readout) {
        return WARP_MODEL_PRIORITY_P0_SYSTEM1;
    }
    return WARP_MODEL_PRIORITY_P1;
}

warp_profile_t MemoryGovernorCore::resolve_profile(const ModelFootprintSpec& spec,
                                                   const BudgetSnapshot& budget,
                                                   uint32_t model_flags,
                                                   warp_speculative_mode_t resolved_spec) noexcept {
    const uint32_t profile_batch = std::max(1U, spec.default_max_batch);
    const uint64_t fixed_weights =
        spec.effective_vram_weights_bytes(model_flags, resolved_spec, profile_batch);
    uint64_t weights = 0ULL;
    if (!checked_add_u64(fixed_weights, spec.moe.vram_experts_bytes, weights)) {
        return WARP_PROFILE_HYBRID_ELASTIC;
    }
    if (spec.vision.always_resident && !checked_add_u64(weights, spec.vision.bytes, weights)) {
        return WARP_PROFILE_HYBRID_ELASTIC;
    }
    const uint64_t pinned_embed = spec.effective_pinned_embed_bytes(model_flags);
    const uint64_t pinned_drafter = spec.effective_pinned_drafter_bytes(resolved_spec);
    const uint64_t mmu = pinned_mmu_vram_overhead_bytes(sat_add_u64(pinned_embed, pinned_drafter));
    const uint64_t extra_runtime_overhead =
        compute_drafter_graph_overflow_bytes(spec, budget, model_flags, resolved_spec);
    uint64_t gdn_bytes = 0ULL;
    if (spec.has_gdn_state()) {
        const gdn::GdnConfig gdn_cfg = make_gdn_config(spec);
        gdn_bytes = gdn::gdn_vram_bytes(static_cast<int>(spec.gdn.layers),
                                        static_cast<int>(profile_batch), 0, gdn_cfg);
    }
    const uint64_t min_kv_cushion = spec.has_kv_cache() ? kGiB : 0ULL;

    uint64_t required = 0ULL;
    if (!checked_add_u64(weights, gdn_bytes, required) ||
        !checked_add_u64(required, extra_runtime_overhead, required) ||
        !checked_add_u64(required, mmu, required) ||
        !checked_add_u64(required, min_kv_cushion, required)) {
        return WARP_PROFILE_HYBRID_ELASTIC;
    }

    const uint64_t other_after_park = sat_sub_u64(budget.vram_occupied_by_other_models_bytes,
                                                  budget.vram_reclaimable_by_parking_bytes);
    const uint64_t avail_arenas =
        sat_sub_u64(budget.vram_budget_for_arenas_bytes, other_after_park);
    return (required <= avail_arenas) ? WARP_PROFILE_FULL_RESIDENT : WARP_PROFILE_HYBRID_ELASTIC;
}

uint64_t MemoryGovernorCore::estimate_persistent_scratch_bytes(const ModelFootprintSpec& spec,
                                                               uint32_t max_batch,
                                                               uint32_t max_context_tokens,
                                                               uint32_t max_chunk_tokens,
                                                               uint32_t eval_lm_head_micro_batch,
                                                               warp_kv_codec_t kv_codec) noexcept {
    const warp_kv_codec_t codec = (kv_codec != WARP_KV_CODEC_AUTO)
                                      ? kv_codec
                                      : default_codec_for_mask(effective_kv_codec_mask(spec));
    const ModelKvGeometry kv_geom =
        build_model_kv_geometry(spec, max_chunk_tokens, codec, kMinKvVaCapacityBytes);
    return compute_persistent_and_staging(spec, kv_geom, max_batch, max_context_tokens,
                                          max_chunk_tokens, eval_lm_head_micro_batch)
        .persistent_scratch_bytes;
}

uint64_t MemoryGovernorCore::estimate_pinned_staging_bytes(const ModelFootprintSpec& spec,
                                                           uint32_t max_batch,
                                                           uint32_t max_context_tokens,
                                                           uint32_t max_chunk_tokens,
                                                           warp_kv_codec_t kv_codec) noexcept {
    const warp_kv_codec_t codec = (kv_codec != WARP_KV_CODEC_AUTO)
                                      ? kv_codec
                                      : default_codec_for_mask(effective_kv_codec_mask(spec));
    const ModelKvGeometry kv_geom =
        build_model_kv_geometry(spec, max_chunk_tokens, codec, kMinKvVaCapacityBytes);
    return compute_persistent_and_staging(spec, kv_geom, max_batch, max_context_tokens,
                                          max_chunk_tokens, kDefaultEvalLmHeadMicroBatch)
        .pinned_staging_bytes;
}

warp_feasibility_t MemoryGovernorCore::evaluate_feasibility(const ModelFootprintSpec& spec,
                                                            const BudgetSnapshot& budget,
                                                            const warp_model_config_t* req_cfg,
                                                            uint64_t* out_swa_pages,
                                                            uint64_t* out_global_pages) noexcept {
    if (out_swa_pages != nullptr) {
        *out_swa_pages = 0ULL;
    }
    if (out_global_pages != nullptr) {
        *out_global_pages = 0ULL;
    }

    FeasibilityRequest req = normalize_feasibility_request(spec, req_cfg);
    const uint32_t mask = effective_kv_codec_mask(spec);
    if (const auto policy_err = resolve_feasibility_request_modes(spec, budget, mask, req);
        policy_err.has_value()) {
        return *policy_err;
    }

    const uint64_t iouring_ram = effective_ple_iouring_ram_bytes(spec);
    KvPageCounts pages{};
    warp_feasibility_t primary =
        evaluate_feasibility_with_auto_ple(spec, budget, req, iouring_ram, &pages);

    // When AUTO resolves to INT8 on a dual INT8+NVFP4 architecture and VRAM is tight, automatically
    // fall through to NVFP4_FWHT256 if NVFP4 makes the request feasible or achieves more context.
    if (req.req_codec == static_cast<uint32_t>(WARP_KV_CODEC_AUTO) &&
        req.resolved_codec == WARP_KV_CODEC_INT8 &&
        (mask & WARP_KV_CODEC_MASK_NVFP4_FWHT256) != 0U && primary.feasible == 0U &&
        (primary.infeasible_reason == static_cast<uint32_t>(WARP_INFEASIBLE_VRAM_BUDGET) ||
         primary.infeasible_reason == static_cast<uint32_t>(WARP_INFEASIBLE_PERSISTENT_SCRATCH))) {
        FeasibilityRequest fp4_req = req;
        fp4_req.resolved_codec = WARP_KV_CODEC_NVFP4_FWHT256;
        KvPageCounts fp4_pages{};
        if (const warp_feasibility_t fp4 =
                evaluate_feasibility_with_auto_ple(spec, budget, fp4_req, iouring_ram, &fp4_pages);
            fp4.feasible != 0U ||
            fp4.max_achievable_context_tokens > primary.max_achievable_context_tokens) {
            primary = fp4;
            pages = fp4_pages;
        }
    }

    if (out_swa_pages != nullptr) {
        *out_swa_pages = pages.swa;
    }
    if (out_global_pages != nullptr) {
        *out_global_pages = pages.global;
    }
    return primary;
}

} // namespace warp::core
