#include "warp/core/memory_governor.hpp"

#include "warp/attn/attn_types.hpp"
#include "warp/checked_math.hpp"
#include "warp/gdn/gdn_types.hpp"
#include "warp/safetensors.hpp"
#include "warp/sampling/sampling_gpu.hpp"
#include "warp/sampling/sampling_types.hpp"
#include "warp/warp_format.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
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
constexpr uint32_t kDefaultMaxChunkTokens = 512U;
constexpr uint32_t kDefaultEvalLmHeadMicroBatch = 64U;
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

constexpr std::array<uint32_t, 6U> kDecodeGraphBuckets = {1U, 2U, 3U, 4U, 8U, 16U};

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

[[nodiscard]] uint32_t effective_kv_codec_mask(const ModelFootprintSpec& spec) noexcept {
    if (spec.arch_id == static_cast<uint32_t>(WarpArchId::QWEN4EXP)) {
        const uint32_t masked =
            spec.kv_codec_mask & (WARP_KV_CODEC_MASK_INT8 | WARP_KV_CODEC_MASK_NVFP4_FWHT256);
        return (masked != 0U) ? masked
                              : (WARP_KV_CODEC_MASK_INT8 | WARP_KV_CODEC_MASK_NVFP4_FWHT256);
    }
    if (spec.arch_id == static_cast<uint32_t>(WarpArchId::GEMMA4_UNIFIED) ||
        spec.arch_id == static_cast<uint32_t>(WarpArchId::GEMMA4) ||
        spec.arch_id == static_cast<uint32_t>(WarpArchId::QWEN3_5)) {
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
    if (name == "gemma4_unified" || name == "gemma4_unified_text") {
        return static_cast<uint32_t>(WarpArchId::GEMMA4_UNIFIED);
    }
    if (name == "gemma4") {
        return static_cast<uint32_t>(WarpArchId::GEMMA4);
    }
    if (name == "qwen3_5" || name == "qwen3_5_text") {
        return static_cast<uint32_t>(WarpArchId::QWEN3_5);
    }
    if (name == "qwen4exp") {
        return static_cast<uint32_t>(WarpArchId::QWEN4EXP);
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

[[nodiscard]] bool is_visual_or_mtp_tensor(std::string_view name) noexcept {
    return name.starts_with("visual.") || name.starts_with("model.visual.") ||
           name.starts_with("mtp.") || name.starts_with("model.mtp.");
}

[[nodiscard]] bool is_embed_tokens_tensor(std::string_view name) noexcept {
    return name == "embed_tokens.weight" || name.ends_with(".embed_tokens.weight");
}

[[nodiscard]] bool is_lm_head_tensor(std::string_view name) noexcept {
    return name == "lm_head.weight" || name.ends_with(".lm_head.weight");
}

void parse_text_config_geometry(const nlohmann::json& hf_cfg, ModelFootprintSpec& spec,
                                bool& tie_word_embeddings) {
    const nlohmann::json& tc = (hf_cfg.contains("text_config") && hf_cfg["text_config"].is_object())
                                   ? hf_cfg["text_config"]
                                   : hf_cfg;

    (void)read_json_u32(tc, "vocab_size", spec.vocab_size);
    (void)read_json_u32(tc, "hidden_size", spec.hidden_size);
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
    (void)read_json_bool(tc, "attention_k_eq_v", spec.global_k_eq_v);

    if (!read_json_bool(tc, "tie_word_embeddings", tie_word_embeddings)) {
        (void)read_json_bool(hf_cfg, "tie_word_embeddings", tie_word_embeddings);
    }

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
            } else if (kind == "full_attention") {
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

    spec.swa_layers = swa_layers;
    spec.global_layers = global_layers;
    spec.gdn_layers = gdn_layers;

    double swa_partial = 1.0;
    double global_partial = 1.0;
    if (double top_partial = 0.0; read_json_f64(tc, "partial_rotary_factor", top_partial) &&
                                  top_partial > 0.0 && top_partial <= 1.0) {
        global_partial = top_partial;
    }
    if (const auto rp = tc.find("rope_parameters"); rp != tc.end() && rp->is_object()) {
        if (double rp_partial = 0.0; read_json_f64(*rp, "partial_rotary_factor", rp_partial) &&
                                     rp_partial > 0.0 && rp_partial <= 1.0) {
            global_partial = rp_partial;
        }
        if (const auto sa = rp->find("sliding_attention"); sa != rp->end() && sa->is_object()) {
            double f = 1.0;
            if (read_json_f64(*sa, "partial_rotary_factor", f) && f > 0.0 && f <= 1.0) {
                swa_partial = f;
            }
        }
        if (const auto fa = rp->find("full_attention"); fa != rp->end() && fa->is_object()) {
            double f = 1.0;
            if (read_json_f64(*fa, "partial_rotary_factor", f) && f > 0.0 && f <= 1.0) {
                global_partial = f;
            }
        }
    }

    if (swa_layers > 0U) {
        spec.swa_kv_heads = num_kv_heads;
        spec.swa_head_dim = head_dim;
        spec.swa_window_size = sliding_window;
        const uint32_t swa_half_dim = head_dim / 2U;
        spec.swa_rotary_pairs =
            static_cast<uint32_t>(std::llround(static_cast<double>(swa_half_dim) * swa_partial));
    }
    if (global_layers > 0U) {
        spec.global_kv_heads = num_global_kv_heads;
        spec.global_head_dim = global_head_dim;
        const uint32_t global_half_dim = global_head_dim / 2U;
        spec.global_rotary_pairs = static_cast<uint32_t>(
            std::llround(static_cast<double>(global_half_dim) * global_partial));
    }
    if (gdn_layers > 0U) {
        (void)read_json_u32(tc, "linear_num_key_heads", spec.gdn_k_heads);
        (void)read_json_u32(tc, "linear_num_value_heads", spec.gdn_v_heads);
        if (!read_json_u32(tc, "linear_value_head_dim", spec.gdn_head_dim)) {
            (void)read_json_u32(tc, "linear_key_head_dim", spec.gdn_head_dim);
        }
        if (!read_json_u32(tc, "linear_conv_kernel_dim", spec.gdn_conv_kernel)) {
            spec.gdn_conv_kernel = static_cast<uint32_t>(gdn::kGdnDefaultConvKernel);
        }
    }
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

    bool readout_fast_path = false;
    if (read_json_bool(caps, "readout_fast_path", readout_fast_path) && readout_fast_path) {
        spec.stateless_readout = true;
    }
    bool classify = false;
    bool chat = true;
    if (read_json_bool(caps, "classify", classify) && classify &&
        read_json_bool(caps, "chat", chat) && !chat) {
        spec.stateless_readout = true;
    }
    (void)read_json_bool(caps, "tie_word_embeddings", tie_word_embeddings);

    if (uint32_t explicit_mask = 0U;
        read_json_u32(caps, "kv_codec_mask", explicit_mask) && explicit_mask != 0U) {
        spec.kv_codec_mask = explicit_mask;
    } else if (const auto kc_it = caps.find("kv_codecs");
               kc_it != caps.end() && kc_it->is_array() && !kc_it->empty()) {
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
        if (mask != 0U) {
            spec.kv_codec_mask = mask;
        }
    }
    spec.kv_codec_mask = effective_kv_codec_mask(spec);

    if (uint32_t spec_mask = 0U; read_json_u32(caps, "supported_speculative_mask", spec_mask)) {
        spec.supported_speculative_mask = spec_mask;
    } else {
        bool has_mtp = false;
        bool has_dflash = false;
        bool has_suffix = false;
        (void)read_json_bool(caps, "mtp", has_mtp);
        (void)read_json_bool(caps, "dflash", has_dflash);
        (void)read_json_bool(caps, "suffix_drafter", has_suffix);
        if (has_mtp || has_dflash) {
            spec.supported_speculative_mask |= WARP_SPEC_MASK_ENABLED | WARP_SPEC_MASK_SUFFIX_ONLY;
        } else if (has_suffix) {
            spec.supported_speculative_mask |= WARP_SPEC_MASK_SUFFIX_ONLY;
        }
    }
}

[[nodiscard]] Result<ModelFootprintSpec>
parse_warp_meta_impl(uint32_t arch_id, std::string_view meta_json, uint64_t dense_override,
                     uint64_t embed_override, uint64_t lm_head_override,
                     uint64_t readout_override) {
    const nlohmann::json meta = nlohmann::json::parse(meta_json, nullptr, false);
    if (meta.is_discarded() || !meta.is_object()) {
        return Result<ModelFootprintSpec>::failure("invalid .warp meta JSON object");
    }

    ModelFootprintSpec spec{};
    spec.arch_id = arch_id;
    if (spec.arch_id == 0U) {
        if (const auto a_it = meta.find("arch"); a_it != meta.end() && a_it->is_string()) {
            spec.arch_id = arch_id_from_string(a_it->get<std::string_view>());
        }
    }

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

    bool tie_word_embeddings = false;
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

    parse_capabilities_and_codecs(meta, spec, tie_word_embeddings);

    uint64_t dense_bytes = dense_override;
    uint64_t embed_bytes = embed_override;
    uint64_t lm_head_bytes = lm_head_override;
    uint64_t readout_bytes = readout_override;
    uint64_t experts_bytes = 0ULL;
    uint64_t host_ram_extra = 0ULL;
    if (const auto fp_it = meta.find("footprint"); fp_it != meta.end() && fp_it->is_object()) {
        const nlohmann::json& fp = *fp_it;
        if (dense_bytes == 0ULL) {
            (void)read_json_u64(fp, "dense", dense_bytes);
        }
        if (embed_bytes == 0ULL) {
            (void)read_json_u64(fp, "embeddings", embed_bytes);
        }
        if (lm_head_bytes == 0ULL) {
            (void)read_json_u64(fp, "lm_head", lm_head_bytes);
        }
        if (readout_bytes == 0ULL) {
            (void)read_json_u64(fp, "readout", readout_bytes);
        }
        (void)read_json_u64(fp, "experts", experts_bytes);
        if (uint64_t hr = 0ULL; read_json_u64(fp, "host_ram", hr)) {
            host_ram_extra += hr;
        }
        if (uint64_t ple = 0ULL; read_json_u64(fp, "ple", ple)) {
            host_ram_extra += ple;
        }
    }

    if (readout_bytes > 0ULL || meta.contains("readout_codes")) {
        spec.stateless_readout = true;
    }
    if (spec.stateless_readout && (spec.gdn_layers > 0U || spec.global_layers > 0U)) {
        spec.uses_quantized_scales = true;
    }
    spec.default_max_batch = spec.stateless_readout ? 1U : 4U;

    std::string_view embed_placement = "pinned_ram";
    if (const auto ep_it = meta.find("embed_placement");
        ep_it != meta.end() && ep_it->is_string()) {
        embed_placement = ep_it->get<std::string_view>();
    }

    // Match live VirtualArena packing with 0 B drift:
    // - dense + readout share one contiguous 2 MiB-aligned VirtualArena (readout aligned to 4 KiB).
    // - embeddings live either in PortableMapped pinned RAM (4 KiB aligned) or their own 2 MiB
    //   VirtualArena when embed_placement == "vram" or FORCE_TIED_BF16_LM_HEAD is active.
    uint64_t dense_arena_raw = dense_bytes;
    if (readout_bytes > 0ULL) {
        const uint64_t readout_off = round_up_u64(dense_bytes, kWarpAlign4K);
        if (!checked_add_u64(readout_off, readout_bytes, dense_arena_raw)) {
            return Result<ModelFootprintSpec>::failure("overflow computing dense + readout bytes");
        }
    }
    const uint64_t dense_arena_vram =
        (dense_arena_raw > 0ULL) ? round_up_u64(dense_arena_raw, kVmmPageBytes) : 0ULL;
    const uint64_t experts_vram =
        (experts_bytes > 0ULL) ? round_up_u64(experts_bytes, kVmmPageBytes) : 0ULL;
    const uint64_t embed_vram =
        (embed_bytes > 0ULL) ? round_up_u64(embed_bytes, kVmmPageBytes) : 0ULL;

    if (embed_placement == "vram") {
        spec.vram_weights_bytes = dense_arena_vram + experts_vram + embed_vram;
        spec.vram_weights_tied_bf16_bytes = spec.vram_weights_bytes;
        spec.pinned_embed_bytes = 0ULL;
    } else {
        spec.vram_weights_bytes = dense_arena_vram + experts_vram;
        spec.pinned_embed_bytes =
            (embed_bytes > 0ULL) ? align_up_u64(embed_bytes, kPageAlign4K) : 0ULL;

        if (!spec.stateless_readout && tie_word_embeddings && embed_bytes > 0ULL) {
            uint64_t dense_without_lm = dense_bytes;
            if (lm_head_bytes > 0ULL && dense_bytes > lm_head_bytes) {
                dense_without_lm = dense_bytes - lm_head_bytes;
            } else if (spec.vocab_size > 0U && spec.hidden_size > 0U) {
                const auto v = static_cast<uint64_t>(spec.vocab_size);
                const auto h = static_cast<uint64_t>(spec.hidden_size);
                const uint64_t codes = round_up_u64(v * h, kWarpPlaneAlign);
                const uint64_t scales = round_up_u64(warp_mxfp8_scale_bytes(v, h), kWarpPlaneAlign);
                const uint64_t est_mxfp8_lm_head = codes + scales;
                if (dense_bytes > est_mxfp8_lm_head) {
                    dense_without_lm = dense_bytes - est_mxfp8_lm_head;
                }
            }
            const uint64_t dense_tied_vram =
                (dense_without_lm > 0ULL) ? round_up_u64(dense_without_lm, kVmmPageBytes) : 0ULL;
            spec.vram_weights_tied_bf16_bytes = dense_tied_vram + experts_vram + embed_vram;
        }
    }

    spec.host_ram_bytes = host_ram_extra;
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

[[nodiscard]] bool compute_codec_block_tokens(uint32_t kv_heads, uint32_t head_dim, bool k_eq_v,
                                              warp_kv_codec_t codec, uint32_t& out_block_tokens,
                                              uint32_t& out_ids_per_logical) noexcept {
    if (kv_heads == 0U || head_dim == 0U) {
        return false;
    }
    if (codec == WARP_KV_CODEC_BF16) {
        const attn::AttnLayerConfig cfg{
            .n_head = static_cast<int>(kv_heads),
            .n_kv = static_cast<int>(kv_heads),
            .head_dim = static_cast<int>(head_dim),
            .window_size = 0,
            .attn_scale = 1.0F,
            .k_eq_v = k_eq_v,
            .kv_layout = k_eq_v ? attn::KvStorageLayout::VOnly : attn::KvStorageLayout::UnifiedKV,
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

    const uint64_t plane_bytes = k_eq_v ? static_cast<uint64_t>(kKvSubBlock64KiB)
                                        : static_cast<uint64_t>(kKvSubBlock64KiB / 2U);
    uint64_t bytes_per_tok = 0ULL;
    const uint64_t elems = static_cast<uint64_t>(kv_heads) * static_cast<uint64_t>(head_dim);
    if (codec == WARP_KV_CODEC_INT8) {
        bytes_per_tok = elems;
    } else if (codec == WARP_KV_CODEC_NVFP4_FWHT256) {
        bytes_per_tok = ceil_div_u64(elems * 9ULL, 16ULL);
    } else {
        return false;
    }
    if (bytes_per_tok == 0ULL || bytes_per_tok > plane_bytes) {
        return false;
    }
    out_block_tokens = static_cast<uint32_t>(plane_bytes / bytes_per_tok);
    out_ids_per_logical = 1U;
    return out_block_tokens > 0U;
}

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

    if (spec.swa_layers > 0U) {
        uint32_t bt = 0U;
        uint32_t ids = 1U;
        if (!compute_codec_block_tokens(spec.swa_kv_heads, spec.swa_head_dim, false, codec, bt,
                                        ids)) {
            geom.valid = false;
            return geom;
        }
        geom.swa.active = true;
        geom.swa.num_layers = spec.swa_layers;
        geom.swa.block_tokens = bt;
        geom.swa.block_ids_per_logical = ids;
        const uint64_t cow_bytes = ceil_div_u64(chunk, bt) *
                                   static_cast<uint64_t>(spec.swa_layers) *
                                   static_cast<uint64_t>(kKvSubBlock64KiB);
        geom.swa.cow_pages = (round_up_u64(cow_bytes, kVmmPageBytes) / kVmmPageBytes) + 1ULL;
    }

    if (spec.global_layers > 0U) {
        uint32_t bt = 0U;
        uint32_t ids = 1U;
        if (!compute_codec_block_tokens(spec.global_kv_heads, spec.global_head_dim,
                                        spec.global_k_eq_v, codec, bt, ids)) {
            geom.valid = false;
            return geom;
        }
        geom.global.active = true;
        geom.global.num_layers = spec.global_layers;
        geom.global.block_tokens = bt;
        geom.global.block_ids_per_logical = ids;
        const uint64_t cow_bytes = ceil_div_u64(chunk, bt) *
                                   static_cast<uint64_t>(spec.global_layers) *
                                   static_cast<uint64_t>(kKvSubBlock64KiB);
        geom.global.cow_pages = (round_up_u64(cow_bytes, kVmmPageBytes) / kVmmPageBytes) + 1ULL;
    }

    // Match Gemma4_12bWeights ring_capacity_tokens alignment identically.
    if (geom.swa.active && spec.swa_window_size > 0U) {
        const uint64_t align_tok = geom.global.active
                                       ? std::lcm(static_cast<uint64_t>(geom.swa.block_tokens),
                                                  static_cast<uint64_t>(geom.global.block_tokens))
                                       : static_cast<uint64_t>(geom.swa.block_tokens);
        const uint64_t min_ring = static_cast<uint64_t>(spec.swa_window_size - 1U) +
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
        .n_k_heads = static_cast<int>(spec.gdn_k_heads),
        .n_v_heads = static_cast<int>(spec.gdn_v_heads),
        .head_k_dim = static_cast<int>(spec.gdn_head_dim),
        .head_v_dim = static_cast<int>(spec.gdn_head_dim),
        .conv_kernel = static_cast<int>((spec.gdn_conv_kernel > 0U) ? spec.gdn_conv_kernel
                                                                    : gdn::kGdnDefaultConvKernel),
        .eps = 1.0e-6F,
        .gate = gdn::GdnGate::Silu,
    };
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

    uint32_t swa_rp = 0U;
    if (spec.swa_layers > 0U) {
        swa_rp = (spec.swa_rotary_pairs > 0U) ? spec.swa_rotary_pairs : (spec.swa_head_dim / 2U);
    }
    uint32_t global_rp = 0U;
    if (spec.global_layers > 0U) {
        global_rp = (spec.global_rotary_pairs > 0U) ? spec.global_rotary_pairs
                                                    : (spec.global_head_dim / 2U);
    }
    out.swa_rotary_pairs = swa_rp;
    out.global_rotary_pairs = global_rp;
    out.global_block_tokens = kv_geom.global.block_tokens;

    if (spec.stateless_readout) {
        // Match PplxDecider4bWeights persistent scratch (FP8 device scales for quantized .warp
        // only + GDN FP32 params + partial RoPE lo/hi tables) and PplxDecider4bRunner::create's
        // 4 KiB graph_io_pinned_ buffer when GDN layers are present.
        uint64_t fp8_scales_bytes = 0ULL;
        if (spec.uses_quantized_scales && (spec.gdn_layers > 0U || spec.global_layers > 0U)) {
            const uint64_t fp8_scale_slots = (static_cast<uint64_t>(spec.gdn_layers) * 3ULL) +
                                             (static_cast<uint64_t>(spec.global_layers) * 4ULL) +
                                             1ULL;
            fp8_scales_bytes = fp8_scale_slots * kStageFieldAlign;
        }
        const uint64_t gdn_vec_stride =
            align_up_u64(static_cast<uint64_t>(spec.gdn_v_heads) * sizeof(float), kStageFieldAlign);
        const uint64_t gdn_params_bytes =
            static_cast<uint64_t>(spec.gdn_layers) * 2ULL * gdn_vec_stride;
        const uint64_t rope_lo = rope_lo_aligned_bytes(global_rp);
        const uint64_t rope_hi = rope_hi_aligned_bytes(global_rp, ctx);

        out.persistent_fixed_bytes = fp8_scales_bytes + gdn_params_bytes + rope_lo;
        out.persistent_scratch_bytes = out.persistent_fixed_bytes + rope_hi;
        out.pinned_fixed_bytes = (spec.gdn_layers > 0U) ? kPageAlign4K : 0ULL;
        out.pinned_staging_bytes = out.pinned_fixed_bytes;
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

    const uint64_t fixed_non_stage_persistent = rope_lo + total_mask_bytes + res_scratch_aligned +
                                                samp_scratch_bytes + forced_targets_bytes +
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

struct ActiveEvalParams {
    const ModelFootprintSpec& spec;
    const BudgetSnapshot& budget;
    const ModelKvGeometry& kv_geom;
    uint32_t max_batch = 1U;
    uint32_t max_chunk_tokens = kDefaultMaxChunkTokens;
    uint32_t eval_lm_head_micro_batch = kDefaultEvalLmHeadMicroBatch;
    bool prefix_cache = true;
    uint64_t vram_weights = 0ULL;
    uint64_t vram_gdn = 0ULL;
    uint64_t pinned_embed = 0ULL;
    uint64_t gdn_snap_pinned = 0ULL;
    uint64_t arena_avail_with_park = 0ULL;
    uint64_t vram_available = 0ULL;
};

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
    res.pinned_total_bytes = p.pinned_embed + p.gdn_snap_pinned + ps.pinned_staging_bytes;
    res.vram_mmu_bytes = pinned_mmu_vram_overhead_bytes(res.pinned_total_bytes);
    res.driver_ram_bytes = pinned_driver_ram_overhead_bytes(res.pinned_total_bytes);

    res.vram_total_required = p.vram_weights + res.vram_kv_bytes + p.vram_gdn +
                              p.budget.vram_reserved_runtime_overhead_bytes + res.vram_mmu_bytes;
    res.vram_deficit = sat_sub_u64(res.vram_total_required, p.vram_available);
    res.vram_ok = (res.vram_deficit == 0ULL);

    res.persistent_ok = (p.budget.persistent_scratch_capacity_bytes == 0ULL) ||
                        ((p.budget.persistent_scratch_used_bytes + res.persistent_scratch_bytes) <=
                         p.budget.persistent_scratch_capacity_bytes);

    if (p.budget.host_pinned_budget_bytes > 0ULL) {
        const uint64_t total_pinned =
            p.budget.host_pinned_used_bytes + res.pinned_total_bytes + res.driver_ram_bytes;
        res.pinned_deficit = sat_sub_u64(total_pinned, p.budget.host_pinned_budget_bytes);
    }
    res.pinned_ok = (res.pinned_deficit == 0ULL);

    if (p.budget.host_ram_available_bytes > 0ULL) {
        const uint64_t total_host = p.budget.host_ram_used_by_models_bytes +
                                    res.pinned_total_bytes + res.driver_ram_bytes +
                                    p.spec.host_ram_bytes;
        res.ram_deficit = sat_sub_u64(total_host, p.budget.host_ram_available_bytes);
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

    // 1. O(1) persistent VA_Scratch upper bound.
    uint32_t ctx_scratch = native_ctx;
    if (p.budget.persistent_scratch_capacity_bytes > 0ULL) {
        const uint64_t avail_pers =
            sat_sub_u64(p.budget.persistent_scratch_capacity_bytes,
                        p.budget.persistent_scratch_used_bytes + ps1.persistent_fixed_bytes);
        const uint64_t rope_bytes_per_hi_row =
            static_cast<uint64_t>(ps1.swa_rotary_pairs + ps1.global_rotary_pairs) * 2ULL *
            sizeof(float);
        const uint64_t global_tbl_bytes_per_blk =
            (!p.spec.stateless_readout && p.kv_geom.global.active)
                ? (static_cast<uint64_t>(p.kv_geom.global.num_layers) * p.max_batch *
                   sizeof(uint32_t))
                : 0ULL;
        const double rate =
            (static_cast<double>(rope_bytes_per_hi_row) / static_cast<double>(kRopeLoEntries)) +
            ((global_tbl_bytes_per_blk > 0ULL && p.kv_geom.global.block_tokens > 0U)
                 ? (static_cast<double>(global_tbl_bytes_per_blk) /
                    static_cast<double>(p.kv_geom.global.block_tokens))
                 : 0.0);
        if (rate > 0.0) {
            const auto est =
                static_cast<uint64_t>(std::floor(static_cast<double>(avail_pers) / rate));
            ctx_scratch = static_cast<uint32_t>(std::clamp<uint64_t>(est, 1ULL, native_ctx));
        }
    }

    // 2. O(1) host pinned / host RAM upper bound (only stage_layout_.global_tables grows with ctx).
    uint32_t ctx_host = native_ctx;
    if (!p.spec.stateless_readout && p.kv_geom.global.active &&
        p.kv_geom.global.block_tokens > 0U) {
        uint64_t max_stage_bytes = std::numeric_limits<uint64_t>::max();
        const uint64_t base_pinned = p.pinned_embed + p.gdn_snap_pinned + ps1.pinned_fixed_bytes;
        if (p.budget.host_pinned_budget_bytes > 0ULL) {
            const uint64_t pinned_rem =
                sat_sub_u64(p.budget.host_pinned_budget_bytes, p.budget.host_pinned_used_bytes);
            // Invert total + ceil(total/36) <= pinned_rem -> total <= floor(pinned_rem * 36 / 37).
            const uint64_t max_total_pinned =
                (pinned_rem / 37ULL) * 36ULL + (((pinned_rem % 37ULL) * 36ULL) / 37ULL);
            max_stage_bytes = std::min(max_stage_bytes, sat_sub_u64(max_total_pinned, base_pinned));
        }
        if (p.budget.host_ram_available_bytes > 0ULL) {
            const uint64_t ram_rem =
                sat_sub_u64(p.budget.host_ram_available_bytes,
                            p.budget.host_ram_used_by_models_bytes + p.spec.host_ram_bytes);
            const uint64_t max_total_pinned =
                (ram_rem / 37ULL) * 36ULL + (((ram_rem % 37ULL) * 36ULL) / 37ULL);
            max_stage_bytes = std::min(max_stage_bytes, sat_sub_u64(max_total_pinned, base_pinned));
        }
        if (max_stage_bytes < std::numeric_limits<uint64_t>::max()) {
            const uint64_t global_tbl_avail = sat_sub_u64(max_stage_bytes, ps1.stage_fixed_bytes);
            const uint64_t bytes_per_blk =
                static_cast<uint64_t>(p.kv_geom.global.num_layers) * p.max_batch * sizeof(uint32_t);
            const uint64_t max_blks =
                (bytes_per_blk > 0ULL) ? (global_tbl_avail / bytes_per_blk) : 0ULL;
            uint64_t max_toks = 0ULL;
            if (checked_mul_u64(max_blks, p.kv_geom.global.block_tokens, max_toks)) {
                ctx_host = static_cast<uint32_t>(std::clamp<uint64_t>(max_toks, 1ULL, native_ctx));
            }
        }
    }

    // 3. O(1) VRAM KV upper bound (Regime A: ctx >= swa_ring_cap; Regime B: ctx < swa_ring_cap).
    uint32_t ctx_vram = native_ctx;
    if (p.spec.has_kv_cache()) {
        const EvalContextCheck check1 = evaluate_active_at_ctx(p, 1U);
        const uint64_t kv_vram_avail = sat_sub_u64(
            p.arena_avail_with_park, p.vram_weights + p.vram_gdn + check1.vram_mmu_bytes);
        const uint64_t total_kv_pages = kv_vram_avail / kVmmPageBytes;

        const bool has_swa_ring = p.kv_geom.swa.active && p.kv_geom.swa.ring_capacity_tokens > 0U &&
                                  p.kv_geom.swa.ring_capacity_tokens < native_ctx;

        if (!has_swa_ring ||
            evaluate_active_at_ctx(p, p.kv_geom.swa.ring_capacity_tokens).vram_ok) {
            // Regime A: SWA is saturated at ring_capacity_tokens (or absent).
            const uint64_t swa_fixed_pages =
                p.kv_geom.swa.active
                    ? group_bounded_kv_pages(p.kv_geom.swa,
                                             has_swa_ring ? p.kv_geom.swa.ring_capacity_tokens
                                                          : native_ctx,
                                             p.max_batch, p.prefix_cache, p.kv_geom.va_max_pages)
                    : 0ULL;
            if (p.kv_geom.global.active) {
                const uint64_t global_pages_avail = sat_sub_u64(total_kv_pages, swa_fixed_pages);
                ctx_vram = max_ctx_for_group_pages(p.kv_geom.global, global_pages_avail,
                                                   p.max_batch, p.prefix_cache, native_ctx);
            } else if (p.kv_geom.swa.active && !has_swa_ring) {
                ctx_vram = max_ctx_for_group_pages(p.kv_geom.swa, total_kv_pages, p.max_batch,
                                                   p.prefix_cache, native_ctx);
            }
        } else {
            // Regime B: 1 <= ctx < swa_ring_capacity_tokens.
            const uint32_t ring_lim = p.kv_geom.swa.ring_capacity_tokens - 1U;
            if (!p.kv_geom.global.active) {
                ctx_vram = max_ctx_for_group_pages(p.kv_geom.swa, total_kv_pages, p.max_batch,
                                                   p.prefix_cache, ring_lim);
            } else {
                const uint64_t g_lo = group_bounded_kv_pages(
                    p.kv_geom.global, 1U, p.max_batch, p.prefix_cache, p.kv_geom.va_max_pages);
                const uint64_t g_hi =
                    group_bounded_kv_pages(p.kv_geom.global, ring_lim, p.max_batch, p.prefix_cache,
                                           p.kv_geom.va_max_pages);
                if (g_lo == g_hi) {
                    const uint64_t swa_avail = sat_sub_u64(total_kv_pages, g_lo);
                    ctx_vram = max_ctx_for_group_pages(p.kv_geom.swa, swa_avail, p.max_batch,
                                                       p.prefix_cache, ring_lim);
                } else {
                    const double swa_bpt =
                        (static_cast<double>(p.kv_geom.swa.num_layers) * p.max_batch *
                         kKvSubBlock64KiB * p.kv_geom.swa.block_ids_per_logical) /
                        static_cast<double>(p.kv_geom.swa.block_tokens);
                    const double glob_bpt =
                        (static_cast<double>(p.kv_geom.global.num_layers) * p.max_batch *
                         kKvSubBlock64KiB * p.kv_geom.global.block_ids_per_logical) /
                        static_cast<double>(p.kv_geom.global.block_tokens);
                    const double eff_bytes = static_cast<double>(total_kv_pages) *
                                             static_cast<double>(kVmmPageBytes) *
                                             (p.prefix_cache ? (8.0 / 9.0) : 1.0);
                    const auto est_c = static_cast<uint32_t>(std::clamp<uint64_t>(
                        static_cast<uint64_t>(eff_bytes / std::max(1.0, swa_bpt + glob_bpt)), 1ULL,
                        ring_lim));
                    const uint64_t g0 =
                        group_bounded_kv_pages(p.kv_geom.global, est_c, p.max_batch, p.prefix_cache,
                                               p.kv_geom.va_max_pages);
                    uint32_t best = 1U;
                    for (int delta = -2; delta <= 2; ++delta) {
                        const int64_t cand_g_i64 = static_cast<int64_t>(g0) + delta;
                        if (std::cmp_less(cand_g_i64, g_lo) || std::cmp_greater(cand_g_i64, g_hi)) {
                            continue;
                        }
                        const auto cand_g = static_cast<uint64_t>(cand_g_i64);
                        const uint32_t c_g = max_ctx_for_group_pages(
                            p.kv_geom.global, cand_g, p.max_batch, p.prefix_cache, ring_lim);
                        const uint32_t c_s = max_ctx_for_group_pages(
                            p.kv_geom.swa, sat_sub_u64(total_kv_pages, cand_g), p.max_batch,
                            p.prefix_cache, ring_lim);
                        const uint32_t cand = std::min(c_g, c_s);
                        if (cand > best && evaluate_active_at_ctx(p, cand).vram_ok) {
                            best = cand;
                        }
                    }
                    ctx_vram = best;
                }
            }
        }
    }

    uint32_t c = std::min({
        native_ctx,
        std::max(1U, ctx_vram),
        std::max(1U, ctx_scratch),
        std::max(1U, ctx_host),
    });

    // Exact boundary snap: step down across discrete alignment boundaries if slightly over, or up
    // to the exact highest feasible boundary (bounded O(1) discrete rounding adjustment).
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

[[nodiscard]] warp_feasibility_t
evaluate_feasibility_for_codec(const ModelFootprintSpec& spec, const BudgetSnapshot& budget,
                               uint32_t flags, uint32_t max_batch, uint32_t req_ctx,
                               uint32_t native_ctx, uint32_t max_chunk, uint32_t eval_mb,
                               warp_residency_t target_residency, warp_kv_codec_t resolved_codec,
                               warp_speculative_mode_t resolved_spec, uint64_t* out_swa_pages,
                               uint64_t* out_global_pages) noexcept {
    warp_feasibility_t out{};
    out.recommended_kv_codec = static_cast<uint32_t>(resolved_codec);
    out.recommended_profile =
        static_cast<uint32_t>(MemoryGovernorCore::resolve_profile(spec, budget, flags));
    out.recommended_max_batch = max_batch;
    out.recommended_residency = static_cast<uint32_t>(target_residency);
    out.vram_runtime_overhead_bytes = budget.vram_reserved_runtime_overhead_bytes;

    const uint64_t other_after_park = sat_sub_u64(budget.vram_occupied_by_other_models_bytes,
                                                  budget.vram_reclaimable_by_parking_bytes);
    const uint64_t arena_avail_no_park = sat_sub_u64(budget.vram_budget_for_arenas_bytes,
                                                     budget.vram_occupied_by_other_models_bytes);
    const uint64_t arena_avail_with_park =
        sat_sub_u64(budget.vram_budget_for_arenas_bytes, other_after_park);
    const uint64_t vram_avail_with_park =
        arena_avail_with_park + budget.vram_reserved_runtime_overhead_bytes;
    const uint64_t vram_avail_no_park =
        arena_avail_no_park + budget.vram_reserved_runtime_overhead_bytes;

    out.vram_available_bytes = vram_avail_with_park;

    const uint64_t weights_vram = spec.effective_vram_weights_bytes(flags);
    const uint64_t pinned_embed = spec.effective_pinned_embed_bytes(flags);

    if (target_residency == WARP_RESIDENCY_UNLOADED) {
        out.feasible = 1U;
        out.infeasible_reason = static_cast<uint32_t>(WARP_INFEASIBLE_NONE);
        out.max_achievable_context_tokens = native_ctx;
        out.recommended_context_tokens = std::min(req_ctx, native_ctx);
        if (out_swa_pages != nullptr) {
            *out_swa_pages = 0ULL;
        }
        if (out_global_pages != nullptr) {
            *out_global_pages = 0ULL;
        }
        return out;
    }

    const bool ctx_exceeds_native = (req_ctx > native_ctx);
    const uint32_t eval_ctx = std::min(req_ctx, native_ctx);

    if (target_residency == WARP_RESIDENCY_RAM_PARKED) {
        const ModelKvGeometry kv_geom =
            build_model_kv_geometry(spec, max_chunk, resolved_codec, budget.vram_usable_bytes);
        const PersistentAndStagingSizes ps =
            compute_persistent_and_staging(spec, kv_geom, max_batch, eval_ctx, max_chunk, eval_mb);
        const uint64_t pinned_total = pinned_embed + ps.pinned_staging_bytes;

        // Unregistered HostMlocked parking incurs 0 B VRAM MMU and 0 B pinned/36 kernel RAM.
        // Match HostPinnedBudgetTracker::reserve_mlocked() all-or-nothing mlock soft degradation:
        // lock the full weight block only if rlimit_memlock_remaining_bytes >= weights_vram;
        // otherwise degrade cleanly to unlocked host RAM (0 B mlocked, full weights_vram in RAM).
        const bool can_mlock =
            (weights_vram > 0ULL) && (weights_vram <= budget.rlimit_memlock_remaining_bytes);
        out.vram_weights_bytes = 0ULL;
        out.vram_kv_budget_bytes = 0ULL;
        out.vram_gdn_bytes = 0ULL;
        out.pinned_ram_bytes = pinned_total;
        out.vram_mmu_overhead_bytes = pinned_mmu_vram_overhead_bytes(pinned_total);
        out.pinned_driver_ram_overhead_bytes = pinned_driver_ram_overhead_bytes(pinned_total);
        out.host_mlocked_bytes = can_mlock ? weights_vram : 0ULL;
        out.host_ram_bytes = spec.host_ram_bytes + (can_mlock ? 0ULL : weights_vram);
        out.vram_total_required_bytes =
            budget.vram_reserved_runtime_overhead_bytes + out.vram_mmu_overhead_bytes;
        out.vram_deficit_bytes = sat_sub_u64(out.vram_total_required_bytes, vram_avail_with_park);

        const bool persistent_ok =
            (budget.persistent_scratch_capacity_bytes == 0ULL) ||
            ((budget.persistent_scratch_used_bytes + ps.persistent_scratch_bytes) <=
             budget.persistent_scratch_capacity_bytes);

        uint64_t pinned_deficit = 0ULL;
        if (budget.host_pinned_budget_bytes > 0ULL) {
            const uint64_t need_pinned = budget.host_pinned_used_bytes + out.pinned_ram_bytes +
                                         out.pinned_driver_ram_overhead_bytes;
            pinned_deficit = sat_sub_u64(need_pinned, budget.host_pinned_budget_bytes);
        }
        uint64_t ram_deficit = 0ULL;
        if (budget.host_ram_available_bytes > 0ULL) {
            const uint64_t need_ram = budget.host_ram_used_by_models_bytes + out.pinned_ram_bytes +
                                      out.pinned_driver_ram_overhead_bytes +
                                      out.host_mlocked_bytes + out.host_ram_bytes;
            ram_deficit = sat_sub_u64(need_ram, budget.host_ram_available_bytes);
        }
        out.ram_deficit_bytes = std::max(pinned_deficit, ram_deficit);
        out.max_achievable_context_tokens = native_ctx;
        out.recommended_context_tokens = eval_ctx;

        if (ctx_exceeds_native) {
            out.feasible = 0U;
            out.infeasible_reason = static_cast<uint32_t>(WARP_INFEASIBLE_CONTEXT_EXCEEDS_NATIVE);
        } else if (!persistent_ok) {
            out.feasible = 0U;
            out.infeasible_reason = static_cast<uint32_t>(WARP_INFEASIBLE_PERSISTENT_SCRATCH);
            out.recommended_residency = static_cast<uint32_t>(WARP_RESIDENCY_UNLOADED);
        } else if (out.vram_deficit_bytes > 0ULL) {
            out.feasible = 0U;
            out.infeasible_reason = static_cast<uint32_t>(WARP_INFEASIBLE_VRAM_BUDGET);
            out.recommended_residency = static_cast<uint32_t>(WARP_RESIDENCY_UNLOADED);
        } else if (pinned_deficit > 0ULL) {
            out.feasible = 0U;
            out.infeasible_reason = static_cast<uint32_t>(WARP_INFEASIBLE_HOST_PINNED_BUDGET);
            out.recommended_residency = static_cast<uint32_t>(WARP_RESIDENCY_UNLOADED);
        } else if (ram_deficit > 0ULL) {
            out.feasible = 0U;
            out.infeasible_reason = static_cast<uint32_t>(WARP_INFEASIBLE_HOST_RAM_BUDGET);
            out.recommended_residency = static_cast<uint32_t>(WARP_RESIDENCY_UNLOADED);
        } else {
            out.feasible = 1U;
            out.infeasible_reason = static_cast<uint32_t>(WARP_INFEASIBLE_NONE);
        }
        if (out_swa_pages != nullptr) {
            *out_swa_pages = 0ULL;
        }
        if (out_global_pages != nullptr) {
            *out_global_pages = 0ULL;
        }
        return out;
    }

    const bool prefix_cache = (flags & WARP_MODEL_FLAG_DISABLE_PREFIX_CACHE) == 0U;
    const ModelKvGeometry kv_geom =
        build_model_kv_geometry(spec, max_chunk, resolved_codec, budget.vram_usable_bytes);

    uint64_t gdn_vram = 0ULL;
    uint64_t gdn_snap_pinned = 0ULL;
    if (spec.has_gdn_state()) {
        const gdn::GdnConfig gdn_cfg = make_gdn_config(spec);
        const int spec_steps =
            (resolved_spec == WARP_SPECULATIVE_DISABLED) ? 0 : gdn::kGdnMaxSpecWindow;
        gdn_vram = gdn::gdn_vram_bytes(static_cast<int>(spec.gdn_layers),
                                       static_cast<int>(max_batch), spec_steps, gdn_cfg);
        if (prefix_cache) {
            gdn_snap_pinned = gdn::gdn_snapshot_pinned_bytes(static_cast<int>(spec.gdn_layers),
                                                             static_cast<int>(max_batch), gdn_cfg);
        }
    }

    const ActiveEvalParams params{
        .spec = spec,
        .budget = budget,
        .kv_geom = kv_geom,
        .max_batch = max_batch,
        .max_chunk_tokens = max_chunk,
        .eval_lm_head_micro_batch = eval_mb,
        .prefix_cache = prefix_cache,
        .vram_weights = weights_vram,
        .vram_gdn = gdn_vram,
        .pinned_embed = pinned_embed,
        .gdn_snap_pinned = gdn_snap_pinned,
        .arena_avail_with_park = arena_avail_with_park,
        .vram_available = vram_avail_with_park,
    };

    const EvalContextCheck req_eval = evaluate_active_at_ctx(params, eval_ctx);

    out.vram_weights_bytes = weights_vram;
    out.vram_kv_budget_bytes = req_eval.vram_kv_bytes;
    out.vram_gdn_bytes = gdn_vram;
    out.vram_mmu_overhead_bytes = req_eval.vram_mmu_bytes;
    out.vram_total_required_bytes = req_eval.vram_total_required;
    out.vram_deficit_bytes = req_eval.vram_deficit;
    out.pinned_ram_bytes = req_eval.pinned_total_bytes;
    out.pinned_driver_ram_overhead_bytes = req_eval.driver_ram_bytes;
    out.host_mlocked_bytes = 0ULL;
    out.host_ram_bytes = spec.host_ram_bytes;
    out.ram_deficit_bytes = std::max(req_eval.pinned_deficit, req_eval.ram_deficit);

    if (out_swa_pages != nullptr) {
        *out_swa_pages = req_eval.swa_pages;
    }
    if (out_global_pages != nullptr) {
        *out_global_pages = req_eval.global_pages;
    }

    out.max_achievable_context_tokens =
        kv_geom.valid ? solve_max_ctx_analytical(params, native_ctx) : 0U;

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

    if (req_eval.vram_total_required > vram_avail_no_park &&
        budget.vram_reclaimable_by_parking_bytes > 0ULL) {
        out.models_to_park_count = 1U;
    }

    if (out.feasible != 0U) {
        out.recommended_context_tokens = req_ctx;
        out.recommended_max_batch = max_batch;
        out.recommended_residency = static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE);
        return out;
    }

    if (out.max_achievable_context_tokens > 0U) {
        out.recommended_context_tokens = std::min(req_ctx, out.max_achievable_context_tokens);
        out.recommended_max_batch = max_batch;
        out.recommended_residency = static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE);
        return out;
    }

    // Check if lowering max_batch to 1 makes VRAM_ACTIVE feasible.
    if (max_batch > 1U && kv_geom.valid) {
        ActiveEvalParams b1_params = params;
        b1_params.max_batch = 1U;
        if (spec.has_gdn_state()) {
            const gdn::GdnConfig gdn_cfg = make_gdn_config(spec);
            const int spec_steps =
                (resolved_spec == WARP_SPECULATIVE_DISABLED) ? 0 : gdn::kGdnMaxSpecWindow;
            b1_params.vram_gdn =
                gdn::gdn_vram_bytes(static_cast<int>(spec.gdn_layers), 1, spec_steps, gdn_cfg);
            b1_params.gdn_snap_pinned =
                prefix_cache
                    ? gdn::gdn_snapshot_pinned_bytes(static_cast<int>(spec.gdn_layers), 1, gdn_cfg)
                    : 0ULL;
        }
        if (const uint32_t b1_ctx = solve_max_ctx_analytical(b1_params, native_ctx); b1_ctx > 0U) {
            out.recommended_max_batch = 1U;
            out.recommended_context_tokens = std::min(req_ctx, b1_ctx);
            out.recommended_residency = static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE);
            return out;
        }
    }

    // Recommend RAM_PARKED if weights fit in host RAM, otherwise UNLOADED.
    const uint64_t park_ram_need = budget.host_ram_used_by_models_bytes + weights_vram +
                                   pinned_embed + pinned_driver_ram_overhead_bytes(pinned_embed) +
                                   spec.host_ram_bytes;
    const bool fits_parked = (budget.host_ram_available_bytes == 0ULL) ||
                             (park_ram_need <= budget.host_ram_available_bytes);
    out.recommended_context_tokens = 0U;
    out.recommended_residency =
        static_cast<uint32_t>(fits_parked ? WARP_RESIDENCY_RAM_PARKED : WARP_RESIDENCY_UNLOADED);
    return out;
}

} // namespace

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
    out.swa_layers = spec.swa_layers;
    out.global_layers = spec.global_layers;
    out.swa_kv_heads = spec.swa_kv_heads;
    out.swa_head_dim = spec.swa_head_dim;
    out.swa_window_size = spec.swa_window_size;
    out.swa_rotary_pairs = spec.swa_rotary_pairs;
    out.global_kv_heads = spec.global_kv_heads;
    out.global_head_dim = spec.global_head_dim;
    out.global_k_eq_v = (spec.global_k_eq_v != 0U);
    out.global_rotary_pairs = spec.global_rotary_pairs;
    out.gdn_layers = spec.gdn_layers;
    out.gdn_v_heads = spec.gdn_v_heads;
    out.gdn_k_heads = spec.gdn_k_heads;
    out.gdn_head_dim = spec.gdn_head_dim;
    out.gdn_conv_kernel = spec.gdn_conv_kernel;
    out.stateless_readout = (spec.stateless_readout != 0U);
    out.uses_quantized_scales = (spec.stateless_readout & kStatelessQuantizedScalesBit) != 0U;
    out.default_max_batch = spec.default_max_batch;
    out.vram_weights_bytes = spec.vram_weights_bytes;
    out.vram_weights_tied_bf16_bytes = spec.vram_weights_tied_bf16_bytes;
    out.pinned_embed_bytes = spec.pinned_embed_bytes;
    out.host_ram_bytes = spec.host_ram_bytes;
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
    out.swa_layers = swa_layers;
    out.global_layers = global_layers;
    out.swa_kv_heads = swa_kv_heads;
    out.swa_head_dim = swa_head_dim;
    out.swa_window_size = swa_window_size;
    out.swa_rotary_pairs = swa_rotary_pairs;
    out.global_kv_heads = global_kv_heads;
    out.global_head_dim = global_head_dim;
    out.global_k_eq_v = global_k_eq_v ? 1U : 0U;
    out.global_rotary_pairs = global_rotary_pairs;
    out.gdn_layers = gdn_layers;
    out.gdn_v_heads = gdn_v_heads;
    out.gdn_k_heads = gdn_k_heads;
    out.gdn_head_dim = gdn_head_dim;
    out.gdn_conv_kernel = gdn_conv_kernel;
    out.stateless_readout =
        (stateless_readout ? kStatelessReadoutBit : 0U) |
        ((stateless_readout && uses_quantized_scales) ? kStatelessQuantizedScalesBit : 0U);
    out.default_max_batch = default_max_batch;
    out.vram_weights_bytes = vram_weights_bytes;
    out.vram_weights_tied_bf16_bytes = vram_weights_tied_bf16_bytes;
    out.pinned_embed_bytes = pinned_embed_bytes;
    out.host_ram_bytes = host_ram_bytes;
    return out;
}

uint64_t ModelFootprintSpec::effective_vram_weights_bytes(uint32_t model_flags) const noexcept {
    if ((model_flags & WARP_MODEL_FLAG_FORCE_TIED_BF16_LM_HEAD) != 0U) {
        if (vram_weights_tied_bf16_bytes > 0ULL) {
            return vram_weights_tied_bf16_bytes;
        }
        if (!stateless_readout && pinned_embed_bytes > 0ULL && vram_weights_bytes > 0ULL) {
            return align_up_u64(vram_weights_bytes, kVmmPageBytes) +
                   align_up_u64(pinned_embed_bytes, kVmmPageBytes);
        }
    }
    return vram_weights_bytes;
}

uint64_t ModelFootprintSpec::effective_pinned_embed_bytes(uint32_t model_flags) const noexcept {
    if ((model_flags & WARP_MODEL_FLAG_FORCE_TIED_BF16_LM_HEAD) != 0U && !stateless_readout &&
        (vram_weights_tied_bf16_bytes > 0ULL || pinned_embed_bytes > 0ULL)) {
        return 0ULL;
    }
    return pinned_embed_bytes;
}

Result<ModelFootprintSpec> ModelFootprintSpec::from_warp_meta_json(uint32_t arch_id,
                                                                   std::string_view meta_json,
                                                                   uint64_t weights_section_bytes,
                                                                   uint64_t embed_section_bytes,
                                                                   uint64_t lm_head_section_bytes) {
    return parse_warp_meta_impl(arch_id, meta_json, weights_section_bytes, embed_section_bytes,
                                lm_head_section_bytes, 0ULL);
}

Result<ModelFootprintSpec> ModelFootprintSpec::from_path(const std::filesystem::path& path) {
    if (path.empty()) {
        return Result<ModelFootprintSpec>::failure("model path is empty");
    }
    std::error_code ec;
    if (!std::filesystem::exists(path, ec) || ec) {
        return Result<ModelFootprintSpec>::failure("model path does not exist: " + path.string());
    }

    if (std::filesystem::is_regular_file(path, ec) && !ec) {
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
        return parse_warp_meta_impl(
            wf.header().arch_id, *meta_res.value, (dense_sec != nullptr) ? dense_sec->size : 0ULL,
            (emb_sec != nullptr) ? emb_sec->size : 0ULL, (lm_sec != nullptr) ? lm_sec->size : 0ULL,
            (ro_sec != nullptr) ? ro_sec->size : 0ULL);
    }

    if (!std::filesystem::is_directory(path, ec) || ec) {
        return Result<ModelFootprintSpec>::failure(
            "model path is neither a regular file nor a directory: " + path.string());
    }

    const std::filesystem::path cfg_path = path / "config.json";
    const auto cfg_text = read_small_regular_file(cfg_path);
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
    const SafetensorsCheckpoint& ckpt = *ckpt_res.value;

    ModelFootprintSpec spec{};
    if (const auto mt = hf_cfg.find("model_type"); mt != hf_cfg.end() && mt->is_string()) {
        spec.arch_id = arch_id_from_string(mt->get<std::string_view>());
    }
    if (spec.arch_id == 0U && hf_cfg.contains("text_config") && hf_cfg["text_config"].is_object()) {
        if (const auto mt = hf_cfg["text_config"].find("model_type");
            mt != hf_cfg["text_config"].end() && mt->is_string()) {
            spec.arch_id = arch_id_from_string(mt->get<std::string_view>());
        }
    }

    bool tie_word_embeddings = false;
    parse_text_config_geometry(hf_cfg, spec, tie_word_embeddings);
    spec.kv_codec_mask = effective_kv_codec_mask(spec);
    spec.supported_speculative_mask = WARP_SPEC_MASK_NONE;

    const std::filesystem::path readout_path = path / "readout.safetensors";
    const std::filesystem::path decision_path = path / "decision_config.json";
    uint64_t readout_bytes = 0ULL;
    if (std::filesystem::is_regular_file(readout_path, ec) && !ec &&
        std::filesystem::is_regular_file(decision_path, ec) && !ec) {
        spec.stateless_readout = true;
        spec.pipeline_kind = WARP_PIPELINE_A;
        spec.default_priority = WARP_MODEL_PRIORITY_P0_SYSTEM1;
        auto ro_file = SafetensorsFile::open(readout_path);
        if (!ro_file.ok()) {
            return Result<ModelFootprintSpec>::failure(std::move(ro_file.error));
        }
        const TensorInfo* ro_info = ro_file.value->find("weight");
        if (ro_info == nullptr) {
            ro_info = ro_file.value->find("readout.weight");
        }
        if (ro_info != nullptr) {
            readout_bytes = ro_info->nbytes;
        }
    } else {
        spec.pipeline_kind = WARP_PIPELINE_A;
        spec.default_priority = WARP_MODEL_PRIORITY_P1;
    }
    spec.default_max_batch = spec.stateless_readout ? 1U : 4U;

    uint64_t vram_running = 0ULL;
    uint64_t embed_bytes = 0ULL;
    for (const std::string& name : ckpt.tensor_names()) {
        if (is_visual_or_mtp_tensor(name)) {
            continue;
        }
        if (spec.stateless_readout && is_lm_head_tensor(name)) {
            continue;
        }
        const TensorInfo* info = ckpt.find(name);
        if (info == nullptr) {
            continue;
        }
        if (is_embed_tokens_tensor(name)) {
            embed_bytes += info->nbytes;
            continue;
        }
        vram_running = round_up_u64(vram_running, kWarpPlaneAlign);
        if (!checked_add_u64(vram_running, info->nbytes, vram_running)) {
            return Result<ModelFootprintSpec>::failure("overflow summing Safetensors VRAM bytes");
        }
    }

    if (readout_bytes > 0ULL) {
        vram_running = round_up_u64(vram_running, kWarpPlaneAlign);
        if (!checked_add_u64(vram_running, readout_bytes, vram_running)) {
            return Result<ModelFootprintSpec>::failure("overflow adding readout bytes");
        }
    }

    spec.vram_weights_bytes =
        (vram_running > 0ULL) ? round_up_u64(vram_running, kVmmPageBytes) : 0ULL;
    spec.pinned_embed_bytes = (embed_bytes > 0ULL) ? align_up_u64(embed_bytes, kPageAlign4K) : 0ULL;
    if (!spec.stateless_readout && tie_word_embeddings && embed_bytes > 0ULL) {
        spec.vram_weights_tied_bf16_bytes =
            spec.vram_weights_bytes + round_up_u64(embed_bytes, kVmmPageBytes);
    }

    return Result<ModelFootprintSpec>::success(spec);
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
    snap.host_pinned_budget_bytes = prober.max_pinned_ram_budget_bytes;
    snap.host_ram_available_bytes = std::max(net_host_avail, prober.max_pinned_ram_budget_bytes);
    snap.rlimit_memlock_remaining_bytes = prober.rlimit_memlock_remaining_bytes;
    snap.persistent_scratch_capacity_bytes = kDefaultPersistentScratchBytes;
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
    const uint64_t default_tier_cublaslt_alloc = tier.green_ctx_enabled
                                                     ? (tier.cublaslt_workspaces_bytes / 2ULL)
                                                     : tier.cublaslt_workspaces_bytes;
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
    snap.host_pinned_budget_bytes = host.max_pinned_ram_budget_bytes;
    snap.host_ram_available_bytes = std::max(net_host_avail, host.max_pinned_ram_budget_bytes);
    snap.rlimit_memlock_remaining_bytes = host.rlimit_memlock_remaining_bytes;
    snap.persistent_scratch_capacity_bytes = kDefaultPersistentScratchBytes;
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
    snap.host_pinned_budget_bytes = c_budget.host_pinned_budget_bytes;
    snap.host_pinned_used_bytes = c_budget.host_pinned_used_bytes;
    snap.host_ram_available_bytes = c_budget.host_ram_available_bytes;
    snap.host_ram_used_by_models_bytes = c_budget.host_ram_used_by_models_bytes;
    snap.rlimit_memlock_remaining_bytes = c_budget.rlimit_memlock_remaining_bytes;
    snap.persistent_scratch_capacity_bytes = (c_budget.persistent_scratch_capacity_bytes > 0ULL)
                                                 ? c_budget.persistent_scratch_capacity_bytes
                                                 : kDefaultPersistentScratchBytes;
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
    out.host_pinned_budget_bytes = host_pinned_budget_bytes;
    out.host_pinned_used_bytes = host_pinned_used_bytes;
    out.host_ram_available_bytes = host_ram_available_bytes;
    out.host_ram_used_by_models_bytes = host_ram_used_by_models_bytes;
    out.rlimit_memlock_remaining_bytes = rlimit_memlock_remaining_bytes;
    out.persistent_scratch_capacity_bytes = persistent_scratch_capacity_bytes;
    out.persistent_scratch_used_bytes = persistent_scratch_used_bytes;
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
                                                   uint32_t model_flags) noexcept {
    const uint64_t weights = spec.effective_vram_weights_bytes(model_flags);
    const uint64_t pinned_embed = spec.effective_pinned_embed_bytes(model_flags);
    const uint64_t mmu = pinned_mmu_vram_overhead_bytes(pinned_embed);
    uint64_t gdn_bytes = 0ULL;
    if (spec.has_gdn_state()) {
        const gdn::GdnConfig gdn_cfg = make_gdn_config(spec);
        gdn_bytes =
            gdn::gdn_vram_bytes(static_cast<int>(spec.gdn_layers),
                                static_cast<int>(std::max(1U, spec.default_max_batch)), 0, gdn_cfg);
    }
    const uint64_t min_kv_cushion = spec.has_kv_cache() ? kGiB : 0ULL;

    uint64_t required = 0ULL;
    if (!checked_add_u64(weights, gdn_bytes, required) ||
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

    const uint32_t flags = (req_cfg != nullptr) ? req_cfg->flags : WARP_MODEL_FLAG_NONE;
    const uint32_t default_batch =
        spec.stateless_readout ? 1U : std::max(1U, spec.default_max_batch);
    const uint32_t max_batch =
        (req_cfg != nullptr && req_cfg->max_batch > 0U) ? req_cfg->max_batch : default_batch;
    const uint32_t native_ctx =
        (spec.native_context_tokens > 0U) ? spec.native_context_tokens : kDefaultMaxContextTokens;
    const uint32_t req_ctx = (req_cfg != nullptr && req_cfg->max_context_tokens > 0U)
                                 ? req_cfg->max_context_tokens
                                 : std::min(kDefaultMaxContextTokens, native_ctx);
    const uint32_t max_chunk = (req_cfg != nullptr && req_cfg->max_chunk_tokens > 0U)
                                   ? req_cfg->max_chunk_tokens
                                   : kDefaultMaxChunkTokens;
    const uint32_t eval_mb = (req_cfg != nullptr && req_cfg->eval_lm_head_micro_batch > 0U)
                                 ? req_cfg->eval_lm_head_micro_batch
                                 : kDefaultEvalLmHeadMicroBatch;
    const uint32_t req_codec =
        (req_cfg != nullptr) ? req_cfg->kv_codec : static_cast<uint32_t>(WARP_KV_CODEC_AUTO);
    const uint32_t req_spec =
        (req_cfg != nullptr) ? req_cfg->speculative : static_cast<uint32_t>(WARP_SPECULATIVE_AUTO);

    warp_residency_t target_residency = WARP_RESIDENCY_VRAM_ACTIVE;
    if (req_cfg != nullptr) {
        if (req_cfg->target_residency == static_cast<uint32_t>(WARP_TARGET_RESIDENCY_RAM_PARKED)) {
            target_residency = WARP_RESIDENCY_RAM_PARKED;
        } else if (req_cfg->target_residency ==
                   static_cast<uint32_t>(WARP_TARGET_RESIDENCY_UNLOADED)) {
            target_residency = WARP_RESIDENCY_UNLOADED;
        }
    }

    const uint32_t mask = effective_kv_codec_mask(spec);
    const Result<warp_kv_codec_t> codec_res = validate_kv_codec(spec, req_codec);
    if (!codec_res.ok()) {
        warp_feasibility_t out{};
        out.feasible = 0U;
        out.infeasible_reason = static_cast<uint32_t>(WARP_INFEASIBLE_UNSUPPORTED_KV_CODEC);
        out.recommended_kv_codec = static_cast<uint32_t>(default_codec_for_mask(mask));
        out.recommended_profile = static_cast<uint32_t>(resolve_profile(spec, budget, flags));
        out.recommended_max_batch = max_batch;
        out.recommended_residency = static_cast<uint32_t>(target_residency);
        out.vram_weights_bytes = spec.effective_vram_weights_bytes(flags);
        out.vram_runtime_overhead_bytes = budget.vram_reserved_runtime_overhead_bytes;
        const uint64_t other_after_park = sat_sub_u64(budget.vram_occupied_by_other_models_bytes,
                                                      budget.vram_reclaimable_by_parking_bytes);
        out.vram_available_bytes =
            sat_sub_u64(budget.vram_budget_for_arenas_bytes, other_after_park) +
            budget.vram_reserved_runtime_overhead_bytes;
        out.pinned_ram_bytes = spec.effective_pinned_embed_bytes(flags);
        out.vram_mmu_overhead_bytes = pinned_mmu_vram_overhead_bytes(out.pinned_ram_bytes);
        out.pinned_driver_ram_overhead_bytes =
            pinned_driver_ram_overhead_bytes(out.pinned_ram_bytes);
        out.host_ram_bytes = spec.host_ram_bytes;
        return out;
    }

    const Result<warp_speculative_mode_t> spec_res = validate_speculative(spec, req_spec);
    if (!spec_res.ok()) {
        warp_feasibility_t out{};
        out.feasible = 0U;
        out.infeasible_reason = static_cast<uint32_t>(WARP_INFEASIBLE_UNSUPPORTED_SPECULATIVE);
        out.recommended_kv_codec = static_cast<uint32_t>(*codec_res.value);
        out.recommended_profile = static_cast<uint32_t>(resolve_profile(spec, budget, flags));
        out.recommended_max_batch = max_batch;
        out.recommended_residency = static_cast<uint32_t>(target_residency);
        out.vram_weights_bytes = spec.effective_vram_weights_bytes(flags);
        out.vram_runtime_overhead_bytes = budget.vram_reserved_runtime_overhead_bytes;
        const uint64_t other_after_park = sat_sub_u64(budget.vram_occupied_by_other_models_bytes,
                                                      budget.vram_reclaimable_by_parking_bytes);
        out.vram_available_bytes =
            sat_sub_u64(budget.vram_budget_for_arenas_bytes, other_after_park) +
            budget.vram_reserved_runtime_overhead_bytes;
        out.pinned_ram_bytes = spec.effective_pinned_embed_bytes(flags);
        out.vram_mmu_overhead_bytes = pinned_mmu_vram_overhead_bytes(out.pinned_ram_bytes);
        out.pinned_driver_ram_overhead_bytes =
            pinned_driver_ram_overhead_bytes(out.pinned_ram_bytes);
        out.host_ram_bytes = spec.host_ram_bytes;
        return out;
    }

    uint64_t swa_pages = 0ULL;
    uint64_t global_pages = 0ULL;
    warp_feasibility_t primary = evaluate_feasibility_for_codec(
        spec, budget, flags, max_batch, req_ctx, native_ctx, max_chunk, eval_mb, target_residency,
        *codec_res.value, *spec_res.value, &swa_pages, &global_pages);

    // When AUTO resolves to INT8 on a dual INT8+NVFP4 architecture and VRAM is tight, automatically
    // fall through to NVFP4_FWHT256 if NVFP4 makes the request feasible or achieves more context.
    if (req_codec == static_cast<uint32_t>(WARP_KV_CODEC_AUTO) &&
        *codec_res.value == WARP_KV_CODEC_INT8 && (mask & WARP_KV_CODEC_MASK_NVFP4_FWHT256) != 0U &&
        primary.feasible == 0U &&
        primary.infeasible_reason == static_cast<uint32_t>(WARP_INFEASIBLE_VRAM_BUDGET)) {
        uint64_t fp4_swa = 0ULL;
        uint64_t fp4_global = 0ULL;
        const warp_feasibility_t fp4 = evaluate_feasibility_for_codec(
            spec, budget, flags, max_batch, req_ctx, native_ctx, max_chunk, eval_mb,
            target_residency, WARP_KV_CODEC_NVFP4_FWHT256, *spec_res.value, &fp4_swa, &fp4_global);
        if (fp4.feasible != 0U ||
            fp4.max_achievable_context_tokens > primary.max_achievable_context_tokens) {
            primary = fp4;
            swa_pages = fp4_swa;
            global_pages = fp4_global;
        }
    }

    if (out_swa_pages != nullptr) {
        *out_swa_pages = swa_pages;
    }
    if (out_global_pages != nullptr) {
        *out_global_pages = global_pages;
    }
    return primary;
}

} // namespace warp::core
