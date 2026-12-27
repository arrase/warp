#include "gemma4_mtp_weights.hpp"

#include "warp/checked_math.hpp"
#include "warp/warp_loader.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <memory>
#include <new>
#include <nlohmann/json.hpp>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace warp::speculative::mtp {
namespace {

inline constexpr std::string_view kSectionDrafterMtp = "drafter/mtp";

[[nodiscard]] bool read_pos_int(const nlohmann::json& obj, std::string_view key, int& out) {
    const auto it = obj.find(key);
    if (it == obj.end() || !it->is_number_integer()) {
        return false;
    }
    const int64_t v = it->get<int64_t>();
    if (v <= 0LL || v > static_cast<int64_t>(std::numeric_limits<int>::max())) {
        return false;
    }
    out = static_cast<int>(v);
    return true;
}

[[nodiscard]] bool read_nonneg_int(const nlohmann::json& obj, std::string_view key, int& out) {
    const auto it = obj.find(key);
    if (it == obj.end() || !it->is_number_integer()) {
        return false;
    }
    const int64_t v = it->get<int64_t>();
    if (v < 0LL || v > static_cast<int64_t>(std::numeric_limits<int>::max())) {
        return false;
    }
    out = static_cast<int>(v);
    return true;
}

[[nodiscard]] bool read_f32(const nlohmann::json& obj, std::string_view key, float& out) {
    const auto it = obj.find(key);
    if (it == obj.end() || it->is_boolean() || !it->is_number()) {
        return false;
    }
    const double v = it->get<double>();
    if (!std::isfinite(v)) {
        return false;
    }
    out = static_cast<float>(v);
    return true;
}

[[nodiscard]] std::optional<kernels::WarpElemDType> codec_to_elem_dtype(WarpCodec codec) noexcept {
    switch (codec) {
    case WarpCodec::BF16:
        return kernels::WarpElemDType::BF16;
    case WarpCodec::F32:
        return kernels::WarpElemDType::F32;
    case WarpCodec::F16:
        return kernels::WarpElemDType::F16;
    default:
        return std::nullopt;
    }
}

[[nodiscard]] Result<MtpConfig> parse_mtp_config(std::string_view meta_json_text,
                                                 int expected_backbone_hidden,
                                                 int expected_vocab_size) {
    const nlohmann::json meta = nlohmann::json::parse(meta_json_text, nullptr, false);
    if (meta.is_discarded() || !meta.is_object()) {
        return Result<MtpConfig>::failure("failed to parse .warp meta JSON object");
    }

    const auto drafter_it = meta.find("drafter");
    if (drafter_it == meta.end() || !drafter_it->is_object()) {
        return Result<MtpConfig>::failure(".warp meta missing 'drafter' metadata object");
    }
    const nlohmann::json& d = *drafter_it;

    const auto type_it = d.find("type");
    if (type_it == d.end() || !type_it->is_string() ||
        type_it->get<std::string_view>() != "frozen_kv_mtp") {
        return Result<MtpConfig>::failure("drafter.type must be 'frozen_kv_mtp'");
    }

    if (const auto ord_it = d.find("use_ordered_embeddings");
        ord_it != d.end() && (!ord_it->is_boolean() || ord_it->get<bool>())) {
        return Result<MtpConfig>::failure("drafter.use_ordered_embeddings=true is unsupported");
    }

    MtpConfig cfg{};
    if (const auto mt_it = d.find("model_type"); mt_it != d.end() && mt_it->is_string()) {
        cfg.model_type = mt_it->get<std::string>();
    }

    if (!read_pos_int(d, "hidden_size", cfg.hidden_size) ||
        !read_pos_int(d, "intermediate_size", cfg.intermediate_size) ||
        !read_pos_int(d, "num_layers", cfg.num_layers) ||
        !read_pos_int(d, "backbone_hidden_size", cfg.backbone_hidden_size) ||
        !read_pos_int(d, "head_dim", cfg.head_dim) ||
        !read_pos_int(d, "global_head_dim", cfg.global_head_dim) ||
        !read_pos_int(d, "num_attention_heads", cfg.num_attention_heads) ||
        !read_pos_int(d, "num_key_value_heads", cfg.num_key_value_heads) ||
        !read_pos_int(d, "num_global_key_value_heads", cfg.num_global_key_value_heads) ||
        !read_pos_int(d, "sliding_window", cfg.sliding_window) ||
        !read_nonneg_int(d, "target_swa_layer", cfg.target_swa_layer) ||
        !read_nonneg_int(d, "target_global_layer", cfg.target_global_layer)) {
        return Result<MtpConfig>::failure("drafter metadata missing required integer geometry");
    }

    if (expected_vocab_size > 0) {
        cfg.vocab_size = expected_vocab_size;
    } else if (const auto hf_it = meta.find("hf_config");
               hf_it != meta.end() && hf_it->is_object()) {
        const nlohmann::json& tc =
            (hf_it->contains("text_config") && (*hf_it)["text_config"].is_object())
                ? (*hf_it)["text_config"]
                : *hf_it;
        if (!read_pos_int(tc, "vocab_size", cfg.vocab_size)) {
            return Result<MtpConfig>::failure("meta missing vocab_size for MTP drafter");
        }
    }

    if (expected_backbone_hidden > 0 && cfg.backbone_hidden_size != expected_backbone_hidden) {
        return Result<MtpConfig>::failure(
            std::format("drafter backbone_hidden_size ({}) != target hidden_size ({})",
                        cfg.backbone_hidden_size, expected_backbone_hidden));
    }

    if (!read_f32(d, "rms_norm_eps", cfg.rms_norm_eps) || cfg.rms_norm_eps <= 0.0F) {
        return Result<MtpConfig>::failure("drafter.rms_norm_eps must be finite and positive");
    }
    if (d.contains("final_logit_softcapping") && !d["final_logit_softcapping"].is_null()) {
        if (!read_f32(d, "final_logit_softcapping", cfg.final_logit_softcapping) ||
            cfg.final_logit_softcapping < 0.0F) {
            return Result<MtpConfig>::failure(
                "drafter.final_logit_softcapping must be finite and non-negative");
        }
    } else {
        cfg.final_logit_softcapping = 0.0F;
    }

    const auto body_it = d.find("body_codec");
    if (body_it == d.end() || !body_it->is_string()) {
        return Result<MtpConfig>::failure("drafter missing body_codec string");
    }
    const std::optional<WarpCodec> body_codec = parse_warp_codec(body_it->get<std::string_view>());
    if (!body_codec.has_value() || *body_codec != WarpCodec::INT4_SYM_G32) {
        return Result<MtpConfig>::failure(
            std::format("unsupported drafter body_codec '{}' (expected INT4_SYM_G32)",
                        body_it->get<std::string_view>()));
    }

    const auto lm_it = d.find("lm_head_codec");
    if (lm_it == d.end() || !lm_it->is_string() || lm_it->get<std::string_view>() != "MXFP8") {
        return Result<MtpConfig>::failure("drafter.lm_head_codec must be 'MXFP8'");
    }

    const auto lt_it = d.find("layer_types");
    if (lt_it == d.end() || !lt_it->is_array() ||
        lt_it->size() != static_cast<size_t>(cfg.num_layers)) {
        return Result<MtpConfig>::failure("drafter.layer_types missing or length != num_layers");
    }
    cfg.layer_is_global.reserve(lt_it->size());
    for (const nlohmann::json& item : *lt_it) {
        if (!item.is_string()) {
            return Result<MtpConfig>::failure("drafter.layer_types entries must be strings");
        }
        const std::string_view kind = item.get<std::string_view>();
        if (kind == "sliding_attention") {
            cfg.layer_is_global.push_back(false);
        } else if (kind == "full_attention") {
            cfg.layer_is_global.push_back(true);
        } else {
            return Result<MtpConfig>::failure(
                std::format("unsupported drafter layer_type '{}'", kind));
        }
    }

    if ((cfg.hidden_size % 64) != 0 || (cfg.intermediate_size % 64) != 0 ||
        (cfg.backbone_hidden_size % 64) != 0 || (cfg.vocab_size % 128) != 0) {
        return Result<MtpConfig>::failure("drafter dimensions violate GEMM alignment requirements");
    }

    return Result<MtpConfig>::success(std::move(cfg));
}

[[nodiscard]] Result<std::pair<const void*, kernels::WarpElemDType>>
resolve_norm_1d(const WarpTensorIndex& index, std::string_view name, const std::byte* base,
                uint64_t section_bytes, uint64_t expected_len, bool require_bf16) {
    const WarpTensorDesc* desc = index.find(name);
    if (desc == nullptr) {
        return Result<std::pair<const void*, kernels::WarpElemDType>>::failure(
            std::format("missing MTP tensor '{}'", name));
    }
    if (desc->section != kSectionDrafterMtp) {
        return Result<std::pair<const void*, kernels::WarpElemDType>>::failure(
            std::format("MTP tensor '{}' in section '{}' (expected '{}')", name, desc->section,
                        kSectionDrafterMtp));
    }
    if (require_bf16 && desc->codec != WarpCodec::BF16) {
        return Result<std::pair<const void*, kernels::WarpElemDType>>::failure(
            std::format("MTP tensor '{}' must have codec BF16", name));
    }
    const std::optional<kernels::WarpElemDType> dtype = codec_to_elem_dtype(desc->codec);
    if (!dtype.has_value()) {
        return Result<std::pair<const void*, kernels::WarpElemDType>>::failure(std::format(
            "MTP tensor '{}' has unsupported norm codec '{}'", name, warp_codec_name(desc->codec)));
    }
    if (desc->shape.size() != 1U || desc->shape[0] != expected_len) {
        return Result<std::pair<const void*, kernels::WarpElemDType>>::failure(
            std::format("MTP tensor '{}' expected shape [{}]", name, expected_len));
    }
    uint64_t end_off = 0ULL;
    if (!checked_add_u64(desc->data_offset, desc->data_size, end_off) || end_off > section_bytes) {
        return Result<std::pair<const void*, kernels::WarpElemDType>>::failure(
            std::format("MTP tensor '{}' exceeds '{}' section bounds", name, kSectionDrafterMtp));
    }
    return Result<std::pair<const void*, kernels::WarpElemDType>>::success(
        {static_cast<const void*>(base + desc->data_offset), *dtype});
}

[[nodiscard]] Result<MtpLinearWeight>
resolve_linear_weight(const WarpTensorIndex& index, std::string_view name, const std::byte* base,
                      uint64_t section_bytes, int64_t expected_n, int64_t expected_k) {
    const WarpTensorDesc* desc = index.find(name);
    if (desc == nullptr) {
        return Result<MtpLinearWeight>::failure(std::format("missing MTP linear '{}'", name));
    }
    if (desc->section != kSectionDrafterMtp || desc->codec != WarpCodec::INT4_SYM_G32) {
        return Result<MtpLinearWeight>::failure(
            std::format("MTP linear '{}' expected {}/INT4_SYM_G32 (got {}/{})", name,
                        kSectionDrafterMtp, desc->section, warp_codec_name(desc->codec)));
    }
    if (desc->shape.size() != 2U || desc->shape[0] != static_cast<uint64_t>(expected_n) ||
        desc->shape[1] != static_cast<uint64_t>(expected_k)) {
        return Result<MtpLinearWeight>::failure(
            std::format("MTP linear '{}' expected shape [{}, {}]", name, expected_n, expected_k));
    }
    uint64_t codes_end = 0ULL;
    uint64_t scales_end = 0ULL;
    if (!checked_add_u64(desc->data_offset, desc->data_size, codes_end) ||
        codes_end > section_bytes ||
        !checked_add_u64(desc->scales_offset, desc->scales_size, scales_end) ||
        scales_end > section_bytes || desc->scales_size == 0ULL) {
        return Result<MtpLinearWeight>::failure(std::format(
            "MTP INT4 linear '{}' payload exceeds '{}' bounds", name, kSectionDrafterMtp));
    }

    return Result<MtpLinearWeight>::success(MtpLinearWeight{
        .codes = reinterpret_cast<const uint8_t*>(base + desc->data_offset),
        .scales = reinterpret_cast<const uint16_t*>(base + desc->scales_offset),
        .n = expected_n,
        .k = expected_k,
    });
}

[[nodiscard]] Result<MtpMxfp8Weight>
resolve_mxfp8_lm_head(const WarpTensorIndex& index, std::string_view name, const std::byte* base,
                      uint64_t section_bytes, uint64_t expected_n, uint64_t expected_k) {
    const WarpTensorDesc* desc = index.find(name);
    if (desc == nullptr) {
        return Result<MtpMxfp8Weight>::failure(std::format("missing MTP lm_head '{}'", name));
    }
    if (desc->section != kSectionDrafterMtp || desc->codec != WarpCodec::MXFP8) {
        return Result<MtpMxfp8Weight>::failure(
            std::format("MTP lm_head '{}' expected {}/MXFP8", name, kSectionDrafterMtp));
    }
    if (desc->shape.size() != 2U || desc->shape[0] != expected_n || desc->shape[1] != expected_k) {
        return Result<MtpMxfp8Weight>::failure(
            std::format("MTP lm_head '{}' expected shape [{}, {}]", name, expected_n, expected_k));
    }
    uint64_t c_end = 0ULL;
    uint64_t s_end = 0ULL;
    if (!checked_add_u64(desc->data_offset, desc->data_size, c_end) || c_end > section_bytes ||
        !checked_add_u64(desc->scales_offset, desc->scales_size, s_end) || s_end > section_bytes ||
        desc->scales_size == 0ULL) {
        return Result<MtpMxfp8Weight>::failure(
            std::format("MTP lm_head '{}' payload exceeds '{}' bounds", name, kSectionDrafterMtp));
    }
    return Result<MtpMxfp8Weight>::success(MtpMxfp8Weight{
        .codes = base + desc->data_offset,
        .scales = base + desc->scales_offset,
        .n = expected_n,
        .k = expected_k,
    });
}

} // namespace

Result<std::unique_ptr<Gemma4MtpWeights>>
Gemma4MtpWeights::create(const WarpFile& warp_file, PhysicalPageReservoir& reservoir,
                         StreamQuiescer& quiescer, int expected_backbone_hidden,
                         int expected_vocab_size, bool start_mapped) {
    const SectionEntry* sec = warp_file.find_section(kSectionDrafterMtp);
    if (sec == nullptr || sec->size == 0ULL) {
        return Result<std::unique_ptr<Gemma4MtpWeights>>::failure(
            ".warp file does not contain a non-empty 'drafter/mtp' section");
    }

    auto meta_res = warp_file.read_section_text("meta");
    if (!meta_res.ok()) {
        return Result<std::unique_ptr<Gemma4MtpWeights>>::failure(
            std::format("failed to read .warp meta section: {}", meta_res.error));
    }
    auto cfg_res = parse_mtp_config(*meta_res.value, expected_backbone_hidden, expected_vocab_size);
    if (!cfg_res.ok()) {
        return Result<std::unique_ptr<Gemma4MtpWeights>>::failure(std::move(cfg_res.error));
    }
    auto idx_res = warp_file.load_tensor_index();
    if (!idx_res.ok()) {
        return Result<std::unique_ptr<Gemma4MtpWeights>>::failure(
            std::format("failed to load tensors.index: {}", idx_res.error));
    }

    const uint64_t arena_va_bytes = round_up_u64(sec->size, kVmmPageBytes);
    auto arena_res = VirtualArena::create(reservoir, quiescer,
                                          VirtualArenaConfig{.virtual_bytes = arena_va_bytes,
                                                             .trailing_guard_pages = 1U,
                                                             .internal_guard_pages = {}});
    if (!arena_res.ok()) {
        return Result<std::unique_ptr<Gemma4MtpWeights>>::failure(
            std::format("failed to reserve drafter/mtp VirtualArena: {}", arena_res.error));
    }

    auto out = std::make_unique<Gemma4MtpWeights>(PrivateTag{});
    out->warp_path_ = warp_file.path();
    out->section_offset_ = sec->offset;
    out->section_size_ = sec->size;
    out->drafter_arena_ = std::move(*arena_res.value);
    out->config_ = std::move(*cfg_res.value);

    const auto* base = reinterpret_cast<const std::byte*>(out->drafter_arena_.base_va());
    const uint64_t sec_bytes = sec->size;
    const MtpConfig& cfg = out->config_;
    const WarpTensorIndex& idx = *idx_res.value;

    auto pre_res = resolve_linear_weight(idx, "drafter.mtp.pre_projection.weight", base, sec_bytes,
                                         static_cast<int64_t>(cfg.hidden_size),
                                         static_cast<int64_t>(cfg.backbone_hidden_size) * 2LL);
    if (!pre_res.ok()) {
        return Result<std::unique_ptr<Gemma4MtpWeights>>::failure(std::move(pre_res.error));
    }
    out->pre_projection_ = *pre_res.value;

    auto post_res = resolve_linear_weight(idx, "drafter.mtp.post_projection.weight", base,
                                          sec_bytes, static_cast<int64_t>(cfg.backbone_hidden_size),
                                          static_cast<int64_t>(cfg.hidden_size));
    if (!post_res.ok()) {
        return Result<std::unique_ptr<Gemma4MtpWeights>>::failure(std::move(post_res.error));
    }
    out->post_projection_ = *post_res.value;

    auto fnorm_res = resolve_norm_1d(idx, "drafter.mtp.norm.weight", base, sec_bytes,
                                     static_cast<uint64_t>(cfg.hidden_size), false);
    if (!fnorm_res.ok()) {
        return Result<std::unique_ptr<Gemma4MtpWeights>>::failure(std::move(fnorm_res.error));
    }
    out->final_norm_w_ = fnorm_res.value->first;
    out->final_norm_dtype_ = fnorm_res.value->second;

    auto lm_res = resolve_mxfp8_lm_head(idx, "drafter.mtp.lm_head.weight", base, sec_bytes,
                                        static_cast<uint64_t>(cfg.vocab_size),
                                        static_cast<uint64_t>(cfg.hidden_size));
    if (!lm_res.ok()) {
        return Result<std::unique_ptr<Gemma4MtpWeights>>::failure(std::move(lm_res.error));
    }
    out->lm_head_ = *lm_res.value;

    out->layers_.resize(static_cast<size_t>(cfg.num_layers));
    for (int l = 0; l < cfg.num_layers; ++l) {
        const bool is_global = cfg.layer_is_global[static_cast<size_t>(l)];
        const int hd = is_global ? cfg.global_head_dim : cfg.head_dim;
        const int64_t q_dim =
            static_cast<int64_t>(cfg.num_attention_heads) * static_cast<int64_t>(hd);
        const std::string pfx = std::format("drafter.mtp.layers.{}.", l);

        MtpLayerWeights& lw = out->layers_[static_cast<size_t>(l)];
        lw.is_global = is_global;
        lw.head_dim = hd;

        auto in_norm = resolve_norm_1d(idx, pfx + "input_layernorm.weight", base, sec_bytes,
                                       static_cast<uint64_t>(cfg.hidden_size), false);
        auto q_proj = resolve_linear_weight(idx, pfx + "self_attn.q_proj.weight", base, sec_bytes,
                                            q_dim, static_cast<int64_t>(cfg.hidden_size));
        auto q_norm = resolve_norm_1d(idx, pfx + "self_attn.q_norm.weight", base, sec_bytes,
                                      static_cast<uint64_t>(hd), true);
        auto o_proj = resolve_linear_weight(idx, pfx + "self_attn.o_proj.weight", base, sec_bytes,
                                            static_cast<int64_t>(cfg.hidden_size), q_dim);
        auto post_attn = resolve_norm_1d(idx, pfx + "post_attention_layernorm.weight", base,
                                         sec_bytes, static_cast<uint64_t>(cfg.hidden_size), false);
        auto pre_ffw = resolve_norm_1d(idx, pfx + "pre_feedforward_layernorm.weight", base,
                                       sec_bytes, static_cast<uint64_t>(cfg.hidden_size), false);
        auto gate_up = resolve_linear_weight(idx, pfx + "mlp.gate_up_proj.weight", base, sec_bytes,
                                             static_cast<int64_t>(cfg.intermediate_size) * 2LL,
                                             static_cast<int64_t>(cfg.hidden_size));
        auto down = resolve_linear_weight(idx, pfx + "mlp.down_proj.weight", base, sec_bytes,
                                          static_cast<int64_t>(cfg.hidden_size),
                                          static_cast<int64_t>(cfg.intermediate_size));
        auto post_ffw = resolve_norm_1d(idx, pfx + "post_feedforward_layernorm.weight", base,
                                        sec_bytes, static_cast<uint64_t>(cfg.hidden_size), false);
        auto lscalar = resolve_norm_1d(idx, pfx + "layer_scalar", base, sec_bytes, 1ULL, false);

        if (!in_norm.ok() || !q_proj.ok() || !q_norm.ok() || !o_proj.ok() || !post_attn.ok() ||
            !pre_ffw.ok() || !gate_up.ok() || !down.ok() || !post_ffw.ok() || !lscalar.ok()) {
            return Result<std::unique_ptr<Gemma4MtpWeights>>::failure(
                std::format("failed to resolve MTP layer {} weights", l));
        }

        lw.input_layernorm_w = in_norm.value->first;
        lw.input_layernorm_dtype = in_norm.value->second;
        lw.q_proj = *q_proj.value;
        lw.q_norm_w = static_cast<const __nv_bfloat16*>(q_norm.value->first);
        lw.o_proj = *o_proj.value;
        lw.post_attn_norm_w = post_attn.value->first;
        lw.post_attn_norm_dtype = post_attn.value->second;
        lw.pre_ffw_norm_w = pre_ffw.value->first;
        lw.pre_ffw_norm_dtype = pre_ffw.value->second;
        lw.gate_up_proj = *gate_up.value;
        lw.down_proj = *down.value;
        lw.post_ffw_norm_w = post_ffw.value->first;
        lw.post_ffw_norm_dtype = post_ffw.value->second;
        lw.layer_scalar = lscalar.value->first;
        lw.layer_scalar_dtype = lscalar.value->second;
    }

    if (start_mapped) {
        if (const warp_status_t st =
                out->drafter_arena_.map_range(0U, out->drafter_arena_.usable_pages());
            st != WARP_OK) {
            return Result<std::unique_ptr<Gemma4MtpWeights>>::failure(std::format(
                "failed to map drafter/mtp VirtualArena pages (status={})", static_cast<int>(st)));
        }
        if (auto sr = WarpVramStreamer::stream_section(
                warp_file, kSectionDrafterMtp,
                reinterpret_cast<void*>(out->drafter_arena_.base_va()),
                out->drafter_arena_.usable_bytes());
            !sr.ok()) {
            (void)out->drafter_arena_.unmap_range(0U, out->drafter_arena_.usable_pages());
            return Result<std::unique_ptr<Gemma4MtpWeights>>::failure(
                std::format("failed to stream drafter/mtp section to VRAM: {}", sr.error));
        }
        out->mapped_ = true;
    }

    return Result<std::unique_ptr<Gemma4MtpWeights>>::success(std::move(out));
}

warp_status_t Gemma4MtpWeights::set_mapped(bool mapped) noexcept {
    if (mapped == mapped_) {
        return WARP_OK;
    }
    if (!drafter_arena_.valid()) {
        return WARP_ERR_INTERNAL;
    }

    if (!mapped) {
        const warp_status_t st = drafter_arena_.unmap_range(0U, drafter_arena_.usable_pages());
        if (st != WARP_OK) {
            return st;
        }
        mapped_ = false;
        return WARP_OK;
    }

    try {
        auto file_res = WarpFile::open(warp_path_);
        if (!file_res.ok()) {
            return WARP_ERR_IO;
        }
        const WarpFile& wf = *file_res.value;
        const SectionEntry* sec = wf.find_section(kSectionDrafterMtp);
        if (sec == nullptr || sec->offset != section_offset_ || sec->size != section_size_) {
            return WARP_ERR_IO;
        }

        if (const warp_status_t map_st =
                drafter_arena_.map_range(0U, drafter_arena_.usable_pages());
            map_st != WARP_OK) {
            return map_st;
        }

        auto stream_res = WarpVramStreamer::stream_section(
            wf, kSectionDrafterMtp, reinterpret_cast<void*>(drafter_arena_.base_va()),
            drafter_arena_.usable_bytes());
        if (!stream_res.ok()) {
            (void)drafter_arena_.unmap_range(0U, drafter_arena_.usable_pages());
            return WARP_ERR_IO;
        }

        mapped_ = true;
        return WARP_OK;
    } catch (const std::bad_alloc&) {
        if (drafter_arena_.mapped_pages() > 0U) {
            (void)drafter_arena_.unmap_range(0U, drafter_arena_.usable_pages());
        }
        return WARP_ERR_OUT_OF_MEMORY;
    } catch (...) {
        if (drafter_arena_.mapped_pages() > 0U) {
            (void)drafter_arena_.unmap_range(0U, drafter_arena_.usable_pages());
        }
        return WARP_ERR_INTERNAL;
    }
}

} // namespace warp::speculative::mtp
