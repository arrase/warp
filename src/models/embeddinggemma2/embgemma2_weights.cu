#include "embgemma2_weights.hpp"

#include "warp/attn/attn_nonpaged.hpp"
#include "warp/checked_math.hpp"
#include "warp/warp_format.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace warp::models::embeddinggemma2 {
namespace {

inline constexpr uint64_t kAlign256 = 256ULL;
inline constexpr size_t kScaleSlotFloats = kAlign256 / sizeof(float);
inline constexpr uint64_t kAutoVramThresholdBytes = 24ULL * kGiB;

struct StreamSyncGuard {
    cudaStream_t stream = nullptr;
    bool active = false;

    explicit StreamSyncGuard(cudaStream_t s, bool armed = true) noexcept
        : stream(s), active(armed) {}
    ~StreamSyncGuard() noexcept {
        if (active && stream != nullptr) {
            (void)cudaStreamSynchronize(stream);
        }
    }

    StreamSyncGuard(const StreamSyncGuard&) = delete;
    StreamSyncGuard& operator=(const StreamSyncGuard&) = delete;
    StreamSyncGuard(StreamSyncGuard&&) = delete;
    StreamSyncGuard& operator=(StreamSyncGuard&&) = delete;

    void dismiss() noexcept { active = false; }
};

[[nodiscard]] constexpr CublasLtPrecision
to_cublaslt_precision(EmbeddingGemma2LinearPrecision prec) noexcept {
    switch (prec) {
    case EmbeddingGemma2LinearPrecision::BF16:
        return CublasLtPrecision::BF16;
    case EmbeddingGemma2LinearPrecision::FP8:
        return CublasLtPrecision::FP8;
    case EmbeddingGemma2LinearPrecision::MXFP8:
        return CublasLtPrecision::MXFP8;
    }
    return CublasLtPrecision::BF16;
}

[[nodiscard]] constexpr WarpCodec to_warp_codec(EmbeddingGemma2LinearPrecision prec) noexcept {
    switch (prec) {
    case EmbeddingGemma2LinearPrecision::BF16:
        return WarpCodec::BF16;
    case EmbeddingGemma2LinearPrecision::FP8:
        return WarpCodec::FP8;
    case EmbeddingGemma2LinearPrecision::MXFP8:
        return WarpCodec::MXFP8;
    }
    return WarpCodec::BF16;
}

[[nodiscard]] constexpr CublasLtAlgoKey make_gemm_key(CublasLtPrecision precision, uint64_t n,
                                                      uint64_t k, CublasLtRegime regime,
                                                      uint32_t sm_count_target) noexcept {
    return CublasLtAlgoKey{
        .precision = precision,
        .n = n,
        .k = k,
        .regime = regime,
        .output_dtype = CublasLtOutputDtype::BF16,
        .output_layout = CublasLtOutputLayout::RowMajor,
        .pointer_mode = CublasLtPointerMode::Host,
        .sm_count_target = sm_count_target,
    };
}

[[nodiscard]] Result<VirtualArena> stream_section_to_vram_arena(const WarpFile& wf,
                                                                std::string_view section_name,
                                                                const SectionEntry& sec,
                                                                core::PipelineBRuntime& rt,
                                                                WarpVramStreamer& streamer) {
    const uint64_t va_bytes = round_up_u64(sec.size, kVmmPageBytes);
    auto arena_res = VirtualArena::create(rt.reservoir(), rt.quiescer(),
                                          VirtualArenaConfig{.virtual_bytes = va_bytes,
                                                             .trailing_guard_pages = 1U,
                                                             .internal_guard_pages = {}});
    if (!arena_res.ok()) {
        return Result<VirtualArena>::failure(
            std::format("failed to reserve '{}' VirtualArena: {}", section_name, arena_res.error));
    }
    VirtualArena arena = std::move(*arena_res.value);
    if (const warp_status_t st = arena.map_range(0U, arena.usable_pages()); st != WARP_OK) {
        return Result<VirtualArena>::failure(
            std::format("failed to map '{}' VirtualArena pages (status={})", section_name,
                        static_cast<int>(st)));
    }
    if (auto sr = streamer.stream_section_into(
            wf, section_name, reinterpret_cast<void*>(arena.base_va()), arena.usable_bytes());
        !sr.ok()) {
        return Result<VirtualArena>::failure(
            std::format("failed to stream '{}' section to VRAM: {}", section_name, sr.error));
    }
    return Result<VirtualArena>::success(std::move(arena));
}

[[nodiscard]] Result<const void*> resolve_bf16(const WarpTensorIndex& index, std::string_view name,
                                               std::string_view section, const std::byte* base,
                                               uint64_t section_bytes,
                                               std::span<const uint64_t> expected_shape) {
    const WarpTensorDesc* desc = index.find(name);
    if (desc == nullptr) {
        return Result<const void*>::failure(
            std::format("missing tensor '{}' in tensors.index", name));
    }
    if (desc->section != section || desc->codec != WarpCodec::BF16) {
        return Result<const void*>::failure(std::format("tensor '{}' expected {}/BF16 (got {}/{})",
                                                        name, section, desc->section,
                                                        warp_codec_name(desc->codec)));
    }
    const bool scalar_match =
        expected_shape.size() == 1U && expected_shape[0] == 1ULL && desc->shape.empty();
    if (!scalar_match &&
        (desc->shape.size() != expected_shape.size() ||
         !std::equal(desc->shape.begin(), desc->shape.end(), expected_shape.begin()))) {
        return Result<const void*>::failure(std::format("tensor '{}' shape mismatch", name));
    }
    uint64_t end_off = 0ULL;
    if (!checked_add_u64(desc->data_offset, desc->data_size, end_off) || end_off > section_bytes) {
        return Result<const void*>::failure(
            std::format("tensor '{}' payload exceeds section '{}'", name, section));
    }
    return Result<const void*>::success(static_cast<const void*>(base + desc->data_offset));
}

[[nodiscard]] Result<LinearWeightRef>
resolve_text_linear(const WarpTensorIndex& index, std::string_view name,
                    EmbeddingGemma2LinearPrecision prec, const std::byte* dense_base,
                    uint64_t dense_bytes, uint64_t expected_n, uint64_t expected_k,
                    std::vector<float>& fp8_scale_slots) {
    const WarpTensorDesc* desc = index.find(name);
    if (desc == nullptr) {
        return Result<LinearWeightRef>::failure(
            std::format("missing linear tensor '{}' in tensors.index", name));
    }
    const WarpCodec expected_codec = to_warp_codec(prec);
    if (desc->section != "dense" || desc->codec != expected_codec) {
        return Result<LinearWeightRef>::failure(std::format(
            "linear tensor '{}' expected dense/{} (got {}/{})", name,
            warp_codec_name(expected_codec), desc->section, warp_codec_name(desc->codec)));
    }
    if (desc->shape.size() != 2U || desc->shape[0] != expected_n || desc->shape[1] != expected_k) {
        return Result<LinearWeightRef>::failure(std::format(
            "linear tensor '{}' expected shape [{}, {}]", name, expected_n, expected_k));
    }
    uint64_t data_end = 0ULL;
    if ((desc->data_offset % kAlign256) != 0ULL ||
        !checked_add_u64(desc->data_offset, desc->data_size, data_end) || data_end > dense_bytes) {
        return Result<LinearWeightRef>::failure(
            std::format("linear tensor '{}' alignment/bounds violation", name));
    }

    LinearWeightRef out{
        .data = dense_base + desc->data_offset,
        .scales = nullptr,
        .global_scale = 0.0F,
        .n = expected_n,
        .k = expected_k,
        .precision = to_cublaslt_precision(prec),
    };

    if (prec == EmbeddingGemma2LinearPrecision::FP8) {
        if (!std::isfinite(desc->global_scale) || desc->global_scale <= 0.0F) {
            return Result<LinearWeightRef>::failure(
                std::format("FP8 tensor '{}' has invalid global_scale", name));
        }
        const size_t slot_idx = fp8_scale_slots.size();
        fp8_scale_slots.push_back(desc->global_scale);
        out.global_scale = desc->global_scale;
        // Stash slot index until device scale table VA is allocated and uploaded.
        out.scales = reinterpret_cast<const std::byte*>(slot_idx);
    } else if (prec == EmbeddingGemma2LinearPrecision::MXFP8) {
        const size_t exp_scale_bytes = cublaslt_mxfp8_scale_bytes(expected_n, expected_k);
        uint64_t scale_end = 0ULL;
        if (desc->scales_size != static_cast<uint64_t>(exp_scale_bytes) ||
            (desc->scales_offset % kAlign256) != 0ULL ||
            !checked_add_u64(desc->scales_offset, desc->scales_size, scale_end) ||
            scale_end > dense_bytes) {
            return Result<LinearWeightRef>::failure(
                std::format("MXFP8 tensor '{}' scale alignment/size violation", name));
        }
        out.scales = dense_base + desc->scales_offset;
    }

    return Result<LinearWeightRef>::success(out);
}

void patch_fp8_scale_ptr(LinearWeightRef& w, uint64_t scale_base_va) noexcept {
    if (w.precision != CublasLtPrecision::FP8) {
        return;
    }
    const auto slot_idx = reinterpret_cast<uintptr_t>(w.scales);
    w.scales = reinterpret_cast<const std::byte*>(scale_base_va + (slot_idx * kAlign256));
}

[[nodiscard]] Result<std::pair<size_t, size_t>>
resolve_section_bf16_offset(const WarpTensorIndex& index, std::string_view name,
                            std::string_view section, uint64_t section_bytes,
                            std::span<const uint64_t> expected_shape) {
    const WarpTensorDesc* desc = index.find(name);
    if (desc == nullptr) {
        return Result<std::pair<size_t, size_t>>::failure(
            std::format("missing {} tensor '{}' in tensors.index", section, name));
    }
    if (desc->section != section || desc->codec != WarpCodec::BF16) {
        return Result<std::pair<size_t, size_t>>::failure(
            std::format("tensor '{}' expected {}/BF16", name, section));
    }
    const bool scalar_match =
        expected_shape.size() == 1U && expected_shape[0] == 1ULL && desc->shape.empty();
    if (!scalar_match &&
        (desc->shape.size() != expected_shape.size() ||
         !std::equal(desc->shape.begin(), desc->shape.end(), expected_shape.begin()))) {
        return Result<std::pair<size_t, size_t>>::failure(
            std::format("tensor '{}' shape mismatch", name));
    }
    uint64_t end_off = 0ULL;
    if (!checked_add_u64(desc->data_offset, desc->data_size, end_off) || end_off > section_bytes) {
        return Result<std::pair<size_t, size_t>>::failure(
            std::format("tensor '{}' exceeds section '{}'", name, section));
    }
    return Result<std::pair<size_t, size_t>>::success(
        {static_cast<size_t>(desc->data_offset), static_cast<size_t>(desc->data_size)});
}

[[nodiscard]] Result<encoders::gemma4_vit::VisionWeightSource>
build_vision_layout(const WarpTensorIndex& index, const VisionMetaConfig& vcfg,
                    uint64_t section_bytes) {
    using namespace encoders::gemma4_vit;
    VisionWeightSource src{};

    const auto e = static_cast<uint64_t>(vcfg.hidden_size);
    const auto ffn = static_cast<uint64_t>(vcfg.intermediate_size);
    const auto out_dim = static_cast<uint64_t>(vcfg.vision_out_dim);
    const auto hd = static_cast<uint64_t>(vcfg.head_dim);
    const auto patch_dim =
        3ULL * static_cast<uint64_t>(vcfg.patch_size) * static_cast<uint64_t>(vcfg.patch_size);

    const std::array<uint64_t, 2U> input_shape{e, patch_dim};
    const std::array<uint64_t, 3U> pos_shape{
        2ULL, static_cast<uint64_t>(vcfg.position_embedding_size), e};
    const std::array<uint64_t, 1U> e_shape{e};
    const std::array<uint64_t, 1U> hd_shape{hd};
    const std::array<uint64_t, 2U> proj_shape{out_dim, e};

    auto in_proj =
        resolve_section_bf16_offset(index, "model.vision_tower.patch_embedder.input_proj.weight",
                                    kSectionVision, section_bytes, input_shape);
    auto pos_emb = resolve_section_bf16_offset(
        index, "model.vision_tower.patch_embedder.position_embedding_table", kSectionVision,
        section_bytes, pos_shape);
    auto emb_proj =
        resolve_section_bf16_offset(index, "model.embed_vision.embedding_projection.weight",
                                    kSectionVision, section_bytes, proj_shape);
    if (!in_proj.ok() || !pos_emb.ok() || !emb_proj.ok()) {
        return Result<VisionWeightSource>::failure(
            "failed to resolve non-layer vision tensors from .warp");
    }

    src.non_layer = VisionNonLayerOffsets{
        .input_proj = in_proj.value->first,
        .input_proj_bytes = in_proj.value->second,
        .position_embedding_table = pos_emb.value->first,
        .position_embedding_size = static_cast<size_t>(vcfg.position_embedding_size),
        .std_bias = 0U,
        .std_scale = 0U,
        .embed_vision_proj = emb_proj.value->first,
        .embed_vision_proj_bytes = emb_proj.value->second,
    };

    const std::array<uint64_t, 2U> ee_shape{e, e};
    const std::array<uint64_t, 2U> qkv_shape{3ULL * e, e};
    const std::array<uint64_t, 2U> gu_shape{2ULL * ffn, e};
    const std::array<uint64_t, 2U> e_ffn_shape{e, ffn};

    src.layers.reserve(static_cast<size_t>(vcfg.num_layers));
    for (int l = 0; l < vcfg.num_layers; ++l) {
        const uint64_t l_off = vcfg.slabs.layer_offsets[static_cast<size_t>(l)];
        const uint64_t l_sz = vcfg.slabs.layer_sizes[static_cast<size_t>(l)];
        uint64_t l_end = 0ULL;
        if ((l_off % kVisionAlignBytes) != 0ULL || l_sz == 0ULL ||
            !checked_add_u64(l_off, l_sz, l_end) || l_end > section_bytes) {
            return Result<VisionWeightSource>::failure(
                std::format("vision layer {} offset/size out of bounds", l));
        }
        src.layers.push_back(EncoderLayerBlob{
            .byte_offset = static_cast<size_t>(l_off),
            .byte_size = static_cast<size_t>(l_sz),
        });

        const std::string p = std::format("model.vision_tower.encoder.layers.{}.", l);
        auto check_rel = [&](std::string_view suffix, std::span<const uint64_t> shape,
                             size_t& slot_off) -> Result<bool> {
            auto r = resolve_section_bf16_offset(index, p + std::string(suffix), kSectionVision,
                                                 section_bytes, shape);
            if (!r.ok()) {
                return Result<bool>::failure(std::move(r.error));
            }
            const auto abs_off = static_cast<uint64_t>(r.value->first);
            const auto sz = static_cast<uint64_t>(r.value->second);
            if (abs_off < l_off || (abs_off - l_off) + sz > l_sz) {
                return Result<bool>::failure(
                    std::format("vision tensor '{}{}' outside layer {} blob", p, suffix, l));
            }
            const auto rel = static_cast<size_t>(abs_off - l_off);
            if (l == 0) {
                slot_off = rel;
            } else if (slot_off != rel) {
                return Result<bool>::failure(
                    std::format("vision layer {} relative offset mismatch for '{}'", l, suffix));
            }
            return Result<bool>::success(true);
        };

        auto& lo = src.layer_offsets;
        if (auto r = check_rel("input_layernorm.weight", e_shape, lo.input_layernorm); !r.ok()) {
            return Result<VisionWeightSource>::failure(std::move(r.error));
        }
        if (auto r = check_rel("self_attn.q_norm.weight", hd_shape, lo.q_norm); !r.ok()) {
            return Result<VisionWeightSource>::failure(std::move(r.error));
        }
        if (auto r = check_rel("self_attn.k_norm.weight", hd_shape, lo.k_norm); !r.ok()) {
            return Result<VisionWeightSource>::failure(std::move(r.error));
        }
        if (auto r = check_rel("self_attn.qkv_proj.weight", qkv_shape, lo.qkv_proj); !r.ok()) {
            return Result<VisionWeightSource>::failure(std::move(r.error));
        }
        if (auto r = check_rel("self_attn.o_proj.weight", ee_shape, lo.o_proj); !r.ok()) {
            return Result<VisionWeightSource>::failure(std::move(r.error));
        }
        if (auto r =
                check_rel("post_attention_layernorm.weight", e_shape, lo.post_attention_layernorm);
            !r.ok()) {
            return Result<VisionWeightSource>::failure(std::move(r.error));
        }
        if (auto r = check_rel("pre_feedforward_layernorm.weight", e_shape,
                               lo.pre_feedforward_layernorm);
            !r.ok()) {
            return Result<VisionWeightSource>::failure(std::move(r.error));
        }
        if (auto r = check_rel("mlp.gate_up_proj.weight", gu_shape, lo.gate_up_proj); !r.ok()) {
            return Result<VisionWeightSource>::failure(std::move(r.error));
        }
        if (auto r = check_rel("mlp.down_proj.weight", e_ffn_shape, lo.down_proj); !r.ok()) {
            return Result<VisionWeightSource>::failure(std::move(r.error));
        }
        if (auto r = check_rel("post_feedforward_layernorm.weight", e_shape,
                               lo.post_feedforward_layernorm);
            !r.ok()) {
            return Result<VisionWeightSource>::failure(std::move(r.error));
        }
    }

    return Result<VisionWeightSource>::success(std::move(src));
}

[[nodiscard]] Result<encoders::usm_conformer::AudioWeightSource>
build_audio_layout(const WarpTensorIndex& index, const AudioMetaConfig& acfg,
                   uint64_t section_bytes) {
    using namespace encoders::usm_conformer;
    AudioWeightSource src{};

    const auto e = static_cast<uint64_t>(acfg.hidden_size);
    const auto hd = static_cast<uint64_t>(acfg.head_dim);
    const auto ffn = static_cast<uint64_t>(acfg.intermediate_size);
    const auto out_proj = static_cast<uint64_t>(acfg.output_proj_dims);
    const auto out_dim = static_cast<uint64_t>(acfg.audio_out_dim);
    const auto c0 = static_cast<uint64_t>(acfg.dsp.subsampling_c0);
    const auto c1 = static_cast<uint64_t>(acfg.dsp.subsampling_c1);
    const auto conv_k = static_cast<uint64_t>(acfg.dsp.conv_kernel_size);
    const uint64_t sscp_in = c1 * (static_cast<uint64_t>(acfg.dsp.feature_size) / 4ULL);

    const std::array<uint64_t, 4U> c0_shape{c0, 1ULL, 3ULL, 3ULL};
    const std::array<uint64_t, 1U> n0_shape{c0};
    const std::array<uint64_t, 4U> c1_shape{c1, c0, 3ULL, 3ULL};
    const std::array<uint64_t, 1U> n1_shape{c1};
    const std::array<uint64_t, 2U> sscp_proj_shape{e, sscp_in};
    const std::array<uint64_t, 2U> out_proj_w_shape{out_proj, e};
    const std::array<uint64_t, 1U> out_proj_b_shape{out_proj};
    const std::array<uint64_t, 2U> emb_proj_shape{out_dim, out_proj};

    const std::string sscp = "model.audio_tower.subsample_conv_projection.";
    auto s0c = resolve_section_bf16_offset(index, sscp + "layer0.conv.weight", kSectionAudio,
                                           section_bytes, c0_shape);
    auto s0n = resolve_section_bf16_offset(index, sscp + "layer0.norm.weight", kSectionAudio,
                                           section_bytes, n0_shape);
    auto s1c = resolve_section_bf16_offset(index, sscp + "layer1.conv.weight", kSectionAudio,
                                           section_bytes, c1_shape);
    auto s1n = resolve_section_bf16_offset(index, sscp + "layer1.norm.weight", kSectionAudio,
                                           section_bytes, n1_shape);
    auto sip = resolve_section_bf16_offset(index, sscp + "input_proj_linear.weight", kSectionAudio,
                                           section_bytes, sscp_proj_shape);
    auto opw = resolve_section_bf16_offset(index, "model.audio_tower.output_proj.weight",
                                           kSectionAudio, section_bytes, out_proj_w_shape);
    auto opb = resolve_section_bf16_offset(index, "model.audio_tower.output_proj.bias",
                                           kSectionAudio, section_bytes, out_proj_b_shape);
    auto eap = resolve_section_bf16_offset(index, "model.embed_audio.embedding_projection.weight",
                                           kSectionAudio, section_bytes, emb_proj_shape);
    if (!s0c.ok() || !s0n.ok() || !s1c.ok() || !s1n.ok() || !sip.ok() || !opw.ok() || !opb.ok() ||
        !eap.ok()) {
        return Result<AudioWeightSource>::failure(
            "failed to resolve non-layer audio tensors from .warp");
    }

    src.non_layer = AudioNonLayerOffsets{
        .sscp_layer0_conv = s0c.value->first,
        .sscp_layer0_norm = s0n.value->first,
        .sscp_layer1_conv = s1c.value->first,
        .sscp_layer1_norm = s1n.value->first,
        .sscp_input_proj = sip.value->first,
        .output_proj_weight = opw.value->first,
        .output_proj_bias = opb.value->first,
        .embed_audio_proj = eap.value->first,
    };

    const std::array<uint64_t, 1U> e_shape{e};
    const std::array<uint64_t, 1U> hd_shape{hd};
    const std::array<uint64_t, 1U> s_shape{1ULL};
    const std::array<uint64_t, 2U> sq_shape{e, e};
    const std::array<uint64_t, 2U> ffn_up_shape{ffn, e};
    const std::array<uint64_t, 2U> ffn_dn_shape{e, ffn};
    const std::array<uint64_t, 2U> lconv_start_shape{2ULL * e, e};
    const std::array<uint64_t, 3U> dw_shape{e, 1ULL, conv_k};

    src.layers.reserve(static_cast<size_t>(acfg.num_layers));
    for (int l = 0; l < acfg.num_layers; ++l) {
        const uint64_t l_off = acfg.slabs.layer_offsets[static_cast<size_t>(l)];
        const uint64_t l_sz = acfg.slabs.layer_sizes[static_cast<size_t>(l)];
        uint64_t l_end = 0ULL;
        if ((l_off % kAudioAlignBytes) != 0ULL || l_sz == 0ULL ||
            !checked_add_u64(l_off, l_sz, l_end) || l_end > section_bytes) {
            return Result<AudioWeightSource>::failure(
                std::format("audio layer {} offset/size out of bounds", l));
        }
        src.layers.push_back(EncoderLayerBlob{
            .byte_offset = static_cast<size_t>(l_off),
            .byte_size = static_cast<size_t>(l_sz),
        });

        const std::string p = std::format("model.audio_tower.layers.{}.", l);
        auto check_rel = [&](std::string_view suffix, std::span<const uint64_t> shape,
                             size_t& slot_off) -> Result<bool> {
            auto r = resolve_section_bf16_offset(index, p + std::string(suffix), kSectionAudio,
                                                 section_bytes, shape);
            if (!r.ok()) {
                return Result<bool>::failure(std::move(r.error));
            }
            const auto abs_off = static_cast<uint64_t>(r.value->first);
            const auto sz = static_cast<uint64_t>(r.value->second);
            if (abs_off < l_off || (abs_off - l_off) + sz > l_sz) {
                return Result<bool>::failure(
                    std::format("audio tensor '{}{}' outside layer {} blob", p, suffix, l));
            }
            const auto rel = static_cast<size_t>(abs_off - l_off);
            if (l == 0) {
                slot_off = rel;
            } else if (slot_off != rel) {
                return Result<bool>::failure(
                    std::format("audio layer {} relative offset mismatch for '{}'", l, suffix));
            }
            return Result<bool>::success(true);
        };

        auto check_clipped = [&](std::string_view base_rel, std::span<const uint64_t> w_shape,
                                 ClippableLinearOffsets& clo) -> Result<bool> {
            const std::string b(base_rel);
            if (auto r = check_rel(b + ".linear.weight", w_shape, clo.weight); !r.ok()) {
                return r;
            }
            if (auto r = check_rel(b + ".input_min", s_shape, clo.input_min); !r.ok()) {
                return r;
            }
            if (auto r = check_rel(b + ".input_max", s_shape, clo.input_max); !r.ok()) {
                return r;
            }
            if (auto r = check_rel(b + ".output_min", s_shape, clo.output_min); !r.ok()) {
                return r;
            }
            return check_rel(b + ".output_max", s_shape, clo.output_max);
        };

        auto check_ffn = [&](std::string_view ff_rel, AudioFfnOffsets& ffo) -> Result<bool> {
            const std::string b(ff_rel);
            if (auto r = check_rel(b + ".pre_layer_norm.weight", e_shape, ffo.pre_layer_norm);
                !r.ok()) {
                return r;
            }
            if (auto r = check_clipped(b + ".ffw_layer_1", ffn_up_shape, ffo.ffw_layer_1);
                !r.ok()) {
                return r;
            }
            if (auto r = check_clipped(b + ".ffw_layer_2", ffn_dn_shape, ffo.ffw_layer_2);
                !r.ok()) {
                return r;
            }
            return check_rel(b + ".post_layer_norm.weight", e_shape, ffo.post_layer_norm);
        };

        auto& lo = src.layer_offsets;
        if (auto r = check_ffn("feed_forward1", lo.feed_forward1); !r.ok()) {
            return Result<AudioWeightSource>::failure(std::move(r.error));
        }
        if (auto r = check_rel("norm_pre_attn.weight", e_shape, lo.norm_pre_attn); !r.ok()) {
            return Result<AudioWeightSource>::failure(std::move(r.error));
        }
        if (auto r = check_rel("self_attn.per_dim_scale", hd_shape, lo.per_dim_scale); !r.ok()) {
            return Result<AudioWeightSource>::failure(std::move(r.error));
        }
        if (auto r = check_clipped("self_attn.q_proj", sq_shape, lo.q_proj); !r.ok()) {
            return Result<AudioWeightSource>::failure(std::move(r.error));
        }
        if (auto r = check_clipped("self_attn.k_proj", sq_shape, lo.k_proj); !r.ok()) {
            return Result<AudioWeightSource>::failure(std::move(r.error));
        }
        if (auto r = check_clipped("self_attn.v_proj", sq_shape, lo.v_proj); !r.ok()) {
            return Result<AudioWeightSource>::failure(std::move(r.error));
        }
        if (auto r = check_rel("self_attn.relative_k_proj.weight", sq_shape, lo.relative_k_proj);
            !r.ok()) {
            return Result<AudioWeightSource>::failure(std::move(r.error));
        }
        if (auto r = check_clipped("self_attn.post", sq_shape, lo.post); !r.ok()) {
            return Result<AudioWeightSource>::failure(std::move(r.error));
        }
        if (auto r = check_rel("norm_post_attn.weight", e_shape, lo.norm_post_attn); !r.ok()) {
            return Result<AudioWeightSource>::failure(std::move(r.error));
        }
        if (auto r = check_rel("lconv1d.pre_layer_norm.weight", e_shape, lo.lconv_pre_layer_norm);
            !r.ok()) {
            return Result<AudioWeightSource>::failure(std::move(r.error));
        }
        if (auto r =
                check_clipped("lconv1d.linear_start", lconv_start_shape, lo.lconv_linear_start);
            !r.ok()) {
            return Result<AudioWeightSource>::failure(std::move(r.error));
        }
        if (auto r =
                check_rel("lconv1d.depthwise_conv1d.weight", dw_shape, lo.lconv_depthwise_conv1d);
            !r.ok()) {
            return Result<AudioWeightSource>::failure(std::move(r.error));
        }
        if (auto r = check_rel("lconv1d.conv_norm.weight", e_shape, lo.lconv_conv_norm); !r.ok()) {
            return Result<AudioWeightSource>::failure(std::move(r.error));
        }
        if (auto r = check_clipped("lconv1d.linear_end", sq_shape, lo.lconv_linear_end); !r.ok()) {
            return Result<AudioWeightSource>::failure(std::move(r.error));
        }
        if (auto r = check_ffn("feed_forward2", lo.feed_forward2); !r.ok()) {
            return Result<AudioWeightSource>::failure(std::move(r.error));
        }
        if (auto r = check_rel("norm_out.weight", e_shape, lo.norm_out); !r.ok()) {
            return Result<AudioWeightSource>::failure(std::move(r.error));
        }
    }

    return Result<AudioWeightSource>::success(std::move(src));
}

[[nodiscard]] Result<warp_vision_mode_t>
resolve_vision_mode(warp_vision_mode_t requested, bool has_section, uint64_t vram_total_bytes) {
    if (!has_section) {
        if (requested == WARP_VISION_MODE_VRAM || requested == WARP_VISION_MODE_ENCODER_REGION) {
            return Result<warp_vision_mode_t>::failure(
                "vision mode requested but .warp file has no vision section");
        }
        return Result<warp_vision_mode_t>::success(WARP_VISION_MODE_DISABLED);
    }
    if (requested == WARP_VISION_MODE_AUTO) {
        return Result<warp_vision_mode_t>::success((vram_total_bytes >= kAutoVramThresholdBytes)
                                                       ? WARP_VISION_MODE_VRAM
                                                       : WARP_VISION_MODE_ENCODER_REGION);
    }
    if (requested == WARP_VISION_MODE_VRAM || requested == WARP_VISION_MODE_ENCODER_REGION ||
        requested == WARP_VISION_MODE_DISABLED) {
        return Result<warp_vision_mode_t>::success(requested);
    }
    return Result<warp_vision_mode_t>::failure("invalid warp_vision_mode_t");
}

[[nodiscard]] Result<warp_audio_mode_t>
resolve_audio_mode(warp_audio_mode_t requested, bool has_section, uint64_t vram_total_bytes) {
    if (!has_section) {
        if (requested == WARP_AUDIO_MODE_VRAM || requested == WARP_AUDIO_MODE_ENCODER_REGION) {
            return Result<warp_audio_mode_t>::failure(
                "audio mode requested but .warp file has no audio section");
        }
        return Result<warp_audio_mode_t>::success(WARP_AUDIO_MODE_DISABLED);
    }
    if (requested == WARP_AUDIO_MODE_AUTO) {
        return Result<warp_audio_mode_t>::success((vram_total_bytes >= kAutoVramThresholdBytes)
                                                      ? WARP_AUDIO_MODE_VRAM
                                                      : WARP_AUDIO_MODE_ENCODER_REGION);
    }
    if (requested == WARP_AUDIO_MODE_VRAM || requested == WARP_AUDIO_MODE_ENCODER_REGION ||
        requested == WARP_AUDIO_MODE_DISABLED) {
        return Result<warp_audio_mode_t>::success(requested);
    }
    return Result<warp_audio_mode_t>::failure("invalid warp_audio_mode_t");
}

} // namespace

Result<std::unique_ptr<EmbeddingGemma2Weights>>
EmbeddingGemma2Weights::load(const EmbeddingGemma2Options& options) {
    if (options.runtime == nullptr) {
        return Result<std::unique_ptr<EmbeddingGemma2Weights>>::failure(
            "EmbeddingGemma2Options::runtime must not be null");
    }
    if (options.model_path.empty() || options.max_context_tokens == 0U || options.max_batch == 0U) {
        return Result<std::unique_ptr<EmbeddingGemma2Weights>>::failure(
            "EmbeddingGemma2Options has invalid model_path, max_context_tokens, or max_batch");
    }

    core::PipelineBRuntime& rt = *options.runtime;
    if (const cudaError_t err = cudaSetDevice(rt.device_index()); err != cudaSuccess) {
        return Result<std::unique_ptr<EmbeddingGemma2Weights>>::failure(std::format(
            "cudaSetDevice({}) failed: {}", rt.device_index(), cudaGetErrorString(err)));
    }

    auto wf_res = WarpFile::open(options.model_path);
    if (!wf_res.ok()) {
        return Result<std::unique_ptr<EmbeddingGemma2Weights>>::failure(
            std::format("failed to open .warp file '{}': {}", options.model_path, wf_res.error));
    }
    const WarpFile& wf = *wf_res.value;
    if (wf.header().arch_id != static_cast<uint32_t>(WarpArchId::EMBEDDING_GEMMA2)) {
        return Result<std::unique_ptr<EmbeddingGemma2Weights>>::failure(
            ".warp header arch_id is not EMBEDDING_GEMMA2");
    }

    auto meta_res = wf.read_section_text("meta");
    if (!meta_res.ok()) {
        return Result<std::unique_ptr<EmbeddingGemma2Weights>>::failure(
            std::format("failed to read .warp meta: {}", meta_res.error));
    }
    auto cfg_res = parse_embedding_gemma2_config(*meta_res.value);
    if (!cfg_res.ok()) {
        return Result<std::unique_ptr<EmbeddingGemma2Weights>>::failure(std::move(cfg_res.error));
    }
    if (options.max_context_tokens >
        static_cast<uint32_t>(cfg_res.value->max_position_embeddings)) {
        return Result<std::unique_ptr<EmbeddingGemma2Weights>>::failure(
            "max_context_tokens exceeds model max_position_embeddings");
    }

    auto idx_res = wf.load_tensor_index();
    if (!idx_res.ok()) {
        return Result<std::unique_ptr<EmbeddingGemma2Weights>>::failure(
            std::format("failed to load tensors.index: {}", idx_res.error));
    }
    const WarpTensorIndex& index = *idx_res.value;

    const SectionEntry* emb_sec = wf.find_section("embeddings");
    const SectionEntry* dense_sec = wf.find_section("dense");
    if (emb_sec == nullptr || dense_sec == nullptr) {
        return Result<std::unique_ptr<EmbeddingGemma2Weights>>::failure(
            ".warp file missing required 'embeddings' or 'dense' section");
    }

    const SectionEntry* vision_sec = wf.find_section(kSectionVision);
    const SectionEntry* audio_sec = wf.find_section(kSectionAudio);
    const uint64_t vram_total = rt.prober_result().vram_total_bytes;

    auto vis_mode_res = resolve_vision_mode(
        options.vision_mode, cfg_res.value->vision.present && vision_sec != nullptr, vram_total);
    if (!vis_mode_res.ok()) {
        return Result<std::unique_ptr<EmbeddingGemma2Weights>>::failure(
            std::move(vis_mode_res.error));
    }
    auto aud_mode_res = resolve_audio_mode(
        options.audio_mode, cfg_res.value->audio.present && audio_sec != nullptr, vram_total);
    if (!aud_mode_res.ok()) {
        return Result<std::unique_ptr<EmbeddingGemma2Weights>>::failure(
            std::move(aud_mode_res.error));
    }

    auto out = std::make_unique<EmbeddingGemma2Weights>(PrivateTag{});
    out->runtime_ = &rt;
    out->config_ = std::move(*cfg_res.value);
    out->max_context_tokens_ = options.max_context_tokens;
    out->max_batch_ = options.max_batch;
    out->vision_mode_ = *vis_mode_res.value;
    out->audio_mode_ = *aud_mode_res.value;

    const EmbeddingGemma2Config& cfg = out->config_;
    StreamSyncGuard load_sync(rt.compute_stream(), /*armed=*/true);

    auto streamer_res = WarpVramStreamer::create();
    if (!streamer_res.ok()) {
        return Result<std::unique_ptr<EmbeddingGemma2Weights>>::failure(
            std::format("failed to create WarpVramStreamer: {}", streamer_res.error));
    }
    WarpVramStreamer& streamer = *streamer_res.value;

    // 1. Stream embeddings and dense into VRAM-resident VirtualArenas via O_DIRECT.
    auto emb_arena_res = stream_section_to_vram_arena(wf, "embeddings", *emb_sec, rt, streamer);
    if (!emb_arena_res.ok()) {
        return Result<std::unique_ptr<EmbeddingGemma2Weights>>::failure(
            std::move(emb_arena_res.error));
    }
    out->embed_arena_ = std::move(*emb_arena_res.value);

    auto dense_arena_res = stream_section_to_vram_arena(wf, "dense", *dense_sec, rt, streamer);
    if (!dense_arena_res.ok()) {
        return Result<std::unique_ptr<EmbeddingGemma2Weights>>::failure(
            std::move(dense_arena_res.error));
    }
    out->dense_arena_ = std::move(*dense_arena_res.value);

    const auto* emb_base = reinterpret_cast<const std::byte*>(out->embed_arena_.base_va());
    const auto* dense_base = reinterpret_cast<const std::byte*>(out->dense_arena_.base_va());
    const uint64_t emb_bytes = emb_sec->size;
    const uint64_t dense_bytes = dense_sec->size;

    const auto vocab_u64 = static_cast<uint64_t>(cfg.vocab_size);
    const auto h_u64 = static_cast<uint64_t>(cfg.hidden_size);
    const auto h_ple_u64 = static_cast<uint64_t>(cfg.hidden_size_per_layer_input);
    const auto ffn_u64 = static_cast<uint64_t>(cfg.intermediate_size);
    const auto emb_dim_u64 = static_cast<uint64_t>(cfg.embedding_dim);
    const auto ple_rows_u64 = static_cast<uint64_t>(cfg.num_hidden_layers) * h_ple_u64;

    const std::array<uint64_t, 2U> emb_shape{vocab_u64, h_u64};
    const std::array<uint64_t, 2U> ple_proj_shape{ple_rows_u64, h_u64};
    const std::array<uint64_t, 1U> h_1d{h_u64};
    const std::array<uint64_t, 1U> ple_1d{h_ple_u64};
    const std::array<uint64_t, 1U> scalar_1d{1ULL};
    const std::array<uint64_t, 2U> ple_sq_2d{h_ple_u64, h_u64};
    const std::array<uint64_t, 2U> emb_proj_2d{emb_dim_u64, h_u64};

    auto emb_ptr = resolve_bf16(index, "model.language_model.embed_tokens.weight", "embeddings",
                                emb_base, emb_bytes, emb_shape);
    auto ple_mp = resolve_bf16(index, "model.language_model.ple.per_layer_model_projection.weight",
                               "dense", dense_base, dense_bytes, ple_proj_shape);
    auto ple_pn = resolve_bf16(index, "model.language_model.ple.per_layer_projection_norm.weight",
                               "dense", dense_base, dense_bytes, ple_1d);
    auto fnorm = resolve_bf16(index, "model.language_model.norm.weight", "dense", dense_base,
                              dense_bytes, h_1d);
    auto eproj = resolve_bf16(index, "model.language_model.embedding_projection.weight", "dense",
                              dense_base, dense_bytes, emb_proj_2d);
    if (!emb_ptr.ok() || !ple_mp.ok() || !ple_pn.ok() || !fnorm.ok() || !eproj.ok()) {
        return Result<std::unique_ptr<EmbeddingGemma2Weights>>::failure(
            "failed to resolve EmbeddingGemma2 non-layer text tensors");
    }
    out->embed_table_ = static_cast<const __nv_bfloat16*>(*emb_ptr.value);
    out->ple_model_proj_w_ = static_cast<const std::byte*>(*ple_mp.value);
    out->ple_proj_norm_w_ = static_cast<const __nv_bfloat16*>(*ple_pn.value);
    out->final_norm_w_ = static_cast<const __nv_bfloat16*>(*fnorm.value);
    out->embedding_proj_w_ = static_cast<const __nv_bfloat16*>(*eproj.value);

    // 2. Resolve 24 text layers.
    std::vector<float> fp8_scale_slots;
    if (cfg.linear_precision == EmbeddingGemma2LinearPrecision::FP8) {
        fp8_scale_slots.reserve(128U);
    }

    out->layers_.resize(static_cast<size_t>(cfg.num_hidden_layers));
    int first_swa_layer = -1;
    int first_global_layer = -1;

    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const TextLayerConfig& lc = cfg.layers[static_cast<size_t>(l)];
        TextLayerWeights& lw = out->layers_[static_cast<size_t>(l)];
        lw.is_global = lc.is_global;
        lw.head_dim = lc.head_dim;
        lw.num_kv_heads = lc.num_kv_heads;
        if (!lc.is_global && first_swa_layer < 0) {
            first_swa_layer = l;
        }
        if (lc.is_global && first_global_layer < 0) {
            first_global_layer = l;
        }

        const uint64_t q_dim = static_cast<uint64_t>(cfg.attn.num_attention_heads) *
                               static_cast<uint64_t>(lc.head_dim);
        const uint64_t kv_dim =
            static_cast<uint64_t>(lc.num_kv_heads) * static_cast<uint64_t>(lc.head_dim);
        const uint64_t qkv_dim = q_dim + (2ULL * kv_dim);
        const std::array<uint64_t, 1U> hd_1d{static_cast<uint64_t>(lc.head_dim)};
        const std::string p = std::format("model.language_model.layers.{}.", l);

        auto in_ln = resolve_bf16(index, p + "input_layernorm.weight", "dense", dense_base,
                                  dense_bytes, h_1d);
        auto qkv = resolve_text_linear(index, p + "self_attn.qkv_proj.weight", cfg.linear_precision,
                                       dense_base, dense_bytes, qkv_dim, h_u64, fp8_scale_slots);
        auto qn = resolve_bf16(index, p + "self_attn.q_norm.weight", "dense", dense_base,
                               dense_bytes, hd_1d);
        auto kn = resolve_bf16(index, p + "self_attn.k_norm.weight", "dense", dense_base,
                               dense_bytes, hd_1d);
        auto op = resolve_text_linear(index, p + "self_attn.o_proj.weight", cfg.linear_precision,
                                      dense_base, dense_bytes, h_u64, q_dim, fp8_scale_slots);
        auto post_attn = resolve_bf16(index, p + "post_attention_layernorm.weight", "dense",
                                      dense_base, dense_bytes, h_1d);
        auto pre_ffn = resolve_bf16(index, p + "pre_feedforward_layernorm.weight", "dense",
                                    dense_base, dense_bytes, h_1d);
        auto dn = resolve_text_linear(index, p + "mlp.down_proj.weight", cfg.linear_precision,
                                      dense_base, dense_bytes, h_u64, ffn_u64, fp8_scale_slots);
        auto post_ffn = resolve_bf16(index, p + "post_feedforward_layernorm.weight", "dense",
                                     dense_base, dense_bytes, h_1d);
        auto ple_g = resolve_bf16(index, p + "ple_block.per_layer_input_gate.weight", "dense",
                                  dense_base, dense_bytes, ple_sq_2d);
        auto ple_p = resolve_bf16(index, p + "ple_block.per_layer_projection.weight", "dense",
                                  dense_base, dense_bytes, ple_sq_2d);
        auto ple_n = resolve_bf16(index, p + "ple_block.post_per_layer_input_norm.weight", "dense",
                                  dense_base, dense_bytes, h_1d);
        auto lsc =
            resolve_bf16(index, p + "layer_scalar", "dense", dense_base, dense_bytes, scalar_1d);
        if (!in_ln.ok() || !qkv.ok() || !qn.ok() || !kn.ok() || !op.ok() || !post_attn.ok() ||
            !pre_ffn.ok() || !dn.ok() || !post_ffn.ok() || !ple_g.ok() || !ple_p.ok() ||
            !ple_n.ok() || !lsc.ok()) {
            return Result<std::unique_ptr<EmbeddingGemma2Weights>>::failure(
                std::format("failed to resolve text layer {} tensors", l));
        }

        lw.input_layernorm_w = static_cast<const __nv_bfloat16*>(*in_ln.value);
        lw.qkv_proj = *qkv.value;
        lw.q_norm_w = static_cast<const __nv_bfloat16*>(*qn.value);
        lw.k_norm_w = static_cast<const __nv_bfloat16*>(*kn.value);
        lw.o_proj = *op.value;
        lw.post_attention_layernorm_w = static_cast<const __nv_bfloat16*>(*post_attn.value);
        lw.pre_feedforward_layernorm_w = static_cast<const __nv_bfloat16*>(*pre_ffn.value);
        lw.down_proj = *dn.value;
        lw.post_feedforward_layernorm_w = static_cast<const __nv_bfloat16*>(*post_ffn.value);
        lw.ple_input_gate_w = static_cast<const std::byte*>(*ple_g.value);
        lw.ple_projection_w = static_cast<const std::byte*>(*ple_p.value);
        lw.post_ple_norm_w = static_cast<const __nv_bfloat16*>(*ple_n.value);
        lw.layer_scalar = static_cast<const __nv_bfloat16*>(*lsc.value);

        if (index.find(p + "mlp.gate_up_proj.weight") != nullptr) {
            auto gu = resolve_text_linear(index, p + "mlp.gate_up_proj.weight",
                                          cfg.linear_precision, dense_base, dense_bytes,
                                          2ULL * ffn_u64, h_u64, fp8_scale_slots);
            if (!gu.ok()) {
                return Result<std::unique_ptr<EmbeddingGemma2Weights>>::failure(
                    std::move(gu.error));
            }
            lw.has_fused_gate_up = true;
            lw.gate_up_proj = *gu.value;
        } else {
            auto g = resolve_text_linear(index, p + "mlp.gate_proj.weight", cfg.linear_precision,
                                         dense_base, dense_bytes, ffn_u64, h_u64, fp8_scale_slots);
            auto u = resolve_text_linear(index, p + "mlp.up_proj.weight", cfg.linear_precision,
                                         dense_base, dense_bytes, ffn_u64, h_u64, fp8_scale_slots);
            if (!g.ok() || !u.ok()) {
                return Result<std::unique_ptr<EmbeddingGemma2Weights>>::failure(
                    std::format("failed to resolve split MLP gate/up weights at layer {}", l));
            }
            lw.has_fused_gate_up = false;
            lw.gate_proj = *g.value;
            lw.up_proj = *u.value;
        }
    }

    // 3. Upload 256 B-aligned FP32 per-tensor scale slots for FP8 variant into persistent scratch.
    if (!fp8_scale_slots.empty()) {
        std::vector<float> h_scales(fp8_scale_slots.size() * kScaleSlotFloats, 0.0F);
        for (size_t i = 0U; i < fp8_scale_slots.size(); ++i) {
            h_scales[i * kScaleSlotFloats] = fp8_scale_slots[i];
        }
        auto sc_alloc = ScopedPersistentScratch::allocate(
            rt.local_act_scratch(), h_scales.size() * sizeof(float), kAlign256);
        if (!sc_alloc.ok()) {
            return Result<std::unique_ptr<EmbeddingGemma2Weights>>::failure(std::format(
                "failed to allocate persistent scratch for FP8 scales: {}", sc_alloc.error));
        }
        out->fp8_scales_scratch_ = std::move(*sc_alloc.value);
        if (cudaMemcpyAsync(reinterpret_cast<void*>(out->fp8_scales_scratch_.va()), h_scales.data(),
                            h_scales.size() * sizeof(float), cudaMemcpyHostToDevice,
                            rt.compute_stream()) != cudaSuccess) {
            return Result<std::unique_ptr<EmbeddingGemma2Weights>>::failure(
                "failed to upload FP8 weight scale table");
        }
        const uint64_t scale_base_va = out->fp8_scales_scratch_.va();
        for (TextLayerWeights& lw : out->layers_) {
            patch_fp8_scale_ptr(lw.qkv_proj, scale_base_va);
            patch_fp8_scale_ptr(lw.o_proj, scale_base_va);
            if (lw.has_fused_gate_up) {
                patch_fp8_scale_ptr(lw.gate_up_proj, scale_base_va);
            } else {
                patch_fp8_scale_ptr(lw.gate_proj, scale_base_va);
                patch_fp8_scale_ptr(lw.up_proj, scale_base_va);
            }
            patch_fp8_scale_ptr(lw.down_proj, scale_base_va);
        }
    }

    // 4. Load optional vision tower per resolved vision_mode.
    if (out->vision_mode_ != WARP_VISION_MODE_DISABLED) {
        const VisionMetaConfig& vc = cfg.vision;
        out->vit_cfg_ = encoders::gemma4_vit::Gemma4ViTConfig{
            .num_layers = vc.num_layers,
            .ffn_dim = vc.intermediate_size,
            .out_dim = vc.vision_out_dim,
            .patch_size = vc.patch_size,
            .pooling_kernel_size = vc.pooling_kernel_size,
            .max_soft_tokens = vc.max_soft_tokens,
            .rope_theta = vc.rope_theta,
            .rms_norm_eps = vc.rms_norm_eps,
        };
        auto layout_res = build_vision_layout(index, vc, vision_sec->size);
        if (!layout_res.ok()) {
            return Result<std::unique_ptr<EmbeddingGemma2Weights>>::failure(
                std::move(layout_res.error));
        }
        out->vision_weights_ = std::move(*layout_res.value);

        if (out->vision_mode_ == WARP_VISION_MODE_VRAM) {
            auto va_res =
                stream_section_to_vram_arena(wf, kSectionVision, *vision_sec, rt, streamer);
            if (!va_res.ok()) {
                return Result<std::unique_ptr<EmbeddingGemma2Weights>>::failure(
                    std::move(va_res.error));
            }
            out->vision_vram_arena_ = std::move(*va_res.value);
            out->vision_weights_.is_vram_resident = true;
            out->vision_weights_.vram_base = out->vision_vram_arena_.base_va();
            out->vision_weights_.vram_total_bytes = static_cast<size_t>(vision_sec->size);
        } else {
            PinnedLoadOptions pin_opts{};
            pin_opts.register_mode = HostRegisterMode::Portable;
            auto pin_res = PinnedWarpLoader::load_section(wf, kSectionVision, pin_opts);
            if (!pin_res.ok()) {
                return Result<std::unique_ptr<EmbeddingGemma2Weights>>::failure(
                    std::format("failed to load vision section to pinned RAM: {}", pin_res.error));
            }
            out->vision_pinned_arena_ = std::move(*pin_res.value);
            out->vision_weights_.is_vram_resident = false;
            out->vision_weights_.host_base = out->vision_pinned_arena_.data();
            out->vision_weights_.host_total_bytes = out->vision_pinned_arena_.size();
            const auto reg = out->vision_pinned_arena_.registered_ranges();
            out->vision_weights_.pinned_ranges.reserve(reg.size());
            for (const auto r : reg) {
                out->vision_weights_.pinned_ranges.push_back(
                    encoders::gemma4_vit::PinnedRangeSpan{.base = r.data(), .size = r.size()});
            }
        }

        if (const warp_status_t st = encoders::gemma4_vit::Gemma4ViTEmbed2::prepare(
                out->vit_cfg_, rt.cublaslt_executor(), rt.cublaslt_pipeline(), rt.compute_stream());
            st != WARP_OK) {
            return Result<std::unique_ptr<EmbeddingGemma2Weights>>::failure(
                std::format("Gemma4ViTEmbed2::prepare failed (status={})", static_cast<int>(st)));
        }
    }

    // 5. Load optional audio tower per resolved audio_mode.
    if (out->audio_mode_ != WARP_AUDIO_MODE_DISABLED) {
        const AudioMetaConfig& ac = cfg.audio;
        out->audio_cfg_ = encoders::usm_conformer::UsmConformerConfig{
            .num_layers = ac.num_layers,
            .hidden_size = ac.hidden_size,
            .num_heads = ac.num_heads,
            .head_dim = ac.head_dim,
            .ffn_dim = ac.intermediate_size,
            .output_proj_dims = ac.output_proj_dims,
            .out_dim = ac.audio_out_dim,
            .feature_size = ac.dsp.feature_size,
            .subsampling_c0 = ac.dsp.subsampling_c0,
            .subsampling_c1 = ac.dsp.subsampling_c1,
            .conv_kernel_size = ac.dsp.conv_kernel_size,
            .attention_chunk_size = ac.attn.chunk_size,
            .attention_context_left = ac.attn.context_left,
            .attention_context_right = ac.attn.context_right,
            .max_mel_frames = ac.dsp.max_mel_frames,
            .max_soft_tokens = ac.dsp.max_soft_tokens,
            .attention_logit_cap = ac.attn.logit_cap,
            .attention_invalid_logits_value = ac.attn.invalid_logits_value,
            .gradient_clipping = ac.attn.gradient_clipping,
            .residual_weight = ac.attn.residual_weight,
            .rms_norm_eps = ac.attn.rms_norm_eps,
        };
        auto layout_res = build_audio_layout(index, ac, audio_sec->size);
        if (!layout_res.ok()) {
            return Result<std::unique_ptr<EmbeddingGemma2Weights>>::failure(
                std::move(layout_res.error));
        }
        out->audio_weights_ = std::move(*layout_res.value);

        if (out->audio_mode_ == WARP_AUDIO_MODE_VRAM) {
            auto va_res = stream_section_to_vram_arena(wf, kSectionAudio, *audio_sec, rt, streamer);
            if (!va_res.ok()) {
                return Result<std::unique_ptr<EmbeddingGemma2Weights>>::failure(
                    std::move(va_res.error));
            }
            out->audio_vram_arena_ = std::move(*va_res.value);
            out->audio_weights_.is_vram_resident = true;
            out->audio_weights_.vram_base = out->audio_vram_arena_.base_va();
            out->audio_weights_.vram_total_bytes = static_cast<size_t>(audio_sec->size);
        } else {
            PinnedLoadOptions pin_opts{};
            pin_opts.register_mode = HostRegisterMode::Portable;
            auto pin_res = PinnedWarpLoader::load_section(wf, kSectionAudio, pin_opts);
            if (!pin_res.ok()) {
                return Result<std::unique_ptr<EmbeddingGemma2Weights>>::failure(
                    std::format("failed to load audio section to pinned RAM: {}", pin_res.error));
            }
            out->audio_pinned_arena_ = std::move(*pin_res.value);
            out->audio_weights_.is_vram_resident = false;
            out->audio_weights_.host_base = out->audio_pinned_arena_.data();
            out->audio_weights_.host_total_bytes = out->audio_pinned_arena_.size();
            const auto reg = out->audio_pinned_arena_.registered_ranges();
            out->audio_weights_.pinned_ranges.reserve(reg.size());
            for (const auto r : reg) {
                out->audio_weights_.pinned_ranges.push_back(
                    encoders::usm_conformer::PinnedRangeSpan{.base = r.data(), .size = r.size()});
            }
        }

        if (const warp_status_t st = encoders::usm_conformer::UsmConformerAudio::prepare(
                out->audio_cfg_, rt.cublaslt_executor(), rt.cublaslt_pipeline(),
                rt.compute_stream());
            st != WARP_OK) {
            return Result<std::unique_ptr<EmbeddingGemma2Weights>>::failure(
                std::format("UsmConformerAudio::prepare failed (status={})", static_cast<int>(st)));
        }
    }

    // 6. Prepare non-paged attention dynamic SMEM attributes for SWA (HD=256) and Global (HD=512).
    out->swa_attn_cfg_ = attn::AttnNonPagedConfig{
        .n_head = cfg.attn.num_attention_heads,
        .n_kv = cfg.attn.swa_num_kv_heads,
        .head_dim = cfg.attn.swa_head_dim,
        .attn_scale = 1.0F,
        .mask = attn::AttnNonPagedMask::BidirectionalVarlen,
        .window_size = cfg.attn.sliding_window,
    };
    out->global_attn_cfg_ = attn::AttnNonPagedConfig{
        .n_head = cfg.attn.num_attention_heads,
        .n_kv = cfg.attn.global_num_kv_heads,
        .head_dim = cfg.attn.global_head_dim,
        .attn_scale = 1.0F,
        .mask = attn::AttnNonPagedMask::BidirectionalVarlen,
        .window_size = 0,
    };
    if (const warp_status_t st = attn::attn_nonpaged_prepare(out->swa_attn_cfg_); st != WARP_OK) {
        return Result<std::unique_ptr<EmbeddingGemma2Weights>>::failure(
            std::format("attn_nonpaged_prepare(SWA) failed (status={})", static_cast<int>(st)));
    }
    if (const warp_status_t st = attn::attn_nonpaged_prepare(out->global_attn_cfg_);
        st != WARP_OK) {
        return Result<std::unique_ptr<EmbeddingGemma2Weights>>::failure(
            std::format("attn_nonpaged_prepare(Global) failed (status={})", static_cast<int>(st)));
    }

    // 7. Prepare all text cuBLASLt plans once at load time (with Green Context warmup if active).
    const uint32_t sm_target = rt.sm_count_target();
    const CublasLtPrecision main_prec = to_cublaslt_precision(cfg.linear_precision);
    TextCublasLtKeys& k = out->cublaslt_keys_;
    k.ple_upfront_decode = make_gemm_key(CublasLtPrecision::BF16, ple_rows_u64, h_u64,
                                         CublasLtRegime::Decode, sm_target);
    k.ple_upfront_prefill = make_gemm_key(CublasLtPrecision::BF16, ple_rows_u64, h_u64,
                                          CublasLtRegime::Prefill, sm_target);
    k.ple_512_decode =
        make_gemm_key(CublasLtPrecision::BF16, h_u64, h_u64, CublasLtRegime::Decode, sm_target);
    k.ple_512_prefill =
        make_gemm_key(CublasLtPrecision::BF16, h_u64, h_u64, CublasLtRegime::Prefill, sm_target);
    k.emb_proj_decode = make_gemm_key(CublasLtPrecision::BF16, emb_dim_u64, h_u64,
                                      CublasLtRegime::Decode, sm_target);
    k.emb_proj_prefill = make_gemm_key(CublasLtPrecision::BF16, emb_dim_u64, h_u64,
                                       CublasLtRegime::Prefill, sm_target);

    const TextLayerWeights& swa_l = out->layers_[static_cast<size_t>(first_swa_layer)];
    const TextLayerWeights& glob_l = out->layers_[static_cast<size_t>(first_global_layer)];

    k.swa_qkv_decode = make_gemm_key(main_prec, swa_l.qkv_proj.n, swa_l.qkv_proj.k,
                                     CublasLtRegime::Decode, sm_target);
    k.swa_qkv_prefill = make_gemm_key(main_prec, swa_l.qkv_proj.n, swa_l.qkv_proj.k,
                                      CublasLtRegime::Prefill, sm_target);
    k.swa_o_decode =
        make_gemm_key(main_prec, swa_l.o_proj.n, swa_l.o_proj.k, CublasLtRegime::Decode, sm_target);
    k.swa_o_prefill = make_gemm_key(main_prec, swa_l.o_proj.n, swa_l.o_proj.k,
                                    CublasLtRegime::Prefill, sm_target);
    k.global_qkv_decode = make_gemm_key(main_prec, glob_l.qkv_proj.n, glob_l.qkv_proj.k,
                                        CublasLtRegime::Decode, sm_target);
    k.global_qkv_prefill = make_gemm_key(main_prec, glob_l.qkv_proj.n, glob_l.qkv_proj.k,
                                         CublasLtRegime::Prefill, sm_target);
    k.global_o_decode = make_gemm_key(main_prec, glob_l.o_proj.n, glob_l.o_proj.k,
                                      CublasLtRegime::Decode, sm_target);
    k.global_o_prefill = make_gemm_key(main_prec, glob_l.o_proj.n, glob_l.o_proj.k,
                                       CublasLtRegime::Prefill, sm_target);
    k.mlp_gu_decode =
        make_gemm_key(main_prec, 2ULL * ffn_u64, h_u64, CublasLtRegime::Decode, sm_target);
    k.mlp_gu_prefill =
        make_gemm_key(main_prec, 2ULL * ffn_u64, h_u64, CublasLtRegime::Prefill, sm_target);
    k.mlp_gate_or_up_decode =
        make_gemm_key(main_prec, ffn_u64, h_u64, CublasLtRegime::Decode, sm_target);
    k.mlp_gate_or_up_prefill =
        make_gemm_key(main_prec, ffn_u64, h_u64, CublasLtRegime::Prefill, sm_target);

    // Ensure FP8 scale table upload finishes before cuBLASLt heuristic benchmarking reads it.
    if (!fp8_scale_slots.empty() && cudaStreamSynchronize(rt.compute_stream()) != cudaSuccess) {
        return Result<std::unique_ptr<EmbeddingGemma2Weights>>::failure(
            "failed to synchronize FP8 weight scale upload");
    }

    std::vector<CublasLtPrepareSpec> specs;
    specs.reserve(16U);
    auto push_spec = [&](const CublasLtAlgoKey& key, const std::byte* w_sample,
                         const std::byte* s_sample) {
        specs.push_back(CublasLtPrepareSpec{
            .key = key,
            .weight_sample = w_sample,
            .weight_scale_sample = s_sample,
        });
    };

    push_spec(k.ple_upfront_decode, out->ple_model_proj_w_, nullptr);
    push_spec(k.ple_upfront_prefill, out->ple_model_proj_w_, nullptr);
    push_spec(k.ple_512_decode, swa_l.ple_input_gate_w, nullptr);
    push_spec(k.ple_512_prefill, swa_l.ple_input_gate_w, nullptr);
    push_spec(k.emb_proj_decode, reinterpret_cast<const std::byte*>(out->embedding_proj_w_),
              nullptr);
    push_spec(k.emb_proj_prefill, reinterpret_cast<const std::byte*>(out->embedding_proj_w_),
              nullptr);

    push_spec(k.swa_qkv_decode, swa_l.qkv_proj.data, swa_l.qkv_proj.scales);
    push_spec(k.swa_qkv_prefill, swa_l.qkv_proj.data, swa_l.qkv_proj.scales);
    push_spec(k.swa_o_decode, swa_l.o_proj.data, swa_l.o_proj.scales);
    push_spec(k.swa_o_prefill, swa_l.o_proj.data, swa_l.o_proj.scales);
    push_spec(k.global_qkv_decode, glob_l.qkv_proj.data, glob_l.qkv_proj.scales);
    push_spec(k.global_qkv_prefill, glob_l.qkv_proj.data, glob_l.qkv_proj.scales);
    push_spec(k.global_o_decode, glob_l.o_proj.data, glob_l.o_proj.scales);
    push_spec(k.global_o_prefill, glob_l.o_proj.data, glob_l.o_proj.scales);
    const LinearWeightRef* fused_gu_sample = nullptr;
    const LinearWeightRef* split_gate_sample = nullptr;
    for (const TextLayerWeights& lw : out->layers_) {
        if (lw.has_fused_gate_up && fused_gu_sample == nullptr) {
            fused_gu_sample = &lw.gate_up_proj;
        } else if (!lw.has_fused_gate_up && split_gate_sample == nullptr) {
            split_gate_sample = &lw.gate_proj;
        }
    }
    if (fused_gu_sample != nullptr) {
        push_spec(k.mlp_gu_decode, fused_gu_sample->data, fused_gu_sample->scales);
        push_spec(k.mlp_gu_prefill, fused_gu_sample->data, fused_gu_sample->scales);
    }
    if (split_gate_sample != nullptr) {
        push_spec(k.mlp_gate_or_up_decode, split_gate_sample->data, split_gate_sample->scales);
        push_spec(k.mlp_gate_or_up_prefill, split_gate_sample->data, split_gate_sample->scales);
    }

    if (const warp_status_t st = rt.cublaslt_executor().prepare(
            rt.cublaslt_pipeline(), specs, rt.compute_stream(), rt.green_ctx_active());
        st != WARP_OK) {
        return Result<std::unique_ptr<EmbeddingGemma2Weights>>::failure(
            std::format("CublasLtExecutor::prepare failed for EmbeddingGemma2 (status={})",
                        static_cast<int>(st)));
    }

    if (cudaStreamSynchronize(rt.compute_stream()) != cudaSuccess) {
        return Result<std::unique_ptr<EmbeddingGemma2Weights>>::failure(
            "cudaStreamSynchronize failed at end of EmbeddingGemma2Weights::load");
    }
    load_sync.dismiss();
    return Result<std::unique_ptr<EmbeddingGemma2Weights>>::success(std::move(out));
}

core::EmbedModelSpec EmbeddingGemma2Weights::spec() const noexcept {
    const uint64_t vram_vis = (vision_mode_ == WARP_VISION_MODE_VRAM && vision_vram_arena_.valid())
                                  ? static_cast<uint64_t>(vision_vram_arena_.usable_bytes())
                                  : 0ULL;
    const uint64_t pin_vis = (vision_mode_ == WARP_VISION_MODE_ENCODER_REGION)
                                 ? static_cast<uint64_t>(vision_pinned_arena_.mapped_size())
                                 : 0ULL;
    const uint64_t vram_aud = (audio_mode_ == WARP_AUDIO_MODE_VRAM && audio_vram_arena_.valid())
                                  ? static_cast<uint64_t>(audio_vram_arena_.usable_bytes())
                                  : 0ULL;
    const uint64_t pin_aud = (audio_mode_ == WARP_AUDIO_MODE_ENCODER_REGION)
                                 ? static_cast<uint64_t>(audio_pinned_arena_.mapped_size())
                                 : 0ULL;
    return core::EmbedModelSpec{
        .vocab_size = static_cast<uint32_t>(config_.vocab_size),
        .hidden_size = static_cast<uint32_t>(config_.hidden_size),
        .embedding_dim = static_cast<uint32_t>(config_.embedding_dim),
        .num_layers = static_cast<uint32_t>(config_.num_hidden_layers),
        .max_context_tokens = max_context_tokens_,
        .max_batch = max_batch_,
        .vram_weights_bytes = static_cast<uint64_t>(embed_arena_.usable_bytes()) +
                              static_cast<uint64_t>(dense_arena_.usable_bytes()),
        .vram_vision_bytes = vram_vis,
        .pinned_vision_bytes = pin_vis,
        .vram_audio_bytes = vram_aud,
        .pinned_audio_bytes = pin_aud,
        .pinned_ram_bytes = pin_vis + pin_aud,
        .vision_mode = vision_mode_,
        .audio_mode = audio_mode_,
        .supports_vision = config_.vision.present,
        .supports_audio = config_.audio.present,
    };
}

std::vector<VirtualArena*> EmbeddingGemma2Weights::weight_arenas() {
    std::vector<VirtualArena*> arenas;
    arenas.reserve(4U);
    if (embed_arena_.valid()) {
        arenas.push_back(&embed_arena_);
    }
    if (dense_arena_.valid()) {
        arenas.push_back(&dense_arena_);
    }
    if (vision_mode_ == WARP_VISION_MODE_VRAM && vision_vram_arena_.valid()) {
        arenas.push_back(&vision_vram_arena_);
    }
    if (audio_mode_ == WARP_AUDIO_MODE_VRAM && audio_vram_arena_.valid()) {
        arenas.push_back(&audio_vram_arena_);
    }
    return arenas;
}

} // namespace warp::models::embeddinggemma2
