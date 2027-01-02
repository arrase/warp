#include "qwen4_35b_weights.hpp"

#include "warp/checked_math.hpp"
#include "warp/gdn/gdn.hpp"
#include "warp/kernels/nvfp4_gemm.hpp"
#include "warp/warp_format.hpp"

#include <cuda_bf16.h>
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

namespace warp::models::qwen4_35b {

struct DirectExpertsLoaderCtx {
    const WarpFile* warp_file = nullptr;
    uint64_t experts_section_offset = 0ULL;
    uint32_t num_experts = 0U;
    uint64_t blob_stride_bytes = 0ULL;
    WarpVramStreamer streamer;
};

namespace {

inline constexpr uint64_t kScratchAlign = 256ULL;
inline constexpr size_t kScaleSlotFloats = kScratchAlign / sizeof(float);
inline constexpr uint64_t kMinKvArenaVaCapacityBytes = 4ULL * kGiB;
inline constexpr size_t kKvMinHeadroomPages = 2U;
inline constexpr size_t kAutoMinKvReservePages = 512U; // 1.0 GiB KV floor during auto-sizing
inline constexpr uint64_t kEmbedVramMinUsableBytes = 36ULL * kGiB;
// 248320 / 20 = 12416 (multiple of 64 so FP32 output slice offsets are 256 B-aligned for cuBLASLt).
inline constexpr uint64_t kLmHeadVocabSliceRows = 12416ULL;
inline constexpr int64_t kFp8WindowPrepareMaxM = kernels::kDefaultFp8MSwitch - 1LL;

struct StreamSyncGuard {
    cudaStream_t stream = nullptr;
    bool active = false;

    explicit StreamSyncGuard(cudaStream_t s, bool armed = true) noexcept
        : stream(s), active(armed) {}
    ~StreamSyncGuard() noexcept {
        if (active) {
            (void)cudaStreamSynchronize(stream);
        }
    }

    StreamSyncGuard(const StreamSyncGuard&) = delete;
    StreamSyncGuard& operator=(const StreamSyncGuard&) = delete;
    StreamSyncGuard(StreamSyncGuard&&) = delete;
    StreamSyncGuard& operator=(StreamSyncGuard&&) = delete;

    void dismiss() noexcept { active = false; }
};

struct Fp8ScaleTableBuilder {
    std::vector<float> host_slots; // Stride = kScaleSlotFloats (256 B) per FP8 tensor

    [[nodiscard]] size_t push(float scale) {
        const size_t slot = host_slots.size() / kScaleSlotFloats;
        host_slots.resize((slot + 1U) * kScaleSlotFloats, 0.0F);
        host_slots[slot * kScaleSlotFloats] = scale;
        return slot;
    }

    [[nodiscard]] size_t byte_size() const noexcept { return host_slots.size() * sizeof(float); }
};

[[nodiscard]] warp_status_t cuda_to_warp(cudaError_t err) noexcept {
    if (err == cudaSuccess) {
        return WARP_OK;
    }
    if (err == cudaErrorMemoryAllocation) {
        return WARP_ERR_OUT_OF_MEMORY;
    }
    return (err == cudaErrorInvalidValue) ? WARP_ERR_INVALID_ARG : WARP_ERR_CUDA;
}

template <typename T>
[[nodiscard]] Result<T*> alloc_persistent_typed(ScratchArena& scratch, size_t count,
                                                ScopedPersistentScratch& out_handle) {
    const size_t bytes =
        static_cast<size_t>(round_up_u64(std::max<size_t>(1U, count) * sizeof(T), kScratchAlign));
    auto res = ScopedPersistentScratch::allocate(scratch, bytes, kScratchAlign);
    if (!res.ok()) {
        return Result<T*>::failure(std::move(res.error));
    }
    out_handle = std::move(*res.value);
    return Result<T*>::success(reinterpret_cast<T*>(out_handle.va()));
}

[[nodiscard]] Result<qsa::QsaKvCodec> resolve_kv_codec(warp_kv_codec_t requested) {
    if (requested == WARP_KV_CODEC_AUTO) {
        return Result<qsa::QsaKvCodec>::success(qsa::QsaKvCodec::Int8);
    }
    qsa::QsaKvCodec codec = qsa::QsaKvCodec::Int8;
    if (!qsa::qsa_kv_codec_from_c(requested, codec)) {
        return Result<qsa::QsaKvCodec>::failure(
            "Qwen4-35B supports only INT8 and NVFP4_FWHT256 KV codecs (BF16 is unsupported)");
    }
    return Result<qsa::QsaKvCodec>::success(codec);
}

[[nodiscard]] ple::PlePlacement ple_placement_from_c(warp_ple_placement_t c_val) noexcept {
    switch (c_val) {
    case WARP_PLE_PLACEMENT_NVME_IOURING:
        return ple::PlePlacement::NvmeIoUring;
    case WARP_PLE_PLACEMENT_HOST_RAM:
        return ple::PlePlacement::HostRam;
    case WARP_PLE_PLACEMENT_AUTO:
    default:
        return ple::PlePlacement::Auto;
    }
}

[[nodiscard]] size_t compute_moe_min_pages(bool is_hybrid_elastic, bool vision_enabled,
                                           size_t encoder_borrow_pages,
                                           size_t target_moe_pages) noexcept {
    if (is_hybrid_elastic) {
        return 0U;
    }
    if (!vision_enabled || encoder_borrow_pages == 0U) {
        return target_moe_pages;
    }
    return (target_moe_pages > encoder_borrow_pages) ? (target_moe_pages - encoder_borrow_pages)
                                                     : 0U;
}

[[nodiscard]] size_t compute_bounded_kv_max_pages(uint64_t required_bytes, int max_chunk_tokens,
                                                  uint32_t block_tokens, int num_layers,
                                                  bool enable_prefix_cache,
                                                  size_t arena_max_pages) noexcept {
    const size_t req_pages = std::max<size_t>(
        1U, static_cast<size_t>(round_up_u64(required_bytes, kVmmPageBytes) / kVmmPageBytes));
    const uint64_t cow_bytes =
        ceil_div_u64(static_cast<uint64_t>(max_chunk_tokens), static_cast<uint64_t>(block_tokens)) *
        static_cast<uint64_t>(num_layers) * static_cast<uint64_t>(kKvSubBlock64KiB);
    const size_t cow_pages =
        static_cast<size_t>(round_up_u64(cow_bytes, kVmmPageBytes) / kVmmPageBytes) + 1U;
    const size_t headroom = enable_prefix_cache
                                ? std::max({kKvMinHeadroomPages, req_pages / 8U, cow_pages})
                                : kKvMinHeadroomPages;
    return std::min(arena_max_pages, req_pages + headroom);
}

[[nodiscard]] Result<const void*>
resolve_tensor_typed(const WarpTensorIndex& index, std::string_view name,
                     std::string_view expected_section, WarpCodec expected_codec,
                     const std::byte* section_base, uint64_t section_bytes,
                     std::span<const uint64_t> expected_shape) {
    const WarpTensorDesc* desc = index.find(name);
    if (desc == nullptr) {
        return Result<const void*>::failure(
            std::format("missing tensor '{}' in tensors.index", name));
    }
    if (desc->section != expected_section) {
        return Result<const void*>::failure(std::format(
            "tensor '{}' in section '{}' (expected '{}')", name, desc->section, expected_section));
    }
    if (desc->codec != expected_codec) {
        return Result<const void*>::failure(
            std::format("tensor '{}' has codec '{}' (expected '{}')", name,
                        warp_codec_name(desc->codec), warp_codec_name(expected_codec)));
    }
    if (desc->shape.size() != expected_shape.size() ||
        !std::equal(desc->shape.begin(), desc->shape.end(), expected_shape.begin())) {
        return Result<const void*>::failure(std::format("tensor '{}' shape mismatch", name));
    }
    uint64_t end_off = 0ULL;
    if (!checked_add_u64(desc->data_offset, desc->data_size, end_off) || end_off > section_bytes) {
        return Result<const void*>::failure(
            std::format("tensor '{}' payload exceeds section '{}'", name, expected_section));
    }
    return Result<const void*>::success(static_cast<const void*>(section_base + desc->data_offset));
}

struct PendingFp8Ref {
    Fp8WeightView* view = nullptr;
    size_t scale_slot = 0U;
};

[[nodiscard]] Result<bool>
resolve_fp8_tensor(const WarpTensorIndex& index, std::string_view name, const std::byte* dense_base,
                   uint64_t dense_bytes, int64_t expected_n, int64_t expected_k,
                   Fp8ScaleTableBuilder& scale_builder, std::vector<PendingFp8Ref>& pending,
                   Fp8WeightView& out_view, uint64_t& active_bytes_accum) {
    const WarpTensorDesc* desc = index.find(name);
    if (desc == nullptr) {
        return Result<bool>::failure(std::format("missing FP8 tensor '{}' in tensors.index", name));
    }
    if (desc->section != "dense" || desc->codec != WarpCodec::FP8) {
        return Result<bool>::failure(std::format("tensor '{}' expected dense/FP8", name));
    }
    if (desc->shape.size() != 2U || desc->shape[0] != static_cast<uint64_t>(expected_n) ||
        desc->shape[1] != static_cast<uint64_t>(expected_k)) {
        return Result<bool>::failure(
            std::format("tensor '{}' expected shape [{}, {}]", name, expected_n, expected_k));
    }
    if (!std::isfinite(desc->global_scale) || desc->global_scale <= 0.0F) {
        return Result<bool>::failure(
            std::format("FP8 tensor '{}' missing finite positive global_scale", name));
    }
    uint64_t end_off = 0ULL;
    if (!checked_add_u64(desc->data_offset, desc->data_size, end_off) || end_off > dense_bytes) {
        return Result<bool>::failure(
            std::format("FP8 tensor '{}' payload exceeds dense section", name));
    }
    const size_t slot = scale_builder.push(desc->global_scale);
    out_view = Fp8WeightView{
        .codes = reinterpret_cast<const uint8_t*>(dense_base + desc->data_offset),
        .d_scale_inv = nullptr,
        .host_scale_inv = desc->global_scale,
        .n = expected_n,
        .k = expected_k,
    };
    pending.push_back(PendingFp8Ref{.view = &out_view, .scale_slot = slot});
    active_bytes_accum += desc->data_size;
    return Result<bool>::success(true);
}

[[nodiscard]] Result<bool> resolve_hc_weights(const WarpTensorIndex& index, std::string_view pfx,
                                              const std::byte* dense_base, uint64_t dense_bytes,
                                              int64_t hc_hidden, int64_t hc_lowrank,
                                              int64_t hc_count, bool has_inject,
                                              Fp8ScaleTableBuilder& scale_builder,
                                              std::vector<PendingFp8Ref>& pending,
                                              HcWeightViews& out, uint64_t& active_bytes_accum) {
    const std::array<uint64_t, 1U> norm_shape{static_cast<uint64_t>(hc_hidden)};
    auto norm_res = resolve_tensor_typed(index, std::string(pfx) + "hc_norm.weight", "dense",
                                         WarpCodec::BF16, dense_base, dense_bytes, norm_shape);
    if (!norm_res.ok()) {
        return Result<bool>::failure(std::move(norm_res.error));
    }
    out.hc_norm_w = static_cast<const __nv_bfloat16*>(*norm_res.value);
    active_bytes_accum += static_cast<uint64_t>(hc_hidden) * sizeof(uint16_t);

    if (auto r = resolve_fp8_tensor(index, std::string(pfx) + "input_mix_weight_down.weight",
                                    dense_base, dense_bytes, hc_lowrank, hc_hidden, scale_builder,
                                    pending, out.mix_down, active_bytes_accum);
        !r.ok()) {
        return r;
    }
    if (auto r = resolve_fp8_tensor(index, std::string(pfx) + "input_mix_weight_up.weight",
                                    dense_base, dense_bytes, hc_hidden, hc_lowrank, scale_builder,
                                    pending, out.mix_up, active_bytes_accum);
        !r.ok()) {
        return r;
    }

    if (has_inject) {
        const std::array<uint64_t, 2U> inj_shape{static_cast<uint64_t>(hc_count),
                                                 static_cast<uint64_t>(hc_hidden)};
        auto inj_res =
            resolve_tensor_typed(index, std::string(pfx) + "block_inject_weight.weight", "dense",
                                 WarpCodec::BF16, dense_base, dense_bytes, inj_shape);
        if (!inj_res.ok()) {
            return Result<bool>::failure(std::move(inj_res.error));
        }
        out.block_inject_w = static_cast<const __nv_bfloat16*>(*inj_res.value);
        active_bytes_accum += static_cast<uint64_t>(hc_count * hc_hidden) * sizeof(uint16_t);
    } else {
        out.block_inject_w = nullptr;
    }
    return Result<bool>::success(true);
}

[[nodiscard]] Result<std::pair<size_t, size_t>>
resolve_vision_bf16_offset(const WarpTensorIndex& index, std::string_view name,
                           uint64_t section_bytes, std::span<const uint64_t> expected_shape) {
    const WarpTensorDesc* desc = index.find(name);
    if (desc == nullptr) {
        return Result<std::pair<size_t, size_t>>::failure(
            std::format("missing vision tensor '{}' in tensors.index", name));
    }
    if (desc->section != kSectionVision || desc->codec != WarpCodec::BF16) {
        return Result<std::pair<size_t, size_t>>::failure(
            std::format("vision tensor '{}' expected vision/BF16", name));
    }
    if (desc->shape.size() != expected_shape.size() ||
        !std::equal(desc->shape.begin(), desc->shape.end(), expected_shape.begin())) {
        return Result<std::pair<size_t, size_t>>::failure(
            std::format("vision tensor '{}' shape mismatch", name));
    }
    uint64_t end_off = 0ULL;
    if ((desc->data_offset % encoders::qwen_vit::kQwenVisionAlignBytes) != 0ULL ||
        !checked_add_u64(desc->data_offset, desc->data_size, end_off) || end_off > section_bytes) {
        return Result<std::pair<size_t, size_t>>::failure(
            std::format("vision tensor '{}' alignment/bounds violation", name));
    }
    return Result<std::pair<size_t, size_t>>::success(
        {static_cast<size_t>(desc->data_offset), static_cast<size_t>(desc->data_size)});
}

[[nodiscard]] encoders::qwen_vit::QwenViTConfig
make_qwen_vit_config(const Qwen4VisionMetaConfig& v) {
    return encoders::qwen_vit::QwenViTConfig{
        .num_layers = v.num_layers,
        .hidden_size = v.hidden_size,
        .num_heads = v.num_heads,
        .head_dim = v.head_dim,
        .padded_head_dim = v.padded_head_dim,
        .intermediate_size = v.intermediate_size,
        .out_hidden_size = v.out_hidden_size,
        .patch_size = v.patch_size,
        .spatial_merge_size = v.spatial_merge_size,
        .temporal_patch_size = v.temporal_patch_size,
        .num_position_embeddings = v.num_position_embeddings,
        .rope_theta = v.rope_theta,
        .ln_eps = v.ln_eps,
        .max_patches = v.max_patches(),
        .non_layer_bytes = v.layout.non_layer_bytes,
        .max_layer_bytes = v.layout.max_layer_bytes,
        .merger_offset = v.layout.merger_offset,
        .merger_bytes = v.layout.merger_bytes,
        .layer_offsets = v.layout.layer_offsets,
        .layer_sizes = v.layout.layer_sizes,
        .encoder_borrow_pages = v.layout.encoder_borrow_pages,
    };
}

[[nodiscard]] Result<encoders::qwen_vit::QwenViTWeightSource>
build_qwen_vit_weight_source_layout(const WarpTensorIndex& index, const Qwen4VisionMetaConfig& vcfg,
                                    uint64_t section_bytes) {
    encoders::qwen_vit::QwenViTWeightSource src{};
    const uint64_t h = vcfg.hidden_size;
    const uint64_t ffn = vcfg.intermediate_size;
    const uint64_t out_h = vcfg.out_hidden_size;
    const uint64_t merge_area =
        static_cast<uint64_t>(vcfg.spatial_merge_size) * vcfg.spatial_merge_size;
    const uint64_t merged_h = h * merge_area;

    const std::array<uint64_t, 5U> proj_w_shape{h, vcfg.in_channels, vcfg.temporal_patch_size,
                                                vcfg.patch_size, vcfg.patch_size};
    const std::array<uint64_t, 1U> h_shape{h};
    const std::array<uint64_t, 2U> pos_shape{vcfg.num_position_embeddings, h};

    auto pw = resolve_vision_bf16_offset(index, "model.visual.patch_embed.proj.weight",
                                         section_bytes, proj_w_shape);
    auto pb = resolve_vision_bf16_offset(index, "model.visual.patch_embed.proj.bias", section_bytes,
                                         h_shape);
    auto pe = resolve_vision_bf16_offset(index, "model.visual.pos_embed.weight", section_bytes,
                                         pos_shape);
    if (!pw.ok() || !pb.ok() || !pe.ok()) {
        return Result<encoders::qwen_vit::QwenViTWeightSource>::failure(
            "failed to resolve QwenViT non-layer tensors in 'vision' section");
    }
    src.non_layer = encoders::qwen_vit::QwenViTNonLayerOffsets{
        .patch_embed_proj_w = pw.value->first,
        .patch_embed_proj_w_bytes = pw.value->second,
        .patch_embed_proj_b = pb.value->first,
        .pos_embed_w = pe.value->first,
        .pos_embed_w_bytes = pe.value->second,
    };

    const std::array<uint64_t, 2U> qkv_w_shape{3ULL * h, h};
    const std::array<uint64_t, 1U> qkv_b_shape{3ULL * h};
    const std::array<uint64_t, 2U> proj_shape{h, h};
    const std::array<uint64_t, 2U> fc1_w_shape{ffn, h};
    const std::array<uint64_t, 1U> fc1_b_shape{ffn};
    const std::array<uint64_t, 2U> fc2_w_shape{h, ffn};

    src.layers.resize(vcfg.num_layers);
    for (uint32_t l = 0U; l < vcfg.num_layers; ++l) {
        const size_t base = static_cast<size_t>(vcfg.layout.layer_offsets[l]);
        const size_t sz = static_cast<size_t>(vcfg.layout.layer_sizes[l]);
        if ((base % encoders::qwen_vit::kQwenVisionAlignBytes) != 0U || base + sz > section_bytes) {
            return Result<encoders::qwen_vit::QwenViTWeightSource>::failure(
                std::format("QwenViT layer {} blob out of bounds", l));
        }
        src.layers[l] = encoders::qwen_vit::QwenEncoderLayerBlob{
            .byte_offset = base,
            .byte_size = sz,
        };

        const std::string pfx = std::format("model.visual.blocks.{}.", l);
        auto rel = [&](std::string_view suffix, std::span<const uint64_t> shape) -> Result<size_t> {
            auto r =
                resolve_vision_bf16_offset(index, pfx + std::string(suffix), section_bytes, shape);
            if (!r.ok()) {
                return Result<size_t>::failure(std::move(r.error));
            }
            if (r.value->first < base || (r.value->first + r.value->second) > (base + sz)) {
                return Result<size_t>::failure(
                    std::format("QwenViT tensor '{}' outside block {} blob", suffix, l));
            }
            return Result<size_t>::success(r.value->first - base);
        };

        auto n1w = rel("norm1.weight", h_shape);
        auto n1b = rel("norm1.bias", h_shape);
        auto qkvw = rel("attn.qkv.weight", qkv_w_shape);
        auto qkvb = rel("attn.qkv.bias", qkv_b_shape);
        auto prjw = rel("attn.proj.weight", proj_shape);
        auto prjb = rel("attn.proj.bias", h_shape);
        auto n2w = rel("norm2.weight", h_shape);
        auto n2b = rel("norm2.bias", h_shape);
        auto m1w = rel("mlp.linear_fc1.weight", fc1_w_shape);
        auto m1b = rel("mlp.linear_fc1.bias", fc1_b_shape);
        auto m2w = rel("mlp.linear_fc2.weight", fc2_w_shape);
        auto m2b = rel("mlp.linear_fc2.bias", h_shape);
        if (!n1w.ok() || !n1b.ok() || !qkvw.ok() || !qkvb.ok() || !prjw.ok() || !prjb.ok() ||
            !n2w.ok() || !n2b.ok() || !m1w.ok() || !m1b.ok() || !m2w.ok() || !m2b.ok()) {
            return Result<encoders::qwen_vit::QwenViTWeightSource>::failure(
                std::format("failed to resolve QwenViT block {} tensors", l));
        }

        const encoders::qwen_vit::QwenViTBlockOffsets bo{
            .norm1_w = *n1w.value,
            .norm1_b = *n1b.value,
            .qkv_w = *qkvw.value,
            .qkv_b = *qkvb.value,
            .proj_w = *prjw.value,
            .proj_b = *prjb.value,
            .norm2_w = *n2w.value,
            .norm2_b = *n2b.value,
            .mlp_fc1_w = *m1w.value,
            .mlp_fc1_b = *m1b.value,
            .mlp_fc2_w = *m2w.value,
            .mlp_fc2_b = *m2b.value,
        };
        if (l == 0U) {
            src.block_offsets = bo;
        } else if (std::memcmp(&src.block_offsets, &bo, sizeof(bo)) != 0) {
            return Result<encoders::qwen_vit::QwenViTWeightSource>::failure(
                std::format("QwenViT block {} intra-blob layout diverges from block 0", l));
        }
    }

    const size_t m_base = static_cast<size_t>(vcfg.layout.merger_offset);
    const size_t m_sz = static_cast<size_t>(vcfg.layout.merger_bytes);
    if ((m_base % encoders::qwen_vit::kQwenVisionAlignBytes) != 0U ||
        m_base + m_sz > section_bytes) {
        return Result<encoders::qwen_vit::QwenViTWeightSource>::failure(
            "QwenViT merger blob out of bounds");
    }
    src.merger_offset = m_base;
    src.merger_bytes = m_sz;

    const std::array<uint64_t, 2U> m_fc1_w_shape{merged_h, merged_h};
    const std::array<uint64_t, 1U> m_fc1_b_shape{merged_h};
    const std::array<uint64_t, 2U> m_fc2_w_shape{out_h, merged_h};
    const std::array<uint64_t, 1U> m_fc2_b_shape{out_h};

    auto mrel = [&](std::string_view name, std::span<const uint64_t> shape) -> Result<size_t> {
        auto r = resolve_vision_bf16_offset(index, name, section_bytes, shape);
        if (!r.ok()) {
            return Result<size_t>::failure(std::move(r.error));
        }
        if (r.value->first < m_base || (r.value->first + r.value->second) > (m_base + m_sz)) {
            return Result<size_t>::failure(
                std::format("QwenViT merger tensor '{}' outside merger blob", name));
        }
        return Result<size_t>::success(r.value->first - m_base);
    };

    auto mnw = mrel("model.visual.merger.norm.weight", h_shape);
    auto mnb = mrel("model.visual.merger.norm.bias", h_shape);
    auto mf1w = mrel("model.visual.merger.linear_fc1.weight", m_fc1_w_shape);
    auto mf1b = mrel("model.visual.merger.linear_fc1.bias", m_fc1_b_shape);
    auto mf2w = mrel("model.visual.merger.linear_fc2.weight", m_fc2_w_shape);
    auto mf2b = mrel("model.visual.merger.linear_fc2.bias", m_fc2_b_shape);
    if (!mnw.ok() || !mnb.ok() || !mf1w.ok() || !mf1b.ok() || !mf2w.ok() || !mf2b.ok()) {
        return Result<encoders::qwen_vit::QwenViTWeightSource>::failure(
            "failed to resolve QwenViT merger tensors");
    }
    src.merger_offsets = encoders::qwen_vit::QwenViTMergerOffsets{
        .norm_w = *mnw.value,
        .norm_b = *mnb.value,
        .fc1_w = *mf1w.value,
        .fc1_b = *mf1b.value,
        .fc2_w = *mf2w.value,
        .fc2_b = *mf2b.value,
    };
    return Result<encoders::qwen_vit::QwenViTWeightSource>::success(std::move(src));
}

// Slice-aware H2D copy for PinnedWarpLoader arenas registered in 32 MiB cudaHostRegister chunks.
[[nodiscard]] warp_status_t pinned_copy_expert_h2d_async(MoeTransferContext* raw_ctx,
                                                         VmmDevicePtr dst_va,
                                                         const std::byte* src_host, size_t bytes,
                                                         VmmStreamHandle stream) noexcept {
    if (bytes == 0U) {
        return WARP_OK;
    }
    const auto* arena = reinterpret_cast<const PinnedWarpArena*>(raw_ctx);
    if (arena == nullptr || dst_va == 0ULL || src_host == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    const auto ranges = arena->registered_ranges();
    if (ranges.empty()) {
        return WARP_ERR_INVALID_ARG;
    }
    const auto it_next =
        std::ranges::upper_bound(ranges, src_host, std::less<>{},
                                 [](const std::span<std::byte> r) noexcept { return r.data(); });
    if (it_next == ranges.begin()) {
        return WARP_ERR_INVALID_ARG;
    }

    auto it = std::prev(it_next);
    auto* dst = reinterpret_cast<std::byte*>(static_cast<uintptr_t>(dst_va));
    const std::byte* cur_src = src_host;
    size_t remaining = bytes;
    const auto cu_stream = reinterpret_cast<cudaStream_t>(stream);

    while (remaining > 0U) {
        if (it == ranges.end()) {
            return WARP_ERR_INVALID_ARG;
        }
        const std::byte* const slice_begin = it->data();
        const std::byte* const slice_end = slice_begin + it->size();
        if (cur_src < slice_begin || cur_src >= slice_end) {
            return WARP_ERR_INVALID_ARG;
        }
        const size_t avail = static_cast<size_t>(slice_end - cur_src);
        const size_t chunk = std::min(remaining, avail);
        if (const cudaError_t err =
                cudaMemcpyAsync(dst, cur_src, chunk, cudaMemcpyHostToDevice, cu_stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
        dst += chunk;
        cur_src += chunk;
        remaining -= chunk;
        ++it;
    }
    return WARP_OK;
}

[[nodiscard]] warp_status_t direct_load_expert_to_vram(MoeTransferContext* raw_ctx, uint32_t layer,
                                                       uint32_t expert, VmmDevicePtr dst_va,
                                                       size_t bytes,
                                                       VmmStreamHandle /*stream*/) noexcept {
    auto* ctx = reinterpret_cast<DirectExpertsLoaderCtx*>(raw_ctx);
    if (ctx == nullptr || ctx->warp_file == nullptr || dst_va == 0ULL ||
        bytes != ctx->blob_stride_bytes || expert >= ctx->num_experts) {
        return WARP_ERR_INVALID_ARG;
    }
    const uint64_t flat = (static_cast<uint64_t>(layer) * ctx->num_experts) + expert;
    const uint64_t file_off = ctx->experts_section_offset + (flat * ctx->blob_stride_bytes);
    auto sr = ctx->streamer.stream_range_into(
        *ctx->warp_file, file_off, bytes, bytes,
        reinterpret_cast<void*>(static_cast<uintptr_t>(dst_va)), bytes);
    return sr.ok() ? WARP_OK : WARP_ERR_IO;
}

[[nodiscard]] warp_vision_mode_t
resolve_initial_vision_mode(const Qwen4_35bOptions& options, const PhysicalPageReservoir& reservoir,
                            size_t full_moe_pages, size_t global_kv_max_pages,
                            const SectionEntry* vision_sec) noexcept {
    if (options.scheduler.vision_mode != WARP_VISION_MODE_AUTO) {
        return options.scheduler.vision_mode;
    }
    if (options.scheduler.is_hybrid_elastic) {
        return WARP_VISION_MODE_ENCODER_REGION;
    }
    const uint64_t max_res = reservoir.max_pages();
    const size_t in_use = reservoir.in_use_pages();
    const size_t avail_pages =
        (max_res > static_cast<uint64_t>(in_use)) ? static_cast<size_t>(max_res - in_use) : 0U;
    const size_t vision_pages =
        static_cast<size_t>(round_up_u64(vision_sec->size, kVmmPageBytes) / kVmmPageBytes);
    const size_t kv_reserve = std::max(kAutoMinKvReservePages, global_kv_max_pages);
    if (avail_pages >= full_moe_pages + kv_reserve + vision_pages) {
        return WARP_VISION_MODE_VRAM;
    }
    return WARP_VISION_MODE_ENCODER_REGION;
}

[[nodiscard]] size_t resolve_target_moe_pages(const Qwen4_35bOptions& options,
                                              const PhysicalPageReservoir& reservoir,
                                              size_t full_moe_pages,
                                              size_t global_kv_max_pages) noexcept {
    if (options.scheduler.moe_max_pages > 0U) {
        return std::min(options.scheduler.moe_max_pages, full_moe_pages);
    }
    if (options.scheduler.moe_vram_budget_bytes > 0ULL) {
        return std::min<size_t>(
            static_cast<size_t>(options.scheduler.moe_vram_budget_bytes / kVmmPageBytes),
            full_moe_pages);
    }
    const uint64_t max_res = reservoir.max_pages();
    const size_t in_use = reservoir.in_use_pages();
    const size_t avail_pages =
        (max_res > static_cast<uint64_t>(in_use)) ? static_cast<size_t>(max_res - in_use) : 0U;
    const size_t kv_reserve = std::max(kAutoMinKvReservePages, global_kv_max_pages);
    if (avail_pages <= kv_reserve) {
        const size_t min_kv = std::min(avail_pages, global_kv_max_pages);
        return std::min(full_moe_pages, avail_pages - min_kv);
    }
    return std::min(full_moe_pages, avail_pages - kv_reserve);
}

[[nodiscard]] Result<bool> prepare_fp8_pair(core::PipelineARuntime& rt, uint64_t n, uint64_t k,
                                            const Fp8WeightView& sample,
                                            CublasLtOutputDtype out_dtype,
                                            CublasLtAlgoKey* out_decode_key = nullptr,
                                            CublasLtAlgoKey* out_prefill_key = nullptr) {
    const uint32_t sm_target = rt.cublaslt_pipeline().sm_count_target();
    const std::array<CublasLtRegime, 2U> regimes{CublasLtRegime::Decode, CublasLtRegime::Prefill};
    for (const CublasLtRegime regime : regimes) {
        const CublasLtAlgoKey key{
            .precision = CublasLtPrecision::FP8,
            .n = n,
            .k = k,
            .regime = regime,
            .output_dtype = out_dtype,
            .output_layout = CublasLtOutputLayout::RowMajor,
            .pointer_mode = CublasLtPointerMode::Host,
            .sm_count_target = sm_target,
        };
        if (regime == CublasLtRegime::Decode && out_decode_key != nullptr) {
            *out_decode_key = key;
        }
        if (regime == CublasLtRegime::Prefill && out_prefill_key != nullptr) {
            *out_prefill_key = key;
        }
        if (rt.cublaslt_executor().cache().contains(key)) {
            continue;
        }
        const CublasLtPrepareSpec spec{
            .key = key,
            .weight_sample = reinterpret_cast<const std::byte*>(sample.codes),
            .weight_scale_sample = reinterpret_cast<const std::byte*>(sample.d_scale_inv),
        };
        if (const warp_status_t st = rt.cublaslt_executor().prepare_one(rt.cublaslt_pipeline(),
                                                                        spec, rt.compute_stream());
            st != WARP_OK) {
            return Result<bool>::failure(
                std::format("CublasLtExecutor::prepare_one failed for FP8 [{}, {}] (status={})", n,
                            k, static_cast<int>(st)));
        }
    }
    return Result<bool>::success(true);
}

[[nodiscard]] Result<bool> verify_ple_hash_tables(const WarpTensorIndex& tensor_idx,
                                                  const Qwen4_35bConfig& cfg, int ple_layer_idx,
                                                  const std::byte* dense_base, uint64_t dense_bytes,
                                                  cudaStream_t stream,
                                                  ple::PleNGramHasher& out_hasher) {
    const ple::PleConfig ple_cfg = cfg.to_ple_config();
    const uint32_t ngram_size = ple_cfg.ngram_size;
    const uint32_t num_heads = ple::ple_ngram_heads(ple_cfg);
    const std::string pfx =
        std::format("model.language_model.layers.{}.ple.ple_embedding.", ple_layer_idx);

    const std::array<uint64_t, 1U> mult_shape{ngram_size};
    const std::array<uint64_t, 1U> head_shape{num_heads};
    auto mult_r = resolve_tensor_typed(tensor_idx, pfx + "layer_multipliers", "dense",
                                       WarpCodec::I64, dense_base, dense_bytes, mult_shape);
    auto off_r = resolve_tensor_typed(tensor_idx, pfx + "ngram_heads_offsets", "dense",
                                      WarpCodec::I64, dense_base, dense_bytes, head_shape);
    auto vsz_r = resolve_tensor_typed(tensor_idx, pfx + "ngram_heads_vocab_sizes", "dense",
                                      WarpCodec::I64, dense_base, dense_bytes, head_shape);
    if (!mult_r.ok() || !off_r.ok() || !vsz_r.ok()) {
        return Result<bool>::failure("missing PLE n-gram I64 hash table tensors in dense section");
    }

    std::vector<int64_t> h_mult(ngram_size);
    std::vector<int64_t> h_off(num_heads);
    std::vector<int64_t> h_vsz(num_heads);
    StreamSyncGuard sync_guard(stream, /*armed=*/true);
    if (cudaMemcpyAsync(h_mult.data(), *mult_r.value, h_mult.size() * sizeof(int64_t),
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaMemcpyAsync(h_off.data(), *off_r.value, h_off.size() * sizeof(int64_t),
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaMemcpyAsync(h_vsz.data(), *vsz_r.value, h_vsz.size() * sizeof(int64_t),
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
        return Result<bool>::failure("failed to read PLE I64 hash tables from device");
    }
    sync_guard.dismiss();

    ple::PleNGramTables expected{};
    expected.layer_multipliers.resize(ngram_size);
    expected.head_offsets.resize(num_heads);
    expected.head_vocab_sizes.resize(num_heads);
    for (uint32_t i = 0U; i < ngram_size; ++i) {
        if (h_mult[i] <= 0LL) {
            return Result<bool>::failure("non-positive PLE layer_multiplier in .warp");
        }
        expected.layer_multipliers[i] = static_cast<uint64_t>(h_mult[i]);
    }
    uint64_t total_vocab = 0ULL;
    for (uint32_t h = 0U; h < num_heads; ++h) {
        if (h_off[h] < 0LL || h_vsz[h] <= 0LL) {
            return Result<bool>::failure("invalid PLE ngram head offset/vocab_size in .warp");
        }
        expected.head_offsets[h] = static_cast<uint64_t>(h_off[h]);
        expected.head_vocab_sizes[h] = static_cast<uint64_t>(h_vsz[h]);
        total_vocab += expected.head_vocab_sizes[h];
    }
    expected.total_vocab_size = total_vocab;
    expected.padded_vocab_size = cfg.ple.row_count;

    if (const warp_status_t st = out_hasher.init(ple_cfg, &expected); st != WARP_OK) {
        return Result<bool>::failure(std::format(
            "PLE hash table verification against .warp failed (status={})", static_cast<int>(st)));
    }
    return Result<bool>::success(true);
}

} // namespace

Qwen4_35bWeights::Qwen4_35bWeights(PrivateTag) noexcept {}

Qwen4_35bWeights::~Qwen4_35bWeights() noexcept {
    ple_.io_worker.close();
    moe_.moe_arena.reset();
    if (moe_.copy_stream != nullptr) {
        (void)cudaStreamSynchronize(moe_.copy_stream);
        if (moe_.copy_stream_registered && runtime_ != nullptr) {
            (void)runtime_->quiescer().unregister_stream(
                reinterpret_cast<VmmStreamHandle>(moe_.copy_stream));
            moe_.copy_stream_registered = false;
        }
        (void)cudaStreamDestroy(moe_.copy_stream);
        moe_.copy_stream = nullptr;
    }
    recurrent_.gdn_pool.reset();
}

warp_status_t Qwen4_35bWeights::allocate_slot_state_buffers(int max_batch) {
    if (runtime_ == nullptr || max_batch <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    ScratchArena& scratch = runtime_->scratch_arena();
    const uint32_t max_slots = static_cast<uint32_t>(max_batch);
    const uint64_t ple_conv_bytes = ple::compute_ple_conv_state_bytes(meta_.ple_cfg, max_slots);
    const bool has_spec = recurrent_.max_spec_steps > 0U;
    const uint64_t ple_stage_bytes =
        has_spec
            ? ple::compute_ple_conv_stage_bytes(meta_.ple_cfg, max_slots, recurrent_.max_spec_steps)
            : 0ULL;
    const size_t qsa_layer_stride = static_cast<size_t>(
        round_up_u64(static_cast<uint64_t>(max_slots) * meta_.qsa_tail_layout.bytes_per_slot_layer,
                     kScratchAlign));
    const size_t qsa_total_bytes =
        qsa_layer_stride * static_cast<size_t>(meta_.config.schedule.num_qsa_layers);
    if (ple_conv_bytes == 0ULL || (has_spec && ple_stage_bytes == 0ULL) || qsa_total_bytes == 0U) {
        return WARP_ERR_INVALID_ARG;
    }

    ScopedPersistentScratch new_ple_conv;
    ScopedPersistentScratch new_ple_stage;
    ScopedPersistentScratch new_qsa_tail;
    auto c_res = alloc_persistent_typed<__nv_bfloat16>(scratch, ple_conv_bytes / sizeof(uint16_t),
                                                       new_ple_conv);
    if (!c_res.ok()) {
        return WARP_REFUSED_CAPACITY;
    }
    __nv_bfloat16* new_stage_ptr = nullptr;
    if (has_spec) {
        auto s_res = alloc_persistent_typed<__nv_bfloat16>(
            scratch, ple_stage_bytes / sizeof(uint16_t), new_ple_stage);
        if (!s_res.ok()) {
            return WARP_REFUSED_CAPACITY;
        }
        new_stage_ptr = *s_res.value;
    }
    auto q_res = alloc_persistent_typed<std::byte>(scratch, qsa_total_bytes, new_qsa_tail);
    if (!q_res.ok()) {
        return WARP_REFUSED_CAPACITY;
    }

    const cudaStream_t stream = runtime_->compute_stream();
    if (cudaMemsetAsync(*c_res.value, 0, static_cast<size_t>(ple_conv_bytes), stream) !=
            cudaSuccess ||
        (has_spec && cudaMemsetAsync(new_stage_ptr, 0, static_cast<size_t>(ple_stage_bytes),
                                     stream) != cudaSuccess) ||
        cudaMemsetAsync(*q_res.value, 0, qsa_total_bytes, stream) != cudaSuccess) {
        return WARP_ERR_CUDA;
    }

    arenas_.ple_conv_state_scratch = std::move(new_ple_conv);
    arenas_.ple_conv_stage_scratch = std::move(new_ple_stage);
    arenas_.qsa_tail_states_scratch = std::move(new_qsa_tail);
    recurrent_.d_ple_conv_state = *c_res.value;
    recurrent_.d_ple_conv_stage = new_stage_ptr;
    recurrent_.ple_conv_slot_elems = static_cast<size_t>(
        ple::compute_ple_conv_state_bytes(meta_.ple_cfg, 1U) / sizeof(uint16_t));
    recurrent_.ple_stage_slot_elems =
        has_spec ? static_cast<size_t>(ple::compute_ple_conv_stage_bytes(
                                           meta_.ple_cfg, 1U, recurrent_.max_spec_steps) /
                                       sizeof(uint16_t))
                 : 0U;
    recurrent_.d_qsa_tail_states = *q_res.value;
    recurrent_.qsa_tail_layer_stride_bytes = qsa_layer_stride;
    return WARP_OK;
}

Result<std::unique_ptr<Qwen4_35bWeights>> Qwen4_35bWeights::load(const Qwen4_35bOptions& options) {
    if (options.runtime == nullptr) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
            "Qwen4_35bOptions::runtime must not be null");
    }
    if (options.warp_path.empty()) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
            "Qwen4_35bOptions::warp_path must not be empty");
    }
    if (options.scheduler.max_context_tokens <= 0 || options.scheduler.max_chunk_tokens <= 0 ||
        options.scheduler.max_batch <= 0) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
            "Qwen4_35bOptions::scheduler has invalid dimensions");
    }

    auto kv_codec_res = resolve_kv_codec(options.scheduler.kv_codec);
    if (!kv_codec_res.ok()) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(std::move(kv_codec_res.error));
    }

    auto file_res = WarpFile::open(options.warp_path);
    if (!file_res.ok()) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(std::format(
            "failed to open .warp file '{}': {}", options.warp_path.string(), file_res.error));
    }

    auto out = std::make_unique<Qwen4_35bWeights>(PrivateTag{});
    out->runtime_ = options.runtime;
    out->warp_file_ = std::move(*file_res.value);
    const WarpFile& warp_file = out->warp_file_;

    auto meta_res = warp_file.read_section_text("meta");
    if (!meta_res.ok()) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
            std::format("failed to read .warp meta section: {}", meta_res.error));
    }
    auto vocab_res = WarpVocabTable::load_from_warp(warp_file);
    if (!vocab_res.ok()) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
            std::format("failed to load .warp tokenizer: {}", vocab_res.error));
    }
    auto cfg_res = parse_qwen4_35b_config(*meta_res.value, &(*vocab_res.value));
    if (!cfg_res.ok()) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(std::move(cfg_res.error));
    }
    auto idx_res = warp_file.load_tensor_index();
    if (!idx_res.ok()) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
            std::format("failed to load tensors.index: {}", idx_res.error));
    }
    auto layout_text_res = warp_file.read_section_text(kSectionExpertsLayout);
    if (!layout_text_res.ok()) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
            std::format("failed to read experts.layout: {}", layout_text_res.error));
    }
    auto moe_layout_res = parse_moe_layout_json(*layout_text_res.value);
    if (!moe_layout_res.ok()) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
            std::format("failed to parse experts.layout: {}", moe_layout_res.error));
    }

    out->meta_.vocab = std::move(*vocab_res.value);
    out->meta_.config = std::move(*cfg_res.value);
    out->meta_.moe_blob_layout = std::move(*moe_layout_res.value);

    const Qwen4_35bConfig& cfg = out->meta_.config;
    const MoeExpertBlobLayout& mlay = out->meta_.moe_blob_layout;
    if (options.scheduler.max_context_tokens > cfg.vocab.max_position_embeddings) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
            std::format("max_context_tokens ({}) exceeds max_position_embeddings ({})",
                        options.scheduler.max_context_tokens, cfg.vocab.max_position_embeddings));
    }
    if (mlay.codec != WarpCodec::NVFP4_PLANES || mlay.activation != MoeActivation::SwiGlu ||
        mlay.router_policy != MoeRouterPolicy::SoftmaxTopK ||
        mlay.num_layers != static_cast<uint32_t>(cfg.text.num_hidden_layers) ||
        mlay.num_experts != static_cast<uint32_t>(cfg.moe.num_experts) ||
        mlay.top_k != static_cast<uint32_t>(cfg.moe.num_experts_per_tok) ||
        mlay.hidden_size != static_cast<uint32_t>(cfg.text.hidden_size) ||
        mlay.intermediate_size != static_cast<uint32_t>(cfg.moe.moe_intermediate_size) ||
        mlay.blob_stride_bytes == 0ULL || (mlay.blob_stride_bytes % kWarpAlign4K) != 0ULL) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
            "experts.layout geometry/codec mismatch against Qwen4-35B NVFP4_PLANES specification");
    }

    const SectionEntry* dense_sec = warp_file.find_section("dense");
    const SectionEntry* emb_sec = warp_file.find_section("embeddings");
    const SectionEntry* exp_sec = warp_file.find_section(kSectionExperts);
    const SectionEntry* exp_scales_sec = warp_file.find_section(kSectionExpertsScales);
    const SectionEntry* ple_sec = warp_file.find_section(kSectionPle);
    if (dense_sec == nullptr || emb_sec == nullptr || exp_sec == nullptr ||
        exp_scales_sec == nullptr || ple_sec == nullptr) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
            ".warp missing required dense/embeddings/experts/experts.scales/ple section");
    }
    if (exp_sec->size < mlay.total_experts_bytes ||
        exp_scales_sec->size < mlay.experts_scales_bytes) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
            "experts or experts.scales section smaller than experts.layout declaration");
    }

    // Read experts.scales ([40, 256, 3] FP32) and experts.prof on host.
    auto scales_bytes_res = warp_file.read_section_bytes(kSectionExpertsScales);
    if (!scales_bytes_res.ok() || scales_bytes_res.value->size() < mlay.experts_scales_bytes) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
            "failed to read experts.scales section");
    }
    const size_t num_scale_floats = static_cast<size_t>(mlay.experts_scales_bytes / sizeof(float));
    out->tensors_.host_experts_scales.resize(num_scale_floats);
    std::memcpy(out->tensors_.host_experts_scales.data(), scales_bytes_res.value->data(),
                static_cast<size_t>(mlay.experts_scales_bytes));

    if (warp_file.find_section(kSectionExpertsProf) != nullptr) {
        auto prof_bytes_res = warp_file.read_section_bytes(kSectionExpertsProf);
        if (!prof_bytes_res.ok()) {
            return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
                std::format("failed to read experts.prof: {}", prof_bytes_res.error));
        }
        auto prof_res = parse_moe_prof(*prof_bytes_res.value, mlay.num_layers, mlay.num_experts);
        if (!prof_res.ok()) {
            return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
                std::format("failed to parse experts.prof: {}", prof_res.error));
        }
        out->tensors_.seed_frequencies = std::move(prof_res.value->frequencies);
    }

    core::PipelineARuntime& rt = *options.runtime;
    const int sm_count = static_cast<int>(rt.prober_result().sm_count);
    out->meta_.gdn_cfg = cfg.to_gdn_config();
    out->meta_.qsa_cfg = cfg.to_qsa_config(*kv_codec_res.value);
    out->meta_.hc_cfg = cfg.to_hc_config();
    out->meta_.hc_cfg.small_m_max_tokens = static_cast<uint32_t>(kernels::kMoeMaxColdTokens);
    out->meta_.ple_cfg = cfg.to_ple_config();
    out->meta_.layer_tap_cfg = hc::LayerTapConfig{
        .tap_layers = {20U, 24U, 28U, 32U, 36U, 0U, 0U, 0U},
        .num_tap_layers = 5U,
        .hidden_size = static_cast<uint32_t>(cfg.text.hidden_size),
        .prefill_lane_capacity = 2048U,
        .decode_lane_capacity = 64U,
    };
    if (qsa::compute_qsa_kv_block_geometry(out->meta_.qsa_cfg, out->meta_.qsa_kv_geom) != WARP_OK ||
        qsa::compute_qsa_tail_state_layout(out->meta_.qsa_cfg, out->meta_.qsa_tail_layout,
                                           qsa::kQsaMaxSpecWindow) != WARP_OK) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
            "failed to compute QSA KV block and tail state geometry");
    }

    out->meta_.fp8_cal = kernels::default_fp8_gemm_calibration(sm_count);
    out->recurrent_.max_spec_steps =
        (options.scheduler.speculative == WARP_SPECULATIVE_DISABLED) ? 0U : qsa::kQsaMaxSpecWindow;
    out->meta_.moe_cal = kernels::calibrate_moe_dispatch_from_roofline(
        sm_count, rt.prober_result().bf16_tflops, rt.prober_result().int8_tops);
    out->meta_.moe_geom = kernels::MoeLayerGeometry{
        .hidden_size = cfg.text.hidden_size,
        .intermediate_size = cfg.moe.moe_intermediate_size,
        .num_experts = cfg.moe.num_experts,
        .top_k = cfg.moe.num_experts_per_tok,
        .codec = WarpCodec::NVFP4_PLANES,
        .activation = MoeActivation::SwiGlu,
        .router_policy = MoeRouterPolicy::SoftmaxTopK,
        .norm_topk_prob = cfg.moe.norm_topk_prob,
        .router_rms_eps = cfg.text.rms_norm_eps,
    };

    // 1. Stream dense section into VirtualArena (~2.185 GiB).
    const uint64_t dense_va_bytes = round_up_u64(dense_sec->size, kVmmPageBytes);
    auto dense_arena_res = VirtualArena::create(rt.reservoir(), rt.quiescer(),
                                                VirtualArenaConfig{.virtual_bytes = dense_va_bytes,
                                                                   .trailing_guard_pages = 1U,
                                                                   .internal_guard_pages = {}});
    if (!dense_arena_res.ok()) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
            std::format("failed to reserve dense VirtualArena: {}", dense_arena_res.error));
    }
    out->arenas_.dense_arena = std::move(*dense_arena_res.value);
    if (const warp_status_t st =
            out->arenas_.dense_arena.map_range(0U, out->arenas_.dense_arena.usable_pages());
        st != WARP_OK) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(std::format(
            "failed to map dense VirtualArena pages (status={})", static_cast<int>(st)));
    }
    if (auto sr = WarpVramStreamer::stream_section(
            warp_file, "dense", reinterpret_cast<void*>(out->arenas_.dense_arena.base_va()),
            out->arenas_.dense_arena.usable_bytes());
        !sr.ok()) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
            std::format("failed to stream dense section to VRAM: {}", sr.error));
    }

    // 2. Resolve all dense tensors + collect FP8 global_scales + upcast GDN A_log/dt_bias.
    const WarpTensorIndex& tensor_idx = *idx_res.value;
    const auto* dense_base = reinterpret_cast<const std::byte*>(out->arenas_.dense_arena.base_va());
    const uint64_t dense_bytes = dense_sec->size;
    const auto hidden = static_cast<int64_t>(cfg.text.hidden_size);
    const auto hc_hidden = static_cast<int64_t>(cfg.text.hc_count) * hidden;
    const auto hc_lowrank = static_cast<int64_t>(cfg.text.hc_lowrank);
    const auto vocab = static_cast<int64_t>(cfg.vocab.vocab_size);
    const auto gdn_qkv_dim =
        static_cast<int64_t>(2 * cfg.gdn.linear_num_key_heads * cfg.gdn.linear_key_head_dim +
                             cfg.gdn.linear_num_value_heads * cfg.gdn.linear_value_head_dim);
    const auto gdn_v_dim =
        static_cast<int64_t>(cfg.gdn.linear_num_value_heads * cfg.gdn.linear_value_head_dim);
    const auto qsa_q_dim = static_cast<int64_t>(cfg.text.num_attention_heads * cfg.text.head_dim);
    const auto qsa_kv_dim = static_cast<int64_t>(cfg.text.num_key_value_heads * cfg.text.head_dim);
    const auto idx_qk_dim = static_cast<int64_t>(
        (cfg.qsa.indexer_n_heads + cfg.qsa.indexer_kv_heads) * cfg.qsa.indexer_head_dim);
    const auto shared_inter = static_cast<int64_t>(cfg.moe.shared_expert_intermediate_size);

    Fp8ScaleTableBuilder fp8_scales;
    std::vector<PendingFp8Ref> pending_fp8;
    pending_fp8.reserve(512U);
    uint64_t active_weight_bytes = 0ULL;

    struct PendingGdnBf16Vec {
        const __nv_bfloat16* d_src = nullptr;
        const float** dst_ptr = nullptr;
        size_t slot_idx = 0U;
    };
    std::vector<PendingGdnBf16Vec> pending_gdn_vecs;
    pending_gdn_vecs.reserve(static_cast<size_t>(cfg.schedule.num_gdn_layers) * 2U);

    out->tensors_.layers.resize(static_cast<size_t>(cfg.text.num_hidden_layers));
    int ple_layer_idx = -1;
    for (int l = 0; l < cfg.text.num_hidden_layers; ++l) {
        Qwen4LayerWeights& lw = out->tensors_.layers[static_cast<size_t>(l)];
        lw.is_qsa = cfg.schedule.is_qsa_layer[static_cast<size_t>(l)];
        lw.gdn_idx = cfg.schedule.gdn_layer_index[static_cast<size_t>(l)];
        lw.qsa_idx = cfg.schedule.qsa_layer_index[static_cast<size_t>(l)];
        lw.is_ple = cfg.schedule.is_ple_layer[static_cast<size_t>(l)];

        const std::string pfx = std::format("model.language_model.layers.{}.", l);
        if (auto r = resolve_hc_weights(tensor_idx, pfx + "attn_hyper_connection.", dense_base,
                                        dense_bytes, hc_hidden, hc_lowrank, cfg.text.hc_count, true,
                                        fp8_scales, pending_fp8, lw.attn_hc, active_weight_bytes);
            !r.ok()) {
            return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(std::move(r.error));
        }
        if (auto r = resolve_hc_weights(tensor_idx, pfx + "mlp_hyper_connection.", dense_base,
                                        dense_bytes, hc_hidden, hc_lowrank, cfg.text.hc_count, true,
                                        fp8_scales, pending_fp8, lw.mlp_hc, active_weight_bytes);
            !r.ok()) {
            return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(std::move(r.error));
        }

        if (!lw.is_qsa) {
            const std::string lp = pfx + "linear_attn.";
            if (auto r = resolve_fp8_tensor(tensor_idx, lp + "in_proj_qkv.weight", dense_base,
                                            dense_bytes, gdn_qkv_dim, hidden, fp8_scales,
                                            pending_fp8, lw.gdn.in_proj_qkv, active_weight_bytes);
                !r.ok()) {
                return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(std::move(r.error));
            }
            if (auto r = resolve_fp8_tensor(tensor_idx, lp + "in_proj_z.weight", dense_base,
                                            dense_bytes, gdn_v_dim, hidden, fp8_scales, pending_fp8,
                                            lw.gdn.in_proj_z, active_weight_bytes);
                !r.ok()) {
                return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(std::move(r.error));
            }
            if (auto r = resolve_fp8_tensor(tensor_idx, lp + "out_proj.weight", dense_base,
                                            dense_bytes, hidden, gdn_v_dim, fp8_scales, pending_fp8,
                                            lw.gdn.out_proj, active_weight_bytes);
                !r.ok()) {
                return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(std::move(r.error));
            }
            const std::array<uint64_t, 2U> ab_shape{
                static_cast<uint64_t>(cfg.gdn.linear_num_value_heads),
                static_cast<uint64_t>(hidden)};
            const std::array<uint64_t, 3U> conv_shape{
                static_cast<uint64_t>(gdn_qkv_dim), 1ULL,
                static_cast<uint64_t>(cfg.gdn.linear_conv_kernel_dim)};
            const std::array<uint64_t, 1U> vh_shape{
                static_cast<uint64_t>(cfg.gdn.linear_num_value_heads)};
            const std::array<uint64_t, 1U> norm_shape{
                static_cast<uint64_t>(cfg.gdn.linear_value_head_dim)};

            auto pa = resolve_tensor_typed(tensor_idx, lp + "in_proj_a.weight", "dense",
                                           WarpCodec::BF16, dense_base, dense_bytes, ab_shape);
            auto pb = resolve_tensor_typed(tensor_idx, lp + "in_proj_b.weight", "dense",
                                           WarpCodec::BF16, dense_base, dense_bytes, ab_shape);
            auto cw = resolve_tensor_typed(tensor_idx, lp + "conv1d.weight", "dense",
                                           WarpCodec::BF16, dense_base, dense_bytes, conv_shape);
            auto al = resolve_tensor_typed(tensor_idx, lp + "A_log", "dense", WarpCodec::BF16,
                                           dense_base, dense_bytes, vh_shape);
            auto dt = resolve_tensor_typed(tensor_idx, lp + "dt_bias", "dense", WarpCodec::BF16,
                                           dense_base, dense_bytes, vh_shape);
            auto nw = resolve_tensor_typed(tensor_idx, lp + "norm.weight", "dense", WarpCodec::BF16,
                                           dense_base, dense_bytes, norm_shape);
            if (!pa.ok() || !pb.ok() || !cw.ok() || !al.ok() || !dt.ok() || !nw.ok()) {
                return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
                    std::format("layer {} missing required GDN BF16 weights", l));
            }
            lw.gdn.in_proj_a_w = static_cast<const __nv_bfloat16*>(*pa.value);
            lw.gdn.in_proj_b_w = static_cast<const __nv_bfloat16*>(*pb.value);
            lw.gdn.conv1d_w = static_cast<const __nv_bfloat16*>(*cw.value);
            lw.gdn.norm_w = static_cast<const __nv_bfloat16*>(*nw.value);
            pending_gdn_vecs.push_back(PendingGdnBf16Vec{
                .d_src = static_cast<const __nv_bfloat16*>(*al.value),
                .dst_ptr = &lw.gdn.a_log_f32,
                .slot_idx = pending_gdn_vecs.size(),
            });
            pending_gdn_vecs.push_back(PendingGdnBf16Vec{
                .d_src = static_cast<const __nv_bfloat16*>(*dt.value),
                .dst_ptr = &lw.gdn.dt_bias_f32,
                .slot_idx = pending_gdn_vecs.size(),
            });
            active_weight_bytes +=
                (2ULL * static_cast<uint64_t>(cfg.gdn.linear_num_value_heads * hidden) +
                 static_cast<uint64_t>(gdn_qkv_dim * cfg.gdn.linear_conv_kernel_dim)) *
                sizeof(uint16_t);
        } else {
            const std::string sp = pfx + "self_attn.";
            if (auto r = resolve_fp8_tensor(tensor_idx, sp + "q_proj.weight", dense_base,
                                            dense_bytes, 2LL * qsa_q_dim, hidden, fp8_scales,
                                            pending_fp8, lw.qsa.q_proj, active_weight_bytes);
                !r.ok()) {
                return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(std::move(r.error));
            }
            if (auto r = resolve_fp8_tensor(tensor_idx, sp + "k_proj.weight", dense_base,
                                            dense_bytes, qsa_kv_dim, hidden, fp8_scales,
                                            pending_fp8, lw.qsa.k_proj, active_weight_bytes);
                !r.ok()) {
                return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(std::move(r.error));
            }
            if (auto r = resolve_fp8_tensor(tensor_idx, sp + "v_proj.weight", dense_base,
                                            dense_bytes, qsa_kv_dim, hidden, fp8_scales,
                                            pending_fp8, lw.qsa.v_proj, active_weight_bytes);
                !r.ok()) {
                return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(std::move(r.error));
            }
            if (auto r = resolve_fp8_tensor(tensor_idx, sp + "o_proj.weight", dense_base,
                                            dense_bytes, hidden, qsa_q_dim, fp8_scales, pending_fp8,
                                            lw.qsa.o_proj, active_weight_bytes);
                !r.ok()) {
                return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(std::move(r.error));
            }
            if (auto r = resolve_fp8_tensor(tensor_idx, sp + "indexer.index_qk_proj.weight",
                                            dense_base, dense_bytes, idx_qk_dim, hidden, fp8_scales,
                                            pending_fp8, lw.qsa.index_qk_proj, active_weight_bytes);
                !r.ok()) {
                return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(std::move(r.error));
            }
            const std::array<uint64_t, 1U> hd_shape{static_cast<uint64_t>(cfg.text.head_dim)};
            const std::array<uint64_t, 1U> ihd_shape{
                static_cast<uint64_t>(cfg.qsa.indexer_head_dim)};
            auto qn = resolve_tensor_typed(tensor_idx, sp + "q_norm.weight", "dense",
                                           WarpCodec::BF16, dense_base, dense_bytes, hd_shape);
            auto kn = resolve_tensor_typed(tensor_idx, sp + "k_norm.weight", "dense",
                                           WarpCodec::BF16, dense_base, dense_bytes, hd_shape);
            auto iqn = resolve_tensor_typed(tensor_idx, sp + "indexer.q_layernorm.weight", "dense",
                                            WarpCodec::BF16, dense_base, dense_bytes, ihd_shape);
            auto ikn = resolve_tensor_typed(tensor_idx, sp + "indexer.k_layernorm.weight", "dense",
                                            WarpCodec::BF16, dense_base, dense_bytes, ihd_shape);
            if (!qn.ok() || !kn.ok() || !iqn.ok() || !ikn.ok()) {
                return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
                    std::format("layer {} missing required QSA norm weights", l));
            }
            lw.qsa.q_norm_w = static_cast<const __nv_bfloat16*>(*qn.value);
            lw.qsa.k_norm_w = static_cast<const __nv_bfloat16*>(*kn.value);
            lw.qsa.index_q_norm_w = static_cast<const __nv_bfloat16*>(*iqn.value);
            lw.qsa.index_k_norm_w = static_cast<const __nv_bfloat16*>(*ikn.value);
        }

        if (lw.is_ple) {
            ple_layer_idx = l;
            lw.ple.present = true;
            const std::string pp = pfx + "ple.";
            const auto ple_dim = static_cast<int64_t>(cfg.ple.ple_embed_dim);
            if (auto r = resolve_fp8_tensor(tensor_idx, pp + "key_proj.weight", dense_base,
                                            dense_bytes, hc_hidden, ple_dim, fp8_scales,
                                            pending_fp8, lw.ple.key_proj, active_weight_bytes);
                !r.ok()) {
                return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(std::move(r.error));
            }
            if (auto r = resolve_fp8_tensor(tensor_idx, pp + "value_proj.weight", dense_base,
                                            dense_bytes, hidden, ple_dim, fp8_scales, pending_fp8,
                                            lw.ple.value_proj, active_weight_bytes);
                !r.ok()) {
                return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(std::move(r.error));
            }
            const std::array<uint64_t, 1U> hch_shape{static_cast<uint64_t>(hc_hidden)};
            const std::array<uint64_t, 3U> pconv_shape{
                static_cast<uint64_t>(hc_hidden), 1ULL,
                static_cast<uint64_t>(cfg.ple.ple_conv_kernel_size)};
            auto nk = resolve_tensor_typed(tensor_idx, pp + "norm_key.weight", "dense",
                                           WarpCodec::BF16, dense_base, dense_bytes, hch_shape);
            auto nq = resolve_tensor_typed(tensor_idx, pp + "norm_query.weight", "dense",
                                           WarpCodec::BF16, dense_base, dense_bytes, hch_shape);
            auto nc = resolve_tensor_typed(tensor_idx, pp + "norm_conv.weight", "dense",
                                           WarpCodec::BF16, dense_base, dense_bytes, hch_shape);
            auto pc = resolve_tensor_typed(tensor_idx, pp + "conv1d.weight", "dense",
                                           WarpCodec::BF16, dense_base, dense_bytes, pconv_shape);
            if (!nk.ok() || !nq.ok() || !nc.ok() || !pc.ok()) {
                return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
                    std::format("layer {} missing required PLE norm/conv weights", l));
            }
            lw.ple.norm_key_w = static_cast<const __nv_bfloat16*>(*nk.value);
            lw.ple.norm_query_w = static_cast<const __nv_bfloat16*>(*nq.value);
            lw.ple.norm_conv_w = static_cast<const __nv_bfloat16*>(*nc.value);
            lw.ple.conv1d_w = static_cast<const __nv_bfloat16*>(*pc.value);
        }

        // MoE router + gated shared_expert
        const std::array<uint64_t, 2U> gate_shape{static_cast<uint64_t>(cfg.moe.num_experts),
                                                  static_cast<uint64_t>(hidden)};
        const std::array<uint64_t, 2U> sgate_shape{1ULL, static_cast<uint64_t>(hidden)};
        auto rg = resolve_tensor_typed(tensor_idx, pfx + "mlp.gate.weight", "dense",
                                       WarpCodec::BF16, dense_base, dense_bytes, gate_shape);
        auto sg = resolve_tensor_typed(tensor_idx, pfx + "mlp.shared_expert_gate.weight", "dense",
                                       WarpCodec::BF16, dense_base, dense_bytes, sgate_shape);
        if (!rg.ok() || !sg.ok()) {
            return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
                std::format("layer {} missing MoE gate or shared_expert_gate weight", l));
        }
        lw.mlp.router_gate_w = static_cast<const __nv_bfloat16*>(*rg.value);
        lw.mlp.shared_gate_w = static_cast<const __nv_bfloat16*>(*sg.value);
        if (auto r =
                resolve_fp8_tensor(tensor_idx, pfx + "mlp.shared_expert.gate_up_proj.weight",
                                   dense_base, dense_bytes, 2LL * shared_inter, hidden, fp8_scales,
                                   pending_fp8, lw.mlp.shared_gate_up_proj, active_weight_bytes);
            !r.ok()) {
            return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(std::move(r.error));
        }
        if (auto r = resolve_fp8_tensor(tensor_idx, pfx + "mlp.shared_expert.down_proj.weight",
                                        dense_base, dense_bytes, hidden, shared_inter, fp8_scales,
                                        pending_fp8, lw.mlp.shared_down_proj, active_weight_bytes);
            !r.ok()) {
            return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(std::move(r.error));
        }

        active_weight_bytes +=
            static_cast<uint64_t>(cfg.moe.num_experts * hidden) * sizeof(uint16_t);
        active_weight_bytes +=
            static_cast<uint64_t>(cfg.moe.num_experts_per_tok) * mlay.payload_bytes;
    }

    // Final hyper_connection_mixer (NO separate norm.weight) + FP8 lm_head.
    if (auto r = resolve_hc_weights(tensor_idx, "model.language_model.hyper_connection_mixer.",
                                    dense_base, dense_bytes, hc_hidden, hc_lowrank,
                                    cfg.text.hc_count, false, fp8_scales, pending_fp8,
                                    out->tensors_.final_hc, active_weight_bytes);
        !r.ok()) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(std::move(r.error));
    }
    if (auto r = resolve_fp8_tensor(tensor_idx, "model.language_model.lm_head.weight", dense_base,
                                    dense_bytes, vocab, hidden, fp8_scales, pending_fp8,
                                    out->tensors_.lm_head, active_weight_bytes);
        !r.ok()) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(std::move(r.error));
    }

    if (ple_layer_idx < 0) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
            "Qwen4-35B requires at least one PLE layer");
    }

    // Upload 256 B-aligned FP8 device scale table and patch all Fp8WeightView::d_scale_inv.
    auto fp8_sc_res = alloc_persistent_typed<float>(
        rt.scratch_arena(), fp8_scales.host_slots.size(), out->arenas_.fp8_scales_scratch);
    if (!fp8_sc_res.ok()) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(std::format(
            "VA_Scratch persistent slice exhausted for FP8 scales: {}", fp8_sc_res.error));
    }
    float* const d_fp8_scales_base = *fp8_sc_res.value;
    {
        StreamSyncGuard sync_g(rt.compute_stream(), true);
        if (cudaMemcpyAsync(d_fp8_scales_base, fp8_scales.host_slots.data(), fp8_scales.byte_size(),
                            cudaMemcpyHostToDevice, rt.compute_stream()) != cudaSuccess ||
            cudaStreamSynchronize(rt.compute_stream()) != cudaSuccess) {
            return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
                "failed to upload FP8 scale table to device");
        }
        sync_g.dismiss();
    }
    for (const PendingFp8Ref& ref : pending_fp8) {
        ref.view->d_scale_inv = d_fp8_scales_base + (ref.scale_slot * kScaleSlotFloats);
    }

    // Upcast 30L GDN A_log & dt_bias from BF16 [32] to FP32 [32] in persistent scratch.
    const size_t n_v_heads = static_cast<size_t>(cfg.gdn.linear_num_value_heads);
    const size_t gdn_vec_stride_floats =
        static_cast<size_t>(round_up_u64(n_v_heads * sizeof(float), kScratchAlign) / sizeof(float));
    std::vector<float> h_gdn_params_f32(pending_gdn_vecs.size() * gdn_vec_stride_floats, 0.0F);
    std::vector<uint16_t> h_bf16_tmp(n_v_heads);
    for (const PendingGdnBf16Vec& item : pending_gdn_vecs) {
        if (cudaMemcpyAsync(h_bf16_tmp.data(), item.d_src, n_v_heads * sizeof(uint16_t),
                            cudaMemcpyDeviceToHost, rt.compute_stream()) != cudaSuccess ||
            cudaStreamSynchronize(rt.compute_stream()) != cudaSuccess) {
            return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
                "failed to read GDN A_log/dt_bias BF16 tensor for FP32 conversion");
        }
        float* const dst = h_gdn_params_f32.data() + (item.slot_idx * gdn_vec_stride_floats);
        for (size_t i = 0U; i < n_v_heads; ++i) {
            const uint32_t f32_bits = static_cast<uint32_t>(h_bf16_tmp[i]) << 16U;
            float f32_val = 0.0F;
            std::memcpy(&f32_val, &f32_bits, sizeof(f32_val));
            dst[i] = f32_val;
        }
    }
    auto gdn_p_res = alloc_persistent_typed<float>(rt.scratch_arena(), h_gdn_params_f32.size(),
                                                   out->arenas_.gdn_params_f32_scratch);
    if (!gdn_p_res.ok()) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
            "VA_Scratch persistent slice exhausted for GDN FP32 A_log/dt_bias");
    }
    {
        StreamSyncGuard sync_g(rt.compute_stream(), true);
        if (cudaMemcpyAsync(*gdn_p_res.value, h_gdn_params_f32.data(),
                            h_gdn_params_f32.size() * sizeof(float), cudaMemcpyHostToDevice,
                            rt.compute_stream()) != cudaSuccess ||
            cudaStreamSynchronize(rt.compute_stream()) != cudaSuccess) {
            return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
                "failed to upload GDN FP32 A_log/dt_bias to device");
        }
        sync_g.dismiss();
    }
    for (const PendingGdnBf16Vec& item : pending_gdn_vecs) {
        *item.dst_ptr = (*gdn_p_res.value) + (item.slot_idx * gdn_vec_stride_floats);
    }

    // Upload QSA M-RoPE inv_freq [rotary_dim / 2] FP32.
    std::vector<float> h_inv_freq;
    if (qsa::compute_mrope_inv_freq(out->meta_.qsa_cfg, h_inv_freq) != WARP_OK) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
            "failed to compute QSA M-RoPE inv_freq");
    }
    auto invf_res = alloc_persistent_typed<float>(rt.scratch_arena(), h_inv_freq.size(),
                                                  out->arenas_.qsa_inv_freq_scratch);
    if (!invf_res.ok()) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
            "VA_Scratch persistent slice exhausted for QSA inv_freq");
    }
    out->tensors_.d_qsa_inv_freq = *invf_res.value;
    if (cudaMemcpyAsync(*invf_res.value, h_inv_freq.data(), h_inv_freq.size() * sizeof(float),
                        cudaMemcpyHostToDevice, rt.compute_stream()) != cudaSuccess) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
            "failed to upload QSA inv_freq to device");
    }

    // Upload experts.scales [40, 256, 3] FP32 to persistent scratch.
    auto es_res =
        alloc_persistent_typed<float>(rt.scratch_arena(), out->tensors_.host_experts_scales.size(),
                                      out->arenas_.experts_scales_scratch);
    if (!es_res.ok()) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
            "VA_Scratch persistent slice exhausted for experts.scales");
    }
    out->tensors_.d_experts_scales = *es_res.value;
    if (cudaMemcpyAsync(*es_res.value, out->tensors_.host_experts_scales.data(),
                        static_cast<size_t>(mlay.experts_scales_bytes), cudaMemcpyHostToDevice,
                        rt.compute_stream()) != cudaSuccess) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
            "failed to upload experts.scales to device");
    }

    // Verify PLE hash tables against dense section I64 tensors.
    if (auto pr = verify_ple_hash_tables(tensor_idx, cfg, ple_layer_idx, dense_base, dense_bytes,
                                         rt.compute_stream(), out->ple_.hasher);
        !pr.ok()) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(std::move(pr.error));
    }

    // Initialize PLE backing (NVME_IOURING or HOST_RAM via resolve_ple_placement).
    out->ple_.section_offset = ple_sec->offset;
    out->ple_.section_size = ple_sec->size;
    if (const warp_status_t pst = out->set_ple_placement(options.scheduler.ple_placement);
        pst != WARP_OK) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
            std::format("failed to initialize PLE backing (status={})", static_cast<int>(pst)));
    }

    // Create Global QSA KvArena (0 SWA layers) and GdnStatePool (30 layers).
    const uint64_t kv_arena_va_bytes =
        std::max(kMinKvArenaVaCapacityBytes,
                 round_up_u64(rt.prober_result().vram_usable_bytes, kVmmPageBytes));
    const size_t kv_arena_max_pages = static_cast<size_t>(kv_arena_va_bytes / kVmmPageBytes);
    const uint64_t global_req_bytes = qsa::compute_qsa_kv_vram_bytes(
        out->meta_.qsa_cfg, static_cast<uint32_t>(cfg.schedule.num_qsa_layers),
        static_cast<uint64_t>(options.scheduler.max_context_tokens),
        static_cast<uint32_t>(options.scheduler.max_batch));
    const size_t global_max_pages = compute_bounded_kv_max_pages(
        global_req_bytes, options.scheduler.max_chunk_tokens,
        out->meta_.qsa_kv_geom.tokens_per_kv_block, cfg.schedule.num_qsa_layers,
        options.scheduler.enable_prefix_cache, kv_arena_max_pages);
    auto global_kv_res = KvArena::create(rt.reservoir(), rt.quiescer(),
                                         KvArenaConfig{.va_capacity_bytes = kv_arena_va_bytes,
                                                       .sub_block_bytes = kKvSubBlock64KiB,
                                                       .max_pages = global_max_pages});
    if (!global_kv_res.ok()) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
            std::format("failed to create QSA Global KvArena: {}", global_kv_res.error));
    }
    out->arenas_.global_kv_arena = std::move(*global_kv_res.value);

    const gdn::GdnStatePoolConfig gdn_pool_cfg{
        .layer_cfg = out->meta_.gdn_cfg,
        .n_layers = cfg.schedule.num_gdn_layers,
        .max_slots = options.scheduler.max_batch,
        .initial_active_slots = options.scheduler.max_batch,
        .max_spec_steps = static_cast<int>(out->recurrent_.max_spec_steps),
    };
    auto gdn_pool_res = gdn::GdnStatePool::create(rt.reservoir(), rt.quiescer(), gdn_pool_cfg);
    if (!gdn_pool_res.ok()) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(std::format(
            "failed to create GdnStatePool (status={})", static_cast<int>(gdn_pool_res.status)));
    }
    out->recurrent_.gdn_pool = std::move(*gdn_pool_res.value);

    if (const warp_status_t sst = out->allocate_slot_state_buffers(options.scheduler.max_batch);
        sst != WARP_OK) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
            std::format("failed to allocate persistent PLE/QSA slot state buffers (status={})",
                        static_cast<int>(sst)));
    }

    // Load embeddings (VRAM on >= 36 GiB full-resident, or pinned UVA PortableMapped).
    out->moe_.full_moe_pages =
        static_cast<size_t>(round_up_u64(mlay.total_experts_bytes, kVmmPageBytes) / kVmmPageBytes);
    const size_t emb_pages =
        static_cast<size_t>(round_up_u64(emb_sec->size, kVmmPageBytes) / kVmmPageBytes);
    const uint64_t avail_after_gdn =
        (rt.reservoir().max_pages() > rt.reservoir().in_use_pages())
            ? (rt.reservoir().max_pages() - rt.reservoir().in_use_pages())
            : 0ULL;
    const SectionEntry* vision_sec = warp_file.find_section(kSectionVision);
    const size_t vis_pages_est =
        (vision_sec != nullptr)
            ? static_cast<size_t>(round_up_u64(vision_sec->size, kVmmPageBytes) / kVmmPageBytes)
            : 0U;
    const bool place_embed_in_vram =
        !options.scheduler.is_hybrid_elastic &&
        rt.prober_result().vram_usable_bytes >= kEmbedVramMinUsableBytes &&
        avail_after_gdn >=
            (out->moe_.full_moe_pages + global_max_pages + vis_pages_est + emb_pages + 256U);

    const std::array<uint64_t, 2U> emb_shape{static_cast<uint64_t>(vocab),
                                             static_cast<uint64_t>(hidden)};
    if (place_embed_in_vram) {
        const uint64_t emb_va_bytes = round_up_u64(emb_sec->size, kVmmPageBytes);
        auto emb_arena_res = VirtualArena::create(rt.reservoir(), rt.quiescer(),
                                                  VirtualArenaConfig{.virtual_bytes = emb_va_bytes,
                                                                     .trailing_guard_pages = 1U,
                                                                     .internal_guard_pages = {}});
        if (!emb_arena_res.ok()) {
            return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
                std::format("failed to reserve embeddings VirtualArena: {}", emb_arena_res.error));
        }
        out->arenas_.embed_vram_arena = std::move(*emb_arena_res.value);
        if (const warp_status_t st = out->arenas_.embed_vram_arena.map_range(
                0U, out->arenas_.embed_vram_arena.usable_pages());
            st != WARP_OK) {
            return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
                "failed to map embeddings VirtualArena pages");
        }
        if (auto sr = WarpVramStreamer::stream_section(
                warp_file, "embeddings",
                reinterpret_cast<void*>(out->arenas_.embed_vram_arena.base_va()),
                out->arenas_.embed_vram_arena.usable_bytes());
            !sr.ok()) {
            return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
                std::format("failed to stream embeddings to VRAM: {}", sr.error));
        }
        auto emb_r = resolve_tensor_typed(
            tensor_idx, "model.language_model.embed_tokens.weight", "embeddings", WarpCodec::BF16,
            reinterpret_cast<const std::byte*>(out->arenas_.embed_vram_arena.base_va()),
            emb_sec->size, emb_shape);
        if (!emb_r.ok()) {
            return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(std::move(emb_r.error));
        }
        out->tensors_.embed_table_dev = static_cast<const __nv_bfloat16*>(*emb_r.value);
        out->tensors_.embed_is_uva = false;
    } else {
        PinnedLoadOptions pin_opts{};
        pin_opts.register_mode = HostRegisterMode::PortableMapped;
        auto pin_res = PinnedWarpLoader::load_section(warp_file, "embeddings", pin_opts);
        if (!pin_res.ok()) {
            return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
                std::format("failed to load embeddings into pinned host RAM: {}", pin_res.error));
        }
        out->arenas_.embed_pinned_arena = std::move(*pin_res.value);
        auto emb_dev_r = resolve_tensor_typed(
            tensor_idx, "model.language_model.embed_tokens.weight", "embeddings", WarpCodec::BF16,
            static_cast<const std::byte*>(out->arenas_.embed_pinned_arena.device_ptr()),
            emb_sec->size, emb_shape);
        if (!emb_dev_r.ok()) {
            return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(std::move(emb_dev_r.error));
        }
        out->tensors_.embed_table_dev = static_cast<const __nv_bfloat16*>(*emb_dev_r.value);
        out->tensors_.embed_is_uva = true;
    }

    // Create dedicated non-blocking copy stream registered with StreamQuiescer.
    if (cudaStreamCreateWithFlags(&out->moe_.copy_stream, cudaStreamNonBlocking) != cudaSuccess) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
            "failed to create Qwen4 copy stream");
    }
    if (const warp_status_t st =
            rt.quiescer().register_stream(reinterpret_cast<VmmStreamHandle>(out->moe_.copy_stream));
        st != WARP_OK) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
            std::format("failed to register copy stream with StreamQuiescer (status={})",
                        static_cast<int>(st)));
    }
    out->moe_.copy_stream_registered = true;

    // Allocate persistent MoE metadata tables (NO TMA tables needed for NVFP4!).
    const size_t total_experts =
        static_cast<size_t>(cfg.text.num_hidden_layers) * static_cast<size_t>(cfg.moe.num_experts);
    auto slot_res = alloc_persistent_typed<int32_t>(rt.scratch_arena(), total_experts,
                                                    out->arenas_.d_expert_slot_scratch);
    auto counts_res = alloc_persistent_typed<uint32_t>(rt.scratch_arena(), total_experts,
                                                       out->arenas_.d_online_counts_scratch);
    auto sptrs_res = alloc_persistent_typed<const uint8_t*>(
        rt.scratch_arena(), 2U * static_cast<size_t>(cfg.moe.num_experts),
        out->arenas_.d_stream_ptrs_scratch);
    if (!slot_res.ok() || !counts_res.ok() || !sptrs_res.ok()) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
            "VA_Scratch persistent slice exhausted allocating MoE metadata tables");
    }
    out->moe_.d_expert_slot = *slot_res.value;
    out->moe_.d_online_counts = *counts_res.value;
    out->moe_.d_stream_ptrs = *sptrs_res.value;
    if (cudaMemsetAsync(out->moe_.d_online_counts, 0, total_experts * sizeof(uint32_t),
                        rt.compute_stream()) != cudaSuccess) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
            "failed to zero persistent d_online_counts");
    }

    // Initialize optional vision section before sizing VA_MoE so VRAM vision pages are accounted.
    if (cfg.vision.present != (vision_sec != nullptr)) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
            ".warp vision_config metadata and 'vision' section presence mismatch");
    }
    if (cfg.vision.present) {
        out->vision_.vit_cfg = make_qwen_vit_config(cfg.vision);
        auto vis_layout_res =
            build_qwen_vit_weight_source_layout(tensor_idx, cfg.vision, vision_sec->size);
        if (!vis_layout_res.ok()) {
            return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
                std::move(vis_layout_res.error));
        }
        out->vision_.weight_source = std::move(*vis_layout_res.value);
        out->vision_.section_offset = vision_sec->offset;
        out->vision_.section_size = vision_sec->size;

        const scheduler::MediaCapabilities caps =
            cfg.make_media_capabilities(WARP_VISION_MODE_ENCODER_REGION);
        auto vis_emb_res = VirtualArena::create(
            rt.reservoir(), rt.quiescer(),
            VirtualArenaConfig{.virtual_bytes = caps.vision.media_embed_va_bytes,
                               .trailing_guard_pages = 1U,
                               .internal_guard_pages = {}});
        if (!vis_emb_res.ok()) {
            return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
                std::format("failed to reserve vision_embed_arena: {}", vis_emb_res.error));
        }
        out->arenas_.vision_embed_arena = std::move(*vis_emb_res.value);

        const warp_vision_mode_t init_vis_mode = resolve_initial_vision_mode(
            options, rt.reservoir(), out->moe_.full_moe_pages, global_max_pages, vision_sec);
        if (const warp_status_t vst = out->set_vision_mode(init_vis_mode, /*is_parked=*/false);
            vst != WARP_OK) {
            return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
                std::format("failed to initialize vision mode {} (status={})",
                            static_cast<int>(init_vis_mode), static_cast<int>(vst)));
        }
    } else if (options.scheduler.vision_mode == WARP_VISION_MODE_VRAM ||
               options.scheduler.vision_mode == WARP_VISION_MODE_ENCODER_REGION) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
            "vision_mode requested for text-only .warp file without 'vision' section");
    }

    // Resolve HYBRID_ELASTIC vs FULL_RESIDENT and VA_MoE page budget.
    const size_t target_moe_pages = resolve_target_moe_pages(
        options, rt.reservoir(), out->moe_.full_moe_pages, global_max_pages);
    out->moe_.is_hybrid_elastic =
        options.scheduler.is_hybrid_elastic || (target_moe_pages < out->moe_.full_moe_pages);
    out->moe_.active_moe_pages = target_moe_pages;

    MoeArenaConfig moe_cfg{};
    moe_cfg.num_layers = mlay.num_layers;
    moe_cfg.num_experts = mlay.num_experts;
    moe_cfg.blob_stride_bytes = mlay.blob_stride_bytes;
    moe_cfg.d_expert_slot_va =
        static_cast<VmmDevicePtr>(reinterpret_cast<uintptr_t>(out->moe_.d_expert_slot));
    moe_cfg.min_pages =
        compute_moe_min_pages(out->moe_.is_hybrid_elastic, out->vision_enabled(),
                              cfg.vision.layout.encoder_borrow_pages, target_moe_pages);
    moe_cfg.max_pages = target_moe_pages;
    moe_cfg.default_compute_stream = reinterpret_cast<VmmStreamHandle>(rt.compute_stream());
    moe_cfg.transfer_ops = make_cuda_moe_transfer_ops();

    if (out->moe_.is_hybrid_elastic) {
        moe_cfg.backing_mode = MoeBackingMode::HybridPinned;
        PinnedLoadOptions exp_pin_opts{};
        exp_pin_opts.register_mode = HostRegisterMode::Portable;
        auto exp_pin_res = PinnedWarpLoader::load_section(warp_file, kSectionExperts, exp_pin_opts);
        if (!exp_pin_res.ok()) {
            return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
                std::format("failed to load 'experts' section into CudaPinned host RAM: {}",
                            exp_pin_res.error));
        }
        out->arenas_.experts_pinned_arena = std::move(*exp_pin_res.value);
        moe_cfg.host_experts_base = out->arenas_.experts_pinned_arena.data();
        moe_cfg.host_experts_bytes = out->arenas_.experts_pinned_arena.size();
        moe_cfg.transfer_ops.ctx =
            reinterpret_cast<MoeTransferContext*>(&out->arenas_.experts_pinned_arena);
        moe_cfg.transfer_ops.copy_h2d_async = &pinned_copy_expert_h2d_async;
    } else {
        moe_cfg.backing_mode = MoeBackingMode::FullResidentDirect;
        warp_file.prepare_direct_io();
        auto streamer_res = WarpVramStreamer::create(
            VramStreamOptions{.num_threads = 2U, .slot_bytes = 4ULL * kMiB});
        if (!streamer_res.ok()) {
            return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
                std::format("failed to create O_DIRECT MoE streamer: {}", streamer_res.error));
        }
        out->direct_loader_ctx_ = std::make_unique<DirectExpertsLoaderCtx>(DirectExpertsLoaderCtx{
            .warp_file = &out->warp_file_,
            .experts_section_offset = exp_sec->offset,
            .num_experts = mlay.num_experts,
            .blob_stride_bytes = mlay.blob_stride_bytes,
            .streamer = std::move(*streamer_res.value),
        });
        moe_cfg.transfer_ops.ctx =
            reinterpret_cast<MoeTransferContext*>(out->direct_loader_ctx_.get());
        moe_cfg.transfer_ops.load_direct_to_vram = &direct_load_expert_to_vram;
    }

    auto moe_arena_res = MoeArena::create(rt.reservoir(), rt.quiescer(), moe_cfg);
    if (!moe_arena_res.ok()) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
            std::format("failed to create VA_MoE MoeArena: {}", moe_arena_res.error));
    }
    out->moe_.moe_arena = std::move(*moe_arena_res.value);

    if (const warp_status_t st = out->moe_.moe_arena->seed_from_profile(
            out->tensors_.seed_frequencies, target_moe_pages,
            reinterpret_cast<VmmStreamHandle>(out->moe_.copy_stream),
            reinterpret_cast<VmmStreamHandle>(rt.compute_stream()));
        st != WARP_OK) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(std::format(
            "failed to seed VA_MoE from experts.prof (status={})", static_cast<int>(st)));
    }

    // Prepare custom SM120 kernels & Phase 21 primitives once at load time.
    if (kernels::fp8_w8a16_window_prepare(kFp8WindowPrepareMaxM) != WARP_OK ||
        kernels::moe_nvfp4_dispatch_prepare() != WARP_OK ||
        hc::hc_prepare(out->meta_.hc_cfg) != WARP_OK ||
        gdn::gdn_prepare(out->meta_.gdn_cfg) != WARP_OK ||
        qsa::qsa_prepare(out->meta_.qsa_cfg) != WARP_OK ||
        ple::ple_prepare(out->meta_.ple_cfg) != WARP_OK) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
            "failed to prepare Qwen4-35B GPU primitive kernel attributes");
    }

    // Prepare all cuBLASLt FP8 + BF16 router plans (Decode + Prefill).
    const Qwen4LayerWeights& l0 = out->tensors_.layers[0];
    const Qwen4LayerWeights& l_ple = out->tensors_.layers[static_cast<size_t>(ple_layer_idx)];
    const Qwen4LayerWeights* l_qsa = nullptr;
    for (const Qwen4LayerWeights& lw : out->tensors_.layers) {
        if (lw.is_qsa) {
            l_qsa = &lw;
            break;
        }
    }
    if (l_qsa == nullptr) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure("missing QSA layer in config");
    }

    const std::array<std::pair<std::pair<uint64_t, uint64_t>, const Fp8WeightView*>, 13U> fp8_specs{
        {{{static_cast<uint64_t>(hc_lowrank), static_cast<uint64_t>(hc_hidden)},
          &l0.attn_hc.mix_down},
         {{static_cast<uint64_t>(hc_hidden), static_cast<uint64_t>(hc_lowrank)},
          &l0.attn_hc.mix_up},
         {{static_cast<uint64_t>(gdn_qkv_dim), static_cast<uint64_t>(hidden)}, &l0.gdn.in_proj_qkv},
         {{static_cast<uint64_t>(hc_hidden), static_cast<uint64_t>(cfg.ple.ple_embed_dim)},
          &l_ple.ple.key_proj},
         {{static_cast<uint64_t>(hidden), static_cast<uint64_t>(cfg.ple.ple_embed_dim)},
          &l_ple.ple.value_proj},
         {{static_cast<uint64_t>(gdn_v_dim), static_cast<uint64_t>(hidden)}, &l0.gdn.in_proj_z},
         {{static_cast<uint64_t>(hidden), static_cast<uint64_t>(gdn_v_dim)}, &l0.gdn.out_proj},
         {{static_cast<uint64_t>(2LL * qsa_q_dim), static_cast<uint64_t>(hidden)},
          &l_qsa->qsa.q_proj},
         {{static_cast<uint64_t>(qsa_kv_dim), static_cast<uint64_t>(hidden)}, &l_qsa->qsa.k_proj},
         {{static_cast<uint64_t>(idx_qk_dim), static_cast<uint64_t>(hidden)},
          &l_qsa->qsa.index_qk_proj},
         {{static_cast<uint64_t>(hidden), static_cast<uint64_t>(qsa_q_dim)}, &l_qsa->qsa.o_proj},
         {{static_cast<uint64_t>(2LL * shared_inter), static_cast<uint64_t>(hidden)},
          &l0.mlp.shared_gate_up_proj},
         {{static_cast<uint64_t>(hidden), static_cast<uint64_t>(shared_inter)},
          &l0.mlp.shared_down_proj}}};
    for (const auto& [dims, sample] : fp8_specs) {
        if (auto r =
                prepare_fp8_pair(rt, dims.first, dims.second, *sample, CublasLtOutputDtype::BF16);
            !r.ok()) {
            return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(std::move(r.error));
        }
    }

    if (auto r = prepare_fp8_pair(rt, static_cast<uint64_t>(vocab), static_cast<uint64_t>(hidden),
                                  out->tensors_.lm_head, CublasLtOutputDtype::FP32,
                                  &out->meta_.lm_head_decode_key, &out->meta_.lm_head_prefill_key);
        !r.ok()) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(std::move(r.error));
    }
    if (static_cast<uint64_t>(vocab) >= (2ULL * kLmHeadVocabSliceRows) &&
        (static_cast<uint64_t>(vocab) % kLmHeadVocabSliceRows) == 0ULL) {
        if (auto r = prepare_fp8_pair(rt, kLmHeadVocabSliceRows, static_cast<uint64_t>(hidden),
                                      out->tensors_.lm_head, CublasLtOutputDtype::FP32,
                                      &out->meta_.lm_head_slice_decode_key,
                                      &out->meta_.lm_head_slice_prefill_key);
            !r.ok()) {
            return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(std::move(r.error));
        }
        out->meta_.lm_head_vocab_slices =
            static_cast<int>(static_cast<uint64_t>(vocab) / kLmHeadVocabSliceRows);
    }

    out->meta_.router_decode_key = kernels::make_moe_router_cublaslt_key(
        out->meta_.moe_geom, CublasLtRegime::Decode, CublasLtOutputDtype::FP32);
    out->meta_.router_prefill_key = kernels::make_moe_router_cublaslt_key(
        out->meta_.moe_geom, CublasLtRegime::Prefill, CublasLtOutputDtype::FP32);
    const std::byte* router_sample =
        reinterpret_cast<const std::byte*>(out->tensors_.layers[0].mlp.router_gate_w);
    for (const CublasLtAlgoKey& rk :
         {out->meta_.router_decode_key, out->meta_.router_prefill_key}) {
        const CublasLtPrepareSpec r_spec{
            .key = rk,
            .weight_sample = router_sample,
            .weight_scale_sample = nullptr,
        };
        if (const warp_status_t st = rt.cublaslt_executor().prepare_one(
                rt.cublaslt_pipeline(), r_spec, rt.compute_stream());
            st != WARP_OK) {
            return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
                std::format("CublasLtExecutor::prepare_one failed for MoE router (status={})",
                            static_cast<int>(st)));
        }
    }

    if (cudaStreamSynchronize(out->moe_.copy_stream) != cudaSuccess ||
        cudaStreamSynchronize(rt.compute_stream()) != cudaSuccess) {
        return Result<std::unique_ptr<Qwen4_35bWeights>>::failure(
            "failed to synchronize streams after Qwen4-35B weight/MoE/cuBLASLt setup");
    }

    const uint64_t vram_weights_bytes =
        (out->arenas_.dense_arena.mapped_pages() + out->arenas_.embed_vram_arena.mapped_pages()) *
        kVmmPageBytes;
    out->moe_.max_context_tokens = options.scheduler.max_context_tokens;
    out->moe_.max_batch = options.scheduler.max_batch;
    out->meta_.model_info =
        cfg.make_engine_model_info(options.scheduler.max_context_tokens, vram_weights_bytes,
                                   out->meta_.qsa_cfg.kv_codec, active_weight_bytes);

    return Result<std::unique_ptr<Qwen4_35bWeights>>::success(std::move(out));
}

std::vector<VirtualArena*> Qwen4_35bWeights::weight_arenas() {
    std::vector<VirtualArena*> out;
    if (arenas_.dense_arena.valid()) {
        out.push_back(&arenas_.dense_arena);
    }
    if (arenas_.embed_vram_arena.valid()) {
        out.push_back(&arenas_.embed_vram_arena);
    }
    return out;
}

uint64_t Qwen4_35bWeights::persistent_scratch_bytes() const noexcept {
    return static_cast<uint64_t>(arenas_.fp8_scales_scratch.size_bytes()) +
           static_cast<uint64_t>(arenas_.gdn_params_f32_scratch.size_bytes()) +
           static_cast<uint64_t>(arenas_.qsa_inv_freq_scratch.size_bytes()) +
           static_cast<uint64_t>(arenas_.experts_scales_scratch.size_bytes()) +
           static_cast<uint64_t>(arenas_.d_expert_slot_scratch.size_bytes()) +
           static_cast<uint64_t>(arenas_.d_online_counts_scratch.size_bytes()) +
           static_cast<uint64_t>(arenas_.d_stream_ptrs_scratch.size_bytes()) +
           static_cast<uint64_t>(arenas_.ple_conv_state_scratch.size_bytes()) +
           static_cast<uint64_t>(arenas_.ple_conv_stage_scratch.size_bytes()) +
           static_cast<uint64_t>(arenas_.qsa_tail_states_scratch.size_bytes()) +
           static_cast<uint64_t>(arenas_.folded_patch_embed_vram_scratch.size_bytes());
}

uint64_t Qwen4_35bWeights::vram_vision_bytes() const noexcept {
    const size_t pages =
        (arenas_.vision_vram_arena.valid() ? arenas_.vision_vram_arena.mapped_pages() : 0U) +
        (arenas_.vision_embed_arena.valid() ? arenas_.vision_embed_arena.mapped_pages() : 0U);
    return static_cast<uint64_t>(pages) * kVmmPageBytes;
}

uint64_t Qwen4_35bWeights::pinned_vision_bytes() const noexcept {
    const uint64_t main_pinned =
        (arenas_.vision_pinned_arena.data() != nullptr)
            ? round_up_u64(arenas_.vision_pinned_arena.mapped_size(), 4096ULL)
            : 0ULL;
    const uint64_t folded_pinned =
        (vision_.folded_patch_embed_pinned.data() != nullptr)
            ? round_up_u64(vision_.folded_patch_embed_pinned.mapped_size(), 4096ULL)
            : 0ULL;
    return main_pinned + folded_pinned;
}

warp_status_t Qwen4_35bWeights::ensure_vit_prepared(cudaStream_t stream) {
    if (!meta_.config.vision.present) {
        return WARP_ERR_UNSUPPORTED;
    }
    if (vision_.vit_prepared) {
        return WARP_OK;
    }
    if (runtime_ == nullptr) {
        return WARP_ERR_INTERNAL;
    }
    const cudaStream_t s = (stream != nullptr) ? stream : runtime_->compute_stream();
    if (const warp_status_t st = encoders::qwen_vit::QwenViT::prepare(
            vision_.vit_cfg, runtime_->cublaslt_executor(), runtime_->cublaslt_pipeline(), s,
            static_cast<int>(runtime_->sm_count_target()));
        st != WARP_OK) {
        return st;
    }
    vision_.vit_prepared = true;
    return WARP_OK;
}

warp_status_t Qwen4_35bWeights::set_ple_placement(warp_ple_placement_t requested) {
    if (runtime_ == nullptr) {
        return WARP_ERR_INTERNAL;
    }
    const warp_prober_result_t& pr = runtime_->prober_result();
    const uint64_t iouring_ram = ple::compute_ple_iouring_host_ram_bytes();
    ple::PlePlacement resolved = ple::PlePlacement::NvmeIoUring;
    uint64_t expected_host_bytes = 0ULL;
    if (const warp_status_t st = ple::resolve_ple_placement(
            ple_placement_from_c(requested), ple_.section_size, iouring_ram,
            pr.effective_host_total_bytes, pr.effective_host_avail_bytes, resolved,
            expected_host_bytes);
        st != WARP_OK) {
        return st;
    }

    if (resolved == ple_.placement &&
        ((resolved == ple::PlePlacement::NvmeIoUring && ple_.io_worker.is_open()) ||
         (resolved == ple::PlePlacement::HostRam && ple_.host_table.valid()))) {
        return WARP_OK;
    }

    if (resolved == ple::PlePlacement::HostRam) {
        ple_.io_worker.close();
        ple_.row_cache.clear();
        const warp_status_t st = ple_.host_table.load_from_file(
            warp_file_.path().c_str(), ple_.section_offset, meta_.config.ple.row_count);
        if (st != WARP_OK) {
            return st;
        }
        ple_.placement = ple::PlePlacement::HostRam;
        ple_.host_ple_bytes = static_cast<uint64_t>(ple_.host_table.data_bytes());
        return WARP_OK;
    }

    ple_.host_table.reset();
    if (ple_.row_cache.capacity_rows() == 0U) {
        if (const warp_status_t st = ple_.row_cache.init(); st != WARP_OK) {
            return st;
        }
    } else {
        ple_.row_cache.clear();
    }
    ple_.io_worker.close();
    const ple::PleIoUringConfig io_cfg{
        .file_path = warp_file_.path().string(),
        .section_file_offset = ple_.section_offset,
        .row_count = meta_.config.ple.row_count,
        .queue_depth = ple::kPleDefaultQueueDepth,
        .keepalive_interval_ms = ple::kPleDefaultKeepAliveIntervalMs,
    };
    if (const warp_status_t st = ple_.io_worker.open(io_cfg, &ple_.row_cache); st != WARP_OK) {
        return st;
    }
    ple_.placement = ple::PlePlacement::NvmeIoUring;
    ple_.host_ple_bytes = expected_host_bytes;
    return WARP_OK;
}

warp_status_t Qwen4_35bWeights::set_vision_mode(warp_vision_mode_t target_mode, bool is_parked) {
    if (runtime_ == nullptr) {
        return WARP_ERR_INTERNAL;
    }
    if (target_mode == WARP_VISION_MODE_AUTO) {
        return WARP_OK;
    }
    if (!meta_.config.vision.present) {
        return (target_mode == WARP_VISION_MODE_DISABLED) ? WARP_OK : WARP_ERR_UNSUPPORTED;
    }
    if (target_mode != WARP_VISION_MODE_VRAM && target_mode != WARP_VISION_MODE_ENCODER_REGION &&
        target_mode != WARP_VISION_MODE_DISABLED) {
        return WARP_ERR_INVALID_ARG;
    }
    if (target_mode == vision_.mode) {
        return WARP_OK;
    }

    if (moe_.copy_stream != nullptr) {
        (void)cudaStreamSynchronize(moe_.copy_stream);
    }
    (void)cudaStreamSynchronize(runtime_->compute_stream());

    const size_t folded_elems = static_cast<size_t>(vision_.vit_cfg.hidden_size) * 3U *
                                static_cast<size_t>(vision_.vit_cfg.patch_size) *
                                vision_.vit_cfg.patch_size;
    const size_t folded_bytes = folded_elems * sizeof(uint16_t);

    if (target_mode == WARP_VISION_MODE_VRAM) {
        if (!arenas_.vision_vram_arena.valid()) {
            const uint64_t va_bytes = round_up_u64(vision_.section_size, kVmmPageBytes);
            auto va_res = VirtualArena::create(runtime_->reservoir(), runtime_->quiescer(),
                                               VirtualArenaConfig{.virtual_bytes = va_bytes,
                                                                  .trailing_guard_pages = 1U,
                                                                  .internal_guard_pages = {}});
            if (!va_res.ok()) {
                return WARP_ERR_OUT_OF_MEMORY;
            }
            arenas_.vision_vram_arena = std::move(*va_res.value);
        }
        if (!is_parked &&
            arenas_.vision_vram_arena.mapped_pages() < arenas_.vision_vram_arena.usable_pages()) {
            const size_t usable = arenas_.vision_vram_arena.usable_pages();
            if (const warp_status_t st = arenas_.vision_vram_arena.map_range(0U, usable);
                st != WARP_OK) {
                if (arenas_.vision_vram_arena.mapped_pages() > 0U) {
                    (void)arenas_.vision_vram_arena.unmap_range(0U, usable);
                }
                return st;
            }
            if (auto sr = WarpVramStreamer::stream_section(
                    warp_file_, kSectionVision,
                    reinterpret_cast<void*>(arenas_.vision_vram_arena.base_va()),
                    arenas_.vision_vram_arena.usable_bytes());
                !sr.ok()) {
                (void)arenas_.vision_vram_arena.unmap_range(0U, usable);
                return WARP_ERR_IO;
            }
        }
        if (const warp_status_t st = ensure_vit_prepared(runtime_->compute_stream());
            st != WARP_OK) {
            if (!is_parked && arenas_.vision_vram_arena.mapped_pages() > 0U) {
                (void)arenas_.vision_vram_arena.unmap_range(
                    0U, arenas_.vision_vram_arena.usable_pages());
            }
            return st;
        }
        // Pre-fold Conv3d patch_embed once on GPU into persistent scratch if room permits.
        const __nv_bfloat16* folded_dev = nullptr;
        if (!is_parked && round_up_u64(folded_bytes, kScratchAlign) <=
                              runtime_->scratch_arena().persistent_free_bytes()) {
            ScopedPersistentScratch folded_sc;
            auto f_res = alloc_persistent_typed<__nv_bfloat16>(runtime_->scratch_arena(),
                                                               folded_elems, folded_sc);
            if (f_res.ok()) {
                const auto* raw_proj = reinterpret_cast<const __nv_bfloat16*>(
                    arenas_.vision_vram_arena.base_va() +
                    vision_.weight_source.non_layer.patch_embed_proj_w);
                if (encoders::qwen_vit::fold_qwen_patch_embed_weight_gpu(
                        vision_.vit_cfg.hidden_size, vision_.vit_cfg.temporal_patch_size,
                        vision_.vit_cfg.patch_size, raw_proj, *f_res.value,
                        runtime_->compute_stream()) == WARP_OK &&
                    cudaStreamSynchronize(runtime_->compute_stream()) == cudaSuccess) {
                    arenas_.folded_patch_embed_vram_scratch = std::move(folded_sc);
                    folded_dev = *f_res.value;
                }
            }
        }

        arenas_.vision_pinned_arena = PinnedWarpArena{};
        vision_.folded_patch_embed_pinned.reset();
        vision_.weight_source.is_vram_resident = true;
        vision_.weight_source.vram_base = arenas_.vision_vram_arena.base_va();
        vision_.weight_source.vram_total_bytes = static_cast<size_t>(vision_.section_size);
        vision_.weight_source.host_base = nullptr;
        vision_.weight_source.host_total_bytes = 0U;
        vision_.weight_source.pinned_ranges.clear();
        vision_.weight_source.folded_patch_embed_vram = folded_dev;
        vision_.weight_source.folded_patch_embed_host = nullptr;
        vision_.weight_source.folded_patch_embed_host_ranges.clear();
    } else if (target_mode == WARP_VISION_MODE_ENCODER_REGION) {
        PinnedWarpArena staged_pinned;
        if (arenas_.vision_pinned_arena.data() == nullptr) {
            PinnedLoadOptions pin_opts{};
            pin_opts.register_mode = HostRegisterMode::Portable;
            auto pin_res = PinnedWarpLoader::load_section(warp_file_, kSectionVision, pin_opts);
            if (!pin_res.ok()) {
                return WARP_ERR_OUT_OF_MEMORY;
            }
            staged_pinned = std::move(*pin_res.value);
        }
        if (const warp_status_t st = ensure_vit_prepared(runtime_->compute_stream());
            st != WARP_OK) {
            return st;
        }
        const PinnedWarpArena& active_pinned =
            (staged_pinned.data() != nullptr) ? staged_pinned : arenas_.vision_pinned_arena;
        const auto reg = active_pinned.registered_ranges();
        std::vector<encoders::qwen_vit::QwenPinnedRangeSpan> staged_ranges;
        staged_ranges.reserve(reg.size());
        for (const auto r : reg) {
            staged_ranges.push_back(
                encoders::qwen_vit::QwenPinnedRangeSpan{.base = r.data(), .size = r.size()});
        }

        // Pre-fold Conv3d patch_embed once on host into CudaPinned buffer.
        PinnedHostMemory::CudaPinned folded_host_buf;
        const __nv_bfloat16* folded_host_ptr = nullptr;
        std::vector<encoders::qwen_vit::QwenPinnedRangeSpan> folded_host_ranges;
        if (auto res = PinnedHostMemory::global().reserve_unregistered(folded_bytes); res.ok()) {
            if (auto pin = res.block->pin_with_cuda(HostRegisterMode::Portable); pin.ok()) {
                const auto* raw_host = reinterpret_cast<const __nv_bfloat16*>(
                    active_pinned.data() + vision_.weight_source.non_layer.patch_embed_proj_w);
                auto* dst_host = reinterpret_cast<__nv_bfloat16*>(res.block->data());
                if (encoders::qwen_vit::fold_qwen_patch_embed_weight_host(
                        vision_.vit_cfg.hidden_size, vision_.vit_cfg.temporal_patch_size,
                        vision_.vit_cfg.patch_size, raw_host, dst_host) == WARP_OK) {
                    folded_host_buf = std::move(*res.block);
                    folded_host_ptr =
                        reinterpret_cast<const __nv_bfloat16*>(folded_host_buf.data());
                    folded_host_ranges.push_back(encoders::qwen_vit::QwenPinnedRangeSpan{
                        .base = folded_host_buf.data(),
                        .size = folded_bytes,
                    });
                }
            }
        }

        if (arenas_.vision_vram_arena.valid() && arenas_.vision_vram_arena.mapped_pages() > 0U) {
            if (const warp_status_t st = arenas_.vision_vram_arena.unmap_range(
                    0U, arenas_.vision_vram_arena.usable_pages());
                st != WARP_OK) {
                return st;
            }
        }
        arenas_.folded_patch_embed_vram_scratch.reset();
        if (staged_pinned.data() != nullptr) {
            arenas_.vision_pinned_arena = std::move(staged_pinned);
        }
        vision_.folded_patch_embed_pinned = std::move(folded_host_buf);
        vision_.weight_source.is_vram_resident = false;
        vision_.weight_source.vram_base = 0ULL;
        vision_.weight_source.vram_total_bytes = 0U;
        vision_.weight_source.host_base = arenas_.vision_pinned_arena.data();
        vision_.weight_source.host_total_bytes = arenas_.vision_pinned_arena.size();
        vision_.weight_source.pinned_ranges = std::move(staged_ranges);
        vision_.weight_source.folded_patch_embed_vram = nullptr;
        vision_.weight_source.folded_patch_embed_host = folded_host_ptr;
        vision_.weight_source.folded_patch_embed_host_ranges = std::move(folded_host_ranges);
    } else {
        if (arenas_.vision_vram_arena.valid() && arenas_.vision_vram_arena.mapped_pages() > 0U) {
            (void)arenas_.vision_vram_arena.unmap_range(0U,
                                                        arenas_.vision_vram_arena.usable_pages());
        }
        arenas_.folded_patch_embed_vram_scratch.reset();
        arenas_.vision_pinned_arena = PinnedWarpArena{};
        vision_.folded_patch_embed_pinned.reset();
        vision_.weight_source.is_vram_resident = false;
        vision_.weight_source.vram_base = 0ULL;
        vision_.weight_source.vram_total_bytes = 0U;
        vision_.weight_source.host_base = nullptr;
        vision_.weight_source.host_total_bytes = 0U;
        vision_.weight_source.pinned_ranges.clear();
        vision_.weight_source.folded_patch_embed_vram = nullptr;
        vision_.weight_source.folded_patch_embed_host = nullptr;
        vision_.weight_source.folded_patch_embed_host_ranges.clear();
    }

    vision_.mode = target_mode;
    if (moe_.moe_arena != nullptr) {
        const size_t cur_cap = moe_.moe_arena->stats().max_pages;
        const size_t new_min =
            compute_moe_min_pages(moe_.is_hybrid_elastic, vision_enabled(),
                                  meta_.config.vision.layout.encoder_borrow_pages,
                                  std::min(moe_.active_moe_pages, cur_cap));
        (void)moe_.moe_arena->set_min_pages(new_min);
    }
    return WARP_OK;
}

size_t Qwen4_35bWeights::restore_borrowed_moe_pages(size_t max_pages) {
    if (moe_.moe_arena == nullptr || runtime_ == nullptr || max_pages == 0U) {
        return 0U;
    }
    const MoeArenaStats st = moe_.moe_arena->stats();
    const size_t target_cap = std::min(moe_.active_moe_pages, st.max_pages);
    if (st.mapped_pages >= target_cap) {
        return 0U;
    }
    const size_t expand_to = std::min(st.mapped_pages + max_pages, target_cap);
    const warp_status_t expand_st = moe_.moe_arena->expand_tail_pages(expand_to);
    const size_t after_mapped = moe_.moe_arena->stats().mapped_pages;
    const size_t restored =
        (after_mapped > st.mapped_pages) ? (after_mapped - st.mapped_pages) : 0U;
    if (!moe_.is_hybrid_elastic && (expand_st != WARP_OK || after_mapped < expand_to)) {
        vision_.moe_restore_failed = true;
    }
    if (restored == 0U) {
        return 0U;
    }

    const size_t total_experts = static_cast<size_t>(meta_.config.text.num_hidden_layers) *
                                 static_cast<size_t>(meta_.config.moe.num_experts);
    const auto copy_vmm = reinterpret_cast<VmmStreamHandle>(moe_.copy_stream);
    const auto comp_vmm = reinterpret_cast<VmmStreamHandle>(runtime_->compute_stream());
    auto refilled = moe_.moe_arena->refill_free_slots_async(copy_vmm);
    if (!refilled.ok()) {
        if (moe_.copy_stream != nullptr) {
            (void)cudaStreamSynchronize(moe_.copy_stream);
        }
        (void)moe_.moe_arena->poll_and_commit_promotions(comp_vmm);
        if (!moe_.is_hybrid_elastic) {
            vision_.moe_restore_failed = true;
        }
        return restored;
    }
    if (*refilled.value == 0U) {
        if (!moe_.is_hybrid_elastic && moe_.moe_arena->stats().hot_expert_count != total_experts) {
            vision_.moe_restore_failed = true;
        }
        return restored;
    }

    cudaError_t sync_err = cudaSuccess;
    if (moe_.copy_stream != nullptr) {
        sync_err = cudaStreamSynchronize(moe_.copy_stream);
    }
    auto commit_out = moe_.moe_arena->poll_and_commit_promotions(comp_vmm);
    if (!moe_.is_hybrid_elastic) {
        vision_.moe_restore_failed = (sync_err != cudaSuccess || !commit_out.ok() ||
                                      moe_.moe_arena->stats().hot_expert_count != total_experts);
    }
    return restored;
}

warp_status_t Qwen4_35bWeights::verify_full_resident_moe() const noexcept {
    if (moe_.is_hybrid_elastic) {
        return WARP_OK;
    }
    const size_t total_experts = static_cast<size_t>(meta_.config.text.num_hidden_layers) *
                                 static_cast<size_t>(meta_.config.moe.num_experts);
    if (vision_.moe_restore_failed || moe_.moe_arena == nullptr ||
        moe_.moe_arena->stats().hot_expert_count != total_experts) {
        return WARP_ERR_INTERNAL;
    }
    return WARP_OK;
}

warp_status_t Qwen4_35bWeights::reconfigure(const scheduler::SchedulerConfig& new_cfg,
                                            size_t new_global_max_pages, bool is_parked) {
    if (runtime_ == nullptr) {
        return WARP_ERR_INTERNAL;
    }
    if (new_cfg.max_context_tokens <= 0 ||
        new_cfg.max_context_tokens > meta_.config.vocab.max_position_embeddings ||
        new_cfg.max_batch <= 0 || new_cfg.max_chunk_tokens <= 0) {
        return WARP_ERR_INVALID_ARG;
    }

    // Validate KV codec first (reject BF16 cleanly).
    const qsa::QsaKvCodec old_kv_codec = meta_.qsa_cfg.kv_codec;
    qsa::QsaKvCodec target_kv_codec = old_kv_codec;
    if (new_cfg.kv_codec != WARP_KV_CODEC_AUTO) {
        auto kc_res = resolve_kv_codec(new_cfg.kv_codec);
        if (!kc_res.ok()) {
            return WARP_ERR_UNSUPPORTED;
        }
        target_kv_codec = *kc_res.value;
    }

    const warp_vision_mode_t old_vision_mode = vision_.mode;
    const bool vision_mode_changing =
        (new_cfg.vision_mode != WARP_VISION_MODE_AUTO && new_cfg.vision_mode != old_vision_mode);
    const bool releasing_vision_vram =
        vision_mode_changing && (old_vision_mode == WARP_VISION_MODE_VRAM);
    if (vision_mode_changing && !meta_.config.vision.present &&
        new_cfg.vision_mode != WARP_VISION_MODE_DISABLED) {
        return WARP_ERR_UNSUPPORTED;
    }

    // Disable-first when freeing VRAM vision weights so reclaimed pages are immediately usable.
    if (releasing_vision_vram) {
        if (const warp_status_t vst = set_vision_mode(new_cfg.vision_mode, is_parked);
            vst != WARP_OK) {
            return vst;
        }
    }

    const size_t old_global_max = arenas_.global_kv_arena.max_pages();
    const size_t old_active_moe_pages = moe_.active_moe_pages;
    const size_t old_moe_min = (moe_.moe_arena != nullptr) ? moe_.moe_arena->stats().min_pages : 0U;
    const size_t old_moe_max = (moe_.moe_arena != nullptr) ? moe_.moe_arena->stats().max_pages : 0U;
    const size_t old_moe_mapped =
        (moe_.moe_arena != nullptr) ? moe_.moe_arena->stats().mapped_pages : 0U;
    const int old_max_batch = moe_.max_batch;
    const int old_gdn_max_slots = recurrent_.gdn_pool.metrics().max_slots;
    const uint32_t old_max_spec = recurrent_.max_spec_steps;
    const uint32_t new_max_spec =
        (new_cfg.speculative == WARP_SPECULATIVE_DISABLED) ? 0U : qsa::kQsaMaxSpecWindow;
    const ple::PlePlacement old_ple_placement = ple_.placement;
    bool moe_reconfigured = false;
    bool gdn_resized = false;
    bool gdn_pool_recreated = false;

    auto recreate_gdn_pool = [&](int max_slots, int active_slots,
                                 uint32_t max_spec) -> warp_status_t {
        const gdn::GdnStatePoolConfig pool_cfg{
            .layer_cfg = meta_.gdn_cfg,
            .n_layers = meta_.config.schedule.num_gdn_layers,
            .max_slots = max_slots,
            .initial_active_slots = is_parked ? 0 : active_slots,
            .max_spec_steps = static_cast<int>(max_spec),
        };
        auto pool_res =
            gdn::GdnStatePool::create(runtime_->reservoir(), runtime_->quiescer(), pool_cfg);
        if (!pool_res.ok()) {
            return pool_res.status;
        }
        if (is_parked) {
            if (const warp_status_t pst = pool_res.value->park_all(); pst != WARP_OK) {
                return pst;
            }
            if (const warp_status_t rst = pool_res.value->resize_slots(active_slots);
                rst != WARP_OK) {
                return rst;
            }
        }
        recurrent_.gdn_pool = std::move(*pool_res.value);
        return WARP_OK;
    };

    auto rollback = [&]() noexcept {
        meta_.qsa_cfg = meta_.config.to_qsa_config(old_kv_codec);
        (void)qsa::compute_qsa_kv_block_geometry(meta_.qsa_cfg, meta_.qsa_kv_geom);
        arenas_.global_kv_arena.set_max_pages(old_global_max);
        if (gdn_resized) {
            recurrent_.max_spec_steps = old_max_spec;
            if (gdn_pool_recreated) {
                recurrent_.gdn_pool.reset();
                (void)recreate_gdn_pool(old_gdn_max_slots, old_max_batch, old_max_spec);
            } else if (old_max_batch <= recurrent_.gdn_pool.metrics().max_slots) {
                (void)recurrent_.gdn_pool.resize_slots(old_max_batch);
            }
            (void)allocate_slot_state_buffers(old_max_batch);
            moe_.max_batch = old_max_batch;
        }
        if (moe_reconfigured && moe_.moe_arena != nullptr) {
            const auto comp_vmm = reinterpret_cast<VmmStreamHandle>(runtime_->compute_stream());
            const auto copy_vmm = reinterpret_cast<VmmStreamHandle>(moe_.copy_stream);
            (void)moe_.moe_arena->set_page_cap(old_moe_max);
            (void)moe_.moe_arena->set_min_pages(old_moe_min);
            const size_t cur_mapped = moe_.moe_arena->stats().mapped_pages;
            if (old_moe_mapped < cur_mapped) {
                (void)moe_.moe_arena->retract_tail_pages(old_moe_mapped, comp_vmm);
            } else if (old_moe_mapped > cur_mapped && !is_parked) {
                (void)moe_.moe_arena->seed_from_profile(tensors_.seed_frequencies, old_moe_mapped,
                                                        copy_vmm, comp_vmm);
            }
            moe_.active_moe_pages = old_active_moe_pages;
        }
        if (ple_.placement != old_ple_placement) {
            const warp_ple_placement_t old_c = (old_ple_placement == ple::PlePlacement::HostRam)
                                                   ? WARP_PLE_PLACEMENT_HOST_RAM
                                                   : WARP_PLE_PLACEMENT_NVME_IOURING;
            (void)set_ple_placement(old_c);
        }
        if (vision_.mode != old_vision_mode) {
            (void)set_vision_mode(old_vision_mode, is_parked);
        }
    };

    if (const warp_status_t st = arenas_.global_kv_arena.shrink_to_max_pages(new_global_max_pages);
        st != WARP_OK) {
        rollback();
        return st;
    }

    // Apply KV codec switch (sub_block_bytes stays 64 KiB; geometry switches 56 <-> 96 tokens).
    if (target_kv_codec != old_kv_codec) {
        qsa::QsaConfig new_qsa_cfg = meta_.config.to_qsa_config(target_kv_codec);
        qsa::QsaKvBlockGeometry new_geom{};
        if (const warp_status_t st = qsa::compute_qsa_kv_block_geometry(new_qsa_cfg, new_geom);
            st != WARP_OK) {
            rollback();
            return st;
        }
        if (const warp_status_t st = qsa::qsa_prepare(new_qsa_cfg); st != WARP_OK) {
            rollback();
            return st;
        }
        meta_.qsa_cfg = new_qsa_cfg;
        meta_.qsa_kv_geom = new_geom;
    }

    // Resize GDN pool + persistent PLE/QSA slot buffers when max_batch or speculative mode changes.
    if (new_cfg.max_batch != old_max_batch || new_max_spec != old_max_spec) {
        const bool need_recreate =
            (new_cfg.max_batch > old_gdn_max_slots) || (new_max_spec != old_max_spec);
        if (!need_recreate) {
            if (const warp_status_t st = recurrent_.gdn_pool.resize_slots(new_cfg.max_batch);
                st != WARP_OK) {
                rollback();
                return st;
            }
        } else {
            // Validate reservoir headroom BEFORE tearing down the old pool so failed growth is
            // side-effect-free and live growth never transiently doubles GDN VRAM.
            const size_t slot_pages =
                gdn::gdn_slot_vmm_pages(meta_.config.schedule.num_gdn_layers, meta_.gdn_cfg);
            const size_t commit_pages =
                (new_max_spec > 0U) ? gdn::gdn_commit_buffer_vmm_pages(
                                          meta_.config.schedule.num_gdn_layers, new_cfg.max_batch,
                                          static_cast<int>(new_max_spec), meta_.gdn_cfg)
                                    : 0U;
            const size_t new_needed_pages =
                ((static_cast<size_t>(is_parked ? 0 : new_cfg.max_batch) + 1U) * slot_pages) +
                commit_pages;
            const size_t old_mapped_pages = recurrent_.gdn_pool.metrics().mapped_pages;
            const uint64_t res_max = runtime_->reservoir().max_pages();
            const size_t res_in_use = runtime_->reservoir().in_use_pages();
            const size_t res_free =
                (res_max > res_in_use) ? static_cast<size_t>(res_max - res_in_use) : 0U;
            if (new_needed_pages > (res_free + old_mapped_pages)) {
                rollback();
                return WARP_ERR_OUT_OF_MEMORY;
            }
            recurrent_.gdn_pool.reset();
            gdn_pool_recreated = true;
            gdn_resized = true;
            if (const warp_status_t st =
                    recreate_gdn_pool(new_cfg.max_batch, new_cfg.max_batch, new_max_spec);
                st != WARP_OK) {
                rollback();
                return st;
            }
        }
        gdn_resized = true;
        recurrent_.max_spec_steps = new_max_spec;
        if (const warp_status_t st = allocate_slot_state_buffers(new_cfg.max_batch);
            st != WARP_OK) {
            rollback();
            return st;
        }
        moe_.max_batch = new_cfg.max_batch;
    }

    // Reconfigure PLE placement when requested.
    if (new_cfg.ple_placement != WARP_PLE_PLACEMENT_AUTO) {
        if (const warp_status_t st = set_ple_placement(new_cfg.ple_placement); st != WARP_OK) {
            rollback();
            return st;
        }
    }

    // Reconfigure VA_MoE budget if explicitly requested.
    const warp_vision_mode_t eff_vision =
        vision_mode_changing ? new_cfg.vision_mode : old_vision_mode;
    const bool eff_vision_enabled =
        meta_.config.vision.present && (eff_vision != WARP_VISION_MODE_DISABLED);
    if (moe_.moe_arena != nullptr &&
        (new_cfg.moe_max_pages > 0U || new_cfg.moe_vram_budget_bytes > 0ULL)) {
        const size_t raw_target =
            (new_cfg.moe_max_pages > 0U)
                ? new_cfg.moe_max_pages
                : static_cast<size_t>(new_cfg.moe_vram_budget_bytes / kVmmPageBytes);
        const size_t target_pages = std::min(raw_target, moe_.full_moe_pages);
        if (!moe_.is_hybrid_elastic && target_pages < moe_.full_moe_pages) {
            rollback();
            return WARP_ERR_UNSUPPORTED;
        }
        const size_t target_min_pages =
            compute_moe_min_pages(moe_.is_hybrid_elastic, eff_vision_enabled,
                                  meta_.config.vision.layout.encoder_borrow_pages, target_pages);
        const auto comp_vmm = reinterpret_cast<VmmStreamHandle>(runtime_->compute_stream());
        const auto copy_vmm = reinterpret_cast<VmmStreamHandle>(moe_.copy_stream);
        const size_t cur_mapped = moe_.moe_arena->stats().mapped_pages;
        moe_reconfigured = true;

        if (target_pages < cur_mapped) {
            if (const warp_status_t st = moe_.moe_arena->retract_tail_pages(target_pages, comp_vmm);
                st != WARP_OK) {
                rollback();
                return st;
            }
        }
        if (const warp_status_t st = moe_.moe_arena->set_page_cap(target_pages); st != WARP_OK) {
            rollback();
            return st;
        }
        if (const warp_status_t st = moe_.moe_arena->set_min_pages(target_min_pages);
            st != WARP_OK) {
            rollback();
            return st;
        }
        if (target_pages > cur_mapped && !is_parked) {
            if (const warp_status_t st = moe_.moe_arena->seed_from_profile(
                    tensors_.seed_frequencies, target_pages, copy_vmm, comp_vmm);
                st != WARP_OK) {
                rollback();
                return st;
            }
        }
        moe_.active_moe_pages = target_pages;
    }

    if (vision_mode_changing && !releasing_vision_vram) {
        if (const warp_status_t vst = set_vision_mode(new_cfg.vision_mode, is_parked);
            vst != WARP_OK) {
            rollback();
            return vst;
        }
    }

    moe_.max_context_tokens = new_cfg.max_context_tokens;
    const uint64_t vram_weights_bytes =
        (arenas_.dense_arena.usable_pages() + arenas_.embed_vram_arena.usable_pages()) *
        kVmmPageBytes;
    meta_.model_info = meta_.config.make_engine_model_info(
        new_cfg.max_context_tokens, vram_weights_bytes, meta_.qsa_cfg.kv_codec,
        meta_.model_info.active_weight_bytes_per_token);
    return WARP_OK;
}

void Qwen4_35bWeights::on_weights_parked() noexcept {
    ple_.io_worker.cancel_all();
    if (recurrent_.gdn_pool.valid()) {
        (void)recurrent_.gdn_pool.park_all();
    }
    if (moe_.moe_arena != nullptr && runtime_ != nullptr) {
        (void)moe_.moe_arena->retract_tail_pages(
            0U, reinterpret_cast<VmmStreamHandle>(runtime_->compute_stream()));
    }
    vision_.moe_restore_failed = false;
    if (arenas_.vision_embed_arena.valid() && arenas_.vision_embed_arena.mapped_pages() > 0U) {
        (void)arenas_.vision_embed_arena.unmap_range(0U, arenas_.vision_embed_arena.mapped_pages());
    }
    if (arenas_.vision_vram_arena.valid() && arenas_.vision_vram_arena.mapped_pages() > 0U) {
        (void)arenas_.vision_vram_arena.unmap_range(0U, arenas_.vision_vram_arena.usable_pages());
    }
}

warp_status_t Qwen4_35bWeights::on_weights_reactivated() noexcept {
    if (runtime_ == nullptr) {
        return WARP_OK;
    }
    if (recurrent_.gdn_pool.valid() && recurrent_.gdn_pool.is_parked()) {
        if (const warp_status_t st = recurrent_.gdn_pool.unpark_all(); st != WARP_OK) {
            return st;
        }
    }
    if (vision_.mode == WARP_VISION_MODE_VRAM && arenas_.vision_vram_arena.valid() &&
        arenas_.vision_vram_arena.mapped_pages() < arenas_.vision_vram_arena.usable_pages()) {
        const size_t usable = arenas_.vision_vram_arena.usable_pages();
        if (const warp_status_t st = arenas_.vision_vram_arena.map_range(0U, usable);
            st != WARP_OK) {
            if (arenas_.vision_vram_arena.mapped_pages() > 0U) {
                (void)arenas_.vision_vram_arena.unmap_range(0U, usable);
            }
            (void)recurrent_.gdn_pool.park_all();
            return st;
        }
        if (auto sr = WarpVramStreamer::stream_section(
                warp_file_, kSectionVision,
                reinterpret_cast<void*>(arenas_.vision_vram_arena.base_va()),
                arenas_.vision_vram_arena.usable_bytes());
            !sr.ok()) {
            (void)arenas_.vision_vram_arena.unmap_range(0U, usable);
            (void)recurrent_.gdn_pool.park_all();
            return WARP_ERR_IO;
        }
    }
    if (moe_.moe_arena == nullptr) {
        return WARP_OK;
    }
    const size_t target_pages = std::min(moe_.active_moe_pages, moe_.moe_arena->stats().max_pages);
    if (moe_.moe_arena->stats().mapped_pages >= target_pages) {
        return WARP_OK;
    }
    const warp_status_t moe_st = moe_.moe_arena->seed_from_profile(
        tensors_.seed_frequencies, target_pages,
        reinterpret_cast<VmmStreamHandle>(moe_.copy_stream),
        reinterpret_cast<VmmStreamHandle>(runtime_->compute_stream()));
    if (moe_st != WARP_OK) {
        if (vision_.mode == WARP_VISION_MODE_VRAM && arenas_.vision_vram_arena.valid() &&
            arenas_.vision_vram_arena.mapped_pages() > 0U) {
            (void)arenas_.vision_vram_arena.unmap_range(0U,
                                                        arenas_.vision_vram_arena.usable_pages());
        }
        (void)recurrent_.gdn_pool.park_all();
        return moe_st;
    }
    vision_.moe_restore_failed = false;
    return WARP_OK;
}

} // namespace warp::models::qwen4_35b
