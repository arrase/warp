#include "gemma4_12b_weights.hpp"

#include "warp/attn/attn_types.hpp"
#include "warp/checked_math.hpp"
#include "warp/warp_format.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace warp::models::gemma4_12b {
namespace {

inline constexpr uint64_t kMinKvArenaVaCapacityBytes = 4ULL * kGiB;
inline constexpr uint64_t kScratchAlign = 256ULL;
inline constexpr size_t kKvMinHeadroomPages = 2U;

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

struct PersistentRopeTable {
    kernels::RopeTab tab{};
    ScopedPersistentScratch lo;
    ScopedPersistentScratch hi;
};

[[nodiscard]] size_t compute_bounded_kv_max_pages(uint64_t required_bytes, int max_chunk_tokens,
                                                  int block_tokens, int num_layers,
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
resolve_bf16_tensor(const WarpTensorIndex& index, std::string_view name,
                    std::string_view expected_section, const std::byte* section_base,
                    uint64_t section_bytes, std::span<const uint64_t> expected_shape) {
    const WarpTensorDesc* desc = index.find(name);
    if (desc == nullptr) {
        return Result<const void*>::failure(
            std::format("missing tensor '{}' in tensors.index", name));
    }
    if (desc->section != expected_section) {
        return Result<const void*>::failure(std::format(
            "tensor '{}' in section '{}' (expected '{}')", name, desc->section, expected_section));
    }
    if (desc->codec != WarpCodec::BF16) {
        return Result<const void*>::failure(std::format(
            "tensor '{}' has codec '{}' (expected BF16)", name, warp_codec_name(desc->codec)));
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

[[nodiscard]] Result<Int4WeightView>
resolve_int4_tensor(const WarpTensorIndex& index, std::string_view name,
                    const std::byte* dense_base, uint64_t dense_bytes, int64_t expected_n,
                    int64_t expected_k, uint64_t& active_bytes_accum) {
    const WarpTensorDesc* desc = index.find(name);
    if (desc == nullptr) {
        return Result<Int4WeightView>::failure(
            std::format("missing INT4 tensor '{}' in tensors.index", name));
    }
    if (desc->section != "dense" || desc->codec != WarpCodec::INT4_SYM_G32) {
        return Result<Int4WeightView>::failure(
            std::format("tensor '{}' expected dense/INT4_SYM_G32", name));
    }
    if (desc->shape.size() != 2U || desc->shape[0] != static_cast<uint64_t>(expected_n) ||
        desc->shape[1] != static_cast<uint64_t>(expected_k)) {
        return Result<Int4WeightView>::failure(
            std::format("tensor '{}' expected shape [{}, {}]", name, expected_n, expected_k));
    }
    uint64_t codes_end = 0ULL;
    uint64_t scales_end = 0ULL;
    if (!checked_add_u64(desc->data_offset, desc->data_size, codes_end) ||
        codes_end > dense_bytes ||
        !checked_add_u64(desc->scales_offset, desc->scales_size, scales_end) ||
        scales_end > dense_bytes) {
        return Result<Int4WeightView>::failure(
            std::format("INT4 tensor '{}' payload exceeds dense section", name));
    }
    active_bytes_accum += desc->data_size + desc->scales_size;
    return Result<Int4WeightView>::success(Int4WeightView{
        .codes = reinterpret_cast<const uint8_t*>(dense_base + desc->data_offset),
        .scales = reinterpret_cast<const uint16_t*>(dense_base + desc->scales_offset),
        .n = expected_n,
        .k = expected_k,
    });
}

[[nodiscard]] Result<PersistentRopeTable>
build_and_upload_rope_table(ScratchArena& scratch, int head_dim, int rotary_pairs, double theta,
                            int64_t max_positions, cudaStream_t stream) {
    const size_t lo_count = kernels::rope_lo_floats(rotary_pairs);
    const size_t hi_count = kernels::rope_hi_floats(rotary_pairs, max_positions);
    std::vector<float> h_lo(lo_count);
    std::vector<float> h_hi(hi_count);
    if (const warp_status_t st =
            kernels::build_rope_table(head_dim, rotary_pairs, theta, max_positions, h_lo, h_hi);
        st != WARP_OK) {
        return Result<PersistentRopeTable>::failure("failed to build RoPE table on host");
    }

    const size_t lo_alloc_bytes =
        static_cast<size_t>(round_up_u64(lo_count * sizeof(float), kScratchAlign));
    const size_t hi_alloc_bytes =
        static_cast<size_t>(round_up_u64(hi_count * sizeof(float), kScratchAlign));
    auto lo_alloc = ScopedPersistentScratch::allocate(scratch, lo_alloc_bytes, kScratchAlign);
    if (!lo_alloc.ok()) {
        return Result<PersistentRopeTable>::failure(std::format(
            "VA_Scratch persistent slice exhausted allocating RoPE lo table: {}", lo_alloc.error));
    }
    auto hi_alloc = ScopedPersistentScratch::allocate(scratch, hi_alloc_bytes, kScratchAlign);
    if (!hi_alloc.ok()) {
        return Result<PersistentRopeTable>::failure(std::format(
            "VA_Scratch persistent slice exhausted allocating RoPE hi table: {}", hi_alloc.error));
    }

    // Declared after h_lo/h_hi/lo_alloc/hi_alloc so destructor syncs stream before freeing memory.
    StreamSyncGuard dma_sync(stream, /*armed=*/true);
    auto* d_lo = reinterpret_cast<float*>(lo_alloc.value->va());
    auto* d_hi = reinterpret_cast<float*>(hi_alloc.value->va());
    if (cudaMemcpyAsync(d_lo, h_lo.data(), lo_count * sizeof(float), cudaMemcpyHostToDevice,
                        stream) != cudaSuccess ||
        cudaMemcpyAsync(d_hi, h_hi.data(), hi_count * sizeof(float), cudaMemcpyHostToDevice,
                        stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
        return Result<PersistentRopeTable>::failure(
            "failed to upload RoPE tables to VA_Scratch persistent slice");
    }
    dma_sync.dismiss();

    return Result<PersistentRopeTable>::success(PersistentRopeTable{
        .tab =
            kernels::RopeTab{
                .lo = d_lo,
                .hi = d_hi,
                .head_dim = head_dim,
                .rotary_pairs = rotary_pairs,
                .max_positions = max_positions,
            },
        .lo = std::move(*lo_alloc.value),
        .hi = std::move(*hi_alloc.value),
    });
}

[[nodiscard]] warp_status_t build_and_upload_rope_hi(ScratchArena& scratch, int head_dim,
                                                     int rotary_pairs, double theta,
                                                     int64_t max_positions, cudaStream_t stream,
                                                     ScopedPersistentScratch& out_hi) {
    const size_t lo_count = kernels::rope_lo_floats(rotary_pairs);
    const size_t hi_count = kernels::rope_hi_floats(rotary_pairs, max_positions);
    std::vector<float> h_lo(lo_count);
    std::vector<float> h_hi(hi_count);
    if (const warp_status_t st =
            kernels::build_rope_table(head_dim, rotary_pairs, theta, max_positions, h_lo, h_hi);
        st != WARP_OK) {
        return st;
    }

    const size_t hi_alloc_bytes =
        static_cast<size_t>(round_up_u64(hi_count * sizeof(float), kScratchAlign));
    auto hi_alloc = ScopedPersistentScratch::allocate(scratch, hi_alloc_bytes, kScratchAlign);
    if (!hi_alloc.ok()) {
        return WARP_REFUSED_CAPACITY;
    }

    // Declared after h_hi and hi_alloc so destructor syncs stream before freeing host/device mem.
    StreamSyncGuard dma_sync(stream, /*armed=*/true);
    auto* d_hi = reinterpret_cast<float*>(hi_alloc.value->va());
    if (cudaMemcpyAsync(d_hi, h_hi.data(), hi_count * sizeof(float), cudaMemcpyHostToDevice,
                        stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
        return WARP_ERR_CUDA;
    }
    dma_sync.dismiss();
    out_hi = std::move(*hi_alloc.value);
    return WARP_OK;
}

[[nodiscard]] encoders::unified_embedder::UnifiedEmbedderConfig
make_unified_embedder_cfg(const Gemma4_12bUnifiedConfig& uc, float rms_eps) noexcept {
    return encoders::unified_embedder::UnifiedEmbedderConfig{
        .patch_size = uc.patch_size,
        .pooling_kernel_size = uc.pooling_kernel_size,
        .max_soft_tokens = uc.max_soft_tokens,
        .mm_embed_dim = uc.mm_embed_dim,
        .mm_posemb_size = uc.mm_posemb_size,
        .output_proj_dims = uc.output_proj_dims,
        .layer_norm_eps = uc.layer_norm_eps,
        .rms_norm_eps = rms_eps,
        .audio_embed_dim = uc.audio_embed_dim,
        .audio_samples_per_token = uc.audio_samples_per_token,
    };
}

[[nodiscard]] Result<bool>
resolve_unified_weights(const WarpTensorIndex& index, const Gemma4_12bUnifiedConfig& uc,
                        const std::byte* unified_base, uint64_t unified_bytes,
                        encoders::unified_embedder::UnifiedVisionWeights& vis_out,
                        encoders::unified_embedder::UnifiedAudioWeights& aud_out) {
    const auto side =
        static_cast<uint64_t>(uc.patch_size) * static_cast<uint64_t>(uc.pooling_kernel_size);
    const uint64_t patch_dim = side * side * 3ULL;
    const auto mm_dim = static_cast<uint64_t>(uc.mm_embed_dim);
    const auto pos_size = static_cast<uint64_t>(uc.mm_posemb_size);
    const auto out_dim = static_cast<uint64_t>(uc.output_proj_dims);
    const auto aud_dim = static_cast<uint64_t>(uc.audio_embed_dim);

    const std::array<uint64_t, 1U> patch_1d{patch_dim};
    const std::array<uint64_t, 2U> dense_2d{mm_dim, patch_dim};
    const std::array<uint64_t, 1U> mm_1d{mm_dim};
    const std::array<uint64_t, 3U> pos_3d{pos_size, 2ULL, mm_dim};
    const std::array<uint64_t, 2U> vis_proj_2d{out_dim, mm_dim};
    const std::array<uint64_t, 2U> aud_proj_2d{out_dim, aud_dim};

    auto get_bf16 = [&](std::string_view name,
                        std::span<const uint64_t> shape) -> Result<const __nv_bfloat16*> {
        auto r = resolve_bf16_tensor(index, name, kSectionGemma4Unified, unified_base,
                                     unified_bytes, shape);
        if (!r.ok()) {
            return Result<const __nv_bfloat16*>::failure(std::move(r.error));
        }
        return Result<const __nv_bfloat16*>::success(static_cast<const __nv_bfloat16*>(*r.value));
    };

    auto ln1_w = get_bf16("model.vision_embedder.patch_ln1.weight", patch_1d);
    auto ln1_b = get_bf16("model.vision_embedder.patch_ln1.bias", patch_1d);
    auto dense_w = get_bf16("model.vision_embedder.patch_dense.weight", dense_2d);
    auto dense_b = get_bf16("model.vision_embedder.patch_dense.bias", mm_1d);
    auto ln2_w = get_bf16("model.vision_embedder.patch_ln2.weight", mm_1d);
    auto ln2_b = get_bf16("model.vision_embedder.patch_ln2.bias", mm_1d);
    auto pos_emb = get_bf16("model.vision_embedder.pos_embedding", pos_3d);
    auto pnorm_w = get_bf16("model.vision_embedder.pos_norm.weight", mm_1d);
    auto pnorm_b = get_bf16("model.vision_embedder.pos_norm.bias", mm_1d);
    auto vproj_w = get_bf16("model.embed_vision.embedding_projection.weight", vis_proj_2d);
    auto aproj_w = get_bf16("model.embed_audio.embedding_projection.weight", aud_proj_2d);

    for (const auto* r : {&ln1_w, &ln1_b, &dense_w, &dense_b, &ln2_w, &ln2_b, &pos_emb, &pnorm_w,
                          &pnorm_b, &vproj_w, &aproj_w}) {
        if (!r->ok()) {
            return Result<bool>::failure(r->error);
        }
    }

    vis_out = encoders::unified_embedder::UnifiedVisionWeights{
        .patch_ln1_weight = *ln1_w.value,
        .patch_ln1_bias = *ln1_b.value,
        .patch_dense_weight = *dense_w.value,
        .patch_dense_bias = *dense_b.value,
        .patch_ln2_weight = *ln2_w.value,
        .patch_ln2_bias = *ln2_b.value,
        .pos_embedding = *pos_emb.value,
        .pos_norm_weight = *pnorm_w.value,
        .pos_norm_bias = *pnorm_b.value,
        .embedding_projection_weight = *vproj_w.value,
    };
    aud_out = encoders::unified_embedder::UnifiedAudioWeights{
        .embedding_projection_weight = *aproj_w.value,
    };
    return Result<bool>::success(true);
}

} // namespace

Gemma4_12bWeights::~Gemma4_12bWeights() noexcept {
    drafter_.reset();
    if (copy_stream_ != nullptr) {
        (void)cudaStreamSynchronize(copy_stream_);
    }
    if (runtime_ != nullptr) {
        (void)cudaStreamSynchronize(runtime_->compute_stream());
    }
    if (copy_stream_registered_ && runtime_ != nullptr && copy_stream_ != nullptr) {
        (void)runtime_->quiescer().unregister_stream(
            reinterpret_cast<VmmStreamHandle>(copy_stream_));
        copy_stream_registered_ = false;
    }
    if (copy_stream_ != nullptr) {
        (void)cudaStreamDestroy(copy_stream_);
        copy_stream_ = nullptr;
    }
}

Result<std::unique_ptr<Gemma4_12bWeights>>
Gemma4_12bWeights::load(const Gemma4_12bOptions& options) {
    if (options.runtime == nullptr) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
            "Gemma4_12bOptions::runtime must not be null");
    }
    if (options.warp_path.empty()) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
            "Gemma4_12bOptions::warp_path must not be empty");
    }
    if (options.scheduler.max_context_tokens <= 0 || options.scheduler.max_chunk_tokens <= 0 ||
        options.scheduler.max_batch <= 0) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
            "Gemma4_12bOptions::scheduler has invalid dimensions");
    }

    auto file_res = WarpFile::open(options.warp_path);
    if (!file_res.ok()) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(std::format(
            "failed to open .warp file '{}': {}", options.warp_path.string(), file_res.error));
    }
    const WarpFile& warp_file = *file_res.value;

    auto meta_res = warp_file.read_section_text("meta");
    if (!meta_res.ok()) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
            std::format("failed to read .warp meta section: {}", meta_res.error));
    }
    auto vocab_res = WarpVocabTable::load_from_warp(warp_file);
    if (!vocab_res.ok()) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
            std::format("failed to load .warp tokenizer: {}", vocab_res.error));
    }
    auto cfg_res = parse_gemma4_12b_config(*meta_res.value, *vocab_res.value);
    if (!cfg_res.ok()) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(std::move(cfg_res.error));
    }
    auto idx_res = warp_file.load_tensor_index();
    if (!idx_res.ok()) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
            std::format("failed to load tensors.index: {}", idx_res.error));
    }

    const Gemma4_12bConfig& cfg = *cfg_res.value;
    if (options.scheduler.max_context_tokens > cfg.dims.max_position_embeddings) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
            std::format("max_context_tokens ({}) exceeds model max_position_embeddings ({})",
                        options.scheduler.max_context_tokens, cfg.dims.max_position_embeddings));
    }

    core::PipelineARuntime& rt = *options.runtime;

    auto out = std::make_unique<Gemma4_12bWeights>(PrivateTag{});
    out->runtime_ = options.runtime;
    out->warp_path_ = options.warp_path;
    out->vocab_ = std::move(*vocab_res.value);
    out->config_ = std::move(*cfg_res.value);
    out->int4_cal_ = kernels::calibrate_int4_gemm_from_roofline(
        static_cast<int>(rt.prober_result().sm_count), rt.prober_result().bf16_tflops,
        rt.prober_result().int8_tops);

    // Configure SWA and Global attention layouts (Phase 06 Gate A winners).
    out->swa_attn_cfg_ = attn::AttnLayerConfig{
        .n_head = out->config_.dims.num_attention_heads,
        .n_kv = out->config_.num_key_value_heads,
        .head_dim = out->config_.head_dim,
        .window_size = out->config_.sliding_window,
        .attn_scale = 1.0F,
        .k_eq_v = false,
        .kv_layout = attn::kDefaultSwaKvLayout,
        .sub_block_bytes = attn::kDefaultSwaSubBlockBytes,
        .ring_capacity_tokens = 0,
        .max_chunk_tokens = options.scheduler.max_chunk_tokens,
    };
    out->global_attn_cfg_ = attn::AttnLayerConfig{
        .n_head = out->config_.dims.num_attention_heads,
        .n_kv = out->config_.num_global_key_value_heads,
        .head_dim = out->config_.global_head_dim,
        .window_size = 0,
        .attn_scale = 1.0F,
        .k_eq_v = true,
        .kv_layout = attn::kDefaultGlobalKvLayout,
        .sub_block_bytes = attn::kDefaultGlobalSubBlockBytes,
        .ring_capacity_tokens = 0,
        .max_chunk_tokens = options.scheduler.max_chunk_tokens,
    };

    attn::KvBlockGeometry swa_geom{};
    attn::KvBlockGeometry global_geom{};
    if (attn::compute_kv_block_geometry(out->swa_attn_cfg_, swa_geom) != WARP_OK ||
        attn::compute_kv_block_geometry(out->global_attn_cfg_, global_geom) != WARP_OK) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
            "failed to compute Gemma 4 KV block geometry");
    }
    // Gate A winner: Static Ring + CoW SWA paging with O(W) fixed block table (+1 block straddle
    // margin so unaligned chunks up to max_chunk_tokens never alias a live SWA window block).
    const int align_tok = std::lcm(swa_geom.block_tokens, global_geom.block_tokens);
    const int min_ring = (out->config_.sliding_window - 1) + options.scheduler.max_chunk_tokens +
                         (swa_geom.block_tokens - 1);
    out->swa_attn_cfg_.ring_capacity_tokens = ((min_ring + align_tok - 1) / align_tok) * align_tok;

    const WarpTensorIndex& tensor_idx = *idx_res.value;
    const WarpTensorDesc* lm_head_desc = tensor_idx.find("model.language_model.lm_head.weight");
    out->uses_mxfp8_lm_head_ = !options.force_tied_bf16_lm_head && lm_head_desc != nullptr &&
                               lm_head_desc->codec == WarpCodec::MXFP8;

    // Stream dense section into VMM VirtualArena.
    const SectionEntry* dense_sec = warp_file.find_section("dense");
    const SectionEntry* emb_sec = warp_file.find_section("embeddings");
    if (dense_sec == nullptr || emb_sec == nullptr) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
            ".warp file missing required 'dense' or 'embeddings' section");
    }

    uint64_t dense_load_bytes = dense_sec->size;
    if (!out->uses_mxfp8_lm_head_ && lm_head_desc != nullptr && lm_head_desc->section == "dense" &&
        lm_head_desc->data_offset > 0ULL && lm_head_desc->data_offset <= dense_sec->size) {
        bool all_other_before_lm_head = true;
        for (const auto& t : tensor_idx.tensors) {
            if (t.section != "dense" || t.name == lm_head_desc->name) {
                continue;
            }
            uint64_t end_data = 0ULL;
            uint64_t end_scales = 0ULL;
            if (!checked_add_u64(t.data_offset, t.data_size, end_data) ||
                !checked_add_u64(t.scales_offset, t.scales_size, end_scales) ||
                end_data > lm_head_desc->data_offset || end_scales > lm_head_desc->data_offset) {
                all_other_before_lm_head = false;
                break;
            }
        }
        if (all_other_before_lm_head) {
            dense_load_bytes = lm_head_desc->data_offset;
        }
    }

    const uint64_t dense_va_bytes = round_up_u64(dense_load_bytes, kVmmPageBytes);
    auto dense_arena_res = VirtualArena::create(rt.reservoir(), rt.quiescer(),
                                                VirtualArenaConfig{.virtual_bytes = dense_va_bytes,
                                                                   .trailing_guard_pages = 1U,
                                                                   .internal_guard_pages = {}});
    if (!dense_arena_res.ok()) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
            std::format("failed to reserve dense VirtualArena: {}", dense_arena_res.error));
    }
    out->dense_arena_ = std::move(*dense_arena_res.value);
    if (const warp_status_t st = out->dense_arena_.map_range(0U, out->dense_arena_.usable_pages());
        st != WARP_OK) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(std::format(
            "failed to map dense VirtualArena pages (status={})", static_cast<int>(st)));
    }
    const uint64_t dense_aligned_read =
        std::min(dense_sec->stored_size, round_up_u64(dense_load_bytes, kWarpAlign4K));
    if (auto sr = WarpVramStreamer::stream_range(
            warp_file, dense_sec->offset, dense_load_bytes, dense_aligned_read,
            reinterpret_cast<void*>(out->dense_arena_.base_va()), out->dense_arena_.usable_bytes());
        !sr.ok()) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
            std::format("failed to stream dense section to VRAM: {}", sr.error));
    }

    // Load embeddings into PortableMapped Pinned Host RAM (MXFP8 lm_head) or VRAM (tied BF16).
    const std::byte* emb_base = nullptr;
    if (out->uses_mxfp8_lm_head_) {
        PinnedLoadOptions pin_opts{};
        pin_opts.register_mode = HostRegisterMode::PortableMapped;
        auto pin_res = PinnedWarpLoader::load_section(warp_file, "embeddings", pin_opts);
        if (!pin_res.ok()) {
            return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(std::format(
                "failed to load embeddings into PortableMapped pinned RAM: {}", pin_res.error));
        }
        out->embed_pinned_arena_ = std::move(*pin_res.value);
        emb_base = static_cast<const std::byte*>(out->embed_pinned_arena_.device_ptr());
    } else {
        const uint64_t emb_va_bytes = round_up_u64(emb_sec->size, kVmmPageBytes);
        auto emb_arena_res = VirtualArena::create(rt.reservoir(), rt.quiescer(),
                                                  VirtualArenaConfig{.virtual_bytes = emb_va_bytes,
                                                                     .trailing_guard_pages = 1U,
                                                                     .internal_guard_pages = {}});
        if (!emb_arena_res.ok()) {
            return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
                std::format("failed to reserve embeddings VirtualArena: {}", emb_arena_res.error));
        }
        out->embed_vram_arena_ = std::move(*emb_arena_res.value);
        if (const warp_status_t st =
                out->embed_vram_arena_.map_range(0U, out->embed_vram_arena_.usable_pages());
            st != WARP_OK) {
            return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(std::format(
                "failed to map embeddings VirtualArena pages (status={})", static_cast<int>(st)));
        }
        if (auto sr = WarpVramStreamer::stream_section(
                warp_file, "embeddings", reinterpret_cast<void*>(out->embed_vram_arena_.base_va()),
                out->embed_vram_arena_.usable_bytes());
            !sr.ok()) {
            return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
                std::format("failed to stream embeddings section to VRAM: {}", sr.error));
        }
        emb_base = reinterpret_cast<const std::byte*>(out->embed_vram_arena_.base_va());
    }

    // Create demand-paged SWA & Global KV arenas with VA sized to usable VRAM (0 B physical at
    // rest via Zero-Page) and max_pages bounded to configured (max_batch, max_context_tokens)
    // plus prefix-cache CoW burst headroom.
    const uint64_t kv_arena_va_bytes =
        std::max(kMinKvArenaVaCapacityBytes,
                 round_up_u64(rt.prober_result().vram_usable_bytes, kVmmPageBytes));
    const size_t kv_arena_max_pages = static_cast<size_t>(kv_arena_va_bytes / kVmmPageBytes);
    const uint64_t swa_req_bytes = attn::estimate_model_kv_bytes(
        out->config_.num_swa_layers, out->swa_attn_cfg_, 0, out->global_attn_cfg_,
        options.scheduler.max_context_tokens, options.scheduler.max_batch);
    const uint64_t global_req_bytes = attn::estimate_model_kv_bytes(
        0, out->swa_attn_cfg_, out->config_.num_global_layers, out->global_attn_cfg_,
        options.scheduler.max_context_tokens, options.scheduler.max_batch);
    const size_t swa_max_pages = compute_bounded_kv_max_pages(
        swa_req_bytes, options.scheduler.max_chunk_tokens, swa_geom.block_tokens,
        out->config_.num_swa_layers, options.scheduler.enable_prefix_cache, kv_arena_max_pages);
    const size_t global_max_pages = compute_bounded_kv_max_pages(
        global_req_bytes, options.scheduler.max_chunk_tokens, global_geom.block_tokens,
        out->config_.num_global_layers, options.scheduler.enable_prefix_cache, kv_arena_max_pages);

    auto swa_kv_res = KvArena::create(rt.reservoir(), rt.quiescer(),
                                      KvArenaConfig{.va_capacity_bytes = kv_arena_va_bytes,
                                                    .sub_block_bytes = kKvSubBlock64KiB,
                                                    .max_pages = swa_max_pages});
    if (!swa_kv_res.ok()) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
            std::format("failed to create SWA KvArena: {}", swa_kv_res.error));
    }
    out->swa_kv_arena_ = std::move(*swa_kv_res.value);

    auto global_kv_res = KvArena::create(rt.reservoir(), rt.quiescer(),
                                         KvArenaConfig{.va_capacity_bytes = kv_arena_va_bytes,
                                                       .sub_block_bytes = kKvSubBlock64KiB,
                                                       .max_pages = global_max_pages});
    if (!global_kv_res.ok()) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
            std::format("failed to create Global KvArena: {}", global_kv_res.error));
    }
    out->global_kv_arena_ = std::move(*global_kv_res.value);

    // Resolve all tensor pointers strictly from tensors.index.
    const auto* dense_base = reinterpret_cast<const std::byte*>(out->dense_arena_.base_va());
    const uint64_t dense_bytes = dense_load_bytes;
    const uint64_t emb_bytes = emb_sec->size;
    const auto vocab_u64 = static_cast<uint64_t>(out->config_.dims.vocab_size);
    const auto hidden_u64 = static_cast<uint64_t>(out->config_.dims.hidden_size);
    const auto ffn_u64 = static_cast<uint64_t>(out->config_.dims.intermediate_size);

    const std::array<uint64_t, 2U> emb_shape{vocab_u64, hidden_u64};
    auto emb_res = resolve_bf16_tensor(tensor_idx, "model.language_model.embed_tokens.weight",
                                       "embeddings", emb_base, emb_bytes, emb_shape);
    if (!emb_res.ok()) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(std::move(emb_res.error));
    }
    out->embed_table_ = static_cast<const __nv_bfloat16*>(*emb_res.value);

    const std::array<uint64_t, 1U> hidden_shape{hidden_u64};
    auto fnorm_res = resolve_bf16_tensor(tensor_idx, "model.language_model.norm.weight", "dense",
                                         dense_base, dense_bytes, hidden_shape);
    if (!fnorm_res.ok()) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(std::move(fnorm_res.error));
    }
    out->final_norm_w_ = *fnorm_res.value;
    out->final_norm_dtype_ = kernels::WarpElemDType::BF16;

    uint64_t active_weight_bytes = 0ULL;
    if (out->uses_mxfp8_lm_head_) {
        if (lm_head_desc->section != "dense" || lm_head_desc->shape.size() != 2U ||
            lm_head_desc->shape[0] != vocab_u64 || lm_head_desc->shape[1] != hidden_u64) {
            return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
                "lm_head.weight MXFP8 descriptor shape/section mismatch");
        }
        uint64_t c_end = 0ULL;
        uint64_t s_end = 0ULL;
        if (!checked_add_u64(lm_head_desc->data_offset, lm_head_desc->data_size, c_end) ||
            c_end > dense_bytes ||
            !checked_add_u64(lm_head_desc->scales_offset, lm_head_desc->scales_size, s_end) ||
            s_end > dense_bytes) {
            return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
                "lm_head.weight MXFP8 payload exceeds dense section");
        }
        out->lm_head_mxfp8_ = Mxfp8WeightView{
            .codes = dense_base + lm_head_desc->data_offset,
            .scales = dense_base + lm_head_desc->scales_offset,
            .n = vocab_u64,
            .k = hidden_u64,
        };
        active_weight_bytes += lm_head_desc->data_size + lm_head_desc->scales_size;
    } else {
        out->lm_head_bf16_ = reinterpret_cast<const std::byte*>(out->embed_table_);
        active_weight_bytes += vocab_u64 * hidden_u64 * sizeof(uint16_t);
    }

    const std::array<uint64_t, 1U> scalar_shape{1ULL};
    out->layers_.resize(static_cast<size_t>(out->config_.dims.num_hidden_layers));
    for (int l = 0; l < out->config_.dims.num_hidden_layers; ++l) {
        const bool is_global = out->config_.layers.is_global[static_cast<size_t>(l)];
        const int hd = is_global ? out->config_.global_head_dim : out->config_.head_dim;
        const int n_kv =
            is_global ? out->config_.num_global_key_value_heads : out->config_.num_key_value_heads;
        const int64_t q_dim =
            static_cast<int64_t>(out->config_.dims.num_attention_heads) * static_cast<int64_t>(hd);
        const int64_t qkv_n = q_dim + (static_cast<int64_t>(is_global ? 1 : 2) *
                                       static_cast<int64_t>(n_kv) * static_cast<int64_t>(hd));
        const std::string pfx = std::format("model.language_model.layers.{}.", l);

        Gemma4LayerWeights& lw = out->layers_[static_cast<size_t>(l)];
        lw.is_global = is_global;
        lw.group_idx = out->config_.layers.group_index[static_cast<size_t>(l)];

        auto in_norm = resolve_bf16_tensor(tensor_idx, pfx + "input_layernorm.weight", "dense",
                                           dense_base, dense_bytes, hidden_shape);
        if (!in_norm.ok()) {
            return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(std::move(in_norm.error));
        }
        lw.input_layernorm_w = *in_norm.value;
        lw.input_layernorm_dtype = kernels::WarpElemDType::BF16;

        const std::string qkv_name =
            pfx + (is_global ? "self_attn.qk_proj.weight" : "self_attn.qkv_proj.weight");
        auto qkv = resolve_int4_tensor(tensor_idx, qkv_name, dense_base, dense_bytes, qkv_n,
                                       out->config_.dims.hidden_size, active_weight_bytes);
        if (!qkv.ok()) {
            return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(std::move(qkv.error));
        }
        lw.qkv_or_qk_proj = *qkv.value;

        const std::array<uint64_t, 1U> hd_shape{static_cast<uint64_t>(hd)};
        auto qn = resolve_bf16_tensor(tensor_idx, pfx + "self_attn.q_norm.weight", "dense",
                                      dense_base, dense_bytes, hd_shape);
        auto kn = resolve_bf16_tensor(tensor_idx, pfx + "self_attn.k_norm.weight", "dense",
                                      dense_base, dense_bytes, hd_shape);
        if (!qn.ok() || !kn.ok()) {
            return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
                !qn.ok() ? std::move(qn.error) : std::move(kn.error));
        }
        lw.q_norm_w = static_cast<const __nv_bfloat16*>(*qn.value);
        lw.k_norm_w = static_cast<const __nv_bfloat16*>(*kn.value);
        if (is_global) {
            out->last_global_group_idx_ = lw.group_idx;
            out->last_global_k_norm_w_ = lw.k_norm_w;
        } else {
            out->last_swa_group_idx_ = lw.group_idx;
        }

        auto o_proj = resolve_int4_tensor(tensor_idx, pfx + "self_attn.o_proj.weight", dense_base,
                                          dense_bytes, out->config_.dims.hidden_size, q_dim,
                                          active_weight_bytes);
        if (!o_proj.ok()) {
            return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(std::move(o_proj.error));
        }
        lw.o_proj = *o_proj.value;

        auto post_attn = resolve_bf16_tensor(tensor_idx, pfx + "post_attention_layernorm.weight",
                                             "dense", dense_base, dense_bytes, hidden_shape);
        auto pre_ffw = resolve_bf16_tensor(tensor_idx, pfx + "pre_feedforward_layernorm.weight",
                                           "dense", dense_base, dense_bytes, hidden_shape);
        auto post_ffw = resolve_bf16_tensor(tensor_idx, pfx + "post_feedforward_layernorm.weight",
                                            "dense", dense_base, dense_bytes, hidden_shape);
        auto lscalar = resolve_bf16_tensor(tensor_idx, pfx + "layer_scalar", "dense", dense_base,
                                           dense_bytes, scalar_shape);
        if (!post_attn.ok() || !pre_ffw.ok() || !post_ffw.ok() || !lscalar.ok()) {
            return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
                std::format("layer {} missing or non-BF16 norm/layer_scalar weight", l));
        }
        lw.post_attn_norm_w = *post_attn.value;
        lw.post_attn_norm_dtype = kernels::WarpElemDType::BF16;
        lw.pre_ffw_norm_w = *pre_ffw.value;
        lw.pre_ffw_norm_dtype = kernels::WarpElemDType::BF16;
        lw.post_ffw_norm_w = *post_ffw.value;
        lw.post_ffw_norm_dtype = kernels::WarpElemDType::BF16;
        lw.layer_scalar = *lscalar.value;
        lw.layer_scalar_dtype = kernels::WarpElemDType::BF16;

        auto gate_up = resolve_int4_tensor(tensor_idx, pfx + "mlp.gate_up_proj.weight", dense_base,
                                           dense_bytes, static_cast<int64_t>(ffn_u64 * 2ULL),
                                           out->config_.dims.hidden_size, active_weight_bytes);
        auto down = resolve_int4_tensor(tensor_idx, pfx + "mlp.down_proj.weight", dense_base,
                                        dense_bytes, out->config_.dims.hidden_size,
                                        static_cast<int64_t>(ffn_u64), active_weight_bytes);
        if (!gate_up.ok() || !down.ok()) {
            return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
                std::format("layer {} missing MLP INT4 weight", l));
        }
        lw.gate_up_proj = *gate_up.value;
        lw.down_proj = *down.value;
    }

    // Build and upload SWA & Global RoPE tables into VA_Scratch's non-aliased persistent slice.
    const int swa_rot_pairs = static_cast<int>(std::llround(
        static_cast<double>(out->config_.head_dim / 2) * out->config_.rope.sliding_partial_factor));
    const int global_rot_pairs =
        static_cast<int>(std::llround(static_cast<double>(out->config_.global_head_dim / 2) *
                                      out->config_.rope.full_partial_factor));

    auto swa_rope = build_and_upload_rope_table(
        rt.scratch_arena(), out->config_.head_dim, swa_rot_pairs, out->config_.rope.sliding_theta,
        options.scheduler.max_context_tokens, rt.compute_stream());
    if (!swa_rope.ok()) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(std::move(swa_rope.error));
    }
    out->swa_rope_tab_ = swa_rope.value->tab;
    out->swa_rope_lo_scratch_ = std::move(swa_rope.value->lo);
    out->swa_rope_hi_scratch_ = std::move(swa_rope.value->hi);

    auto global_rope = build_and_upload_rope_table(
        rt.scratch_arena(), out->config_.global_head_dim, global_rot_pairs,
        out->config_.rope.full_theta, options.scheduler.max_context_tokens, rt.compute_stream());
    if (!global_rope.ok()) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(std::move(global_rope.error));
    }
    out->global_rope_tab_ = global_rope.value->tab;
    out->global_rope_lo_scratch_ = std::move(global_rope.value->lo);
    out->global_rope_hi_scratch_ = std::move(global_rope.value->hi);

    // Prepare lm_head GEMM on the shared Pipeline A cuBLASLt executor.
    out->lm_head_key_ = CublasLtAlgoKey{
        .precision = out->uses_mxfp8_lm_head_ ? CublasLtPrecision::MXFP8 : CublasLtPrecision::BF16,
        .n = vocab_u64,
        .k = hidden_u64,
        .regime = CublasLtRegime::Decode,
        .output_dtype = CublasLtOutputDtype::FP32,
        .output_layout = CublasLtOutputLayout::RowMajor,
    };
    const CublasLtPrepareSpec lm_spec{
        .key = out->lm_head_key_,
        .weight_sample = out->uses_mxfp8_lm_head_ ? out->lm_head_mxfp8_.codes : out->lm_head_bf16_,
        .weight_scale_sample = out->uses_mxfp8_lm_head_ ? out->lm_head_mxfp8_.scales : nullptr,
    };
    if (const warp_status_t st = rt.cublaslt_executor().prepare_one(rt.cublaslt_pipeline(), lm_spec,
                                                                    rt.compute_stream());
        st != WARP_OK) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(std::format(
            "CublasLtExecutor::prepare_one failed for lm_head (status={})", static_cast<int>(st)));
    }

    constexpr uint64_t kLmHeadVocabSliceRows = 16384ULL;
    if (vocab_u64 >= (2ULL * kLmHeadVocabSliceRows) &&
        (vocab_u64 % kLmHeadVocabSliceRows) == 0ULL) {
        out->lm_head_slice_key_ = out->lm_head_key_;
        out->lm_head_slice_key_.n = kLmHeadVocabSliceRows;
        const CublasLtPrepareSpec lm_slice_spec{
            .key = out->lm_head_slice_key_,
            .weight_sample =
                out->uses_mxfp8_lm_head_ ? out->lm_head_mxfp8_.codes : out->lm_head_bf16_,
            .weight_scale_sample = out->uses_mxfp8_lm_head_ ? out->lm_head_mxfp8_.scales : nullptr,
        };
        if (const warp_status_t st = rt.cublaslt_executor().prepare_one(
                rt.cublaslt_pipeline(), lm_slice_spec, rt.compute_stream());
            st != WARP_OK) {
            return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
                std::format("CublasLtExecutor::prepare_one failed for lm_head slice (status={})",
                            static_cast<int>(st)));
        }
        out->lm_head_vocab_slices_ = static_cast<int>(vocab_u64 / kLmHeadVocabSliceRows);
    }

    // Optional always-resident UnifiedEmbedder (vision + audio, 99.9 MiB BF16 -> 50-page VMM).
    const SectionEntry* unified_sec = warp_file.find_section(kSectionGemma4Unified);
    if (out->config_.unified.present != (unified_sec != nullptr)) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
            ".warp vision_config/audio_config metadata and 'gemma4_unified' section mismatch");
    }
    if (options.scheduler.vision_mode == WARP_VISION_MODE_ENCODER_REGION) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
            "WARP_VISION_MODE_ENCODER_REGION is unsupported for Gemma 4 12B UnifiedEmbedder");
    }
    if (out->config_.unified.present) {
        const size_t bidir_bytes = static_cast<size_t>(round_up_u64(
            static_cast<uint64_t>(scheduler::kMaxMultimodalSpans) * sizeof(attn::AttnBidirSpan),
            kScratchAlign));
        auto bidir_alloc =
            ScopedPersistentScratch::allocate(rt.scratch_arena(), bidir_bytes, kScratchAlign);
        if (!bidir_alloc.ok()) {
            return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
                std::format("VA_Scratch persistent slice exhausted allocating d_bidir_spans: {}",
                            bidir_alloc.error));
        }
        out->d_bidir_spans_scratch_ = std::move(*bidir_alloc.value);
        out->d_bidir_spans_ =
            reinterpret_cast<attn::AttnBidirSpan*>(out->d_bidir_spans_scratch_.va());

        auto media_emb_res =
            VirtualArena::create(rt.reservoir(), rt.quiescer(),
                                 VirtualArenaConfig{.virtual_bytes = kMediaEmbedArenaVaBytes,
                                                    .trailing_guard_pages = 1U,
                                                    .internal_guard_pages = {}});
        if (!media_emb_res.ok()) {
            return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
                std::format("failed to reserve media_embed_arena: {}", media_emb_res.error));
        }
        out->media_embed_arena_ = std::move(*media_emb_res.value);

        out->unified_vision_cfg_ = make_unified_embedder_cfg(
            out->config_.unified, out->config_.unified.vision_rms_norm_eps);
        out->unified_audio_cfg_ = make_unified_embedder_cfg(
            out->config_.unified, out->config_.unified.audio_rms_norm_eps);

        if (options.scheduler.vision_mode == WARP_VISION_MODE_DISABLED) {
            out->unified_mode_ = WARP_VISION_MODE_DISABLED;
        } else {
            if (const warp_status_t uni_st = out->load_unified_into_vram(&warp_file, &tensor_idx);
                uni_st != WARP_OK) {
                return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(std::format(
                    "failed to initialize Gemma 4 12B UnifiedEmbedder in VRAM (status={})",
                    static_cast<int>(uni_st)));
            }
            out->unified_mode_ = WARP_VISION_MODE_VRAM;
        }
    } else if (options.scheduler.vision_mode == WARP_VISION_MODE_VRAM) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
            "WARP_VISION_MODE_VRAM requested for text-only .warp file without 'gemma4_unified'");
    }

    if (cudaStreamSynchronize(rt.compute_stream()) != cudaSuccess) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
            "failed to synchronize compute stream after weight/RoPE/cuBLASLt setup");
    }

    const uint64_t vram_weights_bytes =
        (out->dense_arena_.mapped_pages() + out->embed_vram_arena_.mapped_pages()) * kVmmPageBytes;
    const uint64_t swa_active_bytes = attn::estimate_model_kv_bytes(
        out->config_.num_swa_layers, out->swa_attn_cfg_, 0, out->global_attn_cfg_,
        options.scheduler.max_context_tokens, 1);

    out->max_context_tokens_ = options.scheduler.max_context_tokens;
    out->model_info_ = scheduler::EngineModelInfo{
        .model_id = out->config_.model_id,
        .vocab_size = out->config_.dims.vocab_size,
        .hidden_size = out->config_.dims.hidden_size,
        .num_layers = out->config_.dims.num_hidden_layers,
        .max_context_tokens = options.scheduler.max_context_tokens,
        .uses_mxfp8_lm_head = out->uses_mxfp8_lm_head_,
        .vram_weights_bytes = vram_weights_bytes,
        .active_weight_bytes_per_token = active_weight_bytes,
        .kv_bytes_per_token_per_seq = static_cast<uint64_t>(out->config_.num_global_layers) *
                                      static_cast<uint64_t>(global_geom.bytes_per_token_total),
        .swa_active_kv_bytes_per_seq = swa_active_bytes,
    };

    if (warp_file.find_section("drafter/mtp") != nullptr) {
        const bool start_drafter = (options.scheduler.speculative == WARP_SPECULATIVE_AUTO ||
                                    options.scheduler.speculative == WARP_SPECULATIVE_ENABLED);
        const speculative::mtp::Gemma4MtpOptions mtp_opts{
            .warp_file = &warp_file,
            .reservoir = &rt.reservoir(),
            .quiescer = &rt.quiescer(),
            .cublaslt = &rt.cublaslt_executor(),
            .swa_kv_arena = &out->swa_kv_arena_,
            .global_kv_arena = &out->global_kv_arena_,
            .swa_attn_cfg = out->swa_attn_cfg_,
            .global_attn_cfg = out->global_attn_cfg_,
            .target_views = out->target_frozen_kv_views(),
            .sm_count = static_cast<int>(rt.prober_result().sm_count),
            .max_context_tokens = options.scheduler.max_context_tokens,
            .start_enabled = start_drafter,
            .cublaslt_pipeline = &rt.cublaslt_pipeline(),
        };
        auto mtp_res = speculative::mtp::Gemma4MtpDrafter::create(mtp_opts);
        if (!mtp_res.ok()) {
            return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
                std::format("failed to initialize Gemma 4 12B MTP drafter: {}", mtp_res.error));
        }
        out->drafter_ = std::move(*mtp_res.value);
    }

    return Result<std::unique_ptr<Gemma4_12bWeights>>::success(std::move(out));
}

scheduler::TargetFrozenKvViews Gemma4_12bWeights::target_frozen_kv_views() const noexcept {
    return scheduler::TargetFrozenKvViews{
        .d_embed_table = reinterpret_cast<const uint16_t*>(embed_table_),
        .embed_scale = config_.norm.embed_scale,
        .vocab_size = config_.dims.vocab_size,
        .hidden_size = config_.dims.hidden_size,
        .last_swa_group_idx = last_swa_group_idx_,
        .last_global_group_idx = last_global_group_idx_,
        .d_last_global_k_norm_w = reinterpret_cast<const uint16_t*>(last_global_k_norm_w_),
        .swa_rope_tab = swa_rope_tab_,
        .global_rope_tab = global_rope_tab_,
    };
}

std::vector<VirtualArena*> Gemma4_12bWeights::weight_arenas() {
    std::vector<VirtualArena*> out;
    if (dense_arena_.valid()) {
        out.push_back(&dense_arena_);
    }
    if (embed_vram_arena_.valid()) {
        out.push_back(&embed_vram_arena_);
    }
    if (unified_arena_.valid() && unified_mode_ == WARP_VISION_MODE_VRAM) {
        out.push_back(&unified_arena_);
    }
    return out;
}

warp_status_t Gemma4_12bWeights::load_unified_into_vram(const WarpFile* open_file,
                                                        const WarpTensorIndex* open_index) {
    if (runtime_ == nullptr || !config_.unified.present) {
        return WARP_ERR_INTERNAL;
    }
    core::PipelineARuntime& rt = *runtime_;

    if (!d_bidir_spans_scratch_.valid()) {
        const size_t bidir_bytes = static_cast<size_t>(round_up_u64(
            static_cast<uint64_t>(scheduler::kMaxMultimodalSpans) * sizeof(attn::AttnBidirSpan),
            kScratchAlign));
        auto bidir_alloc =
            ScopedPersistentScratch::allocate(rt.scratch_arena(), bidir_bytes, kScratchAlign);
        if (!bidir_alloc.ok()) {
            return WARP_REFUSED_CAPACITY;
        }
        d_bidir_spans_scratch_ = std::move(*bidir_alloc.value);
        d_bidir_spans_ = reinterpret_cast<attn::AttnBidirSpan*>(d_bidir_spans_scratch_.va());
    }
    if (!media_embed_arena_.valid()) {
        auto media_emb_res =
            VirtualArena::create(rt.reservoir(), rt.quiescer(),
                                 VirtualArenaConfig{.virtual_bytes = kMediaEmbedArenaVaBytes,
                                                    .trailing_guard_pages = 1U,
                                                    .internal_guard_pages = {}});
        if (!media_emb_res.ok()) {
            return WARP_ERR_OUT_OF_MEMORY;
        }
        media_embed_arena_ = std::move(*media_emb_res.value);
    }
    if (copy_stream_ == nullptr) {
        if (const cudaError_t err = cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking);
            err != cudaSuccess) {
            return WARP_ERR_CUDA;
        }
    }
    if (!copy_stream_registered_) {
        if (const warp_status_t reg_st =
                rt.quiescer().register_stream(reinterpret_cast<VmmStreamHandle>(copy_stream_));
            reg_st != WARP_OK) {
            return reg_st;
        }
        copy_stream_registered_ = true;
    }

    std::optional<WarpFile> owned_file;
    const WarpFile* wf = open_file;
    if (wf == nullptr) {
        auto wf_res = WarpFile::open(warp_path_);
        if (!wf_res.ok()) {
            return WARP_ERR_IO;
        }
        owned_file = std::move(*wf_res.value);
        wf = &(*owned_file);
    }
    const SectionEntry* unified_sec = wf->find_section(kSectionGemma4Unified);
    if (unified_sec == nullptr || unified_sec->size == 0ULL) {
        return WARP_ERR_IO;
    }

    std::optional<WarpTensorIndex> owned_idx;
    const WarpTensorIndex* idx = open_index;
    if (idx == nullptr) {
        auto idx_res = wf->load_tensor_index();
        if (!idx_res.ok()) {
            return WARP_ERR_IO;
        }
        owned_idx = std::move(*idx_res.value);
        idx = &(*owned_idx);
    }

    if (!unified_arena_.valid()) {
        const uint64_t unified_va_bytes = round_up_u64(unified_sec->size, kVmmPageBytes);
        auto uni_arena_res =
            VirtualArena::create(rt.reservoir(), rt.quiescer(),
                                 VirtualArenaConfig{.virtual_bytes = unified_va_bytes,
                                                    .trailing_guard_pages = 1U,
                                                    .internal_guard_pages = {}});
        if (!uni_arena_res.ok()) {
            return WARP_ERR_OUT_OF_MEMORY;
        }
        unified_arena_ = std::move(*uni_arena_res.value);
    }

    const bool already_mapped = (unified_arena_.mapped_pages() == unified_arena_.usable_pages());
    if (!already_mapped) {
        if (unified_arena_.mapped_pages() > 0U) {
            if (const warp_status_t ust =
                    unified_arena_.unmap_range(0U, unified_arena_.usable_pages());
                ust != WARP_OK) {
                return ust;
            }
        }
        if (const warp_status_t map_st =
                unified_arena_.map_range(0U, unified_arena_.usable_pages());
            map_st != WARP_OK) {
            if (unified_arena_.mapped_pages() > 0U) {
                (void)unified_arena_.unmap_range(0U, unified_arena_.usable_pages());
            }
            return map_st;
        }
        if (auto sr = WarpVramStreamer::stream_section(
                *wf, kSectionGemma4Unified, reinterpret_cast<void*>(unified_arena_.base_va()),
                unified_arena_.usable_bytes());
            !sr.ok()) {
            (void)unified_arena_.unmap_range(0U, unified_arena_.usable_pages());
            return WARP_ERR_IO;
        }
    }

    encoders::unified_embedder::UnifiedVisionWeights vis_w{};
    encoders::unified_embedder::UnifiedAudioWeights aud_w{};
    const auto* uni_base = reinterpret_cast<const std::byte*>(unified_arena_.base_va());
    if (auto ur = resolve_unified_weights(*idx, config_.unified, uni_base, unified_sec->size, vis_w,
                                          aud_w);
        !ur.ok()) {
        if (!already_mapped) {
            (void)unified_arena_.unmap_range(0U, unified_arena_.usable_pages());
        }
        return WARP_ERR_INTERNAL;
    }

    if (!unified_prepared_) {
        if (const warp_status_t prep_st = encoders::unified_embedder::UnifiedEmbedder::prepare(
                unified_vision_cfg_, rt.cublaslt_executor(), rt.cublaslt_pipeline(),
                rt.compute_stream());
            prep_st != WARP_OK) {
            if (!already_mapped) {
                (void)unified_arena_.unmap_range(0U, unified_arena_.usable_pages());
            }
            return prep_st;
        }
        unified_prepared_ = true;
    }
    if (cudaStreamSynchronize(rt.compute_stream()) != cudaSuccess) {
        if (!already_mapped) {
            (void)unified_arena_.unmap_range(0U, unified_arena_.usable_pages());
        }
        return WARP_ERR_CUDA;
    }

    unified_vision_weights_ = vis_w;
    unified_audio_weights_ = aud_w;
    return WARP_OK;
}

warp_status_t Gemma4_12bWeights::set_unified_mode(warp_vision_mode_t target_mode, bool is_parked) {
    if (runtime_ == nullptr) {
        return WARP_ERR_INTERNAL;
    }
    if (target_mode == WARP_VISION_MODE_AUTO) {
        return WARP_OK;
    }
    if (target_mode == WARP_VISION_MODE_ENCODER_REGION) {
        return WARP_ERR_UNSUPPORTED;
    }
    if (target_mode != WARP_VISION_MODE_VRAM && target_mode != WARP_VISION_MODE_DISABLED) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!config_.unified.present) {
        return (target_mode == WARP_VISION_MODE_DISABLED) ? WARP_OK : WARP_ERR_UNSUPPORTED;
    }
    if (target_mode == unified_mode_) {
        return WARP_OK;
    }

    if (copy_stream_ != nullptr) {
        (void)cudaStreamSynchronize(copy_stream_);
    }
    (void)cudaStreamSynchronize(runtime_->compute_stream());

    if (target_mode == WARP_VISION_MODE_DISABLED) {
        if (media_embed_arena_.valid() && media_embed_arena_.mapped_pages() > 0U) {
            if (const warp_status_t st =
                    media_embed_arena_.unmap_range(0U, media_embed_arena_.mapped_pages());
                st != WARP_OK) {
                return st;
            }
        }
        if (unified_arena_.valid() && unified_arena_.mapped_pages() > 0U) {
            if (const warp_status_t st =
                    unified_arena_.unmap_range(0U, unified_arena_.usable_pages());
                st != WARP_OK) {
                return st;
            }
        }
        unified_vision_weights_ = {};
        unified_audio_weights_ = {};
        unified_mode_ = WARP_VISION_MODE_DISABLED;
        return WARP_OK;
    }

    if (!is_parked) {
        if (const warp_status_t st = load_unified_into_vram(nullptr, nullptr); st != WARP_OK) {
            return st;
        }
    }
    unified_mode_ = WARP_VISION_MODE_VRAM;
    return WARP_OK;
}

warp_status_t Gemma4_12bWeights::on_weights_reactivated() noexcept {
    if (runtime_ == nullptr || !config_.unified.present) {
        return WARP_OK;
    }
    if (unified_mode_ == WARP_VISION_MODE_VRAM) {
        if (!unified_arena_.valid() ||
            unified_arena_.mapped_pages() < unified_arena_.usable_pages() ||
            unified_vision_weights_.patch_ln1_weight == nullptr) {
            return load_unified_into_vram(nullptr, nullptr);
        }
        return WARP_OK;
    }
    if (unified_arena_.valid() && unified_arena_.mapped_pages() > 0U) {
        (void)unified_arena_.unmap_range(0U, unified_arena_.usable_pages());
    }
    unified_vision_weights_ = {};
    unified_audio_weights_ = {};
    return WARP_OK;
}

void Gemma4_12bWeights::unmap_unified_for_rollback() noexcept {
    if (unified_arena_.valid() && unified_arena_.mapped_pages() > 0U) {
        (void)unified_arena_.unmap_range(0U, unified_arena_.usable_pages());
    }
}

uint64_t Gemma4_12bWeights::persistent_scratch_bytes() const noexcept {
    return static_cast<uint64_t>(swa_rope_lo_scratch_.size_bytes()) +
           static_cast<uint64_t>(swa_rope_hi_scratch_.size_bytes()) +
           static_cast<uint64_t>(global_rope_lo_scratch_.size_bytes()) +
           static_cast<uint64_t>(global_rope_hi_scratch_.size_bytes()) +
           static_cast<uint64_t>(d_bidir_spans_scratch_.size_bytes());
}

uint64_t Gemma4_12bWeights::vram_vision_bytes() const noexcept {
    const size_t pages = (unified_arena_.valid() ? unified_arena_.mapped_pages() : 0U) +
                         (media_embed_arena_.valid() ? media_embed_arena_.mapped_pages() : 0U);
    return static_cast<uint64_t>(pages) * kVmmPageBytes;
}

warp_status_t Gemma4_12bWeights::reconfigure(int new_max_context_tokens, size_t new_swa_max_pages,
                                             size_t new_global_max_pages, int new_max_chunk_tokens,
                                             warp_vision_mode_t new_vision_mode, bool is_parked) {
    if (runtime_ == nullptr) {
        return WARP_ERR_INTERNAL;
    }
    if (new_max_context_tokens <= 0 ||
        new_max_context_tokens > config_.dims.max_position_embeddings || new_max_chunk_tokens < 0) {
        return WARP_ERR_INVALID_ARG;
    }
    if (new_vision_mode == WARP_VISION_MODE_ENCODER_REGION) {
        return WARP_ERR_UNSUPPORTED;
    }
    if (new_vision_mode != WARP_VISION_MODE_AUTO && new_vision_mode != WARP_VISION_MODE_VRAM &&
        new_vision_mode != WARP_VISION_MODE_DISABLED) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!config_.unified.present && new_vision_mode == WARP_VISION_MODE_VRAM) {
        return WARP_ERR_UNSUPPORTED;
    }

    const warp_vision_mode_t old_vision_mode = unified_mode_;
    const bool vision_mode_changing =
        (new_vision_mode != WARP_VISION_MODE_AUTO && new_vision_mode != old_vision_mode);
    const bool releasing_vision_vram =
        vision_mode_changing && (old_vision_mode == WARP_VISION_MODE_VRAM);

    // Disable-first: unmap unified_arena_ before KV resize so freed pages can be reused.
    if (releasing_vision_vram) {
        if (const warp_status_t vst = set_unified_mode(new_vision_mode, is_parked);
            vst != WARP_OK) {
            return vst;
        }
    }

    const size_t old_swa_max = swa_kv_arena_.max_pages();
    const size_t old_global_max = global_kv_arena_.max_pages();
    auto rollback_kv_and_vision = [&]() noexcept {
        swa_kv_arena_.set_max_pages(old_swa_max);
        global_kv_arena_.set_max_pages(old_global_max);
        if (unified_mode_ != old_vision_mode) {
            (void)set_unified_mode(old_vision_mode, is_parked);
        }
    };

    if (const warp_status_t st = swa_kv_arena_.shrink_to_max_pages(new_swa_max_pages);
        st != WARP_OK) {
        rollback_kv_and_vision();
        return st;
    }
    if (const warp_status_t st = global_kv_arena_.shrink_to_max_pages(new_global_max_pages);
        st != WARP_OK) {
        rollback_kv_and_vision();
        return st;
    }

    // Enable after KV shrink so freed KV pages are available for unified_arena_.
    if (vision_mode_changing && !releasing_vision_vram) {
        if (const warp_status_t vst = set_unified_mode(new_vision_mode, is_parked);
            vst != WARP_OK) {
            rollback_kv_and_vision();
            return vst;
        }
    }

    const bool ctx_changed = (new_max_context_tokens != max_context_tokens_);
    const bool rope_hi_missing =
        (!swa_rope_hi_scratch_.valid() || swa_rope_tab_.hi == nullptr ||
         !global_rope_hi_scratch_.valid() || global_rope_tab_.hi == nullptr);

    if (ctx_changed || rope_hi_missing) {
        const int swa_rot_pairs = swa_rope_tab_.rotary_pairs;
        const int global_rot_pairs = global_rope_tab_.rotary_pairs;
        const size_t new_swa_hi_count =
            kernels::rope_hi_floats(swa_rot_pairs, new_max_context_tokens);
        const size_t new_global_hi_count =
            kernels::rope_hi_floats(global_rot_pairs, new_max_context_tokens);
        const size_t old_swa_hi_count = kernels::rope_hi_floats(swa_rot_pairs, max_context_tokens_);
        const size_t old_global_hi_count =
            kernels::rope_hi_floats(global_rot_pairs, max_context_tokens_);

        const bool hi_size_unchanged = !rope_hi_missing && (new_swa_hi_count == old_swa_hi_count) &&
                                       (new_global_hi_count == old_global_hi_count);

        if (!hi_size_unchanged) {
            // Only rope_hi depends on max_context_tokens; keep *_rope_lo_scratch_ untouched.
            const uint64_t need_hi_bytes =
                round_up_u64(new_swa_hi_count * sizeof(float), kScratchAlign) +
                round_up_u64(new_global_hi_count * sizeof(float), kScratchAlign);

            ScratchArena& scratch = runtime_->scratch_arena();
            const uint64_t current_hi_bytes =
                static_cast<uint64_t>(swa_rope_hi_scratch_.size_bytes()) +
                static_cast<uint64_t>(global_rope_hi_scratch_.size_bytes());
            if (need_hi_bytes > scratch.persistent_free_bytes() + current_hi_bytes) {
                rollback_kv_and_vision();
                return WARP_REFUSED_CAPACITY;
            }

            const cudaStream_t stream = runtime_->compute_stream();
            auto try_upload_both_hi = [&](int64_t ctx_tokens, ScopedPersistentScratch& out_swa_hi,
                                          ScopedPersistentScratch& out_global_hi) -> warp_status_t {
                if (const warp_status_t st = build_and_upload_rope_hi(
                        scratch, config_.head_dim, swa_rot_pairs, config_.rope.sliding_theta,
                        ctx_tokens, stream, out_swa_hi);
                    st != WARP_OK) {
                    return st;
                }
                if (const warp_status_t st = build_and_upload_rope_hi(
                        scratch, config_.global_head_dim, global_rot_pairs, config_.rope.full_theta,
                        ctx_tokens, stream, out_global_hi);
                    st != WARP_OK) {
                    out_swa_hi.reset();
                    return st;
                }
                return WARP_OK;
            };

            ScopedPersistentScratch new_swa_hi;
            ScopedPersistentScratch new_global_hi;
            warp_status_t up_st = WARP_REFUSED_CAPACITY;
            bool released_old = false;

            if (need_hi_bytes <= scratch.persistent_free_bytes()) {
                up_st = try_upload_both_hi(new_max_context_tokens, new_swa_hi, new_global_hi);
            }
            if (up_st == WARP_REFUSED_CAPACITY) {
                if (cudaStreamSynchronize(stream) != cudaSuccess) {
                    rollback_kv_and_vision();
                    return WARP_ERR_CUDA;
                }
                swa_rope_hi_scratch_.reset();
                global_rope_hi_scratch_.reset();
                swa_rope_tab_.hi = nullptr;
                global_rope_tab_.hi = nullptr;
                released_old = true;
                up_st = try_upload_both_hi(new_max_context_tokens, new_swa_hi, new_global_hi);
            }

            if (up_st != WARP_OK) {
                new_swa_hi.reset();
                new_global_hi.reset();
                if (released_old) {
                    ScopedPersistentScratch old_swa_hi;
                    ScopedPersistentScratch old_global_hi;
                    if (try_upload_both_hi(max_context_tokens_, old_swa_hi, old_global_hi) ==
                        WARP_OK) {
                        swa_rope_hi_scratch_ = std::move(old_swa_hi);
                        global_rope_hi_scratch_ = std::move(old_global_hi);
                        swa_rope_tab_.hi =
                            reinterpret_cast<const float*>(swa_rope_hi_scratch_.va());
                        global_rope_tab_.hi =
                            reinterpret_cast<const float*>(global_rope_hi_scratch_.va());
                    } else {
                        swa_rope_hi_scratch_.reset();
                        global_rope_hi_scratch_.reset();
                        swa_rope_tab_.hi = nullptr;
                        global_rope_tab_.hi = nullptr;
                    }
                }
                rollback_kv_and_vision();
                return up_st;
            }

            swa_rope_hi_scratch_ = std::move(new_swa_hi);
            global_rope_hi_scratch_ = std::move(new_global_hi);
            swa_rope_tab_.hi = reinterpret_cast<const float*>(swa_rope_hi_scratch_.va());
            global_rope_tab_.hi = reinterpret_cast<const float*>(global_rope_hi_scratch_.va());
        }

        swa_rope_tab_.max_positions = new_max_context_tokens;
        global_rope_tab_.max_positions = new_max_context_tokens;
        max_context_tokens_ = new_max_context_tokens;
        model_info_.max_context_tokens = new_max_context_tokens;
    }

    bool chunk_changed = false;
    if (new_max_chunk_tokens > 0 && new_max_chunk_tokens != swa_attn_cfg_.max_chunk_tokens) {
        attn::KvBlockGeometry swa_geom{};
        attn::KvBlockGeometry global_geom{};
        if (attn::compute_kv_block_geometry(swa_attn_cfg_, swa_geom) == WARP_OK &&
            attn::compute_kv_block_geometry(global_attn_cfg_, global_geom) == WARP_OK) {
            swa_attn_cfg_.max_chunk_tokens = new_max_chunk_tokens;
            global_attn_cfg_.max_chunk_tokens = new_max_chunk_tokens;
            const int align_tok = std::lcm(swa_geom.block_tokens, global_geom.block_tokens);
            const int min_ring =
                (config_.sliding_window - 1) + new_max_chunk_tokens + (swa_geom.block_tokens - 1);
            swa_attn_cfg_.ring_capacity_tokens =
                ((min_ring + align_tok - 1) / align_tok) * align_tok;
            chunk_changed = true;
        }
    }

    if (ctx_changed || rope_hi_missing || chunk_changed) {
        model_info_.swa_active_kv_bytes_per_seq = attn::estimate_model_kv_bytes(
            config_.num_swa_layers, swa_attn_cfg_, 0, global_attn_cfg_, max_context_tokens_, 1);
        if (drafter_ != nullptr) {
            if (const warp_status_t st = drafter_->update_target_context(
                    target_frozen_kv_views(), swa_attn_cfg_, global_attn_cfg_, max_context_tokens_);
                st != WARP_OK) {
                rollback_kv_and_vision();
                return st;
            }
        }
    }

    return WARP_OK;
}

} // namespace warp::models::gemma4_12b
