#include "gemma4_vit/gemma4_vit.hpp"

#include "warp/attn/attn_nonpaged.hpp"
#include "warp/attn/attn_types.hpp"
#include "warp/checked_math.hpp"
#include "warp/pdl_state.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace warp::encoders::gemma4_vit {
namespace {

// Row chunking cap for token-independent projections (patch_embed, QKV staging, MLP):
// 2560 >= 2520 (single full 280-soft-token image runs in 1 chunk) and 2560 % 128 == 0
// (guarantees 256 B alignment for any BF16 matrix row stride at chunk boundaries).
inline constexpr int kMaxProjChunkRows = 2560;

[[nodiscard]] warp_status_t cuda_to_warp(cudaError_t err) noexcept {
    if (err == cudaSuccess) {
        return WARP_OK;
    }
    if (err == cudaErrorMemoryAllocation) {
        return WARP_ERR_OUT_OF_MEMORY;
    }
    return (err == cudaErrorInvalidValue) ? WARP_ERR_INVALID_ARG : WARP_ERR_CUDA;
}

[[nodiscard]] constexpr CublasLtAlgoKey make_bf16_key(uint64_t n, uint64_t k,
                                                      uint32_t sm_count_target) noexcept {
    return CublasLtAlgoKey{
        .precision = CublasLtPrecision::BF16,
        .n = n,
        .k = k,
        .regime = CublasLtRegime::Prefill,
        .output_dtype = CublasLtOutputDtype::BF16,
        .output_layout = CublasLtOutputLayout::RowMajor,
        .pointer_mode = CublasLtPointerMode::Host,
        .sm_count_target = sm_count_target,
    };
}

[[nodiscard]] warp_status_t run_bf16_gemm(CublasLtExecutor& cublas,
                                          CublasLtPipelineState& cublas_state, uint64_t m,
                                          uint64_t n, uint64_t k, const __nv_bfloat16* weight,
                                          const __nv_bfloat16* activation, __nv_bfloat16* output,
                                          cudaStream_t stream) noexcept {
    const CublasLtAlgoKey key = make_bf16_key(n, k, cublas_state.sm_count_target());
    const CublasLtOperands ops{
        .m = m,
        .weight = reinterpret_cast<const std::byte*>(weight),
        .activation = reinterpret_cast<const std::byte*>(activation),
        .output = reinterpret_cast<std::byte*>(output),
        .residual = nullptr,
        .weight_scales = nullptr,
        .activation_scales = nullptr,
        .alpha = 1.0F,
        .beta = 0.0F,
        .alpha_dev = nullptr,
        .beta_dev = nullptr,
    };
    return cublas.execute(cublas_state, key, ops, stream);
}

[[nodiscard]] size_t align256(size_t bytes) noexcept {
    size_t out = 0U;
    (void)checked_align_up_pow2(bytes, kVisionAlignBytes, out);
    return out;
}

template <typename T> [[nodiscard]] T* va_as(VmmDevicePtr va) noexcept {
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    return reinterpret_cast<T*>(static_cast<uintptr_t>(va));
}

struct ActivationLayout {
    // Persistent across the full encode:
    size_t off_h = 0U;
    size_t off_h_norm = 0U;
    size_t off_pos_xy = 0U;
    size_t off_q_tiles = 0U;
    size_t off_img_descs = 0U;
    size_t off_soft_descs = 0U;
    size_t off_rope_cs = 0U;
    size_t off_stage = 0U;

    // Stage 0 (Patch embedder, relative to off_stage):
    size_t s0_rgb8 = 0U;
    size_t s0_patches_bf16 = 0U;

    // Stage 1 (Attention, relative to off_stage):
    size_t s1_q_pad = 0U;
    size_t s1_k_pad = 0U;
    size_t s1_v_pad = 0U;
    size_t s1_io = 0U;

    // Stage 2 (MLP, relative to off_stage):
    size_t s2_gate_up = 0U;
    size_t s2_ffn_act = 0U;

    // Stage 3 (Post-encoder tail, relative to off_stage):
    size_t s3_pool_normed = 0U;
    size_t s3_pooler_f32 = 0U;
    size_t s3_vision_bf16 = 0U;

    size_t total_bytes = 0U;
    int chunk_rows = 0;
};

[[nodiscard]] ActivationLayout plan_activations(int total_patches, int total_soft_tokens,
                                                int num_images, int num_q_tiles, int max_coord,
                                                size_t total_rgb8_bytes, int embed_dim, int n_heads,
                                                int head_dim, int padded_head_dim, int ffn_dim,
                                                int patch_size) noexcept {
    ActivationLayout l{};
    const size_t n = static_cast<size_t>(total_patches);
    const size_t s = static_cast<size_t>(total_soft_tokens);
    const size_t e = static_cast<size_t>(embed_dim);
    const size_t h_dp = static_cast<size_t>(n_heads) * static_cast<size_t>(padded_head_dim);
    const size_t ffn = static_cast<size_t>(ffn_dim);
    const size_t patch_elems =
        static_cast<size_t>(patch_size) * static_cast<size_t>(patch_size) * 3U;
    const size_t bf16 = sizeof(__nv_bfloat16);
    const int chunk = std::min(total_patches, kMaxProjChunkRows);
    const auto chunk_u = static_cast<size_t>(chunk);
    l.chunk_rows = chunk;

    size_t cursor = 0U;
    auto push_p = [&](size_t bytes) noexcept -> size_t {
        const size_t off = cursor;
        cursor += align256(std::max<size_t>(kVisionAlignBytes, bytes));
        return off;
    };

    l.off_h = push_p(n * e * bf16);
    l.off_h_norm = push_p(n * e * bf16);
    l.off_pos_xy = push_p(n * 2U * sizeof(int32_t));
    l.off_q_tiles = push_p(static_cast<size_t>(num_q_tiles) * sizeof(attn::AttnNonPagedQTileDesc));
    l.off_img_descs =
        push_p(static_cast<size_t>(num_images) * sizeof(detail::VisionImagePatchDesc));
    l.off_soft_descs = push_p(s * sizeof(detail::VisionSoftTokenDesc));
    l.off_rope_cs =
        push_p(static_cast<size_t>(max_coord) * static_cast<size_t>(head_dim / 4) * sizeof(float2));
    l.off_stage = cursor;

    // Stage 0: RGB8 staging + patch BF16 chunk
    size_t s0_cur = 0U;
    l.s0_rgb8 = s0_cur;
    s0_cur += align256(total_rgb8_bytes);
    l.s0_patches_bf16 = s0_cur;
    s0_cur += align256(chunk_u * patch_elems * bf16);

    // Stage 1: Q/K/V padded + IO (holds chunked 3*E QKV raw OR [N, E] unpadded attn output)
    size_t s1_cur = 0U;
    const size_t qkv_pad_bytes = align256(n * h_dp * bf16);
    l.s1_q_pad = s1_cur;
    s1_cur += qkv_pad_bytes;
    l.s1_k_pad = s1_cur;
    s1_cur += qkv_pad_bytes;
    l.s1_v_pad = s1_cur;
    s1_cur += qkv_pad_bytes;
    l.s1_io = s1_cur;
    const size_t qkv_raw_chunk_bytes = align256(chunk_u * 3U * e * bf16);
    const size_t attn_out_bytes = align256(n * e * bf16);
    s1_cur += std::max(qkv_raw_chunk_bytes, attn_out_bytes);

    // Stage 2: chunked fused MLP gate_up (2 * FFN) + ffn_act (FFN)
    size_t s2_cur = 0U;
    l.s2_gate_up = s2_cur;
    s2_cur += align256(chunk_u * 2U * ffn * bf16);
    l.s2_ffn_act = s2_cur;
    s2_cur += align256(chunk_u * ffn * bf16);

    // Stage 3: post-encoder tail (always reserve split trace buffers too; < 6 MiB even at K=4)
    size_t s3_cur = 0U;
    l.s3_pool_normed = s3_cur;
    s3_cur += align256(s * e * bf16);
    l.s3_pooler_f32 = s3_cur;
    s3_cur += align256(s * e * sizeof(float));
    l.s3_vision_bf16 = s3_cur;
    s3_cur += align256(s * e * bf16);

    const size_t stage_peak = std::max({s0_cur, s1_cur, s2_cur, s3_cur});
    l.total_bytes = l.off_stage + align256(stage_peak);
    return l;
}

} // namespace

template <int kEmbed, int kHeads, int kHeadDim, int kPaddedHeadDim, bool kStandardize>
warp_status_t Gemma4ViT<kEmbed, kHeads, kHeadDim, kPaddedHeadDim, kStandardize>::prepare(
    const Gemma4ViTConfig& cfg, CublasLtExecutor& cublas, CublasLtPipelineState& cublas_state,
    cudaStream_t stream) {
    if (cfg.num_layers <= 0 || cfg.ffn_dim <= 0 || cfg.out_dim <= 0 || cfg.patch_size <= 0 ||
        cfg.pooling_kernel_size <= 0 || cfg.max_soft_tokens <= 0) {
        return WARP_ERR_INVALID_ARG;
    }

    const attn::AttnNonPagedConfig attn_cfg{
        .n_head = kHeads,
        .n_kv = kHeads,
        .head_dim = kPaddedHeadDim,
        .attn_scale = 1.0F,
        .mask = attn::AttnNonPagedMask::BidirectionalVarlen,
    };
    if (const warp_status_t st = attn::attn_nonpaged_prepare(attn_cfg); st != WARP_OK) {
        return st;
    }

    const uint64_t e = static_cast<uint64_t>(kEmbed);
    const uint64_t ffn = static_cast<uint64_t>(cfg.ffn_dim);
    const uint64_t out_d = static_cast<uint64_t>(cfg.out_dim);
    const uint64_t patch_k =
        3ULL * static_cast<uint64_t>(cfg.patch_size) * static_cast<uint64_t>(cfg.patch_size);

    const uint32_t sm_target = cublas_state.sm_count_target();
    const std::array<CublasLtPrepareSpec, 6U> specs{{
        {.key = make_bf16_key(e, patch_k, sm_target)},    // input_proj
        {.key = make_bf16_key(3ULL * e, e, sm_target)},   // qkv_proj
        {.key = make_bf16_key(e, e, sm_target)},          // o_proj
        {.key = make_bf16_key(2ULL * ffn, e, sm_target)}, // gate_up_proj
        {.key = make_bf16_key(e, ffn, sm_target)},        // down_proj
        {.key = make_bf16_key(out_d, e, sm_target)},      // embed_vision_proj
    }};

    return cublas.prepare(cublas_state, specs, stream);
}

template <int kEmbed, int kHeads, int kHeadDim, int kPaddedHeadDim, bool kStandardize>
warp_status_t Gemma4ViT<kEmbed, kHeads, kHeadDim, kPaddedHeadDim, kStandardize>::validate_images(
    const Gemma4ViTConfig& cfg, std::span<const VisionImageInput> images, int& out_total_patches,
    int& out_total_soft_tokens) noexcept {
    out_total_patches = 0;
    out_total_soft_tokens = 0;
    if (images.empty() || cfg.num_layers <= 0 || cfg.ffn_dim <= 0 || cfg.out_dim <= 0 ||
        cfg.patch_size <= 0 || cfg.pooling_kernel_size <= 0 || cfg.max_soft_tokens <= 0) {
        return WARP_ERR_INVALID_ARG;
    }

    const int side_mult = cfg.patch_size * cfg.pooling_kernel_size;
    int64_t total_patches = 0LL;
    int64_t total_soft = 0LL;

    for (const VisionImageInput& img : images) {
        if (img.width <= 0 || img.height <= 0 || img.host_rgb8 == nullptr ||
            (img.width % side_mult) != 0 || (img.height % side_mult) != 0) {
            return WARP_ERR_INVALID_ARG;
        }
        size_t px_count = 0U;
        size_t exp_bytes = 0U;
        if (!checked_mul(static_cast<size_t>(img.width), static_cast<size_t>(img.height),
                         px_count) ||
            !checked_mul(px_count, size_t{3U}, exp_bytes) || img.rgb8_bytes != exp_bytes) {
            return WARP_ERR_INVALID_ARG;
        }
        const int64_t pw = img.width / cfg.patch_size;
        const int64_t ph = img.height / cfg.patch_size;
        const int64_t sw = img.width / side_mult;
        const int64_t sh = img.height / side_mult;
        const int64_t soft = sw * sh;
        if (soft <= 0LL || soft > static_cast<int64_t>(cfg.max_soft_tokens)) {
            return WARP_ERR_INVALID_ARG;
        }
        total_patches += pw * ph;
        total_soft += soft;
        if (total_patches > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
            total_soft > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
            return WARP_ERR_INVALID_ARG;
        }
    }

    out_total_patches = static_cast<int>(total_patches);
    out_total_soft_tokens = static_cast<int>(total_soft);
    return WARP_OK;
}

template <int kEmbed, int kHeads, int kHeadDim, int kPaddedHeadDim, bool kStandardize>
warp_status_t Gemma4ViT<kEmbed, kHeads, kHeadDim, kPaddedHeadDim, kStandardize>::encode(
    const Gemma4ViTConfig& cfg, const VisionWeightSource& weights,
    std::span<const VisionImageInput> images, __nv_bfloat16* d_out_embeds, ScratchArena& scratch,
    CublasLtExecutor& cublas, CublasLtPipelineState& cublas_state, cudaStream_t compute_stream,
    cudaStream_t copy_stream, cudaEvent_t rgb8_dma_done_event, const Gemma4ViTTraceHooks* trace,
    Gemma4ViTRunStats* out_stats, ScratchArena* local_act_scratch) {
    if (d_out_embeds == nullptr ||
        !is_cublaslt_aligned(reinterpret_cast<const std::byte*>(d_out_embeds)) ||
        weights.layers.size() != static_cast<size_t>(cfg.num_layers)) {
        return WARP_ERR_INVALID_ARG;
    }

    int total_patches = 0;
    int total_soft_tokens = 0;
    if (const warp_status_t st = validate_images(cfg, images, total_patches, total_soft_tokens);
        st != WARP_OK) {
        return st;
    }

    // Build host-side metadata (positions, image patch descriptors, soft-token descriptors,
    // varlen cu_seqlens -> Q-tile descriptors, axial 2D-RoPE inverse frequencies).
    std::vector<detail::VisionImagePatchDesc> h_img_descs;
    h_img_descs.reserve(images.size());
    std::vector<int32_t> h_cu_seqlens;
    h_cu_seqlens.reserve(images.size() + 1U);
    h_cu_seqlens.push_back(0);
    std::vector<int32_t> h_pos_xy;
    h_pos_xy.reserve(static_cast<size_t>(total_patches) * 2U);
    std::vector<detail::VisionSoftTokenDesc> h_soft_descs;
    h_soft_descs.reserve(static_cast<size_t>(total_soft_tokens));

    int max_x = 0;
    int max_y = 0;
    size_t total_rgb8_bytes = 0U;
    int patch_cursor = 0;

    for (const VisionImageInput& img : images) {
        const int pw = img.width / cfg.patch_size;
        const int ph = img.height / cfg.patch_size;
        const int sw = pw / cfg.pooling_kernel_size;
        const int sh = ph / cfg.pooling_kernel_size;
        max_x = std::max(max_x, pw);
        max_y = std::max(max_y, ph);

        h_img_descs.push_back(detail::VisionImagePatchDesc{
            .rgb8_byte_offset = static_cast<uint64_t>(total_rgb8_bytes),
            .width = img.width,
            .height = img.height,
            .patch_offset = patch_cursor,
            .patch_w = pw,
            .patch_h = ph,
            .pad0 = 0,
        });
        total_rgb8_bytes += img.rgb8_bytes;

        for (int y = 0; y < ph; ++y) {
            for (int x = 0; x < pw; ++x) {
                h_pos_xy.push_back(x);
                h_pos_xy.push_back(y);
            }
        }
        for (int oy = 0; oy < sh; ++oy) {
            for (int ox = 0; ox < sw; ++ox) {
                h_soft_descs.push_back(detail::VisionSoftTokenDesc{
                    .patch_base = patch_cursor,
                    .patch_w = pw,
                    .ox = ox,
                    .oy = oy,
                });
            }
        }
        patch_cursor += pw * ph;
        h_cu_seqlens.push_back(patch_cursor);
    }

    std::vector<attn::AttnNonPagedQTileDesc> h_q_tiles;
    if (const warp_status_t st = attn::build_nonpaged_varlen_q_tiles(
            h_cu_seqlens, h_cu_seqlens, total_patches, total_patches, h_q_tiles);
        st != WARP_OK) {
        return st;
    }

    constexpr int kSpatialDim = kHeadDim / 2;
    constexpr int kHalfSpatial = kHeadDim / 4;
    const int max_coord = std::max(max_x, max_y);
    std::vector<float2> h_rope_cs(static_cast<size_t>(max_coord) * kHalfSpatial);
    for (int i = 0; i < kHalfSpatial; ++i) {
        const double exponent = static_cast<double>(2 * i) / static_cast<double>(kSpatialDim);
        const double inv_f = 1.0 / std::pow(static_cast<double>(cfg.rope_theta), exponent);
        for (int p = 0; p < max_coord; ++p) {
            const double angle = static_cast<double>(p) * inv_f;
            h_rope_cs[(static_cast<size_t>(p) * kHalfSpatial) + static_cast<size_t>(i)] =
                make_float2(static_cast<float>(std::cos(angle)),
                            static_cast<float>(std::sin(angle)));
        }
    }

    const ActivationLayout act =
        plan_activations(total_patches, total_soft_tokens, static_cast<int>(images.size()),
                         static_cast<int>(h_q_tiles.size()), max_coord, total_rgb8_bytes, kEmbed,
                         kHeads, kHeadDim, kPaddedHeadDim, cfg.ffn_dim, cfg.patch_size);

    VisionStreamSession session;
    const VisionStreamSessionConfig s_cfg{
        .embed_dim = kEmbed,
        .head_dim = kHeadDim,
        .ffn_dim = cfg.ffn_dim,
        .out_dim = cfg.out_dim,
        .patch_size = cfg.patch_size,
        .standardize = kStandardize,
        .max_x = max_x,
        .max_y = max_y,
        .activation_bytes = act.total_bytes,
    };
    if (const warp_status_t st = session.init(weights, s_cfg, scratch, local_act_scratch);
        st != WARP_OK) {
        return st;
    }

    // Hold StreamQuiescer::ExecutionGuard across all GPU H2D copies and kernel launches AFTER
    // ScopedEncoderBorrow succeeds, then sync streams and drop ExecutionGuard BEFORE
    // session.finish() unmaps borrowed pages via quiesce_and_run().
    StreamQuiescer* const quiescer =
        (local_act_scratch != nullptr) ? local_act_scratch->quiescer() : scratch.quiescer();
    StreamQuiescer::ExecutionGuard exec_guard = (quiescer != nullptr)
                                                    ? quiescer->acquire_execution_guard()
                                                    : StreamQuiescer::ExecutionGuard{};

    struct EncoderStreamSyncGuard {
        cudaStream_t compute = nullptr;
        cudaStream_t copy = nullptr;
        bool sync_copy = false;
        bool armed = true;
        ~EncoderStreamSyncGuard() noexcept {
            if (armed) {
                if (sync_copy && copy != nullptr) {
                    (void)cudaStreamSynchronize(copy);
                }
                if (compute != nullptr) {
                    (void)cudaStreamSynchronize(compute);
                }
            }
        }
    } stream_sync_guard{compute_stream, copy_stream, !session.is_vram_resident(), true};

    warp_status_t status = WARP_OK;
    const auto finish_session = [&](bool ok) noexcept {
        if (!session.is_vram_resident()) {
            (void)cudaStreamSynchronize(copy_stream);
        }
        (void)cudaStreamSynchronize(compute_stream);
        stream_sync_guard.armed = false;
        exec_guard = StreamQuiescer::ExecutionGuard{};
        session.finish(ok, compute_stream, copy_stream);
    };
    const auto fail = [&](warp_status_t st) noexcept -> warp_status_t {
        finish_session(false);
        return st;
    };

    const VmmDevicePtr act_base = session.activation_base_va();
    auto* const d_h = va_as<__nv_bfloat16>(act_base + act.off_h);
    auto* const d_h_norm = va_as<__nv_bfloat16>(act_base + act.off_h_norm);
    int32_t* const d_pos_xy = va_as<int32_t>(act_base + act.off_pos_xy);
    auto* const d_q_tiles = va_as<attn::AttnNonPagedQTileDesc>(act_base + act.off_q_tiles);
    auto* const d_img_descs = va_as<detail::VisionImagePatchDesc>(act_base + act.off_img_descs);
    auto* const d_soft_descs = va_as<detail::VisionSoftTokenDesc>(act_base + act.off_soft_descs);
    auto* const d_rope_cs = va_as<float2>(act_base + act.off_rope_cs);
    const VmmDevicePtr stage_va = act_base + act.off_stage;

    auto* const d_rgb8 = va_as<uint8_t>(stage_va + act.s0_rgb8);
    auto* const d_patches_bf16 = va_as<__nv_bfloat16>(stage_va + act.s0_patches_bf16);

    // Upload metadata + RGB8 inputs asynchronously on compute_stream.
    auto upload_meta = [&](void* dst, const void* src, size_t bytes) noexcept -> warp_status_t {
        return cuda_to_warp(
            cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, compute_stream));
    };
    if ((status = upload_meta(d_pos_xy, h_pos_xy.data(), h_pos_xy.size() * sizeof(int32_t))) !=
            WARP_OK ||
        (status = upload_meta(d_q_tiles, h_q_tiles.data(),
                              h_q_tiles.size() * sizeof(attn::AttnNonPagedQTileDesc))) != WARP_OK ||
        (status = upload_meta(d_img_descs, h_img_descs.data(),
                              h_img_descs.size() * sizeof(detail::VisionImagePatchDesc))) !=
            WARP_OK ||
        (status = upload_meta(d_soft_descs, h_soft_descs.data(),
                              h_soft_descs.size() * sizeof(detail::VisionSoftTokenDesc))) !=
            WARP_OK ||
        (status = upload_meta(d_rope_cs, h_rope_cs.data(), h_rope_cs.size() * sizeof(float2))) !=
            WARP_OK) {
        return fail(status);
    }

    size_t rgb_off = 0U;
    for (const VisionImageInput& img : images) {
        if (const cudaError_t err = cudaMemcpyAsync(d_rgb8 + rgb_off, img.host_rgb8, img.rgb8_bytes,
                                                    cudaMemcpyHostToDevice, compute_stream);
            err != cudaSuccess) {
            return fail(cuda_to_warp(err));
        }
        rgb_off += img.rgb8_bytes;
    }
    if (rgb8_dma_done_event != nullptr) {
        if (const cudaError_t err = cudaEventRecord(rgb8_dma_done_event, compute_stream);
            err != cudaSuccess) {
            return fail(cuda_to_warp(err));
        }
    }

    // Begin non-layer H2D + Layer 0/1 prefetch on copy_stream (no-op in VRAM mode).
    if ((status = session.start_non_layer_and_prefetch(compute_stream, copy_stream)) != WARP_OK) {
        return fail(status);
    }

    const PdlScope pdl_scope;

    // 1. Patch embedder: RGB8 -> [-1, 1] BF16 patches -> input_proj -> + factorized 2D pos_emb.
    const VisionNonLayerDeviceView& nlv = session.non_layer_view();
    const bool fuse_l0_norm = session.is_vram_resident();
    const __nv_bfloat16* const l0_norm_w =
        fuse_l0_norm ? session.vram_layer_view(0)->input_layernorm : nullptr;
    const uint64_t patch_k =
        3ULL * static_cast<uint64_t>(cfg.patch_size) * static_cast<uint64_t>(cfg.patch_size);

    for (int r0 = 0; r0 < total_patches; r0 += act.chunk_rows) {
        const int m = std::min(act.chunk_rows, total_patches - r0);
        if ((status = detail::launch_vit_patch_embed_prep_bf16(
                 d_rgb8, d_img_descs, static_cast<int>(images.size()), cfg.patch_size, r0, m,
                 d_patches_bf16, compute_stream)) != WARP_OK) {
            return fail(status);
        }
        __nv_bfloat16* const d_proj_chunk = d_h_norm + (static_cast<size_t>(r0) * kEmbed);
        if ((status = run_bf16_gemm(cublas, cublas_state, static_cast<uint64_t>(m),
                                    static_cast<uint64_t>(kEmbed), patch_k, nlv.input_proj,
                                    d_patches_bf16, d_proj_chunk, compute_stream)) != WARP_OK) {
            return fail(status);
        }
        __nv_bfloat16* const d_h_chunk = d_h + (static_cast<size_t>(r0) * kEmbed);
        if ((status = detail::launch_vit_add_pos2d_bf16(
                 d_proj_chunk, nlv.pos_emb_x, nlv.pos_emb_y,
                 d_pos_xy + (static_cast<size_t>(r0) * 2U), l0_norm_w, d_h_chunk, d_proj_chunk, m,
                 kEmbed, cfg.rms_norm_eps, fuse_l0_norm, compute_stream)) != WARP_OK) {
            return fail(status);
        }
    }

    if (trace != nullptr && trace->on_patch_embed) {
        trace->on_patch_embed(d_h, total_patches, kEmbed, false, compute_stream);
    }

    // 2. Encoder layers (ZERO cudaStreamSynchronize inside this loop!).
    auto* const d_q_pad = va_as<__nv_bfloat16>(stage_va + act.s1_q_pad);
    auto* const d_k_pad = va_as<__nv_bfloat16>(stage_va + act.s1_k_pad);
    auto* const d_v_pad = va_as<__nv_bfloat16>(stage_va + act.s1_v_pad);
    auto* const d_s1_io = va_as<__nv_bfloat16>(stage_va + act.s1_io);

    auto* const d_gate_up = va_as<__nv_bfloat16>(stage_va + act.s2_gate_up);
    auto* const d_ffn_act = va_as<__nv_bfloat16>(stage_va + act.s2_ffn_act);

    const attn::AttnNonPagedConfig attn_cfg{
        .n_head = kHeads,
        .n_kv = kHeads,
        .head_dim = kPaddedHeadDim,
        .attn_scale = 1.0F,
        .mask = attn::AttnNonPagedMask::BidirectionalVarlen,
    };
    constexpr size_t kHeadStridePad = static_cast<size_t>(kHeads) * kPaddedHeadDim;

    for (int l = 0; l < cfg.num_layers; ++l) {
        VisionLayerDeviceView lw{};
        if ((status = session.acquire_layer(l, lw, compute_stream)) != WARP_OK) {
            return fail(status);
        }

        // In VRAM mode, input_layernorm is already fused into patch_embed (l=0) or layer l-1.
        if (!session.is_vram_resident()) {
            if ((status = detail::launch_vit_rmsnorm_bf16(d_h, lw.input_layernorm, d_h_norm,
                                                          total_patches, kEmbed, cfg.rms_norm_eps,
                                                          compute_stream)) != WARP_OK) {
                return fail(status);
            }
        }

        // Fused QKV projection + exact-D QK/V RMSNorm + 2D-RoPE + zero-padding to DP (chunked).
        for (int r0 = 0; r0 < total_patches; r0 += act.chunk_rows) {
            const int m = std::min(act.chunk_rows, total_patches - r0);
            const __nv_bfloat16* const h_norm_chunk = d_h_norm + (static_cast<size_t>(r0) * kEmbed);

            if ((status = run_bf16_gemm(cublas, cublas_state, static_cast<uint64_t>(m),
                                        3ULL * static_cast<uint64_t>(kEmbed),
                                        static_cast<uint64_t>(kEmbed), lw.qkv_proj, h_norm_chunk,
                                        d_s1_io, compute_stream)) != WARP_OK) {
                return fail(status);
            }
            if ((status = detail::launch_vit_qkv_norm_rope2d_pad_bf16(
                     d_s1_io, lw.q_norm, lw.k_norm, d_pos_xy + (static_cast<size_t>(r0) * 2U),
                     d_rope_cs, d_q_pad + (static_cast<size_t>(r0) * kHeadStridePad),
                     d_k_pad + (static_cast<size_t>(r0) * kHeadStridePad),
                     d_v_pad + (static_cast<size_t>(r0) * kHeadStridePad), m, kHeads, kHeadDim,
                     kPaddedHeadDim, cfg.rms_norm_eps, compute_stream)) != WARP_OK) {
                return fail(status);
            }
        }

        // Non-paged bidirectional varlen FA2 with fused UnpadStoreEpilogue (DP -> D).
        const attn::AttnNonPagedParams attn_params{
            .q = d_q_pad,
            .k = d_k_pad,
            .v = d_v_pad,
            .out = d_s1_io,
            .total_q = total_patches,
            .total_k = total_patches,
            .d_tiles = d_q_tiles,
            .num_q_tiles = static_cast<int>(h_q_tiles.size()),
            .cfg = attn_cfg,
            .unpadded_head_dim = kHeadDim,
            .tile_offset = 0,
        };
        if ((status = attn::attn_nonpaged_bf16(attn_params, compute_stream)) != WARP_OK) {
            return fail(status);
        }

        // o_proj -> d_q_pad (dead after FA2) -> fused post_attn_norm + residual + pre_ffw_norm.
        if ((status = run_bf16_gemm(cublas, cublas_state, static_cast<uint64_t>(total_patches),
                                    static_cast<uint64_t>(kEmbed), static_cast<uint64_t>(kEmbed),
                                    lw.o_proj, d_s1_io, d_q_pad, compute_stream)) != WARP_OK) {
            return fail(status);
        }

        if ((status = detail::launch_vit_post_norm_res_bf16(
                 d_h, d_q_pad, lw.post_attention_layernorm, lw.pre_feedforward_layernorm, d_h_norm,
                 total_patches, kEmbed, cfg.rms_norm_eps, true, compute_stream)) != WARP_OK) {
            return fail(status);
        }

        // Fused gate_up + GeGLU MLP (chunked to keep EncoderRegion <= 180 pages even for K=4).
        const bool fuse_next_layer_norm = session.is_vram_resident() && ((l + 1) < cfg.num_layers);
        const __nv_bfloat16* const next_in_w =
            fuse_next_layer_norm ? session.vram_layer_view(l + 1)->input_layernorm : nullptr;

        for (int r0 = 0; r0 < total_patches; r0 += act.chunk_rows) {
            const int m = std::min(act.chunk_rows, total_patches - r0);
            const __nv_bfloat16* const h_norm_chunk = d_h_norm + (static_cast<size_t>(r0) * kEmbed);

            if ((status = run_bf16_gemm(cublas, cublas_state, static_cast<uint64_t>(m),
                                        2ULL * static_cast<uint64_t>(cfg.ffn_dim),
                                        static_cast<uint64_t>(kEmbed), lw.gate_up_proj,
                                        h_norm_chunk, d_gate_up, compute_stream)) != WARP_OK) {
                return fail(status);
            }
            if ((status = detail::launch_vit_geglu_bf16(d_gate_up, d_ffn_act, m, cfg.ffn_dim,
                                                        compute_stream)) != WARP_OK) {
                return fail(status);
            }

            // down_proj writes into d_gate_up (dead after GeGLU).
            if ((status = run_bf16_gemm(cublas, cublas_state, static_cast<uint64_t>(m),
                                        static_cast<uint64_t>(kEmbed),
                                        static_cast<uint64_t>(cfg.ffn_dim), lw.down_proj, d_ffn_act,
                                        d_gate_up, compute_stream)) != WARP_OK) {
                return fail(status);
            }

            __nv_bfloat16* const d_h_chunk = d_h + (static_cast<size_t>(r0) * kEmbed);
            __nv_bfloat16* const d_next_norm_chunk = d_h_norm + (static_cast<size_t>(r0) * kEmbed);
            if ((status = detail::launch_vit_post_norm_res_bf16(
                     d_h_chunk, d_gate_up, lw.post_feedforward_layernorm, next_in_w,
                     d_next_norm_chunk, m, kEmbed, cfg.rms_norm_eps, fuse_next_layer_norm,
                     compute_stream)) != WARP_OK) {
                return fail(status);
            }
        }

        if ((status = session.release_layer(l, compute_stream, copy_stream)) != WARP_OK) {
            return fail(status);
        }

        if (trace != nullptr && trace->on_layer_out) {
            trace->on_layer_out(l, d_h, total_patches, kEmbed, false, compute_stream);
        }
    }

    // 3. Post-encoder tail (UNCONDITIONALLY FP32 pool, * sqrt(E), standardize) + embed_vision.
    auto* const d_pool_normed = va_as<__nv_bfloat16>(stage_va + act.s3_pool_normed);
    const bool need_split_tail =
        (trace != nullptr && (trace->on_pooler_out || trace->on_vision_out));

    if (!need_split_tail) {
        if ((status = detail::launch_vit_pool_scale_std_rmsnorm_bf16(
                 d_h, d_soft_descs, nlv.std_bias, nlv.std_scale, d_pool_normed, total_soft_tokens,
                 kEmbed, cfg.pooling_kernel_size, cfg.rms_norm_eps, kStandardize,
                 compute_stream)) != WARP_OK) {
            return fail(status);
        }
    } else {
        auto* const d_pooler_f32 = va_as<float>(stage_va + act.s3_pooler_f32);
        auto* const d_vision_bf16 = va_as<__nv_bfloat16>(stage_va + act.s3_vision_bf16);
        if ((status = detail::launch_vit_pool_scale_f32(
                 d_h, d_soft_descs, d_pooler_f32, total_soft_tokens, kEmbed,
                 cfg.pooling_kernel_size, compute_stream)) != WARP_OK) {
            return fail(status);
        }
        if (trace != nullptr && trace->on_pooler_out) {
            trace->on_pooler_out(d_pooler_f32, total_soft_tokens, kEmbed, true, compute_stream);
        }
        if ((status = detail::launch_vit_standardize_f32_to_bf16(
                 d_pooler_f32, nlv.std_bias, nlv.std_scale, d_vision_bf16, total_soft_tokens,
                 kEmbed, kStandardize, compute_stream)) != WARP_OK) {
            return fail(status);
        }
        if (trace != nullptr && trace->on_vision_out) {
            trace->on_vision_out(d_vision_bf16, total_soft_tokens, kEmbed, false, compute_stream);
        }
        if ((status = detail::launch_vit_rmsnorm_bf16(d_vision_bf16, nullptr, d_pool_normed,
                                                      total_soft_tokens, kEmbed, cfg.rms_norm_eps,
                                                      compute_stream)) != WARP_OK) {
            return fail(status);
        }
    }

    // Final Gemma4MultimodalEmbedder linear projection directly into caller-owned d_out_embeds
    // (located OUTSIDE EncoderRegion so visual embeddings survive EncoderRegion release).
    if ((status = run_bf16_gemm(cublas, cublas_state, static_cast<uint64_t>(total_soft_tokens),
                                static_cast<uint64_t>(cfg.out_dim), static_cast<uint64_t>(kEmbed),
                                nlv.embed_vision_proj, d_pool_normed, d_out_embeds,
                                compute_stream)) != WARP_OK) {
        return fail(status);
    }

    if (trace != nullptr && trace->on_embed_vision_out) {
        trace->on_embed_vision_out(d_out_embeds, total_soft_tokens, cfg.out_dim, false,
                                   compute_stream);
    }

    const size_t borrowed_pages = session.borrowed_pages();
    finish_session(true);

    if (out_stats != nullptr) {
        out_stats->total_patches = total_patches;
        out_stats->total_soft_tokens = total_soft_tokens;
        out_stats->encoder_borrowed_pages = borrowed_pages;
        out_stats->encoder_borrow_time_us = session.borrow_time_us();
    }
    return WARP_OK;
}

template class Gemma4ViT<1152, 16, 72, 80, true>;
template class Gemma4ViT<768, 12, 64, 64, false>;

} // namespace warp::encoders::gemma4_vit
