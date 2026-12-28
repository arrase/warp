#include "unified_embedder/unified_embedder.hpp"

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

namespace warp::encoders::unified_embedder {
namespace {

// Gate B empirically verified crossover: above 512 total tokens across K > 1 clips with an async
// copy_stream, overlapping clip i+1 H2D with clip i RMSNorm+GEMM cuts latency 19-27%.
inline constexpr int kAsyncPipelineMinTokens = 512;

[[nodiscard]] warp_status_t cuda_to_warp(cudaError_t err) noexcept {
    if (err == cudaSuccess) {
        return WARP_OK;
    }
    if (err == cudaErrorMemoryAllocation) {
        return WARP_ERR_OUT_OF_MEMORY;
    }
    return (err == cudaErrorInvalidValue) ? WARP_ERR_INVALID_ARG : WARP_ERR_CUDA;
}

[[nodiscard]] bool align256(size_t bytes, size_t& out) noexcept {
    return checked_align_up_pow2(bytes, kUnifiedAlignBytes, out);
}

[[nodiscard]] constexpr CublasLtAlgoKey make_bf16_key(uint64_t n, uint64_t k) noexcept {
    return CublasLtAlgoKey{
        .precision = CublasLtPrecision::BF16,
        .n = n,
        .k = k,
        .regime = CublasLtRegime::Prefill,
        .output_dtype = CublasLtOutputDtype::BF16,
        .output_layout = CublasLtOutputLayout::RowMajor,
        .pointer_mode = CublasLtPointerMode::Host,
    };
}

[[nodiscard]] warp_status_t run_bf16_gemm(CublasLtExecutor& cublas,
                                          CublasLtPipelineState& cublas_state, uint64_t m,
                                          uint64_t n, uint64_t k, const __nv_bfloat16* weight,
                                          const __nv_bfloat16* activation, __nv_bfloat16* output,
                                          cudaStream_t stream) noexcept {
    const CublasLtAlgoKey key = make_bf16_key(n, k);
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

[[nodiscard]] bool validate_vision_config(const UnifiedEmbedderConfig& cfg) noexcept {
    if (cfg.patch_size <= 0 || cfg.pooling_kernel_size <= 0 || cfg.max_soft_tokens <= 0 ||
        cfg.mm_embed_dim <= 0 || cfg.mm_posemb_size <= 0 || cfg.output_proj_dims <= 0 ||
        (cfg.mm_embed_dim % 2) != 0 || (cfg.output_proj_dims % 2) != 0 ||
        !std::isfinite(cfg.layer_norm_eps) || cfg.layer_norm_eps <= 0.0F ||
        !std::isfinite(cfg.rms_norm_eps) || cfg.rms_norm_eps <= 0.0F) {
        return false;
    }
    const int64_t side =
        static_cast<int64_t>(cfg.patch_size) * static_cast<int64_t>(cfg.pooling_kernel_size);
    const int64_t patch_dim = side * side * 3LL;
    return side > 0LL && patch_dim > 0LL && (patch_dim % 2LL) == 0LL &&
           patch_dim <= static_cast<int64_t>(std::numeric_limits<int>::max());
}

[[nodiscard]] bool validate_audio_config(const UnifiedEmbedderConfig& cfg) noexcept {
    return cfg.audio_embed_dim > 0 && cfg.audio_samples_per_token > 0 &&
           cfg.audio_embed_dim == cfg.audio_samples_per_token && (cfg.audio_embed_dim % 2) == 0 &&
           cfg.output_proj_dims > 0 && (cfg.output_proj_dims % 2) == 0 &&
           std::isfinite(cfg.rms_norm_eps) && cfg.rms_norm_eps > 0.0F;
}

[[nodiscard]] bool validate_vision_weights(const UnifiedVisionWeights& w) noexcept {
    return w.patch_ln1_weight != nullptr && w.patch_ln1_bias != nullptr &&
           is_cublaslt_aligned(reinterpret_cast<const std::byte*>(w.patch_dense_weight)) &&
           w.patch_dense_bias != nullptr && w.patch_ln2_weight != nullptr &&
           w.patch_ln2_bias != nullptr && w.pos_embedding != nullptr &&
           w.pos_norm_weight != nullptr && w.pos_norm_bias != nullptr &&
           is_cublaslt_aligned(reinterpret_cast<const std::byte*>(w.embedding_projection_weight));
}

[[nodiscard]] bool validate_audio_weights(const UnifiedAudioWeights& w) noexcept {
    return is_cublaslt_aligned(reinterpret_cast<const std::byte*>(w.embedding_projection_weight));
}

[[nodiscard]] bool has_intermediate_vision_trace(const UnifiedVisionTraceHooks* trace) noexcept {
    return trace != nullptr && (trace->on_after_dense || trace->on_after_ln2 ||
                                trace->on_after_add_pos || trace->on_after_pos_norm);
}

struct VisionScratchLayout {
    size_t off_img_descs = 0U;
    size_t off_dense = 0U;
    size_t off_stage = 0U;

    // Stage A (relative to off_stage): RGB8 staging + optional trace raw patches + LN1 out
    size_t a_rgb8 = 0U;
    size_t a_raw_patches = 0U;
    size_t a_ln1_out = 0U;

    // Stage B (relative to off_stage): post-dense buffers
    size_t b_aux0 = 0U;
    size_t b_aux1 = 0U;

    size_t total_bytes = 0U;
};

[[nodiscard]] warp_status_t plan_vision_scratch(const UnifiedEmbedderConfig& cfg,
                                                std::span<const UnifiedVisionImageInput> imgs,
                                                int total_tokens, bool with_trace,
                                                VisionScratchLayout& out) noexcept {
    out = VisionScratchLayout{};
    const size_t n = static_cast<size_t>(total_tokens);
    const size_t p_dim = static_cast<size_t>(cfg.patch_dim());
    const size_t e = static_cast<size_t>(cfg.mm_embed_dim);
    const size_t bf16 = sizeof(__nv_bfloat16);

    size_t total_rgb8_aligned = 0U;
    for (const UnifiedVisionImageInput& img : imgs) {
        size_t img_aligned = 0U;
        if (!align256(img.rgb8_bytes, img_aligned) ||
            !checked_add(total_rgb8_aligned, img_aligned, total_rgb8_aligned)) {
            return WARP_ERR_INVALID_ARG;
        }
    }

    auto push = [](size_t& cursor, size_t bytes, size_t& off_out) noexcept -> bool {
        off_out = cursor;
        size_t padded = 0U;
        return align256(bytes, padded) && checked_add(cursor, padded, cursor);
    };

    size_t cursor = 0U;
    const size_t desc_bytes =
        (imgs.size() > 1U) ? (imgs.size() * sizeof(detail::UnifiedImageDesc)) : 0U;
    if (!push(cursor, desc_bytes, out.off_img_descs)) {
        return WARP_ERR_INVALID_ARG;
    }

    size_t emb_elems = 0U;
    size_t emb_bytes = 0U;
    if (!checked_mul(n, e, emb_elems) || !checked_mul(emb_elems, bf16, emb_bytes) ||
        !push(cursor, emb_bytes, out.off_dense)) {
        return WARP_ERR_INVALID_ARG;
    }
    out.off_stage = cursor;

    // Stage A
    size_t s_a = 0U;
    size_t patch_elems = 0U;
    size_t patch_bytes = 0U;
    if (!push(s_a, total_rgb8_aligned, out.a_rgb8) || !checked_mul(n, p_dim, patch_elems) ||
        !checked_mul(patch_elems, bf16, patch_bytes)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (with_trace && !push(s_a, patch_bytes, out.a_raw_patches)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!push(s_a, patch_bytes, out.a_ln1_out)) {
        return WARP_ERR_INVALID_ARG;
    }

    // Stage B
    size_t s_b = 0U;
    if (!push(s_b, emb_bytes, out.b_aux0)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (with_trace && !push(s_b, emb_bytes, out.b_aux1)) {
        return WARP_ERR_INVALID_ARG;
    }

    if (!checked_add(out.off_stage, std::max(s_a, s_b), out.total_bytes)) {
        return WARP_ERR_INVALID_ARG;
    }
    return WARP_OK;
}

struct AudioScratchLayout {
    size_t off_clip_descs = 0U;
    size_t off_pcm = 0U;
    size_t off_norm_bf16 = 0U;
    size_t off_item_out = 0U;
    size_t total_bytes = 0U;
};

[[nodiscard]] warp_status_t plan_audio_scratch(const UnifiedEmbedderConfig& cfg,
                                               std::span<const UnifiedAudioClipInput> clips,
                                               int total_tokens, AudioScratchLayout& out) noexcept {
    out = AudioScratchLayout{};
    const size_t m = static_cast<size_t>(total_tokens);
    const size_t d = static_cast<size_t>(cfg.audio_embed_dim);
    const size_t out_d = static_cast<size_t>(cfg.output_proj_dims);
    const size_t bf16 = sizeof(__nv_bfloat16);

    size_t total_pcm_bytes = 0U;
    for (const UnifiedAudioClipInput& clip : clips) {
        size_t raw_bytes = 0U;
        size_t aligned_bytes = 0U;
        if (!checked_mul(clip.num_samples, sizeof(float), raw_bytes) ||
            !align256(raw_bytes, aligned_bytes) ||
            !checked_add(total_pcm_bytes, aligned_bytes, total_pcm_bytes)) {
            return WARP_ERR_INVALID_ARG;
        }
    }

    auto push = [](size_t& cursor, size_t bytes, size_t& off_out) noexcept -> bool {
        off_out = cursor;
        size_t padded = 0U;
        return align256(bytes, padded) && checked_add(cursor, padded, cursor);
    };

    size_t cursor = 0U;
    const size_t desc_bytes =
        (clips.size() > 1U) ? (clips.size() * sizeof(detail::UnifiedAudioClipDesc)) : 0U;
    size_t norm_elems = 0U;
    size_t norm_bytes = 0U;
    if (!push(cursor, desc_bytes, out.off_clip_descs) ||
        !push(cursor, total_pcm_bytes, out.off_pcm) || !checked_mul(m, d, norm_elems) ||
        !checked_mul(norm_elems, bf16, norm_bytes) ||
        !push(cursor, norm_bytes, out.off_norm_bf16)) {
        return WARP_ERR_INVALID_ARG;
    }

    if (clips.size() > 1U && total_tokens >= kAsyncPipelineMinTokens &&
        ((out_d * bf16) % kUnifiedAlignBytes) != 0U) {
        size_t out_elems = 0U;
        size_t out_bytes = 0U;
        if (!checked_mul(m, out_d, out_elems) || !checked_mul(out_elems, bf16, out_bytes) ||
            !push(cursor, out_bytes, out.off_item_out)) {
            return WARP_ERR_INVALID_ARG;
        }
    }

    out.total_bytes = cursor;
    return WARP_OK;
}

} // namespace

warp_status_t UnifiedEmbedder::prepare(const UnifiedEmbedderConfig& cfg, CublasLtExecutor& cublas,
                                       CublasLtPipelineState& cublas_state, cudaStream_t stream) {
    if (!validate_vision_config(cfg) || !validate_audio_config(cfg)) {
        return WARP_ERR_INVALID_ARG;
    }

    const auto patch_k = static_cast<uint64_t>(cfg.patch_dim());
    const auto mm_e = static_cast<uint64_t>(cfg.mm_embed_dim);
    const auto out_d = static_cast<uint64_t>(cfg.output_proj_dims);
    const auto audio_k = static_cast<uint64_t>(cfg.audio_embed_dim);

    const std::array<CublasLtPrepareSpec, 3U> specs{{
        {.key = make_bf16_key(mm_e, patch_k)},  // patch_dense (6912 -> 3840)
        {.key = make_bf16_key(out_d, mm_e)},    // vision embedding_projection (3840 -> 3840)
        {.key = make_bf16_key(out_d, audio_k)}, // audio embedding_projection (640 -> 3840)
    }};
    return cublas.prepare(cublas_state, specs, stream);
}

warp_status_t UnifiedEmbedder::validate_images(const UnifiedEmbedderConfig& cfg,
                                               std::span<const UnifiedVisionImageInput> imgs,
                                               int& out_total_tokens) noexcept {
    out_total_tokens = 0;
    if (imgs.empty() || !validate_vision_config(cfg)) {
        return WARP_ERR_INVALID_ARG;
    }

    const int side = cfg.patch_side();
    int64_t total_tokens = 0LL;
    for (const UnifiedVisionImageInput& img : imgs) {
        if (img.width <= 0 || img.height <= 0 || img.host_rgb8 == nullptr ||
            (img.width % side) != 0 || (img.height % side) != 0) {
            return WARP_ERR_INVALID_ARG;
        }
        size_t px = 0U;
        size_t exp_bytes = 0U;
        if (!checked_mul(static_cast<size_t>(img.width), static_cast<size_t>(img.height), px) ||
            !checked_mul(px, size_t{3U}, exp_bytes) || img.rgb8_bytes != exp_bytes) {
            return WARP_ERR_INVALID_ARG;
        }
        const int gx = img.width / side;
        const int gy = img.height / side;
        if (gx <= 0 || gy <= 0 || gx > cfg.mm_posemb_size || gy > cfg.mm_posemb_size) {
            return WARP_ERR_INVALID_ARG;
        }
        const int64_t toks = static_cast<int64_t>(gx) * static_cast<int64_t>(gy);
        if (toks <= 0LL || toks > static_cast<int64_t>(cfg.max_soft_tokens)) {
            return WARP_ERR_INVALID_ARG;
        }
        total_tokens += toks;
        if (total_tokens > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
            return WARP_ERR_INVALID_ARG;
        }
    }

    out_total_tokens = static_cast<int>(total_tokens);
    return WARP_OK;
}

warp_status_t UnifiedEmbedder::validate_audio(const UnifiedEmbedderConfig& cfg,
                                              std::span<const UnifiedAudioClipInput> clips,
                                              int& out_total_tokens) noexcept {
    out_total_tokens = 0;
    if (clips.empty() || !validate_audio_config(cfg)) {
        return WARP_ERR_INVALID_ARG;
    }

    const size_t spt = static_cast<size_t>(cfg.audio_samples_per_token);
    uint64_t total_tokens = 0ULL;
    for (const UnifiedAudioClipInput& clip : clips) {
        if (clip.host_pcm == nullptr || clip.num_samples == 0U) {
            return WARP_ERR_INVALID_ARG;
        }
        size_t padded = 0U;
        if (!checked_add(clip.num_samples, spt - 1U, padded)) {
            return WARP_ERR_INVALID_ARG;
        }
        const uint64_t toks = static_cast<uint64_t>(padded / spt);
        if (toks == 0ULL || !checked_add(total_tokens, toks, total_tokens) ||
            total_tokens > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
            return WARP_ERR_INVALID_ARG;
        }
    }

    out_total_tokens = static_cast<int>(total_tokens);
    return WARP_OK;
}

warp_status_t
UnifiedEmbedder::required_vision_scratch_bytes(const UnifiedEmbedderConfig& cfg,
                                               std::span<const UnifiedVisionImageInput> imgs,
                                               bool with_trace, size_t& out_bytes) noexcept {
    out_bytes = 0U;
    int total_tokens = 0;
    if (const warp_status_t st = validate_images(cfg, imgs, total_tokens); st != WARP_OK) {
        return st;
    }
    VisionScratchLayout layout{};
    if (const warp_status_t st = plan_vision_scratch(cfg, imgs, total_tokens, with_trace, layout);
        st != WARP_OK) {
        return st;
    }
    out_bytes = layout.total_bytes;
    return WARP_OK;
}

warp_status_t
UnifiedEmbedder::required_audio_scratch_bytes(const UnifiedEmbedderConfig& cfg,
                                              std::span<const UnifiedAudioClipInput> clips,
                                              size_t& out_bytes) noexcept {
    out_bytes = 0U;
    int total_tokens = 0;
    if (const warp_status_t st = validate_audio(cfg, clips, total_tokens); st != WARP_OK) {
        return st;
    }
    AudioScratchLayout layout{};
    if (const warp_status_t st = plan_audio_scratch(cfg, clips, total_tokens, layout);
        st != WARP_OK) {
        return st;
    }
    out_bytes = layout.total_bytes;
    return WARP_OK;
}

warp_status_t UnifiedEmbedder::encode_vision(
    const UnifiedEmbedderConfig& cfg, const UnifiedVisionWeights& weights,
    std::span<const UnifiedVisionImageInput> imgs, __nv_bfloat16* d_out_embeds,
    std::byte* d_scratch, size_t scratch_bytes, CublasLtExecutor& cublas,
    CublasLtPipelineState& cublas_state, cudaStream_t compute_stream,
    cudaEvent_t input_dma_done_event, const UnifiedVisionTraceHooks* trace) {
    if (!validate_vision_weights(weights) ||
        !is_cublaslt_aligned(reinterpret_cast<const std::byte*>(d_out_embeds)) ||
        !is_cublaslt_aligned(d_scratch)) {
        return WARP_ERR_INVALID_ARG;
    }

    int total_tokens = 0;
    if (const warp_status_t st = validate_images(cfg, imgs, total_tokens); st != WARP_OK) {
        return st;
    }

    const bool with_trace = (trace != nullptr);
    VisionScratchLayout layout{};
    if (const warp_status_t st = plan_vision_scratch(cfg, imgs, total_tokens, with_trace, layout);
        st != WARP_OK) {
        return st;
    }
    if (scratch_bytes < layout.total_bytes) {
        return WARP_ERR_INVALID_ARG;
    }

    const int patch_side = cfg.patch_side();
    const int patch_dim = cfg.patch_dim();
    const int embed_dim = cfg.mm_embed_dim;
    const int out_dim = cfg.output_proj_dims;
    const int num_images = static_cast<int>(imgs.size());

    auto* const d_img_descs =
        (num_images > 1)
            ? reinterpret_cast<detail::UnifiedImageDesc*>(d_scratch + layout.off_img_descs)
            : nullptr;
    auto* const d_dense_out = reinterpret_cast<__nv_bfloat16*>(d_scratch + layout.off_dense);
    std::byte* const stage_base = d_scratch + layout.off_stage;
    auto* const d_rgb8 = reinterpret_cast<uint8_t*>(stage_base + layout.a_rgb8);
    auto* const d_raw_patches = reinterpret_cast<__nv_bfloat16*>(stage_base + layout.a_raw_patches);
    auto* const d_ln1_out = reinterpret_cast<__nv_bfloat16*>(stage_base + layout.a_ln1_out);
    auto* const d_aux0 = reinterpret_cast<__nv_bfloat16*>(stage_base + layout.b_aux0);
    auto* const d_aux1 = reinterpret_cast<__nv_bfloat16*>(stage_base + layout.b_aux1);

    int single_width = 0;
    int single_grid_w = 0;
    if (num_images == 1) {
        single_width = imgs[0].width;
        single_grid_w = imgs[0].width / patch_side;
        if (const cudaError_t err = cudaMemcpyAsync(d_rgb8, imgs[0].host_rgb8, imgs[0].rgb8_bytes,
                                                    cudaMemcpyHostToDevice, compute_stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
    } else {
        std::vector<detail::UnifiedImageDesc> h_descs;
        h_descs.reserve(imgs.size());
        size_t rgb_off = 0U;
        int tok_cursor = 0;
        for (const UnifiedVisionImageInput& img : imgs) {
            const int gw = img.width / patch_side;
            const int gh = img.height / patch_side;
            h_descs.push_back(detail::UnifiedImageDesc{
                .rgb8_byte_offset = static_cast<uint64_t>(rgb_off),
                .width = img.width,
                .height = img.height,
                .token_offset = tok_cursor,
                .grid_w = gw,
                .grid_h = gh,
                .pad0 = 0,
            });
            if (const cudaError_t err =
                    cudaMemcpyAsync(d_rgb8 + rgb_off, img.host_rgb8, img.rgb8_bytes,
                                    cudaMemcpyHostToDevice, compute_stream);
                err != cudaSuccess) {
                return cuda_to_warp(err);
            }
            size_t img_aligned = 0U;
            (void)align256(img.rgb8_bytes, img_aligned);
            rgb_off += img_aligned;
            tok_cursor += gw * gh;
        }
        if (const cudaError_t err = cudaMemcpyAsync(
                d_img_descs, h_descs.data(), h_descs.size() * sizeof(detail::UnifiedImageDesc),
                cudaMemcpyHostToDevice, compute_stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
    }

    if (input_dma_done_event != nullptr) {
        if (const cudaError_t err = cudaEventRecord(input_dma_done_event, compute_stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
    }

    const PdlScope pdl_scope;
    warp_status_t st = WARP_OK;

    // 1. Gather 48x48x3 HWC [0, 1] BF16 + two-pass FP32 LN1(6912, eps=1e-5).
    if (trace != nullptr && trace->on_raw_patches_bf16) {
        if ((st = detail::launch_unified_vision_gather_bf16(
                 d_rgb8, d_img_descs, num_images, single_width, single_grid_w, patch_side,
                 d_raw_patches, total_tokens, compute_stream)) != WARP_OK) {
            return st;
        }
        trace->on_raw_patches_bf16(d_raw_patches, total_tokens, patch_dim, false, compute_stream);
        if ((st = detail::launch_unified_layernorm_bf16(
                 d_raw_patches, weights.patch_ln1_weight, weights.patch_ln1_bias, d_ln1_out,
                 total_tokens, patch_dim, cfg.layer_norm_eps, compute_stream)) != WARP_OK) {
            return st;
        }
    } else {
        if ((st = detail::launch_unified_vision_gather_ln1_bf16(
                 d_rgb8, d_img_descs, num_images, single_width, single_grid_w, patch_side,
                 weights.patch_ln1_weight, weights.patch_ln1_bias, d_ln1_out, total_tokens,
                 cfg.layer_norm_eps, compute_stream)) != WARP_OK) {
            return st;
        }
    }
    if (trace != nullptr && trace->on_after_ln1) {
        trace->on_after_ln1(d_ln1_out, total_tokens, patch_dim, false, compute_stream);
    }

    // 2. patch_dense GEMM (6912 -> 3840) via cuBLASLt BF16 + CUBLAS_COMPUTE_32F.
    if ((st = run_bf16_gemm(cublas, cublas_state, static_cast<uint64_t>(total_tokens),
                            static_cast<uint64_t>(embed_dim), static_cast<uint64_t>(patch_dim),
                            weights.patch_dense_weight, d_ln1_out, d_dense_out, compute_stream)) !=
        WARP_OK) {
        return st;
    }

    // 3. Post-dense chain: fused fast path in production; split only for bisectable tracing.
    if (!has_intermediate_vision_trace(trace)) {
        if ((st = detail::launch_unified_vision_post_dense_fused(
                 d_dense_out, weights.patch_dense_bias, weights.patch_ln2_weight,
                 weights.patch_ln2_bias, weights.pos_embedding, weights.pos_norm_weight,
                 weights.pos_norm_bias, d_img_descs, num_images, single_grid_w, d_aux0,
                 total_tokens, embed_dim, cfg.layer_norm_eps, cfg.rms_norm_eps, compute_stream)) !=
            WARP_OK) {
            return st;
        }
    } else {
        if ((st = detail::launch_unified_add_bias_bf16(d_dense_out, weights.patch_dense_bias,
                                                       d_aux0, total_tokens, embed_dim,
                                                       compute_stream)) != WARP_OK) {
            return st;
        }
        if (trace->on_after_dense) {
            trace->on_after_dense(d_aux0, total_tokens, embed_dim, false, compute_stream);
        }
        if ((st = detail::launch_unified_layernorm_bf16(
                 d_aux0, weights.patch_ln2_weight, weights.patch_ln2_bias, d_aux1, total_tokens,
                 embed_dim, cfg.layer_norm_eps, compute_stream)) != WARP_OK) {
            return st;
        }
        if (trace->on_after_ln2) {
            trace->on_after_ln2(d_aux1, total_tokens, embed_dim, false, compute_stream);
        }
        if ((st = detail::launch_unified_add_pos2d_bf16(
                 d_aux1, weights.pos_embedding, d_img_descs, num_images, single_grid_w, d_aux0,
                 total_tokens, embed_dim, compute_stream)) != WARP_OK) {
            return st;
        }
        if (trace->on_after_add_pos) {
            trace->on_after_add_pos(d_aux0, total_tokens, embed_dim, false, compute_stream);
        }
        if ((st = detail::launch_unified_layernorm_bf16(
                 d_aux0, weights.pos_norm_weight, weights.pos_norm_bias, d_aux1, total_tokens,
                 embed_dim, cfg.layer_norm_eps, compute_stream)) != WARP_OK) {
            return st;
        }
        if (trace->on_after_pos_norm) {
            trace->on_after_pos_norm(d_aux1, total_tokens, embed_dim, false, compute_stream);
        }
        if ((st = detail::launch_unified_rmsnorm_unweighted_bf16(d_aux1, d_aux0, total_tokens,
                                                                 embed_dim, cfg.rms_norm_eps,
                                                                 compute_stream)) != WARP_OK) {
            return st;
        }
    }

    if (trace != nullptr && trace->on_after_rmsnorm) {
        trace->on_after_rmsnorm(d_aux0, total_tokens, embed_dim, false, compute_stream);
    }

    // 4. embedding_projection GEMM (3840 -> 3840, no bias) directly into d_out_embeds.
    if ((st = run_bf16_gemm(cublas, cublas_state, static_cast<uint64_t>(total_tokens),
                            static_cast<uint64_t>(out_dim), static_cast<uint64_t>(embed_dim),
                            weights.embedding_projection_weight, d_aux0, d_out_embeds,
                            compute_stream)) != WARP_OK) {
        return st;
    }
    if (trace != nullptr && trace->on_vision_embeds) {
        trace->on_vision_embeds(d_out_embeds, total_tokens, out_dim, false, compute_stream);
    }
    return WARP_OK;
}

warp_status_t UnifiedEmbedder::encode_audio(
    const UnifiedEmbedderConfig& cfg, const UnifiedAudioWeights& weights,
    std::span<const UnifiedAudioClipInput> clips, __nv_bfloat16* d_out_embeds, std::byte* d_scratch,
    size_t scratch_bytes, CublasLtExecutor& cublas, CublasLtPipelineState& cublas_state,
    cudaStream_t compute_stream, cudaStream_t copy_stream, cudaEvent_t input_dma_done_event,
    cudaEvent_t scratch_ready_event, const UnifiedAudioTraceHooks* trace) {
    if (!validate_audio_weights(weights) ||
        !is_cublaslt_aligned(reinterpret_cast<const std::byte*>(d_out_embeds)) ||
        !is_cublaslt_aligned(d_scratch)) {
        return WARP_ERR_INVALID_ARG;
    }

    int total_tokens = 0;
    if (const warp_status_t st = validate_audio(cfg, clips, total_tokens); st != WARP_OK) {
        return st;
    }

    const bool use_async_copy = (copy_stream != nullptr && copy_stream != compute_stream);
    if (use_async_copy && (input_dma_done_event == nullptr || scratch_ready_event == nullptr)) {
        return WARP_ERR_INVALID_ARG;
    }

    AudioScratchLayout layout{};
    if (const warp_status_t st = plan_audio_scratch(cfg, clips, total_tokens, layout);
        st != WARP_OK) {
        return st;
    }
    if (scratch_bytes < layout.total_bytes) {
        return WARP_ERR_INVALID_ARG;
    }

    const cudaStream_t dma_stream = use_async_copy ? copy_stream : compute_stream;
    if (use_async_copy) {
        if (const cudaError_t err = cudaEventRecord(scratch_ready_event, compute_stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
        if (const cudaError_t err = cudaStreamWaitEvent(dma_stream, scratch_ready_event, 0U);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
    }

    const PdlScope pdl_scope;
    const size_t spt = static_cast<size_t>(cfg.audio_samples_per_token);
    const size_t out_d = static_cast<size_t>(cfg.output_proj_dims);
    auto* const d_pcm = reinterpret_cast<float*>(d_scratch + layout.off_pcm);
    auto* const d_norm_bf16 = reinterpret_cast<__nv_bfloat16*>(d_scratch + layout.off_norm_bf16);

    // Gate B winner for long multi-clip batches on async copy_stream: overlap clip i+1 H2D DMA
    // with clip i RMSNorm + cuBLASLt GEMM into disjoint d_pcm slices.
    if (use_async_copy && clips.size() > 1U && total_tokens >= kAsyncPipelineMinTokens &&
        trace == nullptr) {
        auto* const d_item_tmp =
            (layout.off_item_out != 0U)
                ? reinterpret_cast<__nv_bfloat16*>(d_scratch + layout.off_item_out)
                : nullptr;
        size_t pcm_byte_cursor = 0U;
        size_t tok_cursor = 0U;
        for (const UnifiedAudioClipInput& clip : clips) {
            const auto item_toks = static_cast<int>((clip.num_samples + spt - 1U) / spt);
            auto* const d_clip_pcm =
                reinterpret_cast<float*>(d_scratch + layout.off_pcm + pcm_byte_cursor);
            if (const cudaError_t err =
                    cudaMemcpyAsync(d_clip_pcm, clip.host_pcm, clip.num_samples * sizeof(float),
                                    cudaMemcpyHostToDevice, dma_stream);
                err != cudaSuccess) {
                return cuda_to_warp(err);
            }
            if (const cudaError_t err = cudaEventRecord(input_dma_done_event, dma_stream);
                err != cudaSuccess) {
                return cuda_to_warp(err);
            }
            if (const cudaError_t err =
                    cudaStreamWaitEvent(compute_stream, input_dma_done_event, 0U);
                err != cudaSuccess) {
                return cuda_to_warp(err);
            }
            pdl_mark_plain_boundary();

            warp_status_t st = detail::launch_unified_audio_frame_rmsnorm_bf16(
                d_clip_pcm, nullptr, 1, static_cast<uint64_t>(clip.num_samples), d_norm_bf16,
                item_toks, cfg.audio_samples_per_token, cfg.rms_norm_eps, compute_stream);
            if (st != WARP_OK) {
                return st;
            }

            __nv_bfloat16* const item_dst = d_out_embeds + (tok_cursor * out_d);
            const bool dst_aligned =
                is_cublaslt_aligned(reinterpret_cast<const std::byte*>(item_dst));
            __nv_bfloat16* const gemm_out = dst_aligned ? item_dst : d_item_tmp;
            if ((st = run_bf16_gemm(cublas, cublas_state, static_cast<uint64_t>(item_toks),
                                    static_cast<uint64_t>(out_d), static_cast<uint64_t>(spt),
                                    weights.embedding_projection_weight, d_norm_bf16, gemm_out,
                                    compute_stream)) != WARP_OK) {
                return st;
            }
            if (!dst_aligned) {
                if (const cudaError_t err = cudaMemcpyAsync(
                        item_dst, d_item_tmp,
                        static_cast<size_t>(item_toks) * out_d * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, compute_stream);
                    err != cudaSuccess) {
                    return cuda_to_warp(err);
                }
            }

            size_t aligned_bytes = 0U;
            (void)align256(clip.num_samples * sizeof(float), aligned_bytes);
            pcm_byte_cursor += aligned_bytes;
            tok_cursor += static_cast<size_t>(item_toks);
        }

        return WARP_OK;
    }

    // Concatenated single-batch path (all K=1 clips, short multi-clip batches, and traced runs).
    const int num_clips = static_cast<int>(clips.size());
    auto* const d_clip_descs =
        (num_clips > 1)
            ? reinterpret_cast<detail::UnifiedAudioClipDesc*>(d_scratch + layout.off_clip_descs)
            : nullptr;

    uint64_t single_num_samples = 0ULL;
    if (num_clips == 1) {
        single_num_samples = static_cast<uint64_t>(clips[0].num_samples);
        if (const cudaError_t err =
                cudaMemcpyAsync(d_pcm, clips[0].host_pcm, clips[0].num_samples * sizeof(float),
                                cudaMemcpyHostToDevice, dma_stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
    } else {
        std::vector<detail::UnifiedAudioClipDesc> h_descs;
        h_descs.reserve(clips.size());
        uint64_t float_off = 0ULL;
        int tok_cursor = 0;
        for (const UnifiedAudioClipInput& clip : clips) {
            const auto clip_toks = static_cast<int>((clip.num_samples + spt - 1U) / spt);
            h_descs.push_back(detail::UnifiedAudioClipDesc{
                .pcm_float_offset = float_off,
                .num_samples = static_cast<uint64_t>(clip.num_samples),
                .token_offset = tok_cursor,
                .num_tokens = clip_toks,
                .pad0 = 0,
                .pad1 = 0,
            });
            if (const cudaError_t err = cudaMemcpyAsync(d_pcm + float_off, clip.host_pcm,
                                                        clip.num_samples * sizeof(float),
                                                        cudaMemcpyHostToDevice, dma_stream);
                err != cudaSuccess) {
                return cuda_to_warp(err);
            }
            size_t aligned_bytes = 0U;
            (void)align256(clip.num_samples * sizeof(float), aligned_bytes);
            float_off += static_cast<uint64_t>(aligned_bytes / sizeof(float));
            tok_cursor += clip_toks;
        }
        if (const cudaError_t err = cudaMemcpyAsync(
                d_clip_descs, h_descs.data(), h_descs.size() * sizeof(detail::UnifiedAudioClipDesc),
                cudaMemcpyHostToDevice, dma_stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
    }

    if (input_dma_done_event != nullptr) {
        if (const cudaError_t err = cudaEventRecord(input_dma_done_event, dma_stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
        if (use_async_copy) {
            if (const cudaError_t err =
                    cudaStreamWaitEvent(compute_stream, input_dma_done_event, 0U);
                err != cudaSuccess) {
                return cuda_to_warp(err);
            }
            pdl_mark_plain_boundary();
        }
    }

    warp_status_t st = detail::launch_unified_audio_frame_rmsnorm_bf16(
        d_pcm, d_clip_descs, num_clips, single_num_samples, d_norm_bf16, total_tokens,
        cfg.audio_samples_per_token, cfg.rms_norm_eps, compute_stream);
    if (st != WARP_OK) {
        return st;
    }

    if (trace != nullptr && trace->on_after_rmsnorm) {
        trace->on_after_rmsnorm(d_norm_bf16, total_tokens, cfg.audio_samples_per_token, false,
                                compute_stream);
    }

    if ((st = run_bf16_gemm(cublas, cublas_state, static_cast<uint64_t>(total_tokens),
                            static_cast<uint64_t>(out_d), static_cast<uint64_t>(spt),
                            weights.embedding_projection_weight, d_norm_bf16, d_out_embeds,
                            compute_stream)) != WARP_OK) {
        return st;
    }

    if (trace != nullptr && trace->on_audio_embeds) {
        trace->on_audio_embeds(d_out_embeds, total_tokens, cfg.output_proj_dims, false,
                               compute_stream);
    }
    return WARP_OK;
}

} // namespace warp::encoders::unified_embedder
