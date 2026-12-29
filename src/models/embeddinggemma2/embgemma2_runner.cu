#include "embgemma2_runner.hpp"

#include "warp/attn/attn_nonpaged.hpp"
#include "warp/attn/attn_types.hpp"
#include "warp/checked_math.hpp"
#include "warp/pdl_state.hpp"
#include "warp/warp_format.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <utility>
#include <vector>

namespace warp::models::embeddinggemma2 {
namespace {

inline constexpr uint64_t kAlign256 = 256ULL;
inline constexpr int kMaxGraphBucketM = 512;
inline constexpr int kMaxGraphTiles = (kMaxGraphBucketM / attn::kAttnNonPagedHd256Br) + 1;
inline constexpr std::array<int, 6U> kShortGraphBuckets = {16, 32, 64, 128, 256, 512};
inline constexpr int kMaxUpfrontPleTokens = 512;
inline constexpr int kMaxMicroBatchTokens = 2048;
inline constexpr int64_t kDecodeRegimeMaxRows = 64LL;

// Contiguous metadata packet uploaded via ONE pinned H2D cudaMemcpyAsync per graph launch.
struct alignas(256) ShortGraphMetaPacket {
    int32_t tokens[kMaxGraphBucketM];
    int32_t positions[kMaxGraphBucketM];
    int32_t actual_seq_len;
    int32_t resolved_dim;
    int32_t pad0[2];
    attn::AttnNonPagedQTileDesc tiles[kMaxGraphTiles];
};

[[nodiscard]] size_t graph_io_total_bytes(int embedding_dim) noexcept {
    return static_cast<size_t>(round_up_u64(sizeof(ShortGraphMetaPacket), kAlign256)) +
           static_cast<size_t>(
               round_up_u64(static_cast<uint64_t>(embedding_dim) * sizeof(float), kAlign256));
}

[[nodiscard]] size_t graph_out_offset_bytes() noexcept {
    return static_cast<size_t>(round_up_u64(sizeof(ShortGraphMetaPacket), kAlign256));
}

[[nodiscard]] warp_status_t cuda_to_warp(cudaError_t err) noexcept {
    if (err == cudaSuccess) {
        return WARP_OK;
    }
    if (err == cudaErrorMemoryAllocation) {
        return WARP_ERR_OUT_OF_MEMORY;
    }
    return (err == cudaErrorInvalidValue) ? WARP_ERR_INVALID_ARG : WARP_ERR_CUDA;
}

struct ScratchResetGuard {
    ScratchArena* scratch = nullptr;
    ~ScratchResetGuard() noexcept {
        if (scratch != nullptr) {
            scratch->reset_all();
        }
    }
};

struct ScratchMarkGuard {
    ScratchArena* scratch = nullptr;
    ScratchMark mark{};
    explicit ScratchMarkGuard(ScratchArena& s) : scratch(&s), mark(s.mark()) {}
    ~ScratchMarkGuard() noexcept {
        if (scratch != nullptr) {
            (void)scratch->reset(mark);
        }
    }
};

struct StreamSyncGuard {
    cudaStream_t stream = nullptr;
    explicit StreamSyncGuard(cudaStream_t s) noexcept : stream(s) {}
    ~StreamSyncGuard() noexcept {
        if (stream != nullptr) {
            (void)cudaStreamSynchronize(stream);
        }
    }
    StreamSyncGuard(const StreamSyncGuard&) = delete;
    StreamSyncGuard& operator=(const StreamSyncGuard&) = delete;
    StreamSyncGuard(StreamSyncGuard&&) = delete;
    StreamSyncGuard& operator=(StreamSyncGuard&&) = delete;
    void dismiss() noexcept { stream = nullptr; }
};

template <typename T>
[[nodiscard]] warp_status_t alloc_scratch(ScratchArena& scratch, size_t count,
                                          T*& out_ptr) noexcept {
    const size_t bytes = std::max<size_t>(1U, count) * sizeof(T);
    auto slice = scratch.alloc(bytes, kAlign256);
    if (!slice.ok()) {
        return slice.status;
    }
    out_ptr = reinterpret_cast<T*>(slice.value->va);
    return WARP_OK;
}

[[nodiscard]] int select_short_bucket(int tokens) noexcept {
    for (const int b : kShortGraphBuckets) {
        if (tokens <= b) {
            return b;
        }
    }
    return 0;
}

[[nodiscard]] const CublasLtAlgoKey& select_bf16_key(const TextCublasLtKeys& k, uint64_t n,
                                                     uint64_t k_dim, int64_t rows) noexcept {
    const bool dec = (rows <= kDecodeRegimeMaxRows);
    if (n == k.ple_upfront_decode.n && k_dim == k.ple_upfront_decode.k) {
        return dec ? k.ple_upfront_decode : k.ple_upfront_prefill;
    }
    if (n == k.emb_proj_decode.n && k_dim == k.emb_proj_decode.k) {
        return dec ? k.emb_proj_decode : k.emb_proj_prefill;
    }
    return dec ? k.ple_512_decode : k.ple_512_prefill;
}

[[nodiscard]] const CublasLtAlgoKey& select_main_key(const TextCublasLtKeys& k, uint64_t n,
                                                     uint64_t k_dim, int64_t rows) noexcept {
    const bool dec = (rows <= kDecodeRegimeMaxRows);
    if (n == k.swa_qkv_decode.n && k_dim == k.swa_qkv_decode.k) {
        return dec ? k.swa_qkv_decode : k.swa_qkv_prefill;
    }
    if (n == k.swa_o_decode.n && k_dim == k.swa_o_decode.k) {
        return dec ? k.swa_o_decode : k.swa_o_prefill;
    }
    if (n == k.global_qkv_decode.n && k_dim == k.global_qkv_decode.k) {
        return dec ? k.global_qkv_decode : k.global_qkv_prefill;
    }
    if (n == k.mlp_gu_decode.n && k_dim == k.mlp_gu_decode.k) {
        return dec ? k.mlp_gu_decode : k.mlp_gu_prefill;
    }
    if (n == k.mlp_gate_or_up_decode.n && k_dim == k.mlp_gate_or_up_decode.k) {
        return dec ? k.mlp_gate_or_up_decode : k.mlp_gate_or_up_prefill;
    }
    return dec ? k.global_o_decode : k.global_o_prefill;
}

[[nodiscard]] warp_status_t exec_bf16_gemm(core::PipelineBRuntime& rt, const TextCublasLtKeys& keys,
                                           uint64_t n, uint64_t k_dim, const std::byte* weight,
                                           const __nv_bfloat16* act, __nv_bfloat16* out,
                                           int64_t rows, cudaStream_t stream) noexcept {
    const CublasLtAlgoKey& key = select_bf16_key(keys, n, k_dim, rows);
    const CublasLtOperands ops{
        .m = static_cast<uint64_t>(rows),
        .weight = weight,
        .activation = reinterpret_cast<const std::byte*>(act),
        .output = reinterpret_cast<std::byte*>(out),
    };
    return rt.cublaslt_executor().execute(rt.cublaslt_pipeline(), key, ops, stream);
}

[[nodiscard]] warp_status_t exec_text_linear(core::PipelineBRuntime& rt,
                                             const TextCublasLtKeys& keys,
                                             const LinearWeightRef& wt, const __nv_bfloat16* x_bf16,
                                             __nv_bfloat16* out_bf16, int64_t rows,
                                             ScratchArena& scratch, cudaStream_t stream) noexcept {
    const CublasLtAlgoKey& key = select_main_key(keys, wt.n, wt.k, rows);
    if (wt.precision == CublasLtPrecision::BF16) {
        const CublasLtOperands ops{
            .m = static_cast<uint64_t>(rows),
            .weight = wt.data,
            .activation = reinterpret_cast<const std::byte*>(x_bf16),
            .output = reinterpret_cast<std::byte*>(out_bf16),
        };
        return rt.cublaslt_executor().execute(rt.cublaslt_pipeline(), key, ops, stream);
    }

    const ScratchMarkGuard mg(scratch);
    uint8_t* d_codes = nullptr;
    if (const warp_status_t st =
            alloc_scratch(scratch, static_cast<size_t>(rows) * static_cast<size_t>(wt.k), d_codes);
        st != WARP_OK) {
        return st;
    }

    if (wt.precision == CublasLtPrecision::FP8) {
        float* d_act_scale = nullptr;
        float* d_amax = nullptr;
        if (alloc_scratch(scratch, 1U, d_act_scale) != WARP_OK ||
            alloc_scratch(scratch, detail::kFp8AmaxScratchBytes / sizeof(float), d_amax) !=
                WARP_OK) {
            return WARP_ERR_OUT_OF_MEMORY;
        }
        if (const warp_status_t st = detail::launch_embgemma2_quant_bf16_to_fp8(
                x_bf16, d_codes, d_act_scale, d_amax, rows, static_cast<int64_t>(wt.k), stream);
            st != WARP_OK) {
            return st;
        }
        const CublasLtOperands ops{
            .m = static_cast<uint64_t>(rows),
            .weight = wt.data,
            .activation = reinterpret_cast<const std::byte*>(d_codes),
            .output = reinterpret_cast<std::byte*>(out_bf16),
            .weight_scales = wt.scales,
            .activation_scales = reinterpret_cast<const std::byte*>(d_act_scale),
        };
        return rt.cublaslt_executor().execute(rt.cublaslt_pipeline(), key, ops, stream);
    }

    // MXFP8: block-32 UE8M0 tiled_128x4 activation quantization.
    const size_t scale_bytes = cublaslt_mxfp8_scale_bytes(static_cast<uint64_t>(rows), wt.k);
    uint8_t* d_act_scales = nullptr;
    if (const warp_status_t st = alloc_scratch(scratch, scale_bytes, d_act_scales); st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = detail::launch_embgemma2_quant_bf16_to_mxfp8(
            x_bf16, d_codes, d_act_scales, rows, static_cast<int64_t>(wt.k), stream);
        st != WARP_OK) {
        return st;
    }
    const CublasLtOperands ops{
        .m = static_cast<uint64_t>(rows),
        .weight = wt.data,
        .activation = reinterpret_cast<const std::byte*>(d_codes),
        .output = reinterpret_cast<std::byte*>(out_bf16),
        .weight_scales = wt.scales,
        .activation_scales = reinterpret_cast<const std::byte*>(d_act_scales),
    };
    return rt.cublaslt_executor().execute(rt.cublaslt_pipeline(), key, ops, stream);
}

[[nodiscard]] warp_status_t validate_embed_input(const core::EmbedRunInput& input,
                                                 const EmbeddingGemma2Weights& weights,
                                                 uint32_t max_context_tokens, uint32_t max_batch,
                                                 uint32_t& out_resolved_dim) noexcept {
    const EmbeddingGemma2Config& cfg = weights.config();
    if (!is_supported_mrl_dim(input.dimensions, static_cast<uint32_t>(cfg.embedding_dim))) {
        return WARP_ERR_INVALID_ARG;
    }
    out_resolved_dim =
        (input.dimensions == 0U) ? static_cast<uint32_t>(cfg.embedding_dim) : input.dimensions;

    if (input.tokens.empty() ||
        input.tokens.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        return WARP_ERR_INVALID_ARG;
    }
    if (input.seq_offsets.size() < 2U) {
        return WARP_ERR_INVALID_ARG;
    }
    const size_t batch_size = input.seq_offsets.size() - 1U;
    if (batch_size > static_cast<size_t>(max_batch)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (input.seq_offsets.front() != 0U ||
        static_cast<size_t>(input.seq_offsets.back()) != input.tokens.size()) {
        return WARP_ERR_INVALID_ARG;
    }
    for (size_t s = 0U; s < batch_size; ++s) {
        const uint32_t beg = input.seq_offsets[s];
        const uint32_t end = input.seq_offsets[s + 1U];
        if (end <= beg || (end - beg) > max_context_tokens) {
            return WARP_ERR_INVALID_ARG;
        }
    }
    for (const int32_t tok : input.tokens) {
        if (tok < 0 || tok >= cfg.vocab_size) {
            return WARP_ERR_INVALID_ARG;
        }
    }

    if (input.media_spans.empty()) {
        return WARP_OK;
    }

    struct GlobalInterval {
        uint64_t beg = 0ULL;
        uint64_t end = 0ULL;
    };
    std::vector<GlobalInterval> intervals;
    intervals.reserve(input.media_spans.size());

    for (const core::EmbedMediaSpan& span : input.media_spans) {
        if (span.seq_index >= batch_size || span.token_count == 0U) {
            return WARP_ERR_INVALID_ARG;
        }
        const uint32_t seq_beg = input.seq_offsets[span.seq_index];
        const uint32_t seq_len = input.seq_offsets[span.seq_index + 1U] - seq_beg;
        uint64_t local_end = 0ULL;
        if (!checked_add(static_cast<uint64_t>(span.token_offset),
                         static_cast<uint64_t>(span.token_count), local_end) ||
            local_end > static_cast<uint64_t>(seq_len)) {
            return WARP_ERR_INVALID_ARG;
        }

        if (span.kind == WARP_MEDIA_IMAGE_RGB8) {
            if (weights.vision_mode() == WARP_VISION_MODE_DISABLED) {
                return WARP_ERR_UNSUPPORTED;
            }
            if (span.dim0 == 0U || span.dim1 == 0U || span.dim2 != 3U ||
                span.dim0 > static_cast<uint32_t>(std::numeric_limits<int>::max()) ||
                span.dim1 > static_cast<uint32_t>(std::numeric_limits<int>::max()) ||
                span.host_bytes.data() == nullptr) {
                return WARP_ERR_INVALID_ARG;
            }
            uint64_t pixels = 0ULL;
            uint64_t expected_bytes = 0ULL;
            if (!checked_mul(static_cast<uint64_t>(span.dim0), static_cast<uint64_t>(span.dim1),
                             pixels) ||
                !checked_mul(pixels, uint64_t{3}, expected_bytes) ||
                span.host_bytes.size() != static_cast<size_t>(expected_bytes)) {
                return WARP_ERR_INVALID_ARG;
            }
            const encoders::gemma4_vit::VisionImageInput img{
                .width = static_cast<int>(span.dim1),
                .height = static_cast<int>(span.dim0),
                .host_rgb8 = reinterpret_cast<const uint8_t*>(span.host_bytes.data()),
                .rgb8_bytes = span.host_bytes.size(),
            };
            int patches = 0;
            int soft_tokens = 0;
            if (const warp_status_t st = encoders::gemma4_vit::Gemma4ViTEmbed2::validate_images(
                    weights.vit_config(), std::span(&img, 1U), patches, soft_tokens);
                st != WARP_OK) {
                return st;
            }
            if (static_cast<uint32_t>(soft_tokens) != span.token_count) {
                return WARP_ERR_INVALID_ARG;
            }
        } else if (span.kind == WARP_MEDIA_AUDIO_MEL128) {
            if (weights.audio_mode() == WARP_AUDIO_MODE_DISABLED) {
                return WARP_ERR_UNSUPPORTED;
            }
            if (span.dim0 == 0U || span.dim1 != 128U || span.dim2 != sizeof(float) ||
                span.dim0 > static_cast<uint32_t>(std::numeric_limits<int>::max()) ||
                span.host_bytes.data() == nullptr ||
                (reinterpret_cast<uintptr_t>(span.host_bytes.data()) % alignof(float)) != 0U) {
                return WARP_ERR_INVALID_ARG;
            }
            uint64_t floats = 0ULL;
            uint64_t expected_bytes = 0ULL;
            if (!checked_mul(static_cast<uint64_t>(span.dim0), uint64_t{128}, floats) ||
                !checked_mul(floats, static_cast<uint64_t>(sizeof(float)), expected_bytes) ||
                span.host_bytes.size() != static_cast<size_t>(expected_bytes)) {
                return WARP_ERR_INVALID_ARG;
            }
            const encoders::usm_conformer::AudioMelClipInput clip{
                .mel_frames = static_cast<int>(span.dim0),
                .host_mel128 = reinterpret_cast<const float*>(span.host_bytes.data()),
                .mel128_floats = static_cast<size_t>(floats),
            };
            int mel_frames = 0;
            int soft_tokens = 0;
            if (const warp_status_t st = encoders::usm_conformer::UsmConformerAudio::validate_clips(
                    weights.audio_config(), std::span(&clip, 1U), mel_frames, soft_tokens);
                st != WARP_OK) {
                return st;
            }
            if (static_cast<uint32_t>(soft_tokens) != span.token_count) {
                return WARP_ERR_INVALID_ARG;
            }
        } else {
            return WARP_ERR_UNSUPPORTED;
        }

        const uint64_t g_beg =
            static_cast<uint64_t>(seq_beg) + static_cast<uint64_t>(span.token_offset);
        intervals.push_back(GlobalInterval{.beg = g_beg, .end = g_beg + span.token_count});
    }

    std::ranges::sort(intervals, [](const GlobalInterval& a, const GlobalInterval& b) noexcept {
        return a.beg < b.beg;
    });
    for (size_t i = 1U; i < intervals.size(); ++i) {
        if (intervals[i].beg < intervals[i - 1U].end) {
            return WARP_ERR_INVALID_ARG;
        }
    }
    return WARP_OK;
}

struct BackboneState {
    const EmbeddingGemma2Weights& w;
    ScratchArena& scratch;
    cudaStream_t stream = nullptr;

    int total_tokens = 0;
    int batch_size = 1;
    int resolved_dim = 768;

    const int32_t* d_tokens = nullptr;
    const int32_t* d_positions = nullptr;
    const int32_t* d_seq_offsets = nullptr;
    const int32_t* d_actual_seq_len = nullptr; // non-null only in B=1 CUDA Graph mode
    const int32_t* d_resolved_dim = nullptr;   // non-null only in B=1 CUDA Graph mode
    const attn::AttnNonPagedQTileDesc* d_tiles = nullptr;
    int num_tiles = 0;

    const __nv_bfloat16* d_vision_embeds = nullptr;
    const int32_t* d_vision_dst_idx = nullptr;
    int num_vision_tokens = 0;

    const __nv_bfloat16* d_audio_embeds = nullptr;
    const int32_t* d_audio_dst_idx = nullptr;
    int num_audio_tokens = 0;

    float* d_out_f32 = nullptr;
    EmbeddingGemma2DebugOptions debug_opts{};
    const EmbeddingGemma2TraceHooks* trace = nullptr;
};

[[nodiscard]] warp_status_t run_text_backbone_body(const BackboneState& st) noexcept {
    auto& rt = const_cast<core::PipelineBRuntime&>(st.w.runtime());
    const EmbeddingGemma2Config& cfg = st.w.config();
    const TextCublasLtKeys& keys = st.w.cublaslt_keys();
    const int t = st.total_tokens;
    const int h = cfg.hidden_size;
    const int h_ple = cfg.hidden_size_per_layer_input;
    const int ffn = cfg.intermediate_size;
    const int n_layers = cfg.num_hidden_layers;
    const float eps = cfg.norm.rms_norm_eps;
    const auto t_sz = static_cast<size_t>(t);
    const auto h_sz = static_cast<size_t>(h);
    const auto t_i64 = static_cast<int64_t>(t);

    __nv_bfloat16* d_h = nullptr;
    __nv_bfloat16* d_norm = nullptr;
    if (alloc_scratch(st.scratch, t_sz * h_sz, d_h) != WARP_OK ||
        alloc_scratch(st.scratch, t_sz * h_sz, d_norm) != WARP_OK) {
        return WARP_ERR_OUT_OF_MEMORY;
    }

    // Step 2: Scaled word embeddings + unscaled vision/audio scatter.
    if (const warp_status_t err = detail::launch_embgemma2_embed_gather_scale_bf16(
            st.w.embed_table(), st.d_tokens, d_h, t, h, cfg.vocab_size, cfg.norm.embed_scale,
            st.stream);
        err != WARP_OK) {
        return err;
    }
    if (st.num_vision_tokens > 0) {
        if (const warp_status_t err = detail::launch_embgemma2_scatter_media_bf16(
                st.d_vision_embeds, st.d_vision_dst_idx, d_h, st.num_vision_tokens, h, st.stream);
            err != WARP_OK) {
            return err;
        }
    }
    if (st.num_audio_tokens > 0) {
        if (const warp_status_t err = detail::launch_embgemma2_scatter_media_bf16(
                st.d_audio_embeds, st.d_audio_dst_idx, d_h, st.num_audio_tokens, h, st.stream);
            err != WARP_OK) {
            return err;
        }
    }
    if (st.trace != nullptr && st.trace->on_inputs_embeds) {
        st.trace->on_inputs_embeds(d_h, t, h, false, st.stream);
    }

    // Step 3: Projection-only PLE (upfront 1-shot when T <= 512 or tracing; per-layer otherwise).
    const bool trace_ple = (st.trace != nullptr && static_cast<bool>(st.trace->on_ple_all));
    const bool use_upfront_ple = (t <= kMaxUpfrontPleTokens) || trace_ple;

    __nv_bfloat16* d_ple_layers = nullptr;
    __nv_bfloat16* d_inputs_embeds = nullptr;
    if (use_upfront_ple) {
        const size_t ple_elems = static_cast<size_t>(n_layers) * t_sz * static_cast<size_t>(h_ple);
        if (const warp_status_t err = alloc_scratch(st.scratch, ple_elems, d_ple_layers);
            err != WARP_OK) {
            return err;
        }
        const ScratchMarkGuard ple_mg(st.scratch);
        __nv_bfloat16* d_ple_raw = nullptr;
        if (const warp_status_t err = alloc_scratch(st.scratch, ple_elems, d_ple_raw);
            err != WARP_OK) {
            return err;
        }
        if (const warp_status_t err = exec_bf16_gemm(
                rt, keys, static_cast<uint64_t>(n_layers * h_ple), static_cast<uint64_t>(h),
                st.w.ple_model_proj_w(), d_h, d_ple_raw, t_i64, st.stream);
            err != WARP_OK) {
            return err;
        }
        if (trace_ple) {
            if (const warp_status_t err = detail::launch_embgemma2_ple_scale_rmsnorm_bf16(
                    d_ple_raw, st.w.ple_proj_norm_w(), d_ple_layers, t, n_layers, h_ple,
                    cfg.norm.ple_proj_scale, eps, false, st.stream);
                err != WARP_OK) {
                return err;
            }
            st.trace->on_ple_all(d_ple_layers, t, n_layers * h_ple, false, st.stream);
        }
        if (const warp_status_t err = detail::launch_embgemma2_ple_scale_rmsnorm_bf16(
                d_ple_raw, st.w.ple_proj_norm_w(), d_ple_layers, t, n_layers, h_ple,
                cfg.norm.ple_proj_scale, eps, true, st.stream);
            err != WARP_OK) {
            return err;
        }
    } else {
        if (const warp_status_t err = alloc_scratch(st.scratch, t_sz * h_sz, d_inputs_embeds);
            err != WARP_OK) {
            return err;
        }
        if (const cudaError_t cp_err =
                cudaMemcpyAsync(d_inputs_embeds, d_h, t_sz * h_sz * sizeof(__nv_bfloat16),
                                cudaMemcpyDeviceToDevice, st.stream);
            cp_err != cudaSuccess) {
            return cuda_to_warp(cp_err);
        }
    }

    // Step 4: 24 Bidirectional Encoder Layers.
    const auto& layers = st.w.layers();
    if (const warp_status_t err = detail::launch_embgemma2_rmsnorm_bf16(
            d_h, layers[0].input_layernorm_w, d_norm, t, h, eps, st.stream);
        err != WARP_OK) {
        return err;
    }

    for (int l = 0; l < n_layers; ++l) {
        const TextLayerWeights& lw = layers[static_cast<size_t>(l)];
        const int q_dim = cfg.attn.num_attention_heads * lw.head_dim;
        const int kv_dim = lw.num_kv_heads * lw.head_dim;
        const int qkv_dim = q_dim + (2 * kv_dim);

        // 4a. Bidirectional Self-Attention (SWA W=512 HD=256 or Global Split-D HD=512).
        {
            const ScratchMarkGuard attn_mg(st.scratch);
            __nv_bfloat16* d_qkv = nullptr;
            __nv_bfloat16* d_q = nullptr;
            __nv_bfloat16* d_k = nullptr;
            __nv_bfloat16* d_v = nullptr;
            if (alloc_scratch(st.scratch, t_sz * static_cast<size_t>(qkv_dim), d_qkv) != WARP_OK ||
                alloc_scratch(st.scratch, t_sz * static_cast<size_t>(q_dim), d_q) != WARP_OK ||
                alloc_scratch(st.scratch, t_sz * static_cast<size_t>(kv_dim), d_k) != WARP_OK ||
                alloc_scratch(st.scratch, t_sz * static_cast<size_t>(kv_dim), d_v) != WARP_OK) {
                return WARP_ERR_OUT_OF_MEMORY;
            }

            if (const warp_status_t err = exec_text_linear(rt, keys, lw.qkv_proj, d_norm, d_qkv,
                                                           t_i64, st.scratch, st.stream);
                err != WARP_OK) {
                return err;
            }

            const attn::AttnNonPagedQkvNormRopeParams prep_p{
                .d_qkv = d_qkv,
                .d_q_norm_w = lw.q_norm_w,
                .d_k_norm_w = lw.k_norm_w,
                .d_positions = st.d_positions,
                .d_q = d_q,
                .d_k = d_k,
                .d_v = d_v,
                .total_tokens = t,
                .n_head = cfg.attn.num_attention_heads,
                .n_kv = lw.num_kv_heads,
                .head_dim = lw.head_dim,
                .rope_theta = lw.is_global ? cfg.attn.global_rope_theta : cfg.attn.swa_rope_theta,
                .eps = eps,
            };
            if (const warp_status_t err = attn::attn_qkv_norm_rope_nonpaged_bf16(prep_p, st.stream);
                err != WARP_OK) {
                return err;
            }

            // d_qkv is dead after QKV split -> reuse as d_attn_out (q_dim <= qkv_dim).
            __nv_bfloat16* const d_attn_out = d_qkv;
            const attn::AttnNonPagedParams attn_p{
                .q = d_q,
                .k = d_k,
                .v = d_v,
                .out = d_attn_out,
                .total_q = t,
                .total_k = t,
                .d_tiles = st.d_tiles,
                .num_q_tiles = st.num_tiles,
                .cfg = lw.is_global ? st.w.global_attn_cfg() : st.w.swa_attn_cfg(),
                .unpadded_head_dim = 0,
                .tile_offset = 0,
                .window_size = lw.is_global ? 0 : cfg.attn.sliding_window,
            };
            if (const warp_status_t err = attn::attn_nonpaged_bf16(attn_p, st.stream);
                err != WARP_OK) {
                return err;
            }

            // In CUDA Graph mode, dynamic per-tensor FP8 amax reduces across all bucket_m rows,
            // so zero padded rows [actual_seq_len, bucket_m) before FP8 o_proj. For BF16/MXFP8,
            // d_attn_out aliases d_qkv (initialized across all bucket_m rows by qkv_proj) and
            // padded rows never affect valid rows [0, actual_seq_len) in o_proj or MeanPool.
            if (st.d_actual_seq_len != nullptr && lw.o_proj.precision == CublasLtPrecision::FP8) {
                if (const warp_status_t err = detail::launch_embgemma2_zero_tail_rows_bf16(
                        d_attn_out, st.d_actual_seq_len, t, q_dim, st.stream);
                    err != WARP_OK) {
                    return err;
                }
            }

            // d_q is dead after attention -> reuse as d_o_out (q_dim >= 512).
            __nv_bfloat16* const d_o_out = d_q;
            if (const warp_status_t err = exec_text_linear(rt, keys, lw.o_proj, d_attn_out, d_o_out,
                                                           t_i64, st.scratch, st.stream);
                err != WARP_OK) {
                return err;
            }

            if (const warp_status_t err = detail::launch_embgemma2_post_norm_res_prenorm_bf16(
                    d_h, d_o_out, lw.post_attention_layernorm_w, lw.pre_feedforward_layernorm_w,
                    d_norm, t, h, eps, st.stream);
                err != WARP_OK) {
                return err;
            }
        }

        // 4b. GeGLU MLP sub-block.
        {
            const ScratchMarkGuard mlp_mg(st.scratch);
            __nv_bfloat16* d_ffn_act = nullptr;
            if (const warp_status_t err =
                    alloc_scratch(st.scratch, t_sz * static_cast<size_t>(ffn), d_ffn_act);
                err != WARP_OK) {
                return err;
            }

            __nv_bfloat16* d_down_out = nullptr;
            if (lw.has_fused_gate_up) {
                __nv_bfloat16* d_gu = nullptr;
                if (const warp_status_t err =
                        alloc_scratch(st.scratch, t_sz * static_cast<size_t>(2 * ffn), d_gu);
                    err != WARP_OK) {
                    return err;
                }
                if (const warp_status_t err = exec_text_linear(rt, keys, lw.gate_up_proj, d_norm,
                                                               d_gu, t_i64, st.scratch, st.stream);
                    err != WARP_OK) {
                    return err;
                }
                if (const warp_status_t err = detail::launch_embgemma2_geglu_tanh_bf16(
                        d_gu, d_gu + ffn, d_ffn_act, t, ffn, 2 * ffn, st.stream);
                    err != WARP_OK) {
                    return err;
                }
                d_down_out = d_gu;
            } else {
                __nv_bfloat16* d_gate = nullptr;
                __nv_bfloat16* d_up = nullptr;
                if (alloc_scratch(st.scratch, t_sz * static_cast<size_t>(ffn), d_gate) != WARP_OK ||
                    alloc_scratch(st.scratch, t_sz * static_cast<size_t>(ffn), d_up) != WARP_OK) {
                    return WARP_ERR_OUT_OF_MEMORY;
                }
                if (const warp_status_t err = exec_text_linear(
                        rt, keys, lw.gate_proj, d_norm, d_gate, t_i64, st.scratch, st.stream);
                    err != WARP_OK) {
                    return err;
                }
                if (const warp_status_t err = exec_text_linear(rt, keys, lw.up_proj, d_norm, d_up,
                                                               t_i64, st.scratch, st.stream);
                    err != WARP_OK) {
                    return err;
                }
                if (const warp_status_t err = detail::launch_embgemma2_geglu_tanh_bf16(
                        d_gate, d_up, d_ffn_act, t, ffn, ffn, st.stream);
                    err != WARP_OK) {
                    return err;
                }
                d_down_out = d_gate;
            }

            if (const warp_status_t err = exec_text_linear(
                    rt, keys, lw.down_proj, d_ffn_act, d_down_out, t_i64, st.scratch, st.stream);
                err != WARP_OK) {
                return err;
            }
            if (const warp_status_t err = detail::launch_embgemma2_post_norm_res_prenorm_bf16(
                    d_h, d_down_out, lw.post_feedforward_layernorm_w, nullptr, nullptr, t, h, eps,
                    st.stream);
                err != WARP_OK) {
                return err;
            }
        }

        // 4c. PLE Block + layer_scalar + next input_layernorm (or final_norm at layer 23).
        {
            const ScratchMarkGuard ple_blk_mg(st.scratch);
            const __nv_bfloat16* d_ple_l = nullptr;
            if (use_upfront_ple) {
                d_ple_l =
                    d_ple_layers + (static_cast<size_t>(l) * t_sz * static_cast<size_t>(h_ple));
            } else {
                __nv_bfloat16* d_ple_tmp = nullptr;
                if (const warp_status_t err =
                        alloc_scratch(st.scratch, t_sz * static_cast<size_t>(h_ple), d_ple_tmp);
                    err != WARP_OK) {
                    return err;
                }
                const size_t slice_bytes =
                    static_cast<size_t>(h_ple) * h_sz * sizeof(__nv_bfloat16);
                const std::byte* const w_ple_l =
                    st.w.ple_model_proj_w() + (static_cast<size_t>(l) * slice_bytes);
                if (const warp_status_t err = exec_bf16_gemm(
                        rt, keys, static_cast<uint64_t>(h_ple), static_cast<uint64_t>(h), w_ple_l,
                        d_inputs_embeds, d_ple_tmp, t_i64, st.stream);
                    err != WARP_OK) {
                    return err;
                }
                if (const warp_status_t err = detail::launch_embgemma2_ple_scale_rmsnorm_bf16(
                        d_ple_tmp, st.w.ple_proj_norm_w(), d_ple_tmp, t, 1, h_ple,
                        cfg.norm.ple_proj_scale, eps, false, st.stream);
                    err != WARP_OK) {
                    return err;
                }
                d_ple_l = d_ple_tmp;
            }

            __nv_bfloat16* d_ple_buf = nullptr;
            __nv_bfloat16* d_ple_mid = nullptr;
            if (alloc_scratch(st.scratch, t_sz * h_sz, d_ple_buf) != WARP_OK ||
                alloc_scratch(st.scratch, t_sz * h_sz, d_ple_mid) != WARP_OK) {
                return WARP_ERR_OUT_OF_MEMORY;
            }

            if (const warp_status_t err =
                    exec_bf16_gemm(rt, keys, static_cast<uint64_t>(h_ple), static_cast<uint64_t>(h),
                                   lw.ple_input_gate_w, d_h, d_ple_buf, t_i64, st.stream);
                err != WARP_OK) {
                return err;
            }
            if (const warp_status_t err = detail::launch_embgemma2_gelu_tanh_mul_bf16(
                    d_ple_buf, d_ple_l, d_ple_mid, t, h_ple, st.stream);
                err != WARP_OK) {
                return err;
            }
            if (const warp_status_t err =
                    exec_bf16_gemm(rt, keys, static_cast<uint64_t>(h), static_cast<uint64_t>(h_ple),
                                   lw.ple_projection_w, d_ple_mid, d_ple_buf, t_i64, st.stream);
                err != WARP_OK) {
                return err;
            }

            const __nv_bfloat16* const next_norm_w =
                ((l + 1) < n_layers) ? layers[static_cast<size_t>(l + 1)].input_layernorm_w
                                     : st.w.final_norm_w();
            if (!st.debug_opts.unfused_ple_ablation) {
                if (const warp_status_t err =
                        detail::launch_embgemma2_ple_postnorm_res_scale_prenorm_bf16(
                            d_h, d_ple_buf, lw.post_ple_norm_w, lw.layer_scalar, next_norm_w,
                            d_norm, t, h, eps, st.stream);
                    err != WARP_OK) {
                    return err;
                }
            } else {
                if (const warp_status_t err = detail::launch_embgemma2_rmsnorm_bf16(
                        d_ple_buf, lw.post_ple_norm_w, d_ple_mid, t, h, eps, st.stream);
                    err != WARP_OK) {
                    return err;
                }
                if (const warp_status_t err =
                        detail::launch_embgemma2_residual_add_bf16(d_h, d_ple_mid, t, h, st.stream);
                    err != WARP_OK) {
                    return err;
                }
                if (const warp_status_t err = detail::launch_embgemma2_scale_scalar_bf16(
                        d_h, lw.layer_scalar, t, h, st.stream);
                    err != WARP_OK) {
                    return err;
                }
                if (const warp_status_t err = detail::launch_embgemma2_rmsnorm_bf16(
                        d_h, next_norm_w, d_norm, t, h, eps, st.stream);
                    err != WARP_OK) {
                    return err;
                }
            }
        }

        if (st.trace != nullptr && st.trace->on_layer_out) {
            st.trace->on_layer_out(l, d_h, t, h, false, st.stream);
        }
    }

    // Step 5: Final Norm (already in d_norm) + Pooling + embedding_projection + MRL + FP32 L2 norm.
    if (st.trace != nullptr && st.trace->on_final_norm) {
        st.trace->on_final_norm(d_norm, t, h, false, st.stream);
    }

    const ScratchMarkGuard tail_mg(st.scratch);
    if (!st.debug_opts.uncommuted_pool_ablation) {
        const int proj_out_dim =
            (st.d_resolved_dim != nullptr) ? cfg.embedding_dim : st.resolved_dim;
        float* d_pooled_f32 = nullptr;
        float* d_proj_f32 = nullptr;
        if (alloc_scratch(st.scratch, static_cast<size_t>(st.batch_size) * h_sz, d_pooled_f32) !=
                WARP_OK ||
            alloc_scratch(st.scratch,
                          static_cast<size_t>(st.batch_size) * static_cast<size_t>(proj_out_dim),
                          d_proj_f32) != WARP_OK) {
            return WARP_ERR_OUT_OF_MEMORY;
        }
        if (const warp_status_t err = detail::launch_embgemma2_mean_pool_f32(
                d_norm, st.d_seq_offsets, st.d_actual_seq_len, d_pooled_f32, st.batch_size, h,
                st.stream);
            err != WARP_OK) {
            return err;
        }
        if (const warp_status_t err = detail::launch_embgemma2_proj_f32_bf16w(
                d_pooled_f32, st.w.embedding_proj_w(), d_proj_f32, st.batch_size, h, proj_out_dim,
                st.stream);
            err != WARP_OK) {
            return err;
        }
        return detail::launch_embgemma2_mrl_l2norm_f32(d_proj_f32, st.d_out_f32, st.batch_size,
                                                       proj_out_dim, st.resolved_dim,
                                                       st.d_resolved_dim, st.stream);
    }

    // Uncommuted Gate A3 ablation: Linear(512 -> 768) -> MeanPool -> MRL[:dim] -> FP32 L2 norm.
    __nv_bfloat16* d_proj_bf16 = nullptr;
    if (const warp_status_t err =
            alloc_scratch(st.scratch, t_sz * static_cast<size_t>(cfg.embedding_dim), d_proj_bf16);
        err != WARP_OK) {
        return err;
    }
    if (const warp_status_t err = exec_bf16_gemm(
            rt, keys, static_cast<uint64_t>(cfg.embedding_dim), static_cast<uint64_t>(h),
            reinterpret_cast<const std::byte*>(st.w.embedding_proj_w()), d_norm, d_proj_bf16, t_i64,
            st.stream);
        err != WARP_OK) {
        return err;
    }
    if (st.trace != nullptr && st.trace->on_projected_tokens) {
        st.trace->on_projected_tokens(d_proj_bf16, t, cfg.embedding_dim, false, st.stream);
    }
    return detail::launch_embgemma2_mean_pool_mrl_l2norm_bf16_to_f32(
        d_proj_bf16, st.d_seq_offsets, st.d_out_f32, st.batch_size, cfg.embedding_dim,
        st.resolved_dim, st.stream);
}

} // namespace

EmbeddingGemma2Runner::~EmbeddingGemma2Runner() noexcept {
    if (weights_) {
        core::PipelineBRuntime& rt = weights_->runtime();
        if (rt.compute_stream() != nullptr) {
            (void)cudaStreamSynchronize(rt.compute_stream());
        }
        if (rt.copy_stream() != nullptr) {
            (void)cudaStreamSynchronize(rt.copy_stream());
        }
    }
    clear_graph_cache();
}

Result<std::unique_ptr<EmbeddingGemma2Runner>>
EmbeddingGemma2Runner::create(const EmbeddingGemma2Options& options) {
    auto weights_res = EmbeddingGemma2Weights::load(options);
    if (!weights_res.ok()) {
        return Result<std::unique_ptr<EmbeddingGemma2Runner>>::failure(
            std::move(weights_res.error));
    }

    auto runner = std::make_unique<EmbeddingGemma2Runner>(
        PrivateTag{}, std::move(*weights_res.value), options.max_context_tokens, options.max_batch,
        options.disable_cuda_graphs);
    core::PipelineBRuntime& rt = runner->weights_->runtime();

    const size_t io_bytes = graph_io_total_bytes(runner->weights_->config().embedding_dim);
    auto dev_alloc = ScopedPersistentScratch::allocate(rt.local_act_scratch(), io_bytes, kAlign256);
    if (!dev_alloc.ok()) {
        return Result<std::unique_ptr<EmbeddingGemma2Runner>>::failure(
            std::format("failed to allocate persistent graph I/O scratch ({} B): {}", io_bytes,
                        dev_alloc.error));
    }
    runner->graph_io_dev_ = std::move(*dev_alloc.value);

    auto pin_res = PinnedWarpArena::allocate_unregistered(io_bytes);
    if (!pin_res.ok()) {
        return Result<std::unique_ptr<EmbeddingGemma2Runner>>::failure(std::format(
            "failed to allocate pinned graph I/O staging ({} B): {}", io_bytes, pin_res.error));
    }
    if (auto reg_res = pin_res.value->register_with_cuda(HostRegisterMode::Portable);
        !reg_res.ok()) {
        return Result<std::unique_ptr<EmbeddingGemma2Runner>>::failure(std::format(
            "failed to register pinned graph I/O staging with CUDA: {}", reg_res.error));
    }
    runner->graph_io_pinned_ = std::move(*pin_res.value);

    return Result<std::unique_ptr<EmbeddingGemma2Runner>>::success(std::move(runner));
}

core::EmbedModelSpec EmbeddingGemma2Runner::spec() const noexcept {
    core::EmbedModelSpec s = weights_->spec();
    s.max_context_tokens = max_context_tokens_;
    s.max_batch = max_batch_;
    s.pinned_ram_bytes += static_cast<uint64_t>(graph_io_pinned_.mapped_size());
    return s;
}

std::vector<VirtualArena*> EmbeddingGemma2Runner::weight_arenas() {
    return weights_ ? weights_->weight_arenas() : std::vector<VirtualArena*>{};
}

warp_status_t EmbeddingGemma2Runner::on_before_park() {
    clear_graph_cache();
    return WARP_OK;
}

void EmbeddingGemma2Runner::on_weights_parked() noexcept {
    weights_parked_ = true;
}

warp_status_t EmbeddingGemma2Runner::on_weights_reactivated() noexcept {
    weights_parked_ = false;
    return WARP_OK;
}

void EmbeddingGemma2Runner::clear_graph_cache() noexcept {
    if (!weights_) {
        graph_cache_.clear();
        return;
    }
    core::PipelineBRuntime& rt = weights_->runtime();
    if (rt.compute_stream() != nullptr) {
        (void)cudaStreamSynchronize(rt.compute_stream());
    }
    for (auto& [bucket, entry] : graph_cache_) {
        (void)bucket;
        if (entry.exec != nullptr) {
            (void)cudaGraphExecDestroy(entry.exec);
            entry.exec = nullptr;
        }
        if (entry.graph != nullptr) {
            (void)cudaGraphDestroy(entry.graph);
            entry.graph = nullptr;
        }
        if (entry.budget_reserved) {
            (void)rt.graphs_budget().release(kEstimatedBytesPerGraph);
            entry.budget_reserved = false;
        }
    }
    graph_cache_.clear();
}

uint64_t EmbeddingGemma2Runner::graphs_reserved_bytes() const noexcept {
    uint64_t total = 0ULL;
    for (const auto& [bucket, entry] : graph_cache_) {
        (void)bucket;
        if (entry.budget_reserved) {
            total += kEstimatedBytesPerGraph;
        }
    }
    return total;
}

uint64_t EmbeddingGemma2Runner::persistent_scratch_bytes() const noexcept {
    const uint64_t w_bytes = weights_ ? weights_->persistent_scratch_bytes() : 0ULL;
    return w_bytes + static_cast<uint64_t>(graph_io_dev_.size_bytes());
}

warp_status_t EmbeddingGemma2Runner::reconfigure(uint32_t max_context_tokens, uint32_t max_batch,
                                                 bool enable_cuda_graphs) {
    if (!weights_) {
        return WARP_ERR_INTERNAL;
    }
    if (max_context_tokens == 0U ||
        max_context_tokens > static_cast<uint32_t>(weights_->config().max_position_embeddings) ||
        max_batch == 0U) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!enable_cuda_graphs) {
        clear_graph_cache();
    }
    max_context_tokens_ = max_context_tokens;
    max_batch_ = max_batch;
    enable_cuda_graphs_ = enable_cuda_graphs;
    return WARP_OK;
}

warp_status_t EmbeddingGemma2Runner::run_embed(const core::EmbedRunInput& input,
                                               std::vector<float>& out_embeddings,
                                               core::EmbedRunTelemetry* out_telemetry) noexcept {
    return run_embed_ext(input, out_embeddings, out_telemetry, {}, nullptr);
}

warp_status_t EmbeddingGemma2Runner::run_embed_ext(
    const core::EmbedRunInput& input, std::vector<float>& out_embeddings,
    core::EmbedRunTelemetry* out_telemetry, const EmbeddingGemma2DebugOptions& debug_opts,
    const EmbeddingGemma2TraceHooks* trace) noexcept {
    if (out_telemetry != nullptr) {
        *out_telemetry = core::EmbedRunTelemetry{};
    }
    if (!weights_) {
        return WARP_ERR_INTERNAL;
    }
    if (weights_parked_) {
        return WARP_ERR_BUSY;
    }

    uint32_t resolved_dim = 0U;
    if (const warp_status_t val_st =
            validate_embed_input(input, *weights_, max_context_tokens_, max_batch_, resolved_dim);
        val_st != WARP_OK) {
        return val_st;
    }

    core::PipelineBRuntime& rt = weights_->runtime();
    if (const cudaError_t dev_err = cudaSetDevice(rt.device_index()); dev_err != cudaSuccess) {
        return cuda_to_warp(dev_err);
    }

    try {
        const auto total_t = static_cast<int>(input.tokens.size());
        const bool can_graph = enable_cuda_graphs_ && !debug_opts.force_eager &&
                               !debug_opts.unfused_ple_ablation &&
                               !debug_opts.uncommuted_pool_ablation && trace == nullptr &&
                               input.seq_offsets.size() == 2U && input.media_spans.empty() &&
                               total_t <= kMaxGraphBucketM;
        if (can_graph) {
            const int bucket_m = select_short_bucket(total_t);
            if (bucket_m > 0) {
                const warp_status_t st = run_short_bucket_graph(input, bucket_m, resolved_dim,
                                                                out_embeddings, out_telemetry);
                if (st == WARP_OK) {
                    return WARP_OK;
                }
                if (st != WARP_REFUSED_CAPACITY) {
                    return st;
                }
            }
        }
        return run_eager(input, resolved_dim, out_embeddings, out_telemetry, debug_opts, trace);
    } catch (const std::bad_alloc&) {
        rt.local_act_scratch().reset_all();
        return WARP_ERR_OUT_OF_MEMORY;
    } catch (...) {
        rt.local_act_scratch().reset_all();
        return WARP_ERR_INTERNAL;
    }
}

warp_status_t
EmbeddingGemma2Runner::capture_short_bucket_graph(int bucket_m,
                                                  CapturedBucketGraph& out_graph) noexcept {
    core::PipelineBRuntime& rt = weights_->runtime();
    ScratchArena& scratch = rt.local_act_scratch();
    const cudaStream_t stream = rt.compute_stream();

    if (rt.graphs_budget().try_reserve(kEstimatedBytesPerGraph) != WARP_OK) {
        return WARP_REFUSED_CAPACITY;
    }
    out_graph.budget_reserved = true;
    out_graph.bucket_m = bucket_m;
    out_graph.num_tiles = (bucket_m + attn::kAttnNonPagedHd256Br - 1) / attn::kAttnNonPagedHd256Br;

    auto release_budget = [&]() noexcept {
        if (out_graph.budget_reserved) {
            (void)rt.graphs_budget().release(kEstimatedBytesPerGraph);
            out_graph.budget_reserved = false;
        }
    };

    const auto exec_guard = rt.quiescer().acquire_execution_guard();
    const ScratchResetGuard rg{&scratch};
    StreamSyncGuard sync_guard(stream);
    scratch.reset_all();

    auto* const d_meta = reinterpret_cast<ShortGraphMetaPacket*>(graph_io_dev_.va());
    auto* const d_out_f32 = reinterpret_cast<float*>(graph_io_dev_.va() + graph_out_offset_bytes());

    ShortGraphMetaPacket init_meta{};
    for (int i = 0; i < bucket_m; ++i) {
        init_meta.tokens[i] = 0;
        init_meta.positions[i] = i;
    }
    init_meta.actual_seq_len = bucket_m;
    init_meta.resolved_dim = weights_->config().embedding_dim;
    int ti = 0;
    for (int q = 0; q < bucket_m; q += attn::kAttnNonPagedHd256Br) {
        init_meta.tiles[ti++] = attn::AttnNonPagedQTileDesc{
            .q_row_start = q,
            .q_row_count = std::min(attn::kAttnNonPagedHd256Br, bucket_m - q),
            .span0_k_beg = 0,
            .span0_k_end = bucket_m,
        };
    }

    if (cudaMemcpyAsync(d_meta, &init_meta, sizeof(ShortGraphMetaPacket), cudaMemcpyHostToDevice,
                        stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
        release_budget();
        return WARP_ERR_CUDA;
    }

    const BackboneState bb{
        .w = *weights_,
        .scratch = scratch,
        .stream = stream,
        .total_tokens = bucket_m,
        .batch_size = 1,
        .resolved_dim = weights_->config().embedding_dim,
        .d_tokens = d_meta->tokens,
        .d_positions = d_meta->positions,
        .d_seq_offsets = nullptr,
        .d_actual_seq_len = &d_meta->actual_seq_len,
        .d_resolved_dim = &d_meta->resolved_dim,
        .d_tiles = d_meta->tiles,
        .num_tiles = out_graph.num_tiles,
        .d_out_f32 = d_out_f32,
        .debug_opts = {},
        .trace = nullptr,
    };

    if (const cudaError_t beg_err =
            cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
        beg_err != cudaSuccess) {
        release_budget();
        return cuda_to_warp(beg_err);
    }

    warp_status_t cap_st = WARP_OK;
    {
        const PdlScope pdl;
        cap_st = run_text_backbone_body(bb);
    }
    const cudaError_t end_err = cudaStreamEndCapture(stream, &out_graph.graph);
    if (cap_st != WARP_OK || end_err != cudaSuccess || out_graph.graph == nullptr) {
        if (out_graph.graph != nullptr) {
            (void)cudaGraphDestroy(out_graph.graph);
            out_graph.graph = nullptr;
        }
        release_budget();
        return (cap_st != WARP_OK) ? cap_st : cuda_to_warp(end_err);
    }

    if (const cudaError_t inst_err = cudaGraphInstantiate(&out_graph.exec, out_graph.graph, 0ULL);
        inst_err != cudaSuccess) {
        (void)cudaGraphDestroy(out_graph.graph);
        out_graph.graph = nullptr;
        release_budget();
        return cuda_to_warp(inst_err);
    }

    sync_guard.dismiss();
    return WARP_OK;
}

warp_status_t EmbeddingGemma2Runner::run_short_bucket_graph(
    const core::EmbedRunInput& input, int bucket_m, uint32_t resolved_dim,
    std::vector<float>& out_embeddings, core::EmbedRunTelemetry* telemetry) noexcept {
    auto it = graph_cache_.find(bucket_m);
    if (it == graph_cache_.end()) {
        CapturedBucketGraph fresh{};
        const warp_status_t st = capture_short_bucket_graph(bucket_m, fresh);
        if (st != WARP_OK) {
            return st;
        }
        it = graph_cache_.emplace(bucket_m, fresh).first;
    }
    const CapturedBucketGraph& cg = it->second;

    core::PipelineBRuntime& rt = weights_->runtime();
    ScratchArena& scratch = rt.local_act_scratch();
    const cudaStream_t stream = rt.compute_stream();
    const int total_t = static_cast<int>(input.tokens.size());

    auto* const h_meta = reinterpret_cast<ShortGraphMetaPacket*>(graph_io_pinned_.data());
    for (int i = 0; i < total_t; ++i) {
        h_meta->tokens[i] = input.tokens[static_cast<size_t>(i)];
        h_meta->positions[i] = i;
    }
    for (int i = total_t; i < bucket_m; ++i) {
        h_meta->tokens[i] = -1;
        h_meta->positions[i] = 0;
    }
    h_meta->actual_seq_len = total_t;
    h_meta->resolved_dim = static_cast<int32_t>(resolved_dim);

    int ti = 0;
    for (int q = 0; q < total_t; q += attn::kAttnNonPagedHd256Br) {
        h_meta->tiles[ti++] = attn::AttnNonPagedQTileDesc{
            .q_row_start = q,
            .q_row_count = std::min(attn::kAttnNonPagedHd256Br, total_t - q),
            .span0_k_beg = 0,
            .span0_k_end = total_t,
        };
    }
    while (ti < cg.num_tiles) {
        h_meta->tiles[ti++] = attn::AttnNonPagedQTileDesc{
            .q_row_start = -1,
            .q_row_count = 0,
            .span0_k_beg = 0,
            .span0_k_end = 0,
        };
    }

    auto* const d_meta = reinterpret_cast<void*>(graph_io_dev_.va());
    auto* const d_out_f32 =
        reinterpret_cast<const float*>(graph_io_dev_.va() + graph_out_offset_bytes());
    auto* const h_out_pin =
        reinterpret_cast<float*>(graph_io_pinned_.data() + graph_out_offset_bytes());

    {
        const auto exec_guard = rt.quiescer().acquire_execution_guard();
        const ScratchResetGuard rg{&scratch};
        StreamSyncGuard sync_guard(stream);
        scratch.reset_all();

        if (const cudaError_t err = cudaMemcpyAsync(d_meta, h_meta, sizeof(ShortGraphMetaPacket),
                                                    cudaMemcpyHostToDevice, stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
        if (const cudaError_t err = cudaGraphLaunch(cg.exec, stream); err != cudaSuccess) {
            return cuda_to_warp(err);
        }
        if (const cudaError_t err = cudaMemcpyAsync(
                h_out_pin, d_out_f32, static_cast<size_t>(resolved_dim) * sizeof(float),
                cudaMemcpyDeviceToHost, stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
        if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
            return cuda_to_warp(err);
        }
        sync_guard.dismiss();
    }

    out_embeddings.resize(static_cast<size_t>(resolved_dim));
    std::memcpy(out_embeddings.data(), h_out_pin,
                static_cast<size_t>(resolved_dim) * sizeof(float));
    if (telemetry != nullptr) {
        telemetry->graph_launches += 1ULL;
    }
    return WARP_OK;
}

warp_status_t EmbeddingGemma2Runner::run_eager(const core::EmbedRunInput& input,
                                               uint32_t resolved_dim,
                                               std::vector<float>& out_embeddings,
                                               core::EmbedRunTelemetry* telemetry,
                                               const EmbeddingGemma2DebugOptions& debug_opts,
                                               const EmbeddingGemma2TraceHooks* trace) noexcept {
    core::PipelineBRuntime& rt = weights_->runtime();
    ScratchArena& scratch = rt.local_act_scratch();
    const cudaStream_t stream = rt.compute_stream();
    const EmbeddingGemma2Config& cfg = weights_->config();

    const size_t total_batch = input.seq_offsets.size() - 1U;
    out_embeddings.resize(total_batch * static_cast<size_t>(resolved_dim));

    size_t seq_start = 0U;
    while (seq_start < total_batch) {
        size_t seq_end = seq_start + 1U;
        uint32_t mb_tokens = input.seq_offsets[seq_end] - input.seq_offsets[seq_start];
        while (seq_end < total_batch) {
            const uint32_t next_len = input.seq_offsets[seq_end + 1U] - input.seq_offsets[seq_end];
            if (mb_tokens + next_len > static_cast<uint32_t>(kMaxMicroBatchTokens)) {
                break;
            }
            mb_tokens += next_len;
            ++seq_end;
        }

        const size_t mb_batch = seq_end - seq_start;
        const uint32_t tok_base = input.seq_offsets[seq_start];
        const auto mb_t = static_cast<int>(mb_tokens);

        // Collect multimodal spans belonging to this micro-batch.
        std::vector<encoders::gemma4_vit::VisionImageInput> vis_imgs;
        std::vector<int32_t> h_vis_dst_idx;
        std::vector<encoders::usm_conformer::AudioMelClipInput> aud_clips;
        std::vector<int32_t> h_aud_dst_idx;

        for (const core::EmbedMediaSpan& span : input.media_spans) {
            if (span.seq_index < seq_start || span.seq_index >= seq_end) {
                continue;
            }
            const uint32_t mb_tok_off =
                (input.seq_offsets[span.seq_index] - tok_base) + span.token_offset;
            if (span.kind == WARP_MEDIA_IMAGE_RGB8) {
                vis_imgs.push_back(encoders::gemma4_vit::VisionImageInput{
                    .width = static_cast<int>(span.dim1),
                    .height = static_cast<int>(span.dim0),
                    .host_rgb8 = reinterpret_cast<const uint8_t*>(span.host_bytes.data()),
                    .rgb8_bytes = span.host_bytes.size(),
                });
                h_vis_dst_idx.reserve(h_vis_dst_idx.size() + span.token_count);
                for (uint32_t i = 0U; i < span.token_count; ++i) {
                    h_vis_dst_idx.push_back(static_cast<int32_t>(mb_tok_off + i));
                }
            } else if (span.kind == WARP_MEDIA_AUDIO_MEL128) {
                aud_clips.push_back(encoders::usm_conformer::AudioMelClipInput{
                    .mel_frames = static_cast<int>(span.dim0),
                    .host_mel128 = reinterpret_cast<const float*>(span.host_bytes.data()),
                    .mel128_floats = static_cast<size_t>(span.dim0) * 128U,
                });
                h_aud_dst_idx.reserve(h_aud_dst_idx.size() + span.token_count);
                for (uint32_t i = 0U; i < span.token_count; ++i) {
                    h_aud_dst_idx.push_back(static_cast<int32_t>(mb_tok_off + i));
                }
            }
        }

        const ScratchResetGuard rg{&scratch};
        scratch.reset_all();

        // Step 1: Optional Multimodal Vision / Audio encoding. Both encoders internally acquire
        // ScopedEncoderBorrow first, then hold StreamQuiescer::ExecutionGuard across all GPU
        // launches and stream synchronization before releasing the borrow.
        __nv_bfloat16* d_vis_embeds = nullptr;
        if (!vis_imgs.empty()) {
            if (const warp_status_t st = alloc_scratch(
                    scratch, h_vis_dst_idx.size() * static_cast<size_t>(cfg.hidden_size),
                    d_vis_embeds);
                st != WARP_OK) {
                return st;
            }
            const auto t0 = std::chrono::steady_clock::now();
            encoders::gemma4_vit::Gemma4ViTRunStats vstats{};
            const warp_status_t vst = encoders::gemma4_vit::Gemma4ViTEmbed2::encode(
                weights_->vit_config(), weights_->vision_weights(), vis_imgs, d_vis_embeds,
                rt.encoder_region_scratch(), rt.cublaslt_executor(), rt.cublaslt_pipeline(),
                rt.compute_stream(), rt.copy_stream(), nullptr,
                (trace != nullptr) ? trace->vision_trace : nullptr, &vstats,
                &rt.local_act_scratch());
            if (vst != WARP_OK) {
                return vst;
            }
            const auto t1 = std::chrono::steady_clock::now();
            if (telemetry != nullptr) {
                telemetry->vision_images += static_cast<uint64_t>(vis_imgs.size());
                telemetry->vision_encode_time_us += static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
                if (vstats.encoder_borrowed_pages > 0U) {
                    telemetry->encoder_borrow_count += 1ULL;
                    telemetry->encoder_borrow_time_us += vstats.encoder_borrow_time_us;
                }
            }
        }

        __nv_bfloat16* d_aud_embeds = nullptr;
        if (!aud_clips.empty()) {
            if (const warp_status_t st = alloc_scratch(
                    scratch, h_aud_dst_idx.size() * static_cast<size_t>(cfg.hidden_size),
                    d_aud_embeds);
                st != WARP_OK) {
                return st;
            }
            const auto t0 = std::chrono::steady_clock::now();
            encoders::usm_conformer::UsmConformerRunStats astats{};
            const warp_status_t ast = encoders::usm_conformer::UsmConformerAudio::encode(
                weights_->audio_config(), weights_->audio_weights(), aud_clips, d_aud_embeds,
                &rt.encoder_region_scratch(), &rt.local_act_scratch(), rt.cublaslt_executor(),
                rt.cublaslt_pipeline(), rt.compute_stream(), rt.copy_stream(), nullptr,
                (trace != nullptr) ? trace->audio_trace : nullptr, &astats);
            if (ast != WARP_OK) {
                return ast;
            }
            const auto t1 = std::chrono::steady_clock::now();
            if (telemetry != nullptr) {
                telemetry->audio_clips += static_cast<uint64_t>(aud_clips.size());
                telemetry->audio_encode_time_us += static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
                if (astats.encoder_borrowed_pages > 0U) {
                    telemetry->encoder_borrow_count += 1ULL;
                    telemetry->encoder_borrow_time_us += astats.encoder_borrow_time_us;
                }
            }
        }

        // Build per-micro-batch host metadata (positions, relative seq_offsets, varlen Q tiles).
        std::vector<int32_t> h_seq_offsets(mb_batch + 1U, 0);
        std::vector<int32_t> h_positions(static_cast<size_t>(mb_t), 0);
        for (size_t s = 0U; s < mb_batch; ++s) {
            const uint32_t beg = input.seq_offsets[seq_start + s] - tok_base;
            const uint32_t end = input.seq_offsets[seq_start + s + 1U] - tok_base;
            h_seq_offsets[s] = static_cast<int32_t>(beg);
            h_seq_offsets[s + 1U] = static_cast<int32_t>(end);
            for (uint32_t pos = beg; pos < end; ++pos) {
                h_positions[pos] = static_cast<int32_t>(pos - beg);
            }
        }

        std::vector<attn::AttnNonPagedQTileDesc> h_tiles;
        if (const warp_status_t st = attn::build_nonpaged_varlen_q_tiles(
                h_seq_offsets, h_seq_offsets, mb_t, mb_t, h_tiles);
            st != WARP_OK) {
            return st;
        }

        // Steps 2-5 under StreamQuiescer::ExecutionGuard.
        {
            const auto exec_guard = rt.quiescer().acquire_execution_guard();
            StreamSyncGuard sync_guard(stream);

            int32_t* d_tokens = nullptr;
            int32_t* d_positions = nullptr;
            int32_t* d_seq_offsets = nullptr;
            attn::AttnNonPagedQTileDesc* d_tiles = nullptr;
            int32_t* d_vis_dst_idx = nullptr;
            int32_t* d_aud_dst_idx = nullptr;
            float* d_out_f32 = nullptr;

            if (alloc_scratch(scratch, static_cast<size_t>(mb_t), d_tokens) != WARP_OK ||
                alloc_scratch(scratch, h_positions.size(), d_positions) != WARP_OK ||
                alloc_scratch(scratch, h_seq_offsets.size(), d_seq_offsets) != WARP_OK ||
                alloc_scratch(scratch, h_tiles.size(), d_tiles) != WARP_OK ||
                alloc_scratch(scratch, mb_batch * static_cast<size_t>(resolved_dim), d_out_f32) !=
                    WARP_OK) {
                return WARP_ERR_OUT_OF_MEMORY;
            }
            if (!h_vis_dst_idx.empty() &&
                alloc_scratch(scratch, h_vis_dst_idx.size(), d_vis_dst_idx) != WARP_OK) {
                return WARP_ERR_OUT_OF_MEMORY;
            }
            if (!h_aud_dst_idx.empty() &&
                alloc_scratch(scratch, h_aud_dst_idx.size(), d_aud_dst_idx) != WARP_OK) {
                return WARP_ERR_OUT_OF_MEMORY;
            }

            if (cudaMemcpyAsync(d_tokens, input.tokens.data() + tok_base,
                                static_cast<size_t>(mb_t) * sizeof(int32_t), cudaMemcpyHostToDevice,
                                stream) != cudaSuccess ||
                cudaMemcpyAsync(d_positions, h_positions.data(),
                                h_positions.size() * sizeof(int32_t), cudaMemcpyHostToDevice,
                                stream) != cudaSuccess ||
                cudaMemcpyAsync(d_seq_offsets, h_seq_offsets.data(),
                                h_seq_offsets.size() * sizeof(int32_t), cudaMemcpyHostToDevice,
                                stream) != cudaSuccess ||
                cudaMemcpyAsync(d_tiles, h_tiles.data(),
                                h_tiles.size() * sizeof(attn::AttnNonPagedQTileDesc),
                                cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                return WARP_ERR_CUDA;
            }
            if (!h_vis_dst_idx.empty() &&
                cudaMemcpyAsync(d_vis_dst_idx, h_vis_dst_idx.data(),
                                h_vis_dst_idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice,
                                stream) != cudaSuccess) {
                return WARP_ERR_CUDA;
            }
            if (!h_aud_dst_idx.empty() &&
                cudaMemcpyAsync(d_aud_dst_idx, h_aud_dst_idx.data(),
                                h_aud_dst_idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice,
                                stream) != cudaSuccess) {
                return WARP_ERR_CUDA;
            }

            const BackboneState bb{
                .w = *weights_,
                .scratch = scratch,
                .stream = stream,
                .total_tokens = mb_t,
                .batch_size = static_cast<int>(mb_batch),
                .resolved_dim = static_cast<int>(resolved_dim),
                .d_tokens = d_tokens,
                .d_positions = d_positions,
                .d_seq_offsets = d_seq_offsets,
                .d_actual_seq_len = nullptr,
                .d_resolved_dim = nullptr,
                .d_tiles = d_tiles,
                .num_tiles = static_cast<int>(h_tiles.size()),
                .d_vision_embeds = d_vis_embeds,
                .d_vision_dst_idx = d_vis_dst_idx,
                .num_vision_tokens = static_cast<int>(h_vis_dst_idx.size()),
                .d_audio_embeds = d_aud_embeds,
                .d_audio_dst_idx = d_aud_dst_idx,
                .num_audio_tokens = static_cast<int>(h_aud_dst_idx.size()),
                .d_out_f32 = d_out_f32,
                .debug_opts = debug_opts,
                .trace = trace,
            };

            {
                const PdlScope pdl;
                if (const warp_status_t err = run_text_backbone_body(bb); err != WARP_OK) {
                    return err;
                }
            }

            float* const host_dst =
                out_embeddings.data() + (seq_start * static_cast<size_t>(resolved_dim));
            if (const cudaError_t err =
                    cudaMemcpyAsync(host_dst, d_out_f32,
                                    mb_batch * static_cast<size_t>(resolved_dim) * sizeof(float),
                                    cudaMemcpyDeviceToHost, stream);
                err != cudaSuccess) {
                return cuda_to_warp(err);
            }
            if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
                return cuda_to_warp(err);
            }
            sync_guard.dismiss();
        }

        seq_start = seq_end;
    }

    if (telemetry != nullptr) {
        telemetry->eager_launches += 1ULL;
    }
    return WARP_OK;
}

Result<std::unique_ptr<core::EmbedModelFacade>>
create_embedding_gemma2_engine(const EmbeddingGemma2Options& options) {
    auto res = EmbeddingGemma2Runner::create(options);
    if (!res.ok()) {
        return Result<std::unique_ptr<core::EmbedModelFacade>>::failure(std::move(res.error));
    }
    return Result<std::unique_ptr<core::EmbedModelFacade>>::success(std::move(*res.value));
}

} // namespace warp::models::embeddinggemma2
