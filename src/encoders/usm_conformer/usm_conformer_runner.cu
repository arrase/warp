#include "usm_conformer/usm_conformer.hpp"

#include "warp/checked_math.hpp"
#include "warp/pdl_state.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace warp::encoders::usm_conformer {
namespace {

inline constexpr float kBf16Max = 3.38953139e38F;

[[nodiscard]] warp_status_t cuda_to_warp(cudaError_t err) noexcept {
    if (err == cudaSuccess) {
        return WARP_OK;
    }
    if (err == cudaErrorMemoryAllocation) {
        return WARP_ERR_OUT_OF_MEMORY;
    }
    return (err == cudaErrorInvalidValue) ? WARP_ERR_INVALID_ARG : WARP_ERR_CUDA;
}

[[nodiscard]] constexpr bool validate_config(const UsmConformerConfig& cfg) noexcept {
    return cfg.num_layers > 0 && cfg.hidden_size == UsmConformerAudio::kHiddenSize &&
           cfg.num_heads == UsmConformerAudio::kNumHeads &&
           cfg.head_dim == UsmConformerAudio::kHeadDim &&
           cfg.ffn_dim == UsmConformerAudio::kFfnDim &&
           cfg.output_proj_dims == UsmConformerAudio::kOutputProjDims && cfg.out_dim > 0 &&
           cfg.feature_size == UsmConformerAudio::kFeatureSize &&
           cfg.subsampling_c0 == UsmConformerAudio::kSubsamplingC0 &&
           cfg.subsampling_c1 == UsmConformerAudio::kSubsamplingC1 &&
           cfg.conv_kernel_size == UsmConformerAudio::kConvKernelSize &&
           cfg.attention_chunk_size == UsmConformerAudio::kAttnChunkSize &&
           cfg.attention_context_left == UsmConformerAudio::kAttnContextLeft &&
           cfg.attention_context_right == UsmConformerAudio::kAttnContextRight &&
           cfg.max_mel_frames > 0 && cfg.max_soft_tokens > 0 && cfg.attention_logit_cap > 0.0F &&
           cfg.gradient_clipping > 0.0F && cfg.rms_norm_eps > 0.0F;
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
    (void)checked_align_up_pow2(bytes, kAudioAlignBytes, out);
    return out;
}

template <typename T> [[nodiscard]] T* va_as(VmmDevicePtr va) noexcept {
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    return reinterpret_cast<T*>(static_cast<uintptr_t>(va));
}

[[nodiscard]] uint16_t host_f32_to_bf16_rn(float val) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(val);
    if ((bits & 0x7F800000U) == 0x7F800000U && (bits & 0x007FFFFFU) != 0U) {
        return static_cast<uint16_t>((bits >> 16U) | 0x0040U);
    }
    const uint32_t lsb = (bits >> 16U) & 1U;
    const uint32_t rounded = bits + (0x7FFFU + lsb);
    return static_cast<uint16_t>(rounded >> 16U);
}

// Precomputed sinusoidal relative position table [13, 1024] BF16 matching
// Gemma4AudioRelPositionalEncoding (position_ids = [12, 11, ..., 0], cat([sin, cos])).
[[nodiscard]] const std::array<uint16_t,
                               UsmConformerAudio::kRelPosLen * UsmConformerAudio::kHiddenSize>&
rel_pos_embed_table() noexcept {
    static const auto kTable = []() {
        constexpr int kPosLen = UsmConformerAudio::kRelPosLen;
        constexpr int kE = UsmConformerAudio::kHiddenSize;
        constexpr int kHalf = kE / 2;
        std::array<uint16_t, static_cast<size_t>(kPosLen) * kE> tbl{};
        const double log_inc = std::log(10000.0) / static_cast<double>(kHalf - 1);
        for (int i = 0; i < kHalf; ++i) {
            const double inv_ts = std::exp(static_cast<double>(i) * -log_inc);
            for (int p = 0; p < kPosLen; ++p) {
                const double pos_id = static_cast<double>((kPosLen - 1) - p);
                const double angle = pos_id * inv_ts;
                const size_t base = static_cast<size_t>(p) * kE;
                tbl[base + static_cast<size_t>(i)] =
                    host_f32_to_bf16_rn(static_cast<float>(std::sin(angle)));
                tbl[base + static_cast<size_t>(kHalf + i)] =
                    host_f32_to_bf16_rn(static_cast<float>(std::cos(angle)));
            }
        }
        return tbl;
    }();
    return kTable;
}

struct ActivationLayout {
    // Persistent across the full encode:
    size_t off_h = 0U;
    size_t off_pos_embed = 0U;
    size_t off_rel_k = 0U;
    size_t off_clips = 0U;
    size_t off_attn_blocks = 0U;
    size_t off_tok_clip_start = 0U;
    size_t off_stage = 0U;

    // Stage 0 (SSCP, relative to off_stage):
    size_t s0_mel_f32 = 0U;
    size_t s0_l0_nhwc = 0U;
    size_t s0_l1_flat = 0U;

    // Stage 1 (Conformer layers, relative to off_stage):
    size_t s1_ffn_up = 0U;
    size_t s1_ffn_act = 0U;
    size_t s1_tmp1 = 0U;
    size_t s1_tmp2 = 0U;
    size_t s1_tmp3 = 0U;
    size_t s1_q = 0U;
    size_t s1_k = 0U;
    size_t s1_v = 0U;

    // Stage 2 (Dual projection tail, relative to off_stage):
    size_t s2_out_proj = 0U;
    size_t s2_out_normed = 0U;

    size_t total_bytes = 0U;
};

[[nodiscard]] ActivationLayout plan_activations(int total_mel_frames, int total_t1, int total_t2,
                                                int num_clips, int num_attn_blocks) noexcept {
    ActivationLayout l{};
    const size_t bf16 = sizeof(__nv_bfloat16);
    const auto m = static_cast<size_t>(total_t2);
    const auto e = static_cast<size_t>(UsmConformerAudio::kHiddenSize);
    const auto ffn = static_cast<size_t>(UsmConformerAudio::kFfnDim);
    const auto out_p = static_cast<size_t>(UsmConformerAudio::kOutputProjDims);

    size_t cursor = 0U;
    auto push_p = [&](size_t bytes) noexcept -> size_t {
        const size_t off = cursor;
        cursor += align256(std::max<size_t>(kAudioAlignBytes, bytes));
        return off;
    };

    l.off_h = push_p(m * e * bf16);
    l.off_pos_embed = push_p(static_cast<size_t>(UsmConformerAudio::kRelPosLen) * e * bf16);
    l.off_rel_k = push_p(static_cast<size_t>(UsmConformerAudio::kRelPosLen) * e * bf16);
    l.off_clips = push_p(static_cast<size_t>(num_clips) * sizeof(detail::AudioClipDesc));
    l.off_attn_blocks =
        push_p(static_cast<size_t>(num_attn_blocks) * sizeof(detail::AudioAttnBlockDesc));
    l.off_tok_clip_start = push_p(m * sizeof(int32_t));
    l.off_stage = cursor;

    // Stage 0: Mel F32 input + SSCP layer0 NHWC [total_t1, 64, 128] + layer1 flat [total_t2, 1024]
    size_t s0_cur = 0U;
    l.s0_mel_f32 = s0_cur;
    s0_cur += align256(static_cast<size_t>(total_mel_frames) *
                       static_cast<size_t>(UsmConformerAudio::kFeatureSize) * sizeof(float));
    l.s0_l0_nhwc = s0_cur;
    s0_cur += align256(static_cast<size_t>(total_t1) * 64U * 128U * bf16);
    l.s0_l1_flat = s0_cur;
    s0_cur += align256(m * e * bf16);

    // Stage 1: Conformer working buffers (disjoint src/dst across FFN, Attention, and LConv1D)
    size_t s1_cur = 0U;
    const size_t ffn_bytes = align256(m * ffn * bf16);
    const size_t tok_e_bytes = align256(m * e * bf16);
    l.s1_ffn_up = s1_cur;
    s1_cur += ffn_bytes;
    l.s1_ffn_act = s1_cur;
    s1_cur += ffn_bytes;
    l.s1_tmp1 = s1_cur;
    s1_cur += tok_e_bytes;
    l.s1_tmp2 = s1_cur;
    s1_cur += tok_e_bytes;
    l.s1_tmp3 = s1_cur;
    s1_cur += tok_e_bytes;
    l.s1_q = s1_cur;
    s1_cur += tok_e_bytes;
    l.s1_k = s1_cur;
    s1_cur += tok_e_bytes;
    l.s1_v = s1_cur;
    s1_cur += tok_e_bytes;

    // Stage 2: Dual projection [M, 1536] raw + unweighted RMSNorm
    size_t s2_cur = 0U;
    const size_t proj_bytes = align256(m * out_p * bf16);
    l.s2_out_proj = s2_cur;
    s2_cur += proj_bytes;
    l.s2_out_normed = s2_cur;
    s2_cur += proj_bytes;

    const size_t stage_peak = std::max({s0_cur, s1_cur, s2_cur});
    l.total_bytes = l.off_stage + align256(stage_peak);
    return l;
}

} // namespace

warp_status_t UsmConformerAudio::prepare(const UsmConformerConfig& cfg, CublasLtExecutor& cublas,
                                         CublasLtPipelineState& cublas_state, cudaStream_t stream) {
    if (!validate_config(cfg)) {
        return WARP_ERR_INVALID_ARG;
    }

    const uint64_t e = static_cast<uint64_t>(cfg.hidden_size);
    const uint64_t ffn = static_cast<uint64_t>(cfg.ffn_dim);
    const uint64_t out_p = static_cast<uint64_t>(cfg.output_proj_dims);
    const uint64_t out_d = static_cast<uint64_t>(cfg.out_dim);

    const uint32_t sm_target = cublas_state.sm_count_target();
    const std::array<CublasLtPrepareSpec, 6U> specs{{
        {.key = make_bf16_key(e, e, sm_target)},   // input_proj, q/k/v/rel_k/post, lconv.linear_end
        {.key = make_bf16_key(ffn, e, sm_target)}, // ffw_layer_1
        {.key = make_bf16_key(e, ffn, sm_target)}, // ffw_layer_2
        {.key = make_bf16_key(2ULL * e, e, sm_target)},  // lconv.linear_start
        {.key = make_bf16_key(out_p, e, sm_target)},     // output_proj
        {.key = make_bf16_key(out_d, out_p, sm_target)}, // embed_audio.embedding_projection
    }};
    return cublas.prepare(cublas_state, specs, stream);
}

warp_status_t UsmConformerAudio::validate_clips(const UsmConformerConfig& cfg,
                                                std::span<const AudioMelClipInput> clips,
                                                int& out_total_mel_frames,
                                                int& out_total_soft_tokens) noexcept {
    out_total_mel_frames = 0;
    out_total_soft_tokens = 0;
    if (clips.empty() || !validate_config(cfg)) {
        return WARP_ERR_INVALID_ARG;
    }

    int64_t total_mel = 0LL;
    int64_t total_soft = 0LL;
    for (const AudioMelClipInput& clip : clips) {
        if (clip.mel_frames <= 0 || clip.mel_frames > cfg.max_mel_frames ||
            clip.host_mel128 == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }
        size_t expected_floats = 0U;
        if (!checked_mul(static_cast<size_t>(clip.mel_frames),
                         static_cast<size_t>(cfg.feature_size), expected_floats) ||
            clip.mel128_floats != expected_floats) {
            return WARP_ERR_INVALID_ARG;
        }
        const int soft = compute_sscp_tokens(clip.mel_frames);
        if (soft <= 0 || soft > cfg.max_soft_tokens) {
            return WARP_ERR_INVALID_ARG;
        }
        total_mel += static_cast<int64_t>(clip.mel_frames);
        total_soft += static_cast<int64_t>(soft);
        if (total_mel > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
            total_soft > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
            return WARP_ERR_INVALID_ARG;
        }
    }

    out_total_mel_frames = static_cast<int>(total_mel);
    out_total_soft_tokens = static_cast<int>(total_soft);
    return WARP_OK;
}

warp_status_t
UsmConformerAudio::encode(const UsmConformerConfig& cfg, const AudioWeightSource& weights,
                          std::span<const AudioMelClipInput> clips, __nv_bfloat16* d_out_embeds,
                          ScratchArena* encoder_region_scratch, ScratchArena* local_act_scratch,
                          CublasLtExecutor& cublas, CublasLtPipelineState& cublas_state,
                          cudaStream_t compute_stream, cudaStream_t copy_stream,
                          cudaEvent_t mel_dma_done_event, const UsmConformerTraceHooks* trace,
                          UsmConformerRunStats* out_stats) {
    if (d_out_embeds == nullptr ||
        !is_cublaslt_aligned(reinterpret_cast<const std::byte*>(d_out_embeds)) ||
        weights.layers.size() != static_cast<size_t>(cfg.num_layers)) {
        return WARP_ERR_INVALID_ARG;
    }

    int total_mel_frames = 0;
    int total_soft_tokens = 0;
    if (const warp_status_t st = validate_clips(cfg, clips, total_mel_frames, total_soft_tokens);
        st != WARP_OK) {
        return st;
    }

    // Build clip descriptors, per-clip 12x24 attention block descriptors, and LConv1D clip starts.
    std::vector<detail::AudioClipDesc> h_clips;
    h_clips.reserve(clips.size());
    std::vector<detail::AudioAttnBlockDesc> h_attn_blocks;
    std::vector<int32_t> h_tok_clip_start;
    h_tok_clip_start.reserve(static_cast<size_t>(total_soft_tokens));

    int mel_cursor = 0;
    int t1_cursor = 0;
    int t2_cursor = 0;
    for (const AudioMelClipInput& clip : clips) {
        const int t1 = (clip.mel_frames + 1) / 2;
        const int t2 = (t1 + 1) / 2;
        h_clips.push_back(detail::AudioClipDesc{
            .mel_offset = mel_cursor,
            .mel_frames = clip.mel_frames,
            .t1_offset = t1_cursor,
            .t1_frames = t1,
            .t2_offset = t2_cursor,
            .t2_frames = t2,
            .pad0 = 0,
            .pad1 = 0,
        });

        const int num_blocks = (t2 + kAttnChunkSize - 1) / kAttnChunkSize;
        for (int b = 0; b < num_blocks; ++b) {
            h_attn_blocks.push_back(detail::AudioAttnBlockDesc{
                .clip_offset = t2_cursor,
                .clip_len = t2,
                .q_start = b * kAttnChunkSize,
                .pad0 = 0,
            });
        }
        for (int i = 0; i < t2; ++i) {
            h_tok_clip_start.push_back(t2_cursor);
        }

        mel_cursor += clip.mel_frames;
        t1_cursor += t1;
        t2_cursor += t2;
    }

    const ActivationLayout act =
        plan_activations(total_mel_frames, t1_cursor, total_soft_tokens,
                         static_cast<int>(h_clips.size()), static_cast<int>(h_attn_blocks.size()));

    AudioStreamSession session;
    const AudioStreamSessionConfig s_cfg{
        .hidden_size = cfg.hidden_size,
        .head_dim = cfg.head_dim,
        .ffn_dim = cfg.ffn_dim,
        .output_proj_dims = cfg.output_proj_dims,
        .out_dim = cfg.out_dim,
        .feature_size = cfg.feature_size,
        .subsampling_c0 = cfg.subsampling_c0,
        .subsampling_c1 = cfg.subsampling_c1,
        .conv_kernel_size = cfg.conv_kernel_size,
        .activation_bytes = act.total_bytes,
    };
    if (const warp_status_t st =
            session.init(weights, s_cfg, encoder_region_scratch, local_act_scratch);
        st != WARP_OK) {
        return st;
    }

    // Hold StreamQuiescer::ExecutionGuard across all GPU H2D copies and kernel launches AFTER
    // ScopedEncoderBorrow succeeds, then sync streams and drop ExecutionGuard BEFORE
    // session.finish() unmaps borrowed pages via quiesce_and_run().
    StreamQuiescer* const quiescer =
        (local_act_scratch != nullptr)
            ? local_act_scratch->quiescer()
            : ((encoder_region_scratch != nullptr) ? encoder_region_scratch->quiescer() : nullptr);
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
    auto* const d_pos_embed = va_as<__nv_bfloat16>(act_base + act.off_pos_embed);
    auto* const d_rel_k = va_as<__nv_bfloat16>(act_base + act.off_rel_k);
    auto* const d_clips = va_as<detail::AudioClipDesc>(act_base + act.off_clips);
    auto* const d_attn_blocks = va_as<detail::AudioAttnBlockDesc>(act_base + act.off_attn_blocks);
    auto* const d_tok_clip_start = va_as<int32_t>(act_base + act.off_tok_clip_start);
    const VmmDevicePtr stage_va = act_base + act.off_stage;

    auto* const d_mel_f32 = va_as<float>(stage_va + act.s0_mel_f32);
    auto* const d_sscp_l0 = va_as<__nv_bfloat16>(stage_va + act.s0_l0_nhwc);
    auto* const d_sscp_l1 = va_as<__nv_bfloat16>(stage_va + act.s0_l1_flat);

    // Upload metadata, precomputed [13, 1024] relative pos table, and f32 mel clips asynchronously.
    const auto upload = [&](void* dst, const void* src, size_t bytes) noexcept -> warp_status_t {
        return cuda_to_warp(
            cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, compute_stream));
    };
    const auto& h_pos_embed = rel_pos_embed_table();
    if ((status = upload(d_pos_embed, h_pos_embed.data(), h_pos_embed.size() * sizeof(uint16_t))) !=
            WARP_OK ||
        (status = upload(d_clips, h_clips.data(),
                         h_clips.size() * sizeof(detail::AudioClipDesc))) != WARP_OK ||
        (status = upload(d_attn_blocks, h_attn_blocks.data(),
                         h_attn_blocks.size() * sizeof(detail::AudioAttnBlockDesc))) != WARP_OK ||
        (status = upload(d_tok_clip_start, h_tok_clip_start.data(),
                         h_tok_clip_start.size() * sizeof(int32_t))) != WARP_OK) {
        return fail(status);
    }

    size_t mel_float_off = 0U;
    for (const AudioMelClipInput& clip : clips) {
        if ((status = upload(d_mel_f32 + mel_float_off, clip.host_mel128,
                             clip.mel128_floats * sizeof(float))) != WARP_OK) {
            return fail(status);
        }
        mel_float_off += clip.mel128_floats;
    }
    if (mel_dma_done_event != nullptr) {
        if (const cudaError_t err = cudaEventRecord(mel_dma_done_event, compute_stream);
            err != cudaSuccess) {
            return fail(cuda_to_warp(err));
        }
    }

    // Begin non-layer H2D + layer 0/1 prefetch on copy_stream (no-op in VRAM mode).
    if ((status = session.start_non_layer_and_prefetch(compute_stream, copy_stream)) != WARP_OK) {
        return fail(status);
    }

    const PdlScope pdl_scope;
    const float grad_clip = std::min(cfg.gradient_clipping, kBf16Max);
    const uint64_t m_u64 = static_cast<uint64_t>(total_soft_tokens);
    const uint64_t e_u64 = static_cast<uint64_t>(kHiddenSize);
    const uint64_t ffn_u64 = static_cast<uint64_t>(kFfnDim);
    const AudioNonLayerDeviceView& nlv = session.non_layer_view();

    // Stage 1: SSCP (Conv2d + FP32 LN + ReLU x2 -> input_proj_linear).
    if ((status = detail::launch_conformer_sscp_layer0_bf16(
             d_mel_f32, d_clips, static_cast<int>(h_clips.size()), t1_cursor, nlv.sscp_layer0_conv,
             nlv.sscp_layer0_norm, d_sscp_l0, cfg.rms_norm_eps, compute_stream)) != WARP_OK) {
        return fail(status);
    }
    if ((status = detail::launch_conformer_sscp_layer1_bf16(
             d_sscp_l0, d_clips, static_cast<int>(h_clips.size()), total_soft_tokens,
             nlv.sscp_layer1_conv, nlv.sscp_layer1_norm, d_sscp_l1, cfg.rms_norm_eps,
             compute_stream)) != WARP_OK) {
        return fail(status);
    }
    if ((status = run_bf16_gemm(cublas, cublas_state, m_u64, e_u64, e_u64, nlv.sscp_input_proj,
                                d_sscp_l1, d_h, compute_stream)) != WARP_OK) {
        return fail(status);
    }
    if (trace != nullptr && trace->on_sscp_out) {
        trace->on_sscp_out(d_h, total_soft_tokens, kHiddenSize, false, compute_stream);
    }

    // Stage 2: 12 Macaron Conformer layers (ZERO cudaStreamSynchronize inside this loop!).
    auto* const d_ffn_up = va_as<__nv_bfloat16>(stage_va + act.s1_ffn_up);
    auto* const d_ffn_act = va_as<__nv_bfloat16>(stage_va + act.s1_ffn_act);
    auto* const d_tmp1 = va_as<__nv_bfloat16>(stage_va + act.s1_tmp1);
    auto* const d_tmp2 = va_as<__nv_bfloat16>(stage_va + act.s1_tmp2);
    auto* const d_tmp3 = va_as<__nv_bfloat16>(stage_va + act.s1_tmp3);
    auto* const d_q = va_as<__nv_bfloat16>(stage_va + act.s1_q);
    auto* const d_k = va_as<__nv_bfloat16>(stage_va + act.s1_k);
    auto* const d_v = va_as<__nv_bfloat16>(stage_va + act.s1_v);

    for (int l = 0; l < cfg.num_layers; ++l) {
        AudioLayerDeviceView lw{};
        if ((status = session.acquire_layer(l, lw, compute_stream)) != WARP_OK) {
            return fail(status);
        }

        // 2.1 feed_forward1 (residual_weight = 0.5)
        if ((status = detail::launch_conformer_clip_rmsnorm_clamp_bf16(
                 d_h, lw.feed_forward1.pre_layer_norm, lw.feed_forward1.ffw_layer_1.input_min,
                 lw.feed_forward1.ffw_layer_1.input_max, d_tmp1, total_soft_tokens, kHiddenSize,
                 grad_clip, cfg.rms_norm_eps, true, true, compute_stream)) != WARP_OK) {
            return fail(status);
        }
        if ((status = run_bf16_gemm(cublas, cublas_state, m_u64, ffn_u64, e_u64,
                                    lw.feed_forward1.ffw_layer_1.weight, d_tmp1, d_ffn_up,
                                    compute_stream)) != WARP_OK) {
            return fail(status);
        }
        if ((status = detail::launch_conformer_clamp_silu_clamp_bf16(
                 d_ffn_up, lw.feed_forward1.ffw_layer_1.output_min,
                 lw.feed_forward1.ffw_layer_1.output_max, lw.feed_forward1.ffw_layer_2.input_min,
                 lw.feed_forward1.ffw_layer_2.input_max, d_ffn_act, total_soft_tokens, kFfnDim,
                 compute_stream)) != WARP_OK) {
            return fail(status);
        }
        if ((status = run_bf16_gemm(cublas, cublas_state, m_u64, e_u64, ffn_u64,
                                    lw.feed_forward1.ffw_layer_2.weight, d_ffn_act, d_tmp1,
                                    compute_stream)) != WARP_OK) {
            return fail(status);
        }
        if ((status = detail::launch_conformer_clamp_post_norm_res_bf16(
                 d_h, d_tmp1, lw.feed_forward1.ffw_layer_2.output_min,
                 lw.feed_forward1.ffw_layer_2.output_max, lw.feed_forward1.post_layer_norm, nullptr,
                 total_soft_tokens, kHiddenSize, cfg.residual_weight, grad_clip, cfg.rms_norm_eps,
                 false, compute_stream)) != WARP_OK) {
            return fail(status);
        }

        // 2.2 norm_pre_attn -> self_attn (12x24 local causal-left) -> norm_post_attn + residual
        if ((status = detail::launch_conformer_clip_rmsnorm_clamp3_bf16(
                 d_h, lw.norm_pre_attn, lw.q_proj.input_min, lw.q_proj.input_max,
                 lw.k_proj.input_min, lw.k_proj.input_max, lw.v_proj.input_min, lw.v_proj.input_max,
                 d_tmp1, d_tmp2, d_tmp3, total_soft_tokens, kHiddenSize, grad_clip,
                 cfg.rms_norm_eps, compute_stream)) != WARP_OK) {
            return fail(status);
        }
        if ((status = run_bf16_gemm(cublas, cublas_state, m_u64, e_u64, e_u64, lw.q_proj.weight,
                                    d_tmp1, d_q, compute_stream)) != WARP_OK ||
            (status = run_bf16_gemm(cublas, cublas_state, m_u64, e_u64, e_u64, lw.k_proj.weight,
                                    d_tmp2, d_k, compute_stream)) != WARP_OK ||
            (status = run_bf16_gemm(cublas, cublas_state, m_u64, e_u64, e_u64, lw.v_proj.weight,
                                    d_tmp3, d_v, compute_stream)) != WARP_OK ||
            (status = run_bf16_gemm(cublas, cublas_state, static_cast<uint64_t>(kRelPosLen), e_u64,
                                    e_u64, lw.relative_k_proj, d_pos_embed, d_rel_k,
                                    compute_stream)) != WARP_OK) {
            return fail(status);
        }
        if ((status = detail::launch_conformer_local_attn_12x24_bf16(
                 d_q, d_k, d_v, d_rel_k, lw.per_dim_scale, lw.q_proj.output_min,
                 lw.q_proj.output_max, lw.k_proj.output_min, lw.k_proj.output_max,
                 lw.v_proj.output_min, lw.v_proj.output_max, lw.post.input_min, lw.post.input_max,
                 d_attn_blocks, static_cast<int>(h_attn_blocks.size()), d_tmp1,
                 cfg.attention_logit_cap, cfg.attention_invalid_logits_value, true,
                 compute_stream)) != WARP_OK) {
            return fail(status);
        }
        if ((status = run_bf16_gemm(cublas, cublas_state, m_u64, e_u64, e_u64, lw.post.weight,
                                    d_tmp1, d_tmp2, compute_stream)) != WARP_OK) {
            return fail(status);
        }
        if (trace != nullptr && trace->on_layer_attn_out) {
            if ((status = detail::launch_conformer_clamp_bf16(
                     d_tmp2, lw.post.output_min, lw.post.output_max, d_tmp1,
                     static_cast<size_t>(total_soft_tokens) * kHiddenSize, compute_stream)) !=
                WARP_OK) {
                return fail(status);
            }
            trace->on_layer_attn_out(l, d_tmp1, total_soft_tokens, kHiddenSize, false,
                                     compute_stream);
        }
        if ((status = detail::launch_conformer_clamp_post_norm_res_bf16(
                 d_h, d_tmp2, lw.post.output_min, lw.post.output_max, lw.norm_post_attn, nullptr,
                 total_soft_tokens, kHiddenSize, 1.0F, grad_clip, cfg.rms_norm_eps, false,
                 compute_stream)) != WARP_OK) {
            return fail(status);
        }

        // 2.3 lconv1d (pre_layer_norm -> linear_start -> fused GLU+DWConv+norm+SiLU -> linear_end)
        if ((status = detail::launch_conformer_clip_rmsnorm_clamp_bf16(
                 d_h, lw.lconv_pre_layer_norm, lw.lconv_linear_start.input_min,
                 lw.lconv_linear_start.input_max, d_tmp1, total_soft_tokens, kHiddenSize, grad_clip,
                 cfg.rms_norm_eps, false, true, compute_stream)) != WARP_OK) {
            return fail(status);
        }
        if ((status = run_bf16_gemm(cublas, cublas_state, m_u64, 2ULL * e_u64, e_u64,
                                    lw.lconv_linear_start.weight, d_tmp1, d_ffn_up,
                                    compute_stream)) != WARP_OK) {
            return fail(status);
        }
        if ((status = detail::launch_conformer_lconv1d_fused_bf16(
                 d_ffn_up, lw.lconv_linear_start.output_min, lw.lconv_linear_start.output_max,
                 lw.lconv_depthwise_conv1d, lw.lconv_conv_norm, lw.lconv_linear_end.input_min,
                 lw.lconv_linear_end.input_max, d_tok_clip_start, d_tmp1, total_soft_tokens,
                 grad_clip, cfg.rms_norm_eps, compute_stream)) != WARP_OK) {
            return fail(status);
        }
        if ((status = run_bf16_gemm(cublas, cublas_state, m_u64, e_u64, e_u64,
                                    lw.lconv_linear_end.weight, d_tmp1, d_tmp2, compute_stream)) !=
            WARP_OK) {
            return fail(status);
        }

        // Fused lconv1d residual add + feed_forward2.pre_layer_norm + ff2.ffw_layer_1 input clamp.
        if ((status = detail::launch_conformer_clamp_res_norm_clamp_bf16(
                 d_h, d_tmp2, lw.lconv_linear_end.output_min, lw.lconv_linear_end.output_max,
                 lw.feed_forward2.pre_layer_norm, lw.feed_forward2.ffw_layer_1.input_min,
                 lw.feed_forward2.ffw_layer_1.input_max, d_tmp1, total_soft_tokens, kHiddenSize,
                 grad_clip, cfg.rms_norm_eps, compute_stream)) != WARP_OK) {
            return fail(status);
        }

        // 2.4 feed_forward2 (residual_weight = 0.5) + 2.5 fused norm_out (no residual).
        if ((status = run_bf16_gemm(cublas, cublas_state, m_u64, ffn_u64, e_u64,
                                    lw.feed_forward2.ffw_layer_1.weight, d_tmp1, d_ffn_up,
                                    compute_stream)) != WARP_OK) {
            return fail(status);
        }
        if ((status = detail::launch_conformer_clamp_silu_clamp_bf16(
                 d_ffn_up, lw.feed_forward2.ffw_layer_1.output_min,
                 lw.feed_forward2.ffw_layer_1.output_max, lw.feed_forward2.ffw_layer_2.input_min,
                 lw.feed_forward2.ffw_layer_2.input_max, d_ffn_act, total_soft_tokens, kFfnDim,
                 compute_stream)) != WARP_OK) {
            return fail(status);
        }
        if ((status = run_bf16_gemm(cublas, cublas_state, m_u64, e_u64, ffn_u64,
                                    lw.feed_forward2.ffw_layer_2.weight, d_ffn_act, d_tmp1,
                                    compute_stream)) != WARP_OK) {
            return fail(status);
        }
        if ((status = detail::launch_conformer_clamp_post_norm_res_bf16(
                 d_h, d_tmp1, lw.feed_forward2.ffw_layer_2.output_min,
                 lw.feed_forward2.ffw_layer_2.output_max, lw.feed_forward2.post_layer_norm,
                 lw.norm_out, total_soft_tokens, kHiddenSize, cfg.residual_weight, grad_clip,
                 cfg.rms_norm_eps, true, compute_stream)) != WARP_OK) {
            return fail(status);
        }

        if ((status = session.release_layer(l, compute_stream, copy_stream)) != WARP_OK) {
            return fail(status);
        }
        if (trace != nullptr && trace->on_layer_out) {
            trace->on_layer_out(l, d_h, total_soft_tokens, kHiddenSize, false, compute_stream);
        }
    }

    // Stage 3: Dual projection: output_proj(1024->1536) + bias -> RMSNorm_unweighted(1536) ->
    // embed_audio(1536->out_dim) directly into caller-owned d_out_embeds OUTSIDE EncoderRegion.
    auto* const d_out_proj = va_as<__nv_bfloat16>(stage_va + act.s2_out_proj);
    auto* const d_out_normed = va_as<__nv_bfloat16>(stage_va + act.s2_out_normed);
    const uint64_t out_p_u64 = static_cast<uint64_t>(kOutputProjDims);
    const uint64_t out_d_u64 = static_cast<uint64_t>(cfg.out_dim);

    if ((status = run_bf16_gemm(cublas, cublas_state, m_u64, out_p_u64, e_u64,
                                nlv.output_proj_weight, d_h, d_out_proj, compute_stream)) !=
        WARP_OK) {
        return fail(status);
    }

    const bool trace_output_proj = (trace != nullptr && static_cast<bool>(trace->on_output_proj));
    if ((status = detail::launch_conformer_bias_rmsnorm_bf16(
             d_out_proj, nlv.output_proj_bias, d_out_normed, total_soft_tokens, kOutputProjDims,
             cfg.rms_norm_eps, trace_output_proj, compute_stream)) != WARP_OK) {
        return fail(status);
    }
    if (trace_output_proj) {
        trace->on_output_proj(d_out_proj, total_soft_tokens, kOutputProjDims, false,
                              compute_stream);
    }

    if ((status =
             run_bf16_gemm(cublas, cublas_state, m_u64, out_d_u64, out_p_u64, nlv.embed_audio_proj,
                           d_out_normed, d_out_embeds, compute_stream)) != WARP_OK) {
        return fail(status);
    }
    if (trace != nullptr && trace->on_embed_audio_out) {
        trace->on_embed_audio_out(d_out_embeds, total_soft_tokens, cfg.out_dim, false,
                                  compute_stream);
    }

    const size_t borrowed_pages = session.borrowed_pages();
    finish_session(true);

    if (out_stats != nullptr) {
        out_stats->total_mel_frames = total_mel_frames;
        out_stats->total_soft_tokens = total_soft_tokens;
        out_stats->encoder_borrowed_pages = borrowed_pages;
        out_stats->encoder_borrow_time_us = session.borrow_time_us();
    }
    return WARP_OK;
}

} // namespace warp::encoders::usm_conformer
