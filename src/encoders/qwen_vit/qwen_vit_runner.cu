#include "qwen_vit/qwen_vit.hpp"

#include "warp/attn/attn_nonpaged.hpp"
#include "warp/attn/attn_types.hpp"
#include "warp/checked_math.hpp"
#include "warp/pdl_state.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <thread>
#include <vector>

namespace warp::encoders::qwen_vit {
namespace {

inline constexpr int kSmallSmPreemptThreshold = 64;
inline constexpr uint32_t kSoloMChunk = 4096U;
inline constexpr uint32_t kPreemptMChunk = 1024U;
inline constexpr uint32_t kPreemptFa2SmallMaxPatches = 512U;
inline constexpr uint32_t kPreemptFa2MedMaxPatches = 4096U;
inline constexpr int kPreemptFa2MedQTiles = 4;
inline constexpr int kPreemptFa2KChunk = 2048;
inline constexpr int kPreemptFa2CtasPerSm = 4;
inline constexpr size_t kPreemptH2DSliceBytes = 1024ULL * 1024ULL; // 1 MiB (~78 us on PCIe 4.0 x8)

[[nodiscard]] warp_status_t cuda_to_warp(cudaError_t err) noexcept {
    if (err == cudaSuccess) {
        return WARP_OK;
    }
    if (err == cudaErrorMemoryAllocation) {
        return WARP_ERR_OUT_OF_MEMORY;
    }
    return (err == cudaErrorInvalidValue) ? WARP_ERR_INVALID_ARG : WARP_ERR_CUDA;
}

[[nodiscard]] uint32_t integer_sqrt_exact(uint32_t n) noexcept {
    if (n == 0U) {
        return 0U;
    }
    uint32_t r = static_cast<uint32_t>(std::sqrt(static_cast<double>(n)));
    while ((static_cast<uint64_t>(r) * r) < n) {
        ++r;
    }
    while ((static_cast<uint64_t>(r) * r) > n) {
        --r;
    }
    return ((static_cast<uint64_t>(r) * r) == n) ? r : 0U;
}

[[nodiscard]] warp_status_t validate_config(const QwenViTConfig& cfg,
                                            uint32_t& out_pos_grid_side) noexcept {
    out_pos_grid_side = 0U;
    if (cfg.num_layers == 0U || cfg.hidden_size == 0U || cfg.num_heads == 0U || cfg.head_dim == 0U ||
        cfg.padded_head_dim < cfg.head_dim || (cfg.padded_head_dim % 16U) != 0U ||
        (cfg.head_dim % 4U) != 0U ||
        (static_cast<uint64_t>(cfg.num_heads) * cfg.head_dim) != cfg.hidden_size ||
        cfg.intermediate_size == 0U || cfg.out_hidden_size == 0U || cfg.patch_size == 0U ||
        cfg.spatial_merge_size == 0U || cfg.temporal_patch_size == 0U ||
        cfg.num_position_embeddings == 0U || cfg.max_patches == 0U ||
        !std::isfinite(cfg.rope_theta) || cfg.rope_theta <= 0.0F || !std::isfinite(cfg.ln_eps) ||
        cfg.ln_eps < 0.0F) {
        return WARP_ERR_INVALID_ARG;
    }
    const uint32_t pos_side = integer_sqrt_exact(cfg.num_position_embeddings);
    if (pos_side == 0U) {
        return WARP_ERR_INVALID_ARG;
    }
    uint64_t merge_unit = 0ULL;
    uint64_t merged_dim = 0ULL;
    if (!checked_mul_u64(cfg.spatial_merge_size, cfg.spatial_merge_size, merge_unit) ||
        !checked_mul_u64(cfg.hidden_size, merge_unit, merged_dim) || (merged_dim % 32ULL) != 0ULL) {
        return WARP_ERR_INVALID_ARG;
    }
    out_pos_grid_side = pos_side;
    return WARP_OK;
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
    (void)checked_align_up_pow2(bytes, kQwenVisionAlignBytes, out);
    return out;
}

template <typename T> [[nodiscard]] T* va_as(VmmDevicePtr va) noexcept {
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    return reinterpret_cast<T*>(static_cast<uintptr_t>(va));
}

[[nodiscard]] bool is_preempt_enabled(const EncoderPreemptHooks* hooks) noexcept {
    if (hooks == nullptr || hooks->pipe_b_pending == nullptr || hooks->green_ctx_active ||
        hooks->sm_count >= kSmallSmPreemptThreshold) {
        return false;
    }
    return hooks->pipe_b_active_models == nullptr ||
           hooks->pipe_b_active_models->load(std::memory_order_acquire) > 0U;
}

[[nodiscard]] warp_status_t wait_pace_stream(cudaStream_t stream,
                                             const std::atomic<uint32_t>* pipe_b_pending) noexcept {
    // Matches Phase 20 Gate D (pace_depth = 0): busy-poll stream completion while Pipeline B is
    // idle to avoid OS futex wakeup gaps between sub-millisecond quanta, switching immediately to
    // blocking cudaStreamSynchronize when Pipeline B arrives so libcuda's context lock stays
    // uncontended for P0-Ultra launches.
    for (;;) {
        if (pipe_b_pending != nullptr && pipe_b_pending->load(std::memory_order_acquire) > 0U) {
            return cuda_to_warp(cudaStreamSynchronize(stream));
        }
        const cudaError_t q = cudaStreamQuery(stream);
        if (q == cudaSuccess) {
            return WARP_OK;
        }
        if (q != cudaErrorNotReady) {
            return cuda_to_warp(q);
        }
        __builtin_ia32_pause();
    }
}

[[nodiscard]] warp_status_t maybe_yield_for_pipe_b(const EncoderPreemptHooks* hooks,
                                                   cudaStream_t compute_stream,
                                                   bool compute_already_synced,
                                                   StreamQuiescer* quiescer,
                                                   StreamQuiescer::ExecutionGuard& exec_guard,
                                                   uint64_t& yield_count_out,
                                                   bool& did_yield_out) noexcept {
    did_yield_out = false;
    if (!is_preempt_enabled(hooks) ||
        hooks->pipe_b_pending->load(std::memory_order_acquire) == 0U) {
        return WARP_OK;
    }
    if (hooks->safe_point_pending != nullptr &&
        hooks->safe_point_pending->load(std::memory_order_acquire)) {
        return WARP_OK;
    }

    if (!compute_already_synced) {
        if (const cudaError_t err = cudaStreamSynchronize(compute_stream); err != cudaSuccess) {
            return cuda_to_warp(err);
        }
    }

    // Drop ExecutionGuard while yielding so StreamQuiescer (e.g. Pipeline B EncoderRegion borrow,
    // which synchronizes all registered streams including copy_stream itself) never stalls behind
    // a yielded Pipeline A vision encode.
    exec_guard = StreamQuiescer::ExecutionGuard{};
    ++yield_count_out;
    if (hooks->pipe_a_preempt_yields != nullptr) {
        hooks->pipe_a_preempt_yields->fetch_add(1ULL, std::memory_order_relaxed);
    }

    constexpr auto kMaxYieldWait = std::chrono::microseconds(4000);
    const auto deadline = std::chrono::steady_clock::now() + kMaxYieldWait;
    const auto should_wake = [&]() noexcept {
        return hooks->pipe_b_pending->load(std::memory_order_acquire) == 0U ||
               (hooks->safe_point_pending != nullptr &&
                hooks->safe_point_pending->load(std::memory_order_acquire));
    };

    if (hooks->yield_mu != nullptr && hooks->yield_cv != nullptr) {
        std::unique_lock<std::mutex> lk(*hooks->yield_mu);
        (void)hooks->yield_cv->wait_until(lk, deadline, should_wake);
    } else {
        constexpr auto kPollStep = std::chrono::microseconds(25);
        while (!should_wake() && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(kPollStep);
        }
    }

    if (quiescer != nullptr) {
        exec_guard = quiescer->acquire_execution_guard();
    }
    pdl_mark_plain_boundary();
    did_yield_out = true;
    return WARP_OK;
}

class PreemptPacer {
  public:
    PreemptPacer() noexcept = default;

    PreemptPacer(const PreemptPacer&) = delete;
    PreemptPacer& operator=(const PreemptPacer&) = delete;
    PreemptPacer(PreemptPacer&&) = delete;
    PreemptPacer& operator=(PreemptPacer&&) = delete;

    [[nodiscard]] warp_status_t init(const EncoderPreemptHooks* hooks) noexcept {
        hooks_ = hooks;
        enabled_ = is_preempt_enabled(hooks);
        return WARP_OK;
    }

    void destroy() noexcept {
        enabled_ = false;
        hooks_ = nullptr;
    }

    [[nodiscard]] bool enabled() const noexcept { return enabled_; }

    // pace_depth = 0: drains the single in-flight sub-millisecond quantum before launching the
    // next and yields immediately when Pipeline B is pending. Zero overhead when !enabled_.
    [[nodiscard]] warp_status_t checkpoint(cudaStream_t compute_stream, StreamQuiescer* quiescer,
                                           StreamQuiescer::ExecutionGuard& exec_guard,
                                           uint64_t& yield_count) noexcept {
        if (!enabled_) {
            return WARP_OK;
        }
        if (const warp_status_t st = wait_pace_stream(compute_stream, hooks_->pipe_b_pending);
            st != WARP_OK) {
            return st;
        }
        bool did_yield = false;
        return maybe_yield_for_pipe_b(hooks_, compute_stream, true, quiescer, exec_guard,
                                      yield_count, did_yield);
    }

  private:
    const EncoderPreemptHooks* hooks_ = nullptr;
    bool enabled_ = false;
};

struct ActivationLayout {
    // Persistent across the full encode:
    size_t off_h = 0U;
    size_t off_pos_rc = 0U;
    size_t off_q_tiles = 0U;
    size_t off_img_descs = 0U;
    size_t off_rope_cs = 0U;
    size_t off_fa2_state_o = 0U;
    size_t off_fa2_state_ml = 0U;
    size_t off_stage = 0U;

    // Stage 0 (Patch embed, relative to off_stage):
    size_t s0_rgb8 = 0U;
    size_t s0_patches_bf16 = 0U;
    size_t s0_proj_tmp = 0U;

    // Stage 1/2 Region A (holds Q/K/V padded during FA2, reused for proj + norm2 + mlp_mid):
    size_t s1_q_pad = 0U;
    size_t s1_k_pad = 0U;
    size_t s1_v_pad = 0U;
    size_t s2_proj_out = 0U;
    size_t s2_norm2 = 0U;
    size_t s2_mlp_mid = 0U;

    // Stage 1/2 Region B (holds norm1 + qkv chunks before FA2, then [N, E] attn_out):
    size_t s1_norm1_chunk = 0U;
    size_t s1_qkv_chunk = 0U;
    size_t s1_attn_out = 0U;

    // Stage 3 (PatchMerger, relative to off_stage — reuses all of dead Stage 1/2):
    size_t s3_norm = 0U;
    size_t s3_mid = 0U;
    size_t s3_half_chunk = 0U;

    size_t total_bytes = 0U;
    uint32_t chunk_rows = 0U;
    uint32_t merged_chunk_tokens = 0U;
};

[[nodiscard]] ActivationLayout plan_activations(const QwenViTConfig& cfg,
                                                uint32_t effective_m_chunk, uint32_t total_patches,
                                                uint32_t total_merged, uint32_t num_images,
                                                uint32_t num_q_tiles, uint32_t max_coord,
                                                size_t total_rgb8_bytes, int fa2_kchunk_q_tiles) noexcept {
    ActivationLayout l{};
    const auto n = static_cast<size_t>(total_patches);
    const auto m_tot = static_cast<size_t>(total_merged);
    const auto e = static_cast<size_t>(cfg.hidden_size);
    const auto h_dp =
        static_cast<size_t>(cfg.num_heads) * static_cast<size_t>(cfg.padded_head_dim);
    const auto ffn = static_cast<size_t>(cfg.intermediate_size);
    const auto merge_unit =
        static_cast<size_t>(cfg.spatial_merge_size) * static_cast<size_t>(cfg.spatial_merge_size);
    const size_t merged_dim = e * merge_unit;
    const size_t patch_k =
        3U * static_cast<size_t>(cfg.patch_size) * static_cast<size_t>(cfg.patch_size);
    const size_t bf16 = sizeof(__nv_bfloat16);

    const uint32_t chunk = std::min(total_patches, effective_m_chunk);
    const uint32_t tok_chunk = std::min<uint32_t>(
        total_merged,
        std::max<uint32_t>(1U, effective_m_chunk / static_cast<uint32_t>(merge_unit)));
    const auto chunk_u = static_cast<size_t>(chunk);
    const auto tok_chunk_u = static_cast<size_t>(tok_chunk);
    l.chunk_rows = chunk;
    l.merged_chunk_tokens = tok_chunk;

    size_t cursor = 0U;
    auto push_p = [&](size_t bytes) noexcept -> size_t {
        const size_t off = cursor;
        cursor += align256(std::max<size_t>(kQwenVisionAlignBytes, bytes));
        return off;
    };

    l.off_h = push_p(n * e * bf16);
    l.off_pos_rc = push_p(n * 2U * sizeof(int32_t));
    l.off_q_tiles = push_p(static_cast<size_t>(num_q_tiles) * sizeof(attn::AttnNonPagedQTileDesc));
    l.off_img_descs =
        push_p(static_cast<size_t>(num_images) * sizeof(detail::QwenImagePatchDesc));
    l.off_rope_cs = push_p(static_cast<size_t>(max_coord) *
                           static_cast<size_t>(cfg.head_dim / 4U) * sizeof(float2));
    if (fa2_kchunk_q_tiles > 0) {
        l.off_fa2_state_o = push_p(
            attn::attn_nonpaged_kchunk_state_o_bytes(fa2_kchunk_q_tiles, static_cast<int>(cfg.num_heads)));
        l.off_fa2_state_ml = push_p(attn::attn_nonpaged_kchunk_state_ml_bytes(
            fa2_kchunk_q_tiles, static_cast<int>(cfg.num_heads)));
    }
    l.off_stage = cursor;

    // Stage 0: RGB8 input + folded HWC patch rows chunk + proj tmp chunk
    size_t s0_cur = 0U;
    l.s0_rgb8 = s0_cur;
    s0_cur += align256(total_rgb8_bytes);
    l.s0_patches_bf16 = s0_cur;
    s0_cur += align256(chunk_u * patch_k * bf16);
    l.s0_proj_tmp = s0_cur;
    s0_cur += align256(chunk_u * e * bf16);

    // Stage 1/2 Region A: Q/K/V padded (disjoint from Stage 2 chunk scratch which reuses Region A)
    const size_t qkv_pad_bytes = align256(n * h_dp * bf16);
    l.s1_q_pad = 0U;
    l.s1_k_pad = qkv_pad_bytes;
    l.s1_v_pad = 2U * qkv_pad_bytes;
    const size_t s1_qkv_total = 3U * qkv_pad_bytes;

    size_t s2_cur = 0U;
    l.s2_proj_out = s2_cur;
    s2_cur += align256(chunk_u * e * bf16);
    l.s2_norm2 = s2_cur;
    s2_cur += align256(chunk_u * e * bf16);
    l.s2_mlp_mid = s2_cur;
    s2_cur += align256(chunk_u * ffn * bf16);

    const size_t region_a_bytes = std::max(s1_qkv_total, s2_cur);

    // Stage 1/2 Region B: norm1 + qkv_raw chunks (before FA2) aliased with [N, E] attn_out
    l.s1_norm1_chunk = region_a_bytes;
    const size_t norm1_chunk_bytes = align256(chunk_u * e * bf16);
    l.s1_qkv_chunk = region_a_bytes + norm1_chunk_bytes;
    const size_t s1a_chunk_bytes = norm1_chunk_bytes + align256(chunk_u * 3U * e * bf16);
    l.s1_attn_out = region_a_bytes;
    const size_t attn_out_bytes = align256(n * e * bf16);
    const size_t region_b_bytes = std::max(attn_out_bytes, s1a_chunk_bytes);
    const size_t s12_total = region_a_bytes + region_b_bytes;

    // Stage 3: 2-chunk N-split PatchMerger (reuses dead Stage 1/2)
    size_t s3_cur = 0U;
    l.s3_norm = s3_cur;
    s3_cur += align256(m_tot * merged_dim * bf16);
    l.s3_mid = s3_cur;
    s3_cur += align256(m_tot * merged_dim * bf16);
    l.s3_half_chunk = s3_cur;
    s3_cur += align256(tok_chunk_u * (merged_dim / 2U) * bf16);

    const size_t stage_peak = std::max({s0_cur, s12_total, s3_cur});
    l.total_bytes = l.off_stage + align256(stage_peak);
    return l;
}

} // namespace

warp_status_t QwenViT::prepare(const QwenViTConfig& cfg, CublasLtExecutor& cublas,
                               CublasLtPipelineState& cublas_state, cudaStream_t stream,
                               int sm_count_target) {
    uint32_t pos_side = 0U;
    if (sm_count_target < 0 || validate_config(cfg, pos_side) != WARP_OK) {
        return WARP_ERR_INVALID_ARG;
    }

    const attn::AttnNonPagedConfig attn_cfg{
        .n_head = static_cast<int>(cfg.num_heads),
        .n_kv = static_cast<int>(cfg.num_heads),
        .head_dim = static_cast<int>(cfg.padded_head_dim),
        .attn_scale = 1.0F / std::sqrt(static_cast<float>(cfg.head_dim)),
        .mask = attn::AttnNonPagedMask::BidirectionalVarlen,
        .window_size = 0,
    };
    if (const warp_status_t st = attn::attn_nonpaged_prepare(attn_cfg); st != WARP_OK) {
        return st;
    }

    const uint64_t e = cfg.hidden_size;
    const uint64_t ffn = cfg.intermediate_size;
    const uint64_t out_d = cfg.out_hidden_size;
    const uint64_t patch_area =
        static_cast<uint64_t>(cfg.patch_size) * static_cast<uint64_t>(cfg.patch_size);
    const uint64_t patch_k_folded = 3ULL * patch_area;
    const uint64_t merge_unit =
        static_cast<uint64_t>(cfg.spatial_merge_size) * static_cast<uint64_t>(cfg.spatial_merge_size);
    const uint64_t merged_dim = e * merge_unit;

    const uint32_t sm_target = (sm_count_target > 0) ? static_cast<uint32_t>(sm_count_target)
                                                     : cublas_state.sm_count_target();
    const std::array<CublasLtPrepareSpec, 7U> specs{{
        {.key = make_bf16_key(e, patch_k_folded, sm_target)},          // patch_embed (folded HWC)
        {.key = make_bf16_key(3ULL * e, e, sm_target)},                // attn.qkv
        {.key = make_bf16_key(e, e, sm_target)},                       // attn.proj
        {.key = make_bf16_key(ffn, e, sm_target)},                     // mlp.fc1
        {.key = make_bf16_key(e, ffn, sm_target)},                     // mlp.fc2
        {.key = make_bf16_key(merged_dim / 2ULL, merged_dim, sm_target)}, // merger.fc1 (2-chunk)
        {.key = make_bf16_key(out_d, merged_dim, sm_target)},          // merger.fc2
    }};

    return cublas.prepare(cublas_state, specs, stream);
}

warp_status_t QwenViT::validate_images(const QwenViTConfig& cfg,
                                       std::span<const QwenVisionImageInput> images,
                                       uint32_t& out_total_patches,
                                       uint32_t& out_total_merged_tokens) noexcept {
    out_total_patches = 0U;
    out_total_merged_tokens = 0U;
    uint32_t pos_side = 0U;
    if (images.empty() || validate_config(cfg, pos_side) != WARP_OK) {
        return WARP_ERR_INVALID_ARG;
    }

    const uint64_t side_mult =
        static_cast<uint64_t>(cfg.patch_size) * static_cast<uint64_t>(cfg.spatial_merge_size);
    const uint64_t merge_unit =
        static_cast<uint64_t>(cfg.spatial_merge_size) * static_cast<uint64_t>(cfg.spatial_merge_size);
    uint64_t total_patches = 0ULL;
    uint64_t total_merged = 0ULL;
    uint64_t total_rgb_bytes = 0ULL;

    for (const QwenVisionImageInput& img : images) {
        if (img.rgb8_host == nullptr || img.height == 0U || img.width == 0U ||
            (img.height % side_mult) != 0ULL || (img.width % side_mult) != 0ULL) {
            return WARP_ERR_INVALID_ARG;
        }
        uint64_t px_count = 0ULL;
        uint64_t img_bytes = 0ULL;
        if (!checked_mul_u64(img.height, img.width, px_count) ||
            !checked_mul_u64(px_count, 3ULL, img_bytes) ||
            !checked_add_u64(total_rgb_bytes, img_bytes, total_rgb_bytes)) {
            return WARP_ERR_INVALID_ARG;
        }
        const uint64_t gh = img.height / cfg.patch_size;
        const uint64_t gw = img.width / cfg.patch_size;
        uint64_t patches = 0ULL;
        if (!checked_mul_u64(gh, gw, patches) || patches == 0ULL ||
            patches > static_cast<uint64_t>(cfg.max_patches)) {
            return WARP_ERR_INVALID_ARG;
        }
        if (!checked_add_u64(total_patches, patches, total_patches) ||
            total_patches > static_cast<uint64_t>(cfg.max_patches)) {
            return WARP_ERR_INVALID_ARG;
        }
        total_merged += patches / merge_unit;
    }

    if (total_patches == 0ULL || total_merged == 0ULL ||
        total_patches > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return WARP_ERR_INVALID_ARG;
    }

    out_total_patches = static_cast<uint32_t>(total_patches);
    out_total_merged_tokens = static_cast<uint32_t>(total_merged);
    return WARP_OK;
}

warp_status_t QwenViT::encode(
    const QwenViTConfig& cfg, const QwenViTWeightSource& weights,
    std::span<const QwenVisionImageInput> images, __nv_bfloat16* d_out_embeds,
    ScratchArena& scratch, CublasLtExecutor& cublas, CublasLtPipelineState& cublas_state,
    cudaStream_t compute_stream, cudaStream_t copy_stream,
    const EncoderPreemptHooks* preempt_hooks, cudaEvent_t rgb8_dma_done_event,
    const QwenViTTraceHooks* trace, QwenViTRunStats* out_stats, ScratchArena* local_act_scratch) {
    uint32_t pos_grid_side = 0U;
    if (validate_config(cfg, pos_grid_side) != WARP_OK || d_out_embeds == nullptr ||
        !is_cublaslt_aligned(reinterpret_cast<const std::byte*>(d_out_embeds)) ||
        weights.layers.size() != static_cast<size_t>(cfg.num_layers) ||
        compute_stream == nullptr || (!weights.is_vram_resident && copy_stream == nullptr)) {
        return WARP_ERR_INVALID_ARG;
    }

    uint32_t total_patches = 0U;
    uint32_t total_merged = 0U;
    if (const warp_status_t st = validate_images(cfg, images, total_patches, total_merged);
        st != WARP_OK) {
        return st;
    }

    // Build host-side metadata: image descriptors, varlen cu_seqlens, merge-block (py, px)
    // coordinates for 2D-RoPE, non-paged FA2 Q-tiles, and FP64->FP32 2D-RoPE cos/sin LUT.
    std::vector<detail::QwenImagePatchDesc> h_img_descs;
    h_img_descs.reserve(images.size());
    std::vector<int32_t> h_cu_seqlens;
    h_cu_seqlens.reserve(images.size() + 1U);
    h_cu_seqlens.push_back(0);
    std::vector<int32_t> h_pos_rc;
    h_pos_rc.reserve(static_cast<size_t>(total_patches) * 2U);

    uint32_t max_coord = 0U;
    uint32_t max_img_patches = 0U;
    size_t total_rgb8_bytes = 0U;
    uint32_t patch_cursor = 0U;
    const uint32_t merge = cfg.spatial_merge_size;

    for (const QwenVisionImageInput& img : images) {
        const uint32_t gh = img.height / cfg.patch_size;
        const uint32_t gw = img.width / cfg.patch_size;
        const uint32_t img_patches = gh * gw;
        const size_t img_bytes =
            static_cast<size_t>(img.height) * static_cast<size_t>(img.width) * 3U;

        max_coord = std::max({max_coord, gh, gw});
        max_img_patches = std::max(max_img_patches, img_patches);

        h_img_descs.push_back(detail::QwenImagePatchDesc{
            .rgb8_byte_offset = static_cast<uint64_t>(total_rgb8_bytes),
            .width = static_cast<int32_t>(img.width),
            .height = static_cast<int32_t>(img.height),
            .patch_offset = static_cast<int32_t>(patch_cursor),
            .grid_w = static_cast<int32_t>(gw),
            .grid_h = static_cast<int32_t>(gh),
            .pad0 = 0,
        });
        total_rgb8_bytes += img_bytes;

        const uint32_t blocks_h = gh / merge;
        const uint32_t blocks_w = gw / merge;
        for (uint32_t br = 0U; br < blocks_h; ++br) {
            for (uint32_t bc = 0U; bc < blocks_w; ++bc) {
                for (uint32_t ir = 0U; ir < merge; ++ir) {
                    for (uint32_t ic = 0U; ic < merge; ++ic) {
                        h_pos_rc.push_back(static_cast<int32_t>((br * merge) + ir));
                        h_pos_rc.push_back(static_cast<int32_t>((bc * merge) + ic));
                    }
                }
            }
        }

        patch_cursor += img_patches;
        h_cu_seqlens.push_back(static_cast<int32_t>(patch_cursor));
    }

    std::vector<attn::AttnNonPagedQTileDesc> h_q_tiles;
    if (const warp_status_t st = attn::build_nonpaged_varlen_q_tiles(
            h_cu_seqlens, h_cu_seqlens, static_cast<int>(total_patches),
            static_cast<int>(total_patches), h_q_tiles, attn::kAttnNonPagedHd256Br);
        st != WARP_OK) {
        return st;
    }

    const uint32_t spatial_dim = cfg.head_dim / 2U;
    const uint32_t half_spatial = cfg.head_dim / 4U;
    std::vector<float2> h_rope_cs(static_cast<size_t>(max_coord) * half_spatial);
    for (uint32_t i = 0U; i < half_spatial; ++i) {
        const double exponent = static_cast<double>(2U * i) / static_cast<double>(spatial_dim);
        const double inv_f = 1.0 / std::pow(static_cast<double>(cfg.rope_theta), exponent);
        for (uint32_t p = 0U; p < max_coord; ++p) {
            const double angle = static_cast<double>(p) * inv_f;
            h_rope_cs[(static_cast<size_t>(p) * half_spatial) + i] =
                make_float2(static_cast<float>(std::cos(angle)),
                            static_cast<float>(std::sin(angle)));
        }
    }

    const bool preempt_on = is_preempt_enabled(preempt_hooks);
    const uint32_t effective_m_chunk = preempt_on ? kPreemptMChunk : kSoloMChunk;
    const int total_q_tiles = static_cast<int>(h_q_tiles.size());
    int fa2_tile_batch = total_q_tiles;
    bool use_fa2_kchunk = false;
    if (preempt_on &&
        (max_img_patches > kPreemptFa2SmallMaxPatches ||
         total_patches > kPreemptFa2SmallMaxPatches)) {
        const int wave_q_tiles =
            std::max(1, (kPreemptFa2CtasPerSm * preempt_hooks->sm_count) /
                            static_cast<int>(cfg.num_heads));
        if (max_img_patches <= kPreemptFa2SmallMaxPatches) {
            fa2_tile_batch = std::min(total_q_tiles, wave_q_tiles);
        } else if (max_img_patches <= kPreemptFa2MedMaxPatches) {
            fa2_tile_batch = std::min(total_q_tiles, kPreemptFa2MedQTiles);
        } else {
            fa2_tile_batch = std::min(total_q_tiles, wave_q_tiles);
            use_fa2_kchunk = (cfg.padded_head_dim == 80U) && (cfg.head_dim == 72U);
        }
    }

    const ActivationLayout act = plan_activations(
        cfg, effective_m_chunk, total_patches, total_merged, static_cast<uint32_t>(images.size()),
        static_cast<uint32_t>(h_q_tiles.size()), max_coord, total_rgb8_bytes,
        use_fa2_kchunk ? fa2_tile_batch : 0);

    uint64_t yield_count = 0ULL;
    if (preempt_on) {
        StreamQuiescer::ExecutionGuard no_guard{};
        bool did_yield = false;
        if (const warp_status_t st = maybe_yield_for_pipe_b(
                preempt_hooks, compute_stream, true, nullptr, no_guard, yield_count, did_yield);
            st != WARP_OK) {
            return st;
        }
    }

    QwenViTStreamSession session;
    const QwenViTStreamSessionConfig s_cfg{
        .hidden_size = cfg.hidden_size,
        .intermediate_size = cfg.intermediate_size,
        .out_hidden_size = cfg.out_hidden_size,
        .patch_size = cfg.patch_size,
        .spatial_merge_size = cfg.spatial_merge_size,
        .temporal_patch_size = cfg.temporal_patch_size,
        .num_position_embeddings = cfg.num_position_embeddings,
        .activation_bytes = act.total_bytes,
        .max_h2d_slice_bytes = preempt_on ? kPreemptH2DSliceBytes : 0U,
    };
    if (const warp_status_t st = session.init(weights, s_cfg, scratch, local_act_scratch);
        st != WARP_OK) {
        return st;
    }

    StreamQuiescer* const quiescer =
        (local_act_scratch != nullptr && session.borrowed_pages() == 0U)
            ? local_act_scratch->quiescer()
            : scratch.quiescer();
    StreamQuiescer::ExecutionGuard exec_guard = (quiescer != nullptr)
                                                    ? quiescer->acquire_execution_guard()
                                                    : StreamQuiescer::ExecutionGuard{};

    PreemptPacer pacer;
    if (const warp_status_t st = pacer.init(preempt_hooks); st != WARP_OK) {
        exec_guard = StreamQuiescer::ExecutionGuard{};
        session.finish(false, compute_stream, copy_stream);
        return st;
    }

    struct StreamSyncGuard {
        cudaStream_t compute = nullptr;
        cudaStream_t copy = nullptr;
        bool sync_copy = false;
        bool armed = true;
        ~StreamSyncGuard() noexcept {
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
        pacer.destroy();
        exec_guard = StreamQuiescer::ExecutionGuard{};
        if (ok && preempt_on && session.borrowed_pages() > 0U) {
            StreamQuiescer::ExecutionGuard no_guard{};
            bool did_yield = false;
            (void)maybe_yield_for_pipe_b(preempt_hooks, compute_stream, true, nullptr, no_guard,
                                         yield_count, did_yield);
        }
        session.finish(ok, compute_stream, copy_stream);
    };
    const auto fail = [&](warp_status_t st) noexcept -> warp_status_t {
        finish_session(false);
        return st;
    };

    const VmmDevicePtr act_base = session.activation_base_va();
    auto* const d_h = va_as<__nv_bfloat16>(act_base + act.off_h);
    int32_t* const d_pos_rc = va_as<int32_t>(act_base + act.off_pos_rc);
    auto* const d_q_tiles = va_as<attn::AttnNonPagedQTileDesc>(act_base + act.off_q_tiles);
    auto* const d_img_descs = va_as<detail::QwenImagePatchDesc>(act_base + act.off_img_descs);
    auto* const d_rope_cs = va_as<float2>(act_base + act.off_rope_cs);
    float* const d_fa2_state_o =
        use_fa2_kchunk ? va_as<float>(act_base + act.off_fa2_state_o) : nullptr;
    float* const d_fa2_state_ml =
        use_fa2_kchunk ? va_as<float>(act_base + act.off_fa2_state_ml) : nullptr;
    const VmmDevicePtr stage_va = act_base + act.off_stage;

    auto* const d_rgb8 = va_as<uint8_t>(stage_va + act.s0_rgb8);
    auto* const d_patches_bf16 = va_as<__nv_bfloat16>(stage_va + act.s0_patches_bf16);
    auto* const d_proj_tmp = va_as<__nv_bfloat16>(stage_va + act.s0_proj_tmp);

    auto upload_meta = [&](void* dst, const void* src, size_t bytes) noexcept -> warp_status_t {
        return cuda_to_warp(
            cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, compute_stream));
    };
    if ((status = upload_meta(d_pos_rc, h_pos_rc.data(), h_pos_rc.size() * sizeof(int32_t))) !=
            WARP_OK ||
        (status = upload_meta(d_q_tiles, h_q_tiles.data(),
                              h_q_tiles.size() * sizeof(attn::AttnNonPagedQTileDesc))) != WARP_OK ||
        (status = upload_meta(d_img_descs, h_img_descs.data(),
                              h_img_descs.size() * sizeof(detail::QwenImagePatchDesc))) !=
            WARP_OK ||
        (status = upload_meta(d_rope_cs, h_rope_cs.data(), h_rope_cs.size() * sizeof(float2))) !=
            WARP_OK) {
        return fail(status);
    }

    size_t rgb_off = 0U;
    size_t unpaced_rgb_bytes = 0U;
    for (const QwenVisionImageInput& img : images) {
        const size_t img_bytes =
            static_cast<size_t>(img.height) * static_cast<size_t>(img.width) * 3U;
        if (pacer.enabled()) {
            size_t piece_off = 0U;
            while (piece_off < img_bytes) {
                const size_t piece = std::min(kPreemptH2DSliceBytes, img_bytes - piece_off);
                if (const cudaError_t err = cudaMemcpyAsync(
                        d_rgb8 + rgb_off + piece_off, img.rgb8_host + piece_off, piece,
                        cudaMemcpyHostToDevice, compute_stream);
                    err != cudaSuccess) {
                    return fail(cuda_to_warp(err));
                }
                piece_off += piece;
                unpaced_rgb_bytes += piece;
                if (unpaced_rgb_bytes >= kPreemptH2DSliceBytes) {
                    if ((status = pacer.checkpoint(compute_stream, quiescer, exec_guard,
                                                   yield_count)) != WARP_OK) {
                        return fail(status);
                    }
                    unpaced_rgb_bytes = 0U;
                }
            }
        } else {
            if (const cudaError_t err = cudaMemcpyAsync(d_rgb8 + rgb_off, img.rgb8_host, img_bytes,
                                                        cudaMemcpyHostToDevice, compute_stream);
                err != cudaSuccess) {
                return fail(cuda_to_warp(err));
            }
        }
        rgb_off += img_bytes;
    }
    if (rgb8_dma_done_event != nullptr) {
        if (const cudaError_t err = cudaEventRecord(rgb8_dma_done_event, compute_stream);
            err != cudaSuccess) {
            return fail(cuda_to_warp(err));
        }
    }

    if ((status = session.start_non_layer_and_prefetch(compute_stream, copy_stream)) != WARP_OK) {
        return fail(status);
    }

    const PdlScope pdl_scope;

    const auto e64 = static_cast<int64_t>(cfg.hidden_size);
    const auto out64 = static_cast<int64_t>(cfg.out_hidden_size);
    const auto head_stride_pad =
        static_cast<int64_t>(cfg.num_heads) * static_cast<int64_t>(cfg.padded_head_dim);
    const uint64_t patch_area =
        static_cast<uint64_t>(cfg.patch_size) * static_cast<uint64_t>(cfg.patch_size);
    const uint64_t patch_k = 3ULL * patch_area;

    // Stage 0: M-chunked folded HWC patch_embed + fused proj.bias & bilinear pos_embed
    //          (split only when bisectable after_patch_embed trace hook is attached).
    const QwenViTNonLayerDeviceView& nlv = session.non_layer_view();
    const bool need_patch_embed_trace = (trace != nullptr && trace->after_patch_embed != nullptr);

    for (uint32_t r0 = 0U; r0 < total_patches; r0 += act.chunk_rows) {
        const uint32_t m = std::min(act.chunk_rows, total_patches - r0);
        if ((status = detail::launch_qwen_patch_rows_bf16(
                 d_rgb8, d_img_descs, static_cast<int>(images.size()),
                 static_cast<int>(cfg.patch_size), static_cast<int>(cfg.spatial_merge_size),
                 static_cast<int>(r0), static_cast<int>(m), d_patches_bf16, compute_stream)) !=
            WARP_OK) {
            return fail(status);
        }
        if ((status = run_bf16_gemm(cublas, cublas_state, m, cfg.hidden_size, patch_k,
                                    nlv.patch_embed_w_folded, d_patches_bf16, d_proj_tmp,
                                    compute_stream)) != WARP_OK) {
            return fail(status);
        }
        __nv_bfloat16* const d_h_chunk = d_h + (static_cast<int64_t>(r0) * e64);
        if (!need_patch_embed_trace) {
            if ((status = detail::launch_qwen_add_bias_pos_embed_bilinear_bf16(
                     d_proj_tmp, nlv.patch_embed_b, nlv.pos_embed_w, d_img_descs,
                     static_cast<int>(images.size()), static_cast<int>(cfg.spatial_merge_size),
                     static_cast<int>(pos_grid_side), static_cast<int>(r0), static_cast<int>(m),
                     static_cast<int>(cfg.hidden_size), true, d_h_chunk, compute_stream)) !=
                WARP_OK) {
                return fail(status);
            }
        } else {
            if ((status = detail::launch_qwen_bias_add_bf16(
                     d_proj_tmp, nlv.patch_embed_b, static_cast<int64_t>(m),
                     static_cast<int>(cfg.hidden_size), compute_stream)) != WARP_OK) {
                return fail(status);
            }
            if (const cudaError_t err = cudaMemcpyAsync(
                    trace->after_patch_embed + (static_cast<int64_t>(r0) * e64), d_proj_tmp,
                    static_cast<size_t>(m) * static_cast<size_t>(cfg.hidden_size) *
                        sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToDevice, compute_stream);
                err != cudaSuccess) {
                return fail(cuda_to_warp(err));
            }
            pdl_mark_plain_boundary();
            if ((status = detail::launch_qwen_add_bias_pos_embed_bilinear_bf16(
                     d_proj_tmp, nullptr, nlv.pos_embed_w, d_img_descs,
                     static_cast<int>(images.size()), static_cast<int>(cfg.spatial_merge_size),
                     static_cast<int>(pos_grid_side), static_cast<int>(r0), static_cast<int>(m),
                     static_cast<int>(cfg.hidden_size), false, d_h_chunk, compute_stream)) !=
                WARP_OK) {
                return fail(status);
            }
        }
        if ((status = pacer.checkpoint(compute_stream, quiescer, exec_guard, yield_count)) !=
            WARP_OK) {
            return fail(status);
        }
    }

    if (trace != nullptr && trace->after_pos_embed != nullptr) {
        if (const cudaError_t err = cudaMemcpyAsync(
                trace->after_pos_embed, d_h,
                static_cast<size_t>(total_patches) * static_cast<size_t>(cfg.hidden_size) *
                    sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, compute_stream);
            err != cudaSuccess) {
            return fail(cuda_to_warp(err));
        }
        pdl_mark_plain_boundary();
    }

    // Stage 1-2: 27 Vision Blocks.
    auto* const d_q_pad = va_as<__nv_bfloat16>(stage_va + act.s1_q_pad);
    auto* const d_k_pad = va_as<__nv_bfloat16>(stage_va + act.s1_k_pad);
    auto* const d_v_pad = va_as<__nv_bfloat16>(stage_va + act.s1_v_pad);
    auto* const d_norm1_chunk = va_as<__nv_bfloat16>(stage_va + act.s1_norm1_chunk);
    auto* const d_qkv_chunk = va_as<__nv_bfloat16>(stage_va + act.s1_qkv_chunk);
    auto* const d_attn_out = va_as<__nv_bfloat16>(stage_va + act.s1_attn_out);

    auto* const d_proj_out = va_as<__nv_bfloat16>(stage_va + act.s2_proj_out);
    auto* const d_norm2 = va_as<__nv_bfloat16>(stage_va + act.s2_norm2);
    auto* const d_mlp_mid = va_as<__nv_bfloat16>(stage_va + act.s2_mlp_mid);

    const attn::AttnNonPagedConfig attn_cfg{
        .n_head = static_cast<int>(cfg.num_heads),
        .n_kv = static_cast<int>(cfg.num_heads),
        .head_dim = static_cast<int>(cfg.padded_head_dim),
        .attn_scale = 1.0F / std::sqrt(static_cast<float>(cfg.head_dim)),
        .mask = attn::AttnNonPagedMask::BidirectionalVarlen,
        .window_size = 0,
    };

    for (uint32_t l = 0U; l < cfg.num_layers; ++l) {
        QwenViTBlockDeviceView bw{};
        if ((status = session.acquire_layer(l, bw, compute_stream)) != WARP_OK) {
            return fail(status);
        }

        // 1a. M-chunked norm1 + qkv GEMM + qkv.bias + 2D-RoPE + pad 72 -> 80.
        for (uint32_t r0 = 0U; r0 < total_patches; r0 += act.chunk_rows) {
            const uint32_t m = std::min(act.chunk_rows, total_patches - r0);
            const __nv_bfloat16* const h_chunk = d_h + (static_cast<int64_t>(r0) * e64);

            if ((status = detail::launch_qwen_layernorm_bf16(
                     h_chunk, bw.norm1_w, bw.norm1_b, d_norm1_chunk, static_cast<int64_t>(m),
                     static_cast<int>(cfg.hidden_size), cfg.ln_eps, compute_stream)) != WARP_OK) {
                return fail(status);
            }
            if ((status = run_bf16_gemm(cublas, cublas_state, m, 3ULL * cfg.hidden_size,
                                        cfg.hidden_size, bw.qkv_w, d_norm1_chunk, d_qkv_chunk,
                                        compute_stream)) != WARP_OK) {
                return fail(status);
            }
            const int64_t pad_off = static_cast<int64_t>(r0) * head_stride_pad;
            if ((status = detail::launch_qwen_qkv_bias_rope2d_pad_bf16(
                     d_qkv_chunk, bw.qkv_b, d_pos_rc + (static_cast<int64_t>(r0) * 2LL), d_rope_cs,
                     d_q_pad + pad_off, d_k_pad + pad_off, d_v_pad + pad_off,
                     static_cast<int64_t>(m), static_cast<int>(cfg.num_heads),
                     static_cast<int>(cfg.head_dim), static_cast<int>(cfg.padded_head_dim),
                     compute_stream)) != WARP_OK) {
                return fail(status);
            }
            if ((status = pacer.checkpoint(compute_stream, quiescer, exec_guard, yield_count)) !=
                WARP_OK) {
                return fail(status);
            }
        }

        // 1b. Non-paged bidirectional varlen FA2 (K-chunk online-softmax continuation for > 4096
        //     patches under < 64 SM coexistence keeps full SM occupancy while capping each launch
        //     <= 160 us for P0-Ultra).
        for (int t_off = 0; t_off < total_q_tiles; t_off += fa2_tile_batch) {
            const int t_cnt = std::min(fa2_tile_batch, total_q_tiles - t_off);
            int batch_max_k = 0;
            if (use_fa2_kchunk) {
                for (int i = 0; i < t_cnt; ++i) {
                    const auto& td = h_q_tiles[static_cast<size_t>(t_off + i)];
                    batch_max_k = std::max(batch_max_k, td.span0_k_end - td.span0_k_beg);
                }
            }

            if (use_fa2_kchunk && batch_max_k > kPreemptFa2KChunk) {
                for (int k_off = 0; k_off < batch_max_k; k_off += kPreemptFa2KChunk) {
                    const bool is_last = (k_off + kPreemptFa2KChunk) >= batch_max_k;
                    const attn::AttnNonPagedParams attn_params{
                        .q = d_q_pad,
                        .k = d_k_pad,
                        .v = d_v_pad,
                        .out = d_attn_out,
                        .total_q = static_cast<int>(total_patches),
                        .total_k = static_cast<int>(total_patches),
                        .d_tiles = d_q_tiles,
                        .num_q_tiles = t_cnt,
                        .cfg = attn_cfg,
                        .unpadded_head_dim = static_cast<int>(cfg.head_dim),
                        .tile_offset = t_off,
                        .k_chunk_offset = k_off,
                        .k_chunk_len = kPreemptFa2KChunk,
                        .k_chunk_finalize = is_last,
                        .d_kchunk_state_o = d_fa2_state_o,
                        .d_kchunk_state_ml = d_fa2_state_ml,
                    };
                    if ((status = attn::attn_nonpaged_bf16(attn_params, compute_stream)) !=
                        WARP_OK) {
                        return fail(status);
                    }
                    if ((status = pacer.checkpoint(compute_stream, quiescer, exec_guard,
                                                   yield_count)) != WARP_OK) {
                        return fail(status);
                    }
                }
            } else {
                const attn::AttnNonPagedParams attn_params{
                    .q = d_q_pad,
                    .k = d_k_pad,
                    .v = d_v_pad,
                    .out = d_attn_out,
                    .total_q = static_cast<int>(total_patches),
                    .total_k = static_cast<int>(total_patches),
                    .d_tiles = d_q_tiles,
                    .num_q_tiles = t_cnt,
                    .cfg = attn_cfg,
                    .unpadded_head_dim = static_cast<int>(cfg.head_dim),
                    .tile_offset = t_off,
                };
                if ((status = attn::attn_nonpaged_bf16(attn_params, compute_stream)) != WARP_OK) {
                    return fail(status);
                }
                if ((status = pacer.checkpoint(compute_stream, quiescer, exec_guard,
                                               yield_count)) != WARP_OK) {
                    return fail(status);
                }
            }
        }

        // 2. M-chunked proj + fused res/norm2 + mlp.fc1 + fused bias/gelu_tanh + mlp.fc2 +
        //    fused bias/res (reusing dead d_q/k/v_pad Region A so d_attn_out stays live).
        for (uint32_t r0 = 0U; r0 < total_patches; r0 += act.chunk_rows) {
            const uint32_t m = std::min(act.chunk_rows, total_patches - r0);
            __nv_bfloat16* const h_chunk = d_h + (static_cast<int64_t>(r0) * e64);
            const __nv_bfloat16* const attn_chunk = d_attn_out + (static_cast<int64_t>(r0) * e64);

            if ((status = run_bf16_gemm(cublas, cublas_state, m, cfg.hidden_size, cfg.hidden_size,
                                        bw.proj_w, attn_chunk, d_proj_out, compute_stream)) !=
                WARP_OK) {
                return fail(status);
            }
            if ((status = detail::launch_qwen_bias_res_layernorm_bf16(
                     h_chunk, d_proj_out, bw.proj_b, bw.norm2_w, bw.norm2_b, d_norm2,
                     static_cast<int64_t>(m), static_cast<int>(cfg.hidden_size), cfg.ln_eps,
                     compute_stream)) != WARP_OK) {
                return fail(status);
            }
            if ((status = pacer.checkpoint(compute_stream, quiescer, exec_guard, yield_count)) !=
                WARP_OK) {
                return fail(status);
            }

            if ((status = run_bf16_gemm(cublas, cublas_state, m, cfg.intermediate_size,
                                        cfg.hidden_size, bw.mlp_fc1_w, d_norm2, d_mlp_mid,
                                        compute_stream)) != WARP_OK) {
                return fail(status);
            }
            if ((status = detail::launch_qwen_bias_gelu_tanh_bf16(
                     d_mlp_mid, bw.mlp_fc1_b, static_cast<int64_t>(m),
                     static_cast<int>(cfg.intermediate_size), compute_stream)) != WARP_OK) {
                return fail(status);
            }
            if ((status = pacer.checkpoint(compute_stream, quiescer, exec_guard, yield_count)) !=
                WARP_OK) {
                return fail(status);
            }

            if ((status = run_bf16_gemm(cublas, cublas_state, m, cfg.hidden_size,
                                        cfg.intermediate_size, bw.mlp_fc2_w, d_mlp_mid, d_proj_out,
                                        compute_stream)) != WARP_OK) {
                return fail(status);
            }
            if ((status = detail::launch_qwen_bias_res_bf16(
                     h_chunk, d_proj_out, bw.mlp_fc2_b, static_cast<int64_t>(m),
                     static_cast<int>(cfg.hidden_size), compute_stream)) != WARP_OK) {
                return fail(status);
            }
            if ((status = pacer.checkpoint(compute_stream, quiescer, exec_guard, yield_count)) !=
                WARP_OK) {
                return fail(status);
            }
        }

        if ((status = session.release_layer(l, compute_stream, copy_stream)) != WARP_OK) {
            return fail(status);
        }

        if (trace != nullptr) {
            const size_t h_bytes = static_cast<size_t>(total_patches) *
                                   static_cast<size_t>(cfg.hidden_size) * sizeof(__nv_bfloat16);
            if (l == 0U && trace->after_block0 != nullptr) {
                if (const cudaError_t err = cudaMemcpyAsync(trace->after_block0, d_h, h_bytes,
                                                            cudaMemcpyDeviceToDevice,
                                                            compute_stream);
                    err != cudaSuccess) {
                    return fail(cuda_to_warp(err));
                }
                pdl_mark_plain_boundary();
            }
            if ((l + 1U) == cfg.num_layers && trace->after_last_block != nullptr) {
                if (const cudaError_t err = cudaMemcpyAsync(trace->after_last_block, d_h, h_bytes,
                                                            cudaMemcpyDeviceToDevice,
                                                            compute_stream);
                    err != cudaSuccess) {
                    return fail(cuda_to_warp(err));
                }
                pdl_mark_plain_boundary();
            }
            if (trace->on_block_out) {
                trace->on_block_out(l, d_h, total_patches, cfg.hidden_size, compute_stream);
                pdl_mark_plain_boundary();
            }
        }
    }

    // Stage 3: 2-chunk <= 32 MiB N-split PatchMerger (use_postshuffle_norm=False -> 2x2 zero-copy
    //          flatten -> fc1 halves -> exact erff GELU -> fc2 directly into d_out_embeds).
    const uint32_t merge_unit = cfg.spatial_merge_size * cfg.spatial_merge_size;
    const uint32_t merged_dim = cfg.hidden_size * merge_unit;
    const auto merged_dim64 = static_cast<int64_t>(merged_dim);
    const uint32_t half_dim = merged_dim / 2U;
    auto* const d_m_norm = va_as<__nv_bfloat16>(stage_va + act.s3_norm);
    auto* const d_m_mid = va_as<__nv_bfloat16>(stage_va + act.s3_mid);
    auto* const d_half_chunk = va_as<__nv_bfloat16>(stage_va + act.s3_half_chunk);

    // Chunk 0: norm (all patches into zero-copy [N_merged, merged_dim]) + fc1 top half.
    QwenViTMergerChunkView c0{};
    if ((status = session.acquire_merger_chunk(0U, c0, compute_stream, copy_stream)) != WARP_OK) {
        return fail(status);
    }
    for (uint32_t r0 = 0U; r0 < total_patches; r0 += act.chunk_rows) {
        const uint32_t m = std::min(act.chunk_rows, total_patches - r0);
        const int64_t off = static_cast<int64_t>(r0) * e64;
        if ((status = detail::launch_qwen_layernorm_bf16(
                 d_h + off, c0.norm_w, c0.norm_b, d_m_norm + off, static_cast<int64_t>(m),
                 static_cast<int>(cfg.hidden_size), cfg.ln_eps, compute_stream)) != WARP_OK) {
            return fail(status);
        }
        if ((status = pacer.checkpoint(compute_stream, quiescer, exec_guard, yield_count)) !=
            WARP_OK) {
            return fail(status);
        }
    }
    for (uint32_t t0 = 0U; t0 < total_merged; t0 += act.merged_chunk_tokens) {
        const uint32_t m_tok = std::min(act.merged_chunk_tokens, total_merged - t0);
        const __nv_bfloat16* const norm_chunk =
            d_m_norm + (static_cast<int64_t>(t0) * merged_dim64);
        __nv_bfloat16* const act_chunk = d_m_mid + (static_cast<int64_t>(t0) * merged_dim64);
        if ((status = run_bf16_gemm(cublas, cublas_state, m_tok, half_dim, merged_dim,
                                    c0.fc1_w_half, norm_chunk, d_half_chunk, compute_stream)) !=
            WARP_OK) {
            return fail(status);
        }
        if ((status = detail::launch_qwen_merger_bias_gelu_erf_bf16(
                 d_half_chunk, c0.fc1_b_half, act_chunk, static_cast<int64_t>(m_tok),
                 static_cast<int>(half_dim), static_cast<int>(merged_dim), 0, compute_stream)) !=
            WARP_OK) {
            return fail(status);
        }
        if ((status = pacer.checkpoint(compute_stream, quiescer, exec_guard, yield_count)) !=
            WARP_OK) {
            return fail(status);
        }
    }
    if ((status = session.release_merger_chunk(0U, compute_stream, copy_stream)) != WARP_OK) {
        return fail(status);
    }

    // Chunk 1: fc1 bottom half -> exact erff GELU into cols [half_dim .. merged_dim).
    QwenViTMergerChunkView c1{};
    if ((status = session.acquire_merger_chunk(1U, c1, compute_stream, copy_stream)) != WARP_OK) {
        return fail(status);
    }
    for (uint32_t t0 = 0U; t0 < total_merged; t0 += act.merged_chunk_tokens) {
        const uint32_t m_tok = std::min(act.merged_chunk_tokens, total_merged - t0);
        const __nv_bfloat16* const norm_chunk =
            d_m_norm + (static_cast<int64_t>(t0) * merged_dim64);
        __nv_bfloat16* const act_chunk = d_m_mid + (static_cast<int64_t>(t0) * merged_dim64);
        if ((status = run_bf16_gemm(cublas, cublas_state, m_tok, half_dim, merged_dim,
                                    c1.fc1_w_half, norm_chunk, d_half_chunk, compute_stream)) !=
            WARP_OK) {
            return fail(status);
        }
        if ((status = detail::launch_qwen_merger_bias_gelu_erf_bf16(
                 d_half_chunk, c1.fc1_b_half, act_chunk, static_cast<int64_t>(m_tok),
                 static_cast<int>(half_dim), static_cast<int>(merged_dim),
                 static_cast<int>(half_dim), compute_stream)) != WARP_OK) {
            return fail(status);
        }
        if ((status = pacer.checkpoint(compute_stream, quiescer, exec_guard, yield_count)) !=
            WARP_OK) {
            return fail(status);
        }
    }
    if ((status = session.release_merger_chunk(1U, compute_stream, copy_stream)) != WARP_OK) {
        return fail(status);
    }

    // Chunk 2: fc2 -> d_out_embeds + fc2.bias.
    QwenViTMergerChunkView c2{};
    if ((status = session.acquire_merger_chunk(2U, c2, compute_stream, copy_stream)) != WARP_OK) {
        return fail(status);
    }
    for (uint32_t t0 = 0U; t0 < total_merged; t0 += act.merged_chunk_tokens) {
        const uint32_t m_tok = std::min(act.merged_chunk_tokens, total_merged - t0);
        const __nv_bfloat16* const act_chunk = d_m_mid + (static_cast<int64_t>(t0) * merged_dim64);
        __nv_bfloat16* const out_chunk = d_out_embeds + (static_cast<int64_t>(t0) * out64);
        if ((status = run_bf16_gemm(cublas, cublas_state, m_tok, cfg.out_hidden_size, merged_dim,
                                    c2.fc2_w, act_chunk, out_chunk, compute_stream)) != WARP_OK) {
            return fail(status);
        }
        if ((status = detail::launch_qwen_bias_add_bf16(
                 out_chunk, c2.fc2_b, static_cast<int64_t>(m_tok),
                 static_cast<int>(cfg.out_hidden_size), compute_stream)) != WARP_OK) {
            return fail(status);
        }
        if ((status = pacer.checkpoint(compute_stream, quiescer, exec_guard, yield_count)) !=
            WARP_OK) {
            return fail(status);
        }
    }
    if ((status = session.release_merger_chunk(2U, compute_stream, copy_stream)) != WARP_OK) {
        return fail(status);
    }

    if (trace != nullptr && trace->after_merger != nullptr) {
        if (const cudaError_t err = cudaMemcpyAsync(
                trace->after_merger, d_out_embeds,
                static_cast<size_t>(total_merged) * static_cast<size_t>(cfg.out_hidden_size) *
                    sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, compute_stream);
            err != cudaSuccess) {
            return fail(cuda_to_warp(err));
        }
    }

    const size_t borrowed_pages = session.borrowed_pages();
    const size_t peak_act_bytes = act.total_bytes;
    finish_session(true);

    if (out_stats != nullptr) {
        out_stats->yield_count = yield_count;
        out_stats->peak_activation_bytes = peak_act_bytes;
        out_stats->borrowed_pages = borrowed_pages;
        out_stats->borrow_time_us = session.borrow_time_us();
        out_stats->total_patches = total_patches;
        out_stats->total_merged_tokens = total_merged;
    }
    return WARP_OK;
}

} // namespace warp::encoders::qwen_vit
