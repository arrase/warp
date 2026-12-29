#include "usm_conformer/usm_conformer_streamer.hpp"

#include "warp/checked_math.hpp"
#include "warp/pdl_state.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>

namespace warp::encoders::usm_conformer {
namespace {

[[nodiscard]] warp_status_t cuda_to_warp(cudaError_t err) noexcept {
    if (err == cudaSuccess) {
        return WARP_OK;
    }
    if (err == cudaErrorMemoryAllocation) {
        return WARP_ERR_OUT_OF_MEMORY;
    }
    return (err == cudaErrorInvalidValue) ? WARP_ERR_INVALID_ARG : WARP_ERR_CUDA;
}

[[nodiscard]] constexpr bool is_aligned_256(uint64_t addr) noexcept {
    return (addr & (static_cast<uint64_t>(kAudioAlignBytes) - 1ULL)) == 0ULL;
}

[[nodiscard]] bool check_range_in_bounds(size_t offset, size_t bytes, size_t total) noexcept {
    size_t end = 0U;
    return checked_add(offset, bytes, end) && end <= total;
}

[[nodiscard]] bool check_aligned_range(size_t offset, size_t bytes, size_t total) noexcept {
    return is_aligned_256(offset) && check_range_in_bounds(offset, bytes, total);
}

[[nodiscard]] const __nv_bfloat16* va_to_bf16(VmmDevicePtr va) noexcept {
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    return reinterpret_cast<const __nv_bfloat16*>(static_cast<uintptr_t>(va));
}

[[nodiscard]] bool validate_clipped_linear(const ClippableLinearOffsets& cl, size_t weight_bytes,
                                           size_t lim) noexcept {
    constexpr size_t kScalarBytes = sizeof(__nv_bfloat16);
    return check_aligned_range(cl.weight, weight_bytes, lim) &&
           check_range_in_bounds(cl.input_min, kScalarBytes, lim) &&
           check_range_in_bounds(cl.input_max, kScalarBytes, lim) &&
           check_range_in_bounds(cl.output_min, kScalarBytes, lim) &&
           check_range_in_bounds(cl.output_max, kScalarBytes, lim);
}

[[nodiscard]] bool validate_ffn_offsets(const AudioFfnOffsets& ff, size_t norm_e_bytes,
                                        size_t ffn_e_bytes, size_t lim) noexcept {
    return check_range_in_bounds(ff.pre_layer_norm, norm_e_bytes, lim) &&
           validate_clipped_linear(ff.ffw_layer_1, ffn_e_bytes, lim) &&
           validate_clipped_linear(ff.ffw_layer_2, ffn_e_bytes, lim) &&
           check_range_in_bounds(ff.post_layer_norm, norm_e_bytes, lim);
}

[[nodiscard]] ClippableLinearDeviceView resolve_clipped(VmmDevicePtr base,
                                                        const ClippableLinearOffsets& cl) noexcept {
    return ClippableLinearDeviceView{
        .weight = va_to_bf16(base + cl.weight),
        .input_min = va_to_bf16(base + cl.input_min),
        .input_max = va_to_bf16(base + cl.input_max),
        .output_min = va_to_bf16(base + cl.output_min),
        .output_max = va_to_bf16(base + cl.output_max),
    };
}

[[nodiscard]] AudioFfnDeviceView resolve_ffn(VmmDevicePtr base,
                                             const AudioFfnOffsets& ff) noexcept {
    return AudioFfnDeviceView{
        .pre_layer_norm = va_to_bf16(base + ff.pre_layer_norm),
        .ffw_layer_1 = resolve_clipped(base, ff.ffw_layer_1),
        .ffw_layer_2 = resolve_clipped(base, ff.ffw_layer_2),
        .post_layer_norm = va_to_bf16(base + ff.post_layer_norm),
    };
}

struct NonLayerSizes {
    size_t conv0 = 0U;
    size_t norm0 = 0U;
    size_t conv1 = 0U;
    size_t norm1 = 0U;
    size_t input_proj = 0U;
    size_t output_proj_w = 0U;
    size_t output_proj_b = 0U;
    size_t embed_audio = 0U;
};

[[nodiscard]] NonLayerSizes compute_non_layer_sizes(const AudioStreamSessionConfig& cfg) noexcept {
    const size_t bf16 = sizeof(__nv_bfloat16);
    const auto e = static_cast<size_t>(cfg.hidden_size);
    const auto c0 = static_cast<size_t>(cfg.subsampling_c0);
    const auto c1 = static_cast<size_t>(cfg.subsampling_c1);
    const size_t f_after_l1 = (((static_cast<size_t>(cfg.feature_size) + 1U) / 2U) + 1U) / 2U;
    const size_t sscp_in_dim = f_after_l1 * c1;
    const auto out_proj = static_cast<size_t>(cfg.output_proj_dims);
    const auto out_d = static_cast<size_t>(cfg.out_dim);
    return NonLayerSizes{
        .conv0 = c0 * 9U * bf16,
        .norm0 = c0 * bf16,
        .conv1 = c1 * c0 * 9U * bf16,
        .norm1 = c1 * bf16,
        .input_proj = e * sscp_in_dim * bf16,
        .output_proj_w = out_proj * e * bf16,
        .output_proj_b = out_proj * bf16,
        .embed_audio = out_d * out_proj * bf16,
    };
}

[[nodiscard]] warp_status_t validate_weight_source(const AudioWeightSource& weights,
                                                   const AudioStreamSessionConfig& cfg,
                                                   size_t& out_max_layer_bytes) noexcept {
    if (cfg.hidden_size != 1024 || cfg.head_dim != 128 || cfg.ffn_dim != 4096 ||
        cfg.output_proj_dims != 1536 || cfg.out_dim <= 0 || cfg.feature_size != 128 ||
        cfg.subsampling_c0 != 128 || cfg.subsampling_c1 != 32 || cfg.conv_kernel_size != 5 ||
        weights.layers.empty()) {
        return WARP_ERR_INVALID_ARG;
    }

    const size_t total_bytes =
        weights.is_vram_resident ? weights.vram_total_bytes : weights.host_total_bytes;
    if (weights.is_vram_resident) {
        if (weights.vram_base == 0ULL || !is_aligned_256(weights.vram_base) || total_bytes == 0U) {
            return WARP_ERR_INVALID_ARG;
        }
    } else {
        if (weights.host_base == nullptr || total_bytes == 0U) {
            return WARP_ERR_INVALID_ARG;
        }
    }

    const NonLayerSizes nls = compute_non_layer_sizes(cfg);
    const AudioNonLayerOffsets& nl = weights.non_layer;
    if (!check_range_in_bounds(nl.sscp_layer0_conv, nls.conv0, total_bytes) ||
        !check_range_in_bounds(nl.sscp_layer0_norm, nls.norm0, total_bytes) ||
        !check_aligned_range(nl.sscp_layer1_conv, nls.conv1, total_bytes) ||
        !check_range_in_bounds(nl.sscp_layer1_norm, nls.norm1, total_bytes) ||
        !check_aligned_range(nl.sscp_input_proj, nls.input_proj, total_bytes) ||
        !check_aligned_range(nl.output_proj_weight, nls.output_proj_w, total_bytes) ||
        !check_range_in_bounds(nl.output_proj_bias, nls.output_proj_b, total_bytes) ||
        !check_aligned_range(nl.embed_audio_proj, nls.embed_audio, total_bytes)) {
        return WARP_ERR_INVALID_ARG;
    }

    const size_t bf16 = sizeof(__nv_bfloat16);
    const auto e = static_cast<size_t>(cfg.hidden_size);
    const auto hd = static_cast<size_t>(cfg.head_dim);
    const auto ffn = static_cast<size_t>(cfg.ffn_dim);
    const auto k_conv = static_cast<size_t>(cfg.conv_kernel_size);
    const size_t norm_e_bytes = e * bf16;
    const size_t hd_bytes = hd * bf16;
    const size_t ee_bytes = e * e * bf16;
    const size_t ffn_e_bytes = ffn * e * bf16;
    const size_t dw_conv_bytes = e * k_conv * bf16;

    const AudioLayerOffsets& lo = weights.layer_offsets;
    size_t max_layer = 0U;
    for (const EncoderLayerBlob& blob : weights.layers) {
        if (blob.byte_size == 0U ||
            !check_range_in_bounds(blob.byte_offset, blob.byte_size, total_bytes)) {
            return WARP_ERR_INVALID_ARG;
        }
        if (weights.is_vram_resident && !is_aligned_256(blob.byte_offset)) {
            return WARP_ERR_INVALID_ARG;
        }

        const size_t lim = blob.byte_size;
        if (!validate_ffn_offsets(lo.feed_forward1, norm_e_bytes, ffn_e_bytes, lim) ||
            !check_range_in_bounds(lo.norm_pre_attn, norm_e_bytes, lim) ||
            !check_range_in_bounds(lo.per_dim_scale, hd_bytes, lim) ||
            !validate_clipped_linear(lo.q_proj, ee_bytes, lim) ||
            !validate_clipped_linear(lo.k_proj, ee_bytes, lim) ||
            !validate_clipped_linear(lo.v_proj, ee_bytes, lim) ||
            !check_aligned_range(lo.relative_k_proj, ee_bytes, lim) ||
            !validate_clipped_linear(lo.post, ee_bytes, lim) ||
            !check_range_in_bounds(lo.norm_post_attn, norm_e_bytes, lim) ||
            !check_range_in_bounds(lo.lconv_pre_layer_norm, norm_e_bytes, lim) ||
            !validate_clipped_linear(lo.lconv_linear_start, 2U * ee_bytes, lim) ||
            !check_range_in_bounds(lo.lconv_depthwise_conv1d, dw_conv_bytes, lim) ||
            !check_range_in_bounds(lo.lconv_conv_norm, norm_e_bytes, lim) ||
            !validate_clipped_linear(lo.lconv_linear_end, ee_bytes, lim) ||
            !validate_ffn_offsets(lo.feed_forward2, norm_e_bytes, ffn_e_bytes, lim) ||
            !check_range_in_bounds(lo.norm_out, norm_e_bytes, lim)) {
            return WARP_ERR_INVALID_ARG;
        }
        max_layer = std::max(max_layer, blob.byte_size);
    }

    out_max_layer_bytes = max_layer;
    return WARP_OK;
}

} // namespace

warp_status_t audio_copy_h2d_async(VmmDevicePtr dst_va, const std::byte* src_host, size_t bytes,
                                   std::span<const PinnedRangeSpan> pinned_ranges,
                                   cudaStream_t stream) noexcept {
    if (bytes == 0U) {
        return WARP_OK;
    }
    if (dst_va == 0ULL || src_host == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }

    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    auto* dst = reinterpret_cast<std::byte*>(static_cast<uintptr_t>(dst_va));
    if (pinned_ranges.empty()) {
        return cuda_to_warp(cudaMemcpyAsync(dst, src_host, bytes, cudaMemcpyHostToDevice, stream));
    }

    const auto it_next =
        std::ranges::upper_bound(pinned_ranges, src_host, std::less<>{},
                                 [](const PinnedRangeSpan& r) noexcept { return r.base; });
    if (it_next == pinned_ranges.begin()) {
        return WARP_ERR_INVALID_ARG;
    }

    auto it = std::prev(it_next);
    const std::byte* cur_src = src_host;
    size_t remaining = bytes;

    while (remaining > 0U) {
        if (it == pinned_ranges.end()) {
            return WARP_ERR_INVALID_ARG;
        }
        const std::byte* const slice_begin = it->base;
        const std::byte* const slice_end = slice_begin + it->size;
        if (cur_src < slice_begin || cur_src >= slice_end) {
            return WARP_ERR_INVALID_ARG;
        }
        const size_t avail = static_cast<size_t>(slice_end - cur_src);
        const size_t chunk = std::min(remaining, avail);
        if (const cudaError_t err =
                cudaMemcpyAsync(dst, cur_src, chunk, cudaMemcpyHostToDevice, stream);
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

AudioStreamSession::~AudioStreamSession() noexcept {
    if (borrow_.valid()) {
        borrow_.reset();
    } else if (has_scratch_mark_ && local_scratch_ != nullptr) {
        (void)local_scratch_->reset(scratch_mark_);
        has_scratch_mark_ = false;
    }
    destroy_events();
}

void AudioStreamSession::destroy_events() noexcept {
    for (cudaEvent_t& ev : h2d_done_) {
        if (ev != nullptr) {
            (void)cudaEventDestroy(ev);
            ev = nullptr;
        }
    }
    for (cudaEvent_t& ev : compute_done_) {
        if (ev != nullptr) {
            (void)cudaEventDestroy(ev);
            ev = nullptr;
        }
    }
}

AudioLayerDeviceView AudioStreamSession::resolve_layer_view(VmmDevicePtr blob_base) const noexcept {
    const AudioLayerOffsets& lo = weights_->layer_offsets;
    return AudioLayerDeviceView{
        .feed_forward1 = resolve_ffn(blob_base, lo.feed_forward1),
        .norm_pre_attn = va_to_bf16(blob_base + lo.norm_pre_attn),
        .per_dim_scale = va_to_bf16(blob_base + lo.per_dim_scale),
        .q_proj = resolve_clipped(blob_base, lo.q_proj),
        .k_proj = resolve_clipped(blob_base, lo.k_proj),
        .v_proj = resolve_clipped(blob_base, lo.v_proj),
        .relative_k_proj = va_to_bf16(blob_base + lo.relative_k_proj),
        .post = resolve_clipped(blob_base, lo.post),
        .norm_post_attn = va_to_bf16(blob_base + lo.norm_post_attn),
        .lconv_pre_layer_norm = va_to_bf16(blob_base + lo.lconv_pre_layer_norm),
        .lconv_linear_start = resolve_clipped(blob_base, lo.lconv_linear_start),
        .lconv_depthwise_conv1d = va_to_bf16(blob_base + lo.lconv_depthwise_conv1d),
        .lconv_conv_norm = va_to_bf16(blob_base + lo.lconv_conv_norm),
        .lconv_linear_end = resolve_clipped(blob_base, lo.lconv_linear_end),
        .feed_forward2 = resolve_ffn(blob_base, lo.feed_forward2),
        .norm_out = va_to_bf16(blob_base + lo.norm_out),
    };
}

const AudioLayerDeviceView* AudioStreamSession::vram_layer_view(int layer_idx) const noexcept {
    if (!is_vram_resident_ || layer_idx < 0 ||
        static_cast<size_t>(layer_idx) >= vram_layers_.size()) {
        return nullptr;
    }
    return &vram_layers_[static_cast<size_t>(layer_idx)];
}

warp_status_t AudioStreamSession::init(const AudioWeightSource& weights,
                                       const AudioStreamSessionConfig& cfg,
                                       ScratchArena* encoder_region_scratch,
                                       ScratchArena* local_act_scratch) {
    if ((local_act_scratch != nullptr && !local_act_scratch->valid()) ||
        (encoder_region_scratch != nullptr && !encoder_region_scratch->valid())) {
        return WARP_ERR_INVALID_ARG;
    }

    size_t max_layer_bytes = 0U;
    if (const warp_status_t st = validate_weight_source(weights, cfg, max_layer_bytes);
        st != WARP_OK) {
        return st;
    }

    weights_ = &weights;
    cfg_ = cfg;
    is_vram_resident_ = weights.is_vram_resident;
    num_layers_ = static_cast<int>(weights.layers.size());
    local_scratch_ = local_act_scratch;

    size_t act_aligned = 0U;
    if (!checked_align_up_pow2(std::max<size_t>(kAudioAlignBytes, cfg.activation_bytes),
                               kAudioAlignBytes, act_aligned)) {
        return WARP_ERR_INVALID_ARG;
    }

    if (is_vram_resident_) {
        if (local_act_scratch == nullptr && encoder_region_scratch == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }

        const VmmDevicePtr base = weights.vram_base;
        const AudioNonLayerOffsets& nl = weights.non_layer;
        non_layer_view_.sscp_layer0_conv = va_to_bf16(base + nl.sscp_layer0_conv);
        non_layer_view_.sscp_layer0_norm = va_to_bf16(base + nl.sscp_layer0_norm);
        non_layer_view_.sscp_layer1_conv = va_to_bf16(base + nl.sscp_layer1_conv);
        non_layer_view_.sscp_layer1_norm = va_to_bf16(base + nl.sscp_layer1_norm);
        non_layer_view_.sscp_input_proj = va_to_bf16(base + nl.sscp_input_proj);
        non_layer_view_.output_proj_weight = va_to_bf16(base + nl.output_proj_weight);
        non_layer_view_.output_proj_bias = va_to_bf16(base + nl.output_proj_bias);
        non_layer_view_.embed_audio_proj = va_to_bf16(base + nl.embed_audio_proj);

        vram_layers_.resize(weights.layers.size());
        for (size_t i = 0U; i < weights.layers.size(); ++i) {
            vram_layers_[i] = resolve_layer_view(base + weights.layers[i].byte_offset);
        }

        // Prefer pipeline-local transient scratch so VRAM mode never touches Pipeline A's
        // unmutexed VA_Scratch slab. Fall back to a thread-safe activation-only EncoderRegion
        // borrow only when multi-clip activations exceed local_act_scratch capacity.
        if (local_act_scratch != nullptr &&
            local_act_scratch->remaining_bytes() >= act_aligned + kAudioAlignBytes) {
            scratch_mark_ = local_act_scratch->mark();
            has_scratch_mark_ = true;
            auto slice = local_act_scratch->alloc(act_aligned, kAudioAlignBytes);
            if (!slice.ok()) {
                (void)local_act_scratch->reset(scratch_mark_);
                has_scratch_mark_ = false;
                return slice.status;
            }
            act_base_va_ = slice.value->va;
            act_capacity_bytes_ = act_aligned;
            borrowed_pages_ = 0U;
            return WARP_OK;
        }

        ScratchArena* const borrow_arena =
            (encoder_region_scratch != nullptr) ? encoder_region_scratch : local_act_scratch;
        const size_t act_pages = (act_aligned + kVmmPageBytes - 1U) / kVmmPageBytes;
        const auto t0 = std::chrono::steady_clock::now();
        auto borrow_out = ScopedEncoderBorrow::acquire_auto(*borrow_arena, act_pages);
        const auto t1 = std::chrono::steady_clock::now();
        if (!borrow_out.ok()) {
            return borrow_out.status;
        }
        borrow_time_us_ += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
        borrow_ = std::move(*borrow_out.value);
        borrowed_pages_ = act_pages;
        act_base_va_ = borrow_.base_va();
        act_capacity_bytes_ = act_aligned;
        return WARP_OK;
    }

    if (encoder_region_scratch == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }

    // EncoderRegion mode: carve 256 B-aligned non-layer weights + 2 overlapped layer slots +
    // activation bump arena in a single ScopedEncoderBorrow.
    size_t cursor = 0U;
    auto push = [&](size_t bytes, size_t& out_off) noexcept -> bool {
        size_t aligned = 0U;
        if (!checked_align_up_pow2(bytes, kAudioAlignBytes, aligned)) {
            return false;
        }
        out_off = cursor;
        return checked_add(cursor, aligned, cursor);
    };

    const NonLayerSizes nls = compute_non_layer_sizes(cfg);
    size_t off_conv0 = 0U;
    size_t off_norm0 = 0U;
    size_t off_conv1 = 0U;
    size_t off_norm1 = 0U;
    size_t off_input_proj = 0U;
    size_t off_out_proj_w = 0U;
    size_t off_out_proj_b = 0U;
    size_t off_embed_proj = 0U;
    size_t off_slot0 = 0U;
    size_t off_slot1 = 0U;
    size_t off_act = 0U;

    if (!push(nls.conv0, off_conv0) || !push(nls.norm0, off_norm0) || !push(nls.conv1, off_conv1) ||
        !push(nls.norm1, off_norm1) || !push(nls.input_proj, off_input_proj) ||
        !push(nls.output_proj_w, off_out_proj_w) || !push(nls.output_proj_b, off_out_proj_b) ||
        !push(nls.embed_audio, off_embed_proj) || !push(max_layer_bytes, off_slot0) ||
        !push(max_layer_bytes, off_slot1) || !push(act_aligned, off_act)) {
        return WARP_ERR_INVALID_ARG;
    }

    const size_t borrow_pages = (cursor + kVmmPageBytes - 1U) / kVmmPageBytes;
    const auto t0 = std::chrono::steady_clock::now();
    auto borrow_out = ScopedEncoderBorrow::acquire_auto(*encoder_region_scratch, borrow_pages);
    const auto t1 = std::chrono::steady_clock::now();
    if (!borrow_out.ok()) {
        return borrow_out.status;
    }
    borrow_time_us_ += static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
    borrow_ = std::move(*borrow_out.value);
    borrowed_pages_ = borrow_pages;

    for (size_t i = 0U; i < 2U; ++i) {
        if (const cudaError_t err = cudaEventCreateWithFlags(&h2d_done_[i], cudaEventDisableTiming);
            err != cudaSuccess) {
            destroy_events();
            borrow_.reset();
            return cuda_to_warp(err);
        }
        if (const cudaError_t err =
                cudaEventCreateWithFlags(&compute_done_[i], cudaEventDisableTiming);
            err != cudaSuccess) {
            destroy_events();
            borrow_.reset();
            return cuda_to_warp(err);
        }
    }

    const VmmDevicePtr base = borrow_.base_va();
    non_layer_vas_.sscp_layer0_conv = base + off_conv0;
    non_layer_vas_.sscp_layer0_norm = base + off_norm0;
    non_layer_vas_.sscp_layer1_conv = base + off_conv1;
    non_layer_vas_.sscp_layer1_norm = base + off_norm1;
    non_layer_vas_.sscp_input_proj = base + off_input_proj;
    non_layer_vas_.output_proj_weight = base + off_out_proj_w;
    non_layer_vas_.output_proj_bias = base + off_out_proj_b;
    non_layer_vas_.embed_audio_proj = base + off_embed_proj;
    slot_va_[0] = base + off_slot0;
    slot_va_[1] = base + off_slot1;
    act_base_va_ = base + off_act;
    act_capacity_bytes_ = act_aligned;

    non_layer_view_.sscp_layer0_conv = va_to_bf16(non_layer_vas_.sscp_layer0_conv);
    non_layer_view_.sscp_layer0_norm = va_to_bf16(non_layer_vas_.sscp_layer0_norm);
    non_layer_view_.sscp_layer1_conv = va_to_bf16(non_layer_vas_.sscp_layer1_conv);
    non_layer_view_.sscp_layer1_norm = va_to_bf16(non_layer_vas_.sscp_layer1_norm);
    non_layer_view_.sscp_input_proj = va_to_bf16(non_layer_vas_.sscp_input_proj);
    non_layer_view_.output_proj_weight = va_to_bf16(non_layer_vas_.output_proj_weight);
    non_layer_view_.output_proj_bias = va_to_bf16(non_layer_vas_.output_proj_bias);
    non_layer_view_.embed_audio_proj = va_to_bf16(non_layer_vas_.embed_audio_proj);
    return WARP_OK;
}

warp_status_t AudioStreamSession::enqueue_layer_h2d(int layer_idx, int slot,
                                                    cudaStream_t copy_stream) const noexcept {
    const EncoderLayerBlob& blob = weights_->layers[static_cast<size_t>(layer_idx)];
    const std::byte* const src = weights_->host_base + blob.byte_offset;
    return audio_copy_h2d_async(slot_va_[static_cast<size_t>(slot)], src, blob.byte_size,
                                weights_->pinned_ranges, copy_stream);
}

warp_status_t AudioStreamSession::start_non_layer_and_prefetch(cudaStream_t compute_stream,
                                                               cudaStream_t copy_stream) noexcept {
    if (is_vram_resident_) {
        return WARP_OK;
    }

    const std::byte* const h_base = weights_->host_base;
    const std::span<const PinnedRangeSpan> ranges = weights_->pinned_ranges;
    const AudioNonLayerOffsets& nl = weights_->non_layer;
    const NonLayerSizes nls = compute_non_layer_sizes(cfg_);

    const auto copy_nl = [&](VmmDevicePtr dst, size_t off, size_t bytes) noexcept -> warp_status_t {
        return audio_copy_h2d_async(dst, h_base + off, bytes, ranges, copy_stream);
    };

    if (const warp_status_t st =
            copy_nl(non_layer_vas_.sscp_layer0_conv, nl.sscp_layer0_conv, nls.conv0);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st =
            copy_nl(non_layer_vas_.sscp_layer0_norm, nl.sscp_layer0_norm, nls.norm0);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st =
            copy_nl(non_layer_vas_.sscp_layer1_conv, nl.sscp_layer1_conv, nls.conv1);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st =
            copy_nl(non_layer_vas_.sscp_layer1_norm, nl.sscp_layer1_norm, nls.norm1);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st =
            copy_nl(non_layer_vas_.sscp_input_proj, nl.sscp_input_proj, nls.input_proj);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st =
            copy_nl(non_layer_vas_.output_proj_weight, nl.output_proj_weight, nls.output_proj_w);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st =
            copy_nl(non_layer_vas_.output_proj_bias, nl.output_proj_bias, nls.output_proj_b);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st =
            copy_nl(non_layer_vas_.embed_audio_proj, nl.embed_audio_proj, nls.embed_audio);
        st != WARP_OK) {
        return st;
    }

    // Gate compute_stream's SSCP stage on non-layer completion via compute_done_[0], then
    // immediately prefetch layer 0 and layer 1 into the 2 overlapped slots on copy_stream.
    if (const cudaError_t err = cudaEventRecord(compute_done_[0], copy_stream);
        err != cudaSuccess) {
        return cuda_to_warp(err);
    }
    if (const cudaError_t err = cudaStreamWaitEvent(compute_stream, compute_done_[0], 0U);
        err != cudaSuccess) {
        return cuda_to_warp(err);
    }
    pdl_mark_plain_boundary();

    if (const warp_status_t st = enqueue_layer_h2d(0, 0, copy_stream); st != WARP_OK) {
        return st;
    }
    if (const cudaError_t err = cudaEventRecord(h2d_done_[0], copy_stream); err != cudaSuccess) {
        return cuda_to_warp(err);
    }

    if (num_layers_ > 1) {
        if (const warp_status_t st = enqueue_layer_h2d(1, 1, copy_stream); st != WARP_OK) {
            return st;
        }
        if (const cudaError_t err = cudaEventRecord(h2d_done_[1], copy_stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
    }

    return WARP_OK;
}

warp_status_t AudioStreamSession::acquire_layer(int layer_idx, AudioLayerDeviceView& out_view,
                                                cudaStream_t compute_stream) noexcept {
    if (layer_idx < 0 || layer_idx >= num_layers_) {
        return WARP_ERR_INVALID_ARG;
    }
    if (is_vram_resident_) {
        out_view = vram_layers_[static_cast<size_t>(layer_idx)];
        return WARP_OK;
    }

    const int slot = layer_idx & 1;
    if (const cudaError_t err =
            cudaStreamWaitEvent(compute_stream, h2d_done_[static_cast<size_t>(slot)], 0U);
        err != cudaSuccess) {
        return cuda_to_warp(err);
    }
    pdl_mark_plain_boundary();

    out_view = resolve_layer_view(slot_va_[static_cast<size_t>(slot)]);
    return WARP_OK;
}

warp_status_t AudioStreamSession::release_layer(int layer_idx, cudaStream_t compute_stream,
                                                cudaStream_t copy_stream) noexcept {
    if (is_vram_resident_) {
        return WARP_OK;
    }

    const int slot = layer_idx & 1;
    if (const cudaError_t err =
            cudaEventRecord(compute_done_[static_cast<size_t>(slot)], compute_stream);
        err != cudaSuccess) {
        return cuda_to_warp(err);
    }

    if ((layer_idx + 2) < num_layers_) {
        if (const cudaError_t err =
                cudaStreamWaitEvent(copy_stream, compute_done_[static_cast<size_t>(slot)], 0U);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
        if (const warp_status_t st = enqueue_layer_h2d(layer_idx + 2, slot, copy_stream);
            st != WARP_OK) {
            return st;
        }
        if (const cudaError_t err =
                cudaEventRecord(h2d_done_[static_cast<size_t>(slot)], copy_stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
    }

    return WARP_OK;
}

void AudioStreamSession::finish(bool ok, cudaStream_t compute_stream,
                                cudaStream_t copy_stream) noexcept {
    if (!ok) {
        if (!is_vram_resident_) {
            (void)cudaStreamSynchronize(copy_stream);
        }
        (void)cudaStreamSynchronize(compute_stream);
    }
    if (borrow_.valid()) {
        const auto t0 = std::chrono::steady_clock::now();
        borrow_.reset();
        const auto t1 = std::chrono::steady_clock::now();
        borrow_time_us_ += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
    } else if (has_scratch_mark_ && local_scratch_ != nullptr) {
        (void)local_scratch_->reset(scratch_mark_);
        has_scratch_mark_ = false;
    }
    destroy_events();
}

} // namespace warp::encoders::usm_conformer
