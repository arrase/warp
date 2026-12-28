#include "gemma4_vit/gemma4_vit_streamer.hpp"

#include "warp/checked_math.hpp"
#include "warp/pdl_state.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>

namespace warp::encoders::gemma4_vit {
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
    return (addr & (static_cast<uint64_t>(kVisionAlignBytes) - 1ULL)) == 0ULL;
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

[[nodiscard]] warp_status_t validate_weight_source(const VisionWeightSource& weights,
                                                   const VisionStreamSessionConfig& cfg,
                                                   size_t& out_max_layer_bytes) noexcept {
    if (cfg.embed_dim <= 0 || cfg.head_dim <= 0 || cfg.ffn_dim <= 0 || cfg.out_dim <= 0 ||
        cfg.patch_size <= 0 || cfg.max_x <= 0 || cfg.max_y <= 0 || weights.layers.empty()) {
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

    const auto e = static_cast<size_t>(cfg.embed_dim);
    const auto hd = static_cast<size_t>(cfg.head_dim);
    const auto ffn = static_cast<size_t>(cfg.ffn_dim);
    const auto out_d = static_cast<size_t>(cfg.out_dim);
    const auto ps = static_cast<size_t>(cfg.patch_size);
    const size_t bf16 = sizeof(__nv_bfloat16);

    const size_t exp_input_proj_bytes = e * 3U * ps * ps * bf16;
    const size_t exp_embed_proj_bytes = out_d * e * bf16;
    const size_t pos_size = weights.non_layer.position_embedding_size;
    if (weights.non_layer.input_proj_bytes != exp_input_proj_bytes ||
        weights.non_layer.embed_vision_proj_bytes != exp_embed_proj_bytes ||
        pos_size < static_cast<size_t>(cfg.max_x) || pos_size < static_cast<size_t>(cfg.max_y)) {
        return WARP_ERR_INVALID_ARG;
    }

    size_t pos_table_bytes = 0U;
    if (!checked_mul(pos_size, e * bf16, pos_table_bytes) ||
        !checked_mul(pos_table_bytes, size_t{2U}, pos_table_bytes)) {
        return WARP_ERR_INVALID_ARG;
    }

    const size_t norm_e_bytes = e * bf16;
    if (!check_aligned_range(weights.non_layer.input_proj, exp_input_proj_bytes, total_bytes) ||
        !check_range_in_bounds(weights.non_layer.position_embedding_table, pos_table_bytes,
                               total_bytes) ||
        !check_aligned_range(weights.non_layer.embed_vision_proj, exp_embed_proj_bytes,
                             total_bytes)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (cfg.standardize) {
        if (!check_range_in_bounds(weights.non_layer.std_bias, norm_e_bytes, total_bytes) ||
            !check_range_in_bounds(weights.non_layer.std_scale, norm_e_bytes, total_bytes)) {
            return WARP_ERR_INVALID_ARG;
        }
    }

    const VisionLayerOffsets& lo = weights.layer_offsets;
    const size_t hd_bytes = hd * bf16;
    const size_t ee_bytes = e * e * bf16;
    const size_t ffn_e_bytes = ffn * e * bf16;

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
        if (!check_range_in_bounds(lo.input_layernorm, norm_e_bytes, lim) ||
            !check_range_in_bounds(lo.q_norm, hd_bytes, lim) ||
            !check_range_in_bounds(lo.k_norm, hd_bytes, lim) ||
            !check_aligned_range(lo.qkv_proj, 3U * ee_bytes, lim) ||
            !check_aligned_range(lo.o_proj, ee_bytes, lim) ||
            !check_range_in_bounds(lo.post_attention_layernorm, norm_e_bytes, lim) ||
            !check_range_in_bounds(lo.pre_feedforward_layernorm, norm_e_bytes, lim) ||
            !check_aligned_range(lo.gate_up_proj, 2U * ffn_e_bytes, lim) ||
            !check_aligned_range(lo.down_proj, ffn_e_bytes, lim) ||
            !check_range_in_bounds(lo.post_feedforward_layernorm, norm_e_bytes, lim)) {
            return WARP_ERR_INVALID_ARG;
        }
        max_layer = std::max(max_layer, blob.byte_size);
    }

    out_max_layer_bytes = max_layer;
    return WARP_OK;
}

} // namespace

warp_status_t vision_copy_h2d_async(VmmDevicePtr dst_va, const std::byte* src_host, size_t bytes,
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

VisionStreamSession::~VisionStreamSession() noexcept {
    if (borrow_.valid()) {
        borrow_.reset();
    } else if (has_scratch_mark_ && marked_scratch_ != nullptr) {
        (void)marked_scratch_->reset(scratch_mark_);
        marked_scratch_ = nullptr;
        has_scratch_mark_ = false;
    }
    destroy_events();
}

void VisionStreamSession::destroy_events() noexcept {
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

VisionLayerDeviceView
VisionStreamSession::resolve_layer_view(VmmDevicePtr blob_base) const noexcept {
    const VisionLayerOffsets& lo = weights_->layer_offsets;
    VisionLayerDeviceView v{};
    v.input_layernorm = va_to_bf16(blob_base + lo.input_layernorm);
    v.q_norm = va_to_bf16(blob_base + lo.q_norm);
    v.k_norm = va_to_bf16(blob_base + lo.k_norm);
    v.qkv_proj = va_to_bf16(blob_base + lo.qkv_proj);
    v.o_proj = va_to_bf16(blob_base + lo.o_proj);
    v.post_attention_layernorm = va_to_bf16(blob_base + lo.post_attention_layernorm);
    v.pre_feedforward_layernorm = va_to_bf16(blob_base + lo.pre_feedforward_layernorm);
    v.gate_up_proj = va_to_bf16(blob_base + lo.gate_up_proj);
    v.down_proj = va_to_bf16(blob_base + lo.down_proj);
    v.post_feedforward_layernorm = va_to_bf16(blob_base + lo.post_feedforward_layernorm);
    return v;
}

const VisionLayerDeviceView* VisionStreamSession::vram_layer_view(int layer_idx) const noexcept {
    if (!is_vram_resident_ || layer_idx < 0 ||
        static_cast<size_t>(layer_idx) >= vram_layers_.size()) {
        return nullptr;
    }
    return &vram_layers_[static_cast<size_t>(layer_idx)];
}

warp_status_t VisionStreamSession::init(const VisionWeightSource& weights,
                                        const VisionStreamSessionConfig& cfg, ScratchArena& scratch,
                                        ScratchArena* local_act_scratch) {
    if (local_act_scratch != nullptr && !local_act_scratch->valid()) {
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
    marked_scratch_ = nullptr;
    has_scratch_mark_ = false;

    const auto e = static_cast<size_t>(cfg.embed_dim);
    const size_t bf16 = sizeof(__nv_bfloat16);
    size_t act_aligned = 0U;
    if (!checked_align_up_pow2(std::max<size_t>(kVisionAlignBytes, cfg.activation_bytes),
                               kVisionAlignBytes, act_aligned)) {
        return WARP_ERR_INVALID_ARG;
    }

    if (is_vram_resident_) {
        const VmmDevicePtr base = weights.vram_base;
        const size_t axis_bytes = weights.non_layer.position_embedding_size * e * bf16;
        non_layer_view_.input_proj = va_to_bf16(base + weights.non_layer.input_proj);
        non_layer_view_.pos_emb_x = va_to_bf16(base + weights.non_layer.position_embedding_table);
        non_layer_view_.pos_emb_y =
            va_to_bf16(base + weights.non_layer.position_embedding_table + axis_bytes);
        if (cfg.standardize) {
            non_layer_view_.std_bias = va_to_bf16(base + weights.non_layer.std_bias);
            non_layer_view_.std_scale = va_to_bf16(base + weights.non_layer.std_scale);
        }
        non_layer_view_.embed_vision_proj = va_to_bf16(base + weights.non_layer.embed_vision_proj);

        vram_layers_.resize(weights.layers.size());
        for (size_t i = 0U; i < weights.layers.size(); ++i) {
            vram_layers_[i] = resolve_layer_view(base + weights.layers[i].byte_offset);
        }

        // Prefer zero-borrow transient scratch (pipeline-local when provided to avoid racing
        // Pipeline A's unmutexed VA_Scratch); fall back to an activation-only mutex-safe
        // EncoderRegion borrow when multi-image activations exceed remaining capacity.
        ScratchArena& act_arena = (local_act_scratch != nullptr) ? *local_act_scratch : scratch;
        if (act_arena.remaining_bytes() >= act_aligned + kVisionAlignBytes) {
            scratch_mark_ = act_arena.mark();
            marked_scratch_ = &act_arena;
            has_scratch_mark_ = true;
            auto slice = act_arena.alloc(act_aligned, kVisionAlignBytes);
            if (!slice.ok()) {
                (void)act_arena.reset(scratch_mark_);
                marked_scratch_ = nullptr;
                has_scratch_mark_ = false;
                return slice.status;
            }
            act_base_va_ = slice.value->va;
            act_capacity_bytes_ = act_aligned;
            borrowed_pages_ = 0U;
            return WARP_OK;
        }

        const size_t act_pages = (act_aligned + kVmmPageBytes - 1U) / kVmmPageBytes;
        const auto t0 = std::chrono::steady_clock::now();
        auto borrow_out = ScopedEncoderBorrow::acquire_auto(scratch, act_pages);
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

    // EncoderRegion mode: carve non-layer weights (with active-row sliced pos_emb_table) +
    // 2 overlapped layer slots + activation bump arena ONCE.
    size_t cursor = 0U;
    auto push = [&](size_t bytes, size_t& out_off) noexcept -> bool {
        size_t aligned = 0U;
        if (!checked_align_up_pow2(bytes, kVisionAlignBytes, aligned)) {
            return false;
        }
        out_off = cursor;
        return checked_add(cursor, aligned, cursor);
    };

    size_t off_input_proj = 0U;
    size_t off_pos_x = 0U;
    size_t off_pos_y = 0U;
    size_t off_std_bias = 0U;
    size_t off_std_scale = 0U;
    size_t off_embed_proj = 0U;
    size_t off_slot0 = 0U;
    size_t off_slot1 = 0U;
    size_t off_act = 0U;

    const size_t pos_x_bytes = static_cast<size_t>(cfg.max_x) * e * bf16;
    const size_t pos_y_bytes = static_cast<size_t>(cfg.max_y) * e * bf16;

    if (!push(weights.non_layer.input_proj_bytes, off_input_proj) ||
        !push(pos_x_bytes, off_pos_x) || !push(pos_y_bytes, off_pos_y)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (cfg.standardize) {
        if (!push(e * bf16, off_std_bias) || !push(e * bf16, off_std_scale)) {
            return WARP_ERR_INVALID_ARG;
        }
    }
    if (!push(weights.non_layer.embed_vision_proj_bytes, off_embed_proj) ||
        !push(max_layer_bytes, off_slot0) || !push(max_layer_bytes, off_slot1) ||
        !push(act_aligned, off_act)) {
        return WARP_ERR_INVALID_ARG;
    }

    const size_t borrow_pages = (cursor + kVmmPageBytes - 1U) / kVmmPageBytes;
    const auto t0 = std::chrono::steady_clock::now();
    auto borrow_out = ScopedEncoderBorrow::acquire_auto(scratch, borrow_pages);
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
    non_layer_vas_.input_proj = base + off_input_proj;
    non_layer_vas_.pos_emb_x = base + off_pos_x;
    non_layer_vas_.pos_emb_y = base + off_pos_y;
    if (cfg.standardize) {
        non_layer_vas_.std_bias = base + off_std_bias;
        non_layer_vas_.std_scale = base + off_std_scale;
    }
    non_layer_vas_.embed_proj = base + off_embed_proj;
    slot_va_[0] = base + off_slot0;
    slot_va_[1] = base + off_slot1;
    act_base_va_ = base + off_act;
    act_capacity_bytes_ = act_aligned;

    non_layer_view_.input_proj = va_to_bf16(non_layer_vas_.input_proj);
    non_layer_view_.pos_emb_x = va_to_bf16(non_layer_vas_.pos_emb_x);
    non_layer_view_.pos_emb_y = va_to_bf16(non_layer_vas_.pos_emb_y);
    if (cfg.standardize) {
        non_layer_view_.std_bias = va_to_bf16(non_layer_vas_.std_bias);
        non_layer_view_.std_scale = va_to_bf16(non_layer_vas_.std_scale);
    }
    non_layer_view_.embed_vision_proj = va_to_bf16(non_layer_vas_.embed_proj);
    return WARP_OK;
}

warp_status_t VisionStreamSession::enqueue_layer_h2d(int layer_idx, int slot,
                                                     cudaStream_t copy_stream) const noexcept {
    const EncoderLayerBlob& blob = weights_->layers[static_cast<size_t>(layer_idx)];
    const std::byte* const src = weights_->host_base + blob.byte_offset;
    return vision_copy_h2d_async(slot_va_[static_cast<size_t>(slot)], src, blob.byte_size,
                                 weights_->pinned_ranges, copy_stream);
}

warp_status_t VisionStreamSession::start_non_layer_and_prefetch(cudaStream_t compute_stream,
                                                                cudaStream_t copy_stream) noexcept {
    if (is_vram_resident_) {
        return WARP_OK;
    }

    const std::byte* const h_base = weights_->host_base;
    const std::span<const PinnedRangeSpan> ranges = weights_->pinned_ranges;
    const auto e = static_cast<size_t>(cfg_.embed_dim);
    const size_t bf16 = sizeof(__nv_bfloat16);

    if (const warp_status_t st = vision_copy_h2d_async(
            non_layer_vas_.input_proj, h_base + weights_->non_layer.input_proj,
            weights_->non_layer.input_proj_bytes, ranges, copy_stream);
        st != WARP_OK) {
        return st;
    }

    const size_t axis_full_bytes = weights_->non_layer.position_embedding_size * e * bf16;
    const size_t pos_x_bytes = static_cast<size_t>(cfg_.max_x) * e * bf16;
    const size_t pos_y_bytes = static_cast<size_t>(cfg_.max_y) * e * bf16;
    if (const warp_status_t st = vision_copy_h2d_async(
            non_layer_vas_.pos_emb_x, h_base + weights_->non_layer.position_embedding_table,
            pos_x_bytes, ranges, copy_stream);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = vision_copy_h2d_async(
            non_layer_vas_.pos_emb_y,
            h_base + weights_->non_layer.position_embedding_table + axis_full_bytes, pos_y_bytes,
            ranges, copy_stream);
        st != WARP_OK) {
        return st;
    }

    if (cfg_.standardize) {
        if (const warp_status_t st = vision_copy_h2d_async(non_layer_vas_.std_bias,
                                                           h_base + weights_->non_layer.std_bias,
                                                           e * bf16, ranges, copy_stream);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st = vision_copy_h2d_async(non_layer_vas_.std_scale,
                                                           h_base + weights_->non_layer.std_scale,
                                                           e * bf16, ranges, copy_stream);
            st != WARP_OK) {
            return st;
        }
    }

    if (const warp_status_t st = vision_copy_h2d_async(
            non_layer_vas_.embed_proj, h_base + weights_->non_layer.embed_vision_proj,
            weights_->non_layer.embed_vision_proj_bytes, ranges, copy_stream);
        st != WARP_OK) {
        return st;
    }

    // Gate compute_stream's patch_embedder on non-layer completion via compute_done_[0],
    // then immediately prefetch layer 0 and layer 1 into the 2 slots on copy_stream.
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

warp_status_t VisionStreamSession::acquire_layer(int layer_idx, VisionLayerDeviceView& out_view,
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

warp_status_t VisionStreamSession::release_layer(int layer_idx, cudaStream_t compute_stream,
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

void VisionStreamSession::finish(bool ok, cudaStream_t compute_stream,
                                 cudaStream_t copy_stream) noexcept {
    if (!ok) {
        // Ensure no in-flight DMA/compute touches borrowed regions or StagingLease on early error.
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
    } else if (has_scratch_mark_ && marked_scratch_ != nullptr) {
        (void)marked_scratch_->reset(scratch_mark_);
        marked_scratch_ = nullptr;
        has_scratch_mark_ = false;
    }
    destroy_events();
}

} // namespace warp::encoders::gemma4_vit
