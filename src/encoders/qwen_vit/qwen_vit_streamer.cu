#include "qwen_vit/qwen_vit_streamer.hpp"

#include "warp/checked_math.hpp"
#include "warp/pdl_state.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>

namespace warp::encoders::qwen_vit {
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
    return (addr & (static_cast<uint64_t>(kQwenVisionAlignBytes) - 1ULL)) == 0ULL;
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

[[nodiscard]] __nv_bfloat16* va_to_bf16_mut(VmmDevicePtr va) noexcept {
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    return reinterpret_cast<__nv_bfloat16*>(static_cast<uintptr_t>(va));
}

[[nodiscard]] size_t align256(size_t bytes) noexcept {
    size_t out = 0U;
    (void)checked_align_up_pow2(bytes, kQwenVisionAlignBytes, out);
    return out;
}

[[nodiscard]] warp_status_t validate_weight_source(const QwenViTWeightSource& weights,
                                                   const QwenViTStreamSessionConfig& cfg,
                                                   size_t& out_max_layer_bytes) noexcept {
    if (cfg.hidden_size == 0U || cfg.intermediate_size == 0U || cfg.out_hidden_size == 0U ||
        cfg.patch_size == 0U || cfg.spatial_merge_size == 0U || cfg.temporal_patch_size == 0U ||
        cfg.num_position_embeddings == 0U || weights.layers.empty()) {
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

    const auto e = static_cast<size_t>(cfg.hidden_size);
    const auto ffn = static_cast<size_t>(cfg.intermediate_size);
    const auto out_d = static_cast<size_t>(cfg.out_hidden_size);
    const auto ps = static_cast<size_t>(cfg.patch_size);
    const auto merge = static_cast<size_t>(cfg.spatial_merge_size);
    const auto t_dim = static_cast<size_t>(cfg.temporal_patch_size);
    const auto pos_n = static_cast<size_t>(cfg.num_position_embeddings);
    const size_t bf16 = sizeof(__nv_bfloat16);

    const size_t merged_dim = e * merge * merge;
    if ((merged_dim % 2U) != 0U || ((merged_dim / 2U) % 16U) != 0U) {
        return WARP_ERR_INVALID_ARG;
    }

    const size_t exp_patch_w_bytes = e * 3U * t_dim * ps * ps * bf16;
    const size_t exp_pos_w_bytes = pos_n * e * bf16;
    const size_t e_bytes = e * bf16;
    const size_t ffn_bytes = ffn * bf16;
    const size_t ee_bytes = e * e * bf16;
    const size_t ffn_e_bytes = ffn * e * bf16;

    if (weights.non_layer.patch_embed_proj_w_bytes != exp_patch_w_bytes ||
        weights.non_layer.pos_embed_w_bytes != exp_pos_w_bytes) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!check_aligned_range(weights.non_layer.patch_embed_proj_w, exp_patch_w_bytes,
                             total_bytes) ||
        !check_range_in_bounds(weights.non_layer.patch_embed_proj_b, e_bytes, total_bytes) ||
        !check_range_in_bounds(weights.non_layer.pos_embed_w, exp_pos_w_bytes, total_bytes)) {
        return WARP_ERR_INVALID_ARG;
    }

    const QwenViTBlockOffsets& bo = weights.block_offsets;
    size_t max_layer = 0U;
    for (const QwenEncoderLayerBlob& blob : weights.layers) {
        if (blob.byte_size == 0U ||
            !check_range_in_bounds(blob.byte_offset, blob.byte_size, total_bytes)) {
            return WARP_ERR_INVALID_ARG;
        }
        if (weights.is_vram_resident && !is_aligned_256(blob.byte_offset)) {
            return WARP_ERR_INVALID_ARG;
        }
        const size_t lim = blob.byte_size;
        if (!check_range_in_bounds(bo.norm1_w, e_bytes, lim) ||
            !check_range_in_bounds(bo.norm1_b, e_bytes, lim) ||
            !check_aligned_range(bo.qkv_w, 3U * ee_bytes, lim) ||
            !check_range_in_bounds(bo.qkv_b, 3U * e_bytes, lim) ||
            !check_aligned_range(bo.proj_w, ee_bytes, lim) ||
            !check_range_in_bounds(bo.proj_b, e_bytes, lim) ||
            !check_range_in_bounds(bo.norm2_w, e_bytes, lim) ||
            !check_range_in_bounds(bo.norm2_b, e_bytes, lim) ||
            !check_aligned_range(bo.mlp_fc1_w, ffn_e_bytes, lim) ||
            !check_range_in_bounds(bo.mlp_fc1_b, ffn_bytes, lim) ||
            !check_aligned_range(bo.mlp_fc2_w, ffn_e_bytes, lim) ||
            !check_range_in_bounds(bo.mlp_fc2_b, e_bytes, lim)) {
            return WARP_ERR_INVALID_ARG;
        }
        max_layer = std::max(max_layer, blob.byte_size);
    }

    if (weights.merger_bytes == 0U ||
        !check_range_in_bounds(weights.merger_offset, weights.merger_bytes, total_bytes)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (weights.is_vram_resident && !is_aligned_256(weights.merger_offset)) {
        return WARP_ERR_INVALID_ARG;
    }
    const QwenViTMergerOffsets& mo = weights.merger_offsets;
    const size_t m_lim = weights.merger_bytes;
    const size_t m_fc1_w_bytes = merged_dim * merged_dim * bf16;
    const size_t m_fc1_b_bytes = merged_dim * bf16;
    const size_t m_fc2_w_bytes = out_d * merged_dim * bf16;
    const size_t m_fc2_b_bytes = out_d * bf16;
    if (!check_range_in_bounds(mo.norm_w, e_bytes, m_lim) ||
        !check_range_in_bounds(mo.norm_b, e_bytes, m_lim) ||
        !check_aligned_range(mo.fc1_w, m_fc1_w_bytes, m_lim) ||
        !check_range_in_bounds(mo.fc1_b, m_fc1_b_bytes, m_lim) ||
        !check_aligned_range(mo.fc2_w, m_fc2_w_bytes, m_lim) ||
        !check_range_in_bounds(mo.fc2_b, m_fc2_b_bytes, m_lim)) {
        return WARP_ERR_INVALID_ARG;
    }

    out_max_layer_bytes = max_layer;
    return WARP_OK;
}

} // namespace

warp_status_t qwen_copy_h2d_async(VmmDevicePtr dst_va, const std::byte* src_host, size_t bytes,
                                  std::span<const QwenPinnedRangeSpan> pinned_ranges,
                                  cudaStream_t stream, size_t max_slice_bytes) noexcept {
    if (bytes == 0U) {
        return WARP_OK;
    }
    if (dst_va == 0ULL || src_host == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }

    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    auto* dst = reinterpret_cast<std::byte*>(static_cast<uintptr_t>(dst_va));
    auto copy_chunked = [&](std::byte* d, const std::byte* s,
                            size_t len) noexcept -> warp_status_t {
        if (max_slice_bytes == 0U || len <= max_slice_bytes) {
            return cuda_to_warp(cudaMemcpyAsync(d, s, len, cudaMemcpyHostToDevice, stream));
        }
        size_t off = 0U;
        while (off < len) {
            const size_t piece = std::min(max_slice_bytes, len - off);
            if (const cudaError_t err =
                    cudaMemcpyAsync(d + off, s + off, piece, cudaMemcpyHostToDevice, stream);
                err != cudaSuccess) {
                return cuda_to_warp(err);
            }
            off += piece;
        }
        return WARP_OK;
    };

    if (pinned_ranges.empty()) {
        return copy_chunked(dst, src_host, bytes);
    }

    const auto it_next =
        std::ranges::upper_bound(pinned_ranges, src_host, std::less<>{},
                                 [](const QwenPinnedRangeSpan& r) noexcept { return r.base; });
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
        if (const warp_status_t st = copy_chunked(dst, cur_src, chunk); st != WARP_OK) {
            return st;
        }
        dst += chunk;
        cur_src += chunk;
        remaining -= chunk;
        ++it;
    }
    return WARP_OK;
}

QwenViTStreamSession::~QwenViTStreamSession() noexcept {
    if (borrow_.valid()) {
        borrow_.reset();
    } else if (has_scratch_mark_ && marked_scratch_ != nullptr) {
        (void)marked_scratch_->reset(scratch_mark_);
        marked_scratch_ = nullptr;
        has_scratch_mark_ = false;
    }
    destroy_events();
}

void QwenViTStreamSession::destroy_events() noexcept {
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

QwenViTBlockDeviceView
QwenViTStreamSession::resolve_block_view(VmmDevicePtr blob_base) const noexcept {
    const QwenViTBlockOffsets& bo = weights_->block_offsets;
    return QwenViTBlockDeviceView{
        .norm1_w = va_to_bf16(blob_base + bo.norm1_w),
        .norm1_b = va_to_bf16(blob_base + bo.norm1_b),
        .qkv_w = va_to_bf16(blob_base + bo.qkv_w),
        .qkv_b = va_to_bf16(blob_base + bo.qkv_b),
        .proj_w = va_to_bf16(blob_base + bo.proj_w),
        .proj_b = va_to_bf16(blob_base + bo.proj_b),
        .norm2_w = va_to_bf16(blob_base + bo.norm2_w),
        .norm2_b = va_to_bf16(blob_base + bo.norm2_b),
        .mlp_fc1_w = va_to_bf16(blob_base + bo.mlp_fc1_w),
        .mlp_fc1_b = va_to_bf16(blob_base + bo.mlp_fc1_b),
        .mlp_fc2_w = va_to_bf16(blob_base + bo.mlp_fc2_w),
        .mlp_fc2_b = va_to_bf16(blob_base + bo.mlp_fc2_b),
    };
}

QwenViTStreamSession::VramMergerView
QwenViTStreamSession::resolve_vram_merger_view(VmmDevicePtr merger_base) const noexcept {
    const QwenViTMergerOffsets& mo = weights_->merger_offsets;
    return VramMergerView{
        .norm_w = va_to_bf16(merger_base + mo.norm_w),
        .norm_b = va_to_bf16(merger_base + mo.norm_b),
        .fc1_w = va_to_bf16(merger_base + mo.fc1_w),
        .fc1_b = va_to_bf16(merger_base + mo.fc1_b),
        .fc2_w = va_to_bf16(merger_base + mo.fc2_w),
        .fc2_b = va_to_bf16(merger_base + mo.fc2_b),
    };
}

QwenViTMergerChunkView
QwenViTStreamSession::resolve_merger_chunk_view(uint32_t chunk_idx,
                                                VmmDevicePtr slot_base) const noexcept {
    QwenViTMergerChunkView v{};
    if (chunk_idx == 0U) {
        v.norm_w = va_to_bf16(slot_base + merger_chunks_.c0_norm_w);
        v.norm_b = va_to_bf16(slot_base + merger_chunks_.c0_norm_b);
        v.fc1_w_half = va_to_bf16(slot_base + merger_chunks_.c0_fc1_w);
        v.fc1_b_half = va_to_bf16(slot_base + merger_chunks_.c0_fc1_b);
    } else if (chunk_idx == 1U) {
        v.fc1_w_half = va_to_bf16(slot_base + merger_chunks_.c1_fc1_w);
        v.fc1_b_half = va_to_bf16(slot_base + merger_chunks_.c1_fc1_b);
    } else {
        v.fc2_w = va_to_bf16(slot_base + merger_chunks_.c2_fc2_w);
        v.fc2_b = va_to_bf16(slot_base + merger_chunks_.c2_fc2_b);
    }
    return v;
}

uint32_t QwenViTStreamSession::merger_chunk_slot(uint32_t chunk_idx) const noexcept {
    const uint32_t s0 = (num_layers_ >= 2U) ? ((num_layers_ - 2U) & 1U) : 1U;
    return ((chunk_idx & 1U) == 0U) ? s0 : (s0 ^ 1U);
}

warp_status_t QwenViTStreamSession::init(const QwenViTWeightSource& weights,
                                         const QwenViTStreamSessionConfig& cfg,
                                         ScratchArena& scratch, ScratchArena* local_act_scratch) {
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
    needs_gpu_fold_ = false;
    merger_chunk0_prefetched_ = false;
    num_layers_ = static_cast<uint32_t>(weights.layers.size());
    marked_scratch_ = nullptr;
    has_scratch_mark_ = false;
    non_layer_view_ = {};
    non_layer_vas_ = {};
    patch_embed_w_raw_ = nullptr;
    fold_dst_va_ = 0ULL;

    const auto e = static_cast<size_t>(cfg.hidden_size);
    const auto out_d = static_cast<size_t>(cfg.out_hidden_size);
    const auto ps = static_cast<size_t>(cfg.patch_size);
    const auto merge = static_cast<size_t>(cfg.spatial_merge_size);
    const size_t bf16 = sizeof(__nv_bfloat16);
    const size_t merged_dim = e * merge * merge;
    const size_t half_merged = merged_dim / 2U;
    const size_t folded_w_bytes = e * 3U * ps * ps * bf16;

    // Plan 2-chunk N-split merger sub-slot layout (each chunk <= 21 MiB < 32 MiB).
    {
        const size_t e_bytes = e * bf16;
        merger_chunks_.fc1_half_w_bytes = half_merged * merged_dim * bf16;
        merger_chunks_.fc1_half_b_bytes = half_merged * bf16;

        size_t c = 0U;
        merger_chunks_.c0_norm_w = c;
        c += align256(e_bytes);
        merger_chunks_.c0_norm_b = c;
        c += align256(e_bytes);
        merger_chunks_.c0_fc1_w = c;
        c += align256(merger_chunks_.fc1_half_w_bytes);
        merger_chunks_.c0_fc1_b = c;
        c += align256(merger_chunks_.fc1_half_b_bytes);
        merger_chunks_.c0_bytes = c;

        c = 0U;
        merger_chunks_.c1_fc1_w = c;
        c += align256(merger_chunks_.fc1_half_w_bytes);
        merger_chunks_.c1_fc1_b = c;
        c += align256(merger_chunks_.fc1_half_b_bytes);
        merger_chunks_.c1_bytes = c;

        c = 0U;
        merger_chunks_.c2_fc2_w = c;
        c += align256(out_d * merged_dim * bf16);
        merger_chunks_.c2_fc2_b = c;
        c += align256(out_d * bf16);
        merger_chunks_.c2_bytes = c;

        merger_chunks_.max_chunk_bytes =
            std::max({merger_chunks_.c0_bytes, merger_chunks_.c1_bytes, merger_chunks_.c2_bytes});
    }

    size_t act_aligned = 0U;
    if (!checked_align_up_pow2(std::max<size_t>(kQwenVisionAlignBytes, cfg.activation_bytes),
                               kQwenVisionAlignBytes, act_aligned)) {
        return WARP_ERR_INVALID_ARG;
    }

    if (is_vram_resident_) {
        const VmmDevicePtr base = weights.vram_base;
        non_layer_view_.patch_embed_b = va_to_bf16(base + weights.non_layer.patch_embed_proj_b);
        non_layer_view_.pos_embed_w = va_to_bf16(base + weights.non_layer.pos_embed_w);

        size_t extra_fold_bytes = 0U;
        if (weights.folded_patch_embed_vram != nullptr) {
            non_layer_view_.patch_embed_w_folded = weights.folded_patch_embed_vram;
        } else {
            needs_gpu_fold_ = true;
            patch_embed_w_raw_ = va_to_bf16(base + weights.non_layer.patch_embed_proj_w);
            extra_fold_bytes = align256(folded_w_bytes);
        }

        vram_layers_.resize(weights.layers.size());
        for (size_t i = 0U; i < weights.layers.size(); ++i) {
            vram_layers_[i] = resolve_block_view(base + weights.layers[i].byte_offset);
        }
        vram_merger_ = resolve_vram_merger_view(base + weights.merger_offset);

        size_t total_transient = 0U;
        if (!checked_add(extra_fold_bytes, act_aligned, total_transient)) {
            return WARP_ERR_INVALID_ARG;
        }

        // Prefer transient VA_Scratch when activations fit; automatically fall back to an
        // activation-only ScopedEncoderBorrow when high-res activations (~769 MiB at 65,536
        // patches) exceed VA_Scratch (~200 MiB transient) — critical for 32 GB FULL_RESIDENT.
        ScratchArena& act_arena = (local_act_scratch != nullptr) ? *local_act_scratch : scratch;
        if (act_arena.remaining_bytes() >= total_transient + kQwenVisionAlignBytes) {
            scratch_mark_ = act_arena.mark();
            marked_scratch_ = &act_arena;
            has_scratch_mark_ = true;
            auto slice = act_arena.alloc(total_transient, kQwenVisionAlignBytes);
            if (!slice.ok()) {
                (void)act_arena.reset(scratch_mark_);
                marked_scratch_ = nullptr;
                has_scratch_mark_ = false;
                return slice.status;
            }
            const VmmDevicePtr slice_base = slice.value->va;
            if (needs_gpu_fold_) {
                fold_dst_va_ = slice_base;
                non_layer_view_.patch_embed_w_folded = va_to_bf16(fold_dst_va_);
            }
            act_base_va_ = slice_base + extra_fold_bytes;
            act_capacity_bytes_ = act_aligned;
            borrowed_pages_ = 0U;
            return WARP_OK;
        }

        const size_t act_pages = (total_transient + kVmmPageBytes - 1U) / kVmmPageBytes;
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

        const VmmDevicePtr borrow_base = borrow_.base_va();
        if (needs_gpu_fold_) {
            fold_dst_va_ = borrow_base;
            non_layer_view_.patch_embed_w_folded = va_to_bf16(fold_dst_va_);
        }
        act_base_va_ = borrow_base + extra_fold_bytes;
        act_capacity_bytes_ = act_aligned;
        return WARP_OK;
    }

    // EncoderRegion mode: carve non-layer weights + two <= 32 MiB double-buffered slots (reused
    // by 2-chunk N-split PatchMerger overlap) + activations.
    size_t cursor = 0U;
    auto push = [&](size_t bytes, size_t& out_off) noexcept -> bool {
        size_t aligned = 0U;
        if (!checked_align_up_pow2(bytes, kQwenVisionAlignBytes, aligned)) {
            return false;
        }
        out_off = cursor;
        return checked_add(cursor, aligned, cursor);
    };

    size_t off_patch_w_raw = 0U;
    size_t off_patch_w_folded = 0U;
    size_t off_patch_b = 0U;
    size_t off_pos_w = 0U;
    size_t off_slot_region = 0U;
    size_t off_act = 0U;

    const bool use_pre_folded_host = (weights.folded_patch_embed_host != nullptr);
    if (use_pre_folded_host) {
        if (!push(folded_w_bytes, off_patch_w_folded)) {
            return WARP_ERR_INVALID_ARG;
        }
    } else {
        needs_gpu_fold_ = true;
        if (!push(weights.non_layer.patch_embed_proj_w_bytes, off_patch_w_raw) ||
            !push(folded_w_bytes, off_patch_w_folded)) {
            return WARP_ERR_INVALID_ARG;
        }
    }

    const size_t half_slot_bytes =
        align256(std::max(max_layer_bytes, merger_chunks_.max_chunk_bytes));
    size_t slot_region_bytes = 0U;
    if (!checked_mul(half_slot_bytes, size_t{2U}, slot_region_bytes)) {
        return WARP_ERR_INVALID_ARG;
    }

    if (!push(e * bf16, off_patch_b) || !push(weights.non_layer.pos_embed_w_bytes, off_pos_w) ||
        !push(slot_region_bytes, off_slot_region) || !push(act_aligned, off_act)) {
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
    if (use_pre_folded_host) {
        non_layer_vas_.patch_embed_w_folded = base + off_patch_w_folded;
        non_layer_view_.patch_embed_w_folded = va_to_bf16(non_layer_vas_.patch_embed_w_folded);
    } else {
        non_layer_vas_.patch_embed_w_raw = base + off_patch_w_raw;
        patch_embed_w_raw_ = va_to_bf16(non_layer_vas_.patch_embed_w_raw);
        non_layer_vas_.patch_embed_w_folded = base + off_patch_w_folded;
        fold_dst_va_ = non_layer_vas_.patch_embed_w_folded;
        non_layer_view_.patch_embed_w_folded = va_to_bf16(fold_dst_va_);
    }

    non_layer_vas_.patch_embed_b = base + off_patch_b;
    non_layer_vas_.pos_embed_w = base + off_pos_w;
    non_layer_view_.patch_embed_b = va_to_bf16(non_layer_vas_.patch_embed_b);
    non_layer_view_.pos_embed_w = va_to_bf16(non_layer_vas_.pos_embed_w);

    slot_va_[0] = base + off_slot_region;
    slot_va_[1] = base + off_slot_region + half_slot_bytes;
    act_base_va_ = base + off_act;
    act_capacity_bytes_ = act_aligned;
    return WARP_OK;
}

warp_status_t QwenViTStreamSession::enqueue_layer_h2d(uint32_t layer_idx, uint32_t slot,
                                                      cudaStream_t copy_stream) const noexcept {
    const QwenEncoderLayerBlob& blob = weights_->layers[static_cast<size_t>(layer_idx)];
    const std::byte* const src = weights_->host_base + blob.byte_offset;
    return qwen_copy_h2d_async(slot_va_[static_cast<size_t>(slot)], src, blob.byte_size,
                               weights_->pinned_ranges, copy_stream, cfg_.max_h2d_slice_bytes);
}

warp_status_t
QwenViTStreamSession::enqueue_merger_chunk_h2d(uint32_t chunk_idx, uint32_t slot,
                                               cudaStream_t copy_stream) const noexcept {
    const std::byte* const m_base = weights_->host_base + weights_->merger_offset;
    const QwenViTMergerOffsets& mo = weights_->merger_offsets;
    const std::span<const QwenPinnedRangeSpan> ranges = weights_->pinned_ranges;
    const VmmDevicePtr dst_base = slot_va_[static_cast<size_t>(slot)];
    const size_t slice_lim = cfg_.max_h2d_slice_bytes;

    const auto e = static_cast<size_t>(cfg_.hidden_size);
    const auto out_d = static_cast<size_t>(cfg_.out_hidden_size);
    const auto merge = static_cast<size_t>(cfg_.spatial_merge_size);
    const size_t bf16 = sizeof(__nv_bfloat16);
    const size_t merged_dim = e * merge * merge;

    if (chunk_idx == 0U) {
        if (const warp_status_t st =
                qwen_copy_h2d_async(dst_base + merger_chunks_.c0_norm_w, m_base + mo.norm_w,
                                    e * bf16, ranges, copy_stream, slice_lim);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st =
                qwen_copy_h2d_async(dst_base + merger_chunks_.c0_norm_b, m_base + mo.norm_b,
                                    e * bf16, ranges, copy_stream, slice_lim);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st = qwen_copy_h2d_async(
                dst_base + merger_chunks_.c0_fc1_w, m_base + mo.fc1_w,
                merger_chunks_.fc1_half_w_bytes, ranges, copy_stream, slice_lim);
            st != WARP_OK) {
            return st;
        }
        return qwen_copy_h2d_async(dst_base + merger_chunks_.c0_fc1_b, m_base + mo.fc1_b,
                                   merger_chunks_.fc1_half_b_bytes, ranges, copy_stream, slice_lim);
    }
    if (chunk_idx == 1U) {
        if (const warp_status_t st = qwen_copy_h2d_async(
                dst_base + merger_chunks_.c1_fc1_w,
                m_base + mo.fc1_w + merger_chunks_.fc1_half_w_bytes,
                merger_chunks_.fc1_half_w_bytes, ranges, copy_stream, slice_lim);
            st != WARP_OK) {
            return st;
        }
        return qwen_copy_h2d_async(dst_base + merger_chunks_.c1_fc1_b,
                                   m_base + mo.fc1_b + merger_chunks_.fc1_half_b_bytes,
                                   merger_chunks_.fc1_half_b_bytes, ranges, copy_stream, slice_lim);
    }
    if (const warp_status_t st =
            qwen_copy_h2d_async(dst_base + merger_chunks_.c2_fc2_w, m_base + mo.fc2_w,
                                out_d * merged_dim * bf16, ranges, copy_stream, slice_lim);
        st != WARP_OK) {
        return st;
    }
    return qwen_copy_h2d_async(dst_base + merger_chunks_.c2_fc2_b, m_base + mo.fc2_b, out_d * bf16,
                               ranges, copy_stream, slice_lim);
}

warp_status_t
QwenViTStreamSession::start_non_layer_and_prefetch(cudaStream_t compute_stream,
                                                   cudaStream_t copy_stream) noexcept {
    if (is_vram_resident_) {
        if (needs_gpu_fold_) {
            return fold_qwen_patch_embed_weight_gpu(cfg_.hidden_size, cfg_.temporal_patch_size,
                                                    cfg_.patch_size, patch_embed_w_raw_,
                                                    va_to_bf16_mut(fold_dst_va_), compute_stream);
        }
        return WARP_OK;
    }

    const std::byte* const h_base = weights_->host_base;
    const std::span<const QwenPinnedRangeSpan> ranges = weights_->pinned_ranges;
    const size_t slice_lim = cfg_.max_h2d_slice_bytes;
    const auto e = static_cast<size_t>(cfg_.hidden_size);
    const auto ps = static_cast<size_t>(cfg_.patch_size);
    const size_t bf16 = sizeof(__nv_bfloat16);

    if (weights_->folded_patch_embed_host != nullptr) {
        const size_t folded_bytes = e * 3U * ps * ps * bf16;
        if (const warp_status_t st = qwen_copy_h2d_async(
                non_layer_vas_.patch_embed_w_folded,
                reinterpret_cast<const std::byte*>(weights_->folded_patch_embed_host), folded_bytes,
                weights_->folded_patch_embed_host_ranges, copy_stream, slice_lim);
            st != WARP_OK) {
            return st;
        }
    } else {
        if (const warp_status_t st = qwen_copy_h2d_async(
                non_layer_vas_.patch_embed_w_raw, h_base + weights_->non_layer.patch_embed_proj_w,
                weights_->non_layer.patch_embed_proj_w_bytes, ranges, copy_stream, slice_lim);
            st != WARP_OK) {
            return st;
        }
    }

    if (const warp_status_t st = qwen_copy_h2d_async(
            non_layer_vas_.patch_embed_b, h_base + weights_->non_layer.patch_embed_proj_b, e * bf16,
            ranges, copy_stream, slice_lim);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = qwen_copy_h2d_async(
            non_layer_vas_.pos_embed_w, h_base + weights_->non_layer.pos_embed_w,
            weights_->non_layer.pos_embed_w_bytes, ranges, copy_stream, slice_lim);
        st != WARP_OK) {
        return st;
    }

    if (const cudaError_t err = cudaEventRecord(compute_done_[0], copy_stream);
        err != cudaSuccess) {
        return cuda_to_warp(err);
    }
    if (const cudaError_t err = cudaStreamWaitEvent(compute_stream, compute_done_[0], 0U);
        err != cudaSuccess) {
        return cuda_to_warp(err);
    }
    pdl_mark_plain_boundary();

    if (needs_gpu_fold_) {
        if (const warp_status_t st = fold_qwen_patch_embed_weight_gpu(
                cfg_.hidden_size, cfg_.temporal_patch_size, cfg_.patch_size, patch_embed_w_raw_,
                va_to_bf16_mut(fold_dst_va_), compute_stream);
            st != WARP_OK) {
            return st;
        }
    }

    if (const warp_status_t st = enqueue_layer_h2d(0U, 0U, copy_stream); st != WARP_OK) {
        return st;
    }
    if (const cudaError_t err = cudaEventRecord(h2d_done_[0], copy_stream); err != cudaSuccess) {
        return cuda_to_warp(err);
    }

    if (num_layers_ > 1U) {
        if (const warp_status_t st = enqueue_layer_h2d(1U, 1U, copy_stream); st != WARP_OK) {
            return st;
        }
        if (const cudaError_t err = cudaEventRecord(h2d_done_[1], copy_stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
    }

    return WARP_OK;
}

warp_status_t QwenViTStreamSession::acquire_layer(uint32_t layer_idx,
                                                  QwenViTBlockDeviceView& out_view,
                                                  cudaStream_t compute_stream) noexcept {
    if (layer_idx >= num_layers_) {
        return WARP_ERR_INVALID_ARG;
    }
    if (is_vram_resident_) {
        out_view = vram_layers_[static_cast<size_t>(layer_idx)];
        return WARP_OK;
    }

    const uint32_t slot = layer_idx & 1U;
    if (const cudaError_t err =
            cudaStreamWaitEvent(compute_stream, h2d_done_[static_cast<size_t>(slot)], 0U);
        err != cudaSuccess) {
        return cuda_to_warp(err);
    }
    pdl_mark_plain_boundary();

    out_view = resolve_block_view(slot_va_[static_cast<size_t>(slot)]);
    return WARP_OK;
}

warp_status_t QwenViTStreamSession::release_layer(uint32_t layer_idx, cudaStream_t compute_stream,
                                                  cudaStream_t copy_stream) noexcept {
    if (is_vram_resident_) {
        return WARP_OK;
    }

    const uint32_t slot = layer_idx & 1U;
    if (const cudaError_t err =
            cudaEventRecord(compute_done_[static_cast<size_t>(slot)], compute_stream);
        err != cudaSuccess) {
        return cuda_to_warp(err);
    }

    if ((layer_idx + 2U) < num_layers_) {
        if (const cudaError_t err =
                cudaStreamWaitEvent(copy_stream, compute_done_[static_cast<size_t>(slot)], 0U);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
        if (const warp_status_t st = enqueue_layer_h2d(layer_idx + 2U, slot, copy_stream);
            st != WARP_OK) {
            return st;
        }
        if (const cudaError_t err =
                cudaEventRecord(h2d_done_[static_cast<size_t>(slot)], copy_stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
    } else if ((layer_idx + 2U) == num_layers_) {
        // Overlap PatchMerger chunk 0 H2D into this dead slot during the final vision block.
        if (const cudaError_t err =
                cudaStreamWaitEvent(copy_stream, compute_done_[static_cast<size_t>(slot)], 0U);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
        if (const warp_status_t st = enqueue_merger_chunk_h2d(0U, slot, copy_stream);
            st != WARP_OK) {
            return st;
        }
        if (const cudaError_t err =
                cudaEventRecord(h2d_done_[static_cast<size_t>(slot)], copy_stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
        merger_chunk0_prefetched_ = true;
    }

    return WARP_OK;
}

warp_status_t QwenViTStreamSession::acquire_merger_chunk(uint32_t chunk_idx,
                                                         QwenViTMergerChunkView& out_view,
                                                         cudaStream_t compute_stream,
                                                         cudaStream_t copy_stream) noexcept {
    if (chunk_idx > 2U) {
        return WARP_ERR_INVALID_ARG;
    }
    if (is_vram_resident_) {
        const auto e = static_cast<size_t>(cfg_.hidden_size);
        const auto merge = static_cast<size_t>(cfg_.spatial_merge_size);
        const size_t merged_dim = e * merge * merge;
        const size_t half_merged = merged_dim / 2U;
        out_view = QwenViTMergerChunkView{};
        if (chunk_idx == 0U) {
            out_view.norm_w = vram_merger_.norm_w;
            out_view.norm_b = vram_merger_.norm_b;
            out_view.fc1_w_half = vram_merger_.fc1_w;
            out_view.fc1_b_half = vram_merger_.fc1_b;
        } else if (chunk_idx == 1U) {
            out_view.fc1_w_half = vram_merger_.fc1_w + (half_merged * merged_dim);
            out_view.fc1_b_half = vram_merger_.fc1_b + half_merged;
        } else {
            out_view.fc2_w = vram_merger_.fc2_w;
            out_view.fc2_b = vram_merger_.fc2_b;
        }
        return WARP_OK;
    }

    const uint32_t slot = merger_chunk_slot(chunk_idx);
    if (chunk_idx == 0U) {
        if (!merger_chunk0_prefetched_) {
            if (const warp_status_t st = enqueue_merger_chunk_h2d(0U, slot, copy_stream);
                st != WARP_OK) {
                return st;
            }
            if (const cudaError_t err =
                    cudaEventRecord(h2d_done_[static_cast<size_t>(slot)], copy_stream);
                err != cudaSuccess) {
                return cuda_to_warp(err);
            }
            merger_chunk0_prefetched_ = true;
        }
        // Immediately prefetch chunk 1 into the other slot (freed by final block) on copy_stream.
        const uint32_t slot1 = merger_chunk_slot(1U);
        if (const cudaError_t err =
                cudaStreamWaitEvent(copy_stream, compute_done_[static_cast<size_t>(slot1)], 0U);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
        if (const warp_status_t st = enqueue_merger_chunk_h2d(1U, slot1, copy_stream);
            st != WARP_OK) {
            return st;
        }
        if (const cudaError_t err =
                cudaEventRecord(h2d_done_[static_cast<size_t>(slot1)], copy_stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
    }

    if (const cudaError_t err =
            cudaStreamWaitEvent(compute_stream, h2d_done_[static_cast<size_t>(slot)], 0U);
        err != cudaSuccess) {
        return cuda_to_warp(err);
    }
    pdl_mark_plain_boundary();

    out_view = resolve_merger_chunk_view(chunk_idx, slot_va_[static_cast<size_t>(slot)]);
    return WARP_OK;
}

warp_status_t QwenViTStreamSession::release_merger_chunk(uint32_t chunk_idx,
                                                         cudaStream_t compute_stream,
                                                         cudaStream_t copy_stream) noexcept {
    if (is_vram_resident_ || chunk_idx >= 2U) {
        return WARP_OK;
    }

    const uint32_t slot = merger_chunk_slot(chunk_idx);
    if (const cudaError_t err =
            cudaEventRecord(compute_done_[static_cast<size_t>(slot)], compute_stream);
        err != cudaSuccess) {
        return cuda_to_warp(err);
    }

    if (chunk_idx == 0U) {
        // Prefetch chunk 2 (fc2) into slot 0 overlapped with chunk 1 compute on slot 1.
        if (const cudaError_t err =
                cudaStreamWaitEvent(copy_stream, compute_done_[static_cast<size_t>(slot)], 0U);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
        if (const warp_status_t st = enqueue_merger_chunk_h2d(2U, slot, copy_stream);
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

void QwenViTStreamSession::finish(bool ok, cudaStream_t compute_stream,
                                  cudaStream_t copy_stream) noexcept {
    if (!ok) {
        if (!is_vram_resident_ && copy_stream != nullptr) {
            (void)cudaStreamSynchronize(copy_stream);
        }
        if (compute_stream != nullptr) {
            (void)cudaStreamSynchronize(compute_stream);
        }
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

} // namespace warp::encoders::qwen_vit
