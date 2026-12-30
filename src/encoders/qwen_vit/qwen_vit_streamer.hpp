#pragma once

#include "warp.h"
#include "warp/vmm_arenas.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace warp::encoders::qwen_vit {

inline constexpr size_t kQwenVisionAlignBytes = 256U;

struct QwenPinnedRangeSpan {
    const std::byte* base = nullptr;
    size_t size = 0U;
};

struct QwenEncoderLayerBlob {
    size_t byte_offset = 0U;
    size_t byte_size = 0U;
};

// Byte offsets of non-layer weights relative to vram_base (VRAM mode) or host_base (EncoderRegion).
struct QwenViTNonLayerOffsets {
    size_t patch_embed_proj_w = 0U;       // [hidden, 3, T, P, P] BF16
    size_t patch_embed_proj_w_bytes = 0U; // Expected: hidden * 3 * T * P * P * 2
    size_t patch_embed_proj_b = 0U;       // [hidden] BF16
    size_t pos_embed_w = 0U;              // [num_position_embeddings, hidden] BF16
    size_t pos_embed_w_bytes = 0U;        // Expected: num_position_embeddings * hidden * 2
};

// Byte offsets relative to the start of a single block's QwenEncoderLayerBlob.
// All GEMM weights must be 256 B-aligned once added to a 256 B-aligned blob base.
struct QwenViTBlockOffsets {
    size_t norm1_w = 0U;   // [hidden] BF16
    size_t norm1_b = 0U;   // [hidden] BF16
    size_t qkv_w = 0U;     // [3 * hidden, hidden] BF16
    size_t qkv_b = 0U;     // [3 * hidden] BF16
    size_t proj_w = 0U;    // [hidden, hidden] BF16
    size_t proj_b = 0U;    // [hidden] BF16
    size_t norm2_w = 0U;   // [hidden] BF16
    size_t norm2_b = 0U;   // [hidden] BF16
    size_t mlp_fc1_w = 0U; // [intermediate, hidden] BF16
    size_t mlp_fc1_b = 0U; // [intermediate] BF16
    size_t mlp_fc2_w = 0U; // [hidden, intermediate] BF16
    size_t mlp_fc2_b = 0U; // [hidden] BF16
};

// Byte offsets relative to merger_offset.
struct QwenViTMergerOffsets {
    size_t norm_w = 0U; // [hidden] BF16
    size_t norm_b = 0U; // [hidden] BF16
    size_t fc1_w = 0U;  // [merged_hidden, merged_hidden] BF16
    size_t fc1_b = 0U;  // [merged_hidden] BF16
    size_t fc2_w = 0U;  // [out_hidden, merged_hidden] BF16
    size_t fc2_b = 0U;  // [out_hidden] BF16
};

// Layer-agnostic QwenViT weight descriptor decoupled from WarpFile and PipelineARuntime.
struct QwenViTWeightSource {
    bool is_vram_resident = true;

    // VRAM-resident mode (is_vram_resident == true):
    VmmDevicePtr vram_base = 0ULL;
    size_t vram_total_bytes = 0U;

    // Host-pinned EncoderRegion mode (is_vram_resident == false):
    const std::byte* host_base = nullptr;
    size_t host_total_bytes = 0U;
    // Sorted non-overlapping 32 MiB cudaHostRegister slices from PinnedWarpArena.
    // Empty falls back to a single cudaMemcpyAsync within [host_base, host_base + host_total_bytes).
    std::vector<QwenPinnedRangeSpan> pinned_ranges;

    QwenViTNonLayerOffsets non_layer{};
    QwenViTBlockOffsets block_offsets{};
    std::vector<QwenEncoderLayerBlob> layers;

    size_t merger_offset = 0U;
    size_t merger_bytes = 0U;
    QwenViTMergerOffsets merger_offsets{};

    // Optional pre-folded Conv3d->Conv2d HWC [hidden, 3 * patch_size^2] BF16 weights
    // (W_t0 + W_t1) computed once on load so encode() avoids re-folding while .warp stays untouched.
    // When nullptr, QwenViTStreamSession folds on GPU (< 0.05 ms).
    const __nv_bfloat16* folded_patch_embed_vram = nullptr;
    const __nv_bfloat16* folded_patch_embed_host = nullptr;
    std::vector<QwenPinnedRangeSpan> folded_patch_embed_host_ranges;
};

struct QwenViTNonLayerDeviceView {
    const __nv_bfloat16* patch_embed_w_folded = nullptr;
    const __nv_bfloat16* patch_embed_b = nullptr;
    const __nv_bfloat16* pos_embed_w = nullptr;
};

struct QwenViTBlockDeviceView {
    const __nv_bfloat16* norm1_w = nullptr;
    const __nv_bfloat16* norm1_b = nullptr;
    const __nv_bfloat16* qkv_w = nullptr;
    const __nv_bfloat16* qkv_b = nullptr;
    const __nv_bfloat16* proj_w = nullptr;
    const __nv_bfloat16* proj_b = nullptr;
    const __nv_bfloat16* norm2_w = nullptr;
    const __nv_bfloat16* norm2_b = nullptr;
    const __nv_bfloat16* mlp_fc1_w = nullptr;
    const __nv_bfloat16* mlp_fc1_b = nullptr;
    const __nv_bfloat16* mlp_fc2_w = nullptr;
    const __nv_bfloat16* mlp_fc2_b = nullptr;
};

struct QwenViTMergerChunkView {
    const __nv_bfloat16* norm_w = nullptr;
    const __nv_bfloat16* norm_b = nullptr;
    const __nv_bfloat16* fc1_w_half = nullptr;
    const __nv_bfloat16* fc1_b_half = nullptr;
    const __nv_bfloat16* fc2_w = nullptr;
    const __nv_bfloat16* fc2_b = nullptr;
};

// Slice-aware async H2D copy that never straddles two cudaHostRegister registration slices and
// optionally caps each cudaMemcpyAsync slice to max_slice_bytes (0 = unlimited) so high-priority
// Pipeline B H2D packets can interleave on the GPU Copy Engine.
[[nodiscard]] warp_status_t qwen_copy_h2d_async(VmmDevicePtr dst_va, const std::byte* src_host,
                                                size_t bytes,
                                                std::span<const QwenPinnedRangeSpan> pinned_ranges,
                                                cudaStream_t stream,
                                                size_t max_slice_bytes = 0U) noexcept;

// Folds Conv3d patch_embed.proj.weight [hidden, 3, T, P, P] across T into HWC [hidden, P*P*3] BF16.
[[nodiscard]] warp_status_t
fold_qwen_patch_embed_weight_host(uint32_t hidden_size, uint32_t temporal_patch_size,
                                  uint32_t patch_size, const __nv_bfloat16* src_conv3d,
                                  __nv_bfloat16* dst_folded_hwc) noexcept;

[[nodiscard]] warp_status_t
fold_qwen_patch_embed_weight_gpu(uint32_t hidden_size, uint32_t temporal_patch_size,
                                 uint32_t patch_size, const __nv_bfloat16* d_src_conv3d,
                                 __nv_bfloat16* d_dst_folded_hwc, cudaStream_t stream) noexcept;

struct QwenViTStreamSessionConfig {
    uint32_t hidden_size = 1152U;
    uint32_t intermediate_size = 4304U;
    uint32_t out_hidden_size = 2048U;
    uint32_t patch_size = 16U;
    uint32_t spatial_merge_size = 2U;
    uint32_t temporal_patch_size = 2U;
    uint32_t num_position_embeddings = 2304U;
    size_t activation_bytes = 0U;
    size_t max_h2d_slice_bytes = 0U;
};

// Manages VRAM-resident activation allocation (falling back automatically to activation-only
// ScopedEncoderBorrow when activations exceed VA_Scratch) or EncoderRegion double-slot streaming
// with <= 32 MiB/slot reused by 2-chunk N-split PatchMerger overlap.
class QwenViTStreamSession {
  public:
    QwenViTStreamSession() noexcept = default;
    ~QwenViTStreamSession() noexcept;

    QwenViTStreamSession(const QwenViTStreamSession&) = delete;
    QwenViTStreamSession& operator=(const QwenViTStreamSession&) = delete;
    QwenViTStreamSession(QwenViTStreamSession&&) = delete;
    QwenViTStreamSession& operator=(QwenViTStreamSession&&) = delete;

    [[nodiscard]] warp_status_t init(const QwenViTWeightSource& weights,
                                     const QwenViTStreamSessionConfig& cfg, ScratchArena& scratch,
                                     ScratchArena* local_act_scratch = nullptr);

    // Enqueues non-layer H2D + optional GPU Conv3d fold + Layer 0/1 prefetch.
    [[nodiscard]] warp_status_t start_non_layer_and_prefetch(cudaStream_t compute_stream,
                                                             cudaStream_t copy_stream) noexcept;

    // Ensures block `layer_idx` weights are ready on compute_stream and fills out_view.
    [[nodiscard]] warp_status_t acquire_layer(uint32_t layer_idx, QwenViTBlockDeviceView& out_view,
                                              cudaStream_t compute_stream) noexcept;

    // Marks block `layer_idx` compute finished on compute_stream and triggers prefetch for l+2
    // (or PatchMerger chunk 0 when l == num_layers - 2).
    [[nodiscard]] warp_status_t release_layer(uint32_t layer_idx, cudaStream_t compute_stream,
                                              cudaStream_t copy_stream) noexcept;

    // 2-chunk N-split PatchMerger streaming (chunk 0: norm+fc1_half0, 1: fc1_half1, 2: fc2).
    [[nodiscard]] warp_status_t acquire_merger_chunk(uint32_t chunk_idx,
                                                     QwenViTMergerChunkView& out_view,
                                                     cudaStream_t compute_stream,
                                                     cudaStream_t copy_stream) noexcept;

    [[nodiscard]] warp_status_t release_merger_chunk(uint32_t chunk_idx,
                                                     cudaStream_t compute_stream,
                                                     cudaStream_t copy_stream) noexcept;

    // Releases borrowed EncoderRegion pages (or resets VA_Scratch mark) and records borrow time.
    void finish(bool ok, cudaStream_t compute_stream, cudaStream_t copy_stream) noexcept;

    [[nodiscard]] const QwenViTNonLayerDeviceView& non_layer_view() const noexcept {
        return non_layer_view_;
    }
    [[nodiscard]] VmmDevicePtr activation_base_va() const noexcept { return act_base_va_; }
    [[nodiscard]] size_t activation_capacity_bytes() const noexcept { return act_capacity_bytes_; }
    [[nodiscard]] size_t borrowed_pages() const noexcept { return borrowed_pages_; }
    [[nodiscard]] uint64_t borrow_time_us() const noexcept { return borrow_time_us_; }
    [[nodiscard]] bool is_vram_resident() const noexcept { return is_vram_resident_; }

  private:
    struct MergerChunkLayout {
        size_t c0_norm_w = 0U;
        size_t c0_norm_b = 0U;
        size_t c0_fc1_w = 0U;
        size_t c0_fc1_b = 0U;
        size_t c0_bytes = 0U;

        size_t c1_fc1_w = 0U;
        size_t c1_fc1_b = 0U;
        size_t c1_bytes = 0U;

        size_t c2_fc2_w = 0U;
        size_t c2_fc2_b = 0U;
        size_t c2_bytes = 0U;

        size_t fc1_half_w_bytes = 0U;
        size_t fc1_half_b_bytes = 0U;
        size_t max_chunk_bytes = 0U;
    };

    struct VramMergerView {
        const __nv_bfloat16* norm_w = nullptr;
        const __nv_bfloat16* norm_b = nullptr;
        const __nv_bfloat16* fc1_w = nullptr;
        const __nv_bfloat16* fc1_b = nullptr;
        const __nv_bfloat16* fc2_w = nullptr;
        const __nv_bfloat16* fc2_b = nullptr;
    };

    void destroy_events() noexcept;
    [[nodiscard]] warp_status_t enqueue_layer_h2d(uint32_t layer_idx, uint32_t slot,
                                                  cudaStream_t copy_stream) const noexcept;
    [[nodiscard]] warp_status_t enqueue_merger_chunk_h2d(uint32_t chunk_idx, uint32_t slot,
                                                         cudaStream_t copy_stream) const noexcept;
    [[nodiscard]] QwenViTBlockDeviceView resolve_block_view(VmmDevicePtr blob_base) const noexcept;
    [[nodiscard]] VramMergerView resolve_vram_merger_view(VmmDevicePtr merger_base) const noexcept;
    [[nodiscard]] QwenViTMergerChunkView
    resolve_merger_chunk_view(uint32_t chunk_idx, VmmDevicePtr slot_base) const noexcept;
    [[nodiscard]] uint32_t merger_chunk_slot(uint32_t chunk_idx) const noexcept;

    const QwenViTWeightSource* weights_ = nullptr;
    QwenViTStreamSessionConfig cfg_{};
    MergerChunkLayout merger_chunks_{};
    bool is_vram_resident_ = true;
    bool needs_gpu_fold_ = false;
    bool merger_chunk0_prefetched_ = false;
    uint32_t num_layers_ = 0U;

    ScratchArena* marked_scratch_ = nullptr;
    bool has_scratch_mark_ = false;
    ScratchMark scratch_mark_{};
    ScopedEncoderBorrow borrow_;
    size_t borrowed_pages_ = 0U;
    uint64_t borrow_time_us_ = 0ULL;

    QwenViTNonLayerDeviceView non_layer_view_{};
    const __nv_bfloat16* patch_embed_w_raw_ = nullptr;
    VmmDevicePtr fold_dst_va_ = 0ULL;
    std::array<VmmDevicePtr, 2U> slot_va_{0ULL, 0ULL};
    VmmDevicePtr act_base_va_ = 0ULL;
    size_t act_capacity_bytes_ = 0U;

    struct NonLayerDeviceVas {
        VmmDevicePtr patch_embed_w_raw = 0ULL;
        VmmDevicePtr patch_embed_w_folded = 0ULL;
        VmmDevicePtr patch_embed_b = 0ULL;
        VmmDevicePtr pos_embed_w = 0ULL;
    };
    NonLayerDeviceVas non_layer_vas_{};

    std::array<cudaEvent_t, 2U> h2d_done_{nullptr, nullptr};
    std::array<cudaEvent_t, 2U> compute_done_{nullptr, nullptr};
    std::vector<QwenViTBlockDeviceView> vram_layers_;
    VramMergerView vram_merger_{};
};

} // namespace warp::encoders::qwen_vit
