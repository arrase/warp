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

namespace warp::encoders::gemma4_vit {

inline constexpr size_t kVisionAlignBytes = 256U;

struct PinnedRangeSpan {
    const std::byte* base = nullptr;
    size_t size = 0U;
};

struct EncoderLayerBlob {
    size_t byte_offset = 0U;
    size_t byte_size = 0U;
};

// Byte offsets relative to the start of a single layer's EncoderLayerBlob.
// All GEMM weights must be 256 B-aligned once added to a 256 B-aligned blob base.
struct VisionLayerOffsets {
    size_t input_layernorm = 0U;
    size_t q_norm = 0U;
    size_t k_norm = 0U;
    size_t qkv_proj = 0U; // [3 * E, E] BF16
    size_t o_proj = 0U;   // [E, E] BF16
    size_t post_attention_layernorm = 0U;
    size_t pre_feedforward_layernorm = 0U;
    size_t gate_up_proj = 0U; // [2 * FFN, E] BF16
    size_t down_proj = 0U;    // [E, FFN] BF16
    size_t post_feedforward_layernorm = 0U;
};

// Byte offsets of non-layer weights relative to vram_base (VRAM mode) or host_base (EncoderRegion).
struct VisionNonLayerOffsets {
    size_t input_proj = 0U;               // [E, 3 * patch_size^2] BF16
    size_t input_proj_bytes = 0U;         // Expected: E * 3 * patch_size^2 * 2
    size_t position_embedding_table = 0U; // [2, position_embedding_size, E] BF16
    size_t position_embedding_size = 10240U;
    size_t std_bias = 0U;                // [E] BF16 (used when kStandardize == true)
    size_t std_scale = 0U;               // [E] BF16 (used when kStandardize == true)
    size_t embed_vision_proj = 0U;       // [out_dim, E] BF16
    size_t embed_vision_proj_bytes = 0U; // Expected: out_dim * E * 2
};

// Layer-agnostic vision weight descriptor decoupled from WarpFile and PipelineARuntime.
struct VisionWeightSource {
    bool is_vram_resident = true;

    // VRAM-resident mode (is_vram_resident == true):
    VmmDevicePtr vram_base = 0ULL;
    size_t vram_total_bytes = 0U;

    // Host-pinned EncoderRegion mode (is_vram_resident == false):
    const std::byte* host_base = nullptr;
    size_t host_total_bytes = 0U;
    // Sorted non-overlapping 32 MiB cudaHostRegister slices from PinnedWarpArena.
    // Empty falls back to a single cudaMemcpyAsync within [host_base, host_base + host_total_bytes).
    std::vector<PinnedRangeSpan> pinned_ranges;

    VisionNonLayerOffsets non_layer{};
    VisionLayerOffsets layer_offsets{};
    std::vector<EncoderLayerBlob> layers;
};

struct VisionNonLayerDeviceView {
    const __nv_bfloat16* input_proj = nullptr;
    const __nv_bfloat16* pos_emb_x = nullptr;
    const __nv_bfloat16* pos_emb_y = nullptr;
    const __nv_bfloat16* std_bias = nullptr;
    const __nv_bfloat16* std_scale = nullptr;
    const __nv_bfloat16* embed_vision_proj = nullptr;
};

struct VisionLayerDeviceView {
    const __nv_bfloat16* input_layernorm = nullptr;
    const __nv_bfloat16* q_norm = nullptr;
    const __nv_bfloat16* k_norm = nullptr;
    const __nv_bfloat16* qkv_proj = nullptr;
    const __nv_bfloat16* o_proj = nullptr;
    const __nv_bfloat16* post_attention_layernorm = nullptr;
    const __nv_bfloat16* pre_feedforward_layernorm = nullptr;
    const __nv_bfloat16* gate_up_proj = nullptr;
    const __nv_bfloat16* down_proj = nullptr;
    const __nv_bfloat16* post_feedforward_layernorm = nullptr;
};

// Slice-aware async H2D copy that never straddles two cudaHostRegister registration slices.
[[nodiscard]] warp_status_t vision_copy_h2d_async(VmmDevicePtr dst_va, const std::byte* src_host,
                                                  size_t bytes,
                                                  std::span<const PinnedRangeSpan> pinned_ranges,
                                                  cudaStream_t stream) noexcept;

struct VisionStreamSessionConfig {
    int embed_dim = 0;
    int head_dim = 0;
    int ffn_dim = 0;
    int out_dim = 0;
    int patch_size = 16;
    bool standardize = true;
    int max_x = 0;
    int max_y = 0;
    size_t activation_bytes = 0U;
};

// Manages a single ScopedEncoderBorrow (or transient VA_Scratch slice in VRAM mode),
// carves 256 B-aligned non-layer weights (with active-row sliced pos_emb_table), 2 overlapped
// weight slots, and the activation bump arena, and overlaps host->device layer streaming via
// 4 cudaEventDisableTiming events.
class VisionStreamSession {
  public:
    VisionStreamSession() noexcept = default;
    ~VisionStreamSession() noexcept;

    VisionStreamSession(const VisionStreamSession&) = delete;
    VisionStreamSession& operator=(const VisionStreamSession&) = delete;
    VisionStreamSession(VisionStreamSession&&) = delete;
    VisionStreamSession& operator=(VisionStreamSession&&) = delete;

    [[nodiscard]] warp_status_t init(const VisionWeightSource& weights,
                                     const VisionStreamSessionConfig& cfg, ScratchArena& scratch,
                                     ScratchArena* local_act_scratch = nullptr);

    // Enqueues non-layer H2D + initial layer prefetch (no-op in VRAM-resident mode).
    [[nodiscard]] warp_status_t start_non_layer_and_prefetch(cudaStream_t compute_stream,
                                                             cudaStream_t copy_stream) noexcept;

    // Ensures layer `layer_idx` weights are ready on compute_stream and fills out_view.
    [[nodiscard]] warp_status_t acquire_layer(int layer_idx, VisionLayerDeviceView& out_view,
                                              cudaStream_t compute_stream) noexcept;

    // Marks layer `layer_idx` compute finished on compute_stream and triggers prefetch for l+2.
    [[nodiscard]] warp_status_t release_layer(int layer_idx, cudaStream_t compute_stream,
                                              cudaStream_t copy_stream) noexcept;

    // Releases borrowed EncoderRegion pages (or resets VA_Scratch mark) and records borrow time.
    // On failure (!ok), synchronizes streams before unmapping borrowed pages.
    void finish(bool ok, cudaStream_t compute_stream, cudaStream_t copy_stream) noexcept;

    [[nodiscard]] const VisionNonLayerDeviceView& non_layer_view() const noexcept {
        return non_layer_view_;
    }
    [[nodiscard]] VmmDevicePtr activation_base_va() const noexcept { return act_base_va_; }
    [[nodiscard]] size_t activation_capacity_bytes() const noexcept { return act_capacity_bytes_; }
    [[nodiscard]] size_t borrowed_pages() const noexcept { return borrowed_pages_; }
    [[nodiscard]] uint64_t borrow_time_us() const noexcept { return borrow_time_us_; }
    [[nodiscard]] bool is_vram_resident() const noexcept { return is_vram_resident_; }
    [[nodiscard]] const VisionLayerDeviceView* vram_layer_view(int layer_idx) const noexcept;

  private:
    void destroy_events() noexcept;
    [[nodiscard]] warp_status_t enqueue_layer_h2d(int layer_idx, int slot,
                                                  cudaStream_t copy_stream) const noexcept;
    [[nodiscard]] VisionLayerDeviceView resolve_layer_view(VmmDevicePtr blob_base) const noexcept;

    const VisionWeightSource* weights_ = nullptr;
    VisionStreamSessionConfig cfg_{};
    bool is_vram_resident_ = true;
    int num_layers_ = 0;

    ScratchArena* marked_scratch_ = nullptr;
    bool has_scratch_mark_ = false;
    ScratchMark scratch_mark_{};
    ScopedEncoderBorrow borrow_;
    size_t borrowed_pages_ = 0U;
    uint64_t borrow_time_us_ = 0ULL;

    VisionNonLayerDeviceView non_layer_view_{};
    std::array<VmmDevicePtr, 2U> slot_va_{0ULL, 0ULL};
    VmmDevicePtr act_base_va_ = 0ULL;
    size_t act_capacity_bytes_ = 0U;

    // Non-layer destination VAs inside EncoderRegion (valid when !is_vram_resident_).
    struct NonLayerDeviceVas {
        VmmDevicePtr input_proj = 0ULL;
        VmmDevicePtr pos_emb_x = 0ULL;
        VmmDevicePtr pos_emb_y = 0ULL;
        VmmDevicePtr std_bias = 0ULL;
        VmmDevicePtr std_scale = 0ULL;
        VmmDevicePtr embed_proj = 0ULL;
    };
    NonLayerDeviceVas non_layer_vas_{};

    std::array<cudaEvent_t, 2U> h2d_done_{nullptr, nullptr};
    std::array<cudaEvent_t, 2U> compute_done_{nullptr, nullptr};
    std::vector<VisionLayerDeviceView> vram_layers_;
};

} // namespace warp::encoders::gemma4_vit
