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

namespace warp::encoders::usm_conformer {

inline constexpr size_t kAudioAlignBytes = 256U;

struct PinnedRangeSpan {
    const std::byte* base = nullptr;
    size_t size = 0U;
};

struct EncoderLayerBlob {
    size_t byte_offset = 0U;
    size_t byte_size = 0U;
};

// Byte offsets of a single Gemma4ClippableLinear (weight + 4 BF16 clamp scalars) relative to its
// layer's EncoderLayerBlob.
struct ClippableLinearOffsets {
    size_t weight = 0U;
    size_t input_min = 0U;
    size_t input_max = 0U;
    size_t output_min = 0U;
    size_t output_max = 0U;
};

struct AudioFfnOffsets {
    size_t pre_layer_norm = 0U;
    ClippableLinearOffsets ffw_layer_1{};
    ClippableLinearOffsets ffw_layer_2{};
    size_t post_layer_norm = 0U;
};

// Byte offsets relative to the start of a single layer's EncoderLayerBlob (62 tensors/layer).
// All GEMM weights must be 256 B-aligned once added to a 256 B-aligned blob base.
struct AudioLayerOffsets {
    AudioFfnOffsets feed_forward1{};
    size_t norm_pre_attn = 0U;
    size_t per_dim_scale = 0U;
    ClippableLinearOffsets q_proj{};
    ClippableLinearOffsets k_proj{};
    ClippableLinearOffsets v_proj{};
    size_t relative_k_proj = 0U;
    ClippableLinearOffsets post{};
    size_t norm_post_attn = 0U;
    size_t lconv_pre_layer_norm = 0U;
    ClippableLinearOffsets lconv_linear_start{};
    size_t lconv_depthwise_conv1d = 0U;
    size_t lconv_conv_norm = 0U;
    ClippableLinearOffsets lconv_linear_end{};
    AudioFfnOffsets feed_forward2{};
    size_t norm_out = 0U;
};

// Byte offsets of non-layer audio weights relative to vram_base (VRAM mode) or host_base
// (EncoderRegion mode).
struct AudioNonLayerOffsets {
    size_t sscp_layer0_conv = 0U;   // [C0, 1, 3, 3] BF16
    size_t sscp_layer0_norm = 0U;   // [C0] BF16
    size_t sscp_layer1_conv = 0U;   // [C1, C0, 3, 3] BF16
    size_t sscp_layer1_norm = 0U;   // [C1] BF16
    size_t sscp_input_proj = 0U;    // [E, (F/4) * C1] BF16
    size_t output_proj_weight = 0U; // [output_proj_dims, E] BF16
    size_t output_proj_bias = 0U;   // [output_proj_dims] BF16
    size_t embed_audio_proj = 0U;   // [out_dim, output_proj_dims] BF16
};

// Layer-agnostic audio weight descriptor decoupled from WarpFile and PipelineARuntime.
struct AudioWeightSource {
    bool is_vram_resident = true;

    // VRAM-resident mode (is_vram_resident == true):
    VmmDevicePtr vram_base = 0ULL;
    size_t vram_total_bytes = 0U;

    // Host-pinned EncoderRegion mode (is_vram_resident == false):
    const std::byte* host_base = nullptr;
    size_t host_total_bytes = 0U;
    // Sorted non-overlapping 32 MiB cudaHostRegister slices from PinnedWarpArena.
    // Empty falls back to a single cudaMemcpyAsync within [host_base, host_base + total).
    std::vector<PinnedRangeSpan> pinned_ranges;

    AudioNonLayerOffsets non_layer{};
    AudioLayerOffsets layer_offsets{};
    std::vector<EncoderLayerBlob> layers;
};

struct ClippableLinearDeviceView {
    const __nv_bfloat16* weight = nullptr;
    const __nv_bfloat16* input_min = nullptr;
    const __nv_bfloat16* input_max = nullptr;
    const __nv_bfloat16* output_min = nullptr;
    const __nv_bfloat16* output_max = nullptr;
};

struct AudioFfnDeviceView {
    const __nv_bfloat16* pre_layer_norm = nullptr;
    ClippableLinearDeviceView ffw_layer_1{};
    ClippableLinearDeviceView ffw_layer_2{};
    const __nv_bfloat16* post_layer_norm = nullptr;
};

struct AudioNonLayerDeviceView {
    const __nv_bfloat16* sscp_layer0_conv = nullptr;
    const __nv_bfloat16* sscp_layer0_norm = nullptr;
    const __nv_bfloat16* sscp_layer1_conv = nullptr;
    const __nv_bfloat16* sscp_layer1_norm = nullptr;
    const __nv_bfloat16* sscp_input_proj = nullptr;
    const __nv_bfloat16* output_proj_weight = nullptr;
    const __nv_bfloat16* output_proj_bias = nullptr;
    const __nv_bfloat16* embed_audio_proj = nullptr;
};

struct AudioLayerDeviceView {
    AudioFfnDeviceView feed_forward1{};
    const __nv_bfloat16* norm_pre_attn = nullptr;
    const __nv_bfloat16* per_dim_scale = nullptr;
    ClippableLinearDeviceView q_proj{};
    ClippableLinearDeviceView k_proj{};
    ClippableLinearDeviceView v_proj{};
    const __nv_bfloat16* relative_k_proj = nullptr;
    ClippableLinearDeviceView post{};
    const __nv_bfloat16* norm_post_attn = nullptr;
    const __nv_bfloat16* lconv_pre_layer_norm = nullptr;
    ClippableLinearDeviceView lconv_linear_start{};
    const __nv_bfloat16* lconv_depthwise_conv1d = nullptr;
    const __nv_bfloat16* lconv_conv_norm = nullptr;
    ClippableLinearDeviceView lconv_linear_end{};
    AudioFfnDeviceView feed_forward2{};
    const __nv_bfloat16* norm_out = nullptr;
};

// Slice-aware async H2D copy that never straddles two cudaHostRegister registration slices.
[[nodiscard]] warp_status_t audio_copy_h2d_async(VmmDevicePtr dst_va, const std::byte* src_host,
                                                 size_t bytes,
                                                 std::span<const PinnedRangeSpan> pinned_ranges,
                                                 cudaStream_t stream) noexcept;

struct AudioStreamSessionConfig {
    int hidden_size = 1024;
    int head_dim = 128;
    int ffn_dim = 4096;
    int output_proj_dims = 1536;
    int out_dim = 512;
    int feature_size = 128;
    int subsampling_c0 = 128;
    int subsampling_c1 = 32;
    int conv_kernel_size = 5;
    size_t activation_bytes = 0U;
};

// Manages dual residency for UsmConformerAudio:
// - VRAM-resident mode: allocates transient activations from pipeline-local local_act_scratch
//   (never touching encoder_region_scratch's unmutexed transient slab; falls back to a thread-safe
//   activation-only EncoderRegion borrow only if local_act_scratch lacks capacity).
// - EncoderRegion mode: acquires a single ScopedEncoderBorrow from encoder_region_scratch, carves
//   256 B-aligned non-layer weights + 2 overlapped layer slots + activation bump arena, and
//   overlaps host->device layer streaming via 4 cudaEventDisableTiming events.
class AudioStreamSession {
  public:
    AudioStreamSession() noexcept = default;
    ~AudioStreamSession() noexcept;

    AudioStreamSession(const AudioStreamSession&) = delete;
    AudioStreamSession& operator=(const AudioStreamSession&) = delete;
    AudioStreamSession(AudioStreamSession&&) = delete;
    AudioStreamSession& operator=(AudioStreamSession&&) = delete;

    [[nodiscard]] warp_status_t init(const AudioWeightSource& weights,
                                     const AudioStreamSessionConfig& cfg,
                                     ScratchArena* encoder_region_scratch,
                                     ScratchArena* local_act_scratch);

    // Enqueues non-layer H2D + initial layer prefetch (no-op in VRAM-resident mode).
    [[nodiscard]] warp_status_t start_non_layer_and_prefetch(cudaStream_t compute_stream,
                                                             cudaStream_t copy_stream) noexcept;

    // Ensures layer `layer_idx` weights are ready on compute_stream and fills out_view.
    [[nodiscard]] warp_status_t acquire_layer(int layer_idx, AudioLayerDeviceView& out_view,
                                              cudaStream_t compute_stream) noexcept;

    // Marks layer `layer_idx` compute finished on compute_stream and triggers prefetch for l+2.
    [[nodiscard]] warp_status_t release_layer(int layer_idx, cudaStream_t compute_stream,
                                              cudaStream_t copy_stream) noexcept;

    // Releases borrowed EncoderRegion pages (or resets local_act_scratch mark) and records borrow
    // time. On failure (!ok), synchronizes streams before unmapping borrowed pages.
    void finish(bool ok, cudaStream_t compute_stream, cudaStream_t copy_stream) noexcept;

    [[nodiscard]] const AudioNonLayerDeviceView& non_layer_view() const noexcept {
        return non_layer_view_;
    }
    [[nodiscard]] VmmDevicePtr activation_base_va() const noexcept { return act_base_va_; }
    [[nodiscard]] size_t activation_capacity_bytes() const noexcept { return act_capacity_bytes_; }
    [[nodiscard]] size_t borrowed_pages() const noexcept { return borrowed_pages_; }
    [[nodiscard]] uint64_t borrow_time_us() const noexcept { return borrow_time_us_; }
    [[nodiscard]] bool is_vram_resident() const noexcept { return is_vram_resident_; }
    [[nodiscard]] const AudioLayerDeviceView* vram_layer_view(int layer_idx) const noexcept;

  private:
    void destroy_events() noexcept;
    [[nodiscard]] warp_status_t enqueue_layer_h2d(int layer_idx, int slot,
                                                  cudaStream_t copy_stream) const noexcept;
    [[nodiscard]] AudioLayerDeviceView resolve_layer_view(VmmDevicePtr blob_base) const noexcept;

    const AudioWeightSource* weights_ = nullptr;
    AudioStreamSessionConfig cfg_{};
    bool is_vram_resident_ = true;
    int num_layers_ = 0;

    ScratchArena* local_scratch_ = nullptr;
    bool has_scratch_mark_ = false;
    ScratchMark scratch_mark_{};
    ScopedEncoderBorrow borrow_;
    size_t borrowed_pages_ = 0U;
    uint64_t borrow_time_us_ = 0ULL;

    AudioNonLayerDeviceView non_layer_view_{};
    std::array<VmmDevicePtr, 2U> slot_va_{0ULL, 0ULL};
    VmmDevicePtr act_base_va_ = 0ULL;
    size_t act_capacity_bytes_ = 0U;

    struct NonLayerDeviceVas {
        VmmDevicePtr sscp_layer0_conv = 0ULL;
        VmmDevicePtr sscp_layer0_norm = 0ULL;
        VmmDevicePtr sscp_layer1_conv = 0ULL;
        VmmDevicePtr sscp_layer1_norm = 0ULL;
        VmmDevicePtr sscp_input_proj = 0ULL;
        VmmDevicePtr output_proj_weight = 0ULL;
        VmmDevicePtr output_proj_bias = 0ULL;
        VmmDevicePtr embed_audio_proj = 0ULL;
    };
    NonLayerDeviceVas non_layer_vas_{};

    std::array<cudaEvent_t, 2U> h2d_done_{nullptr, nullptr};
    std::array<cudaEvent_t, 2U> compute_done_{nullptr, nullptr};
    std::vector<AudioLayerDeviceView> vram_layers_;
};

} // namespace warp::encoders::usm_conformer
