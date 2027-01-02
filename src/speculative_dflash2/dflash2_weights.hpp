#pragma once

#include "dflash2_types.hpp"
#include "warp.h"
#include "warp/hc/hc_types.hpp"
#include "warp/result.hpp"
#include "warp/vmm_arenas.hpp"
#include "warp/warp_format.hpp"
#include "warp/warp_loader.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

namespace warp::speculative_dflash2 {

struct Dflash2LinearWeight {
    const std::byte* codes = nullptr;
    const std::byte* scales = nullptr; // NVFP4: tiled_128x4 UE4M3; FP8: 256 B-aligned device FP32
    float global_scale = 0.0F;
    int64_t n = 0LL;
    int64_t k = 0LL;
    Dflash2BodyCodec codec = Dflash2BodyCodec::Nvfp4Planes;
};

struct Dflash2LayerWeights {
    const __nv_bfloat16* input_layernorm_w = nullptr;
    const __nv_bfloat16* attn_conv_base_w = nullptr;
    const __nv_bfloat16* attn_conv_proj_w = nullptr;

    Dflash2LinearWeight qkv_proj{};
    Dflash2LinearWeight kv_proj_slice{};
    bool has_sliced_kv_proj = false;

    Dflash2LinearWeight q_proj{};
    Dflash2LinearWeight k_proj{};
    Dflash2LinearWeight v_proj{};

    const __nv_bfloat16* q_norm_w = nullptr;
    const __nv_bfloat16* k_norm_w = nullptr;
    Dflash2LinearWeight o_proj{};

    const __nv_bfloat16* post_attention_layernorm_w = nullptr;
    const __nv_bfloat16* mlp_conv_base_w = nullptr;
    const __nv_bfloat16* mlp_conv_proj_w = nullptr;

    Dflash2LinearWeight gate_up_proj{};
    Dflash2LinearWeight gate_proj{};
    Dflash2LinearWeight up_proj{};
    Dflash2LinearWeight down_proj{};
};

// Dedicated 2-VirtualArena + PortableMapped codebook owner for .warp "drafter/dflash2" and
// "drafter/vocab". Maintains 0 B drift against compute_dflash2_footprint / feasibility.cpp and
// releases strictly 0 B VRAM + 0 B Pinned RAM when unmapped via set_mapped(false).
class DFlash2Weights {
  public:
    [[nodiscard]] static Result<std::unique_ptr<DFlash2Weights>>
    create(const WarpFile& warp_file, PhysicalPageReservoir& reservoir, StreamQuiescer& quiescer,
           size_t max_batch, bool start_mapped);

    ~DFlash2Weights() noexcept;

    DFlash2Weights(const DFlash2Weights&) = delete;
    DFlash2Weights& operator=(const DFlash2Weights&) = delete;
    DFlash2Weights(DFlash2Weights&&) = delete;
    DFlash2Weights& operator=(DFlash2Weights&&) = delete;

    [[nodiscard]] warp_status_t set_mapped(bool mapped) noexcept;
    [[nodiscard]] warp_status_t resize_slots(size_t new_max_batch) noexcept;

    [[nodiscard]] warp_status_t cache_mask_embed(const __nv_bfloat16* d_embed_tokens_bf16,
                                                 int32_t vocab_size, int32_t hidden_size,
                                                 cudaStream_t stream) noexcept;
    void invalidate_mask_embed() noexcept { mask_embed_cached_ = false; }

    // Non-blocking event-guarded async upload of dirty dynamic context ring rows into d_row_ids.
    [[nodiscard]] warp_status_t sync_ctx_rows_async(cudaStream_t stream) noexcept;

    [[nodiscard]] const Dflash2Config& config() const noexcept { return config_; }
    [[nodiscard]] const Dflash2Footprint& footprint() const noexcept { return footprint_; }
    [[nodiscard]] const Dflash2VocabTable& vocab_table() const noexcept { return vocab_table_; }
    [[nodiscard]] Dflash2CtxRows& ctx_rows() noexcept { return ctx_rows_; }
    [[nodiscard]] const Dflash2CtxRows& ctx_rows() const noexcept { return ctx_rows_; }
    [[nodiscard]] const hc::LayerTapConfig& layer_tap_config() const noexcept {
        return layer_tap_cfg_;
    }
    [[nodiscard]] const hc::LayerTapLayout& layer_tap_layout() const noexcept {
        return tap_layout_;
    }

    [[nodiscard]] bool is_mapped() const noexcept { return mapped_; }
    [[nodiscard]] bool mask_embed_cached() const noexcept { return mask_embed_cached_; }
    [[nodiscard]] size_t max_batch() const noexcept { return max_batch_; }
    [[nodiscard]] uint64_t slot_ring_bytes() const noexcept {
        return footprint_.vram_slot_ring_bytes;
    }
    [[nodiscard]] uint32_t ring_capacity_cells() const noexcept {
        return static_cast<uint32_t>(footprint_.ring_capacity_cells);
    }
    [[nodiscard]] int64_t ring_slot_stride_elems() const noexcept {
        return ring_slot_stride_elems_;
    }
    [[nodiscard]] uint64_t vram_bytes() const noexcept {
        return (fixed_arena_.mapped_pages() + slots_arena_.mapped_pages()) * kVmmPageBytes;
    }
    [[nodiscard]] uint64_t pinned_bytes() const noexcept {
        return mapped_ ? static_cast<uint64_t>(pinned_codebooks_.size()) : 0ULL;
    }

    [[nodiscard]] const Dflash2LinearWeight& fc() const noexcept { return fc_; }
    [[nodiscard]] const __nv_bfloat16* hidden_norm_w() const noexcept { return hidden_norm_w_; }
    [[nodiscard]] const __nv_bfloat16* final_norm_w() const noexcept { return final_norm_w_; }
    [[nodiscard]] const __nv_bfloat16* selector_hidden_proj_w() const noexcept {
        return selector_hidden_proj_w_;
    }
    [[nodiscard]] const std::vector<Dflash2LayerWeights>& layers() const noexcept {
        return layers_;
    }

    [[nodiscard]] const __nv_bfloat16* d_base_pred_cb() const noexcept { return d_base_pred_cb_; }
    [[nodiscard]] const __nv_bfloat16* d_base_succ_cb() const noexcept { return d_base_succ_cb_; }
    [[nodiscard]] const __nv_bfloat16* d_full_pred_cb() const noexcept { return d_full_pred_cb_; }
    [[nodiscard]] const __nv_bfloat16* d_full_succ_cb() const noexcept { return d_full_succ_cb_; }
    [[nodiscard]] const int32_t* d_col_of() const noexcept { return d_col_of_; }

    [[nodiscard]] std::byte* layer_tap_va() const noexcept {
        return mapped_ ? d_layer_tap_va_ : nullptr;
    }
    [[nodiscard]] const __nv_bfloat16* d_prefill_tap_lane() const noexcept {
        return mapped_ ? reinterpret_cast<const __nv_bfloat16*>(d_layer_tap_va_ +
                                                                tap_layout_.prefill_lane_offset)
                       : nullptr;
    }
    [[nodiscard]] const __nv_bfloat16* d_decode_tap_lane() const noexcept {
        return mapped_ ? reinterpret_cast<const __nv_bfloat16*>(d_layer_tap_va_ +
                                                                tap_layout_.decode_lane_offset)
                       : nullptr;
    }

    [[nodiscard]] int32_t* d_row_ids() const noexcept { return d_row_ids_; }
    [[nodiscard]] __nv_bfloat16* d_mask_embed() const noexcept { return d_mask_embed_; }
    [[nodiscard]] const float* d_beta_zero() const noexcept { return d_beta_zero_; }
    [[nodiscard]] std::byte* drafter_scratch_va() const noexcept { return d_drafter_scratch_va_; }
    [[nodiscard]] size_t drafter_scratch_bytes() const noexcept { return drafter_scratch_bytes_; }

    [[nodiscard]] __nv_bfloat16* layer_ring_k(uint32_t layer_idx,
                                              size_t slot_idx = 0U) const noexcept;
    [[nodiscard]] __nv_bfloat16* layer_ring_v(uint32_t layer_idx,
                                              size_t slot_idx = 0U) const noexcept;

    [[nodiscard]] VirtualArena* fixed_arena() noexcept {
        return fixed_arena_.valid() ? &fixed_arena_ : nullptr;
    }
    [[nodiscard]] VirtualArena* slots_arena() noexcept {
        return slots_arena_.valid() ? &slots_arena_ : nullptr;
    }

  private:
    struct PrivateTag {};

  public:
    explicit DFlash2Weights(PrivateTag) noexcept {}

  private:
    [[nodiscard]] warp_status_t map_and_load_from_file(const WarpFile& wf) noexcept;
    void release_ctx_staging() noexcept;
    void unmap_all_rollback() noexcept;

    std::filesystem::path warp_path_;
    PhysicalPageReservoir* reservoir_ = nullptr;
    StreamQuiescer* quiescer_ = nullptr;
    uint64_t section_offset_ = 0ULL;
    uint64_t section_size_ = 0ULL;
    uint64_t pred_cb_rel_offset_ = 0ULL;
    uint64_t succ_cb_rel_offset_ = 0ULL;

    Dflash2Config config_{};
    Dflash2Footprint footprint_{};
    Dflash2VocabTable vocab_table_{};
    Dflash2CtxRows ctx_rows_{};
    hc::LayerTapConfig layer_tap_cfg_{};
    hc::LayerTapLayout tap_layout_{};

    size_t max_batch_ = 1U;
    int64_t per_layer_kv_elems_ = 0LL;
    int64_t ring_slot_stride_elems_ = 0LL;

    VirtualArena fixed_arena_;
    VirtualArena slots_arena_;
    PinnedWarpArena pinned_codebooks_;
    bool mapped_ = false;
    bool mask_embed_cached_ = false;

    Dflash2LinearWeight fc_{};
    const __nv_bfloat16* hidden_norm_w_ = nullptr;
    const __nv_bfloat16* final_norm_w_ = nullptr;
    const __nv_bfloat16* selector_hidden_proj_w_ = nullptr;
    std::vector<Dflash2LayerWeights> layers_;

    std::vector<float> fp8_host_scales_;
    std::byte* d_fp8_scales_ = nullptr;

    std::byte* d_layer_tap_va_ = nullptr;
    __nv_bfloat16* d_base_pred_cb_ = nullptr;
    __nv_bfloat16* d_base_succ_cb_ = nullptr;
    const __nv_bfloat16* d_full_pred_cb_ = nullptr;
    const __nv_bfloat16* d_full_succ_cb_ = nullptr;
    int32_t* d_col_of_ = nullptr;

    std::byte* d_working_scratch_va_ = nullptr;
    size_t working_scratch_bytes_ = 0U;
    int32_t* d_row_ids_ = nullptr;
    __nv_bfloat16* d_mask_embed_ = nullptr;
    float* d_beta_zero_ = nullptr;
    std::byte* d_drafter_scratch_va_ = nullptr;
    size_t drafter_scratch_bytes_ = 0U;

    // Tiny pinned host buffer + event for non-blocking dynamic context ring H2D upload.
    int32_t* h_ctx_ring_stage_ = nullptr;
    cudaEvent_t ev_ctx_rows_done_ = nullptr;
    bool ctx_stage_in_flight_ = false;
    uint64_t ctx_stage_gen_ = 0ULL;
};

} // namespace warp::speculative_dflash2
