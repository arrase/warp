#pragma once

#include "warp.h"
#include "warp/warp_convert.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>

namespace warp::speculative_dflash2 {

inline constexpr uint32_t kDflash2BlockSize = 8U;
inline constexpr uint32_t kDflash2DraftTokens = kDflash2BlockSize - 1U;
inline constexpr uint32_t kDflash2ConvKernelSize = 2U;
inline constexpr uint32_t kDflash2ConvGroupSize = 16U;
inline constexpr uint32_t kDflash2SelectorTopK = 16U;
inline constexpr uint32_t kDflash2MaxTargetLayers = 8U;
inline constexpr uint32_t kDflash2MaxLayers = 4096U;
inline constexpr uint32_t kDflash2DefaultPromptCtxCap = 768U;
inline constexpr uint32_t kDflash2DefaultTapPrefillCap = 512U;
inline constexpr uint32_t kDflash2DefaultTapDecodeCap = 16U;
inline constexpr uint64_t kDflash2WorkingScratchBytes = 4ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kDflash2MaxRows = uint64_t{1} << 20U;
inline constexpr uint64_t kDflash2MaxK = uint64_t{1} << 24U;

struct Dflash2NormRopeConfig {
    bool use_gemma_norm = false;
    float rms_norm_eps = 1.0e-6F;
    float rope_theta = 1.0e7F;
    float partial_rotary_factor = 1.0F;
};

struct Dflash2ConvSelectorConfig {
    uint32_t conv_kernel_size = kDflash2ConvKernelSize;
    uint32_t conv_group_size = kDflash2ConvGroupSize;
    uint32_t selector_rank = 256U;
    uint32_t selector_top_k = kDflash2SelectorTopK;
};

struct Dflash2ShortlistConfig {
    uint32_t vocab_shortlist_size = kDflash2DefaultShortlistCount;
    uint32_t ctx_ring_rows = kDflash2CtxRingRows;
    uint32_t padded_head_rows = 25088U;
    uint32_t mask_token_id = 248077U;
};

struct Dflash2TargetTaps {
    std::array<uint32_t, kDflash2MaxTargetLayers> target_layer_ids = {
        19U, 23U, 27U, 31U, 35U, 0U, 0U, 0U,
    };
    uint32_t num_target_layers = 5U;
};

struct Dflash2ArtifactBytes {
    uint64_t vram_body_bytes = 0ULL;
    uint64_t pinned_codebook_bytes = 0ULL;
};

struct Dflash2Config {
    uint32_t num_layers = 5U;
    uint32_t hidden_size = 2048U;
    uint32_t intermediate_size = 6144U;
    uint32_t num_heads = 16U;
    uint32_t num_kv_heads = 2U;
    uint32_t head_dim = 128U;
    uint32_t sliding_window = 2048U;
    uint32_t block_size = kDflash2BlockSize;
    uint32_t vocab_size = 248320U;
    bool is_causal = true;
    bool fused_qkv = false;
    bool fused_gate_up = true;
    Dflash2BodyCodec body_codec = Dflash2BodyCodec::Nvfp4Planes;
    Dflash2NormRopeConfig norm_rope{};
    Dflash2ConvSelectorConfig selector{};
    Dflash2ShortlistConfig shortlist{};
    Dflash2TargetTaps taps{};
    Dflash2ArtifactBytes artifact{};
};

struct Dflash2Footprint {
    uint64_t ring_capacity_cells = 0ULL;
    uint64_t vram_body_bytes = 0ULL;
    uint64_t vram_base_codebook_bytes = 0ULL;
    uint64_t vram_col_of_bytes = 0ULL;
    uint64_t vram_slot_ring_bytes = 0ULL;
    uint64_t vram_tap_staging_bytes = 0ULL;
    uint64_t vram_working_scratch_bytes = kDflash2WorkingScratchBytes;
    uint64_t vram_fixed_vmm_bytes = 0ULL;
    uint64_t vram_slots_vmm_bytes = 0ULL;
    uint64_t vram_total_vmm_bytes = 0ULL;
    uint64_t pinned_full_codebook_bytes = 0ULL;
};

struct Dflash2VocabTable {
    uint32_t vocab_size = 0U;
    uint32_t shortlist_count = 0U;
    uint32_t ctx_ring_rows = 0U;
    uint32_t padded_rows = 0U;
    std::vector<uint32_t> base_ids;
    std::vector<int32_t> col_of;
};

// Trivially copyable 32-byte GPU-resident per-slot state for CUDA Graph-safe commit + draft.
struct alignas(16) Dflash2GpuSlotMeta {
    int32_t pos0 = 0;
    int32_t min_pos = 0;
    int32_t keep = 0;
    int32_t anchor_token_id = 0;
    int32_t commit_src_row = 0;
    int32_t commit_pos0 = 0;
    std::array<int32_t, 2> reserved = {0, 0};
};

static_assert(std::is_trivially_copyable_v<Dflash2GpuSlotMeta>);
static_assert(alignof(Dflash2GpuSlotMeta) == 16U);
static_assert(sizeof(Dflash2GpuSlotMeta) == 32U);

// Thread-safe host-side dynamic context ring manager for DFlash 2's shortlist head.
// Concurrent note_prompt()/note_token()/reset() mutate the live ring only and never touch the
// staging snapshot while try_begin_stage()..complete_stage() is in flight.
class Dflash2CtxRows {
  public:
    Dflash2CtxRows() = default;
    explicit Dflash2CtxRows(const Dflash2VocabTable& vocab);

    Dflash2CtxRows(const Dflash2CtxRows&) = delete;
    Dflash2CtxRows& operator=(const Dflash2CtxRows&) = delete;
    Dflash2CtxRows(Dflash2CtxRows&&) = delete;
    Dflash2CtxRows& operator=(Dflash2CtxRows&&) = delete;
    ~Dflash2CtxRows() = default;

    [[nodiscard]] warp_status_t init(const Dflash2VocabTable& vocab);

    // Scans backward from the end of `tokens`, collecting up to `max_prompt_rows` distinct
    // unlisted token IDs in [0, vocab_size) and inserting them into the FIFO ring in prompt order.
    uint32_t note_prompt(std::span<const int32_t> tokens,
                         uint32_t max_prompt_rows = kDflash2DefaultPromptCtxCap) noexcept;

    // Inserts a single unlisted token ID into the FIFO ring; returns true if inserted.
    bool note_token(int32_t token_id) noexcept;

    // Writes [base_ids, ctx_ring, -1 tail sentinels] into `out_rows` (exact size padded_rows()).
    [[nodiscard]] warp_status_t build_padded_row_ids(std::span<int32_t> out_rows) const noexcept;

    // Captures a snapshot of the dynamic ring into the internal staging buffer if dirty and idle.
    // Returns the staged generation, or std::nullopt if a stage is already in flight or clean.
    [[nodiscard]] std::optional<uint64_t> try_begin_stage() noexcept;

    // Captures a snapshot of the dynamic ring into `dst_ctx_rows` (exact size ctx_ring_rows())
    // and the internal staging buffer if dirty and idle.
    [[nodiscard]] std::optional<uint64_t> try_begin_stage(std::span<int32_t> dst_ctx_rows) noexcept;

    // Marks the in-flight stage `gen` complete, advancing committed_generation() and releasing
    // staging.
    [[nodiscard]] warp_status_t complete_stage(uint64_t gen) noexcept;

    // Releases the in-flight stage `gen` without advancing committed_generation() (retryable).
    [[nodiscard]] warp_status_t abort_stage(uint64_t gen) noexcept;

    // Clears all dynamic context ring slots cleanly while keeping static base_ids intact.
    void reset() noexcept;

    [[nodiscard]] bool is_initialized() const noexcept;
    [[nodiscard]] uint64_t generation() const noexcept;
    [[nodiscard]] uint64_t committed_generation() const noexcept;
    [[nodiscard]] bool stage_in_flight() const noexcept;
    [[nodiscard]] uint32_t active_ctx_count() const noexcept;
    [[nodiscard]] bool is_active_ctx_token(int32_t token_id) const noexcept;
    [[nodiscard]] bool is_listed_token(int32_t token_id) const noexcept;

    // Returns the immutable staging snapshot view (valid to read lock-free while the caller holds
    // an active stage between try_begin_stage() and complete_stage()/abort_stage()).
    [[nodiscard]] std::span<const int32_t> staged_ctx_rows() const noexcept {
        return staging_ring_;
    }

    [[nodiscard]] uint32_t vocab_size() const noexcept { return vocab_size_; }
    [[nodiscard]] uint32_t shortlist_count() const noexcept { return shortlist_count_; }
    [[nodiscard]] uint32_t ctx_ring_rows() const noexcept { return ctx_ring_rows_; }
    [[nodiscard]] uint32_t padded_rows() const noexcept { return padded_rows_; }

  private:
    static constexpr uint8_t kTokenUnlisted = 0U;
    static constexpr uint8_t kTokenListed = 1U;
    static constexpr uint8_t kTokenInCtxRing = 2U;
    static constexpr uint8_t kTokenPromptMark = 3U;

    bool note_token_locked(int32_t token_id) noexcept;
    [[nodiscard]] std::optional<uint64_t> try_begin_stage_impl(std::span<int32_t> external_dst,
                                                               bool has_external_dst) noexcept;

    mutable std::mutex mu_;
    bool initialized_ = false;
    uint32_t vocab_size_ = 0U;
    uint32_t shortlist_count_ = 0U;
    uint32_t ctx_ring_rows_ = 0U;
    uint32_t padded_rows_ = 0U;
    std::vector<uint32_t> base_ids_;
    std::vector<uint8_t> token_state_;
    std::vector<int32_t> ring_;
    std::vector<int32_t> staging_ring_;
    uint32_t active_count_ = 0U;
    uint64_t write_cursor_ = 0ULL;
    uint64_t generation_ = 0ULL;
    uint64_t committed_generation_ = 0ULL;
    uint64_t in_flight_generation_ = 0ULL;
    bool stage_in_flight_ = false;
};

[[nodiscard]] warp_status_t validate_dflash2_config(const Dflash2Config& cfg) noexcept;

[[nodiscard]] warp_status_t parse_dflash2_config_from_meta_json(std::string_view meta_json,
                                                                Dflash2Config& out);

[[nodiscard]] warp_status_t
compute_dflash2_footprint(const Dflash2Config& cfg, size_t max_batch, Dflash2Footprint& out,
                          uint32_t tap_prefill_cap = kDflash2DefaultTapPrefillCap,
                          uint32_t tap_decode_cap = kDflash2DefaultTapDecodeCap) noexcept;

[[nodiscard]] warp_status_t parse_dflash2_vocab_section(std::span<const uint8_t> bytes,
                                                        Dflash2VocabTable& out);

[[nodiscard]] warp_status_t compute_dflash2_prefill_tail_plan(int64_t prompt_len,
                                                              uint32_t sliding_window,
                                                              int64_t& out_tail_start,
                                                              int32_t& out_tail_len,
                                                              int32_t& out_min_pos) noexcept;

} // namespace warp::speculative_dflash2
