#pragma once

#include "warp.h"
#include "warp/checked_math.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace warp::ple {

// Exact 16-entry asymmetric K-means LUT for IQ4_NL_ROW dequantization (indexed by 4-bit nibble
// in [0..15]; host/device-safe constexpr table matching block_iq4_nl).
inline constexpr std::array<int8_t, 16U> kIq4NlLut = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

// Single-source IQ4_NL_ROW 18 B block contract (4 blocks per 128-dim row = 72 B; scales aligned
// at byte offsets 0, 18, 36, 54):
//   [bytes 0..1: LE signed FP16 scale d | bytes 2..17: 16 B split-16 nibbles qs[16]]
//   (qs[j] & 0x0F) -> element j      in [0..15]
//   (qs[j] >> 4)   -> element j + 16 in [16..31]
inline constexpr uint32_t kPleRowDim = 128U;
inline constexpr uint32_t kPleBlockElems = 32U;
inline constexpr uint32_t kPleBlockHalfElems = 16U;
inline constexpr uint32_t kPleBlocksPerRow = 4U;
inline constexpr uint32_t kPleBlockScaleOffsetBytes = 0U;
inline constexpr uint32_t kPleBlockScaleBytes = 2U;
inline constexpr uint32_t kPleBlockNibblesOffsetBytes = 2U;
inline constexpr uint32_t kPleBlockNibbleBytes = 16U;
inline constexpr uint32_t kPleBlockBytes = kPleBlockScaleBytes + kPleBlockNibbleBytes; // 18 B
inline constexpr uint32_t kPleRowBytes = kPleBlocksPerRow * kPleBlockBytes;            // 72 B
inline constexpr uint32_t kPlePageBytes = 4096U;
inline constexpr uint32_t kPleBounceSlotBytes = kPlePageBytes; // PagePacked56Per4K: exact 4 KiB
inline constexpr uint32_t kPlePagePackedRowsPer4K = 56U;
inline constexpr uint32_t kPleRowCacheWays = 8U;
inline constexpr uint32_t kPleRowCachePayloadRows = 1U << 20U; // 1,048,576 rows = 72 MiB payload
inline constexpr size_t kPleMaxBatchRows = size_t{1U} << 20U;  // 65,536 tokens * 16 heads
inline constexpr size_t kPleScratchAlignBytes = 256U;
inline constexpr uint32_t kPleDefaultQueueDepth = 128U;
inline constexpr uint32_t kPleDefaultKeepAliveIntervalMs = 30U;
inline constexpr int32_t kPleFusedMaxTokens = 16;
inline constexpr uint32_t kPleMaxSpecWindow = 8U;
// Pre-layers.1 GPU sync flag layout polled by ple_poll_pinned_flag_kernel:
//   bits [29:0] (kPleSyncSeqMask): 30-bit monotonic sequence number compared cyclically via
//     static_cast<int32_t>((cur_seq - expected_seq) << 2U) >= 0;
//   bit 30 (kPleSyncAbortBit): host error/cancellation abort sentinel checked first to
//     guarantee immediate GPU wakeup on failure without deadlock.
inline constexpr uint32_t kPleSyncAbortBit = 0x40000000U;
inline constexpr uint32_t kPleSyncSeqMask = 0x3FFFFFFFU;
inline constexpr uint64_t kPleAutoHostRamThresholdBytes = 60ULL * 1024ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kPlePinnedSyncFlagBytes = 4096ULL;
inline constexpr uint64_t kPleKeepAliveBufBytes = 4096ULL;
inline constexpr uint64_t kPleRowCacheTagBytes = sizeof(uint64_t);
inline constexpr uint64_t kPleRowCacheSetMetaBytes = sizeof(uint32_t);

inline constexpr uint64_t kPleSplitMixGamma = 0x9E3779B97F4A7C15ULL;
inline constexpr uint64_t kPleSplitMixM1 = 0xBF58476D1CE4E5B9ULL;
inline constexpr uint64_t kPleSplitMixM2 = 0x94D049BB133111EBULL;
inline constexpr uint64_t kPleLayerSeedPrime = 10007ULL;

enum class PlePlacement : uint8_t {
    Auto = 0U,
    NvmeIoUring = 1U,
    HostRam = 2U,
};

// 256 B-aligned, pairwise disjoint workspace slices inside VA_Scratch for PLE layer execution
// (covers both Fused T <= 16 and Split T > 16 paths and CublasLt key/value projections).
struct PleScratchPlan {
    size_t ple_embeddings_offset = 0U; // [max_tokens, ple_embed_dim] BF16
    size_t ple_embeddings_bytes = 0U;
    size_t key_proj_offset = 0U; // [max_tokens, hc_count * hidden_size] BF16
    size_t key_proj_bytes = 0U;
    size_t value_proj_offset = 0U; // [max_tokens, hidden_size] BF16
    size_t value_proj_bytes = 0U;
    size_t query_normed_offset = 0U; // [max_tokens, hc_count * hidden_size] BF16
    size_t query_normed_bytes = 0U;
    size_t gated_value_offset = 0U; // [max_tokens, hc_count * hidden_size] BF16
    size_t gated_value_bytes = 0U;
    size_t conv_in_offset = 0U; // [max_tokens, hc_count * hidden_size] BF16
    size_t conv_in_bytes = 0U;
    size_t total_bytes = 0U;
};

struct PleConfig {
    uint32_t vocab_size = 248320U;
    uint32_t hidden_size = 2048U;
    uint32_t hc_count = 4U;
    uint32_t ple_embed_dim = 2048U;
    uint32_t ple_conv_kernel_size = 4U;
    uint32_t ngram_size = 3U;
    uint32_t heads_per_ngram = 8U;
    uint64_t ngram_vocab_size_base = 10000000ULL;
    uint32_t make_ngram_vocab_size_divisible_by = 512U;
    uint64_t seed = 1234ULL;
    int64_t eos_token_id = 248044LL;
    uint32_t ple_layer_index = 0U;
    uint64_t row_count = 160003584ULL;
    float rms_norm_eps = 1.0e-6F;
};

struct PleDiskReadSpan {
    uint64_t aligned_offset = 0ULL;
    uint32_t read_bytes = 0U;
    uint32_t intra_offset = 0U;
};

[[nodiscard]] constexpr uint32_t ple_block_nibble_byte_offset(uint32_t elem_in_block) noexcept {
    return kPleBlockNibblesOffsetBytes + (elem_in_block % kPleBlockHalfElems);
}

[[nodiscard]] constexpr bool ple_block_nibble_is_high(uint32_t elem_in_block) noexcept {
    return elem_in_block >= kPleBlockHalfElems;
}

[[nodiscard]] constexpr uint32_t ple_ngram_heads(const PleConfig& cfg) noexcept {
    if (cfg.ngram_size < 2U) {
        return 0U;
    }
    return (cfg.ngram_size - 1U) * cfg.heads_per_ngram;
}

[[nodiscard]] constexpr uint32_t ple_head_dim(const PleConfig& cfg) noexcept {
    const uint32_t heads = ple_ngram_heads(cfg);
    if (heads == 0U || (cfg.ple_embed_dim % heads) != 0U) {
        return 0U;
    }
    return cfg.ple_embed_dim / heads;
}

[[nodiscard]] constexpr uint32_t short_conv_state_len(const PleConfig& cfg) noexcept {
    if (cfg.ple_conv_kernel_size == 0U) {
        return 0U;
    }
    return (cfg.ple_conv_kernel_size - 1U) * cfg.ngram_size;
}

[[nodiscard]] constexpr PleDiskReadSpan compute_ple_disk_read_span(uint64_t section_file_offset,
                                                                   uint64_t row_id) noexcept {
    const uint64_t page = row_id / static_cast<uint64_t>(kPlePagePackedRowsPer4K);
    const auto slot =
        static_cast<uint32_t>(row_id % static_cast<uint64_t>(kPlePagePackedRowsPer4K));
    const uint64_t aligned = section_file_offset + (page * static_cast<uint64_t>(kPlePageBytes));
    return PleDiskReadSpan{
        .aligned_offset = aligned,
        .read_bytes = kPlePageBytes,
        .intra_offset = slot * kPleRowBytes,
    };
}

[[nodiscard]] constexpr uint64_t compute_ple_section_bytes(uint64_t row_count) noexcept {
    if (row_count == 0ULL) {
        return 0ULL;
    }
    const uint64_t pages =
        ((row_count - 1ULL) / static_cast<uint64_t>(kPlePagePackedRowsPer4K)) + 1ULL;
    uint64_t bytes = 0ULL;
    return checked_mul(pages, static_cast<uint64_t>(kPlePageBytes), bytes) ? bytes : 0ULL;
}

[[nodiscard]] warp_status_t validate_ple_config(const PleConfig& cfg) noexcept;

[[nodiscard]] uint64_t compute_ple_conv_state_bytes(const PleConfig& cfg,
                                                    uint32_t max_slots) noexcept;

// Exact BF16 byte footprint for staged conv1d input history
// [max_slots, max_spec_steps, hc_count * hidden_size] used by non-mutating NT = 1..8 speculative
// verify + commit/rollback. Returns 0 on invalid arguments or overflow.
[[nodiscard]] uint64_t compute_ple_conv_stage_bytes(const PleConfig& cfg, uint32_t max_slots,
                                                    uint32_t max_spec_steps) noexcept;

[[nodiscard]] warp_status_t compute_ple_scratch_plan(const PleConfig& cfg, uint32_t max_tokens,
                                                     PleScratchPlan& out) noexcept;

[[nodiscard]] uint64_t
compute_ple_row_cache_bytes(uint32_t cache_rows = kPleRowCachePayloadRows) noexcept;

[[nodiscard]] uint64_t
compute_ple_iouring_host_ram_bytes(uint32_t queue_depth = kPleDefaultQueueDepth,
                                   uint32_t cache_rows = kPleRowCachePayloadRows) noexcept;

[[nodiscard]] warp_status_t
resolve_ple_placement(PlePlacement requested, uint64_t ple_section_bytes,
                      uint64_t ple_iouring_ram_bytes, uint64_t effective_host_total_bytes,
                      uint64_t host_ram_available_bytes, PlePlacement& out_resolved,
                      uint64_t& out_host_ple_bytes) noexcept;

} // namespace warp::ple
