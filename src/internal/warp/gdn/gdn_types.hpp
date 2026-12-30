#pragma once

#include "warp.h"
#include "warp/vmm_types.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace warp::gdn {

inline constexpr size_t kGdnScratchAlignBytes = 256U;
inline constexpr int kGdnDefaultConvKernel = 4;
inline constexpr int kGdnMaxSpecWindow = 8;
inline constexpr int kGdnChunkSize = 16;
inline constexpr int kGdnMacroChunks = 128;

enum class GdnGate : uint8_t {
    Silu = 0U,
    Sigmoid = 1U,
};

// Gate B locked canonical layouts: [HV, V, K] FP32 state and CompactKvRaw (57,600 B/layer/row).
struct GdnConfig {
    int n_k_heads = 16;
    int n_v_heads = 32;
    int head_k_dim = 128;
    int head_v_dim = 128;
    int conv_kernel = kGdnDefaultConvKernel;
    float eps = 1.0e-6F;
    GdnGate gate = GdnGate::Silu;
};

struct GdnLayerGeometry {
    int key_dim = 0;
    int value_dim = 0;
    int conv_dim = 0;
    int conv_history_taps = 0;
    int group_size = 0;
    uint64_t state_elems_per_layer = 0ULL;
    uint64_t state_bytes_per_layer = 0ULL;
    uint64_t conv_history_elems_per_layer = 0ULL;
    uint64_t conv_history_bytes_per_layer = 0ULL;
    uint64_t conv_offset_in_layer_bytes = 0ULL;
    uint64_t slot_bytes_per_layer = 0ULL;
    uint64_t commit_row_bytes_per_layer = 0ULL;
};

[[nodiscard]] warp_status_t validate_gdn_config(const GdnConfig& cfg) noexcept;

[[nodiscard]] warp_status_t compute_gdn_layer_geometry(const GdnConfig& cfg,
                                                       GdnLayerGeometry& out) noexcept;

// 2 MiB VMM pages required for one live or deferral slot across n_layers (0 on error/overflow).
[[nodiscard]] size_t gdn_slot_vmm_pages(int n_layers, const GdnConfig& cfg) noexcept;

// 2 MiB VMM pages required for the commit-replay row buffer (0 when max_spec_steps == 0 or error).
[[nodiscard]] size_t gdn_commit_buffer_vmm_pages(int n_layers, int max_slots, int max_spec_steps,
                                                 const GdnConfig& cfg) noexcept;

// Exact 2 MiB-aligned VRAM for max_slots live slots + 1 deferral slot + commit replay buffer
// (0 on invalid arguments or overflow).
[[nodiscard]] uint64_t gdn_vram_bytes(int n_layers, int max_slots, int max_spec_steps,
                                      const GdnConfig& cfg) noexcept;

// Locked pinned snapshot pool slot count (in lockstep with feasibility.cpp for exact 0 B drift).
[[nodiscard]] constexpr int gdn_snapshot_pool_slots(int max_batch) noexcept {
    if (max_batch <= 0) {
        return 0;
    }
    return (max_batch * 2 > 4) ? (max_batch * 2) : 4;
}

// Exact 256 B-aligned pinned host bytes for atomic (state + conv4) snapshots (0 on error/overflow).
[[nodiscard]] uint64_t gdn_snapshot_pinned_bytes(int n_layers, int num_snapshots,
                                                 const GdnConfig& cfg) noexcept;

// Workspace bytes inside VA_Scratch required for CK=16 chunked prefill (0 on error/overflow).
[[nodiscard]] size_t gdn_prefill_scratch_bytes(const GdnConfig& cfg, int total_tokens, int num_seqs,
                                               bool transient_mode) noexcept;

// Validates packed cumulative sequence lengths: size >= 2, cu[0] == 0, non-decreasing,
// cu.back() == total_tokens.
[[nodiscard]] warp_status_t validate_gdn_cu_seqlens(std::span<const int32_t> cu_seqlens,
                                                    int total_tokens) noexcept;

// Validates causal predecessor index table of shape [conv_taps, total_tokens]: every entry v at
// token t must satisfy v == -1 || (v >= 0 && v < t).
[[nodiscard]] warp_status_t validate_gdn_isolated_prev_idx(std::span<const int32_t> prev_idx,
                                                           int total_tokens,
                                                           int conv_taps) noexcept;

// Validates per-slot speculative accept counts: 0 <= c <= max_spec_steps.
[[nodiscard]] warp_status_t validate_gdn_accept_counts(std::span<const int32_t> accept_counts,
                                                       int max_spec_steps) noexcept;

// Active bytes read + written per layer during single-step decode for MBU% accounting.
[[nodiscard]] uint64_t gdn_decode_active_bytes(const GdnConfig& cfg, int batch_size) noexcept;

} // namespace warp::gdn
