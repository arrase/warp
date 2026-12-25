#include "warp/checked_math.hpp"
#include "warp/gdn/gdn_types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace warp::gdn {
namespace {

constexpr int kSupportedHeadDim = 128;

[[nodiscard]] bool is_valid_gate(GdnGate gate) noexcept {
    return gate == GdnGate::Silu || gate == GdnGate::Sigmoid;
}

[[nodiscard]] bool compute_geometry_and_validate(const GdnConfig& cfg,
                                                 GdnLayerGeometry& out) noexcept {
    if (cfg.n_k_heads <= 0 || cfg.n_v_heads <= 0 || (cfg.n_v_heads % cfg.n_k_heads) != 0) {
        return false;
    }
    if (cfg.head_k_dim != kSupportedHeadDim || cfg.head_v_dim != kSupportedHeadDim) {
        return false;
    }
    if (cfg.conv_kernel != kGdnDefaultConvKernel) {
        return false;
    }
    if (!std::isfinite(cfg.eps) || cfg.eps <= 0.0F) {
        return false;
    }
    if (!is_valid_gate(cfg.gate)) {
        return false;
    }

    const auto nk = static_cast<uint64_t>(cfg.n_k_heads);
    const auto nv = static_cast<uint64_t>(cfg.n_v_heads);
    const auto hk = static_cast<uint64_t>(cfg.head_k_dim);
    const auto hv = static_cast<uint64_t>(cfg.head_v_dim);
    const auto conv_taps = static_cast<uint64_t>(cfg.conv_kernel - 1);
    const auto max_i32 = static_cast<uint64_t>(std::numeric_limits<int>::max());

    uint64_t key_dim = 0ULL;
    uint64_t value_dim = 0ULL;
    uint64_t two_key_dim = 0ULL;
    uint64_t conv_dim = 0ULL;
    if (!checked_mul(nk, hk, key_dim) || !checked_mul(nv, hv, value_dim) ||
        !checked_mul(uint64_t{2}, key_dim, two_key_dim) ||
        !checked_add(two_key_dim, value_dim, conv_dim) || key_dim > max_i32 ||
        value_dim > max_i32 || conv_dim > max_i32) {
        return false;
    }

    uint64_t head_area = 0ULL;
    uint64_t state_elems = 0ULL;
    uint64_t state_bytes = 0ULL;
    uint64_t conv_elems = 0ULL;
    uint64_t conv_bytes = 0ULL;
    uint64_t conv_offset = 0ULL;
    uint64_t slot_raw_bytes = 0ULL;
    uint64_t slot_bytes = 0ULL;
    if (!checked_mul(hk, hv, head_area) || !checked_mul(nv, head_area, state_elems) ||
        !checked_mul(state_elems, static_cast<uint64_t>(sizeof(float)), state_bytes) ||
        !checked_mul(conv_dim, conv_taps, conv_elems) ||
        !checked_mul(conv_elems, static_cast<uint64_t>(sizeof(float)), conv_bytes) ||
        !checked_align_up_pow2(state_bytes, static_cast<uint64_t>(kGdnScratchAlignBytes),
                               conv_offset) ||
        !checked_add(conv_offset, conv_bytes, slot_raw_bytes) ||
        !checked_align_up_pow2(slot_raw_bytes, static_cast<uint64_t>(kGdnScratchAlignBytes),
                               slot_bytes)) {
        return false;
    }

    uint64_t commit_elems = conv_dim;
    if (uint64_t two_nv = 0ULL; !checked_mul(uint64_t{2}, nv, two_nv) ||
                                !checked_add(commit_elems, key_dim, commit_elems) ||
                                !checked_add(commit_elems, value_dim, commit_elems) ||
                                !checked_add(commit_elems, two_nv, commit_elems)) {
        return false;
    }

    uint64_t commit_raw_bytes = 0ULL;
    uint64_t commit_row_bytes = 0ULL;
    if (!checked_mul(commit_elems, static_cast<uint64_t>(sizeof(float)), commit_raw_bytes) ||
        !checked_align_up_pow2(commit_raw_bytes, static_cast<uint64_t>(kGdnScratchAlignBytes),
                               commit_row_bytes)) {
        return false;
    }

    out = GdnLayerGeometry{
        .key_dim = static_cast<int>(key_dim),
        .value_dim = static_cast<int>(value_dim),
        .conv_dim = static_cast<int>(conv_dim),
        .conv_history_taps = cfg.conv_kernel - 1,
        .group_size = cfg.n_v_heads / cfg.n_k_heads,
        .state_elems_per_layer = state_elems,
        .state_bytes_per_layer = state_bytes,
        .conv_history_elems_per_layer = conv_elems,
        .conv_history_bytes_per_layer = conv_bytes,
        .conv_offset_in_layer_bytes = conv_offset,
        .slot_bytes_per_layer = slot_bytes,
        .commit_row_bytes_per_layer = commit_row_bytes,
    };
    return true;
}

[[nodiscard]] bool bytes_to_vmm_pages(uint64_t raw_bytes, size_t& out_pages) noexcept {
    uint64_t aligned = 0ULL;
    if (!checked_align_up_pow2(raw_bytes, kVmmPageBytes, aligned)) {
        return false;
    }
    out_pages = static_cast<size_t>(aligned / kVmmPageBytes);
    return true;
}

[[nodiscard]] bool align_scratch_slice(uint64_t raw_bytes, uint64_t& out_aligned) noexcept {
    return checked_align_up_pow2(raw_bytes, static_cast<uint64_t>(kGdnScratchAlignBytes),
                                 out_aligned);
}

} // namespace

warp_status_t validate_gdn_config(const GdnConfig& cfg) noexcept {
    GdnLayerGeometry unused{};
    return compute_geometry_and_validate(cfg, unused) ? WARP_OK : WARP_ERR_INVALID_ARG;
}

warp_status_t compute_gdn_layer_geometry(const GdnConfig& cfg, GdnLayerGeometry& out) noexcept {
    if (!compute_geometry_and_validate(cfg, out)) {
        out = {};
        return WARP_ERR_INVALID_ARG;
    }
    return WARP_OK;
}

size_t gdn_slot_vmm_pages(int n_layers, const GdnConfig& cfg) noexcept {
    if (n_layers <= 0) {
        return 0U;
    }
    GdnLayerGeometry geom{};
    if (!compute_geometry_and_validate(cfg, geom)) {
        return 0U;
    }
    uint64_t slot_bytes = 0ULL;
    size_t pages = 0U;
    if (!checked_mul(static_cast<uint64_t>(n_layers), geom.slot_bytes_per_layer, slot_bytes) ||
        !bytes_to_vmm_pages(slot_bytes, pages)) {
        return 0U;
    }
    return pages;
}

size_t gdn_commit_buffer_vmm_pages(int n_layers, int max_slots, int max_spec_steps,
                                   const GdnConfig& cfg) noexcept {
    if (n_layers <= 0 || max_slots <= 0 || max_spec_steps <= 0 ||
        max_spec_steps > kGdnMaxSpecWindow) {
        return 0U;
    }
    GdnLayerGeometry geom{};
    if (!compute_geometry_and_validate(cfg, geom)) {
        return 0U;
    }
    uint64_t total_rows = 0ULL;
    uint64_t bytes_per_row = 0ULL;
    uint64_t raw_bytes = 0ULL;
    size_t pages = 0U;
    if (!checked_mul(static_cast<uint64_t>(max_slots), static_cast<uint64_t>(max_spec_steps),
                     total_rows) ||
        !checked_mul(static_cast<uint64_t>(n_layers), geom.commit_row_bytes_per_layer,
                     bytes_per_row) ||
        !checked_mul(total_rows, bytes_per_row, raw_bytes) ||
        !bytes_to_vmm_pages(raw_bytes, pages)) {
        return 0U;
    }
    return pages;
}

uint64_t gdn_vram_bytes(int n_layers, int max_slots, int max_spec_steps,
                        const GdnConfig& cfg) noexcept {
    if (n_layers <= 0 || max_slots <= 0 || max_spec_steps < 0 ||
        max_spec_steps > kGdnMaxSpecWindow) {
        return 0ULL;
    }
    const size_t slot_pages = gdn_slot_vmm_pages(n_layers, cfg);
    if (slot_pages == 0U) {
        return 0ULL;
    }

    size_t commit_pages = 0U;
    if (max_spec_steps > 0) {
        commit_pages = gdn_commit_buffer_vmm_pages(n_layers, max_slots, max_spec_steps, cfg);
        if (commit_pages == 0U) {
            return 0ULL;
        }
    }

    uint64_t total_slots = 0ULL;
    uint64_t slot_region_pages = 0ULL;
    uint64_t total_pages = 0ULL;
    uint64_t total_bytes = 0ULL;
    if (!checked_add(static_cast<uint64_t>(max_slots), uint64_t{1}, total_slots) ||
        !checked_mul(total_slots, static_cast<uint64_t>(slot_pages), slot_region_pages) ||
        !checked_add(slot_region_pages, static_cast<uint64_t>(commit_pages), total_pages) ||
        !checked_mul(total_pages, kVmmPageBytes, total_bytes)) {
        return 0ULL;
    }
    return total_bytes;
}

uint64_t gdn_snapshot_pinned_bytes(int n_layers, int num_snapshots, const GdnConfig& cfg) noexcept {
    if (n_layers <= 0 || num_snapshots <= 0) {
        return 0ULL;
    }
    GdnLayerGeometry geom{};
    if (!compute_geometry_and_validate(cfg, geom)) {
        return 0ULL;
    }
    uint64_t raw_snapshot = 0ULL;
    uint64_t aligned_snapshot = 0ULL;
    uint64_t total = 0ULL;
    if (!checked_mul(static_cast<uint64_t>(n_layers), geom.slot_bytes_per_layer, raw_snapshot) ||
        !align_scratch_slice(raw_snapshot, aligned_snapshot) ||
        !checked_mul(aligned_snapshot, static_cast<uint64_t>(num_snapshots), total)) {
        return 0ULL;
    }
    return total;
}

size_t gdn_prefill_scratch_bytes(const GdnConfig& cfg, int total_tokens, int num_seqs,
                                 bool transient_mode) noexcept {
    if (total_tokens <= 0 || num_seqs <= 0) {
        return 0U;
    }
    GdnLayerGeometry geom{};
    if (!compute_geometry_and_validate(cfg, geom)) {
        return 0U;
    }

    const auto tokens = static_cast<uint64_t>(total_tokens);
    const auto seqs_u64 = static_cast<uint64_t>(num_seqs);
    const auto effective_seqs = static_cast<uint64_t>(std::min(num_seqs, total_tokens));
    const auto nk = static_cast<uint64_t>(cfg.n_k_heads);
    const auto nv = static_cast<uint64_t>(cfg.n_v_heads);
    const auto val_dim = static_cast<uint64_t>(geom.value_dim);
    constexpr auto kChunk = static_cast<uint64_t>(kGdnChunkSize);
    constexpr auto kMacroCap = static_cast<uint64_t>(kGdnMacroChunks);
    constexpr uint64_t kQkChunkBytes =
        uint64_t{4} * kChunk * static_cast<uint64_t>(kSupportedHeadDim) * sizeof(uint16_t);
    constexpr uint64_t kControlChunkBytes =
        (((uint64_t{2} * kChunk * kChunk) + (uint64_t{2} * kChunk)) * sizeof(float)) +
        uint64_t{128};
    constexpr uint64_t kMetaBytes = uint64_t{4} * sizeof(int32_t);

    // Worst-case CK=16 chunk count across effective_seqs non-empty packed sequences.
    uint64_t seq_pad = 0ULL;
    uint64_t padded_tokens = 0ULL;
    if (!checked_mul(effective_seqs, kChunk - uint64_t{1}, seq_pad) ||
        !checked_add(tokens, seq_pad, padded_tokens)) {
        return 0U;
    }
    const uint64_t max_chunks = padded_tokens / kChunk;
    const uint64_t macro_chunks = std::min(max_chunks, kMacroCap);

    // 256 B-aligned slices inside VA_Scratch for Gate A/C 2-kernel double-BF16 macro-chunked
    // prefill:
    //   1. qk_packets  [n_k_heads, macro_chunks] QkChunkDbl (16 KiB each)
    //   2. ctl_packets [n_v_heads, macro_chunks] ControlExact (2,304 B each)
    //   3. y_pre_f32   [macro_chunks * CK, value_dim] FP32
    //   4. chunk_meta  [max_chunks, 4] int32_t
    //   5. seq_meta    [num_seqs, 4] int32_t
    //   6. carry_state [2, n_v_heads, V, K] FP32 ping-pong (when max_chunks > kGdnMacroChunks)
    //   7. transient layer (state + conv4) handoff buffer when transient_mode == true
    uint64_t qk_count = 0ULL;
    uint64_t qk_raw = 0ULL;
    uint64_t qk_aligned = 0ULL;
    uint64_t ctl_count = 0ULL;
    uint64_t ctl_raw = 0ULL;
    uint64_t ctl_aligned = 0ULL;
    uint64_t y_rows = 0ULL;
    uint64_t y_elems = 0ULL;
    uint64_t y_raw = 0ULL;
    uint64_t y_aligned = 0ULL;
    uint64_t cmeta_raw = 0ULL;
    uint64_t cmeta_aligned = 0ULL;
    uint64_t smeta_raw = 0ULL;
    uint64_t smeta_aligned = 0ULL;
    uint64_t total = 0ULL;

    if (!checked_mul(nk, macro_chunks, qk_count) || !checked_mul(qk_count, kQkChunkBytes, qk_raw) ||
        !align_scratch_slice(qk_raw, qk_aligned) || !checked_mul(nv, macro_chunks, ctl_count) ||
        !checked_mul(ctl_count, kControlChunkBytes, ctl_raw) ||
        !align_scratch_slice(ctl_raw, ctl_aligned) || !checked_mul(macro_chunks, kChunk, y_rows) ||
        !checked_mul(y_rows, val_dim, y_elems) ||
        !checked_mul(y_elems, static_cast<uint64_t>(sizeof(float)), y_raw) ||
        !align_scratch_slice(y_raw, y_aligned) || !checked_mul(max_chunks, kMetaBytes, cmeta_raw) ||
        !align_scratch_slice(cmeta_raw, cmeta_aligned) ||
        !checked_mul(seqs_u64, kMetaBytes, smeta_raw) ||
        !align_scratch_slice(smeta_raw, smeta_aligned) ||
        !checked_add(qk_aligned, ctl_aligned, total) || !checked_add(total, y_aligned, total) ||
        !checked_add(total, cmeta_aligned, total) || !checked_add(total, smeta_aligned, total)) {
        return 0U;
    }

    if (max_chunks > kMacroCap) {
        if (uint64_t carry_bytes = 0ULL;
            !checked_mul(uint64_t{2}, geom.state_bytes_per_layer, carry_bytes) ||
            !checked_add(total, carry_bytes, total)) {
            return 0U;
        }
    }
    if (transient_mode && !checked_add(total, geom.slot_bytes_per_layer, total)) {
        return 0U;
    }
    return static_cast<size_t>(total);
}

warp_status_t validate_gdn_cu_seqlens(std::span<const int32_t> cu_seqlens,
                                      int total_tokens) noexcept {
    if (total_tokens <= 0 || cu_seqlens.size() < 2U || cu_seqlens.front() != 0 ||
        cu_seqlens.back() != total_tokens) {
        return WARP_ERR_INVALID_ARG;
    }
    for (size_t i = 1U; i < cu_seqlens.size(); ++i) {
        if (cu_seqlens[i] < cu_seqlens[i - 1U]) {
            return WARP_ERR_INVALID_ARG;
        }
    }
    return WARP_OK;
}

warp_status_t validate_gdn_isolated_prev_idx(std::span<const int32_t> prev_idx, int total_tokens,
                                             int conv_taps) noexcept {
    if (total_tokens <= 0 || conv_taps <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    if (uint64_t expected_size = 0ULL;
        !checked_mul(static_cast<uint64_t>(conv_taps), static_cast<uint64_t>(total_tokens),
                     expected_size) ||
        static_cast<uint64_t>(prev_idx.size()) != expected_size) {
        return WARP_ERR_INVALID_ARG;
    }
    const auto tok_u = static_cast<size_t>(total_tokens);
    const auto taps_u = static_cast<size_t>(conv_taps);
    for (size_t tap = 0U; tap < taps_u; ++tap) {
        const size_t row_base = tap * tok_u;
        for (int t = 0; t < total_tokens; ++t) {
            const int32_t v = prev_idx[row_base + static_cast<size_t>(t)];
            if (v != -1 && (v < 0 || v >= t)) {
                return WARP_ERR_INVALID_ARG;
            }
        }
    }
    return WARP_OK;
}

warp_status_t validate_gdn_accept_counts(std::span<const int32_t> accept_counts,
                                         int max_spec_steps) noexcept {
    if (accept_counts.empty() || max_spec_steps < 0 || max_spec_steps > kGdnMaxSpecWindow) {
        return WARP_ERR_INVALID_ARG;
    }
    for (const int32_t c : accept_counts) {
        if (c < 0 || c > max_spec_steps) {
            return WARP_ERR_INVALID_ARG;
        }
    }
    return WARP_OK;
}

uint64_t gdn_decode_active_bytes(const GdnConfig& cfg, int batch_size) noexcept {
    if (batch_size <= 0) {
        return 0ULL;
    }
    GdnLayerGeometry geom{};
    if (!compute_geometry_and_validate(cfg, geom)) {
        return 0ULL;
    }

    const auto conv_dim = static_cast<uint64_t>(geom.conv_dim);
    const auto value_dim = static_cast<uint64_t>(geom.value_dim);
    const auto nv = static_cast<uint64_t>(cfg.n_v_heads);
    const auto conv_k = static_cast<uint64_t>(cfg.conv_kernel);
    const auto hv = static_cast<uint64_t>(cfg.head_v_dim);

    // Per-slot active traffic:
    //   - state read + write:              2 * state_bytes_per_layer
    //   - conv history read + write:       2 * conv_history_bytes_per_layer
    //   - BF16 step I/O (qkv, z, y, a, b): (conv_dim + 2 * value_dim + 2 * n_v_heads) * 2 B
    uint64_t state_rw = 0ULL;
    uint64_t conv_rw = 0ULL;
    uint64_t two_val_dim = 0ULL;
    uint64_t two_nv = 0ULL;
    uint64_t bf16_elems = 0ULL;
    uint64_t bf16_bytes = 0ULL;
    uint64_t per_slot = 0ULL;
    if (!checked_mul(uint64_t{2}, geom.state_bytes_per_layer, state_rw) ||
        !checked_mul(uint64_t{2}, geom.conv_history_bytes_per_layer, conv_rw) ||
        !checked_mul(uint64_t{2}, value_dim, two_val_dim) ||
        !checked_mul(uint64_t{2}, nv, two_nv) || !checked_add(conv_dim, two_val_dim, bf16_elems) ||
        !checked_add(bf16_elems, two_nv, bf16_elems) ||
        !checked_mul(bf16_elems, static_cast<uint64_t>(sizeof(uint16_t)), bf16_bytes) ||
        !checked_add(state_rw, conv_rw, per_slot) || !checked_add(per_slot, bf16_bytes, per_slot)) {
        return 0ULL;
    }

    // Shared per-layer parameter reads:
    //   - FP32 (a_log, dt_bias): 2 * n_v_heads * 4 B
    //   - BF16 (conv_w, norm_w): (conv_dim * conv_kernel + head_v_dim) * 2 B
    uint64_t shared_fp32_bytes = 0ULL;
    uint64_t conv_w_elems = 0ULL;
    uint64_t shared_bf16_elems = 0ULL;
    uint64_t shared_bf16_bytes = 0ULL;
    uint64_t shared_bytes = 0ULL;
    uint64_t batch_bytes = 0ULL;
    uint64_t total_bytes = 0ULL;
    if (!checked_mul(two_nv, static_cast<uint64_t>(sizeof(float)), shared_fp32_bytes) ||
        !checked_mul(conv_dim, conv_k, conv_w_elems) ||
        !checked_add(conv_w_elems, hv, shared_bf16_elems) ||
        !checked_mul(shared_bf16_elems, static_cast<uint64_t>(sizeof(uint16_t)),
                     shared_bf16_bytes) ||
        !checked_add(shared_fp32_bytes, shared_bf16_bytes, shared_bytes) ||
        !checked_mul(per_slot, static_cast<uint64_t>(batch_size), batch_bytes) ||
        !checked_add(batch_bytes, shared_bytes, total_bytes)) {
        return 0ULL;
    }
    return total_bytes;
}

} // namespace warp::gdn
