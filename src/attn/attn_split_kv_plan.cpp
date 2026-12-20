#include "warp/attn/attn_types.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace warp::attn {
namespace {

[[nodiscard]] bool checked_mul_size(size_t a, size_t b, size_t& out) noexcept {
    if (a != 0U && b > (std::numeric_limits<size_t>::max() / a)) {
        return false;
    }
    out = a * b;
    return true;
}

[[nodiscard]] bool checked_add_size(size_t a, size_t b, size_t& out) noexcept {
    if (b > (std::numeric_limits<size_t>::max() - a)) {
        return false;
    }
    out = a + b;
    return true;
}

[[nodiscard]] bool align_up_256(size_t bytes, size_t& out) noexcept {
    constexpr size_t kMask = kAttnScratchAlignBytes - 1U;
    size_t padded = 0U;
    if (!checked_add_size(bytes, kMask, padded)) {
        return false;
    }
    out = padded & ~kMask;
    return true;
}

[[nodiscard]] bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0ULL && b > (std::numeric_limits<uint64_t>::max() / a)) {
        return false;
    }
    out = a * b;
    return true;
}

[[nodiscard]] bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (b > (std::numeric_limits<uint64_t>::max() - a)) {
        return false;
    }
    out = a + b;
    return true;
}

[[nodiscard]] double sum_arith(int64_t first, int64_t last) noexcept {
    if (last < first) {
        return 0.0;
    }
    const auto count = static_cast<double>(last - first + int64_t{1});
    return 0.5 * count * (static_cast<double>(first) + static_cast<double>(last));
}

} // namespace

int compute_active_kv_len(int kv_len, int window_size) noexcept {
    if (kv_len <= 0) {
        return 0;
    }
    return (window_size > 0) ? std::min(kv_len, window_size) : kv_len;
}

int choose_attn_split_kv(int active_kv_len, int n_kv, int sm_count, int min_kv_per_split) noexcept {
    if (active_kv_len <= 0 || n_kv <= 0 || sm_count <= 0 || min_kv_per_split <= 0) {
        return 1;
    }
    if (active_kv_len <= min_kv_per_split) {
        return 1;
    }

    const int64_t target_ctas = int64_t{2} * static_cast<int64_t>(sm_count);
    const auto kv = static_cast<int64_t>(n_kv);
    const int64_t target_splits = (target_ctas + kv - int64_t{1}) / kv;
    const int64_t max_by_work =
        static_cast<int64_t>(active_kv_len) / static_cast<int64_t>(min_kv_per_split);
    const int64_t splits =
        std::min({target_splits, max_by_work, static_cast<int64_t>(kAttnMaxSplitsCap)});
    return static_cast<int>(splits);
}

AttnSplitKvPlan plan_attn_decode_scratch(int total_rows, int n_head, int head_dim,
                                         int max_active_kv_len, int n_kv, int sm_count,
                                         int min_kv_per_split) noexcept {
    if (total_rows <= 0 || n_head <= 0 || head_dim <= 0 || max_active_kv_len <= 0 || n_kv <= 0 ||
        sm_count <= 0 || min_kv_per_split <= 0) {
        return AttnSplitKvPlan{.num_splits = 0, .min_kv_per_split = 0};
    }

    const int num_splits =
        choose_attn_split_kv(max_active_kv_len, n_kv, sm_count, min_kv_per_split);
    if (num_splits <= 1) {
        return AttnSplitKvPlan{
            .num_splits = 1,
            .min_kv_per_split = min_kv_per_split,
            .partial_o_offset = 0U,
            .partial_lse_offset = 0U,
            .total_scratch_bytes = 0U,
        };
    }

    size_t rows_heads = 0U;
    size_t lse_elems = 0U;
    size_t o_elems = 0U;
    size_t raw_o_bytes = 0U;
    size_t o_aligned = 0U;
    size_t raw_lse_bytes = 0U;
    size_t lse_aligned = 0U;
    size_t total_bytes = 0U;
    if (!checked_mul_size(static_cast<size_t>(total_rows), static_cast<size_t>(n_head),
                          rows_heads) ||
        !checked_mul_size(rows_heads, static_cast<size_t>(num_splits), lse_elems) ||
        !checked_mul_size(lse_elems, static_cast<size_t>(head_dim), o_elems) ||
        !checked_mul_size(o_elems, sizeof(float), raw_o_bytes) ||
        !align_up_256(raw_o_bytes, o_aligned) ||
        !checked_mul_size(lse_elems, sizeof(float), raw_lse_bytes) ||
        !align_up_256(raw_lse_bytes, lse_aligned) ||
        !checked_add_size(o_aligned, lse_aligned, total_bytes)) {
        return AttnSplitKvPlan{.num_splits = 0, .min_kv_per_split = 0};
    }

    return AttnSplitKvPlan{
        .num_splits = num_splits,
        .min_kv_per_split = min_kv_per_split,
        .partial_o_offset = 0U,
        .partial_lse_offset = o_aligned,
        .total_scratch_bytes = total_bytes,
    };
}

size_t attn_decode_scratch_bytes(int total_rows, int n_head, int head_dim, int max_active_kv_len,
                                 int n_kv, int sm_count, int min_kv_per_split) noexcept {
    return plan_attn_decode_scratch(total_rows, n_head, head_dim, max_active_kv_len, n_kv, sm_count,
                                    min_kv_per_split)
        .total_scratch_bytes;
}

double attn_active_flops(int n_head, int head_dim, int q_len, int q_offset, int kv_len,
                         int window_size) noexcept {
    if (n_head <= 0 || head_dim <= 0 || q_len <= 0 || q_offset < 0 || kv_len <= 0 ||
        window_size < 0) {
        return 0.0;
    }

    const auto p_start = static_cast<int64_t>(q_offset);
    const int64_t p_end = p_start + static_cast<int64_t>(q_len) - int64_t{1};
    const auto l = static_cast<int64_t>(kv_len);
    double unmasked_pairs = 0.0;

    if (window_size == 0) {
        const int64_t ramp_end = std::min(p_end, l - int64_t{1});
        unmasked_pairs += sum_arith(p_start + int64_t{1}, ramp_end + int64_t{1});
        const int64_t flat_start = std::max(p_start, l);
        if (flat_start <= p_end) {
            unmasked_pairs +=
                static_cast<double>(p_end - flat_start + int64_t{1}) * static_cast<double>(l);
        }
    } else {
        const auto w = static_cast<int64_t>(window_size);
        const int64_t hi = std::min(p_end, l + w - int64_t{2});
        if (hi < p_start) {
            return 0.0;
        }

        const int64_t b1 = std::min(w - int64_t{1}, l - int64_t{1});
        const int64_t b2 = std::max(w - int64_t{1}, l - int64_t{1});

        // Piece 1: p <= min(W - 1, L - 1) -> count(p) = p + 1.
        const int64_t r1_end = std::min(hi, b1);
        unmasked_pairs += sum_arith(p_start + int64_t{1}, r1_end + int64_t{1});

        // Piece 2: min(W - 1, L - 1) < p <= max(W - 1, L - 1) -> count(p) = min(W, L).
        const int64_t r2_start = std::max(p_start, b1 + int64_t{1});
        const int64_t r2_end = std::min(hi, b2);
        if (r2_start <= r2_end) {
            unmasked_pairs += static_cast<double>(r2_end - r2_start + int64_t{1}) *
                              static_cast<double>(std::min(w, l));
        }

        // Piece 3: max(W - 1, L - 1) < p <= min(p_end, L + W - 2) -> count(p) = L + W - 1 - p.
        const int64_t r3_start = std::max(p_start, b2 + int64_t{1});
        if (r3_start <= hi) {
            const int64_t span = l + w - int64_t{1};
            unmasked_pairs += sum_arith(span - hi, span - r3_start);
        }
    }

    return 4.0 * static_cast<double>(n_head) * static_cast<double>(head_dim) * unmasked_pairs;
}

uint64_t attn_decode_active_bytes(int n_head, int n_kv, int head_dim, int kv_len, int window_size,
                                  bool k_eq_v) noexcept {
    if (n_head <= 0 || n_kv <= 0 || head_dim <= 0 || kv_len <= 0 || window_size < 0) {
        return 0ULL;
    }

    const auto active_kv = static_cast<uint64_t>(compute_active_kv_len(kv_len, window_size));
    const uint64_t kv_planes = k_eq_v ? 1ULL : 2ULL;

    uint64_t qo_heads = 0ULL;
    uint64_t kv_heads_tokens = 0ULL;
    uint64_t kv_plane_heads_tokens = 0ULL;
    uint64_t total_head_vectors = 0ULL;
    uint64_t bytes_per_head = 0ULL;
    uint64_t total_bytes = 0ULL;
    if (!checked_mul_u64(2ULL, static_cast<uint64_t>(n_head), qo_heads) ||
        !checked_mul_u64(active_kv, static_cast<uint64_t>(n_kv), kv_heads_tokens) ||
        !checked_mul_u64(kv_planes, kv_heads_tokens, kv_plane_heads_tokens) ||
        !checked_add_u64(qo_heads, kv_plane_heads_tokens, total_head_vectors) ||
        !checked_mul_u64(static_cast<uint64_t>(head_dim), sizeof(uint16_t), bytes_per_head) ||
        !checked_mul_u64(total_head_vectors, bytes_per_head, total_bytes)) {
        return 0ULL;
    }
    return total_bytes;
}

} // namespace warp::attn
