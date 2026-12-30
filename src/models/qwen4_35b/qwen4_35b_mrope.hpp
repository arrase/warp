#pragma once

#include "warp.h"
#include "warp/result.hpp"
#include "warp/scheduler/scheduler_types.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace warp::models::qwen4_35b {

struct Qwen4ImageGrid {
    int32_t token_offset = 0;       // Index of first <|image_pad|> token in prompt_tokens
    int32_t token_count = 0;        // grid_t * (grid_h / merge) * (grid_w / merge)
    int32_t grid_t = 1;             // 1 for static images
    int32_t grid_h = 0;             // height / patch_size (positive multiple of spatial_merge_size)
    int32_t grid_w = 0;             // width / patch_size (positive multiple of spatial_merge_size)
    int32_t spatial_merge_size = 2; // 2 for Qwen4
};

// Planar [3, prompt_len] 3D M-RoPE positions (T, H, W) + scalar mrope_position_delta matching
// HuggingFace Qwen4MoeModel.get_rope_index.
struct Qwen4MropePlan {
    std::vector<int32_t> planar_positions_3d; // [3 * prompt_len]: T[0..N), H[N..2N), W[2N..3N)
    int32_t mrope_position_delta = 0;
    int32_t prompt_len = 0;

    [[nodiscard]] std::span<const int32_t> t_positions() const noexcept {
        return {planar_positions_3d.data(), static_cast<size_t>(prompt_len)};
    }

    [[nodiscard]] std::span<const int32_t> h_positions() const noexcept {
        return {planar_positions_3d.data() + static_cast<size_t>(prompt_len),
                static_cast<size_t>(prompt_len)};
    }

    [[nodiscard]] std::span<const int32_t> w_positions() const noexcept {
        return {planar_positions_3d.data() + (2U * static_cast<size_t>(prompt_len)),
                static_cast<size_t>(prompt_len)};
    }
};

// Converts an IMAGE_RGB8 MediaSpanDesc (dim0 = height, dim1 = width) into a validated image grid.
[[nodiscard]] Result<Qwen4ImageGrid> make_qwen4_image_grid(const scheduler::MediaSpanDesc& span,
                                                           int32_t patch_size = 16,
                                                           int32_t spatial_merge_size = 2);

// Validates that image_grids are well-formed, strictly ascending, non-overlapping, within
// [0, prompt_len), and (when expected_image_token_id >= 0 and prompt_tokens is non-empty)
// cover only expected_image_token_id entries.
[[nodiscard]] warp_status_t
validate_qwen4_image_grids(int32_t prompt_len, std::span<const Qwen4ImageGrid> image_grids,
                           std::span<const int32_t> prompt_tokens = {},
                           int32_t expected_image_token_id = -1) noexcept;

// Builds the full planar [3, prompt_len] M-RoPE coordinates and mrope_position_delta for a prompt.
[[nodiscard]] Result<Qwen4MropePlan>
build_qwen4_mrope_plan(std::span<const int32_t> prompt_tokens,
                       std::span<const Qwen4ImageGrid> image_grids,
                       int32_t expected_image_token_id = -1);

// Computes mrope_position_delta = (max_3d_pos + 1) - prompt_len in O(image_grids.size()).
[[nodiscard]] Result<int32_t>
compute_qwen4_mrope_delta(int32_t prompt_len, std::span<const Qwen4ImageGrid> image_grids);

// Zero-allocation builder writing planar [3, chunk_len] (T[0..chunk_len),
// H[chunk_len..2*chunk_len), W[2*chunk_len..3*chunk_len)) for prefill slice
// [q_offset, q_offset + chunk_len) directly into caller host memory (e.g., pinned staging buffer)
// for async H2D upload. When out_mrope_position_delta is non-null, writes the full-prompt delta.
[[nodiscard]] warp_status_t
build_prefill_chunk_positions_3d(int32_t prompt_len, std::span<const Qwen4ImageGrid> image_grids,
                                 int32_t q_offset, int32_t chunk_len,
                                 std::span<int32_t> out_planar_3d,
                                 int32_t* out_mrope_position_delta = nullptr) noexcept;

// Slices [q_offset, q_offset + chunk_len) from a precomputed Qwen4MropePlan into planar
// [3, chunk_len] output memory.
[[nodiscard]] warp_status_t
slice_prefill_chunk_positions_3d(const Qwen4MropePlan& plan, int32_t q_offset, int32_t chunk_len,
                                 std::span<int32_t> out_planar_3d) noexcept;

// 1D M-RoPE position for a decode token at logical KV position kv_pos (all 3 axes equal).
[[nodiscard]] constexpr int32_t decode_mrope_position(int32_t logical_kv_pos,
                                                      int32_t mrope_position_delta) noexcept {
    return logical_kv_pos + mrope_position_delta;
}

} // namespace warp::models::qwen4_35b
