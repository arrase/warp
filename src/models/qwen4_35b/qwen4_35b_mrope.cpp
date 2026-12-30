#include "qwen4_35b_mrope.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>

namespace warp::models::qwen4_35b {
namespace {

struct Planar3dSlice {
    int32_t q_offset = 0;
    int32_t chunk_end = 0;
    int32_t* t_out = nullptr;
    int32_t* h_out = nullptr;
    int32_t* w_out = nullptr;
};

[[nodiscard]] bool validate_single_grid(const Qwen4ImageGrid& grid, int32_t prompt_len) noexcept {
    if (grid.spatial_merge_size <= 0 || grid.grid_t <= 0 || grid.grid_h <= 0 || grid.grid_w <= 0) {
        return false;
    }
    if ((grid.grid_h % grid.spatial_merge_size) != 0 ||
        (grid.grid_w % grid.spatial_merge_size) != 0) {
        return false;
    }
    const int32_t llm_h = grid.grid_h / grid.spatial_merge_size;
    const int32_t llm_w = grid.grid_w / grid.spatial_merge_size;
    const int64_t expected_count = static_cast<int64_t>(grid.grid_t) * static_cast<int64_t>(llm_h) *
                                   static_cast<int64_t>(llm_w);
    if (grid.token_count <= 0 || static_cast<int64_t>(grid.token_count) != expected_count) {
        return false;
    }
    return grid.token_offset >= 0 && static_cast<int64_t>(grid.token_offset) + expected_count <=
                                         static_cast<int64_t>(prompt_len);
}

[[nodiscard]] bool span_matches_token_id(std::span<const int32_t> prompt_tokens,
                                         int32_t token_offset, int32_t token_count,
                                         int32_t expected_token_id) noexcept {
    if (expected_token_id < 0 || prompt_tokens.empty()) {
        return true;
    }
    const auto sub =
        prompt_tokens.subspan(static_cast<size_t>(token_offset), static_cast<size_t>(token_count));
    return std::ranges::all_of(
        sub, [expected_token_id](int32_t tok) noexcept { return tok == expected_token_id; });
}

void fill_text_slice(int32_t seg_start, int32_t seg_end, int32_t base_pos,
                     const Planar3dSlice& slice) noexcept {
    const int32_t lo = std::max(seg_start, slice.q_offset);
    const int32_t hi = std::min(seg_end, slice.chunk_end);
    for (int32_t tok = lo; tok < hi; ++tok) {
        const int32_t out_idx = tok - slice.q_offset;
        const int32_t pos = base_pos + (tok - seg_start);
        slice.t_out[out_idx] = pos;
        slice.h_out[out_idx] = pos;
        slice.w_out[out_idx] = pos;
    }
}

void fill_image_slice(const Qwen4ImageGrid& grid, int32_t llm_h, int32_t llm_w, int32_t base_pos,
                      const Planar3dSlice& slice) noexcept {
    const int32_t seg_start = grid.token_offset;
    const int32_t seg_end = grid.token_offset + grid.token_count;
    const int32_t lo = std::max(seg_start, slice.q_offset);
    const int32_t hi = std::min(seg_end, slice.chunk_end);
    if (lo >= hi) {
        return;
    }
    const int32_t hw = llm_h * llm_w;
    for (int32_t tok = lo; tok < hi; ++tok) {
        const int32_t rel = tok - seg_start;
        const int32_t t = rel / hw;
        const int32_t rem = rel - (t * hw);
        const int32_t h = rem / llm_w;
        const int32_t w = rem - (h * llm_w);
        const int32_t out_idx = tok - slice.q_offset;
        slice.t_out[out_idx] = base_pos + t;
        slice.h_out[out_idx] = base_pos + h;
        slice.w_out[out_idx] = base_pos + w;
    }
}

} // namespace

Result<Qwen4ImageGrid> make_qwen4_image_grid(const scheduler::MediaSpanDesc& span,
                                             int32_t patch_size, int32_t spatial_merge_size) {
    if (span.kind != static_cast<uint32_t>(WARP_MEDIA_IMAGE_RGB8)) {
        return Result<Qwen4ImageGrid>::failure(
            "Qwen4 M-RoPE grid requires WARP_MEDIA_IMAGE_RGB8 media span");
    }
    if (patch_size <= 0 || spatial_merge_size <= 0) {
        return Result<Qwen4ImageGrid>::failure(
            "patch_size and spatial_merge_size must be positive");
    }
    if (const uint64_t side_mult =
            static_cast<uint64_t>(patch_size) * static_cast<uint64_t>(spatial_merge_size);
        span.dim0 == 0U || span.dim1 == 0U || (span.dim0 % side_mult) != 0ULL ||
        (span.dim1 % side_mult) != 0ULL) {
        return Result<Qwen4ImageGrid>::failure(
            "image dimensions must be positive multiples of patch_size * spatial_merge_size");
    }
    const auto grid_h = static_cast<int32_t>(span.dim0 / static_cast<uint32_t>(patch_size));
    const auto grid_w = static_cast<int32_t>(span.dim1 / static_cast<uint32_t>(patch_size));
    const Qwen4ImageGrid grid{
        .token_offset = span.token_offset,
        .token_count = span.token_count,
        .grid_t = 1,
        .grid_h = grid_h,
        .grid_w = grid_w,
        .spatial_merge_size = spatial_merge_size,
    };
    if (const int64_t expected = static_cast<int64_t>(grid_h / spatial_merge_size) *
                                 static_cast<int64_t>(grid_w / spatial_merge_size);
        grid.token_offset < 0 || grid.token_count <= 0 ||
        static_cast<int64_t>(grid.token_count) != expected) {
        return Result<Qwen4ImageGrid>::failure(
            "media span token_count does not match merged image grid dimensions");
    }
    return Result<Qwen4ImageGrid>::success(grid);
}

warp_status_t validate_qwen4_image_grids(int32_t prompt_len,
                                         std::span<const Qwen4ImageGrid> image_grids,
                                         std::span<const int32_t> prompt_tokens,
                                         int32_t expected_image_token_id) noexcept {
    if (prompt_len < 0) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!prompt_tokens.empty() && prompt_tokens.size() != static_cast<size_t>(prompt_len)) {
        return WARP_ERR_INVALID_ARG;
    }
    int32_t prev_end = 0;
    for (const Qwen4ImageGrid& grid : image_grids) {
        if (!validate_single_grid(grid, prompt_len) || grid.token_offset < prev_end ||
            !span_matches_token_id(prompt_tokens, grid.token_offset, grid.token_count,
                                   expected_image_token_id)) {
            return WARP_ERR_INVALID_ARG;
        }
        prev_end = grid.token_offset + grid.token_count;
    }
    return WARP_OK;
}

Result<int32_t> compute_qwen4_mrope_delta(int32_t prompt_len,
                                          std::span<const Qwen4ImageGrid> image_grids) {
    if (validate_qwen4_image_grids(prompt_len, image_grids) != WARP_OK) {
        return Result<int32_t>::failure("invalid Qwen4 image grid specification for M-RoPE");
    }
    int64_t delta = 0LL;
    for (const Qwen4ImageGrid& grid : image_grids) {
        const int32_t llm_h = grid.grid_h / grid.spatial_merge_size;
        const int32_t llm_w = grid.grid_w / grid.spatial_merge_size;
        const int32_t max_axis = std::max({grid.grid_t, llm_h, llm_w});
        delta += static_cast<int64_t>(max_axis) - static_cast<int64_t>(grid.token_count);
    }
    if (delta < static_cast<int64_t>(std::numeric_limits<int32_t>::min()) ||
        delta > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
        return Result<int32_t>::failure("Qwen4 mrope_position_delta int32 overflow");
    }
    return Result<int32_t>::success(static_cast<int32_t>(delta));
}

warp_status_t build_prefill_chunk_positions_3d(int32_t prompt_len,
                                               std::span<const Qwen4ImageGrid> image_grids,
                                               int32_t q_offset, int32_t chunk_len,
                                               std::span<int32_t> out_planar_3d,
                                               int32_t* out_mrope_position_delta) noexcept {
    if (prompt_len <= 0 || q_offset < 0 || chunk_len <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    if (static_cast<int64_t>(q_offset) + static_cast<int64_t>(chunk_len) >
        static_cast<int64_t>(prompt_len)) {
        return WARP_ERR_INVALID_ARG;
    }
    const auto chunk_u = static_cast<size_t>(chunk_len);
    if (out_planar_3d.size() < 3U * chunk_u) {
        return WARP_ERR_INVALID_ARG;
    }
    if (const warp_status_t st = validate_qwen4_image_grids(prompt_len, image_grids);
        st != WARP_OK) {
        return st;
    }

    const Planar3dSlice slice{
        .q_offset = q_offset,
        .chunk_end = q_offset + chunk_len,
        .t_out = out_planar_3d.data(),
        .h_out = out_planar_3d.data() + chunk_u,
        .w_out = out_planar_3d.data() + (2U * chunk_u),
    };

    int32_t cur_pos = 0;
    int32_t cursor = 0;
    for (const Qwen4ImageGrid& grid : image_grids) {
        if (grid.token_offset > cursor) {
            fill_text_slice(cursor, grid.token_offset, cur_pos, slice);
            cur_pos += (grid.token_offset - cursor);
        }
        const int32_t llm_h = grid.grid_h / grid.spatial_merge_size;
        const int32_t llm_w = grid.grid_w / grid.spatial_merge_size;
        fill_image_slice(grid, llm_h, llm_w, cur_pos, slice);
        cur_pos += std::max({grid.grid_t, llm_h, llm_w});
        cursor = grid.token_offset + grid.token_count;
    }

    if (cursor < prompt_len) {
        fill_text_slice(cursor, prompt_len, cur_pos, slice);
        cur_pos += (prompt_len - cursor);
    }

    if (out_mrope_position_delta != nullptr) {
        *out_mrope_position_delta = cur_pos - prompt_len;
    }
    return WARP_OK;
}

Result<Qwen4MropePlan> build_qwen4_mrope_plan(std::span<const int32_t> prompt_tokens,
                                              std::span<const Qwen4ImageGrid> image_grids,
                                              int32_t expected_image_token_id) {
    if (prompt_tokens.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        return Result<Qwen4MropePlan>::failure("prompt_tokens exceeds int32 length limit");
    }
    const auto prompt_len = static_cast<int32_t>(prompt_tokens.size());
    if (validate_qwen4_image_grids(prompt_len, image_grids, prompt_tokens,
                                   expected_image_token_id) != WARP_OK) {
        return Result<Qwen4MropePlan>::failure(
            "invalid Qwen4 image grids or placeholder tokens for M-RoPE");
    }

    Qwen4MropePlan plan{};
    plan.prompt_len = prompt_len;
    if (prompt_len == 0) {
        plan.mrope_position_delta = 0;
        return Result<Qwen4MropePlan>::success(std::move(plan));
    }

    plan.planar_positions_3d.resize(3U * static_cast<size_t>(prompt_len));
    if (build_prefill_chunk_positions_3d(prompt_len, image_grids, 0, prompt_len,
                                         plan.planar_positions_3d,
                                         &plan.mrope_position_delta) != WARP_OK) {
        return Result<Qwen4MropePlan>::failure("failed to build Qwen4 3D M-RoPE positions");
    }
    return Result<Qwen4MropePlan>::success(std::move(plan));
}

warp_status_t slice_prefill_chunk_positions_3d(const Qwen4MropePlan& plan, int32_t q_offset,
                                               int32_t chunk_len,
                                               std::span<int32_t> out_planar_3d) noexcept {
    if (plan.prompt_len <= 0 ||
        plan.planar_positions_3d.size() != 3U * static_cast<size_t>(plan.prompt_len) ||
        q_offset < 0 || chunk_len <= 0 ||
        static_cast<int64_t>(q_offset) + static_cast<int64_t>(chunk_len) >
            static_cast<int64_t>(plan.prompt_len)) {
        return WARP_ERR_INVALID_ARG;
    }
    const auto chunk_u = static_cast<size_t>(chunk_len);
    if (out_planar_3d.size() < 3U * chunk_u) {
        return WARP_ERR_INVALID_ARG;
    }
    const auto off_u = static_cast<size_t>(q_offset);
    const size_t copy_bytes = chunk_u * sizeof(int32_t);
    std::memcpy(out_planar_3d.data(), plan.t_positions().data() + off_u, copy_bytes);
    std::memcpy(out_planar_3d.data() + chunk_u, plan.h_positions().data() + off_u, copy_bytes);
    std::memcpy(out_planar_3d.data() + (2U * chunk_u), plan.w_positions().data() + off_u,
                copy_bytes);
    return WARP_OK;
}

} // namespace warp::models::qwen4_35b
