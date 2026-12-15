#pragma once

#include "warpinfer/vmm_arenas.hpp"

#include <cstddef>
#include <cstdint>

namespace warpinfer::detail {

static_assert(sizeof(size_t) == sizeof(uint64_t), "WarpInfer targets Linux x86-64 exclusively");

[[nodiscard]] constexpr bool is_vmm_page_aligned_nonzero(uint64_t bytes) noexcept {
    return bytes != 0ULL && (bytes % kVmmPageBytes) == 0ULL;
}

[[nodiscard]] inline wi_status_t check_arena_ready(const VirtualArena& arena) noexcept {
    if (!arena.valid()) {
        return WI_ERR_INVALID_ARG;
    }
    if (arena.is_poisoned()) {
        return arena.poison_status();
    }
    return WI_OK;
}

[[nodiscard]] inline bool checked_range_in_bounds(size_t start, size_t count,
                                                  size_t limit) noexcept {
    uint64_t end = 0ULL;
    return checked_add_u64(static_cast<uint64_t>(start), static_cast<uint64_t>(count), end) &&
           end <= static_cast<uint64_t>(limit);
}

} // namespace warpinfer::detail
