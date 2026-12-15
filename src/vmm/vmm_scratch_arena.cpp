#include "vmm_internal.hpp"
#include "warp/vmm_arenas.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace warp {

namespace {

[[nodiscard]] warp_status_t validate_encoder_range(size_t encoder_pages, size_t rel_start_page,
                                                   size_t page_count) noexcept {
    if (page_count == 0U ||
        !detail::checked_range_in_bounds(rel_start_page, page_count, encoder_pages)) {
        return WARP_ERR_INVALID_ARG;
    }
    return WARP_OK;
}

} // namespace

// ---- ScratchSlice ----

bool ScratchSlice::overlaps(const ScratchSlice& other) const noexcept {
    if (!valid() || !other.valid()) {
        return false;
    }
    uint64_t end_a = 0ULL;
    uint64_t end_b = 0ULL;
    if (!checked_add_u64(va, size_bytes, end_a) ||
        !checked_add_u64(other.va, other.size_bytes, end_b)) {
        return false;
    }
    return va < end_b && other.va < end_a;
}

VmmOutcome<ScratchSlice> ScratchSlice::subslice(uint64_t rel_offset,
                                                uint64_t bytes) const noexcept {
    if (!valid() || bytes == 0ULL) {
        return VmmOutcome<ScratchSlice>{
            .value = std::nullopt,
            .status = WARP_ERR_INVALID_ARG,
            .error = {},
        };
    }
    if (uint64_t rel_end = 0ULL;
        !checked_add_u64(rel_offset, bytes, rel_end) || rel_end > size_bytes) {
        return VmmOutcome<ScratchSlice>{
            .value = std::nullopt,
            .status = WARP_ERR_INVALID_ARG,
            .error = {},
        };
    }
    uint64_t sub_va = 0ULL;
    uint64_t sub_offset = 0ULL;
    if (!checked_add_u64(va, rel_offset, sub_va) ||
        !checked_add_u64(offset_bytes, rel_offset, sub_offset)) {
        return VmmOutcome<ScratchSlice>{
            .value = std::nullopt,
            .status = WARP_ERR_INVALID_ARG,
            .error = {},
        };
    }
    return VmmOutcome<ScratchSlice>{
        .value = ScratchSlice{.va = sub_va, .offset_bytes = sub_offset, .size_bytes = bytes},
        .status = WARP_OK,
        .error = {},
    };
}

// ---- ScratchArena ----

ScratchArena::~ScratchArena() noexcept {
    reset_arena();
}

ScratchArena::ScratchArena(ScratchArena&& other) noexcept
    : arena_(std::move(other.arena_)), slab_pages_(std::exchange(other.slab_pages_, 0U)),
      encoder_start_page_(std::exchange(other.encoder_start_page_, 0U)),
      encoder_pages_(std::exchange(other.encoder_pages_, 0U)),
      encoder_mapped_pages_(std::exchange(other.encoder_mapped_pages_, 0U)),
      cursor_(std::exchange(other.cursor_, 0ULL)),
      peak_used_bytes_(std::exchange(other.peak_used_bytes_, 0ULL)),
      next_mark_token_(std::exchange(other.next_mark_token_, 1ULL)),
      slab_fault_status_(std::exchange(other.slab_fault_status_, WARP_OK)),
      active_marks_(std::move(other.active_marks_)) {}

ScratchArena& ScratchArena::operator=(ScratchArena&& other) noexcept {
    if (this != &other) {
        reset_arena();
        arena_ = std::move(other.arena_);
        slab_pages_ = std::exchange(other.slab_pages_, 0U);
        encoder_start_page_ = std::exchange(other.encoder_start_page_, 0U);
        encoder_pages_ = std::exchange(other.encoder_pages_, 0U);
        encoder_mapped_pages_ = std::exchange(other.encoder_mapped_pages_, 0U);
        cursor_ = std::exchange(other.cursor_, 0ULL);
        peak_used_bytes_ = std::exchange(other.peak_used_bytes_, 0ULL);
        next_mark_token_ = std::exchange(other.next_mark_token_, 1ULL);
        slab_fault_status_ = std::exchange(other.slab_fault_status_, WARP_OK);
        active_marks_ = std::move(other.active_marks_);
    }
    return *this;
}

warp_status_t ScratchArena::check_slab_ready() const noexcept {
    if (const warp_status_t ready = detail::check_arena_ready(arena_); ready != WARP_OK) {
        return ready;
    }
    return slab_fault_status_;
}

VmmOutcome<ScratchArena> ScratchArena::create(PhysicalPageReservoir& reservoir,
                                              StreamQuiescer& quiescer,
                                              const ScratchArenaConfig& config) {
    if (!detail::is_vmm_page_aligned_nonzero(config.slab_bytes) ||
        !detail::is_vmm_page_aligned_nonzero(config.encoder_region_bytes)) {
        return VmmOutcome<ScratchArena>::failure(WARP_ERR_INVALID_ARG,
                                                 "invalid ScratchArenaConfig dimensions");
    }

    const uint64_t slab_pages_u64 = config.slab_bytes / kVmmPageBytes;
    const uint64_t encoder_pages_u64 = config.encoder_region_bytes / kVmmPageBytes;
    uint64_t encoder_start_u64 = 0ULL;
    uint64_t virtual_bytes_u64 = 0ULL;
    if (uint64_t virtual_pages_u64 = 0ULL;
        !checked_add_u64(slab_pages_u64, 1ULL, encoder_start_u64) ||
        !checked_add_u64(encoder_start_u64, encoder_pages_u64, virtual_pages_u64) ||
        !checked_mul_u64(virtual_pages_u64, kVmmPageBytes, virtual_bytes_u64)) {
        return VmmOutcome<ScratchArena>::failure(WARP_ERR_INVALID_ARG,
                                                 "ScratchArena virtual size overflow");
    }

    const auto slab_pages = static_cast<size_t>(slab_pages_u64);
    VirtualArenaConfig arena_cfg;
    arena_cfg.virtual_bytes = virtual_bytes_u64;
    arena_cfg.trailing_guard_pages = 1U;
    arena_cfg.internal_guard_pages = {slab_pages};

    auto arena_out = VirtualArena::create(reservoir, quiescer, arena_cfg);
    if (!arena_out.ok()) {
        return VmmOutcome<ScratchArena>::failure(arena_out.status, std::move(arena_out.error));
    }

    // Map the always-resident RW slab immediately; EncoderRegion stays 100% Zero-Page RO at rest.
    if (const warp_status_t st = arena_out.value->map_range(0U, slab_pages); st != WARP_OK) {
        return VmmOutcome<ScratchArena>::failure(
            st, "ScratchArena failed to map always-resident RW slab");
    }

    ScratchArena scratch;
    scratch.arena_ = std::move(*arena_out.value);
    scratch.slab_pages_ = slab_pages;
    scratch.encoder_start_page_ = static_cast<size_t>(encoder_start_u64);
    scratch.encoder_pages_ = static_cast<size_t>(encoder_pages_u64);
    scratch.encoder_mapped_pages_ = 0U;
    scratch.active_marks_.reserve(16U);
    return VmmOutcome<ScratchArena>::success(std::move(scratch));
}

VmmOutcome<ScratchSlice> ScratchArena::alloc(uint64_t bytes, uint64_t align) {
    if (const warp_status_t ready = check_slab_ready(); ready != WARP_OK) {
        return VmmOutcome<ScratchSlice>::failure(ready, "ScratchArena is not ready");
    }
    if (bytes == 0ULL || align == 0ULL || align > kVmmPageBytes || !std::has_single_bit(align)) {
        return VmmOutcome<ScratchSlice>::failure(WARP_ERR_INVALID_ARG,
                                                 "invalid ScratchArena alloc size or alignment");
    }

    const uint64_t rem = cursor_ & (align - 1ULL);
    const uint64_t aligned = (rem == 0ULL) ? cursor_ : (cursor_ + (align - rem));

    uint64_t end = 0ULL;
    if (!checked_add_u64(aligned, bytes, end) || end > slab_bytes()) {
        return VmmOutcome<ScratchSlice>::failure(WARP_REFUSED_CAPACITY,
                                                 "ScratchArena slab capacity exceeded");
    }

    cursor_ = end;
    peak_used_bytes_ = std::max(peak_used_bytes_, cursor_);
    return VmmOutcome<ScratchSlice>::success(ScratchSlice{
        .va = slab_base_va() + aligned,
        .offset_bytes = aligned,
        .size_bytes = bytes,
    });
}

ScratchMark ScratchArena::mark() {
    if (check_slab_ready() != WARP_OK) {
        return ScratchMark{.offset_bytes = 0ULL, .token = 0ULL};
    }
    const ScratchMark current{.offset_bytes = cursor_, .token = next_mark_token_++};
    active_marks_.push_back(current);
    return current;
}

warp_status_t ScratchArena::reset(ScratchMark mark) noexcept {
    if (const warp_status_t ready = check_slab_ready(); ready != WARP_OK) {
        return ready;
    }
    for (size_t i = active_marks_.size(); i-- > 0U;) {
        if (active_marks_[i].token == mark.token &&
            active_marks_[i].offset_bytes == mark.offset_bytes) {
            cursor_ = mark.offset_bytes;
            while (active_marks_.size() > i) {
                active_marks_.pop_back();
            }
            return WARP_OK;
        }
    }
    return WARP_ERR_INVALID_ARG;
}

void ScratchArena::reset_all() noexcept {
    cursor_ = 0ULL;
    active_marks_.clear();
}

warp_status_t ScratchArena::map_encoder_range(size_t rel_start_page, size_t page_count) {
    if (const warp_status_t ready = check_slab_ready(); ready != WARP_OK) {
        return ready;
    }
    if (const warp_status_t st = validate_encoder_range(encoder_pages_, rel_start_page, page_count);
        st != WARP_OK) {
        return st;
    }
    const size_t mapped_before = arena_.mapped_pages();
    const warp_status_t st = arena_.map_range(encoder_start_page_ + rel_start_page, page_count);
    encoder_mapped_pages_ += arena_.mapped_pages() - mapped_before;
    return st;
}

warp_status_t ScratchArena::unmap_encoder_range(size_t rel_start_page, size_t page_count) {
    if (const warp_status_t ready = check_slab_ready(); ready != WARP_OK) {
        return ready;
    }
    if (const warp_status_t st = validate_encoder_range(encoder_pages_, rel_start_page, page_count);
        st != WARP_OK) {
        return st;
    }
    const size_t mapped_before = arena_.mapped_pages();
    const warp_status_t st = arena_.unmap_range(encoder_start_page_ + rel_start_page, page_count);
    encoder_mapped_pages_ -= mapped_before - arena_.mapped_pages();
    return st;
}

warp_status_t ScratchArena::replace_slab_page(size_t slab_page_idx) {
    if (const warp_status_t ready = check_slab_ready(); ready != WARP_OK) {
        return ready;
    }
    if (slab_page_idx >= slab_pages_) {
        return WARP_ERR_INVALID_ARG;
    }
    const warp_status_t st = arena_.replace_page(slab_page_idx);
    if (st != WARP_OK && !arena_.is_page_mapped(slab_page_idx)) {
        slab_fault_status_ = st;
    }
    return st;
}

void ScratchArena::reset_arena() noexcept {
    arena_.reset();
    slab_pages_ = 0U;
    encoder_start_page_ = 0U;
    encoder_pages_ = 0U;
    encoder_mapped_pages_ = 0U;
    cursor_ = 0ULL;
    peak_used_bytes_ = 0ULL;
    next_mark_token_ = 1ULL;
    slab_fault_status_ = WARP_OK;
    active_marks_.clear();
}

} // namespace warp
