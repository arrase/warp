#include "vmm_internal.hpp"
#include "warp/vmm_arenas.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <optional>
#include <string>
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

[[nodiscard]] warp_status_t check_slab_ready(const VirtualArena& arena,
                                             warp_status_t slab_fault_status) noexcept {
    if (const warp_status_t ready = detail::check_arena_ready(arena); ready != WARP_OK) {
        return ready;
    }
    return slab_fault_status;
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

ScratchArena::State::State(State&& other) noexcept
    : slab_pages(std::exchange(other.slab_pages, 0U)),
      encoder_start_page(std::exchange(other.encoder_start_page, 0U)),
      encoder_pages(std::exchange(other.encoder_pages, 0U)),
      encoder_mapped_pages(std::exchange(other.encoder_mapped_pages, 0U)),
      persistent_bytes(std::exchange(other.persistent_bytes, 0ULL)),
      persistent_used_bytes(std::exchange(other.persistent_used_bytes, 0ULL)),
      cursor(std::exchange(other.cursor, 0ULL)),
      peak_used_bytes(std::exchange(other.peak_used_bytes, 0ULL)),
      next_mark_token(std::exchange(other.next_mark_token, 1ULL)),
      slab_fault_status(std::exchange(other.slab_fault_status, WARP_OK)),
      active_marks(std::move(other.active_marks)),
      persistent_free(std::move(other.persistent_free)),
      persistent_allocs(std::move(other.persistent_allocs)) {}

ScratchArena::State& ScratchArena::State::operator=(State&& other) noexcept {
    if (this != &other) {
        slab_pages = std::exchange(other.slab_pages, 0U);
        encoder_start_page = std::exchange(other.encoder_start_page, 0U);
        encoder_pages = std::exchange(other.encoder_pages, 0U);
        encoder_mapped_pages = std::exchange(other.encoder_mapped_pages, 0U);
        persistent_bytes = std::exchange(other.persistent_bytes, 0ULL);
        persistent_used_bytes = std::exchange(other.persistent_used_bytes, 0ULL);
        cursor = std::exchange(other.cursor, 0ULL);
        peak_used_bytes = std::exchange(other.peak_used_bytes, 0ULL);
        next_mark_token = std::exchange(other.next_mark_token, 1ULL);
        slab_fault_status = std::exchange(other.slab_fault_status, WARP_OK);
        active_marks = std::move(other.active_marks);
        persistent_free = std::move(other.persistent_free);
        persistent_allocs = std::move(other.persistent_allocs);
    }
    return *this;
}

VmmOutcome<ScratchArena> ScratchArena::create(PhysicalPageReservoir& reservoir,
                                              StreamQuiescer& quiescer,
                                              const ScratchArenaConfig& config) {
    if (!detail::is_vmm_page_aligned_nonzero(config.slab_bytes) ||
        !detail::is_vmm_page_aligned_nonzero(config.encoder_region_bytes)) {
        return VmmOutcome<ScratchArena>::failure(WARP_ERR_INVALID_ARG,
                                                 "invalid ScratchArenaConfig dimensions");
    }

    const uint64_t persistent_bytes = config.persistent_bytes.value_or(
        (config.slab_bytes >= kVaScratchBytes) ? kDefaultPersistentScratchBytes : 0ULL);
    if (persistent_bytes >= config.slab_bytes || (persistent_bytes % 256ULL) != 0ULL) {
        return VmmOutcome<ScratchArena>::failure(WARP_ERR_INVALID_ARG,
                                                 "invalid ScratchArenaConfig persistent_bytes");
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
    scratch.state_.slab_pages = slab_pages;
    scratch.state_.encoder_start_page = static_cast<size_t>(encoder_start_u64);
    scratch.state_.encoder_pages = static_cast<size_t>(encoder_pages_u64);
    scratch.state_.encoder_mapped_pages = 0U;
    scratch.state_.persistent_bytes = persistent_bytes;
    scratch.state_.active_marks.reserve(16U);
    if (persistent_bytes > 0ULL) {
        scratch.state_.persistent_free.reserve(16U);
        scratch.state_.persistent_allocs.reserve(16U);
        scratch.state_.persistent_free.push_back(
            PersistentBlock{.offset = 0ULL, .size = persistent_bytes});
    }
    return VmmOutcome<ScratchArena>::success(std::move(scratch));
}

VmmOutcome<ScratchSlice> ScratchArena::alloc(uint64_t bytes, uint64_t align) {
    if (const warp_status_t ready = check_slab_ready(arena_, state_.slab_fault_status);
        ready != WARP_OK) {
        return VmmOutcome<ScratchSlice>::failure(ready, "ScratchArena is not ready");
    }
    if (bytes == 0ULL || align == 0ULL || align > kVmmPageBytes || !std::has_single_bit(align)) {
        return VmmOutcome<ScratchSlice>::failure(WARP_ERR_INVALID_ARG,
                                                 "invalid ScratchArena alloc size or alignment");
    }

    const uint64_t cur_va = transient_base_va() + state_.cursor;
    const uint64_t rem = cur_va & (align - 1ULL);
    const uint64_t pad = (rem == 0ULL) ? 0ULL : (align - rem);

    uint64_t aligned = 0ULL;
    uint64_t end = 0ULL;
    if (!checked_add_u64(state_.cursor, pad, aligned) || !checked_add_u64(aligned, bytes, end) ||
        end > transient_bytes()) {
        return VmmOutcome<ScratchSlice>::failure(WARP_REFUSED_CAPACITY,
                                                 "ScratchArena slab capacity exceeded");
    }

    state_.cursor = end;
    state_.peak_used_bytes = std::max(state_.peak_used_bytes, state_.cursor);
    return VmmOutcome<ScratchSlice>::success(ScratchSlice{
        .va = transient_base_va() + aligned,
        .offset_bytes = aligned,
        .size_bytes = bytes,
    });
}

ScratchMark ScratchArena::mark() {
    if (check_slab_ready(arena_, state_.slab_fault_status) != WARP_OK) {
        return ScratchMark{.offset_bytes = 0ULL, .token = 0ULL};
    }
    const ScratchMark current{.offset_bytes = state_.cursor, .token = state_.next_mark_token++};
    state_.active_marks.push_back(current);
    return current;
}

warp_status_t ScratchArena::reset(ScratchMark mark) noexcept {
    if (const warp_status_t ready = check_slab_ready(arena_, state_.slab_fault_status);
        ready != WARP_OK) {
        return ready;
    }
    for (size_t i = state_.active_marks.size(); i-- > 0U;) {
        if (state_.active_marks[i].token == mark.token &&
            state_.active_marks[i].offset_bytes == mark.offset_bytes) {
            state_.cursor = mark.offset_bytes;
            while (state_.active_marks.size() > i) {
                state_.active_marks.pop_back();
            }
            return WARP_OK;
        }
    }
    return WARP_ERR_INVALID_ARG;
}

void ScratchArena::reset_all() noexcept {
    state_.cursor = 0ULL;
    state_.active_marks.clear();
}

Result<uint64_t> ScratchArena::alloc_persistent(size_t bytes, size_t align) {
    if (check_slab_ready(arena_, state_.slab_fault_status) != WARP_OK) {
        return Result<uint64_t>::failure("ScratchArena is not ready");
    }
    const auto bytes_u64 = static_cast<uint64_t>(bytes);
    const auto align_u64 = static_cast<uint64_t>(align);
    if (bytes_u64 == 0ULL || align_u64 == 0ULL || align_u64 > kVmmPageBytes ||
        !std::has_single_bit(align_u64)) {
        return Result<uint64_t>::failure("invalid ScratchArena alloc_persistent size or alignment");
    }

    const uint64_t base = slab_base_va();
    for (size_t i = 0U; i < state_.persistent_free.size(); ++i) {
        const PersistentBlock fb = state_.persistent_free[i];
        const uint64_t block_va = base + fb.offset;
        const uint64_t rem = block_va & (align_u64 - 1ULL);
        const uint64_t pad = (rem == 0ULL) ? 0ULL : (align_u64 - rem);

        uint64_t needed = 0ULL;
        if (!checked_add_u64(pad, bytes_u64, needed) || needed > fb.size) {
            continue;
        }

        // Maintain capacity >= free + allocs + 3 so free_persistent() never reallocates.
        state_.persistent_free.reserve(state_.persistent_free.size() +
                                       state_.persistent_allocs.size() + 3U);
        state_.persistent_allocs.reserve(state_.persistent_allocs.size() + 1U);

        const uint64_t alloc_offset = fb.offset + pad;
        if (const uint64_t suffix_size = fb.size - needed; pad > 0ULL && suffix_size > 0ULL) {
            state_.persistent_free[i] = PersistentBlock{.offset = fb.offset, .size = pad};
            state_.persistent_free.insert(
                state_.persistent_free.begin() + static_cast<std::ptrdiff_t>(i + 1U),
                PersistentBlock{.offset = alloc_offset + bytes_u64, .size = suffix_size});
        } else if (pad > 0ULL) {
            state_.persistent_free[i] = PersistentBlock{.offset = fb.offset, .size = pad};
        } else if (suffix_size > 0ULL) {
            state_.persistent_free[i] =
                PersistentBlock{.offset = alloc_offset + bytes_u64, .size = suffix_size};
        } else {
            state_.persistent_free.erase(state_.persistent_free.begin() +
                                         static_cast<std::ptrdiff_t>(i));
        }

        state_.persistent_allocs.push_back(
            PersistentBlock{.offset = alloc_offset, .size = bytes_u64});
        state_.persistent_used_bytes += bytes_u64;
        return Result<uint64_t>::success(base + alloc_offset);
    }

    return Result<uint64_t>::failure("ScratchArena persistent slice capacity exceeded");
}

void ScratchArena::free_persistent(uint64_t va) noexcept {
    if (va == 0ULL || !valid() || va < slab_base_va()) {
        return;
    }
    const uint64_t rel_offset = va - slab_base_va();
    const auto alloc_it = std::ranges::find_if(
        state_.persistent_allocs,
        [rel_offset](const PersistentBlock& blk) noexcept { return blk.offset == rel_offset; });
    if (alloc_it == state_.persistent_allocs.end()) {
        return;
    }

    const uint64_t size = alloc_it->size;
    *alloc_it = state_.persistent_allocs.back();
    state_.persistent_allocs.pop_back();
    state_.persistent_used_bytes -= size;

    const auto pos =
        std::ranges::lower_bound(state_.persistent_free, rel_offset, {}, &PersistentBlock::offset);
    const bool merge_left = (pos != state_.persistent_free.begin()) &&
                            ((std::prev(pos)->offset + std::prev(pos)->size) == rel_offset);
    const bool merge_right =
        (pos != state_.persistent_free.end()) && ((rel_offset + size) == pos->offset);

    if (merge_left && merge_right) {
        const auto left = std::prev(pos);
        left->size += size + pos->size;
        state_.persistent_free.erase(pos);
    } else if (merge_left) {
        std::prev(pos)->size += size;
    } else if (merge_right) {
        pos->offset = rel_offset;
        pos->size += size;
    } else {
        state_.persistent_free.insert(pos, PersistentBlock{.offset = rel_offset, .size = size});
    }
}

warp_status_t ScratchArena::map_encoder_range(size_t rel_start_page, size_t page_count) {
    if (const warp_status_t ready = check_slab_ready(arena_, state_.slab_fault_status);
        ready != WARP_OK) {
        return ready;
    }
    if (const warp_status_t st =
            validate_encoder_range(state_.encoder_pages, rel_start_page, page_count);
        st != WARP_OK) {
        return st;
    }
    const size_t mapped_before = arena_.mapped_pages();
    const warp_status_t st =
        arena_.map_range(state_.encoder_start_page + rel_start_page, page_count);
    state_.encoder_mapped_pages += arena_.mapped_pages() - mapped_before;
    return st;
}

warp_status_t ScratchArena::unmap_encoder_range(size_t rel_start_page, size_t page_count) {
    if (const warp_status_t ready = check_slab_ready(arena_, state_.slab_fault_status);
        ready != WARP_OK) {
        return ready;
    }
    if (const warp_status_t st =
            validate_encoder_range(state_.encoder_pages, rel_start_page, page_count);
        st != WARP_OK) {
        return st;
    }
    const size_t mapped_before = arena_.mapped_pages();
    const warp_status_t st =
        arena_.unmap_range(state_.encoder_start_page + rel_start_page, page_count);
    state_.encoder_mapped_pages -= mapped_before - arena_.mapped_pages();
    return st;
}

warp_status_t ScratchArena::replace_slab_page(size_t slab_page_idx) {
    if (const warp_status_t ready = check_slab_ready(arena_, state_.slab_fault_status);
        ready != WARP_OK) {
        return ready;
    }
    if (slab_page_idx >= state_.slab_pages) {
        return WARP_ERR_INVALID_ARG;
    }
    const warp_status_t st = arena_.replace_page(slab_page_idx);
    if (st != WARP_OK && !arena_.is_page_mapped(slab_page_idx)) {
        state_.slab_fault_status = st;
    }
    return st;
}

void ScratchArena::reset_arena() noexcept {
    arena_.reset();
    state_ = State{};
}

// ---- ScopedPersistentScratch ----

ScopedPersistentScratch::ScopedPersistentScratch(ScratchArena* arena, uint64_t va,
                                                 size_t size_bytes) noexcept
    : arena_(arena), va_(va), size_bytes_(size_bytes) {}

ScopedPersistentScratch::~ScopedPersistentScratch() noexcept {
    reset();
}

ScopedPersistentScratch::ScopedPersistentScratch(ScopedPersistentScratch&& other) noexcept
    : arena_(std::exchange(other.arena_, nullptr)), va_(std::exchange(other.va_, 0ULL)),
      size_bytes_(std::exchange(other.size_bytes_, 0U)) {}

ScopedPersistentScratch&
ScopedPersistentScratch::operator=(ScopedPersistentScratch&& other) noexcept {
    if (this != &other) {
        reset();
        arena_ = std::exchange(other.arena_, nullptr);
        va_ = std::exchange(other.va_, 0ULL);
        size_bytes_ = std::exchange(other.size_bytes_, 0U);
    }
    return *this;
}

Result<ScopedPersistentScratch> ScopedPersistentScratch::allocate(ScratchArena& arena, size_t bytes,
                                                                  size_t align) {
    auto va_res = arena.alloc_persistent(bytes, align);
    if (!va_res.ok()) {
        return Result<ScopedPersistentScratch>::failure(std::move(va_res.error));
    }
    return Result<ScopedPersistentScratch>::success(
        ScopedPersistentScratch(&arena, *va_res.value, bytes));
}

void ScopedPersistentScratch::reset() noexcept {
    if (arena_ != nullptr && va_ != 0ULL) {
        arena_->free_persistent(va_);
    }
    arena_ = nullptr;
    va_ = 0ULL;
    size_bytes_ = 0U;
}

// ---- ScopedEncoderBorrow ----

ScopedEncoderBorrow::ScopedEncoderBorrow(ScratchArena* arena, size_t rel_start_page,
                                         size_t page_count) noexcept
    : arena_(arena), rel_start_page_(rel_start_page), page_count_(page_count) {}

ScopedEncoderBorrow::~ScopedEncoderBorrow() noexcept {
    reset();
}

ScopedEncoderBorrow::ScopedEncoderBorrow(ScopedEncoderBorrow&& other) noexcept
    : arena_(std::exchange(other.arena_, nullptr)),
      rel_start_page_(std::exchange(other.rel_start_page_, 0U)),
      page_count_(std::exchange(other.page_count_, 0U)) {}

ScopedEncoderBorrow& ScopedEncoderBorrow::operator=(ScopedEncoderBorrow&& other) noexcept {
    if (this != &other) {
        reset();
        arena_ = std::exchange(other.arena_, nullptr);
        rel_start_page_ = std::exchange(other.rel_start_page_, 0U);
        page_count_ = std::exchange(other.page_count_, 0U);
    }
    return *this;
}

VmmOutcome<ScopedEncoderBorrow>
ScopedEncoderBorrow::acquire(ScratchArena& arena, size_t rel_start_page, size_t page_count) {
    if (const warp_status_t st = arena.map_encoder_range(rel_start_page, page_count);
        st != WARP_OK) {
        return VmmOutcome<ScopedEncoderBorrow>::failure(
            st, "ScopedEncoderBorrow failed to map encoder range");
    }
    return VmmOutcome<ScopedEncoderBorrow>::success(
        ScopedEncoderBorrow(&arena, rel_start_page, page_count));
}

void ScopedEncoderBorrow::reset() noexcept {
    if (arena_ != nullptr && page_count_ > 0U) {
        (void)arena_->unmap_encoder_range(rel_start_page_, page_count_);
    }
    arena_ = nullptr;
    rel_start_page_ = 0U;
    page_count_ = 0U;
}

VmmDevicePtr ScopedEncoderBorrow::base_va() const noexcept {
    if (!valid()) {
        return 0ULL;
    }
    return arena_->encoder_base_va() + (static_cast<uint64_t>(rel_start_page_) * kVmmPageBytes);
}

} // namespace warp
