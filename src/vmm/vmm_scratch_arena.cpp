#include "vmm_internal.hpp"
#include "warp/noexcept_mutex_lock.hpp"
#include "warp/vmm_arenas.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <memory>
#include <mutex>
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

[[nodiscard]] std::optional<size_t> find_free_encoder_run(const std::vector<uint8_t>& in_use,
                                                          size_t page_count) noexcept {
    if (page_count == 0U || page_count > in_use.size()) {
        return std::nullopt;
    }
    size_t run = 0U;
    for (size_t i = 0U; i < in_use.size(); ++i) {
        if (in_use[i] == 0U) {
            ++run;
            if (run == page_count) {
                return (i + 1U) - page_count;
            }
        } else {
            run = 0U;
        }
    }
    return std::nullopt;
}

struct EncoderReclaimRequest {
    detail::ScratchArenaEncoderState::ReclaimFn cb;
    size_t deficit = 0U;
};

} // namespace

struct ScratchArenaEncoderOps {
    [[nodiscard]] static warp_status_t
    check_slab_ready(const VirtualArena& arena,
                     const detail::ScratchArenaEncoderState* encoder) noexcept {
        if (const warp_status_t ready = detail::check_arena_ready(arena); ready != WARP_OK) {
            return ready;
        }
        if (encoder == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }
        return encoder->slab_fault_status.load();
    }

    [[nodiscard]] static std::optional<EncoderReclaimRequest>
    prepare_reclaim_request_locked(const VirtualArena& arena,
                                   const detail::ScratchArenaEncoderState& encoder,
                                   warp_status_t st, size_t page_count) {
        if ((st != WARP_ERR_OUT_OF_MEMORY && st != WARP_REFUSED_CAPACITY) || arena.is_poisoned() ||
            !encoder.reclaim_cb) {
            return std::nullopt;
        }
        size_t reusable = 0U;
        if (const PhysicalPageReservoir* res = arena.reservoir(); res != nullptr) {
            const uint64_t cap_headroom =
                sat_sub_u64(sat_sub_u64(res->max_pages(), 1ULL), res->in_use_pages());
            reusable = std::min(res->free_pool_pages(), static_cast<size_t>(cap_headroom));
        }
        const size_t deficit = (page_count > reusable) ? (page_count - reusable) : page_count;
        return EncoderReclaimRequest{.cb = encoder.reclaim_cb, .deficit = deficit};
    }

    static void release_encoder_reservation_locked(detail::ScratchArenaEncoderState& encoder,
                                                   size_t rel_start_page,
                                                   size_t page_count) noexcept {
        if (detail::checked_range_in_bounds(rel_start_page, page_count,
                                            encoder.page_in_use.size())) {
            std::fill_n(encoder.page_in_use.begin() + static_cast<std::ptrdiff_t>(rel_start_page),
                        page_count, uint8_t{0U});
        }
    }

    [[nodiscard]] static warp_status_t map_reserved_encoder_range_under_borrow_lock(
        VirtualArena& arena, detail::ScratchArenaEncoderState& encoder, size_t encoder_start_page,
        size_t rel_start_page, size_t page_count, warp_status_t st,
        std::optional<EncoderReclaimRequest> next_reclaim) {
        size_t reclaim_requested_total = 0U;
        constexpr size_t kMaxReclaimAttempts = 4U;
        size_t attempt = 0U;
        while (attempt < kMaxReclaimAttempts && next_reclaim.has_value()) {
            const EncoderReclaimRequest req = std::move(*next_reclaim);
            next_reclaim.reset();
            reclaim_requested_total += req.deficit;

            // Invoke reclaim strictly outside encoder.mu_ so governor/MoE locks never invert.
            const warp_status_t reclaim_st = req.cb(req.deficit);

            const std::scoped_lock lock(encoder.mu_);
            if (const warp_status_t ready = check_slab_ready(arena, &encoder); ready != WARP_OK) {
                st = ready;
            } else if (reclaim_st == WARP_OK) {
                const size_t retry_before = arena.mapped_pages();
                st = arena.map_range(encoder_start_page + rel_start_page, page_count);
                encoder.mapped_pages += arena.mapped_pages() - retry_before;
                if (attempt + 1U < kMaxReclaimAttempts) {
                    next_reclaim = prepare_reclaim_request_locked(arena, encoder, st, page_count);
                }
            }
            ++attempt;
        }

        if (st != WARP_OK) {
            detail::ScratchArenaEncoderState::ReleaseFn release_cb;
            {
                const std::scoped_lock lock(encoder.mu_);
                release_encoder_reservation_locked(encoder, rel_start_page, page_count);
                if (reclaim_requested_total > 0U && !arena.is_poisoned() && encoder.release_cb) {
                    release_cb = encoder.release_cb;
                }
            }
            if (release_cb) {
                release_cb(reclaim_requested_total);
            }
        }
        return st;
    }
};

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
    scratch.encoder_ = std::make_unique<detail::ScratchArenaEncoderState>();
    scratch.arena_ = std::move(*arena_out.value);
    scratch.state_.slab_pages = slab_pages;
    scratch.state_.encoder_start_page = static_cast<size_t>(encoder_start_u64);
    scratch.state_.encoder_pages = static_cast<size_t>(encoder_pages_u64);
    scratch.encoder_->mapped_pages = 0U;
    scratch.encoder_->page_in_use.assign(scratch.state_.encoder_pages, uint8_t{0U});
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

void ScratchArena::set_encoder_borrow_reclaim_callback(EncoderBorrowReclaimFn cb) noexcept {
    if (encoder_ == nullptr) {
        return;
    }
    const NoexceptMutexLock lock(encoder_->mu_);
    encoder_->reclaim_cb.swap(cb);
}

void ScratchArena::set_encoder_borrow_release_callback(EncoderBorrowReleaseFn cb) noexcept {
    if (encoder_ == nullptr) {
        return;
    }
    const NoexceptMutexLock lock(encoder_->mu_);
    encoder_->release_cb.swap(cb);
}

size_t ScratchArena::encoder_mapped_pages() const noexcept {
    if (encoder_ == nullptr) {
        return 0U;
    }
    const NoexceptMutexLock lock(encoder_->mu_);
    return encoder_->mapped_pages;
}

VmmOutcome<ScratchSlice> ScratchArena::alloc(uint64_t bytes, uint64_t align) {
    if (const warp_status_t ready =
            ScratchArenaEncoderOps::check_slab_ready(arena_, encoder_.get());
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
    if (ScratchArenaEncoderOps::check_slab_ready(arena_, encoder_.get()) != WARP_OK) {
        return ScratchMark{.offset_bytes = 0ULL, .token = 0ULL};
    }
    const ScratchMark current{.offset_bytes = state_.cursor, .token = state_.next_mark_token++};
    state_.active_marks.push_back(current);
    return current;
}

warp_status_t ScratchArena::reset(ScratchMark mark) noexcept {
    if (const warp_status_t ready =
            ScratchArenaEncoderOps::check_slab_ready(arena_, encoder_.get());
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
    if (ScratchArenaEncoderOps::check_slab_ready(arena_, encoder_.get()) != WARP_OK) {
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

VmmOutcome<size_t> ScratchArena::map_encoder_auto(size_t page_count) {
    if (encoder_ == nullptr) {
        return VmmOutcome<size_t>::failure(WARP_ERR_INVALID_ARG, "ScratchArena is not ready");
    }
    const std::scoped_lock borrow_lock(encoder_->borrow_mu_);
    size_t rel_start_page = 0U;
    warp_status_t st = WARP_OK;
    std::optional<EncoderReclaimRequest> next_reclaim;
    {
        const std::scoped_lock lock(encoder_->mu_);
        if (const warp_status_t ready =
                ScratchArenaEncoderOps::check_slab_ready(arena_, encoder_.get());
            ready != WARP_OK) {
            return VmmOutcome<size_t>::failure(ready, "ScratchArena is not ready");
        }
        if (page_count == 0U || page_count > state_.encoder_pages) {
            return VmmOutcome<size_t>::failure(WARP_ERR_INVALID_ARG,
                                               "invalid ScratchArena encoder borrow page_count");
        }
        const std::optional<size_t> rel_start =
            find_free_encoder_run(encoder_->page_in_use, page_count);
        if (!rel_start.has_value()) {
            return VmmOutcome<size_t>::failure(
                WARP_REFUSED_CAPACITY,
                "ScratchArena EncoderRegion has no contiguous free page range");
        }
        rel_start_page = *rel_start;
        std::fill_n(encoder_->page_in_use.begin() + static_cast<std::ptrdiff_t>(rel_start_page),
                    page_count, uint8_t{1U});
        const size_t mapped_before = arena_.mapped_pages();
        st = arena_.map_range(state_.encoder_start_page + rel_start_page, page_count);
        encoder_->mapped_pages += arena_.mapped_pages() - mapped_before;
        if (st == WARP_OK) {
            return VmmOutcome<size_t>::success(rel_start_page);
        }
        next_reclaim = ScratchArenaEncoderOps::prepare_reclaim_request_locked(arena_, *encoder_, st,
                                                                              page_count);
    }

    st = ScratchArenaEncoderOps::map_reserved_encoder_range_under_borrow_lock(
        arena_, *encoder_, state_.encoder_start_page, rel_start_page, page_count, st,
        std::move(next_reclaim));
    if (st != WARP_OK) {
        return VmmOutcome<size_t>::failure(st, "ScratchArena failed to map auto encoder range");
    }
    return VmmOutcome<size_t>::success(rel_start_page);
}

warp_status_t ScratchArena::map_encoder_range(size_t rel_start_page, size_t page_count) {
    if (encoder_ == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    const std::scoped_lock borrow_lock(encoder_->borrow_mu_);
    warp_status_t st = WARP_OK;
    std::optional<EncoderReclaimRequest> next_reclaim;
    {
        const std::scoped_lock lock(encoder_->mu_);
        if (const warp_status_t ready =
                ScratchArenaEncoderOps::check_slab_ready(arena_, encoder_.get());
            ready != WARP_OK) {
            return ready;
        }
        if (const warp_status_t valid_st =
                validate_encoder_range(state_.encoder_pages, rel_start_page, page_count);
            valid_st != WARP_OK) {
            return valid_st;
        }
        for (size_t i = 0U; i < page_count; ++i) {
            if (encoder_->page_in_use[rel_start_page + i] != 0U) {
                return WARP_ERR_INVALID_ARG;
            }
        }
        std::fill_n(encoder_->page_in_use.begin() + static_cast<std::ptrdiff_t>(rel_start_page),
                    page_count, uint8_t{1U});
        const size_t mapped_before = arena_.mapped_pages();
        st = arena_.map_range(state_.encoder_start_page + rel_start_page, page_count);
        encoder_->mapped_pages += arena_.mapped_pages() - mapped_before;
        if (st == WARP_OK) {
            return WARP_OK;
        }
        next_reclaim = ScratchArenaEncoderOps::prepare_reclaim_request_locked(arena_, *encoder_, st,
                                                                              page_count);
    }
    return ScratchArenaEncoderOps::map_reserved_encoder_range_under_borrow_lock(
        arena_, *encoder_, state_.encoder_start_page, rel_start_page, page_count, st,
        std::move(next_reclaim));
}

warp_status_t ScratchArena::unmap_encoder_range(size_t rel_start_page, size_t page_count) {
    if (encoder_ == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    const std::scoped_lock borrow_lock(encoder_->borrow_mu_);
    EncoderBorrowReleaseFn release_cb;
    size_t unmapped_count = 0U;
    bool notify_release = false;
    warp_status_t st = WARP_OK;

    {
        const std::scoped_lock lock(encoder_->mu_);
        if (const warp_status_t ready =
                ScratchArenaEncoderOps::check_slab_ready(arena_, encoder_.get());
            ready != WARP_OK) {
            return ready;
        }
        if (const warp_status_t valid_st =
                validate_encoder_range(state_.encoder_pages, rel_start_page, page_count);
            valid_st != WARP_OK) {
            return valid_st;
        }
        const size_t mapped_before = arena_.mapped_pages();
        st = arena_.unmap_range(state_.encoder_start_page + rel_start_page, page_count);
        unmapped_count = mapped_before - arena_.mapped_pages();
        encoder_->mapped_pages -= unmapped_count;
        if (unmapped_count > 0U) {
            for (size_t i = 0U; i < page_count; ++i) {
                if (!arena_.is_page_mapped(state_.encoder_start_page + rel_start_page + i)) {
                    encoder_->page_in_use[rel_start_page + i] = 0U;
                }
            }
            if (!arena_.is_poisoned() && encoder_->release_cb) {
                release_cb = encoder_->release_cb;
                notify_release = true;
            }
        }
    }

    if (notify_release) {
        release_cb(unmapped_count);
    }
    return st;
}

warp_status_t ScratchArena::replace_slab_page(size_t slab_page_idx) {
    if (encoder_ == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    const std::scoped_lock lock(encoder_->mu_);
    if (const warp_status_t ready =
            ScratchArenaEncoderOps::check_slab_ready(arena_, encoder_.get());
        ready != WARP_OK) {
        return ready;
    }
    if (slab_page_idx >= state_.slab_pages) {
        return WARP_ERR_INVALID_ARG;
    }
    const warp_status_t st = arena_.replace_page(slab_page_idx);
    if (st != WARP_OK && !arena_.is_page_mapped(slab_page_idx)) {
        encoder_->slab_fault_status.store(st);
    }
    return st;
}

void ScratchArena::reset_arena() noexcept {
    EncoderBorrowReclaimFn old_reclaim;
    EncoderBorrowReleaseFn old_release;
    if (encoder_ != nullptr) {
        const NoexceptMutexLock borrow_lock(encoder_->borrow_mu_);
        const NoexceptMutexLock lock(encoder_->mu_);
        arena_.reset();
        old_reclaim.swap(encoder_->reclaim_cb);
        old_release.swap(encoder_->release_cb);
        encoder_->mapped_pages = 0U;
        encoder_->page_in_use.clear();
        encoder_->slab_fault_status.store(WARP_OK);
        state_ = State{};
    } else {
        arena_.reset();
        state_ = State{};
    }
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

VmmOutcome<ScopedEncoderBorrow> ScopedEncoderBorrow::acquire_auto(ScratchArena& arena,
                                                                  size_t page_count) {
    auto start_out = arena.map_encoder_auto(page_count);
    if (!start_out.ok()) {
        return VmmOutcome<ScopedEncoderBorrow>::failure(
            start_out.status, start_out.error.empty()
                                  ? "ScopedEncoderBorrow failed to auto-map encoder range"
                                  : std::move(start_out.error));
    }
    return VmmOutcome<ScopedEncoderBorrow>::success(
        ScopedEncoderBorrow(&arena, *start_out.value, page_count));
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
