#include "vmm_internal.hpp"
#include "warp/vmm_arenas.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace warp {

namespace {

struct KvSubBlockGeometry {
    uint32_t blocks_per_page = 0U;
    uint32_t shift = 0U;
    std::array<uint64_t, 2> valid_slot_mask{0ULL, 0ULL};
};

[[nodiscard]] std::optional<KvSubBlockGeometry>
resolve_kv_sub_block_geometry(uint32_t sub_block_bytes) noexcept {
    switch (sub_block_bytes) {
    case kKvSubBlock16KiB:
        return KvSubBlockGeometry{
            .blocks_per_page = 128U,
            .shift = 7U,
            .valid_slot_mask = {~0ULL, ~0ULL},
        };
    case kKvSubBlock32KiB:
        return KvSubBlockGeometry{
            .blocks_per_page = 64U,
            .shift = 6U,
            .valid_slot_mask = {~0ULL, 0ULL},
        };
    case kKvSubBlock64KiB:
        return KvSubBlockGeometry{
            .blocks_per_page = 32U,
            .shift = 5U,
            .valid_slot_mask = {(1ULL << 32U) - 1ULL, 0ULL},
        };
    default:
        return std::nullopt;
    }
}

} // namespace

// ---- KvArena::TwoLevelBitset ----

void KvArena::TwoLevelBitset::init(size_t num_bits, bool initial_value) {
    const size_t num_words = (num_bits + 63U) / 64U;
    const size_t num_summary = (num_words + 63U) / 64U;
    if (!initial_value) {
        words.assign(num_words, 0ULL);
        summary.assign(num_summary, 0ULL);
        return;
    }

    words.assign(num_words, ~0ULL);
    if (const size_t tail_bits = num_bits % 64U; tail_bits != 0U) {
        words.back() = (1ULL << tail_bits) - 1ULL;
    }
    summary.assign(num_summary, ~0ULL);
    if (const size_t tail_words = num_words % 64U; tail_words != 0U) {
        summary.back() = (1ULL << tail_words) - 1ULL;
    }
}

void KvArena::TwoLevelBitset::set(size_t idx) noexcept {
    const size_t word_idx = idx >> 6U;
    const auto bit = static_cast<unsigned>(idx & 63U);
    words[word_idx] |= (1ULL << bit);

    const size_t sum_idx = word_idx >> 6U;
    const auto sum_bit = static_cast<unsigned>(word_idx & 63U);
    summary[sum_idx] |= (1ULL << sum_bit);
}

void KvArena::TwoLevelBitset::clear(size_t idx) noexcept {
    const size_t word_idx = idx >> 6U;
    const auto bit = static_cast<unsigned>(idx & 63U);
    words[word_idx] &= ~(1ULL << bit);
    if (words[word_idx] == 0ULL) {
        const size_t sum_idx = word_idx >> 6U;
        const auto sum_bit = static_cast<unsigned>(word_idx & 63U);
        summary[sum_idx] &= ~(1ULL << sum_bit);
    }
}

std::optional<size_t> KvArena::TwoLevelBitset::find_first_set() const noexcept {
    for (size_t sum_idx = 0U; sum_idx < summary.size(); ++sum_idx) {
        const uint64_t sum_word = summary[sum_idx];
        if (sum_word == 0ULL) {
            continue;
        }
        const size_t word_idx = (sum_idx << 6U) + static_cast<size_t>(std::countr_zero(sum_word));
        const auto bit_idx = static_cast<size_t>(std::countr_zero(words[word_idx]));
        return (word_idx << 6U) + bit_idx;
    }
    return std::nullopt;
}

std::optional<size_t> KvArena::TwoLevelBitset::find_last_set_below(size_t limit) const noexcept {
    if (limit == 0U || words.empty()) {
        return std::nullopt;
    }
    const size_t max_idx = std::min(limit - 1U, (words.size() << 6U) - 1U);
    const size_t max_word = max_idx >> 6U;
    const size_t max_sum = max_word >> 6U;

    for (size_t sum_idx = max_sum + 1U; sum_idx-- > 0U;) {
        uint64_t sum_word = summary[sum_idx];
        if (sum_idx == max_sum) {
            sum_word &= ~0ULL >> (63U - static_cast<unsigned>(max_word & 63U));
        }
        while (sum_word != 0ULL) {
            const unsigned sbit = 63U - static_cast<unsigned>(std::countl_zero(sum_word));
            const size_t word_idx = (sum_idx << 6U) + sbit;
            uint64_t word = words[word_idx];
            if (word_idx == max_word) {
                word &= ~0ULL >> (63U - static_cast<unsigned>(max_idx & 63U));
            }
            if (word != 0ULL) {
                return (word_idx << 6U) + (63U - static_cast<unsigned>(std::countl_zero(word)));
            }
            sum_word &= ~(1ULL << sbit);
        }
    }
    return std::nullopt;
}

void KvArena::TwoLevelBitset::clear_all() noexcept {
    words.clear();
    summary.clear();
}

// ---- KvArena ----

KvArena::~KvArena() noexcept {
    reset();
}

KvArena::KvArena(KvArena&& other) noexcept
    : reservoir_(std::exchange(other.reservoir_, nullptr)), arena_(std::move(other.arena_)),
      sub_block_bytes_(std::exchange(other.sub_block_bytes_, 0U)),
      blocks_per_page_(std::exchange(other.blocks_per_page_, 0U)),
      blocks_per_page_shift_(std::exchange(other.blocks_per_page_shift_, 0U)),
      total_blocks_(std::exchange(other.total_blocks_, 0U)),
      valid_slot_mask_(std::exchange(other.valid_slot_mask_, std::array<uint64_t, 2>{0ULL, 0ULL})),
      max_pages_(std::exchange(other.max_pages_, 0U)),
      live_blocks_(std::exchange(other.live_blocks_, 0U)), pages_(std::move(other.pages_)),
      ref_counts_(std::move(other.ref_counts_)),
      mapped_with_free_(std::move(other.mapped_with_free_)),
      unmapped_pages_(std::move(other.unmapped_pages_)),
      empty_mapped_pages_(std::move(other.empty_mapped_pages_)) {}

KvArena& KvArena::operator=(KvArena&& other) noexcept {
    if (this != &other) {
        reset();
        reservoir_ = std::exchange(other.reservoir_, nullptr);
        arena_ = std::move(other.arena_);
        sub_block_bytes_ = std::exchange(other.sub_block_bytes_, 0U);
        blocks_per_page_ = std::exchange(other.blocks_per_page_, 0U);
        blocks_per_page_shift_ = std::exchange(other.blocks_per_page_shift_, 0U);
        total_blocks_ = std::exchange(other.total_blocks_, 0U);
        valid_slot_mask_ =
            std::exchange(other.valid_slot_mask_, std::array<uint64_t, 2>{0ULL, 0ULL});
        max_pages_ = std::exchange(other.max_pages_, 0U);
        live_blocks_ = std::exchange(other.live_blocks_, 0U);
        pages_ = std::move(other.pages_);
        ref_counts_ = std::move(other.ref_counts_);
        mapped_with_free_ = std::move(other.mapped_with_free_);
        unmapped_pages_ = std::move(other.unmapped_pages_);
        empty_mapped_pages_ = std::move(other.empty_mapped_pages_);
    }
    return *this;
}

VmmOutcome<KvArena> KvArena::create(PhysicalPageReservoir& reservoir, StreamQuiescer& quiescer,
                                    const KvArenaConfig& config) {
    const auto geom = resolve_kv_sub_block_geometry(config.sub_block_bytes);
    if (!geom.has_value() || !detail::is_vmm_page_aligned_nonzero(config.va_capacity_bytes)) {
        return VmmOutcome<KvArena>::failure(WARP_ERR_INVALID_ARG,
                                            "invalid KvArenaConfig parameters");
    }

    const uint64_t num_pages_u64 = config.va_capacity_bytes / kVmmPageBytes;
    uint64_t total_blocks_u64 = 0ULL;
    if (!checked_mul_u64(num_pages_u64, static_cast<uint64_t>(geom->blocks_per_page),
                         total_blocks_u64) ||
        total_blocks_u64 >= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return VmmOutcome<KvArena>::failure(WARP_ERR_INVALID_ARG,
                                            "KvArena block count exceeds uint32_t addressability");
    }

    VirtualArenaConfig arena_cfg;
    arena_cfg.virtual_bytes = config.va_capacity_bytes;
    arena_cfg.trailing_guard_pages = 1U;
    auto arena_out = VirtualArena::create(reservoir, quiescer, arena_cfg);
    if (!arena_out.ok()) {
        return VmmOutcome<KvArena>::failure(arena_out.status, std::move(arena_out.error));
    }

    const auto num_pages = static_cast<size_t>(num_pages_u64);
    KvArena kv;
    kv.reservoir_ = &reservoir;
    kv.arena_ = std::move(*arena_out.value);
    kv.sub_block_bytes_ = config.sub_block_bytes;
    kv.blocks_per_page_ = geom->blocks_per_page;
    kv.blocks_per_page_shift_ = geom->shift;
    kv.total_blocks_ = static_cast<uint32_t>(total_blocks_u64);
    kv.valid_slot_mask_ = geom->valid_slot_mask;
    kv.max_pages_ = config.max_pages.value_or(num_pages);
    kv.pages_.assign(num_pages, PageMeta{});
    kv.ref_counts_.assign(static_cast<size_t>(total_blocks_u64), 0U);
    kv.mapped_with_free_.init(num_pages, false);
    kv.unmapped_pages_.init(num_pages, true);
    kv.empty_mapped_pages_.init(num_pages, false);
    return VmmOutcome<KvArena>::success(std::move(kv));
}

uint32_t KvArena::allocate_from_page_unchecked(size_t page_idx) noexcept {
    PageMeta& meta = pages_[page_idx];
    uint32_t slot_in_page = 0U;
    if (const uint64_t free_lo = valid_slot_mask_[0] & ~meta.occupied_mask[0]; free_lo != 0ULL) {
        const auto bit = static_cast<uint32_t>(std::countr_zero(free_lo));
        meta.occupied_mask[0] |= (1ULL << bit);
        slot_in_page = bit;
    } else {
        const uint64_t free_hi = valid_slot_mask_[1] & ~meta.occupied_mask[1];
        const auto bit = static_cast<uint32_t>(std::countr_zero(free_hi));
        meta.occupied_mask[1] |= (1ULL << bit);
        slot_in_page = 64U + bit;
    }
    ++meta.live_blocks;
    ++live_blocks_;
    if (meta.live_blocks == 1U) {
        empty_mapped_pages_.clear(page_idx);
    }
    if (meta.live_blocks == blocks_per_page_) {
        mapped_with_free_.clear(page_idx);
    }
    const uint32_t block_id =
        static_cast<uint32_t>(page_idx << blocks_per_page_shift_) + slot_in_page;
    ref_counts_[block_id] = 1U;
    return block_id;
}

VmmOutcome<uint32_t> KvArena::acquire_block() {
    if (!valid()) {
        return VmmOutcome<uint32_t>::failure(WARP_ERR_INVALID_ARG, "KvArena is not initialized");
    }
    if (arena_.is_poisoned()) {
        return VmmOutcome<uint32_t>::failure(arena_.poison_status(), "KvArena is poisoned");
    }

    // Fast path O(1): pack into lowest-index already-mapped page with a free slot (zero VMM calls).
    if (const auto page_idx = mapped_with_free_.find_first_set(); page_idx.has_value()) {
        return VmmOutcome<uint32_t>::success(allocate_from_page_unchecked(*page_idx));
    }

    // Slow grow path: map lowest-index unmapped page under cap.
    if (arena_.mapped_pages() >= max_pages_) {
        return VmmOutcome<uint32_t>::failure(WARP_REFUSED_CAPACITY,
                                             "KvArena max_pages cap reached");
    }
    const auto next_page = unmapped_pages_.find_first_set();
    if (!next_page.has_value()) {
        return VmmOutcome<uint32_t>::failure(WARP_REFUSED_CAPACITY,
                                             "KvArena virtual capacity exhausted");
    }

    if (const warp_status_t st = arena_.map_page(*next_page); st != WARP_OK) {
        return VmmOutcome<uint32_t>::failure(st, "KvArena failed to map physical page");
    }

    pages_[*next_page].mapped = true;
    unmapped_pages_.clear(*next_page);
    mapped_with_free_.set(*next_page);
    return VmmOutcome<uint32_t>::success(allocate_from_page_unchecked(*next_page));
}

warp_status_t KvArena::retain_block(uint32_t block_id) noexcept {
    if (const warp_status_t ready = detail::check_arena_ready(arena_); ready != WARP_OK) {
        return ready;
    }
    if (block_id >= total_blocks_ || ref_counts_[block_id] == 0U ||
        !pages_[block_id >> blocks_per_page_shift_].mapped) {
        return WARP_ERR_INVALID_ARG;
    }
    if (ref_counts_[block_id] == std::numeric_limits<uint32_t>::max()) {
        return WARP_REFUSED_CAPACITY;
    }
    ++ref_counts_[block_id];
    return WARP_OK;
}

warp_status_t KvArena::release_block(uint32_t block_id) noexcept {
    if (const warp_status_t ready = detail::check_arena_ready(arena_); ready != WARP_OK) {
        return ready;
    }
    if (block_id >= total_blocks_ || ref_counts_[block_id] == 0U) {
        return WARP_ERR_INVALID_ARG;
    }
    --ref_counts_[block_id];
    if (ref_counts_[block_id] > 0U) {
        return WARP_OK;
    }

    const auto page_idx = static_cast<size_t>(block_id >> blocks_per_page_shift_);
    const uint32_t slot_in_page = block_id & (blocks_per_page_ - 1U);
    PageMeta& meta = pages_[page_idx];
    const auto word = static_cast<size_t>(slot_in_page >> 6U);
    const unsigned bit = slot_in_page & 63U;
    meta.occupied_mask[word] &= ~(1ULL << bit);
    --meta.live_blocks;
    --live_blocks_;
    if (meta.mapped) {
        if (static_cast<uint32_t>(meta.live_blocks) + 1U == blocks_per_page_) {
            mapped_with_free_.set(page_idx);
        }
        if (meta.live_blocks == 0U) {
            empty_mapped_pages_.set(page_idx);
        }
    } else if (meta.live_blocks == 0U) {
        unmapped_pages_.set(page_idx);
    }
    return WARP_OK;
}

VmmOutcome<size_t> KvArena::reclaim_empty_pages(size_t max_pages_to_reclaim) {
    if (!valid()) {
        return VmmOutcome<size_t>::failure(WARP_ERR_INVALID_ARG, "KvArena is not initialized");
    }
    if (arena_.is_poisoned()) {
        return VmmOutcome<size_t>::failure(arena_.poison_status(), "KvArena is poisoned");
    }
    if (max_pages_to_reclaim == 0U) {
        return VmmOutcome<size_t>::success(0U);
    }

    auto next = empty_mapped_pages_.find_last_set_below(pages_.size());
    if (!next.has_value()) {
        return VmmOutcome<size_t>::success(0U);
    }

    std::vector<size_t> to_reclaim;
    to_reclaim.push_back(*next);
    while (to_reclaim.size() < max_pages_to_reclaim) {
        next = empty_mapped_pages_.find_last_set_below(*next);
        if (!next.has_value()) {
            break;
        }
        to_reclaim.push_back(*next);
    }

    const warp_status_t st = arena_.unmap_pages(to_reclaim);
    for (const size_t page_idx : to_reclaim) {
        if (!arena_.is_page_mapped(page_idx)) {
            pages_[page_idx].mapped = false;
            mapped_with_free_.clear(page_idx);
            empty_mapped_pages_.clear(page_idx);
            unmapped_pages_.set(page_idx);
        }
    }
    if (st != WARP_OK) {
        return VmmOutcome<size_t>::failure(st, "KvArena failed to reclaim empty pages");
    }
    return VmmOutcome<size_t>::success(to_reclaim.size());
}

warp_status_t KvArena::upload_block_table_async(VmmDevicePtr fixed_dst_va,
                                                size_t dst_capacity_entries,
                                                std::span<const uint32_t> block_ids,
                                                VmmStreamHandle stream) const noexcept {
    if (const warp_status_t ready = detail::check_arena_ready(arena_); ready != WARP_OK) {
        return ready;
    }
    if (fixed_dst_va == 0ULL || block_ids.size() > dst_capacity_entries) {
        return WARP_ERR_INVALID_ARG;
    }
    uint64_t copy_bytes = 0ULL;
    if (uint64_t dst_end = 0ULL;
        !checked_mul_u64(static_cast<uint64_t>(block_ids.size()),
                         static_cast<uint64_t>(sizeof(uint32_t)), copy_bytes) ||
        !checked_add_u64(fixed_dst_va, copy_bytes, dst_end)) {
        return WARP_ERR_INVALID_ARG;
    }
    for (const uint32_t id : block_ids) {
        if (id == guard_block_id()) {
            continue;
        }
        if (id >= total_blocks_ || ref_counts_[id] == 0U ||
            !pages_[id >> blocks_per_page_shift_].mapped) {
            return WARP_ERR_INVALID_ARG;
        }
    }
    if (block_ids.empty()) {
        return WARP_OK;
    }

    const VmmDriverOps& ops = reservoir_->ops();
    return ops.mem_memcpy_h2d_async(ops.ctx, fixed_dst_va, std::as_bytes(block_ids).data(),
                                    static_cast<size_t>(copy_bytes), stream);
}

warp_status_t KvArena::replace_mapped_page(size_t page_idx) {
    if (const warp_status_t ready = detail::check_arena_ready(arena_); ready != WARP_OK) {
        return ready;
    }
    if (page_idx >= pages_.size() || !pages_[page_idx].mapped) {
        return WARP_ERR_INVALID_ARG;
    }
    const warp_status_t st = arena_.replace_page(page_idx);
    if (st != WARP_OK && !arena_.is_page_mapped(page_idx)) {
        pages_[page_idx].mapped = false;
        mapped_with_free_.clear(page_idx);
        empty_mapped_pages_.clear(page_idx);
        if (pages_[page_idx].live_blocks == 0U) {
            unmapped_pages_.set(page_idx);
        }
    }
    return st;
}

void KvArena::set_max_pages(size_t max_pages) noexcept {
    max_pages_ = std::min(max_pages, pages_.size());
}

warp_status_t KvArena::shrink_to_max_pages(size_t new_max_pages) {
    if (const warp_status_t ready = detail::check_arena_ready(arena_); ready != WARP_OK) {
        return ready;
    }
    const size_t target = std::min(new_max_pages, pages_.size());
    if (arena_.mapped_pages() > target) {
        const auto rec = reclaim_empty_pages(arena_.mapped_pages() - target);
        if (!rec.ok()) {
            return rec.status;
        }
        if (arena_.mapped_pages() > target) {
            return WARP_ERR_BUSY;
        }
    }
    max_pages_ = target;
    return WARP_OK;
}

void KvArena::reset() noexcept {
    arena_.reset();
    reservoir_ = nullptr;
    sub_block_bytes_ = 0U;
    blocks_per_page_ = 0U;
    blocks_per_page_shift_ = 0U;
    total_blocks_ = 0U;
    valid_slot_mask_ = {0ULL, 0ULL};
    max_pages_ = 0U;
    live_blocks_ = 0U;
    pages_.clear();
    ref_counts_.clear();
    mapped_with_free_.clear_all();
    unmapped_pages_.clear_all();
    empty_mapped_pages_.clear_all();
}

uint32_t KvArena::ref_count(uint32_t block_id) const noexcept {
    return (valid() && block_id < total_blocks_) ? ref_counts_[block_id] : 0U;
}

uint16_t KvArena::page_live_blocks(size_t page_idx) const noexcept {
    return (valid() && page_idx < pages_.size()) ? pages_[page_idx].live_blocks : 0U;
}

std::array<uint64_t, 2> KvArena::page_occupancy_mask(size_t page_idx) const noexcept {
    return (valid() && page_idx < pages_.size()) ? pages_[page_idx].occupied_mask
                                                 : std::array<uint64_t, 2>{0ULL, 0ULL};
}

VmmOutcome<VmmDevicePtr> KvArena::block_va(uint32_t block_id) const noexcept {
    if (!valid() || block_id > guard_block_id()) {
        return VmmOutcome<VmmDevicePtr>{
            .value = std::nullopt,
            .status = WARP_ERR_INVALID_ARG,
            .error = {},
        };
    }
    const uint64_t byte_offset =
        static_cast<uint64_t>(block_id) * static_cast<uint64_t>(sub_block_bytes_);
    return VmmOutcome<VmmDevicePtr>{
        .value = base_va() + byte_offset,
        .status = WARP_OK,
        .error = {},
    };
}

} // namespace warp
