#include "vmm_internal.hpp"
#include "warp/vmm_arenas.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace warp {

namespace {

[[nodiscard]] bool validate_internal_guards(std::span<const size_t> internal_guards,
                                            size_t usable_pages) {
    if (internal_guards.empty()) {
        return true;
    }
    if (internal_guards.size() == 1U) {
        return internal_guards[0] < usable_pages;
    }
    std::vector sorted(internal_guards.begin(), internal_guards.end());
    std::ranges::sort(sorted);
    return sorted.back() < usable_pages && std::ranges::adjacent_find(sorted) == sorted.end();
}

void unmap_and_free_va(const VmmDriverOps& ops, VmmDevicePtr base_va, size_t total_bytes,
                       size_t mapped_pages) noexcept {
    for (size_t i = 0U; i < mapped_pages; ++i) {
        const VmmDevicePtr slot_va = base_va + (static_cast<uint64_t>(i) * kVmmPageBytes);
        (void)ops.mem_unmap(ops.ctx, slot_va, kVmmPageBytes);
    }
    (void)ops.mem_address_free(ops.ctx, base_va, total_bytes);
}

[[nodiscard]] VmmPhysHandle select_target_handle(VmmPhysHandle target_phys,
                                                 VmmPhysHandle zero_handle) noexcept {
    return (target_phys != 0ULL) ? target_phys : zero_handle;
}

[[nodiscard]] VmmAccessProt select_target_prot(VmmPhysHandle target_phys) noexcept {
    return (target_phys != 0ULL) ? VmmAccessProt::ReadWrite : VmmAccessProt::Read;
}

[[nodiscard]] warp_status_t select_poison_status(warp_status_t preferred,
                                                 warp_status_t fallback) noexcept {
    return (preferred != WARP_OK) ? preferred : fallback;
}

[[nodiscard]] bool can_mutate_page(const VirtualArena& arena, size_t page_idx,
                                   bool expect_mapped) noexcept {
    return page_idx < arena.usable_pages() && !arena.is_guard_page(page_idx) &&
           arena.is_page_mapped(page_idx) == expect_mapped;
}

[[nodiscard]] warp_status_t validate_arena_page_batch(const VirtualArena& arena,
                                                      std::span<const size_t> page_indices,
                                                      bool expect_mapped) {
    bool strictly_asc = true;
    bool strictly_desc = true;
    for (size_t i = 0U; i < page_indices.size(); ++i) {
        const size_t idx = page_indices[i];
        if (!can_mutate_page(arena, idx, expect_mapped)) {
            return WARP_ERR_INVALID_ARG;
        }
        if (i > 0U) {
            const size_t prev = page_indices[i - 1U];
            if (idx == prev) {
                return WARP_ERR_INVALID_ARG;
            }
            strictly_asc = strictly_asc && (idx > prev);
            strictly_desc = strictly_desc && (idx < prev);
        }
    }
    if (strictly_asc || strictly_desc) {
        return WARP_OK;
    }

    std::vector sorted(page_indices.begin(), page_indices.end());
    std::ranges::sort(sorted);
    return (std::ranges::adjacent_find(sorted) == sorted.end()) ? WARP_OK : WARP_ERR_INVALID_ARG;
}

[[nodiscard]] warp_status_t validate_arena_page_range(const VirtualArena& arena, size_t start_page,
                                                      size_t page_count,
                                                      bool expect_mapped) noexcept {
    if (!detail::checked_range_in_bounds(start_page, page_count, arena.usable_pages())) {
        return WARP_ERR_INVALID_ARG;
    }
    for (size_t i = 0U; i < page_count; ++i) {
        if (!can_mutate_page(arena, start_page + i, expect_mapped)) {
            return WARP_ERR_INVALID_ARG;
        }
    }
    return WARP_OK;
}

void release_page_batch(PhysicalPageReservoir& reservoir,
                        std::span<const VmmPhysHandle> handles) noexcept {
    for (const VmmPhysHandle handle : handles) {
        (void)reservoir.release_page(handle);
    }
}

[[nodiscard]] warp_status_t acquire_page_batch(PhysicalPageReservoir& reservoir, size_t count,
                                               std::vector<VmmPhysHandle>& out_handles) {
    out_handles.clear();
    out_handles.reserve(count);
    for (size_t i = 0U; i < count; ++i) {
        const auto page = reservoir.acquire_page();
        if (!page.ok()) {
            release_page_batch(reservoir, out_handles);
            out_handles.clear();
            return page.status;
        }
        out_handles.push_back(*page.value);
    }
    return WARP_OK;
}

} // namespace

// ---- detail::VmmSlotTable ----

namespace detail {

void VmmSlotTable::prepare(size_t usable_pages, size_t total_pages,
                           std::span<const size_t> internal_guards) {
    std::vector slots(total_pages, Slot{
                                       .handle = 0ULL,
                                       .state = SlotState::ZeroPageRead,
                                       .is_guard = false,
                                   });
    for (const size_t guard_idx : internal_guards) {
        slots[guard_idx].is_guard = true;
    }
    for (size_t i = usable_pages; i < total_pages; ++i) {
        slots[i].is_guard = true;
    }
    base_va_ = 0ULL;
    usable_pages_ = usable_pages;
    mapped_pages_ = 0U;
    if (poison_ == nullptr) {
        poison_ = std::make_unique<PoisonState>();
    }
    poison_->poisoned.store(false);
    poison_->poison_status.store(WARP_OK);
    slots_ = std::move(slots);
}

void VmmSlotTable::mark_poisoned(warp_status_t err) noexcept {
    if (poison_ != nullptr && !poison_->poisoned.load()) {
        poison_->poison_status.store((err != WARP_OK) ? err : WARP_ERR_INTERNAL);
        poison_->poisoned.store(true);
    }
}

warp_status_t VmmSlotTable::rollback_slot_to_zero_locked(const PhysicalPageReservoir& reservoir,
                                                         size_t page_idx,
                                                         warp_status_t original_err) noexcept {
    const VmmDriverOps& ops = reservoir.ops();
    const VmmDevicePtr va = page_va(page_idx);
    Slot& slot = slots_[page_idx];

    if (ops.mem_map(ops.ctx, va, kVmmPageBytes, 0U, reservoir.zero_page_handle()) != WARP_OK) {
        mark_poisoned(original_err);
        return original_err;
    }
    slot.state = SlotState::MappedNoAccess;

    if (ops.mem_set_access(ops.ctx, ops.device_index, va, kVmmPageBytes, VmmAccessProt::Read) !=
        WARP_OK) {
        mark_poisoned(original_err);
        return original_err;
    }

    slot.handle = 0ULL;
    slot.state = SlotState::ZeroPageRead;
    return original_err;
}

warp_status_t VmmSlotTable::transition_slot_locked(const PhysicalPageReservoir& reservoir,
                                                   size_t page_idx, VmmPhysHandle target_phys,
                                                   VmmPhysHandle& out_prev_phys,
                                                   warp_status_t poison_err) noexcept {
    using enum SlotState;
    out_prev_phys = 0ULL;
    const VmmDriverOps& ops = reservoir.ops();
    const VmmDevicePtr va = page_va(page_idx);
    Slot& slot = slots_[page_idx];

    // Step 1: Unmap current mapping. Failure leaves slot untouched and does not poison.
    if (const warp_status_t st = ops.mem_unmap(ops.ctx, va, kVmmPageBytes); st != WARP_OK) {
        return st;
    }

    out_prev_phys = slot.handle;
    if (slot.handle != 0ULL) {
        --mapped_pages_;
        slot.handle = 0ULL;
    }
    slot.state = Unmapped;

    // Step 2: Map target handle (physical page or shared Zero-Page).
    if (const warp_status_t st =
            ops.mem_map(ops.ctx, va, kVmmPageBytes, 0U,
                        select_target_handle(target_phys, reservoir.zero_page_handle()));
        st != WARP_OK) {
        if (target_phys != 0ULL) {
            return rollback_slot_to_zero_locked(reservoir, page_idx, st);
        }
        mark_poisoned(select_poison_status(poison_err, st));
        return st;
    }
    slot.state = MappedNoAccess;

    // Step 3: Set access flags (RW for physical page, RO for Zero-Page).
    if (const warp_status_t st = ops.mem_set_access(ops.ctx, ops.device_index, va, kVmmPageBytes,
                                                    select_target_prot(target_phys));
        st != WARP_OK) {
        if (target_phys == 0ULL) {
            mark_poisoned(select_poison_status(poison_err, st));
            return st;
        }
        if (ops.mem_unmap(ops.ctx, va, kVmmPageBytes) != WARP_OK) {
            // target_phys remains mapped at va; retain it in slot.handle for teardown.
            slot.handle = target_phys;
            mark_poisoned(st);
            return st;
        }
        slot.state = Unmapped;
        return rollback_slot_to_zero_locked(reservoir, page_idx, st);
    }

    if (target_phys != 0ULL) {
        slot.handle = target_phys;
        slot.state = PhysicalRw;
        ++mapped_pages_;
    } else {
        slot.handle = 0ULL;
        slot.state = ZeroPageRead;
    }
    return WARP_OK;
}

void VmmSlotTable::rollback_mapped_prefix_locked(PhysicalPageReservoir& reservoir,
                                                 const VmmPageSet& pages, size_t mapped_count,
                                                 warp_status_t original_err) noexcept {
    for (size_t rb = mapped_count; rb-- > 0U;) {
        VmmPhysHandle rb_prev = 0ULL;
        const warp_status_t rb_st =
            transition_slot_locked(reservoir, pages[rb], 0ULL, rb_prev, original_err);
        if (rb_prev != 0ULL) {
            (void)reservoir.release_page(rb_prev);
        }
        if (rb_st != WARP_OK) {
            mark_poisoned(original_err);
        }
    }
}

warp_status_t VmmSlotTable::apply_map_locked(PhysicalPageReservoir& reservoir,
                                             const VmmPageSet& pages,
                                             std::span<const VmmPhysHandle> acquired) noexcept {
    size_t mapped_so_far = 0U;
    warp_status_t fail_status = WARP_OK;
    for (; mapped_so_far < pages.size(); ++mapped_so_far) {
        VmmPhysHandle prev_phys = 0ULL;
        fail_status = transition_slot_locked(reservoir, pages[mapped_so_far],
                                             acquired[mapped_so_far], prev_phys);
        if (fail_status != WARP_OK) {
            break;
        }
    }
    if (fail_status == WARP_OK) {
        return WARP_OK;
    }

    if (slots_[pages[mapped_so_far]].handle != acquired[mapped_so_far]) {
        (void)reservoir.release_page(acquired[mapped_so_far]);
    }
    release_page_batch(reservoir, acquired.subspan(mapped_so_far + 1U));
    rollback_mapped_prefix_locked(reservoir, pages, mapped_so_far, fail_status);
    return fail_status;
}

warp_status_t VmmSlotTable::unmap_locked(PhysicalPageReservoir& reservoir,
                                         const VmmPageSet& pages) noexcept {
    for (size_t i = 0U; i < pages.size(); ++i) {
        VmmPhysHandle prev_phys = 0ULL;
        const warp_status_t tr = transition_slot_locked(reservoir, pages[i], 0ULL, prev_phys);
        if (prev_phys != 0ULL) {
            (void)reservoir.release_page(prev_phys);
        }
        if (tr != WARP_OK) {
            return tr;
        }
    }
    return WARP_OK;
}

warp_status_t VmmSlotTable::replace_locked(PhysicalPageReservoir& reservoir, size_t page_idx,
                                           VmmPhysHandle handle_b) noexcept {
    VmmPhysHandle prev_a = 0ULL;
    const warp_status_t tr = transition_slot_locked(reservoir, page_idx, handle_b, prev_a);
    if (prev_a != 0ULL) {
        (void)reservoir.release_page(prev_a);
    }
    if (tr != WARP_OK && slots_[page_idx].handle != handle_b) {
        (void)reservoir.release_page(handle_b);
    }
    return tr;
}

void VmmSlotTable::unmap_all_locked(const VmmDriverOps& ops) noexcept {
    for (size_t i = 0U; i < slots_.size(); ++i) {
        if (slots_[i].state != SlotState::Unmapped) {
            (void)ops.mem_unmap(ops.ctx, page_va(i), kVmmPageBytes);
            slots_[i].state = SlotState::Unmapped;
        }
    }
}

void VmmSlotTable::release_all_handles(PhysicalPageReservoir& reservoir) noexcept {
    for (Slot& slot : slots_) {
        if (slot.handle != 0ULL) {
            (void)reservoir.release_page(slot.handle);
            slot.handle = 0ULL;
        }
    }
    mapped_pages_ = 0U;
}

bool VmmSlotTable::is_guard_page(size_t page_idx) const noexcept {
    return page_idx < slots_.size() && slots_[page_idx].is_guard;
}

bool VmmSlotTable::is_page_mapped(size_t page_idx) const noexcept {
    return page_idx < slots_.size() && slots_[page_idx].state == SlotState::PhysicalRw;
}

VmmPhysHandle VmmSlotTable::page_handle(size_t page_idx) const noexcept {
    return (page_idx < slots_.size() && slots_[page_idx].state == SlotState::PhysicalRw)
               ? slots_[page_idx].handle
               : 0ULL;
}

VmmDevicePtr VmmSlotTable::page_va(size_t page_idx) const noexcept {
    return (valid() && page_idx < slots_.size())
               ? (base_va_ + (static_cast<uint64_t>(page_idx) * kVmmPageBytes))
               : 0ULL;
}

} // namespace detail

// ---- VirtualArena ----

VirtualArena::~VirtualArena() noexcept {
    reset();
}

VirtualArena::VirtualArena(VirtualArena&& other) noexcept
    : reservoir_(std::exchange(other.reservoir_, nullptr)),
      quiescer_(std::exchange(other.quiescer_, nullptr)),
      reserved_bytes_(std::exchange(other.reserved_bytes_, 0U)),
      trailing_guard_pages_(std::exchange(other.trailing_guard_pages_, 0U)),
      slots_(std::exchange(other.slots_, {})) {}

VirtualArena& VirtualArena::operator=(VirtualArena&& other) noexcept {
    if (this != &other) {
        reset();
        reservoir_ = std::exchange(other.reservoir_, nullptr);
        quiescer_ = std::exchange(other.quiescer_, nullptr);
        reserved_bytes_ = std::exchange(other.reserved_bytes_, 0U);
        trailing_guard_pages_ = std::exchange(other.trailing_guard_pages_, 0U);
        slots_ = std::exchange(other.slots_, {});
    }
    return *this;
}

VmmOutcome<VirtualArena> VirtualArena::create(PhysicalPageReservoir& reservoir,
                                              StreamQuiescer& quiescer,
                                              const VirtualArenaConfig& config) {
    if (!detail::is_vmm_page_aligned_nonzero(config.virtual_bytes) ||
        config.trailing_guard_pages == 0U) {
        return VmmOutcome<VirtualArena>::failure(WARP_ERR_INVALID_ARG,
                                                 "invalid VirtualArenaConfig parameters");
    }

    const uint64_t usable_pages_u64 = config.virtual_bytes / kVmmPageBytes;
    uint64_t total_pages_u64 = 0ULL;
    uint64_t total_bytes_u64 = 0ULL;
    if (!checked_add_u64(usable_pages_u64, static_cast<uint64_t>(config.trailing_guard_pages),
                         total_pages_u64) ||
        !checked_mul_u64(total_pages_u64, kVmmPageBytes, total_bytes_u64)) {
        return VmmOutcome<VirtualArena>::failure(WARP_ERR_INVALID_ARG,
                                                 "VirtualArena size arithmetic overflow");
    }

    const auto usable_pages = static_cast<size_t>(usable_pages_u64);
    const auto total_pages = static_cast<size_t>(total_pages_u64);
    const auto total_bytes = static_cast<size_t>(total_bytes_u64);
    if (!validate_internal_guards(config.internal_guard_pages, usable_pages)) {
        return VmmOutcome<VirtualArena>::failure(WARP_ERR_INVALID_ARG,
                                                 "invalid or duplicate internal guard page index");
    }

    // Allocate slot metadata before reserving VA so bad_alloc cannot leak driver mappings.
    detail::VmmSlotTable slot_table;
    slot_table.prepare(usable_pages, total_pages, config.internal_guard_pages);

    const VmmDriverOps& ops = reservoir.ops();
    VmmDevicePtr base_va = 0ULL;
    if (const warp_status_t st =
            ops.mem_address_reserve(ops.ctx, total_bytes, kVmmPageBytes, &base_va);
        st != WARP_OK) {
        return VmmOutcome<VirtualArena>::failure(st, "failed to reserve 2 MiB-aligned VA range");
    }
    if (uint64_t end_va = 0ULL; base_va == 0ULL || (base_va % kVmmPageBytes) != 0ULL ||
                                !checked_add_u64(base_va, total_bytes_u64, end_va)) {
        if (base_va != 0ULL) {
            (void)ops.mem_address_free(ops.ctx, base_va, total_bytes);
        }
        return VmmOutcome<VirtualArena>::failure(WARP_ERR_INTERNAL,
                                                 "VMM driver returned invalid VA reservation");
    }

    const VmmPhysHandle zero_handle = reservoir.zero_page_handle();
    for (size_t i = 0U; i < total_pages; ++i) {
        const VmmDevicePtr slot_va = base_va + (static_cast<uint64_t>(i) * kVmmPageBytes);
        if (const warp_status_t st = ops.mem_map(ops.ctx, slot_va, kVmmPageBytes, 0U, zero_handle);
            st != WARP_OK) {
            unmap_and_free_va(ops, base_va, total_bytes, i);
            return VmmOutcome<VirtualArena>::failure(st, "failed to map Zero-Page into arena slot");
        }
    }

    // Apply PROT_READ in a single contiguous call over all initial Zero-Page slots.
    if (const warp_status_t st = ops.mem_set_access(ops.ctx, ops.device_index, base_va, total_bytes,
                                                    VmmAccessProt::Read);
        st != WARP_OK) {
        unmap_and_free_va(ops, base_va, total_bytes, total_pages);
        return VmmOutcome<VirtualArena>::failure(
            st, "failed to set PROT_READ on initial Zero-Page mappings");
    }

    slot_table.activate(base_va);
    VirtualArena arena;
    arena.reservoir_ = &reservoir;
    arena.quiescer_ = &quiescer;
    arena.reserved_bytes_ = total_bytes;
    arena.trailing_guard_pages_ = config.trailing_guard_pages;
    arena.slots_ = std::move(slot_table);
    return VmmOutcome<VirtualArena>::success(std::move(arena));
}

warp_status_t VirtualArena::map_page(size_t page_idx) {
    if (const warp_status_t ready = detail::check_arena_ready(*this); ready != WARP_OK) {
        return ready;
    }
    if (!can_mutate_page(*this, page_idx, false)) {
        return WARP_ERR_INVALID_ARG;
    }

    const auto page = reservoir_->acquire_page();
    if (!page.ok()) {
        return page.status;
    }
    const VmmPhysHandle handle = *page.value;

    bool ran = false;
    const warp_status_t st = quiescer_->quiesce_and_run([this, &ran, page_idx, handle]() noexcept {
        ran = true;
        const std::array handles{handle};
        return slots_.apply_map_locked(
            *reservoir_, detail::VmmPageSet{.indices = {}, .start_page = page_idx, .count = 1U},
            handles);
    });

    if (!ran) {
        (void)reservoir_->release_page(handle);
    }
    return st;
}

warp_status_t VirtualArena::map_pages(std::span<const size_t> page_indices) {
    if (const warp_status_t ready = detail::check_arena_ready(*this); ready != WARP_OK) {
        return ready;
    }
    if (page_indices.empty()) {
        return WARP_OK;
    }
    if (page_indices.size() == 1U) {
        return map_page(page_indices[0]);
    }
    if (const warp_status_t st = validate_arena_page_batch(*this, page_indices, false);
        st != WARP_OK) {
        return st;
    }

    std::vector<VmmPhysHandle> acquired;
    if (const warp_status_t st = acquire_page_batch(*reservoir_, page_indices.size(), acquired);
        st != WARP_OK) {
        return st;
    }

    bool ran = false;
    const warp_status_t st =
        quiescer_->quiesce_and_run([this, &ran, page_indices, &acquired]() noexcept {
            ran = true;
            return slots_.apply_map_locked(*reservoir_, detail::VmmPageSet{.indices = page_indices},
                                           acquired);
        });

    if (!ran) {
        release_page_batch(*reservoir_, acquired);
    }
    return st;
}

warp_status_t VirtualArena::map_range(size_t start_page, size_t page_count) {
    if (page_count == 1U) {
        return map_page(start_page);
    }
    if (const warp_status_t ready = detail::check_arena_ready(*this); ready != WARP_OK) {
        return ready;
    }
    if (const warp_status_t st = validate_arena_page_range(*this, start_page, page_count, false);
        st != WARP_OK) {
        return st;
    }
    if (page_count == 0U) {
        return WARP_OK;
    }

    std::vector<VmmPhysHandle> acquired;
    if (const warp_status_t st = acquire_page_batch(*reservoir_, page_count, acquired);
        st != WARP_OK) {
        return st;
    }

    bool ran = false;
    const warp_status_t st =
        quiescer_->quiesce_and_run([this, &ran, start_page, page_count, &acquired]() noexcept {
            ran = true;
            return slots_.apply_map_locked(
                *reservoir_,
                detail::VmmPageSet{.indices = {}, .start_page = start_page, .count = page_count},
                acquired);
        });

    if (!ran) {
        release_page_batch(*reservoir_, acquired);
    }
    return st;
}

warp_status_t VirtualArena::unmap_page(size_t page_idx) {
    const std::array indices{page_idx};
    return unmap_pages(indices);
}

warp_status_t VirtualArena::unmap_pages(std::span<const size_t> page_indices) {
    if (const warp_status_t ready = detail::check_arena_ready(*this); ready != WARP_OK) {
        return ready;
    }
    if (page_indices.empty()) {
        return WARP_OK;
    }
    if (const warp_status_t st = validate_arena_page_batch(*this, page_indices, true);
        st != WARP_OK) {
        return st;
    }

    return quiescer_->quiesce_and_run([this, page_indices]() noexcept {
        return slots_.unmap_locked(*reservoir_, detail::VmmPageSet{.indices = page_indices});
    });
}

warp_status_t VirtualArena::unmap_range(size_t start_page, size_t page_count) {
    if (const warp_status_t ready = detail::check_arena_ready(*this); ready != WARP_OK) {
        return ready;
    }
    if (const warp_status_t st = validate_arena_page_range(*this, start_page, page_count, true);
        st != WARP_OK) {
        return st;
    }
    if (page_count == 0U) {
        return WARP_OK;
    }

    return quiescer_->quiesce_and_run([this, start_page, page_count]() noexcept {
        return slots_.unmap_locked(
            *reservoir_,
            detail::VmmPageSet{.indices = {}, .start_page = start_page, .count = page_count});
    });
}

warp_status_t VirtualArena::replace_page(size_t page_idx) {
    if (const warp_status_t ready = detail::check_arena_ready(*this); ready != WARP_OK) {
        return ready;
    }
    if (!can_mutate_page(*this, page_idx, true)) {
        return WARP_ERR_INVALID_ARG;
    }

    // Acquire handle B BEFORE unmapping/returning A so LIFO recycling cannot return A.
    const auto replacement = reservoir_->acquire_page();
    if (!replacement.ok()) {
        return replacement.status;
    }
    const VmmPhysHandle handle_b = *replacement.value;

    bool ran = false;
    const warp_status_t st =
        quiescer_->quiesce_and_run([this, &ran, page_idx, handle_b]() noexcept {
            ran = true;
            return slots_.replace_locked(*reservoir_, page_idx, handle_b);
        });

    if (!ran) {
        (void)reservoir_->release_page(handle_b);
    }
    return st;
}

void VirtualArena::reset() noexcept {
    if (valid()) {
        const VmmDriverOps& ops = reservoir_->ops();
        bool unmapped = false;
        (void)quiescer_->quiesce_and_run([this, &ops, &unmapped]() noexcept {
            slots_.unmap_all_locked(ops);
            unmapped = true;
            return WARP_OK;
        });
        if (!unmapped) {
            slots_.unmap_all_locked(ops);
        }

        (void)ops.mem_address_free(ops.ctx, slots_.base_va(), reserved_bytes_);
        slots_.release_all_handles(*reservoir_);
    }

    reservoir_ = nullptr;
    quiescer_ = nullptr;
    reserved_bytes_ = 0U;
    trailing_guard_pages_ = 0U;
    slots_ = {};
}

bool VirtualArena::is_guard_page(size_t page_idx) const noexcept {
    return slots_.is_guard_page(page_idx);
}

bool VirtualArena::is_page_mapped(size_t page_idx) const noexcept {
    return slots_.is_page_mapped(page_idx);
}

VmmPhysHandle VirtualArena::page_handle(size_t page_idx) const noexcept {
    return slots_.page_handle(page_idx);
}

VmmDevicePtr VirtualArena::page_va(size_t page_idx) const noexcept {
    return slots_.page_va(page_idx);
}

VmmOutcome<VmmDevicePtr> VirtualArena::checked_page_va(size_t page_idx) const noexcept {
    if (!valid() || page_idx >= total_pages()) {
        return VmmOutcome<VmmDevicePtr>{
            .value = std::nullopt,
            .status = WARP_ERR_INVALID_ARG,
            .error = {},
        };
    }
    return VmmOutcome<VmmDevicePtr>{
        .value = slots_.page_va(page_idx),
        .status = WARP_OK,
        .error = {},
    };
}

} // namespace warp
