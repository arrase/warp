#include "warpinfer/vmm_core.hpp"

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

namespace warpinfer {

namespace {

static_assert(sizeof(size_t) == sizeof(uint64_t), "WarpInfer targets Linux x86-64 exclusively");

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

[[nodiscard]] wi_status_t select_poison_status(wi_status_t preferred,
                                               wi_status_t fallback) noexcept {
    return (preferred != WI_OK) ? preferred : fallback;
}

[[nodiscard]] wi_status_t check_arena_ready(const VirtualArena& arena) noexcept {
    if (!arena.valid()) {
        return WI_ERR_INVALID_ARG;
    }
    if (arena.is_poisoned()) {
        return arena.poison_status();
    }
    return WI_OK;
}

[[nodiscard]] bool can_mutate_page(const VirtualArena& arena, size_t page_idx,
                                   bool expect_mapped) noexcept {
    return page_idx < arena.usable_pages() && !arena.is_guard_page(page_idx) &&
           arena.is_page_mapped(page_idx) == expect_mapped;
}

[[nodiscard]] wi_status_t validate_arena_page_batch(const VirtualArena& arena,
                                                    std::span<const size_t> page_indices,
                                                    bool expect_mapped) {
    bool strictly_asc = true;
    bool strictly_desc = true;
    for (size_t i = 0U; i < page_indices.size(); ++i) {
        const size_t idx = page_indices[i];
        if (!can_mutate_page(arena, idx, expect_mapped)) {
            return WI_ERR_INVALID_ARG;
        }
        if (i > 0U) {
            const size_t prev = page_indices[i - 1U];
            if (idx == prev) {
                return WI_ERR_INVALID_ARG;
            }
            strictly_asc = strictly_asc && (idx > prev);
            strictly_desc = strictly_desc && (idx < prev);
        }
    }
    if (strictly_asc || strictly_desc) {
        return WI_OK;
    }

    std::vector sorted(page_indices.begin(), page_indices.end());
    std::ranges::sort(sorted);
    return (std::ranges::adjacent_find(sorted) == sorted.end()) ? WI_OK : WI_ERR_INVALID_ARG;
}

[[nodiscard]] wi_status_t validate_arena_page_range(const VirtualArena& arena, size_t start_page,
                                                    size_t page_count,
                                                    bool expect_mapped) noexcept {
    if (uint64_t end_page = 0ULL; !checked_add_u64(static_cast<uint64_t>(start_page),
                                                   static_cast<uint64_t>(page_count), end_page) ||
                                  end_page > static_cast<uint64_t>(arena.usable_pages())) {
        return WI_ERR_INVALID_ARG;
    }
    for (size_t i = 0U; i < page_count; ++i) {
        if (!can_mutate_page(arena, start_page + i, expect_mapped)) {
            return WI_ERR_INVALID_ARG;
        }
    }
    return WI_OK;
}

void release_page_batch(PhysicalPageReservoir& reservoir,
                        std::span<const VmmPhysHandle> handles) noexcept {
    for (const VmmPhysHandle handle : handles) {
        (void)reservoir.release_page(handle);
    }
}

[[nodiscard]] wi_status_t acquire_page_batch(PhysicalPageReservoir& reservoir, size_t count,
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
    return WI_OK;
}

[[nodiscard]] wi_status_t validate_encoder_range(size_t encoder_pages, size_t rel_start_page,
                                                 size_t page_count) noexcept {
    if (page_count == 0U) {
        return WI_ERR_INVALID_ARG;
    }
    if (uint64_t rel_end = 0ULL; !checked_add_u64(static_cast<uint64_t>(rel_start_page),
                                                  static_cast<uint64_t>(page_count), rel_end) ||
                                 rel_end > static_cast<uint64_t>(encoder_pages)) {
        return WI_ERR_INVALID_ARG;
    }
    return WI_OK;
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
    poisoned_ = false;
    poison_status_ = WI_OK;
    slots_ = std::move(slots);
}

void VmmSlotTable::mark_poisoned(wi_status_t err) noexcept {
    if (!poisoned_) {
        poisoned_ = true;
        poison_status_ = (err != WI_OK) ? err : WI_ERR_INTERNAL;
    }
}

wi_status_t VmmSlotTable::rollback_slot_to_zero_locked(const PhysicalPageReservoir& reservoir,
                                                       size_t page_idx,
                                                       wi_status_t original_err) noexcept {
    const VmmDriverOps& ops = reservoir.ops();
    const VmmDevicePtr va = page_va(page_idx);
    Slot& slot = slots_[page_idx];

    if (ops.mem_map(ops.ctx, va, kVmmPageBytes, 0U, reservoir.zero_page_handle()) != WI_OK) {
        mark_poisoned(original_err);
        return original_err;
    }
    slot.state = SlotState::MappedNoAccess;

    if (ops.mem_set_access(ops.ctx, ops.device_index, va, kVmmPageBytes, VmmAccessProt::Read) !=
        WI_OK) {
        mark_poisoned(original_err);
        return original_err;
    }

    slot.handle = 0ULL;
    slot.state = SlotState::ZeroPageRead;
    return original_err;
}

wi_status_t VmmSlotTable::transition_slot_locked(const PhysicalPageReservoir& reservoir,
                                                 size_t page_idx, VmmPhysHandle target_phys,
                                                 VmmPhysHandle& out_prev_phys,
                                                 wi_status_t poison_err) noexcept {
    using enum SlotState;
    out_prev_phys = 0ULL;
    const VmmDriverOps& ops = reservoir.ops();
    const VmmDevicePtr va = page_va(page_idx);
    Slot& slot = slots_[page_idx];

    // Step 1: Unmap current mapping. Failure leaves slot untouched and does not poison.
    if (const wi_status_t st = ops.mem_unmap(ops.ctx, va, kVmmPageBytes); st != WI_OK) {
        return st;
    }

    out_prev_phys = slot.handle;
    if (slot.handle != 0ULL) {
        --mapped_pages_;
        slot.handle = 0ULL;
    }
    slot.state = Unmapped;

    // Step 2: Map target handle (physical page or shared Zero-Page).
    if (const wi_status_t st =
            ops.mem_map(ops.ctx, va, kVmmPageBytes, 0U,
                        select_target_handle(target_phys, reservoir.zero_page_handle()));
        st != WI_OK) {
        if (target_phys != 0ULL) {
            return rollback_slot_to_zero_locked(reservoir, page_idx, st);
        }
        mark_poisoned(select_poison_status(poison_err, st));
        return st;
    }
    slot.state = MappedNoAccess;

    // Step 3: Set access flags (RW for physical page, RO for Zero-Page).
    if (const wi_status_t st = ops.mem_set_access(ops.ctx, ops.device_index, va, kVmmPageBytes,
                                                  select_target_prot(target_phys));
        st != WI_OK) {
        if (target_phys == 0ULL) {
            mark_poisoned(select_poison_status(poison_err, st));
            return st;
        }
        if (ops.mem_unmap(ops.ctx, va, kVmmPageBytes) != WI_OK) {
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
    return WI_OK;
}

void VmmSlotTable::rollback_mapped_prefix_locked(PhysicalPageReservoir& reservoir,
                                                 const VmmPageSet& pages, size_t mapped_count,
                                                 wi_status_t original_err) noexcept {
    for (size_t rb = mapped_count; rb-- > 0U;) {
        VmmPhysHandle rb_prev = 0ULL;
        const wi_status_t rb_st =
            transition_slot_locked(reservoir, pages[rb], 0ULL, rb_prev, original_err);
        if (rb_prev != 0ULL) {
            (void)reservoir.release_page(rb_prev);
        }
        if (rb_st != WI_OK) {
            mark_poisoned(original_err);
        }
    }
}

wi_status_t VmmSlotTable::apply_map_locked(PhysicalPageReservoir& reservoir,
                                           const VmmPageSet& pages,
                                           std::span<const VmmPhysHandle> acquired) noexcept {
    size_t mapped_so_far = 0U;
    wi_status_t fail_status = WI_OK;
    for (; mapped_so_far < pages.size(); ++mapped_so_far) {
        VmmPhysHandle prev_phys = 0ULL;
        fail_status = transition_slot_locked(reservoir, pages[mapped_so_far],
                                             acquired[mapped_so_far], prev_phys);
        if (fail_status != WI_OK) {
            break;
        }
    }
    if (fail_status == WI_OK) {
        return WI_OK;
    }

    if (slots_[pages[mapped_so_far]].handle != acquired[mapped_so_far]) {
        (void)reservoir.release_page(acquired[mapped_so_far]);
    }
    release_page_batch(reservoir, acquired.subspan(mapped_so_far + 1U));
    rollback_mapped_prefix_locked(reservoir, pages, mapped_so_far, fail_status);
    return fail_status;
}

wi_status_t VmmSlotTable::unmap_locked(PhysicalPageReservoir& reservoir,
                                       const VmmPageSet& pages) noexcept {
    for (size_t i = 0U; i < pages.size(); ++i) {
        VmmPhysHandle prev_phys = 0ULL;
        const wi_status_t tr = transition_slot_locked(reservoir, pages[i], 0ULL, prev_phys);
        if (prev_phys != 0ULL) {
            (void)reservoir.release_page(prev_phys);
        }
        if (tr != WI_OK) {
            return tr;
        }
    }
    return WI_OK;
}

wi_status_t VmmSlotTable::replace_locked(PhysicalPageReservoir& reservoir, size_t page_idx,
                                         VmmPhysHandle handle_b) noexcept {
    VmmPhysHandle prev_a = 0ULL;
    const wi_status_t tr = transition_slot_locked(reservoir, page_idx, handle_b, prev_a);
    if (prev_a != 0ULL) {
        (void)reservoir.release_page(prev_a);
    }
    if (tr != WI_OK && slots_[page_idx].handle != handle_b) {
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
    if (config.virtual_bytes == 0ULL || (config.virtual_bytes % kVmmPageBytes) != 0ULL ||
        config.trailing_guard_pages == 0U) {
        return VmmOutcome<VirtualArena>::failure(WI_ERR_INVALID_ARG,
                                                 "invalid VirtualArenaConfig parameters");
    }

    const uint64_t usable_pages_u64 = config.virtual_bytes / kVmmPageBytes;
    uint64_t total_pages_u64 = 0ULL;
    uint64_t total_bytes_u64 = 0ULL;
    if (!checked_add_u64(usable_pages_u64, static_cast<uint64_t>(config.trailing_guard_pages),
                         total_pages_u64) ||
        !checked_mul_u64(total_pages_u64, kVmmPageBytes, total_bytes_u64)) {
        return VmmOutcome<VirtualArena>::failure(WI_ERR_INVALID_ARG,
                                                 "VirtualArena size arithmetic overflow");
    }

    const auto usable_pages = static_cast<size_t>(usable_pages_u64);
    const auto total_pages = static_cast<size_t>(total_pages_u64);
    const auto total_bytes = static_cast<size_t>(total_bytes_u64);
    if (!validate_internal_guards(config.internal_guard_pages, usable_pages)) {
        return VmmOutcome<VirtualArena>::failure(WI_ERR_INVALID_ARG,
                                                 "invalid or duplicate internal guard page index");
    }

    // Allocate slot metadata before reserving VA so bad_alloc cannot leak driver mappings.
    detail::VmmSlotTable slot_table;
    slot_table.prepare(usable_pages, total_pages, config.internal_guard_pages);

    const VmmDriverOps& ops = reservoir.ops();
    VmmDevicePtr base_va = 0ULL;
    if (const wi_status_t st =
            ops.mem_address_reserve(ops.ctx, total_bytes, kVmmPageBytes, &base_va);
        st != WI_OK) {
        return VmmOutcome<VirtualArena>::failure(st, "failed to reserve 2 MiB-aligned VA range");
    }
    if (uint64_t end_va = 0ULL; base_va == 0ULL || (base_va % kVmmPageBytes) != 0ULL ||
                                !checked_add_u64(base_va, total_bytes_u64, end_va)) {
        if (base_va != 0ULL) {
            (void)ops.mem_address_free(ops.ctx, base_va, total_bytes);
        }
        return VmmOutcome<VirtualArena>::failure(WI_ERR_INTERNAL,
                                                 "VMM driver returned invalid VA reservation");
    }

    const VmmPhysHandle zero_handle = reservoir.zero_page_handle();
    for (size_t i = 0U; i < total_pages; ++i) {
        const VmmDevicePtr slot_va = base_va + (static_cast<uint64_t>(i) * kVmmPageBytes);
        if (const wi_status_t st = ops.mem_map(ops.ctx, slot_va, kVmmPageBytes, 0U, zero_handle);
            st != WI_OK) {
            unmap_and_free_va(ops, base_va, total_bytes, i);
            return VmmOutcome<VirtualArena>::failure(st, "failed to map Zero-Page into arena slot");
        }
    }

    // Apply PROT_READ in a single contiguous call over all initial Zero-Page slots.
    if (const wi_status_t st = ops.mem_set_access(ops.ctx, ops.device_index, base_va, total_bytes,
                                                  VmmAccessProt::Read);
        st != WI_OK) {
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

wi_status_t VirtualArena::map_page(size_t page_idx) {
    if (const wi_status_t ready = check_arena_ready(*this); ready != WI_OK) {
        return ready;
    }
    if (!can_mutate_page(*this, page_idx, false)) {
        return WI_ERR_INVALID_ARG;
    }

    const auto page = reservoir_->acquire_page();
    if (!page.ok()) {
        return page.status;
    }
    const VmmPhysHandle handle = *page.value;

    bool ran = false;
    const wi_status_t st = quiescer_->quiesce_and_run([this, &ran, page_idx, handle]() noexcept {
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

wi_status_t VirtualArena::map_pages(std::span<const size_t> page_indices) {
    if (const wi_status_t ready = check_arena_ready(*this); ready != WI_OK) {
        return ready;
    }
    if (page_indices.empty()) {
        return WI_OK;
    }
    if (page_indices.size() == 1U) {
        return map_page(page_indices[0]);
    }
    if (const wi_status_t st = validate_arena_page_batch(*this, page_indices, false); st != WI_OK) {
        return st;
    }

    std::vector<VmmPhysHandle> acquired;
    if (const wi_status_t st = acquire_page_batch(*reservoir_, page_indices.size(), acquired);
        st != WI_OK) {
        return st;
    }

    bool ran = false;
    const wi_status_t st =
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

wi_status_t VirtualArena::map_range(size_t start_page, size_t page_count) {
    if (page_count == 1U) {
        return map_page(start_page);
    }
    if (const wi_status_t ready = check_arena_ready(*this); ready != WI_OK) {
        return ready;
    }
    if (const wi_status_t st = validate_arena_page_range(*this, start_page, page_count, false);
        st != WI_OK) {
        return st;
    }
    if (page_count == 0U) {
        return WI_OK;
    }

    std::vector<VmmPhysHandle> acquired;
    if (const wi_status_t st = acquire_page_batch(*reservoir_, page_count, acquired); st != WI_OK) {
        return st;
    }

    bool ran = false;
    const wi_status_t st =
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

wi_status_t VirtualArena::unmap_page(size_t page_idx) {
    const std::array indices{page_idx};
    return unmap_pages(indices);
}

wi_status_t VirtualArena::unmap_pages(std::span<const size_t> page_indices) {
    if (const wi_status_t ready = check_arena_ready(*this); ready != WI_OK) {
        return ready;
    }
    if (page_indices.empty()) {
        return WI_OK;
    }
    if (const wi_status_t st = validate_arena_page_batch(*this, page_indices, true); st != WI_OK) {
        return st;
    }

    return quiescer_->quiesce_and_run([this, page_indices]() noexcept {
        return slots_.unmap_locked(*reservoir_, detail::VmmPageSet{.indices = page_indices});
    });
}

wi_status_t VirtualArena::unmap_range(size_t start_page, size_t page_count) {
    if (const wi_status_t ready = check_arena_ready(*this); ready != WI_OK) {
        return ready;
    }
    if (const wi_status_t st = validate_arena_page_range(*this, start_page, page_count, true);
        st != WI_OK) {
        return st;
    }
    if (page_count == 0U) {
        return WI_OK;
    }

    return quiescer_->quiesce_and_run([this, start_page, page_count]() noexcept {
        return slots_.unmap_locked(
            *reservoir_,
            detail::VmmPageSet{.indices = {}, .start_page = start_page, .count = page_count});
    });
}

wi_status_t VirtualArena::replace_page(size_t page_idx) {
    if (const wi_status_t ready = check_arena_ready(*this); ready != WI_OK) {
        return ready;
    }
    if (!can_mutate_page(*this, page_idx, true)) {
        return WI_ERR_INVALID_ARG;
    }

    // Acquire handle B BEFORE unmapping/returning A so LIFO recycling cannot return A.
    const auto replacement = reservoir_->acquire_page();
    if (!replacement.ok()) {
        return replacement.status;
    }
    const VmmPhysHandle handle_b = *replacement.value;

    bool ran = false;
    const wi_status_t st = quiescer_->quiesce_and_run([this, &ran, page_idx, handle_b]() noexcept {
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
            return WI_OK;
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
            .status = WI_ERR_INVALID_ARG,
            .error = {},
        };
    }
    return VmmOutcome<VmmDevicePtr>{
        .value = slots_.page_va(page_idx),
        .status = WI_OK,
        .error = {},
    };
}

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
    if (!geom.has_value() || config.va_capacity_bytes == 0ULL ||
        (config.va_capacity_bytes % kVmmPageBytes) != 0ULL) {
        return VmmOutcome<KvArena>::failure(WI_ERR_INVALID_ARG, "invalid KvArenaConfig parameters");
    }

    const uint64_t num_pages_u64 = config.va_capacity_bytes / kVmmPageBytes;
    uint64_t total_blocks_u64 = 0ULL;
    if (!checked_mul_u64(num_pages_u64, static_cast<uint64_t>(geom->blocks_per_page),
                         total_blocks_u64) ||
        total_blocks_u64 >= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return VmmOutcome<KvArena>::failure(WI_ERR_INVALID_ARG,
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
        return VmmOutcome<uint32_t>::failure(WI_ERR_INVALID_ARG, "KvArena is not initialized");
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
        return VmmOutcome<uint32_t>::failure(WI_REFUSED_CAPACITY, "KvArena max_pages cap reached");
    }
    const auto next_page = unmapped_pages_.find_first_set();
    if (!next_page.has_value()) {
        return VmmOutcome<uint32_t>::failure(WI_REFUSED_CAPACITY,
                                             "KvArena virtual capacity exhausted");
    }

    if (const wi_status_t st = arena_.map_page(*next_page); st != WI_OK) {
        return VmmOutcome<uint32_t>::failure(st, "KvArena failed to map physical page");
    }

    pages_[*next_page].mapped = true;
    unmapped_pages_.clear(*next_page);
    mapped_with_free_.set(*next_page);
    return VmmOutcome<uint32_t>::success(allocate_from_page_unchecked(*next_page));
}

wi_status_t KvArena::retain_block(uint32_t block_id) noexcept {
    if (!valid()) {
        return WI_ERR_INVALID_ARG;
    }
    if (arena_.is_poisoned()) {
        return arena_.poison_status();
    }
    if (block_id >= total_blocks_ || ref_counts_[block_id] == 0U ||
        !pages_[block_id >> blocks_per_page_shift_].mapped) {
        return WI_ERR_INVALID_ARG;
    }
    if (ref_counts_[block_id] == std::numeric_limits<uint32_t>::max()) {
        return WI_REFUSED_CAPACITY;
    }
    ++ref_counts_[block_id];
    return WI_OK;
}

wi_status_t KvArena::release_block(uint32_t block_id) noexcept {
    if (!valid()) {
        return WI_ERR_INVALID_ARG;
    }
    if (arena_.is_poisoned()) {
        return arena_.poison_status();
    }
    if (block_id >= total_blocks_ || ref_counts_[block_id] == 0U) {
        return WI_ERR_INVALID_ARG;
    }
    --ref_counts_[block_id];
    if (ref_counts_[block_id] > 0U) {
        return WI_OK;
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
    return WI_OK;
}

VmmOutcome<size_t> KvArena::reclaim_empty_pages(size_t max_pages_to_reclaim) {
    if (!valid()) {
        return VmmOutcome<size_t>::failure(WI_ERR_INVALID_ARG, "KvArena is not initialized");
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

    const wi_status_t st = arena_.unmap_pages(to_reclaim);
    for (const size_t page_idx : to_reclaim) {
        if (!arena_.is_page_mapped(page_idx)) {
            pages_[page_idx].mapped = false;
            mapped_with_free_.clear(page_idx);
            empty_mapped_pages_.clear(page_idx);
            unmapped_pages_.set(page_idx);
        }
    }
    if (st != WI_OK) {
        return VmmOutcome<size_t>::failure(st, "KvArena failed to reclaim empty pages");
    }
    return VmmOutcome<size_t>::success(to_reclaim.size());
}

wi_status_t KvArena::upload_block_table_async(VmmDevicePtr fixed_dst_va,
                                              size_t dst_capacity_entries,
                                              std::span<const uint32_t> block_ids,
                                              VmmStreamHandle stream) const noexcept {
    if (!valid()) {
        return WI_ERR_INVALID_ARG;
    }
    if (arena_.is_poisoned()) {
        return arena_.poison_status();
    }
    if (fixed_dst_va == 0ULL || block_ids.size() > dst_capacity_entries) {
        return WI_ERR_INVALID_ARG;
    }
    uint64_t copy_bytes = 0ULL;
    if (uint64_t dst_end = 0ULL;
        !checked_mul_u64(static_cast<uint64_t>(block_ids.size()),
                         static_cast<uint64_t>(sizeof(uint32_t)), copy_bytes) ||
        !checked_add_u64(fixed_dst_va, copy_bytes, dst_end)) {
        return WI_ERR_INVALID_ARG;
    }
    for (const uint32_t id : block_ids) {
        if (id == guard_block_id()) {
            continue;
        }
        if (id >= total_blocks_ || ref_counts_[id] == 0U ||
            !pages_[id >> blocks_per_page_shift_].mapped) {
            return WI_ERR_INVALID_ARG;
        }
    }
    if (block_ids.empty()) {
        return WI_OK;
    }

    const VmmDriverOps& ops = reservoir_->ops();
    return ops.mem_memcpy_h2d_async(ops.ctx, fixed_dst_va, std::as_bytes(block_ids).data(),
                                    static_cast<size_t>(copy_bytes), stream);
}

wi_status_t KvArena::replace_mapped_page(size_t page_idx) {
    if (!valid()) {
        return WI_ERR_INVALID_ARG;
    }
    if (arena_.is_poisoned()) {
        return arena_.poison_status();
    }
    if (page_idx >= pages_.size() || !pages_[page_idx].mapped) {
        return WI_ERR_INVALID_ARG;
    }
    const wi_status_t st = arena_.replace_page(page_idx);
    if (st != WI_OK && !arena_.is_page_mapped(page_idx)) {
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
    max_pages_ = max_pages;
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
            .status = WI_ERR_INVALID_ARG,
            .error = {},
        };
    }
    const uint64_t byte_offset =
        static_cast<uint64_t>(block_id) * static_cast<uint64_t>(sub_block_bytes_);
    return VmmOutcome<VmmDevicePtr>{
        .value = base_va() + byte_offset,
        .status = WI_OK,
        .error = {},
    };
}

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
            .status = WI_ERR_INVALID_ARG,
            .error = {},
        };
    }
    if (uint64_t rel_end = 0ULL;
        !checked_add_u64(rel_offset, bytes, rel_end) || rel_end > size_bytes) {
        return VmmOutcome<ScratchSlice>{
            .value = std::nullopt,
            .status = WI_ERR_INVALID_ARG,
            .error = {},
        };
    }
    uint64_t sub_va = 0ULL;
    uint64_t sub_offset = 0ULL;
    if (!checked_add_u64(va, rel_offset, sub_va) ||
        !checked_add_u64(offset_bytes, rel_offset, sub_offset)) {
        return VmmOutcome<ScratchSlice>{
            .value = std::nullopt,
            .status = WI_ERR_INVALID_ARG,
            .error = {},
        };
    }
    return VmmOutcome<ScratchSlice>{
        .value = ScratchSlice{.va = sub_va, .offset_bytes = sub_offset, .size_bytes = bytes},
        .status = WI_OK,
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
      slab_fault_status_(std::exchange(other.slab_fault_status_, WI_OK)),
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
        slab_fault_status_ = std::exchange(other.slab_fault_status_, WI_OK);
        active_marks_ = std::move(other.active_marks_);
    }
    return *this;
}

wi_status_t ScratchArena::check_slab_ready() const noexcept {
    if (!valid()) {
        return WI_ERR_INVALID_ARG;
    }
    if (arena_.is_poisoned()) {
        return arena_.poison_status();
    }
    if (slab_fault_status_ != WI_OK) {
        return slab_fault_status_;
    }
    return WI_OK;
}

VmmOutcome<ScratchArena> ScratchArena::create(PhysicalPageReservoir& reservoir,
                                              StreamQuiescer& quiescer,
                                              const ScratchArenaConfig& config) {
    if (config.slab_bytes == 0ULL || (config.slab_bytes % kVmmPageBytes) != 0ULL ||
        config.encoder_region_bytes == 0ULL ||
        (config.encoder_region_bytes % kVmmPageBytes) != 0ULL) {
        return VmmOutcome<ScratchArena>::failure(WI_ERR_INVALID_ARG,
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
        return VmmOutcome<ScratchArena>::failure(WI_ERR_INVALID_ARG,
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
    if (const wi_status_t st = arena_out.value->map_range(0U, slab_pages); st != WI_OK) {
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
    if (const wi_status_t ready = check_slab_ready(); ready != WI_OK) {
        return VmmOutcome<ScratchSlice>::failure(ready, "ScratchArena is not ready");
    }
    if (bytes == 0ULL || align == 0ULL || align > kVmmPageBytes || !std::has_single_bit(align)) {
        return VmmOutcome<ScratchSlice>::failure(WI_ERR_INVALID_ARG,
                                                 "invalid ScratchArena alloc size or alignment");
    }

    const uint64_t rem = cursor_ & (align - 1ULL);
    const uint64_t aligned = (rem == 0ULL) ? cursor_ : (cursor_ + (align - rem));

    uint64_t end = 0ULL;
    if (!checked_add_u64(aligned, bytes, end) || end > slab_bytes()) {
        return VmmOutcome<ScratchSlice>::failure(WI_REFUSED_CAPACITY,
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
    if (check_slab_ready() != WI_OK) {
        return ScratchMark{.offset_bytes = 0ULL, .token = 0ULL};
    }
    const ScratchMark current{.offset_bytes = cursor_, .token = next_mark_token_++};
    active_marks_.push_back(current);
    return current;
}

wi_status_t ScratchArena::reset(ScratchMark mark) noexcept {
    if (const wi_status_t ready = check_slab_ready(); ready != WI_OK) {
        return ready;
    }
    for (size_t i = active_marks_.size(); i-- > 0U;) {
        if (active_marks_[i].token == mark.token &&
            active_marks_[i].offset_bytes == mark.offset_bytes) {
            cursor_ = mark.offset_bytes;
            while (active_marks_.size() > i) {
                active_marks_.pop_back();
            }
            return WI_OK;
        }
    }
    return WI_ERR_INVALID_ARG;
}

void ScratchArena::reset_all() noexcept {
    cursor_ = 0ULL;
    active_marks_.clear();
}

wi_status_t ScratchArena::map_encoder_range(size_t rel_start_page, size_t page_count) {
    if (const wi_status_t ready = check_slab_ready(); ready != WI_OK) {
        return ready;
    }
    if (const wi_status_t st = validate_encoder_range(encoder_pages_, rel_start_page, page_count);
        st != WI_OK) {
        return st;
    }
    const size_t mapped_before = arena_.mapped_pages();
    const wi_status_t st = arena_.map_range(encoder_start_page_ + rel_start_page, page_count);
    encoder_mapped_pages_ += arena_.mapped_pages() - mapped_before;
    return st;
}

wi_status_t ScratchArena::unmap_encoder_range(size_t rel_start_page, size_t page_count) {
    if (const wi_status_t ready = check_slab_ready(); ready != WI_OK) {
        return ready;
    }
    if (const wi_status_t st = validate_encoder_range(encoder_pages_, rel_start_page, page_count);
        st != WI_OK) {
        return st;
    }
    const size_t mapped_before = arena_.mapped_pages();
    const wi_status_t st = arena_.unmap_range(encoder_start_page_ + rel_start_page, page_count);
    encoder_mapped_pages_ -= mapped_before - arena_.mapped_pages();
    return st;
}

wi_status_t ScratchArena::replace_slab_page(size_t slab_page_idx) {
    if (const wi_status_t ready = check_slab_ready(); ready != WI_OK) {
        return ready;
    }
    if (slab_page_idx >= slab_pages_) {
        return WI_ERR_INVALID_ARG;
    }
    const wi_status_t st = arena_.replace_page(slab_page_idx);
    if (st != WI_OK && !arena_.is_page_mapped(slab_page_idx)) {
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
    slab_fault_status_ = WI_OK;
    active_marks_.clear();
}

} // namespace warpinfer
