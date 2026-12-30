#include "warp/gdn/gdn_state_pool.hpp"

#include "warp/checked_math.hpp"
#include "warp/noexcept_mutex_lock.hpp"

#include <cstddef>
#include <cstdint>
#include <new>
#include <optional>
#include <utility>
#include <vector>

namespace warp::gdn {
namespace {

using detail::GdnPoolState;

[[nodiscard]] VmmOutcome<VmmDevicePtr> va_error(warp_status_t status) noexcept {
    return VmmOutcome<VmmDevicePtr>{
        .value = std::nullopt,
        .status = status,
        .error = {},
    };
}

[[nodiscard]] VmmOutcome<VmmDevicePtr> va_ok(VmmDevicePtr va) noexcept {
    return VmmOutcome<VmmDevicePtr>{
        .value = va,
        .status = WARP_OK,
        .error = {},
    };
}

[[nodiscard]] warp_status_t check_healthy(const GdnPoolState& s) noexcept {
    if (s.base_va == 0ULL) {
        return WARP_ERR_INVALID_ARG;
    }
    if (s.arena_poisoned) {
        return s.arena_poison_status;
    }
    return s.pool_fault_status;
}

[[nodiscard]] warp_status_t check_ready(const GdnPoolState& s) noexcept {
    if (const warp_status_t healthy = check_healthy(s); healthy != WARP_OK) {
        return healthy;
    }
    return s.parked ? WARP_ERR_BUSY : WARP_OK;
}

[[nodiscard]] VmmDevicePtr page_va(const GdnPoolState& s, size_t page_idx) noexcept {
    return (s.base_va != 0ULL) ? (s.base_va + (static_cast<uint64_t>(page_idx) * kVmmPageBytes))
                               : 0ULL;
}

[[nodiscard]] VmmDevicePtr slot_base_va_of(const GdnPoolState& s, int slot_id) noexcept {
    if (s.base_va == 0ULL || slot_id < 0 || slot_id >= s.cfg.max_slots) {
        return 0ULL;
    }
    const size_t start_page = (size_t{1} + static_cast<size_t>(slot_id)) * s.slot_pages;
    return page_va(s, start_page);
}

void sync_arena_snapshot(const VirtualArena& arena, GdnPoolState& s) noexcept {
    s.base_va = arena.base_va();
    s.usable_pages = arena.usable_pages();
    s.mapped_pages = arena.mapped_pages();
    s.arena_poisoned = arena.is_poisoned();
    s.arena_poison_status = arena.poison_status();
}

[[nodiscard]] warp_status_t map_initial_pool_pages(VirtualArena& arena, size_t prefix_pages,
                                                   size_t commit_start_page, size_t commit_pages) {
    if (commit_pages == 0U) {
        return arena.map_range(0U, prefix_pages);
    }
    if (prefix_pages == commit_start_page) {
        return arena.map_range(0U, prefix_pages + commit_pages);
    }

    std::vector<size_t> pages;
    pages.reserve(prefix_pages + commit_pages);
    for (size_t p = 0U; p < prefix_pages; ++p) {
        pages.push_back(p);
    }
    for (size_t p = 0U; p < commit_pages; ++p) {
        pages.push_back(commit_start_page + p);
    }
    return arena.map_pages(pages);
}

[[nodiscard]] bool has_busy_retiring_slot(const GdnPoolState& s, int new_active_slots,
                                          int old_active) noexcept {
    for (int slot = new_active_slots; slot < old_active; ++slot) {
        if (s.slot_in_use[static_cast<size_t>(slot)] != 0U) {
            return true;
        }
    }
    return false;
}

void append_descending_pages(std::vector<size_t>& dst, size_t first_page, size_t last_page) {
    for (size_t p = last_page; p-- > first_page;) {
        dst.push_back(p);
    }
}

[[nodiscard]] std::vector<size_t> build_descending_pages(size_t first_page, size_t last_page) {
    std::vector<size_t> desc_pages;
    desc_pages.reserve(last_page - first_page);
    append_descending_pages(desc_pages, first_page, last_page);
    return desc_pages;
}

[[nodiscard]] size_t count_unmapped_slot_pages(const VirtualArena& arena, size_t slot_first,
                                               size_t slot_pages) noexcept {
    size_t unmapped_count = 0U;
    for (size_t off = 0U; off < slot_pages; ++off) {
        if (!arena.is_page_mapped(slot_first + off)) {
            ++unmapped_count;
        }
    }
    return unmapped_count;
}

// Reconcile a failed tail-first unmap: keep fully-unmapped high slots retired, roll back the
// single partially-unmapped boundary slot so active_slots remains contiguous, or flag a fault.
[[nodiscard]] int reconcile_partial_unmap(VirtualArena& arena, int old_active, int new_active_slots,
                                          size_t slot_pages, warp_status_t unmap_st,
                                          warp_status_t& fault_status) {
    int final_active = old_active;
    for (int s = old_active - 1; s >= new_active_slots; --s) {
        const size_t slot_first = (size_t{1} + static_cast<size_t>(s)) * slot_pages;
        const size_t unmapped_count = count_unmapped_slot_pages(arena, slot_first, slot_pages);
        if (unmapped_count == slot_pages) {
            final_active = s;
            continue;
        }
        if (const size_t rollback_start = slot_first + (slot_pages - unmapped_count);
            unmapped_count > 0U && !arena.is_poisoned() &&
            arena.map_range(rollback_start, unmapped_count) != WARP_OK) {
            fault_status = unmap_st;
        }
        return final_active;
    }
    return final_active;
}

} // namespace

GdnStatePool::~GdnStatePool() noexcept {
    reset();
}

GdnStatePool::GdnStatePool(GdnStatePool&& other) noexcept {
    const NoexceptMutexLock resize_lock(other.resize_mu_);
    const NoexceptMutexLock meta_lock(other.mu_);
    arena_ = std::move(other.arena_);
    state_ = std::exchange(other.state_, GdnPoolState{});
}

GdnStatePool& GdnStatePool::operator=(GdnStatePool&& other) noexcept {
    if (this != &other) {
        const bool this_first = this < &other;
        GdnStatePool& first = this_first ? *this : other;
        GdnStatePool& second = this_first ? other : *this;
        const NoexceptMutexLock resize_first(first.resize_mu_);
        const NoexceptMutexLock resize_second(second.resize_mu_);
        VirtualArena old_arena;
        {
            const NoexceptMutexLock meta_first(first.mu_);
            const NoexceptMutexLock meta_second(second.mu_);
            old_arena = std::move(arena_);
            arena_ = std::move(other.arena_);
            state_ = std::exchange(other.state_, GdnPoolState{});
        }
        old_arena.reset();
    }
    return *this;
}

VmmOutcome<GdnStatePool> GdnStatePool::create(PhysicalPageReservoir& reservoir,
                                              StreamQuiescer& quiescer,
                                              const GdnStatePoolConfig& cfg) {
    if (cfg.n_layers <= 0 || cfg.max_slots <= 0 || cfg.initial_active_slots < 0 ||
        cfg.initial_active_slots > cfg.max_slots || cfg.max_spec_steps < 0 ||
        cfg.max_spec_steps > kGdnMaxSpecWindow) {
        return VmmOutcome<GdnStatePool>::failure(WARP_ERR_INVALID_ARG,
                                                 "invalid GdnStatePoolConfig parameters");
    }

    GdnLayerGeometry geom{};
    if (compute_gdn_layer_geometry(cfg.layer_cfg, geom) != WARP_OK) {
        return VmmOutcome<GdnStatePool>::failure(WARP_ERR_INVALID_ARG,
                                                 "invalid GdnConfig for GdnStatePool");
    }

    uint64_t slot_bytes = 0ULL;
    const size_t slot_pages = gdn_slot_vmm_pages(cfg.n_layers, cfg.layer_cfg);
    if (slot_pages == 0U ||
        !checked_mul(static_cast<uint64_t>(cfg.n_layers), geom.slot_bytes_per_layer, slot_bytes)) {
        return VmmOutcome<GdnStatePool>::failure(WARP_ERR_INVALID_ARG,
                                                 "GdnStatePool slot size overflow");
    }

    size_t commit_pages = 0U;
    if (cfg.max_spec_steps > 0) {
        commit_pages = gdn_commit_buffer_vmm_pages(cfg.n_layers, cfg.max_slots, cfg.max_spec_steps,
                                                   cfg.layer_cfg);
        if (commit_pages == 0U) {
            return VmmOutcome<GdnStatePool>::failure(WARP_ERR_INVALID_ARG,
                                                     "GdnStatePool commit buffer size overflow");
        }
    }

    uint64_t total_slots = 0ULL;
    uint64_t commit_start_u64 = 0ULL;
    uint64_t usable_pages_u64 = 0ULL;
    uint64_t virtual_bytes = 0ULL;
    uint64_t initial_prefix_slots = 0ULL;
    uint64_t initial_prefix_pages = 0ULL;
    if (!checked_add(static_cast<uint64_t>(cfg.max_slots), uint64_t{1}, total_slots) ||
        !checked_mul(total_slots, static_cast<uint64_t>(slot_pages), commit_start_u64) ||
        !checked_add(commit_start_u64, static_cast<uint64_t>(commit_pages), usable_pages_u64) ||
        !checked_mul(usable_pages_u64, kVmmPageBytes, virtual_bytes) ||
        !checked_add(static_cast<uint64_t>(cfg.initial_active_slots), uint64_t{1},
                     initial_prefix_slots) ||
        !checked_mul(initial_prefix_slots, static_cast<uint64_t>(slot_pages),
                     initial_prefix_pages)) {
        return VmmOutcome<GdnStatePool>::failure(WARP_ERR_INVALID_ARG,
                                                 "GdnStatePool virtual address range overflow");
    }

    VirtualArenaConfig arena_cfg;
    arena_cfg.virtual_bytes = virtual_bytes;
    arena_cfg.trailing_guard_pages = 1U;
    auto arena_out = VirtualArena::create(reservoir, quiescer, arena_cfg);
    if (!arena_out.ok()) {
        return VmmOutcome<GdnStatePool>::failure(arena_out.status, std::move(arena_out.error));
    }

    if (const warp_status_t st =
            map_initial_pool_pages(*arena_out.value, static_cast<size_t>(initial_prefix_pages),
                                   static_cast<size_t>(commit_start_u64), commit_pages);
        st != WARP_OK) {
        return VmmOutcome<GdnStatePool>::failure(st, "GdnStatePool failed to map initial pages");
    }

    GdnStatePool pool;
    pool.arena_ = std::move(*arena_out.value);
    sync_arena_snapshot(pool.arena_, pool.state_);
    pool.state_.cfg = cfg;
    pool.state_.geom = geom;
    pool.state_.active_slots = cfg.initial_active_slots;
    pool.state_.in_use_slots = 0;
    pool.state_.slot_bytes = slot_bytes;
    pool.state_.slot_pages = slot_pages;
    pool.state_.commit_start_page = static_cast<size_t>(commit_start_u64);
    pool.state_.commit_pages = commit_pages;
    pool.state_.pool_fault_status = WARP_OK;
    pool.state_.slot_in_use.assign(static_cast<size_t>(cfg.max_slots), 0U);
    return VmmOutcome<GdnStatePool>::success(std::move(pool));
}

void GdnStatePool::reset() noexcept {
    const NoexceptMutexLock resize_lock(resize_mu_);
    VirtualArena old_arena;
    {
        const NoexceptMutexLock meta_lock(mu_);
        old_arena = std::move(arena_);
        state_ = {};
    }
    old_arena.reset();
}

VmmOutcome<int> GdnStatePool::acquire_slot() {
    const NoexceptMutexLock lock(mu_);
    if (const warp_status_t ready = check_ready(state_); ready != WARP_OK) {
        return VmmOutcome<int>::failure(ready, "GdnStatePool is not ready");
    }
    for (int i = 0; i < state_.active_slots; ++i) {
        if (state_.slot_in_use[static_cast<size_t>(i)] == 0U) {
            state_.slot_in_use[static_cast<size_t>(i)] = 1U;
            ++state_.in_use_slots;
            return VmmOutcome<int>::success(i);
        }
    }
    return VmmOutcome<int>::failure(WARP_REFUSED_CAPACITY, "no free active GDN slot");
}

warp_status_t GdnStatePool::release_slot(int slot_id) noexcept {
    const NoexceptMutexLock lock(mu_);
    if (const warp_status_t ready = check_ready(state_); ready != WARP_OK) {
        return ready;
    }
    if (slot_id < 0 || slot_id >= state_.active_slots ||
        state_.slot_in_use[static_cast<size_t>(slot_id)] == 0U) {
        return WARP_ERR_INVALID_ARG;
    }
    state_.slot_in_use[static_cast<size_t>(slot_id)] = 0U;
    --state_.in_use_slots;
    return WARP_OK;
}

warp_status_t GdnStatePool::resize_slots(int new_active_slots) {
    const NoexceptMutexLock resize_lock(resize_mu_);

    int old_active = 0;
    size_t slot_pages = 0U;
    {
        const NoexceptMutexLock meta_lock(mu_);
        if (const warp_status_t healthy = check_healthy(state_); healthy != WARP_OK) {
            return healthy;
        }
        if (new_active_slots < 0 || new_active_slots > state_.cfg.max_slots) {
            return WARP_ERR_INVALID_ARG;
        }
        if (new_active_slots == state_.active_slots) {
            return WARP_OK;
        }
        if (state_.parked) {
            state_.active_slots = new_active_slots;
            return WARP_OK;
        }

        old_active = state_.active_slots;
        slot_pages = state_.slot_pages;
        if (new_active_slots < old_active) {
            if (has_busy_retiring_slot(state_, new_active_slots, old_active)) {
                return WARP_REFUSED_CAPACITY;
            }
            // Withdraw retiring slots from acquire/VA lookup before releasing mu_ to quiesce.
            state_.active_slots = new_active_slots;
        }
    }

    if (new_active_slots > old_active) {
        const size_t start_page = (size_t{1} + static_cast<size_t>(old_active)) * slot_pages;
        const size_t page_count = static_cast<size_t>(new_active_slots - old_active) * slot_pages;
        const warp_status_t st = arena_.map_range(start_page, page_count);
        const NoexceptMutexLock meta_lock(mu_);
        sync_arena_snapshot(arena_, state_);
        if (st == WARP_OK) {
            state_.active_slots = new_active_slots;
        }
        return st;
    }

    // Unmap tail-first (highest slot and page descending) under one quiesce without holding mu_.
    const size_t first_page = (size_t{1} + static_cast<size_t>(new_active_slots)) * slot_pages;
    const size_t last_page = (size_t{1} + static_cast<size_t>(old_active)) * slot_pages;
    const warp_status_t st = arena_.unmap_pages(build_descending_pages(first_page, last_page));
    warp_status_t fault_status = WARP_OK;
    const int final_active = (st == WARP_OK)
                                 ? new_active_slots
                                 : reconcile_partial_unmap(arena_, old_active, new_active_slots,
                                                           slot_pages, st, fault_status);

    const NoexceptMutexLock meta_lock(mu_);
    sync_arena_snapshot(arena_, state_);
    state_.active_slots = final_active;
    if (fault_status != WARP_OK) {
        state_.pool_fault_status = fault_status;
    }
    return st;
}

warp_status_t GdnStatePool::park_all() {
    const NoexceptMutexLock resize_lock(resize_mu_);

    size_t prefix_pages = 0U;
    size_t commit_start = 0U;
    size_t commit_pages = 0U;
    {
        const NoexceptMutexLock meta_lock(mu_);
        if (const warp_status_t healthy = check_healthy(state_); healthy != WARP_OK) {
            return healthy;
        }
        if (state_.parked) {
            return WARP_OK;
        }
        if (state_.in_use_slots != 0) {
            return WARP_ERR_BUSY;
        }
        prefix_pages = (size_t{1} + static_cast<size_t>(state_.active_slots)) * state_.slot_pages;
        commit_start = state_.commit_start_page;
        commit_pages = state_.commit_pages;
    }

    std::vector<size_t> desc_pages;
    try {
        desc_pages.reserve(commit_pages + prefix_pages);
        if (commit_pages > 0U) {
            append_descending_pages(desc_pages, commit_start, commit_start + commit_pages);
        }
        append_descending_pages(desc_pages, 0U, prefix_pages);
    } catch (const std::bad_alloc&) {
        return WARP_ERR_OUT_OF_MEMORY;
    }

    {
        const NoexceptMutexLock meta_lock(mu_);
        if (const warp_status_t healthy = check_healthy(state_); healthy != WARP_OK) {
            return healthy;
        }
        if (state_.in_use_slots != 0) {
            return WARP_ERR_BUSY;
        }
        // Reject concurrent acquire/VA lookups before releasing mu_ to quiesce and unmap.
        state_.parked = true;
    }

    const warp_status_t st = arena_.unmap_pages(desc_pages);
    const NoexceptMutexLock meta_lock(mu_);
    sync_arena_snapshot(arena_, state_);
    if (st != WARP_OK) {
        state_.parked = false;
        if (!state_.arena_poisoned && state_.mapped_pages != desc_pages.size()) {
            state_.pool_fault_status = st;
        }
    }
    return st;
}

warp_status_t GdnStatePool::unpark_all() {
    const NoexceptMutexLock resize_lock(resize_mu_);

    size_t prefix_pages = 0U;
    size_t commit_start = 0U;
    size_t commit_pages = 0U;
    {
        const NoexceptMutexLock meta_lock(mu_);
        if (const warp_status_t healthy = check_healthy(state_); healthy != WARP_OK) {
            return healthy;
        }
        if (!state_.parked) {
            return WARP_OK;
        }
        prefix_pages = (size_t{1} + static_cast<size_t>(state_.active_slots)) * state_.slot_pages;
        commit_start = state_.commit_start_page;
        commit_pages = state_.commit_pages;
    }

    const warp_status_t st =
        map_initial_pool_pages(arena_, prefix_pages, commit_start, commit_pages);
    const NoexceptMutexLock meta_lock(mu_);
    sync_arena_snapshot(arena_, state_);
    if (st == WARP_OK) {
        state_.parked = false;
    }
    return st;
}

VmmOutcome<VmmDevicePtr> GdnStatePool::slot_state_va(int slot_id, int layer_idx) const noexcept {
    const NoexceptMutexLock lock(mu_);
    if (const warp_status_t ready = check_ready(state_); ready != WARP_OK) {
        return va_error(ready);
    }
    if (slot_id < 0 || slot_id >= state_.active_slots || layer_idx < 0 ||
        layer_idx >= state_.cfg.n_layers) {
        return va_error(WARP_ERR_INVALID_ARG);
    }
    const VmmDevicePtr base = slot_base_va_of(state_, slot_id);
    return va_ok(base + (static_cast<uint64_t>(layer_idx) * state_.geom.slot_bytes_per_layer));
}

VmmOutcome<VmmDevicePtr> GdnStatePool::slot_conv_va(int slot_id, int layer_idx) const noexcept {
    const NoexceptMutexLock lock(mu_);
    if (const warp_status_t ready = check_ready(state_); ready != WARP_OK) {
        return va_error(ready);
    }
    if (slot_id < 0 || slot_id >= state_.active_slots || layer_idx < 0 ||
        layer_idx >= state_.cfg.n_layers) {
        return va_error(WARP_ERR_INVALID_ARG);
    }
    const VmmDevicePtr base = slot_base_va_of(state_, slot_id);
    return va_ok(base + (static_cast<uint64_t>(layer_idx) * state_.geom.slot_bytes_per_layer) +
                 state_.geom.conv_offset_in_layer_bytes);
}

VmmOutcome<VmmDevicePtr> GdnStatePool::deferral_state_va(int layer_idx) const noexcept {
    const NoexceptMutexLock lock(mu_);
    if (const warp_status_t ready = check_ready(state_); ready != WARP_OK) {
        return va_error(ready);
    }
    if (layer_idx < 0 || layer_idx >= state_.cfg.n_layers) {
        return va_error(WARP_ERR_INVALID_ARG);
    }
    return va_ok(state_.base_va +
                 (static_cast<uint64_t>(layer_idx) * state_.geom.slot_bytes_per_layer));
}

VmmOutcome<VmmDevicePtr> GdnStatePool::deferral_conv_va(int layer_idx) const noexcept {
    const NoexceptMutexLock lock(mu_);
    if (const warp_status_t ready = check_ready(state_); ready != WARP_OK) {
        return va_error(ready);
    }
    if (layer_idx < 0 || layer_idx >= state_.cfg.n_layers) {
        return va_error(WARP_ERR_INVALID_ARG);
    }
    return va_ok(state_.base_va +
                 (static_cast<uint64_t>(layer_idx) * state_.geom.slot_bytes_per_layer) +
                 state_.geom.conv_offset_in_layer_bytes);
}

VmmOutcome<VmmDevicePtr> GdnStatePool::commit_row_va(int slot_id, int step_idx,
                                                     int layer_idx) const noexcept {
    const NoexceptMutexLock lock(mu_);
    if (const warp_status_t ready = check_ready(state_); ready != WARP_OK) {
        return va_error(ready);
    }
    if (state_.cfg.max_spec_steps <= 0 || slot_id < 0 || slot_id >= state_.cfg.max_slots ||
        step_idx < 0 || step_idx >= state_.cfg.max_spec_steps || layer_idx < 0 ||
        layer_idx >= state_.cfg.n_layers) {
        return va_error(WARP_ERR_INVALID_ARG);
    }
    const uint64_t slot_layer =
        (static_cast<uint64_t>(slot_id) * static_cast<uint64_t>(state_.cfg.n_layers)) +
        static_cast<uint64_t>(layer_idx);
    const uint64_t row_idx = (slot_layer * static_cast<uint64_t>(state_.cfg.max_spec_steps)) +
                             static_cast<uint64_t>(step_idx);
    const VmmDevicePtr commit_base = page_va(state_, state_.commit_start_page);
    return va_ok(commit_base + (row_idx * state_.geom.commit_row_bytes_per_layer));
}

VmmDevicePtr GdnStatePool::deferral_base_va() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return state_.base_va;
}

VmmDevicePtr GdnStatePool::slot_base_va(int slot_id) const noexcept {
    const NoexceptMutexLock lock(mu_);
    return slot_base_va_of(state_, slot_id);
}

VmmDevicePtr GdnStatePool::commit_base_va() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return (state_.base_va != 0ULL && state_.commit_pages > 0U)
               ? page_va(state_, state_.commit_start_page)
               : 0ULL;
}

VmmDevicePtr GdnStatePool::guard_page_va() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return (state_.base_va != 0ULL) ? page_va(state_, state_.usable_pages) : 0ULL;
}

int GdnStatePool::active_slots() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return state_.active_slots;
}

uint64_t GdnStatePool::slot_bytes() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return state_.slot_bytes;
}

GdnStatePoolMetrics GdnStatePool::metrics() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return GdnStatePoolMetrics{
        .n_layers = state_.cfg.n_layers,
        .max_slots = state_.cfg.max_slots,
        .active_slots = state_.active_slots,
        .in_use_slots = state_.in_use_slots,
        .max_spec_steps = state_.cfg.max_spec_steps,
        .slot_bytes = state_.slot_bytes,
        .slot_pages = state_.slot_pages,
        .commit_pages = state_.commit_pages,
        .mapped_pages = state_.mapped_pages,
        .vram_bytes = static_cast<uint64_t>(state_.mapped_pages) * kVmmPageBytes,
    };
}

bool GdnStatePool::valid() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return state_.base_va != 0ULL;
}

bool GdnStatePool::is_parked() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return state_.parked;
}

bool GdnStatePool::is_poisoned() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return state_.arena_poisoned || state_.pool_fault_status != WARP_OK;
}

warp_status_t GdnStatePool::poison_status() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return state_.arena_poisoned ? state_.arena_poison_status : state_.pool_fault_status;
}

GdnConfig GdnStatePool::config() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return state_.cfg.layer_cfg;
}

GdnLayerGeometry GdnStatePool::geometry() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return state_.geom;
}

} // namespace warp::gdn
