#include "warp/gdn/gdn_state_pool.hpp"

#include "warp/checked_math.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <pthread.h>
#include <utility>
#include <vector>

namespace warp::gdn {
namespace {

// Non-throwing scoped lock over std::mutex's POSIX handle so noexcept methods satisfy
// clang-tidy bugprone-exception-escape without invoking std::mutex::lock()'s throw path.
class NoexceptMutexLock {
  public:
    explicit NoexceptMutexLock(std::mutex& mu) noexcept : handle_(mu.native_handle()) {
        if (::pthread_mutex_lock(handle_) != 0) {
            std::abort();
        }
    }
    ~NoexceptMutexLock() noexcept { (void)::pthread_mutex_unlock(handle_); }

    NoexceptMutexLock(const NoexceptMutexLock&) = delete;
    NoexceptMutexLock& operator=(const NoexceptMutexLock&) = delete;
    NoexceptMutexLock(NoexceptMutexLock&&) = delete;
    NoexceptMutexLock& operator=(NoexceptMutexLock&&) = delete;

  private:
    std::mutex::native_handle_type handle_;
};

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

} // namespace

GdnStatePool::~GdnStatePool() noexcept {
    reset();
}

GdnStatePool::GdnStatePool(GdnStatePool&& other) noexcept {
    const NoexceptMutexLock resize_lock(other.resize_mu_);
    const NoexceptMutexLock meta_lock(other.mu_);
    move_fields_from_locked(other);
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
            clear_metadata_locked();
            move_fields_from_locked(other);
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
    pool.sync_arena_snapshot_locked();
    pool.layer_cfg_ = cfg.layer_cfg;
    pool.geom_ = geom;
    pool.n_layers_ = cfg.n_layers;
    pool.max_slots_ = cfg.max_slots;
    pool.active_slots_ = cfg.initial_active_slots;
    pool.in_use_slots_ = 0;
    pool.max_spec_steps_ = cfg.max_spec_steps;
    pool.slot_bytes_ = slot_bytes;
    pool.slot_pages_ = slot_pages;
    pool.commit_start_page_ = static_cast<size_t>(commit_start_u64);
    pool.commit_pages_ = commit_pages;
    pool.pool_fault_status_ = WARP_OK;
    pool.slot_in_use_.assign(static_cast<size_t>(cfg.max_slots), 0U);
    return VmmOutcome<GdnStatePool>::success(std::move(pool));
}

warp_status_t GdnStatePool::check_ready_locked() const noexcept {
    if (base_va_ == 0ULL) {
        return WARP_ERR_INVALID_ARG;
    }
    if (arena_poisoned_) {
        return arena_poison_status_;
    }
    return pool_fault_status_;
}

VmmDevicePtr GdnStatePool::page_va_locked(size_t page_idx) const noexcept {
    return (base_va_ != 0ULL) ? (base_va_ + (static_cast<uint64_t>(page_idx) * kVmmPageBytes))
                              : 0ULL;
}

VmmDevicePtr GdnStatePool::slot_base_va_locked(int slot_id) const noexcept {
    if (base_va_ == 0ULL || slot_id < 0 || slot_id >= max_slots_) {
        return 0ULL;
    }
    const size_t start_page = (size_t{1} + static_cast<size_t>(slot_id)) * slot_pages_;
    return page_va_locked(start_page);
}

void GdnStatePool::sync_arena_snapshot_locked() noexcept {
    base_va_ = arena_.base_va();
    usable_pages_ = arena_.usable_pages();
    mapped_pages_ = arena_.mapped_pages();
    arena_poisoned_ = arena_.is_poisoned();
    arena_poison_status_ = arena_.poison_status();
}

void GdnStatePool::move_fields_from_locked(GdnStatePool& other) noexcept {
    arena_ = std::move(other.arena_);
    base_va_ = std::exchange(other.base_va_, 0ULL);
    usable_pages_ = std::exchange(other.usable_pages_, 0U);
    mapped_pages_ = std::exchange(other.mapped_pages_, 0U);
    arena_poisoned_ = std::exchange(other.arena_poisoned_, false);
    arena_poison_status_ = std::exchange(other.arena_poison_status_, WARP_OK);
    layer_cfg_ = std::exchange(other.layer_cfg_, GdnConfig{});
    geom_ = std::exchange(other.geom_, GdnLayerGeometry{});
    n_layers_ = std::exchange(other.n_layers_, 0);
    max_slots_ = std::exchange(other.max_slots_, 0);
    active_slots_ = std::exchange(other.active_slots_, 0);
    in_use_slots_ = std::exchange(other.in_use_slots_, 0);
    max_spec_steps_ = std::exchange(other.max_spec_steps_, 0);
    slot_bytes_ = std::exchange(other.slot_bytes_, 0ULL);
    slot_pages_ = std::exchange(other.slot_pages_, 0U);
    commit_start_page_ = std::exchange(other.commit_start_page_, 0U);
    commit_pages_ = std::exchange(other.commit_pages_, 0U);
    pool_fault_status_ = std::exchange(other.pool_fault_status_, WARP_OK);
    slot_in_use_ = std::move(other.slot_in_use_);
}

void GdnStatePool::clear_metadata_locked() noexcept {
    base_va_ = 0ULL;
    usable_pages_ = 0U;
    mapped_pages_ = 0U;
    arena_poisoned_ = false;
    arena_poison_status_ = WARP_OK;
    layer_cfg_ = {};
    geom_ = {};
    n_layers_ = 0;
    max_slots_ = 0;
    active_slots_ = 0;
    in_use_slots_ = 0;
    max_spec_steps_ = 0;
    slot_bytes_ = 0ULL;
    slot_pages_ = 0U;
    commit_start_page_ = 0U;
    commit_pages_ = 0U;
    pool_fault_status_ = WARP_OK;
    slot_in_use_.clear();
}

void GdnStatePool::reset() noexcept {
    const NoexceptMutexLock resize_lock(resize_mu_);
    VirtualArena old_arena;
    {
        const NoexceptMutexLock meta_lock(mu_);
        old_arena = std::move(arena_);
        clear_metadata_locked();
    }
    old_arena.reset();
}

VmmOutcome<int> GdnStatePool::acquire_slot() {
    const NoexceptMutexLock lock(mu_);
    if (const warp_status_t ready = check_ready_locked(); ready != WARP_OK) {
        return VmmOutcome<int>::failure(ready, "GdnStatePool is not ready");
    }
    for (int i = 0; i < active_slots_; ++i) {
        if (slot_in_use_[static_cast<size_t>(i)] == 0U) {
            slot_in_use_[static_cast<size_t>(i)] = 1U;
            ++in_use_slots_;
            return VmmOutcome<int>::success(i);
        }
    }
    return VmmOutcome<int>::failure(WARP_REFUSED_CAPACITY, "no free active GDN slot");
}

warp_status_t GdnStatePool::release_slot(int slot_id) noexcept {
    const NoexceptMutexLock lock(mu_);
    if (const warp_status_t ready = check_ready_locked(); ready != WARP_OK) {
        return ready;
    }
    if (slot_id < 0 || slot_id >= active_slots_ ||
        slot_in_use_[static_cast<size_t>(slot_id)] == 0U) {
        return WARP_ERR_INVALID_ARG;
    }
    slot_in_use_[static_cast<size_t>(slot_id)] = 0U;
    --in_use_slots_;
    return WARP_OK;
}

warp_status_t GdnStatePool::resize_slots(int new_active_slots) {
    const NoexceptMutexLock resize_lock(resize_mu_);

    int old_active = 0;
    size_t slot_pages = 0U;
    {
        const NoexceptMutexLock meta_lock(mu_);
        if (const warp_status_t ready = check_ready_locked(); ready != WARP_OK) {
            return ready;
        }
        if (new_active_slots < 0 || new_active_slots > max_slots_) {
            return WARP_ERR_INVALID_ARG;
        }
        if (new_active_slots == active_slots_) {
            return WARP_OK;
        }

        old_active = active_slots_;
        slot_pages = slot_pages_;
        if (new_active_slots < old_active) {
            for (int s = new_active_slots; s < old_active; ++s) {
                if (slot_in_use_[static_cast<size_t>(s)] != 0U) {
                    return WARP_REFUSED_CAPACITY;
                }
            }
            // Withdraw retiring slots from acquire/VA lookup before releasing mu_ to quiesce.
            active_slots_ = new_active_slots;
        }
    }

    if (new_active_slots > old_active) {
        const size_t start_page = (size_t{1} + static_cast<size_t>(old_active)) * slot_pages;
        const size_t page_count = static_cast<size_t>(new_active_slots - old_active) * slot_pages;
        const warp_status_t st = arena_.map_range(start_page, page_count);
        const NoexceptMutexLock meta_lock(mu_);
        sync_arena_snapshot_locked();
        if (st == WARP_OK) {
            active_slots_ = new_active_slots;
        }
        return st;
    }

    // Unmap tail-first (highest slot and page descending) under one quiesce without holding mu_.
    const size_t first_page = (size_t{1} + static_cast<size_t>(new_active_slots)) * slot_pages;
    const size_t last_page = (size_t{1} + static_cast<size_t>(old_active)) * slot_pages;
    std::vector<size_t> desc_pages;
    desc_pages.reserve(last_page - first_page);
    for (size_t p = last_page; p-- > first_page;) {
        desc_pages.push_back(p);
    }

    const warp_status_t st = arena_.unmap_pages(desc_pages);
    int final_active = new_active_slots;
    warp_status_t fault_status = WARP_OK;
    if (st != WARP_OK) {
        final_active = old_active;
        for (int s = old_active - 1; s >= new_active_slots; --s) {
            const size_t slot_first = (size_t{1} + static_cast<size_t>(s)) * slot_pages;
            size_t unmapped_count = 0U;
            for (size_t off = 0U; off < slot_pages; ++off) {
                if (!arena_.is_page_mapped(slot_first + off)) {
                    ++unmapped_count;
                }
            }
            if (unmapped_count == slot_pages) {
                final_active = s;
                continue;
            }
            if (unmapped_count > 0U && !arena_.is_poisoned()) {
                const size_t rollback_start = slot_first + (slot_pages - unmapped_count);
                if (arena_.map_range(rollback_start, unmapped_count) != WARP_OK) {
                    fault_status = st;
                }
            }
            break;
        }
    }

    const NoexceptMutexLock meta_lock(mu_);
    sync_arena_snapshot_locked();
    active_slots_ = final_active;
    if (fault_status != WARP_OK) {
        pool_fault_status_ = fault_status;
    }
    return st;
}

VmmOutcome<VmmDevicePtr> GdnStatePool::slot_state_va(int slot_id, int layer_idx) const noexcept {
    const NoexceptMutexLock lock(mu_);
    if (const warp_status_t ready = check_ready_locked(); ready != WARP_OK) {
        return va_error(ready);
    }
    if (slot_id < 0 || slot_id >= active_slots_ || layer_idx < 0 || layer_idx >= n_layers_) {
        return va_error(WARP_ERR_INVALID_ARG);
    }
    const VmmDevicePtr base = slot_base_va_locked(slot_id);
    return va_ok(base + (static_cast<uint64_t>(layer_idx) * geom_.slot_bytes_per_layer));
}

VmmOutcome<VmmDevicePtr> GdnStatePool::slot_conv_va(int slot_id, int layer_idx) const noexcept {
    const NoexceptMutexLock lock(mu_);
    if (const warp_status_t ready = check_ready_locked(); ready != WARP_OK) {
        return va_error(ready);
    }
    if (slot_id < 0 || slot_id >= active_slots_ || layer_idx < 0 || layer_idx >= n_layers_) {
        return va_error(WARP_ERR_INVALID_ARG);
    }
    const VmmDevicePtr base = slot_base_va_locked(slot_id);
    return va_ok(base + (static_cast<uint64_t>(layer_idx) * geom_.slot_bytes_per_layer) +
                 geom_.conv_offset_in_layer_bytes);
}

VmmOutcome<VmmDevicePtr> GdnStatePool::deferral_state_va(int layer_idx) const noexcept {
    const NoexceptMutexLock lock(mu_);
    if (const warp_status_t ready = check_ready_locked(); ready != WARP_OK) {
        return va_error(ready);
    }
    if (layer_idx < 0 || layer_idx >= n_layers_) {
        return va_error(WARP_ERR_INVALID_ARG);
    }
    return va_ok(base_va_ + (static_cast<uint64_t>(layer_idx) * geom_.slot_bytes_per_layer));
}

VmmOutcome<VmmDevicePtr> GdnStatePool::deferral_conv_va(int layer_idx) const noexcept {
    const NoexceptMutexLock lock(mu_);
    if (const warp_status_t ready = check_ready_locked(); ready != WARP_OK) {
        return va_error(ready);
    }
    if (layer_idx < 0 || layer_idx >= n_layers_) {
        return va_error(WARP_ERR_INVALID_ARG);
    }
    return va_ok(base_va_ + (static_cast<uint64_t>(layer_idx) * geom_.slot_bytes_per_layer) +
                 geom_.conv_offset_in_layer_bytes);
}

VmmOutcome<VmmDevicePtr> GdnStatePool::commit_row_va(int slot_id, int step_idx,
                                                     int layer_idx) const noexcept {
    const NoexceptMutexLock lock(mu_);
    if (const warp_status_t ready = check_ready_locked(); ready != WARP_OK) {
        return va_error(ready);
    }
    if (max_spec_steps_ <= 0 || slot_id < 0 || slot_id >= max_slots_ || step_idx < 0 ||
        step_idx >= max_spec_steps_ || layer_idx < 0 || layer_idx >= n_layers_) {
        return va_error(WARP_ERR_INVALID_ARG);
    }
    const uint64_t slot_layer =
        (static_cast<uint64_t>(slot_id) * static_cast<uint64_t>(n_layers_)) +
        static_cast<uint64_t>(layer_idx);
    const uint64_t row_idx =
        (slot_layer * static_cast<uint64_t>(max_spec_steps_)) + static_cast<uint64_t>(step_idx);
    const VmmDevicePtr commit_base = page_va_locked(commit_start_page_);
    return va_ok(commit_base + (row_idx * geom_.commit_row_bytes_per_layer));
}

VmmDevicePtr GdnStatePool::deferral_base_va() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return base_va_;
}

VmmDevicePtr GdnStatePool::slot_base_va(int slot_id) const noexcept {
    const NoexceptMutexLock lock(mu_);
    return slot_base_va_locked(slot_id);
}

VmmDevicePtr GdnStatePool::commit_base_va() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return (base_va_ != 0ULL && commit_pages_ > 0U) ? page_va_locked(commit_start_page_) : 0ULL;
}

VmmDevicePtr GdnStatePool::guard_page_va() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return (base_va_ != 0ULL) ? page_va_locked(usable_pages_) : 0ULL;
}

int GdnStatePool::active_slots() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return active_slots_;
}

int GdnStatePool::in_use_slots() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return in_use_slots_;
}

int GdnStatePool::max_slots() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return max_slots_;
}

int GdnStatePool::n_layers() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return n_layers_;
}

int GdnStatePool::max_spec_steps() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return max_spec_steps_;
}

uint64_t GdnStatePool::slot_bytes() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return slot_bytes_;
}

size_t GdnStatePool::slot_pages() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return slot_pages_;
}

size_t GdnStatePool::commit_pages() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return commit_pages_;
}

size_t GdnStatePool::mapped_pages() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return mapped_pages_;
}

uint64_t GdnStatePool::vram_bytes() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return static_cast<uint64_t>(mapped_pages_) * kVmmPageBytes;
}

bool GdnStatePool::valid() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return base_va_ != 0ULL;
}

bool GdnStatePool::is_poisoned() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return arena_poisoned_ || pool_fault_status_ != WARP_OK;
}

warp_status_t GdnStatePool::poison_status() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return arena_poisoned_ ? arena_poison_status_ : pool_fault_status_;
}

GdnConfig GdnStatePool::config() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return layer_cfg_;
}

GdnLayerGeometry GdnStatePool::geometry() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return geom_;
}

} // namespace warp::gdn
