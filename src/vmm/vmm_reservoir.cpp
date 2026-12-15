#include "warp/vmm_reservoir.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <pthread.h>
#include <utility>
#include <vector>

namespace warp {

namespace {

static_assert(sizeof(size_t) == sizeof(uint64_t), "Warp targets Linux x86-64 exclusively");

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

class PhysHandleGuard {
  public:
    PhysHandleGuard(const VmmDriverOps& ops, VmmPhysHandle handle) noexcept
        : ops_(ops), handle_(handle) {}
    ~PhysHandleGuard() noexcept {
        if (handle_ != 0ULL) {
            (void)ops_.mem_release(ops_.ctx, handle_);
        }
    }

    PhysHandleGuard(const PhysHandleGuard&) = delete;
    PhysHandleGuard& operator=(const PhysHandleGuard&) = delete;
    PhysHandleGuard(PhysHandleGuard&&) = delete;
    PhysHandleGuard& operator=(PhysHandleGuard&&) = delete;

    void dismiss() noexcept { handle_ = 0ULL; }

  private:
    const VmmDriverOps& ops_;
    VmmPhysHandle handle_;
};

[[nodiscard]] warp_status_t check_live_headroom(const VmmDriverOps& ops,
                                                uint64_t desktop_reserve_bytes,
                                                uint64_t pinned_mmu_bytes) noexcept {
    uint64_t free_bytes = 0ULL;
    uint64_t total_bytes = 0ULL;
    if (const warp_status_t st =
            ops.mem_get_info(ops.ctx, ops.device_index, &free_bytes, &total_bytes);
        st != WARP_OK) {
        return st;
    }

    uint64_t required_free = 0ULL;
    if (!checked_add_u64(kVmmPageBytes, desktop_reserve_bytes, required_free) ||
        !checked_add_u64(required_free, pinned_mmu_bytes, required_free)) {
        return WARP_REFUSED_CAPACITY;
    }
    if (free_bytes < required_free) {
        return WARP_REFUSED_CAPACITY;
    }
    return WARP_OK;
}

[[nodiscard]] warp_status_t initialize_zero_page(const VmmDriverOps& ops, VmmPhysHandle zero_handle,
                                                 VmmStreamHandle init_stream) noexcept {
    VmmDevicePtr temp_va = 0ULL;
    if (const warp_status_t st =
            ops.mem_address_reserve(ops.ctx, kVmmPageBytes, kVmmPageBytes, &temp_va);
        st != WARP_OK) {
        return st;
    }
    if (temp_va == 0ULL || (temp_va % kVmmPageBytes) != 0ULL) {
        if (temp_va != 0ULL) {
            (void)ops.mem_address_free(ops.ctx, temp_va, kVmmPageBytes);
        }
        return WARP_ERR_INTERNAL;
    }

    if (const warp_status_t st = ops.mem_map(ops.ctx, temp_va, kVmmPageBytes, 0U, zero_handle);
        st != WARP_OK) {
        (void)ops.mem_address_free(ops.ctx, temp_va, kVmmPageBytes);
        return st;
    }

    warp_status_t init_status = ops.mem_set_access(ops.ctx, ops.device_index, temp_va,
                                                   kVmmPageBytes, VmmAccessProt::ReadWrite);
    if (init_status == WARP_OK) {
        init_status = ops.mem_memset_async(ops.ctx, temp_va, 0, kVmmPageBytes, init_stream);
    }
    if (init_status == WARP_OK) {
        // Mandatory explicit sync before unmapping/freeing temp VA to guarantee cross-alias
        // coherence for all subsequent PROT_READ aliases of zero_handle.
        init_status = ops.stream_synchronize(ops.ctx, init_stream);
    }

    const warp_status_t unmap_status = ops.mem_unmap(ops.ctx, temp_va, kVmmPageBytes);
    const warp_status_t free_status = ops.mem_address_free(ops.ctx, temp_va, kVmmPageBytes);

    if (init_status != WARP_OK) {
        return init_status;
    }
    if (unmap_status != WARP_OK) {
        return unmap_status;
    }
    return free_status;
}

} // namespace

// ---- Overflow-checked arithmetic and granularity helpers ----

bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a > std::numeric_limits<uint64_t>::max() - b) {
        return false;
    }
    out = a + b;
    return true;
}

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a == 0ULL || b == 0ULL) {
        out = 0ULL;
        return true;
    }
    if (a > std::numeric_limits<uint64_t>::max() / b) {
        return false;
    }
    out = a * b;
    return true;
}

bool is_valid_vmm_granularity(size_t granularity_bytes) noexcept {
    return granularity_bytes > 0U && granularity_bytes <= kVmmPageBytes &&
           (kVmmPageBytes % granularity_bytes) == 0ULL;
}

VmmOutcome<uint64_t> round_up_vmm_size(uint64_t requested_bytes,
                                       uint64_t granularity_bytes) noexcept {
    if (granularity_bytes == 0ULL) {
        return VmmOutcome<uint64_t>{
            .value = std::nullopt,
            .status = WARP_ERR_INVALID_ARG,
            .error = {},
        };
    }
    if (requested_bytes == 0ULL) {
        return VmmOutcome<uint64_t>{.value = 0ULL, .status = WARP_OK, .error = {}};
    }
    const uint64_t rem = requested_bytes % granularity_bytes;
    if (rem == 0ULL) {
        return VmmOutcome<uint64_t>{.value = requested_bytes, .status = WARP_OK, .error = {}};
    }
    uint64_t rounded = 0ULL;
    if (!checked_add_u64(requested_bytes, granularity_bytes - rem, rounded)) {
        return VmmOutcome<uint64_t>{
            .value = std::nullopt,
            .status = WARP_ERR_INVALID_ARG,
            .error = {},
        };
    }
    return VmmOutcome<uint64_t>{.value = rounded, .status = WARP_OK, .error = {}};
}

uint64_t default_reservoir_max_pages(const TierBudget& budget) noexcept {
    return (budget.va_scratch_bytes / kVmmPageBytes) +
           (align_down_u64(budget.vram_budget_for_arenas_bytes, kVmmPageBytes) / kVmmPageBytes);
}

// ---- VmmDriverOps ----

bool VmmDriverOps::valid() const noexcept {
    return device_index >= 0 && query_vmm_support != nullptr &&
           get_allocation_granularity != nullptr && mem_get_info != nullptr &&
           mem_create != nullptr && mem_release != nullptr && mem_address_reserve != nullptr &&
           mem_address_free != nullptr && mem_map != nullptr && mem_unmap != nullptr &&
           mem_set_access != nullptr && mem_get_access != nullptr && mem_memset_async != nullptr &&
           mem_memcpy_h2d_async != nullptr && stream_synchronize != nullptr;
}

// ---- CudaGraphsPoolBudget ----

CudaGraphsPoolBudget::CudaGraphsPoolBudget(uint64_t capacity_bytes) noexcept
    : capacity_bytes_(capacity_bytes) {}

CudaGraphsPoolBudget CudaGraphsPoolBudget::from_tier_budget(const TierBudget& budget) noexcept {
    return CudaGraphsPoolBudget(budget.cuda_graphs_pool_bytes);
}

warp_status_t CudaGraphsPoolBudget::try_reserve(uint64_t bytes) noexcept {
    if (bytes == 0ULL) {
        return WARP_ERR_INVALID_ARG;
    }
    const NoexceptMutexLock lock(mu_);
    uint64_t next_reserved = 0ULL;
    if (!checked_add_u64(reserved_bytes_, bytes, next_reserved) ||
        next_reserved > capacity_bytes_) {
        return WARP_REFUSED_CAPACITY;
    }
    reserved_bytes_ = next_reserved;
    peak_reserved_bytes_ = std::max(peak_reserved_bytes_, reserved_bytes_);
    return WARP_OK;
}

warp_status_t CudaGraphsPoolBudget::release(uint64_t bytes) noexcept {
    if (bytes == 0ULL) {
        return WARP_ERR_INVALID_ARG;
    }
    const NoexceptMutexLock lock(mu_);
    if (bytes > reserved_bytes_) {
        return WARP_ERR_INVALID_ARG;
    }
    reserved_bytes_ -= bytes;
    return WARP_OK;
}

uint64_t CudaGraphsPoolBudget::capacity_bytes() const noexcept {
    return capacity_bytes_;
}

uint64_t CudaGraphsPoolBudget::reserved_bytes() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return reserved_bytes_;
}

uint64_t CudaGraphsPoolBudget::available_bytes() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return sat_sub_u64(capacity_bytes_, reserved_bytes_);
}

uint64_t CudaGraphsPoolBudget::peak_reserved_bytes() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return peak_reserved_bytes_;
}

uint64_t CudaGraphsPoolBudget::estimated_remaining_graphs() const noexcept {
    return available_bytes() / kEstimatedBytesPerGraph;
}

// ---- StreamQuiescer ----

StreamQuiescer::StreamQuiescer(const VmmDriverOps& ops) noexcept : ops_(ops) {}

warp_status_t StreamQuiescer::register_stream(VmmStreamHandle stream) {
    const std::scoped_lock lock(streams_mu_);
    if (std::ranges::find(streams_, stream) != streams_.end()) {
        return WARP_ERR_INVALID_ARG;
    }
    streams_.push_back(stream);
    return WARP_OK;
}

warp_status_t StreamQuiescer::unregister_stream(VmmStreamHandle stream) noexcept {
    const NoexceptMutexLock lock(streams_mu_);
    const auto it = std::ranges::find(streams_, stream);
    if (it == streams_.end()) {
        return WARP_ERR_INVALID_ARG;
    }
    std::move(it + 1, streams_.end(), it);
    streams_.pop_back();
    return WARP_OK;
}

size_t StreamQuiescer::registered_stream_count() const noexcept {
    const NoexceptMutexLock lock(streams_mu_);
    return streams_.size();
}

StreamQuiescer::ExecutionGuard StreamQuiescer::acquire_execution_guard() const {
    return ExecutionGuard(gate_mu_);
}

warp_status_t StreamQuiescer::sync_registered_streams_locked() const noexcept {
    if (ops_.stream_synchronize == nullptr) {
        return WARP_ERR_INTERNAL;
    }
    for (VmmStreamHandle stream : streams_) {
        if (const warp_status_t st = ops_.stream_synchronize(ops_.ctx, stream); st != WARP_OK) {
            return st;
        }
    }
    return WARP_OK;
}

// ---- PhysicalPageReservoir::HandleSet ----

size_t PhysicalPageReservoir::HandleSet::hash_slot(VmmPhysHandle handle, size_t mask) noexcept {
    uint64_t h = handle * 0x9E3779B97F4A7C15ULL;
    h ^= h >> 32U;
    return static_cast<size_t>(h) & mask;
}

void PhysicalPageReservoir::HandleSet::rehash(size_t new_capacity) {
    std::vector<VmmPhysHandle> next(new_capacity, 0ULL);
    const size_t mask = new_capacity - 1U;
    for (const VmmPhysHandle handle : slots_) {
        if (handle == 0ULL) {
            continue;
        }
        size_t idx = hash_slot(handle, mask);
        while (next[idx] != 0ULL) {
            idx = (idx + 1U) & mask;
        }
        next[idx] = handle;
    }
    slots_ = std::move(next);
}

void PhysicalPageReservoir::HandleSet::reserve(size_t min_elements) {
    if (min_elements <= (slots_.size() / 2U)) {
        return;
    }
    const size_t min_capacity = std::max<size_t>(16U, min_elements * 2U);
    rehash(std::bit_ceil(min_capacity));
}

bool PhysicalPageReservoir::HandleSet::insert_reserved(VmmPhysHandle handle) noexcept {
    if (handle == 0ULL || slots_.empty()) {
        return false;
    }
    const size_t mask = slots_.size() - 1U;
    size_t idx = hash_slot(handle, mask);
    while (slots_[idx] != 0ULL) {
        if (slots_[idx] == handle) {
            return false;
        }
        idx = (idx + 1U) & mask;
    }
    slots_[idx] = handle;
    ++count_;
    return true;
}

bool PhysicalPageReservoir::HandleSet::contains(VmmPhysHandle handle) const noexcept {
    if (handle == 0ULL || slots_.empty()) {
        return false;
    }
    const size_t mask = slots_.size() - 1U;
    size_t idx = hash_slot(handle, mask);
    while (slots_[idx] != 0ULL) {
        if (slots_[idx] == handle) {
            return true;
        }
        idx = (idx + 1U) & mask;
    }
    return false;
}

bool PhysicalPageReservoir::HandleSet::erase(VmmPhysHandle handle) noexcept {
    if (handle == 0ULL || slots_.empty()) {
        return false;
    }
    const size_t mask = slots_.size() - 1U;
    size_t hole = hash_slot(handle, mask);
    while (slots_[hole] != handle) {
        if (slots_[hole] == 0ULL) {
            return false;
        }
        hole = (hole + 1U) & mask;
    }

    // Backward-shift deletion preserves probe chains without tombstones.
    size_t cur = (hole + 1U) & mask;
    while (slots_[cur] != 0ULL) {
        if (const size_t ideal = hash_slot(slots_[cur], mask);
            ((cur - ideal) & mask) >= ((cur - hole) & mask)) {
            slots_[hole] = slots_[cur];
            hole = cur;
        }
        cur = (cur + 1U) & mask;
    }
    slots_[hole] = 0ULL;
    --count_;
    return true;
}

// ---- PhysicalPageReservoir ----

PhysicalPageReservoirConfig make_reservoir_config(const TierBudget& budget,
                                                  uint64_t desktop_reserve_bytes,
                                                  PinnedMmuBytesProvider pinned_mmu_provider,
                                                  VmmStreamHandle init_stream) {
    return PhysicalPageReservoirConfig{
        .max_pages = default_reservoir_max_pages(budget),
        .desktop_reserve_bytes = desktop_reserve_bytes,
        .pinned_mmu_vram_bytes_provider = std::move(pinned_mmu_provider),
        .init_stream = init_stream,
    };
}

PhysicalPageReservoir::PhysicalPageReservoir(PrivateTag, const VmmDriverOps& ops,
                                             PhysicalPageReservoirConfig config,
                                             size_t min_granularity_bytes,
                                             VmmPhysHandle zero_page_handle) noexcept
    : ops_(ops), desktop_reserve_bytes_(config.desktop_reserve_bytes),
      pinned_mmu_provider_(std::move(config.pinned_mmu_vram_bytes_provider)),
      min_granularity_bytes_(min_granularity_bytes), zero_page_handle_(zero_page_handle),
      max_pages_(config.max_pages) {}

PhysicalPageReservoir::~PhysicalPageReservoir() noexcept {
    for (const VmmPhysHandle handle : free_pool_) {
        (void)ops_.mem_release(ops_.ctx, handle);
    }
    free_pool_.clear();
    if (zero_page_handle_ != 0ULL) {
        (void)ops_.mem_release(ops_.ctx, zero_page_handle_);
        zero_page_handle_ = 0ULL;
    }
}

VmmOutcome<std::unique_ptr<PhysicalPageReservoir>>
PhysicalPageReservoir::create(const VmmDriverOps& ops, PhysicalPageReservoirConfig config) {
    if (!ops.valid()) {
        return VmmOutcome<std::unique_ptr<PhysicalPageReservoir>>::failure(
            WARP_ERR_INVALID_ARG, "VmmDriverOps table is incomplete or device_index < 0");
    }
    if (config.max_pages < 1ULL) {
        return VmmOutcome<std::unique_ptr<PhysicalPageReservoir>>::failure(
            WARP_REFUSED_CAPACITY,
            "PhysicalPageReservoir max_pages must be >= 1 for the Zero-Page");
    }

    bool supported = false;
    if (const warp_status_t st = ops.query_vmm_support(ops.ctx, ops.device_index, &supported);
        st != WARP_OK) {
        return VmmOutcome<std::unique_ptr<PhysicalPageReservoir>>::failure(
            st, "failed to query GPU VMM support");
    }
    if (!supported) {
        return VmmOutcome<std::unique_ptr<PhysicalPageReservoir>>::failure(
            WARP_ERR_UNSUPPORTED_GPU, "GPU does not support CUDA Virtual Memory Management");
    }

    size_t granularity = 0U;
    if (const warp_status_t st =
            ops.get_allocation_granularity(ops.ctx, ops.device_index, &granularity);
        st != WARP_OK) {
        return VmmOutcome<std::unique_ptr<PhysicalPageReservoir>>::failure(
            st, "failed to query VMM allocation granularity");
    }
    if (!is_valid_vmm_granularity(granularity)) {
        return VmmOutcome<std::unique_ptr<PhysicalPageReservoir>>::failure(
            WARP_ERR_UNSUPPORTED_GPU, "VMM allocation granularity does not divide 2 MiB");
    }

    if (const warp_status_t headroom = check_live_headroom(
            ops, config.desktop_reserve_bytes,
            config.pinned_mmu_vram_bytes_provider ? config.pinned_mmu_vram_bytes_provider() : 0ULL);
        headroom != WARP_OK) {
        return VmmOutcome<std::unique_ptr<PhysicalPageReservoir>>::failure(
            headroom, "insufficient live VRAM headroom for VMM Zero-Page");
    }

    VmmPhysHandle zero_handle = 0ULL;
    if (const warp_status_t st =
            ops.mem_create(ops.ctx, ops.device_index, kVmmPageBytes, &zero_handle);
        st != WARP_OK) {
        return VmmOutcome<std::unique_ptr<PhysicalPageReservoir>>::failure(
            st, "failed to allocate 2 MiB Zero-Page physical handle");
    }
    if (zero_handle == 0ULL) {
        return VmmOutcome<std::unique_ptr<PhysicalPageReservoir>>::failure(
            WARP_ERR_INTERNAL, "VMM driver returned null Zero-Page physical handle");
    }
    PhysHandleGuard zero_guard(ops, zero_handle);

    if (const warp_status_t init_st = initialize_zero_page(ops, zero_handle, config.init_stream);
        init_st != WARP_OK) {
        return VmmOutcome<std::unique_ptr<PhysicalPageReservoir>>::failure(
            init_st, "failed to zero-initialize 2 MiB VMM Zero-Page");
    }

    auto reservoir = std::make_unique<PhysicalPageReservoir>(PrivateTag{}, ops, std::move(config),
                                                             granularity, zero_handle);
    zero_guard.dismiss();
    return VmmOutcome<std::unique_ptr<PhysicalPageReservoir>>::success(std::move(reservoir));
}

warp_status_t PhysicalPageReservoir::check_live_headroom_locked() const {
    const uint64_t pinned_mmu_bytes = pinned_mmu_provider_ ? pinned_mmu_provider_() : 0ULL;
    return check_live_headroom(ops_, desktop_reserve_bytes_, pinned_mmu_bytes);
}

VmmOutcome<VmmPhysHandle> PhysicalPageReservoir::create_physical_page_locked() const {
    if (const warp_status_t headroom = check_live_headroom_locked(); headroom != WARP_OK) {
        return VmmOutcome<VmmPhysHandle>{.value = std::nullopt, .status = headroom, .error = {}};
    }

    VmmPhysHandle handle = 0ULL;
    if (const warp_status_t st =
            ops_.mem_create(ops_.ctx, ops_.device_index, kVmmPageBytes, &handle);
        st != WARP_OK) {
        return VmmOutcome<VmmPhysHandle>{.value = std::nullopt, .status = st, .error = {}};
    }
    if (handle == 0ULL || handle == zero_page_handle_) {
        return VmmOutcome<VmmPhysHandle>{
            .value = std::nullopt,
            .status = WARP_ERR_INTERNAL,
            .error = {},
        };
    }
    return VmmOutcome<VmmPhysHandle>{.value = handle, .status = WARP_OK, .error = {}};
}

VmmOutcome<VmmPhysHandle> PhysicalPageReservoir::acquire_page() {
    const std::scoped_lock lock(mu_);
    if (const uint64_t allocatable_cap = sat_sub_u64(max_pages_, 1ULL);
        static_cast<uint64_t>(in_use_handles_.size()) >= allocatable_cap) {
        return VmmOutcome<VmmPhysHandle>::failure(WARP_REFUSED_CAPACITY,
                                                  "PhysicalPageReservoir max_pages cap reached");
    }
    if (!free_pool_.empty()) {
        const VmmPhysHandle handle = free_pool_.back();
        free_pool_.pop_back();
        in_use_handles_.insert_reserved(handle);
        return VmmOutcome<VmmPhysHandle>::success(handle);
    }

    // Grow geometrically upfront so noexcept release_page() never needs to reallocate.
    const size_t needed = created_pages_ + 1U;
    if (free_pool_.capacity() < needed) {
        free_pool_.reserve(std::max(needed, free_pool_.capacity() * 2U));
    }
    in_use_handles_.reserve(needed);

    const auto created = create_physical_page_locked();
    if (!created.ok()) {
        return VmmOutcome<VmmPhysHandle>::failure(created.status,
                                                  "failed to create 2 MiB physical page");
    }

    const VmmPhysHandle handle = *created.value;
    in_use_handles_.insert_reserved(handle);
    ++created_pages_;
    return VmmOutcome<VmmPhysHandle>::success(handle);
}

warp_status_t PhysicalPageReservoir::release_page(VmmPhysHandle handle) noexcept {
    const NoexceptMutexLock lock(mu_);
    if (handle == 0ULL || handle == zero_page_handle_ || !in_use_handles_.erase(handle)) {
        return WARP_ERR_INVALID_ARG;
    }
    free_pool_.push_back(handle);
    return WARP_OK;
}

warp_status_t PhysicalPageReservoir::reserve_pages(size_t target_created_pages) {
    const std::scoped_lock lock(mu_);
    if (const uint64_t allocatable_cap = sat_sub_u64(max_pages_, 1ULL);
        static_cast<uint64_t>(target_created_pages) > allocatable_cap) {
        return WARP_REFUSED_CAPACITY;
    }
    if (created_pages_ >= target_created_pages) {
        return WARP_OK;
    }

    free_pool_.reserve(target_created_pages);
    in_use_handles_.reserve(target_created_pages);
    while (created_pages_ < target_created_pages) {
        const auto created = create_physical_page_locked();
        if (!created.ok()) {
            return created.status;
        }
        free_pool_.push_back(*created.value);
        ++created_pages_;
    }
    return WARP_OK;
}

void PhysicalPageReservoir::set_max_pages(uint64_t max_pages) noexcept {
    const NoexceptMutexLock lock(mu_);
    max_pages_ = max_pages;
}

warp_status_t PhysicalPageReservoir::trim_free_pool(size_t max_free_pages) noexcept {
    const NoexceptMutexLock lock(mu_);
    if (free_pool_.size() <= max_free_pages) {
        return WARP_OK;
    }

    // Release the coldest idle pages from index 0 forward, keeping the TLB-warmest LIFO top.
    const size_t target_release = free_pool_.size() - max_free_pages;
    size_t released_count = 0U;
    warp_status_t fail_status = WARP_OK;
    for (; released_count < target_release; ++released_count) {
        if (const warp_status_t st = ops_.mem_release(ops_.ctx, free_pool_[released_count]);
            st != WARP_OK) {
            fail_status = st;
            break;
        }
    }

    if (released_count > 0U) {
        const auto first_kept = free_pool_.begin() + static_cast<std::ptrdiff_t>(released_count);
        std::move(first_kept, free_pool_.end(), free_pool_.begin());
        for (size_t i = 0U; i < released_count; ++i) {
            free_pool_.pop_back();
        }
        created_pages_ -= released_count;
    }
    return fail_status;
}

uint64_t PhysicalPageReservoir::max_pages() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return max_pages_;
}

size_t PhysicalPageReservoir::created_pages() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return created_pages_;
}

size_t PhysicalPageReservoir::free_pool_pages() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return free_pool_.size();
}

size_t PhysicalPageReservoir::in_use_pages() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return in_use_handles_.size();
}

} // namespace warp
