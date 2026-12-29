#include "warp/ple/ple_host.hpp"

#include "warp/noexcept_mutex_lock.hpp"

#include <cstdlib>
#include <cstring>

namespace warp::ple {
namespace {

constexpr uint32_t kInitialLruOrderWay8 = 0x76543210U;

[[nodiscard]] void* alloc_aligned_4k(size_t bytes) noexcept {
    void* ptr = nullptr;
    if (::posix_memalign(&ptr, kPlePageBytes, bytes) != 0) {
        return nullptr;
    }
    return ptr;
}

[[nodiscard]] constexpr uint32_t promote_mru(uint32_t order, uint32_t way) noexcept {
    for (uint32_t pos = 0U; pos < kPleRowCacheWays; ++pos) {
        if (((order >> (4U * pos)) & 0xFU) == way) {
            if (pos == 0U) {
                return order;
            }
            const uint64_t low_mask = (uint64_t{1ULL} << (4U * pos)) - 1ULL;
            const uint64_t high_mask = ~((uint64_t{1ULL} << (4U * (pos + 1U))) - 1ULL);
            const uint64_t kept_high = static_cast<uint64_t>(order) & high_mask;
            const uint64_t shifted_low = (static_cast<uint64_t>(order) & low_mask) << 4U;
            return static_cast<uint32_t>(kept_high | shifted_low | static_cast<uint64_t>(way));
        }
    }
    return order;
}

[[nodiscard]] constexpr uint32_t lru_victim_way(uint32_t order) noexcept {
    return (order >> (4U * (kPleRowCacheWays - 1U))) & 0xFU;
}

} // namespace

warp_status_t PleRowCache::init(uint32_t cache_rows) {
    payload_.reset();
    tags_.reset();
    lru_order_.reset();
    capacity_rows_ = 0U;
    num_sets_ = 0U;
    set_mask_ = 0U;
    total_ram_bytes_ = 0ULL;
    hits_.store(0ULL, std::memory_order_relaxed);
    misses_.store(0ULL, std::memory_order_relaxed);
    insertions_.store(0ULL, std::memory_order_relaxed);

    if (cache_rows == 0U) {
        return WARP_OK;
    }

    const uint64_t total_bytes = compute_ple_row_cache_bytes(cache_rows);
    if (total_bytes == 0ULL) {
        return WARP_ERR_INVALID_ARG;
    }

    const uint32_t num_sets = cache_rows / kPleRowCacheWays;
    const size_t payload_bytes =
        static_cast<size_t>(cache_rows) * static_cast<size_t>(kPleRowBytes);
    const size_t tag_bytes = static_cast<size_t>(cache_rows) * sizeof(uint64_t);
    const size_t lru_bytes = static_cast<size_t>(num_sets) * sizeof(uint32_t);

    auto* raw_payload = static_cast<uint8_t*>(alloc_aligned_4k(payload_bytes));
    if (raw_payload == nullptr) {
        return WARP_ERR_OUT_OF_MEMORY;
    }
    std::unique_ptr<uint8_t[], FreeDeleter> payload_guard(raw_payload);

    auto* raw_tags = static_cast<uint64_t*>(alloc_aligned_4k(tag_bytes));
    if (raw_tags == nullptr) {
        return WARP_ERR_OUT_OF_MEMORY;
    }
    std::unique_ptr<uint64_t[], FreeDeleter> tags_guard(raw_tags);
    for (uint32_t i = 0U; i < cache_rows; ++i) {
        raw_tags[i] = kEmptyTag;
    }

    auto* raw_lru = static_cast<uint32_t*>(alloc_aligned_4k(lru_bytes));
    if (raw_lru == nullptr) {
        return WARP_ERR_OUT_OF_MEMORY;
    }
    std::unique_ptr<uint32_t[], FreeDeleter> lru_guard(raw_lru);
    for (uint32_t s = 0U; s < num_sets; ++s) {
        raw_lru[s] = kInitialLruOrderWay8;
    }

    payload_ = std::move(payload_guard);
    tags_ = std::move(tags_guard);
    lru_order_ = std::move(lru_guard);
    capacity_rows_ = cache_rows;
    num_sets_ = num_sets;
    set_mask_ = num_sets - 1U;
    total_ram_bytes_ = total_bytes;
    return WARP_OK;
}

void PleRowCache::clear() noexcept {
    if (capacity_rows_ != 0U) {
        for (size_t stripe = 0U; stripe < kStripeCount; ++stripe) {
            const NoexceptMutexLock lock(stripes_[stripe].mu);
            for (auto set = static_cast<uint32_t>(stripe); set < num_sets_;
                 set += static_cast<uint32_t>(kStripeCount)) {
                const size_t base =
                    static_cast<size_t>(set) * static_cast<size_t>(kPleRowCacheWays);
                for (uint32_t w = 0U; w < kPleRowCacheWays; ++w) {
                    tags_[base + w] = kEmptyTag;
                }
                lru_order_[set] = kInitialLruOrderWay8;
            }
        }
    }
    hits_.store(0ULL, std::memory_order_relaxed);
    misses_.store(0ULL, std::memory_order_relaxed);
    insertions_.store(0ULL, std::memory_order_relaxed);
}

uint32_t PleRowCache::set_index_for(uint64_t row_id) const noexcept {
    if (num_sets_ == 0U) {
        return 0U;
    }
    const uint64_t mixed = (row_id ^ (row_id >> 20U)) * kPleSplitMixGamma;
    return static_cast<uint32_t>(mixed >> 32U) & set_mask_;
}

bool PleRowCache::lookup(uint64_t row_id, uint8_t out_row[kPleRowBytes]) noexcept {
    if (capacity_rows_ == 0U || row_id == kEmptyTag || out_row == nullptr) {
        misses_.fetch_add(1ULL, std::memory_order_relaxed);
        return false;
    }

    const uint32_t set_idx = set_index_for(row_id);
    const NoexceptMutexLock lock(stripes_[set_idx & (kStripeCount - 1U)].mu);
    const size_t base = static_cast<size_t>(set_idx) * static_cast<size_t>(kPleRowCacheWays);

    for (uint32_t w = 0U; w < kPleRowCacheWays; ++w) {
        if (tags_[base + w] == row_id) {
            const uint8_t* const src = payload_.get() + ((base + w) * kPleRowBytes);
            std::memcpy(out_row, src, kPleRowBytes);
            lru_order_[set_idx] = promote_mru(lru_order_[set_idx], w);
            hits_.fetch_add(1ULL, std::memory_order_relaxed);
            return true;
        }
    }

    misses_.fetch_add(1ULL, std::memory_order_relaxed);
    return false;
}

void PleRowCache::insert(uint64_t row_id, const uint8_t row[kPleRowBytes]) noexcept {
    if (capacity_rows_ == 0U || row_id == kEmptyTag || row == nullptr) {
        return;
    }

    const uint32_t set_idx = set_index_for(row_id);
    const NoexceptMutexLock lock(stripes_[set_idx & (kStripeCount - 1U)].mu);
    const size_t base = static_cast<size_t>(set_idx) * static_cast<size_t>(kPleRowCacheWays);

    uint32_t target_way = 0U;
    bool found = false;
    uint32_t empty_way = kPleRowCacheWays;
    for (uint32_t w = 0U; w < kPleRowCacheWays; ++w) {
        const uint64_t tag = tags_[base + w];
        if (tag == row_id) {
            target_way = w;
            found = true;
            break;
        }
        if (tag == kEmptyTag && empty_way == kPleRowCacheWays) {
            empty_way = w;
        }
    }
    if (!found) {
        target_way =
            (empty_way < kPleRowCacheWays) ? empty_way : lru_victim_way(lru_order_[set_idx]);
    }
    lru_order_[set_idx] = promote_mru(lru_order_[set_idx], target_way);

    tags_[base + target_way] = row_id;
    uint8_t* const dst = payload_.get() + ((base + target_way) * kPleRowBytes);
    std::memcpy(dst, row, kPleRowBytes);
    insertions_.fetch_add(1ULL, std::memory_order_relaxed);
}

PleRowCacheStats PleRowCache::stats() const noexcept {
    return PleRowCacheStats{
        .hits = hits_.load(std::memory_order_relaxed),
        .misses = misses_.load(std::memory_order_relaxed),
        .insertions = insertions_.load(std::memory_order_relaxed),
    };
}

} // namespace warp::ple
