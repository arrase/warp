#include "warp/ple/ple_host.hpp"

#include "warp/noexcept_mutex_lock.hpp"

#include <cstring>
#include <new>
#include <utility>
#include <vector>

namespace warp::ple {
namespace {

constexpr uint32_t kInitialLruOrderWay8 = 0x76543210U;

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
    std::vector<uint8_t>{}.swap(payload_);
    std::vector<uint64_t>{}.swap(tags_);
    std::vector<uint32_t>{}.swap(lru_order_);
    capacity_rows_ = 0U;
    num_sets_ = 0U;
    set_mask_ = 0U;
    total_ram_bytes_ = 0ULL;
    hits_.store(0ULL);
    misses_.store(0ULL);
    insertions_.store(0ULL);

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

    try {
        std::vector<uint8_t> new_payload(payload_bytes, 0U);
        std::vector<uint64_t> new_tags(cache_rows, kEmptyTag);
        std::vector<uint32_t> new_lru(num_sets, kInitialLruOrderWay8);

        payload_ = std::move(new_payload);
        tags_ = std::move(new_tags);
        lru_order_ = std::move(new_lru);
    } catch (const std::bad_alloc&) {
        return WARP_ERR_OUT_OF_MEMORY;
    }
    capacity_rows_ = cache_rows;
    num_sets_ = num_sets;
    set_mask_ = num_sets - 1U;
    total_ram_bytes_ = total_bytes;
    return WARP_OK;
}

void PleRowCache::clear_stripe(size_t stripe) noexcept {
    const NoexceptMutexLock lock(stripes_[stripe].mu);
    for (auto set = static_cast<uint32_t>(stripe); set < num_sets_;
         set += static_cast<uint32_t>(kStripeCount)) {
        const size_t base = static_cast<size_t>(set) * static_cast<size_t>(kPleRowCacheWays);
        for (uint32_t w = 0U; w < kPleRowCacheWays; ++w) {
            tags_[base + w] = kEmptyTag;
        }
        lru_order_[set] = kInitialLruOrderWay8;
    }
}

void PleRowCache::clear() noexcept {
    if (capacity_rows_ != 0U) {
        for (size_t stripe = 0U; stripe < kStripeCount; ++stripe) {
            clear_stripe(stripe);
        }
    }
    hits_.store(0ULL);
    misses_.store(0ULL);
    insertions_.store(0ULL);
}

uint32_t PleRowCache::set_index_for(uint64_t row_id) const noexcept {
    if (num_sets_ == 0U) {
        return 0U;
    }
    const uint64_t mixed = (row_id ^ (row_id >> 20U)) * kPleSplitMixGamma;
    return static_cast<uint32_t>(mixed >> 32U) & set_mask_;
}

bool PleRowCache::lookup(uint64_t row_id, std::span<uint8_t, kPleRowBytes> out_row) noexcept {
    if (capacity_rows_ == 0U || row_id == kEmptyTag) {
        misses_.fetch_add(1ULL);
        return false;
    }

    const uint32_t set_idx = set_index_for(row_id);
    const NoexceptMutexLock lock(stripes_[set_idx & (kStripeCount - 1U)].mu);
    const size_t base = static_cast<size_t>(set_idx) * static_cast<size_t>(kPleRowCacheWays);

    for (uint32_t w = 0U; w < kPleRowCacheWays; ++w) {
        if (tags_[base + w] == row_id) {
            const uint8_t* const src = payload_.data() + ((base + w) * kPleRowBytes);
            std::memcpy(out_row.data(), src, kPleRowBytes);
            lru_order_[set_idx] = promote_mru(lru_order_[set_idx], w);
            hits_.fetch_add(1ULL);
            return true;
        }
    }

    misses_.fetch_add(1ULL);
    return false;
}

void PleRowCache::insert(uint64_t row_id, std::span<const uint8_t, kPleRowBytes> row) noexcept {
    if (capacity_rows_ == 0U || row_id == kEmptyTag) {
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
    uint8_t* const dst = payload_.data() + ((base + target_way) * kPleRowBytes);
    std::memcpy(dst, row.data(), kPleRowBytes);
    insertions_.fetch_add(1ULL);
}

PleRowCacheStats PleRowCache::stats() const noexcept {
    return PleRowCacheStats{
        .hits = hits_.load(),
        .misses = misses_.load(),
        .insertions = insertions_.load(),
    };
}

} // namespace warp::ple
