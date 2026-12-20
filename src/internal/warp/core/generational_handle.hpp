#pragma once

#include "warp.h"

#include <atomic>
#include <cstdint>

namespace warp::core {

inline constexpr uint32_t kHandleSlotBits = 24U;
inline constexpr uint32_t kHandleClassBits = 8U;
inline constexpr uint32_t kHandleSlotMask = (1U << kHandleSlotBits) - 1U;
inline constexpr uint32_t kHandleClassMask = (1U << kHandleClassBits) - 1U;
inline constexpr uint32_t kHandleMaxSlotIndex = kHandleSlotMask;
inline constexpr uint64_t kInvalidHandle = 0ULL;

struct DecodedHandle {
    uint32_t generation = 0U;
    uint8_t class_id = 0U;
    uint32_t slot_index = 0U;
};

[[nodiscard]] constexpr bool is_active_generation(uint32_t generation) noexcept {
    return (generation & 1U) == 1U;
}

[[nodiscard]] constexpr bool is_vacant_generation(uint32_t generation) noexcept {
    return (generation & 1U) == 0U;
}

// Advances a slot generation to the next active (odd) generation, wrapping 0xFFFFFFFFU -> 1U.
[[nodiscard]] constexpr uint32_t next_odd_generation(uint32_t current) noexcept {
    return is_vacant_generation(current) ? static_cast<uint32_t>(current + 1U)
                                         : static_cast<uint32_t>(current + 2U);
}

// Advances a slot generation to the next vacant (even) generation, skipping 0 (wraps to 2U).
[[nodiscard]] constexpr uint32_t next_even_generation(uint32_t current) noexcept {
    const uint32_t next = is_active_generation(current) ? static_cast<uint32_t>(current + 1U)
                                                        : static_cast<uint32_t>(current + 2U);
    return (next == 0U) ? 2U : next;
}

[[nodiscard]] constexpr uint64_t encode_handle(uint32_t generation, uint8_t class_id,
                                               uint32_t slot_index) noexcept {
    if (generation == 0U || slot_index > kHandleMaxSlotIndex) {
        return kInvalidHandle;
    }
    return (static_cast<uint64_t>(generation) << (kHandleSlotBits + kHandleClassBits)) |
           (static_cast<uint64_t>(class_id) << kHandleSlotBits) | static_cast<uint64_t>(slot_index);
}

[[nodiscard]] constexpr DecodedHandle decode_handle(uint64_t handle) noexcept {
    return DecodedHandle{
        .generation = static_cast<uint32_t>(handle >> (kHandleSlotBits + kHandleClassBits)),
        .class_id = static_cast<uint8_t>((handle >> kHandleSlotBits) & kHandleClassMask),
        .slot_index = static_cast<uint32_t>(handle & kHandleSlotMask),
    };
}

[[nodiscard]] constexpr bool is_valid_active_handle(uint64_t handle) noexcept {
    if (handle == kInvalidHandle) {
        return false;
    }
    return is_active_generation(decode_handle(handle).generation);
}

[[nodiscard]] constexpr warp_status_t decode_and_validate_handle(uint64_t handle,
                                                                 uint8_t expected_class_id,
                                                                 uint32_t capacity,
                                                                 DecodedHandle& out) noexcept {
    if (handle == kInvalidHandle) {
        return WARP_ERR_INVALID_HANDLE;
    }
    const DecodedHandle decoded = decode_handle(handle);
    if (!is_active_generation(decoded.generation) || decoded.class_id != expected_class_id ||
        decoded.slot_index >= capacity) {
        return WARP_ERR_INVALID_HANDLE;
    }
    out = decoded;
    return WARP_OK;
}

[[nodiscard]] inline warp_status_t release_slot_generation(uint32_t& slot_generation,
                                                           uint32_t handle_generation) noexcept {
    if (!is_active_generation(handle_generation) || !is_active_generation(slot_generation) ||
        slot_generation != handle_generation) {
        return WARP_ERR_INVALID_HANDLE;
    }
    slot_generation = next_even_generation(slot_generation);
    return WARP_OK;
}

[[nodiscard]] inline warp_status_t
release_atomic_slot_generation(std::atomic<uint32_t>& slot_generation,
                               uint32_t handle_generation) noexcept {
    if (!is_active_generation(handle_generation)) {
        return WARP_ERR_INVALID_HANDLE;
    }
    uint32_t expected = handle_generation;
    const uint32_t next_gen = next_even_generation(handle_generation);
    if (!slot_generation.compare_exchange_strong(expected, next_gen, std::memory_order_acq_rel,
                                                 std::memory_order_acquire)) {
        return WARP_ERR_INVALID_HANDLE;
    }
    return WARP_OK;
}

} // namespace warp::core
