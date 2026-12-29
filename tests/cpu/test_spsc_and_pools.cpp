#include "warp.h"
#include "warp/core/control_channel.hpp"
#include "warp/core/eventfd_notifier.hpp"
#include "warp/core/generational_handle.hpp"
#include "warp/core/output_slab_pool.hpp"
#include "warp/core/spsc_ring.hpp"
#include "warp/core/staging_lease_pool.hpp"

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <future>
#include <memory>
#include <poll.h>
#include <span>
#include <stdexcept>
#include <thread>
#include <vector>

namespace warp::core {
namespace {

[[nodiscard]] warp_event_t make_test_event(uint64_t seq) noexcept {
    warp_event_t ev{};
    ev.request_id = seq + 1000ULL;
    ev.output_slab_handle = 0ULL;
    ev.output_slab_data = nullptr;
    ev.timestamp_ns = seq * 17ULL + 3ULL;
    ev.token_id = static_cast<int32_t>(seq % 50000ULL);
    ev.logprob = -0.25F * static_cast<float>(seq % 16ULL);
    ev.step_index = static_cast<uint32_t>(seq);
    ev.output_slab_bytes = 0U;
    ev.status = WARP_OK;
    ev.aux_u32 = static_cast<uint32_t>(seq ^ 0x5A5A5A5AU);
    ev.flags = WARP_EVENT_FLAG_NONE;
    ev.top_logprobs_count = 0U;
    ev.event_kind = WARP_EVENT_TOKEN;
    ev.output_slab_kind = WARP_SLAB_NONE;
    ev.reasoning_phase = WARP_PHASE_ANSWER;
    ev.finish_reason = WARP_FINISH_NONE;
    return ev;
}

void expect_event_matches(const warp_event_t& actual, uint64_t seq) {
    const warp_event_t expected = make_test_event(seq);
    EXPECT_EQ(actual.request_id, expected.request_id);
    EXPECT_EQ(actual.timestamp_ns, expected.timestamp_ns);
    EXPECT_EQ(actual.token_id, expected.token_id);
    EXPECT_FLOAT_EQ(actual.logprob, expected.logprob);
    EXPECT_EQ(actual.step_index, expected.step_index);
    EXPECT_EQ(actual.aux_u32, expected.aux_u32);
    EXPECT_EQ(actual.event_kind, expected.event_kind);
    EXPECT_EQ(actual.reasoning_phase, expected.reasoning_phase);
}

[[nodiscard]] uint64_t budget_for_pool_bytes(uint64_t pool_bytes) noexcept {
    const uint64_t mapped = align_up_u64(pool_bytes, kPageAlign4K);
    return mapped + pinned_driver_ram_overhead_bytes(mapped);
}

// ---- GenerationalHandle ----

TEST(GenerationalHandleTest, ZeroAndEvenHandlesRejected) {
    EXPECT_FALSE(is_valid_active_handle(kInvalidHandle));
    EXPECT_FALSE(is_valid_active_handle(0ULL));
    EXPECT_EQ(encode_handle(0U, 1U, 7U), kInvalidHandle);
    EXPECT_EQ(encode_handle(1U, 0U, kHandleMaxSlotIndex + 1U), kInvalidHandle);

    // Non-zero handle with generation == 0 or even generation must be rejected.
    const uint64_t gen0_forged = (static_cast<uint64_t>(2U) << kHandleSlotBits) | 5ULL;
    EXPECT_FALSE(is_valid_active_handle(gen0_forged));

    const uint64_t even_gen_handle = encode_handle(2U, 1U, 5U);
    EXPECT_FALSE(is_valid_active_handle(even_gen_handle));

    DecodedHandle decoded{};
    EXPECT_EQ(decode_and_validate_handle(kInvalidHandle, 1U, 64U, decoded),
              WARP_ERR_INVALID_HANDLE);
    EXPECT_EQ(decode_and_validate_handle(gen0_forged, 2U, 64U, decoded), WARP_ERR_INVALID_HANDLE);
    EXPECT_EQ(decode_and_validate_handle(even_gen_handle, 1U, 64U, decoded),
              WARP_ERR_INVALID_HANDLE);
}

TEST(GenerationalHandleTest, BitPackingRoundTripAndWraparoundSkipsZero) {
    const uint64_t h_max = encode_handle(0xFFFFFFFFU, 0xABU, kHandleMaxSlotIndex);
    EXPECT_TRUE(is_valid_active_handle(h_max));
    const DecodedHandle dec = decode_handle(h_max);
    EXPECT_EQ(dec.generation, 0xFFFFFFFFU);
    EXPECT_EQ(dec.class_id, 0xABU);
    EXPECT_EQ(dec.slot_index, kHandleMaxSlotIndex);

    // Odd/even parity progression and wraparound skipping 0.
    EXPECT_EQ(next_odd_generation(0U), 1U);
    EXPECT_EQ(next_even_generation(1U), 2U);
    EXPECT_EQ(next_odd_generation(2U), 3U);
    EXPECT_EQ(next_odd_generation(0xFFFFFFFEU), 0xFFFFFFFFU);
    EXPECT_EQ(next_even_generation(0xFFFFFFFFU), 2U);
    EXPECT_EQ(next_odd_generation(0xFFFFFFFFU), 1U);
    EXPECT_EQ(next_even_generation(0xFFFFFFFEU), 2U);

    // Slot release transitions odd -> even, wraps 0xFFFFFFFFU -> 2U, rejects double/ABA release.
    uint32_t slot_gen = 0xFFFFFFFEU;
    slot_gen = next_odd_generation(slot_gen);
    ASSERT_EQ(slot_gen, 0xFFFFFFFFU);
    EXPECT_EQ(release_slot_generation(slot_gen, 0xFFFFFFFFU), WARP_OK);
    EXPECT_EQ(slot_gen, 2U);
    EXPECT_EQ(release_slot_generation(slot_gen, 0xFFFFFFFFU), WARP_ERR_INVALID_HANDLE);

    std::atomic<uint32_t> atomic_gen{0U};
    atomic_gen.store(next_odd_generation(0U), std::memory_order_release);
    EXPECT_EQ(release_atomic_slot_generation(atomic_gen, 3U), WARP_ERR_INVALID_HANDLE);
    EXPECT_EQ(release_atomic_slot_generation(atomic_gen, 1U), WARP_OK);
    EXPECT_EQ(atomic_gen.load(std::memory_order_acquire), 2U);
    EXPECT_EQ(release_atomic_slot_generation(atomic_gen, 1U), WARP_ERR_INVALID_HANDLE);
}

// ---- SpscRing ----

TEST(SpscRingTest, LayoutAndInvalidCapacity) {
    static_assert(sizeof(warp_event_t) == 64U);
    static_assert(alignof(warp_event_t) == 64U);
    static_assert(alignof(SpscRing) == 64U);

    EXPECT_THROW((void)SpscRing(0ULL), std::invalid_argument);
    EXPECT_THROW((void)SpscRing(3ULL), std::invalid_argument);
    EXPECT_THROW((void)SpscRing(100ULL), std::invalid_argument);

    SpscRing ring(64ULL);
    EXPECT_EQ(ring.capacity(), 64ULL);
    EXPECT_EQ(ring.free_space_producer(), 64ULL);
    EXPECT_EQ(ring.occupancy_approx(), 0ULL);
    EXPECT_TRUE(ring.empty_acquire());
}

TEST(SpscRingTest, Wraparound100KWithSentinelPreFill) {
    SpscRing ring(64ULL);
    constexpr uint64_t kTotal = 100000ULL;
    constexpr std::array<size_t, 5> kBatchSizes = {1U, 7U, 13U, 31U, 64U};

    std::vector<warp_event_t> push_buf(64U);
    std::vector<warp_event_t> drain_buf(64U);

    uint64_t pushed = 0ULL;
    uint64_t drained = 0ULL;
    size_t step = 0U;

    while (drained < kTotal) {
        const size_t push_n = std::min<size_t>(kBatchSizes[step % kBatchSizes.size()],
                                               static_cast<size_t>(kTotal - pushed));
        if (push_n > 0U && ring.free_space_producer(push_n) >= push_n) {
            for (size_t i = 0U; i < push_n; ++i) {
                push_buf[i] = make_test_event(pushed + i);
            }
            ASSERT_TRUE(
                ring.try_push_batch(std::span<const warp_event_t>(push_buf.data(), push_n)));
            pushed += push_n;
        }

        const size_t want = kBatchSizes[(step + 2U) % kBatchSizes.size()];
        // Sentinel pre-fill before drain to catch partial or skipped copies.
        std::memset(drain_buf.data(), 0xA5, want * sizeof(warp_event_t));
        const size_t got = ring.drain_batch(std::span<warp_event_t>(drain_buf.data(), want));
        for (size_t i = 0U; i < got; ++i) {
            expect_event_matches(drain_buf[i], drained + i);
        }
        drained += got;
        ++step;
    }

    EXPECT_EQ(pushed, kTotal);
    EXPECT_EQ(drained, kTotal);
    EXPECT_EQ(ring.occupancy_approx(), 0ULL);
    EXPECT_EQ(ring.free_space_producer(64ULL), 64ULL);
}

TEST(SpscRingTest, LosslessFullRingRefusalAndReset) {
    SpscRing ring(16ULL);
    for (uint64_t i = 0ULL; i < 16ULL; ++i) {
        ASSERT_TRUE(ring.try_push(make_test_event(i)));
    }
    EXPECT_EQ(ring.occupancy_approx(), 16ULL);
    EXPECT_EQ(ring.free_space_producer(), 0ULL);

    // Must refuse without dropping or overwriting existing entries.
    EXPECT_FALSE(ring.try_push(make_test_event(999ULL)));

    std::array<warp_event_t, 4> head4{};
    std::memset(head4.data(), 0x5A, sizeof(head4));
    ASSERT_EQ(ring.drain_batch(head4), 4U);
    for (size_t i = 0U; i < 4U; ++i) {
        expect_event_matches(head4[i], i);
    }

    // All-or-nothing batch refusal: 5 > 4 free slots.
    std::array<warp_event_t, 5> batch5{};
    for (size_t i = 0U; i < 5U; ++i) {
        batch5[i] = make_test_event(16ULL + i);
    }
    EXPECT_FALSE(ring.try_push_batch(batch5));
    EXPECT_EQ(ring.occupancy_approx(), 12ULL);

    // Exact-fit batch succeeds.
    EXPECT_TRUE(ring.try_push_batch(std::span<const warp_event_t>(batch5.data(), 4U)));
    EXPECT_EQ(ring.occupancy_approx(), 16ULL);

    std::array<warp_event_t, 16> all16{};
    std::memset(all16.data(), 0xCC, sizeof(all16));
    ASSERT_EQ(ring.drain_batch(all16), 16U);
    for (size_t i = 0U; i < 16U; ++i) {
        expect_event_matches(all16[i], 4ULL + i);
    }

    // Quiescent reset.
    ASSERT_TRUE(ring.try_push(make_test_event(77ULL)));
    ring.reset();
    EXPECT_TRUE(ring.empty_acquire());
    EXPECT_EQ(ring.occupancy_approx(), 0ULL);
    EXPECT_EQ(ring.free_space_producer(16ULL), 16ULL);
}

TEST(SpscRingTest, ConcurrentTwoThread200KOrderedIntegrity) {
    SpscRing ring(256ULL);
    constexpr uint64_t kTotal = 200000ULL;

    std::thread producer([&] {
        std::array<warp_event_t, 19> batch{};
        uint64_t sent = 0ULL;
        while (sent < kTotal) {
            if ((sent % 37ULL) == 0ULL) {
                const warp_event_t ev = make_test_event(sent);
                while (!ring.try_push(ev)) {
                    std::this_thread::yield();
                }
                ++sent;
            } else {
                const size_t n =
                    static_cast<size_t>(std::min<uint64_t>(batch.size(), kTotal - sent));
                for (size_t i = 0U; i < n; ++i) {
                    batch[i] = make_test_event(sent + i);
                }
                while (!ring.try_push_batch(std::span<const warp_event_t>(batch.data(), n))) {
                    std::this_thread::yield();
                }
                sent += n;
            }
        }
    });

    std::array<warp_event_t, 37> out{};
    uint64_t received = 0ULL;
    while (received < kTotal) {
        std::memset(out.data(), 0xEE, sizeof(out));
        const size_t got = ring.drain_batch(out);
        if (got == 0U) {
            std::this_thread::yield();
            continue;
        }
        for (size_t i = 0U; i < got; ++i) {
            expect_event_matches(out[i], received + i);
        }
        received += got;
    }

    producer.join();
    EXPECT_EQ(received, kTotal);
    EXPECT_EQ(ring.occupancy_approx(), 0ULL);
}

// ---- EventFdNotifier ----

struct EventFdStressResult {
    uint64_t received = 0ULL;
    uint64_t writes_total = 0ULL;
    uint64_t poll_calls = 0ULL;
    uint64_t poll_timeouts = 0ULL;
};

EventFdStressResult run_eventfd_stress(uint64_t total_events) {
    SpscRing ring(256ULL);
    EventFdNotifier notifier;
    EXPECT_TRUE(notifier.valid());

    std::atomic<bool> producer_done{false};

    std::thread producer([&] {
        for (uint64_t i = 0ULL; i < total_events; ++i) {
            const warp_event_t ev = make_test_event(i);
            while (!ring.try_push(ev)) {
                notifier.notify_after_push();
                std::this_thread::yield();
            }
            notifier.notify_after_push();

            // Periodically pause briefly so the consumer enters poll() and exercises the Dekker
            // race window across many sleep/wake transitions.
            if ((i & 4095ULL) == 4095ULL) {
                std::this_thread::sleep_for(std::chrono::microseconds(150));
            }
        }
        producer_done.store(true, std::memory_order_release);
        notifier.force_wake();
    });

    EventFdStressResult result{};
    std::array<warp_event_t, 64> out{};

    while (result.received < total_events) {
        notifier.disarm();
        bool drained_any = false;
        while (true) {
            const size_t got = ring.drain_batch(out);
            if (got == 0U) {
                break;
            }
            drained_any = true;
            for (size_t i = 0U; i < got; ++i) {
                expect_event_matches(out[i], result.received + i);
            }
            result.received += got;
        }
        if (result.received >= total_events) {
            break;
        }
        if (drained_any) {
            continue;
        }

        // Canonical Dekker consumer wait sequence: drain fd -> arm + seq_cst fence -> re-check.
        (void)notifier.drain_fd();
        notifier.arm_and_fence();

        const size_t recheck = ring.drain_batch(out);
        if (recheck > 0U) {
            notifier.disarm();
            for (size_t i = 0U; i < recheck; ++i) {
                expect_event_matches(out[i], result.received + i);
            }
            result.received += recheck;
            continue;
        }
        if (producer_done.load(std::memory_order_acquire) && ring.empty_acquire()) {
            break;
        }

        pollfd pfd{};
        pfd.fd = notifier.fd();
        pfd.events = POLLIN;
        ++result.poll_calls;
        const int rc = ::poll(&pfd, 1U, 2000);
        if (rc == 0) {
            ++result.poll_timeouts;
            break;
        }
        EXPECT_GT(rc, 0);
        notifier.disarm();
        (void)notifier.drain_fd();
    }

    producer.join();
    result.writes_total = notifier.writes_total();
    return result;
}

TEST(EventFdNotifierTest, ZeroLostWakeups100KAndDekkerReducesSyscalls) {
    constexpr uint64_t kTotal = 100000ULL;

    const EventFdStressResult dekker = run_eventfd_stress(kTotal);

    EXPECT_EQ(dekker.received, kTotal);
    EXPECT_EQ(dekker.poll_timeouts, 0ULL);

    // Dekker coalescing eliminates redundant write(efd) syscalls during active consumer bursts.
    EXPECT_GT(dekker.writes_total, 0ULL);
    EXPECT_LT(dekker.writes_total * 10ULL, kTotal);
}

TEST(EventFdNotifierTest, ForceWakeUnblocksPollEvenWhenDisarmed) {
    EventFdNotifier notifier;
    ASSERT_TRUE(notifier.valid());
    notifier.disarm();

    std::thread waker([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        notifier.force_wake();
    });

    pollfd pfd{};
    pfd.fd = notifier.fd();
    pfd.events = POLLIN;
    const int rc = ::poll(&pfd, 1U, 1000);
    waker.join();

    ASSERT_EQ(rc, 1);
    EXPECT_NE(static_cast<unsigned int>(pfd.revents) & static_cast<unsigned int>(POLLIN), 0U);
    EXPECT_GE(notifier.drain_fd(), 1ULL);
    EXPECT_EQ(notifier.writes_total(), 1ULL);
}

// ---- OutputSlabPool ----

TEST(OutputSlabPoolTest, MultiClassSizingAlignmentAndClassIsolation) {
    OutputSlabPool default_pool;
    EXPECT_EQ(default_pool.total_slots(), 1024U);
    EXPECT_EQ(default_pool.total_arena_bytes(), 1572864ULL);

    OutputSlabPool pool(OutputSlabPoolConfig{
        .class0_slots = 4U,
        .class1_slots = 2U,
        .class2_slots = 2U,
    });
    EXPECT_EQ(pool.class_count(), 3U);
    EXPECT_EQ(pool.total_slots(), 8U);
    EXPECT_EQ(pool.class_slot_bytes(0U), 512U);
    EXPECT_EQ(pool.class_slot_bytes(1U), 1024U);
    EXPECT_EQ(pool.class_slot_bytes(2U), 4096U);

    // Out-of-range sizes rejected cleanly.
    EXPECT_FALSE(pool.acquire(0U, WARP_SLAB_TOP_LOGPROBS).valid());
    EXPECT_FALSE(pool.acquire(4097U, WARP_SLAB_SCORE_CHUNK).valid());

    std::vector<OutputSlabLease> leased;
    for (uint32_t i = 0U; i < 4U; ++i) {
        const OutputSlabLease lease = pool.acquire(160U, WARP_SLAB_TOP_LOGPROBS);
        ASSERT_TRUE(lease.valid());
        EXPECT_EQ(lease.capacity_bytes, 512U);
        EXPECT_EQ(std::bit_cast<uintptr_t>(lease.data) % 64U, 0U);
        std::memset(lease.data, static_cast<int>(0x10U + i), lease.capacity_bytes);
        leased.push_back(lease);
    }
    // Class 0 is exhausted, but classes 1 and 2 remain independently available.
    EXPECT_FALSE(pool.has_available(160U));
    EXPECT_FALSE(pool.acquire(512U, WARP_SLAB_TOP_LOGPROBS).valid());

    const OutputSlabLease c1 = pool.acquire(700U, WARP_SLAB_CLASSIFY);
    ASSERT_TRUE(c1.valid());
    EXPECT_EQ(c1.capacity_bytes, 1024U);
    EXPECT_EQ(std::bit_cast<uintptr_t>(c1.data) % 64U, 0U);
    leased.push_back(c1);

    const OutputSlabLease c2 = pool.acquire(3072U, WARP_SLAB_EMBED);
    ASSERT_TRUE(c2.valid());
    EXPECT_EQ(c2.capacity_bytes, 4096U);
    EXPECT_EQ(std::bit_cast<uintptr_t>(c2.data) % 64U, 0U);
    leased.push_back(c2);

    EXPECT_EQ(pool.live_count(), leased.size());
    for (const OutputSlabLease& lease : leased) {
        EXPECT_EQ(pool.release(lease.handle), WARP_OK);
    }
    EXPECT_EQ(pool.live_count(), 0ULL);
    EXPECT_TRUE(pool.has_available(160U));

    // Boundary check: slot count exceeding 24-bit handle limit is rejected cleanly.
    EXPECT_THROW((void)OutputSlabPool(OutputSlabPoolConfig{
                     .class0_slots = kHandleMaxSlotIndex + 1U,
                     .class1_slots = 0U,
                     .class2_slots = 0U,
                 }),
                 std::invalid_argument);
}

TEST(OutputSlabPoolTest, DoubleReleaseAbaAndForgedHandlesRejected) {
    OutputSlabPool pool(OutputSlabPoolConfig{
        .class0_slots = 1U,
        .class1_slots = 1U,
        .class2_slots = 1U,
    });

    EXPECT_EQ(pool.release(kInvalidHandle), WARP_ERR_INVALID_HANDLE);
    EXPECT_EQ(pool.release(encode_handle(1U, 7U, 0U)), WARP_ERR_INVALID_HANDLE);
    EXPECT_EQ(pool.release(encode_handle(1U, 0U, 99U)), WARP_ERR_INVALID_HANDLE);
    EXPECT_EQ(pool.release(encode_handle(2U, 0U, 0U)), WARP_ERR_INVALID_HANDLE);

    const OutputSlabLease first = pool.acquire(128U, WARP_SLAB_TOP_LOGPROBS);
    ASSERT_TRUE(first.valid());
    EXPECT_EQ(decode_handle(first.handle).generation, 1U);

    EXPECT_EQ(pool.release(first.handle), WARP_OK);
    // Double release must fail deterministically.
    EXPECT_EQ(pool.release(first.handle), WARP_ERR_INVALID_HANDLE);

    // Re-acquire same physical slot -> bumped odd generation (3).
    const OutputSlabLease second = pool.acquire(128U, WARP_SLAB_TOP_LOGPROBS);
    ASSERT_TRUE(second.valid());
    EXPECT_EQ(second.data, first.data);
    EXPECT_EQ(decode_handle(second.handle).generation, 3U);

    // Stale ABA handle from first lease must be rejected without disturbing second lease.
    EXPECT_EQ(pool.release(first.handle), WARP_ERR_INVALID_HANDLE);
    EXPECT_EQ(pool.live_count(), 1ULL);

    EXPECT_EQ(pool.release(second.handle), WARP_OK);
    EXPECT_EQ(pool.live_count(), 0ULL);
}

TEST(OutputSlabPoolTest, ConcurrentTwoThreadLockFreeRecycling) {
    OutputSlabPool pool(OutputSlabPoolConfig{
        .class0_slots = 16U,
        .class1_slots = 8U,
        .class2_slots = 8U,
    });
    SpscRing ring(64ULL);
    constexpr uint64_t kTotal = 50000ULL;
    constexpr std::array<uint32_t, 3> kRequestBytes = {160U, 768U, 4096U};

    std::thread producer([&] {
        for (uint64_t seq = 0ULL; seq < kTotal; ++seq) {
            const uint32_t req_bytes = kRequestBytes[static_cast<size_t>(seq % 3ULL)];
            OutputSlabLease lease{};
            while (!(lease = pool.acquire(req_bytes, WARP_SLAB_SCORE_CHUNK)).valid()) {
                std::this_thread::yield();
            }

            // Sentinel pre-fill followed by deterministic tag payload.
            std::memset(lease.data, 0xD5, req_bytes);
            auto* const words = static_cast<uint64_t*>(lease.data);
            words[0] = seq;
            words[(req_bytes / sizeof(uint64_t)) - 1U] = seq ^ 0xCAFEBABE12345678ULL;

            warp_event_t ev = make_test_event(seq);
            ev.output_slab_handle = lease.handle;
            ev.output_slab_data = lease.data;
            ev.output_slab_bytes = req_bytes;
            ev.output_slab_kind = static_cast<uint8_t>(WARP_SLAB_SCORE_CHUNK);
            while (!ring.try_push(ev)) {
                std::this_thread::yield();
            }
        }
    });

    std::array<warp_event_t, 16> out{};
    uint64_t consumed = 0ULL;
    while (consumed < kTotal) {
        const size_t got = ring.drain_batch(out);
        if (got == 0U) {
            std::this_thread::yield();
            continue;
        }
        for (size_t i = 0U; i < got; ++i) {
            const warp_event_t& ev = out[i];
            const auto* const words = static_cast<const uint64_t*>(ev.output_slab_data);
            ASSERT_NE(words, nullptr);
            EXPECT_EQ(words[0], consumed);
            EXPECT_EQ(words[(ev.output_slab_bytes / sizeof(uint64_t)) - 1U],
                      consumed ^ 0xCAFEBABE12345678ULL);
            EXPECT_EQ(pool.release(ev.output_slab_handle), WARP_OK);
            ++consumed;
        }
    }

    producer.join();
    EXPECT_EQ(consumed, kTotal);
    EXPECT_EQ(pool.live_count(), 0ULL);
}

TEST(OutputSlabPoolTest, ConcurrentMultiThreadReleaseSameHandleAndMpscStress) {
    // (a) 4 threads racing to release the exact same handle across 2000 rounds:
    //     strictly 1 succeeds (WARP_OK), 3 receive WARP_ERR_INVALID_HANDLE.
    {
        OutputSlabPool pool(OutputSlabPoolConfig{
            .class0_slots = 4U,
            .class1_slots = 2U,
            .class2_slots = 2U,
        });
        constexpr uint32_t kWorkers = 4U;
        constexpr uint32_t kRounds = 2000U;
        std::atomic<uint32_t> round_epoch{0U};
        std::atomic<uint64_t> shared_handle{kInvalidHandle};
        std::atomic<uint32_t> ready_count{0U};
        std::atomic<uint32_t> done_count{0U};
        std::atomic<uint32_t> ok_count{0U};
        std::atomic<uint32_t> invalid_count{0U};
        std::atomic<bool> stop{false};

        std::array<std::thread, kWorkers> workers;
        for (uint32_t w = 0U; w < kWorkers; ++w) {
            workers[w] = std::thread([&] {
                uint32_t seen_epoch = 0U;
                while (true) {
                    ready_count.fetch_add(1U, std::memory_order_release);
                    while (round_epoch.load(std::memory_order_acquire) == seen_epoch) {
                        if (stop.load(std::memory_order_acquire)) {
                            return;
                        }
                        std::this_thread::yield();
                    }
                    seen_epoch = round_epoch.load(std::memory_order_acquire);
                    const uint64_t h = shared_handle.load(std::memory_order_acquire);
                    const warp_status_t st = pool.release(h);
                    if (st == WARP_OK) {
                        ok_count.fetch_add(1U, std::memory_order_relaxed);
                    } else if (st == WARP_ERR_INVALID_HANDLE) {
                        invalid_count.fetch_add(1U, std::memory_order_relaxed);
                    }
                    done_count.fetch_add(1U, std::memory_order_release);
                }
            });
        }

        for (uint32_t r = 1U; r <= kRounds; ++r) {
            while (ready_count.load(std::memory_order_acquire) < (r * kWorkers)) {
                std::this_thread::yield();
            }
            const OutputSlabLease lease = pool.acquire(160U, WARP_SLAB_TOP_LOGPROBS);
            ASSERT_TRUE(lease.valid());
            ok_count.store(0U, std::memory_order_relaxed);
            invalid_count.store(0U, std::memory_order_relaxed);
            shared_handle.store(lease.handle, std::memory_order_release);
            round_epoch.store(r, std::memory_order_release);

            while (done_count.load(std::memory_order_acquire) < (r * kWorkers)) {
                std::this_thread::yield();
            }
            EXPECT_EQ(ok_count.load(std::memory_order_relaxed), 1U);
            EXPECT_EQ(invalid_count.load(std::memory_order_relaxed), kWorkers - 1U);
        }

        stop.store(true, std::memory_order_release);
        for (std::thread& t : workers) {
            t.join();
        }
        EXPECT_EQ(pool.live_count(), 0ULL);
    }

    // (b) 4 host threads concurrently releasing distinct handles while scheduler acquires &
    //     reclaims across 100,000 cycles (MPSC ring integrity & zero leaks).
    {
        OutputSlabPool pool(OutputSlabPoolConfig{
            .class0_slots = 32U,
            .class1_slots = 16U,
            .class2_slots = 16U,
        });
        constexpr size_t kWorkers = 4U;
        constexpr uint64_t kTotalCycles = 100000ULL;
        constexpr std::array<uint32_t, 3> kSizes = {128U, 768U, 4096U};

        std::array<SpscRing, kWorkers> queues = {
            SpscRing(64ULL),
            SpscRing(64ULL),
            SpscRing(64ULL),
            SpscRing(64ULL),
        };
        std::atomic<bool> producer_done{false};
        std::atomic<uint64_t> released_ok{0ULL};
        std::atomic<uint64_t> released_err{0ULL};

        std::array<std::thread, kWorkers> host_threads;
        for (size_t w = 0U; w < kWorkers; ++w) {
            host_threads[w] = std::thread([&, w] {
                std::array<warp_event_t, 16> batch{};
                while (true) {
                    const size_t got = queues[w].drain_batch(batch);
                    if (got == 0U) {
                        if (producer_done.load(std::memory_order_acquire) &&
                            queues[w].empty_acquire()) {
                            return;
                        }
                        std::this_thread::yield();
                        continue;
                    }
                    for (size_t i = 0U; i < got; ++i) {
                        const auto* words = static_cast<const uint64_t*>(batch[i].output_slab_data);
                        EXPECT_EQ(words[0], batch[i].request_id);
                        if (pool.release(batch[i].output_slab_handle) == WARP_OK) {
                            released_ok.fetch_add(1ULL, std::memory_order_relaxed);
                        } else {
                            released_err.fetch_add(1ULL, std::memory_order_relaxed);
                        }
                    }
                }
            });
        }

        for (uint64_t seq = 0ULL; seq < kTotalCycles; ++seq) {
            const uint32_t bytes = kSizes[static_cast<size_t>(seq % kSizes.size())];
            OutputSlabLease lease{};
            while (!(lease = pool.acquire(bytes, WARP_SLAB_SCORE_CHUNK)).valid()) {
                std::this_thread::yield();
            }
            static_cast<uint64_t*>(lease.data)[0] = seq;

            warp_event_t ev{};
            ev.request_id = seq;
            ev.output_slab_handle = lease.handle;
            ev.output_slab_data = lease.data;
            ev.output_slab_bytes = bytes;
            SpscRing& dst = queues[static_cast<size_t>(seq % kWorkers)];
            while (!dst.try_push(ev)) {
                std::this_thread::yield();
            }
        }
        producer_done.store(true, std::memory_order_release);
        for (std::thread& t : host_threads) {
            t.join();
        }
        (void)pool.reclaim_returned();

        EXPECT_EQ(released_ok.load(std::memory_order_relaxed), kTotalCycles);
        EXPECT_EQ(released_err.load(std::memory_order_relaxed), 0ULL);
        EXPECT_EQ(pool.live_count(), 0ULL);
    }
}

TEST(OutputSlabPoolTest, DisjointClassIdBaseLockFreeRoutingAndValidation) {
    OutputSlabPool pool_a(OutputSlabPoolConfig{
        .class0_slots = 4U,
        .class1_slots = 2U,
        .class2_slots = 2U,
        .class_id_base = 0U,
    });
    OutputSlabPool pool_b(OutputSlabPoolConfig{
        .class0_slots = 1U,
        .class1_slots = 1U,
        .class2_slots = 1U,
        .class_id_base = 4U,
    });
    EXPECT_EQ(pool_a.class_id_base(), 0U);
    EXPECT_EQ(pool_b.class_id_base(), 4U);

    // Invalid handles are owned by neither pool.
    EXPECT_FALSE(pool_a.owns_handle(kInvalidHandle));
    EXPECT_FALSE(pool_b.owns_handle(kInvalidHandle));
    EXPECT_FALSE(pool_a.owns_handle(encode_handle(1U, 3U, 0U)));
    EXPECT_FALSE(pool_b.owns_handle(encode_handle(1U, 3U, 0U)));
    EXPECT_FALSE(pool_b.owns_handle(encode_handle(1U, 7U, 0U)));

    // Acquire one lease from each size class in both pools and verify disjoint ownership.
    const std::array<uint32_t, 3> req_sizes = {128U, 768U, 4096U};
    std::array<OutputSlabLease, 3> leases_a{};
    std::array<OutputSlabLease, 3> leases_b{};
    for (size_t i = 0U; i < req_sizes.size(); ++i) {
        leases_a[i] = pool_a.acquire(req_sizes[i], WARP_SLAB_TOP_LOGPROBS);
        leases_b[i] = pool_b.acquire(req_sizes[i], WARP_SLAB_EMBED);
        ASSERT_TRUE(leases_a[i].valid());
        ASSERT_TRUE(leases_b[i].valid());

        EXPECT_EQ(decode_handle(leases_a[i].handle).class_id, static_cast<uint8_t>(i));
        EXPECT_EQ(decode_handle(leases_b[i].handle).class_id, static_cast<uint8_t>(4U + i));

        EXPECT_TRUE(pool_a.owns_handle(leases_a[i].handle));
        EXPECT_FALSE(pool_b.owns_handle(leases_a[i].handle));
        EXPECT_TRUE(pool_b.owns_handle(leases_b[i].handle));
        EXPECT_FALSE(pool_a.owns_handle(leases_b[i].handle));

        // Cross-pool release must deterministically reject without mutating either pool.
        EXPECT_EQ(pool_a.release(leases_b[i].handle), WARP_ERR_INVALID_HANDLE);
        EXPECT_EQ(pool_b.release(leases_a[i].handle), WARP_ERR_INVALID_HANDLE);
    }
    EXPECT_EQ(pool_a.live_count(), 3ULL);
    EXPECT_EQ(pool_b.live_count(), 3ULL);

    // Lock-free route each handle by owns_handle(), verify recycle + ABA rejection on pool_b.
    const uint64_t b0_first = leases_b[0].handle;
    for (size_t i = 0U; i < req_sizes.size(); ++i) {
        OutputSlabPool& owner_a = pool_b.owns_handle(leases_a[i].handle) ? pool_b : pool_a;
        OutputSlabPool& owner_b = pool_b.owns_handle(leases_b[i].handle) ? pool_b : pool_a;
        EXPECT_EQ(owner_a.release(leases_a[i].handle), WARP_OK);
        EXPECT_EQ(owner_b.release(leases_b[i].handle), WARP_OK);
    }
    EXPECT_EQ(pool_a.live_count(), 0ULL);
    EXPECT_EQ(pool_b.live_count(), 0ULL);

    const OutputSlabLease b0_second = pool_b.acquire(128U, WARP_SLAB_EMBED);
    ASSERT_TRUE(b0_second.valid());
    EXPECT_EQ(decode_handle(b0_second.handle).class_id, 4U);
    EXPECT_EQ(decode_handle(b0_second.handle).generation, 3U);
    EXPECT_EQ(pool_b.release(b0_first), WARP_ERR_INVALID_HANDLE);
    EXPECT_EQ(pool_b.release(b0_second.handle), WARP_OK);
    EXPECT_EQ(pool_b.live_count(), 0ULL);

    // Boundary check: class_id_base overflowing uint8_t class namespace is rejected cleanly.
    EXPECT_THROW((void)OutputSlabPool(OutputSlabPoolConfig{
                     .class0_slots = 1U,
                     .class1_slots = 1U,
                     .class2_slots = 1U,
                     .class_id_base = 254U,
                 }),
                 std::invalid_argument);
}

// ---- StagingLeasePool ----

TEST(StagingLeasePoolTest, VariableSizes64BTo32MiBAndCoalescing) {
    constexpr uint64_t kPoolBytes = 64ULL * kMiB;
    auto backing = std::make_unique<HostStagingBacking>(budget_for_pool_bytes(kPoolBytes));
    StagingLeasePool pool(
        StagingPoolConfig{.pool_bytes = kPoolBytes, .max_slots = 512U, .pool_id = 3U},
        std::move(backing));
    ASSERT_TRUE(pool.valid());
    EXPECT_EQ(pool.capacity_bytes(), kPoolBytes);
    EXPECT_EQ(pool.live_leases(), 0ULL);
    EXPECT_EQ(pool.used_bytes(), 0ULL);

    warp_staging_lease_t tiny{};
    ASSERT_EQ(pool.acquire(64ULL, tiny), WARP_OK);
    EXPECT_EQ(tiny.capacity_bytes, 64ULL);
    EXPECT_EQ(std::bit_cast<uintptr_t>(tiny.data) % 64U, 0U);
    std::memset(tiny.data, 0x3C, static_cast<size_t>(tiny.capacity_bytes));

    warp_staging_lease_t medium{};
    ASSERT_EQ(pool.acquire(1000ULL, medium), WARP_OK);
    EXPECT_EQ(medium.capacity_bytes, 1024ULL);
    EXPECT_EQ(std::bit_cast<uintptr_t>(medium.data) % 64U, 0U);

    warp_staging_lease_t large{};
    ASSERT_EQ(pool.acquire(32ULL * kMiB, large), WARP_OK);
    EXPECT_EQ(large.capacity_bytes, 32ULL * kMiB);
    EXPECT_EQ(std::bit_cast<uintptr_t>(large.data) % 64U, 0U);
    static_cast<uint8_t*>(large.data)[0] = 0xAAU;
    static_cast<uint8_t*>(large.data)[(32ULL * kMiB) - 1ULL] = 0x55U;

    EXPECT_EQ(pool.live_leases(), 3ULL);
    EXPECT_EQ(pool.used_bytes(), 64ULL + 1024ULL + (32ULL * kMiB));
    EXPECT_EQ(pool.peak_used_bytes(), pool.used_bytes());

    EXPECT_EQ(pool.release_from_host(medium.handle), WARP_OK);
    EXPECT_EQ(pool.release_from_host(tiny.handle), WARP_OK);
    EXPECT_EQ(pool.release_from_host(large.handle), WARP_OK);
    EXPECT_EQ(pool.live_leases(), 0ULL);
    EXPECT_EQ(pool.used_bytes(), 0ULL);

    // Fragmentation stress: acquire 128 small leases, release odd then even, then acquire full 64 MiB.
    std::vector<uint64_t> handles;
    handles.reserve(128U);
    for (uint32_t i = 0U; i < 128U; ++i) {
        warp_staging_lease_t lease{};
        const uint64_t req = ((i % 2U) == 0U) ? 1024ULL : 4096ULL;
        ASSERT_EQ(pool.acquire(req, lease), WARP_OK);
        handles.push_back(lease.handle);
    }
    for (size_t i = 1U; i < handles.size(); i += 2U) {
        ASSERT_EQ(pool.release_from_host(handles[i]), WARP_OK);
    }
    for (size_t i = 0U; i < handles.size(); i += 2U) {
        ASSERT_EQ(pool.release_from_host(handles[i]), WARP_OK);
    }
    EXPECT_EQ(pool.live_leases(), 0ULL);
    EXPECT_EQ(pool.used_bytes(), 0ULL);

    // Full contiguous 64 MiB lease proves complete bidirectional coalescing.
    warp_staging_lease_t full{};
    ASSERT_EQ(pool.acquire(kPoolBytes, full), WARP_OK);
    EXPECT_EQ(full.capacity_bytes, kPoolBytes);
    EXPECT_EQ(pool.release_from_host(full.handle), WARP_OK);
    EXPECT_EQ(pool.live_leases(), 0ULL);
    EXPECT_EQ(pool.used_bytes(), 0ULL);
}

TEST(StagingLeasePoolTest, BudgetCapAndSlotExhaustionReturnRefusedCapacity) {
    // Host budget smaller than requested pool_bytes must fail init with WARP_REFUSED_CAPACITY.
    auto tight_backing = std::make_unique<HostStagingBacking>(1ULL * kMiB);
    StagingLeasePool failed_pool(
        StagingPoolConfig{.pool_bytes = 4ULL * kMiB, .max_slots = 16U, .pool_id = 0U},
        std::move(tight_backing));
    EXPECT_FALSE(failed_pool.valid());
    EXPECT_EQ(failed_pool.init_status(), WARP_REFUSED_CAPACITY);
    warp_staging_lease_t lease{};
    EXPECT_EQ(failed_pool.acquire(64ULL, lease), WARP_REFUSED_CAPACITY);

    // Valid 1 MiB pool with 4 slots.
    constexpr uint64_t kPoolBytes = 1ULL * kMiB;
    auto ok_backing = std::make_unique<HostStagingBacking>(budget_for_pool_bytes(kPoolBytes));
    StagingLeasePool pool(
        StagingPoolConfig{.pool_bytes = kPoolBytes, .max_slots = 4U, .pool_id = 1U},
        std::move(ok_backing));
    ASSERT_TRUE(pool.valid());

    EXPECT_EQ(pool.acquire(0ULL, lease), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(pool.acquire(kPoolBytes + 64ULL, lease), WARP_REFUSED_CAPACITY);

    std::array<uint64_t, 4> slot_handles{};
    for (size_t i = 0U; i < 4U; ++i) {
        ASSERT_EQ(pool.acquire(64ULL, lease), WARP_OK);
        slot_handles[i] = lease.handle;
    }
    // 5th acquire hits max_slots cap -> WARP_REFUSED_CAPACITY.
    EXPECT_EQ(pool.acquire(64ULL, lease), WARP_REFUSED_CAPACITY);

    for (const uint64_t h : slot_handles) {
        ASSERT_EQ(pool.release_from_host(h), WARP_OK);
    }

    // Fill space cap with 2 x 512 KiB leases -> next 64 B refused.
    warp_staging_lease_t half0{};
    warp_staging_lease_t half1{};
    ASSERT_EQ(pool.acquire(512ULL * kKiB, half0), WARP_OK);
    ASSERT_EQ(pool.acquire(512ULL * kKiB, half1), WARP_OK);
    EXPECT_EQ(pool.acquire(64ULL, lease), WARP_REFUSED_CAPACITY);

    EXPECT_EQ(pool.release_from_host(half0.handle), WARP_OK);
    EXPECT_EQ(pool.release_from_host(half1.handle), WARP_OK);
    EXPECT_EQ(pool.live_leases(), 0ULL);
}

TEST(StagingLeasePoolTest, HostLeasedInFlightLifecycleAndInvalidHandleChecks) {
    constexpr uint64_t kPoolBytes = 256ULL * kKiB;
    auto backing = std::make_unique<HostStagingBacking>(budget_for_pool_bytes(kPoolBytes));
    StagingLeasePool pool(
        StagingPoolConfig{.pool_bytes = kPoolBytes, .max_slots = 8U, .pool_id = 2U},
        std::move(backing));
    ASSERT_TRUE(pool.valid());

    // Zero, wrong pool_id, out-of-range slot, and even generation rejected.
    EXPECT_EQ(pool.release_from_host(kInvalidHandle), WARP_ERR_INVALID_HANDLE);
    EXPECT_EQ(pool.release_from_engine(kInvalidHandle), WARP_ERR_INVALID_HANDLE);
    EXPECT_EQ(pool.mark_submitted(kInvalidHandle), WARP_ERR_INVALID_HANDLE);
    EXPECT_EQ(pool.release_from_host(encode_handle(1U, 9U, 0U)), WARP_ERR_INVALID_HANDLE);
    EXPECT_EQ(pool.release_from_host(encode_handle(1U, 2U, 99U)), WARP_ERR_INVALID_HANDLE);
    EXPECT_EQ(pool.release_from_host(encode_handle(2U, 2U, 0U)), WARP_ERR_INVALID_HANDLE);

    // HOST_LEASED -> release_from_host -> double release rejected.
    warp_staging_lease_t h1{};
    ASSERT_EQ(pool.acquire(4096ULL, h1), WARP_OK);
    EXPECT_TRUE(pool.lookup_leased(h1.handle).has_value());
    EXPECT_FALSE(pool.lookup_in_flight(h1.handle).has_value());
    EXPECT_EQ(pool.release_from_engine(h1.handle), WARP_ERR_INVALID_HANDLE);
    EXPECT_EQ(pool.release_from_host(h1.handle), WARP_OK);
    EXPECT_EQ(pool.release_from_host(h1.handle), WARP_ERR_INVALID_HANDLE);
    EXPECT_EQ(pool.mark_submitted(h1.handle), WARP_ERR_INVALID_HANDLE);

    // Re-acquire gets bumped generation; stale h1 must fail every operation.
    warp_staging_lease_t h2{};
    ASSERT_EQ(pool.acquire(4096ULL, h2), WARP_OK);
    EXPECT_NE(h2.handle, h1.handle);
    EXPECT_FALSE(pool.lookup_leased(h1.handle).has_value());
    EXPECT_EQ(pool.release_from_host(h1.handle), WARP_ERR_INVALID_HANDLE);
    EXPECT_EQ(pool.mark_submitted(h1.handle), WARP_ERR_INVALID_HANDLE);

    // Transition HOST_LEASED -> IN_FLIGHT_ENGINE via mark_submitted.
    StagingLeaseView view{};
    ASSERT_EQ(pool.mark_submitted(h2.handle, &view), WARP_OK);
    EXPECT_EQ(view.data, h2.data);
    EXPECT_EQ(view.capacity_bytes, h2.capacity_bytes);
    EXPECT_EQ(view.requested_bytes, 4096ULL);

    EXPECT_FALSE(pool.lookup_leased(h2.handle).has_value());
    EXPECT_TRUE(pool.lookup_in_flight(h2.handle).has_value());

    // Host MUST NOT release an in-flight lease, and double mark_submitted must fail.
    EXPECT_EQ(pool.release_from_host(h2.handle), WARP_ERR_INVALID_HANDLE);
    EXPECT_EQ(pool.mark_submitted(h2.handle), WARP_ERR_INVALID_HANDLE);
    EXPECT_EQ(pool.live_leases(), 1ULL);

    // revert_submitted restores HostLeased WITHOUT bumping generation so host retains ownership.
    ASSERT_EQ(pool.revert_submitted(h2.handle), WARP_OK);
    EXPECT_TRUE(pool.lookup_leased(h2.handle).has_value());
    EXPECT_FALSE(pool.lookup_in_flight(h2.handle).has_value());
    EXPECT_EQ(pool.revert_submitted(h2.handle), WARP_ERR_INVALID_HANDLE);
    EXPECT_EQ(pool.live_leases(), 1ULL);

    // Re-submitting the reverted handle succeeds, then engine release frees it cleanly.
    ASSERT_EQ(pool.mark_submitted(h2.handle, &view), WARP_OK);
    EXPECT_EQ(view.data, h2.data);
    EXPECT_EQ(pool.release_from_engine(h2.handle), WARP_OK);
    EXPECT_EQ(pool.release_from_engine(h2.handle), WARP_ERR_INVALID_HANDLE);
    EXPECT_EQ(pool.revert_submitted(h2.handle), WARP_ERR_INVALID_HANDLE);
    EXPECT_EQ(pool.live_leases(), 0ULL);
    EXPECT_EQ(pool.used_bytes(), 0ULL);
}

TEST(StagingLeasePoolTest, DynamicMultiSlabGrowth192MiBPreservesLiveLeasesAnd3x48MiB) {
    constexpr uint64_t kInitialBytes = kDefaultStagingPoolBytes; // 64 MiB
    constexpr uint64_t kMaxBytes = 192ULL * kMiB;
    constexpr uint64_t kMediaBytes = 48ULL * kMiB;
    constexpr uint64_t kSmallBytes = 1ULL * kMiB;

    auto tracker = std::make_shared<HostPinnedBudgetTracker>(
        budget_for_pool_bytes(kInitialBytes) + budget_for_pool_bytes(kMaxBytes - kInitialBytes));
    std::atomic<uint32_t> factory_calls{0U};
    StagingBackingFactory factory = [tracker, &factory_calls]() -> std::unique_ptr<StagingBacking> {
        factory_calls.fetch_add(1U, std::memory_order_relaxed);
        return std::make_unique<HostStagingBacking>(tracker);
    };

    StagingLeasePool pool(
        StagingPoolConfig{
            .pool_bytes = kInitialBytes,
            .max_slots = 64U,
            .pool_id = 4U,
            .max_pool_bytes = kMaxBytes,
        },
        std::make_unique<HostStagingBacking>(tracker), factory);
    ASSERT_TRUE(pool.valid());
    EXPECT_EQ(pool.capacity_bytes(), kInitialBytes);
    EXPECT_EQ(pool.max_capacity_bytes(), kMaxBytes);
    EXPECT_EQ(pool.slab_count(), 1U);
    EXPECT_EQ(factory_calls.load(), 0U);

    // Acquire 1x 48 MiB (HostLeased) and 1x 1 MiB (InFlightEngine) on slab 0 before growth.
    warp_staging_lease_t media0{};
    ASSERT_EQ(pool.acquire(kMediaBytes, media0), WARP_OK);
    ASSERT_NE(media0.data, nullptr);
    EXPECT_EQ(media0.capacity_bytes, kMediaBytes);
    EXPECT_EQ(std::bit_cast<uintptr_t>(media0.data) % kStagingAlignmentBytes, 0U);
    auto* const media0_bytes = static_cast<uint8_t*>(media0.data);
    media0_bytes[0] = 0xA1U;
    media0_bytes[kMediaBytes - 1ULL] = 0x1AU;

    warp_staging_lease_t inflight{};
    ASSERT_EQ(pool.acquire(kSmallBytes, inflight), WARP_OK);
    auto* const inflight_bytes = static_cast<uint8_t*>(inflight.data);
    inflight_bytes[0] = 0xB2U;
    inflight_bytes[kSmallBytes - 1ULL] = 0x2BU;
    ASSERT_EQ(pool.mark_submitted(inflight.handle), WARP_OK);

    // Before growth, a 2nd 48 MiB payload does not fit in the remaining 15 MiB of slab 0.
    warp_staging_lease_t media1{};
    EXPECT_EQ(pool.acquire(kMediaBytes, media1), WARP_REFUSED_CAPACITY);

    // Requesting <= current capacity is a no-op with 0 additional backing allocations.
    EXPECT_EQ(pool.ensure_capacity_bytes(kInitialBytes), WARP_OK);
    EXPECT_EQ(pool.capacity_bytes(), kInitialBytes);
    EXPECT_EQ(pool.slab_count(), 1U);
    EXPECT_EQ(factory_calls.load(), 0U);

    // Grow dynamically to 192 MiB (+128 MiB second slab).
    ASSERT_EQ(pool.ensure_capacity_bytes(kMaxBytes), WARP_OK);
    EXPECT_EQ(pool.capacity_bytes(), kMaxBytes);
    EXPECT_EQ(pool.slab_count(), 2U);
    EXPECT_EQ(factory_calls.load(), 1U);

    // Existing live leases (HostLeased and InFlightEngine) survive untouched with exact pointers.
    const auto leased_view = pool.lookup_leased(media0.handle);
    ASSERT_TRUE(leased_view.has_value());
    EXPECT_EQ(leased_view->data, media0.data);
    EXPECT_EQ(leased_view->capacity_bytes, kMediaBytes);
    EXPECT_EQ(media0_bytes[0], 0xA1U);
    EXPECT_EQ(media0_bytes[kMediaBytes - 1ULL], 0x1AU);

    const auto inflight_view = pool.lookup_in_flight(inflight.handle);
    ASSERT_TRUE(inflight_view.has_value());
    EXPECT_EQ(inflight_view->data, inflight.data);
    EXPECT_EQ(inflight_bytes[0], 0xB2U);
    EXPECT_EQ(inflight_bytes[kSmallBytes - 1ULL], 0x2BU);

    // 2 more concurrent 48 MiB leases now fit on slab 1 -> 3x 48 MiB concurrently live!
    ASSERT_EQ(pool.acquire(kMediaBytes, media1), WARP_OK);
    warp_staging_lease_t media2{};
    ASSERT_EQ(pool.acquire(kMediaBytes, media2), WARP_OK);
    EXPECT_EQ(std::bit_cast<uintptr_t>(media1.data) % kStagingAlignmentBytes, 0U);
    EXPECT_EQ(std::bit_cast<uintptr_t>(media2.data) % kStagingAlignmentBytes, 0U);
    EXPECT_NE(media0.data, media1.data);
    EXPECT_NE(media1.data, media2.data);
    EXPECT_NE(media0.data, media2.data);

    auto* const media1_bytes = static_cast<uint8_t*>(media1.data);
    auto* const media2_bytes = static_cast<uint8_t*>(media2.data);
    media1_bytes[0] = 0xC3U;
    media1_bytes[kMediaBytes - 1ULL] = 0x3CU;
    media2_bytes[0] = 0xD4U;
    media2_bytes[kMediaBytes - 1ULL] = 0x4DU;

    EXPECT_EQ(pool.live_leases(), 4ULL);
    EXPECT_EQ(pool.used_bytes(), (3ULL * kMediaBytes) + kSmallBytes);

    // Sentinel check proves all 3x 48 MiB + 1 MiB regions are disjoint and intact.
    EXPECT_EQ(media0_bytes[0], 0xA1U);
    EXPECT_EQ(media0_bytes[kMediaBytes - 1ULL], 0x1AU);
    EXPECT_EQ(inflight_bytes[0], 0xB2U);
    EXPECT_EQ(inflight_bytes[kSmallBytes - 1ULL], 0x2BU);
    EXPECT_EQ(media1_bytes[0], 0xC3U);
    EXPECT_EQ(media1_bytes[kMediaBytes - 1ULL], 0x3CU);
    EXPECT_EQ(media2_bytes[0], 0xD4U);
    EXPECT_EQ(media2_bytes[kMediaBytes - 1ULL], 0x4DU);

    EXPECT_EQ(pool.release_from_host(media0.handle), WARP_OK);
    EXPECT_EQ(pool.release_from_engine(inflight.handle), WARP_OK);
    EXPECT_EQ(pool.release_from_host(media1.handle), WARP_OK);
    EXPECT_EQ(pool.release_from_host(media2.handle), WARP_OK);
    EXPECT_EQ(pool.live_leases(), 0ULL);
    EXPECT_EQ(pool.used_bytes(), 0ULL);

    // Per-slab coalescing: full 64 MiB (slab 0) and full 128 MiB (slab 1) can be leased together.
    warp_staging_lease_t full_slab0{};
    warp_staging_lease_t full_slab1{};
    ASSERT_EQ(pool.acquire(64ULL * kMiB, full_slab0), WARP_OK);
    ASSERT_EQ(pool.acquire(128ULL * kMiB, full_slab1), WARP_OK);
    EXPECT_EQ(pool.used_bytes(), kMaxBytes);
    EXPECT_EQ(pool.release_from_host(full_slab0.handle), WARP_OK);
    EXPECT_EQ(pool.release_from_host(full_slab1.handle), WARP_OK);
    EXPECT_EQ(pool.live_leases(), 0ULL);
    EXPECT_EQ(pool.used_bytes(), 0ULL);

    // Fragmented release/coalescing across dynamically grown slab 1 (pre-reserved free_extents).
    ASSERT_EQ(pool.acquire(64ULL * kMiB, full_slab0), WARP_OK);
    std::vector<warp_staging_lease_t> frag_leases(30U);
    for (auto& lease : frag_leases) {
        ASSERT_EQ(pool.acquire(1ULL * kMiB, lease), WARP_OK);
    }
    for (size_t i = 0U; i < frag_leases.size(); i += 2U) {
        ASSERT_EQ(pool.release_from_host(frag_leases[i].handle), WARP_OK);
    }
    for (size_t i = 1U; i < frag_leases.size(); i += 2U) {
        ASSERT_EQ(pool.release_from_host(frag_leases[i].handle), WARP_OK);
    }
    EXPECT_EQ(pool.release_from_host(full_slab0.handle), WARP_OK);
    ASSERT_EQ(pool.acquire(128ULL * kMiB, full_slab1), WARP_OK);
    EXPECT_EQ(pool.release_from_host(full_slab1.handle), WARP_OK);
    EXPECT_EQ(pool.live_leases(), 0ULL);
    EXPECT_EQ(pool.used_bytes(), 0ULL);
}

TEST(StagingLeasePoolTest, DynamicGrowthCapEnforcementAndFailedAllocationRollback) {
    // 1. Default max_pool_bytes == 0 strictly caps capacity at initial pool_bytes.
    {
        constexpr uint64_t kCap = 4ULL * kMiB;
        std::atomic<uint32_t> calls{0U};
        StagingLeasePool fixed_pool(
            StagingPoolConfig{.pool_bytes = kCap, .max_slots = 16U, .pool_id = 5U},
            std::make_unique<HostStagingBacking>(budget_for_pool_bytes(16ULL * kMiB)),
            [&calls]() -> std::unique_ptr<StagingBacking> {
                calls.fetch_add(1U, std::memory_order_relaxed);
                return std::make_unique<HostStagingBacking>(budget_for_pool_bytes(16ULL * kMiB));
            });
        ASSERT_TRUE(fixed_pool.valid());
        EXPECT_EQ(fixed_pool.max_capacity_bytes(), kCap);
        EXPECT_EQ(fixed_pool.ensure_capacity_bytes(16ULL * kMiB), WARP_OK);
        EXPECT_EQ(fixed_pool.capacity_bytes(), kCap);
        EXPECT_EQ(fixed_pool.slab_count(), 1U);
        EXPECT_EQ(calls.load(), 0U);
        warp_staging_lease_t too_big{};
        EXPECT_EQ(fixed_pool.acquire(8ULL * kMiB, too_big), WARP_REFUSED_CAPACITY);
    }

    // 2. Explicit max_pool_bytes caps growth cleanly without exceeding max_pool_bytes.
    {
        constexpr uint64_t kInit = 4ULL * kMiB;
        constexpr uint64_t kMax = 12ULL * kMiB;
        StagingLeasePool capped_pool(
            StagingPoolConfig{
                .pool_bytes = kInit,
                .max_slots = 16U,
                .pool_id = 6U,
                .max_pool_bytes = kMax,
            },
            std::make_unique<HostStagingBacking>(budget_for_pool_bytes(16ULL * kMiB)));
        ASSERT_TRUE(capped_pool.valid());
        EXPECT_EQ(capped_pool.ensure_capacity_bytes(32ULL * kMiB), WARP_OK);
        EXPECT_EQ(capped_pool.capacity_bytes(), kMax);
        EXPECT_EQ(capped_pool.slab_count(), 2U);
        warp_staging_lease_t slab1_lease{};
        ASSERT_EQ(capped_pool.acquire(8ULL * kMiB, slab1_lease), WARP_OK);
        EXPECT_EQ(capped_pool.release_from_host(slab1_lease.handle), WARP_OK);
    }

    // 3. Failed allocation rollback leaves existing slabs and live leases intact, and allows retry.
    {
        constexpr uint64_t kInit = 4ULL * kMiB;
        constexpr uint64_t kMax = 16ULL * kMiB;
        auto tracker = std::make_shared<HostPinnedBudgetTracker>(
            budget_for_pool_bytes(kInit) + budget_for_pool_bytes(kMax - kInit));
        std::atomic<uint32_t> attempt{0U};
        StagingBackingFactory flaky_factory =
            [tracker, &attempt]() -> std::unique_ptr<StagingBacking> {
            const uint32_t n = attempt.fetch_add(1U, std::memory_order_relaxed);
            if (n == 0U) {
                return nullptr; // Simulate factory returning null.
            }
            if (n == 1U) {
                // Simulate backing allocation failure via tight budget tracker.
                return std::make_unique<HostStagingBacking>(64ULL * kKiB);
            }
            return std::make_unique<HostStagingBacking>(tracker);
        };

        StagingLeasePool pool(
            StagingPoolConfig{
                .pool_bytes = kInit,
                .max_slots = 16U,
                .pool_id = 7U,
                .max_pool_bytes = kMax,
            },
            std::make_unique<HostStagingBacking>(tracker), flaky_factory);
        ASSERT_TRUE(pool.valid());

        warp_staging_lease_t live{};
        ASSERT_EQ(pool.acquire(1ULL * kMiB, live), WARP_OK);
        std::memset(live.data, 0x5AU, static_cast<size_t>(live.capacity_bytes));

        // Attempt 0 (null factory) and attempt 1 (backing OOM) both fail without corrupting state.
        EXPECT_EQ(pool.ensure_capacity_bytes(12ULL * kMiB), WARP_ERR_OUT_OF_MEMORY);
        EXPECT_EQ(pool.capacity_bytes(), kInit);
        EXPECT_EQ(pool.slab_count(), 1U);
        EXPECT_EQ(pool.live_leases(), 1ULL);

        EXPECT_EQ(pool.ensure_capacity_bytes(12ULL * kMiB), WARP_ERR_OUT_OF_MEMORY);
        EXPECT_EQ(pool.capacity_bytes(), kInit);
        EXPECT_EQ(pool.slab_count(), 1U);
        EXPECT_EQ(pool.live_leases(), 1ULL);
        EXPECT_EQ(static_cast<const uint8_t*>(live.data)[0], 0x5AU);
        EXPECT_EQ(static_cast<const uint8_t*>(live.data)[(1ULL * kMiB) - 1ULL], 0x5AU);

        // Attempt 2 succeeds and expands to 12 MiB.
        ASSERT_EQ(pool.ensure_capacity_bytes(12ULL * kMiB), WARP_OK);
        EXPECT_EQ(pool.capacity_bytes(), 12ULL * kMiB);
        EXPECT_EQ(pool.slab_count(), 2U);

        warp_staging_lease_t big{};
        ASSERT_EQ(pool.acquire(8ULL * kMiB, big), WARP_OK);
        EXPECT_EQ(pool.release_from_host(big.handle), WARP_OK);
        EXPECT_EQ(pool.release_from_host(live.handle), WARP_OK);
        EXPECT_EQ(pool.live_leases(), 0ULL);
        EXPECT_EQ(pool.used_bytes(), 0ULL);
    }

    // 4. Invalid config: non-zero max_pool_bytes smaller than pool_bytes rejected cleanly.
    {
        StagingLeasePool bad_pool(
            StagingPoolConfig{
                .pool_bytes = 4ULL * kMiB,
                .max_slots = 16U,
                .pool_id = 8U,
                .max_pool_bytes = 2ULL * kMiB,
            },
            std::make_unique<HostStagingBacking>(budget_for_pool_bytes(4ULL * kMiB)));
        EXPECT_FALSE(bad_pool.valid());
        EXPECT_EQ(bad_pool.init_status(), WARP_ERR_INVALID_ARG);
    }
}

TEST(StagingLeasePoolTest, ConcurrentEnsureCapacityAcquireReleaseTsanClean) {
    constexpr uint64_t kInit = 2ULL * kMiB;
    constexpr uint64_t kMax = 14ULL * kMiB;
    auto tracker = std::make_shared<HostPinnedBudgetTracker>(
        budget_for_pool_bytes(kInit) + (3ULL * budget_for_pool_bytes(4ULL * kMiB)));

    StagingLeasePool pool(
        StagingPoolConfig{
            .pool_bytes = kInit,
            .max_slots = 256U,
            .pool_id = 9U,
            .max_pool_bytes = kMax,
        },
        std::make_unique<HostStagingBacking>(tracker),
        [tracker]() -> std::unique_ptr<StagingBacking> {
            return std::make_unique<HostStagingBacking>(tracker);
        });
    ASSERT_TRUE(pool.valid());

    std::atomic<bool> start{false};
    std::array<std::thread, 4> workers;
    for (size_t w = 0U; w < workers.size(); ++w) {
        workers[w] = std::thread([&pool, &start, w, kInit, kMax] {
            while (!start.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            for (int iter = 0; iter < 500; ++iter) {
                const uint64_t cap = pool.capacity_bytes();
                EXPECT_GE(cap, kInit);
                EXPECT_LE(cap, kMax);
                EXPECT_GE(pool.slab_count(), 1U);

                warp_staging_lease_t lease{};
                const uint64_t req = (static_cast<uint64_t>((iter + static_cast<int>(w)) % 4) + 1U) *
                                     (64ULL * kKiB);
                if (pool.acquire(req, lease) == WARP_OK) {
                    auto* const bytes = static_cast<uint8_t*>(lease.data);
                    const auto tag = static_cast<uint8_t>((w * 37U + static_cast<size_t>(iter)) &
                                                          0xFFU);
                    bytes[0] = tag;
                    bytes[lease.capacity_bytes - 1ULL] = tag;
                    EXPECT_EQ(bytes[0], tag);
                    EXPECT_EQ(bytes[lease.capacity_bytes - 1ULL], tag);
                    EXPECT_EQ(pool.release_from_host(lease.handle), WARP_OK);
                }
            }
        });
    }

    start.store(true, std::memory_order_release);
    for (const uint64_t target : std::array<uint64_t, 3>{6ULL * kMiB, 10ULL * kMiB, kMax}) {
        EXPECT_EQ(pool.ensure_capacity_bytes(target), WARP_OK);
        std::this_thread::yield();
    }
    for (std::thread& t : workers) {
        t.join();
    }

    EXPECT_EQ(pool.capacity_bytes(), kMax);
    EXPECT_EQ(pool.slab_count(), 4U);
    EXPECT_EQ(pool.live_leases(), 0ULL);
    EXPECT_EQ(pool.used_bytes(), 0ULL);
}

// ---- ControlChannel ----

TEST(ControlChannelTest, PriorityControlsDeliveredWhileOutboundRingIsFull) {
    SpscRing ring(8ULL);
    for (uint64_t i = 0ULL; i < 8ULL; ++i) {
        ASSERT_TRUE(ring.try_push(make_test_event(i)));
    }
    ASSERT_EQ(ring.free_space_producer(), 0ULL);

    ControlChannel<uint64_t> channel;
    std::atomic<bool> scheduler_waiting{false};
    std::atomic<uint64_t> cancelled_id{0ULL};
    std::atomic<uint64_t> answer_now_id{0ULL};
    std::atomic<bool> saw_shutdown{false};
    std::atomic<size_t> submits_drained{0U};

    std::thread scheduler([&] {
        std::vector<ControlCommand> controls;
        while (!saw_shutdown.load(std::memory_order_relaxed)) {
            scheduler_waiting.store(true, std::memory_order_release);
            // Backpressured: wake_on_submit=false while outbound ring is full.
            const ControlWaitResult wait_res =
                channel.wait_for_work_or_space(std::chrono::seconds(2), /*wake_on_submit=*/false);
            ASSERT_TRUE(wait_res.any());

            controls.clear();
            (void)channel.drain_controls(controls);
            for (auto& cmd : controls) {
                if (cmd.kind == ControlCommandKind::Cancel) {
                    cancelled_id.store(cmd.request_id, std::memory_order_release);
                } else if (cmd.kind == ControlCommandKind::AnswerNow) {
                    answer_now_id.store(cmd.request_id, std::memory_order_release);
                } else if (cmd.kind == ControlCommandKind::CacheClear) {
                    if (cmd.completion != nullptr) {
                        cmd.completion->set_value(WARP_OK);
                    }
                } else if (cmd.kind == ControlCommandKind::Shutdown) {
                    saw_shutdown.store(true, std::memory_order_release);
                }
            }
            if (ring.free_space_producer() > 0ULL) {
                std::vector<uint64_t> submits;
                submits_drained.fetch_add(channel.drain_submits(submits),
                                          std::memory_order_relaxed);
            }
        }
    });

    while (!scheduler_waiting.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));

    // Enqueue submits while ring is full: scheduler must NOT admit them yet.
    EXPECT_TRUE(channel.push_submit(101ULL));
    EXPECT_TRUE(channel.push_submit(102ULL));

    // Send Cancel, AnswerNow, and synchronous CacheClear while ring remains 100% full.
    channel.push_control(ControlCommand::make_cancel(42ULL));
    channel.push_control(ControlCommand::make_answer_now(99ULL));

    auto cache_promise = std::make_shared<std::promise<warp_status_t>>();
    auto cache_future = cache_promise->get_future();
    channel.push_control(ControlCommand::make_cache_clear({}, cache_promise));
    ASSERT_EQ(cache_future.wait_for(std::chrono::milliseconds(500)), std::future_status::ready);
    EXPECT_EQ(cache_future.get(), WARP_OK);
    EXPECT_EQ(cancelled_id.load(std::memory_order_acquire), 42ULL);
    EXPECT_EQ(answer_now_id.load(std::memory_order_acquire), 99ULL);
    EXPECT_EQ(submits_drained.load(std::memory_order_acquire), 0U);
    EXPECT_EQ(channel.pending_submit_count(), 2U);

    // Shutdown completes immediately even with the outbound ring still 100% saturated.
    channel.request_shutdown();
    scheduler.join();
    EXPECT_TRUE(saw_shutdown.load(std::memory_order_acquire));

    // Submissions after shutdown are rejected cleanly.
    EXPECT_FALSE(channel.push_submit(103ULL));
}

TEST(ControlChannelTest, SpaceAvailableWakesBackpressuredScheduler) {
    SpscRing ring(16ULL);
    ControlChannel<uint64_t> channel;
    constexpr uint64_t kTotal = 64ULL;

    std::atomic<bool> stalled_once{false};

    std::thread scheduler([&] {
        uint64_t pushed = 0ULL;
        while (pushed < kTotal) {
            channel.clear_space_pending();
            if (ring.free_space_producer() == 0ULL) {
                stalled_once.store(true, std::memory_order_release);
                const ControlWaitResult res = channel.wait_for_work_or_space(
                    std::chrono::seconds(2), /*wake_on_submit=*/false);
                ASSERT_TRUE(res.space_available || res.shutdown_requested);
                continue;
            }
            ASSERT_TRUE(ring.try_push(make_test_event(pushed)));
            ++pushed;
        }
    });

    while (!stalled_once.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));

    std::array<warp_event_t, 8> out{};
    uint64_t drained = 0ULL;
    while (drained < kTotal) {
        const size_t got = ring.drain_batch(out);
        if (got > 0U) {
            channel.notify_space_available();
            for (size_t i = 0U; i < got; ++i) {
                expect_event_matches(out[i], drained + i);
            }
            drained += got;
        } else {
            std::this_thread::yield();
        }
    }

    scheduler.join();
    EXPECT_EQ(drained, kTotal);
}

} // namespace
} // namespace warp::core
