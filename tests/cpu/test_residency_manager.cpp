#include "fake_vmm_driver.hpp"
#include "warp.h"
#include "warp/core/residency_manager.hpp"
#include "warp/host_memory.hpp"
#include "warp/vmm_arenas.hpp"
#include "warp/vmm_moe_arena.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace warp::core {
namespace {

using vmm_test::create_reservoir_or_fail;
using vmm_test::FakeVmmDriver;
using vmm_test::make_stream;
using vmm_test::VmmOp;

struct MockMlockState {
    std::mutex mu;
    uint64_t rlimit_bytes = std::numeric_limits<uint64_t>::max();
    uint64_t vm_lck_bytes = 0ULL;
    int mlock_errno = 0;
    uint64_t mlock_calls = 0ULL;
    uint64_t munlock_calls = 0ULL;
    uint64_t munmap_calls = 0ULL;
    std::vector<std::string> events;

    [[nodiscard]] HostMlockOps make_ops() noexcept {
        HostMlockOps ops{};
        ops.ctx = reinterpret_cast<HostMlockContext*>(this);
        ops.mlock_fn = &thunk_mlock;
        ops.munlock_fn = &thunk_munlock;
        ops.munmap_fn = &thunk_munmap;
        ops.query_rlimit_memlock = &thunk_rlimit;
        ops.query_vm_lck = &thunk_vmlck;
        return ops;
    }

  private:
    static MockMlockState* self(HostMlockContext* ctx) noexcept {
        return reinterpret_cast<MockMlockState*>(ctx);
    }

    static int thunk_mlock(HostMlockContext* ctx, const std::byte* /*addr*/, size_t len) noexcept {
        MockMlockState* s = self(ctx);
        const std::scoped_lock lock(s->mu);
        ++s->mlock_calls;
        s->events.emplace_back("mlock");
        if (s->mlock_errno != 0) {
            errno = s->mlock_errno;
            return -1;
        }
        s->vm_lck_bytes += static_cast<uint64_t>(len);
        return 0;
    }

    static int thunk_munlock(HostMlockContext* ctx, const std::byte* /*addr*/,
                             size_t len) noexcept {
        MockMlockState* s = self(ctx);
        const std::scoped_lock lock(s->mu);
        ++s->munlock_calls;
        s->events.emplace_back("munlock");
        s->vm_lck_bytes = sat_sub_u64(s->vm_lck_bytes, static_cast<uint64_t>(len));
        return 0;
    }

    static int thunk_munmap(HostMlockContext* ctx, std::byte* addr, size_t len) noexcept {
        MockMlockState* s = self(ctx);
        {
            const std::scoped_lock lock(s->mu);
            ++s->munmap_calls;
            s->events.emplace_back("munmap");
        }
        return ::munmap(addr, len);
    }

    static uint64_t thunk_rlimit(HostMlockContext* ctx) noexcept {
        MockMlockState* s = self(ctx);
        const std::scoped_lock lock(s->mu);
        return s->rlimit_bytes;
    }

    static uint64_t thunk_vmlck(HostMlockContext* ctx) {
        MockMlockState* s = self(ctx);
        const std::scoped_lock lock(s->mu);
        return s->vm_lck_bytes;
    }
};

struct FakeResidencyBackend {
    FakeVmmDriver driver;
    StreamQuiescer quiescer;
    HostPinnedBudgetTracker tracker;
    MockMlockState mlock_state;

    std::mutex mem_mu;
    std::unordered_map<VmmPhysHandle, std::vector<std::byte>> phys_pages;
    uint64_t quiesce_calls = 0ULL;
    uint64_t d2h_calls = 0ULL;
    uint64_t h2d_calls = 0ULL;
    warp_status_t next_quiesce_status = WARP_OK;
    warp_status_t next_d2h_status = WARP_OK;
    warp_status_t next_h2d_status = WARP_OK;

    explicit FakeResidencyBackend(uint64_t host_budget_bytes = 128ULL * kMiB)
        : quiescer(driver.make_ops()),
          tracker(host_budget_bytes, 1ULL, []() noexcept { return 0ULL; }) {}

    [[nodiscard]] ResidencyOps make_ops() noexcept {
        return ResidencyOps{
            .ctx = reinterpret_cast<ResidencyOpsContext*>(this),
            .quiesce_fn = &thunk_quiesce,
            .copy_d2h_fn = &thunk_d2h,
            .copy_h2d_fn = &thunk_h2d,
            .reserve_mlocked_fn = &thunk_reserve_mlocked,
        };
    }

    // Fills every mapped page of `arena` with a deterministic non-zero byte pattern.
    void write_pattern(const VirtualArena& arena, uint8_t seed) {
        const std::scoped_lock lock(mem_mu);
        for (size_t p = 0U; p < arena.usable_pages(); ++p) {
            const VmmPhysHandle h = arena.page_handle(p);
            ASSERT_NE(h, 0ULL);
            std::vector<std::byte>& page = phys_pages[h];
            page.resize(kVmmPageBytes);
            for (size_t i = 0U; i < page.size(); ++i) {
                const auto val =
                    static_cast<uint8_t>(((seed + p * 37U + (i >> 8U) * 13U + (i & 0xFFU)) | 1U));
                page[i] = static_cast<std::byte>(val);
            }
        }
    }

    // Overwrites all physical backing pages with 0xDD sentinel garbage (proves H2D fully restores).
    void poison_all_physical_pages(std::byte sentinel = std::byte{0xDD}) {
        const std::scoped_lock lock(mem_mu);
        for (auto& [handle, page] : phys_pages) {
            (void)handle;
            std::ranges::fill(page, sentinel);
        }
    }

    [[nodiscard]] std::vector<std::byte> read_arena_bytes(const VirtualArena& arena) {
        const std::scoped_lock lock(mem_mu);
        std::vector<std::byte> out(arena.usable_bytes(), std::byte{0xAA});
        for (size_t p = 0U; p < arena.usable_pages(); ++p) {
            const VmmPhysHandle h = arena.page_handle(p);
            const auto it = phys_pages.find(h);
            if (it != phys_pages.end() && it->second.size() == kVmmPageBytes) {
                std::memcpy(out.data() + (p * kVmmPageBytes), it->second.data(), kVmmPageBytes);
            }
        }
        return out;
    }

  private:
    static FakeResidencyBackend* self(ResidencyOpsContext* ctx) noexcept {
        return reinterpret_cast<FakeResidencyBackend*>(ctx);
    }

    static warp_status_t thunk_quiesce(ResidencyOpsContext* ctx) noexcept {
        FakeResidencyBackend* b = self(ctx);
        {
            const std::scoped_lock lock(b->mem_mu);
            ++b->quiesce_calls;
            if (b->next_quiesce_status != WARP_OK) {
                return std::exchange(b->next_quiesce_status, WARP_OK);
            }
        }
        return b->quiescer.quiesce_and_run([]() noexcept { return WARP_OK; });
    }

    static warp_status_t thunk_d2h(ResidencyOpsContext* ctx, std::byte* dst_host,
                                   VmmDevicePtr src_va, size_t bytes) noexcept {
        FakeResidencyBackend* b = self(ctx);
        const std::scoped_lock lock(b->mem_mu);
        ++b->d2h_calls;
        if (b->next_d2h_status != WARP_OK) {
            return std::exchange(b->next_d2h_status, WARP_OK);
        }
        if ((bytes % kVmmPageBytes) != 0U) {
            return WARP_ERR_INVALID_ARG;
        }
        const size_t pages = bytes / kVmmPageBytes;
        for (size_t p = 0U; p < pages; ++p) {
            const VmmDevicePtr page_va = src_va + (p * kVmmPageBytes);
            const auto prot = b->driver.mapping_prot(page_va);
            const auto handle = b->driver.mapping_handle(page_va);
            if (!prot.has_value() || *prot != VmmAccessProt::ReadWrite || !handle.has_value()) {
                return WARP_ERR_CUDA;
            }
            const auto it = b->phys_pages.find(*handle);
            if (it == b->phys_pages.end() || it->second.size() != kVmmPageBytes) {
                return WARP_ERR_INTERNAL;
            }
            std::memcpy(dst_host + (p * kVmmPageBytes), it->second.data(), kVmmPageBytes);
        }
        return WARP_OK;
    }

    static warp_status_t thunk_h2d(ResidencyOpsContext* ctx, VmmDevicePtr dst_va,
                                   const std::byte* src_host, size_t bytes) noexcept {
        FakeResidencyBackend* b = self(ctx);
        const std::scoped_lock lock(b->mem_mu);
        ++b->h2d_calls;
        if (b->next_h2d_status != WARP_OK) {
            return std::exchange(b->next_h2d_status, WARP_OK);
        }
        if ((bytes % kVmmPageBytes) != 0U) {
            return WARP_ERR_INVALID_ARG;
        }
        const size_t pages = bytes / kVmmPageBytes;
        for (size_t p = 0U; p < pages; ++p) {
            const VmmDevicePtr page_va = dst_va + (p * kVmmPageBytes);
            const auto prot = b->driver.mapping_prot(page_va);
            const auto handle = b->driver.mapping_handle(page_va);
            if (!prot.has_value() || *prot != VmmAccessProt::ReadWrite || !handle.has_value()) {
                return WARP_ERR_CUDA;
            }
            std::vector<std::byte>& dst_page = b->phys_pages[*handle];
            dst_page.resize(kVmmPageBytes, std::byte{0xDD});
            std::memcpy(dst_page.data(), src_host + (p * kVmmPageBytes), kVmmPageBytes);
        }
        return WARP_OK;
    }

    static HostMlockedOutcome thunk_reserve_mlocked(ResidencyOpsContext* ctx, size_t bytes) {
        FakeResidencyBackend* b = self(ctx);
        const HostMlockOps ops = b->mlock_state.make_ops();
        return b->tracker.reserve_mlocked(bytes, &ops);
    }
};

TEST(ModelResidencyManagerTest, FullLifecycleRepeatedParkUnparkBitExactAndZeroTaxAccounting) {
    FakeResidencyBackend backend(128ULL * kMiB);
    ASSERT_EQ(backend.quiescer.register_stream(make_stream(0x10U)), WARP_OK);

    {
        auto reservoir = create_reservoir_or_fail(backend.driver, 16ULL);
        ASSERT_NE(reservoir, nullptr);

        constexpr size_t kArenaPages = 4U;
        constexpr uint64_t kArenaBytes = kArenaPages * kVmmPageBytes;
        auto arena_out = VirtualArena::create(*reservoir, backend.quiescer,
                                              VirtualArenaConfig{.virtual_bytes = kArenaBytes,
                                                                 .trailing_guard_pages = 1U,
                                                                 .internal_guard_pages = {}});
        ASSERT_TRUE(arena_out.ok());
        VirtualArena arena = std::move(*arena_out.value);
        ASSERT_EQ(arena.map_range(0U, kArenaPages), WARP_OK);

        const VmmDevicePtr immutable_va = arena.base_va();
        backend.write_pattern(arena, 0x5AU);
        const std::vector<std::byte> expected_bytes = backend.read_arena_bytes(arena);

        uint32_t parked_cb_count = 0U;
        uint32_t reactivated_cb_count = 0U;

        ModelResidencyManager mgr(backend.make_ops());
        ASSERT_EQ(mgr.register_model("cls-a", &arena, kArenaBytes,
                                     ResidencyCallbacks{
                                         .on_before_park = {},
                                         .on_weights_parked = [&] { ++parked_cb_count; },
                                         .on_weights_reactivated =
                                             [&]() noexcept {
                                                 ++reactivated_cb_count;
                                                 return WARP_OK;
                                             },
                                     }),
                  WARP_OK);

        // Idempotent active -> active no-op does zero transfers.
        EXPECT_EQ(mgr.set_residency("cls-a", WARP_RESIDENCY_VRAM_ACTIVE, /*in_flight=*/2U),
                  WARP_OK);
        EXPECT_EQ(backend.d2h_calls, 0ULL);
        EXPECT_EQ(backend.h2d_calls, 0ULL);

        for (uint32_t cycle = 1U; cycle <= 3U; ++cycle) {
            backend.mlock_state.events.clear();
            ASSERT_EQ(mgr.park("cls-a", 0U), WARP_OK) << "cycle " << cycle;

            // Physical pages returned to shared reservoir; base_va strictly preserved.
            EXPECT_EQ(arena.base_va(), immutable_va);
            EXPECT_EQ(arena.mapped_pages(), 0U);
            EXPECT_EQ(reservoir->in_use_pages(), 0U);
            EXPECT_EQ(parked_cb_count, cycle);

            // HostMlocked accounting: 0 B pinned/36 and 0 B pinned/512!
            EXPECT_EQ(backend.tracker.active_parked_bytes(), kArenaBytes);
            EXPECT_EQ(backend.tracker.active_mlocked_bytes(), kArenaBytes);
            EXPECT_EQ(backend.tracker.active_pinned_bytes(), 0ULL);
            EXPECT_EQ(backend.tracker.active_driver_ram_overhead_bytes(), 0ULL);
            EXPECT_EQ(backend.tracker.active_mmu_vram_overhead_bytes(), 0ULL);

            const auto info = mgr.query("cls-a");
            ASSERT_TRUE(info.has_value());
            EXPECT_EQ(info->residency, WARP_RESIDENCY_RAM_PARKED);
            EXPECT_EQ(info->vram_weights_bytes, 0ULL);
            EXPECT_EQ(info->host_parked_bytes, kArenaBytes);
            EXPECT_EQ(info->host_mlocked_bytes, kArenaBytes);
            EXPECT_TRUE(info->is_mlocked);

            // Idempotent parked -> parked no-op.
            const uint64_t d2h_before = backend.d2h_calls;
            EXPECT_EQ(mgr.park("cls-a", 0U), WARP_OK);
            EXPECT_EQ(backend.d2h_calls, d2h_before);

            // Poison all physical backing pages with sentinel 0xDD before unpark.
            backend.poison_all_physical_pages(std::byte{0xDD});

            ASSERT_EQ(mgr.unpark("cls-a"), WARP_OK) << "cycle " << cycle;
            EXPECT_EQ(arena.base_va(), immutable_va);
            EXPECT_EQ(arena.mapped_pages(), kArenaPages);
            EXPECT_EQ(reservoir->in_use_pages(), kArenaPages);
            EXPECT_EQ(reactivated_cb_count, cycle);

            // Strict munlock-before-munmap order and full reconciliation to 0 while active.
            ASSERT_EQ(backend.mlock_state.events.size(), 3U);
            EXPECT_EQ(backend.mlock_state.events[0], "mlock");
            EXPECT_EQ(backend.mlock_state.events[1], "munlock");
            EXPECT_EQ(backend.mlock_state.events[2], "munmap");
            EXPECT_EQ(backend.tracker.active_parked_bytes(), 0ULL);
            EXPECT_EQ(backend.tracker.active_mlocked_bytes(), 0ULL);
            EXPECT_EQ(backend.mlock_state.vm_lck_bytes, 0ULL);

            const auto active_info = mgr.query("cls-a");
            ASSERT_TRUE(active_info.has_value());
            EXPECT_EQ(active_info->residency, WARP_RESIDENCY_VRAM_ACTIVE);
            EXPECT_EQ(active_info->vram_weights_bytes, kArenaBytes);
            EXPECT_EQ(active_info->host_parked_bytes, 0ULL);
            EXPECT_EQ(active_info->host_mlocked_bytes, 0ULL);
            EXPECT_FALSE(active_info->is_mlocked);

            const std::vector<std::byte> restored = backend.read_arena_bytes(arena);
            EXPECT_EQ(restored, expected_bytes) << "bit-exact mismatch on cycle " << cycle;
        }

        // Park and then unload directly from RAM_PARKED -> releases HostMlocked cleanly.
        ASSERT_EQ(mgr.park("cls-a", 0U), WARP_OK);
        EXPECT_EQ(backend.tracker.active_parked_bytes(), kArenaBytes);
        ASSERT_EQ(mgr.set_residency("cls-a", WARP_RESIDENCY_UNLOADED, 0U), WARP_OK);
        EXPECT_EQ(backend.tracker.active_parked_bytes(), 0ULL);
        EXPECT_EQ(backend.tracker.active_mlocked_bytes(), 0ULL);
        EXPECT_EQ(mgr.model_count(), 0U);
        EXPECT_EQ(mgr.set_residency("cls-a", WARP_RESIDENCY_UNLOADED, 0U), WARP_ERR_NOT_FOUND);
        EXPECT_EQ(mgr.park("missing", 0U), WARP_ERR_NOT_FOUND);
        EXPECT_EQ(mgr.unpark("missing"), WARP_ERR_NOT_FOUND);

        const ResidencySummary sum = mgr.summary();
        EXPECT_EQ(sum.active_host_parked_bytes, 0ULL);
        EXPECT_EQ(sum.peak_host_parked_bytes, kArenaBytes);
        EXPECT_EQ(sum.active_host_mlocked_bytes, 0ULL);
        EXPECT_EQ(sum.peak_host_mlocked_bytes, kArenaBytes);
    }
    backend.driver.expect_zero_leaks();
}

TEST(ModelResidencyManagerTest, SoftDegradesUnderNarrow8MiBRlimitMemlock) {
    FakeResidencyBackend backend(128ULL * kMiB);
    backend.mlock_state.rlimit_bytes = 8ULL * kMiB;
    ASSERT_EQ(backend.quiescer.register_stream(make_stream(0x20U)), WARP_OK);

    {
        auto reservoir = create_reservoir_or_fail(backend.driver, 16ULL);
        ASSERT_NE(reservoir, nullptr);

        // 12 MiB > 8 MiB RLIMIT_MEMLOCK -> must soft-degrade cleanly with is_mlocked == false.
        constexpr size_t kArenaPages = 6U;
        constexpr uint64_t kArenaBytes = kArenaPages * kVmmPageBytes;
        auto arena_out = VirtualArena::create(*reservoir, backend.quiescer,
                                              VirtualArenaConfig{.virtual_bytes = kArenaBytes,
                                                                 .trailing_guard_pages = 1U,
                                                                 .internal_guard_pages = {}});
        ASSERT_TRUE(arena_out.ok());
        VirtualArena arena = std::move(*arena_out.value);
        ASSERT_EQ(arena.map_range(0U, kArenaPages), WARP_OK);

        backend.write_pattern(arena, 0x33U);
        const std::vector<std::byte> expected = backend.read_arena_bytes(arena);

        ModelResidencyManager mgr(backend.make_ops());
        ASSERT_EQ(mgr.register_model("soft-model", &arena, kArenaBytes), WARP_OK);

        ASSERT_EQ(mgr.park("soft-model", 0U), WARP_OK);
        EXPECT_EQ(backend.mlock_state.mlock_calls, 0ULL);
        EXPECT_EQ(backend.tracker.active_mlocked_bytes(), 0ULL);
        EXPECT_EQ(backend.tracker.active_parked_bytes(), kArenaBytes);
        EXPECT_EQ(backend.tracker.active_pinned_bytes(), 0ULL);
        EXPECT_EQ(backend.tracker.active_driver_ram_overhead_bytes(), 0ULL);
        EXPECT_EQ(backend.tracker.active_mmu_vram_overhead_bytes(), 0ULL);

        const auto info = mgr.query("soft-model");
        ASSERT_TRUE(info.has_value());
        EXPECT_EQ(info->residency, WARP_RESIDENCY_RAM_PARKED);
        EXPECT_EQ(info->host_parked_bytes, kArenaBytes);
        EXPECT_EQ(info->host_mlocked_bytes, 0ULL);
        EXPECT_FALSE(info->is_mlocked);
        const ResidencySummary soft_sum = mgr.summary();
        EXPECT_EQ(soft_sum.active_host_parked_bytes, kArenaBytes);
        EXPECT_EQ(soft_sum.active_host_mlocked_bytes, 0ULL);

        backend.poison_all_physical_pages(std::byte{0xEE});
        ASSERT_EQ(mgr.unpark("soft-model"), WARP_OK);

        EXPECT_EQ(backend.mlock_state.munlock_calls, 0ULL);
        EXPECT_EQ(backend.mlock_state.munmap_calls, 1ULL);
        EXPECT_EQ(backend.tracker.active_parked_bytes(), 0ULL);
        EXPECT_EQ(backend.read_arena_bytes(arena), expected);
    }
    backend.driver.expect_zero_leaks();
}

TEST(ModelResidencyManagerTest, BusyNonParkableAndFailureRollbacksLeakZeroPages) {
    FakeResidencyBackend backend(16ULL * kMiB);
    ASSERT_EQ(backend.quiescer.register_stream(make_stream(0x30U)), WARP_OK);

    {
        auto reservoir = create_reservoir_or_fail(backend.driver, 16ULL);
        ASSERT_NE(reservoir, nullptr);

        constexpr size_t kArenaPages = 4U;
        constexpr uint64_t kArenaBytes = kArenaPages * kVmmPageBytes;
        auto arena_out = VirtualArena::create(*reservoir, backend.quiescer,
                                              VirtualArenaConfig{.virtual_bytes = kArenaBytes,
                                                                 .trailing_guard_pages = 1U,
                                                                 .internal_guard_pages = {}});
        ASSERT_TRUE(arena_out.ok());
        VirtualArena arena = std::move(*arena_out.value);
        ASSERT_EQ(arena.map_range(0U, kArenaPages), WARP_OK);
        backend.write_pattern(arena, 0x71U);
        const std::vector<std::byte> expected = backend.read_arena_bytes(arena);

        bool fail_reactivate = false;
        ModelResidencyManager mgr(backend.make_ops());
        ASSERT_EQ(mgr.register_model(
                      "parkable", &arena, kArenaBytes,
                      ResidencyCallbacks{
                          .on_before_park = {},
                          .on_weights_parked = {},
                          .on_weights_reactivated =
                              [&]() noexcept { return fail_reactivate ? WARP_ERR_CUDA : WARP_OK; },
                      }),
                  WARP_OK);
        ASSERT_EQ(mgr.register_model("non-parkable", nullptr, kArenaBytes), WARP_OK);

        // 1. Non-parkable model (arena == nullptr) -> WARP_ERR_UNSUPPORTED.
        EXPECT_EQ(mgr.park("non-parkable", 0U), WARP_ERR_UNSUPPORTED);

        // 2. Active in-flight requests -> WARP_ERR_BUSY on park and unload without side effects.
        const uint64_t quiesce_before = backend.quiesce_calls;
        EXPECT_EQ(mgr.park("parkable", /*in_flight=*/1U), WARP_ERR_BUSY);
        EXPECT_EQ(mgr.prepare_unload("parkable", /*in_flight=*/1U), WARP_ERR_BUSY);
        EXPECT_EQ(backend.quiesce_calls, quiesce_before);
        EXPECT_EQ(arena.mapped_pages(), kArenaPages);
        EXPECT_EQ(mgr.residency("parkable"), WARP_RESIDENCY_VRAM_ACTIVE);

        // 3. D2H failure during park rolls back HostMlocked and preserves VRAM_ACTIVE.
        backend.next_d2h_status = WARP_ERR_CUDA;
        EXPECT_EQ(mgr.park("parkable", 0U), WARP_ERR_CUDA);
        EXPECT_EQ(backend.tracker.active_parked_bytes(), 0ULL);
        EXPECT_EQ(arena.mapped_pages(), kArenaPages);
        EXPECT_EQ(mgr.residency("parkable"), WARP_RESIDENCY_VRAM_ACTIVE);

        // 4. VMM unmap_range fault on call 1 (zero pages unmapped) rolls back HostMlocked and
        // preserves VRAM_ACTIVE.
        backend.driver.inject_fault(VmmOp::MemUnmap, 1ULL, WARP_ERR_CUDA);
        EXPECT_EQ(mgr.park("parkable", 0U), WARP_ERR_CUDA);
        EXPECT_EQ(backend.tracker.active_parked_bytes(), 0ULL);
        EXPECT_EQ(arena.mapped_pages(), kArenaPages);
        EXPECT_EQ(mgr.residency("parkable"), WARP_RESIDENCY_VRAM_ACTIVE);
        EXPECT_EQ(backend.read_arena_bytes(arena), expected);

        // 4b. VMM unmap_range fault on call 2 (page 1 -> partial unmap, page 0 already zeroed!):
        // MUST preserve intact HostMlocked backup, NOT leave model VRAM_ACTIVE with zeroed weights,
        // best-effort unmap remaining pages, transition to RAM_PARKED, and allow subsequent
        // unpark() to recover bit-exact weights!
        {
            uint32_t partial_parked_cb = 0U;
            uint32_t partial_react_cb = 0U;
            ModelResidencyManager partial_mgr(backend.make_ops());
            ASSERT_EQ(
                partial_mgr.register_model("partial-park", &arena, kArenaBytes,
                                           ResidencyCallbacks{
                                               .on_before_park = {},
                                               .on_weights_parked = [&] { ++partial_parked_cb; },
                                               .on_weights_reactivated =
                                                   [&]() noexcept {
                                                       ++partial_react_cb;
                                                       return WARP_OK;
                                                   },
                                           }),
                WARP_OK);

            backend.driver.inject_fault(VmmOp::MemUnmap, 2ULL, WARP_ERR_CUDA);
            EXPECT_EQ(partial_mgr.park("partial-park", 0U), WARP_ERR_CUDA);

            EXPECT_EQ(partial_parked_cb, 1U);
            EXPECT_EQ(partial_mgr.residency("partial-park"), WARP_RESIDENCY_RAM_PARKED);
            const auto pinfo = partial_mgr.query("partial-park");
            ASSERT_TRUE(pinfo.has_value());
            EXPECT_EQ(pinfo->residency, WARP_RESIDENCY_RAM_PARKED);
            EXPECT_EQ(pinfo->vram_weights_bytes, 0ULL);
            EXPECT_EQ(pinfo->host_parked_bytes, kArenaBytes);
            EXPECT_EQ(pinfo->host_mlocked_bytes, kArenaBytes);
            EXPECT_EQ(backend.tracker.active_parked_bytes(), kArenaBytes);
            EXPECT_EQ(arena.mapped_pages(), 0U);
            EXPECT_EQ(reservoir->in_use_pages(), 0U);

            // Poison all physical pages, then unpark() -> MUST recover bit-exact weights!
            backend.poison_all_physical_pages(std::byte{0xBB});
            ASSERT_EQ(partial_mgr.unpark("partial-park"), WARP_OK);
            EXPECT_EQ(partial_react_cb, 1U);
            EXPECT_EQ(partial_mgr.residency("partial-park"), WARP_RESIDENCY_VRAM_ACTIVE);
            EXPECT_EQ(arena.mapped_pages(), kArenaPages);
            EXPECT_EQ(reservoir->in_use_pages(), kArenaPages);
            EXPECT_EQ(backend.tracker.active_parked_bytes(), 0ULL);
            EXPECT_EQ(backend.read_arena_bytes(arena), expected);
            ASSERT_EQ(partial_mgr.prepare_unload("partial-park", 0U), WARP_OK);
        }

        // 5. Park succeeds cleanly; trim reservoir free pool so unpark must call MemCreate.
        ASSERT_EQ(mgr.park("parkable", 0U), WARP_OK);
        ASSERT_EQ(reservoir->trim_free_pool(0U), WARP_OK);
        EXPECT_EQ(reservoir->in_use_pages(), 0U);
        EXPECT_EQ(reservoir->free_pool_pages(), 0U);

        // 6. VMM OOM on 3rd page during unpark -> rolls back with 0 leaked pages, stays RAM_PARKED.
        backend.driver.inject_fault(VmmOp::MemCreate, 3ULL, WARP_ERR_OUT_OF_MEMORY);
        EXPECT_EQ(mgr.unpark("parkable"), WARP_ERR_OUT_OF_MEMORY);
        EXPECT_EQ(arena.mapped_pages(), 0U);
        EXPECT_EQ(reservoir->in_use_pages(), 0U);
        EXPECT_EQ(backend.tracker.active_parked_bytes(), kArenaBytes);
        EXPECT_EQ(mgr.residency("parkable"), WARP_RESIDENCY_RAM_PARKED);

        // 7. H2D copy failure during unpark -> unmaps all pages (0 leaks!), stays RAM_PARKED.
        backend.next_h2d_status = WARP_ERR_CUDA;
        EXPECT_EQ(mgr.unpark("parkable"), WARP_ERR_CUDA);
        EXPECT_EQ(arena.mapped_pages(), 0U);
        EXPECT_EQ(reservoir->in_use_pages(), 0U);
        EXPECT_EQ(backend.tracker.active_parked_bytes(), kArenaBytes);
        EXPECT_EQ(mgr.residency("parkable"), WARP_RESIDENCY_RAM_PARKED);

        // 8. on_weights_reactivated failure -> unmaps all pages (0 leaks!), stays RAM_PARKED.
        fail_reactivate = true;
        EXPECT_EQ(mgr.unpark("parkable"), WARP_ERR_CUDA);
        EXPECT_EQ(arena.mapped_pages(), 0U);
        EXPECT_EQ(reservoir->in_use_pages(), 0U);
        EXPECT_EQ(backend.tracker.active_parked_bytes(), kArenaBytes);
        EXPECT_EQ(mgr.residency("parkable"), WARP_RESIDENCY_RAM_PARKED);
        fail_reactivate = false;

        // 9. Clean recovery: unpark succeeds bit-exact after all prior injected faults!
        backend.poison_all_physical_pages(std::byte{0xCC});
        ASSERT_EQ(mgr.unpark("parkable"), WARP_OK);
        EXPECT_EQ(arena.mapped_pages(), kArenaPages);
        EXPECT_EQ(reservoir->in_use_pages(), kArenaPages);
        EXPECT_EQ(backend.tracker.active_parked_bytes(), 0ULL);
        EXPECT_EQ(backend.read_arena_bytes(arena), expected);
    }
    backend.driver.expect_zero_leaks();
}

TEST(ModelResidencyManagerTest, ConcurrentStateQueriesDuringTransitionsAreRaceFree) {
    FakeResidencyBackend backend(128ULL * kMiB);
    ASSERT_EQ(backend.quiescer.register_stream(make_stream(0x40U)), WARP_OK);

    {
        auto reservoir = create_reservoir_or_fail(backend.driver, 32ULL);
        ASSERT_NE(reservoir, nullptr);

        constexpr size_t kPages = 2U;
        constexpr uint64_t kBytes = kPages * kVmmPageBytes;

        auto a1_out = VirtualArena::create(*reservoir, backend.quiescer,
                                           VirtualArenaConfig{.virtual_bytes = kBytes,
                                                              .trailing_guard_pages = 1U,
                                                              .internal_guard_pages = {}});
        auto a2_out = VirtualArena::create(*reservoir, backend.quiescer,
                                           VirtualArenaConfig{.virtual_bytes = kBytes,
                                                              .trailing_guard_pages = 1U,
                                                              .internal_guard_pages = {}});
        ASSERT_TRUE(a1_out.ok());
        ASSERT_TRUE(a2_out.ok());
        VirtualArena arena1 = std::move(*a1_out.value);
        VirtualArena arena2 = std::move(*a2_out.value);
        ASSERT_EQ(arena1.map_range(0U, kPages), WARP_OK);
        ASSERT_EQ(arena2.map_range(0U, kPages), WARP_OK);
        backend.write_pattern(arena1, 0x11U);
        backend.write_pattern(arena2, 0x22U);

        ModelResidencyManager mgr(backend.make_ops());
        ASSERT_EQ(mgr.register_model("m1", &arena1, kBytes), WARP_OK);
        ASSERT_EQ(mgr.register_model("m2", &arena2, kBytes), WARP_OK);

        std::atomic<bool> done{false};
        std::atomic<uint64_t> queries_completed{0ULL};
        std::vector<std::thread> readers;
        readers.reserve(4U);
        for (int t = 0; t < 4; ++t) {
            readers.emplace_back([&]() {
                while (!done.load(std::memory_order_acquire)) {
                    const auto q1 = mgr.query("m1");
                    const auto q2 = mgr.query("m2");
                    const auto r1 = mgr.residency("m1");
                    const ResidencySummary sum = mgr.summary();
                    const size_t cnt = mgr.model_count();
                    EXPECT_TRUE(q1.has_value());
                    EXPECT_TRUE(q2.has_value());
                    EXPECT_TRUE(r1.has_value());
                    EXPECT_EQ(cnt, 2U);
                    EXPECT_LE(sum.active_host_mlocked_bytes, 2ULL * kBytes);
                    queries_completed.fetch_add(1ULL, std::memory_order_relaxed);
                }
            });
        }

        for (int iter = 0; iter < 8; ++iter) {
            ASSERT_EQ(mgr.park("m1", 0U), WARP_OK);
            ASSERT_EQ(mgr.park("m2", 0U), WARP_OK);
            ASSERT_EQ(mgr.unpark("m1"), WARP_OK);
            ASSERT_EQ(mgr.unpark("m2"), WARP_OK);
        }

        done.store(true, std::memory_order_release);
        for (std::thread& th : readers) {
            th.join();
        }
        EXPECT_GT(queries_completed.load(std::memory_order_relaxed), 0ULL);
        EXPECT_EQ(mgr.summary().active_host_mlocked_bytes, 0ULL);
        EXPECT_EQ(mgr.summary().peak_host_mlocked_bytes, 2ULL * kBytes);
    }
    backend.driver.expect_zero_leaks();
}

TEST(ModelResidencyManagerTest, MultiArenaParkUnparkRollbackAndOnBeforePark) {
    FakeResidencyBackend backend(128ULL * kMiB);
    ASSERT_EQ(backend.quiescer.register_stream(make_stream(0x50U)), WARP_OK);

    {
        auto reservoir = create_reservoir_or_fail(backend.driver, 16ULL);
        ASSERT_NE(reservoir, nullptr);

        constexpr size_t kDensePages = 4U;
        constexpr size_t kEmbedPages = 2U;
        constexpr uint64_t kDenseBytes = kDensePages * kVmmPageBytes;
        constexpr uint64_t kEmbedBytes = kEmbedPages * kVmmPageBytes;
        constexpr uint64_t kTotalBytes = kDenseBytes + kEmbedBytes;

        auto dense_out = VirtualArena::create(*reservoir, backend.quiescer,
                                              VirtualArenaConfig{.virtual_bytes = kDenseBytes,
                                                                 .trailing_guard_pages = 1U,
                                                                 .internal_guard_pages = {}});
        auto embed_out = VirtualArena::create(*reservoir, backend.quiescer,
                                              VirtualArenaConfig{.virtual_bytes = kEmbedBytes,
                                                                 .trailing_guard_pages = 1U,
                                                                 .internal_guard_pages = {}});
        ASSERT_TRUE(dense_out.ok() && embed_out.ok());
        VirtualArena dense_arena = std::move(*dense_out.value);
        VirtualArena embed_arena = std::move(*embed_out.value);
        ASSERT_EQ(dense_arena.map_range(0U, kDensePages), WARP_OK);
        ASSERT_EQ(embed_arena.map_range(0U, kEmbedPages), WARP_OK);

        const VmmDevicePtr dense_va = dense_arena.base_va();
        const VmmDevicePtr embed_va = embed_arena.base_va();
        backend.write_pattern(dense_arena, 0x21U);
        backend.write_pattern(embed_arena, 0x87U);
        const std::vector<std::byte> expected_dense = backend.read_arena_bytes(dense_arena);
        const std::vector<std::byte> expected_embed = backend.read_arena_bytes(embed_arena);

        ModelResidencyManager mgr(backend.make_ops());

        // Red controls: null or duplicate arenas rejected on registration.
        EXPECT_EQ(mgr.register_model("bad-null", std::vector<VirtualArena*>{&dense_arena, nullptr},
                                     kTotalBytes),
                  WARP_ERR_INVALID_ARG);
        EXPECT_EQ(mgr.register_model("bad-dup",
                                     std::vector<VirtualArena*>{&dense_arena, &dense_arena},
                                     kTotalBytes),
                  WARP_ERR_INVALID_ARG);

        bool fail_before_park = true;
        uint32_t before_park_calls = 0U;
        uint32_t parked_calls = 0U;
        uint32_t reactivated_calls = 0U;
        ASSERT_EQ(mgr.register_model("dual-arena",
                                     std::vector<VirtualArena*>{&dense_arena, &embed_arena},
                                     kTotalBytes,
                                     ResidencyCallbacks{
                                         .on_before_park =
                                             [&]() noexcept {
                                                 ++before_park_calls;
                                                 return fail_before_park ? WARP_ERR_BUSY : WARP_OK;
                                             },
                                         .on_weights_parked = [&] { ++parked_calls; },
                                         .on_weights_reactivated =
                                             [&]() noexcept {
                                                 ++reactivated_calls;
                                                 return WARP_OK;
                                             },
                                     }),
                  WARP_OK);

        // 1. Failing on_before_park aborts park cleanly without unmapping weights or leaking RAM.
        EXPECT_EQ(mgr.park("dual-arena", 0U), WARP_ERR_BUSY);
        EXPECT_EQ(before_park_calls, 1U);
        EXPECT_EQ(parked_calls, 0U);
        EXPECT_EQ(mgr.residency("dual-arena"), WARP_RESIDENCY_VRAM_ACTIVE);
        EXPECT_EQ(dense_arena.mapped_pages(), kDensePages);
        EXPECT_EQ(embed_arena.mapped_pages(), kEmbedPages);
        EXPECT_EQ(backend.tracker.active_parked_bytes(), 0ULL);
        EXPECT_EQ(backend.tracker.active_mlocked_bytes(), 0ULL);

        // 2. Successful multi-arena park packs both arenas into ONE contiguous HostMlockedBlock.
        fail_before_park = false;
        backend.mlock_state.mlock_calls = 0ULL;
        ASSERT_EQ(mgr.park("dual-arena", 0U), WARP_OK);
        EXPECT_EQ(before_park_calls, 2U);
        EXPECT_EQ(parked_calls, 1U);
        EXPECT_EQ(backend.mlock_state.mlock_calls, 1ULL);
        EXPECT_EQ(dense_arena.base_va(), dense_va);
        EXPECT_EQ(embed_arena.base_va(), embed_va);
        EXPECT_EQ(dense_arena.mapped_pages(), 0U);
        EXPECT_EQ(embed_arena.mapped_pages(), 0U);
        EXPECT_EQ(reservoir->in_use_pages(), 0U);

        const auto parked_info = mgr.query("dual-arena");
        ASSERT_TRUE(parked_info.has_value());
        EXPECT_EQ(parked_info->residency, WARP_RESIDENCY_RAM_PARKED);
        EXPECT_EQ(parked_info->vram_weights_bytes, 0ULL);
        EXPECT_EQ(parked_info->host_parked_bytes, kTotalBytes);
        EXPECT_EQ(parked_info->host_mlocked_bytes, kTotalBytes);
        EXPECT_TRUE(parked_info->is_mlocked);
        EXPECT_TRUE(parked_info->parkable);

        // 3. Mid-unpark VMM OOM on 2nd arena rolls back 1st arena too (0 leaked pages!).
        ASSERT_EQ(reservoir->trim_free_pool(0U), WARP_OK);
        backend.driver.inject_fault(VmmOp::MemCreate, kDensePages + 1ULL, WARP_ERR_OUT_OF_MEMORY);
        EXPECT_EQ(mgr.unpark("dual-arena"), WARP_ERR_OUT_OF_MEMORY);
        EXPECT_EQ(dense_arena.mapped_pages(), 0U);
        EXPECT_EQ(embed_arena.mapped_pages(), 0U);
        EXPECT_EQ(reservoir->in_use_pages(), 0U);
        EXPECT_EQ(mgr.residency("dual-arena"), WARP_RESIDENCY_RAM_PARKED);
        EXPECT_EQ(backend.tracker.active_parked_bytes(), kTotalBytes);

        // 4. Clean recovery unpark restores BOTH arenas bit-exact after sentinel poisoning.
        backend.poison_all_physical_pages(std::byte{0xCC});
        ASSERT_EQ(mgr.unpark("dual-arena"), WARP_OK);
        EXPECT_EQ(reactivated_calls, 1U);
        EXPECT_EQ(dense_arena.base_va(), dense_va);
        EXPECT_EQ(embed_arena.base_va(), embed_va);
        EXPECT_EQ(dense_arena.mapped_pages(), kDensePages);
        EXPECT_EQ(embed_arena.mapped_pages(), kEmbedPages);
        EXPECT_EQ(reservoir->in_use_pages(), kDensePages + kEmbedPages);
        EXPECT_EQ(backend.tracker.active_parked_bytes(), 0ULL);
        EXPECT_EQ(backend.tracker.active_mlocked_bytes(), 0ULL);
        EXPECT_EQ(backend.read_arena_bytes(dense_arena), expected_dense);
        EXPECT_EQ(backend.read_arena_bytes(embed_arena), expected_embed);
    }
    backend.driver.expect_zero_leaks();
}

TEST(ModelResidencyManagerTest, UnmapOnlyHookWithRealMoeArenaParkFailedUnparkAndRecovery) {
    FakeResidencyBackend backend(128ULL * kMiB);
    const VmmStreamHandle compute_s = make_stream(0x60U);
    ASSERT_EQ(backend.quiescer.register_stream(compute_s), WARP_OK);

    struct SlotTableSpy {
        std::mutex mu;
        std::vector<int32_t> device_slots;
        uint64_t direct_loads = 0ULL;

        static warp_status_t load_direct(MoeTransferContext* ctx, uint32_t /*layer*/,
                                         uint32_t /*expert*/, VmmDevicePtr /*dst_va*/,
                                         size_t /*bytes*/, VmmStreamHandle /*stream*/) noexcept {
            auto* s = reinterpret_cast<SlotTableSpy*>(ctx);
            const std::scoped_lock lock(s->mu);
            ++s->direct_loads;
            return WARP_OK;
        }

        static warp_status_t upload_slots(MoeTransferContext* ctx, VmmDevicePtr /*d_va*/,
                                          const int32_t* host_slots, size_t count,
                                          VmmStreamHandle /*stream*/) noexcept {
            auto* s = reinterpret_cast<SlotTableSpy*>(ctx);
            const std::scoped_lock lock(s->mu);
            s->device_slots.assign(host_slots, host_slots + count);
            return WARP_OK;
        }

        [[nodiscard]] MoeTransferOps make_ops() noexcept {
            MoeTransferOps ops{};
            ops.ctx = reinterpret_cast<MoeTransferContext*>(this);
            ops.load_direct_to_vram = &load_direct;
            ops.upload_slot_table_async = &upload_slots;
            return ops;
        }

        [[nodiscard]] std::vector<int32_t> read_slots() {
            const std::scoped_lock lock(mu);
            return device_slots;
        }
    };

    SlotTableSpy spy;
    spy.device_slots.assign(8U, 0x7F7F7F7F);

    {
        auto reservoir = create_reservoir_or_fail(backend.driver, 24ULL);
        ASSERT_NE(reservoir, nullptr);

        constexpr size_t kDensePages = 4U;
        constexpr size_t kMoeMappedPages = 3U;
        constexpr uint64_t kDenseBytes = kDensePages * kVmmPageBytes;
        constexpr uint64_t kMoeStride = 1769472ULL; // 432 * 4096 B

        auto dense_out = VirtualArena::create(*reservoir, backend.quiescer,
                                              VirtualArenaConfig{.virtual_bytes = kDenseBytes,
                                                                 .trailing_guard_pages = 1U,
                                                                 .internal_guard_pages = {}});
        ASSERT_TRUE(dense_out.ok());
        VirtualArena dense_arena = std::move(*dense_out.value);
        ASSERT_EQ(dense_arena.map_range(0U, kDensePages), WARP_OK);

        MoeArenaConfig moe_cfg{};
        moe_cfg.num_layers = 2U;
        moe_cfg.num_experts = 4U;
        moe_cfg.blob_stride_bytes = kMoeStride;
        moe_cfg.backing_mode = MoeBackingMode::FullResidentDirect;
        moe_cfg.d_expert_slot_va = 0x91000000ULL;
        moe_cfg.default_compute_stream = compute_s;
        moe_cfg.transfer_ops = spy.make_ops();
        auto moe_out = MoeArena::create(*reservoir, backend.quiescer, moe_cfg);
        ASSERT_TRUE(moe_out.ok());
        MoeArena& moe = **moe_out.value;

        const std::array<float, 8> prof = {80.F, 70.F, 60.F, 50.F, 40.F, 30.F, 20.F, 10.F};
        ASSERT_EQ(moe.seed_from_profile(prof, kMoeMappedPages, compute_s, compute_s), WARP_OK);
        ASSERT_EQ(moe.stats().mapped_pages, kMoeMappedPages);
        ASSERT_EQ(moe.stats().hot_expert_count, 3U);

        const VmmDevicePtr dense_va = dense_arena.base_va();
        const VmmDevicePtr moe_va = moe.virtual_arena().base_va();
        backend.write_pattern(dense_arena, 0x4DU);
        const std::vector<std::byte> expected_dense = backend.read_arena_bytes(dense_arena);

        ModelResidencyManager mgr(backend.make_ops());

        // Negative controls: incomplete UnmapOnlyHook rejected on registration.
        EXPECT_EQ(mgr.register_model(
                      "bad-hook-no-map", std::vector<VirtualArena*>{&dense_arena}, kDenseBytes, {},
                      std::vector<UnmapOnlyHook>{UnmapOnlyHook{
                          .mapped_pages_fn = {},
                          .retract_all_fn = [&]() { return moe.retract_tail_pages(0U); },
                      }}),
                  WARP_ERR_INVALID_ARG);
        EXPECT_EQ(mgr.register_model(
                      "bad-hook-no-retract", std::vector<VirtualArena*>{&dense_arena}, kDenseBytes,
                      {},
                      std::vector<UnmapOnlyHook>{UnmapOnlyHook{
                          .mapped_pages_fn = [&]() noexcept { return moe.stats().mapped_pages; },
                          .retract_all_fn = {},
                      }}),
                  WARP_ERR_INVALID_ARG);

        auto make_moe_hook = [&moe]() {
            return UnmapOnlyHook{
                .mapped_pages_fn = [&moe]() noexcept { return moe.stats().mapped_pages; },
                .retract_all_fn = [&moe]() { return moe.retract_tail_pages(0U); },
            };
        };

        bool fail_reactivate = false;
        uint32_t reseed_calls = 0U;
        ASSERT_EQ(mgr.register_model("hybrid-moe", std::vector<VirtualArena*>{&dense_arena},
                                     kDenseBytes,
                                     ResidencyCallbacks{
                                         .on_before_park = {},
                                         .on_weights_parked = {},
                                         .on_weights_reactivated = [&]() -> warp_status_t {
                                             ++reseed_calls;
                                             if (const warp_status_t st = moe.seed_from_profile(
                                                     prof, kMoeMappedPages, compute_s, compute_s);
                                                 st != WARP_OK) {
                                                 return st;
                                             }
                                             return fail_reactivate ? WARP_ERR_IO : WARP_OK;
                                         },
                                     },
                                     std::vector<UnmapOnlyHook>{make_moe_hook()}),
                  WARP_OK);

        // 1. Park: copies ONLY dense_arena (8 MiB) to HostMlocked; retracts MoeArena cleanly
        //    (keeping MoeArena metadata, hot_expert_count, and d_expert_slot fully synchronized!).
        ASSERT_EQ(mgr.park("hybrid-moe", 0U), WARP_OK);
        EXPECT_EQ(backend.d2h_calls, 1ULL);
        EXPECT_EQ(dense_arena.base_va(), dense_va);
        EXPECT_EQ(moe.virtual_arena().base_va(), moe_va);
        EXPECT_EQ(dense_arena.mapped_pages(), 0U);
        EXPECT_EQ(moe.stats().mapped_pages, 0U);
        EXPECT_EQ(moe.stats().hot_expert_count, 0U);
        EXPECT_EQ(moe.expert_slot(0U, 0U), -1);
        EXPECT_EQ(moe.slot_expert(0U), -1);
        for (const int32_t s : spy.read_slots()) {
            EXPECT_EQ(s, -1);
        }
        EXPECT_EQ(reservoir->in_use_pages(), 0U);
        EXPECT_EQ(backend.tracker.active_parked_bytes(), kDenseBytes);
        EXPECT_EQ(backend.tracker.active_mlocked_bytes(), kDenseBytes);

        const auto pinfo = mgr.query("hybrid-moe");
        ASSERT_TRUE(pinfo.has_value());
        EXPECT_EQ(pinfo->residency, WARP_RESIDENCY_RAM_PARKED);
        EXPECT_EQ(pinfo->host_parked_bytes, kDenseBytes);
        EXPECT_EQ(pinfo->host_mlocked_bytes, kDenseBytes);

        // 2. Failed unpark rollback: on_weights_reactivated seeds MoeArena then returns error ->
        //    ModelResidencyManager rolls back BOTH dense_arena AND MoeArena via UnmapOnlyHook!
        fail_reactivate = true;
        EXPECT_EQ(mgr.unpark("hybrid-moe"), WARP_ERR_IO);
        EXPECT_EQ(dense_arena.mapped_pages(), 0U);
        EXPECT_EQ(moe.stats().mapped_pages, 0U);
        EXPECT_EQ(moe.stats().hot_expert_count, 0U);
        EXPECT_EQ(moe.expert_slot(0U, 0U), -1);
        for (const int32_t s : spy.read_slots()) {
            EXPECT_EQ(s, -1);
        }
        EXPECT_EQ(reservoir->in_use_pages(), 0U);
        EXPECT_EQ(mgr.residency("hybrid-moe"), WARP_RESIDENCY_RAM_PARKED);
        EXPECT_EQ(backend.tracker.active_parked_bytes(), kDenseBytes);

        // 3. Clean recovery unpark restores dense_arena bit-exact and re-seeds MoeArena!
        fail_reactivate = false;
        backend.poison_all_physical_pages(std::byte{0xCC});
        ASSERT_EQ(mgr.unpark("hybrid-moe"), WARP_OK);
        EXPECT_EQ(reseed_calls, 2U);
        EXPECT_EQ(dense_arena.base_va(), dense_va);
        EXPECT_EQ(moe.virtual_arena().base_va(), moe_va);
        EXPECT_EQ(dense_arena.mapped_pages(), kDensePages);
        EXPECT_EQ(moe.stats().mapped_pages, kMoeMappedPages);
        EXPECT_EQ(moe.stats().hot_expert_count, 3U);
        EXPECT_EQ(moe.expert_slot(0U, 0U), 0);
        EXPECT_EQ(spy.read_slots(), moe.snapshot_slot_table());
        EXPECT_EQ(reservoir->in_use_pages(), kDensePages + kMoeMappedPages);
        EXPECT_EQ(backend.tracker.active_parked_bytes(), 0ULL);
        EXPECT_EQ(backend.tracker.active_mlocked_bytes(), 0ULL);
        EXPECT_EQ(backend.read_arena_bytes(dense_arena), expected_dense);

        // 4. Partial unmap failure during park() on dense + MoE: dense unmaps fully, MoE fails
        //    mid-way on page 2 -> force-drains remaining MoE pages, commits RAM_PARKED, recovers!
        backend.driver.inject_fault(VmmOp::MemUnmap, kDensePages + 2ULL, WARP_ERR_CUDA);
        EXPECT_EQ(mgr.park("hybrid-moe", 0U), WARP_ERR_CUDA);
        EXPECT_EQ(mgr.residency("hybrid-moe"), WARP_RESIDENCY_RAM_PARKED);
        EXPECT_EQ(dense_arena.mapped_pages(), 0U);
        EXPECT_EQ(moe.stats().mapped_pages, 0U);
        EXPECT_EQ(reservoir->in_use_pages(), 0U);
        EXPECT_EQ(backend.tracker.active_parked_bytes(), kDenseBytes);

        backend.poison_all_physical_pages(std::byte{0xEE});
        ASSERT_EQ(mgr.unpark("hybrid-moe"), WARP_OK);
        EXPECT_EQ(dense_arena.mapped_pages(), kDensePages);
        EXPECT_EQ(moe.stats().mapped_pages, kMoeMappedPages);
        EXPECT_EQ(backend.read_arena_bytes(dense_arena), expected_dense);
        ASSERT_EQ(mgr.prepare_unload("hybrid-moe", 0U), WARP_OK);

        // 5. Unmap-only model (arenas.empty()) partial park failure:
        //    - Fault on call 1 (zero pages unmapped) stays VRAM_ACTIVE.
        //    - Fault on call 2 (partial unmap) force-drains remaining pages and transitions to
        //      RAM_PARKED, allowing clean recovery unpark!
        uint32_t uo_parked_cb = 0U;
        ASSERT_EQ(
            mgr.register_model(
                "moe-only", std::vector<VirtualArena*>{}, 0ULL,
                ResidencyCallbacks{
                    .on_before_park = {},
                    .on_weights_parked = [&] { ++uo_parked_cb; },
                    .on_weights_reactivated =
                        [&]() { return moe.seed_from_profile(prof, 4U, compute_s, compute_s); },
                },
                std::vector<UnmapOnlyHook>{make_moe_hook()}),
            WARP_OK);
        ASSERT_EQ(moe.seed_from_profile(prof, 4U, compute_s, compute_s), WARP_OK);

        backend.driver.inject_fault(VmmOp::MemUnmap, 1ULL, WARP_ERR_CUDA);
        EXPECT_EQ(mgr.park("moe-only", 0U), WARP_ERR_CUDA);
        EXPECT_EQ(mgr.residency("moe-only"), WARP_RESIDENCY_VRAM_ACTIVE);
        EXPECT_EQ(uo_parked_cb, 0U);
        EXPECT_EQ(moe.stats().mapped_pages, 4U);

        backend.driver.inject_fault(VmmOp::MemUnmap, 2ULL, WARP_ERR_CUDA);
        EXPECT_EQ(mgr.park("moe-only", 0U), WARP_ERR_CUDA);
        EXPECT_EQ(mgr.residency("moe-only"), WARP_RESIDENCY_RAM_PARKED);
        EXPECT_EQ(uo_parked_cb, 1U);
        EXPECT_EQ(moe.stats().mapped_pages, 0U);

        ASSERT_EQ(mgr.unpark("moe-only"), WARP_OK);
        EXPECT_EQ(mgr.residency("moe-only"), WARP_RESIDENCY_VRAM_ACTIVE);
        EXPECT_EQ(moe.stats().mapped_pages, 4U);
        EXPECT_EQ(moe.stats().hot_expert_count, 4U);
    }
    backend.driver.expect_zero_leaks();
}

} // namespace
} // namespace warp::core
