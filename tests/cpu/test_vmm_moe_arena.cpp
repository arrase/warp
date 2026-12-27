#include "fake_vmm_driver.hpp"
#include "warp/core/memory_governor.hpp"
#include "warp/vmm_arenas.hpp"
#include "warp/vmm_moe_arena.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace warp {
namespace {

using vmm_test::create_reservoir_or_fail;
using vmm_test::FakeVmmDriver;
using vmm_test::make_stream;
using vmm_test::VmmOp;

constexpr uint64_t kStride3346K = 3346432ULL; // 817 * 4096 B (1.5957 x 2 MiB)
constexpr uint64_t kStride1769K = 1769472ULL; // 432 * 4096 B (0.84375 x 2 MiB)

struct FakeMoeTransferBackend {
    struct FakeEvent {
        uint64_t id = 0ULL;
        bool ready = false;
    };

    mutable std::mutex mu;
    bool auto_ready_events = false;
    bool fail_next_h2d = false;
    uint64_t next_event_id = 1ULL;
    uint64_t h2d_calls = 0ULL;
    uint64_t d2d_calls = 0ULL;
    uint64_t direct_load_calls = 0ULL;
    uint64_t upload_slot_table_calls = 0ULL;
    uint64_t live_events = 0ULL;
    VmmStreamHandle last_h2d_stream = nullptr;
    VmmStreamHandle last_d2d_stream = nullptr;
    VmmStreamHandle last_upload_stream = nullptr;
    VmmDevicePtr expected_d_slot_va = 0x90000000ULL;
    std::vector<int32_t> device_slot_table;
    std::vector<std::string> trace;
    std::unordered_map<VmmDevicePtr, std::vector<std::byte>> slot_bytes;
    std::unordered_map<uint64_t, std::unique_ptr<FakeEvent>> events;
    std::vector<std::pair<uint32_t, uint32_t>> direct_loaded_pairs;

    [[nodiscard]] MoeTransferOps make_ops() noexcept {
        MoeTransferOps ops{};
        ops.ctx = reinterpret_cast<MoeTransferContext*>(this);
        ops.copy_h2d_async = &thunk_h2d;
        ops.copy_d2d_async = &thunk_d2d;
        ops.load_direct_to_vram = &thunk_load_direct;
        ops.upload_slot_table_async = &thunk_upload_slots;
        ops.record_event = &thunk_record_event;
        ops.query_event = &thunk_query_event;
        ops.destroy_event = &thunk_destroy_event;
        return ops;
    }

    void signal_all_events_ready() {
        const std::scoped_lock lock(mu);
        for (auto& [id, ev] : events) {
            (void)id;
            ev->ready = true;
        }
    }

    [[nodiscard]] std::vector<int32_t> read_device_slot_table() const {
        const std::scoped_lock lock(mu);
        return device_slot_table;
    }

    [[nodiscard]] std::vector<std::byte> read_slot_bytes(VmmDevicePtr va) const {
        const std::scoped_lock lock(mu);
        const auto it = slot_bytes.find(va);
        return (it != slot_bytes.end()) ? it->second : std::vector<std::byte>{};
    }

  private:
    static FakeMoeTransferBackend* self(MoeTransferContext* ctx) noexcept {
        return reinterpret_cast<FakeMoeTransferBackend*>(ctx);
    }

    static warp_status_t thunk_h2d(MoeTransferContext* ctx, VmmDevicePtr dst_va,
                                   const std::byte* src_host, size_t bytes,
                                   VmmStreamHandle stream) noexcept {
        try {
            FakeMoeTransferBackend* b = self(ctx);
            const std::scoped_lock lock(b->mu);
            ++b->h2d_calls;
            b->last_h2d_stream = stream;
            b->trace.emplace_back("h2d");
            if (b->fail_next_h2d) {
                b->fail_next_h2d = false;
                return WARP_ERR_IO;
            }
            std::vector<std::byte> copy(bytes);
            if (bytes > 0U) {
                std::memcpy(copy.data(), src_host, bytes);
            }
            b->slot_bytes[dst_va] = std::move(copy);
            return WARP_OK;
        } catch (...) {
            return WARP_ERR_INTERNAL;
        }
    }

    static warp_status_t thunk_d2d(MoeTransferContext* ctx, VmmDevicePtr dst_va,
                                   VmmDevicePtr src_va, size_t bytes,
                                   VmmStreamHandle stream) noexcept {
        try {
            FakeMoeTransferBackend* b = self(ctx);
            const std::scoped_lock lock(b->mu);
            ++b->d2d_calls;
            b->last_d2d_stream = stream;
            b->trace.emplace_back("d2d");
            const auto it = b->slot_bytes.find(src_va);
            if (it == b->slot_bytes.end() || it->second.size() < bytes) {
                return WARP_ERR_INVALID_ARG;
            }
            b->slot_bytes[dst_va] = std::vector<std::byte>(
                it->second.begin(), it->second.begin() + static_cast<std::ptrdiff_t>(bytes));
            return WARP_OK;
        } catch (...) {
            return WARP_ERR_INTERNAL;
        }
    }

    static warp_status_t thunk_load_direct(MoeTransferContext* ctx, uint32_t layer, uint32_t expert,
                                           VmmDevicePtr dst_va, size_t bytes,
                                           VmmStreamHandle /*stream*/) noexcept {
        try {
            FakeMoeTransferBackend* b = self(ctx);
            const std::scoped_lock lock(b->mu);
            ++b->direct_load_calls;
            b->trace.emplace_back("direct");
            b->direct_loaded_pairs.emplace_back(layer, expert);
            const auto tag = static_cast<std::byte>(((layer * 31U + expert * 7U) | 1U) & 0xFFU);
            b->slot_bytes[dst_va] = std::vector<std::byte>(bytes, tag);
            return WARP_OK;
        } catch (...) {
            return WARP_ERR_INTERNAL;
        }
    }

    static warp_status_t thunk_upload_slots(MoeTransferContext* ctx, VmmDevicePtr d_slot_table,
                                            const int32_t* host_slot_table, size_t count,
                                            VmmStreamHandle stream) noexcept {
        try {
            FakeMoeTransferBackend* b = self(ctx);
            const std::scoped_lock lock(b->mu);
            if (d_slot_table != b->expected_d_slot_va) {
                return WARP_ERR_INVALID_ARG;
            }
            ++b->upload_slot_table_calls;
            b->last_upload_stream = stream;
            const bool all_cold = std::all_of(host_slot_table, host_slot_table + count,
                                              [](int32_t s) noexcept { return s < 0; });
            b->trace.emplace_back(all_cold ? "upload_cold" : "upload_hot");
            b->device_slot_table.assign(host_slot_table, host_slot_table + count);
            return WARP_OK;
        } catch (...) {
            return WARP_ERR_INTERNAL;
        }
    }

    static warp_status_t thunk_record_event(MoeTransferContext* ctx, VmmStreamHandle /*stream*/,
                                            MoeEventHandle* out_event) noexcept {
        try {
            FakeMoeTransferBackend* b = self(ctx);
            const std::scoped_lock lock(b->mu);
            auto ev = std::make_unique<FakeEvent>();
            ev->id = b->next_event_id++;
            ev->ready = b->auto_ready_events;
            FakeEvent* raw = ev.get();
            b->events.try_emplace(ev->id, std::move(ev));
            ++b->live_events;
            *out_event = reinterpret_cast<MoeEventHandle>(raw);
            return WARP_OK;
        } catch (...) {
            return WARP_ERR_INTERNAL;
        }
    }

    static warp_status_t thunk_query_event(MoeTransferContext* ctx, MoeEventHandle event,
                                           bool* out_done) noexcept {
        FakeMoeTransferBackend* b = self(ctx);
        const std::scoped_lock lock(b->mu);
        const auto* ev = reinterpret_cast<const FakeEvent*>(event);
        if (ev == nullptr || !b->events.contains(ev->id)) {
            return WARP_ERR_INVALID_ARG;
        }
        *out_done = ev->ready;
        return WARP_OK;
    }

    static warp_status_t thunk_destroy_event(MoeTransferContext* ctx,
                                             MoeEventHandle event) noexcept {
        FakeMoeTransferBackend* b = self(ctx);
        const std::scoped_lock lock(b->mu);
        const auto* ev = reinterpret_cast<const FakeEvent*>(event);
        if (ev == nullptr) {
            return WARP_OK;
        }
        const auto it = b->events.find(ev->id);
        if (it == b->events.end()) {
            return WARP_ERR_INVALID_ARG;
        }
        b->events.erase(it);
        --b->live_events;
        return WARP_OK;
    }
};

[[nodiscard]] std::vector<std::byte> make_host_expert_mirror(uint32_t total_experts,
                                                             uint64_t blob_stride) {
    std::vector<std::byte> buf(static_cast<size_t>(total_experts) *
                               static_cast<size_t>(blob_stride));
    for (uint32_t e = 0U; e < total_experts; ++e) {
        const auto tag = static_cast<std::byte>(((e * 19U + 5U) | 1U) & 0xFFU);
        std::memset(buf.data() + (static_cast<size_t>(e) * static_cast<size_t>(blob_stride)),
                    static_cast<int>(tag), static_cast<size_t>(blob_stride));
    }
    return buf;
}

TEST(MoeArenaTest, ConfigValidationNegativeControls) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    {
        auto reservoir = create_reservoir_or_fail(driver, 16ULL);
        ASSERT_NE(reservoir, nullptr);

        MoeArenaConfig bad{};
        EXPECT_EQ(MoeArena::create(*reservoir, quiescer, bad).status, WARP_ERR_INVALID_ARG);

        // Misaligned blob_stride (not multiple of 4096 B).
        bad.num_layers = 2U;
        bad.num_experts = 4U;
        bad.blob_stride_bytes = 4096ULL + 256ULL;
        EXPECT_EQ(MoeArena::create(*reservoir, quiescer, bad).status, WARP_ERR_INVALID_ARG);

        // Invalid EWMA decay / hysteresis / max_in_flight / min_pages > max_pages.
        bad.blob_stride_bytes = kStride1769K;
        bad.ewma_decay = 0.0F;
        EXPECT_EQ(MoeArena::create(*reservoir, quiescer, bad).status, WARP_ERR_INVALID_ARG);

        bad.ewma_decay = 0.90F;
        bad.hysteresis_ratio = 0.99F;
        EXPECT_EQ(MoeArena::create(*reservoir, quiescer, bad).status, WARP_ERR_INVALID_ARG);

        bad.hysteresis_ratio = 1.15F;
        bad.max_in_flight_promotions = 0U;
        EXPECT_EQ(MoeArena::create(*reservoir, quiescer, bad).status, WARP_ERR_INVALID_ARG);

        bad.max_in_flight_promotions = 2U;
        bad.min_pages = 5U;
        bad.max_pages = 4U;
        EXPECT_EQ(MoeArena::create(*reservoir, quiescer, bad).status, WARP_ERR_INVALID_ARG);
    }
    driver.expect_zero_leaks();
}

TEST(MoeArenaTest, SeedBoundaryStraddleRetractionAndInteriorCompaction) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x10U)), WARP_OK);
    ASSERT_EQ(quiescer.register_stream(make_stream(0x11U)), WARP_OK);

    FakeMoeTransferBackend xfer;
    // Sentinel pre-fill device slot table with non-zero garbage before seed.
    xfer.device_slot_table.assign(8U, 0x7F7F7F7F);

    {
        auto reservoir = create_reservoir_or_fail(driver, 32ULL);
        ASSERT_NE(reservoir, nullptr);

        // 2 layers x 4 experts = 8 experts, stride = 3,346,432 B (817 x 4096 B).
        // Total bytes = 26,771,456 B -> 13 virtual 2 MiB pages.
        // At P = 7 pages (14,680,064 B): cap_slots(7) = floor(14,680,064 / 3,346,432) = 4 slots.
        // Slot 3 covers [10,039,296 .. 13,385,728) -> straddles page 6 (12,582,912)!
        // At P = 6 pages (12,582,912 B): cap_slots(6) = floor(12,582,912 / 3,346,432) = 3 slots!
        constexpr uint32_t kLayers = 2U;
        constexpr uint32_t kExperts = 4U;
        const std::vector<std::byte> host_mirror =
            make_host_expert_mirror(kLayers * kExperts, kStride3346K);

        MoeArenaConfig cfg{};
        cfg.num_layers = kLayers;
        cfg.num_experts = kExperts;
        cfg.blob_stride_bytes = kStride3346K;
        cfg.backing_mode = MoeBackingMode::HybridPinned;
        cfg.host_experts_base = host_mirror.data();
        cfg.host_experts_bytes = host_mirror.size();
        cfg.d_expert_slot_va = xfer.expected_d_slot_va;
        cfg.transfer_ops = xfer.make_ops();

        auto arena_out = MoeArena::create(*reservoir, quiescer, cfg);
        ASSERT_TRUE(arena_out.ok()) << arena_out.error;
        MoeArena& moe = **arena_out.value;

        EXPECT_EQ(moe.virtual_arena().usable_pages(), 13U);
        EXPECT_EQ(moe.stats().mapped_pages, 0U);
        EXPECT_EQ(moe.cap_slots(7U), 4U);
        EXPECT_EQ(moe.cap_slots(6U), 3U);
        EXPECT_EQ(moe.cap_slots(2U), 1U);
        EXPECT_EQ(moe.cap_slots(1U), 0U);

        const VmmDevicePtr base_va = moe.virtual_arena().base_va();
        ASSERT_NE(base_va, 0ULL);

        // Profile ranking: expert 7 (100), 2 (80), 5 (60), 0 (40), 3 (20), 6 (10), 1 (5), 4 (1).
        const std::vector<float> prof = {40.0F, 5.0F, 80.0F, 20.0F, 1.0F, 60.0F, 10.0F, 100.0F};
        ASSERT_EQ(moe.seed_from_profile(prof, 7U, make_stream(0x11U), make_stream(0x10U)), WARP_OK);

        EXPECT_EQ(moe.stats().mapped_pages, 7U);
        EXPECT_EQ(moe.stats().slot_capacity, 4U);
        EXPECT_EQ(moe.stats().hot_expert_count, 4U);
        EXPECT_EQ(moe.expert_slot(1U, 3U), 0); // flat 7 -> slot 0
        EXPECT_EQ(moe.expert_slot(0U, 2U), 1); // flat 2 -> slot 1
        EXPECT_EQ(moe.expert_slot(1U, 1U), 2); // flat 5 -> slot 2
        EXPECT_EQ(moe.expert_slot(0U, 0U), 3); // flat 0 -> slot 3 (straddles page 6)
        EXPECT_EQ(moe.expert_slot(0U, 3U), -1);
        EXPECT_EQ(xfer.read_device_slot_table(), moe.snapshot_slot_table());

        // Retract 7 -> 6 pages: slot 3 straddles 6 * 2 MiB = 12,582,912 B -> MUST be evicted!
        const VmmDevicePtr slot0_va_before = moe.expert_va(1U, 3U);
        ASSERT_EQ(moe.retract_tail_pages(6U, make_stream(0x10U)), WARP_OK);
        EXPECT_EQ(moe.virtual_arena().base_va(), base_va);
        EXPECT_EQ(moe.stats().mapped_pages, 6U);
        EXPECT_EQ(moe.stats().slot_capacity, 3U);
        EXPECT_EQ(moe.stats().hot_expert_count, 3U);
        EXPECT_EQ(moe.expert_slot(0U, 0U), -1); // boundary-straddling slot evicted
        EXPECT_EQ(moe.expert_va(1U, 3U), slot0_va_before);
        EXPECT_EQ(xfer.read_device_slot_table()[0], -1);
        EXPECT_EQ(driver.mapping_prot(moe.virtual_arena().page_va(6U)), VmmAccessProt::Read);

        // Create an interior free hole at slot 2 while tail slot 3 holds hot flat expert 0:
        // boost expert 0 (slot 3) and cold expert 3, fail the H2D copy into evicted victim slot 2
        // so slot 2 becomes a free interior hole, then retract 7 -> 6 -> MUST D2D-compact slot 3
        // into interior hole slot 2!
        ASSERT_EQ(moe.expand_tail_pages(7U), WARP_OK);
        xfer.auto_ready_events = true;
        ASSERT_TRUE(moe.submit_pending_promotions(make_stream(0x11U), make_stream(0x10U)).ok());
        const auto commit1 = moe.poll_and_commit_promotions(make_stream(0x10U));
        ASSERT_TRUE(commit1.ok());
        EXPECT_EQ(*commit1.value, 1U);
        EXPECT_EQ(moe.expert_slot(0U, 0U), 3); // flat 0 now in tail slot 3

        // Record activations: flat 0 (slot 3) = 200, flat 7 (slot 0) = 200, flat 2 (slot 1) = 200,
        // flat 5 (slot 2) = 0 (coldest hot), cold flat 3 = 150 -> evicts slot 2!
        const std::array<uint32_t, 8> acts_hole = {200U, 0U, 200U, 150U, 0U, 0U, 0U, 200U};
        ASSERT_EQ(moe.record_activations(acts_hole), WARP_OK);
        xfer.fail_next_h2d = true;
        const auto failed_sub =
            moe.submit_pending_promotions(make_stream(0x11U), make_stream(0x10U));
        EXPECT_EQ(failed_sub.status, WARP_ERR_IO);
        EXPECT_EQ(moe.slot_expert(2U), -1); // Interior hole at slot 2!
        EXPECT_EQ(moe.slot_expert(3U), 0);  // Tail slot 3 still holds flat 0!

        const uint64_t d2d_before = xfer.d2d_calls;
        ASSERT_EQ(moe.retract_tail_pages(6U, make_stream(0x10U)), WARP_OK);
        EXPECT_EQ(xfer.d2d_calls, d2d_before + 1ULL);
        EXPECT_EQ(moe.expert_slot(0U, 0U), 2); // Compacted from tail slot 3 -> interior slot 2!
        EXPECT_EQ(moe.stats().hot_expert_count, 3U);
        const std::vector<std::byte> compacted_bytes = xfer.read_slot_bytes(moe.slot_va(2U));
        ASSERT_EQ(compacted_bytes.size(), kStride3346K);
        EXPECT_EQ(std::memcmp(compacted_bytes.data(), host_mirror.data(), kStride3346K), 0);

        // Verify retraction to 1 page evicts slot 0 (which straddles page 1 since
        // 3,346,432 > 2,097,152)!
        ASSERT_EQ(moe.retract_tail_pages(1U, make_stream(0x10U)), WARP_OK);
        EXPECT_EQ(moe.stats().mapped_pages, 1U);
        EXPECT_EQ(moe.stats().slot_capacity, 0U);
        EXPECT_EQ(moe.stats().hot_expert_count, 0U);
        for (const int32_t s : xfer.read_device_slot_table()) {
            EXPECT_EQ(s, -1);
        }
        EXPECT_EQ(reservoir->in_use_pages(), 1U);
    }
    EXPECT_EQ(xfer.live_events, 0ULL);
    driver.expect_zero_leaks();
}

TEST(MoeArenaTest, KeepHottestEwmaHysteresisAndQuiescedStepBoundaryCommit) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x20U)), WARP_OK);
    ASSERT_EQ(quiescer.register_stream(make_stream(0x21U)), WARP_OK);

    FakeMoeTransferBackend xfer;
    xfer.auto_ready_events = false; // Manually gate completion events.

    {
        auto reservoir = create_reservoir_or_fail(driver, 16ULL);
        ASSERT_NE(reservoir, nullptr);

        // 1 layer x 6 experts, stride = 1,769,472 B (432 x 4096 B).
        // At P = 2 pages (4 MiB): cap_slots(2) = floor(4,194,304 / 1,769,472) = 2 slots.
        constexpr uint32_t kLayers = 1U;
        constexpr uint32_t kExperts = 6U;
        const std::vector<std::byte> host_mirror =
            make_host_expert_mirror(kLayers * kExperts, kStride1769K);

        MoeArenaConfig cfg{};
        cfg.num_layers = kLayers;
        cfg.num_experts = kExperts;
        cfg.blob_stride_bytes = kStride1769K;
        cfg.backing_mode = MoeBackingMode::HybridPinned;
        cfg.host_experts_base = host_mirror.data();
        cfg.host_experts_bytes = host_mirror.size();
        cfg.d_expert_slot_va = xfer.expected_d_slot_va;
        cfg.ewma_decay = 0.5F;
        cfg.hysteresis_ratio = 1.25F;
        cfg.max_in_flight_promotions = 2U;
        cfg.transfer_ops = xfer.make_ops();

        auto arena_out = MoeArena::create(*reservoir, quiescer, cfg);
        ASSERT_TRUE(arena_out.ok());
        MoeArena& moe = **arena_out.value;

        // Initial scores: e0=20, e1=20, others=0 -> e0, e1 occupy slots 0, 1.
        const std::array<float, 6> init_prof = {20.0F, 20.0F, 0.0F, 0.0F, 0.0F, 0.0F};
        ASSERT_EQ(moe.seed_from_profile(init_prof, 2U, make_stream(0x21U), make_stream(0x20U)),
                  WARP_OK);
        EXPECT_EQ(moe.expert_slot(0U, 0U), 0);
        EXPECT_EQ(moe.expert_slot(0U, 1U), 1);

        // Step 1: e0 gets 10, e1 gets 10, cold e2 gets 12.
        // EWMA (decay=0.5): e0=20, e1=20, e2=12. 12 <= 20 * 1.25 -> NO promotion (hysteresis).
        const std::array<uint32_t, 6> acts_step1 = {10U, 10U, 12U, 0U, 0U, 0U};
        ASSERT_EQ(moe.record_activations(acts_step1), WARP_OK);
        const auto sub0 = moe.submit_pending_promotions(make_stream(0x21U), make_stream(0x20U));
        ASSERT_TRUE(sub0.ok());
        EXPECT_EQ(*sub0.value, 0U);
        EXPECT_EQ(moe.stats().in_flight_promotion_count, 0U);

        // Step 2: e0 gets 0 (score -> 10), e1 gets 20 (score -> 30), cold e2 gets 6 (score -> 12).
        // 12 <= 10 * 1.25 (12.5) -> STILL blocked by hysteresis!
        const std::array<uint32_t, 6> acts_step2 = {0U, 20U, 6U, 0U, 0U, 0U};
        ASSERT_EQ(moe.record_activations(acts_step2), WARP_OK);
        EXPECT_FLOAT_EQ(moe.expert_score(0U, 0U), 10.0F);
        EXPECT_FLOAT_EQ(moe.expert_score(0U, 2U), 12.0F);
        const auto sub1 = moe.submit_pending_promotions(make_stream(0x21U), make_stream(0x20U));
        ASSERT_TRUE(sub1.ok());
        EXPECT_EQ(*sub1.value, 0U);

        // Step 3: e0 gets 0 (score -> 5), e1 gets 10 (score -> 25), cold e2 gets 10 (score -> 16).
        // 16 > 5 * 1.25 (6.25) -> promotes e2, evicting e0 (slot 0)!
        const std::array<uint32_t, 6> acts_step3 = {0U, 10U, 10U, 0U, 0U, 0U};
        ASSERT_EQ(moe.record_activations(acts_step3), WARP_OK);
        const uint64_t sync_before = driver.sync_calls();
        const auto sub2 = moe.submit_pending_promotions(make_stream(0x21U), make_stream(0x20U));
        ASSERT_TRUE(sub2.ok());
        EXPECT_EQ(*sub2.value, 1U);
        EXPECT_EQ(moe.stats().in_flight_promotion_count, 1U);
        EXPECT_GT(driver.sync_calls(), sync_before); // Quiesced victim slot before H2D!

        // Before event completes: victim e0 is ALREADY -1, incoming e2 is STILL -1 (zero ABA!).
        EXPECT_EQ(moe.expert_slot(0U, 0U), -1);
        EXPECT_EQ(moe.expert_slot(0U, 2U), -1);
        EXPECT_EQ(xfer.read_device_slot_table()[0], -1);
        EXPECT_EQ(xfer.read_device_slot_table()[2], -1);

        const auto poll_early = moe.poll_and_commit_promotions(make_stream(0x20U));
        ASSERT_TRUE(poll_early.ok());
        EXPECT_EQ(*poll_early.value, 0U);
        EXPECT_EQ(moe.expert_slot(0U, 2U), -1);

        // Signal DMA event complete -> commit atomically at step boundary!
        xfer.signal_all_events_ready();
        const auto poll_done = moe.poll_and_commit_promotions(make_stream(0x20U));
        ASSERT_TRUE(poll_done.ok());
        EXPECT_EQ(*poll_done.value, 1U);
        EXPECT_EQ(moe.stats().in_flight_promotion_count, 0U);
        EXPECT_EQ(moe.expert_slot(0U, 2U), 0);
        EXPECT_EQ(moe.stats().promotion_commit_count, 1ULL);
        EXPECT_EQ(xfer.read_device_slot_table()[2], 0);
        EXPECT_EQ(xfer.live_events, 0ULL);

        // Verify copied bytes at slot 0 match host mirror for expert 2.
        const std::vector<std::byte> slot0_data = xfer.read_slot_bytes(moe.slot_va(0U));
        ASSERT_EQ(slot0_data.size(), kStride1769K);
        EXPECT_EQ(
            std::memcmp(slot0_data.data(), host_mirror.data() + (2U * kStride1769K), kStride1769K),
            0);
    }
    driver.expect_zero_leaks();
}

TEST(MoeArenaTest, FullResidentDirectReloadAndTailCancellation) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x30U)), WARP_OK);

    FakeMoeTransferBackend xfer;
    xfer.auto_ready_events = false;

    {
        auto reservoir = create_reservoir_or_fail(driver, 16ULL);
        ASSERT_NE(reservoir, nullptr);

        MoeArenaConfig cfg{};
        cfg.num_layers = 2U;
        cfg.num_experts = 2U;
        cfg.blob_stride_bytes = kStride1769K;
        cfg.backing_mode = MoeBackingMode::FullResidentDirect;
        cfg.host_experts_base = nullptr; // 0 B host mirror!
        cfg.host_experts_bytes = 0ULL;
        cfg.d_expert_slot_va = xfer.expected_d_slot_va;
        cfg.transfer_ops = xfer.make_ops();

        auto arena_out = MoeArena::create(*reservoir, quiescer, cfg);
        ASSERT_TRUE(arena_out.ok());
        MoeArena& moe = **arena_out.value;

        EXPECT_EQ(moe.host_expert_ptr(0U, 0U), nullptr);

        // Full resident: 4 experts * 1,769,472 B = 7,077,888 B -> 4 pages.
        ASSERT_EQ(moe.seed_from_profile({}, 4U, make_stream(0x30U), make_stream(0x30U)), WARP_OK);
        EXPECT_EQ(moe.stats().hot_expert_count, 4U);
        EXPECT_EQ(xfer.h2d_calls, 0ULL);
        EXPECT_EQ(xfer.direct_load_calls, 4ULL);

        // Retract tail 4 -> 2 pages (evicts slots 2, 3), then expand back to 4 pages.
        ASSERT_EQ(moe.retract_tail_pages(2U, make_stream(0x30U)), WARP_OK);
        EXPECT_EQ(moe.stats().hot_expert_count, 2U);
        ASSERT_EQ(moe.expand_tail_pages(4U), WARP_OK);

        // Stage O_DIRECT reload into free tail slots 2 & 3, then cancel via retract_tail_pages(2)!
        const auto sub = moe.submit_pending_promotions(make_stream(0x30U), make_stream(0x30U));
        ASSERT_TRUE(sub.ok());
        EXPECT_EQ(*sub.value, 2U);
        EXPECT_EQ(moe.stats().in_flight_promotion_count, 2U);
        EXPECT_EQ(xfer.live_events, 2ULL);

        ASSERT_EQ(moe.retract_tail_pages(2U, make_stream(0x30U)), WARP_OK);
        EXPECT_EQ(moe.stats().in_flight_promotion_count, 0U);
        EXPECT_EQ(xfer.live_events, 0ULL); // Cancelled events destroyed cleanly!

        // Re-expand and complete O_DIRECT reload.
        ASSERT_EQ(moe.expand_tail_pages(4U), WARP_OK);
        xfer.auto_ready_events = true;
        const auto sub2 = moe.submit_pending_promotions(make_stream(0x30U), make_stream(0x30U));
        ASSERT_TRUE(sub2.ok());
        EXPECT_EQ(*sub2.value, 2U);
        const auto comm2 = moe.poll_and_commit_promotions(make_stream(0x30U));
        ASSERT_TRUE(comm2.ok());
        EXPECT_EQ(*comm2.value, 2U);
        EXPECT_EQ(moe.stats().hot_expert_count, 4U);
        EXPECT_EQ(xfer.h2d_calls, 0ULL);
        EXPECT_EQ(xfer.direct_load_calls, 8ULL);
    }
    EXPECT_EQ(xfer.live_events, 0ULL);
    driver.expect_zero_leaks();
}

TEST(MoeArenaTest, ScratchEncoderBorrowDeficitFixAndGovernorMoEPrecedence) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x40U)), WARP_OK);

    {
        // 2 layers * 4 experts * 1,769,472 B = 14,155,776 B -> ceil_2m = 7 virtual pages.
        // Reservoir max_pages = 14 (13 usable + 1 Zero-Page):
        // - ScratchArena slab = 2 pages
        // - MoeArena = 7 pages (min_pages = 2 -> 5 reclaimable)
        // - KvArena = 2 pages (2 empty reclaimable)
        // Total in-use = 11, free/uncreated = 2!
        auto reservoir = create_reservoir_or_fail(driver, 14ULL);
        ASSERT_NE(reservoir, nullptr);

        auto scratch_out =
            ScratchArena::create(*reservoir, quiescer,
                                 ScratchArenaConfig{.slab_bytes = 2ULL * kVmmPageBytes,
                                                    .encoder_region_bytes = 8ULL * kVmmPageBytes,
                                                    .persistent_bytes = 0ULL});
        ASSERT_TRUE(scratch_out.ok());
        ScratchArena scratch = std::move(*scratch_out.value);

        MoeArenaConfig moe_cfg{};
        moe_cfg.num_layers = 2U;
        moe_cfg.num_experts = 4U;
        moe_cfg.blob_stride_bytes = kStride1769K;
        moe_cfg.backing_mode = MoeBackingMode::FullResidentDirect;
        moe_cfg.min_pages = 2U;
        auto moe_out = MoeArena::create(*reservoir, quiescer, moe_cfg);
        ASSERT_TRUE(moe_out.ok());
        MoeArena& moe = **moe_out.value;
        ASSERT_EQ(moe.virtual_arena().usable_pages(), 7U);
        ASSERT_EQ(moe.seed_from_profile({}, 7U), WARP_OK);

        auto kv_out = KvArena::create(*reservoir, quiescer,
                                      KvArenaConfig{.va_capacity_bytes = 4ULL * kVmmPageBytes,
                                                    .sub_block_bytes = kKvSubBlock64KiB});
        ASSERT_TRUE(kv_out.ok());
        KvArena kv = std::move(*kv_out.value);
        // Allocate & release 2 pages worth of blocks so both KV pages are mapped & reclaimable.
        std::vector<uint32_t> blocks;
        for (int i = 0; i < 64; ++i) {
            auto blk = kv.acquire_block();
            ASSERT_TRUE(blk.ok());
            blocks.push_back(*blk.value);
        }
        for (uint32_t b : blocks) {
            ASSERT_EQ(kv.release_block(b), WARP_OK);
        }
        ASSERT_EQ(kv.mapped_pages(), 2U);
        ASSERT_EQ(reservoir->in_use_pages(), 11U);

        // Register BOTH arenas under the same model: ":va_kv" < ":va_moe" alphabetically!
        core::MemoryGovernorCore gov;
        ASSERT_EQ(gov.register_arena(moe.make_governor_descriptor("m:va_moe", "m")), WARP_OK);

        core::GovernorArenaDescriptor kv_desc{};
        kv_desc.arena_id = "m:va_kv";
        kv_desc.owner_model_id = "m";
        kv_desc.accounting_class = core::ArenaAccountingClass::VramElasticKv;
        kv_desc.callbacks.mapped_pages_fn = [&kv]() noexcept { return kv.mapped_pages(); };
        kv_desc.callbacks.reclaimable_pages_fn = [&kv]() noexcept { return kv.mapped_pages(); };
        kv_desc.callbacks.reclaim_pages_fn = [&kv](size_t max_p) {
            auto r = kv.reclaim_empty_pages(max_p);
            return r.ok() ? *r.value : 0U;
        };
        ASSERT_EQ(gov.register_arena(std::move(kv_desc)), WARP_OK);

        size_t observed_deficit = 0U;
        scratch.set_encoder_borrow_reclaim_callback([&](size_t needed_pages) -> warp_status_t {
            observed_deficit = needed_pages;
            const size_t reclaimed = gov.reclaim_unpinned_pages_for_borrow(needed_pages);
            return (reclaimed >= needed_pages) ? WARP_OK : WARP_REFUSED_CAPACITY;
        });

        // Request 6 encoder pages when 2 reservoir pages are unallocated ->
        // first map_range creates 2 pages, rolls them back to free_pool (2), and asks callback for
        // exact deficit = 6 - 2 = 4 pages! Governor reclaims 4 pages from VA_MoE (leaving KV intact!).
        {
            auto borrow = ScopedEncoderBorrow::acquire(scratch, 0U, 6U);
            ASSERT_TRUE(borrow.ok()) << borrow.error;
            EXPECT_EQ(observed_deficit, 4U);
            EXPECT_EQ(moe.stats().mapped_pages, 3U); // 7 - 4 = 3
            EXPECT_EQ(kv.mapped_pages(), 2U);        // Untouched! VramElasticMoE reclaimed first!
            EXPECT_EQ(scratch.encoder_mapped_pages(), 6U);
        }
        EXPECT_EQ(scratch.encoder_mapped_pages(), 0U);
        EXPECT_EQ(reservoir->in_use_pages(), 7U); // 2 slab + 3 MoE + 2 KV

        // Test set_page_cap via governor descriptor.
        const auto arenas = gov.list_arenas("m");
        ASSERT_EQ(arenas.size(), 2U);
        for (const auto& a : arenas) {
            if (a.arena_id == "m:va_moe") {
                ASSERT_TRUE(static_cast<bool>(a.callbacks.set_page_cap_fn));
                EXPECT_EQ(a.callbacks.set_page_cap_fn(2U), WARP_OK);
            }
        }
        EXPECT_EQ(moe.stats().mapped_pages, 2U);
        EXPECT_EQ(moe.stats().max_pages, 2U);
        EXPECT_EQ(moe.expand_tail_pages(3U), WARP_REFUSED_CAPACITY);

        // set_min_pages updates reclaimable tail cleanly and rejects > max_pages.
        EXPECT_EQ(moe.set_min_pages(3U), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(moe.set_min_pages(1U), WARP_OK);
        EXPECT_EQ(moe.stats().min_pages, 1U);
        EXPECT_EQ(moe.reclaimable_pages(), 1U);
    }
    driver.expect_zero_leaks();
}

TEST(MoeArenaTest, ScratchEncoderBorrowClampsReusableByCapHeadroom) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x41U)), WARP_OK);

    {
        auto reservoir = create_reservoir_or_fail(driver, 12ULL); // 11 usable + 1 Zero-Page
        ASSERT_NE(reservoir, nullptr);

        auto scratch_out =
            ScratchArena::create(*reservoir, quiescer,
                                 ScratchArenaConfig{.slab_bytes = 2ULL * kVmmPageBytes,
                                                    .encoder_region_bytes = 6ULL * kVmmPageBytes,
                                                    .persistent_bytes = 0ULL});
        ASSERT_TRUE(scratch_out.ok());
        ScratchArena scratch = std::move(*scratch_out.value);

        MoeArenaConfig moe_cfg{};
        moe_cfg.num_layers = 2U;
        moe_cfg.num_experts = 4U;
        moe_cfg.blob_stride_bytes = kStride1769K;
        moe_cfg.backing_mode = MoeBackingMode::FullResidentDirect;
        moe_cfg.min_pages = 1U;
        auto moe_out = MoeArena::create(*reservoir, quiescer, moe_cfg);
        ASSERT_TRUE(moe_out.ok());
        MoeArena& moe = **moe_out.value;
        ASSERT_EQ(moe.seed_from_profile({}, 6U), WARP_OK);

        // Populate free_pool with 3 warm pages, then lower reservoir cap so cap_headroom (1) <
        // free_pool_pages (3).
        {
            auto warmup = ScopedEncoderBorrow::acquire(scratch, 0U, 3U);
            ASSERT_TRUE(warmup.ok());
        }
        ASSERT_EQ(reservoir->free_pool_pages(), 3U);
        ASSERT_EQ(reservoir->in_use_pages(), 8U); // 2 slab + 6 MoE
        reservoir->set_max_pages(10ULL);          // 9 usable -> cap_headroom = 1 < free_pool (3)!

        core::MemoryGovernorCore gov;
        ASSERT_EQ(gov.register_arena(moe.make_governor_descriptor("cap:va_moe", "cap")), WARP_OK);

        size_t observed_deficit = 0U;
        scratch.set_encoder_borrow_reclaim_callback([&](size_t needed_pages) -> warp_status_t {
            observed_deficit = needed_pages;
            const size_t reclaimed = gov.reclaim_unpinned_pages_for_borrow(needed_pages);
            return (reclaimed >= needed_pages) ? WARP_OK : WARP_REFUSED_CAPACITY;
        });

        // Borrowing 4 encoder pages with reusable = min(free_pool=3, cap_headroom=1) = 1 MUST ask
        // governor for deficit = 4 - 1 = 3 pages and succeed on retry!
        {
            auto borrow = ScopedEncoderBorrow::acquire(scratch, 0U, 4U);
            ASSERT_TRUE(borrow.ok()) << borrow.error;
            EXPECT_EQ(observed_deficit, 3U);
            EXPECT_EQ(moe.stats().mapped_pages, 3U); // 6 - 3 = 3
            EXPECT_EQ(scratch.encoder_mapped_pages(), 4U);
        }
        EXPECT_EQ(scratch.encoder_mapped_pages(), 0U);
    }
    driver.expect_zero_leaks();
}

TEST(MoeArenaTest, TailFirstDescendingUnmapPreservesContiguousPrefixOnFault) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x42U)), WARP_OK);
    FakeMoeTransferBackend xfer;

    {
        auto reservoir = create_reservoir_or_fail(driver, 16ULL);
        ASSERT_NE(reservoir, nullptr);

        MoeArenaConfig cfg{};
        cfg.num_layers = 2U;
        cfg.num_experts = 4U;
        cfg.blob_stride_bytes = kStride1769K;
        cfg.backing_mode = MoeBackingMode::FullResidentDirect;
        cfg.d_expert_slot_va = xfer.expected_d_slot_va;
        cfg.transfer_ops = xfer.make_ops();

        auto moe_out = MoeArena::create(*reservoir, quiescer, cfg);
        ASSERT_TRUE(moe_out.ok());
        MoeArena& moe = **moe_out.value;
        ASSERT_EQ(moe.seed_from_profile({}, 7U, make_stream(0x42U), make_stream(0x42U)), WARP_OK);
        ASSERT_EQ(moe.stats().mapped_pages, 7U);

        // Inject cuMemUnmap failure on 2nd page unmapped:
        // Tail-first descending order [6, 5, 4, 3] unmaps page 6 cleanly and fails on page 5,
        // preserving contiguous prefix [0 .. 6) with ZERO interior holes!
        driver.inject_fault(VmmOp::MemUnmap, 2ULL, WARP_ERR_CUDA);
        EXPECT_EQ(moe.retract_tail_pages(3U, make_stream(0x42U)), WARP_ERR_CUDA);
        EXPECT_EQ(moe.stats().mapped_pages, 6U);
        for (size_t p = 0U; p < 6U; ++p) {
            EXPECT_TRUE(moe.virtual_arena().is_page_mapped(p)) << "page " << p;
        }
        EXPECT_FALSE(moe.virtual_arena().is_page_mapped(6U));
        EXPECT_EQ(driver.mapping_prot(moe.virtual_arena().page_va(6U)), VmmAccessProt::Read);

        // Retry retraction and subsequent expansion both succeed cleanly on contiguous prefix.
        ASSERT_EQ(moe.retract_tail_pages(3U, make_stream(0x42U)), WARP_OK);
        EXPECT_EQ(moe.stats().mapped_pages, 3U);
        for (size_t p = 0U; p < 3U; ++p) {
            EXPECT_TRUE(moe.virtual_arena().is_page_mapped(p));
        }
        for (size_t p = 3U; p < 7U; ++p) {
            EXPECT_FALSE(moe.virtual_arena().is_page_mapped(p));
        }
        ASSERT_EQ(moe.expand_tail_pages(7U), WARP_OK);
        EXPECT_EQ(moe.stats().mapped_pages, 7U);

        // Same invariant when seed_from_profile shrinks mapped pages under a partial MemUnmap fault.
        driver.inject_fault(VmmOp::MemUnmap, 2ULL, WARP_ERR_CUDA);
        EXPECT_EQ(moe.seed_from_profile({}, 3U, make_stream(0x42U), make_stream(0x42U)),
                  WARP_ERR_CUDA);
        EXPECT_EQ(moe.stats().mapped_pages, 6U);
        for (size_t p = 0U; p < 6U; ++p) {
            EXPECT_TRUE(moe.virtual_arena().is_page_mapped(p)) << "page " << p;
        }
        EXPECT_FALSE(moe.virtual_arena().is_page_mapped(6U));
    }
    driver.expect_zero_leaks();
}

TEST(MoeArenaTest, SeedCrossStreamSyncLiveReSeedDefaultStreamAndNullOpNegativeControls) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    const VmmStreamHandle copy_s = make_stream(0x51U);
    const VmmStreamHandle compute_s = make_stream(0x52U);
    ASSERT_EQ(quiescer.register_stream(compute_s), WARP_OK);
    // Deliberately do NOT register copy_s in quiescer to prove seed_from_profile explicitly syncs
    // copy_stream before uploading d_expert_slot on compute_stream!

    FakeMoeTransferBackend xfer;

    {
        auto reservoir = create_reservoir_or_fail(driver, 16ULL);
        ASSERT_NE(reservoir, nullptr);

        constexpr uint32_t kLayers = 1U;
        constexpr uint32_t kExperts = 4U;
        constexpr uint64_t kStride = 512ULL * 1024ULL;
        const std::vector<std::byte> host_mirror =
            make_host_expert_mirror(kLayers * kExperts, kStride);

        MoeArenaConfig cfg{};
        cfg.num_layers = kLayers;
        cfg.num_experts = kExperts;
        cfg.blob_stride_bytes = kStride;
        cfg.backing_mode = MoeBackingMode::HybridPinned;
        cfg.host_experts_base = host_mirror.data();
        cfg.host_experts_bytes = host_mirror.size();
        cfg.d_expert_slot_va = xfer.expected_d_slot_va;
        cfg.default_compute_stream = compute_s;
        cfg.transfer_ops = xfer.make_ops();

        auto moe_out = MoeArena::create(*reservoir, quiescer, cfg);
        ASSERT_TRUE(moe_out.ok());
        MoeArena& moe = **moe_out.value;

        // 1. Cross-stream seed with compute_stream=nullptr falls back to default_compute_stream
        //    and explicitly syncs copy_s BEFORE uploading d_expert_slot on compute_s!
        driver.clear_synced_streams();
        xfer.trace.clear();
        const std::array<float, 4> p1 = {10.0F, 20.0F, 30.0F, 40.0F};
        ASSERT_EQ(moe.seed_from_profile(p1, 1U, copy_s, /*compute_stream=*/nullptr), WARP_OK);
        EXPECT_EQ(xfer.last_upload_stream, compute_s);
        const std::vector<VmmStreamHandle> synced1 = driver.synced_streams();
        const auto copy_sync_it = std::ranges::find(synced1, copy_s);
        ASSERT_NE(copy_sync_it, synced1.end());
        // Last sync must be compute_s (from quiesced_upload_and_sync_transition), after copy_s!
        ASSERT_FALSE(synced1.empty());
        EXPECT_EQ(synced1.back(), compute_s);
        EXPECT_LT(std::distance(synced1.begin(), copy_sync_it),
                  static_cast<std::ptrdiff_t>(synced1.size() - 1U));

        // 2. Live re-seed (hot_expert_count > 0) MUST upload cleared -1s before H2D overwrites!
        xfer.trace.clear();
        const std::array<float, 4> p2 = {40.0F, 30.0F, 20.0F, 10.0F};
        ASSERT_EQ(moe.seed_from_profile(p2, 1U, copy_s, nullptr), WARP_OK);
        ASSERT_GE(xfer.trace.size(), 6U);
        EXPECT_EQ(xfer.trace.front(), "upload_cold");
        EXPECT_EQ(xfer.trace[1], "h2d");
        EXPECT_EQ(xfer.trace.back(), "upload_hot");
        EXPECT_EQ(xfer.last_upload_stream, compute_s);

        // 3. Default compute stream propagates through submit/poll/retract when nullptr is passed.
        xfer.last_upload_stream = nullptr;
        ASSERT_EQ(moe.retract_tail_pages(0U, nullptr), WARP_OK);
        EXPECT_EQ(xfer.last_upload_stream, compute_s);

        // 4. Negative controls: missing backing-mode loader MUST return WARP_ERR_UNSUPPORTED (no
        //    silent no-op) when transfer backend / slot table is active!
        MoeTransferOps missing_direct = xfer.make_ops();
        missing_direct.load_direct_to_vram = nullptr;
        MoeArenaConfig direct_cfg = cfg;
        direct_cfg.backing_mode = MoeBackingMode::FullResidentDirect;
        direct_cfg.transfer_ops = missing_direct;
        auto direct_moe_out = MoeArena::create(*reservoir, quiescer, direct_cfg);
        ASSERT_TRUE(direct_moe_out.ok());
        EXPECT_EQ((*direct_moe_out.value)->seed_from_profile({}, 1U, copy_s, compute_s),
                  WARP_ERR_UNSUPPORTED);

        MoeTransferOps missing_h2d = xfer.make_ops();
        missing_h2d.copy_h2d_async = nullptr;
        MoeArenaConfig h2d_cfg = cfg;
        h2d_cfg.transfer_ops = missing_h2d;
        auto h2d_moe_out = MoeArena::create(*reservoir, quiescer, h2d_cfg);
        ASSERT_TRUE(h2d_moe_out.ok());
        EXPECT_EQ((*h2d_moe_out.value)->seed_from_profile({}, 1U, copy_s, compute_s),
                  WARP_ERR_UNSUPPORTED);

        // 5. Coordinator validates blob_stride_bytes on build_expert_ptrs and enqueue_batch_copies,
        //    and returns WARP_ERR_UNSUPPORTED when active backing mode loader is null.
        auto coord_match =
            MoePrefillStreamCoordinator::create(0x80000000ULL, 4ULL * kStride, kStride, 2U);
        ASSERT_TRUE(coord_match.ok());
        const auto batches = coord_match.value->plan_layer(**direct_moe_out.value, 0U);
        ASSERT_FALSE(batches.empty());
        EXPECT_EQ(
            coord_match.value->enqueue_batch_copies(**direct_moe_out.value, batches[0], copy_s),
            WARP_ERR_UNSUPPORTED);
        EXPECT_EQ(coord_match.value->enqueue_batch_copies(**h2d_moe_out.value, batches[0], copy_s),
                  WARP_ERR_UNSUPPORTED);

        auto coord_mismatch =
            MoePrefillStreamCoordinator::create(0x80000000ULL, 8ULL * kStride, 2ULL * kStride, 2U);
        ASSERT_TRUE(coord_mismatch.ok());
        std::vector<VmmDevicePtr> ptrs(kExperts, 0xDEADBEEFULL);
        EXPECT_EQ(coord_mismatch.value->build_expert_ptrs(moe, 0U, batches[0], ptrs),
                  WARP_ERR_INVALID_ARG);
        EXPECT_EQ(coord_mismatch.value->enqueue_batch_copies(moe, batches[0], copy_s),
                  WARP_ERR_INVALID_ARG);
    }
    driver.expect_zero_leaks();
}

TEST(MoeArenaTest, PrefillStreamCoordinatorDoubleBufferingAndExpertPtrs) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    FakeMoeTransferBackend xfer;

    {
        auto reservoir = create_reservoir_or_fail(driver, 32ULL);
        ASSERT_NE(reservoir, nullptr);

        constexpr uint32_t kLayers = 1U;
        constexpr uint32_t kExperts = 8U;
        constexpr uint64_t kSmallStride = 512ULL * 1024ULL; // 512 KiB (128 x 4096 B)
        const std::vector<std::byte> host_mirror =
            make_host_expert_mirror(kLayers * kExperts, kSmallStride);

        MoeArenaConfig cfg{};
        cfg.num_layers = kLayers;
        cfg.num_experts = kExperts;
        cfg.blob_stride_bytes = kSmallStride;
        cfg.backing_mode = MoeBackingMode::HybridPinned;
        cfg.host_experts_base = host_mirror.data();
        cfg.host_experts_bytes = host_mirror.size();
        cfg.transfer_ops = xfer.make_ops();

        auto moe_out = MoeArena::create(*reservoir, quiescer, cfg);
        ASSERT_TRUE(moe_out.ok());
        MoeArena& moe = **moe_out.value;

        // Map 1 page (2 MiB -> 4 slots): experts 0, 1, 2, 3 resident; 4, 5, 6, 7 cold.
        const std::array<float, 8> coord_prof = {8.F, 7.F, 6.F, 5.F, 4.F, 3.F, 2.F, 1.F};
        ASSERT_EQ(moe.seed_from_profile(coord_prof, 1U), WARP_OK);
        ASSERT_EQ(moe.stats().hot_expert_count, 4U);

        // Scratch double buffer: 2 banks x 2 slots x 512 KiB = 2 MiB.
        auto scratch_out =
            ScratchArena::create(*reservoir, quiescer,
                                 ScratchArenaConfig{.slab_bytes = 2ULL * kVmmPageBytes,
                                                    .encoder_region_bytes = 2ULL * kVmmPageBytes,
                                                    .persistent_bytes = 0ULL});
        ASSERT_TRUE(scratch_out.ok());
        ScratchArena scratch = std::move(*scratch_out.value);

        auto slice_out = scratch.alloc(2ULL * 2ULL * kSmallStride, 256ULL);
        ASSERT_TRUE(slice_out.ok());

        // Negative control: too-small scratch rejected.
        EXPECT_EQ(
            MoePrefillStreamCoordinator::create(slice_out.value->va, kSmallStride, kSmallStride, 2U)
                .status,
            WARP_ERR_INVALID_ARG);

        auto coord_out = MoePrefillStreamCoordinator::create(
            slice_out.value->va, slice_out.value->size_bytes, kSmallStride, /*batch_slots=*/2U);
        ASSERT_TRUE(coord_out.ok());
        const MoePrefillStreamCoordinator& coord = *coord_out.value;

        // Active experts include resident (0, 2) and duplicates of cold (4, 4, 5, 6, 7).
        const std::vector<uint32_t> active = {0U, 2U, 4U, 4U, 5U, 6U, 7U};
        const std::vector<MoeStreamBatch> batches = coord.plan_layer(moe, 0U, active);
        ASSERT_EQ(batches.size(), 2U);
        EXPECT_EQ(batches[0].bank, 0U);
        ASSERT_EQ(batches[0].copies.size(), 2U);
        EXPECT_EQ(batches[0].copies[0].expert, 4U);
        EXPECT_EQ(batches[0].copies[1].expert, 5U);
        EXPECT_EQ(batches[0].copies[0].dst_va, coord.slot_va(0U, 0U));
        EXPECT_EQ(batches[0].copies[1].dst_va, coord.slot_va(0U, 1U));

        EXPECT_EQ(batches[1].bank, 1U);
        ASSERT_EQ(batches[1].copies.size(), 2U);
        EXPECT_EQ(batches[1].copies[0].expert, 6U);
        EXPECT_EQ(batches[1].copies[1].expert, 7U);
        EXPECT_EQ(batches[1].copies[0].dst_va, coord.slot_va(1U, 0U));
        EXPECT_EQ(batches[1].copies[1].dst_va, coord.slot_va(1U, 1U));

        // Sentinel pre-fill expert_ptrs with garbage before building.
        std::vector<VmmDevicePtr> expert_ptrs(kExperts, 0xDEADBEEFDEADBEEFULL);
        ASSERT_EQ(coord.build_expert_ptrs(moe, 0U, batches[0], expert_ptrs), WARP_OK);
        EXPECT_EQ(expert_ptrs[0], moe.expert_va(0U, 0U));
        EXPECT_EQ(expert_ptrs[3], moe.expert_va(0U, 3U));
        EXPECT_EQ(expert_ptrs[4], coord.slot_va(0U, 0U));
        EXPECT_EQ(expert_ptrs[5], coord.slot_va(0U, 1U));
        EXPECT_EQ(expert_ptrs[6], 0ULL);
        EXPECT_EQ(expert_ptrs[7], 0ULL);

        // Enqueue copies and verify host bytes land at scratch slot VAs.
        ASSERT_EQ(coord.enqueue_batch_copies(moe, batches[0], make_stream(0x50U)), WARP_OK);
        const std::vector<std::byte> e4_bytes = xfer.read_slot_bytes(coord.slot_va(0U, 0U));
        ASSERT_EQ(e4_bytes.size(), kSmallStride);
        EXPECT_EQ(
            std::memcmp(e4_bytes.data(), host_mirror.data() + (4U * kSmallStride), kSmallStride),
            0);
    }
    driver.expect_zero_leaks();
}

TEST(MoeArenaTest, MultiThreadedTsanStressActivationsPromotionsAndGovernorReclaim) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x60U)), WARP_OK);
    ASSERT_EQ(quiescer.register_stream(make_stream(0x61U)), WARP_OK);

    FakeMoeTransferBackend xfer;
    xfer.auto_ready_events = true;

    {
        auto reservoir = create_reservoir_or_fail(driver, 32ULL);
        ASSERT_NE(reservoir, nullptr);

        constexpr uint32_t kLayers = 2U;
        constexpr uint32_t kExperts = 8U;
        constexpr uint64_t kStride = 512ULL * 1024ULL;
        const std::vector<std::byte> host_mirror =
            make_host_expert_mirror(kLayers * kExperts, kStride);

        MoeArenaConfig cfg{};
        cfg.num_layers = kLayers;
        cfg.num_experts = kExperts;
        cfg.blob_stride_bytes = kStride;
        cfg.backing_mode = MoeBackingMode::HybridPinned;
        cfg.host_experts_base = host_mirror.data();
        cfg.host_experts_bytes = host_mirror.size();
        cfg.d_expert_slot_va = xfer.expected_d_slot_va;
        cfg.min_pages = 1U;
        cfg.ewma_decay = 0.80F;
        cfg.hysteresis_ratio = 1.10F;
        cfg.max_in_flight_promotions = 2U;
        cfg.transfer_ops = xfer.make_ops();

        auto moe_out = MoeArena::create(*reservoir, quiescer, cfg);
        ASSERT_TRUE(moe_out.ok());
        MoeArena& moe = **moe_out.value;
        ASSERT_EQ(moe.seed_from_profile({}, 3U, make_stream(0x61U), make_stream(0x60U)), WARP_OK);

        core::MemoryGovernorCore gov;
        ASSERT_EQ(gov.register_arena(moe.make_governor_descriptor("stress:va_moe", "stress")),
                  WARP_OK);

        auto coord_out =
            MoePrefillStreamCoordinator::create(0x80000000ULL, 4ULL * kStride, kStride, 2U);
        ASSERT_TRUE(coord_out.ok());
        const MoePrefillStreamCoordinator& coord = *coord_out.value;

        std::atomic<bool> stop{false};

        // Execution thread holding StreamQuiescer::ExecutionGuard (shared gate_mu_) while reading
        // MoeArena and recording activations concurrently with promotions & GovernorArena reclaim!
        // Proves zero AB-BA lock-order inversion between MoeArena and StreamQuiescer.
        std::thread guarded_executor([&]() {
            uint32_t step = 0U;
            std::vector<uint32_t> counts(kLayers * kExperts, 0U);
            std::vector<VmmDevicePtr> ptrs(kExperts, 0ULL);
            while (!stop.load(std::memory_order_acquire)) {
                const auto guard = quiescer.acquire_execution_guard();
                EXPECT_TRUE(guard.owns_lock());
                const uint32_t layer = step % kLayers;
                for (uint32_t e = 0U; e < kExperts; ++e) {
                    (void)moe.expert_slot(layer, e);
                    (void)moe.expert_va(layer, e);
                }
                std::ranges::fill(counts, 0U);
                counts[step % (kLayers * kExperts)] = 40U;
                EXPECT_EQ(moe.record_activations(counts), WARP_OK);
                const auto batches = coord.plan_layer(moe, layer);
                if (!batches.empty()) {
                    EXPECT_EQ(coord.build_expert_ptrs(moe, layer, batches[0], ptrs), WARP_OK);
                }
                ++step;
            }
        });

        std::thread activator([&]() {
            uint32_t phase = 0U;
            while (!stop.load(std::memory_order_acquire)) {
                std::vector<uint32_t> counts(kLayers * kExperts, 0U);
                counts[phase % (kLayers * kExperts)] = 50U;
                counts[(phase + 5U) % (kLayers * kExperts)] = 30U;
                EXPECT_EQ(moe.record_activations(counts), WARP_OK);
                ++phase;
            }
        });

        std::thread observer([&]() {
            while (!stop.load(std::memory_order_acquire)) {
                (void)moe.stats();
                (void)moe.reclaimable_pages();
                (void)moe.snapshot_slot_table();
                const auto acct = gov.reconcile_vram_accounting();
                EXPECT_LE(acct.moe.vram_bytes, 4ULL * kVmmPageBytes);
            }
        });

        std::thread promoter([&]() {
            for (int i = 0; i < 60; ++i) {
                const auto s =
                    moe.submit_pending_promotions(make_stream(0x61U), make_stream(0x60U));
                EXPECT_TRUE(s.ok());
                const auto c = moe.poll_and_commit_promotions(make_stream(0x60U));
                EXPECT_TRUE(c.ok());
            }
        });

        for (int iter = 0; iter < 30; ++iter) {
            (void)gov.reclaim_unpinned_pages_for_borrow(1U);
            EXPECT_EQ(moe.expand_tail_pages(3U), WARP_OK);
        }

        promoter.join();
        stop.store(true, std::memory_order_release);
        guarded_executor.join();
        activator.join();
        observer.join();

        ASSERT_EQ(gov.unregister_arena("stress:va_moe"), WARP_OK);
        const MoeArenaStats final_stats = moe.stats();
        EXPECT_LE(final_stats.hot_expert_count, final_stats.slot_capacity);
    }
    EXPECT_EQ(xfer.live_events, 0ULL);
    driver.expect_zero_leaks();
}

TEST(MoeArenaTest, ScopedEncoderBorrowAutoDropRestoresAllRetractedMoePagesZeroLeftover) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x70U)), WARP_OK);

    {
        // Tight zero-headroom reservoir: max_pages = 12 (11 usable + 1 Zero-Page):
        // - ScratchArena slab = 2 pages
        // - MoeArena = 7 pages (min_pages = 2 -> 5 reclaimable)
        // - KvArena = 2 pages (reclaimable, must stay untouched)
        // Total in-use = 11, free_pool = 0!
        auto reservoir = create_reservoir_or_fail(driver, 12ULL);
        ASSERT_NE(reservoir, nullptr);

        auto scratch_out =
            ScratchArena::create(*reservoir, quiescer,
                                 ScratchArenaConfig{.slab_bytes = 2ULL * kVmmPageBytes,
                                                    .encoder_region_bytes = 8ULL * kVmmPageBytes,
                                                    .persistent_bytes = 0ULL});
        ASSERT_TRUE(scratch_out.ok()) << scratch_out.error;
        ScratchArena scratch = std::move(*scratch_out.value);

        MoeArenaConfig moe_cfg{};
        moe_cfg.num_layers = 2U;
        moe_cfg.num_experts = 4U;
        moe_cfg.blob_stride_bytes = kStride1769K;
        moe_cfg.backing_mode = MoeBackingMode::FullResidentDirect;
        moe_cfg.min_pages = 2U;
        auto moe_out = MoeArena::create(*reservoir, quiescer, moe_cfg);
        ASSERT_TRUE(moe_out.ok()) << moe_out.error;
        MoeArena& moe = **moe_out.value;
        ASSERT_EQ(moe.seed_from_profile({}, 7U), WARP_OK);

        auto kv_out = KvArena::create(*reservoir, quiescer,
                                      KvArenaConfig{.va_capacity_bytes = 4ULL * kVmmPageBytes,
                                                    .sub_block_bytes = kKvSubBlock64KiB});
        ASSERT_TRUE(kv_out.ok()) << kv_out.error;
        KvArena kv = std::move(*kv_out.value);
        std::vector<uint32_t> blocks;
        for (int i = 0; i < 64; ++i) {
            auto blk = kv.acquire_block();
            ASSERT_TRUE(blk.ok());
            blocks.push_back(*blk.value);
        }
        for (uint32_t b : blocks) {
            ASSERT_EQ(kv.release_block(b), WARP_OK);
        }
        ASSERT_EQ(reservoir->in_use_pages(), 11U);
        ASSERT_EQ(reservoir->free_pool_pages(), 0U);

        core::MemoryGovernorCore gov;
        core::GovernorArenaDescriptor moe_desc = moe.make_governor_descriptor("m:va_moe", "m");
        moe_desc.callbacks.restore_pages_fn = [&moe](size_t max_pages) -> size_t {
            const MoeArenaStats st = moe.stats();
            const size_t target = std::min(st.mapped_pages + max_pages, st.max_pages);
            if (target <= st.mapped_pages) {
                return 0U;
            }
            (void)moe.expand_tail_pages(target);
            const size_t after = moe.stats().mapped_pages;
            return (after > st.mapped_pages) ? (after - st.mapped_pages) : 0U;
        };
        ASSERT_EQ(gov.register_arena(std::move(moe_desc)), WARP_OK);

        core::GovernorArenaDescriptor kv_desc{};
        kv_desc.arena_id = "m:va_kv";
        kv_desc.owner_model_id = "m";
        kv_desc.accounting_class = core::ArenaAccountingClass::VramElasticKv;
        kv_desc.callbacks.mapped_pages_fn = [&kv]() noexcept { return kv.mapped_pages(); };
        kv_desc.callbacks.reclaimable_pages_fn = [&kv]() noexcept { return kv.mapped_pages(); };
        kv_desc.callbacks.reclaim_pages_fn = [&kv](size_t max_p) {
            auto r = kv.reclaim_empty_pages(max_p);
            return r.ok() ? *r.value : 0U;
        };
        ASSERT_EQ(gov.register_arena(std::move(kv_desc)), WARP_OK);

        scratch.set_encoder_borrow_reclaim_callback([&](size_t needed_pages) -> warp_status_t {
            const size_t reclaimed = gov.reclaim_unpinned_pages_for_borrow(needed_pages);
            return (reclaimed >= needed_pages) ? WARP_OK : WARP_REFUSED_CAPACITY;
        });
        scratch.set_encoder_borrow_release_callback(
            [&](size_t released_pages) { (void)gov.on_encoder_borrow_released(released_pages); });

        // Single borrow: retracts 5 pages from VA_MoE (7 -> 2), then drop restores 100% (2 -> 7)
        // with 0 unreturned pages left in the reservoir free pool.
        {
            auto borrow = ScopedEncoderBorrow::acquire_auto(scratch, 5U);
            ASSERT_TRUE(borrow.ok()) << borrow.error;
            EXPECT_EQ(borrow.value->rel_start_page(), 0U);
            EXPECT_EQ(moe.stats().mapped_pages, 2U);
            EXPECT_EQ(kv.mapped_pages(), 2U);
            EXPECT_EQ(gov.borrowed_deficit_pages("m:va_moe"), 5U);
            EXPECT_EQ(scratch.encoder_mapped_pages(), 5U);
        }
        EXPECT_EQ(scratch.encoder_mapped_pages(), 0U);
        EXPECT_EQ(moe.stats().mapped_pages, 7U);
        EXPECT_EQ(kv.mapped_pages(), 2U);
        EXPECT_EQ(gov.borrowed_deficit_pages("m:va_moe"), 0U);
        EXPECT_EQ(reservoir->in_use_pages(), 11U);
        EXPECT_EQ(reservoir->free_pool_pages(), 0U);

        // Concurrent Pipeline A + Pipeline B style multi-borrow under TSan: two threads borrow
        // 2 pages each concurrently (4 <= 5 reclaimable) -> disjoint VA ranges, 100% restored.
        std::mutex check_mu;
        std::vector<uint8_t> active_pages(scratch.encoder_total_pages(), 0U);
        std::atomic<bool> overlap_found{false};
        auto run_worker = [&]() {
            for (int i = 0; i < 20; ++i) {
                auto b = ScopedEncoderBorrow::acquire_auto(scratch, 2U);
                ASSERT_TRUE(b.ok()) << b.error;
                const size_t start = b.value->rel_start_page();
                {
                    const std::scoped_lock lk(check_mu);
                    for (size_t p = 0U; p < 2U; ++p) {
                        if (active_pages[start + p] != 0U) {
                            overlap_found.store(true, std::memory_order_relaxed);
                        }
                        active_pages[start + p] = 1U;
                    }
                }
                std::this_thread::yield();
                {
                    const std::scoped_lock lk(check_mu);
                    for (size_t p = 0U; p < 2U; ++p) {
                        active_pages[start + p] = 0U;
                    }
                }
            }
        };
        std::thread t1(run_worker);
        std::thread t2(run_worker);
        t1.join();
        t2.join();

        EXPECT_FALSE(overlap_found.load());
        EXPECT_EQ(scratch.encoder_mapped_pages(), 0U);
        EXPECT_EQ(moe.stats().mapped_pages, 7U);
        EXPECT_EQ(gov.borrowed_deficit_pages(), 0U);
        EXPECT_EQ(reservoir->in_use_pages(), 11U);
        EXPECT_EQ(reservoir->free_pool_pages(), 0U);
    }
    driver.expect_zero_leaks();
}

TEST(MoeArenaTest, FailedEncoderBorrowRollbackRestoresReclaimedMoePages) {
    FakeVmmDriver driver;
    StreamQuiescer quiescer(driver.make_ops());
    ASSERT_EQ(quiescer.register_stream(make_stream(0x71U)), WARP_OK);

    {
        // Tight zero-headroom reservoir: max_pages = 10 (9 usable + 1 Zero-Page):
        // - ScratchArena slab = 2 pages
        // - MoeArena = 7 pages (min_pages = 2 -> 5 reclaimable)
        // Total in-use = 9, free_pool = 0!
        auto reservoir = create_reservoir_or_fail(driver, 10ULL);
        ASSERT_NE(reservoir, nullptr);

        auto scratch_out =
            ScratchArena::create(*reservoir, quiescer,
                                 ScratchArenaConfig{.slab_bytes = 2ULL * kVmmPageBytes,
                                                    .encoder_region_bytes = 8ULL * kVmmPageBytes,
                                                    .persistent_bytes = 0ULL});
        ASSERT_TRUE(scratch_out.ok()) << scratch_out.error;
        ScratchArena scratch = std::move(*scratch_out.value);

        MoeArenaConfig moe_cfg{};
        moe_cfg.num_layers = 2U;
        moe_cfg.num_experts = 4U;
        moe_cfg.blob_stride_bytes = kStride1769K;
        moe_cfg.backing_mode = MoeBackingMode::FullResidentDirect;
        moe_cfg.min_pages = 2U;
        auto moe_out = MoeArena::create(*reservoir, quiescer, moe_cfg);
        ASSERT_TRUE(moe_out.ok()) << moe_out.error;
        MoeArena& moe = **moe_out.value;
        ASSERT_EQ(moe.seed_from_profile({}, 7U), WARP_OK);
        ASSERT_EQ(reservoir->in_use_pages(), 9U);
        ASSERT_EQ(reservoir->free_pool_pages(), 0U);

        core::MemoryGovernorCore gov;
        core::GovernorArenaDescriptor moe_desc = moe.make_governor_descriptor("m:va_moe", "m");
        moe_desc.callbacks.restore_pages_fn = [&moe](size_t max_pages) -> size_t {
            const MoeArenaStats st = moe.stats();
            const size_t target = std::min(st.mapped_pages + max_pages, st.max_pages);
            if (target <= st.mapped_pages) {
                return 0U;
            }
            (void)moe.expand_tail_pages(target);
            const size_t after = moe.stats().mapped_pages;
            return (after > st.mapped_pages) ? (after - st.mapped_pages) : 0U;
        };
        ASSERT_EQ(gov.register_arena(std::move(moe_desc)), WARP_OK);

        bool inject_memmap_fault_after_reclaim = false;
        scratch.set_encoder_borrow_reclaim_callback([&](size_t needed_pages) -> warp_status_t {
            const size_t reclaimed = gov.reclaim_unpinned_pages_for_borrow(needed_pages);
            if (reclaimed < needed_pages) {
                return WARP_REFUSED_CAPACITY;
            }
            if (inject_memmap_fault_after_reclaim) {
                inject_memmap_fault_after_reclaim = false;
                driver.inject_fault(VmmOp::MemMap, 2ULL, WARP_ERR_CUDA);
            }
            return WARP_OK;
        });
        scratch.set_encoder_borrow_release_callback(
            [&](size_t released_pages) { (void)gov.on_encoder_borrow_released(released_pages); });

        // 1. Partial-reclaim failure: request 6 pages when VA_MoE only has 5 reclaimable.
        //    All 5 reclaimed pages must roll back into VA_MoE with 0 stranded pages and 0 deficit.
        const auto partial_fail = ScopedEncoderBorrow::acquire_auto(scratch, 6U);
        EXPECT_FALSE(partial_fail.ok());
        EXPECT_EQ(partial_fail.status, WARP_REFUSED_CAPACITY);
        EXPECT_EQ(scratch.encoder_mapped_pages(), 0U);
        EXPECT_EQ(moe.stats().mapped_pages, 7U);
        EXPECT_EQ(gov.borrowed_deficit_pages("m:va_moe"), 0U);
        EXPECT_EQ(gov.borrowed_deficit_pages(), 0U);
        EXPECT_EQ(reservoir->in_use_pages(), 9U);
        EXPECT_EQ(reservoir->free_pool_pages(), 0U);

        // 2. Post-reclaim MemMap failure: VA_MoE retracts all 5 pages, retry map_range fails on
        //    page 1 (rolls back page 0 to Zero-Page without poisoning), and ScratchArena restores
        //    all 5 pages back to VA_MoE outside encoder_mu_.
        inject_memmap_fault_after_reclaim = true;
        const auto memmap_fail = ScopedEncoderBorrow::acquire_auto(scratch, 5U);
        EXPECT_FALSE(memmap_fail.ok());
        EXPECT_EQ(memmap_fail.status, WARP_ERR_CUDA);
        EXPECT_FALSE(scratch.virtual_arena().is_poisoned());
        EXPECT_EQ(scratch.encoder_mapped_pages(), 0U);
        EXPECT_EQ(moe.stats().mapped_pages, 7U);
        EXPECT_EQ(gov.borrowed_deficit_pages("m:va_moe"), 0U);
        EXPECT_EQ(gov.borrowed_deficit_pages(), 0U);
        EXPECT_EQ(reservoir->in_use_pages(), 9U);
        EXPECT_EQ(reservoir->free_pool_pages(), 0U);

        // Positive control: reservation was released cleanly so a 5-page borrow succeeds next.
        {
            auto ok_borrow = ScopedEncoderBorrow::acquire_auto(scratch, 5U);
            ASSERT_TRUE(ok_borrow.ok()) << ok_borrow.error;
            EXPECT_EQ(ok_borrow.value->rel_start_page(), 0U);
            EXPECT_EQ(moe.stats().mapped_pages, 2U);
            EXPECT_EQ(gov.borrowed_deficit_pages("m:va_moe"), 5U);
        }
        EXPECT_EQ(scratch.encoder_mapped_pages(), 0U);
        EXPECT_EQ(moe.stats().mapped_pages, 7U);
        EXPECT_EQ(gov.borrowed_deficit_pages(), 0U);
        EXPECT_EQ(reservoir->in_use_pages(), 9U);
        EXPECT_EQ(reservoir->free_pool_pages(), 0U);
    }
    driver.expect_zero_leaks();
}

} // namespace
} // namespace warp
