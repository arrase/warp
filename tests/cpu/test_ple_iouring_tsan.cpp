#include "warp/ple/ple_host.hpp"
#include "warp/ple/ple_types.hpp"

#include <fcntl.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace warp::ple {
namespace {

constexpr uint8_t kByteSentinel = 0x5AU;

[[nodiscard]] size_t count_open_fds() {
    size_t count = 0U;
    for (const auto& entry : std::filesystem::directory_iterator("/proc/self/fd")) {
        (void)entry;
        ++count;
    }
    return count;
}

void fill_row(uint64_t row_id, uint8_t out[kPleRowBytes]) noexcept {
    uint64_t s = PleNGramHasher::splitmix64(row_id ^ 0x1122334455667788ULL);
    for (uint32_t i = 0U; i < kPleRowBytes; ++i) {
        if ((i & 7U) == 0U) {
            s = PleNGramHasher::splitmix64(s + static_cast<uint64_t>(i));
        }
        out[i] = static_cast<uint8_t>((s >> ((i & 7U) * 8U)) & 0xFFULL);
    }
}

[[nodiscard]] std::vector<uint8_t> build_image(uint64_t row_count) {
    const uint64_t bytes = compute_ple_section_bytes(row_count);
    std::vector<uint8_t> img(static_cast<size_t>(bytes), 0U);
    std::array<uint8_t, kPleRowBytes> row{};
    for (uint64_t r = 0ULL; r < row_count; ++r) {
        fill_row(r, row.data());
        const PleDiskReadSpan span = compute_ple_disk_read_span(0ULL, r);
        const uint64_t off = span.aligned_offset + static_cast<uint64_t>(span.intra_offset);
        std::memcpy(img.data() + off, row.data(), kPleRowBytes);
    }
    return img;
}

[[nodiscard]] std::filesystem::path pick_direct_io_dir() {
    const std::array<std::filesystem::path, 2U> candidates = {
        std::filesystem::path("/var/tmp"),
        std::filesystem::current_path(),
    };
    const auto pid = static_cast<unsigned long>(::getpid());
    for (const auto& dir : candidates) {
        std::error_code ec;
        if (!std::filesystem::is_directory(dir, ec)) {
            continue;
        }
        const auto probe = dir / ("warp_ple_tsan_odirect_probe_" + std::to_string(pid));
        {
            std::ofstream out(probe, std::ios::binary | std::ios::trunc);
            if (!out) {
                continue;
            }
            const std::array<uint8_t, kPlePageBytes> zeros{};
            out.write(reinterpret_cast<const char*>(zeros.data()),
                      static_cast<std::streamsize>(zeros.size()));
        }
        const int fd = ::open(probe.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        std::filesystem::remove(probe, ec);
        if (fd >= 0) {
            (void)::close(fd);
            return dir;
        }
    }
    return std::filesystem::temp_directory_path();
}

struct ScopedPleFile {
    std::filesystem::path path;

    ScopedPleFile(const std::string& name, const std::vector<uint8_t>& content)
        : path(pick_direct_io_dir() / name) {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        const std::vector<uint8_t> pad(kPlePageBytes, 0U);
        out.write(reinterpret_cast<const char*>(pad.data()),
                  static_cast<std::streamsize>(pad.size()));
        out.write(reinterpret_cast<const char*>(content.data()),
                  static_cast<std::streamsize>(content.size()));
        out.flush();
    }

    ~ScopedPleFile() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }

    ScopedPleFile(const ScopedPleFile&) = delete;
    ScopedPleFile& operator=(const ScopedPleFile&) = delete;
};

[[nodiscard]] uint32_t spin_wait_sync_flag(const std::atomic<uint32_t>& flag,
                                           uint32_t expected_seq) noexcept {
    const uint32_t masked_expected = expected_seq & kPleSyncSeqMask;
    while (true) {
        const uint32_t val = flag.load(std::memory_order_acquire);
        if ((val & kPleSyncAbortBit) != 0U ||
            static_cast<int32_t>(((val & kPleSyncSeqMask) - masked_expected) << 2U) >= 0) {
            return val;
        }
        std::this_thread::yield();
    }
}

TEST(PleIoUringTsanTest, AsyncWorkerOverlapNT1To8M512AndKeepAlive) {
    const size_t fds_before = count_open_fds();
    constexpr uint64_t kRows = 2048ULL;
    const auto img = build_image(kRows);
    const ScopedPleFile file("warp_ple_tsan_worker_" + std::to_string(::getpid()) + ".bin", img);

    PleRowCache cache;
    ASSERT_EQ(cache.init(1024U), WARP_OK);

    PleIoUringConfig cfg{};
    cfg.file_path = file.path.string();
    cfg.section_file_offset = kPlePageBytes;
    cfg.row_count = kRows;
    cfg.queue_depth = 64U;
    cfg.keepalive_interval_ms = 5U;

    PleIoWorker worker;
    ASSERT_EQ(worker.open(cfg, &cache), WARP_OK);
    EXPECT_TRUE(worker.is_open());

    // Let anti-ASPM keep-alive pulses fire on the single-issuer worker while idle.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while (worker.stats().keepalive_pulses < 2ULL && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    EXPECT_GE(worker.stats().keepalive_pulses, 2ULL);

    // Double-buffered async NT = 1..8 batches (16..128 rows) + atomic release/acquire handoff.
    std::array<std::vector<uint8_t>, 2U> buffers = {
        std::vector<uint8_t>(size_t{128U} * static_cast<size_t>(kPleRowBytes), kByteSentinel),
        std::vector<uint8_t>(size_t{128U} * static_cast<size_t>(kPleRowBytes), kByteSentinel),
    };
    std::array<std::atomic<uint32_t>, 2U> flags = {0U, 0U};

    uint32_t seq = 1U;
    std::array<uint8_t, kPleRowBytes> expected{};
    for (uint32_t step = 0U; step < 32U; ++step) {
        const size_t nt = (step % kPleMaxSpecWindow) + 1U;
        const size_t num_rows = nt * 16U;
        const size_t lane = step & 1U;

        std::vector<uint64_t> row_ids(num_rows, 0ULL);
        for (size_t i = 0U; i < num_rows; ++i) {
            row_ids[i] = ((static_cast<uint64_t>(step) * 53ULL) + (i * 19ULL)) % kRows;
        }
        // Include explicit cross-page boundary rows (pages 1 and 2 under 56 rows/4 KiB page).
        row_ids[0U] = 56ULL;
        if (num_rows > 1U) {
            row_ids[1U] = 113ULL;
        }

        std::ranges::fill(buffers[lane], kByteSentinel);
        const uint32_t cur_seq = seq++;
        ASSERT_EQ(worker.submit_async(row_ids, buffers[lane].data(), &flags[lane], cur_seq),
                  WARP_OK);

        const uint32_t observed = spin_wait_sync_flag(flags[lane], cur_seq);
        ASSERT_EQ(observed, cur_seq);
        for (size_t i = 0U; i < num_rows; ++i) {
            fill_row(row_ids[i], expected.data());
            ASSERT_EQ(std::memcmp(buffers[lane].data() + (i * kPleRowBytes), expected.data(),
                                  kPleRowBytes),
                      0);
        }
    }

    // M = 512 prefill chunk (8,192 rows) through the same single-issuer async worker.
    constexpr size_t kPrefillRows = size_t{512U} * size_t{16U};
    std::vector<uint64_t> prefill_ids(kPrefillRows, 0ULL);
    for (size_t i = 0U; i < kPrefillRows; ++i) {
        prefill_ids[i] = (i * 37ULL) % kRows;
    }
    std::vector<uint8_t> prefill_dst(kPrefillRows * kPleRowBytes, kByteSentinel);
    std::atomic<uint32_t> prefill_flag{0U};
    uint64_t job_id = 0ULL;
    ASSERT_EQ(worker.submit_async(prefill_ids, prefill_dst.data(), &prefill_flag, 1000U, &job_id),
              WARP_OK);
    ASSERT_EQ(worker.wait_job(job_id), WARP_OK);
    EXPECT_EQ(prefill_flag.load(std::memory_order_acquire), 1000U);

    for (size_t i = 0U; i < kPrefillRows; i += 64U) {
        fill_row(prefill_ids[i], expected.data());
        EXPECT_EQ(
            std::memcmp(prefill_dst.data() + (i * kPleRowBytes), expected.data(), kPleRowBytes), 0);
    }

    EXPECT_EQ(worker.stats().inflight_sqes, 0ULL);
    EXPECT_EQ(worker.stats().inflight_cancels, 0ULL);
    worker.close();
    EXPECT_FALSE(worker.is_open());
    EXPECT_EQ(count_open_fds(), fds_before);
}

TEST(PleIoUringTsanTest, ConcurrentCancelAllObserverAndRecovery) {
    const size_t fds_before = count_open_fds();
    constexpr uint64_t kRows = 1024ULL;
    const auto img = build_image(kRows);
    const ScopedPleFile file("warp_ple_tsan_cancel_" + std::to_string(::getpid()) + ".bin", img);

    PleRowCache cache;
    ASSERT_EQ(cache.init(256U), WARP_OK);

    PleIoUringConfig cfg{};
    cfg.file_path = file.path.string();
    cfg.section_file_offset = kPlePageBytes;
    cfg.row_count = kRows;
    cfg.queue_depth = 32U;
    cfg.keepalive_interval_ms = 5U;

    PleIoWorker worker;
    ASSERT_EQ(worker.open(cfg, &cache), WARP_OK);

    std::atomic<bool> stop_aux{false};
    std::jthread canceller([&] {
        for (int i = 0; i < 12 && !stop_aux.load(std::memory_order_acquire); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            worker.cancel_all();
        }
    });

    std::jthread observer([&] {
        while (!stop_aux.load(std::memory_order_acquire)) {
            const PleIoStats st = worker.stats();
            const PleRowCacheStats cst = cache.stats();
            (void)st.disk_reads_issued;
            (void)cst.hits;
            std::this_thread::yield();
        }
    });

    constexpr size_t kBatchRows = 128U;
    std::vector<uint8_t> dst(kBatchRows * kPleRowBytes, kByteSentinel);
    std::vector<uint64_t> row_ids(kBatchRows, 0ULL);
    std::array<uint8_t, kPleRowBytes> expected{};
    uint32_t ok_batches = 0U;
    uint32_t cancelled_batches = 0U;

    for (uint32_t iter = 1U; iter <= 60U; ++iter) {
        for (size_t i = 0U; i < kBatchRows; ++i) {
            row_ids[i] = ((static_cast<uint64_t>(iter) * 97ULL) + (i * 7ULL)) % kRows;
        }
        std::ranges::fill(dst, kByteSentinel);
        std::atomic<uint32_t> flag{0U};
        uint64_t job_id = 0ULL;
        ASSERT_EQ(worker.submit_async(row_ids, dst.data(), &flag, iter, &job_id), WARP_OK);
        const warp_status_t st = worker.wait_job(job_id);
        const uint32_t observed = flag.load(std::memory_order_acquire);

        if (st == WARP_OK) {
            EXPECT_EQ(observed, iter);
            ++ok_batches;
            for (size_t i = 0U; i < kBatchRows; ++i) {
                fill_row(row_ids[i], expected.data());
                ASSERT_EQ(
                    std::memcmp(dst.data() + (i * kPleRowBytes), expected.data(), kPleRowBytes), 0);
            }
        } else {
            EXPECT_EQ(st, WARP_ERR_CANCELLED);
            EXPECT_EQ(observed, kPleSyncAbortBit | iter);
            ++cancelled_batches;
        }
    }

    stop_aux.store(true, std::memory_order_release);
    canceller.join();
    observer.join();
    EXPECT_GT(ok_batches + cancelled_batches, 0U);

    // Post-cancellation clean recovery batch must succeed byte-for-byte.
    std::ranges::fill(dst, kByteSentinel);
    std::atomic<uint32_t> recovery_flag{0U};
    uint64_t recovery_id = 0ULL;
    ASSERT_EQ(worker.submit_async(row_ids, dst.data(), &recovery_flag, 999U, &recovery_id),
              WARP_OK);
    ASSERT_EQ(worker.wait_job(recovery_id), WARP_OK);
    EXPECT_EQ(recovery_flag.load(std::memory_order_acquire), 999U);
    for (size_t i = 0U; i < kBatchRows; ++i) {
        fill_row(row_ids[i], expected.data());
        EXPECT_EQ(std::memcmp(dst.data() + (i * kPleRowBytes), expected.data(), kPleRowBytes), 0);
    }

    EXPECT_EQ(worker.stats().inflight_sqes, 0ULL);
    EXPECT_EQ(worker.stats().inflight_cancels, 0ULL);
    worker.close();
    EXPECT_EQ(count_open_fds(), fds_before);
}

TEST(PleIoUringTsanTest, RowCacheConcurrentMultiThreadLookupInsertClearStress) {
    PleRowCache cache;
    ASSERT_EQ(cache.init(512U), WARP_OK);

    constexpr uint32_t kThreads = 8U;
    constexpr uint32_t kItersPerThread = 2000U;
    std::atomic<int> corrupt_reads{0};
    std::vector<std::jthread> threads;
    threads.reserve(kThreads);

    for (uint32_t tid = 0U; tid < kThreads; ++tid) {
        threads.emplace_back([&, tid] {
            std::array<uint8_t, kPleRowBytes> row{};
            std::array<uint8_t, kPleRowBytes> expected{};
            std::array<uint8_t, kPleRowBytes> actual{};
            for (uint32_t i = 0U; i < kItersPerThread; ++i) {
                const auto key = static_cast<uint64_t>(((tid * 131U) + (i * 17U)) % 1024U);
                if ((i & 3U) == 0U) {
                    fill_row(key, row.data());
                    cache.insert(key, row.data());
                } else if (tid == 0U && i == (kItersPerThread / 2U)) {
                    cache.clear();
                } else {
                    actual.fill(kByteSentinel);
                    if (cache.lookup(key, actual.data())) {
                        fill_row(key, expected.data());
                        if (actual != expected) {
                            corrupt_reads.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                }
                if ((i & 63U) == 0U) {
                    const PleRowCacheStats st = cache.stats();
                    (void)st.insertions;
                }
            }
        });
    }
    threads.clear();

    EXPECT_EQ(corrupt_reads.load(std::memory_order_relaxed), 0);
    const PleRowCacheStats st = cache.stats();
    EXPECT_GT(st.insertions, 0ULL);
}

TEST(PleIoUringTsanTest, WaitJobInvalidIdAndCloseRetainsCancelledStatus) {
    const size_t fds_before = count_open_fds();
    constexpr uint64_t kRows = 1024ULL;
    const auto img = build_image(kRows);
    const ScopedPleFile file("warp_ple_tsan_wait_close_" + std::to_string(::getpid()) + ".bin",
                             img);

    PleIoUringConfig cfg{};
    cfg.file_path = file.path.string();
    cfg.section_file_offset = kPlePageBytes;
    cfg.row_count = kRows;
    cfg.queue_depth = 32U;
    cfg.keepalive_interval_ms = 0U;

    PleIoWorker worker;
    ASSERT_EQ(worker.open(cfg), WARP_OK);

    // Invalid / never-issued job IDs must return WARP_ERR_NOT_FOUND immediately while open.
    EXPECT_EQ(worker.wait_job(0ULL), WARP_ERR_NOT_FOUND);
    EXPECT_EQ(worker.wait_job(999999ULL), WARP_ERR_NOT_FOUND);

    // Waiting a second time on a consumed job ID must also return WARP_ERR_NOT_FOUND immediately.
    const std::array<uint64_t, 4U> single_rows = {0ULL, 1ULL, 56ULL, 113ULL};
    std::vector<uint8_t> single_dst(single_rows.size() * kPleRowBytes, kByteSentinel);
    std::atomic<uint32_t> single_flag{0U};
    uint64_t single_id = 0ULL;
    ASSERT_EQ(worker.submit_async(single_rows, single_dst.data(), &single_flag, 1U, &single_id),
              WARP_OK);
    EXPECT_EQ(worker.wait_job(single_id), WARP_OK);
    EXPECT_EQ(worker.wait_job(single_id), WARP_ERR_NOT_FOUND);

    // Submit a burst of tracked jobs, spawn concurrent waiters, and call close() mid-flight.
    // Every waiter (both concurrent and trailing post-close) must observe WARP_OK or
    // WARP_ERR_CANCELLED — never WARP_ERR_NOT_FOUND.
    constexpr size_t kNumJobs = 16U;
    constexpr size_t kBatchRows = 128U;
    std::vector<std::vector<uint64_t>> batch_rows(kNumJobs, std::vector<uint64_t>(kBatchRows, 0U));
    std::vector<std::vector<uint8_t>> batch_dst(
        kNumJobs, std::vector<uint8_t>(kBatchRows * kPleRowBytes, kByteSentinel));
    std::array<std::atomic<uint32_t>, kNumJobs> flags{};
    std::array<uint64_t, kNumJobs> job_ids{};
    std::array<warp_status_t, kNumJobs> statuses{};
    statuses.fill(WARP_ERR_NOT_FOUND);

    for (size_t j = 0U; j < kNumJobs; ++j) {
        flags[j].store(0U, std::memory_order_relaxed);
        for (size_t i = 0U; i < kBatchRows; ++i) {
            batch_rows[j][i] = ((j * 71ULL) + (i * 13ULL)) % kRows;
        }
        ASSERT_EQ(worker.submit_async(batch_rows[j], batch_dst[j].data(), &flags[j],
                                      static_cast<uint32_t>(j + 10U), &job_ids[j]),
                  WARP_OK);
    }

    // Half of the jobs are waited concurrently while close() executes; the last job is waited
    // strictly after close() returns to verify completed_ retention.
    std::vector<std::jthread> waiters;
    waiters.reserve(kNumJobs - 1U);
    for (size_t j = 0U; j + 1U < kNumJobs; ++j) {
        waiters.emplace_back([&, j] { statuses[j] = worker.wait_job(job_ids[j]); });
    }
    worker.close();
    waiters.clear();

    // Trailing waiter after close() returns must still retrieve the retained status.
    statuses[kNumJobs - 1U] = worker.wait_job(job_ids[kNumJobs - 1U]);

    for (size_t j = 0U; j < kNumJobs; ++j) {
        const auto seq = static_cast<uint32_t>(j + 10U);
        const uint32_t observed = flags[j].load(std::memory_order_acquire);
        EXPECT_TRUE(statuses[j] == WARP_OK || statuses[j] == WARP_ERR_CANCELLED)
            << "unexpected status for job " << j << ": " << statuses[j];
        if (statuses[j] == WARP_OK) {
            EXPECT_EQ(observed, seq);
        } else {
            EXPECT_EQ(observed, kPleSyncAbortBit | seq);
        }
    }

    // Re-opening after close clears retained completions and processes new jobs cleanly.
    ASSERT_EQ(worker.open(cfg), WARP_OK);
    EXPECT_EQ(worker.wait_job(job_ids[0U]), WARP_ERR_NOT_FOUND);
    std::ranges::fill(single_dst, kByteSentinel);
    single_flag.store(0U, std::memory_order_relaxed);
    uint64_t reopen_id = 0ULL;
    ASSERT_EQ(worker.submit_async(single_rows, single_dst.data(), &single_flag, 2U, &reopen_id),
              WARP_OK);
    EXPECT_EQ(worker.wait_job(reopen_id), WARP_OK);
    EXPECT_EQ(single_flag.load(std::memory_order_acquire), 2U);

    worker.close();
    EXPECT_EQ(count_open_fds(), fds_before);
}

} // namespace
} // namespace warp::ple
