#pragma once

#include "warp/ple/ple_types.hpp"

#include <sys/types.h>

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace warp::ple {

struct PleNGramTables {
    std::vector<uint64_t> layer_multipliers;
    std::vector<uint64_t> head_vocab_sizes;
    std::vector<uint64_t> head_offsets;
    uint64_t total_vocab_size = 0ULL;
    uint64_t padded_vocab_size = 0ULL;
};

struct PleNGramSlotState {
    // Ordered oldest-to-newest: prev_tokens[0] = t_{-2}, prev_tokens[1] = t_{-1}.
    std::array<int64_t, 2U> prev_tokens = {0LL, 0LL};

    [[nodiscard]] static constexpr PleNGramSlotState initial(int64_t eos_token_id) noexcept {
        return PleNGramSlotState{{eos_token_id, eos_token_id}};
    }

    [[nodiscard]] constexpr bool operator==(const PleNGramSlotState&) const noexcept = default;
};

class PleNGramHasher {
  public:
    PleNGramHasher() = default;

    [[nodiscard]] static constexpr uint64_t splitmix64(uint64_t value) noexcept {
        value += kPleSplitMixGamma;
        value = (value ^ (value >> 30U)) * kPleSplitMixM1;
        value = (value ^ (value >> 27U)) * kPleSplitMixM2;
        return value ^ (value >> 31U);
    }

    [[nodiscard]] static warp_status_t compute_tables(const PleConfig& cfg, PleNGramTables& out);

    [[nodiscard]] warp_status_t init(const PleConfig& cfg,
                                     const PleNGramTables* expected_tables = nullptr);

    [[nodiscard]] warp_status_t hash_tokens(const int64_t* tokens, size_t count,
                                            const PleNGramSlotState& state, uint64_t* out_row_ids,
                                            PleNGramSlotState* out_next_state) const noexcept;

    // Non-mutating NT = 1..8 speculative verify hash against committed slot state.
    [[nodiscard]] warp_status_t hash_verify_window(const int64_t* draft_tokens, size_t nt,
                                                   const PleNGramSlotState& committed_state,
                                                   uint64_t* out_row_ids) const noexcept;

    // Advance committed slot state by exactly accepted_count tokens (0 is a no-op).
    [[nodiscard]] warp_status_t commit_tokens(const int64_t* verified_tokens, size_t accepted_count,
                                              PleNGramSlotState& state) const noexcept;

    [[nodiscard]] static constexpr PleNGramSlotState
    snapshot(const PleNGramSlotState& state) noexcept {
        return state;
    }

    static constexpr void restore(PleNGramSlotState& dst, const PleNGramSlotState& snap) noexcept {
        dst = snap;
    }

    [[nodiscard]] bool initialized() const noexcept { return initialized_; }
    [[nodiscard]] const PleConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] const PleNGramTables& tables() const noexcept { return tables_; }
    [[nodiscard]] uint32_t num_heads() const noexcept { return num_heads_; }

  private:
    PleConfig cfg_{};
    PleNGramTables tables_{};
    uint32_t num_heads_ = 0U;
    bool initialized_ = false;
};

// Per-slot transactional tracker pairing committed n-gram history with an uncommitted
// speculative verify window for commit, rollback, and Prefix Cache snapshot/restore.
class PleNGramSlotTracker {
  public:
    explicit PleNGramSlotTracker(int64_t eos_token_id = 0LL) noexcept
        : committed_(PleNGramSlotState::initial(eos_token_id)) {}

    void reset(int64_t eos_token_id) noexcept {
        committed_ = PleNGramSlotState::initial(eos_token_id);
        pending_count_ = 0U;
    }

    [[nodiscard]] warp_status_t hash_verify_window(const PleNGramHasher& hasher,
                                                   std::span<const int64_t> draft_tokens,
                                                   std::span<uint64_t> out_row_ids) noexcept;

    [[nodiscard]] warp_status_t commit_tokens(size_t accepted_count) noexcept;

    void rollback() noexcept { pending_count_ = 0U; }

    [[nodiscard]] PleNGramSlotState snapshot() const noexcept { return committed_; }

    void restore(const PleNGramSlotState& snap) noexcept {
        committed_ = snap;
        pending_count_ = 0U;
    }

    [[nodiscard]] const PleNGramSlotState& state() const noexcept { return committed_; }
    [[nodiscard]] size_t pending_count() const noexcept { return pending_count_; }

  private:
    PleNGramSlotState committed_{};
    std::array<int64_t, kPleMaxSpecWindow> pending_tokens_{};
    size_t pending_count_ = 0U;
};

struct PleRowCacheStats {
    uint64_t hits = 0ULL;
    uint64_t misses = 0ULL;
    uint64_t insertions = 0ULL;
};

// Normal un-mlocked aligned heap 8-way set-associative cache for 72 B IQ4_NL_ROW entries.
// Thread-safe via 64-way striped locking and atomic stats counters.
class PleRowCache {
  public:
    PleRowCache() = default;
    ~PleRowCache() noexcept = default;

    PleRowCache(const PleRowCache&) = delete;
    PleRowCache& operator=(const PleRowCache&) = delete;
    PleRowCache(PleRowCache&&) = delete;
    PleRowCache& operator=(PleRowCache&&) = delete;

    [[nodiscard]] warp_status_t init(uint32_t cache_rows = kPleRowCachePayloadRows);

    void clear() noexcept;

    [[nodiscard]] bool lookup(uint64_t row_id, std::span<uint8_t, kPleRowBytes> out_row) noexcept;

    void insert(uint64_t row_id, std::span<const uint8_t, kPleRowBytes> row) noexcept;

    [[nodiscard]] PleRowCacheStats stats() const noexcept;
    [[nodiscard]] uint64_t total_ram_bytes() const noexcept { return total_ram_bytes_; }
    [[nodiscard]] uint32_t capacity_rows() const noexcept { return capacity_rows_; }
    [[nodiscard]] uint32_t num_sets() const noexcept { return num_sets_; }
    [[nodiscard]] uint32_t set_index_for(uint64_t row_id) const noexcept;

  private:
    static constexpr size_t kStripeCount = 64U;
    static constexpr uint64_t kEmptyTag = ~uint64_t{0ULL};

    struct FreeDeleter {
        void operator()(void* ptr) const noexcept { std::free(ptr); }
    };

    struct alignas(64) StripeLock {
        std::mutex mu;
    };

    std::unique_ptr<uint8_t[], FreeDeleter> payload_;
    std::unique_ptr<uint64_t[], FreeDeleter> tags_;
    std::unique_ptr<uint32_t[], FreeDeleter> lru_order_;
    std::array<StripeLock, kStripeCount> stripes_{};
    uint32_t capacity_rows_ = 0U;
    uint32_t num_sets_ = 0U;
    uint32_t set_mask_ = 0U;
    uint64_t total_ram_bytes_ = 0ULL;
    std::atomic<uint64_t> hits_{0ULL};
    std::atomic<uint64_t> misses_{0ULL};
    std::atomic<uint64_t> insertions_{0ULL};
};

struct PleIoReadOp {
    int fd_index = 0;
    bool fixed_file = true;
    void* buf = nullptr;
    uint32_t nbytes = 0U;
    uint64_t offset = 0ULL;
    uint16_t buf_index = 0U;
    uint64_t user_data = 0ULL;
};

struct PleIoCqe {
    uint64_t user_data = 0ULL;
    int32_t res = 0;
    uint32_t flags = 0U;
};

struct PleIoRingInitParams {
    uint32_t entries = 0U;
};

// Injectable POSIX + liburing operation table (zero <liburing.h> leakage in headers).
struct PleIoUringOps {
    void* ctx = nullptr;

    int (*open_fn)(void* ctx, const char* path, int flags) noexcept = nullptr;
    int (*close_fn)(void* ctx, int fd) noexcept = nullptr;
    ssize_t (*pread_fn)(void* ctx, int fd, void* buf, size_t count,
                        off_t offset) noexcept = nullptr;
    int (*fadvise_fn)(void* ctx, int fd, off_t offset, off_t len, int advice) noexcept = nullptr;

    int (*queue_init_params_fn)(void* ctx, const PleIoRingInitParams& params,
                                void** out_ring) noexcept = nullptr;
    void (*queue_exit_fn)(void* ctx, void* ring) noexcept = nullptr;
    int (*register_files_fn)(void* ctx, void* ring, const int* fds,
                             uint32_t nr_files) noexcept = nullptr;
    int (*register_buffers_fn)(void* ctx, void* ring, void* const* bufs, const size_t* lens,
                               uint32_t nr_bufs) noexcept = nullptr;

    int (*prep_read_fixed_fn)(void* ctx, void* ring, const PleIoReadOp& op) noexcept = nullptr;
    int (*prep_cancel_fn)(void* ctx, void* ring, uint64_t target_user_data,
                          uint64_t cancel_user_data, uint32_t flags) noexcept = nullptr;
    int (*submit_and_wait_fn)(void* ctx, void* ring, uint32_t wait_nr) noexcept = nullptr;
    int (*peek_cqe_fn)(void* ctx, void* ring, PleIoCqe& out_cqe) noexcept = nullptr;
    void (*cqe_seen_fn)(void* ctx, void* ring) noexcept = nullptr;
};

[[nodiscard]] PleIoUringOps default_ple_iouring_ops() noexcept;

struct PleIoUringConfig {
    std::string file_path;
    uint64_t section_file_offset = 0ULL;
    uint64_t row_count = 0ULL;
    uint32_t queue_depth = kPleDefaultQueueDepth;
    uint32_t keepalive_interval_ms =
        kPleDefaultKeepAliveIntervalMs; // 0 disables anti-ASPM keep-alive pulses
};

struct PleIoStats {
    uint64_t batches_submitted = 0ULL;
    uint64_t rows_requested = 0ULL;
    uint64_t cache_hits = 0ULL;
    uint64_t batch_dedup_hits = 0ULL;
    uint64_t disk_reads_issued = 0ULL;
    uint64_t short_read_retries = 0ULL;
    uint64_t direct_fallback_events = 0ULL;
    uint64_t cancelled_reads = 0ULL;
    uint64_t keepalive_pulses = 0ULL;
    uint64_t inflight_sqes = 0ULL;
    uint64_t inflight_cancels = 0ULL;
};

// Single-issuer O_DIRECT liburing engine with registered fixed buffers/file, automatic
// EINVAL fallback to buffered pread + POSIX_FADV_DONTNEED, in-batch deduplication, and
// strict CQE draining on error or cancellation.
class PleIoUringEngine {
  public:
    PleIoUringEngine() = default;
    ~PleIoUringEngine() noexcept;

    PleIoUringEngine(const PleIoUringEngine&) = delete;
    PleIoUringEngine& operator=(const PleIoUringEngine&) = delete;
    PleIoUringEngine(PleIoUringEngine&&) = delete;
    PleIoUringEngine& operator=(PleIoUringEngine&&) = delete;

    [[nodiscard]] warp_status_t open(const PleIoUringConfig& cfg, PleRowCache* row_cache = nullptr,
                                     const PleIoUringOps* ops = nullptr);

    void close() noexcept;

    // Fetch num_rows 72 B rows into dst_rows_72b, publishing sync_seq (or kPleSyncAbortBit |
    // sync_seq on failure/cancel) with memory_order_release when sync_flag != nullptr.
    [[nodiscard]] warp_status_t fetch_rows(const uint64_t* row_ids, size_t num_rows,
                                           uint8_t* dst_rows_72b,
                                           std::atomic<uint32_t>* sync_flag = nullptr,
                                           uint32_t sync_seq = 0U);

    // Issue a lightweight 4 KiB read pulse at section_file_offset to inhibit NVMe ASPM L1.2.
    [[nodiscard]] warp_status_t run_keepalive_pulse() noexcept;

    // Thread-safe signal requesting mid-flight cancellation of any active fetch_rows().
    void request_cancel() noexcept { cancel_requested_.store(true, std::memory_order_release); }
    void clear_cancel() noexcept { cancel_requested_.store(false, std::memory_order_release); }

    // Single-issuer synchronous cancellation and complete CQE drain of all active SQEs.
    void cancel_inflight() noexcept;

    [[nodiscard]] bool is_open() const noexcept { return fd_ >= 0; }
    [[nodiscard]] bool is_direct_io() const noexcept { return direct_io_; }
    [[nodiscard]] bool is_pread_fallback() const noexcept { return use_pread_fallback_; }
    [[nodiscard]] PleIoStats stats() const noexcept;

  private:
    struct FreeDeleter {
        void operator()(void* ptr) const noexcept { std::free(ptr); }
    };

    struct UniqueMiss {
        uint64_t row_id = 0ULL;
        int32_t first_out_idx = -1;
        bool completed = false;
    };

    struct InflightSlot {
        uint32_t miss_idx = 0U;
        PleDiskReadSpan span{};
        uint64_t user_data = 0ULL;
        bool active = false;
    };

    struct DedupEntry {
        uint64_t row_id = 0ULL;
        uint32_t miss_idx = 0U;
        uint32_t gen = 0U;
    };

    static constexpr uint64_t kCancelUserDataBit = 1ULL << 63U;
    static constexpr uint32_t kMaxShortReadRetries = 4U;

    [[nodiscard]] uint64_t alloc_sqe_tag() noexcept;
    [[nodiscard]] warp_status_t open_backing_fd() noexcept;
    [[nodiscard]] warp_status_t init_uring_resources();
    [[nodiscard]] warp_status_t switch_to_buffered_pread() noexcept;
    [[nodiscard]] warp_status_t fetch_misses_via_pread(uint8_t* dst_rows_72b) noexcept;
    [[nodiscard]] warp_status_t fetch_misses_via_uring(uint8_t* dst_rows_72b) noexcept;
    [[nodiscard]] warp_status_t pread_exact_span(const PleDiskReadSpan& span, uint8_t* buf,
                                                 uint32_t& out_bytes_read) noexcept;
    void scatter_completed_miss(uint32_t miss_idx, const uint8_t* row_data,
                                uint8_t* dst_rows_72b) noexcept;
    void teardown_ring() noexcept;
    void record_stats_inflight() noexcept;

    PleIoUringConfig cfg_{};
    PleIoUringOps ops_{};
    PleRowCache* row_cache_ = nullptr;

    int fd_ = -1;
    void* ring_ = nullptr;
    bool direct_io_ = false;
    bool fixed_file_registered_ = false;
    bool use_pread_fallback_ = false;

    std::unique_ptr<uint8_t[], FreeDeleter> bounce_mem_;
    uint32_t queue_depth_ = 0U;
    uint32_t keepalive_buf_index_ = 0U;
    uint64_t next_tag_ = 1ULL;

    std::vector<InflightSlot> slots_;
    uint64_t keepalive_user_data_ = 0ULL;
    bool keepalive_active_ = false;
    uint32_t inflight_reads_ = 0U;
    uint32_t inflight_cancels_ = 0U;

    // Reusable per-batch deduplication buffers (zero steady-state heap allocations).
    std::vector<UniqueMiss> unique_misses_;
    std::vector<int32_t> next_out_idx_;
    std::vector<DedupEntry> dedup_table_;
    uint32_t dedup_gen_ = 0U;

    std::atomic<bool> cancel_requested_{false};
    std::atomic<uint64_t> batches_submitted_{0ULL};
    std::atomic<uint64_t> rows_requested_{0ULL};
    std::atomic<uint64_t> cache_hits_{0ULL};
    std::atomic<uint64_t> batch_dedup_hits_{0ULL};
    std::atomic<uint64_t> disk_reads_issued_{0ULL};
    std::atomic<uint64_t> short_read_retries_{0ULL};
    std::atomic<uint64_t> direct_fallback_events_{0ULL};
    std::atomic<uint64_t> cancelled_reads_{0ULL};
    std::atomic<uint64_t> keepalive_pulses_{0ULL};
    std::atomic<uint64_t> inflight_sqes_stat_{0ULL};
    std::atomic<uint64_t> inflight_cancels_stat_{0ULL};
};

// Dedicated single-issuer std::jthread owning a PleIoUringEngine: satisfies
// IORING_SETUP_SINGLE_ISSUER across asynchronous submissions, periodic anti-ASPM keep-alive
// pulses, and thread-safe cancellation with atomic release/acquire sync publication.
class PleIoWorker {
  public:
    PleIoWorker() = default;
    ~PleIoWorker() noexcept;

    PleIoWorker(const PleIoWorker&) = delete;
    PleIoWorker& operator=(const PleIoWorker&) = delete;
    PleIoWorker(PleIoWorker&&) = delete;
    PleIoWorker& operator=(PleIoWorker&&) = delete;

    [[nodiscard]] warp_status_t open(const PleIoUringConfig& cfg, PleRowCache* row_cache = nullptr,
                                     const PleIoUringOps* ops = nullptr);

    void close() noexcept;

    [[nodiscard]] warp_status_t submit_async(std::span<const uint64_t> row_ids,
                                             uint8_t* dst_rows_72b,
                                             std::atomic<uint32_t>* sync_flag, uint32_t sync_seq,
                                             uint64_t* out_job_id = nullptr);

    [[nodiscard]] warp_status_t wait_job(uint64_t job_id);

    void cancel_all();

    [[nodiscard]] bool is_open() const noexcept;
    [[nodiscard]] PleIoStats stats() const noexcept;

  private:
    struct Job {
        uint64_t id = 0ULL;
        std::vector<uint64_t> row_ids;
        uint8_t* dst_rows_72b = nullptr;
        std::atomic<uint32_t>* sync_flag = nullptr;
        uint32_t sync_seq = 0U;
        bool track_completion = false;
    };

    struct CompletedJob {
        uint64_t id = 0ULL;
        warp_status_t status = WARP_OK;
    };

    void worker_main(const PleIoUringConfig& cfg, PleRowCache* row_cache, const PleIoUringOps* ops);

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    std::deque<Job> queue_;
    std::deque<CompletedJob> completed_;
    uint64_t next_job_id_ = 1ULL;
    uint64_t active_job_id_ = 0ULL;
    bool active_job_tracked_ = false;
    size_t active_waiters_ = 0U;
    bool worker_busy_ = false;
    uint32_t keepalive_interval_ms_ = 0U;
    bool init_done_ = false;
    warp_status_t init_status_ = WARP_ERR_INVALID_HANDLE;
    bool running_ = false;
    bool stop_requested_ = false;
    bool cancelling_ = false;

    PleIoUringEngine engine_;
    std::jthread thread_;
};

// Direct host-RAM PLE table backing mode (>= 60 GiB hosts or explicit HostRam placement).
class PleHostRamTable {
  public:
    PleHostRamTable() = default;
    ~PleHostRamTable() noexcept = default;

    PleHostRamTable(const PleHostRamTable&) = delete;
    PleHostRamTable& operator=(const PleHostRamTable&) = delete;
    PleHostRamTable(PleHostRamTable&&) = delete;
    PleHostRamTable& operator=(PleHostRamTable&&) = delete;

    [[nodiscard]] warp_status_t attach_external(const uint8_t* data, size_t data_bytes,
                                                uint64_t row_count) noexcept;

    [[nodiscard]] warp_status_t load_from_file(const char* path, uint64_t section_file_offset,
                                               uint64_t row_count);

    void reset() noexcept;

    [[nodiscard]] warp_status_t fetch_rows(const uint64_t* row_ids, size_t num_rows,
                                           uint8_t* dst_rows_72b,
                                           std::atomic<uint32_t>* sync_flag = nullptr,
                                           uint32_t sync_seq = 0U) const noexcept;

    [[nodiscard]] bool valid() const noexcept { return base_ != nullptr && row_count_ > 0ULL; }
    [[nodiscard]] uint64_t row_count() const noexcept { return row_count_; }
    [[nodiscard]] size_t data_bytes() const noexcept { return data_bytes_; }

  private:
    struct FreeDeleter {
        void operator()(void* ptr) const noexcept { std::free(ptr); }
    };

    std::unique_ptr<uint8_t[], FreeDeleter> owned_;
    const uint8_t* base_ = nullptr;
    size_t data_bytes_ = 0U;
    uint64_t row_count_ = 0ULL;
};

} // namespace warp::ple
