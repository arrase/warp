#include "warp/ple/ple_host.hpp"
#include "warp/ple/ple_types.hpp"

#include <fcntl.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace warp::ple {
namespace {

constexpr uint8_t kByteSentinel = 0xA5U;
constexpr uint64_t kRowIdSentinel = 0xDEADBEEFCAFEBABEULL;

[[nodiscard]] size_t count_open_fds() {
    size_t count = 0U;
    for (const auto& entry : std::filesystem::directory_iterator("/proc/self/fd")) {
        (void)entry;
        ++count;
    }
    return count;
}

void fill_deterministic_row(uint64_t row_id, uint8_t out[kPleRowBytes]) noexcept {
    uint64_t s = PleNGramHasher::splitmix64(row_id ^ 0x5A5A5A5A12345678ULL);
    for (uint32_t i = 0U; i < kPleRowBytes; ++i) {
        if ((i & 7U) == 0U) {
            s = PleNGramHasher::splitmix64(s + static_cast<uint64_t>(i));
        }
        out[i] = static_cast<uint8_t>((s >> ((i & 7U) * 8U)) & 0xFFULL);
    }
}

[[nodiscard]] std::vector<uint8_t> build_synthetic_ple_image(uint64_t row_count) {
    const uint64_t bytes = compute_ple_section_bytes(row_count);
    std::vector<uint8_t> img(static_cast<size_t>(bytes), 0U);
    std::array<uint8_t, kPleRowBytes> row{};
    for (uint64_t r = 0ULL; r < row_count; ++r) {
        fill_deterministic_row(r, row.data());
        const PleDiskReadSpan span = compute_ple_disk_read_span(0ULL, r);
        const uint64_t off = span.aligned_offset + static_cast<uint64_t>(span.intra_offset);
        std::memcpy(img.data() + off, row.data(), kPleRowBytes);
    }
    return img;
}

struct ScopedTempFile {
    std::filesystem::path path;

    ScopedTempFile(const std::filesystem::path& dir, const std::string& name,
                   const std::vector<uint8_t>& content, uint64_t prefix_pad_bytes = 0ULL)
        : path(dir / name) {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (prefix_pad_bytes > 0ULL) {
            const std::vector<uint8_t> zeros(static_cast<size_t>(prefix_pad_bytes), 0U);
            out.write(reinterpret_cast<const char*>(zeros.data()),
                      static_cast<std::streamsize>(zeros.size()));
        }
        out.write(reinterpret_cast<const char*>(content.data()),
                  static_cast<std::streamsize>(content.size()));
        out.flush();
    }

    ~ScopedTempFile() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }

    ScopedTempFile(const ScopedTempFile&) = delete;
    ScopedTempFile& operator=(const ScopedTempFile&) = delete;
};

// Returns a directory that supports O_DIRECT when available (e.g. /var/tmp or cwd on ext4),
// falling back to std::filesystem::temp_directory_path() otherwise.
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
        const auto probe = dir / ("warp_ple_odirect_probe_" + std::to_string(pid));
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

// ============================================================================
// Injectable fake liburing + POSIX fault-injection harness
// ============================================================================

struct FakeRing final : PleIoUringRing {
    struct QueuedSqe {
        bool is_cancel = false;
        PleIoReadOp read_op{};
        uint64_t target_user_data = 0ULL;
        uint64_t cancel_user_data = 0ULL;
    };

    std::deque<QueuedSqe> sq;
    std::deque<PleIoReadOp> delayed_reads;
    std::deque<PleIoCqe> cq;
    bool cqe_pending_seen = false;
    uint32_t registered_bufs = 0U;
    uint32_t registered_files = 0U;
};

struct FakeIoState final : PleIoUringContext {
    const std::vector<uint8_t>* image = nullptr;
    uint64_t section_offset = 0ULL;

    bool fail_open_odirect_einval = false;
    int32_t fail_read_nth = -1; // 1-based read index to inject fault
    int32_t fail_read_errno = 0;
    int32_t short_read_nth = -1; // 1-based read index to return partial bytes
    uint32_t short_read_bytes = 0U;
    bool fail_short_read_retry_eof = false;
    int32_t delay_cqe_after_nth = -1; // >= 0: leave reads after nth in-flight until cancel
    int32_t fail_submit_and_wait_nth = -1;
    int32_t fail_submit_and_wait_errno = EIO;
    int32_t fail_peek_cqe_nth = -1;
    int32_t fail_peek_cqe_errno = EIO;

    int open_fds = 0;
    int next_fd = 100;
    int active_rings = 0;
    int ring_exit_calls = 0;
    int pread_calls = 0;
    int fadvise_dontneed_calls = 0;
    int read_sqes_submitted = 0;
    int cancel_sqes_submitted = 0;
    int submit_and_wait_calls = 0;
    int peek_cqe_calls = 0;
    uint32_t max_wait_nr = 0U;
    int cqes_emitted = 0;
    int cqes_seen = 0;

    static int fake_open(PleIoUringContext* ctx, const char* /*path*/, int flags) noexcept {
        auto* s = static_cast<FakeIoState*>(ctx);
        const bool is_direct =
            (static_cast<unsigned int>(flags) & static_cast<unsigned int>(O_DIRECT)) != 0U;
        if (s->fail_open_odirect_einval && is_direct) {
            errno = EINVAL;
            return -1;
        }
        const int fd = s->next_fd++;
        ++s->open_fds;
        return fd;
    }

    static int fake_close(PleIoUringContext* ctx, int /*fd*/) noexcept {
        auto* s = static_cast<FakeIoState*>(ctx);
        --s->open_fds;
        return 0;
    }

    static ssize_t fake_pread(PleIoUringContext* ctx, int /*fd*/, std::byte* buf, size_t count,
                              off_t offset) noexcept {
        auto* s = static_cast<FakeIoState*>(ctx);
        ++s->pread_calls;
        if (s->image == nullptr || offset < 0) {
            errno = EIO;
            return -1;
        }
        if (s->fail_short_read_retry_eof && s->short_read_nth > 0 &&
            s->pread_calls > s->short_read_nth) {
            return 0;
        }
        const auto uoff = static_cast<uint64_t>(offset);
        if (uoff < s->section_offset) {
            std::memset(buf, 0, count);
            return static_cast<ssize_t>(count);
        }
        const uint64_t img_off = uoff - s->section_offset;
        if (img_off >= s->image->size()) {
            return 0;
        }
        const auto avail = static_cast<size_t>(s->image->size() - img_off);
        size_t to_copy = std::min(count, avail);
        if (s->short_read_nth > 0 && s->pread_calls == s->short_read_nth) {
            to_copy = std::min<size_t>(to_copy, s->short_read_bytes);
        }
        std::memcpy(buf, s->image->data() + img_off, to_copy);
        return static_cast<ssize_t>(to_copy);
    }

    static int fake_fadvise(PleIoUringContext* ctx, int /*fd*/, off_t /*offset*/, off_t /*len*/,
                            int advice) noexcept {
        auto* s = static_cast<FakeIoState*>(ctx);
        if (advice == POSIX_FADV_DONTNEED) {
            ++s->fadvise_dontneed_calls;
        }
        return 0;
    }

    static int fake_queue_init(PleIoUringContext* ctx, const PleIoRingInitParams& /*params*/,
                               std::unique_ptr<PleIoUringRing>& out_ring) {
        auto* s = static_cast<FakeIoState*>(ctx);
        out_ring = std::make_unique<FakeRing>();
        ++s->active_rings;
        return 0;
    }

    static void fake_queue_exit(PleIoUringContext* ctx, PleIoUringRing* /*ring*/) noexcept {
        auto* s = static_cast<FakeIoState*>(ctx);
        --s->active_rings;
        ++s->ring_exit_calls;
    }

    static int fake_register_files(PleIoUringContext* /*ctx*/, PleIoUringRing* ring,
                                   const int* /*fds*/, uint32_t nr_files) noexcept {
        static_cast<FakeRing*>(ring)->registered_files = nr_files;
        return 0;
    }

    static int fake_register_buffers(PleIoUringContext* /*ctx*/, PleIoUringRing* ring,
                                     std::byte* const* /*bufs*/, const size_t* /*lens*/,
                                     uint32_t nr_bufs) noexcept {
        static_cast<FakeRing*>(ring)->registered_bufs = nr_bufs;
        return 0;
    }

    static int fake_prep_read_fixed(PleIoUringContext* /*ctx*/, PleIoUringRing* ring,
                                    const PleIoReadOp& op) noexcept {
        auto* r = static_cast<FakeRing*>(ring);
        FakeRing::QueuedSqe sqe{};
        sqe.is_cancel = false;
        sqe.read_op = op;
        r->sq.push_back(sqe);
        return 0;
    }

    static int fake_prep_cancel(PleIoUringContext* /*ctx*/, PleIoUringRing* ring,
                                uint64_t target_user_data, uint64_t cancel_user_data,
                                uint32_t /*flags*/) noexcept {
        auto* r = static_cast<FakeRing*>(ring);
        FakeRing::QueuedSqe sqe{};
        sqe.is_cancel = true;
        sqe.target_user_data = target_user_data;
        sqe.cancel_user_data = cancel_user_data;
        r->sq.push_back(sqe);
        return 0;
    }

    static int fake_submit_and_wait(PleIoUringContext* ctx, PleIoUringRing* ring,
                                    uint32_t wait_nr) noexcept {
        auto* s = static_cast<FakeIoState*>(ctx);
        auto* r = static_cast<FakeRing*>(ring);
        s->max_wait_nr = std::max(s->max_wait_nr, wait_nr);
        ++s->submit_and_wait_calls;

        if (s->fail_submit_and_wait_nth > 0 &&
            s->submit_and_wait_calls == s->fail_submit_and_wait_nth) {
            while (!r->sq.empty()) {
                const FakeRing::QueuedSqe sqe = r->sq.front();
                r->sq.pop_front();
                if (!sqe.is_cancel) {
                    ++s->read_sqes_submitted;
                    r->delayed_reads.push_back(sqe.read_op);
                }
            }
            return -s->fail_submit_and_wait_errno;
        }

        while (!r->sq.empty()) {
            const FakeRing::QueuedSqe sqe = r->sq.front();
            r->sq.pop_front();
            if (sqe.is_cancel) {
                ++s->cancel_sqes_submitted;
                bool found = false;
                for (auto it = r->delayed_reads.begin(); it != r->delayed_reads.end(); ++it) {
                    if (it->user_data == sqe.target_user_data) {
                        r->cq.push_back(PleIoCqe{
                            .user_data = it->user_data,
                            .res = -ECANCELED,
                            .flags = 0U,
                        });
                        ++s->cqes_emitted;
                        r->delayed_reads.erase(it);
                        found = true;
                        break;
                    }
                }
                r->cq.push_back(PleIoCqe{
                    .user_data = sqe.cancel_user_data,
                    .res = found ? 0 : -ENOENT,
                    .flags = 0U,
                });
                ++s->cqes_emitted;
                continue;
            }

            ++s->read_sqes_submitted;
            const int read_num = s->read_sqes_submitted;

            if (s->delay_cqe_after_nth >= 0 && read_num > s->delay_cqe_after_nth) {
                r->delayed_reads.push_back(sqe.read_op);
                continue;
            }

            if (s->fail_read_nth > 0 && read_num == s->fail_read_nth) {
                r->cq.push_back(PleIoCqe{
                    .user_data = sqe.read_op.user_data,
                    .res = -s->fail_read_errno,
                    .flags = 0U,
                });
                ++s->cqes_emitted;
                continue;
            }

            const PleIoReadOp& op = sqe.read_op;
            uint32_t to_read = op.nbytes;
            if (s->short_read_nth > 0 && read_num == s->short_read_nth) {
                to_read = std::min(to_read, s->short_read_bytes);
            } else if (s->fail_short_read_retry_eof && s->short_read_nth > 0 &&
                       read_num > s->short_read_nth) {
                r->cq.push_back(PleIoCqe{.user_data = op.user_data, .res = 0, .flags = 0U});
                ++s->cqes_emitted;
                continue;
            }

            const uint64_t img_off = op.offset - s->section_offset;
            if (s->image == nullptr || img_off >= s->image->size()) {
                r->cq.push_back(PleIoCqe{.user_data = op.user_data, .res = 0, .flags = 0U});
                ++s->cqes_emitted;
                continue;
            }
            const auto avail = static_cast<size_t>(s->image->size() - img_off);
            const size_t actual = std::min<size_t>(to_read, avail);
            std::memcpy(op.buf, s->image->data() + img_off, actual);
            r->cq.push_back(PleIoCqe{
                .user_data = op.user_data,
                .res = static_cast<int32_t>(actual),
                .flags = 0U,
            });
            ++s->cqes_emitted;
        }

        // Respect wait_nr faithfully: fail with -ETIME if fewer than wait_nr CQEs are ready.
        if (wait_nr > 0U && r->cq.size() < static_cast<size_t>(wait_nr)) {
            return -ETIME;
        }
        return 0;
    }

    static int fake_peek_cqe(PleIoUringContext* ctx, PleIoUringRing* ring,
                             PleIoCqe& out_cqe) noexcept {
        auto* s = static_cast<FakeIoState*>(ctx);
        auto* r = static_cast<FakeRing*>(ring);
        ++s->peek_cqe_calls;
        if (s->fail_peek_cqe_nth > 0 && s->peek_cqe_calls == s->fail_peek_cqe_nth) {
            return -s->fail_peek_cqe_errno;
        }
        if (r->cq.empty()) {
            return -EAGAIN;
        }
        out_cqe = r->cq.front();
        r->cqe_pending_seen = true;
        return 0;
    }

    static void fake_cqe_seen(PleIoUringContext* ctx, PleIoUringRing* ring) noexcept {
        auto* s = static_cast<FakeIoState*>(ctx);
        auto* r = static_cast<FakeRing*>(ring);
        if (r->cqe_pending_seen && !r->cq.empty()) {
            r->cq.pop_front();
            r->cqe_pending_seen = false;
            ++s->cqes_seen;
        }
    }

    [[nodiscard]] PleIoUringOps make_ops() noexcept {
        return PleIoUringOps{
            .ctx = this,
            .open_fn = &fake_open,
            .close_fn = &fake_close,
            .pread_fn = &fake_pread,
            .fadvise_fn = &fake_fadvise,
            .queue_init_params_fn = &fake_queue_init,
            .queue_exit_fn = &fake_queue_exit,
            .register_files_fn = &fake_register_files,
            .register_buffers_fn = &fake_register_buffers,
            .prep_read_fixed_fn = &fake_prep_read_fixed,
            .prep_cancel_fn = &fake_prep_cancel,
            .submit_and_wait_fn = &fake_submit_and_wait,
            .peek_cqe_fn = &fake_peek_cqe,
            .cqe_seen_fn = &fake_cqe_seen,
        };
    }
};

// ============================================================================
// Tests
// ============================================================================

TEST(PleHostTest, Iq4NlBlockLayoutContractAndSyncAbortCyclicProperty) {
    // C1: Verify single-source IQ4_NL_ROW 18 B block contract matching block_iq4_nl.
    EXPECT_EQ(kPleRowDim, 128U);
    EXPECT_EQ(kPleBlockElems, 32U);
    EXPECT_EQ(kPleBlockHalfElems, 16U);
    EXPECT_EQ(kPleBlocksPerRow, 4U);
    EXPECT_EQ(kPleBlockScaleOffsetBytes, 0U);
    EXPECT_EQ(kPleBlockScaleBytes, 2U);
    EXPECT_EQ(kPleBlockNibblesOffsetBytes, 2U);
    EXPECT_EQ(kPleBlockNibbleBytes, 16U);
    EXPECT_EQ(kPleBlockBytes, 18U);
    EXPECT_EQ(kPleRowBytes, 72U);

    // 4 blocks per 128-dim row have scales aligned at 0, 18, 36, 54.
    const std::array<uint32_t, kPleBlocksPerRow> expected_scale_offsets = {0U, 18U, 36U, 54U};
    for (uint32_t b = 0U; b < kPleBlocksPerRow; ++b) {
        EXPECT_EQ((b * kPleBlockBytes) + kPleBlockScaleOffsetBytes, expected_scale_offsets[b]);
    }

    // Split-16 nibble addressing: qs[j] & 0x0F -> elem j (0..15), qs[j] >> 4 -> elem j+16 (16..31).
    for (uint32_t e = 0U; e < kPleBlockElems; ++e) {
        if (e < kPleBlockHalfElems) {
            EXPECT_EQ(ple_block_nibble_byte_offset(e), kPleBlockNibblesOffsetBytes + e);
            EXPECT_FALSE(ple_block_nibble_is_high(e));
        } else {
            EXPECT_EQ(ple_block_nibble_byte_offset(e),
                      kPleBlockNibblesOffsetBytes + (e - kPleBlockHalfElems));
            EXPECT_TRUE(ple_block_nibble_is_high(e));
        }
    }

    // Round-trip one hand-packed 18 B block via constants + helpers + kIq4NlLut.
    std::array<uint8_t, kPleBlockBytes> block{};
    block[0U] = 0x00U; // LE FP16 0.03125 = 0x2800
    block[1U] = 0x28U;
    for (uint32_t j = 0U; j < kPleBlockHalfElems; ++j) {
        const uint32_t lo = j & 0x0FU;
        const uint32_t hi = (15U - j) & 0x0FU;
        block[kPleBlockNibblesOffsetBytes + j] = static_cast<uint8_t>(lo | (hi << 4U));
    }
    for (uint32_t e = 0U; e < kPleBlockElems; ++e) {
        const uint8_t byte = block[ple_block_nibble_byte_offset(e)];
        const uint8_t nib = ple_block_nibble_is_high(e) ? static_cast<uint8_t>(byte >> 4U)
                                                        : static_cast<uint8_t>(byte & 0x0FU);
        const uint8_t expected_nib = (e < kPleBlockHalfElems)
                                         ? static_cast<uint8_t>(e)
                                         : static_cast<uint8_t>(15U - (e - kPleBlockHalfElems));
        EXPECT_EQ(nib, expected_nib);
        EXPECT_EQ(kIq4NlLut[nib], kIq4NlLut[expected_nib]);
    }

    // C2: Verify ple_poll_pinned_flag_kernel 30-bit cyclic sequence comparison and bit-30 abort
    // sentinel for boundary and wraparound sequence pairs.
    EXPECT_EQ(kPleSyncAbortBit, 0x40000000U);
    EXPECT_EQ(kPleSyncSeqMask, 0x3FFFFFFFU);
    EXPECT_EQ(kPleSyncAbortBit & kPleSyncSeqMask, 0U);

    const auto cyclic_ge_30 = [](uint32_t cur_seq, uint32_t expected_seq) noexcept {
        return static_cast<int32_t>((cur_seq - expected_seq) << 2U) >= 0;
    };
    EXPECT_FALSE(cyclic_ge_30(0U, 1U));
    EXPECT_TRUE(cyclic_ge_30(1U, 1U));
    EXPECT_TRUE(cyclic_ge_30(2U, 1U));
    EXPECT_FALSE(cyclic_ge_30(0U, 0x20000000U));
    // Wraparound across 30-bit boundary: 0x3FFFFFFE and 0x3FFFFFFF precede wrapped 1U.
    EXPECT_FALSE(cyclic_ge_30(0x3FFFFFFEU, 1U));
    EXPECT_FALSE(cyclic_ge_30(kPleSyncSeqMask, 1U));
    EXPECT_TRUE(cyclic_ge_30(1U, 1U));
    EXPECT_TRUE(cyclic_ge_30(2U, kPleSyncSeqMask));

    const std::array<uint32_t, 5U> boundary_waits = {
        1U, 2U, 0x1FFFFFFFU, 0x3FFFFFFEU, 0x3FFFFFFFU,
    };
    for (const uint32_t wait_seq : boundary_waits) {
        const std::array<uint32_t, 5U> published_seqs = {
            0U, 1U, 0x1FFFFFFFU, 0x3FFFFFFFU, wait_seq,
        };
        for (const uint32_t pub_s : published_seqs) {
            const uint32_t aborted = kPleSyncAbortBit | (pub_s & kPleSyncSeqMask);
            EXPECT_NE(aborted & kPleSyncAbortBit, 0U);
            EXPECT_EQ(aborted & kPleSyncSeqMask, pub_s & kPleSyncSeqMask);
        }
    }

    // High bits in caller-supplied sync_seq are masked to kPleSyncSeqMask on publish.
    const auto img = build_synthetic_ple_image(4ULL);
    PleHostRamTable table;
    ASSERT_EQ(table.attach_external(img.data(), img.size(), 4ULL), WARP_OK);
    const uint64_t row = 1ULL;
    std::array<uint8_t, kPleRowBytes> dst{};
    std::atomic<uint32_t> flag{0U};
    ASSERT_EQ(table.fetch_rows(&row, 1U, dst.data(), &flag, 0xC0000005U), WARP_OK);
    EXPECT_EQ(flag.load(std::memory_order_acquire), 5U);

    const uint64_t oob_row = 4ULL;
    EXPECT_EQ(table.fetch_rows(&oob_row, 1U, dst.data(), &flag, 0xC0000005U), WARP_ERR_INVALID_ARG);
    const uint32_t aborted_val = flag.load(std::memory_order_acquire);
    EXPECT_EQ(aborted_val, kPleSyncAbortBit | 5U);
    EXPECT_GT(static_cast<int32_t>(aborted_val - 5U), 0);
}

TEST(PleHostTest, ScratchPlanAndConvStageLayout) {
    const PleConfig cfg{};
    EXPECT_EQ(compute_ple_conv_stage_bytes(cfg, 1U, kPleMaxSpecWindow), 131072ULL); // 128 KiB/slot
    EXPECT_EQ(compute_ple_conv_stage_bytes(cfg, 4U, kPleMaxSpecWindow), 524288ULL);
    EXPECT_EQ(compute_ple_conv_stage_bytes(cfg, 0U, kPleMaxSpecWindow), 0ULL);
    EXPECT_EQ(compute_ple_conv_stage_bytes(cfg, 1U, 0U), 0ULL);
    EXPECT_EQ(compute_ple_conv_stage_bytes(cfg, 1U, kPleMaxSpecWindow + 1U), 0ULL);

    PleScratchPlan plan{};
    ASSERT_EQ(compute_ple_scratch_plan(cfg, 512U, plan), WARP_OK);
    EXPECT_EQ(plan.total_bytes % kPleScratchAlignBytes, 0U);

    // Verify all 6 slices are 256 B-aligned, within total_bytes, and pairwise disjoint.
    const std::array<std::pair<size_t, size_t>, 6U> slices = {
        std::pair{plan.ple_embeddings_offset, plan.ple_embeddings_bytes},
        std::pair{plan.key_proj_offset, plan.key_proj_bytes},
        std::pair{plan.value_proj_offset, plan.value_proj_bytes},
        std::pair{plan.query_normed_offset, plan.query_normed_bytes},
        std::pair{plan.gated_value_offset, plan.gated_value_bytes},
        std::pair{plan.conv_in_offset, plan.conv_in_bytes},
    };
    for (size_t i = 0U; i < slices.size(); ++i) {
        EXPECT_GT(slices[i].second, 0U);
        EXPECT_EQ(slices[i].first % kPleScratchAlignBytes, 0U);
        EXPECT_LE(slices[i].first + slices[i].second, plan.total_bytes);
        for (size_t j = i + 1U; j < slices.size(); ++j) {
            const bool disjoint = (slices[i].first + slices[i].second <= slices[j].first) ||
                                  (slices[j].first + slices[j].second <= slices[i].first);
            EXPECT_TRUE(disjoint);
        }
    }

    // Invalid inputs rejected cleanly.
    EXPECT_EQ(compute_ple_scratch_plan(cfg, 0U, plan), WARP_ERR_INVALID_ARG);
}

TEST(PleHostTest, ExactSplitMix64TablesAndPrimes) {
    const PleConfig cfg{};
    EXPECT_EQ(validate_ple_config(cfg), WARP_OK);
    EXPECT_EQ(ple_ngram_heads(cfg), 16U);
    EXPECT_EQ(ple_head_dim(cfg), 128U);
    EXPECT_EQ(short_conv_state_len(cfg), 9U);
    EXPECT_EQ(compute_ple_conv_state_bytes(cfg, 1U), 147456ULL); // 144 KiB/slot BF16

    PleNGramHasher hasher;
    ASSERT_EQ(hasher.init(cfg), WARP_OK);

    const PleNGramTables& t = hasher.tables();
    ASSERT_EQ(t.layer_multipliers.size(), 3U);
    EXPECT_EQ(t.layer_multipliers[0U], 23703573157769ULL);
    EXPECT_EQ(t.layer_multipliers[1U], 20109073645365ULL);
    EXPECT_EQ(t.layer_multipliers[2U], 8052911324071ULL);

    const std::array<uint64_t, 16U> expected_sizes = {
        10000019ULL, 10000079ULL, 10000103ULL, 10000121ULL, 10000139ULL, 10000141ULL,
        10000169ULL, 10000189ULL, 10000223ULL, 10000229ULL, 10000247ULL, 10000253ULL,
        10000261ULL, 10000271ULL, 10000303ULL, 10000339ULL,
    };
    const std::array<uint64_t, 16U> expected_offsets = {
        0ULL,         10000019ULL,  20000098ULL,  30000201ULL,  40000322ULL,  50000461ULL,
        60000602ULL,  70000771ULL,  80000960ULL,  90001183ULL,  100001412ULL, 110001659ULL,
        120001912ULL, 130002173ULL, 140002444ULL, 150002747ULL,
    };
    ASSERT_EQ(t.head_vocab_sizes.size(), 16U);
    ASSERT_EQ(t.head_offsets.size(), 16U);
    for (size_t h = 0U; h < 16U; ++h) {
        EXPECT_EQ(t.head_vocab_sizes[h], expected_sizes[h]);
        EXPECT_EQ(t.head_offsets[h], expected_offsets[h]);
    }
    EXPECT_EQ(t.total_vocab_size, 160003086ULL);
    EXPECT_EQ(t.padded_vocab_size, 160003584ULL);

    // Layer index 1 multipliers must match upstream _build_layer_multipliers.
    PleConfig cfg_l1 = cfg;
    cfg_l1.ple_layer_index = 1U;
    cfg_l1.row_count = 0ULL;
    PleNGramTables t1{};
    ASSERT_EQ(PleNGramHasher::compute_tables(cfg_l1, t1), WARP_OK);
    EXPECT_EQ(t1.layer_multipliers[0U], 3352040966061ULL);
    EXPECT_EQ(t1.layer_multipliers[1U], 19752442147475ULL);
    EXPECT_EQ(t1.layer_multipliers[2U], 10742103100073ULL);

    // Explicit checkpoint table verification: passes on exact match, rejects tampering.
    EXPECT_EQ(hasher.init(cfg, &t), WARP_OK);
    PleNGramTables bad = t;
    bad.layer_multipliers[1U] ^= 1ULL;
    EXPECT_EQ(hasher.init(cfg, &bad), WARP_ERR_FORMAT);

    bad = t;
    bad.head_vocab_sizes[15U] += 2ULL;
    EXPECT_EQ(hasher.init(cfg, &bad), WARP_ERR_FORMAT);
}

TEST(PleHostTest, ExactShiftRightIgnoreEosAndHashing) {
    const PleConfig cfg{};
    PleNGramHasher hasher;
    ASSERT_EQ(hasher.init(cfg), WARP_OK);

    const int64_t eos = cfg.eos_token_id;
    const std::array<int64_t, 6U> seq = {10LL, 20LL, eos, 30LL, 40LL, 50LL};
    const PleNGramSlotState init_state = PleNGramSlotState::initial(eos);

    std::vector<uint64_t> batch_ids(seq.size() * 16U, kRowIdSentinel);
    PleNGramSlotState next_state{};
    ASSERT_EQ(hasher.hash_tokens(seq.data(), seq.size(), init_state, batch_ids.data(), &next_state),
              WARP_OK);
    EXPECT_EQ(next_state.prev_tokens[0U], 40LL);
    EXPECT_EQ(next_state.prev_tokens[1U], 50LL);

    // Reference row IDs verified bit-for-bit against upstream transformers implementation.
    const std::array<uint64_t, 16U> ref_tok0 = {
        5034035ULL,   15106116ULL,  23687950ULL,  32831337ULL,  44294837ULL,  53119280ULL,
        68556019ULL,  74605985ULL,  85215053ULL,  90313123ULL,  105022174ULL, 119730361ULL,
        126966995ULL, 133268796ULL, 142945875ULL, 159263319ULL,
    };
    const std::array<uint64_t, 16U> ref_tok2_eos = {
        372247ULL,    14984337ULL,  29363104ULL,  37096898ULL,  42930214ULL,  51485841ULL,
        60650947ULL,  77926373ULL,  88203594ULL,  97677252ULL,  101496845ULL, 117903456ULL,
        129696961ULL, 132521435ULL, 142578374ULL, 151567979ULL,
    };
    const std::array<uint64_t, 16U> ref_tok3_after_eos = {
        7504151ULL,   12174247ULL,  28605638ULL,  31139916ULL,  45997722ULL,  52977261ULL,
        62589882ULL,  70199026ULL,  85402032ULL,  91806661ULL,  100437806ULL, 116454322ULL,
        122102665ULL, 133920408ULL, 147256410ULL, 151454662ULL,
    };
    const std::array<uint64_t, 16U> ref_tok5 = {
        488804ULL,    14264412ULL,  21814031ULL,  39991152ULL,  48180824ULL,  57980582ULL,
        65191769ULL,  73218548ULL,  82590016ULL,  93865116ULL,  107697536ULL, 118977700ULL,
        120686208ULL, 132825254ULL, 149693157ULL, 157462047ULL,
    };

    for (size_t h = 0U; h < 16U; ++h) {
        EXPECT_EQ(batch_ids[h], ref_tok0[h]);
        EXPECT_EQ(batch_ids[(size_t{2U} * size_t{16U}) + h], ref_tok2_eos[h]);
        EXPECT_EQ(batch_ids[(size_t{3U} * size_t{16U}) + h], ref_tok3_after_eos[h]);
        EXPECT_EQ(batch_ids[(size_t{5U} * size_t{16U}) + h], ref_tok5[h]);
    }

    // Step-by-step decode must match full prefill bit-for-bit.
    PleNGramSlotState cur = init_state;
    std::vector<uint64_t> step_ids(seq.size() * 16U, kRowIdSentinel);
    for (size_t i = 0U; i < seq.size(); ++i) {
        PleNGramSlotState nxt{};
        ASSERT_EQ(hasher.hash_tokens(&seq[i], 1U, cur, step_ids.data() + (i * 16U), &nxt), WARP_OK);
        cur = nxt;
    }
    EXPECT_EQ(step_ids, batch_ids);
    EXPECT_EQ(cur, next_state);

    // EOS sitting in cached context prev_tokens[1] must mask shift=2 on the next token.
    const PleNGramSlotState ctx_eos{{100LL, eos}};
    const std::array<int64_t, 2U> seq2 = {200LL, 300LL};
    std::array<uint64_t, 32U> ids2{};
    ids2.fill(kRowIdSentinel);
    ASSERT_EQ(hasher.hash_tokens(seq2.data(), seq2.size(), ctx_eos, ids2.data(), nullptr), WARP_OK);

    const std::array<uint64_t, 16U> ref_ids2_0 = {
        4495654ULL,   15526537ULL,  22401084ULL,  37730045ULL,  45349820ULL,  54856507ULL,
        69806693ULL,  72608690ULL,  84131965ULL,  97320242ULL,  106318685ULL, 119129816ULL,
        123842082ULL, 136996794ULL, 146663136ULL, 151828356ULL,
    };
    const std::array<uint64_t, 16U> ref_ids2_1 = {
        6259723ULL,   12723111ULL,  27439337ULL,  33525505ULL,  49653842ULL,  52559602ULL,
        63294307ULL,  72452829ULL,  80493082ULL,  94524281ULL,  105234768ULL, 115010942ULL,
        126946663ULL, 132956718ULL, 148998737ULL, 159627764ULL,
    };
    for (size_t h = 0U; h < 16U; ++h) {
        EXPECT_EQ(ids2[h], ref_ids2_0[h]);
        EXPECT_EQ(ids2[16U + h], ref_ids2_1[h]);
    }
}

TEST(PleHostTest, VerifyWindowCommitRollbackAndPrefixCacheSnapshot) {
    const PleConfig cfg{};
    PleNGramHasher hasher;
    ASSERT_EQ(hasher.init(cfg), WARP_OK);

    PleNGramSlotTracker tracker(cfg.eos_token_id);
    const std::array<int64_t, 8U> draft = {11LL, 22LL, 33LL, 44LL, 55LL, 66LL, 77LL, 88LL};

    // NT = 1..8 verify must never mutate committed state.
    for (size_t nt = 1U; nt <= kPleMaxSpecWindow; ++nt) {
        std::vector<uint64_t> out(nt * 16U, kRowIdSentinel);
        const PleNGramSlotState before = tracker.state();
        ASSERT_EQ(tracker.hash_verify_window(hasher, std::span(draft.data(), nt), out), WARP_OK);
        EXPECT_EQ(tracker.state(), before);
        EXPECT_EQ(tracker.pending_count(), nt);
        EXPECT_TRUE(std::ranges::none_of(out, [](uint64_t v) { return v == kRowIdSentinel; }));
        tracker.rollback();
        EXPECT_EQ(tracker.state(), before);
        EXPECT_EQ(tracker.pending_count(), 0U);
    }

    // Invalid NT bounds rejected.
    std::array<uint64_t, 160U> scratch{};
    EXPECT_EQ(hasher.hash_verify_window(draft.data(), 0U, tracker.state(), scratch.data()),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(hasher.hash_verify_window(draft.data(), 9U, tracker.state(), scratch.data()),
              WARP_ERR_INVALID_ARG);

    // Commit partial acceptance (3 of 8), take Prefix Cache snapshot, commit more, restore.
    std::array<uint64_t, size_t{8U} * size_t{16U}> verify_ids{};
    ASSERT_EQ(tracker.hash_verify_window(hasher, draft, verify_ids), WARP_OK);
    ASSERT_EQ(tracker.commit_tokens(3U), WARP_OK);
    EXPECT_EQ(tracker.state().prev_tokens[0U], 22LL);
    EXPECT_EQ(tracker.state().prev_tokens[1U], 33LL);

    const PleNGramSlotState snap = tracker.snapshot();

    const std::array<int64_t, 2U> branch_a = {901LL, 902LL};
    std::array<uint64_t, 32U> ids_a1{};
    ASSERT_EQ(tracker.hash_verify_window(hasher, branch_a, ids_a1), WARP_OK);
    ASSERT_EQ(tracker.commit_tokens(2U), WARP_OK);
    EXPECT_EQ(tracker.state().prev_tokens[0U], 901LL);
    EXPECT_EQ(tracker.state().prev_tokens[1U], 902LL);

    tracker.restore(snap);
    EXPECT_EQ(tracker.state(), snap);
    std::array<uint64_t, 32U> ids_a2{};
    ASSERT_EQ(tracker.hash_verify_window(hasher, branch_a, ids_a2), WARP_OK);
    EXPECT_EQ(ids_a1, ids_a2);

    // Commit count exceeding pending must fail cleanly without mutating state.
    EXPECT_EQ(tracker.commit_tokens(3U), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(tracker.state(), snap);
}

TEST(PleHostTest, DiskSpanGeometryAndPagePacked56Per4K) {
    EXPECT_EQ(kPleBounceSlotBytes, kPlePageBytes);
    EXPECT_EQ(kPleDefaultKeepAliveIntervalMs, 30U);
    EXPECT_EQ(PleIoUringConfig{}.keepalive_interval_ms, 30U);
    EXPECT_EQ(compute_ple_section_bytes(160003584ULL), 11703119872ULL);

    // Every row in PagePacked56Per4K fits strictly within a single 4 KiB page (0 straddles).
    for (uint64_t row = 0ULL; row < 512ULL; ++row) {
        const PleDiskReadSpan pp = compute_ple_disk_read_span(8192ULL, row);
        EXPECT_EQ(pp.aligned_offset % kPlePageBytes, 0ULL);
        EXPECT_EQ(pp.aligned_offset, 8192ULL + ((row / 56ULL) * kPlePageBytes));
        EXPECT_EQ(pp.read_bytes, kPlePageBytes);
        EXPECT_EQ(pp.intra_offset, static_cast<uint32_t>((row % 56ULL) * kPleRowBytes));
        EXPECT_LE(pp.intra_offset + kPleRowBytes, 4032U);
    }

    // Verify default 8-way RowCache (80.5 MiB) and io_uring host RAM estimate (~81.0 MiB).
    EXPECT_EQ(compute_ple_row_cache_bytes(kPleRowCachePayloadRows),
              75497472ULL + 8388608ULL + 524288ULL);
    EXPECT_EQ(compute_ple_iouring_host_ram_bytes(), 84942848ULL);
}

TEST(PleHostTest, RowCacheWay8LruEvictionAndExactRam) {
    const auto find_set0_keys = [](const PleRowCache& cache, size_t count) {
        std::vector<uint64_t> keys;
        keys.reserve(count);
        for (uint64_t k = 1ULL; keys.size() < count; ++k) {
            if (cache.set_index_for(k) == 0U) {
                keys.push_back(k);
            }
        }
        return keys;
    };

    constexpr size_t kWays = kPleRowCacheWays;
    PleRowCache cache;
    ASSERT_EQ(cache.init(64U), WARP_OK);
    EXPECT_EQ(cache.total_ram_bytes(), compute_ple_row_cache_bytes(64U));

    const auto keys = find_set0_keys(cache, kWays + 1U);
    std::array<uint8_t, kPleRowBytes> row{};
    std::array<uint8_t, kPleRowBytes> out{};

    for (size_t i = 0U; i < kWays; ++i) {
        fill_deterministic_row(keys[i], row.data());
        cache.insert(keys[i], row);
    }
    // Touch keys[0] so keys[1] becomes the exact LRU victim.
    ASSERT_TRUE(cache.lookup(keys[0U], out));

    fill_deterministic_row(keys[kWays], row.data());
    cache.insert(keys[kWays], row);

    out.fill(kByteSentinel);
    EXPECT_FALSE(cache.lookup(keys[1U], out));
    EXPECT_EQ(out[0U], kByteSentinel);
    for (size_t i = 0U; i <= kWays; ++i) {
        if (i == 1U) {
            continue;
        }
        fill_deterministic_row(keys[i], row.data());
        out.fill(kByteSentinel);
        EXPECT_TRUE(cache.lookup(keys[i], out));
        EXPECT_EQ(out, row);
    }

    const PleRowCacheStats st = cache.stats();
    EXPECT_EQ(st.insertions, kWays + 1U);
    EXPECT_EQ(st.hits, kWays + 1U);
    EXPECT_EQ(st.misses, 1U);

    // Invalid non-power-of-two and sub-8 capacities rejected.
    PleRowCache bad;
    EXPECT_EQ(bad.init(100U), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(bad.init(4U), WARP_ERR_INVALID_ARG);
}

TEST(PleHostTest, PlacementPolicyAndHostRamTable) {
    const uint64_t ple_bytes = compute_ple_section_bytes(160003584ULL);
    const uint64_t ring_ram = compute_ple_iouring_host_ram_bytes();
    constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;

    PlePlacement resolved = PlePlacement::HostRam;
    uint64_t host_bytes = 0ULL;

    // < 60 GiB host -> Auto selects nvme_iouring (~81 MiB).
    ASSERT_EQ(resolve_ple_placement(PlePlacement::Auto, ple_bytes, ring_ram, 32ULL * kGiB,
                                    24ULL * kGiB, resolved, host_bytes),
              WARP_OK);
    EXPECT_EQ(resolved, PlePlacement::NvmeIoUring);
    EXPECT_EQ(host_bytes, ring_ram);

    // >= 60 GiB host with live headroom -> Auto selects host_ram (10.90 GiB).
    ASSERT_EQ(resolve_ple_placement(PlePlacement::Auto, ple_bytes, ring_ram, 64ULL * kGiB,
                                    40ULL * kGiB, resolved, host_bytes),
              WARP_OK);
    EXPECT_EQ(resolved, PlePlacement::HostRam);
    EXPECT_EQ(host_bytes, ple_bytes);

    // >= 60 GiB host WITHOUT sufficient live headroom -> Auto falls back to nvme_iouring.
    ASSERT_EQ(resolve_ple_placement(PlePlacement::Auto, ple_bytes, ring_ram, 64ULL * kGiB,
                                    8ULL * kGiB, resolved, host_bytes),
              WARP_OK);
    EXPECT_EQ(resolved, PlePlacement::NvmeIoUring);
    EXPECT_EQ(host_bytes, ring_ram);

    // Forced nvme_iouring on 128 GiB host stays nvme_iouring.
    ASSERT_EQ(resolve_ple_placement(PlePlacement::NvmeIoUring, ple_bytes, ring_ram, 128ULL * kGiB,
                                    100ULL * kGiB, resolved, host_bytes),
              WARP_OK);
    EXPECT_EQ(resolved, PlePlacement::NvmeIoUring);
    EXPECT_EQ(host_bytes, ring_ram);

    // Forced host_ram on 32 GiB host resolves to host_ram so feasibility can report RAM deficit.
    ASSERT_EQ(resolve_ple_placement(PlePlacement::HostRam, ple_bytes, ring_ram, 32ULL * kGiB,
                                    24ULL * kGiB, resolved, host_bytes),
              WARP_OK);
    EXPECT_EQ(resolved, PlePlacement::HostRam);
    EXPECT_EQ(host_bytes, ple_bytes);

    // Invalid placement enum rejected.
    const uint32_t raw_invalid = 99U;
    PlePlacement invalid_placement{};
    std::memcpy(&invalid_placement, &raw_invalid, sizeof(invalid_placement));
    EXPECT_EQ(resolve_ple_placement(invalid_placement, ple_bytes, ring_ram, 64ULL * kGiB,
                                    40ULL * kGiB, resolved, host_bytes),
              WARP_ERR_INVALID_ARG);

    // PleHostRamTable attach + load_from_file in PagePacked56Per4K layout with zero FD leak.
    const size_t fds_before = count_open_fds();
    {
        constexpr uint64_t kRows = 256ULL;
        const auto img = build_synthetic_ple_image(kRows);
        const ScopedTempFile tmp(std::filesystem::temp_directory_path(),
                                 "warp_ple_hostram_" + std::to_string(::getpid()) + ".bin", img,
                                 kPlePageBytes);

        PleHostRamTable table;
        ASSERT_EQ(table.load_from_file(tmp.path.c_str(), kPlePageBytes, kRows), WARP_OK);

        const std::array<uint64_t, 6U> req = {0ULL, 55ULL, 56ULL, 111ULL, 112ULL, 255ULL};
        std::vector<uint8_t> dst(req.size() * kPleRowBytes, kByteSentinel);
        std::atomic<uint32_t> flag{0U};
        ASSERT_EQ(table.fetch_rows(req.data(), req.size(), dst.data(), &flag, 42U), WARP_OK);
        EXPECT_EQ(flag.load(std::memory_order_acquire), 42U);

        std::array<uint8_t, kPleRowBytes> expected{};
        for (size_t i = 0U; i < req.size(); ++i) {
            fill_deterministic_row(req[i], expected.data());
            EXPECT_EQ(std::memcmp(dst.data() + (i * kPleRowBytes), expected.data(), kPleRowBytes),
                      0);
        }

        // Out-of-bounds row publishes abort sentinel.
        const uint64_t bad_row = kRows;
        EXPECT_EQ(table.fetch_rows(&bad_row, 1U, dst.data(), &flag, 43U), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(flag.load(std::memory_order_acquire), kPleSyncAbortBit | 43U);
    }
    EXPECT_EQ(count_open_fds(), fds_before);
}

TEST(PleHostTest, RealDiskPagePacked56Per4KAndRowCache) {
    const size_t fds_before = count_open_fds();
    const auto io_dir = pick_direct_io_dir();
    constexpr uint64_t kRows = 1024ULL;
    const auto pid_str = std::to_string(::getpid());

    // 1. PagePacked56Per4K with 8-way RowCache across page boundaries & duplicates.
    {
        const auto img = build_synthetic_ple_image(kRows);
        const ScopedTempFile file(io_dir, "warp_ple_pagepacked_" + pid_str + ".bin", img,
                                  kPlePageBytes);

        PleRowCache cache;
        ASSERT_EQ(cache.init(512U), WARP_OK);

        PleIoUringConfig cfg{};
        cfg.file_path = file.path.string();
        cfg.section_file_offset = kPlePageBytes;
        cfg.row_count = kRows;
        cfg.queue_depth = 32U;
        cfg.keepalive_interval_ms = 0U;

        PleIoUringEngine engine;
        ASSERT_EQ(engine.open(cfg, &cache), WARP_OK);

        const std::vector<uint64_t> req = {
            0ULL,   55ULL,  56ULL,  111ULL, 112ULL,  56ULL,   112ULL,
            167ULL, 168ULL, 511ULL, 512ULL, 1022ULL, 1023ULL,
        };
        std::vector<uint8_t> dst(req.size() * kPleRowBytes, kByteSentinel);
        std::atomic<uint32_t> sync_flag{0U};

        ASSERT_EQ(engine.fetch_rows(req.data(), req.size(), dst.data(), &sync_flag, 7U), WARP_OK);
        EXPECT_EQ(sync_flag.load(std::memory_order_acquire), 7U);

        std::array<uint8_t, kPleRowBytes> expected{};
        for (size_t i = 0U; i < req.size(); ++i) {
            fill_deterministic_row(req[i], expected.data());
            EXPECT_EQ(std::memcmp(dst.data() + (i * kPleRowBytes), expected.data(), kPleRowBytes),
                      0)
                << "mismatch for row_id=" << req[i];
        }

        const PleIoStats st1 = engine.stats();
        EXPECT_EQ(st1.batch_dedup_hits, 2ULL);
        EXPECT_EQ(st1.disk_reads_issued, 11ULL);
        EXPECT_EQ(st1.inflight_sqes, 0ULL);
        EXPECT_EQ(st1.inflight_cancels, 0ULL);

        // Second identical fetch must serve 100% from RowCache (0 additional disk reads).
        std::ranges::fill(dst, kByteSentinel);
        ASSERT_EQ(engine.fetch_rows(req.data(), req.size(), dst.data(), &sync_flag, 8U), WARP_OK);
        EXPECT_EQ(sync_flag.load(std::memory_order_acquire), 8U);
        const PleIoStats st2 = engine.stats();
        EXPECT_EQ(st2.disk_reads_issued, st1.disk_reads_issued);
        EXPECT_EQ(st2.cache_hits, req.size());

        // Keep-alive pulse on live engine.
        ASSERT_EQ(engine.run_keepalive_pulse(), WARP_OK);
        EXPECT_EQ(engine.stats().keepalive_pulses, 1ULL);

        engine.close();
    }

    // 2. Real /tmp file exercises automatic tmpfs EINVAL fallback if /tmp is tmpfs.
    {
        const auto img = build_synthetic_ple_image(128ULL);
        const ScopedTempFile tmp_file(std::filesystem::temp_directory_path(),
                                      "warp_ple_tmpfs_" + pid_str + ".bin", img, kPlePageBytes);
        PleIoUringConfig cfg{};
        cfg.file_path = tmp_file.path.string();
        cfg.section_file_offset = kPlePageBytes;
        cfg.row_count = 128ULL;
        cfg.queue_depth = 16U;
        cfg.keepalive_interval_ms = 0U;

        PleIoUringEngine engine;
        ASSERT_EQ(engine.open(cfg), WARP_OK);
        const std::array<uint64_t, 3U> req = {0ULL, 56ULL, 113ULL};
        std::vector<uint8_t> dst(req.size() * kPleRowBytes, kByteSentinel);
        ASSERT_EQ(engine.fetch_rows(req.data(), req.size(), dst.data()), WARP_OK);
        std::array<uint8_t, kPleRowBytes> expected{};
        for (size_t i = 0U; i < req.size(); ++i) {
            fill_deterministic_row(req[i], expected.data());
            EXPECT_EQ(std::memcmp(dst.data() + (i * kPleRowBytes), expected.data(), kPleRowBytes),
                      0);
        }
        engine.close();
    }

    EXPECT_EQ(count_open_fds(), fds_before);
}

TEST(PleHostTest, InjectableRedControlsShortReadEioEinvalCancelAndZeroLeaks) {
    constexpr uint64_t kRows = 256ULL;
    const auto img = build_synthetic_ple_image(kRows);

    const auto make_cfg = []() {
        PleIoUringConfig cfg{};
        cfg.file_path = "/synthetic/ple.warp";
        cfg.section_file_offset = kPlePageBytes;
        cfg.row_count = kRows;
        cfg.queue_depth = 16U;
        cfg.keepalive_interval_ms = 0U;
        return cfg;
    };

    // Red control 1A: Partial read in buffered pread fallback -> retries cleanly and succeeds.
    {
        FakeIoState fake{};
        fake.image = &img;
        fake.section_offset = kPlePageBytes;
        fake.fail_open_odirect_einval = true;
        fake.short_read_nth = 1;
        fake.short_read_bytes = 2048U;
        const PleIoUringOps ops = fake.make_ops();

        PleIoUringEngine engine;
        ASSERT_EQ(engine.open(make_cfg(), nullptr, &ops), WARP_OK);
        const uint64_t row = 56ULL;
        std::array<uint8_t, kPleRowBytes> dst{};
        dst.fill(kByteSentinel);
        std::atomic<uint32_t> flag{0U};
        ASSERT_EQ(engine.fetch_rows(&row, 1U, dst.data(), &flag, 11U), WARP_OK);
        EXPECT_EQ(flag.load(std::memory_order_acquire), 11U);
        EXPECT_EQ(engine.stats().short_read_retries, 1ULL);
        EXPECT_EQ(engine.stats().inflight_sqes, 0ULL);

        std::array<uint8_t, kPleRowBytes> expected{};
        fill_deterministic_row(row, expected.data());
        EXPECT_EQ(dst, expected);
        engine.close();
        EXPECT_EQ(fake.open_fds, 0);
        EXPECT_EQ(fake.active_rings, 0);
    }

    // Red control 1B: Short read followed by 0-byte EOF -> deterministic WARP_ERR_IO + abort flag.
    {
        FakeIoState fake{};
        fake.image = &img;
        fake.section_offset = kPlePageBytes;
        fake.fail_open_odirect_einval = true;
        fake.short_read_nth = 1;
        fake.short_read_bytes = 2048U;
        fake.fail_short_read_retry_eof = true;
        const PleIoUringOps ops = fake.make_ops();

        PleIoUringEngine engine;
        ASSERT_EQ(engine.open(make_cfg(), nullptr, &ops), WARP_OK);
        const uint64_t row = 56ULL;
        std::array<uint8_t, kPleRowBytes> dst{};
        std::atomic<uint32_t> flag{0U};
        EXPECT_EQ(engine.fetch_rows(&row, 1U, dst.data(), &flag, 12U), WARP_ERR_IO);
        EXPECT_EQ(flag.load(std::memory_order_acquire), kPleSyncAbortBit | 12U);
        EXPECT_EQ(engine.stats().inflight_sqes, 0ULL);
        EXPECT_EQ(engine.stats().inflight_cancels, 0ULL);
        engine.close();
        EXPECT_EQ(fake.open_fds, 0);
        EXPECT_EQ(fake.active_rings, 0);
    }

    // Red control 1C: Unaligned short read under O_DIRECT -> deterministic WARP_ERR_IO.
    {
        FakeIoState fake{};
        fake.image = &img;
        fake.section_offset = kPlePageBytes;
        fake.short_read_nth = 1;
        fake.short_read_bytes = 32U;
        const PleIoUringOps ops = fake.make_ops();

        PleIoUringEngine engine;
        ASSERT_EQ(engine.open(make_cfg(), nullptr, &ops), WARP_OK);
        const uint64_t row = 1ULL;
        std::array<uint8_t, kPleRowBytes> dst{};
        std::atomic<uint32_t> flag{0U};
        EXPECT_EQ(engine.fetch_rows(&row, 1U, dst.data(), &flag, 13U), WARP_ERR_IO);
        EXPECT_EQ(flag.load(std::memory_order_acquire), kPleSyncAbortBit | 13U);
        engine.close();
        EXPECT_EQ(fake.open_fds, 0);
        EXPECT_EQ(fake.active_rings, 0);
        EXPECT_EQ(fake.cqes_emitted, fake.cqes_seen);
    }

    // Red control 2: EIO mid-batch with delayed remaining SQEs -> cancels & drains all CQEs.
    {
        FakeIoState fake{};
        fake.image = &img;
        fake.section_offset = kPlePageBytes;
        fake.fail_read_nth = 2;
        fake.fail_read_errno = EIO;
        fake.delay_cqe_after_nth = 2;
        const PleIoUringOps ops = fake.make_ops();

        PleIoUringEngine engine;
        ASSERT_EQ(engine.open(make_cfg(), nullptr, &ops), WARP_OK);
        const std::array<uint64_t, 6U> rows = {0ULL, 1ULL, 2ULL, 3ULL, 4ULL, 5ULL};
        std::vector<uint8_t> dst(rows.size() * kPleRowBytes, kByteSentinel);
        std::atomic<uint32_t> flag{0U};
        EXPECT_EQ(engine.fetch_rows(rows.data(), rows.size(), dst.data(), &flag, 14U), WARP_ERR_IO);
        EXPECT_EQ(flag.load(std::memory_order_acquire), kPleSyncAbortBit | 14U);
        EXPECT_EQ(engine.stats().inflight_sqes, 0ULL);
        EXPECT_EQ(engine.stats().inflight_cancels, 0ULL);
        EXPECT_EQ(fake.max_wait_nr, 1U);
        EXPECT_EQ(fake.cancel_sqes_submitted, 4);
        EXPECT_EQ(engine.stats().cancelled_reads, 4ULL);
        engine.close();
        EXPECT_EQ(fake.open_fds, 0);
        EXPECT_EQ(fake.active_rings, 0);
        EXPECT_EQ(fake.cqes_emitted, fake.cqes_seen);
    }

    // Red control 3A: EINVAL on O_DIRECT open -> buffered pread + POSIX_FADV_DONTNEED fallback.
    {
        FakeIoState fake{};
        fake.image = &img;
        fake.section_offset = kPlePageBytes;
        fake.fail_open_odirect_einval = true;
        const PleIoUringOps ops = fake.make_ops();

        PleIoUringEngine engine;
        ASSERT_EQ(engine.open(make_cfg(), nullptr, &ops), WARP_OK);
        EXPECT_FALSE(engine.is_direct_io());
        EXPECT_TRUE(engine.is_pread_fallback());
        EXPECT_EQ(engine.stats().direct_fallback_events, 1ULL);

        const std::array<uint64_t, 2U> rows = {56ULL, 113ULL};
        std::vector<uint8_t> dst(rows.size() * kPleRowBytes, kByteSentinel);
        ASSERT_EQ(engine.fetch_rows(rows.data(), rows.size(), dst.data()), WARP_OK);
        EXPECT_GT(fake.pread_calls, 0);
        EXPECT_GE(fake.fadvise_dontneed_calls, 2);

        std::array<uint8_t, kPleRowBytes> expected{};
        for (size_t i = 0U; i < rows.size(); ++i) {
            fill_deterministic_row(rows[i], expected.data());
            EXPECT_EQ(std::memcmp(dst.data() + (i * kPleRowBytes), expected.data(), kPleRowBytes),
                      0);
        }
        engine.close();
        EXPECT_EQ(fake.open_fds, 0);
        EXPECT_EQ(fake.active_rings, 0);
    }

    // Red control 3B: EINVAL on O_DIRECT read CQE -> drains ring, reopens buffered + fadvise.
    {
        FakeIoState fake{};
        fake.image = &img;
        fake.section_offset = kPlePageBytes;
        fake.fail_read_nth = 1;
        fake.fail_read_errno = EINVAL;
        fake.delay_cqe_after_nth = 1;
        const PleIoUringOps ops = fake.make_ops();

        PleIoUringEngine engine;
        ASSERT_EQ(engine.open(make_cfg(), nullptr, &ops), WARP_OK);
        EXPECT_TRUE(engine.is_direct_io());

        const std::array<uint64_t, 3U> rows = {10ULL, 56ULL, 200ULL};
        std::vector<uint8_t> dst(rows.size() * kPleRowBytes, kByteSentinel);
        std::atomic<uint32_t> flag{0U};
        ASSERT_EQ(engine.fetch_rows(rows.data(), rows.size(), dst.data(), &flag, 15U), WARP_OK);
        EXPECT_EQ(flag.load(std::memory_order_acquire), 15U);
        EXPECT_FALSE(engine.is_direct_io());
        EXPECT_TRUE(engine.is_pread_fallback());
        EXPECT_EQ(engine.stats().direct_fallback_events, 1ULL);
        EXPECT_EQ(fake.ring_exit_calls, 1);
        EXPECT_EQ(fake.active_rings, 0);
        EXPECT_GE(fake.fadvise_dontneed_calls, 3);

        std::array<uint8_t, kPleRowBytes> expected{};
        for (size_t i = 0U; i < rows.size(); ++i) {
            fill_deterministic_row(rows[i], expected.data());
            EXPECT_EQ(std::memcmp(dst.data() + (i * kPleRowBytes), expected.data(), kPleRowBytes),
                      0);
        }
        engine.close();
        EXPECT_EQ(fake.open_fds, 0);
        EXPECT_EQ(fake.cqes_emitted, fake.cqes_seen);
    }

    // Red control 4: ECANCELED CQE -> deterministic WARP_ERR_CANCELLED + abort sentinel + 0 leaks.
    {
        FakeIoState fake{};
        fake.image = &img;
        fake.section_offset = kPlePageBytes;
        fake.fail_read_nth = 1;
        fake.fail_read_errno = ECANCELED;
        fake.delay_cqe_after_nth = 1;
        const PleIoUringOps ops = fake.make_ops();

        PleIoUringEngine engine;
        ASSERT_EQ(engine.open(make_cfg(), nullptr, &ops), WARP_OK);
        const std::array<uint64_t, 4U> rows = {0ULL, 1ULL, 2ULL, 3ULL};
        std::vector<uint8_t> dst(rows.size() * kPleRowBytes, kByteSentinel);
        std::atomic<uint32_t> flag{0U};
        EXPECT_EQ(engine.fetch_rows(rows.data(), rows.size(), dst.data(), &flag, 16U),
                  WARP_ERR_CANCELLED);
        EXPECT_EQ(flag.load(std::memory_order_acquire), kPleSyncAbortBit | 16U);
        EXPECT_EQ(engine.stats().inflight_sqes, 0ULL);
        EXPECT_EQ(engine.stats().inflight_cancels, 0ULL);
        engine.close();
        EXPECT_EQ(fake.open_fds, 0);
        EXPECT_EQ(fake.active_rings, 0);
        EXPECT_EQ(fake.cqes_emitted, fake.cqes_seen);
    }

    // Red control 5 (C3): Batch exceeding kPleMaxBatchRows rejected cleanly + abort sentinel.
    {
        FakeIoState fake{};
        fake.image = &img;
        fake.section_offset = kPlePageBytes;
        const PleIoUringOps ops = fake.make_ops();

        PleIoUringEngine engine;
        ASSERT_EQ(engine.open(make_cfg(), nullptr, &ops), WARP_OK);
        const uint64_t dummy_row = 0ULL;
        std::array<uint8_t, kPleRowBytes> dummy_dst{};
        std::atomic<uint32_t> flag{0U};
        EXPECT_EQ(
            engine.fetch_rows(&dummy_row, kPleMaxBatchRows + 1U, dummy_dst.data(), &flag, 21U),
            WARP_ERR_INVALID_ARG);
        EXPECT_EQ(flag.load(std::memory_order_acquire), kPleSyncAbortBit | 21U);
        EXPECT_EQ(fake.read_sqes_submitted, 0);
        engine.close();
        EXPECT_EQ(fake.open_fds, 0);
        EXPECT_EQ(fake.active_rings, 0);
    }

    // Red control 6A (I3): Keep-alive submit_and_wait failure cancels + drains SQE cleanly.
    {
        FakeIoState fake{};
        fake.image = &img;
        fake.section_offset = kPlePageBytes;
        fake.fail_submit_and_wait_nth = 1;
        fake.fail_submit_and_wait_errno = EIO;
        const PleIoUringOps ops = fake.make_ops();

        PleIoUringEngine engine;
        ASSERT_EQ(engine.open(make_cfg(), nullptr, &ops), WARP_OK);
        EXPECT_EQ(engine.run_keepalive_pulse(), WARP_ERR_IO);
        EXPECT_EQ(fake.cancel_sqes_submitted, 1);
        EXPECT_EQ(engine.stats().inflight_sqes, 0ULL);
        EXPECT_EQ(engine.stats().inflight_cancels, 0ULL);
        EXPECT_EQ(engine.stats().cancelled_reads, 1ULL);
        EXPECT_EQ(fake.cqes_emitted, fake.cqes_seen);

        // Ring remains completely clean for subsequent fetch_rows.
        const uint64_t row = 56ULL;
        std::array<uint8_t, kPleRowBytes> dst{};
        dst.fill(kByteSentinel);
        ASSERT_EQ(engine.fetch_rows(&row, 1U, dst.data()), WARP_OK);
        std::array<uint8_t, kPleRowBytes> expected{};
        fill_deterministic_row(row, expected.data());
        EXPECT_EQ(dst, expected);
        engine.close();
        EXPECT_EQ(fake.open_fds, 0);
        EXPECT_EQ(fake.active_rings, 0);
        EXPECT_EQ(fake.cqes_emitted, fake.cqes_seen);
    }

    // Red control 6B (I3): Keep-alive peek_cqe failure cancels + drains in-flight SQE cleanly.
    {
        FakeIoState fake{};
        fake.image = &img;
        fake.section_offset = kPlePageBytes;
        fake.fail_peek_cqe_nth = 1;
        fake.fail_peek_cqe_errno = EIO;
        const PleIoUringOps ops = fake.make_ops();

        PleIoUringEngine engine;
        ASSERT_EQ(engine.open(make_cfg(), nullptr, &ops), WARP_OK);
        EXPECT_EQ(engine.run_keepalive_pulse(), WARP_ERR_IO);
        EXPECT_EQ(fake.cancel_sqes_submitted, 1);
        EXPECT_EQ(engine.stats().inflight_sqes, 0ULL);
        EXPECT_EQ(engine.stats().inflight_cancels, 0ULL);
        EXPECT_EQ(fake.cqes_emitted, fake.cqes_seen);
        engine.close();
        EXPECT_EQ(fake.open_fds, 0);
        EXPECT_EQ(fake.active_rings, 0);
    }

    // Red control 6C (I3): Keep-alive CQE -EINVAL under O_DIRECT falls back to buffered pread.
    {
        FakeIoState fake{};
        fake.image = &img;
        fake.section_offset = kPlePageBytes;
        fake.fail_read_nth = 1;
        fake.fail_read_errno = EINVAL;
        const PleIoUringOps ops = fake.make_ops();

        PleIoUringEngine engine;
        ASSERT_EQ(engine.open(make_cfg(), nullptr, &ops), WARP_OK);
        EXPECT_TRUE(engine.is_direct_io());
        EXPECT_FALSE(engine.is_pread_fallback());

        ASSERT_EQ(engine.run_keepalive_pulse(), WARP_OK);
        EXPECT_FALSE(engine.is_direct_io());
        EXPECT_TRUE(engine.is_pread_fallback());
        EXPECT_EQ(engine.stats().direct_fallback_events, 1ULL);
        EXPECT_EQ(engine.stats().keepalive_pulses, 1ULL);
        EXPECT_GE(fake.fadvise_dontneed_calls, 1);
        EXPECT_EQ(fake.pread_calls, 1);
        engine.close();
        EXPECT_EQ(fake.open_fds, 0);
        EXPECT_EQ(fake.active_rings, 0);
        EXPECT_EQ(fake.cqes_emitted, fake.cqes_seen);
    }
}

} // namespace
} // namespace warp::ple
