#include "warpinfer/warp_format.hpp"

#include "format_internal.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cctype>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <format>
#include <iterator>
#include <limits>
#include <mutex>
#include <new>
#include <sys/stat.h>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <utility>

namespace warpinfer {

namespace {

using detail::all_bytes_zero_u64;
using detail::checked_round_up_u64;
using detail::default_worker_threads;
using detail::kMaxWarpTextSectionBytes;
using detail::open_proc_fd;
using detail::read_exact_pread;
using detail::ScopedFd;

constexpr uint64_t kDefaultDirectChunkBytes = 8ULL * 1024ULL * 1024ULL;
constexpr uint64_t kBufferedSliceChunkBytes = 1ULL * 1024ULL * 1024ULL;
constexpr size_t kMaxReadThreads = 64U;
constexpr size_t kZeroChunkBytes = 65536U;

bool has_parent_traversal(const std::filesystem::path& path) {
    return std::ranges::any_of(path,
                               [](const std::filesystem::path& part) { return part == ".."; });
}

bool is_direct_child_of(const std::filesystem::path& child, const std::filesystem::path& base) {
    const std::filesystem::path rel = child.lexically_relative(base);
    return !rel.empty() && !rel.is_absolute() && !has_parent_traversal(rel) &&
           child.parent_path() == base;
}

const char* pread_error_detail(int err) noexcept {
    return (err != 0) ? std::strerror(err) : "unexpected EOF";
}

struct BufferedSliceState {
    int buffered_fd = -1;
    uint64_t file_offset = 0;
    uint64_t base_len = 0;
    uint64_t rem_len = 0;
    std::byte* dst = nullptr;
    std::atomic<bool> failed{false};
    std::atomic<const char*> fatal_err{nullptr};
    std::mutex err_mu;
    std::string err_msg;

    void record_error(std::string msg) {
        std::scoped_lock lock(err_mu);
        if (err_msg.empty()) {
            err_msg = std::move(msg);
        }
        failed.store(true);
    }
};

void run_buffered_slice_worker(BufferedSliceState& state, size_t worker_idx) noexcept {
    try {
        const auto idx_u64 = static_cast<uint64_t>(worker_idx);
        const uint64_t rel_start =
            (idx_u64 * state.base_len) + std::min<uint64_t>(idx_u64, state.rem_len);
        const uint64_t slice_len = state.base_len + (idx_u64 < state.rem_len ? 1ULL : 0ULL);

        const ScopedFd local_fd(open_proc_fd(state.buffered_fd));
        int read_fd = state.buffered_fd;
        if (local_fd.get() >= 0) {
            read_fd = local_fd.get();
            (void)::posix_fadvise(read_fd, static_cast<off_t>(state.file_offset + rel_start),
                                  static_cast<off_t>(slice_len), POSIX_FADV_SEQUENTIAL);
        }

        uint64_t done = 0;
        while (done < slice_len && !state.failed.load()) {
            const uint64_t chunk = std::min<uint64_t>(kBufferedSliceChunkBytes, slice_len - done);
            if (int err = 0; !read_exact_pread(read_fd, state.dst + rel_start + done, chunk,
                                               state.file_offset + rel_start + done, err)) {
                state.record_error(std::string("buffered pread failed: ") +
                                   pread_error_detail(err));
                return;
            }
            done += chunk;
        }
    } catch (const std::bad_alloc&) {
        state.fatal_err.store("worker out of memory");
        state.failed.store(true);
    } catch (const std::system_error&) {
        state.fatal_err.store("worker synchronization failed");
        state.failed.store(true);
    }
}

Result<WarpReadStats> read_range_buffered(int buffered_fd, uint64_t file_offset,
                                          uint64_t byte_length, std::byte* dst, size_t num_threads,
                                          bool fell_back) {
    const size_t threads = (num_threads == 0U) ? default_worker_threads(4U)
                                               : std::min<size_t>(num_threads, kMaxReadThreads);
    const uint64_t max_useful = std::max<uint64_t>(
        1ULL, (byte_length + kBufferedSliceChunkBytes - 1ULL) / kBufferedSliceChunkBytes);
    const auto active_threads = static_cast<size_t>(std::min<uint64_t>(threads, max_useful));

    if (active_threads <= 1U) {
        if (int err = 0; !read_exact_pread(buffered_fd, dst, byte_length, file_offset, err)) {
            return Result<WarpReadStats>::failure(std::string("buffered pread failed: ") +
                                                  pread_error_detail(err));
        }
        return Result<WarpReadStats>::success(WarpReadStats{
            .bytes_read = byte_length,
            .used_direct_io = false,
            .fell_back_to_buffered = fell_back,
        });
    }

    BufferedSliceState state;
    state.buffered_fd = buffered_fd;
    state.file_offset = file_offset;
    state.base_len = byte_length / active_threads;
    state.rem_len = byte_length % active_threads;
    state.dst = dst;

    {
        std::vector<std::jthread> pool;
        pool.reserve(active_threads - 1U);
        for (size_t i = 1; i < active_threads; ++i) {
            pool.emplace_back(run_buffered_slice_worker, std::ref(state), i);
        }
        run_buffered_slice_worker(state, 0U);
    }

    if (state.failed.load()) {
        if (const char* fatal = state.fatal_err.load(); fatal != nullptr && state.err_msg.empty()) {
            state.err_msg = fatal;
        }
        return Result<WarpReadStats>::failure(std::move(state.err_msg));
    }

    return Result<WarpReadStats>::success(WarpReadStats{
        .bytes_read = byte_length,
        .used_direct_io = false,
        .fell_back_to_buffered = fell_back,
    });
}

Result<bool> write_all_fd(int fd, std::span<const std::byte> data) {
    size_t done = 0;
    while (done < data.size()) {
        const ssize_t w = ::write(fd, data.data() + done, data.size() - done);
        if (w < 0) {
            if (errno == EINTR) {
                continue;
            }
            return Result<bool>::failure(std::string("write failed: ") + std::strerror(errno));
        }
        if (w == 0) {
            return Result<bool>::failure("write returned 0 bytes");
        }
        done += static_cast<size_t>(w);
    }
    return Result<bool>::success(true);
}

Result<bool> pwrite_all_fd(int fd, std::span<const std::byte> data, uint64_t offset) {
    size_t done = 0;
    while (done < data.size()) {
        const ssize_t w =
            ::pwrite(fd, data.data() + done, data.size() - done, static_cast<off_t>(offset + done));
        if (w < 0) {
            if (errno == EINTR) {
                continue;
            }
            return Result<bool>::failure(std::string("pwrite failed: ") + std::strerror(errno));
        }
        if (w == 0) {
            return Result<bool>::failure("pwrite returned 0 bytes");
        }
        done += static_cast<size_t>(w);
    }
    return Result<bool>::success(true);
}

Result<bool> write_zero_bytes(int fd, uint64_t count) {
    static const std::array<std::byte, kZeroChunkBytes> kZeros{};
    uint64_t remaining = count;
    while (remaining > 0U) {
        const auto chunk = static_cast<size_t>(std::min<uint64_t>(remaining, kZeros.size()));
        if (auto res = write_all_fd(fd, std::span<const std::byte>(kZeros.data(), chunk));
            !res.ok()) {
            return res;
        }
        remaining -= chunk;
    }
    return Result<bool>::success(true);
}

bool validate_section_name_field(const SectionEntry& entry, std::string_view& out_name) noexcept {
    size_t nul_pos = entry.name.size();
    for (size_t i = 0; i < entry.name.size(); ++i) {
        if (entry.name[i] == '\0') {
            nul_pos = i;
            break;
        }
    }
    if (nul_pos == 0U || nul_pos == entry.name.size()) {
        return false;
    }
    for (size_t i = nul_pos + 1U; i < entry.name.size(); ++i) {
        if (entry.name[i] != '\0') {
            return false;
        }
    }
    const std::string_view sv(entry.name.data(), nul_pos);
    if (!is_valid_section_name(sv)) {
        return false;
    }
    out_name = sv;
    return true;
}

Result<bool> validate_file_header(const WarpHeaderBlock& block, uint64_t actual_file_size,
                                  bool verify_merkle_sha256) {
    const FileHeader& hdr = block.file_header;

    if (hdr.magic != kWarpMagic) {
        return Result<bool>::failure("invalid .warp magic bytes");
    }
    if (hdr.version != kWarpVersion) {
        return Result<bool>::failure(std::format("unsupported .warp version: {}", hdr.version));
    }
    if (!is_valid_warp_arch_id(hdr.arch_id)) {
        return Result<bool>::failure(std::format("invalid .warp arch_id: {}", hdr.arch_id));
    }
    if (hdr.format_flags != 0ULL) {
        return Result<bool>::failure("non-zero reserved format_flags in FileHeader");
    }
    if (hdr.section_count == 0U || hdr.section_count > kWarpMaxSections) {
        return Result<bool>::failure(std::format("invalid section_count: {}", hdr.section_count));
    }
    if (hdr.file_size != actual_file_size) {
        return Result<bool>::failure(
            std::format("FileHeader file_size ({}) does not match actual file size ({})",
                        hdr.file_size, actual_file_size));
    }
    if (hdr.file_size < kWarpHeaderSize || (hdr.file_size % kWarpAlign4K) != 0ULL) {
        return Result<bool>::failure("file_size must be >= 65536 and a multiple of 4096");
    }
    if (!all_bytes_zero_u64(std::as_bytes(std::span<const uint8_t>(hdr.reserved)))) {
        return Result<bool>::failure("non-zero reserved bytes in FileHeader");
    }

    if (const uint32_t expected_crc = compute_header_crc32c(block);
        hdr.header_crc32c != expected_crc) {
        return Result<bool>::failure("header_crc32c mismatch");
    }

    if (!verify_merkle_sha256) {
        return Result<bool>::success(true);
    }

    const auto expected_sha = compute_header_sha256(block);
    if (!expected_sha.ok()) {
        return Result<bool>::failure(expected_sha.error);
    }
    if (hdr.header_sha256 != *expected_sha.value) {
        return Result<bool>::failure("header_sha256 Merkle root mismatch");
    }
    return Result<bool>::success(true);
}

struct SectionLayoutState {
    uint64_t file_size = 0;
    uint64_t expected_next_4k = kWarpHeaderSize;
    uint64_t prev_end = kWarpHeaderSize;
    bool seen_2m = false;
};

Result<std::string_view> validate_single_section_entry(const SectionEntry& sec, uint32_t index,
                                                       SectionLayoutState& layout) {
    std::string_view name;
    if (!validate_section_name_field(sec, name)) {
        return Result<std::string_view>::failure(
            std::format("invalid or forbidden section name at index {}", index));
    }
    if (sec.alignment != kWarpAlign4K && sec.alignment != kWarpAlign2M) {
        return Result<std::string_view>::failure("invalid alignment for section '" +
                                                 std::string(name) + "'");
    }
    if (sec.flags != 0U) {
        return Result<std::string_view>::failure("non-zero reserved flags in section '" +
                                                 std::string(name) + "'");
    }
    if (!all_bytes_zero_u64(std::as_bytes(std::span<const uint8_t>(sec.reserved)))) {
        return Result<std::string_view>::failure("non-zero reserved bytes in section '" +
                                                 std::string(name) + "'");
    }
    if (sec.size == 0ULL) {
        return Result<std::string_view>::failure("section '" + std::string(name) +
                                                 "' has zero size");
    }
    uint64_t expected_stored = 0;
    if (!checked_round_up_u64(sec.size, kWarpAlign4K, expected_stored)) {
        return Result<std::string_view>::failure("section '" + std::string(name) +
                                                 "' size overflow");
    }
    if (sec.stored_size != expected_stored) {
        return Result<std::string_view>::failure("section '" + std::string(name) +
                                                 "' stored_size mismatch");
    }
    if (sec.offset < kWarpHeaderSize || (sec.offset % sec.alignment) != 0ULL) {
        return Result<std::string_view>::failure("section '" + std::string(name) +
                                                 "' offset misaligned");
    }
    // Check bounds against file_size BEFORE any addition/subtraction to prevent wraparound.
    if (sec.offset > layout.file_size || sec.stored_size > layout.file_size - sec.offset) {
        return Result<std::string_view>::failure("section '" + std::string(name) +
                                                 "' extends beyond file_size");
    }
    if (sec.offset < layout.prev_end) {
        return Result<std::string_view>::failure("section '" + std::string(name) +
                                                 "' overlaps or is not strictly monotonic");
    }
    if (sec.alignment == kWarpAlign4K) {
        if (layout.seen_2m) {
            return Result<std::string_view>::failure("ALIGN_4K section '" + std::string(name) +
                                                     "' appears after an ALIGN_2M section");
        }
        if (sec.offset != layout.expected_next_4k) {
            return Result<std::string_view>::failure("ALIGN_4K section '" + std::string(name) +
                                                     "' is not packed contiguously after header");
        }
        layout.expected_next_4k = sec.offset + sec.stored_size;
    } else {
        layout.seen_2m = true;
    }
    layout.prev_end = sec.offset + sec.stored_size;
    return Result<std::string_view>::success(name);
}

bool has_prior_name(std::span<const std::string_view> seen, std::string_view name) noexcept {
    return std::ranges::find(seen, name) != seen.end();
}

Result<bool> validate_unused_section_slots(const WarpHeaderBlock& block) {
    const uint32_t count = block.file_header.section_count;
    if (count >= kWarpMaxSections) {
        return Result<bool>::success(true);
    }
    // Fast 64-bit word scan over all unused slots [section_count..510].
    if (const auto unused_slots =
            std::span<const SectionEntry>(block.sections.data() + count, kWarpMaxSections - count);
        all_bytes_zero_u64(std::as_bytes(unused_slots))) {
        return Result<bool>::success(true);
    }
    for (size_t i = count; i < kWarpMaxSections; ++i) {
        if (!all_bytes_zero_u64(
                std::as_bytes(std::span<const SectionEntry, 1>(&block.sections[i], 1)))) {
            return Result<bool>::failure(
                std::format("non-zero byte in unused SectionEntry slot {}", i));
        }
    }
    return Result<bool>::success(true);
}

Result<bool> validate_section_entries(const WarpHeaderBlock& block) {
    const FileHeader& hdr = block.file_header;
    std::array<std::string_view, kWarpMaxSections> names{};
    SectionLayoutState layout{.file_size = hdr.file_size};

    for (uint32_t i = 0; i < hdr.section_count; ++i) {
        auto name_res = validate_single_section_entry(block.sections[i], i, layout);
        if (!name_res.ok()) {
            return Result<bool>::failure(std::move(name_res.error));
        }
        const std::string_view name = *name_res.value;
        if (hdr.section_count <= 32U &&
            has_prior_name(std::span<const std::string_view>(names.data(), i), name)) {
            return Result<bool>::failure("duplicate section name: '" + std::string(name) + "'");
        }
        names[i] = name;
    }

    if (hdr.section_count > 32U) {
        const auto active = std::span<std::string_view>(names.data(), hdr.section_count);
        std::ranges::sort(active);
        if (const auto dup = std::ranges::adjacent_find(active); dup != active.end()) {
            return Result<bool>::failure("duplicate section name: '" + std::string(*dup) + "'");
        }
    }

    return validate_unused_section_slots(block);
}

Result<bool> validate_read_request(int buffered_fd, uint64_t file_size, uint64_t file_offset,
                                   uint64_t byte_length, const std::byte* dst) {
    if (buffered_fd < 0) {
        return Result<bool>::failure("WarpFile is not open");
    }
    if (byte_length == 0U) {
        return Result<bool>::success(true);
    }
    if (dst == nullptr) {
        return Result<bool>::failure("destination buffer is null");
    }
    if (file_offset > file_size || byte_length > file_size - file_offset) {
        return Result<bool>::failure("read range extends past end of .warp file");
    }
    return Result<bool>::success(true);
}

bool is_direct_aligned(const std::byte* dst, uint64_t file_offset, uint64_t byte_length) noexcept {
    return ((std::bit_cast<uintptr_t>(dst) | file_offset | byte_length) & (kWarpAlign4K - 1ULL)) ==
           0ULL;
}

ssize_t pread_retry_eintr(int fd, std::byte* dst, size_t len, uint64_t offset) noexcept {
    ssize_t r = -1;
    do {
        r = ::pread(fd, dst, len, static_cast<off_t>(offset));
    } while (r < 0 && errno == EINTR);
    return r;
}

struct DirectReadAttempt {
    uint64_t bytes_done = 0;
    bool used_direct = false;
    bool fell_back = false;
};

Result<bool> classify_direct_pread_nonpositive(ssize_t r, bool inputs_aligned,
                                               std::atomic<bool>& direct_pread_failed) {
    if (r == 0) {
        return Result<bool>::failure("unexpected EOF during O_DIRECT pread");
    }
    if (errno == EINVAL) {
        if (inputs_aligned) {
            direct_pread_failed.store(true);
        }
        return Result<bool>::success(true);
    }
    return Result<bool>::failure(std::string("O_DIRECT pread failed: ") + std::strerror(errno));
}

Result<DirectReadAttempt> try_direct_pread_chunk(int dfd, std::atomic<bool>& direct_pread_failed,
                                                 uint64_t file_offset, uint64_t byte_length,
                                                 std::byte* dst) {
    DirectReadAttempt out;
    const bool inputs_aligned = is_direct_aligned(dst, file_offset, byte_length);
    if (dfd < 0 || (inputs_aligned && direct_pread_failed.load())) {
        out.fell_back = true;
        return Result<DirectReadAttempt>::success(out);
    }

    while (out.bytes_done < byte_length) {
        const ssize_t r = pread_retry_eintr(dfd, dst + out.bytes_done,
                                            static_cast<size_t>(byte_length - out.bytes_done),
                                            file_offset + out.bytes_done);
        if (r <= 0) {
            if (auto fb = classify_direct_pread_nonpositive(r, inputs_aligned, direct_pread_failed);
                !fb.ok()) {
                return Result<DirectReadAttempt>::failure(std::move(fb.error));
            }
            out.fell_back = true;
            return Result<DirectReadAttempt>::success(out);
        }
        const auto got = static_cast<uint64_t>(r);
        out.bytes_done += got;
        out.used_direct = true;
        if ((got % kWarpAlign4K) != 0ULL && out.bytes_done < byte_length) {
            out.fell_back = true;
            return Result<DirectReadAttempt>::success(out);
        }
    }
    return Result<DirectReadAttempt>::success(out);
}

struct DirectRangeState {
    const WarpFile* file = nullptr;
    uint64_t file_offset = 0;
    uint64_t byte_length = 0;
    uint64_t num_chunks = 0;
    std::byte* dst = nullptr;
    WarpReadMode mode = WarpReadMode::DirectWithFallback;
    std::atomic<uint64_t> next_chunk{0};
    std::atomic<bool> failed{false};
    std::atomic<const char*> fatal_err{nullptr};
    std::atomic<bool> any_fallback{false};
    std::atomic<bool> any_direct{false};
    std::mutex err_mu;
    std::string err_msg;

    void record_error(std::string msg) {
        std::scoped_lock lock(err_mu);
        if (err_msg.empty()) {
            err_msg = std::move(msg);
        }
        failed.store(true);
    }
};

void run_direct_range_worker(DirectRangeState& state) noexcept {
    try {
        bool local_direct = false;
        bool local_fallback = false;
        while (!state.failed.load()) {
            const uint64_t idx = state.next_chunk.fetch_add(1ULL);
            if (idx >= state.num_chunks) {
                break;
            }
            const uint64_t rel = idx * kDefaultDirectChunkBytes;
            const uint64_t len =
                std::min<uint64_t>(kDefaultDirectChunkBytes, state.byte_length - rel);
            if (auto res = state.file->read_chunk_into(state.file_offset + rel, len,
                                                       state.dst + rel, state.mode);
                !res.ok()) {
                state.record_error(std::move(res.error));
            } else {
                local_direct = local_direct || res.value->used_direct_io;
                local_fallback = local_fallback || res.value->fell_back_to_buffered;
            }
        }
        if (local_direct) {
            state.any_direct.store(true);
        }
        if (local_fallback) {
            state.any_fallback.store(true);
        }
    } catch (const std::bad_alloc&) {
        state.fatal_err.store("worker out of memory");
        state.failed.store(true);
    } catch (const std::system_error&) {
        state.fatal_err.store("worker synchronization failed");
        state.failed.store(true);
    }
}

Result<WarpReadStats> read_range_direct_parallel(const WarpFile& file, uint64_t file_offset,
                                                 uint64_t byte_length, std::byte* dst,
                                                 size_t active_threads, uint64_t num_chunks,
                                                 WarpReadMode mode) {
    DirectRangeState state;
    state.file = &file;
    state.file_offset = file_offset;
    state.byte_length = byte_length;
    state.num_chunks = num_chunks;
    state.dst = dst;
    state.mode = mode;

    {
        std::vector<std::jthread> pool;
        pool.reserve(active_threads - 1U);
        for (size_t i = 1; i < active_threads; ++i) {
            pool.emplace_back(run_direct_range_worker, std::ref(state));
        }
        run_direct_range_worker(state);
    }

    if (state.failed.load()) {
        if (const char* fatal = state.fatal_err.load(); fatal != nullptr && state.err_msg.empty()) {
            state.err_msg = fatal;
        }
        return Result<WarpReadStats>::failure(std::move(state.err_msg));
    }

    const bool fell_back = state.any_fallback.load();
    return Result<WarpReadStats>::success(WarpReadStats{
        .bytes_read = byte_length,
        .used_direct_io = state.any_direct.load() && !fell_back,
        .fell_back_to_buffered = fell_back,
    });
}

struct ResolvedOutputPaths {
    std::filesystem::path parent_canon;
    std::filesystem::path target_path;
};

Result<ResolvedOutputPaths> resolve_writer_output_paths(const std::filesystem::path& path) {
    const std::filesystem::path fname = path.filename();
    if (const std::string fname_str = fname.string();
        path.empty() || fname.empty() || fname == "." || fname == ".." ||
        fname_str.find_first_of("/\\") != std::string::npos ||
        fname_str.find('\0') != std::string::npos) {
        return Result<ResolvedOutputPaths>::failure("invalid output .warp file path: '" +
                                                    path.string() + "'");
    }

    const std::filesystem::path parent_raw = path.parent_path();
    if (!parent_raw.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(parent_raw, ec);
        if (ec) {
            return Result<ResolvedOutputPaths>::failure("failed to create output directory '" +
                                                        parent_raw.string() + "': " + ec.message());
        }
    }

    std::error_code canon_ec;
    std::filesystem::path parent_canon = std::filesystem::canonical(
        parent_raw.empty() ? std::filesystem::path(".") : parent_raw, canon_ec);
    if (canon_ec) {
        return Result<ResolvedOutputPaths>::failure("failed to resolve output directory '" +
                                                    parent_raw.string() +
                                                    "': " + canon_ec.message());
    }

    std::filesystem::path target_path =
        std::filesystem::weakly_canonical(parent_canon / fname, canon_ec);
    if (canon_ec || !is_direct_child_of(target_path, parent_canon)) {
        return Result<ResolvedOutputPaths>::failure(
            "output .warp path escapes target directory: '" + path.string() + "'");
    }
    return Result<ResolvedOutputPaths>::success(ResolvedOutputPaths{
        .parent_canon = std::move(parent_canon),
        .target_path = std::move(target_path),
    });
}

Result<bool> validate_new_section_args(std::span<const SectionEntry> sections,
                                       std::string_view name, uint32_t alignment, uint32_t flags,
                                       bool seen_align_2m) {
    if (sections.size() >= kWarpMaxSections) {
        return Result<bool>::failure("exceeded maximum 511 sections in .warp v1");
    }
    if (!is_valid_section_name(name)) {
        return Result<bool>::failure("invalid or forbidden section name: '" + std::string(name) +
                                     "'");
    }
    for (const SectionEntry& existing : sections) {
        if (section_entry_name(existing) == name) {
            return Result<bool>::failure("duplicate section name: '" + std::string(name) + "'");
        }
    }
    if (alignment != kWarpAlign4K && alignment != kWarpAlign2M) {
        return Result<bool>::failure("section alignment must be 4096 or 2097152");
    }
    if (flags != 0U) {
        return Result<bool>::failure("section flags must be 0 in baseline .warp v1");
    }
    if (alignment == kWarpAlign4K && seen_align_2m) {
        return Result<bool>::failure("ALIGN_4K section cannot follow an ALIGN_2M section");
    }
    return Result<bool>::success(true);
}

Result<bool> populate_signed_header_block(WarpHeaderBlock& block, WarpArchId arch_id,
                                          uint64_t format_flags, uint64_t file_size,
                                          std::span<const SectionEntry> sections) {
    block = WarpHeaderBlock{};
    block.file_header.magic = kWarpMagic;
    block.file_header.version = kWarpVersion;
    block.file_header.arch_id = static_cast<uint32_t>(arch_id);
    block.file_header.format_flags = format_flags;
    block.file_header.section_count = static_cast<uint32_t>(sections.size());
    block.file_header.file_size = file_size;
    std::ranges::copy(sections, block.sections.begin());

    auto header_sha = compute_header_sha256(block);
    if (!header_sha.ok()) {
        return Result<bool>::failure(std::move(header_sha.error));
    }
    block.file_header.header_sha256 = *header_sha.value;
    block.file_header.header_crc32c = compute_header_crc32c(block);
    return Result<bool>::success(true);
}

int fsync_retry_eintr(int fd) noexcept {
    int rc = -1;
    do {
        rc = ::fsync(fd);
    } while (rc != 0 && errno == EINTR);
    return rc;
}

Result<bool> flush_and_close_warp_fd(int& fd, const WarpHeaderBlock& block) {
    if (auto written =
            pwrite_all_fd(fd, std::as_bytes(std::span<const WarpHeaderBlock, 1>(&block, 1)), 0U);
        !written.ok()) {
        return Result<bool>::failure("failed to write 64 KiB header: " + written.error);
    }
    if (fsync_retry_eintr(fd) != 0) {
        return Result<bool>::failure(std::string("fsync failed on .warp output: ") +
                                     std::strerror(errno));
    }
    if (::close(std::exchange(fd, -1)) != 0) {
        return Result<bool>::failure(std::string("close failed on .warp output: ") +
                                     std::strerror(errno));
    }
    return Result<bool>::success(true);
}

Result<bool> atomic_publish_warp_file(const std::filesystem::path& parent_dir,
                                      const std::filesystem::path& tmp_path,
                                      const std::filesystem::path& target_path, int& dir_fd) {
    std::error_code ec;
    const std::filesystem::path base = std::filesystem::canonical(parent_dir, ec);
    const std::filesystem::path src =
        ec ? std::filesystem::path{} : std::filesystem::canonical(tmp_path, ec);
    const std::filesystem::path dst =
        ec ? std::filesystem::path{} : std::filesystem::weakly_canonical(target_path, ec);
    if (ec || !is_direct_child_of(src, base) || !is_direct_child_of(dst, base)) {
        return Result<bool>::failure("failed to validate .warp output paths inside '" +
                                     parent_dir.string() + "'");
    }

    std::filesystem::rename(src, dst, ec);
    if (ec) {
        return Result<bool>::failure("failed to rename temporary .warp file '" + src.string() +
                                     "' to '" + dst.string() + "': " + ec.message());
    }

    if (dir_fd >= 0) {
        (void)fsync_retry_eintr(dir_fd);
        ::close(dir_fd);
        dir_fd = -1;
    }
    return Result<bool>::success(true);
}

} // namespace

bool contains_forbidden_gguf(std::string_view name) noexcept {
    if (name.size() < 4U) {
        return false;
    }
    for (size_t i = 0; i + 4U <= name.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(name[i])) == 'g' &&
            std::tolower(static_cast<unsigned char>(name[i + 1U])) == 'g' &&
            std::tolower(static_cast<unsigned char>(name[i + 2U])) == 'u' &&
            std::tolower(static_cast<unsigned char>(name[i + 3U])) == 'f') {
            return true;
        }
    }
    return false;
}

bool is_valid_section_name(std::string_view name) noexcept {
    if (name.empty() || name.size() >= sizeof(SectionEntry::name)) {
        return false;
    }
    if (contains_forbidden_gguf(name)) {
        return false;
    }
    return std::ranges::all_of(name, [](char c) {
        const auto uc = static_cast<unsigned char>(c);
        return uc >= 0x21U && uc <= 0x7EU;
    });
}

std::string_view section_entry_name(const SectionEntry& entry) noexcept {
    const auto* const it = std::ranges::find(entry.name, '\0');
    const auto len = static_cast<size_t>(std::distance(entry.name.begin(), it));
    return {entry.name.data(), len};
}

Result<std::array<uint8_t, 32>> compute_header_sha256(const WarpHeaderBlock& block) {
    auto hasher = Sha256Hasher::create();
    if (!hasher.ok()) {
        return Result<std::array<uint8_t, 32>>::failure(std::move(hasher.error));
    }

    FileHeader canonical_header = block.file_header;
    canonical_header.header_crc32c = 0U;
    canonical_header.header_sha256.fill(0U);

    if (auto upd = hasher.value->update(
            std::as_bytes(std::span<const FileHeader, 1>(&canonical_header, 1)));
        !upd.ok()) {
        return Result<std::array<uint8_t, 32>>::failure(std::move(upd.error));
    }
    if (auto upd = hasher.value->update(std::as_bytes(std::span(block.sections))); !upd.ok()) {
        return Result<std::array<uint8_t, 32>>::failure(std::move(upd.error));
    }
    return hasher.value->finalize();
}

uint32_t compute_header_crc32c(const WarpHeaderBlock& block) noexcept {
    FileHeader canonical_header = block.file_header;
    canonical_header.header_crc32c = 0U;

    const uint32_t crc =
        crc32c(std::as_bytes(std::span<const FileHeader, 1>(&canonical_header, 1)), 0U);
    return crc32c(std::as_bytes(std::span(block.sections)), crc);
}

Result<bool> validate_warp_header(const WarpHeaderBlock& block, uint64_t actual_file_size,
                                  bool verify_merkle_sha256) {
    if (auto hdr_ok = validate_file_header(block, actual_file_size, verify_merkle_sha256);
        !hdr_ok.ok()) {
        return hdr_ok;
    }
    return validate_section_entries(block);
}

// ---- WarpFile ----

WarpFile::~WarpFile() {
    reset();
}

WarpFile::WarpFile(WarpFile&& other) noexcept
    : path_(std::move(other.path_)), buffered_fd_(other.buffered_fd_),
      direct_fd_(other.direct_fd_.exchange(kDirectFdUninit)),
      direct_pread_failed_(other.direct_pread_failed_.exchange(false)), header_(other.header_),
      sections_(std::move(other.sections_)) {
    other.buffered_fd_ = -1;
    other.header_ = FileHeader{};
}

WarpFile& WarpFile::operator=(WarpFile&& other) noexcept {
    if (this != &other) {
        reset();
        path_ = std::move(other.path_);
        buffered_fd_ = other.buffered_fd_;
        direct_fd_.store(other.direct_fd_.exchange(kDirectFdUninit));
        direct_pread_failed_.store(other.direct_pread_failed_.exchange(false));
        header_ = other.header_;
        sections_ = std::move(other.sections_);
        other.buffered_fd_ = -1;
        other.header_ = FileHeader{};
    }
    return *this;
}

void WarpFile::reset() noexcept {
    if (buffered_fd_ >= 0) {
        ::close(buffered_fd_);
        buffered_fd_ = -1;
    }
    if (const int dfd = direct_fd_.exchange(kDirectFdUninit); dfd >= 0) {
        ::close(dfd);
    }
    direct_pread_failed_.store(false);
    sections_.clear();
    header_ = FileHeader{};
}

int WarpFile::direct_fd() const noexcept {
    if (const int cached = direct_fd_.load(); cached != kDirectFdUninit) {
        return cached;
    }
    if (buffered_fd_ < 0) {
        return kDirectFdUnavailable;
    }
    // Reopen the already-validated inode via /proc/self/fd to get an independent O_DIRECT
    // open file description without a pathname TOCTOU race or heap allocation.
    const int opened = open_proc_fd(buffered_fd_, O_DIRECT);

    const int candidate = (opened >= 0) ? opened : kDirectFdUnavailable;
    int expected = kDirectFdUninit;
    if (direct_fd_.compare_exchange_strong(expected, candidate)) {
        return candidate;
    }
    if (opened >= 0) {
        ::close(opened);
    }
    return expected;
}

void WarpFile::prepare_direct_io() const noexcept {
    (void)direct_fd();
}

Result<WarpFile> WarpFile::open(const std::filesystem::path& path) {
    int raw_fd = -1;
    do {
        raw_fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    } while (raw_fd < 0 && errno == EINTR);
    if (raw_fd < 0) {
        return Result<WarpFile>::failure("failed to open .warp file '" + path.string() +
                                         "': " + std::strerror(errno));
    }
    ScopedFd fd(raw_fd);

    struct stat st{};
    if (::fstat(fd.get(), &st) != 0) {
        return Result<WarpFile>::failure("failed to stat .warp file '" + path.string() +
                                         "': " + std::strerror(errno));
    }
    if (!S_ISREG(st.st_mode)) {
        return Result<WarpFile>::failure(".warp path is not a regular file: '" + path.string() +
                                         "'");
    }
    if (std::cmp_less(st.st_size, kWarpHeaderSize)) {
        return Result<WarpFile>::failure(".warp file is smaller than 64 KiB header: '" +
                                         path.string() + "'");
    }

    WarpFile file;
    file.path_ = path;
    file.buffered_fd_ = fd.release();

    // Uninitialized on stack: read_exact_pread unconditionally fills all 65,536 bytes on success.
    WarpHeaderBlock block; // NOLINT(cppcoreguidelines-pro-type-member-init)
    if (int read_err = 0;
        !read_exact_pread(file.buffered_fd_,
                          std::as_writable_bytes(std::span<WarpHeaderBlock, 1>(&block, 1)).data(),
                          sizeof(block), 0U, read_err)) {
        return Result<WarpFile>::failure("failed to read 64 KiB header from '" + path.string() +
                                         "': " + pread_error_detail(read_err));
    }

    if (auto valid = validate_warp_header(block, static_cast<uint64_t>(st.st_size), false);
        !valid.ok()) {
        return Result<WarpFile>::failure(std::move(valid.error));
    }

    file.header_ = block.file_header;
    file.sections_.assign(block.sections.begin(),
                          block.sections.begin() + block.file_header.section_count);
    return Result<WarpFile>::success(std::move(file));
}

const SectionEntry* WarpFile::find_section(std::string_view name) const noexcept {
    for (const SectionEntry& sec : sections_) {
        if (section_entry_name(sec) == name) {
            return &sec;
        }
    }
    return nullptr;
}

std::string WarpFile::header_sha256_hex() const {
    return bytes_to_hex(std::as_bytes(std::span<const uint8_t, 32>(header_.header_sha256)));
}

Result<std::vector<std::byte>> WarpFile::read_section_bytes(std::string_view name) const {
    const SectionEntry* sec = find_section(name);
    if (sec == nullptr) {
        return Result<std::vector<std::byte>>::failure("section not found: '" + std::string(name) +
                                                       "'");
    }
    std::vector<std::byte> out(static_cast<size_t>(sec->size));
    if (int err = 0; !read_exact_pread(buffered_fd_, out.data(), sec->size, sec->offset, err)) {
        return Result<std::vector<std::byte>>::failure(
            "failed to read section '" + std::string(name) + "': " + pread_error_detail(err));
    }
    return Result<std::vector<std::byte>>::success(std::move(out));
}

Result<std::string> WarpFile::read_section_text(std::string_view name) const {
    const SectionEntry* sec = find_section(name);
    if (sec == nullptr) {
        return Result<std::string>::failure("section not found: '" + std::string(name) + "'");
    }
    if (sec->size > kMaxWarpTextSectionBytes) {
        return Result<std::string>::failure("text section '" + std::string(name) +
                                            "' exceeds maximum allowed size (64 MiB)");
    }
    std::string text(static_cast<size_t>(sec->size), '\0');
    if (int err = 0;
        !read_exact_pread(buffered_fd_, std::as_writable_bytes(std::span<char>(text)).data(),
                          sec->size, sec->offset, err)) {
        return Result<std::string>::failure("failed to read section '" + std::string(name) +
                                            "': " + pread_error_detail(err));
    }
    return Result<std::string>::success(std::move(text));
}

Result<WarpTensorIndex> WarpFile::load_tensor_index() const {
    auto text = read_section_text("tensors.index");
    if (!text.ok()) {
        return Result<WarpTensorIndex>::failure(std::move(text.error));
    }
    auto parsed = parse_tensor_index(*text.value);
    if (!parsed.ok()) {
        return Result<WarpTensorIndex>::failure(std::move(parsed.error));
    }
    if (auto valid = validate_tensor_index(*parsed.value, sections_); !valid.ok()) {
        return Result<WarpTensorIndex>::failure(std::move(valid.error));
    }
    return parsed;
}

Result<WarpReadStats> WarpFile::read_chunk_into(uint64_t file_offset, uint64_t byte_length,
                                                std::byte* dst, WarpReadMode mode) const {
    if (auto req =
            validate_read_request(buffered_fd_, header_.file_size, file_offset, byte_length, dst);
        !req.ok()) {
        return Result<WarpReadStats>::failure(std::move(req.error));
    }
    if (byte_length == 0U) {
        return Result<WarpReadStats>::success(WarpReadStats{});
    }

    DirectReadAttempt direct;
    if (mode == WarpReadMode::DirectWithFallback) {
        auto attempt = try_direct_pread_chunk(direct_fd(), direct_pread_failed_, file_offset,
                                              byte_length, dst);
        if (!attempt.ok()) {
            return Result<WarpReadStats>::failure(std::move(attempt.error));
        }
        direct = *attempt.value;
    }

    if (direct.bytes_done < byte_length) {
        if (int err = 0; !read_exact_pread(buffered_fd_, dst + direct.bytes_done,
                                           byte_length - direct.bytes_done,
                                           file_offset + direct.bytes_done, err)) {
            return Result<WarpReadStats>::failure(std::string("buffered pread failed: ") +
                                                  pread_error_detail(err));
        }
        direct.bytes_done = byte_length;
    }

    return Result<WarpReadStats>::success(WarpReadStats{
        .bytes_read = direct.bytes_done,
        .used_direct_io = direct.used_direct && !direct.fell_back,
        .fell_back_to_buffered = direct.fell_back,
    });
}

Result<WarpReadStats> WarpFile::read_range_into(uint64_t file_offset, uint64_t byte_length,
                                                std::byte* dst, size_t num_threads,
                                                WarpReadMode mode) const {
    if (auto req =
            validate_read_request(buffered_fd_, header_.file_size, file_offset, byte_length, dst);
        !req.ok()) {
        return Result<WarpReadStats>::failure(std::move(req.error));
    }
    if (byte_length == 0U) {
        return Result<WarpReadStats>::success(WarpReadStats{});
    }

    if (mode == WarpReadMode::DirectWithFallback) {
        prepare_direct_io();
    }

    if (const bool use_buffered_contiguous = (mode == WarpReadMode::BufferedOnly) ||
                                             (direct_fd() < 0) || direct_pread_failed_.load();
        use_buffered_contiguous) {
        return read_range_buffered(buffered_fd_, file_offset, byte_length, dst, num_threads,
                                   mode == WarpReadMode::DirectWithFallback);
    }

    const size_t threads = (num_threads == 0U) ? default_worker_threads(8U)
                                               : std::min<size_t>(num_threads, kMaxReadThreads);
    const uint64_t num_chunks =
        (byte_length + kDefaultDirectChunkBytes - 1ULL) / kDefaultDirectChunkBytes;
    const auto active_threads =
        static_cast<size_t>(std::min<uint64_t>(threads, std::max<uint64_t>(1ULL, num_chunks)));

    if (active_threads <= 1U && num_chunks <= 1U) {
        return read_chunk_into(file_offset, byte_length, dst, mode);
    }

    return read_range_direct_parallel(*this, file_offset, byte_length, dst, active_threads,
                                      num_chunks, mode);
}

void WarpFile::advise_dontneed(uint64_t offset, uint64_t length) const noexcept {
    if (buffered_fd_ >= 0 && length > 0U) {
        (void)::posix_fadvise(buffered_fd_, static_cast<off_t>(offset), static_cast<off_t>(length),
                              POSIX_FADV_DONTNEED);
    }
}

// ---- WarpWriter ----

WarpWriter::~WarpWriter() {
    close_and_cleanup_incomplete();
}

WarpWriter::WarpWriter(WarpWriter&& other) noexcept
    : target_path_(std::move(other.target_path_)), tmp_path_(std::move(other.tmp_path_)),
      parent_dir_(std::move(other.parent_dir_)), dir_fd_(other.dir_fd_), fd_(other.fd_),
      arch_id_(other.arch_id_), format_flags_(other.format_flags_), cursor_(other.cursor_),
      seen_align_2m_(other.seen_align_2m_), finalized_(other.finalized_),
      io_failed_(other.io_failed_), in_section_(other.in_section_),
      active_section_(other.active_section_), active_hasher_(std::move(other.active_hasher_)),
      sections_(std::move(other.sections_)) {
    other.dir_fd_ = -1;
    other.fd_ = -1;
    other.finalized_ = true;
    other.in_section_ = false;
    other.tmp_path_.clear();
}

WarpWriter& WarpWriter::operator=(WarpWriter&& other) noexcept {
    if (this != &other) {
        close_and_cleanup_incomplete();
        target_path_ = std::move(other.target_path_);
        tmp_path_ = std::move(other.tmp_path_);
        parent_dir_ = std::move(other.parent_dir_);
        dir_fd_ = other.dir_fd_;
        fd_ = other.fd_;
        arch_id_ = other.arch_id_;
        format_flags_ = other.format_flags_;
        cursor_ = other.cursor_;
        seen_align_2m_ = other.seen_align_2m_;
        finalized_ = other.finalized_;
        io_failed_ = other.io_failed_;
        in_section_ = other.in_section_;
        active_section_ = other.active_section_;
        active_hasher_ = std::move(other.active_hasher_);
        sections_ = std::move(other.sections_);
        other.dir_fd_ = -1;
        other.fd_ = -1;
        other.finalized_ = true;
        other.in_section_ = false;
        other.tmp_path_.clear();
    }
    return *this;
}

void WarpWriter::close_and_cleanup_incomplete() noexcept {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    if (dir_fd_ >= 0) {
        ::close(dir_fd_);
        dir_fd_ = -1;
    }
    if (finalized_ || tmp_path_.empty() || parent_dir_.empty()) {
        return;
    }
    try {
        std::error_code ec;
        const std::filesystem::path base = std::filesystem::canonical(parent_dir_, ec);
        if (!ec) {
            const std::filesystem::path target = std::filesystem::canonical(tmp_path_, ec);
            if (!ec) {
                const std::filesystem::path rel = target.lexically_relative(base);
                if (!rel.empty() && !rel.is_absolute() && !has_parent_traversal(rel)) {
                    std::filesystem::remove(target, ec);
                }
            }
        }
    } catch (...) {
        // Best-effort cleanup inside noexcept teardown; swallow filesystem allocation errors.
        tmp_path_.clear();
        return;
    }
    tmp_path_.clear();
}

Result<WarpWriter> WarpWriter::create(const std::filesystem::path& path, WarpArchId arch_id,
                                      uint64_t format_flags) {
    if (!is_valid_warp_arch_id(static_cast<uint32_t>(arch_id))) {
        return Result<WarpWriter>::failure("invalid WarpArchId");
    }
    if (format_flags != 0ULL) {
        return Result<WarpWriter>::failure("reserved format_flags must be 0");
    }
    auto resolved = resolve_writer_output_paths(path);
    if (!resolved.ok()) {
        return Result<WarpWriter>::failure(std::move(resolved.error));
    }
    const std::filesystem::path& parent_canon = resolved.value->parent_canon;
    const std::filesystem::path& target_path = resolved.value->target_path;

    int raw_dir_fd = -1;
    do {
        raw_dir_fd = ::open(parent_canon.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    } while (raw_dir_fd < 0 && errno == EINTR);
    if (raw_dir_fd < 0) {
        const int open_err = errno;
        return Result<WarpWriter>::failure("failed to open output directory '" +
                                           parent_canon.string() + "': " + std::strerror(open_err));
    }
    ScopedFd scoped_dir(raw_dir_fd);

    static std::atomic<uint64_t> tmp_seq{0};
    const uint64_t seq = tmp_seq.fetch_add(1U);
    const std::string tmp_name = std::format(".warpinfer.tmp.{}.{}", ::getpid(), seq);

    int fd = -1;
    do {
        fd = ::openat(scoped_dir.get(), tmp_name.c_str(),
                      O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC,
                      S_IRUSR | S_IWUSR | S_IRGRP);
    } while (fd < 0 && errno == EINTR);
    if (fd < 0) {
        const int open_err = errno;
        return Result<WarpWriter>::failure("failed to create temporary .warp file '" + tmp_name +
                                           "': " + std::strerror(open_err));
    }

    WarpWriter writer;
    writer.dir_fd_ = scoped_dir.release();
    writer.fd_ = fd;
    writer.target_path_ = target_path;
    writer.tmp_path_ = parent_canon / tmp_name;
    writer.parent_dir_ = parent_canon;
    writer.arch_id_ = arch_id;
    writer.format_flags_ = format_flags;

    if (auto pad = write_zero_bytes(fd, kWarpHeaderSize); !pad.ok()) {
        writer.io_failed_ = true;
        return Result<WarpWriter>::failure("failed to reserve 64 KiB header: " + pad.error);
    }
    writer.cursor_ = kWarpHeaderSize;
    return Result<WarpWriter>::success(std::move(writer));
}

void WarpWriter::preallocate(uint64_t total_bytes) const noexcept {
    if (fd_ < 0 || finalized_ || io_failed_ || total_bytes == 0ULL) {
        return;
    }
    if (total_bytes > static_cast<uint64_t>(std::numeric_limits<off_t>::max())) {
        return;
    }
    // Linux fallocate with FALLOC_FL_KEEP_SIZE preallocates extents without altering file size
    // and never falls back to synchronous zero-writing on unsupported filesystems.
    (void)::fallocate(fd_, FALLOC_FL_KEEP_SIZE, 0, static_cast<off_t>(total_bytes));
}

Result<bool> WarpWriter::begin_section(std::string_view name, uint32_t alignment, uint32_t flags) {
    if (fd_ < 0 || finalized_) {
        return Result<bool>::failure("WarpWriter is closed or already finalized");
    }
    if (io_failed_) {
        return Result<bool>::failure("WarpWriter encountered a previous I/O failure");
    }
    if (in_section_) {
        return Result<bool>::failure("cannot begin section while previous section is open");
    }
    if (auto valid = validate_new_section_args(sections_, name, alignment, flags, seen_align_2m_);
        !valid.ok()) {
        return valid;
    }

    uint64_t aligned_offset = 0;
    if (!checked_round_up_u64(cursor_, alignment, aligned_offset)) {
        return Result<bool>::failure("section alignment offset overflow");
    }

    auto hasher = Sha256Hasher::create();
    if (!hasher.ok()) {
        return Result<bool>::failure(std::move(hasher.error));
    }

    if (aligned_offset > cursor_) {
        if (auto pad = write_zero_bytes(fd_, aligned_offset - cursor_); !pad.ok()) {
            io_failed_ = true;
            return Result<bool>::failure("failed to zero-pad inter-section gap: " + pad.error);
        }
        cursor_ = aligned_offset;
    }

    if (alignment == kWarpAlign2M) {
        seen_align_2m_ = true;
    }

    active_section_ = SectionEntry{};
    std::memcpy(active_section_.name.data(), name.data(), name.size());
    active_section_.offset = cursor_;
    active_section_.size = 0ULL;
    active_section_.stored_size = 0ULL;
    active_section_.alignment = alignment;
    active_section_.flags = flags;
    active_hasher_ = std::move(*hasher.value);
    in_section_ = true;
    return Result<bool>::success(true);
}

Result<bool> WarpWriter::write_chunk(std::span<const std::byte> data) {
    if (fd_ < 0 || finalized_) {
        return Result<bool>::failure("WarpWriter is closed or already finalized");
    }
    if (io_failed_) {
        return Result<bool>::failure("WarpWriter encountered a previous I/O failure");
    }
    if (!in_section_) {
        return Result<bool>::failure("write_chunk called with no active section");
    }
    if (data.empty()) {
        return Result<bool>::success(true);
    }
    if (auto written = write_all_fd(fd_, data); !written.ok()) {
        io_failed_ = true;
        return written;
    }
    if (auto hashed = active_hasher_.update(data); !hashed.ok()) {
        io_failed_ = true;
        return hashed;
    }
    active_section_.size += data.size();
    cursor_ += data.size();
    return Result<bool>::success(true);
}

Result<bool> WarpWriter::write_zeros(uint64_t byte_count) {
    if (fd_ < 0 || finalized_) {
        return Result<bool>::failure("WarpWriter is closed or already finalized");
    }
    if (io_failed_) {
        return Result<bool>::failure("WarpWriter encountered a previous I/O failure");
    }
    if (!in_section_) {
        return Result<bool>::failure("write_zeros called with no active section");
    }
    static const std::array<std::byte, kZeroChunkBytes> kZeros{};
    uint64_t remaining = byte_count;
    while (remaining > 0U) {
        const auto chunk = static_cast<size_t>(std::min<uint64_t>(remaining, kZeros.size()));
        if (auto res = write_chunk(std::span<const std::byte>(kZeros.data(), chunk)); !res.ok()) {
            return res;
        }
        remaining -= chunk;
    }
    return Result<bool>::success(true);
}

Result<SectionEntry> WarpWriter::end_section() {
    if (fd_ < 0 || finalized_) {
        return Result<SectionEntry>::failure("WarpWriter is closed or already finalized");
    }
    if (io_failed_) {
        return Result<SectionEntry>::failure("WarpWriter encountered a previous I/O failure");
    }
    if (!in_section_) {
        return Result<SectionEntry>::failure("end_section called with no active section");
    }
    if (active_section_.size == 0ULL) {
        return Result<SectionEntry>::failure("section cannot be empty");
    }
    in_section_ = false;

    auto digest = active_hasher_.finalize();
    if (!digest.ok()) {
        io_failed_ = true;
        return Result<SectionEntry>::failure(std::move(digest.error));
    }
    active_section_.sha256 = *digest.value;

    uint64_t stored_size = 0;
    if (!checked_round_up_u64(active_section_.size, kWarpAlign4K, stored_size)) {
        io_failed_ = true;
        return Result<SectionEntry>::failure("section stored_size overflow");
    }
    active_section_.stored_size = stored_size;
    if (const uint64_t tail_pad = active_section_.stored_size - active_section_.size;
        tail_pad > 0ULL) {
        if (auto pad = write_zero_bytes(fd_, tail_pad); !pad.ok()) {
            io_failed_ = true;
            return Result<SectionEntry>::failure("failed to write section tail padding: " +
                                                 pad.error);
        }
        cursor_ += tail_pad;
    }

    sections_.push_back(active_section_);
    return Result<SectionEntry>::success(active_section_);
}

Result<SectionEntry> WarpWriter::write_section(std::string_view name, uint32_t alignment,
                                               std::span<const std::byte> data, uint32_t flags) {
    if (data.empty()) {
        return Result<SectionEntry>::failure("section cannot be empty");
    }
    if (auto begin = begin_section(name, alignment, flags); !begin.ok()) {
        return Result<SectionEntry>::failure(std::move(begin.error));
    }
    if (auto chunk = write_chunk(data); !chunk.ok()) {
        in_section_ = false;
        return Result<SectionEntry>::failure(std::move(chunk.error));
    }
    return end_section();
}

Result<WarpWriteSummary> WarpWriter::finalize() {
    if (fd_ < 0 || finalized_) {
        return Result<WarpWriteSummary>::failure("WarpWriter is closed or already finalized");
    }
    if (io_failed_) {
        return Result<WarpWriteSummary>::failure("WarpWriter encountered a previous I/O failure");
    }
    if (in_section_) {
        return Result<WarpWriteSummary>::failure("cannot finalize with an open section");
    }
    if (sections_.empty()) {
        return Result<WarpWriteSummary>::failure("cannot finalize .warp file with 0 sections");
    }

    WarpHeaderBlock block{};
    if (auto hdr_res =
            populate_signed_header_block(block, arch_id_, format_flags_, cursor_, sections_);
        !hdr_res.ok()) {
        return Result<WarpWriteSummary>::failure(std::move(hdr_res.error));
    }
    if (auto flush_res = flush_and_close_warp_fd(fd_, block); !flush_res.ok()) {
        io_failed_ = true;
        return Result<WarpWriteSummary>::failure(std::move(flush_res.error));
    }
    if (auto pub_res = atomic_publish_warp_file(parent_dir_, tmp_path_, target_path_, dir_fd_);
        !pub_res.ok()) {
        io_failed_ = true;
        return Result<WarpWriteSummary>::failure(std::move(pub_res.error));
    }

    finalized_ = true;
    tmp_path_.clear();

    WarpWriteSummary summary;
    summary.file_size = block.file_header.file_size;
    summary.header_crc32c = block.file_header.header_crc32c;
    summary.header_sha256 = block.file_header.header_sha256;
    summary.sections = sections_;
    return Result<WarpWriteSummary>::success(std::move(summary));
}

} // namespace warpinfer
