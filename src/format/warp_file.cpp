#include "warp/warp_format.hpp"

#include "format_internal.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <mutex>
#include <new>
#include <span>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace warp {

namespace {

using detail::default_worker_threads;
using detail::kMaxWarpTextSectionBytes;
using detail::open_proc_fd;
using detail::read_exact_pread;
using detail::ScopedFd;

constexpr uint64_t kDefaultDirectChunkBytes = 8ULL * 1024ULL * 1024ULL;
constexpr uint64_t kBufferedSliceChunkBytes = 1ULL * 1024ULL * 1024ULL;
constexpr size_t kMaxReadThreads = 64U;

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

Result<WarpReadStats> read_chunk_direct_only(int dfd, std::atomic<bool>& direct_pread_failed,
                                             uint64_t file_offset, uint64_t byte_length,
                                             std::byte* dst) {
    if (!is_direct_aligned(dst, file_offset, byte_length)) {
        return Result<WarpReadStats>::failure(
            "DirectOnly O_DIRECT read requires 4096-byte aligned buffer, offset, and length");
    }
    if (dfd < 0) {
        return Result<WarpReadStats>::failure("DirectOnly O_DIRECT file descriptor unavailable");
    }

    uint64_t bytes_done = 0;
    while (bytes_done < byte_length) {
        const ssize_t r =
            pread_retry_eintr(dfd, dst + bytes_done, static_cast<size_t>(byte_length - bytes_done),
                              file_offset + bytes_done);
        if (r == 0) {
            return Result<WarpReadStats>::failure("unexpected EOF during O_DIRECT pread");
        }
        if (r < 0) {
            const int err = errno;
            if (err == EINVAL) {
                direct_pread_failed.store(true);
            }
            return Result<WarpReadStats>::failure(
                std::string("DirectOnly O_DIRECT pread failed: ") + std::strerror(err));
        }
        const auto got = static_cast<uint64_t>(r);
        bytes_done += got;
        if ((got % kWarpAlign4K) != 0ULL && bytes_done < byte_length) {
            return Result<WarpReadStats>::failure(
                "DirectOnly O_DIRECT pread returned unaligned partial read");
        }
    }

    return Result<WarpReadStats>::success(WarpReadStats{
        .bytes_read = bytes_done,
        .used_direct_io = true,
        .fell_back_to_buffered = false,
    });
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

} // namespace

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

    if (mode == WarpReadMode::DirectOnly) {
        return read_chunk_direct_only(direct_fd(), direct_pread_failed_, file_offset, byte_length,
                                      dst);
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

    if (mode == WarpReadMode::DirectOnly) {
        if (!is_direct_aligned(dst, file_offset, byte_length)) {
            return Result<WarpReadStats>::failure(
                "DirectOnly O_DIRECT read requires 4096-byte aligned buffer, offset, and length");
        }
        prepare_direct_io();
        if (direct_fd() < 0) {
            return Result<WarpReadStats>::failure(
                "DirectOnly O_DIRECT file descriptor unavailable");
        }
    } else {
        if (mode == WarpReadMode::DirectWithFallback) {
            prepare_direct_io();
        }
        if (const bool use_buffered_contiguous = (mode == WarpReadMode::BufferedOnly) ||
                                                 (direct_fd() < 0) || direct_pread_failed_.load();
            use_buffered_contiguous) {
            return read_range_buffered(buffered_fd_, file_offset, byte_length, dst, num_threads,
                                       mode == WarpReadMode::DirectWithFallback);
        }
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

} // namespace warp
