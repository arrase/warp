#include "warpinfer/warp_format.hpp"

#include "format_internal.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <format>
#include <limits>
#include <mutex>
#include <new>
#include <sys/stat.h>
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
                const std::string detail = (err != 0) ? std::strerror(err) : "unexpected EOF";
                state.record_error("buffered pread failed: " + detail);
                return;
            }
            done += chunk;
        }
    } catch (const std::bad_alloc&) {
        state.fatal_err.store("worker out of memory");
        state.failed.store(true);
    } catch (const std::exception&) {
        state.fatal_err.store("worker threw unexpected exception");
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
            const std::string detail = (err != 0) ? std::strerror(err) : "unexpected EOF";
            return Result<WarpReadStats>::failure("buffered pread failed: " + detail);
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
        auto res = write_all_fd(fd, std::span<const std::byte>(kZeros.data(), chunk));
        if (!res.ok()) {
            return res;
        }
        remaining -= chunk;
    }
    return Result<bool>::success(true);
}

bool validate_section_name_field(const SectionEntry& entry, std::string_view& out_name) noexcept {
    size_t nul_pos = sizeof(entry.name);
    for (size_t i = 0; i < sizeof(entry.name); ++i) {
        if (entry.name[i] == '\0') {
            nul_pos = i;
            break;
        }
    }
    if (nul_pos == 0U || nul_pos == sizeof(entry.name)) {
        return false;
    }
    for (size_t i = nul_pos + 1U; i < sizeof(entry.name); ++i) {
        if (entry.name[i] != '\0') {
            return false;
        }
    }
    const std::string_view sv(entry.name, nul_pos);
    if (!is_valid_section_name(sv)) {
        return false;
    }
    out_name = sv;
    return true;
}

Result<bool> validate_file_header(const WarpHeaderBlock& block, uint64_t actual_file_size,
                                  bool verify_merkle_sha256) {
    const FileHeader& hdr = block.file_header;

    if (std::memcmp(hdr.magic, kWarpMagic.data(), kWarpMagic.size()) != 0) {
        return Result<bool>::failure("invalid .warp magic bytes");
    }
    if (hdr.version != kWarpVersion) {
        return Result<bool>::failure("unsupported .warp version: " + std::to_string(hdr.version));
    }
    if (!is_valid_warp_arch_id(hdr.arch_id)) {
        return Result<bool>::failure("invalid .warp arch_id: " + std::to_string(hdr.arch_id));
    }
    if (hdr.format_flags != 0ULL) {
        return Result<bool>::failure("non-zero reserved format_flags in FileHeader");
    }
    if (hdr.section_count == 0U || hdr.section_count > kWarpMaxSections) {
        return Result<bool>::failure("invalid section_count: " + std::to_string(hdr.section_count));
    }
    if (hdr.file_size != actual_file_size) {
        return Result<bool>::failure("FileHeader file_size (" + std::to_string(hdr.file_size) +
                                     ") does not match actual file size (" +
                                     std::to_string(actual_file_size) + ")");
    }
    if (hdr.file_size < kWarpHeaderSize || (hdr.file_size % kWarpAlign4K) != 0ULL) {
        return Result<bool>::failure("file_size must be >= 65536 and a multiple of 4096");
    }
    if (!all_bytes_zero_u64(std::as_bytes(std::span<const uint8_t>(hdr.reserved)))) {
        return Result<bool>::failure("non-zero reserved bytes in FileHeader");
    }

    const uint32_t expected_crc = compute_header_crc32c(block);
    if (hdr.header_crc32c != expected_crc) {
        return Result<bool>::failure("header_crc32c mismatch");
    }

    if (verify_merkle_sha256) {
        const auto expected_sha = compute_header_sha256(block);
        if (!expected_sha.ok()) {
            return Result<bool>::failure(expected_sha.error);
        }
        if (std::memcmp(hdr.header_sha256, expected_sha.value->data(), 32U) != 0) {
            return Result<bool>::failure("header_sha256 Merkle root mismatch");
        }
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
        return Result<std::string_view>::failure("invalid or forbidden section name at index " +
                                                 std::to_string(index));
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
        if (hdr.section_count <= 32U) {
            for (uint32_t prev = 0; prev < i; ++prev) {
                if (names[prev] == name) {
                    return Result<bool>::failure("duplicate section name: '" + std::string(name) +
                                                 "'");
                }
            }
        }
        names[i] = name;
    }

    if (hdr.section_count > 32U) {
        const auto active = std::span<std::string_view>(names.data(), hdr.section_count);
        std::ranges::sort(active);
        const auto dup = std::ranges::adjacent_find(active);
        if (dup != active.end()) {
            return Result<bool>::failure("duplicate section name: '" + std::string(*dup) + "'");
        }
    }

    // Fast 64-bit word scan over all unused slots [section_count..510].
    if (hdr.section_count < kWarpMaxSections) {
        const auto unused_slots = std::span<const SectionEntry>(
            block.sections.data() + hdr.section_count, kWarpMaxSections - hdr.section_count);
        if (!all_bytes_zero_u64(std::as_bytes(unused_slots))) {
            for (size_t i = hdr.section_count; i < kWarpMaxSections; ++i) {
                if (!all_bytes_zero_u64(
                        std::as_bytes(std::span<const SectionEntry, 1>(&block.sections[i], 1)))) {
                    return Result<bool>::failure("non-zero byte in unused SectionEntry slot " +
                                                 std::to_string(i));
                }
            }
        }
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
    const void* nul = std::memchr(entry.name, '\0', sizeof(entry.name));
    if (nul == nullptr) {
        return {entry.name, sizeof(entry.name)};
    }
    const auto len = static_cast<size_t>(static_cast<const char*>(nul) - entry.name);
    return {entry.name, len};
}

Result<std::array<uint8_t, 32>> compute_header_sha256(const WarpHeaderBlock& block) {
    auto hasher = Sha256Hasher::create();
    if (!hasher.ok()) {
        return Result<std::array<uint8_t, 32>>::failure(std::move(hasher.error));
    }

    FileHeader canonical_header = block.file_header;
    canonical_header.header_crc32c = 0U;
    std::memset(canonical_header.header_sha256, 0, sizeof(canonical_header.header_sha256));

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
    const int dfd = direct_fd_.exchange(kDirectFdUninit);
    if (dfd >= 0) {
        ::close(dfd);
    }
    direct_pread_failed_.store(false);
    sections_.clear();
    header_ = FileHeader{};
}

int WarpFile::direct_fd() const noexcept {
    const int cached = direct_fd_.load();
    if (cached != kDirectFdUninit) {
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
    if (int read_err = 0; !read_exact_pread(file.buffered_fd_, reinterpret_cast<std::byte*>(&block),
                                            sizeof(block), 0U, read_err)) {
        const std::string detail = (read_err != 0) ? std::strerror(read_err) : "unexpected EOF";
        return Result<WarpFile>::failure("failed to read 64 KiB header from '" + path.string() +
                                         "': " + detail);
    }

    auto valid = validate_warp_header(block, static_cast<uint64_t>(st.st_size), false);
    if (!valid.ok()) {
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
    int err = 0;
    if (!read_exact_pread(buffered_fd_, out.data(), sec->size, sec->offset, err)) {
        const std::string detail = (err != 0) ? std::strerror(err) : "unexpected EOF";
        return Result<std::vector<std::byte>>::failure("failed to read section '" +
                                                       std::string(name) + "': " + detail);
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
    int err = 0;
    if (!read_exact_pread(buffered_fd_, reinterpret_cast<std::byte*>(text.data()), sec->size,
                          sec->offset, err)) {
        const std::string detail = (err != 0) ? std::strerror(err) : "unexpected EOF";
        return Result<std::string>::failure("failed to read section '" + std::string(name) +
                                            "': " + detail);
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
    auto valid = validate_tensor_index(*parsed.value, sections_);
    if (!valid.ok()) {
        return Result<WarpTensorIndex>::failure(std::move(valid.error));
    }
    return parsed;
}

Result<WarpReadStats> WarpFile::read_chunk_into(uint64_t file_offset, uint64_t byte_length,
                                                std::byte* dst, WarpReadMode mode) const {
    if (buffered_fd_ < 0) {
        return Result<WarpReadStats>::failure("WarpFile is not open");
    }
    if (byte_length == 0U) {
        return Result<WarpReadStats>::success(WarpReadStats{});
    }
    if (dst == nullptr) {
        return Result<WarpReadStats>::failure("destination buffer is null");
    }
    if (file_offset > header_.file_size || byte_length > header_.file_size - file_offset) {
        return Result<WarpReadStats>::failure("read range extends past end of .warp file");
    }

    const bool inputs_aligned = ((reinterpret_cast<uintptr_t>(dst) | file_offset | byte_length) &
                                 (kWarpAlign4K - 1ULL)) == 0ULL;

    WarpReadStats stats;
    uint64_t done = 0;
    bool fell_back = false;
    bool used_direct = false;

    if (mode == WarpReadMode::DirectWithFallback) {
        const int dfd = direct_fd();
        const bool skip_cached_fail = inputs_aligned && direct_pread_failed_.load();
        if (dfd >= 0 && !skip_cached_fail) {
            while (done < byte_length) {
                const ssize_t r = ::pread(dfd, dst + done, static_cast<size_t>(byte_length - done),
                                          static_cast<off_t>(file_offset + done));
                if (r < 0) {
                    if (errno == EINTR) {
                        continue;
                    }
                    if (errno == EINVAL) {
                        if (inputs_aligned) {
                            direct_pread_failed_.store(true);
                        }
                        fell_back = true;
                        break;
                    }
                    return Result<WarpReadStats>::failure(std::string("O_DIRECT pread failed: ") +
                                                          std::strerror(errno));
                }
                if (r == 0) {
                    return Result<WarpReadStats>::failure("unexpected EOF during O_DIRECT pread");
                }
                const auto got = static_cast<uint64_t>(r);
                done += got;
                used_direct = true;
                if ((got % kWarpAlign4K) != 0ULL && done < byte_length) {
                    fell_back = true;
                    break;
                }
            }
        } else {
            fell_back = true;
        }
    }

    if (done < byte_length) {
        int err = 0;
        if (!read_exact_pread(buffered_fd_, dst + done, byte_length - done, file_offset + done,
                              err)) {
            const std::string detail = (err != 0) ? std::strerror(err) : "unexpected EOF";
            return Result<WarpReadStats>::failure("buffered pread failed: " + detail);
        }
        done = byte_length;
    }

    stats.bytes_read = done;
    stats.used_direct_io = used_direct && !fell_back;
    stats.fell_back_to_buffered = fell_back;
    return Result<WarpReadStats>::success(stats);
}

Result<WarpReadStats> WarpFile::read_range_into(uint64_t file_offset, uint64_t byte_length,
                                                std::byte* dst, size_t num_threads,
                                                WarpReadMode mode) const {
    if (buffered_fd_ < 0) {
        return Result<WarpReadStats>::failure("WarpFile is not open");
    }
    if (byte_length == 0U) {
        return Result<WarpReadStats>::success(WarpReadStats{});
    }
    if (dst == nullptr) {
        return Result<WarpReadStats>::failure("destination buffer is null");
    }
    if (file_offset > header_.file_size || byte_length > header_.file_size - file_offset) {
        return Result<WarpReadStats>::failure("read range extends past end of .warp file");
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
    const uint64_t chunk_bytes = kDefaultDirectChunkBytes;
    const uint64_t num_chunks = (byte_length + chunk_bytes - 1ULL) / chunk_bytes;
    const size_t active_threads =
        static_cast<size_t>(std::min<uint64_t>(threads, std::max<uint64_t>(1ULL, num_chunks)));

    if (active_threads <= 1U && num_chunks <= 1U) {
        return read_chunk_into(file_offset, byte_length, dst, mode);
    }

    std::atomic<uint64_t> next_chunk{0};
    std::atomic<bool> failed{false};
    std::atomic<const char*> fatal_err{nullptr};
    std::atomic<bool> any_fallback{false};
    std::atomic<bool> any_direct{false};
    std::mutex err_mu;
    std::string err_msg;

    auto worker = [&] {
        try {
            bool local_direct = false;
            bool local_fallback = false;
            for (;;) {
                if (failed.load()) {
                    break;
                }
                const uint64_t idx = next_chunk.fetch_add(1ULL);
                if (idx >= num_chunks) {
                    break;
                }
                const uint64_t rel = idx * chunk_bytes;
                const uint64_t len = std::min<uint64_t>(chunk_bytes, byte_length - rel);
                auto res = read_chunk_into(file_offset + rel, len, dst + rel, mode);
                if (!res.ok()) {
                    std::scoped_lock lock(err_mu);
                    if (err_msg.empty()) {
                        err_msg = std::move(res.error);
                    }
                    failed.store(true);
                    break;
                }
                local_direct = local_direct || res.value->used_direct_io;
                local_fallback = local_fallback || res.value->fell_back_to_buffered;
            }
            if (local_direct) {
                any_direct.store(true);
            }
            if (local_fallback) {
                any_fallback.store(true);
            }
        } catch (const std::bad_alloc&) {
            fatal_err.store("worker out of memory");
            failed.store(true);
        } catch (const std::exception&) {
            fatal_err.store("worker threw unexpected exception");
            failed.store(true);
        }
    };

    {
        std::vector<std::jthread> pool;
        pool.reserve(active_threads - 1U);
        for (size_t i = 1; i < active_threads; ++i) {
            pool.emplace_back(worker);
        }
        worker();
    }

    if (failed.load()) {
        if (const char* fatal = fatal_err.load(); fatal != nullptr && err_msg.empty()) {
            err_msg = fatal;
        }
        return Result<WarpReadStats>::failure(std::move(err_msg));
    }

    WarpReadStats stats;
    stats.bytes_read = byte_length;
    stats.fell_back_to_buffered = any_fallback.load();
    stats.used_direct_io = any_direct.load() && !stats.fell_back_to_buffered;
    return Result<WarpReadStats>::success(stats);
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
    const std::filesystem::path fname = path.filename();
    const std::string fname_str = fname.string();
    if (path.empty() || fname.empty() || fname == "." || fname == ".." ||
        fname_str.find_first_of("/\\") != std::string::npos ||
        fname_str.find('\0') != std::string::npos) {
        return Result<WarpWriter>::failure("invalid output .warp file path: '" + path.string() +
                                           "'");
    }

    const std::filesystem::path parent_raw = path.parent_path();
    if (!parent_raw.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(parent_raw, ec);
        if (ec) {
            return Result<WarpWriter>::failure("failed to create output directory '" +
                                               parent_raw.string() + "': " + ec.message());
        }
    }

    std::error_code canon_ec;
    const std::filesystem::path parent_canon = std::filesystem::canonical(
        parent_raw.empty() ? std::filesystem::path(".") : parent_raw, canon_ec);
    if (canon_ec) {
        return Result<WarpWriter>::failure("failed to resolve output directory '" +
                                           parent_raw.string() + "': " + canon_ec.message());
    }

    const std::filesystem::path target_path =
        std::filesystem::weakly_canonical(parent_canon / fname, canon_ec);
    const std::filesystem::path target_rel = target_path.lexically_relative(parent_canon);
    if (canon_ec || target_rel.empty() || target_rel.is_absolute() ||
        has_parent_traversal(target_rel) || target_path.parent_path() != parent_canon) {
        return Result<WarpWriter>::failure("output .warp path escapes target directory: '" +
                                           path.string() + "'");
    }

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

    auto pad = write_zero_bytes(fd, kWarpHeaderSize);
    if (!pad.ok()) {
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
    if (sections_.size() >= kWarpMaxSections) {
        return Result<bool>::failure("exceeded maximum 511 sections in .warp v1");
    }
    if (!is_valid_section_name(name)) {
        return Result<bool>::failure("invalid or forbidden section name: '" + std::string(name) +
                                     "'");
    }
    for (const SectionEntry& existing : sections_) {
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
    if (alignment == kWarpAlign4K && seen_align_2m_) {
        return Result<bool>::failure("ALIGN_4K section cannot follow an ALIGN_2M section");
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
        auto pad = write_zero_bytes(fd_, aligned_offset - cursor_);
        if (!pad.ok()) {
            io_failed_ = true;
            return Result<bool>::failure("failed to zero-pad inter-section gap: " + pad.error);
        }
        cursor_ = aligned_offset;
    }

    if (alignment == kWarpAlign2M) {
        seen_align_2m_ = true;
    }

    active_section_ = SectionEntry{};
    std::memcpy(active_section_.name, name.data(), name.size());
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
    auto written = write_all_fd(fd_, data);
    if (!written.ok()) {
        io_failed_ = true;
        return written;
    }
    auto hashed = active_hasher_.update(data);
    if (!hashed.ok()) {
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
        auto res = write_chunk(std::span<const std::byte>(kZeros.data(), chunk));
        if (!res.ok()) {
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
    std::memcpy(active_section_.sha256, digest.value->data(), 32U);

    uint64_t stored_size = 0;
    if (!checked_round_up_u64(active_section_.size, kWarpAlign4K, stored_size)) {
        io_failed_ = true;
        return Result<SectionEntry>::failure("section stored_size overflow");
    }
    active_section_.stored_size = stored_size;
    const uint64_t tail_pad = active_section_.stored_size - active_section_.size;
    if (tail_pad > 0ULL) {
        auto pad = write_zero_bytes(fd_, tail_pad);
        if (!pad.ok()) {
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
    auto begin = begin_section(name, alignment, flags);
    if (!begin.ok()) {
        return Result<SectionEntry>::failure(std::move(begin.error));
    }
    auto chunk = write_chunk(data);
    if (!chunk.ok()) {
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
    std::memcpy(block.file_header.magic, kWarpMagic.data(), kWarpMagic.size());
    block.file_header.version = kWarpVersion;
    block.file_header.arch_id = static_cast<uint32_t>(arch_id_);
    block.file_header.format_flags = format_flags_;
    block.file_header.section_count = static_cast<uint32_t>(sections_.size());
    block.file_header.file_size = cursor_;
    for (size_t i = 0; i < sections_.size(); ++i) {
        block.sections[i] = sections_[i];
    }

    auto header_sha = compute_header_sha256(block);
    if (!header_sha.ok()) {
        return Result<WarpWriteSummary>::failure(std::move(header_sha.error));
    }
    std::memcpy(block.file_header.header_sha256, header_sha.value->data(), 32U);
    block.file_header.header_crc32c = compute_header_crc32c(block);

    auto written =
        pwrite_all_fd(fd_, std::as_bytes(std::span<const WarpHeaderBlock, 1>(&block, 1)), 0U);
    if (!written.ok()) {
        io_failed_ = true;
        return Result<WarpWriteSummary>::failure("failed to write 64 KiB header: " + written.error);
    }

    int sync_rc = -1;
    do {
        sync_rc = ::fsync(fd_);
    } while (sync_rc != 0 && errno == EINTR);
    if (sync_rc != 0) {
        io_failed_ = true;
        return Result<WarpWriteSummary>::failure(std::string("fsync failed on .warp output: ") +
                                                 std::strerror(errno));
    }

    const int close_rc = ::close(fd_);
    fd_ = -1;
    if (close_rc != 0) {
        io_failed_ = true;
        return Result<WarpWriteSummary>::failure(std::string("close failed on .warp output: ") +
                                                 std::strerror(errno));
    }

    std::error_code ec;
    const std::filesystem::path base = std::filesystem::canonical(parent_dir_, ec);
    const std::filesystem::path src =
        ec ? std::filesystem::path{} : std::filesystem::canonical(tmp_path_, ec);
    const std::filesystem::path dst =
        ec ? std::filesystem::path{} : std::filesystem::weakly_canonical(target_path_, ec);
    const std::filesystem::path src_rel = src.lexically_relative(base);
    const std::filesystem::path dst_rel = dst.lexically_relative(base);
    if (ec || src_rel.empty() || src_rel.is_absolute() || has_parent_traversal(src_rel) ||
        src.parent_path() != base || dst_rel.empty() || dst_rel.is_absolute() ||
        has_parent_traversal(dst_rel) || dst.parent_path() != base) {
        io_failed_ = true;
        return Result<WarpWriteSummary>::failure("failed to validate .warp output paths inside '" +
                                                 parent_dir_.string() + "'");
    }

    std::filesystem::rename(src, dst, ec);
    if (ec) {
        io_failed_ = true;
        return Result<WarpWriteSummary>::failure("failed to rename temporary .warp file '" +
                                                 src.string() + "' to '" + dst.string() +
                                                 "': " + ec.message());
    }

    if (dir_fd_ >= 0) {
        int dir_sync = -1;
        do {
            dir_sync = ::fsync(dir_fd_);
        } while (dir_sync != 0 && errno == EINTR);
        (void)dir_sync;
        ::close(dir_fd_);
        dir_fd_ = -1;
    }

    finalized_ = true;
    tmp_path_.clear();

    WarpWriteSummary summary;
    summary.file_size = block.file_header.file_size;
    summary.header_crc32c = block.file_header.header_crc32c;
    summary.header_sha256 = *header_sha.value;
    summary.sections = sections_;
    return Result<WarpWriteSummary>::success(std::move(summary));
}

} // namespace warpinfer
