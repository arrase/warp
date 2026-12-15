#include "warpinfer/warp_format.hpp"

#include "format_internal.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <format>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <system_error>
#include <unistd.h>
#include <utility>

namespace warpinfer {

namespace {

using detail::checked_round_up_u64;
using detail::ScopedFd;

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
