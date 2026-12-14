#include "warpinfer/warp_verify.hpp"

#include "format_internal.hpp"
#include "json_parse.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <format>
#include <nlohmann/json.hpp>
#include <numeric>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <thread>
#include <utility>
#include <vector>

namespace warpinfer {

namespace {

using detail::all_bytes_zero_u64;
using detail::default_worker_threads;
using detail::parse_cli_size;
using detail::parse_u64;
using detail::read_exact_pread;
using detail::ScopedFd;

constexpr size_t kVerifyChunkBytes = 4U * 1024U * 1024U;
constexpr uint64_t kMetaSchemaVersion = 1ULL;

Result<std::string> read_section_text_fd(int fd, const SectionEntry& sec) {
    std::string text(static_cast<size_t>(sec.size), '\0');
    int err = 0;
    if (!read_exact_pread(fd, reinterpret_cast<std::byte*>(text.data()), sec.size, sec.offset,
                          err)) {
        const std::string detail = (err != 0) ? std::strerror(err) : "unexpected EOF";
        return Result<std::string>::failure("failed to read section '" +
                                            std::string(section_entry_name(sec)) + "': " + detail);
    }
    return Result<std::string>::success(std::move(text));
}

Result<bool> verify_zero_range(int fd, uint64_t offset, uint64_t length, std::string_view label,
                               std::vector<std::byte>& buf) {
    const auto need = static_cast<size_t>(std::min<uint64_t>(kVerifyChunkBytes, length));
    if (buf.size() < need) {
        buf.resize(need);
    }

    uint64_t done = 0;
    while (done < length) {
        const auto chunk = static_cast<size_t>(std::min<uint64_t>(length - done, need));
        int err = 0;
        if (!read_exact_pread(fd, buf.data(), chunk, offset + done, err)) {
            const std::string detail = (err != 0) ? std::strerror(err) : "unexpected EOF";
            return Result<bool>::failure(
                std::format("failed reading {} at offset {}: {}", label, offset + done, detail));
        }
        const std::span<const std::byte> chunk_span(buf.data(), chunk);
        if (!all_bytes_zero_u64(chunk_span)) {
            for (size_t i = 0; i < chunk; ++i) {
                if (chunk_span[i] != std::byte{0}) {
                    const uint64_t bad_offset = offset + done + i;
                    const auto bad_byte = static_cast<unsigned int>(chunk_span[i]);
                    return Result<bool>::failure(
                        std::format("non-zero byte 0x{:02x} in {} at file offset {}", bad_byte,
                                    label, bad_offset));
                }
            }
        }
        done += chunk;
    }
    return Result<bool>::success(true);
}

Result<bool> verify_section_sha256(int fd, const SectionEntry& sec, std::vector<std::byte>& buf) {
    auto hasher_res = Sha256Hasher::create();
    if (!hasher_res.ok()) {
        return Result<bool>::failure(std::move(hasher_res.error));
    }
    Sha256Hasher& hasher = *hasher_res.value;

    const auto need = static_cast<size_t>(std::min<uint64_t>(kVerifyChunkBytes, sec.size));
    if (buf.size() < need) {
        buf.resize(need);
    }

    auto drop_pages = [&]() noexcept {
        (void)::posix_fadvise(fd, static_cast<off_t>(sec.offset),
                              static_cast<off_t>(sec.stored_size), POSIX_FADV_DONTNEED);
    };

    const std::string_view name = section_entry_name(sec);
    uint64_t done = 0;
    while (done < sec.size) {
        const auto chunk = static_cast<size_t>(std::min<uint64_t>(sec.size - done, need));
        int err = 0;
        if (!read_exact_pread(fd, buf.data(), chunk, sec.offset + done, err)) {
            drop_pages();
            const std::string detail = (err != 0) ? std::strerror(err) : "unexpected EOF";
            return Result<bool>::failure(
                std::format("failed reading section '{}' for SHA-256: {}", name, detail));
        }
        if (auto u = hasher.update(std::span<const std::byte>(buf.data(), chunk)); !u.ok()) {
            drop_pages();
            return u;
        }
        done += chunk;
    }

    drop_pages();

    auto digest_res = hasher.finalize();
    if (!digest_res.ok()) {
        return Result<bool>::failure(std::move(digest_res.error));
    }
    if (std::memcmp(digest_res.value->data(), sec.sha256, 32U) != 0) {
        const std::string expected_hex =
            bytes_to_hex(std::as_bytes(std::span<const uint8_t, 32>(sec.sha256)));
        const std::string actual_hex =
            bytes_to_hex(std::as_bytes(std::span<const uint8_t, 32>(*digest_res.value)));
        return Result<bool>::failure(std::format("section '{}' SHA-256 mismatch (expected {}, got "
                                                 "{})",
                                                 name, expected_hex, actual_hex));
    }
    return Result<bool>::success(true);
}

void verify_meta_section(int fd, const SectionEntry& meta_sec, std::vector<std::string>& errors) {
    auto meta_text = read_section_text_fd(fd, meta_sec);
    if (!meta_text.ok()) {
        errors.push_back(std::move(meta_text.error));
        return;
    }
    const nlohmann::json doc = nlohmann::json::parse(*meta_text.value, nullptr, false);
    if (doc.is_discarded() || !doc.is_object()) {
        errors.emplace_back("meta section is not a valid JSON object");
        return;
    }
    const auto sv_it = doc.find("schema_version");
    uint64_t sv = 0;
    if (sv_it == doc.end() || !parse_u64(*sv_it, sv) || sv != kMetaSchemaVersion) {
        errors.emplace_back("meta section schema_version must be 1");
    }
}

void verify_tensor_index_section(int fd, const SectionEntry& index_sec,
                                 std::span<const SectionEntry> active_sections,
                                 VerifyReport& report) {
    auto idx_text = read_section_text_fd(fd, index_sec);
    if (!idx_text.ok()) {
        report.errors.push_back(std::move(idx_text.error));
        return;
    }
    auto parsed = parse_tensor_index(*idx_text.value);
    if (!parsed.ok()) {
        report.errors.push_back(std::move(parsed.error));
        return;
    }
    report.tensor_count = parsed.value->tensors.size();
    if (auto valid_idx = validate_tensor_index(*parsed.value, active_sections); !valid_idx.ok()) {
        report.errors.push_back(std::move(valid_idx.error));
    }
}

void verify_meta_and_index(int fd, std::span<const SectionEntry> active_sections,
                           VerifyReport& report) {
    for (const SectionEntry& sec : active_sections) {
        const std::string_view name = section_entry_name(sec);
        if (name == "meta") {
            verify_meta_section(fd, sec, report.errors);
        } else if (name == "tensors.index") {
            verify_tensor_index_section(fd, sec, active_sections, report);
        }
    }
}

void verify_padding_and_gaps(int fd, std::span<const SectionEntry> active_sections,
                             uint64_t actual_file_size, std::vector<std::byte>& zero_buf,
                             std::vector<std::string>& errors) {
    if (!active_sections.empty() && active_sections[0].offset > kWarpHeaderSize) {
        if (auto z =
                verify_zero_range(fd, kWarpHeaderSize, active_sections[0].offset - kWarpHeaderSize,
                                  "header-to-first-section gap", zero_buf);
            !z.ok()) {
            errors.push_back(std::move(z.error));
        }
    }

    for (size_t i = 0; i < active_sections.size(); ++i) {
        const SectionEntry& sec = active_sections[i];
        const std::string_view name = section_entry_name(sec);
        const uint64_t tail_start = sec.offset + sec.size;
        const uint64_t tail_end = sec.offset + sec.stored_size;
        if (tail_end > tail_start) {
            const std::string label = std::format("section '{}' tail padding", name);
            if (auto z = verify_zero_range(fd, tail_start, tail_end - tail_start, label, zero_buf);
                !z.ok()) {
                errors.push_back(std::move(z.error));
            }
        }

        const bool has_next = (i + 1U) < active_sections.size();
        const uint64_t next_start = has_next ? active_sections[i + 1U].offset : actual_file_size;
        if (next_start > tail_end) {
            const std::string label = has_next ? std::format("inter-section gap after '{}'", name)
                                               : std::string("trailing file padding");
            if (auto z = verify_zero_range(fd, tail_end, next_start - tail_end, label, zero_buf);
                !z.ok()) {
                errors.push_back(std::move(z.error));
            }
        }
    }
}

void verify_sections_sha256(int fd, std::span<const SectionEntry> active_sections,
                            size_t num_threads, std::vector<std::byte>& reuse_buf,
                            VerifyReport& report) {
    const size_t nsec = active_sections.size();
    std::vector<size_t> work_order(nsec);
    std::iota(work_order.begin(), work_order.end(), 0U);
    std::ranges::sort(work_order, [&](size_t a, size_t b) {
        return active_sections[a].size > active_sections[b].size;
    });

    std::vector<std::string> sec_errors(nsec);
    const size_t requested = (num_threads == 0U) ? default_worker_threads(8U) : num_threads;
    const size_t active_threads = std::min<size_t>(requested, std::max<size_t>(1U, nsec));

    if (active_threads <= 1U) {
        for (size_t idx : work_order) {
            if (auto res = verify_section_sha256(fd, active_sections[idx], reuse_buf); !res.ok()) {
                sec_errors[idx] = std::move(res.error);
            }
        }
    } else {
        std::atomic<size_t> next_work{0};
        auto run_worker = [&](std::vector<std::byte>& buf) {
            for (;;) {
                const size_t pos = next_work.fetch_add(1U);
                if (pos >= nsec) {
                    return;
                }
                const size_t idx = work_order[pos];
                if (auto res = verify_section_sha256(fd, active_sections[idx], buf); !res.ok()) {
                    sec_errors[idx] = std::move(res.error);
                }
            }
        };

        {
            std::vector<std::jthread> pool;
            pool.reserve(active_threads - 1U);
            for (size_t t = 1; t < active_threads; ++t) {
                pool.emplace_back([&] {
                    std::vector<std::byte> local_buf;
                    run_worker(local_buf);
                });
            }
            run_worker(reuse_buf);
        }
    }

    for (size_t i = 0; i < nsec; ++i) {
        if (sec_errors[i].empty()) {
            report.sections[i].sha256_verified = true;
        } else {
            report.errors.push_back(std::move(sec_errors[i]));
        }
    }
}

} // namespace

std::string_view verify_cli_usage() noexcept {
    return "Usage: warp-verify <path.warp> [--quick] [--json] [--threads <T>] [--help]\n"
           "\n"
           "Options:\n"
           "  --quick          Validate 64 KiB header, Merkle root, meta, and tensors.index only\n"
           "  --json           Emit verification report as JSON\n"
           "  --threads <T>    Worker threads for section SHA-256 hashing (default: 0 = auto)\n"
           "  --help, -h       Show this help message\n";
}

VerifyCliParseResult parse_verify_cli_args(std::span<const std::string_view> args) {
    VerifyCliParseResult result;
    size_t index = 0;
    while (index < args.size()) {
        const std::string_view arg = args[index];
        ++index;
        if (arg == "--help" || arg == "-h") {
            result.options.show_help = true;
            return result;
        }
        if (arg == "--quick") {
            result.options.verify.quick = true;
            continue;
        }
        if (arg == "--json") {
            result.options.json_output = true;
            continue;
        }
        if (arg == "--threads") {
            if (index >= args.size() ||
                !parse_cli_size(args[index], result.options.verify.num_threads)) {
                result.error = "--threads requires a non-negative integer value";
                result.show_usage = true;
                return result;
            }
            ++index;
            continue;
        }
        if (arg.starts_with('-')) {
            result.error = std::format("unknown argument '{}'", arg);
            result.show_usage = true;
            return result;
        }
        if (!result.options.input_path.empty()) {
            result.error = std::format("unexpected extra positional argument '{}'", arg);
            result.show_usage = true;
            return result;
        }
        result.options.input_path = std::filesystem::path(arg);
    }

    if (result.options.input_path.empty()) {
        result.error = "missing required <path.warp> argument";
        result.show_usage = true;
        return result;
    }
    return result;
}

VerifyReport verify_warp_file(const std::filesystem::path& path, const VerifyOptions& options) {
    VerifyReport report;
    report.path = path;
    report.quick = options.quick;

    const int raw_fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (raw_fd < 0) {
        report.errors.push_back("failed to open .warp file '" + path.string() +
                                "': " + std::strerror(errno));
        return report;
    }
    const ScopedFd fd(raw_fd);

    struct stat st{};
    if (::fstat(fd.get(), &st) != 0) {
        report.errors.push_back("failed to stat .warp file '" + path.string() +
                                "': " + std::strerror(errno));
        return report;
    }
    if (!S_ISREG(st.st_mode)) {
        report.errors.push_back(".warp path is not a regular file: '" + path.string() + "'");
        return report;
    }
    if (st.st_size < 0) {
        report.errors.emplace_back("invalid negative file size reported by fstat");
        return report;
    }

    const auto actual_file_size = static_cast<uint64_t>(st.st_size);
    report.file_size = actual_file_size;
    if (actual_file_size < kWarpHeaderSize) {
        report.errors.push_back(
            std::format(".warp file size ({}) is smaller than 64 KiB header", actual_file_size));
        return report;
    }
    if ((actual_file_size % kWarpAlign4K) != 0ULL) {
        report.errors.push_back(
            std::format(".warp file size ({}) is not a multiple of 4096 bytes", actual_file_size));
        return report;
    }

    // Uninitialized on stack: read_exact_pread unconditionally fills all 65,536 bytes on success.
    WarpHeaderBlock block; // NOLINT(cppcoreguidelines-pro-type-member-init)
    int read_err = 0;
    if (!read_exact_pread(fd.get(), reinterpret_cast<std::byte*>(&block), sizeof(block), 0U,
                          read_err)) {
        const std::string detail = (read_err != 0) ? std::strerror(read_err) : "unexpected EOF";
        report.errors.push_back("failed to read 64 KiB header: " + detail);
        return report;
    }

    report.arch_id = block.file_header.arch_id;
    if (is_valid_warp_arch_id(block.file_header.arch_id)) {
        report.arch_name =
            std::string(warp_arch_name(static_cast<WarpArchId>(block.file_header.arch_id)));
    }
    report.header_crc32c = block.file_header.header_crc32c;
    report.header_sha256_hex =
        bytes_to_hex(std::as_bytes(std::span<const uint8_t, 32>(block.file_header.header_sha256)));
    report.section_count = block.file_header.section_count;

    if (auto hdr_ok = validate_warp_header(block, actual_file_size, true); !hdr_ok.ok()) {
        report.errors.push_back(std::move(hdr_ok.error));
        return report;
    }

    const std::span<const SectionEntry> active_sections(block.sections.data(),
                                                        block.file_header.section_count);
    report.sections.reserve(active_sections.size());
    for (const SectionEntry& sec : active_sections) {
        report.sections.push_back(VerifySectionReport{
            .name = std::string(section_entry_name(sec)),
            .offset = sec.offset,
            .size = sec.size,
            .stored_size = sec.stored_size,
            .alignment = sec.alignment,
            .sha256_hex = bytes_to_hex(std::as_bytes(std::span<const uint8_t, 32>(sec.sha256))),
            .sha256_verified = false,
        });
    }

    verify_meta_and_index(fd.get(), active_sections, report);

    if (!options.quick) {
        (void)::posix_fadvise(fd.get(), 0, 0, POSIX_FADV_SEQUENTIAL);
        std::vector<std::byte> io_buf;
        verify_padding_and_gaps(fd.get(), active_sections, actual_file_size, io_buf, report.errors);
        verify_sections_sha256(fd.get(), active_sections, options.num_threads, io_buf, report);
    }

    report.valid = report.errors.empty();
    return report;
}

std::string verify_report_to_json(const VerifyReport& report) {
    nlohmann::json sections_json = nlohmann::json::array();
    for (const VerifySectionReport& sec : report.sections) {
        sections_json.push_back(nlohmann::json{
            {"name", sec.name},
            {"offset", sec.offset},
            {"size", sec.size},
            {"stored_size", sec.stored_size},
            {"alignment", sec.alignment},
            {"sha256", sec.sha256_hex},
            {"sha256_verified", sec.sha256_verified},
        });
    }

    const nlohmann::json root{
        {"valid", report.valid},
        {"path", report.path.string()},
        {"file_size", report.file_size},
        {"arch_id", report.arch_id},
        {"arch_name", report.arch_name},
        {"header_crc32c", report.header_crc32c},
        {"header_sha256", report.header_sha256_hex},
        {"section_count", report.section_count},
        {"tensor_count", report.tensor_count},
        {"quick", report.quick},
        {"sections", std::move(sections_json)},
        {"errors", report.errors},
    };
    return root.dump(2);
}

std::string verify_report_to_text(const VerifyReport& report) {
    std::ostringstream oss;
    oss << (report.valid ? "PASS" : "FAIL") << " " << sanitize_log_text(report.path.string())
        << '\n';
    oss << "  file_size: " << report.file_size << " B\n";
    oss << "  arch: "
        << (report.arch_name.empty() ? std::string("unknown") : sanitize_log_text(report.arch_name))
        << " (" << report.arch_id << ")\n";
    oss << "  mode: " << (report.quick ? "quick" : "full") << '\n';
    oss << "  header_crc32c: " << std::format("0x{:08x}", report.header_crc32c) << '\n';
    oss << "  header_sha256: " << sanitize_log_text(report.header_sha256_hex) << '\n';
    oss << "  sections: " << report.section_count << ", tensors: " << report.tensor_count << '\n';

    for (const VerifySectionReport& sec : report.sections) {
        const char* sha_status = "FAILED";
        if (report.quick) {
            sha_status = "skipped";
        } else if (sec.sha256_verified) {
            sha_status = "ok";
        }
        oss << "  - " << sanitize_log_text(sec.name) << ": offset=" << sec.offset
            << " size=" << sec.size << " stored=" << sec.stored_size << " align=" << sec.alignment
            << " sha256=" << sha_status << '\n';
    }

    if (!report.errors.empty()) {
        oss << "Errors:\n";
        for (const std::string& err : report.errors) {
            oss << "  * " << sanitize_log_text(err) << '\n';
        }
    }
    return oss.str();
}

} // namespace warpinfer
