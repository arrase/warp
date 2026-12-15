#include "warpinfer/warp_format.hpp"

#include "format_internal.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <format>
#include <iterator>
#include <span>
#include <string>
#include <string_view>
#include <utility>

namespace warpinfer {

namespace {

using detail::all_bytes_zero_u64;
using detail::checked_round_up_u64;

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

} // namespace warpinfer
