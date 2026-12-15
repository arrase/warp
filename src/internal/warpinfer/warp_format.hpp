#pragma once

#include "warpinfer/hash.hpp"
#include "warpinfer/safetensors.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace warpinfer {

inline constexpr std::array<char, 8> kWarpMagic = {'W', 'A', 'R', 'P', 'I', 'N', 'F', 'R'};
inline constexpr uint32_t kWarpVersion = 1U;
inline constexpr uint64_t kWarpHeaderSize = 65536ULL;
inline constexpr size_t kWarpMaxSections = 511U;
inline constexpr uint32_t kWarpAlign4K = 4096U;
inline constexpr uint32_t kWarpAlign2M = 2097152U;
inline constexpr uint64_t kWarpPlaneAlign = 256ULL;
inline constexpr uint32_t kWarpInt4GroupSize = 32U;
inline constexpr uint32_t kWarpInt4ScaleTileN = 64U;
inline constexpr std::string_view kWarpInt4ScalesDtype = "F16";
inline constexpr std::string_view kWarpInt4ScaleLayout = "tile_n64_k32";
inline constexpr std::string_view kWarpInt4CodesLayout = "row_k_lo_hi";

enum class WarpArchId : uint8_t {
    GEMMA4_UNIFIED = 1U, // HF model_type "gemma4_unified"
    GEMMA4 = 2U,         // HF model_type "gemma4" (MoE)
    QWEN3_5 = 3U,        // HF model_type "qwen3_5" (verify on download, Phase 10)
    QWEN4EXP = 4U,       // HF model_type "qwen4exp" (verify on download, Phase 21)
    // Note: embeddinggemma-2 currently loads via Safetensors; its HF model_type will be
    // re-added here if the Phase 20 .warp v1 packaging design note is adopted.
};

[[nodiscard]] constexpr bool is_valid_warp_arch_id(uint32_t raw) noexcept {
    return raw >= static_cast<uint32_t>(WarpArchId::GEMMA4_UNIFIED) &&
           raw <= static_cast<uint32_t>(WarpArchId::QWEN4EXP);
}

[[nodiscard]] constexpr std::string_view warp_arch_name(WarpArchId arch) noexcept {
    using enum WarpArchId;
    switch (arch) {
    case GEMMA4_UNIFIED:
        return "gemma4_unified";
    case GEMMA4:
        return "gemma4";
    case QWEN3_5:
        return "qwen3_5";
    case QWEN4EXP:
        return "qwen4exp";
    }
    return "";
}

[[nodiscard]] constexpr uint64_t round_up_u64(uint64_t value, uint64_t alignment) noexcept {
    if (alignment <= 1ULL) {
        return value;
    }
    return ((value + alignment - 1ULL) / alignment) * alignment;
}

struct FileHeader {
    std::array<char, 8> magic;
    uint32_t version;
    uint32_t arch_id;
    uint64_t format_flags;
    uint32_t section_count;
    uint32_t header_crc32c;
    uint64_t file_size;
    std::array<uint8_t, 32> header_sha256;
    std::array<uint8_t, 56> reserved;
};

struct SectionEntry {
    std::array<char, 48> name;
    uint64_t offset;
    uint64_t size;
    uint64_t stored_size;
    uint32_t alignment;
    uint32_t flags;
    std::array<uint8_t, 32> sha256;
    std::array<uint8_t, 16> reserved;
};

struct WarpHeaderBlock {
    FileHeader file_header;
    std::array<SectionEntry, kWarpMaxSections> sections;
};

static_assert(std::is_trivially_copyable_v<FileHeader>);
static_assert(std::is_trivially_copyable_v<SectionEntry>);
static_assert(std::is_trivially_copyable_v<WarpHeaderBlock>);
static_assert(sizeof(FileHeader) == 128U);
static_assert(sizeof(SectionEntry) == 128U);
static_assert(sizeof(WarpHeaderBlock) == kWarpHeaderSize);
static_assert(offsetof(FileHeader, magic) == 0U);
static_assert(offsetof(FileHeader, version) == 8U);
static_assert(offsetof(FileHeader, arch_id) == 12U);
static_assert(offsetof(FileHeader, format_flags) == 16U);
static_assert(offsetof(FileHeader, section_count) == 24U);
static_assert(offsetof(FileHeader, header_crc32c) == 28U);
static_assert(offsetof(FileHeader, file_size) == 32U);
static_assert(offsetof(FileHeader, header_sha256) == 40U);
static_assert(offsetof(FileHeader, reserved) == 72U);
static_assert(offsetof(SectionEntry, name) == 0U);
static_assert(offsetof(SectionEntry, offset) == 48U);
static_assert(offsetof(SectionEntry, size) == 56U);
static_assert(offsetof(SectionEntry, stored_size) == 64U);
static_assert(offsetof(SectionEntry, alignment) == 72U);
static_assert(offsetof(SectionEntry, flags) == 76U);
static_assert(offsetof(SectionEntry, sha256) == 80U);
static_assert(offsetof(SectionEntry, reserved) == 112U);
static_assert(offsetof(WarpHeaderBlock, sections) == 128U);

[[nodiscard]] std::string_view section_entry_name(const SectionEntry& entry) noexcept;
[[nodiscard]] bool is_valid_section_name(std::string_view name) noexcept;
[[nodiscard]] bool contains_forbidden_gguf(std::string_view name) noexcept;

// Replaces CR/LF and ASCII control characters so CLI/text output cannot forge log lines.
[[nodiscard]] inline std::string sanitize_log_text(std::string_view input) {
    std::string out(input);
    for (char& ch : out) {
        const auto uc = static_cast<unsigned char>(ch);
        if (ch == '\n' || ch == '\r' || uc < 0x20U || uc == 0x7FU) {
            ch = '_';
        }
    }
    return out;
}

// Computes header_sha256 (with header_crc32c=0 and header_sha256=0) and header_crc32c (with
// header_crc32c=0, after header_sha256 is populated).
[[nodiscard]] Result<std::array<uint8_t, 32>> compute_header_sha256(const WarpHeaderBlock& block);
[[nodiscard]] uint32_t compute_header_crc32c(const WarpHeaderBlock& block) noexcept;

// Validates all structural invariants of a 64 KiB WarpHeaderBlock against actual_file_size.
// When verify_merkle_sha256 is false (fast open() path), skips SHA-256 and checks CRC32C + bounds.
[[nodiscard]] Result<bool> validate_warp_header(const WarpHeaderBlock& block,
                                                uint64_t actual_file_size,
                                                bool verify_merkle_sha256 = false);

// ---- tensors.index schema (lazy-loaded; never parsed during file open) ----

enum class WarpCodec : uint8_t {
    INT4_SYM_G32,
    BF16,
    F16,
    F32,
};

[[nodiscard]] constexpr std::string_view warp_codec_name(WarpCodec codec) noexcept {
    using enum WarpCodec;
    switch (codec) {
    case INT4_SYM_G32:
        return "INT4_SYM_G32";
    case BF16:
        return "BF16";
    case F16:
        return "F16";
    case F32:
        return "F32";
    }
    return "";
}

[[nodiscard]] std::optional<WarpCodec> parse_warp_codec(std::string_view name) noexcept;

struct WarpFusedSlice {
    std::string name;
    uint64_t rows = 0;
};

struct WarpTensorDesc {
    std::string name;
    std::string section;
    WarpCodec codec = WarpCodec::BF16;
    std::vector<uint64_t> shape;
    uint64_t data_offset = 0;
    uint64_t data_size = 0;

    std::vector<WarpFusedSlice> fused_slices;

    // Populated for INT4_SYM_G32 tensors.
    uint64_t scales_offset = 0;
    uint64_t scales_size = 0;
    std::string scales_dtype; // "F16"
    std::string scale_layout; // "tile_n64_k32"
    std::string codes_layout; // "row_k_lo_hi": codes [N, K/2], byte[b] = nib(2b) | nib(2b+1) << 4
    uint32_t group_size = 0;
};

struct WarpTensorIndex {
    uint32_t schema_version = 1U;
    std::vector<WarpTensorDesc> tensors;

    [[nodiscard]] const WarpTensorDesc* find(std::string_view name) const noexcept;
};

[[nodiscard]] std::string serialize_tensor_index(const WarpTensorIndex& index);
[[nodiscard]] Result<WarpTensorIndex> parse_tensor_index(std::string_view json_text);
[[nodiscard]] Result<bool> validate_tensor_index(const WarpTensorIndex& index,
                                                 std::span<const SectionEntry> sections);

// ---- INT4_SYM_G32 SoA codec helpers (tile_n64_k32 F16 scales) ----

[[nodiscard]] constexpr uint64_t int4_sym_g32_codes_bytes(uint64_t n, uint64_t k) noexcept {
    return n * (k / 2ULL);
}

[[nodiscard]] constexpr uint64_t int4_sym_g32_scales_bytes(uint64_t n, uint64_t k) noexcept {
    return n * (k / kWarpInt4GroupSize) * sizeof(uint16_t);
}

[[nodiscard]] constexpr size_t int4_sym_g32_scale_index(uint64_t row, uint64_t kb,
                                                        uint64_t k_groups) noexcept {
    return static_cast<size_t>(((row / kWarpInt4ScaleTileN) * k_groups + kb) * kWarpInt4ScaleTileN +
                               (row % kWarpInt4ScaleTileN));
}

// Quantizes a [N, K] matrix (BF16/F16/F32 source bytes) into INT4_SYM_G32 SoA codes [N, K/2]
// and tile_n64_k32 F16 scales [N/64, K/32, 64] using QAT d0 + 1-step least-squares refinement.
// N must be a positive multiple of 64, K must be a positive multiple of 32.
[[nodiscard]] Result<bool> quantize_qat_int4_sym_g32(std::span<const std::byte> src_bytes,
                                                     DType src_dtype, uint64_t n, uint64_t k,
                                                     std::span<uint8_t> codes_out,
                                                     std::span<uint16_t> scales_out,
                                                     size_t num_threads = 0);

// Dequantizes rows [row_start, row_start + row_count) of an INT4_SYM_G32 matrix to FP32.
[[nodiscard]] Result<std::vector<float>>
dequantize_int4_sym_g32_rows(std::span<const uint8_t> codes, std::span<const uint16_t> scales,
                             uint64_t n, uint64_t k, uint64_t row_start, uint64_t row_count);

[[nodiscard]] Result<std::vector<float>> dequantize_int4_sym_g32(std::span<const uint8_t> codes,
                                                                 std::span<const uint16_t> scales,
                                                                 uint64_t n, uint64_t k);

// ---- High-performance Linux O_DIRECT + buffered fallback reader ----

enum class WarpReadMode : uint8_t {
    DirectWithFallback,
    BufferedOnly,
};

struct WarpReadStats {
    uint64_t bytes_read = 0;
    bool used_direct_io = false;
    bool fell_back_to_buffered = false;
};

class WarpFile {
  public:
    WarpFile() = default;
    ~WarpFile();

    WarpFile(const WarpFile&) = delete;
    WarpFile& operator=(const WarpFile&) = delete;
    WarpFile(WarpFile&& other) noexcept;
    WarpFile& operator=(WarpFile&& other) noexcept;

    // Fast open (<0.1 ms): validates 64 KiB header, CRC32C, file_size, and section bounds only.
    // Never scans payloads or parses tensors.index.
    [[nodiscard]] static Result<WarpFile> open(const std::filesystem::path& path);

    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }
    [[nodiscard]] const FileHeader& header() const noexcept { return header_; }
    [[nodiscard]] std::span<const SectionEntry> sections() const noexcept { return sections_; }
    [[nodiscard]] const SectionEntry* find_section(std::string_view name) const noexcept;
    [[nodiscard]] uint64_t file_size() const noexcept { return header_.file_size; }
    [[nodiscard]] std::string header_sha256_hex() const;

    // Reads logical payload bytes [offset, offset + size) of a named section via buffered pread.
    [[nodiscard]] Result<std::vector<std::byte>> read_section_bytes(std::string_view name) const;
    [[nodiscard]] Result<std::string> read_section_text(std::string_view name) const;
    [[nodiscard]] Result<WarpTensorIndex> load_tensor_index() const;

    // Multi-threaded O_DIRECT (with transparent EINVAL fallback) or buffered pread into dst.
    // For DirectWithFallback, file_offset, byte_length, and dst must be 4096-byte aligned.
    [[nodiscard]] Result<WarpReadStats>
    read_range_into(uint64_t file_offset, uint64_t byte_length, std::byte* dst,
                    size_t num_threads = 0,
                    WarpReadMode mode = WarpReadMode::DirectWithFallback) const;

    // Single-chunk direct/fallback read (used by streaming workers with pre-allocated slots).
    [[nodiscard]] Result<WarpReadStats>
    read_chunk_into(uint64_t file_offset, uint64_t byte_length, std::byte* dst,
                    WarpReadMode mode = WarpReadMode::DirectWithFallback) const;

    // Evicts [offset, offset + length) from Linux page cache via posix_fadvise(POSIX_FADV_DONTNEED).
    void advise_dontneed(uint64_t offset, uint64_t length) const noexcept;

    // Initializes the O_DIRECT file descriptor once (call before spawning concurrent readers).
    void prepare_direct_io() const noexcept;

    [[nodiscard]] int buffered_fd() const noexcept { return buffered_fd_; }

  private:
    static constexpr int kDirectFdUninit = -2;
    static constexpr int kDirectFdUnavailable = -1;

    void reset() noexcept;
    [[nodiscard]] int direct_fd() const noexcept;

    std::filesystem::path path_;
    int buffered_fd_ = -1;
    mutable std::atomic<int> direct_fd_{kDirectFdUninit};
    mutable std::atomic<bool> direct_pread_failed_{false};
    FileHeader header_{};
    std::vector<SectionEntry> sections_;
};

// ---- Streaming .warp v1 writer ----

struct WarpWriteSummary {
    uint64_t file_size = 0;
    uint32_t header_crc32c = 0;
    std::array<uint8_t, 32> header_sha256{};
    std::vector<SectionEntry> sections;
};

class WarpWriter {
  public:
    WarpWriter() = default;
    ~WarpWriter();

    WarpWriter(const WarpWriter&) = delete;
    WarpWriter& operator=(const WarpWriter&) = delete;
    WarpWriter(WarpWriter&& other) noexcept;
    WarpWriter& operator=(WarpWriter&& other) noexcept;

    [[nodiscard]] static Result<WarpWriter> create(const std::filesystem::path& path,
                                                   WarpArchId arch_id, uint64_t format_flags = 0U);

    void preallocate(uint64_t total_bytes) const noexcept;

    [[nodiscard]] Result<bool> begin_section(std::string_view name, uint32_t alignment,
                                             uint32_t flags = 0U);
    [[nodiscard]] Result<bool> write_chunk(std::span<const std::byte> data);
    [[nodiscard]] Result<bool> write_zeros(uint64_t byte_count);
    [[nodiscard]] Result<SectionEntry> end_section();

    [[nodiscard]] Result<SectionEntry> write_section(std::string_view name, uint32_t alignment,
                                                     std::span<const std::byte> data,
                                                     uint32_t flags = 0U);

    [[nodiscard]] Result<WarpWriteSummary> finalize();

  private:
    void close_and_cleanup_incomplete() noexcept;

    std::filesystem::path target_path_;
    std::filesystem::path tmp_path_;
    std::filesystem::path parent_dir_;
    int dir_fd_ = -1;
    int fd_ = -1;
    WarpArchId arch_id_ = WarpArchId::GEMMA4_UNIFIED;
    uint64_t format_flags_ = 0U;
    uint64_t cursor_ = 0;
    bool seen_align_2m_ = false;
    bool finalized_ = false;
    bool io_failed_ = false;

    bool in_section_ = false;
    SectionEntry active_section_{};
    Sha256Hasher active_hasher_;
    std::vector<SectionEntry> sections_;
};

} // namespace warpinfer
