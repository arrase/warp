#pragma once

#include "warp/hash.hpp"
#include "warp/ple/ple_types.hpp"
#include "warp/safetensors.hpp"

#include <algorithm>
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

namespace warp {

inline constexpr std::array<char, 8> kWarpMagic = {'W', 'A', 'R', 'P', 'F', 'I', 'L', 'E'};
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
inline constexpr uint32_t kWarpMxfp8GroupSize = 32U;
inline constexpr uint64_t kWarpMxfp8ScaleTileRows = 128ULL;
inline constexpr uint64_t kWarpMxfp8ScaleTileCols = 4ULL;
inline constexpr uint8_t kWarpMxfp8ScaleUnit = 0x7FU;
inline constexpr uint8_t kWarpMxfp8ScaleNaN = 0xFFU;
inline constexpr std::string_view kWarpMxfp8ScalesDtype = "UE8M0";
inline constexpr std::string_view kWarpMxfp8ScaleLayout = "tiled_128x4";
inline constexpr uint64_t kWarpFp8MinK = 16ULL;
inline constexpr float kWarpFp8MaxVal = 448.0F;
inline constexpr std::string_view kWarpFp8ScalesDtype = "F32";
inline constexpr uint32_t kWarpNvfp4GroupSize = 16U;
inline constexpr uint64_t kWarpNvfp4MinN = 128ULL;
inline constexpr uint64_t kWarpNvfp4MinK = 64ULL;
inline constexpr uint64_t kWarpNvfp4ScaleTileRows = 128ULL;
inline constexpr uint64_t kWarpNvfp4ScaleTileCols = 4ULL;
inline constexpr uint8_t kWarpNvfp4ScaleZero = 0x00U;
inline constexpr uint8_t kWarpNvfp4ScaleMinNonZero = 0x01U;
inline constexpr uint8_t kWarpNvfp4ScaleUnit = 0x38U;
inline constexpr uint8_t kWarpNvfp4ScaleMax = 0x7EU;
inline constexpr float kWarpNvfp4MaxVal = 6.0F;
inline constexpr float kWarpNvfp4ScaleMinFloat = 1.0F / 512.0F; // 2^-9
inline constexpr float kWarpNvfp4ScaleMaxFloat = 448.0F;
inline constexpr std::string_view kWarpNvfp4ScalesDtype = "UE4M3";
inline constexpr std::string_view kWarpNvfp4ScaleLayout = "tiled_128x4";
inline constexpr std::string_view kWarpNvfp4CodesLayout = "row_k_lo_hi";
inline constexpr std::string_view kSectionVision = "vision";
inline constexpr std::string_view kSectionAudio = "audio";
inline constexpr std::string_view kSectionGemma4Unified = "gemma4_unified";
inline constexpr std::string_view kSectionPle = "ple";

enum class WarpArchId : uint8_t {
    GEMMA4_UNIFIED = 1U,   // HF model_type "gemma4_unified"
    GEMMA4 = 2U,           // HF model_type "gemma4" (MoE)
    QWEN3_5 = 3U,          // HF model_type "qwen3_5"
    QWEN4EXP = 4U,         // HF model_type "qwen4_moe"
    EMBEDDING_GEMMA2 = 5U, // HF model_type "embedding_gemma2"
};

[[nodiscard]] constexpr bool is_valid_warp_arch_id(uint32_t raw) noexcept {
    return raw >= static_cast<uint32_t>(WarpArchId::GEMMA4_UNIFIED) &&
           raw <= static_cast<uint32_t>(WarpArchId::EMBEDDING_GEMMA2);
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
        return "qwen4_moe";
    case EMBEDDING_GEMMA2:
        return "embedding_gemma2";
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
    std::ranges::replace(out, '\r', '_');
    std::ranges::replace(out, '\n', '_');
    std::ranges::replace_if(
        out,
        [](char ch) noexcept {
            const auto uc = static_cast<unsigned char>(ch);
            return uc < 0x20U || uc == 0x7FU;
        },
        '_');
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
    INT4_SYM_G32 = 0U,
    BF16 = 1U,
    F16 = 2U,
    F32 = 3U,
    MXFP8 = 4U,
    FP8 = 5U,
    NVFP4_PLANES = 6U,
    IQ4_NL_ROW = 7U,
    I64 = 8U,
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
    case MXFP8:
        return "MXFP8";
    case FP8:
        return "FP8";
    case NVFP4_PLANES:
        return "NVFP4_PLANES";
    case IQ4_NL_ROW:
        return "IQ4_NL_ROW";
    case I64:
        return "I64";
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

    // Populated for quantized tensors (INT4_SYM_G32, MXFP8, FP8, NVFP4_PLANES).
    uint64_t scales_offset = 0;
    uint64_t scales_size = 0;
    std::string scales_dtype; // "F16" (INT4), "UE8M0" (MXFP8), "F32" (FP8), "UE4M3" (NVFP4)
    std::string scale_layout; // "tile_n64_k32" (INT4) or "tiled_128x4" (MXFP8/NVFP4)
    std::string codes_layout; // "row_k_lo_hi" (INT4/NVFP4); empty for MXFP8/FP8
    uint32_t group_size = 0;
    float global_scale = 0.0F; // Finite positive for FP8 and NVFP4_PLANES; 0.0F otherwise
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

// ---- MXFP8 (VEC32_UE8M0) codec helpers (tiled_128x4 UE8M0 scales) ----

// Returns exact byte size of tiled_128x4 UE8M0 scale tensor (ceil(rows/128)*128 *
// ceil(cols/128)*4), or 0 on invalid dimensions or overflow.
[[nodiscard]] uint64_t warp_mxfp8_scale_bytes(uint64_t rows, uint64_t cols) noexcept;

// Returns byte offset of (row, k_group) inside tiled_128x4 UE8M0 scale tensor (matches
// cublaslt_mxfp8_scale_index), or 0 on invalid cols or overflow.
[[nodiscard]] size_t warp_mxfp8_scale_index(uint64_t row, uint64_t k_group, uint64_t cols) noexcept;

// Quantizes a [rows, cols] BF16 matrix into row-major E4M3 codes [rows, cols] and tiled_128x4
// UE8M0 scales (padding initialized to 0x7F, guaranteed != 0xFF). Returns false on invalid
// dimensions, buffer size mismatch, or non-finite input.
[[nodiscard]] bool quantize_mxfp8_g32_bf16_rows(std::span<const uint16_t> bf16_rows, uint64_t rows,
                                                uint64_t cols, std::span<uint8_t> codes_e4m3_out,
                                                std::span<uint8_t> scales_ue8m0_out) noexcept;

// Quantizes row range [row_begin, row_end) of a [total_rows, cols] BF16 matrix into chunked E4M3
// codes [(row_end - row_begin), cols] and its disjoint 128-row scale tile slice inside the full
// padded tiled_128x4 scales_ue8m0_out buffer. row_begin must be a multiple of 128, and row_end
// must be a multiple of 128 or equal to total_rows.
[[nodiscard]] bool quantize_mxfp8_g32_bf16_row_range(std::span<const uint16_t> bf16_rows,
                                                     uint64_t total_rows, uint64_t cols,
                                                     uint64_t row_begin, uint64_t row_end,
                                                     std::span<uint8_t> codes_e4m3_out,
                                                     std::span<uint8_t> scales_ue8m0_out) noexcept;

// ---- NVFP4_PLANES (VEC16_UE4M3) codec helpers (tiled_128x4 UE4M3 scales) ----

// Returns packed E2M1 codes byte size (rows * cols / 2), or 0 on invalid dimensions or overflow.
[[nodiscard]] uint64_t warp_nvfp4_codes_bytes(uint64_t rows, uint64_t cols) noexcept;

// Returns exact byte size of tiled_128x4 UE4M3 scale tensor
// (ceil(rows/128)*128 * ceil((cols/16)/4)*4), or 0 on invalid dimensions or overflow.
[[nodiscard]] uint64_t warp_nvfp4_scale_bytes(uint64_t rows, uint64_t cols) noexcept;

// Returns byte offset of (row, k_group) inside tiled_128x4 UE4M3 scale tensor,
// or 0 on invalid cols or overflow.
[[nodiscard]] size_t warp_nvfp4_scale_index(uint64_t row, uint64_t k_group, uint64_t cols) noexcept;

// Encodes non-negative FP32 block scale to UE4M3: 0 -> 0x00, finite positive saturated to
// [2^-9, 448.0] -> [0x01, 0x7E] using RNE (never produces 0x7F or bit 7 = 1).
[[nodiscard]] uint8_t f32_to_ue4m3_sat(float value) noexcept;

// Decodes UE4M3 byte in [0x00, 0x7E] to exact FP32; returns quiet NaN for illegal bytes (> 0x7E).
[[nodiscard]] float ue4m3_to_f32(uint8_t code) noexcept;

// Dequantizes rows [row_start, row_start + row_count) of an NVFP4_PLANES matrix to FP32.
[[nodiscard]] Result<std::vector<float>>
dequantize_nvfp4_planes_rows(std::span<const uint8_t> codes, std::span<const uint8_t> scales,
                             float global_scale, uint64_t n, uint64_t k, uint64_t row_start,
                             uint64_t row_count);

[[nodiscard]] Result<std::vector<float>> dequantize_nvfp4_planes(std::span<const uint8_t> codes,
                                                                 std::span<const uint8_t> scales,
                                                                 float global_scale, uint64_t n,
                                                                 uint64_t k);

// ---- IQ4_NL_ROW codec helpers (18 B/block: 2 B signed FP16 scale + 16 B split-16 nibbles) ----

inline constexpr std::string_view kWarpPleDiskLayout = "page_packed_56_per_4k";
inline constexpr std::string_view kWarpPleScaleMethod = "l2_refined";

// Returns exact byte length of one IQ4_NL_ROW row for row_dim (must be a positive multiple of 32),
// or 0 on invalid row_dim.
[[nodiscard]] constexpr uint64_t iq4_nl_row_bytes(uint64_t row_dim) noexcept {
    if (row_dim == 0ULL || (row_dim % ple::kPleBlockElems) != 0ULL) {
        return 0ULL;
    }
    return (row_dim / ple::kPleBlockElems) * ple::kPleBlockBytes;
}

// Quantizes [row_count, row_dim] (BF16/F16/F32) rows into row-contiguous IQ4_NL_ROW bytes
// [row_count * iq4_nl_row_bytes(row_dim)] using 2-step L2 scale refinement. Guarantees finite FP16
// scales (never NaN/Inf) and rejects non-finite source weights.
[[nodiscard]] Result<bool> quantize_iq4_nl_rows(std::span<const std::byte> src_bytes,
                                                DType src_dtype, uint64_t row_count,
                                                uint64_t row_dim, std::span<uint8_t> dst_bytes,
                                                size_t num_threads = 0U);

// Dequantizes [row_count, iq4_nl_row_bytes(row_dim)] IQ4_NL_ROW bytes to FP32.
// Rejects any non-finite (NaN/Inf) FP16 block scale.
[[nodiscard]] Result<std::vector<float>>
dequantize_iq4_nl_rows(std::span<const uint8_t> packed, uint64_t row_count, uint64_t row_dim);

// ---- High-performance Linux O_DIRECT + buffered fallback reader ----

enum class WarpReadMode : uint8_t {
    DirectWithFallback,
    BufferedOnly,
    DirectOnly,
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

    // Multi-threaded O_DIRECT (with transparent EINVAL fallback or strict DirectOnly) or buffered
    // pread into dst. For DirectWithFallback and DirectOnly, file_offset, byte_length, and dst
    // must be 4096-byte aligned; DirectOnly fails on unaligned inputs or O_DIRECT EINVAL.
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

} // namespace warp
