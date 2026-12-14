#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace warpinfer {

struct StringHash {
    using is_transparent = void;

    [[nodiscard]] size_t operator()(std::string_view sv) const noexcept {
        return std::hash<std::string_view>{}(sv);
    }
};

template <typename V>
using StringMap = std::unordered_map<std::string, V, StringHash, std::equal_to<>>;

template <typename T> struct Result {
    std::optional<T> value;
    std::string error;

    [[nodiscard]] bool ok() const noexcept { return value.has_value(); }
    [[nodiscard]] explicit operator bool() const noexcept { return ok(); }

    static Result<T> success(T val) { return Result<T>{std::move(val), {}}; }

    static Result<T> failure(std::string msg) { return Result<T>{std::nullopt, std::move(msg)}; }
};

enum class DType : uint8_t {
    F32,
    BF16,
    F16,
    F64,
    I64,
    I32,
    I16,
    I8,
    U64,
    U32,
    U16,
    U8,
    BOOL,
    F8_E4M3,
    F8_E5M2,
};

[[nodiscard]] constexpr size_t dtype_size(DType dtype) noexcept {
    using enum DType;
    switch (dtype) {
    case F64:
    case I64:
    case U64:
        return 8;
    case F32:
    case I32:
    case U32:
        return 4;
    case BF16:
    case F16:
    case I16:
    case U16:
        return 2;
    case I8:
    case U8:
    case BOOL:
    case F8_E4M3:
    case F8_E5M2:
        return 1;
    }
    return 0;
}

[[nodiscard]] constexpr std::string_view dtype_name(DType dtype) noexcept {
    using enum DType;
    switch (dtype) {
    case F32:
        return "F32";
    case BF16:
        return "BF16";
    case F16:
        return "F16";
    case F64:
        return "F64";
    case I64:
        return "I64";
    case I32:
        return "I32";
    case I16:
        return "I16";
    case I8:
        return "I8";
    case U64:
        return "U64";
    case U32:
        return "U32";
    case U16:
        return "U16";
    case U8:
        return "U8";
    case BOOL:
        return "BOOL";
    case F8_E4M3:
        return "F8_E4M3";
    case F8_E5M2:
        return "F8_E5M2";
    }
    return "";
}

[[nodiscard]] constexpr bool is_standard_float_dtype(DType dtype) noexcept {
    using enum DType;
    return dtype == F32 || dtype == BF16 || dtype == F16 || dtype == F64;
}

[[nodiscard]] std::optional<DType> parse_dtype(std::string_view name) noexcept;

// Portable IEEE-754 integer bit decoders/encoders (inline for hot loops, zero F16C/VEX).
[[nodiscard]] inline float bf16_to_f32(uint16_t bits) noexcept {
    const uint32_t f32_bits = static_cast<uint32_t>(bits) << 16U;
    return std::bit_cast<float>(f32_bits);
}

[[nodiscard]] inline float f16_to_f32(uint16_t bits) noexcept {
    const uint32_t raw = bits;
    const uint32_t sign = raw >> 15U;
    const uint32_t exp = (raw >> 10U) & 0x1FU;
    const uint32_t mant = raw & 0x03FFU;

    uint32_t f32_bits = 0;
    if (exp == 0U) {
        if (mant == 0U) {
            f32_bits = sign << 31U;
        } else {
            // Normalize binary16 subnormal into binary32 normal: value = mant * 2^-24.
            const auto shift = static_cast<uint32_t>(std::countl_zero(mant) - 21);
            const uint32_t f32_exp = 113U - shift;
            const uint32_t f32_mant = (mant << shift) & 0x03FFU;
            f32_bits = (sign << 31U) | (f32_exp << 23U) | (f32_mant << 13U);
        }
    } else if (exp == 0x1FU) {
        f32_bits = (sign << 31U) | 0x7F800000U | (mant << 13U);
    } else {
        const uint32_t f32_exp = exp + (127U - 15U);
        f32_bits = (sign << 31U) | (f32_exp << 23U) | (mant << 13U);
    }
    return std::bit_cast<float>(f32_bits);
}

[[nodiscard]] inline double bf16_to_f64(uint16_t bits) noexcept {
    return static_cast<double>(bf16_to_f32(bits));
}

[[nodiscard]] inline double f16_to_f64(uint16_t bits) noexcept {
    return static_cast<double>(f16_to_f32(bits));
}

[[nodiscard]] inline uint16_t f32_to_bf16(float value) noexcept {
    auto bits = std::bit_cast<uint32_t>(value);
    if ((bits & 0x7F800000U) == 0x7F800000U) {
        if ((bits & 0x007FFFFFU) != 0U) {
            return static_cast<uint16_t>((bits >> 16U) | 0x0040U);
        }
        return static_cast<uint16_t>(bits >> 16U);
    }
    const uint32_t lsb = (bits >> 16U) & 1U;
    bits += 0x7FFFU + lsb;
    return static_cast<uint16_t>(bits >> 16U);
}

struct TensorInfo {
    std::string name;
    DType dtype = DType::F32;
    std::vector<uint64_t> shape;
    uint64_t data_offset = 0; // Absolute byte offset from start of owning file.
    uint64_t nbytes = 0;

    [[nodiscard]] uint64_t numel() const noexcept;
};

class SafetensorsFile {
  public:
    SafetensorsFile() = default;
    ~SafetensorsFile();

    SafetensorsFile(const SafetensorsFile&) = delete;
    SafetensorsFile& operator=(const SafetensorsFile&) = delete;

    SafetensorsFile(SafetensorsFile&& other) noexcept;
    SafetensorsFile& operator=(SafetensorsFile&& other) noexcept;

    [[nodiscard]] static Result<SafetensorsFile> open(const std::filesystem::path& path);

    [[nodiscard]] const std::vector<TensorInfo>& tensors() const noexcept { return tensors_; }
    [[nodiscard]] const TensorInfo* find(std::string_view name) const;
    [[nodiscard]] Result<std::span<const std::byte>> tensor_bytes(std::string_view name) const;
    [[nodiscard]] Result<std::vector<float>> read_f32(std::string_view name) const;
    [[nodiscard]] Result<std::vector<double>> read_f64(std::string_view name) const;

    // Evicts interior page-aligned range via madvise(MADV_DONTNEED) + posix_fadvise(DONTNEED).
    void advise_dontneed(uint64_t offset, uint64_t length) const noexcept;
    void advise_dontneed_tensor(std::string_view name) const noexcept;
    void advise_sequential() const noexcept;

    [[nodiscard]] size_t file_size() const noexcept { return file_size_; }
    [[nodiscard]] uint64_t data_section_offset() const noexcept { return data_section_offset_; }

  private:
    void reset() noexcept;

    int fd_ = -1;
    std::byte* mapping_ = nullptr;
    size_t file_size_ = 0;
    uint64_t data_section_offset_ = 0;
    std::vector<TensorInfo> tensors_;
    StringMap<size_t> index_;
};

// Unified reader over a single .safetensors file or a sharded HF checkpoint directory
// (model.safetensors.index.json or model.safetensors).
class SafetensorsCheckpoint {
  public:
    SafetensorsCheckpoint() = default;

    SafetensorsCheckpoint(const SafetensorsCheckpoint&) = delete;
    SafetensorsCheckpoint& operator=(const SafetensorsCheckpoint&) = delete;
    SafetensorsCheckpoint(SafetensorsCheckpoint&&) noexcept = default;
    SafetensorsCheckpoint& operator=(SafetensorsCheckpoint&&) noexcept = default;

    [[nodiscard]] static Result<SafetensorsCheckpoint> open(const std::filesystem::path& path);

    [[nodiscard]] bool contains(std::string_view name) const;
    [[nodiscard]] const TensorInfo* find(std::string_view name) const;
    [[nodiscard]] Result<std::span<const std::byte>> tensor_bytes(std::string_view name) const;
    [[nodiscard]] Result<std::vector<float>> read_f32(std::string_view name) const;
    [[nodiscard]] Result<std::vector<double>> read_f64(std::string_view name) const;
    void advise_dontneed(std::string_view name) const noexcept;
    void advise_dontneed_subrange(std::string_view name, uint64_t rel_offset,
                                  uint64_t length) const noexcept;
    void advise_dontneed_range(size_t shard_index, uint64_t offset, uint64_t length) const noexcept;
    void advise_sequential() const noexcept;

    [[nodiscard]] const std::vector<std::string>& tensor_names() const noexcept {
        return tensor_names_;
    }
    [[nodiscard]] size_t shard_count() const noexcept { return shards_.size(); }
    [[nodiscard]] size_t tensor_shard_index(std::string_view name) const noexcept;
    [[nodiscard]] const std::filesystem::path& root_dir() const noexcept { return root_dir_; }

  private:
    struct Ref {
        size_t shard_index = 0;
        size_t tensor_index = 0;
    };

    [[nodiscard]] static Result<SafetensorsCheckpoint>
    open_single_file(const std::filesystem::path& canon_file);
    [[nodiscard]] static Result<SafetensorsCheckpoint>
    open_indexed_dir(const std::filesystem::path& canon_dir,
                     const std::filesystem::path& index_path);

    std::filesystem::path root_dir_;
    std::vector<SafetensorsFile> shards_;
    std::vector<std::string> tensor_names_;
    StringMap<Ref> index_;
};

} // namespace warpinfer
