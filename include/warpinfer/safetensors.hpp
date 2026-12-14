#pragma once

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
};

[[nodiscard]] constexpr size_t dtype_size(DType dtype) noexcept {
    using enum DType;
    switch (dtype) {
    case F32:
        return 4;
    case BF16:
    case F16:
        return 2;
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
    }
    return "";
}

[[nodiscard]] std::optional<DType> parse_dtype(std::string_view name) noexcept;

// Portable IEEE-754 integer bit decoders (no F16C/VEX intrinsics).
[[nodiscard]] float bf16_to_f32(uint16_t bits) noexcept;
[[nodiscard]] float f16_to_f32(uint16_t bits) noexcept;
[[nodiscard]] double bf16_to_f64(uint16_t bits) noexcept;
[[nodiscard]] double f16_to_f64(uint16_t bits) noexcept;

struct TensorInfo {
    std::string name;
    DType dtype = DType::F32;
    std::vector<uint64_t> shape;
    uint64_t data_offset = 0; // Absolute byte offset from start of file.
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

    [[nodiscard]] size_t file_size() const noexcept { return file_size_; }
    [[nodiscard]] uint64_t data_section_offset() const noexcept { return data_section_offset_; }

  private:
    void reset() noexcept;

    std::byte* mapping_ = nullptr;
    size_t file_size_ = 0;
    uint64_t data_section_offset_ = 0;
    std::vector<TensorInfo> tensors_;
    StringMap<size_t> index_;
};

} // namespace warpinfer
