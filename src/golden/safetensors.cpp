#include "warpinfer/safetensors.hpp"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <nlohmann/json.hpp>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace warpinfer {

namespace {

bool parse_u64(const nlohmann::json& j, uint64_t& out) {
    if (j.is_boolean()) {
        return false;
    }
    if (j.is_number_unsigned()) {
        out = j.get<uint64_t>();
        return true;
    }
    if (j.is_number_integer()) {
        const int64_t v = j.get<int64_t>();
        if (v < 0) {
            return false;
        }
        out = static_cast<uint64_t>(v);
        return true;
    }
    return false;
}

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

} // namespace

std::optional<DType> parse_dtype(std::string_view name) noexcept {
    if (name == "F32") {
        return DType::F32;
    }
    if (name == "BF16") {
        return DType::BF16;
    }
    if (name == "F16") {
        return DType::F16;
    }
    return std::nullopt;
}

float bf16_to_f32(uint16_t bits) noexcept {
    const uint32_t f32_bits = static_cast<uint32_t>(bits) << 16U;
    return std::bit_cast<float>(f32_bits);
}

float f16_to_f32(uint16_t bits) noexcept {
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

double bf16_to_f64(uint16_t bits) noexcept {
    return static_cast<double>(bf16_to_f32(bits));
}

double f16_to_f64(uint16_t bits) noexcept {
    return static_cast<double>(f16_to_f32(bits));
}

uint64_t TensorInfo::numel() const noexcept {
    uint64_t count = 1;
    for (uint64_t dim : shape) {
        count *= dim;
    }
    return count;
}

SafetensorsFile::~SafetensorsFile() {
    reset();
}

SafetensorsFile::SafetensorsFile(SafetensorsFile&& other) noexcept
    : mapping_(other.mapping_), file_size_(other.file_size_),
      data_section_offset_(other.data_section_offset_), tensors_(std::move(other.tensors_)),
      index_(std::move(other.index_)) {
    other.mapping_ = nullptr;
    other.file_size_ = 0;
    other.data_section_offset_ = 0;
}

SafetensorsFile& SafetensorsFile::operator=(SafetensorsFile&& other) noexcept {
    if (this != &other) {
        reset();
        mapping_ = other.mapping_;
        file_size_ = other.file_size_;
        data_section_offset_ = other.data_section_offset_;
        tensors_ = std::move(other.tensors_);
        index_ = std::move(other.index_);
        other.mapping_ = nullptr;
        other.file_size_ = 0;
        other.data_section_offset_ = 0;
    }
    return *this;
}

void SafetensorsFile::reset() noexcept {
    if (mapping_ != nullptr) {
        ::munmap(const_cast<std::byte*>(mapping_), file_size_);
        mapping_ = nullptr;
        file_size_ = 0;
        data_section_offset_ = 0;
    }
}

Result<SafetensorsFile> SafetensorsFile::open(const std::filesystem::path& path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return Result<SafetensorsFile>::failure("failed to open safetensors file '" +
                                                path.string() + "': " + std::strerror(errno));
    }

    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        const int err = errno;
        ::close(fd);
        return Result<SafetensorsFile>::failure("failed to stat safetensors file '" +
                                                path.string() + "': " + std::strerror(err));
    }

    if (!S_ISREG(st.st_mode)) {
        ::close(fd);
        return Result<SafetensorsFile>::failure("safetensors path is not a regular file: '" +
                                                path.string() + "'");
    }

    if (st.st_size < 8) {
        ::close(fd);
        return Result<SafetensorsFile>::failure(
            "safetensors file is smaller than 8-byte header length: '" + path.string() + "'");
    }

    const auto fsize = static_cast<size_t>(st.st_size);
    void* mapped = ::mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    const int mmap_err = errno;
    ::close(fd);
    if (mapped == MAP_FAILED) {
        return Result<SafetensorsFile>::failure("failed to mmap safetensors file '" +
                                                path.string() + "': " + std::strerror(mmap_err));
    }

    SafetensorsFile file;
    file.mapping_ = static_cast<const std::byte*>(mapped);
    file.file_size_ = fsize;

    uint64_t header_len = 0;
    std::memcpy(&header_len, file.mapping_, sizeof(header_len));
    if (header_len == 0 || header_len > static_cast<uint64_t>(fsize - 8)) {
        return Result<SafetensorsFile>::failure("invalid safetensors header length in '" +
                                                path.string() + "'");
    }

    file.data_section_offset_ = 8U + header_len;
    const uint64_t data_section_size = static_cast<uint64_t>(fsize) - file.data_section_offset_;

    const char* header_begin = reinterpret_cast<const char*>(file.mapping_ + 8);
    const char* header_end = header_begin + header_len;
    const nlohmann::json header = nlohmann::json::parse(header_begin, header_end, nullptr, false);
    if (header.is_discarded() || !header.is_object()) {
        return Result<SafetensorsFile>::failure("malformed JSON header in safetensors file '" +
                                                path.string() + "'");
    }

    for (auto it = header.begin(); it != header.end(); ++it) {
        if (it.key() == "__metadata__") {
            continue;
        }
        const std::string& name = it.key();
        const nlohmann::json& entry = it.value();
        if (!entry.is_object()) {
            return Result<SafetensorsFile>::failure("tensor entry '" + name +
                                                    "' is not a JSON object");
        }

        const auto dtype_it = entry.find("dtype");
        const auto shape_it = entry.find("shape");
        const auto offsets_it = entry.find("data_offsets");
        if (dtype_it == entry.end() || !dtype_it->is_string() || shape_it == entry.end() ||
            !shape_it->is_array() || offsets_it == entry.end() || !offsets_it->is_array() ||
            offsets_it->size() != 2) {
            return Result<SafetensorsFile>::failure(
                "tensor entry '" + name +
                "' is missing required fields (dtype, shape, data_offsets)");
        }

        const std::optional<DType> dtype = parse_dtype(dtype_it->get_ref<const std::string&>());
        if (!dtype.has_value()) {
            return Result<SafetensorsFile>::failure("unsupported dtype '" +
                                                    dtype_it->get_ref<const std::string&>() +
                                                    "' for tensor '" + name + "'");
        }

        std::vector<uint64_t> shape;
        shape.reserve(shape_it->size());
        uint64_t elem_count = 1;
        for (const nlohmann::json& dim_json : *shape_it) {
            uint64_t dim = 0;
            if (!parse_u64(dim_json, dim)) {
                return Result<SafetensorsFile>::failure("invalid dimension in shape for tensor '" +
                                                        name + "'");
            }
            if (!checked_mul_u64(elem_count, dim, elem_count)) {
                return Result<SafetensorsFile>::failure(
                    "shape element count overflow for tensor '" + name + "'");
            }
            shape.push_back(dim);
        }

        uint64_t expected_nbytes = 0;
        if (!checked_mul_u64(elem_count, static_cast<uint64_t>(dtype_size(*dtype)),
                             expected_nbytes)) {
            return Result<SafetensorsFile>::failure("tensor byte size overflow for tensor '" +
                                                    name + "'");
        }

        uint64_t begin_off = 0;
        uint64_t end_off = 0;
        if (!parse_u64((*offsets_it)[0], begin_off) || !parse_u64((*offsets_it)[1], end_off)) {
            return Result<SafetensorsFile>::failure("invalid data_offsets for tensor '" + name +
                                                    "'");
        }
        if (begin_off > end_off || end_off > data_section_size) {
            return Result<SafetensorsFile>::failure("data_offsets out of bounds for tensor '" +
                                                    name + "'");
        }

        const uint64_t actual_nbytes = end_off - begin_off;
        if (actual_nbytes != expected_nbytes) {
            return Result<SafetensorsFile>::failure("byte length mismatch for tensor '" + name +
                                                    "'");
        }

        TensorInfo info;
        info.name = name;
        info.dtype = *dtype;
        info.shape = std::move(shape);
        info.data_offset = file.data_section_offset_ + begin_off;
        info.nbytes = actual_nbytes;

        file.tensors_.push_back(std::move(info));
    }

    std::ranges::sort(file.tensors_,
                      [](const TensorInfo& a, const TensorInfo& b) { return a.name < b.name; });
    file.index_.reserve(file.tensors_.size());
    for (size_t i = 0; i < file.tensors_.size(); ++i) {
        file.index_.emplace(file.tensors_[i].name, i);
    }

    return Result<SafetensorsFile>::success(std::move(file));
}

const TensorInfo* SafetensorsFile::find(std::string_view name) const {
    const auto it = index_.find(std::string(name));
    if (it == index_.end()) {
        return nullptr;
    }
    return &tensors_[it->second];
}

Result<std::span<const std::byte>> SafetensorsFile::tensor_bytes(std::string_view name) const {
    const TensorInfo* info = find(name);
    if (info == nullptr) {
        return Result<std::span<const std::byte>>::failure(
            "tensor not found in safetensors file: '" + std::string(name) + "'");
    }
    return Result<std::span<const std::byte>>::success(std::span<const std::byte>(
        mapping_ + info->data_offset, static_cast<size_t>(info->nbytes)));
}

Result<std::vector<float>> SafetensorsFile::read_f32(std::string_view name) const {
    const TensorInfo* info = find(name);
    if (info == nullptr) {
        return Result<std::vector<float>>::failure("tensor not found in safetensors file: '" +
                                                   std::string(name) + "'");
    }

    const uint64_t count = info->numel();
    const std::byte* src = mapping_ + info->data_offset;
    std::vector<float> out(static_cast<size_t>(count));

    switch (info->dtype) {
    case DType::F32:
        for (uint64_t i = 0; i < count; ++i) {
            uint32_t bits = 0;
            std::memcpy(&bits, src + (i * 4U), sizeof(bits));
            out[static_cast<size_t>(i)] = std::bit_cast<float>(bits);
        }
        break;
    case DType::BF16:
        for (uint64_t i = 0; i < count; ++i) {
            uint16_t bits = 0;
            std::memcpy(&bits, src + (i * 2U), sizeof(bits));
            out[static_cast<size_t>(i)] = bf16_to_f32(bits);
        }
        break;
    case DType::F16:
        for (uint64_t i = 0; i < count; ++i) {
            uint16_t bits = 0;
            std::memcpy(&bits, src + (i * 2U), sizeof(bits));
            out[static_cast<size_t>(i)] = f16_to_f32(bits);
        }
        break;
    }

    return Result<std::vector<float>>::success(std::move(out));
}

Result<std::vector<double>> SafetensorsFile::read_f64(std::string_view name) const {
    const TensorInfo* info = find(name);
    if (info == nullptr) {
        return Result<std::vector<double>>::failure("tensor not found in safetensors file: '" +
                                                    std::string(name) + "'");
    }

    const uint64_t count = info->numel();
    const std::byte* src = mapping_ + info->data_offset;
    std::vector<double> out(static_cast<size_t>(count));

    switch (info->dtype) {
    case DType::F32:
        for (uint64_t i = 0; i < count; ++i) {
            uint32_t bits = 0;
            std::memcpy(&bits, src + (i * 4U), sizeof(bits));
            out[static_cast<size_t>(i)] = static_cast<double>(std::bit_cast<float>(bits));
        }
        break;
    case DType::BF16:
        for (uint64_t i = 0; i < count; ++i) {
            uint16_t bits = 0;
            std::memcpy(&bits, src + (i * 2U), sizeof(bits));
            out[static_cast<size_t>(i)] = bf16_to_f64(bits);
        }
        break;
    case DType::F16:
        for (uint64_t i = 0; i < count; ++i) {
            uint16_t bits = 0;
            std::memcpy(&bits, src + (i * 2U), sizeof(bits));
            out[static_cast<size_t>(i)] = f16_to_f64(bits);
        }
        break;
    }

    return Result<std::vector<double>>::success(std::move(out));
}

} // namespace warpinfer
