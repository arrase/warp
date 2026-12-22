#include "warp/safetensors.hpp"

#include "format_internal.hpp"
#include "json_parse.hpp"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace warp {

namespace {

using detail::checked_mul_u64;
using detail::parse_u64;
using detail::ScopedFd;

constexpr uint64_t kMaxSafetensorsHeaderBytes = 100ULL * 1024ULL * 1024ULL;

uint64_t host_page_size() noexcept {
    static const uint64_t kPageSize = []() noexcept -> uint64_t {
        const long ps = ::sysconf(_SC_PAGESIZE);
        return (ps > 0) ? static_cast<uint64_t>(ps) : 4096ULL;
    }();
    return kPageSize;
}

bool is_path_within(const std::filesystem::path& root, const std::filesystem::path& candidate) {
    auto root_it = root.begin();
    auto cand_it = candidate.begin();
    for (; root_it != root.end(); ++root_it, ++cand_it) {
        if (cand_it == candidate.end() || *cand_it != *root_it) {
            return false;
        }
    }
    return true;
}

Result<TensorInfo> parse_tensor_entry(const std::string& name, const nlohmann::json& entry,
                                      uint64_t data_section_offset, uint64_t data_section_size) {
    if (!entry.is_object()) {
        return Result<TensorInfo>::failure("tensor entry '" + name + "' is not a JSON object");
    }

    const auto dtype_it = entry.find("dtype");
    const auto shape_it = entry.find("shape");
    const auto offsets_it = entry.find("data_offsets");
    if (dtype_it == entry.end() || !dtype_it->is_string() || shape_it == entry.end() ||
        !shape_it->is_array() || offsets_it == entry.end() || !offsets_it->is_array() ||
        offsets_it->size() != 2U) {
        return Result<TensorInfo>::failure(
            "tensor entry '" + name + "' is missing required fields (dtype, shape, data_offsets)");
    }

    const std::optional<DType> dtype = parse_dtype(dtype_it->get_ref<const std::string&>());
    if (!dtype.has_value()) {
        return Result<TensorInfo>::failure("unsupported dtype '" +
                                           dtype_it->get_ref<const std::string&>() +
                                           "' for tensor '" + name + "'");
    }

    std::vector<uint64_t> shape;
    shape.reserve(shape_it->size());
    uint64_t elem_count = 1U;
    for (const nlohmann::json& dim_json : *shape_it) {
        uint64_t dim = 0;
        if (!parse_u64(dim_json, dim)) {
            return Result<TensorInfo>::failure("invalid dimension in shape for tensor '" + name +
                                               "'");
        }
        if (!checked_mul_u64(elem_count, dim, elem_count)) {
            return Result<TensorInfo>::failure("shape element count overflow for tensor '" + name +
                                               "'");
        }
        shape.push_back(dim);
    }

    uint64_t expected_nbytes = 0;
    if (!checked_mul_u64(elem_count, static_cast<uint64_t>(dtype_size(*dtype)), expected_nbytes)) {
        return Result<TensorInfo>::failure("tensor byte size overflow for tensor '" + name + "'");
    }

    uint64_t begin_off = 0;
    uint64_t end_off = 0;
    if (!parse_u64((*offsets_it)[0], begin_off) || !parse_u64((*offsets_it)[1], end_off)) {
        return Result<TensorInfo>::failure("invalid data_offsets for tensor '" + name + "'");
    }
    if (begin_off > end_off || end_off > data_section_size) {
        return Result<TensorInfo>::failure("data_offsets out of bounds for tensor '" + name + "'");
    }

    const uint64_t actual_nbytes = end_off - begin_off;
    if (actual_nbytes != expected_nbytes) {
        return Result<TensorInfo>::failure("byte length mismatch for tensor '" + name + "'");
    }

    TensorInfo info;
    info.name = name;
    info.dtype = *dtype;
    info.shape = std::move(shape);
    info.data_offset = data_section_offset + begin_off;
    info.nbytes = actual_nbytes;
    return Result<TensorInfo>::success(std::move(info));
}

bool is_within_blobs_dir(const std::filesystem::path& parent_dir,
                         const std::filesystem::path& candidate) {
    std::error_code ec;
    const std::filesystem::path blobs_canon = std::filesystem::canonical(parent_dir / "blobs", ec);
    return !ec && std::filesystem::is_directory(blobs_canon, ec) &&
           is_path_within(blobs_canon, candidate);
}

Result<std::filesystem::path> resolve_shard_path(const std::filesystem::path& root_canon,
                                                 std::string_view rel_name) {
    if (rel_name.empty() || rel_name.find('\0') != std::string_view::npos) {
        return Result<std::filesystem::path>::failure("invalid shard filename in index");
    }
    const std::filesystem::path rel_path(rel_name);
    if (rel_path.is_absolute()) {
        return Result<std::filesystem::path>::failure("absolute shard path not allowed: '" +
                                                      std::string(rel_name) + "'");
    }
    for (const auto& part : rel_path) {
        if (part == "..") {
            return Result<std::filesystem::path>::failure("shard path escapes checkpoint dir: '" +
                                                          std::string(rel_name) + "'");
        }
    }

    std::error_code ec;
    const std::filesystem::path candidate =
        std::filesystem::weakly_canonical(root_canon / rel_path, ec);
    if (ec) {
        return Result<std::filesystem::path>::failure("failed to resolve shard path '" +
                                                      std::string(rel_name) + "': " + ec.message());
    }
    if (is_path_within(root_canon, candidate)) {
        return Result<std::filesystem::path>::success(candidate);
    }

    // Standard Hugging Face Hub cache snapshots store shard symlinks to ../../blobs/<digest>,
    // which in huggingface_hub v2+ may further symlink into the shared hub/blobs/<xx>/<digest>.
    if (root_canon.parent_path().filename() == "snapshots") {
        const std::filesystem::path repo_dir = root_canon.parent_path().parent_path();
        if (is_within_blobs_dir(repo_dir, candidate) ||
            (repo_dir.filename().string().starts_with("models--") &&
             is_within_blobs_dir(repo_dir.parent_path(), candidate))) {
            return Result<std::filesystem::path>::success(candidate);
        }
    }

    return Result<std::filesystem::path>::failure("shard path escapes checkpoint dir: '" +
                                                  std::string(rel_name) + "'");
}

} // namespace

namespace detail {

Result<std::filesystem::path> resolve_checkpoint_file(const std::filesystem::path& checkpoint_dir,
                                                      std::string_view rel_name) {
    std::error_code ec;
    const std::filesystem::path root_canon = std::filesystem::canonical(checkpoint_dir, ec);
    if (ec || !std::filesystem::is_directory(root_canon, ec)) {
        return Result<std::filesystem::path>::failure("checkpoint directory does not exist: '" +
                                                      checkpoint_dir.string() + "'");
    }
    return resolve_shard_path(root_canon, rel_name);
}

} // namespace detail

std::optional<DType> parse_dtype(std::string_view name) noexcept {
    using enum DType;
    if (name == "F32") {
        return F32;
    }
    if (name == "BF16") {
        return BF16;
    }
    if (name == "F16") {
        return F16;
    }
    if (name == "F64") {
        return F64;
    }
    if (name == "I64") {
        return I64;
    }
    if (name == "I32") {
        return I32;
    }
    if (name == "I16") {
        return I16;
    }
    if (name == "I8") {
        return I8;
    }
    if (name == "U64") {
        return U64;
    }
    if (name == "U32") {
        return U32;
    }
    if (name == "U16") {
        return U16;
    }
    if (name == "U8") {
        return U8;
    }
    if (name == "BOOL") {
        return BOOL;
    }
    if (name == "F8_E4M3") {
        return F8_E4M3;
    }
    if (name == "F8_E5M2") {
        return F8_E5M2;
    }
    return std::nullopt;
}

uint64_t TensorInfo::numel() const noexcept {
    uint64_t count = 1U;
    for (uint64_t dim : shape) {
        count *= dim;
    }
    return count;
}

SafetensorsFile::~SafetensorsFile() {
    reset();
}

SafetensorsFile::SafetensorsFile(SafetensorsFile&& other) noexcept
    : fd_(other.fd_), mapping_(other.mapping_), file_size_(other.file_size_),
      data_section_offset_(other.data_section_offset_), tensors_(std::move(other.tensors_)),
      index_(std::move(other.index_)) {
    other.fd_ = -1;
    other.mapping_ = nullptr;
    other.file_size_ = 0;
    other.data_section_offset_ = 0;
}

SafetensorsFile& SafetensorsFile::operator=(SafetensorsFile&& other) noexcept {
    if (this != &other) {
        reset();
        fd_ = other.fd_;
        mapping_ = other.mapping_;
        file_size_ = other.file_size_;
        data_section_offset_ = other.data_section_offset_;
        tensors_ = std::move(other.tensors_);
        index_ = std::move(other.index_);
        other.fd_ = -1;
        other.mapping_ = nullptr;
        other.file_size_ = 0;
        other.data_section_offset_ = 0;
    }
    return *this;
}

void SafetensorsFile::reset() noexcept {
    if (mapping_ != nullptr) {
        ::munmap(mapping_, file_size_);
        mapping_ = nullptr;
        file_size_ = 0;
        data_section_offset_ = 0;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

Result<SafetensorsFile> SafetensorsFile::open(const std::filesystem::path& path) {
    int raw_fd = -1;
    do {
        raw_fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    } while (raw_fd < 0 && errno == EINTR);
    if (raw_fd < 0) {
        return Result<SafetensorsFile>::failure("failed to open safetensors file '" +
                                                path.string() + "': " + std::strerror(errno));
    }
    ScopedFd fd(raw_fd);

    struct stat st{};
    if (::fstat(fd.get(), &st) != 0) {
        return Result<SafetensorsFile>::failure("failed to stat safetensors file '" +
                                                path.string() + "': " + std::strerror(errno));
    }

    if (!S_ISREG(st.st_mode)) {
        return Result<SafetensorsFile>::failure("safetensors path is not a regular file: '" +
                                                path.string() + "'");
    }

    if (st.st_size < 8) {
        return Result<SafetensorsFile>::failure(
            "safetensors file is smaller than 8-byte header length: '" + path.string() + "'");
    }

    const auto fsize = static_cast<size_t>(st.st_size);
    void* mapped = ::mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd.get(), 0);
    if (mapped == MAP_FAILED) {
        return Result<SafetensorsFile>::failure("failed to mmap safetensors file '" +
                                                path.string() + "': " + std::strerror(errno));
    }

    SafetensorsFile file;
    file.fd_ = fd.release();
    file.mapping_ = static_cast<std::byte*>(mapped);
    file.file_size_ = fsize;

    uint64_t header_len = 0;
    std::memcpy(&header_len, file.mapping_, sizeof(header_len));
    if (header_len == 0U || header_len > static_cast<uint64_t>(fsize - 8U)) {
        return Result<SafetensorsFile>::failure("invalid safetensors header length in '" +
                                                path.string() + "'");
    }
    if (header_len > kMaxSafetensorsHeaderBytes) {
        return Result<SafetensorsFile>::failure("safetensors header exceeds 100 MiB limit in '" +
                                                path.string() + "'");
    }

    file.data_section_offset_ = 8U + header_len;
    const uint64_t data_section_size = static_cast<uint64_t>(fsize) - file.data_section_offset_;

    std::string header_json(static_cast<size_t>(header_len), '\0');
    std::memcpy(header_json.data(), file.mapping_ + 8U, header_json.size());
    const nlohmann::json header = nlohmann::json::parse(header_json, nullptr, false);
    if (header.is_discarded() || !header.is_object()) {
        return Result<SafetensorsFile>::failure("malformed JSON header in safetensors file '" +
                                                path.string() + "'");
    }

    for (auto it = header.begin(); it != header.end(); ++it) {
        if (it.key() == "__metadata__") {
            continue;
        }
        auto parsed =
            parse_tensor_entry(it.key(), it.value(), file.data_section_offset_, data_section_size);
        if (!parsed.ok()) {
            return Result<SafetensorsFile>::failure(std::move(parsed.error));
        }
        file.tensors_.push_back(std::move(*parsed.value));
    }

    std::ranges::sort(file.tensors_,
                      [](const TensorInfo& a, const TensorInfo& b) { return a.name < b.name; });
    file.index_.reserve(file.tensors_.size());
    for (size_t i = 0; i < file.tensors_.size(); ++i) {
        file.index_.try_emplace(file.tensors_[i].name, i);
    }

    return Result<SafetensorsFile>::success(std::move(file));
}

const TensorInfo* SafetensorsFile::find(std::string_view name) const {
    const auto it = index_.find(name);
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
    if (!is_standard_float_dtype(info->dtype)) {
        return Result<std::vector<float>>::failure(
            "cannot decode non-float tensor '" + std::string(name) + "' (dtype " +
            std::string(dtype_name(info->dtype)) + ") as F32");
    }

    const uint64_t count = info->numel();
    const std::byte* src = mapping_ + info->data_offset;
    std::vector<float> out(static_cast<size_t>(count));

    switch (info->dtype) {
    case DType::F32:
        if (count > 0U) {
            std::memcpy(out.data(), src, static_cast<size_t>(count * sizeof(float)));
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
    case DType::F64:
        for (uint64_t i = 0; i < count; ++i) {
            uint64_t bits = 0;
            std::memcpy(&bits, src + (i * 8U), sizeof(bits));
            out[static_cast<size_t>(i)] = static_cast<float>(std::bit_cast<double>(bits));
        }
        break;
    default:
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
    if (!is_standard_float_dtype(info->dtype)) {
        return Result<std::vector<double>>::failure(
            "cannot decode non-float tensor '" + std::string(name) + "' (dtype " +
            std::string(dtype_name(info->dtype)) + ") as F64");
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
    case DType::F64:
        if (count > 0U) {
            std::memcpy(out.data(), src, static_cast<size_t>(count * sizeof(double)));
        }
        break;
    default:
        break;
    }

    return Result<std::vector<double>>::success(std::move(out));
}

void SafetensorsFile::advise_dontneed(uint64_t offset, uint64_t length) const noexcept {
    if (mapping_ == nullptr || length == 0U || offset >= file_size_) {
        return;
    }
    const uint64_t page_size = host_page_size();
    const uint64_t clamped_len =
        std::min<uint64_t>(length, static_cast<uint64_t>(file_size_) - offset);
    const uint64_t clamped_end = offset + clamped_len;

    // Advise only interior whole pages so adjacent tensors sharing boundary pages are not zapped.
    const uint64_t start_page = ((offset + page_size - 1ULL) / page_size) * page_size;
    const uint64_t end_page = (clamped_end / page_size) * page_size;
    if (end_page <= start_page) {
        return;
    }
    const uint64_t drop_len = end_page - start_page;
    (void)::madvise(mapping_ + start_page, static_cast<size_t>(drop_len), MADV_DONTNEED);
    if (fd_ >= 0) {
        (void)::posix_fadvise(fd_, static_cast<off_t>(start_page), static_cast<off_t>(drop_len),
                              POSIX_FADV_DONTNEED);
    }
}

void SafetensorsFile::advise_dontneed_tensor(std::string_view name) const noexcept {
    const TensorInfo* info = find(name);
    if (info != nullptr) {
        advise_dontneed(info->data_offset, info->nbytes);
    }
}

void SafetensorsFile::advise_sequential() const noexcept {
    if (mapping_ != nullptr && file_size_ > 0U) {
        (void)::madvise(mapping_, file_size_, MADV_SEQUENTIAL);
    }
    if (fd_ >= 0) {
        (void)::posix_fadvise(fd_, 0, 0, POSIX_FADV_SEQUENTIAL);
    }
}

Result<SafetensorsCheckpoint>
SafetensorsCheckpoint::open_single_file(const std::filesystem::path& canon_file) {
    auto sf = SafetensorsFile::open(canon_file);
    if (!sf.ok()) {
        return Result<SafetensorsCheckpoint>::failure(std::move(sf.error));
    }
    SafetensorsCheckpoint ckpt;
    ckpt.root_dir_ = canon_file.parent_path();
    ckpt.shards_.push_back(std::move(*sf.value));
    const auto& tensors = ckpt.shards_[0].tensors();
    ckpt.tensor_names_.reserve(tensors.size());
    ckpt.index_.reserve(tensors.size());
    for (size_t i = 0; i < tensors.size(); ++i) {
        ckpt.tensor_names_.push_back(tensors[i].name);
        ckpt.index_.try_emplace(tensors[i].name, Ref{.shard_index = 0, .tensor_index = i});
    }
    return Result<SafetensorsCheckpoint>::success(std::move(ckpt));
}

Result<SafetensorsCheckpoint>
SafetensorsCheckpoint::open_indexed_dir(const std::filesystem::path& canon_dir,
                                        const std::filesystem::path& index_path) {
    std::ifstream stream(index_path, std::ios::binary);
    if (!stream.is_open()) {
        return Result<SafetensorsCheckpoint>::failure("failed to open '" + index_path.string() +
                                                      "'");
    }
    const nlohmann::json doc = nlohmann::json::parse(stream, nullptr, false);
    if (doc.is_discarded() || !doc.is_object()) {
        return Result<SafetensorsCheckpoint>::failure("malformed JSON in '" + index_path.string() +
                                                      "'");
    }
    const auto wm_it = doc.find("weight_map");
    if (wm_it == doc.end() || !wm_it->is_object() || wm_it->empty()) {
        return Result<SafetensorsCheckpoint>::failure("missing or empty weight_map in '" +
                                                      index_path.string() + "'");
    }

    SafetensorsCheckpoint ckpt;
    ckpt.root_dir_ = canon_dir;
    StringMap<size_t> shard_indices;
    ckpt.index_.reserve(wm_it->size());
    ckpt.tensor_names_.reserve(wm_it->size());

    for (auto it = wm_it->begin(); it != wm_it->end(); ++it) {
        if (!it.value().is_string()) {
            return Result<SafetensorsCheckpoint>::failure("non-string shard filename for tensor '" +
                                                          it.key() + "'");
        }
        const auto& shard_name = it.value().get_ref<const std::string&>();
        auto shard_it = shard_indices.find(shard_name);
        if (shard_it == shard_indices.end()) {
            auto resolved = resolve_shard_path(canon_dir, shard_name);
            if (!resolved.ok()) {
                return Result<SafetensorsCheckpoint>::failure(std::move(resolved.error));
            }
            auto opened = SafetensorsFile::open(*resolved.value);
            if (!opened.ok()) {
                return Result<SafetensorsCheckpoint>::failure(std::move(opened.error));
            }
            const size_t new_idx = ckpt.shards_.size();
            ckpt.shards_.push_back(std::move(*opened.value));
            shard_it = shard_indices.try_emplace(shard_name, new_idx).first;
        }

        const size_t s_idx = shard_it->second;
        const SafetensorsFile& shard = ckpt.shards_[s_idx];
        const TensorInfo* info = shard.find(it.key());
        if (info == nullptr) {
            return Result<SafetensorsCheckpoint>::failure(
                "tensor '" + it.key() + "' missing from shard '" + shard_name + "'");
        }
        const auto t_idx = static_cast<size_t>(info - shard.tensors().data());
        ckpt.tensor_names_.push_back(it.key());
        ckpt.index_.try_emplace(it.key(), Ref{.shard_index = s_idx, .tensor_index = t_idx});
    }

    std::ranges::sort(ckpt.tensor_names_);
    return Result<SafetensorsCheckpoint>::success(std::move(ckpt));
}

Result<SafetensorsCheckpoint> SafetensorsCheckpoint::open(const std::filesystem::path& path) {
    std::error_code ec;
    const std::filesystem::path canon = std::filesystem::canonical(path, ec);
    if (ec) {
        return Result<SafetensorsCheckpoint>::failure("checkpoint path does not exist: '" +
                                                      path.string() + "'");
    }

    if (std::filesystem::is_regular_file(canon, ec)) {
        return open_single_file(canon);
    }

    if (!std::filesystem::is_directory(canon, ec)) {
        return Result<SafetensorsCheckpoint>::failure(
            "checkpoint path is neither a regular file nor a directory: '" + path.string() + "'");
    }

    if (const std::filesystem::path index_path = canon / "model.safetensors.index.json";
        std::filesystem::is_regular_file(index_path, ec)) {
        return open_indexed_dir(canon, index_path);
    }

    if (const std::filesystem::path single_model = canon / "model.safetensors";
        std::filesystem::is_regular_file(single_model, ec)) {
        return open_single_file(single_model);
    }

    std::vector<std::filesystem::path> found_files;
    ec.clear();
    std::filesystem::directory_iterator dir_it(canon, ec);
    if (ec) {
        return Result<SafetensorsCheckpoint>::failure("failed to list checkpoint directory '" +
                                                      canon.string() + "': " + ec.message());
    }
    for (const auto& entry : dir_it) {
        std::error_code entry_ec;
        if (entry.is_regular_file(entry_ec) && !entry_ec &&
            entry.path().extension() == ".safetensors") {
            found_files.push_back(entry.path());
        }
    }
    if (found_files.size() == 1U) {
        return open_single_file(found_files[0]);
    }
    return Result<SafetensorsCheckpoint>::failure(
        "no model.safetensors.index.json or unambiguous .safetensors file in '" + canon.string() +
        "'");
}

bool SafetensorsCheckpoint::contains(std::string_view name) const {
    return index_.contains(name);
}

const TensorInfo* SafetensorsCheckpoint::find(std::string_view name) const {
    const auto it = index_.find(name);
    if (it == index_.end()) {
        return nullptr;
    }
    return &shards_[it->second.shard_index].tensors()[it->second.tensor_index];
}

Result<std::span<const std::byte>>
SafetensorsCheckpoint::tensor_bytes(std::string_view name) const {
    const auto it = index_.find(name);
    if (it == index_.end()) {
        return Result<std::span<const std::byte>>::failure("tensor not found in checkpoint: '" +
                                                           std::string(name) + "'");
    }
    return shards_[it->second.shard_index].tensor_bytes(name);
}

Result<std::vector<float>> SafetensorsCheckpoint::read_f32(std::string_view name) const {
    const auto it = index_.find(name);
    if (it == index_.end()) {
        return Result<std::vector<float>>::failure("tensor not found in checkpoint: '" +
                                                   std::string(name) + "'");
    }
    return shards_[it->second.shard_index].read_f32(name);
}

Result<std::vector<double>> SafetensorsCheckpoint::read_f64(std::string_view name) const {
    const auto it = index_.find(name);
    if (it == index_.end()) {
        return Result<std::vector<double>>::failure("tensor not found in checkpoint: '" +
                                                    std::string(name) + "'");
    }
    return shards_[it->second.shard_index].read_f64(name);
}

void SafetensorsCheckpoint::advise_dontneed(std::string_view name) const noexcept {
    const auto it = index_.find(name);
    if (it != index_.end()) {
        shards_[it->second.shard_index].advise_dontneed_tensor(name);
    }
}

void SafetensorsCheckpoint::advise_dontneed_subrange(std::string_view name, uint64_t rel_offset,
                                                     uint64_t length) const noexcept {
    const auto it = index_.find(name);
    if (it == index_.end()) {
        return;
    }
    const SafetensorsFile& shard = shards_[it->second.shard_index];
    const TensorInfo& info = shard.tensors()[it->second.tensor_index];
    if (rel_offset >= info.nbytes) {
        return;
    }
    const uint64_t clamped = std::min<uint64_t>(length, info.nbytes - rel_offset);
    shard.advise_dontneed(info.data_offset + rel_offset, clamped);
}

void SafetensorsCheckpoint::advise_dontneed_range(size_t shard_index, uint64_t offset,
                                                  uint64_t length) const noexcept {
    if (shard_index < shards_.size()) {
        shards_[shard_index].advise_dontneed(offset, length);
    }
}

void SafetensorsCheckpoint::advise_sequential() const noexcept {
    for (const SafetensorsFile& shard : shards_) {
        shard.advise_sequential();
    }
}

size_t SafetensorsCheckpoint::tensor_shard_index(std::string_view name) const noexcept {
    const auto it = index_.find(name);
    if (it == index_.end()) {
        return 0U;
    }
    return it->second.shard_index;
}

} // namespace warp
