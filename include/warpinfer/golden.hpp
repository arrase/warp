#pragma once

#include "warpinfer/safetensors.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace warpinfer {

// SHA-256 helpers implemented with OpenSSL EVP (lowercase 64-char hex digest).
[[nodiscard]] Result<std::string> sha256_hex(std::span<const std::byte> data);
[[nodiscard]] Result<std::string> sha256_file(const std::filesystem::path& path);

struct GoldenTensorEntry {
    std::string name;
    std::string file;
    DType dtype = DType::F32;
    std::vector<uint64_t> shape;
};

class GoldenPackage {
  public:
    GoldenPackage() = default;

    GoldenPackage(const GoldenPackage&) = delete;
    GoldenPackage& operator=(const GoldenPackage&) = delete;
    GoldenPackage(GoldenPackage&&) noexcept = default;
    GoldenPackage& operator=(GoldenPackage&&) noexcept = default;

    [[nodiscard]] static Result<GoldenPackage> open(const std::filesystem::path& dir);

    [[nodiscard]] const std::string& repo_id() const noexcept { return repo_id_; }
    [[nodiscard]] const std::string& revision() const noexcept { return revision_; }
    [[nodiscard]] const std::unordered_map<std::string, std::string>&
    files_sha256() const noexcept {
        return files_sha256_;
    }
    [[nodiscard]] const std::vector<GoldenTensorEntry>& tensors() const noexcept {
        return tensors_;
    }
    [[nodiscard]] const GoldenTensorEntry* find_tensor(std::string_view name) const;
    [[nodiscard]] Result<std::vector<float>> read_f32(std::string_view name) const;
    [[nodiscard]] Result<std::vector<double>> read_f64(std::string_view name) const;

  private:
    std::string repo_id_;
    std::string revision_;
    std::unordered_map<std::string, std::string> files_sha256_;
    std::vector<GoldenTensorEntry> tensors_;
    std::unordered_map<std::string, size_t> tensor_index_;
    std::unordered_map<std::string, SafetensorsFile> files_;
};

// Canonical comparison metrics in f64; every function fails strictly on NaN/Inf or size mismatch.
[[nodiscard]] Result<double> l2_norm(std::span<const double> x);
[[nodiscard]] Result<double> max_abs_err(std::span<const double> ref, std::span<const double> got);
[[nodiscard]] Result<double> cosine_similarity(std::span<const double> ref,
                                               std::span<const double> got);
[[nodiscard]] Result<double> rel_l2_err(std::span<const double> ref, std::span<const double> got);
[[nodiscard]] Result<double> kld(std::span<const double> ref, std::span<const double> got,
                                 std::span<const uint64_t> shape);

struct Tolerances {
    double max_abs_err = 0.0;
    double max_rel_l2_err = 0.0;
    double min_cosine_similarity = 1.0;
    std::optional<double> max_kld = std::nullopt;
};

struct CompareMetrics {
    double ref_l2_norm = 0.0;
    double got_l2_norm = 0.0;
    double max_abs_err = 0.0;
    double rel_l2_err = 0.0;
    double cosine_similarity = 0.0;
    std::optional<double> kld = std::nullopt;
};

struct CompareReport {
    CompareMetrics metrics;
    bool passed = false;
    std::string error;
};

[[nodiscard]] CompareReport compare_tensors(std::span<const double> ref,
                                            std::span<const double> got,
                                            std::span<const uint64_t> shape,
                                            const Tolerances& tolerances = Tolerances{});

} // namespace warpinfer
