#include "golden.hpp"

#include "json_parse.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <nlohmann/json.hpp>
#include <sstream>
#include <unordered_set>

namespace warp {

namespace {

using detail::parse_u64;
using StringSet = std::unordered_set<std::string, StringHash, std::equal_to<>>;

constexpr int kGoldenSchemaVersion = 1;
constexpr double kMaxPositiveLogprobTol = 1e-6;

bool is_golden_dtype(DType dtype) noexcept {
    using enum DType;
    return dtype == F32 || dtype == F64 || dtype == BF16 || dtype == F16 || dtype == I32 ||
           dtype == U8;
}

Result<uint64_t> checked_shape_numel(std::span<const uint64_t> shape) {
    uint64_t total = 1;
    for (uint64_t dim : shape) {
        if (dim != 0 && total > std::numeric_limits<uint64_t>::max() / dim) {
            return Result<uint64_t>::failure("shape element count overflow");
        }
        total *= dim;
    }
    return Result<uint64_t>::success(total);
}

Result<std::filesystem::path> resolve_package_file(const std::filesystem::path& root_canon,
                                                   const std::string& rel_name) {
    if (rel_name.empty()) {
        return Result<std::filesystem::path>::failure("empty filename in manifest");
    }
    const std::filesystem::path rel_path(rel_name);
    if (rel_path.is_absolute()) {
        return Result<std::filesystem::path>::failure("absolute path not allowed in manifest: '" +
                                                      rel_name + "'");
    }

    std::error_code ec;
    const std::filesystem::path candidate =
        std::filesystem::weakly_canonical(root_canon / rel_path, ec);
    if (ec) {
        return Result<std::filesystem::path>::failure("failed to resolve path '" + rel_name +
                                                      "': " + ec.message());
    }

    auto root_it = root_canon.begin();
    auto cand_it = candidate.begin();
    for (; root_it != root_canon.end(); ++root_it, ++cand_it) {
        if (cand_it == candidate.end() || *cand_it != *root_it) {
            return Result<std::filesystem::path>::failure(
                "manifest file path escapes package directory: '" + rel_name + "'");
        }
    }
    return Result<std::filesystem::path>::success(candidate);
}

bool all_finite(std::span<const double> values) noexcept {
    return std::ranges::all_of(values, [](double v) { return std::isfinite(v); });
}

Result<double> cosine_from_norms(std::span<const double> ref, std::span<const double> got,
                                 double nr, double ng) {
    // Fast-path exact elementwise equality to avoid 1-ULP rounding below 1.0.
    if (std::equal(ref.begin(), ref.end(), got.begin())) {
        return Result<double>::success(1.0);
    }
    if (nr == 0.0 || ng == 0.0) {
        return Result<double>::success(0.0);
    }

    double dot = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        dot += (ref[i] / nr) * (got[i] / ng);
    }
    if (!std::isfinite(dot)) {
        return Result<double>::failure("cosine_similarity produced non-finite value");
    }
    return Result<double>::success(std::clamp(dot, -1.0, 1.0));
}

Result<double> rel_l2_from_norms(std::span<const double> ref, std::span<const double> got,
                                 double nr, double ng) {
    if (nr == 0.0) {
        if (ng == 0.0) {
            return Result<double>::success(0.0);
        }
        return Result<double>::failure("rel_l2_err undefined: ||ref||_2 == 0 while ||got||_2 > 0");
    }

    double max_diff = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double diff = std::abs(got[i] - ref[i]);
        if (!std::isfinite(diff)) {
            return Result<double>::failure("rel_l2_err difference overflowed to non-finite value");
        }
        max_diff = std::max(max_diff, diff);
    }
    if (max_diff == 0.0) {
        return Result<double>::success(0.0);
    }

    double sum_sq = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double scaled = (got[i] - ref[i]) / max_diff;
        sum_sq += scaled * scaled;
    }
    const double diff_norm = max_diff * std::sqrt(sum_sq);
    const double rel = diff_norm / nr;
    if (!std::isfinite(rel)) {
        return Result<double>::failure("rel_l2_err produced non-finite value");
    }
    return Result<double>::success(rel);
}

} // namespace

namespace {

struct VerifiedManifestFiles {
    StringMap<std::string> hashes;
    StringMap<std::filesystem::path> paths;
};

Result<nlohmann::json> load_manifest_json(const std::filesystem::path& root_canon) {
    const std::filesystem::path manifest_path = root_canon / "manifest.json";
    std::ifstream manifest_stream(manifest_path, std::ios::binary);
    if (!manifest_stream.is_open()) {
        return Result<nlohmann::json>::failure("missing manifest.json in '" + root_canon.string() +
                                               "'");
    }
    const nlohmann::json manifest = nlohmann::json::parse(manifest_stream, nullptr, false);
    if (manifest.is_discarded() || !manifest.is_object()) {
        return Result<nlohmann::json>::failure("malformed manifest.json in '" +
                                               root_canon.string() + "'");
    }
    return Result<nlohmann::json>::success(manifest);
}

Result<VerifiedManifestFiles> verify_manifest_files(const std::filesystem::path& root_canon,
                                                    const nlohmann::json& hashes_obj) {
    VerifiedManifestFiles verified;
    for (auto it = hashes_obj.begin(); it != hashes_obj.end(); ++it) {
        if (!it.value().is_string()) {
            return Result<VerifiedManifestFiles>::failure("invalid SHA-256 value for '" + it.key() +
                                                          "'");
        }
        const auto& expected_hex = it.value().get_ref<const std::string&>();
        if (!is_valid_sha256_hex(expected_hex)) {
            return Result<VerifiedManifestFiles>::failure("SHA-256 digest for '" + it.key() +
                                                          "' must be 64 lowercase hex characters");
        }

        auto resolved = resolve_package_file(root_canon, it.key());
        if (!resolved.ok()) {
            return Result<VerifiedManifestFiles>::failure(resolved.error);
        }

        auto actual_hash = sha256_file(*resolved.value);
        if (!actual_hash.ok()) {
            return Result<VerifiedManifestFiles>::failure(actual_hash.error);
        }
        if (*actual_hash.value != expected_hex) {
            return Result<VerifiedManifestFiles>::failure("SHA-256 mismatch for '" + it.key() +
                                                          "': expected " + expected_hex + ", got " +
                                                          *actual_hash.value);
        }

        verified.hashes.try_emplace(it.key(), expected_hex);
        verified.paths.try_emplace(it.key(), std::move(*resolved.value));
    }
    return Result<VerifiedManifestFiles>::success(std::move(verified));
}

Result<std::vector<uint64_t>> parse_shape_array(const nlohmann::json& shape_json,
                                                const std::string& name) {
    std::vector<uint64_t> shape;
    shape.reserve(shape_json.size());
    for (const nlohmann::json& dim_json : shape_json) {
        uint64_t dim = 0;
        if (!parse_u64(dim_json, dim)) {
            return Result<std::vector<uint64_t>>::failure("invalid shape dimension for tensor '" +
                                                          name + "'");
        }
        shape.push_back(dim);
    }
    return Result<std::vector<uint64_t>>::success(std::move(shape));
}

Result<GoldenTensorEntry> verify_tensor_in_file(const SafetensorsFile& sf, const std::string& name,
                                                const std::string& rel_file, DType dtype,
                                                std::vector<uint64_t> shape) {
    const TensorInfo* info = sf.find(name);
    if (info == nullptr) {
        std::string msg = "tensor '";
        msg.append(name);
        msg.append("' missing from safetensors file '");
        msg.append(rel_file);
        msg.push_back('\'');
        return Result<GoldenTensorEntry>::failure(std::move(msg));
    }
    if (info->dtype != dtype) {
        return Result<GoldenTensorEntry>::failure("dtype mismatch for tensor '" + name +
                                                  "': manifest=" + std::string(dtype_name(dtype)) +
                                                  ", file=" + std::string(dtype_name(info->dtype)));
    }
    if (info->shape != shape) {
        return Result<GoldenTensorEntry>::failure("shape mismatch for tensor '" + name +
                                                  "' between manifest and safetensors file");
    }
    return Result<GoldenTensorEntry>::success(GoldenTensorEntry{
        .name = name,
        .file = rel_file,
        .dtype = dtype,
        .shape = std::move(shape),
    });
}

Result<GoldenTensorEntry> parse_manifest_tensor_entry(const nlohmann::json& entry,
                                                      const StringMap<std::filesystem::path>& paths,
                                                      StringSet& seen_names,
                                                      StringMap<SafetensorsFile>& open_files) {
    if (!entry.is_object()) {
        return Result<GoldenTensorEntry>::failure("manifest tensors entry is not an object");
    }

    const auto name_it = entry.find("name");
    const auto file_it = entry.find("file");
    const auto dtype_it = entry.find("dtype");
    const auto shape_it = entry.find("shape");
    if (name_it == entry.end() || !name_it->is_string() ||
        name_it->get_ref<const std::string&>().empty() || file_it == entry.end() ||
        !file_it->is_string() || dtype_it == entry.end() || !dtype_it->is_string() ||
        shape_it == entry.end() || !shape_it->is_array()) {
        return Result<GoldenTensorEntry>::failure(
            "manifest tensors entry has missing or invalid fields");
    }

    const auto& name = name_it->get_ref<const std::string&>();
    if (!seen_names.insert(name).second) {
        return Result<GoldenTensorEntry>::failure("duplicate tensor in manifest: '" + name + "'");
    }

    const auto& rel_file = file_it->get_ref<const std::string&>();
    const auto path_it = paths.find(rel_file);
    if (path_it == paths.end()) {
        std::string msg = "tensor '";
        msg.append(name);
        msg.append("' references file absent from files_sha256: '");
        msg.append(rel_file);
        msg.push_back('\'');
        return Result<GoldenTensorEntry>::failure(std::move(msg));
    }

    const std::optional<DType> dtype = parse_dtype(dtype_it->get_ref<const std::string&>());
    if (!dtype.has_value() || !is_golden_dtype(*dtype)) {
        return Result<GoldenTensorEntry>::failure("unsupported dtype '" +
                                                  dtype_it->get_ref<const std::string&>() +
                                                  "' for tensor '" + name + "'");
    }

    auto shape_res = parse_shape_array(*shape_it, name);
    if (!shape_res.ok()) {
        return Result<GoldenTensorEntry>::failure(std::move(shape_res.error));
    }

    if (!open_files.contains(rel_file)) {
        auto sf = SafetensorsFile::open(path_it->second);
        if (!sf.ok()) {
            return Result<GoldenTensorEntry>::failure(sf.error);
        }
        open_files.try_emplace(rel_file, std::move(*sf.value));
    }

    return verify_tensor_in_file(open_files.at(rel_file), name, rel_file, *dtype,
                                 std::move(*shape_res.value));
}

} // namespace

Result<GoldenPackage> GoldenPackage::open(const std::filesystem::path& dir) {
    std::error_code ec;
    const std::filesystem::path root_canon = std::filesystem::canonical(dir, ec);
    if (ec || !std::filesystem::is_directory(root_canon, ec)) {
        return Result<GoldenPackage>::failure("golden package directory does not exist: '" +
                                              dir.string() + "'");
    }

    auto manifest_res = load_manifest_json(root_canon);
    if (!manifest_res.ok()) {
        return Result<GoldenPackage>::failure(std::move(manifest_res.error));
    }
    const nlohmann::json& manifest = *manifest_res.value;

    if (const auto sv_it = manifest.find("schema_version");
        sv_it == manifest.end() || sv_it->is_boolean() || !sv_it->is_number_integer() ||
        sv_it->get<int64_t>() != kGoldenSchemaVersion) {
        return Result<GoldenPackage>::failure("manifest schema_version must be 1");
    }

    const auto repo_it = manifest.find("repo_id");
    if (repo_it == manifest.end() || !repo_it->is_string() ||
        repo_it->get_ref<const std::string&>().empty()) {
        return Result<GoldenPackage>::failure("manifest repo_id must be a non-empty string");
    }

    const auto rev_it = manifest.find("revision");
    if (rev_it == manifest.end() || !rev_it->is_string() ||
        rev_it->get_ref<const std::string&>().empty()) {
        return Result<GoldenPackage>::failure("manifest revision must be a non-empty string");
    }

    const auto hashes_it = manifest.find("files_sha256");
    if (hashes_it == manifest.end() || !hashes_it->is_object() || hashes_it->empty()) {
        return Result<GoldenPackage>::failure("manifest files_sha256 must be a non-empty object");
    }

    auto verified_files = verify_manifest_files(root_canon, *hashes_it);
    if (!verified_files.ok()) {
        return Result<GoldenPackage>::failure(std::move(verified_files.error));
    }

    const auto tensors_it = manifest.find("tensors");
    if (tensors_it == manifest.end() || !tensors_it->is_array() || tensors_it->empty()) {
        return Result<GoldenPackage>::failure("manifest tensors must be a non-empty array");
    }

    GoldenPackage pkg;
    pkg.repo_id_ = repo_it->get<std::string>();
    pkg.revision_ = rev_it->get<std::string>();
    pkg.files_sha256_ = std::move(verified_files.value->hashes);

    StringSet seen_names;
    for (const nlohmann::json& entry : *tensors_it) {
        auto parsed =
            parse_manifest_tensor_entry(entry, verified_files.value->paths, seen_names, pkg.files_);
        if (!parsed.ok()) {
            return Result<GoldenPackage>::failure(std::move(parsed.error));
        }
        pkg.tensor_index_.try_emplace(parsed.value->name, pkg.tensors_.size());
        pkg.tensors_.push_back(std::move(*parsed.value));
    }

    return Result<GoldenPackage>::success(std::move(pkg));
}

const GoldenTensorEntry* GoldenPackage::find_tensor(std::string_view name) const {
    const auto it = tensor_index_.find(name);
    if (it == tensor_index_.end()) {
        return nullptr;
    }
    return &tensors_[it->second];
}

Result<std::vector<float>> GoldenPackage::read_f32(std::string_view name) const {
    const GoldenTensorEntry* entry = find_tensor(name);
    if (entry == nullptr) {
        return Result<std::vector<float>>::failure("tensor not found in golden package: '" +
                                                   std::string(name) + "'");
    }
    return files_.at(entry->file).read_f32(name);
}

Result<std::vector<double>> GoldenPackage::read_f64(std::string_view name) const {
    const GoldenTensorEntry* entry = find_tensor(name);
    if (entry == nullptr) {
        return Result<std::vector<double>>::failure("tensor not found in golden package: '" +
                                                    std::string(name) + "'");
    }
    return files_.at(entry->file).read_f64(name);
}

Result<std::vector<int32_t>> GoldenPackage::read_i32(std::string_view name) const {
    const GoldenTensorEntry* entry = find_tensor(name);
    if (entry == nullptr) {
        return Result<std::vector<int32_t>>::failure("tensor not found in golden package: '" +
                                                     std::string(name) + "'");
    }
    if (entry->dtype != DType::I32) {
        return Result<std::vector<int32_t>>::failure(
            "cannot decode non-I32 tensor '" + std::string(name) + "' (dtype " +
            std::string(dtype_name(entry->dtype)) + ") as I32");
    }
    const auto bytes = files_.at(entry->file).tensor_bytes(name);
    if (!bytes.ok()) {
        return Result<std::vector<int32_t>>::failure(bytes.error);
    }
    if ((bytes.value->size() % sizeof(int32_t)) != 0U) {
        return Result<std::vector<int32_t>>::failure("tensor '" + std::string(name) +
                                                     "' byte length is not a multiple of 4");
    }
    const size_t count = bytes.value->size() / sizeof(int32_t);
    std::vector<int32_t> out(count);
    if (count > 0U) {
        std::memcpy(out.data(), bytes.value->data(), bytes.value->size());
    }
    return Result<std::vector<int32_t>>::success(std::move(out));
}

Result<std::vector<uint8_t>> GoldenPackage::read_u8(std::string_view name) const {
    const GoldenTensorEntry* entry = find_tensor(name);
    if (entry == nullptr) {
        return Result<std::vector<uint8_t>>::failure("tensor not found in golden package: '" +
                                                     std::string(name) + "'");
    }
    if (entry->dtype != DType::U8) {
        return Result<std::vector<uint8_t>>::failure(
            "cannot decode non-U8 tensor '" + std::string(name) + "' (dtype " +
            std::string(dtype_name(entry->dtype)) + ") as U8");
    }
    const auto bytes = files_.at(entry->file).tensor_bytes(name);
    if (!bytes.ok()) {
        return Result<std::vector<uint8_t>>::failure(bytes.error);
    }
    std::vector<uint8_t> out(bytes.value->size());
    if (!out.empty()) {
        std::memcpy(out.data(), bytes.value->data(), bytes.value->size());
    }
    return Result<std::vector<uint8_t>>::success(std::move(out));
}

Result<double> l2_norm(std::span<const double> x) {
    double max_abs = 0.0;
    for (double v : x) {
        if (!std::isfinite(v)) {
            return Result<double>::failure("l2_norm input contains non-finite value (NaN or Inf)");
        }
        max_abs = std::max(max_abs, std::abs(v));
    }
    if (max_abs == 0.0) {
        return Result<double>::success(0.0);
    }

    double sum_sq = 0.0;
    for (double v : x) {
        const double scaled = v / max_abs;
        sum_sq += scaled * scaled;
    }
    const double norm = max_abs * std::sqrt(sum_sq);
    if (!std::isfinite(norm)) {
        return Result<double>::failure("l2_norm overflowed to non-finite value");
    }
    return Result<double>::success(norm);
}

Result<double> max_abs_err(std::span<const double> ref, std::span<const double> got) {
    if (ref.size() != got.size()) {
        return Result<double>::failure("max_abs_err size mismatch between ref and got");
    }
    double max_err = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) {
            return Result<double>::failure(
                "max_abs_err input contains non-finite value (NaN or Inf)");
        }
        const double diff = std::abs(got[i] - ref[i]);
        if (!std::isfinite(diff)) {
            return Result<double>::failure("max_abs_err difference overflowed to non-finite value");
        }
        max_err = std::max(max_err, diff);
    }
    return Result<double>::success(max_err);
}

namespace {

Result<std::pair<double, double>>
compute_pair_norms(std::string_view op, std::span<const double> ref, std::span<const double> got) {
    if (ref.size() != got.size()) {
        return Result<std::pair<double, double>>::failure(std::string(op) +
                                                          " size mismatch between ref and got");
    }
    const Result<double> norm_ref = l2_norm(ref);
    if (!norm_ref.ok()) {
        return Result<std::pair<double, double>>::failure(std::string(op) + ": " + norm_ref.error);
    }
    const Result<double> norm_got = l2_norm(got);
    if (!norm_got.ok()) {
        return Result<std::pair<double, double>>::failure(std::string(op) + ": " + norm_got.error);
    }
    return Result<std::pair<double, double>>::success({*norm_ref.value, *norm_got.value});
}

} // namespace

Result<double> cosine_similarity(std::span<const double> ref, std::span<const double> got) {
    const auto norms = compute_pair_norms("cosine_similarity", ref, got);
    if (!norms.ok()) {
        return Result<double>::failure(norms.error);
    }
    return cosine_from_norms(ref, got, norms.value->first, norms.value->second);
}

Result<double> rel_l2_err(std::span<const double> ref, std::span<const double> got) {
    const auto norms = compute_pair_norms("rel_l2_err", ref, got);
    if (!norms.ok()) {
        return Result<double>::failure(norms.error);
    }
    return rel_l2_from_norms(ref, got, norms.value->first, norms.value->second);
}

namespace {

struct RowLogSoftmax {
    double max_val = 0.0;
    double log_z = 0.0;
};

RowLogSoftmax compute_row_log_softmax(std::span<const double> logits) noexcept {
    const double max_val = *std::ranges::max_element(logits);
    double sum_exp = 0.0;
    for (const double v : logits) {
        sum_exp += std::exp(v - max_val);
    }
    return RowLogSoftmax{.max_val = max_val, .log_z = std::log(sum_exp)};
}

Result<double> kld_row(std::span<const double> ref_row, std::span<const double> got_row) {
    const RowLogSoftmax rs = compute_row_log_softmax(ref_row);
    const RowLogSoftmax gs = compute_row_log_softmax(got_row);
    if (!std::isfinite(rs.log_z) || !std::isfinite(gs.log_z)) {
        return Result<double>::failure("kld log_softmax produced non-finite value");
    }

    double row_kl = 0.0;
    for (size_t j = 0; j < ref_row.size(); ++j) {
        const double log_p = (ref_row[j] - rs.max_val) - rs.log_z;
        const double log_q = (got_row[j] - gs.max_val) - gs.log_z;
        if (!std::isfinite(log_p) || !std::isfinite(log_q)) {
            return Result<double>::failure("kld log probability overflowed to non-finite value");
        }
        if (const double p = std::exp(log_p); p > 0.0) {
            row_kl += p * (log_p - log_q);
        }
    }
    if (!std::isfinite(row_kl)) {
        return Result<double>::failure("kld row accumulation produced non-finite value");
    }
    return Result<double>::success(row_kl);
}

} // namespace

Result<double> kld(std::span<const double> ref, std::span<const double> got,
                   std::span<const uint64_t> shape) {
    if (ref.size() != got.size()) {
        return Result<double>::failure("kld size mismatch between ref and got");
    }
    if (shape.empty()) {
        return Result<double>::failure("kld requires non-empty shape [..., V]");
    }
    const uint64_t vocab = shape.back();
    if (vocab == 0) {
        return Result<double>::failure("kld last dimension V must be > 0");
    }
    const Result<uint64_t> total = checked_shape_numel(shape);
    if (!total.ok()) {
        return Result<double>::failure("kld: " + total.error);
    }
    if (*total.value == 0 || *total.value != ref.size()) {
        return Result<double>::failure("kld shape product does not match input length");
    }
    if (!all_finite(ref) || !all_finite(got)) {
        return Result<double>::failure("kld input contains non-finite value (NaN or Inf)");
    }

    const uint64_t rows = *total.value / vocab;
    const auto vocab_sz = static_cast<size_t>(vocab);
    double total_kl = 0.0;

    for (uint64_t r = 0; r < rows; ++r) {
        const auto base = static_cast<size_t>(r * vocab);
        const auto row_kl = kld_row(ref.subspan(base, vocab_sz), got.subspan(base, vocab_sz));
        if (!row_kl.ok()) {
            return Result<double>::failure(row_kl.error);
        }
        total_kl += *row_kl.value;
    }

    const double mean_kl = total_kl / static_cast<double>(rows);
    if (!std::isfinite(mean_kl)) {
        return Result<double>::failure("kld mean produced non-finite value");
    }
    return Result<double>::success(std::max(0.0, mean_kl));
}

CompareReport compare_tensors(std::span<const double> ref, std::span<const double> got,
                              std::span<const uint64_t> shape, const Tolerances& tolerances) {
    CompareReport report;

    if (!std::isfinite(tolerances.max_abs_err) || tolerances.max_abs_err < 0.0 ||
        !std::isfinite(tolerances.max_rel_l2_err) || tolerances.max_rel_l2_err < 0.0 ||
        !std::isfinite(tolerances.min_cosine_similarity) ||
        (tolerances.max_kld.has_value() &&
         (!std::isfinite(*tolerances.max_kld) || *tolerances.max_kld < 0.0))) {
        report.error = "invalid tolerance specification";
        return report;
    }

    if (ref.size() != got.size()) {
        report.error = "tensor size mismatch between ref and got";
        return report;
    }

    const Result<uint64_t> expected_numel = checked_shape_numel(shape);
    if (!expected_numel.ok()) {
        report.error = expected_numel.error;
        return report;
    }
    if (*expected_numel.value != ref.size()) {
        report.error = "shape element count does not match tensor size";
        return report;
    }

    const Result<double> ref_norm = l2_norm(ref);
    if (!ref_norm.ok()) {
        report.error = ref_norm.error;
        return report;
    }
    const Result<double> got_norm = l2_norm(got);
    if (!got_norm.ok()) {
        report.error = got_norm.error;
        return report;
    }
    const Result<double> abs_err = max_abs_err(ref, got);
    if (!abs_err.ok()) {
        report.error = abs_err.error;
        return report;
    }
    const Result<double> cos_sim = cosine_from_norms(ref, got, *ref_norm.value, *got_norm.value);
    if (!cos_sim.ok()) {
        report.error = cos_sim.error;
        return report;
    }
    const Result<double> rel_err = rel_l2_from_norms(ref, got, *ref_norm.value, *got_norm.value);
    if (!rel_err.ok()) {
        report.error = rel_err.error;
        return report;
    }

    report.metrics.ref_l2_norm = *ref_norm.value;
    report.metrics.got_l2_norm = *got_norm.value;
    report.metrics.max_abs_err = *abs_err.value;
    report.metrics.cosine_similarity = *cos_sim.value;
    report.metrics.rel_l2_err = *rel_err.value;

    if (tolerances.max_kld.has_value()) {
        const Result<double> kld_val = kld(ref, got, shape);
        if (!kld_val.ok()) {
            report.error = kld_val.error;
            return report;
        }
        report.metrics.kld = kld_val.value;
    }

    std::ostringstream failures;
    failures << std::setprecision(17);
    auto sep = [&] {
        if (failures.tellp() > 0) {
            failures << "; ";
        }
    };

    if (report.metrics.max_abs_err > tolerances.max_abs_err) {
        sep();
        failures << "max_abs_err " << report.metrics.max_abs_err << " > " << tolerances.max_abs_err;
    }
    if (report.metrics.rel_l2_err > tolerances.max_rel_l2_err) {
        sep();
        failures << "rel_l2_err " << report.metrics.rel_l2_err << " > "
                 << tolerances.max_rel_l2_err;
    }
    if (report.metrics.cosine_similarity < tolerances.min_cosine_similarity) {
        sep();
        failures << "cosine_similarity " << report.metrics.cosine_similarity << " < "
                 << tolerances.min_cosine_similarity;
    }
    if (tolerances.max_kld.has_value() && *report.metrics.kld > *tolerances.max_kld) {
        sep();
        failures << "kld " << *report.metrics.kld << " > " << *tolerances.max_kld;
    }

    report.error = failures.str();
    report.passed = report.error.empty();
    return report;
}

namespace {

double percentile_sorted(std::span<const double> sorted, double p) noexcept {
    const double pos = p * static_cast<double>(sorted.size() - 1U);
    const auto lo = static_cast<size_t>(pos);
    const size_t hi = std::min(lo + 1U, sorted.size() - 1U);
    const double frac = pos - static_cast<double>(lo);
    return sorted[lo] + (frac * (sorted[hi] - sorted[lo]));
}

QuantileSummary summarize_quantiles(std::vector<double>& values, double sum) noexcept {
    std::ranges::sort(values);
    return QuantileSummary{
        .mean = sum / static_cast<double>(values.size()),
        .p95 = percentile_sorted(values, 0.95),
        .p99 = percentile_sorted(values, 0.99),
        .max = values.back(),
    };
}

struct DistributionRowResult {
    double kl = 0.0;
    bool top1_match = false;
};

Result<DistributionRowResult> eval_distribution_row(std::span<const float> ref_row,
                                                    std::span<const float> got_row,
                                                    double near_tie_tol) {
    double ref_max = 0.0;
    double got_max = 0.0;
    size_t ref_argmax = 0U;
    size_t got_argmax = 0U;
    for (size_t j = 0; j < ref_row.size(); ++j) {
        const auto rv = static_cast<double>(ref_row[j]);
        const auto gv = static_cast<double>(got_row[j]);
        if (!std::isfinite(rv) || !std::isfinite(gv)) {
            return Result<DistributionRowResult>::failure(
                "distribution_agreement input contains non-finite value (NaN or Inf)");
        }
        if (j == 0U || rv > ref_max) {
            ref_max = rv;
            ref_argmax = j;
        }
        if (j == 0U || gv > got_max) {
            got_max = gv;
            got_argmax = j;
        }
    }

    double sum_exp_r = 0.0;
    double sum_exp_g = 0.0;
    for (size_t j = 0; j < ref_row.size(); ++j) {
        sum_exp_r += std::exp(static_cast<double>(ref_row[j]) - ref_max);
        sum_exp_g += std::exp(static_cast<double>(got_row[j]) - got_max);
    }
    const double log_z_r = std::log(sum_exp_r);
    const double log_z_g = std::log(sum_exp_g);
    if (!std::isfinite(log_z_r) || !std::isfinite(log_z_g)) {
        return Result<DistributionRowResult>::failure(
            "distribution_agreement log_softmax produced non-finite value");
    }

    double row_kl = 0.0;
    for (size_t j = 0; j < ref_row.size(); ++j) {
        const double log_p = (static_cast<double>(ref_row[j]) - ref_max) - log_z_r;
        const double log_q = (static_cast<double>(got_row[j]) - got_max) - log_z_g;
        if (!std::isfinite(log_p) || !std::isfinite(log_q)) {
            return Result<DistributionRowResult>::failure(
                "distribution_agreement log probability overflowed to non-finite value");
        }
        if (const double p = std::exp(log_p); p > 0.0) {
            row_kl += p * (log_p - log_q);
        }
    }
    if (!std::isfinite(row_kl)) {
        return Result<DistributionRowResult>::failure(
            "distribution_agreement row KLD produced non-finite value");
    }

    const auto ref_at_got = static_cast<double>(ref_row[got_argmax]);
    const bool top1_match = (got_argmax == ref_argmax) || ((ref_max - ref_at_got) <= near_tie_tol);
    return Result<DistributionRowResult>::success(DistributionRowResult{
        .kl = std::max(0.0, row_kl),
        .top1_match = top1_match,
    });
}

} // namespace

Result<double> ppl_from_logprobs(std::span<const double> target_logprobs) {
    if (target_logprobs.empty()) {
        return Result<double>::failure("ppl_from_logprobs requires non-empty target_logprobs");
    }
    double sum_nll = 0.0;
    for (const double lp : target_logprobs) {
        if (!std::isfinite(lp)) {
            return Result<double>::failure(
                "ppl_from_logprobs input contains non-finite value (NaN or Inf)");
        }
        if (lp > kMaxPositiveLogprobTol) {
            return Result<double>::failure("ppl_from_logprobs input contains positive logprob");
        }
        sum_nll += -std::min(lp, 0.0);
    }
    const double mean_nll = sum_nll / static_cast<double>(target_logprobs.size());
    const double ppl = std::exp(mean_nll);
    if (!std::isfinite(ppl)) {
        return Result<double>::failure("ppl_from_logprobs overflowed to non-finite value");
    }
    return Result<double>::success(ppl);
}

ForcedScoreReport forced_score_agreement(std::span<const double> ref_logprobs,
                                         std::span<const double> got_logprobs,
                                         double max_mean_abs_nats) {
    ForcedScoreReport report;
    report.max_allowed_nats = max_mean_abs_nats;

    if (!std::isfinite(max_mean_abs_nats) || max_mean_abs_nats <= 0.0) {
        report.error = "forced_score_agreement max_mean_abs_nats must be finite and > 0";
        return report;
    }
    if (ref_logprobs.empty() || got_logprobs.empty()) {
        report.error = "forced_score_agreement requires non-empty logprob spans";
        return report;
    }
    if (ref_logprobs.size() != got_logprobs.size()) {
        report.error = "forced_score_agreement size mismatch between ref and got";
        return report;
    }

    const Result<double> ref_ppl = ppl_from_logprobs(ref_logprobs);
    if (!ref_ppl.ok()) {
        report.error = "forced_score_agreement ref: " + ref_ppl.error;
        return report;
    }
    const Result<double> got_ppl = ppl_from_logprobs(got_logprobs);
    if (!got_ppl.ok()) {
        report.error = "forced_score_agreement got: " + got_ppl.error;
        return report;
    }

    std::vector<double> abs_deltas;
    abs_deltas.reserve(ref_logprobs.size());
    double sum_abs = 0.0;
    double sum_signed = 0.0;
    for (size_t i = 0; i < ref_logprobs.size(); ++i) {
        const double signed_delta = got_logprobs[i] - ref_logprobs[i];
        const double abs_delta = std::abs(signed_delta);
        if (!std::isfinite(signed_delta) || !std::isfinite(abs_delta)) {
            report.error = "forced_score_agreement delta overflowed to non-finite value";
            return report;
        }
        abs_deltas.push_back(abs_delta);
        sum_abs += abs_delta;
        sum_signed += signed_delta;
    }

    report.abs_delta_nats = summarize_quantiles(abs_deltas, sum_abs);
    report.mean_signed_delta_nats = sum_signed / static_cast<double>(ref_logprobs.size());
    report.ref_ppl = *ref_ppl.value;
    report.got_ppl = *got_ppl.value;

    if (report.abs_delta_nats.mean >= max_mean_abs_nats) {
        std::ostringstream oss;
        oss << std::setprecision(17) << "forced_score_agreement mean abs delta "
            << report.abs_delta_nats.mean << " >= " << max_mean_abs_nats;
        report.error = oss.str();
        return report;
    }

    report.passed = true;
    return report;
}

DistributionAgreementReport distribution_agreement(std::span<const float> ref_logits,
                                                   std::span<const float> got_logits, int64_t rows,
                                                   int64_t vocab, double max_mean_kld,
                                                   double near_tie_tol) {
    DistributionAgreementReport report;
    report.max_allowed_kld = max_mean_kld;

    if (!std::isfinite(max_mean_kld) || max_mean_kld <= 0.0) {
        report.error = "distribution_agreement max_mean_kld must be finite and > 0";
        return report;
    }
    if (!std::isfinite(near_tie_tol) || near_tie_tol < 0.0) {
        report.error = "distribution_agreement near_tie_tol must be finite and >= 0";
        return report;
    }
    if (rows <= 0 || vocab <= 0) {
        report.error = "distribution_agreement requires rows > 0 and vocab > 0";
        return report;
    }

    const auto urows = static_cast<uint64_t>(rows);
    const auto uvocab = static_cast<uint64_t>(vocab);
    if (urows > std::numeric_limits<uint64_t>::max() / uvocab) {
        report.error = "distribution_agreement rows * vocab overflow";
        return report;
    }
    if (const uint64_t total_elems = urows * uvocab;
        ref_logits.size() != total_elems || got_logits.size() != total_elems) {
        report.error = "distribution_agreement logit span size does not match rows * vocab";
        return report;
    }

    const auto vocab_sz = static_cast<size_t>(uvocab);
    std::vector<double> row_klds;
    row_klds.reserve(static_cast<size_t>(urows));
    double sum_kl = 0.0;
    uint64_t top1_matches = 0ULL;

    for (uint64_t r = 0; r < urows; ++r) {
        const auto base = static_cast<size_t>(r * uvocab);
        const auto row_res = eval_distribution_row(
            ref_logits.subspan(base, vocab_sz), got_logits.subspan(base, vocab_sz), near_tie_tol);
        if (!row_res.ok()) {
            report.error = row_res.error;
            return report;
        }
        row_klds.push_back(row_res.value->kl);
        sum_kl += row_res.value->kl;
        if (row_res.value->top1_match) {
            ++top1_matches;
        }
    }

    report.kld_nats = summarize_quantiles(row_klds, sum_kl);
    report.top1_matches = top1_matches;
    report.total_rows = urows;
    report.top1_match_rate = static_cast<double>(top1_matches) / static_cast<double>(urows);

    if (report.kld_nats.mean >= max_mean_kld) {
        std::ostringstream oss;
        oss << std::setprecision(17) << "distribution_agreement mean KLD " << report.kld_nats.mean
            << " >= " << max_mean_kld;
        report.error = oss.str();
        return report;
    }

    report.passed = true;
    return report;
}

} // namespace warp
