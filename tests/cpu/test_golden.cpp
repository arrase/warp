#include "golden.hpp"
#include "warp/hash.hpp"
#include "warp/safetensors.hpp"

#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <limits>
#include <nlohmann/json.hpp>
#include <span>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

using namespace warp;

struct ScopedTempDir {
    std::filesystem::path path;

    ScopedTempDir() {
        static std::atomic<uint64_t> counter{0};
        const uint64_t id = counter.fetch_add(1, std::memory_order_relaxed);
        path = std::filesystem::temp_directory_path() /
               ("warp_test_golden_" + std::to_string(::getpid()) + "_" + std::to_string(id));
        std::filesystem::create_directories(path);
    }

    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }

    ScopedTempDir(const ScopedTempDir&) = delete;
    ScopedTempDir& operator=(const ScopedTempDir&) = delete;
};

std::filesystem::path fixture_dir() {
    return std::filesystem::path(WARP_SOURCE_DIR) / "tests" / "fixtures" / "golden_synthetic";
}

void copy_fixture_to(const std::filesystem::path& dst) {
    for (const auto& entry : std::filesystem::directory_iterator(fixture_dir())) {
        std::filesystem::copy_file(entry.path(), dst / entry.path().filename(),
                                   std::filesystem::copy_options::overwrite_existing);
    }
}

nlohmann::json read_json(const std::filesystem::path& p) {
    std::ifstream in(p);
    nlohmann::json j;
    in >> j;
    return j;
}

void write_json(const std::filesystem::path& p, const nlohmann::json& j) {
    std::ofstream out(p, std::ios::trunc);
    out << j.dump(2) << '\n';
}

void write_raw_bytes(const std::filesystem::path& p, std::span<const std::byte> data) {
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    if (!data.empty()) {
        out.write(reinterpret_cast<const char*>(data.data()),
                  static_cast<std::streamsize>(data.size()));
    }
}

void write_safetensors_raw(const std::filesystem::path& p, uint64_t header_len,
                           std::string_view header_bytes, std::span<const std::byte> payload) {
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(&header_len), sizeof(header_len));
    if (!header_bytes.empty()) {
        out.write(header_bytes.data(), static_cast<std::streamsize>(header_bytes.size()));
    }
    if (!payload.empty()) {
        out.write(reinterpret_cast<const char*>(payload.data()),
                  static_cast<std::streamsize>(payload.size()));
    }
}

TEST(SafetensorsDTypeTest, HelpersAndParsing) {
    EXPECT_EQ(dtype_size(DType::F32), 4U);
    EXPECT_EQ(dtype_size(DType::BF16), 2U);
    EXPECT_EQ(dtype_size(DType::F16), 2U);

    EXPECT_EQ(dtype_name(DType::F32), "F32");
    EXPECT_EQ(dtype_name(DType::BF16), "BF16");
    EXPECT_EQ(dtype_name(DType::F16), "F16");

    EXPECT_EQ(parse_dtype("F32"), DType::F32);
    EXPECT_EQ(parse_dtype("BF16"), DType::BF16);
    EXPECT_EQ(parse_dtype("F16"), DType::F16);
    EXPECT_EQ(parse_dtype("I32"), DType::I32);
    EXPECT_EQ(parse_dtype("F8_E4M3"), DType::F8_E4M3);
    EXPECT_EQ(parse_dtype("UNKNOWN"), std::nullopt);
    EXPECT_EQ(parse_dtype(""), std::nullopt);
}

TEST(PortableFloatDecodeTest, Bf16NormalsSubnormalsZeroInfNaN) {
    // +0.0 and -0.0
    const float pos_zero = bf16_to_f32(0x0000U);
    EXPECT_EQ(pos_zero, 0.0F);
    EXPECT_FALSE(std::signbit(pos_zero));

    const float neg_zero = bf16_to_f32(0x8000U);
    EXPECT_EQ(neg_zero, 0.0F);
    EXPECT_TRUE(std::signbit(neg_zero));

    // Normals
    EXPECT_FLOAT_EQ(bf16_to_f32(0x3F80U), 1.0F);
    EXPECT_FLOAT_EQ(bf16_to_f32(0xBF80U), -1.0F);
    EXPECT_FLOAT_EQ(bf16_to_f32(0xC020U), -2.5F);
    EXPECT_DOUBLE_EQ(bf16_to_f64(0x3F00U), 0.5);
    // Max finite BF16: (2 - 2^-7) * 2^127
    EXPECT_EQ(std::bit_cast<uint32_t>(bf16_to_f32(0x7F7FU)), 0x7F7F0000U);
    // Min positive normal BF16: 2^-126
    EXPECT_FLOAT_EQ(bf16_to_f32(0x0080U), std::ldexp(1.0F, -126));

    // Subnormals: smallest positive 2^-133, largest subnormal 127 * 2^-133, negative
    EXPECT_FLOAT_EQ(bf16_to_f32(0x0001U), std::ldexp(1.0F, -133));
    EXPECT_FLOAT_EQ(bf16_to_f32(0x007FU), std::ldexp(127.0F, -133));
    EXPECT_FLOAT_EQ(bf16_to_f32(0x8001U), -std::ldexp(1.0F, -133));

    // +Inf and -Inf
    const float pos_inf = bf16_to_f32(0x7F80U);
    EXPECT_TRUE(std::isinf(pos_inf));
    EXPECT_FALSE(std::signbit(pos_inf));

    const float neg_inf = bf16_to_f32(0xFF80U);
    EXPECT_TRUE(std::isinf(neg_inf));
    EXPECT_TRUE(std::signbit(neg_inf));

    // Quiet and signaling NaN
    EXPECT_TRUE(std::isnan(bf16_to_f32(0x7FC0U)));
    EXPECT_TRUE(std::isnan(bf16_to_f32(0x7F81U)));
    EXPECT_TRUE(std::isnan(bf16_to_f32(0xFFC1U)));
    EXPECT_TRUE(std::isnan(bf16_to_f64(0x7FC0U)));
}

TEST(PortableFloatDecodeTest, F16NormalsSubnormalsZeroInfNaN) {
    // +0.0 and -0.0
    const float pos_zero = f16_to_f32(0x0000U);
    EXPECT_EQ(pos_zero, 0.0F);
    EXPECT_FALSE(std::signbit(pos_zero));

    const float neg_zero = f16_to_f32(0x8000U);
    EXPECT_EQ(neg_zero, 0.0F);
    EXPECT_TRUE(std::signbit(neg_zero));

    // Normals
    EXPECT_FLOAT_EQ(f16_to_f32(0x3C00U), 1.0F);
    EXPECT_FLOAT_EQ(f16_to_f32(0xBC00U), -1.0F);
    EXPECT_FLOAT_EQ(f16_to_f32(0xC000U), -2.0F);
    EXPECT_DOUBLE_EQ(f16_to_f64(0x3800U), 0.5);
    // Max finite F16: 65504.0
    EXPECT_FLOAT_EQ(f16_to_f32(0x7BFFU), 65504.0F);
    // Min positive normal F16: 2^-14
    EXPECT_FLOAT_EQ(f16_to_f32(0x0400U), std::ldexp(1.0F, -14));

    // Subnormals: 2^-24, 2^-15 (0x0200), 1023 * 2^-24 (0x03FF), negative -2^-24 (0x8001)
    EXPECT_FLOAT_EQ(f16_to_f32(0x0001U), std::ldexp(1.0F, -24));
    EXPECT_FLOAT_EQ(f16_to_f32(0x0200U), std::ldexp(1.0F, -15));
    EXPECT_FLOAT_EQ(f16_to_f32(0x03FFU), std::ldexp(1023.0F, -24));
    EXPECT_FLOAT_EQ(f16_to_f32(0x8001U), -std::ldexp(1.0F, -24));
    EXPECT_DOUBLE_EQ(f16_to_f64(0x03FFU), std::ldexp(1023.0, -24));

    // +Inf and -Inf
    const float pos_inf = f16_to_f32(0x7C00U);
    EXPECT_TRUE(std::isinf(pos_inf));
    EXPECT_FALSE(std::signbit(pos_inf));

    const float neg_inf = f16_to_f32(0xFC00U);
    EXPECT_TRUE(std::isinf(neg_inf));
    EXPECT_TRUE(std::signbit(neg_inf));

    // Quiet and signaling NaN
    EXPECT_TRUE(std::isnan(f16_to_f32(0x7E00U)));
    EXPECT_TRUE(std::isnan(f16_to_f32(0x7C01U)));
    EXPECT_TRUE(std::isnan(f16_to_f32(0xFE01U)));
    EXPECT_TRUE(std::isnan(f16_to_f64(0x7E00U)));
}

TEST(Sha256Test, KnownVectors) {
    const auto empty_hash = sha256_hex(std::span<const std::byte>{});
    ASSERT_TRUE(empty_hash.ok()) << empty_hash.error;
    EXPECT_EQ(*empty_hash.value,
              "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");

    const std::string abc = "abc";
    const auto abc_bytes = std::as_bytes(std::span<const char>(abc.data(), abc.size()));
    const auto abc_hash = sha256_hex(abc_bytes);
    ASSERT_TRUE(abc_hash.ok()) << abc_hash.error;
    EXPECT_EQ(*abc_hash.value, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

    // Rejects double-finalize and update-after-finalize.
    auto hasher_res = Sha256Hasher::create();
    ASSERT_TRUE(hasher_res.ok()) << hasher_res.error;
    ASSERT_TRUE(hasher_res.value->update(abc_bytes).ok());
    const auto first_digest = hasher_res.value->finalize();
    ASSERT_TRUE(first_digest.ok()) << first_digest.error;
    EXPECT_FALSE(hasher_res.value->finalize().ok());
    EXPECT_FALSE(hasher_res.value->update(abc_bytes).ok());

    // sha256_file handles regular file, rejects directory and missing path.
    ScopedTempDir tmp;
    const auto file_path = tmp.path / "abc.bin";
    write_raw_bytes(file_path, abc_bytes);
    const auto file_hash = sha256_file(file_path);
    ASSERT_TRUE(file_hash.ok()) << file_hash.error;
    EXPECT_EQ(*file_hash.value, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    EXPECT_FALSE(sha256_file(tmp.path).ok());
    EXPECT_FALSE(sha256_file(tmp.path / "does_not_exist.bin").ok());
}

TEST(GoldenPackageTest, LoadSyntheticFixtureAndVerifyAllDtypes) {
    const auto pkg_res = GoldenPackage::open(fixture_dir());
    ASSERT_TRUE(pkg_res.ok()) << pkg_res.error;
    const GoldenPackage& pkg = *pkg_res.value;

    EXPECT_EQ(pkg.repo_id(), "warp/synthetic-layer");
    EXPECT_EQ(pkg.revision(), "v0.0-s1");
    EXPECT_EQ(pkg.files_sha256().size(), 1U);
    EXPECT_EQ(pkg.tensors().size(), 6U);

    const GoldenTensorEntry* norm = pkg.find_tensor("layer0.norm_weight");
    ASSERT_NE(norm, nullptr);
    EXPECT_EQ(norm->dtype, DType::F32);
    EXPECT_EQ(norm->shape, (std::vector<uint64_t>{16}));

    const GoldenTensorEntry* hidden = pkg.find_tensor("layer0.hidden_bf16");
    ASSERT_NE(hidden, nullptr);
    EXPECT_EQ(hidden->dtype, DType::BF16);
    EXPECT_EQ(hidden->shape, (std::vector<uint64_t>{4, 16}));

    const GoldenTensorEntry* proj = pkg.find_tensor("layer0.proj_f16");
    ASSERT_NE(proj, nullptr);
    EXPECT_EQ(proj->dtype, DType::F16);
    EXPECT_EQ(proj->shape, (std::vector<uint64_t>{8, 16}));

    const GoldenTensorEntry* logits_f32 = pkg.find_tensor("layer0.logits_f32");
    ASSERT_NE(logits_f32, nullptr);
    EXPECT_EQ(logits_f32->dtype, DType::F32);
    EXPECT_EQ(logits_f32->shape, (std::vector<uint64_t>{4, 12}));

    for (const GoldenTensorEntry& entry : pkg.tensors()) {
        const auto f32 = pkg.read_f32(entry.name);
        const auto f64 = pkg.read_f64(entry.name);
        ASSERT_TRUE(f32.ok()) << f32.error;
        ASSERT_TRUE(f64.ok()) << f64.error;
        ASSERT_EQ(f32.value->size(), f64.value->size());
        for (size_t i = 0; i < f32.value->size(); ++i) {
            EXPECT_TRUE(std::isfinite((*f64.value)[i]));
            EXPECT_DOUBLE_EQ(static_cast<double>((*f32.value)[i]), (*f64.value)[i]);
        }

        Tolerances exact;
        if (entry.shape.size() == 2 && entry.name.find("logits") != std::string::npos) {
            exact.max_kld = 0.0;
        }
        const CompareReport report = compare_tensors(*f64.value, *f64.value, entry.shape, exact);
        EXPECT_TRUE(report.passed) << entry.name << ": " << report.error;
        EXPECT_DOUBLE_EQ(report.metrics.max_abs_err, 0.0);
        EXPECT_DOUBLE_EQ(report.metrics.rel_l2_err, 0.0);
        EXPECT_DOUBLE_EQ(report.metrics.cosine_similarity, 1.0);
        if (exact.max_kld.has_value()) {
            ASSERT_TRUE(report.metrics.kld.has_value());
            EXPECT_DOUBLE_EQ(*report.metrics.kld, 0.0);
        }
    }

    // Altering a single value fails exact tolerance.
    const auto ref_logits = pkg.read_f64("layer0.logits_f32");
    ASSERT_TRUE(ref_logits.ok());
    std::vector<double> perturbed = *ref_logits.value;
    perturbed[7] += 1e-4;
    const CompareReport failed = compare_tensors(*ref_logits.value, perturbed, logits_f32->shape,
                                                 Tolerances{.max_abs_err = 0.0,
                                                            .max_rel_l2_err = 0.0,
                                                            .min_cosine_similarity = 1.0,
                                                            .max_kld = 0.0});
    EXPECT_FALSE(failed.passed);
    EXPECT_GT(failed.metrics.max_abs_err, 0.0);

    // Cross-dtype logits comparison (F32 vs BF16 / F16) passes bounded parity.
    const auto bf16_logits = pkg.read_f64("layer0.logits_bf16");
    const auto f16_logits = pkg.read_f64("layer0.logits_f16");
    ASSERT_TRUE(bf16_logits.ok());
    ASSERT_TRUE(f16_logits.ok());

    const Tolerances bf16_tol{
        .max_abs_err = 0.05,
        .max_rel_l2_err = 0.01,
        .min_cosine_similarity = 0.999,
        .max_kld = 1e-3,
    };
    const CompareReport bf16_cmp =
        compare_tensors(*ref_logits.value, *bf16_logits.value, logits_f32->shape, bf16_tol);
    EXPECT_TRUE(bf16_cmp.passed) << bf16_cmp.error;

    const CompareReport f16_cmp =
        compare_tensors(*ref_logits.value, *f16_logits.value, logits_f32->shape, bf16_tol);
    EXPECT_TRUE(f16_cmp.passed) << f16_cmp.error;
}

TEST(GoldenPackageTest, CorruptSha256OrPayloadFailsOpen) {
    // Case 1: tampered hash in manifest.json
    {
        ScopedTempDir tmp;
        copy_fixture_to(tmp.path);
        const auto manifest_path = tmp.path / "manifest.json";
        nlohmann::json manifest = read_json(manifest_path);
        manifest["files_sha256"]["tensors.safetensors"] = std::string(64, '0');
        write_json(manifest_path, manifest);

        const auto res = GoldenPackage::open(tmp.path);
        EXPECT_FALSE(res.ok());
    }

    // Case 2: single flipped byte in tensors.safetensors
    {
        ScopedTempDir tmp;
        copy_fixture_to(tmp.path);
        const auto st_path = tmp.path / "tensors.safetensors";
        std::fstream f(st_path, std::ios::in | std::ios::out | std::ios::binary);
        ASSERT_TRUE(f.is_open());
        f.seekg(-1, std::ios::end);
        char b = 0;
        f.read(&b, 1);
        b ^= 0x01;
        f.seekp(-1, std::ios::end);
        f.write(&b, 1);
        f.close();

        const auto res = GoldenPackage::open(tmp.path);
        EXPECT_FALSE(res.ok());
    }

    // Case 3: tampered tensor dtype in manifest.json
    {
        ScopedTempDir tmp;
        copy_fixture_to(tmp.path);
        const auto manifest_path = tmp.path / "manifest.json";
        nlohmann::json manifest = read_json(manifest_path);
        manifest["tensors"][0]["dtype"] = "F32"; // layer0.hidden_bf16 is BF16
        write_json(manifest_path, manifest);

        const auto res = GoldenPackage::open(tmp.path);
        EXPECT_FALSE(res.ok());
    }

    // Case 4: tampered shape in manifest.json
    {
        ScopedTempDir tmp;
        copy_fixture_to(tmp.path);
        const auto manifest_path = tmp.path / "manifest.json";
        nlohmann::json manifest = read_json(manifest_path);
        manifest["tensors"][0]["shape"] = nlohmann::json::array({99, 99});
        write_json(manifest_path, manifest);

        const auto res = GoldenPackage::open(tmp.path);
        EXPECT_FALSE(res.ok());
    }
}

TEST(GoldenMetricsTest, ExactValuesAndZeroVectorEdgeCase) {
    const std::vector<double> a{3.0, 4.0};
    const std::vector<double> b{3.0, 5.0};

    const auto norm_a = l2_norm(a);
    ASSERT_TRUE(norm_a.ok());
    EXPECT_DOUBLE_EQ(*norm_a.value, 5.0);

    const auto abs_err = max_abs_err(a, b);
    ASSERT_TRUE(abs_err.ok());
    EXPECT_DOUBLE_EQ(*abs_err.value, 1.0);

    const auto rel_err = rel_l2_err(a, b);
    ASSERT_TRUE(rel_err.ok());
    EXPECT_NEAR(*rel_err.value, 0.2, 1e-15);

    const auto cos_ab = cosine_similarity(a, b);
    ASSERT_TRUE(cos_ab.ok());
    EXPECT_NEAR(*cos_ab.value, 29.0 / (5.0 * std::sqrt(34.0)), 1e-15);

    // Zero-vector edge case: ||ref|| == ||got|| == 0 -> rel_l2_err == 0.0, cosine == 1.0.
    const std::vector<double> zeros{0.0, 0.0, 0.0, 0.0};
    const auto z_norm = l2_norm(zeros);
    ASSERT_TRUE(z_norm.ok());
    EXPECT_DOUBLE_EQ(*z_norm.value, 0.0);

    const auto z_rel = rel_l2_err(zeros, zeros);
    ASSERT_TRUE(z_rel.ok());
    EXPECT_DOUBLE_EQ(*z_rel.value, 0.0);

    const auto z_cos = cosine_similarity(zeros, zeros);
    ASSERT_TRUE(z_cos.ok());
    EXPECT_DOUBLE_EQ(*z_cos.value, 1.0);

    const std::vector<uint64_t> z_shape{4};
    const CompareReport z_report = compare_tensors(zeros, zeros, z_shape);
    EXPECT_TRUE(z_report.passed) << z_report.error;

    // ||ref|| == 0 with ||got|| > 0 must fail rel_l2_err cleanly (never return Inf).
    const std::vector<double> nonzero{0.0, 1.0, 0.0, 0.0};
    EXPECT_FALSE(rel_l2_err(zeros, nonzero).ok());
    EXPECT_FALSE(compare_tensors(zeros, nonzero, z_shape).passed);
}

TEST(GoldenMetricsTest, Kld1D2D3DAndShiftInvariance) {
    // Analytic single row: p = [0.5, 0.5], q = [0.25, 0.75]
    // KL(p || q) = 0.5 * ln(2) + 0.5 * ln(2/3) = 0.5 * ln(4/3)
    const double expected_row_kl = 0.5 * std::log(4.0 / 3.0);

    const std::vector<double> r1{0.0, 0.0};
    const std::vector<double> g1{0.0, std::log(3.0)};
    const std::vector<uint64_t> s1{2};
    const auto kl1 = kld(r1, g1, s1);
    ASSERT_TRUE(kl1.ok()) << kl1.error;
    EXPECT_NEAR(*kl1.value, expected_row_kl, 1e-14);

    // Shift invariance with large logits (verifies stable log_softmax without cancellation).
    const std::vector<double> r1_shifted{1000.0, 1000.0};
    const std::vector<double> g1_shifted{-500.0, -500.0 + std::log(3.0)};
    const auto kl1_shifted = kld(r1_shifted, g1_shifted, s1);
    ASSERT_TRUE(kl1_shifted.ok()) << kl1_shifted.error;
    EXPECT_NEAR(*kl1_shifted.value, expected_row_kl, 1e-13);

    // Extreme shift [1e17, 1e17] where (max + log(2)) loses log(2) in FP64.
    const std::vector<double> r1_extreme{1e17, 1e17};
    const auto kl1_extreme = kld(r1_extreme, g1, s1);
    ASSERT_TRUE(kl1_extreme.ok()) << kl1_extreme.error;
    EXPECT_NEAR(*kl1_extreme.value, expected_row_kl, 1e-14);

    // 2D [T=2, V=2]: row 0 exact (KL=0), row 1 KL=expected_row_kl -> mean = 0.5 * expected_row_kl.
    const std::vector<double> r2{1.0, 2.0, 0.0, 0.0};
    const std::vector<double> g2{1.0, 2.0, 0.0, std::log(3.0)};
    const std::vector<uint64_t> s2{2, 2};
    const auto kl2 = kld(r2, g2, s2);
    ASSERT_TRUE(kl2.ok()) << kl2.error;
    EXPECT_NEAR(*kl2.value, 0.5 * expected_row_kl, 1e-14);

    // 3D [B=2, T=2, V=2]: 2 exact rows + 2 analytic rows -> mean = 0.5 * expected_row_kl.
    const std::vector<double> r3{
        1.0, 2.0, 0.0, 0.0, -1.0, 0.5, 0.0, 0.0,
    };
    const std::vector<double> g3{
        1.0, 2.0, 0.0, std::log(3.0), -1.0, 0.5, 0.0, std::log(3.0),
    };
    const std::vector<uint64_t> s3{2, 2, 2};
    const auto kl3 = kld(r3, g3, s3);
    ASSERT_TRUE(kl3.ok()) << kl3.error;
    EXPECT_NEAR(*kl3.value, 0.5 * expected_row_kl, 1e-14);

    // Shape mismatch or V == 0 must fail.
    EXPECT_FALSE(kld(r2, g2, std::vector<uint64_t>{3, 2}).ok());
    EXPECT_FALSE(kld(r2, g2, std::vector<uint64_t>{2, 0}).ok());
    EXPECT_FALSE(kld(r2, g2, std::vector<uint64_t>{}).ok());
}

TEST(GoldenMetricsTest, NonFiniteInputsStrictlyFailEveryMetric) {
    const std::vector<double> bad_values{
        std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(),
    };
    const std::vector<double> clean{1.0, -2.0, 0.5, 3.0};
    const std::vector<uint64_t> shape{2, 2};
    const Tolerances loose{
        .max_abs_err = 1e9,
        .max_rel_l2_err = 1e9,
        .min_cosine_similarity = -1.0,
        .max_kld = 1e9,
    };

    for (double bad : bad_values) {
        std::vector<double> poisoned = clean;
        poisoned[2] = bad;

        EXPECT_FALSE(l2_norm(poisoned).ok());

        EXPECT_FALSE(max_abs_err(poisoned, clean).ok());
        EXPECT_FALSE(max_abs_err(clean, poisoned).ok());

        EXPECT_FALSE(cosine_similarity(poisoned, clean).ok());
        EXPECT_FALSE(cosine_similarity(clean, poisoned).ok());

        EXPECT_FALSE(rel_l2_err(poisoned, clean).ok());
        EXPECT_FALSE(rel_l2_err(clean, poisoned).ok());

        EXPECT_FALSE(kld(poisoned, clean, shape).ok());
        EXPECT_FALSE(kld(clean, poisoned, shape).ok());

        EXPECT_FALSE(compare_tensors(poisoned, clean, shape, loose).passed);
        EXPECT_FALSE(compare_tensors(clean, poisoned, shape, loose).passed);
    }
}

TEST(GoldenMetricsTest, DiagnosticsPreserveDoublePrecision) {
    const std::vector<double> ref{1.0, 0.0};
    const std::vector<double> got{1.0, 1e-5};
    const std::vector<uint64_t> shape{2};
    const Tolerances tol{
        .max_abs_err = 1.0,
        .max_rel_l2_err = 1.0,
        .min_cosine_similarity = 1.0,
    };
    const CompareReport report = compare_tensors(ref, got, shape, tol);
    EXPECT_FALSE(report.passed);
    EXPECT_EQ(report.error.find("cosine_similarity 1 < 1"), std::string::npos) << report.error;
    EXPECT_NE(report.error.find("0.9999999999"), std::string::npos) << report.error;
}

TEST(SafetensorsOpenTest, RejectsTruncatedAndInvalidHeaders) {
    ScopedTempDir tmp;

    // 0-byte file
    const auto empty_path = tmp.path / "empty.safetensors";
    write_raw_bytes(empty_path, {});
    EXPECT_FALSE(SafetensorsFile::open(empty_path).ok());

    // < 8-byte file
    const auto short_path = tmp.path / "short.safetensors";
    const std::array<std::byte, 5> five_bytes{};
    write_raw_bytes(short_path, five_bytes);
    EXPECT_FALSE(SafetensorsFile::open(short_path).ok());

    // header_len == 0
    const auto zero_hdr = tmp.path / "zero_hdr.safetensors";
    write_safetensors_raw(zero_hdr, 0U, "{}", {});
    EXPECT_FALSE(SafetensorsFile::open(zero_hdr).ok());

    // header_len > file_size - 8
    const auto oversized_hdr = tmp.path / "oversized_hdr.safetensors";
    write_safetensors_raw(oversized_hdr, 1024U, "{}", {});
    EXPECT_FALSE(SafetensorsFile::open(oversized_hdr).ok());

    // header_len == UINT64_MAX (guards against 8 + header_len integer wraparound)
    const auto wrap_hdr = tmp.path / "wrap_hdr.safetensors";
    write_safetensors_raw(wrap_hdr, std::numeric_limits<uint64_t>::max(), "{}", {});
    EXPECT_FALSE(SafetensorsFile::open(wrap_hdr).ok());

    // Malformed JSON header
    const auto bad_json = tmp.path / "bad_json.safetensors";
    const std::string broken = "{not-valid-json";
    write_safetensors_raw(bad_json, broken.size(), broken, {});
    EXPECT_FALSE(SafetensorsFile::open(bad_json).ok());

    // 101 MiB sparse file with header_len = 100 MiB + 1 must be rejected without OOM.
    constexpr uint64_t kOversizedHeaderLen = (100ULL * 1024ULL * 1024ULL) + 1ULL;
    constexpr uint64_t kSparseFileSize = 101ULL * 1024ULL * 1024ULL;
    const auto sparse_path = tmp.path / "sparse_oversized_hdr.safetensors";
    const int fd = ::open(sparse_path.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    ASSERT_GE(fd, 0);
    ASSERT_EQ(::ftruncate(fd, static_cast<off_t>(kSparseFileSize)), 0);
    ASSERT_EQ(::pwrite(fd, &kOversizedHeaderLen, sizeof(kOversizedHeaderLen), 0),
              static_cast<ssize_t>(sizeof(kOversizedHeaderLen)));
    ::close(fd);
    EXPECT_FALSE(SafetensorsFile::open(sparse_path).ok());
}

TEST(SafetensorsOpenTest, SkipsMetadataAndReadsValidTensor) {
    ScopedTempDir tmp;
    const auto valid_path = tmp.path / "with_meta.safetensors";

    const nlohmann::json header = {
        {"__metadata__", {{"format", "pt"}, {"source", "unit-test"}}},
        {"w", {{"dtype", "F32"}, {"shape", {2}}, {"data_offsets", {0, 8}}}},
    };
    const std::string header_str = header.dump();
    const std::array<float, 2> payload{1.5F, -3.25F};
    write_safetensors_raw(valid_path, header_str.size(), header_str,
                          std::as_bytes(std::span<const float>(payload)));

    const auto sf_res = SafetensorsFile::open(valid_path);
    ASSERT_TRUE(sf_res.ok()) << sf_res.error;
    EXPECT_EQ(sf_res.value->tensors().size(), 1U);
    EXPECT_EQ(sf_res.value->find("__metadata__"), nullptr);
    ASSERT_NE(sf_res.value->find("w"), nullptr);

    const auto vals = sf_res.value->read_f32("w");
    ASSERT_TRUE(vals.ok()) << vals.error;
    ASSERT_EQ(vals.value->size(), 2U);
    EXPECT_FLOAT_EQ((*vals.value)[0], 1.5F);
    EXPECT_FLOAT_EQ((*vals.value)[1], -3.25F);
}

TEST(SafetensorsOpenTest, RejectsInvalidOffsetsByteLengthAndShapeOverflow) {
    ScopedTempDir tmp;
    const std::array<std::byte, 8> payload8{};

    // begin_off > end_off
    {
        const auto p = tmp.path / "reversed_offsets.safetensors";
        const std::string hdr =
            nlohmann::json({{"t", {{"dtype", "F32"}, {"shape", {1}}, {"data_offsets", {8, 4}}}}})
                .dump();
        write_safetensors_raw(p, hdr.size(), hdr, payload8);
        EXPECT_FALSE(SafetensorsFile::open(p).ok());
    }

    // end_off > data_section_size
    {
        const auto p = tmp.path / "oob_offsets.safetensors";
        const std::string hdr =
            nlohmann::json({{"t", {{"dtype", "F32"}, {"shape", {4}}, {"data_offsets", {0, 16}}}}})
                .dump();
        write_safetensors_raw(p, hdr.size(), hdr, payload8);
        EXPECT_FALSE(SafetensorsFile::open(p).ok());
    }

    // Byte-length mismatch against shape * dtype_size (shape [4] F32 = 16 B, offsets cover 8 B)
    {
        const auto p = tmp.path / "nbytes_mismatch.safetensors";
        const std::string hdr =
            nlohmann::json({{"t", {{"dtype", "F32"}, {"shape", {4}}, {"data_offsets", {0, 8}}}}})
                .dump();
        write_safetensors_raw(p, hdr.size(), hdr, payload8);
        EXPECT_FALSE(SafetensorsFile::open(p).ok());
    }

    // Shape dimension multiplication overflow (2^32 * 2^32 = 2^64)
    {
        const auto p = tmp.path / "shape_mul_overflow.safetensors";
        const std::string hdr = nlohmann::json({{"t",
                                                 {{"dtype", "F32"},
                                                  {"shape", {uint64_t{1} << 32, uint64_t{1} << 32}},
                                                  {"data_offsets", {0, 0}}}}})
                                    .dump();
        write_safetensors_raw(p, hdr.size(), hdr, {});
        EXPECT_FALSE(SafetensorsFile::open(p).ok());
    }

    // Element count * dtype_size overflow (2^62 * 4 = 2^64)
    {
        const auto p = tmp.path / "nbytes_mul_overflow.safetensors";
        const std::string hdr =
            nlohmann::json(
                {{"t",
                  {{"dtype", "F32"}, {"shape", {uint64_t{1} << 62}}, {"data_offsets", {0, 0}}}}})
                .dump();
        write_safetensors_raw(p, hdr.size(), hdr, {});
        EXPECT_FALSE(SafetensorsFile::open(p).ok());
    }
}

TEST(SafetensorsOpenTest, MoveAssignTensorBytesAndMissingLookups) {
    ScopedTempDir tmp;
    EXPECT_FALSE(SafetensorsFile::open(tmp.path / "does_not_exist.safetensors").ok());
    EXPECT_FALSE(SafetensorsFile::open(tmp.path).ok());

    const auto bad_entry = tmp.path / "bad_entry.safetensors";
    const std::string bad_hdr = nlohmann::json({{"t", 123}}).dump();
    write_safetensors_raw(bad_entry, bad_hdr.size(), bad_hdr, {});
    EXPECT_FALSE(SafetensorsFile::open(bad_entry).ok());

    const auto bad_dtype = tmp.path / "bad_dtype.safetensors";
    const std::string dtype_hdr =
        nlohmann::json(
            {{"t", {{"dtype", "INVALID_DTYPE"}, {"shape", {1}}, {"data_offsets", {0, 1}}}}})
            .dump();
    write_safetensors_raw(bad_dtype, dtype_hdr.size(), dtype_hdr, {});
    EXPECT_FALSE(SafetensorsFile::open(bad_dtype).ok());

    const auto valid_path = tmp.path / "valid.safetensors";
    const std::string valid_hdr =
        nlohmann::json({{"w", {{"dtype", "F32"}, {"shape", {2}}, {"data_offsets", {0, 8}}}}})
            .dump();
    const std::array<float, 2> payload{1.0F, 2.0F};
    write_safetensors_raw(valid_path, valid_hdr.size(), valid_hdr,
                          std::as_bytes(std::span<const float>(payload)));

    auto opened = SafetensorsFile::open(valid_path);
    ASSERT_TRUE(opened.ok()) << opened.error;
    SafetensorsFile moved;
    moved = std::move(*opened.value);
    EXPECT_GT(moved.file_size(), 8U);
    EXPECT_EQ(moved.data_section_offset(), 8U + valid_hdr.size());

    const auto raw = moved.tensor_bytes("w");
    ASSERT_TRUE(raw.ok()) << raw.error;
    EXPECT_EQ(raw.value->size(), 8U);
    EXPECT_FALSE(moved.tensor_bytes("absent").ok());
    EXPECT_FALSE(moved.read_f32("absent").ok());
    EXPECT_FALSE(moved.read_f64("absent").ok());
}

TEST(GoldenPackageTest, RejectsInvalidManifestHeadersAndPaths) {
    ScopedTempDir tmp;
    EXPECT_FALSE(GoldenPackage::open(tmp.path / "missing_dir").ok());
    EXPECT_FALSE(GoldenPackage::open(tmp.path).ok());

    auto write_manifest = [&](const std::string& content) {
        std::ofstream out(tmp.path / "manifest.json", std::ios::binary | std::ios::trunc);
        out << content;
    };

    write_manifest("{broken");
    EXPECT_FALSE(GoldenPackage::open(tmp.path).ok());

    write_manifest(nlohmann::json({{"schema_version", 2}}).dump());
    EXPECT_FALSE(GoldenPackage::open(tmp.path).ok());

    write_manifest(nlohmann::json({{"schema_version", 1}, {"repo_id", ""}}).dump());
    EXPECT_FALSE(GoldenPackage::open(tmp.path).ok());

    write_manifest(
        nlohmann::json({{"schema_version", 1}, {"repo_id", "r"}, {"revision", ""}}).dump());
    EXPECT_FALSE(GoldenPackage::open(tmp.path).ok());

    write_manifest(nlohmann::json({{"schema_version", 1},
                                   {"repo_id", "r"},
                                   {"revision", "1"},
                                   {"files_sha256", nlohmann::json::object()}})
                       .dump());
    EXPECT_FALSE(GoldenPackage::open(tmp.path).ok());

    write_manifest(nlohmann::json({{"schema_version", 1},
                                   {"repo_id", "r"},
                                   {"revision", "1"},
                                   {"files_sha256", {{"a.safetensors", "not-hex"}}}})
                       .dump());
    EXPECT_FALSE(GoldenPackage::open(tmp.path).ok());

    const std::string fake_hex(64, 'a');
    write_manifest(nlohmann::json({{"schema_version", 1},
                                   {"repo_id", "r"},
                                   {"revision", "1"},
                                   {"files_sha256", {{"../escape.safetensors", fake_hex}}}})
                       .dump());
    EXPECT_FALSE(GoldenPackage::open(tmp.path).ok());
}

TEST(GoldenPackageTest, RejectsInvalidTensorEntriesAndMissingLookups) {
    ScopedTempDir tmp;
    const auto sf_path = tmp.path / "t.safetensors";
    const std::string sf_hdr =
        nlohmann::json({{"w", {{"dtype", "F32"}, {"shape", {2}}, {"data_offsets", {0, 8}}}}})
            .dump();
    const std::array<float, 2> payload{1.0F, 2.0F};
    write_safetensors_raw(sf_path, sf_hdr.size(), sf_hdr,
                          std::as_bytes(std::span<const float>(payload)));
    const auto hash = sha256_file(sf_path);
    ASSERT_TRUE(hash.ok());

    auto manifest_with_tensors = [&](const nlohmann::json& tensors_arr) {
        std::ofstream out(tmp.path / "manifest.json", std::ios::binary | std::ios::trunc);
        out << nlohmann::json({{"schema_version", 1},
                               {"repo_id", "r"},
                               {"revision", "1"},
                               {"files_sha256", {{"t.safetensors", *hash.value}}},
                               {"tensors", tensors_arr}})
                   .dump();
    };

    manifest_with_tensors(nlohmann::json::array());
    EXPECT_FALSE(GoldenPackage::open(tmp.path).ok());

    manifest_with_tensors(nlohmann::json::array({123}));
    EXPECT_FALSE(GoldenPackage::open(tmp.path).ok());

    manifest_with_tensors(nlohmann::json::array(
        {{{"name", "w"}, {"file", "other.safetensors"}, {"dtype", "F32"}, {"shape", {2}}}}));
    EXPECT_FALSE(GoldenPackage::open(tmp.path).ok());

    manifest_with_tensors(nlohmann::json::array(
        {{{"name", "w"}, {"file", "t.safetensors"}, {"dtype", "I8"}, {"shape", {2}}}}));
    EXPECT_FALSE(GoldenPackage::open(tmp.path).ok());

    manifest_with_tensors(nlohmann::json::array(
        {{{"name", "w"}, {"file", "t.safetensors"}, {"dtype", "F32"}, {"shape", {-1}}}}));
    EXPECT_FALSE(GoldenPackage::open(tmp.path).ok());

    manifest_with_tensors(nlohmann::json::array(
        {{{"name", "missing"}, {"file", "t.safetensors"}, {"dtype", "F32"}, {"shape", {2}}}}));
    EXPECT_FALSE(GoldenPackage::open(tmp.path).ok());

    manifest_with_tensors(nlohmann::json::array(
        {{{"name", "w"}, {"file", "t.safetensors"}, {"dtype", "F16"}, {"shape", {2}}}}));
    EXPECT_FALSE(GoldenPackage::open(tmp.path).ok());

    manifest_with_tensors(nlohmann::json::array(
        {{{"name", "w"}, {"file", "t.safetensors"}, {"dtype", "F32"}, {"shape", {3}}}}));
    EXPECT_FALSE(GoldenPackage::open(tmp.path).ok());

    manifest_with_tensors(nlohmann::json::array(
        {{{"name", "w"}, {"file", "t.safetensors"}, {"dtype", "F32"}, {"shape", {2}}},
         {{"name", "w"}, {"file", "t.safetensors"}, {"dtype", "F32"}, {"shape", {2}}}}));
    EXPECT_FALSE(GoldenPackage::open(tmp.path).ok());

    manifest_with_tensors(nlohmann::json::array(
        {{{"name", "w"}, {"file", "t.safetensors"}, {"dtype", "F32"}, {"shape", {2}}}}));
    const auto pkg = GoldenPackage::open(tmp.path);
    ASSERT_TRUE(pkg.ok()) << pkg.error;
    EXPECT_FALSE(pkg.value->read_f32("absent").ok());
    EXPECT_FALSE(pkg.value->read_f64("absent").ok());
}

TEST(HashTest, Sha256FileRejectsFifoWithoutBlockingDirectoryAndUnreadableFile) {
    ScopedTempDir tmp;

    // Directory is not a regular file.
    const auto dir_res = sha256_file(tmp.path);
    EXPECT_FALSE(dir_res.ok());
    EXPECT_NE(dir_res.error.find("not a regular file"), std::string::npos) << dir_res.error;

    // FIFO must be rejected immediately via O_NONBLOCK without hanging.
    const auto fifo_path = tmp.path / "test_pipe.fifo";
    ASSERT_EQ(::mkfifo(fifo_path.c_str(), 0600), 0);
    const auto fifo_res = sha256_file(fifo_path);
    EXPECT_FALSE(fifo_res.ok());
    EXPECT_NE(fifo_res.error.find("not a regular file"), std::string::npos) << fifo_res.error;

    // Unreadable file fails cleanly on open.
    if (::geteuid() != 0U) {
        const auto locked = tmp.path / "locked.bin";
        {
            std::ofstream out(locked, std::ios::binary);
            out << "secret";
        }
        ASSERT_EQ(::chmod(locked.c_str(), 0000), 0);
        const auto locked_res = sha256_file(locked);
        (void)::chmod(locked.c_str(), 0600);
        EXPECT_FALSE(locked_res.ok());
    }
}

TEST(GoldenPackageTest, ReadI32AndTypeMismatchGuards) {
    ScopedTempDir tmp;
    const auto sf_path = tmp.path / "eval.safetensors";

    const std::array<int32_t, 6> ids{
        2, 105, -7, 0, std::numeric_limits<int32_t>::max(), std::numeric_limits<int32_t>::min()};
    const std::array<float, 2> lps{-0.5F, -1.25F};

    const size_t ids_bytes = ids.size() * sizeof(int32_t);
    const size_t lps_bytes = lps.size() * sizeof(float);
    std::vector<std::byte> payload(ids_bytes + lps_bytes);
    std::memcpy(payload.data(), ids.data(), ids_bytes);
    std::memcpy(payload.data() + ids_bytes, lps.data(), lps_bytes);

    const std::string sf_hdr =
        nlohmann::json(
            {
                {"prompt_token_ids",
                 {{"dtype", "I32"}, {"shape", {6}}, {"data_offsets", {0, ids_bytes}}}},
                {"empty_i32",
                 {{"dtype", "I32"}, {"shape", {0}}, {"data_offsets", {ids_bytes, ids_bytes}}}},
                {"ref_target_logprobs",
                 {{"dtype", "F32"},
                  {"shape", {2}},
                  {"data_offsets", {ids_bytes, ids_bytes + lps_bytes}}}},
            })
            .dump();
    write_safetensors_raw(sf_path, sf_hdr.size(), sf_hdr, payload);
    const auto hash = sha256_file(sf_path);
    ASSERT_TRUE(hash.ok()) << hash.error;

    write_json(tmp.path / "manifest.json",
               nlohmann::json({{"schema_version", 1},
                               {"repo_id", "warp/i32-test"},
                               {"revision", "v0"},
                               {"files_sha256", {{"eval.safetensors", *hash.value}}},
                               {"tensors",
                                {{{"name", "prompt_token_ids"},
                                  {"file", "eval.safetensors"},
                                  {"dtype", "I32"},
                                  {"shape", {6}}},
                                 {{"name", "empty_i32"},
                                  {"file", "eval.safetensors"},
                                  {"dtype", "I32"},
                                  {"shape", {0}}},
                                 {{"name", "ref_target_logprobs"},
                                  {"file", "eval.safetensors"},
                                  {"dtype", "F32"},
                                  {"shape", {2}}}}}}));

    const auto pkg_res = GoldenPackage::open(tmp.path);
    ASSERT_TRUE(pkg_res.ok()) << pkg_res.error;
    const GoldenPackage& pkg = *pkg_res.value;

    const GoldenTensorEntry* ids_entry = pkg.find_tensor("prompt_token_ids");
    ASSERT_NE(ids_entry, nullptr);
    EXPECT_EQ(ids_entry->dtype, DType::I32);

    const auto got_ids = pkg.read_i32("prompt_token_ids");
    ASSERT_TRUE(got_ids.ok()) << got_ids.error;
    EXPECT_EQ(*got_ids.value, (std::vector<int32_t>(ids.begin(), ids.end())));

    const auto got_empty = pkg.read_i32("empty_i32");
    ASSERT_TRUE(got_empty.ok()) << got_empty.error;
    EXPECT_TRUE(got_empty.value->empty());

    // Float reads on I32 and I32 reads on F32/absent tensors must fail cleanly.
    EXPECT_FALSE(pkg.read_f32("prompt_token_ids").ok());
    EXPECT_FALSE(pkg.read_f64("prompt_token_ids").ok());
    EXPECT_FALSE(pkg.read_i32("ref_target_logprobs").ok());
    EXPECT_FALSE(pkg.read_i32("absent").ok());
}

// Writes a two-shard golden fixture carrying U8, empty U8, F64, and F32 tensors plus manifest.json.
void write_u8_f64_multi_shard_fixture(const std::filesystem::path& root,
                                      std::span<const uint8_t> raw_codes,
                                      std::span<const double> ref_f64,
                                      std::span<const float> shard_b_vals) {
    const auto shard_a_path = root / "layer_00.safetensors";
    const auto shard_b_path = root / "layer_01.safetensors";

    // Pack shard A with U8 scales, an empty U8 tensor, and an F64 oracle tensor.
    const size_t u8_bytes = raw_codes.size();
    const size_t f64_bytes = ref_f64.size() * sizeof(double);
    std::vector<std::byte> payload_a(u8_bytes + f64_bytes);
    std::memcpy(payload_a.data(), raw_codes.data(), u8_bytes);
    std::memcpy(payload_a.data() + u8_bytes, ref_f64.data(), f64_bytes);

    const std::string hdr_a =
        nlohmann::json(
            {
                {"scales_u8",
                 {{"dtype", "U8"}, {"shape", {2, 3}}, {"data_offsets", {0, u8_bytes}}}},
                {"empty_u8",
                 {{"dtype", "U8"}, {"shape", {0}}, {"data_offsets", {u8_bytes, u8_bytes}}}},
                {"oracle_f64",
                 {{"dtype", "F64"},
                  {"shape", {3}},
                  {"data_offsets", {u8_bytes, u8_bytes + f64_bytes}}}},
            })
            .dump();
    write_safetensors_raw(shard_a_path, hdr_a.size(), hdr_a, payload_a);

    // Pack shard B with a separate F32 tensor so multi-shard manifest lookup and hashing are tested.
    const std::string hdr_b =
        nlohmann::json({{"scale_f32",
                         {{"dtype", "F32"},
                          {"shape", {2}},
                          {"data_offsets", {0, shard_b_vals.size() * sizeof(float)}}}}})
            .dump();
    write_safetensors_raw(shard_b_path, hdr_b.size(), hdr_b, std::as_bytes(shard_b_vals));

    const auto hash_a = sha256_file(shard_a_path);
    const auto hash_b = sha256_file(shard_b_path);
    ASSERT_TRUE(hash_a.ok()) << hash_a.error;
    ASSERT_TRUE(hash_b.ok()) << hash_b.error;

    write_json(root / "manifest.json", nlohmann::json({{"schema_version", 1},
                                                       {"repo_id", "warp/quant-u8-f64-test"},
                                                       {"revision", "v0.2-s1"},
                                                       {"files_sha256",
                                                        {{"layer_00.safetensors", *hash_a.value},
                                                         {"layer_01.safetensors", *hash_b.value}}},
                                                       {"tensors",
                                                        {{{"name", "scales_u8"},
                                                          {"file", "layer_00.safetensors"},
                                                          {"dtype", "U8"},
                                                          {"shape", {2, 3}}},
                                                         {{"name", "empty_u8"},
                                                          {"file", "layer_00.safetensors"},
                                                          {"dtype", "U8"},
                                                          {"shape", {0}}},
                                                         {{"name", "oracle_f64"},
                                                          {"file", "layer_00.safetensors"},
                                                          {"dtype", "F64"},
                                                          {"shape", {3}}},
                                                         {{"name", "scale_f32"},
                                                          {"file", "layer_01.safetensors"},
                                                          {"dtype", "F32"},
                                                          {"shape", {2}}}}}}));
}

// Verifies U8/F64/F32 reads across two shards, dtype guards, and tamper detection on shard B.
TEST(GoldenPackageTest, ReadU8F64MultiShardAndTypeMismatchGuards) {
    ScopedTempDir tmp;
    const std::array<uint8_t, 6> raw_codes{0x00U, 0x01U, 0x38U, 0x7EU, 0x7FU, 0xFFU};
    const std::array<double, 3> ref_f64{1.0 + 1e-12, -3.141592653589793, 0.001953125};
    const std::array<float, 2> shard_b_vals{448.0F, -6.0F};
    ASSERT_NO_FATAL_FAILURE(
        write_u8_f64_multi_shard_fixture(tmp.path, raw_codes, ref_f64, shard_b_vals));

    // Open package and verify tensor metadata across both shards.
    const auto pkg_res = GoldenPackage::open(tmp.path);
    ASSERT_TRUE(pkg_res.ok()) << pkg_res.error;
    const GoldenPackage& pkg = *pkg_res.value;

    EXPECT_EQ(pkg.files_sha256().size(), 2U);
    ASSERT_NE(pkg.find_tensor("scales_u8"), nullptr);
    EXPECT_EQ(pkg.find_tensor("scales_u8")->dtype, DType::U8);
    ASSERT_NE(pkg.find_tensor("oracle_f64"), nullptr);
    EXPECT_EQ(pkg.find_tensor("oracle_f64")->dtype, DType::F64);

    // Verify exact U8, empty U8, F64, narrowed F32, and second-shard F32 reads.
    const auto got_u8 = pkg.read_u8("scales_u8");
    ASSERT_TRUE(got_u8.ok()) << got_u8.error;
    EXPECT_EQ(*got_u8.value, (std::vector<uint8_t>(raw_codes.begin(), raw_codes.end())));

    const auto got_empty_u8 = pkg.read_u8("empty_u8");
    ASSERT_TRUE(got_empty_u8.ok()) << got_empty_u8.error;
    EXPECT_TRUE(got_empty_u8.value->empty());

    const auto got_f64 = pkg.read_f64("oracle_f64");
    ASSERT_TRUE(got_f64.ok()) << got_f64.error;
    ASSERT_EQ(got_f64.value->size(), ref_f64.size());
    for (size_t i = 0; i < ref_f64.size(); ++i) {
        EXPECT_DOUBLE_EQ((*got_f64.value)[i], ref_f64[i]);
    }

    const auto narrowed_f32 = pkg.read_f32("oracle_f64");
    ASSERT_TRUE(narrowed_f32.ok()) << narrowed_f32.error;
    EXPECT_FLOAT_EQ((*narrowed_f32.value)[2], 0.001953125F);

    const auto got_shard_b = pkg.read_f32("scale_f32");
    ASSERT_TRUE(got_shard_b.ok()) << got_shard_b.error;
    EXPECT_FLOAT_EQ((*got_shard_b.value)[0], 448.0F);
    EXPECT_FLOAT_EQ((*got_shard_b.value)[1], -6.0F);

    // Type-mismatch and missing-tensor guards must reject cross-dtype reads.
    EXPECT_FALSE(pkg.read_f32("scales_u8").ok());
    EXPECT_FALSE(pkg.read_f64("scales_u8").ok());
    EXPECT_FALSE(pkg.read_i32("scales_u8").ok());
    EXPECT_FALSE(pkg.read_u8("oracle_f64").ok());
    EXPECT_FALSE(pkg.read_u8("scale_f32").ok());
    EXPECT_FALSE(pkg.read_u8("absent").ok());

    // Negative control: corrupting a byte in the second shard fails SHA-256 verification.
    const auto shard_b_path = tmp.path / "layer_01.safetensors";
    std::fstream f(shard_b_path, std::ios::in | std::ios::out | std::ios::binary);
    ASSERT_TRUE(f.is_open());
    f.seekg(-1, std::ios::end);
    char last_byte = 0;
    f.read(&last_byte, 1);
    last_byte ^= 0x01;
    f.seekp(-1, std::ios::end);
    f.write(&last_byte, 1);
    f.close();
    EXPECT_FALSE(GoldenPackage::open(tmp.path).ok());
}

TEST(GoldenMetricsTest, PplFromLogprobsAndValidation) {
    const std::vector<double> lps{-std::log(2.0), -std::log(4.0)};
    const auto ppl = ppl_from_logprobs(lps);
    ASSERT_TRUE(ppl.ok()) << ppl.error;
    EXPECT_NEAR(*ppl.value, std::sqrt(8.0), 1e-14);

    // Tiny positive rounding jitter within 1e-6 clamps cleanly to PPL = 1.0.
    const std::vector<double> jitter{0.0, 5e-7};
    const auto jitter_ppl = ppl_from_logprobs(jitter);
    ASSERT_TRUE(jitter_ppl.ok()) << jitter_ppl.error;
    EXPECT_DOUBLE_EQ(*jitter_ppl.value, 1.0);

    // Negative controls: empty, positive logprob > 1e-6, NaN, Inf, and exp overflow.
    EXPECT_FALSE(ppl_from_logprobs(std::vector<double>{}).ok());
    EXPECT_FALSE(ppl_from_logprobs(std::vector<double>{-0.1, 1e-3}).ok());
    EXPECT_FALSE(
        ppl_from_logprobs(std::vector<double>{-0.1, std::numeric_limits<double>::quiet_NaN()})
            .ok());
    EXPECT_FALSE(
        ppl_from_logprobs(std::vector<double>{-0.1, -std::numeric_limits<double>::infinity()})
            .ok());
    EXPECT_FALSE(ppl_from_logprobs(std::vector<double>{-1000.0}).ok());
}

TEST(GoldenMetricsTest, ForcedScoreAgreementPassFailQuantilesAndRedControls) {
    const std::vector<double> ref{-1.0, -2.0, -0.5, -1.5};

    // Exact match.
    const ForcedScoreReport exact = forced_score_agreement(ref, ref);
    EXPECT_TRUE(exact.passed) << exact.error;
    EXPECT_DOUBLE_EQ(exact.abs_delta_nats.mean, 0.0);
    EXPECT_DOUBLE_EQ(exact.abs_delta_nats.p95, 0.0);
    EXPECT_DOUBLE_EQ(exact.abs_delta_nats.p99, 0.0);
    EXPECT_DOUBLE_EQ(exact.abs_delta_nats.max, 0.0);
    EXPECT_DOUBLE_EQ(exact.mean_signed_delta_nats, 0.0);
    EXPECT_NEAR(exact.ref_ppl, std::exp(1.25), 1e-14);
    EXPECT_DOUBLE_EQ(exact.got_ppl, exact.ref_ppl);

    // Pass strictly below 0.05.
    const std::vector<double> near_got{-1.02, -2.02, -0.52, -1.52};
    const ForcedScoreReport pass_rep = forced_score_agreement(ref, near_got, 0.05);
    EXPECT_TRUE(pass_rep.passed) << pass_rep.error;
    EXPECT_NEAR(pass_rep.abs_delta_nats.mean, 0.02, 1e-15);
    EXPECT_NEAR(pass_rep.mean_signed_delta_nats, -0.02, 1e-15);

    // Red-control: exact boundary == 0.05 (using zero-baseline ref so -0.05 - 0.0 == -0.05
    // bit-exact in IEEE-754) and above 0.05 must both fail (strict <).
    const std::vector<double> boundary_ref{0.0, 0.0};
    const std::vector<double> boundary_got{-0.05, -0.05};
    const ForcedScoreReport boundary_rep = forced_score_agreement(boundary_ref, boundary_got, 0.05);
    EXPECT_FALSE(boundary_rep.passed);
    EXPECT_DOUBLE_EQ(boundary_rep.abs_delta_nats.mean, 0.05);
    EXPECT_FALSE(boundary_rep.error.empty());

    const std::vector<double> bad_got{-1.06, -2.06, -0.56, -1.56};
    const ForcedScoreReport bad_rep = forced_score_agreement(ref, bad_got, 0.05);
    EXPECT_FALSE(bad_rep.passed);
    EXPECT_NEAR(bad_rep.abs_delta_nats.mean, 0.06, 1e-15);

    // Tail percentiles p95 / p99 / max on 101 samples (deltas 0.0000 .. 0.0500 step 0.0005).
    std::vector<double> q_ref(101U, -2.0);
    std::vector<double> q_got(101U, -2.0);
    for (size_t i = 0; i < 101U; ++i) {
        q_got[i] = q_ref[i] - (static_cast<double>(i) * 0.0005);
    }
    const ForcedScoreReport q_rep = forced_score_agreement(q_ref, q_got, 0.05);
    EXPECT_TRUE(q_rep.passed) << q_rep.error;
    EXPECT_NEAR(q_rep.abs_delta_nats.mean, 0.025, 1e-14);
    EXPECT_NEAR(q_rep.abs_delta_nats.p95, 0.0475, 1e-14);
    EXPECT_NEAR(q_rep.abs_delta_nats.p99, 0.0495, 1e-14);
    EXPECT_NEAR(q_rep.abs_delta_nats.max, 0.05, 1e-14);

    // Negative controls: empty, size mismatch, NaN, positive logprob, invalid threshold.
    EXPECT_FALSE(forced_score_agreement(std::vector<double>{}, std::vector<double>{}).passed);
    EXPECT_FALSE(forced_score_agreement(ref, std::vector<double>{-1.0, -2.0}).passed);
    EXPECT_FALSE(
        forced_score_agreement(
            ref, std::vector<double>{-1.0, std::numeric_limits<double>::quiet_NaN(), -0.5, -1.5})
            .passed);
    EXPECT_FALSE(forced_score_agreement(ref, std::vector<double>{0.2, -2.0, -0.5, -1.5}).passed);
    EXPECT_FALSE(forced_score_agreement(ref, ref, 0.0).passed);
    EXPECT_FALSE(forced_score_agreement(ref, ref, -0.05).passed);
}

TEST(GoldenMetricsTest, DistributionAgreementExactNearTieAndKldFailure) {
    // Exact match with large shift verifies stable FP64 log_softmax.
    const std::vector<float> ref_exact{1000.0F, 998.0F,  997.0F,  996.0F,
                                       -500.0F, -497.0F, -499.0F, -501.0F};
    const DistributionAgreementReport exact =
        distribution_agreement(ref_exact, ref_exact, 2, 4, 0.05, 1e-3);
    EXPECT_TRUE(exact.passed) << exact.error;
    EXPECT_DOUBLE_EQ(exact.kld_nats.mean, 0.0);
    EXPECT_DOUBLE_EQ(exact.kld_nats.max, 0.0);
    EXPECT_EQ(exact.top1_matches, 2ULL);
    EXPECT_EQ(exact.total_rows, 2ULL);
    EXPECT_DOUBLE_EQ(exact.top1_match_rate, 1.0);

    // Near-tie tolerance: row 0 matches argmax; row 1 flips between tokens within 0.0005.
    const std::vector<float> ref_tie{5.0F, 1.0F, 0.0F, 0.0F, 5.0F, 4.9995F, 0.0F, 0.0F};
    const std::vector<float> got_tie{5.0F, 1.0F, 0.0F, 0.0F, 4.9994F, 5.0F, 0.0F, 0.0F};
    const DistributionAgreementReport tie_ok =
        distribution_agreement(ref_tie, got_tie, 2, 4, 0.05, 1e-3);
    EXPECT_TRUE(tie_ok.passed) << tie_ok.error;
    EXPECT_EQ(tie_ok.top1_matches, 2ULL);
    EXPECT_DOUBLE_EQ(tie_ok.top1_match_rate, 1.0);

    const DistributionAgreementReport tie_strict =
        distribution_agreement(ref_tie, got_tie, 2, 4, 0.05, 1e-4);
    EXPECT_TRUE(tie_strict.passed) << tie_strict.error;
    EXPECT_EQ(tie_strict.top1_matches, 1ULL);
    EXPECT_DOUBLE_EQ(tie_strict.top1_match_rate, 0.5);

    // Red-control KLD failure: row 0 exact (KL=0), row 1 p=[0.5,0.5], q=[0.25,0.75]
    // KL_row1 = 0.5 * ln(4/3) ~= 0.143841 -> mean ~= 0.0719205 >= 0.05.
    const float ln3 = static_cast<float>(std::log(3.0));
    const std::vector<float> ref_kl{2.0F, 0.0F, 0.0F, 0.0F};
    const std::vector<float> got_kl{2.0F, 0.0F, 0.0F, ln3};
    const DistributionAgreementReport kl_fail =
        distribution_agreement(ref_kl, got_kl, 2, 2, 0.05, 1e-3);
    const double expected_row1_kl = 0.5 * std::log(4.0 / 3.0);
    EXPECT_FALSE(kl_fail.passed);
    EXPECT_FALSE(kl_fail.error.empty());
    EXPECT_NEAR(kl_fail.kld_nats.max, expected_row1_kl, 1e-6);
    EXPECT_NEAR(kl_fail.kld_nats.mean, 0.5 * expected_row1_kl, 1e-6);

    // Extreme shift [1e17F, 1e17F] avoids catastrophic cancellation in (x - max) - log(sum_exp).
    const std::vector<float> ref_extreme{1e17F, 1e17F};
    const std::vector<float> got_extreme{0.0F, ln3};
    const DistributionAgreementReport extreme_rep =
        distribution_agreement(ref_extreme, got_extreme, 1, 2, 1.0, 1e-3);
    EXPECT_TRUE(extreme_rep.passed) << extreme_rep.error;
    EXPECT_NEAR(extreme_rep.kld_nats.mean, expected_row1_kl, 1e-6);

    // Negative controls: invalid dims, span mismatch, NaN/Inf, invalid tolerances.
    EXPECT_FALSE(distribution_agreement(ref_kl, got_kl, 0, 2).passed);
    EXPECT_FALSE(distribution_agreement(ref_kl, got_kl, 2, 0).passed);
    EXPECT_FALSE(distribution_agreement(ref_kl, got_kl, 3, 2).passed);
    EXPECT_FALSE(distribution_agreement(
                     ref_kl,
                     std::vector<float>{2.0F, 0.0F, std::numeric_limits<float>::quiet_NaN(), 0.0F},
                     2, 2)
                     .passed);
    EXPECT_FALSE(distribution_agreement(ref_kl, ref_kl, 2, 2, 0.0, 1e-3).passed);
    EXPECT_FALSE(distribution_agreement(ref_kl, ref_kl, 2, 2, 0.05, -1e-3).passed);
}

} // namespace
