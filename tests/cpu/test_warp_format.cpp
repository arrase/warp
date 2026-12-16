#include "warp/hash.hpp"
#include "warp/safetensors.hpp"
#include "warp/warp_format.hpp"
#include "warp/warp_verify.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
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
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace warp {
namespace {

struct ScopedTempDir {
    std::filesystem::path path;

    explicit ScopedTempDir(const std::filesystem::path& base_dir) {
        static std::atomic<uint64_t> counter{0};
        const uint64_t id = counter.fetch_add(1U, std::memory_order_relaxed);
        path = base_dir /
               ("warp_test_format_" + std::to_string(::getpid()) + "_" + std::to_string(id));
        std::filesystem::create_directories(path);
    }

    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }

    ScopedTempDir(const ScopedTempDir&) = delete;
    ScopedTempDir& operator=(const ScopedTempDir&) = delete;
};

void write_safetensors_raw(const std::filesystem::path& p, const nlohmann::json& header,
                           std::span<const std::byte> payload) {
    const std::string hdr = header.dump();
    const uint64_t hdr_len = hdr.size();
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
    out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    if (!payload.empty()) {
        out.write(reinterpret_cast<const char*>(payload.data()),
                  static_cast<std::streamsize>(payload.size()));
    }
}

bool probe_direct_io_supported(const std::filesystem::path& path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    alignas(kWarpAlign4K) std::array<std::byte, kWarpAlign4K> probe_buf{};
    const ssize_t got = ::pread(fd, probe_buf.data(), probe_buf.size(), 0);
    ::close(fd);
    return got == static_cast<ssize_t>(probe_buf.size());
}

size_t count_tmp_files_in_dir(const std::filesystem::path& dir) {
    size_t count = 0;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        if (entry.path().filename().string().find(".tmp.") != std::string::npos) {
            ++count;
        }
    }
    return count;
}

TEST(Crc32cTest, StandardCastagnoliVectorsAndIncremental) {
    EXPECT_EQ(crc32c({}), 0x00000000U);

    const std::string digits = "123456789";
    const auto digits_bytes = std::as_bytes(std::span<const char>(digits.data(), digits.size()));
    EXPECT_EQ(crc32c(digits_bytes), 0xE3069283U);

    // Incremental update must match one-shot.
    const uint32_t part1 = crc32c(digits_bytes.subspan(0, 4), 0U);
    const uint32_t part2 = crc32c(digits_bytes.subspan(4), part1);
    EXPECT_EQ(part2, 0xE3069283U);

    const std::array<uint8_t, 32> zeros{};
    EXPECT_EQ(crc32c(std::as_bytes(std::span<const uint8_t>(zeros))), 0x8A9136AAU);

    std::array<uint8_t, 32> ones{};
    ones.fill(0xFFU);
    EXPECT_EQ(crc32c(std::as_bytes(std::span<const uint8_t>(ones))), 0x62A8AB43U);

    std::array<uint8_t, 32> ascending{};
    std::array<uint8_t, 32> descending{};
    for (uint8_t i = 0; i < 32U; ++i) {
        ascending[i] = i;
        descending[i] = static_cast<uint8_t>(31U - i);
    }
    EXPECT_EQ(crc32c(std::as_bytes(std::span<const uint8_t>(ascending))), 0x46DD794EU);
    EXPECT_EQ(crc32c(std::as_bytes(std::span<const uint8_t>(descending))), 0x113FDB5CU);
}

TEST(Bf16EncodeTest, RoundToNearestEvenAndSpecialValues) {
    EXPECT_EQ(f32_to_bf16(0.0F), 0x0000U);
    EXPECT_EQ(f32_to_bf16(-0.0F), 0x8000U);
    EXPECT_EQ(f32_to_bf16(1.0F), 0x3F80U);
    EXPECT_EQ(f32_to_bf16(-2.5F), 0xC020U);
    EXPECT_EQ(f32_to_bf16(std::numeric_limits<float>::infinity()), 0x7F80U);
    EXPECT_EQ(f32_to_bf16(-std::numeric_limits<float>::infinity()), 0xFF80U);
    EXPECT_TRUE(std::isnan(bf16_to_f32(f32_to_bf16(std::numeric_limits<float>::quiet_NaN()))));

    // Exact midpoint tie-to-even checks.
    // 0x3F808000 -> lsb is 0 -> stays 0x3F80.
    EXPECT_EQ(f32_to_bf16(std::bit_cast<float>(0x3F808000U)), 0x3F80U);
    // 0x3F818000 -> lsb is 1 -> rounds up to 0x3F82.
    EXPECT_EQ(f32_to_bf16(std::bit_cast<float>(0x3F818000U)), 0x3F82U);
    // Strictly above midpoint -> always rounds up.
    EXPECT_EQ(f32_to_bf16(std::bit_cast<float>(0x3F808001U)), 0x3F81U);
}

TEST(F16EncodeTest, RoundToNearestEvenSubnormalsAndSpecialValues) {
    EXPECT_EQ(f32_to_f16(0.0F), 0x0000U);
    EXPECT_EQ(f32_to_f16(-0.0F), 0x8000U);
    EXPECT_EQ(f32_to_f16(1.0F), 0x3C00U);
    EXPECT_EQ(f32_to_f16(-1.0F), 0xBC00U);
    EXPECT_EQ(f32_to_f16(0.1F), 0x2E66U);

    // Max finite F16 (65504.0) and overflow boundaries to +/-Inf.
    EXPECT_EQ(f32_to_f16(65504.0F), 0x7BFFU);
    EXPECT_EQ(f32_to_f16(-65504.0F), 0xFBFFU);
    EXPECT_EQ(f32_to_f16(std::bit_cast<float>(0x477FEFFFU)), 0x7BFFU);
    EXPECT_EQ(f32_to_f16(65520.0F), 0x7C00U);
    EXPECT_EQ(f32_to_f16(-65520.0F), 0xFC00U);
    EXPECT_EQ(f32_to_f16(65536.0F), 0x7C00U);
    EXPECT_EQ(f32_to_f16(-65536.0F), 0xFC00U);
    EXPECT_EQ(f32_to_f16(1e20F), 0x7C00U);
    EXPECT_EQ(f32_to_f16(-1e20F), 0xFC00U);
    EXPECT_EQ(f32_to_f16(std::numeric_limits<float>::infinity()), 0x7C00U);
    EXPECT_EQ(f32_to_f16(-std::numeric_limits<float>::infinity()), 0xFC00U);

    // NaN preservation.
    const uint16_t pos_nan = f32_to_f16(std::numeric_limits<float>::quiet_NaN());
    const uint16_t neg_nan = f32_to_f16(-std::numeric_limits<float>::quiet_NaN());
    EXPECT_TRUE(std::isnan(f16_to_f32(pos_nan)));
    EXPECT_TRUE(std::isnan(f16_to_f32(neg_nan)));
    EXPECT_EQ(pos_nan & 0x7C00U, 0x7C00U);
    EXPECT_NE(pos_nan & 0x03FFU, 0U);

    // Subnormals, underflow to signed zero, and subnormal-to-normal rounding boundary.
    EXPECT_EQ(f32_to_f16(std::ldexp(1.0F, -24)), 0x0001U);
    EXPECT_EQ(f32_to_f16(-std::ldexp(1.0F, -24)), 0x8001U);
    EXPECT_EQ(f32_to_f16(std::ldexp(1.0F, -25)), 0x0000U); // exact half -> even 0
    EXPECT_EQ(f32_to_f16(std::bit_cast<float>(std::bit_cast<uint32_t>(std::ldexp(1.0F, -25)) + 1U)),
              0x0001U);
    EXPECT_EQ(f32_to_f16(std::ldexp(1.5F, -24)), 0x0002U); // tie -> round up to even 2
    EXPECT_EQ(f32_to_f16(std::ldexp(2.5F, -24)), 0x0002U); // tie -> round down to even 2
    EXPECT_EQ(f32_to_f16(std::ldexp(1023.0F, -24)), 0x03FFU);
    EXPECT_EQ(f32_to_f16(std::bit_cast<float>(0x387FDFFFU)), 0x03FFU); // just below norm midpoint
    EXPECT_EQ(f32_to_f16(std::ldexp(1023.5F, -24)), 0x0400U); // tie -> rounds up to min normal
    EXPECT_EQ(f32_to_f16(std::ldexp(1.0F, -14)), 0x0400U);    // min normal
    EXPECT_EQ(f32_to_f16(std::ldexp(1.0F, -30)), 0x0000U);
    EXPECT_EQ(f32_to_f16(-std::ldexp(1.0F, -30)), 0x8000U);

    // Normal RNE half-to-even ties around 1.0 (ULP = 2^-10, half-ULP = 2^-11).
    EXPECT_EQ(f32_to_f16(std::bit_cast<float>(0x3F801000U)), 0x3C00U); // lsb 0 -> round down
    EXPECT_EQ(f32_to_f16(std::bit_cast<float>(0x3F803000U)), 0x3C02U); // lsb 1 -> round up
    EXPECT_EQ(f32_to_f16(std::bit_cast<float>(0x3F801001U)), 0x3C01U); // above midpoint -> round up

    // Exhaustive round-trip across all 65,536 binary16 encodings.
    for (uint32_t raw = 0; raw <= 0xFFFFU; ++raw) {
        const auto bits = static_cast<uint16_t>(raw);
        const float decoded = f16_to_f32(bits);
        const uint16_t reencoded = f32_to_f16(decoded);
        if ((bits & 0x7C00U) == 0x7C00U && (bits & 0x03FFU) != 0U) {
            EXPECT_TRUE(std::isnan(f16_to_f32(reencoded))) << "bits=0x" << std::hex << bits;
        } else {
            EXPECT_EQ(reencoded, bits) << "bits=0x" << std::hex << bits;
        }
    }
}

TEST(WarpFormatTest, ArchIdsAndNamesMatchHfModelTypes) {
    EXPECT_FALSE(is_valid_warp_arch_id(0U));
    EXPECT_TRUE(is_valid_warp_arch_id(1U));
    EXPECT_TRUE(is_valid_warp_arch_id(2U));
    EXPECT_TRUE(is_valid_warp_arch_id(3U));
    EXPECT_TRUE(is_valid_warp_arch_id(4U));
    EXPECT_FALSE(is_valid_warp_arch_id(5U));
    EXPECT_FALSE(is_valid_warp_arch_id(255U));

    EXPECT_EQ(warp_arch_name(WarpArchId::GEMMA4_UNIFIED), "gemma4_unified");
    EXPECT_EQ(warp_arch_name(WarpArchId::GEMMA4), "gemma4");
    EXPECT_EQ(warp_arch_name(WarpArchId::QWEN3_5), "qwen3_5");
    EXPECT_EQ(warp_arch_name(WarpArchId::QWEN4EXP), "qwen4exp");

    ScopedTempDir tmp(std::filesystem::current_path());
    EXPECT_FALSE(WarpWriter::create(tmp.path / "bad_arch.warp", static_cast<WarpArchId>(5U)).ok());

    WarpHeaderBlock block{};
    block.file_header.magic = kWarpMagic;
    block.file_header.version = kWarpVersion;
    block.file_header.arch_id = 5U;
    block.file_header.section_count = 1U;
    block.file_header.file_size = kWarpHeaderSize + kWarpAlign4K;
    std::memcpy(block.sections[0].name.data(), "meta", 4U);
    block.sections[0].offset = kWarpHeaderSize;
    block.sections[0].size = 16U;
    block.sections[0].stored_size = kWarpAlign4K;
    block.sections[0].alignment = kWarpAlign4K;
    const auto sha = compute_header_sha256(block);
    ASSERT_TRUE(sha.ok());
    block.file_header.header_sha256 = *sha.value;
    block.file_header.header_crc32c = compute_header_crc32c(block);
    EXPECT_FALSE(validate_warp_header(block, block.file_header.file_size, true).ok());
}

TEST(SafetensorsExtendedTest, ParsesAllStandardDtypesAndShardedCheckpoint) {
    ScopedTempDir tmp(std::filesystem::current_path());

    struct DtypeCase {
        const char* name;
        DType dtype;
        size_t bytes;
    };
    const std::array<DtypeCase, 15> all_dtypes{{
        {"F32", DType::F32, 4U},
        {"BF16", DType::BF16, 2U},
        {"F16", DType::F16, 2U},
        {"F64", DType::F64, 8U},
        {"I64", DType::I64, 8U},
        {"I32", DType::I32, 4U},
        {"I16", DType::I16, 2U},
        {"I8", DType::I8, 1U},
        {"U64", DType::U64, 8U},
        {"U32", DType::U32, 4U},
        {"U16", DType::U16, 2U},
        {"U8", DType::U8, 1U},
        {"BOOL", DType::BOOL, 1U},
        {"F8_E4M3", DType::F8_E4M3, 1U},
        {"F8_E5M2", DType::F8_E5M2, 1U},
    }};

    nlohmann::json shard0_hdr = nlohmann::json::object();
    std::vector<std::byte> shard0_payload;
    uint64_t off = 0;
    for (const auto& dc : all_dtypes) {
        EXPECT_EQ(parse_dtype(dc.name), dc.dtype);
        EXPECT_EQ(dtype_name(dc.dtype), dc.name);
        EXPECT_EQ(dtype_size(dc.dtype), dc.bytes);
        const std::string tname = std::string("t_") + dc.name;
        shard0_hdr[tname] = {
            {"dtype", dc.name},
            {"shape", {2}},
            {"data_offsets", {off, off + (2U * dc.bytes)}},
        };
        off += 2U * dc.bytes;
    }
    shard0_payload.resize(static_cast<size_t>(off), std::byte{0});

    // Write actual F64 values {1.25, -3.5} at t_F64 offset.
    const uint64_t f64_off = shard0_hdr["t_F64"]["data_offsets"][0].get<uint64_t>();
    const std::array<double, 2> f64_vals{1.25, -3.5};
    std::memcpy(shard0_payload.data() + f64_off, f64_vals.data(), sizeof(f64_vals));

    const auto shard0_path = tmp.path / "model-00001-of-00002.safetensors";
    write_safetensors_raw(shard0_path, shard0_hdr, shard0_payload);

    // Second shard with an F32 tensor.
    const std::array<float, 4> f32_vals{1.0F, 2.0F, 3.0F, 4.0F};
    const nlohmann::json shard1_hdr = {
        {"layer.weight", {{"dtype", "F32"}, {"shape", {2, 2}}, {"data_offsets", {0, 16}}}},
    };
    const auto shard1_path = tmp.path / "model-00002-of-00002.safetensors";
    write_safetensors_raw(shard1_path, shard1_hdr, std::as_bytes(std::span<const float>(f32_vals)));

    nlohmann::json weight_map = nlohmann::json::object();
    for (const auto& dc : all_dtypes) {
        weight_map[std::string("t_") + dc.name] = "model-00001-of-00002.safetensors";
    }
    weight_map["layer.weight"] = "model-00002-of-00002.safetensors";
    std::ofstream idx_out(tmp.path / "model.safetensors.index.json", std::ios::trunc);
    idx_out << nlohmann::json({{"weight_map", weight_map}}).dump(2);
    idx_out.close();

    auto ckpt_res = SafetensorsCheckpoint::open(tmp.path);
    ASSERT_TRUE(ckpt_res.ok()) << ckpt_res.error;
    const SafetensorsCheckpoint& ckpt = *ckpt_res.value;
    EXPECT_EQ(ckpt.shard_count(), 2U);
    EXPECT_EQ(ckpt.tensor_names().size(), 16U);
    EXPECT_TRUE(ckpt.contains("t_F8_E4M3"));
    EXPECT_TRUE(ckpt.contains("layer.weight"));

    // Float tensors decode cleanly; non-float tensors return clean failure on read_f32/read_f64.
    const auto f64_read = ckpt.read_f64("t_F64");
    ASSERT_TRUE(f64_read.ok()) << f64_read.error;
    EXPECT_DOUBLE_EQ((*f64_read.value)[0], 1.25);
    EXPECT_DOUBLE_EQ((*f64_read.value)[1], -3.5);

    const auto f32_from_f64 = ckpt.read_f32("t_F64");
    ASSERT_TRUE(f32_from_f64.ok()) << f32_from_f64.error;
    EXPECT_FLOAT_EQ((*f32_from_f64.value)[0], 1.25F);

    EXPECT_FALSE(ckpt.read_f32("t_I32").ok());
    EXPECT_FALSE(ckpt.read_f64("t_F8_E4M3").ok());
    EXPECT_TRUE(ckpt.tensor_bytes("t_F8_E4M3").ok());
    ckpt.advise_dontneed("layer.weight");
    ckpt.advise_dontneed_range(0U, 0U, 4096U);
    ckpt.advise_dontneed_range(99U, 0U, 4096U);

    // Single-file open works directly too.
    auto single_ckpt = SafetensorsCheckpoint::open(shard1_path);
    ASSERT_TRUE(single_ckpt.ok()) << single_ckpt.error;
    EXPECT_EQ(single_ckpt.value->shard_count(), 1U);
    const auto w = single_ckpt.value->read_f32("layer.weight");
    ASSERT_TRUE(w.ok()) << w.error;
    EXPECT_FLOAT_EQ((*w.value)[3], 4.0F);

    // Path traversal in weight_map must fail.
    ScopedTempDir bad_tmp(std::filesystem::current_path());
    std::ofstream bad_idx(bad_tmp.path / "model.safetensors.index.json", std::ios::trunc);
    bad_idx << nlohmann::json({{"weight_map", {{"x", "../escape.safetensors"}}}}).dump();
    bad_idx.close();
    EXPECT_FALSE(SafetensorsCheckpoint::open(bad_tmp.path).ok());
}

TEST(WarpFormatTest, WriteOpenDirectAndTmpfsFallback) {
    ScopedTempDir nvme_tmp(std::filesystem::current_path());
    const auto warp_path = nvme_tmp.path / "test_container.warp";

    const std::string meta_json = R"({"schema_version":1,"model_id":"unit-test"})";
    const std::string tok_json = R"({"version":"1.0"})";
    std::vector<std::byte> dense_payload(3ULL * 1024ULL * 1024ULL + 123ULL);
    for (size_t i = 0; i < dense_payload.size(); ++i) {
        dense_payload[i] = static_cast<std::byte>((i * 131U + 17U) & 0xFFU);
    }

    auto writer_res = WarpWriter::create(warp_path, WarpArchId::GEMMA4_UNIFIED);
    ASSERT_TRUE(writer_res.ok()) << writer_res.error;
    WarpWriter& writer = *writer_res.value;

    // Rejects forbidden gguf section name.
    EXPECT_FALSE(
        writer.write_section("my_gguf_blob", kWarpAlign4K, std::as_bytes(std::span(meta_json)))
            .ok());

    auto s_meta =
        writer.write_section("meta", kWarpAlign4K, std::as_bytes(std::span<const char>(meta_json)));
    ASSERT_TRUE(s_meta.ok()) << s_meta.error;
    EXPECT_EQ(s_meta.value->offset, kWarpHeaderSize);
    EXPECT_EQ(s_meta.value->stored_size, kWarpAlign4K);

    auto s_tok = writer.write_section("tokenizer", kWarpAlign4K,
                                      std::as_bytes(std::span<const char>(tok_json)));
    ASSERT_TRUE(s_tok.ok()) << s_tok.error;
    EXPECT_EQ(s_tok.value->offset, kWarpHeaderSize + kWarpAlign4K);

    auto s_dense = writer.write_section("dense", kWarpAlign2M, dense_payload);
    ASSERT_TRUE(s_dense.ok()) << s_dense.error;
    EXPECT_EQ(s_dense.value->offset, kWarpAlign2M);
    EXPECT_EQ(s_dense.value->stored_size, round_up_u64(dense_payload.size(), kWarpAlign4K));

    // Rejects ALIGN_4K after ALIGN_2M.
    EXPECT_FALSE(
        writer
            .write_section("late_4k", kWarpAlign4K, std::as_bytes(std::span<const char>(tok_json)))
            .ok());

    auto summary = writer.finalize();
    ASSERT_TRUE(summary.ok()) << summary.error;
    EXPECT_EQ(summary.value->file_size % kWarpAlign4K, 0ULL);

    // Open and validate header metadata and section reads.
    auto wf_res = WarpFile::open(warp_path);
    ASSERT_TRUE(wf_res.ok()) << wf_res.error;
    const WarpFile& wf = *wf_res.value;
    EXPECT_EQ(wf.header().arch_id, static_cast<uint32_t>(WarpArchId::GEMMA4_UNIFIED));
    EXPECT_EQ(wf.sections().size(), 3U);

    const auto read_meta = wf.read_section_text("meta");
    ASSERT_TRUE(read_meta.ok()) << read_meta.error;
    EXPECT_EQ(*read_meta.value, meta_json);

    // Multi-threaded O_DIRECT read on NVMe into page-aligned mmap buffer.
    const SectionEntry* dense_sec = wf.find_section("dense");
    ASSERT_NE(dense_sec, nullptr);
    void* buf = ::mmap(nullptr, dense_sec->stored_size, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ASSERT_NE(buf, MAP_FAILED);

    const bool direct_supported = probe_direct_io_supported(warp_path);
    const auto direct_res =
        wf.read_range_into(dense_sec->offset, dense_sec->stored_size, static_cast<std::byte*>(buf),
                           2U, WarpReadMode::DirectWithFallback);
    ASSERT_TRUE(direct_res.ok()) << direct_res.error;
    if (direct_supported) {
        EXPECT_TRUE(direct_res.value->used_direct_io);
        EXPECT_FALSE(direct_res.value->fell_back_to_buffered);
    }
    EXPECT_EQ(direct_res.value->bytes_read, dense_sec->stored_size);
    EXPECT_EQ(std::memcmp(buf, dense_payload.data(), dense_payload.size()), 0);
    ::munmap(buf, dense_sec->stored_size);

    // Real kernel EINVAL on O_DIRECT pread (unaligned pointer on block FS) falls back transparently.
    {
        std::vector<std::byte> unaligned_storage(kWarpAlign4K + 64U);
        std::byte* odd_dst = unaligned_storage.data();
        if ((reinterpret_cast<uintptr_t>(odd_dst) & 1U) == 0U) {
            ++odd_dst;
        }
        bool odd_direct_rejected = false;
        const int probe_fd = ::open(warp_path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (probe_fd >= 0) {
            const ssize_t probe_r =
                ::pread(probe_fd, odd_dst, kWarpAlign4K, static_cast<off_t>(dense_sec->offset));
            odd_direct_rejected = (probe_r < 0 && errno == EINVAL);
            ::close(probe_fd);
        } else {
            odd_direct_rejected = true;
        }

        const auto einval_res = wf.read_chunk_into(dense_sec->offset, kWarpAlign4K, odd_dst,
                                                   WarpReadMode::DirectWithFallback);
        ASSERT_TRUE(einval_res.ok()) << einval_res.error;
        if (odd_direct_rejected) {
            EXPECT_FALSE(einval_res.value->used_direct_io);
            EXPECT_TRUE(einval_res.value->fell_back_to_buffered);
        }
        EXPECT_EQ(std::memcmp(odd_dst, dense_payload.data(), kWarpAlign4K), 0);
    }

    // Read on /dev/shm (tmpfs): triggers EINVAL fallback on Linux <=6.17 (or direct on Linux 7.0+).
    if (std::filesystem::is_directory("/dev/shm")) {
        ScopedTempDir shm_tmp("/dev/shm");
        const auto shm_path = shm_tmp.path / "tmpfs_test.warp";
        std::filesystem::copy_file(warp_path, shm_path);

        const int probe_fd = ::open(shm_path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        const bool tmpfs_supports_direct = (probe_fd >= 0);
        if (probe_fd >= 0) {
            ::close(probe_fd);
        }

        auto shm_wf = WarpFile::open(shm_path);
        ASSERT_TRUE(shm_wf.ok()) << shm_wf.error;
        void* shm_buf = ::mmap(nullptr, dense_sec->stored_size, PROT_READ | PROT_WRITE,
                               MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        ASSERT_NE(shm_buf, MAP_FAILED);

        const auto fb_res = shm_wf.value->read_range_into(dense_sec->offset, dense_sec->stored_size,
                                                          static_cast<std::byte*>(shm_buf), 2U,
                                                          WarpReadMode::DirectWithFallback);
        ASSERT_TRUE(fb_res.ok()) << fb_res.error;
        if (!tmpfs_supports_direct) {
            EXPECT_FALSE(fb_res.value->used_direct_io);
            EXPECT_TRUE(fb_res.value->fell_back_to_buffered);
        }
        EXPECT_EQ(std::memcmp(shm_buf, dense_payload.data(), dense_payload.size()), 0);
        ::munmap(shm_buf, dense_sec->stored_size);
    }

    // Flip 1 bit in header -> open() must immediately reject via CRC32C.
    {
        std::fstream f(warp_path, std::ios::in | std::ios::out | std::ios::binary);
        ASSERT_TRUE(f.is_open());
        f.seekg(48);
        char c = 0;
        f.read(&c, 1);
        c ^= 0x01;
        f.seekp(48);
        f.write(&c, 1);
        f.close();
        EXPECT_FALSE(WarpFile::open(warp_path).ok());
    }
}

TEST(Int4SymG32Test, ExactF16ScaleQatRoundtripAndNonFiniteRejection) {
    constexpr uint64_t kN = 128U;
    constexpr uint64_t kK = 64U;
    constexpr uint64_t kGroups = kK / kWarpInt4GroupSize;

    std::vector<uint16_t> src_bf16(kN * kK);
    std::vector<float> expected(kN * kK);

    for (uint64_t r = 0; r < kN; ++r) {
        for (uint64_t kb = 0; kb < kGroups; ++kb) {
            // Exact F16 scale (also exact when multiplied by q in [-8, 7] in BF16).
            const float raw_scale = 0.03125F * static_cast<float>(1U + ((r + kb * 3U) % 7U));
            const uint16_t d_bits = f32_to_f16(raw_scale);
            const float d = f16_to_f32(d_bits);

            for (uint64_t j = 0; j < kWarpInt4GroupSize; ++j) {
                int q = static_cast<int>((r * 7U + kb * 11U + j * 5U) % 16U) - 8;
                if (j == 0U) {
                    q = -8;
                } else if (j == 1U) {
                    q = 7;
                }
                const float w = static_cast<float>(q) * d;
                const uint16_t w_bf16 = f32_to_bf16(w);
                src_bf16[(r * kK) + (kb * kWarpInt4GroupSize) + j] = w_bf16;
                expected[(r * kK) + (kb * kWarpInt4GroupSize) + j] = bf16_to_f32(w_bf16);
            }
        }
    }

    // Make one entire group all-zero to test d0 == 0 path.
    for (uint64_t j = 0; j < kWarpInt4GroupSize; ++j) {
        src_bf16[(64U * kK) + j] = 0U;
        expected[(64U * kK) + j] = 0.0F;
    }

    std::vector<uint8_t> codes(int4_sym_g32_codes_bytes(kN, kK));
    std::vector<uint16_t> scales(kN * kGroups);

    const auto q_res = quantize_qat_int4_sym_g32(std::as_bytes(std::span<const uint16_t>(src_bf16)),
                                                 DType::BF16, kN, kK, codes, scales, 2U);
    ASSERT_TRUE(q_res.ok()) << q_res.error;

    const auto dq_res = dequantize_int4_sym_g32(codes, scales, kN, kK);
    ASSERT_TRUE(dq_res.ok()) << dq_res.error;
    ASSERT_EQ(dq_res.value->size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_FLOAT_EQ((*dq_res.value)[i], expected[i]) << "mismatch at index " << i;
    }

    // Verify F16 10-bit mantissa scale precision (0x3C01 = 1 + 2^-10 is lost in BF16, exact in F16).
    {
        constexpr uint64_t kPrecN = 64U;
        constexpr uint64_t kPrecK = 32U;
        const uint16_t f16_scale_bits = 0x3C01U;
        const float f16_scale = f16_to_f32(f16_scale_bits);
        std::vector<float> src_f32(kPrecN * kPrecK, 0.0F);
        src_f32[0] = -8.0F * f16_scale;
        src_f32[1] = 7.0F * f16_scale;
        src_f32[2] = 3.0F * f16_scale;

        std::vector<uint8_t> prec_codes(int4_sym_g32_codes_bytes(kPrecN, kPrecK));
        std::vector<uint16_t> prec_scales(kPrecN);
        const auto prec_q =
            quantize_qat_int4_sym_g32(std::as_bytes(std::span<const float>(src_f32)), DType::F32,
                                      kPrecN, kPrecK, prec_codes, prec_scales, 1U);
        ASSERT_TRUE(prec_q.ok()) << prec_q.error;
        EXPECT_EQ(prec_scales[0], f16_scale_bits);

        const auto prec_dq = dequantize_int4_sym_g32(prec_codes, prec_scales, kPrecN, kPrecK);
        ASSERT_TRUE(prec_dq.ok()) << prec_dq.error;
        EXPECT_FLOAT_EQ((*prec_dq.value)[0], src_f32[0]);
        EXPECT_FLOAT_EQ((*prec_dq.value)[1], src_f32[1]);
        EXPECT_FLOAT_EQ((*prec_dq.value)[2], src_f32[2]);
    }

    // Verify row-slice dequantization matches exact sub-range.
    const auto slice_res = dequantize_int4_sym_g32_rows(codes, scales, kN, kK, 64U, 64U);
    ASSERT_TRUE(slice_res.ok()) << slice_res.error;
    ASSERT_EQ(slice_res.value->size(), 64U * kK);
    for (size_t i = 0; i < slice_res.value->size(); ++i) {
        EXPECT_FLOAT_EQ((*slice_res.value)[i], expected[(64U * kK) + i]);
    }

    // Rejects NaN and +/-Inf inputs cleanly.
    src_bf16[5] = 0x7FC0U;
    EXPECT_FALSE(quantize_qat_int4_sym_g32(std::as_bytes(std::span<const uint16_t>(src_bf16)),
                                           DType::BF16, kN, kK, codes, scales, 1U)
                     .ok());
    src_bf16[5] = 0x7F80U; // +Inf
    EXPECT_FALSE(quantize_qat_int4_sym_g32(std::as_bytes(std::span<const uint16_t>(src_bf16)),
                                           DType::BF16, kN, kK, codes, scales, 1U)
                     .ok());
    src_bf16[5] = 0xFF80U; // -Inf
    EXPECT_FALSE(quantize_qat_int4_sym_g32(std::as_bytes(std::span<const uint16_t>(src_bf16)),
                                           DType::BF16, kN, kK, codes, scales, 1U)
                     .ok());
}

TEST(Int4SymG32Test, TinyNormalAndSubnormalWeightsAndOverflowRejection) {
    constexpr uint64_t kN = 64U;
    constexpr uint64_t kK = 32U;
    std::vector<uint16_t> src_bf16(kN * kK, 0U);

    // Row 0: smallest positive normal BF16 (0x0080 = 2^-126) where 1.0F/d0 overflows float32 ->
    // exercises tiny-f64 path; F16 scale underflows cleanly to 0, nibbles remain exact.
    src_bf16[0] = 0x8080U; // -2^-126
    src_bf16[1] = 0x0080U; // +2^-126
    // Row 1: representable F16 subnormal scale (d = 2^-20 = 0x0010 in F16) -> non-zero F16 scale.
    const float sub_scale = std::ldexp(1.0F, -20);
    src_bf16[kK] = f32_to_bf16(-8.0F * sub_scale);
    src_bf16[kK + 1U] = f32_to_bf16(7.0F * sub_scale);
    // Row 2: smallest subnormal BF16 (0x0001 = 2^-133) -> scale underflows to 0, codes exact.
    src_bf16[2U * kK] = 0x8001U;
    src_bf16[(2U * kK) + 1U] = 0x0001U;

    std::vector<uint8_t> codes(int4_sym_g32_codes_bytes(kN, kK));
    std::vector<uint16_t> scales(kN * (kK / kWarpInt4GroupSize));
    ASSERT_TRUE(quantize_qat_int4_sym_g32(std::as_bytes(std::span<const uint16_t>(src_bf16)),
                                          DType::BF16, kN, kK, codes, scales, 1U)
                    .ok());

    const auto dq = dequantize_int4_sym_g32(codes, scales, kN, kK);
    ASSERT_TRUE(dq.ok()) << dq.error;
    // Row 0 & 2: tiny scales underflow cleanly to 0 in F16 while codes stay exact (q0=-7, q1=+7).
    EXPECT_EQ(scales[0], 0U);
    EXPECT_EQ(codes[0], 0xF1U);
    EXPECT_EQ(scales[2], 0U);
    EXPECT_EQ(codes[2U * (kK / 2U)], 0xF1U);
    // Row 1: F16 subnormal scale round-trips bit-exact.
    EXPECT_EQ(scales[1], 0x0010U);
    EXPECT_FLOAT_EQ((*dq.value)[kK], -8.0F * sub_scale);
    EXPECT_FLOAT_EQ((*dq.value)[kK + 1U], 7.0F * sub_scale);

    // Max finite F16 scale (65504.0) is accepted and encodes as 0x7BFF.
    {
        std::vector<float> max_f32(kN * kK, 0.0F);
        max_f32[0] = -8.0F * 65504.0F;
        max_f32[1] = 7.0F * 65504.0F;
        const auto ok_res = quantize_qat_int4_sym_g32(
            std::as_bytes(std::span<const float>(max_f32)), DType::F32, kN, kK, codes, scales, 1U);
        ASSERT_TRUE(ok_res.ok()) << ok_res.error;
        EXPECT_EQ(scales[0], 0x7BFFU);
        const auto max_dq = dequantize_int4_sym_g32(codes, scales, kN, kK);
        ASSERT_TRUE(max_dq.ok()) << max_dq.error;
        EXPECT_FLOAT_EQ((*max_dq.value)[0], -8.0F * 65504.0F);
        EXPECT_FLOAT_EQ((*max_dq.value)[1], 7.0F * 65504.0F);
    }

    // Scales overflowing F16 (> 65504.0) must be rejected cleanly (never silently encoded as Inf).
    {
        std::vector<float> ovf_f32(kN * kK, 0.0F);
        ovf_f32[0] = -8.0F * 65536.0F;
        ovf_f32[1] = 7.0F * 65536.0F;
        const auto ovf_res = quantize_qat_int4_sym_g32(
            std::as_bytes(std::span<const float>(ovf_f32)), DType::F32, kN, kK, codes, scales, 1U);
        EXPECT_FALSE(ovf_res.ok());
        EXPECT_NE(ovf_res.error.find("overflow"), std::string::npos) << ovf_res.error;

        std::vector<uint16_t> ovf_bf16(kN * kK, 0U);
        ovf_bf16[0] = f32_to_bf16(-1e6F);
        ovf_bf16[1] = f32_to_bf16(1e6F);
        const auto ovf_bf16_res =
            quantize_qat_int4_sym_g32(std::as_bytes(std::span<const uint16_t>(ovf_bf16)),
                                      DType::BF16, kN, kK, codes, scales, 2U);
        EXPECT_FALSE(ovf_bf16_res.ok());
        EXPECT_NE(ovf_bf16_res.error.find("overflow"), std::string::npos) << ovf_bf16_res.error;
    }

    // Overflowing dimensions (2^37 * 2^32 wraps uint64_t to 0) must be rejected cleanly.
    EXPECT_FALSE(
        quantize_qat_int4_sym_g32({}, DType::BF16, 1ULL << 37U, 1ULL << 32U, {}, {}, 1U).ok());
    EXPECT_FALSE(dequantize_int4_sym_g32({}, {}, 1ULL << 37U, 1ULL << 32U).ok());
}

TEST(Int4SymG32Test, RejectsInvalidShapesDtypesBufferSizesAndRowSlices) {
    constexpr uint64_t kValidN = 64U;
    constexpr uint64_t kValidK = 32U;
    const std::vector<uint16_t> valid_src(kValidN * kValidK, 0U);
    const auto valid_src_bytes = std::as_bytes(std::span<const uint16_t>(valid_src));
    std::vector<uint8_t> valid_codes(int4_sym_g32_codes_bytes(kValidN, kValidK), 0x88U);
    std::vector<uint16_t> valid_scales(kValidN * (kValidK / kWarpInt4GroupSize), 0U);

    // Invalid dimensions: zero dims, N % 64 != 0, K % 32 != 0.
    const std::array<std::pair<uint64_t, uint64_t>, 7> bad_shapes{
        {
            {0ULL, 32ULL},
            {64ULL, 0ULL},
            {0ULL, 0ULL},
            {32ULL, 32ULL},
            {63ULL, 32ULL},
            {64ULL, 16ULL},
            {64ULL, 33ULL},
        },
    };
    for (const auto& [bad_n, bad_k] : bad_shapes) {
        EXPECT_FALSE(quantize_qat_int4_sym_g32(valid_src_bytes, DType::BF16, bad_n, bad_k,
                                               valid_codes, valid_scales, 1U)
                         .ok())
            << "N=" << bad_n << " K=" << bad_k;
        EXPECT_FALSE(dequantize_int4_sym_g32(valid_codes, valid_scales, bad_n, bad_k).ok())
            << "N=" << bad_n << " K=" << bad_k;
    }

    // Empty and undersized spans for valid (64, 32) shape.
    EXPECT_FALSE(
        quantize_qat_int4_sym_g32({}, DType::BF16, kValidN, kValidK, valid_codes, valid_scales, 1U)
            .ok());
    EXPECT_FALSE(quantize_qat_int4_sym_g32(valid_src_bytes.subspan(0U, valid_src_bytes.size() - 2U),
                                           DType::BF16, kValidN, kValidK, valid_codes, valid_scales,
                                           1U)
                     .ok());
    EXPECT_FALSE(quantize_qat_int4_sym_g32(valid_src_bytes, DType::BF16, kValidN, kValidK, {},
                                           valid_scales, 1U)
                     .ok());
    EXPECT_FALSE(quantize_qat_int4_sym_g32(valid_src_bytes, DType::BF16, kValidN, kValidK,
                                           std::span<uint8_t>(valid_codes).subspan(0U, 16U),
                                           valid_scales, 1U)
                     .ok());
    EXPECT_FALSE(quantize_qat_int4_sym_g32(valid_src_bytes, DType::BF16, kValidN, kValidK,
                                           valid_codes, {}, 1U)
                     .ok());
    EXPECT_FALSE(quantize_qat_int4_sym_g32(valid_src_bytes, DType::BF16, kValidN, kValidK,
                                           valid_codes,
                                           std::span<uint16_t>(valid_scales).subspan(0U, 32U), 1U)
                     .ok());
    EXPECT_FALSE(dequantize_int4_sym_g32({}, valid_scales, kValidN, kValidK).ok());
    EXPECT_FALSE(dequantize_int4_sym_g32(valid_codes, {}, kValidN, kValidK).ok());
    EXPECT_FALSE(dequantize_int4_sym_g32(std::span<const uint8_t>(valid_codes).subspan(0U, 16U),
                                         valid_scales, kValidN, kValidK)
                     .ok());
    EXPECT_FALSE(dequantize_int4_sym_g32(valid_codes,
                                         std::span<const uint16_t>(valid_scales).subspan(0U, 32U),
                                         kValidN, kValidK)
                     .ok());

    // Unsupported source dtypes and out-of-bounds row slices.
    EXPECT_FALSE(quantize_qat_int4_sym_g32(valid_src_bytes, DType::I8, kValidN, kValidK,
                                           valid_codes, valid_scales, 1U)
                     .ok());
    EXPECT_FALSE(quantize_qat_int4_sym_g32(valid_src_bytes, DType::F64, kValidN, kValidK,
                                           valid_codes, valid_scales, 1U)
                     .ok());
    EXPECT_FALSE(
        dequantize_int4_sym_g32_rows(valid_codes, valid_scales, kValidN, kValidK, 65U, 1U).ok());
    EXPECT_FALSE(
        dequantize_int4_sym_g32_rows(valid_codes, valid_scales, kValidN, kValidK, 32U, 33U).ok());

    // All-zero group must encode exact codes = 0x88 (q = 0 => nib = 8) and scale = 0.
    std::ranges::fill(valid_codes, uint8_t{0xFFU});
    std::ranges::fill(valid_scales, uint16_t{0x3C00U});
    ASSERT_TRUE(quantize_qat_int4_sym_g32(valid_src_bytes, DType::BF16, kValidN, kValidK,
                                          valid_codes, valid_scales, 1U)
                    .ok());
    for (uint8_t byte : valid_codes) {
        EXPECT_EQ(byte, 0x88U);
    }
    for (uint16_t scale : valid_scales) {
        EXPECT_EQ(scale, 0U);
    }
}

TEST(WarpFormatSecurityTest, RejectsOffsetPastEofWraparoundAndCorruptIndexLazyOpen) {
    // Regression: sec.offset > file_size unsigned underflow & prev_end wraparound.
    {
        WarpHeaderBlock block{};
        block.file_header.magic = kWarpMagic;
        block.file_header.version = kWarpVersion;
        block.file_header.arch_id = static_cast<uint32_t>(WarpArchId::GEMMA4_UNIFIED);
        block.file_header.section_count = 2U;
        block.file_header.file_size = kWarpHeaderSize + kWarpAlign4K;

        std::memcpy(block.sections[0].name.data(), "meta", 4U);
        block.sections[0].offset = kWarpHeaderSize;
        block.sections[0].size = 16U;
        block.sections[0].stored_size = kWarpAlign4K;
        block.sections[0].alignment = kWarpAlign4K;

        // Section 1 completely past EOF (offset = 2 MiB > file_size).
        std::memcpy(block.sections[1].name.data(), "dense", 5U);
        block.sections[1].offset = kWarpAlign2M;
        block.sections[1].size = 16U;
        block.sections[1].stored_size = kWarpAlign4K;
        block.sections[1].alignment = kWarpAlign2M;

        const auto sha = compute_header_sha256(block);
        ASSERT_TRUE(sha.ok());
        block.file_header.header_sha256 = *sha.value;
        block.file_header.header_crc32c = compute_header_crc32c(block);
        EXPECT_FALSE(validate_warp_header(block, block.file_header.file_size, true).ok());

        // Wraparound offset 0xFFFFFFFFFFE00000 + 2 MiB == 0.
        block.sections[1].offset = 0xFFFFFFFFFFE00000ULL;
        block.sections[1].size = kWarpAlign2M;
        block.sections[1].stored_size = kWarpAlign2M;
        const auto sha2 = compute_header_sha256(block);
        ASSERT_TRUE(sha2.ok());
        block.file_header.header_sha256 = *sha2.value;
        block.file_header.header_crc32c = compute_header_crc32c(block);
        EXPECT_FALSE(validate_warp_header(block, block.file_header.file_size, true).ok());
    }

    // Programmatic empty shape + fused_slices must fail cleanly without OOB.
    {
        SectionEntry sec{};
        std::memcpy(sec.name.data(), "dense", 5U);
        sec.size = 4096U;
        WarpTensorIndex idx;
        idx.schema_version = 1U;
        WarpTensorDesc bad_desc;
        bad_desc.name = "bad";
        bad_desc.section = "dense";
        bad_desc.codec = WarpCodec::BF16;
        bad_desc.data_size = 2U;
        bad_desc.fused_slices = {{.name = "s", .rows = 1U}};
        idx.tensors.push_back(std::move(bad_desc));
        EXPECT_FALSE(validate_tensor_index(idx, std::span<const SectionEntry, 1>(&sec, 1)).ok());
    }

    // Lazy open() never parses tensors.index; empty write_section does not mutate writer state.
    {
        ScopedTempDir tmp(std::filesystem::current_path());
        const auto path = tmp.path / "lazy_index.warp";
        auto writer_res = WarpWriter::create(path, WarpArchId::GEMMA4_UNIFIED);
        ASSERT_TRUE(writer_res.ok());
        WarpWriter& writer = *writer_res.value;

        // Empty ALIGN_2M write_section must fail WITHOUT marking seen_align_2m_.
        EXPECT_FALSE(writer.write_section("empty_2m", kWarpAlign2M, {}).ok());

        const std::string bad_index = "{not valid json";
        ASSERT_TRUE(writer
                        .write_section("tensors.index", kWarpAlign4K,
                                       std::as_bytes(std::span<const char>(bad_index)))
                        .ok());
        ASSERT_TRUE(writer.finalize().ok());

        auto wf = WarpFile::open(path);
        ASSERT_TRUE(wf.ok()) << wf.error;
        EXPECT_FALSE(wf.value->load_tensor_index().ok());
    }
}

TEST(SafetensorsExtendedTest, SupportsHfHubCacheSymlinksAndRejectsExternalEscapes) {
    ScopedTempDir tmp(std::filesystem::current_path());
    const auto repo_root = tmp.path / "models--google--gemma-4-test";
    const auto blobs_dir = repo_root / "blobs";
    const auto snap_dir = repo_root / "snapshots" / "deadbeef";
    std::filesystem::create_directories(blobs_dir);
    std::filesystem::create_directories(snap_dir);

    const std::array<float, 4> vals{1.0F, 2.0F, 3.0F, 4.0F};
    const nlohmann::json hdr = {
        {"w", {{"dtype", "F32"}, {"shape", {4}}, {"data_offsets", {0, 16}}}},
    };
    const auto blob_path = blobs_dir / "abc123blob";
    write_safetensors_raw(blob_path, hdr, std::as_bytes(std::span<const float>(vals)));
    std::filesystem::create_symlink("../../blobs/abc123blob",
                                    snap_dir / "model-00001-of-00001.safetensors");

    std::ofstream idx(snap_dir / "model.safetensors.index.json", std::ios::trunc);
    idx << nlohmann::json({{"weight_map", {{"w", "model-00001-of-00001.safetensors"}}}}).dump();
    idx.close();

    auto ckpt = SafetensorsCheckpoint::open(snap_dir);
    ASSERT_TRUE(ckpt.ok()) << ckpt.error;
    const auto got = ckpt.value->read_f32("w");
    ASSERT_TRUE(got.ok()) << got.error;
    EXPECT_FLOAT_EQ((*got.value)[3], 4.0F);
    // Overflowing advise_dontneed length must be a safe no-op.
    ckpt.value->advise_dontneed_subrange("w", 0U, std::numeric_limits<uint64_t>::max());

    // Symlink pointing outside both snapshots/<sha> and blobs/ must still be rejected.
    const auto outside = tmp.path / "secret.safetensors";
    write_safetensors_raw(outside, hdr, std::as_bytes(std::span<const float>(vals)));
    const auto bad_snap = repo_root / "snapshots" / "badsha";
    std::filesystem::create_directories(bad_snap);
    std::filesystem::create_symlink(outside, bad_snap / "escape.safetensors");
    std::ofstream bad_idx(bad_snap / "model.safetensors.index.json", std::ios::trunc);
    bad_idx << nlohmann::json({{"weight_map", {{"w", "escape.safetensors"}}}}).dump();
    bad_idx.close();
    EXPECT_FALSE(SafetensorsCheckpoint::open(bad_snap).ok());
}

TEST(WarpFormatTest, MultiChunkParallelReadMoveOwnershipAndErrorPaths) {
    ScopedTempDir tmp(std::filesystem::current_path());
    const auto path = tmp.path / "multichunk.warp";

    // > 16 MiB payload exercises multi-chunk parallel read_range_into (> 2 chunks of 8 MiB).
    constexpr size_t kLargeBytes = 18ULL * 1024ULL * 1024ULL;
    std::vector<std::byte> large_payload(kLargeBytes);
    for (size_t i = 0; i < kLargeBytes; i += 4096U) {
        large_payload[i] = static_cast<std::byte>((i / 4096U) & 0xFFU);
    }

    auto writer_res = WarpWriter::create(path, WarpArchId::GEMMA4_UNIFIED);
    ASSERT_TRUE(writer_res.ok()) << writer_res.error;
    WarpWriter moved_writer;
    moved_writer = std::move(*writer_res.value);

    // Stream via begin_section / write_chunk / write_zeros / end_section.
    ASSERT_TRUE(moved_writer.begin_section("dense", kWarpAlign2M).ok());
    ASSERT_TRUE(moved_writer.write_chunk(large_payload).ok());
    ASSERT_TRUE(moved_writer.write_zeros(1024U).ok());
    const auto sec_res = moved_writer.end_section();
    ASSERT_TRUE(sec_res.ok()) << sec_res.error;
    EXPECT_EQ(sec_res.value->size, kLargeBytes + 1024U);
    EXPECT_EQ(sec_res.value->stored_size, kLargeBytes + kWarpAlign4K);
    ASSERT_TRUE(moved_writer.finalize().ok());
    // Double finalize must fail cleanly.
    EXPECT_FALSE(moved_writer.finalize().ok());

    auto wf_res = WarpFile::open(path);
    ASSERT_TRUE(wf_res.ok()) << wf_res.error;
    WarpFile wf;
    wf = std::move(*wf_res.value);
    const SectionEntry* sec = wf.find_section("dense");
    ASSERT_NE(sec, nullptr);
    EXPECT_EQ(wf.find_section("nonexistent"), nullptr);
    EXPECT_FALSE(wf.read_section_bytes("nonexistent").ok());
    EXPECT_FALSE(wf.read_section_text("nonexistent").ok());

    void* dst = ::mmap(nullptr, sec->stored_size, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ASSERT_NE(dst, MAP_FAILED);

    wf.advise_dontneed(sec->offset, sec->stored_size);
    const auto par_direct =
        wf.read_range_into(sec->offset, sec->stored_size, static_cast<std::byte*>(dst), 3U,
                           WarpReadMode::DirectWithFallback);
    ASSERT_TRUE(par_direct.ok()) << par_direct.error;
    EXPECT_EQ(par_direct.value->bytes_read, sec->stored_size);
    EXPECT_EQ(std::memcmp(dst, large_payload.data(), kLargeBytes), 0);

    const auto par_buf =
        wf.read_range_into(sec->offset, sec->stored_size, static_cast<std::byte*>(dst), 2U,
                           WarpReadMode::BufferedOnly);
    ASSERT_TRUE(par_buf.ok()) << par_buf.error;
    EXPECT_FALSE(par_buf.value->used_direct_io);
    EXPECT_EQ(std::memcmp(dst, large_payload.data(), kLargeBytes), 0);

    // Out-of-bounds and null dst errors.
    EXPECT_FALSE(wf.read_range_into(sec->offset, 4096U, nullptr, 1U).ok());
    EXPECT_FALSE(
        wf.read_range_into(wf.file_size() + 4096U, 4096U, static_cast<std::byte*>(dst), 1U).ok());
    ::munmap(dst, sec->stored_size);

    // Unfinalized writer stages into a sibling .tmp.* file and cleans up on destruction.
    const auto incomplete_path = tmp.path / "incomplete.warp";
    {
        auto w2 = WarpWriter::create(incomplete_path, WarpArchId::GEMMA4_UNIFIED);
        ASSERT_TRUE(w2.ok());
        EXPECT_FALSE(std::filesystem::exists(incomplete_path));
        EXPECT_EQ(count_tmp_files_in_dir(tmp.path), 1U);
    }
    EXPECT_FALSE(std::filesystem::exists(incomplete_path));
    EXPECT_EQ(count_tmp_files_in_dir(tmp.path), 0U);
}

TEST(Int4SymG32Test, SupportsF32AndF16SourceDtypes) {
    constexpr uint64_t kN = 64U;
    constexpr uint64_t kK = 32U;
    std::vector<float> f32_src(kN * kK, 0.0F);
    std::vector<uint16_t> f16_src(kN * kK, 0U);
    for (uint64_t r = 0; r < kN; ++r) {
        f32_src[r * kK] = -2.0F;
        f32_src[(r * kK) + 1U] = 1.75F;
        f16_src[r * kK] = 0xC000U;        // -2.0 in IEEE binary16
        f16_src[(r * kK) + 1U] = 0x3F00U; // 1.75 in IEEE binary16
    }

    std::vector<uint8_t> codes(int4_sym_g32_codes_bytes(kN, kK));
    std::vector<uint16_t> scales(kN * (kK / kWarpInt4GroupSize));
    ASSERT_TRUE(quantize_qat_int4_sym_g32(std::as_bytes(std::span<const float>(f32_src)),
                                          DType::F32, kN, kK, codes, scales, 1U)
                    .ok());
    const auto dq32 = dequantize_int4_sym_g32(codes, scales, kN, kK);
    ASSERT_TRUE(dq32.ok());
    EXPECT_FLOAT_EQ((*dq32.value)[0], -2.0F);
    EXPECT_FLOAT_EQ((*dq32.value)[1], 1.75F);

    ASSERT_TRUE(quantize_qat_int4_sym_g32(std::as_bytes(std::span<const uint16_t>(f16_src)),
                                          DType::F16, kN, kK, codes, scales, 1U)
                    .ok());
    const auto dq16 = dequantize_int4_sym_g32(codes, scales, kN, kK);
    ASSERT_TRUE(dq16.ok());
    EXPECT_FLOAT_EQ((*dq16.value)[0], -2.0F);
    EXPECT_FLOAT_EQ((*dq16.value)[1], 1.75F);
}

TEST(WarpFormatTest, SanitizeLogTextReplacesLineBreaksAndControlChars) {
    EXPECT_EQ(sanitize_log_text("/tmp/model:v1.warp"), "/tmp/model:v1.warp");
    EXPECT_EQ(sanitize_log_text("a\nb\rc\td\x1b[31m\x7f"), "a_b_c_d_[31m_");
}

TEST(WarpFormatTest, RoundUpU64HandlesZeroAndOneAlignment) {
    EXPECT_EQ(round_up_u64(42ULL, 0ULL), 42ULL);
    EXPECT_EQ(round_up_u64(42ULL, 1ULL), 42ULL);
    EXPECT_EQ(round_up_u64(0ULL, 0ULL), 0ULL);
    EXPECT_EQ(round_up_u64(4096ULL, 4096ULL), 4096ULL);
    EXPECT_EQ(round_up_u64(4097ULL, 4096ULL), 8192ULL);
}

TEST(WarpFormatTest, DirectFdWorksWithTwoDigitDescriptor) {
    ScopedTempDir tmp(std::filesystem::current_path());
    const auto warp_path = tmp.path / "high_fd.warp";
    const std::vector<std::byte> payload(kWarpAlign4K, std::byte{0x5A});
    {
        auto writer_res = WarpWriter::create(warp_path, WarpArchId::GEMMA4_UNIFIED);
        ASSERT_TRUE(writer_res.ok()) << writer_res.error;
        ASSERT_TRUE(writer_res.value->write_section("dense", kWarpAlign2M, payload).ok());
        ASSERT_TRUE(writer_res.value->finalize().ok());
    }

    std::vector<int> dummy_fds;
    const int dev_null = ::open("/dev/null", O_RDONLY | O_CLOEXEC);
    ASSERT_GE(dev_null, 0);
    dummy_fds.push_back(dev_null);
    while (dummy_fds.back() < 12) {
        const int duped = ::dup(dev_null);
        ASSERT_GE(duped, 0);
        dummy_fds.push_back(duped);
    }

    auto wf_res = WarpFile::open(warp_path);
    for (int fd : dummy_fds) {
        ::close(fd);
    }
    ASSERT_TRUE(wf_res.ok()) << wf_res.error;
    EXPECT_GE(wf_res.value->buffered_fd(), 10);

    wf_res.value->prepare_direct_io();
    const SectionEntry* sec = wf_res.value->find_section("dense");
    ASSERT_NE(sec, nullptr);
    void* dst = ::mmap(nullptr, sec->stored_size, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ASSERT_NE(dst, MAP_FAILED);
    const auto rd =
        wf_res.value->read_range_into(sec->offset, sec->stored_size, static_cast<std::byte*>(dst),
                                      1U, WarpReadMode::DirectWithFallback);
    ASSERT_TRUE(rd.ok()) << rd.error;
    EXPECT_EQ(std::memcmp(dst, payload.data(), payload.size()), 0);
    ::munmap(dst, sec->stored_size);
}

TEST(WarpFormatTest, AtomicWriterPreservesExistingTargetDotDotNamesAndRejectsEmptyEndSection) {
    ScopedTempDir tmp(std::filesystem::current_path());
    const auto target_path = tmp.path / "existing.warp";
    const std::string original_payload = "original-valid-section-bytes";

    // Write an initial finalized target file and capture its raw bytes.
    {
        auto w = WarpWriter::create(target_path, WarpArchId::GEMMA4_UNIFIED);
        ASSERT_TRUE(w.ok()) << w.error;
        ASSERT_TRUE(w.value
                        ->write_section("meta", kWarpAlign4K,
                                        std::as_bytes(std::span<const char>(original_payload)))
                        .ok());
        ASSERT_TRUE(w.value->finalize().ok());
    }
    std::ifstream before_in(target_path, std::ios::binary);
    ASSERT_TRUE(before_in.is_open());
    const std::string before_bytes((std::istreambuf_iterator<char>(before_in)),
                                   std::istreambuf_iterator<char>());
    before_in.close();

    // (a) Aborted replacement writer must leave existing target byte-for-byte intact and no .tmp.*.
    {
        auto w_abort = WarpWriter::create(target_path, WarpArchId::GEMMA4_UNIFIED);
        ASSERT_TRUE(w_abort.ok()) << w_abort.error;
        const std::string replacement = "should-never-overwrite";
        ASSERT_TRUE(w_abort.value
                        ->write_section("meta", kWarpAlign4K,
                                        std::as_bytes(std::span<const char>(replacement)))
                        .ok());
        EXPECT_EQ(count_tmp_files_in_dir(tmp.path), 1U);
    }
    EXPECT_EQ(count_tmp_files_in_dir(tmp.path), 0U);
    std::ifstream after_in(target_path, std::ios::binary);
    ASSERT_TRUE(after_in.is_open());
    const std::string after_bytes((std::istreambuf_iterator<char>(after_in)),
                                  std::istreambuf_iterator<char>());
    EXPECT_EQ(after_bytes, before_bytes);

    // (b) Filename containing ".." (model..v1.warp) cleans up on abort and succeeds on finalize.
    const auto dotdot_path = tmp.path / "model..v1.warp";
    {
        auto w_abort = WarpWriter::create(dotdot_path, WarpArchId::GEMMA4_UNIFIED);
        ASSERT_TRUE(w_abort.ok()) << w_abort.error;
        EXPECT_EQ(count_tmp_files_in_dir(tmp.path), 1U);
    }
    EXPECT_FALSE(std::filesystem::exists(dotdot_path));
    EXPECT_EQ(count_tmp_files_in_dir(tmp.path), 0U);

    {
        auto w_ok = WarpWriter::create(dotdot_path, WarpArchId::GEMMA4_UNIFIED);
        ASSERT_TRUE(w_ok.ok()) << w_ok.error;
        ASSERT_TRUE(w_ok.value
                        ->write_section("meta", kWarpAlign4K,
                                        std::as_bytes(std::span<const char>(original_payload)))
                        .ok());
        ASSERT_TRUE(w_ok.value->finalize().ok());
    }
    EXPECT_TRUE(std::filesystem::exists(dotdot_path));
    EXPECT_EQ(count_tmp_files_in_dir(tmp.path), 0U);
    EXPECT_TRUE(WarpFile::open(dotdot_path).ok());

    // (c) Empty end_section() fails cleanly and keeps section state intact.
    {
        const auto empty_sec_path = tmp.path / "empty_end_section.warp";
        auto w = WarpWriter::create(empty_sec_path, WarpArchId::GEMMA4_UNIFIED);
        ASSERT_TRUE(w.ok()) << w.error;
        ASSERT_TRUE(w.value->begin_section("meta", kWarpAlign4K).ok());
        EXPECT_FALSE(w.value->end_section().ok());
        // Cannot begin a second section or finalize while the empty section is still open.
        EXPECT_FALSE(w.value->begin_section("other", kWarpAlign4K).ok());
        EXPECT_FALSE(w.value->finalize().ok());
    }
    EXPECT_EQ(count_tmp_files_in_dir(tmp.path), 0U);
}

TEST(WarpFormatSecurityTest, RejectsOversizedTextSectionSparseFile) {
    ScopedTempDir tmp(std::filesystem::current_path());
    const auto path = tmp.path / "oversized_meta.warp";
    constexpr uint64_t kHugeMetaBytes = 65ULL * 1024ULL * 1024ULL;
    constexpr uint64_t kTotalBytes = kWarpHeaderSize + kHugeMetaBytes;

    WarpHeaderBlock block{};
    block.file_header.magic = kWarpMagic;
    block.file_header.version = kWarpVersion;
    block.file_header.arch_id = static_cast<uint32_t>(WarpArchId::GEMMA4_UNIFIED);
    block.file_header.section_count = 1U;
    block.file_header.file_size = kTotalBytes;

    std::memcpy(block.sections[0].name.data(), "meta", 4U);
    block.sections[0].offset = kWarpHeaderSize;
    block.sections[0].size = kHugeMetaBytes;
    block.sections[0].stored_size = kHugeMetaBytes;
    block.sections[0].alignment = kWarpAlign4K;

    const auto hdr_sha = compute_header_sha256(block);
    ASSERT_TRUE(hdr_sha.ok()) << hdr_sha.error;
    block.file_header.header_sha256 = *hdr_sha.value;
    block.file_header.header_crc32c = compute_header_crc32c(block);

    const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    ASSERT_GE(fd, 0);
    ASSERT_EQ(::ftruncate(fd, static_cast<off_t>(kTotalBytes)), 0);
    ASSERT_EQ(::pwrite(fd, &block, sizeof(block), 0), static_cast<ssize_t>(sizeof(block)));
    ::close(fd);

    auto wf = WarpFile::open(path);
    ASSERT_TRUE(wf.ok()) << wf.error;
    EXPECT_FALSE(wf.value->read_section_text("meta").ok());

    const VerifyReport rep = verify_warp_file(path, VerifyOptions{.quick = true});
    EXPECT_FALSE(rep.valid);
    ASSERT_FALSE(rep.errors.empty());
    EXPECT_NE(rep.errors[0].find("64 MiB"), std::string::npos) << rep.errors[0];
}

TEST(SafetensorsExtendedTest, RejectsUnreadableCheckpointDirectory) {
    if (::geteuid() == 0U) {
        GTEST_SKIP() << "Root bypasses POSIX 0000 directory permissions";
    }
    ScopedTempDir tmp(std::filesystem::current_path());
    const auto locked_dir = tmp.path / "unreadable_ckpt";
    std::filesystem::create_directories(locked_dir);
    ASSERT_EQ(::chmod(locked_dir.c_str(), 0000), 0);

    const auto res = SafetensorsCheckpoint::open(locked_dir);
    (void)::chmod(locked_dir.c_str(), 0700);
    EXPECT_FALSE(res.ok());
}

TEST(Int4SymG32Test, MultiBlockScaleTilingMatchesExactF16Values) {
    // K = 2112 -> 66 groups > 64-group L1d tile block, exercising multi-block tiling.
    constexpr uint64_t kN = 64U;
    constexpr uint64_t kK = 2112U;
    constexpr uint64_t kGroups = kK / kWarpInt4GroupSize;

    std::vector<uint16_t> src_bf16(kN * kK);
    std::vector<float> expected(kN * kK);
    for (uint64_t r = 0; r < kN; ++r) {
        for (uint64_t kb = 0; kb < kGroups; ++kb) {
            const float raw_scale = 0.0625F * static_cast<float>(1U + ((r + kb) % 5U));
            const float d = f16_to_f32(f32_to_f16(raw_scale));
            for (uint64_t j = 0; j < kWarpInt4GroupSize; ++j) {
                int q = static_cast<int>((r * 3U + kb * 7U + j * 5U) % 16U) - 8;
                if (j == 0U) {
                    q = -8;
                } else if (j == 1U) {
                    q = 7;
                }
                const uint16_t w_bf16 = f32_to_bf16(static_cast<float>(q) * d);
                const size_t idx = static_cast<size_t>((r * kK) + (kb * kWarpInt4GroupSize) + j);
                src_bf16[idx] = w_bf16;
                expected[idx] = bf16_to_f32(w_bf16);
            }
        }
    }

    std::vector<uint8_t> codes(int4_sym_g32_codes_bytes(kN, kK));
    std::vector<uint16_t> scales(kN * kGroups);
    ASSERT_TRUE(quantize_qat_int4_sym_g32(std::as_bytes(std::span<const uint16_t>(src_bf16)),
                                          DType::BF16, kN, kK, codes, scales, 2U)
                    .ok());

    const auto dq = dequantize_int4_sym_g32(codes, scales, kN, kK);
    ASSERT_TRUE(dq.ok()) << dq.error;
    ASSERT_EQ(dq.value->size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_FLOAT_EQ((*dq.value)[i], expected[i]) << "mismatch at index " << i;
    }
}

TEST(WarpFormatTest, BufferedOnlyReadRangeSingleMultiThreadAndTruncatedEof) {
    ScopedTempDir tmp(std::filesystem::current_path());
    const auto warp_path = tmp.path / "buffered_range_10m.warp";

    // 10 MiB payload exercises both multi-thread buffered slices (> 1 MiB) and
    // multi-chunk DirectWithFallback reads (> 8 MiB chunk size).
    constexpr size_t kPayloadBytes = 10U * 1024U * 1024U;
    std::vector<std::byte> payload(kPayloadBytes);
    for (size_t i = 0; i < kPayloadBytes; i += 4096U) {
        payload[i] = static_cast<std::byte>((i / 4096U) & 0xFFU);
        payload[i + 4095U] = static_cast<std::byte>(0xA5U ^ ((i / 4096U) & 0xFFU));
    }

    {
        auto w = WarpWriter::create(warp_path, WarpArchId::GEMMA4_UNIFIED);
        ASSERT_TRUE(w.ok()) << w.error;
        w.value->preallocate(kWarpHeaderSize + kPayloadBytes);
        ASSERT_TRUE(w.value->write_section("dense", kWarpAlign2M, payload).ok());
        ASSERT_TRUE(w.value->finalize().ok());
    }

    auto wf_res = WarpFile::open(warp_path);
    ASSERT_TRUE(wf_res.ok()) << wf_res.error;
    const SectionEntry* sec = wf_res.value->find_section("dense");
    ASSERT_NE(sec, nullptr);

    std::vector<std::byte> dst(kPayloadBytes);
    // Single-threaded BufferedOnly path.
    {
        const auto st = wf_res.value->read_range_into(sec->offset, sec->size, dst.data(), 1U,
                                                      WarpReadMode::BufferedOnly);
        ASSERT_TRUE(st.ok()) << st.error;
        EXPECT_EQ(st.value->bytes_read, kPayloadBytes);
        EXPECT_FALSE(st.value->used_direct_io);
        EXPECT_FALSE(st.value->fell_back_to_buffered);
        EXPECT_EQ(dst, payload);
    }
    // Multi-threaded BufferedOnly path (auto threads = 0 and explicit = 3).
    for (size_t threads : {size_t{0U}, size_t{3U}}) {
        std::ranges::fill(dst, std::byte{0});
        const auto st = wf_res.value->read_range_into(sec->offset, sec->size, dst.data(), threads,
                                                      WarpReadMode::BufferedOnly);
        ASSERT_TRUE(st.ok()) << st.error;
        EXPECT_EQ(st.value->bytes_read, kPayloadBytes);
        EXPECT_FALSE(st.value->used_direct_io);
        EXPECT_FALSE(st.value->fell_back_to_buffered);
        EXPECT_EQ(dst, payload);
    }

    // Truncate underlying file on disk -> single-thread buffered, multi-thread buffered, and
    // multi-chunk DirectWithFallback reads must all fail cleanly with unexpected EOF.
    std::filesystem::resize_file(warp_path, kWarpAlign2M + 4096U);
    {
        const auto st1 = wf_res.value->read_range_into(sec->offset, sec->size, dst.data(), 1U,
                                                       WarpReadMode::BufferedOnly);
        EXPECT_FALSE(st1.ok());
    }
    {
        const auto st2 = wf_res.value->read_range_into(sec->offset, sec->size, dst.data(), 2U,
                                                       WarpReadMode::BufferedOnly);
        EXPECT_FALSE(st2.ok());
    }
    {
        const auto st3 = wf_res.value->read_range_into(sec->offset, sec->size, dst.data(), 2U,
                                                       WarpReadMode::DirectWithFallback);
        EXPECT_FALSE(st3.ok());
    }
}

TEST(WarpFormatTest, WarpWriterEdgeCasesMovePreallocateAndPathContainment) {
    ScopedTempDir tmp(std::filesystem::current_path());
    ScopedTempDir outside(std::filesystem::current_path());

    // Invalid output paths must be rejected before creating files.
    EXPECT_FALSE(WarpWriter::create("", WarpArchId::GEMMA4_UNIFIED).ok());
    EXPECT_FALSE(WarpWriter::create(".", WarpArchId::GEMMA4_UNIFIED).ok());
    EXPECT_FALSE(WarpWriter::create("..", WarpArchId::GEMMA4_UNIFIED).ok());
    EXPECT_FALSE(WarpWriter::create(tmp.path / ".", WarpArchId::GEMMA4_UNIFIED).ok());
    EXPECT_FALSE(WarpWriter::create(tmp.path / "..", WarpArchId::GEMMA4_UNIFIED).ok());

    // Symlink target escaping parent directory must be rejected.
    const auto outside_target = outside.path / "escaped_target.warp";
    {
        std::ofstream out(outside_target, std::ios::binary);
        out << "precious";
    }
    const auto escaping_link = tmp.path / "escape.warp";
    std::filesystem::create_symlink(outside_target, escaping_link);
    EXPECT_FALSE(WarpWriter::create(escaping_link, WarpArchId::GEMMA4_UNIFIED).ok());
    EXPECT_EQ(count_tmp_files_in_dir(tmp.path), 0U);

    // Move constructor, move assignment, preallocate edge values, and moved-from rejection.
    {
        const auto moved_path = tmp.path / "moved_writer.warp";
        auto w1_res = WarpWriter::create(moved_path, WarpArchId::GEMMA4_UNIFIED);
        ASSERT_TRUE(w1_res.ok()) << w1_res.error;
        WarpWriter w2 = std::move(*w1_res.value);
        WarpWriter w3;
        w3 = std::move(w2);

        // Moved-from writer rejects all mutating operations cleanly.
        w2.preallocate(4096U);
        EXPECT_FALSE(w2.begin_section("meta", kWarpAlign4K).ok());
        EXPECT_FALSE(w2.write_chunk({}).ok());
        EXPECT_FALSE(w2.write_zeros(16U).ok());
        EXPECT_FALSE(w2.end_section().ok());
        EXPECT_FALSE(w2.finalize().ok());

        // Preallocate edge cases (0 and > off_t max) are safe no-ops.
        w3.preallocate(0ULL);
        w3.preallocate(std::numeric_limits<uint64_t>::max());
        w3.preallocate(kWarpHeaderSize + 4096U);

        ASSERT_TRUE(w3.begin_section("meta", kWarpAlign4K).ok());
        EXPECT_TRUE(w3.write_chunk({}).ok());
        EXPECT_TRUE(w3.write_zeros(0ULL).ok());
        EXPECT_TRUE(w3.write_zeros(64ULL).ok());
        EXPECT_TRUE(w3.end_section().ok());
        EXPECT_TRUE(w3.finalize().ok());
        EXPECT_TRUE(WarpFile::open(moved_path).ok());
    }

    // Finalize fails cleanly if the temp file vanished before rename.
    {
        const auto vanished_path = tmp.path / "vanished_tmp.warp";
        auto w = WarpWriter::create(vanished_path, WarpArchId::GEMMA4_UNIFIED);
        ASSERT_TRUE(w.ok()) << w.error;
        const std::string body = "abc";
        ASSERT_TRUE(
            w.value->write_section("meta", kWarpAlign4K, std::as_bytes(std::span<const char>(body)))
                .ok());
        for (const auto& entry : std::filesystem::directory_iterator(tmp.path)) {
            if (entry.path().filename().string().find(".tmp.") != std::string::npos) {
                std::filesystem::remove(entry.path());
            }
        }
        EXPECT_FALSE(w.value->finalize().ok());
    }

    // Finalize fails cleanly if target path is a non-empty directory (rename error).
    {
        const auto dir_target = tmp.path / "nonempty_dir.warp";
        std::filesystem::create_directories(dir_target / "nested");
        auto w = WarpWriter::create(dir_target, WarpArchId::GEMMA4_UNIFIED);
        ASSERT_TRUE(w.ok()) << w.error;
        const std::string body = "abc";
        ASSERT_TRUE(
            w.value->write_section("meta", kWarpAlign4K, std::as_bytes(std::span<const char>(body)))
                .ok());
        EXPECT_FALSE(w.value->finalize().ok());
    }

    if (::geteuid() != 0U) {
        const auto ro_dir = tmp.path / "readonly_out";
        std::filesystem::create_directories(ro_dir);
        ASSERT_EQ(::chmod(ro_dir.c_str(), 0555), 0);
        EXPECT_FALSE(WarpWriter::create(ro_dir / "blocked.warp", WarpArchId::GEMMA4_UNIFIED).ok());
        (void)::chmod(ro_dir.c_str(), 0755);
    }

    // SafetensorsCheckpoint::open discovers a single custom-named .safetensors file in a directory.
    {
        const auto custom_dir = tmp.path / "custom_single_ckpt";
        std::filesystem::create_directories(custom_dir);
        const std::array<float, 4> vals{1.0F, 2.0F, 3.0F, 4.0F};
        const nlohmann::json hdr{
            {"w", {{"dtype", "F32"}, {"shape", {4}}, {"data_offsets", {0, 16}}}},
        };
        write_safetensors_raw(custom_dir / "weights.safetensors", hdr,
                              std::as_bytes(std::span<const float>(vals)));
        auto ckpt = SafetensorsCheckpoint::open(custom_dir);
        ASSERT_TRUE(ckpt.ok()) << ckpt.error;
        EXPECT_TRUE(ckpt.value->contains("w"));
    }

    EXPECT_EQ(round_up_u64(123ULL, 0ULL), 123ULL);
    EXPECT_EQ(round_up_u64(123ULL, 1ULL), 123ULL);
}

} // namespace
} // namespace warp
