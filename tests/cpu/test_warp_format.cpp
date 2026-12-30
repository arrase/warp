#include "warp/hash.hpp"
#include "warp/moe_layout.hpp"
#include "warp/safetensors.hpp"
#include "warp/warp_format.hpp"
#include "warp/warp_format_c.h"
#include "warp/warp_verify.hpp"
#include "warp/warp_vocab.hpp"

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
#include <thread>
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
    EXPECT_TRUE(is_valid_warp_arch_id(5U));
    EXPECT_FALSE(is_valid_warp_arch_id(6U));
    EXPECT_FALSE(is_valid_warp_arch_id(255U));

    EXPECT_EQ(warp_arch_name(WarpArchId::GEMMA4_UNIFIED), "gemma4_unified");
    EXPECT_EQ(warp_arch_name(WarpArchId::GEMMA4), "gemma4");
    EXPECT_EQ(warp_arch_name(WarpArchId::QWEN3_5), "qwen3_5");
    EXPECT_EQ(warp_arch_name(WarpArchId::QWEN4EXP), "qwen4_moe");
    EXPECT_EQ(warp_arch_name(WarpArchId::EMBEDDING_GEMMA2), "embedding_gemma2");

    ScopedTempDir tmp(std::filesystem::current_path());
    EXPECT_FALSE(WarpWriter::create(tmp.path / "bad_arch.warp", static_cast<WarpArchId>(6U)).ok());

    WarpHeaderBlock block{};
    block.file_header.magic = kWarpMagic;
    block.file_header.version = kWarpVersion;
    block.file_header.arch_id = 6U;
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

    // Verify exact QAT lattice recovery for sub-full-range groups (e.g. Gemma 4 26B MLP/MoE
    // weights whose per-group extrema lie in [-6, 6] or [-7, 5] rather than hitting -8/+7).
    {
        constexpr uint64_t kSubN = 64U;
        constexpr uint64_t kSubK = 32U;
        std::vector<uint16_t> sub_bf16(kSubN * kSubK, 0U);
        std::vector<float> sub_expected(kSubN * kSubK, 0.0F);
        constexpr std::array<std::pair<int, int>, 4U> kRanges = {
            std::pair{-7, 5},
            std::pair{-6, 6},
            std::pair{-5, 6},
            std::pair{-4, 5},
        };
        for (uint64_t r = 0; r < kSubN; ++r) {
            const auto [q_lo, q_hi] = kRanges[r % kRanges.size()];
            const float step = 0.0078125F * static_cast<float>(1U + (r % 5U)); // exact F16/BF16
            for (uint64_t j = 0; j < kSubK; ++j) {
                const int span = (q_hi - q_lo) + 1;
                const int q = q_lo + static_cast<int>((j + r) % static_cast<uint64_t>(span));
                const uint16_t bits = f32_to_bf16(static_cast<float>(q) * step);
                sub_bf16[(r * kSubK) + j] = bits;
                sub_expected[(r * kSubK) + j] = bf16_to_f32(bits);
            }
        }
        std::vector<uint8_t> sub_codes(int4_sym_g32_codes_bytes(kSubN, kSubK));
        std::vector<uint16_t> sub_scales(kSubN);
        const auto sub_q =
            quantize_qat_int4_sym_g32(std::as_bytes(std::span<const uint16_t>(sub_bf16)),
                                      DType::BF16, kSubN, kSubK, sub_codes, sub_scales, 2U);
        ASSERT_TRUE(sub_q.ok()) << sub_q.error;
        const auto sub_dq = dequantize_int4_sym_g32(sub_codes, sub_scales, kSubN, kSubK);
        ASSERT_TRUE(sub_dq.ok()) << sub_dq.error;
        for (size_t i = 0; i < sub_expected.size(); ++i) {
            EXPECT_NEAR((*sub_dq.value)[i], sub_expected[i], 1e-4F) << "sub-range mismatch @" << i;
        }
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

    // huggingface_hub v2+ deduplicated cache: snapshots/<sha>/shard -> ../../blobs/<etag>
    // -> ../../blobs/<xx>/<digest> under the shared hub/blobs/ directory.
    const auto hub_blobs_dir = tmp.path / "blobs" / "ab";
    std::filesystem::create_directories(hub_blobs_dir);
    const auto hub_blob_path = hub_blobs_dir / "ab1234sharedblob";
    write_safetensors_raw(hub_blob_path, hdr, std::as_bytes(std::span<const float>(vals)));
    std::filesystem::create_symlink("../../blobs/ab/ab1234sharedblob", blobs_dir / "etag_v2");
    const auto v2_snap_dir = repo_root / "snapshots" / "v2dedup";
    std::filesystem::create_directories(v2_snap_dir);
    std::filesystem::create_symlink("../../blobs/etag_v2",
                                    v2_snap_dir / "model-00001-of-00001.safetensors");
    std::ofstream v2_idx(v2_snap_dir / "model.safetensors.index.json", std::ios::trunc);
    v2_idx << nlohmann::json({{"weight_map", {{"w", "model-00001-of-00001.safetensors"}}}}).dump();
    v2_idx.close();
    auto v2_ckpt = SafetensorsCheckpoint::open(v2_snap_dir);
    ASSERT_TRUE(v2_ckpt.ok()) << v2_ckpt.error;
    const auto v2_got = v2_ckpt.value->read_f32("w");
    ASSERT_TRUE(v2_got.ok()) << v2_got.error;
    EXPECT_FLOAT_EQ((*v2_got.value)[3], 4.0F);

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

// Independent clean-room FP64 OCP FP8 E4M3 & UE8M0 oracle for CPU MXFP8 parity testing.
double decode_e4m3_oracle_f64(uint8_t code) noexcept {
    const double sign = ((code & 0x80U) != 0U) ? -1.0 : 1.0;
    const int exp = static_cast<int>((code >> 3U) & 0x0FU);
    const int mant = static_cast<int>(code & 0x07U);
    if (exp == 0) {
        return sign * std::ldexp(static_cast<double>(mant), -9);
    }
    return sign * std::ldexp(1.0 + (static_cast<double>(mant) / 8.0), exp - 7);
}

uint8_t encode_e4m3_oracle_f64(double value) noexcept {
    static const std::array<double, 127U> kMag = []() {
        std::array<double, 127U> t{};
        for (uint8_t c = 0U; c < 127U; ++c) {
            t[c] = decode_e4m3_oracle_f64(c);
        }
        return t;
    }();
    const uint8_t sign = std::signbit(value) ? 0x80U : 0x00U;
    const double a = std::fabs(value);
    if (a >= 448.0) {
        return static_cast<uint8_t>(sign | 0x7EU);
    }
    const auto hi =
        static_cast<size_t>(std::upper_bound(kMag.begin(), kMag.end(), a) - kMag.begin());
    const size_t lo = (hi > 0U) ? (hi - 1U) : 0U;
    const double d_lo = a - kMag[lo];
    const double d_hi = kMag[hi] - a;
    const size_t best = (d_hi < d_lo) ? hi : ((!(d_hi > d_lo) && (lo & 1U) != 0U) ? hi : lo);
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(best));
}

uint8_t compute_ue8m0_oracle_f64(double amax) noexcept {
    if (amax <= 0.0) {
        return kWarpMxfp8ScaleUnit;
    }
    int e = static_cast<int>(std::floor(std::log2(amax / 448.0))) - 1;
    while (amax > std::ldexp(448.0, e)) {
        ++e;
    }
    return static_cast<uint8_t>(std::clamp(e + 127, 0, 254));
}

TEST(Mxfp8G32Test, IndexSerializationValidationAndScaleGeometry) {
    EXPECT_EQ(warp_codec_name(WarpCodec::MXFP8), "MXFP8");
    EXPECT_EQ(parse_warp_codec("MXFP8"), WarpCodec::MXFP8);

    EXPECT_EQ(warp_mxfp8_scale_bytes(0ULL, 32ULL), 0ULL);
    EXPECT_EQ(warp_mxfp8_scale_bytes(1ULL, 0ULL), 0ULL);
    EXPECT_EQ(warp_mxfp8_scale_bytes(1ULL, 16ULL), 0ULL);
    EXPECT_EQ(warp_mxfp8_scale_bytes(1ULL, 33ULL), 0ULL);
    EXPECT_EQ(warp_mxfp8_scale_bytes(std::numeric_limits<uint64_t>::max(), 32ULL), 0ULL);
    EXPECT_EQ(warp_mxfp8_scale_bytes(1ULL, 32ULL), 512ULL);
    EXPECT_EQ(warp_mxfp8_scale_bytes(64ULL, 128ULL), 512ULL);
    EXPECT_EQ(warp_mxfp8_scale_bytes(129ULL, 160ULL), 2048ULL);
    EXPECT_EQ(warp_mxfp8_scale_bytes(262144ULL, 3840ULL), 31457280ULL);

    // Bijection and exact 128x4 swizzle check over non-multiple rows and cols.
    constexpr uint64_t kRows = 260ULL;
    constexpr uint64_t kCols = 160ULL;
    constexpr uint64_t kGroups = kCols / kWarpMxfp8GroupSize;
    const uint64_t total_scales = warp_mxfp8_scale_bytes(kRows, kCols);
    ASSERT_EQ(total_scales, 3072ULL);
    std::vector<uint8_t> seen(static_cast<size_t>(total_scales), 0U);
    for (uint64_t r = 0; r < kRows; ++r) {
        for (uint64_t kg = 0; kg < kGroups; ++kg) {
            const size_t idx = warp_mxfp8_scale_index(r, kg, kCols);
            ASSERT_LT(idx, seen.size());
            EXPECT_EQ(seen[idx], 0U) << "collision at row=" << r << " kg=" << kg;
            seen[idx] = 1U;
        }
    }
    EXPECT_EQ(warp_mxfp8_scale_index(0ULL, 0ULL, 0ULL), 0U);
    EXPECT_EQ(warp_mxfp8_scale_index(0ULL, 0ULL, 31ULL), 0U);

    // Serialize -> parse -> validate round-trip for a valid MXFP8 tensor descriptor.
    WarpTensorDesc desc;
    desc.name = "lm_head.weight";
    desc.section = "dense";
    desc.codec = WarpCodec::MXFP8;
    desc.shape = {130ULL, 160ULL};
    desc.data_offset = 0ULL;
    desc.data_size = 130ULL * 160ULL;
    desc.scales_offset = round_up_u64(desc.data_size, kWarpPlaneAlign);
    desc.scales_size = warp_mxfp8_scale_bytes(130ULL, 160ULL);
    desc.scales_dtype = std::string(kWarpMxfp8ScalesDtype);
    desc.scale_layout = std::string(kWarpMxfp8ScaleLayout);
    desc.group_size = kWarpMxfp8GroupSize;

    WarpTensorIndex idx;
    idx.schema_version = 1U;
    idx.tensors.push_back(desc);

    const std::string json_text = serialize_tensor_index(idx);
    const nlohmann::json parsed_json = nlohmann::json::parse(json_text);
    EXPECT_FALSE(parsed_json.at("tensors").at(0).contains("codes_layout"));

    auto parsed_idx = parse_tensor_index(json_text);
    ASSERT_TRUE(parsed_idx.ok()) << parsed_idx.error;
    ASSERT_EQ(parsed_idx.value->tensors.size(), 1U);
    EXPECT_EQ(parsed_idx.value->tensors[0].codec, WarpCodec::MXFP8);
    EXPECT_TRUE(parsed_idx.value->tensors[0].codes_layout.empty());

    SectionEntry sec{};
    std::memcpy(sec.name.data(), "dense", 5U);
    sec.size = desc.scales_offset + desc.scales_size;
    EXPECT_TRUE(
        validate_tensor_index(*parsed_idx.value, std::span<const SectionEntry, 1>(&sec, 1)).ok());

    // Negative index validation checks.
    auto expect_invalid = [&](const auto& mutator) {
        WarpTensorIndex bad = *parsed_idx.value;
        mutator(bad.tensors[0]);
        EXPECT_FALSE(validate_tensor_index(bad, std::span<const SectionEntry, 1>(&sec, 1)).ok());
    };
    expect_invalid([](WarpTensorDesc& d) { d.shape = {130ULL}; });
    expect_invalid([](WarpTensorDesc& d) { d.shape = {130ULL, 48ULL}; });
    expect_invalid([](WarpTensorDesc& d) { d.scales_dtype = "F16"; });
    expect_invalid([](WarpTensorDesc& d) { d.scale_layout = "tile_n64_k32"; });
    expect_invalid([](WarpTensorDesc& d) { d.codes_layout = "row_k_lo_hi"; });
    expect_invalid([](WarpTensorDesc& d) { d.group_size = 64U; });
    expect_invalid([](WarpTensorDesc& d) { d.data_size -= 1ULL; });
    expect_invalid([](WarpTensorDesc& d) { d.scales_size -= 1ULL; });
    expect_invalid([](WarpTensorDesc& d) { d.scales_offset += 64ULL; });
}

TEST(Mxfp8G32Test, QuantizerCleanRoomFp64OracleParityEdgeCasesAndRowRanges) {
    // Edge-case matrix: 1 row x 8 groups (256 cols) mirroring GPU Phase 05 edge cases.
    constexpr uint64_t kEdgeCols = 8ULL * kWarpMxfp8GroupSize;
    std::vector<uint16_t> edge_bf16(static_cast<size_t>(kEdgeCols), 0U);
    for (size_t j = 0U; j < 32U; ++j) {
        edge_bf16[j] = ((j & 1U) != 0U) ? 0x8000U : 0x0000U;        // Group 0: +/-0.0
        edge_bf16[192U + j] = static_cast<uint16_t>(1U + (j * 4U)); // Group 6: BF16 subnormals
    }
    edge_bf16[32U + 0U] = 0x43E0U;             // Group 1: +448.0 -> scale 0x7F
    edge_bf16[32U + 1U] = 0xC3E0U;             // -448.0
    edge_bf16[32U + 2U] = f32_to_bf16(432.0F); // Exact E4M3 tie -> 0x7E
    edge_bf16[32U + 3U] = 0x8000U;             // -0.0 in non-zero group -> 0x80
    edge_bf16[32U + 4U] = f32_to_bf16(1.0F);
    edge_bf16[32U + 5U] = f32_to_bf16(-1.0F);
    edge_bf16[64U + 0U] = 0x43E1U; // Group 2: 450.0 -> scale 0x80
    edge_bf16[64U + 1U] = f32_to_bf16(-224.0F);
    edge_bf16[96U + 0U] = 0x4360U; // Group 3: 224.0 -> scale 0x7E
    edge_bf16[96U + 1U] = f32_to_bf16(-1.0F);
    edge_bf16[128U + 0U] = 0x477EU; // Group 4: 65024.0 -> scale 0x87
    edge_bf16[128U + 1U] = f32_to_bf16(-1024.0F);
    edge_bf16[160U + 0U] = 0x7F7FU; // Group 5: max finite BF16 -> scale 0xF7 (!= 0xFF)
    edge_bf16[160U + 1U] = 0xFF7FU;
    edge_bf16[224U + 0U] = f32_to_bf16(1.0F); // Group 7: E4M3 subnormal/underflow ties (scale 0x77)
    edge_bf16[224U + 1U] = f32_to_bf16(std::ldexp(1.0F, -10) * std::ldexp(1.0F, -8));
    edge_bf16[224U + 2U] = f32_to_bf16(std::ldexp(1.5F, -9) * std::ldexp(1.0F, -8));
    edge_bf16[224U + 3U] = f32_to_bf16(std::ldexp(2.5F, -9) * std::ldexp(1.0F, -8));
    edge_bf16[224U + 4U] = f32_to_bf16(std::ldexp(7.5F, -9) * std::ldexp(1.0F, -8));
    edge_bf16[224U + 5U] = f32_to_bf16(std::ldexp(1.0F, -6) * std::ldexp(1.0F, -8));
    edge_bf16[224U + 6U] = 0x0080U; // smallest normal BF16

    // Sentinel pre-fill to prove every output byte and padded scale cell is explicitly written.
    std::vector<uint8_t> codes(static_cast<size_t>(kEdgeCols), 0xA5U);
    std::vector<uint8_t> scales(static_cast<size_t>(warp_mxfp8_scale_bytes(1ULL, kEdgeCols)),
                                0xA5U);
    ASSERT_TRUE(quantize_mxfp8_g32_bf16_rows(edge_bf16, 1ULL, kEdgeCols, codes, scales));

    // Compare bit-for-bit against independent FP64 oracle.
    for (uint64_t kg = 0; kg < 8ULL; ++kg) {
        const size_t base = static_cast<size_t>(kg * 32ULL);
        double amax = 0.0;
        for (size_t j = 0; j < 32U; ++j) {
            amax = std::max(amax, std::fabs(bf16_to_f64(edge_bf16[base + j])));
        }
        const uint8_t exp_scale = compute_ue8m0_oracle_f64(amax);
        const uint8_t got_scale = scales[warp_mxfp8_scale_index(0ULL, kg, kEdgeCols)];
        EXPECT_EQ(got_scale, exp_scale) << "kg=" << kg;
        EXPECT_NE(got_scale, kWarpMxfp8ScaleNaN) << "kg=" << kg;
        const int e = static_cast<int>(exp_scale) - 127;
        for (size_t j = 0; j < 32U; ++j) {
            const uint8_t exp_code =
                (amax == 0.0)
                    ? 0U
                    : encode_e4m3_oracle_f64(std::ldexp(bf16_to_f64(edge_bf16[base + j]), -e));
            EXPECT_EQ(codes[base + j], exp_code) << "kg=" << kg << " j=" << j;
        }
    }
    EXPECT_EQ(scales[warp_mxfp8_scale_index(0ULL, 0ULL, kEdgeCols)], 0x7FU);
    EXPECT_EQ(scales[warp_mxfp8_scale_index(0ULL, 1ULL, kEdgeCols)], 0x7FU);
    EXPECT_EQ(scales[warp_mxfp8_scale_index(0ULL, 2ULL, kEdgeCols)], 0x80U);
    EXPECT_EQ(scales[warp_mxfp8_scale_index(0ULL, 3ULL, kEdgeCols)], 0x7EU);
    EXPECT_EQ(scales[warp_mxfp8_scale_index(0ULL, 4ULL, kEdgeCols)], 0x87U);
    EXPECT_EQ(scales[warp_mxfp8_scale_index(0ULL, 5ULL, kEdgeCols)], 0xF7U);
    EXPECT_EQ(scales[warp_mxfp8_scale_index(0ULL, 6ULL, kEdgeCols)], 0x00U);
    EXPECT_EQ(codes[32U + 0U], 0x7EU);
    EXPECT_EQ(codes[32U + 1U], 0xFEU);
    EXPECT_EQ(codes[32U + 2U], 0x7EU);
    EXPECT_EQ(codes[32U + 3U], 0x80U);
    for (size_t j = 0; j < 32U; ++j) {
        EXPECT_EQ(codes[j], 0x00U);
    }

    // Exhaustive bit-exact check over ALL 65,280 finite BF16 bit patterns (2040 groups of 32).
    {
        constexpr uint64_t kAllFiniteCols = 65280ULL;
        std::vector<uint16_t> all_bf16;
        all_bf16.reserve(static_cast<size_t>(kAllFiniteCols));
        for (uint32_t raw = 0U; raw <= 0xFFFFU; ++raw) {
            if ((raw & 0x7F80U) != 0x7F80U) {
                all_bf16.push_back(static_cast<uint16_t>(raw));
            }
        }
        ASSERT_EQ(all_bf16.size(), kAllFiniteCols);
        std::vector<uint8_t> all_codes(static_cast<size_t>(kAllFiniteCols), 0xA5U);
        std::vector<uint8_t> all_scales(
            static_cast<size_t>(warp_mxfp8_scale_bytes(1ULL, kAllFiniteCols)), 0xA5U);
        ASSERT_TRUE(
            quantize_mxfp8_g32_bf16_rows(all_bf16, 1ULL, kAllFiniteCols, all_codes, all_scales));
        for (uint64_t kg = 0; kg < kAllFiniteCols / kWarpMxfp8GroupSize; ++kg) {
            const size_t base = static_cast<size_t>(kg * kWarpMxfp8GroupSize);
            double amax = 0.0;
            for (size_t j = 0; j < 32U; ++j) {
                amax = std::max(amax, std::fabs(bf16_to_f64(all_bf16[base + j])));
            }
            const uint8_t exp_scale = compute_ue8m0_oracle_f64(amax);
            ASSERT_EQ(all_scales[warp_mxfp8_scale_index(0ULL, kg, kAllFiniteCols)], exp_scale)
                << "kg=" << kg;
            const int e = static_cast<int>(exp_scale) - 127;
            for (size_t j = 0; j < 32U; ++j) {
                const uint8_t exp_code =
                    (amax == 0.0)
                        ? 0U
                        : encode_e4m3_oracle_f64(std::ldexp(bf16_to_f64(all_bf16[base + j]), -e));
                ASSERT_EQ(all_codes[base + j], exp_code) << "kg=" << kg << " j=" << j;
            }
        }
    }

    // Multi-tile matrix + row-range chunk parity + 0x7F pad audit.
    // 135 rows x 160 cols = 21,600 elements (covers > 128 rows and non-multiple-of-4 k_groups=5).
    constexpr uint64_t kRows = 135ULL;
    constexpr uint64_t kCols = 160ULL;
    std::vector<uint16_t> full_bf16(static_cast<size_t>(kRows * kCols), 0U);
    uint32_t bit_cursor = 0U;
    for (uint16_t& elem : full_bf16) {
        while ((bit_cursor & 0x7F80U) == 0x7F80U) {
            bit_cursor = (bit_cursor + 1U) & 0xFFFFU;
        }
        elem = static_cast<uint16_t>(bit_cursor);
        bit_cursor = (bit_cursor + 3U) & 0xFFFFU;
    }

    std::vector<uint8_t> full_codes(static_cast<size_t>(kRows * kCols), 0xA5U);
    std::vector<uint8_t> full_scales(static_cast<size_t>(warp_mxfp8_scale_bytes(kRows, kCols)),
                                     0xA5U);
    ASSERT_TRUE(quantize_mxfp8_g32_bf16_rows(full_bf16, kRows, kCols, full_codes, full_scales));

    // Verify all active groups against FP64 oracle and all padded scale cells == 0x7F.
    std::vector<uint8_t> is_active_scale(full_scales.size(), 0U);
    for (uint64_t r = 0; r < kRows; ++r) {
        for (uint64_t kg = 0; kg < kCols / kWarpMxfp8GroupSize; ++kg) {
            const size_t base = static_cast<size_t>((r * kCols) + (kg * kWarpMxfp8GroupSize));
            double amax = 0.0;
            for (size_t j = 0; j < 32U; ++j) {
                amax = std::max(amax, std::fabs(bf16_to_f64(full_bf16[base + j])));
            }
            const uint8_t exp_scale = compute_ue8m0_oracle_f64(amax);
            const size_t s_idx = warp_mxfp8_scale_index(r, kg, kCols);
            is_active_scale[s_idx] = 1U;
            ASSERT_EQ(full_scales[s_idx], exp_scale) << "r=" << r << " kg=" << kg;
            const int e = static_cast<int>(exp_scale) - 127;
            for (size_t j = 0; j < 32U; ++j) {
                const uint8_t exp_code =
                    (amax == 0.0)
                        ? 0U
                        : encode_e4m3_oracle_f64(std::ldexp(bf16_to_f64(full_bf16[base + j]), -e));
                ASSERT_EQ(full_codes[base + j], exp_code)
                    << "r=" << r << " kg=" << kg << " j=" << j;
            }
        }
    }
    for (size_t i = 0; i < full_scales.size(); ++i) {
        EXPECT_NE(full_scales[i], kWarpMxfp8ScaleNaN) << "scale byte " << i;
        if (is_active_scale[i] == 0U) {
            EXPECT_EQ(full_scales[i], kWarpMxfp8ScaleUnit) << "padded scale byte " << i;
        }
    }

    // Verify chunked row-range [0, 128) + [128, 135) matches single-shot bit-for-bit.
    std::vector<uint8_t> chunk_codes(static_cast<size_t>(kRows * kCols), 0xA5U);
    std::vector<uint8_t> chunk_scales(full_scales.size(), 0xA5U);
    const std::span<const uint16_t> src_span(full_bf16);
    const std::span<uint8_t> dst_span(chunk_codes);
    ASSERT_TRUE(quantize_mxfp8_g32_bf16_row_range(src_span.subspan(0U, 128U * kCols), kRows, kCols,
                                                  0ULL, 128ULL, dst_span.subspan(0U, 128U * kCols),
                                                  chunk_scales));
    ASSERT_TRUE(quantize_mxfp8_g32_bf16_row_range(
        src_span.subspan(128U * kCols, 7U * kCols), kRows, kCols, 128ULL, kRows,
        dst_span.subspan(128U * kCols, 7U * kCols), chunk_scales));
    EXPECT_EQ(chunk_codes, full_codes);
    EXPECT_EQ(chunk_scales, full_scales);

    // Negative controls: NaN, +/-Inf, bad dims, unaligned row range, buffer mismatches.
    std::vector<uint16_t> bad_bf16 = edge_bf16;
    bad_bf16[5] = 0x7FC0U;
    EXPECT_FALSE(quantize_mxfp8_g32_bf16_rows(bad_bf16, 1ULL, kEdgeCols, codes, scales));
    bad_bf16[5] = 0x7F80U;
    EXPECT_FALSE(quantize_mxfp8_g32_bf16_rows(bad_bf16, 1ULL, kEdgeCols, codes, scales));
    bad_bf16[5] = 0xFF80U;
    EXPECT_FALSE(quantize_mxfp8_g32_bf16_rows(bad_bf16, 1ULL, kEdgeCols, codes, scales));
    EXPECT_FALSE(quantize_mxfp8_g32_bf16_rows(edge_bf16, 0ULL, kEdgeCols, codes, scales));
    EXPECT_FALSE(quantize_mxfp8_g32_bf16_rows(edge_bf16, 1ULL, 30ULL, codes, scales));
    EXPECT_FALSE(quantize_mxfp8_g32_bf16_rows(edge_bf16, 1ULL, kEdgeCols, {}, scales));
    EXPECT_FALSE(quantize_mxfp8_g32_bf16_rows(edge_bf16, 1ULL, kEdgeCols, codes, {}));
    EXPECT_FALSE(quantize_mxfp8_g32_bf16_row_range(
        src_span.subspan(1U * kCols, 127U * kCols), kRows, kCols, 1ULL, 128ULL,
        dst_span.subspan(1U * kCols, 127U * kCols), chunk_scales));
}

TEST(Nvfp4PlanesTest, Ue4m3EncodeDecodeBoundariesAndSaturation) {
    // Zero, negative, and NaN inputs map to 0x00.
    EXPECT_EQ(f32_to_ue4m3_sat(0.0F), kWarpNvfp4ScaleZero);
    EXPECT_EQ(f32_to_ue4m3_sat(-0.0F), kWarpNvfp4ScaleZero);
    EXPECT_EQ(f32_to_ue4m3_sat(-1.0F), kWarpNvfp4ScaleZero);
    EXPECT_EQ(f32_to_ue4m3_sat(std::numeric_limits<float>::quiet_NaN()), kWarpNvfp4ScaleZero);
    EXPECT_FLOAT_EQ(ue4m3_to_f32(kWarpNvfp4ScaleZero), 0.0F);

    // Finite positive non-zero values below 2^-9 saturate to subnormal floor 0x01 (never zeroed).
    EXPECT_EQ(f32_to_ue4m3_sat(1e-30F), kWarpNvfp4ScaleMinNonZero);
    EXPECT_EQ(f32_to_ue4m3_sat(std::ldexp(1.0F, -20)), kWarpNvfp4ScaleMinNonZero);
    EXPECT_EQ(f32_to_ue4m3_sat(std::ldexp(1.0F, -10)), kWarpNvfp4ScaleMinNonZero);
    EXPECT_EQ(f32_to_ue4m3_sat(kWarpNvfp4ScaleMinFloat), kWarpNvfp4ScaleMinNonZero);
    EXPECT_FLOAT_EQ(ue4m3_to_f32(kWarpNvfp4ScaleMinNonZero), std::ldexp(1.0F, -9));

    // Subnormal RNE ties and subnormal-to-normal boundary.
    EXPECT_EQ(f32_to_ue4m3_sat(std::ldexp(1.5F, -9)), 0x02U);
    EXPECT_EQ(f32_to_ue4m3_sat(std::ldexp(2.5F, -9)), 0x02U);
    EXPECT_EQ(f32_to_ue4m3_sat(std::ldexp(7.5F, -9)), 0x08U);
    EXPECT_FLOAT_EQ(ue4m3_to_f32(0x07U), std::ldexp(7.0F, -9));
    EXPECT_FLOAT_EQ(ue4m3_to_f32(0x08U), std::ldexp(1.0F, -6));

    // Unit (1.0 -> 0x38) and max finite saturation (448.0 -> 0x7E, never 0x7F or 0x00).
    EXPECT_EQ(f32_to_ue4m3_sat(1.0F), kWarpNvfp4ScaleUnit);
    EXPECT_FLOAT_EQ(ue4m3_to_f32(kWarpNvfp4ScaleUnit), 1.0F);
    EXPECT_EQ(f32_to_ue4m3_sat(432.0F), kWarpNvfp4ScaleMax);
    EXPECT_EQ(f32_to_ue4m3_sat(448.0F), kWarpNvfp4ScaleMax);
    EXPECT_EQ(f32_to_ue4m3_sat(449.0F), kWarpNvfp4ScaleMax);
    EXPECT_EQ(f32_to_ue4m3_sat(1e20F), kWarpNvfp4ScaleMax);
    EXPECT_EQ(f32_to_ue4m3_sat(std::numeric_limits<float>::infinity()), kWarpNvfp4ScaleMax);
    EXPECT_FLOAT_EQ(ue4m3_to_f32(kWarpNvfp4ScaleMax), 448.0F);

    // Exhaustive round-trip parity against independent FP64 E4M3 oracle across [0x00, 0x7E].
    float prev = -1.0F;
    for (uint32_t raw = 0U; raw <= kWarpNvfp4ScaleMax; ++raw) {
        const auto code = static_cast<uint8_t>(raw);
        const float decoded = ue4m3_to_f32(code);
        EXPECT_TRUE(std::isfinite(decoded)) << "code=0x" << std::hex << raw;
        EXPECT_DOUBLE_EQ(static_cast<double>(decoded), decode_e4m3_oracle_f64(code))
            << "code=0x" << std::hex << raw;
        EXPECT_GT(decoded, prev) << "non-monotonic at code=0x" << std::hex << raw;
        EXPECT_EQ(f32_to_ue4m3_sat(decoded), code) << "code=0x" << std::hex << raw;
        prev = decoded;
    }

    // Illegal bytes 0x7F (E4M3 NaN) and 0x80..0xFF (negative/sign-bit set) decode to NaN.
    for (uint32_t raw = 0x7FU; raw <= 0xFFU; ++raw) {
        EXPECT_TRUE(std::isnan(ue4m3_to_f32(static_cast<uint8_t>(raw))))
            << "code=0x" << std::hex << raw;
    }
}

TEST(Nvfp4PlanesTest, GeometryDequantizeAndIndexValidation) {
    EXPECT_EQ(warp_codec_name(WarpCodec::FP8), "FP8");
    EXPECT_EQ(parse_warp_codec("FP8"), WarpCodec::FP8);
    EXPECT_EQ(warp_codec_name(WarpCodec::NVFP4_PLANES), "NVFP4_PLANES");
    EXPECT_EQ(parse_warp_codec("NVFP4_PLANES"), WarpCodec::NVFP4_PLANES);

    EXPECT_EQ(warp_nvfp4_codes_bytes(0ULL, 64ULL), 0ULL);
    EXPECT_EQ(warp_nvfp4_codes_bytes(128ULL, 0ULL), 0ULL);
    EXPECT_EQ(warp_nvfp4_codes_bytes(128ULL, 8ULL), 0ULL);
    EXPECT_EQ(warp_nvfp4_codes_bytes(128ULL, 64ULL), 4096ULL);
    EXPECT_EQ(warp_nvfp4_codes_bytes(9216ULL, 2560ULL), 11796480ULL);

    EXPECT_EQ(warp_nvfp4_scale_bytes(0ULL, 64ULL), 0ULL);
    EXPECT_EQ(warp_nvfp4_scale_bytes(128ULL, 8ULL), 0ULL);
    EXPECT_EQ(warp_nvfp4_scale_bytes(std::numeric_limits<uint64_t>::max(), 64ULL), 0ULL);
    EXPECT_EQ(warp_nvfp4_scale_bytes(1ULL, 16ULL), 512ULL);
    EXPECT_EQ(warp_nvfp4_scale_bytes(128ULL, 64ULL), 512ULL);
    EXPECT_EQ(warp_nvfp4_scale_bytes(129ULL, 80ULL), 2048ULL);
    EXPECT_EQ(warp_nvfp4_scale_bytes(9216ULL, 2560ULL), 1474560ULL);

    // Bijection over non-multiple rows and cols (260 x 80 -> 3 x 2 tiles = 3072 B).
    constexpr uint64_t kBioRows = 260ULL;
    constexpr uint64_t kBioCols = 80ULL;
    constexpr uint64_t kBioGroups = kBioCols / kWarpNvfp4GroupSize;
    const uint64_t bio_scale_bytes = warp_nvfp4_scale_bytes(kBioRows, kBioCols);
    ASSERT_EQ(bio_scale_bytes, 3072ULL);
    std::vector<uint8_t> seen(static_cast<size_t>(bio_scale_bytes), 0U);
    for (uint64_t r = 0; r < kBioRows; ++r) {
        for (uint64_t kg = 0; kg < kBioGroups; ++kg) {
            const size_t idx = warp_nvfp4_scale_index(r, kg, kBioCols);
            ASSERT_LT(idx, seen.size());
            EXPECT_EQ(seen[idx], 0U) << "collision at row=" << r << " kg=" << kg;
            seen[idx] = 1U;
        }
    }
    EXPECT_EQ(warp_nvfp4_scale_index(0ULL, 0ULL, 0ULL), 0U);
    EXPECT_EQ(warp_nvfp4_scale_index(0ULL, 0ULL, 15ULL), 0U);

    // Clean-room FP64 dequantize round-trip over all 16 E2M1 codes and boundary UE4M3 scales.
    constexpr uint64_t kN = 128ULL;
    constexpr uint64_t kK = 64ULL;
    constexpr uint64_t kGroups = kK / kWarpNvfp4GroupSize;
    constexpr float kGlobalScale = 0.015625F;
    constexpr std::array<double, 16> kOracleE2m1{
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    };

    std::vector<uint8_t> codes(static_cast<size_t>(warp_nvfp4_codes_bytes(kN, kK)), 0xA5U);
    std::vector<uint8_t> scales(static_cast<size_t>(warp_nvfp4_scale_bytes(kN, kK)), 0x00U);
    const std::array<uint8_t, 4> test_scales{
        kWarpNvfp4ScaleZero,
        kWarpNvfp4ScaleMinNonZero,
        kWarpNvfp4ScaleUnit,
        kWarpNvfp4ScaleMax,
    };
    for (uint64_t r = 0; r < kN; ++r) {
        for (uint64_t kg = 0; kg < kGroups; ++kg) {
            const uint8_t s = test_scales[(r + kg) % test_scales.size()];
            scales[warp_nvfp4_scale_index(r, kg, kK)] = s;
            for (uint64_t b = 0; b < 8ULL; ++b) {
                const auto lo = static_cast<uint8_t>((2U * b) & 0x0FU);
                const auto hi = static_cast<uint8_t>(((2U * b) + 1U) & 0x0FU);
                codes[static_cast<size_t>((r * (kK / 2ULL)) + (kg * 8ULL) + b)] =
                    static_cast<uint8_t>(lo | (hi << 4U));
            }
        }
    }

    auto dq = dequantize_nvfp4_planes(codes, scales, kGlobalScale, kN, kK);
    ASSERT_TRUE(dq.ok()) << dq.error;
    ASSERT_EQ(dq.value->size(), kN * kK);
    for (uint64_t r = 0; r < kN; ++r) {
        for (uint64_t kg = 0; kg < kGroups; ++kg) {
            const uint8_t s = test_scales[(r + kg) % test_scales.size()];
            const double scale_f64 = decode_e4m3_oracle_f64(s) * static_cast<double>(kGlobalScale);
            for (uint64_t j = 0; j < kWarpNvfp4GroupSize; ++j) {
                const auto exp_val = static_cast<float>(kOracleE2m1[j] * scale_f64);
                EXPECT_FLOAT_EQ((*dq.value)[static_cast<size_t>((r * kK) + (kg * 16ULL) + j)],
                                exp_val)
                    << "r=" << r << " kg=" << kg << " j=" << j;
            }
        }
    }

    // Row slice parity and negative dequantize controls.
    auto dq_slice = dequantize_nvfp4_planes_rows(codes, scales, kGlobalScale, kN, kK, 64ULL, 32ULL);
    ASSERT_TRUE(dq_slice.ok()) << dq_slice.error;
    ASSERT_EQ(dq_slice.value->size(), 32U * kK);
    for (size_t i = 0; i < dq_slice.value->size(); ++i) {
        EXPECT_FLOAT_EQ((*dq_slice.value)[i], (*dq.value)[(64U * kK) + i]);
    }

    EXPECT_FALSE(dequantize_nvfp4_planes(codes, scales, 0.0F, kN, kK).ok());
    EXPECT_FALSE(dequantize_nvfp4_planes(codes, scales, -1.0F, kN, kK).ok());
    EXPECT_FALSE(
        dequantize_nvfp4_planes(codes, scales, std::numeric_limits<float>::quiet_NaN(), kN, kK)
            .ok());
    EXPECT_FALSE(
        dequantize_nvfp4_planes_rows(codes, scales, kGlobalScale, kN, kK, 129ULL, 1ULL).ok());
    std::vector<uint8_t> bad_scales = scales;
    bad_scales[warp_nvfp4_scale_index(0ULL, 0ULL, kK)] = 0x7FU;
    EXPECT_FALSE(dequantize_nvfp4_planes(codes, bad_scales, kGlobalScale, kN, kK).ok());
    bad_scales[warp_nvfp4_scale_index(0ULL, 0ULL, kK)] = 0x80U;
    EXPECT_FALSE(dequantize_nvfp4_planes(codes, bad_scales, kGlobalScale, kN, kK).ok());

    // FP8 and NVFP4_PLANES tensor index serialize -> parse -> validate round-trip.
    WarpTensorDesc fp8_desc;
    fp8_desc.name = "attn.q_proj.weight";
    fp8_desc.section = "dense";
    fp8_desc.codec = WarpCodec::FP8;
    fp8_desc.shape = {64ULL, 128ULL};
    fp8_desc.data_offset = 0ULL;
    fp8_desc.data_size = 64ULL * 128ULL;
    fp8_desc.scales_dtype = std::string(kWarpFp8ScalesDtype);
    fp8_desc.global_scale = 0.0025F;

    WarpTensorDesc nvfp4_desc;
    nvfp4_desc.name = "mlp.down_proj.weight";
    nvfp4_desc.section = "dense";
    nvfp4_desc.codec = WarpCodec::NVFP4_PLANES;
    nvfp4_desc.shape = {128ULL, 64ULL};
    nvfp4_desc.data_offset = round_up_u64(fp8_desc.data_size, kWarpPlaneAlign);
    nvfp4_desc.data_size = warp_nvfp4_codes_bytes(128ULL, 64ULL);
    nvfp4_desc.scales_offset =
        round_up_u64(nvfp4_desc.data_offset + nvfp4_desc.data_size, kWarpPlaneAlign);
    nvfp4_desc.scales_size = warp_nvfp4_scale_bytes(128ULL, 64ULL);
    nvfp4_desc.scales_dtype = std::string(kWarpNvfp4ScalesDtype);
    nvfp4_desc.scale_layout = std::string(kWarpNvfp4ScaleLayout);
    nvfp4_desc.codes_layout = std::string(kWarpNvfp4CodesLayout);
    nvfp4_desc.group_size = kWarpNvfp4GroupSize;
    nvfp4_desc.global_scale = 0.00125F;

    WarpTensorDesc bf16_desc;
    bf16_desc.name = "norm.weight";
    bf16_desc.section = "dense";
    bf16_desc.codec = WarpCodec::BF16;
    bf16_desc.shape = {128ULL};
    bf16_desc.data_offset =
        round_up_u64(nvfp4_desc.scales_offset + nvfp4_desc.scales_size, kWarpPlaneAlign);
    bf16_desc.data_size = 128ULL * 2ULL;

    WarpTensorIndex idx;
    idx.schema_version = 1U;
    idx.tensors = {fp8_desc, nvfp4_desc, bf16_desc};

    const std::string json_text = serialize_tensor_index(idx);
    auto parsed = parse_tensor_index(json_text);
    ASSERT_TRUE(parsed.ok()) << parsed.error;
    ASSERT_EQ(parsed.value->tensors.size(), 3U);
    EXPECT_FLOAT_EQ(parsed.value->tensors[0].global_scale, fp8_desc.global_scale);
    EXPECT_FLOAT_EQ(parsed.value->tensors[1].global_scale, nvfp4_desc.global_scale);
    EXPECT_FLOAT_EQ(parsed.value->tensors[2].global_scale, 0.0F);

    SectionEntry sec{};
    std::memcpy(sec.name.data(), "dense", 5U);
    sec.size = bf16_desc.data_offset + bf16_desc.data_size;
    EXPECT_TRUE(
        validate_tensor_index(*parsed.value, std::span<const SectionEntry, 1>(&sec, 1)).ok());

    auto expect_invalid = [&](size_t tensor_idx, const auto& mutator) {
        WarpTensorIndex bad = *parsed.value;
        mutator(bad.tensors[tensor_idx]);
        EXPECT_FALSE(validate_tensor_index(bad, std::span<const SectionEntry, 1>(&sec, 1)).ok());
    };
    // FP8 negative controls.
    expect_invalid(0U, [](WarpTensorDesc& d) { d.shape = {64ULL}; });
    expect_invalid(0U, [](WarpTensorDesc& d) { d.shape = {64ULL, 24ULL}; });
    expect_invalid(0U, [](WarpTensorDesc& d) { d.scales_dtype = "UE4M3"; });
    expect_invalid(0U, [](WarpTensorDesc& d) { d.global_scale = 0.0F; });
    expect_invalid(0U, [](WarpTensorDesc& d) { d.global_scale = -0.1F; });
    expect_invalid(
        0U, [](WarpTensorDesc& d) { d.global_scale = std::numeric_limits<float>::quiet_NaN(); });
    expect_invalid(0U, [](WarpTensorDesc& d) { d.scales_size = 256ULL; });
    expect_invalid(0U, [](WarpTensorDesc& d) { d.group_size = 16U; });
    expect_invalid(0U, [](WarpTensorDesc& d) { d.data_size -= 1ULL; });

    // NVFP4_PLANES negative controls.
    expect_invalid(1U, [](WarpTensorDesc& d) { d.shape = {64ULL, 64ULL}; });
    expect_invalid(1U, [](WarpTensorDesc& d) { d.shape = {128ULL, 32ULL}; });
    expect_invalid(1U, [](WarpTensorDesc& d) { d.scales_dtype = "UE8M0"; });
    expect_invalid(1U, [](WarpTensorDesc& d) { d.scale_layout = "tile_n64_k32"; });
    expect_invalid(1U, [](WarpTensorDesc& d) { d.codes_layout = "col_major"; });
    expect_invalid(1U, [](WarpTensorDesc& d) { d.group_size = 32U; });
    expect_invalid(1U, [](WarpTensorDesc& d) { d.global_scale = 0.0F; });
    expect_invalid(1U, [](WarpTensorDesc& d) { d.global_scale = -1.0F; });
    expect_invalid(1U, [](WarpTensorDesc& d) { d.data_size -= 1ULL; });
    expect_invalid(1U, [](WarpTensorDesc& d) { d.scales_size -= 1ULL; });

    // Non-FP8/NVFP4 codecs must reject non-zero global_scale.
    expect_invalid(2U, [](WarpTensorDesc& d) { d.global_scale = 1.0F; });
    expect_invalid(
        2U, [](WarpTensorDesc& d) { d.global_scale = std::numeric_limits<float>::quiet_NaN(); });
}

TEST(WarpVocabTableTest, ParsesDecodesAndPrecomputesTokenFlags) {
    const std::string tok_json = R"({
        "version": "1.0",
        "model": {
            "type": "BPE",
            "vocab": {
                "<pad>": 0,
                "\u2581hello": 1,
                "\u2581world! ": 2,
                "<0x0A>": 3,
                "<0xC3>": 4,
                "<0xA9>": 5,
                "<0xF0>": 6,
                "<0x9F>": 7,
                "<0x98>": 8,
                "<0x80>": 9,
                "```": 10,
                "```python\n": 11,
                "`": 12,
                "``": 13,
                "``code": 14,
                "end``": 15,
                "\n```\n": 16,
                "```a```": 17,
                "````": 18,
                "done.\t": 19,
                "   ": 20,
                "caf\u00e9": 21,
                "``````": 23,
                "<0xC0>": 24,
                "<0xF5>": 25
            }
        },
        "added_tokens": [
            {"id": 0, "content": "<pad>", "special": true},
            {"id": 22, "content": "<eos>", "special": true}
        ]
    })";

    // Also test loading via WarpVocabTable::load_from_warp from a real .warp file.
    ScopedTempDir tmp(std::filesystem::current_path());
    const auto warp_path = tmp.path / "vocab_test.warp";
    {
        auto w = WarpWriter::create(warp_path, WarpArchId::GEMMA4_UNIFIED);
        ASSERT_TRUE(w.ok()) << w.error;
        ASSERT_TRUE(w.value
                        ->write_section("tokenizer", kWarpAlign4K,
                                        std::as_bytes(std::span<const char>(tok_json)))
                        .ok());
        ASSERT_TRUE(w.value->finalize().ok());
    }
    auto wf = WarpFile::open(warp_path);
    ASSERT_TRUE(wf.ok()) << wf.error;

    auto vocab_res = WarpVocabTable::load_from_warp(*wf.value);
    ASSERT_TRUE(vocab_res.ok()) << vocab_res.error;
    const WarpVocabTable& vocab = *vocab_res.value;

    EXPECT_EQ(vocab.vocab_size(), 26U);
    EXPECT_EQ(vocab.raw_piece(0), "<pad>");
    EXPECT_EQ(vocab.raw_piece(22), "<eos>");
    EXPECT_TRUE(vocab.raw_piece(-1).empty());
    EXPECT_TRUE(vocab.raw_piece(26).empty());

    // Reverse lookup (raw pieces & added_tokens).
    EXPECT_EQ(vocab.find_token_id("<pad>"), 0);
    EXPECT_EQ(vocab.find_token_id("\xE2\x96\x81hello"), 1);
    EXPECT_EQ(vocab.find_token_id("```"), 10);
    EXPECT_EQ(vocab.find_token_id("<eos>"), 22);
    EXPECT_EQ(vocab.find_token_id("nonexistent"), std::nullopt);

    // Metaspace and <0xHH> byte-fallback decoding.
    EXPECT_EQ(vocab.decode_piece(1), " hello");
    EXPECT_EQ(vocab.decode_piece(2), " world! ");
    EXPECT_EQ(vocab.decode_piece(3), "\n");
    EXPECT_EQ(vocab.decode_tokens(std::array<int32_t, 2>{4, 5}), "\xC3\xA9");
    EXPECT_EQ(vocab.decode_tokens(std::array<int32_t, 4>{6, 7, 8, 9}), "\xF0\x9F\x98\x80");
    EXPECT_EQ(vocab.decode_tokens(std::array<int32_t, 3>{1, 2, 3}), " hello world! \n");
    EXPECT_TRUE(vocab.decode_piece(-1).empty());
    EXPECT_TRUE(vocab.decode_piece(99).empty());

    const auto flags = vocab.token_flags();
    ASSERT_EQ(flags.size(), 26U);

    // Sentence / newline endings.
    EXPECT_EQ(flags[1].ends_sentence_or_newline, 0U);
    EXPECT_EQ(flags[2].ends_sentence_or_newline, 1U);  // " world! " -> trimmed '!'
    EXPECT_EQ(flags[3].ends_sentence_or_newline, 1U);  // <0x0A> -> '\n'
    EXPECT_EQ(flags[11].ends_sentence_or_newline, 1U); // "```python\n"
    EXPECT_EQ(flags[19].ends_sentence_or_newline, 1U); // "done.\t" -> trimmed '.'
    EXPECT_EQ(flags[20].ends_sentence_or_newline, 0U); // "   "

    // UTF-8 incomplete tail (missing continuation byte count) & leading continuation count flags.
    EXPECT_EQ(flags[4].utf8_incomplete_tail, 1U); // 0xC3 (2-byte lead, 1 missing)
    EXPECT_EQ(flags[4].is_utf8_continuation_start, 0U);
    EXPECT_EQ(flags[4].is_all_utf8_continuation, 0U);
    EXPECT_EQ(flags[5].utf8_incomplete_tail, 0U); // 0xA9 (1 continuation byte)
    EXPECT_EQ(flags[5].is_utf8_continuation_start, 1U);
    EXPECT_EQ(flags[5].is_all_utf8_continuation, 1U);
    EXPECT_EQ(flags[6].utf8_incomplete_tail, 3U); // 0xF0 (4-byte lead, 3 missing)
    EXPECT_EQ(flags[6].is_utf8_continuation_start, 0U);
    EXPECT_EQ(flags[6].is_all_utf8_continuation, 0U);
    EXPECT_EQ(flags[7].utf8_incomplete_tail, 0U); // 0x9F (1 continuation byte)
    EXPECT_EQ(flags[7].is_utf8_continuation_start, 1U);
    EXPECT_EQ(flags[7].is_all_utf8_continuation, 1U);
    EXPECT_EQ(flags[21].utf8_incomplete_tail, 0U); // "café" (complete UTF-8)
    EXPECT_EQ(flags[21].is_utf8_continuation_start, 0U);
    EXPECT_EQ(flags[21].is_all_utf8_continuation, 0U);
    EXPECT_EQ(flags[24].utf8_incomplete_tail, 0U); // 0xC0 (illegal RFC 3629 lead)
    EXPECT_EQ(flags[25].utf8_incomplete_tail, 0U); // 0xF5 (illegal RFC 3629 lead)

    // Triple-backtick and split-backtick flags (matching warp::sampling::CodeTracker).
    EXPECT_EQ(flags[10].fence_count, 1U);
    EXPECT_EQ(flags[10].leading_backticks, 3U);
    EXPECT_EQ(flags[10].trailing_backticks, 3U);
    EXPECT_EQ(flags[10].is_all_backticks, 1U);

    EXPECT_EQ(flags[11].fence_count, 0U); // "```python\n": 3 leading backticks, 0 interior
    EXPECT_EQ(flags[11].leading_backticks, 3U);
    EXPECT_EQ(flags[11].trailing_backticks, 0U);
    EXPECT_EQ(flags[11].is_all_backticks, 0U);

    EXPECT_EQ(flags[12].fence_count, 0U);
    EXPECT_EQ(flags[12].leading_backticks, 1U);
    EXPECT_EQ(flags[12].trailing_backticks, 1U);
    EXPECT_EQ(flags[12].is_all_backticks, 1U);

    EXPECT_EQ(flags[13].fence_count, 0U);
    EXPECT_EQ(flags[13].leading_backticks, 2U);
    EXPECT_EQ(flags[13].trailing_backticks, 2U);
    EXPECT_EQ(flags[13].is_all_backticks, 1U);

    EXPECT_EQ(flags[14].fence_count, 0U);
    EXPECT_EQ(flags[14].leading_backticks, 2U);
    EXPECT_EQ(flags[14].trailing_backticks, 0U);
    EXPECT_EQ(flags[14].is_all_backticks, 0U);

    EXPECT_EQ(flags[15].fence_count, 0U);
    EXPECT_EQ(flags[15].leading_backticks, 0U);
    EXPECT_EQ(flags[15].trailing_backticks, 2U);
    EXPECT_EQ(flags[15].is_all_backticks, 0U);

    EXPECT_EQ(flags[16].fence_count, 1U); // "\n```\n": 1 interior fence
    EXPECT_EQ(flags[17].fence_count, 0U); // "```a```": 3 leading + 3 trailing
    EXPECT_EQ(flags[17].leading_backticks, 3U);
    EXPECT_EQ(flags[17].trailing_backticks, 3U);
    EXPECT_EQ(flags[18].fence_count, 1U); // "````": 4 backticks all-backticks -> 1 fence
    EXPECT_EQ(flags[18].leading_backticks, 4U);
    EXPECT_EQ(flags[18].trailing_backticks, 4U);
    EXPECT_EQ(flags[18].is_all_backticks, 1U);
    EXPECT_EQ(flags[23].fence_count, 1U); // "``````": 6 backticks contiguous run -> 1 fence
    EXPECT_EQ(flags[23].leading_backticks, 6U);
    EXPECT_EQ(flags[23].is_all_backticks, 1U);

    // Verify contiguous-run fence tracking matches CodeTracker::observe_token across split tokens.
    auto track_fences = [&](std::span<const int32_t> ids) -> uint32_t {
        uint32_t fences = 0U;
        uint32_t pending = 0U;
        for (const int32_t id : ids) {
            const warp::sampling::VocabTokenFlags f = flags[static_cast<size_t>(id)];
            if (f.is_all_backticks != 0U) {
                const uint32_t prev = pending;
                pending = std::min<uint32_t>(3U, prev + static_cast<uint32_t>(f.leading_backticks));
                if (prev < 3U && pending >= 3U) {
                    ++fences;
                }
            } else {
                const uint32_t prev = pending;
                const uint32_t lead_total =
                    std::min<uint32_t>(3U, prev + static_cast<uint32_t>(f.leading_backticks));
                if (prev < 3U && lead_total >= 3U) {
                    ++fences;
                }
                fences += static_cast<uint32_t>(f.fence_count);
                const uint32_t trail_sat =
                    std::min<uint32_t>(3U, static_cast<uint32_t>(f.trailing_backticks));
                if (trail_sat >= 3U) {
                    ++fences;
                }
                pending = trail_sat;
            }
        }
        return fences;
    };
    EXPECT_EQ(track_fences(std::array<int32_t, 3>{12, 12, 12}), 1U); // "`" + "`" + "`"
    EXPECT_EQ(track_fences(std::array<int32_t, 2>{12, 14}), 1U);     // "`" + "``code"
    EXPECT_EQ(track_fences(std::array<int32_t, 2>{15, 12}), 1U);     // "end``" + "`"
    EXPECT_EQ(track_fences(std::array<int32_t, 2>{13, 18}), 1U);     // "``" + "````" -> 1 fence
    EXPECT_EQ(track_fences(std::array<int32_t, 3>{10, 1, 10}), 2U);  // "```" + " hello" + "```"
    EXPECT_EQ(track_fences(std::array<int32_t, 1>{11}), 1U);         // "```python\n" -> 1 fence
    EXPECT_EQ(track_fences(std::array<int32_t, 1>{17}), 2U);         // "```a```" -> 2 fences
    EXPECT_EQ(track_fences(std::array<int32_t, 1>{23}), 1U);         // "``````" -> 1 fence

    // Array-format Unigram vocab support.
    const auto arr_vocab = WarpVocabTable::parse_tokenizer_json(
        R"({"model":{"type":"Unigram","vocab":[["<unk>",0.0],["\u2581hi", -1.5]]}})");
    ASSERT_TRUE(arr_vocab.ok()) << arr_vocab.error;
    EXPECT_EQ(arr_vocab.value->vocab_size(), 2U);
    EXPECT_EQ(arr_vocab.value->decode_piece(1), " hi");

    // Negative controls (including duplicate/conflicting token IDs).
    EXPECT_FALSE(WarpVocabTable::parse_tokenizer_json("{bad").ok());
    EXPECT_FALSE(WarpVocabTable::parse_tokenizer_json(R"({})").ok());
    EXPECT_FALSE(WarpVocabTable::parse_tokenizer_json(R"({"model":{"vocab":{}}})").ok());
    EXPECT_FALSE(WarpVocabTable::parse_tokenizer_json(R"({"model":{"vocab":{"a":-1}}})").ok());
    EXPECT_FALSE(WarpVocabTable::parse_tokenizer_json(R"({"model":{"vocab":{"a":5000000}}})").ok());
    EXPECT_FALSE(WarpVocabTable::parse_tokenizer_json(R"({"model":{"vocab":{"a":1,"b":1}}})").ok());
    EXPECT_FALSE(
        WarpVocabTable::parse_tokenizer_json(
            R"({"model":{"vocab":{"<pad>":0}},"added_tokens":[{"id":0,"content":"<other>"}]})")
            .ok());
    EXPECT_FALSE(
        WarpVocabTable::parse_tokenizer_json(
            R"({"model":{"vocab":{"a":0}},"added_tokens":[{"id":1,"content":"x"},{"id":1,"content":"y"}]})")
            .ok());
}

TEST(WarpVocabTableTest, ParsesTiktokenWithCrlfNulBackticksAddedTokensAndRejectsMalformed) {
    auto b64_encode = [](std::string_view raw) -> std::string {
        static constexpr char kAlphabet[] =
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string out;
        out.reserve(((raw.size() + 2U) / 3U) * 4U);
        size_t i = 0U;
        while (i + 3U <= raw.size()) {
            const uint32_t v = (static_cast<uint32_t>(static_cast<uint8_t>(raw[i])) << 16U) |
                               (static_cast<uint32_t>(static_cast<uint8_t>(raw[i + 1U])) << 8U) |
                               static_cast<uint32_t>(static_cast<uint8_t>(raw[i + 2U]));
            out.push_back(kAlphabet[(v >> 18U) & 0x3FU]);
            out.push_back(kAlphabet[(v >> 12U) & 0x3FU]);
            out.push_back(kAlphabet[(v >> 6U) & 0x3FU]);
            out.push_back(kAlphabet[v & 0x3FU]);
            i += 3U;
        }
        if (const size_t rem = raw.size() - i; rem == 1U) {
            const uint32_t v = static_cast<uint32_t>(static_cast<uint8_t>(raw[i])) << 16U;
            out.push_back(kAlphabet[(v >> 18U) & 0x3FU]);
            out.push_back(kAlphabet[(v >> 12U) & 0x3FU]);
            out.push_back('=');
            out.push_back('=');
        } else if (rem == 2U) {
            const uint32_t v = (static_cast<uint32_t>(static_cast<uint8_t>(raw[i])) << 16U) |
                               (static_cast<uint32_t>(static_cast<uint8_t>(raw[i + 1U])) << 8U);
            out.push_back(kAlphabet[(v >> 18U) & 0x3FU]);
            out.push_back(kAlphabet[(v >> 12U) & 0x3FU]);
            out.push_back(kAlphabet[(v >> 6U) & 0x3FU]);
            out.push_back('=');
        }
        return out;
    };

    // Build contiguous 0..191 tiktoken payload mixing CRLF and LF lines:
    // - id 0..187: single bytes + key code-fence / metaspace / UTF-8 test pieces
    // - id 188: raw NUL byte 0x00 ("AA== 188") matching upstream tiktoken.model!
    std::string tiktoken;
    for (int id = 0; id < 192; ++id) {
        std::string piece;
        if (id == 0) {
            piece = "!";
        } else if (id == 1) {
            piece = "```";
        } else if (id == 2) {
            piece = "```python\n";
        } else if (id == 3) {
            piece = "`";
        } else if (id == 4) {
            piece = "\xE2\x96\x81literal"; // SentencePiece metaspace must NOT become space!
        } else if (id == 5) {
            piece = "<0x0A>"; // Must NOT be rewritten to '\n'!
        } else if (id == 6) {
            piece = std::string(1U, static_cast<char>(0xC3U)); // 2-byte UTF-8 lead
        } else if (id == 7) {
            piece = std::string(1U, static_cast<char>(0xA9U)); // UTF-8 continuation
        } else if (id == 188) {
            piece = std::string(1U, '\0'); // Raw NUL byte
        } else {
            piece = "tok_" + std::to_string(id);
        }
        tiktoken += b64_encode(piece) + " " + std::to_string(id);
        tiktoken += ((id % 2) == 0) ? "\r\n" : "\n";
    }

    const std::string meta_json = R"({
        "tokenizer_format": "tiktoken",
        "model_dims": {"vocab_size": 200},
        "tokenizer_config": {
            "added_tokens_decoder": {
                "192": {"content": "<|endoftext|>", "special": true},
                "193": {"content": "<|im_start|>", "special": true},
                "194": {"content": "<|im_end|>", "special": true}
            }
        }
    })";

    const auto parsed = WarpVocabTable::parse_tiktoken(tiktoken, meta_json);
    ASSERT_TRUE(parsed.ok()) << parsed.error;
    const WarpVocabTable& vocab = *parsed.value;

    EXPECT_EQ(vocab.vocab_size(), 200U);
    EXPECT_EQ(vocab.raw_piece(0), "!");
    EXPECT_EQ(vocab.decode_piece(0), "!");

    // Raw NUL byte preserved at id = 188.
    const std::string_view nul_sv("\0", 1U);
    EXPECT_EQ(vocab.raw_piece(188).size(), 1U);
    EXPECT_EQ(vocab.raw_piece(188), nul_sv);
    EXPECT_EQ(vocab.decode_piece(188), std::string("\0", 1U));
    EXPECT_EQ(vocab.find_token_id(nul_sv), 188);

    // No SentencePiece metaspace or <0xHH> rewriting on tiktoken raw byte pieces.
    EXPECT_EQ(vocab.decode_piece(4), "\xE2\x96\x81literal");
    EXPECT_EQ(vocab.decode_piece(5), "<0x0A>");
    EXPECT_EQ(vocab.decode_tokens(std::array<int32_t, 2>{6, 7}), "\xC3\xA9");

    // Added tokens merged cleanly.
    EXPECT_EQ(vocab.raw_piece(192), "<|endoftext|>");
    EXPECT_EQ(vocab.find_token_id("<|im_start|>"), 193);
    EXPECT_EQ(vocab.find_token_id("<|im_end|>"), 194);
    EXPECT_TRUE(vocab.raw_piece(199).empty());

    // Precomputed VocabTokenFlags directly on raw decoded bytes.
    const auto flags = vocab.token_flags();
    ASSERT_EQ(flags.size(), 200U);
    EXPECT_EQ(flags[0].ends_sentence_or_newline, 1U);
    EXPECT_EQ(flags[1].fence_count, 1U);
    EXPECT_EQ(flags[1].leading_backticks, 3U);
    EXPECT_EQ(flags[1].is_all_backticks, 1U);
    EXPECT_EQ(flags[2].leading_backticks, 3U);
    EXPECT_EQ(flags[2].ends_sentence_or_newline, 1U);
    EXPECT_EQ(flags[3].leading_backticks, 1U);
    EXPECT_EQ(flags[3].is_all_backticks, 1U);
    EXPECT_EQ(flags[5].ends_sentence_or_newline, 0U);
    EXPECT_EQ(flags[6].utf8_incomplete_tail, 1U);
    EXPECT_EQ(flags[7].is_all_utf8_continuation, 1U);
    EXPECT_EQ(flags[188].utf8_incomplete_tail, 0U);

    // load_from_warp dispatches to parse_tiktoken when meta["tokenizer_format"] == "tiktoken".
    ScopedTempDir tmp(std::filesystem::current_path());
    const auto warp_path = tmp.path / "vocab_tiktoken_test.warp";
    {
        auto w = WarpWriter::create(warp_path, WarpArchId::QWEN4EXP);
        ASSERT_TRUE(w.ok()) << w.error;
        ASSERT_TRUE(w.value
                        ->write_section("meta", kWarpAlign4K,
                                        std::as_bytes(std::span<const char>(meta_json)))
                        .ok());
        ASSERT_TRUE(w.value
                        ->write_section("tokenizer", kWarpAlign4K,
                                        std::as_bytes(std::span<const char>(tiktoken)))
                        .ok());
        ASSERT_TRUE(w.value->finalize().ok());
    }
    auto wf = WarpFile::open(warp_path);
    ASSERT_TRUE(wf.ok()) << wf.error;
    auto loaded = WarpVocabTable::load_from_warp(*wf.value);
    ASSERT_TRUE(loaded.ok()) << loaded.error;
    EXPECT_EQ(loaded.value->vocab_size(), 200U);
    EXPECT_EQ(loaded.value->decode_piece(188), std::string("\0", 1U));
    EXPECT_EQ(loaded.value->find_token_id("<|im_end|>"), 194);

    // Negative controls: malformed base64, non-canonical padding, gaps, duplicates, conflicts.
    EXPECT_FALSE(WarpVocabTable::parse_tiktoken("", "").ok());
    EXPECT_FALSE(WarpVocabTable::parse_tiktoken("IQ= 0\n", "").ok());          // non-multiple of 4
    EXPECT_FALSE(WarpVocabTable::parse_tiktoken("I@== 0\n", "").ok());         // illegal char
    EXPECT_FALSE(WarpVocabTable::parse_tiktoken("IR== 0\n", "").ok());         // non-zero pad bits
    EXPECT_FALSE(WarpVocabTable::parse_tiktoken("==AA 0\n", "").ok());         // pad in pos 0/1
    EXPECT_FALSE(WarpVocabTable::parse_tiktoken("IQ== -1\n", "").ok());        // negative rank
    EXPECT_FALSE(WarpVocabTable::parse_tiktoken("IQ== 1\n", "").ok());         // non-contiguous
    EXPECT_FALSE(WarpVocabTable::parse_tiktoken("IQ== 0\nIg== 0\n", "").ok()); // duplicate
    EXPECT_FALSE(WarpVocabTable::parse_tiktoken("IQ== 0\nIg== 2\n", "").ok()); // gap
    EXPECT_FALSE(WarpVocabTable::parse_tiktoken("IQ== 0 extra\n", "").ok());   // extra col
    EXPECT_FALSE(
        WarpVocabTable::parse_tiktoken(
            "IQ== 0\n", R"({"tokenizer_config":{"added_tokens_decoder":{"0":{"content":"?"}}}})")
            .ok());
}

TEST(WarpFormatCShimTest, OpenHeaderReadSectionAndErrorPaths) {
    const ScopedTempDir tmp(std::filesystem::temp_directory_path());
    const std::filesystem::path warp_path = tmp.path / "shim_test.warp";
    const std::string meta_json = R"({"model_type":"test_arch","vocab_size":1024})";
    const std::string tok_json = R"({"version":"1.0","model":{"vocab":{"a":0,"b":1}}})";

    WarpWriteSummary summary{};
    {
        auto writer = WarpWriter::create(warp_path, WarpArchId::GEMMA4_UNIFIED);
        ASSERT_TRUE(writer.ok()) << writer.error;
        ASSERT_TRUE(writer.value
                        ->write_section("meta", kWarpAlign4K,
                                        std::as_bytes(std::span<const char>(meta_json)))
                        .ok());
        ASSERT_TRUE(writer.value
                        ->write_section("tokenizer", kWarpAlign4K,
                                        std::as_bytes(std::span<const char>(tok_json)))
                        .ok());
        auto fin = writer.value->finalize();
        ASSERT_TRUE(fin.ok()) << fin.error;
        summary = std::move(*fin.value);
    }

    // NULL-safe close and invalid open arguments.
    warp_format_close(nullptr);
    warp_format_file_t* file = nullptr;
    EXPECT_EQ(warp_format_open(nullptr, &file), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(file, nullptr);
    EXPECT_EQ(warp_format_open("", &file), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(warp_format_open(warp_path.c_str(), nullptr), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(warp_format_open((tmp.path / "does_not_exist.warp").c_str(), &file), WARP_ERR_IO);
    EXPECT_EQ(file, nullptr);

    // Corrupt / truncated file returns WARP_ERR_FORMAT.
    const std::filesystem::path bad_path = tmp.path / "corrupt.warp";
    {
        std::ofstream out(bad_path, std::ios::binary | std::ios::trunc);
        out.write("NOTWARP", 7);
    }
    EXPECT_EQ(warp_format_open(bad_path.c_str(), &file), WARP_ERR_FORMAT);
    EXPECT_EQ(file, nullptr);

    // Valid open and header inspection.
    ASSERT_EQ(warp_format_open(warp_path.c_str(), &file), WARP_OK);
    ASSERT_NE(file, nullptr);

    warp_format_header_info_t hdr{};
    EXPECT_EQ(warp_format_header(nullptr, &hdr), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(warp_format_header(file, nullptr), WARP_ERR_INVALID_ARG);
    hdr.struct_size = 0U;
    EXPECT_EQ(warp_format_header(file, &hdr), WARP_ERR_STRUCT_SIZE);
    hdr.struct_size = sizeof(hdr) - 1U;
    EXPECT_EQ(warp_format_header(file, &hdr), WARP_ERR_STRUCT_SIZE);
    hdr.struct_size = sizeof(hdr) + 1U;
    EXPECT_EQ(warp_format_header(file, &hdr), WARP_ERR_STRUCT_SIZE);

    std::memset(&hdr, 0xA5, sizeof(hdr));
    hdr.struct_size = sizeof(hdr);
    ASSERT_EQ(warp_format_header(file, &hdr), WARP_OK);
    EXPECT_EQ(hdr.version, kWarpVersion);
    EXPECT_EQ(hdr.arch_id, static_cast<uint32_t>(WarpArchId::GEMMA4_UNIFIED));
    EXPECT_EQ(hdr.section_count, 2U);
    EXPECT_EQ(hdr.file_size, summary.file_size);
    EXPECT_EQ(hdr.header_crc32c, summary.header_crc32c);
    EXPECT_EQ(hdr.reserved, 0U);
    EXPECT_EQ(std::memcmp(hdr.header_sha256, summary.header_sha256.data(), 32U), 0);

    // Section size queries and error paths.
    uint64_t sec_bytes = 999ULL;
    EXPECT_EQ(warp_format_section_size(nullptr, "meta", &sec_bytes), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(warp_format_section_size(file, nullptr, &sec_bytes), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(warp_format_section_size(file, "", &sec_bytes), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(warp_format_section_size(file, "meta", nullptr), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(warp_format_section_size(file, "missing", &sec_bytes), WARP_ERR_NOT_FOUND);
    EXPECT_EQ(sec_bytes, 0ULL);

    ASSERT_EQ(warp_format_section_size(file, "meta", &sec_bytes), WARP_OK);
    EXPECT_EQ(sec_bytes, meta_json.size());

    // Section read error paths and sentinel-prefilled valid read.
    uint64_t read_bytes = 999ULL;
    std::vector<char> small_buf(meta_json.size() - 1U, static_cast<char>(0xA5));
    EXPECT_EQ(
        warp_format_read_section(nullptr, "meta", small_buf.data(), small_buf.size(), &read_bytes),
        WARP_ERR_INVALID_ARG);
    EXPECT_EQ(
        warp_format_read_section(file, nullptr, small_buf.data(), small_buf.size(), &read_bytes),
        WARP_ERR_INVALID_ARG);
    EXPECT_EQ(warp_format_read_section(file, "", small_buf.data(), small_buf.size(), &read_bytes),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(warp_format_read_section(file, "meta", small_buf.data(), small_buf.size(), nullptr),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(
        warp_format_read_section(file, "missing", small_buf.data(), small_buf.size(), &read_bytes),
        WARP_ERR_NOT_FOUND);
    EXPECT_EQ(warp_format_read_section(file, "meta", nullptr, meta_json.size(), &read_bytes),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(
        warp_format_read_section(file, "meta", small_buf.data(), small_buf.size(), &read_bytes),
        WARP_ERR_INVALID_ARG);
    EXPECT_EQ(read_bytes, 0ULL);

    std::string meta_out(meta_json.size(), static_cast<char>(0xA5));
    ASSERT_EQ(warp_format_read_section(file, "meta", meta_out.data(), meta_out.size(), &read_bytes),
              WARP_OK);
    EXPECT_EQ(read_bytes, meta_json.size());
    EXPECT_EQ(meta_out, meta_json);

    std::string tok_out(tok_json.size(), static_cast<char>(0xA5));
    ASSERT_EQ(
        warp_format_read_section(file, "tokenizer", tok_out.data(), tok_out.size(), &read_bytes),
        WARP_OK);
    EXPECT_EQ(read_bytes, tok_json.size());
    EXPECT_EQ(tok_out, tok_json);

    warp_format_close(file);
}

TEST(WarpFormatCShimTest, ConcurrentMultiThreadedSectionReads) {
    const ScopedTempDir tmp(std::filesystem::temp_directory_path());
    const std::filesystem::path warp_path = tmp.path / "shim_mt.warp";

    std::string meta_json = R"({"model_type":"concurrent_test","payload":")";
    meta_json.append(8192U, 'M');
    meta_json.append("\"}");

    std::string tok_json = R"({"vocab":")";
    tok_json.append(16384U, 'T');
    tok_json.append("\"}");

    {
        auto writer = WarpWriter::create(warp_path, WarpArchId::GEMMA4_UNIFIED);
        ASSERT_TRUE(writer.ok()) << writer.error;
        ASSERT_TRUE(writer.value
                        ->write_section("meta", kWarpAlign4K,
                                        std::as_bytes(std::span<const char>(meta_json)))
                        .ok());
        ASSERT_TRUE(writer.value
                        ->write_section("tokenizer", kWarpAlign4K,
                                        std::as_bytes(std::span<const char>(tok_json)))
                        .ok());
        ASSERT_TRUE(writer.value->finalize().ok());
    }

    warp_format_file_t* file = nullptr;
    ASSERT_EQ(warp_format_open(warp_path.c_str(), &file), WARP_OK);
    ASSERT_NE(file, nullptr);

    constexpr int kNumThreads = 4;
    constexpr int kItersPerThread = 64;
    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    workers.reserve(kNumThreads);

    for (int t = 0; t < kNumThreads; ++t) {
        workers.emplace_back([&, t]() {
            std::string meta_buf(meta_json.size(), '\0');
            std::string tok_buf(tok_json.size(), '\0');
            for (int i = 0; i < kItersPerThread; ++i) {
                warp_format_header_info_t hdr{};
                hdr.struct_size = sizeof(hdr);
                if (warp_format_header(file, &hdr) != WARP_OK || hdr.section_count != 2U) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                    return;
                }

                uint64_t sz = 0ULL;
                if (((t + i) & 1) == 0) {
                    std::memset(meta_buf.data(), 0x5A, meta_buf.size());
                    if (warp_format_section_size(file, "meta", &sz) != WARP_OK ||
                        sz != meta_json.size() ||
                        warp_format_read_section(file, "meta", meta_buf.data(), meta_buf.size(),
                                                 &sz) != WARP_OK ||
                        sz != meta_json.size() || meta_buf != meta_json) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                } else {
                    std::memset(tok_buf.data(), 0x5A, tok_buf.size());
                    if (warp_format_section_size(file, "tokenizer", &sz) != WARP_OK ||
                        sz != tok_json.size() ||
                        warp_format_read_section(file, "tokenizer", tok_buf.data(), tok_buf.size(),
                                                 &sz) != WARP_OK ||
                        sz != tok_json.size() || tok_buf != tok_json) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                }
            }
        });
    }

    for (std::thread& w : workers) {
        w.join();
    }
    warp_format_close(file);
    EXPECT_EQ(failures.load(), 0);
}

TEST(WarpFormatTest, DirectOnlyModeAndMoeSectionPresence) {
    ScopedTempDir tmp(std::filesystem::current_path());
    const auto warp_path = tmp.path / "moe_direct_only.warp";

    const auto layout_res = compute_moe_blob_layout(MoeBlobLayoutSpec{
        .codec = WarpCodec::NVFP4_PLANES,
        .activation = MoeActivation::SwiGlu,
        .router_policy = MoeRouterPolicy::SoftmaxTopK,
        .num_layers = 2U,
        .num_experts = 4U,
        .top_k = 2U,
        .hidden_size = 128U,
        .intermediate_size = 128U,
        .norm_topk_prob = true,
    });
    ASSERT_TRUE(layout_res.ok()) << layout_res.error;
    const MoeExpertBlobLayout& layout = *layout_res.value;
    ASSERT_EQ(layout.blob_stride_bytes % kWarpAlign4K, 0ULL);

    const std::string layout_json = serialize_moe_layout_json(layout);
    const auto prof_res = make_uniform_moe_profile(layout.num_layers, layout.num_experts);
    ASSERT_TRUE(prof_res.ok()) << prof_res.error;
    const auto prof_bytes = serialize_moe_prof(*prof_res.value);
    ASSERT_TRUE(prof_bytes.ok()) << prof_bytes.error;

    std::vector<float> scales_f32(static_cast<size_t>(layout.num_layers * layout.num_experts *
                                                      kWarpMoeNvfp4GlobalScalesPerExpert),
                                  0.125F);
    std::vector<std::byte> experts_payload(static_cast<size_t>(layout.total_experts_bytes));
    for (size_t i = 0; i < experts_payload.size(); ++i) {
        experts_payload[i] = static_cast<std::byte>((i * 73U + 19U) & 0x7EU);
    }

    const std::string meta_json = R"({"schema_version":1,"model_id":"moe-direct-test"})";
    const std::string tok_json = R"({"version":"1.0"})";

    {
        auto writer_res = WarpWriter::create(warp_path, WarpArchId::GEMMA4);
        ASSERT_TRUE(writer_res.ok()) << writer_res.error;
        WarpWriter& writer = *writer_res.value;

        ASSERT_TRUE(writer
                        .write_section("meta", kWarpAlign4K,
                                       std::as_bytes(std::span<const char>(meta_json)))
                        .ok());
        ASSERT_TRUE(writer
                        .write_section("tokenizer", kWarpAlign4K,
                                       std::as_bytes(std::span<const char>(tok_json)))
                        .ok());
        ASSERT_TRUE(writer
                        .write_section(kSectionExpertsLayout, kWarpAlign4K,
                                       std::as_bytes(std::span<const char>(layout_json)))
                        .ok());
        ASSERT_TRUE(writer
                        .write_section(kSectionExpertsScales, kWarpAlign4K,
                                       std::as_bytes(std::span<const float>(scales_f32)))
                        .ok());
        ASSERT_TRUE(
            writer.write_section(kSectionExpertsProf, kWarpAlign4K, *prof_bytes.value).ok());
        ASSERT_TRUE(writer.write_section(kSectionExperts, kWarpAlign2M, experts_payload).ok());
        ASSERT_TRUE(writer.finalize().ok());
    }

    auto wf_res = WarpFile::open(warp_path);
    ASSERT_TRUE(wf_res.ok()) << wf_res.error;
    const WarpFile& wf = *wf_res.value;

    EXPECT_EQ(wf.header().arch_id, static_cast<uint32_t>(WarpArchId::GEMMA4));
    const SectionEntry* layout_sec = wf.find_section(kSectionExpertsLayout);
    const SectionEntry* scales_sec = wf.find_section(kSectionExpertsScales);
    const SectionEntry* prof_sec = wf.find_section(kSectionExpertsProf);
    const SectionEntry* experts_sec = wf.find_section(kSectionExperts);
    ASSERT_NE(layout_sec, nullptr);
    ASSERT_NE(scales_sec, nullptr);
    ASSERT_NE(prof_sec, nullptr);
    ASSERT_NE(experts_sec, nullptr);
    EXPECT_EQ(layout_sec->alignment, kWarpAlign4K);
    EXPECT_EQ(scales_sec->alignment, kWarpAlign4K);
    EXPECT_EQ(prof_sec->alignment, kWarpAlign4K);
    EXPECT_EQ(experts_sec->alignment, kWarpAlign2M);
    EXPECT_EQ(experts_sec->size, layout.total_experts_bytes);
    EXPECT_EQ(scales_sec->size, layout.experts_scales_bytes);

    void* aligned_buf = ::mmap(nullptr, experts_sec->stored_size, PROT_READ | PROT_WRITE,
                               MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ASSERT_NE(aligned_buf, MAP_FAILED);
    auto* aligned_bytes = static_cast<std::byte*>(aligned_buf);

    // Negative controls: DirectOnly MUST reject unaligned pointer, offset, or length without
    // falling back to buffered I/O.
    {
        std::vector<std::byte> unaligned_storage(kWarpAlign4K + 64U, std::byte{0xA5});
        std::byte* unaligned_ptr = unaligned_storage.data();
        if ((std::bit_cast<uintptr_t>(unaligned_ptr) & (kWarpAlign4K - 1ULL)) == 0ULL) {
            unaligned_ptr += 64U;
        }
        EXPECT_FALSE(wf.read_chunk_into(experts_sec->offset, kWarpAlign4K, unaligned_ptr,
                                        WarpReadMode::DirectOnly)
                         .ok());
        EXPECT_FALSE(wf.read_range_into(experts_sec->offset, kWarpAlign4K, unaligned_ptr, 2U,
                                        WarpReadMode::DirectOnly)
                         .ok());
        EXPECT_FALSE(wf.read_chunk_into(experts_sec->offset + 512ULL, kWarpAlign4K, aligned_bytes,
                                        WarpReadMode::DirectOnly)
                         .ok());
        EXPECT_FALSE(wf.read_range_into(experts_sec->offset + 512ULL, kWarpAlign4K, aligned_bytes,
                                        2U, WarpReadMode::DirectOnly)
                         .ok());
        EXPECT_FALSE(wf.read_chunk_into(experts_sec->offset, kWarpAlign4K + 512ULL, aligned_bytes,
                                        WarpReadMode::DirectOnly)
                         .ok());
        EXPECT_FALSE(wf.read_range_into(experts_sec->offset, kWarpAlign4K + 512ULL, aligned_bytes,
                                        2U, WarpReadMode::DirectOnly)
                         .ok());
    }

    // Positive control on O_DIRECT-capable block FS: single-expert and full-range DirectOnly reads
    // succeed with used_direct_io == true and fell_back_to_buffered == false.
    if (probe_direct_io_supported(warp_path)) {
        const uint64_t single_off = experts_sec->offset + layout.expert_blob_offset(1U, 2U);
        std::memset(aligned_bytes, 0xA5, static_cast<size_t>(layout.blob_stride_bytes));
        const auto chunk_res = wf.read_chunk_into(single_off, layout.blob_stride_bytes,
                                                  aligned_bytes, WarpReadMode::DirectOnly);
        ASSERT_TRUE(chunk_res.ok()) << chunk_res.error;
        EXPECT_TRUE(chunk_res.value->used_direct_io);
        EXPECT_FALSE(chunk_res.value->fell_back_to_buffered);
        EXPECT_EQ(chunk_res.value->bytes_read, layout.blob_stride_bytes);
        EXPECT_EQ(std::memcmp(aligned_bytes,
                              experts_payload.data() + layout.expert_blob_offset(1U, 2U),
                              static_cast<size_t>(layout.blob_stride_bytes)),
                  0);

        std::memset(aligned_bytes, 0x5A, static_cast<size_t>(experts_sec->stored_size));
        const auto range_res = wf.read_range_into(experts_sec->offset, experts_sec->stored_size,
                                                  aligned_bytes, 2U, WarpReadMode::DirectOnly);
        ASSERT_TRUE(range_res.ok()) << range_res.error;
        EXPECT_TRUE(range_res.value->used_direct_io);
        EXPECT_FALSE(range_res.value->fell_back_to_buffered);
        EXPECT_EQ(range_res.value->bytes_read, experts_sec->stored_size);
        EXPECT_EQ(std::memcmp(aligned_bytes, experts_payload.data(), experts_payload.size()), 0);
    }

    // Negative control on /dev/shm when tmpfs rejects O_DIRECT: DirectOnly must fail cleanly.
    if (std::filesystem::is_directory("/dev/shm")) {
        ScopedTempDir shm_tmp("/dev/shm");
        const auto shm_path = shm_tmp.path / "tmpfs_direct_only.warp";
        std::filesystem::copy_file(warp_path, shm_path);
        if (!probe_direct_io_supported(shm_path)) {
            auto shm_wf = WarpFile::open(shm_path);
            ASSERT_TRUE(shm_wf.ok()) << shm_wf.error;
            EXPECT_FALSE(shm_wf.value
                             ->read_chunk_into(experts_sec->offset, layout.blob_stride_bytes,
                                               aligned_bytes, WarpReadMode::DirectOnly)
                             .ok());
            EXPECT_FALSE(shm_wf.value
                             ->read_range_into(experts_sec->offset, experts_sec->stored_size,
                                               aligned_bytes, 2U, WarpReadMode::DirectOnly)
                             .ok());
        }
    }

    ::munmap(aligned_buf, experts_sec->stored_size);
}

TEST(WarpFormatTest, Iq4NlRowCodecQuantDequantAndIndexRoundtrip) {
    EXPECT_EQ(kSectionPle, "ple");
    EXPECT_EQ(warp_codec_name(WarpCodec::IQ4_NL_ROW), "IQ4_NL_ROW");
    EXPECT_EQ(parse_warp_codec("IQ4_NL_ROW"), WarpCodec::IQ4_NL_ROW);
    EXPECT_EQ(warp_codec_name(WarpCodec::I64), "I64");
    EXPECT_EQ(parse_warp_codec("I64"), WarpCodec::I64);
    EXPECT_EQ(iq4_nl_row_bytes(ple::kPleRowDim), ple::kPleRowBytes);
    EXPECT_EQ(iq4_nl_row_bytes(0U), 0ULL);
    EXPECT_EQ(iq4_nl_row_bytes(30U), 0ULL);

    EXPECT_EQ(kWarpPleDiskLayout, "page_packed_56_per_4k");
    EXPECT_EQ(kWarpPleScaleMethod, "l2_refined");

    // 1. Exact zero row + exact positive & negative grid rows must round-trip bit-exactly.
    constexpr uint64_t kExactRows = 3ULL;
    constexpr uint64_t kDim = ple::kPleRowDim;
    std::vector<float> exact_src(static_cast<size_t>(kExactRows * kDim), 0.0F);
    for (uint64_t j = 0ULL; j < kDim; ++j) {
        const size_t idx_pos =
            ((j % ple::kPleBlockElems) == 0ULL) ? 0U : static_cast<size_t>((j * 7U) % 16U);
        const size_t idx_neg =
            ((j % ple::kPleBlockElems) == 0ULL) ? 0U : static_cast<size_t>((j * 5U + 3U) % 16U);
        exact_src[static_cast<size_t>(kDim + j)] =
            static_cast<float>(ple::kIq4NlLut[idx_pos]) * 0.03125F;
        exact_src[static_cast<size_t>((2ULL * kDim) + j)] =
            static_cast<float>(ple::kIq4NlLut[idx_neg]) * (-0.0625F);
    }

    // Sentinel pre-fill with 0xA5 before quantization.
    std::vector<uint8_t> packed(static_cast<size_t>(kExactRows * ple::kPleRowBytes), 0xA5U);
    const auto q = quantize_iq4_nl_rows(std::as_bytes(std::span<const float>(exact_src)),
                                        DType::F32, kExactRows, kDim, packed, 2U);
    ASSERT_TRUE(q.ok()) << q.error;
    // Row 0 is all zeros -> all 72 bytes must be zero.
    for (size_t b = 0U; b < ple::kPleRowBytes; ++b) {
        EXPECT_EQ(packed[b], 0U);
    }
    auto deq = dequantize_iq4_nl_rows(packed, kExactRows, kDim);
    ASSERT_TRUE(deq.ok()) << deq.error;
    ASSERT_EQ(deq.value->size(), exact_src.size());
    for (size_t i = 0U; i < exact_src.size(); ++i) {
        EXPECT_NEAR((*deq.value)[i], exact_src[i], 1e-6F) << "idx=" << i;
    }

    // 2. Multi-threaded BF16 continuous distribution: locked L2-refined scale + finite scales +
    //    exact split-16 nibble layout contract.
    constexpr uint64_t kManyRows = 600ULL;
    std::vector<uint16_t> bf16_src(static_cast<size_t>(kManyRows * kDim));
    std::vector<double> f64_ref(static_cast<size_t>(kManyRows * kDim));
    for (size_t i = 0U; i < bf16_src.size(); ++i) {
        const float v = std::sin(static_cast<float>(i) * 0.137F) * 0.75F +
                        std::cos(static_cast<float>(i) * 0.041F) * 0.25F;
        bf16_src[i] = f32_to_bf16(v);
        f64_ref[i] = bf16_to_f64(bf16_src[i]);
    }
    std::vector<uint8_t> packed_l2(static_cast<size_t>(kManyRows * ple::kPleRowBytes), 0xFFU);
    ASSERT_TRUE(quantize_iq4_nl_rows(std::as_bytes(std::span<const uint16_t>(bf16_src)),
                                     DType::BF16, kManyRows, kDim, packed_l2, 4U)
                    .ok());

    auto deq_l2 = dequantize_iq4_nl_rows(packed_l2, kManyRows, kDim);
    ASSERT_TRUE(deq_l2.ok());

    double dot_l2 = 0.0;
    double norm_ref = 0.0;
    double norm_l2 = 0.0;
    for (size_t i = 0U; i < f64_ref.size(); ++i) {
        const double val = static_cast<double>((*deq_l2.value)[i]);
        dot_l2 += val * f64_ref[i];
        norm_ref += f64_ref[i] * f64_ref[i];
        norm_l2 += val * val;
    }
    const double cos_sim = dot_l2 / (std::sqrt(norm_ref) * std::sqrt(norm_l2));
    EXPECT_GT(cos_sim, 0.99);

    // Negative controls: non-finite BF16 input rejected; NaN/Inf FP16 scale rejected on dequant.
    {
        std::vector<uint16_t> bad_bf16 = bf16_src;
        bad_bf16[17] = 0x7FC0U; // NaN
        std::vector<uint8_t> out(packed_l2.size(), 0U);
        EXPECT_FALSE(quantize_iq4_nl_rows(std::as_bytes(std::span<const uint16_t>(bad_bf16)),
                                          DType::BF16, kManyRows, kDim, out)
                         .ok());
    }
    {
        std::vector<uint8_t> bad_packed = packed_l2;
        bad_packed[0] = 0x00U;
        bad_packed[1] = 0x7EU; // FP16 quiet NaN
        EXPECT_FALSE(dequantize_iq4_nl_rows(bad_packed, kManyRows, kDim).ok());
    }

    // 3. WarpTensorIndex serialize/parse/validate round-trip for IQ4_NL_ROW and I64.
    WarpTensorIndex idx;
    idx.schema_version = 1U;
    WarpTensorDesc i64_desc;
    i64_desc.name = "ple.layer_multipliers";
    i64_desc.section = "dense";
    i64_desc.codec = WarpCodec::I64;
    i64_desc.shape = {3ULL};
    i64_desc.data_offset = 0ULL;
    i64_desc.data_size = 24ULL;
    WarpTensorDesc iq4_desc;
    iq4_desc.name = "ple.ngram_embedding";
    iq4_desc.section = std::string(kSectionPle);
    iq4_desc.codec = WarpCodec::IQ4_NL_ROW;
    iq4_desc.shape = {16ULL, ple::kPleRowDim};
    iq4_desc.data_offset = 0ULL;
    iq4_desc.data_size = 16ULL * ple::kPleRowBytes;
    idx.tensors = {i64_desc, iq4_desc};

    const std::string json_text = serialize_tensor_index(idx);
    auto parsed = parse_tensor_index(json_text);
    ASSERT_TRUE(parsed.ok()) << parsed.error;
    ASSERT_EQ(parsed.value->tensors.size(), 2U);
    EXPECT_EQ(parsed.value->tensors[0].codec, WarpCodec::I64);
    EXPECT_EQ(parsed.value->tensors[1].codec, WarpCodec::IQ4_NL_ROW);

    std::array<SectionEntry, 2> secs{};
    std::memcpy(secs[0].name.data(), "dense", 5U);
    secs[0].size = 4096ULL;
    std::memcpy(secs[1].name.data(), kSectionPle.data(), kSectionPle.size());
    secs[1].size = 16ULL * ple::kPleRowBytes;
    EXPECT_TRUE(validate_tensor_index(*parsed.value, secs).ok());

    // Negative control: mismatched data_size on IQ4_NL_ROW fails validate_tensor_index.
    parsed.value->tensors[1].data_size -= 18ULL;
    EXPECT_FALSE(validate_tensor_index(*parsed.value, secs).ok());
}

} // namespace
} // namespace warp
