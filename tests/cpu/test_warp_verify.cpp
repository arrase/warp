#include "warp/hash.hpp"
#include "warp/moe_layout.hpp"
#include "warp/warp_convert.hpp"
#include "warp/warp_format.hpp"
#include "warp/warp_verify.hpp"
#include "warp_convert_test_helpers.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <gtest/gtest.h>
#include <limits>
#include <nlohmann/json.hpp>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace warp {
namespace {

void patch_header_and_resign(const std::filesystem::path& path,
                             const std::function<void(WarpHeaderBlock&)>& mutator) {
    WarpHeaderBlock block{};
    {
        std::ifstream in(path, std::ios::binary);
        ASSERT_TRUE(in.is_open());
        in.read(reinterpret_cast<char*>(&block), sizeof(block));
        ASSERT_EQ(in.gcount(), static_cast<std::streamsize>(sizeof(block)));
    }
    mutator(block);
    const auto sha = compute_header_sha256(block);
    ASSERT_TRUE(sha.ok()) << sha.error;
    block.file_header.header_sha256 = *sha.value;
    block.file_header.header_crc32c = compute_header_crc32c(block);

    std::fstream out(path, std::ios::in | std::ios::out | std::ios::binary);
    ASSERT_TRUE(out.is_open());
    out.seekp(0);
    out.write(reinterpret_cast<const char*>(&block), sizeof(block));
    ASSERT_TRUE(out.good());
}

void patch_header_crc_only(const std::filesystem::path& path,
                           const std::function<void(WarpHeaderBlock&)>& mutator) {
    WarpHeaderBlock block{};
    {
        std::ifstream in(path, std::ios::binary);
        ASSERT_TRUE(in.is_open());
        in.read(reinterpret_cast<char*>(&block), sizeof(block));
        ASSERT_EQ(in.gcount(), static_cast<std::streamsize>(sizeof(block)));
    }
    mutator(block);
    block.file_header.header_crc32c = compute_header_crc32c(block);

    std::fstream out(path, std::ios::in | std::ios::out | std::ios::binary);
    ASSERT_TRUE(out.is_open());
    out.seekp(0);
    out.write(reinterpret_cast<const char*>(&block), sizeof(block));
    ASSERT_TRUE(out.good());
}

void rewrite_warp_replacing_section(const std::filesystem::path& src_path,
                                    const std::filesystem::path& dst_path,
                                    std::string_view target_section,
                                    std::span<const std::byte> replacement) {
    auto wf_res = WarpFile::open(src_path);
    ASSERT_TRUE(wf_res.ok()) << wf_res.error;
    const WarpFile& wf = *wf_res.value;

    std::optional<std::string> synced_meta_text;
    if (target_section != "meta" && wf.find_section("meta") != nullptr) {
        auto meta_text = wf.read_section_text("meta");
        ASSERT_TRUE(meta_text.ok()) << meta_text.error;
        nlohmann::json meta_json = nlohmann::json::parse(*meta_text.value);
        if (meta_json.is_object() && meta_json.contains("footprint") &&
            meta_json["footprint"].is_object()) {
            meta_json["footprint"][std::string(target_section)] =
                static_cast<uint64_t>(replacement.size());
            uint64_t meta_size = 0;
            std::string candidate;
            for (int iter = 0; iter < 8; ++iter) {
                meta_json["footprint"]["meta"] = meta_size;
                candidate = meta_json.dump(2) + "\n";
                if (candidate.size() == meta_size) {
                    break;
                }
                meta_size = candidate.size();
            }
            ASSERT_EQ(candidate.size(), meta_size);
            synced_meta_text = std::move(candidate);
        }
    }

    auto writer_res = WarpWriter::create(dst_path, static_cast<WarpArchId>(wf.header().arch_id));
    ASSERT_TRUE(writer_res.ok()) << writer_res.error;
    WarpWriter& writer = *writer_res.value;

    for (const SectionEntry& sec : wf.sections()) {
        const std::string_view name = section_entry_name(sec);
        if (name == target_section) {
            auto w = writer.write_section(name, sec.alignment, replacement);
            ASSERT_TRUE(w.ok()) << w.error;
        } else if (name == "meta" && synced_meta_text.has_value()) {
            auto w = writer.write_section(name, sec.alignment,
                                          std::as_bytes(std::span<const char>(*synced_meta_text)));
            ASSERT_TRUE(w.ok()) << w.error;
        } else {
            auto bytes = wf.read_section_bytes(name);
            ASSERT_TRUE(bytes.ok()) << bytes.error;
            auto w = writer.write_section(name, sec.alignment, *bytes.value);
            ASSERT_TRUE(w.ok()) << w.error;
        }
    }
    auto fin = writer.finalize();
    ASSERT_TRUE(fin.ok()) << fin.error;
}

TEST(WarpVerifyNegativeTest, RejectsHeaderPayloadPaddingOrderGgufTruncationAndBadIndex) {
    ScopedTempDir tmp(std::filesystem::current_path());
    const std::vector<SyntheticTensor> tensors = build_synthetic_gemma4_tensors();
    const auto ckpt_dir = tmp.path / "ckpt";
    write_synthetic_gemma4_checkpoint(ckpt_dir, tensors, false);

    const auto base_warp = tmp.path / "base.warp";
    ConvertOptions base_opts;
    base_opts.input_dir = ckpt_dir;
    base_opts.output_path = base_warp;
    base_opts.num_threads = 1U;
    const auto conv = convert_hf_to_warp(base_opts);
    ASSERT_TRUE(conv.ok()) << conv.error;
    ASSERT_TRUE(verify_warp_file(base_warp).valid);

    auto wf_base = WarpFile::open(base_warp);
    ASSERT_TRUE(wf_base.ok()) << wf_base.error;
    const SectionEntry* meta_sec = wf_base.value->find_section("meta");
    const SectionEntry* idx_sec = wf_base.value->find_section("tensors.index");
    const SectionEntry* emb_sec = wf_base.value->find_section("embeddings");
    const SectionEntry* dense_sec = wf_base.value->find_section("dense");
    ASSERT_NE(meta_sec, nullptr);
    ASSERT_NE(idx_sec, nullptr);
    ASSERT_NE(emb_sec, nullptr);
    ASSERT_NE(dense_sec, nullptr);

    // 1. 1-bit flip in header -> rejected by both WarpFile::open and verify_warp_file.
    {
        const auto p = tmp.path / "flip_header.warp";
        std::filesystem::copy_file(base_warp, p);
        std::fstream f(p, std::ios::in | std::ios::out | std::ios::binary);
        f.seekg(16);
        char b = 0;
        f.read(&b, 1);
        b ^= 0x01;
        f.seekp(16);
        f.write(&b, 1);
        f.close();
        EXPECT_FALSE(WarpFile::open(p).ok());
        EXPECT_FALSE(verify_warp_file(p, VerifyOptions{.quick = true}).valid);
        EXPECT_FALSE(verify_warp_file(p, VerifyOptions{.quick = false}).valid);
    }

    // 2. 1-bit flip in dense payload -> passes WarpFile::open, rejected by full warp-verify.
    {
        const auto p = tmp.path / "flip_payload.warp";
        std::filesystem::copy_file(base_warp, p);
        std::fstream f(p, std::ios::in | std::ios::out | std::ios::binary);
        f.seekg(static_cast<std::streamoff>(dense_sec->offset));
        char b = 0;
        f.read(&b, 1);
        b ^= 0x01;
        f.seekp(static_cast<std::streamoff>(dense_sec->offset));
        f.write(&b, 1);
        f.close();
        EXPECT_TRUE(WarpFile::open(p).ok());
        const VerifyReport full = verify_warp_file(p, VerifyOptions{.quick = false});
        EXPECT_FALSE(full.valid);
        EXPECT_FALSE(full.errors.empty());
    }

    // 3. Non-zero FileHeader::reserved byte (with recomputed CRC32C/SHA256) -> rejected.
    {
        const auto p = tmp.path / "nonzero_reserved.warp";
        std::filesystem::copy_file(base_warp, p);
        patch_header_and_resign(p, [](WarpHeaderBlock& blk) { blk.file_header.reserved[0] = 1U; });
        EXPECT_FALSE(WarpFile::open(p).ok());
        EXPECT_FALSE(verify_warp_file(p).valid);
    }

    // 4. Non-zero unused SectionEntry slot byte (with recomputed CRC32C/SHA256) -> rejected.
    {
        const auto p = tmp.path / "nonzero_unused_slot.warp";
        std::filesystem::copy_file(base_warp, p);
        patch_header_and_resign(p, [](WarpHeaderBlock& blk) {
            blk.sections[blk.file_header.section_count].reserved[0] = 0xAAU;
        });
        EXPECT_FALSE(WarpFile::open(p).ok());
        EXPECT_FALSE(verify_warp_file(p).valid);
    }

    // 5. Non-zero section tail padding byte -> rejected by full verify_warp_file.
    {
        ASSERT_GT(meta_sec->stored_size, meta_sec->size);
        const auto p = tmp.path / "nonzero_tail_pad.warp";
        std::filesystem::copy_file(base_warp, p);
        std::fstream f(p, std::ios::in | std::ios::out | std::ios::binary);
        f.seekp(static_cast<std::streamoff>(meta_sec->offset + meta_sec->size));
        const char nonzero = 0x5A;
        f.write(&nonzero, 1);
        f.close();
        EXPECT_FALSE(verify_warp_file(p, VerifyOptions{.quick = false}).valid);
    }

    // 6. Non-zero inter-section gap byte (between tensors.index and embeddings) -> rejected.
    {
        const uint64_t gap_start = idx_sec->offset + idx_sec->stored_size;
        ASSERT_GT(emb_sec->offset, gap_start);
        const auto p = tmp.path / "nonzero_gap.warp";
        std::filesystem::copy_file(base_warp, p);
        std::fstream f(p, std::ios::in | std::ios::out | std::ios::binary);
        f.seekp(static_cast<std::streamoff>(gap_start + 16U));
        const char nonzero = 0x01;
        f.write(&nonzero, 1);
        f.close();
        EXPECT_FALSE(verify_warp_file(p, VerifyOptions{.quick = false}).valid);
    }

    // 7. Out-of-order ALIGN_2M before ALIGN_4K -> rejected.
    {
        const auto p = tmp.path / "out_of_order_align.warp";
        std::filesystem::copy_file(base_warp, p);
        patch_header_and_resign(
            p, [](WarpHeaderBlock& blk) { std::swap(blk.sections[2], blk.sections[3]); });
        EXPECT_FALSE(verify_warp_file(p).valid);
    }

    // 8. Forbidden 'gguf' and 'my_GGUF_sec' section names -> rejected.
    for (const std::string_view bad_name : {"gguf", "my_GGUF_sec"}) {
        const auto p = tmp.path / ("forbidden_" + std::string(bad_name) + ".warp");
        std::filesystem::copy_file(base_warp, p);
        patch_header_and_resign(p, [&](WarpHeaderBlock& blk) {
            blk.sections[0].name.fill('\0');
            std::memcpy(blk.sections[0].name.data(), bad_name.data(), bad_name.size());
        });
        EXPECT_FALSE(verify_warp_file(p).valid) << bad_name;
    }

    // 9. Truncated file (file_size mismatch) -> rejected.
    {
        const auto p = tmp.path / "truncated.warp";
        std::filesystem::copy_file(base_warp, p);
        std::filesystem::resize_file(p, wf_base.value->file_size() - kWarpAlign4K);
        EXPECT_FALSE(WarpFile::open(p).ok());
        EXPECT_FALSE(verify_warp_file(p).valid);
    }

    // 10. Corrupted tensors.index cases (with valid header & SHA-256 so index checks are isolated).
    auto base_idx_text = wf_base.value->read_section_text("tensors.index");
    ASSERT_TRUE(base_idx_text.ok()) << base_idx_text.error;
    const nlohmann::json base_idx_json = nlohmann::json::parse(*base_idx_text.value);

    auto run_bad_index_case = [&](std::string_view tag, std::string_view expected_substr,
                                  const std::function<void(nlohmann::json&)>& mutate) {
        nlohmann::json mutated = base_idx_json;
        mutate(mutated);
        const std::string text = mutated.dump(2) + "\n";
        const auto p = tmp.path / ("bad_idx_" + std::string(tag) + ".warp");
        rewrite_warp_replacing_section(base_warp, p, "tensors.index",
                                       std::as_bytes(std::span<const char>(text)));
        const VerifyReport rep = verify_warp_file(p, VerifyOptions{.quick = false});
        EXPECT_FALSE(rep.valid) << "expected failure for bad tensors.index case: " << tag;
        ASSERT_FALSE(rep.errors.empty()) << tag;
        EXPECT_NE(rep.errors[0].find(expected_substr), std::string::npos)
            << "tag=" << tag << " actual=" << rep.errors[0];
    };

    // 10a. Misaligned data_offset (not multiple of 256 B).
    run_bad_index_case("misaligned_offset", "not 256-byte aligned", [](nlohmann::json& doc) {
        doc["tensors"][2]["data_offset"] = doc["tensors"][2]["data_offset"].get<uint64_t>() + 64U;
    });

    // 10b. Overlapping bounds.
    run_bad_index_case("overlap", "overlaps or is out of monotonic order",
                       [](nlohmann::json& doc) { doc["tensors"][2]["data_offset"] = 0U; });

    // 10c. Bad fused_slices row sum.
    run_bad_index_case("bad_fused_sum", "fused_slices row sum",
                       [](nlohmann::json& doc) { doc["tensors"][2]["fused_slices"][0][1] = 64U; });

    // 10d. Bad scale_layout.
    run_bad_index_case(
        "bad_scale_layout", "scale_layout must be 'tile_n64_k32'",
        [](nlohmann::json& doc) { doc["tensors"][2]["scale_layout"] = "row_major"; });

    // 10e. Bad N % 64 != 0.
    run_bad_index_case("bad_n_mod64", "requires N % 64 == 0 and K % 32 == 0",
                       [](nlohmann::json& doc) { doc["tensors"][5]["shape"][0] = 96U; });

    // 10f. Bad K % 32 != 0.
    run_bad_index_case("bad_k_mod32", "requires N % 64 == 0 and K % 32 == 0",
                       [](nlohmann::json& doc) { doc["tensors"][5]["shape"][1] = 48U; });

    // 10g. Misaligned scales_offset (not multiple of 256 B).
    run_bad_index_case("misaligned_scales_offset", "scales offset", [](nlohmann::json& doc) {
        doc["tensors"][2]["scales_offset"] =
            doc["tensors"][2]["scales_offset"].get<uint64_t>() + 64U;
    });

    // 10h. scales_size mismatch.
    run_bad_index_case("scales_size_mismatch", "scales_size mismatch", [](nlohmann::json& doc) {
        doc["tensors"][2]["scales_size"] = doc["tensors"][2]["scales_size"].get<uint64_t>() + 256U;
    });

    // 10i. scales_dtype != "F16" (legacy "BF16" must be rejected).
    run_bad_index_case("bad_scales_dtype", "scales_dtype must be 'F16'",
                       [](nlohmann::json& doc) { doc["tensors"][2]["scales_dtype"] = "BF16"; });

    // 10j. group_size != 32.
    run_bad_index_case("bad_group_size", "group_size must be 32",
                       [](nlohmann::json& doc) { doc["tensors"][2]["group_size"] = 64U; });

    // 10k. schema_version != 1.
    run_bad_index_case("bad_schema_version", "schema_version must be 1",
                       [](nlohmann::json& doc) { doc["schema_version"] = 2U; });

    // 10l. data_offset + data_size > section.size.
    run_bad_index_case("data_exceeds_section", "exceeds section bounds",
                       [](nlohmann::json& doc) { doc["tensors"][0]["data_offset"] = 256U; });

    // 10m. Missing codes_layout on INT4_SYM_G32 tensor -> rejected.
    run_bad_index_case("missing_codes_layout", "codes_layout",
                       [](nlohmann::json& doc) { doc["tensors"][2].erase("codes_layout"); });

    // 10n. Unknown codes_layout on INT4_SYM_G32 tensor -> rejected.
    run_bad_index_case("unknown_codes_layout", "codes_layout must be 'row_k_lo_hi'",
                       [](nlohmann::json& doc) { doc["tensors"][2]["codes_layout"] = "marlin"; });

    // 10o. Unknown arch_id == 6 in header -> rejected by both WarpFile::open and verify_warp_file.
    {
        const auto p = tmp.path / "bad_arch_id_6.warp";
        std::filesystem::copy_file(base_warp, p);
        patch_header_and_resign(p, [](WarpHeaderBlock& blk) { blk.file_header.arch_id = 6U; });
        EXPECT_FALSE(WarpFile::open(p).ok());
        EXPECT_FALSE(verify_warp_file(p, VerifyOptions{.quick = true}).valid);
        EXPECT_FALSE(verify_warp_file(p, VerifyOptions{.quick = false}).valid);
    }

    // 11. Corrupted meta section cases (arch, model_id, footprint consistency).
    auto base_meta_text = wf_base.value->read_section_text("meta");
    ASSERT_TRUE(base_meta_text.ok()) << base_meta_text.error;
    const nlohmann::json base_meta_json = nlohmann::json::parse(*base_meta_text.value);

    auto run_bad_meta_case = [&](std::string_view tag, std::string_view expected_substr,
                                 const std::function<void(nlohmann::json&)>& mutate,
                                 bool converge_meta_footprint) {
        nlohmann::json mutated = base_meta_json;
        mutate(mutated);
        std::string text;
        if (converge_meta_footprint && mutated.contains("footprint") &&
            mutated["footprint"].is_object() && mutated["footprint"].contains("meta")) {
            uint64_t meta_size = 0;
            for (int iter = 0; iter < 8; ++iter) {
                mutated["footprint"]["meta"] = meta_size;
                text = mutated.dump(2) + "\n";
                if (text.size() == meta_size) {
                    break;
                }
                meta_size = text.size();
            }
            ASSERT_EQ(text.size(), meta_size) << tag;
        } else {
            text = mutated.dump(2) + "\n";
        }
        const auto p = tmp.path / ("bad_meta_" + std::string(tag) + ".warp");
        rewrite_warp_replacing_section(base_warp, p, "meta",
                                       std::as_bytes(std::span<const char>(text)));
        const VerifyReport quick_rep = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(quick_rep.valid) << tag;
        ASSERT_FALSE(quick_rep.errors.empty()) << tag;
        EXPECT_NE(quick_rep.errors[0].find(expected_substr), std::string::npos)
            << "tag=" << tag << " actual=" << quick_rep.errors[0];
    };

    run_bad_meta_case(
        "arch_mismatch", "meta section arch does not match",
        [](nlohmann::json& doc) { doc["arch"] = "gemma4"; }, true);
    run_bad_meta_case(
        "empty_model_id", "meta section model_id",
        [](nlohmann::json& doc) { doc["model_id"] = ""; }, true);
    run_bad_meta_case(
        "tampered_footprint", "footprint size mismatch",
        [](nlohmann::json& doc) {
            doc["footprint"]["dense"] = doc["footprint"]["dense"].get<uint64_t>() + 1ULL;
        },
        true);
    run_bad_meta_case(
        "missing_footprint_section", "footprint",
        [](nlohmann::json& doc) { doc["footprint"].erase("dense"); }, false);
    run_bad_meta_case(
        "extra_footprint_section", "footprint entry count",
        [](nlohmann::json& doc) { doc["footprint"]["bogus"] = 123ULL; }, true);
}

TEST(WarpVerifyNegativeTest, RejectsMerkleRootMismatchAndHeaderReservedFlags) {
    ScopedTempDir tmp(std::filesystem::current_path());
    const std::vector<SyntheticTensor> tensors = build_synthetic_gemma4_tensors();
    const auto ckpt_dir = tmp.path / "ckpt";
    write_synthetic_gemma4_checkpoint(ckpt_dir, tensors, false);

    const auto base_warp = tmp.path / "base.warp";
    ConvertOptions opts;
    opts.input_dir = ckpt_dir;
    opts.output_path = base_warp;
    opts.num_threads = 1U;
    ASSERT_TRUE(convert_hf_to_warp(opts).ok());

    // 1. Corrupted header_sha256 Merkle root with valid recomputed header_crc32c:
    //    WarpFile::open() accepts (CRC32C-only fast path), while quick and full verify reject.
    {
        const auto p = tmp.path / "bad_merkle_valid_crc.warp";
        std::filesystem::copy_file(base_warp, p);
        patch_header_crc_only(
            p, [](WarpHeaderBlock& blk) { blk.file_header.header_sha256[0] ^= 0xFFU; });

        EXPECT_TRUE(WarpFile::open(p).ok());

        const VerifyReport quick = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(quick.valid);
        ASSERT_FALSE(quick.errors.empty());
        EXPECT_NE(quick.errors[0].find("Merkle"), std::string::npos) << quick.errors[0];

        const VerifyReport full = verify_warp_file(p, VerifyOptions{.quick = false});
        EXPECT_FALSE(full.valid);
        ASSERT_FALSE(full.errors.empty());
        EXPECT_NE(full.errors[0].find("Merkle"), std::string::npos) << full.errors[0];
    }

    // 2. Non-zero SectionEntry::reserved (with recomputed SHA-256 + CRC32C) -> rejected.
    {
        const auto p = tmp.path / "nonzero_sec_reserved.warp";
        std::filesystem::copy_file(base_warp, p);
        patch_header_and_resign(p, [](WarpHeaderBlock& blk) { blk.sections[0].reserved[0] = 1U; });
        EXPECT_FALSE(WarpFile::open(p).ok());
        EXPECT_FALSE(verify_warp_file(p).valid);
    }

    // 3. Non-zero SectionEntry::flags (with recomputed SHA-256 + CRC32C) -> rejected.
    {
        const auto p = tmp.path / "nonzero_sec_flags.warp";
        std::filesystem::copy_file(base_warp, p);
        patch_header_and_resign(p, [](WarpHeaderBlock& blk) { blk.sections[0].flags = 1U; });
        EXPECT_FALSE(WarpFile::open(p).ok());
        EXPECT_FALSE(verify_warp_file(p).valid);
    }

    // 4. Non-zero FileHeader::format_flags (with recomputed SHA-256 + CRC32C) -> rejected.
    {
        const auto p = tmp.path / "nonzero_format_flags.warp";
        std::filesystem::copy_file(base_warp, p);
        patch_header_and_resign(p,
                                [](WarpHeaderBlock& blk) { blk.file_header.format_flags = 1ULL; });
        EXPECT_FALSE(WarpFile::open(p).ok());
        EXPECT_FALSE(verify_warp_file(p).valid);
    }

    // 5. Non-zero byte after NUL in SectionEntry::name (with recomputed SHA-256 + CRC32C).
    {
        const auto p = tmp.path / "nonzero_name_after_nul.warp";
        std::filesystem::copy_file(base_warp, p);
        patch_header_and_resign(p, [](WarpHeaderBlock& blk) { blk.sections[0].name[47] = 'X'; });
        EXPECT_FALSE(WarpFile::open(p).ok());
        EXPECT_FALSE(verify_warp_file(p).valid);
    }
}

TEST(WarpVerifyNegativeTest, RejectsNonZeroTrailingPaddingAndAlign2MGap) {
    ScopedTempDir tmp(std::filesystem::current_path());
    const std::vector<SyntheticTensor> tensors = build_synthetic_gemma4_tensors();
    const auto ckpt_dir = tmp.path / "ckpt";
    write_synthetic_gemma4_checkpoint(ckpt_dir, tensors, false);

    const auto base_warp = tmp.path / "base.warp";
    ConvertOptions opts;
    opts.input_dir = ckpt_dir;
    opts.output_path = base_warp;
    opts.num_threads = 1U;
    ASSERT_TRUE(convert_hf_to_warp(opts).ok());

    auto wf_base = WarpFile::open(base_warp);
    ASSERT_TRUE(wf_base.ok()) << wf_base.error;

    // 1. Non-zero trailing file padding after the last section -> rejected by full verify.
    {
        const auto p = tmp.path / "nonzero_trailing_pad.warp";
        std::filesystem::copy_file(base_warp, p);
        {
            std::ofstream app(p, std::ios::binary | std::ios::app);
            ASSERT_TRUE(app.is_open());
            std::vector<char> trail(kWarpAlign4K, '\0');
            trail[128] = 0x42;
            app.write(trail.data(), static_cast<std::streamsize>(trail.size()));
            ASSERT_TRUE(app.good());
        }
        const uint64_t new_size = wf_base.value->file_size() + kWarpAlign4K;
        patch_header_and_resign(
            p, [&](WarpHeaderBlock& blk) { blk.file_header.file_size = new_size; });

        EXPECT_TRUE(WarpFile::open(p).ok());
        const VerifyReport full = verify_warp_file(p, VerifyOptions{.quick = false});
        EXPECT_FALSE(full.valid);
        ASSERT_FALSE(full.errors.empty());
        EXPECT_NE(full.errors[0].find("trailing file padding"), std::string::npos)
            << full.errors[0];
    }

    // 2. Non-zero header-to-first-section gap when first section is ALIGN_2M -> rejected.
    {
        const auto p = tmp.path / "nonzero_align2m_gap.warp";
        {
            auto writer_res = WarpWriter::create(p, WarpArchId::GEMMA4_UNIFIED);
            ASSERT_TRUE(writer_res.ok()) << writer_res.error;
            std::vector<std::byte> payload(kWarpAlign4K, std::byte{0x3C});
            auto sec_res = writer_res.value->write_section("dense", kWarpAlign2M, payload);
            ASSERT_TRUE(sec_res.ok()) << sec_res.error;
            ASSERT_EQ(sec_res.value->offset, kWarpAlign2M);
            ASSERT_TRUE(writer_res.value->finalize().ok());
        }
        ASSERT_TRUE(verify_warp_file(p, VerifyOptions{.quick = false}).valid);

        {
            std::fstream f(p, std::ios::in | std::ios::out | std::ios::binary);
            ASSERT_TRUE(f.is_open());
            f.seekp(static_cast<std::streamoff>(kWarpHeaderSize + 32U));
            const char nonzero = 0x7F;
            f.write(&nonzero, 1);
            ASSERT_TRUE(f.good());
        }

        EXPECT_TRUE(WarpFile::open(p).ok());
        const VerifyReport full = verify_warp_file(p, VerifyOptions{.quick = false});
        EXPECT_FALSE(full.valid);
        ASSERT_FALSE(full.errors.empty());
        EXPECT_NE(full.errors[0].find("header-to-first-section gap"), std::string::npos)
            << full.errors[0];
    }
}

TEST(WarpVerifyOverlappedTest, Verifies64MiBSparseSectionAndDetectsBitFlip) {
    ScopedTempDir tmp(std::filesystem::current_path());
    const auto p = tmp.path / "overlapped_64m.warp";

    constexpr uint64_t kSectionSize = 64ULL * 1024ULL * 1024ULL;
    constexpr uint64_t kSectionOffset = kWarpAlign2M;
    constexpr uint64_t kTotalSize = kSectionOffset + kSectionSize;

    // Compute SHA-256 of 64 MiB of zeros in 1 MiB chunks without allocating 64 MiB.
    auto hasher_res = Sha256Hasher::create();
    ASSERT_TRUE(hasher_res.ok()) << hasher_res.error;
    const std::vector<std::byte> zero_1m(1ULL * 1024ULL * 1024ULL, std::byte{0});
    for (size_t i = 0; i < 64U; ++i) {
        ASSERT_TRUE(hasher_res.value->update(zero_1m).ok());
    }
    const auto zero_digest = hasher_res.value->finalize();
    ASSERT_TRUE(zero_digest.ok()) << zero_digest.error;

    WarpHeaderBlock blk{};
    blk.file_header.magic = kWarpMagic;
    blk.file_header.version = kWarpVersion;
    blk.file_header.arch_id = static_cast<uint32_t>(WarpArchId::GEMMA4_UNIFIED);
    blk.file_header.section_count = 1U;
    blk.file_header.file_size = kTotalSize;
    std::memcpy(blk.sections[0].name.data(), "dense", 5U);
    blk.sections[0].offset = kSectionOffset;
    blk.sections[0].size = kSectionSize;
    blk.sections[0].stored_size = kSectionSize;
    blk.sections[0].alignment = kWarpAlign2M;
    blk.sections[0].sha256 = *zero_digest.value;

    const auto hdr_sha = compute_header_sha256(blk);
    ASSERT_TRUE(hdr_sha.ok()) << hdr_sha.error;
    blk.file_header.header_sha256 = *hdr_sha.value;
    blk.file_header.header_crc32c = compute_header_crc32c(blk);

    {
        std::ofstream out(p, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(out.is_open());
        out.write(reinterpret_cast<const char*>(&blk), sizeof(blk));
        ASSERT_TRUE(out.good());
    }
    std::filesystem::resize_file(p, kTotalSize);

    const VerifyReport ok_rep =
        verify_warp_file(p, VerifyOptions{.quick = false, .num_threads = 2U});
    EXPECT_TRUE(ok_rep.valid) << (ok_rep.errors.empty() ? "" : ok_rep.errors[0]);
    ASSERT_EQ(ok_rep.sections.size(), 1U);
    EXPECT_TRUE(ok_rep.sections[0].sha256_verified);

    // Flip 1 bit in the middle of the 64 MiB section -> overlapped verifier catches SHA-256 mismatch.
    {
        std::fstream f(p, std::ios::binary | std::ios::in | std::ios::out);
        ASSERT_TRUE(f.is_open());
        f.seekp(static_cast<std::streamoff>(kSectionOffset + (32ULL * 1024ULL * 1024ULL)));
        const char flipped = 0x01;
        f.write(&flipped, 1);
        ASSERT_TRUE(f.good());
    }
    const VerifyReport bad_rep =
        verify_warp_file(p, VerifyOptions{.quick = false, .num_threads = 2U});
    EXPECT_FALSE(bad_rep.valid);
    ASSERT_FALSE(bad_rep.errors.empty());
    EXPECT_NE(bad_rep.errors[0].find("SHA-256 mismatch"), std::string::npos) << bad_rep.errors[0];
    ASSERT_EQ(bad_rep.sections.size(), 1U);
    EXPECT_FALSE(bad_rep.sections[0].sha256_verified);
}

TEST(WarpVerifyNegativeTest, MetaNonObjectFootprintAndSingleThreadVerifyPaths) {
    ScopedTempDir tmp(std::filesystem::current_path());
    const auto ckpt_dir = tmp.path / "ckpt_verify_paths";
    write_synthetic_gemma4_checkpoint(ckpt_dir, build_synthetic_gemma4_tensors(), false);

    const auto ok_warp = tmp.path / "ok.warp";
    ConvertOptions opts;
    opts.input_dir = ckpt_dir;
    opts.output_path = ok_warp;
    opts.num_threads = 2U;
    ASSERT_TRUE(convert_hf_to_warp(opts).ok());

    // Single-threaded full verify on valid .warp file.
    const VerifyReport single_ok =
        verify_warp_file(ok_warp, VerifyOptions{.quick = false, .num_threads = 1U});
    ASSERT_TRUE(single_ok.valid) << verify_report_to_text(single_ok);
    for (const auto& sec : single_ok.sections) {
        EXPECT_TRUE(sec.sha256_verified);
    }

    // Corrupt a byte inside the dense payload -> single-thread verify catches SHA-256 mismatch.
    const auto bad_payload_warp = tmp.path / "bad_payload.warp";
    std::filesystem::copy_file(ok_warp, bad_payload_warp);
    {
        auto wf = WarpFile::open(bad_payload_warp);
        ASSERT_TRUE(wf.ok());
        const SectionEntry* dense = wf.value->find_section("dense");
        ASSERT_NE(dense, nullptr);
        std::fstream f(bad_payload_warp, std::ios::in | std::ios::out | std::ios::binary);
        ASSERT_TRUE(f.is_open());
        f.seekg(static_cast<std::streamoff>(dense->offset));
        char b = 0;
        f.read(&b, 1);
        b ^= 0x55;
        f.seekp(static_cast<std::streamoff>(dense->offset));
        f.write(&b, 1);
    }
    const VerifyReport single_bad =
        verify_warp_file(bad_payload_warp, VerifyOptions{.quick = false, .num_threads = 1U});
    EXPECT_FALSE(single_bad.valid);

    // Meta section with non-object footprint JSON.
    const auto bad_fp_warp = tmp.path / "bad_footprint.warp";
    {
        auto w = WarpWriter::create(bad_fp_warp, WarpArchId::GEMMA4_UNIFIED);
        ASSERT_TRUE(w.ok()) << w.error;
        const std::string bad_meta =
            R"({"schema_version":1,"model_id":"test","arch":"gemma4_unified","footprint":42})";
        ASSERT_TRUE(w.value
                        ->write_section("meta", kWarpAlign4K,
                                        std::as_bytes(std::span<const char>(bad_meta)))
                        .ok());
        ASSERT_TRUE(w.value->finalize().ok());
    }
    const VerifyReport bad_fp_rep = verify_warp_file(bad_fp_warp, VerifyOptions{.quick = true});
    EXPECT_FALSE(bad_fp_rep.valid);
    bool saw_fp_err = false;
    for (const std::string& e : bad_fp_rep.errors) {
        if (e.find("footprint must be a JSON object") != std::string::npos) {
            saw_fp_err = true;
        }
    }
    EXPECT_TRUE(saw_fp_err) << verify_report_to_text(bad_fp_rep);
}

TEST(WarpVerifyNegativeTest, RejectsMxfp8ScaleNaN0xFFAndAllows0x7F) {
    ScopedTempDir tmp(std::filesystem::current_path());
    const auto ckpt_dir = tmp.path / "ckpt_mxfp8_verify";
    write_synthetic_gemma4_checkpoint(ckpt_dir, build_synthetic_gemma4_tensors(), false);

    const auto base_warp = tmp.path / "mxfp8_base.warp";
    ConvertOptions opts;
    opts.input_dir = ckpt_dir;
    opts.output_path = base_warp;
    opts.num_threads = 2U;
    opts.mxfp8_lm_head = true;
    const auto conv = convert_hf_to_warp(opts);
    ASSERT_TRUE(conv.ok()) << conv.error;

    const VerifyReport base_full =
        verify_warp_file(base_warp, VerifyOptions{.quick = false, .num_threads = 2U});
    ASSERT_TRUE(base_full.valid) << verify_report_to_text(base_full);

    auto wf_res = WarpFile::open(base_warp);
    ASSERT_TRUE(wf_res.ok()) << wf_res.error;
    const WarpFile& wf = *wf_res.value;
    auto idx_res = wf.load_tensor_index();
    ASSERT_TRUE(idx_res.ok()) << idx_res.error;
    const WarpTensorDesc* lm_head = idx_res.value->find("model.language_model.lm_head.weight");
    ASSERT_NE(lm_head, nullptr);
    ASSERT_EQ(lm_head->codec, WarpCodec::MXFP8);
    ASSERT_GT(lm_head->scales_size, 0ULL);

    auto dense_bytes_res = wf.read_section_bytes("dense");
    ASSERT_TRUE(dense_bytes_res.ok()) << dense_bytes_res.error;
    const std::vector<std::byte>& orig_dense = *dense_bytes_res.value;

    // Confirm padded scale cells already contain 0x7F and pass verification.
    const size_t pad_scale_idx =
        static_cast<size_t>(lm_head->scales_offset + lm_head->scales_size - 1ULL);
    EXPECT_EQ(orig_dense[pad_scale_idx], static_cast<std::byte>(kWarpMxfp8ScaleUnit));

    // Explicitly patching an active scale byte to 0x7F (1.0) with recomputed SHA-256 must PASS.
    {
        std::vector<std::byte> unit_dense = orig_dense;
        unit_dense[static_cast<size_t>(lm_head->scales_offset)] =
            static_cast<std::byte>(kWarpMxfp8ScaleUnit);
        const auto unit_warp = tmp.path / "mxfp8_scale_0x7f.warp";
        rewrite_warp_replacing_section(base_warp, unit_warp, "dense", unit_dense);
        const VerifyReport rep = verify_warp_file(unit_warp, VerifyOptions{.quick = false});
        EXPECT_TRUE(rep.valid) << verify_report_to_text(rep);
    }

    // Red control: injecting 0xFF into either an active scale byte or a padded tail scale byte
    // (with valid recomputed section SHA-256 & header Merkle root) MUST fail full verification.
    const std::array<std::pair<std::string_view, uint64_t>, 2> nan_offsets{{
        {"active_byte", 0ULL},
        {"padded_tail_byte", lm_head->scales_size - 1ULL},
    }};
    for (const auto& [tag, rel_off] : nan_offsets) {
        std::vector<std::byte> bad_dense = orig_dense;
        bad_dense[static_cast<size_t>(lm_head->scales_offset + rel_off)] =
            static_cast<std::byte>(kWarpMxfp8ScaleNaN);
        const auto bad_warp = tmp.path / ("mxfp8_scale_0xff_" + std::string(tag) + ".warp");
        rewrite_warp_replacing_section(base_warp, bad_warp, "dense", bad_dense);

        const VerifyReport quick_rep = verify_warp_file(bad_warp, VerifyOptions{.quick = true});
        EXPECT_TRUE(quick_rep.valid) << tag << ": " << verify_report_to_text(quick_rep);

        const VerifyReport full_rep = verify_warp_file(bad_warp, VerifyOptions{.quick = false});
        EXPECT_FALSE(full_rep.valid) << tag;
        ASSERT_FALSE(full_rep.errors.empty()) << tag;
        EXPECT_NE(full_rep.errors[0].find("0xFF"), std::string::npos)
            << tag << ": " << full_rep.errors[0];
        EXPECT_NE(full_rep.errors[0].find("lm_head.weight"), std::string::npos)
            << tag << ": " << full_rep.errors[0];
    }

    // Corrupted MXFP8 tensors.index metadata must fail validation.
    auto idx_text = wf.read_section_text("tensors.index");
    ASSERT_TRUE(idx_text.ok()) << idx_text.error;
    const nlohmann::json base_idx_json = nlohmann::json::parse(*idx_text.value);
    const size_t lm_idx = base_idx_json.at("tensors").size() - 1U;
    ASSERT_EQ(base_idx_json.at("tensors").at(lm_idx).at("codec").get<std::string>(), "MXFP8");

    auto run_bad_mxfp8_idx = [&](std::string_view tag, std::string_view expected_substr,
                                 const std::function<void(nlohmann::json&)>& mutate) {
        nlohmann::json mutated = base_idx_json;
        mutate(mutated["tensors"][lm_idx]);
        const std::string text = mutated.dump(2) + "\n";
        const auto p = tmp.path / ("bad_mxfp8_idx_" + std::string(tag) + ".warp");
        rewrite_warp_replacing_section(base_warp, p, "tensors.index",
                                       std::as_bytes(std::span<const char>(text)));
        const VerifyReport rep = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(rep.valid) << tag;
        ASSERT_FALSE(rep.errors.empty()) << tag;
        EXPECT_NE(rep.errors[0].find(expected_substr), std::string::npos)
            << tag << ": " << rep.errors[0];
    };

    run_bad_mxfp8_idx("bad_scales_dtype", "scales_dtype must be 'UE8M0'",
                      [](nlohmann::json& t) { t["scales_dtype"] = "F16"; });
    run_bad_mxfp8_idx("bad_scale_layout", "scale_layout must be 'tiled_128x4'",
                      [](nlohmann::json& t) { t["scale_layout"] = "row_major"; });
    run_bad_mxfp8_idx("unexpected_codes_layout", "must not specify codes_layout",
                      [](nlohmann::json& t) { t["codes_layout"] = "row_k_lo_hi"; });
    run_bad_mxfp8_idx("bad_group_size", "group_size must be 32",
                      [](nlohmann::json& t) { t["group_size"] = 64U; });
    run_bad_mxfp8_idx("bad_scales_size", "scales_size mismatch", [](nlohmann::json& t) {
        t["scales_size"] = t["scales_size"].get<uint64_t>() + 256U;
    });
}

TEST(WarpVerifyNegativeTest, Qwen35Nvfp4ScaleAuditGlobalScaleReadoutAndEmbedPlacement) {
    ScopedTempDir tmp(std::filesystem::current_path());
    const auto ckpt_dir = tmp.path / "ckpt_qwen35_verify";
    write_synthetic_qwen3_5_checkpoint(ckpt_dir, build_synthetic_qwen3_5_tensors(), true, false);

    const auto base_warp = tmp.path / "qwen35_base.warp";
    ConvertOptions opts;
    opts.input_dir = ckpt_dir;
    opts.output_path = base_warp;
    opts.num_threads = 2U;
    MockCpuQuantBackend mock;
    const ConvertQuantBackend backend = mock.make_ops();
    const auto conv = convert_hf_to_warp(opts, &backend);
    ASSERT_TRUE(conv.ok()) << conv.error;

    ASSERT_TRUE(verify_warp_file(base_warp, VerifyOptions{.quick = true}).valid);
    const VerifyReport base_full =
        verify_warp_file(base_warp, VerifyOptions{.quick = false, .num_threads = 2U});
    ASSERT_TRUE(base_full.valid) << verify_report_to_text(base_full);

    auto wf_res = WarpFile::open(base_warp);
    ASSERT_TRUE(wf_res.ok()) << wf_res.error;
    const WarpFile& wf = *wf_res.value;
    auto idx_res = wf.load_tensor_index();
    ASSERT_TRUE(idx_res.ok()) << idx_res.error;
    const WarpTensorDesc* nvfp4_t =
        idx_res.value->find("model.language_model.layers.0.mlp.gate_up_proj.weight");
    ASSERT_NE(nvfp4_t, nullptr);
    ASSERT_EQ(nvfp4_t->codec, WarpCodec::NVFP4_PLANES);
    ASSERT_GT(nvfp4_t->scales_size, 0ULL);

    auto dense_res = wf.read_section_bytes("dense");
    ASSERT_TRUE(dense_res.ok()) << dense_res.error;
    const std::vector<std::byte>& orig_dense = *dense_res.value;

    // Boundary valid UE4M3 scale bytes (0x00 and 0x7E) must PASS full verification.
    {
        std::vector<std::byte> edge_dense = orig_dense;
        edge_dense[static_cast<size_t>(nvfp4_t->scales_offset)] =
            static_cast<std::byte>(kWarpNvfp4ScaleZero);
        edge_dense[static_cast<size_t>(nvfp4_t->scales_offset + nvfp4_t->scales_size - 1ULL)] =
            static_cast<std::byte>(kWarpNvfp4ScaleMax);
        const auto edge_warp = tmp.path / "nvfp4_valid_edges.warp";
        rewrite_warp_replacing_section(base_warp, edge_warp, "dense", edge_dense);
        const VerifyReport rep = verify_warp_file(edge_warp, VerifyOptions{.quick = false});
        EXPECT_TRUE(rep.valid) << verify_report_to_text(rep);
    }

    // Red controls: injecting 0x7F (active & tail), 0x80, or 0xFF into NVFP4_PLANES UE4M3 scales
    // (with valid recomputed SHA-256 & Merkle root) MUST fail full verification.
    struct BadScaleCase {
        std::string_view tag;
        uint64_t rel_off;
        uint8_t byte_val;
        std::string_view hex_str;
    };
    const std::array<BadScaleCase, 4> bad_scales{{
        {"0x7f_active", 0ULL, 0x7FU, "0x7F"},
        {"0x7f_tail", nvfp4_t->scales_size - 1ULL, 0x7FU, "0x7F"},
        {"0x80_active", 16ULL, 0x80U, "0x80"},
        {"0xff_tail", nvfp4_t->scales_size - 1ULL, 0xFFU, "0xFF"},
    }};
    for (const auto& c : bad_scales) {
        std::vector<std::byte> bad_dense = orig_dense;
        bad_dense[static_cast<size_t>(nvfp4_t->scales_offset + c.rel_off)] =
            static_cast<std::byte>(c.byte_val);
        const auto p = tmp.path / ("nvfp4_bad_scale_" + std::string(c.tag) + ".warp");
        rewrite_warp_replacing_section(base_warp, p, "dense", bad_dense);

        const VerifyReport quick_rep = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_TRUE(quick_rep.valid) << c.tag << ": " << verify_report_to_text(quick_rep);

        const VerifyReport full_rep = verify_warp_file(p, VerifyOptions{.quick = false});
        EXPECT_FALSE(full_rep.valid) << c.tag;
        ASSERT_FALSE(full_rep.errors.empty()) << c.tag;
        EXPECT_NE(full_rep.errors[0].find(c.hex_str), std::string::npos)
            << c.tag << ": " << full_rep.errors[0];
        EXPECT_NE(full_rep.errors[0].find("gate_up_proj.weight"), std::string::npos)
            << c.tag << ": " << full_rep.errors[0];
    }

    // Red controls on tensors.index: invalid global_scale on FP8/NVFP4_PLANES and non-zero
    // global_scale on BF16, plus invalid readout tensor metadata.
    auto idx_text = wf.read_section_text("tensors.index");
    ASSERT_TRUE(idx_text.ok()) << idx_text.error;
    const nlohmann::json base_idx_json = nlohmann::json::parse(*idx_text.value);
    size_t readout_idx = 0U;
    size_t fp8_idx = 0U;
    size_t nvfp4_idx = 0U;
    size_t bf16_idx = 0U;
    for (size_t i = 0; i < base_idx_json.at("tensors").size(); ++i) {
        const auto& t = base_idx_json.at("tensors").at(i);
        const std::string codec = t.at("codec").get<std::string>();
        const std::string sec = t.at("section").get<std::string>();
        if (sec == "readout") {
            readout_idx = i;
        } else if (codec == "FP8" && fp8_idx == 0U) {
            fp8_idx = i;
        } else if (codec == "NVFP4_PLANES" && nvfp4_idx == 0U) {
            nvfp4_idx = i;
        } else if (codec == "BF16" && sec == "dense" && bf16_idx == 0U) {
            bf16_idx = i;
        }
    }
    ASSERT_GT(fp8_idx, 0U);
    ASSERT_GT(nvfp4_idx, 0U);
    ASSERT_GT(bf16_idx, 0U);

    auto run_bad_idx = [&](std::string_view tag, std::string_view expected_substr,
                           const std::function<void(nlohmann::json&)>& mutate) {
        nlohmann::json mutated = base_idx_json;
        mutate(mutated);
        const std::string text = mutated.dump(2) + "\n";
        const auto p = tmp.path / ("qwen35_bad_idx_" + std::string(tag) + ".warp");
        rewrite_warp_replacing_section(base_warp, p, "tensors.index",
                                       std::as_bytes(std::span<const char>(text)));
        const VerifyReport rep = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(rep.valid) << tag;
        ASSERT_FALSE(rep.errors.empty()) << tag;
        EXPECT_NE(rep.errors[0].find(expected_substr), std::string::npos)
            << tag << ": " << rep.errors[0];
    };

    run_bad_idx("fp8_zero_gscale", "global_scale",
                [&](nlohmann::json& doc) { doc["tensors"][fp8_idx]["global_scale"] = 0.0; });
    run_bad_idx("fp8_neg_gscale", "global_scale",
                [&](nlohmann::json& doc) { doc["tensors"][fp8_idx]["global_scale"] = -0.5; });
    run_bad_idx("nvfp4_zero_gscale", "global_scale",
                [&](nlohmann::json& doc) { doc["tensors"][nvfp4_idx]["global_scale"] = 0.0; });
    run_bad_idx("bf16_nonzero_gscale", "global_scale",
                [&](nlohmann::json& doc) { doc["tensors"][bf16_idx]["global_scale"] = 1.0; });
    run_bad_idx("readout_1d", "must be 2D", [&](nlohmann::json& doc) {
        doc["tensors"][readout_idx]["shape"] = nlohmann::json::array({2048U});
    });
    run_bad_idx("readout_wrong_codec", "must have codec BF16", [&](nlohmann::json& doc) {
        doc["tensors"][readout_idx]["codec"] = "F32";
        doc["tensors"][readout_idx]["shape"] = nlohmann::json::array({8U, 128U});
    });

    // Red control: readout section with ALIGN_2M alignment must fail verification.
    {
        const auto p = tmp.path / "qwen35_readout_align2m.warp";
        auto w = WarpWriter::create(p, WarpArchId::QWEN3_5);
        ASSERT_TRUE(w.ok()) << w.error;
        const std::vector<std::byte> ro_bytes(16U * 128U * 2U, std::byte{0});
        ASSERT_TRUE(w.value->write_section("readout", kWarpAlign2M, ro_bytes).ok());
        ASSERT_TRUE(w.value->finalize().ok());
        const VerifyReport rep = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(rep.valid);
        ASSERT_FALSE(rep.errors.empty());
        EXPECT_NE(rep.errors[0].find("ALIGN_4K"), std::string::npos) << rep.errors[0];
    }

    // Red controls on readout payload: non-finite BF16 (NaN and +Inf) caught in full mode.
    auto orig_readout_res = wf.read_section_bytes("readout");
    ASSERT_TRUE(orig_readout_res.ok()) << orig_readout_res.error;
    for (const uint16_t bad_bf16 : {uint16_t{0x7FC0U}, uint16_t{0x7F80U}}) {
        std::vector<std::byte> bad_readout = *orig_readout_res.value;
        std::memcpy(bad_readout.data() + 4U, &bad_bf16, sizeof(bad_bf16));
        const auto p = tmp.path / ("qwen35_bad_readout_" + std::to_string(bad_bf16) + ".warp");
        rewrite_warp_replacing_section(base_warp, p, "readout", bad_readout);

        EXPECT_TRUE(verify_warp_file(p, VerifyOptions{.quick = true}).valid);
        const VerifyReport full_rep = verify_warp_file(p, VerifyOptions{.quick = false});
        EXPECT_FALSE(full_rep.valid);
        ASSERT_FALSE(full_rep.errors.empty());
        EXPECT_NE(full_rep.errors[0].find("non-finite BF16"), std::string::npos)
            << full_rep.errors[0];
    }

    // Red controls on meta: bad/missing embed_placement and bad/missing readout_temperature.
    auto meta_text = wf.read_section_text("meta");
    ASSERT_TRUE(meta_text.ok()) << meta_text.error;
    const nlohmann::json base_meta = nlohmann::json::parse(*meta_text.value);

    auto run_bad_meta = [&](std::string_view tag, std::string_view expected_substr,
                            const std::function<void(nlohmann::json&)>& mutate) {
        nlohmann::json mutated = base_meta;
        mutate(mutated);
        uint64_t meta_size = 0;
        std::string text;
        for (int iter = 0; iter < 8; ++iter) {
            mutated["footprint"]["meta"] = meta_size;
            text = mutated.dump(2) + "\n";
            if (text.size() == meta_size) {
                break;
            }
            meta_size = text.size();
        }
        ASSERT_EQ(text.size(), meta_size) << tag;
        const auto p = tmp.path / ("qwen35_bad_meta_" + std::string(tag) + ".warp");
        rewrite_warp_replacing_section(base_warp, p, "meta",
                                       std::as_bytes(std::span<const char>(text)));
        const VerifyReport rep = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(rep.valid) << tag;
        ASSERT_FALSE(rep.errors.empty()) << tag;
        EXPECT_NE(rep.errors[0].find(expected_substr), std::string::npos)
            << tag << ": " << rep.errors[0];
    };

    run_bad_meta("missing_embed_placement", "embed_placement",
                 [](nlohmann::json& m) { m.erase("embed_placement"); });
    run_bad_meta("bad_embed_placement", "embed_placement",
                 [](nlohmann::json& m) { m["embed_placement"] = "disk"; });
    run_bad_meta("missing_readout_temp", "readout_temperature",
                 [](nlohmann::json& m) { m.erase("readout_temperature"); });
    run_bad_meta("zero_readout_temp", "readout_temperature",
                 [](nlohmann::json& m) { m["readout_temperature"] = 0.0; });
    run_bad_meta("neg_readout_temp", "readout_temperature",
                 [](nlohmann::json& m) { m["readout_temperature"] = -1.25; });
    run_bad_meta("missing_readout_protocol", "readout_protocol",
                 [](nlohmann::json& m) { m.erase("readout_protocol"); });
    run_bad_meta("empty_readout_protocol", "readout_protocol",
                 [](nlohmann::json& m) { m["readout_protocol"] = ""; });
    run_bad_meta("non_string_readout_protocol", "readout_protocol",
                 [](nlohmann::json& m) { m["readout_protocol"] = 42; });
    run_bad_meta("missing_readout_codes", "readout_codes",
                 [](nlohmann::json& m) { m.erase("readout_codes"); });
    run_bad_meta("empty_readout_codes", "readout_codes",
                 [](nlohmann::json& m) { m["readout_codes"] = nlohmann::json::array(); });
    run_bad_meta("empty_string_readout_code", "readout_codes",
                 [](nlohmann::json& m) { m["readout_codes"][2] = ""; });
    run_bad_meta("duplicate_readout_code", "duplicate",
                 [](nlohmann::json& m) { m["readout_codes"][3] = m["readout_codes"][0]; });
    run_bad_meta("missing_readout_token_ids", "readout_token_ids",
                 [](nlohmann::json& m) { m.erase("readout_token_ids"); });
    run_bad_meta("mismatched_readout_token_ids_len", "does not match readout_token_ids length",
                 [](nlohmann::json& m) { m["readout_token_ids"].erase(0); });
    run_bad_meta("duplicate_readout_token_id", "duplicate",
                 [](nlohmann::json& m) { m["readout_token_ids"][3] = m["readout_token_ids"][0]; });
    run_bad_meta("negative_readout_token_id", "readout_token_ids",
                 [](nlohmann::json& m) { m["readout_token_ids"][0] = -1; });
    run_bad_meta("bool_readout_token_id", "readout_token_ids",
                 [](nlohmann::json& m) { m["readout_token_ids"][0] = true; });
    run_bad_meta("mismatched_readout_row_count", "does not match readout tensor",
                 [](nlohmann::json& m) {
                     m["readout_codes"].erase(0);
                     m["readout_token_ids"].erase(0);
                 });
}

void write_synthetic_moe_warp(const std::filesystem::path& path, WarpArchId arch_id,
                              const MoeExpertBlobLayout& layout,
                              std::span<const std::byte> experts_payload,
                              std::span<const float> experts_scales,
                              std::span<const std::byte> prof_bytes, bool include_scales_section,
                              bool include_prof_section = true) {
    const std::string tok_json = R"({"version":"1.0","model":{"type":"BPE","vocab":{"a":0}}})";
    const std::vector<std::byte> emb_bytes(16U * 128U * 2U, std::byte{0x11});
    const std::vector<std::byte> dense_bytes(128U * 2U, std::byte{0x22});

    WarpTensorIndex idx;
    idx.schema_version = 1U;
    WarpTensorDesc emb;
    emb.name = "model.language_model.embed_tokens.weight";
    emb.section = "embeddings";
    emb.codec = WarpCodec::BF16;
    emb.shape = {16U, 128U};
    emb.data_offset = 0ULL;
    emb.data_size = emb_bytes.size();
    WarpTensorDesc norm;
    norm.name = "model.language_model.norm.weight";
    norm.section = "dense";
    norm.codec = WarpCodec::BF16;
    norm.shape = {128U};
    norm.data_offset = 0ULL;
    norm.data_size = dense_bytes.size();
    idx.tensors = {emb, norm};

    const std::string idx_text = serialize_tensor_index(idx);
    const std::string layout_text = serialize_moe_layout_json(layout);
    const auto scales_bytes = std::as_bytes(experts_scales);

    nlohmann::json footprint{
        {"meta", 0ULL},
        {"tokenizer", tok_json.size()},
        {"tensors.index", idx_text.size()},
        {std::string(kSectionExpertsLayout), layout_text.size()},
        {"embeddings", emb_bytes.size()},
        {"dense", dense_bytes.size()},
        {std::string(kSectionExperts), experts_payload.size()},
    };
    if (include_scales_section) {
        footprint[std::string(kSectionExpertsScales)] = scales_bytes.size();
    }
    if (include_prof_section) {
        footprint[std::string(kSectionExpertsProf)] = prof_bytes.size();
    }

    nlohmann::json meta_doc{
        {"schema_version", 1},
        {"model_id", "moe-verify-test"},
        {"arch", warp_arch_name(arch_id)},
        {"embed_placement", "vram"},
        {"footprint", std::move(footprint)},
    };
    std::string meta_text;
    uint64_t meta_size = 0;
    for (int iter = 0; iter < 8; ++iter) {
        meta_doc["footprint"]["meta"] = meta_size;
        meta_text = meta_doc.dump(2) + "\n";
        if (meta_text.size() == meta_size) {
            break;
        }
        meta_size = meta_text.size();
    }
    ASSERT_EQ(meta_text.size(), meta_size);

    auto writer_res = WarpWriter::create(path, arch_id);
    ASSERT_TRUE(writer_res.ok()) << writer_res.error;
    WarpWriter& writer = *writer_res.value;

    ASSERT_TRUE(
        writer.write_section("meta", kWarpAlign4K, std::as_bytes(std::span<const char>(meta_text)))
            .ok());
    ASSERT_TRUE(writer
                    .write_section("tokenizer", kWarpAlign4K,
                                   std::as_bytes(std::span<const char>(tok_json)))
                    .ok());
    ASSERT_TRUE(writer
                    .write_section("tensors.index", kWarpAlign4K,
                                   std::as_bytes(std::span<const char>(idx_text)))
                    .ok());
    ASSERT_TRUE(writer
                    .write_section(kSectionExpertsLayout, kWarpAlign4K,
                                   std::as_bytes(std::span<const char>(layout_text)))
                    .ok());
    if (include_scales_section) {
        ASSERT_TRUE(writer.write_section(kSectionExpertsScales, kWarpAlign4K, scales_bytes).ok());
    }
    if (include_prof_section) {
        ASSERT_TRUE(writer.write_section(kSectionExpertsProf, kWarpAlign4K, prof_bytes).ok());
    }
    ASSERT_TRUE(writer.write_section("embeddings", kWarpAlign2M, emb_bytes).ok());
    ASSERT_TRUE(writer.write_section("dense", kWarpAlign2M, dense_bytes).ok());
    ASSERT_TRUE(writer.write_section(kSectionExperts, kWarpAlign2M, experts_payload).ok());
    ASSERT_TRUE(writer.finalize().ok());
}

TEST(WarpVerifyMoeTest, PositiveAndNegativeInt4AndNvfp4MoeAudits) {
    ScopedTempDir tmp(std::filesystem::current_path());

    // ---- 1. INT4_SYM_G32 MoE fixture (H=128, I=64 -> non-zero tail_pad_bytes = 2560 B) ----
    const auto int4_layout_res = compute_moe_blob_layout(MoeBlobLayoutSpec{
        .codec = WarpCodec::INT4_SYM_G32,
        .activation = MoeActivation::GeGlu,
        .router_policy = MoeRouterPolicy::PreNormScaledSoftmax,
        .num_layers = 2U,
        .num_experts = 4U,
        .top_k = 2U,
        .hidden_size = 128U,
        .intermediate_size = 64U,
        .norm_topk_prob = true,
    });
    ASSERT_TRUE(int4_layout_res.ok()) << int4_layout_res.error;
    const MoeExpertBlobLayout& int4_layout = *int4_layout_res.value;
    ASSERT_GT(int4_layout.tail_pad_bytes, 0ULL);

    const auto int4_prof_res = make_uniform_moe_profile(2U, 4U);
    ASSERT_TRUE(int4_prof_res.ok());
    const auto int4_prof_bytes = serialize_moe_prof(*int4_prof_res.value);
    ASSERT_TRUE(int4_prof_bytes.ok());

    std::vector<std::byte> int4_experts(static_cast<size_t>(int4_layout.total_experts_bytes),
                                        std::byte{0});
    for (uint32_t l = 0U; l < int4_layout.num_layers; ++l) {
        for (uint32_t e = 0U; e < int4_layout.num_experts; ++e) {
            const size_t base = static_cast<size_t>(int4_layout.expert_blob_offset(l, e));
            std::memset(int4_experts.data() + base, 0x88,
                        static_cast<size_t>(int4_layout.payload_bytes));
        }
    }

    const auto int4_base = tmp.path / "moe_int4_valid.warp";
    write_synthetic_moe_warp(int4_base, WarpArchId::GEMMA4, int4_layout, int4_experts, {},
                             *int4_prof_bytes.value, false);
    ASSERT_TRUE(verify_warp_file(int4_base, VerifyOptions{.quick = true}).valid);
    ASSERT_TRUE(verify_warp_file(int4_base, VerifyOptions{.quick = false}).valid);

    // 1a. Misaligned blob_stride_bytes in experts.layout -> fails quick and full.
    {
        std::string bad_layout = serialize_moe_layout_json(int4_layout);
        const std::string from =
            std::format("\"blob_stride_bytes\": {}", int4_layout.blob_stride_bytes);
        const std::string to = std::format("\"blob_stride_bytes\": {}", int4_layout.payload_bytes);
        const size_t pos = bad_layout.find(from);
        ASSERT_NE(pos, std::string::npos);
        bad_layout.replace(pos, from.size(), to);

        const auto p = tmp.path / "moe_misaligned_stride.warp";
        rewrite_warp_replacing_section(int4_base, p, kSectionExpertsLayout,
                                       std::as_bytes(std::span<const char>(bad_layout)));
        const VerifyReport rep = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(rep.valid);
        ASSERT_FALSE(rep.errors.empty());
        EXPECT_NE(rep.errors[0].find("4096"), std::string::npos) << rep.errors[0];
    }

    // 1b. Non-zero byte in expert tail_pad_bytes (with recomputed SHA-256) -> fails full.
    {
        std::vector<std::byte> bad_experts = int4_experts;
        const size_t pad_off = static_cast<size_t>(int4_layout.expert_blob_offset(1U, 3U) +
                                                   int4_layout.payload_bytes + 17ULL);
        bad_experts[pad_off] = std::byte{0x42U};

        const auto p = tmp.path / "moe_nonzero_tail_pad.warp";
        rewrite_warp_replacing_section(int4_base, p, kSectionExperts, bad_experts);
        EXPECT_TRUE(verify_warp_file(p, VerifyOptions{.quick = true}).valid);
        const VerifyReport full = verify_warp_file(p, VerifyOptions{.quick = false});
        EXPECT_FALSE(full.valid);
        ASSERT_FALSE(full.errors.empty());
        EXPECT_NE(full.errors[0].find("tail padding"), std::string::npos) << full.errors[0];
    }

    // 1c. Unexpected experts.scales section on INT4_SYM_G32 MoE -> fails.
    {
        const std::vector<float> bogus_scales(24U, 1.0F);
        const auto p = tmp.path / "moe_int4_unexpected_scales.warp";
        write_synthetic_moe_warp(p, WarpArchId::GEMMA4, int4_layout, int4_experts, bogus_scales,
                                 *int4_prof_bytes.value, true);
        const VerifyReport rep = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(rep.valid);
        ASSERT_FALSE(rep.errors.empty());
        EXPECT_NE(rep.errors[0].find("experts.scales"), std::string::npos) << rep.errors[0];
    }

    // 1d. Corrupted / wrong-shape / missing experts.prof -> fails.
    {
        std::vector<std::byte> bad_magic = *int4_prof_bytes.value;
        bad_magic[0] = std::byte{'Z'};
        const auto p = tmp.path / "moe_bad_prof_magic.warp";
        rewrite_warp_replacing_section(int4_base, p, kSectionExpertsProf, bad_magic);
        EXPECT_FALSE(verify_warp_file(p, VerifyOptions{.quick = true}).valid);
    }
    {
        const auto wrong_prof = make_uniform_moe_profile(3U, 4U);
        ASSERT_TRUE(wrong_prof.ok());
        const auto wrong_bytes = serialize_moe_prof(*wrong_prof.value);
        ASSERT_TRUE(wrong_bytes.ok());
        const auto p = tmp.path / "moe_wrong_prof_shape.warp";
        rewrite_warp_replacing_section(int4_base, p, kSectionExpertsProf, *wrong_bytes.value);
        const VerifyReport rep = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(rep.valid);
        ASSERT_FALSE(rep.errors.empty());
        EXPECT_NE(rep.errors[0].find("experts.prof shape"), std::string::npos) << rep.errors[0];
    }
    {
        const auto p = tmp.path / "moe_missing_prof.warp";
        write_synthetic_moe_warp(p, WarpArchId::GEMMA4, int4_layout, int4_experts, {}, {}, false,
                                 false);
        const VerifyReport rep = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(rep.valid);
        ASSERT_FALSE(rep.errors.empty());
        EXPECT_NE(rep.errors[0].find("experts.prof"), std::string::npos) << rep.errors[0];
    }

    // ---- 2. NVFP4_PLANES MoE fixture (H=256, I=256 -> 0 B tail_pad, UE4M3 scales + experts.scales) ----
    const auto nvfp4_layout_res = compute_moe_blob_layout(MoeBlobLayoutSpec{
        .codec = WarpCodec::NVFP4_PLANES,
        .activation = MoeActivation::SwiGlu,
        .router_policy = MoeRouterPolicy::SoftmaxTopK,
        .num_layers = 2U,
        .num_experts = 2U,
        .top_k = 1U,
        .hidden_size = 256U,
        .intermediate_size = 256U,
        .norm_topk_prob = true,
    });
    ASSERT_TRUE(nvfp4_layout_res.ok()) << nvfp4_layout_res.error;
    const MoeExpertBlobLayout& nvfp4_layout = *nvfp4_layout_res.value;
    ASSERT_EQ(nvfp4_layout.tail_pad_bytes, 0ULL);

    const auto nvfp4_prof_res = make_uniform_moe_profile(2U, 2U);
    ASSERT_TRUE(nvfp4_prof_res.ok());
    const auto nvfp4_prof_bytes = serialize_moe_prof(*nvfp4_prof_res.value);
    ASSERT_TRUE(nvfp4_prof_bytes.ok());

    const std::vector<float> valid_scales(
        static_cast<size_t>(nvfp4_layout.num_layers * nvfp4_layout.num_experts *
                            kWarpMoeNvfp4GlobalScalesPerExpert),
        0.025F);
    std::vector<std::byte> nvfp4_experts(static_cast<size_t>(nvfp4_layout.total_experts_bytes),
                                         std::byte{kWarpNvfp4ScaleUnit});
    // Place valid UE4M3 boundary values 0x00 and 0x7E in scale planes -> must PASS.
    nvfp4_experts[static_cast<size_t>(nvfp4_layout.planes.gate_scales_offset)] =
        std::byte{kWarpNvfp4ScaleZero};
    nvfp4_experts[static_cast<size_t>(nvfp4_layout.planes.down_scales_offset +
                                      nvfp4_layout.planes.down_scales_bytes - 1ULL)] =
        std::byte{kWarpNvfp4ScaleMax};

    const auto nvfp4_base = tmp.path / "moe_nvfp4_valid.warp";
    write_synthetic_moe_warp(nvfp4_base, WarpArchId::QWEN4EXP, nvfp4_layout, nvfp4_experts,
                             valid_scales, *nvfp4_prof_bytes.value, true);
    ASSERT_TRUE(verify_warp_file(nvfp4_base, VerifyOptions{.quick = true}).valid);
    ASSERT_TRUE(verify_warp_file(nvfp4_base, VerifyOptions{.quick = false}).valid);

    // 2a. Illegal UE4M3 scale byte (> 0x7E) inside experts (0x7F in gate_up.scales, 0x80 and 0xFF
    //     in down.scales) with valid recomputed SHA-256 -> passes quick, FAILS full!
    struct BadExpertScaleCase {
        std::string_view tag;
        uint64_t offset;
        uint8_t value;
        std::string_view hex_str;
    };
    const uint64_t exp11 = nvfp4_layout.expert_blob_offset(1U, 1U);
    const std::array<BadExpertScaleCase, 3> bad_exp_scales{{
        {"gate_up_0x7f", exp11 + nvfp4_layout.planes.gate_scales_offset + 7ULL, 0x7FU, "0x7F"},
        {"down_0x80", exp11 + nvfp4_layout.planes.down_scales_offset + 3ULL, 0x80U, "0x80"},
        {"down_0xff",
         exp11 + nvfp4_layout.planes.down_scales_offset + nvfp4_layout.planes.down_scales_bytes -
             1U,
         0xFFU, "0xFF"},
    }};
    for (const auto& c : bad_exp_scales) {
        std::vector<std::byte> bad_experts = nvfp4_experts;
        bad_experts[static_cast<size_t>(c.offset)] = std::byte{c.value};
        const auto p = tmp.path / ("moe_nvfp4_bad_" + std::string(c.tag) + ".warp");
        rewrite_warp_replacing_section(nvfp4_base, p, kSectionExperts, bad_experts);

        EXPECT_TRUE(verify_warp_file(p, VerifyOptions{.quick = true}).valid) << c.tag;
        const VerifyReport full = verify_warp_file(p, VerifyOptions{.quick = false});
        EXPECT_FALSE(full.valid) << c.tag;
        ASSERT_FALSE(full.errors.empty()) << c.tag;
        EXPECT_NE(full.errors[0].find(c.hex_str), std::string::npos)
            << c.tag << ": " << full.errors[0];
    }

    // 2b. Invalid experts.scales values (0.0, -1.0, NaN, +Inf) -> fails quick & full.
    for (const float bad_s : {0.0F, -1.0F, std::numeric_limits<float>::quiet_NaN(),
                              std::numeric_limits<float>::infinity()}) {
        std::vector<float> bad_scales = valid_scales;
        bad_scales[5] = bad_s;
        const auto p = tmp.path / "moe_nvfp4_bad_global_scale.warp";
        rewrite_warp_replacing_section(nvfp4_base, p, kSectionExpertsScales,
                                       std::as_bytes(std::span<const float>(bad_scales)));
        const VerifyReport rep = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(rep.valid);
        ASSERT_FALSE(rep.errors.empty());
        EXPECT_NE(rep.errors[0].find("experts.scales"), std::string::npos) << rep.errors[0];
    }

    // 2c. Missing experts.scales on NVFP4_PLANES and mismatched experts byte length -> fails.
    {
        const auto p = tmp.path / "moe_nvfp4_missing_scales.warp";
        write_synthetic_moe_warp(p, WarpArchId::QWEN4EXP, nvfp4_layout, nvfp4_experts, {},
                                 *nvfp4_prof_bytes.value, false);
        const VerifyReport rep = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(rep.valid);
        ASSERT_FALSE(rep.errors.empty());
        EXPECT_NE(rep.errors[0].find("experts.scales"), std::string::npos) << rep.errors[0];
    }
    {
        const auto truncated_experts = std::span<const std::byte>(nvfp4_experts)
                                           .subspan(0U, nvfp4_experts.size() - kWarpAlign4K);
        const auto p = tmp.path / "moe_nvfp4_wrong_experts_size.warp";
        rewrite_warp_replacing_section(nvfp4_base, p, kSectionExperts, truncated_experts);
        const VerifyReport rep = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(rep.valid);
        ASSERT_FALSE(rep.errors.empty());
        EXPECT_NE(rep.errors[0].find("total_experts_bytes"), std::string::npos) << rep.errors[0];
    }
}

TEST(WarpVerifyDrafterMtpTest, AuditsDrafterMtpAlignmentFootprintMetadataAndScales) {
    ScopedTempDir tmp(std::filesystem::current_path());
    const auto base_dir = tmp.path / "gemma4_base";
    write_synthetic_gemma4_checkpoint(base_dir, build_synthetic_gemma4_tensors(), false);
    const auto drafter_dir = tmp.path / "gemma4_drafter";
    write_synthetic_drafter_mtp_checkpoint(drafter_dir, build_synthetic_drafter_mtp_tensors());

    const auto int4_warp = tmp.path / "drafter_int4.warp";
    {
        ConvertOptions opts;
        opts.input_dir = base_dir;
        opts.output_path = int4_warp;
        opts.drafter_dir = drafter_dir;
        opts.num_threads = 2U;
        const auto res = convert_hf_to_warp(opts);
        ASSERT_TRUE(res.ok()) << res.error;
        ASSERT_TRUE(verify_warp_file(int4_warp, VerifyOptions{.quick = true}).valid);
        ASSERT_TRUE(verify_warp_file(int4_warp, VerifyOptions{.quick = false}).valid);
    }

    auto wf_res = WarpFile::open(int4_warp);
    ASSERT_TRUE(wf_res.ok()) << wf_res.error;
    const WarpFile& wf = *wf_res.value;
    auto idx_res = wf.load_tensor_index();
    ASSERT_TRUE(idx_res.ok()) << idx_res.error;
    const WarpTensorDesc* lm_head = idx_res.value->find("drafter.mtp.lm_head.weight");
    const WarpTensorDesc* pre_proj = idx_res.value->find("drafter.mtp.pre_projection.weight");
    ASSERT_NE(lm_head, nullptr);
    ASSERT_NE(pre_proj, nullptr);

    auto orig_drafter_res = wf.read_section_bytes(kSectionDrafterMtp);
    ASSERT_TRUE(orig_drafter_res.ok()) << orig_drafter_res.error;
    const std::vector<std::byte>& orig_drafter = *orig_drafter_res.value;

    // 1. Red control: inject 0xFF (UE8M0 NaN) into drafter.mtp.lm_head.weight scales (both active
    //    and padded tail bytes, with recomputed SHA-256) -> passes quick, FAILS full!
    for (const uint64_t rel_off : {0ULL, lm_head->scales_size - 1ULL}) {
        std::vector<std::byte> bad_dr = orig_drafter;
        bad_dr[static_cast<size_t>(lm_head->scales_offset + rel_off)] =
            static_cast<std::byte>(kWarpMxfp8ScaleNaN);
        const auto p = tmp.path / ("drafter_mxfp8_0xff_" + std::to_string(rel_off) + ".warp");
        rewrite_warp_replacing_section(int4_warp, p, kSectionDrafterMtp, bad_dr);

        EXPECT_TRUE(verify_warp_file(p, VerifyOptions{.quick = true}).valid);
        const VerifyReport full = verify_warp_file(p, VerifyOptions{.quick = false});
        EXPECT_FALSE(full.valid);
        ASSERT_FALSE(full.errors.empty());
        EXPECT_NE(full.errors[0].find("0xFF"), std::string::npos) << full.errors[0];
        EXPECT_NE(full.errors[0].find("drafter.mtp.lm_head.weight"), std::string::npos)
            << full.errors[0];
    }

    // 2. Red control: inject non-finite F16 scale (NaN 0x7E00 and +Inf 0x7C00) into INT4_SYM_G32
    //    drafter tensor scales (with recomputed SHA-256) -> passes quick, FAILS full!
    for (const uint16_t bad_f16 : {uint16_t{0x7C00U}, uint16_t{0x7E00U}}) {
        std::vector<std::byte> bad_dr = orig_drafter;
        std::memcpy(bad_dr.data() + pre_proj->scales_offset, &bad_f16, sizeof(bad_f16));
        const auto p = tmp.path / ("drafter_int4_bad_f16_" + std::to_string(bad_f16) + ".warp");
        rewrite_warp_replacing_section(int4_warp, p, kSectionDrafterMtp, bad_dr);

        EXPECT_TRUE(verify_warp_file(p, VerifyOptions{.quick = true}).valid);
        const VerifyReport full = verify_warp_file(p, VerifyOptions{.quick = false});
        EXPECT_FALSE(full.valid);
        ASSERT_FALSE(full.errors.empty());
        EXPECT_NE(full.errors[0].find("non-finite F16 scale"), std::string::npos) << full.errors[0];
        EXPECT_NE(full.errors[0].find("drafter.mtp.pre_projection.weight"), std::string::npos)
            << full.errors[0];
    }

    // 3. Red control: mismatched meta["footprint"]["drafter/mtp"] -> FAILS quick & full!
    auto meta_text = wf.read_section_text("meta");
    ASSERT_TRUE(meta_text.ok()) << meta_text.error;
    const nlohmann::json base_meta = nlohmann::json::parse(*meta_text.value);
    auto run_bad_meta = [&](std::string_view tag, std::string_view expected_substr,
                            const std::function<void(nlohmann::json&)>& mutate) {
        nlohmann::json mutated = base_meta;
        mutate(mutated);
        uint64_t meta_size = 0ULL;
        std::string text;
        for (int iter = 0; iter < 8; ++iter) {
            mutated["footprint"]["meta"] = meta_size;
            text = mutated.dump(2) + "\n";
            if (text.size() == meta_size) {
                break;
            }
            meta_size = text.size();
        }
        ASSERT_EQ(text.size(), meta_size) << tag;
        const auto p = tmp.path / ("drafter_bad_meta_" + std::string(tag) + ".warp");
        rewrite_warp_replacing_section(int4_warp, p, "meta",
                                       std::as_bytes(std::span<const char>(text)));
        const VerifyReport rep = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(rep.valid) << tag;
        ASSERT_FALSE(rep.errors.empty()) << tag;
        EXPECT_NE(rep.errors[0].find(expected_substr), std::string::npos)
            << tag << ": " << rep.errors[0];
    };

    run_bad_meta("footprint_mismatch", "footprint size mismatch", [](nlohmann::json& m) {
        const std::string key(kSectionDrafterMtp);
        m["footprint"][key] = m["footprint"][key].get<uint64_t>() + 1ULL;
    });
    run_bad_meta("missing_drafter_obj", "meta section 'drafter'",
                 [](nlohmann::json& m) { m.erase("drafter"); });
    run_bad_meta("caps_mtp_false", "capabilities.mtp",
                 [](nlohmann::json& m) { m["capabilities"]["mtp"] = false; });
    // 4. Red control: non-INT4 body_codec ("FP8") in meta["drafter"] MUST be rejected!
    run_bad_meta("non_int4_body_codec", "drafter.body_codec",
                 [](nlohmann::json& m) { m["drafter"]["body_codec"] = "FP8"; });

    // 5. Red control: drafter/mtp section with ALIGN_4K alignment -> FAILS verification!
    {
        const auto p = tmp.path / "drafter_align4k.warp";
        auto w = WarpWriter::create(p, WarpArchId::GEMMA4_UNIFIED);
        ASSERT_TRUE(w.ok()) << w.error;
        const std::vector<std::byte> payload(kWarpAlign4K, std::byte{0x11});
        ASSERT_TRUE(w.value->write_section(kSectionDrafterMtp, kWarpAlign4K, payload).ok());
        ASSERT_TRUE(w.value->finalize().ok());
        const VerifyReport rep = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(rep.valid);
        ASSERT_FALSE(rep.errors.empty());
        EXPECT_NE(rep.errors[0].find("ALIGN_2M"), std::string::npos) << rep.errors[0];
    }
}

std::string serialize_meta_converged(nlohmann::json doc) {
    uint64_t meta_size = 0ULL;
    std::string text;
    for (int iter = 0; iter < 8; ++iter) {
        doc["footprint"]["meta"] = meta_size;
        text = doc.dump(2) + "\n";
        if (text.size() == meta_size) {
            return text;
        }
        meta_size = text.size();
    }
    return text;
}

void filter_index_tensors_out(nlohmann::json& doc, std::string_view field, std::string_view value) {
    nlohmann::json kept = nlohmann::json::array();
    const std::string field_key(field);
    for (const nlohmann::json& t : doc["tensors"]) {
        if (t.at(field_key).get<std::string>() != value) {
            kept.push_back(t);
        }
    }
    doc["tensors"] = std::move(kept);
}

void rewrite_index_tensor_to_bf16(nlohmann::json& doc, std::string_view name, uint64_t rows,
                                  uint64_t cols) {
    for (nlohmann::json& t : doc["tensors"]) {
        if (t.at("name").get<std::string>() == name) {
            t["codec"] = "BF16";
            t["shape"] = nlohmann::json::array({rows, cols});
            t.erase("scales_offset");
            t.erase("scales_size");
            t.erase("scales_dtype");
            t.erase("scale_layout");
            t.erase("codes_layout");
            t.erase("group_size");
            t.erase("fused_slices");
        }
    }
}

TEST(WarpVerifyDrafterMtpTest, RejectsInvalidDrafterMetadataAndTensorIndexEntries) {
    ScopedTempDir tmp(std::filesystem::current_path());
    const auto base_dir = tmp.path / "gemma4_base_meta";
    write_synthetic_gemma4_checkpoint(base_dir, build_synthetic_gemma4_tensors(), false);
    const auto drafter_dir = tmp.path / "gemma4_drafter_meta";
    write_synthetic_drafter_mtp_checkpoint(drafter_dir, build_synthetic_drafter_mtp_tensors());

    const auto plain_warp = tmp.path / "plain_gemma4.warp";
    {
        ConvertOptions opts;
        opts.input_dir = base_dir;
        opts.output_path = plain_warp;
        ASSERT_TRUE(convert_hf_to_warp(opts).ok());
    }
    const auto dr_warp = tmp.path / "drafter_gemma4.warp";
    {
        ConvertOptions opts;
        opts.input_dir = base_dir;
        opts.output_path = dr_warp;
        opts.drafter_dir = drafter_dir;
        ASSERT_TRUE(convert_hf_to_warp(opts).ok());
    }

    // 1. Meta errors when drafter/mtp section is absent + malformed meta JSON/schema_version.
    {
        auto wf_res = WarpFile::open(plain_warp);
        ASSERT_TRUE(wf_res.ok()) << wf_res.error;
        auto meta_text = wf_res.value->read_section_text("meta");
        ASSERT_TRUE(meta_text.ok()) << meta_text.error;
        const nlohmann::json plain_meta = nlohmann::json::parse(*meta_text.value);

        auto run_plain_meta = [&](std::string_view tag, std::string_view expected_substr,
                                  const std::function<void(nlohmann::json&)>& mut) {
            nlohmann::json mutated = plain_meta;
            mut(mutated);
            const std::string text = serialize_meta_converged(std::move(mutated));
            const auto p = tmp.path / ("plain_meta_" + std::string(tag) + ".warp");
            rewrite_warp_replacing_section(plain_warp, p, "meta",
                                           std::as_bytes(std::span<const char>(text)));
            const VerifyReport rep = verify_warp_file(p, VerifyOptions{.quick = true});
            EXPECT_FALSE(rep.valid) << tag;
            ASSERT_FALSE(rep.errors.empty()) << tag;
            EXPECT_NE(rep.errors[0].find(expected_substr), std::string::npos)
                << tag << ": " << rep.errors[0];
        };

        run_plain_meta("unexpected_drafter_obj", "without a 'drafter/mtp' section",
                       [](nlohmann::json& m) { m["drafter"] = {{"type", "frozen_kv_mtp"}}; });
        run_plain_meta("unexpected_caps_mtp", "capabilities.mtp is true without",
                       [](nlohmann::json& m) { m["capabilities"]["mtp"] = true; });
        run_plain_meta("bad_schema_version", "schema_version must be 1",
                       [](nlohmann::json& m) { m["schema_version"] = 2; });

        const std::string bad_json = "{not valid json";
        const auto bad_json_p = tmp.path / "plain_bad_meta_json.warp";
        rewrite_warp_replacing_section(plain_warp, bad_json_p, "meta",
                                       std::as_bytes(std::span<const char>(bad_json)));
        const VerifyReport bad_json_rep =
            verify_warp_file(bad_json_p, VerifyOptions{.quick = true});
        EXPECT_FALSE(bad_json_rep.valid);
        ASSERT_FALSE(bad_json_rep.errors.empty());
        EXPECT_NE(bad_json_rep.errors[0].find("not a valid JSON object"), std::string::npos);
    }

    // 2. Meta drafter field validation errors when drafter/mtp section is present.
    auto wf_dr = WarpFile::open(dr_warp);
    ASSERT_TRUE(wf_dr.ok()) << wf_dr.error;
    auto dr_meta_text = wf_dr.value->read_section_text("meta");
    ASSERT_TRUE(dr_meta_text.ok()) << dr_meta_text.error;
    const nlohmann::json dr_meta = nlohmann::json::parse(*dr_meta_text.value);

    auto run_dr_meta = [&](std::string_view tag, std::string_view expected_substr,
                           const std::function<void(nlohmann::json&)>& mut) {
        nlohmann::json mutated = dr_meta;
        mut(mutated);
        const std::string text = serialize_meta_converged(std::move(mutated));
        const auto p = tmp.path / ("dr_meta_" + std::string(tag) + ".warp");
        rewrite_warp_replacing_section(dr_warp, p, "meta",
                                       std::as_bytes(std::span<const char>(text)));
        const VerifyReport rep = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(rep.valid) << tag;
        ASSERT_FALSE(rep.errors.empty()) << tag;
        EXPECT_NE(rep.errors[0].find(expected_substr), std::string::npos)
            << tag << ": " << rep.errors[0];
    };

    run_dr_meta("bad_type", "drafter.type",
                [](nlohmann::json& m) { m["drafter"]["type"] = "eagle3"; });
    run_dr_meta("empty_model_type", "drafter.model_type",
                [](nlohmann::json& m) { m["drafter"]["model_type"] = ""; });
    run_dr_meta("zero_hidden", "drafter.hidden_size",
                [](nlohmann::json& m) { m["drafter"]["hidden_size"] = 0; });
    run_dr_meta("neg_target_swa", "drafter.target_swa_layer",
                [](nlohmann::json& m) { m["drafter"]["target_swa_layer"] = -1; });
    run_dr_meta("zero_eps", "drafter.rms_norm_eps",
                [](nlohmann::json& m) { m["drafter"]["rms_norm_eps"] = 0.0; });
    run_dr_meta("neg_softcap", "drafter.final_logit_softcapping",
                [](nlohmann::json& m) { m["drafter"]["final_logit_softcapping"] = -1.0; });
    run_dr_meta("ordered_emb_true", "drafter.use_ordered_embeddings",
                [](nlohmann::json& m) { m["drafter"]["use_ordered_embeddings"] = true; });
    run_dr_meta("bad_lm_codec", "drafter.lm_head_codec",
                [](nlohmann::json& m) { m["drafter"]["lm_head_codec"] = "FP8"; });

    // 3. Drafter tensor index structural & codec checks.
    auto dr_idx_text = wf_dr.value->read_section_text("tensors.index");
    ASSERT_TRUE(dr_idx_text.ok()) << dr_idx_text.error;
    const nlohmann::json dr_idx = nlohmann::json::parse(*dr_idx_text.value);

    auto run_dr_idx = [&](std::string_view tag, std::string_view expected_substr,
                          const std::function<void(nlohmann::json&)>& mut) {
        nlohmann::json mutated = dr_idx;
        mut(mutated);
        const std::string text = mutated.dump(2) + "\n";
        const auto p = tmp.path / ("dr_idx_" + std::string(tag) + ".warp");
        rewrite_warp_replacing_section(dr_warp, p, "tensors.index",
                                       std::as_bytes(std::span<const char>(text)));
        const VerifyReport rep = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(rep.valid) << tag;
        ASSERT_FALSE(rep.errors.empty()) << tag;
        EXPECT_NE(rep.errors[0].find(expected_substr), std::string::npos)
            << tag << ": " << rep.errors[0];
    };

    run_dr_idx("no_drafter_tensors", "contains no tensors", [](nlohmann::json& doc) {
        filter_index_tensors_out(doc, "section", kSectionDrafterMtp);
    });
    run_dr_idx("missing_norm", "missing required tensors", [](nlohmann::json& doc) {
        filter_index_tensors_out(doc, "name", "drafter.mtp.norm.weight");
    });
    run_dr_idx("lm_head_wrong_codec", "must have codec MXFP8", [](nlohmann::json& doc) {
        rewrite_index_tensor_to_bf16(doc, "drafter.mtp.lm_head.weight", 32U, 64U);
    });
    run_dr_idx("pre_proj_wrong_codec", "must have codec INT4_SYM_G32", [](nlohmann::json& doc) {
        rewrite_index_tensor_to_bf16(doc, "drafter.mtp.pre_projection.weight", 32U, 128U);
    });
}

void write_synthetic_vision_warp_fixture(const std::filesystem::path& path) {
    constexpr uint64_t kVisHidden = 64U;
    constexpr uint64_t kVisInter = 128U;
    constexpr uint64_t kVisHeadDim = 16U;
    constexpr uint64_t kVisPatchDim = 48U;
    constexpr uint64_t kVisPosSize = 32U;
    constexpr uint64_t kTextHidden = 128U;

    WarpTensorIndex idx;
    idx.schema_version = 1U;
    std::vector<std::byte> vis_payload;

    auto append_bf16 = [&](std::string name, std::vector<uint64_t> shape,
                           std::vector<WarpFusedSlice> slices = {}) {
        const uint64_t off = round_up_u64(vis_payload.size(), kWarpPlaneAlign);
        vis_payload.resize(static_cast<size_t>(off), std::byte{0});
        uint64_t numel = 1ULL;
        for (uint64_t d : shape) {
            numel *= d;
        }
        const uint64_t nbytes = numel * sizeof(uint16_t);
        const uint16_t one_bf16 = f32_to_bf16(1.0F);
        const size_t start = vis_payload.size();
        vis_payload.resize(start + static_cast<size_t>(nbytes));
        for (uint64_t i = 0ULL; i < numel; ++i) {
            std::memcpy(vis_payload.data() + start + (i * sizeof(uint16_t)), &one_bf16,
                        sizeof(one_bf16));
        }
        WarpTensorDesc d;
        d.name = std::move(name);
        d.section = std::string(kSectionVision);
        d.codec = WarpCodec::BF16;
        d.shape = std::move(shape);
        d.data_offset = off;
        d.data_size = nbytes;
        d.fused_slices = std::move(slices);
        idx.tensors.push_back(std::move(d));
    };

    append_bf16("model.vision_tower.patch_embedder.input_proj.weight", {kVisHidden, kVisPatchDim});
    append_bf16("model.vision_tower.patch_embedder.position_embedding_table",
                {2U, kVisPosSize, kVisHidden});
    append_bf16("model.vision_tower.std_bias", {kVisHidden});
    append_bf16("model.vision_tower.std_scale", {kVisHidden});
    append_bf16("model.embed_vision.embedding_projection.weight", {kTextHidden, kVisHidden});
    const uint64_t non_layer_bytes = round_up_u64(vis_payload.size(), kWarpPlaneAlign);
    vis_payload.resize(static_cast<size_t>(non_layer_bytes), std::byte{0});

    const uint64_t layer0_off = vis_payload.size();
    const std::string p = "model.vision_tower.encoder.layers.0.";
    append_bf16(p + "input_layernorm.weight", {kVisHidden});
    append_bf16(p + "self_attn.qkv_proj.weight", {kVisHidden * 3U, kVisHidden},
                {{"q_proj", kVisHidden}, {"k_proj", kVisHidden}, {"v_proj", kVisHidden}});
    append_bf16(p + "self_attn.q_norm.weight", {kVisHeadDim});
    append_bf16(p + "self_attn.k_norm.weight", {kVisHeadDim});
    append_bf16(p + "self_attn.o_proj.weight", {kVisHidden, kVisHidden});
    append_bf16(p + "post_attention_layernorm.weight", {kVisHidden});
    append_bf16(p + "pre_feedforward_layernorm.weight", {kVisHidden});
    append_bf16(p + "mlp.gate_up_proj.weight", {kVisInter * 2U, kVisHidden},
                {{"gate_proj", kVisInter}, {"up_proj", kVisInter}});
    append_bf16(p + "mlp.down_proj.weight", {kVisHidden, kVisInter});
    append_bf16(p + "post_feedforward_layernorm.weight", {kVisHidden});
    const uint64_t layer0_end = round_up_u64(vis_payload.size(), kWarpPlaneAlign);
    vis_payload.resize(static_cast<size_t>(layer0_end), std::byte{0});
    const uint64_t layer0_size = layer0_end - layer0_off;

    const std::string tok_json = R"({"version":"1.0"})";
    const std::string idx_text = serialize_tensor_index(idx);
    const nlohmann::json meta_doc{
        {"schema_version", 1},
        {"model_id", "gemma4:26b-vis-verify-test"},
        {"arch", "gemma4"},
        {"pipeline", "A"},
        {"modalities", nlohmann::json::array({"text", "image"})},
        {"capabilities", {{"chat", true}, {"vision", true}, {"moe", false}}},
        {"footprint",
         {
             {"meta", 0ULL},
             {"tokenizer", static_cast<uint64_t>(tok_json.size())},
             {"tensors.index", static_cast<uint64_t>(idx_text.size())},
             {std::string(kSectionVision), static_cast<uint64_t>(vis_payload.size())},
         }},
        {"vision_config",
         {
             {"num_layers", 1U},
             {"hidden_size", kVisHidden},
             {"num_heads", 4U},
             {"head_dim", kVisHeadDim},
             {"intermediate_size", kVisInter},
             {"patch_size", 4U},
             {"pooling_kernel_size", 2U},
             {"max_soft_tokens", 16U},
             {"rope_theta", 100.0},
             {"standardize", true},
             {"use_clipped_linears", false},
             {"vision_out_dim", kTextHidden},
             {"boi_token_id", 255999U},
             {"image_token_id", 258880U},
             {"eoi_token_id", 258882U},
             {"fused_projections", true},
             {"non_layer_bytes", non_layer_bytes},
             {"layer_offsets", nlohmann::json::array({layer0_off})},
             {"layer_sizes", nlohmann::json::array({layer0_size})},
             {"max_layer_bytes", layer0_size},
         }},
    };
    const std::string meta_text = serialize_meta_converged(meta_doc);

    auto w = WarpWriter::create(path, WarpArchId::GEMMA4);
    ASSERT_TRUE(w.ok()) << w.error;
    ASSERT_TRUE(
        w.value
            ->write_section("meta", kWarpAlign4K, std::as_bytes(std::span<const char>(meta_text)))
            .ok());
    ASSERT_TRUE(w.value
                    ->write_section("tokenizer", kWarpAlign4K,
                                    std::as_bytes(std::span<const char>(tok_json)))
                    .ok());
    ASSERT_TRUE(w.value
                    ->write_section("tensors.index", kWarpAlign4K,
                                    std::as_bytes(std::span<const char>(idx_text)))
                    .ok());
    ASSERT_TRUE(w.value->write_section(kSectionVision, kWarpAlign2M, vis_payload).ok());
    ASSERT_TRUE(w.value->finalize().ok());
}

TEST(WarpVerifyVisionTest, AuditsVisionAlignmentSha256NonFiniteBf16AndMissingTensors) {
    ScopedTempDir tmp(std::filesystem::current_path());

    const auto base_warp = tmp.path / "vision_fused_valid.warp";
    write_synthetic_vision_warp_fixture(base_warp);
    ASSERT_TRUE(verify_warp_file(base_warp, VerifyOptions{.quick = true}).valid);
    ASSERT_TRUE(verify_warp_file(base_warp, VerifyOptions{.quick = false}).valid);

    auto wf_res = WarpFile::open(base_warp);
    ASSERT_TRUE(wf_res.ok()) << wf_res.error;
    const WarpFile& wf = *wf_res.value;
    const SectionEntry* vis_sec = wf.find_section(kSectionVision);
    ASSERT_NE(vis_sec, nullptr);
    auto orig_vis_res = wf.read_section_bytes(kSectionVision);
    ASSERT_TRUE(orig_vis_res.ok()) << orig_vis_res.error;
    auto idx_res = wf.load_tensor_index();
    ASSERT_TRUE(idx_res.ok()) << idx_res.error;

    // 1. Red control: tampered vision payload bit-flip -> passes open & quick, FAILS full SHA-256.
    {
        const auto p = tmp.path / "vision_tampered_sha.warp";
        std::filesystem::copy_file(base_warp, p);
        std::fstream f(p, std::ios::in | std::ios::out | std::ios::binary);
        ASSERT_TRUE(f.is_open());
        f.seekg(static_cast<std::streamoff>(vis_sec->offset));
        char b = 0;
        f.read(&b, 1);
        b ^= 0x01;
        f.seekp(static_cast<std::streamoff>(vis_sec->offset));
        f.write(&b, 1);
        f.close();

        EXPECT_TRUE(WarpFile::open(p).ok());
        EXPECT_TRUE(verify_warp_file(p, VerifyOptions{.quick = true}).valid);
        const VerifyReport full = verify_warp_file(p, VerifyOptions{.quick = false});
        EXPECT_FALSE(full.valid);
        ASSERT_FALSE(full.errors.empty());
        EXPECT_NE(full.errors[0].find("SHA-256 mismatch"), std::string::npos) << full.errors[0];
    }

    // 2. Red control: NaN and +Inf BF16 inside vision (with recomputed valid SHA-256) ->
    //    passes quick, FAILS full non-finite BF16 scan!
    const WarpTensorDesc* emb_vis =
        idx_res.value->find("model.embed_vision.embedding_projection.weight");
    ASSERT_NE(emb_vis, nullptr);
    for (const uint16_t bad_bf16 : {uint16_t{0x7FC0U}, uint16_t{0x7F80U}}) {
        std::vector<std::byte> bad_vis = *orig_vis_res.value;
        std::memcpy(bad_vis.data() + emb_vis->data_offset, &bad_bf16, sizeof(bad_bf16));
        const auto p = tmp.path / ("vision_nonfinite_" + std::to_string(bad_bf16) + ".warp");
        rewrite_warp_replacing_section(base_warp, p, kSectionVision, bad_vis);

        EXPECT_TRUE(verify_warp_file(p, VerifyOptions{.quick = true}).valid);
        const VerifyReport full = verify_warp_file(p, VerifyOptions{.quick = false});
        EXPECT_FALSE(full.valid);
        ASSERT_FALSE(full.errors.empty());
        EXPECT_NE(full.errors[0].find("non-finite BF16"), std::string::npos) << full.errors[0];
        EXPECT_NE(full.errors[0].find("embedding_projection.weight"), std::string::npos)
            << full.errors[0];
    }

    // 3. Red control: missing model.embed_vision.embedding_projection.weight in tensors.index.
    {
        auto idx_text = wf.read_section_text("tensors.index");
        ASSERT_TRUE(idx_text.ok()) << idx_text.error;
        nlohmann::json idx_doc = nlohmann::json::parse(*idx_text.value);
        filter_index_tensors_out(idx_doc, "name", "model.embed_vision.embedding_projection.weight");
        const std::string text = idx_doc.dump(2) + "\n";
        const auto p = tmp.path / "vision_missing_embed_tensor.warp";
        rewrite_warp_replacing_section(base_warp, p, "tensors.index",
                                       std::as_bytes(std::span<const char>(text)));
        const VerifyReport rep = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(rep.valid);
        ASSERT_FALSE(rep.errors.empty());
        EXPECT_NE(rep.errors[0].find("missing required tensor"), std::string::npos)
            << rep.errors[0];
    }

    // 4. Red control: ALIGN_4K vision section rejected.
    {
        const auto p = tmp.path / "vision_align4k.warp";
        auto w = WarpWriter::create(p, WarpArchId::GEMMA4);
        ASSERT_TRUE(w.ok()) << w.error;
        const std::vector<std::byte> payload(kWarpAlign4K, std::byte{0x00});
        ASSERT_TRUE(w.value->write_section(kSectionVision, kWarpAlign4K, payload).ok());
        ASSERT_TRUE(w.value->finalize().ok());
        const VerifyReport rep = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(rep.valid);
        ASSERT_FALSE(rep.errors.empty());
        EXPECT_NE(rep.errors[0].find("ALIGN_2M"), std::string::npos) << rep.errors[0];
    }

    // 5. Red controls on meta vision fields (capabilities.vision=false, missing 'image' modality,
    //    bad max_layer_bytes).
    auto meta_text = wf.read_section_text("meta");
    ASSERT_TRUE(meta_text.ok()) << meta_text.error;
    const nlohmann::json base_meta = nlohmann::json::parse(*meta_text.value);
    auto run_bad_vis_meta = [&](std::string_view tag, std::string_view expected_substr,
                                const std::function<void(nlohmann::json&)>& mut) {
        nlohmann::json m = base_meta;
        mut(m);
        const std::string text = serialize_meta_converged(std::move(m));
        const auto p = tmp.path / ("vision_bad_meta_" + std::string(tag) + ".warp");
        rewrite_warp_replacing_section(base_warp, p, "meta",
                                       std::as_bytes(std::span<const char>(text)));
        const VerifyReport rep = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(rep.valid) << tag;
        ASSERT_FALSE(rep.errors.empty()) << tag;
        EXPECT_NE(rep.errors[0].find(expected_substr), std::string::npos)
            << tag << ": " << rep.errors[0];
    };

    run_bad_vis_meta("caps_false", "capabilities.vision",
                     [](nlohmann::json& m) { m["capabilities"]["vision"] = false; });
    run_bad_vis_meta("missing_image_mod", "modalities must include 'image'",
                     [](nlohmann::json& m) { m["modalities"] = nlohmann::json::array({"text"}); });
    run_bad_vis_meta("bad_max_layer", "max_layer_bytes",
                     [](nlohmann::json& m) { m["vision_config"]["max_layer_bytes"] = 256ULL; });
    run_bad_vis_meta("unfused_projs", "fused_projections must be true",
                     [](nlohmann::json& m) { m["vision_config"]["fused_projections"] = false; });
}

void write_synthetic_gemma4_unified_warp_fixture(const std::filesystem::path& path) {
    constexpr uint64_t kPatchSize = 4U;
    constexpr uint64_t kPoolKernel = 2U;
    constexpr uint64_t kPatchDim = 3U * (kPatchSize * kPoolKernel) * (kPatchSize * kPoolKernel);
    constexpr uint64_t kMmEmbedDim = 64U;
    constexpr uint64_t kPosEmbSize = 32U;
    constexpr uint64_t kTextHidden = 128U;
    constexpr uint64_t kAudioEmbedDim = 64U;

    std::vector<SyntheticTensor> tensors = build_synthetic_gemma4_tensors();
    tensors.push_back(
        make_bf16_tensor("model.vision_embedder.patch_ln1.weight", {kPatchDim}, 700U));
    tensors.push_back(make_bf16_tensor("model.vision_embedder.patch_ln1.bias", {kPatchDim}, 701U));
    tensors.push_back(make_bf16_tensor("model.vision_embedder.patch_dense.weight",
                                       {kMmEmbedDim, kPatchDim}, 702U));
    tensors.push_back(
        make_bf16_tensor("model.vision_embedder.patch_dense.bias", {kMmEmbedDim}, 703U));
    tensors.push_back(
        make_bf16_tensor("model.vision_embedder.patch_ln2.weight", {kMmEmbedDim}, 704U));
    tensors.push_back(
        make_bf16_tensor("model.vision_embedder.patch_ln2.bias", {kMmEmbedDim}, 705U));
    tensors.push_back(make_bf16_tensor("model.vision_embedder.pos_embedding",
                                       {kPosEmbSize, 2U, kMmEmbedDim}, 706U));
    tensors.push_back(
        make_bf16_tensor("model.vision_embedder.pos_norm.weight", {kMmEmbedDim}, 707U));
    tensors.push_back(make_bf16_tensor("model.vision_embedder.pos_norm.bias", {kMmEmbedDim}, 708U));
    tensors.push_back(make_bf16_tensor("model.embed_vision.embedding_projection.weight",
                                       {kTextHidden, kMmEmbedDim}, 709U));
    tensors.push_back(make_bf16_tensor("model.embed_audio.embedding_projection.weight",
                                       {kTextHidden, kAudioEmbedDim}, 710U));

    const auto ckpt_dir = path.parent_path() / "gemma4_unified_verify_ckpt";
    write_synthetic_gemma4_checkpoint(ckpt_dir, tensors, false);
    {
        std::ifstream cfg_in(ckpt_dir / "config.json");
        nlohmann::json cfg = nlohmann::json::parse(cfg_in);
        cfg["boi_token_id"] = 255999;
        cfg["image_token_id"] = 258880;
        cfg["eoi_token_id"] = 258882;
        cfg["boa_token_id"] = 256000;
        cfg["audio_token_id"] = 258881;
        cfg["eoa_token_index"] = 258883;
        cfg["vision_config"] = {
            {"model_type", "gemma4_unified_vision"},
            {"patch_size", kPatchSize},
            {"pooling_kernel_size", kPoolKernel},
            {"mm_embed_dim", kMmEmbedDim},
            {"mm_posemb_size", kPosEmbSize},
            {"output_proj_dims", kTextHidden},
            {"rms_norm_eps", 1.0e-6},
        };
        cfg["audio_config"] = {
            {"model_type", "gemma4_unified_audio"},
            {"audio_embed_dim", kAudioEmbedDim},
            {"rms_norm_eps", 1.0e-6},
        };
        write_text_file(ckpt_dir / "config.json", cfg.dump(2));
    }
    const nlohmann::json proc_cfg{
        {"audio_seq_length", 100},
        {"image_processor", {{"max_soft_tokens", 16}}},
        {"feature_extractor",
         {
             {"audio_samples_per_token", kAudioEmbedDim},
             {"sampling_rate", 16000},
         }},
    };
    write_text_file(ckpt_dir / "processor_config.json", proc_cfg.dump(2));

    ConvertOptions opts;
    opts.input_dir = ckpt_dir;
    opts.output_path = path;
    opts.num_threads = 2U;
    const auto conv = convert_hf_to_warp(opts);
    ASSERT_TRUE(conv.ok()) << conv.error;
}

TEST(WarpVerifyGemma4UnifiedTest, AuditsAlignmentSha256NonFiniteBf16TensorsMetaAndMutualExclusion) {
    ScopedTempDir tmp(std::filesystem::current_path());

    const auto base_warp = tmp.path / "gemma4_unified_valid.warp";
    write_synthetic_gemma4_unified_warp_fixture(base_warp);
    ASSERT_TRUE(verify_warp_file(base_warp, VerifyOptions{.quick = true}).valid);
    ASSERT_TRUE(verify_warp_file(base_warp, VerifyOptions{.quick = false}).valid);

    auto wf_res = WarpFile::open(base_warp);
    ASSERT_TRUE(wf_res.ok()) << wf_res.error;
    const WarpFile& wf = *wf_res.value;
    const SectionEntry* uni_sec = wf.find_section(kSectionGemma4Unified);
    ASSERT_NE(uni_sec, nullptr);
    EXPECT_EQ(uni_sec->alignment, kWarpAlign4K);
    auto orig_uni_res = wf.read_section_bytes(kSectionGemma4Unified);
    ASSERT_TRUE(orig_uni_res.ok()) << orig_uni_res.error;
    auto idx_res = wf.load_tensor_index();
    ASSERT_TRUE(idx_res.ok()) << idx_res.error;

    // 1. Red control: corrupted gemma4_unified payload bit-flip -> passes open & quick, FAILS full
    //    SHA-256.
    {
        const auto p = tmp.path / "unified_tampered_sha.warp";
        std::filesystem::copy_file(base_warp, p);
        std::fstream f(p, std::ios::in | std::ios::out | std::ios::binary);
        ASSERT_TRUE(f.is_open());
        f.seekg(static_cast<std::streamoff>(uni_sec->offset));
        char b = 0;
        f.read(&b, 1);
        b ^= 0x01;
        f.seekp(static_cast<std::streamoff>(uni_sec->offset));
        f.write(&b, 1);
        f.close();

        EXPECT_TRUE(WarpFile::open(p).ok());
        EXPECT_TRUE(verify_warp_file(p, VerifyOptions{.quick = true}).valid);
        const VerifyReport full = verify_warp_file(p, VerifyOptions{.quick = false});
        EXPECT_FALSE(full.valid);
        ASSERT_FALSE(full.errors.empty());
        EXPECT_NE(full.errors[0].find("SHA-256 mismatch"), std::string::npos) << full.errors[0];
    }

    // 2. Red control: injected NaN and +Inf BF16 inside gemma4_unified (with valid recomputed
    //    SHA-256) -> passes quick, FAILS full non-finite BF16 audit!
    const WarpTensorDesc* aud_proj =
        idx_res.value->find("model.embed_audio.embedding_projection.weight");
    ASSERT_NE(aud_proj, nullptr);
    for (const uint16_t bad_bf16 : {uint16_t{0x7FC0U}, uint16_t{0x7F80U}}) {
        std::vector<std::byte> bad_uni = *orig_uni_res.value;
        std::memcpy(bad_uni.data() + aud_proj->data_offset, &bad_bf16, sizeof(bad_bf16));
        const auto p = tmp.path / ("unified_nonfinite_" + std::to_string(bad_bf16) + ".warp");
        rewrite_warp_replacing_section(base_warp, p, kSectionGemma4Unified, bad_uni);

        EXPECT_TRUE(verify_warp_file(p, VerifyOptions{.quick = true}).valid);
        const VerifyReport full = verify_warp_file(p, VerifyOptions{.quick = false});
        EXPECT_FALSE(full.valid);
        ASSERT_FALSE(full.errors.empty());
        EXPECT_NE(full.errors[0].find("non-finite BF16"), std::string::npos) << full.errors[0];
        EXPECT_NE(full.errors[0].find("embed_audio.embedding_projection.weight"), std::string::npos)
            << full.errors[0];
    }

    // 3. Red control: wrong ALIGN_2M alignment on gemma4_unified -> rejected.
    {
        const auto p = tmp.path / "unified_align2m.warp";
        auto w = WarpWriter::create(p, WarpArchId::GEMMA4_UNIFIED);
        ASSERT_TRUE(w.ok()) << w.error;
        const std::vector<std::byte> payload(kWarpAlign4K, std::byte{0x00});
        ASSERT_TRUE(w.value->write_section(kSectionGemma4Unified, kWarpAlign2M, payload).ok());
        ASSERT_TRUE(w.value->finalize().ok());
        const VerifyReport rep = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(rep.valid);
        ASSERT_FALSE(rep.errors.empty());
        EXPECT_NE(rep.errors[0].find("ALIGN_4K"), std::string::npos) << rep.errors[0];
    }

    // 4. Red control: missing tensor and wrong shape in tensors.index for gemma4_unified.
    auto idx_text = wf.read_section_text("tensors.index");
    ASSERT_TRUE(idx_text.ok()) << idx_text.error;
    const nlohmann::json base_idx = nlohmann::json::parse(*idx_text.value);
    {
        nlohmann::json mutated = base_idx;
        filter_index_tensors_out(mutated, "name", "model.embed_audio.embedding_projection.weight");
        const std::string text = mutated.dump(2) + "\n";
        const auto p = tmp.path / "unified_missing_tensor.warp";
        rewrite_warp_replacing_section(base_warp, p, "tensors.index",
                                       std::as_bytes(std::span<const char>(text)));
        const VerifyReport rep = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(rep.valid);
        ASSERT_FALSE(rep.errors.empty());
        EXPECT_NE(rep.errors[0].find("exactly 11 tensors"), std::string::npos) << rep.errors[0];
    }
    {
        nlohmann::json mutated = base_idx;
        for (nlohmann::json& t : mutated["tensors"]) {
            if (t.at("name").get<std::string>() == "model.vision_embedder.pos_embedding") {
                t["shape"] = nlohmann::json::array({2U, 32U, 64U});
                break;
            }
        }
        const std::string text = mutated.dump(2) + "\n";
        const auto p = tmp.path / "unified_bad_shape.warp";
        rewrite_warp_replacing_section(base_warp, p, "tensors.index",
                                       std::as_bytes(std::span<const char>(text)));
        const VerifyReport rep = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(rep.valid);
        ASSERT_FALSE(rep.errors.empty());
        EXPECT_NE(rep.errors[0].find("inconsistent shape"), std::string::npos) << rep.errors[0];
    }

    // 5. Red control: file containing BOTH 'gemma4_unified' (4K) and 'vision' (2M) -> rejected!
    {
        const auto p = tmp.path / "both_unified_and_vision.warp";
        auto w = WarpWriter::create(p, WarpArchId::GEMMA4_UNIFIED);
        ASSERT_TRUE(w.ok()) << w.error;
        for (const SectionEntry& sec : wf.sections()) {
            const std::string_view name = section_entry_name(sec);
            auto bytes = wf.read_section_bytes(name);
            ASSERT_TRUE(bytes.ok()) << bytes.error;
            ASSERT_TRUE(w.value->write_section(name, sec.alignment, *bytes.value).ok());
        }
        const std::vector<std::byte> dummy_vis(kWarpAlign4K, std::byte{0x00});
        ASSERT_TRUE(w.value->write_section(kSectionVision, kWarpAlign2M, dummy_vis).ok());
        ASSERT_TRUE(w.value->finalize().ok());

        const VerifyReport rep = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(rep.valid);
        bool saw_both_err = false;
        for (const std::string& e : rep.errors) {
            if (e.find("cannot contain both 'vision' and 'gemma4_unified'") != std::string::npos) {
                saw_both_err = true;
            }
        }
        EXPECT_TRUE(saw_both_err) << verify_report_to_text(rep);
    }

    // 6. Red controls on meta fields for gemma4_unified.
    auto meta_text = wf.read_section_text("meta");
    ASSERT_TRUE(meta_text.ok()) << meta_text.error;
    const nlohmann::json base_meta = nlohmann::json::parse(*meta_text.value);
    auto run_bad_uni_meta = [&](std::string_view tag, std::string_view expected_substr,
                                const std::function<void(nlohmann::json&)>& mut) {
        nlohmann::json m = base_meta;
        mut(m);
        const std::string text = serialize_meta_converged(std::move(m));
        const auto p = tmp.path / ("unified_bad_meta_" + std::string(tag) + ".warp");
        rewrite_warp_replacing_section(base_warp, p, "meta",
                                       std::as_bytes(std::span<const char>(text)));
        const VerifyReport rep = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(rep.valid) << tag;
        ASSERT_FALSE(rep.errors.empty()) << tag;
        EXPECT_NE(rep.errors[0].find(expected_substr), std::string::npos)
            << tag << ": " << rep.errors[0];
    };

    run_bad_uni_meta("caps_vision_false", "capabilities.vision",
                     [](nlohmann::json& m) { m["capabilities"]["vision"] = false; });
    run_bad_uni_meta("caps_audio_false", "capabilities.audio",
                     [](nlohmann::json& m) { m["capabilities"]["audio"] = false; });
    run_bad_uni_meta(
        "missing_audio_modality", "modalities must include 'audio'",
        [](nlohmann::json& m) { m["modalities"] = nlohmann::json::array({"text", "image"}); });
    run_bad_uni_meta("missing_audio_config", "audio_config",
                     [](nlohmann::json& m) { m.erase("audio_config"); });
    run_bad_uni_meta("bad_ln_eps", "layer_norm_eps",
                     [](nlohmann::json& m) { m["vision_config"]["layer_norm_eps"] = 0.0; });
    run_bad_uni_meta("samples_dim_mismatch", "audio_samples_per_token",
                     [](nlohmann::json& m) { m["audio_config"]["audio_samples_per_token"] = 128; });
    run_bad_uni_meta("footprint_mismatch", "footprint size mismatch", [](nlohmann::json& m) {
        const std::string key(kSectionGemma4Unified);
        m["footprint"][key] = m["footprint"][key].get<uint64_t>() + 1ULL;
    });
}

TEST(WarpVerifyEmbeddingGemma2AudioTest, AuditsAudioClampsNonFiniteAlignShaCoverageAndExclusions) {
    ScopedTempDir tmp(std::filesystem::current_path());

    const auto ckpt_dir = tmp.path / "embg2_verify_ckpt";
    const std::vector<SyntheticTensor> tensors = build_synthetic_embedding_gemma2_tensors("");
    write_synthetic_embedding_gemma2_checkpoint(ckpt_dir, tensors);

    const auto base_warp = tmp.path / "embg2_valid.warp";
    {
        ConvertOptions opts;
        opts.input_dir = ckpt_dir;
        opts.output_path = base_warp;
        opts.embedding_precision = EmbeddingPrecision::MXFP8;
        opts.num_threads = 2U;
        const auto conv = convert_hf_to_warp(opts);
        ASSERT_TRUE(conv.ok()) << conv.error;
    }

    ASSERT_TRUE(verify_warp_file(base_warp, VerifyOptions{.quick = true}).valid);
    ASSERT_TRUE(verify_warp_file(base_warp, VerifyOptions{.quick = false}).valid);

    auto wf_res = WarpFile::open(base_warp);
    ASSERT_TRUE(wf_res.ok()) << wf_res.error;
    const WarpFile& wf = *wf_res.value;
    const SectionEntry* aud_sec = wf.find_section(kSectionAudio);
    ASSERT_NE(aud_sec, nullptr);
    EXPECT_EQ(aud_sec->alignment, kWarpAlign2M);
    auto orig_aud_res = wf.read_section_bytes(kSectionAudio);
    ASSERT_TRUE(orig_aud_res.ok()) << orig_aud_res.error;
    auto idx_res = wf.load_tensor_index();
    ASSERT_TRUE(idx_res.ok()) << idx_res.error;

    // 1. Red control: audio payload bit-flip -> passes quick, FAILS full SHA-256.
    {
        const auto p = tmp.path / "audio_tampered_sha.warp";
        std::filesystem::copy_file(base_warp, p);
        std::fstream f(p, std::ios::in | std::ios::out | std::ios::binary);
        ASSERT_TRUE(f.is_open());
        f.seekg(static_cast<std::streamoff>(aud_sec->offset));
        char b = 0;
        f.read(&b, 1);
        b ^= 0x01;
        f.seekp(static_cast<std::streamoff>(aud_sec->offset));
        f.write(&b, 1);
        f.close();

        EXPECT_TRUE(verify_warp_file(p, VerifyOptions{.quick = true}).valid);
        const VerifyReport full = verify_warp_file(p, VerifyOptions{.quick = false});
        EXPECT_FALSE(full.valid);
        ASSERT_FALSE(full.errors.empty());
        EXPECT_NE(full.errors[0].find("SHA-256 mismatch"), std::string::npos) << full.errors[0];
    }

    // 2. Red control: inverted clamp pair (input_min > input_max AND output_min > output_max)
    //    with valid recomputed SHA-256 -> FAILS full clamp audit!
    for (const std::string_view min_name : {
             "model.audio_tower.layers.0.self_attn.q_proj.input_min",
             "model.audio_tower.layers.1.feed_forward2.ffw_layer_2.output_min",
         }) {
        const WarpTensorDesc* d = idx_res.value->find(min_name);
        ASSERT_NE(d, nullptr) << min_name;
        std::vector<std::byte> bad_aud = *orig_aud_res.value;
        const uint16_t too_big = f32_to_bf16(50.0F);
        std::memcpy(bad_aud.data() + d->data_offset, &too_big, sizeof(too_big));
        const auto p = tmp.path / ("audio_bad_clamp_" + std::to_string(d->data_offset) + ".warp");
        rewrite_warp_replacing_section(base_warp, p, kSectionAudio, bad_aud);

        EXPECT_TRUE(verify_warp_file(p, VerifyOptions{.quick = true}).valid);
        const VerifyReport full = verify_warp_file(p, VerifyOptions{.quick = false});
        EXPECT_FALSE(full.valid);
        ASSERT_FALSE(full.errors.empty());
        EXPECT_NE(full.errors[0].find("audio clamp"), std::string::npos) << full.errors[0];
    }

    // 3. Red control: non-finite BF16 (NaN / +Inf) in audio with recomputed SHA-256 -> FAILS full.
    const WarpTensorDesc* out_bias = idx_res.value->find("model.audio_tower.output_proj.bias");
    ASSERT_NE(out_bias, nullptr);
    for (const uint16_t bad_bf16 : {uint16_t{0x7FC0U}, uint16_t{0x7F80U}}) {
        std::vector<std::byte> bad_aud = *orig_aud_res.value;
        std::memcpy(bad_aud.data() + out_bias->data_offset, &bad_bf16, sizeof(bad_bf16));
        const auto p = tmp.path / ("audio_nonfinite_" + std::to_string(bad_bf16) + ".warp");
        rewrite_warp_replacing_section(base_warp, p, kSectionAudio, bad_aud);

        const VerifyReport full = verify_warp_file(p, VerifyOptions{.quick = false});
        EXPECT_FALSE(full.valid);
        ASSERT_FALSE(full.errors.empty());
        EXPECT_NE(full.errors[0].find("non-finite BF16"), std::string::npos) << full.errors[0];
    }

    // 4. Red control: wrong audio section alignment (ALIGN_4K instead of ALIGN_2M) -> rejected.
    {
        const auto p = tmp.path / "audio_align4k.warp";
        auto w = WarpWriter::create(p, WarpArchId::EMBEDDING_GEMMA2);
        ASSERT_TRUE(w.ok()) << w.error;
        const std::vector<std::byte> dummy_aud(kWarpAlign4K, std::byte{0x00});
        ASSERT_TRUE(w.value->write_section(kSectionAudio, kWarpAlign4K, dummy_aud).ok());
        ASSERT_TRUE(w.value->finalize().ok());

        const VerifyReport rep = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(rep.valid);
        bool saw_align = false;
        for (const std::string& e : rep.errors) {
            if (e.find("audio section must use ALIGN_2M") != std::string::npos) {
                saw_align = true;
            }
        }
        EXPECT_TRUE(saw_align) << verify_report_to_text(rep);
    }

    // 5. Red control: missing audio tensor in tensors.index -> rejected.
    {
        auto idx_text = wf.read_section_text("tensors.index");
        ASSERT_TRUE(idx_text.ok()) << idx_text.error;
        nlohmann::json mutated = nlohmann::json::parse(*idx_text.value);
        filter_index_tensors_out(mutated, "name", "model.embed_audio.embedding_projection.weight");
        const std::string text = mutated.dump(2) + "\n";
        const auto p = tmp.path / "audio_missing_tensor.warp";
        rewrite_warp_replacing_section(base_warp, p, "tensors.index",
                                       std::as_bytes(std::span<const char>(text)));
        const VerifyReport rep = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(rep.valid);
        bool saw_missing = false;
        for (const std::string& e : rep.errors) {
            if (e.find("embed_audio.embedding_projection.weight") != std::string::npos ||
                e.find("tensor count") != std::string::npos) {
                saw_missing = true;
            }
        }
        EXPECT_TRUE(saw_missing) << verify_report_to_text(rep);
    }

    // 6. Red control: mixing 'audio' and 'gemma4_unified' sections -> rejected.
    {
        const auto p = tmp.path / "audio_plus_unified.warp";
        auto w = WarpWriter::create(p, WarpArchId::EMBEDDING_GEMMA2);
        ASSERT_TRUE(w.ok()) << w.error;
        bool wrote_uni = false;
        const std::vector<std::byte> dummy_uni(kWarpAlign4K, std::byte{0x00});
        for (const SectionEntry& sec : wf.sections()) {
            if (!wrote_uni && sec.alignment == kWarpAlign2M) {
                ASSERT_TRUE(
                    w.value->write_section(kSectionGemma4Unified, kWarpAlign4K, dummy_uni).ok());
                wrote_uni = true;
            }
            const std::string_view name = section_entry_name(sec);
            auto bytes = wf.read_section_bytes(name);
            ASSERT_TRUE(bytes.ok()) << bytes.error;
            ASSERT_TRUE(w.value->write_section(name, sec.alignment, *bytes.value).ok());
        }
        ASSERT_TRUE(wrote_uni);
        ASSERT_TRUE(w.value->finalize().ok());

        const VerifyReport rep = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(rep.valid);
        bool saw_mix = false;
        for (const std::string& e : rep.errors) {
            if (e.find("cannot contain both") != std::string::npos) {
                saw_mix = true;
            }
        }
        EXPECT_TRUE(saw_mix) << verify_report_to_text(rep);
    }

    // 7. Red control: non-finite BF16 (NaN / +Inf) in dense (embedding_projection.weight) and
    //    embeddings (embed_tokens.weight) with valid recomputed SHA-256 -> passes quick, FAILS full.
    {
        struct SectionTensorTarget {
            std::string_view section;
            std::string_view tensor_name;
        };
        const std::array<SectionTensorTarget, 2U> targets{{
            {"dense", "model.language_model.embedding_projection.weight"},
            {"embeddings", "model.language_model.embed_tokens.weight"},
        }};
        for (const SectionTensorTarget& t : targets) {
            const WarpTensorDesc* desc = idx_res.value->find(t.tensor_name);
            ASSERT_NE(desc, nullptr) << t.tensor_name;
            ASSERT_EQ(desc->section, t.section);
            auto orig_sec = wf.read_section_bytes(t.section);
            ASSERT_TRUE(orig_sec.ok()) << orig_sec.error;

            for (const uint16_t bad_bf16 : {uint16_t{0x7FC0U}, uint16_t{0x7F80U}}) {
                std::vector<std::byte> mutated = *orig_sec.value;
                std::memcpy(mutated.data() + desc->data_offset, &bad_bf16, sizeof(bad_bf16));
                const auto p = tmp.path / (std::string(t.section) + "_nonfinite_" +
                                           std::to_string(bad_bf16) + ".warp");
                rewrite_warp_replacing_section(base_warp, p, t.section, mutated);

                EXPECT_TRUE(verify_warp_file(p, VerifyOptions{.quick = true}).valid);
                const VerifyReport full = verify_warp_file(p, VerifyOptions{.quick = false});
                EXPECT_FALSE(full.valid) << t.tensor_name << " bits=0x" << std::hex << bad_bf16;
                bool saw_nonfinite = false;
                for (const std::string& e : full.errors) {
                    if (e.find("non-finite BF16") != std::string::npos &&
                        e.find(t.tensor_name) != std::string::npos) {
                        saw_nonfinite = true;
                    }
                }
                EXPECT_TRUE(saw_nonfinite) << verify_report_to_text(full);
            }
        }
    }

    // 8. Red control: EMBEDDING_GEMMA2 missing or misaligned (ALIGN_4K) embeddings/dense -> rejected.
    {
        const auto p = tmp.path / "embg2_align4k_sections.warp";
        auto w = WarpWriter::create(p, WarpArchId::EMBEDDING_GEMMA2);
        ASSERT_TRUE(w.ok()) << w.error;
        const std::vector<std::byte> dummy(kWarpAlign4K, std::byte{0x00});
        ASSERT_TRUE(w.value->write_section("embeddings", kWarpAlign4K, dummy).ok());
        ASSERT_TRUE(w.value->finalize().ok());

        const VerifyReport rep = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(rep.valid);
        bool saw_emb_align = false;
        bool saw_missing_dense = false;
        for (const std::string& e : rep.errors) {
            if (e.find("embedding_gemma2 'embeddings' section must use ALIGN_2M") !=
                std::string::npos) {
                saw_emb_align = true;
            }
            if (e.find("embedding_gemma2 file is missing required 'dense' section") !=
                std::string::npos) {
                saw_missing_dense = true;
            }
        }
        EXPECT_TRUE(saw_emb_align) << verify_report_to_text(rep);
        EXPECT_TRUE(saw_missing_dense) << verify_report_to_text(rep);
    }
}

TEST(WarpVerifyQwen4PleTest, PositiveAndNegativePleScalePaddingTruncationAndTiktokenAudits) {
    ScopedTempDir tmp(std::filesystem::current_path());

    // Build a minimal valid QWEN4EXP .warp with tiktoken.model, NVFP4_PLANES experts,
    // MXFP8 dense tensor, and locked PagePacked56Per4K PLE section.
    auto build_qwen4_ple_warp = [&](const std::filesystem::path& out_path, uint64_t row_count,
                                    std::string_view tokenizer_format) {
        const auto moe_layout_res = compute_moe_blob_layout(MoeBlobLayoutSpec{
            .codec = WarpCodec::NVFP4_PLANES,
            .activation = MoeActivation::SwiGlu,
            .router_policy = MoeRouterPolicy::SoftmaxTopK,
            .num_layers = 2U,
            .num_experts = 2U,
            .top_k = 1U,
            .hidden_size = 256U,
            .intermediate_size = 256U,
            .norm_topk_prob = true,
        });
        ASSERT_TRUE(moe_layout_res.ok());
        const MoeExpertBlobLayout& moe_layout = *moe_layout_res.value;
        ASSERT_EQ(moe_layout.tail_pad_bytes, 0ULL);
        const std::string layout_text = serialize_moe_layout_json(moe_layout);

        const auto prof_res = make_uniform_moe_profile(2U, 2U);
        ASSERT_TRUE(prof_res.ok());
        const auto prof_bytes = serialize_moe_prof(*prof_res.value);
        ASSERT_TRUE(prof_bytes.ok());

        const std::vector<float> exp_scales(
            static_cast<size_t>(moe_layout.num_layers * moe_layout.num_experts *
                                kWarpMoeNvfp4GlobalScalesPerExpert),
            0.05F);
        std::vector<std::byte> exp_payload(static_cast<size_t>(moe_layout.total_experts_bytes),
                                           std::byte{kWarpNvfp4ScaleUnit});

        // One valid MXFP8 dense tensor (128x128 -> 16384 codes + 512 scales).
        const uint64_t mxfp8_codes_sz = 128ULL * 128ULL;
        const uint64_t mxfp8_scales_sz = warp_mxfp8_scale_bytes(128ULL, 128ULL);
        std::vector<std::byte> dense_bytes(static_cast<size_t>(mxfp8_codes_sz + mxfp8_scales_sz),
                                           std::byte{0x00U});
        std::memset(dense_bytes.data() + mxfp8_codes_sz, kWarpMxfp8ScaleUnit,
                    static_cast<size_t>(mxfp8_scales_sz));
        std::vector<std::byte> emb_bytes(16ULL * 128ULL * 2ULL, std::byte{0x00U});

        // Build valid IQ4_NL_ROW PagePacked56Per4K PLE payload.
        std::vector<float> ple_src(static_cast<size_t>(row_count * ple::kPleRowDim), 0.25F);
        std::vector<uint8_t> ple_rows(static_cast<size_t>(row_count * ple::kPleRowBytes), 0U);
        ASSERT_TRUE(quantize_iq4_nl_rows(std::as_bytes(std::span<const float>(ple_src)), DType::F32,
                                         row_count, ple::kPleRowDim, ple_rows)
                        .ok());

        const uint64_t ple_sec_bytes = ple::compute_ple_section_bytes(row_count);
        std::vector<std::byte> ple_payload(static_cast<size_t>(ple_sec_bytes), std::byte{0});
        for (uint64_t r = 0ULL; r < row_count; ++r) {
            const ple::PleDiskReadSpan span = ple::compute_ple_disk_read_span(0ULL, r);
            std::memcpy(ple_payload.data() + span.aligned_offset + span.intra_offset,
                        ple_rows.data() + (r * ple::kPleRowBytes), ple::kPleRowBytes);
        }

        WarpTensorIndex idx;
        idx.schema_version = 1U;
        WarpTensorDesc emb;
        emb.name = "model.language_model.embed_tokens.weight";
        emb.section = "embeddings";
        emb.codec = WarpCodec::BF16;
        emb.shape = {16ULL, 128ULL};
        emb.data_offset = 0ULL;
        emb.data_size = emb_bytes.size();

        WarpTensorDesc lin;
        lin.name = "model.language_model.lm_head.weight";
        lin.section = "dense";
        lin.codec = WarpCodec::MXFP8;
        lin.shape = {128ULL, 128ULL};
        lin.data_offset = 0ULL;
        lin.data_size = mxfp8_codes_sz;
        lin.scales_offset = mxfp8_codes_sz;
        lin.scales_size = mxfp8_scales_sz;
        lin.scales_dtype = std::string(kWarpMxfp8ScalesDtype);
        lin.scale_layout = std::string(kWarpMxfp8ScaleLayout);
        lin.group_size = kWarpMxfp8GroupSize;
        idx.tensors = {emb, lin};

        const std::string idx_text = serialize_tensor_index(idx);
        const std::string tok_payload = "IQ== 0\nIg== 1\n"; // Non-JSON tiktoken payload!

        nlohmann::json meta_doc{
            {"schema_version", 1},
            {"model_id", "qwen4-verify-test"},
            {"arch", warp_arch_name(WarpArchId::QWEN4EXP)},
            {"embed_placement", "pinned_ram"},
            {"tokenizer_format", tokenizer_format},
            {"capabilities", {{"moe", true}, {"ple", true}, {"vision", false}, {"dflash", false}}},
            {"ple",
             {
                 {"ple_layer_ids", nlohmann::json::array({2})},
                 {"ple_embed_dim", 512},
                 {"ple_conv_kernel_size", 4},
                 {"ngram_size", 3},
                 {"heads_per_ngram", 2},
                 {"ngram_vocab_size_base", 32},
                 {"make_ngram_vocab_size_divisible_by", 16},
                 {"seed", 1234},
                 {"eos_token_id", 127},
                 {"ple_layout", kWarpPleDiskLayout},
                 {"row_count", row_count},
                 {"row_dim", ple::kPleRowDim},
                 {"codec", "IQ4_NL_ROW"},
                 {"iq4_nl_scale_method", kWarpPleScaleMethod},
             }},
            {"footprint",
             {
                 {"meta", 0ULL},
                 {"tokenizer", tok_payload.size()},
                 {"tensors.index", idx_text.size()},
                 {std::string(kSectionExpertsLayout), layout_text.size()},
                 {std::string(kSectionExpertsScales), exp_scales.size() * sizeof(float)},
                 {std::string(kSectionExpertsProf), prof_bytes.value->size()},
                 {"embeddings", emb_bytes.size()},
                 {"dense", dense_bytes.size()},
                 {std::string(kSectionExperts), exp_payload.size()},
                 {std::string(kSectionPle), ple_payload.size()},
             }},
        };
        std::string meta_text;
        uint64_t meta_sz = 0ULL;
        for (int iter = 0; iter < 8; ++iter) {
            meta_doc["footprint"]["meta"] = meta_sz;
            meta_text = meta_doc.dump(2) + "\n";
            if (meta_text.size() == meta_sz) {
                break;
            }
            meta_sz = meta_text.size();
        }
        ASSERT_EQ(meta_text.size(), meta_sz);

        auto w = WarpWriter::create(out_path, WarpArchId::QWEN4EXP);
        ASSERT_TRUE(w.ok()) << w.error;
        ASSERT_TRUE(w.value
                        ->write_section("meta", kWarpAlign4K,
                                        std::as_bytes(std::span<const char>(meta_text)))
                        .ok());
        ASSERT_TRUE(w.value
                        ->write_section("tokenizer", kWarpAlign4K,
                                        std::as_bytes(std::span<const char>(tok_payload)))
                        .ok());
        ASSERT_TRUE(w.value
                        ->write_section("tensors.index", kWarpAlign4K,
                                        std::as_bytes(std::span<const char>(idx_text)))
                        .ok());
        ASSERT_TRUE(w.value
                        ->write_section(kSectionExpertsLayout, kWarpAlign4K,
                                        std::as_bytes(std::span<const char>(layout_text)))
                        .ok());
        ASSERT_TRUE(w.value
                        ->write_section(kSectionExpertsScales, kWarpAlign4K,
                                        std::as_bytes(std::span<const float>(exp_scales)))
                        .ok());
        ASSERT_TRUE(
            w.value->write_section(kSectionExpertsProf, kWarpAlign4K, *prof_bytes.value).ok());
        ASSERT_TRUE(w.value->write_section("embeddings", kWarpAlign2M, emb_bytes).ok());
        ASSERT_TRUE(w.value->write_section("dense", kWarpAlign2M, dense_bytes).ok());
        ASSERT_TRUE(w.value->write_section(kSectionExperts, kWarpAlign2M, exp_payload).ok());
        ASSERT_TRUE(w.value->write_section(kSectionPle, kWarpAlign2M, ple_payload).ok());
        ASSERT_TRUE(w.value->finalize().ok());
    };

    const auto paged_base = tmp.path / "qwen4_ple_paged.warp";
    build_qwen4_ple_warp(paged_base, 130ULL, "tiktoken");

    ASSERT_TRUE(verify_warp_file(paged_base, VerifyOptions{.quick = true}).valid);
    ASSERT_TRUE(
        verify_warp_file(paged_base, VerifyOptions{.quick = false, .num_threads = 2U}).valid);

    // 1. Red control: NaN (0x7E00) and +/-Inf (0x7C00 / 0xFC00) FP16 scale in PagePacked56Per4K.
    {
        constexpr size_t kBadScaleOff =
            static_cast<size_t>(ple::kPlePageBytes + (5ULL * ple::kPleRowBytes) + 36ULL);
        auto wf_res = WarpFile::open(paged_base);
        ASSERT_TRUE(wf_res.ok());
        auto orig_ple = wf_res.value->read_section_bytes(kSectionPle);
        ASSERT_TRUE(orig_ple.ok());

        for (const uint16_t bad_bits : {uint16_t{0x7E00U}, uint16_t{0x7C00U}, uint16_t{0xFC00U}}) {
            std::vector<std::byte> mutated = *orig_ple.value;
            mutated[kBadScaleOff] = static_cast<std::byte>(bad_bits & 0xFFU);
            mutated[kBadScaleOff + 1U] = static_cast<std::byte>((bad_bits >> 8U) & 0xFFU);
            const auto p = tmp.path / std::format("ple_paged_bad_scale_{:04x}.warp", bad_bits);
            rewrite_warp_replacing_section(paged_base, p, kSectionPle, mutated);

            EXPECT_TRUE(verify_warp_file(p, VerifyOptions{.quick = true}).valid);
            const VerifyReport full = verify_warp_file(p, VerifyOptions{.quick = false});
            EXPECT_FALSE(full.valid);
            ASSERT_FALSE(full.errors.empty());
            EXPECT_NE(full.errors[0].find("non-finite IQ4_NL_ROW FP16 scale"), std::string::npos)
                << full.errors[0];
        }
    }

    // 2. Red control: truncated ple section (with updated footprint + valid SHA-256) -> FAILS quick & full.
    {
        auto wf_res = WarpFile::open(paged_base);
        ASSERT_TRUE(wf_res.ok());
        auto orig_ple = wf_res.value->read_section_bytes(kSectionPle);
        ASSERT_TRUE(orig_ple.ok());
        const auto truncated = std::span<const std::byte>(*orig_ple.value)
                                   .subspan(0U, orig_ple.value->size() - ple::kPlePageBytes);
        const auto p = tmp.path / "ple_truncated.warp";
        rewrite_warp_replacing_section(paged_base, p, kSectionPle, truncated);
        const VerifyReport rep = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(rep.valid);
        ASSERT_FALSE(rep.errors.empty());
        EXPECT_NE(rep.errors[0].find("compute_ple_section_bytes"), std::string::npos)
            << rep.errors[0];
    }

    // 3. Red control: non-zero byte in 64 B page tail (and partial last page tail) of PagePacked56Per4K.
    {
        auto wf_res = WarpFile::open(paged_base);
        ASSERT_TRUE(wf_res.ok());
        auto orig_ple = wf_res.value->read_section_bytes(kSectionPle);
        ASSERT_TRUE(orig_ple.ok());

        for (const size_t bad_off :
             {size_t{4032U + 13U}, size_t{(2U * 4096U) + (18U * 72U) + 5U}}) {
            std::vector<std::byte> mutated = *orig_ple.value;
            mutated[bad_off] = std::byte{0x01U};
            const auto p = tmp.path / std::format("ple_paged_tail_{}.warp", bad_off);
            rewrite_warp_replacing_section(paged_base, p, kSectionPle, mutated);

            EXPECT_TRUE(verify_warp_file(p, VerifyOptions{.quick = true}).valid);
            const VerifyReport full = verify_warp_file(p, VerifyOptions{.quick = false});
            EXPECT_FALSE(full.valid);
            ASSERT_FALSE(full.errors.empty());
            EXPECT_NE(full.errors[0].find("tail padding"), std::string::npos) << full.errors[0];
        }
    }

    // 4. Red control: UE8M0 == 0xFF in MXFP8 dense tensor -> FAILS full.
    {
        auto wf_res = WarpFile::open(paged_base);
        ASSERT_TRUE(wf_res.ok());
        auto orig_dense = wf_res.value->read_section_bytes("dense");
        ASSERT_TRUE(orig_dense.ok());
        std::vector<std::byte> mutated = *orig_dense.value;
        mutated[128U * 128U + 3U] = std::byte{0xFFU};
        const auto p = tmp.path / "qwen4_bad_ue8m0.warp";
        rewrite_warp_replacing_section(paged_base, p, "dense", mutated);
        const VerifyReport full = verify_warp_file(p, VerifyOptions{.quick = false});
        EXPECT_FALSE(full.valid);
        ASSERT_FALSE(full.errors.empty());
        EXPECT_NE(full.errors[0].find("0xFF"), std::string::npos) << full.errors[0];
    }

    // 5. Red control: invalid tokenizer_format -> FAILS quick & full.
    {
        const auto p = tmp.path / "qwen4_bad_tok_fmt.warp";
        build_qwen4_ple_warp(p, 64ULL, "bogus_tok");
        const VerifyReport rep = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(rep.valid);
        ASSERT_FALSE(rep.errors.empty());
        EXPECT_NE(rep.errors[0].find("tokenizer_format"), std::string::npos) << rep.errors[0];
    }

    // 6. Red control: UE4M3 == 0x7F and 0x80 in NVFP4_PLANES experts scale plane -> FAILS full.
    {
        auto wf_res = WarpFile::open(paged_base);
        ASSERT_TRUE(wf_res.ok());
        auto layout_text = wf_res.value->read_section_text(kSectionExpertsLayout);
        ASSERT_TRUE(layout_text.ok());
        auto layout_res = parse_moe_layout_json(*layout_text.value);
        ASSERT_TRUE(layout_res.ok());
        auto orig_exp = wf_res.value->read_section_bytes(kSectionExperts);
        ASSERT_TRUE(orig_exp.ok());

        for (const uint8_t bad_ue4m3 : {uint8_t{0x7FU}, uint8_t{0x80U}}) {
            std::vector<std::byte> mutated = *orig_exp.value;
            mutated[static_cast<size_t>(layout_res.value->planes.gate_scales_offset + 7ULL)] =
                static_cast<std::byte>(bad_ue4m3);
            const auto p = tmp.path / std::format("qwen4_bad_ue4m3_{:02x}.warp", bad_ue4m3);
            rewrite_warp_replacing_section(paged_base, p, kSectionExperts, mutated);
            const VerifyReport full = verify_warp_file(p, VerifyOptions{.quick = false});
            EXPECT_FALSE(full.valid) << std::hex << static_cast<unsigned>(bad_ue4m3);
            ASSERT_FALSE(full.errors.empty());
            EXPECT_NE(full.errors[0].find("UE4M3"), std::string::npos) << full.errors[0];
        }
    }

    // 7. Red control: experts.layout blob_stride_bytes % 4096 != 0 -> FAILS quick & full.
    {
        auto wf_res = WarpFile::open(paged_base);
        ASSERT_TRUE(wf_res.ok());
        auto layout_text = wf_res.value->read_section_text(kSectionExpertsLayout);
        ASSERT_TRUE(layout_text.ok());
        nlohmann::json bad_layout = nlohmann::json::parse(*layout_text.value);
        bad_layout["blob_stride_bytes"] = bad_layout["blob_stride_bytes"].get<uint64_t>() + 64ULL;
        const std::string bad_text = bad_layout.dump(2) + "\n";
        const auto p = tmp.path / "qwen4_bad_blob_stride.warp";
        rewrite_warp_replacing_section(paged_base, p, kSectionExpertsLayout,
                                       std::as_bytes(std::span<const char>(bad_text)));
        const VerifyReport quick = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(quick.valid);
        ASSERT_FALSE(quick.errors.empty());
        EXPECT_NE(quick.errors[0].find("4096"), std::string::npos) << quick.errors[0];
    }

    // 8. Red control: ple section aligned to 4 KiB instead of 2 MiB -> FAILS quick & full.
    {
        const auto p = tmp.path / "qwen4_ple_align_4k.warp";
        std::filesystem::copy_file(paged_base, p);
        patch_header_and_resign(p, [](WarpHeaderBlock& blk) {
            for (uint32_t i = 0U; i < blk.file_header.section_count; ++i) {
                if (section_entry_name(blk.sections[i]) == kSectionPle) {
                    blk.sections[i].alignment = kWarpAlign4K;
                }
            }
        });
        const VerifyReport quick = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(quick.valid);
    }

    // 9. Red control: mismatched ple_embed_dim, uint64 overflow, legacy packed_72b / absmax -> FAILS.
    {
        auto wf_res = WarpFile::open(paged_base);
        ASSERT_TRUE(wf_res.ok());
        auto orig_meta = wf_res.value->read_section_text("meta");
        ASSERT_TRUE(orig_meta.ok());
        const nlohmann::json base_meta = nlohmann::json::parse(*orig_meta.value);

        auto run_bad_ple_meta = [&](std::string_view tag, std::string_view expected_substr,
                                    const std::function<void(nlohmann::json&)>& mutate) {
            nlohmann::json mutated = base_meta;
            mutate(mutated["ple"]);
            std::string text;
            uint64_t meta_sz = 0ULL;
            for (int iter = 0; iter < 8; ++iter) {
                mutated["footprint"]["meta"] = meta_sz;
                text = mutated.dump(2) + "\n";
                if (text.size() == meta_sz) {
                    break;
                }
                meta_sz = text.size();
            }
            ASSERT_EQ(text.size(), meta_sz) << tag;
            const auto p = tmp.path / ("qwen4_ple_bad_" + std::string(tag) + ".warp");
            rewrite_warp_replacing_section(paged_base, p, "meta",
                                           std::as_bytes(std::span<const char>(text)));
            const VerifyReport quick = verify_warp_file(p, VerifyOptions{.quick = true});
            EXPECT_FALSE(quick.valid) << tag;
            ASSERT_FALSE(quick.errors.empty()) << tag;
            EXPECT_NE(quick.errors[0].find(expected_substr), std::string::npos)
                << tag << ": " << quick.errors[0];
            const VerifyReport full = verify_warp_file(p, VerifyOptions{.quick = false});
            EXPECT_FALSE(full.valid) << tag;
        };

        run_bad_ple_meta("embed_dim_mismatch", "ple_embed_dim",
                         [](nlohmann::json& ple) { ple["ple_embed_dim"] = 256ULL; });
        run_bad_ple_meta("embed_dim_overflow", "overflows", [](nlohmann::json& ple) {
            ple["ngram_size"] = std::numeric_limits<uint64_t>::max();
            ple["heads_per_ngram"] = 2ULL;
        });
        run_bad_ple_meta("legacy_packed_layout", "page_packed_56_per_4k",
                         [](nlohmann::json& ple) { ple["ple_layout"] = "packed_72b"; });
        run_bad_ple_meta("legacy_absmax_scale", "l2_refined",
                         [](nlohmann::json& ple) { ple["iq4_nl_scale_method"] = "absmax"; });
    }
}

TEST(WarpVerifyQwen4VisionTest, Valid333TensorQwenVitPassesAndTamperedVisionRedControlsFail) {
    ScopedTempDir tmp(std::filesystem::current_path());

    constexpr uint32_t kVisDepth = 27U;
    constexpr uint64_t kVisHidden = 16ULL;
    constexpr uint64_t kVisHeads = 4ULL;
    constexpr uint64_t kVisHeadDim = 4ULL;
    constexpr uint64_t kVisInter = 32ULL;
    constexpr uint64_t kOutHidden = 64ULL;
    constexpr uint64_t kPatchSize = 2ULL;
    constexpr uint64_t kMergeSize = 2ULL;
    constexpr uint64_t kTemporalPatch = 2ULL;
    constexpr uint64_t kNumPosEmb = 16ULL;
    constexpr uint64_t kMergedHidden = kVisHidden * kMergeSize * kMergeSize;

    // Build a minimal valid QWEN4EXP .warp with a full 27-block (333 BF16 tensor) qwen_vit
    // vision section.
    std::vector<std::byte> vision_bytes;
    WarpTensorIndex idx;
    idx.schema_version = 1U;

    std::vector<std::byte> emb_bytes(16ULL * kOutHidden * 2ULL, std::byte{0x00U});
    std::vector<std::byte> dense_bytes(kOutHidden * 2ULL, std::byte{0x00U});
    {
        WarpTensorDesc emb;
        emb.name = "model.language_model.embed_tokens.weight";
        emb.section = "embeddings";
        emb.codec = WarpCodec::BF16;
        emb.shape = {16ULL, kOutHidden};
        emb.data_offset = 0ULL;
        emb.data_size = emb_bytes.size();
        idx.tensors.push_back(std::move(emb));

        WarpTensorDesc dn;
        dn.name = "model.language_model.hyper_connection_mixer.hc_norm.weight";
        dn.section = "dense";
        dn.codec = WarpCodec::BF16;
        dn.shape = {kOutHidden};
        dn.data_offset = 0ULL;
        dn.data_size = dense_bytes.size();
        idx.tensors.push_back(std::move(dn));
    }

    auto append_vis_bf16 = [&](std::string name, std::vector<uint64_t> shape) -> uint64_t {
        uint64_t numel = 1ULL;
        for (const uint64_t d : shape) {
            numel *= d;
        }
        const uint64_t nbytes = numel * sizeof(uint16_t);
        const uint64_t off = round_up_u64(vision_bytes.size(), kWarpPlaneAlign);
        vision_bytes.resize(static_cast<size_t>(off + nbytes), std::byte{0x00U});
        // Fill finite non-zero BF16 1.0 (0x3F80) so sentinel anti-zeroing is active.
        for (uint64_t i = 0ULL; i < numel; ++i) {
            const size_t pos = static_cast<size_t>(off + (i * 2ULL));
            vision_bytes[pos] = std::byte{0x80U};
            vision_bytes[pos + 1U] = std::byte{0x3FU};
        }
        WarpTensorDesc d;
        d.name = std::move(name);
        d.section = std::string(kSectionVision);
        d.codec = WarpCodec::BF16;
        d.shape = std::move(shape);
        d.data_offset = off;
        d.data_size = nbytes;
        idx.tensors.push_back(std::move(d));
        return off;
    };

    const uint64_t patch_off =
        append_vis_bf16("model.visual.patch_embed.proj.weight",
                        {kVisHidden, 3ULL, kTemporalPatch, kPatchSize, kPatchSize});
    (void)append_vis_bf16("model.visual.patch_embed.proj.bias", {kVisHidden});
    (void)append_vis_bf16("model.visual.pos_embed.weight", {kNumPosEmb, kVisHidden});
    const uint64_t non_layer_bytes = round_up_u64(vision_bytes.size(), kWarpPlaneAlign);
    vision_bytes.resize(static_cast<size_t>(non_layer_bytes), std::byte{0x00U});

    std::vector<uint64_t> layer_offsets;
    std::vector<uint64_t> layer_sizes;
    uint64_t max_layer_bytes = 0ULL;
    for (uint32_t l = 0U; l < kVisDepth; ++l) {
        const uint64_t lo = vision_bytes.size();
        const std::string bp = std::format("model.visual.blocks.{}.", l);
        (void)append_vis_bf16(bp + "norm1.weight", {kVisHidden});
        (void)append_vis_bf16(bp + "norm1.bias", {kVisHidden});
        (void)append_vis_bf16(bp + "attn.qkv.weight", {3ULL * kVisHidden, kVisHidden});
        (void)append_vis_bf16(bp + "attn.qkv.bias", {3ULL * kVisHidden});
        (void)append_vis_bf16(bp + "attn.proj.weight", {kVisHidden, kVisHidden});
        (void)append_vis_bf16(bp + "attn.proj.bias", {kVisHidden});
        (void)append_vis_bf16(bp + "norm2.weight", {kVisHidden});
        (void)append_vis_bf16(bp + "norm2.bias", {kVisHidden});
        (void)append_vis_bf16(bp + "mlp.linear_fc1.weight", {kVisInter, kVisHidden});
        (void)append_vis_bf16(bp + "mlp.linear_fc1.bias", {kVisInter});
        (void)append_vis_bf16(bp + "mlp.linear_fc2.weight", {kVisHidden, kVisInter});
        (void)append_vis_bf16(bp + "mlp.linear_fc2.bias", {kVisHidden});
        const uint64_t hi = round_up_u64(vision_bytes.size(), kWarpPlaneAlign);
        vision_bytes.resize(static_cast<size_t>(hi), std::byte{0x00U});
        layer_offsets.push_back(lo);
        layer_sizes.push_back(hi - lo);
        max_layer_bytes = std::max(max_layer_bytes, hi - lo);
    }

    const uint64_t merger_offset = vision_bytes.size();
    (void)append_vis_bf16("model.visual.merger.norm.weight", {kVisHidden});
    (void)append_vis_bf16("model.visual.merger.norm.bias", {kVisHidden});
    (void)append_vis_bf16("model.visual.merger.linear_fc1.weight", {kMergedHidden, kMergedHidden});
    (void)append_vis_bf16("model.visual.merger.linear_fc1.bias", {kMergedHidden});
    (void)append_vis_bf16("model.visual.merger.linear_fc2.weight", {kOutHidden, kMergedHidden});
    (void)append_vis_bf16("model.visual.merger.linear_fc2.bias", {kOutHidden});
    const uint64_t merger_end = round_up_u64(vision_bytes.size(), kWarpPlaneAlign);
    vision_bytes.resize(static_cast<size_t>(merger_end), std::byte{0x00U});
    const uint64_t merger_bytes = merger_end - merger_offset;

    const std::string idx_text = serialize_tensor_index(idx);
    const std::string tok_payload = "IQ== 0\nIg== 1\n";

    nlohmann::json meta_doc{
        {"schema_version", 1},
        {"model_id", "qwen4-vit-verify-test"},
        {"arch", warp_arch_name(WarpArchId::QWEN4EXP)},
        {"embed_placement", "pinned_ram"},
        {"tokenizer_format", "tiktoken"},
        {"modalities", nlohmann::json::array({"text", "image"})},
        {"capabilities", {{"vision", true}, {"moe", false}, {"ple", false}}},
        {"vision_config",
         {
             {"vision_arch", "qwen_vit"},
             {"num_layers", kVisDepth},
             {"hidden_size", kVisHidden},
             {"num_heads", kVisHeads},
             {"head_dim", kVisHeadDim},
             {"intermediate_size", kVisInter},
             {"out_hidden_size", kOutHidden},
             {"patch_size", kPatchSize},
             {"spatial_merge_size", kMergeSize},
             {"temporal_patch_size", kTemporalPatch},
             {"num_position_embeddings", kNumPosEmb},
             {"rope_theta", 10000.0},
             {"shortest_edge", 65536ULL},
             {"longest_edge", 16777216ULL},
             {"vision_start_token_id", 248053U},
             {"vision_end_token_id", 248054U},
             {"image_token_id", 248056U},
             {"non_layer_bytes", non_layer_bytes},
             {"max_layer_bytes", max_layer_bytes},
             {"merger_offset", merger_offset},
             {"merger_bytes", merger_bytes},
             {"layer_offsets", layer_offsets},
             {"layer_sizes", layer_sizes},
             {"encoder_borrow_pages", 456U},
         }},
        {"footprint",
         {
             {"meta", 0ULL},
             {"tokenizer", tok_payload.size()},
             {"tensors.index", idx_text.size()},
             {"embeddings", emb_bytes.size()},
             {"dense", dense_bytes.size()},
             {std::string(kSectionVision), vision_bytes.size()},
         }},
    };

    auto finalize_meta = [](nlohmann::json doc) -> std::string {
        std::string text;
        uint64_t sz = 0ULL;
        for (int iter = 0; iter < 8; ++iter) {
            doc["footprint"]["meta"] = sz;
            text = doc.dump(2) + "\n";
            if (text.size() == sz) {
                break;
            }
            sz = text.size();
        }
        return text;
    };
    const std::string meta_text = finalize_meta(meta_doc);

    const auto base_path = tmp.path / "qwen4_vit_valid.warp";
    {
        auto w = WarpWriter::create(base_path, WarpArchId::QWEN4EXP);
        ASSERT_TRUE(w.ok()) << w.error;
        ASSERT_TRUE(w.value
                        ->write_section("meta", kWarpAlign4K,
                                        std::as_bytes(std::span<const char>(meta_text)))
                        .ok());
        ASSERT_TRUE(w.value
                        ->write_section("tokenizer", kWarpAlign4K,
                                        std::as_bytes(std::span<const char>(tok_payload)))
                        .ok());
        ASSERT_TRUE(w.value
                        ->write_section("tensors.index", kWarpAlign4K,
                                        std::as_bytes(std::span<const char>(idx_text)))
                        .ok());
        ASSERT_TRUE(w.value->write_section("embeddings", kWarpAlign2M, emb_bytes).ok());
        ASSERT_TRUE(w.value->write_section("dense", kWarpAlign2M, dense_bytes).ok());
        ASSERT_TRUE(w.value->write_section(kSectionVision, kWarpAlign2M, vision_bytes).ok());
        ASSERT_TRUE(w.value->finalize().ok());
    }

    // 1. Valid 333-tensor qwen_vit passes both quick and full verification.
    const VerifyReport quick_ok = verify_warp_file(base_path, VerifyOptions{.quick = true});
    ASSERT_TRUE(quick_ok.valid) << verify_report_to_text(quick_ok);
    const VerifyReport full_ok =
        verify_warp_file(base_path, VerifyOptions{.quick = false, .num_threads = 2U});
    ASSERT_TRUE(full_ok.valid) << verify_report_to_text(full_ok);

    // 2. Red control: tampered BF16 NaN (0x7FC0) inside vision tensor (with re-signed SHA-256)
    //    must fail --full verification deterministically!
    {
        std::vector<std::byte> mutated = vision_bytes;
        mutated[static_cast<size_t>(patch_off)] = std::byte{0xC0U};
        mutated[static_cast<size_t>(patch_off + 1ULL)] = std::byte{0x7FU};
        const auto p = tmp.path / "qwen4_vit_nan.warp";
        rewrite_warp_replacing_section(base_path, p, kSectionVision, mutated);
        EXPECT_TRUE(verify_warp_file(p, VerifyOptions{.quick = true}).valid);
        const VerifyReport full = verify_warp_file(p, VerifyOptions{.quick = false});
        EXPECT_FALSE(full.valid);
        ASSERT_FALSE(full.errors.empty());
        EXPECT_NE(full.errors[0].find("non-finite BF16"), std::string::npos) << full.errors[0];
    }

    // 3. Red control: raw byte tamper in vision section without re-signing fails SHA-256.
    {
        const auto p = tmp.path / "qwen4_vit_raw_tamper.warp";
        std::filesystem::copy_file(base_path, p);
        auto wf_res = WarpFile::open(p);
        ASSERT_TRUE(wf_res.ok());
        const SectionEntry* vis_sec = wf_res.value->find_section(kSectionVision);
        ASSERT_NE(vis_sec, nullptr);
        std::fstream fs(p, std::ios::in | std::ios::out | std::ios::binary);
        ASSERT_TRUE(fs.is_open());
        fs.seekp(static_cast<std::streamoff>(vis_sec->offset + patch_off));
        const char bad = 0x55;
        fs.write(&bad, 1);
        ASSERT_TRUE(fs.good());
        fs.close();

        const VerifyReport full = verify_warp_file(p, VerifyOptions{.quick = false});
        EXPECT_FALSE(full.valid);
        ASSERT_FALSE(full.errors.empty());
        EXPECT_NE(full.errors[0].find("SHA-256"), std::string::npos) << full.errors[0];
    }

    // 4. Red control: wrong vision_arch ("gemma4_vit") on QWEN4EXP fails quick & full.
    {
        nlohmann::json bad_meta = meta_doc;
        bad_meta["vision_config"]["vision_arch"] = "gemma4_vit";
        const std::string text = finalize_meta(bad_meta);
        const auto p = tmp.path / "qwen4_vit_bad_arch.warp";
        rewrite_warp_replacing_section(base_path, p, "meta",
                                       std::as_bytes(std::span<const char>(text)));
        const VerifyReport quick = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(quick.valid);
        ASSERT_FALSE(quick.errors.empty());
        EXPECT_NE(quick.errors[0].find("qwen_vit"), std::string::npos) << quick.errors[0];
    }

    // 5. Red control: missing required merger tensor in tensors.index fails quick & full.
    {
        WarpTensorIndex bad_idx = idx;
        std::erase_if(bad_idx.tensors, [](const WarpTensorDesc& d) {
            return d.name == "model.visual.merger.linear_fc2.bias";
        });
        const std::string bad_idx_text = serialize_tensor_index(bad_idx);
        const auto p = tmp.path / "qwen4_vit_missing_merger.warp";
        rewrite_warp_replacing_section(base_path, p, "tensors.index",
                                       std::as_bytes(std::span<const char>(bad_idx_text)));
        const VerifyReport quick = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(quick.valid);
        ASSERT_FALSE(quick.errors.empty());
        EXPECT_NE(quick.errors[0].find("merger.linear_fc2.bias"), std::string::npos)
            << quick.errors[0];
    }

    // 6. Red control: tampered qwen_vit tensor shape (transposed dims preserving exact data_size)
    //    fails quick verification cleanly.
    {
        WarpTensorIndex bad_idx = idx;
        for (WarpTensorDesc& d : bad_idx.tensors) {
            if (d.name == "model.visual.blocks.0.attn.qkv.weight") {
                d.shape = {kVisHidden, 3ULL * kVisHidden};
                break;
            }
        }
        const std::string bad_idx_text = serialize_tensor_index(bad_idx);
        const auto p = tmp.path / "qwen4_vit_bad_shape.warp";
        rewrite_warp_replacing_section(base_path, p, "tensors.index",
                                       std::as_bytes(std::span<const char>(bad_idx_text)));
        const VerifyReport quick = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(quick.valid);
        ASSERT_FALSE(quick.errors.empty());
        EXPECT_NE(quick.errors[0].find("shape"), std::string::npos) << quick.errors[0];
    }

    // 7. Red control: unaligned vision tensor offset fails quick verification.
    {
        WarpTensorIndex bad_idx = idx;
        for (WarpTensorDesc& d : bad_idx.tensors) {
            if (d.name == "model.visual.pos_embed.weight") {
                d.data_offset += 64ULL;
                break;
            }
        }
        const std::string bad_idx_text = serialize_tensor_index(bad_idx);
        const auto p = tmp.path / "qwen4_vit_unaligned_offset.warp";
        rewrite_warp_replacing_section(base_path, p, "tensors.index",
                                       std::as_bytes(std::span<const char>(bad_idx_text)));
        const VerifyReport quick = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(quick.valid);
        ASSERT_FALSE(quick.errors.empty());
        EXPECT_NE(quick.errors[0].find("256-byte aligned"), std::string::npos) << quick.errors[0];
    }

    // 8. Red control: overlapping vision tensor offsets fail quick verification.
    {
        WarpTensorIndex bad_idx = idx;
        for (WarpTensorDesc& d : bad_idx.tensors) {
            if (d.name == "model.visual.pos_embed.weight") {
                d.data_offset = patch_off;
                break;
            }
        }
        const std::string bad_idx_text = serialize_tensor_index(bad_idx);
        const auto p = tmp.path / "qwen4_vit_overlap.warp";
        rewrite_warp_replacing_section(base_path, p, "tensors.index",
                                       std::as_bytes(std::span<const char>(bad_idx_text)));
        const VerifyReport quick = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(quick.valid);
        ASSERT_FALSE(quick.errors.empty());
        EXPECT_NE(quick.errors[0].find("overlaps"), std::string::npos) << quick.errors[0];
    }

    // 9. Red control: merger_offset < last_layer_end fails quick verification.
    {
        nlohmann::json bad_meta = meta_doc;
        bad_meta["vision_config"]["merger_offset"] = layer_offsets.back();
        const std::string text = finalize_meta(bad_meta);
        const auto p = tmp.path / "qwen4_vit_merger_before_layer_end.warp";
        rewrite_warp_replacing_section(base_path, p, "meta",
                                       std::as_bytes(std::span<const char>(text)));
        const VerifyReport quick = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(quick.valid);
        ASSERT_FALSE(quick.errors.empty());
        EXPECT_NE(quick.errors[0].find("merger slab"), std::string::npos) << quick.errors[0];
    }

    // 10. Red control: extra unexpected tensor in vision section fails quick verification.
    {
        std::vector<std::byte> ext_vis = vision_bytes;
        const uint64_t extra_off = round_up_u64(ext_vis.size(), kWarpPlaneAlign);
        const uint64_t extra_bytes = kVisHidden * sizeof(uint16_t);
        ext_vis.resize(static_cast<size_t>(round_up_u64(extra_off + extra_bytes, kWarpPlaneAlign)),
                       std::byte{0x00U});
        WarpTensorIndex ext_idx = idx;
        WarpTensorDesc extra;
        extra.name = "model.visual.unexpected_extra.weight";
        extra.section = std::string(kSectionVision);
        extra.codec = WarpCodec::BF16;
        extra.shape = {kVisHidden};
        extra.data_offset = extra_off;
        extra.data_size = extra_bytes;
        ext_idx.tensors.push_back(std::move(extra));
        const std::string ext_idx_text = serialize_tensor_index(ext_idx);

        const auto p_step = tmp.path / "qwen4_vit_extra_step.warp";
        const auto p = tmp.path / "qwen4_vit_extra_tensor.warp";
        rewrite_warp_replacing_section(base_path, p_step, kSectionVision, ext_vis);
        rewrite_warp_replacing_section(p_step, p, "tensors.index",
                                       std::as_bytes(std::span<const char>(ext_idx_text)));
        const VerifyReport quick = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(quick.valid);
        ASSERT_FALSE(quick.errors.empty());
        EXPECT_NE(quick.errors[0].find("tensor count"), std::string::npos) << quick.errors[0];
    }

    // 11. Red control: non-perfect-square num_position_embeddings & head_dim % 4 != 0 rejected.
    {
        nlohmann::json bad_pos = meta_doc;
        bad_pos["vision_config"]["num_position_embeddings"] = 15ULL;
        const std::string text = finalize_meta(bad_pos);
        const auto p = tmp.path / "qwen4_vit_nonsquare_pos.warp";
        rewrite_warp_replacing_section(base_path, p, "meta",
                                       std::as_bytes(std::span<const char>(text)));
        const VerifyReport quick = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(quick.valid);
        ASSERT_FALSE(quick.errors.empty());
        EXPECT_NE(quick.errors[0].find("perfect square"), std::string::npos) << quick.errors[0];
    }
    {
        nlohmann::json bad_hd = meta_doc;
        bad_hd["vision_config"]["hidden_size"] = 12ULL;
        bad_hd["vision_config"]["num_heads"] = 2ULL;
        bad_hd["vision_config"]["head_dim"] = 6ULL;
        const std::string text = finalize_meta(bad_hd);
        const auto p = tmp.path / "qwen4_vit_bad_head_dim.warp";
        rewrite_warp_replacing_section(base_path, p, "meta",
                                       std::as_bytes(std::span<const char>(text)));
        const VerifyReport quick = verify_warp_file(p, VerifyOptions{.quick = true});
        EXPECT_FALSE(quick.valid);
        ASSERT_FALSE(quick.errors.empty());
        EXPECT_NE(quick.errors[0].find("head_dim % 4"), std::string::npos) << quick.errors[0];
    }
}

} // namespace
} // namespace warp
