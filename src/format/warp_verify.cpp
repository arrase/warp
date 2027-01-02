#include "warp/warp_verify.hpp"

#include "format_internal.hpp"
#include "json_parse.hpp"
#include "warp/json_parse_helpers.hpp"
#include "warp/moe_layout.hpp"
#include "warp/ple/ple_types.hpp"
#include "warp/warp_convert.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <format>
#include <functional>
#include <limits>
#include <mutex>
#include <new>
#include <nlohmann/json.hpp>
#include <numeric>
#include <optional>
#include <semaphore>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

namespace warp {

namespace {

using detail::all_bytes_zero_u64;
using detail::checked_add_u64;
using detail::checked_mul_u64;
using detail::checked_round_up_u64;
using detail::default_worker_threads;
using detail::kMaxWarpTextSectionBytes;
using detail::open_proc_fd;
using detail::parse_cli_size;
using detail::parse_u64;
using detail::read_exact_pread;
using detail::ScopedFd;

constexpr uint64_t kVerifyChunkBytes = 1ULL * 1024ULL * 1024ULL;
constexpr uint64_t kVerifyEvictWindowBytes = 64ULL * 1024ULL * 1024ULL;
constexpr uint64_t kVerifyOverlapThresholdBytes = 64ULL * 1024ULL * 1024ULL;
constexpr size_t kMaxVerifyThreads = 64U;
constexpr uint64_t kMetaSchemaVersion = 1ULL;

int open_worker_fd(int source_fd) noexcept {
    const int worker_fd = open_proc_fd(source_fd);
    if (worker_fd >= 0) {
        (void)::posix_fadvise(worker_fd, 0, 0, POSIX_FADV_SEQUENTIAL);
    }
    return worker_fd;
}

Result<std::string> read_section_text_fd(int fd, const SectionEntry& sec) {
    if (sec.size > kMaxWarpTextSectionBytes) {
        return Result<std::string>::failure("text section '" +
                                            std::string(section_entry_name(sec)) +
                                            "' exceeds maximum allowed size (64 MiB)");
    }
    std::string text(static_cast<size_t>(sec.size), '\0');
    if (int err = 0; !read_exact_pread(fd, std::as_writable_bytes(std::span<char>(text)).data(),
                                       sec.size, sec.offset, err)) {
        const std::string detail = (err != 0) ? std::strerror(err) : "unexpected EOF";
        return Result<std::string>::failure("failed to read section '" +
                                            std::string(section_entry_name(sec)) + "': " + detail);
    }
    return Result<std::string>::success(std::move(text));
}

std::string format_nonzero_byte_error(std::span<const std::byte> chunk_span, uint64_t chunk_offset,
                                      std::string_view label) {
    for (size_t i = 0; i < chunk_span.size(); ++i) {
        if (chunk_span[i] != std::byte{0}) {
            const uint64_t bad_offset = chunk_offset + i;
            const auto bad_byte = static_cast<unsigned int>(chunk_span[i]);
            return std::format("non-zero byte 0x{:02x} in {} at file offset {}", bad_byte, label,
                               bad_offset);
        }
    }
    return std::format("non-zero byte in {} at file offset {}", label, chunk_offset);
}

Result<bool> verify_zero_range(int fd, uint64_t offset, uint64_t length, std::string_view label,
                               std::vector<std::byte>& buf) {
    const auto need = static_cast<size_t>(std::min<uint64_t>(kVerifyChunkBytes, length));
    if (buf.size() < need) {
        buf.resize(need);
    }

    uint64_t done = 0;
    while (done < length) {
        const auto chunk = static_cast<size_t>(std::min<uint64_t>(length - done, need));
        if (int err = 0; !read_exact_pread(fd, buf.data(), chunk, offset + done, err)) {
            const std::string detail = (err != 0) ? std::strerror(err) : "unexpected EOF";
            return Result<bool>::failure(
                std::format("failed reading {} at offset {}: {}", label, offset + done, detail));
        }
        if (const std::span<const std::byte> chunk_span(buf.data(), chunk);
            !all_bytes_zero_u64(chunk_span)) {
            return Result<bool>::failure(
                format_nonzero_byte_error(chunk_span, offset + done, label));
        }
        done += chunk;
    }
    return Result<bool>::success(true);
}

struct VerifyReadSlot {
    std::vector<std::byte> buf;
    size_t len = 0;
    std::binary_semaphore empty{1};
    std::binary_semaphore full{0};
};

struct OverlappedHashState {
    int fd = -1;
    const SectionEntry* sec = nullptr;
    std::string_view name;
    std::array<VerifyReadSlot, 2> slots;
    std::atomic<bool> stop{false};
    std::atomic<const char*> fatal_err{nullptr};
    std::string reader_err;

    void evict_range(uint64_t& evicted_up_to, uint64_t target_end) const noexcept {
        if (target_end > evicted_up_to) {
            (void)::posix_fadvise(fd, static_cast<off_t>(evicted_up_to),
                                  static_cast<off_t>(target_end - evicted_up_to),
                                  POSIX_FADV_DONTNEED);
            evicted_up_to = target_end;
        }
    }
};

void release_reader_eof(VerifyReadSlot*& held) noexcept {
    if (held != nullptr) {
        held->len = 0U;
        held->full.release();
        held = nullptr;
    }
}

void run_overlapped_reader(OverlappedHashState& state) noexcept {
    const SectionEntry& sec = *state.sec;
    const uint64_t stored_end = sec.offset + sec.stored_size;
    VerifyReadSlot* held = nullptr;
    uint64_t evicted_up_to = sec.offset;

    try {
        uint64_t done = 0;
        size_t slot_idx = 0;
        while (done < sec.size && !state.stop.load()) {
            VerifyReadSlot& slot = state.slots[slot_idx & 1U];
            slot.empty.acquire();
            held = &slot;
            if (state.stop.load()) {
                state.evict_range(evicted_up_to, stored_end);
                release_reader_eof(held);
                return;
            }
            const auto chunk =
                static_cast<size_t>(std::min<uint64_t>(sec.size - done, kVerifyChunkBytes));
            if (int err = 0;
                !read_exact_pread(state.fd, slot.buf.data(), chunk, sec.offset + done, err)) {
                const std::string detail = (err != 0) ? std::strerror(err) : "unexpected EOF";
                state.reader_err =
                    std::format("failed reading section '{}' for SHA-256: {}", state.name, detail);
                state.stop.store(true);
                state.evict_range(evicted_up_to, stored_end);
                release_reader_eof(held);
                return;
            }
            done += chunk;
            if (const uint64_t read_end = sec.offset + done;
                read_end - evicted_up_to >= kVerifyEvictWindowBytes) {
                state.evict_range(evicted_up_to, read_end);
            }
            slot.len = chunk;
            held = nullptr;
            slot.full.release();
            ++slot_idx;
        }
        state.evict_range(evicted_up_to, stored_end);
        if (!state.stop.load()) {
            VerifyReadSlot& eof_slot = state.slots[slot_idx & 1U];
            eof_slot.empty.acquire();
            eof_slot.len = 0U;
            eof_slot.full.release();
        }
    } catch (const std::bad_alloc&) {
        state.fatal_err.store("worker out of memory");
        state.stop.store(true);
        state.evict_range(evicted_up_to, stored_end);
        release_reader_eof(held);
    } catch (const std::exception&) {
        state.fatal_err.store("worker threw unexpected exception");
        state.stop.store(true);
        state.evict_range(evicted_up_to, stored_end);
        release_reader_eof(held);
    }
}

// Overlaps sequential pread I/O with SHA-256 hashing via a double-buffered slot ring.
Result<bool> hash_section_overlapped(int fd, const SectionEntry& sec, Sha256Hasher& hasher) {
    OverlappedHashState state;
    state.fd = fd;
    state.sec = &sec;
    state.name = section_entry_name(sec);
    state.slots[0].buf.resize(static_cast<size_t>(kVerifyChunkBytes));
    state.slots[1].buf.resize(static_cast<size_t>(kVerifyChunkBytes));

    Result<bool> hash_res = Result<bool>::success(true);
    {
        std::jthread reader(run_overlapped_reader, std::ref(state));
        size_t c_idx = 0;
        bool running = true;
        while (running) {
            VerifyReadSlot& slot = state.slots[c_idx & 1U];
            slot.full.acquire();
            const size_t n = slot.len;
            if (n == 0U) {
                slot.empty.release();
                running = false;
                continue;
            }
            Result<bool> upd = Result<bool>::success(true);
            try {
                upd = hasher.update(std::span<const std::byte>(slot.buf.data(), n));
            } catch (...) {
                state.stop.store(true);
                slot.empty.release();
                throw;
            }
            if (!upd.ok()) {
                hash_res = std::move(upd);
                state.stop.store(true);
                running = false;
            }
            slot.empty.release();
            ++c_idx;
        }
    }

    if (const char* fatal = state.fatal_err.load(); fatal != nullptr) {
        return Result<bool>::failure(fatal);
    }
    if (!state.reader_err.empty()) {
        return Result<bool>::failure(std::move(state.reader_err));
    }
    return hash_res;
}

Result<bool> verify_section_sha256(int fd, const SectionEntry& sec, std::vector<std::byte>& buf) {
    auto hasher_res = Sha256Hasher::create();
    if (!hasher_res.ok()) {
        return Result<bool>::failure(std::move(hasher_res.error));
    }
    Sha256Hasher& hasher = *hasher_res.value;

    const std::string_view name = section_entry_name(sec);
    if (sec.size >= kVerifyOverlapThresholdBytes) {
        if (auto r = hash_section_overlapped(fd, sec, hasher); !r.ok()) {
            return r;
        }
    } else {
        const auto need = static_cast<size_t>(std::min<uint64_t>(kVerifyChunkBytes, sec.size));
        if (buf.size() < need) {
            buf.resize(need);
        }

        auto drop_pages = [fd, &sec]() noexcept {
            (void)::posix_fadvise(fd, static_cast<off_t>(sec.offset),
                                  static_cast<off_t>(sec.stored_size), POSIX_FADV_DONTNEED);
        };

        uint64_t done = 0;
        while (done < sec.size) {
            const auto chunk = static_cast<size_t>(std::min<uint64_t>(sec.size - done, need));
            if (int err = 0; !read_exact_pread(fd, buf.data(), chunk, sec.offset + done, err)) {
                drop_pages();
                const std::string detail = (err != 0) ? std::strerror(err) : "unexpected EOF";
                return Result<bool>::failure(
                    std::format("failed reading section '{}' for SHA-256: {}", name, detail));
            }
            if (auto u = hasher.update(std::span<const std::byte>(buf.data(), chunk)); !u.ok()) {
                drop_pages();
                return u;
            }
            done += chunk;
        }
        drop_pages();
    }

    auto digest_res = hasher.finalize();
    if (!digest_res.ok()) {
        return Result<bool>::failure(std::move(digest_res.error));
    }
    if (*digest_res.value != sec.sha256) {
        const std::string expected_hex =
            bytes_to_hex(std::as_bytes(std::span<const uint8_t, 32>(sec.sha256)));
        const std::string actual_hex =
            bytes_to_hex(std::as_bytes(std::span<const uint8_t, 32>(*digest_res.value)));
        return Result<bool>::failure(std::format("section '{}' SHA-256 mismatch (expected {}, got "
                                                 "{})",
                                                 name, expected_hex, actual_hex));
    }
    return Result<bool>::success(true);
}

const SectionEntry* find_active_section(std::span<const SectionEntry> active_sections,
                                        std::string_view name) noexcept {
    for (const SectionEntry& sec : active_sections) {
        if (section_entry_name(sec) == name) {
            return &sec;
        }
    }
    return nullptr;
}

[[nodiscard]] std::optional<size_t> verify_meta_readout_codes(const nlohmann::json& doc,
                                                              std::vector<std::string>& errors) {
    const auto codes_it = doc.find("readout_codes");
    if (codes_it == doc.end() || !codes_it->is_array() || codes_it->empty()) {
        errors.emplace_back(
            "meta section readout_codes must be a non-empty array of unique non-empty strings "
            "when readout section is present");
        return std::nullopt;
    }

    std::unordered_set<std::string_view> seen;
    seen.reserve(codes_it->size());
    for (size_t i = 0; i < codes_it->size(); ++i) {
        const nlohmann::json& item = (*codes_it)[i];
        if (!item.is_string() || item.get_ref<const std::string&>().empty()) {
            errors.push_back(
                std::format("meta section readout_codes[{}] must be a non-empty string", i));
            return std::nullopt;
        }
        if (!seen.emplace(item.get_ref<const std::string&>()).second) {
            errors.push_back(std::format("meta section readout_codes contains duplicate '{}'",
                                         item.get_ref<const std::string&>()));
            return std::nullopt;
        }
    }
    return codes_it->size();
}

[[nodiscard]] std::optional<size_t>
verify_meta_readout_token_ids(const nlohmann::json& doc, std::vector<std::string>& errors) {
    const auto ids_it = doc.find("readout_token_ids");
    if (ids_it == doc.end() || !ids_it->is_array() || ids_it->empty()) {
        errors.emplace_back(
            "meta section readout_token_ids must be a non-empty array of unique non-negative "
            "integers when readout section is present");
        return std::nullopt;
    }

    std::unordered_set<int32_t> seen_ids;
    seen_ids.reserve(ids_it->size());
    constexpr auto kMaxTokenId = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
    for (size_t i = 0; i < ids_it->size(); ++i) {
        uint64_t raw_id = 0;
        if (!parse_u64((*ids_it)[i], raw_id) || raw_id > kMaxTokenId) {
            errors.push_back(std::format(
                "meta section readout_token_ids[{}] must be a non-negative int32 integer", i));
            return std::nullopt;
        }
        if (const auto token_id = static_cast<int32_t>(raw_id);
            !seen_ids.emplace(token_id).second) {
            errors.push_back(
                std::format("meta section readout_token_ids contains duplicate {}", token_id));
            return std::nullopt;
        }
    }
    return ids_it->size();
}

void verify_meta_readout_codes_and_ids(const nlohmann::json& doc,
                                       std::optional<size_t>& out_code_count,
                                       std::vector<std::string>& errors) {
    const std::optional<size_t> code_count = verify_meta_readout_codes(doc, errors);
    const std::optional<size_t> id_count = verify_meta_readout_token_ids(doc, errors);
    if (!code_count.has_value() || !id_count.has_value()) {
        return;
    }
    if (*code_count != *id_count) {
        errors.push_back(std::format(
            "meta section readout_codes length ({}) does not match readout_token_ids length "
            "({})",
            *code_count, *id_count));
        return;
    }
    out_code_count = code_count;
}

void verify_meta_embed_and_readout(const nlohmann::json& doc,
                                   std::span<const SectionEntry> active_sections,
                                   std::optional<size_t>& out_readout_code_count,
                                   std::vector<std::string>& errors) {
    if (find_active_section(active_sections, "embeddings") != nullptr) {
        const auto ep_it = doc.find("embed_placement");
        if (ep_it == doc.end() || !ep_it->is_string() ||
            (ep_it->get_ref<const std::string&>() != "pinned_ram" &&
             ep_it->get_ref<const std::string&>() != "vram")) {
            errors.emplace_back(
                "meta section embed_placement must be 'pinned_ram' or 'vram' when embeddings "
                "section is present");
        }
    }
    if (find_active_section(active_sections, "readout") != nullptr) {
        const auto temp_it = doc.find("readout_temperature");
        bool valid_temp = false;
        if (temp_it != doc.end() && !temp_it->is_boolean() && temp_it->is_number()) {
            const double t = temp_it->get<double>();
            valid_temp = std::isfinite(t) && t > 0.0;
        }
        if (!valid_temp) {
            errors.emplace_back(
                "meta section readout_temperature must be a finite positive number when readout "
                "section is present");
        }
        if (const auto proto_it = doc.find("readout_protocol");
            proto_it == doc.end() || !proto_it->is_string() ||
            proto_it->get_ref<const std::string&>().empty()) {
            errors.emplace_back(
                "meta section readout_protocol must be a non-empty string when readout section is "
                "present");
        }
        verify_meta_readout_codes_and_ids(doc, out_readout_code_count, errors);
    }
}

bool has_valid_u64(const nlohmann::json& obj, std::string_view key, bool positive_only) {
    const auto it = obj.find(key);
    uint64_t val = 0ULL;
    return it != obj.end() && parse_u64(*it, val) && (!positive_only || val > 0ULL);
}

struct VerifiedDflash2Geom {
    uint64_t block_size = 0ULL;
    bool is_causal = true;
    uint64_t sliding_window = 0ULL;
    uint64_t num_layers = 0ULL;
    uint64_t hidden_size = 0ULL;
    uint64_t vocab_size = 0ULL;
    uint64_t num_heads = 0ULL;
    uint64_t num_kv_heads = 0ULL;
    uint64_t head_dim = 0ULL;
    uint64_t intermediate_size = 0ULL;
    uint64_t mask_token_id = 0ULL;
    uint64_t conv_kernel_size = 0ULL;
    uint64_t conv_group_size = 0ULL;
};

struct VerifiedDflash2Vocab {
    uint64_t selector_rank = 0ULL;
    uint64_t selector_top_k = 0ULL;
    uint64_t vocab_shortlist_size = 0ULL;
    uint64_t ctx_ring_rows = 0ULL;
    uint64_t padded_head_rows = 0ULL;
};

struct VerifiedDflash2Footprint {
    uint64_t vram_body_bytes = 0ULL;
    uint64_t pinned_codebook_bytes = 0ULL;
    uint64_t vram_base_codebook_bytes = 0ULL;
    uint64_t vram_slot_ring_bytes = 0ULL;
};

struct VerifiedDflash2Meta {
    VerifiedDflash2Geom geom;
    VerifiedDflash2Vocab vocab;
    VerifiedDflash2Footprint footprint;
    WarpCodec body_codec = WarpCodec::NVFP4_PLANES;
    std::optional<bool> fused_qkv;
    std::optional<bool> fused_gate_up;
    std::vector<uint64_t> target_layer_ids;
};

void verify_meta_drafter_absent(const nlohmann::json& doc, std::vector<std::string>& errors) {
    if (const auto drafter_it = doc.find("drafter");
        drafter_it != doc.end() && !drafter_it->is_null()) {
        errors.emplace_back("meta section contains 'drafter' metadata without a 'drafter/mtp' "
                            "section (or 'drafter/dflash2')");
    }
    if (const auto caps_it = doc.find("capabilities");
        caps_it != doc.end() && caps_it->is_object()) {
        if (const auto mtp_it = caps_it->find("mtp");
            mtp_it != caps_it->end() && mtp_it->is_boolean() && mtp_it->get<bool>()) {
            errors.emplace_back(
                "meta section capabilities.mtp is true without a 'drafter/mtp' section");
        }
        if (const auto df_it = caps_it->find("dflash");
            df_it != caps_it->end() && df_it->is_boolean() && df_it->get<bool>()) {
            errors.emplace_back(
                "meta section capabilities.dflash is true without a 'drafter/dflash2' section");
        }
    }
}

void verify_meta_drafter_dims(const nlohmann::json& dr, std::vector<std::string>& errors) {
    constexpr std::array<std::string_view, 10> kPosU64Keys = {
        "hidden_size",
        "intermediate_size",
        "num_layers",
        "backbone_hidden_size",
        "head_dim",
        "global_head_dim",
        "num_attention_heads",
        "num_key_value_heads",
        "num_global_key_value_heads",
        "sliding_window",
    };
    for (const std::string_view key : kPosU64Keys) {
        if (!has_valid_u64(dr, key, true)) {
            errors.push_back(
                std::format("meta section drafter.{} must be a positive integer", key));
        }
    }
    for (const std::string_view key : {"target_swa_layer", "target_global_layer"}) {
        if (!has_valid_u64(dr, key, false)) {
            errors.push_back(
                std::format("meta section drafter.{} must be a non-negative integer", key));
        }
    }
}

void verify_meta_drafter_scalars_and_codecs(const nlohmann::json& dr,
                                            std::vector<std::string>& errors) {
    if (const auto eps_it = dr.find("rms_norm_eps");
        eps_it == dr.end() || eps_it->is_boolean() || !eps_it->is_number() ||
        !std::isfinite(eps_it->get<double>()) || eps_it->get<double>() <= 0.0) {
        errors.emplace_back("meta section drafter.rms_norm_eps must be a finite positive number");
    }
    if (const auto sc_it = dr.find("final_logit_softcapping");
        sc_it == dr.end() || sc_it->is_boolean() || !sc_it->is_number() ||
        !std::isfinite(sc_it->get<double>()) || sc_it->get<double>() < 0.0) {
        errors.emplace_back(
            "meta section drafter.final_logit_softcapping must be a finite non-negative number");
    }
    if (const auto ord_it = dr.find("use_ordered_embeddings");
        ord_it == dr.end() || !ord_it->is_boolean() || ord_it->get<bool>()) {
        errors.emplace_back("meta section drafter.use_ordered_embeddings must be false");
    }
    if (const auto bc_it = dr.find("body_codec");
        bc_it == dr.end() || !bc_it->is_string() ||
        bc_it->get_ref<const std::string&>() != warp_codec_name(WarpCodec::INT4_SYM_G32)) {
        errors.emplace_back("meta section drafter.body_codec must be 'INT4_SYM_G32'");
    }
    if (const auto lm_it = dr.find("lm_head_codec");
        lm_it == dr.end() || !lm_it->is_string() ||
        lm_it->get_ref<const std::string&>() != warp_codec_name(WarpCodec::MXFP8)) {
        errors.emplace_back("meta section drafter.lm_head_codec must be 'MXFP8'");
    }
}

const nlohmann::json* find_meta_hf_text_cfg(const nlohmann::json& doc) {
    const auto hf_it = doc.find("hf_config");
    if (hf_it == doc.end() || !hf_it->is_object()) {
        return nullptr;
    }
    if (const auto tc_it = hf_it->find("text_config");
        tc_it != hf_it->end() && tc_it->is_object()) {
        return std::to_address(tc_it);
    }
    return std::to_address(hf_it);
}

bool read_hf_pos_u64(const nlohmann::json* hf_tc, std::string_view key, uint64_t& out) {
    if (hf_tc == nullptr) {
        return false;
    }
    const auto hit = hf_tc->find(key);
    return hit != hf_tc->end() && parse_u64(*hit, out) && out > 0ULL;
}

bool verify_meta_dflash2_dim(const nlohmann::json& dr, const nlohmann::json* hf_tc,
                             std::string_view key, uint64_t& out,
                             std::vector<std::string>& errors) {
    const auto it = dr.find(key);
    if (it == dr.end() || it->is_null()) {
        if (read_hf_pos_u64(hf_tc, key, out)) {
            return true;
        }
        errors.push_back(std::format(
            "meta section missing positive integer drafter.{} / hf_config.{}", key, key));
        return false;
    }
    if (!parse_u64(*it, out) || out == 0ULL) {
        errors.push_back(std::format("meta section drafter.{} must be a positive integer", key));
        return false;
    }
    if (uint64_t target_v = 0ULL; read_hf_pos_u64(hf_tc, key, target_v) && target_v != out) {
        errors.push_back(
            std::format("meta section drafter.{} ({}) does not match hf_config.{} ({})", key, out,
                        key, target_v));
        return false;
    }
    return true;
}

bool verify_optional_dflash2_bool(const nlohmann::json& dr, std::string_view key,
                                  std::optional<bool>& out, std::vector<std::string>& errors) {
    const auto it = dr.find(key);
    if (it == dr.end() || it->is_null()) {
        return true;
    }
    if (!it->is_boolean()) {
        errors.push_back(std::format("meta section drafter.{} must be a boolean", key));
        return false;
    }
    out = it->get<bool>();
    return true;
}

bool verify_meta_dflash2_scalars(const nlohmann::json& dr, bool& out_is_causal,
                                 std::vector<std::string>& errors) {
    bool ok = true;
    if (const auto ic_it = dr.find("is_causal"); ic_it == dr.end() || !ic_it->is_boolean()) {
        errors.emplace_back("meta section drafter.is_causal must be a boolean");
        ok = false;
    } else {
        out_is_causal = ic_it->get<bool>();
    }
    if (const auto gn_it = dr.find("use_gemma_norm");
        gn_it == dr.end() || !gn_it->is_boolean() || gn_it->get<bool>()) {
        errors.emplace_back("meta section drafter.use_gemma_norm must be false");
        ok = false;
    }
    for (const std::string_view key : {"rms_norm_eps", "rope_theta"}) {
        if (const auto it = dr.find(key); it == dr.end() || it->is_boolean() || !it->is_number() ||
                                          !std::isfinite(it->get<double>()) ||
                                          it->get<double>() <= 0.0) {
            errors.push_back(
                std::format("meta section drafter.{} must be a finite positive number", key));
            ok = false;
        }
    }
    if (const auto prf_it = dr.find("partial_rotary_factor");
        prf_it == dr.end() || prf_it->is_boolean() || !prf_it->is_number() ||
        !std::isfinite(prf_it->get<double>()) || prf_it->get<double>() != 1.0) {
        errors.emplace_back("meta section drafter.partial_rotary_factor must be 1.0");
        ok = false;
    }
    return ok;
}

bool verify_meta_dflash2_codec_and_provenance(const nlohmann::json& dr, VerifiedDflash2Meta& parsed,
                                              std::vector<std::string>& errors) {
    using enum WarpCodec;
    bool ok = true;
    if (const auto bc_it = dr.find("body_codec"); bc_it == dr.end() || !bc_it->is_string()) {
        errors.emplace_back("meta section drafter.body_codec must be 'NVFP4_PLANES' or 'FP8'");
        ok = false;
    } else if (const std::string_view bc = bc_it->get_ref<const std::string&>();
               bc == warp_codec_name(NVFP4_PLANES)) {
        parsed.body_codec = NVFP4_PLANES;
    } else if (bc == warp_codec_name(FP8)) {
        parsed.body_codec = FP8;
    } else {
        errors.push_back(std::format(
            "meta section drafter.body_codec '{}' must be 'NVFP4_PLANES' or 'FP8'", bc));
        ok = false;
    }

    for (const std::string_view key : {"drafter_repo", "drafter_revision"}) {
        if (const auto it = dr.find(key);
            it == dr.end() || !it->is_string() || it->get_ref<const std::string&>().empty()) {
            errors.push_back(
                std::format("meta section drafter.{} must be a non-empty string", key));
            ok = false;
        }
    }
    if (!verify_optional_dflash2_bool(dr, "fused_qkv", parsed.fused_qkv, errors)) {
        ok = false;
    }
    if (!verify_optional_dflash2_bool(dr, "fused_gate_up", parsed.fused_gate_up, errors)) {
        ok = false;
    }
    return ok;
}

bool verify_meta_dflash2_target_layer_ids(const nlohmann::json& dr, const nlohmann::json* hf_tc,
                                          std::vector<uint64_t>& out_ids,
                                          std::vector<std::string>& errors) {
    const auto tids_it = dr.find("target_layer_ids");
    if (tids_it == dr.end() || !tids_it->is_array() || tids_it->empty()) {
        errors.emplace_back(
            "meta section drafter.target_layer_ids must be a non-empty array of integers");
        return false;
    }
    uint64_t target_layers = 0ULL;
    const bool has_target_layers =
        read_hf_pos_u64(hf_tc, "num_hidden_layers", target_layers) && target_layers >= 2ULL;
    out_ids.reserve(tids_it->size());
    for (size_t i = 0U; i < tids_it->size(); ++i) {
        uint64_t tid = 0ULL;
        if (!parse_u64((*tids_it)[i], tid)) {
            errors.push_back(std::format(
                "meta section drafter.target_layer_ids[{}] must be a non-negative integer", i));
            return false;
        }
        if (!out_ids.empty() && tid <= out_ids.back()) {
            errors.emplace_back("meta section drafter.target_layer_ids must be strictly ascending");
            return false;
        }
        if (has_target_layers && tid >= target_layers - 1ULL) {
            errors.push_back(
                std::format("meta section drafter.target_layer_ids[{}] ({}) out of bounds [0, {})",
                            i, tid, target_layers - 1ULL));
            return false;
        }
        out_ids.push_back(tid);
    }
    return true;
}

bool verify_meta_dflash2_ints_and_flags(const nlohmann::json& dr, const nlohmann::json* hf_tc,
                                        VerifiedDflash2Meta& parsed,
                                        std::vector<std::string>& errors) {
    constexpr std::array<std::string_view, 18> kPosU64Keys = {
        "block_size",
        "sliding_window",
        "num_layers",
        "num_heads",
        "num_kv_heads",
        "head_dim",
        "intermediate_size",
        "conv_kernel_size",
        "conv_group_size",
        "selector_rank",
        "selector_top_k",
        "vocab_shortlist_size",
        "ctx_ring_rows",
        "padded_head_rows",
        "vram_body_bytes",
        "pinned_codebook_bytes",
        "vram_base_codebook_bytes",
        "vram_slot_ring_bytes",
    };
    bool ok = true;
    for (const std::string_view key : kPosU64Keys) {
        if (!has_valid_u64(dr, key, true)) {
            errors.push_back(
                std::format("meta section drafter.{} must be a positive integer", key));
            ok = false;
        }
    }
    if (!has_valid_u64(dr, "mask_token_id", false)) {
        errors.emplace_back("meta section drafter.mask_token_id must be a non-negative integer");
        ok = false;
    }
    if (!verify_meta_dflash2_dim(dr, hf_tc, "hidden_size", parsed.geom.hidden_size, errors)) {
        ok = false;
    }
    if (!verify_meta_dflash2_dim(dr, hf_tc, "vocab_size", parsed.geom.vocab_size, errors)) {
        ok = false;
    }
    if (!verify_meta_dflash2_scalars(dr, parsed.geom.is_causal, errors)) {
        ok = false;
    }
    if (!verify_meta_dflash2_codec_and_provenance(dr, parsed, errors)) {
        ok = false;
    }
    if (!verify_meta_dflash2_target_layer_ids(dr, hf_tc, parsed.target_layer_ids, errors)) {
        ok = false;
    }
    return ok;
}

std::optional<uint64_t> compute_dflash2_padded_rows(uint64_t shortlist,
                                                    uint64_t ctx_ring) noexcept {
    uint64_t padded = 0ULL;
    if (uint64_t sum = 0ULL; !checked_add_u64(shortlist, ctx_ring, sum) ||
                             !checked_round_up_u64(sum, kDflash2HeadRowAlign, padded)) {
        return std::nullopt;
    }
    return padded;
}

void load_dflash2_meta_u64s(const nlohmann::json& dr, VerifiedDflash2Meta& parsed) {
    (void)parse_u64(dr.at("block_size"), parsed.geom.block_size);
    (void)parse_u64(dr.at("sliding_window"), parsed.geom.sliding_window);
    (void)parse_u64(dr.at("num_layers"), parsed.geom.num_layers);
    (void)parse_u64(dr.at("num_heads"), parsed.geom.num_heads);
    (void)parse_u64(dr.at("num_kv_heads"), parsed.geom.num_kv_heads);
    (void)parse_u64(dr.at("head_dim"), parsed.geom.head_dim);
    (void)parse_u64(dr.at("intermediate_size"), parsed.geom.intermediate_size);
    (void)parse_u64(dr.at("mask_token_id"), parsed.geom.mask_token_id);
    (void)parse_u64(dr.at("conv_kernel_size"), parsed.geom.conv_kernel_size);
    (void)parse_u64(dr.at("conv_group_size"), parsed.geom.conv_group_size);
    (void)parse_u64(dr.at("selector_rank"), parsed.vocab.selector_rank);
    (void)parse_u64(dr.at("selector_top_k"), parsed.vocab.selector_top_k);
    (void)parse_u64(dr.at("vocab_shortlist_size"), parsed.vocab.vocab_shortlist_size);
    (void)parse_u64(dr.at("ctx_ring_rows"), parsed.vocab.ctx_ring_rows);
    (void)parse_u64(dr.at("padded_head_rows"), parsed.vocab.padded_head_rows);
    (void)parse_u64(dr.at("vram_body_bytes"), parsed.footprint.vram_body_bytes);
    (void)parse_u64(dr.at("pinned_codebook_bytes"), parsed.footprint.pinned_codebook_bytes);
    (void)parse_u64(dr.at("vram_base_codebook_bytes"), parsed.footprint.vram_base_codebook_bytes);
    (void)parse_u64(dr.at("vram_slot_ring_bytes"), parsed.footprint.vram_slot_ring_bytes);
}

bool verify_meta_dflash2_geom(const VerifiedDflash2Geom& g, const VerifiedDflash2Vocab& v,
                              std::vector<std::string>& errors) {
    bool ok = true;
    if (g.num_layers > 4096ULL) {
        errors.push_back(
            std::format("meta section drafter.num_layers ({}) exceeds maximum 4096", g.num_layers));
        ok = false;
    }
    if (g.block_size != 8ULL) {
        errors.push_back(
            std::format("meta section drafter.block_size must be 8 (got {})", g.block_size));
        ok = false;
    }
    if (g.conv_kernel_size != 2ULL) {
        errors.push_back(std::format("meta section drafter.conv_kernel_size must be 2 (got {})",
                                     g.conv_kernel_size));
        ok = false;
    }
    if (g.conv_group_size != 16ULL || (g.hidden_size % g.conv_group_size) != 0ULL) {
        errors.emplace_back(
            "meta section drafter.conv_group_size must be 16 and divide hidden_size");
        ok = false;
    }
    if (v.selector_top_k != 16ULL) {
        errors.push_back(std::format("meta section drafter.selector_top_k must be 16 (got {})",
                                     v.selector_top_k));
        ok = false;
    }
    if (g.mask_token_id >= g.vocab_size) {
        errors.push_back(std::format("meta section drafter.mask_token_id ({}) >= vocab_size ({})",
                                     g.mask_token_id, g.vocab_size));
        ok = false;
    }
    if (uint64_t q_dim = 0ULL; (g.num_heads % g.num_kv_heads) != 0ULL ||
                               !checked_mul_u64(g.num_heads, g.head_dim, q_dim) ||
                               q_dim != g.hidden_size) {
        errors.emplace_back(
            "meta section drafter requires num_heads % num_kv_heads == 0 and num_heads * head_dim "
            "== hidden_size");
        ok = false;
    }
    return ok;
}

struct ExpectedDflash2Footprint {
    uint64_t pinned_codebook_bytes = 0ULL;
    uint64_t vram_base_codebook_bytes = 0ULL;
    uint64_t vram_slot_ring_bytes = 0ULL;
};

std::optional<ExpectedDflash2Footprint>
compute_expected_dflash2_footprint(const VerifiedDflash2Meta& parsed) noexcept {
    const auto& g = parsed.geom;
    const auto& v = parsed.vocab;
    ExpectedDflash2Footprint out;
    if (uint64_t one_cb = 0ULL; !checked_mul_u64(g.vocab_size, v.selector_rank, one_cb) ||
                                !checked_mul_u64(one_cb, 4ULL, out.pinned_codebook_bytes)) {
        return std::nullopt;
    }
    if (uint64_t one_base = 0ULL;
        !checked_mul_u64(v.vocab_shortlist_size, v.selector_rank, one_base) ||
        !checked_mul_u64(one_base, 4ULL, out.vram_base_codebook_bytes)) {
        return std::nullopt;
    }
    uint64_t ring_cap = 0ULL;
    uint64_t kv_dim = 0ULL;
    if (!checked_add_u64(g.sliding_window, kDflash2RingSlack, ring_cap) ||
        !checked_mul_u64(g.num_kv_heads, g.head_dim, kv_dim)) {
        return std::nullopt;
    }
    uint64_t ring_kv = 0ULL;
    if (!checked_mul_u64(ring_cap, kv_dim, ring_kv)) {
        return std::nullopt;
    }
    if (uint64_t ring_layer = 0ULL;
        !checked_mul_u64(ring_kv, 4ULL, ring_layer) ||
        !checked_mul_u64(ring_layer, g.num_layers, out.vram_slot_ring_bytes)) {
        return std::nullopt;
    }
    return out;
}

bool verify_meta_dflash2_footprints(const VerifiedDflash2Meta& parsed,
                                    const SectionEntry& dflash2_sec,
                                    std::vector<std::string>& errors) {
    const auto& g = parsed.geom;
    const auto& v = parsed.vocab;
    const auto& fp = parsed.footprint;
    bool ok = true;
    if (v.vocab_shortlist_size < v.selector_top_k) {
        errors.push_back(std::format(
            "meta section drafter.vocab_shortlist_size ({}) must be >= selector_top_k ({})",
            v.vocab_shortlist_size, v.selector_top_k));
        ok = false;
    }
    if (v.vocab_shortlist_size > g.vocab_size) {
        errors.emplace_back("meta section drafter.vocab_shortlist_size exceeds vocab_size");
        ok = false;
    }
    if (const std::optional<uint64_t> expected_padded =
            compute_dflash2_padded_rows(v.vocab_shortlist_size, v.ctx_ring_rows);
        !expected_padded.has_value() || (v.padded_head_rows % kDflash2HeadRowAlign) != 0ULL ||
        v.padded_head_rows != *expected_padded) {
        errors.push_back(
            std::format("meta section drafter.padded_head_rows ({}) does not match expected {}",
                        v.padded_head_rows, expected_padded.value_or(0ULL)));
        ok = false;
    }

    const std::optional<ExpectedDflash2Footprint> expected =
        compute_expected_dflash2_footprint(parsed);
    if (!expected.has_value()) {
        errors.emplace_back("meta section drafter footprint calculation overflow");
        return false;
    }
    if (fp.pinned_codebook_bytes != expected->pinned_codebook_bytes) {
        errors.push_back(std::format(
            "meta section drafter.pinned_codebook_bytes ({}) does not match expected ({})",
            fp.pinned_codebook_bytes, expected->pinned_codebook_bytes));
        ok = false;
    }
    if (fp.vram_base_codebook_bytes != expected->vram_base_codebook_bytes) {
        errors.push_back(std::format(
            "meta section drafter.vram_base_codebook_bytes ({}) does not match expected ({})",
            fp.vram_base_codebook_bytes, expected->vram_base_codebook_bytes));
        ok = false;
    }
    if (fp.vram_slot_ring_bytes != expected->vram_slot_ring_bytes) {
        errors.push_back(std::format(
            "meta section drafter.vram_slot_ring_bytes ({}) does not match expected ({})",
            fp.vram_slot_ring_bytes, expected->vram_slot_ring_bytes));
        ok = false;
    }
    if (uint64_t expected_dflash2_size = 0ULL;
        (fp.vram_body_bytes % kWarpAlign4K) != 0ULL ||
        !checked_add_u64(fp.vram_body_bytes, fp.pinned_codebook_bytes, expected_dflash2_size) ||
        expected_dflash2_size != dflash2_sec.size) {
        errors.push_back(std::format(
            "meta section drafter.vram_body_bytes ({}) must be 4 KiB aligned and "
            "vram_body_bytes + pinned_codebook_bytes ({}) must equal drafter/dflash2 section "
            "size ({})",
            fp.vram_body_bytes, fp.pinned_codebook_bytes, dflash2_sec.size));
        ok = false;
    }
    return ok;
}

void verify_meta_drafter_dflash2(const nlohmann::json& doc, const SectionEntry& dflash2_sec,
                                 std::optional<VerifiedDflash2Meta>& out_dflash2_meta,
                                 std::vector<std::string>& errors) {
    if (const auto caps_it = doc.find("capabilities");
        caps_it != doc.end() && caps_it->is_object()) {
        if (const auto df_it = caps_it->find("dflash");
            df_it == caps_it->end() || !df_it->is_boolean() || !df_it->get<bool>()) {
            errors.emplace_back(
                "meta section capabilities.dflash must be true when 'drafter/dflash2' section is "
                "present");
        }
        if (const auto mtp_it = caps_it->find("mtp");
            mtp_it != caps_it->end() && mtp_it->is_boolean() && mtp_it->get<bool>()) {
            errors.emplace_back(
                "meta section capabilities.mtp must be false when 'drafter/dflash2' section is "
                "present");
        }
    }

    const auto drafter_it = doc.find("drafter");
    if (drafter_it == doc.end() || !drafter_it->is_object()) {
        errors.emplace_back("meta section 'drafter' must be a JSON object when 'drafter/dflash2' "
                            "section is present");
        return;
    }
    const nlohmann::json& dr = *drafter_it;
    if (const auto type_it = dr.find("type"); type_it == dr.end() || !type_it->is_string() ||
                                              type_it->get_ref<const std::string&>() != "dflash2") {
        errors.emplace_back("meta section drafter.type must be 'dflash2'");
        return;
    }

    VerifiedDflash2Meta parsed;
    if (!verify_meta_dflash2_ints_and_flags(dr, find_meta_hf_text_cfg(doc), parsed, errors)) {
        return;
    }
    load_dflash2_meta_u64s(dr, parsed);

    const bool geom_ok = verify_meta_dflash2_geom(parsed.geom, parsed.vocab, errors);
    if (const bool fp_ok = verify_meta_dflash2_footprints(parsed, dflash2_sec, errors);
        geom_ok && fp_ok) {
        out_dflash2_meta = std::move(parsed);
    }
}

void verify_meta_drafter(const nlohmann::json& doc, std::span<const SectionEntry> active_sections,
                         std::optional<VerifiedDflash2Meta>& out_dflash2_meta,
                         std::vector<std::string>& errors) {
    const SectionEntry* mtp_sec = find_active_section(active_sections, kSectionDrafterMtp);
    const SectionEntry* dflash2_sec = find_active_section(active_sections, kSectionDrafterDflash2);
    const SectionEntry* vocab_sec = find_active_section(active_sections, kSectionDrafterVocab);

    if (mtp_sec == nullptr && dflash2_sec == nullptr && vocab_sec == nullptr) {
        verify_meta_drafter_absent(doc, errors);
        return;
    }
    if (mtp_sec != nullptr && (dflash2_sec != nullptr || vocab_sec != nullptr)) {
        errors.emplace_back(
            "file cannot contain both 'drafter/mtp' and 'drafter/dflash2'/'drafter/vocab' "
            "sections");
        return;
    }
    if (dflash2_sec != nullptr || vocab_sec != nullptr) {
        if (dflash2_sec == nullptr) {
            errors.emplace_back("'drafter/vocab' section requires a 'drafter/dflash2' section");
            return;
        }
        if (vocab_sec == nullptr) {
            errors.emplace_back("'drafter/dflash2' section requires a 'drafter/vocab' section");
            return;
        }
        verify_meta_drafter_dflash2(doc, *dflash2_sec, out_dflash2_meta, errors);
        return;
    }

    if (const auto caps_it = doc.find("capabilities");
        caps_it != doc.end() && caps_it->is_object()) {
        if (const auto mtp_it = caps_it->find("mtp");
            mtp_it == caps_it->end() || !mtp_it->is_boolean() || !mtp_it->get<bool>()) {
            errors.emplace_back(
                "meta section capabilities.mtp must be true when 'drafter/mtp' section is present");
        }
        if (const auto df_it = caps_it->find("dflash");
            df_it != caps_it->end() && df_it->is_boolean() && df_it->get<bool>()) {
            errors.emplace_back(
                "meta section capabilities.dflash must be false when 'drafter/mtp' section is "
                "present");
        }
    }

    const auto drafter_it = doc.find("drafter");
    if (drafter_it == doc.end() || !drafter_it->is_object()) {
        errors.emplace_back(
            "meta section 'drafter' must be a JSON object when 'drafter/mtp' section is present");
        return;
    }
    const nlohmann::json& dr = *drafter_it;

    if (const auto type_it = dr.find("type");
        type_it == dr.end() || !type_it->is_string() ||
        type_it->get_ref<const std::string&>() != "frozen_kv_mtp") {
        errors.emplace_back("meta section drafter.type must be 'frozen_kv_mtp'");
    }
    if (const auto mt_it = dr.find("model_type");
        mt_it == dr.end() || !mt_it->is_string() || mt_it->get_ref<const std::string&>().empty()) {
        errors.emplace_back("meta section drafter.model_type must be a non-empty string");
    }

    verify_meta_drafter_dims(dr, errors);
    verify_meta_drafter_scalars_and_codecs(dr, errors);
}

struct VerifiedVisionMeta {
    std::string vision_arch = "gemma4_vit";
    uint64_t num_layers = 0ULL;
    uint64_t hidden_size = 0ULL;
    uint64_t intermediate_size = 0ULL;
    uint64_t out_hidden_size = 0ULL;
    uint64_t in_channels = 3ULL;
    uint64_t patch_size = 0ULL;
    uint64_t spatial_merge_size = 0ULL;
    uint64_t temporal_patch_size = 0ULL;
    uint64_t num_position_embeddings = 0ULL;
    uint64_t non_layer_bytes = 0ULL;
    uint64_t position_embedding_size = 0ULL;
    bool standardize = false;
    uint64_t merger_offset = 0ULL;
    uint64_t merger_bytes = 0ULL;
    uint32_t encoder_borrow_pages = 0U;
    std::vector<uint64_t> layer_offsets;
    std::vector<uint64_t> layer_sizes;
};

struct VerifiedAudioMeta {
    uint64_t num_layers = 0ULL;
    uint64_t non_layer_bytes = 0ULL;
    bool use_clipped_linears = true;
    std::vector<uint64_t> layer_offsets;
    std::vector<uint64_t> layer_sizes;
};

struct VerifiedGemma4UnifiedMeta {
    uint64_t patch_dim = 0ULL;
    uint64_t mm_embed_dim = 0ULL;
    uint64_t mm_posemb_size = 0ULL;
    uint64_t output_proj_dims = 0ULL;
    uint64_t audio_embed_dim = 0ULL;
};

constexpr std::array<std::string_view, 11> kGemma4UnifiedTensorNames = {
    "model.vision_embedder.patch_ln1.weight",
    "model.vision_embedder.patch_ln1.bias",
    "model.vision_embedder.patch_dense.weight",
    "model.vision_embedder.patch_dense.bias",
    "model.vision_embedder.patch_ln2.weight",
    "model.vision_embedder.patch_ln2.bias",
    "model.vision_embedder.pos_embedding",
    "model.vision_embedder.pos_norm.weight",
    "model.vision_embedder.pos_norm.bias",
    "model.embed_vision.embedding_projection.weight",
    "model.embed_audio.embedding_projection.weight",
};

bool has_valid_positive_f64(const nlohmann::json& obj, std::string_view key) {
    const auto it = obj.find(key);
    if (it == obj.end() || it->is_boolean() || !it->is_number()) {
        return false;
    }
    const double val = it->get<double>();
    return std::isfinite(val) && val > 0.0;
}

bool has_capability_true(const nlohmann::json& doc, std::string_view key) {
    const auto caps_it = doc.find("capabilities");
    if (caps_it == doc.end() || !caps_it->is_object()) {
        return false;
    }
    const auto it = caps_it->find(key);
    return it != caps_it->end() && it->is_boolean() && it->get<bool>();
}

bool has_modality(const nlohmann::json& doc, std::string_view modality) {
    const auto mod_it = doc.find("modalities");
    if (mod_it == doc.end() || !mod_it->is_array()) {
        return false;
    }
    return std::ranges::any_of(*mod_it, [modality](const nlohmann::json& item) {
        return item.is_string() && item.get_ref<const std::string&>() == modality;
    });
}

void verify_meta_vision_absent(const nlohmann::json& doc, std::vector<std::string>& errors) {
    if (const auto vis_it = doc.find("vision_config"); vis_it != doc.end() && !vis_it->is_null()) {
        errors.emplace_back("meta section contains 'vision_config' metadata without a 'vision' or "
                            "'gemma4_unified' section");
    }
    if (has_capability_true(doc, "vision")) {
        errors.emplace_back(
            "meta section capabilities.vision is true without a 'vision' or 'gemma4_unified' "
            "section");
    }
}

void verify_meta_audio_absent(const nlohmann::json& doc, std::vector<std::string>& errors) {
    if (const auto aud_it = doc.find("audio_config"); aud_it != doc.end() && !aud_it->is_null()) {
        errors.emplace_back("meta section contains 'audio_config' metadata without an 'audio' or "
                            "'gemma4_unified' section");
    }
    if (has_capability_true(doc, "audio")) {
        errors.emplace_back(
            "meta section capabilities.audio is true without an 'audio' or 'gemma4_unified' "
            "section");
    }
}

bool verify_meta_gemma4_unified_vision_config(const nlohmann::json& doc,
                                              VerifiedGemma4UnifiedMeta& parsed,
                                              std::vector<std::string>& errors) {
    const auto vc_it = doc.find("vision_config");
    if (vc_it == doc.end() || !vc_it->is_object()) {
        errors.emplace_back(
            "meta section 'vision_config' must be a JSON object when 'gemma4_unified' section is "
            "present");
        return false;
    }
    const nlohmann::json& vc = *vc_it;

    constexpr std::array<std::string_view, 6> kPosKeys = {
        "patch_size",   "pooling_kernel_size", "max_soft_tokens",
        "mm_embed_dim", "mm_posemb_size",      "output_proj_dims",
    };
    bool ok = true;
    for (const std::string_view key : kPosKeys) {
        if (!has_valid_u64(vc, key, true)) {
            errors.push_back(
                std::format("meta section vision_config.{} must be a positive integer", key));
            ok = false;
        }
    }
    for (const std::string_view key : {"boi_token_id", "image_token_id", "eoi_token_id"}) {
        if (!has_valid_u64(vc, key, false)) {
            errors.push_back(
                std::format("meta section vision_config.{} must be a non-negative integer", key));
        }
    }
    for (const std::string_view key : {"layer_norm_eps", "rms_norm_eps"}) {
        if (!has_valid_positive_f64(vc, key)) {
            errors.push_back(
                std::format("meta section vision_config.{} must be a finite positive number", key));
        }
    }
    if (!ok) {
        return false;
    }

    uint64_t patch_size = 0ULL;
    uint64_t pooling_kernel_size = 0ULL;
    (void)parse_u64(vc.at("patch_size"), patch_size);
    (void)parse_u64(vc.at("pooling_kernel_size"), pooling_kernel_size);
    (void)parse_u64(vc.at("mm_embed_dim"), parsed.mm_embed_dim);
    (void)parse_u64(vc.at("mm_posemb_size"), parsed.mm_posemb_size);
    (void)parse_u64(vc.at("output_proj_dims"), parsed.output_proj_dims);

    uint64_t merged_patch = 0ULL;
    if (!checked_mul_u64(patch_size, pooling_kernel_size, merged_patch)) {
        errors.emplace_back("meta section vision_config patch dimension overflow");
        return false;
    }
    if (uint64_t patch_area = 0ULL; !checked_mul_u64(merged_patch, merged_patch, patch_area) ||
                                    !checked_mul_u64(patch_area, 3ULL, parsed.patch_dim)) {
        errors.emplace_back("meta section vision_config patch dimension overflow");
        return false;
    }
    return true;
}

bool verify_meta_gemma4_unified_audio_config(const nlohmann::json& doc,
                                             VerifiedGemma4UnifiedMeta& parsed,
                                             std::vector<std::string>& errors) {
    const auto ac_it = doc.find("audio_config");
    if (ac_it == doc.end() || !ac_it->is_object()) {
        errors.emplace_back(
            "meta section 'audio_config' must be a JSON object when 'gemma4_unified' section is "
            "present");
        return false;
    }
    const nlohmann::json& ac = *ac_it;

    constexpr std::array<std::string_view, 4> kPosKeys = {
        "audio_embed_dim",
        "audio_samples_per_token",
        "audio_seq_length",
        "sampling_rate",
    };
    bool ok = true;
    for (const std::string_view key : kPosKeys) {
        if (!has_valid_u64(ac, key, true)) {
            errors.push_back(
                std::format("meta section audio_config.{} must be a positive integer", key));
            ok = false;
        }
    }
    for (const std::string_view key : {"boa_token_id", "audio_token_id", "eoa_token_id"}) {
        if (!has_valid_u64(ac, key, false)) {
            errors.push_back(
                std::format("meta section audio_config.{} must be a non-negative integer", key));
        }
    }
    if (!has_valid_positive_f64(ac, "rms_norm_eps")) {
        errors.emplace_back(
            "meta section audio_config.rms_norm_eps must be a finite positive number");
    }
    if (!ok) {
        return false;
    }

    uint64_t samples_per_token = 0ULL;
    (void)parse_u64(ac.at("audio_embed_dim"), parsed.audio_embed_dim);
    (void)parse_u64(ac.at("audio_samples_per_token"), samples_per_token);
    if (samples_per_token != parsed.audio_embed_dim) {
        errors.push_back(
            std::format("meta section audio_config.audio_samples_per_token ({}) does not match "
                        "audio_embed_dim ({})",
                        samples_per_token, parsed.audio_embed_dim));
        return false;
    }
    return true;
}

void verify_meta_gemma4_unified(const nlohmann::json& doc,
                                std::optional<VerifiedGemma4UnifiedMeta>& out_unified_meta,
                                std::vector<std::string>& errors) {
    if (!has_capability_true(doc, "vision")) {
        errors.emplace_back(
            "meta section capabilities.vision must be true when 'gemma4_unified' section is "
            "present");
    }
    if (!has_capability_true(doc, "audio")) {
        errors.emplace_back(
            "meta section capabilities.audio must be true when 'gemma4_unified' section is "
            "present");
    }
    for (const std::string_view mod : {"text", "image", "audio"}) {
        if (!has_modality(doc, mod)) {
            errors.push_back(std::format(
                "meta section modalities must include '{}' when 'gemma4_unified' section is "
                "present",
                mod));
        }
    }

    VerifiedGemma4UnifiedMeta parsed;
    const bool vis_ok = verify_meta_gemma4_unified_vision_config(doc, parsed, errors);
    const bool aud_ok = verify_meta_gemma4_unified_audio_config(doc, parsed, errors);
    if (vis_ok && aud_ok) {
        out_unified_meta = parsed;
    }
}

struct SlabArraySpec {
    std::string_view cfg_name;
    uint64_t section_size = 0ULL;
    uint64_t num_layers = 0ULL;
    uint64_t non_layer_bytes = 0ULL;
    uint64_t recorded_max_layer_bytes = 0ULL;
};

void verify_meta_slab_array(const nlohmann::json& obj, const SlabArraySpec& spec,
                            std::vector<uint64_t>& out_offsets, std::vector<uint64_t>& out_sizes,
                            std::vector<std::string>& errors) {
    const auto offs_it = obj.find("layer_offsets");
    const auto sizes_it = obj.find("layer_sizes");
    if (offs_it == obj.end() || !offs_it->is_array() || offs_it->size() != spec.num_layers ||
        sizes_it == obj.end() || !sizes_it->is_array() || sizes_it->size() != spec.num_layers) {
        errors.push_back(
            std::format("meta section {}.layer_offsets and layer_sizes must be arrays of length {}",
                        spec.cfg_name, spec.num_layers));
        return;
    }

    out_offsets.reserve(static_cast<size_t>(spec.num_layers));
    out_sizes.reserve(static_cast<size_t>(spec.num_layers));
    uint64_t prev_end = spec.non_layer_bytes;
    uint64_t computed_max = 0ULL;
    for (size_t i = 0; i < static_cast<size_t>(spec.num_layers); ++i) {
        uint64_t off = 0ULL;
        uint64_t sz = 0ULL;
        if (!parse_u64((*offs_it)[i], off) || !parse_u64((*sizes_it)[i], sz) || sz == 0ULL) {
            errors.push_back(std::format(
                "meta section {} layer {} must have valid non-negative offset and positive size",
                spec.cfg_name, i));
            return;
        }
        if ((off % kWarpPlaneAlign) != 0ULL || (sz % kWarpPlaneAlign) != 0ULL) {
            errors.push_back(std::format(
                "meta section {} layer {} offset/size must be 256-byte aligned", spec.cfg_name, i));
            return;
        }
        if (off < prev_end || off > spec.section_size || sz > spec.section_size - off) {
            errors.push_back(std::format(
                "meta section {} layer {} slab [{}, {}) is out of bounds or overlapping "
                "(section size {})",
                spec.cfg_name, i, off, off + sz, spec.section_size));
            return;
        }
        out_offsets.push_back(off);
        out_sizes.push_back(sz);
        prev_end = off + sz;
        computed_max = std::max(computed_max, sz);
    }
    if (computed_max == 0ULL || computed_max != spec.recorded_max_layer_bytes) {
        errors.push_back(
            std::format("meta section {}.max_layer_bytes ({}) does not match max(layer_sizes) ({})",
                        spec.cfg_name, spec.recorded_max_layer_bytes, computed_max));
    }
}

bool verify_meta_audio_dims_and_flags(const nlohmann::json& ac, std::vector<std::string>& errors) {
    if (const auto kind_it = ac.find("kind"); kind_it == ac.end() || !kind_it->is_string() ||
                                              kind_it->get_ref<const std::string&>() != "mel128") {
        errors.emplace_back("meta section audio_config.kind must be 'mel128'");
    }

    constexpr std::array<std::string_view, 16> kPosU64Keys = {
        "num_layers",
        "hidden_size",
        "num_heads",
        "head_dim",
        "intermediate_size",
        "output_proj_dims",
        "audio_out_dim",
        "conv_kernel_size",
        "attention_chunk_size",
        "attention_context_left",
        "sampling_rate",
        "max_samples_16k",
        "max_soft_tokens",
        "audio_ms_per_token",
        "non_layer_bytes",
        "max_layer_bytes",
    };
    bool dims_ok = true;
    for (const std::string_view key : kPosU64Keys) {
        if (!has_valid_u64(ac, key, true)) {
            errors.push_back(
                std::format("meta section audio_config.{} must be a positive integer", key));
            dims_ok = false;
        }
    }
    for (const std::string_view key :
         {"attention_context_right", "boa_token_id", "audio_token_id", "eoa_token_id"}) {
        if (!has_valid_u64(ac, key, false)) {
            errors.push_back(
                std::format("meta section audio_config.{} must be a non-negative integer", key));
        }
    }
    const auto clip_it = ac.find("use_clipped_linears");
    const bool clip_ok = clip_it != ac.end() && clip_it->is_boolean() && clip_it->get<bool>();
    if (!clip_ok) {
        errors.emplace_back("meta section audio_config.use_clipped_linears must be true");
    }
    return dims_ok && clip_ok;
}

void verify_meta_audio_scalars_and_channels(const nlohmann::json& ac,
                                            std::vector<std::string>& errors) {
    for (const std::string_view key :
         {"attention_logit_cap", "gradient_clipping", "residual_weight", "rms_norm_eps"}) {
        if (!has_valid_positive_f64(ac, key)) {
            errors.push_back(
                std::format("meta section audio_config.{} must be a finite positive number", key));
        }
    }
    if (const auto inv_it = ac.find("attention_invalid_logits_value");
        inv_it == ac.end() || inv_it->is_boolean() || !inv_it->is_number() ||
        !std::isfinite(inv_it->get<double>())) {
        errors.emplace_back(
            "meta section audio_config.attention_invalid_logits_value must be a finite number");
    }
    const auto sc_it = ac.find("subsampling_conv_channels");
    if (sc_it == ac.end() || !sc_it->is_array() || sc_it->size() != 2U) {
        errors.emplace_back(
            "meta section audio_config.subsampling_conv_channels must be a 2-element array");
        return;
    }
    for (size_t i = 0U; i < 2U; ++i) {
        uint64_t ch = 0ULL;
        if (!parse_u64((*sc_it)[i], ch) || ch == 0ULL) {
            errors.push_back(std::format(
                "meta section audio_config.subsampling_conv_channels[{}] must be positive", i));
        }
    }
}

void verify_meta_audio(const nlohmann::json& doc, const SectionEntry& audio_sec,
                       std::optional<VerifiedAudioMeta>& out_audio_meta,
                       std::vector<std::string>& errors) {
    if (!has_capability_true(doc, "audio")) {
        errors.emplace_back(
            "meta section capabilities.audio must be true when 'audio' section is present");
    }
    if (!has_modality(doc, "audio")) {
        errors.emplace_back(
            "meta section modalities must include 'audio' when 'audio' section is present");
    }

    const auto ac_it = doc.find("audio_config");
    if (ac_it == doc.end() || !ac_it->is_object()) {
        errors.emplace_back(
            "meta section 'audio_config' must be a JSON object when 'audio' section is present");
        return;
    }
    const nlohmann::json& ac = *ac_it;

    const bool dims_and_clip_ok = verify_meta_audio_dims_and_flags(ac, errors);
    verify_meta_audio_scalars_and_channels(ac, errors);
    if (!dims_and_clip_ok) {
        return;
    }

    uint64_t num_layers = 0ULL;
    uint64_t non_layer_bytes = 0ULL;
    uint64_t max_layer_bytes = 0ULL;
    (void)parse_u64(ac.at("num_layers"), num_layers);
    (void)parse_u64(ac.at("non_layer_bytes"), non_layer_bytes);
    (void)parse_u64(ac.at("max_layer_bytes"), max_layer_bytes);
    if ((non_layer_bytes % kWarpPlaneAlign) != 0ULL || non_layer_bytes > audio_sec.size) {
        errors.push_back(std::format(
            "meta section audio_config.non_layer_bytes ({}) must be 256-byte aligned and <= "
            "audio section size ({})",
            non_layer_bytes, audio_sec.size));
        return;
    }

    VerifiedAudioMeta parsed;
    parsed.num_layers = num_layers;
    parsed.non_layer_bytes = non_layer_bytes;
    parsed.use_clipped_linears = true;
    const size_t prev_err_count = errors.size();
    verify_meta_slab_array(ac,
                           SlabArraySpec{
                               .cfg_name = "audio_config",
                               .section_size = audio_sec.size,
                               .num_layers = num_layers,
                               .non_layer_bytes = non_layer_bytes,
                               .recorded_max_layer_bytes = max_layer_bytes,
                           },
                           parsed.layer_offsets, parsed.layer_sizes, errors);
    if (errors.size() == prev_err_count) {
        out_audio_meta = std::move(parsed);
    }
}

void verify_meta_vision_slabs(const nlohmann::json& vc, uint64_t section_size, uint64_t num_layers,
                              uint64_t non_layer_bytes, uint64_t recorded_max_layer_bytes,
                              VerifiedVisionMeta& parsed, std::vector<std::string>& errors) {
    verify_meta_slab_array(vc,
                           SlabArraySpec{
                               .cfg_name = "vision_config",
                               .section_size = section_size,
                               .num_layers = num_layers,
                               .non_layer_bytes = non_layer_bytes,
                               .recorded_max_layer_bytes = recorded_max_layer_bytes,
                           },
                           parsed.layer_offsets, parsed.layer_sizes, errors);
}

void verify_meta_vision_capability_and_modality(const nlohmann::json& doc,
                                                std::vector<std::string>& errors) {
    if (!has_capability_true(doc, "vision")) {
        errors.emplace_back(
            "meta section capabilities.vision must be true when 'vision' section is present");
    }
    if (!has_modality(doc, "image")) {
        errors.emplace_back(
            "meta section modalities must include 'image' when 'vision' section is present");
    }
}

bool verify_meta_vision_config_scalars(const nlohmann::json& vc, std::vector<std::string>& errors,
                                       bool& out_standardize) {
    constexpr std::array<std::string_view, 11> kPosU64Keys = {
        "num_layers",        "hidden_size",     "num_heads",           "head_dim",
        "intermediate_size", "patch_size",      "pooling_kernel_size", "max_soft_tokens",
        "vision_out_dim",    "non_layer_bytes", "max_layer_bytes",
    };
    bool dims_ok = true;
    for (const std::string_view key : kPosU64Keys) {
        if (!has_valid_u64(vc, key, true)) {
            errors.push_back(
                std::format("meta section vision_config.{} must be a positive integer", key));
            dims_ok = false;
        }
    }
    for (const std::string_view key : {"boi_token_id", "image_token_id", "eoi_token_id"}) {
        if (!has_valid_u64(vc, key, false)) {
            errors.push_back(
                std::format("meta section vision_config.{} must be a non-negative integer", key));
        }
    }
    if (const auto rt_it = vc.find("rope_theta");
        rt_it == vc.end() || rt_it->is_boolean() || !rt_it->is_number() ||
        !std::isfinite(rt_it->get<double>()) || rt_it->get<double>() <= 0.0) {
        errors.emplace_back(
            "meta section vision_config.rope_theta must be a finite positive number");
    }
    const auto std_it = vc.find("standardize");
    const bool std_ok = std_it != vc.end() && std_it->is_boolean();
    if (!std_ok) {
        errors.emplace_back("meta section vision_config.standardize must be a boolean");
    } else {
        out_standardize = std_it->get<bool>();
    }
    if (const auto clip_it = vc.find("use_clipped_linears");
        clip_it == vc.end() || !clip_it->is_boolean() || clip_it->get<bool>()) {
        errors.emplace_back("meta section vision_config.use_clipped_linears must be false");
    }
    const auto fused_it = vc.find("fused_projections");
    const bool fused_ok = fused_it != vc.end() && fused_it->is_boolean() && fused_it->get<bool>();
    if (!fused_ok) {
        errors.emplace_back("meta section vision_config.fused_projections must be true");
    }
    return dims_ok && std_ok && fused_ok;
}

bool verify_meta_qwen_vit_edge_bounds(const nlohmann::json& vc, std::vector<std::string>& errors) {
    uint64_t shortest_edge = 0ULL;
    uint64_t longest_edge = 0ULL;
    bool has_short = false;
    bool has_long = false;
    bool ok = true;
    if (const auto it = vc.find("shortest_edge"); it != vc.end() && !it->is_null()) {
        if (!parse_u64(*it, shortest_edge) || shortest_edge == 0ULL) {
            errors.emplace_back(
                "meta section vision_config.shortest_edge must be a positive integer");
            ok = false;
        } else {
            has_short = true;
        }
    }
    if (const auto it = vc.find("longest_edge"); it != vc.end() && !it->is_null()) {
        if (!parse_u64(*it, longest_edge) || longest_edge == 0ULL) {
            errors.emplace_back(
                "meta section vision_config.longest_edge must be a positive integer");
            ok = false;
        } else {
            has_long = true;
        }
    }
    if (has_short && has_long && shortest_edge > longest_edge) {
        errors.emplace_back(
            "meta section vision_config.shortest_edge must be <= vision_config.longest_edge");
        ok = false;
    }
    return ok;
}

bool verify_meta_qwen_vit_scalars(const nlohmann::json& vc, std::vector<std::string>& errors) {
    constexpr std::array<std::string_view, 15> kPosU64Keys = {
        "num_layers",
        "hidden_size",
        "num_heads",
        "head_dim",
        "intermediate_size",
        "out_hidden_size",
        "patch_size",
        "spatial_merge_size",
        "temporal_patch_size",
        "num_position_embeddings",
        "non_layer_bytes",
        "max_layer_bytes",
        "merger_offset",
        "merger_bytes",
        "encoder_borrow_pages",
    };
    bool ok = true;
    for (const std::string_view key : kPosU64Keys) {
        if (!has_valid_u64(vc, key, true)) {
            errors.push_back(
                std::format("meta section vision_config.{} must be a positive integer", key));
            ok = false;
        }
    }
    if (const auto ch_it = vc.find("in_channels");
        ch_it != vc.end() && !ch_it->is_null() && !has_valid_u64(vc, "in_channels", true)) {
        errors.emplace_back("meta section vision_config.in_channels must be a positive integer");
        ok = false;
    }
    if (const auto rt_it = vc.find("rope_theta");
        rt_it != vc.end() && !rt_it->is_null() && !has_valid_positive_f64(vc, "rope_theta")) {
        errors.emplace_back(
            "meta section vision_config.rope_theta must be a finite positive number");
        ok = false;
    }
    if (!verify_meta_qwen_vit_edge_bounds(vc, errors)) {
        ok = false;
    }
    for (const std::string_view key :
         {"vision_start_token_id", "vision_end_token_id", "image_token_id"}) {
        if (const auto it = vc.find(key);
            it != vc.end() && !it->is_null() && !has_valid_u64(vc, key, false)) {
            errors.push_back(
                std::format("meta section vision_config.{} must be a non-negative integer", key));
            ok = false;
        }
    }
    if (!ok) {
        return false;
    }

    uint64_t hidden_size = 0ULL;
    uint64_t num_heads = 0ULL;
    uint64_t head_dim = 0ULL;
    uint64_t num_pos_emb = 0ULL;
    uint64_t borrow_pages = 0ULL;
    (void)parse_u64(vc.at("hidden_size"), hidden_size);
    (void)parse_u64(vc.at("num_heads"), num_heads);
    (void)parse_u64(vc.at("head_dim"), head_dim);
    (void)parse_u64(vc.at("num_position_embeddings"), num_pos_emb);
    (void)parse_u64(vc.at("encoder_borrow_pages"), borrow_pages);
    if (uint64_t expected_hidden = 0ULL; !checked_mul_u64(num_heads, head_dim, expected_hidden) ||
                                         expected_hidden != hidden_size ||
                                         (head_dim % 4ULL) != 0ULL) {
        errors.emplace_back(
            "meta section vision_config requires num_heads * head_dim == hidden_size and "
            "head_dim % 4 == 0");
        return false;
    }
    if (!json_helpers::is_positive_perfect_square(num_pos_emb)) {
        errors.push_back(std::format(
            "meta section vision_config.num_position_embeddings ({}) must be a positive perfect "
            "square",
            num_pos_emb));
        return false;
    }
    if (borrow_pages > std::numeric_limits<uint32_t>::max()) {
        errors.emplace_back("meta section vision_config.encoder_borrow_pages exceeds uint32");
        return false;
    }
    return true;
}

void verify_meta_qwen_vit(const nlohmann::json& vc, const SectionEntry& vision_sec,
                          std::optional<VerifiedVisionMeta>& out_vision_meta,
                          std::vector<std::string>& errors) {
    if (!verify_meta_qwen_vit_scalars(vc, errors)) {
        return;
    }

    uint64_t num_layers = 0ULL;
    uint64_t hidden_size = 0ULL;
    uint64_t intermediate_size = 0ULL;
    uint64_t out_hidden_size = 0ULL;
    uint64_t in_channels = 3ULL;
    uint64_t patch_size = 0ULL;
    uint64_t spatial_merge_size = 0ULL;
    uint64_t temporal_patch_size = 0ULL;
    uint64_t num_position_embeddings = 0ULL;
    uint64_t non_layer_bytes = 0ULL;
    uint64_t max_layer_bytes = 0ULL;
    uint64_t merger_offset = 0ULL;
    uint64_t merger_bytes = 0ULL;
    uint64_t borrow_pages = 0ULL;
    (void)parse_u64(vc.at("num_layers"), num_layers);
    (void)parse_u64(vc.at("hidden_size"), hidden_size);
    (void)parse_u64(vc.at("intermediate_size"), intermediate_size);
    (void)parse_u64(vc.at("out_hidden_size"), out_hidden_size);
    if (const auto ch_it = vc.find("in_channels"); ch_it != vc.end() && !ch_it->is_null()) {
        (void)parse_u64(*ch_it, in_channels);
    }
    (void)parse_u64(vc.at("patch_size"), patch_size);
    (void)parse_u64(vc.at("spatial_merge_size"), spatial_merge_size);
    (void)parse_u64(vc.at("temporal_patch_size"), temporal_patch_size);
    (void)parse_u64(vc.at("num_position_embeddings"), num_position_embeddings);
    (void)parse_u64(vc.at("non_layer_bytes"), non_layer_bytes);
    (void)parse_u64(vc.at("max_layer_bytes"), max_layer_bytes);
    (void)parse_u64(vc.at("merger_offset"), merger_offset);
    (void)parse_u64(vc.at("merger_bytes"), merger_bytes);
    (void)parse_u64(vc.at("encoder_borrow_pages"), borrow_pages);

    if ((non_layer_bytes % kWarpPlaneAlign) != 0ULL || non_layer_bytes > vision_sec.size) {
        errors.push_back(std::format(
            "meta section vision_config.non_layer_bytes ({}) must be 256-byte aligned and <= "
            "vision section size ({})",
            non_layer_bytes, vision_sec.size));
        return;
    }

    VerifiedVisionMeta parsed;
    parsed.vision_arch = "qwen_vit";
    parsed.num_layers = num_layers;
    parsed.hidden_size = hidden_size;
    parsed.intermediate_size = intermediate_size;
    parsed.out_hidden_size = out_hidden_size;
    parsed.in_channels = in_channels;
    parsed.patch_size = patch_size;
    parsed.spatial_merge_size = spatial_merge_size;
    parsed.temporal_patch_size = temporal_patch_size;
    parsed.num_position_embeddings = num_position_embeddings;
    parsed.non_layer_bytes = non_layer_bytes;
    parsed.merger_offset = merger_offset;
    parsed.merger_bytes = merger_bytes;
    parsed.encoder_borrow_pages = static_cast<uint32_t>(borrow_pages);

    const size_t prev_err_count = errors.size();
    verify_meta_vision_slabs(vc, vision_sec.size, num_layers, non_layer_bytes, max_layer_bytes,
                             parsed, errors);
    if (errors.size() != prev_err_count) {
        return;
    }

    const uint64_t last_layer_end = parsed.layer_offsets.back() + parsed.layer_sizes.back();
    if ((merger_offset % kWarpPlaneAlign) != 0ULL || (merger_bytes % kWarpPlaneAlign) != 0ULL) {
        errors.emplace_back(
            "meta section vision_config merger_offset/merger_bytes must be 256-byte aligned");
        return;
    }
    if (merger_offset < last_layer_end || merger_offset > vision_sec.size ||
        merger_bytes > vision_sec.size - merger_offset) {
        errors.push_back(std::format(
            "meta section vision_config merger slab [{}, {}) is out of bounds or overlapping "
            "(last layer end {}, section size {})",
            merger_offset, merger_offset + merger_bytes, last_layer_end, vision_sec.size));
        return;
    }
    out_vision_meta = std::move(parsed);
}

// Validates optional vision/audio metadata against 'vision'/'audio' or
// 'gemma4_unified' (UnifiedEmbedder), rejecting files that mix them.
void verify_meta_vision(const nlohmann::json& doc, uint32_t arch_id,
                        std::span<const SectionEntry> active_sections,
                        std::optional<VerifiedVisionMeta>& out_vision_meta,
                        std::optional<VerifiedAudioMeta>& out_audio_meta,
                        std::optional<VerifiedGemma4UnifiedMeta>& out_unified_meta,
                        std::vector<std::string>& errors) {
    const SectionEntry* vision_sec = find_active_section(active_sections, kSectionVision);
    const SectionEntry* audio_sec = find_active_section(active_sections, kSectionAudio);
    const SectionEntry* unified_sec = find_active_section(active_sections, kSectionGemma4Unified);
    if (vision_sec != nullptr && unified_sec != nullptr) {
        errors.emplace_back("file cannot contain both 'vision' and 'gemma4_unified' sections");
        return;
    }
    if (audio_sec != nullptr && unified_sec != nullptr) {
        errors.emplace_back("file cannot contain both 'audio' and 'gemma4_unified' sections");
        return;
    }
    if (unified_sec != nullptr) {
        verify_meta_gemma4_unified(doc, out_unified_meta, errors);
        return;
    }
    if (audio_sec == nullptr) {
        verify_meta_audio_absent(doc, errors);
    } else {
        verify_meta_audio(doc, *audio_sec, out_audio_meta, errors);
    }
    if (vision_sec == nullptr) {
        verify_meta_vision_absent(doc, errors);
        return;
    }

    verify_meta_vision_capability_and_modality(doc, errors);

    const auto vc_it = doc.find("vision_config");
    if (vc_it == doc.end() || !vc_it->is_object()) {
        errors.emplace_back(
            "meta section 'vision_config' must be a JSON object when 'vision' section is present");
        return;
    }
    const nlohmann::json& vc = *vc_it;

    std::string vision_arch = "gemma4_vit";
    if (const auto va_it = vc.find("vision_arch"); va_it != vc.end() && !va_it->is_null()) {
        if (!va_it->is_string()) {
            errors.emplace_back("meta section vision_config.vision_arch must be a string");
            return;
        }
        vision_arch = va_it->get<std::string>();
    }

    if (const bool is_qwen4 = (arch_id == static_cast<uint32_t>(WarpArchId::QWEN4EXP)); is_qwen4) {
        if (vision_arch != "qwen_vit") {
            errors.push_back(std::format(
                "meta section vision_config.vision_arch '{}' must be 'qwen_vit' for arch '{}'",
                vision_arch, warp_arch_name(WarpArchId::QWEN4EXP)));
            return;
        }
        verify_meta_qwen_vit(vc, *vision_sec, out_vision_meta, errors);
        return;
    }
    if (vision_arch != "gemma4_vit") {
        errors.push_back(
            std::format("meta section vision_config.vision_arch '{}' is unsupported for arch '{}'",
                        vision_arch, warp_arch_name(static_cast<WarpArchId>(arch_id))));
        return;
    }

    bool standardize = false;
    if (!verify_meta_vision_config_scalars(vc, errors, standardize)) {
        return;
    }

    uint64_t pos_emb_size = 0ULL;
    if (const auto pos_it = vc.find("position_embedding_size");
        pos_it != vc.end() && !pos_it->is_null() &&
        (!parse_u64(*pos_it, pos_emb_size) || pos_emb_size == 0ULL)) {
        errors.emplace_back(
            "meta section vision_config.position_embedding_size must be a positive integer");
        return;
    }

    uint64_t num_layers = 0ULL;
    uint64_t non_layer_bytes = 0ULL;
    uint64_t max_layer_bytes = 0ULL;
    (void)parse_u64(vc.at("num_layers"), num_layers);
    (void)parse_u64(vc.at("non_layer_bytes"), non_layer_bytes);
    (void)parse_u64(vc.at("max_layer_bytes"), max_layer_bytes);
    if ((non_layer_bytes % kWarpPlaneAlign) != 0ULL || non_layer_bytes > vision_sec->size) {
        errors.push_back(std::format(
            "meta section vision_config.non_layer_bytes ({}) must be 256-byte aligned and <= "
            "vision section size ({})",
            non_layer_bytes, vision_sec->size));
        return;
    }

    VerifiedVisionMeta parsed;
    parsed.vision_arch = "gemma4_vit";
    parsed.num_layers = num_layers;
    parsed.non_layer_bytes = non_layer_bytes;
    parsed.position_embedding_size = pos_emb_size;
    parsed.standardize = standardize;
    const size_t prev_err_count = errors.size();
    verify_meta_vision_slabs(vc, vision_sec->size, num_layers, non_layer_bytes, max_layer_bytes,
                             parsed, errors);
    if (errors.size() == prev_err_count) {
        out_vision_meta = std::move(parsed);
    }
}

struct VerifiedPleMeta {
    uint64_t row_count = 0ULL;
};

struct VerifiedMetaOutputs {
    std::optional<size_t> readout_code_count;
    std::optional<VerifiedDflash2Meta> dflash2_meta;
    std::optional<VerifiedVisionMeta> vision_meta;
    std::optional<VerifiedAudioMeta> audio_meta;
    std::optional<VerifiedGemma4UnifiedMeta> unified_meta;
    std::optional<VerifiedPleMeta> ple_meta;
};

void verify_meta_tokenizer(const nlohmann::json& doc, std::span<const SectionEntry> active_sections,
                           std::vector<std::string>& errors) {
    const auto tf_it = doc.find("tokenizer_format");
    if (tf_it == doc.end() || tf_it->is_null()) {
        return;
    }
    if (!tf_it->is_string()) {
        errors.emplace_back("meta section tokenizer_format must be a string");
        return;
    }
    if (const std::string_view fmt = tf_it->get_ref<const std::string&>();
        fmt != "hf_tokenizer_json" && fmt != "tiktoken") {
        errors.push_back(std::format(
            "meta section tokenizer_format '{}' must be 'hf_tokenizer_json' or 'tiktoken'", fmt));
        return;
    }
    const SectionEntry* tok_sec = find_active_section(active_sections, "tokenizer");
    if (tok_sec == nullptr) {
        errors.emplace_back("meta section specifies tokenizer_format without a 'tokenizer' "
                            "section");
        return;
    }
    if (tok_sec->alignment != kWarpAlign4K) {
        errors.push_back(std::format("tokenizer section must use ALIGN_4K alignment (got {})",
                                     tok_sec->alignment));
    }
}

bool verify_meta_ple_dims(const nlohmann::json& ple_obj, std::vector<std::string>& errors) {
    constexpr std::array<std::string_view, 6> kPosU64Keys = {
        "ple_embed_dim",
        "ple_conv_kernel_size",
        "heads_per_ngram",
        "ngram_vocab_size_base",
        "make_ngram_vocab_size_divisible_by",
        "row_count",
    };
    bool ok = true;
    for (const std::string_view key : kPosU64Keys) {
        if (!has_valid_u64(ple_obj, key, true)) {
            errors.push_back(std::format("meta section ple.{} must be a positive integer", key));
            ok = false;
        }
    }
    uint64_t ngram_size = 0ULL;
    if (!ple_obj.contains("ngram_size") || !parse_u64(ple_obj.at("ngram_size"), ngram_size) ||
        ngram_size < 2ULL) {
        errors.emplace_back("meta section ple.ngram_size must be an integer >= 2");
        return false;
    }
    if (!ok) {
        return false;
    }
    uint64_t ple_embed_dim = 0ULL;
    uint64_t heads_per_ngram = 0ULL;
    (void)parse_u64(ple_obj.at("ple_embed_dim"), ple_embed_dim);
    (void)parse_u64(ple_obj.at("heads_per_ngram"), heads_per_ngram);
    uint64_t expected_embed_dim = 0ULL;
    if (uint64_t total_heads = 0ULL;
        !checked_mul_u64(ngram_size - 1ULL, heads_per_ngram, total_heads) ||
        !checked_mul_u64(total_heads, static_cast<uint64_t>(ple::kPleRowDim), expected_embed_dim)) {
        errors.emplace_back(
            "meta section ple.(ngram_size - 1) * heads_per_ngram * row_dim overflows uint64");
        return false;
    }
    if (expected_embed_dim != ple_embed_dim) {
        errors.push_back(std::format("meta section ple.ple_embed_dim ({}) does not match "
                                     "(ngram_size - 1) * heads_per_ngram * {} ({})",
                                     ple_embed_dim, ple::kPleRowDim, expected_embed_dim));
        return false;
    }
    return true;
}

void verify_meta_ple_ids_and_seeds(const nlohmann::json& ple_obj,
                                   std::vector<std::string>& errors) {
    for (const std::string_view key : {"seed", "eos_token_id"}) {
        if (!has_valid_u64(ple_obj, key, false)) {
            errors.push_back(
                std::format("meta section ple.{} must be a non-negative integer", key));
        }
    }
    const auto lids_it = ple_obj.find("ple_layer_ids");
    if (lids_it == ple_obj.end() || !lids_it->is_array() || lids_it->empty()) {
        errors.emplace_back(
            "meta section ple.ple_layer_ids must be a non-empty array of positive integers");
        return;
    }
    for (size_t i = 0U; i < lids_it->size(); ++i) {
        if (uint64_t lid = 0ULL; !parse_u64((*lids_it)[i], lid) || lid == 0ULL) {
            errors.push_back(
                std::format("meta section ple.ple_layer_ids[{}] must be a positive integer", i));
        }
    }
}

bool verify_meta_ple_codec_and_layout(const nlohmann::json& ple_obj,
                                      std::vector<std::string>& errors) {
    if (const auto rd_it = ple_obj.find("row_dim"); rd_it != ple_obj.end() && !rd_it->is_null()) {
        if (uint64_t row_dim = 0ULL; !parse_u64(*rd_it, row_dim) || row_dim != ple::kPleRowDim) {
            errors.push_back(
                std::format("meta section ple.row_dim must equal {}", ple::kPleRowDim));
        }
    }
    if (const auto codec_it = ple_obj.find("codec");
        codec_it != ple_obj.end() && !codec_it->is_null() &&
        (!codec_it->is_string() ||
         codec_it->get_ref<const std::string&>() != warp_codec_name(WarpCodec::IQ4_NL_ROW))) {
        errors.emplace_back("meta section ple.codec must be 'IQ4_NL_ROW'");
    }
    if (const auto meth_it = ple_obj.find("iq4_nl_scale_method");
        meth_it != ple_obj.end() && !meth_it->is_null() &&
        (!meth_it->is_string() || meth_it->get_ref<const std::string&>() != kWarpPleScaleMethod)) {
        errors.emplace_back("meta section ple.iq4_nl_scale_method must be 'l2_refined'");
    }
    const auto lay_it = ple_obj.find("ple_layout");
    if (lay_it == ple_obj.end() || !lay_it->is_string()) {
        errors.emplace_back("meta section ple.ple_layout must be a string");
        return false;
    }
    if (lay_it->get_ref<const std::string&>() != kWarpPleDiskLayout) {
        errors.push_back(std::format("meta section ple.ple_layout '{}' must be '{}'",
                                     lay_it->get_ref<const std::string&>(), kWarpPleDiskLayout));
        return false;
    }
    return true;
}

void verify_meta_ple_fields(const nlohmann::json& ple_obj,
                            std::optional<VerifiedPleMeta>& out_ple_meta,
                            std::vector<std::string>& errors) {
    const bool dims_ok = verify_meta_ple_dims(ple_obj, errors);
    verify_meta_ple_ids_and_seeds(ple_obj, errors);
    if (const bool layout_ok = verify_meta_ple_codec_and_layout(ple_obj, errors);
        dims_ok && layout_ok) {
        uint64_t row_count = 0ULL;
        (void)parse_u64(ple_obj.at("row_count"), row_count);
        out_ple_meta = VerifiedPleMeta{.row_count = row_count};
    }
}

void verify_meta_ple(const nlohmann::json& doc, std::span<const SectionEntry> active_sections,
                     std::optional<VerifiedPleMeta>& out_ple_meta,
                     std::vector<std::string>& errors) {
    if (find_active_section(active_sections, kSectionPle) == nullptr) {
        if (const auto ple_it = doc.find("ple"); ple_it != doc.end() && !ple_it->is_null()) {
            errors.emplace_back("meta section contains 'ple' metadata without a 'ple' section");
        }
        if (has_capability_true(doc, "ple")) {
            errors.emplace_back("meta section capabilities.ple is true without a 'ple' section");
        }
        return;
    }

    if (const auto caps_it = doc.find("capabilities");
        caps_it != doc.end() && caps_it->is_object() && !has_capability_true(doc, "ple")) {
        errors.emplace_back(
            "meta section capabilities.ple must be true when 'ple' section is present");
    }

    const auto ple_it = doc.find("ple");
    if (ple_it == doc.end() || !ple_it->is_object()) {
        errors.emplace_back(
            "meta section 'ple' must be a JSON object when 'ple' section is present");
        return;
    }
    verify_meta_ple_fields(*ple_it, out_ple_meta, errors);
}

void verify_meta_section(int fd, const SectionEntry& meta_sec, uint32_t arch_id,
                         std::span<const SectionEntry> active_sections,
                         VerifiedMetaOutputs& out_meta, std::vector<std::string>& errors) {
    auto meta_text = read_section_text_fd(fd, meta_sec);
    if (!meta_text.ok()) {
        errors.push_back(std::move(meta_text.error));
        return;
    }
    const nlohmann::json doc = nlohmann::json::parse(*meta_text.value, nullptr, false);
    if (doc.is_discarded() || !doc.is_object()) {
        errors.emplace_back("meta section is not a valid JSON object");
        return;
    }
    const auto sv_it = doc.find("schema_version");
    if (uint64_t sv = 0; sv_it == doc.end() || !parse_u64(*sv_it, sv) || sv != kMetaSchemaVersion) {
        errors.emplace_back("meta section schema_version must be 1");
    }
    if (const auto mid_it = doc.find("model_id"); mid_it == doc.end() || !mid_it->is_string() ||
                                                  mid_it->get_ref<const std::string&>().empty()) {
        errors.emplace_back("meta section model_id must be a non-empty string");
    }
    const std::string_view expected_arch = warp_arch_name(static_cast<WarpArchId>(arch_id));
    if (const auto arch_it = doc.find("arch");
        arch_it == doc.end() || !arch_it->is_string() ||
        arch_it->get_ref<const std::string&>() != expected_arch) {
        errors.push_back(
            std::format("meta section arch does not match header arch '{}'", expected_arch));
    }
    verify_meta_tokenizer(doc, active_sections, errors);
    verify_meta_embed_and_readout(doc, active_sections, out_meta.readout_code_count, errors);
    verify_meta_drafter(doc, active_sections, out_meta.dflash2_meta, errors);
    verify_meta_vision(doc, arch_id, active_sections, out_meta.vision_meta, out_meta.audio_meta,
                       out_meta.unified_meta, errors);
    verify_meta_ple(doc, active_sections, out_meta.ple_meta, errors);
    const auto fp_it = doc.find("footprint");
    if (fp_it == doc.end() || !fp_it->is_object()) {
        errors.emplace_back("meta section footprint must be a JSON object");
        return;
    }
    if (fp_it->size() != active_sections.size()) {
        errors.push_back(
            std::format("meta section footprint entry count ({}) does not match section count ({})",
                        fp_it->size(), active_sections.size()));
    }
    for (const SectionEntry& sec : active_sections) {
        const std::string sec_name(section_entry_name(sec));
        const auto entry_it = fp_it->find(sec_name);
        if (entry_it == fp_it->end()) {
            errors.push_back(
                std::format("meta section footprint is missing section '{}'", sec_name));
            continue;
        }
        if (uint64_t recorded_size = 0;
            !parse_u64(*entry_it, recorded_size) || recorded_size != sec.size) {
            errors.push_back(std::format(
                "meta section footprint size mismatch for section '{}' (expected {}, got {})",
                sec_name, sec.size, entry_it->dump()));
        }
    }
}

void verify_tensor_index_section(int fd, const SectionEntry& index_sec,
                                 std::span<const SectionEntry> active_sections,
                                 VerifyReport& report, std::optional<WarpTensorIndex>& out_index) {
    auto idx_text = read_section_text_fd(fd, index_sec);
    if (!idx_text.ok()) {
        report.errors.push_back(std::move(idx_text.error));
        return;
    }
    auto parsed = parse_tensor_index(*idx_text.value);
    if (!parsed.ok()) {
        report.errors.push_back(std::move(parsed.error));
        return;
    }
    report.tensor_count = parsed.value->tensors.size();
    if (auto valid_idx = validate_tensor_index(*parsed.value, active_sections); !valid_idx.ok()) {
        report.errors.push_back(std::move(valid_idx.error));
        return;
    }
    out_index = std::move(*parsed.value);
}

struct NonFiniteBf16Hit {
    size_t elem_index = 0;
    uint16_t raw_bits = 0;
};

std::optional<NonFiniteBf16Hit>
find_non_finite_bf16_index(std::span<const std::byte> chunk) noexcept {
    const size_t elems = chunk.size() / sizeof(uint16_t);
    for (size_t i = 0; i < elems; ++i) {
        uint16_t raw = 0U;
        const size_t byte_off = i * 2U;
        std::memcpy(&raw, chunk.subspan(byte_off, 2U).data(), sizeof(raw));
        if ((raw & 0x7F80U) == 0x7F80U) {
            return NonFiniteBf16Hit{.elem_index = i, .raw_bits = raw};
        }
    }
    return std::nullopt;
}

Result<bool> scan_bf16_tensor_chunks(int fd, const SectionEntry& sec, const WarpTensorDesc& desc,
                                     std::string_view label, std::vector<std::byte>& buf) {
    const uint64_t total_bytes = desc.data_size;
    if ((total_bytes % sizeof(uint16_t)) != 0ULL) {
        return Result<bool>::failure(std::format(
            "{} tensor '{}' byte size {} is not a multiple of 2", label, desc.name, total_bytes));
    }
    const auto need = static_cast<size_t>(std::min<uint64_t>(kVerifyChunkBytes, total_bytes));
    const size_t chunk_cap = need - (need % sizeof(uint16_t));
    if (chunk_cap == 0U) {
        return Result<bool>::success(true);
    }
    if (buf.size() < chunk_cap) {
        buf.resize(chunk_cap);
    }

    const uint64_t base_off = sec.offset + desc.data_offset;
    uint64_t done = 0ULL;
    while (done < total_bytes) {
        const auto chunk = static_cast<size_t>(std::min<uint64_t>(total_bytes - done, chunk_cap));
        if (int err = 0; !read_exact_pread(fd, buf.data(), chunk, base_off + done, err)) {
            const std::string detail = (err != 0) ? std::strerror(err) : "unexpected EOF";
            return Result<bool>::failure(
                std::format("failed reading {} tensor '{}': {}", label, desc.name, detail));
        }
        if (const auto hit =
                find_non_finite_bf16_index(std::span<const std::byte>(buf.data(), chunk));
            hit.has_value()) {
            const uint64_t elem_idx = (done / sizeof(uint16_t)) + hit->elem_index;
            return Result<bool>::failure(
                std::format("{} tensor '{}' contains non-finite BF16 element 0x{:04X} at index {} "
                            "(file offset {})",
                            label, desc.name, hit->raw_bits, elem_idx,
                            base_off + done + (hit->elem_index * sizeof(uint16_t))));
        }
        done += chunk;
    }
    return Result<bool>::success(true);
}

void verify_readout_section(int fd, std::span<const SectionEntry> active_sections,
                            const std::optional<WarpTensorIndex>& index,
                            std::optional<size_t> meta_readout_code_count, bool full_mode,
                            std::vector<std::byte>& buf, std::vector<std::string>& errors) {
    const SectionEntry* readout_sec = find_active_section(active_sections, "readout");
    if (readout_sec == nullptr) {
        return;
    }
    if (readout_sec->alignment != kWarpAlign4K) {
        errors.push_back(std::format("readout section must use ALIGN_4K alignment (got {})",
                                     readout_sec->alignment));
    }
    if (!index.has_value()) {
        if (find_active_section(active_sections, "tensors.index") == nullptr) {
            errors.emplace_back("readout section requires tensors.index");
        }
        return;
    }

    const WarpTensorDesc* readout_desc = nullptr;
    size_t readout_count = 0U;
    for (const WarpTensorDesc& desc : index->tensors) {
        if (desc.section == "readout") {
            readout_desc = &desc;
            ++readout_count;
        }
    }
    if (readout_count != 1U || readout_desc == nullptr) {
        errors.push_back(std::format(
            "readout section must contain exactly one tensor in tensors.index (found {})",
            readout_count));
        return;
    }
    if (readout_desc->codec != WarpCodec::BF16) {
        errors.push_back(std::format("readout tensor '{}' must have codec BF16 (got '{}')",
                                     readout_desc->name, warp_codec_name(readout_desc->codec)));
        return;
    }
    if (readout_desc->shape.size() != 2U) {
        errors.push_back(std::format("readout tensor '{}' must be 2D (got {}D)", readout_desc->name,
                                     readout_desc->shape.size()));
        return;
    }
    if (readout_desc->data_offset != 0ULL || readout_desc->data_size != readout_sec->size) {
        errors.push_back(
            std::format("readout tensor '{}' must span [0, {}) in readout section (got [{}, {}))",
                        readout_desc->name, readout_sec->size, readout_desc->data_offset,
                        readout_desc->data_offset + readout_desc->data_size));
        return;
    }
    if (meta_readout_code_count.has_value() && *meta_readout_code_count != readout_desc->shape[0]) {
        errors.push_back(std::format(
            "meta section readout_codes count ({}) does not match readout tensor '{}' row count "
            "({})",
            *meta_readout_code_count, readout_desc->name, readout_desc->shape[0]));
        return;
    }
    if (!full_mode) {
        return;
    }

    if (auto res = scan_bf16_tensor_chunks(fd, *readout_sec, *readout_desc, "readout", buf);
        !res.ok()) {
        errors.push_back(std::move(res.error));
    }
    (void)::posix_fadvise(fd, static_cast<off_t>(readout_sec->offset),
                          static_cast<off_t>(readout_sec->stored_size), POSIX_FADV_DONTNEED);
}

Result<bool> verify_nvfp4_scale_range(int fd, uint64_t file_offset, uint64_t byte_len,
                                      std::string_view label, std::vector<std::byte>& buf) {
    const auto need = static_cast<size_t>(std::min<uint64_t>(kVerifyChunkBytes, byte_len));
    if (buf.size() < need) {
        buf.resize(need);
    }
    uint64_t done = 0ULL;
    while (done < byte_len) {
        const auto chunk = static_cast<size_t>(std::min<uint64_t>(byte_len - done, need));
        if (int err = 0; !read_exact_pread(fd, buf.data(), chunk, file_offset + done, err)) {
            const std::string detail = (err != 0) ? std::strerror(err) : "unexpected EOF";
            return Result<bool>::failure(
                std::format("failed reading NVFP4_PLANES scales for {}: {}", label, detail));
        }
        for (size_t i = 0; i < chunk; ++i) {
            if (const auto b = std::to_integer<uint8_t>(buf[i]); b > kWarpNvfp4ScaleMax) {
                const uint64_t rel_off = done + i;
                return Result<bool>::failure(std::format(
                    "NVFP4_PLANES {} contains forbidden UE4M3 scale byte 0x{:02X} (> 0x7E) at "
                    "scales offset {} (file offset {})",
                    label, b, rel_off, file_offset + rel_off));
            }
        }
        done += chunk;
    }
    return Result<bool>::success(true);
}

void verify_moe_prof_section(int fd, const SectionEntry* prof_sec,
                             const MoeExpertBlobLayout& layout, std::vector<std::string>& errors) {
    if (prof_sec == nullptr) {
        errors.emplace_back("MoE file with 'experts.layout' is missing required 'experts.prof' "
                            "section");
        return;
    }
    if (prof_sec->alignment != kWarpAlign4K) {
        errors.push_back(std::format("experts.prof section must use ALIGN_4K alignment (got {})",
                                     prof_sec->alignment));
    }
    if (prof_sec->size > kMaxWarpTextSectionBytes) {
        errors.emplace_back("experts.prof section exceeds maximum allowed size (64 MiB)");
        return;
    }
    std::vector<std::byte> prof_bytes(static_cast<size_t>(prof_sec->size));
    int err = 0;
    const bool read_ok =
        read_exact_pread(fd, prof_bytes.data(), prof_sec->size, prof_sec->offset, err);
    (void)::posix_fadvise(fd, static_cast<off_t>(prof_sec->offset),
                          static_cast<off_t>(prof_sec->stored_size), POSIX_FADV_DONTNEED);
    if (!read_ok) {
        const std::string detail = (err != 0) ? std::strerror(err) : "unexpected EOF";
        errors.push_back("failed to read section 'experts.prof': " + detail);
        return;
    }
    if (auto parsed = parse_moe_prof(prof_bytes, layout.num_layers, layout.num_experts);
        !parsed.ok()) {
        errors.push_back(std::move(parsed.error));
    }
}

void verify_moe_experts_scales_section(int fd, const SectionEntry* scales_sec,
                                       const MoeExpertBlobLayout& layout,
                                       std::vector<std::byte>& buf,
                                       std::vector<std::string>& errors) {
    if (layout.codec != WarpCodec::NVFP4_PLANES) {
        if (scales_sec != nullptr) {
            errors.push_back(std::format("{} MoE file must not contain 'experts.scales' section",
                                         warp_codec_name(layout.codec)));
        }
        return;
    }
    if (scales_sec == nullptr) {
        errors.emplace_back("NVFP4_PLANES MoE file is missing required 'experts.scales' section");
        return;
    }
    if (scales_sec->alignment != kWarpAlign4K) {
        errors.push_back(std::format("experts.scales section must use ALIGN_4K alignment (got {})",
                                     scales_sec->alignment));
    }
    if (scales_sec->size != layout.experts_scales_bytes) {
        errors.push_back(
            std::format("experts.scales section size ({}) does not match expected ({})",
                        scales_sec->size, layout.experts_scales_bytes));
        return;
    }

    const uint64_t total_bytes = scales_sec->size;
    const auto chunk_cap = static_cast<size_t>(
        std::min<uint64_t>(kVerifyChunkBytes - (kVerifyChunkBytes % sizeof(float)), total_bytes));
    if (buf.size() < chunk_cap) {
        buf.resize(chunk_cap);
    }

    uint64_t done = 0ULL;
    bool failed = false;
    while (done < total_bytes && !failed) {
        const auto chunk = static_cast<size_t>(std::min<uint64_t>(total_bytes - done, chunk_cap));
        if (int err = 0; !read_exact_pread(fd, buf.data(), chunk, scales_sec->offset + done, err)) {
            const std::string detail = (err != 0) ? std::strerror(err) : "unexpected EOF";
            errors.push_back("failed reading experts.scales section: " + detail);
            break;
        }
        const std::span<const std::byte> chunk_bytes(buf.data(), chunk);
        for (size_t off = 0U; off + sizeof(float) <= chunk_bytes.size(); off += sizeof(float)) {
            float val = 0.0F;
            std::memcpy(&val, chunk_bytes.subspan(off, sizeof(val)).data(), sizeof(val));
            if (!std::isfinite(val) || val <= 0.0F) {
                const uint64_t flat_idx = (done + off) / sizeof(float);
                const uint64_t expert_flat = flat_idx / kWarpMoeNvfp4GlobalScalesPerExpert;
                const uint64_t proj_idx = flat_idx % kWarpMoeNvfp4GlobalScalesPerExpert;
                const uint64_t layer = expert_flat / layout.num_experts;
                const uint64_t expert = expert_flat % layout.num_experts;
                errors.push_back(std::format(
                    "experts.scales[layer={}, expert={}, proj={}] must be finite positive float "
                    "(got {}, file offset {})",
                    layer, expert, proj_idx, val, scales_sec->offset + done + off));
                failed = true;
                break;
            }
        }
        done += chunk;
    }
    (void)::posix_fadvise(fd, static_cast<off_t>(scales_sec->offset),
                          static_cast<off_t>(scales_sec->stored_size), POSIX_FADV_DONTNEED);
}

Result<bool> verify_single_moe_expert_blob(int fd, uint64_t blob_base,
                                           const MoeExpertBlobLayout& layout, uint32_t layer,
                                           uint32_t expert, std::vector<std::byte>& buf) {
    if (layout.codec == WarpCodec::NVFP4_PLANES) {
        struct ScalePlane {
            std::string_view name;
            uint64_t offset;
            uint64_t bytes;
        };
        const std::array<ScalePlane, 2> planes{
            {
                {
                    .name = "gate_up.scales",
                    .offset = layout.planes.gate_scales_offset,
                    .bytes = layout.planes.gate_up_scales_bytes,
                },
                {
                    .name = "down.scales",
                    .offset = layout.planes.down_scales_offset,
                    .bytes = layout.planes.down_scales_bytes,
                },
            },
        };
        for (const ScalePlane& plane : planes) {
            const std::string label =
                std::format("experts[layer={}, expert={}].{}", layer, expert, plane.name);
            if (auto r =
                    verify_nvfp4_scale_range(fd, blob_base + plane.offset, plane.bytes, label, buf);
                !r.ok()) {
                return r;
            }
        }
    }

    if (layout.tail_pad_bytes > 0ULL) {
        const std::string label =
            std::format("experts[layer={}, expert={}] tail padding", layer, expert);
        if (auto z = verify_zero_range(fd, blob_base + layout.payload_bytes, layout.tail_pad_bytes,
                                       label, buf);
            !z.ok()) {
            return z;
        }
    }
    return Result<bool>::success(true);
}

void verify_moe_experts_payload(int fd, const SectionEntry& experts_sec,
                                const MoeExpertBlobLayout& layout, std::vector<std::byte>& buf,
                                std::vector<std::string>& errors) {
    if (layout.tail_pad_bytes == 0ULL && layout.codec != WarpCodec::NVFP4_PLANES) {
        return;
    }

    const uint64_t sec_end = experts_sec.offset + experts_sec.stored_size;
    uint64_t evicted_up_to = experts_sec.offset;
    auto evict_tail = [fd, &evicted_up_to, sec_end]() noexcept {
        if (sec_end > evicted_up_to) {
            (void)::posix_fadvise(fd, static_cast<off_t>(evicted_up_to),
                                  static_cast<off_t>(sec_end - evicted_up_to), POSIX_FADV_DONTNEED);
            evicted_up_to = sec_end;
        }
    };

    const uint64_t total_experts =
        static_cast<uint64_t>(layout.num_layers) * static_cast<uint64_t>(layout.num_experts);
    for (uint64_t flat = 0ULL; flat < total_experts; ++flat) {
        const auto layer = static_cast<uint32_t>(flat / layout.num_experts);
        const auto expert = static_cast<uint32_t>(flat % layout.num_experts);
        const uint64_t blob_base = experts_sec.offset + layout.expert_blob_offset(layer, expert);

        if (auto res = verify_single_moe_expert_blob(fd, blob_base, layout, layer, expert, buf);
            !res.ok()) {
            errors.push_back(std::move(res.error));
            evict_tail();
            return;
        }

        if (const uint64_t blob_end = blob_base + layout.blob_stride_bytes;
            blob_end > evicted_up_to && (blob_end - evicted_up_to) >= kVerifyEvictWindowBytes) {
            (void)::posix_fadvise(fd, static_cast<off_t>(evicted_up_to),
                                  static_cast<off_t>(blob_end - evicted_up_to),
                                  POSIX_FADV_DONTNEED);
            evicted_up_to = blob_end;
        }
    }
    evict_tail();
}

void verify_moe_sections(int fd, std::span<const SectionEntry> active_sections, bool full_mode,
                         std::vector<std::byte>& buf, std::vector<std::string>& errors) {
    const SectionEntry* layout_sec = find_active_section(active_sections, kSectionExpertsLayout);
    const SectionEntry* experts_sec = find_active_section(active_sections, kSectionExperts);
    const SectionEntry* scales_sec = find_active_section(active_sections, kSectionExpertsScales);
    const SectionEntry* prof_sec = find_active_section(active_sections, kSectionExpertsProf);
    if (layout_sec == nullptr && experts_sec == nullptr && scales_sec == nullptr &&
        prof_sec == nullptr) {
        return;
    }
    if (layout_sec == nullptr) {
        errors.emplace_back("MoE sections require 'experts.layout'");
        return;
    }
    if (layout_sec->alignment != kWarpAlign4K) {
        errors.push_back(std::format("experts.layout section must use ALIGN_4K alignment (got {})",
                                     layout_sec->alignment));
    }

    auto layout_text = read_section_text_fd(fd, *layout_sec);
    if (!layout_text.ok()) {
        errors.push_back(std::move(layout_text.error));
        return;
    }
    auto layout_res = parse_moe_layout_json(*layout_text.value);
    if (!layout_res.ok()) {
        errors.push_back(std::move(layout_res.error));
        return;
    }
    const MoeExpertBlobLayout& layout = *layout_res.value;

    bool experts_size_valid = false;
    if (experts_sec == nullptr) {
        errors.emplace_back("MoE file with 'experts.layout' is missing required 'experts' section");
    } else {
        if (experts_sec->alignment != kWarpAlign2M) {
            errors.push_back(std::format("experts section must use ALIGN_2M alignment (got {})",
                                         experts_sec->alignment));
        }
        if (experts_sec->size != layout.total_experts_bytes) {
            errors.push_back(std::format(
                "experts section size ({}) does not match experts.layout total_experts_bytes ({})",
                experts_sec->size, layout.total_experts_bytes));
        } else {
            experts_size_valid = true;
        }
    }

    verify_moe_experts_scales_section(fd, scales_sec, layout, buf, errors);
    verify_moe_prof_section(fd, prof_sec, layout, errors);

    if (full_mode && experts_size_valid) {
        verify_moe_experts_payload(fd, *experts_sec, layout, buf, errors);
    }
}

void verify_drafter_mtp_section(std::span<const SectionEntry> active_sections,
                                const std::optional<WarpTensorIndex>& index,
                                std::vector<std::string>& errors) {
    const SectionEntry* drafter_sec = find_active_section(active_sections, kSectionDrafterMtp);
    if (drafter_sec == nullptr) {
        return;
    }
    if (drafter_sec->alignment != kWarpAlign2M) {
        errors.push_back(std::format("drafter/mtp section must use ALIGN_2M alignment (got {})",
                                     drafter_sec->alignment));
    }
    if (!index.has_value()) {
        if (find_active_section(active_sections, "tensors.index") == nullptr) {
            errors.emplace_back("drafter/mtp section requires tensors.index");
        }
        return;
    }

    size_t drafter_tensor_count = 0U;
    const WarpTensorDesc* pre_proj = nullptr;
    const WarpTensorDesc* post_proj = nullptr;
    const WarpTensorDesc* norm = nullptr;
    const WarpTensorDesc* lm_head = nullptr;
    for (const WarpTensorDesc& desc : index->tensors) {
        if (desc.section != kSectionDrafterMtp) {
            continue;
        }
        ++drafter_tensor_count;
        if (desc.name == "drafter.mtp.pre_projection.weight") {
            pre_proj = &desc;
        } else if (desc.name == "drafter.mtp.post_projection.weight") {
            post_proj = &desc;
        } else if (desc.name == "drafter.mtp.norm.weight") {
            norm = &desc;
        } else if (desc.name == "drafter.mtp.lm_head.weight") {
            lm_head = &desc;
        }
    }
    if (drafter_tensor_count == 0U) {
        errors.emplace_back("drafter/mtp section contains no tensors in tensors.index");
        return;
    }
    if (pre_proj == nullptr || post_proj == nullptr || norm == nullptr || lm_head == nullptr) {
        errors.emplace_back(
            "drafter/mtp section is missing required tensors "
            "(pre_projection.weight, post_projection.weight, norm.weight, lm_head.weight)");
        return;
    }
    if (lm_head->codec != WarpCodec::MXFP8) {
        errors.push_back(std::format("drafter/mtp tensor '{}' must have codec MXFP8 (got '{}')",
                                     lm_head->name, warp_codec_name(lm_head->codec)));
    }
    for (const WarpTensorDesc* proj : {pre_proj, post_proj}) {
        if (proj->codec != WarpCodec::INT4_SYM_G32) {
            errors.push_back(
                std::format("drafter/mtp tensor '{}' must have codec INT4_SYM_G32 (got '{}')",
                            proj->name, warp_codec_name(proj->codec)));
        }
    }
}

void verify_qwen_vit_tensor_in_slab(const WarpTensorIndex& index, std::string_view name,
                                    uint64_t range_lo, uint64_t range_hi,
                                    std::span<const uint64_t> expected_shape,
                                    std::vector<std::string>& errors) {
    const WarpTensorDesc* desc = index.find(name);
    if (desc == nullptr || desc->section != kSectionVision) {
        errors.push_back(std::format("vision section is missing required tensor '{}'", name));
        return;
    }
    if (desc->data_offset < range_lo || desc->data_offset > range_hi ||
        desc->data_size > range_hi - desc->data_offset) {
        errors.push_back(std::format(
            "vision tensor '{}' (offset {}, size {}) lies outside expected slab [{}, {})", name,
            desc->data_offset, desc->data_size, range_lo, range_hi));
    }
    if (!desc->fused_slices.empty()) {
        errors.push_back(std::format("vision tensor '{}' must not have fused_slices", desc->name));
    }
    if (!std::ranges::equal(desc->shape, expected_shape)) {
        errors.push_back(std::format(
            "vision tensor '{}' shape does not match qwen_vit vision_config", desc->name));
    }
}

void verify_qwen_vit_required_tensors(const WarpTensorIndex& index, const VerifiedVisionMeta& vm,
                                      size_t actual_tensor_count,
                                      std::vector<std::string>& errors) {
    uint64_t qkv_rows = 0ULL;
    uint64_t merge_area = 0ULL;
    uint64_t merged_hidden = 0ULL;
    if (!checked_mul_u64(vm.hidden_size, 3ULL, qkv_rows) ||
        !checked_mul_u64(vm.spatial_merge_size, vm.spatial_merge_size, merge_area) ||
        !checked_mul_u64(vm.hidden_size, merge_area, merged_hidden)) {
        errors.emplace_back("meta section vision_config qwen_vit derived dimensions overflow");
        return;
    }

    const std::array<uint64_t, 5> patch_w_shape{
        vm.hidden_size, vm.in_channels, vm.temporal_patch_size, vm.patch_size, vm.patch_size,
    };
    const std::array<uint64_t, 1> hidden_1d{vm.hidden_size};
    const std::array<uint64_t, 2> pos_shape{vm.num_position_embeddings, vm.hidden_size};
    const std::array<std::pair<std::string_view, std::span<const uint64_t>>, 3> kNonLayerSpecs{
        {
            {"model.visual.patch_embed.proj.weight", patch_w_shape},
            {"model.visual.patch_embed.proj.bias", hidden_1d},
            {"model.visual.pos_embed.weight", pos_shape},
        },
    };
    for (const auto& [name, shape] : kNonLayerSpecs) {
        verify_qwen_vit_tensor_in_slab(index, name, 0ULL, vm.non_layer_bytes, shape, errors);
    }

    const std::array<uint64_t, 2> qkv_w{qkv_rows, vm.hidden_size};
    const std::array<uint64_t, 1> qkv_b{qkv_rows};
    const std::array<uint64_t, 2> proj_w{vm.hidden_size, vm.hidden_size};
    const std::array<uint64_t, 2> fc1_w{vm.intermediate_size, vm.hidden_size};
    const std::array<uint64_t, 1> fc1_b{vm.intermediate_size};
    const std::array<uint64_t, 2> fc2_w{vm.hidden_size, vm.intermediate_size};
    const std::array<std::pair<std::string_view, std::span<const uint64_t>>, 12> kBlockSpecs{
        {
            {"norm1.weight", hidden_1d},
            {"norm1.bias", hidden_1d},
            {"attn.qkv.weight", qkv_w},
            {"attn.qkv.bias", qkv_b},
            {"attn.proj.weight", proj_w},
            {"attn.proj.bias", hidden_1d},
            {"norm2.weight", hidden_1d},
            {"norm2.bias", hidden_1d},
            {"mlp.linear_fc1.weight", fc1_w},
            {"mlp.linear_fc1.bias", fc1_b},
            {"mlp.linear_fc2.weight", fc2_w},
            {"mlp.linear_fc2.bias", hidden_1d},
        },
    };
    for (uint64_t l = 0ULL; l < vm.num_layers; ++l) {
        const uint64_t lo = vm.layer_offsets[static_cast<size_t>(l)];
        const uint64_t hi = lo + vm.layer_sizes[static_cast<size_t>(l)];
        const std::string p = std::format("model.visual.blocks.{}.", l);
        for (const auto& [suffix, shape] : kBlockSpecs) {
            verify_qwen_vit_tensor_in_slab(index, p + std::string(suffix), lo, hi, shape, errors);
        }
    }

    const std::array<uint64_t, 2> merger_fc1_w{merged_hidden, merged_hidden};
    const std::array<uint64_t, 1> merger_fc1_b{merged_hidden};
    const std::array<uint64_t, 2> merger_fc2_w{vm.out_hidden_size, merged_hidden};
    const std::array<uint64_t, 1> merger_fc2_b{vm.out_hidden_size};
    const std::array<std::pair<std::string_view, std::span<const uint64_t>>, 6> kMergerSpecs{
        {
            {"model.visual.merger.norm.weight", hidden_1d},
            {"model.visual.merger.norm.bias", hidden_1d},
            {"model.visual.merger.linear_fc1.weight", merger_fc1_w},
            {"model.visual.merger.linear_fc1.bias", merger_fc1_b},
            {"model.visual.merger.linear_fc2.weight", merger_fc2_w},
            {"model.visual.merger.linear_fc2.bias", merger_fc2_b},
        },
    };
    const uint64_t merger_hi = vm.merger_offset + vm.merger_bytes;
    for (const auto& [name, shape] : kMergerSpecs) {
        verify_qwen_vit_tensor_in_slab(index, name, vm.merger_offset, merger_hi, shape, errors);
    }

    const size_t expected_count = kNonLayerSpecs.size() +
                                  (static_cast<size_t>(vm.num_layers) * kBlockSpecs.size()) +
                                  kMergerSpecs.size();
    if (actual_tensor_count != expected_count) {
        errors.push_back(
            std::format("vision section tensor count ({}) does not match expected qwen_vit "
                        "coverage ({})",
                        actual_tensor_count, expected_count));
    }
}

void verify_vision_required_tensors(const WarpTensorIndex& index, const VerifiedVisionMeta& vm,
                                    size_t actual_tensor_count, std::vector<std::string>& errors) {
    if (vm.vision_arch == "qwen_vit") {
        verify_qwen_vit_required_tensors(index, vm, actual_tensor_count, errors);
        return;
    }

    auto require_vision_tensor = [&](std::string_view name, uint64_t range_lo, uint64_t range_hi,
                                     size_t expected_fused_slices = 0U) {
        const WarpTensorDesc* desc = index.find(name);
        if (desc == nullptr || desc->section != kSectionVision) {
            errors.push_back(std::format("vision section is missing required tensor '{}'", name));
            return;
        }
        if (desc->data_offset < range_lo || desc->data_offset + desc->data_size > range_hi) {
            errors.push_back(std::format(
                "vision tensor '{}' [{}, {}) lies outside expected slab [{}, {})", name,
                desc->data_offset, desc->data_offset + desc->data_size, range_lo, range_hi));
        }
        if (expected_fused_slices > 0U && desc->fused_slices.size() != expected_fused_slices) {
            errors.push_back(std::format("vision tensor '{}' must have {} fused_slices (got {})",
                                         name, expected_fused_slices, desc->fused_slices.size()));
        }
    };

    require_vision_tensor("model.vision_tower.patch_embedder.input_proj.weight", 0ULL,
                          vm.non_layer_bytes);
    require_vision_tensor("model.vision_tower.patch_embedder.position_embedding_table", 0ULL,
                          vm.non_layer_bytes);
    if (vm.position_embedding_size > 0ULL) {
        if (const WarpTensorDesc* pos =
                index.find("model.vision_tower.patch_embedder.position_embedding_table");
            pos != nullptr && (pos->shape.size() != 3U || pos->shape[0] != 2ULL ||
                               pos->shape[1] != vm.position_embedding_size)) {
            errors.push_back(
                std::format("vision tensor '{}' shape does not match position_embedding_size ({})",
                            pos->name, vm.position_embedding_size));
        }
    }
    if (vm.standardize) {
        require_vision_tensor("model.vision_tower.std_bias", 0ULL, vm.non_layer_bytes);
        require_vision_tensor("model.vision_tower.std_scale", 0ULL, vm.non_layer_bytes);
    }
    require_vision_tensor("model.embed_vision.embedding_projection.weight", 0ULL,
                          vm.non_layer_bytes);

    for (uint64_t l = 0ULL; l < vm.num_layers; ++l) {
        const uint64_t lo = vm.layer_offsets[static_cast<size_t>(l)];
        const uint64_t hi = lo + vm.layer_sizes[static_cast<size_t>(l)];
        const std::string p = std::format("model.vision_tower.encoder.layers.{}.", l);

        constexpr std::array<std::string_view, 8> kCommonLayerTensors = {
            "input_layernorm.weight",
            "self_attn.q_norm.weight",
            "self_attn.k_norm.weight",
            "self_attn.o_proj.weight",
            "post_attention_layernorm.weight",
            "pre_feedforward_layernorm.weight",
            "mlp.down_proj.weight",
            "post_feedforward_layernorm.weight",
        };
        for (const std::string_view suffix : kCommonLayerTensors) {
            require_vision_tensor(p + std::string(suffix), lo, hi);
        }
        require_vision_tensor(p + "self_attn.qkv_proj.weight", lo, hi, 3U);
        require_vision_tensor(p + "mlp.gate_up_proj.weight", lo, hi, 2U);
    }
}

void scan_section_bf16_tensors_finite(int fd, const SectionEntry& sec,
                                      std::string_view section_name, const WarpTensorIndex& index,
                                      std::vector<std::byte>& buf,
                                      std::vector<std::string>& errors) {
    const uint64_t sec_end = sec.offset + sec.stored_size;
    uint64_t evicted_up_to = sec.offset;
    for (const WarpTensorDesc& desc : index.tensors) {
        if (desc.section != section_name || desc.codec != WarpCodec::BF16 ||
            desc.data_offset > sec.size || desc.data_size > sec.size - desc.data_offset) {
            continue;
        }
        if (auto res = scan_bf16_tensor_chunks(fd, sec, desc, section_name, buf); !res.ok()) {
            errors.push_back(std::move(res.error));
            break;
        }
        if (const uint64_t tensor_end = sec.offset + desc.data_offset + desc.data_size;
            tensor_end > evicted_up_to && (tensor_end - evicted_up_to) >= kVerifyEvictWindowBytes) {
            (void)::posix_fadvise(fd, static_cast<off_t>(evicted_up_to),
                                  static_cast<off_t>(tensor_end - evicted_up_to),
                                  POSIX_FADV_DONTNEED);
            evicted_up_to = tensor_end;
        }
    }
    if (sec_end > evicted_up_to) {
        (void)::posix_fadvise(fd, static_cast<off_t>(evicted_up_to),
                              static_cast<off_t>(sec_end - evicted_up_to), POSIX_FADV_DONTNEED);
    }
}

void verify_vision_section(int fd, std::span<const SectionEntry> active_sections,
                           const std::optional<WarpTensorIndex>& index,
                           const std::optional<VerifiedVisionMeta>& vision_meta, bool full_mode,
                           std::vector<std::byte>& buf, std::vector<std::string>& errors) {
    const SectionEntry* vision_sec = find_active_section(active_sections, kSectionVision);
    if (vision_sec == nullptr) {
        return;
    }
    if (vision_sec->alignment != kWarpAlign2M) {
        errors.push_back(std::format("vision section must use ALIGN_2M alignment (got {})",
                                     vision_sec->alignment));
    }
    if (!index.has_value()) {
        if (find_active_section(active_sections, "tensors.index") == nullptr) {
            errors.emplace_back("vision section requires tensors.index");
        }
        return;
    }

    size_t vision_tensor_count = 0U;
    std::vector<const WarpTensorDesc*> vision_descs;
    for (const WarpTensorDesc& desc : index->tensors) {
        if (desc.section != kSectionVision) {
            continue;
        }
        ++vision_tensor_count;
        vision_descs.push_back(&desc);
        if (desc.codec != WarpCodec::BF16) {
            errors.push_back(std::format("vision tensor '{}' must have codec BF16 (got '{}')",
                                         desc.name, warp_codec_name(desc.codec)));
        }
        if ((desc.data_offset % kWarpPlaneAlign) != 0ULL) {
            errors.push_back(std::format("vision tensor '{}' offset {} is not 256-byte aligned",
                                         desc.name, desc.data_offset));
        }
        if (desc.data_offset > vision_sec->size ||
            desc.data_size > vision_sec->size - desc.data_offset) {
            errors.push_back(std::format(
                "vision tensor '{}' [{}, {}) lies outside vision section size {}", desc.name,
                desc.data_offset, desc.data_offset + desc.data_size, vision_sec->size));
        }
    }
    if (vision_tensor_count == 0U) {
        errors.emplace_back("vision section contains no tensors in tensors.index");
        return;
    }

    std::ranges::sort(vision_descs, [](const WarpTensorDesc* a, const WarpTensorDesc* b) noexcept {
        return a->data_offset < b->data_offset;
    });
    uint64_t prev_end = 0ULL;
    for (const WarpTensorDesc* desc : vision_descs) {
        if (desc->data_offset < prev_end) {
            errors.push_back(std::format(
                "vision tensor '{}' [{}, {}) overlaps previous tensor ending at {}", desc->name,
                desc->data_offset, desc->data_offset + desc->data_size, prev_end));
            break;
        }
        if (desc->data_offset <= vision_sec->size &&
            desc->data_size <= vision_sec->size - desc->data_offset) {
            prev_end = desc->data_offset + desc->data_size;
        }
    }

    if (vision_meta.has_value()) {
        verify_vision_required_tensors(*index, *vision_meta, vision_tensor_count, errors);
    }

    if (full_mode) {
        scan_section_bf16_tensors_finite(fd, *vision_sec, kSectionVision, *index, buf, errors);
    }
}

bool verify_drafter_vocab_header(std::span<const std::byte> raw, uint64_t section_size,
                                 Dflash2VocabHeader& hdr, std::vector<std::string>& errors) {
    std::memcpy(&hdr, raw.data(), sizeof(hdr));
    if (hdr.magic != kDflash2VocabMagic) {
        errors.emplace_back("drafter/vocab header magic mismatch (expected 'WRPDV001')");
        return false;
    }
    if (hdr.version != kDflash2VocabVersion) {
        errors.push_back(std::format("drafter/vocab header version must be {} (got {})",
                                     kDflash2VocabVersion, hdr.version));
        return false;
    }
    if (hdr.reserved != 0U) {
        errors.emplace_back("drafter/vocab header reserved field must be 0");
    }
    if (hdr.vocab_size == 0U || hdr.shortlist_count == 0U || hdr.shortlist_count > hdr.vocab_size ||
        hdr.ctx_ring_rows == 0U) {
        errors.emplace_back("drafter/vocab header contains invalid vocab/shortlist/ring counts");
        return false;
    }
    if (const std::optional<uint64_t> expected_padded =
            compute_dflash2_padded_rows(hdr.shortlist_count, hdr.ctx_ring_rows);
        !expected_padded.has_value() || (hdr.padded_rows % kDflash2HeadRowAlign) != 0U ||
        hdr.padded_rows != *expected_padded) {
        errors.push_back(
            std::format("drafter/vocab header padded_rows ({}) does not match expected {}",
                        hdr.padded_rows, expected_padded.value_or(0ULL)));
        return false;
    }
    if (uint64_t expected_bytes = 0ULL;
        !checked_mul_u64(hdr.shortlist_count, sizeof(uint32_t), expected_bytes) ||
        !checked_add_u64(sizeof(Dflash2VocabHeader), expected_bytes, expected_bytes) ||
        section_size != expected_bytes) {
        errors.push_back(std::format(
            "drafter/vocab section size ({}) does not match header shortlist_count ({} -> {} B)",
            section_size, hdr.shortlist_count, expected_bytes));
        return false;
    }
    return true;
}

void verify_drafter_vocab_ids(std::span<const std::byte> raw, const Dflash2VocabHeader& hdr,
                              std::vector<std::string>& errors) {
    uint32_t prev_id = 0U;
    for (uint32_t i = 0U; i < hdr.shortlist_count; ++i) {
        uint32_t id = 0U;
        const size_t off = sizeof(Dflash2VocabHeader) + (static_cast<size_t>(i) * sizeof(uint32_t));
        std::memcpy(&id, raw.subspan(off, sizeof(id)).data(), sizeof(id));
        if (id >= hdr.vocab_size) {
            errors.push_back(
                std::format("drafter/vocab token ID {} at index {} is out of bounds [0, {})", id, i,
                            hdr.vocab_size));
            return;
        }
        if (i > 0U && id <= prev_id) {
            errors.push_back(std::format(
                "drafter/vocab token IDs must be strictly ascending and unique (index {}: {} <= "
                "{})",
                i, id, prev_id));
            return;
        }
        prev_id = id;
    }
}

void verify_drafter_vocab_matches_meta(const Dflash2VocabHeader& hdr,
                                       const VerifiedDflash2Meta& meta,
                                       std::vector<std::string>& errors) {
    if (hdr.vocab_size != meta.geom.vocab_size) {
        errors.push_back(
            std::format("drafter/vocab vocab_size ({}) does not match meta.drafter.vocab_size ({})",
                        hdr.vocab_size, meta.geom.vocab_size));
    }
    if (hdr.shortlist_count < meta.vocab.selector_top_k) {
        errors.push_back(std::format(
            "drafter/vocab shortlist_count ({}) must be >= meta.drafter.selector_top_k ({})",
            hdr.shortlist_count, meta.vocab.selector_top_k));
    }
    if (hdr.shortlist_count != meta.vocab.vocab_shortlist_size) {
        errors.push_back(std::format("drafter/vocab shortlist_count ({}) does not match "
                                     "meta.drafter.vocab_shortlist_size ({})",
                                     hdr.shortlist_count, meta.vocab.vocab_shortlist_size));
    }
    if (hdr.ctx_ring_rows != meta.vocab.ctx_ring_rows) {
        errors.push_back(std::format(
            "drafter/vocab ctx_ring_rows ({}) does not match meta.drafter.ctx_ring_rows ({})",
            hdr.ctx_ring_rows, meta.vocab.ctx_ring_rows));
    }
    if (hdr.padded_rows != meta.vocab.padded_head_rows) {
        errors.push_back(std::format(
            "drafter/vocab padded_rows ({}) does not match meta.drafter.padded_head_rows ({})",
            hdr.padded_rows, meta.vocab.padded_head_rows));
    }
}

void verify_drafter_vocab_payload(int fd, const SectionEntry& vocab_sec,
                                  std::span<const SectionEntry> active_sections,
                                  const std::optional<VerifiedDflash2Meta>& dflash2_meta,
                                  std::vector<std::string>& errors) {
    if (vocab_sec.alignment != kWarpAlign4K) {
        errors.push_back(std::format("drafter/vocab section must use ALIGN_4K alignment (got {})",
                                     vocab_sec.alignment));
    }
    if (std::ranges::any_of(active_sections, [&vocab_sec](const SectionEntry& sec) noexcept {
            return sec.alignment == kWarpAlign2M && vocab_sec.offset >= sec.offset;
        })) {
        errors.emplace_back("drafter/vocab section must precede all ALIGN_2M sections");
    }
    if (vocab_sec.size < sizeof(Dflash2VocabHeader) || vocab_sec.size > kMaxWarpTextSectionBytes) {
        errors.push_back(std::format("drafter/vocab section size ({}) is invalid", vocab_sec.size));
        return;
    }

    std::vector<std::byte> raw(static_cast<size_t>(vocab_sec.size));
    int err = 0;
    const bool ok = read_exact_pread(fd, raw.data(), vocab_sec.size, vocab_sec.offset, err);
    (void)::posix_fadvise(fd, static_cast<off_t>(vocab_sec.offset),
                          static_cast<off_t>(vocab_sec.stored_size), POSIX_FADV_DONTNEED);
    if (!ok) {
        const std::string detail = (err != 0) ? std::strerror(err) : "unexpected EOF";
        errors.push_back("failed to read section 'drafter/vocab': " + detail);
        return;
    }

    Dflash2VocabHeader hdr{};
    if (!verify_drafter_vocab_header(raw, vocab_sec.size, hdr, errors)) {
        return;
    }
    verify_drafter_vocab_ids(raw, hdr, errors);
    if (dflash2_meta.has_value()) {
        verify_drafter_vocab_matches_meta(hdr, *dflash2_meta, errors);
    }
}

struct Dflash2TensorSpec {
    WarpCodec codec = WarpCodec::BF16;
    std::span<const uint64_t> shape;
    bool in_body = true;
    size_t fused_slices = 0U;
};

void verify_dflash2_checked_tensor(const WarpTensorIndex& index, std::string_view name,
                                   uint64_t body_limit, const Dflash2TensorSpec& spec,
                                   std::vector<std::string>& errors) {
    const WarpTensorDesc* desc = index.find(name);
    if (desc == nullptr || desc->section != kSectionDrafterDflash2) {
        errors.push_back(
            std::format("drafter/dflash2 section is missing required tensor '{}'", name));
        return;
    }
    if (desc->codec != spec.codec) {
        errors.push_back(std::format("drafter/dflash2 tensor '{}' must have codec {} (got '{}')",
                                     name, warp_codec_name(spec.codec),
                                     warp_codec_name(desc->codec)));
    }
    if (!std::ranges::equal(desc->shape, spec.shape)) {
        errors.push_back(
            std::format("drafter/dflash2 tensor '{}' shape does not match meta.drafter", name));
    }
    if (desc->fused_slices.size() != spec.fused_slices) {
        errors.push_back(std::format("drafter/dflash2 tensor '{}' must have {} fused_slices (got "
                                     "{})",
                                     name, spec.fused_slices, desc->fused_slices.size()));
    }
    if ((spec.codec == WarpCodec::FP8 || spec.codec == WarpCodec::NVFP4_PLANES) &&
        (!std::isfinite(desc->global_scale) || desc->global_scale <= 0.0F)) {
        errors.push_back(std::format(
            "drafter/dflash2 tensor '{}' must have finite positive global_scale", name));
    }
    if (spec.in_body) {
        if (desc->data_offset > body_limit || desc->data_size > body_limit - desc->data_offset) {
            errors.push_back(std::format(
                "drafter/dflash2 body tensor '{}' data [{}, {}) exceeds vram_body_bytes ({})", name,
                desc->data_offset, desc->data_offset + desc->data_size, body_limit));
        }
        if (desc->scales_size > 0ULL && (desc->scales_offset > body_limit ||
                                         desc->scales_size > body_limit - desc->scales_offset)) {
            errors.push_back(std::format(
                "drafter/dflash2 body tensor '{}' scales [{}, {}) exceeds vram_body_bytes ({})",
                name, desc->scales_offset, desc->scales_offset + desc->scales_size, body_limit));
        }
    }
}

struct Dflash2LayerVerifyPlan {
    uint64_t q_dim = 0ULL;
    uint64_t kv_dim = 0ULL;
    uint64_t qkv_dim = 0ULL;
    uint64_t conv_proj_rows = 0ULL;
    uint64_t fc_cols = 0ULL;
    uint64_t gate_up_rows = 0ULL;
    bool expect_fused_qkv = false;
    bool expect_fused_gu = false;
};

std::optional<Dflash2LayerVerifyPlan> compute_dflash2_layer_plan(const WarpTensorIndex& index,
                                                                 const VerifiedDflash2Meta& dm) {
    const auto& g = dm.geom;
    Dflash2LayerVerifyPlan out;
    if (!checked_mul_u64(g.num_heads, g.head_dim, out.q_dim) ||
        !checked_mul_u64(g.num_kv_heads, g.head_dim, out.kv_dim)) {
        return std::nullopt;
    }
    if (uint64_t two_kv_dim = 0ULL; !checked_mul_u64(out.kv_dim, 2ULL, two_kv_dim) ||
                                    !checked_add_u64(out.q_dim, two_kv_dim, out.qkv_dim)) {
        return std::nullopt;
    }
    if (uint64_t conv_rows = 0ULL;
        !checked_mul_u64(g.conv_kernel_size, 2ULL, conv_rows) ||
        !checked_mul_u64(conv_rows, g.hidden_size / g.conv_group_size, out.conv_proj_rows)) {
        return std::nullopt;
    }
    if (!checked_mul_u64(dm.target_layer_ids.size(), g.hidden_size, out.fc_cols) ||
        !checked_mul_u64(g.intermediate_size, 2ULL, out.gate_up_rows)) {
        return std::nullopt;
    }
    out.expect_fused_qkv = dm.fused_qkv.value_or(
        index.find("drafter.dflash2.layers.0.self_attn.qkv_proj.weight") != nullptr);
    out.expect_fused_gu = dm.fused_gate_up.value_or(
        index.find("drafter.dflash2.layers.0.mlp.gate_up_proj.weight") != nullptr);
    return out;
}

size_t verify_dflash2_layer_tensors(const WarpTensorIndex& index, const VerifiedDflash2Meta& dm,
                                    const Dflash2LayerVerifyPlan& plan, uint64_t layer_idx,
                                    std::vector<std::string>& errors) {
    using enum WarpCodec;
    const auto& g = dm.geom;
    const uint64_t body_limit = dm.footprint.vram_body_bytes;
    const std::array<uint64_t, 1> hidden_1d{g.hidden_size};
    const std::array<uint64_t, 1> head_1d{g.head_dim};
    const std::array<uint64_t, 3> base_k_3d{2ULL, g.conv_kernel_size, g.hidden_size};
    const std::array<uint64_t, 2> kproj_2d{plan.conv_proj_rows, g.hidden_size};
    const std::array<uint64_t, 2> qkv_2d{plan.qkv_dim, g.hidden_size};
    const std::array<uint64_t, 2> q_2d{plan.q_dim, g.hidden_size};
    const std::array<uint64_t, 2> kv_2d{plan.kv_dim, g.hidden_size};
    const std::array<uint64_t, 2> o_2d{g.hidden_size, plan.q_dim};
    const std::array<uint64_t, 2> gu_2d{plan.gate_up_rows, g.hidden_size};
    const std::array<uint64_t, 2> mlp_up_2d{g.intermediate_size, g.hidden_size};
    const std::array<uint64_t, 2> down_2d{g.hidden_size, g.intermediate_size};

    const std::string p = std::format("drafter.dflash2.layers.{}.", layer_idx);
    verify_dflash2_checked_tensor(index, p + "input_layernorm.weight", body_limit,
                                  {.codec = BF16, .shape = hidden_1d}, errors);
    verify_dflash2_checked_tensor(index, p + "attention_conv.base_kernel", body_limit,
                                  {.codec = BF16, .shape = base_k_3d}, errors);
    verify_dflash2_checked_tensor(index, p + "attention_conv.kernel_projection.weight", body_limit,
                                  {.codec = BF16, .shape = kproj_2d}, errors);

    size_t expected = 10U;
    if (plan.expect_fused_qkv) {
        verify_dflash2_checked_tensor(index, p + "self_attn.qkv_proj.weight", body_limit,
                                      {.codec = dm.body_codec, .shape = qkv_2d, .fused_slices = 3U},
                                      errors);
        expected += 1U;
    } else {
        verify_dflash2_checked_tensor(index, p + "self_attn.q_proj.weight", body_limit,
                                      {.codec = dm.body_codec, .shape = q_2d}, errors);
        verify_dflash2_checked_tensor(index, p + "self_attn.k_proj.weight", body_limit,
                                      {.codec = dm.body_codec, .shape = kv_2d}, errors);
        verify_dflash2_checked_tensor(index, p + "self_attn.v_proj.weight", body_limit,
                                      {.codec = dm.body_codec, .shape = kv_2d}, errors);
        expected += 3U;
    }
    verify_dflash2_checked_tensor(index, p + "self_attn.q_norm.weight", body_limit,
                                  {.codec = BF16, .shape = head_1d}, errors);
    verify_dflash2_checked_tensor(index, p + "self_attn.k_norm.weight", body_limit,
                                  {.codec = BF16, .shape = head_1d}, errors);
    verify_dflash2_checked_tensor(index, p + "self_attn.o_proj.weight", body_limit,
                                  {.codec = dm.body_codec, .shape = o_2d}, errors);
    verify_dflash2_checked_tensor(index, p + "post_attention_layernorm.weight", body_limit,
                                  {.codec = BF16, .shape = hidden_1d}, errors);
    verify_dflash2_checked_tensor(index, p + "mlp_conv.base_kernel", body_limit,
                                  {.codec = BF16, .shape = base_k_3d}, errors);
    verify_dflash2_checked_tensor(index, p + "mlp_conv.kernel_projection.weight", body_limit,
                                  {.codec = BF16, .shape = kproj_2d}, errors);
    if (plan.expect_fused_gu) {
        verify_dflash2_checked_tensor(index, p + "mlp.gate_up_proj.weight", body_limit,
                                      {.codec = dm.body_codec, .shape = gu_2d, .fused_slices = 2U},
                                      errors);
        expected += 1U;
    } else {
        verify_dflash2_checked_tensor(index, p + "mlp.gate_proj.weight", body_limit,
                                      {.codec = dm.body_codec, .shape = mlp_up_2d}, errors);
        verify_dflash2_checked_tensor(index, p + "mlp.up_proj.weight", body_limit,
                                      {.codec = dm.body_codec, .shape = mlp_up_2d}, errors);
        expected += 2U;
    }
    verify_dflash2_checked_tensor(index, p + "mlp.down_proj.weight", body_limit,
                                  {.codec = dm.body_codec, .shape = down_2d}, errors);
    return expected;
}

void verify_dflash2_codebook_offsets(const WarpTensorIndex& index, const SectionEntry& dflash2_sec,
                                     uint64_t vram_body_bytes, std::vector<std::string>& errors) {
    const WarpTensorDesc* pred =
        index.find("drafter.dflash2.candidate_selector.predecessor_codebook");
    const WarpTensorDesc* succ =
        index.find("drafter.dflash2.candidate_selector.successor_codebook");
    if (pred != nullptr && pred->data_offset != vram_body_bytes) {
        errors.push_back(std::format(
            "drafter/dflash2 predecessor_codebook offset ({}) does not match vram_body_bytes ({})",
            pred->data_offset, vram_body_bytes));
    }
    if (pred != nullptr && succ != nullptr) {
        if (uint64_t pred_end = 0ULL;
            !checked_add_u64(pred->data_offset, pred->data_size, pred_end) ||
            succ->data_offset != pred_end) {
            errors.push_back(std::format(
                "drafter/dflash2 successor_codebook offset ({}) must immediately follow "
                "predecessor_codebook end ({})",
                succ->data_offset, pred_end));
        }
    }
    if (succ != nullptr) {
        if (uint64_t succ_end = 0ULL;
            !checked_add_u64(succ->data_offset, succ->data_size, succ_end) ||
            succ_end != dflash2_sec.size) {
            errors.push_back(std::format(
                "drafter/dflash2 successor_codebook end ({}) does not match section size ({})",
                succ_end, dflash2_sec.size));
        }
    }
}

void verify_dflash2_required_tensors(const WarpTensorIndex& index, const SectionEntry& dflash2_sec,
                                     const VerifiedDflash2Meta& dm, size_t actual_tensor_count,
                                     std::vector<std::string>& errors) {
    using enum WarpCodec;
    const std::optional<Dflash2LayerVerifyPlan> plan = compute_dflash2_layer_plan(index, dm);
    if (!plan.has_value()) {
        errors.emplace_back("drafter/dflash2 derived tensor dimensions overflow");
        return;
    }

    const auto& g = dm.geom;
    const uint64_t body_limit = dm.footprint.vram_body_bytes;
    const std::array<uint64_t, 1> hidden_1d{g.hidden_size};
    const std::array<uint64_t, 2> fc_2d{g.hidden_size, plan->fc_cols};
    const std::array<uint64_t, 2> sel_proj_2d{dm.vocab.selector_rank, g.hidden_size};
    const std::array<uint64_t, 2> codebook_2d{g.vocab_size, dm.vocab.selector_rank};

    verify_dflash2_checked_tensor(index, "drafter.dflash2.fc.weight", body_limit,
                                  {.codec = dm.body_codec, .shape = fc_2d}, errors);
    verify_dflash2_checked_tensor(index, "drafter.dflash2.hidden_norm.weight", body_limit,
                                  {.codec = BF16, .shape = hidden_1d}, errors);
    verify_dflash2_checked_tensor(index, "drafter.dflash2.norm.weight", body_limit,
                                  {.codec = BF16, .shape = hidden_1d}, errors);
    verify_dflash2_checked_tensor(index,
                                  "drafter.dflash2.candidate_selector.hidden_projection.weight",
                                  body_limit, {.codec = BF16, .shape = sel_proj_2d}, errors);
    verify_dflash2_checked_tensor(index, "drafter.dflash2.candidate_selector.predecessor_codebook",
                                  body_limit,
                                  {.codec = BF16, .shape = codebook_2d, .in_body = false}, errors);
    verify_dflash2_checked_tensor(index, "drafter.dflash2.candidate_selector.successor_codebook",
                                  body_limit,
                                  {.codec = BF16, .shape = codebook_2d, .in_body = false}, errors);

    size_t expected_count = 6U;
    for (uint64_t i = 0ULL; i < g.num_layers; ++i) {
        expected_count += verify_dflash2_layer_tensors(index, dm, *plan, i, errors);
    }
    if (actual_tensor_count != expected_count) {
        errors.push_back(std::format(
            "drafter/dflash2 section tensor count ({}) does not match expected coverage ({})",
            actual_tensor_count, expected_count));
    }
    verify_dflash2_codebook_offsets(index, dflash2_sec, body_limit, errors);
}

size_t verify_dflash2_tensor_index_basics(const WarpTensorIndex& index,
                                          std::vector<std::string>& errors) {
    size_t dflash2_tensor_count = 0U;
    for (const WarpTensorDesc& desc : index.tensors) {
        if (desc.section != kSectionDrafterDflash2) {
            continue;
        }
        ++dflash2_tensor_count;
        if (!desc.name.starts_with("drafter.dflash2.")) {
            errors.push_back(std::format(
                "drafter/dflash2 tensor '{}' must use 'drafter.dflash2.' prefix", desc.name));
        }
        if ((desc.codec == WarpCodec::FP8 || desc.codec == WarpCodec::NVFP4_PLANES) &&
            (!std::isfinite(desc.global_scale) || desc.global_scale <= 0.0F)) {
            errors.push_back(std::format(
                "drafter/dflash2 tensor '{}' must have finite positive global_scale", desc.name));
        }
    }
    return dflash2_tensor_count;
}

void verify_dflash2_minimal_tensors(const WarpTensorIndex& index,
                                    std::vector<std::string>& errors) {
    using enum WarpCodec;
    const WarpTensorDesc* fc = index.find("drafter.dflash2.fc.weight");
    const WarpTensorDesc* pred =
        index.find("drafter.dflash2.candidate_selector.predecessor_codebook");
    const WarpTensorDesc* succ =
        index.find("drafter.dflash2.candidate_selector.successor_codebook");
    if (fc == nullptr || pred == nullptr || succ == nullptr ||
        fc->section != kSectionDrafterDflash2 || pred->section != kSectionDrafterDflash2 ||
        succ->section != kSectionDrafterDflash2) {
        errors.emplace_back("drafter/dflash2 section is missing required tensors "
                            "(fc.weight, predecessor_codebook, successor_codebook)");
        return;
    }
    if (fc->codec != NVFP4_PLANES && fc->codec != FP8) {
        errors.push_back(std::format(
            "drafter/dflash2 tensor '{}' must have codec NVFP4_PLANES or FP8 (got '{}')", fc->name,
            warp_codec_name(fc->codec)));
    }
    if (pred->codec != BF16 || succ->codec != BF16) {
        errors.emplace_back("drafter/dflash2 codebook tensors must have codec BF16");
    }
}

void verify_drafter_dflash2_and_vocab_sections(
    int fd, std::span<const SectionEntry> active_sections,
    const std::optional<WarpTensorIndex>& index,
    const std::optional<VerifiedDflash2Meta>& dflash2_meta, bool full_mode,
    std::vector<std::byte>& buf, std::vector<std::string>& errors) {
    const SectionEntry* dflash2_sec = find_active_section(active_sections, kSectionDrafterDflash2);
    const SectionEntry* vocab_sec = find_active_section(active_sections, kSectionDrafterVocab);
    if (dflash2_sec == nullptr && vocab_sec == nullptr) {
        return;
    }
    if (find_active_section(active_sections, "meta") == nullptr) {
        if (dflash2_sec == nullptr) {
            errors.emplace_back("'drafter/vocab' section requires a 'drafter/dflash2' section");
        }
        if (vocab_sec == nullptr) {
            errors.emplace_back("'drafter/dflash2' section requires a 'drafter/vocab' section");
        }
    }
    if (vocab_sec != nullptr) {
        verify_drafter_vocab_payload(fd, *vocab_sec, active_sections, dflash2_meta, errors);
    }
    if (dflash2_sec == nullptr) {
        return;
    }
    if (dflash2_sec->alignment != kWarpAlign2M) {
        errors.push_back(std::format("drafter/dflash2 section must use ALIGN_2M alignment (got {})",
                                     dflash2_sec->alignment));
    }
    if (!index.has_value()) {
        if (find_active_section(active_sections, "tensors.index") == nullptr) {
            errors.emplace_back("drafter/dflash2 section requires tensors.index");
        }
        return;
    }

    const size_t dflash2_tensor_count = verify_dflash2_tensor_index_basics(*index, errors);
    if (dflash2_tensor_count == 0U) {
        errors.emplace_back("drafter/dflash2 section contains no tensors in tensors.index");
        return;
    }

    if (dflash2_meta.has_value()) {
        verify_dflash2_required_tensors(*index, *dflash2_sec, *dflash2_meta, dflash2_tensor_count,
                                        errors);
    } else {
        verify_dflash2_minimal_tensors(*index, errors);
    }

    if (full_mode) {
        scan_section_bf16_tensors_finite(fd, *dflash2_sec, kSectionDrafterDflash2, *index, buf,
                                         errors);
    }
}

constexpr std::array<std::string_view, 8> kAudioNonLayerTensors = {
    "model.audio_tower.subsample_conv_projection.layer0.conv.weight",
    "model.audio_tower.subsample_conv_projection.layer0.norm.weight",
    "model.audio_tower.subsample_conv_projection.layer1.conv.weight",
    "model.audio_tower.subsample_conv_projection.layer1.norm.weight",
    "model.audio_tower.subsample_conv_projection.input_proj_linear.weight",
    "model.audio_tower.output_proj.weight",
    "model.audio_tower.output_proj.bias",
    "model.embed_audio.embedding_projection.weight",
};

constexpr std::array<std::string_view, 10> kAudioClippedLinearBases = {
    "feed_forward1.ffw_layer_1", "feed_forward1.ffw_layer_2", "self_attn.q_proj",
    "self_attn.k_proj",          "self_attn.v_proj",          "self_attn.post",
    "lconv1d.linear_start",      "lconv1d.linear_end",        "feed_forward2.ffw_layer_1",
    "feed_forward2.ffw_layer_2",
};

constexpr std::array<std::string_view, 12> kAudioLayerUnclippedTensors = {
    "feed_forward1.pre_layer_norm.weight",
    "feed_forward1.post_layer_norm.weight",
    "norm_pre_attn.weight",
    "self_attn.per_dim_scale",
    "self_attn.relative_k_proj.weight",
    "norm_post_attn.weight",
    "lconv1d.pre_layer_norm.weight",
    "lconv1d.depthwise_conv1d.weight",
    "lconv1d.conv_norm.weight",
    "feed_forward2.pre_layer_norm.weight",
    "feed_forward2.post_layer_norm.weight",
    "norm_out.weight",
};

Result<float> read_section_bf16_scalar(int fd, const SectionEntry& sec, const WarpTensorDesc& desc,
                                       std::string_view label) {
    if (desc.data_size != sizeof(uint16_t) || desc.data_offset > sec.size ||
        desc.data_size > sec.size - desc.data_offset) {
        return Result<float>::failure(
            std::format("{} scalar '{}' must be a 2-byte in-bounds BF16 tensor", label, desc.name));
    }
    uint16_t raw = 0U;
    if (int err = 0;
        !read_exact_pread(fd, std::as_writable_bytes(std::span<uint16_t, 1>(&raw, 1)).data(),
                          sizeof(raw), sec.offset + desc.data_offset, err)) {
        const std::string detail = (err != 0) ? std::strerror(err) : "unexpected EOF";
        return Result<float>::failure(
            std::format("failed reading {} scalar '{}': {}", label, desc.name, detail));
    }
    if ((raw & 0x7F80U) == 0x7F80U) {
        return Result<float>::failure(
            std::format("{} scalar '{}' is non-finite BF16 (0x{:04X})", label, desc.name, raw));
    }
    return Result<float>::success(std::bit_cast<float>(static_cast<uint32_t>(raw) << 16U));
}

void verify_audio_clamp_pair(int fd, const SectionEntry& audio_sec, const WarpTensorIndex& index,
                             std::string_view base_name, std::string_view min_suffix,
                             std::string_view max_suffix, std::vector<std::string>& errors) {
    const std::string min_name = std::format("{}.{}", base_name, min_suffix);
    const std::string max_name = std::format("{}.{}", base_name, max_suffix);
    const WarpTensorDesc* min_desc = index.find(min_name);
    const WarpTensorDesc* max_desc = index.find(max_name);
    if (min_desc == nullptr || max_desc == nullptr || min_desc->section != kSectionAudio ||
        max_desc->section != kSectionAudio) {
        return;
    }
    auto min_v = read_section_bf16_scalar(fd, audio_sec, *min_desc, "audio");
    if (!min_v.ok()) {
        errors.push_back(std::move(min_v.error));
        return;
    }
    auto max_v = read_section_bf16_scalar(fd, audio_sec, *max_desc, "audio");
    if (!max_v.ok()) {
        errors.push_back(std::move(max_v.error));
        return;
    }
    if (*min_v.value > *max_v.value) {
        errors.push_back(std::format("audio clamp pair '{}' has {} ({}) > {} ({})", base_name,
                                     min_suffix, *min_v.value, max_suffix, *max_v.value));
    }
}

void verify_audio_required_tensors(int fd, const SectionEntry& audio_sec,
                                   const WarpTensorIndex& index, const VerifiedAudioMeta& am,
                                   bool full_mode, size_t actual_tensor_count,
                                   std::vector<std::string>& errors) {
    auto require_audio_tensor = [&](std::string_view name, uint64_t range_lo, uint64_t range_hi) {
        const WarpTensorDesc* desc = index.find(name);
        if (desc == nullptr || desc->section != kSectionAudio) {
            errors.push_back(std::format("audio section is missing required tensor '{}'", name));
            return;
        }
        if (desc->data_offset < range_lo || desc->data_offset + desc->data_size > range_hi) {
            errors.push_back(std::format(
                "audio tensor '{}' [{}, {}) lies outside expected slab [{}, {})", name,
                desc->data_offset, desc->data_offset + desc->data_size, range_lo, range_hi));
        }
    };

    for (const std::string_view name : kAudioNonLayerTensors) {
        require_audio_tensor(name, 0ULL, am.non_layer_bytes);
    }

    for (uint64_t l = 0ULL; l < am.num_layers; ++l) {
        const uint64_t lo = am.layer_offsets[static_cast<size_t>(l)];
        const uint64_t hi = lo + am.layer_sizes[static_cast<size_t>(l)];
        const std::string p = std::format("model.audio_tower.layers.{}.", l);

        for (const std::string_view suffix : kAudioLayerUnclippedTensors) {
            require_audio_tensor(p + std::string(suffix), lo, hi);
        }
        for (const std::string_view base : kAudioClippedLinearBases) {
            const std::string full_base = p + std::string(base);
            require_audio_tensor(full_base + ".linear.weight", lo, hi);
            require_audio_tensor(full_base + ".input_min", lo, hi);
            require_audio_tensor(full_base + ".input_max", lo, hi);
            require_audio_tensor(full_base + ".output_min", lo, hi);
            require_audio_tensor(full_base + ".output_max", lo, hi);
            if (full_mode) {
                verify_audio_clamp_pair(fd, audio_sec, index, full_base, "input_min", "input_max",
                                        errors);
                verify_audio_clamp_pair(fd, audio_sec, index, full_base, "output_min", "output_max",
                                        errors);
            }
        }
    }

    const size_t expected_count =
        kAudioNonLayerTensors.size() +
        (static_cast<size_t>(am.num_layers) *
         (kAudioLayerUnclippedTensors.size() + (kAudioClippedLinearBases.size() * 5U)));
    if (actual_tensor_count != expected_count) {
        errors.push_back(
            std::format("audio section tensor count ({}) does not match expected coverage ({})",
                        actual_tensor_count, expected_count));
    }
}

void verify_audio_section(int fd, std::span<const SectionEntry> active_sections,
                          const std::optional<WarpTensorIndex>& index,
                          const std::optional<VerifiedAudioMeta>& audio_meta, bool full_mode,
                          std::vector<std::byte>& buf, std::vector<std::string>& errors) {
    const SectionEntry* audio_sec = find_active_section(active_sections, kSectionAudio);
    if (audio_sec == nullptr) {
        return;
    }
    if (find_active_section(active_sections, kSectionGemma4Unified) != nullptr &&
        find_active_section(active_sections, "meta") == nullptr) {
        errors.emplace_back("file cannot contain both 'audio' and 'gemma4_unified' sections");
    }
    if (audio_sec->alignment != kWarpAlign2M) {
        errors.push_back(std::format("audio section must use ALIGN_2M alignment (got {})",
                                     audio_sec->alignment));
    }
    if (!index.has_value()) {
        if (find_active_section(active_sections, "tensors.index") == nullptr) {
            errors.emplace_back("audio section requires tensors.index");
        }
        return;
    }

    size_t audio_tensor_count = 0U;
    uint64_t prev_end = 0ULL;
    for (const WarpTensorDesc& desc : index->tensors) {
        if (desc.section != kSectionAudio) {
            continue;
        }
        ++audio_tensor_count;
        if (desc.codec != WarpCodec::BF16) {
            errors.push_back(std::format("audio tensor '{}' must have codec BF16 (got '{}')",
                                         desc.name, warp_codec_name(desc.codec)));
        }
        if (!desc.fused_slices.empty()) {
            errors.push_back(
                std::format("audio tensor '{}' must not have fused_slices", desc.name));
        }
        if ((desc.data_offset % kWarpPlaneAlign) != 0ULL) {
            errors.push_back(std::format("audio tensor '{}' offset {} is not 256-byte aligned",
                                         desc.name, desc.data_offset));
        }
        if (desc.data_offset < prev_end || desc.data_offset > audio_sec->size ||
            desc.data_size > audio_sec->size - desc.data_offset) {
            errors.push_back(
                std::format("audio tensor '{}' [{}, {}) is out of bounds or overlapping", desc.name,
                            desc.data_offset, desc.data_offset + desc.data_size));
        } else {
            prev_end = desc.data_offset + desc.data_size;
        }
    }
    if (audio_tensor_count == 0U) {
        errors.emplace_back("audio section contains no tensors in tensors.index");
        return;
    }

    if (audio_meta.has_value()) {
        verify_audio_required_tensors(fd, *audio_sec, *index, *audio_meta, full_mode,
                                      audio_tensor_count, errors);
    }

    if (full_mode) {
        scan_section_bf16_tensors_finite(fd, *audio_sec, kSectionAudio, *index, buf, errors);
    }
}

void verify_gemma4_unified_tensor_shapes(
    const WarpTensorIndex& index, const std::optional<VerifiedGemma4UnifiedMeta>& unified_meta,
    std::vector<std::string>& errors) {
    std::vector<std::reference_wrapper<const WarpTensorDesc>> found;
    found.reserve(kGemma4UnifiedTensorNames.size());
    for (const std::string_view name : kGemma4UnifiedTensorNames) {
        const WarpTensorDesc* desc = index.find(name);
        if (desc == nullptr || desc->section != kSectionGemma4Unified) {
            errors.push_back(
                std::format("gemma4_unified section is missing required tensor '{}'", name));
        } else {
            found.emplace_back(*desc);
        }
    }
    if (found.size() != kGemma4UnifiedTensorNames.size()) {
        return;
    }

    VerifiedGemma4UnifiedMeta dims;
    if (unified_meta.has_value()) {
        dims = *unified_meta;
    } else {
        const WarpTensorDesc& dense_w = found[2].get();
        const WarpTensorDesc& pos_emb = found[6].get();
        const WarpTensorDesc& vis_proj = found[9].get();
        const WarpTensorDesc& aud_proj = found[10].get();
        if (dense_w.shape.size() != 2U || pos_emb.shape.size() != 3U ||
            vis_proj.shape.size() != 2U || aud_proj.shape.size() != 2U) {
            errors.emplace_back(
                "gemma4_unified tensors have invalid ranks for shape consistency check");
            return;
        }
        dims.mm_embed_dim = dense_w.shape[0];
        dims.patch_dim = dense_w.shape[1];
        dims.mm_posemb_size = pos_emb.shape[0];
        dims.output_proj_dims = vis_proj.shape[0];
        dims.audio_embed_dim = aud_proj.shape[1];
    }

    const std::array<uint64_t, 1> patch_1d{dims.patch_dim};
    const std::array<uint64_t, 2> patch_dense_2d{dims.mm_embed_dim, dims.patch_dim};
    const std::array<uint64_t, 1> mm_1d{dims.mm_embed_dim};
    const std::array<uint64_t, 3> pos_3d{dims.mm_posemb_size, 2ULL, dims.mm_embed_dim};
    const std::array<uint64_t, 2> vis_proj_2d{dims.output_proj_dims, dims.mm_embed_dim};
    const std::array<uint64_t, 2> aud_proj_2d{dims.output_proj_dims, dims.audio_embed_dim};
    const std::array<std::span<const uint64_t>, kGemma4UnifiedTensorNames.size()> expected_shapes{
        patch_1d, patch_1d, patch_dense_2d, mm_1d,       mm_1d,       mm_1d,
        pos_3d,   mm_1d,    mm_1d,          vis_proj_2d, aud_proj_2d,
    };

    for (size_t i = 0; i < found.size(); ++i) {
        const WarpTensorDesc& desc = found[i].get();
        const std::span<const uint64_t> exp = expected_shapes[i];
        if (desc.shape.size() != exp.size() ||
            !std::equal(desc.shape.begin(), desc.shape.end(), exp.begin())) {
            errors.push_back(
                std::format("gemma4_unified tensor '{}' has inconsistent shape", desc.name));
        }
    }

    if (const WarpTensorDesc* emb = index.find("model.language_model.embed_tokens.weight");
        emb != nullptr && emb->shape.size() == 2U && dims.output_proj_dims != emb->shape[1]) {
        errors.push_back(std::format(
            "gemma4_unified output_proj_dims ({}) does not match embed_tokens hidden_size ({})",
            dims.output_proj_dims, emb->shape[1]));
    }
}

void verify_gemma4_unified_section(int fd, std::span<const SectionEntry> active_sections,
                                   const std::optional<WarpTensorIndex>& index,
                                   const std::optional<VerifiedGemma4UnifiedMeta>& unified_meta,
                                   bool full_mode, std::vector<std::byte>& buf,
                                   std::vector<std::string>& errors) {
    const SectionEntry* unified_sec = find_active_section(active_sections, kSectionGemma4Unified);
    if (unified_sec == nullptr) {
        return;
    }
    if (find_active_section(active_sections, kSectionVision) != nullptr &&
        find_active_section(active_sections, "meta") == nullptr) {
        errors.emplace_back("file cannot contain both 'vision' and 'gemma4_unified' sections");
    }
    if (unified_sec->alignment != kWarpAlign4K) {
        errors.push_back(std::format("gemma4_unified section must use ALIGN_4K alignment (got {})",
                                     unified_sec->alignment));
    }
    if (!index.has_value()) {
        if (find_active_section(active_sections, "tensors.index") == nullptr) {
            errors.emplace_back("gemma4_unified section requires tensors.index");
        }
        return;
    }

    size_t unified_tensor_count = 0U;
    uint64_t prev_end = 0ULL;
    for (const WarpTensorDesc& desc : index->tensors) {
        if (desc.section != kSectionGemma4Unified) {
            continue;
        }
        ++unified_tensor_count;
        if (desc.codec != WarpCodec::BF16) {
            errors.push_back(
                std::format("gemma4_unified tensor '{}' must have codec BF16 (got '{}')", desc.name,
                            warp_codec_name(desc.codec)));
        }
        if (!desc.fused_slices.empty()) {
            errors.push_back(
                std::format("gemma4_unified tensor '{}' must not have fused_slices", desc.name));
        }
        if ((desc.data_offset % kWarpPlaneAlign) != 0ULL) {
            errors.push_back(
                std::format("gemma4_unified tensor '{}' offset {} is not 256-byte aligned",
                            desc.name, desc.data_offset));
        }
        if (desc.data_offset < prev_end || desc.data_offset > unified_sec->size ||
            desc.data_size > unified_sec->size - desc.data_offset) {
            errors.push_back(
                std::format("gemma4_unified tensor '{}' [{}, {}) is out of bounds or overlapping",
                            desc.name, desc.data_offset, desc.data_offset + desc.data_size));
        } else {
            prev_end = desc.data_offset + desc.data_size;
        }
    }
    if (unified_tensor_count != kGemma4UnifiedTensorNames.size()) {
        errors.push_back(std::format(
            "gemma4_unified section must contain exactly {} tensors in tensors.index (found {})",
            kGemma4UnifiedTensorNames.size(), unified_tensor_count));
    }

    verify_gemma4_unified_tensor_shapes(*index, unified_meta, errors);

    if (full_mode) {
        scan_section_bf16_tensors_finite(fd, *unified_sec, kSectionGemma4Unified, *index, buf,
                                         errors);
    }
}

constexpr uint64_t kPleVerifyPagesPerChunk = 256ULL; // 1 MiB (256 * 4096 B)

Result<bool> check_iq4_nl_row_scales(std::span<const std::byte> row_bytes, uint64_t row_index,
                                     uint64_t row_file_offset, std::string_view label) {
    for (uint32_t blk = 0U; blk < ple::kPleBlocksPerRow; ++blk) {
        const size_t scale_off =
            (static_cast<size_t>(blk) * ple::kPleBlockBytes) + ple::kPleBlockScaleOffsetBytes;
        const auto lo = std::to_integer<uint16_t>(row_bytes[scale_off]);
        const auto hi = std::to_integer<uint16_t>(row_bytes[scale_off + 1U]);
        if (const auto raw_scale = static_cast<uint16_t>(lo | static_cast<uint16_t>(hi << 8U));
            (raw_scale & 0x7C00U) == 0x7C00U) {
            return Result<bool>::failure(std::format(
                "{} contains non-finite IQ4_NL_ROW FP16 scale 0x{:04X} at row {}, block {} (file "
                "offset {})",
                label, raw_scale, row_index, blk, row_file_offset + scale_off));
        }
    }
    return Result<bool>::success(true);
}

Result<bool> verify_ple_page_packed_chunk(int fd, uint64_t section_offset, uint64_t total_rows,
                                          uint64_t page_start, uint64_t page_count,
                                          std::vector<std::byte>& buf) {
    const uint64_t byte_len = page_count * ple::kPlePageBytes;
    const uint64_t chunk_off = section_offset + (page_start * ple::kPlePageBytes);
    if (buf.size() < byte_len) {
        buf.resize(static_cast<size_t>(byte_len));
    }
    if (int err = 0; !read_exact_pread(fd, buf.data(), byte_len, chunk_off, err)) {
        const std::string detail = (err != 0) ? std::strerror(err) : "unexpected EOF";
        return Result<bool>::failure(
            std::format("failed reading ple section at page {}: {}", page_start, detail));
    }
    for (uint64_t p = 0ULL; p < page_count; ++p) {
        const uint64_t page_idx = page_start + p;
        const uint64_t page_file_off = chunk_off + (p * ple::kPlePageBytes);
        const std::byte* const page_ptr = buf.data() + static_cast<size_t>(p * ple::kPlePageBytes);
        const uint64_t first_row = page_idx * ple::kPlePagePackedRowsPer4K;
        const uint64_t rows_on_page =
            std::min<uint64_t>(ple::kPlePagePackedRowsPer4K, total_rows - first_row);

        for (uint64_t slot = 0ULL; slot < rows_on_page; ++slot) {
            const uint64_t intra_off = slot * ple::kPleRowBytes;
            const auto row_span =
                std::span<const std::byte>(page_ptr + intra_off, ple::kPleRowBytes);
            if (auto r = check_iq4_nl_row_scales(row_span, first_row + slot,
                                                 page_file_off + intra_off, "ple section");
                !r.ok()) {
                return r;
            }
        }

        const uint64_t tail_off = rows_on_page * ple::kPleRowBytes;
        const uint64_t tail_len = ple::kPlePageBytes - tail_off;
        if (const std::span<const std::byte> tail_span(page_ptr + tail_off,
                                                       static_cast<size_t>(tail_len));
            !all_bytes_zero_u64(tail_span)) {
            return Result<bool>::failure(
                format_nonzero_byte_error(tail_span, page_file_off + tail_off,
                                          std::format("ple page {} tail padding", page_idx)));
        }
    }
    return Result<bool>::success(true);
}

struct PleVerifyPoolState {
    int fd = -1;
    uint64_t section_offset = 0ULL;
    uint64_t total_rows = 0ULL;
    uint64_t total_pages = 0ULL;
    uint64_t num_chunks = 0ULL;
    std::atomic<uint64_t> next_chunk{0ULL};
    std::atomic<bool> failed{false};
    std::atomic<const char*> fatal_err{nullptr};
    std::mutex err_mu;
    std::string first_err;

    void record_error(std::string msg) {
        std::scoped_lock lock(err_mu);
        if (first_err.empty()) {
            first_err = std::move(msg);
        }
        failed.store(true);
    }
};

void run_ple_verify_worker(PleVerifyPoolState& state, bool own_fd,
                           std::vector<std::byte>* external_buf) noexcept {
    try {
        const ScopedFd local_fd(own_fd ? open_worker_fd(state.fd) : -1);
        const int worker_fd = (local_fd.get() >= 0) ? local_fd.get() : state.fd;
        std::vector<std::byte> local_buf;
        std::vector<std::byte>& buf = (external_buf != nullptr) ? *external_buf : local_buf;

        while (!state.failed.load()) {
            const uint64_t chunk_idx = state.next_chunk.fetch_add(1ULL);
            if (chunk_idx >= state.num_chunks) {
                return;
            }
            const uint64_t p0 = chunk_idx * kPleVerifyPagesPerChunk;
            const uint64_t count =
                std::min<uint64_t>(kPleVerifyPagesPerChunk, state.total_pages - p0);
            Result<bool> res = verify_ple_page_packed_chunk(worker_fd, state.section_offset,
                                                            state.total_rows, p0, count, buf);
            (void)::posix_fadvise(
                worker_fd, static_cast<off_t>(state.section_offset + (p0 * ple::kPlePageBytes)),
                static_cast<off_t>(count * ple::kPlePageBytes), POSIX_FADV_DONTNEED);
            if (!res.ok()) {
                state.record_error(std::move(res.error));
                return;
            }
        }
    } catch (const std::bad_alloc&) {
        state.fatal_err.store("worker out of memory");
        state.failed.store(true);
    } catch (const std::exception&) {
        state.fatal_err.store("worker threw unexpected exception");
        state.failed.store(true);
    }
}

void verify_ple_section(int fd, std::span<const SectionEntry> active_sections,
                        const std::optional<VerifiedPleMeta>& ple_meta, bool full_mode,
                        size_t num_threads, std::vector<std::byte>& buf,
                        std::vector<std::string>& errors) {
    const SectionEntry* ple_sec = find_active_section(active_sections, kSectionPle);
    if (ple_sec == nullptr) {
        return;
    }
    if (ple_sec->alignment != kWarpAlign2M) {
        errors.push_back(
            std::format("ple section must use ALIGN_2M alignment (got {})", ple_sec->alignment));
    }
    if (!ple_meta.has_value()) {
        if (find_active_section(active_sections, "meta") == nullptr &&
            (ple_sec->size % ple::kPlePageBytes) != 0ULL) {
            errors.push_back(std::format("ple section size ({}) is not a multiple of {} bytes",
                                         ple_sec->size, ple::kPlePageBytes));
        }
        return;
    }

    if (const uint64_t expected_bytes = ple::compute_ple_section_bytes(ple_meta->row_count);
        expected_bytes == 0ULL || ple_sec->size != expected_bytes) {
        errors.push_back(std::format(
            "ple section size ({}) does not match expected compute_ple_section_bytes({}) ({})",
            ple_sec->size, ple_meta->row_count, expected_bytes));
        return;
    }
    if (!full_mode) {
        return;
    }

    PleVerifyPoolState state;
    state.fd = fd;
    state.section_offset = ple_sec->offset;
    state.total_rows = ple_meta->row_count;
    state.total_pages = ((ple_meta->row_count - 1ULL) / ple::kPlePagePackedRowsPer4K) + 1ULL;
    state.num_chunks =
        (state.total_pages + kPleVerifyPagesPerChunk - 1ULL) / kPleVerifyPagesPerChunk;

    const size_t requested = (num_threads == 0U) ? default_worker_threads(8U)
                                                 : std::min<size_t>(num_threads, kMaxVerifyThreads);
    if (const auto active_threads = static_cast<size_t>(
            std::min<uint64_t>(requested, std::max<uint64_t>(1ULL, state.num_chunks)));
        active_threads <= 1U) {
        run_ple_verify_worker(state, false, &buf);
    } else {
        std::vector<std::jthread> pool;
        pool.reserve(active_threads - 1U);
        for (size_t t = 1U; t < active_threads; ++t) {
            pool.emplace_back(run_ple_verify_worker, std::ref(state), true, nullptr);
        }
        run_ple_verify_worker(state, false, &buf);
    }

    (void)::posix_fadvise(fd, static_cast<off_t>(ple_sec->offset),
                          static_cast<off_t>(ple_sec->stored_size), POSIX_FADV_DONTNEED);
    if (const char* fatal = state.fatal_err.load(); fatal != nullptr) {
        errors.emplace_back(fatal);
    } else if (!state.first_err.empty()) {
        errors.push_back(std::move(state.first_err));
    }
}

void verify_embedding_gemma2_sections(int fd, uint32_t arch_id,
                                      std::span<const SectionEntry> active_sections,
                                      const std::optional<WarpTensorIndex>& index, bool full_mode,
                                      std::vector<std::byte>& buf,
                                      std::vector<std::string>& errors) {
    if (arch_id != static_cast<uint32_t>(WarpArchId::EMBEDDING_GEMMA2)) {
        return;
    }
    for (const std::string_view sec_name : {"embeddings", "dense"}) {
        const SectionEntry* sec = find_active_section(active_sections, sec_name);
        if (sec == nullptr) {
            errors.push_back(
                std::format("embedding_gemma2 file is missing required '{}' section", sec_name));
            continue;
        }
        if (sec->alignment != kWarpAlign2M) {
            errors.push_back(
                std::format("embedding_gemma2 '{}' section must use ALIGN_2M alignment (got {})",
                            sec_name, sec->alignment));
        }
        if (full_mode && index.has_value()) {
            scan_section_bf16_tensors_finite(fd, *sec, sec_name, *index, buf, errors);
        }
    }
}

void verify_meta_and_index(int fd, uint32_t arch_id, std::span<const SectionEntry> active_sections,
                           VerifyReport& report, std::optional<WarpTensorIndex>& out_index,
                           VerifiedMetaOutputs& out_meta) {
    for (const SectionEntry& sec : active_sections) {
        const std::string_view name = section_entry_name(sec);
        if (name == "meta") {
            verify_meta_section(fd, sec, arch_id, active_sections, out_meta, report.errors);
        } else if (name == "tensors.index") {
            verify_tensor_index_section(fd, sec, active_sections, report, out_index);
        }
    }
}

template <typename ChunkChecker>
Result<bool> scan_tensor_scale_bytes(int fd, const WarpTensorDesc& desc,
                                     uint64_t scales_file_offset, std::vector<std::byte>& buf,
                                     std::string_view codec_label, ChunkChecker check_chunk) {
    const auto need = static_cast<size_t>(std::min<uint64_t>(kVerifyChunkBytes, desc.scales_size));
    if (buf.size() < need) {
        buf.resize(need);
    }

    uint64_t done = 0;
    Result<bool> result = Result<bool>::success(true);
    while (done < desc.scales_size && result.ok()) {
        const auto chunk = static_cast<size_t>(std::min<uint64_t>(desc.scales_size - done, need));
        if (int err = 0; !read_exact_pread(fd, buf.data(), chunk, scales_file_offset + done, err)) {
            const std::string detail = (err != 0) ? std::strerror(err) : "unexpected EOF";
            result = Result<bool>::failure(std::format(
                "failed reading {} scales for tensor '{}': {}", codec_label, desc.name, detail));
        } else if (auto chk = check_chunk(std::span<const std::byte>(buf.data(), chunk), done);
                   !chk.ok()) {
            result = std::move(chk);
        } else {
            done += chunk;
        }
    }
    (void)::posix_fadvise(fd, static_cast<off_t>(scales_file_offset),
                          static_cast<off_t>(desc.scales_size), POSIX_FADV_DONTNEED);
    return result;
}

Result<bool> verify_mxfp8_tensor_scales(int fd, const WarpTensorDesc& desc,
                                        uint64_t scales_file_offset, std::vector<std::byte>& buf) {
    return scan_tensor_scale_bytes(
        fd, desc, scales_file_offset, buf, "MXFP8",
        [&desc, scales_file_offset](std::span<const std::byte> chunk, uint64_t done) {
            if (const void* hit =
                    std::memchr(chunk.data(), static_cast<int>(kWarpMxfp8ScaleNaN), chunk.size());
                hit != nullptr) {
                const auto hit_off =
                    static_cast<uint64_t>(static_cast<const std::byte*>(hit) - chunk.data());
                const uint64_t rel_off = done + hit_off;
                return Result<bool>::failure(std::format(
                    "MXFP8 tensor '{}' contains forbidden UE8M0 NaN scale byte 0xFF at scales "
                    "offset {} (file offset {})",
                    desc.name, rel_off, scales_file_offset + rel_off));
            }
            return Result<bool>::success(true);
        });
}

Result<bool> verify_nvfp4_tensor_scales(int fd, const WarpTensorDesc& desc,
                                        uint64_t scales_file_offset, std::vector<std::byte>& buf) {
    return scan_tensor_scale_bytes(
        fd, desc, scales_file_offset, buf, "NVFP4_PLANES",
        [&desc, scales_file_offset](std::span<const std::byte> chunk, uint64_t done) {
            for (size_t i = 0; i < chunk.size(); ++i) {
                if (const auto b = std::to_integer<uint8_t>(chunk[i]); b > kWarpNvfp4ScaleMax) {
                    const uint64_t rel_off = done + i;
                    return Result<bool>::failure(std::format(
                        "NVFP4_PLANES tensor '{}' contains forbidden UE4M3 scale byte 0x{:02X} (> "
                        "0x7E) at scales offset {} (file offset {})",
                        desc.name, b, rel_off, scales_file_offset + rel_off));
                }
            }
            return Result<bool>::success(true);
        });
}

Result<bool> verify_int4_tensor_scales(int fd, const WarpTensorDesc& desc,
                                       uint64_t scales_file_offset, std::vector<std::byte>& buf) {
    return scan_tensor_scale_bytes(
        fd, desc, scales_file_offset, buf, "INT4_SYM_G32",
        [&desc, scales_file_offset](std::span<const std::byte> chunk, uint64_t done) {
            for (size_t off = 0U; off + sizeof(uint16_t) <= chunk.size(); off += sizeof(uint16_t)) {
                uint16_t raw = 0U;
                std::memcpy(&raw, chunk.subspan(off, sizeof(raw)).data(), sizeof(raw));
                if ((raw & 0x7C00U) == 0x7C00U) {
                    const uint64_t rel_off = done + off;
                    return Result<bool>::failure(std::format(
                        "INT4_SYM_G32 tensor '{}' contains non-finite F16 scale 0x{:04X} at "
                        "scales offset {} (file offset {})",
                        desc.name, raw, rel_off, scales_file_offset + rel_off));
                }
            }
            return Result<bool>::success(true);
        });
}

struct Iq4NlChunkView {
    std::string_view tensor_name;
    std::span<const std::byte> data;
    uint64_t row_base = 0ULL;
    uint64_t chunk_rows = 0ULL;
    uint64_t row_bytes = 0ULL;
    uint64_t blocks_per_row = 0ULL;
    uint64_t chunk_file_offset = 0ULL;
};

Result<bool> check_iq4_nl_chunk_scales(const Iq4NlChunkView& chunk) {
    for (uint64_t r = 0ULL; r < chunk.chunk_rows; ++r) {
        for (uint64_t blk = 0ULL; blk < chunk.blocks_per_row; ++blk) {
            const auto scale_off =
                static_cast<size_t>((r * chunk.row_bytes) + (blk * ple::kPleBlockBytes) +
                                    ple::kPleBlockScaleOffsetBytes);
            const auto lo = std::to_integer<uint16_t>(chunk.data[scale_off]);
            const auto hi = std::to_integer<uint16_t>(chunk.data[scale_off + 1U]);
            if (const auto raw_scale = static_cast<uint16_t>(lo | static_cast<uint16_t>(hi << 8U));
                (raw_scale & 0x7C00U) == 0x7C00U) {
                return Result<bool>::failure(std::format(
                    "IQ4_NL_ROW tensor '{}' contains non-finite FP16 scale 0x{:04X} at row "
                    "{}, block {} (file offset {})",
                    chunk.tensor_name, raw_scale, chunk.row_base + r, blk,
                    chunk.chunk_file_offset + scale_off));
            }
        }
    }
    return Result<bool>::success(true);
}

Result<bool> verify_iq4_nl_tensor_scales(int fd, const WarpTensorDesc& desc,
                                         uint64_t data_file_offset, std::vector<std::byte>& buf) {
    if (desc.shape.size() != 2U) {
        return Result<bool>::failure(std::format("IQ4_NL_ROW tensor '{}' must be 2D", desc.name));
    }
    const uint64_t row_bytes = iq4_nl_row_bytes(desc.shape[1]);
    if (row_bytes == 0ULL) {
        return Result<bool>::failure(std::format(
            "IQ4_NL_ROW tensor '{}' has invalid row dimension {}", desc.name, desc.shape[1]));
    }
    const uint64_t blocks_per_row = desc.shape[1] / ple::kPleBlockElems;
    const uint64_t rows_per_chunk = std::max<uint64_t>(1ULL, kVerifyChunkBytes / row_bytes);
    if (const auto cap =
            static_cast<size_t>(std::min<uint64_t>(desc.data_size, rows_per_chunk * row_bytes));
        buf.size() < cap) {
        buf.resize(cap);
    }

    uint64_t row_done = 0ULL;
    Result<bool> result = Result<bool>::success(true);
    while (row_done < desc.shape[0] && result.ok()) {
        const uint64_t chunk_rows = std::min<uint64_t>(rows_per_chunk, desc.shape[0] - row_done);
        const uint64_t chunk_bytes = chunk_rows * row_bytes;
        const uint64_t chunk_off = data_file_offset + (row_done * row_bytes);
        if (int err = 0; !read_exact_pread(fd, buf.data(), chunk_bytes, chunk_off, err)) {
            const std::string detail = (err != 0) ? std::strerror(err) : "unexpected EOF";
            result = Result<bool>::failure(std::format(
                "failed reading IQ4_NL_ROW data for tensor '{}': {}", desc.name, detail));
        } else if (auto chk = check_iq4_nl_chunk_scales(Iq4NlChunkView{
                       .tensor_name = desc.name,
                       .data =
                           std::span<const std::byte>(buf.data(), static_cast<size_t>(chunk_bytes)),
                       .row_base = row_done,
                       .chunk_rows = chunk_rows,
                       .row_bytes = row_bytes,
                       .blocks_per_row = blocks_per_row,
                       .chunk_file_offset = chunk_off,
                   });
                   !chk.ok()) {
            result = std::move(chk);
        } else {
            row_done += chunk_rows;
        }
    }
    (void)::posix_fadvise(fd, static_cast<off_t>(data_file_offset),
                          static_cast<off_t>(desc.data_size), POSIX_FADV_DONTNEED);
    return result;
}

void verify_quantized_scales(int fd, std::span<const SectionEntry> active_sections,
                             const WarpTensorIndex& index, std::vector<std::byte>& buf,
                             std::vector<std::string>& errors) {
    using enum WarpCodec;
    for (const WarpTensorDesc& desc : index.tensors) {
        if (desc.codec == IQ4_NL_ROW) {
            const SectionEntry* sec = find_active_section(active_sections, desc.section);
            if (sec == nullptr || desc.data_offset > sec->size ||
                desc.data_size > sec->size - desc.data_offset) {
                continue;
            }
            if (auto res =
                    verify_iq4_nl_tensor_scales(fd, desc, sec->offset + desc.data_offset, buf);
                !res.ok()) {
                errors.push_back(std::move(res.error));
            }
            continue;
        }
        if (desc.codec != MXFP8 && desc.codec != NVFP4_PLANES && desc.codec != INT4_SYM_G32) {
            continue;
        }
        const SectionEntry* sec = find_active_section(active_sections, desc.section);
        if (sec == nullptr || desc.scales_offset > sec->size ||
            desc.scales_size > sec->size - desc.scales_offset) {
            continue;
        }

        const uint64_t scales_file_offset = sec->offset + desc.scales_offset;
        Result<bool> res = Result<bool>::success(true);
        if (desc.codec == MXFP8) {
            res = verify_mxfp8_tensor_scales(fd, desc, scales_file_offset, buf);
        } else if (desc.codec == NVFP4_PLANES) {
            res = verify_nvfp4_tensor_scales(fd, desc, scales_file_offset, buf);
        } else {
            res = verify_int4_tensor_scales(fd, desc, scales_file_offset, buf);
        }
        if (!res.ok()) {
            errors.push_back(std::move(res.error));
        }
    }
}

void verify_padding_and_gaps(int fd, std::span<const SectionEntry> active_sections,
                             uint64_t actual_file_size, std::vector<std::byte>& zero_buf,
                             std::vector<std::string>& errors) {
    if (!active_sections.empty() && active_sections[0].offset > kWarpHeaderSize) {
        if (auto z =
                verify_zero_range(fd, kWarpHeaderSize, active_sections[0].offset - kWarpHeaderSize,
                                  "header-to-first-section gap", zero_buf);
            !z.ok()) {
            errors.push_back(std::move(z.error));
        }
    }

    for (size_t i = 0; i < active_sections.size(); ++i) {
        const SectionEntry& sec = active_sections[i];
        const std::string_view name = section_entry_name(sec);
        const uint64_t tail_start = sec.offset + sec.size;
        const uint64_t tail_end = sec.offset + sec.stored_size;
        if (tail_end > tail_start) {
            const std::string label = std::format("section '{}' tail padding", name);
            if (auto z = verify_zero_range(fd, tail_start, tail_end - tail_start, label, zero_buf);
                !z.ok()) {
                errors.push_back(std::move(z.error));
            }
        }

        const bool has_next = (i + 1U) < active_sections.size();
        const uint64_t next_start = has_next ? active_sections[i + 1U].offset : actual_file_size;
        if (next_start > tail_end) {
            const std::string label = has_next ? std::format("inter-section gap after '{}'", name)
                                               : std::string("trailing file padding");
            if (auto z = verify_zero_range(fd, tail_end, next_start - tail_end, label, zero_buf);
                !z.ok()) {
                errors.push_back(std::move(z.error));
            }
        }
    }
}

struct VerifyPoolState {
    int fd = -1;
    std::span<const SectionEntry> active_sections;
    std::span<const size_t> work_order;
    std::vector<std::string> sec_errors;
    std::vector<uint8_t> sec_verified;
    std::atomic<size_t> next_work{0};
    std::atomic<bool> failed{false};
    std::atomic<const char*> fatal_err{nullptr};
};

void run_verify_section_worker(VerifyPoolState& state, bool own_fd,
                               std::vector<std::byte>* external_buf) noexcept {
    try {
        const ScopedFd local_fd(own_fd ? open_worker_fd(state.fd) : -1);
        const int worker_fd = (local_fd.get() >= 0) ? local_fd.get() : state.fd;
        std::vector<std::byte> local_buf;
        std::vector<std::byte>& buf = (external_buf != nullptr) ? *external_buf : local_buf;
        while (!state.failed.load()) {
            const size_t pos = state.next_work.fetch_add(1U);
            if (pos >= state.work_order.size()) {
                return;
            }
            const size_t idx = state.work_order[pos];
            if (auto res = verify_section_sha256(worker_fd, state.active_sections[idx], buf);
                res.ok()) {
                state.sec_verified[idx] = 1U;
            } else {
                state.sec_errors[idx] = std::move(res.error);
            }
        }
    } catch (const std::bad_alloc&) {
        state.fatal_err.store("worker out of memory");
        state.failed.store(true);
    } catch (const std::exception&) {
        state.fatal_err.store("worker threw unexpected exception");
        state.failed.store(true);
    }
}

size_t compute_verify_threads(size_t num_threads, size_t nsec) noexcept {
    const size_t requested = (num_threads == 0U) ? default_worker_threads(8U)
                                                 : std::min<size_t>(num_threads, kMaxVerifyThreads);
    return std::min<size_t>(requested, std::max<size_t>(1U, nsec));
}

void verify_sections_sha256(int fd, std::span<const SectionEntry> active_sections,
                            size_t num_threads, std::vector<std::byte>& reuse_buf,
                            VerifyReport& report) {
    const size_t nsec = active_sections.size();
    std::vector<size_t> work_order(nsec);
    std::iota(work_order.begin(), work_order.end(), 0U);
    std::ranges::sort(work_order, [active_sections](size_t a, size_t b) {
        return active_sections[a].size > active_sections[b].size;
    });

    VerifyPoolState state;
    state.fd = fd;
    state.active_sections = active_sections;
    state.work_order = work_order;
    state.sec_errors.resize(nsec);
    state.sec_verified.assign(nsec, 0U);

    if (const size_t active_threads = compute_verify_threads(num_threads, nsec);
        active_threads <= 1U) {
        run_verify_section_worker(state, false, &reuse_buf);
    } else {
        std::vector<std::jthread> pool;
        pool.reserve(active_threads - 1U);
        for (size_t t = 1; t < active_threads; ++t) {
            pool.emplace_back(run_verify_section_worker, std::ref(state), true, nullptr);
        }
        run_verify_section_worker(state, false, &reuse_buf);
    }

    if (const char* fatal = state.fatal_err.load(); fatal != nullptr) {
        report.errors.emplace_back(fatal);
    }
    for (size_t i = 0; i < nsec; ++i) {
        if (state.sec_verified[i] != 0U) {
            report.sections[i].sha256_verified = true;
        } else if (!state.sec_errors[i].empty()) {
            report.errors.push_back(std::move(state.sec_errors[i]));
        }
    }
}

} // namespace

std::string_view verify_cli_usage() noexcept {
    return "Usage: warp-verify <path.warp> [--quick] [--json] [--threads <T>] [--help]\n"
           "\n"
           "Options:\n"
           "  --quick          Validate 64 KiB header, Merkle root, meta, and tensors.index only\n"
           "  --json           Emit verification report as JSON\n"
           "  --threads <T>    Worker threads for section SHA-256 hashing (default: 0 = auto)\n"
           "  --help, -h       Show this help message\n";
}

VerifyCliParseResult parse_verify_cli_args(std::span<const std::string_view> args) {
    VerifyCliParseResult result;
    size_t index = 0;
    while (index < args.size()) {
        const std::string_view arg = args[index];
        ++index;
        if (arg == "--help" || arg == "-h") {
            result.options.show_help = true;
            return result;
        }
        if (arg == "--quick") {
            result.options.verify.quick = true;
            continue;
        }
        if (arg == "--json") {
            result.options.json_output = true;
            continue;
        }
        if (arg == "--threads") {
            if (index >= args.size() ||
                !parse_cli_size(args[index], result.options.verify.num_threads)) {
                result.error = "--threads requires a non-negative integer value";
                result.show_usage = true;
                return result;
            }
            ++index;
            continue;
        }
        if (arg.starts_with('-')) {
            result.error = std::format("unknown argument '{}'", arg);
            result.show_usage = true;
            return result;
        }
        if (!result.options.input_path.empty()) {
            result.error = std::format("unexpected extra positional argument '{}'", arg);
            result.show_usage = true;
            return result;
        }
        result.options.input_path = std::filesystem::path(arg);
    }

    if (result.options.input_path.empty()) {
        result.error = "missing required <path.warp> argument";
        result.show_usage = true;
        return result;
    }
    return result;
}

VerifyReport verify_warp_file(const std::filesystem::path& path, const VerifyOptions& options) {
    VerifyReport report;
    report.path = path;
    report.quick = options.quick;

    int raw_fd = -1;
    do {
        raw_fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    } while (raw_fd < 0 && errno == EINTR);
    if (raw_fd < 0) {
        report.errors.push_back("failed to open .warp file '" + path.string() +
                                "': " + std::strerror(errno));
        return report;
    }
    const ScopedFd fd(raw_fd);

    struct stat st{};
    if (::fstat(fd.get(), &st) != 0) {
        report.errors.push_back("failed to stat .warp file '" + path.string() +
                                "': " + std::strerror(errno));
        return report;
    }
    if (!S_ISREG(st.st_mode)) {
        report.errors.push_back(".warp path is not a regular file: '" + path.string() + "'");
        return report;
    }
    if (st.st_size < 0) {
        report.errors.emplace_back("invalid negative file size reported by fstat");
        return report;
    }

    const auto actual_file_size = static_cast<uint64_t>(st.st_size);
    report.file_size = actual_file_size;
    if (actual_file_size < kWarpHeaderSize) {
        report.errors.push_back(
            std::format(".warp file size ({}) is smaller than 64 KiB header", actual_file_size));
        return report;
    }
    if ((actual_file_size % kWarpAlign4K) != 0ULL) {
        report.errors.push_back(
            std::format(".warp file size ({}) is not a multiple of 4096 bytes", actual_file_size));
        return report;
    }

    // Uninitialized on stack: read_exact_pread unconditionally fills all 65,536 bytes on success.
    WarpHeaderBlock block; // NOLINT(cppcoreguidelines-pro-type-member-init)
    if (int read_err = 0; !read_exact_pread(
            fd.get(), std::as_writable_bytes(std::span<WarpHeaderBlock, 1>(&block, 1)).data(),
            sizeof(block), 0U, read_err)) {
        const std::string detail = (read_err != 0) ? std::strerror(read_err) : "unexpected EOF";
        report.errors.push_back("failed to read 64 KiB header: " + detail);
        return report;
    }

    report.arch_id = block.file_header.arch_id;
    if (is_valid_warp_arch_id(block.file_header.arch_id)) {
        report.arch_name =
            std::string(warp_arch_name(static_cast<WarpArchId>(block.file_header.arch_id)));
    }
    report.header_crc32c = block.file_header.header_crc32c;
    report.header_sha256_hex =
        bytes_to_hex(std::as_bytes(std::span<const uint8_t, 32>(block.file_header.header_sha256)));
    report.section_count = block.file_header.section_count;

    if (auto hdr_ok = validate_warp_header(block, actual_file_size, true); !hdr_ok.ok()) {
        report.errors.push_back(std::move(hdr_ok.error));
        return report;
    }

    const std::span<const SectionEntry> active_sections(block.sections.data(),
                                                        block.file_header.section_count);
    report.sections.reserve(active_sections.size());
    for (const SectionEntry& sec : active_sections) {
        report.sections.push_back(VerifySectionReport{
            .name = std::string(section_entry_name(sec)),
            .offset = sec.offset,
            .size = sec.size,
            .stored_size = sec.stored_size,
            .alignment = sec.alignment,
            .sha256_hex = bytes_to_hex(std::as_bytes(std::span<const uint8_t, 32>(sec.sha256))),
            .sha256_verified = false,
        });
    }

    std::optional<WarpTensorIndex> parsed_index;
    VerifiedMetaOutputs meta_outputs;
    verify_meta_and_index(fd.get(), block.file_header.arch_id, active_sections, report,
                          parsed_index, meta_outputs);

    std::vector<std::byte> io_buf;
    verify_readout_section(fd.get(), active_sections, parsed_index, meta_outputs.readout_code_count,
                           !options.quick, io_buf, report.errors);
    verify_moe_sections(fd.get(), active_sections, !options.quick, io_buf, report.errors);
    verify_ple_section(fd.get(), active_sections, meta_outputs.ple_meta, !options.quick,
                       options.num_threads, io_buf, report.errors);
    verify_drafter_mtp_section(active_sections, parsed_index, report.errors);
    verify_drafter_dflash2_and_vocab_sections(fd.get(), active_sections, parsed_index,
                                              meta_outputs.dflash2_meta, !options.quick, io_buf,
                                              report.errors);
    verify_vision_section(fd.get(), active_sections, parsed_index, meta_outputs.vision_meta,
                          !options.quick, io_buf, report.errors);
    verify_audio_section(fd.get(), active_sections, parsed_index, meta_outputs.audio_meta,
                         !options.quick, io_buf, report.errors);
    verify_gemma4_unified_section(fd.get(), active_sections, parsed_index,
                                  meta_outputs.unified_meta, !options.quick, io_buf, report.errors);
    verify_embedding_gemma2_sections(fd.get(), block.file_header.arch_id, active_sections,
                                     parsed_index, !options.quick, io_buf, report.errors);

    if (!options.quick) {
        (void)::posix_fadvise(fd.get(), 0, 0, POSIX_FADV_SEQUENTIAL);
        verify_padding_and_gaps(fd.get(), active_sections, actual_file_size, io_buf, report.errors);
        verify_sections_sha256(fd.get(), active_sections, options.num_threads, io_buf, report);
        if (parsed_index.has_value()) {
            verify_quantized_scales(fd.get(), active_sections, *parsed_index, io_buf,
                                    report.errors);
        }
    }

    report.valid = report.errors.empty();
    return report;
}

std::string verify_report_to_json(const VerifyReport& report) {
    nlohmann::json sections_json = nlohmann::json::array();
    for (const VerifySectionReport& sec : report.sections) {
        sections_json.push_back(nlohmann::json{
            {"name", sec.name},
            {"offset", sec.offset},
            {"size", sec.size},
            {"stored_size", sec.stored_size},
            {"alignment", sec.alignment},
            {"sha256", sec.sha256_hex},
            {"sha256_verified", sec.sha256_verified},
        });
    }

    const nlohmann::json root{
        {"valid", report.valid},
        {"path", report.path.string()},
        {"file_size", report.file_size},
        {"arch_id", report.arch_id},
        {"arch_name", report.arch_name},
        {"header_crc32c", report.header_crc32c},
        {"header_sha256", report.header_sha256_hex},
        {"section_count", report.section_count},
        {"tensor_count", report.tensor_count},
        {"quick", report.quick},
        {"sections", std::move(sections_json)},
        {"errors", report.errors},
    };
    return root.dump(2);
}

std::string verify_report_to_text(const VerifyReport& report) {
    std::ostringstream oss;
    oss << (report.valid ? "PASS" : "FAIL") << " " << sanitize_log_text(report.path.string())
        << '\n';
    oss << "  file_size: " << report.file_size << " B\n";
    oss << "  arch: "
        << (report.arch_name.empty() ? std::string("unknown") : sanitize_log_text(report.arch_name))
        << " (" << report.arch_id << ")\n";
    oss << "  mode: " << (report.quick ? "quick" : "full") << '\n';
    oss << "  header_crc32c: " << std::format("0x{:08x}", report.header_crc32c) << '\n';
    oss << "  header_sha256: " << sanitize_log_text(report.header_sha256_hex) << '\n';
    oss << "  sections: " << report.section_count << ", tensors: " << report.tensor_count << '\n';

    for (const VerifySectionReport& sec : report.sections) {
        const char* sha_status = "FAILED";
        if (report.quick) {
            sha_status = "skipped";
        } else if (sec.sha256_verified) {
            sha_status = "ok";
        }
        oss << "  - " << sanitize_log_text(sec.name) << ": offset=" << sec.offset
            << " size=" << sec.size << " stored=" << sec.stored_size << " align=" << sec.alignment
            << " sha256=" << sha_status << '\n';
    }

    if (!report.errors.empty()) {
        oss << "Errors:\n";
        for (const std::string& err : report.errors) {
            oss << "  * " << sanitize_log_text(err) << '\n';
        }
    }
    return oss.str();
}

} // namespace warp
