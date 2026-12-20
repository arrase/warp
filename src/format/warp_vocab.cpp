#include "warp/warp_vocab.hpp"

#include "json_parse.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace warp {

namespace {

using detail::parse_u64;

inline constexpr uint64_t kMaxVocabSize = 4000000ULL;
inline constexpr std::string_view kMetaspace = "\xE2\x96\x81";

[[nodiscard]] int hex_digit_value(char ch) noexcept {
    if (ch >= '0' && ch <= '9') {
        return ch - '0';
    }
    if (ch >= 'A' && ch <= 'F') {
        return 10 + (ch - 'A');
    }
    if (ch >= 'a' && ch <= 'f') {
        return 10 + (ch - 'a');
    }
    return -1;
}

[[nodiscard]] std::optional<char> parse_byte_fallback_token(std::string_view piece) noexcept {
    if (piece.size() != 6U || piece[0] != '<' || piece[1] != '0' || piece[2] != 'x' ||
        piece[5] != '>') {
        return std::nullopt;
    }
    const int hi = hex_digit_value(piece[3]);
    const int lo = hex_digit_value(piece[4]);
    if (hi < 0 || lo < 0) {
        return std::nullopt;
    }
    return static_cast<char>((static_cast<unsigned int>(hi) << 4U) | static_cast<unsigned int>(lo));
}

[[nodiscard]] std::string decode_raw_piece(std::string_view piece) {
    if (const auto raw_byte = parse_byte_fallback_token(piece); raw_byte.has_value()) {
        return std::string(1U, *raw_byte);
    }

    std::string out;
    out.reserve(piece.size());
    size_t pos = 0;
    while (pos < piece.size()) {
        const size_t hit = piece.find(kMetaspace, pos);
        if (hit == std::string_view::npos) {
            out.append(piece.substr(pos));
            break;
        }
        out.append(piece.substr(pos, hit - pos));
        out.push_back(' ');
        pos = hit + kMetaspace.size();
    }
    return out;
}

[[nodiscard]] uint8_t clamp_u8(size_t value) noexcept {
    return static_cast<uint8_t>(std::min<size_t>(value, 255U));
}

[[nodiscard]] bool is_utf8_cont(std::byte byte) noexcept {
    return (byte & std::byte{0xC0U}) == std::byte{0x80U};
}

[[nodiscard]] uint8_t utf8_expected_len(uint8_t lead) noexcept {
    if (lead < 0x80U) {
        return 1U;
    }
    if (lead >= 0xC2U && lead <= 0xDFU) {
        return 2U;
    }
    if (lead >= 0xE0U && lead <= 0xEFU) {
        return 3U;
    }
    if (lead >= 0xF0U && lead <= 0xF4U) {
        return 4U;
    }
    return 0U;
}

[[nodiscard]] uint8_t missing_utf8_tail_bytes(std::string_view bytes) noexcept {
    const std::span<const std::byte> raw = std::as_bytes(std::span<const char>(bytes));
    size_t tail_cont = 0U;
    while (tail_cont < raw.size() && tail_cont < 3U &&
           is_utf8_cont(raw[raw.size() - 1U - tail_cont])) {
        ++tail_cont;
    }
    if (tail_cont >= raw.size()) {
        return 0U;
    }
    const auto lead_byte = std::to_integer<uint8_t>(raw[raw.size() - 1U - tail_cont]);
    const uint8_t expected = utf8_expected_len(lead_byte);
    if (const size_t present = tail_cont + 1U; expected > present) {
        return static_cast<uint8_t>(expected - present);
    }
    return 0U;
}

[[nodiscard]] bool ends_with_sentence_or_newline(std::string_view decoded) noexcept {
    size_t end = decoded.size();
    while (end > 0U && (decoded[end - 1U] == ' ' || decoded[end - 1U] == '\t')) {
        --end;
    }
    if (end == 0U) {
        return false;
    }
    const char ch = decoded[end - 1U];
    return ch == '\n' || ch == '\r' || ch == '.' || ch == '!' || ch == '?';
}

[[nodiscard]] size_t count_internal_fences(std::string_view mid) noexcept {
    size_t fences = 0U;
    size_t run = 0U;
    for (const char ch : mid) {
        if (ch == '`') {
            ++run;
            continue;
        }
        if (run >= 3U) {
            ++fences;
        }
        run = 0U;
    }
    if (run >= 3U) {
        ++fences;
    }
    return fences;
}

void populate_backtick_flags(std::string_view decoded,
                             warp::sampling::VocabTokenFlags& flags) noexcept {
    size_t lead = 0U;
    while (lead < decoded.size() && decoded[lead] == '`') {
        ++lead;
    }
    flags.leading_backticks = clamp_u8(lead);
    if (lead == decoded.size()) {
        flags.is_all_backticks = 1U;
        flags.trailing_backticks = clamp_u8(lead);
        flags.fence_count = (lead >= 3U) ? 1U : 0U;
        return;
    }

    size_t trail = 0U;
    while (trail < decoded.size() && decoded[decoded.size() - 1U - trail] == '`') {
        ++trail;
    }
    flags.trailing_backticks = clamp_u8(trail);
    flags.fence_count =
        clamp_u8(count_internal_fences(decoded.substr(lead, decoded.size() - lead - trail)));
}

[[nodiscard]] warp::sampling::VocabTokenFlags compute_token_flags(std::string_view decoded) {
    warp::sampling::VocabTokenFlags flags{};
    if (decoded.empty()) {
        return flags;
    }

    populate_backtick_flags(decoded, flags);
    flags.ends_sentence_or_newline = ends_with_sentence_or_newline(decoded) ? 1U : 0U;

    const std::span<const std::byte> raw = std::as_bytes(std::span<const char>(decoded));
    size_t lead_cont = 0U;
    while (lead_cont < raw.size() && is_utf8_cont(raw[lead_cont])) {
        ++lead_cont;
    }
    flags.is_utf8_continuation_start = clamp_u8(lead_cont);
    flags.is_all_utf8_continuation = (lead_cont == raw.size()) ? 1U : 0U;
    flags.utf8_incomplete_tail = missing_utf8_tail_bytes(decoded);
    return flags;
}

struct ParsedVocabEntry {
    uint64_t id = 0;
    std::string piece;
};

Result<bool> collect_model_vocab(const nlohmann::json& doc, std::vector<ParsedVocabEntry>& entries,
                                 uint64_t& max_id, bool& has_any) {
    const auto model_it = doc.find("model");
    if (model_it == doc.end() || !model_it->is_object()) {
        return Result<bool>::failure("tokenizer JSON missing 'model' object");
    }
    const auto vocab_it = model_it->find("vocab");
    if (vocab_it == model_it->end()) {
        return Result<bool>::failure("tokenizer JSON missing 'model.vocab'");
    }

    if (vocab_it->is_object()) {
        entries.reserve(entries.size() + vocab_it->size());
        for (const auto& [piece, id_json] : vocab_it->items()) {
            uint64_t id = 0;
            if (!parse_u64(id_json, id) || id >= kMaxVocabSize) {
                return Result<bool>::failure("invalid token id in tokenizer 'model.vocab'");
            }
            max_id = has_any ? std::max(max_id, id) : id;
            has_any = true;
            entries.push_back(ParsedVocabEntry{.id = id, .piece = piece});
        }
        return Result<bool>::success(true);
    }

    if (vocab_it->is_array()) {
        if (vocab_it->size() >= kMaxVocabSize) {
            return Result<bool>::failure("tokenizer 'model.vocab' exceeds maximum supported size");
        }
        entries.reserve(entries.size() + vocab_it->size());
        for (size_t i = 0; i < vocab_it->size(); ++i) {
            const nlohmann::json& item = (*vocab_it)[i];
            if (!item.is_array() || item.empty() || !item[0].is_string()) {
                return Result<bool>::failure("invalid array entry in tokenizer 'model.vocab'");
            }
            const auto id = static_cast<uint64_t>(i);
            max_id = has_any ? std::max(max_id, id) : id;
            has_any = true;
            entries.push_back(ParsedVocabEntry{.id = id, .piece = item[0].get<std::string>()});
        }
        return Result<bool>::success(true);
    }

    return Result<bool>::failure("tokenizer 'model.vocab' must be a JSON object or array");
}

Result<bool> collect_added_tokens(const nlohmann::json& doc, std::vector<ParsedVocabEntry>& entries,
                                  uint64_t& max_id, bool& has_any) {
    const auto added_it = doc.find("added_tokens");
    if (added_it == doc.end() || added_it->is_null()) {
        return Result<bool>::success(true);
    }
    if (!added_it->is_array()) {
        return Result<bool>::failure("tokenizer 'added_tokens' must be a JSON array");
    }

    entries.reserve(entries.size() + added_it->size());
    for (const nlohmann::json& item : *added_it) {
        if (!item.is_object()) {
            return Result<bool>::failure("tokenizer 'added_tokens' entry must be a JSON object");
        }
        const auto id_it = item.find("id");
        const auto content_it = item.find("content");
        if (id_it == item.end() || content_it == item.end() || !content_it->is_string()) {
            return Result<bool>::failure(
                "tokenizer 'added_tokens' entry missing integer 'id' or string 'content'");
        }
        if (const auto spec_it = item.find("special");
            spec_it != item.end() && !spec_it->is_boolean()) {
            return Result<bool>::failure("tokenizer 'added_tokens' 'special' must be a boolean");
        }
        uint64_t id = 0;
        if (!parse_u64(*id_it, id) || id >= kMaxVocabSize) {
            return Result<bool>::failure("invalid token id in tokenizer 'added_tokens'");
        }
        max_id = has_any ? std::max(max_id, id) : id;
        has_any = true;
        entries.push_back(ParsedVocabEntry{.id = id, .piece = content_it->get<std::string>()});
    }
    return Result<bool>::success(true);
}

} // namespace

Result<WarpVocabTable> WarpVocabTable::load_from_warp(const WarpFile& file) {
    auto tok_text = file.read_section_text("tokenizer");
    if (!tok_text.ok()) {
        return Result<WarpVocabTable>::failure(std::move(tok_text.error));
    }
    return parse_tokenizer_json(*tok_text.value);
}

Result<WarpVocabTable> WarpVocabTable::parse_tokenizer_json(std::string_view json_text) {
    const nlohmann::json doc = nlohmann::json::parse(json_text, nullptr, false);
    if (doc.is_discarded() || !doc.is_object()) {
        return Result<WarpVocabTable>::failure("malformed tokenizer JSON");
    }

    std::vector<ParsedVocabEntry> vocab_entries;
    std::vector<ParsedVocabEntry> added_entries;
    uint64_t max_id = 0;
    bool has_any = false;

    if (auto res = collect_model_vocab(doc, vocab_entries, max_id, has_any); !res.ok()) {
        return Result<WarpVocabTable>::failure(std::move(res.error));
    }
    if (auto res = collect_added_tokens(doc, added_entries, max_id, has_any); !res.ok()) {
        return Result<WarpVocabTable>::failure(std::move(res.error));
    }
    if (!has_any) {
        return Result<WarpVocabTable>::failure("tokenizer JSON contains no vocabulary entries");
    }

    const auto count = static_cast<size_t>(max_id + 1ULL);
    WarpVocabTable table;
    table.pieces_.resize(count);
    table.flags_.resize(count);
    std::vector<uint8_t> seen(count, 0U);

    for (ParsedVocabEntry& entry : vocab_entries) {
        const auto idx = static_cast<size_t>(entry.id);
        if (seen[idx] != 0U) {
            return Result<WarpVocabTable>::failure("duplicate token id in tokenizer 'model.vocab'");
        }
        seen[idx] = 1U;
        table.pieces_[idx] = std::move(entry.piece);
    }
    for (ParsedVocabEntry& entry : added_entries) {
        const auto idx = static_cast<size_t>(entry.id);
        if (seen[idx] != 0U) {
            if (table.pieces_[idx] != entry.piece) {
                return Result<WarpVocabTable>::failure(
                    "conflicting token piece for id in tokenizer 'added_tokens'");
            }
            continue;
        }
        seen[idx] = 1U;
        table.pieces_[idx] = std::move(entry.piece);
    }

    table.piece_to_id_.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        const std::string& piece = table.pieces_[i];
        if (!piece.empty()) {
            table.piece_to_id_.try_emplace(piece, static_cast<int32_t>(i));
            const std::string decoded = decode_raw_piece(piece);
            table.flags_[i] = compute_token_flags(decoded);
        }
    }

    return Result<WarpVocabTable>::success(std::move(table));
}

std::string_view WarpVocabTable::raw_piece(int32_t id) const noexcept {
    if (id < 0 || static_cast<size_t>(id) >= pieces_.size()) {
        return {};
    }
    return pieces_[static_cast<size_t>(id)];
}

std::string WarpVocabTable::decode_piece(int32_t id) const {
    const std::string_view piece = raw_piece(id);
    if (piece.empty()) {
        return {};
    }
    return decode_raw_piece(piece);
}

std::string WarpVocabTable::decode_tokens(std::span<const int32_t> ids) const {
    std::string out;
    for (const int32_t id : ids) {
        out.append(decode_piece(id));
    }
    return out;
}

std::optional<int32_t> WarpVocabTable::find_token_id(std::string_view piece) const noexcept {
    const auto it = piece_to_id_.find(piece);
    if (it == piece_to_id_.end()) {
        return std::nullopt;
    }
    return it->second;
}

} // namespace warp
