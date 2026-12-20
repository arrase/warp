#pragma once

#include "warp/result.hpp"
#include "warp/sampling/sampling_types.hpp"
#include "warp/warp_format.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace warp {

// Read-only vocabulary table parsed from a .warp container's `tokenizer` JSON section.
// Provides token-ID decoding (SentencePiece metaspace and <0xHH> byte-fallback), reverse
// lookup by raw piece, and precomputed per-token flags matching warp::sampling::CodeTracker.
class WarpVocabTable {
  public:
    [[nodiscard]] static Result<WarpVocabTable> load_from_warp(const WarpFile& file);
    [[nodiscard]] static Result<WarpVocabTable> parse_tokenizer_json(std::string_view json_text);

    [[nodiscard]] size_t vocab_size() const noexcept { return pieces_.size(); }
    [[nodiscard]] std::string_view raw_piece(int32_t id) const noexcept;
    [[nodiscard]] std::string decode_piece(int32_t id) const;
    [[nodiscard]] std::string decode_tokens(std::span<const int32_t> ids) const;
    [[nodiscard]] std::optional<int32_t> find_token_id(std::string_view piece) const noexcept;
    [[nodiscard]] std::span<const warp::sampling::VocabTokenFlags> token_flags() const noexcept {
        return flags_;
    }

  private:
    std::vector<std::string> pieces_;
    std::vector<warp::sampling::VocabTokenFlags> flags_;
    StringMap<int32_t> piece_to_id_;
};

} // namespace warp
