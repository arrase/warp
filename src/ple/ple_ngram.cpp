#include "warp/ple/ple_host.hpp"

#include "warp/checked_math.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace warp::ple {
namespace {

[[nodiscard]] uint64_t isqrt_u64(uint64_t value) noexcept {
    if (value < 2ULL) {
        return value;
    }
    auto root = static_cast<uint64_t>(std::sqrt(static_cast<double>(value)));
    while ((root + 1ULL) <= (value / (root + 1ULL))) {
        ++root;
    }
    while (root > (value / root)) {
        --root;
    }
    return root;
}

[[nodiscard]] bool is_prime_u64(uint64_t value) noexcept {
    if (value < 2ULL) {
        return false;
    }
    if ((value % 2ULL) == 0ULL) {
        return value == 2ULL;
    }
    const uint64_t limit = isqrt_u64(value);
    for (uint64_t divisor = 3ULL; divisor <= limit; divisor += 2ULL) {
        if ((value % divisor) == 0ULL) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] uint64_t next_prime_after(uint64_t start) noexcept {
    uint64_t candidate = start + 1ULL;
    while (!is_prime_u64(candidate)) {
        ++candidate;
    }
    return candidate;
}

// Floored modulo matching PyTorch torch.remainder for positive modulus.
[[nodiscard]] uint64_t signed_floor_mod(int64_t value, uint64_t modulus) noexcept {
    if (value >= 0LL) {
        return static_cast<uint64_t>(value) % modulus;
    }
    const auto mod_i64 = static_cast<int64_t>(modulus);
    const int64_t rem = value % mod_i64;
    return static_cast<uint64_t>(rem == 0LL ? 0LL : (rem + mod_i64));
}

} // namespace

warp_status_t PleNGramHasher::compute_tables(const PleConfig& cfg, PleNGramTables& out) {
    out = PleNGramTables{};
    if (validate_ple_config(cfg) != WARP_OK) {
        return WARP_ERR_INVALID_ARG;
    }

    const uint32_t ngram_heads = ple_ngram_heads(cfg);
    out.layer_multipliers.resize(cfg.ngram_size);
    out.head_vocab_sizes.resize(ngram_heads);
    out.head_offsets.resize(ngram_heads);

    const uint64_t max_long = (uint64_t{1ULL} << 63U) - 1ULL;
    const uint64_t multiplier_max = max_long / static_cast<uint64_t>(cfg.vocab_size);
    const uint64_t half_bound = std::max<uint64_t>(1ULL, multiplier_max / 2ULL);
    const uint64_t base_seed =
        cfg.seed + (kPleLayerSeedPrime * static_cast<uint64_t>(cfg.ple_layer_index));
    for (uint32_t idx = 0U; idx < cfg.ngram_size; ++idx) {
        const uint64_t val = base_seed + (kPleSplitMixGamma * static_cast<uint64_t>(idx + 1U));
        out.layer_multipliers[idx] = (2ULL * (splitmix64(val) % half_bound)) + 1ULL;
    }

    uint64_t prime = cfg.ngram_vocab_size_base - 1ULL;
    const uint64_t skip_heads =
        static_cast<uint64_t>(cfg.ple_layer_index) * static_cast<uint64_t>(ngram_heads);
    for (uint64_t skip = 0ULL; skip < skip_heads; ++skip) {
        prime = next_prime_after(prime);
    }

    uint64_t total_vocab = 0ULL;
    for (uint32_t h = 0U; h < ngram_heads; ++h) {
        prime = next_prime_after(prime);
        out.head_vocab_sizes[h] = prime;
        out.head_offsets[h] = total_vocab;
        if (!checked_add(total_vocab, prime, total_vocab)) {
            out = PleNGramTables{};
            return WARP_ERR_INVALID_ARG;
        }
    }

    const uint64_t div = cfg.make_ngram_vocab_size_divisible_by;
    const uint64_t rem = total_vocab % div;
    uint64_t padded_vocab = total_vocab;
    if (rem != 0ULL && !checked_add(total_vocab, div - rem, padded_vocab)) {
        out = PleNGramTables{};
        return WARP_ERR_INVALID_ARG;
    }

    out.total_vocab_size = total_vocab;
    out.padded_vocab_size = padded_vocab;
    return WARP_OK;
}

warp_status_t PleNGramHasher::init(const PleConfig& cfg, const PleNGramTables* expected_tables) {
    initialized_ = false;
    num_heads_ = 0U;

    PleNGramTables computed{};
    if (const warp_status_t st = compute_tables(cfg, computed); st != WARP_OK) {
        return st;
    }
    if (cfg.row_count > 0ULL && computed.padded_vocab_size > cfg.row_count) {
        return WARP_ERR_INVALID_ARG;
    }

    if (expected_tables != nullptr) {
        if (expected_tables->layer_multipliers != computed.layer_multipliers ||
            expected_tables->head_vocab_sizes != computed.head_vocab_sizes ||
            expected_tables->head_offsets != computed.head_offsets) {
            return WARP_ERR_FORMAT;
        }
        if (expected_tables->padded_vocab_size != 0ULL &&
            expected_tables->padded_vocab_size != computed.padded_vocab_size) {
            return WARP_ERR_FORMAT;
        }
    }

    cfg_ = cfg;
    tables_ = std::move(computed);
    num_heads_ = ple_ngram_heads(cfg);
    initialized_ = true;
    return WARP_OK;
}

warp_status_t PleNGramHasher::hash_tokens(const int64_t* tokens, size_t count,
                                          const PleNGramSlotState& state, uint64_t* out_row_ids,
                                          PleNGramSlotState* out_next_state) const noexcept {
    if (!initialized_) {
        return WARP_ERR_INVALID_HANDLE;
    }
    if (count == 0U) {
        if (out_next_state != nullptr) {
            *out_next_state = state;
        }
        return WARP_OK;
    }
    if (tokens == nullptr || out_row_ids == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }

    const int64_t eos = cfg_.eos_token_id;
    const uint32_t heads_per_ngram = cfg_.heads_per_ngram;
    const uint32_t ngram_size = cfg_.ngram_size;
    const uint64_t mult0 = tables_.layer_multipliers[0U];
    const uint64_t mult1 = tables_.layer_multipliers[1U];
    const uint64_t mult2 = (ngram_size == 3U) ? tables_.layer_multipliers[2U] : 0ULL;
    const uint64_t* const vocab_sizes = tables_.head_vocab_sizes.data();
    const uint64_t* const offsets = tables_.head_offsets.data();

    int64_t p0 = state.prev_tokens[0U];
    int64_t p1 = state.prev_tokens[1U];

    for (size_t i = 0U; i < count; ++i) {
        const int64_t s0 = tokens[i];
        const int64_t s1 = p1;
        const int64_t s2 = (p1 == eos) ? eos : p0;

        const uint64_t term0 = static_cast<uint64_t>(s0) * mult0;
        const uint64_t term1 = static_cast<uint64_t>(s1) * mult1;
        const uint64_t mixed2 = term0 ^ term1;

        uint64_t* const dst = out_row_ids + (i * static_cast<size_t>(num_heads_));
        for (uint32_t h = 0U; h < heads_per_ngram; ++h) {
            dst[h] = signed_floor_mod(static_cast<int64_t>(mixed2), vocab_sizes[h]) + offsets[h];
        }

        if (ngram_size == 3U) {
            const uint64_t mixed3 = mixed2 ^ (static_cast<uint64_t>(s2) * mult2);
            for (uint32_t h = heads_per_ngram; h < num_heads_; ++h) {
                dst[h] =
                    signed_floor_mod(static_cast<int64_t>(mixed3), vocab_sizes[h]) + offsets[h];
            }
        }

        p0 = p1;
        p1 = s0;
    }

    if (out_next_state != nullptr) {
        out_next_state->prev_tokens[0U] = p0;
        out_next_state->prev_tokens[1U] = p1;
    }
    return WARP_OK;
}

warp_status_t PleNGramHasher::hash_verify_window(const int64_t* draft_tokens, size_t nt,
                                                 const PleNGramSlotState& committed_state,
                                                 uint64_t* out_row_ids) const noexcept {
    if (!initialized_) {
        return WARP_ERR_INVALID_HANDLE;
    }
    if (nt == 0U || nt > kPleMaxSpecWindow) {
        return WARP_ERR_INVALID_ARG;
    }
    return hash_tokens(draft_tokens, nt, committed_state, out_row_ids, nullptr);
}

warp_status_t PleNGramHasher::commit_tokens(const int64_t* verified_tokens, size_t accepted_count,
                                            PleNGramSlotState& state) const noexcept {
    if (!initialized_) {
        return WARP_ERR_INVALID_HANDLE;
    }
    if (accepted_count == 0U) {
        return WARP_OK;
    }
    if (verified_tokens == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    if (accepted_count == 1U) {
        state.prev_tokens[0U] = state.prev_tokens[1U];
        state.prev_tokens[1U] = verified_tokens[0U];
    } else {
        state.prev_tokens[0U] = verified_tokens[accepted_count - 2U];
        state.prev_tokens[1U] = verified_tokens[accepted_count - 1U];
    }
    return WARP_OK;
}

warp_status_t PleNGramSlotTracker::hash_verify_window(const PleNGramHasher& hasher,
                                                      std::span<const int64_t> draft_tokens,
                                                      std::span<uint64_t> out_row_ids) noexcept {
    if (!hasher.initialized()) {
        return WARP_ERR_INVALID_HANDLE;
    }
    if (draft_tokens.empty() || draft_tokens.size() > kPleMaxSpecWindow) {
        return WARP_ERR_INVALID_ARG;
    }
    if (const size_t required = draft_tokens.size() * static_cast<size_t>(hasher.num_heads());
        out_row_ids.size() < required) {
        return WARP_ERR_INVALID_ARG;
    }
    if (const warp_status_t st = hasher.hash_verify_window(draft_tokens.data(), draft_tokens.size(),
                                                           committed_, out_row_ids.data());
        st != WARP_OK) {
        return st;
    }
    for (size_t i = 0U; i < draft_tokens.size(); ++i) {
        pending_tokens_[i] = draft_tokens[i];
    }
    pending_count_ = draft_tokens.size();
    return WARP_OK;
}

warp_status_t PleNGramSlotTracker::commit_tokens(size_t accepted_count) noexcept {
    if (accepted_count > pending_count_) {
        return WARP_ERR_INVALID_ARG;
    }
    if (accepted_count == 1U) {
        committed_.prev_tokens[0U] = committed_.prev_tokens[1U];
        committed_.prev_tokens[1U] = pending_tokens_[0U];
    } else if (accepted_count >= 2U) {
        committed_.prev_tokens[0U] = pending_tokens_[accepted_count - 2U];
        committed_.prev_tokens[1U] = pending_tokens_[accepted_count - 1U];
    }
    pending_count_ = 0U;
    return WARP_OK;
}

} // namespace warp::ple
