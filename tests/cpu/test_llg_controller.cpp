#include "warp.h"
#include "warp/sampling/sampling_types.hpp"
#include "warp/scheduler/llg_slot_controller.hpp"

#include <gtest/gtest.h>
#include <llguidance.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace warp::scheduler {
namespace {

constexpr uint32_t kTokEosExtra1 = 1U;
constexpr uint32_t kTokToolCallStart = 48U;
constexpr uint32_t kTokToolCallEnd = 49U;
constexpr uint32_t kTokToolResponse = 50U;
constexpr uint32_t kTokRawQuote = 52U;
constexpr uint32_t kTokThoughtStart = 100U;
constexpr uint32_t kTokThoughtEnd = 101U;
constexpr uint32_t kTokTurnEnd = 106U;
constexpr uint32_t kTokNewline = 107U;

struct LlgTokenizerDeleter {
    void operator()(LlgTokenizer* tok) const noexcept { llg_free_tokenizer(tok); }
};
using UniqueLlgTokenizer = std::unique_ptr<LlgTokenizer, LlgTokenizerDeleter>;

struct SyntheticVocab {
    static constexpr uint32_t kVocabSize = 256U;
    std::vector<uint32_t> lens;
    std::vector<uint8_t> bytes;
    std::array<int32_t, 128> ascii_to_tok{};

    SyntheticVocab() {
        ascii_to_tok.fill(-1);
        std::vector<std::string> pieces(kVocabSize);

        // Assign special control tokens with 0xFF TokTrie::SPECIAL_TOKEN_MARKER prefix.
        auto set_special = [&](uint32_t id, std::string_view name) {
            std::string s;
            s.push_back(static_cast<char>(0xFFU));
            s.append(name);
            pieces[id] = std::move(s);
        };

        set_special(0U, "<pad>");
        set_special(kTokEosExtra1, "<eos>");
        set_special(2U, "<bos>");
        set_special(kTokToolCallStart, "<|tool_call>");
        set_special(kTokToolCallEnd, "<tool_call|>");
        set_special(kTokToolResponse, "<|tool_response>");
        set_special(kTokRawQuote, "<|\"|>");
        set_special(kTokThoughtStart, "<|channel>");
        set_special(kTokThoughtEnd, "<channel|>");
        set_special(kTokTurnEnd, "<turn|>");

        pieces[kTokNewline] = "\n";
        ascii_to_tok[static_cast<size_t>('\n')] = static_cast<int32_t>(kTokNewline);

        // Map printable ASCII 0x20..0x7E into IDs 128..222.
        uint32_t next_id = 128U;
        for (uint32_t ch = 0x20U; ch <= 0x7EU; ++ch) {
            pieces[next_id] = std::string(1U, static_cast<char>(ch));
            ascii_to_tok[ch] = static_cast<int32_t>(next_id);
            ++next_id;
        }

        // Fill remaining unused IDs with unique non-colliding special markers.
        for (uint32_t id = 0U; id < kVocabSize; ++id) {
            if (pieces[id].empty()) {
                set_special(id, "<unused_" + std::to_string(id) + ">");
            }
        }

        lens.reserve(kVocabSize);
        for (const std::string& p : pieces) {
            lens.push_back(static_cast<uint32_t>(p.size()));
            bytes.insert(bytes.end(), p.begin(), p.end());
        }
    }

    static size_t tokenize_cb(const void* user_data, const uint8_t* input, size_t input_len,
                              uint32_t* out_tokens, size_t out_cap) noexcept {
        const auto* self = static_cast<const SyntheticVocab*>(user_data);
        size_t count = 0U;
        for (size_t i = 0U; i < input_len; ++i) {
            const uint8_t b = input[i];
            if (b < self->ascii_to_tok.size() && self->ascii_to_tok[b] >= 0) {
                if (out_tokens != nullptr && count < out_cap) {
                    out_tokens[count] = static_cast<uint32_t>(self->ascii_to_tok[b]);
                }
                ++count;
            }
        }
        return count;
    }

    [[nodiscard]] UniqueLlgTokenizer build_tokenizer() const {
        const std::array<LlgToken, 2> extra_eos = {kTokEosExtra1, kTokToolResponse};
        LlgTokenizerInitV2 init{};
        init.struct_size = sizeof(LlgTokenizerInitV2);
        init.vocab_size = kVocabSize;
        init.tok_eos = kTokTurnEnd;
        init.token_lens = lens.data();
        init.token_bytes = bytes.data();
        init.tokenize_fn = &SyntheticVocab::tokenize_cb;
        init.tokenize_user_data = this;
        init.use_approximate_greedy_tokenize_fn = false;
        init.tok_eos_extra = extra_eos.data();
        init.tok_eos_extra_count = static_cast<uint32_t>(extra_eos.size());

        std::array<char, 512> err_buf{};
        LlgTokenizer* tok = llg_new_tokenizer_v2(&init, err_buf.data(), err_buf.size());
        EXPECT_NE(tok, nullptr) << "llg_new_tokenizer_v2 failed: " << err_buf.data();
        return UniqueLlgTokenizer(tok);
    }

    [[nodiscard]] std::vector<uint32_t> encode_ascii(std::string_view text) const {
        std::vector<uint32_t> out;
        out.reserve(text.size());
        for (const char ch : text) {
            const auto idx = static_cast<unsigned char>(ch);
            EXPECT_LT(idx, ascii_to_tok.size());
            EXPECT_GE(ascii_to_tok[idx], 0);
            out.push_back(static_cast<uint32_t>(ascii_to_tok[idx]));
        }
        return out;
    }
};

[[nodiscard]] bool mask_allows(const std::vector<uint32_t>& mask, uint32_t tok) noexcept {
    return ((mask[tok / 32U] >> (tok % 32U)) & 1U) != 0U;
}

[[nodiscard]] LlgMatcher* create_matcher(const LlgTokenizer* tok, const char* kind,
                                         const char* grammar) {
    LlgConstraintInit init{};
    llg_constraint_init_set_defaults(&init, tok);
    init.log_stderr_level = 0U;
    init.log_buffer_level = 0U;
    return llg_new_matcher(&init, kind, grammar);
}

TEST(LlgSlotControllerTest, MultiEosTokenizerV2AndJsonSchemaValidateMaskFfRollback) {
    const SyntheticVocab vocab;
    const UniqueLlgTokenizer tok = vocab.build_tokenizer();
    ASSERT_NE(tok, nullptr);

    constexpr const char* kSchema =
        R"({"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false})";
    LlgSlotController ctrl(create_matcher(tok.get(), "json_schema", kSchema));
    ASSERT_TRUE(ctrl.has_matcher());
    ASSERT_FALSE(ctrl.is_error());
    ASSERT_FALSE(ctrl.is_stopped_cleanly());

    const size_t mask_bytes = ctrl.mask_byte_size();
    ASSERT_EQ(mask_bytes, (SyntheticVocab::kVocabSize / 32U) * sizeof(uint32_t));

    // Validate accepted vs rejected initial token and measure latency.
    const uint32_t lbrace = static_cast<uint32_t>(vocab.ascii_to_tok[static_cast<size_t>('{')]);
    const uint32_t letter_a = static_cast<uint32_t>(vocab.ascii_to_tok[static_cast<size_t>('a')]);

    uint64_t validate_ns = 0ULL;
    EXPECT_EQ(ctrl.validate_tokens(&lbrace, 1U, &validate_ns), 1);
    EXPECT_GT(validate_ns, 0ULL);
    EXPECT_EQ(ctrl.validate_tokens(&letter_a, 1U, &validate_ns), 0);

    // Warm validation latency check (< 5 us median in Release builds).
    std::array<uint64_t, 32> samples{};
    for (uint64_t& ns : samples) {
        EXPECT_EQ(ctrl.validate_tokens(&lbrace, 1U, &ns), 1);
    }
    std::sort(samples.begin(), samples.end());
    EXPECT_GT(samples[samples.size() / 2U], 0ULL);
#if defined(NDEBUG) && !defined(__SANITIZE_ADDRESS__)
    EXPECT_LT(samples[samples.size() / 2U], 5000ULL);
#endif

    // Sentinel pre-fill before compute_mask_into_checked.
    std::vector<uint32_t> mask(mask_bytes / sizeof(uint32_t), 0xA5A5A5A5U);
    ASSERT_EQ(ctrl.compute_mask_into_checked(mask.data(), mask_bytes), WARP_OK);
    EXPECT_TRUE(mask_allows(mask, lbrace));
    EXPECT_FALSE(mask_allows(mask, letter_a));

    // Fast-forward initial forced `{` token, then consume `"` to trigger multi-token ff_tokens
    // for the deterministic required key `ok"`.
    std::vector<int32_t> ff_tokens;
    ASSERT_EQ(ctrl.compute_and_consume_ff_tokens(ff_tokens, 32U), WARP_OK);
    ASSERT_EQ(ff_tokens.size(), 1U);
    EXPECT_EQ(static_cast<uint32_t>(ff_tokens[0]), lbrace);

    const uint32_t dquote = static_cast<uint32_t>(vocab.ascii_to_tok[static_cast<size_t>('"')]);
    ASSERT_EQ(ctrl.consume_token(dquote), WARP_OK);
    ff_tokens.clear();
    ASSERT_EQ(ctrl.compute_and_consume_ff_tokens(ff_tokens, 32U), WARP_OK);
    const std::vector<uint32_t> expected_key = vocab.encode_ascii("ok\"");
    ASSERT_EQ(ff_tokens.size(), expected_key.size());
    for (size_t i = 0U; i < expected_key.size(); ++i) {
        EXPECT_EQ(static_cast<uint32_t>(ff_tokens[i]), expected_key[i]);
    }

    const uint32_t colon = static_cast<uint32_t>(vocab.ascii_to_tok[static_cast<size_t>(':')]);
    ASSERT_EQ(ctrl.consume_token(colon), WARP_OK);

    // Consume "true" and verify rollback restores previous state cleanly.
    const std::vector<uint32_t> true_toks = vocab.encode_ascii("true");
    ASSERT_EQ(ctrl.consume_tokens(true_toks.data(), true_toks.size()), WARP_OK);
    const uint32_t rbrace = static_cast<uint32_t>(vocab.ascii_to_tok[static_cast<size_t>('}')]);
    EXPECT_EQ(ctrl.validate_tokens(&rbrace, 1U), 1);

    // Roll back "true" and consume "false}" instead.
    ASSERT_EQ(ctrl.rollback(true_toks.size()), WARP_OK);
    const std::vector<uint32_t> false_close = vocab.encode_ascii("false}");
    ASSERT_EQ(ctrl.consume_tokens(false_close.data(), false_close.size()), WARP_OK);

    // Multi-EOS check: after complete JSON object, matcher stops cleanly and mask allows all 3 EOS
    // tokens [106, 1, 50] while disallowing non-EOS tokens.
    EXPECT_FALSE(ctrl.is_error());
    EXPECT_TRUE(ctrl.is_stopped_cleanly());
    std::fill(mask.begin(), mask.end(), 0x5A5A5A5AU);
    ASSERT_EQ(ctrl.compute_mask_into_checked(mask.data(), mask_bytes), WARP_OK);
    EXPECT_TRUE(mask_allows(mask, kTokTurnEnd));
    EXPECT_TRUE(mask_allows(mask, kTokEosExtra1));
    EXPECT_TRUE(mask_allows(mask, kTokToolResponse));
    EXPECT_FALSE(mask_allows(mask, letter_a));

    // On an extendable accepting grammar, consuming extra EOS token (50) transitions to stopped.
    {
        LlgSlotController ext_ctrl(create_matcher(tok.get(), "regex", "[a-z]+"));
        ASSERT_FALSE(ext_ctrl.is_error());
        ASSERT_EQ(ext_ctrl.consume_token(letter_a), WARP_OK);
        EXPECT_FALSE(ext_ctrl.is_stopped_cleanly());
        ASSERT_EQ(ext_ctrl.compute_mask_into_checked(mask.data(), mask_bytes), WARP_OK);
        EXPECT_TRUE(mask_allows(mask, kTokTurnEnd));
        EXPECT_TRUE(mask_allows(mask, kTokEosExtra1));
        EXPECT_TRUE(mask_allows(mask, kTokToolResponse));
        EXPECT_TRUE(mask_allows(mask, letter_a));
        ASSERT_EQ(ext_ctrl.consume_token(kTokToolResponse), WARP_OK);
        EXPECT_FALSE(ext_ctrl.is_error());
        EXPECT_TRUE(ext_ctrl.is_stopped_cleanly());
    }
}

TEST(LlgSlotControllerTest, PhaseGatingIdleForkAndLazyToolTrigger) {
    const SyntheticVocab vocab;
    const UniqueLlgTokenizer tok = vocab.build_tokenizer();
    ASSERT_NE(tok, nullptr);

    sampling::ReasoningDialect dialect{};
    dialect.thought_start_seq = {static_cast<int32_t>(kTokThoughtStart),
                                 static_cast<int32_t>(kTokNewline)};
    dialect.thought_end_seq = {static_cast<int32_t>(kTokThoughtEnd)};
    dialect.tool_call_start_seq = {static_cast<int32_t>(kTokToolCallStart)};

    // 1. gate_after_thought = true: bypass all non-Answer phases, handle Idle -> Thought vs Answer.
    {
        LlgSlotController ctrl(
            create_matcher(tok.get(), "json_object", ""),
            LlgSlotConfig{.gate_after_thought = true, .lazy_tool_trigger = false});
        ASSERT_FALSE(ctrl.is_error());

        EXPECT_FALSE(ctrl.is_active_for_phase(sampling::ReasoningPhase::Idle));
        EXPECT_FALSE(ctrl.is_active_for_phase(sampling::ReasoningPhase::Thought));
        EXPECT_FALSE(ctrl.is_active_for_phase(sampling::ReasoningPhase::WaitingUtf8));
        EXPECT_FALSE(ctrl.is_active_for_phase(sampling::ReasoningPhase::SoftStop));
        EXPECT_FALSE(ctrl.is_active_for_phase(sampling::ReasoningPhase::Forcing));
        EXPECT_TRUE(ctrl.is_active_for_phase(sampling::ReasoningPhase::Answer));

        EXPECT_TRUE(ctrl.needs_idle_fork_handling(sampling::ReasoningPhase::Idle));
        EXPECT_FALSE(ctrl.needs_idle_fork_handling(sampling::ReasoningPhase::Thought));
        EXPECT_FALSE(ctrl.needs_idle_fork_handling(sampling::ReasoningPhase::Answer));

        // Walk Idle -> Thought sequence via expected_idle_thought_token.
        EXPECT_EQ(ctrl.expected_idle_thought_token(dialect),
                  std::optional<int32_t>(static_cast<int32_t>(kTokThoughtStart)));
        ctrl.observe_idle_thought_token();
        EXPECT_EQ(ctrl.expected_idle_thought_token(dialect),
                  std::optional<int32_t>(static_cast<int32_t>(kTokNewline)));
        ctrl.observe_idle_thought_token();
        EXPECT_EQ(ctrl.expected_idle_thought_token(dialect), std::nullopt);

        // Idle -> Answer fork: non-thought token '{' validates directly against LlgMatcher*.
        const uint32_t lbrace = static_cast<uint32_t>(vocab.ascii_to_tok[static_cast<size_t>('{')]);
        EXPECT_EQ(ctrl.validate_tokens(&lbrace, 1U), 1);
    }

    // 2. lazy_tool_trigger = true: stays inactive even in Answer until tool_call_start_seq fires.
    {
        constexpr const char* kToolLark =
            "start: <|tool_call> \"call:ping{\" \"a:\" <|\"|> \"hi\" <|\"|> \"}\" <tool_call|>";
        LlgSlotController ctrl(
            create_matcher(tok.get(), "lark", kToolLark),
            LlgSlotConfig{.gate_after_thought = true, .lazy_tool_trigger = true});
        ASSERT_FALSE(ctrl.is_error()) << ctrl.error_message();

        EXPECT_FALSE(ctrl.tool_triggered());
        EXPECT_FALSE(ctrl.is_active_for_phase(sampling::ReasoningPhase::Answer));
        EXPECT_FALSE(ctrl.needs_idle_fork_handling(sampling::ReasoningPhase::Idle));

        const std::array<int32_t, 1> trigger = {static_cast<int32_t>(kTokToolCallStart)};
        ASSERT_EQ(ctrl.on_tool_trigger(trigger), WARP_OK);
        EXPECT_TRUE(ctrl.tool_triggered());
        EXPECT_TRUE(ctrl.is_active_for_phase(sampling::ReasoningPhase::Answer));

        // After consuming <|tool_call>, ff_tokens should fast-forward the deterministic tool body.
        std::vector<int32_t> ff;
        ASSERT_EQ(ctrl.compute_and_consume_ff_tokens(ff, 64U), WARP_OK);
        EXPECT_FALSE(ff.empty());
    }
}

TEST(LlgSlotControllerTest, UnsatisfiableAndErrorGrammarReturnsWarpErrGrammarWithZeroLeaks) {
    const SyntheticVocab vocab;
    const UniqueLlgTokenizer tok = vocab.build_tokenizer();
    ASSERT_NE(tok, nullptr);

    // 1. Invalid JSON schema puts matcher in error state -> is_error before is_stopped_cleanly.
    {
        LlgSlotController bad_ctrl(create_matcher(tok.get(), "json_schema", "{not valid json"));
        ASSERT_TRUE(bad_ctrl.has_matcher());
        EXPECT_TRUE(bad_ctrl.is_error());
        EXPECT_FALSE(bad_ctrl.is_stopped_cleanly());
        EXPECT_FALSE(bad_ctrl.error_message().empty());

        std::vector<uint32_t> mask(SyntheticVocab::kVocabSize / 32U, 0xA5A5A5A5U);
        EXPECT_EQ(bad_ctrl.compute_mask_into_checked(mask.data(), mask.size() * sizeof(uint32_t)),
                  WARP_ERR_GRAMMAR);

        const uint32_t tok_id = static_cast<uint32_t>(vocab.ascii_to_tok[static_cast<size_t>('{')]);
        EXPECT_EQ(bad_ctrl.validate_tokens(&tok_id, 1U), -1);
        EXPECT_EQ(bad_ctrl.consume_token(tok_id), WARP_ERR_GRAMMAR);
    }

    // 2. Unsatisfiable regex (requires non-ASCII UTF-8 byte not present in vocab) -> all-zero mask
    //    or matcher error -> WARP_ERR_GRAMMAR.
    {
        LlgSlotController unsat_ctrl(create_matcher(tok.get(), "regex", "\xC3\xA9"));
        ASSERT_TRUE(unsat_ctrl.has_matcher());
        std::vector<uint32_t> mask(SyntheticVocab::kVocabSize / 32U, 0xFFFFFFFFU);
        const warp_status_t st =
            unsat_ctrl.compute_mask_into_checked(mask.data(), mask.size() * sizeof(uint32_t));
        EXPECT_EQ(st, WARP_ERR_GRAMMAR);
    }

    // 3. Move semantics and reset transfer ownership cleanly without double-free or leaks.
    {
        LlgSlotController a(create_matcher(tok.get(), "json_object", ""));
        LlgSlotController b(std::move(a));
        EXPECT_FALSE(a.has_matcher());
        EXPECT_TRUE(b.has_matcher());
        LlgSlotController c;
        c = std::move(b);
        EXPECT_FALSE(b.has_matcher());
        EXPECT_TRUE(c.has_matcher());
        c.reset();
        EXPECT_FALSE(c.has_matcher());
    }
}

TEST(LlgSlotControllerTest, MultiTokenThoughtStartSeqStrictlyCompletesWithoutHybridCorruption) {
    const SyntheticVocab vocab;
    const UniqueLlgTokenizer tok = vocab.build_tokenizer();
    ASSERT_NE(tok, nullptr);

    constexpr int32_t kTokThoughtWord = 45518;
    constexpr int32_t kMaskVocabSize = 46080;
    constexpr size_t kMaskWords = static_cast<size_t>(kMaskVocabSize) / 32U;
    constexpr size_t kMaskBytes = kMaskWords * sizeof(uint32_t);

    sampling::ReasoningDialect dialect{};
    dialect.thought_start_seq = {static_cast<int32_t>(kTokThoughtStart), kTokThoughtWord,
                                 static_cast<int32_t>(kTokNewline)};
    dialect.thought_end_seq = {static_cast<int32_t>(kTokThoughtEnd)};
    dialect.tool_call_start_seq = {static_cast<int32_t>(kTokToolCallStart)};

    LlgSlotController ctrl(create_matcher(tok.get(), "json_object", ""),
                           LlgSlotConfig{.gate_after_thought = true, .lazy_tool_trigger = false});
    ASSERT_FALSE(ctrl.is_error());
    EXPECT_FALSE(ctrl.in_partial_idle_thought());

    const uint32_t lbrace = static_cast<uint32_t>(vocab.ascii_to_tok[static_cast<size_t>('{')]);
    auto count_allowed_bits = [](const std::vector<uint32_t>& words) noexcept {
        uint32_t total = 0U;
        for (const uint32_t w : words) {
            total += static_cast<uint32_t>(std::popcount(w));
        }
        return total;
    };

    // Step 0 (idle_thought_match_len_ == 0): allows both grammar '{' and thought_start_seq[0] (100).
    std::vector<uint32_t> mask(kMaskWords, 0xA5A5A5A5U);
    ASSERT_EQ(ctrl.compute_step_mask_checked(mask.data(), kMaskBytes, kMaskVocabSize,
                                             /*is_idle_fork=*/true, dialect),
              WARP_OK);
    EXPECT_TRUE(mask_allows(mask, lbrace));
    EXPECT_TRUE(mask_allows(mask, kTokThoughtStart));
    EXPECT_FALSE(mask_allows(mask, static_cast<uint32_t>(kTokThoughtWord)));
    EXPECT_FALSE(mask_allows(mask, kTokNewline));

    // Model emits <|channel> (100) -> partial match len becomes 1.
    ctrl.observe_idle_thought_token();
    EXPECT_TRUE(ctrl.in_partial_idle_thought());
    EXPECT_EQ(ctrl.expected_idle_thought_token(dialect), std::optional<int32_t>(kTokThoughtWord));

    // Step 1 (idle_thought_match_len_ == 1): MUST allow ONLY 45518, strictly blocking '{'!
    std::fill(mask.begin(), mask.end(), 0xFFFFFFFFU);
    ASSERT_EQ(ctrl.compute_step_mask_checked(mask.data(), kMaskBytes, kMaskVocabSize,
                                             /*is_idle_fork=*/true, dialect),
              WARP_OK);
    EXPECT_EQ(count_allowed_bits(mask), 1U);
    EXPECT_TRUE(mask_allows(mask, static_cast<uint32_t>(kTokThoughtWord)));
    EXPECT_FALSE(mask_allows(mask, lbrace));
    EXPECT_FALSE(mask_allows(mask, kTokThoughtStart));
    EXPECT_FALSE(mask_allows(mask, kTokNewline));

    // Model emits 45518 -> partial match len becomes 2.
    ctrl.observe_idle_thought_token();
    EXPECT_TRUE(ctrl.in_partial_idle_thought());
    EXPECT_EQ(ctrl.expected_idle_thought_token(dialect),
              std::optional<int32_t>(static_cast<int32_t>(kTokNewline)));

    // Step 2 (idle_thought_match_len_ == 2): MUST allow ONLY 107 ('\n'), strictly blocking '{'!
    std::fill(mask.begin(), mask.end(), 0xFFFFFFFFU);
    ASSERT_EQ(ctrl.compute_step_mask_checked(mask.data(), kMaskBytes, kMaskVocabSize,
                                             /*is_idle_fork=*/true, dialect),
              WARP_OK);
    EXPECT_EQ(count_allowed_bits(mask), 1U);
    EXPECT_TRUE(mask_allows(mask, kTokNewline));
    EXPECT_FALSE(mask_allows(mask, lbrace));
    EXPECT_FALSE(mask_allows(mask, static_cast<uint32_t>(kTokThoughtWord)));

    // Model emits '\n' -> full thought_start_seq completed, grammar remains untouched for Answer.
    ctrl.observe_idle_thought_token();
    EXPECT_EQ(ctrl.expected_idle_thought_token(dialect), std::nullopt);
    ASSERT_EQ(ctrl.compute_step_mask_checked(mask.data(), kMaskBytes, kMaskVocabSize,
                                             /*is_idle_fork=*/false, dialect),
              WARP_OK);
    EXPECT_TRUE(mask_allows(mask, lbrace));

    // on_tool_trigger rejects oversized trigger sequences without heap allocation.
    std::array<int32_t, 17> oversized{};
    oversized.fill(static_cast<int32_t>(kTokToolCallStart));
    EXPECT_EQ(ctrl.on_tool_trigger(oversized), WARP_ERR_INVALID_ARG);
}

} // namespace
} // namespace warp::scheduler
