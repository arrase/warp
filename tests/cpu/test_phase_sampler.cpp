#include "warp.h"
#include "warp/sampling/phase_sampler.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string_view>
#include <vector>

namespace warp::sampling {
namespace {

enum SyntheticToken : int32_t {
    kTokPlain = 0,
    kTokEos = 1,
    kTokStopAlt = 2,
    kTokSuppressA = 3,
    kTokSuppressB = 4,
    kTokThoughtStart = 5,
    kTokThoughtStart2 = 6,
    kTokThoughtEnd = 7,
    kTokToolCallStart = 8,
    kTokNewline = 9,
    kTokPeriod = 10,
    kTokFence3 = 11,
    kTokBt1 = 12,
    kTokBt2 = 13,
    kTokTrailBt1 = 14,
    kTokLeadBt2Cpp = 15,
    kTokDoubleFence = 16,
    kTokUtf8Lead2 = 17, // 0xC3 (needs 1 cont byte)
    kTokUtf8Lead4 = 18, // 0xF0 (needs 3 cont bytes)
    kTokUtf8Cont1 = 19, // 0x9F (1 cont byte)
    kTokUtf8Cont2 = 20, // 0x98 0x80 (2 cont bytes)
    kTokWordA = 21,
    kTokWordB = 22,
    kTokWordC = 23,
    kTokWordD = 24,
    kTokCloseFenceNl = 25,
    kTokFence4 = 26,
    kTokFence6 = 27,
    kTokUtf8ContNl = 28,    // 0x9F '\n' (mixed continuation + ASCII)
    kTokUtf8IllegalC0 = 29, // 0xC0 (overlong invalid lead)
    kTokUtf8IllegalF5 = 30, // 0xF5 (> U+10FFFF invalid lead)
    kVocabSize = 32,
};

std::vector<VocabTokenFlags> make_test_vocab_flags() {
    std::vector<VocabTokenFlags> flags(static_cast<size_t>(kVocabSize));
    flags[kTokPlain] = classify_vocab_token("hello");
    flags[kTokNewline] = classify_vocab_token("\n");
    flags[kTokPeriod] = classify_vocab_token("done. ");
    flags[kTokFence3] = classify_vocab_token("```");
    flags[kTokBt1] = classify_vocab_token("`");
    flags[kTokBt2] = classify_vocab_token("``");
    flags[kTokTrailBt1] = classify_vocab_token("code`");
    flags[kTokLeadBt2Cpp] = classify_vocab_token("``cpp\n");
    flags[kTokDoubleFence] = classify_vocab_token("```x```");
    flags[kTokUtf8Lead2] = classify_vocab_token("\xC3");
    flags[kTokUtf8Lead4] = classify_vocab_token("\xF0");
    flags[kTokUtf8Cont1] = classify_vocab_token("\x9F");
    flags[kTokUtf8Cont2] = classify_vocab_token("\x98\x80");
    flags[kTokWordA] = classify_vocab_token("alpha");
    flags[kTokWordB] = classify_vocab_token("beta");
    flags[kTokWordC] = classify_vocab_token("gamma");
    flags[kTokWordD] = classify_vocab_token("delta");
    flags[kTokCloseFenceNl] = classify_vocab_token("\n```\n");
    flags[kTokFence4] = classify_vocab_token("````");
    flags[kTokFence6] = classify_vocab_token("``````");
    flags[kTokUtf8ContNl] = classify_vocab_token("\x9F\n");
    flags[kTokUtf8IllegalC0] = classify_vocab_token("\xC0");
    flags[kTokUtf8IllegalF5] = classify_vocab_token("\xF5");
    return flags;
}

ReasoningDialect make_test_dialect() {
    ReasoningDialect d{};
    d.bos_token_id = 0;
    d.pad_token_id = 0;
    d.eos_token_ids = {kTokEos, kTokStopAlt};
    d.suppress_token_ids = {kTokSuppressA, kTokSuppressB};
    d.thought_start_seq = {kTokThoughtStart};
    d.thought_end_seq = {kTokThoughtEnd};
    d.close_code_fence_seq = {kTokNewline, kTokFence3, kTokNewline};
    d.tool_call_start_seq = {kTokToolCallStart};
    d.effort_low_budget = 16;
    d.effort_medium_budget = 64;
    d.effort_high_budget = 256;
    return d;
}

TEST(CodeTrackerTest, SingleTokenSplitFencesParityAndIncompleteUtf8) {
    const auto vocab = make_test_vocab_flags();
    CodeTracker tracker(vocab);

    EXPECT_FALSE(tracker.in_code_block());
    EXPECT_FALSE(tracker.utf8_incomplete());

    // Single-token ``` opens and closes.
    tracker.observe_token(kTokFence3);
    EXPECT_TRUE(tracker.in_code_block());
    tracker.observe_token(kTokPlain);
    EXPECT_TRUE(tracker.in_code_block());
    tracker.observe_token(kTokFence3);
    EXPECT_FALSE(tracker.in_code_block());
    tracker.observe_token(kTokNewline);

    // Split ` + `` opens, intervening text resets backtick run, then ` + ` + ` closes.
    tracker.observe_token(kTokBt1);
    EXPECT_FALSE(tracker.in_code_block());
    tracker.observe_token(kTokBt2);
    EXPECT_TRUE(tracker.in_code_block());
    tracker.observe_token(kTokPlain);
    EXPECT_TRUE(tracker.in_code_block());
    tracker.observe_token(kTokBt1);
    tracker.observe_token(kTokBt1);
    EXPECT_TRUE(tracker.in_code_block());
    tracker.observe_token(kTokBt1);
    EXPECT_FALSE(tracker.in_code_block());

    // Contiguous-run fence semantics: 4-backtick and 6-backtick runs each toggle once.
    tracker.observe_token(kTokPlain);
    tracker.observe_token(kTokFence4);
    EXPECT_TRUE(tracker.in_code_block());
    tracker.observe_token(kTokPlain);
    tracker.observe_token(kTokFence6);
    EXPECT_FALSE(tracker.in_code_block());
    // Split 6-backtick run ("``" + "````") with no intervening text toggles once.
    tracker.observe_token(kTokPlain);
    tracker.observe_token(kTokBt2);
    EXPECT_FALSE(tracker.in_code_block());
    tracker.observe_token(kTokFence4);
    EXPECT_TRUE(tracker.in_code_block());
    // Trailing extra backtick on an already-toggled run does not double-toggle.
    tracker.observe_token(kTokBt1);
    EXPECT_TRUE(tracker.in_code_block());
    tracker.observe_token(kTokPlain);
    tracker.observe_token(kTokFence3);
    EXPECT_FALSE(tracker.in_code_block());

    // Split across mixed non-backtick tokens: "code`" + "``cpp\n" opens.
    tracker.observe_token(kTokTrailBt1);
    EXPECT_FALSE(tracker.in_code_block());
    tracker.observe_token(kTokLeadBt2Cpp);
    EXPECT_TRUE(tracker.in_code_block());

    // Double fence inside one token preserves parity (still open).
    tracker.observe_token(kTokDoubleFence);
    EXPECT_TRUE(tracker.in_code_block());

    // Close with "\n```\n".
    tracker.observe_token(kTokCloseFenceNl);
    EXPECT_FALSE(tracker.in_code_block());

    // 4-byte UTF-8 sequence split across 3 tokens: [0xF0], [0x9F], [0x98 0x80].
    tracker.observe_token(kTokUtf8Lead4);
    EXPECT_TRUE(tracker.utf8_incomplete());
    tracker.observe_token(kTokUtf8Cont1);
    EXPECT_TRUE(tracker.utf8_incomplete());
    tracker.observe_token(kTokUtf8Cont2);
    EXPECT_FALSE(tracker.utf8_incomplete());

    // Mixed continuation + ASCII ("\x9F\n") clears pending UTF-8 instead of under-decrementing.
    EXPECT_EQ(vocab[kTokUtf8Cont1].is_all_utf8_continuation, 1U);
    EXPECT_EQ(vocab[kTokUtf8ContNl].is_all_utf8_continuation, 0U);
    tracker.observe_token(kTokUtf8Lead4);
    EXPECT_TRUE(tracker.utf8_incomplete());
    tracker.observe_token(kTokUtf8ContNl);
    EXPECT_FALSE(tracker.utf8_incomplete());

    // Illegal RFC 3629 UTF-8 lead bytes (0xC0, 0xF5) never set utf8_incomplete.
    EXPECT_EQ(vocab[kTokUtf8IllegalC0].utf8_incomplete_tail, 0U);
    EXPECT_EQ(vocab[kTokUtf8IllegalF5].utf8_incomplete_tail, 0U);
    tracker.observe_token(kTokUtf8IllegalC0);
    EXPECT_FALSE(tracker.utf8_incomplete());
    tracker.observe_token(kTokUtf8IllegalF5);
    EXPECT_FALSE(tracker.utf8_incomplete());

    // 2-byte UTF-8 incomplete then reset.
    tracker.observe_token(kTokUtf8Lead2);
    EXPECT_TRUE(tracker.utf8_incomplete());
    tracker.reset();
    EXPECT_FALSE(tracker.utf8_incomplete());
    EXPECT_FALSE(tracker.in_code_block());
}

TEST(ReasoningControllerTest, DisableThinkingEffortBudgetsAndAnswerRoomClamping) {
    const auto vocab = make_test_vocab_flags();
    const auto dialect = make_test_dialect();

    // enable_thinking = false, prompt did not open thought -> immediately Answer.
    {
        ReasoningConfig cfg{};
        cfg.enable_thinking = false;
        cfg.prompt_opens_thought = false;
        ReasoningController ctrl(dialect, cfg, 128, vocab);
        EXPECT_EQ(ctrl.phase(), ReasoningPhase::Answer);
        EXPECT_EQ(ctrl.effective_budget(), 0);
        EXPECT_FALSE(ctrl.next_forced_token().has_value());
    }

    // enable_thinking = false, prompt opened thought -> immediately queues thought_end_seq.
    {
        ReasoningConfig cfg{};
        cfg.enable_thinking = false;
        cfg.prompt_opens_thought = true;
        ReasoningController ctrl(dialect, cfg, 128, vocab);
        EXPECT_EQ(ctrl.phase(), ReasoningPhase::Forcing);
        ASSERT_EQ(ctrl.next_forced_token(), std::optional<int32_t>(kTokThoughtEnd));
        ctrl.observe_emitted_token(kTokThoughtEnd, true);
        EXPECT_EQ(ctrl.phase(), ReasoningPhase::Answer);
        EXPECT_FALSE(ctrl.next_forced_token().has_value());
    }

    // Effort budgets + answer_room clamping.
    {
        ReasoningConfig low_cfg{};
        low_cfg.reasoning_effort = ReasoningEffort::Low;
        ReasoningController low_ctrl(dialect, low_cfg, 1000, vocab);
        EXPECT_EQ(low_ctrl.effective_budget(), 16);

        ReasoningConfig med_cfg{};
        med_cfg.reasoning_effort = ReasoningEffort::Medium;
        med_cfg.answer_room = 80;
        ReasoningController med_ctrl(dialect, med_cfg, 100, vocab);
        EXPECT_EQ(med_ctrl.effective_budget(), 20); // min(64, 100 - 80)

        ReasoningConfig explicit_cfg{};
        explicit_cfg.reasoning_effort = ReasoningEffort::High;
        explicit_cfg.reasoning_budget_tokens = 40;
        explicit_cfg.answer_room = 90;
        ReasoningController clamped_ctrl(dialect, explicit_cfg, 100, vocab);
        EXPECT_EQ(clamped_ctrl.effective_budget(), 10); // min(40, 100 - 90)
    }
}

TEST(ReasoningControllerTest, SoftStopRespectsCodeBlockAndClosesAtSentenceBoundary) {
    const auto vocab = make_test_vocab_flags();
    const auto dialect = make_test_dialect();

    ReasoningConfig cfg{};
    cfg.prompt_opens_thought = true;
    cfg.reasoning_budget_tokens = 10;
    cfg.soft_stop_tokens = 4;

    ReasoningController ctrl(dialect, cfg, 128, vocab);
    EXPECT_EQ(ctrl.phase(), ReasoningPhase::Thought);

    // Emit 5 tokens (remaining = 5 > soft_stop = 4): still in Thought.
    ctrl.observe_emitted_token(kTokWordA, false);
    ctrl.observe_emitted_token(kTokFence3, false); // enters code block
    ctrl.observe_emitted_token(kTokWordB, false);
    ctrl.observe_emitted_token(kTokWordC, false);
    ctrl.observe_emitted_token(kTokWordD, false);
    EXPECT_EQ(ctrl.phase(), ReasoningPhase::Thought);

    // Token 6 (remaining = 4 <= soft_stop): enters SoftStop, but newline inside code block does
    // NOT close early!
    ctrl.observe_emitted_token(kTokNewline, false);
    EXPECT_EQ(ctrl.phase(), ReasoningPhase::SoftStop);
    EXPECT_FALSE(ctrl.next_forced_token().has_value());

    // Close code block on token 7, then emit sentence terminator on token 8 -> triggers Forcing!
    ctrl.observe_emitted_token(kTokFence3, false);
    EXPECT_EQ(ctrl.phase(), ReasoningPhase::SoftStop);
    ctrl.observe_emitted_token(kTokPeriod, false);
    EXPECT_EQ(ctrl.phase(), ReasoningPhase::Forcing);
    ASSERT_EQ(ctrl.next_forced_token(), std::optional<int32_t>(kTokThoughtEnd));
    ctrl.observe_emitted_token(kTokThoughtEnd, true);
    EXPECT_EQ(ctrl.phase(), ReasoningPhase::Answer);
}

TEST(ReasoningControllerTest, ThinkingLoopDetectorTriggersOnPeriodicCyclesAndNotDistinctTokens) {
    const auto vocab = make_test_vocab_flags();
    const auto dialect = make_test_dialect();

    ReasoningConfig cfg{};
    cfg.prompt_opens_thought = true;
    cfg.reasoning_budget_tokens = 200;
    cfg.thinking_loop_tokens = 12;

    // Non-repeating sequence does NOT false-trigger.
    {
        ReasoningController ctrl(dialect, cfg, 512, vocab);
        for (int i = 0; i < 30; ++i) {
            ctrl.observe_emitted_token(1000 + i, false);
            EXPECT_FALSE(ctrl.loop_detected());
            EXPECT_EQ(ctrl.phase(), ReasoningPhase::Thought);
        }
    }

    // Period-3 loop [A, B, C] repeated 4 times (12 tokens) triggers immediately on token 12.
    {
        ReasoningController ctrl(dialect, cfg, 512, vocab);
        const std::vector<int32_t> pattern = {kTokWordA, kTokWordB, kTokWordC};
        for (int i = 0; i < 11; ++i) {
            ctrl.observe_emitted_token(pattern[static_cast<size_t>(i % 3)], false);
            EXPECT_FALSE(ctrl.loop_detected());
        }
        ctrl.observe_emitted_token(pattern[2], false);
        EXPECT_TRUE(ctrl.loop_detected());
        EXPECT_EQ(ctrl.phase(), ReasoningPhase::Forcing);
        EXPECT_EQ(ctrl.next_forced_token(), std::optional<int32_t>(kTokThoughtEnd));
    }
}

TEST(ReasoningControllerTest, AnswerNowClosesCodeFenceStepByStepAndHonorsWaitingUtf8) {
    const auto vocab = make_test_vocab_flags();
    const auto dialect = make_test_dialect();

    ReasoningConfig cfg{};
    cfg.prompt_opens_thought = true;
    cfg.reasoning_budget_tokens = 100;

    ReasoningController ctrl(dialect, cfg, 256, vocab);
    ctrl.observe_emitted_token(kTokFence3, false);    // open code block
    ctrl.observe_emitted_token(kTokUtf8Lead2, false); // incomplete 2-byte UTF-8

    // Request Answer Now while mid-UTF-8 -> WaitingUtf8 (NOT Forcing yet).
    ctrl.request_answer_now();
    EXPECT_EQ(ctrl.phase(), ReasoningPhase::WaitingUtf8);
    EXPECT_FALSE(ctrl.next_forced_token().has_value());

    // Complete UTF-8 sequence -> transitions to Forcing with close_code_fence_seq + thought_end!
    ctrl.observe_emitted_token(kTokUtf8Cont1, false);
    EXPECT_EQ(ctrl.phase(), ReasoningPhase::Forcing);

    // Every forced token is peeked and popped 1-per-step so every token goes through VA_KV.
    const std::vector<int32_t> expected_forced = {kTokNewline, kTokFence3, kTokNewline,
                                                  kTokThoughtEnd};
    for (size_t i = 0U; i < expected_forced.size(); ++i) {
        ASSERT_EQ(ctrl.next_forced_token(), std::optional<int32_t>(expected_forced[i]));
        // Peeking twice without observe_emitted_token does NOT skip the token.
        ASSERT_EQ(ctrl.next_forced_token(), std::optional<int32_t>(expected_forced[i]));
        ctrl.observe_emitted_token(expected_forced[i], true);
    }
    EXPECT_FALSE(ctrl.next_forced_token().has_value());
    EXPECT_EQ(ctrl.phase(), ReasoningPhase::Answer);
    EXPECT_TRUE(ctrl.thought_closed());
    EXPECT_FALSE(ctrl.code_tracker().in_code_block());

    // WaitingUtf8 grace cap: if UTF-8 never completes, closes after kMaxUtf8GraceTokens (4).
    ReasoningController grace_ctrl(dialect, cfg, 256, vocab);
    grace_ctrl.observe_emitted_token(kTokUtf8Lead4, false);
    grace_ctrl.request_answer_now();
    EXPECT_EQ(grace_ctrl.phase(), ReasoningPhase::WaitingUtf8);
    for (int i = 0; i < kMaxUtf8GraceTokens - 1; ++i) {
        grace_ctrl.observe_emitted_token(kTokUtf8Lead4, false);
        EXPECT_EQ(grace_ctrl.phase(), ReasoningPhase::WaitingUtf8);
    }
    grace_ctrl.observe_emitted_token(kTokUtf8Lead4, false);
    EXPECT_EQ(grace_ctrl.phase(), ReasoningPhase::Forcing);
    EXPECT_EQ(grace_ctrl.next_forced_token(), std::optional<int32_t>(kTokThoughtEnd));
}

TEST(ReasoningControllerTest, EmptyThoughtToolCallTransitionAndStopTokens) {
    const auto vocab = make_test_vocab_flags();
    ReasoningDialect dialect = make_test_dialect();
    dialect.thought_start_seq = {kTokThoughtStart, kTokThoughtStart2};

    ReasoningConfig cfg{};
    cfg.enable_thinking = true;
    cfg.prompt_opens_thought = false;
    cfg.reasoning_budget_tokens = 64;

    ReasoningController ctrl(dialect, cfg, 128, vocab);
    EXPECT_EQ(ctrl.phase(), ReasoningPhase::Idle);

    // Model emits multi-token thought_start_seq -> Thought.
    ctrl.observe_emitted_token(kTokThoughtStart, false);
    EXPECT_EQ(ctrl.phase(), ReasoningPhase::Idle);
    ctrl.observe_emitted_token(kTokThoughtStart2, false);
    EXPECT_EQ(ctrl.phase(), ReasoningPhase::Thought);

    // Empty thought: immediately followed by thought_end_seq -> Answer.
    ctrl.observe_emitted_token(kTokThoughtEnd, false);
    EXPECT_EQ(ctrl.phase(), ReasoningPhase::Answer);
    EXPECT_TRUE(ctrl.thought_closed());
    EXPECT_EQ(ctrl.thought_tokens(), 0);

    // Immediate tool_call_start_seq after thought_end_seq.
    ctrl.observe_emitted_token(kTokToolCallStart, false);
    EXPECT_TRUE(ctrl.in_tool_call());

    // Stop token matching.
    EXPECT_TRUE(ctrl.is_stop_token(kTokEos));
    EXPECT_TRUE(ctrl.is_stop_token(kTokStopAlt));
    EXPECT_FALSE(ctrl.is_stop_token(kTokPlain));
}

TEST(PhaseSamplerHostTest, ValidationRejectsInvalidParamsAndMergesSuppressBiases) {
    const auto vocab = make_test_vocab_flags();
    const auto dialect = make_test_dialect();
    ReasoningConfig rcfg{};
    rcfg.prompt_opens_thought = true;
    rcfg.reasoning_budget_tokens = 32;

    PhaseSamplerHost host;

    // Negative controls for SamplingParams validation.
    {
        SamplingParams bad{};
        bad.temperature = -0.1F;
        EXPECT_EQ(host.init(kVocabSize, bad, dialect, rcfg, 16, vocab), WARP_ERR_INVALID_ARG);
    }
    {
        SamplingParams bad{};
        bad.top_k = -1;
        EXPECT_EQ(host.init(kVocabSize, bad, dialect, rcfg, 16, vocab), WARP_ERR_INVALID_ARG);
    }
    {
        SamplingParams bad{};
        bad.top_p = 0.0F;
        EXPECT_EQ(host.init(kVocabSize, bad, dialect, rcfg, 16, vocab), WARP_ERR_INVALID_ARG);
        bad.top_p = 1.05F;
        EXPECT_EQ(host.init(kVocabSize, bad, dialect, rcfg, 16, vocab), WARP_ERR_INVALID_ARG);
    }
    {
        SamplingParams bad{};
        bad.min_p = -0.01F;
        EXPECT_EQ(host.init(kVocabSize, bad, dialect, rcfg, 16, vocab), WARP_ERR_INVALID_ARG);
        bad.min_p = 1.5F;
        EXPECT_EQ(host.init(kVocabSize, bad, dialect, rcfg, 16, vocab), WARP_ERR_INVALID_ARG);
    }
    {
        SamplingParams bad{};
        bad.top_logprobs = kMaxTopLogprobs + 1U;
        EXPECT_EQ(host.init(kVocabSize, bad, dialect, rcfg, 16, vocab), WARP_ERR_INVALID_ARG);
    }
    {
        SamplingParams bad{};
        bad.logit_bias.push_back(LogitBiasEntry{.token_id = -1, .bias = 1.0F});
        EXPECT_EQ(host.init(kVocabSize, bad, dialect, rcfg, 16, vocab), WARP_ERR_INVALID_ARG);
    }
    {
        SamplingParams bad{};
        bad.logit_bias.push_back(LogitBiasEntry{.token_id = kVocabSize, .bias = 1.0F});
        EXPECT_EQ(host.init(kVocabSize, bad, dialect, rcfg, 16, vocab), WARP_ERR_INVALID_ARG);
    }
    {
        SamplingParams bad{};
        bad.logit_bias.push_back(
            LogitBiasEntry{.token_id = kTokPlain, .bias = std::numeric_limits<float>::infinity()});
        EXPECT_EQ(host.init(kVocabSize, bad, dialect, rcfg, 16, vocab), WARP_ERR_INVALID_ARG);
    }

    // Valid init: suppress_token_ids override user bias as -INFINITY.
    SamplingParams good{};
    good.temperature = 0.7F;
    good.top_k = 40;
    good.top_p = 0.95F;
    good.min_p = 0.05F;
    good.top_logprobs = 5U;
    good.logit_bias = {
        LogitBiasEntry{.token_id = kTokWordA, .bias = 2.5F},
        LogitBiasEntry{.token_id = kTokSuppressA, .bias = 10.0F}, // must be overridden by -inf
    };
    ASSERT_EQ(host.init(kVocabSize, good, dialect, rcfg, 4, vocab), WARP_OK);
    EXPECT_EQ(host.phase(), ReasoningPhase::Thought);

    const auto biases_thought = host.effective_logit_bias();
    auto find_bias = [](const std::vector<LogitBiasEntry>& vec, int32_t id) -> const float* {
        for (const auto& entry : vec) {
            if (entry.token_id == id) {
                return &entry.bias;
            }
        }
        return nullptr;
    };
    ASSERT_NE(find_bias(biases_thought, kTokWordA), nullptr);
    EXPECT_FLOAT_EQ(*find_bias(biases_thought, kTokWordA), 2.5F);
    ASSERT_NE(find_bias(biases_thought, kTokSuppressA), nullptr);
    EXPECT_TRUE(std::isinf(*find_bias(biases_thought, kTokSuppressA)) &&
                *find_bias(biases_thought, kTokSuppressA) < 0.0F);
    ASSERT_NE(find_bias(biases_thought, kTokSuppressB), nullptr);
    EXPECT_TRUE(std::isinf(*find_bias(biases_thought, kTokSuppressB)) &&
                *find_bias(biases_thought, kTokSuppressB) < 0.0F);
    EXPECT_EQ(find_bias(biases_thought, kTokThoughtStart), nullptr);

    // Close thought -> Answer phase suppresses re-opening single-token thought_start_seq!
    SamplingTokenResult end_res{};
    end_res.sampled_id = kTokThoughtEnd;
    end_res.sampled_logprob = -0.25F;
    const auto ev1 = host.consume_gpu_result(77ULL, end_res, false);
    EXPECT_EQ(ev1.request_id, 77ULL);
    EXPECT_EQ(ev1.token_id, kTokThoughtEnd);
    EXPECT_FALSE(ev1.is_finished);
    EXPECT_EQ(host.phase(), ReasoningPhase::Answer);

    const auto biases_answer = host.effective_logit_bias();
    ASSERT_NE(find_bias(biases_answer, kTokThoughtStart), nullptr);
    EXPECT_TRUE(std::isinf(*find_bias(biases_answer, kTokThoughtStart)) &&
                *find_bias(biases_answer, kTokThoughtStart) < 0.0F);

    // EOS token finishes immediately.
    SamplingTokenResult eos_res{};
    eos_res.sampled_id = kTokEos;
    eos_res.sampled_logprob = -0.1F;
    const auto ev2 = host.consume_gpu_result(77ULL, eos_res, false);
    EXPECT_TRUE(ev2.is_finished);
    EXPECT_TRUE(host.is_finished());
    EXPECT_EQ(ev2.phase, ReasoningPhase::Answer);
}

TEST(PhaseSamplerHostTest, RejectsInvalidSampledIdAndClampsDuplicateBiasOverflow) {
    const auto vocab = make_test_vocab_flags();
    const auto dialect = make_test_dialect();
    ReasoningConfig rcfg{};
    rcfg.enable_thinking = false;

    const float fmax = std::numeric_limits<float>::max();
    SamplingParams params{};
    params.logit_bias = {
        LogitBiasEntry{.token_id = kTokWordA, .bias = fmax},
        LogitBiasEntry{.token_id = kTokWordA, .bias = fmax},
        LogitBiasEntry{.token_id = kTokWordB, .bias = -fmax},
        LogitBiasEntry{.token_id = kTokWordB, .bias = -fmax},
        LogitBiasEntry{.token_id = kTokSuppressA, .bias = fmax},
        LogitBiasEntry{.token_id = kTokSuppressA, .bias = fmax},
    };

    PhaseSamplerHost host;
    ASSERT_EQ(host.init(kVocabSize, params, dialect, rcfg, 8, vocab), WARP_OK);

    const auto biases = host.effective_logit_bias();
    auto find_bias = [](const std::vector<LogitBiasEntry>& vec, int32_t id) -> const float* {
        for (const auto& entry : vec) {
            if (entry.token_id == id) {
                return &entry.bias;
            }
        }
        return nullptr;
    };
    ASSERT_NE(find_bias(biases, kTokWordA), nullptr);
    EXPECT_TRUE(std::isfinite(*find_bias(biases, kTokWordA)));
    EXPECT_FLOAT_EQ(*find_bias(biases, kTokWordA), fmax);
    ASSERT_NE(find_bias(biases, kTokWordB), nullptr);
    EXPECT_TRUE(std::isfinite(*find_bias(biases, kTokWordB)));
    EXPECT_FLOAT_EQ(*find_bias(biases, kTokWordB), -fmax);
    ASSERT_NE(find_bias(biases, kTokSuppressA), nullptr);
    EXPECT_TRUE(std::isinf(*find_bias(biases, kTokSuppressA)) &&
                *find_bias(biases, kTokSuppressA) < 0.0F);

    // Invalid sampled_id (< 0 and >= vocab_size) must return WARP_ERR_INTERNAL and finish request.
    for (const int32_t bad_id : std::array<int32_t, 2>{-1, static_cast<int32_t>(kVocabSize)}) {
        PhaseSamplerHost bad_host;
        ASSERT_EQ(bad_host.init(kVocabSize, params, dialect, rcfg, 8, vocab), WARP_OK);
        SamplingTokenResult bad_res{};
        bad_res.sampled_id = bad_id;
        bad_res.sampled_logprob = -1.0F;
        const auto ev = bad_host.consume_gpu_result(99ULL, bad_res, false);
        EXPECT_EQ(ev.request_id, 99ULL);
        EXPECT_EQ(ev.status, WARP_ERR_INTERNAL);
        EXPECT_EQ(ev.token_id, -1);
        EXPECT_TRUE(std::isinf(ev.logprob) && ev.logprob < 0.0F);
        EXPECT_TRUE(ev.is_finished);
        EXPECT_TRUE(bad_host.is_finished());
        EXPECT_EQ(bad_host.generated_tokens(), 0);
    }
}

} // namespace
} // namespace warp::sampling
