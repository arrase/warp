#include "warp/speculative/draft_policy.hpp"
#include "warp/speculative/speculative_types.hpp"
#include "warp/speculative/speculative_verify.hpp"
#include "warp/speculative/suffix_drafter.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <thread>
#include <utility>
#include <vector>

namespace warp::speculative {
namespace {

[[nodiscard]] VerifyDecision make_sentinel_decision() noexcept {
    VerifyDecision dec{};
    dec.accepted_count = 99;
    dec.committed_count = 99;
    dec.rejected_pos = 99;
    dec.all_drafts_accepted = true;
    dec.bonus_or_recovery_token = -777;
    dec.committed_tokens.fill(-777);
    return dec;
}

[[nodiscard]] DraftProposal make_sentinel_proposal() noexcept {
    DraftProposal prop{};
    prop.token_ids.fill(-555);
    prop.draft_len = 99;
    prop.source = DraftSource::Neural;
    prop.has_draft_probs = true;
    prop.match_len = 99;
    prop.min_confidence = -1.0F;
    return prop;
}

[[nodiscard]] int32_t sample_ref_categorical(std::span<const float> probs, float u) noexcept {
    double cdf = 0.0;
    int32_t last_pos = 0;
    for (size_t i = 0U; i < probs.size(); ++i) {
        if (probs[i] > 0.0F) {
            last_pos = static_cast<int32_t>(i);
            cdf += static_cast<double>(probs[i]);
            if (cdf > static_cast<double>(u)) {
                return static_cast<int32_t>(i);
            }
        }
    }
    return last_pos;
}

struct DistributionDistance {
    double tvd = 0.0;
    double chi_square = 0.0;
};

[[nodiscard]] DistributionDistance compute_distribution_distance(std::span<const uint64_t> counts,
                                                                 uint64_t total_trials,
                                                                 std::span<const float> expected) {
    DistributionDistance dist{};
    const auto n = static_cast<double>(total_trials);
    for (size_t i = 0U; i < counts.size(); ++i) {
        const double empirical = static_cast<double>(counts[i]) / n;
        const double target = static_cast<double>(expected[i]);
        dist.tvd += 0.5 * std::abs(empirical - target);
        const double expected_count = n * target;
        if (expected_count > 0.0) {
            const double diff = static_cast<double>(counts[i]) - expected_count;
            dist.chi_square += (diff * diff) / expected_count;
        }
    }
    return dist;
}

TEST(SpeculativeCoreTest, SuffixDrafterConfigValidation) {
    const SuffixDrafterConfig valid{};
    EXPECT_EQ(validate_suffix_drafter_config(valid), WARP_OK);
    auto created = SuffixDrafter::create(valid);
    ASSERT_TRUE(created.ok());

    const auto expect_invalid = [](const SuffixDrafterConfig& bad) {
        EXPECT_EQ(validate_suffix_drafter_config(bad), WARP_ERR_INVALID_ARG);
        auto res = SuffixDrafter::create(bad);
        EXPECT_FALSE(res.ok());
    };

    {
        SuffixDrafterConfig bad = valid;
        bad.max_depth = 1;
        expect_invalid(bad);
    }
    {
        SuffixDrafterConfig bad = valid;
        bad.max_depth = kMaxSuffixDepth + 1;
        expect_invalid(bad);
    }
    {
        SuffixDrafterConfig bad = valid;
        bad.min_match_len = 0;
        expect_invalid(bad);
    }
    {
        SuffixDrafterConfig bad = valid;
        bad.min_match_len = bad.max_depth;
        expect_invalid(bad);
    }
    {
        SuffixDrafterConfig bad = valid;
        bad.max_spec_tokens = 0;
        expect_invalid(bad);
    }
    {
        SuffixDrafterConfig bad = valid;
        bad.max_spec_tokens = kMaxSpecDraftTokens + 1;
        expect_invalid(bad);
    }
    {
        SuffixDrafterConfig bad = valid;
        bad.max_spec_factor = 0.0F;
        expect_invalid(bad);
    }
    {
        SuffixDrafterConfig bad = valid;
        bad.max_spec_factor = std::numeric_limits<float>::quiet_NaN();
        expect_invalid(bad);
    }
    {
        SuffixDrafterConfig bad = valid;
        bad.min_token_prob = -0.01F;
        expect_invalid(bad);
    }
    {
        SuffixDrafterConfig bad = valid;
        bad.min_token_prob = 1.01F;
        expect_invalid(bad);
    }
    {
        SuffixDrafterConfig bad = valid;
        bad.max_seq_slots = 0;
        expect_invalid(bad);
    }
    {
        SuffixDrafterConfig bad = valid;
        bad.max_nodes_per_slot = 8U;
        expect_invalid(bad);
    }
    {
        SuffixDrafterConfig bad = valid;
        bad.max_repeated_token_run = -1;
        expect_invalid(bad);
    }
    {
        SuffixDrafterConfig bad = valid;
        bad.ignored_token_ranges.emplace_back(500, 400);
        expect_invalid(bad);
    }
}

TEST(SpeculativeCoreTest, SuffixDrafterCodeJsonRepetitionAndNovelProse) {
    {
        SuffixDrafterConfig cfg{};
        cfg.max_seq_slots = 4;
        cfg.max_nodes_per_slot = 4096U;
        cfg.max_depth = 16;
        cfg.min_match_len = 2;
        cfg.max_spec_tokens = kMaxSpecDraftTokens;
        cfg.max_spec_factor = 1.5F;
        cfg.min_token_prob = 0.25F;
        SuffixDrafter drafter(cfg);

        // Code-like repeated function signature & body on slot 0.
        ASSERT_EQ(drafter.reset_slot(0U), WARP_OK);
        const std::vector<int32_t> code_prompt = {
            10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 90, 91, 10, 11, 12, 13,
        };
        ASSERT_EQ(drafter.ingest_tokens(0U, code_prompt), WARP_OK);
        DraftProposal prop = make_sentinel_proposal();
        ASSERT_TRUE(drafter.propose(0U, kMaxSpecDraftTokens, prop));
        EXPECT_EQ(prop.source, DraftSource::Suffix);
        EXPECT_FALSE(prop.has_draft_probs);
        EXPECT_GE(prop.match_len, 2);
        EXPECT_GE(prop.min_confidence, 0.99F);
        ASSERT_GE(prop.draft_len, 4);
        EXPECT_EQ(prop.token_ids[0], 14);
        EXPECT_EQ(prop.token_ids[1], 15);
        EXPECT_EQ(prop.token_ids[2], 16);
        EXPECT_EQ(prop.token_ids[3], 17);

        // JSON-like repeated object schema on slot 1.
        ASSERT_EQ(drafter.reset_slot(1U), WARP_OK);
        const std::vector<int32_t> json_prompt = {
            100, 101, 102, 103, 104, 105, 106, 200, 100, 101,
            102, 103, 104, 105, 106, 201, 100, 101, 102,
        };
        ASSERT_EQ(drafter.ingest_tokens(1U, json_prompt), WARP_OK);
        prop = make_sentinel_proposal();
        ASSERT_TRUE(drafter.propose(1U, 5, prop));
        EXPECT_EQ(prop.source, DraftSource::Suffix);
        ASSERT_GE(prop.draft_len, 4);
        EXPECT_EQ(prop.token_ids[0], 103);
        EXPECT_EQ(prop.token_ids[1], 104);
        EXPECT_EQ(prop.token_ids[2], 105);
        EXPECT_EQ(prop.token_ids[3], 106);

        // Novel prose (unique tokens, zero repeats) on slot 2 -> must return false & clear sentinel.
        ASSERT_EQ(drafter.reset_slot(2U), WARP_OK);
        std::vector<int32_t> novel_prose(128U);
        std::iota(novel_prose.begin(), novel_prose.end(), 5000);
        ASSERT_EQ(drafter.ingest_tokens(2U, novel_prose), WARP_OK);
        prop = make_sentinel_proposal();
        EXPECT_FALSE(drafter.propose(2U, kMaxSpecDraftTokens, prop));
        EXPECT_EQ(prop.draft_len, 0);
        EXPECT_EQ(prop.source, DraftSource::None);
    }

    // Verify FlatSuffixTree suffix-link wraparound across max_depth ceiling on periodic corpus.
    SuffixDrafterConfig wrap_cfg{};
    wrap_cfg.max_seq_slots = 2;
    wrap_cfg.max_nodes_per_slot = 2048U;
    wrap_cfg.max_depth = 4;
    wrap_cfg.min_match_len = 2;
    wrap_cfg.max_spec_factor = 2.5F;
    SuffixDrafter wrap_drafter(wrap_cfg);
    ASSERT_EQ(wrap_drafter.reset_slot(0U), WARP_OK);
    const std::vector<int32_t> wrap_prompt = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 2, 3, 4};
    ASSERT_EQ(wrap_drafter.ingest_tokens(0U, wrap_prompt), WARP_OK);
    DraftProposal wrap_prop = make_sentinel_proposal();
    ASSERT_TRUE(wrap_drafter.propose(0U, 6, wrap_prop));
    ASSERT_EQ(wrap_prop.draft_len, 6);
    EXPECT_EQ(wrap_prop.token_ids[0], 5);
    EXPECT_EQ(wrap_prop.token_ids[1], 6);
    EXPECT_EQ(wrap_prop.token_ids[2], 7);
    EXPECT_EQ(wrap_prop.token_ids[3], 8);
    EXPECT_EQ(wrap_prop.token_ids[4], 9);
    EXPECT_EQ(wrap_prop.token_ids[5], 10);

    // Verify min_token_prob suppresses high-entropy ambiguous branches.
    SuffixDrafterConfig prob_cfg{};
    prob_cfg.max_seq_slots = 2;
    prob_cfg.max_nodes_per_slot = 1024U;
    prob_cfg.min_token_prob = 0.50F;
    SuffixDrafter prob_drafter(prob_cfg);
    ASSERT_EQ(prob_drafter.reset_slot(0U), WARP_OK);
    // Prefix [70, 71] followed equally by 4 distinct tokens -> max prob = 0.25 < 0.50.
    const std::vector<int32_t> ambiguous = {70, 71, 1,  99, 70, 71, 2,  98, 70,
                                            71, 3,  97, 70, 71, 4,  96, 70, 71};
    ASSERT_EQ(prob_drafter.ingest_tokens(0U, ambiguous), WARP_OK);
    DraftProposal amb_prop = make_sentinel_proposal();
    EXPECT_FALSE(prob_drafter.propose(0U, 4, amb_prop));
    EXPECT_EQ(amb_prop.draft_len, 0);
}

TEST(SpeculativeCoreTest, SuffixDrafterMultimodalPlaceholderSuppression) {
    SuffixDrafterConfig cfg{};
    cfg.max_seq_slots = 4;
    cfg.max_nodes_per_slot = 2048U;
    cfg.max_repeated_token_run = 8;
    cfg.ignored_token_ranges = {{50000, 50010}};
    SuffixDrafter drafter(cfg);

    // 1) Explicit ignored_token_ranges: 280 placeholder tokens produce 0 tree growth and break
    //    suffix chaining across the placeholder block.
    ASSERT_EQ(drafter.reset_slot(0U), WARP_OK);
    const std::vector<int32_t> placeholders(280U, 50005);
    ASSERT_EQ(drafter.ingest_tokens(0U, placeholders), WARP_OK);
    EXPECT_EQ(drafter.slot_node_count(0U), 1U);
    DraftProposal prop = make_sentinel_proposal();
    EXPECT_FALSE(drafter.propose(0U, 7, prop));

    // Ensure tokens before and after ignored range do not falsely concatenate.
    const std::vector<int32_t> before_after = {10, 20, 30, 40, 10, 20, 50005, 30};
    ASSERT_EQ(drafter.reset_slot(0U), WARP_OK);
    ASSERT_EQ(drafter.ingest_tokens(0U, before_after), WARP_OK);
    EXPECT_FALSE(drafter.propose(0U, 4, prop));

    // 2) Unlisted repeated token run (> max_repeated_token_run = 8): bounds tree node growth,
    //    suppresses drafting during the run, and resumes immediately on normal text.
    ASSERT_EQ(drafter.reset_slot(1U), WARP_OK);
    const std::vector<int32_t> long_run(280U, 777);
    ASSERT_EQ(drafter.ingest_tokens(1U, long_run), WARP_OK);
    EXPECT_LE(drafter.slot_node_count(1U), 48U);
    prop = make_sentinel_proposal();
    EXPECT_FALSE(drafter.propose(1U, 7, prop));

    const std::vector<int32_t> resume = {11, 12, 13, 14, 15, 11, 12, 13};
    ASSERT_EQ(drafter.ingest_tokens(1U, resume), WARP_OK);
    ASSERT_TRUE(drafter.propose(1U, 4, prop));
    EXPECT_EQ(prop.token_ids[0], 14);
    EXPECT_EQ(prop.token_ids[1], 15);
}

TEST(SpeculativeCoreTest, SuffixDrafterBoundedArenaAndZeroAllocationSteadyState) {
    SuffixDrafterConfig cfg{};
    cfg.max_seq_slots = 4;
    cfg.max_nodes_per_slot = 64U;
    cfg.max_depth = 8;
    SuffixDrafter drafter(cfg);

    // Out-of-range slot and unallocated slot checks.
    EXPECT_EQ(drafter.reset_slot(4U), WARP_ERR_INVALID_ARG);
    const std::array<int32_t, 2> sample = {1, 2};
    EXPECT_EQ(drafter.ingest_tokens(4U, sample), WARP_ERR_INVALID_ARG);
    DraftProposal prop = make_sentinel_proposal();
    EXPECT_FALSE(drafter.propose(0U, 4, prop));
    EXPECT_EQ(prop.draft_len, 0);

    // First reset_slot allocates slot storage exactly once.
    ASSERT_EQ(drafter.reset_slot(0U), WARP_OK);
    EXPECT_EQ(drafter.slot_allocation_count(0U), 1ULL);

    std::vector<int32_t> stream(256U);
    for (int episode = 0; episode < 20; ++episode) {
        for (size_t i = 0U; i < stream.size(); ++i) {
            stream[i] = static_cast<int32_t>((episode * 31) + static_cast<int>(i % 29U));
        }
        ASSERT_EQ(drafter.ingest_tokens(0U, stream), WARP_OK);
        (void)drafter.propose(0U, 5, prop);
        EXPECT_LE(drafter.slot_node_count(0U), 64U);
        ASSERT_EQ(drafter.reset_slot(0U), WARP_OK);
    }
    // Zero additional heap allocations during steady-state ingest / propose / reset cycles.
    EXPECT_EQ(drafter.slot_allocation_count(0U), 1ULL);
}

TEST(SpeculativeCoreTest, DraftPolicyConfigValidationAndModeCascade) {
    const DraftPolicyConfig valid{};
    EXPECT_EQ(validate_draft_policy_config(valid), WARP_OK);
    ASSERT_TRUE(DraftPolicy::create(valid).ok());

    {
        DraftPolicyConfig bad = valid;
        bad.ewma_alpha = 0.0F;
        EXPECT_EQ(validate_draft_policy_config(bad), WARP_ERR_INVALID_ARG);
        EXPECT_FALSE(DraftPolicy::create(bad).ok());
    }
    {
        DraftPolicyConfig bad = valid;
        bad.default_verify_step_ms = -1.0F;
        EXPECT_EQ(validate_draft_policy_config(bad), WARP_ERR_INVALID_ARG);
    }
    {
        DraftPolicyConfig bad = valid;
        bad.probe_interval_steps = 0U;
        EXPECT_EQ(validate_draft_policy_config(bad), WARP_ERR_INVALID_ARG);
    }

    SuffixDrafterConfig suffix_cfg{};
    suffix_cfg.max_seq_slots = 4;
    suffix_cfg.max_nodes_per_slot = 2048U;
    SuffixDrafter suffix(suffix_cfg);
    ASSERT_EQ(suffix.reset_slot(0U), WARP_OK);
    const std::vector<int32_t> strong_code = {10, 11, 12, 13, 14, 15, 16, 17,
                                              18, 99, 10, 11, 12, 13, 14};
    ASSERT_EQ(suffix.ingest_tokens(0U, strong_code), WARP_OK);

    // Slot 1 has novel prose (no suffix match).
    ASSERT_EQ(suffix.reset_slot(1U), WARP_OK);
    const std::vector<int32_t> novel = {100, 101, 102, 103, 104, 105, 106};
    ASSERT_EQ(suffix.ingest_tokens(1U, novel), WARP_OK);

    // Slot 2 has only a tiny 1-token suffix match (match_len=2, continuation ends after 1 token).
    ASSERT_EQ(suffix.reset_slot(2U), WARP_OK);
    const std::vector<int32_t> weak_match = {200, 201, 202, 999, 998, 200, 201};
    ASSERT_EQ(suffix.ingest_tokens(2U, weak_match), WARP_OK);

    // 1) DISABLED mode: always returns None.
    {
        DraftPolicyConfig cfg{};
        cfg.mode = WARP_SPECULATIVE_DISABLED;
        cfg.max_seq_slots = 4;
        DraftPolicy policy(cfg);
        const DraftDecision dec = policy.choose_draft(DraftPolicyRequest{.slot_idx = 0U}, &suffix);
        EXPECT_EQ(dec.source, DraftSource::None);
        EXPECT_EQ(dec.target_k, 0);
    }

    // 2) SUFFIX_ONLY mode: uses Suffix on match, NEVER falls back to Neural on miss.
    {
        DraftPolicyConfig cfg{};
        cfg.mode = WARP_SPECULATIVE_SUFFIX_ONLY;
        cfg.max_seq_slots = 4;
        cfg.has_neural_drafter = true;
        DraftPolicy policy(cfg);

        const DraftDecision hit = policy.choose_draft(DraftPolicyRequest{.slot_idx = 0U}, &suffix);
        EXPECT_EQ(hit.source, DraftSource::Suffix);
        EXPECT_GE(hit.target_k, 4);

        const DraftDecision miss = policy.choose_draft(DraftPolicyRequest{.slot_idx = 1U}, &suffix);
        EXPECT_EQ(miss.source, DraftSource::None);
        EXPECT_EQ(miss.target_k, 0);
    }

    // 3) ENABLED cascade: strong Suffix taken on code, Neural used on novel prose and weak match.
    {
        DraftPolicyConfig cfg{};
        cfg.mode = WARP_SPECULATIVE_ENABLED;
        cfg.max_seq_slots = 4;
        cfg.has_neural_drafter = true;
        cfg.initial_tau_neural = 0.75F;
        cfg.initial_tau_suffix = 0.50F;
        DraftPolicy policy(cfg);

        const DraftDecision code_dec =
            policy.choose_draft(DraftPolicyRequest{.slot_idx = 0U}, &suffix);
        EXPECT_EQ(code_dec.source, DraftSource::Suffix);
        EXPECT_GE(code_dec.target_k, 4);

        const DraftDecision novel_dec =
            policy.choose_draft(DraftPolicyRequest{.slot_idx = 1U}, &suffix);
        EXPECT_EQ(novel_dec.source, DraftSource::Neural);
        EXPECT_GE(novel_dec.target_k, 3);

        // Weak 1-token suffix continuation loses to strong Neural (target_k >= 3).
        const DraftDecision weak_dec =
            policy.choose_draft(DraftPolicyRequest{.slot_idx = 2U}, &suffix);
        EXPECT_EQ(weak_dec.source, DraftSource::Neural);
        EXPECT_GE(weak_dec.target_k, 3);

        // Grammar forbidding suffix routes slot 0 directly to Neural.
        const DraftDecision no_suffix_dec = policy.choose_draft(
            DraftPolicyRequest{.slot_idx = 0U, .grammar_forbids_suffix = true}, &suffix);
        EXPECT_EQ(no_suffix_dec.source, DraftSource::Neural);
        EXPECT_GT(no_suffix_dec.target_k, 0);
    }
}

TEST(SpeculativeCoreTest, DraftPolicyAdaptiveKBackoffProbeRecoveryAndHybridElastic) {
    DraftPolicyConfig cfg{};
    cfg.mode = WARP_SPECULATIVE_ENABLED;
    cfg.max_seq_slots = 4;
    cfg.ewma_alpha = 0.35F;
    cfg.initial_tau_neural = 0.70F;
    cfg.default_neural_drafter_ms_per_step = 1.0F;
    cfg.default_verify_step_ms = 10.0F;
    cfg.probe_interval_steps = 4U;
    cfg.probe_draft_len = 2;
    cfg.is_hybrid_elastic = false;
    DraftPolicy policy(cfg);

    const DraftDecision initial = policy.choose_draft(DraftPolicyRequest{.slot_idx = 0U}, nullptr);
    EXPECT_EQ(initial.source, DraftSource::Neural);
    EXPECT_GE(initial.target_k, 3);

    // Feed zero-acceptance neural steps until adaptive K backs off to 0.
    for (int step = 0; step < 10; ++step) {
        ASSERT_EQ(policy.observe_step(PolicyStepObservation{
                      .slot_idx = 0U,
                      .source = DraftSource::Neural,
                      .drafted_tokens = 4,
                      .accepted_tokens = 0,
                      .drafter_ms = 4.0F,
                      .verify_ms = 10.0F,
                      .grammar_mutated = false,
                  }),
                  WARP_OK);
    }
    EXPECT_EQ(policy.slot_snapshot(0U).adaptive_neural_k, 0);

    // Steps 1..3 stay backed off (None), step 4 emits a recovery probe.
    for (uint32_t s = 1U; s < cfg.probe_interval_steps; ++s) {
        const DraftDecision backed_off =
            policy.choose_draft(DraftPolicyRequest{.slot_idx = 0U}, nullptr);
        EXPECT_EQ(backed_off.source, DraftSource::None);
        EXPECT_EQ(backed_off.target_k, 0);
    }
    const DraftDecision probe = policy.choose_draft(DraftPolicyRequest{.slot_idx = 0U}, nullptr);
    EXPECT_EQ(probe.source, DraftSource::Neural);
    EXPECT_TRUE(probe.is_probe);
    EXPECT_EQ(probe.target_k, cfg.probe_draft_len);

    // Feed high acceptance after probe -> adaptive K recovers automatically.
    for (int step = 0; step < 6; ++step) {
        ASSERT_EQ(policy.observe_step(PolicyStepObservation{
                      .slot_idx = 0U,
                      .source = DraftSource::Neural,
                      .drafted_tokens = 2,
                      .accepted_tokens = 2,
                      .drafter_ms = 2.0F,
                      .verify_ms = 10.0F,
                      .grammar_mutated = false,
                  }),
                  WARP_OK);
    }
    const DraftDecision recovered =
        policy.choose_draft(DraftPolicyRequest{.slot_idx = 0U}, nullptr);
    EXPECT_EQ(recovered.source, DraftSource::Neural);
    EXPECT_FALSE(recovered.is_probe);
    EXPECT_GE(recovered.target_k, 3);

    // Batch scaling: larger active_batch_size reduces target_k.
    const DraftDecision b1 =
        policy.choose_draft(DraftPolicyRequest{.slot_idx = 0U, .active_batch_size = 1}, nullptr);
    const DraftDecision b8 =
        policy.choose_draft(DraftPolicyRequest{.slot_idx = 0U, .active_batch_size = 8}, nullptr);
    EXPECT_GT(b1.target_k, b8.target_k);

    // HYBRID_ELASTIC has a strictly lower break-even tau than FULL_RESIDENT.
    DraftPolicyConfig low_tau_full = cfg;
    low_tau_full.initial_tau_neural = 0.14F;
    low_tau_full.is_hybrid_elastic = false;
    DraftPolicy full_policy(low_tau_full);

    DraftPolicyConfig low_tau_hybrid = low_tau_full;
    low_tau_hybrid.is_hybrid_elastic = true;
    DraftPolicy hybrid_policy(low_tau_hybrid);

    const DraftDecision full_dec =
        full_policy.choose_draft(DraftPolicyRequest{.slot_idx = 0U}, nullptr);
    const DraftDecision hybrid_dec =
        hybrid_policy.choose_draft(DraftPolicyRequest{.slot_idx = 0U}, nullptr);
    EXPECT_EQ(full_dec.target_k, 0);
    EXPECT_GE(hybrid_dec.target_k, 1);

    // reset() and reconfigure() clear state cleanly.
    policy.reset();
    EXPECT_EQ(policy.stats().verify_steps, 0ULL);
    EXPECT_FLOAT_EQ(policy.slot_snapshot(0U).tau_neural_ewma, cfg.initial_tau_neural);
    DraftPolicyConfig reconf = cfg;
    reconf.mode = WARP_SPECULATIVE_SUFFIX_ONLY;
    ASSERT_EQ(policy.reconfigure(reconf), WARP_OK);
    EXPECT_EQ(policy.config().mode, WARP_SPECULATIVE_SUFFIX_ONLY);
}

TEST(SpeculativeCoreTest, DraftPolicyGrammarMutatedExclusionAndNegativeControl) {
    DraftPolicyConfig cfg{};
    cfg.mode = WARP_SPECULATIVE_ENABLED;
    cfg.max_seq_slots = 4;
    cfg.ewma_alpha = 0.30F;
    cfg.initial_tau_neural = 0.72F;
    cfg.initial_tau_suffix = 0.68F;
    DraftPolicy guarded_policy(cfg);
    DraftPolicy negative_control_policy(cfg);

    const SlotPolicySnapshot before = guarded_policy.slot_snapshot(0U);
    ASSERT_TRUE(before.valid);

    for (int i = 0; i < 10; ++i) {
        ASSERT_EQ(guarded_policy.observe_step(PolicyStepObservation{
                      .slot_idx = 0U,
                      .source = DraftSource::Neural,
                      .drafted_tokens = 4,
                      .accepted_tokens = 0,
                      .drafter_ms = 8.0F,
                      .verify_ms = 25.0F,
                      .grammar_mutated = true,
                  }),
                  WARP_OK);
        ASSERT_EQ(guarded_policy.observe_step(PolicyStepObservation{
                      .slot_idx = 0U,
                      .source = DraftSource::Suffix,
                      .drafted_tokens = 4,
                      .accepted_tokens = 0,
                      .drafter_ms = 0.1F,
                      .verify_ms = 25.0F,
                      .grammar_mutated = true,
                  }),
                  WARP_OK);
    }

    // EWMA acceptance rates, timing EWMAs, and adaptive K must remain bit-for-bit untouched.
    const SlotPolicySnapshot after = guarded_policy.slot_snapshot(0U);
    EXPECT_FLOAT_EQ(after.tau_neural_ewma, before.tau_neural_ewma);
    EXPECT_FLOAT_EQ(after.tau_suffix_ewma, before.tau_suffix_ewma);
    EXPECT_EQ(after.adaptive_neural_k, before.adaptive_neural_k);
    EXPECT_FLOAT_EQ(after.neural_drafter_ms_per_step, before.neural_drafter_ms_per_step);
    EXPECT_FLOAT_EQ(after.verify_step_ms, before.verify_step_ms);

    // Raw telemetry counters still record every step and grammar-mutated window.
    const SpeculativeStepStats stats = guarded_policy.stats();
    EXPECT_EQ(stats.verify_steps, 20ULL);
    EXPECT_EQ(stats.draft_tokens, 80ULL);
    EXPECT_EQ(stats.accepted_tokens, 0ULL);
    EXPECT_EQ(stats.suffix_hits, 10ULL);
    EXPECT_EQ(stats.grammar_mutated_windows, 20ULL);

    // Negative control: mutating grammar_mutated -> false MUST drop tau and shrink adaptive K.
    for (int i = 0; i < 10; ++i) {
        ASSERT_EQ(negative_control_policy.observe_step(PolicyStepObservation{
                      .slot_idx = 0U,
                      .source = DraftSource::Neural,
                      .drafted_tokens = 4,
                      .accepted_tokens = 0,
                      .drafter_ms = 8.0F,
                      .verify_ms = 25.0F,
                      .grammar_mutated = false,
                  }),
                  WARP_OK);
    }
    const SlotPolicySnapshot neg_after = negative_control_policy.slot_snapshot(0U);
    EXPECT_LT(neg_after.tau_neural_ewma, before.tau_neural_ewma - 0.50F);
    EXPECT_EQ(neg_after.adaptive_neural_k, 0);
    EXPECT_EQ(negative_control_policy.stats().grammar_mutated_windows, 0ULL);
}

TEST(SpeculativeCoreTest, BatchDraftBudgetAllocator) {
    const auto check_case = [](std::span<const int> req, int max_rows,
                               std::span<const int> expected) {
        std::vector<int> granted(req.size(), -999);
        ASSERT_EQ(allocate_batch_draft_budgets(req, max_rows, granted), WARP_OK);
        int total_rows = 0;
        for (size_t i = 0U; i < req.size(); ++i) {
            EXPECT_EQ(granted[i], expected[i]);
            EXPECT_GE(granted[i], 0);
            EXPECT_LE(granted[i], kMaxSpecDraftTokens);
            EXPECT_LE(granted[i], req[i]);
            total_rows += 1 + granted[i];
        }
        EXPECT_LE(total_rows, max_rows);
    };

    check_case(std::array<int, 1>{7}, kMaxSpecBatchRows, std::array<int, 1>{7});
    check_case(std::array<int, 1>{12}, kMaxSpecBatchRows, std::array<int, 1>{7});
    check_case(std::array<int, 2>{7, 7}, kMaxSpecBatchRows, std::array<int, 2>{7, 7});
    check_case(std::array<int, 3>{7, 7, 7}, kMaxSpecBatchRows, std::array<int, 3>{5, 4, 4});
    check_case(std::array<int, 4>{7, 7, 7, 7}, kMaxSpecBatchRows, std::array<int, 4>{3, 3, 3, 3});
    check_case(std::array<int, 4>{1, 7, 7, 7}, kMaxSpecBatchRows, std::array<int, 4>{1, 4, 4, 3});
    check_case(std::array<int, 8>{4, 4, 4, 4, 4, 4, 4, 4}, kMaxSpecBatchRows,
               std::array<int, 8>{1, 1, 1, 1, 1, 1, 1, 1});
    const std::array<int, 16> req16 = {7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7};
    const std::array<int, 16> exp16 = {};
    check_case(req16, kMaxSpecBatchRows, exp16);

    // Negative / invalid input checks.
    std::array<int, 17> req17{};
    std::array<int, 17> out17{};
    out17.fill(-999);
    EXPECT_EQ(allocate_batch_draft_budgets(req17, kMaxSpecBatchRows, out17), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(out17[0], 0);

    const std::array<int, 2> neg_req = {-1, 3};
    std::array<int, 2> out2 = {-999, -999};
    EXPECT_EQ(allocate_batch_draft_budgets(neg_req, kMaxSpecBatchRows, out2), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(allocate_batch_draft_budgets(std::array<int, 1>{3}, kMaxSpecBatchRows + 1,
                                           std::span<int>(out2).subspan(0U, 1U)),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(allocate_batch_draft_budgets(std::array<int, 2>{1, 1}, kMaxSpecBatchRows,
                                           std::span<int>(out2).subspan(0U, 1U)),
              WARP_ERR_INVALID_ARG);
}

TEST(SpeculativeCoreTest, VerifyGreedyPrefixAndForcedModes) {
    // 0% acceptance.
    {
        const std::array<int32_t, 3> draft = {10, 20, 30};
        const std::array<int32_t, 4> target = {99, 20, 30, 40};
        VerifyDecision dec = make_sentinel_decision();
        ASSERT_EQ(verify_greedy_prefix(draft, target, ForcedVerifyMode::Normal, dec), WARP_OK);
        EXPECT_EQ(dec.accepted_count, 0);
        EXPECT_EQ(dec.committed_count, 1);
        EXPECT_EQ(dec.rejected_pos, 0);
        EXPECT_FALSE(dec.all_drafts_accepted);
        EXPECT_EQ(dec.committed_tokens[0], 99);
    }

    // Partial acceptance (2 of 3).
    {
        const std::array<int32_t, 3> draft = {10, 20, 30};
        const std::array<int32_t, 4> target = {10, 20, 77, 88};
        VerifyDecision dec = make_sentinel_decision();
        ASSERT_EQ(verify_greedy_prefix(draft, target, ForcedVerifyMode::Normal, dec), WARP_OK);
        EXPECT_EQ(dec.accepted_count, 2);
        EXPECT_EQ(dec.committed_count, 3);
        EXPECT_EQ(dec.rejected_pos, 2);
        EXPECT_FALSE(dec.all_drafts_accepted);
        EXPECT_EQ(dec.committed_tokens[0], 10);
        EXPECT_EQ(dec.committed_tokens[1], 20);
        EXPECT_EQ(dec.committed_tokens[2], 77);
    }

    // 100% acceptance + bonus token.
    {
        const std::array<int32_t, 3> draft = {10, 20, 30};
        const std::array<int32_t, 4> target = {10, 20, 30, 40};
        VerifyDecision dec = make_sentinel_decision();
        ASSERT_EQ(verify_greedy_prefix(draft, target, ForcedVerifyMode::Normal, dec), WARP_OK);
        EXPECT_EQ(dec.accepted_count, 3);
        EXPECT_EQ(dec.committed_count, 4);
        EXPECT_EQ(dec.rejected_pos, -1);
        EXPECT_TRUE(dec.all_drafts_accepted);
        EXPECT_EQ(dec.committed_tokens[0], 10);
        EXPECT_EQ(dec.committed_tokens[1], 20);
        EXPECT_EQ(dec.committed_tokens[2], 30);
        EXPECT_EQ(dec.committed_tokens[3], 40);

        // ForceZeroAccept overrides a 100%-matching draft.
        dec = make_sentinel_decision();
        ASSERT_EQ(verify_greedy_prefix(draft, target, ForcedVerifyMode::ForceZeroAccept, dec),
                  WARP_OK);
        EXPECT_EQ(dec.accepted_count, 0);
        EXPECT_EQ(dec.committed_count, 1);
        EXPECT_EQ(dec.rejected_pos, 0);
        EXPECT_EQ(dec.committed_tokens[0], 10);
    }

    // ForceFullAccept overrides a 0%-matching draft.
    {
        const std::array<int32_t, 3> draft = {1, 2, 3};
        const std::array<int32_t, 4> target = {9, 8, 7, 6};
        VerifyDecision dec = make_sentinel_decision();
        ASSERT_EQ(verify_greedy_prefix(draft, target, ForcedVerifyMode::ForceFullAccept, dec),
                  WARP_OK);
        EXPECT_EQ(dec.accepted_count, 3);
        EXPECT_EQ(dec.committed_count, 4);
        EXPECT_TRUE(dec.all_drafts_accepted);
        EXPECT_EQ(dec.committed_tokens[0], 1);
        EXPECT_EQ(dec.committed_tokens[1], 2);
        EXPECT_EQ(dec.committed_tokens[2], 3);
        EXPECT_EQ(dec.committed_tokens[3], 6);
    }

    // Negative validation checks.
    VerifyDecision dec = make_sentinel_decision();
    EXPECT_EQ(verify_greedy_prefix(std::array<int32_t, 2>{1, 2}, std::array<int32_t, 2>{1, 2},
                                   ForcedVerifyMode::Normal, dec),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(dec.committed_count, 0);
    EXPECT_EQ(verify_greedy_prefix(std::array<int32_t, 1>{-1}, std::array<int32_t, 2>{1, 2},
                                   ForcedVerifyMode::Normal, dec),
              WARP_ERR_INVALID_ARG);
}

TEST(SpeculativeCoreTest, VerifyStochasticGrammarMaskAndMonteCarloInvariance) {
    // 1) Masked softmax + zero-leak grammar verification.
    const std::array<float, 6> raw_logits = {3.0F, 2.5F, 1.0F, 0.5F, -0.2F, 4.0F};
    // Allow only tokens {1, 3, 4}; forbid {0, 2, 5}.
    const std::array<uint32_t, 1> mask = {(1U << 1U) | (1U << 3U) | (1U << 4U)};
    std::array<float, 6> masked_p{};
    masked_p.fill(-999.0F);
    ASSERT_EQ(compute_masked_softmax_probs(raw_logits, 0.8F, mask, masked_p), WARP_OK);
    EXPECT_FLOAT_EQ(masked_p[0], 0.0F);
    EXPECT_FLOAT_EQ(masked_p[2], 0.0F);
    EXPECT_FLOAT_EQ(masked_p[5], 0.0F);
    EXPECT_GT(masked_p[1], 0.0F);
    EXPECT_GT(masked_p[3], 0.0F);
    EXPECT_GT(masked_p[4], 0.0F);

    std::array<float, 12> target_rows{};
    std::copy(masked_p.begin(), masked_p.end(), target_rows.begin());
    std::copy(masked_p.begin(), masked_p.end(), target_rows.begin() + 6);
    const std::array<int32_t, 1> forbidden_draft = {5};
    for (uint64_t step = 0ULL; step < 5000ULL; ++step) {
        const std::array<float, 1> u_acc = {philox_uniform_f32(111ULL, step * 2ULL)};
        const float u_res = philox_uniform_f32(111ULL, (step * 2ULL) + 1ULL);
        VerifyDecision dec = make_sentinel_decision();
        ASSERT_EQ(verify_stochastic_prefix(
                      StochasticVerifyParams{
                          .draft_tokens = forbidden_draft,
                          .target_probs = target_rows,
                          .draft_probs = {},
                          .vocab_size = 6,
                          .accept_uniforms = u_acc,
                          .resample_uniform = u_res,
                          .forced_mode = ForcedVerifyMode::Normal,
                      },
                      dec),
                  WARP_OK);
        EXPECT_EQ(dec.accepted_count, 0);
        const int32_t emitted = dec.committed_tokens[0];
        EXPECT_TRUE(emitted == 1 || emitted == 3 || emitted == 4);
    }

    // 2) Monte Carlo distributional invariance for BOTH point-mass (q = delta) and full q.
    constexpr int kVocab = 6;
    constexpr uint64_t kTrials = 200000ULL;
    // Chi-square critical value for df = 5 at alpha = 0.001 is 20.515.
    constexpr double kChiSqThreshold = 20.52;
    constexpr double kTvdThreshold = 0.005;

    const std::array<float, kVocab> target_p = {0.05F, 0.10F, 0.25F, 0.30F, 0.20F, 0.10F};
    const std::array<float, kVocab> draft_q = {0.35F, 0.25F, 0.10F, 0.05F, 0.15F, 0.10F};
    std::array<float, kVocab * 2> two_row_p{};
    std::copy(target_p.begin(), target_p.end(), two_row_p.begin());
    std::copy(target_p.begin(), target_p.end(), two_row_p.begin() + kVocab);

    // 2a) Point-mass q = delta_{d} with fixed skewed draft token d = 0 (p(0) = 0.05).
    std::array<uint64_t, kVocab> point_counts{};
    const std::array<int32_t, 1> fixed_draft = {0};
    for (uint64_t t = 0ULL; t < kTrials; ++t) {
        const std::array<float, 1> u_acc = {philox_uniform_f32(42ULL, t * 2ULL)};
        const float u_res = philox_uniform_f32(42ULL, (t * 2ULL) + 1ULL);
        VerifyDecision dec{};
        ASSERT_EQ(verify_stochastic_prefix(
                      StochasticVerifyParams{
                          .draft_tokens = fixed_draft,
                          .target_probs = two_row_p,
                          .draft_probs = {},
                          .vocab_size = kVocab,
                          .accept_uniforms = u_acc,
                          .resample_uniform = u_res,
                          .forced_mode = ForcedVerifyMode::Normal,
                      },
                      dec),
                  WARP_OK);
        ++point_counts[static_cast<size_t>(dec.committed_tokens[0])];
    }
    const DistributionDistance point_dist =
        compute_distribution_distance(point_counts, kTrials, target_p);
    EXPECT_LT(point_dist.tvd, kTvdThreshold);
    EXPECT_LT(point_dist.chi_square, kChiSqThreshold);

    // 2b) Full draft distribution q with min(1, p'/q) and residual norm(max(0, p' - q)).
    std::array<uint64_t, kVocab> full_counts{};
    for (uint64_t t = 0ULL; t < kTrials; ++t) {
        const float u_draft = philox_uniform_f32(99ULL, t * 3ULL);
        const std::array<int32_t, 1> sampled_draft = {sample_ref_categorical(draft_q, u_draft)};
        const std::array<float, 1> u_acc = {philox_uniform_f32(99ULL, (t * 3ULL) + 1ULL)};
        const float u_res = philox_uniform_f32(99ULL, (t * 3ULL) + 2ULL);
        VerifyDecision dec{};
        ASSERT_EQ(verify_stochastic_prefix(
                      StochasticVerifyParams{
                          .draft_tokens = sampled_draft,
                          .target_probs = two_row_p,
                          .draft_probs = draft_q,
                          .vocab_size = kVocab,
                          .accept_uniforms = u_acc,
                          .resample_uniform = u_res,
                          .forced_mode = ForcedVerifyMode::Normal,
                      },
                      dec),
                  WARP_OK);
        ++full_counts[static_cast<size_t>(dec.committed_tokens[0])];
    }
    const DistributionDistance full_dist =
        compute_distribution_distance(full_counts, kTrials, target_p);
    EXPECT_LT(full_dist.tvd, kTvdThreshold);
    EXPECT_LT(full_dist.chi_square, kChiSqThreshold);

    // 2c) Negative control (red control): comparing emitted counts against draft_q MUST fail.
    const DistributionDistance red_dist =
        compute_distribution_distance(full_counts, kTrials, draft_q);
    EXPECT_GT(red_dist.tvd, 0.25);
    EXPECT_GT(red_dist.chi_square, 1000.0);

    // 3) ForcedVerifyMode checks on stochastic verification.
    const std::array<int32_t, 1> force_zero_draft = {2};
    const std::array<float, 1> force_zero_u = {0.0F};
    VerifyDecision dec = make_sentinel_decision();
    ASSERT_EQ(verify_stochastic_prefix(
                  StochasticVerifyParams{
                      .draft_tokens = force_zero_draft,
                      .target_probs = two_row_p,
                      .draft_probs = draft_q,
                      .vocab_size = kVocab,
                      .accept_uniforms = force_zero_u,
                      .resample_uniform = 0.5F,
                      .forced_mode = ForcedVerifyMode::ForceZeroAccept,
                  },
                  dec),
              WARP_OK);
    EXPECT_EQ(dec.accepted_count, 0);
    EXPECT_EQ(dec.committed_count, 1);

    const std::array<int32_t, 1> force_full_draft = {0};
    const std::array<float, 1> force_full_u = {0.9999F};
    dec = make_sentinel_decision();
    ASSERT_EQ(verify_stochastic_prefix(
                  StochasticVerifyParams{
                      .draft_tokens = force_full_draft,
                      .target_probs = two_row_p,
                      .draft_probs = draft_q,
                      .vocab_size = kVocab,
                      .accept_uniforms = force_full_u,
                      .resample_uniform = 0.5F,
                      .forced_mode = ForcedVerifyMode::ForceFullAccept,
                  },
                  dec),
              WARP_OK);
    EXPECT_EQ(dec.accepted_count, 1);
    EXPECT_EQ(dec.committed_count, 2);
    EXPECT_TRUE(dec.all_drafts_accepted);
}

TEST(SpeculativeCoreTest, ConcurrentMultiThreadedTsanStress) {
    constexpr int kThreads = 4;
    constexpr int kIterations = 250;

    for (const bool is_hybrid : {false, true}) {
        SuffixDrafterConfig suffix_cfg{};
        suffix_cfg.max_seq_slots = kThreads + 1;
        suffix_cfg.max_nodes_per_slot = 2048U;
        SuffixDrafter drafter(suffix_cfg);

        DraftPolicyConfig policy_cfg{};
        policy_cfg.mode = WARP_SPECULATIVE_ENABLED;
        policy_cfg.max_seq_slots = kThreads + 1;
        policy_cfg.is_hybrid_elastic = is_hybrid;
        DraftPolicy policy(policy_cfg);

        {
            std::vector<std::jthread> workers;
            workers.reserve(static_cast<size_t>(kThreads));
            for (int tid = 0; tid < kThreads; ++tid) {
                workers.emplace_back([&, tid]() {
                    const auto private_slot = static_cast<size_t>(tid);
                    const auto shared_slot = static_cast<size_t>(kThreads);
                    ASSERT_EQ(drafter.reset_slot(private_slot), WARP_OK);

                    std::array<int32_t, 8> chunk{};
                    for (int iter = 0; iter < kIterations; ++iter) {
                        for (size_t i = 0U; i < chunk.size(); ++i) {
                            chunk[i] = static_cast<int32_t>((tid * 100) +
                                                            ((iter + static_cast<int>(i)) % 12));
                        }
                        ASSERT_EQ(drafter.ingest_tokens(private_slot, chunk), WARP_OK);
                        if ((iter % 3) == 0) {
                            ASSERT_EQ(drafter.ingest_tokens(shared_slot, chunk), WARP_OK);
                        } else if ((iter % 17) == 0) {
                            ASSERT_EQ(drafter.reset_slot(shared_slot), WARP_OK);
                        }

                        const DraftDecision priv_dec = policy.choose_draft(
                            DraftPolicyRequest{
                                .slot_idx = private_slot,
                                .max_draft_len = kMaxSpecDraftTokens,
                                .active_batch_size = kThreads,
                            },
                            &drafter);
                        EXPECT_GE(priv_dec.target_k, 0);
                        EXPECT_LE(priv_dec.target_k, kMaxSpecDraftTokens);

                        DraftProposal shared_prop{};
                        (void)drafter.propose(shared_slot, 4, shared_prop);
                        EXPECT_GE(shared_prop.draft_len, 0);
                        EXPECT_LE(shared_prop.draft_len, 4);

                        const bool mutated = (iter % 5) == 0;
                        const int drafted = std::max(1, priv_dec.target_k);
                        const int accepted = mutated ? 0 : (iter % (drafted + 1));
                        ASSERT_EQ(
                            policy.observe_step(PolicyStepObservation{
                                .slot_idx = private_slot,
                                .source = priv_dec.source == DraftSource::None ? DraftSource::Neural
                                                                               : priv_dec.source,
                                .drafted_tokens = drafted,
                                .accepted_tokens = accepted,
                                .drafter_ms = 1.2F,
                                .verify_ms = 11.0F,
                                .grammar_mutated = mutated,
                            }),
                            WARP_OK);

                        const SlotPolicySnapshot snap = policy.slot_snapshot(private_slot);
                        EXPECT_TRUE(snap.valid);
                    }
                });
            }
        }

        const SpeculativeStepStats final_stats = policy.stats();
        EXPECT_EQ(final_stats.verify_steps, static_cast<uint64_t>(kThreads * kIterations));
        EXPECT_EQ(final_stats.grammar_mutated_windows,
                  static_cast<uint64_t>(kThreads * (kIterations / 5)));
    }
}

TEST(SpeculativeCoreTest, DraftPolicyReconfigureClampAndSuffixProbeRetention) {
    SuffixDrafterConfig suffix_cfg{};
    suffix_cfg.max_seq_slots = 4;
    suffix_cfg.max_nodes_per_slot = 2048U;
    SuffixDrafter suffix(suffix_cfg);

    // Slot 0: 3-token suffix match with 7-token continuation [13, 14, 15, 16, 17, 18, 99]
    // (capped at floor(1.5 * 3) = 4 under default max_spec_factor).
    ASSERT_EQ(suffix.reset_slot(0U), WARP_OK);
    const std::vector<int32_t> long_repeat = {
        10, 11, 12, 13, 14, 15, 16, 17, 18, 99, 10, 11, 12,
    };
    ASSERT_EQ(suffix.ingest_tokens(0U, long_repeat), WARP_OK);

    // Slot 1: shorter suffix match (match_len=2, continuation [202, 999, 998], draft_len=3)
    // that loses to strong Neural (neural_k >= 4) when prefer_suffix is evaluated.
    ASSERT_EQ(suffix.reset_slot(1U), WARP_OK);
    const std::vector<int32_t> weak_repeat = {200, 201, 202, 999, 998, 200, 201};
    ASSERT_EQ(suffix.ingest_tokens(1U, weak_repeat), WARP_OK);

    // 1) Reconfigure shrinking max_draft_tokens (synchronous + concurrent TOCTOU race).
    {
        DraftPolicyConfig cfg_large{};
        cfg_large.mode = WARP_SPECULATIVE_SUFFIX_ONLY;
        cfg_large.max_seq_slots = 2;
        cfg_large.max_draft_tokens = kMaxSpecDraftTokens;
        cfg_large.probe_draft_len = 1;

        DraftPolicyConfig cfg_small = cfg_large;
        cfg_small.max_draft_tokens = 2;

        DraftPolicy policy(cfg_large);
        const DraftDecision before =
            policy.choose_draft(DraftPolicyRequest{.slot_idx = 0U}, &suffix);
        EXPECT_EQ(before.source, DraftSource::Suffix);
        EXPECT_EQ(before.target_k, 4);

        ASSERT_EQ(policy.reconfigure(cfg_small), WARP_OK);
        const DraftDecision after =
            policy.choose_draft(DraftPolicyRequest{.slot_idx = 0U}, &suffix);
        EXPECT_EQ(after.source, DraftSource::Suffix);
        EXPECT_EQ(after.target_k, 2);
        EXPECT_EQ(after.suffix_proposal.draft_len, 2);

        // Concurrent TOCTOU race: cfg_large_suppressed queries suffix with max_k=7 under Lock 1
        // but never emits Suffix under Lock 2 (tau=0 < min_tau, huge probe interval), whereas
        // cfg_small_enabled emits Suffix with max_k=2. Any returned Suffix decision MUST be <= 2.
        DraftPolicyConfig cfg_large_suppressed = cfg_large;
        cfg_large_suppressed.initial_tau_suffix = 0.0F;
        cfg_large_suppressed.suffix_min_tau_ewma = 0.25F;
        cfg_large_suppressed.probe_interval_steps = 1000000U;

        DraftPolicyConfig cfg_small_enabled = cfg_small;
        cfg_small_enabled.initial_tau_suffix = 0.90F;
        cfg_small_enabled.suffix_min_tau_ewma = 0.25F;
        cfg_small_enabled.probe_interval_steps = 1000000U;

        ASSERT_EQ(policy.reconfigure(cfg_large_suppressed), WARP_OK);
        std::atomic<bool> done{false};
        std::jthread reconfig_worker([&]() {
            for (int iter = 0; iter < 400; ++iter) {
                ASSERT_EQ(policy.reconfigure(cfg_small_enabled), WARP_OK);
                ASSERT_EQ(policy.reconfigure(cfg_large_suppressed), WARP_OK);
            }
            done.store(true, std::memory_order_release);
        });
        while (!done.load(std::memory_order_acquire)) {
            const DraftDecision dec = policy.choose_draft(
                DraftPolicyRequest{.slot_idx = 0U, .max_draft_len = kMaxSpecDraftTokens}, &suffix);
            if (dec.source == DraftSource::Suffix) {
                EXPECT_LE(dec.target_k, 2);
                EXPECT_LE(dec.suffix_proposal.draft_len, 2);
            }
        }
    }

    // 2) Suffix recovery probe counter stays saturated while !prefer_suffix and resets only when
    //    DraftSource::Suffix is actually selected.
    {
        DraftPolicyConfig cfg{};
        cfg.mode = WARP_SPECULATIVE_ENABLED;
        cfg.max_seq_slots = 2;
        cfg.has_neural_drafter = true;
        cfg.initial_tau_neural = 0.75F;
        cfg.initial_tau_suffix = 0.10F;
        cfg.suffix_min_tau_ewma = 0.25F;
        cfg.probe_interval_steps = 3U;
        DraftPolicy policy(cfg);

        for (uint32_t step = 1U; step <= cfg.probe_interval_steps + 2U; ++step) {
            const DraftDecision dec =
                policy.choose_draft(DraftPolicyRequest{.slot_idx = 1U}, &suffix);
            EXPECT_EQ(dec.source, DraftSource::Neural);
            EXPECT_FALSE(dec.is_probe);
            EXPECT_EQ(policy.slot_snapshot(1U).suffix_backoff_steps,
                      std::min(step, cfg.probe_interval_steps));
        }

        // Once Neural is forbidden, prefer_suffix becomes true and the pending suffix probe fires
        // immediately, resetting suffix_backoff_steps to 0.
        const DraftDecision probe = policy.choose_draft(
            DraftPolicyRequest{.slot_idx = 1U, .grammar_forbids_neural = true}, &suffix);
        EXPECT_EQ(probe.source, DraftSource::Suffix);
        EXPECT_TRUE(probe.is_probe);
        EXPECT_EQ(probe.target_k, 3);
        EXPECT_EQ(probe.suffix_proposal.token_ids[0], 202);
        EXPECT_EQ(probe.suffix_proposal.token_ids[1], 999);
        EXPECT_EQ(probe.suffix_proposal.token_ids[2], 998);
        EXPECT_EQ(policy.slot_snapshot(1U).suffix_backoff_steps, 0U);

        // Subsequent step starts a fresh backoff window (does not re-probe immediately).
        const DraftDecision post_probe = policy.choose_draft(
            DraftPolicyRequest{.slot_idx = 1U, .grammar_forbids_neural = true}, &suffix);
        EXPECT_EQ(post_probe.source, DraftSource::None);
        EXPECT_EQ(post_probe.target_k, 0);
        EXPECT_EQ(policy.slot_snapshot(1U).suffix_backoff_steps, 1U);
    }
}

TEST(SpeculativeCoreTest, SuffixDrafterLargeMaxSpecFactorClampsWithoutOverflow) {
    const std::vector<int32_t> prompt = {
        10, 11, 12, 13, 14, 15, 16, 17, 18, 99, 10, 11, 12,
    };

    SuffixDrafterConfig cfg{};
    cfg.max_seq_slots = 2;
    cfg.max_nodes_per_slot = 2048U;
    cfg.max_depth = 16;
    cfg.min_match_len = 2;
    cfg.max_spec_tokens = kMaxSpecDraftTokens;
    cfg.max_spec_factor = 1.0e20F;
    ASSERT_EQ(validate_suffix_drafter_config(cfg), WARP_OK);

    SuffixDrafter drafter(cfg);
    ASSERT_EQ(drafter.reset_slot(0U), WARP_OK);
    ASSERT_EQ(drafter.ingest_tokens(0U, prompt), WARP_OK);

    DraftProposal prop = make_sentinel_proposal();
    ASSERT_TRUE(drafter.propose(0U, kMaxSpecDraftTokens, prop));
    EXPECT_EQ(prop.source, DraftSource::Suffix);
    ASSERT_EQ(prop.draft_len, kMaxSpecDraftTokens);
    for (int i = 0; i < 6; ++i) {
        EXPECT_EQ(prop.token_ids[static_cast<size_t>(i)], 13 + i);
    }
    EXPECT_EQ(prop.token_ids[6], 99);

    prop = make_sentinel_proposal();
    ASSERT_TRUE(drafter.propose(0U, 4, prop));
    ASSERT_EQ(prop.draft_len, 4);
    EXPECT_EQ(prop.token_ids[0], 13);
    EXPECT_EQ(prop.token_ids[3], 16);
}

TEST(SpeculativeCoreTest, SpeculativeDrafterCapabilityDefaults) {
    class MinimalDrafter final : public SpeculativeDrafter {
      public:
        [[nodiscard]] int max_draft_tokens() const noexcept override { return 4; }
        [[nodiscard]] bool is_ready() const noexcept override { return true; }
        [[nodiscard]] uint64_t vram_bytes() const noexcept override { return 1024ULL; }
        [[nodiscard]] warp_status_t set_enabled(bool /*enabled*/) noexcept override {
            return WARP_OK;
        }
    };

    EXPECT_EQ(kMaxSpecSparseTopK, 16);
    const MinimalDrafter drafter{};
    EXPECT_EQ(drafter.max_draft_tokens(), 4);
    EXPECT_TRUE(drafter.is_ready());
    EXPECT_EQ(drafter.vram_bytes(), 1024ULL);
    EXPECT_EQ(drafter.pinned_bytes(), 0ULL);
    EXPECT_EQ(drafter.cost_model(), DraftCostModel::AutoregressiveLinear);
    EXPECT_TRUE(drafter.requires_target_x_norm());
    EXPECT_FALSE(drafter.uses_layer_taps());
    EXPECT_FALSE(drafter.provides_draft_distributions());
    EXPECT_FALSE(drafter.provides_sparse_topk_distributions());
}

TEST(SpeculativeCoreTest, DraftPolicyFixedBlockCostModelAndSuffixCascade) {
    // 1) Config validation for new FixedBlock / suffix override fields.
    {
        DraftPolicyConfig bad{};
        bad.neural_cost_model = static_cast<DraftCostModel>(99U);
        EXPECT_EQ(validate_draft_policy_config(bad), WARP_ERR_INVALID_ARG);
    }
    {
        DraftPolicyConfig bad{};
        bad.suffix_override_min_len = -1;
        EXPECT_EQ(validate_draft_policy_config(bad), WARP_ERR_INVALID_ARG);
    }

    // 2) FixedBlock never shrinks target_k to intermediate widths (1..6) across tau or batch size.
    constexpr std::array<float, 8> kTauSweep = {0.95F, 0.70F, 0.45F, 0.25F,
                                                0.15F, 0.11F, 0.08F, 0.00F};
    constexpr std::array<int, 4> kBatchSweep = {1, 2, 4, 8};
    for (const float tau : kTauSweep) {
        for (const int batch : kBatchSweep) {
            DraftPolicyConfig cfg{};
            cfg.mode = WARP_SPECULATIVE_ENABLED;
            cfg.max_seq_slots = 2;
            cfg.max_draft_tokens = kMaxSpecDraftTokens;
            cfg.neural_cost_model = DraftCostModel::FixedBlock;
            cfg.initial_tau_neural = tau;
            cfg.default_neural_drafter_ms_per_step = 1.0F;
            cfg.default_verify_step_ms = 10.0F;
            ASSERT_EQ(validate_draft_policy_config(cfg), WARP_OK);

            DraftPolicy policy(cfg);
            const DraftDecision dec = policy.choose_draft(
                DraftPolicyRequest{
                    .slot_idx = 0U,
                    .max_draft_len = kMaxSpecDraftTokens,
                    .active_batch_size = batch,
                },
                nullptr);
            EXPECT_TRUE(dec.target_k == 0 || dec.target_k == kMaxSpecDraftTokens)
                << "FixedBlock emitted partial target_k=" << dec.target_k << " for tau=" << tau
                << ", batch=" << batch;
        }
    }

    // Respects caller request cap min(cfg.max_draft_tokens, req.max_draft_len) cleanly.
    {
        DraftPolicyConfig cfg{};
        cfg.mode = WARP_SPECULATIVE_ENABLED;
        cfg.max_seq_slots = 2;
        cfg.max_draft_tokens = kMaxSpecDraftTokens;
        cfg.neural_cost_model = DraftCostModel::FixedBlock;
        cfg.initial_tau_neural = 0.70F;
        DraftPolicy policy(cfg);

        const DraftDecision capped = policy.choose_draft(
            DraftPolicyRequest{.slot_idx = 0U, .max_draft_len = 4, .active_batch_size = 1},
            nullptr);
        EXPECT_EQ(capped.source, DraftSource::Neural);
        EXPECT_EQ(capped.target_k, 4);
    }

    // 3) Per-step drafter latency EWMA (NOT divided by drafted_tokens), backoff, full-width probe,
    //    recovery, and strict exclusion of grammar-mutated windows.
    {
        DraftPolicyConfig cfg{};
        cfg.mode = WARP_SPECULATIVE_ENABLED;
        cfg.max_seq_slots = 2;
        cfg.max_draft_tokens = kMaxSpecDraftTokens;
        cfg.neural_cost_model = DraftCostModel::FixedBlock;
        cfg.ewma_alpha = 0.50F;
        cfg.initial_tau_neural = 0.70F;
        cfg.default_neural_drafter_ms_per_step = 1.0F;
        cfg.default_verify_step_ms = 10.0F;
        cfg.probe_interval_steps = 4U;
        cfg.probe_draft_len = 2;
        DraftPolicy policy(cfg);

        ASSERT_EQ(policy.observe_step(PolicyStepObservation{
                      .slot_idx = 0U,
                      .source = DraftSource::Neural,
                      .drafted_tokens = 7,
                      .accepted_tokens = 4,
                      .drafter_ms = 0.80F,
                      .verify_ms = 10.0F,
                      .grammar_mutated = false,
                  }),
                  WARP_OK);
        // EWMA = 0.5 * 1.0 + 0.5 * 0.80 = 0.90 (would be ~0.557 if wrongly divided by 7).
        EXPECT_NEAR(policy.slot_snapshot(0U).neural_drafter_ms_per_step, 0.90F, 1.0e-5F);
        EXPECT_EQ(policy.slot_snapshot(0U).adaptive_neural_k, kMaxSpecDraftTokens);

        // Grammar-mutated windows must leave FixedBlock EWMAs and adaptive_neural_k untouched.
        const SlotPolicySnapshot before_grammar = policy.slot_snapshot(0U);
        for (int i = 0; i < 10; ++i) {
            ASSERT_EQ(policy.observe_step(PolicyStepObservation{
                          .slot_idx = 0U,
                          .source = DraftSource::Neural,
                          .drafted_tokens = 7,
                          .accepted_tokens = 0,
                          .drafter_ms = 9.0F,
                          .verify_ms = 30.0F,
                          .grammar_mutated = true,
                      }),
                      WARP_OK);
        }
        const SlotPolicySnapshot after_grammar = policy.slot_snapshot(0U);
        EXPECT_FLOAT_EQ(after_grammar.tau_neural_ewma, before_grammar.tau_neural_ewma);
        EXPECT_FLOAT_EQ(after_grammar.neural_drafter_ms_per_step,
                        before_grammar.neural_drafter_ms_per_step);
        EXPECT_FLOAT_EQ(after_grammar.verify_step_ms, before_grammar.verify_step_ms);
        EXPECT_EQ(after_grammar.adaptive_neural_k, before_grammar.adaptive_neural_k);
        EXPECT_EQ(policy.stats().grammar_mutated_windows, 10ULL);

        // Drive acceptance rate down until block drafter enters backoff.
        for (int i = 0; i < 10; ++i) {
            ASSERT_EQ(policy.observe_step(PolicyStepObservation{
                          .slot_idx = 0U,
                          .source = DraftSource::Neural,
                          .drafted_tokens = 7,
                          .accepted_tokens = 0,
                          .drafter_ms = 0.80F,
                          .verify_ms = 10.0F,
                          .grammar_mutated = false,
                      }),
                      WARP_OK);
        }
        EXPECT_EQ(policy.slot_snapshot(0U).adaptive_neural_k, 0);

        for (uint32_t s = 1U; s < cfg.probe_interval_steps; ++s) {
            const DraftDecision backed_off =
                policy.choose_draft(DraftPolicyRequest{.slot_idx = 0U}, nullptr);
            EXPECT_EQ(backed_off.source, DraftSource::None);
            EXPECT_EQ(backed_off.target_k, 0);
            EXPECT_FALSE(backed_off.is_probe);
        }

        // Recovery probe must use full block width (7), NOT probe_draft_len (2).
        const DraftDecision probe =
            policy.choose_draft(DraftPolicyRequest{.slot_idx = 0U}, nullptr);
        EXPECT_EQ(probe.source, DraftSource::Neural);
        EXPECT_TRUE(probe.is_probe);
        EXPECT_EQ(probe.target_k, kMaxSpecDraftTokens);
        EXPECT_NE(probe.target_k, cfg.probe_draft_len);

        // High acceptance recovers to steady full-width block drafting.
        for (int i = 0; i < 4; ++i) {
            ASSERT_EQ(policy.observe_step(PolicyStepObservation{
                          .slot_idx = 0U,
                          .source = DraftSource::Neural,
                          .drafted_tokens = 7,
                          .accepted_tokens = 5,
                          .drafter_ms = 0.80F,
                          .verify_ms = 10.0F,
                          .grammar_mutated = false,
                      }),
                      WARP_OK);
        }
        const DraftDecision recovered =
            policy.choose_draft(DraftPolicyRequest{.slot_idx = 0U}, nullptr);
        EXPECT_EQ(recovered.source, DraftSource::Neural);
        EXPECT_FALSE(recovered.is_probe);
        EXPECT_EQ(recovered.target_k, kMaxSpecDraftTokens);
    }

    // 3b) FixedBlock profitability uses E[committed] = 1 + max_k * tau_neural (matching
    //     step_tau = accepted / drafted): accepting 1/7 tokens with verify_ms=5.0, drafter_ms=0.8
    //     yields E[committed]=2.0 and net_gain = (2.0 * 5.0) / 5.8 = 1.724 >= 1.02, so it stays
    //     active at target_k = 7 instead of entering false backoff.
    {
        DraftPolicyConfig cfg{};
        cfg.mode = WARP_SPECULATIVE_ENABLED;
        cfg.max_seq_slots = 2;
        cfg.max_draft_tokens = kMaxSpecDraftTokens;
        cfg.neural_cost_model = DraftCostModel::FixedBlock;
        cfg.ewma_alpha = 0.50F;
        cfg.initial_tau_neural = 1.0F / 7.0F;
        cfg.default_neural_drafter_ms_per_step = 0.80F;
        cfg.default_verify_step_ms = 5.0F;
        DraftPolicy policy(cfg);

        for (int i = 0; i < 12; ++i) {
            ASSERT_EQ(policy.observe_step(PolicyStepObservation{
                          .slot_idx = 0U,
                          .source = DraftSource::Neural,
                          .drafted_tokens = 7,
                          .accepted_tokens = 1,
                          .drafter_ms = 0.80F,
                          .verify_ms = 5.0F,
                          .grammar_mutated = false,
                      }),
                      WARP_OK);
            EXPECT_EQ(policy.slot_snapshot(0U).adaptive_neural_k, kMaxSpecDraftTokens);
            const DraftDecision dec =
                policy.choose_draft(DraftPolicyRequest{.slot_idx = 0U}, nullptr);
            EXPECT_EQ(dec.source, DraftSource::Neural);
            EXPECT_FALSE(dec.is_probe);
            EXPECT_EQ(dec.target_k, kMaxSpecDraftTokens);
        }
    }

    // 4) suffix_override_min_len cascade arbitration under FixedBlock.
    SuffixDrafterConfig suffix_cfg{};
    suffix_cfg.max_seq_slots = 4;
    suffix_cfg.max_nodes_per_slot = 2048U;
    suffix_cfg.min_token_prob = 0.40F;
    SuffixDrafter suffix(suffix_cfg);

    // Slot 0: match_len = 4 (>= kStrongSuffixMatchLen), continuation stops cleanly at draft_len = 2
    // because the 3rd token splits 4 ways (prob 0.25 < 0.40).
    ASSERT_EQ(suffix.reset_slot(0U), WARP_OK);
    const std::vector<int32_t> short_strong_match = {
        10, 11, 12, 13, 14,  15,  801, 901, 10, 11, 12, 13, 14,  15,  802, 902, 10, 11,
        12, 13, 14, 15, 803, 903, 10,  11,  12, 13, 14, 15, 804, 904, 10,  11,  12, 13,
    };
    ASSERT_EQ(suffix.ingest_tokens(0U, short_strong_match), WARP_OK);
    DraftProposal check_short{};
    ASSERT_TRUE(suffix.propose(0U, kMaxSpecDraftTokens, check_short));
    ASSERT_GE(check_short.match_len, 4);
    ASSERT_EQ(check_short.draft_len, 2);

    // Slot 1: match_len = 4 with a 6-token continuation.
    ASSERT_EQ(suffix.reset_slot(1U), WARP_OK);
    const std::vector<int32_t> long_match = {
        50, 51, 52, 53, 54, 55, 56, 57, 58, 99, 50, 51, 52, 53,
    };
    ASSERT_EQ(suffix.ingest_tokens(1U, long_match), WARP_OK);
    DraftProposal check_long{};
    ASSERT_TRUE(suffix.propose(1U, kMaxSpecDraftTokens, check_long));
    ASSERT_GE(check_long.draft_len, 5);

    {
        DraftPolicyConfig cfg{};
        cfg.mode = WARP_SPECULATIVE_ENABLED;
        cfg.max_seq_slots = 4;
        cfg.neural_cost_model = DraftCostModel::FixedBlock;
        cfg.suffix_override_min_len = 4;
        cfg.initial_tau_neural = 0.70F;
        cfg.initial_tau_suffix = 0.80F;
        DraftPolicy policy(cfg);

        // Short 2-token suffix (< 4) defers to the active 7-token block drafter.
        const DraftDecision short_dec =
            policy.choose_draft(DraftPolicyRequest{.slot_idx = 0U}, &suffix);
        EXPECT_EQ(short_dec.source, DraftSource::Neural);
        EXPECT_EQ(short_dec.target_k, kMaxSpecDraftTokens);

        // Long suffix (>= 4) wins over the block drafter.
        const DraftDecision long_dec =
            policy.choose_draft(DraftPolicyRequest{.slot_idx = 1U}, &suffix);
        EXPECT_EQ(long_dec.source, DraftSource::Suffix);
        EXPECT_GE(long_dec.target_k, 5);

        // When neural is forbidden by grammar, short suffix is still used as fallback.
        const DraftDecision fallback_grammar = policy.choose_draft(
            DraftPolicyRequest{.slot_idx = 0U, .grammar_forbids_neural = true}, &suffix);
        EXPECT_EQ(fallback_grammar.source, DraftSource::Suffix);
        EXPECT_EQ(fallback_grammar.target_k, 2);

        // When request max_draft_len < suffix_override_min_len, a free suffix matching the capped
        // neural_k is preferred over paid block drafting, while a strictly shorter suffix defers.
        const DraftDecision capped_equal =
            policy.choose_draft(DraftPolicyRequest{.slot_idx = 0U, .max_draft_len = 2}, &suffix);
        EXPECT_EQ(capped_equal.source, DraftSource::Suffix);
        EXPECT_EQ(capped_equal.target_k, 2);

        const DraftDecision capped_shorter =
            policy.choose_draft(DraftPolicyRequest{.slot_idx = 0U, .max_draft_len = 3}, &suffix);
        EXPECT_EQ(capped_shorter.source, DraftSource::Neural);
        EXPECT_EQ(capped_shorter.target_k, 3);

        const DraftDecision capped_clamped_suffix =
            policy.choose_draft(DraftPolicyRequest{.slot_idx = 1U, .max_draft_len = 3}, &suffix);
        EXPECT_EQ(capped_clamped_suffix.source, DraftSource::Suffix);
        EXPECT_EQ(capped_clamped_suffix.target_k, 3);
    }

    // When block drafter is backed off (neural_k == 0), short suffix is also used as fallback.
    {
        DraftPolicyConfig cfg{};
        cfg.mode = WARP_SPECULATIVE_ENABLED;
        cfg.max_seq_slots = 4;
        cfg.neural_cost_model = DraftCostModel::FixedBlock;
        cfg.suffix_override_min_len = 4;
        cfg.initial_tau_neural = 0.01F;
        cfg.initial_tau_suffix = 0.80F;
        DraftPolicy policy(cfg);
        ASSERT_EQ(policy.slot_snapshot(0U).adaptive_neural_k, 0);

        const DraftDecision fallback_backoff =
            policy.choose_draft(DraftPolicyRequest{.slot_idx = 0U}, &suffix);
        EXPECT_EQ(fallback_backoff.source, DraftSource::Suffix);
        EXPECT_EQ(fallback_backoff.target_k, 2);
    }

    // suffix_override_min_len = 0 preserves existing behavior (match_len >= 4 prefers Suffix).
    {
        DraftPolicyConfig cfg{};
        cfg.mode = WARP_SPECULATIVE_ENABLED;
        cfg.max_seq_slots = 4;
        cfg.neural_cost_model = DraftCostModel::FixedBlock;
        cfg.suffix_override_min_len = 0;
        cfg.initial_tau_neural = 0.70F;
        cfg.initial_tau_suffix = 0.80F;
        DraftPolicy policy(cfg);

        const DraftDecision legacy_dec =
            policy.choose_draft(DraftPolicyRequest{.slot_idx = 0U}, &suffix);
        EXPECT_EQ(legacy_dec.source, DraftSource::Suffix);
        EXPECT_EQ(legacy_dec.target_k, 2);
    }
}

TEST(SpeculativeCoreTest, VerifyStochasticSparseTopKLosslessParityAndPointMass) {
    // 1) Statistical losslessness over N = 60,000 Philox draws across varied p vs sparse q.
    {
        constexpr int kVocab = 24;
        constexpr uint64_t kTrials = 60000ULL;
        constexpr double kTvdLimit = 0.015;

        std::array<float, kVocab> target_p{};
        double p_sum = 0.0;
        for (int v = 0; v < kVocab; ++v) {
            target_p[static_cast<size_t>(v)] =
                static_cast<float>(1.0 + static_cast<double>((v * 7) % 11));
            p_sum += static_cast<double>(target_p[static_cast<size_t>(v)]);
        }
        for (float& p : target_p) {
            p = static_cast<float>(static_cast<double>(p) / p_sum);
        }

        std::array<float, kVocab * 2> two_row_p{};
        std::ranges::copy(target_p, two_row_p.begin());
        std::ranges::copy(target_p, two_row_p.begin() + kVocab);

        // Regime A: sparse Top-10 draft distribution (unsorted IDs + -1 padding, mass heavily
        // skewed relative to target_p, while 14 tokens have q(x) = 0 and p(x) > 0).
        constexpr std::array<int32_t, kMaxSpecSparseTopK> kSparseIdsA = {
            19, 3, 22, 0, 11, 7, 15, 2, 18, 5, -1, -1, -1, -1, -1, -1,
        };
        constexpr std::array<float, kMaxSpecSparseTopK> kSparseProbsA = {
            0.24F, 0.18F, 0.14F, 0.12F, 0.09F, 0.07F, 0.06F, 0.04F,
            0.03F, 0.03F, 0.0F,  0.0F,  0.0F,  0.0F,  0.0F,  0.0F,
        };
        std::array<float, kVocab> dense_q_a{};
        for (size_t m = 0U; m < 10U; ++m) {
            dense_q_a[static_cast<size_t>(kSparseIdsA[m])] = kSparseProbsA[m];
        }

        std::array<uint64_t, kVocab> counts_a{};
        const std::array<uint8_t, 1> row_counts_a = {10U};
        for (uint64_t t = 0ULL; t < kTrials; ++t) {
            const int32_t draft_tok =
                sample_ref_categorical(dense_q_a, philox_uniform_f32(8888ULL, t));
            const std::array<int32_t, 1> draft = {draft_tok};
            const VerifyDecision dec = verify_stochastic_sparse_topk_prefix(SparseTopKVerifyParams{
                .draft_tokens = draft,
                .target_probs = two_row_p,
                .draft_topk_ids = kSparseIdsA,
                .draft_topk_probs = kSparseProbsA,
                .row_topk_counts = row_counts_a,
                .max_top_k = kMaxSpecSparseTopK,
                .vocab_size = kVocab,
                .seed = 7777ULL,
                .step_idx = t,
                .forced_mode = ForcedVerifyMode::Normal,
            });
            ASSERT_GE(dec.committed_count, 1);
            ++counts_a[static_cast<size_t>(dec.committed_tokens[0])];
        }
        const DistributionDistance dist_a =
            compute_distribution_distance(counts_a, kTrials, target_p);
        EXPECT_LT(dist_a.tvd, kTvdLimit);
        // Red control: emitted distribution must clearly diverge from skewed draft q.
        const DistributionDistance red_a =
            compute_distribution_distance(counts_a, kTrials, dense_q_a);
        EXPECT_GT(red_a.tvd, 0.25);

        // Regime B: full 16-entry sparse Top-K distribution.
        constexpr std::array<int32_t, kMaxSpecSparseTopK> kSparseIdsB = {
            23, 21, 20, 17, 16, 14, 13, 12, 10, 9, 8, 6, 4, 1, 0, 19,
        };
        constexpr std::array<float, kMaxSpecSparseTopK> kSparseProbsB = {
            0.22F, 0.16F, 0.12F, 0.10F, 0.08F, 0.06F, 0.05F, 0.04F,
            0.03F, 0.03F, 0.03F, 0.02F, 0.02F, 0.02F, 0.01F, 0.01F,
        };
        std::array<float, kVocab> dense_q_b{};
        for (size_t m = 0U; m < static_cast<size_t>(kMaxSpecSparseTopK); ++m) {
            dense_q_b[static_cast<size_t>(kSparseIdsB[m])] = kSparseProbsB[m];
        }

        std::array<uint64_t, kVocab> counts_b{};
        const std::array<uint8_t, 1> row_counts_b = {static_cast<uint8_t>(kMaxSpecSparseTopK)};
        for (uint64_t t = 0ULL; t < kTrials; ++t) {
            const int32_t draft_tok =
                sample_ref_categorical(dense_q_b, philox_uniform_f32(5555ULL, t));
            const std::array<int32_t, 1> draft = {draft_tok};
            const VerifyDecision dec = verify_stochastic_sparse_topk_prefix(SparseTopKVerifyParams{
                .draft_tokens = draft,
                .target_probs = two_row_p,
                .draft_topk_ids = kSparseIdsB,
                .draft_topk_probs = kSparseProbsB,
                .row_topk_counts = row_counts_b,
                .max_top_k = kMaxSpecSparseTopK,
                .vocab_size = kVocab,
                .seed = 4444ULL,
                .step_idx = t,
                .forced_mode = ForcedVerifyMode::Normal,
            });
            ASSERT_GE(dec.committed_count, 1);
            ++counts_b[static_cast<size_t>(dec.committed_tokens[0])];
        }
        const DistributionDistance dist_b =
            compute_distribution_distance(counts_b, kTrials, target_p);
        EXPECT_LT(dist_b.tvd, kTvdLimit);
        const DistributionDistance red_b =
            compute_distribution_distance(counts_b, kTrials, dense_q_b);
        EXPECT_GT(red_b.tvd, 0.25);
    }

    // 2) Bit-exact parity with full dense verify_stochastic_prefix when q is supported on <= 16
    //    tokens across a multi-token prefix (K = 4, V = 32), plus duplicate-ID and q(d) == 0 cases.
    {
        constexpr int kDraftLen = 4;
        constexpr int kVocab = 32;
        const std::array<uint8_t, kDraftLen> row_counts = {4U, 8U, 12U, 16U};
        std::vector<int32_t> sparse_ids(static_cast<size_t>(kDraftLen * kMaxSpecSparseTopK), -1);
        std::vector<float> sparse_probs(static_cast<size_t>(kDraftLen * kMaxSpecSparseTopK), 0.0F);
        std::vector<float> dense_q(static_cast<size_t>(kDraftLen * kVocab), 0.0F);

        for (int row = 0; row < kDraftLen; ++row) {
            const int cnt = static_cast<int>(row_counts[static_cast<size_t>(row)]);
            double sum = 0.0;
            for (int m = 0; m < cnt; ++m) {
                // Intentionally unsorted token IDs.
                const int32_t id = ((row * 7) + ((cnt - 1 - m) * 2)) % kVocab;
                const float w = static_cast<float>(m + 1);
                sparse_ids[static_cast<size_t>((row * kMaxSpecSparseTopK) + m)] = id;
                sparse_probs[static_cast<size_t>((row * kMaxSpecSparseTopK) + m)] = w;
                sum += static_cast<double>(w);
            }
            for (int m = 0; m < cnt; ++m) {
                const size_t idx = static_cast<size_t>((row * kMaxSpecSparseTopK) + m);
                sparse_probs[idx] =
                    static_cast<float>(static_cast<double>(sparse_probs[idx]) / sum);
                const int32_t id = sparse_ids[idx];
                dense_q[static_cast<size_t>((row * kVocab) + id)] += sparse_probs[idx];
            }
        }

        // Mix 70% sparse support + 30% smooth background so zero-, partial-, and full-accept
        // paths are all heavily exercised across 500 trials.
        std::vector<float> target_probs(static_cast<size_t>((kDraftLen + 1) * kVocab), 0.0F);
        for (int row = 0; row <= kDraftLen; ++row) {
            double bg_sum = 0.0;
            std::array<double, kVocab> bg{};
            for (int v = 0; v < kVocab; ++v) {
                bg[static_cast<size_t>(v)] = 1.0 + static_cast<double>(((v * 5) + (row * 3)) % 13);
                bg_sum += bg[static_cast<size_t>(v)];
            }
            for (int v = 0; v < kVocab; ++v) {
                const double bg_p = bg[static_cast<size_t>(v)] / bg_sum;
                const double q_p =
                    (row < kDraftLen)
                        ? static_cast<double>(dense_q[static_cast<size_t>((row * kVocab) + v)])
                        : bg_p;
                target_probs[static_cast<size_t>((row * kVocab) + v)] =
                    static_cast<float>((0.70 * q_p) + (0.30 * bg_p));
            }
        }

        bool saw_zero_accept = false;
        bool saw_partial_accept = false;
        bool saw_full_accept = false;

        const auto expected_resample_uniform = [](uint64_t seed, uint64_t step, int accepted_count,
                                                  int draft_len) noexcept -> float {
            if (accepted_count < draft_len) {
                float u_acc = 0.0F;
                float u_res = 0.0F;
                philox_uniform_pair_f32(seed, step + static_cast<uint64_t>(accepted_count),
                                        kSpecVerifyPhiloxSalt, u_acc, u_res);
                return u_res;
            }
            return philox_uniform_f32(seed, step + static_cast<uint64_t>(draft_len));
        };

        for (uint64_t step = 0ULL; step < 500ULL; ++step) {
            std::array<int32_t, kDraftLen> draft{};
            std::array<float, kDraftLen> u_acc{};
            for (int j = 0; j < kDraftLen; ++j) {
                const std::span<const float> q_row(dense_q.data() + static_cast<size_t>(j * kVocab),
                                                   static_cast<size_t>(kVocab));
                draft[static_cast<size_t>(j)] = sample_ref_categorical(
                    q_row, philox_uniform_f32(12345ULL, (step * 4ULL) + static_cast<uint64_t>(j)));
                float unused_res = 0.0F;
                philox_uniform_pair_f32(98765ULL, step + static_cast<uint64_t>(j),
                                        kSpecVerifyPhiloxSalt, u_acc[static_cast<size_t>(j)],
                                        unused_res);
            }

            const VerifyDecision sparse_dec =
                verify_stochastic_sparse_topk_prefix(SparseTopKVerifyParams{
                    .draft_tokens = draft,
                    .target_probs = target_probs,
                    .draft_topk_ids = sparse_ids,
                    .draft_topk_probs = sparse_probs,
                    .row_topk_counts = row_counts,
                    .max_top_k = kMaxSpecSparseTopK,
                    .vocab_size = kVocab,
                    .seed = 98765ULL,
                    .step_idx = step,
                    .forced_mode = ForcedVerifyMode::Normal,
                });

            const float u_res =
                expected_resample_uniform(98765ULL, step, sparse_dec.accepted_count, kDraftLen);
            VerifyDecision dense_dec = make_sentinel_decision();
            ASSERT_EQ(verify_stochastic_prefix(
                          StochasticVerifyParams{
                              .draft_tokens = draft,
                              .target_probs = target_probs,
                              .draft_probs = dense_q,
                              .vocab_size = kVocab,
                              .accept_uniforms = u_acc,
                              .resample_uniform = u_res,
                              .forced_mode = ForcedVerifyMode::Normal,
                          },
                          dense_dec),
                      WARP_OK);

            EXPECT_EQ(sparse_dec.accepted_count, dense_dec.accepted_count);
            EXPECT_EQ(sparse_dec.committed_count, dense_dec.committed_count);
            EXPECT_EQ(sparse_dec.rejected_pos, dense_dec.rejected_pos);
            EXPECT_EQ(sparse_dec.all_drafts_accepted, dense_dec.all_drafts_accepted);
            EXPECT_EQ(sparse_dec.bonus_or_recovery_token, dense_dec.bonus_or_recovery_token);
            for (int i = 0; i < dense_dec.committed_count; ++i) {
                EXPECT_EQ(sparse_dec.committed_tokens[static_cast<size_t>(i)],
                          dense_dec.committed_tokens[static_cast<size_t>(i)]);
            }

            saw_zero_accept = saw_zero_accept || (sparse_dec.accepted_count == 0);
            saw_partial_accept = saw_partial_accept ||
                                 (sparse_dec.accepted_count > 0 && !sparse_dec.all_drafts_accepted);
            saw_full_accept = saw_full_accept || sparse_dec.all_drafts_accepted;
        }
        EXPECT_TRUE(saw_zero_accept);
        EXPECT_TRUE(saw_partial_accept);
        EXPECT_TRUE(saw_full_accept);

        // Duplicate IDs in a sparse row sum cleanly and match dense verify_stochastic_prefix.
        const std::array<int32_t, 1> dup_draft = {5};
        const std::array<int32_t, 4> dup_ids = {5, 1, 5, -1};
        const std::array<float, 4> dup_probs = {0.25F, 0.375F, 0.375F, 0.0F};
        const std::array<uint8_t, 1> dup_count = {4U};
        std::array<float, kVocab> dup_dense_q{};
        dup_dense_q[1] = 0.375F;
        dup_dense_q[5] = 0.625F;
        const std::span<const float> two_rows(target_probs.data(), static_cast<size_t>(2 * kVocab));
        for (uint64_t step = 0ULL; step < 50ULL; ++step) {
            const VerifyDecision sparse_dec =
                verify_stochastic_sparse_topk_prefix(SparseTopKVerifyParams{
                    .draft_tokens = dup_draft,
                    .target_probs = two_rows,
                    .draft_topk_ids = dup_ids,
                    .draft_topk_probs = dup_probs,
                    .row_topk_counts = dup_count,
                    .max_top_k = 4,
                    .vocab_size = kVocab,
                    .seed = 27182ULL,
                    .step_idx = step,
                    .forced_mode = ForcedVerifyMode::Normal,
                });
            float u0 = 0.0F;
            float u1 = 0.0F;
            philox_uniform_pair_f32(27182ULL, step, kSpecVerifyPhiloxSalt, u0, u1);
            const std::array<float, 1> u_acc = {u0};
            const float u_res = expected_resample_uniform(27182ULL, step, sparse_dec.accepted_count,
                                                          /*draft_len=*/1);
            VerifyDecision dense_dec = make_sentinel_decision();
            ASSERT_EQ(verify_stochastic_prefix(
                          StochasticVerifyParams{
                              .draft_tokens = dup_draft,
                              .target_probs = two_rows,
                              .draft_probs = dup_dense_q,
                              .vocab_size = kVocab,
                              .accept_uniforms = u_acc,
                              .resample_uniform = u_res,
                              .forced_mode = ForcedVerifyMode::Normal,
                          },
                          dense_dec),
                      WARP_OK);
            EXPECT_EQ(sparse_dec.accepted_count, dense_dec.accepted_count);
            EXPECT_EQ(sparse_dec.bonus_or_recovery_token, dense_dec.bonus_or_recovery_token);
        }

        // q(d_j) == 0 and sum(q) == 0 safety fallbacks: when draft token is absent from sparse row
        // or the sparse row carries zero mass, fall back to exact PointMass verification.
        const std::array<int32_t, 1> unseen_draft = {31};
        const std::array<int32_t, 4> partial_ids = {0, 1, 2, 3};
        const std::array<float, 4> partial_probs = {0.40F, 0.30F, 0.20F, 0.10F};
        const std::array<int32_t, 4> empty_ids = {-1, -1, -1, -1};
        const std::array<float, 4> zero_probs = {0.0F, 0.0F, 0.0F, 0.0F};
        const std::array<uint8_t, 1> one_row_count = {4U};
        for (uint64_t step = 0ULL; step < 100ULL; ++step) {
            const VerifyDecision sparse_dec =
                verify_stochastic_sparse_topk_prefix(SparseTopKVerifyParams{
                    .draft_tokens = unseen_draft,
                    .target_probs = two_rows,
                    .draft_topk_ids = partial_ids,
                    .draft_topk_probs = partial_probs,
                    .row_topk_counts = one_row_count,
                    .max_top_k = 4,
                    .vocab_size = kVocab,
                    .seed = 31415ULL,
                    .step_idx = step,
                    .forced_mode = ForcedVerifyMode::Normal,
                });
            const VerifyDecision zero_mass_dec =
                verify_stochastic_sparse_topk_prefix(SparseTopKVerifyParams{
                    .draft_tokens = unseen_draft,
                    .target_probs = two_rows,
                    .draft_topk_ids = empty_ids,
                    .draft_topk_probs = zero_probs,
                    .row_topk_counts = one_row_count,
                    .max_top_k = 4,
                    .vocab_size = kVocab,
                    .seed = 31415ULL,
                    .step_idx = step,
                    .forced_mode = ForcedVerifyMode::Normal,
                });
            float u0 = 0.0F;
            float u1 = 0.0F;
            philox_uniform_pair_f32(31415ULL, step, kSpecVerifyPhiloxSalt, u0, u1);
            const std::array<float, 1> u_acc = {u0};
            const float u_res = expected_resample_uniform(31415ULL, step, sparse_dec.accepted_count,
                                                          /*draft_len=*/1);
            VerifyDecision pm_dec = make_sentinel_decision();
            ASSERT_EQ(verify_stochastic_prefix(
                          StochasticVerifyParams{
                              .draft_tokens = unseen_draft,
                              .target_probs = two_rows,
                              .draft_probs = {},
                              .vocab_size = kVocab,
                              .accept_uniforms = u_acc,
                              .resample_uniform = u_res,
                              .forced_mode = ForcedVerifyMode::Normal,
                          },
                          pm_dec),
                      WARP_OK);
            EXPECT_EQ(sparse_dec.accepted_count, pm_dec.accepted_count);
            EXPECT_EQ(sparse_dec.bonus_or_recovery_token, pm_dec.bonus_or_recovery_token);
            EXPECT_EQ(sparse_dec.committed_tokens[0], pm_dec.committed_tokens[0]);
            EXPECT_EQ(zero_mass_dec.accepted_count, pm_dec.accepted_count);
            EXPECT_EQ(zero_mass_dec.bonus_or_recovery_token, pm_dec.bonus_or_recovery_token);
            EXPECT_EQ(zero_mass_dec.committed_tokens[0], pm_dec.committed_tokens[0]);
        }
    }

    // 3) row_topk_counts[j] == 0 (PointMass disarmed, e.g. grammar-mutated) parity, forced modes,
    //    and invalid input rejection.
    {
        constexpr int kDraftLen = 3;
        constexpr int kVocab = 8;
        const std::array<float, (kDraftLen + 1) * kVocab> target_probs = {
            0.05F, 0.15F, 0.30F, 0.20F, 0.10F, 0.10F, 0.05F, 0.05F, // row 0
            0.00F, 0.40F, 0.00F, 0.35F, 0.25F, 0.00F, 0.00F, 0.00F, // row 1 (grammar-masked)
            0.25F, 0.25F, 0.15F, 0.10F, 0.10F, 0.05F, 0.05F, 0.05F, // row 2
            0.10F, 0.10F, 0.20F, 0.20F, 0.15F, 0.10F, 0.10F, 0.05F, // bonus
        };
        const std::array<int32_t, kDraftLen> draft = {2, 0, 1};
        const std::array<uint8_t, kDraftLen> zero_counts = {0U, 0U, 0U};

        // Populated garbage sparse probabilities that MUST be ignored when row_topk_counts == 0.
        std::array<int32_t, kDraftLen * 4> ignored_ids{};
        ignored_ids.fill(2);
        std::array<float, kDraftLen * 4> ignored_probs{};
        ignored_probs.fill(0.25F);

        for (uint64_t step = 0ULL; step < 200ULL; ++step) {
            const VerifyDecision disarmed_empty =
                verify_stochastic_sparse_topk_prefix(SparseTopKVerifyParams{
                    .draft_tokens = draft,
                    .target_probs = target_probs,
                    .draft_topk_ids = {},
                    .draft_topk_probs = {},
                    .row_topk_counts = zero_counts,
                    .max_top_k = 4,
                    .vocab_size = kVocab,
                    .seed = 2027ULL,
                    .step_idx = step,
                    .forced_mode = ForcedVerifyMode::Normal,
                });
            const VerifyDecision disarmed_buf =
                verify_stochastic_sparse_topk_prefix(SparseTopKVerifyParams{
                    .draft_tokens = draft,
                    .target_probs = target_probs,
                    .draft_topk_ids = ignored_ids,
                    .draft_topk_probs = ignored_probs,
                    .row_topk_counts = zero_counts,
                    .max_top_k = 4,
                    .vocab_size = kVocab,
                    .seed = 2027ULL,
                    .step_idx = step,
                    .forced_mode = ForcedVerifyMode::Normal,
                });

            std::array<float, kDraftLen> u_acc{};
            std::array<float, kDraftLen> u_res_rows{};
            for (int j = 0; j < kDraftLen; ++j) {
                philox_uniform_pair_f32(2027ULL, step + static_cast<uint64_t>(j),
                                        kSpecVerifyPhiloxSalt, u_acc[static_cast<size_t>(j)],
                                        u_res_rows[static_cast<size_t>(j)]);
            }
            const float u_res =
                (disarmed_empty.accepted_count < kDraftLen)
                    ? u_res_rows[static_cast<size_t>(disarmed_empty.accepted_count)]
                    : philox_uniform_f32(2027ULL, step + static_cast<uint64_t>(kDraftLen));
            VerifyDecision dense_pm = make_sentinel_decision();
            ASSERT_EQ(verify_stochastic_prefix(
                          StochasticVerifyParams{
                              .draft_tokens = draft,
                              .target_probs = target_probs,
                              .draft_probs = {},
                              .vocab_size = kVocab,
                              .accept_uniforms = u_acc,
                              .resample_uniform = u_res,
                              .forced_mode = ForcedVerifyMode::Normal,
                          },
                          dense_pm),
                      WARP_OK);

            EXPECT_EQ(disarmed_empty.accepted_count, dense_pm.accepted_count);
            EXPECT_EQ(disarmed_empty.committed_count, dense_pm.committed_count);
            EXPECT_EQ(disarmed_empty.rejected_pos, dense_pm.rejected_pos);
            EXPECT_EQ(disarmed_empty.bonus_or_recovery_token, dense_pm.bonus_or_recovery_token);
            EXPECT_EQ(disarmed_buf.accepted_count, dense_pm.accepted_count);
            EXPECT_EQ(disarmed_buf.bonus_or_recovery_token, dense_pm.bonus_or_recovery_token);
            // Position 1 draft token 0 has p == 0 (grammar forbidden): can never be accepted, and
            // if rejected at pos 1, emitted recovery token must be in allowed set {1, 3, 4}.
            EXPECT_LE(disarmed_empty.accepted_count, 1);
            if (disarmed_empty.rejected_pos == 1) {
                const int32_t rec = disarmed_empty.bonus_or_recovery_token;
                EXPECT_TRUE(rec == 1 || rec == 3 || rec == 4);
            }
        }

        // ForcedVerifyMode checks match sampling_kernels.cu salt=0 draws on row 0 and bonus row K.
        const std::array<float, kDraftLen> dummy_acc = {0.5F, 0.5F, 0.5F};
        const VerifyDecision fz = verify_stochastic_sparse_topk_prefix(SparseTopKVerifyParams{
            .draft_tokens = draft,
            .target_probs = target_probs,
            .draft_topk_ids = {},
            .draft_topk_probs = {},
            .row_topk_counts = zero_counts,
            .max_top_k = 4,
            .vocab_size = kVocab,
            .seed = 2027ULL,
            .step_idx = 17ULL,
            .forced_mode = ForcedVerifyMode::ForceZeroAccept,
        });
        VerifyDecision fz_ref = make_sentinel_decision();
        ASSERT_EQ(verify_stochastic_prefix(
                      StochasticVerifyParams{
                          .draft_tokens = draft,
                          .target_probs = target_probs,
                          .draft_probs = {},
                          .vocab_size = kVocab,
                          .accept_uniforms = dummy_acc,
                          .resample_uniform = philox_uniform_f32(2027ULL, 17ULL),
                          .forced_mode = ForcedVerifyMode::ForceZeroAccept,
                      },
                      fz_ref),
                  WARP_OK);
        EXPECT_EQ(fz.accepted_count, 0);
        EXPECT_EQ(fz.committed_count, 1);
        EXPECT_EQ(fz.rejected_pos, 0);
        EXPECT_EQ(fz.bonus_or_recovery_token, fz_ref.bonus_or_recovery_token);

        const VerifyDecision ff = verify_stochastic_sparse_topk_prefix(SparseTopKVerifyParams{
            .draft_tokens = draft,
            .target_probs = target_probs,
            .draft_topk_ids = {},
            .draft_topk_probs = {},
            .row_topk_counts = zero_counts,
            .max_top_k = 4,
            .vocab_size = kVocab,
            .seed = 2027ULL,
            .step_idx = 17ULL,
            .forced_mode = ForcedVerifyMode::ForceFullAccept,
        });
        VerifyDecision ff_ref = make_sentinel_decision();
        ASSERT_EQ(verify_stochastic_prefix(
                      StochasticVerifyParams{
                          .draft_tokens = draft,
                          .target_probs = target_probs,
                          .draft_probs = {},
                          .vocab_size = kVocab,
                          .accept_uniforms = dummy_acc,
                          .resample_uniform =
                              philox_uniform_f32(2027ULL, 17ULL + static_cast<uint64_t>(kDraftLen)),
                          .forced_mode = ForcedVerifyMode::ForceFullAccept,
                      },
                      ff_ref),
                  WARP_OK);
        EXPECT_EQ(ff.accepted_count, kDraftLen);
        EXPECT_EQ(ff.committed_count, kDraftLen + 1);
        EXPECT_TRUE(ff.all_drafts_accepted);
        EXPECT_EQ(ff.bonus_or_recovery_token, ff_ref.bonus_or_recovery_token);

        // Negative validation checks return default empty VerifyDecision safely.
        const std::array<uint8_t, kDraftLen> bad_counts = {5U, 0U, 0U};
        const VerifyDecision inv_cnt = verify_stochastic_sparse_topk_prefix(SparseTopKVerifyParams{
            .draft_tokens = draft,
            .target_probs = target_probs,
            .draft_topk_ids = ignored_ids,
            .draft_topk_probs = ignored_probs,
            .row_topk_counts = bad_counts,
            .max_top_k = 4,
            .vocab_size = kVocab,
        });
        EXPECT_EQ(inv_cnt.committed_count, 0);
        EXPECT_EQ(inv_cnt.bonus_or_recovery_token, -1);

        const std::array<uint8_t, 1> one_cnt = {2U};
        const std::array<int32_t, 1> one_draft = {1};
        const std::array<int32_t, 2> bad_ids = {0, kVocab};
        const std::array<float, 2> ok_probs = {0.5F, 0.5F};
        const VerifyDecision inv_id = verify_stochastic_sparse_topk_prefix(SparseTopKVerifyParams{
            .draft_tokens = one_draft,
            .target_probs = std::span<const float>(target_probs.data(), 2U * kVocab),
            .draft_topk_ids = bad_ids,
            .draft_topk_probs = ok_probs,
            .row_topk_counts = one_cnt,
            .max_top_k = 2,
            .vocab_size = kVocab,
        });
        EXPECT_EQ(inv_id.committed_count, 0);

        const std::array<int32_t, 2> ok_ids = {0, 1};
        const std::array<float, 2> bad_sum_probs = {0.8F, 0.5F};
        const VerifyDecision inv_sum = verify_stochastic_sparse_topk_prefix(SparseTopKVerifyParams{
            .draft_tokens = one_draft,
            .target_probs = std::span<const float>(target_probs.data(), 2U * kVocab),
            .draft_topk_ids = ok_ids,
            .draft_topk_probs = bad_sum_probs,
            .row_topk_counts = one_cnt,
            .max_top_k = 2,
            .vocab_size = kVocab,
        });
        EXPECT_EQ(inv_sum.committed_count, 0);
    }
}

TEST(SpeculativeCoreTest, VerifyStochasticSparseTopKTruncatedRenormalizationAndPhiloxSalt) {
    // 1) Truncated sparse Top-K with sum(q) < 1 must renormalize q_tilde to sum == 1 so rejection
    //    sampling remains strictly lossless when D ~ q_full. Exact counterexample:
    //    p = [0.2, 0.2, 0.6], q_full = [0.5, 0.0, 0.5], truncated Top-1 sparse row {0: 0.5}.
    {
        constexpr int kVocab = 3;
        constexpr uint64_t kTrials = 60000ULL;
        constexpr double kTvdLimit = 0.015;

        const std::array<float, kVocab> target_p = {0.2F, 0.2F, 0.6F};
        const std::array<float, kVocab> q_full = {0.5F, 0.0F, 0.5F};
        std::array<float, kVocab * 2> two_row_p{};
        std::ranges::copy(target_p, two_row_p.begin());
        std::ranges::copy(target_p, two_row_p.begin() + kVocab);

        const std::array<int32_t, 1> top1_ids = {0};
        const std::array<float, 1> top1_probs = {0.5F};
        const std::array<uint8_t, 1> row_counts = {1U};
        std::array<uint64_t, kVocab> counts{};

        for (uint64_t t = 0ULL; t < kTrials; ++t) {
            const int32_t draft_tok =
                sample_ref_categorical(q_full, philox_uniform_f32(9001ULL, t));
            const std::array<int32_t, 1> draft = {draft_tok};
            const VerifyDecision dec = verify_stochastic_sparse_topk_prefix(SparseTopKVerifyParams{
                .draft_tokens = draft,
                .target_probs = two_row_p,
                .draft_topk_ids = top1_ids,
                .draft_topk_probs = top1_probs,
                .row_topk_counts = row_counts,
                .max_top_k = 1,
                .vocab_size = kVocab,
                .seed = 2027ULL,
                .step_idx = t,
                .forced_mode = ForcedVerifyMode::Normal,
            });
            ASSERT_GE(dec.committed_count, 1);
            ++counts[static_cast<size_t>(dec.committed_tokens[0])];
        }

        const DistributionDistance dist = compute_distribution_distance(counts, kTrials, target_p);
        EXPECT_LT(dist.tvd, kTvdLimit);
        const DistributionDistance red = compute_distribution_distance(counts, kTrials, q_full);
        EXPECT_GT(red.tvd, 0.25);
    }

    // 2) Bit-exact Philox salt separation from philox_uniform_f32(seed, step_idx) at j = 0.
    EXPECT_EQ(kSpecVerifyPhiloxSalt, 0x53504543U);
    constexpr std::array<uint64_t, 4> kSeeds = {0ULL, 1ULL, 42ULL, 0xDEADBEEFCAFEBABEULL};
    constexpr std::array<uint64_t, 4> kSteps = {0ULL, 1ULL, 17ULL, (1ULL << 33U) + 7ULL};
    for (const uint64_t seed : kSeeds) {
        for (const uint64_t step : kSteps) {
            float u0_zero = -1.0F;
            float u1_zero = -1.0F;
            philox_uniform_pair_f32(seed, step, 0U, u0_zero, u1_zero);
            const float u_cand = philox_uniform_f32(seed, step);
            EXPECT_EQ(u0_zero, u_cand);
            EXPECT_GE(u0_zero, 0.0F);
            EXPECT_LT(u0_zero, 1.0F);
            EXPECT_GE(u1_zero, 0.0F);
            EXPECT_LT(u1_zero, 1.0F);

            float u_acc = -1.0F;
            float u_res = -1.0F;
            philox_uniform_pair_f32(seed, step, kSpecVerifyPhiloxSalt, u_acc, u_res);
            EXPECT_GE(u_acc, 0.0F);
            EXPECT_LT(u_acc, 1.0F);
            EXPECT_GE(u_res, 0.0F);
            EXPECT_LT(u_res, 1.0F);
            EXPECT_NE(u_acc, u_cand);
            EXPECT_NE(u_res, u_cand);
            EXPECT_NE(u_acc, u_res);
        }
    }

    // 3) Statistical independence when D is drawn from philox_uniform_f32(seed, step_idx) using
    //    the exact same (seed, step_idx) passed to verify_stochastic_sparse_topk_prefix (a salt
    //    collision at j = 0 would produce TVD ~ 0.20 instead of < 0.015).
    {
        constexpr int kVocab = 3;
        constexpr uint64_t kTrials = 60000ULL;
        constexpr uint64_t kSharedSeed = 424242ULL;
        constexpr double kTvdLimit = 0.015;

        const std::array<float, kVocab> target_p = {0.2F, 0.3F, 0.5F};
        const std::array<float, kVocab> draft_q = {0.5F, 0.5F, 0.0F};
        std::array<float, kVocab * 2> two_row_p{};
        std::ranges::copy(target_p, two_row_p.begin());
        std::ranges::copy(target_p, two_row_p.begin() + kVocab);

        const std::array<int32_t, 2> sparse_ids = {0, 1};
        const std::array<float, 2> sparse_probs = {0.5F, 0.5F};
        const std::array<uint8_t, 1> row_counts = {2U};
        std::array<uint64_t, kVocab> counts{};

        for (uint64_t t = 0ULL; t < kTrials; ++t) {
            const int32_t draft_tok =
                sample_ref_categorical(draft_q, philox_uniform_f32(kSharedSeed, t));
            const std::array<int32_t, 1> draft = {draft_tok};
            const VerifyDecision dec = verify_stochastic_sparse_topk_prefix(SparseTopKVerifyParams{
                .draft_tokens = draft,
                .target_probs = two_row_p,
                .draft_topk_ids = sparse_ids,
                .draft_topk_probs = sparse_probs,
                .row_topk_counts = row_counts,
                .max_top_k = 2,
                .vocab_size = kVocab,
                .seed = kSharedSeed,
                .step_idx = t,
                .forced_mode = ForcedVerifyMode::Normal,
            });
            ASSERT_GE(dec.committed_count, 1);
            ++counts[static_cast<size_t>(dec.committed_tokens[0])];
        }

        const DistributionDistance dist = compute_distribution_distance(counts, kTrials, target_p);
        EXPECT_LT(dist.tvd, kTvdLimit);
        const DistributionDistance red = compute_distribution_distance(counts, kTrials, draft_q);
        EXPECT_GT(red.tvd, 0.45);
    }
}

} // namespace
} // namespace warp::speculative
