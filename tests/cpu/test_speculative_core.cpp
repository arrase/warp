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

} // namespace
} // namespace warp::speculative
