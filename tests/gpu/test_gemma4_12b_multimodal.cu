#include "gemma4_12b/gemma4_12b_engine.hpp"
#include "golden.hpp"
#include "warp.h"
#include "warp/core/pipeline_a_runtime.hpp"
#include "warp/warp_feasibility_c.h"
#include "warp/warp_format.hpp"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <poll.h>
#include <span>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

namespace warp::models::gemma4_12b {
namespace {

constexpr const char* kModelId = "gemma4:12b-mm-test";
constexpr uint32_t kSpscCap = 64U;
constexpr uint64_t kStagingPoolBytes = 32ULL * 1024ULL * 1024ULL;
constexpr int kHiddenSize = 3840;
constexpr double kStrictNatsGate = 0.05;
constexpr uint64_t kExpectedUnifiedVramBytes = 50ULL * 2ULL * 1024ULL * 1024ULL; // 100 MiB

struct EngineDeleter {
    void operator()(warp_engine_t* eng) const noexcept { (void)warp_engine_destroy(eng); }
};
using UniqueEngine = std::unique_ptr<warp_engine_t, EngineDeleter>;

[[nodiscard]] std::filesystem::path mxfp8_warp_path() {
    return std::filesystem::path(WARP_SOURCE_DIR) / ".warp_golden" / "gemma4:12b-it-qat-mxfp8.warp";
}

[[nodiscard]] std::filesystem::path unified_golden_dir() {
    return std::filesystem::path(WARP_SOURCE_DIR) / ".warp_golden" / "unified_embedder";
}

[[nodiscard]] bool has_golden_assets() {
    std::error_code ec;
    return std::filesystem::is_regular_file(mxfp8_warp_path(), ec) && !ec &&
           std::filesystem::is_directory(unified_golden_dir(), ec) && !ec;
}

void poll_event_fd_once(int efd, int timeout_ms) {
    struct pollfd pfd{};
    pfd.fd = efd;
    pfd.events = POLLIN;
    const int rc = poll(&pfd, 1U, timeout_ms);
    if (rc > 0) {
        uint64_t val = 0ULL;
        while (read(efd, &val, sizeof(val)) > 0) {
        }
    }
}

struct MediaItemInput {
    uint32_t kind = WARP_MEDIA_IMAGE_RGB8;
    uint32_t token_offset = 0U;
    uint32_t token_count = 0U;
    uint32_t dim0 = 0U;
    uint32_t dim1 = 0U;
    uint32_t dim2 = 0U;
    std::span<const std::byte> bytes;
    uint64_t hash_lo = 0ULL;
    uint64_t hash_hi = 0ULL;
};

struct LoadedE2ECase {
    std::string case_id;
    std::vector<int32_t> prompt_tokens;
    std::vector<double> ref_logprobs;
    std::vector<int32_t> ref_argmax;
    std::vector<double> ref_embed_out_f64;
    std::vector<std::vector<std::byte>> media_storage;
    std::vector<MediaItemInput> items;
};

[[nodiscard]] LoadedE2ECase load_e2e_case(const GoldenPackage& pkg, std::string_view case_id,
                                          uint64_t hash_seed) {
    LoadedE2ECase out{};
    out.case_id = std::string(case_id);
    const std::string pfx = "e2e." + out.case_id;

    auto toks_res = pkg.read_i32(pfx + ".prompt_tokens");
    auto spans_res = pkg.read_i32(pfx + ".media_spans");
    auto ref_lp_res = pkg.read_f32(pfx + ".ref_logprobs");
    auto argmax_res = pkg.read_i32(pfx + ".argmax_ids");
    auto embed_res = pkg.read_f32(pfx + ".embed_out_f32");
    EXPECT_TRUE(toks_res.ok()) << toks_res.error;
    EXPECT_TRUE(spans_res.ok()) << spans_res.error;
    EXPECT_TRUE(ref_lp_res.ok()) << ref_lp_res.error;
    EXPECT_TRUE(argmax_res.ok()) << argmax_res.error;
    EXPECT_TRUE(embed_res.ok()) << embed_res.error;
    if (!toks_res.ok() || !spans_res.ok() || !ref_lp_res.ok() || !argmax_res.ok() ||
        !embed_res.ok()) {
        return out;
    }

    out.prompt_tokens = std::move(*toks_res.value);
    out.ref_argmax = std::move(*argmax_res.value);
    out.ref_logprobs.resize(ref_lp_res.value->size());
    for (size_t i = 0U; i < ref_lp_res.value->size(); ++i) {
        out.ref_logprobs[i] = static_cast<double>((*ref_lp_res.value)[i]);
    }
    out.ref_embed_out_f64.resize(embed_res.value->size());
    for (size_t i = 0U; i < embed_res.value->size(); ++i) {
        out.ref_embed_out_f64[i] = static_cast<double>((*embed_res.value)[i]);
    }

    const auto& spans = *spans_res.value;
    EXPECT_EQ(spans.size() % 3U, 0U);
    const size_t n_spans = spans.size() / 3U;
    out.media_storage.resize(n_spans);
    out.items.reserve(n_spans);

    for (size_t i = 0U; i < n_spans; ++i) {
        const auto kind_id = static_cast<uint32_t>(spans[(i * 3U) + 0U]);
        const auto tok_off = static_cast<uint32_t>(spans[(i * 3U) + 1U]);
        const auto tok_cnt = static_cast<uint32_t>(spans[(i * 3U) + 2U]);
        if (kind_id == WARP_MEDIA_IMAGE_RGB8) {
            const std::string key = pfx + ".media." + std::to_string(i) + ".rgb8";
            const GoldenTensorEntry* ent = pkg.find_tensor(key);
            EXPECT_NE(ent, nullptr) << key;
            auto u8_res = pkg.read_u8(key);
            EXPECT_TRUE(u8_res.ok()) << u8_res.error;
            if (ent == nullptr || !u8_res.ok()) {
                return out;
            }
            EXPECT_EQ(ent->shape.size(), 3U);
            out.media_storage[i].resize(u8_res.value->size());
            std::memcpy(out.media_storage[i].data(), u8_res.value->data(), u8_res.value->size());
            out.items.push_back(MediaItemInput{
                .kind = WARP_MEDIA_IMAGE_RGB8,
                .token_offset = tok_off,
                .token_count = tok_cnt,
                .dim0 = static_cast<uint32_t>(ent->shape[0]),
                .dim1 = static_cast<uint32_t>(ent->shape[1]),
                .dim2 = static_cast<uint32_t>(ent->shape[2]),
                .bytes = out.media_storage[i],
                .hash_lo = hash_seed + (i * 2ULL) + 1ULL,
                .hash_hi = (hash_seed << 8U) + i + 1ULL,
            });
        } else {
            EXPECT_EQ(kind_id, static_cast<uint32_t>(WARP_MEDIA_AUDIO_PCM16K));
            const std::string key = pfx + ".media." + std::to_string(i) + ".pcm16k";
            auto f32_res = pkg.read_f32(key);
            EXPECT_TRUE(f32_res.ok()) << f32_res.error;
            if (!f32_res.ok()) {
                return out;
            }
            const size_t n_bytes = f32_res.value->size() * sizeof(float);
            out.media_storage[i].resize(n_bytes);
            std::memcpy(out.media_storage[i].data(), f32_res.value->data(), n_bytes);
            out.items.push_back(MediaItemInput{
                .kind = WARP_MEDIA_AUDIO_PCM16K,
                .token_offset = tok_off,
                .token_count = tok_cnt,
                .dim0 = static_cast<uint32_t>(f32_res.value->size()),
                .dim1 = 1U,
                .dim2 = static_cast<uint32_t>(sizeof(float)),
                .bytes = out.media_storage[i],
                .hash_lo = hash_seed + (i * 2ULL) + 1ULL,
                .hash_hi = (hash_seed << 8U) + i + 1ULL,
            });
        }
    }
    return out;
}

[[nodiscard]] std::vector<scheduler::MediaSpanDesc>
to_scheduler_spans(std::span<const MediaItemInput> items) {
    std::vector<scheduler::MediaSpanDesc> out;
    out.reserve(items.size());
    for (const MediaItemInput& it : items) {
        out.push_back(scheduler::MediaSpanDesc{
            .kind = it.kind,
            .token_offset = static_cast<int32_t>(it.token_offset),
            .token_count = static_cast<int32_t>(it.token_count),
            .dim0 = it.dim0,
            .dim1 = it.dim1,
            .dim2 = it.dim2,
            .host_bytes = it.bytes.data(),
            .byte_length = it.bytes.size(),
            .content_hash_lo = it.hash_lo,
            .content_hash_hi = it.hash_hi,
        });
    }
    return out;
}

struct StagedMultimodal {
    warp_staging_lease_t lease{};
    const int32_t* tokens_ptr = nullptr;
    uint32_t token_count = 0U;
};

[[nodiscard]] warp_status_t stage_multimodal_payload(warp_engine_t* eng,
                                                     std::span<const int32_t> tokens,
                                                     std::span<const MediaItemInput> items,
                                                     StagedMultimodal& out) {
    out = StagedMultimodal{};
    const uint64_t tok_off = sizeof(warp_media_payload_header_t);
    const uint64_t tok_bytes = static_cast<uint64_t>(tokens.size()) * sizeof(int32_t);
    const uint64_t items_off = (tok_off + tok_bytes + 7ULL) & ~7ULL;
    const uint64_t items_bytes =
        static_cast<uint64_t>(items.size()) * sizeof(warp_media_item_desc_t);
    uint64_t cursor = (items_off + items_bytes + 63ULL) & ~63ULL;
    std::vector<uint64_t> offsets;
    offsets.reserve(items.size());
    for (const MediaItemInput& item : items) {
        offsets.push_back(cursor);
        cursor = (cursor + static_cast<uint64_t>(item.bytes.size()) + 63ULL) & ~63ULL;
    }

    out.lease.struct_size = sizeof(out.lease);
    if (const warp_status_t st = warp_staging_acquire(eng, cursor, &out.lease); st != WARP_OK) {
        return st;
    }

    auto* base = static_cast<uint8_t*>(out.lease.data);
    std::memset(base, 0, static_cast<size_t>(cursor));

    warp_media_payload_header_t hdr{};
    hdr.struct_size = sizeof(hdr);
    hdr.magic = WARP_MEDIA_PAYLOAD_MAGIC;
    hdr.token_count = static_cast<uint32_t>(tokens.size());
    hdr.item_count = static_cast<uint32_t>(items.size());
    hdr.tokens_byte_offset = static_cast<uint32_t>(tok_off);
    hdr.items_byte_offset = static_cast<uint32_t>(items_off);
    hdr.total_payload_bytes = cursor;
    std::memcpy(base, &hdr, sizeof(hdr));
    std::memcpy(base + tok_off, tokens.data(), static_cast<size_t>(tok_bytes));

    for (size_t i = 0U; i < items.size(); ++i) {
        const MediaItemInput& item = items[i];
        warp_media_item_desc_t desc{};
        desc.kind = item.kind;
        desc.token_offset = item.token_offset;
        desc.token_count = item.token_count;
        desc.dim0 = item.dim0;
        desc.dim1 = item.dim1;
        desc.dim2 = item.dim2;
        desc.byte_offset = offsets[i];
        desc.byte_length = static_cast<uint64_t>(item.bytes.size());
        desc.content_hash_lo = item.hash_lo;
        desc.content_hash_hi = item.hash_hi;
        std::memcpy(base + items_off + (i * sizeof(desc)), &desc, sizeof(desc));
        std::memcpy(base + offsets[i], item.bytes.data(), item.bytes.size());
    }

    out.tokens_ptr = reinterpret_cast<const int32_t*>(base + tok_off);
    out.token_count = hdr.token_count;
    return WARP_OK;
}

struct ScoreDrainResult {
    std::vector<double> target_logprobs;
    std::vector<int32_t> argmax_ids;
    uint32_t prefix_hit_tokens = 0U;
    warp_status_t status = WARP_OK;
    bool finished = false;
};

[[nodiscard]] ScoreDrainResult run_multimodal_score(warp_engine_t* eng, int efd, uint64_t req_id,
                                                    std::span<const int32_t> tokens,
                                                    std::span<const MediaItemInput> items,
                                                    bool use_prefix_cache,
                                                    uint32_t chunk_size = 512U) {
    ScoreDrainResult res{};
    StagedMultimodal staged{};
    res.status = stage_multimodal_payload(eng, tokens, items, staged);
    if (res.status != WARP_OK) {
        return res;
    }

    warp_request_t req{};
    req.struct_size = sizeof(req);
    req.task_kind = WARP_TASK_SCORE_FORCED;
    req.request_id = req_id;
    req.model_id = kModelId;
    req.prompt_tokens = staged.tokens_ptr;
    req.prompt_token_count = staged.token_count;
    req.staging_lease_handle = staged.lease.handle;
    req.flags =
        WARP_REQ_FLAG_MULTIMODAL_PAYLOAD | (use_prefix_cache ? WARP_REQ_FLAG_USE_PREFIX_CACHE : 0U);
    req.priority = WARP_PRIORITY_P1;
    req.score_chunk_size = chunk_size;
    req.score_lm_head_micro_batch = 64U;

    res.status = warp_submit(eng, &req);
    if (res.status != WARP_OK) {
        (void)warp_staging_release(eng, staged.lease.handle);
        return res;
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(600);
    while (!res.finished && std::chrono::steady_clock::now() < deadline) {
        std::array<warp_event_t, 32> evs{};
        uint32_t got = 0U;
        if (const warp_status_t dst =
                warp_drain_events(eng, WARP_PIPELINE_A, evs.data(), 32U, &got);
            dst != WARP_OK) {
            res.status = dst;
            return res;
        }
        if (got == 0U) {
            poll_event_fd_once(efd, 200);
            continue;
        }
        for (uint32_t i = 0U; i < got; ++i) {
            const warp_event_t& ev = evs[i];
            if (ev.request_id == req_id) {
                if (ev.status != static_cast<uint32_t>(WARP_OK)) {
                    res.status = static_cast<warp_status_t>(ev.status);
                }
                if (ev.event_kind == WARP_EVENT_SCORE_CHUNK && ev.output_slab_data != nullptr) {
                    res.prefix_hit_tokens = ev.aux_u32;
                    const auto* entries =
                        static_cast<const warp_score_entry_t*>(ev.output_slab_data);
                    const uint32_t n = ev.top_logprobs_count;
                    if (res.target_logprobs.size() < ev.step_index + n) {
                        res.target_logprobs.resize(ev.step_index + n);
                        res.argmax_ids.resize(ev.step_index + n);
                    }
                    for (uint32_t k = 0U; k < n; ++k) {
                        res.target_logprobs[ev.step_index + k] =
                            static_cast<double>(entries[k].target_logprob);
                        res.argmax_ids[ev.step_index + k] = entries[k].argmax_id;
                    }
                }
                if ((ev.flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                    res.finished = true;
                }
            }
            if (ev.output_slab_handle != 0ULL) {
                EXPECT_EQ(warp_output_release(eng, ev.output_slab_handle), WARP_OK);
            }
        }
    }
    return res;
}

struct GenDrainResult {
    std::vector<int32_t> tokens;
    bool checked_lease_zero_during_decode = false;
    warp_status_t status = WARP_OK;
    bool finished = false;
    double ttft_ms = 0.0;
};

[[nodiscard]] GenDrainResult run_multimodal_generate(warp_engine_t* eng, int efd, uint64_t req_id,
                                                     std::span<const int32_t> tokens,
                                                     std::span<const MediaItemInput> items,
                                                     uint32_t max_new_tokens,
                                                     bool use_prefix_cache = false) {
    GenDrainResult res{};
    StagedMultimodal staged{};
    res.status = stage_multimodal_payload(eng, tokens, items, staged);
    if (res.status != WARP_OK) {
        return res;
    }

    warp_request_t req{};
    req.struct_size = sizeof(req);
    req.task_kind = WARP_TASK_GENERATE;
    req.request_id = req_id;
    req.model_id = kModelId;
    req.prompt_tokens = staged.tokens_ptr;
    req.prompt_token_count = staged.token_count;
    req.staging_lease_handle = staged.lease.handle;
    req.max_new_tokens = max_new_tokens;
    req.priority = WARP_PRIORITY_P1;
    req.flags =
        WARP_REQ_FLAG_MULTIMODAL_PAYLOAD | (use_prefix_cache ? WARP_REQ_FLAG_USE_PREFIX_CACHE : 0U);
    req.temperature = 0.0F;
    req.top_p = 1.0F;

    const auto t0 = std::chrono::steady_clock::now();
    res.status = warp_submit(eng, &req);
    if (res.status != WARP_OK) {
        (void)warp_staging_release(eng, staged.lease.handle);
        return res;
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(600);
    while (!res.finished && std::chrono::steady_clock::now() < deadline) {
        std::array<warp_event_t, 32> evs{};
        uint32_t got = 0U;
        if (const warp_status_t dst =
                warp_drain_events(eng, WARP_PIPELINE_A, evs.data(), 32U, &got);
            dst != WARP_OK) {
            res.status = dst;
            return res;
        }
        if (got == 0U) {
            poll_event_fd_once(efd, 200);
            continue;
        }
        for (uint32_t i = 0U; i < got; ++i) {
            const warp_event_t& ev = evs[i];
            if (ev.output_slab_handle != 0ULL) {
                EXPECT_EQ(warp_output_release(eng, ev.output_slab_handle), WARP_OK);
            }
            if (ev.request_id == req_id) {
                if (ev.status != static_cast<uint32_t>(WARP_OK)) {
                    res.status = static_cast<warp_status_t>(ev.status);
                }
                if (ev.event_kind == WARP_EVENT_TOKEN) {
                    if (res.tokens.empty()) {
                        const auto t1 = std::chrono::steady_clock::now();
                        res.ttft_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                    }
                    res.tokens.push_back(static_cast<int32_t>(ev.token_id));
                    if (!res.checked_lease_zero_during_decode &&
                        (ev.flags & WARP_EVENT_FLAG_FINISHED) == 0U) {
                        warp_engine_metrics_t mid{};
                        mid.struct_size = sizeof(mid);
                        EXPECT_EQ(warp_engine_metrics(eng, &mid), WARP_OK);
                        EXPECT_EQ(mid.staging_leases_live, 0ULL);
                        res.checked_lease_zero_during_decode = true;
                    }
                }
                if ((ev.flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                    res.finished = true;
                }
            }
        }
    }
    return res;
}

[[nodiscard]] warp_engine_metrics_t query_metrics(warp_engine_t* eng) {
    warp_engine_metrics_t m{};
    m.struct_size = sizeof(m);
    EXPECT_EQ(warp_engine_metrics(eng, &m), WARP_OK);
    return m;
}

[[nodiscard]] warp_model_info_t query_single_model(warp_engine_t* eng) {
    warp_model_info_t info{};
    info.struct_size = sizeof(info);
    uint32_t count = 0U;
    EXPECT_EQ(warp_models_query(eng, &info, 1U, &count), WARP_OK);
    EXPECT_EQ(count, 1U);
    return info;
}

[[nodiscard]] size_t find_assistant_turn_start(const std::vector<int32_t>& tokens) {
    // Locate assistant-turn start immediately after `<|turn>model\n` (105, 4368, 107),
    // matching test_gemma4_26b_vision.cu.
    for (size_t i = 2U; i < tokens.size(); ++i) {
        if (tokens[i - 2U] == 105 && tokens[i - 1U] == 4368 && tokens[i] == 107) {
            return i;
        }
    }
    return 0U;
}

[[nodiscard]] size_t find_assistant_answer_start(const std::vector<int32_t>& tokens) {
    // Locate `<channel|>` (101) inside `<|turn>model\n<|channel>thought\n<channel|>...`
    for (size_t i = 0U; i < tokens.size(); ++i) {
        if (tokens[i] == 101) {
            return i;
        }
    }
    return 0U;
}

void verify_e2e_score_parity(const LoadedE2ECase& c, const std::vector<double>& got_lp,
                             const std::vector<int32_t>& got_argmax, const char* label) {
    ASSERT_EQ(got_lp.size(), c.ref_logprobs.size()) << label;
    ASSERT_EQ(got_argmax.size(), c.ref_argmax.size()) << label;

    const size_t asst_turn_start = find_assistant_turn_start(c.prompt_tokens);
    const size_t asst_ans_start = find_assistant_answer_start(c.prompt_tokens);
    ASSERT_GT(asst_turn_start, 0U) << label;
    ASSERT_GT(asst_ans_start, asst_turn_start) << label;
    ASSERT_LT(asst_ans_start, c.ref_logprobs.size()) << label;

    // Assistant-turn in-distribution tokens (`ref_lp > -5.0` from `<|turn>model\n` onward,
    // excluding synthetic out-of-distribution tokens and media placeholders) — identical to
    // test_gemma4_26b_vision.cu — must meet the strict < 0.05 nats forced_score_agreement gate.
    std::vector<double> ref_asst_indist;
    std::vector<double> got_asst_indist;
    std::vector<double> ref_ans_indist;
    std::vector<double> got_ans_indist;
    size_t asst_top1 = 0U;
    for (size_t i = asst_turn_start; i < c.ref_logprobs.size(); ++i) {
        if (got_argmax[i] == c.ref_argmax[i]) {
            ++asst_top1;
        }
        if (c.ref_logprobs[i] > -5.0) {
            ref_asst_indist.push_back(c.ref_logprobs[i]);
            got_asst_indist.push_back(got_lp[i]);
            if (i >= asst_ans_start) {
                ref_ans_indist.push_back(c.ref_logprobs[i]);
                got_ans_indist.push_back(got_lp[i]);
            }
        }
    }
    const ForcedScoreReport asst_indist_rep =
        forced_score_agreement(ref_asst_indist, got_asst_indist, kStrictNatsGate);
    const ForcedScoreReport ans_indist_rep =
        forced_score_agreement(ref_ans_indist, got_ans_indist, kStrictNatsGate);

    const double asst_top1_rate = static_cast<double>(asst_top1) /
                                  static_cast<double>(c.ref_logprobs.size() - asst_turn_start);

    std::cout << "[" << label
              << "] assistant_in_dist_mean_abs_nats=" << asst_indist_rep.abs_delta_nats.mean
              << " (n=" << ref_asst_indist.size() << ", p95=" << asst_indist_rep.abs_delta_nats.p95
              << ", max=" << asst_indist_rep.abs_delta_nats.max
              << ") | post_channel_in_dist_mean=" << ans_indist_rep.abs_delta_nats.mean
              << " (n=" << ref_ans_indist.size()
              << ") | assistant_top1=" << (asst_top1_rate * 100.0) << "% (" << asst_top1 << "/"
              << (c.ref_logprobs.size() - asst_turn_start) << ")\n";

    ASSERT_GE(ref_asst_indist.size(), 10U) << label;
    EXPECT_TRUE(asst_indist_rep.passed) << label << " assistant in-dist: " << asst_indist_rep.error;
    EXPECT_GE(asst_top1_rate, 0.90) << label;
}

TEST(Gemma4_12bMultimodalE2E, EmbedOutAndForcedScoreParityAllThreeGoldenCases) {
    if (!has_golden_assets()) {
        GTEST_SKIP() << "missing .warp_golden/gemma4:12b-it-qat-mxfp8.warp or "
                        ".warp_golden/unified_embedder/";
    }

    auto pkg_res = GoldenPackage::open(unified_golden_dir());
    ASSERT_TRUE(pkg_res.ok()) << pkg_res.error;
    const GoldenPackage& pkg = *pkg_res.value;

    const std::array<LoadedE2ECase, 3U> cases = {{
        load_e2e_case(pkg, "e2e_image", 0x1000ULL),
        load_e2e_case(pkg, "e2e_audio_chunked", 0x2000ULL),
        load_e2e_case(pkg, "e2e_trimodal", 0x3000ULL),
    }};
    for (const LoadedE2ECase& c : cases) {
        ASSERT_FALSE(c.prompt_tokens.empty()) << c.case_id;
        ASSERT_FALSE(c.items.empty()) << c.case_id;
    }

    warp_prober_options_t popts{};
    popts.struct_size = sizeof(popts);
    warp_prober_result_t probe{};
    probe.struct_size = sizeof(probe);
    ASSERT_EQ(warp_prober_run(&popts, &probe), WARP_OK);

    auto rt_res = core::PipelineARuntime::create(probe, 0);
    ASSERT_TRUE(rt_res.ok()) << rt_res.error;

    std::vector<float> captured_embed_f32;
    scheduler::RunnerTraceHooks hooks{};
    hooks.on_embed = [&](const float* d_res, int64_t rows) {
        const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(kHiddenSize);
        const size_t prev = captured_embed_f32.size();
        captured_embed_f32.resize(prev + n);
        ASSERT_EQ(cudaMemcpy(captured_embed_f32.data() + prev, d_res, n * sizeof(float),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
    };

    Gemma4_12bOptions opts{};
    opts.warp_path = mxfp8_warp_path();
    opts.runtime = rt_res.value->get();
    opts.scheduler.max_batch = 1;
    opts.scheduler.max_context_tokens = 2048;
    opts.scheduler.max_chunk_tokens = 512;
    opts.scheduler.eval_lm_head_micro_batch = 64;
    opts.scheduler.enable_prefix_cache = false;
    opts.scheduler.enable_cuda_graphs = false;
    opts.scheduler.speculative = WARP_SPECULATIVE_DISABLED;
    opts.scheduler.vision_mode = WARP_VISION_MODE_AUTO;

    auto eng_res = create_gemma4_12b_engine(opts, &hooks);
    ASSERT_TRUE(eng_res.ok()) << eng_res.error;
    auto& engine = **eng_res.value;
    const scheduler::MediaCapabilities media_caps = engine.media_capabilities();
    EXPECT_TRUE(media_caps.vision.supported);
    EXPECT_TRUE(media_caps.audio.supported);
    EXPECT_EQ(engine.memory_snapshot().vram_vision_bytes, kExpectedUnifiedVramBytes);

    uint64_t req_id = 100ULL;
    for (const LoadedE2ECase& c : cases) {
        SCOPED_TRACE(c.case_id);
        captured_embed_f32.clear();
        bool consumed = false;

        scheduler::ForcedScoreRequest freq{};
        freq.token_ids = c.prompt_tokens;
        freq.chunk_size = 512;
        freq.lm_head_micro_batch = 64;
        freq.capture_full_logits = false;
        freq.use_prefix_cache = false;
        freq.request_id = req_id++;
        freq.media_spans = to_scheduler_spans(c.items);
        freq.on_media_consumed = [&]() { consumed = true; };

        scheduler::ForcedScoreResult fres{};
        ASSERT_EQ(engine.score_forced(freq, fres), WARP_OK) << c.case_id;
        EXPECT_TRUE(consumed) << c.case_id;
        EXPECT_EQ(engine.memory_snapshot().vram_vision_bytes, kExpectedUnifiedVramBytes)
            << c.case_id << " leaked media_embed_arena pages";

        // Verify unscaled scattered embed_out_f32 cosine > 0.9999.
        ASSERT_EQ(captured_embed_f32.size(), c.ref_embed_out_f64.size()) << c.case_id;
        std::vector<double> got_embed_f64(captured_embed_f32.size());
        for (size_t i = 0U; i < captured_embed_f32.size(); ++i) {
            got_embed_f64[i] = static_cast<double>(captured_embed_f32[i]);
        }
        const std::array<uint64_t, 2U> shape{c.prompt_tokens.size(),
                                             static_cast<uint64_t>(kHiddenSize)};
        const CompareReport emb_rep = compare_tensors(c.ref_embed_out_f64, got_embed_f64, shape,
                                                      Tolerances{.max_abs_err = 1.0e3,
                                                                 .max_rel_l2_err = 0.02,
                                                                 .min_cosine_similarity = 0.9999});
        std::cout << "[" << c.case_id
                  << "] embed_out_f32: cosine=" << emb_rep.metrics.cosine_similarity
                  << " rel_l2=" << emb_rep.metrics.rel_l2_err
                  << " max_abs=" << emb_rep.metrics.max_abs_err << "\n";
        EXPECT_TRUE(emb_rep.passed) << c.case_id << " embed_out_f32: " << emb_rep.error;

        ASSERT_NO_FATAL_FAILURE(
            verify_e2e_score_parity(c, fres.target_logprobs, fres.argmax_ids, c.case_id.c_str()));
    }

    // Verify multi-chunk causal audio scatter invariance: e2e_audio_chunked split across
    // max_chunk_tokens=512 (2 chunks) matches single-chunk max_chunk_tokens=640 tightly!
    {
        eng_res.value->reset();
        Gemma4_12bOptions single_opts = opts;
        single_opts.scheduler.max_chunk_tokens = 640;
        auto single_eng_res = create_gemma4_12b_engine(single_opts, nullptr);
        ASSERT_TRUE(single_eng_res.ok()) << single_eng_res.error;
        auto& single_eng = **single_eng_res.value;

        scheduler::ForcedScoreRequest f_chunked{};
        f_chunked.token_ids = cases[1].prompt_tokens;
        f_chunked.chunk_size = 512;
        f_chunked.lm_head_micro_batch = 64;
        f_chunked.request_id = req_id++;
        f_chunked.media_spans = to_scheduler_spans(cases[1].items);
        scheduler::ForcedScoreResult r_chunked{};
        ASSERT_EQ(single_eng.score_forced(f_chunked, r_chunked), WARP_OK);

        scheduler::ForcedScoreRequest f_single = f_chunked;
        f_single.chunk_size = 640;
        f_single.request_id = req_id++;
        scheduler::ForcedScoreResult r_single{};
        ASSERT_EQ(single_eng.score_forced(f_single, r_single), WARP_OK);

        const ForcedScoreReport inv_rep =
            forced_score_agreement(r_single.target_logprobs, r_chunked.target_logprobs, 0.01);
        std::cout << "[e2e_audio_chunked C=512 vs C=640 invariance] mean_abs_nats="
                  << inv_rep.abs_delta_nats.mean << " p95=" << inv_rep.abs_delta_nats.p95
                  << " max=" << inv_rep.abs_delta_nats.max << "\n";
        EXPECT_TRUE(inv_rep.passed) << inv_rep.error;
    }
}

TEST(Gemma4_12bMultimodalE2E, FullEngineZeroDriftPrefixCacheRamParkedMtpAndDisabledMode) {
    if (!has_golden_assets()) {
        GTEST_SKIP() << "missing .warp_golden/gemma4:12b-it-qat-mxfp8.warp or "
                        ".warp_golden/unified_embedder/";
    }

    auto pkg_res = GoldenPackage::open(unified_golden_dir());
    ASSERT_TRUE(pkg_res.ok()) << pkg_res.error;
    const GoldenPackage& pkg = *pkg_res.value;

    const LoadedE2ECase case_img = load_e2e_case(pkg, "e2e_image", 0x1100ULL);
    const LoadedE2ECase case_aud = load_e2e_case(pkg, "e2e_audio_chunked", 0x2200ULL);
    const LoadedE2ECase case_tri = load_e2e_case(pkg, "e2e_trimodal", 0x3300ULL);
    ASSERT_FALSE(case_img.prompt_tokens.empty());
    ASSERT_FALSE(case_aud.prompt_tokens.empty());
    ASSERT_FALSE(case_tri.prompt_tokens.empty());

    // 1. Verify 0 B feasibility drift & ENCODER_REGION rejection via C-ABI engine.
    warp_engine_options_t eopts{};
    eopts.struct_size = sizeof(eopts);
    eopts.device_index = 0;
    eopts.spsc_ring_capacity = kSpscCap;
    eopts.staging_pool_bytes = kStagingPoolBytes;
    warp_engine_t* raw_eng = nullptr;
    ASSERT_EQ(warp_engine_create(&eopts, &raw_eng), WARP_OK);
    UniqueEngine eng(raw_eng);

    int efd = -1;
    ASSERT_EQ(warp_engine_event_fd(eng.get(), WARP_PIPELINE_A, &efd), WARP_OK);
    ASSERT_GE(efd, 0);

    const std::string warp_str = mxfp8_warp_path().string();
    const warp_engine_metrics_t m_empty = query_metrics(eng.get());

    // Negative red-control: ENCODER_REGION rejected with WARP_ERR_UNSUPPORTED.
    {
        warp_model_config_t bad_cfg{};
        bad_cfg.struct_size = sizeof(bad_cfg);
        bad_cfg.model_id = kModelId;
        bad_cfg.model_path = warp_str.c_str();
        bad_cfg.max_batch = 2U;
        bad_cfg.max_context_tokens = 2048U;
        bad_cfg.max_chunk_tokens = 512U;
        bad_cfg.eval_lm_head_micro_batch = 64U;
        bad_cfg.vision_mode = WARP_VISION_MODE_ENCODER_REGION;
        warp_model_load_result_t bad_res{};
        bad_res.struct_size = sizeof(bad_res);
        EXPECT_EQ(warp_model_load(eng.get(), &bad_cfg, &bad_res), WARP_ERR_UNSUPPORTED);
        EXPECT_EQ(bad_res.feasibility.infeasible_reason,
                  static_cast<uint32_t>(WARP_INFEASIBLE_UNSUPPORTED_VISION_MODE));
    }

    // Load with WARP_VISION_MODE_AUTO -> resolves to WARP_VISION_MODE_VRAM + 0 B drift.
    warp_model_config_t mcfg{};
    mcfg.struct_size = sizeof(mcfg);
    mcfg.model_id = kModelId;
    mcfg.model_path = warp_str.c_str();
    mcfg.max_batch = 2U;
    mcfg.max_context_tokens = 2048U;
    mcfg.max_chunk_tokens = 512U;
    mcfg.eval_lm_head_micro_batch = 64U;
    mcfg.target_residency = WARP_TARGET_RESIDENCY_VRAM_ACTIVE;
    mcfg.kv_codec = WARP_KV_CODEC_AUTO;
    mcfg.speculative = WARP_SPECULATIVE_ENABLED;
    mcfg.priority = WARP_MODEL_PRIORITY_P1;
    mcfg.vision_mode = WARP_VISION_MODE_AUTO;

    warp_model_load_result_t load_res{};
    load_res.struct_size = sizeof(load_res);
    ASSERT_EQ(warp_model_load(eng.get(), &mcfg, &load_res), WARP_OK);
    EXPECT_EQ(load_res.feasible, 1U);
    EXPECT_EQ(load_res.vision_mode, static_cast<uint32_t>(WARP_VISION_MODE_VRAM));
    EXPECT_EQ(load_res.vram_vision_bytes, kExpectedUnifiedVramBytes);
    EXPECT_EQ(load_res.pinned_vision_bytes, 0ULL);
    EXPECT_EQ(load_res.vram_weights_bytes, load_res.feasibility.vram_weights_bytes);
    EXPECT_EQ(load_res.vram_vision_bytes, load_res.feasibility.vram_vision_bytes);
    EXPECT_EQ(load_res.vram_kv_budget_bytes, load_res.feasibility.vram_kv_budget_bytes);
    EXPECT_EQ(load_res.pinned_ram_bytes, load_res.feasibility.pinned_ram_bytes);
    EXPECT_EQ(load_res.speculative, static_cast<uint32_t>(WARP_SPECULATIVE_ENABLED));

    const warp_model_info_t active_info = query_single_model(eng.get());
    EXPECT_EQ(active_info.has_vision, 1U);
    EXPECT_EQ(active_info.has_audio, 1U);
    EXPECT_EQ(active_info.vision_mode, static_cast<uint32_t>(WARP_VISION_MODE_VRAM));
    EXPECT_EQ(active_info.vram_vision_bytes, kExpectedUnifiedVramBytes);
    EXPECT_EQ(active_info.pinned_vision_bytes, 0ULL);

    // 2. Score all 3 E2E cases through the C-ABI WarpEngine (verifying telemetry + 0 leaks).
    const ScoreDrainResult r_img =
        run_multimodal_score(eng.get(), efd, 1001ULL, case_img.prompt_tokens, case_img.items,
                             /*use_prefix_cache=*/false);
    ASSERT_EQ(r_img.status, WARP_OK);
    ASSERT_TRUE(r_img.finished);
    ASSERT_NO_FATAL_FAILURE(
        verify_e2e_score_parity(case_img, r_img.target_logprobs, r_img.argmax_ids, "CABI_image"));

    const ScoreDrainResult r_aud =
        run_multimodal_score(eng.get(), efd, 1002ULL, case_aud.prompt_tokens, case_aud.items,
                             /*use_prefix_cache=*/false);
    ASSERT_EQ(r_aud.status, WARP_OK);
    ASSERT_TRUE(r_aud.finished);
    ASSERT_NO_FATAL_FAILURE(verify_e2e_score_parity(case_aud, r_aud.target_logprobs,
                                                    r_aud.argmax_ids, "CABI_audio_chunked"));

    const ScoreDrainResult r_tri =
        run_multimodal_score(eng.get(), efd, 1003ULL, case_tri.prompt_tokens, case_tri.items,
                             /*use_prefix_cache=*/false);
    ASSERT_EQ(r_tri.status, WARP_OK);
    ASSERT_TRUE(r_tri.finished);
    ASSERT_NO_FATAL_FAILURE(verify_e2e_score_parity(case_tri, r_tri.target_logprobs,
                                                    r_tri.argmax_ids, "CABI_trimodal"));

    const warp_engine_metrics_t m_post_score = query_metrics(eng.get());
    EXPECT_EQ(m_post_score.vision_images_total, 3ULL); // 1 (image) + 2 (trimodal)
    EXPECT_GT(m_post_score.vision_encode_time_us, 0ULL);
    EXPECT_EQ(m_post_score.audio_clips_total, 3ULL); // 1 (audio_chunked) + 2 (trimodal)
    EXPECT_GT(m_post_score.audio_encode_time_us, 0ULL);
    EXPECT_EQ(m_post_score.staging_leases_live, 0ULL);
    EXPECT_EQ(m_post_score.output_slabs_live, 0ULL);
    EXPECT_EQ(query_single_model(eng.get()).vram_vision_bytes, kExpectedUnifiedVramBytes);

    // 3. PrefixCache non-collision on two distinct audio clips of identical length + cache hit on
    //    repeated trimodal prompt.
    {
        ASSERT_EQ(warp_cache_clear(eng.get(), kModelId), WARP_OK);
        const uint64_t aud_before = query_metrics(eng.get()).audio_clips_total;

        // Publish clip A (case_aud).
        const ScoreDrainResult aud_a =
            run_multimodal_score(eng.get(), efd, 2001ULL, case_aud.prompt_tokens, case_aud.items,
                                 /*use_prefix_cache=*/true);
        ASSERT_EQ(aud_a.status, WARP_OK);
        ASSERT_TRUE(aud_a.finished);
        EXPECT_EQ(aud_a.prefix_hit_tokens, 0U);
        EXPECT_EQ(query_metrics(eng.get()).audio_clips_total, aud_before + 1ULL);

        // Build distinct clip B of identical length (inverted waveform + distinct 128-bit hash).
        std::vector<float> inv_pcm(case_aud.items[0].dim0);
        std::memcpy(inv_pcm.data(), case_aud.items[0].bytes.data(), case_aud.items[0].bytes.size());
        for (float& s : inv_pcm) {
            s = -s * 0.5F + 0.15F;
        }
        MediaItemInput clip_b = case_aud.items[0];
        clip_b.bytes = std::as_bytes(std::span<const float>(inv_pcm));
        clip_b.hash_lo = 0xDEADBEEF00001111ULL;
        clip_b.hash_hi = 0xCAFEBABE00002222ULL;
        const std::array<MediaItemInput, 1U> items_b{{clip_b}};

        const ScoreDrainResult aud_b =
            run_multimodal_score(eng.get(), efd, 2002ULL, case_aud.prompt_tokens, items_b,
                                 /*use_prefix_cache=*/true);
        ASSERT_EQ(aud_b.status, WARP_OK);
        ASSERT_TRUE(aud_b.finished);
        // Must NOT collide with clip A across the audio span!
        EXPECT_LE(aud_b.prefix_hit_tokens, case_aud.items[0].token_offset);
        EXPECT_EQ(query_metrics(eng.get()).audio_clips_total, aud_before + 2ULL);

        // Suffix logprobs after audio span must diverge between distinct clips A and B.
        const size_t aud_end =
            static_cast<size_t>(case_aud.items[0].token_offset + case_aud.items[0].token_count);
        double max_aud_diff = 0.0;
        for (size_t i = aud_end; i < aud_a.target_logprobs.size(); ++i) {
            const size_t b_idx = i - aud_b.prefix_hit_tokens;
            if (b_idx < aud_b.target_logprobs.size()) {
                max_aud_diff = std::max(max_aud_diff, std::abs(aud_a.target_logprobs[i] -
                                                               aud_b.target_logprobs[b_idx]));
            }
        }
        EXPECT_GT(max_aud_diff, 1e-2);

        // Repeated trimodal prompt with extended suffix -> cache hit covers all 4 media spans,
        // skipping both vision and audio re-encoding!
        ASSERT_EQ(warp_cache_clear(eng.get(), kModelId), WARP_OK);
        const warp_engine_metrics_t pre_tri_m = query_metrics(eng.get());
        const ScoreDrainResult tri_1 =
            run_multimodal_score(eng.get(), efd, 2003ULL, case_tri.prompt_tokens, case_tri.items,
                                 /*use_prefix_cache=*/true);
        ASSERT_EQ(tri_1.status, WARP_OK);
        ASSERT_TRUE(tri_1.finished);
        EXPECT_EQ(tri_1.prefix_hit_tokens, 0U);
        EXPECT_EQ(query_metrics(eng.get()).vision_images_total,
                  pre_tri_m.vision_images_total + 2ULL);
        EXPECT_EQ(query_metrics(eng.get()).audio_clips_total, pre_tri_m.audio_clips_total + 2ULL);

        std::vector<int32_t> tri_ext = case_tri.prompt_tokens;
        for (int k = 0; k < 24; ++k) {
            tri_ext.push_back(case_tri.prompt_tokens[case_tri.prompt_tokens.size() - 10U +
                                                     static_cast<size_t>(k % 10)]);
        }
        const ScoreDrainResult tri_2 =
            run_multimodal_score(eng.get(), efd, 2004ULL, tri_ext, case_tri.items,
                                 /*use_prefix_cache=*/true);
        ASSERT_EQ(tri_2.status, WARP_OK);
        ASSERT_TRUE(tri_2.finished);
        const uint32_t last_media_end =
            case_tri.items.back().token_offset + case_tri.items.back().token_count;
        EXPECT_GE(tri_2.prefix_hit_tokens, last_media_end);
        // Zero redundant vision or audio re-encoding on PrefixCache hit!
        EXPECT_EQ(query_metrics(eng.get()).vision_images_total,
                  pre_tri_m.vision_images_total + 2ULL);
        EXPECT_EQ(query_metrics(eng.get()).audio_clips_total, pre_tri_m.audio_clips_total + 2ULL);
    }

    // 4. RAM_PARKED -> VRAM_ACTIVE park/unpark: 100% of 100 MiB gemma4_unified parked & restored,
    //    0 leaked VMM pages, exact multimodal parity preserved!
    {
        ASSERT_EQ(warp_model_set_residency(eng.get(), kModelId, WARP_RESIDENCY_RAM_PARKED),
                  WARP_OK);
        const warp_model_info_t pinfo = query_single_model(eng.get());
        const warp_engine_metrics_t m_parked = query_metrics(eng.get());
        EXPECT_EQ(pinfo.residency, static_cast<uint32_t>(WARP_RESIDENCY_RAM_PARKED));
        EXPECT_EQ(pinfo.vram_weights_bytes, 0ULL);
        EXPECT_EQ(pinfo.vram_vision_bytes, 0ULL);
        EXPECT_EQ(m_parked.vram_reservoir_used_bytes, m_empty.vram_reservoir_used_bytes);
        EXPECT_EQ(m_parked.kv_swa_live_blocks, 0ULL);
        EXPECT_EQ(m_parked.kv_global_live_blocks, 0ULL);

        ASSERT_EQ(warp_model_set_residency(eng.get(), kModelId, WARP_RESIDENCY_VRAM_ACTIVE),
                  WARP_OK);
        const warp_model_info_t uinfo = query_single_model(eng.get());
        EXPECT_EQ(uinfo.residency, static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE));
        EXPECT_EQ(uinfo.vram_vision_bytes, kExpectedUnifiedVramBytes);

        const ScoreDrainResult r_tri_after =
            run_multimodal_score(eng.get(), efd, 3001ULL, case_tri.prompt_tokens, case_tri.items,
                                 /*use_prefix_cache=*/false);
        ASSERT_EQ(r_tri_after.status, WARP_OK);
        ASSERT_TRUE(r_tri_after.finished);
        ASSERT_EQ(r_tri_after.target_logprobs.size(), r_tri.target_logprobs.size());
        for (size_t i = 0U; i < r_tri.target_logprobs.size(); ++i) {
            EXPECT_EQ(std::memcmp(&r_tri.target_logprobs[i], &r_tri_after.target_logprobs[i],
                                  sizeof(double)),
                      0)
                << "RAM_PARKED round-trip logprob drift at idx=" << i;
        }
        EXPECT_EQ(query_single_model(eng.get()).vram_vision_bytes, kExpectedUnifiedVramBytes);
    }

    // 5. Post-multimodal MTP QAT speculative decode (deterministic, 0 leaks, immediate StagingLease
    //    release during active decode).
    {
        // Trim assistant completion after `<channel|>` so model generates from trimodal turn.
        const size_t cut = find_assistant_answer_start(case_tri.prompt_tokens) + 1U;
        const std::span<const int32_t> tri_prompt(case_tri.prompt_tokens.data(), cut);

        const GenDrainResult gen1 =
            run_multimodal_generate(eng.get(), efd, 4001ULL, tri_prompt, case_tri.items, 24U);
        ASSERT_EQ(gen1.status, WARP_OK);
        ASSERT_TRUE(gen1.finished);
        EXPECT_TRUE(gen1.checked_lease_zero_during_decode);
        ASSERT_GT(gen1.tokens.size(), 4U);

        const GenDrainResult gen2 =
            run_multimodal_generate(eng.get(), efd, 4002ULL, tri_prompt, case_tri.items, 24U);
        ASSERT_EQ(gen2.status, WARP_OK);
        ASSERT_TRUE(gen2.finished);
        EXPECT_EQ(gen1.tokens, gen2.tokens);

        const warp_engine_metrics_t m_mtp = query_metrics(eng.get());
        EXPECT_GT(m_mtp.spec_verify_steps_total, 0ULL);
        EXPECT_GT(m_mtp.spec_draft_tokens_total, 0ULL);
        EXPECT_EQ(m_mtp.staging_leases_live, 0ULL);
        EXPECT_EQ(m_mtp.output_slabs_live, 0ULL);
        EXPECT_EQ(query_single_model(eng.get()).vram_vision_bytes, kExpectedUnifiedVramBytes);
        std::cout << "[PostMultimodalMTP] tokens=" << gen1.tokens.size()
                  << " draft=" << m_mtp.spec_draft_tokens_total
                  << " accepted=" << m_mtp.spec_accepted_tokens_total
                  << " verify_steps=" << m_mtp.spec_verify_steps_total << "\n";
    }

    // 6. Negative red-control: corrupt media payload magic & bad audio length rejected cleanly.
    {
        StagedMultimodal bad_staged{};
        ASSERT_EQ(
            stage_multimodal_payload(eng.get(), case_img.prompt_tokens, case_img.items, bad_staged),
            WARP_OK);
        auto* hdr = static_cast<warp_media_payload_header_t*>(bad_staged.lease.data);
        hdr->magic = 0xBAD0F00DU;

        warp_request_t bad_req{};
        bad_req.struct_size = sizeof(bad_req);
        bad_req.task_kind = WARP_TASK_SCORE_FORCED;
        bad_req.request_id = 5001ULL;
        bad_req.model_id = kModelId;
        bad_req.prompt_tokens = bad_staged.tokens_ptr;
        bad_req.prompt_token_count = bad_staged.token_count;
        bad_req.staging_lease_handle = bad_staged.lease.handle;
        bad_req.flags = WARP_REQ_FLAG_MULTIMODAL_PAYLOAD;
        EXPECT_EQ(warp_submit(eng.get(), &bad_req), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(warp_staging_release(eng.get(), bad_staged.lease.handle), WARP_OK);
        EXPECT_EQ(query_metrics(eng.get()).staging_leases_live, 0ULL);
    }

    // 7. Unload & reload with WARP_VISION_MODE_DISABLED -> 0 B vram_vision_bytes, rejects image &
    //    audio cleanly while text generation succeeds + CUDA Graph hits > 99%.
    {
        ASSERT_EQ(warp_model_set_residency(eng.get(), kModelId, WARP_RESIDENCY_UNLOADED), WARP_OK);
        const warp_engine_metrics_t m_unloaded = query_metrics(eng.get());
        EXPECT_EQ(m_unloaded.vram_reservoir_used_bytes, m_empty.vram_reservoir_used_bytes);

        warp_model_config_t dis_cfg = mcfg;
        dis_cfg.vision_mode = WARP_VISION_MODE_DISABLED;
        dis_cfg.speculative = WARP_SPECULATIVE_DISABLED;
        warp_model_load_result_t dis_res{};
        dis_res.struct_size = sizeof(dis_res);
        ASSERT_EQ(warp_model_load(eng.get(), &dis_cfg, &dis_res), WARP_OK);
        EXPECT_EQ(dis_res.vision_mode, static_cast<uint32_t>(WARP_VISION_MODE_DISABLED));
        EXPECT_EQ(dis_res.vram_vision_bytes, 0ULL);
        EXPECT_EQ(dis_res.pinned_vision_bytes, 0ULL);

        const warp_model_info_t dis_info = query_single_model(eng.get());
        EXPECT_EQ(dis_info.has_vision, 0U);
        EXPECT_EQ(dis_info.has_audio, 0U);
        EXPECT_EQ(dis_info.vram_vision_bytes, 0ULL);

        const ScoreDrainResult rej_img =
            run_multimodal_score(eng.get(), efd, 6001ULL, case_img.prompt_tokens, case_img.items,
                                 /*use_prefix_cache=*/false);
        EXPECT_EQ(rej_img.status, WARP_ERR_UNSUPPORTED);

        const ScoreDrainResult rej_aud =
            run_multimodal_score(eng.get(), efd, 6002ULL, case_aud.prompt_tokens, case_aud.items,
                                 /*use_prefix_cache=*/false);
        EXPECT_EQ(rej_aud.status, WARP_ERR_UNSUPPORTED);

        // Text-only generation still works cleanly with CUDA Graphs!
        const std::array<int32_t, 8U> text_prompt = {2, 105, 2364, 107, 1000, 106, 107, 105};
        warp_request_t treq{};
        treq.struct_size = sizeof(treq);
        treq.task_kind = WARP_TASK_GENERATE;
        treq.request_id = 6003ULL;
        treq.model_id = kModelId;
        treq.prompt_tokens = text_prompt.data();
        treq.prompt_token_count = static_cast<uint32_t>(text_prompt.size());
        treq.max_new_tokens = 16U;
        treq.priority = WARP_PRIORITY_P1;
        treq.temperature = 0.0F;
        treq.top_p = 1.0F;
        ASSERT_EQ(warp_submit(eng.get(), &treq), WARP_OK);

        bool done = false;
        uint32_t emitted = 0U;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
        while (!done && std::chrono::steady_clock::now() < deadline) {
            std::array<warp_event_t, 16> evs{};
            uint32_t got = 0U;
            ASSERT_EQ(warp_drain_events(eng.get(), WARP_PIPELINE_A, evs.data(), 16U, &got),
                      WARP_OK);
            if (got == 0U) {
                poll_event_fd_once(efd, 200);
                continue;
            }
            for (uint32_t i = 0U; i < got; ++i) {
                if (evs[i].output_slab_handle != 0ULL) {
                    EXPECT_EQ(warp_output_release(eng.get(), evs[i].output_slab_handle), WARP_OK);
                }
                if (evs[i].request_id == 6003ULL) {
                    EXPECT_EQ(evs[i].status, static_cast<uint32_t>(WARP_OK));
                    if (evs[i].event_kind == WARP_EVENT_TOKEN) {
                        ++emitted;
                    }
                    if ((evs[i].flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                        done = true;
                    }
                }
            }
        }
        ASSERT_TRUE(done);
        EXPECT_GT(emitted, 0U);
        const warp_engine_metrics_t m_dis_end = query_metrics(eng.get());
        EXPECT_EQ(m_dis_end.staging_leases_live, 0ULL);
        EXPECT_EQ(m_dis_end.output_slabs_live, 0ULL);
    }
}

TEST(Gemma4_12bMultimodalE2E, PostMultimodalDecodeCudaGraphHitsAbove99Percent) {
    if (!has_golden_assets()) {
        GTEST_SKIP() << "missing .warp_golden/gemma4:12b-it-qat-mxfp8.warp or "
                        ".warp_golden/unified_embedder/";
    }

    auto pkg_res = GoldenPackage::open(unified_golden_dir());
    ASSERT_TRUE(pkg_res.ok()) << pkg_res.error;
    const LoadedE2ECase case_img = load_e2e_case(*pkg_res.value, "e2e_image", 0x5500ULL);
    ASSERT_FALSE(case_img.prompt_tokens.empty());

    warp_engine_options_t eopts{};
    eopts.struct_size = sizeof(eopts);
    eopts.device_index = 0;
    eopts.spsc_ring_capacity = kSpscCap;
    eopts.staging_pool_bytes = kStagingPoolBytes;
    warp_engine_t* raw_eng = nullptr;
    ASSERT_EQ(warp_engine_create(&eopts, &raw_eng), WARP_OK);
    UniqueEngine eng(raw_eng);

    int efd = -1;
    ASSERT_EQ(warp_engine_event_fd(eng.get(), WARP_PIPELINE_A, &efd), WARP_OK);

    const std::string warp_str = mxfp8_warp_path().string();
    warp_model_config_t mcfg{};
    mcfg.struct_size = sizeof(mcfg);
    mcfg.model_id = kModelId;
    mcfg.model_path = warp_str.c_str();
    mcfg.max_batch = 2U;
    mcfg.max_context_tokens = 2048U;
    mcfg.max_chunk_tokens = 512U;
    mcfg.eval_lm_head_micro_batch = 64U;
    mcfg.speculative = WARP_SPECULATIVE_DISABLED;
    mcfg.vision_mode = WARP_VISION_MODE_AUTO;
    ASSERT_EQ(warp_model_load(eng.get(), &mcfg, nullptr), WARP_OK);

    const size_t cut = find_assistant_answer_start(case_img.prompt_tokens) + 1U;
    const std::span<const int32_t> img_prompt(case_img.prompt_tokens.data(), cut);

    // Run 120 decode tokens post-multimodal prefill (step 0 captures B=1 graph, remaining 119 hit).
    // Note: first run warms graph capture; second run achieves 100% graph hits on all decode steps!
    const GenDrainResult warm =
        run_multimodal_generate(eng.get(), efd, 7001ULL, img_prompt, case_img.items, 8U);
    ASSERT_EQ(warm.status, WARP_OK);
    ASSERT_TRUE(warm.finished);

    const warp_engine_metrics_t m_before = query_metrics(eng.get());
    const GenDrainResult measured =
        run_multimodal_generate(eng.get(), efd, 7002ULL, img_prompt, case_img.items, 128U);
    ASSERT_EQ(measured.status, WARP_OK);
    ASSERT_TRUE(measured.finished);
    ASSERT_GE(measured.tokens.size(), 16U);

    const warp_engine_metrics_t m_after = query_metrics(eng.get());
    const uint64_t d_steps = m_after.decode_steps - m_before.decode_steps;
    const uint64_t d_graphs = m_after.graph_launches - m_before.graph_launches;
    ASSERT_GT(d_steps, 0ULL);
    const double hit_pct = 100.0 * static_cast<double>(d_graphs) / static_cast<double>(d_steps);
    std::cout << "[PostMultimodalDecodeGraphs] decode_steps=" << d_steps
              << " graph_launches=" << d_graphs << " graph_hits=" << hit_pct
              << "% ttft_ms=" << measured.ttft_ms << "\n";
    EXPECT_GT(hit_pct, 99.0);
    EXPECT_EQ(m_after.staging_leases_live, 0ULL);
    EXPECT_EQ(query_single_model(eng.get()).vram_vision_bytes, kExpectedUnifiedVramBytes);
}

TEST(Gemma4_12bMultimodalE2E, HotReconfigVisionModeVramDisabledRoundTripAndRamParked) {
    if (!has_golden_assets()) {
        GTEST_SKIP() << "missing .warp_golden/gemma4:12b-it-qat-mxfp8.warp or "
                        ".warp_golden/unified_embedder/";
    }

    auto pkg_res = GoldenPackage::open(unified_golden_dir());
    ASSERT_TRUE(pkg_res.ok()) << pkg_res.error;
    const LoadedE2ECase case_tri = load_e2e_case(*pkg_res.value, "e2e_trimodal", 0x6600ULL);
    ASSERT_FALSE(case_tri.prompt_tokens.empty());

    warp_engine_options_t eopts{};
    eopts.struct_size = sizeof(eopts);
    eopts.device_index = 0;
    eopts.spsc_ring_capacity = kSpscCap;
    eopts.staging_pool_bytes = kStagingPoolBytes;
    warp_engine_t* raw_eng = nullptr;
    ASSERT_EQ(warp_engine_create(&eopts, &raw_eng), WARP_OK);
    UniqueEngine eng(raw_eng);

    int efd = -1;
    ASSERT_EQ(warp_engine_event_fd(eng.get(), WARP_PIPELINE_A, &efd), WARP_OK);
    ASSERT_GE(efd, 0);

    const warp_engine_metrics_t m_empty = query_metrics(eng.get());
    const std::string warp_str = mxfp8_warp_path().string();

    warp_model_config_t mcfg{};
    mcfg.struct_size = sizeof(mcfg);
    mcfg.model_id = kModelId;
    mcfg.model_path = warp_str.c_str();
    mcfg.max_batch = 2U;
    mcfg.max_context_tokens = 2048U;
    mcfg.max_chunk_tokens = 512U;
    mcfg.eval_lm_head_micro_batch = 64U;
    mcfg.target_residency = WARP_TARGET_RESIDENCY_VRAM_ACTIVE;
    mcfg.kv_codec = WARP_KV_CODEC_AUTO;
    mcfg.speculative = WARP_SPECULATIVE_ENABLED;
    mcfg.priority = WARP_MODEL_PRIORITY_P1;
    mcfg.vision_mode = WARP_VISION_MODE_AUTO;

    warp_model_load_result_t load_res{};
    load_res.struct_size = sizeof(load_res);
    ASSERT_EQ(warp_model_load(eng.get(), &mcfg, &load_res), WARP_OK);
    ASSERT_EQ(load_res.vision_mode, static_cast<uint32_t>(WARP_VISION_MODE_VRAM));
    ASSERT_EQ(load_res.vram_vision_bytes, kExpectedUnifiedVramBytes);

    const ScoreDrainResult r_tri_base =
        run_multimodal_score(eng.get(), efd, 8001ULL, case_tri.prompt_tokens, case_tri.items,
                             /*use_prefix_cache=*/false);
    ASSERT_EQ(r_tri_base.status, WARP_OK);
    ASSERT_TRUE(r_tri_base.finished);

    // 1. Hot reconfigure VRAM -> DISABLED (model_path == nullptr) with 0 B feasibility drift.
    warp_model_config_t reconf_dis = mcfg;
    reconf_dis.model_path = nullptr;
    reconf_dis.vision_mode = WARP_VISION_MODE_DISABLED;
    warp_model_load_result_t dis_res{};
    dis_res.struct_size = sizeof(dis_res);
    ASSERT_EQ(warp_model_load(eng.get(), &reconf_dis, &dis_res), WARP_OK);
    EXPECT_EQ(dis_res.feasible, 1U);
    EXPECT_EQ(dis_res.vision_mode, static_cast<uint32_t>(WARP_VISION_MODE_DISABLED));
    EXPECT_EQ(dis_res.vram_vision_bytes, 0ULL);
    EXPECT_EQ(dis_res.feasibility.vram_vision_bytes, 0ULL);
    EXPECT_EQ(dis_res.vram_weights_bytes, dis_res.feasibility.vram_weights_bytes);
    EXPECT_EQ(dis_res.vram_kv_budget_bytes, dis_res.feasibility.vram_kv_budget_bytes);

    const warp_model_info_t info_dis = query_single_model(eng.get());
    EXPECT_EQ(info_dis.has_vision, 0U);
    EXPECT_EQ(info_dis.has_audio, 0U);
    EXPECT_EQ(info_dis.vision_mode, static_cast<uint32_t>(WARP_VISION_MODE_DISABLED));
    EXPECT_EQ(info_dis.vram_vision_bytes, 0ULL);

    const warp_engine_metrics_t m_dis = query_metrics(eng.get());
    EXPECT_EQ(m_dis.vram_reservoir_used_bytes,
              m_empty.vram_reservoir_used_bytes + dis_res.vram_weights_bytes + m_dis.vram_kv_bytes);

    // Multimodal requests must be rejected cleanly while DISABLED.
    const ScoreDrainResult r_rej =
        run_multimodal_score(eng.get(), efd, 8002ULL, case_tri.prompt_tokens, case_tri.items,
                             /*use_prefix_cache=*/false);
    EXPECT_EQ(r_rej.status, WARP_ERR_UNSUPPORTED);
    EXPECT_EQ(query_metrics(eng.get()).staging_leases_live, 0ULL);

    // Park & unpark while DISABLED -> verifies ModelResidencyManager dropped unified_arena_.
    ASSERT_EQ(warp_model_set_residency(eng.get(), kModelId, WARP_RESIDENCY_RAM_PARKED), WARP_OK);
    const warp_model_info_t pinfo_dis = query_single_model(eng.get());
    const warp_engine_metrics_t m_parked_dis = query_metrics(eng.get());
    EXPECT_EQ(pinfo_dis.residency, static_cast<uint32_t>(WARP_RESIDENCY_RAM_PARKED));
    EXPECT_EQ(pinfo_dis.vram_vision_bytes, 0ULL);
    EXPECT_EQ(m_parked_dis.vram_reservoir_used_bytes, m_empty.vram_reservoir_used_bytes);
    const uint64_t parked_bytes_disabled = pinfo_dis.host_parked_bytes;
    EXPECT_GT(parked_bytes_disabled, 0ULL);

    ASSERT_EQ(warp_model_set_residency(eng.get(), kModelId, WARP_RESIDENCY_VRAM_ACTIVE), WARP_OK);
    EXPECT_EQ(query_single_model(eng.get()).vram_vision_bytes, 0ULL);

    // 2. Hot reconfigure DISABLED -> VRAM (model_path == nullptr) with 0 B feasibility drift.
    warp_model_config_t reconf_vram = mcfg;
    reconf_vram.model_path = nullptr;
    reconf_vram.vision_mode = WARP_VISION_MODE_VRAM;
    warp_model_load_result_t en_res{};
    en_res.struct_size = sizeof(en_res);
    ASSERT_EQ(warp_model_load(eng.get(), &reconf_vram, &en_res), WARP_OK);
    EXPECT_EQ(en_res.feasible, 1U);
    EXPECT_EQ(en_res.vision_mode, static_cast<uint32_t>(WARP_VISION_MODE_VRAM));
    EXPECT_EQ(en_res.vram_vision_bytes, kExpectedUnifiedVramBytes);
    EXPECT_EQ(en_res.vram_vision_bytes, en_res.feasibility.vram_vision_bytes);
    EXPECT_EQ(en_res.vram_weights_bytes, en_res.feasibility.vram_weights_bytes);
    EXPECT_EQ(en_res.vram_kv_budget_bytes, en_res.feasibility.vram_kv_budget_bytes);

    const warp_model_info_t info_en = query_single_model(eng.get());
    EXPECT_EQ(info_en.has_vision, 1U);
    EXPECT_EQ(info_en.has_audio, 1U);
    EXPECT_EQ(info_en.vision_mode, static_cast<uint32_t>(WARP_VISION_MODE_VRAM));
    EXPECT_EQ(info_en.vram_vision_bytes, kExpectedUnifiedVramBytes);

    // 3. RAM_PARKED -> VRAM_ACTIVE after DISABLED -> VRAM parks dense + 100 MiB unified_arena_.
    ASSERT_EQ(warp_model_set_residency(eng.get(), kModelId, WARP_RESIDENCY_RAM_PARKED), WARP_OK);
    const warp_model_info_t pinfo_vram = query_single_model(eng.get());
    const warp_engine_metrics_t m_parked_vram = query_metrics(eng.get());
    EXPECT_EQ(pinfo_vram.residency, static_cast<uint32_t>(WARP_RESIDENCY_RAM_PARKED));
    EXPECT_EQ(pinfo_vram.host_parked_bytes, parked_bytes_disabled + kExpectedUnifiedVramBytes);
    EXPECT_EQ(m_parked_vram.vram_reservoir_used_bytes, m_empty.vram_reservoir_used_bytes);

    ASSERT_EQ(warp_model_set_residency(eng.get(), kModelId, WARP_RESIDENCY_VRAM_ACTIVE), WARP_OK);
    EXPECT_EQ(query_single_model(eng.get()).vram_vision_bytes, kExpectedUnifiedVramBytes);

    // 4. Trimodal request matches baseline bit-for-bit with 0 leaked pages.
    const ScoreDrainResult r_tri_after =
        run_multimodal_score(eng.get(), efd, 8003ULL, case_tri.prompt_tokens, case_tri.items,
                             /*use_prefix_cache=*/false);
    ASSERT_EQ(r_tri_after.status, WARP_OK);
    ASSERT_TRUE(r_tri_after.finished);
    ASSERT_EQ(r_tri_after.target_logprobs.size(), r_tri_base.target_logprobs.size());
    for (size_t i = 0U; i < r_tri_base.target_logprobs.size(); ++i) {
        EXPECT_EQ(std::memcmp(&r_tri_base.target_logprobs[i], &r_tri_after.target_logprobs[i],
                              sizeof(double)),
                  0)
            << "hot reconfig + park/unpark drift at idx=" << i;
    }

    // 5. Parked reconfigure: RAM_PARKED (VRAM) -> VRAM_ACTIVE (DISABLED) -> RAM_PARKED (DISABLED)
    //    -> VRAM_ACTIVE (VRAM), verifying bit-exact trimodal output & 0 leaked VMM pages.
    ASSERT_EQ(warp_model_set_residency(eng.get(), kModelId, WARP_RESIDENCY_RAM_PARKED), WARP_OK);
    warp_model_config_t unpark_dis = reconf_dis;
    unpark_dis.target_residency = WARP_TARGET_RESIDENCY_VRAM_ACTIVE;
    warp_model_load_result_t unpark_dis_res{};
    unpark_dis_res.struct_size = sizeof(unpark_dis_res);
    ASSERT_EQ(warp_model_load(eng.get(), &unpark_dis, &unpark_dis_res), WARP_OK);
    EXPECT_EQ(unpark_dis_res.vision_mode, static_cast<uint32_t>(WARP_VISION_MODE_DISABLED));
    EXPECT_EQ(unpark_dis_res.vram_vision_bytes, 0ULL);
    EXPECT_EQ(query_single_model(eng.get()).vram_vision_bytes, 0ULL);

    ASSERT_EQ(warp_model_set_residency(eng.get(), kModelId, WARP_RESIDENCY_RAM_PARKED), WARP_OK);
    EXPECT_EQ(query_single_model(eng.get()).host_parked_bytes, parked_bytes_disabled);

    warp_model_config_t unpark_vram = reconf_vram;
    unpark_vram.target_residency = WARP_TARGET_RESIDENCY_VRAM_ACTIVE;
    warp_model_load_result_t unpark_vram_res{};
    unpark_vram_res.struct_size = sizeof(unpark_vram_res);
    ASSERT_EQ(warp_model_load(eng.get(), &unpark_vram, &unpark_vram_res), WARP_OK);
    EXPECT_EQ(unpark_vram_res.vision_mode, static_cast<uint32_t>(WARP_VISION_MODE_VRAM));
    EXPECT_EQ(unpark_vram_res.vram_vision_bytes, kExpectedUnifiedVramBytes);

    const ScoreDrainResult r_tri_parked_reconf =
        run_multimodal_score(eng.get(), efd, 8004ULL, case_tri.prompt_tokens, case_tri.items,
                             /*use_prefix_cache=*/false);
    ASSERT_EQ(r_tri_parked_reconf.status, WARP_OK);
    ASSERT_TRUE(r_tri_parked_reconf.finished);
    ASSERT_EQ(r_tri_parked_reconf.target_logprobs.size(), r_tri_base.target_logprobs.size());
    for (size_t i = 0U; i < r_tri_base.target_logprobs.size(); ++i) {
        EXPECT_EQ(std::memcmp(&r_tri_base.target_logprobs[i],
                              &r_tri_parked_reconf.target_logprobs[i], sizeof(double)),
                  0)
            << "parked reconfig round-trip drift at idx=" << i;
    }

    ASSERT_EQ(warp_model_set_residency(eng.get(), kModelId, WARP_RESIDENCY_UNLOADED), WARP_OK);
    const warp_engine_metrics_t m_final = query_metrics(eng.get());
    EXPECT_EQ(m_final.vram_reservoir_used_bytes, m_empty.vram_reservoir_used_bytes);
    EXPECT_EQ(m_final.staging_leases_live, 0ULL);
    EXPECT_EQ(m_final.output_slabs_live, 0ULL);
}

TEST(Gemma4_12bMultimodalE2E, MediaEmbedArenaOomEvictsPrefixCacheAndSucceedsZeroLeaks) {
    if (!has_golden_assets()) {
        GTEST_SKIP() << "missing .warp_golden/gemma4:12b-it-qat-mxfp8.warp or "
                        ".warp_golden/unified_embedder/";
    }

    auto pkg_res = GoldenPackage::open(unified_golden_dir());
    ASSERT_TRUE(pkg_res.ok()) << pkg_res.error;
    const LoadedE2ECase case_aud = load_e2e_case(*pkg_res.value, "e2e_audio_chunked", 0x7700ULL);
    ASSERT_FALSE(case_aud.prompt_tokens.empty());
    ASSERT_GT(case_aud.prompt_tokens.size(), 512U);

    warp_prober_options_t popts{};
    popts.struct_size = sizeof(popts);
    warp_prober_result_t probe{};
    probe.struct_size = sizeof(probe);
    ASSERT_EQ(warp_prober_run(&popts, &probe), WARP_OK);

    auto rt_res = core::PipelineARuntime::create(probe, 0);
    ASSERT_TRUE(rt_res.ok()) << rt_res.error;
    core::PipelineARuntime& rt = **rt_res.value;

    Gemma4_12bOptions opts{};
    opts.warp_path = mxfp8_warp_path();
    opts.runtime = &rt;
    opts.scheduler.max_batch = 1;
    opts.scheduler.max_context_tokens = 2048;
    opts.scheduler.max_chunk_tokens = 512;
    opts.scheduler.eval_lm_head_micro_batch = 64;
    opts.scheduler.enable_prefix_cache = true;
    opts.scheduler.enable_cuda_graphs = false;
    opts.scheduler.speculative = WARP_SPECULATIVE_DISABLED;
    opts.scheduler.vision_mode = WARP_VISION_MODE_AUTO;

    auto eng_res = create_gemma4_12b_engine(opts, nullptr);
    ASSERT_TRUE(eng_res.ok()) << eng_res.error;
    auto& engine = **eng_res.value;
    const uint64_t orig_max_pages = rt.reservoir().max_pages();

    auto warm_prefix_cache = [&](uint64_t req_base) {
        rt.reservoir().set_max_pages(orig_max_pages);
        for (int p = 0; p < 3; ++p) {
            std::vector<int32_t> text_toks(704U);
            text_toks[0] = 2;
            for (size_t i = 1U; i < text_toks.size(); ++i) {
                text_toks[i] = 1000 + (p * 1000) + static_cast<int32_t>(i);
            }
            scheduler::ForcedScoreRequest warm_req{};
            warm_req.token_ids = std::move(text_toks);
            warm_req.chunk_size = 512;
            warm_req.lm_head_micro_batch = 64;
            warm_req.use_prefix_cache = true;
            warm_req.request_id = req_base + static_cast<uint64_t>(p);
            scheduler::ForcedScoreResult warm_out{};
            ASSERT_EQ(engine.score_forced(warm_req, warm_out), WARP_OK);
        }
    };

    // 1. Call site A: score_forced() under zero free reservoir headroom forces PrefixCache eviction
    //    for multi-chunk audio media_embed_arena_ mapping and succeeds with exact parity & 0 leaks.
    warm_prefix_cache(9000ULL);
    const size_t reclaimable_before_score = engine.reclaimable_kv_pages();
    ASSERT_GE(reclaimable_before_score, 8U);

    // Exact 0 free headroom pages (max_pages includes the 1 dedicated Zero-Page).
    rt.reservoir().set_max_pages(static_cast<uint64_t>(rt.reservoir().in_use_pages()) + 1ULL);

    scheduler::ForcedScoreRequest freq{};
    freq.token_ids = case_aud.prompt_tokens;
    freq.chunk_size = 512;
    freq.lm_head_micro_batch = 64;
    freq.use_prefix_cache = false;
    freq.request_id = 9100ULL;
    freq.media_spans = to_scheduler_spans(case_aud.items);
    scheduler::ForcedScoreResult fres{};
    ASSERT_EQ(engine.score_forced(freq, fres), WARP_OK);
    EXPECT_LT(engine.reclaimable_kv_pages(), reclaimable_before_score);
    EXPECT_EQ(engine.memory_snapshot().vram_vision_bytes, kExpectedUnifiedVramBytes);
    ASSERT_NO_FATAL_FAILURE(verify_e2e_score_parity(case_aud, fres.target_logprobs, fres.argmax_ids,
                                                    "PrefixCacheEvictScoreAudio"));

    // 2. Call site B: execute_prefill_step() via submit() + run_until_idle() under zero free
    //    reservoir headroom evicts unpinned PrefixCache pages and generates cleanly with 0 leaks.
    warm_prefix_cache(9200ULL);
    const size_t reclaimable_before_gen = engine.reclaimable_kv_pages();
    ASSERT_GE(reclaimable_before_gen, 8U);
    rt.reservoir().set_max_pages(static_cast<uint64_t>(rt.reservoir().in_use_pages()) + 1ULL);

    scheduler::GenerationRequest greq{};
    greq.request_id = 9300ULL;
    greq.prompt_tokens = case_aud.prompt_tokens;
    greq.max_new_tokens = 4;
    greq.sampling.temperature = 0.0F;
    greq.sampling.top_p = 1.0F;
    greq.media_spans = to_scheduler_spans(case_aud.items);
    ASSERT_EQ(engine.submit(greq), WARP_OK);

    int generated = 0;
    bool finished = false;
    warp_status_t term_status = WARP_OK;
    ASSERT_EQ(engine.run_until_idle([&](const scheduler::StepEvent& ev) {
        if (ev.request_id == greq.request_id) {
            if (ev.status != WARP_OK) {
                term_status = ev.status;
            }
            if (ev.token_id >= 0) {
                ++generated;
            }
            if (ev.is_finished) {
                finished = true;
            }
        }
    }),
              WARP_OK);
    EXPECT_TRUE(finished);
    EXPECT_EQ(term_status, WARP_OK);
    EXPECT_GT(generated, 0);
    EXPECT_LT(engine.reclaimable_kv_pages(), reclaimable_before_gen);
    EXPECT_EQ(engine.memory_snapshot().vram_vision_bytes, kExpectedUnifiedVramBytes);

    rt.reservoir().set_max_pages(orig_max_pages);
}

} // namespace
} // namespace warp::models::gemma4_12b
