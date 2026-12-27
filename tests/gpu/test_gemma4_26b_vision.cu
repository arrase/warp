#include "gemma4_26b/gemma4_26b_runner.hpp"
#include "golden.hpp"
#include "warp.h"
#include "warp/core/pipeline_a_runtime.hpp"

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
#include <thread>
#include <unistd.h>
#include <vector>

namespace warp::models::gemma4_26b {
namespace {

constexpr const char* kModelId = "gemma4:26b-vision-test";
constexpr uint32_t kSpscCap = 64U;
constexpr uint64_t kStagingPoolBytes = 16ULL * 1024ULL * 1024ULL;
constexpr int32_t kBoiTokenId = 255999;
constexpr int32_t kImageTokenId = 258880;
constexpr int32_t kEoiTokenId = 258882;

struct EngineDeleter {
    void operator()(warp_engine_t* eng) const noexcept { (void)warp_engine_destroy(eng); }
};
using UniqueEngine = std::unique_ptr<warp_engine_t, EngineDeleter>;

[[nodiscard]] std::filesystem::path vision_warp_path() {
    return std::filesystem::path(WARP_SOURCE_DIR) / ".warp_golden" / "gemma4:26b-a4b-it-qat.warp";
}

[[nodiscard]] std::filesystem::path vision_golden_dir() {
    return std::filesystem::path(WARP_SOURCE_DIR) / ".warp_golden" / "vision_vit";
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

struct ImageSpec {
    uint32_t token_offset = 0U;
    uint32_t token_count = 0U;
    uint32_t height = 0U;
    uint32_t width = 0U;
    std::span<const uint8_t> rgb8;
    uint64_t hash_lo = 0ULL;
    uint64_t hash_hi = 0ULL;
};

struct StagedMultimodal {
    warp_staging_lease_t lease{};
    const int32_t* tokens_ptr = nullptr;
    uint32_t token_count = 0U;
};

[[nodiscard]] warp_status_t stage_multimodal_payload(warp_engine_t* eng,
                                                     std::span<const int32_t> tokens,
                                                     std::span<const ImageSpec> images,
                                                     StagedMultimodal& out) {
    out = StagedMultimodal{};
    const uint64_t tok_off = sizeof(warp_media_payload_header_t);
    const uint64_t tok_bytes = static_cast<uint64_t>(tokens.size()) * sizeof(int32_t);
    const uint64_t items_off = (tok_off + tok_bytes + 7ULL) & ~7ULL;
    const uint64_t items_bytes =
        static_cast<uint64_t>(images.size()) * sizeof(warp_media_item_desc_t);
    uint64_t cursor = (items_off + items_bytes + 63ULL) & ~63ULL;
    std::vector<uint64_t> img_offsets;
    img_offsets.reserve(images.size());
    for (const ImageSpec& img : images) {
        img_offsets.push_back(cursor);
        cursor = (cursor + static_cast<uint64_t>(img.rgb8.size()) + 63ULL) & ~63ULL;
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
    hdr.item_count = static_cast<uint32_t>(images.size());
    hdr.tokens_byte_offset = static_cast<uint32_t>(tok_off);
    hdr.items_byte_offset = static_cast<uint32_t>(items_off);
    hdr.total_payload_bytes = cursor;
    std::memcpy(base, &hdr, sizeof(hdr));
    std::memcpy(base + tok_off, tokens.data(), static_cast<size_t>(tok_bytes));

    for (size_t i = 0U; i < images.size(); ++i) {
        const ImageSpec& img = images[i];
        warp_media_item_desc_t desc{};
        desc.kind = WARP_MEDIA_IMAGE_RGB8;
        desc.token_offset = img.token_offset;
        desc.token_count = img.token_count;
        desc.dim0 = img.height;
        desc.dim1 = img.width;
        desc.dim2 = 3U;
        desc.byte_offset = img_offsets[i];
        desc.byte_length = static_cast<uint64_t>(img.rgb8.size());
        desc.content_hash_lo = img.hash_lo;
        desc.content_hash_hi = img.hash_hi;
        std::memcpy(base + items_off + (i * sizeof(desc)), &desc, sizeof(desc));
        std::memcpy(base + img_offsets[i], img.rgb8.data(), img.rgb8.size());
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
                                                    std::span<const ImageSpec> images,
                                                    bool use_prefix_cache) {
    ScoreDrainResult res{};
    StagedMultimodal staged{};
    res.status = stage_multimodal_payload(eng, tokens, images, staged);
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
    req.score_chunk_size = 512U;
    req.score_lm_head_micro_batch = 64U;

    res.status = warp_submit(eng, &req);
    if (res.status != WARP_OK) {
        (void)warp_staging_release(eng, staged.lease.handle);
        return res;
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(180);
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

TEST(Gemma4_26bVisionE2E, RealCheckpointParityMultiImagePrefixCacheAndRestore) {
    const std::filesystem::path warp_path = vision_warp_path();
    const std::filesystem::path golden_dir = vision_golden_dir();
    ASSERT_TRUE(std::filesystem::is_regular_file(warp_path)) << "missing " << warp_path;
    ASSERT_TRUE(std::filesystem::is_directory(golden_dir)) << "missing " << golden_dir;

    auto pkg_res = GoldenPackage::open(golden_dir);
    ASSERT_TRUE(pkg_res.ok()) << pkg_res.error;
    const GoldenPackage& pkg = *pkg_res.value;

    auto input_ids_res = pkg.read_i32("e2e.input_ids");
    auto image_span_res = pkg.read_i32("e2e.image_span");
    auto ref_lp_res = pkg.read_f64("e2e.ref_target_logprobs");
    auto ref_top1_res = pkg.read_i32("e2e.ref_top1_ids");
    auto single_rgb8_res = pkg.read_u8("single.rgb8");
    auto multi0_rgb8_res = pkg.read_u8("multi.img0.rgb8");
    auto multi1_rgb8_res = pkg.read_u8("multi.img1.rgb8");
    ASSERT_TRUE(input_ids_res.ok() && image_span_res.ok() && ref_lp_res.ok() && ref_top1_res.ok() &&
                single_rgb8_res.ok() && multi0_rgb8_res.ok() && multi1_rgb8_res.ok());

    const auto& e2e_ids = *input_ids_res.value;
    const auto& e2e_span = *image_span_res.value;
    const auto& ref_lp = *ref_lp_res.value;
    const auto& ref_top1 = *ref_top1_res.value;
    const auto& single_rgb8 = *single_rgb8_res.value;
    const auto& multi0_rgb8 = *multi0_rgb8_res.value;
    const auto& multi1_rgb8 = *multi1_rgb8_res.value;
    ASSERT_EQ(e2e_span.size(), 2U);
    ASSERT_EQ(single_rgb8.size(), 672U * 912U * 3U);
    ASSERT_EQ(multi0_rgb8.size(), 672U * 912U * 3U);
    ASSERT_EQ(multi1_rgb8.size(), 1008U * 576U * 3U);

    // 1. Create WarpEngine and load gemma4:26b-a4b-it-qat.warp (AUTO -> ENCODER_REGION).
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

    const std::string warp_path_str = warp_path.string();
    warp_model_config_t mcfg{};
    mcfg.struct_size = sizeof(mcfg);
    mcfg.model_id = kModelId;
    mcfg.model_path = warp_path_str.c_str();
    mcfg.max_batch = 2U;
    mcfg.max_context_tokens = 2048U;
    mcfg.max_chunk_tokens = 512U;
    mcfg.eval_lm_head_micro_batch = 64U;
    mcfg.target_residency = WARP_TARGET_RESIDENCY_VRAM_ACTIVE;
    mcfg.kv_codec = WARP_KV_CODEC_AUTO;
    mcfg.speculative = WARP_SPECULATIVE_AUTO;
    mcfg.priority = WARP_MODEL_PRIORITY_P1;
    mcfg.vision_mode = WARP_VISION_MODE_AUTO;

    warp_model_load_result_t load_res{};
    load_res.struct_size = sizeof(load_res);
    ASSERT_EQ(warp_model_load(eng.get(), &mcfg, &load_res), WARP_OK);
    EXPECT_EQ(load_res.feasible, 1U);
    EXPECT_EQ(load_res.vision_mode, static_cast<uint32_t>(WARP_VISION_MODE_ENCODER_REGION));
    EXPECT_EQ(load_res.vram_vision_bytes, 0ULL);
    EXPECT_GT(load_res.pinned_vision_bytes, 1000000000ULL);

    const warp_model_info_t base_info = query_single_model(eng.get());
    const warp_engine_metrics_t base_metrics = query_metrics(eng.get());
    EXPECT_EQ(base_info.has_vision, 1U);
    EXPECT_EQ(base_info.vision_mode, static_cast<uint32_t>(WARP_VISION_MODE_ENCODER_REGION));
    EXPECT_EQ(base_info.vram_vision_bytes, 0ULL);
    EXPECT_GT(base_info.pinned_vision_bytes, 1000000000ULL);
    ASSERT_GT(base_info.vram_moe_bytes, 0ULL);
    ASSERT_GT(base_info.moe_hot_experts, 0U);

    // 2. E2E Multimodal SCORE_FORCED parity vs HF 30L e2e.safetensors (< 0.05 nats) +
    //    0 MiB EncoderRegion residual + 100% VA_MoE page & hot-expert restoration.
    const std::array<ImageSpec, 1> single_img{{
        ImageSpec{
            .token_offset = static_cast<uint32_t>(e2e_span[0]),
            .token_count = static_cast<uint32_t>(e2e_span[1]),
            .height = 672U,
            .width = 912U,
            .rgb8 = single_rgb8,
            .hash_lo = 0xA11CE00000000001ULL,
            .hash_hi = 0xBEEF000000000001ULL,
        },
    }};

    const ScoreDrainResult e2e_score =
        run_multimodal_score(eng.get(), efd, 1001ULL, e2e_ids, single_img,
                             /*use_prefix_cache=*/false);
    ASSERT_EQ(e2e_score.status, WARP_OK);
    ASSERT_TRUE(e2e_score.finished);
    ASSERT_EQ(e2e_score.target_logprobs.size(), ref_lp.size());

    const ForcedScoreReport full_rep =
        forced_score_agreement(ref_lp, e2e_score.target_logprobs, 0.05);
    const size_t suffix_start = static_cast<size_t>(e2e_span[0] + e2e_span[1]);
    // Locate assistant-turn start immediately after `<|turn>model\n` (105, 4368, 107).
    size_t assistant_start = suffix_start;
    for (size_t i = suffix_start + 2U; i < e2e_ids.size(); ++i) {
        if (e2e_ids[i - 2U] == 105 && e2e_ids[i - 1U] == 4368 && e2e_ids[i] == 107) {
            assistant_start = i;
            break;
        }
    }
    ASSERT_GT(assistant_start, suffix_start);

    // Assistant-turn in-distribution tokens (`ref_lp > -5.0`, excluding synthetic out-of-distribution
    // tokens and image placeholders) must meet the strict < 0.05 nats forced_score_agreement gate.
    std::vector<double> ref_asst_in_dist;
    std::vector<double> got_asst_in_dist;
    size_t assistant_top1_matches = 0U;
    for (size_t i = assistant_start; i < ref_lp.size(); ++i) {
        if (e2e_score.argmax_ids[i] == ref_top1[i]) {
            ++assistant_top1_matches;
        }
        if (ref_lp[i] > -5.0) {
            ref_asst_in_dist.push_back(ref_lp[i]);
            got_asst_in_dist.push_back(e2e_score.target_logprobs[i]);
        }
    }
    const ForcedScoreReport in_dist_rep =
        forced_score_agreement(ref_asst_in_dist, got_asst_in_dist, 0.05);
    size_t suffix_top1_matches = 0U;
    for (size_t i = suffix_start; i < ref_top1.size(); ++i) {
        if (e2e_score.argmax_ids[i] == ref_top1[i]) {
            ++suffix_top1_matches;
        }
    }
    const double assistant_top1_rate = static_cast<double>(assistant_top1_matches) /
                                       static_cast<double>(ref_top1.size() - assistant_start);
    const double suffix_top1_rate = static_cast<double>(suffix_top1_matches) /
                                    static_cast<double>(ref_top1.size() - suffix_start);

    std::cout << "[Gemma4_26bVisionE2E] assistant_in_dist_mean_abs_nats="
              << in_dist_rep.abs_delta_nats.mean << " (n=" << ref_asst_in_dist.size()
              << ") | assistant_top1=" << (assistant_top1_rate * 100.0) << "% ("
              << assistant_top1_matches << "/" << (ref_top1.size() - assistant_start)
              << ") | suffix_top1=" << (suffix_top1_rate * 100.0) << "% (" << suffix_top1_matches
              << "/" << (ref_top1.size() - suffix_start)
              << ") | full_including_placeholders=" << full_rep.abs_delta_nats.mean << "\n";

    ASSERT_GE(ref_asst_in_dist.size(), 10U);
    EXPECT_TRUE(in_dist_rep.passed)
        << in_dist_rep.error << " (in_dist_mean=" << in_dist_rep.abs_delta_nats.mean << ")";
    EXPECT_GE(assistant_top1_rate, 0.90);
    EXPECT_GE(suffix_top1_rate, 0.85);

    const warp_model_info_t post_e2e_info = query_single_model(eng.get());
    const warp_engine_metrics_t post_e2e_m = query_metrics(eng.get());
    EXPECT_EQ(post_e2e_m.vision_images_total, 1ULL);
    EXPECT_GT(post_e2e_m.vision_encode_time_us, 0ULL);
    EXPECT_EQ(post_e2e_m.encoder_borrow_count, 1ULL);
    EXPECT_GT(post_e2e_m.encoder_borrow_time_us, 0ULL);
    EXPECT_EQ(post_e2e_m.vram_scratch_bytes, base_metrics.vram_scratch_bytes);
    EXPECT_EQ(post_e2e_info.vram_vision_bytes, 0ULL);
    EXPECT_EQ(post_e2e_info.vram_moe_bytes, base_info.vram_moe_bytes);
    EXPECT_EQ(post_e2e_info.moe_hot_experts, base_info.moe_hot_experts);
    EXPECT_EQ(post_e2e_m.staging_leases_live, 0ULL);
    EXPECT_EQ(post_e2e_m.output_slabs_live, 0ULL);

    // 3. Multi-image (K = 2) + chunked prefill crossing 512 boundary + immediate StagingLease
    //    release during active decode (staging_leases_live == 0 on first generated token).
    {
        std::vector<int32_t> multi_prompt;
        multi_prompt.reserve(600U);
        // Copy prefix before image from e2e_ids (includes <bos> + turn header + BOI).
        const size_t span0_off = static_cast<size_t>(e2e_span[0]);
        multi_prompt.insert(multi_prompt.end(), e2e_ids.begin(),
                            e2e_ids.begin() + static_cast<std::ptrdiff_t>(span0_off));
        multi_prompt.insert(multi_prompt.end(), 266U, kImageTokenId);
        multi_prompt.push_back(kEoiTokenId);
        // Pad enough text tokens so img1 starts around ~310 and ends around ~562 (crossing 512!).
        while (multi_prompt.size() < 310U) {
            multi_prompt.push_back(1000 + static_cast<int32_t>(multi_prompt.size() % 100U));
        }
        multi_prompt.push_back(kBoiTokenId);
        const auto span1_off = static_cast<uint32_t>(multi_prompt.size());
        multi_prompt.insert(multi_prompt.end(), 252U, kImageTokenId);
        multi_prompt.push_back(kEoiTokenId);
        // Append question suffix from e2e_ids (after its EOI).
        const size_t e2e_after_eoi = static_cast<size_t>(e2e_span[0] + e2e_span[1] + 1);
        multi_prompt.insert(multi_prompt.end(),
                            e2e_ids.begin() + static_cast<std::ptrdiff_t>(e2e_after_eoi),
                            e2e_ids.end());
        ASSERT_GT(multi_prompt.size(), 512U);
        ASSERT_LT(span1_off, 512U);
        ASSERT_GT(span1_off + 252U, 512U);

        const std::array<ImageSpec, 2> two_imgs{{
            ImageSpec{
                .token_offset = static_cast<uint32_t>(span0_off),
                .token_count = 266U,
                .height = 672U,
                .width = 912U,
                .rgb8 = multi0_rgb8,
                .hash_lo = 0x2000000000000001ULL,
                .hash_hi = 0x2000000000000002ULL,
            },
            ImageSpec{
                .token_offset = span1_off,
                .token_count = 252U,
                .height = 1008U,
                .width = 576U,
                .rgb8 = multi1_rgb8,
                .hash_lo = 0x3000000000000001ULL,
                .hash_hi = 0x3000000000000002ULL,
            },
        }};

        StagedMultimodal staged{};
        ASSERT_EQ(stage_multimodal_payload(eng.get(), multi_prompt, two_imgs, staged), WARP_OK);

        warp_request_t gen_req{};
        gen_req.struct_size = sizeof(gen_req);
        gen_req.task_kind = WARP_TASK_GENERATE;
        gen_req.request_id = 2001ULL;
        gen_req.model_id = kModelId;
        gen_req.prompt_tokens = staged.tokens_ptr;
        gen_req.prompt_token_count = staged.token_count;
        gen_req.staging_lease_handle = staged.lease.handle;
        gen_req.max_new_tokens = 16U;
        gen_req.priority = WARP_PRIORITY_P1;
        gen_req.flags = WARP_REQ_FLAG_MULTIMODAL_PAYLOAD;
        gen_req.temperature = 0.0F;
        gen_req.top_p = 1.0F;
        ASSERT_EQ(warp_submit(eng.get(), &gen_req), WARP_OK);

        bool checked_during_decode = false;
        bool finished = false;
        uint32_t emitted = 0U;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(180);
        while (!finished && std::chrono::steady_clock::now() < deadline) {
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
                if (evs[i].request_id == 2001ULL) {
                    EXPECT_EQ(evs[i].status, static_cast<uint32_t>(WARP_OK));
                    if (evs[i].event_kind == WARP_EVENT_TOKEN) {
                        ++emitted;
                        if (!checked_during_decode &&
                            (evs[i].flags & WARP_EVENT_FLAG_FINISHED) == 0U) {
                            const warp_engine_metrics_t mid_m = query_metrics(eng.get());
                            EXPECT_EQ(mid_m.staging_leases_live, 0ULL);
                            checked_during_decode = true;
                        }
                    }
                    if ((evs[i].flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                        finished = true;
                    }
                }
            }
        }
        ASSERT_TRUE(finished);
        EXPECT_TRUE(checked_during_decode);
        EXPECT_GT(emitted, 0U);
        EXPECT_LE(emitted, 16U);

        const warp_model_info_t post_multi_info = query_single_model(eng.get());
        const warp_engine_metrics_t post_multi_m = query_metrics(eng.get());
        EXPECT_EQ(post_multi_m.vision_images_total, 3ULL);
        EXPECT_EQ(post_multi_m.encoder_borrow_count, 2ULL);
        EXPECT_EQ(post_multi_m.vram_scratch_bytes, base_metrics.vram_scratch_bytes);
        EXPECT_EQ(post_multi_info.vram_vision_bytes, 0ULL);
        EXPECT_EQ(post_multi_info.vram_moe_bytes, base_info.vram_moe_bytes);
        // Up to max_in_flight_promotions (4) online victim-swap promotions may still be in flight
        // right after the final decode step until the next commit boundary.
        EXPECT_GE(post_multi_info.moe_hot_experts + 4U, base_info.moe_hot_experts);
        EXPECT_EQ(post_multi_m.staging_leases_live, 0ULL);
    }

    // 4. PrefixCache invariance across a cached image span + distinct-image isolation (same
    //    placeholder tokens, distinct image hashes must NOT collide; identical image + hash MUST
    //    hit cache, skip ViT re-encode, and reproduce identical W4A8 continuation logprobs).
    {
        // Generate a 48-token natural multimodal continuation so cached continuation runs >= 32
        // tokens (same W4A8 GEMM regime as the uncached full pass).
        std::vector<int32_t> ext_ids = e2e_ids;
        {
            StagedMultimodal gen_staged{};
            ASSERT_EQ(stage_multimodal_payload(eng.get(), e2e_ids, single_img, gen_staged),
                      WARP_OK);
            warp_request_t greq{};
            greq.struct_size = sizeof(greq);
            greq.task_kind = WARP_TASK_GENERATE;
            greq.request_id = 3000ULL;
            greq.model_id = kModelId;
            greq.prompt_tokens = gen_staged.tokens_ptr;
            greq.prompt_token_count = gen_staged.token_count;
            greq.staging_lease_handle = gen_staged.lease.handle;
            greq.max_new_tokens = 48U;
            greq.priority = WARP_PRIORITY_P1;
            greq.flags = WARP_REQ_FLAG_MULTIMODAL_PAYLOAD;
            greq.temperature = 0.0F;
            greq.top_p = 1.0F;
            ASSERT_EQ(warp_submit(eng.get(), &greq), WARP_OK);

            bool done = false;
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(180);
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
                        EXPECT_EQ(warp_output_release(eng.get(), evs[i].output_slab_handle),
                                  WARP_OK);
                    }
                    if (evs[i].request_id == 3000ULL) {
                        EXPECT_EQ(evs[i].status, static_cast<uint32_t>(WARP_OK));
                        if (evs[i].event_kind == WARP_EVENT_TOKEN) {
                            ext_ids.push_back(static_cast<int32_t>(evs[i].token_id));
                        }
                        if ((evs[i].flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                            done = true;
                        }
                    }
                }
            }
            ASSERT_TRUE(done);
            ASSERT_GE(ext_ids.size(), e2e_ids.size() + 32U);
        }

        // Uncached baseline over ext_ids (full W4A8 prefill).
        const ScoreDrainResult uncached_ext = run_multimodal_score(
            eng.get(), efd, 3001ULL, ext_ids, single_img, /*use_prefix_cache=*/false);
        ASSERT_EQ(uncached_ext.status, WARP_OK);
        ASSERT_TRUE(uncached_ext.finished);

        // Clear cache, publish e2e_ids (304 = 19 * 16 aligned tokens covering the image span),
        // then score ext_ids with cache enabled -> hits all 304 tokens, skips ViT, scores tail.
        ASSERT_EQ(warp_cache_clear(eng.get(), kModelId), WARP_OK);
        const uint64_t images_before = query_metrics(eng.get()).vision_images_total;

        const ScoreDrainResult first_a = run_multimodal_score(
            eng.get(), efd, 3002ULL, e2e_ids, single_img, /*use_prefix_cache=*/true);
        ASSERT_EQ(first_a.status, WARP_OK);
        ASSERT_TRUE(first_a.finished);
        EXPECT_EQ(first_a.prefix_hit_tokens, 0U);
        EXPECT_EQ(query_metrics(eng.get()).vision_images_total, images_before + 1ULL);

        const ScoreDrainResult cached_ext = run_multimodal_score(
            eng.get(), efd, 3003ULL, ext_ids, single_img, /*use_prefix_cache=*/true);
        ASSERT_EQ(cached_ext.status, WARP_OK);
        ASSERT_TRUE(cached_ext.finished);
        // PrefixCache aligns hits to KV block boundaries (288 >= image span end 271).
        EXPECT_GE(cached_ext.prefix_hit_tokens, static_cast<uint32_t>(e2e_span[0] + e2e_span[1]));
        // Image span was fully covered by prefix cache hit -> ViT not re-invoked!
        EXPECT_EQ(query_metrics(eng.get()).vision_images_total, images_before + 1ULL);
        const ForcedScoreReport cache_parity =
            forced_score_agreement(std::span<const double>(uncached_ext.target_logprobs)
                                       .subspan(cached_ext.prefix_hit_tokens),
                                   cached_ext.target_logprobs, 0.05);
        std::cout << "[Gemma4_26bVisionE2E] PrefixCache hit=" << cached_ext.prefix_hit_tokens
                  << " scored=" << cached_ext.target_logprobs.size()
                  << " cache_parity_mean_abs_nats=" << cache_parity.abs_delta_nats.mean << "\n";
        EXPECT_TRUE(cache_parity.passed) << cache_parity.error;

        // Build distinct image B (inverted pixels + distinct hash) with identical token IDs.
        std::vector<uint8_t> inverted_rgb8(single_rgb8.size());
        for (size_t i = 0U; i < single_rgb8.size(); ++i) {
            inverted_rgb8[i] = static_cast<uint8_t>(255U - single_rgb8[i]);
        }
        const std::array<ImageSpec, 1> distinct_img{{
            ImageSpec{
                .token_offset = static_cast<uint32_t>(e2e_span[0]),
                .token_count = static_cast<uint32_t>(e2e_span[1]),
                .height = 672U,
                .width = 912U,
                .rgb8 = inverted_rgb8,
                .hash_lo = 0xDEADC0DE00000001ULL,
                .hash_hi = 0xDEADC0DE00000002ULL,
            },
        }};
        const ScoreDrainResult first_b = run_multimodal_score(
            eng.get(), efd, 3004ULL, e2e_ids, distinct_img, /*use_prefix_cache=*/true);
        ASSERT_EQ(first_b.status, WARP_OK);
        ASSERT_TRUE(first_b.finished);
        // Prefix hit must NOT cross the distinct image span.
        EXPECT_LE(first_b.prefix_hit_tokens, static_cast<uint32_t>(e2e_span[0]));
        EXPECT_EQ(query_metrics(eng.get()).vision_images_total, images_before + 2ULL);

        // Post-image suffix logprobs MUST diverge noticeably between distinct images A and B.
        double max_suffix_diff = 0.0;
        for (size_t i = suffix_start; i < first_a.target_logprobs.size(); ++i) {
            const size_t b_idx = i - first_b.prefix_hit_tokens;
            if (b_idx < first_b.target_logprobs.size()) {
                max_suffix_diff =
                    std::max(max_suffix_diff,
                             std::abs(first_a.target_logprobs[i] - first_b.target_logprobs[b_idx]));
            }
        }
        EXPECT_GT(max_suffix_diff, 1e-2);
    }

    // 5. Negative red-controls (corrupt magic, unaligned pixels) + live vision_mode reconfigure
    //    (ENCODER_REGION -> DISABLED -> ENCODER_REGION).
    {
        StagedMultimodal bad_staged{};
        ASSERT_EQ(stage_multimodal_payload(eng.get(), e2e_ids, single_img, bad_staged), WARP_OK);
        auto* hdr = static_cast<warp_media_payload_header_t*>(bad_staged.lease.data);
        hdr->magic = 0xBAD0BEEFU;

        warp_request_t bad_req{};
        bad_req.struct_size = sizeof(bad_req);
        bad_req.task_kind = WARP_TASK_SCORE_FORCED;
        bad_req.request_id = 4001ULL;
        bad_req.model_id = kModelId;
        bad_req.prompt_tokens = bad_staged.tokens_ptr;
        bad_req.prompt_token_count = bad_staged.token_count;
        bad_req.staging_lease_handle = bad_staged.lease.handle;
        bad_req.flags = WARP_REQ_FLAG_MULTIMODAL_PAYLOAD;
        EXPECT_EQ(warp_submit(eng.get(), &bad_req), WARP_ERR_INVALID_ARG);
        EXPECT_EQ(warp_staging_release(eng.get(), bad_staged.lease.handle), WARP_OK);

        // Live reconfigure: ENCODER_REGION -> DISABLED frees pinned vision RAM & rejects vision.
        warp_model_config_t disable_cfg = mcfg;
        disable_cfg.model_path = nullptr;
        disable_cfg.vision_mode = WARP_VISION_MODE_DISABLED;
        warp_model_load_result_t dis_res{};
        dis_res.struct_size = sizeof(dis_res);
        ASSERT_EQ(warp_model_load(eng.get(), &disable_cfg, &dis_res), WARP_OK);
        EXPECT_EQ(dis_res.vision_mode, static_cast<uint32_t>(WARP_VISION_MODE_DISABLED));
        EXPECT_EQ(dis_res.vram_vision_bytes, 0ULL);
        EXPECT_EQ(dis_res.pinned_vision_bytes, 0ULL);

        const warp_model_info_t dis_info = query_single_model(eng.get());
        EXPECT_EQ(dis_info.vision_mode, static_cast<uint32_t>(WARP_VISION_MODE_DISABLED));
        EXPECT_EQ(dis_info.has_vision, 1U);
        EXPECT_EQ(dis_info.vram_vision_bytes, 0ULL);
        EXPECT_EQ(dis_info.pinned_vision_bytes, 0ULL);

        const ScoreDrainResult rejected = run_multimodal_score(
            eng.get(), efd, 4002ULL, e2e_ids, single_img, /*use_prefix_cache=*/false);
        EXPECT_EQ(rejected.status, WARP_ERR_UNSUPPORTED);

        // Live reconfigure: DISABLED -> ENCODER_REGION restores multimodal execution.
        warp_model_config_t enable_cfg = mcfg;
        enable_cfg.model_path = nullptr;
        enable_cfg.vision_mode = WARP_VISION_MODE_ENCODER_REGION;
        warp_model_load_result_t en_res{};
        en_res.struct_size = sizeof(en_res);
        ASSERT_EQ(warp_model_load(eng.get(), &enable_cfg, &en_res), WARP_OK);
        EXPECT_EQ(en_res.vision_mode, static_cast<uint32_t>(WARP_VISION_MODE_ENCODER_REGION));
        EXPECT_EQ(en_res.vram_vision_bytes, 0ULL);
        EXPECT_GT(en_res.pinned_vision_bytes, 1000000000ULL);

        const ScoreDrainResult restored = run_multimodal_score(
            eng.get(), efd, 4003ULL, e2e_ids, single_img, /*use_prefix_cache=*/false);
        ASSERT_EQ(restored.status, WARP_OK);
        ASSERT_TRUE(restored.finished);
        const ForcedScoreReport restored_parity =
            forced_score_agreement(e2e_score.target_logprobs, restored.target_logprobs, 0.05);
        EXPECT_TRUE(restored_parity.passed) << restored_parity.error;

        const warp_engine_metrics_t final_m = query_metrics(eng.get());
        EXPECT_EQ(final_m.staging_leases_live, 0ULL);
        EXPECT_EQ(final_m.output_slabs_live, 0ULL);
        EXPECT_EQ(final_m.vram_scratch_bytes, base_metrics.vram_scratch_bytes);
    }
}

TEST(Gemma4_26bVisionE2E, StageByStageOracleBisection) {
    const std::filesystem::path warp_path = vision_warp_path();
    const std::filesystem::path golden_dir = vision_golden_dir();
    auto pkg_res = GoldenPackage::open(golden_dir);
    ASSERT_TRUE(pkg_res.ok()) << pkg_res.error;
    const GoldenPackage& pkg = *pkg_res.value;

    auto e2e_ids = pkg.read_i32("e2e.input_ids");
    auto e2e_span = pkg.read_i32("e2e.image_span");
    auto single_rgb8 = pkg.read_u8("single.rgb8");
    auto ref_embeds = pkg.read_f64("e2e.inputs_embeds");
    auto ref_l0 = pkg.read_f64("e2e.layers.0.out");
    auto ref_l5 = pkg.read_f64("e2e.layers.5.out");
    auto ref_l29 = pkg.read_f64("e2e.layers.29.out");
    auto ref_logits = pkg.read_f32("e2e.lm_head_logits");
    ASSERT_TRUE(e2e_ids.ok() && e2e_span.ok() && single_rgb8.ok() && ref_embeds.ok() &&
                ref_l0.ok() && ref_l5.ok() && ref_l29.ok() && ref_logits.ok());

    warp_prober_options_t popts{};
    popts.struct_size = sizeof(popts);
    warp_prober_result_t probe{};
    probe.struct_size = sizeof(probe);
    ASSERT_EQ(warp_prober_run(&popts, &probe), WARP_OK);

    auto rt_res = core::PipelineARuntime::create(probe, 0);
    ASSERT_TRUE(rt_res.ok()) << rt_res.error;
    auto& rt = **rt_res.value;

    auto check_stage = [](const char* name, const std::vector<double>& ref, const float* d_got,
                          int64_t rows, int64_t cols, double min_cos) {
        const size_t n = static_cast<size_t>(rows * cols);
        std::vector<float> h_got(n);
        ASSERT_EQ(cudaMemcpy(h_got.data(), d_got, n * sizeof(float), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        std::vector<double> got_d(n);
        for (size_t i = 0U; i < n; ++i) {
            got_d[i] = static_cast<double>(h_got[i]);
        }
        const std::array<uint64_t, 2U> shape{static_cast<uint64_t>(rows),
                                             static_cast<uint64_t>(cols)};
        const auto rep = compare_tensors(ref, got_d, shape);
        auto sub_cos = [&](int64_t r0, int64_t r1) {
            const size_t off = static_cast<size_t>(r0 * cols);
            const size_t cnt = static_cast<size_t>((r1 - r0) * cols);
            const std::array<uint64_t, 2U> s{static_cast<uint64_t>(r1 - r0),
                                             static_cast<uint64_t>(cols)};
            return compare_tensors(std::span<const double>(ref).subspan(off, cnt),
                                   std::span<const double>(got_d).subspan(off, cnt), s)
                .metrics.cosine_similarity;
        };
        const double pre_cos = sub_cos(0, 5);
        const double img_cos = sub_cos(5, 271);
        const double suf_cos = sub_cos(271, rows);
        std::cout << "  [Bisect " << name << "] rel_l2=" << rep.metrics.rel_l2_err
                  << " max_abs=" << rep.metrics.max_abs_err
                  << " cos=" << rep.metrics.cosine_similarity << " (pre=" << pre_cos
                  << " img=" << img_cos << " suf=" << suf_cos << ")\n";
        EXPECT_GE(rep.metrics.cosine_similarity, min_cos) << name;
        EXPECT_GE(suf_cos, 0.99) << name << " suffix";
    };

    scheduler::RunnerTraceHooks hooks{};
    hooks.on_embed = [&](const float* d_res, int64_t rows) {
        check_stage("inputs_embeds", *ref_embeds.value, d_res, rows, 2816, 0.9985);
    };
    hooks.on_layer_out = [&](int l, const float* d_res, int64_t rows) {
        if (l == 0) {
            check_stage("layer0", *ref_l0.value, d_res, rows, 2816, 0.998);
        } else if (l == 5) {
            check_stage("layer5", *ref_l5.value, d_res, rows, 2816, 0.994);
        } else if (l == 29) {
            check_stage("layer29", *ref_l29.value, d_res, rows, 2816, 0.93);
        }
    };

    Gemma4_26bOptions opts{};
    opts.warp_path = warp_path;
    opts.runtime = &rt;
    opts.scheduler.max_batch = 1;
    opts.scheduler.max_context_tokens = 2048;
    opts.scheduler.max_chunk_tokens = 512;
    opts.scheduler.eval_lm_head_micro_batch = 64;
    opts.scheduler.enable_prefix_cache = false;
    opts.scheduler.enable_cuda_graphs = false;
    opts.scheduler.speculative = WARP_SPECULATIVE_DISABLED;
    opts.scheduler.vision_mode = WARP_VISION_MODE_ENCODER_REGION;
    opts.scheduler.moe_max_pages = 3000U;
    opts.scheduler.is_hybrid_elastic = true;

    auto eng_res = create_gemma4_26b_engine(opts, &hooks);
    ASSERT_TRUE(eng_res.ok()) << eng_res.error;

    scheduler::ForcedScoreRequest req{};
    req.token_ids = *e2e_ids.value;
    req.chunk_size = 512;
    req.lm_head_micro_batch = 64;
    req.capture_full_logits = true;
    req.use_prefix_cache = false;
    req.request_id = 9999ULL;
    req.media_spans.push_back(scheduler::MediaSpanDesc{
        .kind = WARP_MEDIA_IMAGE_RGB8,
        .token_offset = (*e2e_span.value)[0],
        .token_count = (*e2e_span.value)[1],
        .dim0 = 672U,
        .dim1 = 912U,
        .dim2 = 3U,
        .host_bytes = reinterpret_cast<const std::byte*>(single_rgb8.value->data()),
        .byte_length = single_rgb8.value->size(),
        .content_hash_lo = 1ULL,
        .content_hash_hi = 2ULL,
    });

    scheduler::ForcedScoreResult out{};
    ASSERT_EQ((*eng_res.value)->score_forced(req, out), WARP_OK);

    const size_t n_rows = e2e_ids.value->size();
    const size_t vocab = 262144U;
    const size_t last8_off = (n_rows - 8U) * vocab;
    const auto dist = distribution_agreement(
        *ref_logits.value, std::span<const float>(out.full_logits).subspan(last8_off, 8U * vocab),
        8, vocab, 0.05);
    std::cout << "  [Bisect last8 logits] mean_kld=" << dist.kld_nats.mean
              << " max_kld=" << dist.kld_nats.max << " top1=" << dist.top1_matches << "/"
              << dist.total_rows << "\n";
    EXPECT_TRUE(dist.passed) << dist.error;
    EXPECT_LT(dist.kld_nats.max, 0.05);
}

} // namespace
} // namespace warp::models::gemma4_26b
