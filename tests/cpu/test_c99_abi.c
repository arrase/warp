#include "warp.h"

#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int check_status(const char* test_name, warp_status_t actual, warp_status_t expected) {
    if (actual != expected) {
        (void)fprintf(stderr, "FAIL [%s]: expected status %d (%s), got %d (%s)\n", test_name,
                      (int)expected, warp_status_message(expected), (int)actual,
                      warp_status_message(actual));
        return 1;
    }
    return 0;
}

static int check_cond(const char* test_name, int cond) {
    if (!cond) {
        (void)fprintf(stderr, "FAIL [%s]: condition failed\n", test_name);
        return 1;
    }
    return 0;
}

static warp_engine_options_t make_valid_engine_opts(void) {
    warp_engine_options_t opts;
    (void)memset(&opts, 0, sizeof(opts));
    opts.struct_size = (uint32_t)sizeof(warp_engine_options_t);
    opts.device_index = 0;
    opts.flags = WARP_ENGINE_FLAG_NONE;
    opts.spsc_ring_capacity = 64U;
    return opts;
}

static warp_model_config_t make_valid_model_cfg(void) {
    warp_model_config_t cfg;
    (void)memset(&cfg, 0, sizeof(cfg));
    cfg.struct_size = (uint32_t)sizeof(warp_model_config_t);
    cfg.flags = WARP_MODEL_FLAG_NONE;
    cfg.model_id = "test-model";
    cfg.model_path = "/nonexistent/model.warp";
    cfg.max_batch = 4U;
    cfg.max_context_tokens = 4096U;
    cfg.max_chunk_tokens = 512U;
    cfg.eval_lm_head_micro_batch = 64U;
    cfg.target_residency = WARP_TARGET_RESIDENCY_VRAM_ACTIVE;
    cfg.kv_codec = WARP_KV_CODEC_AUTO;
    cfg.speculative = WARP_SPECULATIVE_AUTO;
    cfg.priority = WARP_MODEL_PRIORITY_AUTO;
    return cfg;
}

static warp_request_t make_valid_request(const int32_t* prompt_tokens, uint32_t prompt_count) {
    warp_request_t req;
    (void)memset(&req, 0, sizeof(req));
    req.struct_size = (uint32_t)sizeof(warp_request_t);
    req.task_kind = WARP_TASK_GENERATE;
    req.request_id = 1ULL;
    req.model_id = "test-model";
    req.prompt_tokens = prompt_tokens;
    req.prompt_token_count = prompt_count;
    req.max_new_tokens = 16U;
    req.priority = WARP_PRIORITY_P1;
    req.flags = WARP_REQ_FLAG_NONE;
    req.top_logprobs = 0U;
    req.temperature = 0.0F;
    req.top_k = 0;
    req.top_p = 1.0F;
    req.min_p = 0.0F;
    req.reasoning_effort = WARP_REASONING_EFFORT_NONE;
    return req;
}

static int test_prober_contracts(void) {
    int failures = 0;

    warp_prober_options_t valid_opts;
    (void)memset(&valid_opts, 0, sizeof(valid_opts));
    valid_opts.struct_size = (uint32_t)sizeof(warp_prober_options_t);
    valid_opts.device_index = 0;
    valid_opts.desktop_reserve_bytes = 0;
    valid_opts.flags = WARP_PROBER_FLAG_NONE;

    warp_prober_result_t valid_out;
    (void)memset(&valid_out, 0, sizeof(valid_out));
    valid_out.struct_size = (uint32_t)sizeof(warp_prober_result_t);

    failures += check_status("prober_null_opts_null_out", warp_prober_run(NULL, NULL),
                             WARP_ERR_INVALID_ARG);
    failures += check_status("prober_valid_opts_null_out", warp_prober_run(&valid_opts, NULL),
                             WARP_ERR_INVALID_ARG);

    {
        const uint32_t bad_out_sizes[3] = {
            0U,
            (uint32_t)(sizeof(warp_prober_result_t) - 1U),
            (uint32_t)(sizeof(warp_prober_result_t) + 1U),
        };
        size_t i = 0U;
        for (i = 0U; i < 3U; ++i) {
            warp_prober_result_t bad_out;
            (void)memset(&bad_out, 0, sizeof(bad_out));
            bad_out.struct_size = bad_out_sizes[i];
            failures += check_status("prober_bad_out_size_null_opts",
                                     warp_prober_run(NULL, &bad_out), WARP_ERR_STRUCT_SIZE);
            failures += check_status("prober_bad_out_size_valid_opts",
                                     warp_prober_run(&valid_opts, &bad_out), WARP_ERR_STRUCT_SIZE);
        }
    }

    {
        const uint32_t bad_opts_sizes[3] = {
            0U,
            (uint32_t)(sizeof(warp_prober_options_t) - 1U),
            (uint32_t)(sizeof(warp_prober_options_t) + 1U),
        };
        size_t i = 0U;
        for (i = 0U; i < 3U; ++i) {
            warp_prober_options_t bad_opts = valid_opts;
            bad_opts.struct_size = bad_opts_sizes[i];
            failures += check_status("prober_bad_opts_size", warp_prober_run(&bad_opts, &valid_out),
                                     WARP_ERR_STRUCT_SIZE);
        }
    }

    {
        warp_prober_options_t bad = valid_opts;
        bad.flags = (1U << 31U);
        failures += check_status("prober_unknown_flag", warp_prober_run(&bad, &valid_out),
                                 WARP_ERR_INVALID_ARG);

        bad = valid_opts;
        bad.flags = WARP_PROBER_FLAG_SKIP_BENCHMARKS | (1U << 31U);
        failures += check_status("prober_skip_plus_unknown", warp_prober_run(&bad, &valid_out),
                                 WARP_ERR_INVALID_ARG);

        bad = valid_opts;
        bad.device_index = -1;
        failures += check_status("prober_neg_device", warp_prober_run(&bad, &valid_out),
                                 WARP_ERR_INVALID_ARG);

        bad = valid_opts;
        bad.reserved = 1U;
        failures += check_status("prober_nonzero_reserved", warp_prober_run(&bad, &valid_out),
                                 WARP_ERR_INVALID_ARG);
    }

    return failures;
}

static int test_engine_and_model_contracts(void) {
    int failures = 0;

    /* 2. warp_engine_create */
    {
        warp_engine_t* eng = NULL;
        const warp_engine_options_t valid = make_valid_engine_opts();
        failures += check_status("engine_create_null_out", warp_engine_create(NULL, NULL),
                                 WARP_ERR_INVALID_ARG);
        failures += check_status("engine_create_valid_opts_null_out",
                                 warp_engine_create(&valid, NULL), WARP_ERR_INVALID_ARG);

        const uint32_t bad_sizes[3] = {
            0U,
            (uint32_t)(sizeof(warp_engine_options_t) - 1U),
            (uint32_t)(sizeof(warp_engine_options_t) + 1U),
        };
        size_t i = 0U;
        for (i = 0U; i < 3U; ++i) {
            warp_engine_options_t bad = valid;
            bad.struct_size = bad_sizes[i];
            failures += check_status("engine_create_bad_size", warp_engine_create(&bad, &eng),
                                     WARP_ERR_STRUCT_SIZE);
        }

        const uint32_t bad_probe_sizes[3] = {
            0U,
            (uint32_t)(sizeof(warp_prober_result_t) - 1U),
            (uint32_t)(sizeof(warp_prober_result_t) + 1U),
        };
        for (i = 0U; i < 3U; ++i) {
            warp_prober_result_t bad_probe;
            (void)memset(&bad_probe, 0, sizeof(bad_probe));
            bad_probe.struct_size = bad_probe_sizes[i];
            warp_engine_options_t opts = valid;
            opts.preprobed_result = &bad_probe;
            failures += check_status("engine_create_bad_preprobe_size",
                                     warp_engine_create(&opts, &eng), WARP_ERR_STRUCT_SIZE);
        }

        warp_engine_options_t bad = valid;
        bad.reserved0 = 1U;
        failures += check_status("engine_create_reserved0", warp_engine_create(&bad, &eng),
                                 WARP_ERR_INVALID_ARG);

        bad = valid;
        bad.reserved1 = 2U;
        failures += check_status("engine_create_reserved1", warp_engine_create(&bad, &eng),
                                 WARP_ERR_INVALID_ARG);

        bad = valid;
        bad.flags = (1U << 31U);
        failures += check_status("engine_create_bad_flags", warp_engine_create(&bad, &eng),
                                 WARP_ERR_INVALID_ARG);

        bad = valid;
        bad.flags = WARP_ENGINE_FLAG_ENABLE_GREEN_CTX;
        failures += check_status("engine_create_enable_green_ctx_null_out",
                                 warp_engine_create(&bad, NULL), WARP_ERR_INVALID_ARG);

        bad = valid;
        bad.device_index = -1;
        failures += check_status("engine_create_neg_device", warp_engine_create(&bad, &eng),
                                 WARP_ERR_INVALID_ARG);

        bad = valid;
        bad.spsc_ring_capacity = 3U;
        failures += check_status("engine_create_non_pow2_ring", warp_engine_create(&bad, &eng),
                                 WARP_ERR_INVALID_ARG);
    }

    /* 3. warp_engine_destroy(NULL) == WARP_OK */
    failures += check_status("engine_destroy_null", warp_engine_destroy(NULL), WARP_OK);

    /* 4. warp_engine_event_fd */
    {
        int fd = -1;
        failures +=
            check_status("event_fd_null_out", warp_engine_event_fd(NULL, WARP_PIPELINE_A, NULL),
                         WARP_ERR_INVALID_ARG);
        failures +=
            check_status("event_fd_pipe_b_null_engine",
                         warp_engine_event_fd(NULL, WARP_PIPELINE_B, &fd), WARP_ERR_INVALID_ARG);
        failures += check_status("event_fd_invalid_pipe",
                                 warp_engine_event_fd(NULL, (warp_pipeline_t)99, &fd),
                                 WARP_ERR_INVALID_ARG);
        failures +=
            check_status("event_fd_null_engine", warp_engine_event_fd(NULL, WARP_PIPELINE_A, &fd),
                         WARP_ERR_INVALID_ARG);
    }

    /* 5. warp_model_load */
    {
        const warp_model_config_t valid = make_valid_model_cfg();
        warp_model_load_result_t valid_res;
        (void)memset(&valid_res, 0, sizeof(valid_res));
        valid_res.struct_size = (uint32_t)sizeof(warp_model_load_result_t);

        failures += check_status("model_load_null_cfg", warp_model_load(NULL, NULL, &valid_res),
                                 WARP_ERR_INVALID_ARG);

        const uint32_t bad_cfg_sizes[3] = {
            0U,
            (uint32_t)(sizeof(warp_model_config_t) - 1U),
            (uint32_t)(sizeof(warp_model_config_t) + 1U),
        };
        size_t i = 0U;
        for (i = 0U; i < 3U; ++i) {
            warp_model_config_t bad = valid;
            bad.struct_size = bad_cfg_sizes[i];
            failures += check_status("model_load_bad_cfg_size",
                                     warp_model_load(NULL, &bad, &valid_res), WARP_ERR_STRUCT_SIZE);
        }

        const uint32_t bad_res_sizes[3] = {
            0U,
            (uint32_t)(sizeof(warp_model_load_result_t) - 1U),
            (uint32_t)(sizeof(warp_model_load_result_t) + 1U),
        };
        for (i = 0U; i < 3U; ++i) {
            warp_model_load_result_t bad_res;
            (void)memset(&bad_res, 0, sizeof(bad_res));
            bad_res.struct_size = bad_res_sizes[i];
            failures += check_status("model_load_bad_res_size",
                                     warp_model_load(NULL, &valid, &bad_res), WARP_ERR_STRUCT_SIZE);
        }

        warp_model_config_t bad = valid;
        bad.kv_codec = (uint32_t)WARP_KV_CODEC_NVFP4_FWHT256 + 1U;
        failures += check_status("model_load_bad_kv_codec", warp_model_load(NULL, &bad, &valid_res),
                                 WARP_ERR_INVALID_ARG);

        bad = valid;
        bad.kv_codec = (uint32_t)WARP_KV_CODEC_INT8;
        failures += check_status("model_load_valid_kv_codec_int8_null_engine",
                                 warp_model_load(NULL, &bad, &valid_res), WARP_ERR_INVALID_ARG);

        bad = valid;
        bad.speculative = (uint32_t)WARP_SPECULATIVE_DISABLED + 1U;
        failures += check_status("model_load_bad_speculative",
                                 warp_model_load(NULL, &bad, &valid_res), WARP_ERR_INVALID_ARG);

        bad = valid;
        bad.speculative = (uint32_t)WARP_SPECULATIVE_SUFFIX_ONLY;
        failures += check_status("model_load_valid_speculative_null_engine",
                                 warp_model_load(NULL, &bad, &valid_res), WARP_ERR_INVALID_ARG);

        bad = valid;
        bad.priority = (uint32_t)WARP_MODEL_PRIORITY_P2 + 1U;
        failures += check_status("model_load_bad_priority", warp_model_load(NULL, &bad, &valid_res),
                                 WARP_ERR_INVALID_ARG);

        bad = valid;
        bad.priority = (uint32_t)WARP_MODEL_PRIORITY_P0_SYSTEM1;
        failures += check_status("model_load_valid_priority_null_engine",
                                 warp_model_load(NULL, &bad, &valid_res), WARP_ERR_INVALID_ARG);

        bad = valid;
        bad.vision_mode = (uint32_t)WARP_VISION_MODE_DISABLED + 1U;
        failures += check_status("model_load_bad_vision_mode",
                                 warp_model_load(NULL, &bad, &valid_res), WARP_ERR_INVALID_ARG);

        bad = valid;
        bad.audio_mode = (uint32_t)WARP_AUDIO_MODE_DISABLED + 1U;
        failures += check_status("model_load_bad_audio_mode",
                                 warp_model_load(NULL, &bad, &valid_res), WARP_ERR_INVALID_ARG);

        bad = valid;
        bad.audio_mode = (uint32_t)WARP_AUDIO_MODE_ENCODER_REGION;
        failures += check_status("model_load_valid_audio_mode_null_engine",
                                 warp_model_load(NULL, &bad, &valid_res), WARP_ERR_INVALID_ARG);

        bad = valid;
        bad.vision_mode = (uint32_t)WARP_VISION_MODE_ENCODER_REGION;
        failures += check_status("model_load_valid_vision_mode_null_engine",
                                 warp_model_load(NULL, &bad, &valid_res), WARP_ERR_INVALID_ARG);

        bad = valid;
        bad.ple_placement = (uint32_t)WARP_PLE_PLACEMENT_HOST_RAM + 1U;
        failures += check_status("model_load_bad_ple_placement",
                                 warp_model_load(NULL, &bad, &valid_res), WARP_ERR_INVALID_ARG);

        bad = valid;
        bad.reserved_ple = 1U;
        failures += check_status("model_load_nonzero_reserved_ple",
                                 warp_model_load(NULL, &bad, &valid_res), WARP_ERR_INVALID_ARG);

        bad = valid;
        bad.ple_placement = (uint32_t)WARP_PLE_PLACEMENT_NVME_IOURING;
        failures += check_status("model_load_valid_ple_iouring_null_engine",
                                 warp_model_load(NULL, &bad, &valid_res), WARP_ERR_INVALID_ARG);

        bad = valid;
        bad.ple_placement = (uint32_t)WARP_PLE_PLACEMENT_HOST_RAM;
        failures += check_status("model_load_valid_ple_host_ram_null_engine",
                                 warp_model_load(NULL, &bad, &valid_res), WARP_ERR_INVALID_ARG);

        bad = valid;
        bad.flags = (1U << 30U);
        failures += check_status("model_load_bad_flags", warp_model_load(NULL, &bad, &valid_res),
                                 WARP_ERR_INVALID_ARG);

        bad = valid;
        bad.flags = WARP_MODEL_FLAG_DRY_RUN;
        failures += check_status("model_load_dry_run_null_engine",
                                 warp_model_load(NULL, &bad, &valid_res), WARP_ERR_INVALID_ARG);

        bad = valid;
        bad.target_residency = WARP_TARGET_RESIDENCY_RAM_PARKED;
        failures += check_status("model_load_ram_parked_null_engine",
                                 warp_model_load(NULL, &bad, &valid_res), WARP_ERR_INVALID_ARG);

        bad = valid;
        bad.target_residency = (uint32_t)WARP_TARGET_RESIDENCY_UNLOADED + 1U;
        failures += check_status("model_load_bad_residency",
                                 warp_model_load(NULL, &bad, &valid_res), WARP_ERR_INVALID_ARG);

        bad = valid;
        bad.model_id = "";
        failures += check_status("model_load_empty_id", warp_model_load(NULL, &bad, &valid_res),
                                 WARP_ERR_INVALID_ARG);

        bad = valid;
        bad.model_path = "";
        failures += check_status("model_load_empty_path", warp_model_load(NULL, &bad, &valid_res),
                                 WARP_ERR_INVALID_ARG);

        /* NULL-engine contract check: verify struct_size validation and out-of-range enum
         * rejection with model_path == NULL and zero-init AUTO defaults (live non-NULL acceptance
         * of NULL-path in-place reconfiguration and valid enum values is verified in
         * test_c99_engine_host and test_c99_abi_gpu). */
        {
            warp_model_config_t reconf;
            warp_model_load_result_t bad_res;
            (void)memset(&reconf, 0, sizeof(reconf));
            reconf.struct_size = (uint32_t)sizeof(warp_model_config_t);
            reconf.model_id = "test-model";
            reconf.model_path = NULL;
            reconf.flags = WARP_MODEL_FLAG_DRY_RUN;

            (void)memset(&bad_res, 0, sizeof(bad_res));
            bad_res.struct_size = (uint32_t)(sizeof(warp_model_load_result_t) - 1U);
            failures +=
                check_status("model_load_reconf_null_path_bad_res_size",
                             warp_model_load(NULL, &reconf, &bad_res), WARP_ERR_STRUCT_SIZE);
            failures +=
                check_status("model_load_null_path_null_engine",
                             warp_model_load(NULL, &reconf, &valid_res), WARP_ERR_INVALID_ARG);
        }

        failures += check_status("model_load_null_engine",
                                 warp_model_load(NULL, &valid, &valid_res), WARP_ERR_INVALID_ARG);
    }

    /* 6. warp_model_set_residency */
    {
        failures += check_status("set_residency_null_id",
                                 warp_model_set_residency(NULL, NULL, WARP_RESIDENCY_UNLOADED),
                                 WARP_ERR_INVALID_ARG);
        failures += check_status("set_residency_empty_id",
                                 warp_model_set_residency(NULL, "", WARP_RESIDENCY_UNLOADED),
                                 WARP_ERR_INVALID_ARG);
        failures += check_status("set_residency_ram_parked_null_engine",
                                 warp_model_set_residency(NULL, "m", WARP_RESIDENCY_RAM_PARKED),
                                 WARP_ERR_INVALID_ARG);
        failures += check_status("set_residency_invalid_enum",
                                 warp_model_set_residency(NULL, "m", (warp_residency_t)99),
                                 WARP_ERR_INVALID_ARG);
        failures += check_status("set_residency_null_engine",
                                 warp_model_set_residency(NULL, "m", WARP_RESIDENCY_VRAM_ACTIVE),
                                 WARP_ERR_INVALID_ARG);
    }

    /* 7. warp_models_query */
    {
        uint32_t count = 0U;
        warp_model_info_t info;
        (void)memset(&info, 0, sizeof(info));
        info.struct_size = (uint32_t)sizeof(warp_model_info_t);

        failures += check_status("models_query_null_count",
                                 warp_models_query(NULL, &info, 1U, NULL), WARP_ERR_INVALID_ARG);
        failures += check_status("models_query_null_buf_cap1",
                                 warp_models_query(NULL, NULL, 1U, &count), WARP_ERR_INVALID_ARG);

        const uint32_t bad_sizes[3] = {
            0U,
            (uint32_t)(sizeof(warp_model_info_t) - 1U),
            (uint32_t)(sizeof(warp_model_info_t) + 1U),
        };
        size_t i = 0U;
        for (i = 0U; i < 3U; ++i) {
            warp_model_info_t bad_info;
            (void)memset(&bad_info, 0, sizeof(bad_info));
            bad_info.struct_size = bad_sizes[i];
            failures +=
                check_status("models_query_bad_size",
                             warp_models_query(NULL, &bad_info, 1U, &count), WARP_ERR_STRUCT_SIZE);
        }

        failures += check_status("models_query_null_engine",
                                 warp_models_query(NULL, &info, 1U, &count), WARP_ERR_INVALID_ARG);
    }

    return failures;
}

static int test_runtime_and_control_contracts(void) {
    int failures = 0;

    /* 8 & 9. warp_staging_acquire & warp_staging_release */
    {
        warp_staging_lease_t valid_lease;
        (void)memset(&valid_lease, 0, sizeof(valid_lease));
        valid_lease.struct_size = (uint32_t)sizeof(warp_staging_lease_t);

        failures += check_status("staging_acquire_null_out",
                                 warp_staging_acquire(NULL, 64ULL, NULL), WARP_ERR_INVALID_ARG);

        const uint32_t bad_sizes[3] = {
            0U,
            (uint32_t)(sizeof(warp_staging_lease_t) - 1U),
            (uint32_t)(sizeof(warp_staging_lease_t) + 1U),
        };
        size_t i = 0U;
        for (i = 0U; i < 3U; ++i) {
            warp_staging_lease_t bad_lease;
            (void)memset(&bad_lease, 0, sizeof(bad_lease));
            bad_lease.struct_size = bad_sizes[i];
            failures +=
                check_status("staging_acquire_bad_size",
                             warp_staging_acquire(NULL, 64ULL, &bad_lease), WARP_ERR_STRUCT_SIZE);
        }

        failures +=
            check_status("staging_acquire_zero_size",
                         warp_staging_acquire(NULL, 0ULL, &valid_lease), WARP_ERR_INVALID_ARG);
        failures +=
            check_status("staging_acquire_null_engine",
                         warp_staging_acquire(NULL, 64ULL, &valid_lease), WARP_ERR_INVALID_ARG);
        failures += check_status("staging_release_null_engine", warp_staging_release(NULL, 1ULL),
                                 WARP_ERR_INVALID_ARG);
    }

    /* 10. warp_submit */
    {
        const int32_t prompt[2] = {1, 2};
        const warp_request_t valid = make_valid_request(prompt, 2U);

        failures += check_status("submit_null_req", warp_submit(NULL, NULL), WARP_ERR_INVALID_ARG);

        const uint32_t bad_sizes[3] = {
            0U,
            (uint32_t)(sizeof(warp_request_t) - 1U),
            (uint32_t)(sizeof(warp_request_t) + 1U),
        };
        size_t i = 0U;
        for (i = 0U; i < 3U; ++i) {
            warp_request_t bad = valid;
            bad.struct_size = bad_sizes[i];
            failures +=
                check_status("submit_bad_size", warp_submit(NULL, &bad), WARP_ERR_STRUCT_SIZE);
        }

        warp_request_t bad = valid;
        bad.embed_dimensions = 128U;
        failures += check_status("submit_generate_nonzero_embed_dims", warp_submit(NULL, &bad),
                                 WARP_ERR_INVALID_ARG);

        bad = valid;
        bad.task_kind = 99U;
        failures +=
            check_status("submit_bad_task_kind", warp_submit(NULL, &bad), WARP_ERR_INVALID_ARG);

        bad = valid;
        bad.priority = 99U;
        failures +=
            check_status("submit_bad_priority", warp_submit(NULL, &bad), WARP_ERR_INVALID_ARG);

        bad = valid;
        bad.flags = (1U << 31U);
        failures += check_status("submit_bad_flags", warp_submit(NULL, &bad), WARP_ERR_INVALID_ARG);

        bad = valid;
        bad.reasoning_effort = 99U;
        failures +=
            check_status("submit_bad_effort", warp_submit(NULL, &bad), WARP_ERR_INVALID_ARG);

        bad = valid;
        bad.reasoning_effort = (uint32_t)WARP_REASONING_EFFORT_XHIGH + 1U;
        failures +=
            check_status("submit_effort_past_xhigh", warp_submit(NULL, &bad), WARP_ERR_INVALID_ARG);

        bad = valid;
        bad.reasoning_effort = (uint32_t)WARP_REASONING_EFFORT_XHIGH;
        failures += check_status("submit_effort_xhigh_null_engine", warp_submit(NULL, &bad),
                                 WARP_ERR_INVALID_ARG);

        bad = valid;
        bad.prompt_tokens = NULL;
        failures +=
            check_status("submit_null_prompt", warp_submit(NULL, &bad), WARP_ERR_INVALID_ARG);

        bad = valid;
        bad.prompt_token_count = 0U;
        failures +=
            check_status("submit_empty_prompt", warp_submit(NULL, &bad), WARP_ERR_INVALID_ARG);

        bad = valid;
        bad.logit_bias_count = 1U;
        bad.logit_biases = NULL;
        failures +=
            check_status("submit_null_biases", warp_submit(NULL, &bad), WARP_ERR_INVALID_ARG);

        bad = valid;
        bad.top_logprobs = WARP_MAX_TOP_LOGPROBS + 1U;
        failures += check_status("submit_excess_top_logprobs", warp_submit(NULL, &bad),
                                 WARP_ERR_INVALID_ARG);

        bad = valid;
        bad.temperature = -0.5F;
        failures +=
            check_status("submit_neg_temperature", warp_submit(NULL, &bad), WARP_ERR_INVALID_ARG);

        bad = valid;
        bad.top_k = -1;
        failures += check_status("submit_neg_top_k", warp_submit(NULL, &bad), WARP_ERR_INVALID_ARG);

        bad = valid;
        bad.top_p = 1.5F;
        failures += check_status("submit_bad_top_p", warp_submit(NULL, &bad), WARP_ERR_INVALID_ARG);

        bad = valid;
        bad.min_p = -0.1F;
        failures += check_status("submit_bad_min_p", warp_submit(NULL, &bad), WARP_ERR_INVALID_ARG);

        bad = valid;
        bad.task_kind = WARP_TASK_SCORE_FORCED;
        bad.prompt_token_count = 1U;
        failures += check_status("submit_score_short_prompt", warp_submit(NULL, &bad),
                                 WARP_ERR_INVALID_ARG);

        bad = valid;
        bad.task_kind = WARP_TASK_SCORE_FORCED;
        bad.grammar_matcher = (void*)&failures;
        failures += check_status("submit_score_with_grammar", warp_submit(NULL, &bad),
                                 WARP_ERR_INVALID_ARG);

        bad = valid;
        bad.flags = WARP_REQ_FLAG_MULTIMODAL_PAYLOAD;
        bad.staging_lease_handle = 0ULL;
        failures += check_status("submit_multimodal_missing_lease", warp_submit(NULL, &bad),
                                 WARP_ERR_INVALID_ARG);

        bad = valid;
        bad.flags = WARP_REQ_FLAG_MULTIMODAL_PAYLOAD;
        bad.staging_lease_handle = 1ULL;
        failures += check_status("submit_multimodal_valid_null_engine", warp_submit(NULL, &bad),
                                 WARP_ERR_INVALID_ARG);

        bad = valid;
        bad.task_kind = WARP_TASK_SCORE_FORCED;
        bad.flags = WARP_REQ_FLAG_MULTIMODAL_PAYLOAD;
        bad.staging_lease_handle = 1ULL;
        failures += check_status("submit_multimodal_score_valid_null_engine",
                                 warp_submit(NULL, &bad), WARP_ERR_INVALID_ARG);

        /* WARP_TASK_CLASSIFY validation checks */
        {
            warp_request_t cls;
            (void)memset(&cls, 0, sizeof(cls));
            cls.struct_size = (uint32_t)sizeof(warp_request_t);
            cls.task_kind = WARP_TASK_CLASSIFY;
            cls.request_id = 2ULL;
            cls.model_id = "test-classify";
            cls.prompt_tokens = NULL;
            cls.prompt_token_count = 0U;
            cls.staging_lease_handle = 1ULL;
            cls.priority = WARP_PRIORITY_P0_SYSTEM1;
            cls.max_new_tokens = 0U;

            bad = cls;
            bad.staging_lease_handle = 0ULL;
            failures += check_status("submit_classify_missing_lease", warp_submit(NULL, &bad),
                                     WARP_ERR_INVALID_ARG);

            bad = cls;
            bad.grammar_matcher = (void*)&failures;
            failures += check_status("submit_classify_with_grammar", warp_submit(NULL, &bad),
                                     WARP_ERR_INVALID_ARG);

            bad = cls;
            bad.max_new_tokens = 1U;
            failures += check_status("submit_classify_nonzero_max_tokens", warp_submit(NULL, &bad),
                                     WARP_ERR_INVALID_ARG);

            bad = cls;
            bad.top_logprobs = 1U;
            failures += check_status("submit_classify_nonzero_top_logprobs",
                                     warp_submit(NULL, &bad), WARP_ERR_INVALID_ARG);

            bad = cls;
            bad.flags = WARP_REQ_FLAG_MULTIMODAL_PAYLOAD;
            failures += check_status("submit_classify_with_multimodal_flag",
                                     warp_submit(NULL, &bad), WARP_ERR_INVALID_ARG);

            {
                const warp_logit_bias_t lb = {1, 0.5F};
                bad = cls;
                bad.logit_biases = &lb;
                bad.logit_bias_count = 1U;
                failures += check_status("submit_classify_with_logit_bias", warp_submit(NULL, &bad),
                                         WARP_ERR_INVALID_ARG);
            }

            failures += check_status("submit_classify_valid_null_engine", warp_submit(NULL, &cls),
                                     WARP_ERR_INVALID_ARG);
        }

        /* WARP_TASK_EMBED validation checks */
        {
            warp_request_t emb;
            (void)memset(&emb, 0, sizeof(emb));
            emb.struct_size = (uint32_t)sizeof(warp_request_t);
            emb.task_kind = WARP_TASK_EMBED;
            emb.request_id = 3ULL;
            emb.model_id = "test-embed";
            emb.prompt_tokens = NULL;
            emb.prompt_token_count = 0U;
            emb.staging_lease_handle = 1ULL;
            emb.priority = WARP_PRIORITY_P0_ULTRA;
            emb.max_new_tokens = 0U;
            emb.embed_dimensions = 0U;

            bad = emb;
            bad.staging_lease_handle = 0ULL;
            failures += check_status("submit_embed_missing_lease", warp_submit(NULL, &bad),
                                     WARP_ERR_INVALID_ARG);

            bad = emb;
            bad.prompt_tokens = prompt;
            bad.prompt_token_count = 2U;
            failures += check_status("submit_embed_with_prompt_tokens", warp_submit(NULL, &bad),
                                     WARP_ERR_INVALID_ARG);

            bad = emb;
            bad.embed_dimensions = 192U;
            failures += check_status("submit_embed_bad_mrl_dim", warp_submit(NULL, &bad),
                                     WARP_ERR_INVALID_ARG);

            bad = emb;
            bad.max_new_tokens = 1U;
            failures += check_status("submit_embed_nonzero_max_tokens", warp_submit(NULL, &bad),
                                     WARP_ERR_INVALID_ARG);

            bad = emb;
            bad.flags = WARP_REQ_FLAG_MULTIMODAL_PAYLOAD;
            failures += check_status("submit_embed_with_multimodal_flag", warp_submit(NULL, &bad),
                                     WARP_ERR_INVALID_ARG);

            {
                const uint32_t valid_dims[5] = {0U, 128U, 256U, 512U, 768U};
                size_t d = 0U;
                for (d = 0U; d < 5U; ++d) {
                    warp_request_t ok_emb = emb;
                    ok_emb.embed_dimensions = valid_dims[d];
                    failures += check_status("submit_embed_valid_dim_null_engine",
                                             warp_submit(NULL, &ok_emb), WARP_ERR_INVALID_ARG);
                }
            }
        }

        failures +=
            check_status("submit_null_engine", warp_submit(NULL, &valid), WARP_ERR_INVALID_ARG);
    }

    /* 11. warp_drain_events */
    {
        warp_event_t ev;
        uint32_t count = 0U;
        (void)memset(&ev, 0, sizeof(ev));

        failures += check_status("drain_null_count",
                                 warp_drain_events(NULL, WARP_PIPELINE_A, &ev, 1U, NULL),
                                 WARP_ERR_INVALID_ARG);
        failures += check_status("drain_null_buf_cap1",
                                 warp_drain_events(NULL, WARP_PIPELINE_A, NULL, 1U, &count),
                                 WARP_ERR_INVALID_ARG);
        failures += check_status("drain_pipe_b_null_engine",
                                 warp_drain_events(NULL, WARP_PIPELINE_B, &ev, 1U, &count),
                                 WARP_ERR_INVALID_ARG);
        failures += check_status("drain_invalid_pipe",
                                 warp_drain_events(NULL, (warp_pipeline_t)99, &ev, 1U, &count),
                                 WARP_ERR_INVALID_ARG);
        failures += check_status("drain_null_engine",
                                 warp_drain_events(NULL, WARP_PIPELINE_A, &ev, 1U, &count),
                                 WARP_ERR_INVALID_ARG);
    }

    /* 12, 13, 14. warp_output_release, warp_cancel, warp_answer_now */
    failures += check_status("output_release_null_engine", warp_output_release(NULL, 1ULL),
                             WARP_ERR_INVALID_ARG);
    failures += check_status("cancel_null_engine", warp_cancel(NULL, 1ULL), WARP_ERR_INVALID_ARG);
    failures +=
        check_status("answer_now_null_engine", warp_answer_now(NULL, 1ULL), WARP_ERR_INVALID_ARG);

    /* 15. warp_status_message */
    {
        int code = 0;
        for (code = 0; code <= 15; ++code) {
            const char* msg = warp_status_message((warp_status_t)code);
            failures += check_cond("status_message_non_null", msg != NULL && msg[0] != '\0');
            failures += check_cond("status_message_not_unknown",
                                   msg != NULL && strcmp(msg, "WARP_ERR_UNKNOWN") != 0);
        }
        {
            const char* unknown_neg = warp_status_message((warp_status_t)-1);
            const char* unknown_hi = warp_status_message((warp_status_t)999);
            failures +=
                check_cond("status_message_unknown_neg",
                           unknown_neg != NULL && strcmp(unknown_neg, "WARP_ERR_UNKNOWN") == 0);
            failures +=
                check_cond("status_message_unknown_hi",
                           unknown_hi != NULL && strcmp(unknown_hi, "WARP_ERR_UNKNOWN") == 0);
        }
    }

    /* 16. warp_engine_metrics */
    {
        warp_engine_metrics_t valid_metrics;
        (void)memset(&valid_metrics, 0, sizeof(valid_metrics));
        valid_metrics.struct_size = (uint32_t)sizeof(warp_engine_metrics_t);

        failures +=
            check_status("metrics_null_out", warp_engine_metrics(NULL, NULL), WARP_ERR_INVALID_ARG);

        const uint32_t bad_sizes[3] = {
            0U,
            (uint32_t)(sizeof(warp_engine_metrics_t) - 1U),
            (uint32_t)(sizeof(warp_engine_metrics_t) + 1U),
        };
        size_t i = 0U;
        for (i = 0U; i < 3U; ++i) {
            warp_engine_metrics_t bad_m;
            (void)memset(&bad_m, 0, sizeof(bad_m));
            bad_m.struct_size = bad_sizes[i];
            failures += check_status("metrics_bad_size", warp_engine_metrics(NULL, &bad_m),
                                     WARP_ERR_STRUCT_SIZE);
        }

        failures += check_status("metrics_null_engine", warp_engine_metrics(NULL, &valid_metrics),
                                 WARP_ERR_INVALID_ARG);
    }

    /* 17. warp_cache_clear */
    failures +=
        check_status("cache_clear_empty_id", warp_cache_clear(NULL, ""), WARP_ERR_INVALID_ARG);
    failures += check_status("cache_clear_null_engine_all", warp_cache_clear(NULL, NULL),
                             WARP_ERR_INVALID_ARG);
    failures += check_status("cache_clear_null_engine_id", warp_cache_clear(NULL, "m"),
                             WARP_ERR_INVALID_ARG);

    return failures;
}

static int test_phase13_struct_layouts_and_enums(void) {
    int failures = 0;

    /* Zero-init AUTO sentinels must equal 0 so memset(&cfg, 0, ...) is unambiguous. */
    failures += check_cond("enum_kv_codec_auto_0", (uint32_t)WARP_KV_CODEC_AUTO == 0U);
    failures += check_cond("enum_speculative_auto_0", (uint32_t)WARP_SPECULATIVE_AUTO == 0U);
    failures += check_cond("enum_model_priority_auto_0", (uint32_t)WARP_MODEL_PRIORITY_AUTO == 0U);
    failures +=
        check_cond("enum_target_residency_auto_0", (uint32_t)WARP_TARGET_RESIDENCY_AUTO == 0U);
    failures += check_cond("enum_vision_mode_auto_0", (uint32_t)WARP_VISION_MODE_AUTO == 0U);
    failures += check_cond("enum_audio_mode_auto_0", (uint32_t)WARP_AUDIO_MODE_AUTO == 0U);
    failures += check_cond("enum_audio_mode_vram_1", (uint32_t)WARP_AUDIO_MODE_VRAM == 1U);
    failures +=
        check_cond("enum_audio_mode_encoder_2", (uint32_t)WARP_AUDIO_MODE_ENCODER_REGION == 2U);
    failures += check_cond("enum_audio_mode_disabled_3", (uint32_t)WARP_AUDIO_MODE_DISABLED == 3U);
    failures += check_cond("enum_ple_placement_auto_0", (uint32_t)WARP_PLE_PLACEMENT_AUTO == 0U);
    failures +=
        check_cond("enum_ple_placement_nvme_1", (uint32_t)WARP_PLE_PLACEMENT_NVME_IOURING == 1U);
    failures +=
        check_cond("enum_ple_placement_host_ram_2", (uint32_t)WARP_PLE_PLACEMENT_HOST_RAM == 2U);
    failures += check_cond("enum_media_image_rgb8_1", (uint32_t)WARP_MEDIA_IMAGE_RGB8 == 1U);
    failures += check_cond("enum_media_audio_pcm16k_2", (uint32_t)WARP_MEDIA_AUDIO_PCM16K == 2U);
    failures += check_cond("enum_media_audio_mel128_3", (uint32_t)WARP_MEDIA_AUDIO_MEL128 == 3U);
    failures += check_cond("enum_infeasible_none_0", (uint32_t)WARP_INFEASIBLE_NONE == 0U);
    failures += check_cond("enum_infeasible_vision_8",
                           (uint32_t)WARP_INFEASIBLE_UNSUPPORTED_VISION_MODE == 8U);
    failures += check_cond("enum_infeasible_audio_9",
                           (uint32_t)WARP_INFEASIBLE_UNSUPPORTED_AUDIO_MODE == 9U);
    failures += check_cond("enum_infeasible_ple_10",
                           (uint32_t)WARP_INFEASIBLE_UNSUPPORTED_PLE_PLACEMENT == 10U);
    failures += check_cond("enum_task_embed_3", (uint32_t)WARP_TASK_EMBED == 3U);
    failures += check_cond("enum_event_embed_5", (uint32_t)WARP_EVENT_EMBED == 5U);
    failures +=
        check_cond("enum_reasoning_effort_xhigh_4", (uint32_t)WARP_REASONING_EFFORT_XHIGH == 4U);
    failures += check_cond("media_magic", WARP_MEDIA_PAYLOAD_MAGIC == 0x574D4544U);
    failures += check_cond("embed_magic", WARP_EMBED_PAYLOAD_MAGIC == 0x57454D42U);
    failures += check_cond("engine_flag_green_ctx", WARP_ENGINE_FLAG_ENABLE_GREEN_CTX == 1U);

    /* Flat zero-padding struct sizes and field offsets (in lockstep with warp_c_abi.cpp/sys.rs). */
    failures += check_cond("media_header_size_32", sizeof(warp_media_payload_header_t) == 32U);
    failures += check_cond("media_item_size_56", sizeof(warp_media_item_desc_t) == 56U);
    failures += check_cond("embed_header_size_48", sizeof(warp_embed_payload_header_t) == 48U);
    failures += check_cond("embed_header_off_total_payload",
                           offsetof(warp_embed_payload_header_t, total_payload_bytes) == 40U);
    failures += check_cond("media_header_off_total_payload",
                           offsetof(warp_media_payload_header_t, total_payload_bytes) == 24U);
    failures += check_cond("media_item_off_byte_offset",
                           offsetof(warp_media_item_desc_t, byte_offset) == 24U);
    failures += check_cond("media_item_off_content_hash_hi",
                           offsetof(warp_media_item_desc_t, content_hash_hi) == 48U);
    failures += check_cond("feasibility_size_232", sizeof(warp_feasibility_t) == 232U);
    failures += check_cond("model_config_size_80", sizeof(warp_model_config_t) == 80U);
    failures += check_cond("model_load_result_size_352", sizeof(warp_model_load_result_t) == 352U);
    failures += check_cond("model_info_size_392", sizeof(warp_model_info_t) == 392U);
    failures += check_cond("engine_metrics_size_520", sizeof(warp_engine_metrics_t) == 520U);

    failures += check_cond("feasibility_off_vram_moe_budget",
                           offsetof(warp_feasibility_t, vram_moe_budget_bytes) == 144U);
    failures += check_cond("feasibility_off_vram_vision",
                           offsetof(warp_feasibility_t, vram_vision_bytes) == 152U);
    failures += check_cond("feasibility_off_pinned_vision",
                           offsetof(warp_feasibility_t, pinned_vision_bytes) == 160U);
    failures += check_cond("feasibility_off_rec_vision_mode",
                           offsetof(warp_feasibility_t, recommended_vision_mode) == 168U);
    failures += check_cond("feasibility_off_rec_audio_mode",
                           offsetof(warp_feasibility_t, recommended_audio_mode) == 172U);
    failures += check_cond("feasibility_off_vram_audio",
                           offsetof(warp_feasibility_t, vram_audio_bytes) == 176U);
    failures += check_cond("feasibility_off_pinned_audio",
                           offsetof(warp_feasibility_t, pinned_audio_bytes) == 184U);
    failures += check_cond("feasibility_off_rec_ple_placement",
                           offsetof(warp_feasibility_t, recommended_ple_placement) == 192U);
    failures += check_cond("feasibility_off_reserved_ple",
                           offsetof(warp_feasibility_t, reserved_ple) == 196U);
    failures += check_cond("feasibility_off_host_ple_bytes",
                           offsetof(warp_feasibility_t, host_ple_bytes) == 200U);
    failures += check_cond("feasibility_off_vram_gdn_slot_bytes",
                           offsetof(warp_feasibility_t, vram_gdn_slot_bytes) == 208U);
    failures += check_cond("feasibility_off_pinned_drafter_bytes",
                           offsetof(warp_feasibility_t, pinned_drafter_bytes) == 216U);
    failures += check_cond("feasibility_off_vram_drafter_slot_bytes",
                           offsetof(warp_feasibility_t, vram_drafter_slot_bytes) == 224U);
    failures += check_cond("model_config_off_target_residency",
                           offsetof(warp_model_config_t, target_residency) == 40U);
    failures +=
        check_cond("model_config_off_kv_codec", offsetof(warp_model_config_t, kv_codec) == 44U);
    failures += check_cond("model_config_off_speculative",
                           offsetof(warp_model_config_t, speculative) == 48U);
    failures +=
        check_cond("model_config_off_priority", offsetof(warp_model_config_t, priority) == 52U);
    failures += check_cond("model_config_off_moe_vram_budget",
                           offsetof(warp_model_config_t, moe_vram_budget_bytes) == 56U);
    failures += check_cond("model_config_off_vision_mode",
                           offsetof(warp_model_config_t, vision_mode) == 64U);
    failures +=
        check_cond("model_config_off_audio_mode", offsetof(warp_model_config_t, audio_mode) == 68U);
    failures += check_cond("model_config_off_ple_placement",
                           offsetof(warp_model_config_t, ple_placement) == 72U);
    failures += check_cond("model_config_off_reserved_ple",
                           offsetof(warp_model_config_t, reserved_ple) == 76U);
    failures += check_cond("model_load_result_off_vram_weights",
                           offsetof(warp_model_load_result_t, vram_weights_bytes) == 40U);
    failures += check_cond("model_load_result_off_feasibility",
                           offsetof(warp_model_load_result_t, feasibility) == 64U);
    failures += check_cond("model_load_result_off_vision_mode",
                           offsetof(warp_model_load_result_t, vision_mode) == 296U);
    failures += check_cond("model_load_result_off_audio_mode",
                           offsetof(warp_model_load_result_t, audio_mode) == 300U);
    failures += check_cond("model_load_result_off_vram_vision",
                           offsetof(warp_model_load_result_t, vram_vision_bytes) == 304U);
    failures += check_cond("model_load_result_off_pinned_vision",
                           offsetof(warp_model_load_result_t, pinned_vision_bytes) == 312U);
    failures += check_cond("model_load_result_off_vram_audio",
                           offsetof(warp_model_load_result_t, vram_audio_bytes) == 320U);
    failures += check_cond("model_load_result_off_pinned_audio",
                           offsetof(warp_model_load_result_t, pinned_audio_bytes) == 328U);
    failures += check_cond("model_load_result_off_ple_placement",
                           offsetof(warp_model_load_result_t, ple_placement) == 336U);
    failures += check_cond("model_load_result_off_reserved_ple",
                           offsetof(warp_model_load_result_t, reserved_ple) == 340U);
    failures += check_cond("model_load_result_off_host_ple_bytes",
                           offsetof(warp_model_load_result_t, host_ple_bytes) == 344U);
    failures +=
        check_cond("model_info_off_is_mlocked", offsetof(warp_model_info_t, is_mlocked) == 196U);
    failures += check_cond("model_info_off_vram_weights",
                           offsetof(warp_model_info_t, vram_weights_bytes) == 200U);
    failures += check_cond("model_info_off_host_parked",
                           offsetof(warp_model_info_t, host_parked_bytes) == 296U);
    failures +=
        check_cond("model_info_off_vram_moe", offsetof(warp_model_info_t, vram_moe_bytes) == 304U);
    failures += check_cond("model_info_off_moe_hot_experts",
                           offsetof(warp_model_info_t, moe_hot_experts) == 312U);
    failures += check_cond("model_info_off_moe_total_experts",
                           offsetof(warp_model_info_t, moe_total_experts) == 316U);
    failures +=
        check_cond("model_info_off_vision_mode", offsetof(warp_model_info_t, vision_mode) == 320U);
    failures +=
        check_cond("model_info_off_has_vision", offsetof(warp_model_info_t, has_vision) == 324U);
    failures += check_cond("model_info_off_vram_vision",
                           offsetof(warp_model_info_t, vram_vision_bytes) == 328U);
    failures += check_cond("model_info_off_pinned_vision",
                           offsetof(warp_model_info_t, pinned_vision_bytes) == 336U);
    failures +=
        check_cond("model_info_off_has_audio", offsetof(warp_model_info_t, has_audio) == 344U);
    failures +=
        check_cond("model_info_off_audio_mode", offsetof(warp_model_info_t, audio_mode) == 348U);
    failures += check_cond("model_info_off_vram_audio",
                           offsetof(warp_model_info_t, vram_audio_bytes) == 352U);
    failures += check_cond("model_info_off_pinned_audio",
                           offsetof(warp_model_info_t, pinned_audio_bytes) == 360U);
    failures +=
        check_cond("model_info_off_pipeline", offsetof(warp_model_info_t, pipeline) == 368U);
    failures += check_cond("model_info_off_embedding_dim",
                           offsetof(warp_model_info_t, embedding_dim) == 372U);
    failures += check_cond("model_info_off_ple_placement",
                           offsetof(warp_model_info_t, ple_placement) == 376U);
    failures += check_cond("model_info_off_has_ple", offsetof(warp_model_info_t, has_ple) == 380U);
    failures += check_cond("model_info_off_host_ple_bytes",
                           offsetof(warp_model_info_t, host_ple_bytes) == 384U);
    failures += check_cond("engine_metrics_off_vram_scratch",
                           offsetof(warp_engine_metrics_t, vram_scratch_bytes) == 208U);
    failures += check_cond("engine_metrics_off_refused_capacity",
                           offsetof(warp_engine_metrics_t, refused_capacity_total) == 288U);
    failures += check_cond("engine_metrics_off_vram_moe",
                           offsetof(warp_engine_metrics_t, vram_moe_bytes) == 296U);
    failures += check_cond("engine_metrics_off_spec_draft_tokens",
                           offsetof(warp_engine_metrics_t, spec_draft_tokens_total) == 304U);
    failures += check_cond("engine_metrics_off_spec_accepted_tokens",
                           offsetof(warp_engine_metrics_t, spec_accepted_tokens_total) == 312U);
    failures += check_cond("engine_metrics_off_spec_verify_steps",
                           offsetof(warp_engine_metrics_t, spec_verify_steps_total) == 320U);
    failures += check_cond("engine_metrics_off_spec_suffix_hits",
                           offsetof(warp_engine_metrics_t, spec_suffix_hits_total) == 328U);
    failures += check_cond("engine_metrics_off_spec_drafter_time_us",
                           offsetof(warp_engine_metrics_t, spec_drafter_time_us) == 336U);
    failures += check_cond("engine_metrics_off_moe_gpu_time_us",
                           offsetof(warp_engine_metrics_t, moe_gpu_time_us) == 344U);
    failures += check_cond("engine_metrics_off_moe_cpu_time_us",
                           offsetof(warp_engine_metrics_t, moe_cpu_time_us) == 352U);
    failures += check_cond("engine_metrics_off_moe_cold_experts",
                           offsetof(warp_engine_metrics_t, moe_cold_experts_total) == 360U);
    failures += check_cond("engine_metrics_off_vision_images",
                           offsetof(warp_engine_metrics_t, vision_images_total) == 368U);
    failures += check_cond("engine_metrics_off_vision_encode_us",
                           offsetof(warp_engine_metrics_t, vision_encode_time_us) == 376U);
    failures += check_cond("engine_metrics_off_encoder_borrow_count",
                           offsetof(warp_engine_metrics_t, encoder_borrow_count) == 384U);
    failures += check_cond("engine_metrics_off_encoder_borrow_us",
                           offsetof(warp_engine_metrics_t, encoder_borrow_time_us) == 392U);
    failures += check_cond("engine_metrics_off_audio_clips_total",
                           offsetof(warp_engine_metrics_t, audio_clips_total) == 400U);
    failures += check_cond("engine_metrics_off_audio_encode_us",
                           offsetof(warp_engine_metrics_t, audio_encode_time_us) == 408U);
    failures += check_cond("engine_metrics_off_embed_requests",
                           offsetof(warp_engine_metrics_t, embed_requests_total) == 416U);
    failures += check_cond("engine_metrics_off_embed_items",
                           offsetof(warp_engine_metrics_t, embed_items_total) == 424U);
    failures += check_cond("engine_metrics_off_embed_graph_launches",
                           offsetof(warp_engine_metrics_t, embed_graph_launches) == 432U);
    failures += check_cond("engine_metrics_off_embed_eager_launches",
                           offsetof(warp_engine_metrics_t, embed_eager_launches) == 440U);
    failures += check_cond("engine_metrics_off_pipe_a_preempt_yields",
                           offsetof(warp_engine_metrics_t, pipe_a_preempt_yields_total) == 448U);
    failures += check_cond("engine_metrics_off_green_ctx_active",
                           offsetof(warp_engine_metrics_t, green_ctx_active) == 456U);
    failures += check_cond("engine_metrics_off_green_ctx_p0_sms",
                           offsetof(warp_engine_metrics_t, green_ctx_p0_sms) == 464U);
    failures += check_cond("engine_metrics_off_green_ctx_backfill_sms",
                           offsetof(warp_engine_metrics_t, green_ctx_backfill_sms) == 472U);
    failures += check_cond("engine_metrics_off_gdn_snapshots_evacuated",
                           offsetof(warp_engine_metrics_t, gdn_snapshots_evacuated_total) == 480U);
    failures += check_cond("engine_metrics_off_gdn_snapshots_restored",
                           offsetof(warp_engine_metrics_t, gdn_snapshots_restored_total) == 488U);
    failures += check_cond("engine_metrics_off_gdn_snapshots_live",
                           offsetof(warp_engine_metrics_t, gdn_snapshots_live) == 496U);
    failures += check_cond("engine_metrics_off_gdn_snapshots_evicted",
                           offsetof(warp_engine_metrics_t, gdn_snapshots_evicted_total) == 504U);
    failures += check_cond("engine_metrics_off_gdn_snapshots_pinned_bytes",
                           offsetof(warp_engine_metrics_t, gdn_snapshots_pinned_bytes) == 512U);

    /* Verify every evolved field is accessible under strict ISO C99. */
    {
        warp_model_config_t cfg_evolved;
        warp_model_load_result_t res;
        warp_model_info_t info;
        warp_engine_metrics_t m;

        (void)memset(&cfg_evolved, 0, sizeof(cfg_evolved));
        cfg_evolved.struct_size = (uint32_t)sizeof(cfg_evolved);
        cfg_evolved.moe_vram_budget_bytes = 8589934592ULL;
        cfg_evolved.ple_placement = (uint32_t)WARP_PLE_PLACEMENT_NVME_IOURING;
        cfg_evolved.reserved_ple = 0U;
        failures +=
            check_cond("model_config_moe_field_c99",
                       cfg_evolved.moe_vram_budget_bytes == 8589934592ULL &&
                           cfg_evolved.ple_placement == (uint32_t)WARP_PLE_PLACEMENT_NVME_IOURING &&
                           cfg_evolved.reserved_ple == 0U);

        (void)memset(&res, 0, sizeof(res));
        res.struct_size = (uint32_t)sizeof(res);
        res.feasibility.infeasible_reason = (uint32_t)WARP_INFEASIBLE_PERSISTENT_SCRATCH;
        res.feasibility.max_achievable_context_tokens = 16384U;
        res.feasibility.models_to_park_count = 1U;
        res.feasibility.vram_deficit_bytes = 2097152ULL;
        res.feasibility.vram_moe_budget_bytes = 4294967296ULL;
        res.feasibility.recommended_ple_placement = (uint32_t)WARP_PLE_PLACEMENT_HOST_RAM;
        res.feasibility.reserved_ple = 0U;
        res.feasibility.host_ple_bytes = 11703119872ULL;
        res.feasibility.vram_gdn_slot_bytes = 67108864ULL;
        res.feasibility.pinned_drafter_bytes = 254279680ULL;
        res.feasibility.vram_drafter_slot_bytes = 10813440ULL;
        res.ple_placement = (uint32_t)WARP_PLE_PLACEMENT_HOST_RAM;
        res.reserved_ple = 0U;
        res.host_ple_bytes = 11703119872ULL;
        failures += check_cond("feasibility_fields_c99",
                               res.feasibility.infeasible_reason ==
                                       (uint32_t)WARP_INFEASIBLE_PERSISTENT_SCRATCH &&
                                   res.feasibility.max_achievable_context_tokens == 16384U &&
                                   res.feasibility.models_to_park_count == 1U &&
                                   res.feasibility.vram_deficit_bytes == 2097152ULL &&
                                   res.feasibility.vram_moe_budget_bytes == 4294967296ULL &&
                                   res.feasibility.recommended_ple_placement ==
                                       (uint32_t)WARP_PLE_PLACEMENT_HOST_RAM &&
                                   res.feasibility.reserved_ple == 0U &&
                                   res.feasibility.host_ple_bytes == 11703119872ULL &&
                                   res.feasibility.vram_gdn_slot_bytes == 67108864ULL &&
                                   res.feasibility.pinned_drafter_bytes == 254279680ULL &&
                                   res.feasibility.vram_drafter_slot_bytes == 10813440ULL &&
                                   res.ple_placement == (uint32_t)WARP_PLE_PLACEMENT_HOST_RAM &&
                                   res.reserved_ple == 0U && res.host_ple_bytes == 11703119872ULL);

        (void)memset(&info, 0, sizeof(info));
        info.struct_size = (uint32_t)sizeof(info);
        info.kv_codec = (uint32_t)WARP_KV_CODEC_BF16;
        info.speculative = (uint32_t)WARP_SPECULATIVE_DISABLED;
        info.priority = (uint32_t)WARP_MODEL_PRIORITY_P1;
        info.profile = (uint32_t)WARP_PROFILE_FULL_RESIDENT;
        info.prefix_cache_enabled = 1U;
        info.cuda_graphs_enabled = 1U;
        info.vram_kv_budget_bytes = 1024ULL;
        info.vram_gdn_bytes = 2048ULL;
        info.vram_graphs_bytes = 4096ULL;
        info.vram_mmu_overhead_bytes = 8192ULL;
        info.pinned_driver_ram_overhead_bytes = 16384ULL;
        info.host_parked_bytes = 32768ULL;
        info.vram_moe_bytes = 65536ULL;
        info.moe_hot_experts = 96U;
        info.moe_total_experts = 128U;
        info.has_audio = 1U;
        info.audio_mode = (uint32_t)WARP_AUDIO_MODE_VRAM;
        info.vram_audio_bytes = 131072ULL;
        info.pinned_audio_bytes = 262144ULL;
        info.pipeline = (uint32_t)WARP_PIPELINE_B;
        info.embedding_dim = 768U;
        info.ple_placement = (uint32_t)WARP_PLE_PLACEMENT_NVME_IOURING;
        info.has_ple = 1U;
        info.host_ple_bytes = 84942848ULL;
        failures += check_cond(
            "model_info_fields_c99",
            info.vram_kv_budget_bytes == 1024ULL && info.vram_gdn_bytes == 2048ULL &&
                info.vram_graphs_bytes == 4096ULL && info.vram_mmu_overhead_bytes == 8192ULL &&
                info.pinned_driver_ram_overhead_bytes == 16384ULL &&
                info.host_parked_bytes == 32768ULL && info.vram_moe_bytes == 65536ULL &&
                info.moe_hot_experts == 96U && info.moe_total_experts == 128U &&
                info.has_audio == 1U && info.audio_mode == (uint32_t)WARP_AUDIO_MODE_VRAM &&
                info.vram_audio_bytes == 131072ULL && info.pinned_audio_bytes == 262144ULL &&
                info.pipeline == (uint32_t)WARP_PIPELINE_B && info.embedding_dim == 768U &&
                info.ple_placement == (uint32_t)WARP_PLE_PLACEMENT_NVME_IOURING &&
                info.has_ple == 1U && info.host_ple_bytes == 84942848ULL);

        (void)memset(&m, 0, sizeof(m));
        m.struct_size = (uint32_t)sizeof(m);
        m.vram_scratch_bytes = 1ULL;
        m.vram_cuda_graphs_reserved_bytes = 2ULL;
        m.vram_cublaslt_workspace_bytes = 3ULL;
        m.vram_cublaslt_reserved_bytes = 4ULL;
        m.vram_mmu_overhead_bytes = 5ULL;
        m.pinned_driver_ram_overhead_bytes = 6ULL;
        m.vram_reservoir_used_bytes = 7ULL;
        m.vram_reservoir_free_bytes = 8ULL;
        m.host_parked_current_bytes = 9ULL;
        m.host_parked_peak_bytes = 10ULL;
        m.refused_capacity_total = 11ULL;
        m.vram_moe_bytes = 12ULL;
        m.spec_draft_tokens_total = 13ULL;
        m.spec_accepted_tokens_total = 14ULL;
        m.spec_verify_steps_total = 15ULL;
        m.spec_suffix_hits_total = 16ULL;
        m.spec_drafter_time_us = 17ULL;
        m.moe_gpu_time_us = 18ULL;
        m.moe_cpu_time_us = 19ULL;
        m.moe_cold_experts_total = 20ULL;
        m.audio_clips_total = 21ULL;
        m.audio_encode_time_us = 22ULL;
        m.embed_requests_total = 23ULL;
        m.embed_items_total = 24ULL;
        m.embed_graph_launches = 25ULL;
        m.embed_eager_launches = 26ULL;
        m.pipe_a_preempt_yields_total = 27ULL;
        m.green_ctx_active = 1ULL;
        m.green_ctx_p0_sms = 8ULL;
        m.green_ctx_backfill_sms = 62ULL;
        m.gdn_snapshots_evacuated_total = 28ULL;
        m.gdn_snapshots_restored_total = 29ULL;
        m.gdn_snapshots_live = 30ULL;
        m.gdn_snapshots_evicted_total = 31ULL;
        m.gdn_snapshots_pinned_bytes = 65863680ULL;
        failures += check_cond(
            "engine_metrics_fields_c99",
            m.vram_scratch_bytes == 1ULL && m.vram_cuda_graphs_reserved_bytes == 2ULL &&
                m.vram_cublaslt_workspace_bytes == 3ULL && m.vram_cublaslt_reserved_bytes == 4ULL &&
                m.vram_mmu_overhead_bytes == 5ULL && m.pinned_driver_ram_overhead_bytes == 6ULL &&
                m.vram_reservoir_used_bytes == 7ULL && m.vram_reservoir_free_bytes == 8ULL &&
                m.host_parked_current_bytes == 9ULL && m.host_parked_peak_bytes == 10ULL &&
                m.refused_capacity_total == 11ULL && m.vram_moe_bytes == 12ULL &&
                m.spec_draft_tokens_total == 13ULL && m.spec_accepted_tokens_total == 14ULL &&
                m.spec_verify_steps_total == 15ULL && m.spec_suffix_hits_total == 16ULL &&
                m.spec_drafter_time_us == 17ULL && m.moe_gpu_time_us == 18ULL &&
                m.moe_cpu_time_us == 19ULL && m.moe_cold_experts_total == 20ULL &&
                m.audio_clips_total == 21ULL && m.audio_encode_time_us == 22ULL &&
                m.embed_requests_total == 23ULL && m.embed_items_total == 24ULL &&
                m.embed_graph_launches == 25ULL && m.embed_eager_launches == 26ULL &&
                m.pipe_a_preempt_yields_total == 27ULL && m.green_ctx_active == 1ULL &&
                m.green_ctx_p0_sms == 8ULL && m.green_ctx_backfill_sms == 62ULL &&
                m.gdn_snapshots_evacuated_total == 28ULL &&
                m.gdn_snapshots_restored_total == 29ULL && m.gdn_snapshots_live == 30ULL &&
                m.gdn_snapshots_evicted_total == 31ULL &&
                m.gdn_snapshots_pinned_bytes == 65863680ULL);

        {
            warp_embed_payload_header_t ehdr;
            (void)memset(&ehdr, 0, sizeof(ehdr));
            ehdr.struct_size = (uint32_t)sizeof(warp_embed_payload_header_t);
            ehdr.magic = WARP_EMBED_PAYLOAD_MAGIC;
            ehdr.batch_size = 2U;
            ehdr.total_tokens = 12U;
            ehdr.item_count = 1U;
            ehdr.tokens_byte_offset = 48U;
            ehdr.seq_offsets_byte_offset = 96U;
            ehdr.items_byte_offset = 112U;
            ehdr.item_seq_indices_byte_offset = 168U;
            ehdr.total_payload_bytes = 512ULL;
            failures +=
                check_cond("embed_payload_header_c99",
                           ehdr.struct_size == 48U && ehdr.magic == WARP_EMBED_PAYLOAD_MAGIC &&
                               ehdr.batch_size == 2U && ehdr.total_tokens == 12U &&
                               ehdr.item_count == 1U && ehdr.item_seq_indices_byte_offset == 168U &&
                               ehdr.total_payload_bytes == 512ULL);
        }

        {
            warp_media_payload_header_t mhdr;
            warp_media_item_desc_t pcm_item;
            warp_media_item_desc_t mel_item;

            (void)memset(&mhdr, 0, sizeof(mhdr));
            mhdr.struct_size = (uint32_t)sizeof(warp_media_payload_header_t);
            mhdr.magic = WARP_MEDIA_PAYLOAD_MAGIC;
            mhdr.token_count = 16U;
            mhdr.item_count = 2U;
            mhdr.tokens_byte_offset = 32U;
            mhdr.items_byte_offset = 96U;
            mhdr.total_payload_bytes = 5120ULL;

            (void)memset(&pcm_item, 0, sizeof(pcm_item));
            pcm_item.kind = (uint32_t)WARP_MEDIA_AUDIO_PCM16K;
            pcm_item.token_offset = 2U;
            pcm_item.token_count = 1U;
            pcm_item.dim0 = 640U;
            pcm_item.dim1 = 1U;
            pcm_item.dim2 = 4U;
            pcm_item.byte_offset = 256ULL;
            pcm_item.byte_length = 2560ULL;
            pcm_item.content_hash_lo = 0x0123456789ABCDEFULL;
            pcm_item.content_hash_hi = 0xFEDCBA9876543210ULL;

            (void)memset(&mel_item, 0, sizeof(mel_item));
            mel_item.kind = (uint32_t)WARP_MEDIA_AUDIO_MEL128;
            mel_item.token_offset = 6U;
            mel_item.token_count = 1U;
            mel_item.dim0 = 4U;
            mel_item.dim1 = 128U;
            mel_item.dim2 = 4U;
            mel_item.byte_offset = 2816ULL;
            mel_item.byte_length = 2048ULL;
            mel_item.content_hash_lo = 0x1111222233334444ULL;
            mel_item.content_hash_hi = 0x5555666677778888ULL;

            failures += check_cond(
                "media_audio_structs_c99",
                mhdr.struct_size == 32U && mhdr.magic == WARP_MEDIA_PAYLOAD_MAGIC &&
                    mhdr.item_count == 2U && mhdr.total_payload_bytes == 5120ULL &&
                    pcm_item.kind == 2U && pcm_item.dim0 == 640U && pcm_item.dim1 == 1U &&
                    pcm_item.dim2 == 4U && pcm_item.byte_length == 2560ULL && mel_item.kind == 3U &&
                    mel_item.dim0 == 4U && mel_item.dim1 == 128U && mel_item.dim2 == 4U &&
                    mel_item.byte_length == 2048ULL);
        }
    }

    return failures;
}

int main(void) {
    int failures = 0;

    failures += check_cond("event_size_64", sizeof(warp_event_t) == WARP_EVENT_SIZE_BYTES);
    failures += test_phase13_struct_layouts_and_enums();
    {
        warp_classify_payload_header_t hdr;
        (void)memset(&hdr, 0, sizeof(hdr));
        hdr.struct_size = (uint32_t)sizeof(warp_classify_payload_header_t);
        hdr.magic = WARP_CLASSIFY_PAYLOAD_MAGIC;
        hdr.tokens_byte_offset = 48U;
        hdr.seq_offsets_byte_offset = 64U;
        hdr.seg_lengths_byte_offset = 80U;
        hdr.markers_byte_offset = 96U;
        failures += check_cond("classify_payload_header_size_48",
                               sizeof(warp_classify_payload_header_t) == 48U);
        failures +=
            check_cond("classify_payload_header_fields",
                       hdr.tokens_byte_offset == 48U && hdr.seq_offsets_byte_offset == 64U &&
                           hdr.seg_lengths_byte_offset == 80U && hdr.markers_byte_offset == 96U);
    }
    failures += test_prober_contracts();
    failures += test_engine_and_model_contracts();
    failures += test_runtime_and_control_contracts();

    if (failures != 0) {
        (void)fprintf(stderr, "C99 ABI test failed with %d error(s)\n", failures);
        return 1;
    }
    return 0;
}
