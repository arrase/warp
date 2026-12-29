#define _POSIX_C_SOURCE 200809L

#include "warp.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define K_MODEL_ID "gemma4-c99-gpu"
#define K_PPLX_MODEL_ID "pplx-decider:4b"
#define K_PPLX_READOUT_CLASSES 255U
#define K_VOCAB_SIZE 262144U
#define K_SPSC_CAP 64U
#define K_STAGING_POOL_BYTES (2ULL * 1024ULL * 1024ULL)
#define K_SAT_BATCH 4U
#define K_SAT_TOKENS 64U
#define K_WAIT_TIMEOUT_MS 180000ULL
#define K_DRAIN_TIMEOUT_MS 360000ULL

static int check_status(const char* name, warp_status_t actual, warp_status_t expected) {
    if (actual != expected) {
        (void)fprintf(stderr, "FAIL [%s]: expected %d (%s), got %d (%s)\n", name, (int)expected,
                      warp_status_message(expected), (int)actual, warp_status_message(actual));
        return 1;
    }
    return 0;
}

static int check_cond(const char* name, int cond) {
    if (!cond) {
        (void)fprintf(stderr, "FAIL [%s]: condition failed\n", name);
        return 1;
    }
    return 0;
}

static uint64_t monotonic_ms(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0ULL;
    }
    return ((uint64_t)ts.tv_sec * 1000ULL) + ((uint64_t)ts.tv_nsec / 1000000ULL);
}

static void sleep_ms(uint32_t ms) {
    struct timespec req;
    req.tv_sec = (time_t)(ms / 1000U);
    req.tv_nsec = (long)((ms % 1000U) * 1000000U);
    while (nanosleep(&req, &req) == -1 && errno == EINTR) {
    }
}

static int poll_event_fd(int efd, int timeout_ms) {
    struct pollfd pfd;
    pfd.fd = efd;
    pfd.events = POLLIN;
    pfd.revents = 0;
    for (;;) {
        const int rc = poll(&pfd, 1U, timeout_ms);
        if (rc < 0 && errno == EINTR) {
            continue;
        }
        if (rc > 0) {
            if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
                return -1;
            }
            uint64_t val = 0ULL;
            for (;;) {
                const ssize_t n = read(efd, &val, sizeof(val));
                if (n > 0) {
                    continue;
                }
                if (n < 0 && errno == EINTR) {
                    continue;
                }
                break;
            }
        }
        return rc;
    }
}

static warp_model_config_t make_model_cfg(const char* model_path) {
    warp_model_config_t cfg;
    (void)memset(&cfg, 0, sizeof(cfg));
    cfg.struct_size = (uint32_t)sizeof(warp_model_config_t);
    cfg.flags = WARP_MODEL_FLAG_NONE;
    cfg.model_id = K_MODEL_ID;
    cfg.model_path = model_path;
    cfg.max_batch = K_SAT_BATCH;
    cfg.max_context_tokens = 2048U;
    cfg.max_chunk_tokens = 512U;
    cfg.eval_lm_head_micro_batch = 16U;
    cfg.target_residency = (uint32_t)WARP_TARGET_RESIDENCY_VRAM_ACTIVE;
    cfg.kv_codec = (uint32_t)WARP_KV_CODEC_AUTO;
    cfg.speculative = (uint32_t)WARP_SPECULATIVE_AUTO;
    cfg.priority = (uint32_t)WARP_MODEL_PRIORITY_AUTO;
    return cfg;
}

static warp_request_t make_gen_request(uint64_t req_id, const int32_t* prompt, uint32_t prompt_len,
                                       uint64_t lease_handle, uint32_t max_new_tokens,
                                       uint32_t top_logprobs, const warp_logit_bias_t* biases,
                                       uint32_t bias_count) {
    warp_request_t req;
    (void)memset(&req, 0, sizeof(req));
    req.struct_size = (uint32_t)sizeof(warp_request_t);
    req.task_kind = (uint32_t)WARP_TASK_GENERATE;
    req.request_id = req_id;
    req.model_id = K_MODEL_ID;
    req.prompt_tokens = prompt;
    req.prompt_token_count = prompt_len;
    req.logit_biases = biases;
    req.logit_bias_count = bias_count;
    req.staging_lease_handle = lease_handle;
    req.max_new_tokens = max_new_tokens;
    req.priority = (uint32_t)WARP_PRIORITY_P1;
    req.flags = WARP_REQ_FLAG_NONE;
    req.top_logprobs = top_logprobs;
    req.temperature = 0.0F;
    req.top_k = 0;
    req.top_p = 1.0F;
    req.min_p = 0.0F;
    req.reasoning_effort = (uint32_t)WARP_REASONING_EFFORT_NONE;
    return req;
}

static int wait_for_backpressure_stall(warp_engine_t* eng, uint64_t prev_stalls,
                                       uint64_t timeout_ms, warp_engine_metrics_t* out_metrics) {
    const uint64_t deadline = monotonic_ms() + timeout_ms;
    while (monotonic_ms() < deadline) {
        (void)memset(out_metrics, 0, sizeof(*out_metrics));
        out_metrics->struct_size = (uint32_t)sizeof(warp_engine_metrics_t);
        if (warp_engine_metrics(eng, out_metrics) != WARP_OK) {
            return 0;
        }
        if (out_metrics->spsc_backpressure_stalls > prev_stalls) {
            return 1;
        }
        sleep_ms(20U);
    }
    return 0;
}

static int test_staging_and_single_submit(warp_engine_t* eng, int efd) {
    int failures = 0;
    const int32_t prompt[8] = {2, 105, 2364, 107, 1000, 106, 107, 105};
    const uint64_t prompt_bytes = (uint64_t)sizeof(prompt);

    /* 1) Acquire + release + double-release rejection + forged handle rejection. */
    {
        warp_staging_lease_t lease;
        warp_engine_metrics_t m;

        (void)memset(&lease, 0, sizeof(lease));
        lease.struct_size = (uint32_t)sizeof(warp_staging_lease_t);
        failures += check_status("staging_acquire_basic",
                                 warp_staging_acquire(eng, 1024ULL, &lease), WARP_OK);
        failures += check_cond("staging_lease_valid", lease.handle != 0ULL && lease.data != NULL &&
                                                          lease.capacity_bytes >= 1024ULL);

        (void)memset(&m, 0, sizeof(m));
        m.struct_size = (uint32_t)sizeof(m);
        failures += check_status("metrics_1_lease", warp_engine_metrics(eng, &m), WARP_OK);
        failures += check_cond("staging_leases_live_1", m.staging_leases_live == 1ULL);

        failures +=
            check_status("staging_release_first", warp_staging_release(eng, lease.handle), WARP_OK);
        failures += check_status("staging_double_release", warp_staging_release(eng, lease.handle),
                                 WARP_ERR_INVALID_HANDLE);
        failures += check_status("staging_zero_handle_release", warp_staging_release(eng, 0ULL),
                                 WARP_ERR_INVALID_HANDLE);

        /* Staging pool capacity refusal. */
        (void)memset(&lease, 0, sizeof(lease));
        lease.struct_size = (uint32_t)sizeof(warp_staging_lease_t);
        failures += check_status("staging_capacity_refused",
                                 warp_staging_acquire(eng, K_STAGING_POOL_BYTES + 4096ULL, &lease),
                                 WARP_REFUSED_CAPACITY);
    }

    /* 2) Failed submit retains caller ownership of staging lease. */
    {
        warp_staging_lease_t lease;
        warp_request_t bad_req;
        (void)memset(&lease, 0, sizeof(lease));
        lease.struct_size = (uint32_t)sizeof(warp_staging_lease_t);
        failures += check_status("staging_acquire_for_failed_submit",
                                 warp_staging_acquire(eng, prompt_bytes, &lease), WARP_OK);
        (void)memcpy(lease.data, prompt, (size_t)prompt_bytes);

        bad_req =
            make_gen_request(99ULL, (const int32_t*)lease.data, 8U, lease.handle, 4U, 0U, NULL, 0U);
        bad_req.model_id = "nonexistent-model-id";
        failures +=
            check_status("submit_unknown_model", warp_submit(eng, &bad_req), WARP_ERR_NOT_FOUND);
        failures += check_status("staging_release_after_failed_submit",
                                 warp_staging_release(eng, lease.handle), WARP_OK);
    }

    /* 3) Live submit with staging lease -> reject in-flight release -> drain to completion. */
    {
        warp_staging_lease_t lease;
        warp_request_t req;
        warp_event_t events[16];
        warp_engine_metrics_t m;
        int finished = 0;
        uint32_t tokens = 0U;
        const uint64_t deadline = monotonic_ms() + K_WAIT_TIMEOUT_MS;

        (void)memset(&lease, 0, sizeof(lease));
        lease.struct_size = (uint32_t)sizeof(warp_staging_lease_t);
        failures += check_status("staging_acquire_submit",
                                 warp_staging_acquire(eng, prompt_bytes, &lease), WARP_OK);
        (void)memcpy(lease.data, prompt, (size_t)prompt_bytes);

        req = make_gen_request(100ULL, (const int32_t*)lease.data, 8U, lease.handle, 8U, 0U, NULL,
                               0U);
        failures += check_status("submit_with_lease", warp_submit(eng, &req), WARP_OK);
        failures += check_status("staging_release_inflight_rejected",
                                 warp_staging_release(eng, lease.handle), WARP_ERR_INVALID_HANDLE);

        while (!finished && monotonic_ms() < deadline) {
            uint32_t got = 0U;
            failures +=
                check_status("drain_single",
                             warp_drain_events(eng, WARP_PIPELINE_A, events, 16U, &got), WARP_OK);
            if (got == 0U) {
                (void)poll_event_fd(efd, 200);
                continue;
            }
            for (uint32_t i = 0U; i < got; ++i) {
                if (events[i].output_slab_handle != 0ULL) {
                    failures += check_status("release_unexpected_slab",
                                             warp_output_release(eng, events[i].output_slab_handle),
                                             WARP_OK);
                }
                if (events[i].request_id == 100ULL) {
                    failures += check_cond("single_ev_ok", events[i].status == (uint32_t)WARP_OK);
                    if (events[i].event_kind == (uint8_t)WARP_EVENT_TOKEN) {
                        ++tokens;
                    }
                    if ((events[i].flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                        finished = 1;
                    }
                }
            }
        }
        failures += check_cond("single_finished", finished);
        failures += check_cond("single_tokens_emitted", tokens > 0U && tokens <= 8U);

        (void)memset(&m, 0, sizeof(m));
        m.struct_size = (uint32_t)sizeof(m);
        failures += check_status("metrics_after_single", warp_engine_metrics(eng, &m), WARP_OK);
        failures += check_cond("staging_leases_zero_after_single", m.staging_leases_live == 0ULL);
        failures += check_cond("output_slabs_zero_after_single", m.output_slabs_live == 0ULL);
    }

    return failures;
}

typedef struct sat_drain_state_s {
    uint64_t base_req_id;
    uint32_t expected_step[K_SAT_BATCH];
    uint32_t token_count[K_SAT_BATCH];
    int finished[K_SAT_BATCH];
    int tested_double_slab_release;
    uint32_t finished_count;
    uint32_t total_tokens;
} sat_drain_state_t;

/* Submits K_SAT_BATCH requests with EOS suppressed so total tokens exceed the 64-slot ring. */
static int submit_saturation_batch(warp_engine_t* eng, uint64_t base_req_id) {
    int failures = 0;
    const int32_t base_prompt[8] = {2, 105, 2364, 107, 818, 563, 106, 107};
    /* Suppress Gemma 4 EOS tokens (<eos>=1, <|tool_response>=50, <turn|>=106). */
    const warp_logit_bias_t eos_suppress[3] = {
        {1, -100.0F},
        {50, -100.0F},
        {106, -100.0F},
    };

    for (uint32_t r = 0U; r < K_SAT_BATCH; ++r) {
        int32_t prompt[8];
        warp_staging_lease_t lease;
        warp_request_t req;
        (void)memcpy(prompt, base_prompt, sizeof(prompt));
        prompt[4] += (int32_t)r;

        (void)memset(&lease, 0, sizeof(lease));
        lease.struct_size = (uint32_t)sizeof(lease);
        failures +=
            check_status("sat_staging_acquire",
                         warp_staging_acquire(eng, (uint64_t)sizeof(prompt), &lease), WARP_OK);
        (void)memcpy(lease.data, prompt, sizeof(prompt));

        req = make_gen_request(base_req_id + (uint64_t)r, (const int32_t*)lease.data, 8U,
                               lease.handle, K_SAT_TOKENS, WARP_MAX_TOP_LOGPROBS, eos_suppress, 3U);
        failures += check_status("sat_submit", warp_submit(eng, &req), WARP_OK);
    }
    return failures;
}

/* Validates one drained saturation event, its top-logprobs slab, and slab release semantics. */
static int verify_saturation_event(warp_engine_t* eng, const warp_event_t* ev,
                                   sat_drain_state_t* state) {
    int failures = 0;
    const uint64_t slab_h = ev->output_slab_handle;
    int idx = -1;

    if (ev->request_id >= state->base_req_id &&
        ev->request_id < state->base_req_id + (uint64_t)K_SAT_BATCH) {
        idx = (int)(ev->request_id - state->base_req_id);
    }
    failures += check_cond("sat_valid_req_id", idx >= 0);
    failures += check_cond("sat_ev_status_ok", ev->status == (uint32_t)WARP_OK);
    failures += check_cond("sat_ev_kind_token", ev->event_kind == (uint8_t)WARP_EVENT_TOKEN);
    failures += check_cond("sat_token_in_vocab",
                           ev->token_id >= 0 && (uint32_t)ev->token_id < K_VOCAB_SIZE);
    failures += check_cond("sat_logprob_finite", isfinite(ev->logprob));

    if (idx >= 0) {
        failures += check_cond("sat_step_monotonic", ev->step_index == state->expected_step[idx]);
        ++state->expected_step[idx];
        ++state->token_count[idx];
        ++state->total_tokens;
        if ((ev->flags & WARP_EVENT_FLAG_FINISHED) != 0U && !state->finished[idx]) {
            state->finished[idx] = 1;
            ++state->finished_count;
        }
    }

    failures += check_cond("sat_slab_present",
                           slab_h != 0ULL && ev->output_slab_data != NULL &&
                               ev->output_slab_kind == (uint8_t)WARP_SLAB_TOP_LOGPROBS &&
                               ev->top_logprobs_count == WARP_MAX_TOP_LOGPROBS &&
                               ev->output_slab_bytes ==
                                   WARP_MAX_TOP_LOGPROBS * (uint32_t)sizeof(warp_top_logprob_t));
    if (ev->output_slab_data != NULL && ev->top_logprobs_count == WARP_MAX_TOP_LOGPROBS) {
        const warp_top_logprob_t* top = (const warp_top_logprob_t*)ev->output_slab_data;
        for (uint32_t k = 0U; k < WARP_MAX_TOP_LOGPROBS; ++k) {
            if (top[k].token_id < 0 || (uint32_t)top[k].token_id >= K_VOCAB_SIZE ||
                !isfinite(top[k].logprob)) {
                failures += check_cond("sat_top_logprob_valid", 0);
                break;
            }
        }
    }
    if (slab_h != 0ULL) {
        failures += check_status("sat_output_release", warp_output_release(eng, slab_h), WARP_OK);
        if (!state->tested_double_slab_release) {
            state->tested_double_slab_release = 1;
            failures += check_status("sat_double_output_release", warp_output_release(eng, slab_h),
                                     WARP_ERR_INVALID_HANDLE);
        }
    }
    return failures;
}

/* Drains all K_SAT_BATCH requests to completion and validates every emitted token and slab. */
static int drain_saturation_batch(warp_engine_t* eng, int efd, sat_drain_state_t* state) {
    int failures = 0;
    warp_event_t batch[32];
    const uint64_t deadline = monotonic_ms() + K_DRAIN_TIMEOUT_MS;

    while (state->finished_count < K_SAT_BATCH && monotonic_ms() < deadline) {
        uint32_t got = 0U;
        failures += check_status(
            "sat_drain", warp_drain_events(eng, WARP_PIPELINE_A, batch, 32U, &got), WARP_OK);
        if (got == 0U) {
            (void)poll_event_fd(efd, 200);
            continue;
        }
        for (uint32_t i = 0U; i < got; ++i) {
            failures += verify_saturation_event(eng, &batch[i], state);
        }
    }
    return failures;
}

/* Verifies lossless SPSC backpressure saturation, zero dropped tokens, and zero resource leaks. */
static int test_spsc_saturation_and_zero_drops(warp_engine_t* eng, int efd) {
    int failures = 0;
    warp_engine_metrics_t m_before;
    warp_engine_metrics_t m_stall;
    warp_engine_metrics_t m_after;
    sat_drain_state_t state;

    (void)memset(&state, 0, sizeof(state));
    state.base_req_id = 200ULL;

    (void)memset(&m_before, 0, sizeof(m_before));
    m_before.struct_size = (uint32_t)sizeof(m_before);
    failures += check_status("sat_metrics_before", warp_engine_metrics(eng, &m_before), WARP_OK);

    failures += submit_saturation_batch(eng, state.base_req_id);

    /* Pause consumer until lossless backpressure triggers, then hold for 250 ms. */
    failures += check_cond("sat_backpressure_triggered",
                           wait_for_backpressure_stall(eng, m_before.spsc_backpressure_stalls,
                                                       K_WAIT_TIMEOUT_MS, &m_stall));
    sleep_ms(250U);

    failures += drain_saturation_batch(eng, efd, &state);

    failures += check_cond("sat_all_finished", state.finished_count == K_SAT_BATCH);
    failures +=
        check_cond("sat_exact_token_total", state.total_tokens == (K_SAT_BATCH * K_SAT_TOKENS));
    for (uint32_t r = 0U; r < K_SAT_BATCH; ++r) {
        failures += check_cond("sat_per_req_64_tokens", state.token_count[r] == K_SAT_TOKENS);
    }

    failures += check_status("sat_cache_clear_all", warp_cache_clear(eng, NULL), WARP_OK);

    (void)memset(&m_after, 0, sizeof(m_after));
    m_after.struct_size = (uint32_t)sizeof(m_after);
    failures += check_status("sat_metrics_after", warp_engine_metrics(eng, &m_after), WARP_OK);
    failures += check_cond("sat_stalls_positive",
                           m_after.spsc_backpressure_stalls > m_before.spsc_backpressure_stalls);
    failures += check_cond("sat_staging_zero", m_after.staging_leases_live == 0ULL);
    failures += check_cond("sat_slabs_zero", m_after.output_slabs_live == 0ULL);
    failures += check_cond("sat_kv_swa_zero", m_after.kv_swa_live_blocks == 0ULL);
    failures += check_cond("sat_kv_global_zero", m_after.kv_global_live_blocks == 0ULL);
    failures += check_cond("sat_spsc_empty", m_after.spsc_occupancy == 0ULL);
    failures += check_cond("sat_decode_steps_gt0", m_after.decode_steps > 0ULL);

    (void)printf("[C99 GPU saturation] tokens=%" PRIu32 " stalls=%" PRIu64 " live_leases=%" PRIu64
                 " live_slabs=%" PRIu64 " kv_swa=%" PRIu64 " kv_global=%" PRIu64 "\n",
                 state.total_tokens, m_after.spsc_backpressure_stalls, m_after.staging_leases_live,
                 m_after.output_slabs_live, m_after.kv_swa_live_blocks,
                 m_after.kv_global_live_blocks);
    return failures;
}

static int test_score_forced_answer_now_and_admission_cap(warp_engine_t* eng, int efd) {
    int failures = 0;

    /* 1) WARP_TASK_SCORE_FORCED streaming WARP_EVENT_SCORE_CHUNK 4 KiB slabs. */
    {
        int32_t tokens[64];
        warp_request_t req;
        warp_event_t batch[16];
        warp_engine_metrics_t m;
        uint32_t scored = 0U;
        int finished = 0;
        const uint64_t deadline = monotonic_ms() + K_WAIT_TIMEOUT_MS;

        tokens[0] = 2;
        for (uint32_t i = 1U; i < 64U; ++i) {
            tokens[i] = 1000 + (int32_t)i;
        }

        (void)memset(&req, 0, sizeof(req));
        req.struct_size = (uint32_t)sizeof(req);
        req.task_kind = (uint32_t)WARP_TASK_SCORE_FORCED;
        req.request_id = 301ULL;
        req.model_id = K_MODEL_ID;
        req.prompt_tokens = tokens;
        req.prompt_token_count = 64U;
        req.priority = (uint32_t)WARP_PRIORITY_P1;
        req.flags = WARP_REQ_FLAG_NONE;
        req.score_chunk_size = 64U;
        req.score_lm_head_micro_batch = 16U;
        failures += check_status("score_forced_submit", warp_submit(eng, &req), WARP_OK);

        while (!finished && monotonic_ms() < deadline) {
            uint32_t got = 0U;
            failures +=
                check_status("score_forced_drain",
                             warp_drain_events(eng, WARP_PIPELINE_A, batch, 16U, &got), WARP_OK);
            if (got == 0U) {
                (void)poll_event_fd(efd, 200);
                continue;
            }
            for (uint32_t i = 0U; i < got; ++i) {
                const warp_event_t* ev = &batch[i];
                if (ev->request_id == 301ULL) {
                    failures += check_cond("score_status_ok", ev->status == (uint32_t)WARP_OK);
                    if (ev->event_kind == (uint8_t)WARP_EVENT_SCORE_CHUNK) {
                        const warp_score_entry_t* entries =
                            (const warp_score_entry_t*)ev->output_slab_data;
                        failures +=
                            check_cond("score_slab_valid",
                                       ev->output_slab_handle != 0ULL && entries != NULL &&
                                           ev->output_slab_kind == (uint8_t)WARP_SLAB_SCORE_CHUNK &&
                                           ev->step_index == scored);
                        if (entries != NULL) {
                            for (uint32_t k = 0U; k < ev->top_logprobs_count; ++k) {
                                if (!isfinite(entries[k].target_logprob) ||
                                    entries[k].target_logprob > 1e-4F || entries[k].argmax_id < 0 ||
                                    (uint32_t)entries[k].argmax_id >= K_VOCAB_SIZE) {
                                    failures += check_cond("score_entry_valid", 0);
                                    break;
                                }
                            }
                            scored += ev->top_logprobs_count;
                        }
                    }
                    if ((ev->flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                        finished = 1;
                    }
                }
                if (ev->output_slab_handle != 0ULL) {
                    failures +=
                        check_status("score_slab_release",
                                     warp_output_release(eng, ev->output_slab_handle), WARP_OK);
                }
            }
        }
        failures += check_cond("score_finished", finished);
        failures += check_cond("score_count_63", scored == 63U);

        (void)memset(&m, 0, sizeof(m));
        m.struct_size = (uint32_t)sizeof(m);
        failures += check_status("score_metrics", warp_engine_metrics(eng, &m), WARP_OK);
        failures += check_cond("score_slabs_zero", m.output_slabs_live == 0ULL);
    }

    /* 2) Live warp_answer_now mid-generation. */
    {
        const int32_t think_prompt[10] = {2, 105, 2364, 107, 818, 106, 107, 105, 100, 107};
        warp_request_t req = make_gen_request(302ULL, think_prompt, 10U, 0ULL, 32U, 0U, NULL, 0U);
        warp_event_t batch[16];
        int answered = 0;
        int saw_answer_phase = 0;
        int finished = 0;
        uint32_t tokens = 0U;
        const uint64_t deadline = monotonic_ms() + K_WAIT_TIMEOUT_MS;

        req.flags = WARP_REQ_FLAG_ENABLE_THINKING | WARP_REQ_FLAG_PROMPT_OPENS_THOUGHT;
        req.reasoning_budget_tokens = 64;
        failures += check_status("answer_now_submit", warp_submit(eng, &req), WARP_OK);

        while (!finished && monotonic_ms() < deadline) {
            uint32_t got = 0U;
            failures +=
                check_status("answer_now_drain",
                             warp_drain_events(eng, WARP_PIPELINE_A, batch, 1U, &got), WARP_OK);
            if (got == 0U) {
                if (poll_event_fd(efd, 200) < 0) {
                    failures += check_cond("answer_now_poll_ok", 0);
                    break;
                }
                continue;
            }
            for (uint32_t i = 0U; i < got; ++i) {
                if (batch[i].output_slab_handle != 0ULL) {
                    failures += check_status("answer_now_slab_rel",
                                             warp_output_release(eng, batch[i].output_slab_handle),
                                             WARP_OK);
                }
                if (batch[i].request_id == 302ULL) {
                    if (batch[i].event_kind == (uint8_t)WARP_EVENT_TOKEN) {
                        ++tokens;
                        if (batch[i].reasoning_phase == (uint8_t)WARP_PHASE_ANSWER) {
                            saw_answer_phase = 1;
                        }
                    }
                    if ((batch[i].flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                        finished = 1;
                    }
                    if (!answered && !finished && tokens >= 2U) {
                        failures +=
                            check_status("answer_now_call", warp_answer_now(eng, 302ULL), WARP_OK);
                        answered = 1;
                    }
                }
            }
        }
        failures += check_cond("answer_now_finished", finished);
        failures += check_cond("answer_now_sent", answered);
        failures += check_cond("answer_now_reached_answer_phase", saw_answer_phase);
    }

    /* 3) Strict fail-fast WARP_REFUSED_CAPACITY admission cap (live max_batch = K_SAT_BATCH). */
    {
        const int32_t prompt[4] = {2, 1000, 1001, 1002};
        const warp_logit_bias_t eos_suppress[3] = {{1, -100.0F}, {50, -100.0F}, {106, -100.0F}};
        const uint64_t cap_base_id = 1000ULL;
        warp_engine_metrics_t m_cap_before;
        warp_engine_metrics_t m_cap_after;
        uint32_t submitted = 0U;
        int hit_refused = 0;

        (void)memset(&m_cap_before, 0, sizeof(m_cap_before));
        m_cap_before.struct_size = (uint32_t)sizeof(m_cap_before);
        failures += check_status("admission_cap_metrics_before",
                                 warp_engine_metrics(eng, &m_cap_before), WARP_OK);

        for (uint32_t i = 0U; i < 32U; ++i) {
            const warp_request_t req = make_gen_request(cap_base_id + (uint64_t)i, prompt, 4U, 0ULL,
                                                        64U, 0U, eos_suppress, 3U);
            const warp_status_t st = warp_submit(eng, &req);
            if (st == WARP_OK) {
                ++submitted;
            } else if (st == WARP_REFUSED_CAPACITY) {
                hit_refused = 1;
                break;
            } else {
                failures += check_status("admission_cap_unexpected", st, WARP_REFUSED_CAPACITY);
                break;
            }
        }
        failures +=
            check_cond("admission_cap_refused_hit", hit_refused && submitted == K_SAT_BATCH);

        (void)memset(&m_cap_after, 0, sizeof(m_cap_after));
        m_cap_after.struct_size = (uint32_t)sizeof(m_cap_after);
        failures += check_status("admission_cap_metrics_after",
                                 warp_engine_metrics(eng, &m_cap_after), WARP_OK);
        failures += check_cond("admission_cap_refused_counter_incremented",
                               m_cap_after.refused_capacity_total >=
                                   m_cap_before.refused_capacity_total + 1ULL);

        /* Cancel all submitted requests and drain every terminal FINISHED event. */
        for (uint32_t i = 0U; i < submitted; ++i) {
            failures += check_status("admission_cap_cancel",
                                     warp_cancel(eng, cap_base_id + (uint64_t)i), WARP_OK);
        }

        {
            uint32_t finished_cnt = 0U;
            warp_event_t batch[64];
            const uint64_t deadline = monotonic_ms() + K_WAIT_TIMEOUT_MS;
            while (finished_cnt < submitted && monotonic_ms() < deadline) {
                uint32_t got = 0U;
                failures += check_status("admission_cap_drain",
                                         warp_drain_events(eng, WARP_PIPELINE_A, batch, 64U, &got),
                                         WARP_OK);
                if (got == 0U) {
                    (void)poll_event_fd(efd, 200);
                    continue;
                }
                for (uint32_t i = 0U; i < got; ++i) {
                    if (batch[i].output_slab_handle != 0ULL) {
                        failures += check_status(
                            "admission_cap_slab_rel",
                            warp_output_release(eng, batch[i].output_slab_handle), WARP_OK);
                    }
                    if (batch[i].request_id >= cap_base_id &&
                        batch[i].request_id < cap_base_id + (uint64_t)submitted &&
                        (batch[i].flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                        ++finished_cnt;
                    }
                }
            }
            failures += check_cond("admission_cap_all_drained", finished_cnt == submitted);
        }
    }

    /* 4) warp_cache_clear variants. */
    failures += check_status("cache_clear_unknown_model", warp_cache_clear(eng, "no-such-model"),
                             WARP_ERR_NOT_FOUND);
    failures += check_status("cache_clear_by_id", warp_cache_clear(eng, K_MODEL_ID), WARP_OK);
    failures += check_status("cache_clear_all", warp_cache_clear(eng, NULL), WARP_OK);

    return failures;
}

static int test_backpressure_cancel_residency_and_destroy(warp_engine_t* eng, int efd,
                                                          const char* model_path) {
    int failures = 0;
    const int32_t prompt[8] = {2, 105, 2364, 107, 900, 901, 106, 107};
    const warp_logit_bias_t eos_suppress[3] = {{1, -100.0F}, {50, -100.0F}, {106, -100.0F}};

    /* 1) Fill 64-slot ring completely while paused; warp_cancel must return immediately. */
    {
        warp_engine_metrics_t m_before;
        warp_engine_metrics_t m_stall;
        warp_engine_metrics_t m_after;
        uint64_t t0 = 0ULL;
        uint64_t t1 = 0ULL;
        uint32_t finished_cnt = 0U;
        int saw_cancelled = 0;
        const uint64_t base_id = 400ULL;

        (void)memset(&m_before, 0, sizeof(m_before));
        m_before.struct_size = (uint32_t)sizeof(m_before);
        failures +=
            check_status("cancel_bp_metrics_before", warp_engine_metrics(eng, &m_before), WARP_OK);

        for (uint32_t r = 0U; r < K_SAT_BATCH; ++r) {
            const warp_request_t req =
                make_gen_request(base_id + (uint64_t)r, prompt, 8U, 0ULL, K_SAT_TOKENS,
                                 WARP_MAX_TOP_LOGPROBS, eos_suppress, 3U);
            failures += check_status("cancel_bp_submit", warp_submit(eng, &req), WARP_OK);
        }

        failures += check_cond("cancel_bp_stalled",
                               wait_for_backpressure_stall(eng, m_before.spsc_backpressure_stalls,
                                                           K_WAIT_TIMEOUT_MS, &m_stall));

        t0 = monotonic_ms();
        for (uint32_t r = 0U; r < K_SAT_BATCH; ++r) {
            failures +=
                check_status("cancel_under_bp", warp_cancel(eng, base_id + (uint64_t)r), WARP_OK);
        }
        t1 = monotonic_ms();
        failures += check_cond("cancel_under_bp_nonblocking", (t1 - t0) < 500ULL);

        {
            warp_event_t batch[32];
            const uint64_t deadline = monotonic_ms() + K_WAIT_TIMEOUT_MS;
            while (finished_cnt < K_SAT_BATCH && monotonic_ms() < deadline) {
                uint32_t got = 0U;
                failures += check_status("cancel_bp_drain",
                                         warp_drain_events(eng, WARP_PIPELINE_A, batch, 32U, &got),
                                         WARP_OK);
                if (got == 0U) {
                    (void)poll_event_fd(efd, 200);
                    continue;
                }
                for (uint32_t i = 0U; i < got; ++i) {
                    if (batch[i].output_slab_handle != 0ULL) {
                        failures += check_status(
                            "cancel_bp_slab_rel",
                            warp_output_release(eng, batch[i].output_slab_handle), WARP_OK);
                    }
                    if (batch[i].request_id >= base_id &&
                        batch[i].request_id < base_id + (uint64_t)K_SAT_BATCH &&
                        (batch[i].flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                        ++finished_cnt;
                        if (batch[i].finish_reason == (uint8_t)WARP_FINISH_CANCELLED) {
                            saw_cancelled = 1;
                        }
                    }
                }
            }
        }
        failures += check_cond("cancel_bp_all_finished", finished_cnt == K_SAT_BATCH);
        failures += check_cond("cancel_bp_saw_cancelled", saw_cancelled);

        (void)memset(&m_after, 0, sizeof(m_after));
        m_after.struct_size = (uint32_t)sizeof(m_after);
        failures +=
            check_status("cancel_bp_metrics_after", warp_engine_metrics(eng, &m_after), WARP_OK);
        failures += check_cond("cancel_bp_slabs_zero", m_after.output_slabs_live == 0ULL);
        failures += check_cond("cancel_bp_leases_zero", m_after.staging_leases_live == 0ULL);
    }

    /* 2) Residency transitions: multi-arena RAM_PARKED ok, VRAM_ACTIVE ok, UNLOADED ok + reload. */
    {
        warp_model_info_t info;
        uint32_t count = 99U;
        const warp_model_config_t mcfg = make_model_cfg(model_path);

        failures += check_status(
            "residency_ram_parked",
            warp_model_set_residency(eng, K_MODEL_ID, WARP_RESIDENCY_RAM_PARKED), WARP_OK);
        failures += check_status(
            "residency_vram_active",
            warp_model_set_residency(eng, K_MODEL_ID, WARP_RESIDENCY_VRAM_ACTIVE), WARP_OK);
        failures += check_status("residency_unloaded",
                                 warp_model_set_residency(eng, K_MODEL_ID, WARP_RESIDENCY_UNLOADED),
                                 WARP_OK);

        (void)memset(&info, 0, sizeof(info));
        info.struct_size = (uint32_t)sizeof(info);
        failures += check_status("models_query_after_unload",
                                 warp_models_query(eng, &info, 1U, &count), WARP_OK);
        failures += check_cond("models_count_zero_after_unload", count == 0U);

        /* Reload model for saturated warp_engine_destroy red control. */
        failures += check_status("model_reload_for_destroy_test", warp_model_load(eng, &mcfg, NULL),
                                 WARP_OK);
    }

    /* 3) Saturate the 64-slot ring again and call warp_engine_destroy WITHOUT draining! */
    {
        warp_engine_metrics_t m_before;
        warp_engine_metrics_t m_stall;
        uint64_t t0 = 0ULL;
        uint64_t t1 = 0ULL;
        const uint64_t base_id = 500ULL;

        (void)memset(&m_before, 0, sizeof(m_before));
        m_before.struct_size = (uint32_t)sizeof(m_before);
        failures +=
            check_status("destroy_bp_metrics_before", warp_engine_metrics(eng, &m_before), WARP_OK);

        for (uint32_t r = 0U; r < K_SAT_BATCH; ++r) {
            warp_staging_lease_t lease;
            warp_request_t req;
            (void)memset(&lease, 0, sizeof(lease));
            lease.struct_size = (uint32_t)sizeof(lease);
            failures +=
                check_status("destroy_bp_staging_acquire",
                             warp_staging_acquire(eng, (uint64_t)sizeof(prompt), &lease), WARP_OK);
            (void)memcpy(lease.data, prompt, sizeof(prompt));

            req = make_gen_request(base_id + (uint64_t)r, (const int32_t*)lease.data, 8U,
                                   lease.handle, K_SAT_TOKENS, WARP_MAX_TOP_LOGPROBS, eos_suppress,
                                   3U);
            failures += check_status("destroy_bp_submit", warp_submit(eng, &req), WARP_OK);
        }

        failures += check_cond("destroy_bp_stalled",
                               wait_for_backpressure_stall(eng, m_before.spsc_backpressure_stalls,
                                                           K_WAIT_TIMEOUT_MS, &m_stall));

        t0 = monotonic_ms();
        failures += check_status("destroy_under_saturated_ring", warp_engine_destroy(eng), WARP_OK);
        t1 = monotonic_ms();
        failures += check_cond("destroy_under_bp_prompt", (t1 - t0) < 5000ULL);
        (void)printf("[C99 GPU saturated destroy] elapsed=%" PRIu64 " ms stalls=%" PRIu64 "\n",
                     (t1 - t0), m_stall.spsc_backpressure_stalls);
    }

    return failures;
}

static int submit_pplx_classify_payload(warp_engine_t* eng, uint64_t req_id) {
    int failures = 0;
    const int32_t tokens[34] = {
        248045, 9707, 11,   1917,   220,    16,   248061, 300,  400,  500,    600,    700,
        800,    900,  1000, 248062, 248045, 9707, 11,     1917, 220,  17,     248061, 350,
        450,    550,  650,  750,    850,    950,  1050,   1150, 1250, 248062,
    };
    const int32_t cu_seqlens[3] = {0, 16, 34};
    const int32_t markers[2] = {15, 33};
    const uint32_t tok_off = (uint32_t)sizeof(warp_classify_payload_header_t);
    const uint32_t cu_off = tok_off + (uint32_t)sizeof(tokens);
    const uint32_t mrk_off = cu_off + (uint32_t)sizeof(cu_seqlens);
    const uint64_t total_bytes = (uint64_t)mrk_off + (uint64_t)sizeof(markers);
    warp_staging_lease_t lease;
    warp_classify_payload_header_t hdr;
    warp_request_t req;

    (void)memset(&lease, 0, sizeof(lease));
    lease.struct_size = (uint32_t)sizeof(lease);
    failures += check_status("pplx_staging_acquire", warp_staging_acquire(eng, total_bytes, &lease),
                             WARP_OK);
    if (lease.data == NULL) {
        return failures + 1;
    }

    (void)memset(lease.data, 0xA5, (size_t)total_bytes);
    (void)memset(&hdr, 0, sizeof(hdr));
    hdr.struct_size = (uint32_t)sizeof(hdr);
    hdr.magic = WARP_CLASSIFY_PAYLOAD_MAGIC;
    hdr.mode = (uint32_t)WARP_CLASSIFY_MODE_SEPARATE;
    hdr.total_tokens = 34U;
    hdr.num_questions = 2U;
    hdr.num_seqs_or_units = 2U;
    hdr.num_segments = 0U;
    hdr.tokens_byte_offset = tok_off;
    hdr.seq_offsets_byte_offset = cu_off;
    hdr.seg_lengths_byte_offset = 0U;
    hdr.markers_byte_offset = mrk_off;
    hdr.reserved = 0U;

    {
        unsigned char* base = (unsigned char*)lease.data;
        (void)memcpy(base, &hdr, sizeof(hdr));
        (void)memcpy(base + tok_off, tokens, sizeof(tokens));
        (void)memcpy(base + cu_off, cu_seqlens, sizeof(cu_seqlens));
        (void)memcpy(base + mrk_off, markers, sizeof(markers));
    }

    (void)memset(&req, 0, sizeof(req));
    req.struct_size = (uint32_t)sizeof(req);
    req.task_kind = (uint32_t)WARP_TASK_CLASSIFY;
    req.request_id = req_id;
    req.model_id = K_PPLX_MODEL_ID;
    req.prompt_tokens = NULL;
    req.prompt_token_count = 34U;
    req.staging_lease_handle = lease.handle;
    req.priority = (uint32_t)WARP_PRIORITY_P0_SYSTEM1;
    failures += check_status("pplx_classify_submit", warp_submit(eng, &req), WARP_OK);
    return failures;
}

static int run_pplx_classify_once(warp_engine_t* eng, int efd, uint64_t req_id,
                                  float out_logits[2][K_PPLX_READOUT_CLASSES]) {
    int failures = 0;
    warp_event_t batch[8];
    uint32_t seen_questions = 0U;
    int finished = 0;
    const uint64_t deadline = monotonic_ms() + K_WAIT_TIMEOUT_MS;

    /* Sentinel pre-fill output buffer so partial writes cannot silently pass. */
    for (uint32_t q = 0U; q < 2U; ++q) {
        for (uint32_t c = 0U; c < K_PPLX_READOUT_CLASSES; ++c) {
            out_logits[q][c] = NAN;
        }
    }

    failures += submit_pplx_classify_payload(eng, req_id);

    while (!finished && monotonic_ms() < deadline) {
        uint32_t got = 0U;
        failures += check_status("pplx_classify_drain",
                                 warp_drain_events(eng, WARP_PIPELINE_A, batch, 8U, &got), WARP_OK);
        if (got == 0U) {
            (void)poll_event_fd(efd, 200);
            continue;
        }
        for (uint32_t i = 0U; i < got; ++i) {
            const warp_event_t* ev = &batch[i];
            if (ev->request_id == req_id) {
                failures += check_cond("pplx_ev_ok", ev->status == (uint32_t)WARP_OK);
                failures +=
                    check_cond("pplx_ev_kind", ev->event_kind == (uint8_t)WARP_EVENT_CLASSIFY);
                failures += check_cond("pplx_slab_kind",
                                       ev->output_slab_kind == (uint8_t)WARP_SLAB_CLASSIFY);
                failures += check_cond("pplx_classes_255", ev->aux_u32 == K_PPLX_READOUT_CLASSES);
                failures += check_cond("pplx_slab_bytes",
                                       ev->output_slab_bytes ==
                                           K_PPLX_READOUT_CLASSES * (uint32_t)sizeof(float));
                failures += check_cond("pplx_step_idx",
                                       ev->step_index == seen_questions && ev->step_index < 2U);
                if (ev->output_slab_data != NULL && ev->step_index < 2U) {
                    (void)memcpy(out_logits[ev->step_index], ev->output_slab_data,
                                 K_PPLX_READOUT_CLASSES * sizeof(float));
                }
                ++seen_questions;
                if ((ev->flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                    finished = 1;
                }
            }
            if (ev->output_slab_handle != 0ULL) {
                failures += check_status("pplx_slab_release",
                                         warp_output_release(eng, ev->output_slab_handle), WARP_OK);
            }
        }
    }

    failures += check_cond("pplx_classify_finished", finished && seen_questions == 2U);
    for (uint32_t q = 0U; q < 2U; ++q) {
        for (uint32_t c = 0U; c < K_PPLX_READOUT_CLASSES; ++c) {
            if (!isfinite(out_logits[q][c])) {
                failures += check_cond("pplx_logit_finite", 0);
                break;
            }
        }
    }
    return failures;
}

static int test_pplx_classify_ram_parking_and_coexistence(warp_engine_t* eng, int efd,
                                                          const char* pplx_path) {
    int failures = 0;
    warp_model_config_t pcfg;
    warp_model_load_result_t load_res;
    warp_model_info_t infos[4];
    uint32_t count = 0U;
    float baseline[2][K_PPLX_READOUT_CLASSES];
    float reloaded[2][K_PPLX_READOUT_CLASSES];
    warp_engine_metrics_t m_before;
    warp_engine_metrics_t m_parked;
    warp_engine_metrics_t m_active;

    if (access(pplx_path, R_OK) != 0) {
        (void)printf("[C99 GPU pplx] skipping coexistence/RAM-parking test (%s not found)\n",
                     pplx_path);
        return 0;
    }

    /* 1) Load pplx-decider:4b alongside already-resident gemma4:12b in 16 GB VRAM! */
    (void)memset(&pcfg, 0, sizeof(pcfg));
    pcfg.struct_size = (uint32_t)sizeof(pcfg);
    pcfg.flags = WARP_MODEL_FLAG_NONE;
    pcfg.model_id = K_PPLX_MODEL_ID;
    pcfg.model_path = pplx_path;
    pcfg.max_batch = 1U;
    pcfg.max_context_tokens = 4096U;
    pcfg.target_residency = (uint32_t)WARP_TARGET_RESIDENCY_VRAM_ACTIVE;
    pcfg.kv_codec = (uint32_t)WARP_KV_CODEC_AUTO;
    pcfg.speculative = (uint32_t)WARP_SPECULATIVE_AUTO;
    pcfg.priority = (uint32_t)WARP_MODEL_PRIORITY_P0_SYSTEM1;

    (void)memset(&load_res, 0, sizeof(load_res));
    load_res.struct_size = (uint32_t)sizeof(load_res);
    failures += check_status("pplx_coexist_load", warp_model_load(eng, &pcfg, &load_res), WARP_OK);
    failures += check_cond(
        "pplx_load_res_valid",
        load_res.feasible == 1U && load_res.residency == (uint32_t)WARP_RESIDENCY_VRAM_ACTIVE &&
            load_res.vram_weights_bytes > 0ULL && load_res.pinned_ram_bytes > 0ULL);

    for (uint32_t i = 0U; i < 4U; ++i) {
        (void)memset(&infos[i], 0, sizeof(infos[i]));
        infos[i].struct_size = (uint32_t)sizeof(infos[i]);
    }
    failures +=
        check_status("coexist_models_query", warp_models_query(eng, infos, 4U, &count), WARP_OK);
    failures += check_cond("coexist_count_2", count == 2U);

    /* 1b) Active DRY_RUN rejection for unsupported speculative modes on stateless pplx-decider. */
    {
        warp_model_config_t spec_cfg;
        warp_model_load_result_t spec_res;

        (void)memset(&spec_cfg, 0, sizeof(spec_cfg));
        spec_cfg.struct_size = (uint32_t)sizeof(spec_cfg);
        spec_cfg.flags = WARP_MODEL_FLAG_DRY_RUN;
        spec_cfg.model_id = K_PPLX_MODEL_ID;
        spec_cfg.model_path = NULL;
        spec_cfg.max_batch = 1U;
        spec_cfg.max_context_tokens = 4096U;
        spec_cfg.target_residency = (uint32_t)WARP_TARGET_RESIDENCY_VRAM_ACTIVE;
        spec_cfg.kv_codec = (uint32_t)WARP_KV_CODEC_AUTO;
        spec_cfg.priority = (uint32_t)WARP_MODEL_PRIORITY_P0_SYSTEM1;

        spec_cfg.speculative = (uint32_t)WARP_SPECULATIVE_ENABLED;
        (void)memset(&spec_res, 0, sizeof(spec_res));
        spec_res.struct_size = (uint32_t)sizeof(spec_res);
        failures += check_status("pplx_dry_run_reject_spec_enabled",
                                 warp_model_load(eng, &spec_cfg, &spec_res), WARP_ERR_UNSUPPORTED);
        failures += check_cond("pplx_dry_run_spec_enabled_reason",
                               spec_res.feasible == 0U &&
                                   spec_res.feasibility.infeasible_reason ==
                                       (uint32_t)WARP_INFEASIBLE_UNSUPPORTED_SPECULATIVE);

        spec_cfg.speculative = (uint32_t)WARP_SPECULATIVE_SUFFIX_ONLY;
        (void)memset(&spec_res, 0, sizeof(spec_res));
        spec_res.struct_size = (uint32_t)sizeof(spec_res);
        failures += check_status("pplx_dry_run_reject_spec_suffix",
                                 warp_model_load(eng, &spec_cfg, &spec_res), WARP_ERR_UNSUPPORTED);
        failures += check_cond("pplx_dry_run_spec_suffix_reason",
                               spec_res.feasible == 0U &&
                                   spec_res.feasibility.infeasible_reason ==
                                       (uint32_t)WARP_INFEASIBLE_UNSUPPORTED_SPECULATIVE);
    }

    /* 2) Run baseline classify pass and capture exact FP32 logits. */
    failures += run_pplx_classify_once(eng, efd, 8001ULL, baseline);

    /* 2b) Interleaved coexistence: start 48-token Gemma 4 generation and submit P0-System1
     *     pplx-decider classify mid-generation, verifying bit-exact parity for BOTH models. */
    {
        enum { K_INTERLEAVE_TOKENS = 48 };
        const int32_t gen_prompt[8] = {2, 105, 2364, 107, 1200, 1201, 106, 107};
        const warp_logit_bias_t eos_suppress[3] = {{1, -100.0F}, {50, -100.0F}, {106, -100.0F}};
        int32_t ref_gen_tokens[K_INTERLEAVE_TOKENS];
        int32_t got_gen_tokens[K_INTERLEAVE_TOKENS];
        float got_cls_logits[2][K_PPLX_READOUT_CLASSES];
        uint32_t ref_gen_count = 0U;
        uint32_t got_gen_count = 0U;
        uint32_t got_cls_questions = 0U;
        int ref_gen_finished = 0;
        int got_gen_finished = 0;
        int cls_submitted = 0;
        int cls_finished = 0;
        int cls_finished_before_gen = 0;

        for (uint32_t i = 0U; i < (uint32_t)K_INTERLEAVE_TOKENS; ++i) {
            ref_gen_tokens[i] = -1;
            got_gen_tokens[i] = -1;
        }
        for (uint32_t q = 0U; q < 2U; ++q) {
            for (uint32_t c = 0U; c < K_PPLX_READOUT_CLASSES; ++c) {
                got_cls_logits[q][c] = NAN;
            }
        }

        /* Standalone Gemma 4 reference sequence. */
        failures +=
            check_status("interleave_ref_cache_clear", warp_cache_clear(eng, K_MODEL_ID), WARP_OK);
        {
            const warp_request_t ref_req = make_gen_request(
                8049ULL, gen_prompt, 8U, 0ULL, (uint32_t)K_INTERLEAVE_TOKENS, 0U, eos_suppress, 3U);
            warp_event_t batch[16];
            const uint64_t deadline = monotonic_ms() + K_WAIT_TIMEOUT_MS;
            failures += check_status("interleave_ref_submit", warp_submit(eng, &ref_req), WARP_OK);
            while (!ref_gen_finished && monotonic_ms() < deadline) {
                uint32_t got = 0U;
                failures += check_status("interleave_ref_drain",
                                         warp_drain_events(eng, WARP_PIPELINE_A, batch, 16U, &got),
                                         WARP_OK);
                if (got == 0U) {
                    (void)poll_event_fd(efd, 200);
                    continue;
                }
                for (uint32_t i = 0U; i < got; ++i) {
                    if (batch[i].output_slab_handle != 0ULL) {
                        failures += check_status(
                            "interleave_ref_slab_rel",
                            warp_output_release(eng, batch[i].output_slab_handle), WARP_OK);
                    }
                    if (batch[i].request_id == 8049ULL) {
                        failures +=
                            check_cond("interleave_ref_ok", batch[i].status == (uint32_t)WARP_OK);
                        if (batch[i].event_kind == (uint8_t)WARP_EVENT_TOKEN &&
                            ref_gen_count < (uint32_t)K_INTERLEAVE_TOKENS) {
                            ref_gen_tokens[ref_gen_count++] = batch[i].token_id;
                        }
                        if ((batch[i].flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                            ref_gen_finished = 1;
                        }
                    }
                }
            }
        }
        failures += check_cond("interleave_ref_complete",
                               ref_gen_finished && ref_gen_count == (uint32_t)K_INTERLEAVE_TOKENS);

        /* Interleaved run: submit Gemma 4, inject P0-System1 classify after first 2 tokens. */
        failures +=
            check_status("interleave_run_cache_clear", warp_cache_clear(eng, K_MODEL_ID), WARP_OK);
        {
            const warp_request_t run_req = make_gen_request(
                8050ULL, gen_prompt, 8U, 0ULL, (uint32_t)K_INTERLEAVE_TOKENS, 0U, eos_suppress, 3U);
            warp_event_t batch[8];
            const uint64_t deadline = monotonic_ms() + K_WAIT_TIMEOUT_MS;
            failures += check_status("interleave_gen_submit", warp_submit(eng, &run_req), WARP_OK);
            while ((!got_gen_finished || !cls_finished) && monotonic_ms() < deadline) {
                const uint32_t cap = cls_submitted ? 8U : 1U;
                uint32_t got = 0U;
                failures += check_status("interleave_drain",
                                         warp_drain_events(eng, WARP_PIPELINE_A, batch, cap, &got),
                                         WARP_OK);
                if (got == 0U) {
                    (void)poll_event_fd(efd, 200);
                    continue;
                }
                for (uint32_t i = 0U; i < got; ++i) {
                    const warp_event_t* ev = &batch[i];
                    if (ev->request_id == 8050ULL) {
                        failures +=
                            check_cond("interleave_gen_ok", ev->status == (uint32_t)WARP_OK);
                        if (ev->event_kind == (uint8_t)WARP_EVENT_TOKEN &&
                            got_gen_count < (uint32_t)K_INTERLEAVE_TOKENS) {
                            got_gen_tokens[got_gen_count++] = ev->token_id;
                        }
                        if ((ev->flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                            got_gen_finished = 1;
                        }
                        if (!cls_submitted && !got_gen_finished && got_gen_count >= 2U) {
                            failures += submit_pplx_classify_payload(eng, 8051ULL);
                            cls_submitted = 1;
                        }
                    } else if (ev->request_id == 8051ULL) {
                        failures +=
                            check_cond("interleave_cls_ok", ev->status == (uint32_t)WARP_OK);
                        failures += check_cond("interleave_cls_kind",
                                               ev->event_kind == (uint8_t)WARP_EVENT_CLASSIFY);
                        if (ev->output_slab_data != NULL && ev->step_index < 2U) {
                            (void)memcpy(got_cls_logits[ev->step_index], ev->output_slab_data,
                                         K_PPLX_READOUT_CLASSES * sizeof(float));
                        }
                        ++got_cls_questions;
                        if ((ev->flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                            cls_finished = 1;
                            if (!got_gen_finished) {
                                cls_finished_before_gen = 1;
                            }
                        }
                    }
                    if (ev->output_slab_handle != 0ULL) {
                        failures +=
                            check_status("interleave_slab_rel",
                                         warp_output_release(eng, ev->output_slab_handle), WARP_OK);
                    }
                }
            }
        }
        failures += check_cond("interleave_cls_submitted_mid_gen", cls_submitted);
        failures += check_cond("interleave_cls_finished", cls_finished && got_cls_questions == 2U);
        failures += check_cond("interleave_p0_preempted_mid_gen", cls_finished_before_gen);
        failures += check_cond("interleave_cls_logits_bit_exact",
                               memcmp(baseline, got_cls_logits, sizeof(baseline)) == 0);
        failures += check_cond("interleave_gen_finished",
                               got_gen_finished && got_gen_count == (uint32_t)K_INTERLEAVE_TOKENS);
        failures += check_cond("interleave_gen_tokens_bit_exact",
                               memcmp(ref_gen_tokens, got_gen_tokens, sizeof(ref_gen_tokens)) == 0);
        (void)printf("[C99 GPU interleaved coexistence] gemma4=%u tok + pplx P0 mid-gen: "
                     "BIT-EXACT (p0_before_gen_done=%d)\n",
                     got_gen_count, cls_finished_before_gen);
    }

    /* 3) Negative control: out-of-bounds marker rejected with WARP_ERR_INVALID_ARG. */
    {
        warp_staging_lease_t bad_lease;
        warp_classify_payload_header_t bad_hdr;
        warp_request_t bad_req;
        const int32_t toks[4] = {10, 20, 30, 248062};
        const int32_t cu[2] = {0, 4};
        const int32_t bad_mrk[1] = {4}; /* == total_tokens -> OOB! */
        const uint32_t tok_off = (uint32_t)sizeof(bad_hdr);
        const uint32_t cu_off = tok_off + (uint32_t)sizeof(toks);
        const uint32_t mrk_off = cu_off + (uint32_t)sizeof(cu);
        const uint64_t total_sz = (uint64_t)mrk_off + (uint64_t)sizeof(bad_mrk);

        (void)memset(&bad_lease, 0, sizeof(bad_lease));
        bad_lease.struct_size = (uint32_t)sizeof(bad_lease);
        failures += check_status("pplx_neg_acquire",
                                 warp_staging_acquire(eng, total_sz, &bad_lease), WARP_OK);
        (void)memset(&bad_hdr, 0, sizeof(bad_hdr));
        bad_hdr.struct_size = (uint32_t)sizeof(bad_hdr);
        bad_hdr.magic = WARP_CLASSIFY_PAYLOAD_MAGIC;
        bad_hdr.mode = (uint32_t)WARP_CLASSIFY_MODE_SEPARATE;
        bad_hdr.total_tokens = 4U;
        bad_hdr.num_questions = 1U;
        bad_hdr.num_seqs_or_units = 1U;
        bad_hdr.tokens_byte_offset = tok_off;
        bad_hdr.seq_offsets_byte_offset = cu_off;
        bad_hdr.markers_byte_offset = mrk_off;
        {
            unsigned char* base = (unsigned char*)bad_lease.data;
            (void)memcpy(base, &bad_hdr, sizeof(bad_hdr));
            (void)memcpy(base + tok_off, toks, sizeof(toks));
            (void)memcpy(base + cu_off, cu, sizeof(cu));
            (void)memcpy(base + mrk_off, bad_mrk, sizeof(bad_mrk));
        }

        (void)memset(&bad_req, 0, sizeof(bad_req));
        bad_req.struct_size = (uint32_t)sizeof(bad_req);
        bad_req.task_kind = (uint32_t)WARP_TASK_CLASSIFY;
        bad_req.request_id = 8002ULL;
        bad_req.model_id = K_PPLX_MODEL_ID;
        bad_req.staging_lease_handle = bad_lease.handle;
        bad_req.priority = (uint32_t)WARP_PRIORITY_P0_SYSTEM1;
        failures +=
            check_status("pplx_neg_oob_marker", warp_submit(eng, &bad_req), WARP_ERR_INVALID_ARG);
        failures += check_status("pplx_neg_release_lease",
                                 warp_staging_release(eng, bad_lease.handle), WARP_OK);
    }

    /* 4) Repeated VRAM_ACTIVE <-> RAM_PARKED cycles with bit-exact logits & 3-pool accounting. */
    (void)memset(&m_before, 0, sizeof(m_before));
    m_before.struct_size = (uint32_t)sizeof(m_before);
    failures += check_status("pplx_metrics_before", warp_engine_metrics(eng, &m_before), WARP_OK);

    for (uint32_t cycle = 0U; cycle < 2U; ++cycle) {
        uint64_t parked_bytes = 0ULL;
        failures += check_status(
            "pplx_park", warp_model_set_residency(eng, K_PPLX_MODEL_ID, WARP_RESIDENCY_RAM_PARKED),
            WARP_OK);

        for (uint32_t i = 0U; i < 4U; ++i) {
            (void)memset(&infos[i], 0, sizeof(infos[i]));
            infos[i].struct_size = (uint32_t)sizeof(infos[i]);
        }
        failures +=
            check_status("pplx_query_parked", warp_models_query(eng, infos, 4U, &count), WARP_OK);
        failures += check_cond("pplx_query_parked_count", count == 2U);
        for (uint32_t i = 0U; i < count; ++i) {
            if (strcmp(infos[i].model_id, K_PPLX_MODEL_ID) == 0) {
                const uint64_t expected_mlock =
                    (infos[i].is_mlocked != 0U) ? infos[i].host_parked_bytes : 0ULL;
                failures += check_cond("pplx_info_parked",
                                       infos[i].residency == (uint32_t)WARP_RESIDENCY_RAM_PARKED &&
                                           infos[i].vram_weights_bytes == 0ULL &&
                                           infos[i].host_parked_bytes > 0ULL &&
                                           infos[i].host_mlocked_bytes == expected_mlock &&
                                           infos[i].pinned_ram_bytes == load_res.pinned_ram_bytes);
                parked_bytes = infos[i].host_parked_bytes;
            } else if (strcmp(infos[i].model_id, K_MODEL_ID) == 0) {
                failures += check_cond("gemma4_stays_active_while_pplx_parked",
                                       infos[i].residency == (uint32_t)WARP_RESIDENCY_VRAM_ACTIVE);
            }
        }

        /* Submitting an invalid classify payload while parked returns WARP_ERR_INVALID_ARG
         * without spuriously reactivating the parked model, and retains the caller's lease. */
        if (cycle == 0U) {
            warp_staging_lease_t p_lease;
            warp_request_t p_req;
            (void)memset(&p_lease, 0, sizeof(p_lease));
            p_lease.struct_size = (uint32_t)sizeof(p_lease);
            failures += check_status("pplx_parked_lease_acq",
                                     warp_staging_acquire(eng, 128ULL, &p_lease), WARP_OK);
            (void)memset(p_lease.data, 0, 128U);
            (void)memset(&p_req, 0, sizeof(p_req));
            p_req.struct_size = (uint32_t)sizeof(p_req);
            p_req.task_kind = (uint32_t)WARP_TASK_CLASSIFY;
            p_req.request_id = 8009ULL;
            p_req.model_id = K_PPLX_MODEL_ID;
            p_req.staging_lease_handle = p_lease.handle;
            p_req.priority = (uint32_t)WARP_PRIORITY_P0_SYSTEM1;
            failures += check_status("pplx_submit_invalid_while_parked", warp_submit(eng, &p_req),
                                     WARP_ERR_INVALID_ARG);
            failures += check_status("pplx_parked_lease_rel",
                                     warp_staging_release(eng, p_lease.handle), WARP_OK);
        }

        (void)memset(&m_parked, 0, sizeof(m_parked));
        m_parked.struct_size = (uint32_t)sizeof(m_parked);
        failures +=
            check_status("pplx_metrics_parked", warp_engine_metrics(eng, &m_parked), WARP_OK);
        failures +=
            check_cond("pplx_3pool_parked",
                       m_parked.host_parked_current_bytes == parked_bytes &&
                           m_parked.host_parked_peak_bytes >= parked_bytes &&
                           m_parked.pinned_ram_current_bytes == m_before.pinned_ram_current_bytes &&
                           m_parked.vram_weights_bytes < m_before.vram_weights_bytes);

        failures += check_status(
            "pplx_unpark",
            warp_model_set_residency(eng, K_PPLX_MODEL_ID, WARP_RESIDENCY_VRAM_ACTIVE), WARP_OK);

        (void)memset(&m_active, 0, sizeof(m_active));
        m_active.struct_size = (uint32_t)sizeof(m_active);
        failures +=
            check_status("pplx_metrics_active", warp_engine_metrics(eng, &m_active), WARP_OK);
        failures +=
            check_cond("pplx_3pool_reconciled",
                       m_active.host_parked_current_bytes == 0ULL &&
                           m_active.host_mlocked_current_bytes == 0ULL &&
                           m_active.pinned_ram_current_bytes == m_before.pinned_ram_current_bytes &&
                           m_active.vram_weights_bytes == m_before.vram_weights_bytes);

        failures += run_pplx_classify_once(eng, efd, 8010ULL + (uint64_t)cycle, reloaded);
        failures += check_cond("pplx_bit_exact_after_unpark",
                               memcmp(baseline, reloaded, sizeof(baseline)) == 0);
    }

    (void)printf("[C99 GPU pplx] coexistence + 2x RAM Parking OK (peak_mlocked=%" PRIu64
                 " B, pinned=%" PRIu64 " B)\n",
                 m_active.host_mlocked_peak_bytes, m_active.pinned_ram_current_bytes);

    /* 4b) Capacity-pressure alias 3rd-model parking (P1 parks idle P0-System1) + on-demand
     *     auto-reactivation directly via warp_submit with bit-exact logits. */
    {
        const char* alias_id = "pplx-p1-alias";
        const int32_t busy_prompt[8] = {2, 105, 2364, 107, 1300, 1301, 106, 107};
        const warp_logit_bias_t eos_suppress[3] = {{1, -100.0F}, {50, -100.0F}, {106, -100.0F}};
        warp_model_config_t alias_cfg;
        warp_model_load_result_t alias_res;
        float auto_react_logits[2][K_PPLX_READOUT_CLASSES];
        int resized_gemma = 0;

        (void)memset(&alias_cfg, 0, sizeof(alias_cfg));
        alias_cfg.struct_size = (uint32_t)sizeof(alias_cfg);
        alias_cfg.flags = WARP_MODEL_FLAG_DRY_RUN;
        alias_cfg.model_id = alias_id;
        alias_cfg.model_path = pplx_path;
        alias_cfg.max_batch = 1U;
        alias_cfg.max_context_tokens = 4096U;
        alias_cfg.target_residency = (uint32_t)WARP_TARGET_RESIDENCY_VRAM_ACTIVE;
        alias_cfg.kv_codec = (uint32_t)WARP_KV_CODEC_AUTO;
        alias_cfg.speculative = (uint32_t)WARP_SPECULATIVE_AUTO;
        alias_cfg.priority = (uint32_t)WARP_MODEL_PRIORITY_P1;

        (void)memset(&alias_res, 0, sizeof(alias_res));
        alias_res.struct_size = (uint32_t)sizeof(alias_res);
        failures += check_status("pplx_alias_dry_check",
                                 warp_model_load(eng, &alias_cfg, &alias_res), WARP_OK);

        /* On >= 24 GB GPUs where default K_MODEL_ID leaves >= 2.41 GiB free alongside pplx,
         * expand K_MODEL_ID context/batch so it stays co-resident while leaving < 2.41 GiB free
         * so the 3rd P1 alias triggers capacity parking deterministically. */
        if (alias_res.feasibility.models_to_park_count == 0U) {
            static const struct {
                uint32_t batch;
                uint32_t ctx;
                uint32_t chunk;
            } kGrowShapes[] = {
                {16U, 131072U, 10240U}, {24U, 196608U, 512U}, {16U, 196608U, 512U},
                {12U, 196608U, 512U},   {8U, 196608U, 512U},  {8U, 131072U, 512U},
                {8U, 65536U, 512U},     {4U, 196608U, 512U},  {4U, 131072U, 512U},
                {4U, 65536U, 512U},     {4U, 32768U, 512U},
            };
            for (size_t s = 0U; s < (sizeof(kGrowShapes) / sizeof(kGrowShapes[0])); ++s) {
                warp_model_config_t grow_cfg;
                warp_model_load_result_t grow_res;
                (void)memset(&grow_cfg, 0, sizeof(grow_cfg));
                grow_cfg.struct_size = (uint32_t)sizeof(grow_cfg);
                grow_cfg.flags = WARP_MODEL_FLAG_DRY_RUN;
                grow_cfg.model_id = K_MODEL_ID;
                grow_cfg.model_path = NULL;
                grow_cfg.max_batch = kGrowShapes[s].batch;
                grow_cfg.max_context_tokens = kGrowShapes[s].ctx;
                grow_cfg.max_chunk_tokens = kGrowShapes[s].chunk;
                grow_cfg.eval_lm_head_micro_batch = 16U;
                (void)memset(&grow_res, 0, sizeof(grow_res));
                grow_res.struct_size = (uint32_t)sizeof(grow_res);
                if (warp_model_load(eng, &grow_cfg, &grow_res) == WARP_OK &&
                    grow_res.feasible == 1U && grow_res.feasibility.models_to_park_count == 0U &&
                    grow_res.feasibility.vram_available_bytes >=
                        grow_res.feasibility.vram_total_required_bytes +
                            (64ULL * 1024ULL * 1024ULL)) {
                    grow_cfg.flags = WARP_MODEL_FLAG_NONE;
                    if (warp_model_load(eng, &grow_cfg, &grow_res) == WARP_OK) {
                        resized_gemma = 1;
                        (void)memset(&alias_res, 0, sizeof(alias_res));
                        alias_res.struct_size = (uint32_t)sizeof(alias_res);
                        if (warp_model_load(eng, &alias_cfg, &alias_res) == WARP_OK &&
                            alias_res.feasible == 1U &&
                            alias_res.feasibility.models_to_park_count >= 1U) {
                            break;
                        }
                    }
                }
            }
        }
        failures += check_cond("pplx_alias_requires_parking",
                               alias_res.feasible == 1U &&
                                   alias_res.feasibility.models_to_park_count >= 1U);

        /* Keep K_MODEL_ID busy (in_flight == 1) so idle K_PPLX_MODEL_ID is the chosen victim. */
        {
            const warp_request_t busy_req =
                make_gen_request(8080ULL, busy_prompt, 8U, 0ULL, 32U, 0U, eos_suppress, 3U);
            failures +=
                check_status("pplx_alias_busy_submit", warp_submit(eng, &busy_req), WARP_OK);
        }

        alias_cfg.flags = WARP_MODEL_FLAG_NONE;
        (void)memset(&alias_res, 0, sizeof(alias_res));
        alias_res.struct_size = (uint32_t)sizeof(alias_res);
        failures +=
            check_status("pplx_alias_load", warp_model_load(eng, &alias_cfg, &alias_res), WARP_OK);
        failures += check_cond("pplx_alias_load_parked_victim",
                               alias_res.feasible == 1U &&
                                   alias_res.residency == (uint32_t)WARP_RESIDENCY_VRAM_ACTIVE &&
                                   alias_res.feasibility.models_to_park_count >= 1U);

        for (uint32_t i = 0U; i < 4U; ++i) {
            (void)memset(&infos[i], 0, sizeof(infos[i]));
            infos[i].struct_size = (uint32_t)sizeof(infos[i]);
        }
        failures +=
            check_status("pplx_alias_query_3", warp_models_query(eng, infos, 4U, &count), WARP_OK);
        failures += check_cond("pplx_alias_count_3", count == 3U);
        {
            int gemma_ok = 0;
            int alias_ok = 0;
            int pplx_parked = 0;
            for (uint32_t i = 0U; i < count; ++i) {
                if (strcmp(infos[i].model_id, K_MODEL_ID) == 0 &&
                    infos[i].residency == (uint32_t)WARP_RESIDENCY_VRAM_ACTIVE) {
                    gemma_ok = 1;
                } else if (strcmp(infos[i].model_id, alias_id) == 0 &&
                           infos[i].residency == (uint32_t)WARP_RESIDENCY_VRAM_ACTIVE) {
                    alias_ok = 1;
                } else if (strcmp(infos[i].model_id, K_PPLX_MODEL_ID) == 0 &&
                           infos[i].residency == (uint32_t)WARP_RESIDENCY_RAM_PARKED &&
                           infos[i].vram_weights_bytes == 0ULL &&
                           infos[i].host_parked_bytes > 0ULL) {
                    pplx_parked = 1;
                }
            }
            failures += check_cond("pplx_alias_victim_states", gemma_ok && alias_ok && pplx_parked);
        }

        /* Drain busy K_MODEL_ID generation and refresh its LRU timestamp so alias_id is LRU P1. */
        {
            int finished = 0;
            warp_event_t batch[16];
            const uint64_t deadline = monotonic_ms() + K_WAIT_TIMEOUT_MS;
            while (!finished && monotonic_ms() < deadline) {
                uint32_t got = 0U;
                failures += check_status("pplx_alias_busy_drain",
                                         warp_drain_events(eng, WARP_PIPELINE_A, batch, 16U, &got),
                                         WARP_OK);
                if (got == 0U) {
                    (void)poll_event_fd(efd, 200);
                    continue;
                }
                for (uint32_t i = 0U; i < got; ++i) {
                    if (batch[i].output_slab_handle != 0ULL) {
                        failures += check_status(
                            "pplx_alias_busy_slab_rel",
                            warp_output_release(eng, batch[i].output_slab_handle), WARP_OK);
                    }
                    if (batch[i].request_id == 8080ULL) {
                        failures +=
                            check_cond("pplx_alias_busy_ok", batch[i].status == (uint32_t)WARP_OK);
                        if ((batch[i].flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                            finished = 1;
                        }
                    }
                }
            }
            failures += check_cond("pplx_alias_busy_finished", finished);
        }
        {
            const warp_request_t touch_req =
                make_gen_request(8082ULL, busy_prompt, 8U, 0ULL, 2U, 0U, eos_suppress, 3U);
            int finished = 0;
            warp_event_t batch[8];
            const uint64_t deadline = monotonic_ms() + K_WAIT_TIMEOUT_MS;
            failures +=
                check_status("pplx_alias_touch_submit", warp_submit(eng, &touch_req), WARP_OK);
            while (!finished && monotonic_ms() < deadline) {
                uint32_t got = 0U;
                failures +=
                    check_status("pplx_alias_touch_drain",
                                 warp_drain_events(eng, WARP_PIPELINE_A, batch, 8U, &got), WARP_OK);
                if (got == 0U) {
                    (void)poll_event_fd(efd, 200);
                    continue;
                }
                for (uint32_t i = 0U; i < got; ++i) {
                    if (batch[i].output_slab_handle != 0ULL) {
                        failures += check_status(
                            "pplx_alias_touch_slab_rel",
                            warp_output_release(eng, batch[i].output_slab_handle), WARP_OK);
                    }
                    if (batch[i].request_id == 8082ULL &&
                        (batch[i].flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                        finished = 1;
                    }
                }
            }
            failures += check_cond("pplx_alias_touch_finished", finished);
        }

        /* Submit directly to RAM_PARKED K_PPLX_MODEL_ID via warp_submit -> auto-reactivation! */
        failures += run_pplx_classify_once(eng, efd, 8081ULL, auto_react_logits);
        failures += check_cond("pplx_auto_react_bit_exact",
                               memcmp(baseline, auto_react_logits, sizeof(baseline)) == 0);

        for (uint32_t i = 0U; i < 4U; ++i) {
            (void)memset(&infos[i], 0, sizeof(infos[i]));
            infos[i].struct_size = (uint32_t)sizeof(infos[i]);
        }
        failures += check_status("pplx_auto_react_query", warp_models_query(eng, infos, 4U, &count),
                                 WARP_OK);
        {
            int pplx_active = 0;
            int gemma_active = 0;
            int alias_parked = 0;
            for (uint32_t i = 0U; i < count; ++i) {
                if (strcmp(infos[i].model_id, K_PPLX_MODEL_ID) == 0 &&
                    infos[i].residency == (uint32_t)WARP_RESIDENCY_VRAM_ACTIVE &&
                    infos[i].vram_weights_bytes > 0ULL && infos[i].host_parked_bytes == 0ULL) {
                    pplx_active = 1;
                } else if (strcmp(infos[i].model_id, K_MODEL_ID) == 0 &&
                           infos[i].residency == (uint32_t)WARP_RESIDENCY_VRAM_ACTIVE) {
                    gemma_active = 1;
                } else if (strcmp(infos[i].model_id, alias_id) == 0 &&
                           infos[i].residency == (uint32_t)WARP_RESIDENCY_RAM_PARKED) {
                    alias_parked = 1;
                }
            }
            failures +=
                check_cond("pplx_auto_react_states", pplx_active && gemma_active && alias_parked);
        }

        failures +=
            check_status("pplx_alias_unload",
                         warp_model_set_residency(eng, alias_id, WARP_RESIDENCY_UNLOADED), WARP_OK);
        failures += check_status("pplx_alias_count_after_unload",
                                 warp_models_query(eng, NULL, 0U, &count), WARP_OK);
        failures += check_cond("pplx_alias_count_back_to_2", count == 2U);

        if (resized_gemma) {
            warp_model_config_t restore_cfg;
            (void)memset(&restore_cfg, 0, sizeof(restore_cfg));
            restore_cfg.struct_size = (uint32_t)sizeof(restore_cfg);
            restore_cfg.flags = WARP_MODEL_FLAG_NONE;
            restore_cfg.model_id = K_MODEL_ID;
            restore_cfg.model_path = NULL;
            restore_cfg.max_batch = K_SAT_BATCH;
            restore_cfg.max_context_tokens = 2048U;
            restore_cfg.max_chunk_tokens = 512U;
            restore_cfg.eval_lm_head_micro_batch = 16U;
            failures += check_status("pplx_alias_restore_gemma",
                                     warp_model_load(eng, &restore_cfg, NULL), WARP_OK);
        }
    }

    /* 5) Unload pplx-decider:4b so Gemma 4 single-model tests continue cleanly. */
    failures += check_status(
        "pplx_unload", warp_model_set_residency(eng, K_PPLX_MODEL_ID, WARP_RESIDENCY_UNLOADED),
        WARP_OK);
    failures +=
        check_status("pplx_count_after_unload", warp_models_query(eng, NULL, 0U, &count), WARP_OK);
    failures += check_cond("pplx_only_gemma4_left", count == 1U);
    return failures;
}

static uint64_t ceil_div_u64_c99(uint64_t n, uint64_t d) {
    return (n == 0ULL || d == 0ULL) ? 0ULL : (((n - 1ULL) / d) + 1ULL);
}

static void pick_overbudget_vram_shape_c99(uint64_t vram_usable_bytes, uint32_t* out_batch,
                                           uint32_t* out_ctx, uint32_t* out_chunk) {
    const uint64_t gib = 1024ULL * 1024ULL * 1024ULL;
    if (vram_usable_bytes <= 18ULL * gib) {
        *out_batch = 4U;
        *out_ctx = 262144U;
        *out_chunk = 512U;
    } else if (vram_usable_bytes <= 28ULL * gib) {
        *out_batch = 8U;
        *out_ctx = 262144U;
        *out_chunk = 512U;
    } else if (vram_usable_bytes <= 40ULL * gib) {
        *out_batch = 12U;
        *out_ctx = 262144U;
        *out_chunk = 512U;
    } else if (vram_usable_bytes <= 50ULL * gib) {
        *out_batch = 16U;
        *out_ctx = 262144U;
        *out_chunk = 512U;
    } else if (vram_usable_bytes <= 68ULL * gib) {
        *out_batch = 24U;
        *out_ctx = 262144U;
        *out_chunk = 512U;
    } else {
        *out_batch = 16U;
        *out_ctx = 131072U;
        *out_chunk = 12288U;
    }
}

static int test_phase13_governor_dry_run_and_hot_reconfig(warp_engine_t* eng, int efd,
                                                          const warp_prober_result_t* prober) {
    int failures = 0;
    warp_model_info_t info_before;
    warp_model_info_t info_after;
    warp_engine_metrics_t m_before;
    warp_engine_metrics_t m_after;
    uint32_t count = 0U;

    /* 1) Verify evolved warp_model_info_t per-arena & active-config fields + metrics fields. */
    (void)memset(&info_before, 0, sizeof(info_before));
    info_before.struct_size = (uint32_t)sizeof(info_before);
    failures += check_status("p13_models_query_before",
                             warp_models_query(eng, &info_before, 1U, &count), WARP_OK);
    failures += check_cond(
        "p13_model_info_per_arena_fields",
        count == 1U && info_before.kv_codec == (uint32_t)WARP_KV_CODEC_BF16 &&
            (info_before.speculative == (uint32_t)WARP_SPECULATIVE_ENABLED ||
             info_before.speculative == (uint32_t)WARP_SPECULATIVE_DISABLED) &&
            info_before.priority == (uint32_t)WARP_MODEL_PRIORITY_P1 &&
            info_before.prefix_cache_enabled == 1U && info_before.cuda_graphs_enabled == 1U &&
            info_before.vram_weights_bytes > 0ULL && info_before.vram_kv_budget_bytes > 0ULL &&
            info_before.vram_gdn_bytes == 0ULL &&
            info_before.vram_mmu_overhead_bytes ==
                ceil_div_u64_c99(info_before.pinned_ram_bytes, 512ULL) &&
            info_before.pinned_driver_ram_overhead_bytes ==
                ceil_div_u64_c99(info_before.pinned_ram_bytes, 36ULL) &&
            info_before.host_parked_bytes == 0ULL && info_before.host_mlocked_bytes == 0ULL);

    (void)memset(&m_before, 0, sizeof(m_before));
    m_before.struct_size = (uint32_t)sizeof(m_before);
    failures += check_status("p13_metrics_before", warp_engine_metrics(eng, &m_before), WARP_OK);
    {
        const uint64_t expected_driver_floor =
            ceil_div_u64_c99(m_before.pinned_ram_current_bytes, 36ULL);
        failures += check_cond(
            "p13_metrics_new_fields",
            m_before.vram_scratch_bytes == prober->va_scratch_bytes &&
                m_before.vram_cublaslt_reserved_bytes == prober->cublaslt_workspaces_bytes &&
                m_before.vram_cublaslt_workspace_bytes > 0ULL &&
                m_before.vram_cublaslt_workspace_bytes <= m_before.vram_cublaslt_reserved_bytes &&
                m_before.vram_mmu_overhead_bytes ==
                    ceil_div_u64_c99(m_before.pinned_ram_current_bytes, 512ULL) &&
                m_before.pinned_driver_ram_overhead_bytes >= expected_driver_floor &&
                m_before.pinned_driver_ram_overhead_bytes <= expected_driver_floor + 4ULL &&
                m_before.vram_reservoir_used_bytes ==
                    (m_before.vram_scratch_bytes + m_before.vram_weights_bytes +
                     info_before.vram_vision_bytes + m_before.vram_kv_bytes) &&
                m_before.host_parked_current_bytes == 0ULL);
    }

    /* 2) Side-effect-free over-budget DRY_RUN with model_path == NULL populates feasibility. */
    {
        warp_model_config_t dry_cfg;
        warp_model_load_result_t dry_res;
        uint32_t ov_batch = 0U;
        uint32_t ov_ctx = 0U;
        uint32_t ov_chunk = 0U;
        pick_overbudget_vram_shape_c99(prober->vram_usable_bytes, &ov_batch, &ov_ctx, &ov_chunk);

        (void)memset(&dry_cfg, 0, sizeof(dry_cfg));
        dry_cfg.struct_size = (uint32_t)sizeof(dry_cfg);
        dry_cfg.flags = WARP_MODEL_FLAG_DRY_RUN;
        dry_cfg.model_id = K_MODEL_ID;
        dry_cfg.model_path = NULL;
        dry_cfg.max_batch = ov_batch;
        dry_cfg.max_context_tokens = ov_ctx;
        dry_cfg.max_chunk_tokens = ov_chunk;
        dry_cfg.eval_lm_head_micro_batch = 16U;

        (void)memset(&dry_res, 0, sizeof(dry_res));
        dry_res.struct_size = (uint32_t)sizeof(dry_res);
        failures += check_status("p13_dry_run_overbudget", warp_model_load(eng, &dry_cfg, &dry_res),
                                 WARP_REFUSED_CAPACITY);
        failures += check_cond(
            "p13_dry_run_feasibility_populated",
            dry_res.feasible == 0U && dry_res.feasibility.feasible == 0U &&
                dry_res.feasibility.infeasible_reason == (uint32_t)WARP_INFEASIBLE_VRAM_BUDGET &&
                dry_res.feasibility.vram_deficit_bytes > 0ULL &&
                dry_res.feasibility.max_achievable_context_tokens > 0U &&
                dry_res.feasibility.max_achievable_context_tokens < ov_ctx &&
                dry_res.feasibility.vram_weights_bytes == info_before.vram_weights_bytes &&
                dry_res.feasibility.vram_kv_budget_bytes > 0ULL);

        /* Also check kv_codec & speculative rejection under C99 dry_run. */
        dry_cfg.max_batch = K_SAT_BATCH;
        dry_cfg.max_context_tokens = 2048U;
        dry_cfg.max_chunk_tokens = 512U;
        dry_cfg.kv_codec = (uint32_t)WARP_KV_CODEC_INT8;
        (void)memset(&dry_res, 0, sizeof(dry_res));
        dry_res.struct_size = (uint32_t)sizeof(dry_res);
        failures += check_status("p13_dry_run_reject_int8_kv",
                                 warp_model_load(eng, &dry_cfg, &dry_res), WARP_ERR_INVALID_ARG);
        failures += check_cond("p13_dry_run_int8_reason",
                               dry_res.feasible == 0U &&
                                   dry_res.feasibility.infeasible_reason ==
                                       (uint32_t)WARP_INFEASIBLE_UNSUPPORTED_KV_CODEC);

        dry_cfg.kv_codec = (uint32_t)WARP_KV_CODEC_NVFP4_FWHT256;
        (void)memset(&dry_res, 0, sizeof(dry_res));
        dry_res.struct_size = (uint32_t)sizeof(dry_res);
        failures += check_status("p13_dry_run_reject_nvfp4_kv",
                                 warp_model_load(eng, &dry_cfg, &dry_res), WARP_ERR_INVALID_ARG);
        failures += check_cond("p13_dry_run_nvfp4_reason",
                               dry_res.feasible == 0U &&
                                   dry_res.feasibility.infeasible_reason ==
                                       (uint32_t)WARP_INFEASIBLE_UNSUPPORTED_KV_CODEC);

        dry_cfg.kv_codec = (uint32_t)WARP_KV_CODEC_AUTO;
        if (info_before.speculative == (uint32_t)WARP_SPECULATIVE_ENABLED) {
            dry_cfg.speculative = (uint32_t)WARP_SPECULATIVE_ENABLED;
            (void)memset(&dry_res, 0, sizeof(dry_res));
            dry_res.struct_size = (uint32_t)sizeof(dry_res);
            failures += check_status("p13_dry_run_spec_enabled",
                                     warp_model_load(eng, &dry_cfg, &dry_res), WARP_OK);
            failures += check_cond("p13_dry_run_spec_enabled_res",
                                   dry_res.feasible == 1U &&
                                       dry_res.speculative == (uint32_t)WARP_SPECULATIVE_ENABLED);

            dry_cfg.speculative = (uint32_t)WARP_SPECULATIVE_SUFFIX_ONLY;
            (void)memset(&dry_res, 0, sizeof(dry_res));
            dry_res.struct_size = (uint32_t)sizeof(dry_res);
            failures += check_status("p13_dry_run_spec_suffix",
                                     warp_model_load(eng, &dry_cfg, &dry_res), WARP_OK);
            failures +=
                check_cond("p13_dry_run_spec_suffix_res",
                           dry_res.feasible == 1U &&
                               dry_res.speculative == (uint32_t)WARP_SPECULATIVE_SUFFIX_ONLY);
        } else {
            dry_cfg.speculative = (uint32_t)WARP_SPECULATIVE_ENABLED;
            (void)memset(&dry_res, 0, sizeof(dry_res));
            dry_res.struct_size = (uint32_t)sizeof(dry_res);
            failures +=
                check_status("p13_dry_run_reject_spec_enabled",
                             warp_model_load(eng, &dry_cfg, &dry_res), WARP_ERR_UNSUPPORTED);
            failures += check_cond("p13_dry_run_spec_reason",
                                   dry_res.feasible == 0U &&
                                       dry_res.feasibility.infeasible_reason ==
                                           (uint32_t)WARP_INFEASIBLE_UNSUPPORTED_SPECULATIVE);

            dry_cfg.speculative = (uint32_t)WARP_SPECULATIVE_SUFFIX_ONLY;
            (void)memset(&dry_res, 0, sizeof(dry_res));
            dry_res.struct_size = (uint32_t)sizeof(dry_res);
            failures +=
                check_status("p13_dry_run_reject_spec_suffix",
                             warp_model_load(eng, &dry_cfg, &dry_res), WARP_ERR_UNSUPPORTED);
            failures += check_cond("p13_dry_run_spec_suffix_reason",
                                   dry_res.feasible == 0U &&
                                       dry_res.feasibility.infeasible_reason ==
                                           (uint32_t)WARP_INFEASIBLE_UNSUPPORTED_SPECULATIVE);
        }

        dry_cfg.speculative = 99U;
        (void)memset(&dry_res, 0, sizeof(dry_res));
        dry_res.struct_size = (uint32_t)sizeof(dry_res);
        failures += check_status("p13_dry_run_reject_spec_invalid",
                                 warp_model_load(eng, &dry_cfg, &dry_res), WARP_ERR_INVALID_ARG);

        /* Verify dry_run had zero side effects on model state and metrics. */
        (void)memset(&info_after, 0, sizeof(info_after));
        info_after.struct_size = (uint32_t)sizeof(info_after);
        failures += check_status("p13_models_query_after_dry_run",
                                 warp_models_query(eng, &info_after, 1U, &count), WARP_OK);
        failures +=
            check_cond("p13_dry_run_info_byte_identical",
                       count == 1U && memcmp(&info_before, &info_after, sizeof(info_before)) == 0);

        (void)memset(&m_after, 0, sizeof(m_after));
        m_after.struct_size = (uint32_t)sizeof(m_after);
        failures +=
            check_status("p13_metrics_after_dry_run", warp_engine_metrics(eng, &m_after), WARP_OK);
        failures += check_cond("p13_dry_run_metrics_byte_identical",
                               memcmp(&m_before, &m_after, sizeof(m_before)) == 0);
    }

    /* 3) Hot in-place reconfiguration under C99 (model_path == NULL), verifying new max_batch
     *    admission enforcement with WARP_REFUSED_CAPACITY, then restoring original config. */
    {
        warp_model_config_t reconf;
        warp_model_load_result_t reconf_res;
        const int32_t prompt[4] = {2, 1000, 1001, 1002};
        const warp_logit_bias_t eos_suppress[3] = {{1, -100.0F}, {50, -100.0F}, {106, -100.0F}};

        (void)memset(&reconf, 0, sizeof(reconf));
        reconf.struct_size = (uint32_t)sizeof(reconf);
        reconf.flags = WARP_MODEL_FLAG_DISABLE_PREFIX_CACHE;
        reconf.model_id = K_MODEL_ID;
        reconf.model_path = NULL;
        reconf.max_batch = 2U;
        reconf.max_context_tokens = 4096U;
        reconf.target_residency = (uint32_t)WARP_TARGET_RESIDENCY_AUTO;
        reconf.kv_codec = (uint32_t)WARP_KV_CODEC_AUTO;
        reconf.speculative = (uint32_t)WARP_SPECULATIVE_AUTO;
        reconf.priority = (uint32_t)WARP_MODEL_PRIORITY_AUTO;

        (void)memset(&reconf_res, 0, sizeof(reconf_res));
        reconf_res.struct_size = (uint32_t)sizeof(reconf_res);
        failures += check_status("p13_hot_reconf_apply", warp_model_load(eng, &reconf, &reconf_res),
                                 WARP_OK);
        failures += check_cond("p13_hot_reconf_res", reconf_res.feasible == 1U &&
                                                         reconf_res.max_batch == 2U &&
                                                         reconf_res.max_context_tokens == 4096U);

        (void)memset(&info_after, 0, sizeof(info_after));
        info_after.struct_size = (uint32_t)sizeof(info_after);
        failures += check_status("p13_query_after_reconf",
                                 warp_models_query(eng, &info_after, 1U, &count), WARP_OK);
        failures +=
            check_cond("p13_info_after_reconf", count == 1U && info_after.max_batch == 2U &&
                                                    info_after.max_context_tokens == 4096U &&
                                                    info_after.prefix_cache_enabled == 0U);

        /* Saturate reconfigured max_batch=2 limit and verify immediate WARP_REFUSED_CAPACITY. */
        {
            const uint64_t base_id = 1500ULL;
            uint64_t refused_before = 0ULL;
            uint32_t finished_cnt = 0U;
            warp_event_t batch[16];
            const uint64_t deadline = monotonic_ms() + K_WAIT_TIMEOUT_MS;

            (void)memset(&m_before, 0, sizeof(m_before));
            m_before.struct_size = (uint32_t)sizeof(m_before);
            failures += check_status("p13_reconf_refuse_metrics_before",
                                     warp_engine_metrics(eng, &m_before), WARP_OK);
            refused_before = m_before.refused_capacity_total;

            for (uint32_t i = 0U; i < 2U; ++i) {
                const warp_request_t req = make_gen_request(base_id + (uint64_t)i, prompt, 4U, 0ULL,
                                                            48U, 0U, eos_suppress, 3U);
                failures += check_status("p13_reconf_sat_submit", warp_submit(eng, &req), WARP_OK);
            }
            {
                const warp_request_t excess =
                    make_gen_request(base_id + 2ULL, prompt, 4U, 0ULL, 48U, 0U, eos_suppress, 3U);
                failures += check_status("p13_reconf_sat_refused", warp_submit(eng, &excess),
                                         WARP_REFUSED_CAPACITY);
            }

            (void)memset(&m_after, 0, sizeof(m_after));
            m_after.struct_size = (uint32_t)sizeof(m_after);
            failures += check_status("p13_reconf_refuse_metrics_after",
                                     warp_engine_metrics(eng, &m_after), WARP_OK);
            failures += check_cond("p13_reconf_refused_counter_inc",
                                   m_after.refused_capacity_total >= refused_before + 1ULL);

            for (uint32_t i = 0U; i < 2U; ++i) {
                failures += check_status("p13_reconf_sat_cancel",
                                         warp_cancel(eng, base_id + (uint64_t)i), WARP_OK);
            }
            while (finished_cnt < 2U && monotonic_ms() < deadline) {
                uint32_t got = 0U;
                failures += check_status("p13_reconf_sat_drain",
                                         warp_drain_events(eng, WARP_PIPELINE_A, batch, 16U, &got),
                                         WARP_OK);
                if (got == 0U) {
                    (void)poll_event_fd(efd, 200);
                    continue;
                }
                for (uint32_t i = 0U; i < got; ++i) {
                    if (batch[i].output_slab_handle != 0ULL) {
                        failures += check_status(
                            "p13_reconf_sat_slab_rel",
                            warp_output_release(eng, batch[i].output_slab_handle), WARP_OK);
                    }
                    if (batch[i].request_id >= base_id && batch[i].request_id < base_id + 2ULL &&
                        (batch[i].flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                        ++finished_cnt;
                    }
                }
            }
            failures += check_cond("p13_reconf_sat_drained", finished_cnt == 2U);
        }

        /* Restore original max_batch=K_SAT_BATCH, max_context_tokens=2048, prefix_cache ON. */
        reconf.flags = WARP_MODEL_FLAG_NONE;
        reconf.max_batch = K_SAT_BATCH;
        reconf.max_context_tokens = 2048U;
        (void)memset(&reconf_res, 0, sizeof(reconf_res));
        reconf_res.struct_size = (uint32_t)sizeof(reconf_res);
        failures += check_status("p13_hot_reconf_restore",
                                 warp_model_load(eng, &reconf, &reconf_res), WARP_OK);
        failures += check_cond("p13_hot_reconf_restore_res",
                               reconf_res.feasible == 1U && reconf_res.max_batch == K_SAT_BATCH &&
                                   reconf_res.max_context_tokens == 2048U);

        (void)memset(&info_after, 0, sizeof(info_after));
        info_after.struct_size = (uint32_t)sizeof(info_after);
        failures += check_status("p13_query_after_restore",
                                 warp_models_query(eng, &info_after, 1U, &count), WARP_OK);
        failures += check_cond("p13_info_after_restore",
                               count == 1U && info_after.max_batch == K_SAT_BATCH &&
                                   info_after.max_context_tokens == 2048U &&
                                   info_after.prefix_cache_enabled == 1U);
    }

    (void)printf("[C99 GPU Phase 13] dry_run + hot_reconfig + metrics + refusal OK\n");
    return failures;
}

int main(void) {
    int failures = 0;
    const char* model_path = WARP_SOURCE_DIR "/.warp_golden/gemma4:12b-it-qat-mxfp8.warp";
    const char* pplx_path = WARP_SOURCE_DIR "/.warp_golden/pplx-decider:4b.warp";
    warp_prober_options_t probe_opts;
    warp_prober_result_t probe_res;
    warp_engine_options_t eng_opts;
    warp_engine_t* eng = NULL;
    int efd = -1;
    int bad_fd = -1;

    /* 1) warp_prober_run + warp_engine_create(preprobed_result) + event_fd + load + query. */
    (void)memset(&probe_opts, 0, sizeof(probe_opts));
    probe_opts.struct_size = (uint32_t)sizeof(probe_opts);
    probe_opts.device_index = 0;
    probe_opts.flags = WARP_PROBER_FLAG_NONE;

    (void)memset(&probe_res, 0, sizeof(probe_res));
    probe_res.struct_size = (uint32_t)sizeof(probe_res);
    failures += check_status("prober_run", warp_prober_run(&probe_opts, &probe_res), WARP_OK);
    failures +=
        check_cond("prober_sm120", probe_res.compute_major >= 12U && probe_res.sm_count > 0U &&
                                       probe_res.vram_total_bytes > 0ULL);

    (void)memset(&eng_opts, 0, sizeof(eng_opts));
    eng_opts.struct_size = (uint32_t)sizeof(eng_opts);
    eng_opts.device_index = probe_res.device_index;
    eng_opts.flags = WARP_ENGINE_FLAG_NONE;
    eng_opts.spsc_ring_capacity = K_SPSC_CAP;
    eng_opts.staging_pool_bytes = K_STAGING_POOL_BYTES;
    eng_opts.preprobed_result = &probe_res;

    failures +=
        check_status("engine_create_preprobed", warp_engine_create(&eng_opts, &eng), WARP_OK);
    if (eng == NULL) {
        return 1;
    }

    failures +=
        check_status("event_fd_pipe_a", warp_engine_event_fd(eng, WARP_PIPELINE_A, &efd), WARP_OK);
    failures += check_cond("event_fd_valid", efd >= 0);
    if (efd >= 0) {
        const int fl = fcntl(efd, F_GETFL, 0);
        failures += check_cond("event_fd_nonblock", fl >= 0 && (fl & O_NONBLOCK) != 0);
    }
    failures += check_status("event_fd_pipe_b", warp_engine_event_fd(eng, WARP_PIPELINE_B, &bad_fd),
                             WARP_OK);
    failures += check_cond("event_fd_pipe_b_valid", bad_fd >= 0 && bad_fd != efd);
    if (bad_fd >= 0) {
        const int fl_b = fcntl(bad_fd, F_GETFL, 0);
        failures += check_cond("event_fd_pipe_b_nonblock", fl_b >= 0 && (fl_b & O_NONBLOCK) != 0);
    }
    {
        int invalid_fd = -1;
        failures += check_status("event_fd_invalid_pipeline",
                                 warp_engine_event_fd(eng, (warp_pipeline_t)99, &invalid_fd),
                                 WARP_ERR_INVALID_ARG);
    }
    {
        warp_event_t ev;
        uint32_t got = 0U;
        (void)memset(&ev, 0, sizeof(ev));
        failures += check_status("drain_pipe_b_empty",
                                 warp_drain_events(eng, WARP_PIPELINE_B, &ev, 1U, &got), WARP_OK);
        failures += check_cond("drain_pipe_b_zero", got == 0U);
        failures += check_status("drain_invalid_pipeline",
                                 warp_drain_events(eng, (warp_pipeline_t)99, &ev, 1U, &got),
                                 WARP_ERR_INVALID_ARG);
    }

    {
        const warp_model_config_t mcfg = make_model_cfg(model_path);
        warp_model_load_result_t load_res;
        warp_model_info_t info;
        uint32_t count = 0U;

        (void)memset(&load_res, 0, sizeof(load_res));
        load_res.struct_size = (uint32_t)sizeof(load_res);
        failures += check_status("model_load", warp_model_load(eng, &mcfg, &load_res), WARP_OK);
        failures += check_cond(
            "load_res_valid",
            load_res.feasible == 1U && load_res.residency == (uint32_t)WARP_RESIDENCY_VRAM_ACTIVE &&
                load_res.vram_weights_bytes > 0ULL && load_res.max_batch == K_SAT_BATCH &&
                load_res.vision_mode == (uint32_t)WARP_VISION_MODE_VRAM &&
                load_res.vram_vision_bytes == 104857600ULL && load_res.pinned_vision_bytes == 0ULL);

        (void)memset(&info, 0, sizeof(info));
        info.struct_size = (uint32_t)sizeof(info);
        failures +=
            check_status("models_query", warp_models_query(eng, &info, 1U, &count), WARP_OK);
        failures += check_cond(
            "model_info_valid",
            count == 1U && strcmp(info.model_id, K_MODEL_ID) == 0 &&
                info.vocab_size == K_VOCAB_SIZE && info.active_weight_bytes_per_token > 0ULL &&
                info.vram_weights_bytes > 0ULL &&
                info.residency == (uint32_t)WARP_RESIDENCY_VRAM_ACTIVE &&
                info.in_flight_requests == 0U && info.kv_bytes_per_token_per_seq > 0ULL &&
                info.swa_active_kv_bytes_per_seq > 0ULL && info.has_vision == 1U &&
                info.has_audio == 1U && info.vision_mode == (uint32_t)WARP_VISION_MODE_VRAM &&
                info.vram_vision_bytes == 104857600ULL && info.pinned_vision_bytes == 0ULL);

        /* Multimodal Gemma 4 12B must reject unaligned 4x4 RGB8 image with WARP_ERR_INVALID_ARG
         * and WARP_MEDIA_AUDIO_MEL128 with WARP_ERR_UNSUPPORTED, retaining caller lease ownership
         * with 0 leaked StagingLeases. */
        {
            warp_staging_lease_t mm_lease;
            warp_engine_metrics_t mm_metrics;
            (void)memset(&mm_lease, 0, sizeof(mm_lease));
            mm_lease.struct_size = (uint32_t)sizeof(mm_lease);
            failures += check_status("mm_invalid_lease_acq",
                                     warp_staging_acquire(eng, 4096ULL, &mm_lease), WARP_OK);
            uint8_t* base = (uint8_t*)mm_lease.data;
            (void)memset(base, 0, 4096U);
            warp_media_payload_header_t hdr;
            hdr.struct_size = (uint32_t)sizeof(hdr);
            hdr.magic = WARP_MEDIA_PAYLOAD_MAGIC;
            hdr.token_count = 4U;
            hdr.item_count = 1U;
            hdr.tokens_byte_offset = (uint32_t)sizeof(hdr);
            hdr.items_byte_offset = 48U;
            hdr.total_payload_bytes = 256U;
            (void)memcpy(base, &hdr, sizeof(hdr));
            const int32_t toks[4] = {2, 100, 101, 102};
            (void)memcpy(base + hdr.tokens_byte_offset, toks, sizeof(toks));
            warp_media_item_desc_t item;
            (void)memset(&item, 0, sizeof(item));
            item.kind = (uint32_t)WARP_MEDIA_IMAGE_RGB8;
            item.token_offset = 1U;
            item.token_count = 2U;
            item.dim0 = 4U;
            item.dim1 = 4U;
            item.dim2 = 3U;
            item.byte_offset = 128ULL;
            item.byte_length = 48ULL;
            (void)memcpy(base + hdr.items_byte_offset, &item, sizeof(item));

            warp_request_t mm_req =
                make_gen_request(77777ULL, (const int32_t*)(base + hdr.tokens_byte_offset), 4U,
                                 mm_lease.handle, 4U, 0U, NULL, 0U);
            mm_req.flags = WARP_REQ_FLAG_MULTIMODAL_PAYLOAD;
            failures += check_status("mm_4x4_image_invalid", warp_submit(eng, &mm_req),
                                     WARP_ERR_INVALID_ARG);

            item.kind = (uint32_t)WARP_MEDIA_AUDIO_MEL128;
            (void)memcpy(base + hdr.items_byte_offset, &item, sizeof(item));
            mm_req.request_id = 77778ULL;
            failures += check_status("mm_mel128_unsupported", warp_submit(eng, &mm_req),
                                     WARP_ERR_UNSUPPORTED);

            failures += check_status("mm_invalid_lease_rel",
                                     warp_staging_release(eng, mm_lease.handle), WARP_OK);
            (void)memset(&mm_metrics, 0, sizeof(mm_metrics));
            mm_metrics.struct_size = (uint32_t)sizeof(mm_metrics);
            failures +=
                check_status("mm_invalid_metrics", warp_engine_metrics(eng, &mm_metrics), WARP_OK);
            failures += check_cond("mm_zero_leaked_leases", mm_metrics.staging_leases_live == 0ULL);
        }
    }

    failures += test_staging_and_single_submit(eng, efd);
    failures += test_phase13_governor_dry_run_and_hot_reconfig(eng, efd, &probe_res);
    failures += test_pplx_classify_ram_parking_and_coexistence(eng, efd, pplx_path);
    failures += test_spsc_saturation_and_zero_drops(eng, efd);
    failures += test_score_forced_answer_now_and_admission_cap(eng, efd);

    /* Consumes and destroys `eng` under full SPSC saturation without draining. */
    failures += test_backpressure_cancel_residency_and_destroy(eng, efd, model_path);

    failures += check_status("engine_destroy_null", warp_engine_destroy(NULL), WARP_OK);
    failures +=
        check_cond("status_message_valid", strcmp(warp_status_message(WARP_OK), "WARP_OK") == 0 &&
                                               strcmp(warp_status_message(WARP_REFUSED_CAPACITY),
                                                      "WARP_REFUSED_CAPACITY") == 0);

    if (failures != 0) {
        (void)fprintf(stderr, "C99 GPU ABI test failed with %d error(s)\n", failures);
        return 1;
    }
    (void)printf("C99 GPU ABI test: ALL PASSED\n");
    return 0;
}
