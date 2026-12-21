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
    cfg.target_residency = (uint32_t)WARP_RESIDENCY_VRAM_ACTIVE;
    cfg.reserved = 0U;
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

    /* 3) WARP_REFUSED_CAPACITY admission queue depth cap (default cap = 256). */
    {
        const int32_t prompt[4] = {2, 1000, 1001, 1002};
        const warp_logit_bias_t eos_suppress[3] = {{1, -100.0F}, {50, -100.0F}, {106, -100.0F}};
        const uint64_t cap_base_id = 1000ULL;
        uint32_t submitted = 0U;
        int hit_refused = 0;

        for (uint32_t i = 0U; i < 300U; ++i) {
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
        failures += check_cond("admission_cap_refused_hit", hit_refused && submitted >= 256U);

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

    /* 2) Residency transitions: RAM_PARKED unsupported, VRAM_ACTIVE ok, UNLOADED ok + reload. */
    {
        warp_model_info_t info;
        uint32_t count = 99U;
        const warp_model_config_t mcfg = make_model_cfg(model_path);

        failures +=
            check_status("residency_ram_parked",
                         warp_model_set_residency(eng, K_MODEL_ID, WARP_RESIDENCY_RAM_PARKED),
                         WARP_ERR_UNSUPPORTED);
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

int main(void) {
    int failures = 0;
    const char* model_path = WARP_SOURCE_DIR "/.warp_golden/gemma4:12b-it-qat-mxfp8.warp";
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
    failures +=
        check_status("event_fd_pipe_b_unsupported",
                     warp_engine_event_fd(eng, WARP_PIPELINE_B, &bad_fd), WARP_ERR_UNSUPPORTED);
    {
        warp_event_t ev;
        uint32_t got = 0U;
        (void)memset(&ev, 0, sizeof(ev));
        failures += check_status("drain_pipe_b_unsupported",
                                 warp_drain_events(eng, WARP_PIPELINE_B, &ev, 1U, &got),
                                 WARP_ERR_UNSUPPORTED);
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
                load_res.vram_weights_bytes > 0ULL && load_res.max_batch == K_SAT_BATCH);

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
                info.swa_active_kv_bytes_per_seq > 0ULL);
    }

    failures += test_staging_and_single_submit(eng, efd);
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
