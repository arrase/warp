#include "warp.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int check_status(const char* test_name, warp_status_t actual, warp_status_t expected) {
    if (actual != expected) {
        (void)fprintf(stderr, "FAIL [%s]: expected status %d, got %d\n", test_name, (int)expected,
                      (int)actual);
        return 1;
    }
    return 0;
}

int main(void) {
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

    /* 1. NULL out pointer (with NULL opts and with valid opts). */
    failures +=
        check_status("null_opts_null_out", warp_prober_run(NULL, NULL), WARP_ERR_INVALID_ARG);
    failures += check_status("valid_opts_null_out", warp_prober_run(&valid_opts, NULL),
                             WARP_ERR_INVALID_ARG);

    /* 2. Invalid out.struct_size (0, size - 1, size + 1) with NULL and valid opts. */
    {
        const uint32_t bad_out_sizes[3] = {
            0U,
            (uint32_t)(sizeof(warp_prober_result_t) - 1U),
            (uint32_t)(sizeof(warp_prober_result_t) + 1U),
        };
        const char* labels_null[3] = {
            "null_opts_out_size_zero",
            "null_opts_out_size_minus_one",
            "null_opts_out_size_plus_one",
        };
        const char* labels_valid[3] = {
            "valid_opts_out_size_zero",
            "valid_opts_out_size_minus_one",
            "valid_opts_out_size_plus_one",
        };
        size_t i = 0;
        for (i = 0; i < 3U; ++i) {
            warp_prober_result_t bad_out;
            (void)memset(&bad_out, 0, sizeof(bad_out));
            bad_out.struct_size = bad_out_sizes[i];

            failures +=
                check_status(labels_null[i], warp_prober_run(NULL, &bad_out), WARP_ERR_STRUCT_SIZE);
            failures += check_status(labels_valid[i], warp_prober_run(&valid_opts, &bad_out),
                                     WARP_ERR_STRUCT_SIZE);
        }
    }

    /* 3. Invalid opts.struct_size (0, size - 1, size + 1) with valid out. */
    {
        const uint32_t bad_opts_sizes[3] = {
            0U,
            (uint32_t)(sizeof(warp_prober_options_t) - 1U),
            (uint32_t)(sizeof(warp_prober_options_t) + 1U),
        };
        const char* labels[3] = {
            "opts_size_zero",
            "opts_size_minus_one",
            "opts_size_plus_one",
        };
        size_t i = 0;
        for (i = 0; i < 3U; ++i) {
            warp_prober_options_t bad_opts = valid_opts;
            bad_opts.struct_size = bad_opts_sizes[i];

            failures += check_status(labels[i], warp_prober_run(&bad_opts, &valid_out),
                                     WARP_ERR_STRUCT_SIZE);
        }
    }

    /* 4. Unknown flag bits in opts.flags. */
    {
        warp_prober_options_t bad_flags = valid_opts;
        bad_flags.flags = (1U << 31U);
        failures += check_status("unknown_flag_bit_31", warp_prober_run(&bad_flags, &valid_out),
                                 WARP_ERR_INVALID_ARG);

        bad_flags.flags = WARP_PROBER_FLAG_SKIP_BENCHMARKS | (1U << 31U);
        failures += check_status("skip_plus_unknown_flag", warp_prober_run(&bad_flags, &valid_out),
                                 WARP_ERR_INVALID_ARG);
    }

    /* 5. Negative opts.device_index. */
    {
        warp_prober_options_t neg_dev = valid_opts;
        neg_dev.device_index = -1;
        failures += check_status("negative_device_index", warp_prober_run(&neg_dev, &valid_out),
                                 WARP_ERR_INVALID_ARG);
    }

    /* 6. Non-zero opts.reserved. */
    {
        warp_prober_options_t bad_reserved = valid_opts;
        bad_reserved.reserved = 1U;
        failures += check_status("nonzero_reserved", warp_prober_run(&bad_reserved, &valid_out),
                                 WARP_ERR_INVALID_ARG);
    }

    if (failures != 0) {
        (void)fprintf(stderr, "C99 ABI test failed with %d error(s)\n", failures);
        return 1;
    }
    return 0;
}
