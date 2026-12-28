/* sow_math_c — entry point.
 *
 * Modes: plan | init | selftest | smoke | train | bench | eval
 * `plan` deliberately touches no CUDA call so it runs on a machine with no GPU.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sow.h"
#include "kernels.h"

static void print_banner(void) {
    printf("sow-math-c — C/CUDA trainer for the sow-math RWKV-7 arithmetic model\n");
}

int main(int argc, char **argv) {
    SowConfig cfg;
    sow_config_parse_cli(&cfg, argc, argv);

    if (cfg.mode == SOW_MODE_PLAN) {
        print_banner();
        sow_config_print(&cfg);
        long long tokens = ADD8M_EPOCH_TOKENS;
        int64_t fsz = sow_file_size(cfg.data_file);
        if (fsz > 0) { tokens = fsz / 2; printf("[plan] token count read from %s: %lld\n", cfg.data_file, tokens); }
        sow_print_plan(&cfg, tokens);
        return 0;
    }

    if (cfg.mode == SOW_MODE_SELFTEST) {
        print_banner();
        return sow_cmd_selftest();
    }

    /* everything below needs a device */
    sow_dev_init(0);
    switch (cfg.mode) {
    case SOW_MODE_INIT: {
        SowModel m;
        sow_model_init(&m, &cfg);
        printf("[model] %lld params | backbone int8 %.3f GB | device live %.3f GB peak %.3f GB\n",
               (long long)m.n_params, (double)m.n_params_i8 / 1e9,
               sow_dev_used_gb(), sow_dev_peak_gb());
        if (cfg.bitnet) sow_model_ternary_stats(&m);
        sow_model_free(&m);
        return 0;
    }
    case SOW_MODE_SMOKE:
    case SOW_MODE_TRAIN:
        return sow_cmd_forward_smoke(&cfg);
    default:
        sow_die("mode '%s' is not wired up yet (plan|init|selftest|smoke|train)", cfg.mode_str);
    }
    return 0;
}
