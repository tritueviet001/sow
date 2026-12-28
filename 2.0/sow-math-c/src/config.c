/* Config: defaults + a key=value CLI. The Kaggle kernel builds the argv from its
 * own CFG block (scripts/push_kernel.py rewrites that), so everything the
 * trainer needs must be settable here. */
#include "sow.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

SowConfig g_cfg;

/* Sizes scaled to the 13B target. lr_init is NOT the reference's 6e-4: EXPERIMENTS.md E6 measured
 * divergence at 6e-4 on a 1.32B model with Adafactor, and this one is 10x bigger, so the default
 * starts an order of magnitude lower. mode defaults to plan so a bare invocation never touches a
 * GPU by accident. */
void sow_config_defaults(SowConfig *c) {
    memset(c, 0, sizeof(*c));
    c->n_layer = 38;
    c->n_embd = 5120;
    c->vocab_size = 65536;
    c->head_size = 64;
    c->ctx_len = 512;

    snprintf(c->data_file, sizeof(c->data_file), "%s", "");
    snprintf(c->cases_file, sizeof(c->cases_file), "%s", "");
    snprintf(c->gen_file, sizeof(c->gen_file), "%s", "");
    snprintf(c->gradcheck_file, sizeof(c->gradcheck_file), "%s", "");

    c->lr_init = 1e-4f;
    c->lr_final = 1e-5f;
    c->warmup_steps = 200;
    c->weight_decay = 0.1f;
    c->grad_clip = 1.0f;
    c->adafactor_decay = -0.8f;
    c->adafactor_eps = 1e-30f;
    c->adafactor_clip = 1.0f;
    c->stochastic_round = 1;
    c->exit_tokens = 0;
    c->clip_passes = 1;

    c->micro_bsz = 1;
    c->grad_cp = 1;
    c->time_budget_min = 500.0f;
    c->ckpt_every_min = 30;
    c->keep_prev = 0;
    c->ce_chunk = 128;
    c->seed = 42;
    snprintf(c->out_dir, sizeof(c->out_dir), "%s", "");
    snprintf(c->resume, sizeof(c->resume), "%s", "none");

    c->bitnet = 1;
    c->gemm_int8 = 0;
    c->vocab_bytes = 2;

    c->mode = SOW_MODE_PLAN;
    snprintf(c->mode_str, sizeof(c->mode_str), "%s", "plan");
    c->smoke_steps = 200;
    c->bench_steps = 20;
    snprintf(c->bench_ctx, sizeof(c->bench_ctx), "%s", "256,512");
    snprintf(c->bench_bsz, sizeof(c->bench_bsz), "%s", "1,2");
    c->vram_budget_gb = 16.0f;
}

static SowMode mode_from_str(const char *s) {
    if (!strcmp(s, "plan")) return SOW_MODE_PLAN;
    if (!strcmp(s, "init")) return SOW_MODE_INIT;
    if (!strcmp(s, "bench")) return SOW_MODE_BENCH;
    if (!strcmp(s, "smoke")) return SOW_MODE_SMOKE;
    if (!strcmp(s, "train")) return SOW_MODE_TRAIN;
    if (!strcmp(s, "eval")) return SOW_MODE_EVAL;
    if (!strcmp(s, "gradcheck")) return SOW_MODE_GRADCHECK;
    if (!strcmp(s, "selftest")) return SOW_MODE_SELFTEST;
    sow_die("unknown mode '%s' (plan|init|bench|smoke|train|eval|gradcheck|selftest)", s);
    return SOW_MODE_PLAN;
}

typedef enum { T_INT, T_FLT, T_STR, T_BOOL } VType;

typedef struct { const char *name; VType ty; void *ptr; } KeyDef;

static void set_key(const char *k, const char *v) {
    KeyDef keys[] = {
        {"n_layer", T_INT, &g_cfg.n_layer},
        {"n_embd", T_INT, &g_cfg.n_embd},
        {"vocab_size", T_INT, &g_cfg.vocab_size},
        {"head_size", T_INT, &g_cfg.head_size},
        {"ctx_len", T_INT, &g_cfg.ctx_len},
        {"micro_bsz", T_INT, &g_cfg.micro_bsz},
        {"grad_cp", T_BOOL, &g_cfg.grad_cp},
        {"warmup_steps", T_INT, &g_cfg.warmup_steps},
        {"grad_clip", T_FLT, &g_cfg.grad_clip},
        {"weight_decay", T_FLT, &g_cfg.weight_decay},
        {"lr_init", T_FLT, &g_cfg.lr_init},
        {"lr_final", T_FLT, &g_cfg.lr_final},
        {"adafactor_decay", T_FLT, &g_cfg.adafactor_decay},
        {"adafactor_eps", T_FLT, &g_cfg.adafactor_eps},
        {"adafactor_clip", T_FLT, &g_cfg.adafactor_clip},
        {"stochastic_round", T_BOOL, &g_cfg.stochastic_round},
        {"clip_passes", T_INT, &g_cfg.clip_passes},
        {"exit_tokens", T_INT, &g_cfg.exit_tokens},
        {"time_budget_min", T_FLT, &g_cfg.time_budget_min},
        {"ckpt_every_min", T_INT, &g_cfg.ckpt_every_min},
        {"keep_prev", T_BOOL, &g_cfg.keep_prev},
        {"ce_chunk", T_INT, &g_cfg.ce_chunk},
        {"seed", T_INT, &g_cfg.seed},
        {"bitnet", T_BOOL, &g_cfg.bitnet},
        {"gemm_int8", T_BOOL, &g_cfg.gemm_int8},
        {"vocab_bytes", T_INT, &g_cfg.vocab_bytes},
        {"smoke_steps", T_INT, &g_cfg.smoke_steps},
        {"bench_steps", T_INT, &g_cfg.bench_steps},
        {"vram_budget_gb", T_FLT, &g_cfg.vram_budget_gb},
        {"data_file", T_STR, g_cfg.data_file},
        {"cases_file", T_STR, g_cfg.cases_file},
        {"gen_file", T_STR, g_cfg.gen_file},
        {"out_dir", T_STR, g_cfg.out_dir},
        {"resume", T_STR, g_cfg.resume},
        {"bench_ctx", T_STR, g_cfg.bench_ctx},
        {"bench_bsz", T_STR, g_cfg.bench_bsz},
        {"gradcheck_file", T_STR, g_cfg.gradcheck_file},
        {NULL, T_INT, NULL},
    };
    for (KeyDef *d = keys; d->name; d++) {
        if (strcmp(d->name, k)) continue;
        switch (d->ty) {
        case T_INT:  *(int *)d->ptr = (int)strtol(v, NULL, 10); return;
        case T_FLT:  *(float *)d->ptr = strtof(v, NULL); return;
        case T_BOOL: *(int *)d->ptr = (v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y'); return;
        case T_STR:  snprintf((char *)d->ptr, 1024, "%s", v); return;
        }
    }
    if (!strcmp(k, "mode")) {
        snprintf(g_cfg.mode_str, sizeof(g_cfg.mode_str), "%s", v);
        g_cfg.mode = mode_from_str(v);
        return;
    }
    sow_die("unknown config key '%s' (value '%s')", k, v);
}

void sow_config_parse_cli(SowConfig *c, int argc, char **argv) {
    sow_config_defaults(c);
    g_cfg = *c;   /* the setters write through the global */
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (a[0] != '-' || a[1] != '-') sow_die("unexpected argument '%s'", a);
        a += 2;
        char key[128];
        const char *val;
        const char *eq = strchr(a, '=');
        if (eq) {
            size_t n = (size_t)(eq - a);
            if (n >= sizeof(key)) n = sizeof(key) - 1;
            memcpy(key, a, n); key[n] = 0;
            val = eq + 1;
        } else {
            snprintf(key, sizeof(key), "%s", a);
            if (i + 1 >= argc) {
                /* bare "--flag" means True, which is how the Kaggle kernel emits booleans */
                set_key(key, "True");
                continue;
            }
            val = argv[++i];
        }
        if (!strcmp(key, "help") || !strcmp(key, "h")) {
            printf("sow_math_c --mode plan|init|bench|smoke|train|eval|gradcheck [--key value ...]\n"
                   "  quick check:  --mode plan --n_layer 38 --n_embd 5120\n"
                   "  smoke:        --mode smoke --smoke_steps 200 --data_file <math_add8m.bin>\n");
            exit(0);
        }
        set_key(key, val);
    }
    *c = g_cfg;
}

void sow_config_print(const SowConfig *c) {
    printf("[cfg] mode=%s L%d D%d V%d head%d ctx%d bsz%d grad_cp=%d bitnet=%d gemm_int8=%d "
           "vocab_bytes=%d\n",
           c->mode_str, c->n_layer, c->n_embd, c->vocab_size, c->head_size, c->ctx_len,
           c->micro_bsz, c->grad_cp, c->bitnet, c->gemm_int8, c->vocab_bytes);
    printf("[cfg] lr %.3g->%.3g warmup %d wd %.3g clip %.3g | adafactor decay %.3g eps %.3g "
           "clip %.3g clip_passes=%d stoch_round=%d\n",
           c->lr_init, c->lr_final, c->warmup_steps, c->weight_decay, c->grad_clip,
           c->adafactor_decay, c->adafactor_eps, c->adafactor_clip, c->clip_passes,
           c->stochastic_round);
    printf("[cfg] data '%s' out '%s' resume '%s' exit_tokens %lld seed %d ce_chunk %d\n",
           c->data_file, c->out_dir, c->resume, c->exit_tokens, c->seed, c->ce_chunk);
}
