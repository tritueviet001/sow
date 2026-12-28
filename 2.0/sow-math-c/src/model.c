/* Model construction.
 *
 * Parameter layout, initialisation formulas and the ternarised set are a port of
 * SowModel/SowTimeMix/SowChannelMix/apply_init_weight in
 * sow-math/sow_math_train.py. The one structural difference is storage: the six
 * ternarised matrices of each block are held as an int8 master (SowQW) instead of
 * fp32, so a 13B fits a 16 GB card. See README "Ngân sách bộ nhớ".
 */
#include "sow.h"
#include "kernels.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>

typedef struct { uint64_t s; } Rng;

static SowT mk2(SowDtype dt, int64_t rows, int64_t cols, const char *fmt, ...) {
    SowT t;
    memset(&t, 0, sizeof(t));
    t.dt = dt;
    t.ndim = 2;
    t.ne[0] = rows;
    t.ne[1] = cols;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(t.name, sizeof(t.name), fmt, ap);
    va_end(ap);
    sow_dev_alloc(&t);
    return t;
}

static SowT mk1(SowDtype dt, int64_t n, const char *fmt, ...) {
    SowT t;
    memset(&t, 0, sizeof(t));
    t.dt = dt;
    t.ndim = 1;
    t.ne[0] = n;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(t.name, sizeof(t.name), fmt, ap);
    va_end(ap);
    sow_dev_alloc(&t);
    return t;
}

static SowQW mkqw(int64_t rows, int64_t cols, const char *fmt, ...) {
    SowQW q;
    char base[48];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(base, sizeof(base), fmt, ap);
    va_end(ap);
    q.rows = rows;
    q.cols = cols;
    q.q = mk2(SOW_I8, rows, cols, "%s", base);
    q.scale = mk1(SOW_F32, rows, "%s.scale", base);
    return q;
}

static void freeqw(SowQW *q) {
    sow_dev_free(&q->q);
    sow_dev_free(&q->scale);
}

/* Upload a host fp32 vector into a fresh device F32 tensor. */
static SowT up1(int64_t n, const float *host, const char *fmt, ...) {
    char name[64];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(name, sizeof(name), fmt, ap);
    va_end(ap);
    SowT t = mk1(SOW_F32, n, "%s", name);
    sow_dev_upload(&t, host, (size_t)n * sizeof(float));
    return t;
}

/* Orthogonal-init a fresh device tensor of the given dtype, then hand it back. */
static SowT ortho_tensor(SowDtype dt, int64_t rows, int64_t cols, float gain,
                         uint64_t seed, const char *fmt, ...) {
    char name[64];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(name, sizeof(name), fmt, ap);
    va_end(ap);
    SowT t = mk2(dt, rows, cols, "%s", name);
    sow_orthogonal_fill(&t, gain, seed);
    return t;
}

static void make_qw_ortho(SowQW *qw, int64_t rows, int64_t cols, float gain,
                          uint64_t seed, const char *fmt, ...) {
    char base[64];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(base, sizeof(base), fmt, ap);
    va_end(ap);
    *qw = mkqw(rows, cols, "%s", base);
    SowT tmp = mk2(SOW_F32, rows, cols, "%s.tmp", base);
    sow_orthogonal_fill(&tmp, gain, seed);
    sow_quantize_rows_i8(&tmp, qw);
    sow_dev_free(&tmp);
}

static void make_qw_zero(SowQW *qw, int64_t rows, int64_t cols, const char *fmt, ...) {
    char base[64];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(base, sizeof(base), fmt, ap);
    va_end(ap);
    *qw = mkqw(rows, cols, "%s", base);
    sow_dev_zero(&qw->q);
    sow_const_fill(&qw->scale, 1.0f);
}

/* ------------------------------------------------------------- layer consts */

/* The deterministic per-layer vectors of SowTimeMix.__init__ / SowChannelMix.__init__.
 * These are pure functions of (layer_id, n_layer, C, head_size), so they are built
 * on the host and uploaded once. */
typedef struct {
    float *x_r, *x_w, *x_k, *x_v, *x_a, *x_g;
    float *w0, *a0, *v0;
    float *k_k, *k_a, *r_k;
    float *lnx_w;
} LayerConsts;

static LayerConsts build_layer_consts(int layer_id, const SowConfig *cfg) {
    int C = cfg->n_embd, N = cfg->head_size, L = cfg->n_layer;
    LayerConsts lc;
    memset(&lc, 0, sizeof(lc));
    double ratio_0_to_1 = (double)layer_id / (double)(L - 1);
    double ratio_1_to_almost0 = 1.0 - (double)layer_id / (double)L;
    int H = C / N;

    lc.x_r = (float *)malloc(sizeof(float) * C);
    lc.x_w = (float *)malloc(sizeof(float) * C);
    lc.x_k = (float *)malloc(sizeof(float) * C);
    lc.x_v = (float *)malloc(sizeof(float) * C);
    lc.x_a = (float *)malloc(sizeof(float) * C);
    lc.x_g = (float *)malloc(sizeof(float) * C);
    lc.w0  = (float *)malloc(sizeof(float) * C);
    lc.a0  = (float *)malloc(sizeof(float) * C);
    lc.v0  = (float *)malloc(sizeof(float) * C);
    lc.k_k = (float *)malloc(sizeof(float) * C);
    lc.k_a = (float *)malloc(sizeof(float) * C);
    lc.r_k = (float *)malloc(sizeof(float) * H * N);
    lc.lnx_w = (float *)malloc(sizeof(float) * C);

    for (int i = 0; i < C; i++) {
        double d = (double)i / C;
        lc.x_r[i] = (float)(1.0 - pow(d, 0.2 * ratio_1_to_almost0));
        lc.x_w[i] = (float)(1.0 - pow(d, 0.9 * ratio_1_to_almost0));
        lc.x_k[i] = (float)(1.0 - pow(d, 0.7 * ratio_1_to_almost0));
        lc.x_v[i] = (float)(1.0 - pow(d, 0.7 * ratio_1_to_almost0));
        lc.x_a[i] = (float)(1.0 - pow(d, 0.9 * ratio_1_to_almost0));
        lc.x_g[i] = (float)(1.0 - pow(d, 0.2 * ratio_1_to_almost0));
    }
    for (int i = 0; i < C; i++) {
        double linear = (double)i / (C - 1) - 0.5;
        double zz = ((i % N) - ((N - 1) / 2.0)) / ((N - 1) / 2.0);
        zz = zz * fabs(zz);
        double www = -6.0 + 6.0 * pow((double)i / (C - 1), 1.0 + pow(ratio_0_to_1, 0.3));
        lc.w0[i] = (float)(www + 0.5 + zz * 2.5);
        lc.a0[i] = (float)(-0.19 + zz * 0.3 + linear * 0.4);
        lc.v0[i] = (float)(0.73 - linear * 0.4);
        lc.k_k[i] = (float)(0.71 - linear * 0.1);
        lc.k_a[i] = 1.02f;
    }
    for (int i = 0; i < H * N; i++) lc.r_k[i] = -0.04f;
    double ls = (double)(1 + layer_id) / L;
    for (int i = 0; i < C; i++) lc.lnx_w[i] = (float)pow(ls, 0.7);
    return lc;
}

static void free_layer_consts(LayerConsts *lc) {
    free(lc->x_r); free(lc->x_w); free(lc->x_k); free(lc->x_v); free(lc->x_a); free(lc->x_g);
    free(lc->w0); free(lc->a0); free(lc->v0);
    free(lc->k_k); free(lc->k_a); free(lc->r_k); free(lc->lnx_w);
}

/* ---------------------------------------------------------------- model init */

void sow_model_init(SowModel *m, const SowConfig *cfg) {
    memset(m, 0, sizeof(*m));
    m->cfg = *cfg;
    int C = cfg->n_embd, V = cfg->vocab_size, L = cfg->n_layer;
    sow_lora_dims(C, &m->d_decay, &m->d_aaa, &m->d_mv, &m->d_gate);
    int d1 = m->d_decay, d2 = m->d_aaa, d3 = m->d_mv, d4 = m->d_gate;
    int64_t i8 = 0, f16 = 0, f32 = 0;
    sow_n_params_split(L, C, V, &i8, &f16, &f32);
    m->n_params_i8 = i8;
    m->n_params_f16 = f16;
    m->n_params_f32 = f32;
    m->n_params = sow_n_params(L, C, V);

    m->layers = (SowLayer *)calloc((size_t)L, sizeof(SowLayer));
    if (!m->layers) sow_die("out of host memory for %d layers", L);

    float zeros_C[1] = {0.0f};
    (void)zeros_C;

    for (int i = 0; i < L; i++) {
        SowLayer *ly = &m->layers[i];
        LayerConsts lc = build_layer_consts(i, cfg);
        ly->s.x_r = up1(C, lc.x_r, "blocks.%d.att.x_r", i);
        ly->s.x_w = up1(C, lc.x_w, "blocks.%d.att.x_w", i);
        ly->s.x_k = up1(C, lc.x_k, "blocks.%d.att.x_k", i);
        ly->s.x_v = up1(C, lc.x_v, "blocks.%d.att.x_v", i);
        ly->s.x_a = up1(C, lc.x_a, "blocks.%d.att.x_a", i);
        ly->s.x_g = up1(C, lc.x_g, "blocks.%d.att.x_g", i);
        ly->s.w0 = up1(C, lc.w0, "blocks.%d.att.w0", i);
        ly->s.a0 = up1(C, lc.a0, "blocks.%d.att.a0", i);
        ly->s.v0 = up1(C, lc.v0, "blocks.%d.att.v0", i);
        ly->s.k_k = up1(C, lc.k_k, "blocks.%d.att.k_k", i);
        ly->s.k_a = up1(C, lc.k_a, "blocks.%d.att.k_a", i);
        ly->s.r_k = up1((int64_t)(C / cfg->head_size) * cfg->head_size, lc.r_k, "blocks.%d.att.r_k", i);
        ly->s.lnx_w = up1(C, lc.lnx_w, "blocks.%d.att.ln_x.weight", i);
        free_layer_consts(&lc);

        /* LoRA w1/a1/v1/g1 are zero -- the reference's deliberate "start from no LoRA"
         * trick. w2/a2/v2/g2 are orthogonal(0.1) and only start mattering once the
         * corresponding *1 matrix has moved away from zero. */
        ly->s.w1 = mk2(SOW_F32, C, d1, "blocks.%d.att.w1", i);
        ly->s.a1 = mk2(SOW_F32, C, d2, "blocks.%d.att.a1", i);
        ly->s.v1 = mk2(SOW_F32, C, d3, "blocks.%d.att.v1", i);
        ly->s.g1 = mk2(SOW_F32, C, d4, "blocks.%d.att.g1", i);
        sow_dev_zero(&ly->s.w1);
        sow_dev_zero(&ly->s.a1);
        sow_dev_zero(&ly->s.v1);
        sow_dev_zero(&ly->s.g1);
        ly->s.w2 = ortho_tensor(SOW_F32, d1, C, 0.1f, sow_rng_seed(cfg->seed, 1000 + i * 13 + 1), "blocks.%d.att.w2", i);
        ly->s.a2 = ortho_tensor(SOW_F32, d2, C, 0.1f, sow_rng_seed(cfg->seed, 1000 + i * 13 + 2), "blocks.%d.att.a2", i);
        ly->s.v2 = ortho_tensor(SOW_F32, d3, C, 0.1f, sow_rng_seed(cfg->seed, 1000 + i * 13 + 3), "blocks.%d.att.v2", i);
        ly->s.g2 = ortho_tensor(SOW_F32, d4, C, 0.1f, sow_rng_seed(cfg->seed, 1000 + i * 13 + 4), "blocks.%d.att.g2", i);

        /* LayerNorm params: weight 1, bias 0 (torch default). ln0 exists only on layer 0
         * but is allocated everywhere to keep SowLayer a flat struct; the forward pass
         * gates on layer_id. */
        ly->s.ln1_w = mk1(SOW_F32, C, "blocks.%d.ln1.weight", i);
        ly->s.ln1_b = mk1(SOW_F32, C, "blocks.%d.ln1.bias", i);
        ly->s.ln2_w = mk1(SOW_F32, C, "blocks.%d.ln2.weight", i);
        ly->s.ln2_b = mk1(SOW_F32, C, "blocks.%d.ln2.bias", i);
        ly->s.lnx_b = mk1(SOW_F32, C, "blocks.%d.att.ln_x.bias", i);
        ly->s.ln0_w = mk1(SOW_F32, C, "blocks.%d.ln0.weight", i);
        ly->s.ln0_b = mk1(SOW_F32, C, "blocks.%d.ln0.bias", i);
        sow_const_fill(&ly->s.ln1_w, 1.0f);
        sow_const_fill(&ly->s.ln2_w, 1.0f);
        sow_const_fill(&ly->s.ln0_w, 1.0f);
        sow_dev_zero(&ly->s.ln1_b);
        sow_dev_zero(&ly->s.ln2_b);
        sow_dev_zero(&ly->s.lnx_b);
        sow_dev_zero(&ly->s.ln0_b);

        /* SowChannelMix.x_k = 1 - (i/n_embd)^(ratio_1_to_almost0^4) */
        {
            float *xk = (float *)malloc(sizeof(float) * C);
            double r = 1.0 - (double)i / L;
            for (int t = 0; t < C; t++) xk[t] = (float)(1.0 - pow((double)t / C, pow(r, 4.0)));
            ly->s.ffn_xk = up1(C, xk, "blocks.%d.ffn.x_k", i);
            free(xk);
        }

        /* --- the six ternarised matrices, apply_init_weight() rules --- */
        make_qw_ortho(&ly->w.r, C, C, 1.0f, sow_rng_seed(cfg->seed, 2000 + i * 13 + 1), "blocks.%d.att.receptance.weight", i);
        make_qw_ortho(&ly->w.k, C, C, 0.1f, sow_rng_seed(cfg->seed, 2000 + i * 13 + 2), "blocks.%d.att.key.weight", i);
        make_qw_ortho(&ly->w.v, C, C, 1.0f, sow_rng_seed(cfg->seed, 2000 + i * 13 + 3), "blocks.%d.att.value.weight", i);
        make_qw_zero(&ly->w.o, C, C, "blocks.%d.att.output.weight", i);
        make_qw_ortho(&ly->w.ffn_k, 4 * C, C, 1.0f, sow_rng_seed(cfg->seed, 2000 + i * 13 + 5), "blocks.%d.ffn.key.weight", i);
        make_qw_zero(&ly->w.ffn_v, C, 4 * C, "blocks.%d.ffn.value.weight", i);

        if ((i + 1) % 4 == 0 || i == L - 1)
            printf("[init] layer %d/%d done (%.1f GB resident so far)\n", i + 1, L,
                   sow_dev_used_gb());
    }

    /* --- vocab side --- */
    {
        SowT e = mk2(SOW_F16, V, C, "emb.weight");
        sow_uniform_fill(&e, -1e-4f, 1e-4f, sow_rng_seed(cfg->seed, 7));
        m->emb = e;
        float gain = (V > C) ? (float)(0.5 * sqrt((double)V / (double)C)) : 0.5f;
        m->head = ortho_tensor(SOW_F16, V, C, gain, sow_rng_seed(cfg->seed, 9), "head.weight");
    }
    m->ln_out_w = mk1(SOW_F32, C, "ln_out.weight");
    m->ln_out_b = mk1(SOW_F32, C, "ln_out.bias");
    sow_const_fill(&m->ln_out_w, 1.0f);
    sow_dev_zero(&m->ln_out_b);
}

void sow_model_free(SowModel *m) {
    if (!m->layers) return;
    for (int i = 0; i < m->cfg.n_layer; i++) {
        SowLayer *ly = &m->layers[i];
        SowT *small[] = {&ly->s.x_r, &ly->s.x_w, &ly->s.x_k, &ly->s.x_v, &ly->s.x_a, &ly->s.x_g,
                         &ly->s.w0, &ly->s.w1, &ly->s.w2, &ly->s.a0, &ly->s.a1, &ly->s.a2,
                         &ly->s.v0, &ly->s.v1, &ly->s.v2, &ly->s.g1, &ly->s.g2,
                         &ly->s.k_k, &ly->s.k_a, &ly->s.r_k,
                         &ly->s.ln0_w, &ly->s.ln0_b, &ly->s.ln1_w, &ly->s.ln1_b,
                         &ly->s.ln2_w, &ly->s.ln2_b, &ly->s.lnx_w, &ly->s.lnx_b,
                         &ly->s.ffn_xk};
        for (size_t k = 0; k < sizeof(small) / sizeof(small[0]); k++) sow_dev_free(small[k]);
        freeqw(&ly->w.r); freeqw(&ly->w.k); freeqw(&ly->w.v);
        freeqw(&ly->w.o); freeqw(&ly->w.ffn_k); freeqw(&ly->w.ffn_v);
    }
    free(m->layers);
    m->layers = NULL;
    sow_dev_free(&m->emb);
    sow_dev_free(&m->head);
    sow_dev_free(&m->ln_out_w);
    sow_dev_free(&m->ln_out_b);
}

void sow_model_ternary_stats(SowModel *m) {
    /* Gotcha #3 of the reference: a silenced quantiser trains as if full
     * precision and shows up as ~0% zero codes. A healthy b1.58 backbone sits
     * near 1/3 each. */
    int L = m->cfg.n_layer;
    int probes[3] = {0, L / 2, L - 1};
    printf("[ternary] backbone code distribution (expect ~33/33/33, ~0%% zero = dead quantiser)\n");
    for (int p = 0; p < 3; p++) {
        int i = probes[p];
        printf("[ternary]   blocks.%d.att.key   ", i);
        sow_ternary_stats(&m->layers[i].w.k);
        printf("[ternary]   blocks.%d.att.value ", i);
        sow_ternary_stats(&m->layers[i].w.v);
    }
}
