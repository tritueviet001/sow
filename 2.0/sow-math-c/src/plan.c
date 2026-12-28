/* Parameter count + VRAM budget planner.
 *
 * The parameter formula is a verbatim port of sow_math_train.py::n_params() /
 * lora_dims(), so `--plan` can be checked against the PyTorch planner on the
 * same shape. The VRAM model is NOT the PyTorch one: the PyTorch planner is a
 * least-squares fit of real P100 steps with `bpp * params` for the optimiser,
 * which does not describe this trainer at all (the master is int8, the optimiser
 * state is factored to ~0, and the gradient is never stored). What follows is a
 * shape-aware budget with named, explained terms — and `--bench` is what
 * actually confirms it on the card.
 */
#include "sow.h"
#include <math.h>
#include <string.h>

/* One fixed cost per process: CUDA context, cuBLASLt/cuBLAS workspaces and the
 * small per-layer scratch buffers. The repo measured 1.74GB for the PyTorch
 * trainer, but that number deliberately included the full fp32 AdamW state and
 * a 512MB CE logit chunk, both of which are modelled separately here. */
#define PLAN_MISC_GB 0.50

void sow_lora_dims(int n_embd, int *d_decay, int *d_aaa, int *d_mv, int *d_gate) {
    int root = (int)lround(sqrt((double)n_embd));
    int b[4];
    const double coef[4] = {2.5, 2.5, 1.7, 5.0};
    for (int i = 0; i < 4; i++) {
        double v = coef[i] * sqrt((double)n_embd);
        int k = (int)lround(v / 32.0);
        b[i] = k * 32;
        if (b[i] < 32) b[i] = 32;
    }
    (void)root;
    *d_decay = b[0]; *d_aaa = b[1]; *d_mv = b[2]; *d_gate = b[3];
}

int64_t sow_n_params(int n_layer, int n_embd, int vocab_size) {
    int64_t d1, d2, d3, d4;
    int a, b, c, d;
    sow_lora_dims(n_embd, &a, &b, &c, &d);
    d1 = a; d2 = b; d3 = c; d4 = d;
    int64_t C = n_embd, V = vocab_size, L = n_layer;
    int64_t per_layer = 12 * C * C + 19 * C + 2 * C * (d1 + d2 + d3 + d4);
    return L * per_layer + 2 * V * C + 4 * C;
}

void sow_n_params_split(int n_layer, int n_embd, int vocab_size,
                        int64_t *p_i8, int64_t *p_f16, int64_t *p_f32) {
    int a, b, c, d;
    sow_lora_dims(n_embd, &a, &b, &c, &d);
    int64_t C = n_embd, V = vocab_size, L = n_layer;
    /* The 6 ternarised backbone matrices keep an int8 master (1 B/param). */
    if (p_i8) *p_i8 = L * 12 * C * C;
    /* emb + head stay fp16: at int8 they would carry only ~6 effective bits
     * (orthogonal init scales rows to ~1/sqrt(C)), which is exactly the part of
     * the model that has to resolve digit tokens. */
    if (p_f16) *p_f16 = 2 * V * C;
    /* LoRA pairs plus the x_*, w0/a0/v0, k_* and norm vectors: fp32, 2.6% of the model. */
    if (p_f32) *p_f32 = L * (19 * C + 2 * C * (a + b + c + d)) + 4 * C;
}

double sow_resident_gb(int n_layer, int n_embd, int vocab_size, int vocab_bytes) {
    int64_t i8 = 0, f16 = 0, f32 = 0;
    sow_n_params_split(n_layer, n_embd, vocab_size, &i8, &f16, &f32);
    double bytes = (double)i8 * 1.0 + (double)f16 * (double)(vocab_bytes ? vocab_bytes : 2) + (double)f32 * 4.0;
    return bytes / 1e9;
}

/* With grad_cp on, only one fp16 hidden state per layer has to survive the
 * forward (B*T*C*2 bytes). clip_passes=2 stores dY on top of that so the second
 * backward does not have to recompute it. */
double sow_act_gb(int n_layer, int n_embd, int ctx_len, int micro_bsz) {
    double stash = (double)n_layer * micro_bsz * ctx_len * n_embd * 2.0 / 1e9;
    return stash * ((g_cfg.clip_passes >= 2) ? 2.0 : 1.0);
}

double sow_predict_peak_gb(int n_layer, int n_embd, int vocab_size, int ctx_len,
                           int micro_bsz, int vocab_bytes) {
    double resident = sow_resident_gb(n_layer, n_embd, vocab_size, vocab_bytes);
    double stash    = sow_act_gb(n_layer, n_embd, ctx_len, micro_bsz);
    /* chunked CE keeps logits + dlogits at ce_chunk x vocab x 4B each */
    double ce       = 2.0 * (double)g_cfg.ce_chunk * vocab_size * 4.0 / 1e9;
    /* the biggest single layer gradient that must exist at once, fp16. The head
     * is [V,C] but it is updated per CE chunk, so it never materialises whole. */
    double dw       = (double)4 * n_embd * n_embd * 2.0 / 1e9;
    return resident + stash + ce + dw + PLAN_MISC_GB;
}

int sow_largest_layer(int n_embd, int vocab_size, int ctx_len, int micro_bsz, double budget_gb) {
    int n_layer = 1;
    while (sow_predict_peak_gb(n_layer + 1, n_embd, vocab_size, ctx_len, micro_bsz, 2) <= budget_gb)
        n_layer++;
    return n_layer;
}

void sow_print_plan(const SowConfig *cfg, long long tokens) {
    double budget = cfg->vram_budget_gb;
    int64_t p = sow_n_params(cfg->n_layer, cfg->n_embd, cfg->vocab_size);
    double resident = sow_resident_gb(cfg->n_layer, cfg->n_embd, cfg->vocab_size, cfg->vocab_bytes);
    double peak = sow_predict_peak_gb(cfg->n_layer, cfg->n_embd, cfg->vocab_size,
                                      cfg->ctx_len, cfg->micro_bsz, cfg->vocab_bytes);

    printf("[plan] budget %.2fGB | ctx %d | micro_bsz %d | vocab %d | grad_cp %d | clip_passes %d\n",
           budget, cfg->ctx_len, cfg->micro_bsz, cfg->vocab_size, cfg->grad_cp, cfg->clip_passes);
    printf("[plan] tokens/step %d | epoch tokens %lld | bitnet %d | gemm_int8 %d\n",
           cfg->ctx_len * cfg->micro_bsz, tokens, cfg->bitnet, cfg->gemm_int8);

    int64_t i8 = 0, f16 = 0, f32 = 0;
    sow_n_params_split(cfg->n_layer, cfg->n_embd, cfg->vocab_size, &i8, &f16, &f32);
    printf("[plan] params %lld (%.2fB) = int8 %lld (%.2fGB) + fp16 %lld (%.2fGB) + fp32 %lld (%.2fGB)\n",
           (long long)p, p / 1e9,
           (long long)i8, i8 / 1e9,
           (long long)f16, f16 * cfg->vocab_bytes / 1e9,
           (long long)f32, f32 * 4.0 / 1e9);

    printf("[plan] resident %.2fGB = weights | stash %.2fGB + ce %.2fGB + dW %.2fGB + misc %.2fGB\n",
           resident, sow_act_gb(cfg->n_layer, cfg->n_embd, cfg->ctx_len, cfg->micro_bsz),
           2.0 * cfg->ce_chunk * cfg->vocab_size * 4.0 / 1e9,
           4.0 * cfg->n_embd * cfg->n_embd * 2.0 / 1e9, (double)PLAN_MISC_GB);
    printf("[plan] predicted peak %.2fGB (%.2f GiB) vs budget %.2fGB -> %s | slack %.2fGiB\n",
           peak, peak / 1.073741824, budget, peak <= budget ? "OK" : "OVER",
           (budget - peak) / 1.073741824);

    printf("[plan] --- alternative depths at D%d, V%d, ctx %d, bsz %d ---\n",
           cfg->n_embd, cfg->vocab_size, cfg->ctx_len, cfg->micro_bsz);
    printf("[plan] %6s %12s %9s %9s %8s\n", "n_layer", "params", "resident", "peak", "fit");
    for (int L = cfg->n_layer - 4; L <= cfg->n_layer + 8; L += 2) {
        if (L < 2) continue;
        int64_t pp = sow_n_params(L, cfg->n_embd, cfg->vocab_size);
        double res = sow_resident_gb(L, cfg->n_embd, cfg->vocab_size, cfg->vocab_bytes);
        double pk = sow_predict_peak_gb(L, cfg->n_embd, cfg->vocab_size,
                                        cfg->ctx_len, cfg->micro_bsz, cfg->vocab_bytes);
        printf("[plan] %6d %11.2fB %8.2fG %8.2fG %8s%s\n", L, pp / 1e9, res, pk,
               pk <= budget ? "OK" : "NO", L == cfg->n_layer ? "   <- default" : "");
    }
    printf("[plan] predictions only -- confirm with mode=bench on the real card\n");
}
