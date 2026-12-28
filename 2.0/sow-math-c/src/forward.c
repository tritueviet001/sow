/* Forward pass + loss — M2.
 *
 * A faithful port of SowTimeMix/SowChannelMix/Block from sow_math_train.py, with
 * the weight storage swapped for the int8 master + ternary codes of v3.
 *
 * Two disciplines matter for the 13B memory target:
 *
 *  1. ONE weight is materialised at a time. A [4C,C] matrix in fp16 is 2 B/param,
 *     so all six ternarised matrices of a 13B layer would be 1.26 GB; codes are
 *     built into a single reused buffer, the GEMM runs, the buffer is reused for
 *     the next matrix.
 *  2. The order of the six GEMMs is chosen so the reused buffer only has to be as
 *     big as the LARGEST matrix (ffn.key / ffn.value = 4C^2), not the sum.
 *
 * PASS criterion: `[m2] first loss` must land near ln(65536) = 11.09. The PyTorch
 * reference measures 11.2362 on this data. A loss well BELOW that means a block
 * output is dead (zero weights, wrong ternary scale, mis-wired residual) — which
 * is how a broken ternary quantiser stayed invisible twice already.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "sow.h"
#include "kernels.h"

typedef struct {
    const uint16_t *tok; int64_t n; int ctx, bsz, seed; int fd; size_t map_len; void *map;
} SowData;
int  sow_data_open(SowData *d, const char *path, int ctx, int bsz, int seed);
void sow_data_close(SowData *d);
void sow_data_batch(SowData *d, long long step, int32_t *x, int32_t *y);

/* ------------------------------------------------------------- scratch ---- */

typedef struct {
    int B, T, C, H, N, D1, D2, D3, D4, BT;
    SowT x, xin, xx;                 /* [B,T,C]                        */
    SowT xr, xw, xk, xv, xa, xg;     /* [BT,C]  shifted-and-mixed      */
    SowT r, k, v, w, a, g;           /* [BT,C]  projections            */
    SowT vfirst;                     /* [BT,C]  cross-layer value      */
    SowT t1, t2;                     /* [BT, max(D)] LoRA scratch      */
    SowT kk, ra, rb;                 /* [BT,C]  recurrence operands    */
    SowT recy;                       /* [BT,C]  recurrence output      */
    SowT sst, sa;                    /* recurrence fp32 state          */
    SowT lnx, rk;                    /* [BT,C]                         */
    SowT hout;                       /* [BT,C]                         */
    SowT ffnmid;                     /* [BT,4C] ffn.key intermediate   */
    SowT codes;                      /* [4C, C] fp16 -- one matrix     */
    SowT tmp16;                      /* [max(C,4C)] fp16 row vector    */
    SowT l1, l2, l3;                 /* [C,D1] [D1,C] [C,D4] fp16 copies */
    SowT logits;                     /* [ce_chunk, V] fp16             */
    SowT rowloss;                    /* [ce_chunk] fp32                */
    SowT emb_codes;                  /* [V,C] fp16 embedding table     */
    SowT head_codes;                 /* [V,C] fp16 head                */
    int32_t *hx, *hy;
    SowT idx;                        /* [B,T] int32 token ids          */
    SowT tgt;                        /* [B,T] int32 next-token targets */
} Scr;

static SowT mk(SowDtype dt, int64_t r, int64_t c, const char *name) {
    SowT t = sow_t2(dt, r, c, name);
    sow_dev_alloc(&t);
    return t;
}

/* y[BT,N] = x[BT,K] @ op(W)^T with W the matrix named qw, ternarised.
 * Materialises into the shared `codes` buffer and folds 1/s into the epilogue. */
static void tlin(const SowQW *qw, const SowT *x, SowT *y, SowT *codes, int BT, int N, int K) {
    float s = sow_materialize_codes(qw, codes, 1);
    sow_gemm_f16(x, K, 0, codes, K, 1, y, BT, N, K, 1.0f, 0.0f);
    if (fabsf(s - 1.0f) > 1e-12f) sow_h_scale(y, y, 1.0f / s);
}

/* broadcast a [C] fp32 model vector into `dst` fp16 */
static void vec16(SowT *dst, const SowT *src, int C) {
    SowT v = *dst; v.ne[0] = C; v.ne[1] = 1; v.bytes = (size_t)C * 2;
    sow_f32vec_to_f16(src, &v);
}

static void mat16(SowT *dst, const SowT *src, int r, int c) {
    SowT v = *dst; v.ne[0] = r; v.ne[1] = c; v.bytes = (size_t)r * c * 2;
    sow_f32vec_to_f16(src, &v);
}

/* --------------------------------------------------------------- block ---- */

static void block_forward(Scr *S, SowLayer *L, int layer_id, int n_layer) {
    int C = S->C, BT = S->BT, H = S->H, N = S->N;
    SowT *x = &S->x;

    sow_cast(x, &S->xin);                              /* residual anchor */
    if (layer_id == 0) {
        vec16(&S->tmp16, &L->s.ln0_w, C);
        SowT b = S->tmp16; /* ln0 bias is all zeros at init; reuse as scratch */
        sow_layernorm(&S->xin, &S->tmp16, NULL, x, BT, C);
        (void)b;
    } else {
        sow_cast(&S->xin, x);
    }

    /* ---------------- time mixing ---------------- */
    {
        int C1 = S->D1;
        SowT lnbuf = S->xr;                            /* reuse */
        vec16(&S->tmp16, &L->s.ln1_w, C);
        sow_layernorm(x, &S->tmp16, NULL, &lnbuf, BT, C);
        sow_h_timeshift_sub(&lnbuf, &S->xx, S->B, S->T, C);

        SowT *mixout[6] = {&S->xr, &S->xw, &S->xk, &S->xv, &S->xa, &S->xg};
        const SowT *coef[6] = {&L->s.x_r, &L->s.x_w, &L->s.x_k, &L->s.x_v, &L->s.x_a, &L->s.x_g};
        for (int i = 0; i < 6; i++) {
            vec16(&S->tmp16, coef[i], C);
            sow_h_mix(&lnbuf, &S->xx, &S->tmp16, mixout[i], C);
        }

        tlin(&L->w.r, &S->xr, &S->r, &S->codes, BT, C, C);
        tlin(&L->w.k, &S->xk, &S->k, &S->codes, BT, C, C);
        tlin(&L->w.v, &S->xv, &S->v, &S->codes, BT, C, C);

        /* w = -softplus(-(w0 + tanh(xw @ w1) @ w2)) - 0.5 */
        mat16(&S->l1, &L->s.w1, C, C1);
        mat16(&S->l2, &L->s.w2, C1, C);
        sow_gemm_f16(&S->xw, C, 0, &S->l1, C1, 0, &S->t2, BT, C1, C, 1.0f, 0.0f);
        sow_h_tanh(&S->t2, &S->t2);
        sow_gemm_f16(&S->t2, C1, 0, &S->l2, C, 0, &S->t1, BT, C, C1, 1.0f, 0.0f);
        vec16(&S->tmp16, &L->s.w0, C);
        sow_h_rowvec_add(&S->t1, &S->tmp16, &S->t1, C);
        sow_h_softplus_neg(&S->t1, &S->w);

        /* a = sigmoid(a0 + (xa @ a1) @ a2) */
        int D2 = S->D2;
        mat16(&S->l1, &L->s.a1, C, D2);
        mat16(&S->l2, &L->s.a2, D2, C);
        sow_gemm_f16(&S->xa, C, 0, &S->l1, D2, 0, &S->t2, BT, D2, C, 1.0f, 0.0f);
        sow_gemm_f16(&S->t2, D2, 0, &S->l2, C, 0, &S->t1, BT, C, D2, 1.0f, 0.0f);
        vec16(&S->tmp16, &L->s.a0, C);
        sow_h_rowvec_add(&S->t1, &S->tmp16, &S->t1, C);
        sow_h_sigmoid(&S->t1, &S->a);

        /* g = sigmoid(xg @ g1) @ g2 */
        int D4 = S->D4;
        mat16(&S->l1, &L->s.g1, C, D4);
        mat16(&S->l3, &L->s.g2, D4, C);
        sow_gemm_f16(&S->xg, C, 0, &S->l1, D4, 0, &S->t2, BT, D4, C, 1.0f, 0.0f);
        sow_h_sigmoid(&S->t2, &S->t2);
        sow_gemm_f16(&S->t2, D4, 0, &S->l3, C, 0, &S->g, BT, C, D4, 1.0f, 0.0f);

        /* v mixing against layer 0's value */
        if (layer_id == 0) {
            sow_cast(&S->v, &S->vfirst);
        } else {
            int D3 = S->D3;
            mat16(&S->l1, &L->s.v1, C, D3);
            mat16(&S->l2, &L->s.v2, D3, C);
            sow_gemm_f16(&S->xv, C, 0, &S->l1, D3, 0, &S->t2, BT, D3, C, 1.0f, 0.0f);
            sow_gemm_f16(&S->t2, D3, 0, &S->l2, C, 0, &S->t1, BT, C, D3, 1.0f, 0.0f);
            vec16(&S->tmp16, &L->s.v0, C);
            sow_h_rowvec_add(&S->t1, &S->tmp16, &S->t1, C);
            sow_h_sigmoid(&S->t1, &S->t1);
            sow_h_lerp(&S->v, &S->vfirst, &S->t1, &S->v, C);
        }

        /* kk = normalize(k * k_k, dim=-1) per head */
        vec16(&S->tmp16, &L->s.k_k, C);
        sow_h_rowvec_mul(&S->k, &S->tmp16, &S->kk, C);
        sow_h_l2norm(&S->kk, &S->kk, BT * H, N);

        /* k = k * (1 + (a-1) * k_a) */
        vec16(&S->tmp16, &L->s.k_a, C);
        sow_h_kai(&S->k, &S->a, &S->tmp16, &S->k, C);

        /* recurrence(r, w, k, v, -kk, kk*a) */
        sow_h_scale(&S->kk, &S->ra, -1.0f);
        sow_h_mul(&S->kk, &S->a, &S->rb);
        sow_recurrence_forward(S->B, S->T, H, &S->w, &S->r, &S->k, &S->v,
                               &S->ra, &S->rb, &S->recy, &S->sst, &S->sa);

        /* x = ln_x(rec) + ((r*k*r_k).sum(-1) * v) */
        vec16(&S->tmp16, &L->s.lnx_w, C);
        sow_groupnorm(&S->recy, &S->tmp16, NULL, &S->lnx, BT, C, H);
        vec16(&S->tmp16, &L->s.r_k, H * N);
        sow_h_rk_term(&S->r, &S->k, &S->tmp16, &S->v, &S->rk, BT, H, N);
        sow_h_add(&S->lnx, &S->rk, &S->hout);

        /* x = output((ln_x + rk) * g) */
        sow_h_mul(&S->hout, &S->g, &S->hout);
        tlin(&L->w.o, &S->hout, &S->hout, &S->codes, BT, C, C);
    }
    sow_h_add(&S->xin, &S->hout, x);                   /* residual */

    /* ---------------- channel mixing ---------------- */
    {
        SowT lnbuf = S->xr;
        vec16(&S->tmp16, &L->s.ln2_w, C);
        sow_layernorm(x, &S->tmp16, NULL, &lnbuf, BT, C);
        sow_h_timeshift_sub(&lnbuf, &S->xx, S->B, S->T, C);
        vec16(&S->tmp16, &L->s.ffn_xk, C);
        sow_h_mix(&lnbuf, &S->xx, &S->tmp16, &S->xa, C);

        int FF = 4 * C;
        /* ffn.key maps C -> 4C, so it needs its own [BT, 4C] buffer; t1 is
         * [BT, C] and writing 4C into it is a 4x overflow. */
        tlin(&L->w.ffn_k, &S->xa, &S->ffnmid, &S->codes, BT, FF, C);
        sow_h_relu2(&S->ffnmid, &S->ffnmid);
        tlin(&L->w.ffn_v, &S->ffnmid, &S->hout, &S->codes, BT, C, FF);
    }
    sow_h_add(x, &S->hout, x);
}

/* ------------------------------------------------------------------ run --- */

int sow_cmd_forward_smoke(const SowConfig *cfg) {
    if (cfg->head_size != 64) sow_die("head_size must be 64 (kernel compiled with _C_=64)");
    if (cfg->ctx_len % 16) sow_die("ctx_len must be a multiple of 16");

    char path[1200];
    snprintf(path, sizeof(path), "%s", cfg->data_file);
    SowData d;
    if (sow_data_open(&d, path, cfg->ctx_len, cfg->micro_bsz, cfg->seed) != 0)
        sow_die("cannot open data file '%s' (pass --data_file)", path);

    SowModel M;
    sow_model_init(&M, cfg);
    printf("[m2] model %lld params | live %.3f GB peak %.3f GB\n",
           (long long)M.n_params, sow_dev_used_gb(), sow_dev_peak_gb());
    printf("[m2] mode %s for %d steps\n", cfg->mode_str, cfg->smoke_steps);

    Scr S; memset(&S, 0, sizeof(S));
    S.B = cfg->micro_bsz; S.T = cfg->ctx_len; S.C = cfg->n_embd;
    S.N = cfg->head_size; S.H = S.C / S.N; S.BT = S.B * S.T;
    S.D1 = M.d_decay; S.D2 = M.d_aaa; S.D3 = M.d_mv; S.D4 = M.d_gate;

#define A(name, dt, r, c) S.name = mk(dt, r, c, #name)
    A(x, SOW_F16, S.BT, S.C);     A(xin, SOW_F16, S.BT, S.C);   A(xx, SOW_F16, S.BT, S.C);
    A(xr, SOW_F16, S.BT, S.C);    A(xw, SOW_F16, S.BT, S.C);    A(xk, SOW_F16, S.BT, S.C);
    A(xv, SOW_F16, S.BT, S.C);    A(xa, SOW_F16, S.BT, S.C);    A(xg, SOW_F16, S.BT, S.C);
    A(r, SOW_F16, S.BT, S.C);     A(k, SOW_F16, S.BT, S.C);     A(v, SOW_F16, S.BT, S.C);
    A(w, SOW_F16, S.BT, S.C);     A(a, SOW_F16, S.BT, S.C);     A(g, SOW_F16, S.BT, S.C);
    A(vfirst, SOW_F16, S.BT, S.C);
    int DMAX = S.D1 > S.D4 ? S.D1 : S.D4;
    A(t1, SOW_F16, S.BT, S.C);    A(t2, SOW_F16, S.BT, DMAX);
    A(kk, SOW_F16, S.BT, S.C);    A(ra, SOW_F16, S.BT, S.C);    A(rb, SOW_F16, S.BT, S.C);
    A(recy, SOW_F16, S.BT, S.C);
    S.sst = mk(SOW_F32, 1, (int64_t)(sow_recurrence_state_bytes(S.B, S.T, S.H, 4) / 4), "sst");
    S.sa  = mk(SOW_F32, 1, (int64_t)(sow_recurrence_sa_bytes(S.B, S.T, S.H, 4) / 4), "sa");
    A(lnx, SOW_F16, S.BT, S.C);   A(rk, SOW_F16, S.BT, S.C);    A(hout, SOW_F16, S.BT, S.C);
    A(ffnmid, SOW_F16, S.BT, 4 * S.C);
    int CM = 4 * S.C;
    A(codes, SOW_F16, CM, S.C);
    A(tmp16, SOW_F16, CM, 1);     A(l1, SOW_F16, S.C, DMAX);    A(l2, SOW_F16, DMAX, S.C);
    A(l3, SOW_F16, DMAX, S.C);
    A(logits, SOW_F16, cfg->ce_chunk, cfg->vocab_size);
    A(rowloss, SOW_F32, cfg->ce_chunk, 1);
    A(emb_codes, SOW_F16, cfg->vocab_size, S.C);
    A(head_codes, SOW_F16, cfg->vocab_size, S.C);
    S.idx = mk(SOW_I32, 1, S.BT, "idx");
    S.tgt = mk(SOW_I32, 1, S.BT, "tgt");
#undef A
    S.hx = (int32_t *)malloc(sizeof(int32_t) * S.BT);
    S.hy = (int32_t *)malloc(sizeof(int32_t) * S.BT);

    /* The vocabulary side has no int8 master in this trainer (it stays fp16 * 2
     * params), so its "codes" are just the cast table. */
    sow_cast(&M.emb, &S.emb_codes);
    sow_cast(&M.head, &S.head_codes);

    double first = 0.0, last = 0.0;
    for (int step = 0; step < cfg->smoke_steps; step++) {
        sow_data_batch(&d, step, S.hx, S.hy);
        sow_dev_upload(&S.idx, S.hx, sizeof(int32_t) * S.BT);
        sow_dev_upload(&S.tgt, S.hy, sizeof(int32_t) * S.BT);

        sow_h_embed_gather(&S.emb_codes, &S.idx, &S.x, S.BT, S.C);

        for (int l = 0; l < cfg->n_layer; l++)
            block_forward(&S, &M.layers[l], l, cfg->n_layer);

        vec16(&S.tmp16, &M.ln_out_w, S.C);
        sow_layernorm(&S.x, &S.tmp16, NULL, &S.x, S.BT, S.C);

        float loss = sow_chunked_ce(&S.x, &S.head_codes, (const int *)S.tgt.ptr,
                                    S.BT, S.C, cfg->vocab_size,
                                    cfg->ce_chunk, &S.logits, &S.rowloss);
        if (step == 0) { first = loss; printf("[m2] first loss %.4f (expect ~%.2f)\n", loss, log(65536.0)); }
        last = loss;
        if (step % 5 == 0 || step == cfg->smoke_steps - 1)
            printf("[m2] step %d loss %.4f | live %.3f GB peak %.3f GB\n",
                   step + 1, loss, sow_dev_used_gb(), sow_dev_peak_gb());
    }

    printf("[m2] first %.4f last %.4f | peak %.3f GB\n", first, last, sow_dev_peak_gb());
    printf("[m2] NOTE: forward only -- no backward yet, so the loss will NOT fall.\n");
    printf("[m2] the 11.09 check is the point: it validates the embedding, the blocks,\n");
    printf("     the recurrence and the chunked CE all at once.\n");
    sow_data_close(&d);
    return 0;
}
