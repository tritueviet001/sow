/* GEMM layout self-test.
 *
 * The row-major -> column-major mapping in gemm.cu is the one place where a
 * transposition can be silently wrong and still produce plausible numbers (a
 * transposed weight matrix trains, it just trains the wrong model). So it is
 * checked here against a plain CPU triple loop, for every orientation
 * combination, in all three dtypes -- including the int8 path, where the result
 * must be EXACT.
 */
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "sow.h"
#include "kernels.h"

static unsigned rng_s = 987654321u;
static float frand(void) {
    rng_s = rng_s * 1103515245u + 12345u;
    return (float)((rng_s >> 8) & 0xffff) / 65535.0f - 0.5f;
}

/* One orientation/shape case. aT: A is stored [K,M] instead of [M,K];
 * bT: B is stored [N,K] instead of [K,N]. */
static int one_case(int M, int N, int K, int aT, int bT, int use16) {
    int a_rows = aT ? K : M, a_cols = aT ? M : K;
    int b_rows = bT ? N : K, b_cols = bT ? K : N;

    float *Ah = (float *)malloc(sizeof(float) * a_rows * a_cols);
    float *Bh = (float *)malloc(sizeof(float) * b_rows * b_cols);
    float *Cref = (float *)malloc(sizeof(float) * M * N);
    for (int i = 0; i < a_rows * a_cols; i++) Ah[i] = frand();
    for (int i = 0; i < b_rows * b_cols; i++) Bh[i] = frand();

    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            double s = 0.0;
            for (int k = 0; k < K; k++) {
                float a = aT ? Ah[k * M + m] : Ah[m * K + k];
                float b = bT ? Bh[n * K + k] : Bh[k * N + n];
                s += (double)a * (double)b;
            }
            Cref[m * N + n] = (float)s;
        }

    SowT A = sow_t2(SOW_F32, a_rows, a_cols, "A");
    SowT B = sow_t2(SOW_F32, b_rows, b_cols, "B");
    SowT C = sow_t2(SOW_F32, M, N, "C");
    SowT Ah16 = sow_t2(SOW_F16, a_rows, a_cols, "Ah16");
    SowT Bh16 = sow_t2(SOW_F16, b_rows, b_cols, "Bh16");
    SowT C16 = sow_t2(SOW_F16, M, N, "C16");
    sow_dev_alloc(&A); sow_dev_alloc(&B); sow_dev_alloc(&C);
    sow_dev_alloc(&Ah16); sow_dev_alloc(&Bh16); sow_dev_alloc(&C16);
    sow_dev_upload(&A, Ah, sizeof(float) * a_rows * a_cols);
    sow_dev_upload(&B, Bh, sizeof(float) * b_rows * b_cols);
    sow_dev_zero(&C);

    float *Cout = (float *)malloc(sizeof(float) * M * N);
    sow_gemm_f32(&A, a_cols, aT, &B, b_cols, bT, &C, M, N, K, 1.0f, 0.0f);
    sow_dev_download(&C, Cout, sizeof(float) * M * N);
    float worst = 0.0f, scale = 1e-9f;
    for (int i = 0; i < M * N; i++) {
        worst = fmaxf(worst, fabsf(Cout[i] - Cref[i]));
        scale = fmaxf(scale, fabsf(Cref[i]));
    }
    float rel32 = worst / scale;

    /* fp16 path: same layout, operands narrowed */
    {
        __half *ah = (__half *)malloc(sizeof(__half) * a_rows * a_cols);
        __half *bh = (__half *)malloc(sizeof(__half) * b_rows * b_cols);
        for (int i = 0; i < a_rows * a_cols; i++) ah[i] = __float2half(Ah[i]);
        for (int i = 0; i < b_rows * b_cols; i++) bh[i] = __float2half(Bh[i]);
        sow_dev_upload(&Ah16, ah, sizeof(__half) * a_rows * a_cols);
        sow_dev_upload(&Bh16, bh, sizeof(__half) * b_rows * b_cols);
        free(ah); free(bh);
    }
    {
        __half *ch = (__half *)malloc(sizeof(__half) * M * N);
        sow_gemm_f16(&Ah16, a_cols, aT, &Bh16, b_cols, bT, &C16, M, N, K, 1.0f, 0.0f);
        sow_dev_download(&C16, ch, sizeof(__half) * M * N);
        float w16 = 0.0f;
        for (int i = 0; i < M * N; i++) w16 = fmaxf(w16, fabsf(__half2float(ch[i]) - Cref[i]));
        printf("  %s M%-4d N%-4d K%-4d aT=%d bT=%d | fp32 rel %.3e | fp16 rel %.3e | %s\n",
               use16 ? "f16" : "any", M, N, K, aT, bT, rel32, w16 / scale,
               (rel32 < 1e-4 && w16 / scale < 1e-2) ? "PASS" : "FAIL");
        if (!(rel32 < 1e-4 && w16 / scale < 1e-2)) { free(ch); free(Cout); return 1; }
        free(ch);
    }
    /* int8 IMMA requires the reduction dim and the leading dimensions to be
     * multiples of 4. Every shape the model uses satisfies that (n_embd is a
     * multiple of 64, the FFN is 4x that), but the deliberately odd self-test
     * shapes do not, so the int8 check is skipped where the hardware refuses. */
    int i8_ok = !use16 && (K % 4 == 0) && (M % 4 == 0) && (N % 4 == 0) &&
                (a_cols % 4 == 0) && (b_cols % 4 == 0);
    if (!use16 && !i8_ok)
        printf("  int8 M%-4d N%-4d K%-4d aT=%d bT=%d | skipped (IMMA needs K,M,N %% 4 == 0)\n",
               M, N, K, aT, bT);
    if (i8_ok) {
        /* int8 x int8 -> int32 must be EXACT. */
        int8_t *ai = (int8_t *)malloc(a_rows * a_cols), *bi = (int8_t *)malloc(b_rows * b_cols);
        int32_t *ci = (int32_t *)malloc(sizeof(int32_t) * M * N);
        double ref = 0.0;
        for (int i = 0; i < a_rows * a_cols; i++) ai[i] = (int8_t)((int)(frand() * 100.0f));
        for (int i = 0; i < b_rows * b_cols; i++) bi[i] = (int8_t)((int)(frand() * 2.0f));
        for (int m = 0; m < M; m++)
            for (int n = 0; n < N; n++) {
                int s = 0;
                for (int k = 0; k < K; k++) {
                    int a = aT ? ai[k * M + m] : ai[m * K + k];
                    int b = bT ? bi[n * K + k] : bi[k * N + n];
                    s += a * b;
                }
                ci[m * N + n] = s;
                ref += fabs((double)s);
            }
        SowT Ai = sow_t2(SOW_I8, a_rows, a_cols, "Ai");
        SowT Bi = sow_t2(SOW_I8, b_rows, b_cols, "Bi");
        SowT Ci = sow_t2(SOW_I32, M, N, "Ci");
        sow_dev_alloc(&Ai); sow_dev_alloc(&Bi); sow_dev_alloc(&Ci);
        sow_dev_upload(&Ai, ai, a_rows * a_cols);
        sow_dev_upload(&Bi, bi, b_rows * b_cols);
        sow_dev_zero(&Ci);
        sow_gemm_i8(&Ai, a_cols, aT, &Bi, b_cols, bT, &Ci, M, N, K);
        int32_t *co = (int32_t *)malloc(sizeof(int32_t) * M * N);
        sow_dev_download(&Ci, co, sizeof(int32_t) * M * N);
        int bad = 0;
        for (int i = 0; i < M * N; i++) if (co[i] != ci[i]) bad++;
        printf("  int8 M%-4d N%-4d K%-4d aT=%d bT=%d | %s (%d/%d mismatched)%s\n",
               M, N, K, aT, bT, bad ? "FAIL" : "PASS", bad, M * N,
               bad ? "" : "  <- exact");
        free(ai); free(bi); free(ci); free(co);
        sow_dev_free(&Ai); sow_dev_free(&Bi); sow_dev_free(&Ci);
        if (bad) { free(Cout); return 1; }
    }

    free(Ah); free(Bh); free(Cref); free(Cout);
    sow_dev_free(&A); sow_dev_free(&B); sow_dev_free(&C);
    sow_dev_free(&Ah16); sow_dev_free(&Bh16); sow_dev_free(&C16);
    return 0;
}

/* ------------------------------------------------------------------------ *
 * Adafactor + stochastic rounding, checked against a host double reference.
 *
 * The factored second moment, the update-RMS clip and the int8 write-back are
 * the one part of this trainer where a sign or a factor can be wrong and still
 * produce a model that trains -- just worse, or only for a while. So the whole
 * update is re-derived on the host in double from the same starting q/scale and
 * compared elementwise, and the two properties the design rests on are asserted
 * directly.
 * ------------------------------------------------------------------------ */
static int adafactor_test(void) {
    const int R = 64, C = 96, STEPS = 5;
    const float lr = 2e-4f, wd = 0.1f, eps = 1e-30f, clip = 1.0f, decay = -0.8f;
    int fail = 0;

    SowConfig cfg; sow_config_defaults(&cfg);
    cfg.lr_init = lr; cfg.weight_decay = wd; cfg.adafactor_eps = eps;
    cfg.adafactor_clip = clip; cfg.adafactor_decay = decay;

    /* starting weight and a fixed gradient */
    float *w0 = (float *)malloc(sizeof(float) * R * C);
    __half *gh = (__half *)malloc(sizeof(__half) * R * C);
    for (int i = 0; i < R * C; i++) w0[i] = frand() * 0.2f;
    for (int i = 0; i < R * C; i++) gh[i] = __float2half(frand() * 0.5f);

    /* device master + gradient */
    SowT W = sow_t2(SOW_F32, R, C, "Wq");
    SowT G = sow_t2(SOW_F16, R, C, "G");
    sow_dev_alloc(&W); sow_dev_alloc(&G);
    sow_dev_upload(&W, w0, sizeof(float) * R * C);
    sow_dev_upload(&G, gh, sizeof(__half) * R * C);

    SowQW M;
    memset(&M, 0, sizeof(M));
    M.rows = R; M.cols = C;
    M.q = sow_t2(SOW_I8, R, C, "M.q");
    M.scale = sow_t2(SOW_F32, R, 1, "M.scale");
    sow_dev_alloc(&M.q); sow_dev_alloc(&M.scale);
    sow_quantize_rows_i8(&W, &M);

    /* ---- host mirror of the same state ---- */
    int8_t *hq = (int8_t *)malloc(R * C);
    double *hsc = (double *)malloc(sizeof(double) * R);
    sow_dev_download(&M.q, hq, R * C);
    {
        float *s32 = (float *)malloc(sizeof(float) * R);
        sow_dev_download(&M.scale, s32, sizeof(float) * R);
        for (int i = 0; i < R; i++) hsc[i] = s32[i];
        free(s32);
    }
    double *sqr = (double *)calloc(R, sizeof(double));
    double *sqc = (double *)calloc(C, sizeof(double));

    /* ---- run STEPS through the kernel, SR off ---- */
    cfg.stochastic_round = 0;
    SowAdaf st; sow_adaf_init(&st, &M, &cfg, "test");
    for (int it = 0; it < STEPS; it++) sow_adaf_step(&st, &M, &G, R);

    /* ---- the same STEPS on the host, in double ---- */
    for (int it = 1; it <= STEPS; it++) {
        double b2t = 1.0 - pow((double)it, (double)decay);
        for (int r = 0; r < R; r++) {
            double rowsum = 0.0;
            for (int c = 0; c < C; c++) {
                double g = __half2float(gh[(size_t)r * C + c]);
                rowsum += g * g;
            }
            sqr[r] = (1 - b2t) * sqr[r] + b2t * (rowsum / C);
        }
        for (int c = 0; c < C; c++) {
            double colsum = 0.0;
            for (int r = 0; r < R; r++) {
                double g = __half2float(gh[(size_t)r * C + c]);
                colsum += g * g;
            }
            sqc[c] = (1 - b2t) * sqc[c] + b2t * (colsum / R);
        }
        double tot = 0.0;
        for (int r = 0; r < R; r++) tot += sqr[r];
        double *a = (double *)malloc(sizeof(double) * R);
        double *b = (double *)malloc(sizeof(double) * C);
        for (int r = 0; r < R; r++) a[r] = sqrt(tot / (sqr[r] + eps));
        for (int c = 0; c < C; c++) b[c] = 1.0 / sqrt(sqc[c] + eps);

        double s2 = 0.0;
        for (int r = 0; r < R; r++)
            for (int c = 0; c < C; c++) {
                double g = __half2float(gh[(size_t)r * C + c]);
                double u = g * a[r] * b[c];
                s2 += u * u;
            }
        double rms = sqrt(s2 / ((double)R * C));
        double inv_clip = 1.0 / fmax(1.0, rms / clip);

        for (int r = 0; r < R; r++) {
            double amax = 0.0;
            double *row = (double *)malloc(sizeof(double) * C);
            for (int c = 0; c < C; c++) {
                double g = __half2float(gh[(size_t)r * C + c]);
                double u = g * a[r] * b[c] * inv_clip;
                double w = hsc[r] * (double)hq[(size_t)r * C + c] * (1.0 - lr * wd) - lr * u;
                row[c] = w;
                if (fabs(w) > amax) amax = fabs(w);
            }
            double nsc = fmax(amax, 1e-30) / 127.0;
            for (int c = 0; c < C; c++) {
                double v = round(row[c] / nsc);
                if (v > 127) v = 127;
                if (v < -127) v = -127;
                hq[(size_t)r * C + c] = (int8_t)v;
            }
            hsc[r] = nsc;
            free(row);
        }
        free(a); free(b);
    }

    /* ---- compare the dequantised weights ---- */
    {
        int8_t *cq = (int8_t *)malloc(R * C);
        float *csc = (float *)malloc(sizeof(float) * R);
        sow_dev_download(&M.q, cq, R * C);
        sow_dev_download(&M.scale, csc, sizeof(float) * R);
        double worst = 0.0, scale = 0.0;
        for (int r = 0; r < R; r++)
            for (int c = 0; c < C; c++) {
                double dev = (double)cq[(size_t)r * C + c] * csc[r];
                double host = (double)hq[(size_t)r * C + c] * hsc[r];
                worst = fmax(worst, fabs(dev - host));
                scale = fmax(scale, fabs(host));
            }
        printf("  adafactor %dx%d x %d steps | max|dev-host| %.3e (rel %.3e) | %s\n",
               R, C, STEPS, worst, worst / (scale + 1e-30),
               worst / (scale + 1e-30) < 1e-4 ? "PASS" : "FAIL");
        if (!(worst / (scale + 1e-30) < 1e-4)) fail = 1;
        free(cq); free(csc);
    }

    /* ---- the sub-LSB property: deterministic rounding loses a tiny update,
     *      stochastic rounding keeps it. This is why sr_writeback exists. ---- */
    for (int sr = 0; sr < 2; sr++) {
        SowQW M2;
        memset(&M2, 0, sizeof(M2));
        M2.rows = R; M2.cols = C;
        M2.q = sow_t2(SOW_I8, R, C, "M2.q");
        M2.scale = sow_t2(SOW_F32, R, 1, "M2.scale");
        sow_dev_alloc(&M2.q); sow_dev_alloc(&M2.scale);
        sow_quantize_rows_i8(&W, &M2);
        int8_t *q0 = (int8_t *)malloc(R * C);
        sow_dev_download(&M2.q, q0, R * C);

        SowConfig c2 = cfg;
        c2.stochastic_round = sr;
        /* Shrinking the GRADIENT does not shrink the update: Adafactor normalises
         * by the factored second moment, so u stays O(1) whatever g is -- which is
         * the point of an adaptive optimiser. Only lr sets the step size, so that
         * is what has to be tiny to drive the update below one int8 step. */
        c2.lr_init = 1e-6f;
        SowAdaf s2; sow_adaf_init(&s2, &M2, &c2, "t");
        /* a gradient so small the update is far below one int8 step */
        __half *tiny = (__half *)malloc(sizeof(__half) * R * C);
        for (int i = 0; i < R * C; i++) tiny[i] = __float2half(1e-6f);
        SowT TG = sow_t2(SOW_F16, R, C, "TG");
        sow_dev_alloc(&TG); sow_dev_upload(&TG, tiny, sizeof(__half) * R * C);
        for (int it = 0; it < 64; it++) sow_adaf_step(&s2, &M2, &TG, R);
        int8_t *q1 = (int8_t *)malloc(R * C);
        sow_dev_download(&M2.q, q1, R * C);
        int changed = 0;
        for (int i = 0; i < R * C; i++) if (q0[i] != q1[i]) changed++;
        printf("  sub-LSB update, sr=%d | %d of %d codes changed | %s\n",
               sr, changed, R * C,
               (sr == 0 ? (changed == 0 ? "PASS (rounding loses it)" : "FAIL")
                        : (changed > 0 ? "PASS (SR keeps it)" : "FAIL")));
        if (sr == 0 && changed != 0) fail = 1;
        if (sr == 1 && changed == 0) fail = 1;
        free(q0); free(q1); free(tiny);
        sow_dev_free(&TG); sow_adaf_free(&s2);
        sow_dev_free(&M2.q); sow_dev_free(&M2.scale);
    }

    /* ---- no NaN/Inf ---- */
    {
        int8_t *cq = (int8_t *)malloc(R * C);
        float *csc = (float *)malloc(sizeof(float) * R);
        sow_dev_download(&M.q, cq, R * C);
        sow_dev_download(&M.scale, csc, sizeof(float) * R);
        int bad = 0;
        for (int r = 0; r < R; r++) if (!isfinite(csc[r])) bad = 1;
        printf("  adafactor finite | %s\n", bad ? "FAIL" : "PASS");
        if (bad) fail = 1;
        free(cq); free(csc);
    }

    sow_adaf_free(&st);
    sow_dev_free(&W); sow_dev_free(&G);
    sow_dev_free(&M.q); sow_dev_free(&M.scale);
    free(w0); free(gh); free(hq); free(hsc); free(sqr); free(sqc);
    return fail;
}

int sow_cmd_selftest(void) {
    printf("[selftest] GEMM orientation x dtype (row-major operands, CPU reference)\n");
    int fail = 0;
    /* odd shapes catch stride mistakes that square shapes hide; the larger ones
     * exercise the tensor-core path */
    const int shapes[4][3] = {{5, 7, 3}, {1, 9, 16}, {64, 96, 32}, {128, 32, 64}};
    for (int s = 0; s < 4; s++)
        for (int aT = 0; aT < 2; aT++)
            for (int bT = 0; bT < 2; bT++)
                fail |= one_case(shapes[s][0], shapes[s][1], shapes[s][2], aT, bT, s == 0);
    printf("[selftest] Adafactor + stochastic rounding\n");
    fail |= adafactor_test();
    printf("[selftest] %s\n", fail ? "FAILED" : "all PASS");
    return fail;
}
