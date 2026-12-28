/* sow-math-c — public types.
 *
 * A PyTorch-free C/CUDA trainer for the sow-math dense RWKV-7 arithmetic model.
 * The model math is a faithful port of sow-math/sow_math_train.py (which is in
 * turn the sow-match trainer); see README.md for the porting table and for the
 * deliberate deviations.
 *
 * Weight storage differs from the PyTorch trainer on purpose: the 6 backbone
 * matrices per block are kept as an int8 master (1 B/param + one fp32 scale per
 * row) so that a 13B model fits a 16 GB card. The forward pass materialises the
 * b1.58 ternary form of those weights layer-by-layer and runs the GEMMs in fp16.
 */
#ifndef SOW_H
#define SOW_H

#include <stdint.h>
#include <stddef.h>
#include <stdio.h>

/* The host translation units are C (gcc) and the device ones are C++ (nvcc), so
 * every shared symbol needs C linkage or the two sides get different names and
 * the link fails on symbols that plainly exist. */
#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------ dtype */

typedef enum { SOW_I8 = 0, SOW_F16 = 1, SOW_F32 = 2, SOW_I32 = 3 } SowDtype;

size_t sow_dtype_size(SowDtype dt);
const char *sow_dtype_name(SowDtype dt);

/* A contiguous device tensor. Only up to 4 dims, row-major, no padding — every
 * shape in this model is fixed at init, so there is no need for a general
 * strided array. */
typedef struct {
    SowDtype dt;
    int      ndim;
    int64_t  ne[4];
    void    *ptr;   /* device memory (cudaMalloc); NULL = not allocated   */
    size_t   bytes;
    char     name[64];
} SowT;

typedef struct { int64_t rows, cols; } SowShape2;
typedef struct { int64_t b, t, c; } SowShape3;

SowT sow_t2(SowDtype dt, int64_t rows, int64_t cols, const char *name);
SowT sow_t3(SowDtype dt, int64_t b, int64_t t, int64_t c, const char *name);

/* int8 master weight with a per-row dequantisation scale:
 *     w[r][c] ~= q[r][c] * scale[r]
 * This is what makes a 13B fit in 16 GB — see README "Ngân sách bộ nhớ". */
typedef struct {
    SowT q;      /* I8, [rows, cols] */
    SowT scale;  /* F32, [rows]      */
    int64_t rows, cols;
} SowQW;

/* Adafactor state for one int8 master. The second moment is FACTORED -- one row
 * vector and one column vector instead of a full rows*cols matrix -- which is
 * what takes the optimiser from AdamW's 8 B/param to ~0. For a 5120x5120 matrix
 * that is 40 KB of state instead of 105 MB. There is no first moment: any beta1
 * would reintroduce a full-size buffer and defeat the point. */
typedef struct {
    SowT  sq_row;      /* F32 [rows] */
    SowT  sq_col;      /* F32 [cols] */
    int   step;
    float lr, wd, eps, clip, decay;
    int   stochastic;  /* 1 = unbiased write-back into the int8 master */
} SowAdaf;

/* ----------------------------------------------------------------- config */

typedef enum {
    SOW_MODE_PLAN = 0,   /* print the VRAM/shape budget table, no GPU needed */
    SOW_MODE_INIT,       /* init weights, print ternary stats, exit          */
    SOW_MODE_BENCH,      /* sweep (ctx, micro_bsz), real training steps      */
    SOW_MODE_SMOKE,      /* short training run, check the loss falls         */
    SOW_MODE_TRAIN,      /* the real thing                                   */
    SOW_MODE_EVAL,       /* greedy exact-match on a pre-tokenised case file  */
    SOW_MODE_GRADCHECK,  /* small shape, dump grads for tools/gradcheck_ref  */
    SOW_MODE_SELFTEST,   /* CPU-check the GEMM layout mapping; no GPU needed */
} SowMode;

/* One epoch of ADD_base_8M, the token budget the reference trainer uses. */
#define ADD8M_EPOCH_TOKENS 145479034LL

typedef struct {
    /* ---- model ---- */
    int n_layer;
    int n_embd;
    int vocab_size;
    int head_size;     /* the recurrence kernel is compiled with C=64 */
    int ctx_len;

    /* ---- data ---- */
    char data_file[1024];   /* "" = auto-discover */
    char cases_file[1024];  /* eval: prompt ids from tools/prep_eval.py */
    char gen_file[1024];    /* eval: generated ids, consumed by tools/score_eval.py */

    /* ---- optimiser ---- */
    float lr_init;
    float lr_final;
    int   warmup_steps;
    float weight_decay;
    float grad_clip;
    float adafactor_decay;    /* decay_rate, -0.8 -> beta2_t = 1 - step^-0.8 */
    float adafactor_eps;      /* 1e-30 in the reference                      */
    float adafactor_clip;     /* update RMS clip threshold, 1.0              */
    int   stochastic_round;   /* 1 = unbiased write-back to the int8 master  */
    long long exit_tokens;
    /* The reference does clip_grad_norm_ over ALL parameters, which needs every per-layer
     * gradient before the first update — impossible when the gradient is never stored.
     * clip_passes=2 recomputes the backward once to get the exact global norm (costs ~+67%
     * step time); clip_passes=1 clips each tensor on its own (cheap, documented deviation). */
    int   clip_passes;

    /* ---- schedule / io ---- */
    int   micro_bsz;
    int   grad_cp;            /* mandatory 1 at 13B */
    float time_budget_min;
    int   ckpt_every_min;
    int   keep_prev;
    int   ce_chunk;
    int   seed;
    char  out_dir[1024];
    char  resume[1024];       /* "" = auto-scan, "none" = start fresh */

    /* ---- weight storage ---- */
    int   bitnet;             /* 1 = ternary forward on the 6 backbone matrices */
    int   gemm_int8;          /* 1 = int8 IMMA for the forward GEMMs           */
    int   vocab_bytes;        /* bytes/param for emb+head (plan only, impl is fp16 = 2) */


    /* ---- mode ---- */
    SowMode mode;
    char    mode_str[24];
    int     smoke_steps;
    int     bench_steps;
    char    bench_ctx[128];   /* "256,512" */
    char    bench_bsz[128];   /* "1,2"     */
    char    gradcheck_file[1024];
    float   vram_budget_gb;
} SowConfig;

extern SowConfig g_cfg;

void sow_config_defaults(SowConfig *c);
void sow_config_parse_cli(SowConfig *c, int argc, char **argv);
void sow_config_print(const SowConfig *c);

/* ------------------------------------------------------------------- model */

typedef struct {
    SowT x_r, x_w, x_k, x_v, x_a, x_g;               /* F32 [C]      */
    SowT w0, w1, w2;                                 /* [C], [C,D1], [D1,C] */
    SowT a0, a1, a2;
    SowT v0, v1, v2;
    SowT g1, g2;
    SowT k_k, k_a, r_k;                              /* [C], [C], [H*N] */
    SowT ln0_w, ln0_b;                               /* [C] (layer 0 only) */
    SowT ln1_w, ln1_b, ln2_w, ln2_b;
    SowT lnx_w, lnx_b;
    SowT ffn_xk;
} SowLayerSmall;

typedef struct {
    SowQW r, k, v, o;    /* att.{receptance,key,value,output}.weight */
    SowQW ffn_k, ffn_v;  /* ffn.{key,value}.weight                   */
} SowLayerBig;

typedef struct {
    SowLayerSmall s;
    SowLayerBig   w;
} SowLayer;

typedef struct {
    SowConfig cfg;
    SowLayer *layers;    /* [n_layer] */
    SowT      emb, head; /* fp16: 671M params int8 would quantise the head to ~6 bits */
    SowT      ln_out_w, ln_out_b;

    int64_t n_params;
    int64_t n_params_i8;   /* stored int8  */
    int64_t n_params_f32;  /* stored fp32  */
    int64_t n_params_f16;  /* stored fp16  */

    /* LoRA bucket widths, the four D_*_LORA of sow_math_train.lora_dims() */
    int d_decay, d_aaa, d_mv, d_gate;
} SowModel;

void    sow_lora_dims(int n_embd, int *d_decay, int *d_aaa, int *d_mv, int *d_gate);
int64_t sow_n_params(int n_layer, int n_embd, int vocab_size);
void    sow_n_params_split(int n_layer, int n_embd, int vocab_size,
                           int64_t *p_i8, int64_t *p_f16, int64_t *p_f32);

void sow_model_init(SowModel *m, const SowConfig *cfg);
void sow_model_free(SowModel *m);
void sow_model_ternary_stats(SowModel *m);

/* ------------------------------------------------------------------- plan */

double sow_resident_gb(int n_layer, int n_embd, int vocab_size, int vocab_bytes);
double sow_act_gb(int n_layer, int n_embd, int ctx_len, int micro_bsz);
double sow_predict_peak_gb(int n_layer, int n_embd, int vocab_size, int ctx_len,
                           int micro_bsz, int vocab_bytes);
void   sow_print_plan(const SowConfig *cfg, long long tokens);
int    sow_largest_layer(int n_embd, int vocab_size, int ctx_len, int micro_bsz, double budget_gb);

/* ------------------------------------------------------- command entry points */
/* Declared here, inside the extern "C" block, so the .cu definitions get C
 * linkage too -- otherwise main.c (C) cannot see them. */

int sow_cmd_selftest(void);                     /* selftest.cu  */
int sow_cmd_forward_smoke(const SowConfig *cfg);/* forward.c    */

/* -------------------------------------------------------------------- rng */

uint64_t sow_splitmix64(uint64_t *state);
uint64_t sow_rng_seed(uint64_t a, uint64_t b);
float    sow_rand_uniform(uint64_t *state);
float    sow_rand_normal(uint64_t *state);

/* --------------------------------------------------------------- utilities */

#define SOW_OK(call) do { sow_check((call), #call, __FILE__, __LINE__); } while (0)
void sow_check(int code, const char *what, const char *file, int line);
void sow_die(const char *fmt, ...);

char *sow_read_file(const char *path, size_t *out_len);
int   sow_write_file_atomic(const char *path, const void *data, size_t len);
int64_t sow_file_size(const char *path);

#ifdef __cplusplus
}   /* extern "C" */
#endif

#endif /* SOW_H */
