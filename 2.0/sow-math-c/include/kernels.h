/* Device-side API. Everything here is implemented in the .cu files under src/cuda
 * and compiled by nvcc; the host files in src only ever see these declarations. */
#ifndef SOW_KERNELS_H
#define SOW_KERNELS_H

#include "sow.h"

/* C linkage: these are defined in .cu (C++) and called from .c (C). */
#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------- memory / device plumbing */

void sow_dev_init(int device_index);          /* picks the best arch, prints info */
void sow_dev_alloc(SowT *t);
void sow_dev_free(SowT *t);
void sow_dev_zero(SowT *t);
void sow_dev_upload(SowT *t, const void *host_src, size_t bytes);
void sow_dev_download(SowT *t, void *host_dst, size_t bytes);
double sow_dev_peak_gb(void);                 /* cudaMemGetInfo-based peak watermark */
double sow_dev_used_gb(void);
void sow_dev_sync(void);
void sow_dev_reset_peak(void);
void sow_check(int code, const char *what, const char *file, int line);
const char *sow_dev_name(void);

/* ------------------------------------------------------------- initialisation */

/* Random (m x n, m >= n) matrix with orthonormal columns, scaled by gain --
 * the same distribution torch.nn.init.orthogonal_ produces, but reached through
 * a Newton-Schulz polar factor instead of a QR (see README). w must be fp16 or
 * fp32; it is written in place on the device. */
void sow_orthogonal_fill(SowT *w, float gain, uint64_t seed);
void sow_uniform_fill(SowT *w, float lo, float hi, uint64_t seed);
void sow_const_fill(SowT *w, float v);

/* ------------------------------------------------------------ quantisation */

/* int8 master: q = round(w / scale_r), scale_r = max|w[r,:]| / 127 */
void sow_quantize_rows_i8(const SowT *w_f32, SowQW *out);
/* dequantise the int8 master back to fp16 (used by the fp16 GEMM path) */
void sow_dequant_i8_to_f16(const SowQW *qw, SowT *out_f16);

/* b1.58: s = 1/mean|W|, code = clamp(round(W*s), -1, 1); returns mean|W| (the
 * inverse scale) so the caller can fold it into the GEMM epilogue. */
float sow_ternary_quant(const SowQW *qw, SowT *code_i8);
float sow_ternary_stats(const SowQW *qw);   /* prints -1/0/+1 fractions */
/* s = 1/mean(|W|) without writing a code buffer */
float sow_ternary_scale(const SowQW *qw);
/* Write the fp16 form the GEMMs consume (ternary codes {-1,0,+1} when bitnet,
 * else the dequantised master). Returns s; the caller scales the GEMM OUTPUT by
 * 1/s, because w_eff = code/s and s is a per-tensor scalar. */
float sow_materialize_codes(const SowQW *qw, SowT *out_f16, int bitnet);

/* ---------------------------------------------------- elementwise + norms */

void sow_cast(const SowT *src, SowT *dst);              /* f32 <-> f16 */
void sow_h_mul(const SowT *a, const SowT *b, SowT *o);
void sow_h_add(const SowT *a, const SowT *b, SowT *o);
void sow_h_scale(const SowT *a, SowT *o, float c);
void sow_h_add_scaled(const SowT *a, const SowT *b, SowT *o, float s);
void sow_h_sigmoid(const SowT *a, SowT *o);
void sow_h_tanh(const SowT *a, SowT *o);
void sow_h_softplus_neg(const SowT *a, SowT *o);        /* -softplus(-z) - 0.5 */
void sow_h_relu2(const SowT *a, SowT *o);               /* relu(x)^2          */
void sow_h_timeshift_sub(const SowT *x, SowT *o, int B, int T, int C);
void sow_h_mix(const SowT *x, const SowT *xx, const SowT *coef, SowT *o, int C);
void sow_h_l2norm(const SowT *a, SowT *o, int rows, int N);
void sow_layernorm(const SowT *a, const SowT *w, const SowT *b, SowT *o, int rows, int C);
void sow_groupnorm(const SowT *a, const SowT *w, const SowT *b, SowT *o,
                   int rows, int C, int H);
void sow_f32vec_to_f16(const SowT *src, SowT *dst);

/* row-vector fusions that keep the block forward one pass per operand */
void sow_h_rowvec_add(const SowT *a, const SowT *vec, SowT *o, int C);
void sow_h_rowvec_mul(const SowT *a, const SowT *vec, SowT *o, int C);
void sow_h_lerp(const SowT *a, const SowT *b, const SowT *w, SowT *o, int C);
void sow_h_kai(const SowT *k, const SowT *a, const SowT *ka, SowT *o, int C);
void sow_h_rk_term(const SowT *r, const SowT *k, const SowT *rk, const SowT *v,
                   SowT *o, int rows, int H, int N);
/* out[i,:] = table[idx[i],:] -- device-side row gather for the embedding */
void sow_h_embed_gather(const SowT *table, const SowT *idx, SowT *out, int rows, int C);

/* ---------------------------------------------------------- Adafactor */

void sow_adaf_init(SowAdaf *s, const SowQW *w, const SowConfig *cfg, const char *name);
void sow_adaf_free(SowAdaf *s);
/* One full update of `w` from `grad` (fp16, [rows, cols]): factored second
 * moment -> update-RMS clip -> write back into the int8 master, with stochastic
 * rounding when enabled. `grad` is not stored anywhere by the caller. */
void sow_adaf_step(SowAdaf *s, SowQW *w, const SowT *grad, int chunk_rows);

/* ------------------------------------------------------------- chunked CE */

float sow_chunked_ce(const SowT *hidden, const SowT *head_codes, const int *targets,
                     int BT, int C, int V, int ce_chunk, SowT *logits, SowT *rowloss);

/* --------------------------------------------------------------- gemm glue */

/* C_row[M,N] = alpha * op(A) @ op(B) + beta * C_row[M,N], fp16 in and out with
 * fp32 accumulation. Operands are row-major; a_cols/b_cols are the STORED row
 * lengths (which pin the cuBLAS leading dimensions) and aT/bT say whether the
 * operand is stored transposed. The flag is explicit because the shape alone
 * cannot disambiguate when K == N. See gemm.cu for the derivation and
 * `--mode selftest` for the proof. */
void sow_gemm_f16(const SowT *A, int a_cols, int aT,
                  const SowT *B, int b_cols, int bT,
                  SowT *C, int M, int N, int K, float alpha, float beta);
void sow_gemm_f32(const SowT *A, int a_cols, int aT,
                  const SowT *B, int b_cols, int bT,
                  SowT *C, int M, int N, int K, float alpha, float beta);
/* int8 x int8 -> int32; exact, and runs on the int8 tensor cores. */
void sow_gemm_i8(const SowT *A, int a_cols, int aT,
                 const SowT *B, int b_cols, int bT,
                 SowT *C, int M, int N, int K);

/* cuBLAS status codes are not cudaError_t values, so they must not go through
 * sow_check() -- doing that once reported CUBLAS_STATUS_INVALID_VALUE (9) as
 * "profiler already started", which is cudaErrorProfilerAlreadyStarted. */
void sow_check_blas(int code, const char *what, const char *file, int line);
#define SOW_OK_BLAS(call) do { sow_check_blas((int)(call), #call, __FILE__, __LINE__); } while (0)

/* ------------------------------------------------------------ elementwise */

void sow_scale(SowT *t, float s);                       /* t *= s            */
void sow_mul(SowT *out, const SowT *a, const SowT *b);  /* out = a*b          */
void sow_add_scaled(SowT *out, const SowT *a, float alpha);  /* out += alpha*a */

/* ---------------------------------------------------------- recurrence (WKV) */

void sow_recurrence_forward(int B, int T, int H, const SowT *w, const SowT *q,
                            const SowT *k, const SowT *v, const SowT *a, const SowT *b,
                            SowT *y, SowT *s, SowT *sa);
void sow_recurrence_backward(int B, int T, int H, const SowT *w, const SowT *q,
                             const SowT *k, const SowT *v, const SowT *a, const SowT *b,
                             const SowT *dy, const SowT *s, const SowT *sa,
                             SowT *dw, SowT *dq, SowT *dk, SowT *dv, SowT *da, SowT *db);
size_t sow_recurrence_state_bytes(int B, int T, int H, size_t elem);
size_t sow_recurrence_sa_bytes(int B, int T, int H, size_t elem);

#ifdef __cplusplus
}   /* extern "C" */
#endif

#endif /* SOW_KERNELS_H */
