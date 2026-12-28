/* Quantisation kernels.
 *
 * Two different quantisers live here and they must not be confused:
 *   - rows_i8   : the STORAGE quantiser. w[r,c] ~= q[r,c]*scale[r] with
 *                 scale[r] = max|w[r,:]|/127. This is what makes a 13B fit.
 *   - ternary   : the FORWARD quantiser, b1.58 exactly as
 *                 sow-ternary/sow_ternary_quant.py computes it:
 *                     s = 1/mean(|W|) ; code = clamp(round(W*s), -1, 1)
 *                 A per-tensor scale, applied to the whole matrix.
 */
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>

#include "sow.h"
#include "kernels.h"

__global__ void k_quantize_rows_i8(const float *__restrict__ w, int8_t *__restrict__ q,
                                   float *__restrict__ scale, int rows, int cols) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float *wp = w + (size_t)r * cols;
    float amax = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float a = fabsf(wp[c]);
        if (a > amax) amax = a;
    }
    __shared__ float sh[256];
    sh[threadIdx.x] = amax;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s && sh[threadIdx.x + s] > sh[threadIdx.x])
            sh[threadIdx.x] = sh[threadIdx.x + s];
        __syncthreads();
    }
    float sc = sh[0] / 127.0f;
    if (sc <= 0.0f) sc = 1.0f;
    if (threadIdx.x == 0) scale[r] = sc;
    float inv = 1.0f / sc;
    int8_t *qp = q + (size_t)r * cols;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = roundf(wp[c] * inv);
        if (v > 127.0f) v = 127.0f;
        if (v < -127.0f) v = -127.0f;
        qp[c] = (int8_t)v;
    }
}

void sow_quantize_rows_i8(const SowT *w_f32, SowQW *out) {
    int rows = (int)w_f32->ne[0], cols = (int)w_f32->ne[1];
    if (out->rows != rows || out->cols != cols) sow_die("quantise shape mismatch on '%s'", w_f32->name);
    int threads = 256;
    while (threads > 32 && cols < threads * 4) threads >>= 1;
    k_quantize_rows_i8<<<rows, threads>>>((const float *)w_f32->ptr, (int8_t *)out->q.ptr,
                                         (float *)out->scale.ptr, rows, cols);
    SOW_OK(cudaGetLastError());
}

__global__ void k_dequant_i8_f16(const int8_t *__restrict__ q, const float *__restrict__ scale,
                                 __half *__restrict__ out, int rows, int cols) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t n = (size_t)rows * cols;
    if (i >= n) return;
    int r = (int)(i / cols);
    out[i] = __float2half(q[i] * scale[r]);
}

void sow_dequant_i8_to_f16(const SowQW *qw, SowT *out_f16) {
    size_t n = (size_t)qw->rows * qw->cols;
    int threads = 256;
    size_t blocks = (n + threads - 1) / threads;
    k_dequant_i8_f16<<<(unsigned)blocks, threads>>>((const int8_t *)qw->q.ptr,
                                                    (const float *)qw->scale.ptr,
                                                    (__half *)out_f16->ptr,
                                                    (int)qw->rows, (int)qw->cols);
    SOW_OK(cudaGetLastError());
}

/* ---- b1.58 ternary ------------------------------------------------------- */

__global__ void k_abs_sum_rows(const int8_t *__restrict__ q, const float *__restrict__ scale,
                               float *__restrict__ rowsum, int rows, int cols) {
    int r = blockIdx.x;
    if (r >= rows) return;
    float s = 0.0f;
    const int8_t *qp = q + (size_t)r * cols;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) s += fabsf((float)qp[c]);
    __shared__ float sh[256];
    sh[threadIdx.x] = s;
    __syncthreads();
    for (int k = blockDim.x / 2; k > 0; k >>= 1) {
        if (threadIdx.x < k) sh[threadIdx.x] += sh[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0) rowsum[r] = sh[0] * scale[r];
}

__global__ void k_sum_reduce(const float *__restrict__ in, float *__restrict__ out, int n) {
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += in[i];
    __shared__ float sh[256];
    sh[threadIdx.x] = s;
    __syncthreads();
    for (int k = blockDim.x / 2; k > 0; k >>= 1) {
        if (threadIdx.x < k) sh[threadIdx.x] += sh[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[0] = sh[0];
}

__global__ void k_ternary_code(const int8_t *__restrict__ q, const float *__restrict__ scale,
                               int8_t *__restrict__ code, float s, int rows, int cols) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t n = (size_t)rows * cols;
    if (i >= n) return;
    int r = (int)(i / cols);
    float w = (float)q[i] * scale[r];
    float v = roundf(w * s);
    if (v > 1.0f) v = 1.0f;
    if (v < -1.0f) v = -1.0f;
    code[i] = (int8_t)v;
}

float sow_ternary_quant(const SowQW *qw, SowT *code_i8) {
    int rows = (int)qw->rows, cols = (int)qw->cols;
    static float *d_rowsum = nullptr;
    static float *d_total = nullptr;
    static int cap = 0;
    if (rows > cap) {
        if (d_rowsum) cudaFree(d_rowsum);
        if (d_total) cudaFree(d_total);
        SOW_OK(cudaMalloc(&d_rowsum, sizeof(float) * rows));
        SOW_OK(cudaMalloc(&d_total, sizeof(float)));
        cap = rows;
    }
    int threads = 256;
    while (threads > 32 && cols < threads * 4) threads >>= 1;
    k_abs_sum_rows<<<rows, threads>>>((const int8_t *)qw->q.ptr, (const float *)qw->scale.ptr,
                                      d_rowsum, rows, cols);
    SOW_OK(cudaGetLastError());
    k_sum_reduce<<<1, 256>>>(d_rowsum, d_total, rows);
    SOW_OK(cudaGetLastError());
    float total = 0.0f;
    SOW_OK(cudaMemcpy(&total, d_total, sizeof(float), cudaMemcpyDeviceToHost));
    double mean_abs = (double)total / ((double)rows * (double)cols);
    /* s = 1/mean(|W|). The CODES are round(w*s) and the dequantised weight is
     * code/s = code*mean|W|, so getting this direction backwards rounds every code
     * to zero -- the six backbone matrices become zero matrices, and the model
     * degenerates to embed -> head while still producing a plausible falling loss.
     * The `[ternary]` print in --mode init is what catches it. */
    if (mean_abs < 1e-5) mean_abs = 1e-5;
    float s = (float)(1.0 / mean_abs);
    size_t n = (size_t)rows * cols;
    size_t blocks = (n + 255) / 256;
    k_ternary_code<<<(unsigned)blocks, 256>>>((const int8_t *)qw->q.ptr, (const float *)qw->scale.ptr,
                                              (int8_t *)code_i8->ptr, s, rows, cols);
    SOW_OK(cudaGetLastError());
    return s;
}

/* s = 1/mean(|W|), the b1.58 per-tensor scale, computed from the int8 master and
 * its row scales without materialising W. Split out from sow_ternary_quant so the
 * forward path can get the scale without also writing a code buffer it would
 * throw away. */
float sow_ternary_scale(const SowQW *qw) {
    int rows = (int)qw->rows, cols = (int)qw->cols;
    static float *rowsum = nullptr, *total = nullptr;
    static int cap = 0;
    if (rows > cap) {
        if (rowsum) cudaFree(rowsum);
        if (total) cudaFree(total);
        SOW_OK(cudaMalloc(&rowsum, sizeof(float) * rows));
        SOW_OK(cudaMalloc(&total, sizeof(float)));
        cap = rows;
    }
    int threads = 256;
    while (threads > 32 && cols < threads * 4) threads >>= 1;
    k_abs_sum_rows<<<rows, threads>>>((const int8_t *)qw->q.ptr, (const float *)qw->scale.ptr,
                                      rowsum, rows, cols);
    SOW_OK(cudaGetLastError());
    k_sum_reduce<<<1, 256>>>(rowsum, total, rows);
    SOW_OK(cudaGetLastError());
    float tot = 0.0f;
    SOW_OK(cudaMemcpy(&tot, total, sizeof(float), cudaMemcpyDeviceToHost));
    double mean_abs = (double)tot / ((double)rows * (double)cols);
    if (mean_abs < 1e-5) mean_abs = 1e-5;
    return (float)(1.0 / mean_abs);
}

/* ---------------------------------------------------- forward weight form */

/* Write the fp16 tensor the GEMM actually multiplies by: ternary codes
 * {-1,0,+1} when bitnet, else the plain dequantised master.
 *
 * Two details that matter:
 *  - The rounding decision is made in fp32 even though the output is fp16.
 *    Rounding the scale factor to fp16 first shifts ~0.2% of the codes across a
 *    round() boundary, i.e. a measurably different quantisation of the same
 *    master, not merely a rounding difference. The codes are exactly {-1,0,1},
 *    so narrowing the RESULT is free.
 *  - 1/s is NOT applied here. w_eff = code/s, and s is a per-tensor scalar, so
 *    the caller folds 1/s into the GEMM output and saves a full pass.
 */
__global__ void k_materialize_codes(const int8_t *__restrict__ q, const float *__restrict__ scale,
                                    __half *__restrict__ out, float s, size_t n, int cols,
                                    int bitnet) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x * 1;
    if (i >= n) return;
    int r = (int)(i / (size_t)cols);
    float w = (float)q[i] * scale[r];
    if (bitnet) {
        float v = roundf(w * s);
        v = fmaxf(-1.0f, fminf(1.0f, v));
        out[i] = __float2half(v);
    } else {
        out[i] = __float2half(w);
    }
}

float sow_materialize_codes(const SowQW *qw, SowT *out_f16, int bitnet) {
    int rows = (int)qw->rows, cols = (int)qw->cols;
    size_t n = (size_t)rows * cols;
    float s = 1.0f;
    if (bitnet) s = sow_ternary_scale(qw);
    size_t blocks = (n + 255) / 256;
    k_materialize_codes<<<(unsigned)blocks, 256>>>((const int8_t *)qw->q.ptr,
                                                   (const float *)qw->scale.ptr,
                                                   (__half *)out_f16->ptr, s, n, cols, bitnet);
    SOW_OK(cudaGetLastError());
    return s;
}

__global__ void k_ternary_count(const int8_t *__restrict__ code, long long n,
                                long long *neg, long long *zero, long long *pos) {
    long long a = 0, b = 0, c = 0;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (long long)gridDim.x * blockDim.x) {
        int8_t v = code[i];
        if (v < 0) a++; else if (v == 0) b++; else c++;
    }
    if (a) atomicAdd((unsigned long long *)neg, (unsigned long long)a);
    if (b) atomicAdd((unsigned long long *)zero, (unsigned long long)b);
    if (c) atomicAdd((unsigned long long *)pos, (unsigned long long)c);
}

float sow_ternary_stats(const SowQW *qw) {
    int rows = (int)qw->rows, cols = (int)qw->cols;
    size_t n = (size_t)rows * cols;
    static int8_t *code = nullptr;
    static size_t code_cap = 0;
    if (n > code_cap) {
        if (code) cudaFree(code);
        SOW_OK(cudaMalloc(&code, n));
        code_cap = n;
    }
    SowT t; memset(&t, 0, sizeof(t)); t.dt = SOW_I8; t.ndim = 2; t.ne[0] = rows; t.ne[1] = cols;
    t.ptr = code; t.bytes = n;
    float inv = sow_ternary_quant(qw, &t);
    long long *d = nullptr;
    SOW_OK(cudaMalloc(&d, 3 * sizeof(long long)));
    SOW_OK(cudaMemset(d, 0, 3 * sizeof(long long)));
    int blocks = (int)((n + 255) / 256);
    if (blocks > 4096) blocks = 4096;
    k_ternary_count<<<blocks, 256>>>(code, (long long)n, d, d + 1, d + 2);
    SOW_OK(cudaGetLastError());
    long long h[3] = {0, 0, 0};
    SOW_OK(cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost));
    cudaFree(d);
    double tot = (double)n;
    printf("-1=%.2f%% 0=%.2f%% +1=%.2f%% (scale %.6g)\n",
           100.0 * h[0] / tot, 100.0 * h[1] / tot, 100.0 * h[2] / tot, inv);
    return inv;
}
