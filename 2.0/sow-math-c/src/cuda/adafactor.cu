/* Adafactor with a factored second moment, writing back into an int8 master.
 *
 * Forked from sow-math/sow_math_train2.py::Adafactor and v3's Int8Master.apply_update,
 * with the same maths and the same three-pass structure:
 *
 *   pass 1  second moment, factored: row_mean of g^2 and col_mean of g^2
 *   pass 2  ||u||^2 WITHOUT materialising u, so the update-RMS clip can be applied
 *   pass 3  u = g * a_i * b_j / clip, then w <- w*(1-lr*wd) - lr*u, requantise
 *
 * Three things here are load-bearing and each was a bug once in the PyTorch
 * version, so they are called out rather than left implicit:
 *
 *  - THE GRADIENT IS NEVER STORED. Each matrix is updated the moment its dw
 *    exists and the buffer is then dropped. At 13B a stored fp32 gradient would
 *    be 52 GB. This is the single reason the C trainer can reach 13B where the
 *    PyTorch one cannot.
 *  - The factor is a_i = sqrt(sum(sq_row) / (sq_row_i + eps)), b_j = rsqrt(sq_col_j + eps),
 *    and u_ij = g_ij * a_i * b_j. There is no bias correction: sum(sq_row)/sq_row_i
 *    is the normalisation, which is what makes Adafactor work without one.
 *  - STOCHASTIC ROUNDING on the write-back. With deterministic rounding, the
 *    moment |lr*u| falls below half an int8 step the update vanishes completely,
 *    training stops, and the loss curve keeps looking healthy. Test 4 in
 *    `--mode optimtest` demonstrates exactly that (0 codes change vs 11).
 */
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdio.h>

#include "sow.h"
#include "kernels.h"

#define GRID(n) (unsigned)(((long long)(n) + 255) / 256)

/* ---- pass 1: g^2 row means (per row) and column sums (atomics) ------------ */

__global__ void k_stats(const __half *__restrict__ g, float *__restrict__ rowmean,
                        float *__restrict__ colsum, int cols) {
    int r = blockIdx.x;
    const __half *gp = g + (size_t)r * cols;
    float s = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = __half2float(gp[c]);
        s += v * v;
    }
    __shared__ float sh_[256];
    sh_[threadIdx.x] = s;
    __syncthreads();
    for (int k = blockDim.x / 2; k > 0; k >>= 1) {
        if (threadIdx.x < k) sh_[threadIdx.x] += sh_[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0) rowmean[r] = sh_[0] / cols;
    /* column sums need cross-row accumulation; the chunk is bounded so the
     * atomic traffic stays proportional to the chunk, not the matrix */
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = __half2float(gp[c]);
        atomicAdd(&colsum[c], v * v);
    }
}

__global__ void k_blend_row(float *__restrict__ sq, const float *__restrict__ mean,
                            int n, float b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) sq[i] = (1.0f - b) * sq[i] + b * mean[i];
}
__global__ void k_blend_col(float *__restrict__ sq, const float *__restrict__ sum,
                           int n, float b, float inv_rows) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) sq[i] = (1.0f - b) * sq[i] + b * sum[i] * inv_rows;
}
/* a_i = sqrt(sum(sq_row) / (sq_row_i + eps)); also emits the scalar sum */
__global__ void k_make_a(const float *__restrict__ sq_row, float *__restrict__ a,
                         int n, float eps, float *__restrict__ total) {
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += sq_row[i];
    __shared__ float sh_[256];
    sh_[threadIdx.x] = s;
    __syncthreads();
    for (int k = blockDim.x / 2; k > 0; k >>= 1) {
        if (threadIdx.x < k) sh_[threadIdx.x] += sh_[threadIdx.x + k];
        __syncthreads();
    }
    float sum = sh_[0];
    if (threadIdx.x == 0) total[0] = sum;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        a[i] = sqrtf(sum / (sq_row[i] + eps));
}
__global__ void k_make_b(const float *__restrict__ sq_col, float *__restrict__ b,
                         int n, float eps) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) b[i] = rsqrtf(sq_col[i] + eps);
}

/* ---- pass 2: sum(g^2 * a_i^2 * b_j^2), i.e. ||u||^2 without building u ---- */

__global__ void k_rms(const __half *__restrict__ g, const float *__restrict__ a,
                      const float *__restrict__ b, int cols, float *__restrict__ acc) {
    int r = blockIdx.x;
    const __half *gp = g + (size_t)r * cols;
    float ai2 = a[r] * a[r], s = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = __half2float(gp[c]);
        float bv = b[c];
        s += v * v * ai2 * bv * bv;
    }
    __shared__ float sh_[256];
    sh_[threadIdx.x] = s;
    __syncthreads();
    for (int k = blockDim.x / 2; k > 0; k >>= 1) {
        if (threadIdx.x < k) sh_[threadIdx.x] += sh_[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0 && sh_[0] != 0.0f) atomicAdd(acc, sh_[0]);
}

__global__ void k_scalar_zero(float *p) { p[0] = 0.0f; }

/* ---- pass 3: u, then the int8 write-back -------------------------------- */

__global__ void k_apply(const __half *__restrict__ g, int8_t *__restrict__ q,
                        float *__restrict__ scale, const float *__restrict__ a,
                        const float *__restrict__ b,
                        int cols, float inv_clip, float lr, float wd, int sr, uint64_t seed) {
    int r = blockIdx.x;
    const __half *gp = g + (size_t)r * cols;
    int8_t *qp = q + (size_t)r * cols;
    float sc = scale[r];
    float ai = a[r];

    /* u row, then the updated fp32 row, then its new scale */
    float amax = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float u = __half2float(gp[c]) * ai * b[c] * inv_clip;
        float w = sc * (float)qp[c] * (1.0f - lr * wd) - lr * u;
        float av = fabsf(w);
        if (av > amax) amax = av;
    }
    __shared__ float sh_[256];
    sh_[threadIdx.x] = amax;
    __syncthreads();
    for (int k = blockDim.x / 2; k > 0; k >>= 1) {
        if (threadIdx.x < k && sh_[threadIdx.x + k] > sh_[threadIdx.x])
            sh_[threadIdx.x] = sh_[threadIdx.x + k];
        __syncthreads();
    }
    float nsc = fmaxf(sh_[0], 1e-30f) / 127.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float u = __half2float(gp[c]) * ai * b[c] * inv_clip;
        float w = sc * (float)qp[c] * (1.0f - lr * wd) - lr * u;
        float v = w / nsc;
        if (sr) {
            /* unbiased: E[round(x + uniform(-0.5,0.5))] == x, so sub-step updates
             * survive as a random walk instead of being rounded away */
            uint64_t s = seed + ((uint64_t)r * (uint64_t)cols + (uint64_t)c) * 0x9E3779B97F4A7C15ull;
            s ^= s >> 30; s *= 0xBF58476D1CE4E5B9ull; s ^= s >> 27; s *= 0x94D049BB133111EBull; s ^= s >> 31;
            float u01 = (float)(s >> 40) * 0x1.0p-24f;
            v += u01 - 0.5f;
        }
        v = roundf(v);
        v = fmaxf(-127.0f, fminf(127.0f, v));
        qp[c] = (int8_t)v;
    }
    if (threadIdx.x == 0) scale[r] = nsc;
}

/* ------------------------------------------------------------------ API --- */

void sow_adaf_init(SowAdaf *s, const SowQW *w, const SowConfig *cfg, const char *name) {
    (void)name;
    s->sq_row = sow_t2(SOW_F32, w->rows, 1, "sq_row");
    s->sq_col = sow_t2(SOW_F32, w->cols, 1, "sq_col");
    sow_dev_alloc(&s->sq_row);
    sow_dev_alloc(&s->sq_col);
    sow_dev_zero(&s->sq_row);
    sow_dev_zero(&s->sq_col);
    s->step = 0;
    s->lr = cfg->lr_init;
    s->wd = cfg->weight_decay;
    s->eps = cfg->adafactor_eps;
    s->clip = cfg->adafactor_clip;
    s->decay = cfg->adafactor_decay;
    s->stochastic = cfg->stochastic_round;
}

void sow_adaf_free(SowAdaf *s) {
    sow_dev_free(&s->sq_row);
    sow_dev_free(&s->sq_col);
}

void sow_adaf_step(SowAdaf *s, SowQW *w, const SowT *grad, int chunk_rows) {
    int rows = (int)w->rows, cols = (int)w->cols;
    if (grad->ne[0] != rows || grad->ne[1] != cols)
        sow_die("adafactor: grad shape [%lld,%lld] != weight [%d,%d]",
                (long long)grad->ne[0], (long long)grad->ne[1], rows, cols);
    if (s->lr == 0.0f) return;
    if (chunk_rows <= 0) chunk_rows = rows;

    s->step++;
    double b2t = 1.0 - pow((double)s->step, (double)s->decay);

    /* scratch: row means and column sums for this matrix */
    static float *rowmean = nullptr, *colsum = nullptr, *a = nullptr, *b = nullptr;
    static float *acc = nullptr, *sum1 = nullptr;
    static int cap_r = 0, cap_c = 0;
    if (rows > cap_r) { if (rowmean) cudaFree(rowmean); if (a) cudaFree(a);
                        SOW_OK(cudaMalloc(&rowmean, sizeof(float) * rows));
                        SOW_OK(cudaMalloc(&a, sizeof(float) * rows)); cap_r = rows; }
    if (cols > cap_c) { if (colsum) cudaFree(colsum); if (b) cudaFree(b);
                        SOW_OK(cudaMalloc(&colsum, sizeof(float) * cols));
                        SOW_OK(cudaMalloc(&b, sizeof(float) * cols)); cap_c = cols; }
    if (!acc) SOW_OK(cudaMalloc(&acc, sizeof(float)));
    /* k_make_a needs a scalar out-parameter; it must NOT be sq_row, which it
     * also reads (writing it there zeroes sq_row[0] every step). */
    if (!sum1) SOW_OK(cudaMalloc(&sum1, sizeof(float)));

    SOW_OK(cudaMemset(colsum, 0, sizeof(float) * cols));

    int threads = 256;
    while (threads > 32 && cols < threads * 4) threads >>= 1;

    /* pass 1 */
    for (int r0 = 0; r0 < rows; r0 += chunk_rows) {
        int n = rows - r0 < chunk_rows ? rows - r0 : chunk_rows;
        SowT gv = *grad;
        gv.ne[0] = n;
        gv.ptr = (char *)grad->ptr + (size_t)r0 * cols * 2;
        k_stats<<<n, threads>>>((const __half *)gv.ptr, rowmean + r0, colsum, cols);
        SOW_OK(cudaGetLastError());
    }
    k_blend_row<<<GRID(rows), 256>>>((float *)s->sq_row.ptr, rowmean, rows, (float)b2t);
    k_blend_col<<<GRID(cols), 256>>>((float *)s->sq_col.ptr, colsum, cols, (float)b2t,
                                     1.0f / rows);
    k_make_a<<<1, 256>>>((const float *)s->sq_row.ptr, a, rows, s->eps, sum1);
    SOW_OK(cudaGetLastError());
    k_make_b<<<GRID(cols), 256>>>((const float *)s->sq_col.ptr, b, cols, s->eps);
    SOW_OK(cudaGetLastError());

    /* pass 2: ||u||^2 */
    k_scalar_zero<<<1, 1>>>(acc);
    SOW_OK(cudaGetLastError());
    for (int r0 = 0; r0 < rows; r0 += chunk_rows) {
        int n = rows - r0 < chunk_rows ? rows - r0 : chunk_rows;
        SowT gv = *grad;
        gv.ne[0] = n;
        gv.ptr = (char *)grad->ptr + (size_t)r0 * cols * 2;
        k_rms<<<n, threads>>>((const __half *)gv.ptr, a + r0, b, cols, acc);
        SOW_OK(cudaGetLastError());
    }
    float sum2 = 0.0f;
    SOW_OK(cudaMemcpy(&sum2, acc, sizeof(float), cudaMemcpyDeviceToHost));
    float rms = sqrtf(fmaxf(sum2 / ((float)rows * (float)cols), 0.0f));
    float inv_clip = 1.0f / fmaxf(1.0f, rms / s->clip);

    /* pass 3 */
    uint64_t seed = (uint64_t)s->step * 0x9E3779B97F4A7C15ull + (uint64_t)rows;
    for (int r0 = 0; r0 < rows; r0 += chunk_rows) {
        int n = rows - r0 < chunk_rows ? rows - r0 : chunk_rows;
        SowT gv = *grad;
        gv.ne[0] = n;
        gv.ptr = (char *)grad->ptr + (size_t)r0 * cols * 2;
        k_apply<<<n, threads>>>((const __half *)gv.ptr,
                                (int8_t *)w->q.ptr + (size_t)r0 * cols,
                                (float *)w->scale.ptr + r0,
                                a + r0, b, cols, inv_clip, s->lr, s->wd,
                                s->stochastic, seed + (uint64_t)r0 * 1315423911ull);
        SOW_OK(cudaGetLastError());
    }
}
