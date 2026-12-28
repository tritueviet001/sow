/* Random initialisation, matching the reference recipe's distribution.
 *
 * torch.nn.init.orthogonal_ takes the Q factor of a Gaussian QR, which is uniform
 * on the Stiefel manifold. The polar factor of a Gaussian matrix is uniform on the
 * SAME manifold, so Newton-Schulz gives the same distribution -- and NS is nothing
 * but GEMMs, i.e. seconds on a GPU where a hand-written QR is minutes of
 * memory-bound work (and cuSOLVER is not guaranteed on the target image).
 *
 * Iterating on Z (n x m, n = min(rows,cols)) is what makes it cheap: the Gram
 * matrix Z Z^T is n x n, whereas X X^T would be m x m. With A = Z Z^T,
 *     Z <- a Z + (b A + c A^2) Z
 * converges to U with U U^T = I. Then
 *     rows >= cols : X = U^T  -> orthonormal COLUMNS  (torch's rows>=cols case)
 *     rows <  cols : X = U    -> orthonormal ROWS     (torch's rows<cols case)
 */
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>

#include "sow.h"
#include "kernels.h"

extern cublasHandle_t sow_blas(void);

__device__ static inline uint64_t sm64(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

#define GRID(n) (unsigned)(((long long)(n) + 255) / 256)

__global__ void k_const_f(float *__restrict__ p, long long n, float v) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = v;
}
__global__ void k_const_h(__half *__restrict__ p, long long n, float v) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = __float2half(v);
}
__global__ void k_unif_f(float *__restrict__ p, long long n, float lo, float hi, uint64_t seed) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t s = seed + (uint64_t)i * 0x9E3779B97F4A7C15ull;
    p[i] = lo + (hi - lo) * ((float)(sm64(&s) >> 40) * 0x1.0p-24f);
}
__global__ void k_unif_h(__half *__restrict__ p, long long n, float lo, float hi, uint64_t seed) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t s = seed + (uint64_t)i * 0x9E3779B97F4A7C15ull;
    p[i] = __float2half(lo + (hi - lo) * ((float)(sm64(&s) >> 40) * 0x1.0p-24f));
}
__global__ void k_gauss_f(float *__restrict__ p, long long n, uint64_t seed) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t s = seed + (uint64_t)i * 0x9E3779B97F4A7C15ull;
    float u1 = (float)(sm64(&s) >> 40) * 0x1.0p-24f;
    float u2 = (float)(sm64(&s) >> 40) * 0x1.0p-24f;
    if (u1 < 1e-7f) u1 = 1e-7f;
    p[i] = sqrtf(-2.0f * logf(u1)) * cosf(6.283185307179586f * u2);
}
/* y <- alpha*y + x, used to close the Newton-Schulz step without a copy */
__global__ void k_axpy_f(float *__restrict__ y, const float *__restrict__ x, long long n, float alpha) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = alpha * y[i] + x[i];
}
__global__ void k_scale_f(float *__restrict__ p, long long n, float s) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] *= s;
}
__global__ void k_combo_f(float *__restrict__ d, const float *__restrict__ x,
                          const float *__restrict__ y, long long n, float ax, float by) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = ax * x[i] + by * y[i];
}
__global__ void k_tscale_h(const float *__restrict__ z, __half *__restrict__ out,
                           int n, int m, float gain) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= n || j >= m) return;
    out[(size_t)j * n + i] = __float2half(z[(size_t)i * m + j] * gain);
}
__global__ void k_scale_h(const float *__restrict__ z, __half *__restrict__ out,
                          int n, int m, float gain) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= n || j >= m) return;
    out[(size_t)i * m + j] = __float2half(z[(size_t)i * m + j] * gain);
}
__global__ void k_tscale_f(const float *__restrict__ z, float *__restrict__ out,
                           int n, int m, float gain) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= n || j >= m) return;
    out[(size_t)j * n + i] = z[(size_t)i * m + j] * gain;
}
__global__ void k_scale_f2(const float *__restrict__ z, float *__restrict__ out,
                           int n, int m, float gain) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= n || j >= m) return;
    out[(size_t)i * m + j] = z[(size_t)i * m + j] * gain;
}

/* row-major C[m,n] = op(A) @ op(B) in fp32, via cuBLAS's column-major view.
 * trans_a/trans_b say whether the ROW-major operand is given transposed. */
static void sgemm_rm(int m, int n, int k, const float *A, const float *B, float *C,
                     int trans_a, int trans_b) {
    const float one = 1.0f, zero = 0.0f;
    cublasOperation_t ta = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t tb = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    int lda = trans_b ? k : n;
    int ldb = trans_a ? m : k;
    SOW_OK(cublasSgemm(sow_blas(), ta, tb, n, m, k, &one, B, lda, A, ldb, &zero, C, n));
}

void sow_const_fill(SowT *t, float v) {
    long long n = 1;
    for (int i = 0; i < t->ndim; i++) n *= t->ne[i];
    if (t->dt == SOW_F16) k_const_h<<<GRID(n), 256>>>((__half *)t->ptr, n, v);
    else                  k_const_f<<<GRID(n), 256>>>((float *)t->ptr, n, v);
    SOW_OK(cudaGetLastError());
}

void sow_uniform_fill(SowT *t, float lo, float hi, uint64_t seed) {
    long long n = 1;
    for (int i = 0; i < t->ndim; i++) n *= t->ne[i];
    if (t->dt == SOW_F16) k_unif_h<<<GRID(n), 256>>>((__half *)t->ptr, n, lo, hi, seed);
    else                  k_unif_f<<<GRID(n), 256>>>((float *)t->ptr, n, lo, hi, seed);
    SOW_OK(cudaGetLastError());
}

void sow_orthogonal_fill(SowT *w, float gain, uint64_t seed) {
    int64_t rows = w->ne[0], cols = w->ne[1];
    int m = (int)(rows >= cols ? rows : cols);
    int n = (int)(rows >= cols ? cols : rows);
    size_t zm = (size_t)n * (size_t)m;

    float *Z, *A, *A2, *M, *T;
    SOW_OK(cudaMalloc(&Z, zm * sizeof(float)));
    SOW_OK(cudaMalloc(&A,  (size_t)n * n * sizeof(float)));
    SOW_OK(cudaMalloc(&A2, (size_t)n * n * sizeof(float)));
    SOW_OK(cudaMalloc(&M,  (size_t)n * n * sizeof(float)));
    SOW_OK(cudaMalloc(&T,  zm * sizeof(float)));

    k_gauss_f<<<GRID(zm), 256>>>(Z, (long long)zm, seed);
    SOW_OK(cudaGetLastError());

    /* ||Z||_2 <= ||Z||_F after this, which is what the iteration needs to be
     * stable (it requires ||Z||_2 < sqrt(3)); the Frobenius norm is a cheap and
     * safe over-estimate. */
    float fro = 0.0f;
    SOW_OK_BLAS(cublasSnrm2(sow_blas(), (int)zm, Z, 1, &fro));
    if (!(fro > 0.0f)) fro = 1.0f;
    k_scale_f<<<GRID(zm), 256>>>(Z, (long long)zm, 1.0f / fro);
    SOW_OK(cudaGetLastError());

    const float a = 3.4445f, b = -4.7750f, c = 2.0315f;
    for (int it = 0; it < 6; it++) {
        sgemm_rm(n, n, m, Z, Z, A, 0, 1);     /* A  = Z Z^T   (n x n) */
        sgemm_rm(n, n, n, A, A, A2, 0, 0);    /* A2 = A A              */
        k_combo_f<<<GRID((long long)n * n), 256>>>(M, A, A2, (long long)n * n, b, c);
        SOW_OK(cudaGetLastError());
        sgemm_rm(n, m, n, M, Z, T, 0, 0);     /* T  = M Z     (n x m)  */
        k_axpy_f<<<GRID(zm), 256>>>(Z, T, (long long)zm, a);   /* Z = a Z + T */
        SOW_OK(cudaGetLastError());
    }

    /* Rescale to unit singular values. The quintic's multiplier is
     * a + b s^2 + c s^4, whose NON-TRIVIAL fixed point is s = 0.868, not 1 -- so
     * the iteration lands on a correctly-oriented but uniformly SHRUNK orthogonal
     * matrix. (Muon ships the same coefficients and does not care, because its
     * output is only a step direction; a weight init does.) After convergence
     * every singular value is s, so ||Z||_F = s*sqrt(n), and dividing by that
     * ratio sets s = 1 exactly. */
    float fin = 0.0f;
    SOW_OK_BLAS(cublasSnrm2(sow_blas(), (int)zm, Z, 1, &fin));
    if (fin > 0.0f) k_scale_f<<<GRID(zm), 256>>>(Z, (long long)zm, sqrtf((float)n) / fin);
    SOW_OK(cudaGetLastError());

    dim3 blk(32, 8);
    dim3 grd((unsigned)((m + 31) / 32), (unsigned)((n + 7) / 8));
    if (w->dt == SOW_F16) {
        if (rows >= cols) k_tscale_h<<<grd, blk>>>(Z, (__half *)w->ptr, n, m, gain);
        else              k_scale_h<<<grd, blk>>>(Z, (__half *)w->ptr, n, m, gain);
    } else {
        if (rows >= cols) k_tscale_f<<<grd, blk>>>(Z, (float *)w->ptr, n, m, gain);
        else              k_scale_f2<<<grd, blk>>>(Z, (float *)w->ptr, n, m, gain);
    }
    SOW_OK(cudaGetLastError());

    cudaFree(Z); cudaFree(A); cudaFree(A2); cudaFree(M); cudaFree(T);
}
