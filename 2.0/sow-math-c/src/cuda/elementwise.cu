/* Elementwise ops and the two normalisations the block needs.
 *
 * Everything here is fp16 in / fp16 out with fp32 accumulation inside, which is
 * what makes the 13B activation term affordable: a step's activations are
 * [B,T,C] and there are ~30 of them live per block, so 2 B vs 4 B is the
 * difference between the block fitting and not.
 *
 * The reductions (LayerNorm, GroupNorm, L2) accumulate in fp32 and only the
 * RESULT is narrowed. Narrowing the accumulator instead would visibly change the
 * loss, because the reference computes all of this in fp32.
 */
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdio.h>

#include "sow.h"
#include "kernels.h"

#define GRID(n) (unsigned)(((long long)(n) + 255) / 256)

__device__ static inline float lh(const __half h) { return __half2float(h); }
__device__ static inline __half sh(float f) { return __float2half(f); }

/* ------------------------------------------------------------------ casts */

__global__ void k_f32_to_f16(const float *__restrict__ a, __half *__restrict__ o, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = sh(a[i]);
}
__global__ void k_f16_to_f32(const __half *__restrict__ a, float *__restrict__ o, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = lh(a[i]);
}

void sow_cast(const SowT *src, SowT *dst) {
    long long n = 1;
    for (int i = 0; i < src->ndim; i++) n *= src->ne[i];
    if (src->dt == SOW_F32 && dst->dt == SOW_F16)
        k_f32_to_f16<<<GRID(n), 256>>>((const float *)src->ptr, (__half *)dst->ptr, n);
    else if (src->dt == SOW_F16 && dst->dt == SOW_F32)
        k_f16_to_f32<<<GRID(n), 256>>>((const __half *)src->ptr, (float *)dst->ptr, n);
    else if (src->dt == dst->dt)
        SOW_OK(cudaMemcpy(dst->ptr, src->ptr, src->bytes, cudaMemcpyDeviceToDevice));
    else
        sow_die("sow_cast: unsupported %s -> %s", sow_dtype_name(src->dt), sow_dtype_name(dst->dt));
    SOW_OK(cudaGetLastError());
}

/* ------------------------------------------------------ simple arithmetic */

__global__ void k_mul(const __half *__restrict__ a, const __half *__restrict__ b,
                      __half *__restrict__ o, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = sh(lh(a[i]) * lh(b[i]));
}
__global__ void k_add(const __half *__restrict__ a, const __half *__restrict__ b,
                      __half *__restrict__ o, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = sh(lh(a[i]) + lh(b[i]));
}
__global__ void k_scale(const __half *__restrict__ a, __half *__restrict__ o,
                        long long n, float c) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = sh(lh(a[i]) * c);
}
/* o = a + s*b, the residual-add shape used everywhere in the block */
__global__ void k_add_scaled(const __half *__restrict__ a, const __half *__restrict__ b,
                             __half *__restrict__ o, long long n, float s) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = sh(lh(a[i]) + s * lh(b[i]));
}

void sow_h_mul(const SowT *a, const SowT *b, SowT *o) {
    long long n = a->bytes / 2;
    k_mul<<<GRID(n), 256>>>((const __half *)a->ptr, (const __half *)b->ptr, (__half *)o->ptr, n);
    SOW_OK(cudaGetLastError());
}
void sow_h_add(const SowT *a, const SowT *b, SowT *o) {
    long long n = a->bytes / 2;
    k_add<<<GRID(n), 256>>>((const __half *)a->ptr, (const __half *)b->ptr, (__half *)o->ptr, n);
    SOW_OK(cudaGetLastError());
}
void sow_h_scale(const SowT *a, SowT *o, float c) {
    long long n = a->bytes / 2;
    k_scale<<<GRID(n), 256>>>((const __half *)a->ptr, (__half *)o->ptr, n, c);
    SOW_OK(cudaGetLastError());
}
void sow_h_add_scaled(const SowT *a, const SowT *b, SowT *o, float s) {
    long long n = a->bytes / 2;
    k_add_scaled<<<GRID(n), 256>>>((const __half *)a->ptr, (const __half *)b->ptr,
                                   (__half *)o->ptr, n, s);
    SOW_OK(cudaGetLastError());
}

/* -------------------------------------------------- nonlinearities + mixes */

__global__ void k_sigmoid(const __half *__restrict__ a, __half *__restrict__ o, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = sh(1.0f / (1.0f + __expf(-lh(a[i]))));
}
__global__ void k_tanh(const __half *__restrict__ a, __half *__restrict__ o, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = sh(tanhf(lh(a[i])));
}
/* w = -softplus(-z) - 0.5, the soft-clamp to (-inf, -0.5) on the decay rate.
 * softplus(-z) = log1p(exp(-z)) computed in fp32: in fp16, exp(-z) overflows for
 * z below about -11 and the decay silently saturates. */
__global__ void k_softplus_neg(const __half *__restrict__ a, __half *__restrict__ o, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float z = lh(a[i]);
    float sp = log1pf(__expf(-z));
    o[i] = sh(-sp - 0.5f);
}
/* out = relu(x)^2, the squared-ReLU of SowChannelMix */
__global__ void k_relu2(const __half *__restrict__ a, __half *__restrict__ o, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = lh(a[i]);
    if (v < 0.0f) v = 0.0f;
    o[i] = sh(v * v);
}
/* out = shift(x) - x, where shift is ZeroPad2d((0,0,1,-1)): row t takes row t-1,
 * row 0 takes zero. This is RWKV's token-shift. */
__global__ void k_timeshift_sub(const __half *__restrict__ x, __half *__restrict__ o,
                                int B, int T, int C) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long n = (long long)B * T * C;
    if (i >= n) return;
    int t = (int)((i / C) % T);
    int shifted = (t == 0) ? 0 : (int)(i - C);
    float prev = (t == 0) ? 0.0f : lh(x[shifted]);
    o[i] = sh(prev - lh(x[i]));
}
/* out = x + xx*coef, broadcast over the last dim (coef is [C]) */
__global__ void k_mix(const __half *__restrict__ x, const __half *__restrict__ xx,
                      const __half *__restrict__ coef, __half *__restrict__ o,
                      long long n, int C) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int c = (int)(i % C);
    o[i] = sh(lh(x[i]) + lh(xx[i]) * lh(coef[c]));
}

void sow_h_sigmoid(const SowT *a, SowT *o) {
    long long n = a->bytes / 2;
    k_sigmoid<<<GRID(n), 256>>>((const __half *)a->ptr, (__half *)o->ptr, n);
    SOW_OK(cudaGetLastError());
}
void sow_h_tanh(const SowT *a, SowT *o) {
    long long n = a->bytes / 2;
    k_tanh<<<GRID(n), 256>>>((const __half *)a->ptr, (__half *)o->ptr, n);
    SOW_OK(cudaGetLastError());
}
void sow_h_softplus_neg(const SowT *a, SowT *o) {
    long long n = a->bytes / 2;
    k_softplus_neg<<<GRID(n), 256>>>((const __half *)a->ptr, (__half *)o->ptr, n);
    SOW_OK(cudaGetLastError());
}
void sow_h_relu2(const SowT *a, SowT *o) {
    long long n = a->bytes / 2;
    k_relu2<<<GRID(n), 256>>>((const __half *)a->ptr, (__half *)o->ptr, n);
    SOW_OK(cudaGetLastError());
}
void sow_h_timeshift_sub(const SowT *x, SowT *o, int B, int T, int C) {
    long long n = (long long)B * T * C;
    k_timeshift_sub<<<GRID(n), 256>>>((const __half *)x->ptr, (__half *)o->ptr, B, T, C);
    SOW_OK(cudaGetLastError());
}
void sow_h_mix(const SowT *x, const SowT *xx, const SowT *coef, SowT *o, int C) {
    long long n = x->bytes / 2;
    k_mix<<<GRID(n), 256>>>((const __half *)x->ptr, (const __half *)xx->ptr,
                            (const __half *)coef->ptr, (__half *)o->ptr, n, C);
    SOW_OK(cudaGetLastError());
}

/* --------------------------------------------------------------- L2 norm */

/* F.normalize(kk.view(B,T,H,N), dim=-1, p=2): one row of N elements per head. */
__global__ void k_l2norm(const __half *__restrict__ a, __half *__restrict__ o,
                         int rows, int N) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const __half *ap = a + (size_t)r * N;
    float s = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) { float v = lh(ap[i]); s += v * v; }
    __shared__ float sh_[128];
    sh_[threadIdx.x] = s;
    __syncthreads();
    for (int k = blockDim.x / 2; k > 0; k >>= 1) {
        if (threadIdx.x < k) sh_[threadIdx.x] += sh_[threadIdx.x + k];
        __syncthreads();
    }
    /* torch's eps defaults to 1e-12 */
    float inv = 1.0f / sqrtf(sh_[0] + 1e-12f);
    for (int i = threadIdx.x; i < N; i += blockDim.x)
        o[(size_t)r * N + i] = sh(lh(ap[i]) * inv);
}

void sow_h_l2norm(const SowT *a, SowT *o, int rows, int N) {
    int threads = 32;
    while (threads < N && threads < 256) threads <<= 1;
    k_l2norm<<<rows, threads>>>((const __half *)a->ptr, (__half *)o->ptr, rows, N);
    SOW_OK(cudaGetLastError());
}

/* -------------------------------------------------------------- LayerNorm */

/* torch.nn.LayerNorm over the last dim, fp32 accumulation. */
__global__ void k_layernorm(const __half *__restrict__ a, const __half *__restrict__ w,
                            const __half *__restrict__ b, __half *__restrict__ o,
                            int rows, int C) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const __half *ap = a + (size_t)r * C;
    __shared__ float sh_[256];
    float s = 0.0f, s2 = 0.0f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        float v = lh(ap[i]);
        s += v;
        s2 += v * v;
    }
    sh_[threadIdx.x] = s;
    __syncthreads();
    for (int k = blockDim.x / 2; k > 0; k >>= 1) {
        if (threadIdx.x < k) sh_[threadIdx.x] += sh_[threadIdx.x + k];
        __syncthreads();
    }
    float mean = sh_[0] / C;
    __syncthreads();
    sh_[threadIdx.x] = s2;
    __syncthreads();
    for (int k = blockDim.x / 2; k > 0; k >>= 1) {
        if (threadIdx.x < k) sh_[threadIdx.x] += sh_[threadIdx.x + k];
        __syncthreads();
    }
    float var = sh_[0] / C - mean * mean;
    float inv = rsqrtf(var + 1e-5f);        /* LayerNorm eps default */
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        float v = (lh(ap[i]) - mean) * inv;
        if (w) v *= lh(w[i]);
        if (b) v += lh(b[i]);
        o[(size_t)r * C + i] = sh(v);
    }
}

void sow_layernorm(const SowT *a, const SowT *w, const SowT *b, SowT *o, int rows, int C) {
    int threads = 32;
    while (threads < C && threads < 256) threads <<= 1;
    k_layernorm<<<rows, threads>>>((const __half *)a->ptr,
                                   w ? (const __half *)w->ptr : nullptr,
                                   b ? (const __half *)b->ptr : nullptr,
                                   (__half *)o->ptr, rows, C);
    SOW_OK(cudaGetLastError());
}

/* --------------------------------------------------------------- GroupNorm */

/* nn.GroupNorm(H, C, eps=64e-5) with group size N = C/H: each group of N
 * contiguous channels is normalised on its own. Note the eps is 64e-5, not the
 * 1e-5 LayerNorm uses -- the reference picks a much larger floor here because
 * ln_x sees the raw recurrence output. */
__global__ void k_groupnorm(const __half *__restrict__ a, const __half *__restrict__ w,
                            const __half *__restrict__ b, __half *__restrict__ o,
                            int rows, int C, int H) {
    int N = C / H;
    int r = blockIdx.y, g = blockIdx.x;
    if (r >= rows) return;
    const __half *ap = a + (size_t)r * C + (size_t)g * N;
    __shared__ float sh_[256];
    float s = 0.0f, s2 = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        float v = lh(ap[i]);
        s += v;
        s2 += v * v;
    }
    sh_[threadIdx.x] = s;
    __syncthreads();
    for (int k = blockDim.x / 2; k > 0; k >>= 1) {
        if (threadIdx.x < k) sh_[threadIdx.x] += sh_[threadIdx.x + k];
        __syncthreads();
    }
    float mean = sh_[0] / N;
    __syncthreads();
    sh_[threadIdx.x] = s2;
    __syncthreads();
    for (int k = blockDim.x / 2; k > 0; k >>= 1) {
        if (threadIdx.x < k) sh_[threadIdx.x] += sh_[threadIdx.x + k];
        __syncthreads();
    }
    float var = sh_[0] / N - mean * mean;
    float inv = rsqrtf(var + 64e-5f);
    int base = g * N;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        float v = (lh(ap[i]) - mean) * inv;
        if (w) v *= lh(w[base + i]);
        if (b) v += lh(b[base + i]);
        o[(size_t)r * C + base + i] = sh(v);
    }
}

void sow_groupnorm(const SowT *a, const SowT *w, const SowT *b, SowT *o,
                   int rows, int C, int H) {
    int N = C / H;
    int threads = 32;
    while (threads < N && threads < 256) threads <<= 1;
    dim3 grd(H, rows);
    k_groupnorm<<<grd, threads>>>((const __half *)a->ptr,
                                  w ? (const __half *)w->ptr : nullptr,
                                  b ? (const __half *)b->ptr : nullptr,
                                  (__half *)o->ptr, rows, C, H);
    SOW_OK(cudaGetLastError());
}

/* ------------------------------------------------------- row-vector fusion */

/* out = a + vec[c]  (bias broadcast along the last dim) */
__global__ void k_rowvec_add(const __half *__restrict__ a, const __half *__restrict__ vec,
                             __half *__restrict__ o, long long n, int C) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = sh(lh(a[i]) + lh(vec[i % C]));
}
/* out = a * vec[c] */
__global__ void k_rowvec_mul(const __half *__restrict__ a, const __half *__restrict__ vec,
                             __half *__restrict__ o, long long n, int C) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = sh(lh(a[i]) * lh(vec[i % C]));
}
/* out = a + (b - a)*w[c] -- the v_first mixing of SowTimeMix */
__global__ void k_lerp(const __half *__restrict__ a, const __half *__restrict__ b,
                       const __half *__restrict__ w, __half *__restrict__ o,
                       long long n, int C) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float av = lh(a[i]), bv = lh(b[i]), wv = lh(w[i % C]);
    o[i] = sh(av + (bv - av) * wv);
}
/* out = k * (1 + (a-1)*k_a[c]) -- the per-channel key scaling of SowTimeMix */
__global__ void k_kai(const __half *__restrict__ k, const __half *__restrict__ a,
                      const __half *__restrict__ ka, __half *__restrict__ o,
                      long long n, int C) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float av = lh(a[i]), kav = lh(ka[i % C]);
    o[i] = sh(lh(k[i]) * (1.0f + (av - 1.0f) * kav));
}
/* The r_k term: out[r, h*N+n] = (sum_n r*k*r_k) * v. One block per (row, head). */
__global__ void k_rk_term(const __half *__restrict__ r, const __half *__restrict__ k,
                          const __half *__restrict__ rk, const __half *__restrict__ v,
                          __half *__restrict__ o, int rows, int H, int N) {
    int h = blockIdx.x, row = blockIdx.y;
    if (row >= rows) return;
    size_t base = (size_t)row * H * N + (size_t)h * N;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x)
        acc += lh(r[base + i]) * lh(k[base + i]) * lh(rk[(size_t)h * N + i]);
    __shared__ float sh_[128];
    sh_[threadIdx.x] = acc;
    __syncthreads();
    for (int t = blockDim.x / 2; t > 0; t >>= 1) {
        if (threadIdx.x < t) sh_[threadIdx.x] += sh_[threadIdx.x + t];
        __syncthreads();
    }
    /* r_k is [H, N] over the whole sequence, so the sum is over the head only --
     * matching (r*k*r_k).sum(dim=-1, keepdim=True) with r_k broadcast over T. */
    for (int i = threadIdx.x; i < N; i += blockDim.x)
        o[base + i] = sh(lh(v[base + i]) * sh_[0]);
}

void sow_h_rowvec_add(const SowT *a, const SowT *vec, SowT *o, int C) {
    long long n = a->bytes / 2;
    k_rowvec_add<<<GRID(n), 256>>>((const __half *)a->ptr, (const __half *)vec->ptr,
                                   (__half *)o->ptr, n, C);
    SOW_OK(cudaGetLastError());
}
void sow_h_rowvec_mul(const SowT *a, const SowT *vec, SowT *o, int C) {
    long long n = a->bytes / 2;
    k_rowvec_mul<<<GRID(n), 256>>>((const __half *)a->ptr, (const __half *)vec->ptr,
                                   (__half *)o->ptr, n, C);
    SOW_OK(cudaGetLastError());
}
void sow_h_lerp(const SowT *a, const SowT *b, const SowT *w, SowT *o, int C) {
    long long n = a->bytes / 2;
    k_lerp<<<GRID(n), 256>>>((const __half *)a->ptr, (const __half *)b->ptr,
                             (const __half *)w->ptr, (__half *)o->ptr, n, C);
    SOW_OK(cudaGetLastError());
}
void sow_h_kai(const SowT *k, const SowT *a, const SowT *ka, SowT *o, int C) {
    long long n = k->bytes / 2;
    k_kai<<<GRID(n), 256>>>((const __half *)k->ptr, (const __half *)a->ptr,
                            (const __half *)ka->ptr, (__half *)o->ptr, n, C);
    SOW_OK(cudaGetLastError());
}
void sow_h_rk_term(const SowT *r, const SowT *k, const SowT *rk, const SowT *v,
                   SowT *o, int rows, int H, int N) {
    int threads = 32;
    while (threads < N && threads < 256) threads <<= 1;
    dim3 grd(H, rows);
    k_rk_term<<<grd, threads>>>((const __half *)r->ptr, (const __half *)k->ptr,
                                (const __half *)rk->ptr, (const __half *)v->ptr,
                                (__half *)o->ptr, rows, H, N);
    SOW_OK(cudaGetLastError());
}

/* --------------------------------------------------------------- embedding */

/* Row gather: out[i, :] = table[idx[i], :]. Doing this on the device matters --
 * the obvious host version has to round-trip the whole [V,C] fp16 table (670 MB
 * at 13B) every step to copy B*T rows out of it. */
__global__ void k_embed_gather(const __half *__restrict__ tbl, const int *__restrict__ idx,
                               __half *__restrict__ out, long long rows, int C) {
    long long i = (long long)blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= rows) return;
    int v = idx[i];
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < C; c += gridDim.x * blockDim.x)
        out[i * C + c] = tbl[(size_t)v * C + c];
}

void sow_h_embed_gather(const SowT *table, const SowT *idx, SowT *out, int rows, int C) {
    dim3 blk(128, 4);
    dim3 grd(4, (unsigned)((rows + 3) / 4));
    k_embed_gather<<<grd, blk>>>((const __half *)table->ptr, (const int *)idx->ptr,
                                 (__half *)out->ptr, rows, C);
    SOW_OK(cudaGetLastError());
}

/* fp32 parameter vectors are stored for the optimiser's sake; the block math is
 * fp16, so cast them once at init rather than per step. */
void sow_f32vec_to_f16(const SowT *src, SowT *dst) { sow_cast(src, dst); }
