/* Chunked cross-entropy + the L2Wrap-equivalent auxiliary loss.
 *
 * Mirrors sow_math_train.py::chunked_ce_loss: the logits are produced in row
 * chunks so a [B*T, V] fp16 logit tensor (V = 65536) never has to exist whole,
 * and the L2Wrap term 0.5e-4 * max_logit^2 is summed alongside the CE.
 *
 * The CE itself runs in fp32 even though the logits are fp16: logsumexp over
 * 65536 values accumulated in fp16 would lose the small-probability tail that
 * this loss is mostly made of.
 */
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>

#include "sow.h"
#include "kernels.h"

__device__ static inline float lh2(const __half h) { return __half2float(h); }

/* One block per row: max, then sum(exp(x-max)), then ce = log(sumexp)+max-logit[t].
 * Also accumulates the L2Wrap term for the row's max logit. */
__global__ void k_ce_rows(const __half *__restrict__ logits, const int *__restrict__ targets,
                          float *__restrict__ out, int rows, int V, float l2_coef) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const __half *lp = logits + (size_t)r * V;

    __shared__ float sh_[256];
    float mx = -1e30f;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        float v = lh2(lp[i]);
        if (v > mx) mx = v;
    }
    sh_[threadIdx.x] = mx;
    __syncthreads();
    for (int k = blockDim.x / 2; k > 0; k >>= 1) {
        if (threadIdx.x < k && sh_[threadIdx.x + k] > sh_[threadIdx.x])
            sh_[threadIdx.x] = sh_[threadIdx.x + k];
        __syncthreads();
    }
    mx = sh_[0];

    float s = 0.0f;
    for (int i = threadIdx.x; i < V; i += blockDim.x) s += __expf(lh2(lp[i]) - mx);
    __syncthreads();
    sh_[threadIdx.x] = s;
    __syncthreads();
    for (int k = blockDim.x / 2; k > 0; k >>= 1) {
        if (threadIdx.x < k) sh_[threadIdx.x] += sh_[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float lse = logf(sh_[0]) + mx;
        float t = lh2(lp[targets[r]]);
        out[r] = (lse - t) + l2_coef * (mx * mx);
    }
}

/* Sums the per-row losses of a chunk (and reuses the scratch as a reduction). */
__global__ void k_sum_rows(const float *__restrict__ in, float *__restrict__ out, int n) {
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += in[i];
    __shared__ float sh_[256];
    sh_[threadIdx.x] = s;
    __syncthreads();
    for (int k = blockDim.x / 2; k > 0; k >>= 1) {
        if (threadIdx.x < k) sh_[threadIdx.x] += sh_[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[0] = sh_[0];
}

float sow_chunked_ce(const SowT *hidden, const SowT *head_codes,
                     const int *targets, int BT, int C, int V, int ce_chunk,
                     SowT *logits, SowT *rowloss) {
    float total = 0.0f;
    /* head_codes is [V, C]; the chunked GEMM is logits[s:e] = hidden[s:e] @ codes^T */
    for (int s = 0; s < BT; s += ce_chunk) {
        int e = s + ce_chunk < BT ? s + ce_chunk : BT;
        int rows = e - s;
        SowT hsub = *hidden;            /* view into the flat [BT, C] */
        hsub.ne[0] = rows;
        hsub.ptr = (char *)hidden->ptr + (size_t)s * C * 2;

        SowT lsub = *logits;
        lsub.ne[0] = rows;
        sow_gemm_f16(&hsub, C, 0, head_codes, C, 1, &lsub, rows, V, C, 1.0f, 0.0f);
        SOW_OK(cudaGetLastError());

        k_ce_rows<<<rows, 256>>>((const __half *)lsub.ptr, targets + s,
                                 (float *)rowloss->ptr, rows, V, 0.5e-4f);
        SOW_OK(cudaGetLastError());
        /* Reduce into rowloss itself: the single block reads every element before
         * it writes element 0, so in == out is safe and no extra buffer is needed. */
        k_sum_rows<<<1, 256>>>((const float *)rowloss->ptr, (float *)rowloss->ptr, rows);
        SOW_OK(cudaGetLastError());
        float part = 0.0f;
        SOW_OK(cudaMemcpy(&part, rowloss->ptr, sizeof(float), cudaMemcpyDeviceToHost));
        total += part;
    }
    return total / (float)BT;
}
