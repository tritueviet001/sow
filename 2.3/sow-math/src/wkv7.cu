// sow-math 2.2 — WKV-7 fp32 recurrence kernels (port of cuda/sow_recurrence_cuda.cu).
#include "wkv7.h"
#include <cstdio>

namespace sow {

// ---- forward --------------------------------------------------------------
template <int N, int CHUNK>
__global__ void wkv7_fwd(int T, int H,
    const float* __restrict__ w_, const float* __restrict__ q_, const float* __restrict__ k_,
    const float* __restrict__ v_, const float* __restrict__ a_, const float* __restrict__ b_,
    float* __restrict__ y_, float* __restrict__ s_, float* __restrict__ sa_) {
  int bb = blockIdx.y, hh = blockIdx.x, i = threadIdx.x;
  float state[N] = {0};
  __shared__ float q[N], k[N], w[N], a[N], b[N];

  for (int t = 0; t < T; t++) {
    int64_t ind = (int64_t)bb * T * H * N + (int64_t)t * H * N + hh * N + i;
    __syncthreads();
    q[i] = q_[ind];
    w[i] = __expf(-__expf(w_[ind]));
    k[i] = k_[ind];
    a[i] = a_[ind];
    b[i] = b_[ind];
    __syncthreads();

    float sa = 0;
#pragma unroll
    for (int j = 0; j < N; j++) sa += a[j] * state[j];
    sa_[ind] = sa;

    float vv = v_[ind];
    float y = 0;
#pragma unroll
    for (int j = 0; j < N; j++) {
      float& s = state[j];
      s = s * w[j] + sa * b[j] + k[j] * vv;
      y += s * q[j];
    }
    y_[ind] = y;

    if ((t + 1) % CHUNK == 0) {
      int64_t base = ((int64_t)bb * H + hh) * (T / CHUNK) * N * N + (t / CHUNK) * N * N + i;
#pragma unroll
      for (int j = 0; j < N; j++) s_[base + j * N] = state[j];
    }
  }
}

// ---- backward -------------------------------------------------------------
template <int N, int CHUNK>
__global__ void wkv7_bwd(int T, int H,
    const float* __restrict__ w_, const float* __restrict__ q_, const float* __restrict__ k_,
    const float* __restrict__ v_, const float* __restrict__ a_, const float* __restrict__ b_,
    const float* __restrict__ dy_, const float* __restrict__ s_, const float* __restrict__ sa_,
    float* __restrict__ dw_, float* __restrict__ dq_, float* __restrict__ dk_,
    float* __restrict__ dv_, float* __restrict__ da_, float* __restrict__ db_) {
  int bb = blockIdx.y, hh = blockIdx.x, i = threadIdx.x;
  float stateT[N] = {0}, dstate[N] = {0}, dstateT[N] = {0};
  __shared__ float w[N], q[N], k[N], v[N], a[N], b[N], dy[N], sa[N], dSb_shared[N];
  float qi, wi, ki, ai, bi, dyi;

  for (int t = T - 1; t >= 0; t--) {
    int64_t ind = (int64_t)bb * T * H * N + (int64_t)t * H * N + hh * N + i;
    __syncthreads();
    q[i] = qi = q_[ind];
    float wi_fac = -__expf(w_[ind]);
    w[i] = wi = __expf(wi_fac);
    k[i] = ki = k_[ind];
    a[i] = ai = a_[ind];
    b[i] = bi = b_[ind];
    v[i] = v_[ind];
    dy[i] = dyi = dy_[ind];
    sa[i] = sa_[ind];
    __syncthreads();

    if ((t + 1) % CHUNK == 0) {
      int64_t base = ((int64_t)bb * H + hh) * (T / CHUNK) * N * N + (t / CHUNK) * N * N + i * N;
#pragma unroll
      for (int j = 0; j < N; j++) stateT[j] = s_[base + j];
    }

    float dq = 0;
#pragma unroll
    for (int j = 0; j < N; j++) dq += stateT[j] * dy[j];
    dq_[ind] = dq;

    float iwi = 1.0f / wi;
#pragma unroll
    for (int j = 0; j < N; j++) {
      stateT[j] = (stateT[j] - ki * v[j] - bi * sa[j]) * iwi;
      dstate[j] += dyi * q[j];
      dstateT[j] += qi * dy[j];
    }

    float dw = 0, dk = 0, dv = 0, db = 0, dSb = 0;
#pragma unroll
    for (int j = 0; j < N; j++) {
      dw += dstateT[j] * stateT[j];
      dk += dstateT[j] * v[j];
      dv += dstate[j] * k[j];
      dSb += dstate[j] * b[j];
      db += dstateT[j] * sa[j];
    }
    dw_[ind] = dw * wi * wi_fac;
    dk_[ind] = dk;
    dv_[ind] = dv;
    db_[ind] = db;

    __syncthreads();
    dSb_shared[i] = dSb;
    __syncthreads();

    float da = 0;
#pragma unroll
    for (int j = 0; j < N; j++) da += stateT[j] * dSb_shared[j];
    da_[ind] = da;

#pragma unroll
    for (int j = 0; j < N; j++) {
      dstate[j] = dstate[j] * w[j] + dSb * a[j];
      dstateT[j] = dstateT[j] * wi + ai * dSb_shared[j];
    }
  }
}

#define SOW_WKV7_CASE(NN, CH)                                                        \
  if (N == NN && chunk == CH) {                                                      \
    dim3 grid(H, B), blk(NN);                                                        \
    wkv7_fwd<NN, CH><<<grid, blk>>>(T, H, w, q, k, v, a, b, y, s, sa);               \
    return;                                                                          \
  }
#define SOW_WKV7_CASE_B(NN, CH)                                                      \
  if (N == NN && chunk == CH) {                                                      \
    dim3 grid(H, B), blk(NN);                                                        \
    wkv7_bwd<NN, CH><<<grid, blk>>>(T, H, w, q, k, v, a, b, dy, s, sa, dw, dq, dk,   \
                                    dv, da, db);                                     \
    return;                                                                          \
  }

// PLAN §12.6 mục 4: hỏi driver thay vì tính tay từ cột `registers` của ptxas. Block đúng N thread
// (`blk(NN)` ở SOW_WKV7_CASE), nên occupancy là chuyện của register và shared memory, không của T.
#define SOW_WKV7_OCC(NN, CH)                                                                          \
  if (N == NN && chunk == CH) {                                                                       \
    cudaFuncAttributes fa, ba; int fb = 0, bb = 0;                                                    \
    cudaError_t e = cudaFuncGetAttributes(&fa, wkv7_fwd<NN, CH>);                                      \
    if (!e) e = cudaFuncGetAttributes(&ba, wkv7_bwd<NN, CH>);                                          \
    if (!e) e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&fb, wkv7_fwd<NN, CH>, NN, 0);          \
    if (!e) e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bb, wkv7_bwd<NN, CH>, NN, 0);          \
    if (e) { cudaGetLastError(); return false; }                                                       \
    out.fwd_blocks = fb;  out.bwd_blocks = bb;                                                         \
    out.fwd_regs = fa.numRegs;  out.bwd_regs = ba.numRegs;                                              \
    out.fwd_local = fa.localSizeBytes;  out.bwd_local = ba.localSizeBytes;                              \
    out.fwd_smem = fa.sharedSizeBytes;  out.bwd_smem = ba.sharedSizeBytes;                               \
    return true;                                                                                       \
  }

bool wkv7_occupancy(int N, int chunk, Wkv7Occ& out) {
  SOW_WKV7_OCC(64, 16)
  SOW_WKV7_OCC(8, 16)  SOW_WKV7_OCC(8, 8)
  SOW_WKV7_OCC(4, 16)  SOW_WKV7_OCC(4, 8)
  return false;
}

bool wkv7_supported(int N, int chunk) {
  return (N == 64 && chunk == 16) || (N == 8 && (chunk == 16 || chunk == 8)) ||
         (N == 4 && (chunk == 16 || chunk == 8));
}

void wkv7_forward(int B, int T, int H, int N, int chunk,
                  const float* w, const float* q, const float* k, const float* v,
                  const float* a, const float* b, float* y, float* s, float* sa) {
  SOW_WKV7_CASE(64, 16)
  SOW_WKV7_CASE(8, 16) SOW_WKV7_CASE(8, 8)
  SOW_WKV7_CASE(4, 16) SOW_WKV7_CASE(4, 8)
  fprintf(stderr, "wkv7_forward: unsupported (N=%d,chunk=%d)\n", N, chunk); abort();
}

void wkv7_backward(int B, int T, int H, int N, int chunk,
                   const float* w, const float* q, const float* k, const float* v,
                   const float* a, const float* b, const float* dy, const float* s,
                   const float* sa, float* dw, float* dq, float* dk, float* dv,
                   float* da, float* db) {
  SOW_WKV7_CASE_B(64, 16)
  SOW_WKV7_CASE_B(8, 16) SOW_WKV7_CASE_B(8, 8)
  SOW_WKV7_CASE_B(4, 16) SOW_WKV7_CASE_B(4, 8)
  fprintf(stderr, "wkv7_backward: unsupported (N=%d,chunk=%d)\n", N, chunk); abort();
}

} // namespace sow
