// sow-math 2.2 — WKV-7 (fp32 reference recurrence), ported verbatim from
// 2.1/sow-math/cuda/sow_recurrence_cuda.cu. Templated on head size N and chunk.
#ifndef SOW_WKV7_H
#define SOW_WKV7_H
#include <cuda_runtime.h>
#include <cstdint>

namespace sow {

// Raw launcher: all buffers device fp32, shapes [B,T,H,N] contiguous.
// y, sa are [B,T,H,N]; s is [B,H,(T/chunk),N,N]. chunk divides T.
bool wkv7_supported(int N, int chunk);
void wkv7_forward(int B, int T, int H, int N, int chunk,
                  const float* w, const float* q, const float* k, const float* v,
                  const float* a, const float* b, float* y, float* s, float* sa);
void wkv7_backward(int B, int T, int H, int N, int chunk,
                   const float* w, const float* q, const float* k, const float* v,
                   const float* a, const float* b, const float* dy, const float* s,
                   const float* sa, float* dw, float* dq, float* dk, float* dv,
                   float* da, float* db);

} // namespace sow
#endif
