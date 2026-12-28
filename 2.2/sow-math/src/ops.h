// sow-math 2.2 — autograd ops for the fp32-eager RWKV-7 / BitNet path.
#ifndef SOW_OPS_H
#define SOW_OPS_H
#include "core.h"

namespace sow {

// --- elementwise / broadcast ----------------------------------------------
Tensor* tadd(Tensor* a, Tensor* b);            // same shape
Tensor* tsub(Tensor* a, Tensor* b);            // same shape
Tensor* badd_vec(Tensor* a, Tensor* v);        // a[...,C] + v[C]
Tensor* mul(Tensor* a, Tensor* b);             // same shape (elementwise)
Tensor* mul_vec(Tensor* a, Tensor* v);         // a[...,C] * v[C]
Tensor* scale(Tensor* a, float s);             // s * a

// --- unary -----------------------------------------------------------------
Tensor* tsigmoid(Tensor* a);
Tensor* ttanh(Tensor* a);
Tensor* softplus_neg_05(Tensor* a);           // -softplus(-a) - 0.5   (the fp32 decay map)
Tensor* relu_sq(Tensor* a);                    // relu(a)^2

// --- shapes ---------------------------------------------------------------
Tensor* tview(Tensor* a, std::vector<int64_t> shape);   // data-sharing reshape
Tensor* time_shift(Tensor* x, Tensor* mix);             // x + (shift(x)-x)*mix  (mix[C]) -> fwd for time/channel mix
Tensor* l2norm_head(Tensor* k, Tensor* k_k, int B, int T, int H, int N); // kk = normalize(k*k_k, head N); out kk [B,T,C]

// --- linear algebra --------------------------------------------------------
Tensor* linear(Tensor* x, Tensor* W);                   // y = x @ W^T   (W [out,in], plain fp32)
Tensor* matmul(Tensor* A, Tensor* B);                   // C = A @ B     (2-D)
Tensor* ternary_linear(Tensor* x, Tensor* W);           // STE BitNet GEMM: y = actquant(x) @ ternary(W)^T

// --- norms ---------------------------------------------------------------
Tensor* layernorm(Tensor* x, Tensor* w, Tensor* b, float eps = 1e-5f);           // x:[...,C]
Tensor* groupnorm(Tensor* x, Tensor* w, Tensor* b, int groups, float eps);       // x:[B,T,C]

// --- recurrence (WKV-7, fp32 reference) ----------------------------------
// r,w,k,v,a,b : [B,T,H,N] contiguous fp32. Returns y [B,T,H,N] fp32.
Tensor* recurrence(Tensor* r, Tensor* w, Tensor* k, Tensor* v, Tensor* a, Tensor* b,
                   int B, int T, int H, int N, int chunk);

// r_k value-residual: out[b,t,h,j] = v[b,t,h,j] * sum_m r*k*rk[m].  r,k,v:[B,T,H,N] rk:[H,N].
Tensor* rk_residual(Tensor* r, Tensor* k, Tensor* v, Tensor* rk, int B, int T, int H, int N);

// delta-rule key transform: out = k * (1 + (a-1)*k_a).  k,a:[...,C]  k_a:[C] -> [...,C]
Tensor* k_transform(Tensor* k, Tensor* a, Tensor* k_a);

// --- cross entropy + L2Wrap over the last (vocab) dim --------------------
// hidden [rows,C], head_W [V,C], targets [rows] (int ids on host), loss scalar.
Tensor* ce_l2wrap(Tensor* hidden, Tensor* head_W, const int64_t* targets_host, int64_t rows,
                  int64_t V, int64_t chunk);

// --- misc ----------------------------------------------------------------
void init_device(int device_id);
Tensor* param_from_host(std::vector<int64_t> shape, const float* host); // leaf, requires grad
// embedding: gather rows of table[V,C] by ids[n] -> [n,C]; backward scatter-adds into table.
Tensor* embed(Tensor* table, const int64_t* ids_host, int64_t n);

} // namespace sow

#endif
