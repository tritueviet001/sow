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

// --- int8 master (PLAN 12.2 P3 item 1) ------------------------------------
// A cheaper place to keep the fp32 master of the ternary matrices: one int8 code per parameter plus
// one fp32 scale per ROW (absmax/127, the SowQW layout of 2.0/sow-math-c). The ternary projection
// stays exactly where it is -- forward time, in wternary, on the decoded master -- so the GEMM and
// every consumer of Weff are untouched. encode is a projection: encode(decode(x)) == x bit for bit,
// which is what makes a save/load round trip and a zero-magnitude step change nothing.
// `sr` adds the dither that stops a SUB-QUANTUM update from vanishing (PLAN 12.2 P3 item 2): the code
// becomes round(v/s - d) with d a fixed hash of the element index, in (-0,5, +0,5). Deterministic
// rather than time-random on purpose -- the decoded values sit on the UNdithered grid, so |d| < 0,5
// still gives round(q - d) == q and the projection above stays byte-exact, which is what lets a resume
// and an lr=0 step be checked on bytes with SR turned on.
void tern8_encode(Tensor* W, const float* src, bool sr = false);
void tern8_quantize(Tensor* W);                       // from the leaf's own fp32, and free it
void tern8_decode(const Tensor* W, float* dst);       // codes+scale -> device fp32 [W->numel]
// Row-range versions (PLAN 12.2 P3 item 2b): scale = absmax(row)/127 is derived per row, so a slice of
// rows requantises from exactly the data it owns — that locality is what makes item 2b legal at all.
// The dither is a hash of the ABSOLUTE element index, so a slice quantises identically to the whole.
void tern8_encode_rows(Tensor* W, const float* src, int64_t row0, int64_t nrows, bool sr = false);
void tern8_decode_rows(const Tensor* W, float* dst, int64_t row0, int64_t nrows);
// The optimizer write-back asks for the dither through this rather than through a Config: muon.cu and
// adamw.cu are called from inside the step loop and have no Config in scope, and it is set before the
// fork exactly like pin_h2d, so both ranks quantise the same way by construction.
void set_tern8_sr(bool on);
bool tern8_sr();
// The two host-side paths a checkpoint needs: an fp32 payload arriving at a leaf that already
// stores codes, and codes leaving as an fp32 payload for a reader that predates P3. Both stage
// through one device buffer of the largest matrix seen, outside the arena ledger on purpose — a
// save must not show up in `arena_peak`.
void tern8_load_host(Tensor* W, const float* host);
void tern8_to_host(const Tensor* W, float* host);

// --- grad stream (PLAN 12.2 P3 item 2b-i) ----------------------------------
// `bwd_tern` normally hands the whole dW to `accum_grad`, which is where the 4 B/param accumulator is
// born and stays for the rest of the run. Streaming computes dW for `chunk_rows` rows at a time and
// gives each slice to the optimizer immediately, so nothing is kept: the leaf carries no grad buffer
// at all (`Tensor::streamed`, set by ternary_linear, read by accum_grad).
//
// The consumer is a function pointer rather than a call into adamw.cu because ops.cu sits BELOW the
// optimizers: an elementwise update is all a slice needs, and it is the optimizer that owns lr, wd,
// the m/v state and the clip scale. train.cu registers it before the fork, like pin_h2d and sr.
typedef void (*GradStreamFn)(Tensor* W, const float* dW, int64_t row0, int64_t nrows);
void set_grad_stream(bool on, int64_t chunk_rows, GradStreamFn fn);
bool grad_stream();                 // knob on AND a consumer registered: what ternary_linear marks on
int64_t grad_stream_rows();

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
