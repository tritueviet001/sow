// sow-math 2.2 — autograd ops implementation (fp32 eager path).
#include "ops.h"
#include "wkv7.h"
#include <cuda_runtime.h>
#include <cmath>
#include <algorithm>

namespace sow {

// ===========================================================================
// device helpers
// ===========================================================================
#define LAUNCH(n) dim3((int)(((n) + 255) / 256), 1)

__device__ __forceinline__ float sigmoidf_(float x){ return 1.f/(1.f+__expf(-x)); }

// ---- unary forward/backward ----
__global__ void k_sig_f(const float*a,float*o,int64_t n){int64_t i=blockIdx.x*(int64_t)blockDim.x+threadIdx.x;if(i<n)o[i]=sigmoidf_(a[i]);}
__global__ void k_sig_b(const float*g,const float*o,float*d,int64_t n){int64_t i=blockIdx.x*(int64_t)blockDim.x+threadIdx.x;if(i<n)d[i]=g[i]*o[i]*(1.f-o[i]);}
__global__ void k_tanh_f(const float*a,float*o,int64_t n){int64_t i=blockIdx.x*(int64_t)blockDim.x+threadIdx.x;if(i<n)o[i]=tanhf(a[i]);}
__global__ void k_tanh_b(const float*g,const float*o,float*d,int64_t n){int64_t i=blockIdx.x*(int64_t)blockDim.x+threadIdx.x;if(i<n){float t=o[i];d[i]=g[i]*(1.f-t*t);}}
__global__ void k_spn_f(const float*a,float*o,int64_t n){int64_t i=blockIdx.x*(int64_t)blockDim.x+threadIdx.x;if(i<n){float x=a[i];o[i]=-__logf(1.f+__expf(-x))-0.5f;}}  // -softplus(-a)-0.5 = log(sigmoid(a))-0.5
__global__ void k_spn_b(const float*g,const float*a,float*d,int64_t n){int64_t i=blockIdx.x*(int64_t)blockDim.x+threadIdx.x;if(i<n){d[i]=g[i]*sigmoidf_(-a[i]);}}
__global__ void k_relu2_f(const float*a,float*o,int64_t n){int64_t i=blockIdx.x*(int64_t)blockDim.x+threadIdx.x;if(i<n){float r=fmaxf(a[i],0.f);o[i]=r*r;}}
__global__ void k_relu2_b(const float*g,const float*a,float*d,int64_t n){int64_t i=blockIdx.x*(int64_t)blockDim.x+threadIdx.x;if(i<n){d[i]=g[i]*2.f*fmaxf(a[i],0.f);}}

// ---- binary same shape ----
__global__ void k_addf(const float*a,const float*b,float*o,int64_t n){int64_t i=blockIdx.x*(int64_t)blockDim.x+threadIdx.x;if(i<n)o[i]=a[i]+b[i];}
__global__ void k_subf(const float*a,const float*b,float*o,int64_t n){int64_t i=blockIdx.x*(int64_t)blockDim.x+threadIdx.x;if(i<n)o[i]=a[i]-b[i];}
__global__ void k_mulf(const float*a,const float*b,float*o,int64_t n){int64_t i=blockIdx.x*(int64_t)blockDim.x+threadIdx.x;if(i<n)o[i]=a[i]*b[i];}
__global__ void k_scalef(const float*a,float*o,int64_t n,float s){int64_t i=blockIdx.x*(int64_t)blockDim.x+threadIdx.x;if(i<n)o[i]=s*a[i];}
// da=g*b, db=g*a
__global__ void k_mul_b(const float*g,const float*a,const float*b,float*da,float*db,int64_t n){int64_t i=blockIdx.x*(int64_t)blockDim.x+threadIdx.x;if(i<n){da[i]=g[i]*b[i];db[i]=g[i]*a[i];}}

// ---- binary with trailing-vector operand ----
__global__ void k_baddv_f(const float*a,const float*v,float*o,int64_t n,int64_t Cv){int64_t i=blockIdx.x*(int64_t)blockDim.x+threadIdx.x;if(i<n)o[i]=a[i]+v[i%Cv];}
__global__ void k_bmulv_f(const float*a,const float*v,float*o,int64_t n,int64_t Cv){int64_t i=blockIdx.x*(int64_t)blockDim.x+threadIdx.x;if(i<n)o[i]=a[i]*v[i%Cv];}
__global__ void k_bmulv_b(const float*g,const float*a,const float*v,float*da,int64_t n,int64_t Cv){int64_t i=blockIdx.x*(int64_t)blockDim.x+threadIdx.x;if(i<n)da[i]=g[i]*v[i%Cv];}
// partial vec grad: partial[b][c] += sum_t g*(a) ... accumulate over leading -> we reduce full g*a later
__global__ void k_axpyv(const float*g,const float*v,float*acc,int64_t n,int64_t Cv){int64_t i=blockIdx.x*(int64_t)blockDim.x+threadIdx.x;if(i<n)atomicAdd(&acc[i%Cv], g[i]*v[i%Cv]);}

static Node* new_node(Tensor* out, std::vector<Tensor*> ins, void(*fn)(Node*)) {
  Node* n = new Node(); n->out = out; n->ins = std::move(ins); n->fn = fn;
  return register_node(n);
}
static Tensor* mk(std::vector<int64_t> s, bool zero=false){ return Tensor::empty(std::move(s), zero); }

// ===========================================================================
// elementwise ops
// ===========================================================================
void bwd_add(Node* n){ Tensor* g=n->out->grad; accum_grad(n->ins[0], g); accum_grad(n->ins[1], g); }
void bwd_sub(Node* n){ Tensor* g=n->out->grad; accum_grad(n->ins[0], g);
  Tensor* neg=mk(n->ins[1]->shape); k_scalef<<<LAUNCH(g->numel),256>>>(g->d,neg->d,g->numel,-1.f); accum_grad(n->ins[1],neg); }
void bwd_mul(Node* n){ Tensor* g=n->out->grad; Tensor* a=n->ins[0]; Tensor* b=n->ins[1];
  Tensor* da=mk(a->shape); Tensor* db=mk(b->shape);
  k_mul_b<<<LAUNCH(g->numel),256>>>(g->d,a->d,b->d,da->d,db->d,g->numel);
  accum_grad(a,da); accum_grad(b,db); }
void bwd_scale(Node* n){ Tensor* g=n->out->grad; Tensor* d=mk(n->ins[0]->shape);
  k_scalef<<<LAUNCH(g->numel),256>>>(g->d,d->d,g->numel,n->f0); accum_grad(n->ins[0],d); }

Tensor* tadd(Tensor* a, Tensor* b){ Tensor* o=mk(a->shape);
  k_addf<<<LAUNCH(o->numel),256>>>(a->d,b->d,o->d,o->numel);
  new_node(o,{a,b},bwd_add); return o; }
Tensor* tsub(Tensor* a, Tensor* b){ Tensor* o=mk(a->shape);
  k_subf<<<LAUNCH(o->numel),256>>>(a->d,b->d,o->d,o->numel);
  new_node(o,{a,b},bwd_sub); return o; }
Tensor* mul(Tensor* a, Tensor* b){ Tensor* o=mk(a->shape);
  k_mulf<<<LAUNCH(o->numel),256>>>(a->d,b->d,o->d,o->numel);
  new_node(o,{a,b},bwd_mul); return o; }
Tensor* scale(Tensor* a, float s){ Tensor* o=mk(a->shape);
  k_scalef<<<LAUNCH(o->numel),256>>>(a->d,o->d,o->numel,s);
  Node* n=new_node(o,{a},bwd_scale); n->f0=s; return o; }

void bwd_baddv(Node* n){ Tensor* g=n->out->grad; accum_grad(n->ins[0], g);
  accum_grad_reduced(n->ins[1], g); }   // g reduced over leading -> vec[C]
void bwd_bmulv(Node* n){ Tensor* g=n->out->grad; Tensor* a=n->ins[0]; Tensor* v=n->ins[1]; int64_t Cv=v->numel;
  Tensor* da=mk(a->shape); k_bmulv_b<<<LAUNCH(g->numel),256>>>(g->d,a->d,v->d,da->d,g->numel,Cv); accum_grad(a,da);
  Tensor* prod=mk(a->shape); k_mulf<<<LAUNCH(g->numel),256>>>(g->d,a->d,prod->d,g->numel); // g*a
  accum_grad_reduced(v, prod); }
Tensor* badd_vec(Tensor* a, Tensor* v){ Tensor* o=mk(a->shape); int64_t Cv=v->numel;
  k_baddv_f<<<LAUNCH(o->numel),256>>>(a->d,v->d,o->d,o->numel,Cv); new_node(o,{a,v},bwd_baddv); return o; }
Tensor* mul_vec(Tensor* a, Tensor* v){ Tensor* o=mk(a->shape); int64_t Cv=v->numel;
  k_bmulv_f<<<LAUNCH(o->numel),256>>>(a->d,v->d,o->d,o->numel,Cv); new_node(o,{a,v},bwd_bmulv); return o; }

void bwd_sig(Node* n){ Tensor* g=n->out->grad; Tensor* d=mk(n->ins[0]->shape);
  k_sig_b<<<LAUNCH(g->numel),256>>>(g->d,n->out->d,d->d,g->numel); accum_grad(n->ins[0],d); }
void bwd_tanh(Node* n){ Tensor* g=n->out->grad; Tensor* d=mk(n->ins[0]->shape);
  k_tanh_b<<<LAUNCH(g->numel),256>>>(g->d,n->out->d,d->d,g->numel); accum_grad(n->ins[0],d); }
void bwd_spn(Node* n){ Tensor* g=n->out->grad; Tensor* d=mk(n->ins[0]->shape);
  k_spn_b<<<LAUNCH(g->numel),256>>>(g->d,n->ins[0]->d,d->d,g->numel); accum_grad(n->ins[0],d); }
void bwd_relu2(Node* n){ Tensor* g=n->out->grad; Tensor* d=mk(n->ins[0]->shape);
  k_relu2_b<<<LAUNCH(g->numel),256>>>(g->d,n->ins[0]->d,d->d,g->numel); accum_grad(n->ins[0],d); }
Tensor* tsigmoid(Tensor* a){ Tensor* o=mk(a->shape); k_sig_f<<<LAUNCH(o->numel),256>>>(a->d,o->d,o->numel); new_node(o,{a},bwd_sig); return o; }
Tensor* ttanh(Tensor* a){ Tensor* o=mk(a->shape); k_tanh_f<<<LAUNCH(o->numel),256>>>(a->d,o->d,o->numel); new_node(o,{a},bwd_tanh); return o; }
Tensor* softplus_neg_05(Tensor* a){ Tensor* o=mk(a->shape); k_spn_f<<<LAUNCH(o->numel),256>>>(a->d,o->d,o->numel); new_node(o,{a},bwd_spn); return o; }
Tensor* relu_sq(Tensor* a){ Tensor* o=mk(a->shape); k_relu2_f<<<LAUNCH(o->numel),256>>>(a->d,o->d,o->numel); new_node(o,{a},bwd_relu2); return o; }

// ===========================================================================
// view / reshape (data-sharing)
// ===========================================================================
void bwd_view(Node* n){ accum_grad(n->ins[0], n->out->grad); }
Tensor* tview(Tensor* a, std::vector<int64_t> shape){
  Tensor* o = make_view(a, shape);
  return new_node(o,{a},bwd_view)->out;
}

// ===========================================================================
// GEMM-backed ops
// ===========================================================================
void bwd_linear(Node* n){
  Tensor* g=n->out->grad; Tensor* x=n->ins[0]; Tensor* W=n->ins[1];
  int64_t Cin=W->dim(1), Cout=W->dim(0);
  int64_t rows=g->numel/Cout;                       // g as [rows,Cout]
  Tensor* dW=mk(W->shape);                          // [Cout,Cin]
  Tensor* dx=mk(x->shape);                          // [rows,Cin] (same numel)
  linalg::gemm((int)Cout,(int)Cin,(int)rows, g->d,true, x->d,false, dW->d);   // dW = g^T @ x  (g:[rows,Cout] -> g^T:[Cout,rows])
  linalg::gemm((int)rows,(int)Cin,(int)Cout, g->d,false, W->d,false, dx->d);  // dx = g @ W
  accum_grad(W,dW); accum_grad(x,dx);
}
Tensor* linear(Tensor* x, Tensor* W){
  int64_t Cin=x->shape.back(), Cout=W->dim(0);
  std::vector<int64_t> os=x->shape; os.back()=Cout;
  Tensor* o=mk(os);
  int64_t rows=x->numel/Cin;
  linalg::gemm((int)rows,(int)Cout,(int)Cin, x->d,false, W->d,true, o->d);   // x @ W^T
  new_node(o,{x,W},bwd_linear); return o;
}

void bwd_matmul(Node* n){
  Tensor* g=n->out->grad; Tensor* A=n->ins[0]; Tensor* B=n->ins[1];
  int64_t m=n->out->dim(0), nn=n->out->dim(1), k=A->dim(1);   // extents from the tensor, not the grad
  Tensor* dA=mk(A->shape); Tensor* dB=mk(B->shape);
  linalg::gemm((int)m,(int)k,(int)nn, g->d,false, B->d,true, dA->d);    // dA = g @ B^T
  linalg::gemm((int)k,(int)nn,(int)m, A->d,true, g->d,false, dB->d);    // dB = A^T @ g
  accum_grad(A,dA); accum_grad(B,dB);
}
Tensor* matmul(Tensor* A, Tensor* B){   // A[m,k] B[k,n] -> [m,n]
  int64_t m=A->dim(0), k=A->dim(1), nn=B->dim(1);
  Tensor* o=mk({m,nn});
  linalg::gemm((int)m,(int)nn,(int)k, A->d,false, B->d,false, o->d);
  new_node(o,{A,B},bwd_matmul); return o;
}

// ===========================================================================
// ternary (BitNet b1.58) STE linear
// ===========================================================================
__global__ void k_actquant(const float*x,float*o,int64_t rows,int64_t C){
  // per-token absmax int8 fake-quant (STE: identity grad), each row = C elements
  int64_t r=blockIdx.x; if(r>=rows) return;
  const float* xr=x+r*C; float* or_=o+r*C;
  float amax=0;
  for(int64_t c=threadIdx.x;c<C;c+=blockDim.x) amax=fmaxf(amax,fabsf(xr[c]));
  __shared__ float sh[256]; sh[threadIdx.x]=amax; __syncthreads();
  for(int s=128;s>0;s>>=1){ if(threadIdx.x<s) sh[threadIdx.x]=fmaxf(sh[threadIdx.x],sh[threadIdx.x+s]); __syncthreads(); }
  float s127=127.f/fmaxf(sh[0],1e-5f);
  for(int64_t c=threadIdx.x;c<C;c+=blockDim.x){ float q=nearbyintf(xr[c]*s127); q=fminf(fmaxf(q,-128.f),127.f); or_[c]=q/s127; }
}
// Ternary weight quantisation: scale = mean(|w|), code = clamp(round(w/scale),-1,1),
// w_eff = code*scale. Two launches over the matrix, one float of partial sum per block: the
// single-block version of this held a 2.4 M-element matrix on one SM and cost 43 % of a step.
// Every block reduces the same partial array in the same order, so `scale` is bit-identical
// across blocks and the codes do not depend on the grid.
static const int WT_MAXP = 4096;                 // partials per matrix, i.e. max blocks
static float* g_wpart = nullptr;
// The grid the two-pass reduction runs on: 8192 elements per block, widened when a matrix needs
// more blocks than there are partials. Shared by wternary and the int8 encode so both derive the
// scale from the same partials in the same order.
static void wtern_grid(int64_t n, int64_t* chunk, int* nb){
  int64_t c = 256*32;
  if((n + c - 1)/c > WT_MAXP) c = (((n/WT_MAXP) + 255) & ~255LL);
  *chunk = c; *nb = (int)((n + c - 1)/c);
}
__global__ void k_wtern_sum(const float* w, float* part, int64_t n, int64_t chunk){
  int64_t base = (int64_t)blockIdx.x * chunk, end = base + chunk; if(end > n) end = n;
  float acc = 0;
  for(int64_t i = base + threadIdx.x; i < end; i += blockDim.x) acc += fabsf(w[i]);
  __shared__ float sh[256]; sh[threadIdx.x] = acc; __syncthreads();
  for(int s=128;s>0;s>>=1){ if(threadIdx.x<s) sh[threadIdx.x]+=sh[threadIdx.x+s]; __syncthreads(); }
  if(threadIdx.x==0) part[blockIdx.x] = sh[0];
}
__global__ void k_wtern_apply(const float* w, float* o, int64_t n, const float* part, int nparts, int64_t chunk){
  __shared__ float sh[256]; __shared__ float scale;
  float acc = 0;
  for(int i=(int)threadIdx.x;i<nparts;i+=(int)blockDim.x) acc += part[i];
  sh[threadIdx.x]=acc; __syncthreads();
  for(int s=128;s>0;s>>=1){ if(threadIdx.x<s) sh[threadIdx.x]+=sh[threadIdx.x+s]; __syncthreads(); }
  if(threadIdx.x==0) scale = fmaxf(sh[0]/(float)n, 1e-5f);
  __syncthreads();
  int64_t base = (int64_t)blockIdx.x * chunk, end = base + chunk; if(end > n) end = n;
  for(int64_t i = base + threadIdx.x; i < end; i += blockDim.x){
    float c = nearbyintf(w[i]/scale); c = fminf(fmaxf(c,-1.f),1.f); o[i] = c*scale;
  }
}
static void wternary(const float* w, float* o, int64_t n){
  if(!g_wpart) SOW_CUDA(cudaMalloc(&g_wpart, WT_MAXP*sizeof(float)));
  int64_t chunk; int nb; wtern_grid(n, &chunk, &nb);
  k_wtern_sum<<<nb,256>>>(w, g_wpart, n, chunk);
  k_wtern_apply<<<nb,256>>>(w, o, n, g_wpart, nb, chunk);
}

// --- int8 master (PLAN 12.2 P3 items 1 and 2) ----------------------------------
// One int8 code per parameter and one fp32 scale PER ROW — the `SowQW` layout of 2.0/sow-math-c
// (include/sow.h:52-58): scale = absmax(row)/127, code = clamp(round(w/scale), -127, 127).
//
// absmax and NOT mean|w| is what makes encode a projection: encode(decode(q,s)) == (q,s) bit for bit,
// because the row carrying the absmax re-derives the same scale and every code round-trips. A
// mean-based scale has no such fixed point — mean|q*s| = s*mean|q|, so each requantise would shrink
// the weights by mean|q| (~0,5), and a step with lr=0 would move them. Per-row is also what P3 item 2
// needs: streaming a row-chunk touches only that chunk's codes and scales.
//
// THE DEADLOCK ITEM 1 ALONE HAS, MEASURED (tests/int8_master.py [shadow], 06/11): with deterministic
// rounding, an update smaller than half a code is rounded away, and the NEXT step re-decodes the same
// master and rounds it away again — so a matrix whose row quantum (~1,3e-03 at this shape) exceeds its
// lr*step (~3,3e-04 over six steps) does not train slowly, it does not train: 12 of the 16 matrices
// with a real grid did not change by a single code. 2.0 hit the same wall and calls it out in
// adafactor.cu:20-23 ("0 codes change vs 11"). The fix is the `sr` flag below.
//
// Dither, per element, from the element's own index — splitmix64 on a single 64-bit multiply chain, so
// one value per (row, col) and no state, no RNG stream and no step dependence.
//
// WHY A STATIC dither BREAKS THE DEADLOCK: one step's update is what gets rounded, because the previous
// step's truncated remainder was already thrown away when the master was written back as q*scale. So
// with round-to-nearest a matrix moves only if ONE step reaches half a code, and the sub-half part is
// erased every step. A fixed offset per position turns that threshold into a spatial lottery: an
// element crosses iff d >= 0,5 - delta, i.e. with probability delta for a uniform dither, and then it
// moves a whole code. Averaged over the row that is exactly delta codes, so the update lands in
// expectation instead of vanishing. (2.0 resamples in TIME instead — adafactor.cu:20-23 — same
// arithmetic, but a fixed map is reproducible and costs no RNG state across a resume.)
//
// WHY IT MUST STOP SHORT OF ±0,5: the projection has to survive it. An on-grid value decodes to
// fl(fl(q*scaling)*one_s) and re-derives v = q + n with |n| <= ~2*ulp(127) = 1,5e-05, so |d| + |n| has
// to stay under 0,5 for that element to encode back to q — and the same inequality is what keeps the
// absmax element at code 127, which is what keeps the ROW SCALE stable. Pulling the range in to
// 0,5*(1 - 2^-12) leaves a margin of 1,2e-04, eight times the worst float error, and costs the dither
// 0,02 % of its reach.
__device__ __forceinline__ float tern8_dither(int64_t idx){
  uint64_t s = (uint64_t)idx * 0x9E3779B97F4A7C15ull + 0xD1B54A32D192ED03ull;
  s ^= s >> 30; s *= 0xBF58476D1CE4E5B9ull; s ^= s >> 27; s *= 0x94D049BB133111EBull; s ^= s >> 31;
  // (h + 0,5)/2^24 is OPEN on both ends, so the first factor is in (-0,5, +0,5) before the pull-in.
  return (((float)(s >> 40) + 0.5f) * 0x1.0p-24f - 0.5f) * (1.f - 0x1.0p-12f);
}
// `row0` selects WHICH rows this grid covers. The codes and scales are indexed absolutely (they are the
// leaf's own arrays) while `w`/`o` are indexed RELATIVE to the grid, so a caller handing in a
// slice-sized scratch buffer is writing exactly `[nrows*cols]` floats — which is the whole point of
// item 2b. row0=0 is the full-matrix case every pre-item-2b caller uses.
__global__ void k_tern8_encode(const float* __restrict__ w, int8_t* __restrict__ q,
                               float* __restrict__ qs, int64_t cols, int sr, int64_t row0){
  const int64_t r = blockIdx.x + row0;
  const float* wr = w + blockIdx.x*cols; int8_t* qr = q + r*cols;
  float amax = 0.f;
  for(int64_t c = threadIdx.x; c < cols; c += blockDim.x) amax = fmaxf(amax, fabsf(wr[c]));
  __shared__ float sh[256]; sh[threadIdx.x] = amax; __syncthreads();
  for(int s=128;s>0;s>>=1){ if(threadIdx.x<s) sh[threadIdx.x]=fmaxf(sh[threadIdx.x],sh[threadIdx.x+s]); __syncthreads(); }
  // fmaxf against zero keeps an all-zero row (ffn.value at init) at codes 0 and scale 1e-30 — a row
  // whose scale is exactly 0 would decode to NaN the first time anything divides by it.
  const float scale = fmaxf(sh[0], 1e-30f)/127.f;
  for(int64_t c = threadIdx.x; c < cols; c += blockDim.x){
    float v = wr[c]/scale;
    if(sr) v += tern8_dither(r*cols + c);
    qr[c] = (int8_t)fminf(fmaxf(nearbyintf(v),-127.f),127.f);
  }
  // The SCALE is never dithered: it is absmax/127 of the true row, so decode stays the grid the codes
  // live on and the projection property is a property of the layout, not of the rounding mode.
  if(threadIdx.x==0) qs[r] = scale;
}
__global__ void k_tern8_decode(const int8_t* __restrict__ q, const float* __restrict__ qs,
                               float* __restrict__ o, int64_t cols, int64_t row0){
  const int64_t r = blockIdx.x + row0;
  const float scale = qs[r];
  const int8_t* qr = q + r*cols; float* oo = o + blockIdx.x*cols;
  for(int64_t c = threadIdx.x; c < cols; c += blockDim.x) oo[c] = (float)qr[c]*scale;
}

// The knob `set_tern8_sr` is what the optimizer write-back reads (below). `tern8_quantize` and the
// checkpoint migration path deliberately stay on round-to-nearest: shifting every code by up to half a
// step at INITIALISATION would make the int8 master differ from the fp32 checkpoint it came from, and
// the dither only earns its keep on the accumulated drift of a training step.
static bool g_tern8_sr = true;
void set_tern8_sr(bool on){ g_tern8_sr = on; }
bool tern8_sr(){ return g_tern8_sr; }

void tern8_encode_rows(Tensor* W, const float* src, int64_t row0, int64_t nrows, bool sr){
  const int64_t cols = W->numel / (W->ndim() > 1 ? W->dim(0) : 1);
  const int64_t rows = W->ndim() > 1 ? W->dim(0) : 1;
  if(nrows <= 0 || row0 < 0 || row0 + nrows > rows)   // a slice outside the matrix is a bug, not a no-op
    fprintf(stderr,"[tern8] encode lát [%lld,%lld) ngoài [0,%lld) của %lld phần tử\n",
            (long long)row0,(long long)(row0+nrows),(long long)rows,(long long)W->numel);
  if(!W->q)  { W->q  = (int8_t*)dev_alloc((size_t)W->numel);       W->qbytes  = W->numel; }
  if(!W->qs) { W->qs = (float*)dev_alloc(sizeof(float)*(size_t)rows); W->qsbytes = 4*rows; }
  k_tern8_encode<<<(int)nrows,256>>>(src, W->q, W->qs, cols, sr?1:0, row0);
  // encode writes codes only. Dropping the fp32 master is the caller's decision, because the caller
  // is the one that knows whether `src` is the leaf's own buffer or a scratch that stays alive.
}
void tern8_encode(Tensor* W, const float* src, bool sr){
  tern8_encode_rows(W, src, 0, W->ndim() > 1 ? W->dim(0) : 1, sr);
}
void tern8_quantize(Tensor* W){
  if(!W->d) return;                       // already an int8 master: nothing to convert
  tern8_encode(W, W->d);
  W->release_master();                    // 4 B/param becomes 1, and that is the whole item
}
void tern8_decode_rows(const Tensor* W, float* dst, int64_t row0, int64_t nrows){
  const int64_t cols = W->numel / (W->ndim() > 1 ? W->dim(0) : 1);
  k_tern8_decode<<<(int)nrows,256>>>(W->q, W->qs, dst, cols, row0);
}
void tern8_decode(const Tensor* W, float* dst){
  tern8_decode_rows(W, dst, 0, W->ndim() > 1 ? W->dim(0) : 1);
}

// --- grad stream (PLAN 12.2 P3 item 2b-i) ----------------------------------
// Three pieces of state, all set before the fork like pin_h2d and sr, because bwd_tern runs inside the
// step loop and has no Config in scope: the knob, the slice height, and the consumer that folds a
// finished slice into the master. `grad_stream()` reports BOTH the knob and a registered consumer — a
// leaf marked streamed with nobody to consume it would silently stop training, and that is the one
// failure mode this gate cannot afford to discover through a loss curve.
static bool        g_gs_on = false;
static int64_t     g_gs_rows = 0;
static GradStreamFn g_gs_fn = nullptr;
void set_grad_stream(bool on, int64_t chunk_rows, GradStreamFn fn){
  g_gs_on = on; g_gs_rows = chunk_rows < 1 ? 1 : chunk_rows; g_gs_fn = fn;
}
bool grad_stream(){ return g_gs_on && g_gs_fn; }
int64_t grad_stream_rows(){ return g_gs_rows; }

// One staging buffer, grown to the largest matrix asked for. Deliberately a raw cudaMalloc rather
// than dev_alloc: this is checkpoint traffic, and it must not move `arena_peak`, which every
// memory gate in tests/ reads as the training footprint.
static float* g_tern8_stage = nullptr;
static int64_t g_tern8_stage_n = 0;
static float* tern8_stage(int64_t n){
  if(n > g_tern8_stage_n){
    if(g_tern8_stage) cudaFree(g_tern8_stage);
    SOW_CUDA(cudaMalloc((void**)&g_tern8_stage, sizeof(float)*(size_t)n));
    g_tern8_stage_n = n;
  }
  return g_tern8_stage;
}
void tern8_load_host(Tensor* W, const float* host){
  float* s = tern8_stage(W->numel);
  SOW_CUDA(cudaMemcpy(s, host, sizeof(float)*(size_t)W->numel, cudaMemcpyHostToDevice));
  tern8_encode(W, s);                    // quantised with the engine's own reduction, not a copy of it
}
void tern8_to_host(const Tensor* W, float* host){
  float* s = tern8_stage(W->numel);
  tern8_decode(W, s);
  SOW_CUDA(cudaMemcpy(host, s, sizeof(float)*(size_t)W->numel, cudaMemcpyDeviceToHost));
}
// The grad stream's working buffer for one slice of dW. Raw cudaMalloc, NOT dev_alloc, so it stays out
// of the `arena_peak` ledger the memory gates read — the same convention as the checkpoint staging
// above. That is a ledger decision, not free memory: at gs_rows=512 and Cin=4736 it is 9,2 MB, and the
// honest number for item 2b therefore has to be read off the device totals (the `vram` column) as well
// as off the arena, which is what tests/ does rather than trusting one of the two.
static float* g_gs_dW = nullptr;
static int64_t g_gs_dW_n = 0;
static float* gs_stage(int64_t n){
  if(n > g_gs_dW_n){
    if(g_gs_dW) cudaFree(g_gs_dW);
    SOW_CUDA(cudaMalloc((void**)&g_gs_dW, sizeof(float)*(size_t)n));
    g_gs_dW_n = n;
  }
  return g_gs_dW;
}
void bwd_tern(Node* n){
  Tensor* g=n->out->grad; Tensor* x=n->ins[0]; Tensor* W=n->ins[1];
  Tensor* xq=n->s0; Tensor* Weff=n->s1;            // saved in forward
  int64_t Cin=W->dim(1), Cout=W->dim(0);
  int64_t rows=g->numel/Cout;
  Tensor* dx;
  if(W->streamed){
    // PLAN 12.2 P3 item 2b-i: no full dW, and no accumulator for W either — one slice of rows at a
    // time, handed to the optimizer, then overwritten by the next slice. dx is unchanged: it needs
    // Weff and g, neither of which the stream touches.
    const int64_t CR = grad_stream_rows();
    for(int64_t r0=0; r0<Cout; r0+=CR){
      const int64_t nr = std::min(CR, Cout-r0);
      float* dWs = gs_stage(nr*Cin);
      // dW[r0:r0+nr, :] = g[:, r0:r0+nr]^T @ xq. K is the WHOLE micro-batch, so a slice sums exactly
      // the same terms the full GEMM summed — only in a different order, which is why `gs_rows` is a
      // numerics knob and not just a memory one. Both operands keep their parent's pitch: g's columns
      // start at r0 inside a matrix Cout wide, and that is what the lda override is for (core.h).
      linalg::gemm((int)nr,(int)Cin,(int)rows, g->d+r0,true, xq->d,false, dWs, 1.f, 0.f,(int)Cout);
      g_gs_fn(W, dWs, r0, nr);
    }
    dx = mk(x->shape);
    linalg::gemm((int)rows,(int)Cin,(int)Cout, g->d,false, Weff->d,false, dx->d);
    accum_grad(x,dx);
    return;
  }
  Tensor* dW=mk(W->shape);
  dx = mk(x->shape);
  linalg::gemm((int)Cout,(int)Cin,(int)rows, g->d,true, xq->d,false, dW->d);  // dW = g^T @ xq
  linalg::gemm((int)rows,(int)Cin,(int)Cout, g->d,false, Weff->d,false, dx->d);// dx = g @ Weff
  accum_grad(W,dW); accum_grad(x,dx);
}
Tensor* ternary_linear(Tensor* x, Tensor* W){
  int64_t Cin=x->shape.back(), Cout=W->dim(0), rows=x->numel/Cin;
  // Marking the leaf happens in the one op that consumes its gradient, so "streamed" can never mean
  // "and somebody allocated an accumulator for it anyway": this line is both the removal and the
  // ownership. First forward of step 1 runs before that leaf's first backward, so nothing is missed.
  if(grad_stream() && W->q) W->streamed = true;
  Tensor* xq=mk({rows,Cin}); Tensor* Weff=mk(W->shape);
  k_actquant<<<(int)rows,256>>>(x->d,xq->d,rows,Cin);
  // An int8 master (P3 item 1) feeds the SAME two-pass quantiser the fp32 leaf feeds: decode the
  // codes into Weff, then ternarise Weff in place. Reading and writing the same index in the same
  // thread is what makes that in-place pass legal. Nothing downstream changes — not the GEMM, not
  // bwd_tern, not the scale semantics — because the master is only a cheaper place to keep w.
  if(W->q){ tern8_decode(W,Weff->d); wternary(Weff->d,Weff->d,W->numel); }
  else      wternary(W->d,Weff->d,W->numel);
  std::vector<int64_t> os=x->shape; os.back()=Cout;
  Tensor* o=mk(os);
  linalg::gemm((int)rows,(int)Cout,(int)Cin, xq->d,false, Weff->d,true, o->d); // xq @ Weff^T
  Node* n=new_node(o,{x,W},bwd_tern); n->s0=xq; n->s1=Weff; return o;
}

// ===========================================================================
// LayerNorm  (x:[...,C], w:[C], b:[C]) — torch defaults, elementwise_affine
// ===========================================================================
__global__ void k_ln_f(const float*x,const float*w,const float*b,float*o,float*mean,float*rstd,int64_t C,float eps){
  int64_t r=blockIdx.x; const float* xr=x+r*C; float* or_=o+r*C;
  __shared__ float sh[512];
  float s=0; for(int64_t c=threadIdx.x;c<C;c+=blockDim.x) s+=xr[c];
  sh[threadIdx.x]=s; __syncthreads(); for(int k=blockDim.x/2;k>0;k>>=1){if(threadIdx.x<k)sh[threadIdx.x]+=sh[threadIdx.x+k];__syncthreads();}
  float mu=sh[0]/C;
  float sv=0; for(int64_t c=threadIdx.x;c<C;c+=blockDim.x){float d=xr[c]-mu; sv+=d*d;}
  sh[threadIdx.x]=sv; __syncthreads(); for(int k=blockDim.x/2;k>0;k>>=1){if(threadIdx.x<k)sh[threadIdx.x]+=sh[threadIdx.x+k];__syncthreads();}
  float var=sh[0]/C; float rs=1.f/sqrtf(var+eps);
  if(threadIdx.x==0){mean[r]=mu;rstd[r]=rs;}
  for(int64_t c=threadIdx.x;c<C;c+=blockDim.x) or_[c]=(xr[c]-mu)*rs*w[c]+b[c];
}
__global__ void k_ln_b(const float*g,const float*x,const float*w,float*mean,float*rstd,float*dx,float*dw,float*db,int64_t C){
  int64_t r=blockIdx.x; const float* gr=g+r*C; const float* xr=x+r*C;
  float mu=mean[r], rs=rstd[r];
  __shared__ float sh1[512], sh2[512];
  float s1=0,s2=0;
  for(int64_t c=threadIdx.x;c<C;c+=blockDim.x){ float gw=gr[c]*w[c]; s1+=gw; s2+=gw*(xr[c]-mu);}
  sh1[threadIdx.x]=s1; sh2[threadIdx.x]=s2; __syncthreads();
  for(int k=blockDim.x/2;k>0;k>>=1){if(threadIdx.x<k){sh1[threadIdx.x]+=sh1[threadIdx.x+k];sh2[threadIdx.x]+=sh2[threadIdx.x+k];}__syncthreads();}
  float a=sh1[0]/C, bq=sh2[0]/C;
  for(int64_t c=threadIdx.x;c<C;c+=blockDim.x){ float gw=gr[c]*w[c]; dx[r*C+c]=rs*(gw - a - (xr[c]-mu)*rs*rs*bq); atomicAdd(&dw[c],gr[c]*(xr[c]-mu)*rs); atomicAdd(&db[c],gr[c]); }
}
void bwd_ln(Node* n){ Tensor*g=n->out->grad; Tensor*x=n->ins[0]; Tensor*w=n->ins[1]; Tensor*b=n->ins[2];
  int64_t C=x->shape.back(); int64_t R=g->numel/C;
  Tensor* dx=mk(x->shape); Tensor* dw=mk(w->shape,true); Tensor* db=mk(b->shape,true);
  k_ln_b<<<(int)R,512>>>(g->d,x->d,w->d,n->s1->d,n->s2->d,dx->d,dw->d,db->d,C);
  accum_grad(x,dx); accum_grad(w,dw); accum_grad(b,db); }
Tensor* layernorm(Tensor* x, Tensor* w, Tensor* b, float eps){
  int64_t C=x->shape.back(); int64_t R=x->numel/C;
  Tensor* o=mk(x->shape); Tensor* mean=mk({R}); Tensor* rstd=mk({R});
  int bd = C>=512?512: ((C+31)/32)*32; if(bd<32)bd=32;
  k_ln_f<<<(int)R,bd>>>(x->d,w->d,b->d,o->d,mean->d,rstd->d,C,eps);
  Node* n=new_node(o,{x,w,b},bwd_ln); n->s1=mean; n->s2=rstd; return o;
}

// ===========================================================================
// GroupNorm  (x:[B,T,C], w/b:[C], groups=G, per (row,group) mean/var)
// ===========================================================================
__global__ void k_gn_f(const float*x,const float*w,const float*b,float*o,float*mean,float*rstd,int64_t C,int64_t G,float eps){
  int64_t rowgroup=blockIdx.x; int64_t r=rowgroup/G; int64_t gg=rowgroup%G; int64_t Ng=C/G;
  const float* base=x+r*C+gg*Ng; float* ob=o+r*C+gg*Ng;
  __shared__ float sh[256];
  float s=0; for(int64_t c=threadIdx.x;c<Ng;c+=blockDim.x) s+=base[c];
  sh[threadIdx.x]=s; __syncthreads(); for(int k=blockDim.x/2;k>0;k>>=1){if(threadIdx.x<k)sh[threadIdx.x]+=sh[threadIdx.x+k];__syncthreads();}
  float mu=sh[0]/Ng;
  float sv=0; for(int64_t c=threadIdx.x;c<Ng;c+=blockDim.x){float d=base[c]-mu;sv+=d*d;}
  sh[threadIdx.x]=sv; __syncthreads(); for(int k=blockDim.x/2;k>0;k>>=1){if(threadIdx.x<k)sh[threadIdx.x]+=sh[threadIdx.x+k];__syncthreads();}
  float rs=1.f/sqrtf(sh[0]/Ng+eps);
  if(threadIdx.x==0){mean[rowgroup]=mu;rstd[rowgroup]=rs;}
  for(int64_t c=threadIdx.x;c<Ng;c+=blockDim.x){ int64_t ch=gg*Ng+c; ob[c]=(base[c]-mu)*rs*w[ch]+b[ch]; }
}
__global__ void k_gn_b(const float*g,const float*x,const float*w,float*mean,float*rstd,float*dx,float*dw,float*db,int64_t C,int64_t G){
  int64_t rowgroup=blockIdx.x; int64_t r=rowgroup/G; int64_t gg=rowgroup%G; int64_t Ng=C/G;
  float mu=mean[rowgroup], rs=rstd[rowgroup];
  const float* gr=g+r*C+gg*Ng; const float* xr=x+r*C+gg*Ng;
  __shared__ float sh1[256],sh2[256];
  float s1=0,s2=0;
  for(int64_t c=threadIdx.x;c<Ng;c+=blockDim.x){ int64_t ch=gg*Ng+c; float gw=gr[c]*w[ch]; s1+=gw; s2+=gw*(xr[c]-mu);}
  sh1[threadIdx.x]=s1; sh2[threadIdx.x]=s2; __syncthreads();
  for(int k=blockDim.x/2;k>0;k>>=1){if(threadIdx.x<k){sh1[threadIdx.x]+=sh1[threadIdx.x+k];sh2[threadIdx.x]+=sh2[threadIdx.x+k];}__syncthreads();}
  float a=sh1[0]/Ng,bq=sh2[0]/Ng;
  for(int64_t c=threadIdx.x;c<Ng;c+=blockDim.x){ int64_t ch=gg*Ng+c; float gw=gr[c]*w[ch];
    dx[r*C+ch]=rs*(gw-a-(xr[c]-mu)*rs*rs*bq); atomicAdd(&dw[ch],gr[c]*(xr[c]-mu)*rs); atomicAdd(&db[ch],gr[c]); }
}
void bwd_gn(Node* n){ Tensor*g=n->out->grad; Tensor*x=n->ins[0]; Tensor*w=n->ins[1]; Tensor*b=n->ins[2];
  int64_t C=x->dim(2); int64_t R=x->dim(0)*x->dim(1); int64_t G=n->i0;
  Tensor* dx=mk(x->shape); Tensor* dw=mk(w->shape,true); Tensor* db=mk(b->shape,true);
  int Ng=(int)(C/G); int bd=Ng>=256?256:((Ng+31)/32)*32; if(bd<32)bd=32;
  k_gn_b<<<(int)(R*G),bd>>>(g->d,x->d,w->d,n->s1->d,n->s2->d,dx->d,dw->d,db->d,C,G);
  accum_grad(x,dx); accum_grad(w,dw); accum_grad(b,db); }
Tensor* groupnorm(Tensor* x, Tensor* w, Tensor* b, int groups, float eps){
  int64_t C=x->dim(2); int64_t R=x->dim(0)*x->dim(1); int64_t Ng=C/groups;
  Tensor* o=mk(x->shape); Tensor* mean=mk({R*groups}); Tensor* rstd=mk({R*groups});
  int bd=Ng>=256?256:((Ng+31)/32)*32; if(bd<32)bd=32;
  k_gn_f<<<(int)(R*groups),bd>>>(x->d,w->d,b->d,o->d,mean->d,rstd->d,C,groups,eps);
  Node* n=new_node(o,{x,w,b},bwd_gn); n->s1=mean; n->s2=rstd; n->i0=groups; return o;
}

// ===========================================================================
// time_shift:  out[b,t,c] = x[b,t,c] + (x[b,t-1,c] - x[b,t,c]) * mix[c], t-1==0 at t=0
// ===========================================================================
__global__ void k_ts_f(const float*x,const float*mix,float*o,int64_t T,int64_t C){
  int64_t i=blockIdx.x*(int64_t)blockDim.x+threadIdx.x;      // grid.y picks the batch row
  int64_t idx=(int64_t)blockIdx.y*T*C + i; if(i>=T*C) return;
  int64_t t=i/C; int64_t c=i%C; float xc=x[idx]; float prev=(t==0)?0.f:x[idx-C];
  o[idx]=xc+(prev-xc)*mix[c];
}
__global__ void k_ts_b(const float*g,const float*x,const float*mix,float*dx,float*gpart,int64_t T,int64_t C){
  int64_t i=blockIdx.x*(int64_t)blockDim.x+threadIdx.x; if(i>=T*C) return;
  int64_t idx=(int64_t)blockIdx.y*T*C + i; int64_t t=i/C; int64_t c=i%C;
  float gi=g[idx]; float mixc=mix[c];
  float next = (t==T-1)?0.f:g[idx+C];
  dx[idx]=gi*(1.f-mixc)+next*mixc;
  float prev=(t==0)?0.f:x[idx-C]; float xc=x[idx];
  atomicAdd(&gpart[c], gi*(prev-xc));
}
void bwd_ts(Node* n){ Tensor*g=n->out->grad; Tensor*x=n->ins[0]; Tensor*mix=n->ins[1];
  int64_t B=x->dim(0),T=x->dim(1),C=x->dim(2); Tensor* dx=mk(x->shape); Tensor* dm=mk(mix->shape,true);
  dim3 grd((int)((T*C+255)/256),(int)B); k_ts_b<<<grd,256>>>(g->d,x->d,mix->d,dx->d,dm->d,T,C);
  accum_grad(x,dx); accum_grad(mix,dm); }
Tensor* time_shift(Tensor* x, Tensor* mix){
  int64_t B=x->dim(0),T=x->dim(1),C=x->dim(2); Tensor* o=mk(x->shape);
  dim3 grd((int)((T*C+255)/256),(int)B); k_ts_f<<<grd,256>>>(x->d,mix->d,o->d,T,C);
  new_node(o,{x,mix},bwd_ts); return o;
}

// ===========================================================================
// l2norm per head:  in [B,T,C], heads H of N=C/H contiguous; out = in/max(||in||,1e-12)
// ===========================================================================
__global__ void k_l2n_f(const float*in,float*out,float*invd,int64_t C,int64_t N){
  int64_t row=blockIdx.x; int64_t Hc=C/N;
  const float* xr=in+row*C; float* or_=out+row*C;
  for(int64_t h=threadIdx.x; h<Hc; h+=blockDim.x){
    float ss=0; for(int64_t j=0;j<N;j++){float v=xr[h*N+j]; ss+=v*v;}
    float norm=sqrtf(ss); float d=fmaxf(norm,1e-12f); invd[row*Hc+h]=1.f/d;
    for(int64_t j=0;j<N;j++) or_[h*N+j]=xr[h*N+j]/d;
  }
}
__global__ void k_l2n_b(const float*g,const float*in,const float*invd,float*din,int64_t C,int64_t N){
  int64_t row=blockIdx.x; int64_t Hc=C/N;
  const float* gr=g+row*C; const float* xr=in+row*C;
  for(int64_t h=threadIdx.x; h<Hc; h+=blockDim.x){
    float d=invd[row*Hc+h];
    float dot=0; for(int64_t j=0;j<N;j++){ float ov=xr[h*N+j]*d; dot+=gr[h*N+j]*ov; }
    for(int64_t j=0;j<N;j++){ float ov=xr[h*N+j]*d; din[row*C+h*N+j]=d*(gr[h*N+j]-ov*dot); }
  }
}
void bwd_l2n(Node* n){ Tensor*g=n->out->grad; Tensor*scaled=n->ins[0];
  int64_t C=n->i1,N=n->i2,BT=scaled->numel/C;
  Tensor* din=mk(scaled->shape); k_l2n_b<<<(int)BT,128>>>(g->d,scaled->d,n->s1->d,din->d,C,N);
  accum_grad(scaled,din); }
Tensor* l2norm_head(Tensor* k, Tensor* k_k, int B,int T,int H,int N){
  Tensor* scaled=mul_vec(k,k_k);          // k * k_k  (a node: grad flows to k & k_k)
  int64_t C=k->dim(2); Tensor* o=mk(k->shape); Tensor* invd=mk({(int64_t)B*T*H});
  k_l2n_f<<<(int)(B*T),128>>>(scaled->d,o->d,invd->d,C,N);
  Node* n=new_node(o,{scaled},bwd_l2n); n->s1=invd; n->i1=C; n->i2=N; return o;
}

// ===========================================================================
// recurrence node (WKV-7)
// ===========================================================================
void bwd_rec(Node* n){
  Tensor* r=n->ins[0]; Tensor* w=n->ins[1]; Tensor* k=n->ins[2]; Tensor* v=n->ins[3];
  Tensor* a=n->ins[4]; Tensor* b=n->ins[5];
  int B=(int)n->i0,T=(int)n->i1,H=(int)n->i2,N=(int)n->i3,chunk=(int)n->f1;
  Tensor* dy=mk(n->out->shape);
  kern::copy(n->out->grad, dy);
  Tensor* dr=mk(r->shape); Tensor* dw=mk(w->shape); Tensor* dk=mk(k->shape);
  Tensor* dv=mk(v->shape); Tensor* da=mk(a->shape); Tensor* db=mk(b->shape);
  wkv7_backward(B,T,H,N,chunk, w->d,r->d,k->d,v->d,a->d,b->d, dy->d, n->s1->d, n->s2->d,
                dw->d,dr->d,dk->d,dv->d,da->d,db->d);
  accum_grad(r,dr); accum_grad(w,dw); accum_grad(k,dk);
  accum_grad(v,dv); accum_grad(a,da); accum_grad(b,db);
}
Tensor* recurrence(Tensor* r, Tensor* w, Tensor* k, Tensor* v, Tensor* a, Tensor* b,
                   int B, int T, int H, int N, int chunk){
  std::vector<int64_t> shp={B,T,H,N};
  Tensor* y=mk(shp);
  Tensor* s=mk({B,H,T/chunk,N,N});
  Tensor* sa=mk({B,T,H,N});
  wkv7_forward(B,T,H,N,chunk, w->d,r->d,k->d,v->d,a->d,b->d, y->d,s->d,sa->d);
  Node* n=new_node(y,{r,w,k,v,a,b},bwd_rec);
  n->i0=B;n->i1=T;n->i2=H;n->i3=N;n->f1=(float)chunk; n->s1=s; n->s2=sa; return y;
}

// ===========================================================================
// CE + L2Wrap (chunked).  hidden[rows,C], headW[V,C], targets host int64[rows]
//   loss = (1/rows) * sum_r [ CE_r + 0.5e-4 * max_logit_r^2 ]
// ===========================================================================
__global__ void k_ce_f(const float*lg,const float*tgf,float*lse,float*mx,float*amx,float*acc,int64_t V){
  int64_t r=blockIdx.x; const float* lr=lg+r*V;
  __shared__ float sv[256]; __shared__ int si[256];
  float mv=-1e30f; int mi=0;
  for(int64_t c=threadIdx.x;c<V;c+=blockDim.x){ if(lr[c]>mv){mv=lr[c];mi=(int)c;} }
  sv[threadIdx.x]=mv; si[threadIdx.x]=mi; __syncthreads();
  for(int k=128;k>0;k>>=1){ if(threadIdx.x<k){ if(sv[threadIdx.x+k]>sv[threadIdx.x]){sv[threadIdx.x]=sv[threadIdx.x+k];si[threadIdx.x]=si[threadIdx.x+k];} } __syncthreads(); }
  float bmax=sv[0]; int bmaxi=si[0];
  float sum=0; for(int64_t c=threadIdx.x;c<V;c+=blockDim.x) sum+=__expf(lr[c]-bmax);
  sv[threadIdx.x]=sum; __syncthreads();
  for(int k=128;k>0;k>>=1){ if(threadIdx.x<k) sv[threadIdx.x]+=sv[threadIdx.x+k]; __syncthreads(); }
  float bsum=sv[0];
  int64_t target=(int64_t)tgf[r]; float tl=lr[target];
  if(threadIdx.x==0){ float lse_=__logf(bsum)+bmax; lse[r]=lse_; mx[r]=bmax; amx[r]=(float)bmaxi;
    atomicAdd(acc, lse_-tl + 0.5e-4f*bmax*bmax); }
}
__global__ void k_ce_b(const float*lg,const float*tgf,const float*lse,const float*mx,const float*amx,float*gl,int64_t V,const float*g,float inv){
  int64_t r=blockIdx.x; const float* lr=lg+r*V; float* gr=gl+r*V;
  // g[0] is the incoming seed of this node (1/accum under accum>1, and the CE forward already
  // folded inv into the reported loss). It used to be read to the host with a blocking D2H so the
  // launch could pass it as a scalar -- one full pipeline drain per step to move ONE float that
  // every thread was going to read from the same address anyway. Same fp32 operands, same order,
  // so scale and l2add are bit-identical to the host version.
  float gv=g[0]; float scale=inv*gv; float l2add=1.0e-4f*inv*gv;
  float l=lse[r]; int64_t target=(int64_t)tgf[r]; int amxi=(int)amx[r]; float m=mx[r];
  for(int64_t c=threadIdx.x;c<V;c+=blockDim.x){
    float g2=__expf(lr[c]-l)*scale;
    if(c==target) g2-=scale;
    if((int)c==amxi) g2+=m*l2add;
    gr[c]=g2;
  }
}
void bwd_ce(Node* n){
  Tensor* hidden=n->ins[0]; Tensor* headW=n->ins[1];
  int64_t rows=n->i0,V=n->i1,chunk=n->i2,C=n->i3;
  Tensor* lse=n->s0; Tensor* mx=n->s1; Tensor* targ=n->s2; Tensor* amx=n->s3;
  float inv=1.f/(float)rows;   // the seed stays on device: k_ce_b reads n->out->grad directly
  Tensor* dhidden=mk(hidden->shape,true); Tensor* dheadW=mk(headW->shape,true);
  Tensor* lchunk=mk({chunk,V}); Tensor* gl=mk({chunk,V});
  for(int64_t s=0;s<rows;s+=chunk){
    int64_t cn=std::min(chunk,rows-s);
    linalg::gemm((int)cn,(int)V,(int)C, hidden->d+s*C,false, headW->d,true, lchunk->d, 1.f,0.f);
    k_ce_b<<<(int)cn,256>>>(lchunk->d, targ->d+s, lse->d+s, mx->d+s, amx->d+s, gl->d, V,
                            n->out->grad->d, inv);
    linalg::gemm((int)cn,(int)C,(int)V, gl->d,false, headW->d,false, dhidden->d+s*C, 1.f,1.f);
    linalg::gemm((int)V,(int)C,(int)cn, gl->d,true, hidden->d+s*C,false, dheadW->d, 1.f,1.f);
  }
  accum_grad(hidden,dhidden); accum_grad(headW,dheadW);
}
Tensor* ce_l2wrap(Tensor* hidden, Tensor* head_W, const int64_t* targets_host, int64_t rows,
                  int64_t V, int64_t chunk){
  int64_t C=hidden->dim(1);
  chunk=std::min(chunk,rows);
  Tensor* lse=mk({rows}); Tensor* mx=mk({rows}); Tensor* amx=mk({rows}); Tensor* targ=mk({rows});
  std::vector<float> tf((size_t)rows); for(int64_t i=0;i<rows;i++) tf[i]=(float)targets_host[i];
  stage_upload(targ->d, tf.data(), sizeof(float)*(size_t)rows);
  Tensor* o=mk({1},true);
  Tensor* lchunk=mk({chunk,V});
  for(int64_t s=0;s<rows;s+=chunk){
    int64_t cn=std::min(chunk,rows-s);
    linalg::gemm((int)cn,(int)V,(int)C, hidden->d+s*C,false, head_W->d,true, lchunk->d, 1.f,0.f);
    k_ce_f<<<(int)cn,256>>>(lchunk->d, targ->d+s, lse->d+s, mx->d+s, amx->d+s, o->d, V);
  }
  float inv=1.f/(float)rows;
  k_scalef<<<1,1>>>(o->d,o->d,1,inv);
  Node* n=new_node(o,{hidden,head_W},bwd_ce);
  n->i0=rows;n->i1=V;n->i2=chunk;n->i3=C; n->s0=lse;n->s1=mx;n->s2=targ;n->s3=amx; return o;
}

// ===========================================================================
// r_k value-residual term (RWKV-7 time-mix step 8):
//   S[b,t,h]        = sum_j r[b,t,h,j]*k[b,t,h,j]*rk[h,j]
//   out[b,t,h,j]    = v[b,t,h,j] * S[b,t,h]
// r,k,v : [B,T,H,N] (contiguous == [B,T,C]);  rk : [H,N].  out : [B,T,H,N].
// ===========================================================================
__global__ void k_rk_f(const float*r,const float*k,const float*v,const float*rk,
                       float*out,float*Sbuf,int H,int N){
  int bh=blockIdx.x; int h=bh%H; int64_t base=(int64_t)bh*N;
  extern __shared__ float sh[];
  float ss=0; for(int j=threadIdx.x;j<N;j+=blockDim.x) ss+=r[base+j]*k[base+j]*rk[h*N+j];
  sh[threadIdx.x]=ss; __syncthreads();
  for(int s=256;s>0;s>>=1){ if(s<blockDim.x&&threadIdx.x<s) sh[threadIdx.x]+=sh[threadIdx.x+s]; __syncthreads(); }
  float S=sh[0]; Sbuf[bh]=S;
  for(int j=threadIdx.x;j<N;j+=blockDim.x) out[base+j]=v[base+j]*S;
}
__global__ void k_rk_b(const float*g,const float*r,const float*k,const float*v,const float*rk,
                       const float*Sbuf,float*dr,float*dk,float*dv,float*drk,int H,int N){
  int bh=blockIdx.x; int h=bh%H; int64_t base=(int64_t)bh*N;
  extern __shared__ float sh[];
  float ds=0; for(int j=threadIdx.x;j<N;j+=blockDim.x) ds+=g[base+j]*v[base+j];
  sh[threadIdx.x]=ds; __syncthreads();
  for(int s=256;s>0;s>>=1){ if(s<blockDim.x&&threadIdx.x<s) sh[threadIdx.x]+=sh[threadIdx.x+s]; __syncthreads(); }
  float dS=sh[0], S=Sbuf[bh];
  for(int j=threadIdx.x;j<N;j+=blockDim.x){
    float rkj=rk[h*N+j];
    dv[base+j]=g[base+j]*S;
    dr[base+j]=dS*k[base+j]*rkj;
    dk[base+j]=dS*r[base+j]*rkj;
    atomicAdd(&drk[h*N+j], r[base+j]*k[base+j]*dS);
  }
}
void bwd_rk(Node* n){
  Tensor*g=n->out->grad; Tensor*r=n->ins[0]; Tensor*k=n->ins[1]; Tensor*v=n->ins[2]; Tensor*rk=n->ins[3];
  int H=(int)n->i2,N=(int)n->i3; int BT=n->i1; int64_t BH=(int64_t)BT*H;
  Tensor*dr=mk(r->shape),*dk=mk(k->shape),*dv=mk(v->shape),*drk=mk(rk->shape,true);
  int bd=std::min(256,std::max(32,(N+31)/32*32));
  k_rk_b<<<(int)BH,bd,bd*sizeof(float)>>>(g->d,r->d,k->d,v->d,rk->d,n->s0->d,dr->d,dk->d,dv->d,drk->d,H,N);
  accum_grad(r,dr); accum_grad(k,dk); accum_grad(v,dv); accum_grad(rk,drk);
}
Tensor* rk_residual(Tensor* r, Tensor* k, Tensor* v, Tensor* rk, int B,int T,int H,int N){
  int64_t BH=(int64_t)B*T*H;
  Tensor* out=mk({B,T,H,N}); Tensor* Sbuf=mk({BH});
  int bd=std::min(256,std::max(32,(N+31)/32*32));
  k_rk_f<<<(int)BH,bd,bd*sizeof(float)>>>(r->d,k->d,v->d,rk->d,out->d,Sbuf->d,H,N);
  Node* n=new_node(out,{r,k,v,rk},bwd_rk); n->s0=Sbuf; n->i1=B*T; n->i2=H; n->i3=N; return out;
}

// ===========================================================================
// delta-rule key transform: out = k * (1 + (a-1)*k_a)   (k,a:[rows,C], k_a:[C])
// ===========================================================================
__global__ void k_ktr_f(const float*k,const float*a,const float*ka,float*o,int C){
  int64_t row=blockIdx.x; int64_t base=row*C;
  for(int c=threadIdx.x;c<C;c+=blockDim.x) o[base+c]=k[base+c]*(1.f+(a[base+c]-1.f)*ka[c]);
}
__global__ void k_ktr_b(const float*g,const float*k,const float*a,const float*ka,
                        float*dk,float*da,float*dka,int C){
  int64_t row=blockIdx.x; int64_t base=row*C;
  for(int c=threadIdx.x;c<C;c+=blockDim.x){
    float gm=g[base+c], km=k[base+c], am1=a[base+c]-1.f, kc=ka[c];
    dk[base+c]=gm*(1.f+am1*kc);
    da[base+c]=gm*km*kc;
    atomicAdd(&dka[c], gm*km*am1);
  }
}
void bwd_ktr(Node* n){
  Tensor*g=n->out->grad; Tensor*k=n->ins[0]; Tensor*a=n->ins[1]; Tensor*ka=n->ins[2];
  int C=(int)n->i0; int64_t rows=g->numel/C;
  Tensor*dk=mk(k->shape),*da=mk(a->shape),*dka=mk(ka->shape,true);
  int bd=std::min(256,((C+31)/32)*32); if(bd<32)bd=32;
  k_ktr_b<<<(int)rows,bd>>>(g->d,k->d,a->d,ka->d,dk->d,da->d,dka->d,C);
  accum_grad(k,dk); accum_grad(a,da); accum_grad(ka,dka);
}
Tensor* k_transform(Tensor* k, Tensor* a, Tensor* k_a){
  int C=(int)k->shape.back(); int64_t rows=k->numel/C;
  Tensor* o=mk(k->shape);
  int bd=std::min(256,((C+31)/32)*32); if(bd<32)bd=32;
  k_ktr_f<<<(int)rows,bd>>>(k->d,a->d,k_a->d,o->d,C);
  Node* n=new_node(o,{k,a,k_a},bwd_ktr); n->i0=C; return o;
}

// ===========================================================================
// embedding lookup (gather rows of table[V,C] by ids[n]); backward scatter-adds
// ===========================================================================
__global__ void k_emb_f(const float*tab,const int*ids,float*o,int C){
  int64_t r=blockIdx.x; int id=ids[r]; const float* src=tab+(int64_t)id*C;
  for(int c=threadIdx.x;c<C;c+=blockDim.x) o[r*C+c]=src[c];
}
__global__ void k_emb_b(const float*g,const int*ids,float*dt,int C){
  int64_t r=blockIdx.x; int id=ids[r];
  for(int c=threadIdx.x;c<C;c+=blockDim.x) atomicAdd(&dt[(int64_t)id*C+c], g[r*C+c]);
}
void bwd_emb(Node* n){
  Tensor* tab=n->ins[0]; Tensor* g=n->out->grad; int C=(int)n->i0; int64_t n_rows=g->numel/C;
  Tensor* dt=mk(tab->shape,true);
  int bd=std::min(256,((C+31)/32)*32); if(bd<32)bd=32;
  k_emb_b<<<(int)n_rows,bd>>>(g->d,(const int*)n->s0->d,dt->d,C);
  accum_grad(tab,dt);
}
Tensor* embed(Tensor* table, const int64_t* ids_host, int64_t n){
  int C=(int)table->dim(1);
  std::vector<int> ids32((size_t)n); for(int64_t i=0;i<n;i++) ids32[i]=(int)ids_host[i];
  Tensor* o=mk({n,C});
  Tensor* iddev=mk({n});
  stage_upload(iddev->d, ids32.data(), sizeof(int)*(size_t)n);
  int bd=std::min(256,((C+31)/32)*32); if(bd<32)bd=32;
  k_emb_f<<<(int)n,bd>>>(table->d, (const int*)iddev->d, o->d, C);
  Node* nn=new_node(o,{table},bwd_emb); nn->i0=C; nn->s0=iddev;
  return o;
}

void init_device(int id){ cudaSetDevice(id); linalg::init(); }

Tensor* param_from_host(std::vector<int64_t> shape, const float* host){
  Tensor* t=new Tensor(); t->dev_=Dev::CUDA; t->shape=shape; t->numel=Tensor::volume(shape);
  t->leaf=true; t->owns=true; t->d=(float*)dev_alloc(sizeof(float)*(size_t)std::max<int64_t>(1,t->numel));
  t->from_host(host); register_leaf(t); return t;
}

} // namespace sow
