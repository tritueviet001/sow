// sow-math 2.2 — Adafactor with factored second moments (implementation, device kernels).
// The rule and the reasons are in adafactor.h; every formula below is that file's, in that order.
#include "adafactor.h"
#include "ddp.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <vector>

namespace sow {

bool adaf_factored(const Tensor* p){
  return p->ndim() == 2 && p->dim(0) >= ADAF_MIN_FACTOR_DIM && p->dim(1) >= ADAF_MIN_FACTOR_DIM;
}

namespace {
constexpr int AF_T = 256;

// Every reduction in this file goes through this: one shared-array tree, in a fixed order, with the
// result written by thread 0. A float atomicAdd would make the factored moments depend on the order the
// SMs happened to retire, and the gates below compare int8 codes BYTE for byte — an order-dependent
// moment would put the run-to-run floor back into arms that are supposed to be exact. (The engine's
// backward already has atomics; that is why those arms avoid backward. Not a reason to add more.)
__device__ __forceinline__ void tree_sum(float acc, float* sh){
  sh[threadIdx.x] = acc; __syncthreads();
  for(int s = (int)blockDim.x/2; s > 0; s >>= 1){
    if(threadIdx.x < (unsigned)s) sh[threadIdx.x] += sh[threadIdx.x+s];
    __syncthreads();
  }
}

static inline int eblocks(int64_t n){ return (int)std::min<int64_t>((n+AF_T-1)/AF_T, 1<<20); }

// The cap on the one-pass grid-stride kernels, and it doubles as the number of partials they write.
// 1024 blocks x 256 threads is 4096 warps — enough to fill a T4 — and it keeps the part[] scratch
// under 4 KiB instead of the 4 MiB an uncapped eblocks() would ask for on a 50M-element tensor.
static inline int nb_blocks(int64_t n){ return (int)std::min<int64_t>((n+AF_T-1)/AF_T, 1024); }

// The row factor's input: rb[r] = mean_c (g[r][c]*gscale)^2, one block per row (grid.x == rows).
__global__ void k_row_mean(const float* g, float* rb, int64_t cols, float gscale){
  const float* row = g + (int64_t)blockIdx.x*cols;
  float acc = 0.f;
  for(int64_t c = threadIdx.x; c < cols; c += blockDim.x){ float v = row[c]*gscale; acc += v*v; }
  __shared__ float sh[AF_T]; tree_sum(acc, sh);
  if(threadIdx.x == 0) rb[blockIdx.x] = sh[0]/(float)cols;
}

// The column factor's input, without an atomic in sight: a block owns AF_T columns and one slice of the
// rows, each thread one column, and writes part[blockIdx.y*cols + c]. The fold over the slices is
// k_col_blend's, in index order — so the number does not depend on how the work was split, only on the
// order the rows arrive in, which is the same on every run.
__global__ void k_col_part(const float* g, float* part, int64_t rows, int64_t cols, int64_t slice, float gscale){
  const int64_t c = (int64_t)blockIdx.x*blockDim.x + threadIdx.x;
  if(c >= cols) return;
  const int64_t r0 = (int64_t)blockIdx.y*slice; int64_t r1 = r0 + slice; if(r1 > rows) r1 = rows;
  float acc = 0.f;
  for(int64_t r = r0; r < r1; r++){ float v = g[r*cols + c]*gscale; acc += v*v; }
  part[(int64_t)blockIdx.y*cols + c] = acc;
}

// nu[i] = rho*nu[i] + (1-rho)*(src[i] + eps2)  — the row factor, whose src is already a mean.
__global__ void k_blend_row(float* nu, const float* src, int64_t n, float rho, float om, float eps2){
  int64_t i = blockIdx.x*(int64_t)blockDim.x + threadIdx.x; if(i >= n) return;
  nu[i] = rho*nu[i] + om*(src[i] + eps2);
}

// sum of a vector in ONE block. rows <= 20480 here, so this is a few tens of KB read by a single block
// while everything else waits — cheaper than the second launch a two-level version needs, and it is
// what keeps the accumulation order unique (2.0's k_make_a<<<1,256>>> does the same thing).
__global__ void k_sum1(const float* v, int64_t n, float* out){
  float acc = 0.f;
  for(int64_t i = threadIdx.x; i < n; i += blockDim.x) acc += v[i];
  __shared__ float sh[AF_T]; tree_sum(acc, sh);
  if(threadIdx.x == 0) out[0] = sh[0];
}

// a[i] = sqrt(sum_k nu_r[k] / (nu_r[i] + eps1))
__global__ void k_make_a(const float* nu, const float* sum_nu, float* a, int64_t n, float eps1){
  int64_t i = blockIdx.x*(int64_t)blockDim.x + threadIdx.x; if(i >= n) return;
  a[i] = sqrtf(sum_nu[0]/(nu[i] + eps1));
}

// Three jobs per column, fused: fold the slice partials in order, blend them into the column factor
// (eps2 expressed as a SUM floor: rows*eps2, so it is the same per-element floor the row factor got),
// and publish b[j] = 1/sqrt(nu_c[j] + eps1).
__global__ void k_col_blend(float* nu_c, const float* part, float* b, int64_t cols, int64_t rows,
                            int64_t splits, float rho, float om, float eps1, float eps2){
  int64_t j = blockIdx.x*(int64_t)blockDim.x + threadIdx.x; if(j >= cols) return;
  float s = 0.f;
  for(int64_t k = 0; k < splits; k++) s += part[k*cols + j];
  nu_c[j] = rho*nu_c[j] + om*(s + (float)rows*eps2);
  b[j] = rsqrtf(nu_c[j] + eps1);
}

// Sum of u^2 without materialising u: u^2 = (g*gscale*a[row]*b[col])^2, one partial per row-block.
__global__ void k_rms_f(const float* g, const float* a, const float* b, float* part, int64_t cols,
                        float gscale){
  const int64_t r = blockIdx.x;
  const float ar = a[r]*gscale;
  const float* row = g + r*cols;
  float acc = 0.f;
  for(int64_t c = threadIdx.x; c < cols; c += blockDim.x){ float v = row[c]*ar*b[c]; acc += v*v; }
  __shared__ float sh[AF_T]; tree_sum(acc, sh);
  if(threadIdx.x == 0) part[r] = sh[0];
}

// The non-factored branch: the moment is full-size, so the blend and the u^2 it implies are one pass —
// u = g*gscale*rsqrt(nu+eps1) with the NEW nu, which this thread just wrote.
__global__ void k_sq_rms_nf(float* nu, const float* g, float* part, int64_t n, float rho, float om,
                            float eps1, float eps2, float gscale){
  int64_t stride = (int64_t)blockDim.x*gridDim.x;
  float acc = 0.f;
  for(int64_t i = blockIdx.x*(int64_t)blockDim.x + threadIdx.x; i < n; i += stride){
    float v = g[i]*gscale;
    float s = rho*nu[i] + om*(v*v + eps2);
    nu[i] = s;
    float u = v*rsqrtf(s + eps1);
    acc += u*u;
  }
  __shared__ float sh[AF_T]; tree_sum(acc, sh);
  if(threadIdx.x == 0) part[blockIdx.x] = sh[0];
}


// inv_clip on device: 1/max(1, RMS(u)/clip), RMS(u)^2 = (sum of u^2)/numel. `clip <= 0` means the
// caller skipped the RMS pass, so the stale slot [1] must not be read — hence the branch inside.
__global__ void k_clip_scale(const float* sumsq, float* out, int64_t numel, float clip){
  if(clip <= 0.f){ out[0] = 1.f; return; }
  double ms = (double)sumsq[0]/(double)numel; if(!(ms > 0.0)) ms = 0.0;
  const double q = sqrt(ms)/(double)clip;          // RMS(u)/clip
  out[0] = q > 1.0 ? 1.0/q : 1.0;
}

// w = w*(1 - lr*wd) - lr*inv_clip*u,  u = g*gscale*a[row]*b[col]. One block per row so a[row] is a
// register and the only strided read left is b[col], which every thread in the block hits anyway.
__global__ void k_upd_f(float* w, const float* g, const float* a, const float* b, int64_t cols,
                        float lr, float wd, float gscale, const float* clip_sc){
  const int64_t r = blockIdx.x;
  const float ka = lr*a[r]*gscale*clip_sc[0];
  const float dcy = 1.f - lr*wd;
  float* wr = w + r*cols;
  const float* gr = g + r*cols;
  for(int64_t c = threadIdx.x; c < cols; c += blockDim.x)
    wr[c] = wr[c]*dcy - ka*b[c]*gr[c];
}

__global__ void k_upd_nf(float* w, const float* g, const float* nu, int64_t n, float lr, float wd,
                         float gscale, float eps1, const float* clip_sc){
  // Grid-stride, because nb_blocks() caps the grid and a vector can be longer than the cap.
  const int64_t stride = (int64_t)blockDim.x*gridDim.x;
  const float dcy = 1.f - lr*wd, kc = lr*clip_sc[0]*gscale;
  for(int64_t i = blockIdx.x*(int64_t)blockDim.x + threadIdx.x; i < n; i += stride)
    w[i] = w[i]*dcy - kc*g[i]*rsqrtf(nu[i] + eps1);
}

// Same shape as AdamW's k_gsq / Muon's k_mgsq: one atomicAdd per block, grid capped by the caller.
// Here the atomic is harmless — this scalar only feeds the [step] line's gnorm and the clip threshold,
// neither of which a gate reads byte-exactly.
__global__ void k_afgsq(const float* g, float* out, int64_t n){
  int64_t stride = (int64_t)blockDim.x*gridDim.x;
  float acc = 0.f;
  for(int64_t i = blockIdx.x*(int64_t)blockDim.x + threadIdx.x; i < n; i += stride){
    float v = g[i]; acc += v*v;
  }
  __shared__ float sh[AF_T]; tree_sum(acc, sh);
  if(threadIdx.x == 0) atomicAdd(out, sh[0]);
}
} // namespace

// Rows per column-block in k_col_part. The split exists to fill the card: one block per AF_T columns
// would put 19 blocks on a T4 for a [C,C] matrix at C=4736, so aim for ~512 of them and cap at 64 so
// the partial array stays small and the fold stays a loop of at most 64 adds.
static int64_t af_splits(int64_t rows, int64_t cols){
  const int64_t bc = (cols + AF_T - 1)/AF_T;
  int64_t s = std::min<int64_t>(64, std::max<int64_t>(1, 512/bc));
  return std::min(s, std::max<int64_t>(1, rows));
}

void Adafactor::grow(int64_t& cap, void*& p, int64_t n){
  if(n <= cap) return;
  if(p) cudaFree(p);
  SOW_CUDA(cudaMalloc(&p, sizeof(float)*(size_t)n));
  cap = n;
}

// ---------------------------------------------------------------------------
// init: every parameter, with the lr/wd its AdamW group would have given it.
// ---------------------------------------------------------------------------
bool Adafactor::init(const Model& mdl, std::string& err){
  items.clear(); t = 0; state_bytes = 0; owned_items = 0; factored_items = 0;
  sharded = ddp::on();
  int64_t rlo = 0, rhi = 0;
  if(sharded) ddp::owned_range(rlo, rhi);

  std::map<Tensor*,std::pair<int64_t,int64_t>> span;   // t -> {flat offset, numel}
  std::map<Tensor*,std::string> names;
  std::map<Tensor*,std::pair<float,float>> grp;        // t -> {lr_scale, wd}, from the AdamW groups
  int64_t off = 0;
  for(auto& p : mdl.params){ span[p.t] = {off, p.t->numel}; names[p.t] = p.name; off += p.t->numel; }
  const float gs[3] = {1.f, 2.f, 1.f};
  const float gw[3] = {0.f, 0.f, mdl.cfg.weight_decay};
  for(int g = 0; g < 3; g++) for(Tensor* p : mdl.group(g)) grp[p] = {gs[g], gw[g]};

  int64_t max_rows = 0, max_cols = 0, max_part = 0, max_n = 0;
  auto add=[&](Tensor* p){
    Item it; it.p = p; it.name = names.count(p) ? names[p] : std::string();
    it.rows = p->ndim() > 0 ? p->dim(0) : 1;
    it.cols = p->numel / it.rows;
    it.factored = adaf_factored(p);
    auto gp = grp.count(p) ? grp[p] : std::make_pair(1.f, 0.f);
    it.lr_scale = gp.first; it.wd = gp.second;
    const int64_t lo = span.count(p) ? span[p].first : 0, n = p->numel;
    if(it.factored){
      // Whole-tensor ownership. A cut inside the matrix is not something to work around: the column
      // factor is a sum over rows and `a` needs the sum of the row factor, so a rank that holds half a
      // matrix would publish a normalised-looking update built from half the normalisation.
      it.mine = !sharded || (lo >= rlo && lo + n <= rhi);
      if(sharded && !it.mine && lo < rhi && lo + n > rlo){
        err = "Adafactor: " + it.name + " [" + std::to_string((long long)it.rows) + ","
            + std::to_string((long long)it.cols) + "] is split across ranks at flat "
            + std::to_string((long long)std::max(rlo, lo))
            + " — the factored moment needs it whole (ddp snaps the cut for these tensors; "
              "zero_cut=ns is the knob that asks for a boundary)";
        return false;
      }
      it.off = 0; it.len = it.mine ? n : 0;
      // An int8 master requantises from the rows it owns, so a whole matrix is also the condition
      // under which the write-back is legal (adamw.cu:191 refuses the same case for the same reason).
    } else {
      it.mine = true;
      // The flat intersection with this rank's range, then RELATIVED to the tensor: `off` is an index
      // into p->d (and into its grad), exactly like AdamW::Item::off. Keeping the flat number here was
      // an out-of-bounds read of a vector two tensors away — and Muon's lo/hi, which this was copied
      // from, are only ever an OWNERSHIP test, never a pointer offset.
      const int64_t a = sharded ? std::max(lo, rlo) : lo, b = sharded ? std::min(lo + n, rhi) : lo + n;
      it.off = std::max<int64_t>(0, a - lo);
      it.len = std::max<int64_t>(0, b - a);
      if(p->q && sharded && (it.off != 0 || it.len != n)){
        err = "Adafactor: " + it.name + " is an int8 master below the factoring threshold ("
            + std::to_string((long long)it.rows) + "x" + std::to_string((long long)it.cols)
            + ") and ZeRO-1 cuts it at flat " + std::to_string((long long)it.off)
            + " — requantising a slice would rewrite the row scales from part of a row";
        return false;
      }
    }
    if(it.len > 0){
      it.state_len = it.factored ? (it.rows + it.cols) : it.len;
      // The state is arena-tracked, exactly like AdamW's m/v and Muon's buffer: these are the bytes the
      // memory ladder's `s` term is pricing, and a gate that reads arena_peak has to see them.
      it.nu_r = new Tensor(); it.nu_r->dev_ = Dev::CUDA;
      it.nu_r->shape = it.factored ? std::vector<int64_t>{it.rows} : std::vector<int64_t>{it.len};
      it.nu_r->numel = it.factored ? it.rows : it.len;
      it.nu_r->d = (float*)dev_alloc(sizeof(float)*(size_t)it.nu_r->numel); it.nu_r->fill(0.f);
      if(it.factored){
        it.nu_c = new Tensor(); it.nu_c->dev_ = Dev::CUDA; it.nu_c->shape = std::vector<int64_t>{it.cols};
        it.nu_c->numel = it.cols;
        it.nu_c->d = (float*)dev_alloc(sizeof(float)*(size_t)it.cols); it.nu_c->fill(0.f);
      }
      state_bytes += 4*it.state_len;
      owned_items++;
      if(it.factored){
        factored_items++;
        max_rows = std::max(max_rows, it.rows); max_cols = std::max(max_cols, it.cols);
        max_part = std::max(max_part, af_splits(it.rows, it.cols)*it.cols);
      } else {
        max_n = std::max(max_n, it.len);
        // The non-factored pass writes one partial per grid block; nb_blocks caps that at 1024.
        max_part = std::max(max_part, (int64_t)nb_blocks(it.len));
      }
      max_n = std::max(max_n, it.p->q ? it.p->numel : 0);   // the int8 decode is whole-matrix
    }
    items.push_back(it);
    return true;
  };
  for(auto& p : mdl.params) if(!add(p.t)) return false;
  active = owned_items > 0;
  if(!active) return true;

  // Scratch for one item at a time. cap_w covers the largest fp32 row-block OR the largest int8 master
  // decoded whole — the same transient AdamW's fp32_master is, and under opt=adafactor AdamW never
  // allocates its own, so the two do not double up.
  grow(cap_rb,   (void*&)sc_rb,   std::max(max_rows, (int64_t)1));
  grow(cap_a,    (void*&)sc_a,    std::max(max_rows, (int64_t)1));
  grow(cap_b,    (void*&)sc_b,    std::max(max_cols, (int64_t)1));
  grow(cap_part, (void*&)sc_part, std::max(max_part, std::max(max_rows, (int64_t)1)));
  grow(cap_w,    (void*&)sc_w,    std::max(max_n,    (int64_t)1));
  SOW_CUDA(cudaMalloc((void**)&sc_scal, sizeof(float)*4));
  SOW_CUDA(cudaMemset(sc_scal, 0, sizeof(float)*4));
  SOW_CUDA(cudaMalloc((void**)&sc_gn, 4));
  return true;
}

float Adafactor::gsq(){
  if(!active) return 0.f;
  SOW_CUDA(cudaMemset(sc_gn, 0, 4));
  for(auto& it : items){ if(!it.p->grad || it.len <= 0 || !it.mine) continue;
    k_afgsq<<<nb_blocks(it.len), AF_T>>>(it.p->grad->d + it.off, sc_gn, it.len); }
  float hs; SOW_CUDA(cudaMemcpy(&hs, sc_gn, 4, cudaMemcpyDeviceToHost));
  return hs;
}

void Adafactor::zero_grad(){ for(auto& it : items) if(it.p->grad) it.p->grad->fill(0.f); }

void Adafactor::apply(float base_lr, float gscale){
  if(!active) return;
  t++;
  // rho_t = max(rho_inf, 1 - t^-beta2). The paper's floor is what makes step 1 a step at all: without
  // the max, 1 - 1^-0.8 == 0 and both factors would stay zero (which is 2.0's bug, adafactor.h header).
  const float rho = std::max(rho_inf, 1.f - std::pow((float)t, -beta2));
  const float om  = 1.f - rho;
  // sc_scal: [0] sum_k nu_r[k], [1] folded sum of u^2, [2] inv_clip.
  for(auto& it : items){
    if(!it.p->grad || it.len <= 0 || !it.mine) continue;
    const float lr = base_lr*it.lr_scale;
    if(lr == 0.f) continue;                 // A step at lr 0 must not move the master, must not age the
                                            // factors and must not requantise either — which is what
                                            // makes the byte-identity arm of the gate an exact check.
    const float* g = it.p->grad->d + it.off;
    // The master an update lands on: fp32 leaves in place (at the rank's slice offset — the state is
    // sliced too, so all three pointers move by `off` together), int8 masters through the transient,
    // decoded whole because the row scales are per row of the whole matrix.
    float* w = it.p->q ? sc_w : it.p->d + it.off;
    if(it.p->q) tern8_decode(it.p, sc_w);

    if(it.factored){
      const int64_t rows = it.rows, cols = it.cols;
      const int64_t splits = af_splits(rows, cols), slice = (rows + splits - 1)/splits;
      k_row_mean<<<(int)rows, AF_T>>>(g, sc_rb, cols, gscale);
      dim3 grd((unsigned)((cols + AF_T - 1)/AF_T), (unsigned)splits);
      k_col_part<<<grd, AF_T>>>(g, sc_part, rows, cols, slice, gscale);
      k_blend_row<<<eblocks(rows), AF_T>>>(it.nu_r->d, sc_rb, rows, rho, om, eps2);
      k_sum1<<<1, AF_T>>>(it.nu_r->d, rows, sc_scal);
      k_make_a<<<eblocks(rows), AF_T>>>(it.nu_r->d, sc_scal, sc_a, rows, eps1);
      k_col_blend<<<eblocks(cols), AF_T>>>(it.nu_c->d, sc_part, sc_b, cols, rows, splits,
                                          rho, om, eps1, eps2);
      if(clip > 0.f){
        k_rms_f<<<(int)rows, AF_T>>>(g, sc_a, sc_b, sc_part, cols, gscale);
        k_sum1<<<1, AF_T>>>(sc_part, rows, sc_scal + 1);
      }
      k_clip_scale<<<1, 1>>>(sc_scal + 1, sc_scal + 2, it.p->numel, clip);
      k_upd_f<<<(int)rows, AF_T>>>(w, g, sc_a, sc_b, cols, lr, it.wd, gscale, sc_scal + 2);
    } else {
      const int64_t n = it.len;
      const int nb = nb_blocks(n);
      k_sq_rms_nf<<<nb, AF_T>>>(it.nu_r->d, g, sc_part, n, rho, om, eps1, eps2, gscale);
      k_sum1<<<1, AF_T>>>(sc_part, nb, sc_scal + 1);
      k_clip_scale<<<1, 1>>>(sc_scal + 1, sc_scal + 2, n, clip);
      k_upd_nf<<<nb, AF_T>>>(w, g, it.nu_r->d, n, lr, it.wd, gscale, eps1, sc_scal + 2);
    }
    // The re-encode carries the engine's dither (ops.cu:201-224), which is what keeps a sub-quantum
    // update from vanishing. 2.0 has the same write-back and the same reliance on it — and no fp32
    // shadow, the trap adafactor.h:1-40 records; here the transient is per step, not persistent, so
    // accumulation across steps is the dither's job and nothing else's.
    if(it.p->q) tern8_encode(it.p, sc_w, tern8_sr());
  }
}

// ---------------------------------------------------------------------------
// The side file. "SADF": one header, then one blob per item this rank allocated — the factored pair, or
// the full-size moment of the owned slice. It never goes inside the SOWC checkpoint, whose layout
// sowc2pt.py and 2.1's evaluator read positionally.
// ---------------------------------------------------------------------------
static bool rd(FILE* f, void* p, size_t n){ return fread(p,1,n,f) == n; }

bool Adafactor::save_state(const char* path, long step_no, long tokens) const {
  if(!active) return false;
  std::string tmp = std::string(path) + ".tmp";
  FILE* f = fopen(tmp.c_str(),"wb");
  if(!f){ fprintf(stderr,"adafactor save: cannot open %s\n",tmp.c_str()); return false; }
  int32_t w = ddp::world(), r = ddp::rank();
  fwrite("SADF",1,4,f);
  int32_t ver = 1; fwrite(&ver,4,1,f);
  fwrite(&w,4,1,f); fwrite(&r,4,1,f);
  int64_t st = (int64_t)t, sn = step_no, tk = tokens;
  fwrite(&st,8,1,f); fwrite(&sn,8,1,f); fwrite(&tk,8,1,f);
  int32_t cnt = (int32_t)owned_items; fwrite(&cnt,4,1,f);
  for(auto& it : items){
    if(it.state_len <= 0) continue;                  // the peer's, or an empty slice
    int32_t nl = (int32_t)it.name.size(); fwrite(&nl,4,1,f); fwrite(it.name.data(),1,nl,f);
    fwrite(&it.rows,8,1,f); fwrite(&it.cols,8,1,f);
    int32_t fac = it.factored ? 1 : 0; fwrite(&fac,4,1,f);
    fwrite(&it.off,8,1,f); fwrite(&it.len,8,1,f);
    std::vector<float> a((size_t)it.nu_r->numel), b((size_t)(it.factored ? it.cols : 0));
    it.nu_r->to_host(a.data());
    fwrite(a.data(),4,(size_t)it.nu_r->numel,f);
    if(it.factored){ it.nu_c->to_host(b.data()); fwrite(b.data(),4,(size_t)it.cols,f); }
  }
  fclose(f);
  if(rename(tmp.c_str(),path) != 0){ fprintf(stderr,"adafactor save: rename -> %s failed\n",path); return false; }
  return true;
}

bool Adafactor::load_state(const char* path){
  FILE* f = fopen(path,"rb");
  if(!f){ fprintf(stderr,"adafactor load: cannot open %s\n",path); return false; }
  char magic[4]; int32_t ver = 0, w = 1, r = 0, cnt = 0, fac = 0;
  int64_t st = 0, sn = 0, tk = 0;
  bool ok = rd(f,magic,4) && !memcmp(magic,"SADF",4) && rd(f,&ver,4) && ver == 1
            && rd(f,&w,4) && rd(f,&r,4) && rd(f,&st,8) && rd(f,&sn,8) && rd(f,&tk,8) && rd(f,&cnt,4);
  if(!ok){ fprintf(stderr,"adafactor load: bad header in %s\n",path); fclose(f); return false; }
  // A world=1 file holds the whole model, one blob per item, so it is a legitimate seed for a two-rank
  // run: each rank takes the items it now owns and leaves the rest (Muon's .mub does the same).
  const bool whole_model = (w == 1);
  if(!whole_model && (w != ddp::world() || r != ddp::rank())){
    fprintf(stderr,"adafactor load: %s is rank %d of world %d, this rank is %d of %d\n",
            path,r,w,ddp::rank(),ddp::world()); fclose(f); return false;
  }
  int restored = 0, foreign = 0;
  for(int32_t i = 0; i < cnt; i++){
    int32_t nl; int64_t rows = 0, cols = 0, off = 0, len = 0;
    if(!rd(f,&nl,4) || nl < 0) break;
    std::string nm((size_t)nl,'\0'); if(nl && !rd(f,&nm[0],nl)) break;
    if(!rd(f,&rows,8) || !rd(f,&cols,8) || !rd(f,&fac,4) || !rd(f,&off,8) || !rd(f,&len,8)) break;
    // Read the blobs into a host buffer, then hand them to the item that matches on
    // name+shape+slice. A file from a different model shape therefore restores nothing and says so,
    // instead of filling a factor with the wrong extent.
    std::vector<float> a, b;
    const int64_t na = fac ? rows : len;
    a.resize((size_t)na); b.resize(fac ? (size_t)cols : 0);
    if(!rd(f,a.data(),4*(size_t)na)) break;
    if(fac && !rd(f,b.data(),4*(size_t)cols)) break;
    Adafactor::Item* slot = nullptr;
    for(auto& it : items)
      if(it.state_len > 0 && it.name == nm && it.factored == (fac != 0) &&
         it.rows == rows && it.cols == cols && it.off == off && it.len == len){ slot = &it; break; }
    if(!slot || !slot->nu_r){ foreign++; continue; }        // an item this rank does not step
    slot->nu_r->from_host(a.data());
    if(fac) slot->nu_c->from_host(b.data());
    restored++;
  }
  t = (long)st; state_step = (long)sn; state_tokens = (long)tk; fclose(f);
  printf("[resume] rank %d: adafactor factors %d/%d from %s, adaf_step=%lld%s\n", ddp::rank(), restored,
         (int)owned_items, path, (long long)st,
         (whole_model && ddp::world() > 1) ? "  (whole-model file: the rest belongs to the peer)" : "");
  fflush(stdout);
  if(restored != owned_items){
    fprintf(stderr,"adafactor load: incomplete (%d/%d), %d blob(s) in the file are not mine\n",
            restored,(int)owned_items,foreign);
    return false;
  }
  return true;
}

} // namespace sow
