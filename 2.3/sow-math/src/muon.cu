// sow-math 2.2 — Muon implementation (fp32, cuBLAS for the Newton-Schulz GEMMs).
#include "muon.h"
#include "ddp.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <vector>

namespace sow {

bool muon_takes(const std::string& name, const Tensor* p){
  if(p->ndim() != 2) return false;                                  // matrices only
  if(name.rfind("emb.", 0) == 0 || name.rfind("head.", 0) == 0) return false;
  return name.find(".weight") != std::string::npos;                 // LoRA pairs have no suffix
}

namespace {
constexpr int TS = 32;

// Same shape as AdamW's k_gsq: one atomicAdd per block, grid capped by the caller.
__global__ void k_mgsq(const float* g, float* out, int64_t n){
  int64_t stride = (int64_t)blockDim.x*gridDim.x;
  float acc = 0;
  for(int64_t i = blockIdx.x*(int64_t)blockDim.x + threadIdx.x; i < n; i += stride){
    float v = g[i]; acc += v*v;
  }
  __shared__ float sh[256]; sh[threadIdx.x] = acc; __syncthreads();
  for(int s=128; s>0; s>>=1){ if(threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x+s]; __syncthreads(); }
  if(threadIdx.x == 0) atomicAdd(out, sh[0]);
}

// buf = mom*buf + g   (the reference's buf.mul_(m).add_(g): sum form, no (1-m) factor — and it
// does not matter, because the quintic divides the update by its own norm right afterwards).
// Also accumulates ||u||^2 for THIS matrix into `gsq`, so the normalise pass can read it on
// device: a host round-trip per matrix would put a sync in front of all 15 GEMMs of every matrix.
__global__ void k_mom(const float* g, float* buf, float* u, float* gsq, int64_t n,
                      float mom, int nesterov, float gscale){
  int64_t stride = (int64_t)blockDim.x*gridDim.x;
  float acc = 0;
  for(int64_t i = blockIdx.x*(int64_t)blockDim.x + threadIdx.x; i < n; i += stride){
    float gi = g[i]*gscale;
    float b = mom*buf[i] + gi; buf[i] = b;
    float ui = nesterov ? gi + mom*b : b; u[i] = ui;
    acc += ui*ui;
  }
  __shared__ float sh[256]; sh[threadIdx.x] = acc; __syncthreads();
  for(int s=128; s>0; s>>=1){ if(threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x+s]; __syncthreads(); }
  if(threadIdx.x == 0) atomicAdd(gsq, sh[0]);
}

// Put one matrix into the layout the quintic runs in: X = u/(||u||+eps), physically transposed
// when that means putting the small dimension on the outside (the iteration then costs
// 6*min^2*max instead of 6*max^2*min, and every GEMM below is row-major with no trans flag).
// `gsq == nullptr` means scale by 1 — that is the transpose-back pass, which exists so the update
// reaches p as a coalesced elementwise add instead of a strided read.
__global__ void k_layout(const float* u, float* w, int R, int C, const float* gsq, float eps,
                         int tflag){
  float sc = gsq ? 1.f/(std::sqrt(*gsq) + eps) : 1.f;
  if(!tflag){
    int64_t n = (int64_t)R*C, stride = (int64_t)blockDim.x*gridDim.x;
    for(int64_t i = blockIdx.x*(int64_t)blockDim.x + threadIdx.x; i < n; i += stride) w[i] = u[i]*sc;
    return;
  }
  // The block is (TS, TS/4) = 256 threads, so one thread walks TS/blockDim.y rows of the tile.
  // Skipping that loop was the bug: 3/4 of tile[] stayed uninitialised, so every tall matrix got
  // a garbage [C,R] and the quintic blew it up to NaN.
  __shared__ float tile[TS][TS+1];
  const int C0 = blockIdx.x*TS;                  // column base of u == row base of w
  const int R0 = blockIdx.y*TS;                  // row base of u    == column base of w
  for(int j = 0; j < TS; j += blockDim.y){
    const int c = C0 + threadIdx.x, r = R0 + j + threadIdx.y;
    if(c < C && r < R) tile[j+threadIdx.y][threadIdx.x] = u[(int64_t)r*C + c]*sc;
  }
  __syncthreads();
  for(int j = 0; j < TS; j += blockDim.y){
    const int b = R0 + threadIdx.x, a = C0 + j + threadIdx.y;   // w[a][b] = u[b][a]
    if(a < C && b < R) w[(int64_t)a*R + b] = tile[threadIdx.x][j+threadIdx.y];
  }
}

// The quintic is  X <- a*X + b*(A@X) + c*(A@(A@X))  with A = X@X^T. The first two terms here, the
// third one folded into the following GEMM via beta=1.
__global__ void k_axpy2(float* w, const float* Bt, int64_t n, float a, float b){
  int64_t i = blockIdx.x*(int64_t)blockDim.x + threadIdx.x; if(i >= n) return;
  w[i] = a*w[i] + b*Bt[i];
}

// p = p*(1 - lr*wd) - lr*ascale*w   — decay in the same decoupled form AdamW uses here.
__global__ void k_apply(float* p, const float* w, int64_t n, float step, float lr_wd){
  int64_t i = blockIdx.x*(int64_t)blockDim.x + threadIdx.x; if(i >= n) return;
  p[i] = p[i]*(1.f - lr_wd) - step*w[i];
}

static inline int eblocks(int64_t n){ return (int)std::min<int64_t>((n+255)/256, 1<<20); }
} // namespace

bool Muon::init(const Model& mdl, std::string& err){
  items.clear(); t = 0; owned_mats = 0;
  const bool sharded = ddp::on();
  int64_t rlo = 0, rhi = 0;
  if(sharded) ddp::owned_range(rlo, rhi);
  // The same checkpoint-order walk AdamW::init uses: both optimisers must slice on one set of
  // numbers, or the exchange and the state disagree by an element at every boundary.
  std::map<Tensor*,std::pair<int64_t,int64_t>> span;
  int64_t acc = 0;
  for(auto& p : mdl.params){ span[p.t] = {acc, p.t->numel}; acc += p.t->numel; }

  int64_t max_n = 0, max_min = 0;
  for(auto& pr : mdl.params){
    if(!muon_takes(pr.name, pr.t)) continue;
    Item it; it.p = pr.t; it.name = pr.name;
    it.rows = pr.t->dim(0); it.cols = pr.t->dim(1);
    it.ascale = std::sqrt(std::max(1.f, (float)it.rows/(float)it.cols));
    const int64_t lo = span[pr.t].first, hi = lo + span[pr.t].second;
    it.mine = !sharded || (lo >= rlo && hi <= rhi);
    // A cut inside a matrix is not something to work around: half an orthogonalised matrix looks
    // like a normal update and trains like noise. ddp aligns its cut point precisely to avoid this,
    // so arriving here means that alignment broke.
    if(sharded && !it.mine && lo < rhi && hi > rlo){
      err = "Muon: " + pr.name + " [" + std::to_string((long long)it.rows) + ","
          + std::to_string((long long)it.cols) + "] is split across ranks at flat "
          + std::to_string((long long)std::max(rlo, lo)) + " — Newton-Schulz needs it whole";
      return false;
    }
    if(it.mine){
      it.buf = new Tensor(); it.buf->dev_ = Dev::CUDA; it.buf->shape = pr.t->shape;
      it.buf->numel = pr.t->numel;
      it.buf->d = (float*)dev_alloc(sizeof(float)*(size_t)pr.t->numel); it.buf->fill(0.f);
      owned_mats++;
      max_n = std::max(max_n, pr.t->numel);
      max_min = std::max(max_min, std::min(it.rows, it.cols));
    }
    items.push_back(it);
  }
  active = owned_mats > 0;
  state_elems = 0; for(auto& it : items) if(it.mine) state_elems += it.p->numel;
  if(!active) return true;

  // Scratch for one matrix at a time. Everything runs on one stream, so the buffers can be
  // reused across items as long as the launches stay in order — which they do. Sized from the
  // matrices THIS rank owns: under world=2 the peer's biggest matrix never buys a byte here.
  SOW_CUDA(cudaMalloc((void**)&sc_u, sizeof(float)*(size_t)max_n));
  SOW_CUDA(cudaMalloc((void**)&sc_w, sizeof(float)*(size_t)max_n));
  SOW_CUDA(cudaMalloc((void**)&sc_b, sizeof(float)*(size_t)max_n));
  SOW_CUDA(cudaMalloc((void**)&sc_a, sizeof(float)*(size_t)max_min*max_min));
  // One ||u||^2 per matrix; k_mom fills it and k_layout reads it, both on the same stream.
  // Indexed by item, so it covers the peer's matrices too — they are simply never written.
  SOW_CUDA(cudaMalloc((void**)&sc_n, sizeof(float)*items.size()));
  SOW_CUDA(cudaMalloc((void**)&sc_clip, 4));
  return true;
}

float Muon::gsq(){
  if(!active) return 0.f;
  cudaMemset(sc_clip, 0, 4);
  // Only MY matrices: the peer's grads on this card are this rank's local contribution, not the
  // cross-rank mean, and ddp::share_norm() adds the two halves into one number on both ranks.
  for(auto& it : items){ if(!it.mine || !it.p->grad) continue;
    k_mgsq<<<eblocks(it.p->numel),256>>>(it.p->grad->d, sc_clip, it.p->numel); }
  float hs; SOW_CUDA(cudaMemcpy(&hs, sc_clip, 4, cudaMemcpyDeviceToHost));
  return hs;
}

void Muon::zero_grad(){ for(auto& it : items) if(it.p->grad) it.p->grad->fill(0.f); }

void Muon::apply(float base_lr, float gscale){
  if(!active) return;
  // Reference: frac = min(step/500,1); momentum = (1-frac)*0.85 + frac*0.95.
  float m = mom;
  if(mom_warm > 0) m = mom_start + (mom - mom_start)*std::min(1.f, (float)t/(float)mom_warm);
  float lr = base_lr*lr_scale;
  t++;

  FILE *fg = nullptr, *fw = nullptr, *fb = nullptr;
  const bool rec = !record_prefix.empty();
  if(rec){
    fg = fopen((record_prefix+"_g.bin").c_str(),"wb");
    fw = fopen((record_prefix+"_w.bin").c_str(),"wb");
    fb = fopen((record_prefix+"_b.bin").c_str(),"wb");
    FILE* fh = fopen((record_prefix+"_hdr.txt").c_str(),"w");
    fprintf(fh,"t=%ld lr=%.9g gscale=%.9g momentum=%.9g mom_start=%.9g mom_warm=%d nesterov=%d "
               "ns_steps=%d eps=%.9g a=%.9g b=%.9g c=%.9g wd=%.9g items=%zu\n",
            t-1, lr, gscale, m, mom_start, mom_warm, (int)nesterov, ns_steps, ns_eps, ns_a, ns_b,
            ns_c, wd, items.size());
    fclose(fh);
    FILE* fi = fopen((record_prefix+"_idx.txt").c_str(),"w");
    for(auto& it : items) if(it.mine)
      fprintf(fi,"%s %lld %lld\n",it.name.c_str(),(long long)it.rows,(long long)it.cols);
    fclose(fi);
  }

  // One pass per matrix, on one stream: reading ||u||^2 from device memory is what lets momentum,
  // normalise and the 15 GEMMs queue up behind each other with no host in between. They cannot be
  // split into "all momentum first, all GEMMs second" — sc_u is one matrix wide, so the second pass
  // would normalise whatever the last matrix left in it.
  std::vector<float> host;
  cudaMemset(sc_n, 0, sizeof(float)*items.size());
  for(size_t i = 0; i < items.size(); i++){
    Item& it = items[i]; if(!it.mine || !it.p->grad) continue;
    const int64_t n = it.p->numel;
    const int R = (int)it.rows, C = (int)it.cols;
    const int m0 = std::min(R,C), n0 = std::max(R,C);       // [m0,n0]: the narrow-side layout
    // The buffer is overwritten in place, so the pre-step state has to leave the device first. With
    // grad and momentum together the test can rebuild u for ANY step, not only the first one -- and
    // only from step 2 on does ffn.key (the rows>cols matrix, whose grad is 0 at step 1 because
    // ffn.value is zero-init) actually exercise the transposed layout.
    if(rec && fg && fw && fb){
      host.resize((size_t)n);
      SOW_CUDA(cudaMemcpy(host.data(), it.p->grad->d, sizeof(float)*(size_t)n, cudaMemcpyDeviceToHost));
      fwrite(host.data(),4,(size_t)n,fg);
      SOW_CUDA(cudaMemcpy(host.data(), it.buf->d, sizeof(float)*(size_t)n, cudaMemcpyDeviceToHost));
      fwrite(host.data(),4,(size_t)n,fb);
    }
    k_mom<<<eblocks(n),256>>>(it.p->grad->d, it.buf->d, sc_u, sc_n+i, n, m, (int)nesterov, gscale);
    if(R > C) k_layout<<<dim3((C+TS-1)/TS,(R+TS-1)/TS),dim3(TS,TS/4)>>>(sc_u, sc_w, R, C, sc_n+i, ns_eps, 1);
    else      k_layout<<<eblocks(n),256>>>(sc_u, sc_w, R, C, sc_n+i, ns_eps, 0);
    for(int k = 0; k < ns_steps; k++){
      linalg::gemm(m0,m0,n0, sc_w,false, sc_w,true,  sc_a);          // A = X X^T   [m0,m0]
      linalg::gemm(m0,n0,m0, sc_a,false, sc_w,false, sc_b);          // B = A X     [m0,n0]
      k_axpy2<<<eblocks((int64_t)m0*n0),256>>>(sc_w, sc_b, (int64_t)m0*n0, ns_a, ns_b);
      linalg::gemm(m0,n0,m0, sc_a,false, sc_b,false, sc_w, ns_c, 1.f);  // W += c A B
    }
    if(rec && fg && fw && fb){
      host.resize((size_t)m0*n0);
      SOW_CUDA(cudaMemcpy(host.data(), sc_w, sizeof(float)*(size_t)m0*n0, cudaMemcpyDeviceToHost));
      fwrite(host.data(),4,(size_t)m0*n0,fw);
    }
    // Back to [R,C] before touching the master weights, so the update is a coalesced elementwise
    // add instead of a strided read.
    if(R > C) k_layout<<<dim3((R+TS-1)/TS,(C+TS-1)/TS),dim3(TS,TS/4)>>>(sc_w, sc_u, m0, n0, nullptr, 0.f, 1);
    // An int8 master (P3 item 1) is updated through a transient fp32 copy, then requantised with the
    // engine's own reduction. `sc_b` is the last quintic term and is dead from here on, so the copy
    // buys no new allocation -- and no fp32 master ever comes back to the arena, which is the point.
    float* master = it.p->q ? sc_b : it.p->d;
    if(it.p->q) tern8_decode(it.p, master);
    k_apply<<<eblocks(n),256>>>(master, (R > C) ? sc_u : sc_w, n, lr*it.ascale, lr*wd);
    // The re-encode is where a sub-quantum step would be lost, so it is the write-back that carries
    // the dither (ops.cu:201-224) — without it Muon's ~4e-5 updates never reach a code at all.
    if(it.p->q) tern8_encode(it.p, master, tern8_sr());
  }
  if(rec){ if(fg) fclose(fg); if(fw) fclose(fw); if(fb) fclose(fb); record_prefix.clear(); }
}

bool Muon::save_state(const char* path, long step_no, long tokens) const {
  if(!active) return false;
  std::string tmp = std::string(path) + ".tmp";
  FILE* f = fopen(tmp.c_str(),"wb");
  if(!f){ fprintf(stderr,"muon save: cannot open %s\n",tmp.c_str()); return false; }
  fwrite("SMUB",1,4,f);
  int32_t ver = 2, cnt = (int32_t)owned_mats;
  int32_t rw = ddp::world(), rr = ddp::rank();
  int64_t st = (int64_t)t, sn = step_no, tk = tokens;
  fwrite(&ver,4,1,f); fwrite(&st,8,1,f); fwrite(&sn,8,1,f); fwrite(&tk,8,1,f); fwrite(&cnt,4,1,f);
  fwrite(&rw,4,1,f); fwrite(&rr,4,1,f);
  std::vector<float> h;
  for(auto& it : items){
    if(!it.mine) continue;                        // the peer's buffers do not exist on this card
    int32_t nl = (int32_t)it.name.size(); fwrite(&nl,4,1,f); fwrite(it.name.data(),1,nl,f);
    fwrite(&it.p->numel,8,1,f);
    h.resize((size_t)it.p->numel); it.buf->to_host(h.data());
    fwrite(h.data(),4,(size_t)it.p->numel,f);
  }
  fclose(f);
  if(rename(tmp.c_str(),path) != 0){ fprintf(stderr,"muon save: rename -> %s failed\n",path); return false; }
  return true;
}

bool Muon::load_state(const char* path){
  FILE* f = fopen(path,"rb");
  if(!f){ fprintf(stderr,"muon load: cannot open %s\n",path); return false; }
  char magic[4]; int32_t ver = 0, cnt = 0; int64_t st=0, sn=0, tk=0; int32_t rw=1, rr=0;
  bool ok = fread(magic,1,4,f)==4 && !memcmp(magic,"SMUB",4)
            && fread(&ver,4,1,f)==1 && (ver==1 || ver==2) && fread(&st,8,1,f)==1
            && fread(&sn,8,1,f)==1 && fread(&tk,8,1,f)==1 && fread(&cnt,4,1,f)==1;
  if(ok && ver == 2) ok = fread(&rw,4,1,f)==1 && fread(&rr,4,1,f)==1;
  if(!ok){ fprintf(stderr,"muon load: bad header in %s\n",path); fclose(f); return false; }
  // A file written by world=1 holds the WHOLE model, one slice per matrix, so it is a legitimate
  // seed for a two-rank run: each rank just takes the matrices it now owns. ver 1 predates world=2
  // and always means that; ver 2 says so in its own header. The reverse (a rank's half-file loaded
  // where the other half is expected) is refused below.
  const bool whole_model = (rw == 1);
  if(!whole_model && rw != ddp::world()){
    fprintf(stderr,"muon load: %s was written by world=%d, this run is world=%d\n",path,rw,ddp::world());
    fclose(f); return false;
  }
  if(!whole_model && rr != ddp::rank()){
    fprintf(stderr,"muon load: %s is rank %d's buffer file, this is rank %d\n",path,rr,ddp::rank());
    fclose(f); return false;
  }
  int restored = 0, foreign = 0; std::vector<float> h;
  for(int32_t i = 0; i < cnt; i++){
    int32_t nl; int64_t len;
    if(fread(&nl,4,1,f)!=1 || nl<0) break;
    std::string nm((size_t)nl,'\0'); if(nl && fread(&nm[0],1,nl,f)!=(size_t)nl) break;
    if(fread(&len,8,1,f)!=1 || len<=0) break;
    h.resize((size_t)len); if(fread(h.data(),4,(size_t)len,f)!=(size_t)len) break;
    Muon::Item* slot = nullptr;
    for(auto& it : items) if(it.mine && it.name==nm && it.p->numel==len){ slot=&it; break; }
    if(!slot){ foreign++; continue; }              // a matrix the peer owns: not this rank's to take
    slot->buf->from_host(h.data()); restored++;
  }
  t = (long)st; state_step = (long)sn; state_tokens = (long)tk; fclose(f);
  printf("[resume] rank %d: muon buffers %d/%d from %s, muon_step=%lld%s\n", ddp::rank(), restored,
         (int)owned_mats, path, (long long)st,
         (whole_model && ddp::world() > 1) ? "  (whole-model file: the rest belongs to the peer)" : "");
  fflush(stdout);
  if(restored != owned_mats){
    fprintf(stderr,"muon load: incomplete (%d/%d), %d slice(s) in the file are not mine\n",
            restored,(int)owned_mats,foreign);
    return false;
  }
  return true;
}

} // namespace sow
