// sow-math 2.2 — AdamW implementation (device kernels).
#include "adamw.h"
#include "ddp.h"
#include "muon.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>

namespace sow {

// One atomicAdd per block, not per element: the element-wise version put 191 M atomics on a
// single float and was 31 % of a training step. Grid is capped by the caller so a big tensor
// is walked with a strided loop instead of an atom per thread.
__global__ void k_gsq(const float* g, float* out, int64_t n){
  int64_t stride = (int64_t)blockDim.x*gridDim.x;
  float acc = 0;
  for(int64_t i = blockIdx.x*(int64_t)blockDim.x + threadIdx.x; i < n; i += stride){
    float v=g[i]; acc += v*v;
  }
  __shared__ float sh[256]; sh[threadIdx.x]=acc; __syncthreads();
  for(int s=128;s>0;s>>=1){ if(threadIdx.x<s) sh[threadIdx.x]+=sh[threadIdx.x+s]; __syncthreads(); }
  if(threadIdx.x==0) atomicAdd(out, sh[0]);
}
__global__ void k_adamw(float* p,const float* g,float* m,float* v,int64_t n,
                        float lr,float wd,float b1,float b2,float eps,
                        float bc1,float bc2,float gscale){
  int64_t i = blockIdx.x*(int64_t)blockDim.x+threadIdx.x;
  if(i>=n) return;
  float gi = g[i]*gscale;
  float mi = b1*m[i] + (1.f-b1)*gi;
  float vi = b2*v[i] + (1.f-b2)*gi*gi;
  m[i]=mi; v[i]=vi;
  float denom = sqrtf(vi/bc2)+eps;
  p[i] = p[i] - lr*wd*p[i] - lr*(mi/bc1)/denom;
}

// The flat span each parameter occupies in checkpoint order. ddp::layout() shards over exactly this
// order, so the optimizer must slice on the same numbers or the exchange and the state would
// disagree by an element at every boundary.
void AdamW::init(const Model& mdl, float b1_, float b2_, float eps_, Takes takes){
  b1=b1_; b2=b2_; eps=eps_; t=0; items.clear();
  sharded = ddp::on();
  int64_t rlo = 0, rhi = 0;
  if(sharded) ddp::owned_range(rlo, rhi);

  std::map<Tensor*,std::pair<int64_t,int64_t>> span;   // t -> {flat offset, numel}
  std::map<Tensor*,std::string> names;
  int64_t off = 0;
  for(auto& p : mdl.params){ span[p.t] = {off, p.t->numel}; names[p.t] = p.name; off += p.t->numel; }

  auto add=[&](std::vector<Tensor*> ps,float scale,float wd){
    for(Tensor* p: ps){
      // Muon owns the backbone matrices when it is on: one momentum buffer (4 B) instead of m,v
      // (8 B). The name is looked up through `names` because the predicate needs it.
      if(takes == Takes::MATRICES_TO_MUON && muon_takes(names[p], p)) continue;
      // ...and under opt=adafactor (item 3) AdamW steps nothing, so no m,v is ever allocated: the 8 B
      // this would have cost is the 8 B/param the memory ladder says a 13B run cannot spend.
      if(takes == Takes::NONE) continue;
      Item it; it.p=p; it.lr_scale=scale; it.wd=wd;
      auto sp = span.count(p) ? span[p] : std::make_pair((int64_t)0,(int64_t)0);
      int64_t lo = sp.first, n = sp.second;
      int64_t a = sharded ? std::max(lo, rlo) : lo;
      int64_t b = sharded ? std::min(lo+n, rhi) : lo+n;
      it.off = a - lo; it.len = std::max<int64_t>(0, b - a);
      it.name = names.count(p) ? names[p] : std::string();
      // An item whose whole tensor falls in the peer's range stays in the list (zero_grad() walks
      // it) but carries no state: that is the 8 B/param that ZeRO-1 removes from this card.
      if(it.len > 0){
        // Keep the full shape when unsharded so the on-disk SOWC optimizer section is unchanged.
        std::vector<int64_t> shp = sharded ? std::vector<int64_t>{it.len} : p->shape;
        it.m=new Tensor(); it.m->dev_=Dev::CUDA; it.m->shape=shp; it.m->numel=it.len;
        it.m->d=(float*)dev_alloc(sizeof(float)*(size_t)it.len); it.m->fill(0.f);
        it.v=new Tensor(); it.v->dev_=Dev::CUDA; it.v->shape=shp; it.v->numel=it.len;
        it.v->d=(float*)dev_alloc(sizeof(float)*(size_t)it.len); it.v->fill(0.f);
      }
      items.push_back(it);
    }
  };
  add(mdl.group(0), 1.f, 0.f);                       // lr_1x, no decay
  add(mdl.group(1), 2.f, 0.f);                        // att.w0 -> 2x lr, no decay
  add(mdl.group(2), 1.f, mdl.cfg.weight_decay);       // weight-decay group
}

void AdamW::zero_grad(){ for(auto& it:items) if(it.p->grad) it.p->grad->fill(0.f); }

// The gnorm the [step] line prints has to come from somewhere, and for a streamed leaf the slice is
// gone by the time gsq() reads it. So the squares are summed while the slice still exists, into a second
// accumulator: gsq() reads both and clears this one, which keeps one read-back per step (the same
// discipline that removed the per-micro-batch loss readback in train.cu).
static float* g_stream_gn = nullptr;

float AdamW::gsq(){
  static float* gn = nullptr;
  if(!gn) SOW_CUDA(cudaMalloc(&gn,4));
  SOW_CUDA(cudaMemset(gn,0,4));
  // accumulate ||g||^2 — grid capped so the atomic count stays at <=1024 per tensor.
  // Sharded: this is only this rank's half, and ddp::share_norm() turns it into the full sum.
  for(auto& it:items){ if(!it.p->grad || it.len<=0) continue; int64_t n=it.len;
    int64_t b=std::min<int64_t>((n+255)/256, 1024); if(!b)b=1;
    k_gsq<<<(int)b,256>>>(it.p->grad->d + it.off, gn, n); }
  float hs; SOW_CUDA(cudaMemcpy(&hs,gn,4,cudaMemcpyDeviceToHost));
  if(g_stream_gn){                                  // streamed slices: squared during backward
    float h2=0.f; SOW_CUDA(cudaMemcpy(&h2,g_stream_gn,4,cudaMemcpyDeviceToHost));
    SOW_CUDA(cudaMemset(g_stream_gn,0,4));         // cleared here, so the next step starts at zero
    hs+=h2; }
  return hs;
}

// One matrix wide, and only ever asked for by an int8 master leaf (P3 item 1). Raw cudaMalloc like
// Muon's sc_* scratch: it is a working buffer, not part of the arena the memory gates read.
static float* g_adaf_master = nullptr;
static int64_t g_adaf_master_n = 0;
static float* fp32_master(int64_t n){
  if(n > g_adaf_master_n){
    if(g_adaf_master) cudaFree(g_adaf_master);
    SOW_CUDA(cudaMalloc((void**)&g_adaf_master, sizeof(float)*(size_t)n));
    g_adaf_master_n = n;
  }
  return g_adaf_master;
}

// A streamed step needs the same transient: one slice of the master decoded to fp32, updated, and
// requantised. Same raw-cudaMalloc convention — a working buffer, not arena, not a byte of the ledger
// the memory gates read (which is why the gate reads the device totals too, not only arena_peak).
void AdamW::stream_begin(double base_lr){
  // Bias correction is evaluated at the step that is about to be written, which apply() then commits
  // by advancing t — the same t apply() uses for the leaves it still owns.
  long tt = t + 1;
  s_lr = (float)base_lr;
  s_bc1 = 1.f - std::pow(b1,(float)tt);
  s_bc2 = 1.f - std::pow(b2,(float)tt);
  s_ready = true;
}


void AdamW::stream_apply(Tensor* W, const float* dW, int64_t row0, int64_t nrows){
  if(!s_ready){
    fprintf(stderr,"[grad_stream] stream_apply trước stream_begin: không có lr của bước này.\n");
    abort();
  }
  for(auto& it : items){
    if(it.p != W) continue;
    const int64_t rows = it.p->ndim() > 1 ? it.p->dim(0) : 1, cols = it.p->numel / rows;
    const int64_t e0 = row0*cols, ne = nrows*cols;
    if(!it.p->q || it.off != 0 || it.len != it.p->numel || ne > it.len){
      // Either no codes to write back to, or a ZeRO-1 cut inside the matrix: rewriting a row scale
      // from half a row is the same refusal as apply() raises at adamw.cu:121.
      fprintf(stderr,"[grad_stream] %s: lát [%lld,%lld) không phải cả ma trận int8 (q=%d, off=%lld,"
                     " len=%lld) — requantize từng lát sẽ viết lại row scale từ nửa hàng số\n",
              it.name.c_str(),(long long)row0,(long long)(row0+nrows),(int)(it.p->q!=nullptr),
              (long long)it.off,(long long)it.len);
      abort();
    }
    float* p = fp32_master(ne);
    tern8_decode_rows(it.p, p, row0, nrows);
    k_adamw<<<(int)((ne+255)/256),256>>>(p, dW, it.m->d + e0, it.v->d + e0, ne,
                                         s_lr*it.lr_scale, it.wd, b1,b2,eps, s_bc1,s_bc2, 1.f);
    tern8_encode_rows(it.p, p, row0, nrows, tern8_sr());
    int64_t b = std::min<int64_t>((ne+255)/256, 1024); if(!b) b=1;
    k_gsq<<<(int)b,256>>>(dW, g_stream_gn, ne);
    return;
  }
  // A streamed leaf that is not in `items` would lose its update with nothing in the log to show it.
  fprintf(stderr,"[grad_stream] lá %lld phần tử không thuộc AdamW: không ai tiêu lát dW của nó.\n",
          (long long)W->numel);
  abort();
}

static AdamW* g_adamw_active = nullptr;
static void adamw_stream_hook(Tensor* W, const float* dW, int64_t row0, int64_t nrows){
  g_adamw_active->stream_apply(W, dW, row0, nrows);
}
void AdamW::install_grad_stream(int64_t chunk_rows){
  g_adamw_active = this;
  if(!g_stream_gn){
    SOW_CUDA(cudaMalloc((void**)&g_stream_gn, 4));
    SOW_CUDA(cudaMemset(g_stream_gn, 0, 4));
  }
  set_grad_stream(true, chunk_rows, &adamw_stream_hook);
}

void AdamW::apply(float base_lr, float gscale){
  t++;
  float bc1 = 1.f - std::pow(b1,(float)t);
  float bc2 = 1.f - std::pow(b2,(float)t);
  for(auto& it:items){ if(!it.p->grad || it.len<=0) continue; int64_t n=it.len;
    int64_t b=(n+255)/256; float lr=base_lr*it.lr_scale;
    // An int8 master is updated through a transient fp32 copy and requantised — the same triad Muon
    // runs (muon.cu:233). train.cu refuses the one case that would not be legal here: a ZeRO-1 slice
    // inside a matrix, where the row scales belong to a row split across two ranks.
    if(it.p->q){
      if(it.off != 0 || it.len != it.p->numel){
        fprintf(stderr,"[adamw] %s: int8 master với lát [%lld,%lld) của %lld phần tử — requantize"
                       " từng lát sẽ viết lại row scale từ một nửa hàng số\n",
                it.name.c_str(),(long long)it.off,(long long)it.len,(long long)it.p->numel);
        abort();
      }
      float* p = fp32_master(it.p->numel);
      tern8_decode(it.p, p);
      k_adamw<<<b,256>>>(p, it.p->grad->d, it.m->d, it.v->d, n,
                         lr, it.wd, b1,b2,eps, bc1,bc2, gscale);
      tern8_encode(it.p, p, tern8_sr());     // dithered: an update under one code must still accumulate
      continue;
    }
    k_adamw<<<b,256>>>(it.p->d + it.off, it.p->grad->d + it.off, it.m->d, it.v->d, n,
                       lr, it.wd, b1,b2,eps, bc1,bc2, gscale); }
}

// ---------------------------------------------------------------------------
// ZeRO-1 optimizer-state shards. The master weights live in the SOWC checkpoint (identical on
// both ranks after gather_weights); m and v are per-rank and side-car files, so a SOWC reader
// that knows nothing about data parallelism still opens any checkpoint from a 2-rank run.
// ---------------------------------------------------------------------------
static bool rd(FILE* f, void* p, size_t n){ return fread(p,1,n,f)==n; }

static bool read_blob(FILE* f, std::string& nm, int64_t& off, int64_t& len,
                      std::vector<float>& m, std::vector<float>& v){
  int32_t nl; if(!rd(f,&nl,4) || nl<0) return false;
  nm.resize(nl); if(nl && !rd(f,&nm[0],nl)) return false;
  if(!rd(f,&off,8) || !rd(f,&len,8) || len<=0) return false;
  m.resize((size_t)len); v.resize((size_t)len);
  return rd(f,m.data(),sizeof(float)*(size_t)len) && rd(f,v.data(),sizeof(float)*(size_t)len);
}

bool AdamW::save_shard(const char* path, long step_no, long tokens) const {
  if(!sharded) return false;
  std::string tmp = std::string(path) + ".tmp";
  FILE* f = fopen(tmp.c_str(),"wb");
  if(!f){ fprintf(stderr,"save_shard: cannot open %s\n",tmp.c_str()); return false; }
  std::vector<Item> live;
  for(auto& it:items) if(it.len>0) live.push_back(it);
  int32_t w=ddp::world(), r=ddp::rank();
  fwrite("SWOD",1,4,f);
  int32_t ver=1; fwrite(&ver,4,1,f);
  fwrite(&w,4,1,f); fwrite(&r,4,1,f);
  int64_t st=(int64_t)t, sn=step_no, tk=tokens;
  fwrite(&st,8,1,f); fwrite(&sn,8,1,f); fwrite(&tk,8,1,f);
  int32_t cnt=(int32_t)live.size(); fwrite(&cnt,4,1,f);
  std::vector<float> h;
  for(auto& it:live){
    int32_t nl=(int32_t)it.name.size(); fwrite(&nl,4,1,f); fwrite(it.name.data(),1,nl,f);
    fwrite(&it.off,8,1,f); fwrite(&it.len,8,1,f);
    h.resize((size_t)it.len);
    it.m->to_host(h.data()); fwrite(h.data(),4,(size_t)it.len,f);
    it.v->to_host(h.data()); fwrite(h.data(),4,(size_t)it.len,f);
  }
  fclose(f);
  if(rename(tmp.c_str(),path)!=0){ fprintf(stderr,"save_shard: rename -> %s failed\n",path); return false; }
  return true;
}

bool AdamW::load_shard(const char* path){
  FILE* f = fopen(path,"rb");
  if(!f){ fprintf(stderr,"load_shard: cannot open %s\n",path); return false; }
  char magic[4]; int32_t ver, w, r; int64_t st=0, sn=0, tk=0; int32_t cnt=0;
  bool ok = rd(f,magic,4) && !memcmp(magic,"SWOD",4) && rd(f,&ver,4) && ver==1
            && rd(f,&w,4) && rd(f,&r,4) && rd(f,&st,8) && rd(f,&sn,8) && rd(f,&tk,8) && rd(f,&cnt,4);
  if(!ok){ fprintf(stderr,"load_shard: bad header in %s\n",path); fclose(f); return false; }
  if(!sharded){ fprintf(stderr,"load_shard: %s is a rank-%d shard but this run is world=1\n",path,r);
    fclose(f); return false; }
  if(w != ddp::world() || r != ddp::rank()){
    fprintf(stderr,"load_shard: %s is rank %d of world %d, this rank is %d of %d\n",
            path,r,w,ddp::rank(),ddp::world()); fclose(f); return false; }
  int restored = 0;
  std::vector<float> a,b;
  for(int32_t i=0;i<cnt;i++){
    std::string nm; int64_t off=0, len=0;
    if(!read_blob(f,nm,off,len,a,b)) break;
    AdamW::Item* slot=nullptr;
    for(auto& it:items) if(it.len==len && it.off==off && it.name==nm){ slot=&it; break; }
    if(!slot || !slot->m){ fprintf(stderr,"load_shard: '%s' slice %lld+%lld has no home on rank %d\n",
                                   nm.c_str(),(long long)off,(long long)len,ddp::rank()); continue; }
    slot->m->from_host(a.data()); slot->v->from_host(b.data()); restored++;
  }
  t = (long)st; shard_step = (long)sn; shard_tokens = (long)tk; fclose(f);
  printf("[resume] rank %d optimizer shard %d/%d slices from %s, adam_step=%lld\n",
         ddp::rank(),restored,cnt,path,(long long)st);
  fflush(stdout);
  if(restored != cnt) { fprintf(stderr,"load_shard: incomplete (%d/%d)\n",restored,cnt); return false; }
  return true;
}

} // namespace sow
