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
void AdamW::init(const Model& mdl, float b1_, float b2_, float eps_, bool matrices_to_muon){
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
      if(matrices_to_muon && muon_takes(names[p], p)) continue;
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
  return hs;
}

void AdamW::apply(float base_lr, float gscale){
  t++;
  float bc1 = 1.f - std::pow(b1,(float)t);
  float bc2 = 1.f - std::pow(b2,(float)t);
  for(auto& it:items){ if(!it.p->grad || it.len<=0) continue; int64_t n=it.len;
    int64_t b=(n+255)/256; float lr=base_lr*it.lr_scale;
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
