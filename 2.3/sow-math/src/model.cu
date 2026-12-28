// sow-math 2.2 — RWKV-7 + BitNet-b1.58 model implementation (fp32 eager).
#include "model.h"
#include "adamw.h"
#include "ddp.h"
#include "muon.h"
#include <cuda_runtime.h>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <algorithm>

namespace sow {

// ===========================================================================
// host init helpers
// ===========================================================================
namespace {
struct RNG { std::mt19937_64 g; explicit RNG(uint64_t s):g(s){}
  double u(){ return (g()>>11)*(1.0/9007199254740992.0); }
  double n(){ // Box-Muller
    double u1; do{u1=u();}while(u1<=1e-12); double u2=u();
    return std::sqrt(-2.0*std::log(u1))*std::cos(2*M_PI*u2);
  }
};
RNG* grng = nullptr;

Tensor* hostparam(const char* name, std::vector<int64_t> shape, const std::vector<float>& h,
                  std::vector<Param>& sink){
  Tensor* t = param_from_host(shape, h.data());
  sink.push_back({t, name});
  return t;
}
std::vector<float> zeros64(int64_t n){ return std::vector<float>((size_t)n, 0.f); }

// Orthogonal-style init. A true torch.nn.init.orthogonal_ runs Householder QR,
// which is O(rows*cols^2) and prohibitive in scalar C++ for the [V,C] head
// (65536*768^2 ~ 4e10 flops). The columns of a semi-orthogonal [m>=n] matrix have
// unit norm and i.i.d.-ish entries of scale 1/sqrt(m), so we draw exactly that:
//   w ~ N(0, gain/sqrt(max(m,n))).
// Column/row norms match (E||col||^2 = gain^2) and entries are near-uncorrelated.
// Parity vs Python does NOT depend on this (parity loads the dumped 2.1 weights);
// it only seeds the engine's own runs. Kept as the init rule in the README.
void orthogonal_(int m, int n, float gain, std::vector<float>& out){
  double sd = (double)gain / std::sqrt((double)std::max(m,n));
  out.assign((size_t)m*n, 0.f);
  for(auto& x : out) x = (float)(grng->n() * sd);
}
int lora_dim(double mult, int C){ return std::max(32,(int)std::lround((mult*std::sqrt((double)C))/32.0)*32); }
} // namespace

// ===========================================================================
// build: allocate + init every parameter
// ===========================================================================
void Model::build(){
  RNG rng((uint64_t)cfg.seed); grng = &rng;
  const int C=cfg.n_embd, H=cfg.n_head(), N=cfg.head_size, V=cfg.vocab_size, L=cfg.n_layer;
  const int FF=cfg.dim_ffn();
  const int ddec=lora_dim(2.5,C), daa=lora_dim(2.5,C), dmv=lora_dim(1.7,C), dg=lora_dim(5.0,C);

  auto nm=[&](int i,const char* s)->std::string{ char b[96]; snprintf(b,sizeof(b),"blocks.%d.%s",i,s); return std::string(b); };

  for(int i=0;i<L;i++){
    blk_lo.push_back((int64_t)params.size());     // this block's params start here; blk_hi closes the run
    double r1to0 = 1.0 - (double)i/(double)L;
    double r0to1 = (L>1)? (double)i/(double)(L-1) : 0.0;
    BlockParams bp{};
    std::vector<float> ddd(C), linear(C), zig(C), www(C);
    for(int n=0;n<C;n++){
      ddd[n]=(float)((double)n/(double)C);
      linear[n]=(float)((double)n/(double)(C-1)-0.5);
      double zz=((n%N)-((N-1)/2.0))/((N-1)/2.0); zig[n]=(float)(zz*std::fabs(zz));
      www[n]=(float)(-6.0+6.0*std::pow((double)n/(double)(C-1), 1.0+std::pow(r0to1,0.3)));
    }
    auto shift=[&](double expo){ std::vector<float> v(C); for(int n=0;n<C;n++) v[n]=(float)(1.0-std::pow((double)ddd[n],expo)); return v; };
    std::string p=nm(i,"att.");
    bp.att.x_r = hostparam((p+"x_r").c_str(),{C},shift(0.2*r1to0),params);
    bp.att.x_w = hostparam((p+"x_w").c_str(),{C},shift(0.9*r1to0),params);
    bp.att.x_k = hostparam((p+"x_k").c_str(),{C},shift(0.7*r1to0),params);
    bp.att.x_v = hostparam((p+"x_v").c_str(),{C},shift(0.7*r1to0),params);
    bp.att.x_a = hostparam((p+"x_a").c_str(),{C},shift(0.9*r1to0),params);
    bp.att.x_g = hostparam((p+"x_g").c_str(),{C},shift(0.2*r1to0),params);
    // ternary backbones (final apply_init values)
    auto sq=[&](float gain){ std::vector<float> h; orthogonal_(C,C,gain,h); return h; };
    bp.att.receptance = hostparam((p+"receptance.weight").c_str(),{C,C},sq(1.0f),params);
    bp.att.key        = hostparam((p+"key.weight").c_str(),{C,C},sq(0.1f),params);
    bp.att.value      = hostparam((p+"value.weight").c_str(),{C,C},sq(1.0f),params);
    bp.att.output     = hostparam((p+"output.weight").c_str(),{C,C},zeros64((int64_t)C*C),params);
    // decay / AA / MV / gate LoRA (w1,a1,v1,g1 zero; *_2 ortho gain 0.1; w0/a0/v0 special)
    std::vector<float> w0(C),a0(C),v0(C);
    for(int n=0;n<C;n++){ w0[n]=(float)(www[n]+0.5+2.5*zig[n]);
                          a0[n]=(float)(-0.19+0.3*zig[n]+0.4*linear[n]);
                          v0[n]=(float)(0.73-0.4*linear[n]); }
    std::vector<float> kk(C),ka(C,1.02f); for(int n=0;n<C;n++) kk[n]=(float)(0.71-0.1*linear[n]);
    std::vector<float> rk((int64_t)H*N,-0.04f);

    bp.att.w0 = hostparam((p+"w0").c_str(),{C},w0,params);
    bp.att.w1 = hostparam((p+"w1").c_str(),{C,ddec},zeros64((int64_t)C*ddec),params);
    { std::vector<float> h((int64_t)ddec*C,0.f); for(int d=0;d<std::min(ddec,C);d++) h[(int64_t)d*C+d]=0.1f;
      bp.att.w2 = hostparam((p+"w2").c_str(),{ddec,C},h,params); }
    bp.att.a0 = hostparam((p+"a0").c_str(),{C},a0,params);
    bp.att.a1 = hostparam((p+"a1").c_str(),{C,daa},zeros64((int64_t)C*daa),params);
    { std::vector<float> h((int64_t)daa*C,0.f); for(int d=0;d<std::min(daa,C);d++) h[(int64_t)d*C+d]=0.1f;
      bp.att.a2 = hostparam((p+"a2").c_str(),{daa,C},h,params); }
    bp.att.v0 = hostparam((p+"v0").c_str(),{C},v0,params);
    bp.att.v1 = hostparam((p+"v1").c_str(),{C,dmv},zeros64((int64_t)C*dmv),params);
    { std::vector<float> h((int64_t)dmv*C,0.f); for(int d=0;d<std::min(dmv,C);d++) h[(int64_t)d*C+d]=0.1f;
      bp.att.v2 = hostparam((p+"v2").c_str(),{dmv,C},h,params); }
    bp.att.g1 = hostparam((p+"g1").c_str(),{C,dg},zeros64((int64_t)C*dg),params);
    { std::vector<float> h((int64_t)dg*C,0.f); for(int d=0;d<std::min(dg,C);d++) h[(int64_t)d*C+d]=0.1f;
      bp.att.g2 = hostparam((p+"g2").c_str(),{dg,C},h,params); }
    bp.att.k_k = hostparam((p+"k_k").c_str(),{C},kk,params);
    bp.att.k_a = hostparam((p+"k_a").c_str(),{C},ka,params);
    bp.att.r_k = hostparam((p+"r_k").c_str(),{H,N},rk,params);
    { std::vector<float> lw(C,std::pow(((double)i+1.0)/L,0.7));
      bp.att.lnx_w = hostparam((p+"ln_x.weight").c_str(),{C},lw,params); }
    bp.att.lnx_b = hostparam((p+"ln_x.bias").c_str(),{C},zeros64(C),params);

    // channel mix
    std::string q=nm(i,"ffn.");
    bp.ffn.x_k = hostparam((q+"x_k").c_str(),{C},shift(std::pow(r1to0,4)),params);
    { std::vector<float> h; orthogonal_(FF,C,1.0f,h); bp.ffn.key = hostparam((q+"key.weight").c_str(),{FF,C},h,params); }
    bp.ffn.value = hostparam((q+"value.weight").c_str(),{C,FF},zeros64((int64_t)C*FF),params);

    // block norms (weight=1, bias=0)
    std::vector<float> ones(C,1.f), z(C,0.f);
    if(i==0){ bp.ln0w=hostparam((nm(i,"ln0")+".weight").c_str(),{C},ones,params);
              bp.ln0b=hostparam((nm(i,"ln0")+".bias").c_str(),{C},z,params); }
    bp.ln1w=hostparam((nm(i,"ln1")+".weight").c_str(),{C},ones,params);
    bp.ln1b=hostparam((nm(i,"ln1")+".bias").c_str(),{C},z,params);
    bp.ln2w=hostparam((nm(i,"ln2")+".weight").c_str(),{C},ones,params);
    bp.ln2b=hostparam((nm(i,"ln2")+".bias").c_str(),{C},z,params);
    blocks.push_back(bp);
    blk_hi.push_back((int64_t)params.size());
  }
  // embeddings + head
  { std::vector<float> e((int64_t)V*C); for(auto&x:e) x=(float)(-1e-4+2e-4*grng->u());
    emb = hostparam("emb.weight",{V,C},e,params); }
  { std::vector<float> h; double gain = (V>C)? 0.5*std::sqrt((double)V/C):0.5;
    orthogonal_(V,C,(float)gain,h); head = hostparam("head.weight",{V,C},h,params); }
  { std::vector<float> o(C,1.f),z(C,0.f);
    lnoutw=hostparam("ln_out.weight",{C},o,params); lnoutb=hostparam("ln_out.bias",{C},z,params); }
  grng=nullptr;
  // Every --peak refusal the planner makes is arithmetic on count_params, so a shape added to build()
  // without adding it here silently changes what the planner thinks a model costs. Caught next to the
  // param count every run already prints, rather than three days into a run that fit on paper.
  if(num_params()!=count_params(cfg))
    fprintf(stderr,"[build] !! count_params()=%lld but build() made %lld — the host-only shape list "
                   "in src/model.cu is out of date with build()\n",
            (long long)count_params(cfg),(long long)num_params());
}

int64_t Model::num_params() const { int64_t n=0; for(auto&p:params) n+=p.t->numel; return n; }

// ===========================================================================
// host-only shape arithmetic (the planner)
// ===========================================================================
// "Does this shape fit" has to be answerable before a byte is allocated, because at 13B/ctx 10240 the
// answer by trying costs a hundred GB of cudaMalloc and an OOM that only names the failing buffer.
// These are the shape list of build() above, evaluated instead of allocated: per block the six
// backbone matrices — 4 of [C,C] in attention, 2 of [ffn_ratio*C,C] in the FFN — plus 19 C-vectors
// (6 time_mix, w0/a0/v0, k_k/k_a, r_k = H*N = C, lnx w/b, ffn.x_k, ln1/ln2 w/b) and the four LoRA
// pairs at 2*C*sum(d); the tail is 2*V*C (emb+head) + 2*C (ln_out) + 2*C (block 0's ln0).
int64_t count_params(const Config& c){
  const int C=c.n_embd;
  const int64_t mats = (4LL + 2LL*c.ffn_ratio)*C*C;
  const int64_t vecs = 19LL*C
                     + 2LL*C*(lora_dim(2.5,C)+lora_dim(2.5,C)+lora_dim(1.7,C)+lora_dim(5.0,C));
  return (int64_t)c.n_layer*(mats+vecs) + 2LL*c.vocab_size*C + 4LL*C;
}
// muon_takes (src/muon.cu:13) is a NAME test — ndim==2, carries `.weight`, is not emb/head. That is
// exactly the six backbone matrices: the LoRA pairs are w1/w2/a1/a2/v1/v2/g1/g2, no suffix. bitnet
// changes what a matrix is stored as, not what it is called, so it does not move this.
int64_t count_muon_elems(const Config& c){ return (int64_t)c.n_layer*(4LL+2LL*c.ffn_ratio)*c.n_embd*c.n_embd; }

// ===========================================================================
// int8 ternary master (PLAN 12.2 P3 item 1)
// ===========================================================================
// The set is the six backbone matrices per block -- the ones `lin(...,cfg.bitnet)` ternarises, which
// is also exactly the set muon_takes names (the comment above is why). Reusing that test rather than
// writing a near-copy of it is the point: if one of the two ever changes, use_int8_masters() below
// prints the drift instead of quietly converting a different set than the optimiser updates.
bool tern8_takes(const std::string& name, const Tensor* p){
  if(p->ndim() != 2) return false;
  if(name.rfind("emb.", 0) == 0 || name.rfind("head.", 0) == 0) return false;
  return name.find(".weight") != std::string::npos;
}
int64_t count_tern8_elems(const Config& c){ return c.bitnet ? count_muon_elems(c) : 0; }

void Model::use_int8_masters(){
  if(!cfg.bitnet){
    fprintf(stderr,"[int8] int8_master=1 cần bitnet=1: matrix nào không ternary thì không có code nào "
                   "mà lưu, và fp32 của nó vẫn phải nằm trên card\n");
    return;
  }
  int64_t mats=0, elems=0, sbytes=0, drift=0;
  for(auto& p:params){
    bool mine = tern8_takes(p.name, p.t);
    if(mine != muon_takes(p.name, p.t)) drift++;
    if(!mine) continue;
    if(p.t->q) continue;                 // already converted (a resume path re-enters here)
    if(!p.t->d){ fprintf(stderr,"[int8] !! %s khong co payload fp32 cung khong co code — la leaf nao?\n",
                         p.name.c_str()); continue; }
    tern8_quantize(p.t);
    mats++; elems += p.t->numel; sbytes += 4*p.t->dim(0);
  }
  if(drift)
    fprintf(stderr,"[int8] !! tern8_takes và muon_takes lệch nhau %lld ma tran — hai danh sách này phải "
                   "là một (src/model.cu, src/muon.cu:13)\n",(long long)drift);
  if(count_tern8_elems(cfg) != elems)
    fprintf(stderr,"[int8] !! count_tern8_elems()=%lld nhưng build() có %lld ma tran ternary — planner "
                   "và engine đang tính hai model khác nhau\n",
            (long long)count_tern8_elems(cfg),(long long)elems);
  // One scale PER ROW (absmax/127), not per matrix — that is what makes encode a projection and what
  // P3 item 2's row-chunk streaming needs — so the int8 payload is 1 B/param plus 4 B/row and the
  // saving is 3 B/param minus a hair, not a clean 4->1. Printed as paid, not as designed.
  printf("[int8] %lld ma tran -> int8 master (codes 1 B/param + 1 scale fp32/hang): %lld params, "
         "weights %.2f -> %.2f GiB/rank (-%.2f)\n",
         (long long)mats,(long long)elems,
         (double)elems*4/1073741824.0,(double)(elems+sbytes)/1073741824.0,
         (double)(3*elems-sbytes)/1073741824.0);
  // The re-encode mode is part of what a run IS, not a tuning knob: item 1 alone (sr=0) leaves the
  // matrices whose update is under half a code frozen for the whole training. Stated here because
  // this is the line a reader of a log lands on.
  printf("[int8] re-encode trong optimizer: %s\n",
         tern8_sr()? "dither theo vị trí (mọi update tích luỹ được, encode vẫn là projection)"
                   : "round-to-nearest -- item 1 standalone: xem [shadow] cua tests/int8_master.py");
  fflush(stdout);
}

// ===========================================================================
// forward
// ===========================================================================
namespace {
inline Tensor* flat2(Tensor* x, int B, int T, int C){ return tview(x,{(int64_t)B*T,(int64_t)C}); }
Tensor* lin(Tensor* x, Tensor* W, bool bitnet){ return bitnet? ternary_linear(x,W): linear(x,W); }
// ((x @ wA) @ wB) with optional pre-activation, x:[B,T,C], wA:[C,D], wB:[D,C] -> [B,T,C]
Tensor* lora(Tensor* x, Tensor* wA, Tensor* wB, int B,int T,int C, int mode){
  Tensor* h1 = matmul(flat2(x,B,T,C), wA);
  if(mode==1) h1 = ttanh(h1); else if(mode==2) h1 = tsigmoid(h1);
  Tensor* h2 = matmul(h1, wB);
  return tview(h2,{B,T,C});
}
} // namespace

// SOW_OP_LIVE=1 prints the arena at each landmark of a block, in units of u = B*T*C*4 — the unit the
// memory model quotes alpha in. 12.0 fitted alpha=179 for a WHOLE block; per-op checkpointing has to
// beat that number, and to say which landmark owns it. `peak` is the absolute high-water (train.cu
// resets it once per micro-batch), and it only ever rises, so the landmark where it steps up is the
// landmark that owns the ceiling.
static double opl_u = 0;
static int opl_on(){ static int v = -1;
  if(v < 0){ const char* e = getenv("SOW_OP_LIVE"); v = (e && *e && strcmp(e,"0")) ? 1 : 0; }
  return v; }
static void opl(const char* what){
  if(!opl_on()) return;
  printf("[oplive] %-10s %s  live %6.1f u  peak %6.1f u\n", g_record ? "replay" : "value",
         what, (double)arena_live()/opl_u, (double)arena_peak()/opl_u);
}

// One block: x:[B,T,C] -> [B,T,C]. `v_first` is block 0's value tap that the value-residual
// of every later block reads; `v_out` hands it back so a checkpointed pass can save it across
// the boundary (otherwise block isolation breaks and that gradient would be dropped).
static Tensor* block_forward(Model* m, Tensor* x, int i, Tensor* v_first, Tensor** v_out){
  const int C=m->cfg.n_embd, H=m->cfg.n_head(), N=m->cfg.head_size;
  const int chunk=m->cfg.chunk_len;
  const BlockParams& bp=m->blocks[i]; const AttParams& at=bp.att;
  if(opl_on()) opl_u = (double)x->dim(0)*x->dim(1)*C*4.0;
  Tensor* xb = (i==0)? layernorm(x, bp.ln0w, bp.ln0b) : x;
  Tensor* xn = layernorm(xb, bp.ln1w, bp.ln1b);
  // time-shift + 6 mixes
  Tensor* xr=time_shift(xn,at.x_r); Tensor* xw=time_shift(xn,at.x_w);
  Tensor* xk=time_shift(xn,at.x_k); Tensor* xv=time_shift(xn,at.x_v);
  Tensor* xa=time_shift(xn,at.x_a); Tensor* xg=time_shift(xn,at.x_g);
  Tensor* r = lin(xr, at.receptance, m->cfg.bitnet);
  Tensor* kp= lin(xk, at.key, m->cfg.bitnet);
  Tensor* v = lin(xv, at.value, m->cfg.bitnet);
  opl("mixes");
  if(v_out) *v_out = v;
  Tensor* w_raw = badd_vec(lora(xw,at.w1,at.w2,(int)(x->dim(0)),(int)x->dim(1),C,1), at.w0);
  Tensor* w_dec = softplus_neg_05(w_raw);
  Tensor* g     = lora(xg,at.g1,at.g2,(int)x->dim(0),(int)x->dim(1),C,2);       // sigmoid(xg@g1) @ g2
  Tensor* a     = tsigmoid(badd_vec(lora(xa,at.a1,at.a2,(int)x->dim(0),(int)x->dim(1),C,0), at.a0));
  opl("gates");
  if(i>0){ Tensor* gv=tsigmoid(badd_vec(lora(xv,at.v1,at.v2,(int)x->dim(0),(int)x->dim(1),C,0), at.v0));
           v = tadd(v, mul(tsub(v_first,v), gv)); }
  Tensor* kk = l2norm_head(kp, at.k_k, (int)x->dim(0),(int)x->dim(1),H,N);
  Tensor* ktr= k_transform(kp, a, at.k_a);
  Tensor* neg_kk = scale(kk,-1.f);
  Tensor* kka    = mul(kk, a);
  opl("k_pre");
  Tensor* y = recurrence(r, w_dec, ktr, v, neg_kk, kka, (int)x->dim(0),(int)x->dim(1),H,N,chunk);  // [B,T,H,N]
  Tensor* y2 = tview(y,{(int64_t)x->dim(0),(int64_t)x->dim(1),(int64_t)C});
  opl("recurrence");
  Tensor* xn2 = groupnorm(y2, at.lnx_w, at.lnx_b, H, 64e-5f);
  Tensor* rkt = rk_residual(r, ktr, v, at.r_k, (int)x->dim(0),(int)x->dim(1),H,N);                  // [B,T,H,N]
  Tensor* gated = mul(tadd(xn2, tview(rkt,{(int64_t)x->dim(0),(int64_t)x->dim(1),(int64_t)C})), g);
  Tensor* attn = lin(gated, at.output, m->cfg.bitnet);
  Tensor* xa2 = tadd(xb, attn);
  opl("attn_out");
  // channel mix
  Tensor* xn_ = layernorm(xa2, bp.ln2w, bp.ln2b);
  Tensor* kf = time_shift(xn_, bp.ffn.x_k);
  Tensor* ck = relu_sq(lin(kf, bp.ffn.key, m->cfg.bitnet));
  Tensor* cout = lin(ck, bp.ffn.value, m->cfg.bitnet);
  opl("ffn");
  Tensor* out = tadd(xa2, cout);
  opl("exit");
  return out;
}

Tensor* Model::forward(Tensor* x, int B, int T){
  const int C=cfg.n_embd;
  if(cfg.grad_ckpt){
    ckpt_release();
    ck_x0=x;
    if(opl_on()) opl_u = (double)B*T*C*4.0;   // so the head walk has a unit before any block ran
    if(cfg.ckpt_offload) ck_host_ensure((int64_t)B*T*C);
    Tensor* in=x; Tensor* v0=nullptr;
    for(int i=0;i<cfg.n_layer;i++){
      size_t mark=arena_mark();
      g_record=false;                      // build nothing: this pass is only to produce values
      Tensor* vtap=nullptr;
      Tensor* out=block_forward(this,in,i,v0,&vtap);
      g_record=true;
      Tensor* keep=ckpt_boundary(out);     // raw buffers live outside the arena
      ck_b.push_back(keep);
      if(i==0) v0=ckpt_boundary(vtap);
      arena_free_after(mark);              // every scratch buffer this block touched
      // Block i just read boundary i-1 and nothing on the card will read it again until the replay
      // that starts from it, many iterations later: that is the moment to send it down. Offloading at
      // its own creation would leave the next block reading a freed pointer, which is what the first
      // version of this did.
      if(cfg.ckpt_offload && i>0) ck_stash(in, i-1);
      in=keep;
    }
    ck_v0=v0;                              // read by EVERY replay, so it stays on the card
    Tensor* h2 = layernorm(in, lnoutw, lnoutb);
    // ln_out saved its input and bwd_ln reads it, so the top boundary is the one that goes down
    // last and comes back first, before the head walk rather than before a block replay.
    if(cfg.ckpt_offload) ck_stash(in, cfg.n_layer-1);
    return tview(h2,{(int64_t)B*T,(int64_t)C});
  }
  Tensor* v_first=nullptr;
  for(int i=0;i<cfg.n_layer;i++){
    Tensor* vtap=nullptr;
    x = block_forward(this,x,i,v_first,&vtap);
    if(i==0) v_first=vtap;
  }
  Tensor* h = layernorm(x, lnoutw, lnoutb);
  return tview(h,{(int64_t)B*T,(int64_t)C});
}

// A boundary is a leaf on purpose: it owns its own grad accumulator, so the graph above the
// cut can differentiate into it and stop, and the block below can pick the grad up on replay.
Tensor* Model::ckpt_boundary(const Tensor* src){
  Tensor* t=new Tensor(); t->dev_=Dev::CUDA; t->shape=src->shape; t->numel=src->numel;
  t->leaf=true; t->d=(float*)dev_alloc(sizeof(float)*(size_t)src->numel);
  kern::copy(src,t);
  return t;
}

// The slab is sized once, at the first forward: cudaHostAlloc is itself a synchronising call, so
// growing it per micro-batch would put a stall right back into the step this is meant to pay for.
void Model::ck_host_ensure(int64_t numel){
  if(ck_host || !cfg.ckpt_offload) return;
  ck_slot_elems=numel;
  size_t bytes=sizeof(float)*(size_t)numel*(size_t)cfg.n_layer;
  ck_host=(float*)host_alloc(bytes);
  if(!ck_host){
    fprintf(stderr,"[ckpt] ckpt_offload=1 wants %.2f GB of PINNED host RAM (%d boundaries x [B,T,C] "
            "of %.2f GB) and the host refused. Free it, lower ctx_len, or run ckpt_offload=0 and keep "
            "the boundaries on the card (PLAN.md 12.5 gate G0 / rung S4c).\n",
            bytes/1e9, cfg.n_layer, bytes/(1e9*(size_t)cfg.n_layer));
    exit(1);
  }
  printf("[ckpt] boundary offload: %.2f GB pinned host in %d slots; the card holds one at a time\n",
         bytes/1073741824.0, cfg.n_layer);
}

// Down: one D2H on the compute stream, then the buffer back. No wait, because everything that could
// read that buffer was enqueued before this copy, and whoever reuses it is enqueued after it.
void Model::ck_stash(Tensor* boundary, int slot){
  SOW_CUDA(cudaMemcpyAsync(ck_host + (int64_t)slot*ck_slot_elems, boundary->d,
                           sizeof(float)*(size_t)boundary->numel, cudaMemcpyDeviceToHost, nullptr));
  ck_retire(boundary);
}

// Up again, for the ONE replay that reads it. The buffer is a raw dev_alloc and not a graph tensor:
// arena_free_after must not hand it back while the walk is still reading it, and the leaf that owns
// this boundary's grad has to outlive the window either way.
void Model::ck_upload(Tensor* boundary, int slot){
  boundary->d=(float*)dev_alloc(sizeof(float)*(size_t)boundary->numel);
  SOW_CUDA(cudaMemcpyAsync(boundary->d, ck_host + (int64_t)slot*ck_slot_elems,
                           sizeof(float)*(size_t)boundary->numel, cudaMemcpyHostToDevice, nullptr));
}
void Model::ck_retire(Tensor* boundary){
  dev_release(boundary->d, boundary->numel);
  boundary->d=nullptr;                 // ~Tensor frees only when owns && d, and ckpt_release runs ~Tensor
}
void Model::ckpt_release(){
  for(Tensor* t: ck_b) delete t;
  ck_b.clear();
  delete ck_v0; ck_v0=nullptr;
  ck_x0=nullptr;
}

std::vector<Tensor*> Model::block_params(int i) const {
  std::vector<Tensor*> out;
  for(int64_t p = blk_lo[i]; p < blk_hi[i]; ++p) out.push_back(params[p].t);
  return out;
}

void Model::backward_ckpt(Tensor* loss, bool release){
  // The gradient exchange ships a staging window as soon as every parameter inside it is final, so
  // the copy rides along with the block that is still computing below. This loop is the only place
  // that can say "final": the walk order is head/ln_out, then block L-1 down to block 0 (whose walk
  // also writes the embedding table), so each call names one more run of the flat vector -- except
  // `emb`, which sits ABOVE the blocks in params order and stays a hole until the last call. That is
  // why the exchange counts outstanding pieces per window instead of tracking one released bound.
  auto rel = [&](const std::vector<Tensor*>& ps){ if(release) ddp::grads_ready(ps); };
  // ln_out saved its input, and that input IS the top boundary, so the head walk is the one consumer
  // that runs before any block replay gets a chance to upload it.
  const bool off = cfg.ckpt_offload && ck_host && !ck_b.empty();
  opl("head_pre");
  if(off) ck_upload(ck_b.back(), (int)ck_b.size()-1);
  backward(loss);                          // head + ln_out; the walk stops at the last boundary
  opl("head_bwd");
  if(off) ck_retire(ck_b.back());
  rel({head, lnoutw, lnoutb});
  for(int i=cfg.n_layer-1;i>=0;i--){
    Tensor* in = (i==0)? ck_x0 : ck_b[i-1];
    size_t mark = arena_mark();
    g_record=true;
    // Block 0's input is the stack's own tensor, which the caller still holds -- only boundaries i>0
    // came from the slab.
    if(off && i>0) ck_upload(in, i-1);
    Tensor* vtap=nullptr;
    Tensor* out = block_forward(this,in,i,ck_v0,&vtap);
    opl("blk_replayed");
    // The boundary's own gradient is exactly the seed this replay needs, and nothing reads
    // ck_b[i]->grad after this point (the walk above it finished at iteration i+1, and the copy below
    // was its only consumer), so HAND IT OVER instead of copying it. Out of i's hands `arena_free_after`
    // deletes it with the block, which is what stops the step from holding L buffers of [B,T,C] of
    // boundary gradient until ckpt_release() -- the high-water mark falls by (L-1) of them, and the
    // device-to-device copy goes away with the allocation.
    out->grad = ck_b[i]->grad; ck_b[i]->grad = nullptr;
    // Block 0 owns the value tap the later blocks read, so their accumulated gradient has to be
    // handed back to the recomputed tap before this block's walk runs.
    if(i==0 && ck_v0 && ck_v0->grad) accum_grad(vtap, ck_v0->grad);
    backward_seeded(out);
    opl("blk_walked");
    if(off && i>0) ck_retire(in);
    arena_free_after(mark);
    opl("blk_torn");
    rel(block_params(i));                  // the params survive the teardown: they are not arena tensors
    if(i==0) rel({emb});                   // block 0's walk is what differentiates into the table
  }
  ckpt_release();
}

// ===========================================================================
// optimizer groups
// ===========================================================================
std::vector<Tensor*> Model::group(int g) const {
  std::vector<Tensor*> out;
  for(auto& p: params){
    bool hasW = p.name.find(".weight")!=std::string::npos;
    bool twoD = p.t->ndim()>=2;
    bool isw0 = p.name.find("att.w0")!=std::string::npos;
    if(g==1){ if(isw0) out.push_back(p.t); }
    else if(g==2){ if(!isw0 && twoD && hasW && cfg.weight_decay>0.f) out.push_back(p.t); }
    else { if(!isw0 && !(twoD && hasW && cfg.weight_decay>0.f)) out.push_back(p.t); }
  }
  return out;
}

// ===========================================================================
// LR schedule (token-based) — mirrors lr_at() in 2.1, INCLUDING what a "step" is: 2.1 multiplies
// ctx*micro*world*accum (sow_math_train_fp32.py:6115), so callers must pass GLOBAL tokens per step --
// the same quantity `tokens_seen` grows by. Passing the micro-batch count made the warmup run
// accum*world times too fast (deployed 267 steps became 44 on world=2 accum=3).
// ===========================================================================
double lr_at(const Config& cfg, long tokens_seen, long tokens_per_step){
  long wt = (long)cfg.warmup_steps * tokens_per_step;
  long exit_t = cfg.exit_tokens>0 ? cfg.exit_tokens : 0;
  double f = (double)cfg.lr_final/(double)cfg.lr_init;
  double lr = cfg.lr_init;
  if(exit_t>0){
    double prog = (double)(tokens_seen-wt)/std::max(1L, exit_t-wt);
    prog = std::min(1.0,std::max(0.0,prog));
    double mult = (0.5+f/2.0)+(0.5-f/2.0)*std::cos(M_PI*prog);
    lr = cfg.lr_init*mult;
  }
  if(wt>0 && tokens_seen<wt) lr = lr*(0.01+0.99*(double)tokens_seen/(double)wt);
  return lr;
}

// ===========================================================================
// checkpoint (raw fp32 leaves + optional optimizer state)
// ===========================================================================
static void write_leaf(FILE* f, const std::string& name, const Tensor* t, bool tagged){
  int32_t nl=(int32_t)name.size(); fwrite(&nl,4,1,f); fwrite(name.data(),1,nl,f);
  int32_t nd=(int32_t)t->ndim(); fwrite(&nd,4,1,f);
  for(int i=0;i<nd;i++){ int64_t d=t->dim(i); fwrite(&d,8,1,f); }
  if(tagged){ int32_t dt = t->q ? 1 : 0; fwrite(&dt,4,1,f); }  // ver 3: 0 = fp32 payload, 1 = int8 master
  if(tagged && t->q){              // codes + one scale per row, exactly the device layout
    static std::vector<int8_t> hq;
    const int64_t CAP = 32<<20;                             // 32 M codes = 32 MB
    int64_t n=t->numel;
    if((int64_t)hq.size() < std::min<int64_t>(n,CAP)) hq.resize((size_t)std::min<int64_t>(n,CAP));
    for(int64_t o=0;o<n;o+=CAP){
      int64_t c=std::min<int64_t>(CAP,n-o);
      SOW_CUDA(cudaMemcpy(hq.data(), t->q+o, (size_t)c, cudaMemcpyDeviceToHost));
      fwrite(hq.data(),1,(size_t)c,f);
    }
    const int64_t rows = t->ndim()>1 ? t->dim(0) : 1;      // [rows] fp32, same order as on the card
    static std::vector<float> hs;
    hs.resize((size_t)rows);
    SOW_CUDA(cudaMemcpy(hs.data(), t->qs, sizeof(float)*(size_t)rows, cudaMemcpyDeviceToHost));
    fwrite(hs.data(),4,(size_t)rows,f);
    return;
  }
  // Streamed in fixed chunks through ONE reused buffer. The payload used to be "allocate the whole
  // leaf on the host, one blocking D2H, fwrite it" -- for head [65536,768] that is a 201 MB
  // temporary per leaf, and it is what makes the checkpoint cost scale with the largest parameter
  // instead of with the model. Same bytes, same order: the file is unchanged, byte for byte.
  static std::vector<float> h;
  const int64_t CAP = 8<<20;                       // 8 M floats = 32 MB
  int64_t n = t->numel, c0 = std::min<int64_t>(n, CAP);
  if((int64_t)h.size() < c0) h.resize((size_t)c0);
  // An int8 master written into an fp32-shaped file: decode it. This is ckpt_fp32=1, and it is what
  // keeps a P3 run readable by sowc2pt.py and 2.1's evaluator -- one matrix of staging, at save time.
  if(t->q){
    tern8_to_host(t, h.data());
    for(int64_t o=0;o<n;o+=CAP){
      int64_t c=std::min<int64_t>(CAP,n-o);
      fwrite(h.data()+o,4,(size_t)c,f);
    }
    return;
  }
  for(int64_t o=0;o<n;o+=CAP){
    int64_t c = std::min<int64_t>(CAP, n-o);
    SOW_CUDA(cudaMemcpy(h.data(), t->d + o, sizeof(float)*(size_t)c, cudaMemcpyDeviceToHost));
    fwrite(h.data(),4,(size_t)c,f);
  }
}
struct LeafFile {
  std::string name;
  std::vector<float>  f;
  std::vector<int8_t> q;
  std::vector<float>  qs;                                 // one per row, dtype 1 only
  int dtype = 0;
  int64_t numel() const { return dtype == 1 ? (int64_t)q.size() : (int64_t)f.size(); }
};
static bool read_leaf(FILE* f, LeafFile& out, bool tagged){
  out = LeafFile();
  int32_t nl; if(fread(&nl,4,1,f)!=1 || nl<0) return false;
  out.name.resize(nl); if(nl && fread(&out.name[0],1,nl,f)!=(size_t)nl) return false;
  int32_t nd; if(fread(&nd,4,1,f)!=1 || nd<0 || nd>8) return false;
  std::vector<int64_t> sh(nd);
  for(int j=0;j<nd;j++) if(fread(&sh[j],8,1,f)!=1 || sh[j]<=0) return false;
  int64_t numel=Tensor::volume(sh);
  int32_t dt=0;
  if(tagged){ if(fread(&dt,4,1,f)!=1 || (dt!=0&&dt!=1)) return false; }
  out.dtype = dt;
  if(dt==1){
    out.q.resize((size_t)numel);
    if(numel && fread(out.q.data(),1,(size_t)numel,f)!=(size_t)numel) return false;
    const int64_t rows = nd>1 ? sh[0] : 1;
    out.qs.resize((size_t)rows);
    return !rows || fread(out.qs.data(),4,(size_t)rows,f)==(size_t)rows;
  }
  out.f.resize((size_t)numel);
  return numel==0 || fread(out.f.data(),4,(size_t)numel,f)==(size_t)numel;
}
// Put a file's payload into a leaf, in whichever layout the leaf is in. The two directions that
// cross (fp32 file -> int8 leaf = the migration from a pre-P3 checkpoint; int8 file -> fp32 leaf =
// reading a P3 run on the old engine) are handled by quantising and by refusing, respectively.
static bool restore_leaf(Tensor* t, const LeafFile& L, const char* path){
  if(t->q){
    if(L.dtype==1){
      // numel alone does not pin the row count: [a,b] and [c,d] with ab == cd would both "match",
      // and a scale array of the wrong length would run off the end of a device buffer.
      const int64_t rows = t->ndim()>1 ? t->dim(0) : 1;
      if((int64_t)L.qs.size() != rows){
        fprintf(stderr,"load_checkpoint: %s has '%s' as [%lld rows] but this model wants [%lld rows]\n",
                path, L.name.c_str(),(long long)L.qs.size(),(long long)rows);
        return false;
      }
      SOW_CUDA(cudaMemcpy(t->q, L.q.data(), (size_t)t->numel, cudaMemcpyHostToDevice));
      SOW_CUDA(cudaMemcpy(t->qs, L.qs.data(), sizeof(float)*(size_t)L.qs.size(), cudaMemcpyHostToDevice));
    } else {                             // leaf holds no fp32 payload: stage the file through device
      tern8_load_host(t, L.f.data());    // quantised by the same kernel training uses
    }
    return true;
  }
  if(L.dtype==1){
    fprintf(stderr,"load_checkpoint: %s stores an int8 master (ver 3) but this run is int8_master=0 — "
                   "read it with int8_master=1, or re-save it with ckpt_fp32=1\n", path);
    return false;
  }
  SOW_CUDA(cudaMemcpy(t->d, L.f.data(), sizeof(float)*(size_t)t->numel, cudaMemcpyHostToDevice));
  return true;
}

void save_checkpoint(const Model& m, const char* path, long step, long tokens_seen, const AdamW* opt){
  std::string tmp = std::string(path)+".tmp";
  FILE* f=fopen(tmp.c_str(),"wb"); if(!f){fprintf(stderr,"save_checkpoint: cannot open %s\n",tmp.c_str());return;}
  fwrite("SOWC",1,4,f);
  // One int8 master anywhere in the model means every leaf gets a dtype tag (ver 3) -- unless the run
  // asked for an fp32-shaped file, in which case the masters are dequantised on the way out and the
  // header stays ver 2, which is what keeps the 500-question evaluator reading P3 runs.
  bool has8=false; for(auto& p:m.params) if(p.t->q) has8=true;
  const bool tagged = has8 && !m.cfg.ckpt_fp32;
  int32_t ver = tagged ? 3 : 2; fwrite(&ver,4,1,f);
  int64_t st=step, tk=tokens_seen; fwrite(&st,8,1,f); fwrite(&tk,8,1,f);
  int32_t cfgv[8]={m.cfg.n_layer,m.cfg.n_embd,m.cfg.head_size,m.cfg.vocab_size,m.cfg.ctx_len,m.cfg.chunk_len,m.cfg.ffn_ratio,m.cfg.bitnet?1:0};
  fwrite(cfgv,4,8,f);
  int32_t cnt=(int32_t)m.params.size(); fwrite(&cnt,4,1,f);
  for(auto& p:m.params) write_leaf(f,p.name,p.t,tagged);
  // Two fp32 blobs per trainable tensor: without v, the first step after a restore is a
  // full-magnitude sign step on every parameter (eps is 1e-18, so nothing damps it).
  // A ZeRO-1 optimizer holds only half the state, so it writes no section here — the shards are
  // side files (AdamW::save_shard). Writing a half-state section as if it were whole is how a
  // resumed run silently restarts half its parameters from zero momentum.
  int32_t has = (opt && !opt->sharded)? 1:0; fwrite(&has,4,1,f);
  if(has){
    std::vector<std::pair<std::string,const AdamW::Item*>> slots;
    for(auto& it: opt->items)
      for(auto& p: m.params) if(p.t==it.p){ slots.push_back({p.name,&it}); break; }
    int64_t t=opt->t; fwrite(&t,8,1,f);
    int32_t oc=(int32_t)slots.size(); fwrite(&oc,4,1,f);
    // Optimiser state is always fp32, even for a matrix whose master is codes: m and v are sums of
    // grads and squared grads, and quantising them is not on this plan.
    for(auto& s: slots){ write_leaf(f,s.first,s.second->m,tagged); write_leaf(f,s.first,s.second->v,tagged); }
  }
  fclose(f);
  if(rename(tmp.c_str(),path)!=0) fprintf(stderr,"save_checkpoint: rename -> %s failed\n",path);
}
static bool rd(FILE* f, void* p, size_t n){ return fread(p,1,n,f)==n; }
bool load_checkpoint(Model& m, const char* path, long* step_out, long* tokens_out, AdamW* opt){
  FILE* f=fopen(path,"rb"); if(!f){fprintf(stderr,"load_checkpoint: cannot open %s\n",path);return false;}
  char magic[4]; int32_t ver; int64_t st,tk; int32_t cfgv[8];
  if(!rd(f,magic,4)||memcmp(magic,"SOWC",4)||!rd(f,&ver,4)||!rd(f,&st,8)||!rd(f,&tk,8)||!rd(f,cfgv,32)
     ||(ver!=1&&ver!=2&&ver!=3)){
    fprintf(stderr,"load_checkpoint: bad header in %s\n",path); fclose(f); return false; }
  int32_t want[8]={m.cfg.n_layer,m.cfg.n_embd,m.cfg.head_size,m.cfg.vocab_size,m.cfg.ctx_len,
                   m.cfg.chunk_len,m.cfg.ffn_ratio,m.cfg.bitnet?1:0};
  if(memcmp(cfgv,want,32)){
    fprintf(stderr,"load_checkpoint: %s was trained with L=%d D=%d N=%d V=%d T=%d chunk=%d ffn=%d bitnet=%d — "
                   "model is L=%d D=%d N=%d V=%d T=%d chunk=%d ffn=%d bitnet=%d\n", path,
            cfgv[0],cfgv[1],cfgv[2],cfgv[3],cfgv[4],cfgv[5],cfgv[6],cfgv[7],
            want[0],want[1],want[2],want[3],want[4],want[5],want[6],want[7]);
    fclose(f); return false; }
  if(step_out)*step_out=(long)st; if(tokens_out)*tokens_out=(long)tk;
  const bool tagged = (ver >= 3);
  int32_t cnt; if(!rd(f,&cnt,4)){ fprintf(stderr,"load_checkpoint: truncated header %s\n",path); fclose(f); return false; }
  for(int32_t i=0;i<cnt;i++){
    LeafFile L;
    if(!read_leaf(f,L,tagged)){ fprintf(stderr,"load_checkpoint: truncated at '%s'\n",L.name.c_str()); fclose(f); return false; }
    Param* match=nullptr;
    for(auto& p:m.params) if(p.name==L.name && p.t->numel==L.numel()){ match=&p; break; }
    if(match){ if(!restore_leaf(match->t,L,path)){ fclose(f); return false; } }
    else fprintf(stderr,"load_checkpoint: skip '%s' (no matching param)\n",L.name.c_str());
  }
  int32_t has=0;
  if(fread(&has,4,1,f)==1 && has){
    if(!opt){ fclose(f); return true; }                     // weights-only restore (eval / parity)
    int64_t t=0; int32_t oc=0;
    if(!rd(f,&t,8)||!rd(f,&oc,4)){ fprintf(stderr,"load_checkpoint: truncated optimizer section\n"); fclose(f); return true; }
    int restored=0;
    for(int32_t i=0;i<oc;i++){
      AdamW::Item* slot=nullptr; LeafFile a,b;
      if(!read_leaf(f,a,tagged) || !read_leaf(f,b,tagged)) break;
      // The name lives in the LeafFile now (it has to: an int8 payload is read differently from an
      // fp32 one), and matching on anything else restores NOTHING -- `restored` stays 0, the run
      // prints "optimizer state incomplete", and resumes with zero momentum as if it were warm.
      for(auto& it: opt->items)
        for(auto& p: m.params) if(p.name==a.name && p.t==it.p){ slot=&it; break; }
      if(!slot || !slot->m) continue;
      if(slot->m->numel == (int64_t)a.f.size()){
        slot->m->from_host(a.f.data()); slot->v->from_host(b.f.data());
      } else if(slot->p->numel == (int64_t)a.f.size()){
        // A world=1 checkpoint resumed into a ZeRO-1 run: the file holds the whole state, this
        // rank keeps only its slice [off, off+len) of it.
        cudaMemcpy(slot->m->d, a.f.data()+slot->off, sizeof(float)*(size_t)slot->len, cudaMemcpyHostToDevice);
        cudaMemcpy(slot->v->d, b.f.data()+slot->off, sizeof(float)*(size_t)slot->len, cudaMemcpyHostToDevice);
      } else continue;
      restored++;
    }
    opt->t=(long)t;
    // A ZeRO-1 rank legitimately restores only its own half of the file's tensors, so the
    // "incomplete" check would fire on every warm start.
    if(opt->sharded)
      printf("[resume] rank %d took %d/%d state slices from %s, adam_step=%lld\n",
             ddp::rank(), restored, oc, path, (long long)t);
    else printf("[resume] optimizer state %d/%d tensors, adam_step=%lld\n",restored,oc,(long long)t);
    if(!opt->sharded && restored<oc) fprintf(stderr,"load_checkpoint: optimizer state incomplete (%d/%d)\n",restored,oc);
  } else if(opt && !opt->sharded) {
    fprintf(stderr,"[resume] checkpoint has no optimizer state — first step acts like signSGD at full lr\n");
  }
  fclose(f); return true;
}

} // namespace sow
