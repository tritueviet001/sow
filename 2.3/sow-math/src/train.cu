// sow-math 2.2 — training driver (fp32 eager RWKV-7 + BitNet-b1.58).
//
// Usage:  sow_train key=value [key=value ...]
//   model:  n_layer n_embd head_size vocab_size ctx_len chunk_len ffn_ratio bitnet
//   optim:  lr_init lr_final beta1 beta2 adam_eps weight_decay grad_clip warmup_steps exit_tokens
//           opt=muon (Muon on the backbone matrices, AdamW on the rest)
//           muon_lr muon_momentum muon_momentum_warmup muon_nesterov muon_ns_steps muon_wd muoncheck
//           opt=adafactor (P3 item 3: factored second moments, and it replaces AdamW too — 4 B/param
//           of Muon state on the matrices becomes (rows+cols) fp32; see adafactor.h for the rule)
//           adaf_beta2 adaf_eps2 adaf_clip
//   run:    micro_bsz accum ce_chunk steps seed data data_warm out_dir resume save_every log_every
//           data_warm=0 read through the mapping (default) 1 prefault it once 2 keep it in RAM
//           vocab_map=none (default: ids as stored) auto (the vocab_map.npz next to `data`)
//           vocab_map=<path> — renumbers the corpus ids and THEREFORE sets vocab_size (see vocab.h)
//           plan=1 smoke=1 (short run) bench=1 steps=<timed> bench_warm=<unclocked, default 5>
//           world=2 (2 ranks, one per GPU, ZeRO-1) shm_mb=<cap for /dev/shm staging, 0=default>
//           zero_cut=ns|<element> — move the one ZeRO-1 cut off the element midpoint; "ns" balances
//           the Newton-Schulz cost of opt=muon across the two ranks instead of the bytes. Under
//           opt=adafactor the same alignment is what keeps every FACTORED tensor whole — a cut inside
//           one is refused by adafactor.cu, not worked around.
//           overlap=1 (staging copies on a second stream, ring=<depth> positions per rank,
//           win_mb=<window size>; needs grad_ckpt=1 to overlap anything) dpcheck=1 (equivalence dump)
//   Example (L12/D768 smoke on one GPU):
//     ./sow_train smoke=1 steps=30 micro_bsz=4 ctx_len=512 data=data_pkg/math_add8m.bin out_dir=out
//   Example (both T4 in a Kaggle session):
//     ./sow_train world=2 micro_bsz=6 ctx_len=512 accum=1 steps=200 out_dir=out
//   Example (Muon A/B against the AdamW run above):
//     ./sow_train opt=muon micro_bsz=2 ctx_len=1024 accum=3 steps=300 out_dir=out_muon
//   Example (Muon on two ranks WITH the Newton-Schulz split between them, not all on rank 0):
//     ./sow_train world=2 opt=muon zero_cut=ns micro_bsz=2 ctx_len=1024 accum=3 steps=40 out_dir=out
//   Example (item 3 at the same shape: the state Muon spent on the matrices becomes rows+cols):
//     ./sow_train opt=adafactor int8_master=1 micro_bsz=2 ctx_len=1024 accum=3 steps=300 out_dir=out_adaf
#include "model.h"
#include "wkv7.h"
#include "adamw.h"
#include "muon.h"
#include "adafactor.h"
#include "ddp.h"
#include "data.h"
#include "vocab.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#include <sys/types.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <csignal>
#include <unistd.h>

using namespace sow;

static inline double gb_from_bytes(size_t b){ return (double)b/1073741824.0; }
static bool file_exists(const std::string& p){ struct stat st; return stat(p.c_str(),&st)==0 && st.st_size>0; }
static int64_t sv(const char* s){ return strtoll(s,nullptr,10); }
static float   sf(const char* s){ return strtof(s,nullptr); }

// --------------------------------------------------------------------------- phase timers
// world=2 costs ~1.760 ms per step per rank where one rank at the same per-rank batch does 917 ms,
// and `xchg` only ever accounted for 239 of the difference. Every explanation so far had been the
// difference of two RUNS; this is a decomposition of ONE. For each phase of a step it keeps host
// wall time and CUDA-event time, averaged over the log window. The two columns answer different
// questions: host says where the process sat (spinning in a barrier, submitting, blocked on a
// memcpy), events say what the stream was doing. A phase whose host time beats its GPU time is
// waiting, not working; a step whose phase sum falls short of ms/step still has a hole.
//
// Two ways this reading lies if you are not careful, both met on T4:
//   * host > gpu does NOT prove the card is idle when accum>1. `embed` uploads its ids with a
//     blocking cudaMemcpy, which drains the stream, so micro-batch a>0 of a step waits for
//     micro-batch a-1's whole backward. That is the ~320 ms floor `data` keeps even with no corpus
//     at all (runs/kaggle-datawarm-t4.log, arm `syn`) -- card busy, host parked. At accum=1 the
//     exchange already drained the stream, so there the reading holds.
//   * gpu ≈ host with no device work in between is an IDLE card: events on an empty stream are
//     timestamps, so their distance is the host stall itself. That is `data 468/465` at accum=1.
//
// The flag costs one device sync per step, taken in collect() so the GPU tail lands inside the step
// that caused it instead of bleeding into the next step's `fwd` — without it the sum cannot close
// and the leftover is meaningless. kt/s and every parity gate are measured with it off.
struct PhaseClock {
  // SYNC is host-only on purpose: it IS the device wait, so bracketing it with events would measure
  // the events around the wait rather than the wait.
  enum K { ZG=0, DATA, FWD, BWD, REDUCE, NORM, APPLY, GATHER, SYNC, NPH };
  static const char* nm(int k){
    static const char* t[NPH] = {"zg","data","fwd","bwd","reduce","norm","apply","gather","sync"};
    return t[k];
  }
  bool on = false;
  double host[NPH] = {0}, gpu[NPH] = {0};
  bool hit[NPH] = {0};
  long steps = 0;
  // One event PAIR PER BRACKETING, not one per phase. `data`/`fwd`/`bwd` are bracketed once per
  // micro-batch, so with one pair each `begin` overwrites the previous start and collect() reports
  // only the LAST window while host[] has summed all of them -- the two columns then describe
  // different amounts of work. That is what `data 320/0.1` at accum=3 in
  // runs/kaggle-datawarm-t4.log was: two windows' events lost, not a phase with no GPU work.
  std::vector<cudaEvent_t> ev_a[NPH], ev_b[NPH];
  int slot[NPH] = {0};
  std::chrono::steady_clock::time_point th;
  void begin(int k){ if(!on) return; th = std::chrono::steady_clock::now();
    if((int)ev_a[k].size() <= slot[k]){ cudaEvent_t a, b;
      SOW_CUDA(cudaEventCreate(&a)); SOW_CUDA(cudaEventCreate(&b));
      ev_a[k].push_back(a); ev_b[k].push_back(b); }
    SOW_CUDA(cudaEventRecord(ev_a[k][slot[k]], 0)); hit[k] = true; }
  void end(int k){ if(!on) return; SOW_CUDA(cudaEventRecord(ev_b[k][slot[k]], 0)); slot[k]++;
    host[k] += std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-th).count(); }
  void collect(){ if(!on) return;
    auto ta = std::chrono::steady_clock::now();
    SOW_CUDA(cudaDeviceSynchronize());          // both events of every used pair have executed
    host[SYNC] += std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-ta).count();
    for(int i=0;i<NPH;i++){ if(!hit[i]) continue; hit[i]=false;
      for(int s=0;s<slot[i];s++){ float ms=0.f;
        SOW_CUDA(cudaEventElapsedTime(&ms, ev_a[i][s], ev_b[i][s])); gpu[i] += ms; }
      slot[i]=0; }
    steps++; }
  void reset(){ for(int i=0;i<NPH;i++){ host[i]=0; gpu[i]=0; slot[i]=0; } steps=0; }
  double sum_host() const { double s=0; for(int i=0;i<NPH;i++) s+=host[i]; return s; }
};

// The two measured coefficients of the host-only memory model, and the CE buffer count. Their
// derivation and what invalidates them are at budget() below; scripts/memmodel.py mirrors all three.
// ALPHA moved 179 -> 77,7 when run_walk started handing back what it had already consumed (one grad
// buffer per node, plus that node's temporaries). The 102 u that disappeared were never activations:
// SOW_OP_LIVE=1 showed the block's VALUES at 63 u and the WALK's retained grads at 114 u.
static const double PLAN_ALPHA = 77.7, PLAN_GAMMA = 1.0;
static const int    PLAN_CE_BUFFERS = 3;

struct Opts { Config cfg; int accum=1; int steps=0; bool plan=false, smoke=false, bench=false;
  int diag=0, dump=0, occ=0, bench_warm=5; std::string data="", out_dir="./out", resume="none"; int save_every=0, log_every=1;
  int world=1, dpcheck=0; int64_t shm_mb=0;
  // plan=1 is host-only arithmetic, so these are the knobs that let one binary answer "and what if
  // the boundary lived in host RAM / the checkpoint were per-op / the master were int8". `peak` makes
  // the answer a refusal instead of a cudaMalloc that dies naming the wrong buffer.
  double peak=0.0, plan_alpha=PLAN_ALPHA, plan_gamma=PLAN_GAMMA, plan_w=4.0, plan_g=4.0, plan_sw=1.0;
  bool plan_adafactor=false;
  // The gradient exchange as it runs beside backward: overlap=1 puts every staging copy on its own
  // stream and replaces the two barriers per window with publish/consume counters over a ring of
  // `ring` positions per rank. win_mb= sizes one window (the region is win_mb x ring x 2 ranks).
  // It needs grad_ckpt=1 to have anything to overlap: the checkpointed block loop is the only place
  // that can say "this block's gradients are final".
  // overlap defaults to -1 = auto (on under world>1 + grad_ckpt=1, off otherwise) and ring to 8
  // because those are the arms that measured best on 2x T4: 4,01 kt/s at overlap=0, 4,07 at ring=2,
  // 4,18 at ring=8, 4,15 at ring=23 with win_mb=16 -- see runs/kaggle-dpres-t4.log and the plan text.
  int overlap=-1, ring=8; int64_t win_mb=0;
  // zero_cut= : where the one ZeRO-1 cut point sits. "" = the element midpoint, "<k>" = element k,
  // "ns" = the matrix boundary that balances the Newton-Schulz arithmetic instead of the bytes. Read
  // the whole story in ddp.h; the short version is that the midpoint is blind to what Muon costs.
  std::string zero_cut;
  // 0 = read the corpus straight through the mapping, 1 = one sequential prefault pass first,
  // 2 = copy it into RAM. What this buys is measured, not assumed: see Dataset::open.
  int data_warm=0;
  // Vocab compaction: "none" (default) trains on the ids as the .bin stores them, "auto" takes the
  // vocab_map.npz sitting next to `data`, a path names one. Neither is the default because every
  // kt/s and loss figure recorded in README.md was measured at V=65536 without a map: a default that
  // found a map and renumbered to 221 would move the shape of the run under the numbers it is
  // compared against, silently. V221 legs ask for it by name.
  std::string vocab_map="none";
  bool gave_vocab=false;      // was vocab_size= passed? then a map may not quietly overrule it
  // How ids and CE targets get to the card: 1 = pinned ring + cudaMemcpyAsync, 0 = the blocking
  // pageable cudaMemcpy this replaced. Kept as a switch because the two paths had never been
  // compared inside one session on one pair of cards. They now have been
  // (runs/kaggle-h2dpin-t4.log, leg 5f): the ~320 ms leaves `data` host and arrives in `fwd` host,
  // and the step is 0,7 % LONGER on T4 — the same reading as the 3060. Both machines are GPU-bound;
  // the "T4 idles 60 % of the step" figure that made this knob look like a win came from a gpu column
  // that lost two of the three micro-batch windows (see PhaseClock's event-pair comment).
  int pin_h2d=1;
  // Muon (opt=muon): lr = scheduled base_lr * muon_lr, momentum warmup 0.85 -> 0.95 over
  // muon_momentum_warmup steps. muon_wd defaults to 0 because the reference Muon has no weight
  // decay at all; set muon_wd=0.1 to keep the decay these matrices had under AdamW.
  int phases=0;                 // phase timers (see PhaseClock): off by default, it syncs every step
  int use_muon=0, muon_ns=5, muon_mom_warm=500, muoncheck=0, muon_nesterov=1;
  float muon_lr=30.f, muon_mom=0.95f, muon_mom0=0.85f, muon_wd=0.f;
  // Adafactor (opt=adafactor, PLAN 12.2 P3 item 3): the factored second moment replaces Muon on the
  // matrices AND AdamW on everything else, because the memory ladder's `s` term prices one optimizer for
  // the whole parameter vector — leaving the 2,7 % of vectors on AdamW would move S3/S4 by ~1,6 GiB/rank
  // and make [mirror] compare two different models. Defaults are the paper's / T5's, and `adaf_clip`
  // joins the update-RMS clip to the engine's own grad_clip=1.0 rather than to a number of its own.
  int use_adaf=0;
  float adaf_beta2=0.8f, adaf_eps2=1e-3f, adaf_clip=1.0f; };

static bool parse(Opts& o, int argc, char** argv){
  for(int i=1;i<argc;i++){
    std::string a=argv[i]; size_t eq=a.find('=');
    if(a=="--plan"){o.plan=true;continue;}
    if(a=="--smoke"){o.smoke=true;o.steps=o.steps?o.steps:30;continue;}
    if(eq==std::string::npos) continue;
    std::string k=a.substr(0,eq), v=a.substr(eq+1); const char* s=v.c_str();
    auto& c=o.cfg;
    if(0){}
    else if(k=="n_layer") c.n_layer=(int)sv(s);
    else if(k=="n_embd") c.n_embd=(int)sv(s);
    else if(k=="head_size") c.head_size=(int)sv(s);
    else if(k=="vocab_size"){ c.vocab_size=(int)sv(s); o.gave_vocab=true; }
    else if(k=="ctx_len") c.ctx_len=(int)sv(s);
    else if(k=="chunk_len") c.chunk_len=(int)sv(s);
    else if(k=="ffn_ratio") c.ffn_ratio=(int)sv(s);
    else if(k=="bitnet") c.bitnet=(strcmp(s,"0")!=0);
    else if(k=="int8_master") c.int8_master=(strcmp(s,"0")!=0);
    else if(k=="int8_sr") c.int8_sr=(strcmp(s,"0")!=0);
    else if(k=="grad_stream") c.grad_stream=(strcmp(s,"0")!=0);
    else if(k=="gs_rows") c.gs_rows=(int)sv(s);
    else if(k=="ckpt_fp32") c.ckpt_fp32=(strcmp(s,"0")!=0);
    else if(k=="grad_ckpt") c.grad_ckpt=(strcmp(s,"0")!=0);
    else if(k=="ckpt_offload") c.ckpt_offload=(strcmp(s,"0")!=0);
    else if(k=="lr_init") c.lr_init=sf(s);
    else if(k=="lr_final") c.lr_final=sf(s);
    else if(k=="beta1") c.beta1=sf(s);
    else if(k=="beta2") c.beta2=sf(s);
    else if(k=="adam_eps") c.adam_eps=sf(s);
    else if(k=="weight_decay") c.weight_decay=sf(s);
    else if(k=="grad_clip") c.grad_clip=sf(s);
    else if(k=="warmup_steps") c.warmup_steps=(int)sv(s);
    else if(k=="exit_tokens") c.exit_tokens=sv(s);
    else if(k=="micro_bsz") c.micro_bsz=(int)sv(s);
    else if(k=="ce_chunk") c.ce_chunk=sv(s);
    else if(k=="seed") c.seed=(int)sv(s);
    else if(k=="accum") o.accum=(int)sv(s);
    else if(k=="steps") o.steps=(int)sv(s);
    else if(k=="data") o.data=v;
    else if(k=="data_warm") o.data_warm=(int)sv(s);
    else if(k=="vocab_map") o.vocab_map=v;
    else if(k=="pin_h2d") o.pin_h2d=(int)sv(s);
    else if(k=="out_dir") o.out_dir=v;
    else if(k=="resume") o.resume=v;
    else if(k=="save_every") o.save_every=(int)sv(s);
    else if(k=="log_every") o.log_every=(int)sv(s);
    else if(k=="diag") o.diag=(int)sv(s);
    else if(k=="occ") o.occ=(int)sv(s);
    else if(k=="dump") o.dump=(int)sv(s);
    else if(k=="plan") o.plan=(strcmp(s,"0")!=0);
    // plan knobs: what the plan line prices. `peak` turns it into a refusal; the rest emulate a rung of
    // PLAN.md 12.1 without the engine having implemented it yet, which is the point of a planner.
    else if(k=="peak") o.peak=sf(s);
    else if(k=="alpha") o.plan_alpha=sf(s);
    else if(k=="gamma") o.plan_gamma=sf(s);
    else if(k=="w_bytes") o.plan_w=sf(s);
    else if(k=="g_bytes") o.plan_g=sf(s);
    else if(k=="weight_shards") o.plan_sw=(double)sv(s);
    else if(k=="adafactor") o.plan_adafactor=(strcmp(s,"0")!=0);
    else if(k=="smoke") o.smoke=(strcmp(s,"0")!=0);
    else if(k=="bench") o.bench=(strcmp(s,"0")!=0);
    else if(k=="bench_warm") o.bench_warm=(int)sv(s);
    else if(k=="world") o.world=(int)sv(s);
    else if(k=="dpcheck") o.dpcheck=(int)sv(s);
    else if(k=="shm_mb") o.shm_mb=sv(s);
    else if(k=="overlap") o.overlap=(int)sv(s);
    else if(k=="ring") o.ring=(int)sv(s);
    else if(k=="win_mb") o.win_mb=sv(s);
    else if(k=="zero_cut"){
      // "ns"/"cost" = balance the Newton-Schulz arithmetic; a number = that element index. Whether a
      // number is INSIDE the parameter vector is layout()'s question — it knows n, the parse does not.
      if(v=="ns" || v=="cost" || sv(s)>0) o.zero_cut=v;
      else fprintf(stderr,"[cfg] zero_cut='%s' unknown (ns | cost | <element index>) — keeping the "
                          "midpoint\n",v.c_str());
    }
    // `opt=adamw` has to UNSET Muon rather than be a no-op: every knob on this line is last-write-wins,
    // and an arm built by appending to a shared CFG that already said opt=muon -- which is exactly how
    // the A/B scripts and tests/int8_master.py write their second arm -- would otherwise run Muon while
    // believing it was AdamW, and price the state bytes of the wrong optimizer. The three-way form is
    // the same rule: exactly one optimizer is live, so `opt=muon opt=adafactor` means adafactor.
    else if(k=="opt"){ if(v=="muon"){o.use_muon=1;o.use_adaf=0;} else if(v=="adamw"){o.use_muon=0;o.use_adaf=0;}
        else if(v=="adafactor"){o.use_muon=0;o.use_adaf=1;} else
        fprintf(stderr,"[cfg] opt='%s' unknown (adamw|muon|adafactor) — keeping %s\n",v.c_str(),
                o.use_adaf?"adafactor":(o.use_muon?"muon":"adamw")); }
    else if(k=="muon_lr") o.muon_lr=sf(s);
    else if(k=="muon_momentum") o.muon_mom=sf(s);
    else if(k=="muon_momentum_warmup") o.muon_mom_warm=(int)sv(s);
    else if(k=="muon_nesterov") { if(strcmp(s,"0")==0) o.muon_nesterov=0; }
    else if(k=="muon_ns_steps") o.muon_ns=(int)sv(s);
    else if(k=="muon_wd") o.muon_wd=sf(s);
    else if(k=="muoncheck") o.muoncheck=(int)sv(s);
    else if(k=="adaf_beta2") o.adaf_beta2=sf(s);
    else if(k=="adaf_eps2") o.adaf_eps2=sf(s);
    else if(k=="adaf_clip") o.adaf_clip=sf(s);
    else if(k=="phases") o.phases=(strcmp(s,"0")!=0);
    else fprintf(stderr,"[cfg] unknown key '%s' ignored\n",k.c_str());
  }
  return true;
}

// dpcheck: write the flat slice of one vector (the reduced grads, or the master weights) that this
// rank owns, in checkpoint order. rank0 + rank1 concatenated is exactly the N-element vector, so a
// world=2 run can be diffed element-for-element against a world=1 run over the same batches. With
// world=1 the owned range is the whole model, so the same writer emits the reference file.
// Muon's matrices carry no Adam item, so they come from `mu` instead — whole tensors, and only from
// the rank whose side of the cut they fell entirely on. Without that the dump would skip exactly the
// parameters whose ownership the aligned cut exists to protect.
// Adafactor (item 3) is the third source, and the same argument applies with the sets swapped: it owns
// every parameter when it is on, so the Adam map is empty and this is what puts bytes on the file.
// Its Items already carry off/len (0/numel for a whole factored matrix, the intersection for a
// vector), so one lookup covers both shapes of ownership.
static int64_t dump_dp_slice(const char* path, const Model& m, const AdamW& opt, bool grads,
                             int* miss = nullptr, const Muon* mu = nullptr,
                             const Adafactor* af = nullptr){
  std::map<Tensor*,const AdamW::Item*> own;
  for(auto& i : opt.items) if(i.len > 0) own[i.p] = &i;
  std::map<Tensor*,const Adafactor::Item*> af_own;
  if(af) for(auto& i : af->items) if(i.len > 0) af_own[i.p] = &i;
  std::map<Tensor*,bool> mu_own;
  if(mu) for(auto& i : mu->items) mu_own[i.p] = i.mine;
  FILE* f = fopen(path,"wb");
  if(!f){ fprintf(stderr,"dpcheck: cannot write %s\n",path); return -1; }
  int64_t n = 0; int missing = 0; std::vector<float> h;
  for(auto& p : m.params){
    int64_t off = 0, len = 0;
    auto q = own.find(p.t);
    if(q != own.end()){ off = q->second->off; len = q->second->len; }
    else if(mu && mu_own.count(p.t) && mu_own[p.t]){ off = 0; len = p.t->numel; }
    else if(af_own.count(p.t)){ auto* i = af_own[p.t]; off = i->off; len = i->len; }
    else continue;                                   // the peer's half (or a matrix the peer owns)
    Tensor* src = grads ? p.t->grad : p.t;
    h.assign((size_t)len, 0.f);
    // A parameter the forward never reaches has no grad accumulator at all (blocks.0.att.v0/v1/v2:
    // block 0 has no value tap). Zero is the honest value on both sides, so the vectors stay aligned.
    if(grads && !src) missing++;
    else if(!grads && src->q){
      // An int8 master (P3 item 1) has no fp32 payload to copy: decode the whole matrix, then take
      // the slice. The dump is a debugging view of the SAME numbers a world=1 run writes, and a
      // comparison that quietly compared codes to fp32 would be worth nothing.
      std::vector<float> all((size_t)src->numel);
      tern8_to_host(src, all.data());
      for(int64_t i=0;i<len;i++) h[(size_t)i] = all[(size_t)(off+i)];
    }
    else SOW_CUDA(cudaMemcpy(h.data(), src->d + off, sizeof(float)*(size_t)len, cudaMemcpyDeviceToHost));
    fwrite(h.data(),4,(size_t)len,f); n += len;
  }
  fclose(f);
  if(miss) *miss = missing;
  return n;
}

static int64_t muon_elems(const Model& m){
  int64_t s = 0; for(auto& p : m.params) if(muon_takes(p.name, p.t)) s += p.t->numel; return s;
}

// The model behind the plan line, PLAN.md §12.0. scripts/memmodel.py is the same arithmetic in python
// and is the spec: change one, change the other. ALPHA is the live set of ONE block under
// grad_ckpt=1, in units of u = B*T*C*4 — MEASURED at L=2/C768/T=10240, and the L=4/8/16/24 rows that
// validate it out of sample (+-0,1 %) are in tests/ckpt_peak.py. Nothing below 179 is measured:
// alpha=30 is a target P2 has to hit. GAMMA is the boundary [B,T,C] a checkpointed step keeps per
// layer — one (ck_b's VALUE), because backward_ckpt hands the boundary's own gradient to the replay
// instead of copying it into a fresh buffer; ckpt_peak.py is the gate that fails if a second comes
// back. 0.5 prices an fp16 boundary, 0 one that has left the card (P1). CE_BUFFERS was measured and
// not read off the source: ce_chunk 256 -> 512 -> 1024 moved arena_peak +0,19 then +0,37 GiB at
// V=65536, i.e. THREE [ce_chunk,V] fp32 alive — lchunk in ce_l2wrap, plus gl inside its backward.

struct Budget { double weights, act, weff, ce, sstate, state_bpp;
  double total() const { return weights+act+weff+ce+sstate; }
  double gib()   const { return total()/1073741824.0; } };

// Adafactor's second moment, factored: one row and one column per tensor instead of the whole m*n —
// but only when both dims are worth factoring. Under 128 the two factors hold MORE than m^2 did, and
// the reference (T5, min_dim_size_to_factor=128) keeps m^2 there. That rule is what makes the number:
// at C=4736 a [C,C] matrix costs 8/C = 0,0017 B/param while a [C] vector costs the full 4, and
// vectors are 2,7 % of this model. No first moment — the absence of one is the entire reason P3
// reaches for it, since Muon's 4 B/param buffer is 24,1 GiB/rank at 13B/V221 world=2 (48,1 at world=1,
// 12,92 B matrices x 4 B) and has no home in §12.1.
static double adafactor_state_bytes(const Config& c){
  // The threshold is the engine's own constant, not a literal here: src/adafactor.cu decides which
  // tensors get (rows+cols) and which keep 4/param by the same number, and scripts/memmodel.py's
  // adafactor_bytes(min_factor_dim=128) is the third copy. [mirror] is what notices a drift.
  auto term=[&](int64_t m,int64_t n){ return (m<ADAF_MIN_FACTOR_DIM||n<ADAF_MIN_FACTOR_DIM)?
                                            double(m*n)*4.0 : 4.0*(m+n); };
  auto ld=[](double mult,int C){ return std::max(32,(int)std::lround((mult*std::sqrt((double)C))/32.0)*32); };
  const int C=c.n_embd, FF=c.dim_ffn(), H=c.n_head(), N=c.head_size, V=c.vocab_size;
  double per_block = 6*term(C,1) + 4*term(C,C) + 3*term(C,1)
    + (term(C,ld(2.5,C))+term(ld(2.5,C),C)) + (term(C,ld(2.5,C))+term(ld(2.5,C),C))
    + (term(C,ld(1.7,C))+term(ld(1.7,C),C)) + (term(C,ld(5.0,C))+term(ld(5.0,C),C))
    + 2*term(C,1) + term(H,N) + 2*term(C,1) + term(C,1)
    + term(FF,C) + term(C,FF) + 4*term(C,1);
  // 4 C-vectors outside the blocks, the same +4C count_params() uses (memmodel.py's params()):
  // ln_out's w+b AND ln0's w+b. This line said 3 until the .afd item dump of a real run said
  // otherwise -- ln0 is a block-0-only pair, easy to price as one tensor, and it is 4*C B of state.
  double whole = c.n_layer*per_block + 2*term(V,C) + 4*term(C,1);
  return whole / (double)count_params(c);
}

// One rank's high-water mark for ONE micro-batch. `w`/`g` are bytes per parameter of master weight and
// of stored gradient, `s_w` how many shards WEIGHT is cut into — 1 for everything this engine does
// today, because data parallel replicates weight and ZeRO-1 shards only the state (src/adamw.cu).
// Bytes of MASTER WEIGHT for one rank's copy. Without int8 this is P*w. With it (P3 item 1) only the
// ternary matrices get the 1 B/param layout — which is 97 % of the parameters at 13B but nowhere near
// 100 %: the vectors, the four LoRA pairs and emb/head stay fp32, and at C=4736 they are 2,8 % of P.
// Charging the whole model 1 B/param instead would flatter every int8 rung by ~1,1 GiB/rank.
static double weight_bytes(const Config& c, double w, bool int8_master){
  const int64_t P = count_params(c);
  if(!int8_master) return (double)P*w;
  const int64_t t8 = count_tern8_elems(c);
  // One fp32 row scale per row of the six matrices: 4C (att) + 4C (ffn.key [FF,C]) + C (ffn.value).
  return (double)(P - t8)*w + (double)t8*1.0 + 9.0*c.n_layer*c.n_embd*4.0;
}

static Budget budget(const Config& c, int world, const Opts& o,
                     double w=4.0, double g=4.0, double s_w=1.0,
                     double alpha=PLAN_ALPHA, double gamma=PLAN_GAMMA, double resident=0.0,
                     bool int8_master=false){
  const int64_t P = count_params(c), ME = count_muon_elems(c);
  double s = adafactor_state_bytes(c)/world;
  // `adafactor=1` prices a rung the plan has not run yet; `opt=adafactor` IS that rung running, and the
  // two must land on the same number or [mirror] compares the ladder to a different model.
  if(!(o.plan_adafactor || o.use_adaf))
    s = o.use_muon ? (4.0*ME + 8.0*(double)(P-ME))/P/world : 8.0/world;
  const int64_t B=(int64_t)c.micro_bsz, T=c.ctx_len, C=c.n_embd, V=c.vocab_size;
  const double u = (double)B*T*C*4.0;
  return Budget{ (weight_bytes(c,w,int8_master) + (double)P*(g+s))/s_w,
                 (alpha + c.n_layer*gamma + resident)*u,
                 (4.0+2.0*c.ffn_ratio)*C*C*4.0,
                 PLAN_CE_BUFFERS*(double)c.ce_chunk*(double)V*4.0,
                 (double)(T/c.chunk_len)*(C/c.head_size)*c.head_size*c.head_size*4.0, s };
}

static void print_plan(const Opts& o){
  const Config& c=o.cfg;
  const int64_t P = count_params(c), ME = count_muon_elems(c);
  const int world = o.world>0? o.world : 1;
  printf("\n=== sow-math 2.2 — plan (host only: nothing below allocated a device buffer) ===\n");
  printf("model      : L=%d  D=%d  heads=%d  head_size=%d  V=%d  ffn=%d  ctx=%d  chunk=%d  bitnet=%d  grad_ckpt=%d\n",
         c.n_layer,c.n_embd,c.n_head(),c.head_size,c.vocab_size,c.dim_ffn(),c.ctx_len,c.chunk_len,
         (int)c.bitnet,(int)c.grad_ckpt);
  // ckpt_offload takes the L boundary values off the card, which is what `gamma=0` means below; the
  // price moves to host RAM, where the ladder's other rungs never look.
  const double gam = c.ckpt_offload ? 0.0 : o.plan_gamma;
  const double res = c.ckpt_offload ? 1.0 : 0.0;   // one boundary is always back on the card
  const double host_pin = (double)c.n_layer*c.micro_bsz*c.ctx_len*c.n_embd*4.0/1073741824.0;
  printf("           : world=%d  micro_bsz=%d  accum=%d  ce_chunk=%lld  %s\n",
         world, c.micro_bsz, o.accum, (long long)c.ce_chunk,
         o.use_adaf ? "opt=adafactor" : (o.use_muon? "opt=muon":"opt=adamw"));
  printf("params     : %'lld  (~%.2f B)  matrices Muon takes: %'lld (%.1f%%)\n",
         (long long)P, P/1e9, (long long)ME, 100.0*(double)ME/(double)P);
  if(c.int8_master)
    // The one number a reader will want to check this against is the bytes it removes, stated as
    // bytes and not as a percentage of a term that also contains the parameters it does not touch.
    printf("           : int8_master=1  => %'lld ternary params at 1 B + 9*L*C scales, "
           "%.2f GiB/rank of master weight instead of %.2f\n",
           (long long)count_tern8_elems(c),
           weight_bytes(c,o.plan_w,true)/1073741824.0, weight_bytes(c,o.plan_w,false)/1073741824.0);

  // The five terms, in GiB per rank, for ONE micro-batch. The old plan printed a single
  // "activation ~0,07 GB with grad-checkpoint [lower bound]" that was off by 450x at ctx 10240; the
  // point of splitting them is that they do not respond to the same lever.
  Budget b = budget(c, world, o, o.plan_w, o.plan_g, o.plan_sw, o.plan_alpha, gam, res,
                    c.int8_master);
  const double u_gib = (double)c.micro_bsz*c.ctx_len*c.n_embd*4.0/1073741824.0;
  printf("peak/rank  : weight+grad+state %8.2f   [%.2f + %.2f + %.2f B/param, weight in %d shard(s)]\n",
         b.weights/1073741824.0, o.plan_w, o.plan_g, b.state_bpp, (int)o.plan_sw);
  printf("             block live        %8.2f   (alpha=%g + L*gamma+resident=%g) x u=%.4f GiB\n",
         b.act/1073741824.0, o.plan_alpha, (double)c.n_layer*gam + res, u_gib);
  if(c.ckpt_offload)
    // The rung that buys the card's L boundaries is the only one that spends somewhere the ladder
    // does not otherwise look, so it gets its own line instead of a smaller `act`.
    printf("           : ckpt_offload=1  => %.2f GiB of PINNED host RAM per rank (%d boundaries x u),"
           " card keeps 1\n", host_pin, c.n_layer);
  printf("             Weff (all 6 mats) %8.2f   fp32, materialised per call by ternary_linear\n",
         b.weff/1073741824.0);
  printf("             CE %d x [chunk,V]  %8.2f   chunk=%lld V=%d\n",
         PLAN_CE_BUFFERS, b.ce/1073741824.0, (long long)c.ce_chunk, c.vocab_size);
  printf("             s_ chunk states   %8.2f   T/chunk=%lld x H x N x N\n",
         b.sstate/1073741824.0, (long long)(c.ctx_len/c.chunk_len));
  printf("             TOTAL             %8.2f GiB/rank\n", b.gib());
  if(!c.grad_ckpt)
    // alpha is the live set of ONE block. With the whole graph alive the live set is every block, so
    // the number printed above is not this run's; say so instead of letting it read as a promise.
    printf("           !! grad_ckpt=0: alpha=%g prices ONE live block, which is what checkpointing buys.\n"
           "           !! Without it every block's graph is alive — treat the total as a floor, L x higher.\n",
           o.plan_alpha);
  if(o.peak>0){
    // Refuse the shape here, on the host, instead of three minutes into a cudaMalloc that names only
    // the buffer that happened to be requested when the card ran out.
    if(b.gib() > o.peak)
      printf("           => DOES NOT FIT: %.2f GiB > peak %.2f GiB/rank (x%.1f over). Nothing allocated.\n",
             b.gib(), o.peak, b.gib()/o.peak);
    else
      printf("           => fits: %.2f of %.2f GiB/rank, margin %.2f GiB (%.0f%%).\n",
             b.gib(), o.peak, o.peak-b.gib(), 100.0*(o.peak-b.gib())/o.peak);
    Config t=c; int64_t best=0; int bl=0, bc=0;
    for(int L=4;L<=128;L+=2) for(int C=t.head_size;C<=12288;C+=t.head_size){
      t.n_layer=L; t.n_embd=C;
      if(budget(t,world,o,o.plan_w,o.plan_g,o.plan_sw,o.plan_alpha,gam,res,t.int8_master).gib() <= o.peak){
        int64_t p=count_params(t); if(p>best){ best=p; bl=L; bc=C; }
      }
    }
    if(best) printf("           largest shape that fits at ctx %d: L=%d D=%d = %.2f B params\n",
                    c.ctx_len, bl, bc, best/1e9);
    else     printf("           NO (L,D) fits at ctx %d under %.2f GiB/rank — this ctx needs a lever, not a shape\n",
                    c.ctx_len, o.peak);
  }
  printf("Path to 4-7B on 2xT4, in order of impact:\n");
  printf("  [built]   gradient checkpointing (grad_ckpt=1)  => activations O(L)->O(1): -46..-59%% peak, -22%% kt/s\n");
  printf("  [built]   caching allocator (split+coalesce)    => reserved tracks live: 11.5 GB -> 5.1 GB at 2048 tok\n");
  printf("  [built]   accum=N micro-batches per step        => global batch costs no VRAM (3.87 -> 3.95 kt/s)\n");
  printf("  [built]   world=2 data parallel + ZeRO-1        => 2 ranks over /dev/shm (no NCCL, no P2P),\n");
  printf("            half the Adam state per card (16 -> 12 B/param): -0.71 GB/rank measured on 2xT4.\n");
  printf("            Speed, measured against the FLOOR THAT MATCHES: one rank at the same per-rank\n");
  printf("            shape is 2.07 kt/s, two ranks are 3.84 => 1.85x, 93 %% of ideal, and the price of\n");
  printf("            coordinating is 213,7 ms of a 3.176,9 ms step (runs/kaggle-overlap-t4.log, `w1`).\n");
  printf("            The older \"2.09 vs 2.23\" (runs/kaggle-dp1-t4x2.log) compared two different shapes.\n");
  printf("  [built]   opt=muon (Muon on the matrices)       => 8 B -> 4 B of state on the matrix part,\n");
  printf("            at 15 fp32 GEMMs per matrix per step. Newton-Schulz once per matrix, on the rank\n"
         "            that owns it; measured in README.md.\n");
  // PLAN 12.1's `s` term has always been quoted in Adafactor's units (0,0031 B/param at 13B) while the
  // engine could only run Muon's 4 B/param — which is why every rung S3 and above printed a total the
  // binary could not actually reach. This is the rung that closes the gap.
  printf("  [built]   opt=adafactor (P3 item 3)             => the matrices' 4 B/param buffer becomes\n");
  printf("            (rows+cols) fp32 = 0,0031 B/param over the whole parameter vector, so ~25,4 GiB/rank\n");
  printf("            less state at 13B and no extra rung needed under the ladder's `s` term. It replaces\n");
  printf("            AdamW on the non-matrices too, not only Muon: one optimizer for every leaf is what\n");
  printf("            the published number prices, and scripts/memmodel.py's adafactor_bytes() is the same\n");
  printf("            arithmetic. What it gives up is the orthogonalisation — adafactor.h records why\n");
  printf("            that is the right trade at 191 M tokens and why 2.0's blend could not be ported.\n");
  printf("  [built]   resume carries the data position      => Dataset::advance() walks the sampler\n");
  printf("            step0*accum windows forward, so two sessions in a row eat two disjoint halves\n");
  printf("            of the corpus instead of replaying the first one's windows.\n");
  printf("  [built]   corpus ids checked against V          => Dataset::open() reads the first 1 M\n");
  printf("            tokens plus 128 probes spread over the rest, and refuses the file when an\n");
  printf("            id >= vocab_size. The probe count is capped on purpose: each probe past the\n");
  printf("            head is a random 4 KB page, ~275 ms cold on the Kaggle mount, and a fixed\n");
  printf("            stride would bill ~140 of them to this corpus. Under data_warm=1 the pages\n");
  printf("            are already resident, so the check costs what a prefault pass costs: nothing\n");
  printf("            extra. The embedding reads AND scatter-writes by id, so an out-of-range id\n");
  printf("            tramples whichever tensor lives past the table: a huge gradient on an\n");
  printf("            unrelated parameter and a session that does not reproduce itself, with\n");
  printf("            nothing printed anywhere.\n");
  printf("            The map is ported: vocab_map=<2.1 .npz>|auto renumbers the ids in the sampler\n");
  printf("            itself, so a `compact` corpus (65536 -> 221) trains at V=221 — 90.760.704 params,\n");
  printf("            the number 2.1's RUNS.md cites — instead of needing a vocab above 41693. The reader\n");
  printf("            is in-tree (ZIP + DEFLATE + .npy, no zlib: Kaggle's image has no `-lz` symlink),\n");
  printf("            and every checkpoint writes <ckpt>.vmap with the map's mode, sha1 and counts, so a\n");
  printf("            resume onto a different map exits 2 instead of quietly retraining a shuffled table.\n");
  printf("  [built]   overlap=1 bucketed exchange            => staging copies on a second stream, a\n");
  printf("            ring of `ring` positions per rank and publish/consume counters in place of the\n");
  printf("            window barriers. reduce_grads() returns once the last window is ENQUEUED,\n");
  printf("            so a block's gradients ship while backward walks the block under it (needs\n");
  printf("            grad_ckpt=1 for the release points; win_mb= sizes a window).\n");
  printf("            Measured at L4/D256/V4096 accum=2 on ONE shared card (the worst case, because a\n");
  printf("            copy competes with the compute it is meant to hide): exchange+norm host time\n");
  printf("            45,4 -> 29,3 ms and the step 77,1 -> 67,2 ms, 11 windows x 1 MB each. Losses\n");
  printf("            identical to overlap=0 and to the pre-pipeline binary.\n");
  printf("            Measured on 2xT4 (runs/kaggle-overlap-t4.log, 6144 tok/rank-step, 40 steps/arm):\n");
  printf("            +1,9 %% kt/s (3,77 -> 3,84). The schedule changed, the budget did not — STAGE_ELEMS\n");
  printf("            is 32 MB split across ranks AND ring slots, so a deeper ring only shrinks the\n");
  printf("            window: early fraction ~= ring/(ring*23) = 1/23 for every ring.\n");
  printf("            Both arms have now run on two REAL cards (runs/kaggle-dpres-t4.log, 191 M params,\n");
  printf("            corpus attached, 40 steps/arm, kt/s at step 40): overlap=0 4,01 | ring=2 4,07\n");
  printf("            (+1,5 %%) | ring=8 4,18 (+4,2 %%) | ring=23 win_mb=16 4,15 (+3,5 %%). The budget arm\n");
  printf("            behaves exactly as the dev box said it would — 23 of 23 windows leave early on\n");
  printf("            BOTH ranks and rank 0's counter wait falls 345,6 -> 128,3 ms/step — and that is\n");
  printf("            worth nothing more end-to-end than the free ring=8, because the wait it takes off\n");
  printf("            rank 0 is the wait rank 1 is now holding (368,3 ms). A step is coupled: overlap\n");
  printf("            changes WHO waits, not the total. Defaults moved to overlap=auto (on under\n");
  printf("            world>1 + grad_ckpt=1) and ring=8, the arm that paid without buying pinned bytes.\n");
  printf("  [missing] gather-side overlap                    => the other half of the bytes cannot be\n");
  printf("            hidden this way: the weights it carries are the ones the NEXT step's forward\n");
  printf("            reads, so there is no compute left to ride along with. Only fewer waits (bigger\n");
  printf("            windows, or a rank that steps while the other still copies) can shorten it.\n");
  printf("  [built]   data_warm=1|2 corpus pre-read            => the biggest line in that table was\n");
  printf("            not the exchange but `data`: 255-790 ms/step with host==gpu, the card idle\n");
  printf("            while the host takes page faults on the dataset mount. warm=1 touches every\n");
  printf("            page once sequentially, warm=2 keeps the corpus in RAM. Measured on 2xT4\n");
  printf("            (runs/kaggle-datawarm-t4.log): the mount reads 277 MB at 1,9 MB/s = 139 s of\n");
  printf("            prefault, and it buys back 1,45 s/step -> 2,99 to 4,2 kt/s at accum=3.\n");
  printf("  [built]   pin_h2d=1 pinned H2D staging             => ids and CE targets used to cross by\n");
  printf("            a blocking cudaMemcpy from pageable memory — a rendezvous, not a copy: the call\n");
  printf("            returns once the DMA has run, and the DMA waits for everything queued ahead of\n");
  printf("            it. On the 3060 at the deployed shape that put the tail of micro-batch a-1's\n");
  printf("            backward inside `data`: 197.8 -> 0.6 ms host per step, and the step did NOT\n");
  printf("            shorten (1556.6 -> 1565.2 ms) because the wait only moved to the next blocking\n");
  printf("            sync, the loss readback (`fwd` host 386 -> 586 against `fwd` gpu 386 -> 388).\n");
  printf("            A saturated card has nothing to win — and the T4 pair is saturated too: leg 5f\n");
  printf("            ran both paths in one session on the same two cards (runs/kaggle-h2dpin-t4.log),\n");
  printf("            `data` 320,7/0,2 -> 0,4/0,1 host/gpu while `fwd` host 634,9 -> 955,2 against\n");
  printf("            `fwd` gpu 634,8 -> 634,0; the step went 2850,7 -> 2869,8 ms (+0,7 %%), 4,33 ->\n");
  printf("            4,20 kt/s. The 1075 ms of GPU per 2668 ms step that made the other reading look\n");
  printf("            true was the OLD gpu column: one event pair per phase, so at accum=3 only the\n");
  printf("            last micro-batch window survived. With a pair per bracketing, both logs' gpu\n");
  printf("            columns sum to 100 %% of the step. pin_h2d relabels columns, it does not cut time.\n");
  printf("  [built]   opt=muon at world=2                    => no matrix is ever split: the cut moves\n");
  printf("            to the nearest element outside every one of them. That is a CORRECTNESS rule,\n");
  printf("            not a balance rule — at this shape the whole midpoint falls outside every matrix\n");
  printf("            (emb+head are the tail of the checkpoint order and Muon does not take them), so\n");
  printf("            the plain cut leaves rank 0 ALL the Newton-Schulz: 72 of 72, apply 577.5 ms GPU\n");
  printf("            vs 10.8 ms on rank 1 (2xT4 at this shape; 312/17 ms on the 3060). zero_cut=ns\n");
  printf("            moves the cut to the matrix boundary that balances that ARITHMETIC (~min^2*max)\n");
  printf("            instead of the bytes: it splits apply 280.3/274.8 and buys +8.7 %% kt/s. The price\n");
  printf("            is bytes -- one rank then pushes the LARGER half each phase (556 vs 364 MB) --\n");
  printf("            and that price did not land as time: reduce+gather host over both ranks FELL\n");
  printf("            23 %%, because at ring=1 those two columns measure WAITING, not copying.\n");
  printf("            runs/kaggle-muon-dp-t4.log has the five arms on one card pair.\n");
  printf("            The LONG run says the cut is not only fast: 8800 steps at world=2 zero_cut=ns =\n");
  printf("            108.1M tokens in 7.96 h on 2xT4 scores 116/500 --bitnet, 116/118 inside the +-\n");
  printf("            999 band, where 2.1 needed 145.5M tokens for 118/500 and this engine's own AdamW\n");
  printf("            run had 12/500 at 54.1M. Two variables moved together (opt AND global batch), so\n");
  printf("            that is a different recipe, not an A/B — and its cosine was cut at 75 %% of its\n");
  printf("            travel because exit_tokens still says 144953856: the LR tail was hot at 1.42e-04.\n");
  printf("            That silence is what the [lr] line at startup now refuses to repeat, and the\n");
  printf("            harness derives the horizon from train_steps (scripts/kaggle_push.py).\n");
  printf("            runs/kaggle-muon-qual-t4.log.\n");
  printf("  [built]   int8 ternary master (P3 item 1)       => 4 B -> 1 B/param on the six backbone\n");
  printf("            matrices per block (+ one fp32 row scale per row = 9*L*C floats), with the ternary\n");
  printf("            projection still at forward time. Quantised/streamed GRADIENTS are 2b-ii.\n");
  printf("  [missing] fp32 AdamW CPU-offload per rank       => drops 8 B/param from VRAM\n");
  printf("            See README.md for the full budget arithmetic.\n");
  printf("============================\n");
}

// out_dir, made component by component. NOT `system("mkdir -p "+out_dir)`: that handed a user string to
// a shell, and worse, its failure was ignored. An unwritable path therefore let `fopen` return null and
// the first `fprintf(csv,...)` of the log step segfaulted (rc=139) — found on the dev box, where the
// rehearsal of the Kaggle kernel inherits `out_dir=/kaggle/working/run1` from the baked CFG and cannot
// create it. The crash was after the fork, so the only thing printed was rank 1's "rank 0 is gone" and
// the reason never reached the log. Returns false so the caller can refuse before the fork.
static bool ensure_dir(const std::string& path, std::string& err){
  if(path.empty()){ err="empty path"; return false; }
  size_t pos = 0;                        // where the NEXT component starts — scanning from 0 each
  for(;;){                               // pass re-finds the same slash and never moves on
    size_t i = path.find('/', pos);
    if(i==std::string::npos) i=path.size();
    std::string head = path.substr(0,i);
    if(!head.empty() && head!="." && mkdir(head.c_str(),0775)!=0 && errno!=EEXIST){
      err = head + ": " + strerror(errno); return false;
    }
    if(i>=path.size()) break;
    pos = i+1;
  }
  return true;
}

int main(int argc, char** argv){
  Opts o; parse(o,argc,argv);
  Config& c=o.cfg;

  // Muon orthogonalises a WHOLE matrix, so under world=2 no matrix may straddle the ZeRO-1 split.
  // That is handled where the split is chosen — ddp moves its single cut point to the nearest element
  // outside every Muon matrix (see ddp.h) — which leaves nothing special to do here: the same bytes
  // still cross per step, and each rank Newton-Schulzises the matrices that fell on its side.

  // guard: ctx % chunk, head_size divisibility, chunk in supported set
  // BEFORE the fork: these are pure host checks, and a rank that returns 2 here while its peer is
  // already waiting for a /dev/shm region that will never be sized would spend 60 s saying so.
  if(c.ctx_len % c.chunk_len){ fprintf(stderr,"ctx_len %d not divisible by chunk_len %d\n",c.ctx_len,c.chunk_len); return 2; }
  if(c.n_embd % c.head_size){ fprintf(stderr,"n_embd %d not divisible by head_size %d\n",c.n_embd,c.head_size); return 2; }
  // recurrence kernels are templated on (head_size, chunk); N=64 currently supports chunk_len=16 only.
  if(c.head_size==64 && c.chunk_len!=16){ fprintf(stderr,"head_size=64 requires chunk_len=16 (only templated combo)\n"); return 2; }

  // Same reasoning as the three guards above: `out_dir` is where the csv and every checkpoint of the
  // run goes, so a path that cannot be written is a reason to refuse, not a reason to fork a second
  // process and discover it 100 steps later. Skipped for `plan=1`, which writes nothing.
  if(!o.plan){
    std::string derr;
    if(!ensure_dir(o.out_dir, derr)){
      fprintf(stderr,"[out] cannot create out_dir=%s (%s) — no csv, no checkpoints, no run. "
                     "Pass out_dir=<a writable path>.\n", o.out_dir.c_str(), derr.c_str());
      return 2;
    }
  }

  // ---- the vocab map, read BEFORE the fork. Two reasons it cannot live further down: it sets
  // c.vocab_size, which every rank must see identically (the ZeRO-1 cut and the SOWC cfg8 both derive
  // from the shapes), and a map that will not load is a reason to refuse while exactly one process
  // exists — the lesson of every guard above is that a rank which refuses after its peer attached
  // leaves that peer waiting out a timeout for a region nobody is going to fill.
  VocabMap vm;
  if(o.vocab_map != "none"){
    std::string vpath;
    if(o.vocab_map == "auto"){
      if(o.data.empty())
        fprintf(stderr,"[vocab] vocab_map=auto but no data=<path> was passed — there is no corpus to "
                       "find a map next to. Training on the raw ids.\n");
      else if(!VocabMap::discover(o.data, vpath)){
        // discover() names what it looked for, and it names it whether or not it is there: the path
        // in the message is the useful half, so the "nothing found" case has to throw the name away
        // again before the loader below sees a non-empty string.
        fprintf(stderr,"[vocab] vocab_map=auto: no vocab_map.npz next to the corpus (looked for %s)."
                       " Training on the raw ids at vocab_size=%d.\n", vpath.c_str(), c.vocab_size);
        vpath.clear();
      }
    } else vpath = o.vocab_map;
    if(!vpath.empty()){
      std::string verr;
      // An explicit path that does not load is a refusal, not a fallback: `vocab_map=<path>` is how a
      // V221 leg says which renumbering it trains under, and running the other one silently is the
      // failure this whole port exists to prevent.
      if(!vm.load(vpath, verr)){ fprintf(stderr,"%s\n", verr.c_str()); return 2; }
      if(o.data.empty()){
        fprintf(stderr,"[vocab] %s renumbers into V=%lld but there is no corpus to renumber (no"
                       " data=<path>): the map's token count cannot be checked against anything and a"
                       " synthetic stream needs no map. Refusing.\n", vpath.c_str(),
                (long long)vm.vocab_size);
        return 2;
      }
      // 2.1's load_vocab_map makes this FATAL, for the same reason: a map built from a different
      // corpus renumbers the WRONG ids and nothing downstream notices — the shapes match, the loss
      // curve looks healthy, and the model has been taught a shuffle.
      struct stat dst;
      if(stat(o.data.c_str(), &dst) != 0){
        fprintf(stderr,"[vocab] cannot stat the corpus %s (%s) — the map's corpus_tokens cannot be"
                       " checked against it, and that check is the one thing standing between a"
                       " mismatched pair and a wasted run. Refusing.\n", o.data.c_str(), strerror(errno));
        return 2;
      }
      int64_t toks = (int64_t)dst.st_size/2;
      if(toks != vm.corpus_tokens){
        fprintf(stderr,"[vocab] FATAL: %s was built from %'lld tokens but %s holds %'lld. Re-run 2.1's"
                       " scripts/vocab_usage.py against the corpus being trained on, or pass the map"
                       " that belongs to this file.\n", vpath.c_str(),
                (long long)vm.corpus_tokens, o.data.c_str(), (long long)toks);
        return 2;
      }
      // The map decides V. An explicit vocab_size= that disagrees is not overruled quietly: it is the
      // one argument in the line that would have to change for the map to be usable, so the run stops
      // and says which of the two the caller meant.
      if(o.gave_vocab && (int64_t)c.vocab_size != vm.vocab_size){
        fprintf(stderr,"[vocab] FATAL: vocab_size=%d was passed but %s renumbers the corpus into"
                       " V=%lld — the embedding would be a different width than the table the ids are"
                       " written for. Drop vocab_size= (the map sets it) or pass vocab_map=none to keep"
                       " %d.\n", c.vocab_size, vpath.c_str(), (long long)vm.vocab_size, c.vocab_size);
        return 2;
      }
      c.vocab_size = (int)vm.vocab_size;
      printf("[vocab] map %s: mode=%s %lld -> %lld (distinct=%lld, max_id=%lld, corpus=%'lld tokens,"
             " sha1=%s)\n", vpath.c_str(), vm.mode.c_str(), (long long)VOCAB_OLD,
             (long long)vm.vocab_size, (long long)vm.distinct, (long long)vm.old_max,
             (long long)vm.corpus_tokens, vm.sha1.c_str());
    }
  } else if(!o.data.empty()){
    // The one case worth a line: a rehearsal that forgot the knob burns GPU hours at V=65536 next to
    // the map it meant to train through. Checked by a stat, so it costs nothing to ignore.
    std::string vpath;
    if(VocabMap::discover(o.data, vpath))
      printf("[vocab] %s exists and is NOT being used (vocab_map=none) — ids train as stored, V stays"
             " %d\n", vpath.c_str(), c.vocab_size);
  }

  // Rung S1 sits ON grad_ckpt: the boundary set only exists because the blocks keep nothing but their
  // seams. Asked for without it, the slab would be pinned for nothing while the whole activation graph
  // stays on the card -- and a test that forgot `grad_ckpt=1` in its arms would report "parity"
  // numbers for a code path that never ran, which is exactly what this refusal caught. Checked here,
  // before the fork, so neither rank starts.
  if(c.ckpt_offload && !c.grad_ckpt){
    fprintf(stderr,"[cfg] ckpt_offload=1 needs grad_ckpt=1: without checkpointing there is no boundary"
                   " set to offload. Set grad_ckpt=1 (or drop ckpt_offload).\n");
    return 2;
  }

  // P3 item 1. Two refusals, both before the fork like the one above.
  if(c.int8_master && !c.bitnet){
    fprintf(stderr,"[cfg] int8_master=1 needs bitnet=1: with bitnet off those six matrices are read as"
                   " plain fp32 by linear(), so there are no codes to store — turning them into codes"
                   " would quietly replace a trained fp32 weight by its quantisation.\n");
    return 2;
  }
  // P3 item 1, second half. What int8 + ZeRO-1 used to be missing was not the arithmetic — both
  // optimisers requantise a WHOLE matrix and refuse a slice (adamw.cu's int8 branch, adafactor.cu's
  // sharded check) — it was the wire: window() copied `t->d`, and an int8 leaf has no fp32 payload at
  // all, so a world>1 run died at ddp.cu whatever the optimizer was (measured at opt=muon too: rc=134).
  // window() now carries the SowQW layout (codes + the scale of each row the window touches), and the
  // remaining question, "may a matrix be cut between two ranks", is settled by the `whole` list below:
  // every quantised leaf is whole, so a row scale never has two owners. `plan=1` still never reaches
  // window() — it is the rung's PRICE, not a deploy promise.
  if(c.ckpt_fp32 && !c.int8_master)
    fprintf(stderr,"[cfg] ckpt_fp32=1 with int8_master=0 does nothing: every master is already fp32"
                   " (it only matters when a run stores codes).\n");
  // P3 item 2b-i. The refusals are one per *reachable* condition in PLAN 12.2 item 2b, all before the
  // fork like the two above. Each names WHY the word "stream" would mean something else there: a knob
  // that quietly changes what a step *is* would still print a plausible loss curve, which is the worst
  // way for a training engine to be wrong.
  if(c.grad_stream){
    if(!c.int8_master){
      fprintf(stderr,"[cfg] grad_stream=1 needs int8_master=1: lát dW được ghi thẳng vào master int8,"
                     " và với master fp32 thì không có accumulator 4 B/param nào để bỏ — cái buffer mà"
                     " item 2b định cắt chính là cái lá này vẫn phải có.\n");
      return 2; }
    if(o.use_muon){
      fprintf(stderr,"[cfg] grad_stream=1 với opt=muon chưa làm được: Newton-Schulz cần CẢ ma trận trong"
                     " tay (§D3 mục 2), nên lát vừa sinh ra đã phải dựng lại thành nguyên ma trận — đúng"
                     " cái buffer item 2b định bỏ. Đổi sang opt=adamw, hoặc chờ 2b-ii.\n");
      return 2; }
    if(o.use_adaf){
      // Item 3 was the candidate this refusal was written against, and it does not dissolve it: the
      // column factor is a SUM OVER ROWS, so a row slice cannot age nu_c on its own and `a` needs the
      // sum of every row factor. Streaming a factored moment means carrying the column statistics across
      // slices, which is exactly what 2b-ii is for.
      fprintf(stderr,"[cfg] grad_stream=1 với opt=adafactor chưa làm được: nu_c là tổng theo HÀNG nên một"
                     " lát hàng không tự làm già nó được, và `a` cần tổng của toàn bộ nu_r. Port item 3"
                     " không xoá được điều kiện này — nó là 2b-ii. Chạy chứng minh cơ chế thì"
                     " opt=adamw.\n");
      return 2; }
    if(o.accum > 1){
      fprintf(stderr,"[cfg] grad_stream=1 với accum=%d chưa làm được: vòng bước xen kẽ fwd/bwd theo"
                     " micro-batch (train.cu:1186/1194/1213), nên ghi master ngay trong backward biến MỘT"
                     " bước tích luỹ thành %d bước inner-loop — thuật toán khác chứ không phải sai số."
                     " Đó là 2b-ii.\n", o.accum, o.accum);
      return 2; }
    // world>1 needed no branch here while the int8 guard sat two blocks up: `int8_master=1 + world>1`
    // was unreachable-without-refusal for every optimizer, so grad stream inherited a refusal it never
    // wrote. That guard is now the SowQW exchange (P3 item 1's second half), which is exactly the
    // change that makes THIS branch reachable — and it deserves its own sentence, because the reason is
    // PLAN 12.2 item 2b condition 3 rather than a missing flag: the ZeRO exchange reads and writes
    // W->grad itself (ddp.cu window()'s use_grad path, and dir_begin() creates the grad on BOTH sides
    // before any window moves), so removing the accumulator removes the mailbox the peer's averaged
    // gradient arrives in. Answering that is 2b-ii, not a switch in this list.
    if(o.world > 1){
      fprintf(stderr,"[cfg] grad_stream=1 + world>1 chưa làm được: lá streamed không có `grad` để"
                     " exchange đọc và ghi, tức mailbox mà ZeRO-1 dùng để gửi gradient trung bình chính"
                     " là buffer item 2b bỏ đi. Điều kiện 3 của PLAN 12.2 mục 2b; câu trả lời là 2b-ii."
                     " Chạy chứng minh grad_stream thì world=1.\n");
      return 2; }
    if(c.grad_clip > 0.f){
      fprintf(stderr,"[cfg] grad_stream=1 với grad_clip=%g chưa làm được: gscale chỉ tính được SAU toàn"
                      " bộ backward (train.cu:1271-1280), mà lát đầu tiên thì được áp TRƯỚC thời điểm đó."
                      " Với grad_stream thì hoặc chấp nhận gscale trễ một bước, hoặc giữ lại buffer cho"
                      " những bước clip bind — cả hai đều là chuyện của 2b-ii. Chạy chứng minh cơ chế thì"
                      " đặt grad_clip=0.\n", c.grad_clip);
      return 2; }
  }
  // No warning for int8_sr here, deliberately: its default is 1, so printing one would put a line in
  // every fp32 run's log about a knob nobody touched. What a reader needs is which re-encode an INT8 run
  // used, and that is printed by use_int8_masters() (src/model.cu).

  // Both ranks inherit this because it is set before the fork, exactly like the cut and the ring.
  set_pin_h2d(o.pin_h2d != 0);
  set_tern8_sr(c.int8_sr);

  // ---- rank 1 is a fork of this process, and it has to happen before the first CUDA call.
  // A child born after cudaInit inherits a context the driver will not rebind, so it can never
  // touch the GPU; splitting here (pure host code) costs nothing and argv is inherited, so both
  // ranks read the same config, out_dir and checkpoint path by construction.
  static pid_t g_kid = -1;
  int rank = 0; pid_t kid = -1;
  if(o.world > 1){
    if(o.world != 2){
      fprintf(stderr,"[dp] world=%d is not supported: the transport is a 2-slot shared-memory "
                     "region (a Kaggle GPU session is exactly 2x T4)\n", o.world);
      return 2;
    }
    ddp::set_ranks(2, 0, std::to_string((long)getpid()));
    kid = fork();
    if(kid < 0){ perror("[dp] fork"); return 2; }
    if(kid == 0){ ddp::set_ranks(2, 1, std::to_string((long)getppid())); rank = 1; }
    // Rank 0 has to learn the child's pid from fork(), not from the shared region: if that child
    // dies before it can write anything, the region still says "nobody here" and rank 0 would wait
    // out the whole barrier timeout for a process the kernel can already tell it is gone.
    else if(kid > 0) ddp::set_child_pid((int64_t) kid);
    ddp::set_shm_mb(o.shm_mb);        // same argv on both ranks, so the window plan cannot diverge
    ddp::set_win_mb(o.win_mb);
    ddp::set_zero_cut(o.zero_cut);    // ... and neither can the cut: "ns" is derived from the shapes,
                                      // which every rank walks in the same checkpoint order
    // auto (overlap=-1): on where it was measured to pay, off where it cannot. Under grad_ckpt=0 the
    // pipelined protocol still runs, it just has no per-block release point to hide behind, so an
    // unconditional default would turn "+4 %" into "always pay for a ring".
    if(o.overlap < 0) o.overlap = c.grad_ckpt ? 1 : 0;
    ddp::set_overlap(o.overlap);
    ddp::set_ring(o.ring);
    // The ring and the counters work without grad_ckpt, but with the whole activation graph alive
    // there is no per-block "these gradients are final" moment to release at, so the pipeline would
    // pay for the ring and hide nothing. Say so instead of letting a log line imply otherwise.
    if(o.overlap && !c.grad_ckpt && rank == 0)
      printf("[dp] overlap=%d WITHOUT grad_ckpt=1: no per-block release point, so the exchange runs "
             "the pipelined protocol but overlaps nothing. Set grad_ckpt=1 to actually hide it.\n",
             o.overlap);
    // Two processes, one stdout: line buffering keeps each log line in one write().
    setvbuf(stdout, nullptr, _IOLBF, 0);
    // Every way rank 0 can leave -- including the refusals in the resume block, which are the whole
    // point of this hook -- waits for rank 1 instead of orphaning it. Registered HERE, before
    // attach() registers its own handler: atexit runs them in reverse order, so the peer sees the
    // goodbye flag first and then gets reaped, rather than spinning while rank 0 waits for it.
    g_kid = kid;
    // Bounded, because the wait has one blind spot: a rank 0 whose own attach() failed never got to
    // write a goodbye flag, and rank 1 would then sit in the barrier while rank 0 sits here. 60 s is
    // ~30 real T4 steps; past that the child is stuck, and taking it down is the honest answer.
    if(kid > 0) atexit([]{
      if(g_kid <= 0) return;
      int st = 0;
      for(int i = 0; i < 600; i++){
        if(waitpid(g_kid, &st, WNOHANG) > 0) return;
        usleep(100000);
      }
      kill(g_kid, SIGKILL);
      waitpid(g_kid, &st, 0);
    });
  }
  const bool L0 = (rank == 0);
  const bool dp = ddp::on();
  if(!o.pin_h2d && L0)
    printf("[h2d] pin_h2d=0 — ids and CE targets travel by one blocking pageable cudaMemcpy per "
           "micro-batch, the path the pinned ring replaced\n");
  int ndev = 1; cudaGetDeviceCount(&ndev);
  init_device(rank % ndev);
  if(dp && L0) printf("[dp] world=2 on %d GPU(s): rank 0 -> device %d, rank 1 -> device %d\n",
                      ndev, 0 % ndev, 1 % ndev);
  // rank % ndev keeps a one-card box usable for the two-rank tests, and it is also what a leaked
  // CUDA_VISIBLE_DEVICES turns into on a two-card box: both ranks on device 0, one busy card, and
  // a log that still says world=2. Say which of those two situations this is, in the log line a
  // reader is already looking at.
  if(dp && L0 && ndev < 2){
    const char* cvd = getenv("CUDA_VISIBLE_DEVICES");
    printf("[dp] !! both ranks share device 0 because the process sees %d GPU. %s\n", ndev,
           (cvd && *cvd) ? "CUDA_VISIBLE_DEVICES is masking the rest -- set it to 0,1 (or unset it) "
                          "to put a rank on each card."
                        : "This host has one visible card, so this run is a plumbing test, not a "
                          "two-GPU run: nvidia-smi will show one busy card holding two processes.");
  }

  // PLAN §12.6 mục 4: "kernel có spill không" và "shape lớn có phủ được SM không" là hai câu hỏi
  // khác nhau. ptxas trả lời câu thứ nhất cho ĐÚNG kiến trúc nó compile (cột registers/stack frame
  // ở build log, PTXASV=1), còn block/SM là quyết định của driver trên card đang chạy, nên câu thứ
  // hai phải đo trên T4 thật. occ=1 in cả hai vế; nó không cần model, chạy được với do_train=0.
  if(o.occ && L0){
    cudaDeviceProp pr;
    if(cudaGetDeviceProperties(&pr, rank % ndev) == cudaSuccess){
      Wkv7Occ x;
      printf("[occ] %s (cc %d.%d): %d SM, %d thread/SM, %d block/SM, %d reg/SM, %lld B smem/SM\n",
             pr.name, pr.major, pr.minor, pr.multiProcessorCount, pr.maxThreadsPerMultiProcessor,
             pr.maxBlocksPerMultiProcessor, pr.regsPerMultiprocessor,
             (long long)pr.sharedMemPerMultiprocessor);
      if(!wkv7_occupancy(c.head_size, c.chunk_len, x)){
        printf("[occ] (N=%d, chunk=%d): không có instantiation nào — occupancy không đo được\n",
               c.head_size, c.chunk_len);
      } else {
        printf("[occ] wkv7_fwd<%d,%d> blk=%d: %d reg/thread, %zu B local/thread, %zu B smem/block"
               " -> %d block/SM\n", c.head_size, c.chunk_len, c.head_size, x.fwd_regs,
               x.fwd_local, x.fwd_smem, x.fwd_blocks);
        printf("[occ] wkv7_bwd<%d,%d> blk=%d: %d reg/thread, %zu B local/thread, %zu B smem/block"
               " -> %d block/SM\n", c.head_size, c.chunk_len, c.head_size, x.bwd_regs,
               x.bwd_local, x.bwd_smem, x.bwd_blocks);
        const int H = c.n_head(), B = c.micro_bsz;
        const long sm = pr.multiProcessorCount;
        for(int which = 0; which < 2; which++){
          const char* nm = which ? "bwd" : "fwd";
          int bps = which ? x.bwd_blocks : x.fwd_blocks;
          if(bps <= 0) continue;
          const long wave = sm * bps;                     // block một wave chứa nổi
          const int g13 = 74;                             // 13B: H = 4736/64, B = 1
          printf("[occ] %-3s: shape này grid(%d,%d)=%d block -> %.2f block/SM, %ld block/wave"
                 " (%s);  13B grid(%d,1)=%d block -> %.2f block/SM (%s)\n",
                 nm, H, B, H * B, (double)H * B / sm, wave,
                 (H * B <= wave ? "1 wave" : "nhiều wave"), g13, g13,
                 (double)g13 / sm, (g13 <= wave ? "đủ một wave, card không đói"
                                                : "không đủ một wave"));
        }
      }
    } else cudaGetLastError();
  }

  Model m; m.cfg=c;
  // No build(): the whole point of the planner is that a 167 GiB shape is refused on the host, in
  // milliseconds, by a process that never asked the driver for a byte.
  if(o.plan && L0) print_plan(o);
  if(o.plan) return 0;

  if(L0) { printf("[build] L=%d D=%d V=%d ...", c.n_layer,c.n_embd,c.vocab_size); fflush(stdout); }
  m.build();
  if(L0) printf(" %'lld params (%.2f M)\n",(long long)m.num_params(), m.num_params()/1e6);
  // BEFORE the resume: a ver-3 checkpoint stores codes, and a leaf that has not been converted yet
  // cannot read them. An fp32 checkpoint loaded into an already-converted leaf is fine — restore
  // quantises it through the same kernel the optimizer uses.
  if(c.int8_master) m.use_int8_masters();

  // The exchange region is sized from the parameter vector, and the optimizer slices on the range
  // it publishes, so attach must land between build() and opt.init().
  if(dp){
    std::vector<Tensor*> leaves, whole;
    for(auto& p : m.params){ leaves.push_back(p.t);
      // Item 3 asks for the same protection over a different set: Muon cannot orthogonalise half a
      // matrix and Adafactor cannot normalise one — the factored moment IS the row and column summary of
      // the whole, and `a` needs the sum over every row. So the cut sits outside every tensor either of
      // them steps whole, and adafactor.cu's refusal below is the tripwire if that alignment breaks.
      // A leaf that stores codes joins the list for the same reason and not a fourth one: its row scale
      // is per ROW, so a cut inside a quantised matrix gives two ranks a stake in one scale, and
      // use_int8_masters() has already run — `q` is set here, and this is the only place that can move
      // the cut before the region is sized. One predicate, because tern8_takes IS muon_takes and pushing
      // the same tensor twice would describe the same span twice in align_cut's scan.
      if((o.use_muon && muon_takes(p.name, p.t)) || (o.use_adaf && adaf_factored(p.t)) || p.t->q)
        whole.push_back(p.t); }
    std::string e;
    if(!ddp::attach(leaves,e,whole)){ fprintf(stderr,"[dp] rank %d: %s\n",rank,e.c_str()); return 2; }
    // attach() is the first moment these numbers exist, so the pipeline's shape is reported here and
    // not in --plan: window, ring depth and window count are what its cost is made of.
    if(L0) printf("[dp] %s: %lld ring x %lld fp32 window = %.1f MB pinned, %lld window steps per phase,"
                  " %.0f MB cross per rank per phase\n",
                  ddp::pipelined()? "overlap=1, copy stream + publish/consume counters"
                                  : "overlap=0, one window at a time (ring=1, the same counters)",
                  (long long)ddp::ring_positions(), (long long)ddp::window_elems(),
                  ddp::ring_positions()*ddp::window_elems()*4.0*2.0/1048576.0,
                  (long long)ddp::chunk_iters(),
                  (double)(ddp::total_elems()-ddp::owned_elems())*4.0/1048576.0);
    // A second line rather than a changed first one: the fp32 runs' `[dp]` stays byte-identical for
    // every log already in runs/, and this says the only new thing -- under int8 masters the two halves
    // of the exchange are no longer the same size, because codes+rows is 1,25 B/param where the
    // gradient is still 4. Per DIRECTION, which the first version got wrong: the gather ships OWN and
    // takes back PEER, and the cut does not divide the quantised matrices evenly between the two shards,
    // so reading only the inbound half reported "no change" on the very run that motivated the number.
    if(L0){
      int64_t out32 = ddp::owned_elems()*4, in32 = (ddp::total_elems()-ddp::owned_elems())*4;
      int64_t out = ddp::packed_own_bytes(), in = ddp::packed_peer_bytes();
      if(out != out32 || in != in32)
        // One decimal, not integer MB: the `[dp]` gate runs this at a 0,5 MB exchange, where "%.0f"
        // would print 0 and 1 and make the comparison a rounding accident instead of a measurement.
        printf("[dp] weight phase carries int8 masters: this rank ships %.1f MB instead of %.1f, receives"
               " %.1f instead of %.1f per phase (1 B of code + 4 B of scale per row; the peer mirrors it)\n",
               out/1048576.0, out32/1048576.0, in/1048576.0, in32/1048576.0);
    }
  }
  // Muon's buffers are per-rank state under ZeRO-1, exactly like the .swod Adam shard, so the file
  // is named per rank there. The world=1 name is unchanged: checkpoints already on disk keep working.
  auto mub_of=[&](const std::string& cp){ return cp + (dp ? ".mub.r"+std::to_string(rank) : ".mub"); };
  auto afd_of=[&](const std::string& cp){ return cp + (dp ? ".afd.r"+std::to_string(rank) : ".afd"); };

  Muon mu;
  if(o.use_muon){
    mu.lr_scale=o.muon_lr; mu.mom=o.muon_mom; mu.mom_start=o.muon_mom0; mu.mom_warm=o.muon_mom_warm;
    mu.ns_steps=o.muon_ns; mu.nesterov = o.muon_nesterov != 0;
    mu.wd = (o.muon_wd > 0.f)? o.muon_wd : 0.f;   // reference Muon: no decay
    std::string e;
    if(!mu.init(m,e)){ fprintf(stderr,"[opt] %s\n",e.c_str()); return 2; }
    const int64_t all = muon_elems(m);
    if(L0) printf("[opt] Muon: %zu matrices = %'lld params (%.0f%%), this rank runs %ld of them for "
                  "%'lld params | lr = schedule x %.3g (%.2e at lr_init) | momentum %.2f->%.2f over "
                  "%d steps | ns_steps=%d nesterov=%d | wd=%.3g\n",
                  mu.items.size(),(long long)all, 100.0*all/(double)m.num_params(), mu.owned_mats,
                  (long long)mu.state_elems,
                  mu.lr_scale, c.lr_init*mu.lr_scale, mu.mom_start, mu.mom, mu.mom_warm,
                  mu.ns_steps, (int)mu.nesterov, mu.wd);
  }
  Adafactor af;
  if(o.use_adaf){
    af.beta2=o.adaf_beta2; af.eps2=o.adaf_eps2; af.clip=o.adaf_clip;
    std::string e;
    if(!af.init(m,e)){ fprintf(stderr,"[opt] %s\n",e.c_str()); return 2; }
    if(L0) printf("[opt] Adafactor: %ld/%zu items stepped here, %ld factored at rows+cols => %'lld B of"
                  " state/rank (%.4f B/param) | beta2=%.2g rho>=0,98 eps1=1e-30 eps2=%.3g clip=%.3g"
                  " | lr = schedule, cùng nhóm lr/wd với AdamW\n",
                  af.owned_items, af.items.size(), af.factored_items, (long long)af.state_bytes,
                  (double)af.state_bytes/(double)m.num_params(), af.beta2, af.eps2, af.clip);
  }
  AdamW opt; opt.init(m,c.beta1,c.beta2,c.adam_eps,
                      o.use_adaf ? AdamW::Takes::NONE
                                 : (o.use_muon ? AdamW::Takes::MATRICES_TO_MUON : AdamW::Takes::ALL));
  // The consumer must be registered before the first forward marks any leaf: grad_stream() reports
  // knob AND consumer together, so a knob turned on with nobody to take the slices leaves every leaf
  // on the old path — which is a slow run, not a lost gradient.
  if(c.grad_stream) opt.install_grad_stream(c.gs_rows);
  if(L0 && c.grad_stream)
    printf("[grad_stream] dW tính theo lát %d hàng và ghi thẳng vào master int8 ngay trong backward;"
           " lá ternary không còn grad buffer. Điều kiện đã chốt ở refusal: accum=1, world=1,"
           " grad_clip=0, opt=adamw\n", c.gs_rows);
  if(dp && L0){
    // Two state pools now, split two different ways: Adam on the flat range, Muon on whole matrices.
    // ddp::owned_elems() alone would count the matrices as Adam state and overstate the GB.
    const int64_t ad = opt.owned_elems();
    if(o.use_adaf)
      // The Adam number is zero here by construction (AdamW::Takes::NONE), and this line says which
      // optimizer took the state instead — otherwise a reader compares 0,00 GB/rank to the muon arm's
      // 24,1 and concludes the run is free.
      printf("[dp] ZeRO-1: Adafactor steps every parameter — %ld of %zu items on this rank, %'lld B of"
             " state (%.4f B/param). Factored matrices are stepped whole, so the cut only shards the"
             " vectors; Adam state: 0 params.\n",
             af.owned_items, af.items.size(), (long long)af.state_bytes,
             (double)af.state_bytes/(double)m.num_params());
    else if(o.use_muon)
      printf("[dp] ZeRO-1: Adam state for %'lld of %'lld params (%.2f GB/rank) + %ld Muon buffers for "
             "%'lld params (%.2f GB/rank)\n",(long long)ad,(long long)m.num_params(),
             ad*8.0/1073741824.0, mu.owned_mats,(long long)mu.state_elems,
             mu.state_elems*4.0/1073741824.0);
    else
      printf("[dp] ZeRO-1: each rank keeps Adam state for %'lld of %'lld params (%.2f GB/rank "
             "instead of %.2f GB)\n",(long long)ad,(long long)m.num_params(),
             ad*8.0/1073741824.0, m.num_params()*8.0/1073741824.0);
  }

  long step0=0, tokens_seen=0;
  if(o.resume!="none" && !o.resume.empty()){
    std::string cp=o.resume;
    // Under item 3 the Adam section is not this run's state (AdamW owns nothing), so it is not even
    // offered: a weights-only restore, and the .afd block below brings the factors back.
    bool ok = load_checkpoint(m,cp.c_str(),&step0,&tokens_seen, o.use_adaf ? nullptr : &opt);
    // A resume that cannot be honoured must not fall through to a fresh run: the symptom is a curve
    // that restarts hundreds of steps later, and the first `save_every` then OVERWRITES the checkpoint
    // it failed to read. A file that is simply absent is the other thing -- the kernels pass resume=
    // unconditionally and their first run has nothing there -- so the two are separated, and the
    // existing-but-unreadable case is fatal exactly like the shard/step mismatch below it.
    if(!ok){
      if(!file_exists(cp)) fprintf(stderr,"[resume] %s not found -- fresh start\n", cp.c_str());
      else {
        fprintf(stderr,"[resume] %s exists but could not be loaded, so this run refuses to start fresh "
                       "over it (that would train from random weights and then save over the real "
                       "checkpoint). Fix the config it was trained with, or point resume= elsewhere.\n",
                cp.c_str());
        return 2;
      }
    }
    else if(L0) printf("[resume] from %s at step=%ld tokens=%ld\n",cp.c_str(),step0,tokens_seen);
    // Switching opt=muon -> opt=adamw across a resume is legal but not free: the .mub next to the
    // checkpoint is the only place those 72 matrices kept state, and AdamW cannot read it. Say so,
    // because the symptom is a loss curve that restarts hundreds of steps later.
    if(ok && !o.use_muon && (file_exists(cp + ".mub") || file_exists(cp + ".mub.r0")) && L0)
      printf("[resume] %s carries a .mub (that run used opt=muon): the backbone matrices now start "
             "with zero Adam state\n", cp.c_str());
    // The same asymmetry in item 3's direction: a .afd next to a checkpoint this run does not read
    // means the row/column factors start at zero, and a loss curve that restarts is the only evidence.
    if(ok && !o.use_adaf && (file_exists(cp + ".afd") || file_exists(cp + ".afd.r0")) && L0)
      printf("[resume] %s carries a .afd (that run used opt=adafactor): the factored moments start at "
             "zero here, which is a restart of the optimizer, not of the run\n", cp.c_str());
    // The map a checkpoint was trained through is part of what resuming it means: the weights are
    // rows of an embedding indexed by RENUMBERED ids. Load a different map and every row keeps its
    // number while the ids it stands for change — a curve that continues exactly as smoothly as if
    // nothing happened. So the identity is guarded, not inferred, and it lives in a `<ckpt>.vmap`
    // side file because SOWC's cfg8 is a fixed 8 ints that tools/sowc2pt.py and 2.1's evaluator read
    // positionally (same reason AdamW's shards and Muon's .mub are side files).
    if(ok){
      VocabRecord rec; std::string verr;
      if(!load_vocab_record(cp + ".vmap", rec, verr)){
        fprintf(stderr,"%s\n", verr.c_str()); return 2;
      }
      if(vm.used && !rec.present){
        fprintf(stderr,"[resume] %s carries no .vmap, so the map it was trained through is unknown,"
                       " and this run is bringing %s (sha1=%s). Nothing proves they are the same"
                       " renumbering — and a checkpoint from before the vocab-map port cannot be"
                       " resumed through a map at all. Resume without vocab_map=, or start the V221"
                       " run fresh.\n", cp.c_str(), vm.path.c_str(), vm.sha1.c_str());
        return 2;
      }
      if(!vm.used && rec.present){
        fprintf(stderr,"[resume] %s was trained through a %s map (V=%lld, sha1=%s) but this run passes"
                       " no vocab_map=: the ids would train as stored against an embedding whose rows"
                       " mean compact ids. Pass vocab_map=<the same map>.\n",
                cp.c_str(), rec.mode.c_str(), (long long)rec.vocab_size, rec.sha1.c_str());
        return 2;
      }
      if(vm.used && rec.present && rec.sha1 != vm.sha1){
        fprintf(stderr,"[resume] FATAL: %s was trained through a map with sha1 %s (%s, V=%lld) but this"
                       " run brings %s (sha1=%s, V=%lld). Different bytes, so a different"
                       " renumbering — even if the two agree on vocab_size. 2.1 makes the same pair"
                       " fatal for the same reason: the loss curve cannot show it.\n",
                cp.c_str(), rec.sha1.c_str(), rec.mode.c_str(), (long long)rec.vocab_size,
                vm.path.c_str(), vm.sha1.c_str(), (long long)vm.vocab_size);
        return 2;
      }
      if(vm.used && L0)
        printf("[resume] map %s matches the checkpoint's record (sha1=%s)\n",
               vm.path.c_str(), vm.sha1.c_str());
    }
    // Under ZeRO-1 the momentum lives in per-rank side files next to the SOWC checkpoint, because
    // the SOWC format holds a whole-model state and a rank only has half of it.
    // opt=adafactor skips this: AdamW::Takes::NONE leaves it with no items at all, so a .swod on disk
    // would be a file for an optimizer that is not running, and load_shard's completeness check would
    // refuse it — which is exactly the right verdict but the wrong reason to report.
    if(ok && opt.sharded && !o.use_adaf){
      std::string sp = cp + ".r" + std::to_string(rank) + ".swod";
      if(!file_exists(sp)){
        if(L0) printf("[resume] no %s — Adam state comes from the checkpoint's own section if it has one\n",
                      sp.c_str());
      } else {
        if(!opt.load_shard(sp.c_str())){ fprintf(stderr,"[dp] rank %d: shard %s is not usable here\n",rank,sp.c_str()); return 2; }
        // A shard from a different step than the weights means the run died between the checkpoint
        // rename and the shard renames. Resuming that pair would train on half-restored momentum and
        // show up as a loss spike hundreds of steps later, so it is fatal rather than warned about.
        if(opt.shard_step != step0){
          fprintf(stderr,"[dp] rank %d: shard %s is from step %ld but %s is from step %ld — inconsistent "
                         "pair (the run was killed mid-save). Resume from ckpt_prev.pt or start fresh.\n",
                  rank, sp.c_str(), opt.shard_step, cp.c_str(), step0);
          return 2;
        }
        if(L0) printf("[resume] optimizer shards: %s + %s\n",
                      (cp+".r0.swod").c_str(), (cp+".r1.swod").c_str());
      }
    }
    // Muon's single buffer is optimizer state as much as m,v is, and the SOWC layout has to stay
    // byte-compatible for sowc2pt.py + 2.1's evaluator, so it gets its own side file.
    if(ok && o.use_muon){
      std::string mp = mub_of(cp);
      // Per-rank momentum files mean a world=2 save can land on one rank and not the other. Resume
      // that pair and the rank with no file trains on zeroed momentum while its peer carries the
      // history, which looks like a bad Muon rather than a torn save. The peer's file is the evidence.
      if(dp && !file_exists(mp) && file_exists(cp + ".mub.r" + std::to_string(1 - rank))){
        fprintf(stderr,"[opt] %s exists but %s does not — the world=2 save was interrupted. Resume "
                       "from ckpt_prev.pt (with its .mub.r pair) or start fresh.\n",
                (cp + ".mub.r" + std::to_string(1 - rank)).c_str(), mp.c_str());
        return 2;
      }
      // Moving a world=1 Muon run onto two ranks: the single whole-model .mub is a valid seed,
      // because each rank picks out exactly the matrices it now owns and leaves the rest.
      if(dp && !file_exists(mp) && file_exists(cp + ".mub")){
        if(L0) printf("[resume] %s has no per-rank .mub — seeding both ranks from %s\n",
                      cp.c_str(), (cp + ".mub").c_str());
        mp = cp + ".mub";
      }
      if(!file_exists(mp)){ if(L0) printf("[resume] no %s — Muon momentum starts fresh\n",mp.c_str()); }
      else if(!mu.load_state(mp.c_str())){
        fprintf(stderr,"[opt] %s is not usable here (wrong names/sizes/rank)\n",mp.c_str()); return 2;
      } else if(mu.state_step != step0){
        fprintf(stderr,"[opt] %s is from step %ld but %s is from step %ld — inconsistent pair (killed "
                       "mid-save). Resume from ckpt_prev.pt or start fresh.\n",
                mp.c_str(), mu.state_step, cp.c_str(), step0);
        return 2;
      }
    }
    // Item 3's factors are the same kind of state and get the same treatment: a per-rank side file, the
    // torn-save check against the peer's file, and the step-pair check against the weights.
    if(ok && o.use_adaf){
      std::string ap = afd_of(cp);
      if(dp && !file_exists(ap) && file_exists(cp + ".afd.r" + std::to_string(1 - rank))){
        fprintf(stderr,"[opt] %s exists but %s does not — the world=2 save was interrupted. Resume "
                       "from ckpt_prev.pt (with its .afd.r pair) or start fresh.\n",
                (cp + ".afd.r" + std::to_string(1 - rank)).c_str(), ap.c_str());
        return 2;
      }
      // A world=1 .afd holds every item, so it seeds a two-rank run the way a whole-model .mub does:
      // each rank takes what it now owns and reports the rest as foreign.
      if(dp && !file_exists(ap) && file_exists(cp + ".afd")){
        if(L0) printf("[resume] %s has no per-rank .afd — seeding both ranks from %s\n",
                      cp.c_str(), (cp + ".afd").c_str());
        ap = cp + ".afd";
      }
      if(!file_exists(ap)){ if(L0) printf("[resume] no %s — Adafactor's factors start fresh\n",ap.c_str()); }
      else if(!af.load_state(ap.c_str())){
        fprintf(stderr,"[opt] %s is not usable here (wrong names/sizes/rank)\n",ap.c_str()); return 2;
      } else if(af.state_step != step0){
        fprintf(stderr,"[opt] %s is from step %ld but %s is from step %ld — inconsistent pair (killed "
                       "mid-save). Resume from ckpt_prev.pt or start fresh.\n",
                ap.c_str(), af.state_step, cp.c_str(), step0);
        return 2;
      }
    }
  }

  Dataset ds; ds.vocab=c.vocab_size;
  // Each rank must see different windows or the second GPU halves throughput without adding data.
  // dpcheck=1 deliberately gives both ranks the SAME seed: then the cross-rank mean is the same
  // gradient a single rank would have produced, which is what makes the dump comparable.
  uint64_t ds_seed = (uint64_t)c.seed + (o.dpcheck || !dp ? 0 : 1000u*(uint64_t)rank);
  if(!o.data.empty()) ds.open(o.data,ds_seed,o.data_warm, vm.used? &vm : nullptr);
  else { ds.rng.seed(ds_seed); ds.synthetic=true; }
  // A map in use makes the corpus part of the run's identity, so the fallback Dataset::open documents
  // — "synthetic tokens instead" — is not a state worth entering: it would keep the shape and print a
  // curve from numbers nobody sampled. (The id-range refusal itself cannot fire under a map: `fwd` is
  // range-checked over all 65536 entries at load, which is the stronger statement.)
  if(vm.used && !o.data.empty() && ds.synthetic){
    fprintf(stderr,"[data] FATAL: %s is not usable as a corpus and this run is trained through the map"
                   " %s — a synthetic stream renumbered by a real map measures nothing.\n",
            o.data.c_str(), vm.path.c_str());
    return 2;
  }
  if(ds.synthetic && L0) printf("[data] synthetic tokens (no corpus) — plumbing/latency only\n");
  if(!ds.synthetic && o.data_warm && L0)
    // MB/s, not GB/s: the number that made this knob is the mount reading 277 MB at 2 MB/s, and
    // "%.1f GB/s" rendered that as 0.0.
    printf("[data] warm=%d over %.1f MB in %.2f s (%.1f MB/s)%s\n", o.data_warm,
           ds.ntok*2.0/1048576.0, ds.warm_s, ds.ntok*2.0/1048576.0/(ds.warm_s>1e-9?ds.warm_s:1e-9),
           o.data_warm==2 ? " — corpus now in RAM, the mapping is gone"
                          : " — every page touched once, sequentially");

  int B=c.micro_bsz, T=c.ctx_len, V=c.vocab_size, C=c.n_embd;
  int64_t toks_per_step=(int64_t)B*T;
  // A resumed process re-seeds the sampler from `seed`, so it would replay the exact window sequence
  // of the segment it continues and burn its token budget on data it already saw. Each step draws
  // `accum` sample() calls, so the state the old process was in is reproduced by walking that many
  // calls forward. Fresh runs have step0=0 and are untouched -- every recorded baseline still holds.
  // Where the sampler stands is a STATE, not a distance. The distance form -- replaying
  // step0*accum sample() calls -- is exact but costs B draws per call in the host, so a resume of
  // the deployed epoch at ctx_len=10240 walks ~5,3 tỷ draws before printing step 1 (PLAN.md §C3).
  // A checkpoint therefore carries `<ckpt>.dsam` (per rank under world=2, like .swod/.mub/.vmap);
  // replay stays as the fallback for checkpoints written before it existed.
  auto dsam_of = [&](const std::string& cp){
    return cp + (dp ? ".dsam.r"+std::to_string(rank) : ".dsam"); };
  if(step0){
    std::string dsp = dsam_of(o.resume);
    std::string derr;
    if(file_exists(dsp)){
      if(!ds.load_state(dsp.c_str(), o.world, rank, (uint64_t)c.seed, derr)){
        fprintf(stderr,"[data] %s is not usable here: %s. A sampler stream belonging to another"
                       " seed, corpus length, vocab or rank would resume reading windows this run"
                       " never saw -- the loss curve cannot show that, so it is fatal.\n",
                 dsp.c_str(), derr.c_str());
        return 2;
      }
      if(L0) printf("[data] sampler position restored from %s (%'lld sample() calls, resume at"
                    " step %ld) -- no replay\n", dsp.c_str(), (long long)ds.calls, step0);
    } else {
      ds.advance((int64_t)step0*o.accum, B, T);
      if(L0) printf("[data] sampler walked %'lld windows forward (resume at step %ld) -- no %s,"
                    " so the stream is REPLAYED (%lld host draws); saves from now on carry the"
                    " state and this is paid once\n", (long long)(step0*o.accum), step0,
                    dsp.c_str(), (long long)(step0*o.accum*(int64_t)B));
    }
  }
  // bench: `steps` are the TIMED ones, and they are preceded by an unclocked warm-up. Step 1 is
  // not a measurement — it carries cuBLAS handle init, arena first-touch and the page faults of
  // every buffer, which on this card is 10-20 % of a step.
  const int bwarm = o.bench? o.bench_warm : 0;
  if(o.bench){ o.steps = (o.steps>0? o.steps : 20) + bwarm; }
  else if(o.steps<=0) o.steps = o.smoke?30:100;

  // muoncheck=<step>: at that step, dump each matrix's raw grad, its pre-step momentum buffer and
  // the engine's own Newton-Schulz result, for tests/muon_check.py to diff against the reference
  // formula. Step 2 rather than 1 is what makes the dump interesting: the [4D,D] ffn.key matrix
  // only gets a nonzero gradient once the zero-init ffn.value has moved.
  const std::string outdir = o.out_dir;      // created before the fork, so every writer below has a home
  const bool mu_rec = o.muoncheck > 0 && o.use_muon;
  if(mu_rec) o.steps = std::max(o.steps, o.muoncheck);   // never dump a step that never runs
  // One log, one set of checkpoints: rank 0 owns both. Rank 1's only outputs are its Adam shard and
  // a heartbeat line, because two processes appending to one csv would interleave mid-row.
  // The header belongs to the FILE, not to the run: a session resuming into a FRESH out_dir has
  // step0>0, and keying the header to step0 wrote it a headerless train_log.csv -- which every reader
  // that asks for the `lr` or `loss` column by name then reads as one data row. Found by
  // tests/lr_schedule.py, whose resume arm parses that csv.
  FILE* csv = L0 ? fopen((o.out_dir+"/train_log.csv").c_str(), step0? "a":"w") : nullptr;
  if(csv){
    fseek(csv, 0, SEEK_END);          // in append mode the position is otherwise unspecified
    if(ftell(csv) == 0) fprintf(csv,"step,loss,lr,kt_s,tokens,vram_gb,elapsed_min\n");
  }

  int64_t world_n = dp ? ddp::world() : 1;
  if(L0) printf("[train] bsz=%d ctx=%d accum=%d steps=%d  tok/step=%lld%s\n",B,T,o.accum,o.steps,
                (long long)(toks_per_step*o.accum*world_n),
                dp? "  (world=2: 2 ranks x per-rank batch)": "");
  const long long tok_step_global = toks_per_step*o.accum*world_n;
  // lr_at() is keyed to tokens on BOTH sides, and 2.1 keys it to the GLOBAL batch -- ctx*micro*world*
  // accum (sow_math_train_fp32.py:6115). This call site passed the MICRO-BATCH tokens while tokens_seen
  // grew by the global count, so every schedule burned its warmup accum*world times too fast: the
  // deployed 267 steps became 44 on world=2 accum=3, and 89 on the one-card epoch run. One factor,
  // both sides, global everywhere.
  // The cosine needs the same reconciliation at its OTHER end. exit_tokens is a finish line, and a run
  // that never reaches it cuts its own anneal short IN SILENCE: the Muon+DP quality run stopped at lr
  // 1,42e-04 = 2,36x lr_final after 108.134.400 of the 144.953.856 it was handed
  // (runs/kaggle-muon-qual-t4.log) -- and the two questions it missed are precisely the two a complete
  // anneal is known to fix: 2.1 lost '-861 + 421' -> '-450' and '-73 + 920' -> '857' mid-training
  // (103/118) and got both back as its cosine ran out (117/118, then 118/118).
  // It is WARNED about, never clamped: an endpoint beyond this process is legitimate in exactly one
  // case, a session of a multi-session plan, and clamping would silently cut THAT plan's cosine at the
  // first session -- which is how the split-vs-direct parity arms in tests/ would start disagreeing.
  if(!o.bench && L0){
    const long long own = tokens_seen + (long long)o.steps * tok_step_global;
    const long long wt = (long long)c.warmup_steps * tok_step_global;
    const double lr_end = lr_at(c, own, tok_step_global);
    if(c.exit_tokens <= 0)
      printf("[lr] exit_tokens=0: no cosine -- lr holds at lr_init=%.3e after a warmup of %d steps x "
             "%'lld tokens. Set exit_tokens to the tokens the PLAN consumes to anneal.\n",
             (double)c.lr_init, c.warmup_steps, tok_step_global);
    else if(c.exit_tokens <= wt)
      // lr_at() clamps prog at 0, so a horizon this early means the cosine NEVER starts: the run trains
      // on a bare ramp and prints lr values that look annealed-but-aren't. The dp1 recipe in README
      // (`exit_tokens=819200`, 267-step warmup) is exactly this shape.
      printf("[lr] !! exit_tokens=%'lld sits at or before the end of the warmup (%'lld tokens = %d "
             "steps x %'lld): prog stays 0, so this schedule anneals nothing -- lr is the ramp alone. "
             "Pass exit_tokens beyond the plan's travel, or warmup_steps=0 if a bare ramp is what you "
             "want.\n",
             (long long)c.exit_tokens, wt, c.warmup_steps, tok_step_global);
    else if(own <= wt)
      // The 40-step comparison legs live here: a prefix of someone else's plan, still climbing its
      // ramp. Saying so is the point -- their printed lr (~1,3e-04 at step 10) is NOT lr_init, and a
      // leg that reads that column as "the deployed lr" reads the wrong number.
      printf("[lr] prefix: this process ends inside its warmup (step %lld of %'lld tokens, warmup is "
             "%'lld), lr=%.3e of lr_init=%.3e. A cosine cannot be judged here.\n",
             (long long)o.steps, own, wt, lr_end, (double)c.lr_init);
    else if(lr_end > (double)c.lr_final*1.05)
      printf("[lr] !! this process ends at %.0f%% of its cosine: exit_tokens=%'ld but %'lld tokens is "
             "all it consumes (resumed at %'ld + %lld x %'lld), so lr stops at %.3e = %.2fx "
             "lr_final=%.3e. If this run is the whole plan, pass exit_tokens=%'lld; if it is a session "
             "of a longer plan, this is correct.\n",
             100.0*(own-wt)/std::max(1LL, (long long)c.exit_tokens-wt),
             c.exit_tokens, own, step0, (long long)o.steps, tok_step_global,
             lr_end, lr_end/(double)c.lr_final, (double)c.lr_final, own);
    else
      printf("[lr] cosine completes here: %'lld tokens, lr %.3e -> %.3e at the last step\n",
             own, (double)c.lr_init, lr_end);
  }
  auto t0=std::chrono::steady_clock::now();
  auto tprev=t0;
  auto tph=t0;                    // phase window: ms/step is averaged over the same steps as phases
  auto tb0=t0;                    // bench: start of the timed window (set when the warm-up ends)
  PhaseClock ph; ph.on = o.phases!=0;      // event pairs are created on first use, per bracketing
  // ms_step is the window's own wall clock, not the last step's: comparing a per-step average to a
  // single step's time is how a 10-step window would look 10x off.
  auto dump_phases=[&](const char* tag, double ms_step){
    if(!ph.on || ph.steps<=0) return;
    const double n=(double)ph.steps;
    double sum=0; char buf[640]; int k=0;
    for(int i=0;i<PhaseClock::NPH;i++){
      if(ph.host[i]<=0 && ph.gpu[i]<=0) continue;
      sum += ph.host[i];
      k += snprintf(buf+k,sizeof(buf)-k,"  %s %.1f/%.1f",PhaseClock::nm(i),ph.host[i]/n,ph.gpu[i]/n);
    }
    printf("[phase%s] %ld steps  host/gpu ms per step |%s\n", tag, ph.steps, buf);
    double exch = (ph.host[PhaseClock::REDUCE]+ph.host[PhaseClock::GATHER]+ph.host[PhaseClock::NORM])/n;
    const double hps = sum/n;                   // per-step host total (the ratio below is meaningless
                                                // against the raw window sum)
    printf("[phase%s]   %.1f of %.1f ms/step accounted = %.0f%%, %.1f ms unaccounted per step\n",
           tag, hps, ms_step, 100.0*hps/(ms_step>1e-9?ms_step:1e-9), ms_step - hps);
    if(dp) printf("[phase%s]   barrier %.1f ms/step over %ld waits = %.1f%% of the step, %.1f%% of "
                  "the exchange+norm host time (%.1f ms)\n", tag, ddp::barrier_ms()/n,
                  (long)(ddp::barrier_calls()/n+0.5), 100.0*(ddp::barrier_ms()/n)/ms_step,
                  100.0*ddp::barrier_ms()/n/(exch>1e-9?exch:1e-9), exch);
    // The pipeline replaces barriers with counter waits, so a run that hid everything it could shows
    // BARRIER ~0 and WAIT > 0 -- the two lines together are the honest reading of "overlap happened".
    if(dp && ddp::pipelined())
      printf("[phase%s]   counter wait %.1f ms/step over %ld waits, ring=%lld: %ld of %ld gradient "
             "window(s) per step left on a release point (the copy ran beside backward), the rest "
             "waited for reduce_grads()\n", tag, ddp::wait_ms()/n,
              (long)(ddp::wait_calls()/n+0.5), (long long)ddp::ring_positions(),
              (long)(ddp::sends_early()/n+0.5), (long)(ddp::sends_total()/n+0.5));
    ph.reset(); if(dp) ddp::barrier_reset();
    tph = std::chrono::steady_clock::now();
  };
  float ema=0.f; int64_t tok_this=0;
  // The loss of a step SUMS on device. It used to be copied to the host inside the accum loop --
  // a blocking D2H is a full pipeline drain, so a step paid that drain `accum` times for a number
  // only the log line reads. README §C named this ("bỏ lần readback loss mỗi step") and left it
  // undone because it also changes the [step] line's timing; it does not change its VALUE: the
  // host total below is the same fp32 additions, in the same order, just performed by the device.
  // `wrap` keeps this tensor out of the arena, so free_step() cannot collect it between steps.
  float* lsum_d = nullptr; SOW_CUDA(cudaMalloc(&lsum_d, sizeof(float)));
  Tensor* lacc = Tensor::wrap({1}, lsum_d);
  for(int s=1; s<=o.steps; ++s){
    double lr = lr_at(c, tokens_seen, tok_step_global);
    // A streamed slice is updated INSIDE the backward below, which runs before gsq() and apply() ever
    // see this step's lr — so the schedule is handed to the optimizer here rather than at apply().
    if(c.grad_stream) opt.stream_begin(lr);
    ph.begin(PhaseClock::ZG);
    opt.zero_grad(); if(o.use_muon) mu.zero_grad(); if(o.use_adaf) af.zero_grad();
    arena_reset_peak();          // peak now measures one micro-batch graph, not the static model
    ph.end(PhaseClock::ZG);
    tok_this=0;
    std::vector<float> h_host; std::vector<int64_t> dx, dy; float loss0=0.f;
    for(int a=0;a<o.accum;a++){
      ph.begin(PhaseClock::DATA);
      std::vector<int64_t> x,y; ds.sample(B,T,x,y);
      Tensor* xe = tview(embed(m.emb, x.data(), (int64_t)B*T), {B,T,C});
      ph.end(PhaseClock::DATA);
      ph.begin(PhaseClock::FWD);
      Tensor* h  = m.forward(xe,B,T);                       // [B*T, C]
      Tensor* loss = ce_l2wrap(h, m.head, y.data(), (int64_t)B*T, V, c.ce_chunk);
      if(a==0) lacc->fill(0.f);
      kern::add(1.f, loss, lacc, lacc);        // step sum stays on device: no drain per micro-batch
      ph.end(PhaseClock::FWD);
      tok_this+=toks_per_step;
      // The two DIAGNOSTIC arms genuinely need this micro-batch's value on the host (dump replays
      // it into parity_loss.txt, diag prints it per micro-batch). They are not the training path,
      // so only they pay the readback -- a `diag`/`dump` run is therefore a hair slower than the
      // same command without them, and that difference is the instrument, not the run.
      float lv=0.f;
      if((o.dump && s==1 && a==0) || (o.diag && s==1))
        cudaMemcpy(&lv, loss->d, 4, cudaMemcpyDeviceToHost);
      if(o.dump && s==1 && a==0){
        dx=x; dy=y; loss0=lv; h_host.resize((size_t)B*T*C); h->to_host(h_host.data());
      }
      if(o.accum>1) loss = scale(loss, 1.0f/(float)o.accum);  // mean over micro-batches
      ph.begin(PhaseClock::BWD);
      // The release hook may only fire on the micro-batch that CLOSES the sums: a leaf grad is added
      // to once per micro-batch, so shipping block 11's gradients after micro-batch 0 would exchange
      // a partial sum and the mean would be wrong by whatever the later ones contribute.
      bool rel_pipeline = dp && ddp::pipelined() && a == o.accum-1;
      if(c.grad_ckpt) m.backward_ckpt(loss, rel_pipeline); else backward(loss);
      if(o.diag && s==1 && L0){ ddp::sync_copies();   // the adds may still be on the copy stream
        double q=0; int nn=0; std::vector<std::string> badn, clean;
        for(auto&pr:m.params) if(pr.t->grad){ double d=kern::dot(pr.t->grad,pr.t->grad);
          if(!std::isfinite(d)){ nn++; if((int)badn.size()<200) badn.push_back(pr.name); }
          else { q+=d; if((int)clean.size()<40) clean.push_back(pr.name); } }
        printf("   [mb %d] loss=%.5f gnorm=%.4e nan=%d/%zu\n",a,lv,(double)std::sqrt(q),nn,m.params.size());
        if(!badn.empty()){ printf("     nan first: %s %s %s\n",badn[0].c_str(),badn.size()>1?badn[1].c_str():"",badn.size()>2?badn[2].c_str():"");
          printf("     nan  last3: %s %s %s\n",badn.back().c_str(),badn[badn.size()-2].c_str(),badn[badn.size()-3].c_str()); }
        printf("     clean(%zu): ",clean.size()); for(auto&s:clean) printf("%s ",s.c_str()); printf("\n"); }
      free_step();
      ph.end(PhaseClock::BWD);
    }
    // The step's ONE readback, taken where the old per-micro-batch ones used to sit: host time spent
    // waiting for forward work belongs to `fwd` in BOTH columns, so the phase table stays readable
    // across the change, and `mean = lsum/accum` below is the same number [step] always printed.
    ph.begin(PhaseClock::FWD);
    float lsum; cudaMemcpy(&lsum, lsum_d, 4, cudaMemcpyDeviceToHost);
    ph.end(PhaseClock::FWD);
    // Cross-rank mean of every gradient, and this rank's half becomes the only half it will step on.
    ph.begin(PhaseClock::REDUCE);
    if(dp) ddp::reduce_grads();
    ph.end(PhaseClock::REDUCE);
    if(o.dpcheck && s==1){
      std::string p = outdir + "/dp_g_r" + std::to_string(rank) + ".bin";
      int miss = 0;
      int64_t n = dump_dp_slice(p.c_str(), m, opt, true, &miss, o.use_muon? &mu : nullptr, o.use_adaf? &af : nullptr);
      printf("[dpcheck] rank %d wrote %s: %lld grad elements (own range %lld), %d without a grad\n",
             rank, p.c_str(), (long long)n, (long long)(dp? ddp::owned_elems() : m.num_params()), miss);
    }
    if(o.dump && s==1 && L0){
      save_checkpoint(m,(outdir+"/parity_ckpt.pt").c_str(),0,0);
      FILE* f;
      f=fopen((outdir+"/parity_x.bin").c_str(),"wb"); fwrite(dx.data(),8,dx.size(),f); fclose(f);
      f=fopen((outdir+"/parity_y.bin").c_str(),"wb"); fwrite(dy.data(),8,dy.size(),f); fclose(f);
      f=fopen((outdir+"/parity_hidden.bin").c_str(),"wb"); fwrite(h_host.data(),4,h_host.size(),f); fclose(f);
      f=fopen((outdir+"/parity_loss.txt").c_str(),"w"); fprintf(f,"%.8f %d %d %d\n",loss0,B,T,C); fclose(f);
      f=fopen((outdir+"/parity_grads.txt").c_str(),"w");
      for(auto& pr : m.params){ float g = pr.t->grad? std::sqrt(std::max(0.f,kern::dot(pr.t->grad,pr.t->grad))) : 0.f;
        fprintf(f,"%s %.8e\n",pr.name.c_str(),g); }
      fclose(f);
      printf("[dump] wrote %s/parity_* (loss %.6f)\n",outdir.c_str(),loss0);
      break;
    }
    if(o.diag && s<=o.diag && L0){
      std::vector<std::pair<double,std::string>> gn;
      for(auto& pr : m.params) if(pr.t->grad)
        gn.push_back({std::sqrt(std::max(0.f,kern::dot(pr.t->grad,pr.t->grad))), pr.name});
      std::sort(gn.begin(),gn.end(),[](auto&a,auto&b){return a.first>b.first;});
      printf("[diag s%d] top grad norms (of %zu params):\n",s,gn.size());
      for(size_t i=0;i<std::min<size_t>(14,gn.size());i++)
        printf("   %-26s %.4e\n",gn[i].second.c_str(),gn[i].first);
    }
    // One global norm over EVERY parameter — Muon's matrices included — then the clip scale, then
    // each optimiser steps what it owns. Computing the norm here rather than inside the optimiser is
    // what keeps an AdamW-vs-Muon A/B a comparison of updates, not of two different clip thresholds.
    if(mu_rec && s == o.muoncheck) mu.record_prefix = outdir + "/muon" + (dp? "_r"+std::to_string(rank) : "");
    ph.begin(PhaseClock::NORM);
    float hs = opt.gsq();
    if(o.use_muon) hs += mu.gsq();
    // Under opt=adafactor AdamW's number is zero by construction and this is the only term, so the
    // global threshold stays the same quantity the muon arm is clipped against.
    if(o.use_adaf) hs += af.gsq();
    // Unconditional under DP: a NaN norm that makes rank 0 skip its step while rank 1 skips its
    // share_norm() deadlocks on the next barrier, with nothing in the log to explain it.
    if(dp) hs = ddp::share_norm(hs);
    float gnorm = std::sqrt(hs);
    ph.end(PhaseClock::NORM);
    ph.begin(PhaseClock::APPLY);
    if(std::isfinite(gnorm)){                       // caller skips this step
      float gscale = (c.grad_clip>0.f && gnorm>c.grad_clip)? (c.grad_clip/gnorm) : 1.f;
      opt.apply((float)lr, gscale);
      if(o.use_muon) mu.apply((float)lr, gscale);
      if(o.use_adaf) af.apply((float)lr, gscale);
    }
    ph.end(PhaseClock::APPLY);
    if(mu_rec && s >= o.muoncheck){
      if(L0) printf("[muoncheck] step %d: %s/muon%s_{hdr.txt,idx.txt,g.bin,b.bin,w.bin} "
                    "(%zu matrices; under world=2 each rank dumps only the ones it runs)\n",
                    s, outdir.c_str(), dp? ("_r"+std::to_string(rank)).c_str() : "", mu.items.size());
      break;
    }
    ph.begin(PhaseClock::GATHER);
    if(dp) ddp::gather_weights();      // both ranks hold the same master weights again
    ph.end(PhaseClock::GATHER);
    ph.collect();                      // one sync per step: the GPU tail is charged to this step
    tokens_seen += tok_this * world_n;
    float mean=lsum/(float)o.accum; ema = ema? 0.9f*ema+0.1f*mean : mean;

    if(o.bench){
      auto t1=std::chrono::steady_clock::now();
      if(s==bwarm){ tb0=t1; ph.reset(); if(dp) ddp::barrier_reset(); tph=t1; continue; }
      // clock starts on the step after the warm-up
      if(s<o.steps) continue;                        // ... and the timed window keeps running
      const int timed=o.steps-bwarm;
      double sec=std::chrono::duration<double>(t1-tb0).count();
      double kt=(double)timed*toks_per_step*o.accum*world_n/ (sec*1000.0);
      size_t free_b,tot_b; cudaMemGetInfo(&free_b,&tot_b);
      printf("[bench] %d warm + %d timed  %.3f s  %.2f kt/s  %.1f ms/step  loss~%.3f  "
             "vram %.2f GB  gnorm %.3f  graph %.2f GB (peak %.2f)  buf %llu hit %llu%s\n",
             bwarm,timed,sec,kt,sec*1000.0/timed,ema,gb_from_bytes(tot_b-free_b),gnorm,
             (double)arena_live()/1073741824.0,(double)arena_peak()/1073741824.0,
             (unsigned long long)arena_allocs(),(unsigned long long)arena_cache_hits(),
             dp? ("," + std::to_string((long long)(ddp::last_exchange_ms())) + "+"
                 + std::to_string((long long)(ddp::gather_ms())) + " ms/step exchange reduce+gather (world=2)").c_str() : "");
      dump_phases(rank? " r1":"", sec*1000.0/timed);
      break;
    }
    if(s%o.log_every==0 && L0){
      auto t1=std::chrono::steady_clock::now();
      double sec=std::chrono::duration<double>(t1-tprev).count();
      double kt=(double)(tok_this*world_n)/(sec>0?sec:1)/1000.0;   // kt/s = thousand tokens per second, as in 2.1
      size_t free_b,tot_b; cudaMemGetInfo(&free_b,&tot_b);
      double elapsed=std::chrono::duration<double>(t1-t0).count();
      if(csv){
        fprintf(csv,"%d,%.6f,%.3e,%.3f,%ld,%.3f,%.3f\n",
                (int)(step0+s),mean,lr,kt,(long)tokens_seen,gb_from_bytes(tot_b-free_b),elapsed/60.0);
        fflush(csv);
      }
      printf("[step %6d] loss=%.4f (ema %.4f)  lr=%.2e  gnorm=%.3f  %.2f kt/s  vram %.2f GB  "
             "graph %.2f GB (peak %.2f)  buf %llu hit %llu%s\n",
             (int)(step0+s),mean,ema,lr,gnorm,kt,gb_from_bytes(tot_b-free_b),
             (double)arena_live()/1073741824.0,(double)arena_peak()/1073741824.0,
             (unsigned long long)arena_allocs(),(unsigned long long)arena_cache_hits(),
             dp? (std::string("  xchg ")+std::to_string((long long)ddp::last_exchange_ms())+"+"
                 +std::to_string((long long)ddp::gather_ms())+" ms reduce+gather").c_str() : "");
      dump_phases("", std::chrono::duration<double,std::milli>(t1-tph).count()
                    / (ph.steps>0?ph.steps:1));
    } else if(s%o.log_every==0){
      // rank 1's only line: proof it is alive and on the same step, without doubling the log.
      size_t fr=0,tot=0; cudaMemGetInfo(&fr,&tot);
      printf("        [r1] step %6d loss=%.4f  vram %.2f GB\n",
             (int)(step0+s),mean,gb_from_bytes(tot-fr));
      // Rank 1 keeps its own phase clock, and reading it SEPARATELY is the point: the spin
      // hypothesis predicts the two ranks disagree about where the step went. One shared line would
      // average that away, which is the exact number this instrument exists to look at.
      if(ph.on){
        auto t1r = std::chrono::steady_clock::now();
        dump_phases(" r1", std::chrono::duration<double,std::milli>(t1r-tph).count()
                      / (ph.steps>0?ph.steps:1));
      }
    }
    tprev=std::chrono::steady_clock::now();
    if(o.save_every && s%o.save_every==0){
      std::string cp=outdir+"/ckpt_last.pt";
      std::string prev=outdir+"/ckpt_prev.pt";
      std::string shard = cp + ".r" + std::to_string(rank) + ".swod";
      if(L0){
        rename(cp.c_str(),prev.c_str());        // keep the last good ckpt across a mid-write kill
        // opt passes NO Adam section under item 3: AdamW::Takes::NONE leaves it with zero items, and a
        // count-0 section would make a resume print "optimizer state 0/0" over a run whose state is
        // really in the .afd beside it.
        save_checkpoint(m,cp.c_str(),step0+s,tokens_seen, o.use_adaf ? nullptr : &opt);
      }
      // Every rank writes its own shard file, so a save is one SOWC + world .swod side files.
      if(dp && !o.use_adaf) opt.save_shard(shard.c_str(), step0+s, tokens_seen);
      // Muon's buffer is per-parameter state as much as m,v is; it never goes inside the SOWC, whose
      // layout sowc2pt.py and 2.1's evaluator depend on. Under world=2 every rank owns a different
      // set of matrices, so every rank writes its own momentum file.
      if(o.use_muon) mu.save_state(mub_of(cp).c_str(), step0+s, tokens_seen);
      // Item 3's factors, in the same arrangement and for the same two reasons: rows+cols is optimizer
      // state, and the SOWC layout stays what every reader in the repo already parses.
      if(o.use_adaf) af.save_state(afd_of(cp).c_str(), step0+s, tokens_seen);
      // The map's identity goes out with every checkpoint, not just the last: ckpt_prev.pt is a valid
      // resume target and one record serves both, because the map a run trains through cannot change
      // mid-run (it is fixed before the fork). Rank 0 only — unlike the shards, this describes the
      // model, not the half of the state this rank owns.
      if(L0 && vm.used && !save_vocab_record(cp + ".vmap", vm))
        return 2;      // a resume guard that did not get written is a resume that goes unchecked
      // Every rank writes its own stream position, exactly like its .swod/.mub: the two ranks of one
      // step are at DIFFERENT positions (different seed), and one file would put both of them back
      // to the same windows. Not fatal on failure -- the resume falls back to replay, which is slow
      // but correct -- so this warns instead of returning 2.
      {
        std::string dsf = dsam_of(cp), dserr;
        if(!ds.save_state(dsf.c_str(), o.world, rank, (uint64_t)c.seed, dserr) && L0)
          printf("[data] !! sampler state not written to %s (%s) -- a resume of this checkpoint will"
                 " replay the stream instead of restoring it\n", dsf.c_str(), dserr.c_str());
      }
      if(L0) printf("[ckpt] saved %s%s%s%s%s%s\n",cp.c_str(),
                    (dp && !o.use_adaf)? (" + " + cp + ".r{0,1}.swod").c_str() : "",
                    o.use_muon? (" + " + cp + (dp? ".mub.r{0,1}" : ".mub")).c_str() : "",
                    o.use_adaf? (" + " + cp + (dp? ".afd.r{0,1}" : ".afd")).c_str() : "",
                    vm.used? (" + " + cp + ".vmap").c_str() : "",
                    (" + " + dsam_of(cp)).c_str());
    }
  }
  if(o.dpcheck){
    std::string p = outdir + "/dp_w_r" + std::to_string(rank) + ".bin";
    int64_t n = dump_dp_slice(p.c_str(), m, opt, false, nullptr, o.use_muon? &mu : nullptr, o.use_adaf? &af : nullptr);
    printf("[dpcheck] rank %d wrote %s: %lld weight elements\n", rank, p.c_str(), (long long)n);
  }
  if(L0){ std::string cp=outdir+"/sow-final.pt"; save_checkpoint(m,cp.c_str(),step0+o.steps,tokens_seen);
    // The final artifact is the one that leaves for the evaluator, and 2.1's resolve_vocab_map looks
    // for a map NEXT TO the weights: the record is where it learns which file to bring.
    if(vm.used) save_vocab_record(cp + ".vmap", vm);
    // ... and it is also a legitimate resume target, so it carries the sampler position too.
    { std::string dsf = dsam_of(cp), dserr;
      if(!ds.save_state(dsf.c_str(), o.world, rank, (uint64_t)c.seed, dserr))
        printf("[data] !! sampler state not written to %s (%s)\n", dsf.c_str(), dserr.c_str()); }
    printf("[ckpt] saved %s%s + %s\n",cp.c_str(), vm.used? (" + " + cp + ".vmap").c_str() : "",
           dsam_of(cp).c_str()); }
  cudaFree(lsum_d); delete lacc;          // the step-sum buffer lives outside the arena
  if(csv) fclose(csv); ds.close();
  if(dp){
    // detach releases the region and the goodbye flag; the atexit hook registered next to the fork
    // reaps rank 1 on every exit path, not just this one.
    ddp::detach();
  }
  return 0;
}
