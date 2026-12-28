// sow-math 2.2 — Muon: MomentUm Orthogonalized by Newton-Schulz.
//
// Port of the optimizer in https://github.com/BlinkDL/modded-nanogpt-rwkv (Keller Jordan's Muon,
// as used for its WKV-7 speedrun). Per matrix: sum-form SGD momentum, optional Nesterov, then the
// update is replaced by the nearest orthogonal matrix via a quintic Newton-Schulz iteration, then
// scaled by sqrt(max(1, rows/cols)) and applied as -lr * that.
//
// What it buys this engine:
//   * state is ONE buffer per parameter (4 B) instead of AdamW's two (8 B);
//   * the update magnitude is normalised away, so one lr works across matrices of different size.
// What it costs: ns_steps quintic iterations = 15 GEMMs per matrix per step (see README).
//
// Scope: a matrix is orthogonalised as ONE unit, so under `world=2` each matrix belongs to exactly
// one rank. That is what ddp's aligned cut guarantees; Muon only has to refuse a partial one.
#ifndef SOW_MUON_H
#define SOW_MUON_H
#include "core.h"
#include "model.h"
#include <string>
#include <vector>

namespace sow {

// The reference hands Muon the 2-D matrices and nothing else: embedding and lm_head go to Adam,
// every 1-D parameter goes to Adam, and so do the LoRA pairs (there they are all named *_w1/*_w2;
// here none of them carries a ".weight" suffix, which is what the test below keys on).
bool muon_takes(const std::string& name, const Tensor* p);

class Muon {
 public:
  // lr = scheduled base_lr * lr_scale. The reference runs muon_lr 0.02 next to adam_lr ~6e-4, so
  // 30 keeps that ratio while warmup+cosine stay a single schedule (as LambdaLR does there).
  float lr_scale = 30.f;
  float mom = 0.95f, mom_start = 0.85f;   int mom_warm = 500;   // (1-frac)*0.85 + frac*0.95
  int   ns_steps = 5;   float ns_eps = 1e-7f;
  float ns_a = 3.4445f, ns_b = -4.7750f, ns_c = 2.0315f;        // the quintic coefficients
  bool  nesterov = true;
  float wd = 0.f;       // reference Muon has none; muon_wd>0 restores decoupled decay

  struct Item { Tensor* p = nullptr; Tensor* buf = nullptr; std::string name;
                int64_t rows = 0, cols = 0; float ascale = 1.f;
                bool mine = true;   // false = the peer owns this matrix: no buffer, no NS, no step
  };
  std::vector<Item> items;
  long t = 0;
  bool active = false;
  int64_t state_elems = 0;                 // for the B/param accounting: MY buffers only
  long owned_mats = 0;                     // items with a buffer on this rank
  std::string record_prefix;      // when set: dump grad, pre-step buffer and the NS result (muoncheck)

  // Returns false if the ownership split cut a matrix in half -- which must not be papered over,
  // because a Newton-Schulz run on half a matrix produces a plausible-looking wrong update.
  bool init(const Model& mdl, std::string& err);
  float gsq();                             // ||g||^2 over MY parameters (global clip needs both)
  void apply(float base_lr, float gscale);
  void zero_grad();

  bool save_state(const char* path, long step_no, long tokens) const;
  bool load_state(const char* path);
  long state_step = -1, state_tokens = -1;

 private:
  // One matrix's worth of scratch, reused across items (single stream => in-order launches):
  // sc_u = momentum output, sc_w = the [min,max] working copy, sc_b/sc_a = the quintic terms,
  // sc_n = one ||u||^2 per matrix so nothing has to come back to the host.
  float *sc_u=nullptr, *sc_w=nullptr, *sc_b=nullptr, *sc_a=nullptr;
  float *sc_n=nullptr, *sc_clip=nullptr;
};

} // namespace sow
#endif
