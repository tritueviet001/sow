// sow-math 2.2 — Adafactor with factored second moments (PLAN 12.2 P3 item 3).
//
// WHY IT EXISTS. Muon keeps one fp32 momentum per parameter (4 B) and AdamW keeps two (8 B). At 13B
// that is 24,7 GiB/rank even after ZeRO-1 shards it over both cards, and no rung of PLAN 12.1 has room
// for it. Adafactor keeps an ESTIMATE of the second moment instead of the moment: one row vector and
// one column vector per matrix, so a [C,C] matrix at C=4736 costs 8/C = 0,0017 B/param rather than 4 or
// 8. There is no first moment — any beta1 would reintroduce the full-size buffer and undo the item
// (2.0/sow-math-c says the same at include/sow.h:64-65).
//
// WHAT IT COSTS. These tensors are 96,9 % of the parameters at 13B (§D1), so this is not a lever that
// leaves the trajectory alone: it changes the update every matrix receives. That is what gate G3
// (A/B, 500 questions, 12.5) is for, and why the arms differ in ONE thing — see the lr/wd mapping below.
//
// THE RULE, as the paper writes it (Shazeem 2018, arXiv:1804.04235) and as T5's adafactor_optimizer
// defaults it (decay_rate 0.8, clipping_threshold 1.0, epsilon1 1e-30, epsilon2 1e-3):
//
//   rho_t = max(rho_inf, 1 - t^-beta2)                             beta2 = 0,8, rho_inf = 0,98
//   nu_r[i] = rho_t*nu_r[i] + (1-rho_t)*(mean_j g^2 + eps2)        per row,  a MEAN over columns
//   nu_c[j] = rho_t*nu_c[j] + (1-rho_t)*(sum_i g^2 + rows*eps2)    per column, a SUM over rows
//   a[i] = sqrt(sum_k nu_r[k] / (nu_r[i] + eps1))     b[j] = 1/sqrt(nu_c[j] + eps1)
//   u    = g * a * b            <- estimates g / sqrt(E[g^2]) elementwise; no bias correction, because
//                                  sum_k nu_r[k]/nu_r[i] IS the normalisation (adafactor.cu:17-19 has
//                                  this part right, and it is the only part 2.0 got right)
//   inv_clip = 1 / max(1, RMS(u)/clip)                            clip = 1,0;  clip=0 skips the RMS pass
//   w    = w*(1 - lr*wd) - lr*inv_clip*u        decoupled decay in the engine's own form (adamw.cu:36)
//
// NOT as 2.0/sow-math-c wrote it. There the blend is `sq = (1-b2t)*sq + b2t*new` with
// b2t = 1 - t^(-0.8) (adafactor.cu:200,65,70), which retains with t^-0.8 and weights the NEW sample by
// 1-t^-0.8: the two roles are swapped relative to the paper. At step 1 that makes b2t == 0, so both
// factors stay exactly zero, a[i] == 0 and the first step of every run is a no-op; as t grows the
// estimate stops remembering anything at all and becomes a per-step RMS normaliser. E6
// (2.0/EXPERIMENTS.md:124-133 — loss 11.19 -> 9.80 -> 12.70 -> 14.11 at 1.32B) is what the swapped form
// trains, so this file does not port it. eps2 is the floor that keeps the factors from freezing at zero
// once rho_t -> 1; 2.0 has one eps = 1e-30 and only ADDs it, which is why a zero row can also produce a
// ~1e-33 row scale there.
//
// NO RELATIVE STEP SIZE (T5's multiply_by_parameter_scale, the paper's min(eps1,|t|^-0.35)*alpha). The
// lr every matrix gets is the engine's scheduled lr times the SAME (lr_scale, wd) the tensor has in
// AdamW's groups (model.cu:466-477), so `adamw+int8+SR` and `adafactor+int8+SR` in G3 differ in the
// moment estimate and in nothing else — including weight decay, which 2.0's sow_adaf_init applied to
// every matrix alike (adafactor.cu:179) whether or not the recipe decays it.
//
// OWNERSHIP under world=2. A factored item is a whole-tensor quantity: `a` needs sum_k nu_r[k] over the
// whole matrix and `nu_c` needs every row, so a matrix cut between two ranks has no correct update —
// the same rule Muon enforces (muon.cu:121), and for the same reason: half a normalised matrix looks
// like a plausible update and trains like noise. ddp snaps its cut to a boundary for exactly these
// tensors (ddp.h:112-119). Non-factored items (vectors, and any matrix under min_factor_dim) are
// elementwise, so they shard flat like AdamW's m/v and keep the 8 B -> 4 B/param of one full-size moment.
//
// grad_stream (item 2b) is refused for this optimizer: the col factor is a cross-row sum, so a slice
// cannot finish an update inside backward the way AdamW's elementwise one can. That is 2b-ii's problem.
#ifndef SOW_ADAFACTOR_H
#define SOW_ADAFACTOR_H
#include "core.h"
#include "model.h"
#include <string>
#include <vector>

namespace sow {

// Both dims have to be worth factoring: under this, the two vectors hold MORE than the full m*n did, and
// the reference (T5's min_dim_size_to_factor) keeps m*n there. One constant for the engine, for
// src/train.cu's adafactor_state_bytes() and for scripts/memmodel.py's adafactor_bytes() — three places
// that price the same rule, and tests/plan_peak.py [mirror] is what notices if they drift apart.
constexpr int64_t ADAF_MIN_FACTOR_DIM = 128;
bool adaf_factored(const Tensor* p);

class Adafactor {
 public:
  float beta2 = 0.8f, rho_inf = 0.98f;      // rho_t = max(rho_inf, 1 - t^-beta2)
  float eps1  = 1e-30f, eps2 = 1e-3f;       // denominator floor / floor added to g^2 inside the moment
  float clip  = 1.0f;                       // update-RMS clip; 0 = never clip and skip the pass
  // The engine's schedule is the only lr here: `lr_scale` maps a tensor's group, not a global constant,
  // so matrices step at base_lr exactly as they did under AdamW (Muon's 30x is a different rule).
  float lr_scale = 1.f;

  struct Item {
    Tensor* p = nullptr;
    // Factored: nu_r is [rows] and nu_c is [cols]. Non-factored: nu_r is the full-size second moment of
    // the slice this rank owns and nu_c is null — one field pair, because the shapes carry the rule.
    Tensor* nu_r = nullptr; Tensor* nu_c = nullptr;
    std::string name;
    int64_t rows = 0, cols = 0;
    bool factored = true;
    // Whole-tensor ownership for factored items (the peer steps it, or nobody does); the flat
    // [off, off+len) intersection with the rank's ZeRO-1 range for the elementwise ones.
    bool mine = true;
    int64_t off = 0, len = 0;
    float lr_scale = 1.f, wd = 0.f;
    int64_t state_len = 0;                   // floats of state THIS rank allocated for this item
  };
  std::vector<Item> items;
  long t = 0;
  bool active = false;
  bool sharded = false;
  int64_t state_bytes = 0;                   // THIS rank's factored+elementwise moment bytes
  long owned_items = 0, factored_items = 0;  // items this rank steps, of them the (rows+cols) ones
  long state_step = -1, state_tokens = -1;   // the checkpoint step the loaded file was written at

  bool init(const Model& mdl, std::string& err);
  float gsq();                     // ||g||^2 over everything this rank steps (global clip needs it)
  void apply(float base_lr, float gscale);
  void zero_grad();

  // Side file, exactly like AdamW's .swod and Muon's .mub: the SOWC layout stays whole-model and
  // readable by sowc2pt.py and 2.1's evaluator, and the per-rank state goes beside it.
  bool save_state(const char* path, long step_no, long tokens) const;
  bool load_state(const char* path);

 private:
  // Scratch for ONE matrix at a time, raw cudaMalloc like muon.cu's sc_* and adamw.cu's fp32_master:
  // a working buffer, not a byte of the arena ledger the memory gates read. One matrix at a time is
  // possible because everything runs on one stream and the launches stay in order.
  // sc_scal: [0] = sum_k nu_r[k], [1] = the folded sum of u^2, [2] = inv_clip. On device on purpose —
  // inv_clip is a scalar the update kernel needs, and reading it back per matrix would put a sync in
  // front of every one of them (2.0's adafactor.cu:251 does exactly that).
  float *sc_rb = nullptr, *sc_part = nullptr, *sc_a = nullptr, *sc_b = nullptr;
  float *sc_w = nullptr, *sc_scal = nullptr, *sc_gn = nullptr;   // sc_gn: the ||g||^2 accumulator
  int64_t cap_rb = 0, cap_part = 0, cap_a = 0, cap_b = 0, cap_w = 0;
  void  grow(int64_t& cap, void*& p, int64_t n);
};

} // namespace sow
#endif
