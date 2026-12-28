// sow-math 2.2 — AdamW (fp32 master), 3 lr/decay groups + global grad clipping.
#ifndef SOW_ADAMW_H
#define SOW_ADAMW_H
#include "core.h"
#include "model.h"
#include <vector>

namespace sow {
class AdamW {
 public:
  float b1=0.9f, b2=0.99f, eps=1e-18f;
  long t=0;
  // off/len describe the slice this rank owns inside p. With world=1 that is the whole tensor
  // (off=0, len=numel); under ZeRO-1 it is the intersection with the rank's flat range, and m/v
  // are allocated only for that slice — which is where the 8 B/param of Adam state becomes 4.
  struct Item { Tensor* p; Tensor* m=nullptr; Tensor* v=nullptr; float lr_scale=1.f; float wd=0.f;
                int64_t off=0, len=0; std::string name; };
  std::vector<Item> items;
  bool sharded = false;

  void init(const Model& mdl, float b1_, float b2_, float eps_, bool matrices_to_muon=false);
  // The step is split so the global gradient norm can cover every parameter, Muon's included:
  // clipping half the model and not the other half would make an AdamW-vs-Muon A/B meaningless.
  float gsq();                              // sum of squared grads over `items` (this rank's slices)
  void apply(float base_lr, float gscale);  // decoupled decay + Adam update, given the clip scale
  // zero all grads
  void zero_grad();

  int64_t owned_elems() const { int64_t s=0; for(auto&it:items) s+=it.len; return s; }
  // ZeRO-1: the Adam state of one rank is not a whole-model state, so it does not go into the
  // SOWC checkpoint (which stays byte-compatible for sowc2pt.py and 2.1's evaluator). It goes to
  // a per-rank side file that only the matching rank is allowed to read back.
  bool save_shard(const char* path, long step_no, long tokens) const;
  bool load_shard(const char* path);
  // The training step / token count the loaded shard was written at, so the driver can refuse a
  // shard that drifted from the weights it is paired with (a crash between the two writes).
  long shard_step = -1, shard_tokens = -1;
};
} // namespace sow
#endif
