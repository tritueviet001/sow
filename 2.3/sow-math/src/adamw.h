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
  // Stashed by stream_begin for the slices that backward produces before apply() ever runs. s_ready
  // is deliberately a flag rather than a guess: a streamed step without a stream_begin has no lr,
  // and silently using the previous step's would move the weights without any number showing it.
  float s_lr=0.f, s_bc1=1.f, s_bc2=1.f; bool s_ready=false;

  // Who steps the backbone matrices. This was a bool while there were two answers; opt=adafactor is a
  // third, and it is the one where AdamW owns NOTHING at all. That is not tidiness: item 3's memory
  // number is (rows+cols) over the WHOLE parameter vector, so leaving the 2,7 % of vectors and emb/head
  // on an 8 B/param Adam state would move the S3/S4 rungs of PLAN 12.1 and make [mirror] compare the
  // ladder against a different model than the run.
  enum class Takes { ALL, MATRICES_TO_MUON, NONE };
  void init(const Model& mdl, float b1_, float b2_, float eps_, Takes takes = Takes::ALL);
  // The step is split so the global gradient norm can cover every parameter, Muon's included:
  // clipping half the model and not the other half would make an AdamW-vs-Muon A/B meaningless.
  float gsq();                              // sum of squared grads over `items` (this rank's slices)
  void apply(float base_lr, float gscale);  // decoupled decay + Adam update, given the clip scale
  // zero all grads
  void zero_grad();

  // PLAN 12.2 P3 item 2b-i — grad stream. A slice of dW is produced during backward and consumed
  // there, so the update needs what apply() normally gets at the END of the step: the lr of this step
  // and the bias-correction factors of this step. stream_begin hands them over before the first
  // forward; the clip scale is not among them because train.cu refuses grad_clip>0 under the knob
  // (gscale is only knowable after a backward that streaming never completes — PLAN 12.2 item 2b,
  // condition 4). install_grad_stream registers this optimizer as the consumer of the slices.
  void stream_begin(double base_lr);
  void install_grad_stream(int64_t chunk_rows);
  void stream_apply(Tensor* W, const float* dW, int64_t row0, int64_t nrows);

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
