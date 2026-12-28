// sow-math 2.2 — RWKV-7 + BitNet-b1.58 model (fp32-eager), init, forward, checkpoint.
//
// This is a faithful port of the *fp32 eager* arm of 2.1/sow-math — the exact path a
// Tesla T4 (sm_75, no bf16 tensor cores) runs, and the numeric reference the parity
// tests diff against. dtype branches in the Python all collapse here (P(x)==x).
#ifndef SOW_MODEL_H
#define SOW_MODEL_H
#include "core.h"
#include "ops.h"
#include <string>
#include <vector>

namespace sow {

class AdamW;   // defined in adamw.h; only needed by the checkpoint save/load below

struct Config {
  int n_layer   = 12;
  int n_embd    = 768;      // C
  int head_size = 64;       // N  (fixed; recurrence kernels are templated on it)
  int vocab_size= 65536;    // V
  int ctx_len   = 512;      // T per micro-batch (must be % chunk_len == 0)
  int chunk_len = 16;
  int ffn_ratio = 4;        // dim_ffn = ffn_ratio * C
  bool bitnet   = true;     // ternary the 6 backbone matrices/block
  bool grad_ckpt= false;    // recompute blocks in backward: activations go from O(L) to O(1)

  // optimizer (AdamW fp32) + schedule (token-based)
  float lr_init = 6e-4f, lr_final = 6e-5f;
  float beta1 = 0.9f, beta2 = 0.99f, adam_eps = 1e-18f;
  float weight_decay = 0.1f, grad_clip = 1.0f;
  int   warmup_steps = 267;
  long  exit_tokens  = 0;    // 0 => no cosine decay (constant lr after warmup)

  int   micro_bsz = 12;      // sequences per step (per GPU)
  int64_t ce_chunk= 2048;    // CE/L2Wrap row-chunk
  int   seed = 42;

  int n_head() const { return n_embd / head_size; }
  int dim_ffn() const { return ffn_ratio * n_embd; }
};

// One named trainable leaf.
struct Param { Tensor* t; std::string name; };

struct AttParams {
  Tensor *x_r,*x_w,*x_k,*x_v,*x_a,*x_g;
  Tensor *receptance,*key,*value,*output;      // ternary [C,C] (output zero-init)
  Tensor *w0,*w1,*w2;                          // time_decay LoRA
  Tensor *a0,*a1,*a2;                          // AA LoRA
  Tensor *v0,*v1,*v2;                          // MV (value-residual) LoRA
  Tensor *g1,*g2;                              // gate LoRA (no g0)
  Tensor *k_k,*k_a,*r_k;
  Tensor *lnx_w,*lnx_b;                        // GroupNorm(groups=n_head) affine
};
struct FfnParams { Tensor *x_k,*key,*value; };
struct BlockParams {
  AttParams att; FfnParams ffn;
  Tensor *ln0w,*ln0b;    // used only on layer 0
  Tensor *ln1w,*ln1b,*ln2w,*ln2b;
};

struct Model {
  Config cfg;
  std::vector<BlockParams> blocks;
  Tensor *emb=nullptr, *head=nullptr;
  Tensor *lnoutw=nullptr,*lnoutb=nullptr;
  std::vector<Param> params;            // all leaves (checkpoint + optimizer order)
  // params[] index ranges: [blk_lo[i], blk_hi[i]) is block i's leaves, so backward_ckpt can name a
  // block's tensors without parsing names or rescanning the list. Everything from the last block's
  // blk_hi up is the tail (emb, head, ln_out), which the loop names by hand.
  std::vector<int64_t> blk_lo, blk_hi;
  std::vector<Tensor*> block_params(int i) const;   // block i's leaves, in params order

  void build();                         // allocate + init every parameter
  // x:[B,T,C] -> h:[B*T,C] after ln_out. Caller does head + CE via ce_l2wrap.
  // With cfg.grad_ckpt the blocks keep only their boundaries; the caller must then finish
  // the step with backward_ckpt(loss) instead of backward(loss). `release` says this is the last
  // micro-batch of the step, so the gradients this loop finalises may be shipped to the peer now:
  // with accum>1 a leaf grad is still being summed in every earlier micro-batch, and releasing there
  // would exchange a partial sum. See ddp::grads_ready.
  Tensor* forward(Tensor* x, int B, int T);
  void backward_ckpt(Tensor* loss, bool release = false);   // head walk + per-block recompute+differentiate
  int64_t num_params() const;
  std::vector<Tensor*> group(int g) const;   // g: 0=1x-nodecay,1=2x(att.w0),2=decay

 private:
  // Boundary buffers are raw (leaf, not arena-owned) so a windowed teardown cannot reach them.
  Tensor* ckpt_boundary(const Tensor* src);
  void ckpt_release();
  std::vector<Tensor*> ck_b;            // ck_b[i] = output of block i
  Tensor *ck_v0=nullptr, *ck_x0=nullptr;  // block 0's value tap and the stack input
};

// Checkpoint: raw fp32 leaves ["SOWC"][ver][step][tokens][cfg8][count]{[name][shape][data]}
// plus an optional trailing optimizer section. It is appended *after* the weights, so a
// weights-only reader stops at `count` and never sees it. Saves are atomic (tmp + rename):
// a preemption mid-write must leave the previous checkpoint intact.
void save_checkpoint(const Model&, const char* path, long step, long tokens_seen, const AdamW* opt=nullptr);
bool load_checkpoint(Model&, const char* path, long* step_out, long* tokens_out, AdamW* opt=nullptr);

// LR schedule (token-based), mirroring lr_at() in 2.1. tokens_per_step is the GLOBAL count a step
// adds to tokens_seen (ctx*micro*accum*world), not the micro-batch — see src/model.cu.
double lr_at(const Config&, long tokens_seen, long tokens_per_step);

} // namespace sow
#endif
