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
  // PLAN 12.2 P3 item 1: keep those 6 matrices as int8 codes + one fp32 scale per row instead of an
  // fp32 master: 4 B/param -> 1. The ternary projection still happens at forward time on the decoded
  // master, so this costs precision (half an int8 step) and not arithmetic structure.
  bool int8_master=false;
  // Save an int8-master checkpoint dequantised back to fp32 (header stays ver 2), so sowc2pt.py and
  // 2.1's evaluator can still read a P3 run. Costs one matrix of staging RAM at save time only.
  bool ckpt_fp32=false;
  // PLAN 12.2 P3 item 2a: round-to-nearest in the optimizer's re-encode throws away any update smaller
  // than half a code, and the next step decodes the SAME master, so those matrices never train at all
  // ([shadow]: 12/16 with a real grid frozen at lr=6e-4). Dithering the rounding by a fixed per-element
  // offset makes the truncation error depend on the position rather than on the magnitude, so the
  // update accumulates. Costs no memory; it only moves the rounding.
  bool int8_sr   = true;
  // PLAN 12.2 P3 item 2b-i: rather than materialise the fp32 grad of every ternary matrix (4 B/param,
  // born on first touch in `accum_grad`, src/core.cu:333-335, and alive for the whole run), compute dW
  // one row-slice at a time and fold each slice straight into the int8 master, so the buffer is never
  // allocated. Default OFF, and it stays off in practice: `grad_clip` defaults to 1.0 below and the clip
  // scale only exists AFTER the backward that would have consumed it — see the four refusals in
  // src/train.cu. What ships here is the mechanism and the byte number, not a deploy configuration.
  bool grad_stream=false;
  // Rows per slice. This is the reduction extent of the dW GEMM, so changing it changes the fp32
  // reduction order — the number is a knob of the numerics, not only of the memory.
  int  gs_rows=512;
  bool grad_ckpt= false;    // recompute blocks in backward: activations go from O(L) to O(1)
  // ...and keep only their VALUES in pinned host RAM. The card then holds one boundary at a time
  // instead of L, which at ctx 10240/L48 is 8,7 GiB/rank; the host has to have it (PLAN.md 12.4).
  bool ckpt_offload=false;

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
  // Turn every ternary matrix into an int8 master (P3 item 1). Run it after build() and after any
  // checkpoint load: it frees the fp32 payload of the leaves it converts, so after this there is no
  // fp32 copy of a backbone matrix anywhere on the card.
  void use_int8_masters();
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
  // The leaf stays on either path because it owns the grad accumulator: the block ABOVE differentiates
  // into it, and that grad has to survive the block's own teardown to seed the replay below.
  Tensor* ckpt_boundary(const Tensor* src);
  void ckpt_release();
  // rung S1: the VALUES live in one pinned host slab of n_layer slots and only the one a replay is
  // reading is on the card. `ck_stash` runs the moment the block above has consumed a boundary,
  // `ck_upload` brings one back, and both are plain stream-ordered copies -- nothing here waits.
  void ck_host_ensure(int64_t numel);
  void ck_stash(Tensor* boundary, int slot);
  void ck_upload(Tensor* boundary, int slot);
  void ck_retire(Tensor* boundary);
  std::vector<Tensor*> ck_b;            // ck_b[i] = output of block i
  float* ck_host=nullptr; int64_t ck_slot_elems=0;
  Tensor *ck_v0=nullptr, *ck_x0=nullptr;  // block 0's value tap and the stack input
};

// The shape arithmetic of build(), evaluated without allocating: what the parameter vector costs and
// how much of it is matrices Muon takes. `plan=1` runs on the host alone, so a 170 GB shape can be
// refused before the first cudaMalloc. build() compares the first against what it actually made.
int64_t count_params(const Config&);
int64_t count_muon_elems(const Config&);

// Checkpoint: raw fp32 leaves ["SOWC"][ver][step][tokens][cfg8][count]{[name][shape][data]}
// plus an optional trailing optimizer section. It is appended *after* the weights, so a
// weights-only reader stops at `count` and never sees it. Saves are atomic (tmp + rename):
// a preemption mid-write must leave the previous checkpoint intact.
// ver 3 adds ONE field per leaf, `[dtype]` after the shape: 0 = the fp32 payload above, 1 = an int8
// master, whose payload is `[numel bytes of codes][rows fp32 scales]`. Only a run with int8_master=1 and
// ckpt_fp32=0 writes it (dequantised saves stay ver 2), and ver 3 predates every reader in the repo —
// they refuse it loudly rather than mis-parse it, which is why ckpt_fp32 exists.
void save_checkpoint(const Model&, const char* path, long step, long tokens_seen, const AdamW* opt=nullptr);
bool load_checkpoint(Model&, const char* path, long* step_out, long* tokens_out, AdamW* opt=nullptr);

// The leaves that may become int8 masters: the six backbone matrices per block, which is the same set
// muon_takes names (model.cu drift-checks that). Only `ternary_linear` reads them, and it reads them
// through the ternary projection -- so nothing needs their fp32 values to be present.
bool tern8_takes(const std::string& name, const Tensor* p);
int64_t count_tern8_elems(const Config&);            // == count_muon_elems when bitnet, else 0

// LR schedule (token-based), mirroring lr_at() in 2.1. tokens_per_step is the GLOBAL count a step
// adds to tokens_seen (ctx*micro*accum*world), not the micro-batch — see src/model.cu.
double lr_at(const Config&, long tokens_seen, long tokens_per_step);

} // namespace sow
#endif
