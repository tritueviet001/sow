########################################################################################################
# sow-math bf16 -- RWKV-7 arithmetic LM, BitNet b1.58 ternary QAT, on a bf16 tensor-core path.
#
# Third arm of the same experiment. Same model math, same data (ADD_base_8M), same harness as
# 2.0/sow-math (dense fp32) and son-of-wall/sow-ternary (ternary fp32); ONE thing changes:
#
#   2.0/sow-math     fp32 master + nn.Linear dense            -- the baseline, 5.64 kt/s on P100
#   sow-ternary      fp32 master + b1.58 ternary + STE        -- "the price of ternary"
#   2.1/sow-math     fp32 master + b1.58 ternary, bf16 COMPUTE -- this file
#
# WHY bf16 IS ONLY ABOUT *COMPUTE*, AND WHY NOT fp16. The master weight, the AdamW moments and every
# accumulation that decides a quantisation threshold stay fp32. BitNet's master weights cluster near
# zero and their gradients are tiny; narrowing them makes updates smaller than one ulp vanish
# silently (the trap both sow-ternary/README.md and 2.0/sow-math/V3_TRACKING.md document). What bf16
# buys is that the GEMM operands ride the tensor cores and the elementwise traffic is halved.
#
# fp16 was the first cut of this arm and it is RETIRED. Its 5-bit exponent cannot hold this model's
# residual stream, which runs away to ~3e4 through depth; the fp16 forward drifted 6-42% (hidden) /
# 18-54% (logits) from fp32 and every full epoch ended at 0/500 with an otherwise clean master
# (RUNS.md 8-11). bf16 has fp32's 8-bit exponent, so that activation cannot overflow. Where bf16
# TENSOR CORES are absent (T4 sm_75, P100 sm_60) `dtype=bf16` is refused and forced to fp32 -- fp16 is
# never the fallback, and neither is emulated bf16. See bf16_native() + resolve_dtype().
#
# WHY THE KERNELS. V3_TRACKING.md measured the real bottleneck on a 1.32B run and it is not FLOPs:
#
#     fwd+ce 0.70s | bwd 2.38s | opt 0.18s | total 3.26s | Self CUDA 3.11s
#       elementwise kernel  ~1.26s (40%)   <- ~20,000 calls/step
#       GEMM                ~0.61s (20%)
#
# so narrowing alone gave only 1.5x and the named fix was "fuse the elementwise ops". That is what the
# eight kernels in kernels/ do -- they are the set RWKV-v7's own train_temp/README.md calls its fast
# path (rwkv7_clampw_v3 + *_bf16_v5 + *_v1), which upstream already ships in bf16. Each one replaces
# a run of eager ops with a single fused forward+backward:
#
#   sow_recurrence_bf16        decay clamp + the whole WKV-7 recurrence
#   sow_tmix_mix6_bf16         time-shift + the six x_* mixes  (the 6, not 1)
#   sow_tmix_kk_pre_bf16       kk = k*k_k, L2-normalise, k = k*(1+(a-1)*k_a)
#   sow_tmix_a_gate_bf16       a = sigmoid(a0 + (xa@a1)@a2)
#   sow_tmix_vres_gate_bf16    v = v + (v_first - v)*sigmoid(v0 + (xv@v1)@v2)
#   sow_tmix_lnx_rkvres_xg_bf16  ln_x (GroupNorm) + the r_k term + x*g
#   sow_cmix_bf16              the whole channel mix
#   sow_l2wrap_ce_bf16         cross-entropy + the L2Wrap auxiliary term
#
# use_fused=False keeps the eager path so the two are directly comparable, and
# (use_fused=False, dtype="fp32") reproduces sow-ternary's arithmetic exactly -- that is the
# correctness gate, not the loss curve. use_fused=True requires bf16: the kernels are bf16-only.
#
# Targets: RTX 3060 (sm_86, real bf16 tensor cores) and T4 (sm_75). A T4 has no bf16 tensor cores, and
# that is the end of it: torch >= ~2.9 reports is_bf16_supported() = True there anyway because it
# counts bf16 EMULATION, and on 2026-10-20 that is exactly how a T4 run labelled "fp32" ended up
# training in bf16 (RUNS.md 14.2). This file no longer asks torch -- see bf16_native(): the gate is the
# compute capability, so a T4 is FORCED to fp32, and `dtype=auto` no longer exists to hide the choice.
# On a P100 (sm_60) use 2.0/sow-math.
#
# On Kaggle this runs as a script kernel with NO argv: edit the CFG block (the push helper rewrites
# it). Locally you can override everything from the CLI.
########################################################################################################

# ==== CFG (rewritten by scripts/push_kernel.py — keep one assignment per line) ====
CFG = dict(
    smoke=True,              # True: short throughput/loss check, False: full run
    smoke_steps=200,
    data_file="",            # "" = auto-discover (./data_pkg*/*.bin, ../2.0/sow-math/data_pkg/*.bin or /kaggle/input)
    hf_repo="tritueviet/sow-math",   # fetched only when no local .bin is found (needs HF_TOKEN for this private repo)
    hf_file="data_pkg/math_add8m.bin",
    hf_token="",             # HF read token for hf_repo, when the runner has no local corpus and no
                             # HF_TOKEN in its environment. Kaggle didn't need it while every run sat
                             # on an account that could attach the dataset; accounts that cannot
                             # create datasets (403, needs phone verification) have no other way to
                             # reach the private corpus -- see RUNS.md 17. NEVER printed, never sent to
                             # wandb, never written into a checkpoint (see _SECRET_KEYS).
    ctx_len=512,             # must be divisible by 16 (kernel CHUNK_LEN)
    micro_bsz=12,            # 6144 tok/step -- the same effective batch 2.0/sow-math and sow-ternary ran,
    n_layer=12,              # so the three arms differ in exactly one variable. It is NOT the fastest
                             # setting: kt/s saturates at bsz 16-18 (3060 12 GB: 9.30-9.34 kt/s at 18 vs
                             # 8.90 at 12; T4 16 GB: 2.65 at 24) -- pass --micro_bsz for a throughput run
                             # and scale warmup_steps with it to keep the token-based schedule. BENCH.md.
    accum_steps=1,           # gradient accumulation: N micro-batches of micro_bsz per OPTIMISER step.
                             # The point is a global batch that VRAM cannot hold in one step WITHOUT the
                             # 25-33% grad_cp recompute tax -- peak VRAM follows micro_bsz, kt/s follows
                             # micro_bsz too, only the batch grows. tokens_per_step = ctx*micro*nproc*accum,
                             # so the token-based schedule (warmup_tokens/exit_tokens) needs no re-pinning.
                             # 1 = byte-for-byte the old behaviour. bench_accum measures it; BENCH.md.
    nproc=1,                 # 1 = one GPU (default, and byte-for-byte the old behaviour). 2 = DATA
                             # PARALLEL over both GPUs of the session. A Kaggle T4 session really is
                             # 2x T4 15.6 GB (RUNS.md 14.6) and the second one is FREE IN QUOTA TERMS
                             # (T4x2 bills 1 quota hour per wall-clock hour), so on a T4 this is the
                             # cheapest wall clock available -- projection and the measured basis: RUNS.md
                             # 16. micro_bsz stays PER GPU, so nproc=2 doubles the GLOBAL batch; re-read
                             # warmup_steps and lr when you turn it on. See launch_ddp().
    zero_opt=False,          # ZeRO-1: shard the AdamW STATE (exp_avg/exp_avg_sq) across the ranks of
                             # an nproc>1 run, so each rank holds 8/nproc B/param of optimiser state
                             # instead of 8. Lossless -- the owner of a parameter applies the identical
                             # all-reduced gradient through the same torch AdamW, then the updated
                             # values are broadcast back, so every rank still holds the full model.
                             # Only the STATE moves, not the weights/grads. Default False = byte-for-
                             # byte the old behaviour; world=1 ignores it. Costs one param broadcast per
                             # step, so it only pays where VRAM (not bandwidth) is the binding limit --
                             # e.g. V65536 fp32 bsz 12 goes from over to under a 15.6 GB T4. See
                             # ShardedOptimizer and FP32_TRACKING.md.
    grad_bucket_mb=32,       # flat-buffer size for gradient all-reduce and the ZeRO-1 param broadcast
                             # (world>1 only). The old path issued ONE NCCL collective per parameter
                             # (~400 here, most of them 768-float vectors) -- pure latency, serialised
                             # after backward. Buckets cut it to ~P*4/32MB collectives with identical
                             # per-element math. 32 MB of scratch per bucket, reused serially.
    n_embd=768,
    vocab_size=65536,        # OVERRIDDEN by vocab_map below when one is found: emb+head are 2*V*C
                             # = 100.66 M of 191.08 M params (52.7%), and this corpus touches only a
                             # couple hundred ids, so the map shrinks V to what is actually used.
    vocab_map="",            # "" = auto-discover data_pkg*/vocab_map.npz next to the corpus (make it
                             # with scripts/vocab_usage.py). In "compact" mode the input ids are
                             # renumbered and Sampler._load is the ONE place that remaps them.
    vocab_map_sha="",        # sha1 of the map actually loaded, filled at runtime: a resume against a
                             # DIFFERENT map is FATAL even when vocab_size happens to match.
    head_size=64,            # kernel compiled with _N_=64 -- do not change
    # ---- the compute path ----
    dtype="bf16",            # "bf16" | "fp32" -- there is no "auto" any more (it hid which path you
                             # got). bf16 means bf16 ON REAL TENSOR CORES: on a card that has none
                             # (T4 sm_75, V100 sm_70) this is refused with a printed reason and FORCED
                             # to fp32, because torch's is_bf16_supported() counts bf16 EMULATION and
                             # would otherwise quietly put a T4 on a non-tensor-core path -- which is
                             # how the 2026-10-20 T4 arm labelled "fp32" really trained in bf16
                             # (RUNS.md 14.2). bf16 carries fp32's 8-bit exponent, so it is the
                             # accelerated path that CANNOT overflow; fp16 (5-bit exponent) did
                             # overflow on this model and is retired (RUNS.md 8).
    use_fused=True,          # the eight RWKV-v7-derived kernels (bf16); False = eager reference path
    head_bf16=True,          # run the LM-head GEMM in bf16 too (logits come back fp32 for the CE)
    tf32=False,              # fp32-branch only (ignored with a printed note when compute is bf16):
                             # route fp32 matmuls through the TF32 tensor cores that sm_75+ HAVE (T4:
                             # 32.5 TF32-TFLOPS vs 8.1 plain FP32). There is no torch.backends call
                             # anywhere else in this file, so the fp32 arm has been running pure
                             # CUDA-cores. TF32 keeps fp32's exponent and has a WIDER mantissa (10 bit)
                             # than the bf16 arm already accepted (8 bit) -- but it is NOT bit-for-bit,
                             # so it is off by default and must be gated like every other arithmetic
                             # change: a §7-style tensor comparison plus the 500-question gate.
    cache_codes=True,        # reuse the ternary codes for the whole step (forward + grad_cp recompute
                             # + backward otherwise quantise every matrix twice). w._version-keyed.
    codes_dtype="int8",      # what the CACHE holds while a step runs: "fp32" (what every run so far
                             # used -- 4 B per ternary weight), "int8", or "pack2" (4 codes/byte in
                             # GGML's Q2_0 layout). All three dequantise to a BIT-IDENTICAL w_eff, so
                             # this is storage, not a QAT arm -- the loss curve must not move.
                             # 84.934.656 ternary params (12 blocks x 6 matrices, and ffn.key/value
                             # are 768x3072, not 768x768) = 339,74 MB / 84,93 MB / 21,23 MB per GPU.
                             # Measured sweeping the 72 real shapes on a 3060: rebuild 2,25 / 4,04 /
                             # 17,98 ms per forward, re-quantise after an optimiser step 9,73 / 11,09
                             # / 24,03 ms. int8 buys 254,8 MB for ~1 ms/step; pack2 buys 64 MB more
                             # for ~14 ms/sweep, so it only pays when the byte saving is the point
                             # (checkpoint, edge export) -- see QUANT.md 6 · P1.
    grad_fp32=True,          # accumulate the WEIGHT gradient of the ternary GEMMs in fp32. dx stays
                             # narrowed (it feeds narrowed activations anyway). dw = sum over B*T
                             # rows, so in fp16 it can overflow and in bf16 it loses the low bits
                             # long before the values look large; an inf/nan in ONE element poisons
                             # AdamW (m/sqrt(v)) and kills the run. See FP32_TRACKING.md.
    skip_nonfinite=True,     # if the loss or any gradient is non-finite, log it and SKIP the optimiser
                             # step instead of poisoning the master weights. A 4-hour run should not
                             # die on one bad batch.
    max_skip_steps=200,      # ...but a model that is stuck (every step non-finite) cannot recover by
                             # skipping, so stop and say so. The Kaggle run wasted 14,100 steps this way.
    residual_fp32=True,      # keep the block-to-block RESIDUAL stream in fp32; only the GEMM
                             # operands / kernels run bf16. The residual runs away to ~3e4 through
                             # depth (the channel mix `relu(k)^2 @ v` amplifies) where fp16's ULP was
                             # 16 and its forward drifted 6-42% (hidden) / 18-54% (logits) from fp32.
                             # bf16 has fp32's exponent range so it would not overflow, but it only
                             # has 8 mantissa bits; keeping the accumulator fp32 costs nothing
                             # measurable and removes the question. See RUNS.md section 8.
    # ---- ternary ----
    bitnet=True,             # False = dense arm (plain bf16/fp32 linear), for the A/B
    # ---- optimiser ----
    lr_init=6e-4,
    lr_final=6e-5,
    warmup_steps=267,        # 267 x 6144 token = the same 1.64M-token warmup the other arms used.
                             # Only used to DERIVE warmup_tokens (below); the ramp itself is token-based,
                             # so a resumed run with a different micro_bsz/nproc keeps the same warmup.
    warmup_tokens=0,         # 0 = warmup_steps * tokens_per_step. Set it explicitly (1,640,448 for this
                             # corpus) when a session may change the batch shape mid-run -- BENCH.md/RUNS 15.
    beta1=0.9,
    beta2=0.99,
    adam_eps=1e-18,
    weight_decay=0.1,
    grad_clip=1.0,
    exit_tokens=0,           # 0 = constant lr after warmup; else the TOTAL over all sessions
    time_budget_min=25,
    ckpt_every_min=30,
    keep_prev=True,
    ce_chunk=2048,           # logits chunk = ce_chunk x vocab x 2B (bf16)
    # ---- data order + the run-alive signal ----
    sampler="epoch",         # "epoch": every aligned window of the corpus EXACTLY ONCE per pass, which
                             # is what RWKV-v7's own sampler does (src/dataset.py: window index from a
                             # cubic hash mod magic_prime, i = k*ctx_len). "random": the old per-step
                             # uniform draw WITH REPLACEMENT -- measured (RUNS 17) to cover only 63.14%
                             # of a 145.5M-token corpus in "1 epoch", leaving ~37% of the ADD facts never
                             # seen, which for a memorisation task is a result, not a detail. Keep
                             # "random" only to reproduce the pre-fix arms byte-for-byte.
    eval_every_steps=1000,   # 0 = off. Held-out val loss every N TRAINED steps. Every epoch in RUNS.md
                             # was scored for the first time after ~420 min of GPU; this is the cheap
                             # "is the run still alive" signal (a NaN-free but diverging residual run
                             # still printed a healthy loss curve and ended 0/500 -- RUNS 8).
    eval_windows=64,         # held-out windows scored per eval = eval_windows x ctx_len tokens
                             # (64 x 512 = 32,768 tok ~ 20 s on a T4, ~3 s on a 3060)
    eval_holdout=1024,       # windows REMOVED FROM TRAINING and used as the held-out set, spread evenly
                             # over the corpus (a contiguous tail would hold out one corner of the (a,b)
                             # space). 1024 x 512 = 0.36% of ADD_base_8M. 0 = val loss OFF -- scoring
                             # windows the model has trained on is not a validation signal.
    seed=42,
    out_dir="",              # "" = /kaggle/working if present else ./out_bf16
    resume="none",           # "" = auto-scan /kaggle/input/**/ckpt_latest.pt; "none" = start fresh
    grad_cp=False,           # False is the FAST default: recompute-checkpointing costs 19-23% of kt/s
                             # (3060: 8.90 -> 7.16 at bsz 12) and buys nothing when the batch already
                             # fits. Turn it on only to reach a LARGER micro_bsz than VRAM allows --
                             # which is how a 16 GB T4 fits bsz 12 fp32, and how it got 1.61 kt/s in
                             # RUNS.md 13 instead of the 2.65 kt/s a plain bf16+fused step gets. BENCH.md.
    wandb_key="",
    wandb_project="sow-math-bf16",
    wandb_run_name="",
    # ---- modes ----
    bench_bsz="",            # e.g. "4,8,12": run the real step at each micro_bsz, then exit
    bench_fused="1,0",       # also sweep use_fused on/off (crossed with bench_bsz)
    bench_head_bf16="1",
    bench_grad_cp="0",       # also sweep grad_cp on/off (crossed with bench_bsz). This is the (c)
                             # table: the measured grad_cp x bsz grid that actually decides the run's
                             # micro_bsz -- the planner only estimates it.
    bench_zero_opt="0",      # also sweep zero_opt on/off (crossed with the above), so one 2-GPU run
                             # measures BOTH what sharding costs (kt/s, the extra param broadcast) and
                             # what it buys (peak VRAM), on the same GPUs in the same session.
    bench_accum="1",         # also sweep accum_steps (crossed with bench_bsz): the point is the
                             # "micro_bsz small + global batch large" column the bsz grid cannot
                             # express -- kt/s and peak should follow micro_bsz, only tok/step grows.
    # Sweep grad_bucket_mb so ONE session measures the bucket win instead of comparing two sessions --
    # T4 kt/s does not repeat across sessions (BENCH.md §2c: 9,6-17,3 %), which is larger than the effect
    # being looked for. "0" = one collective PER PARAMETER (exactly the pre-bucket behaviour), "32" = the
    # default. Meaningless at nproc=1 (all_reduce_grads returns early), where the sweep collapses to one
    # arm and says so. Crossed with bench_bsz.
    bench_grad_bucket_mb="",
    bench_steps=20,          # timed steps per bench point (after 5 warmup steps)
    plan=False,              # True: print the VRAM budget table, then exit (no GPU needed)
    plan_bsz="",             # bsz list for the plan's fit grid (e.g. "10,12,14,16"); "" = around micro_bsz
    vram_budget_gb=15.0,     # a Kaggle T4 session is 2x 15.6 GB (RUNS.md 14.6); pass 15.6 for a T4 run
)
# ==== END CFG ====

# Keys that must never be echoed: the GPU log of a Kaggle kernel is readable, wandb runs can be public,
# and a checkpoint carries its cfg around. wandb_key was already leaking into the checkpoint before
# this; hf_token joins it. Everything that prints or persists the cfg goes through _cfg_public().
_SECRET_KEYS = ("wandb_key", "hf_token")


def _cfg_public(cfg):
    return {k: v for k, v in cfg.items() if k not in _SECRET_KEYS}

import os, sys, math, time, glob, json, signal, argparse, hashlib, gc, subprocess, shutil

# Set before the CUDA allocator wakes up: the bf16 path leaves more slack than the fp32 one, but
# expandable segments still keep a freed block from being the wrong shape for the next request --
# which matters most on resume, where the checkpoint is loaded and freed before step 1.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch


def ensure_compatible_torch():
    """Kaggle's preinstalled torch can drop older archs (it did drop sm_60 for the P100). Reinstall a
    build that still has this card's arch and re-exec ourselves. Costs ~3-5 min, once per session."""
    if not torch.cuda.is_available():
        return
    cap = torch.cuda.get_device_capability(0)
    arch = f"sm_{cap[0]}{cap[1]}"
    if arch in torch.cuda.get_arch_list():
        return
    if os.environ.get("SOW_TORCH_REINSTALLED"):
        sys.exit(f"[env] torch {torch.__version__} still lacks {arch} after reinstall — giving up")
    print(f"[env] torch {torch.__version__} arch list {torch.cuda.get_arch_list()} lacks {arch}")
    print("[env] installing torch==2.7.1+cu126 (supports sm_50..sm_90) ...", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-cache-dir", "-q",
                           "torch==2.7.1", "--index-url", "https://download.pytorch.org/whl/cu126"])
    os.environ["SOW_TORCH_REINSTALLED"] = "1"
    print("[env] restarting with new torch ...", flush=True)
    os.execv(sys.executable, [sys.executable] + sys.argv)


ensure_compatible_torch()

import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from torch.utils.checkpoint import checkpoint as ckpt_fn
from torch.utils.cpp_extension import load

HEAD_SIZE = 64
CHUNK_LEN = 16

########################################################################################################
# The eight bf16 kernels, plus the fp32 recurrence kept for the exact reference path.
#
# kernels/ is the source of truth; this dict is the fallback for a Kaggle script kernel, which can
# only upload one file. Regenerate it with scripts/embed_kernels.py after touching kernels/.
########################################################################################################

# ==== EMBEDDED (generated by scripts/embed_kernels.py -- do not edit by hand) ====
EMBEDDED = {
    'sow_recurrence_bf16': {'cu': r'''// ---------------------------------------------------------------------------------------------
// sow_recurrence_bf16 -- bf16 build of rwkv7_clampw_v3_for_h100.cu
//
// Vendored from BlinkDL/RWKV-LM, RWKV-v7/train_temp/cuda/rwkv7_clampw_v3_for_h100.cu (Apache-2.0, see NOTICE).
// // Replaces in the sow block: run_sow_recurrence(r,w,k,v,-kk,kk*a) -- fused decay clamp + WKV-7 recurrence (fwd+bwd)
//
// bf16 is the dtype upstream ships -- these kernels were written for it. The 2.1 tree previously
// ran an fp16 port of the same sources; that port was retired because fp16's 5-bit exponent cannot
// hold this model's residual stream (RUNS.md 8). bf16 carries fp32's 8-bit exponent, so the cmix
// / recurrence activation that overflowed fp16 cannot overflow here.
//
// Two deviations from upstream, both dtype-independent, carried over from the retired fp16 port:
//  1. atomic_add_float2() issues two component-wise atomics instead of one atomicAdd(float2*),
//     which CUDA only provides for sm_90+. Targets sm_86 (RTX 3060); sm_75 (T4) has no bf16 and
//     never loads this extension.
//  2. the recurrence `y` / `dy` stay fp32 (the post-recurrence activation), matching the Python
//     buffer contract of the fp32 reference arm.
//
// The registered library name is sow_recurrence_bf16 (torch.ops symbols are global).
// ---------------------------------------------------------------------------------------------
#include <assert.h>
#include <cuda_runtime.h>

#ifdef _FP32_
    using bf = float;
    #define to_float(u) (u)
    #define to_bf(u) (u)
#else
    #include <cuda_bf16.h>
    using bf = __nv_bfloat16;
    #define to_float(u) (__bfloat162float(u))
    #define to_bf(u) (__float2bfloat16_rn(u))
#endif

using i64 = long long int;
typedef bf * __restrict__ F_;
constexpr float W_SCALE = -0.6065306597f; // -exp(-0.5)

// Fast kernel for H100 etc. (benchmark fwd & bwd speed if you are using consumer GPUs)

//######################################################################################################

template<int N> __launch_bounds__(N,2)
__global__ void forward_kernel_preload(int T,int H,F_ r_,F_ w_,F_ k_,F_ v_,F_ a_,F_ b_,float* __restrict__ y_,float* s__,float* __restrict__ sa_)
{
    const int bb=blockIdx.y, hh=blockIdx.x, i=threadIdx.x;
    float* __restrict__ s_ = s__ + i64(bb*H+hh) * i64((T/_CHUNK_LEN_)*N*N);
    float state[N];
#pragma unroll
    for (int j=0; j<N; ++j) {
        state[j] = 0.0f;
    }
    __shared__ float r[_CHUNK_LEN_][N];
    __shared__ float w[_CHUNK_LEN_][N];
    __shared__ float k[_CHUNK_LEN_][N];
    __shared__ float v[_CHUNK_LEN_][N];
    __shared__ float a[_CHUNK_LEN_][N];
    __shared__ float b[_CHUNK_LEN_][N];

    for (int t0 = 0; t0 < T; t0 += _CHUNK_LEN_)
    {
        __syncthreads();
#pragma unroll
        for (int tt=0; tt<_CHUNK_LEN_; ++tt) {
            const int idx = ((bb*T+t0+tt)*H+hh)*N+i;
            r[tt][i] = to_float(r_[idx]);
            w[tt][i] = __expf(W_SCALE / (1.0f + __expf(-to_float(w_[idx]))));
            k[tt][i] = to_float(k_[idx]);
            v[tt][i] = to_float(v_[idx]);
            a[tt][i] = to_float(a_[idx]);
            b[tt][i] = to_float(b_[idx]);
        }
        __syncthreads();

        for (int tt=0; tt<_CHUNK_LEN_; ++tt) {
            const int idx = ((bb*T+t0+tt)*H+hh)*N+i;

            float sa = 0.0f;
#pragma unroll
            for (int j=0; j<N; ++j) {
                sa += state[j] * a[tt][j];
            }
            sa_[idx] = sa;

            float vi = v[tt][i];
            float y=0.0f;
#pragma unroll
            for (int j=0; j<N; ++j) {
                float s = state[j];
                s = s * w[tt][j] + (sa * b[tt][j] + k[tt][j] * vi);
                y += s * r[tt][j];
                state[j] = s;
            }

            y_[idx] = y;   // fp32: y is the post-recurrence activation, the other range risk
        }

        {
            int base = (t0/_CHUNK_LEN_)*N*N + i;
#pragma unroll
            for (int j=0; j<N; ++j) {
                s_[base+j*N] = state[j];
            }
        }
        // Safe without a tail barrier: the next chunk starts with __syncthreads()
        // before any thread overwrites the shared preload buffers.
    }
}
void cuda_forward_v3(int B,int T,int H,bf*r,bf*w,bf*k,bf*v,bf*a,bf*b,float*y,float*s,float*sa)
{
    forward_kernel_preload<_N_><<<dim3(H,B),dim3(_N_)>>>(T,H,r,w,k,v,a,b,y,s,sa);
}

//######################################################################################################

template<int N, int TILE>
__global__ void backward_kernel_preload(int T, int H, F_ r_, F_ w_, F_ k_, F_ v_, F_ a_, F_ b_, float* __restrict__ dy_, float * __restrict__ s__, float * __restrict__ sa_, bf* dr_, bf* dw_, bf* dk_, bf* dv_, bf* da_, bf* db_)
{
    int bb = blockIdx.y, hh = blockIdx.x, i = threadIdx.x;
    float* __restrict__ s_ = s__ + i64(bb*H+hh) * i64((T/_CHUNK_LEN_)*N*N);

    float stateT[N] = {0}, dstate[N] = {0}, dstateT[N] = {0};
    static_assert(_CHUNK_LEN_%TILE == 0, "TILE must divide _CHUNK_LEN_");
    __shared__ float r[TILE][N];
    __shared__ float w[TILE][N];
    __shared__ float ws[TILE][N];
    __shared__ float k[TILE][N];
    __shared__ float v[TILE][N];
    __shared__ float a[TILE][N];
    __shared__ float b[TILE][N];
    __shared__ float dy[TILE][N];
    __shared__ float sa[TILE][N];
    __shared__ float dSb_shared[N];
    float ri, wi, ki, ai, bi, dyi;

    for (int t0 = T-_CHUNK_LEN_; t0 >= 0; t0 -= _CHUNK_LEN_)
    {
        {
            int base = (t0/_CHUNK_LEN_)*N*N + i*N;
            const float4* s4 = (const float4*)(s_ + base);
#pragma unroll
            for (int j4 = 0; j4 < N/4; j4++) {
                float4 q = s4[j4];
                const int j = j4<<2;
                stateT[j+0] = q.x;
                stateT[j+1] = q.y;
                stateT[j+2] = q.z;
                stateT[j+3] = q.w;
            }
        }

        for (int subt=_CHUNK_LEN_-TILE; subt>=0; subt-=TILE) {
            __syncthreads();
#pragma unroll
            for (int tt=0; tt<TILE; ++tt) {
                int idx = bb*T*H*N + (t0+subt+tt)*H*N + hh * N + i;
                r[tt][i] = to_float(r_[idx]);
                float w_sig = 1.0f / (1.0f + __expf(-to_float(w_[idx])));
                float wi = __expf(W_SCALE * w_sig);
                if constexpr (TILE == 8) {
                    ws[tt][i] = W_SCALE * wi * w_sig * (1.0f - w_sig);
                } else {
                    ws[tt][i] = w_sig;
                }
                w[tt][i] = wi;
                k[tt][i] = to_float(k_[idx]);
                v[tt][i] = to_float(v_[idx]);
                a[tt][i] = to_float(a_[idx]);
                b[tt][i] = to_float(b_[idx]);
                dy[tt][i] = dy_[idx];
                sa[tt][i] = sa_[idx];
            }
            __syncthreads();

            for (int tt=TILE-1; tt>=0; --tt) {
                int idx = bb*T*H*N + (t0+subt+tt)*H*N + hh * N + i;
                ri = r[tt][i];
                wi = w[tt][i];
                ki = k[tt][i];
                ai = a[tt][i];
                bi = b[tt][i];
                dyi = dy[tt][i];

                float dr = 0;
#pragma unroll
                for (int j = 0; j < N; j++) {
                    dr += stateT[j] * dy[tt][j];
                }
                dr_[idx] = to_bf(dr);

                float iwi = 1.0f / wi;
#pragma unroll
                for (int j = 0; j < N; j++) {
                    stateT[j] = (stateT[j] - ki * v[tt][j] - bi * sa[tt][j]) * iwi;
                    dstate[j] += dyi * r[tt][j];
                    dstateT[j] += ri * dy[tt][j];
                }

                float dw = 0, dk = 0, dv = 0, db = 0, dSb = 0;
#pragma unroll
                for (int j = 0; j < N; j++) {
                    dw += dstateT[j] * stateT[j];
                    dk += dstateT[j] * v[tt][j];
                    dv += dstate[j] * k[tt][j];
                    dSb += dstate[j] * b[tt][j];
                    db += dstateT[j] * sa[tt][j];
                }
                if constexpr (TILE == 8) {
                    dw_[idx] = to_bf(dw * ws[tt][i]);
                } else {
                    float w_sig = ws[tt][i];
                    dw_[idx] = to_bf(W_SCALE * dw * wi * w_sig * (1.0f - w_sig));
                }

                dk_[idx] = to_bf(dk);
                dv_[idx] = to_bf(dv);
                db_[idx] = to_bf(db);

                __syncthreads();
                dSb_shared[i] = dSb;
                __syncthreads();

                float da = 0;
#pragma unroll
                for (int j = 0; j < N; j++) {
                    da += stateT[j]*dSb_shared[j];
                }
                da_[idx] = to_bf(da);

#pragma unroll
                for (int j = 0; j < N; j++) {
                    dstate[j] = dstate[j] * w[tt][j] + dSb * a[tt][j];
                    dstateT[j] = dstateT[j] * wi + ai * dSb_shared[j];
                }
            }
        }
    }
}

void cuda_backward_v3(int B, int T, int H, bf*r, bf*w, bf*k, bf*v, bf*a, bf*b, float*dy, float*s, float*sa, bf*dr, bf*dw, bf*dk, bf*dv, bf*da, bf*db)
{
    assert(T%_CHUNK_LEN_ == 0);
    backward_kernel_preload<_N_,16><<<dim3(H,B), dim3(_N_)>>>(T,H,r,w,k,v,a,b,dy,s,sa,dr,dw,dk,dv,da,db);
}
''',
          'cpp': r'''// ---------------------------------------------------------------------------------------------
// sow_recurrence_bf16 -- bf16 build of rwkv7_clampw_v3.cpp
//
// Vendored from BlinkDL/RWKV-LM, RWKV-v7/train_temp/cuda/rwkv7_clampw_v3.cpp (Apache-2.0, see NOTICE).
// // Replaces in the sow block: run_sow_recurrence(r,w,k,v,-kk,kk*a) -- fused decay clamp + WKV-7 recurrence (fwd+bwd)
//
// bf16 is the dtype upstream ships -- these kernels were written for it. The 2.1 tree previously
// ran an fp16 port of the same sources; that port was retired because fp16's 5-bit exponent cannot
// hold this model's residual stream (RUNS.md 8). bf16 carries fp32's 8-bit exponent, so the cmix
// / recurrence activation that overflowed fp16 cannot overflow here.
//
// Two deviations from upstream, both dtype-independent, carried over from the retired fp16 port:
//  1. atomic_add_float2() issues two component-wise atomics instead of one atomicAdd(float2*),
//     which CUDA only provides for sm_90+. Targets sm_86 (RTX 3060); sm_75 (T4) has no bf16 and
//     never loads this extension.
//  2. the recurrence `y` / `dy` stay fp32 (the post-recurrence activation), matching the Python
//     buffer contract of the fp32 reference arm.
//
// The registered library name is sow_recurrence_bf16 (torch.ops symbols are global).
// ---------------------------------------------------------------------------------------------
#include <torch/extension.h>

#ifdef _FP32_
    using bf = float;
#else
    #include <cuda_bf16.h>
    using bf = __nv_bfloat16;
#endif

void cuda_forward_v3(int B, int T, int H, bf*r, bf*w, bf*k, bf*v, bf*a, bf*b, float*y, float*s, float*sa);

void forward(torch::Tensor &r, torch::Tensor &w, torch::Tensor &k, torch::Tensor &v, torch::Tensor &a, torch::Tensor &b, torch::Tensor &y, torch::Tensor &s, torch::Tensor &sa) {
    int B = r.sizes()[0], T = r.sizes()[1], H = r.sizes()[2];
    cuda_forward_v3(B, T, H, (bf*)r.data_ptr(), (bf*)w.data_ptr(), (bf*)k.data_ptr(), (bf*)v.data_ptr(), (bf*)a.data_ptr(), (bf*)b.data_ptr(), (float*)y.data_ptr(), (float*)s.data_ptr(), (float*)sa.data_ptr());
}

void cuda_backward_v3(int B, int T, int H, bf*r, bf*w, bf*k, bf*v, bf*a, bf*b, float*dy, float*s, float*sa, bf*dr, bf*dw, bf*dk, bf*dv, bf*da, bf*db);

void backward(torch::Tensor &r, torch::Tensor &w, torch::Tensor &k, torch::Tensor &v, torch::Tensor &a, torch::Tensor &b, torch::Tensor &dy,
        torch::Tensor &s, torch::Tensor &sa, torch::Tensor &dr, torch::Tensor &dw, torch::Tensor &dk, torch::Tensor &dv, torch::Tensor &da, torch::Tensor &db) {
    int B = r.sizes()[0], T = r.sizes()[1], H = r.sizes()[2];
    cuda_backward_v3(B, T, H, (bf*)r.data_ptr(), (bf*)w.data_ptr(), (bf*)k.data_ptr(), (bf*)v.data_ptr(), (bf*)a.data_ptr(), (bf*)b.data_ptr(), (float*)dy.data_ptr(), 
            (float*)s.data_ptr(), (float*)sa.data_ptr(), (bf*)dr.data_ptr(), (bf*)dw.data_ptr(), (bf*)dk.data_ptr(), (bf*)dv.data_ptr(), (bf*)da.data_ptr(), (bf*)db.data_ptr());
}

TORCH_LIBRARY(sow_recurrence_bf16, m) {
    m.def("forward", forward);
    m.def("backward", backward);
}
'''},
    'sow_tmix_mix6_bf16': {'cu': r'''// ---------------------------------------------------------------------------------------------
// sow_tmix_mix6_bf16 -- bf16 build of rwkv7_tmix_mix6_bf16_v5.cu
//
// Vendored from BlinkDL/RWKV-LM, RWKV-v7/train_temp/cuda/rwkv7_tmix_mix6_bf16_v5.cu (Apache-2.0, see NOTICE).
// // Replaces in the sow block: xx = shift(x) - x and the six x_* mixes
//
// bf16 is the dtype upstream ships -- these kernels were written for it. The 2.1 tree previously
// ran an fp16 port of the same sources; that port was retired because fp16's 5-bit exponent cannot
// hold this model's residual stream (RUNS.md 8). bf16 carries fp32's 8-bit exponent, so the cmix
// / recurrence activation that overflowed fp16 cannot overflow here.
//
// Two deviations from upstream, both dtype-independent, carried over from the retired fp16 port:
//  1. atomic_add_float2() issues two component-wise atomics instead of one atomicAdd(float2*),
//     which CUDA only provides for sm_90+. Targets sm_86 (RTX 3060); sm_75 (T4) has no bf16 and
//     never loads this extension.
//  2. the recurrence `y` / `dy` stay fp32 (the post-recurrence activation), matching the Python
//     buffer contract of the fp32 reference arm.
//
// The registered library name is sow_tmix_mix6_bf16 (torch.ops symbols are global).
// ---------------------------------------------------------------------------------------------
#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <vector>

namespace {

__device__ inline __nv_bfloat162 load_bf16x2(const at::BFloat16* ptr) {
    return *reinterpret_cast<const __nv_bfloat162*>(ptr);
}

__device__ inline void store_bf16x2(at::BFloat16* ptr, __nv_bfloat162 value) {
    *reinterpret_cast<__nv_bfloat162*>(ptr) = value;
}

__device__ inline void atomic_add_float2(float* ptr, float x0, float x1) {
    atomicAdd(ptr, x0);
    atomicAdd(ptr + 1, x1);  // sm_90-only float2 overload: see the header note

}

inline int64_t ceil_div(int64_t n, int64_t d) {
    return (n + d - 1) / d;
}

__global__ void tmix_mix6_forward_kernel(
    const at::BFloat16* __restrict__ x,
    const at::BFloat16* __restrict__ x_r,
    const at::BFloat16* __restrict__ x_w,
    const at::BFloat16* __restrict__ x_k,
    const at::BFloat16* __restrict__ x_v,
    const at::BFloat16* __restrict__ x_a,
    const at::BFloat16* __restrict__ x_g,
    at::BFloat16* __restrict__ out_r,
    at::BFloat16* __restrict__ out_w,
    at::BFloat16* __restrict__ out_k,
    at::BFloat16* __restrict__ out_v,
    at::BFloat16* __restrict__ out_a,
    at::BFloat16* __restrict__ out_g,
    int64_t bt_size,
    int64_t t_size,
    int64_t c_size) {
    int64_t pair_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total_pairs = bt_size * (c_size / 2);
    if (pair_idx >= total_pairs) {
        return;
    }

    int64_t bt = pair_idx / (c_size / 2);
    int64_t c_pair = pair_idx % (c_size / 2);
    int64_t c = c_pair * 2;
    int64_t idx = bt * c_size + c;
    int64_t t = bt % t_size;

    __nv_bfloat162 x_now = load_bf16x2(x + idx);
    __nv_bfloat162 x_prev = __floats2bfloat162_rn(0.0f, 0.0f);
    if (t > 0) {
        x_prev = load_bf16x2(x + idx - c_size);
    }
    __nv_bfloat162 xx = __hsub2(x_prev, x_now);

    store_bf16x2(out_r + idx, __hadd2(x_now, __hmul2(xx, load_bf16x2(x_r + c))));
    store_bf16x2(out_w + idx, __hadd2(x_now, __hmul2(xx, load_bf16x2(x_w + c))));
    store_bf16x2(out_k + idx, __hadd2(x_now, __hmul2(xx, load_bf16x2(x_k + c))));
    store_bf16x2(out_v + idx, __hadd2(x_now, __hmul2(xx, load_bf16x2(x_v + c))));
    store_bf16x2(out_a + idx, __hadd2(x_now, __hmul2(xx, load_bf16x2(x_a + c))));
    store_bf16x2(out_g + idx, __hadd2(x_now, __hmul2(xx, load_bf16x2(x_g + c))));
}

constexpr int TMIX_PARAM_THREADS = 256;
constexpr int TMIX_PARAM_BT_TILE = 8;

__global__ void tmix_mix6_backward_fused_kernel_v5(
    const at::BFloat16* __restrict__ grad_r,
    const at::BFloat16* __restrict__ grad_w,
    const at::BFloat16* __restrict__ grad_k,
    const at::BFloat16* __restrict__ grad_v,
    const at::BFloat16* __restrict__ grad_a,
    const at::BFloat16* __restrict__ grad_g,
    const at::BFloat16* __restrict__ x,
    const at::BFloat16* __restrict__ x_r,
    const at::BFloat16* __restrict__ x_w,
    const at::BFloat16* __restrict__ x_k,
    const at::BFloat16* __restrict__ x_v,
    const at::BFloat16* __restrict__ x_a,
    const at::BFloat16* __restrict__ x_g,
    at::BFloat16* __restrict__ grad_x,
    float* __restrict__ grad_x_r,
    float* __restrict__ grad_x_w,
    float* __restrict__ grad_x_k,
    float* __restrict__ grad_x_v,
    float* __restrict__ grad_x_a,
    float* __restrict__ grad_x_g,
    int64_t bt_size,
    int64_t t_size,
    int64_t c_size) {
    int64_t c_pair = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total_pairs = c_size / 2;
    if (c_pair >= total_pairs) {
        return;
    }

    int64_t c = c_pair * 2;
    int64_t bt_start = static_cast<int64_t>(blockIdx.y) * TMIX_PARAM_BT_TILE;
    int64_t bt_end = min(bt_start + static_cast<int64_t>(TMIX_PARAM_BT_TILE), bt_size);

    __nv_bfloat162 one = __floats2bfloat162_rn(1.0f, 1.0f);
    __nv_bfloat162 pr = load_bf16x2(x_r + c);
    __nv_bfloat162 pw = load_bf16x2(x_w + c);
    __nv_bfloat162 pk = load_bf16x2(x_k + c);
    __nv_bfloat162 pv = load_bf16x2(x_v + c);
    __nv_bfloat162 pa = load_bf16x2(x_a + c);
    __nv_bfloat162 pg = load_bf16x2(x_g + c);
    __nv_bfloat162 one_minus_pr = __hsub2(one, pr);
    __nv_bfloat162 one_minus_pw = __hsub2(one, pw);
    __nv_bfloat162 one_minus_pk = __hsub2(one, pk);
    __nv_bfloat162 one_minus_pv = __hsub2(one, pv);
    __nv_bfloat162 one_minus_pa = __hsub2(one, pa);
    __nv_bfloat162 one_minus_pg = __hsub2(one, pg);

    float ar0 = 0.0f, ar1 = 0.0f, aw0 = 0.0f, aw1 = 0.0f, ak0 = 0.0f, ak1 = 0.0f;
    float av0 = 0.0f, av1 = 0.0f, aa0 = 0.0f, aa1 = 0.0f, ag0 = 0.0f, ag1 = 0.0f;

    __nv_bfloat162 gr = __floats2bfloat162_rn(0.0f, 0.0f);
    __nv_bfloat162 gw = __floats2bfloat162_rn(0.0f, 0.0f);
    __nv_bfloat162 gk = __floats2bfloat162_rn(0.0f, 0.0f);
    __nv_bfloat162 gv = __floats2bfloat162_rn(0.0f, 0.0f);
    __nv_bfloat162 ga = __floats2bfloat162_rn(0.0f, 0.0f);
    __nv_bfloat162 gg = __floats2bfloat162_rn(0.0f, 0.0f);
    bool have_current_grad = false;
    float2 prev_x = make_float2(0.0f, 0.0f);
    bool have_prev_x = false;

    for (int64_t bt = bt_start; bt < bt_end; ++bt) {
        int64_t idx = bt * c_size + c;
        int64_t t = bt % t_size;
        if (!have_current_grad) {
            gr = load_bf16x2(grad_r + idx);
            gw = load_bf16x2(grad_w + idx);
            gk = load_bf16x2(grad_k + idx);
            gv = load_bf16x2(grad_v + idx);
            ga = load_bf16x2(grad_a + idx);
            gg = load_bf16x2(grad_g + idx);
        }

        __nv_bfloat162 next_gr = __floats2bfloat162_rn(0.0f, 0.0f);
        __nv_bfloat162 next_gw = __floats2bfloat162_rn(0.0f, 0.0f);
        __nv_bfloat162 next_gk = __floats2bfloat162_rn(0.0f, 0.0f);
        __nv_bfloat162 next_gv = __floats2bfloat162_rn(0.0f, 0.0f);
        __nv_bfloat162 next_ga = __floats2bfloat162_rn(0.0f, 0.0f);
        __nv_bfloat162 next_gg = __floats2bfloat162_rn(0.0f, 0.0f);
        bool have_next_grad = false;
        if (t + 1 < t_size) {
            int64_t next_idx = idx + c_size;
            next_gr = load_bf16x2(grad_r + next_idx);
            next_gw = load_bf16x2(grad_w + next_idx);
            next_gk = load_bf16x2(grad_k + next_idx);
            next_gv = load_bf16x2(grad_v + next_idx);
            next_ga = load_bf16x2(grad_a + next_idx);
            next_gg = load_bf16x2(grad_g + next_idx);
            have_next_grad = true;
        }

        __nv_bfloat162 dx_grad = __floats2bfloat162_rn(0.0f, 0.0f);
        dx_grad = __hadd2(dx_grad, __hmul2(gr, one_minus_pr));
        dx_grad = __hadd2(dx_grad, __hmul2(gw, one_minus_pw));
        dx_grad = __hadd2(dx_grad, __hmul2(gk, one_minus_pk));
        dx_grad = __hadd2(dx_grad, __hmul2(gv, one_minus_pv));
        dx_grad = __hadd2(dx_grad, __hmul2(ga, one_minus_pa));
        dx_grad = __hadd2(dx_grad, __hmul2(gg, one_minus_pg));
        if (have_next_grad) {
            dx_grad = __hadd2(dx_grad, __hmul2(next_gr, pr));
            dx_grad = __hadd2(dx_grad, __hmul2(next_gw, pw));
            dx_grad = __hadd2(dx_grad, __hmul2(next_gk, pk));
            dx_grad = __hadd2(dx_grad, __hmul2(next_gv, pv));
            dx_grad = __hadd2(dx_grad, __hmul2(next_ga, pa));
            dx_grad = __hadd2(dx_grad, __hmul2(next_gg, pg));
        }
        store_bf16x2(grad_x + idx, dx_grad);

        float2 x_now = __bfloat1622float2(load_bf16x2(x + idx));
        float2 x_prev = make_float2(0.0f, 0.0f);
        if (t > 0) {
            x_prev = (have_prev_x ? prev_x : __bfloat1622float2(load_bf16x2(x + idx - c_size)));
        }
        float dx0 = x_prev.x - x_now.x;
        float dx1 = x_prev.y - x_now.y;
        float2 fr = __bfloat1622float2(gr);
        float2 fw = __bfloat1622float2(gw);
        float2 fk = __bfloat1622float2(gk);
        float2 fv = __bfloat1622float2(gv);
        float2 fa = __bfloat1622float2(ga);
        float2 fg = __bfloat1622float2(gg);

        ar0 += fr.x * dx0; ar1 += fr.y * dx1;
        aw0 += fw.x * dx0; aw1 += fw.y * dx1;
        ak0 += fk.x * dx0; ak1 += fk.y * dx1;
        av0 += fv.x * dx0; av1 += fv.y * dx1;
        aa0 += fa.x * dx0; aa1 += fa.y * dx1;
        ag0 += fg.x * dx0; ag1 += fg.y * dx1;

        prev_x = x_now;
        have_prev_x = (t + 1 < t_size);
        gr = next_gr; gw = next_gw; gk = next_gk; gv = next_gv; ga = next_ga; gg = next_gg;
        have_current_grad = have_next_grad;
    }

    atomic_add_float2(grad_x_r + c, ar0, ar1);
    atomic_add_float2(grad_x_w + c, aw0, aw1);
    atomic_add_float2(grad_x_k + c, ak0, ak1);
    atomic_add_float2(grad_x_v + c, av0, av1);
    atomic_add_float2(grad_x_a + c, aa0, aa1);
    atomic_add_float2(grad_x_g + c, ag0, ag1);
}

__global__ void cast_float_to_bf16_vec2_kernel(
    const float* __restrict__ src,
    at::BFloat16* __restrict__ dst,
    int64_t c_size) {
    int64_t c_pair = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total_pairs = c_size / 2;
    if (c_pair >= total_pairs) {
        return;
    }
    int64_t c = c_pair * 2;
    store_bf16x2(dst + c, __floats2bfloat162_rn(src[c], src[c + 1]));
}

} // namespace

std::vector<torch::Tensor> tmix_mix6_forward_v5_cuda(
    torch::Tensor x,
    torch::Tensor x_r,
    torch::Tensor x_w,
    torch::Tensor x_k,
    torch::Tensor x_v,
    torch::Tensor x_a,
    torch::Tensor x_g) {
    auto out_r = torch::empty_like(x);
    auto out_w = torch::empty_like(x);
    auto out_k = torch::empty_like(x);
    auto out_v = torch::empty_like(x);
    auto out_a = torch::empty_like(x);
    auto out_g = torch::empty_like(x);
    const int threads = 256;
    const int64_t bt_size = x.size(0) * x.size(1);
    const int64_t c_size = x.size(2);
    auto stream = at::cuda::getCurrentCUDAStream();

    const int64_t total_pairs = bt_size * (c_size / 2);
    const int blocks = static_cast<int>(ceil_div(total_pairs, static_cast<int64_t>(threads)));
    tmix_mix6_forward_kernel<<<blocks, threads, 0, stream>>>(
        x.data_ptr<at::BFloat16>(),
        x_r.data_ptr<at::BFloat16>(),
        x_w.data_ptr<at::BFloat16>(),
        x_k.data_ptr<at::BFloat16>(),
        x_v.data_ptr<at::BFloat16>(),
        x_a.data_ptr<at::BFloat16>(),
        x_g.data_ptr<at::BFloat16>(),
        out_r.data_ptr<at::BFloat16>(),
        out_w.data_ptr<at::BFloat16>(),
        out_k.data_ptr<at::BFloat16>(),
        out_v.data_ptr<at::BFloat16>(),
        out_a.data_ptr<at::BFloat16>(),
        out_g.data_ptr<at::BFloat16>(),
        bt_size,
        x.size(1),
        c_size);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out_r, out_w, out_k, out_v, out_a, out_g};
}

std::vector<torch::Tensor> tmix_mix6_backward_v5_cuda(
    torch::Tensor grad_r,
    torch::Tensor grad_w,
    torch::Tensor grad_k,
    torch::Tensor grad_v,
    torch::Tensor grad_a,
    torch::Tensor grad_g,
    torch::Tensor x,
    torch::Tensor x_r,
    torch::Tensor x_w,
    torch::Tensor x_k,
    torch::Tensor x_v,
    torch::Tensor x_a,
    torch::Tensor x_g) {
    auto grad_x = torch::empty_like(x);
    auto grad_x_r = torch::empty({x.size(2)}, x.options());
    auto grad_x_w = torch::empty({x.size(2)}, x.options());
    auto grad_x_k = torch::empty({x.size(2)}, x.options());
    auto grad_x_v = torch::empty({x.size(2)}, x.options());
    auto grad_x_a = torch::empty({x.size(2)}, x.options());
    auto grad_x_g = torch::empty({x.size(2)}, x.options());

    auto fp32_opts = x.options().dtype(torch::kFloat);
    auto grad_x_r_fp32 = torch::zeros({x.size(2)}, fp32_opts);
    auto grad_x_w_fp32 = torch::zeros({x.size(2)}, fp32_opts);
    auto grad_x_k_fp32 = torch::zeros({x.size(2)}, fp32_opts);
    auto grad_x_v_fp32 = torch::zeros({x.size(2)}, fp32_opts);
    auto grad_x_a_fp32 = torch::zeros({x.size(2)}, fp32_opts);
    auto grad_x_g_fp32 = torch::zeros({x.size(2)}, fp32_opts);

    const int threads = 256;
    const int64_t bt_size = x.size(0) * x.size(1);
    const int64_t c_size = x.size(2);
    auto stream = at::cuda::getCurrentCUDAStream();

    dim3 fused_blocks(
        static_cast<unsigned int>(ceil_div(c_size / 2, static_cast<int64_t>(TMIX_PARAM_THREADS))),
        static_cast<unsigned int>(ceil_div(bt_size, static_cast<int64_t>(TMIX_PARAM_BT_TILE))),
        1);
    tmix_mix6_backward_fused_kernel_v5<<<fused_blocks, TMIX_PARAM_THREADS, 0, stream>>>(
        grad_r.data_ptr<at::BFloat16>(),
        grad_w.data_ptr<at::BFloat16>(),
        grad_k.data_ptr<at::BFloat16>(),
        grad_v.data_ptr<at::BFloat16>(),
        grad_a.data_ptr<at::BFloat16>(),
        grad_g.data_ptr<at::BFloat16>(),
        x.data_ptr<at::BFloat16>(),
        x_r.data_ptr<at::BFloat16>(),
        x_w.data_ptr<at::BFloat16>(),
        x_k.data_ptr<at::BFloat16>(),
        x_v.data_ptr<at::BFloat16>(),
        x_a.data_ptr<at::BFloat16>(),
        x_g.data_ptr<at::BFloat16>(),
        grad_x.data_ptr<at::BFloat16>(),
        grad_x_r_fp32.data_ptr<float>(),
        grad_x_w_fp32.data_ptr<float>(),
        grad_x_k_fp32.data_ptr<float>(),
        grad_x_v_fp32.data_ptr<float>(),
        grad_x_a_fp32.data_ptr<float>(),
        grad_x_g_fp32.data_ptr<float>(),
        bt_size,
        x.size(1),
        c_size);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const int cast_blocks = static_cast<int>(ceil_div(c_size / 2, static_cast<int64_t>(threads)));
    cast_float_to_bf16_vec2_kernel<<<cast_blocks, threads, 0, stream>>>(grad_x_r_fp32.data_ptr<float>(), grad_x_r.data_ptr<at::BFloat16>(), c_size);
    cast_float_to_bf16_vec2_kernel<<<cast_blocks, threads, 0, stream>>>(grad_x_w_fp32.data_ptr<float>(), grad_x_w.data_ptr<at::BFloat16>(), c_size);
    cast_float_to_bf16_vec2_kernel<<<cast_blocks, threads, 0, stream>>>(grad_x_k_fp32.data_ptr<float>(), grad_x_k.data_ptr<at::BFloat16>(), c_size);
    cast_float_to_bf16_vec2_kernel<<<cast_blocks, threads, 0, stream>>>(grad_x_v_fp32.data_ptr<float>(), grad_x_v.data_ptr<at::BFloat16>(), c_size);
    cast_float_to_bf16_vec2_kernel<<<cast_blocks, threads, 0, stream>>>(grad_x_a_fp32.data_ptr<float>(), grad_x_a.data_ptr<at::BFloat16>(), c_size);
    cast_float_to_bf16_vec2_kernel<<<cast_blocks, threads, 0, stream>>>(grad_x_g_fp32.data_ptr<float>(), grad_x_g.data_ptr<at::BFloat16>(), c_size);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {grad_x, grad_x_r, grad_x_w, grad_x_k, grad_x_v, grad_x_a, grad_x_g};
}
''',
          'cpp': r'''// ---------------------------------------------------------------------------------------------
// sow_tmix_mix6_bf16 -- bf16 build of rwkv7_tmix_mix6_bf16_v5.cpp
//
// Vendored from BlinkDL/RWKV-LM, RWKV-v7/train_temp/cuda/rwkv7_tmix_mix6_bf16_v5.cpp (Apache-2.0, see NOTICE).
// // Replaces in the sow block: xx = shift(x) - x and the six x_* mixes
//
// bf16 is the dtype upstream ships -- these kernels were written for it. The 2.1 tree previously
// ran an fp16 port of the same sources; that port was retired because fp16's 5-bit exponent cannot
// hold this model's residual stream (RUNS.md 8). bf16 carries fp32's 8-bit exponent, so the cmix
// / recurrence activation that overflowed fp16 cannot overflow here.
//
// Two deviations from upstream, both dtype-independent, carried over from the retired fp16 port:
//  1. atomic_add_float2() issues two component-wise atomics instead of one atomicAdd(float2*),
//     which CUDA only provides for sm_90+. Targets sm_86 (RTX 3060); sm_75 (T4) has no bf16 and
//     never loads this extension.
//  2. the recurrence `y` / `dy` stay fp32 (the post-recurrence activation), matching the Python
//     buffer contract of the fp32 reference arm.
//
// The registered library name is sow_tmix_mix6_bf16 (torch.ops symbols are global).
// ---------------------------------------------------------------------------------------------
#include <torch/extension.h>

#include <vector>

std::vector<torch::Tensor> tmix_mix6_forward_v5_cuda(
    torch::Tensor x,
    torch::Tensor x_r,
    torch::Tensor x_w,
    torch::Tensor x_k,
    torch::Tensor x_v,
    torch::Tensor x_a,
    torch::Tensor x_g);

std::vector<torch::Tensor> tmix_mix6_backward_v5_cuda(
    torch::Tensor grad_r,
    torch::Tensor grad_w,
    torch::Tensor grad_k,
    torch::Tensor grad_v,
    torch::Tensor grad_a,
    torch::Tensor grad_g,
    torch::Tensor x,
    torch::Tensor x_r,
    torch::Tensor x_w,
    torch::Tensor x_k,
    torch::Tensor x_v,
    torch::Tensor x_a,
    torch::Tensor x_g);

namespace {

void check_bf16_cuda(const torch::Tensor& x, const char* name) {
    TORCH_CHECK(x.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16, name, " must be bf16");
}

void check_vec(const torch::Tensor& x, int64_t c, const char* name) {
    TORCH_CHECK(x.dim() == 1, name, " must have shape [C]");
    TORCH_CHECK(x.size(0) == c, name, " shape mismatch");
}

} // namespace

std::vector<torch::Tensor> forward(
    torch::Tensor x,
    torch::Tensor x_r,
    torch::Tensor x_w,
    torch::Tensor x_k,
    torch::Tensor x_v,
    torch::Tensor x_a,
    torch::Tensor x_g) {
    check_bf16_cuda(x, "x");
    check_bf16_cuda(x_r, "x_r");
    check_bf16_cuda(x_w, "x_w");
    check_bf16_cuda(x_k, "x_k");
    check_bf16_cuda(x_v, "x_v");
    check_bf16_cuda(x_a, "x_a");
    check_bf16_cuda(x_g, "x_g");
    TORCH_CHECK(x.dim() == 3, "x must have shape [B, T, C]");
    int64_t c = x.size(2);
    TORCH_CHECK((c % 2) == 0, "tmix_mix6_v5 currently requires even C");
    check_vec(x_r, c, "x_r");
    check_vec(x_w, c, "x_w");
    check_vec(x_k, c, "x_k");
    check_vec(x_v, c, "x_v");
    check_vec(x_a, c, "x_a");
    check_vec(x_g, c, "x_g");
    return tmix_mix6_forward_v5_cuda(x, x_r, x_w, x_k, x_v, x_a, x_g);
}

std::vector<torch::Tensor> backward(
    torch::Tensor grad_r,
    torch::Tensor grad_w,
    torch::Tensor grad_k,
    torch::Tensor grad_v,
    torch::Tensor grad_a,
    torch::Tensor grad_g,
    torch::Tensor x,
    torch::Tensor x_r,
    torch::Tensor x_w,
    torch::Tensor x_k,
    torch::Tensor x_v,
    torch::Tensor x_a,
    torch::Tensor x_g) {
    check_bf16_cuda(grad_r, "grad_r");
    check_bf16_cuda(grad_w, "grad_w");
    check_bf16_cuda(grad_k, "grad_k");
    check_bf16_cuda(grad_v, "grad_v");
    check_bf16_cuda(grad_a, "grad_a");
    check_bf16_cuda(grad_g, "grad_g");
    check_bf16_cuda(x, "x");
    check_bf16_cuda(x_r, "x_r");
    check_bf16_cuda(x_w, "x_w");
    check_bf16_cuda(x_k, "x_k");
    check_bf16_cuda(x_v, "x_v");
    check_bf16_cuda(x_a, "x_a");
    check_bf16_cuda(x_g, "x_g");
    TORCH_CHECK(grad_r.sizes() == x.sizes(), "grad_r shape mismatch");
    TORCH_CHECK(grad_w.sizes() == x.sizes(), "grad_w shape mismatch");
    TORCH_CHECK(grad_k.sizes() == x.sizes(), "grad_k shape mismatch");
    TORCH_CHECK(grad_v.sizes() == x.sizes(), "grad_v shape mismatch");
    TORCH_CHECK(grad_a.sizes() == x.sizes(), "grad_a shape mismatch");
    TORCH_CHECK(grad_g.sizes() == x.sizes(), "grad_g shape mismatch");
    TORCH_CHECK((x.size(2) % 2) == 0, "tmix_mix6_v5 currently requires even C");
    return tmix_mix6_backward_v5_cuda(grad_r, grad_w, grad_k, grad_v, grad_a, grad_g, x, x_r, x_w, x_k, x_v, x_a, x_g);
}

TORCH_LIBRARY(sow_tmix_mix6_bf16, m) {
    m.def("forward(Tensor x, Tensor x_r, Tensor x_w, Tensor x_k, Tensor x_v, Tensor x_a, Tensor x_g) -> Tensor[]");
    m.def("backward(Tensor grad_r, Tensor grad_w, Tensor grad_k, Tensor grad_v, Tensor grad_a, Tensor grad_g, Tensor x, Tensor x_r, Tensor x_w, Tensor x_k, Tensor x_v, Tensor x_a, Tensor x_g) -> Tensor[]");
}

TORCH_LIBRARY_IMPL(sow_tmix_mix6_bf16, CUDA, m) {
    m.impl("forward", &forward);
    m.impl("backward", &backward);
}
'''},
    'sow_tmix_kk_pre_bf16': {'cu': r'''// ---------------------------------------------------------------------------------------------
// sow_tmix_kk_pre_bf16 -- bf16 build of rwkv7_tmix_kk_pre_bf16_v5.cu
//
// Vendored from BlinkDL/RWKV-LM, RWKV-v7/train_temp/cuda/rwkv7_tmix_kk_pre_bf16_v5.cu (Apache-2.0, see NOTICE).
// // Replaces in the sow block: kk = k*k_k, L2-normalise per head, k = k*(1+(a-1)*k_a)
//
// bf16 is the dtype upstream ships -- these kernels were written for it. The 2.1 tree previously
// ran an fp16 port of the same sources; that port was retired because fp16's 5-bit exponent cannot
// hold this model's residual stream (RUNS.md 8). bf16 carries fp32's 8-bit exponent, so the cmix
// / recurrence activation that overflowed fp16 cannot overflow here.
//
// Two deviations from upstream, both dtype-independent, carried over from the retired fp16 port:
//  1. atomic_add_float2() issues two component-wise atomics instead of one atomicAdd(float2*),
//     which CUDA only provides for sm_90+. Targets sm_86 (RTX 3060); sm_75 (T4) has no bf16 and
//     never loads this extension.
//  2. the recurrence `y` / `dy` stay fp32 (the post-recurrence activation), matching the Python
//     buffer contract of the fp32 reference arm.
//
// The registered library name is sow_tmix_kk_pre_bf16 (torch.ops symbols are global).
// ---------------------------------------------------------------------------------------------
#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <vector>

namespace {

constexpr float kNormalizeEps = 1.0e-12f;
constexpr float kInvNormalizeEps = 1.0e12f;
constexpr int kHeadSize = 64;
constexpr int kWarpsPerBlock = 4;

__device__ inline __nv_bfloat162 load_bf16x2(const at::BFloat16* ptr) {
    return *reinterpret_cast<const __nv_bfloat162*>(ptr);
}

__device__ inline void store_bf16x2(at::BFloat16* ptr, float x0, float x1) {
    *reinterpret_cast<__nv_bfloat162*>(ptr) = __floats2bfloat162_rn(x0, x1);
}

__device__ inline void store_bf16(at::BFloat16* ptr, float value) {
    *reinterpret_cast<__nv_bfloat16*>(ptr) = __float2bfloat16(value);
}

__device__ inline float warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ inline void atomic_add_float2(float* ptr, float x0, float x1) {
    atomicAdd(ptr, x0);
    atomicAdd(ptr + 1, x1);  // sm_90-only float2 overload: see the header note

}

inline int64_t ceil_div(int64_t n, int64_t d) {
    return (n + d - 1) / d;
}

__global__ void tmix_kk_pre_forward64_v5_kernel(
    const at::BFloat16* __restrict__ k,
    const at::BFloat16* __restrict__ k_k,
    const at::BFloat16* __restrict__ a,
    const at::BFloat16* __restrict__ k_a,
    at::BFloat16* __restrict__ new_k,
    at::BFloat16* __restrict__ neg_kk,
    at::BFloat16* __restrict__ kka,
    float* __restrict__ inv_d_out,
    int64_t bth_size,
    int64_t h_size) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t bth = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
    if (bth >= bth_size) {
        return;
    }

    const int64_t h = bth % h_size;
    const int64_t base = bth * kHeadSize;
    const int64_t c0 = h * kHeadSize;
    const int64_t idx = base + static_cast<int64_t>(lane) * 2;
    const int64_t c = c0 + static_cast<int64_t>(lane) * 2;

    const __nv_bfloat162 kv2 = load_bf16x2(k + idx);
    const __nv_bfloat162 kk_scale2 = load_bf16x2(k_k + c);
    const float kv0 = __low2float(kv2);
    const float kv1 = __high2float(kv2);
    const float ks0 = __low2float(kk_scale2);
    const float ks1 = __high2float(kk_scale2);
    const float u0 = kv0 * ks0;
    const float u1 = kv1 * ks1;

    float sum_sq = u0 * u0 + u1 * u1;
    sum_sq = warp_sum(sum_sq);
    const float total_sum_sq = __shfl_sync(0xffffffffu, sum_sq, 0);
    const float inv_d = 1.0f / fmaxf(sqrtf(total_sum_sq), kNormalizeEps);
    if (lane == 0) {
        inv_d_out[bth] = inv_d;
    }

    const __nv_bfloat162 av2 = load_bf16x2(a + idx);
    const __nv_bfloat162 ka_scale2 = load_bf16x2(k_a + c);
    const float av0 = __low2float(av2);
    const float av1 = __high2float(av2);
    const float ka0 = __low2float(ka_scale2);
    const float ka1 = __high2float(ka_scale2);
    const float kk0 = u0 * inv_d;
    const float kk1 = u1 * inv_d;

    store_bf16x2(new_k + idx, kv0 * fmaf(av0, ka0, 1.0f - ka0), kv1 * fmaf(av1, ka1, 1.0f - ka1));
    store_bf16x2(neg_kk + idx, -kk0, -kk1);
    store_bf16x2(kka + idx, kk0 * av0, kk1 * av1);
}

__global__ void tmix_kk_pre_backward64_v5_kernel(
    const at::BFloat16* __restrict__ grad_new_k,
    const at::BFloat16* __restrict__ grad_neg_kk,
    const at::BFloat16* __restrict__ grad_kka,
    const at::BFloat16* __restrict__ k,
    const at::BFloat16* __restrict__ k_k,
    const at::BFloat16* __restrict__ a,
    const at::BFloat16* __restrict__ k_a,
    const float* __restrict__ inv_d_buf,
    at::BFloat16* __restrict__ grad_k,
    float* __restrict__ grad_k_k,
    at::BFloat16* __restrict__ grad_a,
    float* __restrict__ grad_k_a,
    int64_t bth_size,
    int64_t h_size) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t bth = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
    if (bth >= bth_size) {
        return;
    }

    const int64_t h = bth % h_size;
    const int64_t base = bth * kHeadSize;
    const int64_t c0 = h * kHeadSize;
    const int64_t idx = base + static_cast<int64_t>(lane) * 2;
    const int64_t c = c0 + static_cast<int64_t>(lane) * 2;
    const float inv_d = inv_d_buf[bth];
    const bool use_norm_branch = inv_d < kInvNormalizeEps;

    const __nv_bfloat162 kv2 = load_bf16x2(k + idx);
    const __nv_bfloat162 kk_scale2 = load_bf16x2(k_k + c);
    const __nv_bfloat162 av2 = load_bf16x2(a + idx);
    const __nv_bfloat162 gneg_kk2 = load_bf16x2(grad_neg_kk + idx);
    const __nv_bfloat162 gkka2 = load_bf16x2(grad_kka + idx);
    const float kv0 = __low2float(kv2);
    const float kv1 = __high2float(kv2);
    const float ks0 = __low2float(kk_scale2);
    const float ks1 = __high2float(kk_scale2);
    const float av0 = __low2float(av2);
    const float av1 = __high2float(av2);
    const float kk0 = kv0 * ks0 * inv_d;
    const float kk1 = kv1 * ks1 * inv_d;
    const float gkka0 = __low2float(gkka2);
    const float gkka1 = __high2float(gkka2);
    const float gkk_total0 = -__low2float(gneg_kk2) + gkka0 * av0;
    const float gkk_total1 = -__high2float(gneg_kk2) + gkka1 * av1;

    float dot = gkk_total0 * kk0 + gkk_total1 * kk1;
    dot = warp_sum(dot);
    const float dot_total = __shfl_sync(0xffffffffu, dot, 0);

    const __nv_bfloat162 ka_scale2 = load_bf16x2(k_a + c);
    const __nv_bfloat162 gnew2 = load_bf16x2(grad_new_k + idx);
    const float ka0 = __low2float(ka_scale2);
    const float ka1 = __high2float(ka_scale2);
    const float gnew0 = __low2float(gnew2);
    const float gnew1 = __high2float(gnew2);

    float gu0 = gkk_total0 * inv_d;
    float gu1 = gkk_total1 * inv_d;
    if (use_norm_branch) {
        gu0 = (gkk_total0 - kk0 * dot_total) * inv_d;
        gu1 = (gkk_total1 - kk1 * dot_total) * inv_d;
    }

    const float scale0 = fmaf(av0, ka0, 1.0f - ka0);
    const float scale1 = fmaf(av1, ka1, 1.0f - ka1);
    store_bf16x2(grad_k + idx, gnew0 * scale0 + gu0 * ks0, gnew1 * scale1 + gu1 * ks1);
    store_bf16x2(grad_a + idx, gnew0 * kv0 * ka0 + gkka0 * kk0, gnew1 * kv1 * ka1 + gkka1 * kk1);
    atomic_add_float2(grad_k_k + c, gu0 * kv0, gu1 * kv1);
    atomic_add_float2(grad_k_a + c, gnew0 * kv0 * (av0 - 1.0f), gnew1 * kv1 * (av1 - 1.0f));
}

__global__ void cast_float_to_bf16_kernel(
    const float* __restrict__ src,
    at::BFloat16* __restrict__ dst,
    int64_t size) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size) {
        return;
    }
    store_bf16(dst + idx, src[idx]);
}

} // namespace

std::vector<torch::Tensor> tmix_kk_pre_v5_forward_cuda(
    torch::Tensor k,
    torch::Tensor k_k,
    torch::Tensor a,
    torch::Tensor k_a,
    int64_t head_size) {
    (void)head_size;
    auto new_k = torch::empty_like(k);
    auto neg_kk = torch::empty_like(k);
    auto kka = torch::empty_like(k);
    auto inv_d = torch::empty({k.size(0), k.size(1), k.size(2) / kHeadSize}, k.options().dtype(torch::kFloat32));

    const int64_t bth_size = k.size(0) * k.size(1) * (k.size(2) / kHeadSize);
    const int blocks = static_cast<int>(ceil_div(bth_size, static_cast<int64_t>(kWarpsPerBlock)));
    auto stream = at::cuda::getCurrentCUDAStream();
    tmix_kk_pre_forward64_v5_kernel<<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
        k.data_ptr<at::BFloat16>(),
        k_k.data_ptr<at::BFloat16>(),
        a.data_ptr<at::BFloat16>(),
        k_a.data_ptr<at::BFloat16>(),
        new_k.data_ptr<at::BFloat16>(),
        neg_kk.data_ptr<at::BFloat16>(),
        kka.data_ptr<at::BFloat16>(),
        inv_d.data_ptr<float>(),
        bth_size,
        k.size(2) / kHeadSize);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {new_k, neg_kk, kka, inv_d};
}

std::vector<torch::Tensor> tmix_kk_pre_v5_backward_cuda(
    torch::Tensor grad_new_k,
    torch::Tensor grad_neg_kk,
    torch::Tensor grad_kka,
    torch::Tensor k,
    torch::Tensor k_k,
    torch::Tensor a,
    torch::Tensor k_a,
    torch::Tensor inv_d,
    int64_t head_size) {
    (void)head_size;
    auto grad_k = torch::empty_like(k);
    auto grad_a = torch::empty_like(a);
    auto grad_k_k_fp32 = torch::zeros({k.size(2)}, k.options().dtype(torch::kFloat32));
    auto grad_k_a_fp32 = torch::zeros({k.size(2)}, k.options().dtype(torch::kFloat32));
    auto grad_k_k = torch::empty_like(k_k);
    auto grad_k_a = torch::empty_like(k_a);

    const int64_t c_size = k.size(2);
    const int64_t h_size = c_size / kHeadSize;
    const int64_t bth_size = k.size(0) * k.size(1) * h_size;
    const int blocks = static_cast<int>(ceil_div(bth_size, static_cast<int64_t>(kWarpsPerBlock)));
    auto stream = at::cuda::getCurrentCUDAStream();
    tmix_kk_pre_backward64_v5_kernel<<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
        grad_new_k.data_ptr<at::BFloat16>(),
        grad_neg_kk.data_ptr<at::BFloat16>(),
        grad_kka.data_ptr<at::BFloat16>(),
        k.data_ptr<at::BFloat16>(),
        k_k.data_ptr<at::BFloat16>(),
        a.data_ptr<at::BFloat16>(),
        k_a.data_ptr<at::BFloat16>(),
        inv_d.data_ptr<float>(),
        grad_k.data_ptr<at::BFloat16>(),
        grad_k_k_fp32.data_ptr<float>(),
        grad_a.data_ptr<at::BFloat16>(),
        grad_k_a_fp32.data_ptr<float>(),
        bth_size,
        h_size);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    constexpr int threads = 256;
    const int cast_blocks = static_cast<int>(ceil_div(c_size, static_cast<int64_t>(threads)));
    cast_float_to_bf16_kernel<<<cast_blocks, threads, 0, stream>>>(
        grad_k_k_fp32.data_ptr<float>(),
        grad_k_k.data_ptr<at::BFloat16>(),
        c_size);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    cast_float_to_bf16_kernel<<<cast_blocks, threads, 0, stream>>>(
        grad_k_a_fp32.data_ptr<float>(),
        grad_k_a.data_ptr<at::BFloat16>(),
        c_size);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {grad_k, grad_k_k, grad_a, grad_k_a};
}
''',
          'cpp': r'''// ---------------------------------------------------------------------------------------------
// sow_tmix_kk_pre_bf16 -- bf16 build of rwkv7_tmix_kk_pre_bf16_v5.cpp
//
// Vendored from BlinkDL/RWKV-LM, RWKV-v7/train_temp/cuda/rwkv7_tmix_kk_pre_bf16_v5.cpp (Apache-2.0, see NOTICE).
// // Replaces in the sow block: kk = k*k_k, L2-normalise per head, k = k*(1+(a-1)*k_a)
//
// bf16 is the dtype upstream ships -- these kernels were written for it. The 2.1 tree previously
// ran an fp16 port of the same sources; that port was retired because fp16's 5-bit exponent cannot
// hold this model's residual stream (RUNS.md 8). bf16 carries fp32's 8-bit exponent, so the cmix
// / recurrence activation that overflowed fp16 cannot overflow here.
//
// Two deviations from upstream, both dtype-independent, carried over from the retired fp16 port:
//  1. atomic_add_float2() issues two component-wise atomics instead of one atomicAdd(float2*),
//     which CUDA only provides for sm_90+. Targets sm_86 (RTX 3060); sm_75 (T4) has no bf16 and
//     never loads this extension.
//  2. the recurrence `y` / `dy` stay fp32 (the post-recurrence activation), matching the Python
//     buffer contract of the fp32 reference arm.
//
// The registered library name is sow_tmix_kk_pre_bf16 (torch.ops symbols are global).
// ---------------------------------------------------------------------------------------------
#include <torch/extension.h>

#include <vector>

std::vector<torch::Tensor> tmix_kk_pre_v5_forward_cuda(
    torch::Tensor k,
    torch::Tensor k_k,
    torch::Tensor a,
    torch::Tensor k_a,
    int64_t head_size);

std::vector<torch::Tensor> tmix_kk_pre_v5_backward_cuda(
    torch::Tensor grad_new_k,
    torch::Tensor grad_neg_kk,
    torch::Tensor grad_kka,
    torch::Tensor k,
    torch::Tensor k_k,
    torch::Tensor a,
    torch::Tensor k_a,
    torch::Tensor inv_d,
    int64_t head_size);

namespace {

void check_bf16_cuda(const torch::Tensor& x, const char* name) {
    TORCH_CHECK(x.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16, name, " must be bf16");
}

void check_f32_cuda(const torch::Tensor& x, const char* name) {
    TORCH_CHECK(x.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, name, " must be fp32");
}

void check_vec(const torch::Tensor& x, int64_t c, const char* name) {
    TORCH_CHECK(x.dim() == 1, name, " must have shape [C]");
    TORCH_CHECK(x.size(0) == c, name, " shape mismatch");
}

void check_common(
    const torch::Tensor& k,
    const torch::Tensor& k_k,
    const torch::Tensor& a,
    const torch::Tensor& k_a,
    int64_t head_size) {
    check_bf16_cuda(k, "k");
    check_bf16_cuda(k_k, "k_k");
    check_bf16_cuda(a, "a");
    check_bf16_cuda(k_a, "k_a");
    TORCH_CHECK(k.dim() == 3, "k must have shape [B, T, C]");
    TORCH_CHECK(a.sizes() == k.sizes(), "a shape mismatch");
    const int64_t c = k.size(2);
    check_vec(k_k, c, "k_k");
    check_vec(k_a, c, "k_a");
    TORCH_CHECK(head_size == 64, "tmix_kk_pre_bf16_v5 currently requires head_size=64");
    TORCH_CHECK(c % head_size == 0, "C must be divisible by head_size");
}

} // namespace

std::vector<torch::Tensor> tmix_kk_pre_v5_forward(
    torch::Tensor k,
    torch::Tensor k_k,
    torch::Tensor a,
    torch::Tensor k_a,
    int64_t head_size) {
    check_common(k, k_k, a, k_a, head_size);
    return tmix_kk_pre_v5_forward_cuda(k, k_k, a, k_a, head_size);
}

std::vector<torch::Tensor> tmix_kk_pre_v5_backward(
    torch::Tensor grad_new_k,
    torch::Tensor grad_neg_kk,
    torch::Tensor grad_kka,
    torch::Tensor k,
    torch::Tensor k_k,
    torch::Tensor a,
    torch::Tensor k_a,
    torch::Tensor inv_d,
    int64_t head_size) {
    check_bf16_cuda(grad_new_k, "grad_new_k");
    check_bf16_cuda(grad_neg_kk, "grad_neg_kk");
    check_bf16_cuda(grad_kka, "grad_kka");
    check_common(k, k_k, a, k_a, head_size);
    check_f32_cuda(inv_d, "inv_d");
    TORCH_CHECK(grad_new_k.sizes() == k.sizes(), "grad_new_k shape mismatch");
    TORCH_CHECK(grad_neg_kk.sizes() == k.sizes(), "grad_neg_kk shape mismatch");
    TORCH_CHECK(grad_kka.sizes() == k.sizes(), "grad_kka shape mismatch");
    TORCH_CHECK(inv_d.dim() == 3, "inv_d must have shape [B, T, H]");
    TORCH_CHECK(
        inv_d.size(0) == k.size(0) && inv_d.size(1) == k.size(1) && inv_d.size(2) == k.size(2) / head_size,
        "inv_d shape mismatch");
    return tmix_kk_pre_v5_backward_cuda(
        grad_new_k, grad_neg_kk, grad_kka, k, k_k, a, k_a, inv_d, head_size);
}

TORCH_LIBRARY(sow_tmix_kk_pre_bf16, m) {
    m.def("forward(Tensor k, Tensor k_k, Tensor a, Tensor k_a, int head_size) -> Tensor[]");
    m.def("backward(Tensor grad_new_k, Tensor grad_neg_kk, Tensor grad_kka, Tensor k, Tensor k_k, Tensor a, Tensor k_a, Tensor inv_d, int head_size) -> Tensor[]");
}

TORCH_LIBRARY_IMPL(sow_tmix_kk_pre_bf16, CUDA, m) {
    m.impl("forward", &tmix_kk_pre_v5_forward);
    m.impl("backward", &tmix_kk_pre_v5_backward);
}
'''},
    'sow_tmix_lnx_rkvres_xg_bf16': {'cu': r'''// ---------------------------------------------------------------------------------------------
// sow_tmix_lnx_rkvres_xg_bf16 -- bf16 build of rwkv7_tmix_lnx_rkvres_xg_bf16_v1.cu
//
// Vendored from BlinkDL/RWKV-LM, RWKV-v7/train_temp/cuda/rwkv7_tmix_lnx_rkvres_xg_bf16_v1.cu (Apache-2.0, see NOTICE).
// // Replaces in the sow block: ln_x (GroupNorm) + the r_k term + x*g, fused
//
// bf16 is the dtype upstream ships -- these kernels were written for it. The 2.1 tree previously
// ran an fp16 port of the same sources; that port was retired because fp16's 5-bit exponent cannot
// hold this model's residual stream (RUNS.md 8). bf16 carries fp32's 8-bit exponent, so the cmix
// / recurrence activation that overflowed fp16 cannot overflow here.
//
// Two deviations from upstream, both dtype-independent, carried over from the retired fp16 port:
//  1. atomic_add_float2() issues two component-wise atomics instead of one atomicAdd(float2*),
//     which CUDA only provides for sm_90+. Targets sm_86 (RTX 3060); sm_75 (T4) has no bf16 and
//     never loads this extension.
//  2. the recurrence `y` / `dy` stay fp32 (the post-recurrence activation), matching the Python
//     buffer contract of the fp32 reference arm.
//
// The registered library name is sow_tmix_lnx_rkvres_xg_bf16 (torch.ops symbols are global).
// ---------------------------------------------------------------------------------------------
#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <vector>

namespace {

constexpr int kHeadSize = 64;
constexpr int kWarpSize = 32;
#ifndef TMIX_LNX_RKVRES_XG_ROWS_PER_BLOCK
#define TMIX_LNX_RKVRES_XG_ROWS_PER_BLOCK 16
#endif
constexpr int kRowsPerBlock = TMIX_LNX_RKVRES_XG_ROWS_PER_BLOCK;
constexpr int kThreads = kWarpSize * kRowsPerBlock;
constexpr float kLnXEps = 64e-5f;

__device__ inline __nv_bfloat162 load_bf16x2(const at::BFloat16* ptr) {
    return *reinterpret_cast<const __nv_bfloat162*>(ptr);
}

__device__ inline void store_bf16(at::BFloat16* ptr, float value) {
    *reinterpret_cast<__nv_bfloat16*>(ptr) = __float2bfloat16(value);
}

__device__ inline void store_bf16x2(at::BFloat16* ptr, float v0, float v1) {
    *reinterpret_cast<__nv_bfloat162*>(ptr) = __floats2bfloat162_rn(v0, v1);
}

__device__ inline float warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

inline int64_t ceil_div(int64_t n, int64_t d) {
    return (n + d - 1) / d;
}

__global__ void tmix_lnx_rkvres_xg_v1_forward_kernel(
    const float* __restrict__ x,
    const at::BFloat16* __restrict__ r,
    const at::BFloat16* __restrict__ k,
    const at::BFloat16* __restrict__ v,
    const at::BFloat16* __restrict__ r_k,
    const at::BFloat16* __restrict__ weight,
    const at::BFloat16* __restrict__ bias,
    const at::BFloat16* __restrict__ g,
    at::BFloat16* __restrict__ xg,
    float* __restrict__ mean,
    float* __restrict__ rstd,
    int64_t ngroups,
    int64_t nrows) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t group = static_cast<int64_t>(blockIdx.x);
    const int64_t row = static_cast<int64_t>(blockIdx.y) * kRowsPerBlock + warp;
    if (row >= nrows) {
        return;
    }

    const int64_t c0 = group * kHeadSize;
    const int64_t base = row * (ngroups * kHeadSize) + c0;
    const int64_t idx = base + static_cast<int64_t>(lane) * 2;
    const int64_t c = c0 + static_cast<int64_t>(lane) * 2;
    const int64_t ng = row * ngroups + group;

    const float x0 = x[idx];
    const float x1 = x[idx + 1];

    float sum = warp_sum(x0 + x1);
    const float mean_val = __shfl_sync(0xffffffffu, sum, 0) * (1.0f / kHeadSize);

    const float d0 = x0 - mean_val;
    const float d1 = x1 - mean_val;
    float sq = warp_sum(d0 * d0 + d1 * d1);
    const float var_val = __shfl_sync(0xffffffffu, sq, 0) * (1.0f / kHeadSize);
    const float rstd_val = rsqrtf(var_val + kLnXEps);

    const __nv_bfloat162 rv2 = load_bf16x2(r + idx);
    const __nv_bfloat162 kv2 = load_bf16x2(k + idx);
    const __nv_bfloat162 rk2 = load_bf16x2(r_k + c);
    float scale_sum =
        __low2float(rv2) * __low2float(kv2) * __low2float(rk2) +
        __high2float(rv2) * __high2float(kv2) * __high2float(rk2);
    scale_sum = warp_sum(scale_sum);
    const float scale_val = __shfl_sync(0xffffffffu, scale_sum, 0);

    if (lane == 0) {
        mean[ng] = mean_val;
        rstd[ng] = rstd_val;
    }

    const __nv_bfloat162 vv2 = load_bf16x2(v + idx);
    const __nv_bfloat162 w2 = load_bf16x2(weight + c);
    const __nv_bfloat162 b2 = load_bf16x2(bias + c);
    const __nv_bfloat162 g2 = load_bf16x2(g + idx);
    const float y0 = d0 * rstd_val * __low2float(w2) + __low2float(b2) + scale_val * __low2float(vv2);
    const float y1 = d1 * rstd_val * __high2float(w2) + __high2float(b2) + scale_val * __high2float(vv2);
    store_bf16x2(xg + idx, y0 * __low2float(g2), y1 * __high2float(g2));
}

__global__ void tmix_lnx_rkvres_xg_v1_backward_kernel(
    const at::BFloat16* __restrict__ grad_xg,
    const float* __restrict__ x,
    const at::BFloat16* __restrict__ r,
    const at::BFloat16* __restrict__ k,
    const at::BFloat16* __restrict__ v,
    const at::BFloat16* __restrict__ r_k,
    const at::BFloat16* __restrict__ weight,
    const at::BFloat16* __restrict__ bias,
    const at::BFloat16* __restrict__ g,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    float* __restrict__ grad_x,
    at::BFloat16* __restrict__ grad_r,
    at::BFloat16* __restrict__ grad_k,
    at::BFloat16* __restrict__ grad_v,
    float* __restrict__ grad_r_k,
    float* __restrict__ grad_weight,
    float* __restrict__ grad_bias,
    at::BFloat16* __restrict__ grad_g,
    int64_t ngroups,
    int64_t nrows) {
    __shared__ float s_gw0[kRowsPerBlock][kWarpSize];
    __shared__ float s_gw1[kRowsPerBlock][kWarpSize];
    __shared__ float s_gb0[kRowsPerBlock][kWarpSize];
    __shared__ float s_gb1[kRowsPerBlock][kWarpSize];
    __shared__ float s_grk0[kRowsPerBlock][kWarpSize];
    __shared__ float s_grk1[kRowsPerBlock][kWarpSize];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t group = static_cast<int64_t>(blockIdx.x);
    const int64_t row = static_cast<int64_t>(blockIdx.y) * kRowsPerBlock + warp;
    const bool valid = row < nrows;

    const int64_t c0 = group * kHeadSize;
    const int64_t c = c0 + static_cast<int64_t>(lane) * 2;
    const int64_t ng = row * ngroups + group;
    const int64_t base = row * (ngroups * kHeadSize) + c0;
    const int64_t idx = base + static_cast<int64_t>(lane) * 2;

    float gw0 = 0.0f;
    float gw1 = 0.0f;
    float gb0 = 0.0f;
    float gb1 = 0.0f;
    float grk0 = 0.0f;
    float grk1 = 0.0f;

    if (valid) {
        const float mean_val = mean[ng];
        const float rstd_val = rstd[ng];

        const __nv_bfloat162 gxg2 = load_bf16x2(grad_xg + idx);
        const __nv_bfloat162 g2 = load_bf16x2(g + idx);
        const __nv_bfloat162 w2 = load_bf16x2(weight + c);
        const __nv_bfloat162 b2 = load_bf16x2(bias + c);
        const __nv_bfloat162 vv2 = load_bf16x2(v + idx);

        const float x0 = x[idx];
        const float x1 = x[idx + 1];
        const float gxg0 = __low2float(gxg2);
        const float gxg1 = __high2float(gxg2);
        const float g0 = __low2float(g2);
        const float g1 = __high2float(g2);
        const float gy0 = gxg0 * g0;
        const float gy1 = gxg1 * g1;
        const float w0 = __low2float(w2);
        const float w1 = __high2float(w2);
        const float xhat0 = (x0 - mean_val) * rstd_val;
        const float xhat1 = (x1 - mean_val) * rstd_val;
        const float dxhat0 = gy0 * w0;
        const float dxhat1 = gy1 * w1;

        float total_dxhat = warp_sum(dxhat0 + dxhat1);
        float total_dxhat_xhat = warp_sum(dxhat0 * xhat0 + dxhat1 * xhat1);
        total_dxhat = __shfl_sync(0xffffffffu, total_dxhat, 0);
        total_dxhat_xhat = __shfl_sync(0xffffffffu, total_dxhat_xhat, 0);
        const float inv_m = 1.0f / kHeadSize;

        const float gx0 = (dxhat0 - total_dxhat * inv_m - xhat0 * total_dxhat_xhat * inv_m) * rstd_val;
        const float gx1 = (dxhat1 - total_dxhat * inv_m - xhat1 * total_dxhat_xhat * inv_m) * rstd_val;
        grad_x[idx] = gx0;
        grad_x[idx + 1] = gx1;

        gw0 = gy0 * xhat0;
        gw1 = gy1 * xhat1;
        gb0 = gy0;
        gb1 = gy1;

        const __nv_bfloat162 rv2 = load_bf16x2(r + idx);
        const __nv_bfloat162 kv2 = load_bf16x2(k + idx);
        const __nv_bfloat162 rk2 = load_bf16x2(r_k + c);
        const float r0 = __low2float(rv2);
        const float r1 = __high2float(rv2);
        const float k0 = __low2float(kv2);
        const float k1 = __high2float(kv2);
        const float rk0 = __low2float(rk2);
        const float rk1 = __high2float(rk2);

        float scale_sum = r0 * k0 * rk0 + r1 * k1 * rk1;
        scale_sum = warp_sum(scale_sum);
        const float scale_val = __shfl_sync(0xffffffffu, scale_sum, 0);

        const float v0 = __low2float(vv2);
        const float v1 = __high2float(vv2);
        const float q = __shfl_sync(0xffffffffu, warp_sum(gy0 * v0 + gy1 * v1), 0);
        store_bf16x2(grad_v + idx, gy0 * scale_val, gy1 * scale_val);
        store_bf16x2(grad_r + idx, q * k0 * rk0, q * k1 * rk1);
        store_bf16x2(grad_k + idx, q * r0 * rk0, q * r1 * rk1);

        const float y0 = xhat0 * w0 + __low2float(b2) + scale_val * v0;
        const float y1 = xhat1 * w1 + __high2float(b2) + scale_val * v1;
        store_bf16x2(grad_g + idx, gxg0 * y0, gxg1 * y1);

        grk0 = q * r0 * k0;
        grk1 = q * r1 * k1;
    }

    s_gw0[warp][lane] = gw0;
    s_gw1[warp][lane] = gw1;
    s_gb0[warp][lane] = gb0;
    s_gb1[warp][lane] = gb1;
    s_grk0[warp][lane] = grk0;
    s_grk1[warp][lane] = grk1;
    __syncthreads();

    if (warp == 0) {
        float sum_gw0 = 0.0f;
        float sum_gw1 = 0.0f;
        float sum_gb0 = 0.0f;
        float sum_gb1 = 0.0f;
        float sum_grk0 = 0.0f;
        float sum_grk1 = 0.0f;
#pragma unroll
        for (int w = 0; w < kRowsPerBlock; ++w) {
            sum_gw0 += s_gw0[w][lane];
            sum_gw1 += s_gw1[w][lane];
            sum_gb0 += s_gb0[w][lane];
            sum_gb1 += s_gb1[w][lane];
            sum_grk0 += s_grk0[w][lane];
            sum_grk1 += s_grk1[w][lane];
        }
        atomicAdd(grad_weight + c + 0, sum_gw0);
        atomicAdd(grad_weight + c + 1, sum_gw1);
        atomicAdd(grad_bias + c + 0, sum_gb0);
        atomicAdd(grad_bias + c + 1, sum_gb1);
        atomicAdd(grad_r_k + c + 0, sum_grk0);
        atomicAdd(grad_r_k + c + 1, sum_grk1);
    }
}

__global__ void cast_float_to_bf16_kernel(
    const float* __restrict__ src,
    at::BFloat16* __restrict__ dst,
    int64_t size) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size) {
        return;
    }
    store_bf16(dst + idx, src[idx]);
}

} // namespace

std::vector<torch::Tensor> tmix_lnx_rkvres_xg_v1_forward_cuda(
    torch::Tensor x,
    torch::Tensor r,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor r_k,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor g) {
    // x is fp32 (it comes straight out of the recurrence) but xg is the post-GroupNorm activation,
    // which is bounded, so it stays bf16.
    auto xg = torch::empty(x.sizes(), x.options().dtype(at::kBFloat16));
    const int64_t b = x.size(0);
    const int64_t t = x.size(1);
    const int64_t c = x.size(2);
    const int64_t ngroups = c / kHeadSize;
    auto mean = torch::empty({b, t, ngroups}, x.options().dtype(torch::kFloat32));
    auto rstd = torch::empty({b, t, ngroups}, x.options().dtype(torch::kFloat32));

    auto stream = at::cuda::getCurrentCUDAStream();
    const dim3 blocks(static_cast<unsigned int>(ngroups), static_cast<unsigned int>(ceil_div(b * t, static_cast<int64_t>(kRowsPerBlock))));
    tmix_lnx_rkvres_xg_v1_forward_kernel<<<blocks, kThreads, 0, stream>>>(
        x.data_ptr<float>(),
        r.data_ptr<at::BFloat16>(),
        k.data_ptr<at::BFloat16>(),
        v.data_ptr<at::BFloat16>(),
        r_k.data_ptr<at::BFloat16>(),
        weight.data_ptr<at::BFloat16>(),
        bias.data_ptr<at::BFloat16>(),
        g.data_ptr<at::BFloat16>(),
        xg.data_ptr<at::BFloat16>(),
        mean.data_ptr<float>(),
        rstd.data_ptr<float>(),
        ngroups,
        b * t);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {xg, mean, rstd};
}

std::vector<torch::Tensor> tmix_lnx_rkvres_xg_v1_backward_cuda(
    torch::Tensor grad_xg,
    torch::Tensor x,
    torch::Tensor r,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor r_k,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor g,
    torch::Tensor mean,
    torch::Tensor rstd) {
    auto grad_x = torch::empty_like(x);
    auto grad_r = torch::empty_like(r);
    auto grad_k = torch::empty_like(k);
    auto grad_v = torch::empty_like(v);
    auto grad_g = torch::empty_like(g);
    auto grad_r_k_fp32 = torch::zeros({r_k.size(0), r_k.size(1)}, r_k.options().dtype(torch::kFloat32));
    auto grad_weight_fp32 = torch::zeros({x.size(2)}, x.options().dtype(torch::kFloat32));
    auto grad_bias_fp32 = torch::zeros({x.size(2)}, x.options().dtype(torch::kFloat32));
    auto grad_r_k = torch::empty_like(r_k);
    auto grad_weight = torch::empty_like(weight);
    auto grad_bias = torch::empty_like(weight);

    const int64_t b = x.size(0);
    const int64_t t = x.size(1);
    const int64_t c = x.size(2);
    const int64_t nrows = b * t;
    const int64_t ngroups = c / kHeadSize;
    auto stream = at::cuda::getCurrentCUDAStream();
    const dim3 blocks(static_cast<unsigned int>(ngroups), static_cast<unsigned int>(ceil_div(nrows, static_cast<int64_t>(kRowsPerBlock))));
    tmix_lnx_rkvres_xg_v1_backward_kernel<<<blocks, kThreads, 0, stream>>>(
        grad_xg.data_ptr<at::BFloat16>(),
        x.data_ptr<float>(),
        r.data_ptr<at::BFloat16>(),
        k.data_ptr<at::BFloat16>(),
        v.data_ptr<at::BFloat16>(),
        r_k.data_ptr<at::BFloat16>(),
        weight.data_ptr<at::BFloat16>(),
        bias.data_ptr<at::BFloat16>(),
        g.data_ptr<at::BFloat16>(),
        mean.data_ptr<float>(),
        rstd.data_ptr<float>(),
        grad_x.data_ptr<float>(),
        grad_r.data_ptr<at::BFloat16>(),
        grad_k.data_ptr<at::BFloat16>(),
        grad_v.data_ptr<at::BFloat16>(),
        grad_r_k_fp32.data_ptr<float>(),
        grad_weight_fp32.data_ptr<float>(),
        grad_bias_fp32.data_ptr<float>(),
        grad_g.data_ptr<at::BFloat16>(),
        ngroups,
        nrows);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const int threads = 256;
    const int blocks_c = static_cast<int>(ceil_div(c, static_cast<int64_t>(threads)));
    const int blocks_rk = static_cast<int>(ceil_div(r_k.numel(), static_cast<int64_t>(threads)));
    cast_float_to_bf16_kernel<<<blocks_rk, threads, 0, stream>>>(
        grad_r_k_fp32.data_ptr<float>(),
        grad_r_k.data_ptr<at::BFloat16>(),
        r_k.numel());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    cast_float_to_bf16_kernel<<<blocks_c, threads, 0, stream>>>(
        grad_weight_fp32.data_ptr<float>(),
        grad_weight.data_ptr<at::BFloat16>(),
        c);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    cast_float_to_bf16_kernel<<<blocks_c, threads, 0, stream>>>(
        grad_bias_fp32.data_ptr<float>(),
        grad_bias.data_ptr<at::BFloat16>(),
        c);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {grad_x, grad_r, grad_k, grad_v, grad_r_k, grad_weight, grad_bias, grad_g};
}
''',
          'cpp': r'''// ---------------------------------------------------------------------------------------------
// sow_tmix_lnx_rkvres_xg_bf16 -- bf16 build of rwkv7_tmix_lnx_rkvres_xg_bf16_v1.cpp
//
// Vendored from BlinkDL/RWKV-LM, RWKV-v7/train_temp/cuda/rwkv7_tmix_lnx_rkvres_xg_bf16_v1.cpp (Apache-2.0, see NOTICE).
// // Replaces in the sow block: ln_x (GroupNorm) + the r_k term + x*g, fused
//
// bf16 is the dtype upstream ships -- these kernels were written for it. The 2.1 tree previously
// ran an fp16 port of the same sources; that port was retired because fp16's 5-bit exponent cannot
// hold this model's residual stream (RUNS.md 8). bf16 carries fp32's 8-bit exponent, so the cmix
// / recurrence activation that overflowed fp16 cannot overflow here.
//
// Two deviations from upstream, both dtype-independent, carried over from the retired fp16 port:
//  1. atomic_add_float2() issues two component-wise atomics instead of one atomicAdd(float2*),
//     which CUDA only provides for sm_90+. Targets sm_86 (RTX 3060); sm_75 (T4) has no bf16 and
//     never loads this extension.
//  2. the recurrence `y` / `dy` stay fp32 (the post-recurrence activation), matching the Python
//     buffer contract of the fp32 reference arm.
//
// The registered library name is sow_tmix_lnx_rkvres_xg_bf16 (torch.ops symbols are global).
// ---------------------------------------------------------------------------------------------
#include <torch/extension.h>

#include <vector>

std::vector<torch::Tensor> tmix_lnx_rkvres_xg_v1_forward_cuda(
    torch::Tensor x,
    torch::Tensor r,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor r_k,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor g);

std::vector<torch::Tensor> tmix_lnx_rkvres_xg_v1_backward_cuda(
    torch::Tensor grad_xg,
    torch::Tensor x,
    torch::Tensor r,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor r_k,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor g,
    torch::Tensor mean,
    torch::Tensor rstd);

namespace {

constexpr int64_t kHeadSize = 64;

void check_bf16_cuda(const torch::Tensor& x, const char* name) {
    TORCH_CHECK(x.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16, name, " must be bf16");
}

void check_f32_cuda(const torch::Tensor& x, const char* name) {
    TORCH_CHECK(x.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, name, " must be fp32");
}

void check_vec(const torch::Tensor& x, int64_t c, const char* name) {
    TORCH_CHECK(x.dim() == 1, name, " must have shape [C]");
    TORCH_CHECK(x.size(0) == c, name, " shape mismatch");
}

void check_common_inputs(
    const torch::Tensor& x,
    const torch::Tensor& r,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& r_k,
    const torch::Tensor& weight,
    const torch::Tensor& bias,
    const torch::Tensor& g) {
    check_f32_cuda(x, "x");
    check_bf16_cuda(r, "r");
    check_bf16_cuda(k, "k");
    check_bf16_cuda(v, "v");
    check_bf16_cuda(r_k, "r_k");
    check_bf16_cuda(weight, "weight");
    check_bf16_cuda(bias, "bias");
    check_bf16_cuda(g, "g");
    TORCH_CHECK(x.dim() == 3, "x must have shape [B, T, C]");
    TORCH_CHECK(r.sizes() == x.sizes(), "r shape mismatch");
    TORCH_CHECK(k.sizes() == x.sizes(), "k shape mismatch");
    TORCH_CHECK(v.sizes() == x.sizes(), "v shape mismatch");
    TORCH_CHECK(g.sizes() == x.sizes(), "g shape mismatch");
    const int64_t c = x.size(2);
    TORCH_CHECK(c % kHeadSize == 0, "C must be divisible by 64");
    TORCH_CHECK(r_k.dim() == 2, "r_k must have shape [H, 64]");
    TORCH_CHECK(r_k.size(0) == c / kHeadSize && r_k.size(1) == kHeadSize, "r_k shape mismatch");
    check_vec(weight, c, "weight");
    check_vec(bias, c, "bias");
}

} // namespace

std::vector<torch::Tensor> forward(
    torch::Tensor x,
    torch::Tensor r,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor r_k,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor g) {
    check_common_inputs(x, r, k, v, r_k, weight, bias, g);
    return tmix_lnx_rkvres_xg_v1_forward_cuda(x, r, k, v, r_k, weight, bias, g);
}

std::vector<torch::Tensor> backward(
    torch::Tensor grad_xg,
    torch::Tensor x,
    torch::Tensor r,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor r_k,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor g,
    torch::Tensor mean,
    torch::Tensor rstd) {
    check_bf16_cuda(grad_xg, "grad_xg");
    check_common_inputs(x, r, k, v, r_k, weight, bias, g);
    check_f32_cuda(mean, "mean");
    check_f32_cuda(rstd, "rstd");
    TORCH_CHECK(grad_xg.sizes() == x.sizes(), "grad_xg shape mismatch");
    const int64_t c = x.size(2);
    TORCH_CHECK(mean.dim() == 3 && mean.size(0) == x.size(0) && mean.size(1) == x.size(1) && mean.size(2) == c / kHeadSize, "mean shape mismatch");
    TORCH_CHECK(rstd.dim() == 3 && rstd.size(0) == x.size(0) && rstd.size(1) == x.size(1) && rstd.size(2) == c / kHeadSize, "rstd shape mismatch");
    return tmix_lnx_rkvres_xg_v1_backward_cuda(grad_xg, x, r, k, v, r_k, weight, bias, g, mean, rstd);
}

TORCH_LIBRARY(sow_tmix_lnx_rkvres_xg_bf16, m) {
    m.def("forward(Tensor x, Tensor r, Tensor k, Tensor v, Tensor r_k, Tensor weight, Tensor bias, Tensor g) -> Tensor[]");
    m.def("backward(Tensor grad_xg, Tensor x, Tensor r, Tensor k, Tensor v, Tensor r_k, Tensor weight, Tensor bias, Tensor g, Tensor mean, Tensor rstd) -> Tensor[]");
}

TORCH_LIBRARY_IMPL(sow_tmix_lnx_rkvres_xg_bf16, CUDA, m) {
    m.impl("forward", &forward);
    m.impl("backward", &backward);
}
'''},
    'sow_tmix_a_gate_bf16': {'cu': r'''// ---------------------------------------------------------------------------------------------
// sow_tmix_a_gate_bf16 -- bf16 build of rwkv7_tmix_a_gate_bf16.cu
//
// Vendored from BlinkDL/RWKV-LM, RWKV-v7/train_temp/cuda/rwkv7_tmix_a_gate_bf16.cu (Apache-2.0, see NOTICE).
// // Replaces in the sow block: a = sigmoid(a0 + (xa@a1)@a2)
//
// bf16 is the dtype upstream ships -- these kernels were written for it. The 2.1 tree previously
// ran an fp16 port of the same sources; that port was retired because fp16's 5-bit exponent cannot
// hold this model's residual stream (RUNS.md 8). bf16 carries fp32's 8-bit exponent, so the cmix
// / recurrence activation that overflowed fp16 cannot overflow here.
//
// Two deviations from upstream, both dtype-independent, carried over from the retired fp16 port:
//  1. atomic_add_float2() issues two component-wise atomics instead of one atomicAdd(float2*),
//     which CUDA only provides for sm_90+. Targets sm_86 (RTX 3060); sm_75 (T4) has no bf16 and
//     never loads this extension.
//  2. the recurrence `y` / `dy` stay fp32 (the post-recurrence activation), matching the Python
//     buffer contract of the fp32 reference arm.
//
// The registered library name is sow_tmix_a_gate_bf16 (torch.ops symbols are global).
// ---------------------------------------------------------------------------------------------
#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdlib>
#include <vector>

namespace {

inline int64_t ceil_div(int64_t n, int64_t d) {
    return (n + d - 1) / d;
}

inline bool is_power_of_two(int64_t n) {
    return n > 0 && (n & (n - 1)) == 0;
}

__device__ inline float bf16_to_float(const at::BFloat16* ptr) {
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(ptr));
}

__device__ inline void store_bf16(at::BFloat16* ptr, float value) {
    *reinterpret_cast<__nv_bfloat16*>(ptr) = __float2bfloat16_rn(value);
}

__device__ inline float sigmoidf_fast(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__global__ void a_gate_forward_kernel(
    const at::BFloat16* __restrict__ a0,
    const at::BFloat16* __restrict__ a12,
    at::BFloat16* __restrict__ out,
    int64_t total,
    int64_t c_size) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    int64_t c = idx % c_size;
    float pre = bf16_to_float(a0 + c) + bf16_to_float(a12 + idx);
    store_bf16(out + idx, sigmoidf_fast(pre));
}

__global__ void a_gate_forward_pow2c_kernel(
    const at::BFloat16* __restrict__ a0,
    const at::BFloat16* __restrict__ a12,
    at::BFloat16* __restrict__ out,
    int64_t total,
    int64_t c_mask) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    int64_t c = idx & c_mask;
    float pre = bf16_to_float(a0 + c) + bf16_to_float(a12 + idx);
    store_bf16(out + idx, sigmoidf_fast(pre));
}

constexpr int kBackwardTileM = 16;
constexpr int kDefaultThreads = 256;

__global__ void a_gate_backward_full_kernel(
    const at::BFloat16* __restrict__ grad_out,
    const at::BFloat16* __restrict__ a0,
    const at::BFloat16* __restrict__ a12,
    at::BFloat16* __restrict__ grad_a12,
    float* __restrict__ partial_a0,
    int64_t rows,
    int64_t c_size) {
    int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= c_size) {
        return;
    }

    int64_t row_base = static_cast<int64_t>(blockIdx.y) * kBackwardTileM;
    float a0v = bf16_to_float(a0 + c);
    float sum = 0.0f;
    for (int i = 0; i < kBackwardTileM; ++i) {
        int64_t row = row_base + i;
        if (row >= rows) {
            break;
        }
        int64_t idx = row * c_size + c;
        float go = bf16_to_float(grad_out + idx);
        float a = sigmoidf_fast(a0v + bf16_to_float(a12 + idx));
        float gp = go * a * (1.0f - a);
        store_bf16(grad_a12 + idx, gp);
        sum += gp;
    }

    partial_a0[static_cast<int64_t>(blockIdx.y) * c_size + c] = sum;
}

__global__ void a_gate_reduce_a0_kernel(
    const float* __restrict__ partial_a0,
    at::BFloat16* __restrict__ grad_a0,
    int64_t num_tiles,
    int64_t c_size) {
    int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= c_size) {
        return;
    }

    float sum = 0.0f;
    for (int64_t tile = 0; tile < num_tiles; ++tile) {
        sum += partial_a0[tile * c_size + c];
    }
    store_bf16(grad_a0 + c, sum);
}

} // namespace

torch::Tensor tmix_a_gate_forward_cuda(torch::Tensor a0, torch::Tensor a12) {
    auto out = torch::empty_like(a12);
    int64_t total = a12.numel();
    int64_t c_size = a12.size(2);
    int threads = kDefaultThreads;
    if (const char* env = std::getenv("A_GATE_THREADS")) {
        threads = std::atoi(env);
    }
    int blocks = static_cast<int>(ceil_div(total, static_cast<int64_t>(threads)));
    auto stream = at::cuda::getCurrentCUDAStream();
    if (is_power_of_two(c_size)) {
        a_gate_forward_pow2c_kernel<<<blocks, threads, 0, stream>>>(
            a0.data_ptr<at::BFloat16>(),
            a12.data_ptr<at::BFloat16>(),
            out.data_ptr<at::BFloat16>(),
            total,
            c_size - 1);
    } else {
        a_gate_forward_kernel<<<blocks, threads, 0, stream>>>(
            a0.data_ptr<at::BFloat16>(),
            a12.data_ptr<at::BFloat16>(),
            out.data_ptr<at::BFloat16>(),
            total,
            c_size);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<torch::Tensor> tmix_a_gate_backward_cuda(torch::Tensor grad_out, torch::Tensor a0, torch::Tensor a12) {
    auto grad_a0 = torch::empty_like(a0);
    auto grad_a12 = torch::empty_like(a12);
    int64_t total = a12.numel();
    int64_t c_size = a12.size(2);
    int64_t rows = total / c_size;
    int64_t num_tiles = ceil_div(rows, static_cast<int64_t>(kBackwardTileM));
    auto partial_a0 = torch::empty({num_tiles, c_size}, a12.options().dtype(torch::kFloat32));
    int threads = kDefaultThreads;
    if (const char* env = std::getenv("A_GATE_THREADS")) {
        threads = std::atoi(env);
    }
    dim3 blocks(
        static_cast<unsigned int>(ceil_div(c_size, static_cast<int64_t>(threads))),
        static_cast<unsigned int>(num_tiles));
    auto stream = at::cuda::getCurrentCUDAStream();
    a_gate_backward_full_kernel<<<blocks, threads, 0, stream>>>(
        grad_out.data_ptr<at::BFloat16>(),
        a0.data_ptr<at::BFloat16>(),
        a12.data_ptr<at::BFloat16>(),
        grad_a12.data_ptr<at::BFloat16>(),
        partial_a0.data_ptr<float>(),
        rows,
        c_size);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    int reduce_blocks = static_cast<int>(ceil_div(c_size, static_cast<int64_t>(threads)));
    a_gate_reduce_a0_kernel<<<reduce_blocks, threads, 0, stream>>>(
        partial_a0.data_ptr<float>(),
        grad_a0.data_ptr<at::BFloat16>(),
        num_tiles,
        c_size);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {grad_a0, grad_a12};
}
''',
          'cpp': r'''// ---------------------------------------------------------------------------------------------
// sow_tmix_a_gate_bf16 -- bf16 build of rwkv7_tmix_a_gate_bf16.cpp
//
// Vendored from BlinkDL/RWKV-LM, RWKV-v7/train_temp/cuda/rwkv7_tmix_a_gate_bf16.cpp (Apache-2.0, see NOTICE).
// // Replaces in the sow block: a = sigmoid(a0 + (xa@a1)@a2)
//
// bf16 is the dtype upstream ships -- these kernels were written for it. The 2.1 tree previously
// ran an fp16 port of the same sources; that port was retired because fp16's 5-bit exponent cannot
// hold this model's residual stream (RUNS.md 8). bf16 carries fp32's 8-bit exponent, so the cmix
// / recurrence activation that overflowed fp16 cannot overflow here.
//
// Two deviations from upstream, both dtype-independent, carried over from the retired fp16 port:
//  1. atomic_add_float2() issues two component-wise atomics instead of one atomicAdd(float2*),
//     which CUDA only provides for sm_90+. Targets sm_86 (RTX 3060); sm_75 (T4) has no bf16 and
//     never loads this extension.
//  2. the recurrence `y` / `dy` stay fp32 (the post-recurrence activation), matching the Python
//     buffer contract of the fp32 reference arm.
//
// The registered library name is sow_tmix_a_gate_bf16 (torch.ops symbols are global).
// ---------------------------------------------------------------------------------------------
#include <torch/extension.h>

#include <vector>

torch::Tensor tmix_a_gate_forward_cuda(
    torch::Tensor a0,
    torch::Tensor a12);

std::vector<torch::Tensor> tmix_a_gate_backward_cuda(
    torch::Tensor grad_out,
    torch::Tensor a0,
    torch::Tensor a12);

namespace {

void check_bf16_cuda(const torch::Tensor& x, const char* name) {
    TORCH_CHECK(x.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16, name, " must be bf16");
}

} // namespace

torch::Tensor forward(torch::Tensor a0, torch::Tensor a12) {
    check_bf16_cuda(a0, "a0");
    check_bf16_cuda(a12, "a12");
    TORCH_CHECK(a12.dim() == 3, "a12 must have shape [B, T, C]");
    TORCH_CHECK(a0.numel() == a12.size(2), "a0 must have C elements");
    return tmix_a_gate_forward_cuda(a0, a12);
}

std::vector<torch::Tensor> backward(torch::Tensor grad_out, torch::Tensor a0, torch::Tensor a12) {
    check_bf16_cuda(grad_out, "grad_out");
    check_bf16_cuda(a0, "a0");
    check_bf16_cuda(a12, "a12");
    TORCH_CHECK(a12.dim() == 3, "a12 must have shape [B, T, C]");
    TORCH_CHECK(grad_out.sizes() == a12.sizes(), "grad_out shape mismatch");
    TORCH_CHECK(a0.numel() == a12.size(2), "a0 must have C elements");
    return tmix_a_gate_backward_cuda(grad_out, a0, a12);
}


TORCH_LIBRARY(sow_tmix_a_gate_bf16, m) {
    m.def("forward(Tensor a0, Tensor a12) -> Tensor");
    m.def("backward(Tensor grad_out, Tensor a0, Tensor a12) -> Tensor[]");
}

TORCH_LIBRARY_IMPL(sow_tmix_a_gate_bf16, CUDA, m) {
    m.impl("forward", &forward);
    m.impl("backward", &backward);
}
'''},
    'sow_tmix_vres_gate_bf16': {'cu': r'''// ---------------------------------------------------------------------------------------------
// sow_tmix_vres_gate_bf16 -- bf16 build of rwkv7_tmix_vres_gate_bf16_v1.cu
//
// Vendored from BlinkDL/RWKV-LM, RWKV-v7/train_temp/cuda/rwkv7_tmix_vres_gate_bf16_v1.cu (Apache-2.0, see NOTICE).
// // Replaces in the sow block: v = v + (v_first - v) * sigmoid(v0 + (xv@v1)@v2)
//
// bf16 is the dtype upstream ships -- these kernels were written for it. The 2.1 tree previously
// ran an fp16 port of the same sources; that port was retired because fp16's 5-bit exponent cannot
// hold this model's residual stream (RUNS.md 8). bf16 carries fp32's 8-bit exponent, so the cmix
// / recurrence activation that overflowed fp16 cannot overflow here.
//
// Two deviations from upstream, both dtype-independent, carried over from the retired fp16 port:
//  1. atomic_add_float2() issues two component-wise atomics instead of one atomicAdd(float2*),
//     which CUDA only provides for sm_90+. Targets sm_86 (RTX 3060); sm_75 (T4) has no bf16 and
//     never loads this extension.
//  2. the recurrence `y` / `dy` stay fp32 (the post-recurrence activation), matching the Python
//     buffer contract of the fp32 reference arm.
//
// The registered library name is sow_tmix_vres_gate_bf16 (torch.ops symbols are global).
// ---------------------------------------------------------------------------------------------
#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdlib>
#include <vector>

namespace {

inline int64_t ceil_div(int64_t n, int64_t d) {
    return (n + d - 1) / d;
}

inline bool is_power_of_two(int64_t n) {
    return n > 0 && (n & (n - 1)) == 0;
}

__device__ inline float bf16_to_float(const at::BFloat16* ptr) {
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(ptr));
}

__device__ inline void store_bf16(at::BFloat16* ptr, float value) {
    __nv_bfloat16 out = __float2bfloat16_rn(value);
    *reinterpret_cast<__nv_bfloat16*>(ptr) = out;
}

__device__ inline float sigmoidf_stable(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__global__ void vres_gate_forward_kernel(
    const at::BFloat16* __restrict__ v,
    const at::BFloat16* __restrict__ v_first,
    const at::BFloat16* __restrict__ v0,
    const at::BFloat16* __restrict__ v12,
    at::BFloat16* __restrict__ out,
    int64_t total,
    int64_t c_size) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    int64_t c = idx % c_size;
    float vv = bf16_to_float(v + idx);
    float vf = bf16_to_float(v_first + idx);
    float pre = bf16_to_float(v0 + c) + bf16_to_float(v12 + idx);
    float gate = sigmoidf_stable(pre);
    store_bf16(out + idx, vv + (vf - vv) * gate);
}

__global__ void vres_gate_forward_pow2c_kernel(
    const at::BFloat16* __restrict__ v,
    const at::BFloat16* __restrict__ v_first,
    const at::BFloat16* __restrict__ v0,
    const at::BFloat16* __restrict__ v12,
    at::BFloat16* __restrict__ out,
    int64_t total,
    int64_t c_mask) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    int64_t c = idx & c_mask;
    float vv = bf16_to_float(v + idx);
    float vf = bf16_to_float(v_first + idx);
    float pre = bf16_to_float(v0 + c) + bf16_to_float(v12 + idx);
    float gate = sigmoidf_stable(pre);
    store_bf16(out + idx, vv + (vf - vv) * gate);
}

__global__ void vres_gate_backward_kernel(
    const at::BFloat16* __restrict__ grad_out,
    const at::BFloat16* __restrict__ v,
    const at::BFloat16* __restrict__ v_first,
    const at::BFloat16* __restrict__ v0,
    const at::BFloat16* __restrict__ v12,
    at::BFloat16* __restrict__ grad_v,
    at::BFloat16* __restrict__ grad_v_first,
    float* __restrict__ grad_pre,
    int64_t total,
    int64_t c_size) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    int64_t c = idx % c_size;
    float go = bf16_to_float(grad_out + idx);
    float vv = bf16_to_float(v + idx);
    float vf = bf16_to_float(v_first + idx);
    float pre = bf16_to_float(v0 + c) + bf16_to_float(v12 + idx);
    float gate = sigmoidf_stable(pre);
    float grad_vf = go * gate;
    float grad_vv = go - grad_vf;
    float gp = go * (vf - vv) * gate * (1.0f - gate);

    store_bf16(grad_v + idx, grad_vv);
    store_bf16(grad_v_first + idx, grad_vf);
    grad_pre[idx] = gp;
}

__global__ void vres_gate_backward_pow2c_kernel(
    const at::BFloat16* __restrict__ grad_out,
    const at::BFloat16* __restrict__ v,
    const at::BFloat16* __restrict__ v_first,
    const at::BFloat16* __restrict__ v0,
    const at::BFloat16* __restrict__ v12,
    at::BFloat16* __restrict__ grad_v,
    at::BFloat16* __restrict__ grad_v_first,
    float* __restrict__ grad_pre,
    int64_t total,
    int64_t c_mask) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    int64_t c = idx & c_mask;
    float go = bf16_to_float(grad_out + idx);
    float vv = bf16_to_float(v + idx);
    float vf = bf16_to_float(v_first + idx);
    float pre = bf16_to_float(v0 + c) + bf16_to_float(v12 + idx);
    float gate = sigmoidf_stable(pre);
    float grad_vf = go * gate;
    float grad_vv = go - grad_vf;
    float gp = go * (vf - vv) * gate * (1.0f - gate);

    store_bf16(grad_v + idx, grad_vv);
    store_bf16(grad_v_first + idx, grad_vf);
    grad_pre[idx] = gp;
}

} // namespace

torch::Tensor tmix_vres_gate_forward_cuda(
    torch::Tensor v,
    torch::Tensor v_first,
    torch::Tensor v0,
    torch::Tensor v12) {
    auto out = torch::empty_like(v);
    int64_t total = v.numel();
    int64_t c_size = v.size(2);
    int threads = 128;
    if (const char* env = std::getenv("VRES_GATE_THREADS")) {
        threads = std::atoi(env);
    }
    int blocks = static_cast<int>(ceil_div(total, static_cast<int64_t>(threads)));
    auto stream = at::cuda::getCurrentCUDAStream();
    if (is_power_of_two(c_size)) {
        vres_gate_forward_pow2c_kernel<<<blocks, threads, 0, stream>>>(
            v.data_ptr<at::BFloat16>(),
            v_first.data_ptr<at::BFloat16>(),
            v0.data_ptr<at::BFloat16>(),
            v12.data_ptr<at::BFloat16>(),
            out.data_ptr<at::BFloat16>(),
            total,
            c_size - 1);
    } else {
        vres_gate_forward_kernel<<<blocks, threads, 0, stream>>>(
            v.data_ptr<at::BFloat16>(),
            v_first.data_ptr<at::BFloat16>(),
            v0.data_ptr<at::BFloat16>(),
            v12.data_ptr<at::BFloat16>(),
            out.data_ptr<at::BFloat16>(),
            total,
            c_size);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<torch::Tensor> tmix_vres_gate_backward_cuda(
    torch::Tensor grad_out,
    torch::Tensor v,
    torch::Tensor v_first,
    torch::Tensor v0,
    torch::Tensor v12) {
    auto grad_v = torch::empty_like(v);
    auto grad_v_first = torch::empty_like(v_first);
    auto grad_pre = torch::empty(v.sizes(), v.options().dtype(torch::kFloat32));
    int64_t total = v.numel();
    int64_t c_size = v.size(2);
    int threads = 128;
    if (const char* env = std::getenv("VRES_GATE_THREADS")) {
        threads = std::atoi(env);
    }
    int blocks = static_cast<int>(ceil_div(total, static_cast<int64_t>(threads)));
    auto stream = at::cuda::getCurrentCUDAStream();
    if (is_power_of_two(c_size)) {
        vres_gate_backward_pow2c_kernel<<<blocks, threads, 0, stream>>>(
            grad_out.data_ptr<at::BFloat16>(),
            v.data_ptr<at::BFloat16>(),
            v_first.data_ptr<at::BFloat16>(),
            v0.data_ptr<at::BFloat16>(),
            v12.data_ptr<at::BFloat16>(),
            grad_v.data_ptr<at::BFloat16>(),
            grad_v_first.data_ptr<at::BFloat16>(),
            grad_pre.data_ptr<float>(),
            total,
            c_size - 1);
    } else {
        vres_gate_backward_kernel<<<blocks, threads, 0, stream>>>(
            grad_out.data_ptr<at::BFloat16>(),
            v.data_ptr<at::BFloat16>(),
            v_first.data_ptr<at::BFloat16>(),
            v0.data_ptr<at::BFloat16>(),
            v12.data_ptr<at::BFloat16>(),
            grad_v.data_ptr<at::BFloat16>(),
            grad_v_first.data_ptr<at::BFloat16>(),
            grad_pre.data_ptr<float>(),
            total,
            c_size);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {grad_v, grad_v_first, grad_pre};
}
''',
          'cpp': r'''// ---------------------------------------------------------------------------------------------
// sow_tmix_vres_gate_bf16 -- bf16 build of rwkv7_tmix_vres_gate_bf16_v1.cpp
//
// Vendored from BlinkDL/RWKV-LM, RWKV-v7/train_temp/cuda/rwkv7_tmix_vres_gate_bf16_v1.cpp (Apache-2.0, see NOTICE).
// // Replaces in the sow block: v = v + (v_first - v) * sigmoid(v0 + (xv@v1)@v2)
//
// bf16 is the dtype upstream ships -- these kernels were written for it. The 2.1 tree previously
// ran an fp16 port of the same sources; that port was retired because fp16's 5-bit exponent cannot
// hold this model's residual stream (RUNS.md 8). bf16 carries fp32's 8-bit exponent, so the cmix
// / recurrence activation that overflowed fp16 cannot overflow here.
//
// Two deviations from upstream, both dtype-independent, carried over from the retired fp16 port:
//  1. atomic_add_float2() issues two component-wise atomics instead of one atomicAdd(float2*),
//     which CUDA only provides for sm_90+. Targets sm_86 (RTX 3060); sm_75 (T4) has no bf16 and
//     never loads this extension.
//  2. the recurrence `y` / `dy` stay fp32 (the post-recurrence activation), matching the Python
//     buffer contract of the fp32 reference arm.
//
// The registered library name is sow_tmix_vres_gate_bf16 (torch.ops symbols are global).
// ---------------------------------------------------------------------------------------------
#include <torch/extension.h>

#include <vector>

torch::Tensor tmix_vres_gate_forward_cuda(
    torch::Tensor v,
    torch::Tensor v_first,
    torch::Tensor v0,
    torch::Tensor v12);

std::vector<torch::Tensor> tmix_vres_gate_backward_cuda(
    torch::Tensor grad_out,
    torch::Tensor v,
    torch::Tensor v_first,
    torch::Tensor v0,
    torch::Tensor v12);

namespace {

void check_bf16_cuda(const torch::Tensor& x, const char* name) {
    TORCH_CHECK(x.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16, name, " must be bf16");
}

} // namespace

torch::Tensor forward(
    torch::Tensor v,
    torch::Tensor v_first,
    torch::Tensor v0,
    torch::Tensor v12) {
    check_bf16_cuda(v, "v");
    check_bf16_cuda(v_first, "v_first");
    check_bf16_cuda(v0, "v0");
    check_bf16_cuda(v12, "v12");
    TORCH_CHECK(v.dim() == 3, "v must have shape [B, T, C]");
    TORCH_CHECK(v_first.sizes() == v.sizes(), "v_first shape mismatch");
    TORCH_CHECK(v12.sizes() == v.sizes(), "v12 shape mismatch");
    TORCH_CHECK(v0.numel() == v.size(2), "v0 must have C elements");
    return tmix_vres_gate_forward_cuda(v, v_first, v0, v12);
}

std::vector<torch::Tensor> backward(
    torch::Tensor grad_out,
    torch::Tensor v,
    torch::Tensor v_first,
    torch::Tensor v0,
    torch::Tensor v12) {
    check_bf16_cuda(grad_out, "grad_out");
    check_bf16_cuda(v, "v");
    check_bf16_cuda(v_first, "v_first");
    check_bf16_cuda(v0, "v0");
    check_bf16_cuda(v12, "v12");
    TORCH_CHECK(v.dim() == 3, "v must have shape [B, T, C]");
    TORCH_CHECK(grad_out.sizes() == v.sizes(), "grad_out shape mismatch");
    TORCH_CHECK(v_first.sizes() == v.sizes(), "v_first shape mismatch");
    TORCH_CHECK(v12.sizes() == v.sizes(), "v12 shape mismatch");
    TORCH_CHECK(v0.numel() == v.size(2), "v0 must have C elements");
    return tmix_vres_gate_backward_cuda(grad_out, v, v_first, v0, v12);
}


TORCH_LIBRARY(sow_tmix_vres_gate_bf16, m) {
    m.def("forward(Tensor v, Tensor v_first, Tensor v0, Tensor v12) -> Tensor");
    m.def("backward(Tensor grad_out, Tensor v, Tensor v_first, Tensor v0, Tensor v12) -> Tensor[]");
}

TORCH_LIBRARY_IMPL(sow_tmix_vres_gate_bf16, CUDA, m) {
    m.impl("forward", &forward);
    m.impl("backward", &backward);
}
'''},
    'sow_cmix_bf16': {'cu': r'''// ---------------------------------------------------------------------------------------------
// sow_cmix_bf16 -- bf16 build of rwkv7_cmix_bf16_v5.cu
//
// Vendored from BlinkDL/RWKV-LM, RWKV-v7/train_temp/cuda/rwkv7_cmix_bf16_v5.cu (Apache-2.0, see NOTICE).
// // Replaces in the sow block: the whole SowChannelMix
//
// bf16 is the dtype upstream ships -- these kernels were written for it. The 2.1 tree previously
// ran an fp16 port of the same sources; that port was retired because fp16's 5-bit exponent cannot
// hold this model's residual stream (RUNS.md 8). bf16 carries fp32's 8-bit exponent, so the cmix
// / recurrence activation that overflowed fp16 cannot overflow here.
//
// Two deviations from upstream, both dtype-independent, carried over from the retired fp16 port:
//  1. atomic_add_float2() issues two component-wise atomics instead of one atomicAdd(float2*),
//     which CUDA only provides for sm_90+. Targets sm_86 (RTX 3060); sm_75 (T4) has no bf16 and
//     never loads this extension.
//  2. the recurrence `y` / `dy` stay fp32 (the post-recurrence activation), matching the Python
//     buffer contract of the fp32 reference arm.
//
// The registered library name is sow_cmix_bf16 (torch.ops symbols are global).
// ---------------------------------------------------------------------------------------------
#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdlib>
#include <vector>

namespace {

__device__ inline __nv_bfloat162 load_bf16x2(const at::BFloat16* ptr) {
    return *reinterpret_cast<const __nv_bfloat162*>(ptr);
}

__device__ inline void store_bf16x2(at::BFloat16* ptr, __nv_bfloat162 value) {
    *reinterpret_cast<__nv_bfloat162*>(ptr) = value;
}

__device__ inline void atomic_add_float2(float* ptr, float x0, float x1) {
    atomicAdd(ptr, x0);
    atomicAdd(ptr + 1, x1);  // sm_90-only float2 overload: see the header note

}

inline int64_t ceil_div(int64_t n, int64_t d) {
    return (n + d - 1) / d;
}

__global__ void cmix_mix_forward_vec2_kernel(
    const at::BFloat16* __restrict__ x,
    const at::BFloat16* __restrict__ x_k,
    at::BFloat16* __restrict__ out,
    int64_t bt_size,
    int64_t t_size,
    int64_t c_size) {
    int64_t pair_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total_pairs = bt_size * (c_size / 2);
    if (pair_idx >= total_pairs) {
        return;
    }

    int64_t bt = pair_idx / (c_size / 2);
    int64_t c_pair = pair_idx % (c_size / 2);
    int64_t c = c_pair * 2;
    int64_t idx = bt * c_size + c;
    int64_t t = bt % t_size;

    __nv_bfloat162 x_now = load_bf16x2(x + idx);
    __nv_bfloat162 x_prev = __floats2bfloat162_rn(0.0f, 0.0f);
    if (t > 0) {
        x_prev = load_bf16x2(x + idx - c_size);
    }
    __nv_bfloat162 mix = load_bf16x2(x_k + c);
    store_bf16x2(out + idx, __hadd2(x_now, __hmul2(__hsub2(x_prev, x_now), mix)));
}

constexpr int CMIX_THREADS = 256;

template<int BT_TILE>
__global__ void cmix_mix_backward_fused_vec2_kernel(
    const at::BFloat16* __restrict__ grad_out,
    const at::BFloat16* __restrict__ x,
    const at::BFloat16* __restrict__ x_k,
    at::BFloat16* __restrict__ grad_x,
    float* __restrict__ grad_x_k,
    int64_t bt_size,
    int64_t t_size,
    int64_t c_size) {
    int64_t c_pair = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total_pairs = c_size / 2;
    if (c_pair >= total_pairs) {
        return;
    }

    int64_t c = c_pair * 2;
    int64_t bt_start = static_cast<int64_t>(blockIdx.y) * BT_TILE;
    int64_t bt_end = min(bt_start + static_cast<int64_t>(BT_TILE), bt_size);

    __nv_bfloat162 mix = load_bf16x2(x_k + c);
    __nv_bfloat162 one_minus_mix = __hsub2(__floats2bfloat162_rn(1.0f, 1.0f), mix);

    __nv_bfloat162 grad = __floats2bfloat162_rn(0.0f, 0.0f);
    bool have_grad = false;
    float2 prev_x = make_float2(0.0f, 0.0f);
    bool have_prev_x = false;
    float sum0 = 0.0f;
    float sum1 = 0.0f;

    for (int64_t bt = bt_start; bt < bt_end; ++bt) {
        int64_t idx = bt * c_size + c;
        int64_t t = bt % t_size;
        if (!have_grad) {
            grad = load_bf16x2(grad_out + idx);
        }

        __nv_bfloat162 next_grad = __floats2bfloat162_rn(0.0f, 0.0f);
        bool have_next_grad = false;
        if (t + 1 < t_size) {
            next_grad = load_bf16x2(grad_out + idx + c_size);
            have_next_grad = true;
        }

        __nv_bfloat162 dx = __hmul2(grad, one_minus_mix);
        if (have_next_grad) {
            dx = __hadd2(dx, __hmul2(next_grad, mix));
        }
        store_bf16x2(grad_x + idx, dx);

        float2 x_now = __bfloat1622float2(load_bf16x2(x + idx));
        float2 x_prev = make_float2(0.0f, 0.0f);
        if (t > 0) {
            x_prev = have_prev_x ? prev_x : __bfloat1622float2(load_bf16x2(x + idx - c_size));
        }
        float2 g = __bfloat1622float2(grad);
        sum0 += g.x * (x_prev.x - x_now.x);
        sum1 += g.y * (x_prev.y - x_now.y);

        prev_x = x_now;
        have_prev_x = (t + 1 < t_size);
        grad = next_grad;
        have_grad = have_next_grad;
    }

    atomic_add_float2(grad_x_k + c, sum0, sum1);
}

template<int BT_TILE>
void launch_cmix_mix_backward_fused_vec2_kernel(
    const at::BFloat16* grad_out,
    const at::BFloat16* x,
    const at::BFloat16* x_k,
    at::BFloat16* grad_x,
    float* grad_x_k,
    int64_t bt_size,
    int64_t t_size,
    int64_t c_size,
    cudaStream_t stream) {
    dim3 blocks(
        static_cast<unsigned int>(ceil_div(c_size / 2, static_cast<int64_t>(CMIX_THREADS))),
        static_cast<unsigned int>(ceil_div(bt_size, static_cast<int64_t>(BT_TILE))),
        1);
    cmix_mix_backward_fused_vec2_kernel<BT_TILE><<<blocks, CMIX_THREADS, 0, stream>>>(
        grad_out,
        x,
        x_k,
        grad_x,
        grad_x_k,
        bt_size,
        t_size,
        c_size);
}

__global__ void cast_float_to_bf16_vec2_kernel(
    const float* __restrict__ src,
    at::BFloat16* __restrict__ dst,
    int64_t total_pairs) {
    int64_t pair_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pair_idx >= total_pairs) {
        return;
    }
    int64_t idx = pair_idx * 2;
    store_bf16x2(dst + idx, __floats2bfloat162_rn(src[idx], src[idx + 1]));
}

__global__ void relu_sq_inplace_vec2_kernel(at::BFloat16* __restrict__ x, int64_t total_pairs) {
    int64_t pair_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pair_idx >= total_pairs) {
        return;
    }

    int64_t idx = pair_idx * 2;
    float2 value = __bfloat1622float2(load_bf16x2(x + idx));
    float x0 = value.x > 0.0f ? value.x : 0.0f;
    float x1 = value.y > 0.0f ? value.y : 0.0f;
    store_bf16x2(x + idx, __floats2bfloat162_rn(x0 * x0, x1 * x1));
}

__global__ void relu_sq_backward_from_output_inplace_vec2_kernel(
    at::BFloat16* __restrict__ grad_out,
    const at::BFloat16* __restrict__ out,
    int64_t total_pairs) {
    int64_t pair_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pair_idx >= total_pairs) {
        return;
    }

    int64_t idx = pair_idx * 2;
    float2 grad_v = __bfloat1622float2(load_bf16x2(grad_out + idx));
    float2 act_v = __bfloat1622float2(load_bf16x2(out + idx));
    float g0 = grad_v.x * (2.0f * sqrtf(fmaxf(act_v.x, 0.0f)));
    float g1 = grad_v.y * (2.0f * sqrtf(fmaxf(act_v.y, 0.0f)));
    store_bf16x2(grad_out + idx, __floats2bfloat162_rn(g0, g1));
}

// fp32 variants of the squared-ReLU. relu(k)^2 is the only QUADRATIC activation in the block, so
// it is the one that leaves bf16's range (max 65504) while everything else is still ~O(1): measured
// 11.530 of output at 60 M tokens, and it kept growing until an inf poisoned the whole forward.
// `act` therefore lives in fp32; the GEMM that feeds it still runs in bf16.
__global__ void relu_sq_inplace_f32_kernel(float* __restrict__ x, int64_t total_pairs) {
    int64_t pair_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pair_idx >= total_pairs) {
        return;
    }
    int64_t idx = pair_idx * 2;
    const float x0 = x[idx] > 0.0f ? x[idx] : 0.0f;
    const float x1 = x[idx + 1] > 0.0f ? x[idx + 1] : 0.0f;
    x[idx] = x0 * x0;
    x[idx + 1] = x1 * x1;
}

__global__ void relu_sq_backward_from_output_inplace_f32_kernel(
    float* __restrict__ grad_out,
    const float* __restrict__ out,
    int64_t total_pairs) {
    int64_t pair_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pair_idx >= total_pairs) {
        return;
    }
    int64_t idx = pair_idx * 2;
    for (int64_t j = 0; j < 2; ++j) {
        grad_out[idx + j] *= 2.0f * sqrtf(fmaxf(out[idx + j], 0.0f));
    }
}

void relu_sq_inplace_f32_cuda(torch::Tensor x) {
    const int64_t total_pairs = x.numel() / 2;
    auto stream = at::cuda::getCurrentCUDAStream();
    const int blocks = static_cast<int>(ceil_div(total_pairs, static_cast<int64_t>(CMIX_THREADS)));
    relu_sq_inplace_f32_kernel<<<blocks, CMIX_THREADS, 0, stream>>>(x.data_ptr<float>(), total_pairs);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void relu_sq_backward_from_output_inplace_f32_cuda(torch::Tensor grad_out, torch::Tensor out) {
    const int64_t total_pairs = grad_out.numel() / 2;
    auto stream = at::cuda::getCurrentCUDAStream();
    const int blocks = static_cast<int>(ceil_div(total_pairs, static_cast<int64_t>(CMIX_THREADS)));
    relu_sq_backward_from_output_inplace_f32_kernel<<<blocks, CMIX_THREADS, 0, stream>>>(
        grad_out.data_ptr<float>(), out.data_ptr<float>(), total_pairs);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor cmix_mix_forward_cuda(torch::Tensor x, torch::Tensor x_k) {
    auto out = torch::empty_like(x);
    const int64_t bt_size = x.size(0) * x.size(1);
    const int64_t c_size = x.size(2);
    const int64_t total_pairs = bt_size * (c_size / 2);
    auto stream = at::cuda::getCurrentCUDAStream();
    const int blocks = static_cast<int>(ceil_div(total_pairs, static_cast<int64_t>(CMIX_THREADS)));
    cmix_mix_forward_vec2_kernel<<<blocks, CMIX_THREADS, 0, stream>>>(
        x.data_ptr<at::BFloat16>(),
        x_k.data_ptr<at::BFloat16>(),
        out.data_ptr<at::BFloat16>(),
        bt_size,
        x.size(1),
        c_size);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<torch::Tensor> cmix_mix_backward_cuda(torch::Tensor grad_out, torch::Tensor x, torch::Tensor x_k) {
    auto grad_x = torch::empty_like(x);
    auto grad_x_k_fp32 = torch::zeros({x.size(2)}, x.options().dtype(torch::kFloat32));
    auto grad_x_k = torch::empty({x.size(2)}, x.options());

    const int64_t bt_size = x.size(0) * x.size(1);
    const int64_t c_size = x.size(2);
    auto stream = at::cuda::getCurrentCUDAStream();

    int bt_tile = 16;
    if (const char* env = std::getenv("CMIX_V5_BT_TILE")) {
        bt_tile = std::atoi(env);
    }
    if (bt_tile == 16) {
        launch_cmix_mix_backward_fused_vec2_kernel<16>(
            grad_out.data_ptr<at::BFloat16>(), x.data_ptr<at::BFloat16>(), x_k.data_ptr<at::BFloat16>(),
            grad_x.data_ptr<at::BFloat16>(), grad_x_k_fp32.data_ptr<float>(), bt_size, x.size(1), c_size, stream);
    } else if (bt_tile == 64) {
        launch_cmix_mix_backward_fused_vec2_kernel<64>(
            grad_out.data_ptr<at::BFloat16>(), x.data_ptr<at::BFloat16>(), x_k.data_ptr<at::BFloat16>(),
            grad_x.data_ptr<at::BFloat16>(), grad_x_k_fp32.data_ptr<float>(), bt_size, x.size(1), c_size, stream);
    } else if (bt_tile == 128) {
        launch_cmix_mix_backward_fused_vec2_kernel<128>(
            grad_out.data_ptr<at::BFloat16>(), x.data_ptr<at::BFloat16>(), x_k.data_ptr<at::BFloat16>(),
            grad_x.data_ptr<at::BFloat16>(), grad_x_k_fp32.data_ptr<float>(), bt_size, x.size(1), c_size, stream);
    } else {
        launch_cmix_mix_backward_fused_vec2_kernel<32>(
            grad_out.data_ptr<at::BFloat16>(), x.data_ptr<at::BFloat16>(), x_k.data_ptr<at::BFloat16>(),
            grad_x.data_ptr<at::BFloat16>(), grad_x_k_fp32.data_ptr<float>(), bt_size, x.size(1), c_size, stream);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const int64_t total_pairs = c_size / 2;
    const int cast_blocks = static_cast<int>(ceil_div(total_pairs, static_cast<int64_t>(CMIX_THREADS)));
    cast_float_to_bf16_vec2_kernel<<<cast_blocks, CMIX_THREADS, 0, stream>>>(
        grad_x_k_fp32.data_ptr<float>(),
        grad_x_k.data_ptr<at::BFloat16>(),
        total_pairs);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {grad_x, grad_x_k};
}

void relu_sq_inplace_cuda(torch::Tensor x) {
    const int64_t total_pairs = x.numel() / 2;
    auto stream = at::cuda::getCurrentCUDAStream();
    const int blocks = static_cast<int>(ceil_div(total_pairs, static_cast<int64_t>(CMIX_THREADS)));
    relu_sq_inplace_vec2_kernel<<<blocks, CMIX_THREADS, 0, stream>>>(x.data_ptr<at::BFloat16>(), total_pairs);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void relu_sq_backward_from_output_inplace_cuda(torch::Tensor grad_out, torch::Tensor out) {
    const int64_t total_pairs = out.numel() / 2;
    auto stream = at::cuda::getCurrentCUDAStream();
    const int blocks = static_cast<int>(ceil_div(total_pairs, static_cast<int64_t>(CMIX_THREADS)));
    relu_sq_backward_from_output_inplace_vec2_kernel<<<blocks, CMIX_THREADS, 0, stream>>>(
        grad_out.data_ptr<at::BFloat16>(),
        out.data_ptr<at::BFloat16>(),
        total_pairs);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace

std::vector<torch::Tensor> cmix_layer_forward_v5_cuda(
    torch::Tensor x,
    torch::Tensor x_k,
    torch::Tensor key_weight,
    torch::Tensor value_weight) {
    auto mixed = cmix_mix_forward_cuda(x, x_k);
    auto mixed_2d = mixed.view({-1, mixed.size(2)});
    // The key projection runs in bf16 (fast, and bounded); `act` is stored fp32 because the SQUARE
    // is what overflows. The value projection is therefore fp32 -- measured ~1% of a step.
    auto act = at::matmul(mixed_2d, key_weight.transpose(0, 1)).to(at::kFloat).contiguous();
    relu_sq_inplace_f32_cuda(act);
    auto out_2d = at::matmul(act, value_weight.to(at::kFloat).transpose(0, 1));
    auto out = out_2d.view({x.size(0), x.size(1), value_weight.size(0)}).to(x.dtype()).contiguous();
    return {out, mixed, act};
}

std::vector<torch::Tensor> cmix_layer_backward_v5_cuda(
    torch::Tensor grad_out,
    torch::Tensor x,
    torch::Tensor x_k,
    torch::Tensor key_weight,
    torch::Tensor value_weight,
    torch::Tensor mixed,
    torch::Tensor act) {
    auto grad_out_2d = grad_out.view({-1, grad_out.size(2)}).contiguous();
    auto mixed_2d = mixed.view({-1, mixed.size(2)}).contiguous();

    // `act` is fp32 here, so every matmul that touches it runs in fp32 and the weight gradients
    // come out fp32; the caller narrows them. grad_mixed is narrowed for the (bf16) mix backward.
    auto grad_value_weight = at::matmul(grad_out_2d.transpose(0, 1).to(at::kFloat), act);
    auto grad_hidden = at::matmul(grad_out_2d.to(at::kFloat), value_weight.to(at::kFloat)).contiguous();
    relu_sq_backward_from_output_inplace_f32_cuda(grad_hidden, act);
    auto grad_key_weight = at::matmul(grad_hidden.transpose(0, 1), mixed_2d.to(at::kFloat));
    auto grad_mixed_2d = at::matmul(grad_hidden, key_weight.to(at::kFloat)).contiguous();
    auto grad_mixed = grad_mixed_2d.view_as(x).to(at::kBFloat16);
    auto mix_grads = cmix_mix_backward_cuda(grad_mixed, x, x_k);

    return {
        mix_grads[0],
        mix_grads[1],
        grad_key_weight.contiguous(),
        grad_value_weight.contiguous(),
    };
}
''',
          'cpp': r'''// ---------------------------------------------------------------------------------------------
// sow_cmix_bf16 -- bf16 build of rwkv7_cmix_bf16_v5.cpp
//
// Vendored from BlinkDL/RWKV-LM, RWKV-v7/train_temp/cuda/rwkv7_cmix_bf16_v5.cpp (Apache-2.0, see NOTICE).
// // Replaces in the sow block: the whole SowChannelMix
//
// bf16 is the dtype upstream ships -- these kernels were written for it. The 2.1 tree previously
// ran an fp16 port of the same sources; that port was retired because fp16's 5-bit exponent cannot
// hold this model's residual stream (RUNS.md 8). bf16 carries fp32's 8-bit exponent, so the cmix
// / recurrence activation that overflowed fp16 cannot overflow here.
//
// Two deviations from upstream, both dtype-independent, carried over from the retired fp16 port:
//  1. atomic_add_float2() issues two component-wise atomics instead of one atomicAdd(float2*),
//     which CUDA only provides for sm_90+. Targets sm_86 (RTX 3060); sm_75 (T4) has no bf16 and
//     never loads this extension.
//  2. the recurrence `y` / `dy` stay fp32 (the post-recurrence activation), matching the Python
//     buffer contract of the fp32 reference arm.
//
// The registered library name is sow_cmix_bf16 (torch.ops symbols are global).
// ---------------------------------------------------------------------------------------------
#include <torch/extension.h>

#include <vector>

std::vector<torch::Tensor> cmix_layer_forward_v5_cuda(
    torch::Tensor x,
    torch::Tensor x_k,
    torch::Tensor key_weight,
    torch::Tensor value_weight);
std::vector<torch::Tensor> cmix_layer_backward_v5_cuda(
    torch::Tensor grad_out,
    torch::Tensor x,
    torch::Tensor x_k,
    torch::Tensor key_weight,
    torch::Tensor value_weight,
    torch::Tensor mixed,
    torch::Tensor act);
torch::Tensor cmix_mix_forward_v5_cuda(torch::Tensor x, torch::Tensor x_k);
std::vector<torch::Tensor> cmix_mix_backward_v5_cuda(torch::Tensor grad_out, torch::Tensor x, torch::Tensor x_k);

namespace {

void check_f32_cuda(const torch::Tensor& x, const char* name) {
    TORCH_CHECK(x.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, name, " must be fp32");
}

void check_bf16_cuda(const torch::Tensor& x, const char* name) {
    TORCH_CHECK(x.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16, name, " must be bf16");
}

} // namespace

std::vector<torch::Tensor> cmix_layer_forward_v5(
    torch::Tensor x,
    torch::Tensor x_k,
    torch::Tensor key_weight,
    torch::Tensor value_weight) {
    check_bf16_cuda(x, "x");
    check_bf16_cuda(x_k, "x_k");
    check_bf16_cuda(key_weight, "key_weight");
    check_bf16_cuda(value_weight, "value_weight");
    TORCH_CHECK(x.dim() == 3, "x must have shape [B, T, C]");
    TORCH_CHECK(x_k.dim() == 1, "x_k must have shape [C]");
    TORCH_CHECK(key_weight.dim() == 2, "key_weight must have shape [4C, C]");
    TORCH_CHECK(value_weight.dim() == 2, "value_weight must have shape [C, 4C]");
    TORCH_CHECK((x.size(2) % 2) == 0, "cmix v5 currently requires even C");
    TORCH_CHECK(x.size(2) == x_k.size(0), "channel size mismatch for x_k");
    TORCH_CHECK(key_weight.size(1) == x.size(2), "key_weight input dim mismatch");
    TORCH_CHECK(value_weight.size(1) == key_weight.size(0), "value_weight input dim mismatch");
    return cmix_layer_forward_v5_cuda(x, x_k, key_weight, value_weight);
}

std::vector<torch::Tensor> cmix_layer_backward_v5(
    torch::Tensor grad_out,
    torch::Tensor x,
    torch::Tensor x_k,
    torch::Tensor key_weight,
    torch::Tensor value_weight,
    torch::Tensor mixed,
    torch::Tensor act) {
    check_bf16_cuda(grad_out, "grad_out");
    check_bf16_cuda(x, "x");
    check_bf16_cuda(x_k, "x_k");
    check_bf16_cuda(key_weight, "key_weight");
    check_bf16_cuda(value_weight, "value_weight");
    check_bf16_cuda(mixed, "mixed");
    check_f32_cuda(act, "act");
    TORCH_CHECK((x.size(2) % 2) == 0, "cmix v5 currently requires even C");
    return cmix_layer_backward_v5_cuda(grad_out, x, x_k, key_weight, value_weight, mixed, act);
}

TORCH_LIBRARY(sow_cmix_bf16, m) {
    m.def("forward", cmix_layer_forward_v5);
    m.def("backward", cmix_layer_backward_v5);
}
'''},
    'sow_l2wrap_ce_bf16': {'cu': r'''// ---------------------------------------------------------------------------------------------
// sow_l2wrap_ce_bf16 -- bf16 build of rwkv7_l2wrap_ce_bf16_v2.cu
//
// Vendored from BlinkDL/RWKV-LM, RWKV-v7/train_temp/cuda/rwkv7_l2wrap_ce_bf16_v2.cu (Apache-2.0, see NOTICE).
// // Replaces in the sow block: chunked_ce_loss (cross-entropy + the L2Wrap auxiliary term)
//
// bf16 is the dtype upstream ships -- these kernels were written for it. The 2.1 tree previously
// ran an fp16 port of the same sources; that port was retired because fp16's 5-bit exponent cannot
// hold this model's residual stream (RUNS.md 8). bf16 carries fp32's 8-bit exponent, so the cmix
// / recurrence activation that overflowed fp16 cannot overflow here.
//
// Two deviations from upstream, both dtype-independent, carried over from the retired fp16 port:
//  1. atomic_add_float2() issues two component-wise atomics instead of one atomicAdd(float2*),
//     which CUDA only provides for sm_90+. Targets sm_86 (RTX 3060); sm_75 (T4) has no bf16 and
//     never loads this extension.
//  2. the recurrence `y` / `dy` stay fp32 (the post-recurrence activation), matching the Python
//     buffer contract of the fp32 reference arm.
//
// The registered library name is sow_l2wrap_ce_bf16 (torch.ops symbols are global).
// ---------------------------------------------------------------------------------------------
#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace {

constexpr float NEG_INF_F = -3.4028234663852886e+38F;

template <typename scalar_t>
__device__ inline float scalar_to_float(scalar_t x) {
    return static_cast<float>(x);
}

template <>
__device__ inline float scalar_to_float<at::BFloat16>(at::BFloat16 x) {
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&x));
}

template <typename scalar_t>
__device__ inline scalar_t float_to_scalar(float x) {
    return static_cast<scalar_t>(x);
}

template <>
__device__ inline at::BFloat16 float_to_scalar<at::BFloat16>(float x) {
    __nv_bfloat16 v = __float2bfloat16_rn(x);
    return *reinterpret_cast<at::BFloat16*>(&v);
}

__device__ inline void reduce_max_first(float& value, int& index, float other_value, int other_index) {
    if ((other_value > value) || (other_value == value && other_index < index)) {
        value = other_value;
        index = other_index;
    }
}

__device__ inline void warp_reduce_max_first(float& value, int& index) {
    unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other_value = __shfl_down_sync(mask, value, offset);
        int other_index = __shfl_down_sync(mask, index, offset);
        reduce_max_first(value, index, other_value, other_index);
    }
}

__device__ inline float warp_reduce_sum(float value) {
    unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(mask, value, offset);
    }
    return value;
}

template <typename scalar_t, int BLOCK_SIZE>
__global__ void l2wrap_ce_forward_v2_kernel(
    const scalar_t* __restrict__ logits,
    const int64_t* __restrict__ targets,
    float* __restrict__ lse,
    float* __restrict__ max_vals,
    int* __restrict__ argmax,
    float* __restrict__ loss_rows,
    int64_t rows,
    int64_t vocab) {
    int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int kWarps = BLOCK_SIZE / 32;
    const int64_t base = row * vocab;
    const int target = static_cast<int>(targets[row]);

    float local_max = NEG_INF_F;
    int local_idx = 0;
    float local_target = 0.0f;

    for (int64_t col = tid; col < vocab; col += BLOCK_SIZE) {
        const float v = scalar_to_float(logits[base + col]);
        reduce_max_first(local_max, local_idx, v, static_cast<int>(col));
        if (static_cast<int>(col) == target) {
            local_target = v;
        }
    }

    warp_reduce_max_first(local_max, local_idx);
    local_target = warp_reduce_sum(local_target);

    __shared__ float warp_val[16];
    __shared__ int warp_idx[16];
    __shared__ float warp_target[16];
    __shared__ float shared_max;
    if (lane == 0) {
        warp_val[warp] = local_max;
        warp_idx[warp] = local_idx;
        warp_target[warp] = local_target;
    }
    __syncthreads();

    if (warp == 0) {
        float block_max = lane < kWarps ? warp_val[lane] : NEG_INF_F;
        int block_idx = lane < kWarps ? warp_idx[lane] : 0;
        float target_val = lane < kWarps ? warp_target[lane] : 0.0f;
        warp_reduce_max_first(block_max, block_idx);
        target_val = warp_reduce_sum(target_val);
        if (lane == 0) {
            shared_max = block_max;
            max_vals[row] = block_max;
            argmax[row] = block_idx;
            warp_target[0] = target_val;
        }
    }
    __syncthreads();

    const float block_max = shared_max;
    float local_sum = 0.0f;
    for (int64_t col = tid; col < vocab; col += BLOCK_SIZE) {
        local_sum += __expf(scalar_to_float(logits[base + col]) - block_max);
    }
    local_sum = warp_reduce_sum(local_sum);

    if (lane == 0) {
        warp_val[warp] = local_sum;
    }
    __syncthreads();

    if (warp == 0) {
        float block_sum = lane < kWarps ? warp_val[lane] : 0.0f;
        block_sum = warp_reduce_sum(block_sum);
        if (lane == 0) {
            const float row_lse = logf(block_sum) + block_max;
            lse[row] = row_lse;
            loss_rows[row] = row_lse - warp_target[0];
        }
    }
}

__global__ void reduce_loss_kernel(
    const float* __restrict__ loss_rows,
    float* __restrict__ loss,
    int64_t rows) {
    constexpr int BLOCK_SIZE = 256;
    const int tid = threadIdx.x;
    float sum = 0.0f;
    for (int64_t idx = tid; idx < rows; idx += BLOCK_SIZE) {
        sum += loss_rows[idx];
    }
    sum = warp_reduce_sum(sum);

    __shared__ float warp_sum[8];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) {
        warp_sum[warp] = sum;
    }
    __syncthreads();
    if (warp == 0) {
        float block_sum = lane < 8 ? warp_sum[lane] : 0.0f;
        block_sum = warp_reduce_sum(block_sum);
        if (lane == 0) {
            loss[0] = block_sum / static_cast<float>(rows);
        }
    }
}

template <typename scalar_t, int BLOCK_SIZE>
__global__ void l2wrap_ce_backward_v2_kernel(
    const float* __restrict__ grad_loss,
    const scalar_t* __restrict__ logits,
    const int64_t* __restrict__ targets,
    const float* __restrict__ lse,
    const float* __restrict__ max_vals,
    const int* __restrict__ argmax,
    scalar_t* __restrict__ grad_logits,
    int64_t rows,
    int64_t vocab) {
    int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }

    const int tid = threadIdx.x;
    const int64_t base = row * vocab;
    const int target = static_cast<int>(targets[row]);
    const int max_idx = argmax[row];
    const float inv_rows = 1.0f / static_cast<float>(rows);
    const float ce_scale = grad_loss[0] * inv_rows;
    const float l2_val = max_vals[row] * (grad_loss[0] * 1.0e-4f * inv_rows);
    const float row_lse = lse[row];

    for (int64_t col = tid; col < vocab; col += BLOCK_SIZE) {
        float g = __expf(scalar_to_float(logits[base + col]) - row_lse) * ce_scale;
        if (static_cast<int>(col) == target) {
            g -= ce_scale;
        }
        if (static_cast<int>(col) == max_idx) {
            g += l2_val;
        }
        grad_logits[base + col] = float_to_scalar<scalar_t>(g);
    }
}

template <typename scalar_t, int BLOCK_SIZE>
void launch_l2wrap_ce_forward_v2_kernel(
    const scalar_t* logits,
    const int64_t* targets,
    float* lse,
    float* max_vals,
    int* argmax,
    float* loss_rows,
    int64_t rows,
    int64_t vocab,
    cudaStream_t stream) {
    dim3 blocks(static_cast<unsigned int>(rows));
    l2wrap_ce_forward_v2_kernel<scalar_t, BLOCK_SIZE><<<blocks, BLOCK_SIZE, 0, stream>>>(
        logits,
        targets,
        lse,
        max_vals,
        argmax,
        loss_rows,
        rows,
        vocab);
}

template <typename scalar_t, int BLOCK_SIZE>
void launch_l2wrap_ce_backward_v2_kernel(
    const float* grad_loss,
    const scalar_t* logits,
    const int64_t* targets,
    const float* lse,
    const float* max_vals,
    const int* argmax,
    scalar_t* grad_logits,
    int64_t rows,
    int64_t vocab,
    cudaStream_t stream) {
    dim3 blocks(static_cast<unsigned int>(rows));
    l2wrap_ce_backward_v2_kernel<scalar_t, BLOCK_SIZE><<<blocks, BLOCK_SIZE, 0, stream>>>(
        grad_loss,
        logits,
        targets,
        lse,
        max_vals,
        argmax,
        grad_logits,
        rows,
        vocab);
}

} // namespace

std::vector<torch::Tensor> l2wrap_ce_forward_v2_cuda(
    torch::Tensor logits,
    torch::Tensor targets,
    int64_t vocab) {
    const int64_t rows = logits.numel() / vocab;
    auto meta_opts = torch::TensorOptions().device(logits.device()).dtype(torch::kFloat32);
    auto int_opts = torch::TensorOptions().device(logits.device()).dtype(torch::kInt32);
    auto lse = torch::empty({rows}, meta_opts);
    auto max_vals = torch::empty({rows}, meta_opts);
    auto argmax = torch::empty({rows}, int_opts);
    auto loss_rows = torch::empty({rows}, meta_opts);
    auto loss = torch::empty({}, meta_opts);

    auto stream = at::cuda::getCurrentCUDAStream();
    constexpr int threads = 512;
    if (logits.scalar_type() == torch::kBFloat16) {
        launch_l2wrap_ce_forward_v2_kernel<at::BFloat16, threads>(
            logits.data_ptr<at::BFloat16>(),
            targets.data_ptr<int64_t>(),
            lse.data_ptr<float>(),
            max_vals.data_ptr<float>(),
            argmax.data_ptr<int>(),
            loss_rows.data_ptr<float>(),
            rows,
            vocab,
            stream);
    } else {
        launch_l2wrap_ce_forward_v2_kernel<float, threads>(
            logits.data_ptr<float>(),
            targets.data_ptr<int64_t>(),
            lse.data_ptr<float>(),
            max_vals.data_ptr<float>(),
            argmax.data_ptr<int>(),
            loss_rows.data_ptr<float>(),
            rows,
            vocab,
            stream);
    }
    reduce_loss_kernel<<<1, 256, 0, stream>>>(loss_rows.data_ptr<float>(), loss.data_ptr<float>(), rows);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {loss, lse, max_vals, argmax};
}

torch::Tensor l2wrap_ce_backward_v2_cuda(
    torch::Tensor grad_loss,
    torch::Tensor logits,
    torch::Tensor targets,
    torch::Tensor lse,
    torch::Tensor max_vals,
    torch::Tensor argmax,
    int64_t vocab) {
    const int64_t rows = logits.numel() / vocab;
    auto grad_logits = torch::empty_like(logits);
    auto stream = at::cuda::getCurrentCUDAStream();
    constexpr int threads = 512;
    if (logits.scalar_type() == torch::kBFloat16) {
        launch_l2wrap_ce_backward_v2_kernel<at::BFloat16, threads>(
            grad_loss.data_ptr<float>(),
            logits.data_ptr<at::BFloat16>(),
            targets.data_ptr<int64_t>(),
            lse.data_ptr<float>(),
            max_vals.data_ptr<float>(),
            argmax.data_ptr<int>(),
            grad_logits.data_ptr<at::BFloat16>(),
            rows,
            vocab,
            stream);
    } else {
        launch_l2wrap_ce_backward_v2_kernel<float, threads>(
            grad_loss.data_ptr<float>(),
            logits.data_ptr<float>(),
            targets.data_ptr<int64_t>(),
            lse.data_ptr<float>(),
            max_vals.data_ptr<float>(),
            argmax.data_ptr<int>(),
            grad_logits.data_ptr<float>(),
            rows,
            vocab,
            stream);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return grad_logits;
}
''',
          'cpp': r'''// ---------------------------------------------------------------------------------------------
// sow_l2wrap_ce_bf16 -- bf16 build of rwkv7_l2wrap_ce_bf16_v2.cpp
//
// Vendored from BlinkDL/RWKV-LM, RWKV-v7/train_temp/cuda/rwkv7_l2wrap_ce_bf16_v2.cpp (Apache-2.0, see NOTICE).
// // Replaces in the sow block: chunked_ce_loss (cross-entropy + the L2Wrap auxiliary term)
//
// bf16 is the dtype upstream ships -- these kernels were written for it. The 2.1 tree previously
// ran an fp16 port of the same sources; that port was retired because fp16's 5-bit exponent cannot
// hold this model's residual stream (RUNS.md 8). bf16 carries fp32's 8-bit exponent, so the cmix
// / recurrence activation that overflowed fp16 cannot overflow here.
//
// Two deviations from upstream, both dtype-independent, carried over from the retired fp16 port:
//  1. atomic_add_float2() issues two component-wise atomics instead of one atomicAdd(float2*),
//     which CUDA only provides for sm_90+. Targets sm_86 (RTX 3060); sm_75 (T4) has no bf16 and
//     never loads this extension.
//  2. the recurrence `y` / `dy` stay fp32 (the post-recurrence activation), matching the Python
//     buffer contract of the fp32 reference arm.
//
// The registered library name is sow_l2wrap_ce_bf16 (torch.ops symbols are global).
// ---------------------------------------------------------------------------------------------
#include <torch/extension.h>

#include <vector>

std::vector<torch::Tensor> l2wrap_ce_forward_v2_cuda(torch::Tensor logits, torch::Tensor targets, int64_t vocab);
torch::Tensor l2wrap_ce_backward_v2_cuda(
    torch::Tensor grad_loss,
    torch::Tensor logits,
    torch::Tensor targets,
    torch::Tensor lse,
    torch::Tensor max_vals,
    torch::Tensor argmax,
    int64_t vocab);

namespace {

void check_cuda_contiguous(const torch::Tensor& x, const char* name) {
    TORCH_CHECK(x.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), name, " must be contiguous");
}

int64_t check_logits_targets(const torch::Tensor& logits, const torch::Tensor& targets) {
    check_cuda_contiguous(logits, "logits");
    check_cuda_contiguous(targets, "targets");
    TORCH_CHECK(logits.dim() >= 2, "logits must have at least 2 dims");
    TORCH_CHECK(logits.size(-1) > 0, "vocab must be positive");
    TORCH_CHECK(
        logits.scalar_type() == torch::kBFloat16 || logits.scalar_type() == torch::kFloat32,
        "logits must be bf16 or fp32");
    TORCH_CHECK(targets.scalar_type() == torch::kLong, "targets must be int64");
    const int64_t vocab = logits.size(-1);
    TORCH_CHECK(targets.numel() == logits.numel() / vocab, "targets shape mismatch");
    return vocab;
}

} // namespace

std::vector<torch::Tensor> forward(torch::Tensor logits, torch::Tensor targets) {
    const int64_t vocab = check_logits_targets(logits, targets);
    return l2wrap_ce_forward_v2_cuda(logits, targets, vocab);
}

torch::Tensor backward(
    torch::Tensor grad_loss,
    torch::Tensor logits,
    torch::Tensor targets,
    torch::Tensor lse,
    torch::Tensor max_vals,
    torch::Tensor argmax) {
    const int64_t vocab = check_logits_targets(logits, targets);
    check_cuda_contiguous(grad_loss, "grad_loss");
    check_cuda_contiguous(lse, "lse");
    check_cuda_contiguous(max_vals, "max_vals");
    check_cuda_contiguous(argmax, "argmax");
    TORCH_CHECK(grad_loss.scalar_type() == torch::kFloat32, "grad_loss must be fp32");
    TORCH_CHECK(lse.scalar_type() == torch::kFloat32, "lse must be fp32");
    TORCH_CHECK(max_vals.scalar_type() == torch::kFloat32, "max_vals must be fp32");
    TORCH_CHECK(argmax.scalar_type() == torch::kInt, "argmax must be int32");
    const int64_t rows = logits.numel() / vocab;
    TORCH_CHECK(grad_loss.numel() == 1, "grad_loss must be scalar");
    TORCH_CHECK(lse.numel() == rows, "lse shape mismatch");
    TORCH_CHECK(max_vals.numel() == rows, "max_vals shape mismatch");
    TORCH_CHECK(argmax.numel() == rows, "argmax shape mismatch");
    return l2wrap_ce_backward_v2_cuda(grad_loss, logits, targets, lse, max_vals, argmax, vocab);
}


TORCH_LIBRARY(sow_l2wrap_ce_bf16, m) {
    m.def("forward(Tensor logits, Tensor targets) -> Tensor[]");
    m.def("backward(Tensor grad_loss, Tensor logits, Tensor targets, Tensor lse, Tensor max_vals, Tensor argmax) -> Tensor");
}

TORCH_LIBRARY_IMPL(sow_l2wrap_ce_bf16, CUDA, m) {
    m.impl("forward", &forward);
    m.impl("backward", &backward);
}
'''},
    'sow_recurrence': {'cu': r'''#include <cuda_bf16.h>
#include <assert.h>

using bf = float;
__device__ inline float to_float(const bf & u) { return u; }
__device__ inline bf to_bf(const float & u) { return u; }

typedef bf * __restrict__ F_;

__global__ void forward_kernel(int T, int H, F_ w_, F_ q_, F_ k_, F_ v_, F_ a_, F_ b_, bf* y_, float* s_, float* sa_) {
    constexpr int C = _C_;
    int bb = blockIdx.y, hh = blockIdx.x, i = threadIdx.x;

    float state[C] = {0};
    __shared__ float q[C], k[C], w[C], a[C], b[C];

    for (int t = 0; t < T; t++) {
        int ind = bb*T*H*C + t*H*C + hh * C + i;
        __syncthreads();
        q[i] = to_float(q_[ind]);
        w[i] = __expf(-__expf(to_float(w_[ind])));
        k[i] = to_float(k_[ind]);
        a[i] = to_float(a_[ind]);
        b[i] = to_float(b_[ind]);
        __syncthreads();

        float sa = 0;
#pragma unroll
        for (int j = 0; j < C; j++) {
            sa += a[j] * state[j];
        }
        sa_[ind] = sa;

        float v = to_float(v_[ind]);
        float y = 0;
#pragma unroll
        for (int j = 0; j < C; j++) {
            float& s = state[j];
            s = s * w[j] + sa * b[j] + k[j] * v;
            y += s * q[j];
        }
        y_[ind] = to_bf(y);

        if ((t+1)%_CHUNK_LEN_ == 0) {
            int base = (bb*H+hh)*(T/_CHUNK_LEN_)*C*C + (t/_CHUNK_LEN_)*C*C + i;
#pragma unroll
            for (int j = 0; j < C; j++) {
                s_[base + j*C] = state[j];
            }
        }
    }
}

__global__ void backward_kernel(int T, int H, F_ w_, F_ q_, F_ k_, F_ v_, F_ a_, F_ b_, F_ dy_, float * __restrict__ s_, float * __restrict__ sa_, bf* dw_, bf* dq_, bf* dk_, bf* dv_, bf* da_, bf* db_) {
    constexpr int C = _C_;
    int bb = blockIdx.y, hh = blockIdx.x, i = threadIdx.x;

    float stateT[C] = {0}, dstate[C] = {0}, dstateT[C] = {0};
    __shared__ float w[C], q[C], k[C], v[C], a[C], b[C], dy[C], sa[C], dSb_shared[C];
    float qi, wi, ki, ai, bi, dyi;

    for (int t = T-1; t >= 0; t--) {
        int ind = bb*T*H*C + t*H*C + hh * C + i;
        __syncthreads();
        q[i] = qi = to_float(q_[ind]);
        float wi_fac = -__expf(to_float(w_[ind]));
        w[i] = wi = __expf(wi_fac);
        k[i] = ki = to_float(k_[ind]);
        a[i] = ai = to_float(a_[ind]);
        b[i] = bi = to_float(b_[ind]);
        v[i] = to_float(v_[ind]);
        dy[i] = dyi = to_float(dy_[ind]);
        sa[i] = sa_[ind];
        __syncthreads();

        if ((t+1)%_CHUNK_LEN_ == 0) {
            int base = (bb*H+hh)*(T/_CHUNK_LEN_)*C*C + (t/_CHUNK_LEN_)*C*C + i*C;
#pragma unroll
            for (int j = 0; j < C; j++) {
                stateT[j] = s_[base + j];
            }
        }

        float dq = 0;
#pragma unroll
        for (int j = 0; j < C; j++) {
            dq += stateT[j]*dy[j];
        }
        dq_[ind] = to_bf(dq);

        float iwi = 1.0f/wi;
#pragma unroll
        for (int j = 0; j < C; j++) {
            stateT[j] = (stateT[j] - ki*v[j] - bi*sa[j]) * iwi;
            dstate[j] += dyi * q[j];
            dstateT[j] += qi * dy[j];
        }

        float dw = 0, dk = 0, dv = 0, db = 0, dSb = 0;
#pragma unroll
        for (int j = 0; j < C; j++) {
            dw += dstateT[j]*stateT[j];
            dk += dstateT[j]*v[j];
            dv += dstate[j]*k[j];
            dSb += dstate[j]*b[j];
            db += dstateT[j]*sa[j];
        }
        dw_[ind] = to_bf(dw * wi * wi_fac);
        dk_[ind] = to_bf(dk);
        dv_[ind] = to_bf(dv);
        db_[ind] = to_bf(db);

        __syncthreads();
        dSb_shared[i] = dSb;
        __syncthreads();

        float da = 0;
#pragma unroll
        for (int j = 0; j < C; j++) {
            da += stateT[j]*dSb_shared[j];
        }
        da_[ind] = to_bf(da);

#pragma unroll
        for (int j = 0; j < C; j++) {
            dstate[j] = dstate[j]*w[j] + dSb * a[j];
            dstateT[j] = dstateT[j]*wi + ai * dSb_shared[j];
        }
    }
}

void cuda_forward(int B, int T, int H, bf*w, bf*q, bf*k, bf*v, bf*z, bf*a, bf*y, float*s, float*sa) {
    forward_kernel<<<dim3(H,B), dim3(_C_)>>>(T,H,w,q,k,v,z,a,y,s,sa);
}
void cuda_backward(int B, int T, int H, bf*w, bf*q, bf*k, bf*v, bf*z, bf*a, bf*dy, float*s, float*sa, bf*dw, bf*dq, bf*dk, bf*dv, bf*dz, bf*da) {
    assert(T%_CHUNK_LEN_ == 0);
    backward_kernel<<<dim3(H,B), dim3(_C_)>>>(T,H,w,q,k,v,z,a,dy,s,sa,dw,dq,dk,dv,dz,da);
}
''',
          'cpp': r'''#include <torch/extension.h>
#include <cuda_bf16.h>
using bf = float;

void cuda_forward(int B, int T, int H, bf*w, bf*q, bf*k, bf*v, bf*z, bf*a, bf*y, float*s, float*sa);

void forward(torch::Tensor &w, torch::Tensor &q, torch::Tensor &k, torch::Tensor &v, torch::Tensor &z, torch::Tensor &a, torch::Tensor &y, torch::Tensor &s, torch::Tensor &sa) {
    int B = w.sizes()[0], T = w.sizes()[1], H = w.sizes()[2];
    cuda_forward(B, T, H, (bf*)w.data_ptr(), (bf*)q.data_ptr(), (bf*)k.data_ptr(), (bf*)v.data_ptr(), (bf*)z.data_ptr(), (bf*)a.data_ptr(), (bf*)y.data_ptr(), (float*)s.data_ptr(), (float*)sa.data_ptr());
}

void cuda_backward(int B, int T, int H, bf*w, bf*q, bf*k, bf*v, bf*z, bf*a, bf*dy, float*s, float*sa, bf*dw, bf*dq, bf*dk, bf*dv, bf*dz, bf*da);

void backward(torch::Tensor &w, torch::Tensor &q, torch::Tensor &k, torch::Tensor &v, torch::Tensor &z, torch::Tensor &a, torch::Tensor &dy,
        torch::Tensor &s, torch::Tensor &sa, torch::Tensor &dw, torch::Tensor &dq, torch::Tensor &dk, torch::Tensor &dv, torch::Tensor &dz, torch::Tensor &da) {
    int B = w.sizes()[0], T = w.sizes()[1], H = w.sizes()[2];
    cuda_backward(B, T, H, (bf*)w.data_ptr(), (bf*)q.data_ptr(), (bf*)k.data_ptr(), (bf*)v.data_ptr(), (bf*)z.data_ptr(), (bf*)a.data_ptr(), (bf*)dy.data_ptr(),
            (float*)s.data_ptr(), (float*)sa.data_ptr(), (bf*)dw.data_ptr(), (bf*)dq.data_ptr(), (bf*)dk.data_ptr(), (bf*)dv.data_ptr(), (bf*)dz.data_ptr(), (bf*)da.data_ptr());
}

TORCH_LIBRARY(sow_recurrence, m) {
    m.def("forward(Tensor w, Tensor q, Tensor k, Tensor v, Tensor z, Tensor a, Tensor(a!) y, Tensor(b!) s, Tensor(c!) sa) -> ()");
    m.def("backward(Tensor w, Tensor q, Tensor k, Tensor v, Tensor z, Tensor a, Tensor dy, Tensor s, Tensor sa, Tensor(a!) dw, Tensor(b!) dq, Tensor(c!) dk, Tensor(d!) dv, Tensor(e!) dz, Tensor(f!) da) -> ()");
}

TORCH_LIBRARY_IMPL(sow_recurrence, CUDA, m) {
    m.impl("forward", &forward);
    m.impl("backward", &backward);
}
'''},
}
# ==== END EMBEDDED ====

# ext name -> (files, cuda flags, was it needed)
def _kernel_plan(cfg, need_fused, need_narrow):
    """Only the extensions this run can actually reach. A smoke with use_fused=False, fp32 dtype
    compiles exactly one kernel instead of nine."""
    plan = []
    if need_narrow:
        plan.append(("sow_recurrence_bf16", ["sow_recurrence_bf16"],
                     ["-D_N_=%d" % HEAD_SIZE, "-D_CHUNK_LEN_=%d" % CHUNK_LEN]))
    else:
        plan.append(("sow_recurrence", ["sow_recurrence"],
                     ["-D_C_=%d" % HEAD_SIZE, "-D_CHUNK_LEN_=%d" % CHUNK_LEN]))
    if need_fused:
        plan.append(("sow_tmix_bf16",
                     ["sow_tmix_mix6_bf16", "sow_tmix_kk_pre_bf16", "sow_tmix_lnx_rkvres_xg_bf16",
                      "sow_tmix_a_gate_bf16", "sow_tmix_vres_gate_bf16"],
                     ["-D_N_=%d" % HEAD_SIZE, "-D_CHUNK_LEN_=%d" % CHUNK_LEN]))
        plan.append(("sow_cmix_bf16", ["sow_cmix_bf16"],
                     ["-D_N_=%d" % HEAD_SIZE, "-D_CHUNK_LEN_=%d" % CHUNK_LEN]))
        plan.append(("sow_l2wrap_ce_bf16", ["sow_l2wrap_ce_bf16"],
                     ["-D_N_=%d" % HEAD_SIZE, "-D_CHUNK_LEN_=%d" % CHUNK_LEN]))
    return plan


_COMMON_FLAGS = ["-res-usage", "--use_fast_math", "-O3", "-Xptxas -O3", "--extra-device-vectorization"]

# The fp32 reference recurrence is 2.0/sow-math's kernel, copied over under its original file names
# so the two trees stay diffable; only the entry name differs.
_DISK_ALIAS = {"sow_recurrence": ("sow_recurrence_cuda", "sow_recurrence_op")}


def _source_of(name, ext, work_dir):
    """On-disk wins (local dev, and the reviewable copy); the embedded string is the single-file
    fallback the Kaggle runner needs."""
    here = os.path.dirname(os.path.abspath(__file__))
    disk = _DISK_ALIAS.get(name, (name, name))[0 if ext == "cu" else 1]
    for cand in (os.path.join(here, "kernels", f"{disk}.{ext}"),
                 os.path.join(here, "cuda", f"{disk}.{ext}")):
        if os.path.exists(cand):
            return open(cand).read(), "disk"
    if name in EMBEDDED:
        return EMBEDDED[name][ext], "embedded"
    sys.exit(f"[kernel] {disk}.{ext} not found on disk and not embedded — run scripts/embed_kernels.py")


def write_and_load_kernels(cfg, work_dir, need_fused, need_narrow):
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", os.path.join(work_dir, "torch_ext"))
    # Write the sources INSIDE the extension cache, not into <out_dir>/cuda_src. ninja keys its
    # build on the source PATHS, so sources that move with out_dir make every new out_dir a full
    # ~3-minute rebuild even when TORCH_EXTENSIONS_DIR is shared. Pinning them to the cache means
    # `TORCH_EXTENSIONS_DIR=./out_fused/torch_ext` really does reuse the compiled kernels across
    # smoke / bench / real runs.
    cuda_dir = os.path.join(os.environ["TORCH_EXTENSIONS_DIR"], "cuda_src")
    os.makedirs(cuda_dir, exist_ok=True)
    t_all = time.time()
    for ext_name, files, flags in _kernel_plan(cfg, need_fused, need_narrow):
        srcs, origin = [], set()
        for base in files:
            for ext in ("cu", "cpp"):
                text, where = _source_of(base, ext, work_dir)
                origin.add(where)
                path = os.path.join(cuda_dir, f"{base}.{ext}")
                # Only touch the file when the content really changed. A blind rewrite bumps the
                # mtime, and ninja then rebuilds all 4 extensions (~3.5 min) even when the cache is
                # warm -- which made every new run look like a cold start.
                if not os.path.exists(path) or open(path).read() != text:
                    open(path, "w").write(text)
                srcs.append(path)
        t0 = time.time()
        load(name=ext_name, sources=srcs, is_python_module=False, verbose=False,
             extra_cuda_cflags=_COMMON_FLAGS + flags)
        print(f"[kernel] {ext_name:22s} {len(srcs)} src ({'/'.join(sorted(origin))}) "
              f"compiled in {time.time()-t0:.0f}s", flush=True)
    print(f"[kernel] all extensions ready in {time.time()-t_all:.0f}s", flush=True)


########################################################################################################
# Ternary quantisation -- inline copy of sow_math_fp32_quant.py
#
# A Kaggle script kernel uploads a single file, so this cannot import the sibling module.
# NOTE (2026-10-22): the sibling `sow_math_fp32_quant.py` is NOT kept in step with this copy and no
# test checks that it is -- nothing imports it (its own header says it is the retired fp16 build), so
# the old claim here that "test_sow_math_fp32.py asserts this copy and the module agree" was false.
# Edit HERE; port deliberately and re-run the tests if the module is ever revived.
########################################################################################################

TERNARY_EPS = 1e-5
_GRAD_FP32 = [True]        # set from cfg["grad_fp32"] at build time
_CODES_DT = ["int8"]       # set from cfg["codes_dtype"]: how the ternary codes are HELD in VRAM
_SHIFTS = {}               # per-device [0,2,4,6] uint8, built lazily by the codec


def _norm_dt(dt):
    """Normalise a dtype selector to a torch dtype, or None meaning "full fp32".

    Accepts the historical booleans as well as real dtypes, so old call sites that pass
    f16=True/False keep meaning fp16/fp32 while the dtype-policy code can ask for bfloat16."""
    if dt is True:
        return torch.float16
    if dt is False or dt is None:
        return None
    return dt


def _cfg_dt(cfg):
    """The compute dtype a cfg resolves to: the resolved `compute_dt` when resolve_dtype() ran,
    else derived from the historical fp16/bf16 booleans so direct callers (tests) keep working."""
    if "compute_dt" in cfg:
        return cfg["compute_dt"]
    if cfg.get("bf16"):
        return torch.bfloat16
    return torch.float16 if cfg.get("fp16") else None


_CODE_CACHE = {}
PRELOAD_MAX_BYTES = 2 << 30   # Sampler: read corpora up to 2 GiB fully into RAM (see Sampler)


def clear_code_cache():
    """Called once per training step: the ternary codes are identical for the whole of a step, and a
    grad-checkpointed recompute re-derives them, so without a cache every matrix is quantised at
    least twice. `w._version` increments on every in-place write, so a stale key cannot survive an
    optimiser step even if this were never called."""
    _CODE_CACHE.clear()


def weight_quant(w):
    """b1.58 ternary weights, fp32. The reference formula."""
    dt = w.dtype
    wf = w.detach().float()
    s = wf.abs().mean().clamp_(min=TERNARY_EPS)
    return (wf / s).round_().clamp_(-1, 1).mul_(s).to(dt)


def activation_quant(x):
    """int8 activation fake-quant, per-token (last-dim) absmax. Keeps x's dtype."""
    dt = x.dtype
    xf = x.detach().float()
    s = 127.0 / xf.abs().amax(dim=-1, keepdim=True).clamp_(min=1e-5)
    return (xf * s).round_().clamp_(-128, 127).div_(s).to(dt)


def _shifts(device):
    key = device if isinstance(device, str) else str(device)
    t = _SHIFTS.get(key)
    if t is None:
        t = torch.tensor([0, 2, 4, 6], dtype=torch.uint8, device=device)
        _SHIFTS[key] = t
    return t


def _numel(shape):
    n = 1
    for s in shape:
        n *= int(s)
    return n


def pack_ternary(code):
    """{-1,0,+1} -> uint8, 4 codes/byte little-endian: GGML's Q2_0 bit layout, so the codes a run
    produces are readable by a llama.cpp-style loader without a re-encode.

    Branchless on purpose -- `b[code > 0] = 1` is a nonzero() plus a scatter per assignment and that
    dominates the cost on GPU. Code 0b11 is never emitted: a ternary set uses 2 of the 4 states, so
    20,8 % of the 2-bit space stays dead (the same defect QUANT.md 2.2 finds in Q2_0 itself)."""
    nib = (code > 0).to(torch.uint8) + ((code < 0).to(torch.uint8) << 1)
    flat = nib.flatten()
    pad = (-flat.numel()) % 4
    if pad:
        flat = torch.cat([flat, flat.new_zeros(pad)])
    # dtype= is load-bearing, not cosmetic: torch SUMS integers by promoting them to int64, so a
    # plain .sum(dim=1) here hands back 8 bytes per 4 codes -- 2 B/weight, twice what int8 storage
    # costs and eight times what this function claims. The four nibbles are bit-disjoint (<<0/2/4/6
    # of values 0..3), so the sum cannot exceed 255 and uint8 is exact.
    return (flat.view(-1, 4) << _shifts(code.device)).sum(dim=1, dtype=torch.uint8).contiguous()


def unpack_ternary(packed, shape):
    """uint8 packed -> float32 {-1,0,+1} of `shape`. Two comparisons instead of a gather, and 0b11
    lands on 0 exactly like sow_math_packed_io._UNPACK_LUT does."""
    nib = (packed.unsqueeze(1) >> _shifts(packed.device)) & 3
    v = (nib == 1).to(torch.float32) - (nib == 2).to(torch.float32)
    return v.flatten()[:_numel(shape)].view(shape)


def w_eff_of(codes, scale, dt, store, shape):
    """Rebuild the matrix the GEMM actually reads -- the restore-at-compute half of the deal.

    All three arms return bit-identical values, which is what makes this a STORAGE change and not a
    QAT arm: the code set is {-1, 0, +1}, exactly representable in fp32, in int8 and in 2 bits, and
    `scale` is narrowed to `dt` the same way whichever store carried the codes.
    """
    compute = dt if dt is not None else torch.float32
    if store == "fp32":
        return codes * scale
    if store == "int8":
        return codes.to(compute) * scale
    if store == "pack2":
        return unpack_ternary(codes, shape).to(compute) * scale
    raise ValueError(f"unknown codes_dtype {store!r} (want fp32 | int8 | pack2)")


def ternary_codes(w, dt=None, store=None):
    """(codes, scale), W_eff = codes * scale ~= w, held in `store` = fp32 | int8 | pack2.

    The rounding decision is made in fp32 and only the RESULT is narrowed; and `scale` is
    mean(|w|), the dequantisation step, not its reciprocal -- inverting it rounds every code to 0
    and leaves a pure residual network that still trains (V3_TRACKING.md bug #1). The [ternary]
    report exists to catch that. `dt` is a compute dtype (fp16/bf16) or None for fp32.

    The fp32 MASTER weight is not going anywhere: under the STE dW_eff/dw == 1, so the gradient is a
    real-valued dense tensor and AdamW needs somewhere to accumulate a sub-scale update. QUANT.md 3.3
    says the same thing from the other side -- drop ternary and the coarse master scores 0/500. Only
    the DERIVED copy (what the cache holds) gets narrowed here.
    """
    dt = _norm_dt(dt)
    store = store or _CODES_DT[0]
    wf = w.detach().float()
    scale = wf.abs().mean().clamp_min(TERNARY_EPS)
    code = (wf / scale).round_().clamp_(-1.0, 1.0)
    if dt is not None:
        scale = scale.to(dt)
    if store == "fp32":
        return (code.to(dt) if dt is not None else code), scale
    if store == "int8":
        return code.to(torch.int8), scale
    if store == "pack2":
        return pack_ternary(code), scale
    raise ValueError(f"unknown codes_dtype {store!r} (want fp32 | int8 | pack2)")


def ternary_weight(w, dt=None, cache=True):
    """The one call the GEMM paths make: cached codes, dequantised to the compute dtype."""
    store = _CODES_DT[0]
    dt = _norm_dt(dt)
    codes, scale = (cached_codes if cache else ternary_codes)(w, dt, store)
    return w_eff_of(codes, scale, dt, store, w.shape)


def cached_codes(w, dt=None, store=None):
    dt = _norm_dt(dt)
    store = store or _CODES_DT[0]
    key = (w.data_ptr(), w._version, dt, store)
    hit = _CODE_CACHE.get(key)
    if hit is None:
        hit = ternary_codes(w, dt, store)
        if len(_CODE_CACHE) > 512:
            _CODE_CACHE.clear()
        _CODE_CACHE[key] = hit
    return hit


def ternary_stats(w):
    # forced to the fp32 store: the == -1 / == 0 / == 1 tests below need per-element codes, and
    # int8 gives them but pack2 would report the nibble histogram of a packed buffer instead.
    code, _ = ternary_codes(w, None, "fp32")
    n = code.numel()
    return {"neg": (code == -1).sum().item() / n,
            "zero": (code == 0).sum().item() / n,
            "pos": (code == 1).sum().item() / n}


class TernaryLinearFn(torch.autograd.Function):
    """y = ste_quant(x) @ ternary(w)^T, both GEMMs on tensor cores when f16.

        forward   xq = x + (actq(x) - x).detach();  W_eff = code * scale;  y = xq @ W_eff^T
        backward  dx = dy @ W_eff      (STE hands it straight to x)
                  dw = dy^T @ xq       (dW_eff/dw == 1 under the STE, so no scale factor)

    `codes` is rebuilt in backward rather than saved: saving the dequantised matrix would hold a
    second copy of the whole backbone from forward to backward. With cache_codes the rebuild is free
    within a step, and it only ever touches the small store (int8/pack2), never a 4 B/param fp32
    code -- the dequantised matrix exists one layer at a time."""

    @staticmethod
    def forward(ctx, x, w, dt, cache, grad_fp32=True):
        dt = _norm_dt(dt)
        store = _CODES_DT[0]          # read once and carried on ctx: forward and backward must
                                      # dequantise under the SAME store even if a bench sweep flips
                                      # the global between them
        with torch.no_grad():
            if dt is not None:
                x = x.to(dt)
            xq = x + (activation_quant(x) - x)
            codes, scale = (cached_codes if cache else ternary_codes)(w, dt, store)
            w_eff = w_eff_of(codes, scale, dt, store, w.shape)
        ctx.save_for_backward(xq, w)
        ctx.dt = dt
        ctx.store = store
        ctx.cache = bool(cache)
        ctx.grad_fp32 = bool(grad_fp32)
        return xq @ w_eff.t()

    @staticmethod
    def backward(ctx, dy):
        xq, w = ctx.saved_tensors
        codes, scale = (cached_codes if ctx.cache else ternary_codes)(w, ctx.dt, ctx.store)
        w_eff = w_eff_of(codes, scale, ctx.dt, ctx.store, w.shape)
        dx = dy @ w_eff
        dyf = dy.reshape(-1, dy.shape[-1])
        xqf = xq.reshape(-1, xq.shape[-1])
        if ctx.dt is not None and ctx.grad_fp32:
            # The weight gradient is a sum over B*T rows. A narrowed sum can overflow (fp16) or lose
            # the low bits (bf16) long before the values themselves look large; an inf/nan in one
            # element makes m/sqrt(v) poison AdamW. dx can stay narrowed -- it feeds narrowed
            # activations anyway.
            dw = dyf.float().transpose(0, 1) @ xqf.float()
        else:
            dw = dyf.transpose(0, 1) @ xqf
        return dx, dw.to(w.dtype), None, None, None


def backbone_linear(x, w, bitnet=True, dt=None, cache=True):
    """`dt` is the compute dtype (bf16) or None for full fp32. The historical booleans are still
    accepted (True=fp16, False=fp32) so old call sites keep working."""
    dt = _norm_dt(dt)
    if not bitnet:
        return F.linear(x.to(dt), w.to(dt)) if dt is not None else F.linear(x, w)
    return TernaryLinearFn.apply(x, w, dt, cache, _GRAD_FP32[0])


class BitLinearFP16(nn.Linear):
    """nn.Linear subclass, so every line of the reference init code keeps working untouched.
    (`dt` is the compute dtype: bf16, or None for fp32.)"""

    def __init__(self, in_features, out_features, bitnet=True, dt=None, cache=True, bias=False):
        super().__init__(in_features, out_features, bias=bias)
        self.bitnet = bitnet
        self.dt = _norm_dt(dt)
        self.cache_codes = cache

    def forward(self, x):
        return backbone_linear(x, self.weight, self.bitnet, self.dt, self.cache_codes)


########################################################################################################
# Fused fp16 kernels -- autograd wrappers around the torch.ops the extensions registered.
#
# Every returned gradient is the kernel's own dr/dw/... except where upstream's Python side folds
# one away (vres_gate returns grad_pre over the pre-activation, which upstream splits into the
# [C] v0 parameter and the [B,T,C] v12 with a sum over the batch/time axes -- see below).
########################################################################################################

class RecurrenceFn(torch.autograd.Function):
    """WKV-7 recurrence. The dispatch is:

      dt == bf16 -> the ported rwkv7_clampw_v3 bf16 kernel (it takes the RAW w);
      dt == fp32 -> the fp32 kernel from 2.0/sow-math, the exact sow-ternary reference arm.
    """

    @staticmethod
    def forward(ctx, r, w, k, v, a, b, dt):
        dt = _norm_dt(dt)
        B, T, H, C = r.shape
        assert T % CHUNK_LEN == 0, "ctx_len must be divisible by 16"
        assert C == HEAD_SIZE
        bf16_kernel = (dt == torch.bfloat16)
        r, w, k, v, a, b = [t.contiguous() for t in (r, w, k, v, a, b)]
        # y is fp32 on purpose: the post-recurrence activation is one of the two places the range
        # was at risk. Its only consumer is ln_x, which normalises, so widening here costs one fp32
        # [B,T,C] buffer and keeps the fp32 and bf16 arms on the same buffer contract.
        y = torch.empty(v.shape, dtype=torch.float32, device=v.device)
        s = torch.empty(B, H, T // CHUNK_LEN, C, C, dtype=torch.float32, device=r.device)
        sa = torch.empty(B, T, H, C, dtype=torch.float32, device=r.device)
        if bf16_kernel:
            torch.ops.sow_recurrence_bf16.forward(r, w, k, v, a, b, y, s, sa)
        else:
            torch.ops.sow_recurrence.forward(w, r, k, v, a, b, y, s, sa)
        ctx.save_for_backward(r, w, k, v, a, b, s, sa)
        ctx.dt = dt
        ctx.bf16_kernel = bf16_kernel
        return y

    @staticmethod
    def backward(ctx, dy):
        r, w, k, v, a, b, s, sa = ctx.saved_tensors
        dy = dy.float().contiguous()      # grad of a fp32 output -> the kernel takes fp32 dy
        dr, dw, dk, dv, da, db = [torch.empty_like(x) for x in (r, w, k, v, a, b)]
        if ctx.bf16_kernel:
            torch.ops.sow_recurrence_bf16.backward(r, w, k, v, a, b, dy, s, sa, dr, dw, dk, dv, da, db)
        else:
            torch.ops.sow_recurrence.backward(w, r, k, v, a, b, dy, s, sa, dw, dr, dk, dv, da, db)
        return dr, dw, dk, dv, da, db, None


def run_recurrence(r, w, k, v, a, b, dt):
    B, T, HC = r.shape
    H = HC // HEAD_SIZE
    view = lambda t: t.reshape(B, T, H, HEAD_SIZE)
    y = RecurrenceFn.apply(view(r), view(w), view(k), view(v), view(a), view(b), dt)
    return y.reshape(B, T, HC)


class Mix6Fn(torch.autograd.Function):
    """time_shift + the six x_* mixes. Upstream's kernel also computes the shift, so `x` is the
    un-mixed block input and the six x_* are [C] vectors."""

    @staticmethod
    def forward(ctx, x, x_r, x_w, x_k, x_v, x_a, x_g):
        ins = [x, x_r, x_w, x_k, x_v, x_a, x_g]
        outs = torch.ops.sow_tmix_mix6_bf16.forward(*ins)
        ctx.save_for_backward(*ins)
        return tuple(outs)

    @staticmethod
    def backward(ctx, gr, gw, gk, gv, ga, gg):
        grads = [t.contiguous() for t in (gr, gw, gk, gv, ga, gg)]
        return tuple(torch.ops.sow_tmix_mix6_bf16.backward(*grads, *ctx.saved_tensors))


class KkPreFn(torch.autograd.Function):
    """k, k_k, a, k_a -> (new_k, neg_kk, kka). inv_d is fp32 metadata the backward needs."""

    @staticmethod
    def forward(ctx, k, k_k, a, k_a):
        new_k, neg_kk, kka, inv_d = torch.ops.sow_tmix_kk_pre_bf16.forward(k, k_k, a, k_a, HEAD_SIZE)
        ctx.save_for_backward(k, k_k, a, k_a, inv_d)
        return new_k, neg_kk, kka

    @staticmethod
    def backward(ctx, g_new_k, g_neg_kk, g_kka):
        k, k_k, a, k_a, inv_d = ctx.saved_tensors
        gk, gk_k, ga, gk_a = torch.ops.sow_tmix_kk_pre_bf16.backward(
            g_new_k.contiguous(), g_neg_kk.contiguous(), g_kka.contiguous(),
            k, k_k, a, k_a, inv_d, HEAD_SIZE)
        return gk, gk_k, ga, gk_a


class AGateFn(torch.autograd.Function):
    """a = sigmoid(a0 + a12). a0 is [C], a12 is [B,T,C]."""

    @staticmethod
    def forward(ctx, a0, a12):
        out = torch.ops.sow_tmix_a_gate_bf16.forward(a0.contiguous(), a12.contiguous())
        ctx.save_for_backward(a0, a12)
        return out

    @staticmethod
    def backward(ctx, g):
        a0, a12 = ctx.saved_tensors
        g_a0, g_a12 = torch.ops.sow_tmix_a_gate_bf16.backward(g.contiguous(), a0, a12)
        return g_a0, g_a12


class VResGateFn(torch.autograd.Function):
    """v = v + (v_first - v) * sigmoid(v0 + v12).

    The kernel returns grad_pre (w.r.t. the pre-activation), not per-parameter gradients, because
    v0 is a broadcast [C] parameter and v12 is [B,T,C]. Upstream splits them with
    grad_pre.sum(dim=(0,1), keepdim=True) -- copied verbatim."""

    @staticmethod
    def forward(ctx, v, v_first, v0, v12):
        out = torch.ops.sow_tmix_vres_gate_bf16.forward(
            v.contiguous(), v_first.contiguous(), v0.contiguous(), v12.contiguous())
        ctx.save_for_backward(v, v_first, v0, v12)
        return out

    @staticmethod
    def backward(ctx, g):
        v, v_first, v0, v12 = ctx.saved_tensors
        grad_v, grad_v_first, grad_pre = torch.ops.sow_tmix_vres_gate_bf16.backward(
            g.contiguous(), v, v_first, v0, v12)
        grad_v0 = grad_pre.sum(dim=(0, 1), keepdim=True)
        return grad_v, grad_v_first, grad_v0.to(v0.dtype), grad_pre.to(v12.dtype)


class LnxRkvresXgFn(torch.autograd.Function):
    """ln_x (GroupNorm) + the r_k term + x*g, fused. Returns only the fused output; mean/rstd are
    fp32 metadata saved for the backward."""

    @staticmethod
    def forward(ctx, x, r, k, v, r_k, weight, bias, g):
        ins = [x, r, k, v, r_k, weight, bias, g]
        xg, mean, rstd = torch.ops.sow_tmix_lnx_rkvres_xg_bf16.forward(*ins)
        ctx.save_for_backward(*ins, mean, rstd)
        return xg

    @staticmethod
    def backward(ctx, g_xg):
        x, r, k, v, r_k, weight, bias, g, mean, rstd = ctx.saved_tensors
        return tuple(torch.ops.sow_tmix_lnx_rkvres_xg_bf16.backward(
            g_xg.contiguous(), x, r, k, v, r_k, weight, bias, g, mean, rstd))


class CmixFn(torch.autograd.Function):
    """The whole channel mix: mixed = x + (shift(x)-x)*x_k; act = relu(mixed@key^T)^2; out = act@value^T.

    When bitnet, the two weight matrices are replaced by their ternary codes, exactly as
    backbone_linear does -- but here the kernel hands back the weight gradients itself, and
    dW_eff/dw == 1 under the STE, so they pass straight through to the fp32 master.
    """

    @staticmethod
    def forward(ctx, x, x_k, key_w, value_w, bitnet, cache, dt):
        dt = _norm_dt(dt)
        with torch.no_grad():
            x = x.to(dt)
            x_k = x_k.to(dt)
            if bitnet:
                key_w, value_w = ternary_weight(key_w, dt, cache), ternary_weight(value_w, dt, cache)
            else:
                key_w, value_w = key_w.to(dt), value_w.to(dt)
            out, mixed, act = torch.ops.sow_cmix_bf16.forward(x, x_k, key_w, value_w)
        ctx.save_for_backward(x, x_k, key_w, value_w, mixed, act)
        return out

    @staticmethod
    def backward(ctx, g):
        x, x_k, key_w, value_w, mixed, act = ctx.saved_tensors
        gx, gx_k, gkey, gvalue = torch.ops.sow_cmix_bf16.backward(
            g.contiguous(), x, x_k, key_w, value_w, mixed, act)
        # act is fp32, so the two weight gradients come back fp32; autograd wants the input's dtype
        return gx, gx_k, gkey.to(key_w.dtype), gvalue.to(value_w.dtype), None, None, None


class L2WrapCeFn(torch.autograd.Function):
    """Cross-entropy + the L2Wrap auxiliary term, fused.

    The kernel's backward adds max_logit * 1e-4 / rows at the argmax, i.e. the gradient of
    0.5e-4 * mean(max_logit^2) -- the same gradient the reference `chunked_ce_loss` gets. The
    kernel's FORWARD value is the plain CE though, so the reported loss would be short by that
    term; returning max_vals lets the caller add it back so the three arms' loss curves are
    directly comparable. The added term is detached: it is reporting, not optimisation."""

    @staticmethod
    def forward(ctx, logits, targets):
        logits = logits.contiguous()
        targets = targets.contiguous()
        loss, lse, max_vals, argmax = torch.ops.sow_l2wrap_ce_bf16.forward(logits, targets)
        ctx.save_for_backward(logits, targets.view(-1), lse, max_vals, argmax)
        # max_vals is handed out detached: it is only used to report the L2Wrap term, so asking
        # autograd for its gradient would be a wasted buffer.
        return loss, max_vals.detach()

    @staticmethod
    def backward(ctx, g_loss, _g_max_vals):
        logits, targets, lse, max_vals, argmax = ctx.saved_tensors
        g = torch.ops.sow_l2wrap_ce_bf16.backward(
            g_loss.contiguous().float(), logits, targets, lse, max_vals, argmax)
        return g, None


def fused_row_ce(hidden, head_weight, targets, ce_chunk, head_bf16):
    """Chunked CE + L2Wrap through the fused kernel. Returns (loss_for_backward, loss_for_report).

    Chunks are checkpointed exactly like the reference path recomputes its chunks -- otherwise the
    bf16 logits of every chunk would stay alive and the fused arm would look better on speed only
    by spending more memory. The kernel's loss is the mean over the rows it was given, so chunks are
    re-weighted by their row count, which sums to the reference's sum(chunk)/BT.

    The fused CE kernel is bf16-only, so use_fused forces head_bf16 (main() enforces it)."""
    BT = hidden.shape[0]
    total = torch.zeros((), dtype=torch.float32, device=hidden.device)
    report = torch.zeros((), dtype=torch.float32, device=hidden.device)

    def chunk_loss(h, y):
        if head_bf16:
            logits = F.linear(h.to(torch.bfloat16), head_weight.to(torch.bfloat16))
        else:
            logits = F.linear(h.float(), head_weight)
        return L2WrapCeFn.apply(logits, y)

    for s in range(0, BT, ce_chunk):
        e = min(s + ce_chunk, BT)
        part, max_vals = ckpt_fn(chunk_loss, hidden[s:e], targets[s:e], use_reentrant=False)
        wgt = (e - s) / BT
        total = total + part * wgt
        with torch.no_grad():
            report = report + (part.detach() + 0.5e-4 * max_vals.pow(2).mean()) * wgt
    return total, report


########################################################################################################
# Model -- identical maths to 2.0/sow-math and sow-ternary, at 2.1's dtype policy.
# Only the two mix modules branch: fused kernels when use_fused, the eager reference otherwise.
########################################################################################################

def run_norm(mod, x):
    """Run a norm with fp32 weights on fp32 activations and narrow the result back.

    LayerNorm/GroupNorm are in autocast's fp32 list for a reason: they are the numerically sensitive
    part of the block, and their weight/bias are fp32 masters that also have to stay fp32 for
    AdamW. PyTorch ties input and weight dtypes together, so under a narrowed graph the only way to
    keep that is to widen the input here and narrow the output. Fused kernels accumulate in fp32
    internally, so this makes the bf16 arm agree with the fp32 reference on the norms exactly."""
    if x.dtype != torch.float32:
        return mod(x.float()).to(x.dtype)
    return mod(x)


class SowTimeMix(nn.Module):
    def __init__(self, args, layer_id):
        super().__init__()
        self.layer_id = layer_id
        self.head_size = args.head_size
        self.n_head = args.dim_att // self.head_size
        assert args.dim_att % self.n_head == 0
        H, N, C = self.n_head, self.head_size, args.n_embd
        self.fused = bool(args.use_fused)
        self.dt = getattr(args, "dt", None)
        with torch.no_grad():
            ratio_0_to_1 = layer_id / (args.n_layer - 1)
            ratio_1_to_almost0 = 1.0 - (layer_id / args.n_layer)
            ddd = torch.ones(1, 1, C)
            for i in range(C):
                ddd[0, 0, i] = i / C
            self.x_r = nn.Parameter(1.0 - torch.pow(ddd, 0.2 * ratio_1_to_almost0))
            self.x_w = nn.Parameter(1.0 - torch.pow(ddd, 0.9 * ratio_1_to_almost0))
            self.x_k = nn.Parameter(1.0 - torch.pow(ddd, 0.7 * ratio_1_to_almost0))
            self.x_v = nn.Parameter(1.0 - torch.pow(ddd, 0.7 * ratio_1_to_almost0))
            self.x_a = nn.Parameter(1.0 - torch.pow(ddd, 0.9 * ratio_1_to_almost0))
            self.x_g = nn.Parameter(1.0 - torch.pow(ddd, 0.2 * ratio_1_to_almost0))

            def ortho_init(x, scale):
                shape = x.shape
                gain = math.sqrt(shape[0] / shape[1]) if shape[0] > shape[1] else 1
                nn.init.orthogonal_(x, gain=gain * scale)
                return x

            www = torch.zeros(C)
            zigzag = torch.zeros(C)
            linear = torch.zeros(C)
            for n in range(C):
                linear[n] = n / (C - 1) - 0.5
                zigzag[n] = ((n % N) - ((N - 1) / 2)) / ((N - 1) / 2)
                zigzag[n] = zigzag[n] * abs(zigzag[n])
                www[n] = -6 + 6 * (n / (C - 1)) ** (1 + 1 * ratio_0_to_1 ** 0.3)

            D_DECAY_LORA = max(32, int(round((2.5 * (C ** 0.5)) / 32) * 32))
            self.w1 = nn.Parameter(torch.zeros(C, D_DECAY_LORA))
            self.w2 = nn.Parameter(ortho_init(torch.zeros(D_DECAY_LORA, C), 0.1))
            self.w0 = nn.Parameter(www.reshape(1, 1, C) + 0.5 + zigzag * 2.5)

            D_AAA_LORA = max(32, int(round((2.5 * (C ** 0.5)) / 32) * 32))
            self.a1 = nn.Parameter(torch.zeros(C, D_AAA_LORA))
            self.a2 = nn.Parameter(ortho_init(torch.zeros(D_AAA_LORA, C), 0.1))
            self.a0 = nn.Parameter(torch.zeros(1, 1, C) - 0.19 + zigzag * 0.3 + linear * 0.4)

            D_MV_LORA = max(32, int(round((1.7 * (C ** 0.5)) / 32) * 32))
            self.v1 = nn.Parameter(torch.zeros(C, D_MV_LORA))
            self.v2 = nn.Parameter(ortho_init(torch.zeros(D_MV_LORA, C), 0.1))
            self.v0 = nn.Parameter(torch.zeros(1, 1, C) + 0.73 - linear * 0.4)

            D_GATE_LORA = max(32, int(round((5 * (C ** 0.5)) / 32) * 32))
            self.g1 = nn.Parameter(torch.zeros(C, D_GATE_LORA))
            self.g2 = nn.Parameter(ortho_init(torch.zeros(D_GATE_LORA, C), 0.1))

            self.k_k = nn.Parameter(torch.zeros(1, 1, C) + 0.71 - linear * 0.1)
            self.k_a = nn.Parameter(torch.zeros(1, 1, C) + 1.02)
            self.r_k = nn.Parameter(torch.zeros(H, N) - 0.04)

            self.time_shift = nn.ZeroPad2d((0, 0, 1, -1))
            self.receptance = BitLinearFP16(C, C, args.bitnet, self.dt, args.cache_codes)
            self.key = BitLinearFP16(C, C, args.bitnet, self.dt, args.cache_codes)
            self.value = BitLinearFP16(C, C, args.bitnet, self.dt, args.cache_codes)
            self.output = BitLinearFP16(C, C, args.bitnet, self.dt, args.cache_codes)
            self.ln_x = nn.GroupNorm(H, C, eps=64e-5)

            self.receptance.weight.data.uniform_(-0.5 / (C ** 0.5), 0.5 / (C ** 0.5))
            self.key.weight.data.uniform_(-0.05 / (C ** 0.5), 0.05 / (C ** 0.5))
            self.value.weight.data.uniform_(-0.5 / (C ** 0.5), 0.5 / (C ** 0.5))
            self.output.weight.data.zero_()

    def forward(self, x, v_first):
        B, T, C = x.size()
        H = self.n_head
        bitnet, dt, cache = self.receptance.bitnet, self.dt, self.receptance.cache_codes

        # The master weights and every small per-channel parameter stay fp32; this is the single
        # place they are cast to the working dtype. When dt is None it is the identity.
        P = (lambda t: t.to(dt)) if dt is not None else (lambda t: t)

        if self.fused:
            # x is the un-mixed input; the kernel does the time-shift itself
            xr, xw, xk, xv, xa, xg = Mix6Fn.apply(
                x, P(self.x_r).view(-1), P(self.x_w).view(-1), P(self.x_k).view(-1),
                P(self.x_v).view(-1), P(self.x_a).view(-1), P(self.x_g).view(-1))
        else:
            xx = self.time_shift(x) - x
            xr = x + xx * P(self.x_r)
            xw = x + xx * P(self.x_w)
            xk = x + xx * P(self.x_k)
            xv = x + xx * P(self.x_v)
            xa = x + xx * P(self.x_a)
            xg = x + xx * P(self.x_g)

        r = backbone_linear(xr, self.receptance.weight, bitnet, dt, cache)
        # The two recurrence kernels do NOT take the same `w`, and this is the only place that
        # asymmetry lives:
        #   fp32 kernel (2.0/sow-math, the reference)  takes w AFTER the soft clamp: -softplus(-raw) - 0.5
        #   bf16 kernel (ported from rwkv7_clampw_v3)  takes the RAW w and clamps internally
        # Both arrive at decay = exp(-exp(w_sow)) == exp(-exp(-0.5) * sigmoid(raw)), because
        # exp(-softplus(-x)) == sigmoid(x). Handing the wrong one to the wrong kernel silently
        # changes the decay schedule (and the loss curve still falls), so the unit test pins it.
        w_raw = P(self.w0) + torch.tanh(xw @ P(self.w1)) @ P(self.w2)
        w_decay = w_raw if dt is not None else (-F.softplus(-w_raw) - 0.5)
        k = backbone_linear(xk, self.key.weight, bitnet, dt, cache)
        v = backbone_linear(xv, self.value.weight, bitnet, dt, cache)
        if self.layer_id == 0:
            v_first = v
        else:
            v12 = (xv @ P(self.v1)) @ P(self.v2)
            if self.fused:
                v = VResGateFn.apply(v, v_first, P(self.v0).view(-1), v12)
            else:
                v = v + (v_first - v) * torch.sigmoid(P(self.v0) + v12)

        a12 = (xa @ P(self.a1)) @ P(self.a2)
        if self.fused:
            a = AGateFn.apply(P(self.a0).view(-1), a12)
        else:
            a = torch.sigmoid(P(self.a0) + a12)
        g = torch.sigmoid(xg @ P(self.g1)) @ P(self.g2)

        if self.fused:
            k, neg_kk, kka = KkPreFn.apply(k, P(self.k_k).view(-1), a, P(self.k_a).view(-1))
        else:
            kk = k * P(self.k_k)
            kk = F.normalize(kk.view(B, T, H, -1), dim=-1, p=2.0).view(B, T, C)
            k = k * (1 + (a - 1) * P(self.k_a))
            neg_kk, kka = -kk, kk * a

        x = run_recurrence(r, w_decay, k, v, neg_kk, kka, dt)

        if self.fused:
            x = LnxRkvresXgFn.apply(
                x, r, k, v, P(self.r_k), P(self.ln_x.weight), P(self.ln_x.bias), g)
        else:
            x = run_norm(self.ln_x, x.view(B * T, C)).view(B, T, C)
            # x is fp32 here because y is fp32; the r_k term and g are narrowed tensors
            x = x + ((r.view(B, T, H, -1) * k.view(B, T, H, -1) * P(self.r_k))
                     .sum(dim=-1, keepdim=True) * v.view(B, T, H, -1)).float().view(B, T, C)
            x = x * g.float()
        x = backbone_linear(x, self.output.weight, bitnet, dt, cache)
        return x, v_first


class SowChannelMix(nn.Module):
    def __init__(self, args, layer_id):
        super().__init__()
        self.layer_id = layer_id
        self.fused = bool(args.use_fused)
        self.dt = getattr(args, "dt", None)
        with torch.no_grad():
            ratio_1_to_almost0 = 1.0 - (layer_id / args.n_layer)
            ddd = torch.ones(1, 1, args.n_embd)
            for i in range(args.n_embd):
                ddd[0, 0, i] = i / args.n_embd
            self.x_k = nn.Parameter(1.0 - torch.pow(ddd, ratio_1_to_almost0 ** 4))

        self.key = BitLinearFP16(args.n_embd, args.n_embd * 4, args.bitnet, self.dt, args.cache_codes)
        self.value = BitLinearFP16(args.n_embd * 4, args.n_embd, args.bitnet, self.dt, args.cache_codes)

        self.key.weight.data.uniform_(-0.5 / (args.n_embd ** 0.5), 0.5 / (args.n_embd ** 0.5))
        self.value.weight.data.zero_()

    def forward(self, x):
        if self.fused:
            return CmixFn.apply(x, self.x_k.view(-1), self.key.weight, self.value.weight,
                                self.key.bitnet, self.key.cache_codes, self.dt)
        xx = F.pad(x, (0, 0, 1, -1)) - x
        k = x + xx * (self.x_k.to(self.dt) if self.dt is not None else self.x_k)
        k = torch.relu(backbone_linear(k, self.key.weight, self.key.bitnet, self.dt,
                                       self.key.cache_codes)) ** 2
        return backbone_linear(k, self.value.weight, self.value.bitnet, self.dt,
                               self.value.cache_codes)


class Block(nn.Module):
    def __init__(self, args, layer_id):
        super().__init__()
        self.layer_id = layer_id
        self.dt = getattr(args, "dt", None)
        self.res_fp32 = bool(getattr(args, "residual_fp32", False)) and self.dt is not None
        self.ln1 = nn.LayerNorm(args.n_embd)
        self.ln2 = nn.LayerNorm(args.n_embd)
        if layer_id == 0:
            self.ln0 = nn.LayerNorm(args.n_embd)
        self.att = SowTimeMix(args, layer_id)
        self.ffn = SowChannelMix(args, layer_id)

    def forward(self, x, v_first):
        r = self.res_fp32
        if self.layer_id == 0:
            x = run_norm(self.ln0, x)
        # With res_fp32 the residual stays fp32 and only the branch operands are narrowed, so the
        # sum never rounds at the residual's own scale (fp16's ULP was 16 by the ~3e4 this model
        # reaches; bf16's would be 128, since it has fp32's range but only 8 mantissa bits).
        xn = run_norm(self.ln1, x)
        x_attn, v_first = self.att(xn.to(self.dt) if r else xn, v_first)
        x = x + (x_attn.float() if r else x_attn)
        xn = run_norm(self.ln2, x)
        x_ffn = self.ffn(xn.to(self.dt) if r else xn)
        x = x + (x_ffn.float() if r else x_ffn)
        return x, v_first


class SowModel(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.dt = getattr(args, "dt", None)
        self.res_fp32 = bool(getattr(args, "residual_fp32", False)) and self.dt is not None
        self.emb = nn.Embedding(args.vocab_size, args.n_embd)          # fp32, full precision
        self.blocks = nn.ModuleList([Block(args, i) for i in range(args.n_layer)])
        self.ln_out = nn.LayerNorm(args.n_embd)
        self.head = nn.Linear(args.n_embd, args.vocab_size, bias=False)  # fp32, full precision

    def forward_features(self, idx, grad_cp=True):
        # the narrowed dtype enters here and stays for the whole block graph; the norms run
        # internally in fp32. residual_fp32 keeps the accumulator (and the value entering each
        # norm) fp32 instead.
        x = self.emb(idx) if self.res_fp32 else \
            (self.emb(idx).to(self.dt) if self.dt is not None else self.emb(idx))
        v_first = torch.empty_like(x)
        for block in self.blocks:
            if grad_cp and self.training:
                x, v_first = ckpt_fn(block, x, v_first, use_reentrant=False)
            else:
                x, v_first = block(x, v_first)
        return run_norm(self.ln_out, x)


@torch.no_grad()
def apply_init_weight(model, args):
    """The reference initialisation, bit for bit. Module __init__ already set x_*, w0/w1/w2, a*,
    v*, g*, k_k, k_a, r_k, the LNs, att.output=0 and ffn.value=0 -- here are the remaining rules."""
    nn.init.uniform_(model.emb.weight, a=-1e-4, b=1e-4)
    gain = 0.5 * math.sqrt(args.vocab_size / args.n_embd) if args.vocab_size > args.n_embd else 0.5
    nn.init.orthogonal_(model.head.weight, gain=gain)
    for i, block in enumerate(model.blocks):
        nn.init.orthogonal_(block.att.key.weight, gain=0.1)
        nn.init.orthogonal_(block.att.receptance.weight, gain=1.0)
        nn.init.orthogonal_(block.att.value.weight, gain=1.0)
        nn.init.orthogonal_(block.ffn.key.weight, gain=1.0)
        block.att.output.weight.zero_()
        block.ffn.value.weight.zero_()
        block.att.ln_x.weight.fill_(((1 + i) / args.n_layer) ** 0.7)


########################################################################################################
# Loss -- the eager reference (what sow-ternary/v3 run) and the fused one
########################################################################################################

def chunked_ce_loss(hidden, head_weight, targets, ce_chunk, dt):
    """Reference: sum of (CE + 0.5e-4*max_logit^2) over row chunks, divided by the row count.
    Logits and the loss are fp32 whichever dtype the hidden state is."""
    dt = _norm_dt(dt)
    BT = hidden.shape[0]
    total = torch.zeros((), dtype=torch.float32, device=hidden.device)

    def chunk_loss(h, y):
        logits = F.linear(h.to(dt), head_weight.to(dt)) if dt is not None else F.linear(h, head_weight)
        fl = logits.float()
        ce = F.cross_entropy(fl, y, reduction="sum")
        l2 = 0.5e-4 * (fl.max(dim=-1).values ** 2).sum()
        return ce + l2

    for s in range(0, BT, ce_chunk):
        e = min(s + ce_chunk, BT)
        total = total + ckpt_fn(chunk_loss, hidden[s:e], targets[s:e], use_reentrant=False)
    return total / BT


def compute_loss(model, hidden, targets, cfg):
    """(loss_to_backprop, loss_to_report). Equal except that the fused kernel's forward value
    omits the L2Wrap term, which `report` adds back so the arms stay comparable."""
    h = hidden.reshape(-1, cfg["n_embd"])
    y = targets.reshape(-1)
    if cfg["use_fused"]:
        return fused_row_ce(h, model.head.weight, y, cfg["ce_chunk"], cfg["head_bf16"])
    loss = chunked_ce_loss(h, model.head.weight, y, cfg["ce_chunk"], _cfg_dt(cfg))
    return loss, loss.detach()


########################################################################################################
# Optimiser + LR schedule -- port of src/model.py configure_optimizers / src/trainer.py
########################################################################################################

def _optim_groups(named, cfg):
    """The 3 param groups (1x / 2x att.w0 / decay), in the order the LR schedule expects. Named so
    both the plain optimizer and the sharded one bucket parameters by exactly the same rule -- the
    sharded path filters these groups, it does not re-derive them, so `my_lr_scale` can never drift."""
    lr_decay, lr_1x, lr_2x = [], [], []
    for n, p in named:
        if "att.w0" in n:
            lr_2x.append(p)
        elif (len(p.squeeze().shape) >= 2) and (cfg["weight_decay"] > 0) and (".weight" in n):
            lr_decay.append(p)
        else:
            lr_1x.append(p)
    return [
        {"params": lr_1x, "weight_decay": 0.0, "my_lr_scale": 1.0},
        {"params": lr_2x, "weight_decay": 0.0, "my_lr_scale": 2.0},
        {"params": lr_decay, "weight_decay": cfg["weight_decay"], "my_lr_scale": 1.0},
    ]


def build_optimizer(model, cfg):
    groups = _optim_groups(list(model.named_parameters()), cfg)
    print(f"[opt] AdamW fp32: 1x={sum(p.numel() for p in groups[0]['params']):,} "
          f"2x={sum(p.numel() for p in groups[1]['params']):,} "
          f"decay={sum(p.numel() for p in groups[2]['params']):,}")
    # fp32 AdamW only. BitNet's near-zero master weights give tiny gradients; 8-bit AdamW would
    # round the squared gradient to 0 and (with eps=1e-18) detonate the loss.
    if cfg.get("zero_opt") and WORLD > 1:
        return ShardedOptimizer(model, cfg, RANK, WORLD)
    return torch.optim.AdamW(groups, lr=cfg["lr_init"], betas=(cfg["beta1"], cfg["beta2"]),
                             eps=cfg["adam_eps"], weight_decay=0.0, amsgrad=False)


def warmup_tokens_of(cfg, tokens_per_step):
    """Warmup expressed in TOKENS, because that is the only unit that survives a change of batch
    shape. `warmup_steps` was the knob upstream RWKV-v7 uses (trainer.py gates on
    `global_step < warmup_steps`), and with one fixed tokens_per_step the two are the same number;
    they stop being the same the moment a resumed session changes micro_bsz or nproc -- which is
    exactly what chaining §15 (1 GPU, 6,144 tok/step) into §16 (2 GPU, 12,288) does."""
    wt = int(cfg.get("warmup_tokens") or 0)
    return wt if wt > 0 else int(cfg["warmup_steps"]) * int(tokens_per_step)


def lr_at(step, tokens_seen, cfg, tokens_per_step):
    """step is unused (kept for the call sites/tests): the whole schedule runs on tokens, which is
    what makes it resume-safe."""
    lr = cfg["lr_init"]
    wt = warmup_tokens_of(cfg, tokens_per_step)
    if cfg["exit_tokens"] > 0:
        progress = (tokens_seen - wt) / max(1, cfg["exit_tokens"] - wt)
        progress = max(0.0, min(1.0, progress))
        f = cfg["lr_final"] / cfg["lr_init"]
        lr_mult = (0.5 + f / 2) + (0.5 - f / 2) * math.cos(math.pi * progress)
        lr = cfg["lr_init"] * lr_mult
    if wt > 0 and tokens_seen < wt:
        lr = lr * (0.01 + 0.99 * tokens_seen / wt)
    return lr


########################################################################################################
# Vocabulary compaction map -- INLINE copy of sow_math_vocab.py
#
# A Kaggle script kernel uploads a single file (the same reason the ternary code above is inlined),
# so this cannot import the sibling module. scripts/vocab_usage.py writes data_pkg/vocab_map.npz and
# this reads it. test_sow_math_fp32.py asserts this copy and sow_math_vocab.py agree on the map.
#
# emb+head are 2*V*C params (100.66 M of 191.08 M at V=65536) and the CE-chunk logits scale with V,
# while ADD_base_8M touches only a couple hundred distinct ids. The map shrinks V to what is used:
#   prefix  -- the ids are (near) contiguous, V = max_id+1, ids pass through (nothing else changes)
#   compact -- the ids are scattered, `fwd` renumbers them 0..D-1 and `inv` maps back for tok.decode
########################################################################################################

VOCAB_MAP_FILENAME = "vocab_map.npz"
VOCAB_OLD = 65536          # the byte-level vocab the tokenizer/meta declare; ids are uint16


def _vocab_map_sha1(path, chunk=1 << 20):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def find_vocab_map(explicit="", data_files=None):
    """The map to use, or None. `explicit` wins; otherwise the first data_pkg one found."""
    if explicit:
        return explicit if os.path.isfile(explicit) else None
    here = os.path.dirname(os.path.abspath(__file__))
    cands = []
    for pat in (os.path.join(here, "data_pkg*", VOCAB_MAP_FILENAME),
                os.path.join(here, "..", "2.0", "sow-math", "data_pkg*", VOCAB_MAP_FILENAME),
                os.path.join(here, "..", "..", "2.0", "sow-math", "data_pkg*", VOCAB_MAP_FILENAME)):
        cands += glob.glob(pat)
    for p in (data_files or []):
        cands += glob.glob(os.path.join(os.path.dirname(os.path.abspath(p)), VOCAB_MAP_FILENAME))
    for c in cands:
        if os.path.isfile(c):
            return c
    return None


def load_vocab_map(path, data_files=None):
    """None when there is no map; else {mode, vocab_size, ..., 'sha1'} with int64 fwd/inv in compact
    mode. A corpus mismatch is FATAL on purpose: a map built from a different corpus would renumber
    the wrong ids, and the loss curve would look perfectly healthy while the model learned nothing."""
    if not path:
        return None
    z = np.load(path, allow_pickle=False)
    m = {
        "mode": str(z["mode"]),
        "vocab_size": int(z["vocab_size"]),
        "old_max": int(z["old_max"]),
        "distinct": int(z["distinct"]),
        "corpus_tokens": int(z["corpus_tokens"]),
        "fwd": z["fwd"].astype(np.int64) if "fwd" in z.files else None,
        "inv": z["inv"].astype(np.int64) if "inv" in z.files else None,
    }
    assert m["mode"] in ("prefix", "compact"), f"{path}: unknown mode {m['mode']!r}"
    if m["mode"] == "compact":
        assert m["fwd"] is not None and m["inv"] is not None and m["fwd"].shape == (VOCAB_OLD,), \
            f"{path}: compact map without usable tables"
    if data_files:
        n = int(sum(os.path.getsize(os.path.realpath(p)) for p in data_files)) // 2
        if n != m["corpus_tokens"]:
            sys.exit(f"[vocab] FATAL: {path} was built from {m['corpus_tokens']:,} tokens but this "
                     f"corpus has {n:,}. Re-run scripts/vocab_usage.py on the corpus you train on.")
    m["sha1"] = _vocab_map_sha1(path)
    return m


########################################################################################################
# Data
########################################################################################################

class Sampler:
    """Two data orders.

    mode="epoch" (default) -- aligned windows (k*ctx_len) visited EXACTLY ONCE per pass, in a
      permutation keyed by (seed, pass). That is RWKV-v7's own contract: src/dataset.py computes
      `i = ((factor*ii*ii*ii) % magic_prime) * ctx_len` with ii advancing by one per (epoch, idx,
      rank) -- one window per slot, never twice in a pass. `exit_tokens` then means what it says.
    mode="random" -- the pre-fix draw (`rng.integers` over every offset, WITH REPLACEMENT). Measured
      on this corpus: 23,679 steps x 6,144 token = 145,483,776 drawn token-slots cover **63.14%** of
      the 145,479,034 tokens, so "1 epoch" left ~37% of the 8M ADD facts never seen and ~26% seen 2+
      times. Kept only to reproduce the pre-fix arms; it is not a fair "epoch".

    eval_holdout > 0 pulls that many windows, spread evenly over the whole corpus (a contiguous tail
    would hold out one corner of the (a,b) space), out of the training permutation and hands them to
    eval_batch() as a held-out set.
    """

    def __init__(self, data_files, ctx_len, micro_bsz, seed, vocab_size,
                 mode="epoch", holdout=0, eval_windows=64, vocab_map=None):
        self.synthetic = data_files is None
        self.fwd = (vocab_map or {}).get("fwd")   # None in prefix mode: the ids pass through
        if self.synthetic:
            print("[data] NO data file found -> synthetic repeating pattern (throughput/sanity only)")
            rng = np.random.default_rng(seed)
            pattern = rng.integers(1, min(vocab_size, 60000), size=4099, dtype=np.uint16)
            self.data = [np.tile(pattern, 3000)]
        else:
            if isinstance(data_files, str):
                data_files = [data_files]
            # Read the whole corpus into RAM when it is small enough to live there: the epoch sampler
            # visits windows in a PERMUTATION, so a memmap turn those reads into random page faults,
            # which show up as kt/s that does not reproduce between sessions (BENCH 2c: 9.6-17.3%
            # spread). math_add8m.bin is 291 MB -- a rounding error next to a GPU. Above the cap the
            # memmap stays, and the sampled VALUES are identical either way (same bytes on disk).
            self.data = []
            for p in data_files:
                if os.path.getsize(p) <= PRELOAD_MAX_BYTES:
                    t0 = time.time()
                    d = np.fromfile(p, dtype=np.uint16)
                    print(f"[data] {p}: {len(d):,} tokens (preloaded into RAM in "
                          f"{time.time() - t0:.1f}s, {os.path.getsize(p) / 1e6:.0f} MB)")
                else:
                    d = np.memmap(p, dtype=np.uint16, mode="r")
                    print(f"[data] {p}: {len(d):,} tokens (memmap -- over the {PRELOAD_MAX_BYTES / 1e9:.0f} GB preload cap)")
                self.data.append(d)
        self.lengths = np.array([len(d) for d in self.data], dtype=np.int64)
        self.cum_lengths = np.cumsum(self.lengths)
        self.n = int(self.cum_lengths[-1])
        self.ctx_len = ctx_len
        self.micro_bsz = micro_bsz
        self.seed = seed
        self.mode = str(mode or "epoch").strip().lower()
        assert self.mode in ("epoch", "random"), f"unknown sampler={mode!r}"
        assert self.n > ctx_len + 2, "data too small"

        # aligned windows that still have ctx_len+1 tokens to read (x[:-1], x[1:])
        self.wins = (self.n - ctx_len - 1) // ctx_len
        assert self.wins >= 2, f"corpus is {self.n:,} tokens: too short for ctx_len={ctx_len}"
        if self.mode == "epoch":
            print(f"[data] epoch sampler: {self.wins:,} windows x {ctx_len} tok = "
                  f"{self.wins*ctx_len:,} token = ONE pass ({self.wins//max(1,micro_bsz):,} steps/GPU)")
        if holdout and holdout > 0:
            k = int(min(holdout, self.wins))
            if k * 4 > self.wins:                       # never starve a small corpus
                print(f"[data] holdout {k:,} > 25% of {self.wins:,} windows -> cutting it back")
                k = max(1, self.wins // 8)
            self.holdout = np.unique(np.linspace(0, self.wins - 1, k, dtype=np.int64))
            hmask = np.ones(self.wins, dtype=bool)
            hmask[self.holdout] = False
            self.train_wins = np.flatnonzero(hmask)
            self.eval_use = self.holdout[:max(1, int(eval_windows))]
            print(f"[data] held out {len(self.holdout):,} windows "
                  f"({len(self.holdout)*ctx_len/self.n:.2%} of tokens) -> {len(self.eval_use)} "
                  f"scored per eval ({len(self.eval_use)*ctx_len:,} token)")
        else:
            self.holdout = np.zeros(0, dtype=np.int64)
            self.train_wins = np.arange(self.wins, dtype=np.int64)
            self.eval_use = self.holdout
            if int(eval_windows) > 0 and str(mode or "epoch").strip().lower() == "epoch":
                print("[data] eval_holdout=0 -> no held-out set, the val loss is OFF. Measuring it on "
                      "trained data would look healthy on a model that cannot answer anything (RUNS 8).")
        self.pass_len = int(len(self.train_wins))
        self._perms = {}

    def _perm(self, p):
        """The window order of pass p. Generated once per pass (284k ints ~ 2 MB, a few ms), and the
        cache is bounded so a long run does not accumulate every pass."""
        a = self._perms.get(p)
        if a is None:
            if len(self._perms) > 3:
                self._perms.clear()
            a = np.random.default_rng([self.seed, p]).permutation(self.pass_len).astype(np.int64)
            self._perms[p] = a
        return a

    def _win_ids(self, start, count):
        """positions [start, start+count) of the training stream -> window ids, wrapping into the next
        pass when the current one runs out. Ranks take adjacent slices of the same permutation, so the
        world together consumes the stream without overlap or gaps."""
        out, p, k = [], start // self.pass_len, start % self.pass_len
        while count > 0:
            take = min(count, self.pass_len - k)
            out.extend(self._perm(p)[k:k + take].tolist())
            count -= take
            p, k = p + 1, 0
        return np.take(self.train_wins, np.asarray(out, dtype=np.int64))

    def _slice(self, off, length):
        fi = int(np.searchsorted(self.cum_lengths, off, side="right"))
        prev = int(self.cum_lengths[fi - 1]) if fi else 0
        local = int(off - prev)
        if local + length <= len(self.data[fi]):
            return self.data[fi][local:local + length]
        parts, need = [], length
        while need > 0 and fi < len(self.data):
            take = min(need, len(self.data[fi]) - local)
            parts.append(self.data[fi][local:local + take])
            need -= take
            fi += 1
            local = 0
        assert need == 0
        return np.concatenate(parts)

    def _load(self, offs, device):
        buf = np.stack([np.asarray(self._slice(int(o), self.ctx_len + 1), dtype=np.int64) for o in offs])
        if self.fwd is not None:            # compact map: renumber the RAW ids ONCE -- x and y both
            buf = self.fwd[buf]             # come from this buffer, so one remap covers the batch
        t = torch.from_numpy(buf)
        return t[:, :-1].to(device), t[:, 1:].to(device)

    def get_batch(self, idx, device, rank=0, world=1):
        """`idx` counts global batches CONSUMED (not steps): a step skipped for a non-finite gradient
        re-draws the same windows instead of punching a hole in the epoch. In "random" mode idx is the
        step, which keeps the pre-fix batches bit-identical (world==1 keeps the original 2-key rng)."""
        if self.mode == "random":
            key = [self.seed, idx] if world == 1 else [self.seed, idx, rank]
            offs = np.random.default_rng(key).integers(0, self.n - self.ctx_len - 1, size=self.micro_bsz)
        else:
            per = self.micro_bsz * world
            offs = self._win_ids(idx * per + rank * self.micro_bsz, self.micro_bsz) * self.ctx_len
        return self._load(offs, device)

    def eval_batch(self, device, win_ids):
        """Explicit window ids -> (x, y). These are the held-out windows when holdout is on; the
        caller chunks them, so an eval never asks for more memory than one training step."""
        offs = np.asarray(win_ids, dtype=np.int64) * self.ctx_len
        return self._load(offs, device)

    def eval_select(self, count=0):
        """The fixed subset of held-out windows to score -- the SAME ones every time, or the val
        curve is not comparable with itself. None when there is no holdout."""
        if self.holdout.size == 0:
            return None
        return self.eval_use[:count] if count else self.eval_use



def hf_fetch(cfg):
    """No local corpus: pull the tokenised .bin straight from the Hub. The private dataset needs
    HF_TOKEN (or a prior `hf auth login`); hf_hub_download returns its cache path, so nothing is
    copied and 291MB is not duplicated on the runner.

    cfg["hf_token"] is how a runner that has neither a local copy nor HF_TOKEN in its environment
    reaches the corpus (a Kaggle account that cannot create datasets). It only ever lands in the
    pushed kernel's private source; _SECRET_KEYS keeps it out of the log, wandb and checkpoints.
    """
    if cfg.get("hf_token"):
        os.environ["HF_TOKEN"] = str(cfg["hf_token"])
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("[data] pip install huggingface_hub ...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"])
        from huggingface_hub import hf_hub_download
    print(f"[data] nothing local -> fetching {cfg['hf_repo']}/{cfg['hf_file']} ...", flush=True)
    path = hf_hub_download(repo_id=cfg["hf_repo"], filename=cfg["hf_file"], repo_type="dataset")
    print(f"[data] {path} ({os.path.getsize(path):,} B)")
    # The vocab map rides in the same repo, next to the corpus, so a compact run on a runner with no
    # local data_pkg (a Kaggle account that cannot create datasets) still finds it. Best effort: an
    # older revision of the repo without the map must not break the fetch -- it just means V=65536.
    map_name = os.path.join(os.path.dirname(cfg["hf_file"]), VOCAB_MAP_FILENAME)
    try:
        mp = hf_hub_download(repo_id=cfg["hf_repo"], filename=map_name, repo_type="dataset")
        print(f"[data] vocab map -> {mp} ({os.path.getsize(mp):,} B)")
    except Exception as e:
        print(f"[data] no {map_name} in {cfg['hf_repo']} ({type(e).__name__}) -> the full "
              f"{VOCAB_OLD}-id vocab will be used")
    return path


def find_data_files(cfg, fetch=True):
    """Every corpus .bin that is reachable, not just the biggest one.

    This used to `return [cands[0]]` after sorting by size: a sharded corpus silently trained 1 of N
    shards while still calling itself "1 epoch" (the Sampler and _slice always supported several
    files, discovery did not), and any >1 MB .bin from an unrelated attached dataset could win the
    size contest. Now all of them are used, the realpath is deduped (the same file reachable through
    two of the patterns would otherwise double the stream and wreck the window count), and the whole
    list is printed so the choice is in the log rather than inferred from a loss curve.
    """
    if cfg.get("data_file"):
        hits = glob.glob(cfg["data_file"], recursive=True)
        hits = hits or ([cfg["data_file"]] if os.path.isfile(cfg["data_file"]) else [])
        return _dedupe(hits) or None
    here = os.path.dirname(os.path.abspath(__file__))
    cands = []
    for pat in [os.path.join(here, "data_pkg*", "*.bin"),
                os.path.join(here, "..", "2.0", "sow-math", "data_pkg*", "*.bin"),
                "/kaggle/input/**/*.bin"]:
        cands += glob.glob(pat, recursive=True)
    cands = [c for c in cands if os.path.getsize(c) > 1_000_000]
    if cands:
        cands = _dedupe(cands)
        cands.sort(key=os.path.getsize, reverse=True)
        tot = sum(os.path.getsize(c) for c in cands)
        print(f"[data] {len(cands)} corpus file(s), {tot//2:,} tokens total:")
        for c in cands:
            print(f"[data]   {os.path.getsize(c)//2:>12,} tok  {c}")
        if len(cands) > 1:
            print("[data] more than one .bin found: ALL of them are trained on (one pass = one epoch "
                  "over the lot). Pin one with data_file=<path> if that is not what you meant.")
        return cands
    if fetch:
        try:
            return [hf_fetch(cfg)]
        except Exception as e:
            print(f"[data] HF fetch failed ({type(e).__name__}: {e})")
    return None


def _dedupe(paths):
    seen, out = set(), []
    for p in paths:
        r = os.path.realpath(p)
        if r not in seen and os.path.isfile(r):
            seen.add(r)
            out.append(p)
    return out


########################################################################################################
# Checkpointing
########################################################################################################

def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_ckpt(out_dir, model, opt, step, tokens_seen, cfg, keep_prev=True, sd_opt=None):
    path = os.path.join(out_dir, "ckpt_latest.pt")
    if keep_prev and os.path.exists(path):
        os.replace(path, os.path.join(out_dir, "ckpt_prev.pt"))
    atomic_save({
        "model": model.state_dict(),
        # sd_opt is the gathered (full) form a sharded optimizer cannot produce on its own -- see
        # ShardedOptimizer.gathered_state_dict, which every rank must call together.
        "opt": opt.state_dict() if sd_opt is None else sd_opt,
        "step": step,
        "tokens_seen": tokens_seen,
        "cfg": _cfg_public(cfg),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all(),
    }, path)
    print(f"[ckpt] saved step={step} tokens={tokens_seen:,} -> {path}")


def find_resume_ckpt(cfg, out_dir):
    """On a full run, auto-scan that finds nothing is FATAL: Kaggle hides a running kernel's log, so
    a resume session that silently restarted at step 0 looks healthy until the whole quota is spent.
    Starting fresh is a deliberate act (resume="none"). Smoke runs are exempt.

    ckpt_prev.pt is the fallback: save_ckpt rotates latest -> prev and then writes a ~2.3 GB file, so
    a session killed mid-write leaves NO ckpt_latest.pt while a perfectly good checkpoint -- at worst
    ckpt_every_min older -- sits next to it. Losing 20 minutes of a 12-hour run to a torn write is not
    a thing that should be fatal."""
    if cfg["resume"] == "none":
        return None
    if cfg["resume"]:
        if not os.path.exists(cfg["resume"]):
            sys.exit(f"[resume] FATAL: resume={cfg['resume']!r} does not exist")
        return cfg["resume"]
    cands = ([os.path.join(out_dir, "ckpt_latest.pt")]
             + glob.glob("/kaggle/input/**/ckpt_latest.pt", recursive=True))
    cands = [c for c in cands if os.path.exists(c)]
    if len(cands) > 1:
        sys.exit(f"[resume] FATAL: auto found several ckpt_latest.pt; attach exactly one or pass "
                 f"resume=<path>. found: {cands}")
    if cands:
        return cands[0]
    prev = [os.path.join(out_dir, "ckpt_prev.pt")] + glob.glob("/kaggle/input/**/ckpt_prev.pt",
                                                              recursive=True)
    prev = [p for p in prev if os.path.exists(p)]
    if prev:
        print(f"[resume] no ckpt_latest.pt -- falling back to {prev[0]} (a torn checkpoint write). "
              f"Everything after its step is lost; that is ckpt_every_min={cfg['ckpt_every_min']} min.",
              flush=True)
        return prev[0]
    if cfg["smoke"]:
        return None
    sys.exit("[resume] FATAL: resume='' (auto) found no ckpt_latest.pt or ckpt_prev.pt; attach the "
             "checkpoint dataset or pass resume=none")


# A checkpoint carries the cfg that made it (save_ckpt -> _cfg_public), and until now nothing read it
# back. These are the keys that must agree before a resumed run is worth its GPU hours.
_GUARD_FATAL = ("n_layer", "n_embd", "ctx_len", "vocab_size", "head_size", "bitnet", "dtype",
                "sampler", "seed", "vocab_map_sha")
# Schedule/shape keys: legal to change, but they move the LR curve or the epoch cursor, so say so.
_GUARD_WARN = ("micro_bsz", "accum_steps", "nproc", "zero_opt", "lr_init", "lr_final", "warmup_steps",
               "warmup_tokens", "exit_tokens", "weight_decay", "use_fused", "grad_fp32",
               "residual_fp32", "ce_chunk")


def check_resume_cfg(cfg, saved, tokens_per_step):
    """Compare the live cfg with the one stored in the checkpoint. Loud by design: the failure this
    prevents is a resume that loads a 1-GPU/bsz-8 checkpoint into a 2-GPU/bsz-12 session and keeps
    going while the schedule and the epoch cursor silently mean something else."""
    if not isinstance(saved, dict):
        print("[resume] checkpoint carries no cfg -- cannot verify it matches this run")
        return
    bad = [(k, saved.get(k), cfg.get(k)) for k in _GUARD_FATAL if saved.get(k) != cfg.get(k)]
    if bad:
        msg = "\n".join(f"[resume]   {k}: checkpoint={a!r} this run={b!r}" for k, a, b in bad)
        sys.exit(f"[resume] FATAL: this checkpoint was made by a DIFFERENT model/data-order config, "
                 f"loading it would silently mix two arms:\n{msg}")
    # A key the checkpoint never carried is not a CHANGE -- it was made before the knob existed.
    # Without the `k in saved` test, every pre-accum_steps resume would print a bogus
    # "accum_steps changed: None -> 1" note.
    diff = [(k, saved.get(k), cfg.get(k)) for k in _GUARD_WARN
            if k in saved and saved.get(k) != cfg.get(k)]
    for k, a, b in diff:
        print(f"[resume] NOTE: {k} changed since the checkpoint: {a!r} -> {b!r}")
    if diff:
        s_tp = (saved.get("ctx_len", cfg["ctx_len"]) * saved.get("micro_bsz", cfg["micro_bsz"])
                * saved.get("accum_steps", 1) * saved.get("nproc", 1))
        if s_tp != tokens_per_step:
            print(f"[resume] NOTE: tokens_per_step {s_tp:,} -> {tokens_per_step:,}. The LR ramp/cosine "
                  f"are token-based so they stay put, but the epoch sampler counts GLOBAL BATCHES: a "
                  f"pass started at the old shape restarts mid-stream at the new one and re-serves "
                  f"(or skips) windows around the join. Coverage of THIS pass is no longer exactly 1x.")
        wt_old, wt_new = warmup_tokens_of(saved, s_tp), warmup_tokens_of(cfg, tokens_per_step)
        if wt_old != wt_new:
            print(f"[resume] NOTE: warmup {wt_old:,} -> {wt_new:,} token. Pin it with warmup_tokens= "
                  f"if a session is meant to change batch shape.")
    return diff


########################################################################################################
# VRAM planner
#
# Unlike 2.0/sow-math's planner -- a least-squares fit of six measured P100 steps -- this one is a
# COMPONENT BREAKDOWN rather than a fit: each term is explicit so it can be checked one at a time. It
# is NOT a curve fit -- confirmed against the measured points in BENCH.md instead: 9.18 GB predicted vs
# 9.14 GB measured at bsz 12, but it is not accurate enough to pick micro_bsz (bench_bsz is).
########################################################################################################

MISC_GB = 1.0      # CUDA context + cuBLAS/cuDNN workspaces + allocator fragmentation


def lora_dims(n_embd):
    root = math.sqrt(n_embd)
    bucket = lambda c: max(32, int(round(c * root / 32)) * 32)
    return bucket(2.5), bucket(2.5), bucket(1.7), bucket(5)


def n_params(n_layer, n_embd, vocab_size):
    d_decay, d_aaa, d_mv, d_gate = lora_dims(n_embd)
    per_layer = 12 * n_embd ** 2 + 19 * n_embd + 2 * n_embd * (d_decay + d_aaa + d_mv + d_gate)
    return n_layer * per_layer + 2 * vocab_size * n_embd + 4 * n_embd


def predict_peak_gb(cfg, n_layer=None, n_embd=None, ctx_len=None, micro_bsz=None):
    C = n_embd or cfg["n_embd"]
    L = n_layer or cfg["n_layer"]
    V = cfg["vocab_size"]
    T = ctx_len or cfg["ctx_len"]
    B = micro_bsz or cfg["micro_bsz"]
    P = n_params(L, C, V)

    # master fp32 (4 B) + AdamW exp_avg/exp_avg_sq fp32 (8 B). narrowing changes NOTHING here:
    # that is the whole point of keeping the optimiser fp32. ZeRO-1 (zero_opt, nproc>1) shards the 8 B
    # of AdamW state -- the fp32 master stays a full replica -- so it becomes 4 + 8/nproc B/param.
    nproc = int(cfg.get("nproc", 1))
    if cfg.get("zero_opt") and nproc > 1:
        static = (4.0 + 8.0 / nproc) * P / 1e9
    else:
        static = 12.0 * P / 1e9
    # the narrowed ternary code buffer, ~2 matrices live at once (largest = 4C^2)
    trans = 2 * 2.0 * (4 * C * C) / 1e9
    # activations: narrowed, with grad_cp only the block inputs survive (L*B*T*C*2), without it the
    # whole graph does -- measured on the fp32 arm as alpha = 1.79e-7 GB/unit vs 5.30e-9 with
    # grad_cp; halve both for a 16-bit dtype and keep the same 33.8x recompute ratio.
    # The dtype matters: this used the bf16 constants unconditionally, so an fp32 run was told 8.29 GB
    # where the card then used 11.87 GB (the 1-gpu-then-2-gpu fp32 runs, RUNS.md 17.4). Pick by dtype.
    act_fp32 = _cfg_dt(cfg) is None
    if cfg["grad_cp"]:
        alpha = 5.30e-9 if act_fp32 else 2.6491e-9
    else:
        alpha = 1.79e-7 if act_fp32 else 8.954e-8
    act = alpha * L * B * T * C
    # CE chunk: logits narrowed + their fp32 grad + softmax scratch
    head_narrow = bool(cfg.get("head_bf16")) and _cfg_dt(cfg) is not None
    ce = 3.0 * cfg["ce_chunk"] * V * (2.0 if head_narrow else 4.0) / 1e9
    return static + trans + act + ce + MISC_GB


def print_plan(cfg):
    B = cfg["vram_budget_gb"]
    C, L, V = cfg["n_embd"], cfg["n_layer"], cfg["vocab_size"]
    nproc = int(cfg.get("nproc", 1))
    p = predict_peak_gb(cfg)
    head_narrow = bool(cfg.get("head_bf16")) and _cfg_dt(cfg) is not None
    print(f"[plan] budget {B:.2f}GB | ctx {cfg['ctx_len']} | micro_bsz {cfg['micro_bsz']} | "
          f"vocab {V} | dtype {cfg.get('dtype') or 'legacy'} | fused {cfg['use_fused']} | "
          f"grad_cp {cfg['grad_cp']} | nproc {cfg.get('nproc', 1)}")
    if int(cfg.get("nproc", 1)) > 1:
        print(f"[plan] nproc={cfg['nproc']}: every figure below is PER GPU (data parallel replicates the "
              f"model, it does not split it); the global batch is {cfg['nproc']}x micro_bsz.")
    print(f"[plan] NOTE: component estimate, NOT fitted -- checked against two measured points: "
          f"bf16 bsz 12 predicts 9.18 GB / measured 9.14 GB, fp32 bsz 8 predicts 11.67 / measured 11.87. "
          f"It does not replace bench_bsz.")
    bpp = (4.0 + 8.0 / nproc) if (cfg.get("zero_opt") and nproc > 1) else 12.0
    print(f"[plan]   master fp32 + AdamW fp32 : {bpp:g} B/param x {n_params(L, C, V)/1e9:.3f}B "
          f"= {bpp*n_params(L, C, V)/1e9:.2f} GB   <- narrowing does NOT shrink this"
          + (f"  (ZeRO-1: AdamW state /{nproc})" if bpp != 12.0 else ""))
    print(f"[plan]   code transient (narrow)  : ~2 x 4C^2 x 2 B = {2*2.0*4*C*C/1e9:.2f} GB")
    print(f"[plan]   activations              : grad_cp={cfg['grad_cp']} -> {cfg['grad_cp'] and 'L*B*T*C x 2 B' or 'full graph, narrowed'}")
    print(f"[plan]   CE chunk fp32/narrow     : {3.0*cfg['ce_chunk']*V*(2.0 if head_narrow else 4.0)/1e9:.2f} GB")
    print(f"[plan] predicted peak {p:.2f} GB vs budget {B:.2f} -> {'OK' if p <= B else 'OVER'}")
    # The (c) table: THIS cfg at each (micro_bsz x grad_cp), pure arithmetic, no GPU. This is what
    # decides between "a bigger batch without grad_cp" and "grad_cp for more batch"; bench_bsz then
    # confirms the winner on the real card.
    fit_bsz = [int(s) for s in str(cfg.get("plan_bsz") or "").split(",") if s.strip()]
    if not fit_bsz:
        m = int(cfg["micro_bsz"])
        fit_bsz = sorted({max(1, m - 4), max(1, m - 2), m, m + 2, m + 4})
    print(f"[plan] fit grid -- this cfg at each (micro_bsz x grad_cp), budget {B:.2f} GB:")
    ac_plan = max(1, int(cfg.get("accum_steps", 1)))
    if ac_plan > 1:
        print(f"[plan] accum_steps={ac_plan}: peak VRAM and the two columns below follow MICRO_bsz "
              f"(the graph is freed between micro-batches); only tok/step grows x{ac_plan}.")
    print(f"[plan] {'bsz':>4} {'no-grad_cp':>10} {'grad_cp':>10} {'tok/step':>10}")
    for b in fit_bsz:
        cells = []
        for gc in (False, True):
            pk = predict_peak_gb(dict(cfg, micro_bsz=b, grad_cp=gc))
            cells.append(f"{pk:.2f} {'OK' if pk <= B else 'OVER'}")
        print(f"[plan] {b:>4} {cells[0]:>10} {cells[1]:>10} {cfg['ctx_len']*b*nproc*ac_plan:>10,}")
    print(f"[plan] {'n_embd':>6} {'n_layer':>7} {'params':>10} {'static':>8} {'peak':>7} {'fits':>6}")
    for n_embd in (512, 768, 1024, 1280, 1536, 2048, 3072):
        best = 0
        for L2 in range(2, 81):
            c2 = dict(cfg, n_embd=n_embd)
            if predict_peak_gb(c2, n_layer=L2) > B:
                break
            best = L2
        if best < 2:
            continue
        c2 = dict(cfg, n_embd=n_embd)
        pk = predict_peak_gb(c2, n_layer=best)
        pp = n_params(best, n_embd, V)
        print(f"[plan] {n_embd:>6} {best:>7} {pp/1e6:>9.0f}M {12*pp/1e9:>7.2f}G {pk:>6.2f}G "
              f"{'OK' if pk <= B else 'NO':>6}{'   <- default' if (n_embd, best) == (C, L) else ''}")
    print("[plan] confirm on the real card with bench_bsz before a long run")


########################################################################################################
# Bench -- runs the REAL training step at each point and reports kt/s, ms and peak VRAM
########################################################################################################

def run_bench(cfg, model, sampler, wb=None, rank=0, world=1):
    device = f"cuda:{rank}"
    sizes = [int(s) for s in str(cfg["bench_bsz"]).split(",") if s.strip()]
    fused_opts = [s.strip() in ("1", "True", "true") for s in str(cfg["bench_fused"]).split(",") if s.strip()]
    head_opts = [s.strip() in ("1", "True", "true") for s in str(cfg["bench_head_bf16"]).split(",") if s.strip()]
    gc_opts = [s.strip() in ("1", "True", "true") for s in str(cfg.get("bench_grad_cp", "0")).split(",") if s.strip()]
    zo_opts = [s.strip() in ("1", "True", "true") for s in str(cfg.get("bench_zero_opt", "0")).split(",") if s.strip()]
    ac_opts = [max(1, int(s)) for s in str(cfg.get("bench_accum", "1")).split(",") if s.strip()]
    # Bucket axis: "" = do not sweep, use whatever grad_bucket_mb the run already has (so the default
    # bench is byte-for-byte the old one). "0" means ONE collective per parameter -- the pre-bucket
    # behaviour, and the baseline the win has to be measured against.
    bk_cfg = int(max(1, cfg.get("grad_bucket_mb", 32)))
    bk_opts = [max(0, int(s)) for s in str(cfg.get("bench_grad_bucket_mb", "")).split(",") if s.strip()]
    if world == 1 and len(bk_opts) > 1:
        if _rank0():
            print("[bench] grad_bucket_mb changes nothing at nproc=1 (all_reduce_grads returns early, "
                  "there are no collectives to merge) -> keeping only the first bucket point")
        bk_opts = bk_opts[:1]
    bk_opts = bk_opts or [bk_cfg]
    bklab = lambda k: "per-param" if not k else f"{k}MB"   # what a reader of the log has to see
    if model.dt != torch.bfloat16:
        if any(fused_opts):
            if _rank0():
                print("[bench] the fused kernels are bf16-only -> dropping the fused points "
                      "(this card resolved to fp32)")
            fused_opts = [False]
        head_opts = [False]
    warmup, timed = 5, cfg["bench_steps"]
    results = []
    step_i = 0
    for head_bf16 in head_opts:
        for fused in fused_opts:
            for gc, zo, ac, bk in [(g, z, a, k) for g in gc_opts for z in zo_opts
                                   for a in ac_opts for k in bk_opts]:
                # each (fused, head_bf16, grad_cp, zero_opt, accum, bucket) sweeps its own ascending
                # sizes, so an OOM skips only the LARGER sizes of THIS combination -- that is what makes
                # the bench a clean grid (c) rather than a single frontier.
                for b in sizes:
                    c2 = dict(cfg, use_fused=fused, head_bf16=head_bf16, grad_cp=gc, zero_opt=zo,
                              accum_steps=ac, grad_bucket_mb=bk,
                              compute_dt=model.dt, bf16=(model.dt == torch.bfloat16), fp16=False)
                    # 0 = the pre-bucket loop exactly: cap 0 byte -> _flat_buckets puts one parameter in
                    # every bucket. Set the cap and THEN drop the layout, or the first arm's layout would
                    # be reused by every later arm and the comparison would measure nothing.
                    _GRAD_BUCKET_BYTES[0] = max(1 << 20, bk << 20) if bk else 0
                    reset_grad_buckets()
                    model.set_compute_flags(fused)
                    opt = build_optimizer(model, c2)
                    sampler.micro_bsz = b
                    tps = c2["ctx_len"] * b * ac * world   # GLOBAL tokens per optimiser step
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.synchronize(rank)
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(rank)
                    x = y = hidden = loss = None
                    model.train()
                    oom = False
                    try:
                        t0 = None
                        for i in range(warmup + timed):
                            clear_code_cache()
                            opt.zero_grad(set_to_none=True)
                            for ia in range(ac):
                                x, y = sampler.get_batch(i * ac + ia, device, rank, world)
                                hidden = model.forward_features(x, grad_cp=c2["grad_cp"])
                                loss, _ = compute_loss(model, hidden, y, c2)
                                (loss / ac).backward()
                            all_reduce_grads(model.parameters(), device, world)
                            clip_grad_norm_(model.parameters(), max_norm=c2["grad_clip"])
                            opt.step()
                            if i == warmup - 1:
                                torch.cuda.synchronize(rank)
                                t0 = time.time()
                        torch.cuda.synchronize(rank)
                        dt = (time.time() - t0) / timed
                    except torch.cuda.OutOfMemoryError:
                        oom = True
                        x = y = hidden = loss = None
                        opt.zero_grad(set_to_none=True)
                        torch.cuda.empty_cache()
                    # One rank OOMing while the other keeps stepping would hang the next allreduce, so
                    # the break has to be agreed on, exactly like the non-finite skip in train().
                    if all_ranks_true(oom, device):
                        if _rank0():
                            print(f"[bench] fused={int(fused)} head_bf16={int(head_bf16)} "
                                  f"grad_cp={int(gc)} zero_opt={int(zo)} accum={ac} "
                                  f"bucket={bklab(bk)} micro_bsz={b}: OOM -> skipping larger sizes", flush=True)
                        break
                    vram = torch.cuda.max_memory_allocated(rank) / 1e9
                    kt = tps / dt / 1000
                    results.append((fused, head_bf16, gc, zo, ac, bk, b, tps, kt, dt * 1000, vram))
                    if _rank0():
                        ncol = len(_GRAD_BUCKETS) if _GRAD_BUCKETS is not None else 0
                        print(f"[bench] fused={int(fused)} head_bf16={int(head_bf16)} "
                              f"grad_cp={int(gc)} zero_opt={int(zo)} accum={ac} bucket={bklab(bk)} "
                              f"micro_bsz={b:3d} tokens/step={tps:6d} {kt:5.2f} kt/s "
                              f"step={dt*1000:7.1f}ms peak_vram={vram:5.2f}GB"
                              + (f" [{ncol} collectives/step]" if world > 1 and ncol else "")
                              + (f" (x{world} GPUs)" if world > 1 else ""), flush=True)
                        if wb:
                            wb.log({"bench/kt_s": kt, "bench/step_ms": dt * 1000,
                                    "bench/peak_vram_gb": vram, "bench/micro_bsz": b,
                                    "bench/accum_steps": ac, "bench/tokens_per_step": tps,
                                    "bench/fused": int(fused), "bench/head_bf16": int(head_bf16),
                                    "bench/grad_cp": int(gc), "bench/zero_opt": int(zo),
                                    "bench/grad_bucket_mb": bk,
                                    "bench/nproc": world}, step=step_i)
                    step_i += 1
                    del opt
                    x = y = hidden = loss = None
                    torch.cuda.empty_cache()
    if results and _rank0():
        print("[bench] ---- summary ----")
        for fused, hf, gc, zo, ac, bk, b, tps, kt, ms, vram in results:
            print(f"[bench] fused={int(fused)} head_bf16={int(hf)} grad_cp={int(gc)} "
                  f"zero_opt={int(zo)} accum={ac} bucket={bklab(bk)} micro_bsz={b:3d}: {kt:5.2f} kt/s, "
                  f"step {ms:7.1f}ms, peak {vram:5.2f}GB, {kt*1000*8*3600/1e6:.0f}M tok/8h session")
        base = {(f, h, gc, zo, a, k, b): (kt, ms, vram, tps)
                for f, h, gc, zo, a, k, b, tps, kt, ms, vram in results}
        for (f, h, gc, zo, a, k, b), v in base.items():
            # the three comparisons this table exists for: fused vs eager, and -- holding bsz and
            # grad_cp fixed -- sharded vs replicated optimiser state (what (a) costs and buys).
            ref = base.get((False, h, gc, zo, a, k, b)) or base.get((True, h, gc, zo, a, k, b))
            if ref and (f, h, gc, zo, a, k, b) != (False, h, gc, zo, a, k, b) and (False, h, gc, zo, a, k, b) in base:
                print(f"[bench] fused vs eager @head={int(h)} grad_cp={int(gc)} zero_opt={int(zo)} "
                      f"accum={a} bucket={bklab(k)} bsz={b}: {v[0]/base[(False,h,gc,zo,a,k,b)][0]-1:+.1%} kt/s, "
                      f"{v[2]-base[(False,h,gc,zo,a,k,b)][2]:+.2f}GB peak")
            if zo and (f, h, gc, 0, a, k, b) in base:
                r0 = base[(f, h, gc, 0, a, k, b)]
                print(f"[bench] zero_opt 1 vs 0 @bsz={b} accum={a} bucket={bklab(k)} grad_cp={int(gc)}: "
                      f"{v[0]/r0[0]-1:+.1%} kt/s, {v[2]-r0[2]:+.2f}GB peak "
                      f"({v[2]:.2f} vs {r0[2]:.2f} GB)")
            # accum vs the same GLOBAL batch made of one big micro-batch: this is the only column
            # that answers the question accum_steps exists for -- "what does it cost to reach this
            # batch size when the micro-batch cannot grow?" A VRAM drop at equal kt/s is the win;
            # kt/s below that point is the price of re-running fwd+bwd per micro-batch.
            if a > 1 and (f, h, gc, zo, 1, k, b * a) in base:
                r1 = base[(f, h, gc, zo, 1, k, b * a)]
                print(f"[bench] accum={a} x bsz={b} vs plain bsz={b*a} (same global batch "
                      f"{v[3]:,} tok): {v[0]/r1[0]-1:+.1%} kt/s, {v[2]-r1[2]:+.2f}GB peak "
                      f"({v[2]:.2f} vs {r1[2]:.2f} GB)")
            # THE measurement the bucket axis exists for: same everything, one collective per bucket
            # vs one collective per parameter, in the SAME session -- T4 kt/s does not repeat across
            # sessions (BENCH §2c: 9,6-17,3 %), which is bigger than the effect being looked for.
            if k and (f, h, gc, zo, a, 0, b) in base:
                r0 = base[(f, h, gc, zo, a, 0, b)]
                # the delta comes from ms/step, not from the rounded kt/s column (BENCH §1b: reading a
                # delta off rounded kt/s shifts it by more than a point -- here that is the whole effect).
                print(f"[bench] bucket={k}MB vs one collective per param @bsz={b} accum={a} "
                      f"grad_cp={int(gc)} zero_opt={int(zo)}: {r0[1]/v[1]-1:+.1%} kt/s (from ms), "
                      f"{v[1]-r0[1]:+.1f} ms/step, {v[2]-r0[2]:+.2f}GB peak "
                      f"({v[1]:.1f} vs {r0[1]:.1f} ms)")
    if world > 1:
        # every rank prints its own checksum; they must match (see param_checksum)
        print(f"[r{rank}] [ddp] param checksum after bench: {param_checksum(model):.6f}", flush=True)


########################################################################################################
# Main
########################################################################################################

def build_model(cfg):
    _GRAD_FP32[0] = bool(cfg.get("grad_fp32", True))
    _CODES_DT[0] = cfg.get("codes_dtype", "int8")
    from types import SimpleNamespace
    margs = SimpleNamespace(
        n_layer=cfg["n_layer"], n_embd=cfg["n_embd"], vocab_size=cfg["vocab_size"],
        head_size=cfg["head_size"], dim_att=cfg["n_embd"], bitnet=cfg["bitnet"],
        dt=_cfg_dt(cfg), use_fused=cfg["use_fused"], cache_codes=cfg["cache_codes"],
        residual_fp32=cfg.get("residual_fp32", False))
    model = SowModel(margs)
    apply_init_weight(model, margs)
    return model, margs


def set_compute_flags(self, fused):
    """Switch the fused/eager arm in place, for the bench sweep."""
    self.args.use_fused = bool(fused)
    for blk in self.blocks:
        blk.att.fused = bool(fused)
        blk.ffn.fused = bool(fused)


SowModel.set_compute_flags = set_compute_flags


def ternary_report(model, cfg, tag):
    """The bug that keeps coming back (V3_TRACKING.md #1, sow-math-c #2) is an inverted b1.58 scale:
    every code rounds to 0, the backbone becomes a pure residual network, and the loss curve looks
    EXACTLY like a healthy run for a few hundred steps. This line is what catches it."""
    if not cfg["bitnet"]:
        return
    names = ["blocks.0.att.key", "blocks.0.ffn.key", f"blocks.{cfg['n_layer']-1}.att.value"]
    params = dict(model.named_parameters())
    for name in names:
        st = ternary_stats(params[name + ".weight"])
        print(f"[ternary:{tag}] {name}: -1={st['neg']:.2%} 0={st['zero']:.2%} +1={st['pos']:.2%}")


_DT_CHOICES = ("bf16", "fp32")


def bf16_native():
    """True only where bf16 runs on REAL tensor cores (sm_80+).

    torch.cuda.is_bf16_supported() is the wrong question and no longer asked. Since torch ~2.9 it
    counts bf16 EMULATION, so it answers True on a T4 (sm_75) too -- and on 2026-10-20 that is how a
    Kaggle T4 run labelled "fp32" silently trained in bf16 for 10,638 steps (RUNS.md 14.2). This file
    means tensor cores, so it asks the compute capability directly. Kept as its own function so
    test_sow_math_fp32.py can pretend to be a T4 on any card.
    """
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability(0)[0] >= 8


def resolve_dtype(cfg):
    """Turn the `dtype` policy into the flags the rest of the file reads.

    There are exactly TWO modes: "bf16" and "fp32".

      bf16  -> bf16, but only where bf16_native() says the tensor cores are real (sm_80+). Anywhere
               else it is REFUSED and forced to fp32, with a printed reason. Emulated bf16 is not an
               acceptable outcome even though torch offers it: it is not what "bf16" means here.
      fp32  -> eager fp32, the reference path that reproduces sow-ternary's arithmetic.

    fp16 is not one of them: its 5-bit exponent cannot hold this model's residual stream (RUNS.md 8),
    so asking for it is an error, never a silent downgrade. "auto" was removed for the same family of
    reason -- it hid which of the two paths you got, and in a T4's case it answered wrong.

    Writes cfg["dtype"], cfg["bf16"], cfg["compute_dt"] and, when the answer is fp32, switches off
    cfg["use_fused"] and cfg["head_bf16"] (both are bf16-only).
    """
    req = str(cfg.get("dtype") or "bf16").strip().lower()
    if req in ("", "none"):
        req = "bf16"
    if req == "auto":
        sys.exit("[dtype] 'auto' has been removed: it hid which path you got, and torch's "
                 "is_bf16_supported() made it pick EMULATED bf16 on a T4 (RUNS.md 14.2). Pass "
                 "dtype=bf16 (real bf16 tensor cores, else a forced fp32) or dtype=fp32 explicitly.")
    if req == "fp16":
        sys.exit("[dtype] fp16 is not supported: this trainer has exactly two modes, bf16 and fp32. "
                 "fp16's 5-bit exponent overflowed this model's residual stream and every fp16 epoch "
                 "ended at 0/500 (RUNS.md 8-11).")
    if req not in _DT_CHOICES:
        sys.exit(f"[dtype] unknown dtype={req!r}; expected one of {_DT_CHOICES}")

    has_cuda = torch.cuda.is_available()
    arch = 0
    if has_cuda:
        cap = torch.cuda.get_device_capability(0)
        arch = cap[0] * 10 + cap[1]

    if req == "bf16" and not bf16_native():
        print(f"[dtype] bf16 needs REAL bf16 tensor cores and sm_{arch} has none -> FORCING fp32. "
              f"(torch might still advertise bf16 here through EMULATION, and that path is both "
              f"slower and not what this file means by bf16.)")
        req = "fp32"

    cfg["dtype"] = req
    cfg["bf16"] = (req == "bf16")
    cfg["compute_dt"] = {"bf16": torch.bfloat16, "fp32": None}[req]
    if cfg["use_fused"] and req != "bf16":
        print(f"[dtype] the fused kernels are bf16-only -> disabling use_fused (dtype={req})")
        cfg["use_fused"] = False
    if cfg["head_bf16"] and req != "bf16":
        print(f"[dtype] head_bf16 narrows the LM-head GEMM -> disabling it (dtype={req})")
        cfg["head_bf16"] = False
    print(f"[dtype] resolved {req} (bf16_tensor_core={bf16_native()}, sm_{arch}) "
          f"| fused={cfg['use_fused']} | master + optimiser stay fp32")
    return req


def apply_tf32(cfg):
    """Set torch.backends.cuda.matmul.allow_tf32 from cfg["tf32"], per PROCESS.

    resolve_dtype() runs in the DDP parent but the flag is process-local, so every rank calls this
    on its own cfg. It applies to the fp32 arm only: on bf16 the GEMMs are already narrowed and
    TF32 has nothing to accelerate -- say so instead of silently doing nothing.

    TF32 keeps fp32's 8-bit exponent and rounds operands to a 10-bit mantissa -- WIDER than the
    bf16 arm (8 bit) this repo already accepted at max 3.6% grad drift. It is still NOT the fp32
    reference arithmetic, so a run with tf32=True is a new config to gate (§7-style tensor
    comparison + the 500-question eval), not a drop-in speed flag for a tracked arm."""
    want = bool(cfg.get("tf32"))
    fp32_arm = _cfg_dt(cfg) is None
    on = want and fp32_arm
    torch.backends.cuda.matmul.allow_tf32 = on
    if want and not fp32_arm:
        print("[dtype] tf32=True requested but compute is NOT fp32 -- TF32 only accelerates fp32 "
              "matmuls; NOT applied")
    elif on:
        print("[dtype] tf32 ON: fp32 matmuls ride the TF32 tensor cores (sm_75+). NOT bit-for-bit "
              "with the fp32 reference arm -- gate it like every arithmetic change (FP32_TRACKING).")
    return on


########################################################################################################
# Data parallel (2 GPUs) -- Kaggle hands a T4 session TWO T4s (RUNS.md 14.6) and the second one costs
# no extra quota (T4x2 bills 1 quota hour per wall-clock hour), so leaving it idle is the expensive
# option. At 191,084,544 params the per-step allreduce is a fixed 764.3 MB, i.e. +64..127 ms on a
# 2459.3 ms step (2.6..5.2%): 3.17..3.25 kt/s against 1.67 on one GPU (RUNS.md 16).
#
# WHY THERE IS NO nn.parallel.DistributedDataParallel HERE. DDP installs its gradient-reduction hooks
# in DistributedDataParallel.forward(), i.e. it only syncs when you call `model(x)`. This model is
# driven through `model.forward_features(x)` and `compute_loss(model, ...)`, which go through
# __getattr__ -- the hooks would never fire, gradients would silently stay rank-local, and the two
# replicas would drift apart while the loss curve still looked healthy. So the reduction is explicit:
# all_reduce_grads() after backward, and a configurable loss on the fp32 master either way.
#
# Launch: a Kaggle *script* kernel has no `torchrun`, and torch.multiprocessing.spawn needs to
# re-import `__main__`, which is not reliable when the runner is a notebook. So the parent re-launches
# itself as a plain `python <file>` child per rank, with the already-resolved config passed through
# SOW_CFG and the rank/world through SOW_RANK/SOW_WORLD. The extension kernels are BUILT IN THE PARENT
# before any child starts, so the children only hit the cache (no two ninja builds on one directory).
########################################################################################################

RANK, WORLD = 0, 1          # set by train(); read by _rank0()/all_ranks_true()/all_reduce_grads()


def _rank0():
    return RANK == 0


def all_ranks_true(flag, device):
    """True on EVERY rank if ANY rank reported True.

    A non-finite loss/gradient is a global event: if rank 0 skips the optimiser step while rank 1
    takes it, the two replicas diverge and every later allreduce keeps mixing two different models.
    So the skip decision has to be agreed on, not local.
    """
    if WORLD == 1:
        return bool(flag)
    import torch.distributed as dist
    t = torch.tensor([int(bool(flag))], device=device, dtype=torch.int32)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return bool(int(t.item()))


_GRAD_LIST = None      # the tensors every rank will reduce, fixed on the first step (see below)
_GRAD_BUCKETS = None   # [(params, views, numel)] -- flat-buffer groups, built with _GRAD_LIST
_GRAD_SCRATCH = None   # the ONE shared buffer (max bucket size), reused bucket after bucket
_GRAD_BUCKET_BYTES = [32 << 20]   # from cfg["grad_bucket_mb"], set in train()


def reset_grad_buckets():
    """Forget the bucket layout so the next `all_reduce_grads` rebuilds it from the CURRENT
    `_GRAD_BUCKET_BYTES`. Deciding the layout once per process is deliberate -- a rank that re-decided
    mid-run could disagree with its peer, and a mismatched collective is a hang, not a wrong number --
    but a bench sweep legitimately changes the cap BETWEEN points, and without this every arm after the
    first would silently reuse the first arm's layout and the bucket comparison would measure nothing.
    """
    global _GRAD_LIST, _GRAD_BUCKETS, _GRAD_SCRATCH
    _GRAD_LIST = _GRAD_BUCKETS = _GRAD_SCRATCH = None


def _flat_buckets(params, max_bytes):
    """Group parameters into runs that fit one flat buffer of <= max_bytes. A single parameter larger
    than the cap gets its own bucket (it cannot be split). This is what turns ~P collective calls of
    768-float vectors (all latency, serialised) into a handful of full-size ones."""
    out, cur, numel, cap_n = [], [], 0, max(1, max_bytes // 4)
    for p in params:
        if cur and numel + p.numel() > cap_n:
            out.append(cur)
            cur, numel = [], 0
        cur.append(p)
        numel += p.numel()
    if cur:
        out.append(cur)
    return out


def _bucket_views(scratch, ps):
    """Views of scratch[:numel] shaped per param -- the same region is reused by every bucket because
    buckets run one after another."""
    views, o = [], 0
    for p in ps:
        views.append(scratch[o:o + p.numel()].view(p.shape))
        o += p.numel()
    return views, o


def all_reduce_grads(params, device, world):
    """Average every rank's gradients. Each rank computed a mean over ITS OWN micro-batch, so the mean
    of the ranks is exactly the gradient of the global batch (micro_bsz * world sequences).

    Averages the gradients, NOT the weights: with an AdamW master, averaging the weights would drop
    the per-rank optimiser state and is a different (wrong) algorithm.

    The reduce list is decided ONCE and reused, and the ranks first prove it is the same size. Re-
    testing `p.grad is not None` every step means one parameter that loses its gradient on one rank
    turns the next all_reduce into a mismatched collective -- not a wrong number but a HANG, and on
    NCCL that burns the 45-min timeout and the session. Today the no-grad pattern is determined by the
    architecture (blocks.0.att.v1/v2/v0 never get a gradient, because layer 0 sets v_first = v and
    skips the value-residual gate -- verified on this file, and upstream RWKV-v7 does the same), so the
    ranks cannot disagree; the check is there to keep that true by construction if a future module
    makes a branch conditional.

    BUCKETED, not per-parameter: this model is ~400 tensors, most of them 768 floats, and one NCCL
    collective per tensor is ~400 latency round-trips serialised after backward. Gathering each
    bucket into ONE flat buffer (two _foreach copies, one all_reduce, one divide) is the same fp32
    arithmetic per element -- for world=2 a two-rank sum has no order to disagree on, so it is
    bit-for-bit what the per-parameter loop produced.
    """
    if world == 1:
        return
    global _GRAD_LIST, _GRAD_BUCKETS, _GRAD_SCRATCH
    import torch.distributed as dist
    if _GRAD_LIST is None:
        cur = [p for p in params if p.grad is not None]
        t = torch.tensor([len(cur)], device=device, dtype=torch.int64)
        outs = [torch.zeros_like(t) for _ in range(WORLD)]
        dist.all_gather(outs, t)
        cnts = [int(o.item()) for o in outs]
        if len(set(cnts)) != 1:
            sys.exit(f"[ddp] FATAL: the ranks disagree about how many parameters have a gradient "
                     f"({cnts}). Reducing anyway is a mismatched collective = a hang. A module started "
                     f"to take a gradient conditionally; make it unconditional or filter the same way "
                     f"on every rank.")
        buckets = _flat_buckets(cur, _GRAD_BUCKET_BYTES[0])
        _GRAD_SCRATCH = torch.empty(max(sum(p.numel() for p in ps) for ps in buckets),
                                    dtype=torch.float32, device=device)
        _GRAD_BUCKETS = []
        for ps in buckets:
            views, numel = _bucket_views(_GRAD_SCRATCH, ps)
            _GRAD_BUCKETS.append((ps, views, numel))
        _GRAD_LIST = cur
    for ps, views, numel in _GRAD_BUCKETS:
        torch._foreach_copy_(views, [p.grad for p in ps])
        dist.all_reduce(_GRAD_SCRATCH[:numel], op=dist.ReduceOp.SUM)
        _GRAD_SCRATCH[:numel] /= world
        torch._foreach_copy_([p.grad for p in ps], views)
    return len(_GRAD_LIST)


def param_checksum(model):
    """One number that stands for the whole weight set, so two ranks can prove they are in sync.

    The failure this catches is the quiet one: if the reduction is wrong (or missing), rank 0 and
    rank 1 drift into two different models while the loss curve on rank 0 still looks healthy. The
    checksums must match to ~6 digits -- fp32 sums through different reduction orders differ in the
    last bits, they do not differ in the first six digits.
    """
    with torch.no_grad():
        return sum(float(p.detach().float().sum().item()) for p in model.parameters())


def _shard_owners(params, world):
    """Which rank owns each parameter's OPTIMISER STATE, balanced by cumulative numel.

    Pure and deterministic: every rank derives the same list from the same (order-stable)
    named_parameters sequence, and that shared answer IS the sharding -- nothing is negotiated at
    runtime, so the ranks cannot disagree.

    Longest-processing-time-first (biggest parameter to the currently lightest rank), which is both
    well balanced (max load within 4/3 of optimal) and guarantees every rank owns something whenever
    there are at least `world` parameters. A contiguous split would not: one matrix here can outweigh
    a whole bucket of small ones, so a rank could end up with an empty shard and keep a full replica
    of the state it was supposed to shed. Ties break on rank index, so the answer is reproducible.
    """
    n = len(params)
    if world <= 1 or n == 0:
        return [0] * n
    sizes = [int(p.numel()) for p in params]
    owners = [0] * n
    load = [0] * world
    for i in sorted(range(n), key=lambda i: (-sizes[i], i)):
        r = min(range(world), key=lambda r: (load[r], r))
        owners[i] = r
        load[r] += sizes[i]
    return owners


class ShardedOptimizer:
    """ZeRO-1: each rank holds the AdamW state for ONLY its shard of the parameters.

    The arithmetic is unchanged. Every rank computes the full, already all-reduced gradient set, so a
    parameter's owner updates it with exactly the same gradient, hyper-parameters and torch AdamW
    formula it would have used unsharded -- only WHERE the 8 B/param of exp_avg/exp_avg_sq live moves
    (8/world B/param per rank). After the owner steps, the updated values are broadcast back, so every
    rank again holds the full, identical model: what is sharded is the STATE, not the weights.

    Deliberately not torch.distributed.optim.ZeroRedundancyOptimizer: this file drives the model
    through forward_features()/compute_loss() and keeps its own explicit all_reduce + clip (see the
    DDP note above), so owning the partition and the sync here is less machinery than bending a
    wrapper's assumptions -- and the local optimizer stays a plain torch.optim.AdamW, which is what
    makes the update bit-identical to the unsharded run (this branch's correctness gate is the
    exact-match 118/500, not the loss curve).

    state_dict()/load_state_dict() still speak the FULL, unsharded format a plain AdamW over the whole
    model would produce, so save_ckpt/resume are untouched and a sharded run resumes at any nproc.
    """

    def __init__(self, model, cfg, rank, world):
        self.cfg, self.rank, self.world = cfg, rank, world
        named = list(model.named_parameters())
        self._names = [n for n, _ in named]
        self._all = [p for _, p in named]
        self._owner = _shard_owners(self._all, world)
        self._full_groups = _optim_groups(named, cfg)

        # id(param) -> position in named_parameters order, so the (group-ordered) group lists can be
        # mapped back to the (named-ordered) owner list without tensor == ever being used
        gi_named = {id(p): i for i, (_, p) in enumerate(named)}
        # full flat index (the scheme AdamW.state_dict uses: concat of the group param lists) <-> the
        # local optimizer's own index, built in one pass over that same concatenation
        self._g2l, gidx = {}, 0
        for g in self._full_groups:
            for p in g["params"]:
                if self._owner[gi_named[id(p)]] == rank:
                    self._g2l[gidx] = len(self._g2l)
                gidx += 1
        self._l2g = {v: k for k, v in self._g2l.items()}

        # filter the FULL groups (never re-bucket): group identity -- my_lr_scale, weight_decay --
        # is preserved by construction, and the LR-schedule loop writes into param_groups below
        local_groups = [{**g, "params": [p for p in g["params"]
                                         if self._owner[gi_named[id(p)]] == rank]}
                        for g in self._full_groups]
        self.local_opt = torch.optim.AdamW(local_groups, lr=cfg["lr_init"],
                                           betas=(cfg["beta1"], cfg["beta2"]), eps=cfg["adam_eps"],
                                           weight_decay=0.0, amsgrad=False)
        self.param_groups = self.local_opt.param_groups
        self._bc = None      # per-owner broadcast buckets, built on the first step() (params are
                             # moved to the GPU after __init__, so the buffers must not live yet)
        total = sum(p.numel() for p in self._all)
        held = sum(p.numel() for g in local_groups for p in g["params"])
        print(f"[opt] ZeRO-1: rank {rank}/{world} holds {held:,} of {total:,} params' AdamW state "
              f"({held / max(1, total):.1%} of the 8 B/param); the rest is broadcast back after each step")

    def zero_grad(self, set_to_none=True):
        """ALL parameters, not just the owned ones. backward() writes a gradient for every parameter
        on every rank, and clip_grad_norm_ (which runs before step) reads the whole set -- so leaving
        the unowned gradients to accumulate across steps would corrupt the global clip, and the run
        would no longer be the same arithmetic as the unsharded one."""
        for p in self._all:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    def step(self):
        self.local_opt.step()          # only this rank's shard moves here
        if self.world > 1:
            import torch.distributed as dist
            if self._bc is None:
                buckets = []
                for r in range(self.world):
                    for ps in _flat_buckets([p for p, o in zip(self._all, self._owner) if o == r],
                                            _GRAD_BUCKET_BYTES[0]):
                        buckets.append((r, ps))
                scratch = torch.empty(max(sum(p.numel() for p in ps) for _, ps in buckets),
                                      dtype=torch.float32, device=self._all[0].device)
                self._bc = [(r, ps) + _bucket_views(scratch, ps) + (scratch,) for r, ps in buckets]
            for r, ps, views, numel, scratch in self._bc:
                if r == self.rank:
                    torch._foreach_copy_(views, [p.data for p in ps])   # this rank's fresh values
                dist.broadcast(scratch[:numel], src=r)
                torch._foreach_copy_([p.data for p in ps], views)       # everyone adopts them

    def _full_param_groups(self):
        """The param_groups a plain AdamW.state_dict() over the whole model would carry. Built by
        handing the full groups to a throwaway AdamW, so the dicts -- index lists, defaults and the
        custom `my_lr_scale` -- are byte-identical to the unsharded optimizer's, not merely close."""
        probe = torch.optim.AdamW(self._full_groups, lr=self.cfg["lr_init"],
                                  betas=(self.cfg["beta1"], self.cfg["beta2"]),
                                  eps=self.cfg["adam_eps"], weight_decay=0.0, amsgrad=False)
        return probe.state_dict()["param_groups"]

    def _local_state(self):
        """This rank's own optimiser state, renumbered from the local optimizer's indices to the full
        (unsharded) index space, so the per-rank pieces merge into one plain-AdamW-shaped dict."""
        return {self._l2g[i]: v for i, v in self.local_opt.state_dict()["state"].items()}

    def gathered_state_dict(self):
        """COLLECTIVE -- every rank must call it. Returns the FULL, unsharded state_dict on rank 0 and
        None elsewhere (only rank 0 writes the checkpoint), in exactly the format a plain AdamW over
        the whole model produces, so the on-disk checkpoint stays portable across nproc and loadable
        by a non-sharded run."""
        import torch.distributed as dist
        mine = self._local_state()
        if self.world > 1:
            outs = [None] * self.world if self.rank == 0 else None
            dist.gather_object(mine, outs, dst=0)          # O(state); once per checkpoint interval
            if self.rank != 0:
                return None
            merged = {}
            for part in outs:
                merged.update(part)
        else:
            merged = mine
        return {"state": merged, "param_groups": self._full_param_groups()}

    def state_dict(self):
        # guard against a silent (and hanging) non-collective save: use gathered_state_dict()
        raise RuntimeError("ShardedOptimizer.state_dict() is not usable directly -- it is collective. "
                           "Call gathered_state_dict() on every rank (save_ckpt does this).")

    def load_state_dict(self, sd):
        """Take a FULL (unsharded) state_dict -- written by a plain AdamW or by another shard -- and
        keep only this rank's parameters' entries, renumbered to the local optimizer."""
        keep = {self._g2l[k]: v for k, v in sd["state"].items() if k in self._g2l}
        self.local_opt.load_state_dict(
            {"state": keep, "param_groups": self.local_opt.state_dict()["param_groups"]})


def _own_source_path():
    """Path to this file, for the child processes to run. `__file__` first; a runner that execs the
    code without one gets None and launch_ddp() says so instead of failing obscurely."""
    for cand in (globals().get("__file__"), getattr(sys.modules.get("__main__"), "__file__", None)):
        if cand and os.path.isfile(cand):
            return os.path.abspath(cand)
    return None


_WORKER_SRC = r'''
import os, runpy, sys
SRC = SRC_PLACEHOLDER
ns = runpy.run_path(SRC, run_name="__sow_worker__")   # __name__ != "__main__": main() is not re-run
ns["train"](ns["_CFG_FROM_ENV"](), int(os.environ["SOW_RANK"]), int(os.environ["SOW_WORLD"]))
'''


def _CFG_FROM_ENV():
    return json.loads(os.environ["SOW_CFG"])


def launch_ddp(cfg, out_dir):
    """Run `cfg['nproc']` training processes, one per GPU, and wait for all of them."""
    nproc = int(cfg["nproc"])
    if not torch.cuda.is_available() or nproc < 1:
        sys.exit(f"[ddp] nproc={nproc} but CUDA is {'available' if torch.cuda.is_available() else 'NOT available'}")
    if nproc > torch.cuda.device_count():
        sys.exit(f"[ddp] nproc={nproc} but only {torch.cuda.device_count()} GPU(s) visible")

    src = _own_source_path()
    if src is None:
        sys.exit("[ddp] cannot locate this file to re-launch it as a child process (no __file__). "
                 "Run with nproc=1, or run the trainer as a plain `python sow_math_train_fp32.py`.")
    worker = os.path.join(out_dir, "_ddp_worker.py")
    with open(worker, "w") as f:
        f.write(_WORKER_SRC.replace("SRC_PLACEHOLDER", repr(src)))

    env = dict(os.environ, SOW_CFG=json.dumps(cfg), SOW_WORLD=str(nproc), SOW_RANK="0",
               TORCH_EXTENSIONS_DIR=os.environ["TORCH_EXTENSIONS_DIR"])
    procs = []

    # Forward the kill signal to the ranks -- installed BEFORE the children exist, because a SIGTERM
    # that lands during the launch would otherwise kill the parent with nothing to forward. Each child
    # has its own handler that checkpoints and exits, but Kaggle signals the kernel PROCESS, which is
    # this one sitting in p.wait(). Without the forward the parent dies, the children are orphaned and
    # the run ends with no checkpoint newer than ckpt_every_min and no [final] weights at all.
    def forward(sig, frame):
        print(f"[ddp] signal {sig} -> forwarding to {len([p for p in procs if p.poll() is None])} "
              f"live rank(s)", flush=True)
        for p in procs:
            if p.poll() is None:
                try:
                    p.send_signal(sig)
                except Exception:
                    pass

    signal.signal(signal.SIGTERM, forward)
    signal.signal(signal.SIGINT, forward)

    for rank in range(nproc):
        env["SOW_RANK"] = str(rank)
        print(f"[ddp] rank {rank} -> cuda:{rank} ({torch.cuda.get_device_name(rank)})", flush=True)
        # stderr -> stdout so Kaggle's log holds the tracebacks too (it only captures stdout).
        procs.append(subprocess.Popen([sys.executable, worker], env=env,
                                      stdout=None, stderr=subprocess.STDOUT))

    codes = [p.wait() for p in procs]
    if any(codes):
        sys.exit(f"[ddp] worker exit codes {codes} -- see the log above for the traceback")
    print(f"[ddp] all {nproc} ranks finished cleanly")


def _init_dist(world, rank, port=29511):
    import datetime
    import torch.distributed as dist
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(port))
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", world_size=world, rank=rank,
                            timeout=datetime.timedelta(minutes=45))
    return dist


def main():
    # A child launched by launch_ddp() gets the parent's ALREADY-RESOLVED config through SOW_CFG:
    # re-parsing argv there would re-run resolve_dtype and re-decide dtype/fused per rank.
    if os.environ.get("SOW_CFG"):
        train(_CFG_FROM_ENV(), int(os.environ["SOW_RANK"]), int(os.environ["SOW_WORLD"]))
        return

    cfg = dict(CFG)
    p = argparse.ArgumentParser()
    for k, v in cfg.items():
        if isinstance(v, bool):
            p.add_argument(f"--{k}", type=lambda s: s.lower() in ("1", "true", "yes"), default=v)
        else:
            p.add_argument(f"--{k}", type=type(v), default=v)
    cfg.update(vars(p.parse_args()))

    assert cfg["ctx_len"] % CHUNK_LEN == 0, "ctx_len must be divisible by 16 (kernel CHUNK_LEN)"
    assert cfg["head_size"] == HEAD_SIZE, "kernel compiled with _N_=64"

    resolve_dtype(cfg)

    if cfg["plan"]:
        # apply the vocab map first, so the budget table reflects the model that will actually run
        vm = load_vocab_map(find_vocab_map(cfg.get("vocab_map", ""), None))
        if vm is not None:
            cfg["vocab_size"] = int(vm["vocab_size"])
            print(f"[vocab] map {vm['mode']}: vocab_size -> {cfg['vocab_size']} "
                  f"(distinct={vm['distinct']} max_id={vm['old_max']})")
        print_plan(cfg)
        return

    assert torch.cuda.is_available(), "CUDA GPU required"
    cap = torch.cuda.get_device_capability(0)
    arch = cap[0] * 10 + cap[1]
    if arch < 70:
        sys.exit(f"[env] this card is sm_{arch}: 2.1 targets sm_70+ (bf16 tensor cores need sm_80, "
                 f"and the fused kernels are bf16-only). Use 2.0/sow-math on sm_60.")
    if cfg["use_fused"] and not cfg["head_bf16"]:
        print("[cfg] the fused CE kernel is bf16-only -> forcing head_bf16=True")
        cfg["head_bf16"] = True

    out_dir = cfg["out_dir"] or ("/kaggle/working" if os.path.isdir("/kaggle/working") else "./out_bf16")
    os.makedirs(out_dir, exist_ok=True)
    cfg["out_dir"] = out_dir          # pinned so the children share it (checkpoints, train_log.csv)

    if int(cfg["nproc"]) > 1:
        # Build the extensions HERE, before any child exists: two concurrent ninja builds on one
        # TORCH_EXTENSIONS_DIR is the one thing this launch must not do. The children then only load.
        need_bench = bool(cfg["bench_bsz"])
        write_and_load_kernels(cfg, out_dir,
                               need_fused=cfg["use_fused"] or (need_bench and "1" in str(cfg["bench_fused"])),
                               need_narrow=cfg["bf16"])
        return launch_ddp(cfg, out_dir)

    return train(cfg, 0, 1)


def train(cfg, rank=0, world=1):
    """One training process. world == 1 is byte-for-byte the pre-DDP behaviour; world > 1 is data
    parallel over `world` GPUs (launch_ddp), where `micro_bsz` is PER GPU and the global batch is
    `micro_bsz * world`."""
    global RANK, WORLD
    RANK, WORLD = rank, world
    device = f"cuda:{rank}"
    torch.cuda.set_device(rank)

    def log(msg=""):
        print((f"[r{rank}] {msg}" if world > 1 else msg), flush=True)

    out_dir = cfg["out_dir"] or ("/kaggle/working" if os.path.isdir("/kaggle/working") else "./out_bf16")
    os.makedirs(out_dir, exist_ok=True)
    cap = torch.cuda.get_device_capability(rank)
    arch = cap[0] * 10 + cap[1]
    log(f"[env] rank {rank}/{world} on {torch.cuda.get_device_name(rank)} sm_{arch}, "
        f"torch {torch.__version__}, out_dir={out_dir}")
    log(f"[cfg] {json.dumps(_cfg_public(cfg), default=str)}")
    apply_tf32(cfg)          # process-local flag: the parent resolved dtype, every rank applies it
    _GRAD_BUCKET_BYTES[0] = max(1 << 20, int(cfg.get("grad_bucket_mb", 32)) << 20)

    if world > 1:
        _init_dist(world, rank)
        log(f"[ddp] process group up (nccl, {world} ranks)")

    # EVERY rank seeds identically on purpose. Data parallel needs identical replicas; seeding
    # `seed + rank` (which this line did first) gives every rank its own initialisation, so the two
    # models start apart and every allreduce afterwards keeps averaging two different models -- the
    # param_checksum at the end of a run is what caught it (0.6% apart, not rounding noise). The rank
    # enters the DATA (Sampler.get_batch) instead, which is where the ranks are meant to differ.
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])

    need_bench = bool(cfg["bench_bsz"])
    write_and_load_kernels(cfg, out_dir,
                           need_fused=cfg["use_fused"] or (need_bench and "1" in str(cfg["bench_fused"])),
                           need_narrow=cfg["bf16"])

    # Data BEFORE the model: the vocab map shrinks vocab_size, so emb/head (and every resident /
    # planner figure logged right below) must be sized off the shrunk value, not the declared one.
    data_files = find_data_files(cfg)
    if data_files is None and not cfg["smoke"]:
        sys.exit("[data] FATAL: a full run needs a real corpus (the synthetic fallback is smoke-only)")
    vm = load_vocab_map(find_vocab_map(cfg.get("vocab_map", ""), data_files), data_files)
    if vm is not None:
        declared = cfg["vocab_size"]
        cfg["vocab_size"] = int(vm["vocab_size"])
        cfg["vocab_map_sha"] = vm["sha1"]
        log(f"[vocab] map {vm['mode']}: vocab_size {declared} -> {cfg['vocab_size']} "
            f"(distinct={vm['distinct']} max_id={vm['old_max']}, sha1={vm['sha1'][:12]})")
    elif _rank0():
        log(f"[vocab] no map -> the full {cfg['vocab_size']}-id vocab is used "
            f"(scripts/vocab_usage.py writes data_pkg/{VOCAB_MAP_FILENAME})")

    model, margs = build_model(cfg)
    n_param = sum(p_.numel() for p_ in model.parameters())
    mode = ("BitNet b1.58 ternary" if cfg["bitnet"] else "dense") + \
           (f" + {cfg['dtype']} compute") + \
           (" + fused kernels" if cfg["use_fused"] else " + eager ops")
    log(f"[model] L{cfg['n_layer']} D{cfg['n_embd']} V{cfg['vocab_size']} = {n_param:,} params "
        f"| {mode}")
    log(f"[model] master fp32 {n_param*4/1e9:.2f} GB + AdamW fp32 {n_param*8/1e9:.2f} GB "
        f"= {n_param*12/1e9:.2f} GB resident PER RANK (every rank holds a full replica)")
    if cfg.get("zero_opt") and world > 1:
        log(f"[model] ZeRO-1 on: AdamW state sharded {world} ways -> {n_param*4/1e9:.2f} GB master "
            f"+ {n_param*8/1e9/world:.2f} GB state = {n_param*(4+8/world)/1e9:.2f} GB resident per rank")
    # the planner models ONE GPU's memory, which is the right question here: data parallel replicates
    # the model, it does not split it.
    pred = predict_peak_gb(cfg)
    log(f"[model] planner peak ~{pred:.2f} GB per GPU vs budget {cfg['vram_budget_gb']:.2f} GB "
        f"({'OK' if pred <= cfg['vram_budget_gb'] else 'OVER -- lower n_layer/micro_bsz'})")
    model = model.to(device)
    opt = build_optimizer(model, cfg)
    if _rank0():
        ternary_report(model, cfg, "init")

    sampler = Sampler(data_files, cfg["ctx_len"], cfg["micro_bsz"], cfg["seed"], cfg["vocab_size"],
                      mode=cfg.get("sampler", "epoch"), holdout=cfg.get("eval_holdout", 0),
                      eval_windows=cfg.get("eval_windows", 64), vocab_map=vm)
    accum = max(1, int(cfg.get("accum_steps", 1)))
    tokens_per_step = cfg["ctx_len"] * cfg["micro_bsz"] * world * accum   # GLOBAL batch per step
    per_pass = sampler.pass_len * cfg["ctx_len"]
    log(f"[data] sampler={sampler.mode} windows={sampler.wins:,} ctx={cfg['ctx_len']} "
        f"one pass = {per_pass:,} token = {per_pass/max(1,tokens_per_step):,.0f} steps "
        f"at {tokens_per_step:,} tok/step"
        + (f" (micro {cfg['micro_bsz']} x accum {accum} x world {world})" if accum > 1 else ""))
    if cfg["exit_tokens"]:
        log(f"[data] exit_tokens={cfg['exit_tokens']:,} = "
            f"{cfg['exit_tokens']/max(1, per_pass):.4f} pass over the corpus")

    wb = init_wandb(cfg, tag="bench" if cfg["bench_bsz"] else ("smoke" if cfg["smoke"] else "train")) \
        if _rank0() else None
    if cfg["bench_bsz"]:
        run_bench(cfg, model, sampler, wb, rank=rank, world=world)
        if wb:
            wb.finish()
        if world > 1:
            import torch.distributed as dist
            dist.destroy_process_group()
        return

    step, tokens_seen = 0, 0
    ck = find_resume_ckpt(cfg, out_dir)
    if ck:
        log(f"[resume] loading {ck}")
        # weights_only=True is not a nicety: find_resume_ckpt auto-globs /kaggle/input/**, so any
        # dataset attached to the session can drop a ckpt_latest.pt here, and a pickle payload runs
        # arbitrary code the moment it is loaded. Everything save_ckpt writes is tensors plus a plain
        # dict/int/float cfg, so the safe reader is enough.
        sd = torch.load(ck, map_location="cpu", weights_only=True)
        # verify BEFORE loading: a shape mismatch raises here anyway, but a different dtype/sampler
        # loads cleanly and mixes two arms into one run, which nothing downstream detects.
        check_resume_cfg(cfg, sd.get("cfg"), tokens_per_step)
        model.load_state_dict(sd["model"])
        opt.load_state_dict(sd["opt"])
        step, tokens_seen = sd["step"], sd["tokens_seen"]
        try:
            torch.set_rng_state(sd["torch_rng"].cpu())
            # snapshot holds all devices' states; each rank restores ITS OWN, not all of them
            states = sd["cuda_rng"]
            torch.cuda.set_rng_state(states[rank % len(states)].cpu(), device)
        except Exception as e:
            log(f"[resume] rng restore skipped: {e}")
        del sd
        gc.collect()
        torch.cuda.empty_cache()
        log(f"[resume] step={step} tokens={tokens_seen:,} = batch {tokens_seen//max(1,tokens_per_step):,}"
            f" = {tokens_seen/max(1,per_pass):.4f} pass over the corpus")

    stop_flag = {"stop": False}

    def on_sigterm(sig, frame):
        if _rank0():
            print("[signal] SIGTERM/SIGINT -> will checkpoint and exit")
        stop_flag["stop"] = True

    signal.signal(signal.SIGTERM, on_sigterm)
    signal.signal(signal.SIGINT, on_sigterm)

    log_path = os.path.join(out_dir, "train_log.csv")
    # ONLY rank 0 may hold this handle. `open(..., "a")` reports tell()==0 until the process that
    # owns the handle writes, so a second rank opening before rank 0 flushes also passes the
    # tell()==0 test, buffers a header, and pushes it at close() -- landing mid-file as a stray
    # header row inside train_log.csv (RUNS §20, epoch 2026-10-25: line 1181 of 1182).
    log_f = open(log_path, "a") if _rank0() else None
    if log_f is not None and log_f.tell() == 0:
        log_f.write("step,loss,lr,kt_s,tokens,vram_gb,elapsed_min,val_loss,n_skip,batch\n")

    max_steps = step + cfg["smoke_steps"] if cfg["smoke"] else 10 ** 12
    t_start = time.time()
    t_last_ckpt = t_start
    t_last = time.time()
    loss_ema = kt_ema = None
    first_loss = None
    # so a run that breaks out BEFORE its first step still has a writable summary row and a
    # checkpoint instead of a NameError on the way out.
    lr = float(cfg["lr_init"])
    batch = tokens_seen // max(1, tokens_per_step)
    n_skip = 0
    # cadence in TRAINED steps (the same `batch` cursor the sampler uses), so skipped steps and a
    # changed batch shape cannot shift it. smoke_steps=200 < eval_every_steps=1000, so a default
    # smoke run never evaluates; set eval_every_steps=50 to watch the val curve of a smoke run.
    val_every = int(cfg.get("eval_every_steps") or 0)
    if val_every and sampler.holdout.size == 0:
        # eval_holdout=0 means there is nothing held out, and val_loss() would return None right where
        # the log line formats it. Turn the cadence off instead of dying 1000 steps into a long run.
        val_every = 0
    next_eval_batch = (tokens_seen // max(1, tokens_per_step)) + max(1, val_every)
    val_last = None
    model.train()
    reset_grad_buckets()         # re-decide the reduce list against THIS model, on the first step
    if val_every and _rank0():
        n_eval = max(1, int(cfg.get("eval_windows") or 0))   # what val_loss() actually scores
        sel0 = sampler.eval_select(n_eval)
        n_hold = 0 if sel0 is None else len(sel0)
        log(f"[eval] held-out val loss every {val_every} trained steps on "
            f"{n_hold}/{n_eval} windows "
            f"({n_hold * cfg['ctx_len']:,} token) -- "
            f"~{n_eval * cfg['ctx_len'] / 1700:.0f}s on a T4")

    def val_loss():
        """Rank 0 only, torch.no_grad, NO collective inside: the replicas are identical, so one
        rank's held-out number is every rank's, and a collective that only one rank reaches is the
        exact hang this loop has to avoid. Chunked by micro_bsz so an eval can never ask for more
        memory than the training step it interrupted."""
        sel = sampler.eval_select(int(cfg["eval_windows"]))
        if sel is None or len(sel) == 0:
            return None
        tot = rows = 0.0
        with torch.no_grad():
            for i in range(0, len(sel), cfg["micro_bsz"]):
                x, y = sampler.eval_batch(device, sel[i:i + cfg["micro_bsz"]])
                h = model.forward_features(x, grad_cp=False)
                _, rep = compute_loss(model, h, y, cfg)
                n = float(x.numel())
                tot += float(rep) * n
                rows += n
        return tot / max(1.0, rows)

    while step < max_steps:
        elapsed_min = (time.time() - t_start) / 60
        if elapsed_min > cfg["time_budget_min"] or stop_flag["stop"]:
            if _rank0():
                # naming WHICH condition ended the run matters in a Kaggle log: a pre-emption (signal)
                # and a budget that was simply too short look identical otherwise.
                why = "signal (SIGTERM/SIGINT)" if stop_flag["stop"] else f"time budget {elapsed_min:.1f} min"
                print(f"[exit] {why}")
            break
        if cfg["exit_tokens"] > 0 and tokens_seen >= cfg["exit_tokens"]:
            if _rank0():
                print(f"[exit] reached exit_tokens={cfg['exit_tokens']:,}")
            break

        lr = lr_at(step, tokens_seen, cfg, tokens_per_step)
        for g in opt.param_groups:
            g["lr"] = lr * g["my_lr_scale"]

        clear_code_cache()
        # The data cursor counts micro-batches CONSUMED, not steps taken: a step skipped for a
        # non-finite gradient re-draws the same windows instead of punching a hole in the epoch.
        # "random" keeps the step, so the pre-fix arms' batches stay bit-identical. With accum>1 one
        # OPTIMISER step consumes accum CONSECUTIVE micro-batches of the same permutation -- and the
        # cached ternary codes serve all of them, because no optimiser write happens in between.
        base = step if sampler.mode == "random" else tokens_seen // max(1, tokens_per_step)
        batch = base                       # completed-STEP cursor: what the eval cadence counts on
        opt.zero_grad(set_to_none=True)
        bad = False
        loss_sum = 0.0
        for ia in range(accum):
            x, y = sampler.get_batch(base * accum + ia, device, rank, world)
            hidden = model.forward_features(x, grad_cp=cfg["grad_cp"])
            loss, loss_report = compute_loss(model, hidden, y, cfg)
            # Agree on the skip BEFORE any backward/collective: a rank that skips backward while
            # another enters all_reduce_grads would hang the group, not just mis-train it.
            bad = all_ranks_true(cfg["skip_nonfinite"] and not torch.isfinite(loss), device)
            if bad:
                break
            (loss / accum).backward()      # /accum: the sum of the micro-means is the global mean
            loss_sum += float(loss_report.detach())
        if not bad:
            all_reduce_grads(model.parameters(), device, world)
            # every rank holds the same (already all-reduced) gradients, so the local norm IS the
            # global one -- no second collective here. And ONE scalar is the whole non-finite check:
            # a NaN/inf in any grad survives the sum-of-squares, and clip applies a nan clip_coef as
            # a no-op (nan < 1 is False), so the skipped step never touched the master. This replaces
            # a per-parameter isfinite().all() loop -- ~400 tensors, each `if not tensor` a hard
            # GPU->CPU sync wedged into the launch stream.
            total_norm = clip_grad_norm_(model.parameters(), max_norm=cfg["grad_clip"])
            bad = all_ranks_true(cfg["skip_nonfinite"] and not torch.isfinite(total_norm), device)
        if bad:
            # Do NOT step: a non-finite gradient would poison the fp32 master through
            # m/sqrt(v) = inf/inf = nan, and the model never recovers. Skipping one batch costs
            # 6144 tokens out of 145M; dying costs the whole session.
            #
            # tokens_seen does NOT move: it is the amount of data the model has actually learned
            # from, and it drives both the LR schedule and exit_tokens. The old version charged a
            # skipped step to it anyway -- at the 58% skip rate of RUNS 6 that annealed the whole
            # cosine on data that was never trained on, and the run looked finished while having
            # learned 42% of its budget.
            n_skip += 1
            if _rank0() and (n_skip <= 20 or n_skip % 50 == 0):
                print(f"[nan] step {step} non-finite loss/grad -> skipped ({n_skip} total)", flush=True)
            opt.zero_grad(set_to_none=True)
            step += 1
            t_last = time.time()
            if n_skip >= cfg["max_skip_steps"]:
                if _rank0():
                    print(f"[nan] FATAL: {n_skip} skipped steps (limit {cfg['max_skip_steps']}). The "
                          f"model is stuck: skipping can save the master weights but cannot recover "
                          f"the run. Stopping here instead of burning the rest of the session.",
                          flush=True)
                break
            continue
        opt.step()

        step += 1
        tokens_seen += tokens_per_step
        lv = loss_sum / accum          # the mean of the micro-batch losses the step actually trained on
        if first_loss is None:
            first_loss = lv
            if _rank0():
                print(f"[train] first loss {lv:.4f} (expect ~{math.log(cfg['vocab_size']):.2f})")
        loss_ema = lv if loss_ema is None else 0.95 * loss_ema + 0.05 * lv

        t_now = time.time()
        kt = tokens_per_step / max(1e-9, t_now - t_last) / 1000
        t_last = t_now
        if step > 2:
            kt_ema = kt if kt_ema is None else 0.9 * kt_ema + 0.1 * kt

        # Held-out eval on schedule, rank 0 only. batch is the trained-batch cursor, so the eval
        # cadence is in steps-of-real-training and a skipped step does not shift it.
        if val_every and _rank0() and batch >= next_eval_batch:
            t_ev = time.time()
            next_eval_batch += val_every
            val_last = val_loss()
            print(f"[eval] step {step} tokens {tokens_seen/1e6:.2f}M "
                  f"val_loss {val_last:.4f} train_loss {loss_ema:.4f} n_skip {n_skip} "
                  f"[{time.time()-t_ev:.0f}s]", flush=True)
            if wb:
                wb.log({"val_loss": val_last, "n_skip": n_skip,
                        "pass": tokens_seen / max(1, per_pass)}, step=step)

        if _rank0() and (step % 20 == 0 or (cfg["smoke"] and step % 10 == 0)):
            vram = torch.cuda.max_memory_allocated(rank) / 1e9
            print(f"step {step} loss {loss_ema:.4f} lr {lr:.2e} {kt_ema or 0:.2f} kt/s "
                  f"tokens {tokens_seen/1e6:.1f}M pass {tokens_seen/max(1,per_pass):.3f} "
                  f"skip {n_skip} vram {vram:.1f}GB elapsed {elapsed_min:.1f}min",
                  flush=True)
            log_f.write(f"{step},{loss_ema:.4f},{lr:.3e},{kt_ema or 0:.2f},{tokens_seen},"
                        f"{vram:.2f},{elapsed_min:.2f},"
                        f"{'' if val_last is None else f'{val_last:.4f}'},{n_skip},{batch}\n")
            log_f.flush()
            if wb:
                wb.log({"loss": loss_ema, "lr": lr, "kt/s": kt_ema or 0,
                        "Mtokens": tokens_seen / 1e6}, step=step)

        if not cfg["smoke"]:
            sharded = isinstance(opt, ShardedOptimizer)
            due = (time.time() - t_last_ckpt) / 60 > cfg["ckpt_every_min"]
            # A sharded save is a COLLECTIVE (the full state is gathered from every rank), so the
            # decision to save has to be agreed on -- rank 0 acting alone would leave rank 1 outside
            # gathered_state_dict and hang the group, exactly like the non-finite skip above. A plain
            # (unsharded) save stays rank-0-only, unchanged.
            if sharded and WORLD > 1:
                due = all_ranks_true(due, device)
            if due and (sharded or _rank0()):
                t_last_ckpt = time.time()
                sd_opt = opt.gathered_state_dict() if sharded else None
                if _rank0():
                    save_ckpt(out_dir, model, opt, step, tokens_seen, cfg,
                              keep_prev=cfg["keep_prev"], sd_opt=sd_opt)

    if not cfg["smoke"] and _rank0():
        # one last held-out number, so the file that goes with the weights ends on the same measurement
        # the next kernel will score -- val_loss falling while train_loss falls too is the difference
        # between a run that learned the task and one that memorised its own training windows.
        v = val_loss()
        if v is not None:
            val_last = v
            log_f.write(f"{step},{loss_ema:.4f},{lr:.3e},{kt_ema or 0:.2f},{tokens_seen},"
                        f"{torch.cuda.max_memory_allocated(rank)/1e9:.2f},"
                        f"{(time.time()-t_start)/60:.2f},{val_last:.4f},{n_skip},{batch}\n")
            if wb:
                wb.log({"val_loss": val_last, "n_skip": n_skip}, step=step)
            print(f"[eval] FINAL val_loss {val_last:.4f} at {tokens_seen/1e6:.2f}M trained token "
                  f"({tokens_seen/max(1,per_pass):.4f} pass) | train_loss {loss_ema:.4f} "
                  f"exp(loss)={math.exp(val_last):.2f}")

    if not cfg["smoke"]:
        # gathered_state_dict is collective, so EVERY rank calls it (it returns the full state on
        # rank 0, None elsewhere); only rank 0 writes. The loop above exits symmetrically for the
        # budget/exit_tokens conditions, so the ranks reach this together.
        sd_opt = opt.gathered_state_dict() if isinstance(opt, ShardedOptimizer) else None
        if _rank0():
            save_ckpt(out_dir, model, opt, step, tokens_seen, cfg, keep_prev=cfg["keep_prev"],
                      sd_opt=sd_opt)
            final_name = f"sow-math-{cfg['dtype']}-final.pth"
            atomic_save(model.state_dict(), os.path.join(out_dir, final_name))
            print(f"[final] weights -> {os.path.join(out_dir, final_name)}")
            if vm is not None:
                # the .pth is a bare state dict and its emb/head are the COMPACT width, so the map
                # has to travel with it or eval/infer would index a 221-row table with raw ids.
                shutil.copyfile(find_vocab_map(cfg.get("vocab_map", ""), data_files),
                                os.path.join(out_dir, VOCAB_MAP_FILENAME))
                print(f"[final] vocab map -> {os.path.join(out_dir, VOCAB_MAP_FILENAME)}")
    if log_f:
        log_f.close()
    if wb:
        wb.finish()

    if _rank0():
        ternary_report(model, cfg, "final")
    log(f"[done] steps={step} trained_tokens={tokens_seen:,} "
        f"({tokens_seen/max(1,per_pass):.4f} pass) skipped={n_skip} "
        f"elapsed={(time.time()-t_start)/60:.1f}min avg={kt_ema or 0:.2f}kt/s"
        + (f" | final val_loss={val_last:.4f}" if val_last is not None else ""))
    if world > 1:
        # every rank prints its own checksum; they must match (see param_checksum)
        log(f"[ddp] param checksum after {step} steps: {param_checksum(model):.6f}")
    if world > 1:
        import torch.distributed as dist
        dist.destroy_process_group()
    if cfg["smoke"]:
        vram = torch.cuda.max_memory_allocated(rank) / 1e9
        ok = first_loss is not None and loss_ema is not None and loss_ema < first_loss - 0.5
        log(f"[smoke] first_loss={first_loss:.3f} last_ema={loss_ema:.3f} kt/s={kt_ema or 0:.2f} "
            f"vram={vram:.1f}GB")
        log(f"[smoke] LOSS DECREASING: {'OK' if ok else 'FAIL'}")
        log(f"[smoke] planner predicted {pred:.2f}GB vs measured {vram:.2f}GB "
            f"(delta {vram-pred:+.2f}GB) -- the planner is an estimate, see FP32_TRACKING.md")
        if kt_ema:
            usable_h = 8.0
            est = kt_ema * 1000 * usable_h * 3600
            log(f"[smoke] at this rate: {est/1e6:.0f}M tokens per {usable_h}h session = "
                f"{est/145_479_034:.1%} of one ADD_base_8M epoch")
            print(f"[smoke] -> exit_tokens must be the TOTAL over all sessions: "
                  f"145479034 for one epoch")


def init_wandb(cfg, tag=""):
    """Start a wandb run when a key is configured, else None. Installs wandb on demand -- Kaggle
    images do not ship it."""
    key = cfg.get("wandb_key") or os.environ.get("WANDB_API_KEY", "")
    if not key:
        return None
    os.environ["WANDB_API_KEY"] = key
    try:
        import wandb
    except ImportError:
        print("[wandb] pip install wandb ...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "wandb"])
        import wandb
    name = cfg.get("wandb_run_name") or tag or None
    wandb.init(project=cfg.get("wandb_project") or "sow-math-bf16", name=name,
               config=_cfg_public(cfg))
    print(f"[wandb] run '{name}' -> project {cfg.get('wandb_project')}")
    return wandb


if __name__ == "__main__":
    main()
