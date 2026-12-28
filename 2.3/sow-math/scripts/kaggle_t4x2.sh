#!/bin/sh
# sow-math 2.2 — Kaggle Tesla T4 x2 scenario.
#
# The engine part below has now RUN on Kaggle: scripts/kaggle_push.py is the wrapper that
# actually shipped it (one-file script kernel), and its raw log is runs/kaggle-t4x2-v2.log.
# This file stays as the readable statement of the scenario and of the arithmetic behind the
# token budget. Line 4) is still hand-written: the 500-question gate needs the fixed eval bundle
# (see kaggle_push.py EVAL_REL). The 2-rank path of line 5) HAS since been built and measured —
# WORLD=2, and its T4 numbers are in runs/kaggle-dp1-t4x2.log.
#
# On Kaggle the T4 is sm_75 and has no bf16 tensor cores, so 2.1's own dtype resolver
# collapses to fp32 there — which is exactly the arm this engine is a port of, so no
# numeric mode needs choosing on the T4: fp32 eager is the only one.
#
#   DATA=/kaggle/input/datasets/tritueviet/sow-math-add8m-data/math_add8m.bin \
#   OUT=/kaggle/working/train1 sh scripts/kaggle_t4x2.sh
#  (Kaggle mounts an attached dataset under /kaggle/input/datasets/<owner>/<slug>/; glob for the
#   file if unsure — scripts/kaggle_push.py's kernel does exactly that.)
set -e
cd "$(dirname "$0")/.."

DATA=${DATA:-math_add8m.bin}
OUT=${OUT:-out_t4}
CTX=${CTX:-1024}          # ctx_len per sequence; tokens per micro-batch = BSZ * CTX
BSZ=${BSZ:-2}
ACCUM=${ACCUM:-3}         # global batch = BSZ * CTX * ACCUM tokens/step
# Token budget, not epoch: one rank MEASURED at 2.16 kt/s on a T4 (runs/kaggle-t4x2-v2.log),
# so ~11.5 usable hours buys ~89 M = 0.61 epoch. 62,914,560 / 6144 = 10,240 steps exactly
# = ~8.1 h, which leaves the margin for build + gates + eval. Raise it only if you really
# have 2 ranks training.
TOKENS=${TOKENS:-62914560}
EPOCH_TOKENS=144953856    # ADD_base_8M
STEPS=${STEPS:-0}         # 0 => TOKENS / (BSZ * CTX * ACCUM)
SAVE_EVERY=${SAVE_EVERY:-500}
WORLD=${WORLD:-1}         # 2 = both T4 train (rank 0 + forked rank 1), with ZeRO-1
DP=""
if [ "$WORLD" -gt 1 ]; then DP="world=2"; fi

# 1) build for sm_75. The default in the Makefile is SM=86 (this box); the T4 needs 75.
#    Two bugs only showed up ON Kaggle and are now fixed here: the Makefile never created
#    build/ (order-only prereq), and -lcuda is not linkable on Kaggle's CUDA 12.8 image
#    (libcuda.so.1 exists from the driver, the linker symlink does not) while the engine only
#    ever calls the runtime API.
make SM=75 -j2 all
# The binary must carry T4 cubins, not PTX it would have to JIT at start-up:
cuobjdump -lelf build/sow_train | grep -q sm_75 || { echo "build has no sm_75 SASS"; exit 1; }

# 2) read the budget before asking the card for anything:
#    static = 16 B/param (fp32 master 4 + grad 4 + AdamW m,v 8); the graph is what is left.
./build/sow_train plan=1 n_layer=12 n_embd=768 vocab_size=65536 ctx_len="$CTX" micro_bsz="$BSZ" grad_ckpt=1

# 3) train. WORLD=1 (default) leaves GPU 1 out of the optimiser loop — step 4 is what it is for.
#    WORLD=2 runs both cards: the binary forks rank 1 and exchanges over /dev/shm (see step 5).
#    Measured on the T4 itself, 191 M params, grad_ckpt=1, ce_chunk=512 (runs/kaggle-t4x2-v2.log;
#    the 3060 column is the same blob on the same 9 arms, runs/local-3060-grid-smoke.log):
#      512  tok/mb  1x512    1.93 kt/s   peak 3.93 GB   (3060: 2.79)
#      1024 tok/mb  2x512    2.19 kt/s   peak 4.21 GB   (3060: 3.49)
#      2048 tok/mb  2x1024   2.27 kt/s   peak 4.77 GB   (3060: 3.84)  <- best
#      2048 tok/mb  4x512    2.23 kt/s   peak 4.77 GB   (3060: 4.00)
#      4096 tok/mb  2x2048   2.03 kt/s   peak 5.89 GB   (3060: 4.04)
#      6144 tok/step 2x1024 accum3  2.15 kt/s  peak 4.77 GB  (3060: 3.90)  <- the default below
#    ckpt=0 costs +2.5 GB at 512 tok and +5.5 GB at 1024, and OOMs at 2048 tok even on a 16 GB
#    card (device free 0.005 / 14.562 GB): checkpointing is what makes any of these fit.
#    peak VRAM is identical to the 3060 down to the decimal, so the two cards differ ONLY in
#    speed, and the speed ratio is 0.50-0.69x (median ~0.59), not the 0.41x projected from 2.1's
#    UNcheckpointed arm. 2.1 BENCH 2 (one T4, fp32, grad_cp=False, bsz 8) is 1.67 kt/s at
#    11.87 GB; 2.2 at the same 4096 tok/mb does 2.03 kt/s in 6.68 GB, i.e. +22% speed at -44%
#    VRAM, and peaks at 2.27 kt/s. Session arithmetic now uses the measured 2.16 kt/s of the
#    200-step run, not a projection.
#    Global batch is 2048 * ACCUM = 6144 tokens/step — the same effective batch 2.1's fp32 arm
#    trained at, so the 500-question gate stays comparable.
if [ "$STEPS" -eq 0 ]; then
  STEPS=$((TOKENS / (CTX * BSZ * ACCUM)))
fi
# WORLD=2 has to see both devices, so the pin only applies to the single-rank arm. TOKENS is a
# PER-RANK budget: under DP the global batch is WORLD times bigger, so the same TOKENS finishes
# the same step count with twice the data per step.
if [ "$WORLD" -gt 1 ]; then EXPORTS=""; else EXPORTS="CUDA_VISIBLE_DEVICES=0"; fi
env $EXPORTS ./build/sow_train $DP \
  n_layer=12 n_embd=768 vocab_size=65536 chunk_len=16 head_size=64 \
  ctx_len="$CTX" micro_bsz="$BSZ" accum="$ACCUM" grad_ckpt=1 ce_chunk=512 \
  data="$DATA" out_dir="$OUT" steps="$STEPS" save_every="$SAVE_EVERY" \
  lr_init=6e-4 lr_final=6e-5 warmup_steps=267 exit_tokens="$EPOCH_TOKENS"

# 4) the second T4: score the run with 2.1's 500-question gate. Converting is a format hop,
#    not a re-training step, so it is safe to do while rank 0 is still writing.
python3 tools/sowc2pt.py "$OUT/ckpt_last.pt" "$OUT/sow-2.2.pth"
#    then, in the same notebook cell or a second one pinned to GPU 1:
#      CUDA_VISIBLE_DEVICES=1 python3 ../2.1/sow-math/sow_math_eval.py \
#        --weights "$OUT/sow-2.2.pth" --test ../2.1/sow-math/eval_data/ADD_base_test.jsonl \
#        --limit 500 --bitnet
#    Reference from 2.1 (same corpus, same shape, 1 epoch, 2xT4): exact-match 118/500 = 23.6 %,
#    118/118 = 100 % on operands inside +-999. A 2.2 run that does not land near that is not
#    a port of the same training.

# 5) the 2-rank path EXISTS: world=2 forks rank 1 inside the binary and speaks ZeRO-1 over
#    /dev/shm + cudaHostRegister (no NCCL, no PCIe-P2P assumption). Same knobs as 2.1:
#      torch-distributed data parallel  <=>  world=2
#      ZeRO-1 optimizer shard           <=>  (automatic with world=2)  => 12 B/param per rank
#    Measured on 2xT4 (runs/kaggle-dp1-t4x2.log, L12/D768, 2048 tok/mb PER RANK, 4096 tok/step):
#      peak 4.06 GB / vram 4.35 GB per rank, xchg 239 ms median, 2.09 kt/s AGGREGATE.
#    That is NOT 2x one rank (2.23 kt/s at the same per-rank batch): the step costs ~2.0 s where
#    the solo step is 0.92 s and only 0.24 s of the gap is the measured exchange. So DP buys
#    MEMORY (-0.71 GB Adam state per card, 0.94 B -> 1.25 B ceiling) and 2x global batch, not
#    speed, until the exchange overlaps backward. Under DP a save is three files:
#    ckpt_last.pt (weights only) + ckpt_last.pt.r{0,1}.swod (per-rank Adam shards) — resume
#    needs the matching pair, and tools/sowc2pt.py still works because SOWC did not change.
#      WORLD=2 BSZ=4 CTX=512 ACCUM=1 OUT=/kaggle/working/dp1 sh scripts/kaggle_t4x2.sh
