#!/usr/bin/env python3
########################################################################################################
# Preset: push 2.1's NEXT-version arm to Kaggle as a script kernel -- b1.58 ternary, COMPUTE fp32.
#
# Why fp32 and not bf16. The arm used to run fp16, and fp16's 5-bit exponent cannot hold this model's
# residual stream (~3e4 through depth); every full fp16 epoch ended at 0/500 (RUNS.md 8-11). The fp32
# reference is the other half of that A/B: it reproduces sow-ternary's arithmetic exactly.
#
# `dtype=fp32` is PINNED ON PURPOSE. This preset used to say `dtype=auto` on the belief that "a T4 is
# sm_75 and has no bf16, so auto resolves to fp32". That belief is dead, and it cost a whole session:
# since torch ~2.9 is_bf16_supported() counts bf16 EMULATION and returns True on sm_75, so the first
# session really ran **bf16** (its log says `resolved bf16 (bf16_supported=True, sm_75)`) at 1.61 kt/s
# -- an arm labelled fp32 that was not fp32 (RUNS.md 14.2). `auto` no longer exists in the trainer at
# all: dtype has exactly two modes, and this preset states the one it wants.
#
#   python3 scripts/push_fp32_epoch1.py                 # push + run session 1
#   python3 scripts/push_fp32_epoch1.py --dry-run       # print the baked CFG, push nothing
#
# NOTE the cost of honesty: measured on a T4, fp32 is the SLOW arm -- 1.67 kt/s at bsz 8, and OOM at
# bsz 12 (which is why this preset keeps grad_cp=True), against 2.54-2.65 kt/s for bf16 + fused. A run
# whose goal is wall-clock rather than the A/B should use dtype=bf16 + use_fused=True + grad_cp=False
# + micro_bsz=24. Both tables and the push command: BENCH.md.
#
# Session 2 (only needed if session 1 hits the time budget): push the SAME kernel again, this time
# with session 1's output attached as a read-only data source and resume=auto, so it continues from
# ckpt_latest.pt. See RUNS.md for the exact command and for the scoring step.
########################################################################################################

import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PUSH = os.path.join(HERE, "push_kernel.py")

# the shared HF dataset holding data_pkg/math_add8m.bin (private; the T4 still needs --internet off
# only if the trainer cannot find the corpus locally, which the dataset mount solves)
DATASET = "tritueviet/sow-math-add8m-data"
REF_EPOCH_TOKENS = 145_479_034          # one full pass over ADD_base_8M

OVERRIDES = [
    "smoke=False",
    "micro_bsz=12",                     # 6144 tok/step -- the reference batch
    "grad_cp=True",                     # fp32 at bsz 12 does NOT fit 16 GB without it (BENCH.md);
                                        # same arithmetic, ~20% slower than the no-grad_cp path
    "dtype=fp32",                       # PINNED: "auto" resolves to bf16 even on a T4 (see header)
    "use_fused=False",                  # the fused kernels are bf16-only
    "head_bf16=False",
    "lr_init=6e-4", "lr_final=6e-5", "warmup_steps=267",   # the reference schedule
    f"exit_tokens={REF_EPOCH_TOKENS}",  # TOTAL over all sessions
    "time_budget_min=690",              # 11.5 h, under Kaggle's 12 h session cap
    "ckpt_every_min=20",
    "resume=none",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--account", type=int, default=1)
    ap.add_argument("--slug", default="sow-math-fp32-epoch1")
    ap.add_argument("--machine-shape", default="NvidiaTeslaT4",
                    help="pin the GPU: NvidiaTeslaT4 (sm_75, no bf16) is the intended target")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cmd = [sys.executable, PUSH, "--account", str(args.account), "--slug", args.slug,
           "--dataset", DATASET, "--machine-shape", args.machine_shape]
    if args.dry_run:
        cmd.append("--dry-run")
    cmd += OVERRIDES
    print("[push_fp32_epoch1] " + " ".join(cmd))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
