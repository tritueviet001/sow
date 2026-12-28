#!/usr/bin/env python3
"""The host-only planner: right shape arithmetic, right answer for the measured shapes, and the same
answer as scripts/memmodel.py.

`plan=1` used to call Model::build() and then print an activation estimate that was a lower bound by
construction ("~0,07 GB with grad-checkpoint" at a shape that measures 8,96 GiB). It is now pure host
arithmetic -- the formula of PLAN.md §12.0 -- which means it can refuse a 13B shape on a 12 GB card in
milliseconds instead of three minutes into a cudaMalloc. Four things can go wrong from here and each
gets a check:

  [params]  count_params() drifts from what build() allocates. Caught by running both: the planner's
            number against the `[build]` line of a real run, at the shape whose count is published
            (90.760.704 for L12/D768/V221, the figure 2.1's RUNS.md cites).
  [anchors] the fitted coefficients stop describing the measured peaks. arena_peak on 1x RTX 3060,
            world=1, grad_ckpt=1, B=1, T=10240, C=768, taken from the [bench] window like ckpt_peak.py:
            2.68 (L2) / 3.56 (L8) / 5.82 (L24) / 5.68 (L12 V65536 ce_chunk=256, accum=3) / 4.25 (L16
            with ckpt_offload=1 -- rung S1 measured rather than mirrored, and the number that prices
            the ONE boundary the replay still needs on the card). Every row reproduced to the printed
            digit over three runs. They read 5.68 / 6.53 / 8.79 / 8.96 / 7.22 until run_walk started
            releasing the grad buffer and the temporaries of each node it had already fired -- the same
            101 u, in every row, that alpha came down by (179 -> 77,7).
  [refuse]  peak= has to say "DOES NOT FIT" at 13B and still print the largest shape that does.
  [mirror]  src/train.cu and scripts/memmodel.py are the same model in two languages. Nothing but a
            check keeps them that way, so this is it: every rung of the 12.1 ladder, both sides.
"""
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "build", "sow_train")
if not os.path.exists(BIN):
    sys.exit("build/sow_train missing -- run `make train` first")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import memmodel  # noqa: E402

fails, checks = [], 0


def run(*cfg):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    p = subprocess.run([BIN, "plan=1"] + list(cfg), cwd=ROOT, capture_output=True, text=True, env=env)
    if p.returncode != 0:
        sys.exit("sow_train plan=1 %s failed: %s\n%s" % (cfg, p.stdout, p.stderr))
    return p.stdout


def ok(name, cond, detail=""):
    global checks
    checks += 1
    print("  [%-9s] %s%s" % (name, "ok" if cond else "FAIL", (" -- " + detail) if detail else ""))
    if not cond:
        fails.append(name)


TOTAL = re.compile(r"TOTAL\s+([0-9.]+) GiB/rank")
PARAMS = re.compile(r"params     : (\d+)")


def plan_total(*cfg):
    return float(TOTAL.search(run(*cfg)).group(1))


u16 = 10240 * 768 * 4 / 2 ** 30      # one [B,T,C] fp32 boundary at the anchored shape

DEPLOY = ["grad_ckpt=1", "n_layer=12", "n_embd=768", "vocab_size=221", "ctx_len=10240",
          "micro_bsz=1", "accum=1"]
BIG = ["grad_ckpt=1", "opt=muon", "n_layer=48", "n_embd=4736", "vocab_size=221",
       "ctx_len=10240", "micro_bsz=1", "world=2"]

# [params] the planner's count, the published count, and what build() actually made
got = int(PARAMS.search(run(*DEPLOY)).group(1))
real = subprocess.run([BIN] + DEPLOY + ["bench=1", "steps=1", "bench_warm=0",
                                        "out_dir=/tmp/plan_peak_build"],
                      cwd=ROOT, capture_output=True, text=True)
# A card that is busy makes this check read "build() made ?" and look like a param-count bug, so fail
# for what it is instead. Every gate here wants the GPU to itself.
if real.returncode != 0:
    sys.exit("build() run failed (rc=%d) -- is another run on the card?\n%s\n%s"
             % (real.returncode, real.stdout[-1200:], real.stderr[-1200:]))
built = re.search(r"\[build\] .*? (\d+) params", real.stdout)
ok("params", got == 90_760_704 == (int(built.group(1)) if built else -1),
   "plan says %d, build() made %s, RUNS.md says 90.760.704" % (got, built.group(1) if built else "?"))

# [anchors] the model against arena_peak measured on this box. alpha is fitted across all five rows,
# at the smallest value that leaves no row under-predicted -- under-prediction is the direction that
# makes `peak=` let a shape through that then OOMs.
for L, want in [(2, 2.68), (8, 3.56), (24, 5.82)]:
    got = plan_total("grad_ckpt=1", "n_layer=%d" % L, "n_embd=768", "vocab_size=221",
                     "ctx_len=10240", "micro_bsz=1", "accum=1")
    ok("anchor", abs(got - want) / want <= 0.08, "L%d: model %.2f vs measured %.2f (%+.1f %%)"
       % (L, got, want, 100 * (got - want) / want))
got = plan_total("grad_ckpt=1", "n_layer=12", "n_embd=768", "vocab_size=65536", "ctx_len=10240",
                 "micro_bsz=1", "accum=3", "ce_chunk=256")
ok("anchor", abs(got - 5.68) / 5.68 <= 0.08, "deploy V65536: model %.2f vs measured 5.68 (%+.1f %%)"
   % (got, 100 * (got - 5.68) / 5.68))

# [anchor] rung S1 measured, not only mirrored: ckpt_offload=1 leaves ONE boundary on the card, and
# the resident=1 term that prices it has to reproduce a real run's peak (tests/ckpt_offload.py, 4.25).
got = plan_total("grad_ckpt=1", "ckpt_offload=1", "n_layer=16", "n_embd=768", "vocab_size=221",
                 "ctx_len=10240", "micro_bsz=1", "accum=1")
ok("anchor", abs(got - 4.25) / 4.25 <= 0.02, "S1 L16 ckpt_offload=1: model %.2f vs measured 4.25 "
   "(%+.1f %%) -- without resident=1 this says %.2f" % (got, 100 * (got - 4.25) / 4.25, got - u16))
# [refuse] 13B must be refused on the host, and the ceiling must come back. Both numbers move with
# alpha: 167,20 GiB and 0,67 B were the α=179 figures, and the run_walk release took them to 148,90
# and 0,87 B -- the refusal itself is what is being checked, not the magnitude.
out = run(*BIG + ["peak=14"])
ok("refuse", "DOES NOT FIT" in out and "148." in out,
   next((l.strip() for l in out.splitlines() if "DOES NOT FIT" in l), "no refusal line"))
ok("ceiling", "largest shape that fits" in out and "0.87 B" in out,
   next((l.strip() for l in out.splitlines() if "largest shape" in l), "no ceiling line"))

# [host] rung S1 spends host RAM, which no other rung touches and nothing else prints: the plan line
# has to name the same L*u the engine asks cudaHostAlloc for, and refuse the shape with it.
out = run(*BIG + ["ckpt_offload=1", "peak=14"])
u_gib = 10240 * 4736 * 4 / 2 ** 30
ok("host", "PINNED host RAM" in out and "%.2f GiB" % (48 * u_gib) in out,
   next((l.strip() for l in out.splitlines() if "PINNED" in l), "no pinned-host line"))

# [mirror] src/train.cu and scripts/memmodel.py, rung by rung. `opt=muon` is in BIG for every rung;
# rungs that left Muon behind say so with adafactor=1, which is what overrides the state bytes there.
KNOB = dict(alpha="alpha", gamma="gamma", s_w="weight_shards", w="w_bytes", g="g_bytes")
for name, kw in memmodel.LADDER:
    rung = name.split()[0]
    # `resident` has no knob of its own: in the engine it is what ckpt_offload=1 leaves behind
    # (gamma 0 + 1 boundary on the card), so that is the flag the mirror passes.
    extra = ["%s=%g" % (KNOB[k], v) for k, v in kw.items() if k in KNOB and k != "gamma"]
    if kw.get("resident"):
        extra.append("ckpt_offload=1")
    elif "gamma" in kw:
        extra.append("gamma=%g" % kw["gamma"])
    if kw.get("adafactor"):
        extra.append("adafactor=1")
    # int8 is not a byte-count knob like `w`: it converts only the ternary matrices and adds one fp32
    # scale per row, so the mirror has to drive the engine's own `int8_master` rather than pretend
    # `w=1` says the same thing. `w=1` would price the whole model at 1 B/param, ~1,1 GiB too cheap.
    if kw.get("int8"):
        extra.append("int8_master=1")
    got = plan_total(*BIG, *extra)
    want = memmodel.peak(48, 4736, 10240, **kw)
    ok("mirror", abs(got - want) < 0.02, "%s: train.cu %.2f vs memmodel.py %.2f" % (rung, got, want))

print("\nplan_peak: %d checks, %d failed -- %s" % (checks, len(fails), "PASS" if not fails else "FAIL " + str(fails)))
sys.exit(1 if fails else 0)
