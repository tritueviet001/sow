#!/usr/bin/env python3
"""Boundary offload (rung S1): the values leave the card, the arithmetic does not move.

`ckpt_offload=1` keeps the L checkpoint boundaries in one pinned host slab instead of L card buffers,
and brings back the ONE boundary a replay is reading. Three things can go wrong and each has a number
here:

  [slope]  a boundary comes back per layer anyway -- the offload became a no-op. With it working, peak
           grows at exactly the static weight+grad+state slope that `live` grows at, because nothing
           left accumulates with L. `tests/ckpt_peak.py` is the twin of this check: same shapes,
           offload off, and there the slope must be live + 1,00 u.
  [drop]   the saving is (L-1) u, not L u. One boundary is always on the card -- forward passes block
           i's output to block i+1 as live input, so a boundary can only go down after the block above
           it has read it, and the replay holds the one it is reading. That is why PLAN.md 12.1 prices
           rung S1 with `resident=1` and not `L*gamma=0`.
  [parity] a slot is written by the wrong boundary, or read before the DMA that filled it landed. The
           engine is NOT bit-reproducible between two runs of the SAME arm: grad accumulation rides on
           atomicAdd (src/ops.cu:239,281,313,486,519,547) so the summation order is whatever the GPU
           picks. Per-parameter relative numbers are therefore meaningless on the small grads -- on a
           1e-6..1e-5 grad the same-arm repeat is as bad as the cross-arm gap (blocks.7.att.r_k:
           cross 6,4e-03 vs same 6,2e-03). So a param is judged against allclose(1e-6, 2e-3) AND
           against 3x its OWN same-arm jitter, over three samples per arm.
  [vector] the same pairs scored on the norm of the WHOLE grad vector, which cannot hide in those
           small relative gaps. Measured over 16 pairs at this shape: same-arm 1,7e-06 .. 5,7e-04,
           cross-arm 4,5e-08 .. 4,8e-04 -- the rung sits inside the band, its median even below it.
           Ceiling = max(2x the band measured in THIS run, 3e-3). An earlier version of this gate
           enforced 1e-3 from ONE same-arm sample and FAILed on a box that happened to draw 1,8e-03;
           a ceiling that follows a single noise sample tests nothing.

The ceiling was then paid for: `ck_stash(in, i-1)` was changed to `ck_stash(in, i)` in a copy of the
tree -- the exact off-by-one this gate exists to catch, every boundary read one slot late -- and that
mutant scores ||dg||/||g|| = 2,0e-01 (200x the ceiling), 183 of 270 params failing allclose and 2
dropped to zero. Five orders of separation between the noise and the bug is what makes 1e-3 a number
rather than a guess.

The arms all carry `grad_ckpt=1` on purpose. Before that was written down, the first version of this
test ran its parity arms WITHOUT it, so both arms took the non-checkpointed branch and the offload
path never executed -- the "parity" numbers it printed were pure run-to-run noise of two identical
runs. The `[cfg]` refusal in train.cu (ckpt_offload needs grad_ckpt) is what exposed it.

Measured on 1x RTX 3060, C=768, B=1, T=10240, adamw, world=1, grad_ckpt=1, arena_peak GiB:

    L            2      16        slope u/layer    delta offload
    offload=0  5.68    7.66          4.83              --
    offload=1  5.65    7.22          3.83           -0.44 = -15u

Time is NOT gated here: the copies run at the PCIe ceiling (1006 MB/step in 317 ms = 3,18 GB/s at this
shape) and the overhead scales as 1/C, so +10,9 % at C=768 is +1,8 % at C=4736 -- inside the 8 % gate
only at the deploy shape, which is why the ladder turns this on for long ctx and big C.

Run: python3 tests/ckpt_offload.py [n_layer n_embd ctx]   (defaults 16 768 10240)
"""
import math
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "build", "sow_train")
if not os.path.exists(BIN):
    sys.exit("build/sow_train missing -- run `make train` first")

DEEP, C, CTX = (int(x) for x in (sys.argv[1:4] if len(sys.argv) > 3 else (16, 768, 10240)))
SHALLOW, B = 2, 1
PEAK = re.compile(r"graph ([0-9.]+) GB \(peak ([0-9.]+)\)")
u = B * CTX * C * 4 / 2 ** 30
fails = []


def bench(L, extra):
    cfg = ["bench=1", "steps=2", "bench_warm=1", "world=1", "grad_ckpt=1", "n_layer=%d" % L,
           "n_embd=%d" % C, "vocab_size=221", "ctx_len=%d" % CTX, "micro_bsz=%d" % B, "accum=1",
           "out_dir=/tmp/ckpt_offload_L%d_%s" % (L, "on" if "ckpt_offload=1" in extra else "off")]
    p = subprocess.run([BIN] + cfg + list(extra), cwd=ROOT, capture_output=True, text=True)
    if p.returncode != 0:
        sys.exit("sow_train %s failed:\n%s\n%s" % (cfg + list(extra), p.stdout, p.stderr))
    m = PEAK.search([l for l in p.stdout.splitlines() if l.startswith("[bench]")][-1])
    return float(m.group(2)), float(m.group(1))


def report(name, cond, detail):
    print("  [%-7s] %s -- %s" % (name, "ok" if cond else "FAIL", detail))
    if not cond:
        fails.append(name)


# ---------------------------------------------------------------- [slope] and [drop]
on2, live2 = bench(SHALLOW, ["ckpt_offload=1"])
onN, liveN = bench(DEEP, ["ckpt_offload=1"])
off2, _ = bench(SHALLOW, ["ckpt_offload=0"])
offN, _ = bench(DEEP, ["ckpt_offload=0"])
slope = (onN - on2) / (DEEP - SHALLOW) / u
live = (liveN - live2) / (DEEP - SHALLOW) / u
print("  offload=1: L=%d peak %.2f  L=%d peak %.2f   -> %.2f u/layer over a live that grows %.2f"
      % (SHALLOW, on2, DEEP, onN, slope, live))
if abs(slope - live) > 0.3:
    report("slope", False, "peak still grows %.2f u/layer beyond live: a boundary is being kept per "
                           "layer anyway, so the offload did not take it off the card" % (slope - live))
else:
    report("slope", True, "no boundary accumulates per layer (%.2f u/layer on top of live)"
           % abs(slope - live))

want = -(DEEP - 1) * u
got = onN - offN
report("drop", abs(got - want) <= 0.5 * u,
       "L=%d: %.2f -> %.2f GiB = %+.2f GiB, expected (L-1)*u = %+.2f (one boundary stays on card)"
       % (DEEP, offN, onN, got, want))

# ------------------------------------------------------------------------ [parity]
# Small shape, warm weights, one step, per-parameter grad norms. Warm first because at init the
# value-residual gate is zero-init and a mis-slotted boundary hides under fp32 noise.
W = ["n_layer=8", "n_embd=384", "head_size=64", "vocab_size=8192", "ctx_len=512",
     "micro_bsz=2", "accum=2", "seed=11"]
warm = subprocess.run([BIN] + W + ["steps=24", "lr_init=6e-4", "warmup_steps=0", "save_every=24",
                                   "out_dir=/tmp/ckpt_offload_warm"], cwd=ROOT,
                      capture_output=True, text=True)
if warm.returncode != 0:
    sys.exit("warm-up run failed:\n%s\n%s" % (warm.stdout[-1500:], warm.stderr[-1500:]))
CK = ["resume=/tmp/ckpt_offload_warm/sow-final.pt", "dump=1", "steps=1"]


def arms(tag, extra):
    d = "/tmp/ckpt_offload_arm_" + tag
    p = subprocess.run([BIN] + W + CK + extra + ["out_dir=" + d], cwd=ROOT,
                       capture_output=True, text=True)
    if p.returncode != 0:
        sys.exit("arm %s failed:\n%s\n%s" % (tag, p.stdout[-1500:], p.stderr[-1500:]))
    with open(os.path.join(d, "parity_grads.txt")) as f:
        return {n: float(v) for n, v in (l.split() for l in f)}


def worst(x, y):
    r, k = max((abs(x[n] - y[n]) / max(abs(x[n]), y[n], 1e-12), n) for n in x)
    return r, k


def gnorm(x):
    return math.sqrt(sum(v * v for v in x.values()))


A = [arms("A%d" % i, ["grad_ckpt=1", "ckpt_offload=0"]) for i in (1, 2, 3)]   # boundaries on the card
B = [arms("B%d" % i, ["grad_ckpt=1", "ckpt_offload=1"]) for i in (1, 2, 3)]   # the rung under test

# --------------------------------------------------------------------- the noise the gate must live in
# The engine is NOT bit-reproducible between two runs of the same command with the same seed: the
# grad accumulation of layernorm/groupnorm weights, of the recurrence taps and of the embedding table
# goes through atomicAdd (src/ops.cu:239,281,313,486,519,547), and the addition order is whatever the
# GPU picks. Measured here, three samples per arm, sixteen pairs:
#     same-arm   ||dg||/||g||   1,7e-06 .. 5,7e-04   (median 2,1e-04)
#     cross-arm  ||dg||/||g||   4,5e-08 .. 4,8e-04   (median 1,3e-04)
# so the offload arm lands INSIDE the same-arm band -- its median is even below it. Per parameter the
# same story: the worst relative gaps sit on grads of 1e-6..1e-5 (a hundred times under the median
# |g|) where the same-arm repeat is just as bad, e.g. blocks.7.att.r_k cross 6,4e-03 vs same 6,2e-03.
# A single sample of that band is therefore worthless as a ceiling, which is what this test used to
# do: it asked for 1e-3 and once drew a floor of 1,8e-03 out of the same box, FAILing a rung that
# round-trips raw floats and cannot change a value. The ceilings below are derived from the band.
ATOL, RTOL = 1e-6, 2e-3            # tests/ckpt_equiv.py's rule for the same claim
NORM_CEIL = 3e-3                   # 5x the worst same-arm pair seen over 16 pairs at this shape
SAME_K = 3                         # cross may also be judged against 2x what THIS run measured


def same_arm(X):
    return max(math.sqrt(sum((X[i][k] - X[j][k]) ** 2 for k in X[i])) / gnorm(X[i])
               for i in range(len(X)) for j in range(i + 1, len(X)))


def jit(x):   # per-parameter absolute jitter across samples of one arm
    return {k: max(abs(x[i][k] - x[j][k]) for i in range(len(x)) for j in range(i + 1, len(x)))
            for k in x[0]}


floorn = max(same_arm(A), same_arm(B))
delta = max(math.sqrt(sum((a[k] - b[k]) ** 2 for k in a)) / gnorm(a) for a in A for b in B)
report("vector", delta <= max(2 * floorn, NORM_CEIL),
       "||g_offload - g_stored|| / ||g|| = %.3e (worst of %d cross pairs), ceiling %.3e = max(2x "
       "measured same-arm band, %.0e); same-arm band this run %.3e"
       % (delta, len(A) * len(B), max(2 * floorn, NORM_CEIL), NORM_CEIL, floorn))

jA, jB = jit(A), jit(B)
bad, dropped = [], 0
for i, a in enumerate(A):
    for j, b in enumerate(B):
        for k in a:
            gap = abs(a[k] - b[k])
            band = ATOL + RTOL * max(abs(a[k]), abs(b[k]))
            own = 3 * max(jA[k], jB[k])           # what this param jitters within one arm
            if gap > max(band, own, 1e-9):
                bad.append((k, a[k], b[k], gap, own))
            if a[k] != 0 and b.get(k, 0.0) == 0.0:
                dropped += 1
worst_rel, worst_k = worst(A[0], B[0])
report("parity", not bad and not dropped,
       "%d params x %d arm pairs, failing %d, dropped-to-zero %d: worst rel %.3e at %s. Judged "
       "against allclose(%g,%g) AND 3x each param's own same-arm jitter, because relative gaps on "
       "grads near 1e-6 are atomicAdd ordering, not a slot bug (same-arm pairs show the same, "
       "e.g. blocks.7.att.r_k cross 6,4e-03 vs same 6,2e-03)"
       % (len(A[0]), len(A) * len(B), len(bad), dropped, worst_rel, worst_k, ATOL, RTOL))
for k, x, y, gap, own in sorted(bad, key=lambda r: -r[3])[:5]:
    print("      failing: %-28s stored %.6e offload %.6e gap %.2e (same-arm jitter %.2e)" % (k, x, y, gap, own))

print("\nckpt_offload: %s" % ("PASS -- boundaries left the card and nothing else moved"
                              if not fails else "FAIL " + str(fails)))
sys.exit(1 if fails else 0)
