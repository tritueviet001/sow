#!/usr/bin/env python3
"""Muon fidelity: the engine's Newton-Schulz update must equal the reference formula.

Two claims, both checked on real gradients from a real step:

1. Element for element, `src/muon.cu` computes what Muon says it computes -- sum-form momentum,
   Nesterov, normalise by ||X||_F, work on the narrow side, 5 quintic iterations with
   (3.4445, -4.7750, 2.0315). numpy does the same arithmetic independently; a mismatch means the
   port is wrong (a transposed layout, a scale applied to the wrong matrix, an iteration skipped)
   rather than merely noisy.
2. The orthogonalisation actually happened. Over the gradient's resolved band, the update's
   singular values land near 1 -- Muon's docstring promises "something like US'V^T with S' ~
   Uniform(0.5,1.5)" because the quintic deliberately overshoots convergence at zero -- while the
   gradient's condition number in that same band is 1-3 orders of magnitude larger. If the
   iteration were skipped or wrong the band would not be flat, so the 10th percentile is gated as
   well as the median.

The tolerance is a measured floor, not a theory: cuBLAS and numpy both run fp32 sgemm but pick
different reduction orders, and 5 iterations of a map with slope 3.44 at zero amplify that.
Observed on the 3060: 7.3e-07 worst element over 24 matrices.

Run: python3 tests/muon_check.py [n_layer n_embd ctx] [key=value ...]
"""
import os
import re
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "build", "sow_train")
if not os.path.exists(BIN):
    sys.exit("build/sow_train missing -- run `make train` first")

POS = [a for a in sys.argv[1:] if "=" not in a]
L, D, CTX = (int(x) for x in (POS[:3] if len(POS) >= 3 else ("4", "384", "256")))
# Any key=value after the shape is passed straight to the engine, so the same gate can be run
# against muon_nesterov=0, muon_ns_steps=3, muon_momentum_warmup=1, ... The engine parses its argv
# left to right, so these win over the defaults below.
EXTRA = [a for a in sys.argv[1:] if "=" in a]
STEP = 2                       # see the comment on cfg
OUT = "/tmp/sow22_muon_check"
MAX_ABS = 1e-4          # measured floor is 1e-6; see the docstring

# ffn_ratio 4 keeps both shapes Muon has to handle: ffn.key is [4D,D] (rows>cols, so the engine
# transposes), ffn.value is [D,4D] (rows<cols), and the attention backbones are square.  Both are
# zero-grad at step 1 (ffn.value is zero-init, which zeroes ffn.key's grad and the attention
# backbone grads), hence STEP = 2: the transposed layout only gets exercised once ffn.value moved.
cfg = ["n_layer=%d" % L, "n_embd=%d" % D, "head_size=64", "vocab_size=8192", "ctx_len=%d" % CTX,
       "micro_bsz=2", "accum=1", "seed=11", "steps=%d" % STEP, "grad_ckpt=1", "ce_chunk=512",
       "opt=muon", "muoncheck=%d" % STEP, "out_dir=" + OUT] + EXTRA
p = subprocess.run([BIN] + cfg, cwd=ROOT, capture_output=True, text=True)
if p.returncode != 0:
    sys.exit("sow_train failed:\n%s\n%s" % (p.stdout, p.stderr))

hdr = open(os.path.join(OUT, "muon_hdr.txt")).read()
kv = dict(re.findall(r"(\w+)=([-\d.e+]+)", hdr))
print("engine header:", hdr.strip())
a, b, c = (float(kv[k]) for k in "abc")
eps, ns = float(kv["eps"]), int(kv["ns_steps"])
mom, gscale, nesterov = float(kv["momentum"]), float(kv["gscale"]), int(kv["nesterov"])

shapes = [(n, int(r), int(cl)) for n, r, cl in
          (l.split() for l in open(os.path.join(OUT, "muon_idx.txt")) if l.strip())]
n_tot = sum(r * cl for _, r, cl in shapes)
g = np.fromfile(os.path.join(OUT, "muon_g.bin"), dtype=np.float32, count=n_tot)
b_prev = np.fromfile(os.path.join(OUT, "muon_b.bin"), dtype=np.float32, count=n_tot)
w = np.fromfile(os.path.join(OUT, "muon_w.bin"), dtype=np.float32, count=n_tot)
if g.size != n_tot or w.size != n_tot or b_prev.size != n_tot:
    sys.exit("dump truncated: expected %d floats, got g=%d b=%d w=%d"
             % (n_tot, g.size, b_prev.size, w.size))


def reference(G):
    """zeropower_via_newtonschulz5 from modded-nanogpt-rwkv, in float32."""
    X = G / (np.linalg.norm(G) + eps)            # G.bfloat16() there; fp32 here, like the engine
    Xt = X.T if X.shape[0] > X.shape[1] else X
    for _ in range(ns):
        A = Xt @ Xt.T
        B = A @ Xt
        Xt = a * Xt + b * B + c * (A @ B)
    return Xt                                     # the engine dumps it in this [min,max] layout


worst = (0.0, "")
off = 0
specs = []                       # (name, R, C, update_sv, normalised_grad_sv) for nonzero matrices
for name, R, C in shapes:
    n = R * C
    G = g[off:off + n].reshape(R, C).copy()
    BP = b_prev[off:off + n].reshape(R, C).copy()      # momentum buffer BEFORE this step
    W = w[off:off + n].reshape(min(R, C), max(R, C)).copy()
    off += n
    # buf = m*buf_prev + g*gscale, then u = g*gscale + m*buf (Nesterov) or u = buf.
    U = G * gscale * (1.0 + mom) + (mom * mom) * BP if nesterov else G * gscale + mom * BP
    ref = reference(U.astype(np.float32))
    err = float(np.max(np.abs(ref - W)))
    if err > worst[0]:
        worst = (err, name)
    # A zero gradient carries no direction, so its orthogonalised update is legitimately zero and
    # has no spectrum to judge.
    if np.linalg.norm(U) > 0.0:
        nu = float(np.linalg.norm(U))
        s = np.linalg.svd(W.astype(np.float64), compute_uv=False)
        sg = np.linalg.svd((U / nu).astype(np.float64), compute_uv=False)
        # "Rank" here is a numerical cut (1e-2 of the gradient's top sv), chosen so the band is far
        # from the boundary: a direction at exactly the cut gets mapped anywhere between ~0.1 and
        # ~1.0 by the quintic, which makes any min/tail/condition-number rule threshold-dependent.
        k = int((sg > 1e-2 * sg.max()).sum())
        specs.append((name, R, C, s, sg, max(k, 1)))

print("\n%d matrices checked (%d with a nonzero update), worst elementwise "
      "|engine - reference| = %.3e (%s)" % (len(shapes), len(specs), worst[0], worst[1]))
fails = []
if not (worst[0] < MAX_ABS):
    fails.append("update does not match the reference formula")

if not specs:
    sys.exit("no matrix had a nonzero gradient -- the dump proves nothing")

print("spectrum of the Muon update over the gradient's resolved band "
      "(p10/med/max = the 10th percentile, median and top sv):")
# How flat the band is scales with the iteration count: the quintic's slope at zero is 3.4445, so
# ns_steps=3 leaves the small directions near 0.1 *by design*. Only the reference's 5 iterations
# get the flatness gate; a shorter run must still be finite and must not diverge.
for name, R, C, s, sg, k in specs:
    top = s[:k]
    p10, med, mx = float(np.percentile(top, 10)), float(np.median(top)), float(top.max())
    bad = (not np.isfinite(top).all() or mx > 2.0
           or (ns >= 5 and (p10 < 0.5 or not (0.7 < med < 1.3))))
    print("  %-30s [%5d,%5d] band %4d  update %.3f/%.3f/%.3f   grad cond inside band %6.0f%s%s"
          % (name, R, C, k, p10, med, mx, float(sg[0] / max(sg[k - 1], 1e-9)),
             "   <-- FAIL" if bad else "",
             "" if ns >= 5 else "  (flatness not gated at ns_steps<5)"))
    if bad:
        fails.append("%s: p10 %.3f (want >0.5 at ns>=5), median %.3f (want 0.7..1.3), max %.3f "
                     "(want <2.0), finite=%s" % (name, p10, med, mx, bool(np.isfinite(top).all())))

p10s = np.array([np.percentile(s[:k], 10) for _, _, _, s, _, k in specs])
meds = np.array([np.median(s[:k]) for _, _, _, s, _, k in specs])
print("aggregate over %d matrices: p10 %.3f .. %.3f, median %.3f .. %.3f, top sv %.3f -- "
      "the gradient's condition number in that band was up to %.0f"
      % (len(specs), p10s.min(), p10s.max(), meds.min(), meds.max(),
         max(float(s[:k].max()) for _, _, _, s, _, k in specs),
         max(float(sg[0] / max(sg[k - 1], 1e-9)) for _, _, _, _, sg, k in specs)))

print("==== MUON %s ====" % ("FAIL" if fails else "PASS"))
for f in fails:
    print("  " + f)
sys.exit(1 if fails else 0)
