#!/usr/bin/env python3
"""Gradient-checkpointing memory regression: a step may hold ONE boundary value per layer, not two.

`Model::backward_ckpt` recomputes block i and then needs d(loss)/d(boundary_i) as the seed. The
boundary already carries it -- `ckpt_boundary` makes the boundary a leaf, and the walk of block i+1
differentiated into it -- so the seed is handed over (`out->grad = ck_b[i]->grad`) instead of being
copied into a fresh buffer. That matters because a leaf's grad is only freed when the leaf is: the
copy path left every one of the L boundary gradients alive until `ckpt_release()` at the end of the
step, and the high-water mark grew by a second [B,T,C] for every layer added.

Measured on 1x RTX 3060, C=768, B=1, T=10240, adamw, world=1, grad_ckpt=1, arena_peak GiB:

    L            2      4      8     16     24
    before     5.71   6.05   6.73   8.10   9.47      delta/layer = 5,83 u
    after      5.68   5.96   6.53   7.66   8.79      delta/layer = 4,83 u

`u = B*T*C*4` = 0,0293 GiB here, and `arena_live` (the `graph` column) rises at 3,83 u/layer in both,
which is the static weight+grad+state of a layer (7.534.848 params x 16 B). So the 2 u/layer of the
old slope was exactly ck_b's value plus ck_b's grad, and the new slope is the value alone. At the
13B shape (L=48, C=4736, T=10240) the removed term is (L-1)*u = 8,5 GiB per rank.

Numerical neutrality is NOT judged here against a fixed epsilon: this engine is not bit-reproducible
between two runs of the SAME binary at the SAME seed (cuBLAS reduction order), and the spread was
3,5e-02 on loss over 20 steps at L=8, against 3,0e-02 for the change itself. `tests/ckpt_equiv.py`
carries the equivalence claim -- grad_ckpt=1 vs grad_ckpt=0 on loss and per-parameter grads -- and
that is the gate that would catch a lost boundary gradient.

Run: python3 tests/ckpt_peak.py [C ctx]
"""
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "build", "sow_train")
if not os.path.exists(BIN):
    sys.exit("build/sow_train missing -- run `make train` first")

C, CTX = (int(x) for x in (sys.argv[1:3] if len(sys.argv) > 2 else (768, 10240)))
B, LS = 1, (2, 16)
PEAK = re.compile(r"graph ([0-9.]+) GB \(peak ([0-9.]+)\)")


def peak_at(L):
    cfg = ["bench=1", "steps=2", "bench_warm=1", "world=1", "grad_ckpt=1", "n_layer=%d" % L,
           "n_embd=%d" % C, "vocab_size=221", "ctx_len=%d" % CTX, "micro_bsz=%d" % B, "accum=1",
           "out_dir=/tmp/ckpt_peak_L%d" % L]
    p = subprocess.run([BIN] + cfg, cwd=ROOT, capture_output=True, text=True,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "0")))
    if p.returncode != 0:
        sys.exit("sow_train %s failed:\n%s\n%s" % (cfg, p.stdout, p.stderr))
    m = PEAK.search([l for l in p.stdout.splitlines() if l.startswith("[bench]")][-1])
    return float(m.group(2)), float(m.group(1))


u = B * CTX * C * 4 / 2 ** 30
rows = [(L, *peak_at(L)) for L in LS]
slope = (rows[-1][1] - rows[0][1]) / (rows[-1][0] - rows[0][0]) / u
live = (rows[-1][2] - rows[0][2]) / (rows[-1][0] - rows[0][0]) / u
for L, pk, gv in rows:
    print("  L=%-3d peak %.2f GiB  live %.2f GiB" % (L, pk, gv))
print("  delta peak = %.2f u/layer   delta live = %.2f u/layer   (u = %.4f GiB)" % (slope, live, u))

# One u of headroom on the target: the term this gate watches is 1 u, and the static part (live) is
# not allowed to move either, or the shape stopped being the one the numbers above were taken on.
if abs(slope - 1.0 - live) > 0.3:
    sys.exit("FAIL -- peak grows %.2f u/layer over a live that grows %.2f: expected exactly one "
             "boundary buffer per layer (1,00), i.e. %.2f. A second one is the ck_b->grad accumulation "
             "this gate exists to catch." % (slope, live, 1.0 + live))
print("ckpt_peak: PASS -- one boundary [B,T,C] per layer on card, %.2f u/layer of gradient gone" % (slope - live))
