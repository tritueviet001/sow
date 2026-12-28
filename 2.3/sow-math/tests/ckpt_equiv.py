#!/usr/bin/env python3
"""Gradient-checkpointing equivalence: grad_ckpt=1 must reproduce grad_ckpt=0.

Recomputing a block instead of storing its activations changes only *when* the same
kernels run, never their result. Anything that breaks that (a lost boundary gradient, a
node fired twice, a scratch buffer freed while still referenced) shows up here as a
diverging loss curve or a mismatched per-parameter grad norm -- both of which this test
has caught in development.

Run: python3 tests/ckpt_equiv.py [n_layer n_embd ctx]
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "build", "sow_train")
if not os.path.exists(BIN):
    sys.exit("build/sow_train missing -- run `make train` first")
L, D, CTX = (int(x) for x in (sys.argv[1:4] if len(sys.argv) > 3 else (4, 384, 256)))

CFG = ["n_layer=%d" % L, "n_embd=%d" % D, "head_size=64", "vocab_size=8192",
       "ctx_len=%d" % CTX, "micro_bsz=2", "accum=2", "seed=11", "steps=6"]
WARM = ["n_layer=%d" % L, "n_embd=%d" % D, "head_size=64", "vocab_size=8192",
        "ctx_len=%d" % CTX, "micro_bsz=2", "accum=2", "seed=11", "steps=24",
        "lr_init=6e-4", "warmup_steps=0", "save_every=24"]


def run(out_dir, extra, cfg=CFG):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    p = subprocess.run([BIN] + cfg + extra + ["out_dir=" + out_dir], cwd=ROOT,
                       capture_output=True, text=True, env=env)
    if p.returncode != 0:
        sys.exit("sow_train %s failed:\n%s\n%s" % (extra, p.stdout, p.stderr))
    steps = [l for l in p.stdout.splitlines() if l.startswith("[step")]
    grads = os.path.join(ROOT, out_dir, "parity_grads.txt")
    norms = {}
    if os.path.exists(grads):                      # only the dump=1 runs write per-param grads
        with open(grads) as f:
            norms = {n: float(v) for n, v in (l.split() for l in f)}
    return steps, norms


# Warm the weights first. At initialisation the value-residual gate is zero-init, so the
# cross-block tap carries almost no gradient and a lost handoff hides under fp32 noise;
# after 24 steps that path is live and a dropped gradient is impossible to miss.
run("out_ckp_warm", [], cfg=WARM)
WARMCK = ["resume=out_ckp_warm/sow-final.pt"]
off, goff = run("out_ckp_off", WARMCK + ["dump=1", "steps=1"])
on, gon = run("out_ckp_on", WARMCK + ["grad_ckpt=1", "dump=1", "steps=1"])

fails = 0
# allclose-style: the absolute floor keeps a param whose grad is ~1e-8 (zero-init paths) from
# failing on relative noise, while the rtol term still catches a real gradient error anywhere
# the magnitude matters.
ATOL, RTOL = 1e-6, 2e-3
bad = [(k, goff[k], gon[k]) for k in goff
       if abs(goff[k] - gon[k]) > ATOL + RTOL * max(abs(goff[k]), abs(gon[k]))]
n_zero = sum(1 for k in gon if gon[k] == 0 and goff.get(k, 0) != 0)
worst = max(abs(goff[k] - gon[k]) / max(abs(goff[k]), abs(gon[k]), 1e-12) for k in goff)
print("[ckpt] grad norms over %d params, worst rel %.3e, dropped-to-zero %d, failing %d"
      % (len(goff), worst, n_zero, len(bad)))
if bad or n_zero:
    print("FAIL: checkpointed backward does not match the stored-activation backward")
    for k, x, y in bad[:20]:
        print("   %-34s off=%.6e on=%.6e" % (k, x, y))
    fails += 1

# The trajectory check runs the real loop: forward-only equivalence would pass even if
# backward were wrong, because the optimizer would simply walk to the same place.
import re
traj_off, _ = run("out_ckp_off2", [])
traj_on, _ = run("out_ckp_on2", ["grad_ckpt=1"])
pick = lambda l, k: float(re.search(k + r"=([0-9.eE+-]+)", l).group(1))
rows = list(zip(traj_off, traj_on))
worst_l = max(abs(pick(a, "loss") - pick(b, "loss")) / pick(a, "loss") for a, b in rows)
worst_g = max(abs(pick(a, "gnorm") - pick(b, "gnorm")) / pick(a, "gnorm") for a, b in rows)
print("[ckpt] %d steps, worst rel loss %.3e gnorm %.3e" % (len(rows), worst_l, worst_g))
# Not bit-identical by design: the boundary tap collects its gradient in a different order
# than the stored-activation walk, so the last ulp of each fp32 sum is expected to move.
if worst_l > 1e-4 or worst_g > 1e-4:
    print("FAIL: training trajectories diverge")
    for a, b in rows:
        if abs(pick(a, "loss") - pick(b, "loss")) / pick(a, "loss") > 1e-4:
            print("   off: %s\n   on : %s" % (a, b))
    fails += 1
elif pick(traj_off[-1], "loss") >= pick(traj_off[0], "loss"):
    print("FAIL: the reference run is not even converging")
    fails += 1

print("==== CKPT %s ====" % ("FAIL" if fails else "PASS"))
sys.exit(1 if fails else 0)
