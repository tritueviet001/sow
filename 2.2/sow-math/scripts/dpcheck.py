#!/usr/bin/env python3
"""dpcheck — does world=2 data parallel + ZeRO-1 reproduce world=1?

Both runs use dpcheck=1, which pins every rank to the SAME seed, so rank 0 and rank 1 see the same
micro-batch. The cross-rank mean of two identical gradients is that gradient, so the flat fp32
vectors must match a single-rank run element for element.

They do not match EXACTLY, and that is not a bug in the exchange: two world=1 runs of the same
config and the same seed already differ by ~2e-7 per gradient element (cuBLAS picks a different
reduction order between processes). `--noise` measures that floor from a second reference run and
requires the 2-rank difference to stay inside it, which a fixed epsilon cannot express.

THE SCHEDULE KNOB: any comparison over more than one step MUST pass warmup_steps=0. lr_at() is
token-based and a world=2 step consumes world x as many tokens as a world=1 step, so after 5 steps
of the default 267-step warmup the two runs are simply running different learning rates: measured
max|d| on the weights goes 6.8e-05 (warmup on) -> 1.2e-07 (warmup_steps=0). That difference is the
intended behaviour of the schedule, not drift in the exchange, and leaving it in the comparison
makes the gate meaningless.

HOW LONG A COMPARISON CAN BE: the weights arm is a mechanism test, and the mechanism is one step.
Two runs of the SAME path diverge more and more as the step count grows, because a 2e-07 gradient
difference goes through a division by ||u|| and through the clip threshold, both of which are steep
functions of it. Over the 742,656-param test model at muon_lr=30 (lr 1.8e-02), the weight floor is
2.5e-08 at 1 step, ~5e-08 at 2 steps, 1.1e-06 at 5 steps and 5.7e-04 at 10 steps (9.6e-03 with
grad_clip off). AdamW at lr 6e-04 stays at 1.2e-07 through 5 steps. So: use steps=1..2 here and put
multi-step claims on the loss curve (tests/muon_dp.py [stream]), where the quantity is bounded.

The floor is taken as the elementwise max of every available repeat of BOTH paths, not just of the
reference: the DP path reorders its own atomics, so a world=1-only floor is too optimistic for it.
--dp2 is what exposes that second number.

Files written by build/sow_train with dpcheck=1:
  dp_g_r{0,1}.bin   grads AFTER the cross-rank reduce, this rank's owned slice, checkpoint order
  dp_w_r{0,1}.bin   master weights after the last step, same slice layout
With world=1 the owned slice is the whole model, so the reference run writes one file per vector.

    python3 scripts/dpcheck.py out_dp1 out_dp2 --noise out_dp1b --dp2 out_dp2b
    # ... or two world=2 dumps against each other (tests/dp_overlap.py compares exchange modes). The
    # reference side then contributes its own rank files, so the flat vectors stay the same length.
"""
import argparse, os, sys
import numpy as np

def cat(d, stem, ranks):
    bufs = []
    for r in ranks:
        p = os.path.join(d, f"{stem}_r{r}.bin")
        if not os.path.exists(p):
            if r == 0:
                sys.exit(f"missing {p} — run build/sow_train with dpcheck=1 first")
            continue                      # a world=1 directory only ever holds r0
        bufs.append(np.fromfile(p, dtype=np.float32))
    return np.concatenate(bufs) if bufs else None

def relmax(d, ref):
    return float((d / np.maximum(np.abs(ref), 1e-30)).max())

def report(name, ref, got, floor=None):
    if ref.shape != got.shape:
        print(f"[FAIL] {name}: {ref.shape[0]} reference elements vs {got.shape[0]} from the ranks")
        return False
    d = np.abs(ref - got)
    mx = float(d.max())
    fmax = float(floor.max()) if floor is not None else None
    if floor is not None and floor.shape == ref.shape:
        # The floor is an ELEMENT-WISE limit, so a single element that is noisy in one arm cannot
        # licence a large error somewhere else. The old whole-vector max did exactly that.
        lim = np.maximum(4.0 * floor, 1e-6)
        ok = bool((d <= lim).all())
        extra = f"  (run-to-run floor {fmax:.3e}, element-wise limit 4x)"
    else:
        # Without a noise measurement, allow one fp32 ulp-ish slack per element: absolute for the
        # near-zero entries (relative is meaningless there) and relative for the rest.
        lim = 1e-5 + 1e-4 * np.abs(ref)
        floor = None
        ok = bool((d <= lim).all())
        extra = ""
    print(f"[{'ok  ' if ok else 'FAIL'}] {name}: n={ref.shape[0]:,}  max|d|={mx:.3e}  "
          f"max rel={relmax(d, ref):.3e}  mean|d|={d.mean():.3e}{extra}")
    if not ok:
        i = int(np.argmax(np.where(d <= lim, 0.0, d - lim)))
        f = f"  floor at that element {float(floor[i]):.3e}" if floor is not None else ""
        print(f"        worst violation at flat index {i:,}: ref={ref[i]:.8e} got={got[i]:.8e}{f}")
    return ok

def worst_of(vecs):
    """Element-wise max of a list of diff vectors (the runs that disagree with themselves)."""
    vecs = [v for v in vecs if v is not None]
    if not vecs: return None
    n = max(v.shape[0] for v in vecs)
    # A shorter arm (world=1 writes one file, world=2 two) still covers the same flat index space,
    # so pad to the common length rather than dropping the arm.
    pad = [np.pad(v, (0, n - v.shape[0]), constant_values=0.0) for v in vecs]
    return np.max(np.stack(pad), axis=0)

def ranks(d, stem):
    """Which rank files this dump directory actually holds.

    A world=1 run writes one file per vector, so the [0] this script always assumed is still the answer
    for it -- and the reference stays the whole model either way. Asked twice it also covers
    world=2-vs-world=2 (two exchange modes at the same shape), which has no single-rank run in it."""
    return [0, 1] if os.path.exists(os.path.join(d, f"{stem}_r1.bin")) else [0]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref", help="out_dir of the reference dpcheck run (world=1, or world=2 to compare "
                                "two world=2 runs against each other)")
    ap.add_argument("dp", help="out_dir of the world=2 dpcheck run")
    ap.add_argument("--noise", help="out_dir of a SECOND reference run, to measure the noise floor")
    ap.add_argument("--dp2", help="out_dir of a SECOND dp run: the DP path's own floor")
    a = ap.parse_args()

    ok = True
    for stem, label in (("dp_g", "grads   (flat, post-reduce)"), ("dp_w", "weights (flat, after steps)")):
        ref, got = cat(a.ref, stem, ranks(a.ref, stem)), cat(a.dp, stem, ranks(a.dp, stem))
        # Each repeat is diffed against the run it repeats: a DP second copy measures the DP path's
        # own swing, and comparing it to the reference would silently double-count the gap.
        floor = worst_of([
            np.abs(ref - cat(a.noise, stem, ranks(a.noise, stem))) if a.noise and ref is not None else None,
            np.abs(got - cat(a.dp2, stem, ranks(a.dp2, stem))) if a.dp2 and got is not None else None])
        ok &= report(label, ref, got, floor)
    print("\nworld=2 matches world=1" if ok else "\nworld=2 does NOT match world=1")
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())
