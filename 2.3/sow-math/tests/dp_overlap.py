#!/usr/bin/env python3
"""dp_overlap — the bucketed exchange: same numbers, fewer waits, and it provably cannot hang.

`overlap=1` (src/ddp.cu) lets a window of gradients leave as soon as the pieces inside it are final,
so a block's D2H runs on the copy stream while backward walks the block under it. Three things had to
change to get there, and each one is a way to be silently wrong:

  * the ring + publish/consume counters replace the per-window barriers, so a slot may be written
    before the peer has read the window that used to be there -- one off, and the exchange ships
    somebody else's bytes;
  * `pend[]` (outstanding pieces per window) replaces "everything below this line is ready", because
    `emb` sits as a HOLE between two released runs -- one wrong index, and a window ships a gradient
    that is still being added to;
  * `grads_ready()` fires only on the LAST micro-batch -- firing earlier ships a partial sum, which is
    the kind of bug a 12-step loss curve hides for 10 steps and then admits to.

Arms, and what each one is the evidence for:

  * [agree]  world=1 vs world=2 overlap=1 through scripts/dpcheck.py (grads + weights, floor measured
             from repeats of BOTH paths). The old exchange had this gate; the new one has to re-earn it.
  * [mode]   overlap=0 vs overlap=1, same dpcheck comparison. The two modes share the piece tables,
             the packing and the arithmetic, so this is the arm that says the pipeline changed the
             schedule of the copies and nothing else.
  * [curve]  loss over 12 steps for six combinations -- ring=2, ring=12, accum=3, and grad_ckpt=0 --
             each against its own no-pipeline twin, judged against the within-mode floor rather than a
             invented epsilon (the engine is not bit-deterministic: two runs of the SAME mode differ by
             ~2e-07 per gradient element because cuBLAS reorders reductions).
  * [early]  the STRUCTURAL claim: "N of M gradient window(s) per step left on a release point". A
             timing assertion on one shared card is a coin flip -- both ranks compete for the same GPU,
             so the copies the pipeline hides may not buy anything here -- but the count says whether
             the release hook fired at all. Because contention can only push a window PAST its release
             point, the `deep-ring` arm is sampled up to 3 times and the BEST sample is judged (every
             sample printed); a real miss repeats in all three. It is also the number to read in the
             Kaggle log.
  * [live]   every arm runs under a hard timeout, and afterwards no sow_train is left and /dev/shm
             holds no region. Both deadlocks found while building this were found this way: a null
             grad (both ranks silent) and a rank that returned before announcing its last window
             (each side waiting for a prod the other side would only retire behind the barrier it
             never reached).

Run: python3 tests/dp_overlap.py
"""
import os
import re
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "build", "sow_train")
DPCHK = os.path.join(ROOT, "scripts", "dpcheck.py")
if not os.path.exists(BIN):
    sys.exit("build/sow_train missing -- run `make train` first")

# warmup_steps=0 everywhere: lr_at() is token-based and a world=2 step eats `world` x the tokens, so
# with warmup on, two runs that must agree are simply running different learning rates (see muon_dp.py).
SMALL = ["n_layer=2", "n_embd=128", "head_size=64", "vocab_size=1024", "ctx_len=64", "chunk_len=16",
         "micro_bsz=1", "accum=1", "seed=7", "grad_ckpt=1", "ce_chunk=512", "warmup_steps=0",
         "dpcheck=1"]
# L4/D256 with win_mb=1 gives 11 windows per phase: deep enough that ring=2 and ring=12 disagree about
# how many windows can leave early, which is the whole point of the [early] arm. phases=1 because that
# is where the window count is reported -- once per step, so the numbers below are per step.
BIG = ["n_layer=4", "n_embd=256", "head_size=64", "vocab_size=4096", "ctx_len=128", "chunk_len=16",
       "micro_bsz=2", "accum=2", "seed=7", "grad_ckpt=1", "ce_chunk=512", "warmup_steps=0", "phases=1"]
DP = ["world=2"]
fails = 0


def gate(ok, why):
    global fails
    if not ok:
        fails += 1
        print("FAIL: " + why)
    return bool(ok)


def tail(txt, n=4, mark="   | "):
    return "\n".join(mark + l for l in txt.strip().splitlines()[-n:])


def shm_left():
    return sorted(f for f in os.listdir("/dev/shm") if f.startswith("sow22-"))


def strays():
    out = []
    for pid in (d for d in os.listdir("/proc") if d.isdigit()):
        try:
            with open("/proc/%s/comm" % pid) as f:
                name = f.read().strip()
        except OSError:
            continue
        if name != "sow_train":
            continue
        try:
            with open("/proc/%s/stat" % pid) as f:
                buf = f.read()
            if buf[buf.rfind(")") + 2] != "Z":      # a zombie holds no GPU
                out.append(int(pid))
        except OSError:
            pass
    return out


def run(out, args, deadline=300.0, expect_ok=True):
    """One run, under a hard timeout. A pipeline that deadlocks must FAIL this gate in 300 s, not
    sit in a barrier until its 300 s timeout releases it -- and `make test` must not hang either."""
    shutil.rmtree(os.path.join(ROOT, out), ignore_errors=True)
    p = subprocess.Popen([BIN] + args + ["out_dir=" + out], cwd=ROOT,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         start_new_session=True)
    t0 = time.time()
    try:
        txt = p.communicate(timeout=deadline)[0]
        rc = p.returncode
    except subprocess.TimeoutExpired:
        os.killpg(os.getpgid(p.pid), 9)
        txt = (p.communicate()[0] or "") + "\n[stuck] still running after %.0f s" % deadline
        rc = None
    el = time.time() - t0
    if expect_ok:
        gate(rc == 0, "%s: rc=%s in %.1f s\n%s" % (out, rc, el, tail(txt, 8)))
    gate(not strays(), "%s left sow_train process(es) behind: %s" % (out, strays()))
    gate(not shm_left(), "%s left /dev/shm holding %s" % (out, shm_left()))
    return txt, rc, el


def curve(out):
    """{step: loss} rank 0's train_log.csv (six decimals; stdout has four)."""
    f = os.path.join(ROOT, out, "train_log.csv")
    if not gate(os.path.exists(f), "%s: no train_log.csv" % out):
        return {}
    pts = {}
    for ln in open(f):
        c = ln.strip().split(",")
        if len(c) >= 2 and c[0].isdigit():
            pts[int(c[0])] = float(c[1])
    return pts


def relmax(a, b):
    keys = sorted(set(a) & set(b))
    if not keys:
        return None, None
    k = max(keys, key=lambda s: abs(a[s] - b[s]) / max(abs(a[s]), 1e-12))
    return abs(a[k] - b[k]) / max(abs(a[k]), 1e-12), k


def dpcheck(ref, dp, noise, dp2):
    p = subprocess.run([sys.executable, os.path.relpath(DPCHK, ROOT), ref, dp,
                        "--noise", noise, "--dp2", dp2], cwd=ROOT, capture_output=True, text=True)
    return p.returncode == 0, p.stdout.strip()


# --------------------------------------------------------------------- stale regions, swept once
# A region left by a CRASHED run is nobody's business to keep: rank 0 unlinks its own name on the way
# out and a rank that was killed never gets there, so /dev/shm accumulates 4 MB files that make every
# "nothing left behind" assertion below fail for a reason that has nothing to do with this gate. Only
# swept when no sow_train exists at all -- a live rank owns the name it is holding.
if strays():
    print("[setup] %d sow_train process(es) already running; leaving /dev/shm alone" % len(strays()))
else:
    stale = shm_left()
    for f in stale:
        os.unlink(os.path.join("/dev/shm", f))
    if stale:
        print("[setup] swept %d stale region(s) with no process behind them: %s"
              % (len(stale), ", ".join(stale)))

# --------------------------------------------------------------- [agree] the pipeline vs one rank
run("ov_ref",  SMALL + ["steps=2"])
run("ov_ref2", SMALL + ["steps=2"])
run("ov_l1",   SMALL + DP + ["steps=2", "overlap=1"])
run("ov_l1b",  SMALL + DP + ["steps=2", "overlap=1"])
ok, txt = dpcheck("ov_ref", "ov_l1", "ov_ref2", "ov_l1b")
print("[agree] world=1 vs world=2 overlap=1:")
for ln in txt.splitlines():
    print("   " + ln)
gate(ok, "the pipelined exchange no longer reproduces a single rank")

# ------------------------------------------------------------------- [mode] overlap=0 vs overlap=1
run("ov_l0",  SMALL + DP + ["steps=2", "overlap=0"])
run("ov_l0b", SMALL + DP + ["steps=2", "overlap=0"])
ok, txt = dpcheck("ov_l0", "ov_l1", "ov_l0b", "ov_l1b")
print("[mode] overlap=0 vs overlap=1, same shape, same seed:")
for ln in txt.splitlines():
    print("   " + ln)
gate(ok, "the two exchange modes do not agree -- the pipeline changed what is copied, not when")

# ---------------------------------------------------------- [curve] every mode against its own twin
CURVE = 12
# (name, args, twin to compare with). The twins that isolate ONE variable are the load-bearing ones:
# accum3-* differs only in whether the release hook fires (the bug it can catch is a partial sum
# shipped on micro-batch 0), nockpt-* only in the hook with no release points at all, and the
# win_mb=1 pair differs in hook AND window count.
arms = [
    ("lockstep",            ["overlap=0"],                                        None),
    ("lockstep-b",          ["overlap=0"],                                        None),
    ("pipeline",            ["overlap=1", "win_mb=1"],                            "lockstep"),
    ("pipeline-b",          ["overlap=1", "win_mb=1"],                            None),
    ("deep-ring",           ["overlap=1", "win_mb=1", "ring=12"],                 "lockstep"),
    ("accum3-lockstep",     ["overlap=0", "accum=3"],                             None),
    ("accum3-pipeline",     ["overlap=1", "accum=3"],                             "accum3-lockstep"),
    ("nockpt-lockstep",     ["overlap=0", "grad_ckpt=0"],                         None),
    ("nockpt-pipeline",     ["overlap=1", "grad_ckpt=0"],                         "nockpt-lockstep"),
]
txts, curves = {}, {}
EXTRA = dict((n, e) for n, e, _ in arms)          # [early] re-runs one of these arms on its own
for name, extra, _ in arms:
    t, _, _ = run("ov_c_" + name.replace("-", "_"), BIG + DP + ["steps=%d" % CURVE] + extra)
    txts[name] = t
    curves[name] = curve("ov_c_" + name.replace("-", "_"))

# THE FLOOR, measured not invented. Two runs of the SAME mode disagree on rank 0's loss by ~1e-3 at
# 4 steps and ~4e-3 at 14 -- the engine is not bit-deterministic (cuBLAS picks a different reduction
# order per process), and a 1e-7 gradient difference goes through the clip and the sqrt of the norm
# and comes out as a chaotic curve. So the number a cross-mode comparison is judged against is the
# worst WITHIN-mode spread of this very gate, with the same estimator. Measured here: the ratio of
# cross-mode to within-mode is 1,8x at 4 steps and never worse than ~5x at 14, for pairs that are
# supposed to agree as well as for pairs that differ by the pipeline. A cap that tightens past that
# measures the noise, not the exchange.
floor, f_at = 0.0, None
for a, b in (("lockstep", "lockstep-b"), ("pipeline", "pipeline-b")):
    r, at = relmax(curves[a], curves[b])
    if r is not None and r > floor:
        floor, f_at = r, "%s vs %s at step %d" % (a, b, at)
for name, extra, twin in arms:
    if twin is None:
        continue
    r, at = relmax(curves[twin], curves[name])
    if not gate(r is not None, "%s vs %s: no overlapping steps in train_log.csv" % (name, twin)):
        continue
    print("[curve] %-16s vs %-16s worst rel %.2e (step %s) = %.1fx floor"
          % (name, twin, r, at, r / max(floor, 1e-12)))
    # 12x the floor AND an absolute cap: the failure this arm exists for is a partial sum shipped one
    # micro-batch early, which muon_dp.py measured as ~50% (3.4 against 7.0), i.e. three orders of
    # magnitude outside anything reduction-order noise can produce.
    gate(r <= max(12 * floor, 3e-2), "%s is not the same run as %s (worst rel %.2e at step %s)"
         % (name, twin, r, at))
print("[curve] %d steps, rank 0's loss column: within-mode floor %.2e (%s) -- the cross-mode numbers "
      "above are read against it, and the element-wise proof is the [agree]/[mode] dpcheck arms"
      % (CURVE, floor, f_at))

# --------------------------------------------------------------------- [early] the overlap happened
EARLY = re.compile(r"(\d+) of (\d+) gradient window\(s\) per step left on a release point")


def early_pairs(txt):
    """[(early, total)] from RANK 0's phase reports: rank 1 writes into the same stdout, and its
    numbers are its own -- it sends the OTHER half, whose pieces become final at a different time."""
    out = []
    for ln in txt.splitlines():
        if ln.startswith("[phase]   counter wait"):
            m = EARLY.search(ln)
            if m:
                out.append((int(m.group(1)), int(m.group(2))))
    return out


pairs = {n: early_pairs(txts[n]) for n in ("lockstep", "pipeline", "deep-ring")}
gate(not pairs["lockstep"], "overlap=0 printed pipeline reports (%d of them) -- pipelined() is not "
     "gating the line, so the mode flag does not reach grads_ready()" % len(pairs["lockstep"]))
for name in ("pipeline", "deep-ring"):
    p = pairs[name]
    if not gate(p, "%s printed no 'counter wait' report: phases=1 did not run, or the pipeline never "
                   "published a window" % name):
        continue
    best = max(e for e, _ in p)
    tot = p[-1][1]
    allin = [k for k, (e, t) in enumerate(p) if e == t]
    print("[early] %-10s %d report(s), %d window(s) per step: best step released %d of %d on a "
          "release point, %d of %d steps released ALL of them" % (name, len(p), tot, best, p[-1][1],
                                                                  len(allin), len(p)))
    gate(best > 0, "%s published no release-point windows at all -- every copy waited for "
                   "reduce_grads(), so overlap=1 bought nothing and the [curve] arms above only prove "
                   "the drain still works" % name)
    if name == "deep-ring":
        # ring=12 >= the 11 windows of this shape, and the last release (`emb`) empties the final
        # window, so nothing should be left for the drain. A step that falls short is a piece no
        # release names -- lost overlap, never a wrong number -- and this is where it shows up.
        #
        # But the count is a TIMING measurement: contention can only push a piece PAST its release
        # point, never earlier, so one sample is a lower bound on what the hook can do and not the
        # claim itself. Measured 06/11 on this 3060: 12 of 12 steps in 3/3 standalone runs and 2/2 runs
        # started straight after phases.py, and 11 of 12 inside `make test` with every other arm of
        # this gate green. So the arm is re-run and the BEST sample judged, every sample printed --
        # a structural miss repeats in all three, noise does not, which is what makes best-of-N an
        # estimator rather than an excuse. Same reasoning that made phases.py's [cost] a min-of-3.
        samples = [(len(p), len(allin))]
        while len(samples) < 3 and samples[-1][1] < samples[-1][0]:
            r_txt, _, _ = run("ov_c_deep_ring_r%d" % len(samples),
                              BIG + DP + ["steps=%d" % CURVE] + EXTRA[name])
            q = early_pairs(r_txt)
            samples.append((len(q), sum(1 for e, w in q if e == w)))
        best = max(n for _, n in samples)
        print("[early] %-10s %d sample(s) of steps-all-released: %s -- best of %d is what the hook can "
              "do, the spread is what the machine costs"
              % (name, len(samples), " ".join("%d/%d" % (n, s) for s, n in samples), len(samples)))
        gate(best == samples[0][0], "deep-ring: no sample of %d released every window on a release "
             "point (%s) -- a piece the hook never names is lost overlap, not a wrong number"
             % (samples[0][0], " ".join("%d/%d" % (n, s) for s, n in samples)))
        gate(tot <= 12, "the shape has %d windows per phase, so ring=12 is not the depth this arm "
             "claims to test" % tot)
d = re.search(r"(\d+) window steps per phase", txts["deep-ring"])
gate(d and int(d.group(1)) == (pairs["deep-ring"][-1][1] if pairs["deep-ring"] else 0),
     "the window count in the report and in the [dp] setup line disagree: %s vs %s"
     % (d and d.group(1), pairs["deep-ring"][-1][1] if pairs["deep-ring"] else None))

print("==== DP OVERLAP %s ====" % ("FAIL" if fails else "PASS"))
sys.exit(1 if fails else 0)
