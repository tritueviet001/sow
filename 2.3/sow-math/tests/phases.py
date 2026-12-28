#!/usr/bin/env python3
"""phases — the world=2 step-cost decomposition, and the invariants that make it readable.

`xchg` accounts for 239 of the ~2.008 ms a world=2 step costs on 2x T4; the rest was a hole that
only ever got explained as the difference between two runs. `phases=1` names the columns instead.
This gate does not judge what the numbers say about T4 (that needs T4) — it judges that the table is
TRUSTWORTHY, which is the precondition for any conclusion drawn from it:

  * [cover]   every ms/step is inside a named phase (accounted within 10%), on BOTH ranks. A table
              that quietly loses 20% of the step would blame the wrong column.
  * [barrier] the two ranks run the SAME number of barriers per step. They must, or one rank is
              waiting on a barrier its peer will never reach and the run deadlocks at the 300 s
              timeout. The count is a protocol invariant, so equality is a real test and not a
              plausibility check.
  * [xchg]    reduce+gather carry host time under world=2 and read as absent under world=1, i.e. the
              brackets sit where the code sits and the table is not printing a leftover window.
  * [slots]   the gpu column of a phase bracketed per micro-batch scales with `accum` -- one event
              pair per bracketing, not per phase name. Without this the column reports the LAST
              window while host has summed all of them, and a stall reads as "no GPU work here".
  * [cost]    turning the instrument on does not move ms/step by more than 5% -- it adds one device
              sync per step, and a 20%-heavy probe would invent the very stall it is looking for.
              One-sided on purpose: the same binary at the same seed swings +-0,4% run to run here
              (54,2 / 54,4 / 54,6 ms over three identical runs), so "phases=1 measured FASTER" is
              noise, not a finding, and a gate on the sign would be a coin flip.
  * [h2d]     `pin_h2d` is a switch between two ways of moving the SAME bytes to the card, and the
              pinned one is a RING: a slot refilled before its own DMA ran hands the kernel the
              previous micro-batch's ids. That is wrong data, not a slow run, and nothing downstream
              would notice -- so the two paths are diffed through dpcheck's own eyes: against the
              floor of two runs of ONE path, never against 0.

Run: python3 tests/phases.py
"""
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "build", "sow_train")
if not os.path.exists(BIN):
    sys.exit("build/sow_train missing -- run `make train` first")

BASE = ["n_layer=2", "n_embd=256", "head_size=64", "vocab_size=4096", "ctx_len=256", "chunk_len=16",
        "micro_bsz=2", "accum=2", "grad_ckpt=1", "seed=7", "warmup_steps=0",
        "bench=1", "bench_warm=5", "steps=15"]
DP = ["world=2"]
# 5% of the step: the run-to-run spread of this bench at a fixed seed is already ~0,7% (measured,
# 54.2/54.4/54.6 ms over three identical runs), so anything above this is the probe, not the noise --
# provided the noise really is that small. It isn't on a shared machine: see [cost] below.
COST_MAX = 5.0

fails = 0


def gate(cond, msg):
    global fails
    if not cond:
        fails += 1
        print("FAIL: " + msg)
    return bool(cond)


def run(out, extra):
    shutil.rmtree(os.path.join(ROOT, out), ignore_errors=True)
    p = subprocess.run([BIN] + BASE + extra + ["out_dir=" + out], cwd=ROOT,
                       capture_output=True, text=True)
    if p.returncode != 0:
        sys.exit("sow_train %s failed (rc=%d):\n%s\n%s"
                 % (extra, p.returncode, p.stdout[-3000:], p.stderr[-3000:]))
    return p.stdout


def tables(txt):
    """{rank tag: {'phases': {name: (host, gpu)}, 'ms_step': float, 'accounted': float, 'waits': int}}"""
    got = {}
    for ln in txt.splitlines():
        m = re.match(r"\[phase( r1)?\] (\d+) steps  host/gpu ms per step \|(.*)$", ln)
        if m:
            d = got.setdefault(m.group(1) or "", {})
            d["steps"] = int(m.group(2))
            d["ph"] = dict((k, (float(h), float(g)))
                           for k, h, g in re.findall(r"  (\w+) ([\d.]+)/([\d.]+)", m.group(3)))
            continue
        m = re.match(r"\[phase( r1)?\]   ([\d.]+) of ([\d.]+) ms/step accounted = (\d+)%", ln)
        if m:
            d = got.setdefault(m.group(1) or "", {})
            d["acc"], d["ms_step"] = int(m.group(4)), float(m.group(3))
            continue
        m = re.match(r"\[phase( r1)?\]   barrier [\d.]+ ms/step over (\d+) waits", ln)
        if m:
            got.setdefault(m.group(1) or "", {})["waits"] = int(m.group(2))
    for tag, d in got.items():
        d.setdefault("ph", {})
    return got


t_on = run("out_ph_on", DP + ["phases=1"])
t_off = run("out_ph_off", DP + ["phases=0"])
t_w1 = run("out_ph_w1", ["phases=1"])
on, w1 = tables(t_on), tables(t_w1)

gate("" in on and " r1" in on, "world=2 did not print a phase table for both ranks: %s" % sorted(on))
gate("" in w1, "world=1 did not print a phase table")

for tag, d in list(on.items()) + list(w1.items()):
    nm = "rank %s" % ("1" if tag.strip() == "r1" else "0")
    gate("acc" in d and d["ms_step"] > 0, "%s: the table has no accounted%%/ms-step line" % nm)
    gate(d.get("acc", 0) >= 90, "%s: only %s%% of the step is inside a named phase" % (nm, d.get("acc")))

# ------------------------------------------------------------------ [barrier] the protocol invariant
if " r1" in on and "" in on:
    w0, w1c = on[""].get("waits", -1), on[" r1"].get("waits", -1)
    print("[barrier] waits per step: rank 0 %d, rank 1 %d  (exchange %s ms host, %s ms GPU on rank 0)"
          % (w0, w1c, on[""]["ph"].get("reduce", (0, 0))[0], on[""]["ph"].get("reduce", (0, 0))[1]))
    gate(w0 > 0 and w0 == w1c, "the two ranks ran a different number of barriers per step (%d vs %d)"
         " -- that is a deadlock waiting for the 300 s timeout, not a timing detail" % (w0, w1c))
else:
    gate(False, "no barrier line to compare")

# ------------------------------------------------------------------------- [xchg] brackets vs the code
ex_dp = sum(on[""]["ph"].get(k, (0, 0))[0] for k in ("reduce", "gather"))
ex_w1 = sum(w1[""]["ph"].get(k, (0, 0))[0] for k in ("reduce", "gather"))
print("[xchg] reduce+gather host: world=2 %.1f ms/step of %.1f, world=1 %.1f ms/step of %.1f"
      % (ex_dp, on[""]["ms_step"], ex_w1, w1[""]["ms_step"]))
gate(ex_dp > 0, "world=2 shows no time in reduce/gather -- the exchange is not bracketed")
gate(ex_w1 < 0.5, "world=1 spent %.2f ms/step in reduce/gather, which do not run there" % ex_w1)
for k in ("fwd", "bwd", "data", "apply"):
    gate(k in on[""]["ph"], "phase '%s' missing from the world=2 table" % k)

# --------------------------------------------------------------------- [slots] gpu sums EVERY window
# `data`/`fwd`/`bwd` are bracketed once PER MICRO-BATCH. The clock used to hold ONE event pair per
# phase, so the second begin() overwrote the first start and collect() reported only the LAST window
# while the host column had summed all of them. That is exactly how `data 320/0` on T4 got read as
# "a phase with no GPU work" instead of "three windows, two of them lost"
# (runs/kaggle-datawarm-t4.log). Same shape, different accum: the gpu column of a GPU-bound phase
# must grow with the number of bracketings.
g1 = tables(run("out_ph_a1", ["phases=1", "accum=1"]))[""]["ph"]["fwd"][1]
g3 = tables(run("out_ph_a3", ["phases=1", "accum=3"]))[""]["ph"]["fwd"][1]
print("[slots] gpu(fwd) per step: accum=1 %.1f ms vs accum=3 %.1f ms = x%.1f (3 windows)"
      % (g1, g3, g3 / max(g1, 1e-9)))
gate(g1 > 0, "gpu(fwd) reads 0,0 ms at accum=1 -- the gpu column is not measuring anything")
gate(2.0 <= g3 / max(g1, 1e-9) <= 4.5,
     "gpu(fwd) does not scale with accum (%.1f -> %.1f): the clock reports one window for a phase "
     "bracketed accum times, so every gpu column in the table is a lie" % (g1, g3))

# ------------------------------------------------------------------------------- [cost] of the probe
def bench_ms(txt):
    m = re.search(r"\[bench\] \d+ warm \+ \d+ timed +[\d.]+ s +[\d.]+ kt/s +([\d.]+) ms/step", txt)
    return float(m.group(1))
b_on, b_off = bench_ms(t_on), bench_ms(t_off)

# One sample per arm cannot hold a 5% ceiling: three runs of this suite on the same binary today put
# the phases=0 arm at 51,0 / 51,6 / 55,8 ms/step. The 55,8 is another process on the GPU, and it is
# indistinguishable from a heavy probe at this width. Contention only ever RAISES a time, so the min
# over N samples is the estimate both arms are compared on and COST_MAX stays where it was.
N = 3
b_on = min([b_on] + [bench_ms(run("out_ph_on%d" % i, DP + ["phases=1"])) for i in range(1, N)])
b_off = min([b_off] + [bench_ms(run("out_ph_off%d" % i, DP + ["phases=0"])) for i in range(1, N)])
print("[cost] ms/step  %.1f with phases=1 vs %.1f with phases=0  = %+.1f%% (world=2, %s, min of %d)"
      % (b_on, b_off, 100.0 * (b_on / b_off - 1), "one GPU shared by both ranks", N))
d = 100.0 * (b_on / b_off - 1)
gate(abs(d) <= COST_MAX, "phases=1 moves ms/step by %.1f%% -- too heavy to trust as a diagnostic" % d)

# ---------------------------------------------------------------------- [h2d] the ring, byte for byte
# The tiny dpcheck shape at accum=3 x 2 steps is 6 micro-batches = 12 uploads, which is more than
# the 8 slots, so the ring definitely wraps before the comparison is made.
H2D = ["n_layer=2", "n_embd=128", "vocab_size=1024", "chunk_len=16", "head_size=64", "ce_chunk=512",
       "ctx_len=64", "micro_bsz=1", "accum=3", "seed=7", "dpcheck=1", "steps=2", "warmup_steps=0"]


def h2d_run(out, pin):
    shutil.rmtree(os.path.join(ROOT, out), ignore_errors=True)
    p = subprocess.run([BIN] + H2D + ["pin_h2d=%d" % pin, "out_dir=" + out], cwd=ROOT,
                       capture_output=True, text=True)
    if p.returncode != 0:
        sys.exit("sow_train pin_h2d=%d failed (rc=%d):\n%s" % (pin, p.returncode, p.stdout[-2000:]))


for _out, _pin in (("out_h2d_pin0", 0), ("out_h2d_pin0b", 0), ("out_h2d_pin1", 1)):
    h2d_run(_out, _pin)
p = subprocess.run([sys.executable, "scripts/dpcheck.py", "out_h2d_pin0", "out_h2d_pin1",
                   "--noise", "out_h2d_pin0b"], cwd=ROOT, capture_output=True, text=True)
print("[h2d] pinned ring vs the blocking pageable copy it replaced "
      "(floor = two runs of the blocking path):")
for ln in p.stdout.splitlines():
    if ln.startswith("["):
        print("      " + ln.strip())
gate(p.returncode == 0, "pin_h2d=1 does not reproduce pin_h2d=0 -- a slot is being refilled before "
                        "its own copy has run, i.e. the kernel reads the previous micro-batch's ids")

for tag, d in sorted(on.items()):
    print("   %s | %s" % ("rank 0" if not tag.strip() else "rank 1",
                          "  ".join("%s %.1f/%.1f" % (k, h, g)
                                    for k, (h, g) in sorted(d["ph"].items()))))

print("==== PHASES %s ====" % ("FAIL" if fails else "PASS"))
sys.exit(1 if fails else 0)
