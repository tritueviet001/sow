#!/usr/bin/env python3
"""muon_dp — opt=muon on world=2: does per-matrix ownership keep the two-rank run equal to one rank?

Muon orthogonalises a WHOLE matrix, so under ZeRO-1 a matrix may not straddle the flat split point.
ddp therefore moves its single cut to the nearest element outside every Muon matrix (`align_cut`),
and each rank Newton-Schulzises only the matrices that fell on its side. Six things are checked:

  * [align/adamw] the aligned cut is inert when nothing has to stay whole -- the world=2 log shows
    no "cut moved" and dpcheck still passes. Without this, every Muon number below could be a
    regression the AdamW path suffered quietly.
  * [align/muon]  with Muon the cut DOES move and dpcheck still passes; the two ranks' .mub.rN
    files hold disjoint name sets whose union is exactly the world=1 .mub, so every matrix is owned
    whole by exactly one rank -- none owned twice, none dropped, none cut in half.
  * [cut]         the cut is a CHOICE, not only a constraint: zero_cut=ns moves it to the matrix
    boundary that balances the Newton-Schulz ARITHMETIC (dpcheck still green, both ranks own
    matrices, the reported share is within 40-60 %), a numeric zero_cut that would cut a matrix is
    repaired back onto a boundary, and zero_cut=ns refuses where there is nothing to balance.
    [align/muon] above cannot catch the failure this checks: at the deployed shape the midpoint is
    already legal, so align_cut never fires and rank 0 silently owns 72 of 72 matrices.
  * [bytes]       the FIRST resumed step of a world=2 run optimises with the bytes that are in its
    rank's .mub, read out of the process with muoncheck=1 and diffed bitwise, and with zeros when
    the seed file is removed. This is the mechanism proof, and it has no tolerance to argue about.
  * [stream]      a world=1 Muon checkpoint (weights + whole-model .mub + sampler position) seeds a
    world=2 run whose curve continues an unbroken world=2 run. This is the path a Kaggle user walks:
    pre-train on one GPU, then scale to two.
  * [guard]       three refusals, all fatal: a rank-1 .mub handed to rank 0, a world=2 .mub handed
    to world=1, and a resume that finds only one half of a .mub.rN pair (a save that died between
    the renames). A silently half-restored buffer shows up as a loss curve that restarts 300 steps
    later.

warmup_steps=0 in every arm: lr_at() is token-based and a world=2 step consumes world x as many
tokens, so with warmup on the two paths run different learning rates BY DESIGN and the comparison
measures the schedule instead of the exchange (measured: 6.8e-05 with warmup, 1.2e-07 without).

The parity arms stop at steps=2 on purpose: Muon at muon_lr=30 is a chaotic system at this lr, and
the run-to-run weight floor grows 2.5e-08 (1 step) -> 5e-08 (2) -> 1.1e-06 (5) -> 5.7e-04 (10), so a
long weights comparison measures amplification, not the exchange. [stream] therefore keys on the
loss, which is bounded, and gates on 4x the max spread over several pairs that are supposed to agree.

The [guard] arms watch a log file for the refusal line and then kill the process group: the rank
that refuses exits, but its peer has no teardown for a dead partner and would spin to the 300 s
barrier timeout while holding the stdout pipe open.

Run: python3 tests/muon_dp.py
"""
import os
import re
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import smub                                        # the SMUB decoder, shared with muon_resume.py

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "build", "sow_train")
DPCHK = os.path.join(ROOT, "scripts", "dpcheck.py")
if not os.path.exists(BIN):
    sys.exit("build/sow_train missing -- run `make train` first")
if not os.path.exists(DPCHK):
    sys.exit("scripts/dpcheck.py missing")

DP = ["world=2"]
MU = ["opt=muon", "muon_lr=30"]
# 742,656 params with 12 Muon matrices: the cut has to move 22,656 elements, a real 3% rebalance of
# the two halves, so the parity arms below are not accidentally testing a symmetric split.
BASE = ["n_layer=2", "n_embd=128", "head_size=64", "vocab_size=1024", "ctx_len=64", "chunk_len=16",
        "micro_bsz=1", "accum=1", "seed=7", "grad_ckpt=1", "ce_chunk=512", "dpcheck=1",
        "warmup_steps=0"]
S2 = ["steps=2", "save_every=2"]
SEG, TOTAL = 5, 20


def run(out, extra, base=BASE):
    shutil.rmtree(os.path.join(ROOT, out), ignore_errors=True)
    p = subprocess.run([BIN] + base + extra + ["out_dir=" + out], cwd=ROOT,
                       capture_output=True, text=True)
    if p.returncode != 0:
        sys.exit("sow_train %s failed (rc=%d):\n%s\n%s"
                 % (extra, p.returncode, p.stdout[-3000:], p.stderr[-3000:]))
    return p.stdout


def expect_refusal(out, extra, needle, pre=None, base=BASE, deadline=60.0):
    """A run that MUST refuse. Polls the log for the refusal line, then kills the process group."""
    d = os.path.join(ROOT, out)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d, exist_ok=True)
    for src, dst in (pre or []):
        shutil.copy(src, os.path.join(d, dst))
    log = os.path.join(d, "refuse.log")
    with open(log, "w") as fh:
        p = subprocess.Popen([BIN] + base + extra + ["out_dir=" + out], cwd=ROOT,
                             stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
        txt, found = "", False
        t_end = time.time() + deadline
        while time.time() < t_end:
            txt = open(log).read()
            if needle in txt:
                found = True
                break
            if p.poll() is not None:
                break                              # exited without the line: a different failure
            time.sleep(0.2)
        if p.poll() is None:
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
        rc = p.wait()
    return found, rc, txt


def dpcheck(ref, dp, noise, dp2):
    p = subprocess.run([sys.executable, os.path.relpath(DPCHK, ROOT), ref, dp,
                        "--noise", noise, "--dp2", dp2], cwd=ROOT, capture_output=True, text=True)
    return p.returncode == 0, p.stdout.strip()


def flat(d, stem):
    """The flat fp32 vector a dpcheck run dumped, in checkpoint order (rank 0's half, then rank 1's)."""
    bufs = [np.fromfile(os.path.join(ROOT, d, "%s_r%d.bin" % (stem, r)), dtype=np.float32)
            for r in (0, 1) if os.path.exists(os.path.join(ROOT, d, "%s_r%d.bin" % (stem, r)))]
    if not bufs:
        sys.exit("%s: no %s dumps" % (d, stem))
    return np.concatenate(bufs)


def mub_state(path):
    """({name: raw float32 bytes}, world, rank) — the format decoder lives in tests/smub.py."""
    payload, m = smub.parse(path)
    return payload, m["world"], m["rank"], m["muon_t"]


def dumped_slices(out, rank, tag="b"):
    """{name: bytes} from a muoncheck dump: muon_r<rank>_idx.txt sizes the slices of muon_r<rank>_<tag>.bin."""
    d = os.path.join(ROOT, out)
    idx = [ln.split() for ln in open(os.path.join(d, "muon_r%d_idx.txt" % rank)) if ln.strip()]
    f = open(os.path.join(d, "muon_r%d_%s.bin" % (rank, tag)), "rb")
    got = {}
    for nm, r, c in idx:
        got[nm] = f.read(4 * int(r) * int(c))
    assert f.read() == b"", "%s: muon_r%d_%s.bin is longer than its index implies" % (out, rank, tag)
    return got


def curve(d):
    """{absolute step: loss} from a run's train_log.csv (six decimals; stdout has only four)."""
    f = os.path.join(ROOT, d, "train_log.csv")
    if not os.path.exists(f):
        sys.exit("%s: no train_log.csv" % d)
    pts = {}
    for ln in open(f):
        c = ln.strip().split(",")
        if len(c) < 2 or not c[0].isdigit():
            continue
        pts[int(c[0])] = float(c[1])
    return pts


def worst(a, b, keys):
    s = max(keys, key=lambda k: abs(a[k] - b[k]) / max(abs(a[k]), 1e-12))
    return abs(a[s] - b[s]) / max(abs(a[s]), 1e-12), s


fails = 0


def gate(cond, msg):
    global fails
    if not cond:
        fails += 1
        print("FAIL: " + msg)
    return bool(cond)


# ---------------------------------------------------------------- [align/adamw] the cut must be inert
run("out_adp_ref", S2)
run("out_adp_ref2", S2)
w2 = run("out_adp_w2", S2 + DP)
run("out_adp_w2b", S2 + DP)
ok, txt = dpcheck("out_adp_ref", "out_adp_w2", "out_adp_ref2", "out_adp_w2b")
cut = re.search(r"own \[(\d+),(\d+)\)", w2)
print("[align/adamw] whole=[] -> cut moved=%s, own=[%s,%s)" % ("cut moved" in w2, cut.group(1), cut.group(2)))
for ln in txt.splitlines():
    print("   " + ln)
gate("cut moved" not in w2, "the AdamW path moved the cut even though nothing has to stay whole")
gate(ok, "world=2 AdamW no longer matches world=1 -- the aligned cut changed the plain midpoint")

# --------------------------------------------------------------------- [align/muon] the real thing
run("out_mdp_ref", S2 + MU)
run("out_mdp_ref2", S2 + MU)
m_w2 = run("out_mdp_w2", S2 + MU + DP)
run("out_mdp_w2b", S2 + MU + DP)
ok, txt = dpcheck("out_mdp_ref", "out_mdp_w2", "out_mdp_ref2", "out_mdp_w2b")
for ln in txt.splitlines():
    print("   " + ln)
shift = re.search(r"cut moved (\+|-)(\d+) elements", m_w2)
own = re.search(r"own \[(\d+),(\d+)\) peer \[(\d+),(\d+)\)", m_w2)
mat = re.search(r"Muon: (\d+) matrices = \d+ params \(\d+%\), this rank runs (\d+) of them", m_w2)
tot, r0 = (int(mat.group(1)), int(mat.group(2))) if mat else (0, 0)
p0, rw0, rr0, _ = mub_state(os.path.join(ROOT, "out_mdp_w2", "ckpt_last.pt.mub.r0"))
p1, rw1, rr1, _ = mub_state(os.path.join(ROOT, "out_mdp_w2", "ckpt_last.pt.mub.r1"))
pref, rwr, rrr, _ = mub_state(os.path.join(ROOT, "out_mdp_ref", "ckpt_last.pt.mub"))
inter, union = set(p0) & set(p1), set(p0) | set(p1)
if shift:
    print("[align/muon] cut shifted %s%s elements -> own=[%s,%s) peer=[%s,%s)"
          % (shift.group(1), shift.group(2), own.group(1), own.group(2), own.group(3), own.group(4)))
else:
    print("[align/muon] NO cut-shift line -- the midpoint happened to already be legal")
print("[align/muon] %d matrices: rank 0 runs %d of them and writes %d slices, rank 1 writes %d "
      "(overlap %d, union == the world=1 set: %s of %d names)"
      % (tot, r0, len(p0), len(p1), len(inter), union == set(pref), len(pref)))
gate(ok, "world=2 Muon does not match world=1")
gate(bool(shift), "Muon at world=2 did not move the cut, so align_cut() never ran")
gate(not inter, "a Muon matrix is owned by BOTH ranks (Newton-Schulz would run twice and diverge)")
gate(union == set(pref), "the two ranks together do not cover the world=1 matrix set")
gate(len(p0) + len(p1) == tot, "the per-rank slice counts do not add up to %d matrices" % tot)
gate(len(p0) == r0, "rank 0 wrote %d slices but said it runs %d matrices" % (len(p0), r0))
gate((rw0, rr0) == (2, 0) and (rw1, rr1) == (2, 1),
     "the .mub.rN side files lost their world/rank stamp: %s / %s" % ((rw0, rr0), (rw1, rr1)))
gate((rwr, rrr) == (1, 0), "a world=1 run did not stamp its .mub world=1 rank=0: %s" % ((rwr, rrr),))

# --------------------------------------------------- [cut] zero_cut= : the cut is a CHOICE, and a choice
# align_cut() is a correctness rule, not a balance rule: it only fires when the cut lands INSIDE a
# matrix. At the deployed shape the midpoint sits outside every matrix (emb+head are the tail of the
# checkpoint order and Muon does not take them), so nothing had to move and rank 0 inherited all 72
# Newton-Schulz -- measured on the 3060: apply 312 ms GPU on rank 0 against 17 ms on rank 1. The arms
# below pin the three things a reader has to be able to trust about the fix:
#   * zero_cut=ns splits the matrices for real, and the arithmetic is still world=1's (dpcheck);
#   * a numeric zero_cut is honoured, then still bound by the whole-tensor rule (it may not cut a
#     matrix), which is what makes "cut moved" a report and not a crash;
#   * zero_cut=ns refuses out loud where there is nothing to balance (opt=adamw).
ns = run("out_mc_ns", S2 + MU + DP + ["zero_cut=ns"])
nsb = run("out_mc_nsb", S2 + MU + DP + ["zero_cut=ns"])
run("out_mc_ref", S2 + MU)
run("out_mc_ref2", S2 + MU)
ok, txt = dpcheck("out_mc_ref", "out_mc_ns", "out_mc_ref2", "out_mc_nsb")
for ln in txt.splitlines():
    print("   " + ln)
# NOTE the group order: the engine prints "<rank 0's matrices> of <total>", and the two ranks' log
# lines arrive on one pipe in whatever order they were written, so every range below is anchored to
# "rank 0/2" rather than to the first "own [" in the text.
c = re.search(r"zero_cut=ns: cut at (\d+) \(midpoint (\d+), moved (\+|-)(\d+)\) -- (\d+) of (\d+) "
              r"matrices and ([\d.]+)% of the Newton-Schulz cost to rank 0; halves (\d+) vs (\d+) "
              r"params, so rank 0 pushes (\d+) elements per phase", ns.replace("—", "--"))
q0 = os.path.join(ROOT, "out_mc_ns", "ckpt_last.pt.mub.r0")
q1 = os.path.join(ROOT, "out_mc_ns", "ckpt_last.pt.mub.r1")
s0, _, _, _ = mub_state(q0) if os.path.exists(q0) else ({}, 0, 0, 0)
s1, _, _, _ = mub_state(q1) if os.path.exists(q1) else ({}, 0, 0, 0)
if c:
    print("[cut] zero_cut=ns -> cut at %s (midpoint %s, %s%s), rank 0 runs %s of %s matrices for %s%% "
          "of the NS cost; halves %s vs %s params, rank 0 pushes %s/phase"
          % (c.group(1), c.group(2), c.group(3), c.group(4), c.group(5), c.group(6), c.group(7),
             c.group(8), c.group(9), c.group(10)))
    print("[cut] slices on disk: rank 0 %d, rank 1 %d, overlap %d"
          % (len(s0), len(s1), len(set(s0) & set(s1))))
else:
    print("[cut] NO zero_cut=ns line -- the engine did not report the balance it chose")
gate(bool(c), "zero_cut=ns printed no balance line, so the cut cannot be audited")
gate(ok, "world=2 Muon with zero_cut=ns no longer matches world=1 -- the cut changed the arithmetic")
gate(bool(c) and 0 < int(c.group(5)) < int(c.group(6)),
     "zero_cut=ns left every matrix on one rank (%s of %s)" % (c.group(5) if c else "?",
                                                               c.group(6) if c else "?"))
gate(bool(c) and 40.0 <= float(c.group(7)) <= 60.0,
     "zero_cut=ns balanced to %s%% of the NS cost on rank 0 -- not close enough to call it a split"
     % (c.group(7) if c else "?"))
gate(bool(c) and int(c.group(5)) == len(s0), "rank 0 said %s matrices but wrote %s slices"
     % (c.group(5) if c else "?", len(s0)))
gate(not (set(s0) & set(s1)), "zero_cut=ns gave BOTH ranks the same matrix")

# A requested cut is still not allowed to fall inside a matrix: it is honoured, then aligned. The
# element asked for below is one BEFORE the boundary the ns arm chose, so it sits strictly inside the
# last matrix rank 0 owns -- an arm that ran at all is the proof the engine repaired it rather than
# orthogonalising half a matrix, and the proof it repaired it to the RIGHT place is the range below.
req = max(1, int(c.group(1)) - 1) if c else 1
num = run("out_mc_num", S2 + MU + DP + ["zero_cut=%d" % req])
numb = run("out_mc_numb", S2 + MU + DP + ["zero_cut=%d" % req])
run("out_mc_nref", S2 + MU)
run("out_mc_nref2", S2 + MU)
ok, txt = dpcheck("out_mc_nref", "out_mc_num", "out_mc_nref2", "out_mc_numb")
for ln in txt.splitlines():
    print("   " + ln)
nmat = re.search(r"Muon: (\d+) matrices = \d+ params \(\d+%\), this rank runs (\d+) of them", num)
ncut = re.search(r"rank 0/2 on \S+:.*?own \[(\d+),(\d+)\)", num)
print("[cut] zero_cut=%d (one element inside a matrix) -> own=[%s,%s), rank 0 runs %s of %s matrices"
      % (req, ncut.group(1), ncut.group(2), nmat.group(2), nmat.group(1)))
gate(ok, "world=2 Muon with a numeric zero_cut no longer matches world=1")
gate(bool(c) and int(ncut.group(2)) == int(c.group(1)),
     "zero_cut=%d did not snap back to the matrix boundary at %s (own ends at %s)"
     % (req, c.group(1) if c else "?", ncut.group(2)))

bad = expect_refusal("out_mc_adamw", DP + ["zero_cut=ns", "steps=2"],
                     "zero_cut=ns has nothing to balance")
print("[cut] zero_cut=ns under opt=adamw: refused=%s (rc=%s)" % (bad[0], bad[1]))
gate(bad[0], "zero_cut=ns on the AdamW path ran instead of refusing -- nothing there is cut by shape")

# ------------------------------------------------- [bytes] the first resumed step uses the file, bitwise
# muoncheck makes the run STOP after that first step, so no checkpoint is written and the seed file
# stays exactly as [align/muon] left it for the whole-model union check above.
run("out_mg_w1", ["steps=%d" % SEG, "save_every=%d" % SEG] + MU)
seed_ck = "out_mg_w1/ckpt_last.pt"
gate(os.path.exists(os.path.join(ROOT, seed_ck + ".mub")), "no whole-model .mub to seed from")
b_run = run("out_mg_bytes", ["steps=1", "muoncheck=1", "resume=" + seed_ck] + MU + DP)
restored = re.findall(r"rank (\d): muon buffers (\d+)/(\d+).*whole-model file", b_run)
held, _, _, _ = mub_state(os.path.join(ROOT, seed_ck + ".mub"))
g0, g1 = dumped_slices("out_mg_bytes", 0), dumped_slices("out_mg_bytes", 1)
diff = [nm for nm, bs in list(g0.items()) + list(g1.items()) if held.get(nm) != bs]
cover, both = set(g0) | set(g1), set(g0) & set(g1)
print("[bytes] buffer read out of the FIRST resumed step: %d/%d slices bitwise equal to the seed .mub "
      "(rank 0 %d, rank 1 %d; together they cover %d of the %d matrices, overlap %d)"
      % (len(g0) + len(g1) - len(diff), len(g0) + len(g1), len(g0), len(g1), len(cover), len(held),
         len(both)))
print("[bytes] per-rank restore lines: %s"
      % (", ".join("rank %s: %s/%s" % (r, a, b) for r, a, b in restored) or "NONE"))
gate("seeding both ranks from" in b_run, "the world=2 run did not fall back to the whole-model .mub")
gate(len(restored) == 2, "only one rank reported the whole-model seed: %s" % restored)
gate(not diff, "the first resumed step did not optimise with the bytes that were saved: %s" % diff[:4])
gate(cover == set(held), "the two ranks together did not optimise every matrix in the seed file")
gate(not both, "both ranks optimised the same matrix: %s" % sorted(both)[:3])

# ... and with the seed file gone the same step must start from zeros, so the comparison above is
# not a tautology (a loader that ignored its input would still match a buffer the run had built itself).
mubf = os.path.join(ROOT, seed_ck + ".mub")
shutil.move(mubf, mubf + ".bak")
nof = run("out_mg_zero", ["steps=1", "muoncheck=1", "resume=" + seed_ck] + MU + DP)
shutil.move(mubf + ".bak", mubf)
allz = dict(dumped_slices("out_mg_zero", 0), **dumped_slices("out_mg_zero", 1))
zero = [nm for nm, bs in allz.items() if set(bs) != {0}]
print("[bytes] with the seed .mub removed: %d/%d dumped buffers are zeros (%s)"
      % (len(allz) - len(zero), len(allz), zero[:2] or "none"))
gate(not zero, "a run without the seed file still found momentum somewhere: %s" % zero[:4])
gate("Muon momentum starts fresh" in nof, "the run with the seed file removed did not report a fresh start")

# --------------------------------------------------------------------- [stream] split run == unbroken
# 3 unbroken world=2 runs and 2 split ones. More than one of each because ONE pair is not a floor:
# Muon at lr 1.8e-02 is chaotic enough that two runs which are supposed to be identical disagree by a
# WIDE distribution -- successive runs of this gate read the unbroken pair floor as 7.9e-03 and as
# 1.3e-03, and either could be a tail of the other. A gate built on one such sample is a coin flip.
# So the floor is the max over EVERY pair that must agree (unbroken x unbroken AND split x split -- the
# resumed path opens a new process, loads two side files and walks the sampler, all of which can shift
# reduction order), and the split-vs-unbroken number is the max over every CROSS pair. Same estimator
# on both sides, so the ratio means something.
splat = [run("out_mg_split%d" % i, ["steps=%d" % (TOTAL - SEG), "resume=" + seed_ck] + MU + DP)
         for i in (1, 2)]
for i in (1, 2, 3):
    run("out_mg_direct%d" % i, ["steps=%d" % TOTAL] + MU + DP)
spl = [curve("out_mg_split%d" % i) for i in (1, 2)]
unb = [curve("out_mg_direct%d" % i) for i in (1, 2, 3)]
keys = sorted(set.intersection(*[set(c) for c in spl + unb]))


def worst_over(pairs):
    """(worst relative difference over these pairs, the pair and step it happened at)."""
    r, how = 0.0, ""
    for (ta, a), (tb, b) in pairs:
        v, s = worst(a, b, keys)
        if v > r:
            r, how = v, "%s vs %s at step %d" % (ta, tb, s)
    return r, how


floor, f_how = worst_over([(("unbroken %d" % i, unb[i]), ("unbroken %d" % j, unb[j]))
                           for i in range(len(unb)) for j in range(i + 1, len(unb))]
                          + [(("split %d" % i, spl[i]), ("split %d" % j, spl[j]))
                             for i in range(len(spl)) for j in range(i + 1, len(spl))])
d_w, d_how = worst_over([(("unbroken %d" % i, unb[i]), ("split %d" % j, spl[j]))
                         for i in range(len(unb)) for j in range(len(spl))])
print("[stream] %d steps on world=2, %d of them after the resume: worst split-vs-unbroken rel %.2e "
      "(%s) = %.1fx the within-path floor %.2e (%s), over %d cross and %d same-path pairs"
      % (TOTAL, len([k for k in keys if k > SEG]), d_w, d_how, d_w / max(floor, 1e-12), floor, f_how,
         len(unb) * len(spl), len(unb) * (len(unb) - 1) // 2 + 1))
for s in keys[-3:]:
    print("   step %2d  unbroken %s   resumed %s"
          % (s, " ".join("%.6f" % c[s] for c in unb), " ".join("%.6f" % c[s] for c in spl)))
for t in splat:
    gate("[data] sampler walked" in t, "a world=2 resume did not walk the sampler forward")
# The cap is deliberately loose: the failure this arm was written against is a sampler that re-seeds
# per process, which put the loss at 3.4 against 7.0 (~50%) in tests/muon_resume.py's equivalent arm.
gate(d_w <= 3e-2, "the resumed run is not a continuation of the unbroken one (worst rel %.2e)" % d_w)
gate(d_w <= 4 * floor, "split vs unbroken exceeds 4x the within-path floor (%.1fx)"
     % (d_w / max(floor, 1e-12)))

# ---------------------------------------------------------------------- [guard] mismatched files
# out_mg_direct runs without saving, so the hand-built pairs come from a run that does.
run("out_mg_save", ["steps=%d" % TOTAL, "save_every=%d" % TOTAL] + MU + DP)
def src(f):
    return os.path.join(ROOT, "out_mg_save", f)

found, rc, txt = expect_refusal("out_gd_rank", ["steps=1", "resume=out_gd_rank/ck.pt"] + MU + DP,
                                "rank 1's buffer file, this is rank 0",
                                pre=[(src("ckpt_last.pt"), "ck.pt"),
                                     (src("ckpt_last.pt.r0.swod"), "ck.pt.r0.swod"),
                                     (src("ckpt_last.pt.r1.swod"), "ck.pt.r1.swod"),
                                     (src("ckpt_last.pt.mub.r1"), "ck.pt.mub.r0"),
                                     (src("ckpt_last.pt.mub.r1"), "ck.pt.mub.r1")])
print("[guard] rank 0 handed rank 1's .mub: refused=%s (rc=%s)" % (found, rc))
if not gate(found, "a rank-1 buffer file loaded as rank 0's was not refused"):
    print("   " + "\n   ".join(txt.strip().splitlines()[-6:]))

found, rc, txt = expect_refusal("out_gd_world", ["steps=1", "resume=out_gd_world/ck.pt"] + MU,
                                "was written by world=2, this run is world=1",
                                pre=[(src("ckpt_last.pt"), "ck.pt"),
                                     (src("ckpt_last.pt.mub.r0"), "ck.pt.mub")])
print("[guard] world=1 handed a world=2 rank file: refused=%s (rc=%s)" % (found, rc))
if not gate(found, "a world=2 rank-0 file loaded at world=1 was not refused"):
    print("   " + "\n   ".join(txt.strip().splitlines()[-6:]))

# A world=2 save that died between the two renames leaves one .mub.rN and not the other. Resuming
# that is not "one rank starts fresh": it is two ranks optimising with different momentum histories,
# which the loss curve only admits to hundreds of steps later. The missing file plus its peer's
# presence is enough evidence to refuse. The legitimate world=1 seed -- no .mub.rN at all, only the
# whole-model .mub -- is the [bytes]/[stream] path above and must keep working; it ran to completion.
found, rc, txt = expect_refusal("out_gd_torn", ["steps=1", "resume=out_gd_torn/ck.pt"] + MU + DP,
                               "the world=2 save was interrupted",
                               pre=[(src("ckpt_last.pt"), "ck.pt"),
                                    (src("ckpt_last.pt.r0.swod"), "ck.pt.r0.swod"),
                                    (src("ckpt_last.pt.r1.swod"), "ck.pt.r1.swod"),
                                    (src("ckpt_last.pt.mub.r1"), "ck.pt.mub.r1")])
print("[guard] half a world=2 .mub pair: refused=%s (rc=%s)" % (found, rc))
if not gate(found, "a resume with rank 1's .mub but no rank 0's was not refused"):
    print("   " + "\n   ".join(txt.strip().splitlines()[-6:]))

print("==== MUON DP %s ====" % ("FAIL" if fails else "PASS"))
sys.exit(1 if fails else 0)
