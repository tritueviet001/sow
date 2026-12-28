#!/usr/bin/env python3
"""Muon state round-trip: the .mub side file must be written, read, and actually used.

Muon keeps one momentum buffer per matrix in `<checkpoint>.mub` next to the checkpoint (the SOWC
layout has to stay byte-compatible for sowc2pt.py and 2.1's evaluator, so the state cannot go
inside it). Eight things are checked:

  * saving writes the file next to the checkpoint it belongs to;
  * resuming reads it back, slice for slice;
  * **the first resumed step optimises with the bytes from the file** -- read out of the running
    process with muoncheck=1 and diffed against the .mub payload, and against zeros when the file
    is missing. This is the mechanism proof, so no loss curve has to be trusted to show it;
  * resuming the same checkpoint twice gives the same curve;
  * the restored buffer still shows up in the loss, as a divergence past what two identical
    resumes show each other;
  * a .mub from a different step than its weights must be refused outright (mid-save kill);
  * **a split run equals the unbroken one** -- the checkpoint plus the sampler position is a
    complete description of training state;
  * and the same on a REAL corpus (set `SOW_DATA=/path/to/tokens.bin`), because `advance()` has two
    branches and only the synthetic one is exercised without a corpus.

The last check is the one that had to be dropped when this test was first written: Dataset::open()
seeds its rng from `seed` per process, so a resumed run replayed the window sequence of the segment
it continued and the two curves disagreed by ~3,4 vs 7,0 loss for reasons that had nothing to do
with Muon. Dataset::advance() now walks step0*accum windows forward.

Every comparison keys on `<out_dir>/train_log.csv`, not the stdout line: stdout prints loss with
four decimals, and fp32 cuBLAS reduction order already puts two identical resumes ~3e-4 apart by
step 19, which the print granularity turns into noise. The csv has six decimals, so the run-to-run
floor it measures is the real one and the gates below are written AGAINST that floor rather than an
invented epsilon. Each run gets a WIPED out_dir, because a resumed run opens its csv in append mode
and reusing a directory would fold the earlier segment's rows into the comparison.

Run: python3 tests/muon_resume.py [n_layer n_embd ctx]
     SOW_DATA=/path/to/tokens.bin python3 tests/muon_resume.py   # + the real-corpus branch
"""
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import smub
BIN = os.path.join(ROOT, "build", "sow_train")
if not os.path.exists(BIN):
    sys.exit("build/sow_train missing -- run `make train` first")
POS = [a for a in sys.argv[1:] if "=" not in a]
L, D, CTX = (int(x) for x in (POS[:3] if len(POS) >= 3 else ("4", "384", "256")))
SPLIT, TOTAL = 5, 20          # 15 steps after the resume: enough horizon for two optimisers to part ways

BASE = ["n_layer=%d" % L, "n_embd=%d" % D, "head_size=64", "vocab_size=8192", "ctx_len=%d" % CTX,
        "micro_bsz=2", "accum=2", "seed=11", "grad_ckpt=1", "ce_chunk=512", "opt=muon",
        "muon_lr=30"]


def curve(d):
    """{step: loss} from a run's train_log.csv, keyed by ABSOLUTE step. Six decimals."""
    f = os.path.join(ROOT, d, "train_log.csv")
    if not os.path.exists(f):
        sys.exit("%s: no train_log.csv" % d)
    pts = {}
    for ln in open(f):
        c = ln.strip().split(",")
        if len(c) < 2 or not c[0].isdigit():     # a resumed run appends, so there may be no header row
            continue
        pts[int(c[0])] = float(c[1])
    return pts


def run(out_dir, extra, base=None):
    shutil.rmtree(os.path.join(ROOT, out_dir), ignore_errors=True)
    p = subprocess.run([BIN] + (base or BASE) + extra + ["out_dir=" + out_dir], cwd=ROOT,
                       capture_output=True, text=True)
    if p.returncode != 0:
        sys.exit("sow_train %s failed (rc=%d):\n%s\n%s" % (extra, p.returncode, p.stdout, p.stderr))
    return p.stdout


def worst(a, b, keys):
    """(worst relative difference, the step it happened at)."""
    s = max(keys, key=lambda k: abs(a[k] - b[k]) / abs(a[k]))
    return abs(a[s] - b[s]) / abs(a[s]), s


def dump_slices(d, tag):
    """{name: raw float32 bytes} from a muon_<tag>.bin, sized by muon_idx.txt, in dump order."""
    idx = [ln.split() for ln in open(os.path.join(d, "muon_idx.txt")) if ln.strip()]
    f = open(os.path.join(d, "muon_%s.bin" % tag), "rb")
    out = {}
    for nm, r, c in idx:
        n = int(r) * int(c)
        out[nm] = f.read(4 * n)
    assert f.read() == b"", "%s/muon_%s.bin longer than the index implies" % (d, tag)
    return out


fails = 0
run("out_mu_mid", ["steps=%d" % SPLIT, "save_every=%d" % SPLIT])
mid = curve("out_mu_mid")
ck = os.path.join(ROOT, "out_mu_mid", "ckpt_last.pt")
mub = ck + ".mub"
if not os.path.exists(mub):
    print("FAIL: no ckpt_last.pt.mub next to the checkpoint -- Muon state was never written,"
          " which makes every check below vacuous")
    sys.exit("==== MUON RESUME FAIL ====")
held, meta = smub.parse(mub)
print("[save] %s = %d bytes, ver=%d world=%d rank=%d, header says %d matrices"
      % (os.path.basename(mub), os.path.getsize(mub), meta["ver"], meta["world"], meta["rank"],
         meta["cnt"]))
if (meta["world"], meta["rank"]) != (1, 0):
    fails += 1
    print("FAIL: a world=1 run stamped its .mub as world=%d rank=%d" % (meta["world"], meta["rank"]))

RES = ["steps=%d" % (TOTAL - SPLIT), "resume=out_mu_mid/ckpt_last.pt"]
out = run("out_mu_res", RES)
res = curve("out_mu_res")
n = re.search(r"muon buffers (\d+)/(\d+)", out)
if not n or n.group(1) != n.group(2):
    fails += 1
    print("FAIL: the resumed run did not restore every buffer (%s)" % (n.group(0) if n else "no line"))
else:
    print("[load] restored %s slices, muon_step=%s"
          % (n.group(1), re.search(r"muon_step=(\d+)", out).group(1)))

# The mechanism, read out of the process instead of inferred from a curve: muoncheck=1 dumps the
# buffer the FIRST resumed step is about to use. It must be the file's own bytes -- load_state()
# copies them into the buffers and apply() reads them back before touching them -- and must be
# zeros when the file is gone. `held` is the payload read above; the resumed runs only ever read
# the side file, so it is still the bytes on disk here.
run("out_mu_bytes", RES + ["muoncheck=1"])
got = dump_slices(os.path.join(ROOT, "out_mu_bytes"), "b")
same = sorted(set(held) & set(got))
diff = [nm for nm in same if held[nm] != got[nm]]
print("[bytes] %d/%d buffers bitwise equal to the .mub at the first resumed step%s"
      % (len(same) - len(diff), len(got), "" if not diff else ", differ: %s" % diff[:4]))
if len(same) != len(got) or diff:
    fails += 1
    print("FAIL: the resumed step did not optimise with the bytes that were saved")
shutil.move(mub, mub + ".bak")
nof = run("out_mu_fresh", RES + ["muoncheck=1"])
got0 = dump_slices(os.path.join(ROOT, "out_mu_fresh"), "b")
zero = [nm for nm, b in got0.items() if set(b) != {0}]
print("[bytes] with the .mub removed: %d/%d buffers are zeros (%s nonzero)"
      % (len(got0) - len(zero), len(got0), zero[:2] or "none"))
if zero:
    fails += 1
    print("FAIL: a run without the side file still found momentum somewhere")
if "Muon momentum starts fresh" not in nof:
    fails += 1
    print("FAIL: the run with the .mub removed did not report a fresh momentum start")
# The curve half of the same question: the full 15 steps, still without the side file.
run("out_mu_nofile", RES)
nofile = curve("out_mu_nofile")
shutil.move(mub + ".bak", mub)

# Same resume twice must give the same curve; garbage or a partially restored buffer would not.
run("out_mu_res2", RES)
res2 = curve("out_mu_res2")
same = sorted(set(res) & set(res2))
floor_r, s_r = worst(res, res2, same)
print("[determinism] %d resumed steps compared, worst rel %.2e (step %d) -- that is the fp32 run-to-run"
      " floor, not a mismatch" % (len(same), floor_r, s_r))
if floor_r > 1e-2:
    fails += 1
    print("FAIL: two identical resumes drifted further than reduction order explains")

# Without the buffer the same run must behave differently, or the load path is dead code that only
# looks alive because the bytes matched.
common = sorted(s for s in set(res) & set(nofile) if s > SPLIT)
worst_d, s_d = worst(res, nofile, common)
print("[effect] %d steps after the resume, worst rel %.2e (step %d) = %.1fx the floor of two identical"
      " resumes (%.2e)" % (len(common), worst_d, s_d, worst_d / max(floor_r, 1e-12), floor_r))
for s in common[:4]:
    print("   step %2d  with .mub %.6f   without %.6f" % (s, res[s], nofile[s]))
if worst_d < 1e-4 or worst_d < 4 * floor_r:
    fails += 1
    print("FAIL: restoring the momentum buffer changed nothing the noise floor cannot explain")

# A .mub from a different step than its weights is a mid-save kill; the driver must refuse it.
# Built by hand so it does not depend on when ckpt_prev.pt happens to exist: the weights of a run
# that went past the checkpoint's step, paired with that checkpoint's momentum.
bad_dir = os.path.join(ROOT, "out_mu_bad")
shutil.rmtree(bad_dir, ignore_errors=True)
os.makedirs(bad_dir, exist_ok=True)
shutil.copy(os.path.join(ROOT, "out_mu_fresh", "sow-final.pt"), os.path.join(bad_dir, "ck.pt"))
shutil.copy(mub, os.path.join(bad_dir, "ck.pt.mub"))
p = subprocess.run([BIN] + BASE + ["steps=%d" % (TOTAL - SPLIT), "resume=out_mu_bad/ck.pt",
                                   "out_dir=out_mu_bad"], cwd=ROOT, capture_output=True, text=True)
ok = p.returncode != 0 and "inconsistent pair" in (p.stderr + p.stdout)
print("[guard] weights from a later step + the step-%d buffer refused=%s rc=%d"
      % (SPLIT, ok, p.returncode))
if not ok:
    fails += 1

# The strongest claim a resume can make: `steps=5` + resume `steps=15` IS `steps=20`. That needs the
# optimizer state AND the data position, so it is the check that a sampler which re-seeds per process
# would break -- and did, before Dataset::advance() existed. Compared against the resumed run that
# still has its .mub, not the .mub-removed one.
run("out_mu_uno", ["steps=%d" % TOTAL])
uno = curve("out_mu_uno")
both = sorted(set(uno) & set(res))
worst_s, s_s = worst(uno, res, both)
print("[stream] %d steps, unbroken vs split: worst rel %.2e (step %d) = %.1fx the floor of two identical"
      " resumes; before the sampler fix the same pair disagreed by ~50%%"
      % (len(both), worst_s, s_s, worst_s / max(floor_r, 1e-12)))
for s in both[:4]:
    print("   step %2d  unbroken %.6f   resumed  %.6f" % (s, uno[s], res[s]))
if worst_s > 1e-2 or worst_s > 4 * floor_r:
    fails += 1
    print("FAIL: the resumed run is not the continuation of the first one (data position?)")

# advance() has two branches and everything above only walks the synthetic one (B*T ids per call).
# The Kaggle epoch math rests on the REAL branch -- one offset per row, straight from the mmap, no
# modulo -- so a split run is checked against an unbroken one there too. Opt-in because `make test`
# must stay runnable without a corpus: SOW_DATA=/path/to/tokens.bin.
DATA = os.environ.get("SOW_DATA", "")
if DATA and not os.path.exists(DATA):
    sys.exit("SOW_DATA=%s does not exist" % DATA)
if DATA:
    RB = ["n_layer=1", "n_embd=128", "head_size=64", "vocab_size=65536", "ctx_len=64", "chunk_len=16",
          "micro_bsz=1", "accum=1", "seed=13", "grad_ckpt=1", "ce_chunk=512", "opt=muon",
          "muon_lr=30", "data=" + DATA]
    RS, RT = 4, 8
    run("out_rt_mid", ["steps=%d" % RS, "save_every=%d" % RS], RB)
    r_out = run("out_rt_res", ["steps=%d" % (RT - RS), "resume=out_rt_mid/ckpt_last.pt"], RB)
    run("out_rt_uno", ["steps=%d" % RT], RB)
    rc, uc = curve("out_rt_res"), curve("out_rt_uno")
    keys = sorted(set(rc) & set(uc))
    worst_rt, s_rt = worst(uc, rc, keys)
    # Two mechanisms can put the sampler where the interrupted run left it: restoring the position
    # from <ckpt>.dsam (exact, and O(1) in the host), or replaying the stream with advance() (the
    # fallback for checkpoints written before a state file existed). This gate does not care which
    # one did it -- what it guards is "the split run reads the SAME windows as the unbroken one",
    # which the rel-diff above measures directly. What must never happen is a SILENT RE-SEED, and
    # that shows up as neither line plus a large rel-diff, so the line check is a mechanism check,
    # not a string check.
    how = ("restored .dsam" if "sampler position restored" in r_out else
           "replayed stream" if "sampler walked" in r_out else "NEITHER (re-seeded?)")
    print("[stream/real] %d steps on %s: worst rel %.2e (step %d) -- sampler via %s"
          % (len(keys), os.path.basename(DATA), worst_rt, s_rt, how))
    if how.startswith("NEITHER") or worst_rt > 1e-4:
        fails += 1
        print("FAIL: on a real corpus the split run is not the unbroken one")
else:
    print("[stream/real] skipped (no SOW_DATA=<tokens.bin>) -- only the synthetic advance() branch ran")

print("==== MUON RESUME %s ====" % ("FAIL" if fails else "PASS"))
sys.exit(1 if fails else 0)
